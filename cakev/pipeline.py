"""The integrated loop: candidate -> compiler checks/export -> numeric -> verifier -> timing.

Configurations (matched search budget = number of evaluated candidates):

* **A** - compiler checks + FP32 numerical test.
* **B** - A + verifier acceptance gate; the agent only learns "rejected by gate".
* **C** - B + verifier verdict and diagnostics fed back to the agent.

With ``shadow_verify`` (default on), A also runs the verifier after the fact
so "verified fraction" is comparable across configurations; it never gates or
feeds back in A, and its time is reported separately from gating overhead.

Exporting the CTA-aligned reference kernel (once per tile, cached) is timed as
``reference`` and is not counted as verification time.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from cake_ir.targets import Target

from .agent_api import Candidate, Feedback, Proposer
from .contracts import KernelContract, ScheduleParams
from .export import ExportResult, export_candidate
from .rewrites import is_correct
from .targets import resolve_target
from .verifier_api import Verdict, VerificationJob, Verifier, VerifierResult


class Config(str, Enum):
    A = "A"
    B = "B"
    C = "C"


@dataclass
class CandidateRecord:
    iteration: int
    candidate: Candidate
    export: ExportResult
    ground_truth_correct: Optional[bool]
    stage: str = "export"
    accepted: bool = False
    numeric: Optional[Dict[str, Any]] = None
    verifier: Optional[VerifierResult] = None
    verifier_gating: bool = False
    timing: Optional[Dict[str, Any]] = None
    wall_s: Dict[str, float] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.verifier is not None and self.verifier.passed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "candidate": self.candidate.to_dict(),
            "candidate_id": self.export.candidate_id,
            "ground_truth_correct": self.ground_truth_correct,
            "stage": self.stage,
            "accepted": self.accepted,
            "export": self.export.to_dict(),
            "numeric": self.numeric,
            "verifier": None if self.verifier is None else self.verifier.to_dict(),
            "verifier_gating": self.verifier_gating,
            "timing": self.timing,
            "wall_s": dict(self.wall_s),
        }


class Pipeline:
    def __init__(
        self,
        contract: KernelContract,
        config: Union[Config, str],
        verifier: Verifier,
        *,
        target: Optional[Union[str, Target]] = None,
        out_dir: Union[str, Path] = "build/pipeline",
        time_accepted: bool = True,
        shadow_verify: bool = True,
        verify_timeout_s: float = 600.0,
    ) -> None:
        self.contract = contract
        self.config = Config(config)
        self.verifier = verifier
        self.target = target if isinstance(target, Target) else resolve_target(target)
        self.out_dir = Path(out_dir)
        self.time_accepted = time_accepted
        self.shadow_verify = shadow_verify
        self.verify_timeout_s = verify_timeout_s
        self._references: Dict[Tuple[int, int], ExportResult] = {}
        self._inputs: Optional[Dict[str, Any]] = None

    # ---- helpers --------------------------------------------------------
    def export(self, params: ScheduleParams, rewrites: Sequence[str] = (), local_repair=None, hard_repair=None, diverse_repair=None, exec_repair=None) -> ExportResult:
        extra = {"diverse_repair": diverse_repair} if diverse_repair is not None else {}
        if exec_repair is not None:
            extra["exec_repair"] = exec_repair
        return export_candidate(
            self.contract,
            params,
            rewrites,
            target=self.target,
            out_dir=self.out_dir / "export",
            local_repair=local_repair,
            hard_repair=hard_repair,
            **extra,
        )

    def reference_for(self, params: ScheduleParams) -> ExportResult:
        aligned = self.contract.aligned_reference_schedule(params)
        key = (aligned.threads, aligned.vector_width)
        if key not in self._references:
            reference = self.export(aligned)
            if not reference.ok:
                raise RuntimeError(
                    "reference export failed for %s: %s" % (aligned, reference.errors)
                )
            self._references[key] = reference
        return self._references[key]

    def _runtime(self, exported: ExportResult) -> Any:
        from .runtime import load_runtime

        return load_runtime(exported.kernel_ir, exported.artifact)

    def _tensors(self) -> Dict[str, Any]:
        from .numeric import make_inputs

        if self._inputs is None:
            self._inputs = make_inputs(self.contract)
        return self._inputs

    def _verify(
        self, candidate: Candidate, exported: ExportResult, reference: ExportResult
    ) -> VerifierResult:
        job = VerificationJob(
            kernel=self.contract.kernel,
            candidate_id=exported.candidate_id,
            reference_ptx=reference.files["ptx"],
            reference_entry=str(reference.kernel_symbol),
            candidate_ptx=exported.files["ptx"],
            candidate_entry=str(exported.kernel_symbol),
            annotations={**self.contract.verifier_annotations(candidate.params),
                         "reference_block_dim": [self.contract.aligned_reference_schedule(candidate.params).threads, 1, 1]},
            timeout_s=self.verify_timeout_s,
            candidate_rewrites=tuple(candidate.rewrites),
        )
        if exported.ptx is not None and not exported.ptx.get("compatible", True):
            flagged = ", ".join(item["opcode"] for item in exported.ptx["flagged"])
            return VerifierResult(
                Verdict.UNSUPPORTED,
                "ptx-census",
                0.0,
                [
                    {
                        "code": "CAKEV-PTX001",
                        "severity": "error",
                        "message": "PTX outside the verified subset: %s" % flagged,
                        "path": "ptx",
                    }
                ],
            )
        return self.verifier.check(job)

    # ---- one candidate --------------------------------------------------
    def evaluate(self, candidate: Candidate, iteration: int) -> CandidateRecord:
        clock = time.perf_counter
        start = clock()
        extra = {"diverse_repair": candidate.diverse_repair} if candidate.diverse_repair is not None else {}
        if getattr(candidate, "exec_repair", None) is not None:
            extra["exec_repair"] = candidate.exec_repair
        exported = self.export(candidate.params, candidate.rewrites, candidate.local_repair, candidate.hard_repair, **extra)
        record = CandidateRecord(
            iteration=iteration,
            candidate=candidate,
            export=exported,
            ground_truth_correct=_ground_truth(candidate),
        )
        record.wall_s["export"] = clock() - start
        if not exported.ok:
            record.stage = exported.stage
            return record

        runtime = self._runtime(exported)
        start = clock()
        from .numeric import numeric_check

        report = numeric_check(runtime, self.contract, inputs=self._tensors())
        record.numeric = report.to_dict()
        record.wall_s["numeric"] = clock() - start
        if not report.passed:
            if candidate.local_repair is not None or candidate.hard_repair is not None or candidate.diverse_repair is not None or getattr(candidate, "exec_repair", None) is not None:
                record.ground_truth_correct = False
            record.stage = "numeric"
            return record

        gating = self.config in (Config.B, Config.C)
        if gating or self.shadow_verify:
            # The aligned reference is exported once per CTA tile and cached. Its
            # cost is setup, reported as "reference", not as verification time.
            start = clock()
            reference = self.reference_for(candidate.params)
            record.wall_s["reference"] = clock() - start
            start = clock()
            record.verifier = self._verify(candidate, exported, reference)
            if candidate.local_repair is not None or candidate.hard_repair is not None or candidate.diverse_repair is not None or getattr(candidate, "exec_repair", None) is not None:
                verdict = record.verifier.verdict.value
                record.ground_truth_correct = (True if verdict == "equivalent" else
                    False if verdict in {"race", "out_of_bounds", "inequivalent", "deadlock"} else None)
            record.verifier_gating = gating
            record.wall_s["verifier"] = clock() - start
            if gating and not record.verifier.passed:
                record.stage = "verifier"
                return record

        record.accepted = True
        record.stage = "accepted"
        if self.time_accepted:
            start = clock()
            record.timing = self._time(runtime)
            record.wall_s["timing"] = clock() - start
        return record

    def _time(self, runtime: Any) -> Dict[str, Any]:
        import torch

        from .timing import benchmark

        tensors = self._tensors()
        output = torch.empty(self.contract.numel, device="cuda", dtype=torch.float32)
        pointers = {**tensors, self.contract.output: output}
        stream = torch.cuda.current_stream()
        settings = self.contract.timing
        report = benchmark(
            lambda: runtime.launch(pointers, {}, stream=stream),
            warmup=int(settings.get("warmup", 20)),
            iterations=int(settings.get("iterations", 200)),
            flush_l2=bool(settings.get("flush_l2", True)),
            bytes_moved=self.contract.bytes_moved,
        )
        return report.to_dict()

    # ---- what the agent sees ---------------------------------------------
    def feedback_for_agent(self, record: CandidateRecord) -> Feedback:
        diagnostics = [
            item for item in record.export.diagnostics if item.get("severity") != "info"
        ]
        verifier_view: Optional[Dict[str, Any]] = None
        if record.verifier is not None and record.verifier_gating:
            if self.config is Config.B:
                verifier_view = {"gate": "passed" if record.verifier.passed else "rejected"}
            else:
                verifier_view = {
                    "gate": "passed" if record.verifier.passed else "rejected",
                    "verdict": record.verifier.verdict.value,
                    "diagnostics": list(record.verifier.diagnostics),
                }
        latency = record.timing["median_us"] if record.timing else None
        return Feedback(
            iteration=record.iteration,
            candidate=record.candidate.to_dict(),
            candidate_id=record.export.candidate_id,
            accepted=record.accepted,
            stage=record.stage,
            diagnostics=diagnostics,
            numeric=record.numeric,
            verifier=verifier_view,
            latency_us=latency,
        )


def _ground_truth(candidate: Candidate) -> Optional[bool]:
    if candidate.local_repair is not None or candidate.hard_repair is not None or candidate.diverse_repair is not None or getattr(candidate, "exec_repair", None) is not None:
        return None  # Local-domain labels come only from the observed numeric/verifier result.
    try:
        return is_correct(candidate.rewrites)
    except KeyError:  # unknown rewrite: rejected before codegen, never correct
        return False


def summarize(records: Sequence[CandidateRecord], config: Config) -> Dict[str, Any]:
    accepted = [item for item in records if item.accepted]
    incorrect_accepted = [item for item in accepted if item.ground_truth_correct is False]
    verified_accepted = [item for item in accepted if item.verified]
    first_verified = next(
        (item.iteration + 1 for item in records if item.accepted and item.verified), None
    )
    first_correct = next(
        (item.iteration + 1 for item in records if item.accepted and item.ground_truth_correct),
        None,
    )
    gating_s = sum(item.wall_s.get("verifier", 0.0) for item in records if item.verifier_gating)
    shadow_s = sum(
        item.wall_s.get("verifier", 0.0) for item in records if not item.verifier_gating
    )
    reference_s = sum(item.wall_s.get("reference", 0.0) for item in records)
    loop_s = sum(
        sum(value for key, value in item.wall_s.items() if key != "timing")
        for item in records
    )
    latencies = [
        item.timing["median_us"]
        for item in accepted
        if item.timing and item.ground_truth_correct
    ]
    stages: Dict[str, int] = {}
    for item in records:
        stages[item.stage] = stages.get(item.stage, 0) + 1
    return {
        "selected_candidate_id": (min((r for r in accepted if r.timing), key=lambda r: r.timing["median_us"]).export.candidate_id if any(r.timing for r in accepted) else None),
        "selected_candidate_correct": (min((r for r in accepted if r.timing), key=lambda r: r.timing["median_us"]).ground_truth_correct if any(r.timing for r in accepted) else None),
        "end_to_end_s": sum(sum(r.wall_s.values()) for r in records),
        "config": config.value,
        "budget": len(records),
        "accepted": len(accepted),
        "incorrect_acceptances": len(incorrect_accepted),
        "unknown_acceptances": sum(item.ground_truth_correct is None for item in accepted),
        "verified_fraction_of_accepted": (
            len(verified_accepted) / len(accepted) if accepted else None
        ),
        "iterations_to_first_verified": first_verified,
        "iterations_to_first_correct_accept": first_correct,
        "verification_gating_s": gating_s,
        "verification_shadow_s": shadow_s,
        "verification_overhead_fraction": (gating_s / loop_s) if loop_s else None,
        "reference_export_s": reference_s,
        "loop_s": loop_s,
        "best_valid_latency_us": min(latencies) if latencies else None,
        "stage_counts": stages,
    }


def run_search(
    pipeline: Pipeline,
    proposer: Proposer,
    budget: int,
    log_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    history: List[Feedback] = []
    records: List[CandidateRecord] = []
    log = None
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = Path(log_path).open("w", encoding="utf-8")
    try:
        for iteration in range(budget):
            proposal_start = time.perf_counter()
            candidate = proposer.propose(pipeline.contract, history, budget - iteration)
            proposal_s = time.perf_counter() - proposal_start
            record = pipeline.evaluate(candidate, iteration)
            record.wall_s["proposer"] = proposal_s
            records.append(record)
            history.append(pipeline.feedback_for_agent(record))
            if log is not None:
                log.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
                log.flush()
    finally:
        if log is not None:
            log.close()
    summary = summarize(records, pipeline.config)
    summary.update(
        {
            "kernel": pipeline.contract.kernel,
            "proposer": getattr(proposer, "name", type(proposer).__name__),
            "verifier": getattr(pipeline.verifier, "name", type(pipeline.verifier).__name__),
            "target": pipeline.target.name,
        }
    )
    return summary
