from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from cake_ir import Compiler, CompilerOptions, Kernel, verify
from cake_ir.backends.cuda import CudaCodegen, LoweringError
from cake_ir.cache import BuildError, CompiledArtifact, CompilerUnavailableError

from .backends import Backends
from .types import StageResult, Status
from .workloads import Params, Workload

STAGES = ("verify", "lower", "compile", "ptx", "numeric", "equivalence")
# nvcc links cudart statically by default without exporting its symbols. cake-ir's exact-target
# check looks up cudaGetDevice in the .so through ctypes, so cudart must be linked dynamically.
# -Xptxas=-v writes register, shared-memory, and spill usage into build.log for the agent.
CUDA_FLAGS = ("-cudart=shared", "-Xptxas=-v")
TIMING_ROUNDS = 3


@dataclass
class CandidateResult:
    params: Params
    digest: str
    stages: dict[str, StageResult]


def _timed(function: Callable[[], StageResult]) -> StageResult:
    start = time.perf_counter()
    result = function()
    result.seconds = time.perf_counter() - start
    return result


class Pipeline:
    def __init__(self, workload: Workload, backends: Backends, cache_dir: Path) -> None:
        self.workload = workload
        self.backends = backends
        self.compiler = Compiler(CompilerOptions(cache_dir=str(cache_dir), extra_cuda_flags=CUDA_FLAGS))
        self.codegen = CudaCodegen()

    def check(self, params: Params) -> tuple[Kernel, StageResult]:
        # Parameters are not prevalidated; the cake-ir verifier reports illegal values with diagnostic codes.
        kernel = self.workload.build(params)
        return kernel, _timed(lambda: self._verify(kernel))

    def run(self, params: Params, out_dir: Path, reference_ptx: Path | None) -> CandidateResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        stages = {name: StageResult.not_run(name, "an earlier stage did not pass") for name in STAGES}
        kernel, stages["verify"] = self.check(params)
        if stages["verify"].status is not Status.PASSED:
            return CandidateResult(params, kernel.digest, stages)

        stages["lower"] = _timed(lambda: self._lower(kernel, out_dir))
        artifact = None
        if stages["lower"].status is Status.PASSED:
            cuda_source = out_dir / stages["lower"].artifacts["cuda"]
            start = time.perf_counter()
            stages["compile"], artifact = self._compile(kernel, out_dir)
            stages["compile"].seconds = time.perf_counter() - start
            stages["ptx"] = _timed(lambda: self.backends.ptx.export(kernel, cuda_source, out_dir))
        if artifact is not None:
            stages["numeric"] = _timed(lambda: self._numeric(kernel, artifact, out_dir))
        # Equivalence depends only on PTX, not on the numeric test, so arm A still records the
        # ground-truth correctness of every candidate.
        if stages["ptx"].status is Status.PASSED and reference_ptx is not None:
            candidate_ptx = out_dir / stages["ptx"].artifacts["ptx"]
            stages["equivalence"] = _timed(
                lambda: self.backends.equivalence.check(
                    reference_ptx, candidate_ptx, self.workload, out_dir
                )
            )
        elif stages["ptx"].status is Status.PASSED:
            stages["equivalence"] = StageResult.not_run(
                "equivalence", "reference kernel PTX is unavailable"
            )
        return CandidateResult(params, kernel.digest, stages)

    def measure(self, programs: dict[str, Params], rounds: int) -> dict:
        compiled = {}
        for name, params in programs.items():
            kernel = self.workload.build(params)
            compiled[name] = (kernel, self.compiler.compile(kernel))
        return self._time(compiled, rounds)

    def _time(self, compiled: dict[str, tuple[Kernel, CompiledArtifact]], rounds: int) -> dict:
        # Every measurement includes the reference schedule in the same interleaved rounds, so
        # speedups compare programs measured under the same GPU state.
        reference = self.workload.build(self.workload.reference)
        compiled = {**compiled, "reference": (reference, self.compiler.compile(reference))}
        timing = self.backends.gpu.time(compiled, self.workload, rounds)
        baseline = timing["programs"]["reference"]
        for entry in timing["programs"].values():
            entry["speedup_vs_reference"] = baseline["median_us"] / entry["median_us"]
            round_speedups = [
                base / own for base, own in zip(baseline["round_medians_us"], entry["round_medians_us"])
            ]
            entry["round_speedups_vs_reference"] = round_speedups
            entry["faster_than_reference_every_round"] = all(value > 1.0 for value in round_speedups)
        return timing

    def _numeric(self, kernel: Kernel, artifact: CompiledArtifact, out_dir: Path) -> StageResult:
        result = self.backends.gpu.check(kernel, artifact, self.workload, out_dir)
        if result.status is not Status.PASSED:
            return result
        timing = self._time({"candidate": (kernel, artifact)}, TIMING_ROUNDS)
        (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
        candidate = timing["programs"]["candidate"]
        reference = timing["programs"]["reference"]
        noise = max(candidate["round_spread_pct"], reference["round_spread_pct"])
        result.metrics = {
            **result.metrics,
            "latency_us": candidate["median_us"],
            "p10_us": candidate["p10_us"],
            "p90_us": candidate["p90_us"],
            "reference_latency_us": reference["median_us"],
            "speedup_vs_reference": candidate["speedup_vs_reference"],
            "round_noise_pct": noise,
        }
        message = (
            "median %.3f us (p10 %.3f, p90 %.3f) vs reference %.3f us in the same %d interleaved "
            "rounds: speedup %.3fx, faster every round: %s, round-to-round spread up to %.1f%%; "
            "raw samples and method in timing.json"
            % (
                candidate["median_us"],
                candidate["p10_us"],
                candidate["p90_us"],
                reference["median_us"],
                TIMING_ROUNDS,
                candidate["speedup_vs_reference"],
                candidate["faster_than_reference_every_round"],
                noise,
            )
        )
        result.diagnostics = [{"code": "TIMING", "severity": "info", "message": message}]
        result.artifacts = {"timing": "timing.json"}
        return result

    def export_reference_ptx(self, out_dir: Path) -> Path | None:
        result = self.run(self.workload.reference, out_dir, reference_ptx=None)
        if result.stages["ptx"].status is not Status.PASSED:
            return None
        return out_dir / result.stages["ptx"].artifacts["ptx"]

    def _verify(self, kernel: Kernel) -> StageResult:
        verification = verify(kernel)
        diagnostics = [
            {
                "code": item.code,
                "severity": item.severity.value,
                "path": item.path,
                "message": item.message,
                "notes": list(item.notes),
            }
            for item in verification.diagnostics
        ]
        status = Status.PASSED if verification.ok else Status.FAILED
        return StageResult("verify", status, diagnostics)

    def _lower(self, kernel: Kernel, out_dir: Path) -> StageResult:
        try:
            module = self.codegen.lower(kernel)
        except LoweringError as error:
            return StageResult("lower", Status.FAILED, [{"code": "LOWER", "message": str(error)}])
        (out_dir / "kernel.cu").write_text(module.source)
        (out_dir / "kernel.json").write_text(json.dumps(kernel.to_dict(), indent=2, sort_keys=True))
        return StageResult("lower", Status.PASSED, artifacts={"cuda": "kernel.cu", "ir": "kernel.json"})

    def _compile(self, kernel: Kernel, out_dir: Path) -> tuple[StageResult, CompiledArtifact | None]:
        try:
            artifact = self.compiler.compile(kernel)
        except CompilerUnavailableError as error:
            diagnostic = {"code": "NVCC_UNAVAILABLE", "message": str(error)}
            return StageResult("compile", Status.ERROR, [diagnostic]), None
        except BuildError as error:
            (out_dir / "build.log").write_text(error.output)
            diagnostic = {"code": "NVCC_BUILD", "message": "nvcc failed; see build.log"}
            return StageResult("compile", Status.FAILED, [diagnostic], {"build_log": "build.log"}), None
        (out_dir / "build.log").write_text((artifact.directory / "build.log").read_text())
        return StageResult("compile", Status.PASSED, artifacts={"build_log": "build.log"}), artifact
