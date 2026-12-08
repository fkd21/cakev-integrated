"""IR -> legality checks -> CUDA -> PTX (+ shared library) for one candidate.

``export_candidate`` never raises for candidate problems: every failure is
returned as a structured diagnostic with a stable code, so the agent can be
told exactly which stage rejected it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from cake_ir import Compiler, CompilerOptions, Kernel, verify
from cake_ir.backends.cuda import LoweringError
from cake_ir.cache import BuildError, CompiledArtifact, CompilerUnavailableError
from cake_ir.targets import Target

from .contracts import KernelContract, ScheduleParams, diagnostic
from .kernels import build_kernel, candidate_id
from .lowering import CakeVCodegen
from .ptx import compile_ptx, parse_ptx
from .rewrites import check_rewrites
from .targets import is_dev_target, resolve_target
from .local_repair import LocalRepairParams, SHAPE, THREADS, VECTOR_WIDTH, identity_rewrites, normalize as normalize_local_repair
from .hard_repair import HardRepairParams, identity_rewrites as hard_identity_rewrites, normalize as normalize_hard_repair
from .diverse_repair import DiverseRepairParams, identity_rewrites as diverse_identity_rewrites, normalize as normalize_diverse_repair, task_spec
from .exec_domain import ExecRepairParams, identity_rewrites as exec_identity_rewrites, normalize as normalize_exec_repair, task_spec as exec_task_spec

STAGES = ("contract", "build", "legality", "lowering", "ptx", "library", "done")


@dataclass
class ExportResult:
    kernel: str
    candidate_id: str
    schedule: Dict[str, int]
    rewrites: List[str]
    target: str
    ok: bool = False
    stage: str = "contract"
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    ir_digest: Optional[str] = None
    kernel_symbol: Optional[str] = None
    launch_symbol: Optional[str] = None
    files: Dict[str, str] = field(default_factory=dict)
    ptx: Optional[Dict[str, Any]] = None
    launch: Optional[Dict[str, Any]] = None
    timings_s: Dict[str, float] = field(default_factory=dict)
    # In-memory handles for the pipeline; not serialized.
    kernel_ir: Optional[Kernel] = field(default=None, repr=False)
    artifact: Optional[CompiledArtifact] = field(default=None, repr=False)
    local_repair: Optional[Dict[str, Any]] = None
    hard_repair: Optional[Dict[str, Any]] = None
    diverse_repair: Optional[Dict[str, Any]] = None
    exec_repair: Optional[Dict[str, Any]] = None

    @property
    def errors(self) -> List[Dict[str, Any]]:
        return [item for item in self.diagnostics if item["severity"] == "error"]

    def to_dict(self) -> Dict[str, Any]:
        value = {
            "kernel": self.kernel,
            "candidate_id": self.candidate_id,
            "schedule": dict(self.schedule),
            "rewrites": list(self.rewrites),
            "target": self.target,
            "ok": self.ok,
            "stage": self.stage,
            "diagnostics": list(self.diagnostics),
            "ir_digest": self.ir_digest,
            "kernel_symbol": self.kernel_symbol,
            "launch_symbol": self.launch_symbol,
            "files": dict(self.files),
            "ptx": self.ptx,
            "launch": self.launch,
            "timings_s": dict(self.timings_s),
        }
        if self.local_repair is not None:
            value["local_repair"] = dict(self.local_repair)
        if self.hard_repair is not None:
            value["hard_repair"] = dict(self.hard_repair)
        if self.diverse_repair is not None:
            value["diverse_repair"] = dict(self.diverse_repair)
        if self.exec_repair is not None:
            value["exec_repair"] = dict(self.exec_repair)
        return value


def _cake_diagnostics(kernel: Kernel) -> List[Dict[str, Any]]:
    return [
        {
            "code": item.code,
            "severity": item.severity.value,
            "message": item.message,
            "path": item.path,
            "notes": list(item.notes),
            "source": "cake-ir",
        }
        for item in verify(kernel).diagnostics
    ]


def export_candidate(
    contract: KernelContract,
    params: ScheduleParams,
    rewrites: Sequence[str] = (),
    *,
    target: Optional[Union[str, Target]] = None,
    out_dir: Union[str, Path] = "build/export",
    emit_ptx: bool = True,
    build_library: bool = True,
    compiler_options: Optional[CompilerOptions] = None,
    local_repair: Optional[LocalRepairParams | Mapping[str, Any]] = None,
    hard_repair: Optional[HardRepairParams | Mapping[str, Any]] = None,
    diverse_repair: Optional[DiverseRepairParams | Mapping[str, Any]] = None,
    exec_repair: Optional[ExecRepairParams | Mapping[str, Any]] = None,
) -> ExportResult:
    resolved = target if isinstance(target, Target) else resolve_target(target)
    rewrites = list(rewrites)
    cid = candidate_id(contract.kernel, params, rewrites, resolved.name)
    result = ExportResult(
        kernel=contract.kernel,
        candidate_id=cid,
        schedule=params.to_dict(),
        rewrites=rewrites,
        target=resolved.name,
        launch=contract.launch_config(params),
    )
    try:
        local_repair = normalize_local_repair(local_repair)
        hard_repair = normalize_hard_repair(hard_repair)
        diverse_repair = normalize_diverse_repair(diverse_repair)
        exec_repair = normalize_exec_repair(exec_repair)
        if sum(node is not None for node in (local_repair, hard_repair, diverse_repair, exec_repair)) > 1:
            raise ValueError("local_repair, hard_repair, diverse_repair and exec_repair are mutually exclusive")
        metadata_rewrites = (exec_identity_rewrites(rewrites, exec_repair) if exec_repair is not None
                             else diverse_identity_rewrites(rewrites, diverse_repair) if diverse_repair is not None
                             else hard_identity_rewrites(rewrites, hard_repair) if hard_repair is not None
                             else identity_rewrites(rewrites, local_repair))
    except (TypeError, ValueError) as exc:
        field = "exec_repair" if exec_repair is not None else "diverse_repair" if diverse_repair is not None else "hard_repair" if hard_repair is not None else "local_repair"
        code = "CAKEV-EXEC001" if exec_repair is not None else "CAKEV-DIVERSE001" if diverse_repair is not None else "CAKEV-HARD001" if hard_repair is not None else "CAKEV-LOCAL001"
        result.diagnostics.append(diagnostic(code, "error", str(exc), field))
        return result
    if local_repair is not None:
        result.local_repair = local_repair.to_dict()
        cid = candidate_id(contract.kernel, params, metadata_rewrites, resolved.name)
        result.candidate_id = cid
        if (contract.numel != SHAPE or params.threads != THREADS or params.vector_width != VECTOR_WIDTH
                or contract.op not in ("add", "mul") or contract.dtype != "f32"):
            result.diagnostics.append(diagnostic(
                "CAKEV-LOCAL002", "error", "local repair requires add/mul FP32, N=127, threads=128, vector_width=1", "local_repair"))
            return result
    if hard_repair is not None:
        result.hard_repair = hard_repair.to_dict()
        cid = candidate_id(contract.kernel, params, metadata_rewrites, resolved.name)
        result.candidate_id = cid
        if (contract.numel != SHAPE or params.threads != THREADS or params.vector_width != VECTOR_WIDTH
                or contract.op not in ("add", "mul") or contract.dtype != "f32"):
            result.diagnostics.append(diagnostic(
                "CAKEV-HARD002", "error", "hard repair requires add/mul FP32, N=127, threads=128, vector_width=1", "hard_repair"))
            return result
    if diverse_repair is not None:
        result.diverse_repair = diverse_repair.to_dict()
        result.candidate_id = cid = candidate_id(contract.kernel, params, metadata_rewrites, resolved.name)
        expected = task_spec(diverse_repair.task_id)
        if (contract.numel != SHAPE or params.threads != THREADS or params.vector_width != VECTOR_WIDTH
                or contract.kernel != expected["kernel"] or contract.op != expected["op"] or contract.dtype != "f32"):
            result.diagnostics.append(diagnostic(
                "CAKEV-DIVERSE002", "error", "diverse repair requires its frozen FP32 operation, N=127, threads=128, vector_width=1", "diverse_repair"))
            return result
    if exec_repair is not None:
        result.exec_repair = exec_repair.to_dict()
        result.candidate_id = cid = candidate_id(contract.kernel, params, metadata_rewrites, resolved.name)
        expected = exec_task_spec(exec_repair.task_id)
        if (contract.numel != SHAPE or params.threads != THREADS or params.vector_width != VECTOR_WIDTH
                or contract.kernel != expected["kernel"] or contract.op != expected["op"] or contract.dtype != "f32"):
            result.diagnostics.append(diagnostic(
                "CAKEV-EXEC002", "error", "executable repair requires its frozen FP32 operation, N=127, threads=128, vector_width=1", "exec_repair"))
            return result
    if is_dev_target(resolved.name):
        result.diagnostics.append(
            diagnostic(
                "CAKEV-ENV002",
                "info",
                "%s is a CAKE-V development target, not a native cake-ir target" % resolved.name,
                "target",
            )
        )
    clock = time.perf_counter

    # 1. contract-level checks (schedule space, rewrite catalog)
    result.diagnostics += contract.check_schedule(params)
    result.diagnostics += check_rewrites(rewrites, contract.op)

    # 2. build IR (the builder rejects some malformed inputs eagerly)
    result.stage = "build"
    start = clock()
    try:
        kernel = build_kernel(contract, params, metadata_rewrites, resolved)
    except (ValueError, TypeError) as exc:
        result.diagnostics.append(diagnostic("CAKEV-BUILD001", "error", str(exc), "schedule"))
        return result
    result.kernel_ir = kernel
    result.ir_digest = kernel.digest

    # 3. cake-ir legality gates
    result.stage = "legality"
    result.diagnostics += _cake_diagnostics(kernel)
    result.timings_s["legality"] = clock() - start
    if result.errors:
        return result

    # 4. lowering to CUDA
    result.stage = "lowering"
    start = clock()
    codegen = CakeVCodegen(static_shape=True, rewrites=rewrites, local_repair=local_repair, hard_repair=hard_repair,
                          diverse_repair=diverse_repair, exec_repair=exec_repair)
    try:
        module = codegen.lower(kernel)
    except LoweringError as exc:
        result.diagnostics.append(diagnostic("CAKEV-LOWER000", "error", str(exc), "lowering"))
        return result
    result.timings_s["lowering"] = clock() - start
    result.kernel_symbol = module.kernel_symbol
    result.launch_symbol = module.launch_symbol

    directory = Path(out_dir) / contract.kernel / cid
    directory.mkdir(parents=True, exist_ok=True)
    ir_path = directory / "ir.json"
    ir_path.write_text(json.dumps(kernel.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
    cuda_path = directory / "kernel.cu"
    cuda_path.write_text(module.source, encoding="utf-8")
    result.files.update({"ir": str(ir_path), "cuda": str(cuda_path)})

    # 5. PTX export + census
    if emit_ptx:
        result.stage = "ptx"
        start = clock()
        ptx_path = directory / "kernel.ptx"
        try:
            compile_ptx(cuda_path, ptx_path, resolved)
        except CompilerUnavailableError as exc:
            result.diagnostics.append(diagnostic("CAKEV-ENV001", "error", str(exc), "nvcc"))
            return result
        except RuntimeError as exc:
            result.diagnostics.append(diagnostic("CAKEV-PTX000", "error", str(exc), "nvcc"))
            return result
        result.timings_s["ptx"] = clock() - start
        report = parse_ptx(ptx_path.read_text(encoding="utf-8"))
        result.ptx = report.to_dict()
        result.files["ptx"] = str(ptx_path)
        if module.kernel_symbol not in report.entries:
            result.diagnostics.append(
                diagnostic(
                    "CAKEV-PTX003",
                    "error",
                    "PTX entry %s not found (entries: %s)" % (module.kernel_symbol, report.entries),
                    "ptx",
                )
            )
            return result
        for item in report.flagged:
            result.diagnostics.append(
                diagnostic(
                    "CAKEV-PTX001",
                    "warning",
                    "PTX uses %s x%d: %s" % (item["opcode"], item["count"], item["reason"]),
                    "ptx",
                    notes=("the verifier will report this candidate as unsupported",),
                )
            )
        required = str(contract.verification.get("required_ptx_isa", "")) or None
        if required and not report.isa_at_least(required):
            result.diagnostics.append(
                diagnostic(
                    "CAKEV-PTX002",
                    "warning",
                    "PTX ISA %s is older than the %s the verifier expects"
                    % (report.isa_version, required),
                    "ptx",
                    notes=("use a newer nvcc (CUDA 13.x emits PTX ISA 9.0)",),
                )
            )

    # 6. shared library through cake-ir's content-addressed NVCC cache
    if build_library:
        result.stage = "library"
        start = clock()
        compiler = Compiler(compiler_options or CompilerOptions(), codegen=codegen)
        try:
            artifact = compiler.compile(kernel)
        except CompilerUnavailableError as exc:
            result.diagnostics.append(diagnostic("CAKEV-ENV001", "error", str(exc), "nvcc"))
            return result
        except BuildError as exc:
            result.diagnostics.append(diagnostic("CAKEV-BUILD002", "error", str(exc), "nvcc"))
            return result
        result.timings_s["library"] = clock() - start
        if artifact.source_path.read_text(encoding="utf-8") != module.source:
            result.diagnostics.append(
                diagnostic(
                    "CAKEV-BUILD003",
                    "error",
                    "library source differs from the exported CUDA/PTX source",
                    "library",
                )
            )
            return result
        result.artifact = artifact
        result.files["library"] = str(artifact.library_path)

    result.stage = "done"
    result.ok = not result.errors
    (directory / "export.json").write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
