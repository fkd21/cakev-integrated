"""Real PTX and Volta backends for the original schedule-search agent.

This path deliberately fails closed for multiple CTAs. Use small workloads
for complete proofs; large GEMM remains a numerical/performance experiment.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

from cakev_verify.cakeir import launch, _extent, _ARRAY_KIND
from cakev_verify.cuda import compile_ptx, parse_signature, bind_params
from cakev_verify.spec import Array, ArrayKind, KernelSpec, Param
from cakev_verify.volta import run_compare
from .types import StageResult, Status

class NvccPtxExporter:
    def export(self, kernel, cuda_source, out_dir):
        try:
            import re
            source = cuda_source.read_text()
            entry = re.search(r"__global__\s+void\s+(\w+)\s*\(", source).group(1)
            shapes = {d.name: d.minimum for p in kernel.parameters for d in p.type.shape if hasattr(d, "name")}
            arrays = tuple(Array(p.name, p.type.dtype.bits // 8,
                                math.prod(_extent(p.type, shapes)), _ARRAY_KIND[p.access])
                           for p in kernel.parameters)
            ints = {**shapes, "numel": next(a.length for a in arrays if a.kind.is_output)}
            params = bind_params(parse_signature(source, entry), arrays, ints)
            block, grid = launch(kernel, shapes)
            target = kernel.target.name if hasattr(kernel.target, "name") else str(kernel.target)
            ptx = compile_ptx(cuda_source, out_dir / "kernel.ptx", arch=target)
            spec = {"entry": entry, "block": block, "grid": grid,
                    "arrays": [dict(name=a.name, elem_bytes=a.elem_bytes, length=a.length, kind=a.kind) for a in arrays],
                    "params": [dict(kind=p.kind, value=p.value) for p in params]}
            ptx.with_suffix(".spec.json").write_text(json.dumps(spec))
            return StageResult("ptx", Status.PASSED, artifacts={"ptx": ptx.name})
        except Exception as exc:
            return StageResult("ptx", Status.ERROR, [{"code": "PTX_EXPORT", "message": str(exc)}])

class VoltaEquivalenceChecker:
    def check(self, reference_ptx, candidate_ptx, workload, out_dir):
        try:
            specs=[]
            for label, ptx in (("reference", reference_ptx), ("candidate", candidate_ptx)):
                data=json.loads(ptx.with_suffix(".spec.json").read_text())
                if math.prod(data["grid"]) != 1:
                    return StageResult("equivalence", Status.UNPROVED, [{"code": "PARTIAL_CTA_COVERAGE",
                        "message": "Full-grid equivalence is unavailable: Volta only checks CTA 0."}])
                specs.append(KernelSpec(label, ptx, data["entry"], tuple(data["block"]), tuple(data["grid"]),
                    tuple(Array(**{**a, "kind": ArrayKind(a["kind"])}) for a in data["arrays"]),
                    tuple(Param(**p) for p in data["params"])))
            if specs[0].binding() != specs[1].binding():
                raise ValueError("reference and candidate bindings differ")
            result=run_compare(*specs, specs[0].outputs, timeout=120)
            status = (Status.PASSED if result.passed else Status.UNPROVED
                      if str(result.status) in ("UNSUPPORTED", "TIMEOUT") else Status.ERROR
                      if str(result.status) == "ERROR" else Status.FAILED)
            (out_dir / "volta.json").write_text(result.to_json())
            return StageResult("equivalence", status, result.to_dict()["diagnostics"],
                               {"volta": "volta.json"}, seconds=result.runtime_s)
        except Exception as exc:
            return StageResult("equivalence", Status.ERROR, [{"code": "VOLTA_ADAPTER", "message": str(exc)}])
