"""Bridge compiler VerificationJob JSON to Lusen's real Volta adapter.

Only single-CTA contracts are accepted: unmodified Volta checks CTA 0.
Never promote a partial proof of a multi-CTA kernel to full equivalence.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys

from .spec import Array, ArrayKind, KernelSpec, Param
from .volta import run_compare

STATUS = {
    "EQUIVALENT": "equivalent", "NOT_EQUIVALENT": "inequivalent",
    "RACE": "race", "DEADLOCK": "deadlock", "UNSAFE": "inequivalent",
    "UNSUPPORTED": "unsupported", "TIMEOUT": "timeout", "ERROR": "error",
}

def check_job(job: dict) -> dict:
    a = job["annotations"]
    if math.prod(a["grid_dim"]) != 1:
        return {"verdict": "unsupported", "diagnostics": [{
            "code": "PARTIAL_CTA_COVERAGE",
            "message": "Volta checks CTA 0 only; this multi-CTA contract is not proved.",
        }]}
    arrays = tuple(Array(p["name"], 4, math.prod(p["shape"]),
                         ArrayKind.IN if p["role"] == "input" else ArrayKind.OUT)
                   for p in a["ptx_parameters"])
    params = tuple(Param("ptr", p["name"]) for p in sorted(
        a["ptx_parameters"], key=lambda p: p["ptx_param_index"]))
    block = tuple(a["block_dim"])
    specs = [KernelSpec(role, Path(job[role + "_ptx"]), job[role + "_entry"],
                        tuple(a.get(role + "_block_dim", block)), (1, 1, 1), arrays, params)
             for role in ("reference", "candidate")]
    result = run_compare(*specs, a["outputs"], timeout=job.get("timeout_s", 120))
    raw = result.to_dict()
    verdict = STATUS.get(str(result.status), "unknown")
    if any(str(d.code) == "OUT_OF_BOUNDS" for d in result.diagnostics):
        verdict = "out_of_bounds"
    return {"verdict": verdict, "diagnostics": raw["diagnostics"], "details": raw,
            "coverage": "all CTAs of this single-CTA fixed-shape contract"}

def main():
    try:
        result = check_job(json.loads(Path(sys.argv[1]).read_text()))
    except Exception as exc:
        result = {"verdict": "error", "diagnostics": [{"code": "ADAPTER_ERROR", "message": str(exc)}]}
    print(json.dumps(result))

if __name__ == "__main__":
    main()
