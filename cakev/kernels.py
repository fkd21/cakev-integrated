"""Build cake-ir IR for a contract + schedule (+ optional rewrites)."""

from __future__ import annotations

import hashlib
import json
from typing import Optional, Sequence, Union

from cake_ir import Access, DType, Kernel, RoleKind, ScheduleBuilder
from cake_ir.targets import Target

from .contracts import KernelContract, ScheduleParams
from .targets import resolve_target

_DTYPES = {"f32": DType.F32}


def candidate_id(
    kernel: str, params: ScheduleParams, rewrites: Sequence[str] = (), target: str = ""
) -> str:
    payload = {
        "kernel": kernel,
        "schedule": params.to_dict(),
        "rewrites": list(rewrites),
        "target": target,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def build_kernel(
    contract: KernelContract,
    params: ScheduleParams,
    rewrites: Sequence[str] = (),
    target: Optional[Union[str, Target]] = None,
) -> Kernel:
    """Return the immutable cake-ir Kernel for this candidate.

    Shapes are static (fixed-shape contract). The schedule and rewrites are
    recorded in IR metadata, so they are part of the IR digest and of the
    generated kernel symbol.
    """
    resolved = target if isinstance(target, Target) else resolve_target(target)
    builder = ScheduleBuilder(
        contract.kernel,
        resolved,
        num_warps=params.num_warps,
        block_dim=(params.threads, 1, 1),
        metadata={
            "cakev": {
                "contract": contract.kernel,
                "schedule": params.to_dict(),
                "rewrites": list(rewrites),
            }
        },
    )
    dtype = _DTYPES[contract.dtype]
    handles = {}
    for arg in contract.arguments:
        access = Access.WRITE if arg.role == "output" else Access.READ
        handles[arg.name] = builder.parameter(
            arg.name, arg.shape, dtype, access, alignment=arg.alignment
        )
    worker = builder.role("worker", tuple(range(params.num_warps)), RoleKind.GENERIC)
    builder.elementwise(
        contract.op,
        [handles[name] for name in contract.inputs],
        handles[contract.output],
        role=worker,
        vector_width=params.vector_width,
    )
    return builder.build()
