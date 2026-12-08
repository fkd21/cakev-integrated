"""Public entry points: ``verify`` for cake-ir schedules, ``verify_specs`` for prepared kernels."""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cake_ir import Kernel

from . import cakeir
from .cuda import BuildError
from .result import Code, Diagnostic, VerifyResult
from .spec import KernelSpec
from .volta import Volta, run_compare

DEFAULT_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class Contract:
    """What is being verified: concrete shapes for every symbol, and which outputs to compare.

    Volta executes concrete launches only, so one contract corresponds to one shape point.
    ``check`` defaults to every output array of the reference.
    """

    shapes: Mapping[str, int]
    check: Sequence[str] = field(default=())


def verify_specs(
    reference: KernelSpec,
    candidate: KernelSpec,
    *,
    check: Sequence[str] = (),
    timeout: float = DEFAULT_TIMEOUT_S,
    verify_numeric: bool = True,
    volta: Volta | None = None,
) -> VerifyResult:
    """Compare two prepared kernels. Both must have identical arrays and scalar params."""
    volta = volta or Volta.from_env()
    if reference.binding() != candidate.binding():
        diag = Diagnostic.make(
            Code.SIGNATURE_MISMATCH,
            f"{reference.label} and {candidate.label} differ in arrays or scalar params",
        )
        return VerifyResult.from_diagnostics([diag], volta_version=volta.version)
    return run_compare(
        reference,
        candidate,
        check or reference.outputs,
        timeout=timeout,
        verify_numeric=verify_numeric,
        volta=volta,
    )


def verify(
    reference: Kernel,
    candidate: Kernel,
    contract: Contract,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    work_dir: Path | None = None,
    verify_numeric: bool = True,
    symbolic_exp: bool = True,
    volta: Volta | None = None,
) -> VerifyResult:
    """Build both cake-ir schedules for ``contract`` and check them with Volta.

    Generated CUDA/PTX goes to ``work_dir`` (a temporary directory when omitted).
    ``symbolic_exp`` routes ``expf`` through Volta's ``__symexpf`` hook (see ``cakeir.symbolic_math``).
    """
    volta = volta or Volta.from_env()
    timings: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="cakev-") as tmp:
        out_dir = work_dir or Path(tmp)
        specs = []
        for role, kernel in (("reference", reference), ("candidate", candidate)):
            try:
                spec = cakeir.build(
                    kernel,
                    contract.shapes,
                    out_dir / role,
                    label=role,
                    symbolic_exp=symbolic_exp,
                    timings=timings,
                )
                specs.append(spec)
            except BuildError as exc:
                diag = Diagnostic.make(Code.BUILD_FAILED, str(exc), kernel=role)
                return VerifyResult.from_diagnostics([diag], volta_version=volta.version, timings=timings)
        result = verify_specs(
            *specs, check=contract.check, timeout=timeout, verify_numeric=verify_numeric, volta=volta
        )
    return dataclasses.replace(result, timings={**timings, **result.timings})


def acceptance_gate(result: VerifyResult) -> bool:
    """Only a proof of equivalence is accepted; every other status rejects the candidate."""
    return result.passed
