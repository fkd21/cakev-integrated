"""FP32 numerical test on the GPU (the baseline correctness check, config A).

VOLTA reasons over real numbers, so this test stays in every configuration to
cover floating-point behaviour. Outputs are poisoned with NaN before launch so
skipped writes cannot pass by reusing stale values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

from .contracts import KernelContract


@dataclass
class NumericReport:
    passed: bool
    checked: int
    mismatches: int = 0
    unwritten: int = 0
    max_abs_error: float = 0.0
    max_rel_error: float = 0.0
    first_bad_index: Optional[int] = None
    seed: int = 0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_inputs(contract: KernelContract, seed: Optional[int] = None) -> Dict[str, Any]:
    import torch

    seed = int(contract.numeric.get("seed", 0) if seed is None else seed)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return {
        name: torch.randn(
            contract.numel, generator=generator, device="cuda", dtype=torch.float32
        )
        for name in contract.inputs
    }


def numeric_check(
    runtime: Any,
    contract: KernelContract,
    seed: Optional[int] = None,
    inputs: Optional[Mapping[str, Any]] = None,
) -> NumericReport:
    """Launch ``runtime`` (a cake_ir.RuntimeKernel) once and compare to the reference."""
    import torch

    seed = int(contract.numeric.get("seed", 0) if seed is None else seed)
    tensors = dict(inputs) if inputs is not None else make_inputs(contract, seed)
    output = torch.full((contract.numel,), float("nan"), device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream()
    try:
        runtime.launch({**tensors, contract.output: output}, {}, stream=stream)
        torch.cuda.synchronize()
    except Exception as exc:  # launch errors and device faults are a failed test
        return NumericReport(False, contract.numel, seed=seed, error=repr(exc))

    expected = contract.reference(*(tensors[name] for name in contract.inputs))
    rtol = float(contract.numeric.get("rtol", 1e-5))
    atol = float(contract.numeric.get("atol", 1e-6))
    unwritten = torch.isnan(output) & ~torch.isnan(expected)
    diff = (output - expected).abs()
    tolerance = atol + rtol * expected.abs()
    bad = unwritten | (diff > tolerance)
    finite = ~torch.isnan(diff)
    max_abs = float(diff[finite].max().item()) if bool(finite.any()) else 0.0
    rel = diff / expected.abs().clamp_min(1e-30)
    max_rel = float(rel[finite].max().item()) if bool(finite.any()) else 0.0
    mismatches = int(bad.sum().item())
    first_bad = int(torch.nonzero(bad)[0].item()) if mismatches else None
    return NumericReport(
        passed=mismatches == 0,
        checked=contract.numel,
        mismatches=mismatches,
        unwritten=int(unwritten.sum().item()),
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        first_bad_index=first_bad,
        seed=seed,
    )
