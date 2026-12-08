"""Coverage experiment: which cake-ir kernels and schedule changes Volta can verify.

Runs every case through ``cakev.verify`` and writes a markdown table (default
build/results/coverage.md). Usage: ``source scripts/env.sh && python scripts/coverage.py``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import schedules as s

from cakev_verify import Contract, Status, verify
from cakev_verify.cakeir import load_schedule

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    reference: object  # cake_ir.Kernel
    candidate: object
    shapes: dict[str, int]
    expected: Status
    note: str = ""
    symbolic_exp: bool = True


def cases() -> list[Case]:
    E, NE, UNSUP, ERR = Status.EQUIVALENT, Status.NOT_EQUIVALENT, Status.UNSUPPORTED, Status.ERROR
    cutlass = load_schedule(str(ROOT / "third_party/cake-ir/examples/gemm.py:f16_gemm_cutlass"))
    return [
        # --- elementwise ---
        Case("add self", s.add_256x4, s.add_256x4, {"N": 1024}, E),
        Case("add 256x4 vs 512x2", s.add_256x4, s.add_512x2, {"N": 1024}, E, "same 1024-element CTA tile"),
        Case("add 256x4 vs 128x4", s.add_256x4, s.add_128x4, {"N": 1024}, UNSUP, "CTA tiles 1024 vs 512"),
        Case("add 256x4 vs 128x4, N=512", s.add_256x4, s.add_128x4, {"N": 512}, E, "N = smaller tile"),
        Case("add 256x4 vs 128x8", s.add_256x4, s.add_128x8, {"N": 1024}, ERR, "cake-ir: width <= 4"),
        Case("add self, tail N=1000", s.add_256x4, s.add_256x4, {"N": 1000}, E),
        Case("add self, N=4096", s.add_256x4, s.add_256x4, {"N": 4096}, E, "grid 4: only CTA 0 checked"),
        Case("add vs mul", s.add_256x4, s.mul_256x4, {"N": 1024}, NE, "negative control"),
        Case("mul 256x4 vs 512x2", s.mul_256x4, s.mul_512x2, {"N": 1024}, E),
        Case("relu 256x4 vs 512x2", s.relu_256x4, s.relu_512x2, {"N": 1024}, E, "fmaxf"),
        Case("silu 256x4 vs 512x2", s.silu_256x4, s.silu_512x2, {"N": 1024}, E, "expf via __symexpf"),
        Case(
            "silu self, plain expf",
            s.silu_256x4,
            s.silu_256x4,
            {"N": 1024},
            UNSUP,
            "nvcc expf lowers to ex2.approx",
            symbolic_exp=False,
        ),
        # --- SIMT GEMM ---
        Case("simt t16 self, 16^3", s.simt_t16, s.simt_t16, {"M": 16, "N": 16, "K": 16}, E),
        Case("simt t16 self, K=64", s.simt_t16, s.simt_t16, {"M": 16, "N": 16, "K": 64}, E, "4 k-tiles"),
        Case("simt t16 self, tail 20^3", s.simt_t16, s.simt_t16, {"M": 20, "N": 20, "K": 20}, E),
        Case(
            "simt t16 vs t8, 16^3", s.simt_t16, s.simt_t8, {"M": 16, "N": 16, "K": 16}, UNSUP, "tiles differ"
        ),
        Case(
            "simt t16 vs t8, M=N=8", s.simt_t16, s.simt_t8, {"M": 8, "N": 8, "K": 16}, E, "N = smaller tile"
        ),
        # --- WMMA GEMM ---
        Case("wmma 2x2 self, 32x32x16", s.wmma_2x2, s.wmma_2x2, {"M": 32, "N": 32, "K": 16}, E),
        Case("wmma 2x2 vs 1x1, 16x16x32", s.wmma_2x2, s.wmma_1x1, {"M": 16, "N": 16, "K": 32}, E),
        Case("wmma vs simt", s.wmma_2x2, s.simt_t16, {"M": 16, "N": 16, "K": 16}, ERR, "f16 vs f32 inputs"),
        # --- CUTLASS ---
        Case("cutlass self", cutlass, cutlass, {"M": 128, "N": 128, "K": 32}, ERR, "no launch model"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/results/coverage.md")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build/gen/coverage")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    rows = [
        "| Case | Shapes | Expected | Result | Diagnostic | Elements | Time (s) | Note |",
        "|" + " --- |" * 8,
    ]
    unexpected = 0
    for i, case in enumerate(cases()):
        result = verify(
            case.reference,
            case.candidate,
            Contract(case.shapes),
            timeout=args.timeout,
            work_dir=args.work_dir / f"{i:02d}",
            symbolic_exp=case.symbolic_exp,
        )
        ok = result.status is case.expected
        unexpected += not ok
        diag = result.diagnostics[0] if result.diagnostics else None
        detail = f"{diag.code}: {diag.message.splitlines()[0][:90]}" if diag else ""
        shapes = ", ".join(f"{k}={v}" for k, v in case.shapes.items())
        mark = "" if ok else " (unexpected)"
        rows.append(
            f"| {case.name} | {shapes} | {case.expected} | {result.status}{mark} | {detail} "
            f"| {result.elements_checked or ''} | {result.runtime_s:.2f} | {case.note} |"
        )
        print(f"{case.name:32s} {result.status:15s}{mark} {detail}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(rows) + "\n")
    print(f"\n{len(rows) - 2} cases, {unexpected} unexpected; table written to {args.out}")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
