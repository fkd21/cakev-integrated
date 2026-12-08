"""Evaluation for the progress report: GPU numerical tests (config A) vs Volta via cakev (config B).

Writes three markdown tables to build/results/evaluation.md:
  1. A/B: every candidate with its ground-truth label, numerical-test results and Volta's gate.
  2. First-block gap: bugs outside CTA 0, per shape, for both configs.
  3. Verification overhead: codegen / nvcc / Volta wall time per check.
Usage: source scripts/env.sh && python scripts/evaluate.py [--quick]
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import schedules as s
from coverage import cases as coverage_cases

from cakev_verify import Contract, verify, verify_specs
from cakev_verify.cakeir import build
from cakev_verify.cuda import compile_ptx
from cakev_verify.gpu import GpuResult, GpuStatus, numerical_test
from cakev_verify.result import VerifyResult

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "build/gen/evaluate"
ADD_VARIANTS = ROOT / "tests/kernels/add_variants.cu"

Shapes = Mapping[str, int]
Oracle = Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]


def f64(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float64)


ORACLES: dict[str, Oracle] = {
    "add": lambda h: {"Out": f64(h["X"]) + f64(h["Y"])},
    "mul": lambda h: {"Out": f64(h["X"]) * f64(h["Y"])},
    "relu": lambda h: {"Out": np.maximum(f64(h["X"]), 0)},
    "silu": lambda h: {"Out": f64(h["X"]) / (1 + np.exp(-f64(h["X"])))},
}


def gemm_oracle(shapes: Shapes) -> Oracle:
    m, n, k = shapes["M"], shapes["N"], shapes["K"]
    return lambda h: {"C": (f64(h["A"]).reshape(m, k) @ f64(h["B"]).reshape(k, n)).ravel()}


@dataclass(frozen=True)
class Candidate:
    """One candidate kernel: ground truth, how to build it, which shapes each config uses."""

    name: str
    truth: str  # "correct" or the injected bug
    reference: object  # cake_ir.Kernel
    verify_shapes: tuple[Shapes, ...]  # contract set for Volta (gate = all EQUIVALENT)
    large_shape: Shapes  # extra multi-CTA shape for the numerical test
    kernel: object | None = None  # cake-ir candidate schedule, or None for a hand-written entry
    entry: str | None = None  # entry in tests/kernels/add_variants.cu
    op: str = "add"  # oracle; "gemm" for matrix multiply
    rtol: float = 1e-5

    def oracle(self, shapes: Shapes) -> Oracle:
        return gemm_oracle(shapes) if self.op == "gemm" else ORACLES[self.op]

    def atol(self, shapes: Shapes) -> float:
        return 1e-4 * shapes["K"] if self.op == "gemm" else 1e-6


def candidates() -> list[Candidate]:
    elem = ({"N": 1024}, {"N": 1000})  # one full CTA tile + a tail shape
    big = {"N": (1 << 20) + 500}
    gemm16, gemm_big = (
        ({"M": 16, "N": 16, "K": 16}, {"M": 20, "N": 20, "K": 20}),
        {"M": 260, "N": 260, "K": 260},
    )
    wmma, wmma_big = ({"M": 16, "N": 16, "K": 32},), {"M": 256, "N": 256, "K": 256}

    def hand(entry: str, truth: str) -> Candidate:
        return Candidate(entry, truth, s.add_256x4, elem, big, entry=entry)

    return [
        # --- hand-written candidates against cake-ir's f32_add (256 threads x 4) ---
        hand("add_ok", "correct"),
        hand("add_smem_sync", "correct"),
        hand("add_wrong_op", "wrong operator"),
        hand("add_wrong_index", "wrong index"),
        hand("add_off_by_one", "off-by-one bound"),
        hand("add_no_tail_guard", "missing tail guard"),
        hand("add_smem_race", "missing barrier (race)"),
        hand("add_split_barrier", "divergent barriers (deadlock)"),
        hand("add_wrong_after_cta0", "wrong for blockIdx > 0"),
        hand("add_wrong_last_cta", "wrong in last CTA"),
        # --- cake-ir schedule candidates ---
        Candidate("add 512x2", "correct", s.add_256x4, elem, big, kernel=s.add_512x2),
        Candidate("add 128x4", "correct", s.add_256x4, elem, big, kernel=s.add_128x4),
        Candidate("mul instead of add", "wrong operator", s.add_256x4, elem, big, kernel=s.mul_256x4),
        Candidate("relu 512x2", "correct", s.relu_256x4, elem, big, kernel=s.relu_512x2, op="relu"),
        Candidate("silu 512x2", "correct", s.silu_256x4, elem, big, kernel=s.silu_512x2, op="silu"),
        Candidate("SIMT GEMM tile 8", "correct", s.simt_t16, gemm16, gemm_big, kernel=s.simt_t8, op="gemm"),
        Candidate("WMMA GEMM 1x1 warps", "correct", s.wmma_2x2, wmma, wmma_big, kernel=s.wmma_1x1, op="gemm"),
    ]


class Runner:
    def __init__(self, timeout: float, quick: bool) -> None:
        self.timeout, self.quick = timeout, quick
        GEN.mkdir(parents=True, exist_ok=True)
        self.variants_ptx = compile_ptx(ADD_VARIANTS, GEN / "add_variants.ptx")
        self.timings: list[dict[str, float]] = []

    def _dir(self, *parts: object) -> Path:
        return GEN.joinpath(*(str(p).replace(" ", "_") for p in parts))

    def volta(self, c: Candidate, shapes: Shapes) -> VerifyResult:
        if c.kernel is not None:
            result = verify(
                c.reference,
                c.kernel,
                Contract(shapes),
                timeout=self.timeout,
                work_dir=self._dir(c.name, *shapes.values()),
            )
            self.timings.append(result.timings)
            return result
        ref = build(c.reference, shapes, self._dir("ref", c.reference.name, *shapes.values()))
        cand = dataclasses.replace(ref, label=c.entry, ptx=self.variants_ptx, entry=c.entry)
        return verify_specs(ref, cand, timeout=self.timeout)

    def gpu(self, c: Candidate, shapes: Shapes, sanitizer: str | None = None) -> GpuResult:
        out = self._dir("gpu", c.name, *shapes.values())
        if c.kernel is not None:  # production build: plain expf, no Volta hook
            spec = build(c.kernel, shapes, out, symbolic_exp=False)
        else:
            ref = build(c.reference, shapes, out, symbolic_exp=False)
            spec = dataclasses.replace(ref, ptx=self.variants_ptx, entry=c.entry)
        return numerical_test(
            spec, c.oracle(shapes), rtol=c.rtol, atol=c.atol(shapes), timeout=20, sanitizer=sanitizer
        )


def gpu_cell(results: list[GpuResult]) -> str:
    bad = [r for r in results if not r.passed]
    if not bad:
        return "PASS"
    r = bad[0]
    return f"**{r.status}**" + (f" ({r.mismatches} elems)" if r.status is GpuStatus.FAIL else "")


def volta_cell(results: list[VerifyResult]) -> str:
    bad = [r for r in results if not r.passed]
    if not bad:
        return "EQUIVALENT"
    d = bad[0].diagnostics[0].code if bad[0].diagnostics else ""
    return f"**{bad[0].status}** ({d})"


def fmt(shapes: Shapes) -> str:
    return ",".join(f"{k}={v}" for k, v in shapes.items())


# --- Section 1: A/B table ---
def ab_table(run: Runner) -> list[str]:
    rows = [
        "| Candidate | Ground truth | A: numeric @ verify shapes | A: numeric @ large shape "
        "| A+: memcheck/racecheck | B: Volta gate | Reading |",
        "|" + " --- |" * 7,
    ]
    for c in candidates():
        print(f"[A/B] {c.name}", flush=True)
        a_small = [run.gpu(c, sh) for sh in c.verify_shapes]
        a_large = [run.gpu(c, c.large_shape)]
        a_san = (
            []
            if run.quick
            else [run.gpu(c, sh, tool) for sh in c.verify_shapes for tool in ("memcheck", "racecheck")]
        )
        b = [run.volta(c, sh) for sh in c.verify_shapes]
        numeric_ok = all(r.passed for r in a_small + a_large)
        volta_ok = all(r.passed for r in b)
        correct = c.truth == "correct"
        if correct and volta_ok:
            reading = "both accept"
        elif correct:
            reading = "Volta rejects a correct candidate (false alarm)"
        elif not volta_ok and numeric_ok:
            reading = "**numeric misses, Volta catches**"
        elif volta_ok and not numeric_ok:
            reading = "**Volta misses, numeric catches**"
        elif volta_ok:
            reading = "**both miss**"
        else:
            reading = "both catch"
        rows.append(
            f"| {c.name} | {c.truth} | {gpu_cell(a_small)} | {gpu_cell(a_large)} "
            f"| {gpu_cell(a_san) if a_san else 'n/a'} | {volta_cell(b)} | {reading} |"
        )
    return rows


# --- Section 2: first-block gap ---
def gap_table(run: Runner) -> list[str]:
    rows = ["| Candidate | Shape | CTAs | B: Volta | A: numeric |", "|" + " --- |" * 5]
    by_name = {c.name: c for c in candidates()}
    for name in ("add_wrong_after_cta0", "add_wrong_last_cta"):
        c = by_name[name]
        for n in (1024, 1000, 4096, 4096 + 500):
            print(f"[gap] {name} N={n}", flush=True)
            shapes = {"N": n}
            b, a = run.volta(c, shapes), run.gpu(c, shapes)
            rows.append(f"| {name} | N={n} | {-(-n // 1024)} | {volta_cell([b])} | {gpu_cell([a])} |")
    return rows


# --- Section 3: verification overhead ---
def overhead_table(run: Runner) -> list[str]:
    for case in coverage_cases():
        print(f"[overhead] {case.name}", flush=True)
        result = verify(
            case.reference, case.candidate, Contract(case.shapes), timeout=run.timeout,
            work_dir=run._dir("overhead", case.name), symbolic_exp=case.symbolic_exp,
        )  # fmt: skip
        run.timings.append(result.timings)
    complete = [t for t in run.timings if "volta_s" in t]
    rows = [
        f"Checks that reached Volta: {len(complete)}.",
        "",
        "| Stage | Mean (s) | Min (s) | Max (s) |",
        "| --- | --- | --- | --- |",
    ]
    totals = [sum(t.values()) for t in complete]
    for stage, values in (
        ("cake-ir codegen (both kernels)", [t["codegen_s"] for t in complete]),
        ("nvcc -ptx (both kernels)", [t["nvcc_s"] for t in complete]),
        ("Volta compare", [t["volta_s"] for t in complete]),
        ("total", totals),
    ):
        rows.append(f"| {stage} | {statistics.mean(values):.3f} | {min(values):.3f} | {max(values):.3f} |")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build/results/evaluation.md")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--quick", action="store_true", help="skip the compute-sanitizer runs")
    args = parser.parse_args()

    run = Runner(args.timeout, args.quick)
    sections = [
        ("A/B: numerical tests vs Volta", ab_table(run)),
        ("First-block gap", gap_table(run)),
        ("Verification overhead", overhead_table(run)),
    ]
    text = "\n\n".join(f"## {title}\n\n" + "\n".join(rows) for title, rows in sections) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print("\n" + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
