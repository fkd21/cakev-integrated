# Results: GPU numerical tests vs Volta

Produced by `python scripts/evaluate.py` (after `source scripts/env.sh`) on 2026-11-11, on an RTX 3050
Laptop (sm_86) under WSL. The raw tables land in `build/results/evaluation.md`.

## Setup

- **Config A (numerical test)**: the candidate's production PTX (plain `expf`) runs once on the GPU on
  uniform random inputs in [-1, 1). Outputs are pre-filled with NaN, compared element-wise with a
  NumPy float64 oracle (rtol 1e-5, atol 1e-6; GEMM atol 1e-4·K). Buffers have exactly the declared
  sizes. Shapes: the verification shapes, plus one large multi-CTA shape with a tail
  (elementwise N = 2^20 + 500, GEMM 256–260). Runner: `cakev/gpu.py`, CUDA driver API via ctypes;
  each launch in a child process with a 20 s timeout.
- **Config A+**: the same, under `compute-sanitizer` memcheck and racecheck, at the verification
  shapes.
- **Config B (Volta)**: `cakev` with the gate "EQUIVALENT at every verification shape". Verification
  shapes: elementwise N = 1024 (one CTA tile) and N = 1000 (tail); SIMT GEMM 16³ and 20³; WMMA 16×16×32.
- cake-ir's own GPU check (`gpu_smoke.py`) cannot run here: it needs PyTorch and refuses any device
  that is not exactly sm_80. The driver JIT-compiles our sm_80 PTX for sm_86 instead.

## A/B table

| Candidate | Ground truth | A: numeric (verify shapes) | A: numeric (large) | A+: sanitizers | B: Volta gate | Reading |
|---|---|---|---|---|---|---|
| add_ok | correct | PASS | PASS | PASS | EQUIVALENT | both accept |
| add_smem_sync | correct | PASS | PASS | PASS | EQUIVALENT | both accept |
| add_wrong_op | wrong operator | FAIL | FAIL | FAIL | NOT_EQUIVALENT | both catch |
| add_wrong_index | wrong index | FAIL | FAIL | FAIL | NOT_EQUIVALENT | both catch |
| add_off_by_one | off-by-one bound | PASS | PASS | memcheck error | UNSAFE (OUT_OF_BOUNDS) | **numeric misses, Volta catches** |
| add_no_tail_guard | missing tail guard | PASS | PASS | memcheck error | UNSAFE (OUT_OF_BOUNDS) | **numeric misses, Volta catches** |
| add_smem_race | missing barrier | PASS | PASS | racecheck error | RACE | **numeric misses, Volta catches** |
| add_split_barrier | divergent barriers | HANG | HANG | HANG | DEADLOCK | both catch |
| add_wrong_after_cta0 | wrong for blockIdx > 0 | PASS | FAIL | PASS | EQUIVALENT | **Volta misses, numeric catches** |
| add_wrong_last_cta | wrong in last CTA | FAIL | FAIL | FAIL | NOT_EQUIVALENT | both catch |
| add 512×2 (cake-ir) | correct | PASS | PASS | PASS | EQUIVALENT | both accept |
| add 128×4 (cake-ir) | correct | PASS | PASS | PASS | UNSUPPORTED (FOOTPRINT_MISMATCH) | **Volta false alarm** |
| mul instead of add (cake-ir) | wrong operator | FAIL | FAIL | FAIL | NOT_EQUIVALENT | both catch |
| relu 512×2 (cake-ir) | correct | PASS | PASS | PASS | EQUIVALENT | both accept |
| silu 512×2 (cake-ir) | correct | PASS | PASS | PASS | EQUIVALENT | both accept |
| SIMT GEMM tile 8 (cake-ir) | correct | PASS | PASS | PASS | UNSUPPORTED (FOOTPRINT_MISMATCH) | **Volta false alarm** |
| WMMA GEMM 1×1 warps (cake-ir) | correct | PASS | PASS | PASS | EQUIVALENT | both accept |

Of 9 buggy candidates, plain numerical tests catch 6, Volta catches 8, and sanitizer-augmented tests
catch 8. Of 8 correct candidates, the numerical tests accept all, and Volta accepts 6.

## First-block gap

| Candidate | Shape | CTAs | Volta | Numeric |
|---|---|---|---|---|
| wrong for blockIdx > 0 | N=1024 | 1 | EQUIVALENT | PASS |
| wrong for blockIdx > 0 | N=1000 | 1 | EQUIVALENT | PASS |
| wrong for blockIdx > 0 | N=4096 | 4 | EQUIVALENT | FAIL (3072 elements) |
| wrong for blockIdx > 0 | N=4596 | 5 | EQUIVALENT | FAIL (3572 elements) |
| wrong in last CTA | N=1024 | 1 | NOT_EQUIVALENT | FAIL |
| wrong in last CTA | N=1000 | 1 | NOT_EQUIVALENT | FAIL |
| wrong in last CTA | N=4096 | 4 | EQUIVALENT | FAIL (1024 elements) |
| wrong in last CTA | N=4596 | 5 | EQUIVALENT | FAIL (500 elements) |

Mitigations: single-CTA shapes (one tile, or a tail shape smaller than a tile) make the last CTA
CTA 0, so Volta catches last-CTA bugs. No shape choice helps for code that differs only for
`blockIdx > 0`: Volta never executes it. That needs multi-CTA execution in Volta, or a numerical
test at a multi-CTA shape.

## Verification overhead

31 checks that reached Volta (the coverage cases plus the cake-ir candidates above):

| Stage | Mean (s) | Min (s) | Max (s) |
|---|---|---|---|
| cake-ir codegen (both kernels) | 0.042 | 0.023 | 0.077 |
| nvcc -ptx (both kernels) | 1.047 | 0.972 | 1.152 |
| Volta compare | 0.069 | 0.039 | 0.154 |
| total | 1.159 | 1.065 | 1.303 |

About 90% of a check is nvcc; Volta itself takes under 0.2 s on these kernels. For comparison, one
GPU numerical run takes about 2 s on this machine, mostly process start and CUDA initialization.

## Reading

- **Where Volta adds value**: memory-safety and synchronization bugs that leave the outputs correct on
  a real GPU (overrun into allocation padding, races between threads of one warp). Plain numerical
  tests pass them; Volta rejects them with a precise diagnostic. compute-sanitizer also finds them,
  but only when the shape exercises the bug (in a probe run, memcheck passed the off-by-one kernel at
  N = 2^20, a multiple of the tile, where the overrun never happens).
- **Where Volta falls short**: anything outside CTA 0 is invisible (blockIdx-dependent bugs), and
  correct schedules that change the per-CTA tile are rejected as UNSUPPORTED rather than proved.
- **Practical gate**: Volta at single-CTA shapes (one tile + one tail) plus a numerical test at a
  multi-CTA shape catches all 9 bugs in this table; each catches what the other misses. The two
  false alarms remain until Volta compares more than CTA 0.

## Verification assumptions

- Equivalence is over the reals: floating-point rounding, reassociation and overflow are not modeled.
- Only CTA 0 is executed; all CTAs are assumed to run the same code.
- Shapes are concrete: each verdict holds for the verified shapes only.
- For verification builds, `expf` is replaced by Volta's symbolic `__symexpf`; the GPU runs the
  production build with nvcc's `expf`.
- The candidates here are small and mostly hand-made; they show the kinds of differences, not their
  frequency in CAKE-generated kernels.
