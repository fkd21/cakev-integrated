# Coverage: which cake-ir kernels Volta can verify

`python scripts/coverage.py` (after `source scripts/env.sh`) runs 21 cases through cakev and writes
the full table to `build/results/coverage.md`. Results on 2026-11-10: every case matches its
expected status; each Volta run takes 0.03–0.15 s.

| Case | Shapes | Result | Why |
|---|---|---|---|
| add self; add 256×4 vs 512×2 | N=1024 | EQUIVALENT | same 1024-element CTA tile |
| add 256×4 vs 128×4 | N=1024 | UNSUPPORTED (FOOTPRINT_MISMATCH) | CTA-0 tiles 1024 vs 512 |
| add 256×4 vs 128×4 | N=512 | EQUIVALENT | N = smaller tile |
| add 256×4 vs 128×8 | — | ERROR (BUILD_FAILED) | cake-ir allows vector width 1, 2 or 4 |
| add self, tail | N=1000 | EQUIVALENT | |
| add self | N=4096 | EQUIVALENT | grid 4, only CTA 0 (1024 elements) checked |
| add vs mul | N=1024 | NOT_EQUIVALENT | negative control |
| mul, relu 256×4 vs 512×2 | N=1024 | EQUIVALENT | relu = `fmaxf` |
| silu 256×4 vs 512×2 | N=1024 | EQUIVALENT | with the `__symexpf` rewrite |
| silu self, plain `expf` | N=1024 | UNSUPPORTED (UNSUPPORTED_PTX) | `ex2.approx` not modeled |
| SIMT GEMM t16 self | 16³; K=64; 20³ | EQUIVALENT | incl. k-loop and tail |
| SIMT t16 vs t8 | 16³ | UNSUPPORTED (FOOTPRINT_MISMATCH) | tiles 256 vs 64 elements |
| SIMT t16 vs t8 | M=N=8, K=16 | EQUIVALENT | |
| WMMA 2×2 self; 2×2 vs 1×1 warps | 32×32×16; 16×16×32 | EQUIVALENT | `wmma.*` supported |
| WMMA vs SIMT | 16³ | ERROR (SIGNATURE_MISMATCH) | f16 vs f32 inputs |
| CUTLASS self | 128×128×32 | ERROR (BUILD_FAILED) | no CUTLASS headers; template kernel has no launch model |

Schedules are defined in `scripts/schedules.py`; cases in `scripts/coverage.py`.
