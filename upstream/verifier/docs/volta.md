# Volta: input requirements and limits

What Volta (`third_party/volta`, commit `c091559`) needs and what it cannot do, as found while
building cakev. See also Volta's own README.

## Inputs

- **PTX**: tested with ISA 8.7 (nvcc 12.8) through 9.3 (Volta's corpus, nvcc 13.3);
  `.target sm_80`, `.address_size 64`.
- **Kernel**: `--kernel1/--kernel2` take the exact entry name (`extern "C"` or mangled).
- **Launch**: concrete `-b`/`-g`, plus `--block2/--grid2` for the second kernel. Only **CTA 0** is
  executed; the grid matters only through `%nctaid`.
- **Arrays**: `--array name:base:elem_bytes:len:in|out|inout|index`, shared by both kernels.
- **Params**: `--param` in declaration order: `int:N`, `float:x`, `sym:name`, `ptr:array`, also
  shared by both kernels.
- **Outputs**: `--check-array`; both kernels must write the same elements of each in CTA 0.

## Supported

- Structured CTAs: branches and addresses depend only on thread/block ids and concrete params; no
  recursion.
- Barriers: `bar.sync 0` (`__syncthreads`), `bar.warp.sync`, `shfl.sync`, `mma.sync`, `wmma.*`,
  `ldmatrix`.
- Math over the reals: complete for `+ - * /` and `exp` (via `__symexpf`); restricted `max`/`min`;
  `sqrt`, `log`, `abs`, `select` and bitwise ops are opaque (sound, incomplete).

## Not supported (found)

| What | Effect |
|---|---|
| nvcc's `expf` lowering (`ex2.approx`) | `lowering failed: Unsupported instruction: Ex2`; cakev rewrites to `__symexpf` |
| named barriers (`bar.sync id, count`) | `lowering failed: Unsupported instruction: bar.sync` |
| `mbarrier`/arrive, TMA (`cp.async.bulk`), `wgmma`, `tcgen05` | unsupported (per Volta's README) |
| data-dependent addresses or branches | `... is symbolic ...; not a structured-CTA` |

Not flagged: `__syncthreads()` at two places in divergent code is one barrier (`bar.sync 0`), which
matches PTX semantics.

## Known gaps for CAKE-V

1. **CTA-0-only comparison.** If two schedules cover different elements per CTA (block size, vector
   width, tile size), Volta stops with `output shape mismatch` (cakev: UNSUPPORTED /
   FOOTPRINT_MISMATCH), even when they are equivalent. Workarounds: use shapes equal to the smaller
   tile, or keep the tile fixed across the change. Extending Volta to several CTAs is deferred until
   after the progress report.
2. **Partial coverage with grid > 1.** Only CTA 0 is checked; a partial last CTA or
   `blockIdx`-dependent code (split-K) is only partly verified.
3. **Concrete shapes.** One run per shape point; tail bugs only show with a partial last tile.
4. **Mixed precision.** Kernels with different array dtypes (WMMA f16 vs SIMT f32) cannot be
   compared directly.
5. **Resources.** Attention-size kernels can need tens of GiB; with 7 GiB use
   `--recycle-terms 250000` and `ulimit -v`.
6. **Not yet tried:** the Z3 backend, CUTLASS kernels, running cake-ir kernels on the GPU.
