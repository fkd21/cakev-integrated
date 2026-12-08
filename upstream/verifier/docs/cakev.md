# cakev: the verification wrapper

`cakev` checks a candidate cake-ir schedule against a reference schedule with Volta and returns a
structured result. Volta is used unmodified: cakev builds the command line, runs it under a timeout
and classifies its output.

## API

```python
from cakev import Contract, verify

result = verify(reference, candidate, Contract(shapes={"N": 1024}, check=("Out",)), timeout=120)
result.status  # a Status (below)
result.passed  # the acceptance gate: True only for EQUIVALENT
result.to_json()  # everything below as JSON
```

- `reference`, `candidate`: cake-ir `Kernel` objects (schedules).
- `Contract.shapes`: a concrete value for every shape symbol. Volta executes concrete launches
  only, so one contract is one shape point.
- `Contract.check`: output arrays to compare (default: every output).
- `verify_specs(ref_spec, cand_spec, ...)` does the same for prepared `KernelSpec`s, e.g.
  hand-written CUDA (used by the tests).

Command line (after `source scripts/env.sh`):

```bash
python -m cakev verify scripts/schedules.py:add_256x4 scripts/schedules.py:add_512x2 -D N=1024
```

It prints the result as JSON and exits 0 only when the gate passes.

## Result

| Status | Diagnostic codes | Meaning |
|---|---|---|
| EQUIVALENT | — | proved equal over the reals for every checked element (the only passing status) |
| NOT_EQUIVALENT | MISMATCHED_ELEMENTS | values differ |
| RACE | DATA_RACE | missing synchronization |
| DEADLOCK | DEADLOCK | a barrier can never complete |
| UNSAFE | OUT_OF_BOUNDS, MISALIGNED, UNINITIALIZED_READ, UNDEFINED_OUTPUT, TRAP | memory-safety violation or undefined behaviour |
| UNSUPPORTED | FOOTPRINT_MISMATCH, NOT_CONCRETE, UNSUPPORTED_PTX, PTX_PARSE, INSTRUCTION_LIMIT | outside what Volta can decide |
| TIMEOUT | TIMEOUT | over the time budget |
| ERROR | BUILD_FAILED, SIGNATURE_MISMATCH, CONFIG, VOLTA_ERROR | tool or contract problem |

Each diagnostic has a `code`, Volta's `message`, the `kernel` it belongs to (`reference` /
`candidate`, when Volta says) and a repair `hint`. The result also carries `mismatch_count`, the
first mismatched elements (Volta lists up to 10), `elements_checked`, `runtime_s`, the Volta version
with commit (`volta 0.1.0 (c091559)`) and the exact command.

## How a cake-ir schedule becomes a Volta run

1. **Lower and compile.** cake-ir verifies and emits CUDA; `nvcc -ptx -arch=sm_80` compiles it
   (CUDA 12.8 emits PTX ISA 8.7).
2. **Symbolic exp.** nvcc compiles `expf` to `ex2.approx`, which Volta rejects. For verification
   builds cakev rewrites `expf(` to Volta's `__symexpf(` hook and declares it `extern "C"
   __device__`, the convention Volta's own attention benchmarks use. Disable with
   `symbolic_exp=False` / `--plain-exp`.
3. **Signature.** The entry is `cake_kernel_<name>_<digest12>` (it changes with the IR). cakev reads
   the argument list from the generated CUDA: pointers map to arrays, scalars to shape values
   (`numel` for elementwise kernels).
4. **Launch.** The launch lives in cake-ir's host function, so cakev derives it from the IR:
   elementwise grid = ⌈numel / (threads × vector_width)⌉; SIMT GEMM block = (tile_n, tile_m);
   WMMA GEMM block = 32 × warps, one 16×16 tile per warp.
5. **Arrays.** Placed at 64 KiB-aligned bases with unmapped gaps, so an overrun is reported as
   out-of-bounds instead of landing in the next array.
6. **Run.** `volta compare --no-log-file --no-profile --verify-numeric` with the reference's arrays
   and params. Volta shares them between both kernels, so the two signatures must match
   (otherwise SIGNATURE_MISMATCH).

## Tests

`pytest` (after `source scripts/env.sh`) runs 41 tests in about 20 s. Tests needing nvcc, Volta or
a GPU are skipped when those are missing. The end-to-end tests compare cake-ir's `f32_add` with the
hand-written candidates in `tests/kernels/add_variants.cu`:

| Candidate | N | Verdict |
|---|---|---|
| correct; correct via shared memory + barrier | 1024, 1000 | EQUIVALENT |
| wrong operator; wrong index | 1024 | NOT_EQUIVALENT |
| off-by-one bound; missing tail guard | 1000 | UNSAFE (OUT_OF_BOUNDS) |
| shared-memory staging without the barrier | 1024 | RACE |
| half-warp `__syncwarp` vs `__syncthreads` | 1024 | DEADLOCK |
| off-by-one; missing tail guard | 1024 | EQUIVALENT: invisible without a partial last tile |

The last row is why every contract set needs a tail shape.
