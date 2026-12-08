# cakev interface

For the people who call the verifier: the compiler/exporter side, which provides reference
schedules, and the agent, which produces candidate schedules.

## Purpose

In the CAKE loop the agent rewrites a cake-ir schedule (threads per block, tile sizes, vector width,
algorithm), cake-ir lowers it to CUDA and nvcc compiles it. `cakev.verify` is the acceptance gate
after that step. It checks with Volta that the candidate kernel computes the same outputs as the
reference kernel for every input, without races, deadlocks or out-of-bounds accesses. Only a proof
of equivalence passes; anything else rejects the candidate with a diagnostic that says why.

```text
agent edits schedule -> cake-ir -> CUDA -> nvcc -> [ cakev.verify(reference, candidate) ] -> benchmark / accept
```

## Quick start

WSL or Linux with CUDA 12.8 and Rust:

```bash
bash scripts/setup.sh     # once: submodules, Volta build, Python venv
source scripts/env.sh     # in every shell; without it Volta cannot start (result: ERROR / VOLTA_ERROR)
```

Minimal example (run as shown; the output below is real):

```python
from cake_ir import Access, DType, RoleKind, schedule
from cakev import Contract, verify


@schedule(name="f32_add", target="sm_80", num_warps=8, block_dim=(256, 1, 1))
def reference(lm):  # 256 threads per block, 4 elements per thread
    n = lm.symbol("N", minimum=1, maximum=1 << 34)
    x = lm.parameter("X", (n,), DType.F32, Access.READ, alignment=16)
    y = lm.parameter("Y", (n,), DType.F32, Access.READ, alignment=16)
    out = lm.parameter("Out", (n,), DType.F32, Access.WRITE, alignment=16)
    worker = lm.role("worker", tuple(range(8)), RoleKind.GENERIC)
    lm.elementwise("add", (x, y), out, role=worker, vector_width=4)


@schedule(name="f32_add_v2", target="sm_80", num_warps=16, block_dim=(512, 1, 1))
def candidate(lm):  # same parameters; 512 threads per block, 2 elements per thread
    n = lm.symbol("N", minimum=1, maximum=1 << 34)
    x = lm.parameter("X", (n,), DType.F32, Access.READ, alignment=16)
    y = lm.parameter("Y", (n,), DType.F32, Access.READ, alignment=16)
    out = lm.parameter("Out", (n,), DType.F32, Access.WRITE, alignment=16)
    worker = lm.role("worker", tuple(range(16)), RoleKind.GENERIC)
    lm.elementwise("add", (x, y), out, role=worker, vector_width=2)


result = verify(reference, candidate, Contract(shapes={"N": 1024}))
print(result.status, result.passed)
```

```text
EQUIVALENT True
```

## Entry points

```python
verify(reference: Kernel, candidate: Kernel, contract: Contract, *,
       timeout: float = 120.0, work_dir: Path | None = None,
       verify_numeric: bool = True, symbolic_exp: bool = True,
       volta: Volta | None = None) -> VerifyResult

Contract(shapes: Mapping[str, int], check: Sequence[str] = ())

verify_specs(reference: KernelSpec, candidate: KernelSpec, *, check: Sequence[str] = (),
             timeout: float = 120.0, verify_numeric: bool = True,
             volta: Volta | None = None) -> VerifyResult
```

`verify` is the normal entry point. `verify_specs` is for PTX that did not come from cake-ir
(see [Kernels not from cake-ir](#kernels-not-from-cake-ir)).

## Inputs

| Input | Type | Example | Notes |
|---|---|---|---|
| `reference` | cake-ir `Kernel` | the trusted schedule for the task | |
| `candidate` | cake-ir `Kernel` | the schedule the agent produced | same parameter list as the reference |
| `Contract.shapes` | `{symbol: int}` for every shape symbol | `{"N": 1024}`; `{"M": 16, "N": 16, "K": 16}` | Volta needs concrete sizes; one contract is one size |
| `Contract.check` | output array names (optional) | `("Out",)` | default: every output; set it only when the candidate writes extra outputs |
| `timeout` | seconds (optional) | `120.0` | |

**Same parameter list.** The two schedules must declare the same parameters (`lm.parameter`
lines): same names, dtypes, shapes and order, because Volta binds one set of arrays and scalars to
both kernels. Everything else may change:

- threads per block: `block_dim`, `num_warps`, the warps in `lm.role`
- elements per thread: `vector_width` (1, 2 or 4)
- GEMM tiles and algorithm: `tile_m`, `tile_n`, `tile_k`, `warp_tiles_m`, `warp_tiles_n`,
  `algorithm="simt"` or `"wmma_m16n16k16_f16"`

**Supported ops.** cake-ir `elementwise` (add, mul, relu, silu, identity) and `block_gemm` with the
SIMT or WMMA algorithm. CUTLASS and other ops have no launch model yet.

**Three ways to pass a schedule:**

1. A Python object: `@schedule(...)` turns the function into a `cake_ir.ir.Kernel`.
2. On the command line, `path.py:name`.
3. cake-ir's canonical JSON (`kernel.to_dict()`, or `cake-ir inspect path.py:name`), loaded in
   Python with `Kernel.from_dict(json.load(f))` and then passed to `verify`. The cakev command line
   does not read `.json` files yet.

## Output

`VerifyResult` fields:

| Field | Meaning |
|---|---|
| `passed` | the gate: `True` only for `EQUIVALENT` |
| `status` | one of the 8 statuses below |
| `diagnostics` | why it did not pass: `code`, `message` (Volta's text), `kernel` (`"reference"`, `"candidate"` or `None`), `hint` |
| `mismatch_count`, `mismatches` | for `NOT_EQUIVALENT`: number of differing elements and the first ones (up to 10) |
| `elements_checked` | number of output elements compared |
| `timings` | seconds per stage: `codegen_s`, `nvcc_s`, `volta_s` |
| `volta_version` | e.g. `volta 0.1.0 (c091559)` |
| `command` | the exact Volta command line, for reproducing a verdict |

`result.to_json()` returns the same data as JSON. A pass (from the quick-start example):

```json
{
  "status": "EQUIVALENT",
  "passed": true,
  "diagnostics": [],
  "elements_checked": 1024,
  "timings": {"codegen_s": 0.0016, "nvcc_s": 0.90, "volta_s": 0.021}
}
```

A rejection (candidate computes `X - Y`):

```json
{
  "status": "NOT_EQUIVALENT",
  "passed": false,
  "diagnostics": [{
    "code": "MISMATCHED_ELEMENTS",
    "message": "1024 output element(s) differ",
    "kernel": null,
    "hint": "candidate computes a different value for the listed output elements"
  }],
  "mismatch_count": 1024,
  "mismatches": ["Out[0]", "Out[1]", "Out[2]", "...", "Out[9]"],
  "elements_checked": 1024
}
```

### Statuses

| Group | Status | Codes | Meaning |
|---|---|---|---|
| pass | `EQUIVALENT` | — | proved equal to the reference for every input |
| definite bug | `NOT_EQUIVALENT` | `MISMATCHED_ELEMENTS` | computes different values |
| definite bug | `RACE` | `DATA_RACE` | two threads touch the same memory without a barrier |
| definite bug | `DEADLOCK` | `DEADLOCK` | a barrier is never reached by every thread |
| definite bug | `UNSAFE` | `OUT_OF_BOUNDS`, `MISALIGNED`, `UNINITIALIZED_READ`, `UNDEFINED_OUTPUT`, `TRAP` | memory-safety violation or undefined behaviour |
| inconclusive | `UNSUPPORTED` | `FOOTPRINT_MISMATCH`, `NOT_CONCRETE`, `UNSUPPORTED_PTX`, `PTX_PARSE`, `INSTRUCTION_LIMIT` | Volta cannot decide; not a proof of a bug |
| inconclusive | `TIMEOUT` | `TIMEOUT` | over the time limit |
| inconclusive | `ERROR` | `BUILD_FAILED`, `SIGNATURE_MISMATCH`, `CONFIG`, `VOLTA_ERROR` | build or setup problem |

### Diagnostic codes

| Code | Meaning |
|---|---|
| `MISMATCHED_ELEMENTS` | the listed output elements differ from the reference |
| `DATA_RACE` | unsynchronized conflicting accesses; add the missing `__syncthreads` / `__syncwarp` |
| `DEADLOCK` | a barrier cannot complete; check barriers in divergent code |
| `OUT_OF_BOUNDS` | an access falls outside every declared array; check bounds and tail guards |
| `MISALIGNED` | a vector access is not naturally aligned |
| `UNINITIALIZED_READ` | a value is read before it is written |
| `UNDEFINED_OUTPUT` | an output depends on an uninitialized value |
| `TRAP` | the kernel executes a trap |
| `FOOTPRINT_MISMATCH` | the two kernels write different elements in block 0 (different per-block tile) |
| `NOT_CONCRETE` | an address or branch depends on input data |
| `UNSUPPORTED_PTX` | an instruction Volta does not model (TMA, wgmma, named barriers, nvcc's `expf`) |
| `PTX_PARSE` | Volta could not parse the PTX |
| `INSTRUCTION_LIMIT` | symbolic execution too long; use smaller shapes |
| `TIMEOUT` | Volta exceeded `timeout` |
| `BUILD_FAILED` | cake-ir rejected the schedule or nvcc failed |
| `SIGNATURE_MISMATCH` | reference and candidate parameters differ |
| `CONFIG` | the contract does not fit the kernel (e.g. unknown output name) |
| `VOLTA_ERROR` | Volta failed for another reason (e.g. could not start; source `scripts/env.sh`) |

### Command line

```bash
python -m cakev verify path/ref.py:reference path/cand.py:candidate -D N=1024 [--check Out] [--timeout 120]
```

Prints the `VerifyResult` as JSON. Exit code `0` when the gate passes, `1` otherwise.

## What a verdict means

`EQUIVALENT` means: at the contract's sizes, every output element written by thread block 0, as a
function of the inputs over the real numbers, equals the reference's; and executing block 0 caused no
race, deadlock or out-of-bounds access. It does not cover:

- floating-point rounding or overflow (values are treated as real numbers)
- thread blocks other than block 0
- sizes not in the contract
- nvcc's own `expf`: for verification, `expf` is replaced by Volta's symbolic `__symexpf`

Recommended policy, from [results.md](results.md):

- Verify each candidate with Volta at two sizes: one full block and one smaller tail size (both
  single-block). Pass only if both are `EQUIVALENT`.
- Also run one GPU numerical test at a large multi-block size (`cakev.gpu.numerical_test`), which
  catches bugs outside block 0.

Together these caught all 9 injected bugs in our evaluation.

## Kernels not from cake-ir

`verify_specs` takes PTX directly; everything cake-ir would derive must be given by hand. Example,
run against the test kernels in `tests/kernels/add_variants.cu`:

```python
import dataclasses
from pathlib import Path
from cakev import Array, ArrayKind, KernelSpec, Param, verify_specs
from cakev.cuda import compile_ptx

ptx = compile_ptx(Path("tests/kernels/add_variants.cu"), Path("build/gen/add_variants.ptx"))
reference = KernelSpec(
    label="add_ok",
    ptx=ptx,
    entry="add_ok",  # the extern "C" kernel name in the PTX
    block=(256, 1, 1),
    grid=(1, 1, 1),
    arrays=(  # name, bytes per element, length, kind
        Array("X", 4, 1024, ArrayKind.IN),
        Array("Y", 4, 1024, ArrayKind.IN),
        Array("Out", 4, 1024, ArrayKind.OUT),
    ),
    # one entry per kernel argument, in declaration order: (X, Y, Out, int64_t N, int64_t numel)
    params=(
        Param("ptr", "X"),
        Param("ptr", "Y"),
        Param("ptr", "Out"),
        Param("int", 1024),
        Param("int", 1024),
    ),
)
candidate = dataclasses.replace(reference, label="add_wrong_op", entry="add_wrong_op")
print(verify_specs(reference, candidate).status)
```

```text
NOT_EQUIVALENT
```

## What each side provides

| Who | Provides | Form |
|---|---|---|
| Compiler / exporter | the reference schedule for each task, and the sizes to verify at | cake-ir `Kernel` (`path.py:name` or `to_dict()` JSON); sizes such as `{"N": 1024}` |
| Agent | each candidate schedule; calls `verify` and reads `passed` | cake-ir `Kernel` with the reference's parameter list |

Open questions:

1. Schedule format between the two sides: Python files or cake-ir JSON?
2. Where the reference comes from: one fixed, simple schedule per task? It should be trusted,
   because a cake-ir bug shared by reference and candidate is not caught.
3. Should a rejected candidate's `diagnostics` (code and hint) be fed back to the agent?
4. Which ops and schedule types will the agent produce beyond elementwise and GEMM?
