"""cake-ir adapter: lower a schedule to PTX and describe its launch for Volta.

The launch configuration is derived from the schedule IR, mirroring the host launchers that
cake-ir's CUDA backend generates (cake_ir/backends/cuda.py).
"""

from __future__ import annotations

import importlib.util
import re
import time
from collections.abc import Mapping
from math import prod
from pathlib import Path

from cake_ir import Access, Compiler, Kernel
from cake_ir.types import Symbol, TensorType

from .cuda import DEFAULT_ARCH, BuildError, bind_params, compile_ptx, parse_signature
from .spec import Array, ArrayKind, Dim3, KernelSpec, ceil_div, dim3

_ARRAY_KIND = {Access.READ: ArrayKind.IN, Access.WRITE: ArrayKind.OUT, Access.READ_WRITE: ArrayKind.INOUT}

# Volta models exp only through this extern hook (see its benchmarks under kernels/03_attention);
# nvcc's own expf lowering (ex2.approx + range reduction) is not supported by Volta.
_SYMEXP_DECL = 'extern "C" __device__ float __symexpf(float x);\n'


def symbolic_math(source: str) -> str:
    """Verification-only rewrite of generated CUDA: ``expf`` -> Volta's symbolic ``__symexpf``."""
    rewritten, count = re.subn(r"\bexpf\(", "__symexpf(", source)
    if count == 0:
        return source
    head, sep, tail = rewritten.partition("#include <math.h>\n")
    return head + sep + _SYMEXP_DECL + tail if sep else _SYMEXP_DECL + rewritten


def load_schedule(reference: str) -> Kernel:
    """Load ``path/to/file.py:name`` (the same reference format as the cake-ir CLI)."""
    path, _, name = reference.rpartition(":")
    if not path or not Path(path).is_file():
        raise ValueError(f"schedule reference must be file.py:name, got {reference!r}")
    spec = importlib.util.spec_from_file_location(f"cakev_schedule_{Path(path).stem}", Path(path).resolve())
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, name)
    if not isinstance(kernel, Kernel):
        raise TypeError(f"{reference} is not a cake_ir.Kernel")
    return kernel


def _extent(type_: TensorType, shapes: Mapping[str, int]) -> list[int]:
    dims = []
    for dim in type_.shape:
        if isinstance(dim, Symbol):
            if dim.name not in shapes:
                raise BuildError(f"contract does not bind symbol {dim.name}")
            dims.append(shapes[dim.name])
        else:
            dims.append(dim)
    return dims


def launch(kernel: Kernel, shapes: Mapping[str, int]) -> tuple[Dim3, Dim3]:
    """(block, grid) the generated host launcher would use for these shapes."""
    compute = [op for op in kernel.body if op.opcode in ("elementwise", "block_gemm")]
    if len(compute) != 1:
        raise BuildError("expected exactly one elementwise or block_gemm op")
    op = compute[0]
    attrs = op.attributes

    # --- elementwise: 1-D grid, vector_width elements per thread ---
    if op.opcode == "elementwise":
        threads = kernel.block_dim[0]
        numel = prod(_extent(kernel.resource_types()[op.outputs[0]], shapes))
        per_cta = threads * int(attrs.get("vector_width", 1))
        return dim3(threads), dim3(ceil_div(numel, per_cta))

    # --- block_gemm: 2-D grid of output tiles ---
    m, n = shapes["M"], shapes["N"]
    algorithm = attrs.get("algorithm", "simt")
    if algorithm == "simt":
        tile_m, tile_n = int(attrs["tile_m"]), int(attrs["tile_n"])
        return dim3((tile_n, tile_m)), dim3((ceil_div(n, tile_n), ceil_div(m, tile_m)))
    if algorithm == "wmma_m16n16k16_f16":
        tile_m, tile_n = 16 * int(attrs["warp_tiles_m"]), 16 * int(attrs["warp_tiles_n"])
        return dim3(kernel.num_warps * 32), dim3((ceil_div(n, tile_n), ceil_div(m, tile_m)))
    raise BuildError(f"no launch model for block_gemm algorithm {algorithm!r} (e.g. CUTLASS)")


def build(
    kernel: Kernel,
    shapes: Mapping[str, int],
    out_dir: Path,
    arch: str = DEFAULT_ARCH,
    label: str | None = None,
    symbolic_exp: bool = True,
    timings: dict[str, float] | None = None,
) -> KernelSpec:
    """Lower ``kernel`` to CUDA and PTX under ``out_dir`` and return its Volta spec.

    With ``symbolic_exp`` the CUDA is rewritten by ``symbolic_math`` before compilation, so the
    PTX differs from the production build only in how ``expf`` is called. Stage wall times are
    added to ``timings`` (keys ``codegen_s``, ``nvcc_s``) when given.
    """
    timings = {} if timings is None else timings

    # --- Stage 1: lower to CUDA (cake-ir verifies the schedule first) ---
    start = time.perf_counter()
    try:
        module = Compiler().emit(kernel)
    except Exception as exc:  # cake-ir raises several error types; all mean "not buildable"
        raise BuildError(f"cake-ir rejected {kernel.name}: {exc}") from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{kernel.name}_{kernel.digest[:12]}"
    cu = out_dir / f"{stem}.cu"
    cu.write_text(symbolic_math(module.source) if symbolic_exp else module.source)
    timings["codegen_s"] = timings.get("codegen_s", 0.0) + time.perf_counter() - start

    # --- Stage 2: compile to PTX ---
    start = time.perf_counter()
    ptx = compile_ptx(cu, out_dir / f"{stem}.ptx", arch=arch)
    timings["nvcc_s"] = timings.get("nvcc_s", 0.0) + time.perf_counter() - start

    # --- Stage 3: describe arrays, scalar params and launch ---
    arrays = tuple(
        Array(p.name, p.type.dtype.bits // 8, prod(_extent(p.type, shapes)), _ARRAY_KIND[p.access])
        for p in kernel.parameters
    )
    first_output = next(a for a in arrays if a.kind.is_output)
    ints = {**shapes, "numel": first_output.length}  # elementwise kernels take an extra numel
    params = bind_params(parse_signature(module.source, module.kernel_symbol), arrays, ints)
    block, grid = launch(kernel, shapes)
    return KernelSpec(
        label=label or kernel.name,
        ptx=ptx,
        entry=module.kernel_symbol,
        block=block,
        grid=grid,
        arrays=arrays,
        params=params,
    )
