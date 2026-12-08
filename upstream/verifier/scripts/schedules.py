"""cake-ir schedule families used by the coverage experiment and the tests.

Each factory returns a cake-ir ``Kernel``; the module-level names are the concrete schedules
referenced from scripts/coverage.py and tests/ (and usable as ``scripts/schedules.py:<name>``).
"""

from cake_ir import Access, DType, MemorySpace, RoleKind, schedule


def elementwise(kind: str, threads: int = 256, width: int = 4, arity: int = 2):
    """``Out = kind(X[, Y])`` over a dynamic length N; ``threads * width`` elements per CTA."""
    warps = threads // 32

    @schedule(
        name=f"f32_{kind}_b{threads}_w{width}", target="sm_80", num_warps=warps, block_dim=(threads, 1, 1)
    )
    def body(lm):
        n = lm.symbol("N", minimum=1, maximum=1 << 34)
        inputs = tuple(
            lm.parameter(name, (n,), DType.F32, Access.READ, alignment=16) for name in ("X", "Y")[:arity]
        )
        output = lm.parameter("Out", (n,), DType.F32, Access.WRITE, alignment=16)
        worker = lm.role("worker", tuple(range(warps)), RoleKind.GENERIC)
        lm.elementwise(kind, inputs, output, role=worker, vector_width=width)

    return body


def simt_gemm(tile: int = 16):
    """FP32 SIMT GEMM, one ``tile x tile`` output tile per CTA (block = tile x tile threads)."""
    warps = max(1, tile * tile // 32)

    @schedule(name=f"f32_gemm_simt_t{tile}", target="sm_80", num_warps=warps, block_dim=(tile, tile, 1))
    def body(lm):
        m = lm.symbol("M", minimum=1, maximum=65536)
        n = lm.symbol("N", minimum=1, maximum=65536)
        k = lm.symbol("K", minimum=1, maximum=65536)
        a = lm.parameter("A", (m, k), DType.F32, Access.READ, alignment=16)
        b = lm.parameter("B", (k, n), DType.F32, Access.READ, alignment=16)
        c = lm.parameter("C", (m, n), DType.F32, Access.WRITE, alignment=16)
        smem_a = lm.buffer("smem_a", (tile, tile), DType.F32, MemorySpace.SHARED, alignment=16)
        smem_b = lm.buffer("smem_b", (tile, tile), DType.F32, MemorySpace.SHARED, alignment=16)
        compute = lm.role("compute", tuple(range(warps)), RoleKind.MMA)
        lm.block_gemm(
            a, b, c, smem_a=smem_a, smem_b=smem_b, role=compute, algorithm="simt",
            tile_m=tile, tile_n=tile, tile_k=tile,
        )  # fmt: skip

    return body


def wmma_gemm(warp_tiles_m: int = 2, warp_tiles_n: int = 2):
    """FP16-in / FP32-out WMMA GEMM; one 16x16 tile per warp, ``warp_tiles_m x warp_tiles_n`` warps."""
    warps = warp_tiles_m * warp_tiles_n

    @schedule(
        name=f"f16_gemm_wmma_{warp_tiles_m}x{warp_tiles_n}",
        target="sm_80",
        num_warps=warps,
        block_dim=(32 * warps, 1, 1),
    )
    def body(lm):
        m = lm.symbol("M", minimum=16, maximum=65536, multiple_of=16)
        n = lm.symbol("N", minimum=16, maximum=65536, multiple_of=16)
        k = lm.symbol("K", minimum=16, maximum=65536, multiple_of=16)
        a = lm.parameter("A", (m, k), DType.F16, Access.READ, alignment=32)
        b = lm.parameter("B", (k, n), DType.F16, Access.READ, alignment=32)
        c = lm.parameter("C", (m, n), DType.F32, Access.WRITE, alignment=32)
        mma = lm.role("mma", tuple(range(warps)), RoleKind.MMA)
        lm.block_gemm(
            a, b, c, role=mma, algorithm="wmma_m16n16k16_f16",
            tile_m=16 * warp_tiles_m, tile_n=16 * warp_tiles_n, tile_k=16,
            warp_tiles_m=warp_tiles_m, warp_tiles_n=warp_tiles_n,
        )  # fmt: skip

    return body


# Elementwise (vector_width must be 1, 2 or 4 in cake-ir)
add_256x4 = elementwise("add")
add_512x2 = elementwise("add", 512, 2)
add_128x4 = elementwise("add", 128, 4)
add_128x8 = elementwise("add", 128, 8)  # rejected by cake-ir (ELEM006)
mul_256x4 = elementwise("mul")
mul_512x2 = elementwise("mul", 512, 2)
relu_256x4 = elementwise("relu", arity=1)
relu_512x2 = elementwise("relu", 512, 2, arity=1)
silu_256x4 = elementwise("silu", arity=1)
silu_512x2 = elementwise("silu", 512, 2, arity=1)

# GEMM
simt_t16 = simt_gemm(16)
simt_t8 = simt_gemm(8)
wmma_2x2 = wmma_gemm(2, 2)
wmma_1x1 = wmma_gemm(1, 1)
