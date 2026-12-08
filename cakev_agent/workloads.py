from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
from cake_ir import Access, DType, Kernel, MemorySpace, RoleKind, ScheduleBuilder

Params = dict[str, int]


@dataclass(frozen=True)
class Workload:
    name: str
    target: str

    parameters: ClassVar[dict[str, str]]
    reference: ClassVar[Params]
    output_name: ClassVar[str]

    def check_params(self, params: Params) -> str | None:
        if set(params) != set(self.parameters):
            return "params must have exactly these keys: %s" % ", ".join(sorted(self.parameters))
        try:
            self.build(params)
        except ValueError as error:
            # cake-ir rejects some values while building the IR, before the verifier runs,
            # for example nonpositive tensor dimensions.
            return "cake-ir could not build the IR: %s" % error
        return None

    def describe(self) -> dict:
        return {
            "name": self.name,
            "target": self.target,
            **self.contract(),
            "parameters": self.parameters,
            "reference_schedule": self.reference,
        }

    def contract(self) -> dict: ...

    def build(self, params: Params) -> Kernel: ...

    def make_inputs(self, generator: torch.Generator) -> dict[str, torch.Tensor]: ...

    def make_output(self) -> torch.Tensor: ...

    @property
    def dimensions(self) -> dict[str, int]: ...

    @property
    def bytes_per_launch(self) -> int: ...

    def expected(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor: ...

    def compare(self, output: torch.Tensor, expected: torch.Tensor) -> tuple[bool, dict, str]: ...


ELEMENTWISE_OPS = {"add": torch.add, "mul": torch.mul, "relu": torch.relu}


@dataclass(frozen=True)
class ElementwiseWorkload(Workload):
    op: str
    inputs: tuple[str, ...]
    numel: int

    parameters: ClassVar[dict[str, str]] = {
        "block_threads": "threads per block (block_dim.x)",
        "num_warps": "warps per block; all warps run the elementwise op",
        "vector_width": "elements processed per thread",
        "alignment": "byte alignment promised for every tensor pointer",
    }
    reference: ClassVar[Params] = {"block_threads": 256, "num_warps": 8, "vector_width": 4, "alignment": 16}
    output_name: ClassVar[str] = "Out"

    def contract(self) -> dict:
        return {
            "computation": "Out[i] = %s(%s) for i in [0, N)" % (self.op, ", ".join(self.inputs)),
            "dtype": "f32",
            "shape": {"N": self.numel},
        }

    def build(self, params: Params) -> Kernel:
        builder = ScheduleBuilder(
            self.name,
            self.target,
            num_warps=params["num_warps"],
            block_dim=(params["block_threads"], 1, 1),
        )
        n = builder.symbol("N", minimum=self.numel, maximum=self.numel)
        alignment = params["alignment"]
        tensors = [builder.parameter(name, (n,), DType.F32, Access.READ, alignment=alignment) for name in self.inputs]
        output = builder.parameter("Out", (n,), DType.F32, Access.WRITE, alignment=alignment)
        worker = builder.role("worker", tuple(range(params["num_warps"])), RoleKind.GENERIC)
        builder.elementwise(self.op, tensors, output, role=worker, vector_width=params["vector_width"])
        return builder.build()

    def make_inputs(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        return {name: torch.randn(self.numel, device="cuda", generator=generator) for name in self.inputs}

    def make_output(self) -> torch.Tensor:
        return torch.empty(self.numel, device="cuda")

    @property
    def dimensions(self) -> dict[str, int]:
        return {"N": self.numel}

    @property
    def bytes_per_launch(self) -> int:
        return 4 * self.numel * (len(self.inputs) + 1)

    def expected(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return ELEMENTWISE_OPS[self.op](*inputs.values())

    def compare(self, output: torch.Tensor, expected: torch.Tensor) -> tuple[bool, dict, str]:
        # Elementwise add/mul/relu are the same IEEE operations as in PyTorch, so require bitwise equality.
        wrong = (output != expected) | output.isnan()
        mismatches = int(wrong.sum().item())
        if not mismatches:
            return True, {}, ""
        first = int(wrong.nonzero()[0].item())
        message = "%d of %d elements differ from the reference; first at index %d" % (mismatches, self.numel, first)
        return False, {"mismatches": mismatches}, message


@dataclass(frozen=True)
class GemmWorkload(Workload):
    m: int
    n: int
    k: int

    parameters: ClassVar[dict[str, str]] = {
        "tile_m": "rows of C per block; the block has tile_m x tile_n threads",
        "tile_n": "columns of C per block; threadIdx.x runs along tile_n",
        "tile_k": "depth of the K slice staged in shared memory per step",
    }
    reference: ClassVar[Params] = {"tile_m": 16, "tile_n": 16, "tile_k": 16}
    output_name: ClassVar[str] = "C"
    # FP32 accumulation over K = 1024 standard-normal products gives rounding errors around 1e-4,
    # while a skipped, repeated, or misindexed product gives errors around 1.
    atol: ClassVar[float] = 1e-2

    def contract(self) -> dict:
        return {
            "computation": "C[M,N] = A[M,K] @ B[K,N], row-major",
            "dtype": "f32",
            "shape": {"M": self.m, "N": self.n, "K": self.k},
            "lowering": (
                "cake-ir SIMT GEMM: each thread computes one element of C; a block of "
                "tile_n x tile_m threads computes a tile_m x tile_n tile of C and, for each K step, "
                "stages a tile_m x tile_k slice of A and a tile_k x tile_n slice of B in static "
                "shared memory between two __syncthreads()"
            ),
            "tolerance": "max absolute error <= %g against a float64 reference" % self.atol,
        }

    def build(self, params: Params) -> Kernel:
        tile_m, tile_n, tile_k = params["tile_m"], params["tile_n"], params["tile_k"]
        warps = math.ceil(tile_m * tile_n / 32)
        builder = ScheduleBuilder(self.name, self.target, num_warps=warps, block_dim=(tile_n, tile_m, 1))
        m = builder.symbol("M", minimum=self.m, maximum=self.m)
        n = builder.symbol("N", minimum=self.n, maximum=self.n)
        k = builder.symbol("K", minimum=self.k, maximum=self.k)
        a = builder.parameter("A", (m, k), DType.F32, Access.READ, alignment=16)
        b = builder.parameter("B", (k, n), DType.F32, Access.READ, alignment=16)
        c = builder.parameter("C", (m, n), DType.F32, Access.WRITE, alignment=16)
        smem_a = builder.buffer("smem_a", (tile_m, tile_k), DType.F32, MemorySpace.SHARED, alignment=16)
        smem_b = builder.buffer("smem_b", (tile_k, tile_n), DType.F32, MemorySpace.SHARED, alignment=16)
        compute = builder.role("compute", tuple(range(warps)), RoleKind.MMA)
        builder.block_gemm(
            a, b, c, smem_a=smem_a, smem_b=smem_b, role=compute,
            algorithm="simt", tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
        )
        return builder.build()

    def make_inputs(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        return {
            "A": torch.randn(self.m, self.k, device="cuda", generator=generator),
            "B": torch.randn(self.k, self.n, device="cuda", generator=generator),
        }

    def make_output(self) -> torch.Tensor:
        return torch.empty(self.m, self.n, device="cuda")

    @property
    def dimensions(self) -> dict[str, int]:
        return {"M": self.m, "N": self.n, "K": self.k}

    @property
    def bytes_per_launch(self) -> int:
        return 4 * (self.m * self.k + self.k * self.n + self.m * self.n)

    def expected(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return (inputs["A"].double() @ inputs["B"].double()).float()

    def compare(self, output: torch.Tensor, expected: torch.Tensor) -> tuple[bool, dict, str]:
        error = (output - expected).abs()
        max_error = float(error.max().item()) if not output.isnan().any() else math.inf
        if max_error <= self.atol:
            return True, {"max_abs_error": max_error}, ""
        wrong = int((error > self.atol).sum().item()) + int(output.isnan().sum().item())
        message = "max absolute error %g exceeds %g; %d of %d elements are wrong" % (
            max_error, self.atol, wrong, output.numel(),
        )
        return False, {"max_abs_error": max_error, "mismatches": wrong}, message


# Provisional workloads; replace them once the official reference kernels are fixed.
WORKLOADS: dict[str, Workload] = {
    "f32_add": ElementwiseWorkload("f32_add", "sm_80", "add", ("X", "Y"), 1 << 20),
    "f32_relu": ElementwiseWorkload("f32_relu", "sm_80", "relu", ("X",), 1 << 20),
    "f32_gemm": GemmWorkload("f32_gemm", "sm_80", 1024, 1024, 1024),
}

WORKLOADS.update({
    "f32_add_small": ElementwiseWorkload("f32_add_small", "sm_80", "add", ("X", "Y"), 127),
    "f32_mul_small": ElementwiseWorkload("f32_mul_small", "sm_80", "mul", ("X", "Y"), 127),
    "f32_gemm_small": GemmWorkload("f32_gemm_small", "sm_80", 8, 8, 8),
})
