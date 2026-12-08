"""Kernel specifications: everything Volta needs to execute one kernel symbolically.

Volta takes concrete launches only: PTX, an entry name, block/grid dims, the global arrays
(with lengths) and every scalar parameter value. A ``KernelSpec`` bundles those; builders for
cake-ir schedules and hand-written CUDA live in ``cakev.cakeir`` and ``cakev.cuda``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

Dim3 = tuple[int, int, int]


class ArrayKind(StrEnum):
    IN = "in"
    OUT = "out"
    INOUT = "inout"
    INDEX = "index"  # concrete arr[i] = i

    @property
    def is_output(self) -> bool:
        return self in (ArrayKind.OUT, ArrayKind.INOUT)


@dataclass(frozen=True)
class Array:
    name: str
    elem_bytes: int
    length: int
    kind: ArrayKind


@dataclass(frozen=True)
class Param:
    """One kernel parameter in declaration order: a pointer to an array, an int, or a float."""

    kind: str  # "ptr" | "int" | "float"
    value: str | int | float

    def to_cli(self) -> str:
        return f"{self.kind}:{self.value}"


@dataclass(frozen=True)
class KernelSpec:
    label: str
    ptx: Path
    entry: str
    block: Dim3
    grid: Dim3
    arrays: tuple[Array, ...]
    params: tuple[Param, ...]

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.arrays if a.kind.is_output)

    def binding(self) -> tuple[tuple[Array, ...], tuple[Param, ...]]:
        """The part Volta shares between both kernels of a comparison."""
        return self.arrays, self.params


def dim3(value: int | tuple[int, ...]) -> Dim3:
    """Normalize 128 / (128,) / (16, 16) to a full (x, y, z) triple."""
    dims = (value,) if isinstance(value, int) else tuple(value)
    if not 1 <= len(dims) <= 3 or any(d < 1 for d in dims):
        raise ValueError(f"invalid launch dimension {value!r}")
    return (*dims, *(1,) * (3 - len(dims)))  # type: ignore[return-value]


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)
