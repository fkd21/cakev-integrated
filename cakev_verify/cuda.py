"""CUDA helpers: compile to PTX and map kernel signatures to Volta parameters."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .spec import Array, Param

DEFAULT_ARCH = "sm_80"  # cake-ir's target and the arch of Volta's own benchmark corpus

_INT_TYPES = {"int", "unsigned", "long", "int32_t", "int64_t", "uint32_t", "uint64_t", "size_t"}
_FLOAT_TYPES = {"float", "double"}


class BuildError(RuntimeError):
    """Lowering or compilation failed before Volta could run."""


@dataclass(frozen=True)
class CArg:
    ctype: str  # base type without qualifiers, e.g. "float", "int64_t"
    name: str
    pointer: bool


def compile_ptx(cu: Path, ptx: Path, arch: str = DEFAULT_ARCH, nvcc: str = "nvcc") -> Path:
    proc = subprocess.run(
        [nvcc, "-ptx", f"-arch={arch}", str(cu), "-o", str(ptx)], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise BuildError(f"nvcc failed for {cu.name}:\n{proc.stderr.strip()}")
    return ptx


def parse_signature(source: str, entry: str) -> list[CArg]:
    """Arguments of ``extern "C" __global__ void <entry>(...)`` in declaration order."""
    match = re.search(rf"__global__\s+void\s+{re.escape(entry)}\s*\(([^)]*)\)", source)
    if match is None:
        raise BuildError(f"kernel {entry} not found in CUDA source")
    args = []
    for raw in filter(None, (part.strip() for part in match.group(1).split(","))):
        pointer = "*" in raw
        tokens = re.findall(r"[A-Za-z_]\w*", raw)
        name = tokens[-1]
        base = [t for t in tokens[:-1] if t not in {"const", "volatile", "__restrict__", "unsigned"}]
        ctype = base[-1] if base else "unsigned"
        args.append(CArg(ctype=ctype, name=name, pointer=pointer))
    return args


def bind_params(
    signature: Sequence[CArg], arrays: Sequence[Array], ints: Mapping[str, int]
) -> tuple[Param, ...]:
    """Map each kernel argument to a Volta --param: pointers by array name, scalars from ``ints``."""
    array_names = {a.name for a in arrays}
    params = []
    for arg in signature:
        if arg.pointer:
            if arg.name not in array_names:
                raise BuildError(f"pointer argument {arg.name} has no declared array")
            params.append(Param("ptr", arg.name))
        elif arg.ctype in _INT_TYPES or arg.ctype in _FLOAT_TYPES:
            if arg.name not in ints:
                raise BuildError(f"no value for scalar argument {arg.name}")
            kind = "int" if arg.ctype in _INT_TYPES else "float"
            params.append(Param(kind, ints[arg.name]))
        else:
            raise BuildError(f"unsupported argument type {arg.ctype} {arg.name}")
    return tuple(params)
