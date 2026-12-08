"""PTX export and a lightweight PTX census for verifier compatibility.

The census is a fast pre-filter, not a verifier: it flags instructions that are
outside VOLTA's synchronous structured-CTA model (async copies, async
barriers, atomics, ...), so incompatible candidates are reported as
``unsupported`` early with a precise reason.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cake_ir.cache import find_nvcc
from cake_ir.targets import Target

# opcode prefix -> reason it is outside the verified subset
UNSUPPORTED_OPCODES: Dict[str, str] = {
    "cp.async": "asynchronous copy (VOLTA models synchronous kernels only)",
    "cp.reduce.async": "asynchronous reduction",
    "mbarrier": "asynchronous transaction barrier",
    "bar.arrive": "split arrive/wait barrier",
    "barrier.cluster": "cluster barrier",
    "wgmma": "asynchronous warpgroup MMA",
    "tcgen05": "tensor-memory instruction",
    "atom": "atomic read-modify-write",
    "red": "atomic reduction",
    "griddepcontrol": "programmatic dependent launch",
    "setmaxnreg": "dynamic register reallocation",
}

_VERSION = re.compile(r"^\s*\.version\s+(\d+\.\d+)", re.MULTILINE)
_TARGET = re.compile(r"^[ \t]*\.target[ \t]+([\w, \t]+?)[ \t]*$", re.MULTILINE)
_ADDRESS_SIZE = re.compile(r"^\s*\.address_size\s+(\d+)", re.MULTILINE)
_ENTRY = re.compile(r"\.entry\s+(\w+)\s*\(")
_PREDICATE = re.compile(r"^@!?%\w+\s+")
_LABEL = re.compile(r"^[\w$]+:")


@dataclass
class PtxReport:
    isa_version: Optional[str]
    target: Optional[str]
    address_size: Optional[int]
    entries: List[str]
    opcode_counts: Dict[str, int]
    flagged: List[Dict[str, Any]] = field(default_factory=list)
    num_instructions: int = 0

    @property
    def compatible(self) -> bool:
        return not self.flagged

    def isa_at_least(self, required: str) -> bool:
        if self.isa_version is None:
            return False
        return _version_tuple(self.isa_version) >= _version_tuple(required)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "isa_version": self.isa_version,
            "target": self.target,
            "address_size": self.address_size,
            "entries": list(self.entries),
            "num_instructions": self.num_instructions,
            "opcode_counts": dict(sorted(self.opcode_counts.items())),
            "flagged": list(self.flagged),
            "compatible": self.compatible,
        }


def _version_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _flag_reason(opcode: str) -> Optional[str]:
    for prefix, reason in UNSUPPORTED_OPCODES.items():
        if opcode == prefix or opcode.startswith(prefix + "."):
            return reason
    return None


def parse_ptx(text: str) -> PtxReport:
    version = _VERSION.search(text)
    target = _TARGET.search(text)
    address_size = _ADDRESS_SIZE.search(text)
    counts: Counter = Counter()
    flagged: Dict[str, Dict[str, Any]] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line or line[0] in ".{}()" or _LABEL.match(line):
            continue
        line = _PREDICATE.sub("", line)
        opcode = line.split(None, 1)[0].rstrip(";,")
        if not opcode or not opcode[0].isalpha():
            continue
        counts[opcode] += 1
        reason = _flag_reason(opcode)
        if reason is not None:
            entry = flagged.setdefault(opcode, {"opcode": opcode, "reason": reason, "count": 0})
            entry["count"] += 1
    return PtxReport(
        isa_version=version.group(1) if version else None,
        target=target.group(1).strip() if target else None,
        address_size=int(address_size.group(1)) if address_size else None,
        entries=_ENTRY.findall(text),
        opcode_counts=dict(counts),
        flagged=list(flagged.values()),
        num_instructions=sum(counts.values()),
    )


def ptx_arch_flag(target: Target) -> str:
    return "-arch=compute_%s" % target.compute


def compile_ptx(
    cuda_path: Path,
    ptx_path: Path,
    target: Target,
    nvcc: Optional[str] = None,
    extra_flags: Sequence[str] = (),
) -> List[str]:
    """Run ``nvcc -ptx``; returns the command. Raises RuntimeError on failure."""
    compiler = find_nvcc(nvcc)
    command = [
        str(compiler),
        str(cuda_path),
        "-ptx",
        "-o",
        str(ptx_path),
        "-std=c++17",
        ptx_arch_flag(target),
        *extra_flags,
    ]
    process = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    if process.returncode != 0:
        raise RuntimeError(
            "nvcc -ptx failed (exit %d)\ncommand: %s\n%s"
            % (process.returncode, " ".join(command), process.stdout)
        )
    return command
