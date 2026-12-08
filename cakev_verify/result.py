"""Structured verification results: status, diagnostics and the JSON form."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum


class Status(StrEnum):
    """Overall verdict of one reference/candidate comparison."""

    EQUIVALENT = "EQUIVALENT"
    NOT_EQUIVALENT = "NOT_EQUIVALENT"
    RACE = "RACE"
    DEADLOCK = "DEADLOCK"
    # Memory-safety violation or undefined behaviour in a kernel (out of bounds, misaligned,
    # uninitialized output, trap). The candidate is wrong, but not via a value mismatch.
    UNSAFE = "UNSAFE"
    # Outside what Volta can decide: unsupported PTX, non-structured CTA, footprint mismatch.
    UNSUPPORTED = "UNSUPPORTED"
    TIMEOUT = "TIMEOUT"
    # Tool or configuration failure (build failed, bad contract, Volta crashed).
    ERROR = "ERROR"


class Code(StrEnum):
    """Stable diagnostic codes; each maps to exactly one Status (see ``STATUS_OF``)."""

    MISMATCHED_ELEMENTS = "MISMATCHED_ELEMENTS"
    DATA_RACE = "DATA_RACE"
    DEADLOCK = "DEADLOCK"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    MISALIGNED = "MISALIGNED"
    UNINITIALIZED_READ = "UNINITIALIZED_READ"
    UNDEFINED_OUTPUT = "UNDEFINED_OUTPUT"
    TRAP = "TRAP"
    FOOTPRINT_MISMATCH = "FOOTPRINT_MISMATCH"
    NOT_CONCRETE = "NOT_CONCRETE"
    UNSUPPORTED_PTX = "UNSUPPORTED_PTX"
    PTX_PARSE = "PTX_PARSE"
    INSTRUCTION_LIMIT = "INSTRUCTION_LIMIT"
    TIMEOUT = "TIMEOUT"
    SIGNATURE_MISMATCH = "SIGNATURE_MISMATCH"
    BUILD_FAILED = "BUILD_FAILED"
    CONFIG = "CONFIG"
    VOLTA_ERROR = "VOLTA_ERROR"


STATUS_OF: dict[Code, Status] = {
    Code.MISMATCHED_ELEMENTS: Status.NOT_EQUIVALENT,
    Code.DATA_RACE: Status.RACE,
    Code.DEADLOCK: Status.DEADLOCK,
    Code.OUT_OF_BOUNDS: Status.UNSAFE,
    Code.MISALIGNED: Status.UNSAFE,
    Code.UNINITIALIZED_READ: Status.UNSAFE,
    Code.UNDEFINED_OUTPUT: Status.UNSAFE,
    Code.TRAP: Status.UNSAFE,
    Code.FOOTPRINT_MISMATCH: Status.UNSUPPORTED,
    Code.NOT_CONCRETE: Status.UNSUPPORTED,
    Code.UNSUPPORTED_PTX: Status.UNSUPPORTED,
    Code.PTX_PARSE: Status.UNSUPPORTED,
    Code.INSTRUCTION_LIMIT: Status.UNSUPPORTED,
    Code.TIMEOUT: Status.TIMEOUT,
    Code.SIGNATURE_MISMATCH: Status.ERROR,
    Code.BUILD_FAILED: Status.ERROR,
    Code.CONFIG: Status.ERROR,
    Code.VOLTA_ERROR: Status.ERROR,
}

HINTS: dict[Code, str] = {
    Code.MISMATCHED_ELEMENTS: "candidate computes a different value for the listed output elements",
    Code.DATA_RACE: "add the missing barrier (__syncthreads / __syncwarp) between the conflicting accesses",
    Code.DEADLOCK: "a barrier is not reached by every thread of the CTA (or warp); check divergent barriers",
    Code.OUT_OF_BOUNDS: "an access falls outside every declared array; check bounds and tail guards",
    Code.MISALIGNED: "vectorized access requires natural alignment; check the access width and base",
    Code.UNINITIALIZED_READ: "a value is read before it is written; check initialization and barriers",
    Code.UNDEFINED_OUTPUT: "an output element depends on an uninitialized value",
    Code.TRAP: "the kernel executes a trap instruction under this configuration",
    Code.FOOTPRINT_MISMATCH: (
        "Volta compares only CTA 0, and the two kernels write different elements there; "
        "choose shapes/launches with the same per-CTA tile"
    ),
    Code.NOT_CONCRETE: "an address or branch depends on input data; Volta needs structured CTAs",
    Code.UNSUPPORTED_PTX: "the PTX uses an instruction Volta does not model (e.g. async copies, wgmma)",
    Code.PTX_PARSE: "Volta could not parse the PTX",
    Code.INSTRUCTION_LIMIT: "symbolic execution exceeded Volta's instruction limit; try smaller shapes",
    Code.TIMEOUT: "Volta did not finish within the time budget; try smaller shapes",
    Code.SIGNATURE_MISMATCH: "both kernels share Volta's arrays and scalar params; signatures must match",
    Code.BUILD_FAILED: "lowering or nvcc compilation failed before verification",
    Code.CONFIG: "the verification contract does not fit the kernel signature",
    Code.VOLTA_ERROR: "unclassified Volta failure; see the message",
}


@dataclass(frozen=True)
class Diagnostic:
    code: Code
    message: str
    kernel: str | None = None  # "reference", "candidate", or None when not kernel-specific
    hint: str = ""

    @classmethod
    def make(cls, code: Code, message: str, kernel: str | None = None) -> Diagnostic:
        return cls(code=code, message=message, kernel=kernel, hint=HINTS[code])


@dataclass(frozen=True)
class VerifyResult:
    status: Status
    diagnostics: tuple[Diagnostic, ...] = ()
    mismatch_count: int = 0
    mismatches: tuple[str, ...] = ()  # e.g. "Out[3]"; Volta lists at most the first 10
    elements_checked: int | None = None
    runtime_s: float = 0.0  # Volta wall time
    timings: dict[str, float] = field(default_factory=dict)  # codegen_s, nvcc_s, volta_s per stage
    volta_version: str = ""
    command: tuple[str, ...] = field(default=(), repr=False)

    @property
    def passed(self) -> bool:
        """The acceptance gate: only a proof of equivalence passes."""
        return self.status is Status.EQUIVALENT

    @classmethod
    def from_diagnostics(cls, diagnostics: list[Diagnostic], **kwargs) -> VerifyResult:
        """Status is taken from the first diagnostic (the one that stopped verification)."""
        status = STATUS_OF[diagnostics[0].code] if diagnostics else Status.ERROR
        return cls(status=status, diagnostics=tuple(diagnostics), **kwargs)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["passed"] = self.passed
        return data

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
