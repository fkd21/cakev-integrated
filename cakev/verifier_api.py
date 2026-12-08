"""Interface between the integration loop and the equivalence checker.

Lusen's VOLTA adapter plugs in here. The simplest hookup is
``CommandVerifier``: the loop writes a ``VerificationJob`` as JSON, runs the
adapter command, and reads one JSON object from its stdout::

    {"verdict": "equivalent" | "inequivalent" | "race" | "deadlock" |
                "out_of_bounds" | "unsupported" | "timeout" | "unknown" | "error",
     "diagnostics": [{"code": "...", "severity": "error", "message": "...", "path": "..."}]}

Only ``equivalent`` passes the gate. Everything else, including timeouts,
unsupported kernels, and tool errors, fails closed.
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:  # Python >= 3.8
    from typing import Protocol
except ImportError:  # pragma: no cover
    Protocol = object  # type: ignore


class Verdict(str, Enum):
    EQUIVALENT = "equivalent"
    INEQUIVALENT = "inequivalent"
    RACE = "race"
    DEADLOCK = "deadlock"
    OUT_OF_BOUNDS = "out_of_bounds"
    UNSUPPORTED = "unsupported"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"
    ERROR = "error"


PASSING_VERDICTS = frozenset({Verdict.EQUIVALENT})


@dataclass(frozen=True)
class VerificationJob:
    kernel: str
    candidate_id: str
    reference_ptx: str
    reference_entry: str
    candidate_ptx: str
    candidate_entry: str
    annotations: Dict[str, Any]
    timeout_s: float = 600.0
    # Provenance for logging and for the test-only oracle. Never needed by VOLTA.
    candidate_rewrites: Sequence[str] = ()

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["candidate_rewrites"] = list(self.candidate_rewrites)
        return value


@dataclass
class VerifierResult:
    verdict: Verdict
    verifier: str
    elapsed_s: float
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    raw: Optional[str] = None
    log_dir: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.verdict in PASSING_VERDICTS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "passed": self.passed,
            "verifier": self.verifier,
            "elapsed_s": self.elapsed_s,
            "diagnostics": list(self.diagnostics),
            "log_dir": self.log_dir,
        }


class Verifier(Protocol):
    name: str

    def check(self, job: VerificationJob) -> VerifierResult: ...


class UnconfiguredVerifier:
    """Default: no verifier wired in yet, so every candidate fails the gate."""

    name = "unconfigured"

    def check(self, job: VerificationJob) -> VerifierResult:
        return VerifierResult(
            Verdict.ERROR,
            self.name,
            0.0,
            [
                {
                    "code": "CAKEV-VER000",
                    "severity": "error",
                    "message": "no verifier configured (pass --verifier-cmd for the VOLTA adapter)",
                    "path": "verifier",
                }
            ],
        )


class CommandVerifier:
    """Run an external adapter. ``{job}`` in the argv is replaced by the job JSON path."""

    def __init__(
        self, argv: Sequence[str], name: str = "command", *, timeout_grace_s: float = 10.0,
    ) -> None:
        if isinstance(argv, str):
            argv = shlex.split(argv)
        self.argv = list(argv)
        self.name = name
        self.timeout_grace_s = max(0.0, timeout_grace_s)

    def check(self, job: VerificationJob) -> VerifierResult:
        from cakev_verify.volta import _log_directory, _run_logged_command

        start = time.perf_counter()
        log_dir = _log_directory(job.candidate_ptx, "adapter")
        job_path = log_dir / "job.json"
        job_path.write_text(json.dumps(job.to_dict(), indent=2) + "\n", encoding="utf-8")
        argv = [item.replace("{job}", str(job_path)) for item in self.argv]
        environment = {**os.environ, "CAKEV_VERIFY_LOG_DIR": str(log_dir)}
        process, timed_out, error = _run_logged_command(
            argv, log_dir, job.timeout_s + self.timeout_grace_s,
            env=environment, process_group=True,
        )
        if timed_out:
            return VerifierResult(
                Verdict.TIMEOUT, self.name, time.perf_counter() - start,
                raw=process.stdout, log_dir=str(log_dir),
            )
        if error is not None:
            return self._error(start, "could not run verifier: %s" % error, log_dir)
        elapsed = time.perf_counter() - start
        lines = [line for line in process.stdout.splitlines() if line.strip()]
        try:
            payload = json.loads(lines[-1]) if lines else None
        except ValueError:
            payload = None
        if not isinstance(payload, dict) or "verdict" not in payload:
            return self._error(
                start,
                "verifier exited %d without a JSON verdict; stderr: %s"
                % (process.returncode, process.stderr[-2000:]),
                log_dir,
            )
        try:
            verdict = Verdict(payload["verdict"])
        except ValueError:
            verdict = Verdict.UNKNOWN
        return VerifierResult(
            verdict, self.name, elapsed, list(payload.get("diagnostics", [])), process.stdout,
            str(log_dir),
        )

    def _error(self, start: float, message: str, log_dir: Optional[Path] = None) -> VerifierResult:
        return VerifierResult(
            Verdict.ERROR,
            self.name,
            time.perf_counter() - start,
            [{"code": "CAKEV-VER001", "severity": "error", "message": message, "path": "verifier"}],
            log_dir=None if log_dir is None else str(log_dir),
        )


class LabelOracleVerifier:
    """TEST-ONLY stand-in that answers from the rewrite catalog's ground truth.

    It lets the full loop run before the VOLTA adapter is ready. Its results
    are *not* verification results and must never be reported as such.
    """

    name = "label-oracle (test only)"

    def check(self, job: VerificationJob) -> VerifierResult:
        from .rewrites import REWRITES

        verdict = Verdict.EQUIVALENT
        diagnostics = []
        for name in job.candidate_rewrites:
            rewrite = REWRITES.get(name)
            if rewrite is None:
                verdict = Verdict.ERROR
                break
            if not rewrite.correct:
                verdict = Verdict(rewrite.expected_verifier)
                diagnostics.append(
                    {
                        "code": "ORACLE-%s" % verdict.value.upper(),
                        "severity": "error",
                        "message": "%s: %s" % (verdict.value, rewrite.summary),
                        "path": "store",
                    }
                )
                break
        return VerifierResult(verdict, self.name, 0.0, diagnostics)


def make_verifier(kind: str, command: Optional[str] = None) -> Verifier:
    if kind == "none":
        return UnconfiguredVerifier()
    if kind == "label-oracle":
        return LabelOracleVerifier()
    if kind == "cmd":
        if not command:
            raise ValueError("--verifier cmd needs --verifier-cmd")
        return CommandVerifier(command, name="volta-adapter")
    raise ValueError("unknown verifier kind %r" % kind)
