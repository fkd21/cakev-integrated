"""Run ``volta compare`` and turn its text output into a ``VerifyResult``.

Volta is used unmodified: the wrapper builds the command line from two ``KernelSpec``s,
runs it under a timeout, and classifies stdout/stderr and the exit code.
"""

from __future__ import annotations

import functools
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .result import Code, Diagnostic, Status, VerifyResult
from .spec import Array, KernelSpec

ARRAY_BASE = 0x100000
ARRAY_ALIGN = 0x10000  # gaps between arrays, so an overrun cannot land inside a neighbour

# Volta error text -> diagnostic code, first match wins (messages from volta_analysis Display impls).
_ERROR_PATTERNS: list[tuple[re.Pattern[str], Code]] = [
    (re.compile(p, re.IGNORECASE), code)
    for p, code in [
        (r"data race", Code.DATA_RACE),
        (r"\bdeadlock\b", Code.DEADLOCK),
        (r"out-of-bounds", Code.OUT_OF_BOUNDS),
        (r"misaligned|wmma stride", Code.MISALIGNED),
        (r"is undefined \(uninitialized read\)", Code.UNDEFINED_OUTPUT),
        (r"read of uninitialized", Code.UNINITIALIZED_READ),
        (r"trap reached", Code.TRAP),
        (r"output shape mismatch", Code.FOOTPRINT_MISMATCH),
        (r"is symbolic at", Code.NOT_CONCRETE),
        (r"instruction limit exceeded", Code.INSTRUCTION_LIMIT),
        (r"unsupported|lowering failed", Code.UNSUPPORTED_PTX),
        (r"configuration error|is not a declared output array", Code.CONFIG),
    ]
]
_KERNEL_PREFIX = {"reference kernel: ": "reference", "optimized kernel: ": "candidate"}
_STARTUP_ADVICE = " (cannot start Volta; run `source scripts/env.sh`, which puts libz3 on LD_LIBRARY_PATH)"


def _log_directory(candidate_ptx: str | Path, prefix: str) -> Path:
    """Keep invocation evidence beside the exported candidate, inside its run archive."""
    root = Path(candidate_ptx).resolve().parent / "verification"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix + "-", dir=root))


def _run_logged_command(
    command: Sequence[str], log_dir: Path, timeout: float, *,
    env: dict[str, str] | None = None, process_group: bool = False,
) -> tuple[subprocess.CompletedProcess, bool, str | None]:
    """Capture exact streams on disk, including output produced before a timeout.

    The outer adapter owns a POSIX process group; its Volta subprocess remains in
    that group so an outer timeout also terminates the verifier. Direct Volta
    calls terminate their own subprocess on timeout.
    """
    command = list(command)
    log_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    metadata = {
        "command": command, "cwd": str(Path.cwd()), "timeout_s": timeout,
        "started_unix_s": time.time(), "state": "starting", "returncode": None,
        "timed_out": False, "error": None,
    }
    metadata_path = log_dir / "process.json"

    def save() -> None:
        metadata["elapsed_s"] = time.monotonic() - start
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    save()
    grouped = process_group and os.name == "posix"
    with (log_dir / "stdout.log").open("wb") as stdout, (log_dir / "stderr.log").open("wb") as stderr:
        try:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, env=env, start_new_session=grouped,
            )
        except OSError as exc:
            metadata.update(state="launch_error", error=str(exc))
        else:
            metadata.update(state="running", pid=process.pid)
            save()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                metadata["timed_out"] = True
                if grouped:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
            metadata.update(state="finished", returncode=process.returncode)
    save()
    completed = subprocess.CompletedProcess(
        command, metadata["returncode"],
        (log_dir / "stdout.log").read_text(encoding="utf-8", errors="replace"),
        (log_dir / "stderr.log").read_text(encoding="utf-8", errors="replace"),
    )
    return completed, metadata["timed_out"], metadata["error"]


@dataclass(frozen=True)
class Volta:
    """Location of the Volta binary. Defaults come from scripts/env.sh ($VOLTA, $VOLTA_SRC)."""

    binary: Path
    source: Path | None = None  # Volta checkout, used to report the exact commit

    @classmethod
    def from_env(cls) -> Volta:
        binary = os.environ.get("VOLTA", str(Path.home() / ".cache/volta-target/release/volta"))
        source = os.environ.get("VOLTA_SRC")
        return cls(Path(binary), Path(source) if source else None)

    @property
    def runnable(self) -> bool:
        """False when the binary is missing or cannot start (e.g. libz3 not on LD_LIBRARY_PATH)."""
        return not self.version.startswith("unavailable")

    @functools.cached_property
    def version(self) -> str:
        try:
            version = subprocess.run(
                [str(self.binary), "--version"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            return f"unavailable ({exc})"
        if self.source is not None:
            commit = subprocess.run(
                ["git", "-C", str(self.source), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if commit:
                version += f" ({commit})"
        return version


def layout(arrays: Sequence[Array]) -> list[tuple[Array, int]]:
    """Assign each array a base address, separated by unmapped gaps."""
    placed, base = [], ARRAY_BASE
    for array in arrays:
        placed.append((array, base))
        end = base + array.elem_bytes * array.length
        base = (end // ARRAY_ALIGN + 2) * ARRAY_ALIGN
    return placed


def compare_command(
    volta: Volta, reference: KernelSpec, candidate: KernelSpec, check: Sequence[str], verify_numeric: bool
) -> list[str]:
    def dims(d: tuple[int, int, int]) -> str:
        return ",".join(map(str, d))

    cmd = [
        str(volta.binary),
        "--no-log-file",
        "compare",
        str(reference.ptx),
        str(candidate.ptx),
        "--kernel1",
        reference.entry,
        "--kernel2",
        candidate.entry,
        "-b",
        dims(reference.block),
        "-g",
        dims(reference.grid),
        "--block2",
        dims(candidate.block),
        "--grid2",
        dims(candidate.grid),
        "--no-profile",
    ]
    for array, base in layout(reference.arrays):
        cmd += ["--array", f"{array.name}:{base:#x}:{array.elem_bytes}:{array.length}:{array.kind}"]
    for param in reference.params:
        cmd += ["--param", param.to_cli()]
    for name in check:
        cmd += ["--check-array", name]
    if verify_numeric:
        cmd.append("--verify-numeric")
    return cmd


def classify(message: str, kernel: str | None = None) -> Diagnostic:
    for pattern, code in _ERROR_PATTERNS:
        if pattern.search(message):
            return Diagnostic.make(code, message, kernel)
    return Diagnostic.make(Code.VOLTA_ERROR, message, kernel)


def parse_output(stdout: str, stderr: str, returncode: int, **kwargs) -> VerifyResult:
    """Classify one ``volta compare`` run. ``kwargs`` are passed through to VerifyResult."""
    checked = re.search(r"elements: (\d+)", stdout)
    elements = int(checked.group(1)) if checked else None

    # --- verdicts printed on stdout ---
    if returncode == 0 and re.search(r"^EQUIVALENT$", stdout, re.MULTILINE):
        return VerifyResult(Status.EQUIVALENT, elements_checked=elements, **kwargs)
    not_eq = re.search(r"^NOT EQUIVALENT: (\d+) mismatched", stdout, re.MULTILINE)
    if not_eq:
        listed = tuple(re.findall(r"^  (\w+\[\d+\])$", stdout, re.MULTILINE))
        diag = Diagnostic.make(Code.MISMATCHED_ELEMENTS, f"{not_eq.group(1)} output element(s) differ")
        return VerifyResult(
            Status.NOT_EQUIVALENT,
            diagnostics=(diag,),
            mismatch_count=int(not_eq.group(1)),
            mismatches=listed,
            elements_checked=elements,
            **kwargs,
        )

    # --- failures reported as "error: ..." on stderr ---
    diagnostics = []
    for line in stderr.splitlines():
        if not line.startswith("error: "):
            continue
        message, kernel = line.removeprefix("error: "), None
        for prefix, who in _KERNEL_PREFIX.items():
            if message.startswith(prefix):
                message, kernel = message.removeprefix(prefix), who
        diagnostics.append(classify(message, kernel))
    if not diagnostics:
        text = stderr.strip() or stdout.strip() or f"volta exited with code {returncode}"
        if returncode in (126, 127) or "error while loading shared libraries" in stderr:
            # The binary did not start; nothing was analysed.
            diagnostics.append(Diagnostic.make(Code.VOLTA_ERROR, f"{text}{_STARTUP_ADVICE}"))
        else:
            # PTX parse errors are printed as a source-annotated report without the "error: " prefix.
            code = Code.PTX_PARSE if returncode != 0 and stderr.strip() else Code.VOLTA_ERROR
            diagnostics.append(Diagnostic.make(code, text))
    return VerifyResult.from_diagnostics(diagnostics, elements_checked=elements, **kwargs)


def run_compare(
    reference: KernelSpec,
    candidate: KernelSpec,
    check: Sequence[str],
    *,
    timeout: float,
    verify_numeric: bool = True,
    volta: Volta | None = None,
) -> VerifyResult:
    volta = volta or Volta.from_env()
    cmd = compare_command(volta, reference, candidate, check, verify_numeric)
    meta = {"volta_version": volta.version, "command": tuple(cmd)}
    start = time.monotonic()

    def elapsed() -> dict:
        runtime = time.monotonic() - start
        return {"runtime_s": runtime, "timings": {"volta_s": runtime}}

    parent_log = os.environ.get("CAKEV_VERIFY_LOG_DIR")
    if parent_log:
        root = Path(parent_log)
        root.mkdir(parents=True, exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="volta-", dir=root))
    else:
        log_dir = _log_directory(candidate.ptx, "volta")
    proc, timed_out, error = _run_logged_command(cmd, log_dir, timeout)
    if timed_out:
        diag = Diagnostic.make(Code.TIMEOUT, f"volta compare exceeded {timeout:g} s")
        return VerifyResult.from_diagnostics([diag], **elapsed(), **meta)
    if error is not None:
        diag = Diagnostic.make(Code.VOLTA_ERROR, f"cannot run {volta.binary}: {error}{_STARTUP_ADVICE}")
        return VerifyResult.from_diagnostics([diag], **elapsed(), **meta)
    return parse_output(proc.stdout, proc.stderr, proc.returncode, **elapsed(), **meta)
