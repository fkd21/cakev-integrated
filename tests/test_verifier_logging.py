"""Durable subprocess evidence, using small real child processes rather than a GPU."""

import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

from cakev_verify.result import Status
from cakev_verify.spec import KernelSpec
from cakev_verify.volta import Volta, run_compare

# Exercise this standalone protocol module without importing cakev's optional
# compiler-dependent package initializer on hosts without cake-ir.
_spec = importlib.util.spec_from_file_location(
    "cakev_verifier_logging_tests", Path(__file__).parents[1] / "cakev" / "verifier_api.py",
)
_api = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _api
_spec.loader.exec_module(_api)
CommandVerifier, VerificationJob, Verdict = _api.CommandVerifier, _api.VerificationJob, _api.Verdict


def job(tmp_path, timeout=2.0):
    return VerificationJob(
        "f32_add", "candidate", str(tmp_path / "reference.ptx"), "reference",
        str(tmp_path / "candidate.ptx"), "candidate", {"outputs": ["Out"]},
        timeout_s=timeout, candidate_rewrites=("commute",),
    )


def script(tmp_path, source):
    path = tmp_path / "child.py"
    path.write_text(source, encoding="utf-8")
    return [sys.executable, str(path)]


def test_adapter_preserves_exact_job_streams_and_each_invocation(tmp_path):
    argv = script(tmp_path,
        "import os, sys\n"
        "sys.stdout.buffer.write(b'prefix\\x00\\xff\\r\\n')\n"
        "sys.stdout.buffer.write(b'{\"verdict\": \"equivalent\"}\\n')\n"
        "sys.stderr.buffer.write(b'begin-' + b'x' * 9000 + b'-end\\r\\n')\n"
    )
    verifier = CommandVerifier(argv + ["{job}"])
    submitted = job(tmp_path)
    first = verifier.check(submitted)
    second = verifier.check(submitted)
    assert first.passed and second.passed
    assert first.log_dir != second.log_dir
    directory = Path(first.log_dir)
    assert directory.parent == tmp_path / "verification"
    assert first.to_dict()["log_dir"] == str(directory)
    assert json.loads((directory / "job.json").read_text()) == submitted.to_dict()
    assert (directory / "stdout.log").read_bytes() == b'prefix\x00\xff\r\n{"verdict": "equivalent"}\n'
    assert (directory / "stderr.log").read_bytes() == b"begin-" + b"x" * 9000 + b"-end\r\n"
    metadata = json.loads((directory / "process.json").read_text())
    assert metadata["command"] == argv + [str(directory / "job.json")]
    assert metadata["returncode"] == 0 and not metadata["timed_out"]
    assert metadata["timeout_s"] == submitted.timeout_s + 10.0


def test_adapter_protocol_error_keeps_untruncated_stderr(tmp_path):
    argv = script(tmp_path,
        "import sys\n"
        "sys.stderr.write('first-line\\n' + 'e' * 9000 + '\\nlast-line\\n')\n"
        "raise SystemExit(7)\n"
    )
    result = CommandVerifier(argv).check(job(tmp_path))
    assert result.verdict is Verdict.ERROR and not result.passed
    directory = Path(result.log_dir)
    assert (directory / "stderr.log").read_text() == "first-line\n" + "e" * 9000 + "\nlast-line\n"
    assert json.loads((directory / "process.json").read_text())["returncode"] == 7


def test_adapter_timeout_keeps_partial_output(tmp_path):
    argv = script(tmp_path,
        "import sys, time\n"
        "print('started', flush=True)\n"
        "print('still working', file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n"
    )
    result = CommandVerifier(argv, timeout_grace_s=0).check(job(tmp_path, timeout=1.0))
    assert result.verdict is Verdict.TIMEOUT and not result.passed
    directory = Path(result.log_dir)
    assert (directory / "stdout.log").read_text() == "started\n"
    assert (directory / "stderr.log").read_text() == "still working\n"
    metadata = json.loads((directory / "process.json").read_text())
    assert metadata["timed_out"] and metadata["returncode"] is not None


def test_volta_streams_are_nested_under_adapter_evidence(tmp_path, monkeypatch):
    argv = script(tmp_path,
        "import sys\n"
        "sys.stdout.buffer.write(b'elements: 127\\nEQUIVALENT\\n')\n"
        "sys.stderr.buffer.write(b'verifier diagnostic\\n')\n"
    )
    monkeypatch.setattr("cakev_verify.volta.compare_command", lambda *args: argv)
    monkeypatch.setattr(Volta, "version", "test executable")
    parent = tmp_path / "verification" / "adapter-test"
    monkeypatch.setenv("CAKEV_VERIFY_LOG_DIR", str(parent))
    reference = KernelSpec("ref", tmp_path / "r.ptx", "r", (128, 1, 1), (1, 1, 1), (), ())
    candidate = KernelSpec("cand", tmp_path / "c.ptx", "c", (128, 1, 1), (1, 1, 1), (), ())
    result = run_compare(reference, candidate, (), timeout=2.0, volta=Volta(Path(sys.executable)))
    assert result.status is Status.EQUIVALENT and result.elements_checked == 127
    directory, = parent.glob("volta-*")
    assert (directory / "stdout.log").read_bytes() == b"elements: 127\nEQUIVALENT\n"
    assert (directory / "stderr.log").read_bytes() == b"verifier diagnostic\n"
    metadata = json.loads((directory / "process.json").read_text())
    assert metadata["command"] == argv and metadata["returncode"] == 0


def test_volta_timeout_records_partial_output(tmp_path, monkeypatch):
    argv = script(tmp_path, "import time\nprint('before timeout', flush=True)\ntime.sleep(30)\n")
    monkeypatch.setattr("cakev_verify.volta.compare_command", lambda *args: argv)
    monkeypatch.setattr(Volta, "version", "test executable")
    monkeypatch.delenv("CAKEV_VERIFY_LOG_DIR", raising=False)
    spec = KernelSpec("kernel", tmp_path / "c.ptx", "c", (128, 1, 1), (1, 1, 1), (), ())
    result = run_compare(spec, spec, (), timeout=1.0, volta=Volta(Path(sys.executable)))
    assert result.status is Status.TIMEOUT and not result.passed
    directory, = (tmp_path / "verification").glob("volta-*")
    assert (directory / "stdout.log").read_text() == "before timeout\n"
    metadata = json.loads((directory / "process.json").read_text())
    assert metadata["timed_out"] and metadata["returncode"] is not None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process-group cleanup")
def test_outer_timeout_terminates_adapter_descendants(tmp_path):
    argv = script(tmp_path,
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(30)\n"
    )
    result = CommandVerifier(argv, timeout_grace_s=0).check(job(tmp_path, timeout=1.0))
    assert result.verdict is Verdict.TIMEOUT
    child_pid = int((Path(result.log_dir) / "stdout.log").read_text().strip())
    stat = Path(f"/proc/{child_pid}/stat")
    # A reparented zombie has exited and cannot consume compute; init will reap it.
    for _ in range(100):
        if not stat.exists() or stat.read_text().split(")", 1)[1].split()[0] == "Z":
            break
        time.sleep(0.01)
    else:
        pytest.fail(f"adapter descendant {child_pid} survived timeout cleanup")
