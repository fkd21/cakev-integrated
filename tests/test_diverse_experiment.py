"""Launcher matrix, durable failures, and source-freeze checks without a model/GPU."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
import zipfile

import pytest

from tools import diverse_evidence as evidence
from tools import summarize_diverse_results as reporter


package = types.ModuleType("_diverse_launcher_test")
package.__path__ = [str(Path(__file__).parents[1] / "cakev")]
sys.modules[package.__name__] = package
launcher = importlib.import_module(package.__name__ + ".diverse_experiment")


def test_frozen_matrix_and_feedback_controller_crossing():
    matrix = evidence.expected_matrix()
    assert len(matrix) == len({reporter.cell_key(row) for row in matrix}) == 72
    for position in range(4):
        counts = [sum(row["condition"] == condition for row in matrix[position::4])
                  for condition in evidence.CONDITIONS]
        assert max(counts) - min(counts) <= 1
    assert all(row["condition"] == row["arm"] + "_" + row["loop"] for row in matrix)
    for task in evidence.TASKS:
        assert sum(row["task_id"] == task for row in matrix) == 12
    seed = {"diverse_repair": launcher.starting_variant("warp_transpose").to_dict()}
    for arm in ("B", "C"):
        simple, v2 = [launcher.agent_prompt(arm, loop, seed) for loop in ("simple", "v2")]
        for prompt in (simple, v2):
            assert "five distinct candidate attempts" in prompt and "24 charged tool calls" in prompt
            assert "900 seconds" in prompt and "finish(null)" in prompt
            assert "Stop immediately" in prompt and "before the common bounds precheck" in prompt
            assert "preflight" not in prompt and "shortest" not in prompt
        assert "persistent plan queue" not in simple and "persistent plan queue" in v2
        assert "Two alternatives are not required" in v2


@pytest.mark.parametrize("options", [
    ["--budget", "6"], ["--min-candidates", "2"], ["--repeats", "1"],
    ["--timeout", "1200"], ["--target", "sm_80"], ["--arms", "C_v2"],
    ["--tasks", "tile_loop"],
])
def test_matrix_cannot_be_filtered_or_given_unequal_budget(tmp_path, monkeypatch, options):
    def unexpected(*_):
        raise AssertionError("invalid protocol must be rejected before loading preflight")
    monkeypatch.setattr(evidence, "load_preflight", unexpected)
    with pytest.raises(SystemExit) as exc:
        launcher.main(["--preflight", str(tmp_path / "none.json"), "--out", str(tmp_path / "attempt"), *options])
    assert exc.value.code == 2 and not (tmp_path / "attempt").exists()


def fixture(tmp_path, monkeypatch, *, first_audit_fails=False, source_mismatch=False):
    project = tmp_path / "project"
    (project / "cakev").mkdir(parents=True)
    (project / "tools").mkdir()
    protocol = project / "tools/diverse_protocol.md"
    protocol.write_text("test-only frozen protocol", encoding="utf-8")
    source = project / "cakev/frozen.py"
    source.write_text("# test-only source\n", encoding="utf-8")
    preflight = tmp_path / "preflight.json"
    preflight.write_text("{}", encoding="utf-8")
    table = {"valid": True, "errors": [], "sha256": "a" * 64,
             "data": {"protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
                      "source_sha256": {"cakev/frozen.py": "0" * 64 if source_mismatch else hashlib.sha256(source.read_bytes()).hexdigest()}}}
    monkeypatch.setattr(launcher, "__file__", str(project / "cakev/diverse_experiment.py"))
    monkeypatch.setattr(evidence, "load_preflight", lambda path: table)
    commands, audits = [], []

    def run_logged(command, folder, label, timeout):
        folder.mkdir(parents=True, exist_ok=True)
        if label == "cli-version":
            (folder / "cli-version-stdout.txt").write_text("codex-cli 0.174.0\n", encoding="utf-8")
        else:
            commands.append(command)
            (folder / "agent.jsonl").write_text('{"type":"test-only"}\n', encoding="utf-8")
            (folder / "stderr.txt").write_text("", encoding="utf-8")
        return {"state": "finished", "exit_code": 0, "timeout": False, "error": None, "wall_s": 1.0}

    def audit(run, *, preflight_path, table):
        assert preflight_path == preflight.resolve()
        assert (run / "execution.json").is_file(), "process evidence must precede audit"
        passed = not first_audit_fails or bool(audits)
        audits.append(run)
        return {"passed": passed, "errors": [] if passed else ["test-only incomplete run"]}

    def command(run, model, prompt, *, server):
        assert server[:3] == [sys.executable, "-m", "cakev.diverse_server"]
        assert Path(server[3]) == run
        assert list((run / "public").iterdir()) == [run / "public/TASK.md"]
        assert "preflight_sha256" not in prompt and "source_sha256" not in prompt
        return ["test-only-agent", model, str(run / "public"), prompt]

    agent = types.ModuleType("cakev_agent")
    agent.launch = types.SimpleNamespace(AGENTS={"codex": command}, server_env=lambda: {})
    monkeypatch.setitem(sys.modules, "cakev_agent", agent)
    monkeypatch.setattr(launcher, "run_logged", run_logged)
    monkeypatch.setattr(reporter, "audit_run", audit)
    monkeypatch.setattr(reporter, "collect_report", lambda results, preflight: {"protocol_complete": not first_audit_fails})
    return preflight, tmp_path / "attempt", commands, audits


@pytest.mark.parametrize("first_audit_fails", [False, True])
def test_full_matrix_runs_once_and_retains_failed_sessions(tmp_path, monkeypatch, first_audit_fails):
    preflight, out, commands, audits = fixture(tmp_path, monkeypatch, first_audit_fails=first_audit_fails)
    argv = ["--preflight", str(preflight), "--out", str(out)]
    if first_audit_fails:
        with pytest.raises(SystemExit, match="All scheduled sessions attempted"):
            launcher.main(argv)
    else:
        launcher.main(argv)
    assert len(commands) == len(audits) == 72
    attempt = json.loads((out / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["expected_matrix"] == evidence.expected_matrix()
    configs = [json.loads((run / "run.json").read_text(encoding="utf-8")) for run in audits]
    assert [config["matrix_index"] for config in configs] == list(range(72))
    assert [reporter.cell_key(config) for config in configs] == [reporter.cell_key(row) for row in evidence.expected_matrix()]
    assert all((cfg["candidate_budget"], cfg["min_candidates"], cfg["max_tool_calls"], cfg["timeout"]) == (5, 0, 24, 900) for cfg in configs)
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert progress["finished"] == 72 and progress["passed"] == 72 - int(first_audit_fails)
    first = json.loads((audits[0] / "execution.json").read_text(encoding="utf-8"))
    assert first["completed"] is not first_audit_fails
    with zipfile.ZipFile(out / "agent_source.zip") as source:
        assert set(source.namelist()) == {"cakev/frozen.py", "tools/diverse_protocol.md"}
    with pytest.raises(FileExistsError):
        launcher.main(argv)
    assert len(commands) == 72, "a repeated destination must not restart model sessions"


def test_changed_execution_source_blocks_before_attempt_creation(tmp_path, monkeypatch):
    preflight, out, commands, _ = fixture(tmp_path, monkeypatch, source_mismatch=True)
    with pytest.raises(SystemExit) as exc:
        launcher.main(["--preflight", str(preflight), "--out", str(out)])
    assert exc.value.code == 2 and not out.exists() and not commands
