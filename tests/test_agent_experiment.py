"""Agent completion and process evidence checks; no model or GPU is called."""
import json
import importlib
import os
from pathlib import Path
import sys
import time
import types

import pytest

# These two modules are pure Python. Avoid the package initializer's optional
# cake-ir dependency so their real process/evidence tests also run on CPU hosts.
package = types.ModuleType("_agent_runner_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "cakev")]
sys.modules[package.__name__] = package
audit_run = importlib.import_module("_agent_runner_test.agent_audit").audit_run
audit_attempt = importlib.import_module("_agent_runner_test.agent_audit").audit_attempt
transcript_metadata = importlib.import_module("_agent_runner_test.agent_audit").transcript_metadata
runner = importlib.import_module("_agent_runner_test.agent_experiment")
agent_prompt, main, parser, run_logged = runner.agent_prompt, runner.main, runner.parser, runner.run_logged


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def complete_fixture(tmp_path, arm="C"):
    for name in ("private", "transcript"):
        (tmp_path / name).mkdir(exist_ok=True)
    write_json(tmp_path / "run.json", dict(arm=arm, workload="f32_add", target="sm_75",
                                          candidate_budget=4, min_candidates=2, max_tool_calls=20))
    write_json(tmp_path / "execution.json", dict(exit_code=0, timeout=False, error=None))
    verifier = {"verdict": "equivalent", "verifier": "volta"}
    rows = [dict(iteration=i, candidate_id=f"candidate-{i}", candidate={"kernel": "f32_add"},
                 export={"target": "sm_75", "ok": True}, accepted=True,
                 numeric={"passed": True}, timing={"median_us": 5 + i}, verifier=verifier,
                 ground_truth_correct=True, feedback={"verifier": verifier if arm == "C" else
                 ({"gate": "passed"} if arm == "B" else None)}) for i in range(2)]
    (tmp_path / "private" / "candidates.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    write_json(tmp_path / "private" / "selection.json", dict(candidate_id="candidate-1",
                ground_truth_correct=True, verifier=verifier, completed=True, selected_iteration=1))
    calls = [dict(sequence=0, name="describe_task", arguments={}, response={}),
             dict(sequence=1, name="submit_candidate", arguments={}, response={"candidate_id": "candidate-0"}),
             dict(sequence=2, name="submit_candidate", arguments={}, response={"candidate_id": "candidate-1"}),
             dict(sequence=3, name="finish", arguments={"candidate_id": "candidate-1"}, response={"selected": "candidate-1"})]
    for call in calls:
        call.update(status="completed", finished_utc="2026-12-04T00:00:00Z", elapsed_s=0.1,
                    budget_charged=call["name"] != "finish", candidate_budget_charged=call["name"] == "submit_candidate")
    (tmp_path / "private" / "tool_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8")
    write_json(tmp_path / "private" / "summary.json", dict(budget=2, accepted=2, incorrect_acceptances=0,
                selected_candidate_id="candidate-1", selected_candidate_correct=True))
    (tmp_path / "transcript" / "agent.jsonl").write_bytes(b'{"type":"test-only"}\n')
    (tmp_path / "transcript" / "stderr.txt").write_bytes(b"")
    write_json(tmp_path / "transcript" / "command.json", ["test-only-cli"])
    return rows


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_valid_completed_run(tmp_path, arm):
    complete_fixture(tmp_path, arm)
    result = audit_run(tmp_path)
    assert result["passed"] and result["candidates"] == 2
    assert result["selected_candidate_id"] == "candidate-1"


def test_transcript_usage_sums_only_reported_values(tmp_path):
    path = tmp_path / "transcript.jsonl"
    events = [{"type": "session.started", "model": "observed-model"},
              {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 60}},
              {"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 8}}]
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    meta = transcript_metadata(path, "requested-model")
    assert meta["usage"] == dict(input_tokens=150, output_tokens=28, cached_input_tokens=None)
    assert meta["observed_models"] == ["observed-model"] and meta["requested_model"] == "requested-model"
    path.write_text('{"type":"session.started"}\n', encoding="utf-8")
    meta = transcript_metadata(path, "requested-model")
    assert meta["usage"] is None and meta["observed_models"] is None


def test_attempt_audit_requires_full_requested_matrix(tmp_path):
    attempt = dict(arms=["A", "B", "C"], workloads=["f32_add"], repeats=1, budget=4,
                   min_candidates=2, max_tool_calls=20, agent="codex", model="test-only", target="sm_75", profile="abc")
    write_json(tmp_path / "attempt.json", attempt)
    for arm in attempt["arms"]:
        folder = tmp_path / arm
        folder.mkdir()
        complete_fixture(folder, arm)
        write_json(folder / "run.json", attempt | dict(arm=arm, workload="f32_add", repeat=0, candidate_budget=4))
        audit = audit_attempt(tmp_path)
        assert audit["passed"] == (arm == "C")
    assert audit["completed_runs"] == audit["expected_runs"] == 3
    config = json.loads((tmp_path / "C" / "run.json").read_text())
    config["arm"] = "B"
    write_json(tmp_path / "C" / "run.json", config)
    assert not audit_attempt(tmp_path)["passed"]


def test_zero_exit_without_finish_is_incomplete(tmp_path):
    complete_fixture(tmp_path)
    (tmp_path / "private" / "selection.json").unlink()
    result = audit_run(tmp_path)
    assert not result["passed"] and result["selected_candidate_id"] is None


@pytest.mark.parametrize("selected", ["missing", "candidate-1"])
def test_invalid_or_rejected_selection_fails(tmp_path, selected):
    rows = complete_fixture(tmp_path)
    rows[1]["accepted"] = False
    (tmp_path / "private" / "candidates.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    write_json(tmp_path / "private" / "selection.json", dict(candidate_id=selected,
                ground_truth_correct=True, verifier=rows[1]["verifier"]))
    assert not audit_run(tmp_path)["passed"]


def test_restart_summary_must_include_old_rows(tmp_path):
    complete_fixture(tmp_path)
    write_json(tmp_path / "private" / "summary.json", dict(budget=1, accepted=1, incorrect_acceptances=0))
    assert "summary lost earlier candidates" in audit_run(tmp_path)["errors"]


def test_summary_cannot_substitute_fastest_candidate_for_actual_finish(tmp_path):
    complete_fixture(tmp_path)
    path = tmp_path / "private" / "summary.json"
    summary = json.loads(path.read_text())
    summary["selected_candidate_id"] = "candidate-0"
    write_json(path, summary)
    audit = audit_run(tmp_path)
    assert not audit["passed"] and "summary does not match agent finish selection" in audit["errors"]


def test_nonzero_agent_exit_is_not_successful_even_with_selection(tmp_path):
    complete_fixture(tmp_path)
    write_json(tmp_path / "execution.json", dict(exit_code=1, timeout=False))
    assert "agent did not exit successfully" in audit_run(tmp_path)["errors"]


def test_missing_finish_tool_call_cannot_be_replaced_by_selection_file(tmp_path):
    complete_fixture(tmp_path)
    log = tmp_path / "private" / "tool_calls.jsonl"
    log.write_text("\n".join(log.read_text().splitlines()[:-1]) + "\n", encoding="utf-8")
    assert "missing successful finish call" in audit_run(tmp_path)["errors"]


def test_recovered_interrupted_tool_duration_remains_unknown(tmp_path):
    complete_fixture(tmp_path)
    log = tmp_path / "private" / "tool_calls.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    finish = calls.pop()
    interrupted = dict(sequence=3, name="list_candidates", arguments={}, response=None,
                       status="interrupted", finished_utc="2026-12-04T00:01:00Z", elapsed_s=None,
                       budget_charged=True, candidate_budget_charged=False)
    finish["sequence"] = 4
    calls.extend([interrupted, finish])
    log.write_text("".join(json.dumps(call) + "\n" for call in calls), encoding="utf-8")
    audit = audit_run(tmp_path)
    assert audit["passed"] and audit["warnings"] == ["tool call 3: interrupted; elapsed time unknown after recovery"]
    assert json.loads(log.read_text().splitlines()[3])["elapsed_s"] is None


@pytest.mark.parametrize("elapsed", [None, -1, float("nan"), float("inf")])
def test_completed_call_requires_known_finite_nonnegative_duration(tmp_path, elapsed):
    complete_fixture(tmp_path)
    log = tmp_path / "private" / "tool_calls.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    calls[0]["elapsed_s"] = elapsed
    log.write_text("".join(json.dumps(call) + "\n" for call in calls), encoding="utf-8")
    audit = audit_run(tmp_path)
    assert not audit["passed"] and "incomplete tool timing" in audit["errors"]


def test_too_few_candidates_or_empty_transcript_fails(tmp_path):
    complete_fixture(tmp_path)
    config = json.loads((tmp_path / "run.json").read_text())
    config["min_candidates"] = 3
    write_json(tmp_path / "run.json", config)
    (tmp_path / "transcript" / "agent.jsonl").write_bytes(b"")
    assert {"candidate budget/minimum", "empty agent transcript"} <= set(audit_run(tmp_path)["errors"])


def test_prompt_matches_integrated_feedback_and_small_scope():
    assert "verdict" in agent_prompt("C", 4, 2)
    assert "gate='rejected'" in agent_prompt("B", 4, 2)
    assert "verdict" not in agent_prompt("A", 4, 2)
    assert "equivalence stage" not in agent_prompt("C", 4, 2)
    args = parser().parse_args(["--agent", "codex", "--model", "explicit-model", "--out", "fresh",
                               "--arms", "C", "--workloads", "f32_add", "--budget", "4"])
    assert args.arms == ["C"] and args.workloads == ["f32_add"]


def test_existing_output_fails_before_cli(tmp_path):
    with pytest.raises(FileExistsError):
        main(["--agent", "codex", "--model", "unused", "--out", str(tmp_path)])


def test_launcher_stops_before_next_paid_run_when_finish_missing(tmp_path, monkeypatch):
    calls = []

    def fake_command(run, model, prompt, *, server):
        assert server[2] == "cakev.agent_server"
        return ["test-only-cli"]

    def fake_run(command, folder, label, timeout):
        calls.append(label)
        if label == "agent":
            complete_fixture(folder.parent)
            (folder.parent / "private" / "selection.json").unlink()
        return dict(exit_code=0, timeout=False, error=None)

    module = types.ModuleType("cakev_agent")
    module.launch = types.SimpleNamespace(AGENTS={"codex": fake_command}, server_env=lambda: {})
    monkeypatch.setitem(sys.modules, "cakev_agent", module)
    monkeypatch.setattr(runner, "run_logged", fake_run)
    with pytest.raises(SystemExit, match="incomplete"):
        main(["--agent", "codex", "--model", "test-only", "--out", str(tmp_path / "attempt"),
              "--workloads", "f32_add", "--arms", "A", "B", "C"])
    assert calls == ["cli-version", "agent"]
    execution = next((tmp_path / "attempt").glob("*/execution.json"))
    assert json.loads(execution.read_text())["completed"] is False


def test_shared_launcher_server_override_and_environment_allowlist(tmp_path, monkeypatch):
    pytest.importorskip("cake_ir")
    from cakev_agent.launch import codex_command, claude_command, server_env
    (tmp_path / "private").mkdir()
    monkeypatch.setenv("VOLTA", "/runtime/volta")
    monkeypatch.setenv("VOLTA_SRC", "/runtime/source")
    monkeypatch.setenv("UNRELATED_PRIVATE_TOKEN", "not-in-config")
    environment = server_env()
    assert environment["VOLTA"] == "/runtime/volta" and environment["VOLTA_SRC"] == "/runtime/source"
    assert "UNRELATED_PRIVATE_TOKEN" not in environment
    server = [sys.executable, "-m", "cakev.agent_server", str(tmp_path)]
    codex = codex_command(tmp_path, "test-model", "test-prompt", server=server)
    assert any("cakev.agent_server" in arg for arg in codex)
    claude_command(tmp_path, "test-model", "test-prompt", server=server)
    config = json.loads((tmp_path / "private" / "claude-mcp.json").read_text())
    assert config["mcpServers"]["cakev"]["args"] == server[1:]
    assert "not-in-config" not in json.dumps(config)


def test_real_process_streams_and_nonzero_status_are_retained(tmp_path):
    command = [sys.executable, "-c", "import os; os.write(1,b'raw\\xff\\n'); os.write(2,b'err\\x00'); raise SystemExit(7)"]
    status = run_logged(command, tmp_path, "agent", 5)
    assert status["exit_code"] == 7 and not status["timeout"]
    assert (tmp_path / "agent.jsonl").read_bytes() == b"raw\xff\n"
    assert (tmp_path / "stderr.txt").read_bytes() == b"err\x00"
    assert json.loads((tmp_path / "agent-process.json").read_text())["command"] == command


def test_timeout_preserves_partial_logs(tmp_path):
    status = run_logged([sys.executable, "-u", "-c", "import time; print('started'); time.sleep(30)"], tmp_path, "agent", 0.5)
    assert status["timeout"] and status["exit_code"] != 0
    assert b"started" in (tmp_path / "agent.jsonl").read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup is exercised on Colab")
def test_timeout_kills_descendant(tmp_path):
    marker = tmp_path / "orphan.txt"
    child = "import time,pathlib;time.sleep(2);pathlib.Path(%r).write_text('orphan')" % str(marker)
    parent = "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',%r]);print('child launched',flush=True);time.sleep(30)" % child
    status = run_logged([sys.executable, "-u", "-c", parent], tmp_path / "logs", "agent", 0.5)
    assert status["timeout"]
    time.sleep(2)
    assert not marker.exists()


def repair_fixture(tmp_path, arm="C", repaired=True, case="tail_overrun", workload="f32_add"):
    rows = complete_fixture(tmp_path, arm)
    config = json.loads((tmp_path / "run.json").read_text())
    config.update(profile="repair", repair_case=case, starting_candidate=runner.starting_candidate(case), workload=workload)
    write_json(tmp_path / "run.json", config)
    if not repaired:
        rows += [dict(rows[0], iteration=i, candidate_id=f"candidate-{i}") for i in (2, 3)]
    for i, row in enumerate(rows):
        correct = repaired and i > 0
        row["candidate"] = dict(kernel=workload, schedule=dict(threads=128 if i == 0 else 256,
            vector_width=1 if i < 2 else 2 ** (i - 1)), rewrites=[] if correct else [case])
        row.update(accepted=correct or arm == "A", ground_truth_correct=correct,
                   verifier=dict(verifier="volta", verdict="equivalent" if correct else
                                 ("race" if case == "dup_store_race" else "out_of_bounds")))
        row["feedback"] = dict(verifier=None if arm == "A" else {"gate": "passed" if correct else "rejected"})
        if arm == "C":
            row["feedback"]["verifier"].update(row["verifier"], diagnostics=[])
    (tmp_path / "private/candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    selected = rows[-1] if repaired else (rows[0] if arm == "A" else None)
    outcome = "selected" if selected else "no_accepted_candidate"
    write_json(tmp_path / "private/selection.json", dict(candidate_id=selected["candidate_id"] if selected else None,
        ground_truth_correct=selected["ground_truth_correct"] if selected else None,
        verifier=selected["verifier"] if selected else None, selected_iteration=selected["iteration"] if selected else None,
        completed=True, outcome=outcome))
    calls = [dict(name="describe_task", arguments={}, response={})]
    for row in rows:
        calls.append(dict(name="submit_candidate", arguments=dict(row["candidate"]["schedule"], rewrites=row["candidate"]["rewrites"]),
                          response={"candidate_id": row["candidate_id"]}))
    calls.append(dict(name="finish", arguments={"candidate_id": selected["candidate_id"] if selected else None},
                      response=dict(selected=selected["candidate_id"] if selected else None, completed=True, outcome=outcome)))
    for i, call in enumerate(calls):
        call.update(sequence=i, status="completed", finished_utc=f"2026-12-04T00:00:{i:02d}Z", elapsed_s=0.1,
                    budget_charged=True, candidate_budget_charged=call["name"] == "submit_candidate")
    (tmp_path / "private/tool_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    write_json(tmp_path / "private/summary.json", dict(budget=len(rows), accepted=sum(r["accepted"] for r in rows),
        incorrect_acceptances=sum(r["accepted"] and not r["ground_truth_correct"] for r in rows),
        selected_candidate_id=selected["candidate_id"] if selected else None,
        selected_candidate_correct=selected["ground_truth_correct"] if selected else None, outcome=outcome))
    return rows, calls


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_repair_audit_records_real_failure_to_first_repair(tmp_path, arm):
    repair_fixture(tmp_path, arm)
    result = audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert result["repaired"] and result["seed_failure_observed"] and result["selected_correct"]
    assert result["first_repair_iteration"] == result["completed_candidates_to_first_repair"] == 1
    assert result["charged_candidate_attempts_to_first_repair"] == 1
    assert result["failure_to_first_repair_s"] == 1
    assert result["seed_visible_accepted"] == (arm == "A")


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_unrepaired_is_valid_evidence_and_not_falsified_as_success(tmp_path, arm):
    repair_fixture(tmp_path, arm, repaired=False)
    result = audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert result["repaired"] is False and result["repair_censored"]
    assert result["first_repair_candidate_id"] is result["failure_to_first_repair_s"] is None
    assert result["outcome"] == ("selected" if arm == "A" else "no_accepted_candidate")
    assert result["selected_correct"] is (False if arm == "A" else None)


def test_missing_finish_keeps_repair_measure_but_fails_protocol(tmp_path):
    repair_fixture(tmp_path)
    (tmp_path / "private/selection.json").unlink()
    result = audit_run(tmp_path)
    assert not result["passed"] and result["repaired"]
    assert result["outcome"] == "incomplete"


def test_no_selection_before_exhaustion_is_invalid(tmp_path):
    repair_fixture(tmp_path, repaired=False)
    config = json.loads((tmp_path / "run.json").read_text())
    config["candidate_budget"] = 5
    write_json(tmp_path / "run.json", config)
    assert "no-selection outcome before candidate exhaustion" in audit_run(tmp_path)["errors"]


def test_repair_seed_must_have_actual_fault_and_matching_first_submission(tmp_path):
    rows, calls = repair_fixture(tmp_path)
    rows[0]["verifier"]["verdict"] = "unsupported"
    (tmp_path / "private/candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls[1]["arguments"]["threads"] = 512
    (tmp_path / "private/tool_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    result = audit_run(tmp_path)
    assert not result["passed"] and not result["repaired"]
    assert "first charged candidate is not starting candidate" in result["errors"]
    assert "starting candidate lacks the expected real verifier failure" in result["errors"]


def test_repair_matrix_rotation_and_neutral_prompt():
    matrix = runner.experiment_matrix(dict(profile="repair", workloads=["f32_add", "f32_mul"],
        repair_cases=["dup_store_race", "tail_overrun"], repeats=1, arms=["A", "B", "C"]))
    assert len(matrix) == 12
    assert ["".join(r["arm"] for r in matrix[i:i+3]) for i in range(0, 12, 3)] == ["ABC", "BCA", "CAB", "ABC"]
    prompt = agent_prompt("A", 4, 2, runner.starting_candidate("tail_overrun"))
    assert "known bug" not in prompt and "out_of_bounds" not in prompt
    assert "finish(null)" in prompt and "counts toward" in prompt


@pytest.mark.parametrize("fault", ["missing_finish", "nonzero", None])
def test_repair_launcher_continues_full_matrix_after_incomplete_run(tmp_path, monkeypatch, fault):
    observed = []
    def fake_command(run, model, prompt, *, server):
        return ["test-only-cli"]
    def fake_run(command, folder, label, timeout):
        if label == "agent":
            config = json.loads((folder.parent / "run.json").read_text())
            observed.append(config)
            repair_fixture(folder.parent, config["arm"], case=config["repair_case"], workload=config["workload"])
            write_json(folder.parent / "run.json", config)
            if len(observed) == 1 and fault == "missing_finish":
                (folder.parent / "private/selection.json").unlink()
            if len(observed) == 1 and fault == "nonzero":
                return dict(exit_code=1, timeout=False, error=None)
        return dict(exit_code=0, timeout=False, error=None)
    module = types.ModuleType("cakev_agent")
    module.launch = types.SimpleNamespace(AGENTS={"codex": fake_command}, server_env=lambda: {})
    monkeypatch.setitem(sys.modules, "cakev_agent", module)
    monkeypatch.setattr(runner, "run_logged", fake_run)
    out = tmp_path / "attempt"
    arguments = ["--agent", "codex", "--model", "test-only", "--out", str(out), "--profile", "repair",
                 "--budget", "4", "--min-candidates", "2", "--target", "sm_75"]
    if fault:
        with pytest.raises(SystemExit, match="Repair matrix finished"):
            main(arguments)
    else:
        main(arguments)
    assert len(observed) == 12
    attempt = json.loads((out / "attempt.json").read_text())
    assert len(attempt["expected_matrix"]) == 12
    audit = audit_attempt(out)
    assert audit["passed"] == (fault is None)
    assert audit["completed_runs"] == (11 if fault else 12)
    assert audit["expected_runs"] == 12 and audit["missing_runs"] == []
    assert len(audit["runs"]) == 12 and not audit["errors"]
    attempt["expected_matrix"][0]["arm"] = "C"
    write_json(out / "attempt.json", attempt)
    assert "frozen repair matrix differs from requested design" in audit_attempt(out)["errors"]
