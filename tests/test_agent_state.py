"""Agent persistence and redaction regressions; fake evaluation is confined to tests."""
import ast
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("agent_state_under_test", ROOT / "cakev/agent_state.py")
state = importlib.util.module_from_spec(spec)
spec.loader.exec_module(state)
# Exercise the production summary implementation without importing CUDA/cake-ir.
tree = ast.parse((ROOT / "cakev/pipeline.py").read_text(encoding="utf-8"))
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "summarize")
module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function], type_ignores=[])
scope = {}
exec(compile(ast.fix_missing_locations(module), "pipeline-summary", "exec"), scope)


def args(threads=128, width=1, rewrite=None):
    return dict(threads=threads, vector_width=width, rewrites=[] if rewrite is None else [rewrite], rationale="unit-test hypothesis")


def make_run(tmp_path, arm="C", budget=3, minimum=1, tools=32):
    config = dict(workload="f32_add", arm=arm, target="sm_75", candidate_budget=budget,
                  min_candidates=minimum, max_tool_calls=tools)
    (tmp_path / "run.json").write_text(json.dumps(config))
    return config


def open_session(path, config, evaluate=None):
    def fake_evaluate(arguments, iteration):
        rw = arguments["rewrites"]
        correct = not rw or rw == ["commute"]
        numeric = rw != ["wrong_operand"]
        verdict = "equivalent" if correct else "out_of_bounds"
        accepted = numeric and (config["arm"] == "A" or correct)
        candidate = dict(kernel="f32_add", schedule=dict(threads=arguments["threads"], vector_width=arguments["vector_width"]), rewrites=rw)
        cid = f"{arguments['threads']}-{arguments['vector_width']}-{'-'.join(rw)}"
        verifier = dict(verdict=verdict, passed=correct, verifier="unit-test only") if numeric else None
        record = dict(iteration=iteration, candidate=candidate, candidate_id=cid,
                      ground_truth_correct=correct, accepted=accepted,
                      stage="accepted" if accepted else ("verifier" if numeric else "numeric"),
                      numeric=dict(passed=numeric), verifier=verifier,
                      verifier_gating=numeric and config["arm"] != "A",
                      timing=dict(median_us=iteration + 1) if accepted else None,
                      wall_s=dict(export=1, numeric=2, verifier=3))
        feedback = {k: record[k] for k in ("iteration", "candidate", "candidate_id", "accepted", "stage", "numeric")}
        feedback.update(diagnostics=[], latency_us=iteration + 1 if accepted else None,
                        ground_truth_correct=correct,
                        verifier=dict(gate="passed" if correct else "rejected", verdict=verdict,
                                      diagnostics=[{"code": "TEST"}], raw="private evidence") if numeric else None)
        return record, feedback
    task = dict(threads=[128, 256, 512], vector_width=[1, 2, 4],
                rewrites=[dict(name=n) for n in ("commute", "wrong_operand", "tail_overrun")])
    return state.AgentSession(path, task, evaluate or fake_evaluate,
                              lambda rows: scope["summarize"](state.records_for_summary(rows), SimpleNamespace(value=config["arm"])))


def test_restart_summary_includes_entire_ledger_and_duplicates_do_not_charge(tmp_path):
    config = make_run(tmp_path, arm="A")
    session = open_session(tmp_path, config)
    first = session.call("submit_candidate", args(rewrite="tail_overrun"))
    session = open_session(tmp_path, config)
    assert session.budget()["budget_left"] == 2
    assert session.call("submit_candidate", args(rewrite="tail_overrun")) == first
    assert session.budget()["budget_left"] == 2
    session.call("submit_candidate", args(256))
    summary = json.loads((tmp_path / "private/summary.json").read_text())
    assert summary["budget"] == summary["accepted"] == 2
    assert summary["incorrect_acceptances"] == 1
    assert summary["best_observed_candidate_id"] == first["candidate_id"]
    assert summary["best_observed_candidate_correct"] is False
    assert summary["selected_candidate_id"] is None
    assert summary["selected_candidate_correct"] is None
    assert summary["end_to_end_s"] == 12
    calls = state._read_lines(tmp_path / "private/tool_calls.jsonl")
    assert [c["candidate_budget_charged"] for c in calls] == [True, False, True]
    assert all(c["status"] == "completed" and c["elapsed_s"] >= 0 for c in calls)


@pytest.mark.parametrize("arm,keys", [("A", None), ("B", {"gate"}), ("C", {"gate", "verdict", "diagnostics"})])
def test_feedback_and_tool_logs_remain_redacted_after_restart(tmp_path, arm, keys):
    config = make_run(tmp_path, arm=arm)
    session = open_session(tmp_path, config)
    feedback = session.call("submit_candidate", args(rewrite="tail_overrun"))
    session = open_session(tmp_path, config)
    listed = session.call("list_candidates", {})["candidates"][0]
    assert feedback == listed and "ground_truth_correct" not in feedback
    assert feedback["verifier"] is None if keys is None else set(feedback["verifier"]) == keys
    for call in state._read_lines(tmp_path / "private/tool_calls.jsonl"):
        assert "ground_truth_correct" not in json.dumps(call["response"])
        assert "private evidence" not in json.dumps(call["response"])


def test_finish_requires_minimum_and_accepted_candidate_and_is_immutable(tmp_path):
    config = make_run(tmp_path, minimum=2)
    session = open_session(tmp_path, config)
    first = session.call("submit_candidate", args())
    assert session.call("finish", dict(candidate_id=first["candidate_id"]))["error"] == "minimum_candidates_not_met"
    rejected = session.call("submit_candidate", args(rewrite="wrong_operand"))
    assert session.call("finish", dict(candidate_id=rejected["candidate_id"]))["error"] == "select_an_accepted_candidate"
    assert not session.selection_path.exists()
    result = session.call("finish", dict(candidate_id=first["candidate_id"]))
    original = session.selection_path.read_bytes()
    session = open_session(tmp_path, config)
    assert session.call("finish", dict(candidate_id=first["candidate_id"])) == result
    assert session.call("finish", dict(candidate_id="other"))["error"] == "run_completed"
    assert session.call("submit_candidate", args(512))["error"] == "run_completed"
    assert session.selection_path.read_bytes() == original


def test_finish_available_after_tool_limit_and_candidate_limit_persist(tmp_path):
    config = make_run(tmp_path, budget=1, tools=1)
    session = open_session(tmp_path, config)
    first = session.call("submit_candidate", args())
    session = open_session(tmp_path, config)
    assert session.call("describe_task", {})["error"] == "tool_budget_exhausted"
    assert session.call("finish", dict(candidate_id=first["candidate_id"]))["completed"]
    assert sum(c["budget_charged"] for c in session.calls) == 1
    assert session.budget()["budget_left"] == 0


def test_summary_preserves_actual_finish_instead_of_fastest_candidate(tmp_path):
    config = make_run(tmp_path, minimum=2)
    session = open_session(tmp_path, config)
    faster = session.call("submit_candidate", args())
    chosen = session.call("submit_candidate", args(256))
    assert session.call("finish", dict(candidate_id=chosen["candidate_id"]))["completed"]
    open_session(tmp_path, config)
    summary = json.loads((tmp_path / "private/summary.json").read_text())
    assert summary["selected_candidate_id"] == chosen["candidate_id"]
    assert summary["selected_candidate_correct"] is True
    assert summary["best_observed_candidate_id"] == faster["candidate_id"]
    assert summary["best_observed_candidate_correct"] is True


def test_evaluation_error_keeps_arguments_traceback_and_budget(tmp_path):
    config = make_run(tmp_path)
    def fail(arguments, iteration):
        pending = state._read_lines(tmp_path / "private/tool_calls.jsonl")[-1]
        assert pending["status"] == "running" and pending["candidate_budget_charged"]
        raise RuntimeError("private evaluator detail")
    session = open_session(tmp_path, config, fail)
    response = session.call("submit_candidate", args())
    assert response == dict(error="tool_error", message="RuntimeError")
    session = open_session(tmp_path, config)
    assert session.budget()["budget_left"] == 2
    assert session.call("submit_candidate", args())["error"] == "candidate_incomplete"
    logged = session.calls[0]
    assert logged["arguments"] == args() and logged["status"] == "error"
    assert "private evaluator detail" in logged["error"]
    assert "private evaluator detail" not in json.dumps(logged["response"])
    successful = session.call("submit_candidate", args(256))
    assert successful["iteration"] == 0
    assert session.budget()["budget_left"] == 1
    assert len(session.saved) == 1


def test_interrupted_call_is_recovered_without_budget_refund(tmp_path):
    config = make_run(tmp_path)
    session = open_session(tmp_path, config)
    session.calls.append(dict(sequence=0, name="submit_candidate", arguments=args(), response=None,
                              status="running", budget_charged=True, candidate_budget_charged=True))
    session._save_calls()
    restarted = open_session(tmp_path, config)
    assert restarted.calls[0]["status"] == "interrupted"
    assert restarted.budget()["budget_left"] == 2
    assert restarted.call("submit_candidate", args())["error"] == "candidate_incomplete"


def test_unvalidated_1024_and_invalid_rewrites_do_not_consume_candidate_budget(tmp_path):
    config = make_run(tmp_path)
    session = open_session(tmp_path, config)
    assert session.call("submit_candidate", args(1024))["error"] == "invalid_schedule"
    assert session.call("submit_candidate", args(rewrite="unknown"))["error"] == "invalid_rewrite"
    assert session.budget()["budget_left"] == 3


@pytest.mark.parametrize("failed_file", ["candidates.jsonl", "selection.json"])
def test_failed_persistence_does_not_publish_an_uncommitted_result(tmp_path, monkeypatch, failed_file):
    config = make_run(tmp_path)
    session = open_session(tmp_path, config)
    accepted = session.call("submit_candidate", args()) if failed_file == "selection.json" else None
    original = state._atomic_text

    def fail_write(path, text):
        if path.name == failed_file:
            raise OSError("simulated unavailable storage")
        original(path, text)

    monkeypatch.setattr(state, "_atomic_text", fail_write)
    response = session.call("finish", dict(candidate_id=accepted["candidate_id"])) if accepted else session.call("submit_candidate", args())
    assert response["error"] == "tool_error"
    assert not (tmp_path / "private" / failed_file).exists()
    assert session.selection is None
    assert len(session.saved) == (1 if accepted else 0)
    monkeypatch.setattr(state, "_atomic_text", original)
    restored = open_session(tmp_path, config)
    assert restored.budget()["budget_left"] == 2
    if accepted:
        assert restored.call("finish", dict(candidate_id=accepted["candidate_id"]))["completed"]
    else:
        assert restored.call("submit_candidate", args())["error"] == "candidate_incomplete"


def test_actual_mcp_tool_registration_and_restart(tmp_path, monkeypatch):
    pytest.importorskip("cake_ir")
    pytest.importorskip("mcp")
    from cakev import agent_server
    config = make_run(tmp_path, minimum=2)
    fake_evaluate = open_session(tmp_path, config).evaluate

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, candidate, iteration):
            row, feedback = fake_evaluate(dict(threads=candidate.params.threads,
                vector_width=candidate.params.vector_width, rewrites=list(candidate.rewrites),
                rationale=candidate.rationale), iteration)
            return SimpleNamespace(to_dict=lambda: row, feedback=feedback)

        def feedback_for_agent(self, record):
            return SimpleNamespace(to_dict=lambda: record.feedback)

    monkeypatch.setattr(agent_server, "Pipeline", FakePipeline)
    server = agent_server.create_server(tmp_path)

    def call(name, arguments):
        result = asyncio.run(server.call_tool(name, arguments))
        return json.loads(result.content[0].text)

    task = call("describe_task", {})
    assert task["threads"] == [128, 256, 512]
    assert set(task["feedback_schema"]["verifier"]) == {"gate", "verdict", "diagnostics"}
    first = call("submit_candidate", args())
    call("submit_candidate", args(256))
    assert call("finish", dict(candidate_id=first["candidate_id"]))["completed"]
    server = agent_server.create_server(tmp_path)
    listed = call("list_candidates", {})
    assert listed["completed"] and len(listed["candidates"]) == 2
    assert json.loads((tmp_path / "private/summary.json").read_text())["budget"] == 2


def repair_config(tmp_path, arm="C", budget=3):
    config = make_run(tmp_path, arm=arm, budget=budget, minimum=2)
    config.update(profile="repair", repair_case="tail_overrun",
                  starting_candidate=dict(threads=128, vector_width=1, rewrites=["tail_overrun"]))
    (tmp_path / "run.json").write_text(json.dumps(config))
    return config


def test_prescribed_start_is_real_charged_submission_and_durable(tmp_path):
    config = repair_config(tmp_path)
    session = open_session(tmp_path, config)
    assert session.saved == [] and session.budget()["budget_left"] == 3
    assert session.call("submit_candidate", args())["error"] == "starting_candidate_required"
    assert session.budget()["budget_left"] == 3
    initial = session.call("submit_candidate", args(rewrite="tail_overrun"))
    session = open_session(tmp_path, config)
    assert session.call("submit_candidate", args(rewrite="tail_overrun")) == initial
    assert session.budget()["budget_left"] == 2
    assert session.call("submit_candidate", args())["accepted"]
    assert [c["candidate_budget_charged"] for c in session.calls] == [False, True, False, True]


def test_no_accepted_finish_requires_exhaustion_and_survives_restart(tmp_path):
    config = repair_config(tmp_path)
    session = open_session(tmp_path, config)
    for threads in (128, 256):
        session.call("submit_candidate", args(threads, rewrite="tail_overrun"))
    assert session.call("finish", dict(candidate_id=None))["error"] == "candidate_budget_remaining"
    assert not session.selection_path.exists()
    session.call("submit_candidate", args(512, rewrite="tail_overrun"))
    done = session.call("finish", dict(candidate_id=None))
    assert done == dict(selected=None, completed=True, outcome="no_accepted_candidate")
    original = session.selection_path.read_bytes()
    session = open_session(tmp_path, config)
    assert session.call("finish", dict(candidate_id=None)) == done
    assert session.call("submit_candidate", args())["error"] == "run_completed"
    assert session.call("finish", dict(candidate_id="other"))["error"] == "run_completed"
    assert session.selection_path.read_bytes() == original
    summary = json.loads((tmp_path / "private/summary.json").read_text())
    assert summary["completed"] and summary["outcome"] == "no_accepted_candidate"
    assert summary["selected_candidate_id"] is summary["selected_candidate_correct"] is None


def test_no_selection_cannot_discard_an_accepted_candidate(tmp_path):
    config = repair_config(tmp_path, arm="A", budget=2)
    session = open_session(tmp_path, config)
    seed = session.call("submit_candidate", args(rewrite="tail_overrun"))
    session.call("submit_candidate", args(256, rewrite="tail_overrun"))
    assert session.call("finish", dict(candidate_id=None))["error"] == "select_an_accepted_candidate"
    assert session.call("finish", dict(candidate_id=seed["candidate_id"]))["completed"]
    assert session.selection["ground_truth_correct"] is False


def test_failed_seed_evaluation_cannot_be_bypassed_or_refunded(tmp_path):
    config = repair_config(tmp_path)
    def fail(arguments, iteration):
        raise RuntimeError("simulated infrastructure failure")
    session = open_session(tmp_path, config, fail)
    assert session.call("submit_candidate", args(rewrite="tail_overrun"))["error"] == "tool_error"
    session = open_session(tmp_path, config)
    assert session.call("submit_candidate", args())["error"] == "starting_candidate_required"
    assert session.call("submit_candidate", args(rewrite="tail_overrun"))["error"] == "candidate_incomplete"
    assert session.budget()["budget_left"] == 2 and not session.saved
