"""Synthetic controller-to-independent-auditor checks; no GPU evidence is claimed."""
from copy import deepcopy
import json

import pytest

from test_diverse_state import write_run, open_session, Evaluator, submit, edit, queued, arguments
from tools.diverse_evidence import all_nodes, node_key
from tools.diverse_feedback_audit import audit_feedback_and_state
from tools import audit_diverse_runs


class EvidenceEvaluator(Evaluator):
    """Supply structural evidence fields needed by the independent outcome parser."""
    def __call__(self, args, iteration):
        row, feedback = super().__call__(args, iteration)
        row["export"] = dict(ok=True, diagnostics=[])
        if row["verifier"]:
            row["verifier"].update(verifier="volta", log_dir="synthetic-only-not-real-evidence")
        return row, feedback


def build_session(tmp_path, arm="B", loop="v2", complex_path=False):
    write_run(tmp_path, arm, loop, task="tile_loop")
    evaluator = EvidenceEvaluator(accept_at=3 if complex_path else 1)
    session = open_session(tmp_path, evaluator)
    session.call("describe_task", {})
    seed = submit(session)
    initial, cid = seed["candidate"]["diverse_repair"], seed["candidate_id"]
    if complex_path:
        blocked_node = edit(initial, "stride")
        assert submit(session, blocked_node, cid)["precheck"]["blocked"]
        assert submit(session, blocked_node, cid)["precheck"]["blocked"]  # duplicate remains blocked, free candidate
    safe = edit(initial, "guard")
    extra = {}
    if complex_path:
        backup = edit(initial, "rounds")
        extra["queue_updates"] = dict(add=[queued(backup, cid, "obs-000")], discard=[])
    result = submit(session, safe, cid, **extra)
    if complex_path:
        session.call("list_candidates", {})
        submit(session, backup, cid, plan_id="plan-000")
        result = submit(session, edit(safe, "stride"), result["candidate_id"])
    assert result["completed"]
    # Success is complete without a final finish acknowledgment.
    return session


def check(session):
    errors = []
    result = audit_feedback_and_state(session.config, session.saved, session.attempts,
        session.calls, session.selection, errors, session.state)
    return result, errors


@pytest.mark.parametrize("arm,loop", [(arm, loop) for arm in "BC" for loop in ("simple", "v2")])
def test_actual_controller_ledgers_pass_independent_feedback_audit(tmp_path, arm, loop):
    session = build_session(tmp_path, arm, loop)
    result, errors = check(session)
    assert errors == []
    assert len(result["trajectory"]) == 2
    assert result["trajectory"][-1]["outcome"] == "correct"


def test_queue_cache_blocking_and_early_stop_replay(tmp_path):
    session = build_session(tmp_path, complex_path=True)
    result, errors = check(session)
    assert errors == []
    assert result["prechecks"] == 5
    assert result["blocked_attempts"] == result["cache_hits"] == 1
    assert result["behavior"]["plans_added"] == result["behavior"]["plans_attempted"] == 1
    assert len(session.saved) == 4


def test_idempotent_finish_acknowledges_automatic_success(tmp_path):
    session = build_session(tmp_path)
    session.call("finish", {"candidate_id": session.selection["candidate_id"]})
    _, errors = check(session)
    assert errors == []


def test_tool_exhaustion_null_finish_and_invalid_review_are_auditable(tmp_path):
    write_run(tmp_path, "B", "v2", task="tile_loop")
    session = open_session(tmp_path, EvidenceEvaluator())
    seed = submit(session)
    bad = arguments(session, edit(seed["candidate"]["diverse_repair"], "guard"), seed["candidate_id"])
    bad["review"]["state_revision"] = 999
    assert session.call("submit_candidate", bad)["error"] == "stale_or_invalid_review"
    while len(session.calls) < 24:
        session.call("list_candidates", {})
    result = session.call("finish", {"candidate_id": None})
    assert result["completed"]
    assert result["stop_reason"] == "tool_budget_exhausted"
    audited, errors = check(session)
    assert errors == []
    assert audited["exhaustion_valid"]
    assert len(session.attempts) == 1 and len(session.calls) == 25


@pytest.mark.parametrize("attack", ["screen", "hidden_diagnosis", "queue", "charge", "review", "selection", "current"])
def test_independent_audit_rejects_tampered_evidence(tmp_path, attack):
    session = build_session(tmp_path, complex_path=True)
    if attack == "screen":
        session.attempts[1]["precheck"]["new_unsafe_accesses"] = []
    elif attack == "hidden_diagnosis":
        session.calls[1]["response"]["verifier"]["verdict"] = "race"
    elif attack == "queue":
        session.state["plans"][0]["status"] = "pending"
    elif attack == "charge":
        session.calls[2]["full_evaluation_charged"] = True
    elif attack == "review":
        session.calls[2]["arguments"]["review"]["state_revision"] = 999
    elif attack == "selection":
        session.selection["candidate_id"] = session.saved[0]["candidate_id"]
    elif attack == "current":
        session.calls[-1]["response"]["state_delta"]["current_observation"]["status"] = "numeric_failure"
    _, errors = check(session)
    assert errors


def test_full_run_audit_consumes_controller_ledgers_and_transcript(tmp_path, monkeypatch):
    session = build_session(tmp_path, arm="C", loop="v2", complex_path=True)
    config = dict(session.config, agent="codex", model="gpt-6-luna", repeat=0,
                  preflight_sha256="a" * 64, protocol_sha256="b" * 64)
    (tmp_path / "run.json").write_text(json.dumps(config))
    (tmp_path / "execution.json").write_text(json.dumps(dict(state="finished", exit_code=0, timeout=False, error=None, wall_s=1)))
    transcript = tmp_path / "transcript"
    transcript.mkdir()
    (transcript / "command.json").write_text(json.dumps(["synthetic-test-only"]))
    (transcript / "stderr.txt").write_text("")
    events = [dict(type="item.completed", item=dict(type="mcp_tool_call", server="cakev", tool=call["name"],
              arguments=call["arguments"], result=dict(structuredContent=call["response"]))) for call in session.calls]
    events.append(dict(type="turn.completed", usage=dict(input_tokens=100, cached_input_tokens=20, output_tokens=10)))
    (transcript / "agent.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    # This unit test checks integration of accounting, transcript and selection.
    # Real artifact verification remains mandatory outside this synthetic fixture.
    verified_ids = []
    monkeypatch.setattr(audit_diverse_runs, "audit_artifacts", lambda row, *args: verified_ids.append(row["candidate_id"]))
    table = dict(valid=True, sha256="a" * 64, data=dict(protocol_sha256="b" * 64),
                 nodes={node_key(node): {} for node in all_nodes("tile_loop")})
    result = audit_diverse_runs.audit_run(tmp_path, table=table)
    assert result["passed"], result["errors"]
    assert len(verified_ids) == result["full_evaluations"] == 4
    assert result["candidate_attempts"] == result["prechecks"] == 5
    assert result["selected_correct"]
