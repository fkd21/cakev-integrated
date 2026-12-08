"""CPU controller invariants using synthetic evaluators, never experiment results."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType("_diverse_controller_test")
package.__path__ = [str(ROOT / "cakev")]
sys.modules[package.__name__] = package
state = importlib.import_module(package.__name__ + ".diverse_state")
domain = importlib.import_module(package.__name__ + ".diverse_repair")
feedback_module = importlib.import_module(package.__name__ + ".diverse_feedback")


def write_run(path, arm="B", loop="v2", task="parity_partition"):
    path.mkdir(parents=True, exist_ok=True)
    config = dict(profile="diverse_repair", arm=arm, loop=loop, condition=arm + "_" + loop,
                  task_id=task, workload=domain.task_spec(task)["kernel"], target="sm_75",
                  candidate_budget=5, max_tool_calls=24, timeout=900, min_candidates=0,
                  starting_candidate=dict(threads=128, vector_width=1, rewrites=[],
                                          diverse_repair=domain.starting_variant(task).to_dict()))
    (path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    return config


class Evaluator:
    def __init__(self, accept_at=None, numeric_fail=False, fail_at=None, verdict="race"):
        self.accept_at, self.numeric_fail, self.fail_at, self.verdict = accept_at, numeric_fail, fail_at, verdict
        self.calls = []

    def __call__(self, arguments, iteration):
        self.calls.append(deepcopy(arguments))
        if iteration == self.fail_at:
            raise RuntimeError("synthetic evaluation error")
        node = domain.normalize(arguments["diverse_repair"])
        cid = state.node_id(node, "sm_75")
        accepted = iteration == self.accept_at
        numeric = dict(passed=not self.numeric_fail, unwritten=1 if self.numeric_fail else 0, first_bad_index=126 if self.numeric_fail else None)
        candidate = dict(kernel=domain.task_spec(node.task_id)["kernel"], schedule=dict(threads=128, vector_width=1),
                         rewrites=[], diverse_repair=node.to_dict(), parent=arguments["parent_candidate_id"], rationale=arguments["rationale"])
        verdict = "equivalent" if accepted else self.verdict
        diagnostics = [{"code": "DATA_RACE", "message": "write by t0 at pc:8 conflicts with t1 on 0x1400", "hint": "generic secret hint"}]
        verifier = None if self.numeric_fail else dict(verdict=verdict, passed=accepted, diagnostics=[] if accepted else diagnostics)
        row = dict(candidate_id=cid, candidate=candidate, iteration=iteration, accepted=accepted, numeric=numeric,
                   verifier=verifier, stage="accepted" if accepted else "numeric" if self.numeric_fail else "verifier",
                   ground_truth_correct=None, timing=None, wall_s=dict(numeric=.01), verifier_gating=True)
        feedback = {key: deepcopy(row[key]) for key in ("candidate_id", "candidate", "iteration", "accepted", "numeric", "stage")}
        feedback.update(diagnostics=[], latency_us=None, verifier=None if verifier is None else
                        dict(gate="passed" if accepted else "rejected", verdict=verdict, diagnostics=verifier["diagnostics"]))
        return row, feedback


def open_session(path, evaluator=None):
    return state.DiverseSession(path, {"task": "synthetic controller test"}, evaluator or Evaluator())


def edit(node, field):
    node = deepcopy(node)
    allowed = domain.task_spec(node["task_id"])["parameters"][field]
    node["params"][field] = next(value for value in allowed if value != node["params"][field])
    return node


def arguments(session, node=None, parent=None):
    args = dict(diverse_repair=node or deepcopy(session.config["starting_candidate"]["diverse_repair"]),
                parent_candidate_id=parent, rationale="Test one source-local edit.")
    if session.config["loop"] == "v2" and session.attempts:
        source = next(row for row in session.saved if row["candidate_id"] == parent)
        ids = {session.state["current_observation_id"], source["feedback"]["observation"]["observation_id"]}
        args["review"] = dict(state_revision=session.state["revision"], decision="backtrack", reason="Check observed evidence before selecting.",
            acknowledged=[dict(observation_id=oid, observed_status=session._observation(oid)["status"]) for oid in sorted(ids)])
    return args


def submit(session, node=None, parent=None, **extra):
    return session.call("submit_candidate", arguments(session, node, parent) | extra)


def queued(node, parent, evidence):
    return dict(parent_candidate_id=parent, diverse_repair=node, hypothesis="A possible local repair, not an observation.", evidence_refs=[evidence])


@pytest.mark.parametrize("arm,loop", [(arm, loop) for arm in "BC" for loop in ("simple", "v2")])
def test_seed_is_always_evaluated_even_with_bounds_faults_and_state_only_v2(tmp_path, arm, loop):
    write_run(tmp_path, arm, loop, task="paired_ownership")
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    result = submit(session)
    assert len(evaluator.calls) == len(session.saved) == len(session.attempts) == 1
    assert result["precheck"]["candidate_status"] == "unsafe"
    assert result["precheck"]["seed_bypass"] and not result["precheck"]["blocked"]
    assert result["prechecks"] == result["full_evaluations"] == result["candidate_attempts"] == 1
    assert result["budget_left"] == 4
    assert ("state_delta" in result) == (loop == "v2")
    if arm == "B":
        assert result["verifier"] == {"gate": "rejected"}
        assert "DATA_RACE" not in json.dumps(result) and "0x1400" not in json.dumps(result)
    else:
        mapping = result["verifier"]["diagnostics"][0]["source_mapping"]
        assert mapping["mapping_level"] in ("conservative", "unmapped")
        assert "generic secret hint" not in json.dumps(result)


@pytest.mark.parametrize("arm", ["B", "C"])
def test_loop_factor_preserves_common_public_feedback_and_numeric_failure_has_no_diagnostic_hint(tmp_path, arm):
    feedbacks = []
    for loop in ("simple", "v2"):
        path = tmp_path / loop
        write_run(path, arm, loop)
        session = open_session(path, Evaluator(numeric_fail=True))
        submit(session)
        feedbacks.append(session.attempts[0]["feedback"])
    assert feedbacks[0] == feedbacks[1]
    assert feedbacks[0]["verifier"] is None
    assert feedbacks[0]["observation"]["status"] == "numeric_failure"
    assert "source_mapping" not in json.dumps(feedbacks)


def test_selected_new_bounds_regression_is_charged_blocked_and_never_a_parent(tmp_path, monkeypatch):
    write_run(tmp_path)
    session = open_session(tmp_path)
    screens = []
    actual = state.bounds_screen
    monkeypatch.setattr(state, "bounds_screen", lambda node: (screens.append(node.to_dict()), actual(node))[1])
    seed = submit(session)
    node = edit(seed["candidate"]["diverse_repair"], "odd_mod")
    blocked = submit(session, node, seed["candidate_id"])
    assert blocked["observation"]["status"] == "bounds_blocked"
    assert blocked["precheck"]["blocked"] and blocked["numeric"] is blocked["verifier"] is None
    assert blocked["candidate"]["rationale"] == "Test one source-local edit."
    assert len(session.attempts) == len(screens) == 2 and len(session.saved) == 1
    assert not session.calls[-1]["full_evaluation_charged"]
    args = dict(diverse_repair=edit(node, "guard"), parent_candidate_id=blocked["candidate_id"], rationale="Try invalid parent")
    assert session.call("submit_candidate", args)["error"] == "fully_evaluated_adjacent_parent_required"
    assert len(screens) == 2


def test_blocked_node_revisit_via_other_parent_uses_original_result_without_rescreen(tmp_path, monkeypatch):
    write_run(tmp_path)
    session = open_session(tmp_path)
    screens = []
    actual = state.bounds_screen
    monkeypatch.setattr(state, "bounds_screen", lambda node: (screens.append(node.name), actual(node))[1])
    seed = submit(session)
    initial = seed["candidate"]["diverse_repair"]
    blocked_node = edit(initial, "odd_mod")
    blocked = submit(session, blocked_node, seed["candidate_id"])
    p1 = submit(session, edit(initial, "odd_residue"), seed["candidate_id"])
    p2 = submit(session, edit(p1["candidate"]["diverse_repair"], "odd_mod"), p1["candidate_id"])
    assert len(session.saved) == 3
    result = submit(session, blocked_node, p2["candidate_id"])
    assert result["observation"] == blocked["observation"]
    assert result["candidate"]["parent"] == seed["candidate_id"]
    assert session.calls[-1]["arguments"]["parent_candidate_id"] == p2["candidate_id"]
    assert session.calls[-1]["cache_hit"] and not session.calls[-1]["candidate_budget_charged"]
    assert len(session.attempts) == len(screens) == 4
    restarted = open_session(tmp_path)
    assert restarted.state == session.state
    assert restarted.budget()["candidate_attempts"] == 4
    assert restarted._observation(restarted.state["current_observation_id"]) == blocked["observation"]


def test_existing_bounds_faults_are_permitted_and_thread_is_not_violation_identity(tmp_path):
    write_run(tmp_path, task="paired_ownership")
    session = open_session(tmp_path)
    seed = submit(session)
    child = submit(session, edit(seed["candidate"]["diverse_repair"], "owners"), seed["candidate_id"])
    assert child["precheck"]["candidate_status"] == "unsafe"
    assert not child["precheck"]["blocked"] and not child["precheck"]["new_unsafe_accesses"]
    assert len(session.saved) == 2
    event = seed["precheck"]["unsafe_accesses"][0]
    assert state.unsafe_key(event) == state.unsafe_key(event | {"thread_id": 999})


def test_queue_persists_unselected_hypothesis_without_screen_and_can_backtrack_select(tmp_path, monkeypatch):
    write_run(tmp_path)
    session = open_session(tmp_path)
    screens = []
    actual = state.bounds_screen
    monkeypatch.setattr(state, "bounds_screen", lambda node: (screens.append(node.name), actual(node))[1])
    seed = submit(session)
    initial = seed["candidate"]["diverse_repair"]
    alternative = edit(initial, "odd_mod")
    first = submit(session, edit(initial, "guard"), seed["candidate_id"], queue_updates={
        "add": [queued(alternative, seed["candidate_id"], seed["observation"]["observation_id"])], "discard": []})
    assert len(screens) == 2 and len(session.saved) == 2
    plan = session.state["plans"][0]
    assert plan["status"] == "pending" and plan["diverse_repair"] == alternative
    assert first["state_delta"]["queue_changes"]["added"] == [plan]
    restarted = open_session(tmp_path)
    assert restarted.state["plans"] == [plan]
    result = submit(restarted, alternative, seed["candidate_id"], plan_id=plan["id"])
    assert result["precheck"]["blocked"]
    assert restarted.state["plans"][0]["status"] == "attempted"
    assert len(screens) == 3 and len(restarted.saved) == 2
    assert restarted.state["plans"][0]["hypothesis"].endswith("not an observation.")


@pytest.mark.parametrize("mutation,error", [
    ("missing", "evidence_review_required"), ("stale", "stale_or_invalid_review"),
    ("wrong_status", "review_must_match_latest_and_parent_observations"),
    ("list_id", "review_must_match_latest_and_parent_observations"),
    ("extra_id", "review_must_match_latest_and_parent_observations"),
    ("long_reason", "stale_or_invalid_review"), ("long_rationale", "rationale_must_be_nonempty_at_most_240_chars"),
    ("hidden_evidence", "queued_plan_requires_evaluated_parent_and_public_evidence"),
    ("long_hypothesis", "invalid_queued_hypothesis"), ("unknown_plan", "selected_plan_must_match_candidate_and_parent")])
def test_invalid_reviews_and_queue_do_not_charge_attempt_or_mutate_state(tmp_path, mutation, error):
    write_run(tmp_path)
    session = open_session(tmp_path)
    seed = submit(session)
    args = arguments(session, edit(seed["candidate"]["diverse_repair"], "guard"), seed["candidate_id"])
    if mutation == "missing": args.pop("review")
    elif mutation == "stale": args["review"]["state_revision"] = 0
    elif mutation == "wrong_status": args["review"]["acknowledged"][0]["observed_status"] = "verified"
    elif mutation == "list_id": args["review"]["acknowledged"][0]["observation_id"] = []
    elif mutation == "extra_id": args["review"]["acknowledged"].append(dict(observation_id="obs-secret", observed_status="verified"))
    elif mutation == "long_reason": args["review"]["reason"] = "x" * 241
    elif mutation == "long_rationale": args["rationale"] = "x" * 241
    elif mutation == "unknown_plan": args["plan_id"] = "plan-unknown"
    else:
        plan = queued(edit(seed["candidate"]["diverse_repair"], "even_cut"), seed["candidate_id"], "obs-secret")
        if mutation == "long_hypothesis": plan["hypothesis"] = "x" * 241
        args["queue_updates"] = dict(add=[plan], discard=[])
    before = deepcopy(session.state)
    result = session.call("submit_candidate", args)
    assert result["error"] == error
    assert session.calls[-1]["status"] == "completed"
    assert session.calls[-1]["budget_charged"] and not session.calls[-1]["candidate_budget_charged"]
    assert len(session.attempts) == 1 and session.state == before


@pytest.mark.parametrize("loop", ["simple", "v2"])
def test_first_numeric_equivalent_auto_finishes_and_survives_restart(tmp_path, loop):
    write_run(tmp_path, loop=loop)
    evaluator = Evaluator(accept_at=1)
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    result = submit(session, edit(seed["candidate"]["diverse_repair"], "guard"), seed["candidate_id"])
    assert result["accepted"] and result["completed"] and result["budget_left"] == 3
    selected = json.loads(session.selection_path.read_text(encoding="utf-8"))
    assert selected["stop_reason"] == "first_verified_repair" and selected["selected_attempt_index"] == 1
    assert session.call("submit_candidate", {})["error"] == "run_completed"
    assert len(evaluator.calls) == 2
    restarted = open_session(tmp_path)
    before = restarted.selection_path.read_bytes()
    assert restarted.call("finish", {"candidate_id": result["candidate_id"]})["completed"]
    assert restarted.call("finish", {"candidate_id": None})["error"] == "run_completed"
    assert restarted.selection_path.read_bytes() == before


def test_null_finish_requires_actual_cap_and_keeps_blocked_cost(tmp_path):
    write_run(tmp_path, task="read_index")
    session = open_session(tmp_path)
    assert session.call("finish", {"candidate_id": None})["error"] == "budget_remaining_run_incomplete"
    parent = submit(session)
    for field in ("x_shift", "y_shift", "guard", "output_xor"):
        parent = submit(session, edit(parent["candidate"]["diverse_repair"], field), parent["candidate_id"])
    assert len(session.attempts) == 5 and len(session.saved) == 4
    result = session.call("finish", {"candidate_id": None})
    assert result["completed"] and result["stop_reason"] == "attempt_budget_exhausted"
    assert open_session(tmp_path).selection["candidate_id"] is None


@pytest.mark.parametrize("cap", ["tool", "time"])
def test_finish_remains_available_after_tool_or_time_cap(tmp_path, cap):
    write_run(tmp_path)
    session = open_session(tmp_path)
    submit(session)
    if cap == "tool":
        for _ in range(23): session.call("describe_task", {})
        assert session.call("describe_task", {})["error"] == "tool_budget_exhausted"
    else:
        session.state["started_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=901)).isoformat()
        assert session.call("describe_task", {})["error"] == "time_budget_exhausted"
    result = session.call("finish", {"candidate_id": None})
    assert result["completed"] and result["stop_reason"] == cap + "_budget_exhausted"
    if cap == "tool": assert not session.calls[-1]["budget_charged"]


def test_launched_error_remains_charged_and_cannot_be_parent_after_restart(tmp_path):
    write_run(tmp_path)
    session = open_session(tmp_path, Evaluator(fail_at=0))
    result = submit(session)
    assert result["error"] == "tool_error"
    assert session.attempts[0]["status"] == "error" and len(session.saved) == 0
    assert result["prechecks"] == result["full_evaluations"] == result["candidate_attempts"] == 1
    restarted = open_session(tmp_path)
    assert restarted.budget()["budget_left"] == 4 and restarted.state["revision"] == 1
    args = dict(diverse_repair=edit(restarted.attempts[0]["diverse_repair"], "guard"),
                parent_candidate_id=restarted.attempts[0]["candidate_id"], rationale="Try failed parent")
    assert restarted.call("submit_candidate", args)["error"] == "fully_evaluated_adjacent_parent_required"


def test_running_attempt_recovers_as_interrupted_without_free_retry(tmp_path):
    write_run(tmp_path)
    session = open_session(tmp_path, Evaluator(fail_at=0))
    submit(session)
    session.attempts[0].update(status="running", feedback=None, finished_utc=None)
    session.calls[0].update(status="running", response=None, finished_utc=None)
    session.state.update(revision=0, current_observation_id=None)
    session.persist()
    evaluator = Evaluator()
    restarted = open_session(tmp_path, evaluator)
    assert restarted.attempts[0]["status"] == "interrupted"
    assert restarted.calls[0]["status"] == "interrupted"
    assert restarted.budget()["candidate_attempts"] == 1 and not evaluator.calls
    assert restarted._observation(restarted.state["current_observation_id"])["status"] == "interrupted"


def test_simple_loop_rejects_queue_and_review(tmp_path):
    write_run(tmp_path, loop="simple")
    session = open_session(tmp_path)
    seed = submit(session)
    result = submit(session, edit(seed["candidate"]["diverse_repair"], "guard"), seed["candidate_id"], review={})
    assert result["error"] == "planning_fields_must_be_null"
    history = session.call("list_candidates", {})
    assert "plans" not in history and "state_delta" not in history


def test_atomic_checkpoint_repairs_stale_state_projection_and_preserves_queue(tmp_path):
    write_run(tmp_path)
    session = open_session(tmp_path)
    stale_state = session.state_path.read_bytes()
    seed = submit(session)
    initial = seed["candidate"]["diverse_repair"]
    child = submit(session, edit(initial, "guard"), seed["candidate_id"], queue_updates=dict(
        add=[queued(edit(initial, "odd_mod"), seed["candidate_id"], seed["observation"]["observation_id"])], discard=[]))
    # A crash can occur after the transaction/ledgers are committed but before
    # the state projection is replaced. It must not lose revision or alternatives.
    session.state_path.write_bytes(stale_state)
    restarted = open_session(tmp_path)
    assert restarted.state["revision"] == 2
    assert restarted.state["current_observation_id"] == child["observation"]["observation_id"]
    assert restarted.state["plans"] == session.state["plans"]
    result = submit(restarted, edit(child["candidate"]["diverse_repair"], "even_cut"), child["candidate_id"])
    assert "error" not in result and result["candidate_attempts"] == 3


def test_atomic_checkpoint_recovers_partial_projection_write_on_success(tmp_path, monkeypatch):
    write_run(tmp_path)
    session = open_session(tmp_path, Evaluator(accept_at=0))
    actual = state.atomic
    triggered = []

    def crash_on_state(path, value, lines=False):
        if path == session.state_path and session.selection is not None:
            triggered.append(True)
            raise OSError("synthetic projection-write crash after atomic commit")
        return actual(path, value, lines)

    monkeypatch.setattr(state, "atomic", crash_on_state)
    with pytest.raises(OSError):
        submit(session)
    assert triggered
    monkeypatch.setattr(state, "atomic", actual)
    restarted = open_session(tmp_path)
    assert restarted.selection["stop_reason"] == "first_verified_repair"
    assert restarted.state["revision"] == 1
    assert len(restarted.saved) == 1 and len(restarted.attempts) == 1
    assert restarted.call("submit_candidate", {})["error"] == "run_completed"


def test_pending_queue_cap_is_checked_without_any_additional_screen(tmp_path, monkeypatch):
    write_run(tmp_path)
    session = open_session(tmp_path)
    seed = submit(session)
    initial = seed["candidate"]["diverse_repair"]
    parents = [seed]
    for field in ("guard", "odd_residue"):
        parent = parents[-1]
        parents.append(submit(session, edit(parent["candidate"]["diverse_repair"], field), parent["candidate_id"]))
    selected = edit(parents[-1]["candidate"]["diverse_repair"], "even_cut")
    plans = [queued(node.to_dict(), parent["candidate_id"], parent["observation"]["observation_id"])
             for parent in parents for node in domain.neighbors(parent["candidate"]["diverse_repair"])
             if node.to_dict() != selected][:9]
    assert len(plans) == 9
    monkeypatch.setattr(state, "bounds_screen", lambda node: pytest.fail("invalid queue must not screen any candidate"))
    result = submit(session, selected, parents[-1]["candidate_id"], queue_updates=dict(add=plans, discard=[]))
    assert result["error"] == "pending_queue_limit_8"
    assert len(session.attempts) == 3 and session.state["plans"] == []


def test_public_B_projection_is_invariant_to_private_verdict_witness_and_maps_C_only():
    node = domain.starting_variant("paired_ownership").to_dict()
    args = dict(diverse_repair=node, parent_candidate_id=None, rationale="Synthetic seed")
    _, first = Evaluator()(args, 0)
    other = deepcopy(first)
    other["verifier"].update(verdict="out_of_bounds", diagnostics=[{"code": "OUT_OF_BOUNDS", "message": "t127 at pc:99 on 0xFFFF", "hint": "hidden"}])
    assert feedback_module.public_feedback(first, "B") == feedback_module.public_feedback(other, "B")
    mapped = feedback_module.public_feedback(first, "C")
    assert mapped["verifier"]["diagnostics"][0]["source_mapping"]["mapping_level"] == "conservative"
    assert feedback_module.public_feedback(mapped, "C") == mapped
