"""Four-condition loop invariants with synthetic evaluators; no GPU/model calls."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType("_loop_state_test")
package.__path__ = [str(ROOT / "cakev")]
sys.modules[package.__name__] = package
state = importlib.import_module(package.__name__ + ".loop_state")
domain = importlib.import_module(package.__name__ + ".hard_repair")


def write_run(path, arm="C", loop="new", case="case_1"):
    path.mkdir(parents=True, exist_ok=True)
    config = dict(profile="loop_repair", arm=arm, loop=loop, workload="f32_add", target="sm_75",
                  repair_case=case, candidate_budget=5, min_candidates=5, max_tool_calls=24,
                  starting_candidate=dict(threads=128, vector_width=1, rewrites=[],
                                          hard_repair=domain.starting_variant(case).to_dict()))
    (path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    return config


class Evaluator:
    def __init__(self, accepted=None, fail_at=None):
        self.accepted = accepted or {}
        self.fail_at = fail_at
        self.calls = []

    def __call__(self, arguments, iteration):
        self.calls.append(deepcopy(arguments))
        if iteration == self.fail_at:
            raise RuntimeError("synthetic launched evaluation failure")
        node = domain.HardRepairParams.from_dict(arguments["hard_repair"])
        cid = node.name
        accepted = iteration in self.accepted
        latency = self.accepted.get(iteration)
        verdict = "equivalent" if accepted else "out_of_bounds" if iteration == 0 else "race"
        candidate = dict(kernel="f32_add", schedule=dict(threads=128, vector_width=1), rewrites=[],
                         hard_repair=node.to_dict(), parent=arguments["parent_candidate_id"],
                         rationale=arguments["rationale"])
        verifier = dict(verifier="unit-test-only", verdict=verdict, passed=accepted,
                        diagnostics=[] if accepted else [{"code": "OUT_OF_BOUNDS" if iteration == 0 else "DATA_RACE",
                                                         "message": "synthetic witness", "hint": "generic"}])
        row = dict(iteration=iteration, candidate=candidate, candidate_id=cid, ground_truth_correct=None,
                   accepted=accepted, stage="accepted" if accepted else "verifier", verifier=verifier,
                   verifier_gating=True, numeric=dict(passed=True, unwritten=0),
                   timing=dict(median_us=latency) if accepted else None, wall_s=dict(verifier=0.01))
        feedback = {key: deepcopy(row[key]) for key in
                    ("iteration", "candidate", "candidate_id", "accepted", "stage", "numeric")}
        feedback.update(diagnostics=[], latency_us=latency,
                        verifier=dict(gate="passed" if accepted else "rejected", verdict=verdict,
                                      diagnostics=deepcopy(verifier["diagnostics"]), private="hidden"))
        return row, feedback


def summary(rows):
    accepted = [row for row in rows if row["accepted"]]
    best = min(accepted, key=lambda row: (row["timing"]["median_us"], row["iteration"])) if accepted else None
    return dict(selected_candidate_id=best["candidate_id"] if best else None,
                selected_candidate_correct=None)


def open_session(path, evaluator):
    return state.LoopSession(path, {"name": "synthetic hard-domain task"}, evaluator, summary)


def option(node, parent):
    return dict(parent_candidate_id=parent, hard_repair=dict(node),
                target="Check an observed uncertainty", prediction="A possible change in feedback",
                risk="An old fault may remain")


def arguments(session, node=None, parent=None, selected=0):
    node = node or session.config["starting_candidate"]["hard_repair"]
    comparison = None
    if session.config["loop"] == "new" and session.saved:
        source = next(row for row in session.saved if row["candidate_id"] == parent)
        alternate = next(candidate.to_dict() for candidate in domain.neighbors(source["candidate"]["hard_repair"])
                         if candidate.to_dict() != node)
        choices = [option(node, parent), option(alternate, parent)]
        if selected:
            choices.reverse()
        comparison = dict(alternatives=choices, selected=selected, reason="Compare the two legal hypotheses")
    return dict(threads=128, vector_width=1, rewrites=[], hard_repair=dict(node),
                parent_candidate_id=parent, rationale="Synthetic test proposal", comparison=comparison)


def submit(session, node=None, parent=None, selected=0):
    return session.call("submit_candidate", arguments(session, node, parent, selected))


def one_edit(node, field):
    node = dict(node)
    node[field] = next(value for value in domain.PARAMETERS[field] if value != node[field])
    return node


def complete_five(session):
    results = [submit(session)]
    for field in ("cut0", "cut1", "offset1", "cut2"):
        parent = results[-1]
        node = one_edit(parent["candidate"]["hard_repair"], field)
        results.append(submit(session, node, parent["candidate_id"]))
    return results


@pytest.mark.parametrize("arm,loop", [(arm, loop) for arm in "BC" for loop in ("old", "new")])
def test_four_conditions_share_seed_charge_and_gate_but_only_new_has_state(tmp_path, arm, loop):
    write_run(tmp_path, arm, loop)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    assert session.call("finish", {"candidate_id": None})["error"] == "minimum_candidates_not_met"
    seed = submit(session)
    assert len(evaluator.calls) == len(session.saved) == 1
    assert session.budget()["budget_left"] == 4
    assert ("evidence_state" in seed) == (loop == "new")
    if arm == "B":
        assert seed["verifier"] == {"gate": "rejected"}
        assert "out_of_bounds" not in json.dumps(seed)
    else:
        assert seed["verifier"]["hint_policy"] == "three_store_v1"
    assert evaluator.calls[0]["comparison"] is None


def test_exactly_selected_alternative_executes_and_unselected_is_not_a_parent(tmp_path):
    write_run(tmp_path)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    chosen = one_edit(seed["candidate"]["hard_repair"], "offset1")
    args = arguments(session, chosen, seed["candidate_id"], selected=1)
    unselected = args["comparison"]["alternatives"][0]["hard_repair"]
    result = session.call("submit_candidate", args)
    assert result["candidate"]["hard_repair"] == chosen
    assert [call["hard_repair"] for call in evaluator.calls] == [seed["candidate"]["hard_repair"], chosen]
    assert session.budget()["budget_left"] == 3
    assert all(row["candidate"]["hard_repair"] != unselected for row in session.saved)
    bad = deepcopy(args)
    bad["parent_candidate_id"] = domain.HardRepairParams.from_dict(unselected).name
    assert session.call("submit_candidate", bad)["error"] == "unknown_parent_candidate"
    assert len(evaluator.calls) == 2 and not session.calls[-1]["candidate_budget_charged"]


@pytest.mark.parametrize("arm", ["B", "C"])
def test_loop_factor_does_not_change_common_feedback_or_hint_content(tmp_path, arm):
    responses = []
    for loop in ("old", "new"):
        path = tmp_path / loop
        write_run(path, arm, loop)
        response = submit(open_session(path, Evaluator()))
        response.pop("evidence_state", None)
        responses.append(response)
    assert responses[0] == responses[1]


@pytest.mark.parametrize("mutation,error", [
    ("missing", "two_alternative_comparison_required"),
    ("third", "invalid_comparison"),
    ("boolean_index", "invalid_comparison"),
    ("same_node", "alternatives_must_be_different_nodes"),
    ("bad_unselected_parent", "alternative_requires_evaluated_adjacent_parent"),
    ("two_field_unselected", "alternative_requires_evaluated_adjacent_parent"),
    ("blank_risk", "invalid_alternative"),
    ("oversize_reason", "invalid_comparison"),
    ("wrong_selected", "submission_must_match_selected_alternative"),
])
def test_invalid_comparison_is_rejected_before_evaluation_or_candidate_charge(tmp_path, mutation, error):
    write_run(tmp_path)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    chosen = one_edit(seed["candidate"]["hard_repair"], "cut0")
    args = arguments(session, chosen, seed["candidate_id"])
    comparison = args["comparison"]
    if mutation == "missing":
        args["comparison"] = None
    elif mutation == "third":
        comparison["alternatives"].append(deepcopy(comparison["alternatives"][0]))
    elif mutation == "boolean_index":
        comparison["selected"] = True
    elif mutation == "same_node":
        comparison["alternatives"][1] = deepcopy(comparison["alternatives"][0])
    elif mutation == "bad_unselected_parent":
        comparison["alternatives"][1]["parent_candidate_id"] = "never-evaluated"
    elif mutation == "two_field_unselected":
        comparison["alternatives"][1]["hard_repair"] = one_edit(chosen, "cut1")
    elif mutation == "blank_risk":
        comparison["alternatives"][1]["risk"] = " "
    elif mutation == "oversize_reason":
        comparison["reason"] = "x" * 1001
    else:
        comparison["selected"] = 1
    result = session.call("submit_candidate", args)
    assert result["error"] == error
    assert len(evaluator.calls) == 1 and session.budget()["budget_left"] == 4
    assert session.calls[-1]["budget_charged"] and not session.calls[-1]["candidate_budget_charged"]
    assert session.current_candidate_id == seed["candidate_id"]


def test_duplicate_reuses_one_result_preserves_provenance_and_current_after_restart(tmp_path):
    write_run(tmp_path)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    child = submit(session, one_edit(seed["candidate"]["hard_repair"], "cut0"), seed["candidate_id"])
    ledger = session.ledger.read_bytes()
    repeated = submit(session, seed["candidate"]["hard_repair"], child["candidate_id"])
    assert repeated["candidate"]["parent"] is None
    assert repeated["evidence_state"]["current_candidate_id"] == seed["candidate_id"]
    assert session.ledger.read_bytes() == ledger and len(evaluator.calls) == 2
    assert session.budget()["budget_left"] == 3 and not session.calls[-1]["candidate_budget_charged"]
    restored = open_session(tmp_path, evaluator)
    listing = restored.call("list_candidates", {})
    assert listing["evidence_state"] == repeated["evidence_state"]
    assert [entry["applicability_to_current"] for entry in listing["evidence_state"]["entries"]] == [
        "observed_on_current", "not_rechecked"]


def test_old_loop_cannot_receive_structured_comparison_and_has_same_legal_duplicate(tmp_path):
    write_run(tmp_path, loop="old")
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    child_node = one_edit(seed["candidate"]["hard_repair"], "cut0")
    args = arguments(session, child_node, seed["candidate_id"])
    args["comparison"] = {"alternatives": []}
    assert session.call("submit_candidate", args)["error"] == "comparison_must_be_null"
    child = submit(session, child_node, seed["candidate_id"])
    repeated = submit(session, seed["candidate"]["hard_repair"], child["candidate_id"])
    assert repeated == seed and len(evaluator.calls) == 2
    assert session.budget()["budget_left"] == 3


def test_launched_failure_keeps_charge_across_restart_and_is_not_reexecuted(tmp_path):
    write_run(tmp_path)
    evaluator = Evaluator(fail_at=1)
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    node = one_edit(seed["candidate"]["hard_repair"], "cut0")
    args = arguments(session, node, seed["candidate_id"])
    assert session.call("submit_candidate", args)["error"] == "tool_error"
    assert session.budget()["budget_left"] == 3 and len(session.saved) == 1
    restored = open_session(tmp_path, evaluator)
    assert restored.call("submit_candidate", args)["error"] == "candidate_incomplete"
    assert len(evaluator.calls) == 2 and restored.budget()["budget_left"] == 3
    assert restored.current_candidate_id == seed["candidate_id"]


def test_pending_launched_call_is_retained_as_interrupted_after_restart(tmp_path):
    write_run(tmp_path)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    seed = submit(session)
    args = arguments(session, one_edit(seed["candidate"]["hard_repair"], "cut0"), seed["candidate_id"])
    # Model a process loss after durable launch charge and before a response.
    pending = dict(sequence=len(session.calls), name="submit_candidate", arguments=args,
                   response=None, status="running", budget_charged=True,
                   candidate_budget_charged=True)
    with session.calls_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(pending) + "\n")
    restored = open_session(tmp_path, evaluator)
    assert restored.calls[-1]["status"] == "interrupted"
    assert restored.budget()["budget_left"] == 3
    assert restored.call("submit_candidate", args)["error"] == "candidate_incomplete"
    assert len(evaluator.calls) == 1 and restored.current_candidate_id == seed["candidate_id"]


def test_finish_uses_full_budget_latency_tie_order_and_stays_immutable(tmp_path):
    write_run(tmp_path, arm="B")
    evaluator = Evaluator(accepted={3: 7.0, 4: 7.0})
    session = open_session(tmp_path, evaluator)
    results = complete_five(session)
    assert session.call("finish", {"candidate_id": results[4]["candidate_id"]})["error"] == "select_fastest_accepted_candidate"
    assert session.call("finish", {"candidate_id": None})["error"] == "select_an_accepted_candidate"
    outcome = session.call("finish", {"candidate_id": results[3]["candidate_id"]})
    assert outcome["completed"] is True and outcome["selected"] == results[3]["candidate_id"]
    snapshot = session.selection_path.read_bytes()
    restored = open_session(tmp_path, evaluator)
    assert restored.call("finish", {"candidate_id": results[3]["candidate_id"]}) == outcome
    assert restored.call("finish", {"candidate_id": results[4]["candidate_id"]})["error"] == "run_completed"
    assert submit(restored, one_edit(results[-1]["candidate"]["hard_repair"], "guard"), results[-1]["candidate_id"])["error"] == "run_completed"
    assert restored.selection_path.read_bytes() == snapshot
    assert all("verdict" not in json.dumps(call["response"]) for call in restored.calls)


def test_null_finish_survives_tool_exhaustion_and_restart(tmp_path):
    write_run(tmp_path)
    evaluator = Evaluator()
    session = open_session(tmp_path, evaluator)
    complete_five(session)
    while session.budget()["tool_calls_left"]:
        session.call("list_candidates", {})
    assert session.call("list_candidates", {})["error"] == "tool_budget_exhausted"
    outcome = session.call("finish", {"candidate_id": None})
    assert outcome == dict(selected=None, completed=True, outcome="no_accepted_candidate")
    assert not session.calls[-1]["budget_charged"]
    restored = open_session(tmp_path, evaluator)
    assert restored.call("finish", {"candidate_id": None}) == outcome
    assert restored.budget()["budget_left"] == 0 and len(evaluator.calls) == 5
