"""Local synthetic controller tests; these are not GPU experiment outcomes."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import types

import pytest


PACKAGE = "_exec_state_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).parents[1] / "cakev")]
sys.modules[PACKAGE] = package
state = importlib.import_module(PACKAGE + ".exec_state")
domain = importlib.import_module(PACKAGE + ".exec_repair")
planner = importlib.import_module(PACKAGE + ".repair_planner")


def write_run(path, condition="B", task="halo_handoff", target="sm_75"):
    path.mkdir(parents=True, exist_ok=True)
    config = dict(profile="exec_repair", condition=condition, arm="B" if condition == "B" else "C",
                  task_id=task, workload=domain.task_spec(task)["kernel"], target=target,
                  candidate_budget=5, max_tool_calls=24, max_source_inspections=64,
                  max_witness_replays=128, timeout=900,
                  starting_candidate=domain.starting_variant(task).to_dict())
    (path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def diagnostic(pc=1):
    return dict(code="DATA_RACE", message=f"data race on Global[0x990000]: write by t0 at pc:{pc} conflicts with write by t1 at pc:2",
                hint="PRIVATE_LEGACY_HINT", hint_source="PRIVATE_HINT_SOURCE", source_mapping={"private": True})


class Evaluator:
    def __init__(self, accept_at=None, fail_at=None, numeric_fail=False, mutate=None, target="sm_75"):
        self.calls = []
        self.accept_at, self.fail_at, self.numeric_fail, self.mutate = accept_at, fail_at, numeric_fail, mutate
        self.target = target

    def __call__(self, arguments, iteration):
        self.calls.append(deepcopy(arguments))
        if iteration == self.fail_at:
            raise RuntimeError("synthetic evaluation failure")
        node = domain.normalize(arguments["exec_repair"])
        accepted = iteration == self.accept_at
        candidate = dict(kernel=domain.task_spec(node.task_id)["kernel"], schedule=dict(threads=128, vector_width=1),
                         rewrites=[], exec_repair=node.to_dict(), parent=arguments["parent_candidate_id"],
                         rationale=arguments["rationale"])
        numeric = dict(passed=not self.numeric_fail, checked=127, unwritten=1 if self.numeric_fail else 0)
        verifier = None if self.numeric_fail else dict(verdict="equivalent" if accepted else "race", passed=accepted,
            diagnostics=[] if accepted else [diagnostic()], log_dir="PRIVATE_VERIFY_PATH", elapsed_s=.125)
        row = dict(candidate_id=state.node_id(node, self.target), candidate=candidate, iteration=iteration,
                   accepted=accepted, numeric=numeric, verifier=verifier, ground_truth_correct=True,
                   stage="accepted" if accepted else "numeric" if self.numeric_fail else "verifier",
                   timing=None, wall_s={"numeric": .01}, verifier_gating=True)
        feedback = {k: deepcopy(row[k]) for k in ("candidate_id", "candidate", "iteration", "accepted", "numeric", "stage")}
        feedback.update(diagnostics=[], latency_us=None, verifier=deepcopy(verifier))
        if self.mutate:
            self.mutate(row, feedback)
        return row, feedback


def open_session(path, condition="B", evaluator=None, task="halo_handoff"):
    if not (path / "run.json").exists():
        write_run(path, condition, task)
    return state.ExecSession(path, {"task": "synthetic unit test"}, evaluator or Evaluator())


def execute(session, parent=None, edits=()):
    return session.call("execute_plan", dict(parent_candidate_id=parent, edits=list(edits), rationale="Test the source edit."))


def edit(field, value):
    return {"field": field, "value": value}


@pytest.mark.parametrize("condition", state.CONDITIONS)
def test_two_steps_are_real_sequential_evaluations_with_two_attempt_charges(tmp_path, condition):
    ev = Evaluator()
    session = open_session(tmp_path, condition, ev)
    seed = execute(session)["steps"][0]
    result = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    assert [r["status"] for r in result["steps"]] == ["evaluated", "evaluated"]
    assert len(ev.calls) == result["budget"]["attempts_used"] == result["budget"]["full_evaluations"] == 3
    assert ev.calls[1]["parent_candidate_id"] == seed["candidate_id"]
    assert ev.calls[2]["parent_candidate_id"] == result["steps"][0]["candidate_id"]
    assert ev.calls[1]["exec_repair"]["params"]["left_shift"] == 1
    assert ev.calls[2]["exec_repair"]["params"]["left_shift"] == 0
    assert session.data["calls"][-1]["attempt_indices"] == [1, 2]
    assert [a["plan_step"] for a in session.data["attempts"]] == [0, 0, 1]
    if condition == "C_exec":
        assert session.data["witnesses"]
        guard_node = ev.calls[1]["exec_repair"]
        assert session.inspector.witnesses(guard_node, session.data["witnesses"])["status"] == "persists"


@pytest.mark.parametrize("condition", state.CONDITIONS)
def test_first_verified_prefix_stops_before_second_edit_and_hides_private_selection(tmp_path, condition):
    ev = Evaluator(accept_at=1)
    session = open_session(tmp_path, condition, ev)
    seed = execute(session)["steps"][0]
    result = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    assert len(result["steps"]) == 1 and len(ev.calls) == 2
    selected = result["steps"][0]["candidate_id"]
    assert session.data["selection"]["candidate_id"] == selected
    finished = session.call("finish", {"candidate_id": selected})
    for public in (result, finished):
        serialized = json.dumps(public)
        assert "PRIVATE_VERIFY_PATH" not in serialized
        assert "ground_truth_correct" not in serialized
    assert execute(session, seed["candidate_id"], [edit("tile", 16)])["error"] == "run_completed"
    assert len(ev.calls) == 2


def test_bounds_block_and_evaluation_error_stop_before_second_step(tmp_path):
    ev = Evaluator()
    session = open_session(tmp_path / "bounds", evaluator=ev)
    seed = execute(session)["steps"][0]
    result = execute(session, seed["candidate_id"], [edit("right_shift", 0), edit("guard", "lt")])
    assert len(result["steps"]) == 1 and result["steps"][0]["status"] == "blocked"
    assert result["budget"]["attempts_used"] == 2 and len(ev.calls) == 1
    assert execute(session, result["steps"][0]["candidate_id"], [edit("guard", "lt")])["error"] == "evaluated_parent_and_one_or_two_edits_required"
    ev2 = Evaluator(fail_at=1)
    other = open_session(tmp_path / "error", evaluator=ev2)
    seed2 = execute(other)["steps"][0]
    failed = execute(other, seed2["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    assert failed["error"] == "tool_error"
    assert len(ev2.calls) == 2 and len(other.data["attempts"]) == 2
    assert other.data["attempts"][-1]["status"] == "error"
    assert len(other.data["candidates"]) == 1


def test_b_hides_diagnostics_while_c_text_and_c_exec_share_the_actual_feedback(tmp_path):
    feedbacks = {}
    for condition in state.CONDITIONS:
        session = open_session(tmp_path / condition, condition)
        response = execute(session)
        feedbacks[condition] = response["steps"][0]
        public = json.dumps(session.call("list_candidates", {}))
        assert "PRIVATE_LEGACY_HINT" not in public and "PRIVATE_VERIFY_PATH" not in public
        if condition == "B":
            assert "DATA_RACE" not in public and "0x990000" not in public
            assert feedbacks[condition]["verifier"] == {"gate": "rejected"}
            assert session.data["witnesses"] == session.data["witness_extractions"] == []
        elif condition == "C_text":
            assert session.data["witnesses"] == session.data["witness_extractions"] == []
    exec_feedback = deepcopy(feedbacks["C_exec"])
    assert exec_feedback.pop("executable_evidence")[0]["confidence"] == "source_reconstructed"
    assert exec_feedback == feedbacks["C_text"]
    assert exec_feedback["verifier"]["diagnostics"] == [{k: v for k, v in diagnostic().items()
                                                        if k not in ("hint", "hint_source", "source_mapping")}]


def test_numeric_failures_create_no_verifier_or_executable_witness(tmp_path):
    session = open_session(tmp_path, "C_exec", Evaluator(numeric_fail=True))
    result = execute(session)["steps"][0]
    assert result["verifier"] is None and result["numeric"]["passed"] is False
    assert session.data["witnesses"] == session.data["witness_extractions"] == []
    assert session.budget()["witness_extractions"] == 0


def test_blocked_edge_cache_is_parent_specific_and_other_parent_retry_is_charged(tmp_path, monkeypatch):
    # Synthetic bounds isolate the parent-dependent rule. The seed starts with
    # an unsafe event; A removes it, T reintroduces it, B already retains it.
    def screen(value):
        p = domain.normalize(value).params
        bad = p["guard"] == "le" or p["left_shift"] == 0
        events = [dict(source_site="synthetic.site", buffer="Out", access_kind="write", index=127,
                       instance=[], thread_id=127)] if bad else []
        return dict(status="unsafe" if bad else "pass", unsafe_accesses=events)
    monkeypatch.setattr(domain, "bounds_screen", screen)
    session = open_session(tmp_path)
    seed = execute(session)["steps"][0]
    assert seed["precheck"]["seed_bypass"] and seed["precheck"]["candidate_status"] == "unsafe"
    a = execute(session, seed["candidate_id"], [edit("guard", "lt")])["steps"][0]
    t = execute(session, a["candidate_id"], [edit("left_shift", 0)])["steps"][0]
    assert t["status"] == "blocked"
    repeat = execute(session, a["candidate_id"], [edit("left_shift", 0)])["steps"][0]
    assert repeat["status"] == "cached_blocked_edge" and session.budget()["attempts_used"] == 3
    b = execute(session, seed["candidate_id"], [edit("left_shift", 0)])["steps"][0]
    retried = execute(session, b["candidate_id"], [edit("guard", "lt")])["steps"][0]
    assert retried["candidate_id"] == t["candidate_id"] and retried["status"] == "evaluated"
    assert session.budget()["attempts_used"] == 5 and session.budget()["full_evaluations"] == 4
    restored = open_session(tmp_path)
    assert restored.budget()["attempts_used"] == 5


def test_source_inspection_and_individual_replay_caps_charge_before_work_and_cache(tmp_path):
    node = domain.starting_variant("halo_handoff").to_dict()
    inspector = planner.SourceInspector(domain=domain, event_provider=domain.source_event_provider)
    for pc in range(64):
        inspector.extract(node, diagnostic(pc))
    assert inspector.resources()["source_inspections"] == 64
    inspector.extract(node, diagnostic(0))
    with pytest.raises(planner.InspectionLimit, match="source_inspection"):
        inspector.extract(node, diagnostic(65))
    assert inspector.resources()["source_inspections"] == 64
    other = planner.SourceInspector(domain=domain, event_provider=domain.source_event_provider)
    witness = other.extract(node, diagnostic())
    result = other.witnesses(node, [witness] * 128)
    assert result["replay_count"] == 128 and other.resources()["witness_replays_charged"] == 128
    other.witnesses(node, [witness] * 128)  # Exact set result is reusable.
    changed = deepcopy(node)
    changed["params"]["guard"] = "lt"
    with pytest.raises(planner.InspectionLimit, match="witness_replay"):
        other.witnesses(changed, [witness])
    assert other.resources()["source_inspections"] == 2


def test_checkpoint_restores_committed_gpu_result_after_projection_write_failure(tmp_path, monkeypatch):
    ev = Evaluator(accept_at=0)
    session = open_session(tmp_path, evaluator=ev)
    real_atomic = state.atomic
    failed = []

    def fail_projection_once(path, value, **kwargs):
        if path.name == "candidates.jsonl" and value and not failed:
            failed.append(True)
            raise OSError("synthetic projection failure after checkpoint commit")
        return real_atomic(path, value, **kwargs)

    monkeypatch.setattr(state, "atomic", fail_projection_once)
    result = execute(session)
    assert result["error"] == "tool_error" and len(ev.calls) == 1
    restored = open_session(tmp_path, evaluator=ev)
    assert len(restored.data["candidates"]) == 1
    assert restored.data["selection"]["candidate_id"] == state.node_id(restored.config["starting_candidate"])
    assert restored.data["attempts"][0]["status"] == "evaluated"
    assert restored.call("finish", {"candidate_id": restored.data["selection"]["candidate_id"]})["completed"]
    assert len(ev.calls) == 1


def test_checkpoint_marks_unfinished_work_interrupted_without_inventing_a_parent(tmp_path):
    session = open_session(tmp_path)
    seed = execute(session)["steps"][0]
    checkpoint = json.loads(session.path.read_text(encoding="utf-8"))
    checkpoint["calls"].append(dict(sequence=1, status="running", budget_charged=True))
    checkpoint["inspections"].append(dict(sequence=len(checkpoint["inspections"]), status="running",
                                          kind="bounds", reserved_replays=0))
    session.path.write_text(json.dumps(checkpoint), encoding="utf-8")
    restored = open_session(tmp_path)
    assert restored.data["calls"][-1]["status"] == restored.data["inspections"][-1]["status"] == "interrupted"
    assert len(restored.data["candidates"]) == 1
    assert restored._parent(seed["candidate_id"]) is not None
    assert restored.budget()["tool_calls_used"] == 2


def test_unknown_menu_retains_direct_legal_execution_and_prefixes_are_not_parents(tmp_path, monkeypatch):
    session = open_session(tmp_path)
    seed = execute(session)["steps"][0]
    actual = session.inspector.edge
    monkeypatch.setattr(session.inspector, "edge", lambda *a: (_ for _ in ()).throw(planner.InspectionLimit("test")))
    menu = session.call("plan_candidates", {"parent_candidate_id": seed["candidate_id"]})
    assert menu["unchecked_count"] and "directly" in menu["fallback"]
    assert session.budget()["attempts_used"] == 1
    monkeypatch.setattr(session.inspector, "edge", actual)
    result = execute(session, seed["candidate_id"], [edit("guard", "lt")])
    assert result["steps"][0]["status"] == "evaluated"
    assert session.budget()["attempts_used"] == 2


def test_unknown_witness_does_not_filter_goals_and_persistent_prefix_stays_selectable(tmp_path):
    session = open_session(tmp_path, "C_exec")
    seed = execute(session)["steps"][0]
    menu = session.call("plan_candidates", {"parent_candidate_id": seed["candidate_id"]})
    assert any(p["edits"] == [edit("guard", "lt")] for p in menu["prefix_plans"])
    assert any(p["edits"] == [edit("guard", "lt"), edit("left_shift", 0)] for p in menu["repair_plans"])
    assert session.budget()["attempts_used"] == 1 and session.budget()["full_evaluations"] == 1
    mirror = open_session(tmp_path / "mirror", "C_exec", task="mirrored_branches")
    mirrored_seed = execute(mirror)["steps"][0]
    # The synthetic diagnostic cannot uniquely map to this source; no negative
    # conclusion may be promoted into an executable constraint.
    assert not mirror.data["witnesses"]
    mirror_menu = mirror.call("plan_candidates", {"parent_candidate_id": mirrored_seed["candidate_id"]})
    assert mirror_menu["repair_plans"] and not mirror_menu["prefix_plans"]


def test_two_step_plan_cannot_exceed_five_attempts_or_continue_after_bad_acceptance(tmp_path):
    ev = Evaluator()
    session = open_session(tmp_path, evaluator=ev)
    seed = execute(session)["steps"][0]
    r = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    r2 = execute(session, r["steps"][-1]["candidate_id"], [edit("right_shift", 0), edit("tile", 16)])
    assert len(ev.calls) == len(session.data["attempts"]) == 5
    assert session.call("finish", {"candidate_id": None})["stop_reason"] == "attempt_budget_exhausted"
    assert len(r2["steps"]) == 2

    def inconsistent(row, feedback):
        row["accepted"] = feedback["accepted"] = True
        row["verifier"]["verdict"] = "unknown"
    bad = open_session(tmp_path / "bad", evaluator=Evaluator(mutate=inconsistent))
    assert execute(bad)["error"] == "tool_error"
    assert not bad.data["candidates"] and bad.data["selection"] is None


def test_only_one_remaining_attempt_executes_only_the_first_unseen_step(tmp_path):
    ev = Evaluator()
    session = open_session(tmp_path, evaluator=ev)
    seed = execute(session)["steps"][0]
    steps = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])["steps"]
    fourth = execute(session, steps[-1]["candidate_id"], [edit("right_shift", 0)])["steps"][0]
    result = execute(session, fourth["candidate_id"], [edit("tile", 16), edit("right_shift", 1)])
    assert [r["status"] for r in result["steps"]] == ["evaluated", "budget_exhausted"]
    assert len(ev.calls) == len(session.data["attempts"]) == 5
    assert session.data["calls"][-1]["attempt_indices"] == [4]
    assert ev.calls[-1]["exec_repair"]["params"]["right_shift"] == 0


def test_inspection_exhaustion_blocks_real_execution_and_stops_sequence(tmp_path):
    ev = Evaluator()
    session = open_session(tmp_path, evaluator=ev)
    seed = execute(session)["steps"][0]
    # Tighten the inspector only in this synthetic test to hit the same branch
    # without spending 63 redundant checks; the frozen 64 cap is tested above.
    session.inspector.max_inspections = len(session.data["inspections"])
    result = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    assert len(result["steps"]) == 1 and result["steps"][0]["status"] == "inspection_exhausted"
    assert session.budget()["attempts_used"] == 2 and len(ev.calls) == 1
    assert not session.data["attempts"][-1]["full_evaluation_charged"]


def test_failed_replay_keeps_its_precharged_reservation(tmp_path, monkeypatch):
    inspector = planner.SourceInspector(domain=domain, event_provider=domain.source_event_provider, max_replays=1)
    node = domain.starting_variant("halo_handoff").to_dict()
    witness = inspector.extract(node, diagnostic())

    def failing_replay(*args, **kwargs):
        assert inspector.resources()["witness_replays_charged"] == 1
        raise RuntimeError("synthetic replay failure")

    monkeypatch.setattr(planner, "replay_witness", failing_replay)
    with pytest.raises(RuntimeError):
        inspector.witnesses(node, [witness])
    assert inspector.ledger[-1]["status"] == "error"
    assert inspector.resources()["witness_replays_charged"] == 1
    assert inspector.resources()["witness_replays"] == 0
    with pytest.raises(planner.InspectionLimit, match="witness_replay"):
        inspector.witnesses(node, [witness])
    assert len(inspector.ledger) == 2


def test_restart_rejects_interrupted_source_analysis_without_replaying_gpu(tmp_path, monkeypatch):
    ev = Evaluator()
    session = open_session(tmp_path, "C_exec", ev)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("synthetic interruption after GPU result commit")

    monkeypatch.setattr(session.inspector, "extract", interrupt)
    with pytest.raises(KeyboardInterrupt):
        execute(session)
    checkpoint = json.loads(session.path.read_text(encoding="utf-8"))
    assert len(checkpoint["candidates"]) == 1 and len(ev.calls) == 1
    assert checkpoint["attempts"][0]["status"] == "evaluated"
    assert checkpoint["candidates"][0]["verifier"]["diagnostics"]
    with pytest.raises(RuntimeError, match="interrupted_source_analysis"):
        open_session(tmp_path, "C_exec", ev)
    assert len(ev.calls) == 1, "neither GPU replay nor silent C_exec degradation is allowed"
