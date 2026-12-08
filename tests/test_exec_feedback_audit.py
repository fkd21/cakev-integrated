"""Independent auditor accepts actual synthetic ledgers and rejects tampering."""
from copy import deepcopy
import json

import pytest

from tools.exec_feedback_audit import audit_state
from test_exec_state import Evaluator, diagnostic, domain, edit, execute, open_session, state, write_run
from test_exec_server import server_scope


def payload(session):
    checkpoint = json.loads(session.path.read_text(encoding="utf-8"))
    return dict(config=deepcopy(session.config), rows=checkpoint["candidates"],
                attempts=checkpoint["attempts"], calls=checkpoint["calls"], checkpoint=checkpoint)


def review(data):
    errors = []
    result = audit_state(**data, errors=errors)
    return result, errors


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("exec-audit-ledgers")
    result = {}
    for condition in state.CONDITIONS:
        session = open_session(tmp_path / condition, condition, Evaluator(accept_at=3))
        seed = execute(session)["steps"][0]
        session.call("plan_candidates", {"parent_candidate_id": seed["candidate_id"]})
        # Repeated menu exercises inspection cache hits, not free new checks.
        session.call("plan_candidates", {"parent_candidate_id": seed["candidate_id"]})
        repaired_prefix = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
        last = execute(session, repaired_prefix["steps"][-1]["candidate_id"], [edit("right_shift", 0)])["steps"][0]
        session.call("list_candidates", {})
        session.call("finish", {"candidate_id": last["candidate_id"]})
        session.task = server_scope([])["task_spec"](session.config)
        session.call("describe_task", {})
        result[condition] = payload(session)
    return result


def test_independent_reconstruction_accepts_all_three_real_controller_synthetic_ledgers(evidence):
    for condition, data in evidence.items():
        result, errors = review(data)
        assert errors == [], (condition, errors)
        assert len(result["trajectory"]) == 4
        assert result["behavior"]["two_step_calls"] == 1
        assert result["behavior"]["retained_executable_witnesses"] == (1 if condition == "C_exec" else 0)
        assert result["resources"]["inspection_cache_hits"] > 0


@pytest.mark.parametrize("kind", ["private_feedback", "free_attempt", "free_inspection", "cache_hits", "false_replay", "witness_origin", "lost_prefix", "public_menu"])
def test_independent_audit_detects_distinct_evidence_tampering(evidence, kind):
    data = deepcopy(evidence["C_exec" if kind not in ("private_feedback", "free_attempt") else "B"])
    cp = data["checkpoint"]
    if kind == "private_feedback":
        data["calls"][0]["response"]["steps"][0]["verifier"]["diagnostics"] = [diagnostic()]
    elif kind == "free_attempt":
        data["calls"][3]["attempt_indices"] = []
    elif kind == "free_inspection":
        data["calls"][1]["response"]["budget"]["source_inspections"] -= 1
    elif kind == "cache_hits":
        next(iter(cp["inspection_cache"].values()))["cache_hits"] += 1
    elif kind == "false_replay":
        entry = next(e for e in cp["inspections"] if e["kind"] == "witness_set" and e["result"]["status"] == "persists")
        entry["result"]["status"] = "cleared"
    elif kind == "witness_origin":
        cp["witnesses"][0]["diagnostic"]["message"] = "invented counterexample"
    elif kind == "lost_prefix":
        cp["plan_requests"][0]["menu"]["prefix_plans"] = []
    elif kind == "public_menu":
        data["calls"][1]["response"]["prefix_plans"] = []
    _, errors = review(data)
    assert errors, kind


def test_blocked_edge_cache_and_null_attempt_cap_exhaustion_are_reconstructed(tmp_path):
    session = open_session(tmp_path, evaluator=Evaluator())
    seed = execute(session)["steps"][0]
    execute(session, seed["candidate_id"], [edit("right_shift", 0), edit("guard", "lt")])
    repeat = execute(session, seed["candidate_id"], [edit("right_shift", 0)])
    assert repeat["steps"][0]["status"] == "cached_blocked_edge"
    prefix = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])
    execute(session, prefix["steps"][-1]["candidate_id"], [edit("right_shift", 0)])
    session.call("finish", {"candidate_id": None})
    result, errors = review(payload(session))
    assert errors == [] and result["exhaustion_valid"]
    assert [s["status"] for s in result["trajectory"]] == ["evaluated", "blocked", "evaluated", "evaluated", "evaluated"]


def test_unknown_diagnostic_mapping_remains_public_text_without_retained_constraints(tmp_path):
    session = open_session(tmp_path, "C_exec", Evaluator(accept_at=2), task="mirrored_branches")
    seed = execute(session)["steps"][0]
    session.call("plan_candidates", {"parent_candidate_id": seed["candidate_id"]})
    selected = execute(session, seed["candidate_id"], [edit("reflect_low", False), edit("reflect_high", False)])["steps"][-1]
    session.call("finish", {"candidate_id": selected["candidate_id"]})
    result, errors = review(payload(session))
    assert errors == []
    assert result["behavior"]["unknown_extractions"] == 2
    assert result["behavior"]["retained_executable_witnesses"] == 0


def test_relabeling_target_cannot_reuse_other_gpu_candidate_ids(evidence):
    data = deepcopy(evidence["B"])
    data["config"]["target"] = "sm_80"
    _, errors = review(data)
    assert any("candidate_id" in message or "selected edit" in message for message in errors)


def test_a100_target_uses_its_own_candidate_identity_and_validates_independently(tmp_path):
    write_run(tmp_path, "C_exec", target="sm_80")
    session = open_session(tmp_path, "C_exec", Evaluator(accept_at=1, target="sm_80"))
    seed = execute(session)["steps"][0]
    assert seed["candidate_id"] == state.node_id(session.config["starting_candidate"], "sm_80")
    assert seed["candidate_id"] != state.node_id(session.config["starting_candidate"], "sm_75")
    repaired = execute(session, seed["candidate_id"], [edit("guard", "lt"), edit("left_shift", 0)])["steps"][0]
    session.call("finish", {"candidate_id": repaired["candidate_id"]})
    _, errors = review(payload(session))
    assert errors == []
    restored = open_session(tmp_path, "C_exec", Evaluator(target="sm_80"))
    assert restored.data["selection"]["candidate_id"] == repaired["candidate_id"]
