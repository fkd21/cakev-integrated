"""Adversarial CPU checks for hard-loop evidence analysis; fixtures are synthetic."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import loop_repair_evidence as evidence
from tools import loop_repair_feedback_audit as feedback
from tools import replay_loop_random as replay
from tools import summarize_loop_repair_results as report


def row(node=None, *, cid="seed", numeric=True, verdict="race", iteration=0):
    node = dict(node or evidence.SEEDS["case_1"])
    return dict(candidate_id=cid, iteration=iteration,
        candidate=dict(kernel="f32_add", schedule=dict(threads=128, vector_width=1), rewrites=[], hard_repair=node, parent=None),
        export=dict(ok=True, diagnostics=[]), numeric=dict(passed=numeric, checked=127, unwritten=not numeric, first_bad_index=None),
        verifier=dict(verifier="volta", log_dir="synthetic", verdict=verdict, passed=verdict == "equivalent",
                      diagnostics=[dict(code="DATA_RACE", message="synthetic witness", hint="old hint")]) if numeric else None,
        timing=dict(median_us=2.0) if verdict == "equivalent" else None,
        stage="accepted" if verdict == "equivalent" else "verifier" if numeric else "numeric",
        accepted=verdict == "equivalent")


def comparison(prior, first, second, selected=0):
    alternatives = [dict(parent_candidate_id=prior["candidate_id"], hard_repair=node,
                         target="overlap", prediction="hypothesis", risk="gap") for node in (first, second)]
    return dict(hard_repair=alternatives[selected]["hard_repair"], parent_candidate_id=prior["candidate_id"],
                comparison=dict(alternatives=alternatives, selected=selected, reason="compare hypotheses"))


def test_matrix_is_full_balanced_rotated_and_distinct():
    matrix = evidence.expected_matrix()
    assert len(matrix) == len({evidence.cell_key(item) for item in matrix}) == 48
    assert matrix[0]["condition"] == "B_old"
    assert matrix[4]["condition"] == "C_old"
    assert {condition: sum(item["condition"] == condition for item in matrix) for condition in evidence.CONDITIONS} == dict.fromkeys(evidence.CONDITIONS, 12)


def test_independent_domain_has_six_binary_fields_and_identity_rejects_old_template():
    assert len(evidence.all_nodes()) == 64
    seed = row()
    cid, tags = evidence.candidate_identity(seed["candidate"], "sm_75")
    assert len(cid) == 12 and tags == ["cakev.hard-repair/v1:cut0=43:cut1=43:offset1=41:offset2=84:cut2=44:guard=lt"]
    seed["candidate"]["local_repair"] = dict(cut=65, offset=64, guard="lt")
    with pytest.raises(ValueError):
        evidence.candidate_identity(seed["candidate"], "sm_75")


def test_comparison_allows_duplicate_candidate_but_not_unevaluated_parent():
    seed = row()
    next_node = {**evidence.SEEDS["case_1"], "cut0": 42}
    previous = row(next_node, cid="visited", iteration=1)
    args = comparison(seed, next_node, {**evidence.SEEDS["case_1"], "offset1": 42})
    assert feedback.comparison_errors(args, [seed, previous], "new") == []
    args["comparison"]["alternatives"][1]["parent_candidate_id"] = "merely-proposed"
    assert any("evaluated parent" in item for item in feedback.comparison_errors(args, [seed, previous], "new"))


@pytest.mark.parametrize("mutation", ["same_nodes", "wrong_selection", "multiple_edits", "missing_risk", "blank_reason", "bool_index"])
def test_comparison_rejects_invalid_successful_submission(mutation):
    seed = row()
    args = comparison(seed, {**evidence.SEEDS["case_1"], "cut0": 42}, {**evidence.SEEDS["case_1"], "offset1": 42})
    plan = args["comparison"]
    if mutation == "same_nodes":
        plan["alternatives"][1] = deepcopy(plan["alternatives"][0])
    elif mutation == "wrong_selection":
        plan["selected"] = 1
    elif mutation == "multiple_edits":
        plan["alternatives"][1]["hard_repair"]["guard"] = "le"
    elif mutation == "missing_risk":
        del plan["alternatives"][0]["risk"]
    elif mutation == "blank_reason":
        plan["reason"] = "  "
    else:
        plan["selected"] = False
    assert feedback.comparison_errors(args, [seed], "new")


def test_c_hint_changes_only_hint_fields_and_b_never_receives_witness():
    raw = row()
    c = feedback.expected_feedback(raw, "C")
    b = feedback.expected_feedback(raw, "B")
    assert b["verifier"] == {"gate": "rejected"}
    diagnostic = c["verifier"]["diagnostics"][0]
    assert diagnostic["message"] == "synthetic witness"
    assert diagnostic["hint_source"] == "three_store_v1"
    assert "barriers are not an available edit" in diagnostic["hint"]
    assert raw["verifier"]["diagnostics"][0]["hint"] == "old hint"


def test_new_failure_type_cannot_resolve_prior_witness_or_admit_prediction():
    first, second = row(), row(cid="second", verdict="out_of_bounds", iteration=1)
    state = feedback.expected_state([first, second], "C", "second")
    assert state["entries"][0]["applicability_to_current"] == "not_rechecked"
    assert state["entries"][0]["assessment_on_source_candidate"] == "not_proved"
    assert state["entries"][1]["applicability_to_current"] == "observed_on_current"
    assert all(entry["assessment_on_source_candidate"] != "contract_verified" for entry in state["entries"])
    returned = feedback.expected_state([first, second], "C", "seed")
    assert returned["entries"][0]["applicability_to_current"] == "observed_on_current"
    assert returned["entries"][1]["applicability_to_current"] == "not_rechecked"


def test_forged_completed_marker_does_not_satisfy_run_audit(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps(dict(profile="loop_repair", arm="B", loop="new", condition="B_new")))
    (run / "audit.json").write_text('{"passed":true}')
    (run / "execution.json").write_text('{"completed":true}')
    result = report.audit_run(run, table=dict(valid=False, errors=["missing"], data=dict(target="sm_75"), sha256="a"*64, nodes={}))
    assert not result["passed"] and result["errors"]


def test_random_frontier_proposals_never_accept_outcome_input():
    import random
    first = replay.trajectory(evidence.SEEDS["case_2"], random.Random(23))
    second = replay.trajectory(evidence.SEEDS["case_2"], random.Random(23))
    assert first == second and len(first) == 5
    assert len({evidence.node_key(step["node"]) for step in first}) == 5
    for step in first[1:]:
        assert 0 <= step["parent_iteration"] < step["iteration"]
        assert evidence.adjacent(first[step["parent_iteration"]]["node"], step["node"])


def test_raw_source_tamper_is_rejected_even_when_numerics_fail(tmp_path):
    raw = row(numeric=False)
    cid, tags = evidence.candidate_identity(raw["candidate"], "sm_75")
    raw["candidate_id"] = cid
    folder = tmp_path / "export/f32_add" / cid
    folder.mkdir(parents=True)
    raw["export"].update(kernel="f32_add", candidate_id=cid, target="sm_75", schedule=raw["candidate"]["schedule"], rewrites=[],
                         hard_repair=raw["candidate"]["hard_repair"], kernel_symbol="test_kernel",
                         files={key: str(folder / name) for key, name in (("cuda", "kernel.cu"), ("ptx", "kernel.ptx"), ("ir", "ir.json"))})
    (folder / "export.json").write_text(json.dumps(raw["export"]))
    (folder / "kernel.ptx").write_text(".target sm_75\n.entry test_kernel() {}")
    ir = dict(metadata=dict(cakev=dict(rewrites=tags, schedule=raw["candidate"]["schedule"])), block_dim=[128,1,1],
              parameters=[dict(type=dict(shape=[127],dtype="f32"))]*3, body=[dict(opcode="elementwise",attrs=dict(kind="add"))])
    (folder / "ir.json").write_text(json.dumps(ir))
    (folder / "kernel.cu").write_text("constexpr int64_t numel = 127LL;\n" + tags[0] + "\nOut[index] = 0;")
    errors = []
    evidence.audit_artifacts(raw, tmp_path, "sm_75", evidence.Evidence(), errors)
    assert any("CUDA stores" in error for error in errors)
