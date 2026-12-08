"""Independent invariants for arm redaction and candidate-scoped loop evidence."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "loop_feedback_independent", Path(__file__).resolve().parents[1] / "cakev/loop_feedback.py")
_feedback = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_feedback)
HINT_POLICY = _feedback.HINT_POLICY
evidence_state = _feedback.evidence_state
public_feedback = _feedback.public_feedback


def feedback(candidate_id="seed", verdict="out_of_bounds", *, accepted=False,
             numeric_pass=True, gate=None):
    """Synthetic public-schema input; never used as experimental evidence."""
    diagnostic_code = {"out_of_bounds": "OUT_OF_BOUNDS", "race": "DATA_RACE"}.get(verdict, "UNKNOWN")
    return {
        "iteration": 0, "candidate": {"parent": None}, "candidate_id": candidate_id,
        "accepted": accepted, "stage": "accepted" if accepted else "verifier" if numeric_pass else "numeric",
        "diagnostics": [], "numeric": {"passed": numeric_pass, "unwritten": 0 if numeric_pass else 1,
                                        "first_bad_index": None if numeric_pass else 126},
        "latency_us": 7.0 if accepted else None,
        "verifier": {"gate": gate or ("passed" if accepted else "rejected"), "verdict": verdict,
                     "diagnostics": [] if verdict == "equivalent" else [
                         {"code": diagnostic_code, "message": "actual synthetic witness", "thread": 41,
                          "hint": "generic original hint", "hint_source": "original"}]}
                    if numeric_pass else None,
    }


def test_gate_only_outputs_are_invariant_to_hidden_failure_kind_and_witness():
    first = feedback()
    second = feedback(verdict="race")
    second["verifier"]["diagnostics"][0].update(message="different private witness", thread=99)
    assert public_feedback(first, "B") == public_feedback(second, "B")
    assert evidence_state([first], "B") == evidence_state([second], "B")
    rendered = json.dumps(evidence_state([first], "B"))
    assert "out_of_bounds" not in rendered and "OUT_OF_BOUNDS" not in rendered
    assert "verdict" not in rendered and "hint" not in rendered


def test_common_c_hint_policy_preserves_diagnostic_facts_and_does_not_mutate_input():
    original = feedback(verdict="race")
    before = deepcopy(original)
    visible = public_feedback(original, "C")
    diagnostic = visible["verifier"]["diagnostics"][0]
    assert visible["verifier"]["hint_policy"] == HINT_POLICY
    assert diagnostic["hint_source"] == HINT_POLICY
    assert diagnostic["code"] == "DATA_RACE" and diagnostic["thread"] == 41
    assert diagnostic["message"] == before["verifier"]["diagnostics"][0]["message"]
    assert "barriers are not an available edit" in diagnostic["hint"]
    assert original == before
    # Rebuilding a saved C response must not compound or change the hint policy.
    assert public_feedback(visible, "C") == visible


def test_new_error_kind_does_not_resolve_historical_observation():
    rows = [feedback("seed"), feedback("child", "race")]
    before = deepcopy(rows)
    state = evidence_state(rows, "C")
    seed, child = state["entries"]
    assert state["current_candidate_id"] == "child"
    assert seed["applicability_to_current"] == "not_rechecked"
    assert seed["observation"]["verdict"] == "out_of_bounds"
    assert seed["assessment_on_source_candidate"] == "not_proved"
    assert child["applicability_to_current"] == "observed_on_current"
    assert child["observation"]["verdict"] == "race"
    assert rows == before


def test_historical_equivalence_does_not_verify_a_later_rejected_candidate():
    rows = [feedback("good", "equivalent", accepted=True), feedback("later", "race")]
    good, later = evidence_state(rows, "B")["entries"]
    assert good["assessment_on_source_candidate"] == "contract_verified"
    assert good["applicability_to_current"] == "not_rechecked"
    assert later["assessment_on_source_candidate"] == "not_proved"
    assert later["applicability_to_current"] == "observed_on_current"


def test_duplicate_return_can_be_current_without_reordering_or_mutating_history():
    rows = [feedback("seed"), feedback("child", "race")]
    state = evidence_state(rows, "C", current_candidate_id="seed")
    assert state["current_candidate_id"] == "seed"
    assert [row["candidate_id"] for row in state["entries"]] == ["seed", "child"]
    assert [row["applicability_to_current"] for row in state["entries"]] == [
        "observed_on_current", "not_rechecked"]


@pytest.mark.parametrize("verdict", ["unknown", "unsupported", "timeout", "error"])
def test_unresolved_verdicts_do_not_establish_contract_verification(verdict):
    state = evidence_state([feedback(verdict=verdict)], "C")
    assert state["entries"][0]["assessment_on_source_candidate"] == "not_proved"


def test_shared_numeric_failure_remains_available_without_verifier_kind():
    row = feedback(numeric_pass=False)
    assert public_feedback(row, "B") == public_feedback(row, "C")
    for arm in ("B", "C"):
        entry = evidence_state([row], arm)["entries"][0]
        assert entry["assessment_on_source_candidate"] == "numeric_failure"
        assert entry["observation"]["numeric"]["first_bad_index"] == 126
        assert entry["observation"]["gate"] is None


@pytest.mark.parametrize("numeric_pass,gate", [(True, "rejected"), (False, "passed")])
def test_acceptance_flag_alone_cannot_certify_inconsistent_public_feedback(numeric_pass, gate):
    row = feedback(verdict="equivalent", accepted=True, numeric_pass=numeric_pass, gate=gate)
    for arm in ("B", "C"):
        state = evidence_state([row], arm)
        assert state["entries"][0]["assessment_on_source_candidate"] != "contract_verified"
