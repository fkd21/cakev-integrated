"""Public evidence bookkeeping for the four-condition repair experiment.

This module never reads preflight outcomes, private verifier results, or untested
candidates. A historical witness is not a claim about a different candidate.
"""
from __future__ import annotations

from copy import deepcopy


HINT_POLICY = "three_store_v1"
STATE_SCHEMA = "cakev.evidence-state/v1"
DOMAIN_HINTS = {
    "DATA_RACE": "The reported accesses overlap. Check the three store ranges and their cutoffs/offsets. Only the listed parameters may change; barriers are not an available edit.",
    "OUT_OF_BOUNDS": "Check the reported access against valid indices 0 through 126, including the active thread range, offset, and final-store guard. Changing the reported failure does not prove earlier faults absent.",
    "UNDEFINED_OUTPUT": "Check whether the three store ranges cover every required output index. A change that removes an overlap can introduce a gap.",
    "UNINITIALIZED_READ": "Check the reported read index and the declared input bounds using the available parameters; an unreported property remains unproved.",
    "MISMATCHED_ELEMENTS": "Check the reported output and the input indices used to compute it. Preserve the prescribed operation and three-store template.",
}


def public_feedback(feedback, arm):
    """Both C conditions receive identical task-matched diagnostic processing."""
    fields = ("iteration", "candidate", "candidate_id", "accepted", "stage",
              "diagnostics", "numeric", "latency_us")
    value = {key: deepcopy(feedback[key]) for key in fields}
    verifier = feedback.get("verifier")
    if verifier is None:
        value["verifier"] = None
    elif arm == "B":
        value["verifier"] = {"gate": verifier["gate"]}
    elif arm == "C":
        diagnostics = []
        for original in verifier.get("diagnostics", []):
            diagnostic = {key: deepcopy(item) for key, item in original.items()
                          if key not in ("hint", "hint_source")}
            diagnostic["hint"] = DOMAIN_HINTS.get(original.get("code"),
                "Use the actual diagnostic and the permitted parameter edits. This feedback does not certify unreported properties.")
            diagnostic["hint_source"] = HINT_POLICY
            diagnostics.append(diagnostic)
        value["verifier"] = {"gate": verifier["gate"], "verdict": verifier["verdict"],
                             "diagnostics": diagnostics, "hint_policy": HINT_POLICY}
    else:
        raise ValueError("loop repair supports only feedback B and C")
    return value


def evidence_state(feedbacks, arm, current_candidate_id=None):
    """Derive facts exclusively from the feedback visible to this arm.

    No automatic replay is performed. Even a different failure type only leaves
    the old witness untested on the new candidate; it does not mark it resolved.
    """
    visible = [public_feedback(feedback, arm) for feedback in feedbacks]
    if current_candidate_id is None and visible:
        current_candidate_id = visible[-1]["candidate_id"]
    entries = []
    for feedback in visible:
        numeric = feedback.get("numeric") or {}
        verifier = feedback.get("verifier") or {}
        observation = {"numeric": {key: numeric.get(key) for key in
                       ("passed", "unwritten", "first_bad_index")},
                       "gate": verifier.get("gate")}
        if arm == "C" and verifier:
            observation.update(verdict=verifier.get("verdict"),
                               diagnostics=deepcopy(verifier.get("diagnostics", [])))
        current = feedback["candidate_id"] == current_candidate_id
        assessment = ("contract_verified" if feedback["accepted"] and numeric.get("passed") is True and verifier.get("gate") == "passed" else
                      "numeric_failure" if numeric.get("passed") is False else "not_proved")
        entries.append({"candidate_id": feedback["candidate_id"],
                        "assessment_on_source_candidate": assessment,
                        "applicability_to_current": "observed_on_current" if current else "not_rechecked",
                        "observation": observation})
    return {"schema": STATE_SCHEMA, "current_candidate_id": current_candidate_id,
            "entries": entries,
            "interpretation": "Observations apply to their source candidate. Historical witnesses are not rechecked on the current candidate. A changed error type does not establish that an earlier fault is fixed. Agent predictions are hypotheses, not tool evidence."}
