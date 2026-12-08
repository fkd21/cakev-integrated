"""Candidate-scoped public feedback for the diverse repair study.

Only actual diagnostics are mapped. Bounds observations are common to all arms;
neither source mappings nor model plans are correctness certificates.
"""
from copy import deepcopy

from .diverse_repair import map_diagnostic

STATE_SCHEMA = "cakev.diverse-state/v1"
MAPPING_POLICY = "diverse_actual_witness_v1"
INTERPRETATION = (
    "Observations apply only to their source candidate; other candidates are not_rechecked. "
    "Plans and predictions are hypotheses, not observations. A passed bounds screen is not verification."
)


def public_feedback(feedback, arm):
    if arm not in ("B", "C"):
        raise ValueError("diverse feedback requires B or C")
    fields = ("iteration", "candidate", "candidate_id", "accepted", "stage", "diagnostics", "numeric", "latency_us")
    value = {key: deepcopy(feedback.get(key)) for key in fields}
    verifier = feedback.get("verifier")
    if verifier is None:
        value["verifier"] = None
    elif arm == "B":
        value["verifier"] = {"gate": verifier["gate"]}
    else:
        diagnostics = []
        for raw in verifier.get("diagnostics", []):
            # Generic repair advice is replaced identically for both C loops.
            diagnostic = {key: deepcopy(item) for key, item in raw.items()
                          if key not in ("hint", "hint_source", "source_mapping")}
            diagnostic["source_mapping"] = map_diagnostic(value["candidate"]["diverse_repair"], diagnostic)
            diagnostics.append(diagnostic)
        value["verifier"] = dict(gate=verifier["gate"], verdict=verifier["verdict"],
                                 diagnostics=diagnostics, mapping_policy=MAPPING_POLICY)
    return value


def precheck_feedback(precheck):
    screen = precheck.get("candidate")
    return dict(schema="cakev.selected-bounds/v1", blocked=precheck["blocked"],
                seed_bypass=precheck["seed_bypass"], candidate_status=screen["status"] if screen else None,
                unsafe_accesses=deepcopy(screen["unsafe_accesses"]) if screen else [],
                new_unsafe_accesses=deepcopy(precheck["new_unsafe_accesses"]))


def observation(feedback, attempt_index, status=None):
    if status is None:
        numeric, verifier = feedback.get("numeric") or {}, feedback.get("verifier") or {}
        status = ("bounds_blocked" if feedback["precheck"]["blocked"] else
                  "numeric_failure" if numeric.get("passed") is False else
                  "verified" if feedback.get("accepted") is True and numeric.get("passed") is True
                                and verifier.get("gate") == "passed" else
                  "gate_rejected" if verifier.get("gate") == "rejected" else "unresolved")
    return dict(observation_id=f"obs-{attempt_index:03d}", candidate_id=feedback["candidate_id"],
                attempt_index=attempt_index, status=status)


def state_delta(revision, current, previous_id, before_plans, plans):
    prior = {item["id"]: item for item in before_plans}
    return dict(schema=STATE_SCHEMA, revision=revision, current_observation=deepcopy(current),
                previous_observation_id=previous_id,
                queue_changes=dict(added=[deepcopy(p) for p in plans if p["id"] not in prior],
                                   updated=[deepcopy(p) for p in plans if p["id"] in prior and p != prior[p["id"]]]),
                pending_plan_ids=[p["id"] for p in plans if p["status"] == "pending"], interpretation=INTERPRETATION)
