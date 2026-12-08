"""Independent reconstruction of public hints, evidence state and comparisons."""
from __future__ import annotations

from copy import deepcopy
from tools.loop_repair_evidence import adjacent, admitted, latency, node_key, row_node

HINTS = {
    "DATA_RACE": "The reported accesses overlap. Check the three store ranges and their cutoffs/offsets. Only the listed parameters may change; barriers are not an available edit.",
    "OUT_OF_BOUNDS": "Check the reported access against valid indices 0 through 126, including the active thread range, offset, and final-store guard. Changing the reported failure does not prove earlier faults absent.",
    "UNDEFINED_OUTPUT": "Check whether the three store ranges cover every required output index. A change that removes an overlap can introduce a gap.",
    "UNINITIALIZED_READ": "Check the reported read index and the declared input bounds using the available parameters; an unreported property remains unproved.",
    "MISMATCHED_ELEMENTS": "Check the reported output and the input indices used to compute it. Preserve the prescribed operation and three-store template.",
}
DEFAULT_HINT = "Use the actual diagnostic and the permitted parameter edits. This feedback does not certify unreported properties."
INTERPRETATION = "Observations apply to their source candidate. Historical witnesses are not rechecked on the current candidate. A changed error type does not establish that an earlier fault is fixed. Agent predictions are hypotheses, not tool evidence."


def expected_feedback(row, arm):
    verifier = row.get("verifier")
    view = None
    if verifier:
        view = {"gate": "passed" if verifier.get("passed") is True else "rejected"}
        if arm == "C":
            diagnostics = []
            for diagnostic in verifier.get("diagnostics", []):
                value = {key: deepcopy(item) for key, item in diagnostic.items() if key not in ("hint", "hint_source")}
                value.update(hint=HINTS.get(diagnostic.get("code"), DEFAULT_HINT), hint_source="three_store_v1")
                diagnostics.append(value)
            view.update(verdict=verifier.get("verdict"), diagnostics=diagnostics, hint_policy="three_store_v1")
    return dict(iteration=row.get("iteration"), candidate=deepcopy(row.get("candidate")), candidate_id=row.get("candidate_id"),
                accepted=admitted(row, arm), stage=row.get("stage"),
                diagnostics=[deepcopy(item) for item in (row.get("export") or {}).get("diagnostics", []) if item.get("severity") != "info"],
                numeric=deepcopy(row.get("numeric")), latency_us=latency(row), verifier=view)


def expected_state(rows, arm, current):
    entries = []
    if current is None and rows:
        current = rows[-1]["candidate_id"]
    for row in rows:
        feedback = expected_feedback(row, arm)
        numeric, verifier = feedback.get("numeric") or {}, feedback.get("verifier") or {}
        observation = dict(numeric={key: numeric.get(key) for key in ("passed", "unwritten", "first_bad_index")}, gate=verifier.get("gate"))
        if arm == "C" and verifier:
            observation.update(verdict=verifier.get("verdict"), diagnostics=verifier.get("diagnostics", []))
        assessment = "contract_verified" if feedback["accepted"] else "numeric_failure" if numeric.get("passed") is False else "not_proved"
        entries.append(dict(candidate_id=row["candidate_id"], assessment_on_source_candidate=assessment,
                            applicability_to_current="observed_on_current" if row["candidate_id"] == current else "not_rechecked",
                            observation=observation))
    return dict(schema="cakev.evidence-state/v1", current_candidate_id=current, entries=entries, interpretation=INTERPRETATION)


def comparison_errors(arguments, prior, loop):
    """Check structure/legal edits; explanatory predictions are not tool evidence."""
    comparison = arguments.get("comparison")
    if loop == "old" or not prior:
        return [] if comparison is None else ["old-loop/seed comparison must be null"]
    errors = []
    if not isinstance(comparison, dict) or set(comparison) != {"alternatives", "selected", "reason"}:
        return ["comparison must contain exactly alternatives, selected, reason"]
    alternatives = comparison["alternatives"]
    if not isinstance(alternatives, list) or len(alternatives) != 2:
        return ["comparison must contain exactly two alternatives"]
    if type(comparison["selected"]) is not int or comparison["selected"] not in (0, 1):
        errors.append("comparison selected must be integer 0/1")
    if not isinstance(comparison["reason"], str) or not comparison["reason"].strip() or len(comparison["reason"]) > 1000:
        errors.append("comparison reason must be nonempty and at most 1000 characters")
    visited = {row["candidate_id"]: row for row in prior}
    nodes = []
    for item in alternatives:
        if not isinstance(item, dict) or set(item) != {"parent_candidate_id", "hard_repair", "target", "prediction", "risk"}:
            errors.append("alternative fields mismatch")
            continue
        for field in ("target", "prediction", "risk"):
            if not isinstance(item[field], str) or not item[field].strip() or len(item[field]) > 1000:
                errors.append("invalid alternative " + field)
        try:
            nodes.append(node_key(item["hard_repair"]))
            parent = visited.get(item["parent_candidate_id"])
            if parent is None or not adjacent(row_node(parent), item["hard_repair"]):
                errors.append("alternative is not adjacent to an evaluated parent")
        except (ValueError, TypeError):
            errors.append("invalid alternative node/parent")
    if len(nodes) == 2 and nodes[0] == nodes[1]:
        errors.append("comparison alternatives are the same code node")
    if not errors:
        selected = alternatives[comparison["selected"]]
        if selected["hard_repair"] != arguments.get("hard_repair") or selected["parent_candidate_id"] != arguments.get("parent_candidate_id"):
            errors.append("selected alternative differs from submitted proposal")
    return errors


def audit_feedback_and_comparisons(config, rows, calls, errors):
    arm, loop = config.get("arm"), config.get("loop")
    by_id = {row["candidate_id"]: row for row in rows}
    prior, current, finish_seen = [], None, False
    metrics = dict(successful_submissions=0, duplicate_submissions=0, invalid_submissions=0, comparisons=0, alternatives_recorded=0)
    for row in rows:
        if row.get("feedback") != expected_feedback(row, arm):
            errors.append(str(row.get("candidate_id")) + ": saved public feedback differs from independently redacted actual result")
    for call in calls:
        name, args, response = call.get("name"), call.get("arguments") or {}, call.get("response")
        label = "tool " + str(call.get("sequence"))
        if finish_seen:
            errors.append(label + ": tool called after successful finish")
        if name not in ("describe_task", "list_candidates", "submit_candidate", "finish"):
            errors.append(label + ": unknown MCP tool")
        if call.get("status") != "completed" or not isinstance(response, dict):
            continue
        if response.get("error"):
            if name == "submit_candidate":
                metrics["invalid_submissions"] += 1
                if call.get("candidate_budget_charged"):
                    errors.append(label + ": rejected argument submission charged a candidate evaluation")
            continue
        if name == "submit_candidate":
            metrics["successful_submissions"] += 1
            errors.extend(label + ": " + item for item in comparison_errors(args, prior, loop))
            if args.get("comparison") is not None:
                metrics["comparisons"] += 1
                metrics["alternatives_recorded"] += 2
            row = by_id.get(response.get("candidate_id"))
            if row is None:
                errors.append(label + ": successful submission has no candidate ledger row")
                continue
            if args.get("hard_repair") != row_node(row):
                errors.append(label + ": submitted node differs from evaluated code")
            parent = next((old for old in prior if old["candidate_id"] == args.get("parent_candidate_id")), None)
            if prior and (parent is None or not adjacent(row_node(parent), args.get("hard_repair"))):
                errors.append(label + ": successful submission is not adjacent to an evaluated parent")
            if not prior and args.get("parent_candidate_id") is not None:
                errors.append(label + ": seed submission parent is not null")
            if args.get("threads", 128) != 128 or args.get("vector_width", 1) != 1 or args.get("rewrites", []) != []:
                errors.append(label + ": submission altered fixed schedule or rewrites")
            seen = any(old["candidate_id"] == row["candidate_id"] for old in prior)
            if seen:
                metrics["duplicate_submissions"] += 1
                if call.get("candidate_budget_charged") is True:
                    errors.append(label + ": duplicate evaluation charged")
            else:
                if call.get("candidate_budget_charged") is not True or row.get("iteration") != len(prior):
                    errors.append(label + ": fresh evaluation charge/order mismatch")
                if args.get("parent_candidate_id") != row["candidate"].get("parent"):
                    errors.append(label + ": submitted parent differs from recorded parent")
                prior.append(row)
            current = row["candidate_id"]
            base = {key: value for key, value in response.items() if key != "evidence_state"}
            if base != expected_feedback(row, arm):
                errors.append(label + ": returned feedback differs from actual result")
        elif name == "list_candidates":
            if response.get("candidates") != [expected_feedback(row, arm) for row in prior]:
                errors.append(label + ": candidate list contains hidden or stale feedback")
        elif name == "finish":
            finish_seen = response.get("completed") is True
        if name in ("describe_task", "list_candidates", "submit_candidate"):
            if loop == "new" and response.get("evidence_state") != expected_state(prior, arm, current):
                errors.append(label + ": evidence_state is not the independently reconstructed public evidence")
            elif loop == "old" and "evidence_state" in response:
                errors.append(label + ": old loop received new evidence state")
    if len(prior) != len(rows):
        errors.append("candidate rows were not all returned by successful submissions")
    return metrics
