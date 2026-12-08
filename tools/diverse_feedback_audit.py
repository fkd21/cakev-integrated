"""Independent reconstruction of selected-node screens, public state and queues."""
from __future__ import annotations

from copy import deepcopy
import re

from tools.diverse_evidence import (TASKS, accesses, adjacent, admitted, bounds_result, bounds_screen,
    candidate_identity, finite, node_key, outcome, row_node, seconds, seed_node)

INTERPRETATION = ("Observations apply only to their source candidate; other candidates are not_rechecked. "
    "Plans and predictions are hypotheses, not observations. A passed bounds screen is not verification.")


def expected_precheck_feedback(precheck):
    screen = precheck.get("candidate")
    return dict(schema="cakev.selected-bounds/v1", blocked=precheck["blocked"], seed_bypass=precheck["seed_bypass"],
                candidate_status=screen["status"] if screen else None,
                unsafe_accesses=deepcopy(screen["unsafe_accesses"]) if screen else [],
                new_unsafe_accesses=deepcopy(precheck["new_unsafe_accesses"]))


def expected_observation(feedback, index):
    numeric, verifier = feedback.get("numeric") or {}, feedback.get("verifier") or {}
    status = ("bounds_blocked" if feedback["precheck"]["blocked"] else
              "numeric_failure" if numeric.get("passed") is False else
              "verified" if feedback.get("accepted") and numeric.get("passed") is True and verifier.get("gate") == "passed" else
              "gate_rejected" if verifier.get("gate") == "rejected" else "unresolved")
    return dict(observation_id=f"obs-{index:03d}", candidate_id=feedback["candidate_id"], attempt_index=index, status=status)


def expected_state_delta(revision, current, previous, before_plans, plans):
    before = {plan["id"]: plan for plan in before_plans}
    return dict(schema="cakev.diverse-state/v1", revision=revision, current_observation=deepcopy(current),
                previous_observation_id=previous,
                queue_changes=dict(added=[deepcopy(plan) for plan in plans if plan["id"] not in before],
                    updated=[deepcopy(plan) for plan in plans if plan["id"] in before and plan != before[plan["id"]]]),
                pending_plan_ids=[plan["id"] for plan in plans if plan["status"] == "pending"], interpretation=INTERPRETATION)


def short_text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 240


def review_errors(arguments, attempts, current, revision, loop):
    if not short_text(arguments.get("rationale")):
        return ["rationale must be nonempty and at most 240 characters"]
    if not attempts or loop == "simple":
        return [] if all(arguments.get(field) is None for field in ("plan_id", "queue_updates", "review")) else ["simple/seed v2 fields must be null"]
    review = arguments.get("review")
    if not isinstance(review, dict) or set(review) != {"state_revision", "acknowledged", "decision", "reason"}:
        return ["review fields mismatch"]
    errors = []
    if type(review["state_revision"]) is not int or review["state_revision"] != revision:
        errors.append("review revision differs from current public state")
    if review["decision"] not in ("continue", "backtrack", "switch") or not short_text(review["reason"]):
        errors.append("invalid review decision/reason")
    parent = next((item for item in attempts if item["candidate_id"] == arguments.get("parent_candidate_id") and item["status"] == "evaluated"), None)
    required = {}
    for observation in (current, (parent or {}).get("feedback", {}).get("observation")):
        if observation:
            required[observation["observation_id"]] = observation["status"]
    acknowledgments = review["acknowledged"]
    if not isinstance(acknowledgments, list) or any(not isinstance(item, dict) or set(item) != {"observation_id", "observed_status"} for item in acknowledgments):
        errors.append("review acknowledgments malformed")
    elif len(acknowledgments) != len(required) or {item["observation_id"]: item["observed_status"] for item in acknowledgments} != required:
        errors.append("review does not exactly acknowledge current and parent observations")
    return errors


def without_elapsed(value):
    if isinstance(value, dict):
        return {key: without_elapsed(item) for key, item in value.items() if key != "elapsed_s"}
    if isinstance(value, list):
        return [without_elapsed(item) for item in value]
    return value


def diagnostic_links(node, diagnostic):
    """Only conservative public-source links supported by actual witness text."""
    task = node["task_id"]
    text = str(diagnostic.get("message", ""))
    threads = sorted({int(value) for value in re.findall(r"\bt(\d+)\b", text) if int(value) < 128})
    addresses = sorted(set(re.findall(r"0x[0-9a-fA-F]+", text)))
    pcs = sorted({int(value) for value in re.findall(r"\bpc[: ]+(\d+)\b", text)})
    supported = diagnostic.get("code") in ("DATA_RACE", "OUT_OF_BOUNDS", "UNINITIALIZED_READ")
    sites = sorted({event["source_site"] for event in accesses(node) if
                    supported and threads and addresses and event["thread_id"] in threads})
    fields = set()
    for site in sites:
        linked = list(TASKS[task]["parameters"])
        if task == "vector_tail" and site.endswith(("lane0", "lane1", "lane2")):
            linked.remove("last_offset")
        elif task == "parity_partition":
            linked = ["even_cut"] if site.endswith("even") else ["odd_mod", "odd_residue", "guard"]
        elif task == "paired_ownership" and site.endswith("first"):
            linked.remove("second_offset")
        fields.update(linked)
    return dict(schema="cakev.diverse-witness-links/v1", code=diagnostic.get("code"),
        mapping_level="conservative" if sites else "unmapped", source_sites=sites,
        parameters=[field for field in TASKS[task]["parameters"] if field in fields],
        witness=dict(thread_ids=threads, addresses=addresses, pcs=pcs),
        note="Possible public source sites for the actual reported threads; absolute addresses and PTX PCs are not mapped to source lines."
             if sites else "No supported thread-and-address witness can be linked to the public source.")


def audit_attempts(config, rows, attempts, errors):
    by_iteration = {row.get("iteration"): row for row in rows}
    evaluated, attempted, trajectory = {}, set(), []
    for index, attempt in enumerate(attempts):
        label = "attempt " + str(index)
        try:
            node, cid = attempt["diverse_repair"], attempt["candidate_id"]
            key = node_key(node)
            if key in attempted or attempt.get("attempt_index") != index:
                errors.append(label + ": duplicate node or nonconsecutive attempt index")
            attempted.add(key)
            candidate = dict(kernel=config["workload"], schedule=dict(threads=128, vector_width=1),
                             rewrites=[], diverse_repair=node)
            if candidate_identity(candidate, config["target"])[0] != cid:
                errors.append(label + ": candidate identity mismatch")
            parent = evaluated.get(attempt.get("parent_candidate_id"))
            if index == 0:
                if node != seed_node(config["task_id"]) or attempt.get("parent_candidate_id") is not None:
                    errors.append(label + ": wrong seed/parent")
            elif parent is None or not adjacent(parent["diverse_repair"], node):
                errors.append(label + ": parent is not previously fully evaluated and adjacent")
            expected = bounds_screen(parent["diverse_repair"] if parent else None, node)
            observed = attempt.get("precheck")
            if without_elapsed(observed) != expected:
                errors.append(label + ": bounds screen differs from independent finite address calculation")
            if not isinstance(observed, dict) or not finite((observed.get("candidate") or {}).get("elapsed_s")):
                errors.append(label + ": missing actual precheck elapsed time")
            if parent and (observed or {}).get("parent") != parent["precheck"]["candidate"]:
                errors.append(label + ": parent screen differs from cached original parent screen")
            status = attempt.get("status")
            row = by_iteration.get(attempt.get("full_evaluation_iteration"))
            result = "unknown"
            if expected["blocked"]:
                if status != "blocked" or attempt.get("full_evaluation_iteration") is not None:
                    errors.append(label + ": blocked candidate reached full evaluation")
                result = "precheck_blocked"
            elif status == "evaluated":
                if (row is None or row.get("candidate_id") != cid or row_node(row) != node or
                    (row.get("candidate") or {}).get("parent") != attempt.get("parent_candidate_id")):
                    errors.append(label + ": attempt/full evaluation provenance mismatch")
                else:
                    result = outcome(row)
                evaluated[cid] = attempt
            else:
                errors.append(label + ": unfinished or failed candidate attempt")
            if not finite(attempt.get("elapsed_s")) or seconds(attempt.get("started_utc"), attempt.get("finished_utc")) is None:
                errors.append(label + ": missing actual attempt timing")
            trajectory.append(dict(attempt_index=index, candidate_id=cid, node=node,
                parent_candidate_id=attempt.get("parent_candidate_id"), blocked=expected["blocked"],
                full_evaluation=status == "evaluated", full_evaluation_iteration=attempt.get("full_evaluation_iteration"),
                outcome=result, numeric_pass=(row.get("numeric") or {}).get("passed") if row else None,
                verdict=(row.get("verifier") or {}).get("verdict") if row else None))
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            errors.append(label + ": malformed attempt evidence: " + str(exc))
    if {attempt.get("full_evaluation_iteration") for attempt in attempts if attempt.get("status") == "evaluated"} != set(by_iteration):
        errors.append("full evaluation ledger contains orphan or missing attempt references")
    return trajectory


def expected_feedback(config, attempt, row):
    if row is None:
        candidate = dict(kernel=config["workload"], schedule=dict(threads=128, vector_width=1), rewrites=[],
                         diverse_repair=deepcopy(attempt["diverse_repair"]), parent=attempt["parent_candidate_id"],
                         rationale=attempt.get("rationale", ""))
        feedback = dict(iteration=None, candidate=candidate, candidate_id=attempt["candidate_id"], accepted=False,
                        stage="bounds_precheck", diagnostics=[], numeric=None, verifier=None, latency_us=None)
    else:
        verifier, view = row.get("verifier"), None
        if verifier:
            view = dict(gate="passed" if verifier.get("passed") is True else "rejected")
            if config["arm"] == "C":
                diagnostics = []
                for original in verifier.get("diagnostics", []):
                    item = {key: deepcopy(value) for key, value in original.items() if key not in ("hint", "hint_source", "source_mapping")}
                    item["source_mapping"] = diagnostic_links(row_node(row), item)
                    diagnostics.append(item)
                view.update(verdict=verifier.get("verdict"), diagnostics=diagnostics, mapping_policy="diverse_actual_witness_v1")
        feedback = dict(iteration=row.get("iteration"), candidate=deepcopy(row.get("candidate")),
            candidate_id=row.get("candidate_id"), accepted=admitted(row, config["arm"]), stage=row.get("stage"),
            diagnostics=[deepcopy(item) for item in (row.get("export") or {}).get("diagnostics", []) if item.get("severity") != "info"],
            numeric=deepcopy(row.get("numeric")), latency_us=None, verifier=view)
    feedback["precheck"] = expected_precheck_feedback(attempt["precheck"])
    feedback["observation"] = expected_observation(feedback, attempt["attempt_index"])
    return feedback


def validate_submission(config, arguments, prior, current, revision):
    if set(arguments) - {"diverse_repair", "parent_candidate_id", "rationale", "plan_id", "queue_updates", "review"}:
        return "unknown_submission_fields"
    if not short_text(arguments.get("rationale")):
        return "rationale_must_be_nonempty_at_most_240_chars"
    try:
        if node_key(arguments.get("diverse_repair"))[0] != config["task_id"]:
            raise ValueError("wrong task")
    except (TypeError, ValueError):
        return "invalid_diverse_repair"
    parent = next((attempt for attempt in prior if attempt["candidate_id"] == arguments.get("parent_candidate_id") and
                   attempt["status"] == "evaluated"), None)
    if not prior:
        if arguments.get("parent_candidate_id") is not None or arguments["diverse_repair"] != seed_node(config["task_id"]):
            return "prescribed_seed_required"
    elif parent is None or not adjacent(parent["diverse_repair"], arguments["diverse_repair"]):
        return "fully_evaluated_adjacent_parent_required"
    if config["loop"] == "simple" or not prior:
        if any(arguments.get(field) is not None for field in ("review", "queue_updates", "plan_id")):
            return "planning_fields_must_be_null"
    else:
        review = arguments.get("review")
        if not isinstance(review, dict) or set(review) != {"state_revision", "acknowledged", "decision", "reason"}:
            return "evidence_review_required"
        if (type(review["state_revision"]) is not int or review["state_revision"] != revision or
            review["decision"] not in ("continue", "backtrack", "switch") or not short_text(review["reason"])):
            return "stale_or_invalid_review"
        if review_errors(arguments, prior, current, revision, "v2"):
            return "review_must_match_latest_and_parent_observations"
    return None


def staged_plans(config, arguments, prior, plans, revision):
    result = deepcopy(plans)
    if config["loop"] == "simple" or not prior:
        return result, None
    selected_id, selected_node = arguments.get("plan_id"), arguments["diverse_repair"]
    if selected_id is not None:
        selected = next((plan for plan in result if plan["id"] == selected_id and plan["status"] == "pending"), None)
        if not selected or selected["diverse_repair"] != selected_node or selected["parent_candidate_id"] != arguments["parent_candidate_id"]:
            return None, "selected_plan_must_match_candidate_and_parent"
    updates = arguments.get("queue_updates")
    if updates is None:
        return result, None
    if not isinstance(updates, dict) or set(updates) != {"add", "discard"} or not all(isinstance(updates[key], list) for key in ("add", "discard")):
        return None, "invalid_queue_updates"
    discarded = updates["discard"]
    if any(not isinstance(item, str) for item in discarded) or len(set(discarded)) != len(discarded):
        return None, "invalid_discard_ids"
    for plan_id in discarded:
        plan = next((item for item in result if item["id"] == plan_id and item["status"] == "pending"), None)
        if plan is None or plan_id == selected_id:
            return None, "discard_requires_unselected_pending_plan"
        plan.update(status="discarded", updated_revision=revision + 1)
    observations = {attempt["feedback"]["observation"]["observation_id"] for attempt in prior}
    next_index = max([int(plan["id"].split("-")[1]) + 1 for plan in plans] + [0])
    for item in updates["add"]:
        if not isinstance(item, dict) or set(item) != {"parent_candidate_id", "diverse_repair", "hypothesis", "evidence_refs"} or not short_text(item["hypothesis"]):
            return None, "invalid_queued_hypothesis"
        refs = item["evidence_refs"]
        parent = next((attempt for attempt in prior if attempt["candidate_id"] == item["parent_candidate_id"] and attempt["status"] == "evaluated"), None)
        try:
            legal = parent is not None and adjacent(parent["diverse_repair"], item["diverse_repair"])
        except (TypeError, ValueError):
            legal = False
        if (not legal or not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs) or
            len(set(refs)) != len(refs) or not set(refs) <= observations):
            return None, "queued_plan_requires_evaluated_parent_and_public_evidence"
        if any(plan["status"] == "pending" and plan["diverse_repair"] == item["diverse_repair"] and
               plan["parent_candidate_id"] == item["parent_candidate_id"] for plan in result):
            return None, "duplicate_pending_plan"
        result.append(dict(id=f"plan-{next_index:03d}", parent_candidate_id=item["parent_candidate_id"],
            diverse_repair=deepcopy(item["diverse_repair"]), hypothesis=item["hypothesis"], evidence_refs=list(refs),
            status="pending", created_revision=revision + 1, updated_revision=revision + 1))
        next_index += 1
    if sum(plan["status"] == "pending" and plan["diverse_repair"] != selected_node for plan in result) > 8:
        return None, "pending_queue_limit_8"
    return result, None


def audit_feedback_and_state(config, rows, attempts, calls, selection, errors, durable_state=None):
    trajectory = audit_attempts(config, rows, attempts, errors)
    row_by_id = {row["candidate_id"]: row for row in rows}
    for attempt in attempts:
        row = row_by_id.get(attempt["candidate_id"])
        expected = expected_feedback(config, attempt, row)
        if attempt.get("feedback") != expected:
            errors.append(f"attempt {attempt['attempt_index']}: public feedback is not independently reconstructed actual evidence")
        if row is not None and row.get("feedback") != expected:
            errors.append(f"candidate {row['candidate_id']}: saved public feedback mismatch")
    prior, current, plans, revision, completed = [], None, [], 0, False
    selected_id, selected_reason, exhaustion_valid = None, None, False
    tool_charges = full_charges = precheck_charges = cache_hits = 0
    first_response_times = {}
    behaviors = dict(successful_submissions=0, invalid_submissions=0, plans_added=0, plans_attempted=0,
                     plans_discarded=0, review_decisions={"continue": 0, "backtrack": 0, "switch": 0})
    started = (durable_state or {}).get("started_utc")
    budget_keys = {"budget_left", "candidate_attempts", "tool_calls_left", "completed_candidates", "full_evaluations",
                   "prechecks", "time_remaining_s", "completed"}
    for call in calls:
        label = "tool " + str(call.get("sequence"))
        name, arguments, response = call.get("name"), call.get("arguments") or {}, call.get("response")
        before_plans, previous_id = deepcopy(plans), (current or {}).get("observation_id")
        tool_charges += call.get("budget_charged") is True
        full_charges += call.get("full_evaluation_charged") is True
        precheck_charges += call.get("precheck_charged") is True
        if not isinstance(response, dict):
            errors.append(label + ": missing durable response")
            continue
        base = {key: value for key, value in response.items() if key not in budget_keys | {"state_delta"}}
        should_attempt = should_full = should_precheck = should_cache = False
        expected_base = None
        elapsed_start, elapsed_end = seconds(started, call.get("started_utc")), seconds(started, call.get("finished_utc"))
        time_left = response.get("time_remaining_s")
        if not finite(time_left) or time_left > 900:
            errors.append(label + ": invalid remaining timeout")
        elif elapsed_start is not None and elapsed_end is not None:
            if not max(0, 900 - elapsed_end) - 0.02 <= time_left <= max(0, 900 - elapsed_start) + 0.02:
                errors.append(label + ": remaining timeout disagrees with durable timestamps")
        if not call.get("budget_charged") and name != "finish":
            expected_base = dict(error="tool_budget_exhausted")
        elif name != "finish" and base.get("error") == "time_budget_exhausted" and time_left == 0:
            expected_base = dict(error="time_budget_exhausted")
        elif name == "describe_task":
            forbidden = {"preflight", "preflight_path", "shortest_repair_edits", "correct_nodes", "ground_truth_correct"}
            if set(base) & forbidden:
                errors.append(label + ": private preflight/labels exposed in task")
        elif name == "list_candidates":
            expected_base = dict(candidates=[attempt["feedback"] for attempt in prior if attempt["status"] == "evaluated"],
                                 attempts=[attempt["feedback"] for attempt in prior])
            if config["loop"] == "v2":
                expected_base["plans"] = deepcopy(plans)
        elif name == "finish":
            requested = arguments.get("candidate_id")
            if completed:
                expected_base = (dict(error="run_completed", selected=selected_id) if requested != selected_id else
                    dict(selected=selected_id, outcome="selected" if selected_id else "no_accepted_candidate", stop_reason=selected_reason))
            elif requested is not None:
                expected_base = dict(error="no_verified_candidate")
            else:
                reason = ("attempt_budget_exhausted" if len(prior) == 5 else "tool_budget_exhausted" if tool_charges == 24 else
                          "time_budget_exhausted" if time_left == 0 else None)
                if reason:
                    completed, selected_reason, exhaustion_valid = True, reason, True
                    expected_base = dict(selected=None, outcome="no_accepted_candidate", stop_reason=reason)
                else:
                    expected_base = dict(error="budget_remaining_run_incomplete")
        elif name == "submit_candidate":
            if completed:
                expected_base = dict(error="run_completed", selected=selected_id)
            else:
                failure = validate_submission(config, arguments, prior, current, revision)
                staged = None
                if failure is None:
                    staged, failure = staged_plans(config, arguments, prior, plans, revision)
                if failure:
                    expected_base = dict(error=failure)
                    behaviors["invalid_submissions"] += 1
                else:
                    node = arguments["diverse_repair"]
                    old = next((attempt for attempt in prior if attempt["diverse_repair"] == node), None)
                    if old is None and len(prior) == 5:
                        expected_base = dict(error="candidate_budget_exhausted")
                    else:
                        attempt = old or next((item for item in attempts if item["diverse_repair"] == node), None)
                        if attempt is None:
                            errors.append(label + ": valid chosen candidate has no attempt record")
                            continue
                        if old:
                            should_cache = True
                            cache_hits += 1
                        else:
                            should_attempt = should_precheck = True
                            should_full = not attempt["precheck"]["blocked"]
                            if attempt["attempt_index"] != len(prior) or attempt["parent_candidate_id"] != arguments.get("parent_candidate_id") or attempt.get("rationale") != arguments.get("rationale"):
                                errors.append(label + ": first attempt provenance/order/rationale mismatch")
                            prior.append(attempt)
                            first_response_times[attempt["candidate_id"]] = call.get("finished_utc")
                        plans = staged
                        behaviors["plans_added"] += len(plans) - len(before_plans)
                        for plan in plans:
                            if plan["status"] == "pending" and plan["diverse_repair"] == node:
                                plan.update(status="attempted", updated_revision=revision + 1, attempt_index=attempt["attempt_index"])
                                behaviors["plans_attempted"] += 1
                        behaviors["plans_discarded"] += sum(plan["status"] == "discarded" for plan in plans) - sum(plan["status"] == "discarded" for plan in before_plans)
                        revision += 1
                        current = attempt["feedback"]["observation"]
                        expected_base = deepcopy(attempt["feedback"])
                        behaviors["successful_submissions"] += 1
                        review = arguments.get("review")
                        if review:
                            behaviors["review_decisions"][review["decision"]] += 1
                        row = row_by_id.get(attempt["candidate_id"])
                        if row is not None and admitted(row, config["arm"]):
                            completed, selected_id, selected_reason = True, row["candidate_id"], "first_verified_repair"
                            expected_base.update(selected=selected_id, outcome="selected")
        else:
            expected_base = dict(error="unknown_tool")
            errors.append(label + ": unknown MCP tool")
        for field, expected in (("candidate_budget_charged", should_attempt), ("precheck_charged", should_precheck),
                                 ("full_evaluation_charged", should_full), ("cache_hit", should_cache)):
            if call.get(field) is not expected:
                errors.append(label + ": incorrect " + field)
        if expected_base is not None and base != expected_base:
            errors.append(label + ": public response differs from independently reconstructed operation")
        budget = dict(budget_left=5 - len(prior), candidate_attempts=len(prior), tool_calls_left=max(0, 24 - tool_charges),
            completed_candidates=sum(attempt["status"] == "evaluated" for attempt in prior), full_evaluations=full_charges,
            prechecks=precheck_charges, completed=completed)
        if any(response.get(key) != value for key, value in budget.items()):
            errors.append(label + ": public budgets/completion differ from charged history")
        if config["loop"] == "v2":
            if response.get("state_delta") != expected_state_delta(revision, current, previous_id, before_plans, plans):
                errors.append(label + ": state delta differs from public observations and queue history")
        elif "state_delta" in response or "plans" in base:
            errors.append(label + ": simple loop received v2 state/queue")
    if len(prior) != len(attempts):
        errors.append("attempt ledger includes attempts not returned by successful submissions")
    if durable_state:
        expected_state = dict(schema="cakev.diverse-durable/v1", started_utc=started, revision=revision,
            current_observation_id=(current or {}).get("observation_id"), plans=plans,
            next_plan_index=max([int(plan["id"].split("-")[1]) + 1 for plan in plans] + [0]))
        if durable_state != expected_state:
            errors.append("durable state differs from independently replayed public history")
    if selection and (selection.get("candidate_id") != selected_id or selection.get("stop_reason") != selected_reason or not completed):
        errors.append("selection differs from reconstructed early-stop/exhaustion event")
    first = next((step for step in trajectory if step["outcome"] == "correct"), None)
    first_time = first_response_times.get(first["candidate_id"]) if first else None
    seed_time = first_response_times.get(attempts[0]["candidate_id"]) if attempts else None
    return dict(trajectory=trajectory, exhaustion_valid=exhaustion_valid,
        prechecks=precheck_charges, blocked_attempts=sum(attempt.get("status") == "blocked" for attempt in attempts),
        cache_hits=cache_hits, precheck_wall_s=sum((attempt.get("precheck", {}).get("candidate") or {}).get("elapsed_s", 0) for attempt in attempts),
        full_evaluation_wall_s=sum(attempt.get("evaluation_elapsed_s") or 0 for attempt in attempts),
        feedback_to_repair_s=seconds(seed_time, first_time) if first else None, behavior=behaviors)
