"""Independent replay of public feedback, charged source work and plan menus.

Expected addresses come from tools.exec_evidence, not the running controller or
its event provider. Source rendering is used only to bind a source hash. No GPU,
model, production controller, planner, extract_witness or replay_witness call is
made to fabricate an expected result. Timing fields remain observed quantities.
"""
from copy import deepcopy
from datetime import datetime
import ast
import json
import math
from pathlib import Path

from tools.exec_evidence import (TASKS, accesses, adjacent, all_nodes, bounds_result,
    bounds_screen, candidate_identity, hash_json, node_key, public_domain, seed_node)
from tools.audit_executable_diagnostics import parse_diagnostic


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def without_elapsed(value):
    if isinstance(value, dict):
        return {k: without_elapsed(v) for k, v in value.items() if k != "elapsed_s"}
    if isinstance(value, list):
        return [without_elapsed(v) for v in value]
    return value


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def source_events(node):
    events = []
    for access in accesses(node):
        event = {k: deepcopy(access[k]) for k in ("source_site", "instance", "thread_id", "buffer", "access_kind")}
        event.update(relative_index=access["index"], width_bytes=4)
        event["event_id"] = hash_json([event[k] for k in ("source_site", "instance", "thread_id", "buffer", "access_kind")])
        events.append(event)
    return events


def source_hash(node):
    source = public_domain().render_store(node, TASKS[node["task_id"]]["workload"].removeprefix("f32_"))
    return hash_json(dict(schema="cakev.exec-repair/v1", source=source,
        launch=dict(threads=128, vector_width=1, ctas=1),
        buffer_lengths=dict(X=127, Y=127, Out=127), dtype="f32", buffers_disjoint=True))


def contract():
    return dict(buffer_lengths=dict(X=127, Y=127, Out=127), thread_count=128,
                dtype="fp32", synchronization_free=True, buffers_disjoint=True)


def expected_extract(node, diagnostic):
    """Independent scalar event matching for an actual recorded diagnostic."""
    parsed = parse_diagnostic(diagnostic)
    cost = dict(candidate_checks=0, events_enumerated=0, event_tests=0, pair_tests=0)
    code, message = diagnostic.get("code"), diagnostic.get("message")
    result = dict(schema="cakev.executable-witness/v1", kind=code, confidence="unknown", reason=None,
        source_family=None, provider_version=None, source_hash=None, source_contract=None, events=[],
        diagnostic=dict(code=code, message=message), endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(reason, matched=()):
        result.update(reason=reason, events=list(matched))
        if matched:
            result["confidence"] = "source_reconstructed"
        result["witness_id"] = hash_json(result)
        return result

    if code not in ("DATA_RACE", "OUT_OF_BOUNDS") or not isinstance(message, str):
        return finish("unsupported_diagnostic")
    if parsed is None:
        return finish("unrecognized_or_incomplete_event_identity")
    events = source_events(node)
    cost.update(candidate_checks=1, events_enumerated=len(events))
    result.update(source_family="cakev.exec-repair/v1:" + node["task_id"],
                  provider_version="cakev.exec-source-events/v1", source_hash=source_hash(node), source_contract=contract())
    if code == "DATA_RACE":
        (t1, k1), (t2, k2) = parsed["actors"]
        if t1 == t2:
            return finish("same_thread_is_not_an_interthread_race")
        first = [e for e in events if (e["thread_id"], e["access_kind"]) == (t1, k1)]
        second = [e for e in events if (e["thread_id"], e["access_kind"]) == (t2, k2)]
        cost["event_tests"] = len(events)
        if any(not 0 <= e["relative_index"] < 127 for e in first + second):
            return finish("reported_threads_have_unresolved_out_of_bounds_events")
        pairs = [(a, b) for a in first for b in second if a["buffer"] == b["buffer"]
                 and a["relative_index"] == b["relative_index"] and "write" in (a["access_kind"], b["access_kind"])]
        cost["pair_tests"] = len(first) * len(second)
        if len(pairs) != 1:
            return finish("ambiguous_source_conflict" if pairs else "no_legal_source_conflict")
        return finish("unique_legal_conflict_for_reported_threads_not_exact_ptx_mapping", pairs[0])
    if parsed["width"] != 4:
        return finish("unsupported_access_width")
    cost["event_tests"] = len(events)
    matches = [e for e in events if e["thread_id"] == parsed["thread"]
               and (parsed["access_kind"] == "access" or parsed["access_kind"] == e["access_kind"])
               and not 0 <= e["relative_index"] < 127]
    if len(matches) != 1:
        return finish("ambiguous_out_of_bounds_event" if matches else "no_out_of_bounds_source_event")
    return finish("unique_out_of_bounds_event_not_exact_ptx_mapping", matches)


def expected_replay(witness, node):
    cost = dict(candidate_checks=1, events_enumerated=0, event_tests=0, pair_tests=0)
    result = dict(schema="cakev.witness-replay/v1", status="unknown", reason=None,
        witness_id=witness["witness_id"], origin_source_hash=None, candidate_source_hash=None, events=[],
        endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(status, reason):
        result.update(status=status, reason=reason)
        return result

    if witness["confidence"] != "source_reconstructed":
        cost["candidate_checks"] = 0
        return finish("unknown", "witness_not_uniquely_mapped")
    events = source_events(node)
    cost["events_enumerated"] = len(events)
    result.update(origin_source_hash=witness["source_hash"], candidate_source_hash=source_hash(node))
    if witness["source_family"] != "cakev.exec-repair/v1:" + node["task_id"]:
        return finish("unknown", "incompatible_source_family_or_provider")
    indexed = {e["event_id"]: e for e in events}
    current = [indexed.get(e["event_id"]) for e in witness["events"]]
    result["events"] = current
    cost["event_tests"] = len(current)
    if any(e is None for e in current):
        return finish("cleared", "historical_event_disabled_in_complete_source_model")
    outside = [not 0 <= e["relative_index"] < 127 for e in current]
    if witness["kind"] == "OUT_OF_BOUNDS":
        persists = outside[0]
    elif any(outside):
        return finish("unknown", "historical_race_event_now_out_of_bounds")
    else:
        a, b = current
        cost["pair_tests"] = 1
        persists = a["thread_id"] != b["thread_id"] and a["buffer"] == b["buffer"] and a["relative_index"] == b["relative_index"] and "write" in (a["access_kind"], b["access_kind"])
    return finish("persists" if persists else "cleared", "historical_fault_reproduced" if persists else "historical_fault_not_reproduced")


class Limit(Exception):
    pass


class InspectionAudit:
    """Consume the actual work ledger as independently requested work occurs."""
    def __init__(self, ledger, check):
        self.ledger, self.check, self.position, self.cache = ledger, check, 0, {}

    def run(self, kind, node, extra, expected, reserved=0):
        key = hash_json(dict(kind=kind, candidate=node, extra=extra))[:16]
        if key in self.cache:
            self.cache[key]["cache_hits"] += 1
            return deepcopy(self.cache[key]["result"])
        charged = sum(i.get("reserved_replays", 0) for i in self.ledger[:self.position])
        if self.position >= 64 or charged + reserved > 128:
            raise Limit()
        if self.position >= len(self.ledger):
            raise ValueError("missing charged source inspection")
        actual = self.ledger[self.position]
        for field, value in dict(sequence=self.position, kind=kind, key=key, candidate=node,
                                 extra=extra, status="completed", reserved_replays=reserved).items():
            self.check(actual.get(field) == value, "inspection %d %s mismatch" % (self.position, field))
        self.check(finite(actual.get("elapsed_s")), "invalid inspection elapsed time")
        self.check(without_elapsed(actual.get("result")) == without_elapsed(expected()), "inspection result differs from independent source calculation")
        self.position += 1
        # Actual nondeterministic timing is retained, after semantic comparison.
        self.cache[key] = dict(result=deepcopy(actual["result"]), cache_hits=0)
        return deepcopy(actual["result"])

    def bounds(self, node):
        return self.run("bounds", node, None, lambda: bounds_result(node))

    def edge(self, parent, child):
        self.bounds(parent)
        self.bounds(child)
        expected = bounds_screen(parent, child)
        return {k: v for k, v in expected.items() if k != "seed_bypass"}

    def extract(self, node, diagnostic):
        return self.run("witness_extract", node, diagnostic, lambda: expected_extract(node, diagnostic))

    def witnesses(self, node, witnesses):
        if not witnesses:
            return dict(status="no_witness", replay_count=0, results=[])
        ordered = sorted(deepcopy(witnesses), key=canonical)
        def expected():
            results = [expected_replay(w, node) for w in ordered]
            states = {r["status"] for r in results}
            return dict(status="persists" if "persists" in states else "unknown" if "unknown" in states else "cleared",
                        replay_count=len(results), results=results)
        return self.run("witness_set", node, ordered, expected, len(ordered))

    def resources(self):
        done = self.ledger[:self.position]
        charged = sum(x.get("reserved_replays", 0) for x in done)
        return dict(source_inspections=self.position, bounds_inspections=sum(x["kind"] == "bounds" for x in done),
            witness_candidate_inspections=sum(x["kind"] == "witness_set" for x in done),
            witness_extractions=sum(x["kind"] == "witness_extract" for x in done),
            witness_replays=sum((x.get("result") or {}).get("replay_count", 0) for x in done),
            witness_replays_charged=charged, inspection_cache_hits=sum(x["cache_hits"] for x in self.cache.values()),
            inspection_elapsed_s=sum(x["elapsed_s"] for x in done),
            inspections_remaining=max(0, 64-self.position), witness_replays_remaining=max(0, 128-charged))


INTERPRETATION = ("Possible repair means no replayed witness persists, not verified correctness. "
                 "Prefix plans may still fail; evaluate each step before using it as a parent.")
FALLBACK = ("You may submit any legal one/two-edit sequence directly. An unchecked plan has no negative semantic result. "
            "Its selected steps still require bounds checking within the remaining inspection budget before GPU evaluation.")


def expected_menu(parent, remaining, witnesses, inspector):
    nodes = all_nodes(parent["task_id"])
    paths = []
    if remaining:
        for child in nodes:
            if not adjacent(parent, child):
                continue
            paths.append([child])
            if remaining > 1:
                paths.extend([child, end] for end in nodes if adjacent(child, end) and end != parent)
    goals, prefixes, blocked, unchecked, endpoints = [], [], [], [], {}
    for path in paths:
        edits, previous, edges = [], parent, []
        try:
            for node in path:
                field, = [f for f in node["params"] if node["params"][f] != previous["params"][f]]
                edits.append(dict(field=field, value=node["params"][field]))
                edge = inspector.edge(previous, node)
                edges.append(edge)
                previous = node
                if edge["blocked"]:
                    break
            plan = dict(plan_id=hash_json(dict(parent=parent, steps=path))[:16], edits=edits,
                        candidates=path, parent=parent, length=len(path))
            if any(e["blocked"] for e in edges):
                blocked.append(dict(plan_id=plan["plan_id"], edits=edits, reason="new_bounds_violation"))
                continue
            state = inspector.witnesses(path[-1], witnesses)["status"]
            plan["witness_status"] = state
            endpoints[node_key(path[-1])] = dict(candidate=path[-1], witness_status=state,
                repair_goal_eligible=state != "persists", prefix_eligible=remaining > len(path))
            if state == "persists":
                plan["purpose"] = "intermediate_prefix"
                if remaining > len(path):
                    prefixes.append(plan)
            else:
                plan["purpose"] = "possible_repair"
                goals.append(plan)
        except Limit:
            unchecked.append(dict(candidates=path, reason="inspection_budget_exhausted"))
    order = lambda p: (p["length"], p["plan_id"])
    return dict(schema="cakev.repair-plans/v1", parent=parent, remaining_attempts=remaining,
        repair_plans=sorted(goals, key=order), prefix_plans=sorted(prefixes, key=order),
        bounds_blocked_plans=blocked, unchecked_plans=unchecked, inspected_endpoints=list(endpoints.values()),
        counts=dict(generated_paths=len(paths), repair_plans=len(goals), prefix_plans=len(prefixes),
            bounds_blocked_paths=len(blocked), unchecked_paths=len(unchecked), endpoint_candidates=len(endpoints),
            witness_excluded_endpoints=sum(not e["repair_goal_eligible"] for e in endpoints.values())),
        resources=inspector.resources(), interpretation=INTERPRETATION)


def public_menu(menu):
    compact = lambda p: {k: p[k] for k in ("plan_id", "edits", "length", "purpose", "witness_status")}
    return dict(schema=menu["schema"], repair_plans=[compact(p) for p in menu["repair_plans"]],
        prefix_plans=[compact(p) for p in menu["prefix_plans"]], counts=menu["counts"], resources=menu["resources"],
        interpretation=INTERPRETATION, unchecked_count=len(menu["unchecked_plans"]), fallback=FALLBACK)


def public_selection(selection):
    if selection is None:
        return None
    return {k: selection[k] for k in ("candidate_id", "selected_iteration", "outcome", "stop_reason", "completed", "selected_utc") if k in selection}


def verified(row):
    return row.get("accepted") is True and (row.get("numeric") or {}).get("passed") is True and (row.get("verifier") or {}).get("verdict") == "equivalent"


def public_row(row, condition, precheck):
    feedback = {k: deepcopy(row[k]) for k in ("iteration", "candidate", "candidate_id", "accepted", "stage", "numeric")}
    feedback.update(diagnostics=[d for d in row.get("export", {}).get("diagnostics", []) if d.get("severity") != "info"],
                    latency_us=None, status="evaluated", precheck=precheck, verifier=None)
    verifier = row.get("verifier")
    if verifier is not None:
        feedback["verifier"] = dict(gate="passed" if verified(row) else "rejected")
        if condition != "B":
            feedback["verifier"].update(verdict=verifier["verdict"], diagnostics=[
                {k: deepcopy(v) for k, v in diag.items() if k not in ("hint", "hint_source", "source_mapping")}
                for diag in verifier.get("diagnostics", [])])
    return feedback


def task_instructions(condition):
    # COMMON is the frozen, public protocol text, not a runtime decision or an
    # oracle. Read that literal without importing/calling the production server.
    source = Path(__file__).resolve().parents[1] / "cakev" / "exec_server.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "COMMON" for t in n.targets))
    result = ast.literal_eval(assignment.value)
    if condition == "B":
        return result + " Verifier feedback is gate passed/rejected only; rejection does not measure partial progress."
    result += " Verifier feedback includes actual verdict and diagnostic text. Numeric/compiler/bounds evidence is shared."
    if condition == "C_exec":
        result += (" A unique supported source witness is retained automatically. Planner repair goals exclude "
                   "endpoints where that witness is actually replayed and persists; intermediate-prefix plans "
                   "remain selectable when budget remains. Unknown or ambiguous mapping never excludes a goal. "
                   "Choose a short sequence that respects dependent edits; do not infer total correctness from "
                   "clearing one witness. plan_candidates applies the accumulated executable evidence.")
    return result


def audit_state(config, rows, attempts, calls, checkpoint, errors):
    """Reconstruct a run from raw ledgers; append readable errors in place."""
    def check(value, message):
        if not value:
            errors.append("exec state: " + message)
    condition, task = config["condition"], config["task_id"]
    inspector = InspectionAudit(checkpoint.get("inspections", []), check)
    evaluated, seen_attempts, known, extractions, requests, trajectory = {}, [], [], [], [], []
    selected = None
    final_selection = checkpoint.get("selection")
    started = datetime.fromisoformat(checkpoint["started_utc"])
    now_elapsed = 0.0
    consumed_rows = 0
    current_call = None
    observed_backtracks = two_step_calls = 0

    def exhaustion(call_count):
        resources = inspector.resources()
        return ("attempt_budget_exhausted" if len(seen_attempts) >= 5 else
                "tool_budget_exhausted" if call_count >= 24 else
                "time_budget_exhausted" if now_elapsed >= 900 else
                "source_inspection_budget_exhausted" if resources["inspections_remaining"] == 0 else
                "witness_replay_budget_exhausted" if resources["witness_replays_remaining"] == 0 else None)

    def attempt(node, parent_id, rationale, step):
        nonlocal selected, consumed_rows, observed_backtracks, now_elapsed
        candidate = dict(kernel=TASKS[task]["workload"], schedule=dict(threads=128, vector_width=1),
                         rewrites=[], exec_repair=node, parent=parent_id, rationale=rationale)
        cid = candidate_identity(candidate, config["target"])
        if cid in evaluated:
            current_call["cache_hits"] += 1
            return dict(evaluated[cid]["feedback"], status="cached_evaluation")
        old = next((a for a in seen_attempts if a["candidate_id"] == cid and a["parent_candidate_id"] == parent_id and a["status"] == "blocked"), None)
        if old:
            current_call["cache_hits"] += 1
            return dict(old["feedback"], status="cached_blocked_edge")
        if len(seen_attempts) >= 5 or now_elapsed >= 900:
            return dict(status="budget_exhausted")
        index = len(seen_attempts)
        if index >= len(attempts):
            raise ValueError("missing charged candidate attempt")
        actual = attempts[index]
        current_call["attempt_indices"].append(index)
        for key, expected in dict(attempt_index=index, candidate_id=cid, exec_repair=node,
            parent_candidate_id=parent_id, rationale=rationale, call_sequence=current_call["sequence"], plan_step=step).items():
            check(actual.get(key) == expected, "attempt %d %s mismatch" % (index, key))
        parent = evaluated.get(parent_id)
        if parent and evaluated and parent_id != list(evaluated)[-1]:
            observed_backtracks += 1
        precheck = None
        try:
            if parent is None:
                inspector.bounds(node)
                precheck = bounds_screen(None, node)
            else:
                precheck = inspector.edge(parent["candidate"]["exec_repair"], node)
                precheck["seed_bypass"] = False
            check(actual.get("precheck") == precheck, "attempt precheck differs from parent-specific source bounds")
            if precheck["blocked"]:
                status = "blocked"
                feedback = dict(candidate_id=cid, candidate=node, status=status, accepted=False,
                                numeric=None, verifier=None, precheck=precheck)
                check(actual.get("full_evaluation_charged") is False, "blocked candidate charged as GPU evaluation")
            else:
                status = "evaluated"
                if consumed_rows >= len(rows):
                    raise ValueError("missing actual full evaluation")
                row = rows[consumed_rows]
                check(row["candidate_id"] == cid and row["candidate"] == candidate, "actual row differs from sequential selected edit")
                check(row["iteration"] == consumed_rows, "full evaluation iteration mismatch")
                check(actual.get("full_evaluation_charged") is True, "GPU evaluation not charged")
                consumed_rows += 1
                feedback = public_row(row, condition, precheck)
                if verified(row):
                    selected = final_selection
                elif condition == "C_exec":
                    additions = []
                    for diagnostic in (feedback.get("verifier") or {}).get("diagnostics", []):
                        try:
                            witness = inspector.extract(node, diagnostic)
                        except Limit:
                            additions.append(dict(confidence="unknown", reason="inspection_budget_exhausted"))
                            break
                        extractions.append(dict(candidate_id=cid, witness=witness))
                        additions.append({k: witness[k] for k in ("witness_id", "confidence", "reason")})
                        def semantic(w):
                            return canonical(dict(kind=w["kind"], family=w["source_family"], provider=w["provider_version"],
                                contract=w["source_contract"], ids=sorted(e["event_id"] for e in w["events"])))
                        if witness["confidence"] == "source_reconstructed" and semantic(witness) not in {semantic(w) for w in known}:
                            known.append(witness)
                    feedback["executable_evidence"] = additions
                check(row.get("feedback") == feedback, "row public feedback is not actual condition-specific evidence")
                evaluated[cid] = dict(row, feedback=feedback)
        except Limit:
            status = "inspection_exhausted"
            feedback = dict(candidate_id=cid, status=status, accepted=False, numeric=None, verifier=None,
                            error="source_inspection_budget_exhausted")
            check(actual.get("full_evaluation_charged") is False, "inspection-exhausted attempt entered GPU")
        check(actual.get("status") == status and actual.get("feedback") == feedback, "attempt status/public feedback mismatch")
        seen_attempts.append(dict(actual, status=status, feedback=feedback))
        now_elapsed = max(now_elapsed, (datetime.fromisoformat(actual["finished_utc"])-started).total_seconds())
        trajectory.append(dict(attempt_index=index, candidate_id=cid, parent_candidate_id=parent_id,
            node=node, status=status, accepted=feedback.get("accepted"), call_sequence=current_call["sequence"], plan_step=step,
            actual_public_verifier=feedback.get("verifier"), executable_evidence=feedback.get("executable_evidence", [])))
        return feedback

    for call_index, call in enumerate(calls):
        now_elapsed = max(0.0, (datetime.fromisoformat(call["started_utc"])-started).total_seconds())
        current_call = dict(sequence=call_index, attempt_indices=[], cache_hits=0)
        arguments, name = call.get("arguments", {}), call.get("name")
        charged = call_index < 24
        check(call.get("budget_charged") is charged, "tool charge mismatch")
        if call.get("status") != "completed":
            check(False, "incomplete/error tool call cannot be a valid completed session")
            continue
        if name != "finish" and (not charged or now_elapsed >= 900):
            expected = dict(error="tool_or_time_budget_exhausted")
        elif name == "describe_task":
            expected = deepcopy(call["response"])
            expected.pop("budget", None)
            check(set(expected) == {"profile", "condition", "target", "task", "starting_candidate", "limits", "instructions"}, "unexpected public task fields")
            check(expected.get("profile") == "exec_repair" and expected.get("condition") == condition, "public task condition mismatch")
            check(expected.get("target") == config["target"], "public hardware target mismatch")
            check(expected.get("task") == public_domain().public_task(task), "public source contract changed")
            check(expected.get("starting_candidate") == seed_node(task), "public seed mismatch")
            check(expected.get("limits") == dict(candidate_attempts=5, tool_calls=24, source_inspections=64, witness_replays=128, timeout_s=900), "public limits mismatch")
            check(expected.get("instructions") == task_instructions(condition), "public instructions differ from the frozen condition")
        elif name == "list_candidates":
            expected = dict(attempts=[a["feedback"] for a in seen_attempts], witnesses=known)
        elif name == "finish":
            cid = arguments.get("candidate_id")
            if selected:
                expected = public_selection(selected) if cid == selected["candidate_id"] else dict(error="selection_already_committed", selection=public_selection(selected))
            else:
                reason = exhaustion(min(call_index+1, 24))
                if cid is not None or reason is None:
                    expected = dict(error="no_verified_repair_or_budget_still_available")
                else:
                    selected = final_selection
                    check(selected is not None and selected.get("candidate_id") is None and selected.get("stop_reason") == reason, "null selection lacks correct exhausted resource")
                    expected = public_selection(selected)
        elif selected:
            expected = dict(error="run_completed", selection=public_selection(selected))
        elif name == "plan_candidates":
            parent = evaluated.get(arguments.get("parent_candidate_id"))
            if parent is None:
                expected = dict(error="fully_evaluated_parent_required")
            else:
                menu = expected_menu(parent["candidate"]["exec_repair"], max(0, 5-len(seen_attempts)), known, inspector)
                requests.append(dict(call_sequence=call_index, parent_candidate_id=parent["candidate_id"],
                                     witness_ids=[w["witness_id"] for w in known], menu=menu))
                expected = public_menu(menu)
        elif name != "execute_plan":
            expected = dict(error="unknown_tool")
        else:
            edits, rationale = arguments.get("edits"), arguments.get("rationale")
            parent_id = arguments.get("parent_candidate_id")
            parent = evaluated.get(parent_id)
            expected, nodes = None, []
            if not isinstance(rationale, str) or not 1 <= len(rationale.strip()) <= 240:
                expected = dict(error="rationale_requires_1_to_240_characters")
            elif not seen_attempts:
                if parent_id is not None or edits != []:
                    expected = dict(error="seed_requires_null_parent_and_empty_edits")
                else:
                    nodes = [seed_node(task)]
            elif parent is None or not isinstance(edits, list) or not 1 <= len(edits) <= 2:
                expected = dict(error="evaluated_parent_and_one_or_two_edits_required")
            else:
                current = parent["candidate"]["exec_repair"]
                for edit in edits:
                    if not isinstance(edit, dict) or set(edit) != {"field", "value"} or edit["field"] not in current["params"]:
                        expected = dict(error="invalid_edit")
                        break
                    child = deepcopy(current)
                    child["params"][edit["field"]] = edit["value"]
                    try:
                        node_key(child)
                    except (ValueError, TypeError):
                        expected = dict(error="invalid_edit_value")
                        break
                    if not adjacent(current, child):
                        expected = dict(error="each_step_must_change_one_field")
                        break
                    nodes.append(child)
                    current = child
            if expected is None:
                two_step_calls += len(nodes) == 2
                results = []
                for step, node in enumerate(nodes):
                    feedback = attempt(node, parent_id, rationale, step)
                    results.append(feedback)
                    if feedback.get("accepted") is True or feedback.get("status") not in ("evaluated", "cached_evaluation"):
                        break
                    parent_id = feedback["candidate_id"]
                expected = dict(steps=results, selection=public_selection(selected))
        check(call.get("attempt_indices") == current_call["attempt_indices"], "call charged-attempt indices differ")
        check(call.get("cache_hits") == current_call["cache_hits"], "candidate/edge cache-hit count differs")
        actual_response = deepcopy(call.get("response") or {})
        budget = actual_response.pop("budget", {})
        check(actual_response == expected, "call %d %s public response mismatch" % (call_index, name))
        expected_budget = dict(attempts_used=len(seen_attempts), attempts_remaining=max(0, 5-len(seen_attempts)),
            full_evaluations=consumed_rows, tool_calls_used=min(call_index+1, 24), tool_calls_remaining=max(0, 24-call_index-1),
            completed=selected is not None, **inspector.resources())
        check(set(budget) == set(expected_budget) | {"time_remaining_s"}, "unexpected budget fields")
        check({k: v for k, v in budget.items() if k != "time_remaining_s"} == expected_budget, "reported budget differs from raw charged work")
        finished_elapsed = max(0.0, (datetime.fromisoformat(call["finished_utc"])-started).total_seconds())
        check(finite(budget.get("time_remaining_s")) and abs(budget["time_remaining_s"]-max(0, 900-finished_elapsed)) <= .1,
              "time budget inconsistent with persisted UTC timestamps")
        now_elapsed = finished_elapsed
    check(len(seen_attempts) == len(attempts) and consumed_rows == len(rows), "unaccounted selected attempts or GPU evaluations")
    check(inspector.position == len(inspector.ledger), "unaccounted/free source inspections")
    check(inspector.cache == checkpoint.get("inspection_cache"), "inspection cache content or cache hits differ")
    check(known == checkpoint.get("witnesses") and extractions == checkpoint.get("witness_extractions"), "witness origin, extraction or semantic dedup differs")
    check(requests == checkpoint.get("plan_requests"), "private plan ledger differs from independently reconstructed menus")
    check(checkpoint.get("pending_source_analysis") is None, "interrupted source analysis cannot be considered complete")
    return dict(exhaustion_valid=bool(selected and selected.get("candidate_id") is None and
        selected.get("stop_reason") == exhaustion(min(len(calls), 24))), trajectory=trajectory,
        resources=inspector.resources(), behavior=dict(plan_requests=len(requests), two_step_calls=two_step_calls,
            observed_backtracking_attempts=observed_backtracks, retained_executable_witnesses=len(known),
            witness_extraction_attempts=len(extractions), uniquely_mapped_extractions=sum(x["witness"]["confidence"] == "source_reconstructed" for x in extractions),
            unknown_extractions=sum(x["witness"]["confidence"] == "unknown" for x in extractions),
            actual_public_diagnostic_results=sum(bool((a["feedback"].get("verifier") or {}).get("diagnostics")) for a in seen_attempts)))
