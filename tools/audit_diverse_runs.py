"""Independent raw-session audit for early-stopping diverse repair."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from tools.diverse_evidence import (TASKS, BUDGET, CONDITIONS, Evidence, adjacent, admitted,
    audit_artifacts, finite, load_preflight, node_key, outcome, row_node, seed_node, seconds)
from tools.summarize_loop_repair_results import transcript_metadata


def audit_transcript(events, calls, errors):
    item_types = Counter((event.get("item") or {}).get("type") for event in events if event.get("type") == "item.completed")
    unexpected = set(item_types) - {"agent_message", "mcp_tool_call", "reasoning"}
    if unexpected:
        errors.append("unexpected CLI execution items: " + ", ".join(sorted(map(str, unexpected))))
    items = [event["item"] for event in events if event.get("type") == "item.completed" and
             (event.get("item") or {}).get("type") == "mcp_tool_call"]
    if len(items) != len(calls):
        errors.append("CLI MCP count differs from durable tool ledger")
    for item, call in zip(items, calls):
        if item.get("server") != "cakev" or item.get("tool") != call.get("name"):
            errors.append("CLI MCP identity/order differs from durable ledger")
        supplied, logged = item.get("arguments"), call.get("arguments") or {}
        if not isinstance(supplied, dict):
            errors.append("CLI MCP arguments missing")
        elif any(supplied.get(key) != logged.get(key) for key in supplied):
            errors.append("CLI public arguments differ from durable ledger")
        result = item.get("result") or {}
        responses = [result.get("structuredContent")]
        for block in result.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                try:
                    responses.append(json.loads(block.get("text", "")))
                except (TypeError, ValueError):
                    pass
        if call.get("response") not in responses:
            errors.append("CLI result differs from durable tool response")


def analyze_run(root, config, table, evidence):
    errors, warnings = [], []
    root = Path(root)
    rows = evidence.jsonl(root / "private/candidates.jsonl", errors)
    attempts = evidence.jsonl(root / "private/attempts.jsonl", errors)
    calls = evidence.jsonl(root / "private/tool_calls.jsonl", errors)
    events = evidence.jsonl(root / "transcript/agent.jsonl", errors)
    execution = evidence.json(root / "execution.json", errors) or {}
    selection = evidence.json(root / "private/selection.json", errors, required=False)
    durable_state = evidence.json(root / "private/state.json", errors) or {}
    checkpoint = evidence.json(root / "private/checkpoint.json", errors) or {}
    expected_checkpoint = dict(schema="cakev.diverse-checkpoint/v1", calls=calls, attempts=attempts,
                               candidates=rows, state=durable_state, selection=selection)
    if checkpoint != expected_checkpoint:
        errors.append("authoritative checkpoint differs from durable ledger/state/selection views")
    command = evidence.json(root / "transcript/command.json", errors)
    try:
        evidence.text(root / "transcript/stderr.txt")
    except (OSError, UnicodeError) as exc:
        errors.append("missing CLI stderr: " + str(exc))
    if not isinstance(command, list) or not command or not events:
        errors.append("missing CLI command or transcript")
    task_id, arm, loop = config.get("task_id"), config.get("arm"), config.get("loop")
    if task_id not in TASKS or config.get("workload") != TASKS.get(task_id, {}).get("workload"):
        errors.append("unknown task/workload")
    if config.get("condition") not in CONDITIONS or config.get("condition") != f"{arm}_{loop}":
        errors.append("invalid feedback/controller condition")
    if not table["valid"]:
        errors.append("preflight failed independent validation")
    for field, expected in (("agent", "codex"), ("model", "gpt-6-luna"), ("profile", "diverse_repair"),
        ("target", "sm_75"), ("candidate_budget", 5), ("min_candidates", 0), ("max_tool_calls", 24),
        ("timeout", 900), ("preflight_sha256", table["sha256"]),
        ("protocol_sha256", table["data"].get("protocol_sha256"))):
        if config.get(field) != expected:
            errors.append("protocol config mismatch: " + field)
    if task_id in TASKS and (config.get("starting_candidate") or {}).get("diverse_repair") != seed_node(task_id):
        errors.append("declared seed mismatch")
    if [row.get("iteration") for row in rows] != list(range(len(rows))):
        errors.append("full-evaluation ledger iterations are not consecutive")
    if [call.get("sequence") for call in calls] != list(range(len(calls))):
        errors.append("tool call sequence is not consecutive")
    if not 1 <= len(attempts) <= BUDGET:
        errors.append("candidate attempt count is outside protocol budget")
    charged_tools = sum(call.get("budget_charged") is True for call in calls)
    if charged_tools > 24:
        errors.append("tool cap exceeded")
    for index, call in enumerate(calls):
        if call.get("budget_charged") is not (index < 24):
            errors.append("tool charge differs from durable 24-call budget")
        if call.get("status") in ("running", "error", "interrupted"):
            errors.append("unfinished or infrastructure-failed tool call")
    visited = {}
    for iteration, row in enumerate(rows):
        cid, node = row.get("candidate_id"), row_node(row)
        try:
            if cid in visited or not cid or node_key(node) not in table["nodes"]:
                errors.append("missing, duplicate or unknown evaluated candidate")
            parent = (row.get("candidate") or {}).get("parent")
            if iteration == 0:
                if node != seed_node(task_id) or parent is not None:
                    errors.append("first full evaluation differs from parentless seed")
            elif parent not in visited or not adjacent(row_node(visited[parent]), node):
                errors.append("evaluated candidate parent is not a prior full-evaluation neighbor")
            visited[cid] = row
            if row.get("accepted") is not admitted(row, arm):
                errors.append("acceptance differs from actual numerical and Volta gate")
            audit_artifacts(row, root, config.get("target"), evidence, errors)
        except (KeyError, ValueError, TypeError) as exc:
            errors.append("invalid evaluated candidate: " + str(exc))
    if not rows or outcome(rows[0]) != "incorrect":
        errors.append("seed lacks a real incorrect pipeline result")
    from tools.diverse_feedback_audit import audit_feedback_and_state
    state_audit = audit_feedback_and_state(config, rows, attempts, calls, selection, errors, durable_state)
    trajectory = state_audit["trajectory"]
    first = next((step for step in trajectory if step.get("outcome") == "correct"), None)
    first_row = visited.get(first["candidate_id"]) if first else None
    selected = visited.get((selection or {}).get("candidate_id"))
    if first_row:
        if (selected is not first_row or (selection or {}).get("completed") is not True or
            (selection or {}).get("selected_iteration") != first_row.get("iteration") or
            (selection or {}).get("verifier") != first_row.get("verifier")):
            errors.append("automatic first-repair selection differs from real ledger")
        if first["attempt_index"] != len(attempts) - 1 or rows[-1] is not first_row:
            errors.append("search continued after first verified repair")
    elif (selection or {}).get("outcome") == "no_accepted_candidate":
        if (selection.get("candidate_id") is not None or selection.get("completed") is not True or
            not state_audit.get("exhaustion_valid")):
            errors.append("unsuccessful selection lacks a legitimately exhausted budget")
    else:
        errors.append("session lacks an auditable final selection")
    if (execution.get("state") != "finished" or execution.get("exit_code") != 0 or
        execution.get("timeout") or execution.get("error")):
        errors.append("CLI process did not finish cleanly")
    wall = execution.get("wall_s")
    if not finite(wall):
        errors.append("invalid CLI wall time")
        wall = None
    audit_transcript(events, calls, errors)
    result = dict(path=str(root), **{field: config.get(field) for field in (
        "task_id", "workload", "condition", "repeat", "target", "arm", "loop")}, observed=True,
        passed=not errors, protocol_complete=not errors, errors=errors, warnings=warnings,
        seed=dict(candidate_id=rows[0].get("candidate_id") if rows else None,
                  outcome=outcome(rows[0]) if rows else "unknown"), trajectory=trajectory,
        repair=dict(observed=first is not None, censored=first is None,
            candidate_id=first["candidate_id"] if first else None,
            attempts_including_seed=first["attempt_index"] + 1 if first else None,
            post_seed_attempts=first["attempt_index"] if first else None,
            seed_feedback_to_repair_feedback_s=state_audit.get("feedback_to_repair_s"),
            censored_at_post_seed_attempts=max(0, len(attempts) - 1) if not first else None),
        final_selection=dict(outcome=(selection or {}).get("outcome", "selected" if selected else "incomplete"),
                             candidate_id=selected.get("candidate_id") if selected else None,
                             correctness=outcome(selected) if selected else None),
        selected_candidate_id=selected.get("candidate_id") if selected else None,
        selected_correct=bool(selected and outcome(selected) == "correct"),
        candidate_attempts=sum(call.get("candidate_budget_charged") is True for call in calls),
        full_evaluations=sum(call.get("full_evaluation_charged") is True for call in calls),
        full_evaluations_completed=len(rows),
        verifier_calls=sum(bool(row.get("verifier")) for row in rows),
        tool_calls=len(calls), tool_calls_charged=charged_tools, wall_s=wall,
        transcript=transcript_metadata(events, config.get("model")),
        **{field: state_audit.get(field) for field in (
            "prechecks", "blocked_attempts", "cache_hits", "precheck_wall_s", "full_evaluation_wall_s", "behavior")})
    diagnostic_rows = [row for row in rows if (row.get("numeric") or {}).get("passed") is True and
                       row.get("verifier") and (row["verifier"].get("verdict") != "equivalent")]
    known_failures = {"race", "out_of_bounds", "inequivalent", "deadlock"}
    result["diagnostic_opportunities"] = dict(total=len(diagnostic_rows),
        concrete_bug_results=sum(row["verifier"].get("verdict") in known_failures for row in diagnostic_rows),
        unresolved_results=sum(row["verifier"].get("verdict") not in known_failures for row in diagnostic_rows),
        diagnostic_records_exposed=sum(len(((row.get("feedback") or {}).get("verifier") or {}).get("diagnostics", [])) for row in rows),
        sessions_with_opportunity=int(bool(diagnostic_rows)))
    return result


def audit_run(run_dir, preflight_path=None, table=None):
    evidence, errors, root = Evidence(), [], Path(run_dir)
    config = evidence.json(root / "run.json", errors) or {}
    if table is None:
        preflight_path = preflight_path or config.get("preflight")
        if preflight_path:
            table = load_preflight(preflight_path)
    try:
        if table is None:
            raise ValueError("preflight evidence required")
        result = analyze_run(root, config, table, evidence)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        result = dict(path=str(root), **{key: config.get(key) for key in (
            "task_id", "workload", "condition", "repeat", "target", "arm", "loop")},
            observed=True, passed=False, protocol_complete=False, errors=["malformed raw evidence: " + str(exc)],
            trajectory=[], repair=dict(observed=False), final_selection={}, selected_correct=False)
    result["errors"].extend(errors)
    result["passed"] = result["protocol_complete"] = result["protocol_complete"] and not errors
    result["provenance"] = evidence.files
    return result
