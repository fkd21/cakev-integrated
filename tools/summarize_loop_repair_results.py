"""Independently audit the four-condition hard-domain loop study from raw logs.

Summary/audit success flags and injected correctness labels are not inputs.
Incomplete runs, unknown outcomes, missing usage and censored repairs stay explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.loop_repair_evidence import (BUDGET, SEEDS, WORKLOADS, CONDITIONS, Evidence, adjacent,
                                        audit_artifacts, expected_matrix,
                                        admitted, audit_verifier_evidence, digest,
                                        finite, hash_value, latency, load_preflight, node_key,
                                        outcome, row_node, seconds)


def cell_key(config):
    return tuple(config.get(field) for field in ("workload", "repair_case", "condition", "repeat"))


def expected_cells(target):
    return expected_matrix() if target == "sm_75" else []


def transcript_metadata(events, requested):
    usage_events = [event["usage"] for event in events
                    if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict)]
    models = set()
    for event in events:
        for container in (event, event.get("message"), event.get("session")):
            if isinstance(container, dict) and isinstance(container.get("model"), str):
                models.add(container["model"])
    usage = None
    if usage_events:
        usage = {}
        for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
            values = [item.get(field) for item in usage_events]
            usage[field] = sum(values) if all(type(value) is int and value >= 0 for value in values) else None
    return {"requested_model": requested, "observed_models": sorted(models) or None,
            "usage": usage, "usage_turns": len(usage_events)}


def analyze_run(root, config, table, evidence=None):
    evidence = evidence or Evidence()
    root = Path(root)
    errors, warnings = [], []
    rows = evidence.jsonl(root / "private/candidates.jsonl", errors)
    calls = evidence.jsonl(root / "private/tool_calls.jsonl", errors)
    events = evidence.jsonl(root / "transcript/agent.jsonl", errors)
    execution = evidence.json(root / "execution.json", errors) or {}
    selection = evidence.json(root / "private/selection.json", errors, required=False)
    command = evidence.json(root / "transcript/command.json", errors)
    try:
        evidence.text(root / "transcript/stderr.txt")
    except (OSError, UnicodeError) as exc:
        errors.append(f"missing CLI stderr evidence: {exc}")
    if not isinstance(command, list) or not command or not events:
        errors.append("missing exact CLI command or nonempty transcript")
    arm, case, loop = config.get("arm"), config.get("repair_case"), config.get("loop")
    if not table["valid"]:
        errors.append("preflight evidence did not pass independent validation")
    for field, expected in (("agent", "codex"), ("model", "gpt-6-luna"), ("profile", "loop_repair"),
                            ("target", table["data"].get("target")), ("candidate_budget", BUDGET),
                            ("min_candidates", BUDGET), ("max_tool_calls", 24)):
        if config.get(field) != expected:
            errors.append(f"protocol config mismatch: {field}")
    if config.get("preflight_sha256") != table["sha256"]:
        errors.append("run preflight SHA256 mismatch")
    if config.get("protocol_sha256") != table["data"].get("protocol_sha256"):
        errors.append("run protocol SHA256 mismatch")
    if arm not in ("B", "C") or loop not in ("old", "new") or case not in SEEDS or config.get("condition") != f"{arm}_{loop}":
        errors.append("unknown feedback/loop/condition/repair case")
    if config.get("timeout", config.get("timeout_s")) != 900:
        errors.append("protocol timeout differs from 900 seconds")
    declared_seed = config.get("starting_candidate") or {}
    declared_seed = declared_seed.get("hard_repair", declared_seed)
    if declared_seed != SEEDS.get(case):
        errors.append("declared seed differs from frozen starting node")
    if [row.get("iteration") for row in rows] != list(range(len(rows))):
        errors.append("nonconsecutive candidate ledger iterations")
    if [call.get("sequence") for call in calls] != list(range(len(calls))):
        errors.append("nonconsecutive tool-call sequence")
    charged = [call for call in calls if call.get("candidate_budget_charged") is True]
    charged_tools = sum(call.get("budget_charged") is True for call in calls)
    if len(rows) != BUDGET or len(charged) != BUDGET:
        errors.append("session did not complete the frozen five-evaluation budget")
    if charged_tools > 24:
        errors.append("tool budget exceeded")
    if any(call.get("status") in ("running", "error", "interrupted") for call in calls):
        errors.append("unfinished or infrastructure-failed tool call")
    successful = [call for call in calls if call.get("status") == "completed" and
                  isinstance(call.get("response"), dict) and not call["response"].get("error")]
    if not any(call.get("name") == "describe_task" for call in successful):
        errors.append("no successful describe_task")
    submits = [call for call in successful if call.get("name") == "submit_candidate"]
    response_for = {}
    for call in submits:
        response_for.setdefault(call["response"].get("candidate_id"), call)
    visited, node_visits, trajectory = {}, set(), []
    for iteration, row in enumerate(rows):
        cid, node = row.get("candidate_id"), row_node(row)
        candidate = row.get("candidate") or {}
        label = f"candidate {iteration}"
        if cid in visited or not cid:
            errors.append(label + ": missing or repeated candidate ID")
        try:
            key = node_key(node)
            if key in node_visits:
                errors.append(label + ": repeated local node")
            node_visits.add(key)
            if (config.get("workload"), key) not in table["nodes"]:
                errors.append(label + ": node absent from real preflight table")
            parent = candidate.get("parent")
            if iteration == 0:
                if node != SEEDS.get(case) or parent is not None:
                    errors.append("first evaluated node is not the exact parentless seed")
            elif parent not in visited or not adjacent(row_node(visited[parent]), node):
                errors.append(label + ": parent must be an earlier visited one-parameter neighbor")
        except (ValueError, TypeError) as exc:
            errors.append(label + ": " + str(exc))
        visited[cid] = row
        if (candidate.get("kernel") != config.get("workload") or candidate.get("schedule") != {"threads": 128, "vector_width": 1}
                or candidate.get("rewrites") != [] or (row.get("export") or {}).get("target") != config.get("target")):
            errors.append(label + ": kernel/schedule/rewrite/target changed outside local domain")
        call = response_for.get(cid)
        if call is None or {key: value for key, value in call["response"].items() if key != "evidence_state"} != row.get("feedback"):
            errors.append(label + ": missing/mismatched successful submit feedback")
        feedback = row.get("feedback") or {}
        visible = feedback.get("verifier")
        if "ground_truth_correct" in feedback or (arm == "A" and visible is not None):
            errors.append(label + ": private truth/verifier leaked in public feedback")
        if arm == "B" and visible is not None and (not isinstance(visible, dict) or set(visible) != {"gate"}):
            errors.append(label + ": gate-only arm received diagnostic detail")
        numerical = (row.get("numeric") or {}).get("passed")
        if numerical is True and arm in ("B", "C"):
            gate = "passed" if admitted(row, arm) else "rejected"
            if not isinstance(visible, dict) or visible.get("gate") != gate:
                errors.append(label + ": visible gate inconsistent with actual evidence")
            if arm == "C" and (not isinstance(visible, dict) or visible.get("verdict") != (row.get("verifier") or {}).get("verdict")):
                errors.append(label + ": C verdict inconsistent with private result")
            # Task-matched hints are checked independently below; raw diagnostics
            # remain unchanged apart from their explicitly labeled hint fields.
        if row.get("accepted") is not admitted(row, arm) or feedback.get("accepted") is not row.get("accepted"):
            errors.append(label + ": acceptance violates the configured policy")
        audit_artifacts(row, root, config.get("target"), evidence, errors)
        trajectory.append({"iteration": iteration, "candidate_id": cid, "parent": candidate.get("parent"),
                           "node": node, "outcome": outcome(row), "accepted": row.get("accepted"),
                           "verdict": (row.get("verifier") or {}).get("verdict"), "numeric_pass": numerical})
    from tools.loop_repair_feedback_audit import audit_feedback_and_comparisons
    behavior = audit_feedback_and_comparisons(config, rows, calls, errors)
    seed = rows[0] if rows else {}
    if not seed or outcome(seed) != "incorrect":
        errors.append("starting node lacks a confirmed real failure")
    if not submits or submits[0]["response"].get("candidate_id") != seed.get("candidate_id"):
        errors.append("first successful agent submit is not the prescribed seed")
    first = next((row for row in rows[1:] if outcome(row) == "correct"), None)
    seed_call = response_for.get(seed.get("candidate_id"))
    first_call = response_for.get(first.get("candidate_id")) if first else None
    repair_cost = None
    elapsed = None
    if first_call and seed_call:
        repair_cost = sum(seed_call["sequence"] < call.get("sequence", -1) <= first_call["sequence"] for call in charged)
        elapsed = seconds(seed_call.get("finished_utc"), first_call.get("finished_utc"))
        if elapsed is None:
            errors.append("missing/reversed first-repair feedback timestamps")
    selected = visited.get(selection.get("candidate_id")) if isinstance(selection, dict) else None
    finishes = [call for call in successful if call.get("name") == "finish"]
    unresolved = isinstance(selection, dict) and selection.get("outcome") == "no_accepted_candidate"
    if unresolved:
        if (selection.get("candidate_id") is not None or selection.get("completed") is not True or
                len(rows) != BUDGET or any(row.get("accepted") is True for row in rows) or
                not any(call["response"].get("selected") is None and call["response"].get("completed") is True for call in finishes)):
            errors.append("invalid no_accepted_candidate completion")
    elif selected is not None:
        if (selected.get("accepted") is not True or selection.get("completed") is not True or
                selection.get("selected_iteration") != selected.get("iteration") or
                selection.get("verifier") != selected.get("verifier") or
                not any(call["response"].get("selected") == selected.get("candidate_id") and
                        call["response"].get("completed") is True for call in finishes)):
            errors.append("selected candidate disagrees with successful finish or raw ledger")
        eligible = [row for row in rows if admitted(row, arm)]
        if any(latency(row) is None or latency(row) <= 0 for row in eligible):
            errors.append("accepted candidate lacks a valid observed median latency")
        elif eligible:
            best = min(eligible, key=lambda row: (latency(row), row["iteration"]))
            if selected.get("candidate_id") != best.get("candidate_id"):
                errors.append("final selection violates minimum median latency/earliest evaluation rule")
    else:
        errors.append("session ended without an auditable final selection")
    if finishes and (len(rows) != BUDGET or finishes[-1].get("sequence", -1) < max((call.get("sequence", -1) for call in submits), default=-1)):
        errors.append("finish preceded completion of the five evaluated candidates")
    if (execution.get("state") != "finished" or execution.get("exit_code") != 0 or
            execution.get("timeout") or execution.get("error")):
        errors.append("CLI process did not finish cleanly")
    wall = execution.get("wall_s")
    if not finite(wall):
        wall = None
        errors.append("missing/invalid CLI wall time")
    item_types = Counter((event.get("item") or {}).get("type") for event in events if event.get("type") == "item.completed")
    unexpected_tools = set(item_types) - {"agent_message", "mcp_tool_call", "reasoning"}
    if unexpected_tools:
        errors.append("unexpected CLI execution items: " + ", ".join(sorted(map(str, unexpected_tools))))
    transcript_calls = [event["item"] for event in events if event.get("type") == "item.completed" and
                        (event.get("item") or {}).get("type") == "mcp_tool_call"]
    if len(transcript_calls) != len(calls):
        errors.append("CLI MCP call count differs from durable tool ledger")
    for item, call in zip(transcript_calls, calls):
        if item.get("server") != "cakev" or item.get("tool") != call.get("name"):
            errors.append("CLI MCP tool identity/order differs from durable ledger")
        supplied, logged = item.get("arguments"), call.get("arguments") or {}
        if not isinstance(supplied, dict):
            errors.append("CLI MCP arguments missing")
        else:
            public_keys = ("hard_repair", "parent_candidate_id", "rationale", "comparison") if call.get("name") == "submit_candidate" else tuple(logged)
            if any(supplied.get(key) != logged.get(key) for key in public_keys):
                errors.append("CLI MCP public arguments differ from durable ledger")
        result = item.get("result") or {}
        responses = [result.get("structuredContent")]
        for block in result.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                try:
                    responses.append(json.loads(block.get("text", "")))
                except (TypeError, ValueError):
                    pass
        if call.get("response") not in responses:
            errors.append("CLI MCP result differs from durable tool response")
    last = submits[-1] if submits else None
    censor_elapsed = seconds(seed_call.get("finished_utc"), last.get("finished_utc")) if seed_call and last and first is None else None
    return {"path": str(root), **{field: config.get(field) for field in ("workload", "repair_case", "condition", "repeat", "target", "arm", "loop")},
            "observed": True, "protocol_complete": not errors, "errors": errors, "warnings": warnings,
            "seed": {"candidate_id": seed.get("candidate_id"), "outcome": outcome(seed),
                     "agent_visible_verifier": (seed.get("feedback") or {}).get("verifier")},
            "trajectory": trajectory,
            "repair": {"observed": first is not None, "censored": first is None,
                       "candidate_id": first.get("candidate_id") if first else None,
                       "iteration_zero_based": first.get("iteration") if first else None,
                       "post_seed_completed_candidates": first.get("iteration") if first else None,
                       "post_seed_charged_candidates": repair_cost, "seed_feedback_to_repair_feedback_s": elapsed,
                       "censored_at_post_seed_candidates": len(rows) - 1 if rows and first is None else None,
                       "censored_at_feedback_elapsed_s": censor_elapsed},
            "final_selection": {"outcome": "no_accepted_candidate" if unresolved else "selected" if selected else "incomplete",
                                "candidate_id": selected.get("candidate_id") if selected else None,
                                "correctness": outcome(selected) if selected else None},
            "candidates_completed": len(rows), "candidates_charged": len(charged), "tool_calls": len(calls),
            "tool_calls_charged": charged_tools, "wall_s": wall,
            "accepted_correct": sum(row.get("accepted") is True and outcome(row) == "correct" for row in rows),
            "accepted_incorrect": sum(row.get("accepted") is True and outcome(row) == "incorrect" for row in rows),
            "accepted_unknown": sum(row.get("accepted") is True and outcome(row) == "unknown" for row in rows),
            "behavior": behavior, "transcript": transcript_metadata(events, config.get("model"))}


def audit_run(run_dir, preflight_path=None, table=None):
    """Launcher API; table may be preloaded once for all 48 sessions."""
    evidence, errors = Evidence(), []
    run_dir = Path(run_dir)
    config = evidence.json(run_dir / "run.json", errors) or {}
    if table is None:
        preflight_path = preflight_path or config.get("preflight")
        if not preflight_path:
            return dict(passed=False, protocol_complete=False, errors=["preflight path required"],
                        candidates=0, selected_candidate_id=None, outcome="incomplete")
        table = load_preflight(preflight_path)
    try:
        result = analyze_run(run_dir, config, table, evidence)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return dict(passed=False, protocol_complete=False, errors=["malformed run: " + str(exc)],
                    candidates=0, selected_candidate_id=None, outcome="incomplete")
    result["errors"].extend(errors)
    result["protocol_complete"] = result["protocol_complete"] and not errors
    final = result.get("final_selection") or {}
    return dict(result, passed=result["protocol_complete"], candidates=result["candidates_completed"],
                selected_candidate_id=final.get("candidate_id"), outcome=final.get("outcome", "incomplete"),
                selected_correct=final.get("correctness") == "correct", provenance=evidence.files)


def aggregate(runs, expected_count):
    observed = [run for run in runs if run.get("observed")]
    complete = [run for run in observed if run["protocol_complete"]]
    repairs = [run for run in complete if run["repair"]["observed"]]
    final = Counter(run["final_selection"]["correctness"] for run in complete)
    result = {"expected_sessions": expected_count, "observed_sessions": len(observed),
              "protocol_complete_sessions": len(complete), "missing_sessions": sum(not run.get("observed") for run in runs),
              "incomplete_or_invalid_observed_sessions": len(observed) - len(complete),
              "repaired_sessions": len(repairs), "repair_rate_denominator": len(complete),
              "repair_rate": len(repairs) / len(complete) if complete else None,
              "censored_sessions": len(complete) - len(repairs),
              "correct_final_selections": final["correct"], "incorrect_final_selections": final["incorrect"],
              "unknown_final_selections": final["unknown"], "no_accepted_candidate": final[None],
              "final_selection_denominator": len(complete),
              "correct_final_rate": final["correct"] / len(complete) if complete else None,
              "success_by_k": [{"candidates_including_seed": k,
                                "successes": sum(any(step["outcome"] == "correct" for step in run["trajectory"][:k]) for run in complete),
                                "denominator": len(complete)} for k in range(1, BUDGET + 1)]}
    for field, values in {
        "post_seed_candidates_to_repair": [run["repair"]["post_seed_charged_candidates"] for run in repairs],
        "restricted_mean_new_evaluations_cap_4": [run["repair"]["post_seed_charged_candidates"] if run["repair"]["observed"] else 4 for run in complete],
        "feedback_to_repair_s": [run["repair"]["seed_feedback_to_repair_feedback_s"] for run in repairs],
        "observed_run_wall_s": [run["wall_s"] for run in observed],
        "observed_tool_calls": [run["tool_calls"] for run in observed],
    }.items():
        known = [value for value in values if finite(value)]
        result[field] = {"n": len(known), "observations": len(values), "mean": statistics.mean(known) if known else None,
                         "median": statistics.median(known) if known else None, "known_total": sum(known) if known else None,
                         "total": sum(known) if known and len(known) == len(values) else None}
    result["tokens"] = {}
    result["behavior"] = {key: sum((run.get("behavior") or {}).get(key, 0) for run in observed)
                          for key in ("successful_submissions", "duplicate_submissions", "invalid_submissions", "comparisons", "alternatives_recorded")}
    for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
        values = [(run["transcript"]["usage"] or {}).get(field) for run in observed]
        known = [value for value in values if type(value) is int and value >= 0]
        result["tokens"][field] = {"known_sessions": len(known), "observed_sessions": len(observed),
                                   "known_total": sum(known) if known else None,
                                   "total": sum(known) if known and len(known) == len(values) else None}
    return result


def collect_report(results, preflight):
    results = Path(results)
    evidence, errors = Evidence(), []
    table = load_preflight(preflight, evidence)
    errors.extend(table["errors"])
    attempt = evidence.json(results / "attempt.json", errors) or {}
    target = table["data"].get("target")
    expected = expected_cells(target)
    declared = attempt.get("expected_matrix")
    if (not isinstance(declared, list) or not all(isinstance(cell, dict) for cell in declared) or
            declared != expected):
        errors.append("attempt matrix/order differs from frozen four-condition matrix")
    for field, value in (("profile", "loop_repair"), ("target", target),
                         ("preflight_sha256", table["sha256"]), ("protocol_sha256", table["data"].get("protocol_sha256"))):
        if attempt.get(field) != value:
            errors.append(f"attempt {field} mismatch")
    if target != "sm_75":
        errors.append("target not covered by frozen T4 protocol")
    for field, value in (("arms", list(CONDITIONS)), ("repeats", 3), ("budget", 5), ("min_candidates", 5), ("max_tool_calls", 24), ("timeout", 900)):
        if attempt.get(field) != value:
            errors.append("attempt protocol value mismatch: " + field)
    attempt_valid = not errors
    found = defaultdict(list)
    for path in sorted(results.glob("*/run.json")):
        config = evidence.json(path, errors)
        if not isinstance(config, dict):
            continue
        try:
            run = analyze_run(path.parent, config, table, evidence)
            if not attempt_valid:
                run["protocol_complete"] = False
                run["errors"].append("attempt/preflight protocol metadata invalid")
            found[cell_key(config)].append(run)
        except (KeyError, TypeError, ValueError) as exc:
            found[cell_key(config)].append({**{field: config.get(field) for field in ("workload", "repair_case", "condition", "repeat")},
                                           "path": str(path.parent), "observed": True, "protocol_complete": False,
                                           "errors": ["malformed raw evidence: " + str(exc)], "repair": None,
                                           "final_selection": None, "trajectory": [], "wall_s": None, "tool_calls": 0,
                                           "transcript": {"usage": None}})
    runs = []
    for cell in expected:
        matches = found.pop(cell_key(cell), [])
        if not matches:
            runs.append({**cell, "observed": False, "protocol_complete": False, "errors": ["session missing"]})
        else:
            if len(matches) > 1:
                errors.append("duplicate protocol cell: " + str(cell_key(cell)))
                for run in matches:
                    run["protocol_complete"] = False
                    run["errors"].append("duplicate protocol cell")
            runs.extend(matches)
    unexpected = [run for items in found.values() for run in items]
    if unexpected:
        errors.append("unexpected sessions outside frozen matrix")
    conditions = {condition: aggregate([run for run in runs if run["condition"] == condition], 12) for condition in CONDITIONS}
    cases = {f"{kernel}/{case}/{condition}": aggregate([run for run in runs if (run["workload"], run["repair_case"], run["condition"]) == (kernel, case, condition)], 3)
             for kernel, case, condition in itertools.product(WORKLOADS, SEEDS, CONDITIONS)}
    paired = {}
    by_key = {cell_key(run): run for run in runs if run.get("protocol_complete")}
    for arm in ("B", "C"):
        pairs = []
        for kernel, case, repeat in itertools.product(WORKLOADS, SEEDS, range(3)):
            old, new = by_key.get((kernel, case, arm + "_old", repeat)), by_key.get((kernel, case, arm + "_new", repeat))
            if old and new:
                old_cost = old["repair"]["post_seed_charged_candidates"] if old["repair"]["observed"] else 4
                new_cost = new["repair"]["post_seed_charged_candidates"] if new["repair"]["observed"] else 4
                pairs.append(dict(workload=kernel, repair_case=case, repeat=repeat,
                                  old_repaired=old["repair"]["observed"], new_repaired=new["repair"]["observed"],
                                  new_minus_old_capped_cost=new_cost - old_cost))
        paired[arm] = dict(pairs=pairs, complete_pairs=len(pairs), expected_pairs=12,
                           new_only_repairs=sum(p["new_repaired"] and not p["old_repaired"] for p in pairs),
                           old_only_repairs=sum(p["old_repaired"] and not p["new_repaired"] for p in pairs),
                           mean_new_minus_old_capped_cost=statistics.mean(p["new_minus_old_capped_cost"] for p in pairs) if pairs else None)
    return {"schema_version": 1, "profile": "loop_repair", "target": target, "results_root": str(results),
            "expected_sessions": len(expected), "observed_sessions": sum(run["observed"] for run in runs),
            "protocol_complete": not errors and all(run["protocol_complete"] for run in runs),
            "errors": errors, "runs": runs, "unexpected_runs": unexpected, "conditions": conditions, "cases": cases,
            "paired_new_vs_old": paired,
            "preflight_path": table["path"], "preflight_sha256": table["sha256"],
            "protocol_sha256": table["data"].get("protocol_sha256"),
            "execution_source_sha256": table["data"].get("source_sha256"), "provenance": evidence.files,
            "analysis_source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                       ("summarize_loop_repair_results.py", "loop_repair_evidence.py", "loop_repair_feedback_audit.py")},
            "notes": ["Success requires numerical pass and an actual Volta equivalent result; construction labels are ignored.",
                      "Success rates use protocol-complete sessions, with missing/invalid counts shown separately.",
                      "First-repair means condition on observed repairs; censoring and missing values stay explicit.",
                      "Resource totals include observed partial sessions when recorded; cached input is part of input.",
                      "Old/new comparisons are within feedback condition on the same hard task; historical local-repair results remain separate."]}


def markdown(data):
    lines = ["# Hard repair loop comparison", "",
             f"Target: {data['target']}. Observed sessions: {data['observed_sessions']} / {data['expected_sessions']}. Protocol complete: {data['protocol_complete']}.",
             "", "| Condition | Complete / expected | Repaired / complete | Correct final / complete | Unknown final | No accepted | Missing / invalid |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, item in data["conditions"].items():
        n = item["protocol_complete_sessions"]
        lines.append(f"| {arm} | {n}/{item['expected_sessions']} | {item['repaired_sessions']}/{n} | "
                     f"{item['correct_final_selections']}/{n} | {item['unknown_final_selections']} | {item['no_accepted_candidate']} | "
                     f"{item['missing_sessions']}/{item['incomplete_or_invalid_observed_sessions']} |")
    lines.extend(["", "## Sessions", "", "| Kernel | Case | Arm | Repeat | Complete | First repair (new candidates) | Final |",
                  "| --- | --- | --- | ---: | --- | --- | --- |"])
    for run in data["runs"]:
        repair = run.get("repair")
        cost = repair["post_seed_charged_candidates"] if repair and repair["observed"] else "censored" if repair else "unknown"
        final = run.get("final_selection") or {}
        lines.append(f"| {run['workload']} | {run['repair_case']} | {run['condition']} | {run['repeat']} | {run['protocol_complete']} | "
                     f"{cost} | {final.get('correctness') or final.get('outcome', 'unknown')} |")
    issues = list(data["errors"])
    for run in data["runs"]:
        issues.extend(f"{cell_key(run)}: {error}" for error in run["errors"])
    if issues:
        lines.extend(["", "## Evidence issues", "", *["- " + item for item in issues]])
    lines.extend(["", "## Measurement notes", "", *["- " + item for item in data["notes"]]])
    return "\n".join(lines) + "\n"


def write_report(results, preflight, out):
    data = collect_report(results, preflight)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "loop_repair_report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (out / "loop_repair_report.md").write_text(markdown(data), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = write_report(args.results, args.preflight, args.out)
    print(json.dumps({"out": str(args.out), "protocol_complete": data["protocol_complete"],
                      "observed_sessions": data["observed_sessions"], "expected_sessions": data["expected_sessions"]}))
    return 0 if data["protocol_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
