"""Independently report the frozen, single-round T4 repair experiment.

Uses raw ledgers, tool calls, selections and CLI transcripts, never summary/audit
success flags. Missing observations stay unknown and unrepaired runs are censored.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics


FAULTS = {"dup_store_race": "race", "tail_overrun": "out_of_bounds"}
ORDERS = ("ABC", "BCA", "CAB", "ABC")
EXPECTED = [dict(workload=kernel, repair_case=fault, arm=arm, repeat=0)
            for index, (kernel, fault) in enumerate(
                (kernel, fault) for kernel in ("f32_add", "f32_mul") for fault in FAULTS)
            for arm in ORDERS[index]]
LIMITATIONS = [
    "Real model/tool interaction explores a bounded schedule/recipe space, not free CUDA source editing.",
    "Fault names and readable recipe semantics give every arm clues independent of verifier feedback.",
    "Removing a rewrite is a universal safe fallback; B/C may both repair immediately.",
    "One repeat per case/arm supports descriptive evidence only, not statistical superiority or causal attribution to diagnostics.",
    "The fixed N=127 single-CTA T4 workload and real-number proof do not establish large-workload speedups or full IEEE equivalence.",
    "A's private shadow verdict is not an agent-visible rejection; its seeded incorrect acceptance is imposed by the design.",
    "Wall time includes model, tool and shadow-verifier work and is not a pure inference-latency measure. No speed ranking is inferred.",
]


def read_json(path, errors, required=True):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if required or path.exists():
            errors.append(f"{path.name}: {exc}")
        return None


def read_jsonl(path, errors):
    records = []
    try:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("expected JSON object")
                    records.append(value)
                except ValueError as exc:
                    errors.append(f"{path.name}:{number}: {exc}")
    except OSError as exc:
        errors.append(f"{path.name}: {exc}")
    return records


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def seconds(first, last):
    try:
        value = (datetime.fromisoformat(last.replace("Z", "+00:00")) -
                 datetime.fromisoformat(first.replace("Z", "+00:00"))).total_seconds()
        return value if value >= 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def case_name(value):
    if isinstance(value, dict):
        return value.get("name", value.get("rewrite", value.get("repair_case")))
    return value


def key(config):
    return config.get("workload"), case_name(config.get("repair_case")), config.get("arm"), config.get("repeat", 0)


def candidate_key(candidate):
    candidate = candidate or {}
    schedule = candidate.get("schedule", candidate)
    return schedule.get("threads"), schedule.get("vector_width"), tuple(candidate.get("rewrites", []))


def transcript_metadata(events, requested):
    usages = [event["usage"] for event in events
              if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict)]
    models = set()
    for event in events:
        for container in (event, event.get("message"), event.get("session")):
            if isinstance(container, dict) and isinstance(container.get("model"), str):
                models.add(container["model"])
    usage = None
    if usages:
        usage = {}
        for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
            values = [item.get(field) for item in usages]
            usage[field] = sum(values) if all(type(v) is int and v >= 0 for v in values) else None
    return dict(requested_model=requested, observed_models=sorted(models) or None,
                usage=usage, usage_turns=len(usages))


def analyze_run(root, config):
    errors, warnings = [], []
    rows = read_jsonl(root / "private/candidates.jsonl", errors)
    calls = read_jsonl(root / "private/tool_calls.jsonl", errors)
    events = read_jsonl(root / "transcript/agent.jsonl", errors)
    execution = read_json(root / "execution.json", errors) or {}
    selection = read_json(root / "private/selection.json", errors, required=False)
    command = read_json(root / "transcript/command.json", errors)
    if not isinstance(command, list) or not (root / "transcript/stderr.txt").is_file():
        errors.append("missing exact command or stderr evidence")
    if not events:
        errors.append("empty CLI transcript")
    arm, fault = config.get("arm"), case_name(config.get("repair_case"))
    for field, expected in (("agent", "codex"), ("model", "gpt-6-luna"), ("profile", "repair"),
                            ("target", "sm_75"), ("candidate_budget", 4), ("min_candidates", 2), ("repeat", 0)):
        if config.get(field) != expected:
            errors.append(f"protocol config mismatch: {field}")
    expected_seed = (128, 1, (fault,))
    if candidate_key(config.get("starting_candidate")) != expected_seed:
        errors.append("starting_candidate differs from frozen seed")
    if [row.get("iteration") for row in rows] != list(range(len(rows))):
        errors.append("nonconsecutive candidate iterations")
    ids = [row.get("candidate_id") for row in rows]
    if len(set(ids)) != len(ids):
        errors.append("duplicate candidate ledger IDs")
    if [call.get("sequence") for call in calls] != list(range(len(calls))):
        errors.append("nonconsecutive tool-call sequence")
    charged = [call for call in calls if call.get("candidate_budget_charged") is True]
    charged_tools = sum(call.get("budget_charged") is True for call in calls)
    if not 2 <= len(rows) <= len(charged) <= 4:
        errors.append("candidate minimum/budget or durable charge mismatch")
    if charged_tools > config.get("max_tool_calls", 0):
        errors.append("tool budget exceeded")
    if any(call.get("status") in ("running", "error", "interrupted") for call in calls):
        errors.append("unfinished or failed tool call")
    successful = [call for call in calls if call.get("status") == "completed" and
                  isinstance(call.get("response"), dict) and not call["response"].get("error")]
    if not any(call.get("name") == "describe_task" for call in successful):
        errors.append("no successful describe_task")
    submits = [call for call in successful if call.get("name") == "submit_candidate"]
    response_for = {}
    for call in submits:
        response_for.setdefault(call["response"].get("candidate_id"), call)
    for row in rows:
        response = response_for.get(row.get("candidate_id"))
        if response is None or response["response"] != row.get("feedback"):
            errors.append(f"candidate {row.get('iteration')}: missing/mismatched successful feedback")
        if row.get("candidate", {}).get("kernel") != config.get("workload"):
            errors.append("candidate kernel mismatch")
        if row.get("export", {}).get("target") != "sm_75":
            errors.append("candidate target mismatch")
        feedback = row.get("feedback") or {}
        visible = feedback.get("verifier")
        if "ground_truth_correct" in feedback or (arm == "A" and visible is not None):
            errors.append("private truth/verifier leaked to A or public feedback")
        if arm == "B" and visible is not None and set(visible) != {"gate"}:
            errors.append("B saw more than gate feedback")
    seed = rows[0] if rows else {}
    seed_call = response_for.get(seed.get("candidate_id"))
    verifier = seed.get("verifier") or {}
    numeric_pass = (seed.get("numeric") or {}).get("passed")
    seed_valid = (candidate_key(seed.get("candidate")) == expected_seed and numeric_pass is True
                  and verifier.get("verdict") == FAULTS.get(fault)
                  and verifier.get("verifier") == "volta" and bool(verifier.get("log_dir")))
    if not seed_valid:
        errors.append("seed missing real Volta expected fault / numeric pass / matched schedule")
    if not submits or submits[0]["response"].get("candidate_id") != seed.get("candidate_id"):
        errors.append("first successful agent submission is not the seed")
    visible_seed = (seed.get("feedback") or {}).get("verifier")
    if arm == "A" and seed.get("accepted") is not True:
        errors.append("A seed did not pass its numeric-only gate")
    if arm in ("B", "C") and (seed.get("accepted") is not False or
                                not isinstance(visible_seed, dict) or visible_seed.get("gate") != "rejected"):
        errors.append("B/C seed missing visible rejection")
    if arm == "C" and (not isinstance(visible_seed, dict) or
                       visible_seed.get("verdict") != FAULTS.get(fault)):
        errors.append("C seed missing diagnosed fault")
    repaired = next((row for row in rows[1:] if (row.get("numeric") or {}).get("passed") is True
                     and (row.get("verifier") or {}).get("verdict") == "equivalent"
                     and (row.get("verifier") or {}).get("verifier") == "volta"), None)
    repair_call = response_for.get(repaired["candidate_id"]) if repaired else None
    repair_elapsed = seconds(seed_call.get("finished_utc"), repair_call.get("finished_utc")) if seed_call and repair_call else None
    repair_charged = None
    if repair_call and seed_call:
        repair_charged = sum(seed_call["sequence"] < call.get("sequence", -1) <= repair_call["sequence"]
                             for call in charged)
        if repair_elapsed is None:
            errors.append("repair feedback timestamps missing or reversed")
    selected = next((row for row in rows if selection and row.get("candidate_id") == selection.get("candidate_id")), None)
    finishes = [call for call in successful if call.get("name") == "finish"]
    unresolved = (selection or {}).get("outcome") == "no_accepted_candidate"
    if selection is not None:
        if unresolved:
            if (selection.get("candidate_id") is not None or selection.get("completed") is not True
                    or len(charged) != 4 or any(row.get("accepted") for row in rows)
                    or not any(call["response"].get("completed") is True
                               and call["response"].get("selected") is None for call in finishes)):
                errors.append("invalid no_accepted_candidate completion")
        elif (selected is None or selected.get("accepted") is not True or selection.get("completed") is not True
                or selection.get("ground_truth_correct") != selected.get("ground_truth_correct")
                or selection.get("verifier") != selected.get("verifier")
                or selection.get("selected_iteration") != selected.get("iteration")
                or not any(call["response"].get("selected") == selection.get("candidate_id") for call in finishes)):
            errors.append("selection disagrees with ledger or successful finish")
    elif finishes:
        errors.append("selection file missing despite successful finish")
    else:
        errors.append("session ended without a successful finish")
        warnings.append("No successful finish observed; final selection remains unknown.")
    terminal = (execution.get("exit_code") == 0 and not execution.get("timeout") and
                not execution.get("error") and execution.get("state") == "finished")
    if not terminal:
        errors.append("agent process did not finish cleanly")
    wall = execution.get("wall_s")
    if not number(wall):
        wall = None
        errors.append("invalid run wall time")
    last_feedback = max((call.get("sequence", -1), call.get("finished_utc")) for call in submits)[1] if submits else None
    censor_elapsed = seconds(seed_call.get("finished_utc"), last_feedback) if seed_call and not repaired else None
    return dict(path=str(root), **{field: config.get(field) for field in ("workload", "arm", "repeat")},
                repair_case=fault, observed=True, protocol_complete=not errors, errors=errors, warnings=warnings,
                seed=dict(candidate_id=seed.get("candidate_id"), numeric_pass=numeric_pass,
                          verdict=verifier.get("verdict"), verifier=verifier.get("verifier"),
                          log_dir=verifier.get("log_dir"), matched_real_failure=seed_valid,
                          agent_visible_verifier=visible_seed, agent_accepted=seed.get("accepted")),
                repair=dict(observed=repaired is not None, censored=repaired is None,
                            candidate_id=repaired.get("candidate_id") if repaired else None,
                            iteration_zero_based=repaired.get("iteration") if repaired else None,
                            post_seed_completed_candidates=repaired.get("iteration") if repaired else None,
                            post_seed_charged_candidates=repair_charged,
                            seed_feedback_to_repair_feedback_s=repair_elapsed,
                            censored_at_post_seed_candidates=len(rows) - 1 if rows and not repaired else None,
                            censored_at_feedback_elapsed_s=censor_elapsed),
                final_selection=dict(observed=selected is not None,
                                     outcome="no_accepted_candidate" if unresolved else "selected" if selected else "incomplete",
                                     candidate_id=selection.get("candidate_id") if selection else None,
                                     ground_truth_correct=selected.get("ground_truth_correct") if selected else None,
                                     verdict=(selected.get("verifier") or {}).get("verdict") if selected else None,
                                     numeric_pass=(selected.get("numeric") or {}).get("passed") if selected else None),
                candidates_completed=len(rows), candidates_charged=len(charged), tool_calls=len(calls),
                tool_calls_charged=charged_tools, wall_s=wall,
                incorrect_acceptances=sum(row.get("accepted") is True and row.get("ground_truth_correct") is False for row in rows),
                transcript=transcript_metadata(events, config.get("model")))


def aggregate(runs, arm):
    cells = [run for run in runs if run["arm"] == arm]
    observed = [run for run in cells if run.get("observed")]
    complete = [run for run in observed if run["protocol_complete"]]
    repairs = [run for run in complete if run["repair"]["observed"]]
    selected = [run for run in complete if run["final_selection"]["ground_truth_correct"] is not None]
    result = dict(expected_sessions=4, observed_sessions=len(observed), protocol_complete_sessions=len(complete),
                  missing_sessions=sum(not run.get("observed") for run in cells),
                  repaired_sessions=len(repairs), repair_rate=len(repairs) / len(complete) if complete else None,
                  repair_rate_denominator=len(complete), censored_sessions=sum(run["repair"]["censored"] for run in complete),
                  correct_final_selections=sum(run["final_selection"]["ground_truth_correct"] is True for run in selected),
                  final_selection_denominator=len(selected), unknown_final_selections=len(complete) - len(selected))
    for field, extractor in (("post_seed_candidates_to_repair", lambda r: r["repair"]["post_seed_charged_candidates"]),
                             ("feedback_to_repair_s", lambda r: r["repair"]["seed_feedback_to_repair_feedback_s"]),
                             ("run_wall_s", lambda r: r["wall_s"]), ("tool_calls", lambda r: r["tool_calls"])):
        population = repairs if field in ("post_seed_candidates_to_repair", "feedback_to_repair_s") else complete
        values = [extractor(run) for run in population if number(extractor(run))]
        result[field] = dict(n=len(values), mean=statistics.mean(values) if values else None,
                             median=statistics.median(values) if values else None,
                             total=sum(values) if values else None)
    result["tokens"] = {}
    for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
        values = [(run["transcript"]["usage"] or {}).get(field) for run in observed]
        known = [value for value in values if type(value) is int and value >= 0]
        result["tokens"][field] = dict(known_sessions=len(known), observed_sessions=len(observed),
                                      known_total=sum(known) if known else None,
                                      total=sum(known) if known and len(known) == len(values) else None)
    return result


def collect_report(results):
    results = Path(results)
    errors, found = [], defaultdict(list)
    attempt = read_json(results / "attempt.json", errors) or {}
    declared = attempt.get("expected_matrix")
    if not isinstance(declared, list) or not all(isinstance(item, dict) for item in declared):
        errors.append("attempt missing explicit expected_matrix")
    elif [key(item) for item in declared] != [key(item) for item in EXPECTED]:
        errors.append("attempt expected_matrix differs from frozen 12-session matrix/order")
    for path in sorted(results.glob("*/run.json")):
        config = read_json(path, errors)
        if isinstance(config, dict):
            found[key(config)].append(analyze_run(path.parent, config))
    runs = []
    for expected in EXPECTED:
        matches = found.pop(key(expected), [])
        if not matches:
            runs.append(dict(**expected, observed=False, protocol_complete=False,
                             errors=["session missing"], repair=None, final_selection=None))
        else:
            if len(matches) > 1:
                errors.append(f"duplicate protocol cell: {key(expected)}")
                for run in matches:
                    run["protocol_complete"] = False
                    run["errors"].append("duplicate protocol cell")
            runs.extend(matches)
    unexpected = [run for matches in found.values() for run in matches]
    if unexpected:
        errors.append("unexpected sessions outside frozen matrix")
    protocol_path = Path(__file__).with_name("repair_protocol.md")
    return dict(schema_version=1, results_root=str(results), profile="repair", expected_sessions=12,
                observed_sessions=sum(run["observed"] for run in runs),
                protocol_complete=not errors and all(run["protocol_complete"] for run in runs),
                protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest() if protocol_path.exists() else None,
                errors=errors, runs=runs, unexpected_runs=unexpected,
                arms={arm: aggregate(runs, arm) for arm in "ABC"}, limitations=LIMITATIONS)


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown(data):
    lines = ["# T4 single-round adaptive repair experiment", "",
             f"Observed sessions: {data['observed_sessions']} / 12. Protocol complete: {data['protocol_complete']}.",
             "Protocol completion and repair success are separate. Missing sessions and unknown values are never converted to successful zero-cost runs.",
             "Iteration is zero-based; candidate cost excludes the seed and includes charged failed attempts. Repair time runs from the seed's tool feedback to the first later numeric-pass/equivalent feedback.",
             "", "| Kernel | Seed recipe | Arm | Protocol | Seed truth / visible | Repair iteration / charged candidates | Feedback-to-repair s | Final correct | Tools | Wall s |",
             "| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: |"]
    for run in data["runs"]:
        prefix = f"| {run['workload']} | {run['repair_case']} | {run['arm']} |"
        if not run["observed"]:
            lines.append(prefix + " missing | — | — | — | — | — | — |")
            continue
        visible = run["seed"]["agent_visible_verifier"]
        visibility = "hidden" if visible is None else json.dumps(visible, ensure_ascii=False).replace("|", "\\|")
        repair = run["repair"]
        progress = (f"{repair['iteration_zero_based']} / {repair['post_seed_charged_candidates']}"
                    if repair["observed"] else "censored (no repair observed)")
        lines.append(prefix + f" {run['protocol_complete']} | {run['seed']['verdict']} / {visibility} | {progress} | "
                     f"{display(repair['seed_feedback_to_repair_feedback_s'])} | {display(run['final_selection']['ground_truth_correct'])} | "
                     f"{run['tool_calls']} | {display(run['wall_s'])} |")
    lines.extend(["", "## Arm aggregates", "",
                  "Repair rates use protocol-complete sessions; final correctness uses observed final selections among those sessions. All denominators are explicit. Repair means exclude censored runs and are conditional descriptive values, not a ranking.", "",
                  "| Arm | Observed / expected | Protocol complete | Repaired / eligible | Censored | Correct / observed selections | Mean repair candidates (n) | Mean repair seconds (n) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
    for arm, item in data["arms"].items():
        cost, elapsed = item["post_seed_candidates_to_repair"], item["feedback_to_repair_s"]
        lines.append(f"| {arm} | {item['observed_sessions']} / 4 | {item['protocol_complete_sessions']} | "
                     f"{item['repaired_sessions']} / {item['repair_rate_denominator']} | {item['censored_sessions']} | "
                     f"{item['correct_final_selections']} / {item['final_selection_denominator']} | "
                     f"{display(cost['mean'])} ({cost['n']}) | {display(elapsed['mean'])} ({elapsed['n']}) |")
    lines.extend(["", "## Resource observations", "",
                  "Token totals cover observed sessions, including partial runs, only when CLI usage is present. Cached input tokens are a subset of input tokens and are not added again. Model routing remains unknown when the CLI does not echo it.", "",
                  "| Arm | Input tokens (known / observed) | Cached input | Output tokens | Protocol-complete tool calls | Protocol-complete wall s |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for arm, item in data["arms"].items():
        tokens = item["tokens"]
        inp = tokens["input_tokens"]
        lines.append(f"| {arm} | {display(inp['known_total'])} ({inp['known_sessions']} / {inp['observed_sessions']}) | "
                     f"{display(tokens['cached_input_tokens']['known_total'])} | {display(tokens['output_tokens']['known_total'])} | "
                     f"{display(item['tool_calls']['total'])} | {display(item['run_wall_s']['total'])} |")
    issues = list(data["errors"])
    for run in data["runs"]:
        issues.extend(f"{run['workload']}/{run['repair_case']}/{run['arm']}: {error}" for error in run["errors"])
        issues.extend(f"{run['workload']}/{run['repair_case']}/{run['arm']}: {warning}" for warning in run.get("warnings", []))
    if issues:
        lines.extend(["", "## Evidence issues", ""] + ["- " + issue for issue in issues])
    lines.extend(["", "## Interpretation limits", ""] + ["- " + item for item in data["limitations"]])
    return "\n".join(lines) + "\n"


def write_report(results, out):
    data = collect_report(results)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "repair_report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "repair_report.md").write_text(markdown(data), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="One frozen repair attempt root")
    parser.add_argument("--out", type=Path, required=True, help="Directory for JSON and Markdown reports")
    args = parser.parse_args(argv)
    data = write_report(args.results, args.out)
    print(json.dumps(dict(out=str(args.out), protocol_complete=data["protocol_complete"], observed_sessions=data["observed_sessions"])))


if __name__ == "__main__":
    main()
