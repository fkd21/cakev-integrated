"""Independent descriptive report for the 72-session diverse repair experiment."""
from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.diverse_evidence import (TASKS, CONDITIONS, BUDGET, Evidence, digest, finite,
                                    expected_matrix, load_preflight)
from tools.audit_diverse_runs import audit_run


def cell_key(row):
    return tuple(row.get(field) for field in ("task_id", "condition", "repeat"))


def summary(values):
    known = [value for value in values if finite(value)]
    return dict(n=len(known), observations=len(values), mean=statistics.mean(known) if known else None,
                median=statistics.median(known) if known else None,
                known_total=sum(known) if known else None,
                total=sum(known) if known and len(known) == len(values) else None)


def aggregate(runs, expected_count):
    observed = [run for run in runs if run.get("observed")]
    valid = [run for run in observed if run.get("protocol_complete")]
    repaired = [run for run in valid if run.get("repair", {}).get("observed")]
    result = dict(expected_sessions=expected_count, observed_sessions=len(observed),
                  protocol_complete_sessions=len(valid), missing_sessions=sum(not run.get("observed") for run in runs),
                  incomplete_or_invalid_observed_sessions=len(observed) - len(valid),
                  repaired_sessions=len(repaired), censored_sessions=len(valid) - len(repaired),
                  repair_rate_denominator=len(valid), repair_rate=len(repaired) / len(valid) if valid else None,
                  correct_final_selections=sum(run.get("selected_correct") is True for run in valid),
                  incorrect_final_selections=sum((run.get("final_selection") or {}).get("correctness") == "incorrect" for run in valid),
                  unknown_final_selections=sum((run.get("final_selection") or {}).get("correctness") == "unknown" for run in valid),
                  no_accepted_candidate=sum((run.get("final_selection") or {}).get("outcome") == "no_accepted_candidate" for run in valid),
                  success_by_k=[dict(candidate_attempts_including_seed=k,
                        successes=sum(run["repair"]["observed"] and run["repair"]["attempts_including_seed"] <= k for run in valid),
                        denominator=len(valid)) for k in range(1, BUDGET + 1)])
    result["post_seed_attempts_to_repair"] = summary([run["repair"]["post_seed_attempts"] for run in repaired])
    result["restricted_mean_post_seed_attempts_cap4"] = summary([
        run["repair"]["post_seed_attempts"] if run["repair"]["observed"] else BUDGET - 1 for run in valid])
    result["feedback_to_repair_s"] = summary([run["repair"].get("seed_feedback_to_repair_feedback_s") for run in repaired])
    result["conditional_excess_attempts"] = summary([run["repair"].get("excess_attempts") for run in repaired])
    result["capped_excess_attempts"] = summary([
        (run["repair"]["post_seed_attempts"] if run["repair"]["observed"] else 4) - run["shortest_screened_repair_edits"]
        for run in valid if run.get("shortest_screened_repair_edits") is not None])
    result["resources"] = {field: summary([run.get(field) for run in observed]) for field in (
        "candidate_attempts", "full_evaluations", "full_evaluations_completed", "prechecks", "blocked_attempts", "verifier_calls",
        "tool_calls", "tool_calls_charged", "cache_hits", "wall_s", "precheck_wall_s", "full_evaluation_wall_s")}
    result["tokens"] = {}
    result["diagnostic_opportunities"] = {field: sum((run.get("diagnostic_opportunities") or {}).get(field, 0) for run in observed)
        for field in ("total", "concrete_bug_results", "unresolved_results", "diagnostic_records_exposed", "sessions_with_opportunity")}
    for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
        values = [((run.get("transcript") or {}).get("usage") or {}).get(field) for run in observed]
        known = [value for value in values if type(value) is int and value >= 0]
        result["tokens"][field] = dict(known_sessions=len(known), observed_sessions=len(values),
                                      known_total=sum(known) if known else None,
                                      total=sum(known) if known and len(known) == len(values) else None)
    return result


def collect_report(results, preflight):
    results, evidence, errors = Path(results), Evidence(), []
    table = load_preflight(preflight, evidence)
    errors.extend(table["errors"])
    attempt = evidence.json(results / "attempt.json", errors) or {}
    expected = expected_matrix()
    if attempt.get("expected_matrix") != expected:
        errors.append("attempt matrix/order differs from frozen 72-cell matrix")
    for field, value in (("profile", "diverse_repair"), ("target", "sm_75"),
                         ("preflight_sha256", table["sha256"]),
                         ("protocol_sha256", table["data"].get("protocol_sha256")),
                         ("arms", list(CONDITIONS)), ("repeats", 3), ("budget", 5),
                         ("min_candidates", 0), ("max_tool_calls", 24), ("timeout", 900)):
        if attempt.get(field) != value:
            errors.append("attempt protocol mismatch: " + field)
    attempt_valid = not errors
    found = defaultdict(list)
    for path in sorted(results.glob("*/run.json")):
        config = evidence.json(path, errors) or {}
        run = audit_run(path.parent, table=table)
        task_info = next((item for item in table["seed_checks"] if item["task_id"] == config.get("task_id")), None)
        if task_info:
            run["seed_stratum"] = "numeric_visible" if task_info["seed_numeric_pass"] is False else "verifier_only"
            run["shortest_screened_repair_edits"] = task_info["shortest_screened_repair_edits"]
            if run.get("repair", {}).get("observed"):
                run["repair"]["excess_attempts"] = run["repair"]["post_seed_attempts"] - task_info["shortest_screened_repair_edits"]
        for name, provenance in run.pop("provenance", {}).items():
            evidence.files[name] = provenance
        if not attempt_valid:
            run["passed"] = run["protocol_complete"] = False
            run["errors"].append("attempt/preflight metadata invalid")
        found[cell_key(config)].append(run)
    runs = []
    for cell in expected:
        matches = found.pop(cell_key(cell), [])
        if not matches:
            runs.append(dict(cell, observed=False, protocol_complete=False, passed=False, errors=["session missing"]))
        else:
            if len(matches) > 1:
                errors.append("duplicate protocol cell: " + str(cell_key(cell)))
                for run in matches:
                    run["passed"] = run["protocol_complete"] = False
                    run["errors"].append("duplicate protocol cell")
            runs.extend(matches)
    unexpected = [run for matches in found.values() for run in matches]
    if unexpected:
        errors.append("sessions outside frozen matrix")
    conditions = {condition: aggregate([run for run in runs if run.get("condition") == condition], 18)
                  for condition in CONDITIONS}
    cases = {f"{task}/{condition}": aggregate([run for run in runs if
                  (run.get("task_id"), run.get("condition")) == (task, condition)], 3)
             for task, condition in itertools.product(TASKS, CONDITIONS)}
    strata = {}
    for stratum, condition in itertools.product(("numeric_visible", "verifier_only"), CONDITIONS):
        task_ids = {item["task_id"] for item in table["seed_checks"] if
                    ("numeric_visible" if item["seed_numeric_pass"] is False else "verifier_only") == stratum}
        strata[f"{stratum}/{condition}"] = aggregate([
            run for run in runs if run.get("task_id") in task_ids and run.get("condition") == condition], len(task_ids) * 3)
    paired = {}
    by_key = {cell_key(run): run for run in runs if run.get("protocol_complete")}
    for arm in ("B", "C"):
        pairs = []
        for task, repeat in itertools.product(TASKS, range(3)):
            simple, v2 = by_key.get((task, arm + "_simple", repeat)), by_key.get((task, arm + "_v2", repeat))
            if simple and v2:
                left = simple["repair"]["post_seed_attempts"] if simple["repair"]["observed"] else 4
                right = v2["repair"]["post_seed_attempts"] if v2["repair"]["observed"] else 4
                pairs.append(dict(task_id=task, repeat=repeat,
                    simple_repaired=simple["repair"]["observed"], v2_repaired=v2["repair"]["observed"],
                    v2_minus_simple_capped_attempts=right - left,
                    v2_minus_simple_full_evaluations=v2["full_evaluations"] - simple["full_evaluations"]))
        paired[arm] = dict(pairs=pairs, complete_pairs=len(pairs), expected_pairs=18,
            v2_only_repairs=sum(pair["v2_repaired"] and not pair["simple_repaired"] for pair in pairs),
            simple_only_repairs=sum(pair["simple_repaired"] and not pair["v2_repaired"] for pair in pairs),
            mean_v2_minus_simple_capped_attempts=statistics.mean(pair["v2_minus_simple_capped_attempts"] for pair in pairs) if pairs else None)
    return dict(schema_version=1, profile="diverse_repair", target="sm_75", results_root=str(results),
        expected_sessions=len(expected), observed_sessions=sum(run.get("observed", False) for run in runs),
        protocol_complete=not errors and all(run["protocol_complete"] for run in runs),
        errors=errors, runs=runs, unexpected_runs=unexpected, conditions=conditions, cases=cases, strata=strata,
        task_metadata=table["seed_checks"],
        paired_v2_vs_simple=paired, preflight_path=table["path"], preflight_sha256=table["sha256"],
        protocol_sha256=table["data"].get("protocol_sha256"), execution_source_sha256=table["data"].get("source_sha256"),
        provenance=evidence.files, analysis_source_sha256={name: digest(Path(__file__).with_name(name)) for name in (
            "summarize_diverse_results.py", "audit_diverse_runs.py", "diverse_evidence.py", "diverse_feedback_audit.py")},
        notes=["Admission and early success require real numerical pass and Volta equivalence; injected labels are ignored.",
               "A blocked selected node consumes an attempt but does not become a full-evaluation parent.",
               "Candidate attempts, GPU pipeline evaluations, common bounds prechecks, verifier invocations and calls have separate counts.",
               "Success rates use protocol-complete sessions, with missing/invalid counts explicit; all observed resource costs are retained.",
               "Cached input tokens are included in total input tokens. Missing token metadata remains unknown.",
               "Unsuccessful complete sessions are censored at four post-seed attempts; capped means must be read alongside success rates.",
               "Pairs match task and repetition, not the uncontrolled model sampling seed. Historical experiments remain separate."])


def markdown(data):
    lines = ["# Diverse task repair study", "", f"Observed {data['observed_sessions']}/{data['expected_sessions']} sessions; protocol complete: {data['protocol_complete']}.",
             "", "| Condition | Complete / expected | Repairs | No accepted | Missing / invalid |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for condition, item in data["conditions"].items():
        lines.append(f"| {condition} | {item['protocol_complete_sessions']}/{item['expected_sessions']} | {item['repaired_sessions']} | {item['no_accepted_candidate']} | {item['missing_sessions']}/{item['incomplete_or_invalid_observed_sessions']} |")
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
    (out / "diverse_report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (out / "diverse_report.md").write_text(markdown(data), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = write_report(args.results, args.preflight, args.out)
    print(json.dumps({key: report[key] for key in ("observed_sessions", "expected_sessions", "protocol_complete", "errors")}))
    return 0 if report["protocol_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
