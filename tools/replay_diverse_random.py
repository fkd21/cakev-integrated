"""Feedback-blind random replay with charged bounds blocks and genuine early stopping."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.diverse_evidence import (TASKS, BUDGET, adjacent, all_nodes, bounds_screen,
    digest, load_preflight, node_key, outcome, seed_node)


def trial_seed(master_seed, task_id, trial):
    value = f"diverse-random-v1|{master_seed}|{task_id}|{trial}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest(), "big")


def replay_one(table, task_id, trial, master_seed):
    seed = trial_seed(master_seed, task_id, trial)
    rng, path, evaluated, attempted = random.Random(seed), [], [], set()
    universe = all_nodes(task_id)
    for iteration in range(BUDGET):
        if iteration == 0:
            node, parent, frontier_size, draw = seed_node(task_id), None, None, None
        else:
            frontier = sorted((node for node in universe if node_key(node) not in attempted and
                any(adjacent(step["node"], node) for step in evaluated)), key=node_key)
            if not frontier:
                raise ValueError("fully evaluated frontier exhausted before budget/success")
            draw = rng.randrange(len(frontier))
            node, frontier_size = frontier[draw], len(frontier)
            parent = next(step for step in evaluated if adjacent(step["node"], node))
        screened = bounds_screen(parent["node"] if parent else None, node)
        attempted.add(node_key(node))
        entry = table["nodes"][node_key(node)]
        result = "precheck_blocked" if screened["blocked"] else outcome(entry["record"])
        step = dict(iteration=iteration, node=node, candidate_id=entry["candidate_id"],
                    parent_iteration=parent["iteration"] if parent else None,
                    parent_candidate_id=parent["candidate_id"] if parent else None,
                    frontier_size=frontier_size, draw_index=draw,
                    precheck=screened, full_evaluation=not screened["blocked"], outcome=result,
                    source=entry["source"] if not screened["blocked"] else None)
        path.append(step)
        if not screened["blocked"]:
            evaluated.append(step)
        if result == "correct":
            break
    first = next((step for step in path if step["outcome"] == "correct"), None)
    return dict(task_id=task_id, workload=TASKS[task_id]["workload"], trial=trial, rng_seed=str(seed), path=path,
        candidate_attempts=len(path), full_evaluations=len(evaluated), prechecks=len(path),
        blocked_attempts=sum(step["precheck"]["blocked"] for step in path),
        verifier_calls=sum(bool(table["nodes"][node_key(step["node"])]["record"].get("verifier")) for step in evaluated),
        repair=dict(observed=first is not None, censored=first is None,
                    attempts_including_seed=first["iteration"] + 1 if first else None,
                    post_seed_attempts=first["iteration"] if first else None,
                    censored_at_post_seed_attempts=len(path) - 1 if first is None else None),
        selection=dict(outcome="selected" if first else "no_accepted_candidate",
                       candidate_id=first["candidate_id"] if first else None,
                       correctness="correct" if first else None),
        stop_reason="first_verified_repair" if first else "candidate_attempt_budget_exhausted")


def summarize(trials):
    cases = {}
    for task_id in TASKS:
        subset = [trial for trial in trials if trial["task_id"] == task_id]
        costs = [trial["repair"]["post_seed_attempts"] for trial in subset if trial["repair"]["observed"]]
        cases[task_id] = dict(offline_trajectories=len(subset), repairs=len(costs), censored=len(subset) - len(costs),
            conditional_post_seed_attempts_mean=statistics.mean(costs) if costs else None,
            restricted_mean_post_seed_attempts_cap4=statistics.mean(
                trial["repair"]["post_seed_attempts"] if trial["repair"]["observed"] else 4 for trial in subset),
            success_by_k=[dict(candidate_attempts_including_seed=k,
                successes=sum(trial["repair"]["observed"] and trial["repair"]["attempts_including_seed"] <= k for trial in subset),
                denominator=len(subset)) for k in range(1, BUDGET + 1)],
            replay_resource_counts={field: dict(total=sum(trial[field] for trial in subset),
                mean=statistics.mean(trial[field] for trial in subset)) for field in (
                    "candidate_attempts", "full_evaluations", "prechecks", "blocked_attempts", "verifier_calls")})
    return cases


def replay(preflight, out, trials_per_task=1000, master_seed=20261205):
    if type(trials_per_task) is not int or trials_per_task < 1:
        raise ValueError("trials_per_task must be positive")
    table = load_preflight(preflight)
    if not table["valid"]:
        raise ValueError("invalid real diverse preflight:\n" + "\n".join(table["errors"]))
    trials = [replay_one(table, task, trial, master_seed) for task in TASKS for trial in range(trials_per_task)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "diverse_random_trajectories.jsonl"
    ledger.write_text("".join(json.dumps(trial, sort_keys=True) + "\n" for trial in trials), encoding="utf-8")
    report = dict(schema_version=1, profile="diverse_repair_random_replay", execution_kind="offline_replay",
        target=table["data"]["target"], gpu_evaluations_added=0, model_sessions_added=0,
        preflight_path=table["path"], preflight_sha256=table["sha256"], protocol_sha256=table["data"]["protocol_sha256"],
        source_sha256=table["data"]["source_sha256"], master_seed=master_seed, trials_per_task=trials_per_task,
        candidate_attempt_budget_including_seed=BUDGET,
        sampling="uniform distinct unattempted frontier nodes adjacent to fully evaluated parents; earliest evaluated adjacent parent",
        screening="common selected-node finite bounds regression screen; blocked nodes consume an attempt and are not parents",
        selection="automatic first numerical-pass and Volta-equivalent candidate; otherwise unsuccessful at attempt limit",
        policies={"R-V": "same common bounds screen, numerical pass and real Volta equivalent; early stop"},
        cases=summarize(trials), python=platform.python_version(),
        trajectory_ledger=dict(path=ledger.name, sha256=digest(ledger), records=len(trials)), provenance=table["evidence"].files,
        analysis_source_sha256={name: digest(Path(__file__).with_name(name)) for name in ("replay_diverse_random.py", "diverse_evidence.py")},
        notes=["Replays reuse a frozen real-GPU outcome per node; no model/GPU work is added.",
               "Bounds screening is computed from public source addresses, never an outcome lookup.",
               "Only chosen full evaluations consult the preflight outcome table; unselected nodes are not screened.",
               "Proposal draws ignore outcomes except the required first-success stopping rule.",
               "Resource counts are simulated policy operations; do not compare replay wall time or tokens with agents."])
    report["task_metadata"] = table["seed_checks"]
    for task in table["seed_checks"]:
        case = report["cases"][task["task_id"]]
        distance = task["shortest_screened_repair_edits"]
        case["seed_stratum"] = "numeric_visible" if task["seed_numeric_pass"] is False else "verifier_only"
        case["shortest_screened_repair_edits"] = distance
        conditional = case["conditional_post_seed_attempts_mean"]
        case["conditional_excess_attempts_mean"] = conditional - distance if conditional is not None else None
        case["capped_excess_attempts_mean"] = case["restricted_mean_post_seed_attempts_cap4"] - distance
    (out / "diverse_random_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Diverse random replay", "", f"{len(trials)} offline trajectories, no added GPU/model sessions.",
             "", "| Task | Repaired / trajectories | Capped post-seed attempts |", "| --- | ---: | ---: |"]
    for task, case in report["cases"].items():
        lines.append(f"| {task} | {case['repairs']}/{case['offline_trajectories']} | {case['restricted_mean_post_seed_attempts_cap4']:.4f} |")
    lines += ["", *report["notes"]]
    (out / "diverse_random_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials-per-task", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)
    report = replay(args.preflight, args.out, args.trials_per_task, args.seed)
    print(json.dumps({"offline_trajectories": report["trajectory_ledger"]["records"], "gpu_evaluations_added": 0}))


if __name__ == "__main__":
    main()
