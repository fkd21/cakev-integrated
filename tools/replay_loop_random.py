"""Replay feedback-blind random search over a real 128-node hard-domain GPU preflight table.

No GPU or model is called. R-V applies the same real verification gate as all four agent conditions.
Trial counts are offline policy replays.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.loop_repair_evidence import (BUDGET, SEEDS, WORKLOADS, adjacent,
                                        admitted, all_nodes, digest, latency,
                                        load_preflight, node_key, outcome)


def trajectory(seed, rng, budget=BUDGET):
    """Uniform unique frontier nodes; earliest visited adjacent parent.

    This function receives no evaluator, row, verdict, latency or acceptance data.
    Changing those observations therefore cannot change the proposed path.
    """
    visited = [dict(seed)]
    result = [{"iteration": 0, "node": dict(seed), "parent_iteration": None,
               "frontier_size": None, "draw_index": None}]
    universe = all_nodes()
    while len(visited) < budget:
        seen = {node_key(node) for node in visited}
        frontier = sorted((node for node in universe if node_key(node) not in seen and
                           any(adjacent(parent, node) for parent in visited)), key=node_key)
        if not frontier:
            raise ValueError("frontier exhausted before frozen candidate budget")
        draw = rng.randrange(len(frontier))
        node = frontier[draw]
        parent = next(i for i, previous in enumerate(visited) if adjacent(previous, node))
        result.append({"iteration": len(visited), "node": dict(node), "parent_iteration": parent,
                       "frontier_size": len(frontier), "draw_index": draw})
        visited.append(node)
    return result


def trial_seed(master_seed, workload, case, trial):
    payload = f"loop-repair-random-v1|{master_seed}|{workload}|{case}|{trial}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def replay_one(table, workload, case, trial, master_seed):
    rng_seed = trial_seed(master_seed, workload, case, trial)
    path = trajectory(SEEDS[case], random.Random(rng_seed))
    entries = [table["nodes"][(workload, node_key(step["node"]))] for step in path]
    if outcome(entries[0]["record"]) != "incorrect":
        raise ValueError(f"{workload}/{case}: prescribed seed is not a confirmed real failure")
    for step, entry in zip(path, entries):
        step.update(candidate_id=entry["candidate_id"], outcome=outcome(entry["record"]),
                    source=entry["source"], preflight_median_us=latency(entry["record"]))
        parent = step["parent_iteration"]
        step["parent_candidate_id"] = entries[parent]["candidate_id"] if parent is not None else None
    first = next((step["iteration"] for step in path[1:] if step["outcome"] == "correct"), None)
    selections = {}
    for policy in ("R-V",):
        eligible = [i for i, entry in enumerate(entries) if admitted(entry["record"], policy)]
        # The real A-style preflight times every numerically passing node.
        selected = min(eligible, key=lambda i: (latency(entries[i]["record"]), i)) if eligible else None
        selections[policy] = {
            "outcome": "selected" if selected is not None else "no_accepted_candidate",
            "candidate_id": entries[selected]["candidate_id"] if selected is not None else None,
            "selected_iteration": selected,
            "correctness": path[selected]["outcome"] if selected is not None else None,
            "accepted_candidates": len(eligible),
        }
    return {"workload": workload, "repair_case": case, "trial": trial,
            "paired_display_repeat": trial if trial < 3 else None,
            "rng_seed": str(rng_seed), "candidates_evaluated": len(path), "path": path,
            "repair": {"observed": first is not None, "censored": first is None,
                       "post_seed_candidates": first, "censored_at_post_seed_candidates": BUDGET - 1 if first is None else None},
            "selections": selections}


def summarize(trials):
    result = {}
    for workload in WORKLOADS:
        for case in SEEDS:
            subset = [trial for trial in trials if trial["workload"] == workload and trial["repair_case"] == case]
            key = f"{workload}/{case}"
            costs = [trial["repair"]["post_seed_candidates"] for trial in subset if trial["repair"]["observed"]]
            result[key] = {
                "offline_trajectories": len(subset),
                "success_by_k": [{"candidates_including_seed": k,
                                  "successes": sum(any(step["outcome"] == "correct" for step in trial["path"][:k]) for trial in subset),
                                  "denominator": len(subset)} for k in range(1, BUDGET + 1)],
                "repair": {"observed": len(costs), "censored": len(subset) - len(costs),
                           "conditional_post_seed_candidates_mean": statistics.mean(costs) if costs else None,
                           "conditional_post_seed_candidates_n": len(costs)},
                "policies": {},
            }
            for policy in ("R-V",):
                selections = [trial["selections"][policy] for trial in subset]
                counts = Counter(selection["correctness"] for selection in selections)
                result[key]["policies"][policy] = {
                    "correct_final_selections": counts["correct"],
                    "incorrect_final_selections": counts["incorrect"],
                    "unknown_final_selections": counts["unknown"],
                    "no_accepted_candidate": counts[None],
                    "denominator": len(subset),
                    "correct_final_rate": counts["correct"] / len(subset) if subset else None,
                }
    return result


def replay(preflight, out, trials_per_case=1000, master_seed=20261205):
    if type(trials_per_case) is not int or trials_per_case < 1:
        raise ValueError("trials_per_case must be positive")
    table = load_preflight(preflight)
    if not table["valid"]:
        raise ValueError("invalid preflight evidence:\n" + "\n".join(table["errors"]))
    trials = [replay_one(table, workload, case, trial, master_seed)
              for workload in WORKLOADS for case in SEEDS for trial in range(trials_per_case)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "loop_random_trajectories.jsonl"
    ledger.write_text("".join(json.dumps(trial, sort_keys=True) + "\n" for trial in trials), encoding="utf-8")
    report = {
        "schema_version": 1, "profile": "loop_repair_random_replay", "execution_kind": "offline_replay",
        "target": table["data"]["target"], "gpu_evaluations_added": 0, "model_sessions_added": 0,
        "preflight_path": table["path"], "preflight_sha256": table["sha256"],
        "protocol_sha256": table["data"]["protocol_sha256"], "source_sha256": table["data"]["source_sha256"],
        "master_seed": master_seed, "trials_per_case": trials_per_case, "candidate_budget_including_seed": BUDGET,
        "sampling": "uniform unique unvisited frontier nodes; earliest visited adjacent parent",
        "selection": "minimum preflight median latency among admitted visited nodes; earliest visit breaks ties",
        "policies": {"R-V": "numerical pass plus real Volta equivalent"},
        "shared_trajectories": True, "python": platform.python_version(), "cases": summarize(trials),
        "trajectory_ledger": {"path": ledger.name, "sha256": digest(ledger), "records": len(trials)},
        "provenance": table["evidence"].files,
        "analysis_source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                   ("replay_loop_random.py", "loop_repair_evidence.py")},
        "notes": ["Replays reuse one real evaluation per node; they are not new GPU or model sessions.",
                  "All four agent conditions share the same feedback-blind random gate baseline R-V.",
                  "Agent final selections come from finish; random selections use preflight latency.",
                  "First-repair means condition on observed repairs; censored costs remain null."],
    }
    (out / "loop_random_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Offline random policy replay", "",
             f"{len(trials)} offline trajectories; zero added GPU evaluations or model sessions. Each trajectory visits five nodes including the seed.",
             "R-V requires numerical pass plus real Volta equivalence and uses feedback-blind proposals.", "",
             "| Case | Offline trajectories | Repaired | R-V correct final |",
             "| --- | ---: | ---: | ---: |"]
    for case, item in report["cases"].items():
        lines.append(f"| {case} | {item['offline_trajectories']} | {item['repair']['observed']} | "
                     f"{item['policies']['R-V']['correct_final_selections']} |")
    lines.extend(["", *report["notes"], "", f"Preflight SHA256: `{table['sha256']}`."])
    (out / "loop_random_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials-per-case", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)
    try:
        report = replay(args.preflight, args.out, args.trials_per_case, args.seed)
    except ValueError as exc:
        parser.exit(2, str(exc) + "\n")
    print(json.dumps({"out": str(args.out), "offline_trajectories": report["trajectory_ledger"]["records"],
                      "gpu_evaluations_added": 0, "model_sessions_added": 0}))


if __name__ == "__main__":
    main()
