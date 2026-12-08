"""Build four-condition repair figures from audited reports and saved replay paths.

No model or GPU is called. This script writes only loop_repair_* artifacts and
keeps the preceding three-arm experiment and its figures separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

BUDGET, CAP = 5, 4
CONDITIONS = ("B_old", "C_old", "B_new", "C_new")
WORKLOADS = ("f32_add", "f32_mul")
CASES = ("case_1", "case_2")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_repair(path):
    check(len(path) == BUDGET, "complete trajectory must contain five evaluated candidates")
    check([step.get("iteration") for step in path] == list(range(BUDGET)), "nonconsecutive trajectory")
    check(path[0].get("outcome") == "incorrect", "seed lacks an observed failure")
    return next((step["iteration"] for step in path[1:] if step.get("outcome") == "correct"), None)


def capped(row):
    return row["cost"] if row["cost"] is not None else CAP


def summarize(rows):
    costs = [row["cost"] for row in rows]
    successes = [cost for cost in costs if cost is not None]
    finals = Counter(row["final_correctness"] for row in rows)
    return dict(denominator=len(rows), repaired=len(successes), censored=len(rows) - len(successes),
                first_repair_new_evaluations=costs, censoring_new_evaluations=CAP,
                conditional_first_repair_mean=statistics.mean(successes) if successes else None,
                restricted_mean_new_evaluations_cap_4=statistics.mean([capped(row) for row in rows]) if rows else None,
                correct_final=finals["correct"], incorrect_final=finals["incorrect"],
                unknown_final=finals["unknown"], no_accepted_candidate=finals[None],
                success_by_k=[dict(candidates_including_seed=k,
                    successes=sum(cost is not None and cost < k for cost in costs), denominator=len(rows))
                    for k in range(1, BUDGET + 1)])


def resource_values(values, integer=False):
    for value in values:
        check(value is None or ((type(value) is int if integer else type(value) in (int, float))
                               and math.isfinite(value) and value >= 0), "invalid recorded resource value")
    known = [value for value in values if value is not None]
    return dict(observed_sessions=len(values), known_sessions=len(known),
                known_total=sum(known) if known else None,
                total=sum(known) if known and len(known) == len(values) else None,
                mean=statistics.mean(known) if known else None)


def resources(runs):
    observed = [run for run in runs if run.get("observed")]
    result = {"wall_s": resource_values([run.get("wall_s") for run in observed]),
              "tool_calls": resource_values([run.get("tool_calls") for run in observed], integer=True)}
    usage = [(run.get("transcript") or {}).get("usage") or {} for run in observed]
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        result[key] = resource_values([item.get(key) for item in usage], integer=True)
    uncached = []
    for item in usage:
        total, cached = item.get("input_tokens"), item.get("cached_input_tokens")
        check(total is None or cached is None or cached <= total, "cached tokens exceed input tokens")
        uncached.append(total - cached if total is not None and cached is not None else None)
    result["uncached_input_tokens"] = resource_values(uncached, integer=True)
    result["behavior"] = {key: resource_values([(run.get("behavior") or {}).get(key) for run in observed], integer=True)
                          for key in ("successful_submissions", "duplicate_submissions", "invalid_submissions",
                                      "comparisons", "alternatives_recorded")}
    return result


def factorial_contrasts(rows):
    """Matched task/repeat contrasts; these are not controlled model RNG pairs."""
    by_cell = {(row["workload"], row["case"], row["repeat"], row["policy"]): row for row in rows}
    blocks = [(workload, case, repeat) for workload in WORKLOADS for case in CASES for repeat in range(3)]

    def pair(left, right):
        values = []
        for block in blocks:
            a, b = by_cell.get((*block, left)), by_cell.get((*block, right))
            if a is not None and b is not None:
                values.append(dict(workload=block[0], repair_case=block[1], repeat=block[2],
                                   capped_cost_difference=capped(a) - capped(b),
                                   repair_difference=int(a["cost"] is not None) - int(b["cost"] is not None)))
        return dict(comparison=f"{left} - {right}", complete_pairs=len(values), expected_pairs=len(blocks),
                    mean_capped_cost_difference=statistics.mean([v["capped_cost_difference"] for v in values]) if values else None,
                    mean_repair_rate_difference=statistics.mean([v["repair_difference"] for v in values]) if values else None,
                    pairs=values)

    result = {"diagnostic_old": pair("C_old", "B_old"), "diagnostic_new": pair("C_new", "B_new"),
              "loop_B": pair("B_new", "B_old"), "loop_C": pair("C_new", "C_old")}
    complete = []
    for block in blocks:
        group = {condition: by_cell.get((*block, condition)) for condition in CONDITIONS}
        if all(row is not None for row in group.values()):
            sign = {"C_new": 1, "B_new": -1, "C_old": -1, "B_old": 1}
            complete.append(dict(workload=block[0], repair_case=block[1], repeat=block[2],
                capped_cost_difference=sum(sign[key] * capped(row) for key, row in group.items()),
                repair_difference=sum(sign[key] * int(row["cost"] is not None) for key, row in group.items())))
    result["interaction"] = dict(comparison="(C_new - B_new) - (C_old - B_old)", complete_blocks=len(complete),
        expected_blocks=len(blocks),
        mean_capped_cost_difference=statistics.mean([row["capped_cost_difference"] for row in complete]) if complete else None,
        mean_repair_rate_difference=statistics.mean([row["repair_difference"] for row in complete]) if complete else None,
        blocks=complete)
    return result


def collect(agent_path, random_path, allow_incomplete=False):
    agent_path, random_path = Path(agent_path), Path(random_path)
    agent, replay = read_json(agent_path), read_json(random_path)
    check(agent.get("profile") == "loop_repair", "wrong agent report profile")
    check(replay.get("profile") == "loop_repair_random_replay", "wrong random report profile")
    check(replay.get("execution_kind") == "offline_replay" and replay.get("gpu_evaluations_added") == 0
          and replay.get("model_sessions_added") == 0, "random control must be identified as offline replay")
    check(replay.get("candidate_budget_including_seed") == BUDGET, "random budget mismatch")
    for key in ("target", "preflight_sha256", "protocol_sha256"):
        check(agent.get(key) and agent[key] == replay.get(key), f"agent/random {key} mismatch")
    check(agent["target"] == "sm_75", "report target is outside the frozen T4 study")
    check(agent.get("execution_source_sha256") and agent["execution_source_sha256"] == replay.get("source_sha256"),
          "agent/random execution-source hashes mismatch")
    check(allow_incomplete or agent.get("protocol_complete") is True,
          "incomplete experiment: inspect evidence or explicitly use --allow-incomplete")
    runs = agent.get("runs", [])
    expected = Counter((w, c, policy, r) for w in WORKLOADS for c in CASES for policy in CONDITIONS for r in range(3))
    actual = Counter((run.get("workload"), run.get("repair_case"), run.get("condition"), run.get("repeat")) for run in runs)
    check(actual == expected and not agent.get("unexpected_runs"), "agent matrix has missing, duplicate or unexpected cells")
    check(agent.get("expected_sessions") == 48, "wrong declared expected-session count")
    if agent.get("protocol_complete") is True:
        check(not agent.get("errors") and all(run.get("protocol_complete") is True for run in runs),
              "report completion flag conflicts with run evidence")
    agents = []
    completion = {}
    for condition in CONDITIONS:
        subset = [run for run in runs if run["condition"] == condition]
        observed = sum(run.get("observed") is True for run in subset)
        complete = sum(run.get("protocol_complete") is True for run in subset)
        completion[condition] = dict(expected=12, observed=observed, complete=complete,
                                     missing=12 - observed, invalid_observed=observed - complete)
    for run in runs:
        if not run.get("protocol_complete"):
            continue
        check(run.get("observed") is True and not run.get("errors"), "invalid complete run")
        check(run.get("condition") == f"{run.get('arm')}_{run.get('loop')}", "feedback/loop factor mismatch")
        cost = first_repair(run["trajectory"])
        check((cost is not None) == run["repair"].get("observed") and
              cost == run["repair"].get("post_seed_charged_candidates"), "run first-repair evidence mismatch")
        final = run["final_selection"]
        check(final.get("outcome") in ("selected", "no_accepted_candidate"), "invalid final outcome")
        if final["outcome"] == "no_accepted_candidate":
            check(final.get("correctness") is None and cost is None, "no-selection outcome conflicts with verified repair")
        else:
            check(final.get("correctness") == "correct" and cost is not None,
                  "gated final selection lacks an observed verified repair")
        agents.append(dict(kind="agent_session", workload=run["workload"], case=run["repair_case"],
                           repeat=run["repeat"], policy=run["condition"], cost=cost,
                           trajectory=run["trajectory"], final_correctness=final.get("correctness")))

    metadata = replay.get("trajectory_ledger") or {}
    ledger_name = Path(metadata.get("path", ""))
    check(str(ledger_name) != "." and not ledger_name.is_absolute(), "replay ledger must have a relative path")
    ledger = (random_path.parent / ledger_name).resolve()
    check(ledger.is_relative_to(random_path.parent.resolve()), "replay ledger escapes report directory")
    check(ledger.is_file() and digest(ledger) == metadata.get("sha256"), "replay ledger hash mismatch")
    trials = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    trial_count = replay.get("trials_per_case")
    check(type(trial_count) is int and trial_count > 0, "invalid replay trial count")
    expected_trials = Counter((w, c, r) for w in WORKLOADS for c in CASES for r in range(trial_count))
    actual_trials = Counter((row.get("workload"), row.get("repair_case"), row.get("trial")) for row in trials)
    check(actual_trials == expected_trials and len(trials) == metadata.get("records"), "replay matrix/count mismatch")
    random_rows = []
    for trial in trials:
        cost = first_repair(trial["path"])
        check(cost == trial["repair"].get("post_seed_candidates"), "replay first-repair mismatch")
        final = trial["selections"]["R-V"]
        check(final.get("correctness") == ("correct" if cost is not None else None), "replay final outcome mismatch")
        random_rows.append(dict(kind="offline_replay", workload=trial["workload"], case=trial["repair_case"],
                                policy="R-V", cost=cost, trajectory=trial["path"], final_correctness=final.get("correctness")))
    rows = agents + random_rows

    def grouped(subset):
        return {policy: summarize([row for row in subset if row["policy"] == policy]) for policy in (*CONDITIONS, "R-V")}

    return dict(schema_version=1, profile="loop_repair_paper_data", target=agent["target"],
        protocol_complete=agent.get("protocol_complete") is True, completion=completion,
        expected_agent_sessions=48, complete_agent_sessions=len(agents), offline_trajectories=len(trials),
        random_gpu_evaluations_added=0, random_model_sessions_added=0, budget_including_seed=BUDGET,
        overall=grouped(rows), cases={case: grouped([row for row in rows if row["case"] == case]) for case in CASES},
        workload_cases={f"{w}/{c}": grouped([row for row in rows if row["workload"] == w and row["case"] == c])
                        for w in WORKLOADS for c in CASES},
        resources={condition: resources([run for run in runs if run["condition"] == condition]) for condition in CONDITIONS},
        factorial_contrasts=factorial_contrasts(agents),
        source_sha256={str(agent_path.resolve()): digest(agent_path), str(random_path.resolve()): digest(random_path),
                       str(ledger): digest(ledger)},
        preflight_sha256=agent["preflight_sha256"], protocol_sha256=agent["protocol_sha256"],
        execution_source_sha256=agent["execution_source_sha256"], generator_sha256=digest(__file__),
        agent_evidence_provenance=agent.get("provenance"), random_evidence_provenance=replay.get("provenance"),
        notes=["Each curve counts evaluations including the prescribed seed; complete agent sessions are the denominators.",
               "Condition completion, missing and invalid counts are retained; partial rendering requires explicit opt-in.",
               "R-V reuses one real-GPU preflight table and adds no model or GPU sessions.",
               "First-repair T counts new evaluations; failures are censored at four, never imputed repaired.",
               "A repair at the fourth new evaluation and censoring at four have equal capped cost; discovery rates distinguish them.",
               "Matched contrasts pair kernel/seed/repeat cells, not controlled model RNG seeds; negative cost and positive repair differences favor the first condition.",
               "Uncached input is input minus cached input per session; missing values remain unknown and cached input is not added twice.",
               "Resources include observed partial sessions when available; equal evaluation caps do not imply equal token use.",
               "Alternative-plan counts describe recorded schema objects, not unobserved model reasoning or executed evaluations."])


def number(value):
    return "---" if value is None else f"{value:.2f}"


def latex_table(data):
    lines = ["% Derived from audited four-condition reports; R-V is offline replay."]
    if not data["protocol_complete"]:
        lines.append(r"\textbf{Incomplete experiment: complete sessions only.}\par")
    lines.extend([r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
                  r"Condition & Found & Final & Cens. & $\mathrm{E}[\min(T,4)]$ \\", r"\midrule"])
    for policy, item in data["overall"].items():
        if policy == "R-V":
            lines.append(r"\midrule")
        label = policy.replace("_", r"\_")
        n = item["denominator"]
        lines.append(f"{label} & {item['repaired']}/{n} & {item['correct_final']}/{n} & {item['censored']} & "
                     f"{number(item['restricted_mean_new_evaluations_cap_4'])} " + r"\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"B_old": "#6689B6", "C_old": "#6C9B89", "B_new": "#244F91", "C_new": "#006D4F", "R-V": "#777777"}
    markers = {"B_old": "s", "C_old": "^", "B_new": "D", "C_new": "o", "R-V": "x"}
    sizes = {"B_old": 8, "C_old": 7, "B_new": 5.5, "C_new": 3.5, "R-V": 5}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.27, top=0.79, wspace=0.13)
    for index, (axis, case) in enumerate(zip(axes, CASES)):
        for policy in (*CONDITIONS, "R-V"):
            item = data["cases"][case][policy]
            if not item["denominator"]:
                continue
            points = item["success_by_k"]
            axis.plot([point["candidates_including_seed"] for point in points],
                      [100 * point["successes"] / point["denominator"] for point in points],
                      label=policy.replace("_", " ") if policy != "R-V" else "Random replay",
                      color=colors[policy], marker=markers[policy], markersize=sizes[policy],
                      markerfacecolor="white", linewidth=1.2,
                      linestyle=":" if policy == "R-V" else "--" if policy.endswith("old") else "-",
                      zorder=1 if policy == "R-V" else 2 + CONDITIONS.index(policy))
        counts = "/".join(str(data["cases"][case][condition]["denominator"]) for condition in CONDITIONS)
        replay_count = data["cases"][case]["R-V"]["denominator"]
        axis.set_title(f"({chr(97 + index)}) Seed {index + 1}", loc="left", fontweight="bold", fontsize=9)
        axis.text(0, 1.13, f"Four groups: {counts} sessions; random: {replay_count} replays",
                  transform=axis.transAxes, fontsize=7.2)
        axis.set(xlim=(0.9, 5.1), ylim=(-4, 104), xticks=range(1, 6), yticks=[0, 25, 50, 75, 100])
        axis.set_xlabel("Evaluations including seed")
        axis.grid(axis="y", color="#E5E5E5", linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#AAAAAA")
    axes[0].set_ylabel("Verified repair discovered (%)")
    # Partial reports can lack an entire condition in the first seed panel.
    handles_by_label = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        handles_by_label.update(zip(labels, handles))
    legend_labels = [condition.replace("_", " ") for condition in CONDITIONS] + ["Random replay"]
    labels = [label for label in legend_labels if label in handles_by_label]
    fig.legend([handles_by_label[label] for label in labels], labels,
               loc="lower center", bbox_to_anchor=(0.53, 0.025), ncol=5,
               frameon=False, fontsize=8, columnspacing=1.3, handletextpad=0.5)
    if not data["protocol_complete"]:
        fig.text(0.5, 0.99, "INCOMPLETE EXPERIMENT: complete sessions only", va="top", ha="center", color="#A33A28")
    fig.savefig(out / "loop_repair_search.pdf")
    fig.savefig(out / "loop_repair_search.png", dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-report", type=Path, required=True)
    parser.add_argument("--random-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    try:
        data = collect(args.agent_report, args.random_report, args.allow_incomplete)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Evidence error: {exc}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "loop_repair_search_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (args.out / "loop_repair_table.tex").write_text(latex_table(data), encoding="utf-8")
    plot(data, args.out)
    print(json.dumps(dict(out=str(args.out), complete_agent_sessions=data["complete_agent_sessions"],
                         expected_agent_sessions=48, offline_trajectories=data["offline_trajectories"])))


if __name__ == "__main__":
    main()
