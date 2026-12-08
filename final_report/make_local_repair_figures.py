"""Build local-repair paper artifacts from audited reports and saved trajectories.

Example (paths are evidence outputs, never synthetic fixtures)::

    python make_local_repair_figures.py --agent-report PATH/local_repair_report.json \
        --random-report PATH/local_random_report.json --out figures

The random trajectories are offline replays of the real GPU preflight. Their
trial count is never presented as a count of GPU evaluations or model sessions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

BUDGET = 5
POST_SEED_CAP = BUDGET - 1
ARMS = ("A", "B", "C")
CASES = ("case_1", "case_2")
WORKLOADS = ("f32_add", "f32_mul")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def first_repair(path):
    """Return new evaluations after the seed; unresolved outcomes are not success."""
    check(len(path) == BUDGET, "every complete trajectory must contain five evaluations")
    check([step.get("iteration") for step in path] == list(range(BUDGET)),
          "trajectory iterations must be consecutive")
    check(path[0].get("outcome") == "incorrect", "seed must have an observed failure")
    return next((step["iteration"] for step in path[1:]
                 if step.get("outcome") == "correct"), None)


def summarize(rows):
    """Keep censoring explicit and derive discovery from actual trajectories."""
    costs = [first_repair(row["trajectory"]) for row in rows]
    observed = [cost for cost in costs if cost is not None]
    # E[min(T, 4)] describes a stop-at-first-repair search with four new
    # evaluations available. It does NOT impute a successful repair at four.
    capped = [POST_SEED_CAP if cost is None else cost for cost in costs]
    finals = Counter(row["final_correctness"] for row in rows)
    return {
        "denominator": len(rows),
        "repaired": len(observed),
        "censored_at_new_evaluations": POST_SEED_CAP,
        "censored": len(rows) - len(observed),
        "first_repair_new_evaluations": costs,
        "conditional_first_repair_mean": statistics.mean(observed) if observed else None,
        "conditional_first_repair_median": statistics.median(observed) if observed else None,
        "restricted_mean_new_evaluations_cap_4": statistics.mean(capped) if capped else None,
        "correct_final": finals["correct"],
        "incorrect_final": finals["incorrect"],
        "unknown_final": finals["unknown"],
        "no_accepted_candidate": finals[None],
        "success_by_k": [
            {"candidates_including_seed": k,
             "successes": sum(cost is not None and cost < k for cost in costs),
             "denominator": len(rows)}
            for k in range(1, BUDGET + 1)
        ],
    }


def collect(agent_path, random_path, allow_incomplete=False):
    agent_path, random_path = Path(agent_path), Path(random_path)
    agent, random = read_json(agent_path), read_json(random_path)
    check(agent.get("profile") == "local_repair", "wrong agent report profile")
    check(random.get("profile") == "local_repair_random_replay", "wrong random report profile")
    check(random.get("execution_kind") == "offline_replay", "random control must identify its replay status")
    check(random.get("gpu_evaluations_added") == 0 and random.get("model_sessions_added") == 0,
          "random report must not count offline trajectories as GPU/model sessions")
    check(random.get("candidate_budget_including_seed") == BUDGET, "random budget mismatch")
    for field in ("target", "preflight_sha256", "protocol_sha256"):
        check(agent.get(field) and agent[field] == random.get(field), f"agent/random {field} mismatch")
    check(agent.get("target") in ("sm_75", "sm_80"), "unknown frozen experiment target")
    check(allow_incomplete or agent.get("protocol_complete") is True,
          "agent report is incomplete; inspect its errors before using --allow-incomplete")
    repeats = 3 if agent["target"] == "sm_75" else 1
    expected = Counter((workload, case, arm, repeat)
                       for workload in WORKLOADS for case in CASES
                       for arm in ARMS for repeat in range(repeats))
    runs = agent.get("runs", [])
    actual = Counter((run.get("workload"), run.get("repair_case"), run.get("arm"), run.get("repeat"))
                     for run in runs)
    check(actual == expected and not agent.get("unexpected_runs"), "agent report has an invalid run matrix")
    if agent.get("protocol_complete") is True:
        check(not agent.get("errors") and all(run.get("protocol_complete") is True for run in runs),
              "agent completion flag conflicts with run evidence")
    agents = []
    for run in runs:
        if not run.get("protocol_complete"):
            continue
        check(run.get("observed") is True, "complete run is not observed")
        repair = first_repair(run["trajectory"])
        check((repair is not None) == run["repair"].get("observed"), "repair report/trajectory mismatch")
        check(repair == run["repair"].get("post_seed_charged_candidates"), "charged repair cost mismatch")
        final = run["final_selection"]
        check(final.get("outcome") in ("selected", "no_accepted_candidate"), "incomplete final selection")
        agents.append({"kind": "agent_session", "workload": run["workload"],
                       "case": run["repair_case"], "policy": run["arm"], "repeat": run["repeat"],
                       "trajectory": run["trajectory"], "final_correctness": final.get("correctness")})

    ledger_meta = random.get("trajectory_ledger") or {}
    ledger_name = Path(ledger_meta.get("path", ""))
    check(str(ledger_name) != "." and not ledger_name.is_absolute(), "random ledger path must be relative")
    ledger = (random_path.parent / ledger_name).resolve()
    check(ledger.is_relative_to(random_path.parent.resolve()), "random ledger escapes its report directory")
    check(ledger.is_file() and sha256(ledger) == ledger_meta.get("sha256"), "random trajectory hash mismatch")
    trials = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    check(len(trials) == ledger_meta.get("records"), "random trajectory count mismatch")
    trials_per_case = random.get("trials_per_case")
    check(type(trials_per_case) is int and trials_per_case > 0, "invalid replay trial count")
    expected_trials = Counter((workload, case, trial) for workload in WORKLOADS
                              for case in CASES for trial in range(trials_per_case))
    actual_trials = Counter((trial.get("workload"), trial.get("repair_case"), trial.get("trial"))
                            for trial in trials)
    check(actual_trials == expected_trials, "random report has an invalid trial matrix")
    random_rows = []
    for trial in trials:
        repair = first_repair(trial["path"])
        check(repair == trial["repair"].get("post_seed_candidates"), "random first repair mismatch")
        for policy in ("R-A", "R-V"):
            selection = trial["selections"][policy]
            random_rows.append({"kind": "offline_replay", "workload": trial["workload"],
                                "case": trial["repair_case"], "policy": policy, "trial": trial["trial"],
                                "trajectory": trial["path"], "final_correctness": selection.get("correctness")})
    rows = agents + random_rows

    def groups(subset):
        return {policy: summarize([row for row in subset if row["policy"] == policy])
                for policy in (*ARMS, "R-A", "R-V")}

    data = {
        "schema_version": 1, "target": agent["target"], "budget_including_seed": BUDGET,
        "protocol_complete": agent.get("protocol_complete") is True,
        "expected_agent_sessions": len(expected), "complete_agent_sessions": len(agents),
        "expected_agent_sessions_per_arm": 4 * repeats,
        "expected_agent_sessions_per_arm_and_case": 2 * repeats,
        "offline_trajectories": len(trials), "random_gpu_evaluations_added": 0, "random_model_sessions_added": 0,
        "overall": groups(rows),
        "cases": {case: groups([row for row in rows if row["case"] == case]) for case in CASES},
        "workload_cases": {f"{workload}/{case}": groups([row for row in rows if row["workload"] == workload and row["case"] == case])
                           for workload in WORKLOADS for case in CASES},
        "agent_resources": {arm: {key: value for key, value in agent["arms"][arm].items()
                                  if key in ("observed_run_wall_s", "observed_tool_calls", "tokens")}
                            for arm in ARMS},
        "source_sha256": {str(agent_path.resolve()): sha256(agent_path),
                          str(random_path.resolve()): sha256(random_path), str(ledger): sha256(ledger)},
        "preflight_sha256": agent["preflight_sha256"], "protocol_sha256": agent["protocol_sha256"],
        "agent_evidence_provenance": agent.get("provenance"),
        "random_evidence_provenance": random.get("provenance"),
        "generator_sha256": sha256(__file__),
        "notes": [
            "Discovery curves include the prescribed seed in the candidate budget.",
            "Agent rates use protocol-complete sessions; expected and complete counts remain explicit.",
            "R-A and R-V share each offline trajectory; their discovery curves are identical.",
            "Replay trials reuse the frozen real GPU preflight; they add no model/GPU sessions.",
            "Restricted mean is mean(min(T,4)) new evaluations after the seed; unobserved T is censored at 4, not repaired.",
            "Conditional repair means exclude censored trajectories and must not be read alone.",
            "Random final selections use preflight timings; agent final selections use actual finish records.",
            "Small repeated samples describe this domain; no claim of controlled model sampling seeds or general diagnostic superiority.",
        ],
    }
    return data


def number(value):
    return "---" if value is None else f"{value:.2f}"


def latex_table(data):
    lines = [
        "% Generated from audited reports; random rows are offline trajectories, not agent sessions.",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Policy & Found & Final & Cens. & $\mathrm{E}[\min(T,4)]$ \\",
        r"\midrule",
    ]
    for policy, item in data["overall"].items():
        if policy == "R-A":
            lines.append(r"\midrule")
        n = item["denominator"]
        label = policy
        lines.append(f"{label} & {item['repaired']}/{n} & {item['correct_final']}/{n} & "
                     f"{item['censored']} & {number(item['restricted_mean_new_evaluations_cap_4'])} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"A": "#C75A3B", "B": "#3E6AA3", "C": "#007D5C", "R-V": "#6E6E6E"}
    markers = {"A": "s", "B": "^", "C": "o", "R-V": "x"}
    names = {"A": "A: numerical", "B": "B: gate", "C": "C: diagnostics", "R-V": "Random replay"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.27, top=0.79, wspace=0.12)
    seeds = {"case_1": "(65, 64, <)", "case_2": "(65, 64, ≤)"}
    for index, (ax, case) in enumerate(zip(axes, CASES)):
        for policy in (*ARMS, "R-V"):
            item = data["cases"][case][policy]
            points = item["success_by_k"]
            if not item["denominator"]:
                continue
            xs = [point["candidates_including_seed"] for point in points]
            ys = [100 * point["successes"] / point["denominator"] for point in points]
            # Different hollow markers keep coincident B/C curves visible.
            ax.plot(xs, ys, label=names[policy], color=colors[policy], marker=markers[policy],
                    markersize={"A": 5, "B": 7, "C": 4, "R-V": 5}[policy],
                    markerfacecolor="white" if policy in ("A", "B", "C") else colors[policy],
                    linestyle="--" if policy == "R-V" else "-", linewidth=1.3,
                    zorder={"R-V": 1, "A": 2, "B": 3, "C": 4}[policy])
        counts = [data["cases"][case][arm]["denominator"] for arm in ARMS]
        n_random = data["cases"][case]["R-V"]["denominator"]
        ax.set_title(f"({chr(97+index)}) Seed {index+1}: {seeds[case]}", loc="left", fontweight="bold", fontsize=9)
        ax.text(0, 1.13, f"A/B/C: {counts[0]}/{counts[1]}/{counts[2]} sessions; random: {n_random} replays",
                transform=ax.transAxes, fontsize=7.5)
        ax.set(xlim=(0.9, 5.1), ylim=(-4, 104), xticks=range(1, 6), yticks=[0, 25, 50, 75, 100])
        ax.set_xlabel("Evaluations including seed")
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#AAAAAA")
    axes[0].set_ylabel("Verified repair discovered (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.025),
               ncol=4, frameon=False, fontsize=8, columnspacing=1.5)
    if not data["protocol_complete"]:
        fig.text(0.5, 0.99, "INCOMPLETE EXPERIMENT: complete sessions only", ha="center", va="top", color="#A33A28")
    fig.savefig(out / "local_repair_search.pdf")
    fig.savefig(out / "local_repair_search.png", dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-report", type=Path, required=True)
    parser.add_argument("--random-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="explicitly label partial data; never silently drop incomplete sessions")
    args = parser.parse_args(argv)
    try:
        data = collect(args.agent_report, args.random_report, args.allow_incomplete)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Evidence error: {exc}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "local_repair_search_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (args.out / "local_repair_table.tex").write_text(latex_table(data), encoding="utf-8")
    plot(data, args.out)
    print(json.dumps({"out": str(args.out), "complete_agent_sessions": data["complete_agent_sessions"],
                      "expected_agent_sessions": data["expected_agent_sessions"],
                      "offline_trajectories": data["offline_trajectories"]}))


if __name__ == "__main__":
    main()
