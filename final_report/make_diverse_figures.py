"""Recompute descriptive statistics and figures from audited diverse-study files."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

CONDITIONS = ("B_simple", "C_simple", "B_v2", "C_v2")
TASKS = ("warp_transpose", "vector_tail", "parity_partition", "paired_ownership", "read_index", "tile_loop")
CAP = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def summarize(rows):
    good = [row["cost"] for row in rows if row["cost"] is not None]
    capped = [row["cost"] if row["cost"] is not None else CAP for row in rows]
    return dict(n=len(rows), repaired=len(good), censored=len(rows) - len(good),
                conditional_cost=statistics.mean(good) if good else None,
                capped_cost=statistics.mean(capped) if capped else None,
                capped_excess=statistics.mean(cost - row["distance"] for cost, row in zip(capped, rows)) if rows else None,
                success_by_k=[dict(k=k, successes=sum(row["cost"] is not None and row["cost"] < k for row in rows), n=len(rows))
                              for k in range(1, 6)])


def collect(agent_path, random_path, allow_incomplete=False):
    agent, random = read(agent_path), read(random_path)
    require(agent["profile"] == "diverse_repair" and random["profile"] == "diverse_repair_random_replay", "wrong profile")
    require(allow_incomplete or agent["protocol_complete"], "incomplete experiment requires explicit --allow-incomplete")
    for key in ("target", "preflight_sha256", "protocol_sha256"):
        require(agent[key] == random[key], "mismatched " + key)
    require(agent["execution_source_sha256"] == random["source_sha256"], "mismatched frozen source")
    require(random["execution_kind"] == "offline_replay" and random["gpu_evaluations_added"] == random["model_sessions_added"] == 0,
            "random control must be offline replay")
    require(random["candidate_attempt_budget_including_seed"] == 5 and random["trials_per_task"] == 1000, "random budget/count mismatch")
    metadata = {item["task_id"]: item for item in agent["task_metadata"]}
    require(set(metadata) == set(TASKS), "task metadata mismatch")
    expected = Counter((task, condition, repeat) for task in TASKS for condition in CONDITIONS for repeat in range(3))
    require(Counter((run["task_id"], run["condition"], run["repeat"]) for run in agent["runs"]) == expected,
            "missing or duplicate matrix cells")
    require(not agent.get("unexpected_runs"), "unexpected matrix runs")
    if agent["protocol_complete"]:
        require(not agent.get("errors") and all(run.get("observed") and run.get("protocol_complete")
                    and not run.get("errors") for run in agent["runs"]), "completion flag conflicts with session evidence")
    rows, completion, resources = [], {}, {}
    for run in agent["runs"]:
        if not run["protocol_complete"]:
            continue
        require(run["observed"] and not run["errors"], "invalid complete session")
        success = run["repair"]["observed"]
        cost = run["repair"]["post_seed_attempts"] if success else None
        require(cost is None or type(cost) is int and 1 <= cost <= 4, "invalid repair cost")
        require(run["selected_correct"] is success, "repair and selection disagree")
        if success:
            require(run["candidate_attempts"] == cost + 1, "search did not stop at first repair")
        require(run["prechecks"] == run["candidate_attempts"] and
                run["full_evaluations"] + run["blocked_attempts"] == run["candidate_attempts"], "attempt/precheck/evaluation accounting mismatch")
        task = metadata[run["task_id"]]
        rows.append(dict(task=run["task_id"], condition=run["condition"], repeat=run["repeat"], cost=cost,
                         distance=task["shortest_screened_repair_edits"],
                         stratum="numeric_visible" if task["seed_numeric_pass"] is False else "verifier_only"))
    for condition in CONDITIONS:
        runs = [run for run in agent["runs"] if run["condition"] == condition]
        complete = sum(run["protocol_complete"] for run in runs)
        completion[condition] = dict(expected=18, observed=sum(run["observed"] for run in runs), complete=complete,
                                     invalid_observed=sum(run["observed"] and not run["protocol_complete"] for run in runs))
        measured = [run for run in runs if run["observed"]]
        resource = {}
        for key in ("candidate_attempts", "full_evaluations", "prechecks", "blocked_attempts", "verifier_calls",
                    "tool_calls", "tool_calls_charged", "cache_hits", "wall_s", "precheck_wall_s", "full_evaluation_wall_s"):
            values = [run.get(key) for run in measured]
            known = [value for value in values if value is not None]
            resource[key] = dict(observed=len(values), known=len(known), total=sum(known) if len(known) == len(values) else None,
                                  mean=statistics.mean(known) if known else None)
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            values = [(run.get("transcript", {}).get("usage") or {}).get(key) for run in measured]
            known = [value for value in values if value is not None]
            resource[key] = dict(observed=len(values), known=len(known), total=sum(known) if len(known) == len(values) else None,
                                  mean=statistics.mean(known) if known else None)
        uncached = []
        for run in measured:
            usage = run.get("transcript", {}).get("usage") or {}
            total, cached = usage.get("input_tokens"), usage.get("cached_input_tokens")
            if total is not None and cached is not None:
                require(0 <= cached <= total, "cached input exceeds total input")
                uncached.append(total - cached)
        resource["uncached_input_tokens"] = dict(observed=len(measured), known=len(uncached),
            total=sum(uncached) if len(uncached) == len(measured) else None,
            mean=statistics.mean(uncached) if uncached else None)
        resources[condition] = resource
    ledger = Path(random_path).parent / random["trajectory_ledger"]["path"]
    require(digest(ledger) == random["trajectory_ledger"]["sha256"], "random ledger hash mismatch")
    replay_rows, seen = [], set()
    for line in ledger.read_text(encoding="utf-8").splitlines():
        trial = json.loads(line)
        key = trial["task_id"], trial["trial"]
        require(key not in seen and key[0] in TASKS and 0 <= key[1] < 1000, "duplicate or invalid random trial")
        seen.add(key)
        path = trial["path"]
        require([step["iteration"] for step in path] == list(range(len(path))) and 1 <= len(path) <= 5,
                "invalid random path ordering/budget")
        first = next((step["iteration"] for step in path if step["outcome"] == "correct"), None)
        require(len(path) == (first + 1 if first is not None else 5), "random early-stop mismatch")
        require(trial["repair"]["observed"] is (first is not None) and trial["repair"]["post_seed_attempts"] == first,
                "random first-repair mismatch")
        require(trial["candidate_attempts"] == trial["prechecks"] == len(path), "random charge mismatch")
        task = metadata[trial["task_id"]]
        replay_rows.append(dict(task=trial["task_id"], condition="Random", repeat=trial["trial"], cost=first,
            distance=task["shortest_screened_repair_edits"],
            stratum="numeric_visible" if task["seed_numeric_pass"] is False else "verifier_only"))
    require(len(seen) == 6000, "random trajectory count mismatch")
    all_rows = rows + replay_rows
    groups = {condition: summarize([row for row in all_rows if row["condition"] == condition])
              for condition in (*CONDITIONS, "Random")}
    for condition in CONDITIONS:
        existing = agent["conditions"][condition]
        own = groups[condition]
        require(own["n"] == existing["protocol_complete_sessions"] and own["repaired"] == existing["repaired_sessions"],
                "independent repair totals mismatch")
        require(own["capped_cost"] == existing["restricted_mean_post_seed_attempts_cap4"]["mean"], "independent cost mismatch")
    strata = {f"{stratum}/{condition}": summarize([row for row in all_rows if
                    row["condition"] == condition and row["stratum"] == stratum])
              for stratum in ("numeric_visible", "verifier_only") for condition in (*CONDITIONS, "Random")}
    cases = {f"{task}/{condition}": summarize([row for row in all_rows if row["condition"] == condition and row["task"] == task])
             for task in TASKS for condition in (*CONDITIONS, "Random")}
    return dict(protocol_complete=agent["protocol_complete"], groups=groups, strata=strata, cases=cases,
                resources=resources, completion=completion, task_metadata=metadata, observations=rows,
                provenance={"agent_report": str(agent_path), "agent_sha256": digest(agent_path),
                            "random_report": str(random_path), "random_sha256": digest(random_path),
                            "random_ledger_sha256": digest(ledger)})


def render(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    styles = {"B_simple": ("#2865A0", "o", 10, "-"), "C_simple": ("#E1812C", "s", 8, "--"),
              "B_v2": ("#339658", "^", 6, "-.") , "C_v2": ("#9A4A91", "D", 4, ":"),
              "Random": ("#555555", "x", 4, "--")}
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
        for ax, stratum, title in zip(axes, ("numeric_visible", "verifier_only"),
                                      ("Numerical-visible seeds", "Numerical-pass / verifier-only seeds")):
            for condition, (color, marker, size, line) in styles.items():
                group = data["strata"][f"{stratum}/{condition}"]
                if not group["n"]:
                    continue
                ys = [point["successes"] / point["n"] if point["n"] else 0 for point in group["success_by_k"]]
                ax.plot(range(1, 6), ys, color=color, marker=marker, markersize=size,
                        markerfacecolor="none", linestyle=line, linewidth=1.1, label=condition.replace("_", " "))
            counts = [data["strata"][f"{stratum}/{condition}"]["n"] for condition in CONDITIONS]
            nr = data["strata"][f"{stratum}/Random"]["n"]
            count_text = (f"{counts[0]} sessions/condition; {nr:,} random" if len(set(counts)) == 1 else
                          "Valid n (B s/C s/B v2/C v2): " + "/".join(map(str, counts)) + f"; R={nr}")
            ax.set(title=f"{title}\n{count_text}", xlabel="Candidate attempts (including seed)",
                   xlim=(0.9, 5.1), ylim=(-0.03, 1.05), xticks=range(1, 6))
            ax.grid(alpha=.2)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].set_ylabel("Verified repair discovery")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc="lower center", frameon=False, bbox_to_anchor=(.5, -.01))
        fig.tight_layout(rect=(0, .13, 1, 1))
        if not data["protocol_complete"]:
            expected = sum(item["expected"] for item in data["completion"].values())
            observed = sum(item["observed"] for item in data["completion"].values())
            complete = sum(item["complete"] for item in data["completion"].values())
            label = (f"Protocol-valid subset shown: {complete}/{expected}; interruptions reported separately"
                     if observed == expected else
                     f"INCOMPLETE: {observed}/{expected} sessions observed; valid subset shown")
            fig.suptitle(label, y=1.04, color="#A33", fontsize=9)
        fig.savefig(out / "diverse_repair_search.pdf", bbox_inches="tight")
        fig.savefig(out / "diverse_repair_search.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    (out / "diverse_repair_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-report", type=Path, required=True)
    parser.add_argument("--random-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    data = collect(args.agent_report, args.random_report, args.allow_incomplete)
    render(data, args.out)
    print(json.dumps({"protocol_complete": data["protocol_complete"], "groups": data["groups"]}, indent=2))


if __name__ == "__main__":
    main()
