import argparse
import json
import random
import statistics
from pathlib import Path

from cakev_agent import metrics


def load_sweep(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    for record in records:
        passed = record["first_unpassed_stage"] is None
        record["speedup"] = record["numeric"]["metrics"]["speedup_vs_reference"] if passed else None
    return records


def random_search(scores: list[float | None], budget: int, trials: int, seed: int) -> list[dict]:
    # Uniform sampling without replacement from the sweep grid. The grid already excludes
    # configurations that exceed thread or static shared-memory limits, so this baseline wastes
    # fewer candidates than an unconstrained random search would.
    generator = random.Random(seed)
    curves = []
    for _ in range(trials):
        best = None
        curve = []
        for score in generator.sample(scores, budget):
            if score is not None:
                best = score if best is None else max(best, score)
            curve.append(best if best is not None else 0.0)
        curves.append(curve)
    summary = []
    for step in range(budget):
        values = sorted(curve[step] for curve in curves)
        summary.append({
            "median": statistics.median(values),
            "p10": values[int(0.1 * len(values))],
            "p90": values[int(0.9 * len(values))],
        })
    return summary


def first_reaching(curve: list[float | None], target: float) -> int | None:
    return next((index + 1 for index, value in enumerate(curve) if value is not None and value >= target), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sweep = load_sweep(args.sweep)
    passed = sorted((record for record in sweep if record["speedup"] is not None), key=lambda r: -r["speedup"])
    optimum = passed[0]["speedup"]
    by_params = {json.dumps(record["params"], sort_keys=True): record for record in sweep}

    runs = []
    for run_dir in args.runs:
        result = metrics.compute(run_dir)
        curve = result["best_accepted_speedup_by_candidate"]
        records = [json.loads(line) for line in (run_dir / "private" / "candidates.jsonl").read_text().splitlines()]
        best = max(
            (record for record in records if record["accepted"]),
            key=lambda record: record["stages"]["numeric"]["metrics"]["speedup_vs_reference"],
            default=None,
        )
        swept = by_params.get(json.dumps(best["params"], sort_keys=True)) if best else None
        runs.append({
            "run": run_dir.name,
            "curve": curve,
            "final_best": curve[-1] if curve else None,
            "best_params": best["params"] if best else None,
            "best_params_in_sweep": swept["speedup"] if swept else None,
            "candidates_to_95pct_of_optimum": first_reaching(curve, 0.95 * optimum),
            "failed_candidates": sum(not record["accepted"] for record in records),
            "tokens": result["tokens"],
        })

    budget = max(len(run["curve"]) for run in runs)
    baseline = random_search([record["speedup"] for record in sweep], budget, args.trials, seed=0)
    baseline_to_95 = first_reaching([step["median"] for step in baseline], 0.95 * optimum)

    lines = [
        "# Search evaluation",
        "",
        "Sweep: %d schedules, %d passed. Global optimum %.3fx over the reference at %s." % (
            len(sweep), len(passed), optimum, passed[0]["params"],
        ),
        "",
        "Top 5 schedules in the sweep:",
        "",
        "| params | speedup |",
        "|---|---|",
        *["| %s | %.3fx |" % (record["params"], record["speedup"]) for record in passed[:5]],
        "",
        "Best speedup found after k candidates (random search: median [p10, p90] over %d trials):" % args.trials,
        "",
        "| k | random search | " + " | ".join(run["run"] for run in runs) + " |",
        "|---|---|" + "---|" * len(runs),
    ]
    for step in range(budget):
        cells = []
        for run in runs:
            value = run["curve"][step] if step < len(run["curve"]) else None
            cells.append("%.3f" % value if value is not None else "-")
        random_cell = "%.3f [%.3f, %.3f]" % (baseline[step]["median"], baseline[step]["p10"], baseline[step]["p90"])
        lines.append("| %d | %s | %s |" % (step + 1, random_cell, " | ".join(cells)))
    lines += [
        "",
        "| run | final best | fraction of optimum | candidates to 95% of optimum | failed candidates | best params | same params in sweep | input tokens | output tokens |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        lines.append("| %s | %s | %s | %s | %d | %s | %s | %s | %s |" % (
            run["run"],
            "%.3fx" % run["final_best"] if run["final_best"] else "-",
            "%.1f%%" % (100 * run["final_best"] / optimum) if run["final_best"] else "-",
            run["candidates_to_95pct_of_optimum"],
            run["failed_candidates"],
            run["best_params"],
            "%.3fx" % run["best_params_in_sweep"] if run["best_params_in_sweep"] else "not in grid",
            run["tokens"].get("input_tokens"),
            run["tokens"].get("output_tokens"),
        ))
    lines.append("| random search (median) | %.3fx | %.1f%% | %s | | | | | |" % (
        baseline[-1]["median"], 100 * baseline[-1]["median"] / optimum, baseline_to_95,
    ))
    report = "\n".join(lines) + "\n"
    args.out.write_text(report)
    (args.out.with_suffix(".json")).write_text(json.dumps({"optimum": optimum, "runs": runs, "random": baseline}, indent=2))
    print(report)


if __name__ == "__main__":
    main()
