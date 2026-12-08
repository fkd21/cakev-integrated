"""Report observed evidence, keeping agent smoke, A/B/C and partial attempts separate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


def read_json(path, errors):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {exc}")
        return None


def read_rows(path, errors):
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        errors.append(f"{path}: {exc}")
        return rows
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not {"accepted", "ground_truth_correct"} <= row.keys():
                    raise ValueError("invalid candidate record")
                rows.append(row)
            except ValueError as exc:
                errors.append(f"{path}:{number}: {exc}")
    return rows


def observed_counts(rows):
    accepted = [row for row in rows if row["accepted"]]
    return dict(candidates=len(rows), accepted=len(accepted),
                wrong=sum(not row["ground_truth_correct"] for row in accepted),
                verdicts=dict(Counter((row.get("verifier") or {}).get("verdict", "not_run")
                                      for row in rows)))


def collect_runs(results):
    groups = defaultdict(list)
    agent_roots = set()
    # Enumerate configs first: failed attempts with no candidate ledger still count.
    for path in sorted(results.rglob("run.json")):
        errors = []
        cfg = read_json(path, errors)
        if not isinstance(cfg, dict) or not {"arm", "workload"} <= cfg.keys():
            continue
        root = path.parent
        agent_roots.add(root)
        rows = read_rows(root / "private" / "candidates.jsonl", errors)
        audit = read_json(root / "audit.json", errors)
        execution = read_json(root / "execution.json", errors)
        complete = (not errors and isinstance(audit, dict) and audit.get("passed") is True
                    and isinstance(execution, dict) and execution.get("completed") is True)
        selection_path = root / "private" / "selection.json"
        selection = read_json(selection_path, errors)
        if not isinstance(selection, dict) or selection.get("completed") is not True:
            errors.append(f"{selection_path}: missing completed selection")
        # Do not infer a historical run's profile from its directory or candidate count.
        profile = cfg.get("profile") or "unspecified"
        groups[("agent", profile, cfg["workload"], cfg["arm"])].append(
            dict(path=str(root), completed=complete and not errors, evidence_errors=errors,
                 selection=selection, **observed_counts(rows)))
    for path in sorted(results.rglob("candidates.jsonl")):
        root = path.parent.parent if path.parent.name == "private" else path.parent
        if root in agent_roots or not (root / "summary.json").exists():
            continue
        errors = []
        cfg = read_json(root / "summary.json", errors)
        if not isinstance(cfg, dict) or not {"config", "kernel"} <= cfg.keys():
            continue
        rows = read_rows(path, errors)
        if rows:
            groups[(cfg.get("study", "unknown"), None, cfg["kernel"], cfg["config"])].append(
                dict(selection=None, **observed_counts(rows)))
    return groups


def statistic(runs, key):
    values = [run[key] for run in runs]
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]} (one run)"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def write_report(results):
    results = Path(results)
    groups = collect_runs(results)
    out = results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Observed experiment results", "",
             "Fixed-pool repetitions measure gate behavior. Only agent runs measure adaptive feedback.",
             "Equivalence applies to the logged single-CTA shape and real-number semantics. GPU numeric tests remain required.", ""]
    fixed = [(key, runs) for key, runs in sorted(groups.items()) if key[0] != "agent"]
    agents = [(key, runs) for key, runs in sorted(groups.items()) if key[0] == "agent"]
    if fixed:
        # Preserve the fixed-pool report layout and aggregate values.
        lines.extend(["| Study | Kernel | Arm | Runs | Accepted, mean ± SD | Wrong accepted, mean ± SD |",
                      "| --- | --- | --- | ---: | ---: | ---: |"])
        for (study, _, kernel, arm), runs in fixed:
            lines.append(f'| {study} | {kernel} | {arm} | {len(runs)} | {statistic(runs, "accepted")} | {statistic(runs, "wrong")} |')
    if agents:
        lines.extend(["", "## Agent attempts", "",
                      "Smoke and A/B/C profiles are separate. Completed means both the run audit passed and execution recorded completed=true.",
                      "Means use completed runs only. Partial counts are observed evidence from incomplete attempts; they are not completed repeats.",
                      "Attempts count created run configurations, including failures before the first candidate; unstarted runs are not attempts.", "",
                      "| Profile | Kernel | Arm | Completed / attempts | Accepted, completed mean ± SD | Wrong accepted, completed mean ± SD | Partial candidates | Partial accepted | Partial wrong accepted |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for (_, profile, kernel, arm), runs in agents:
            complete = [run for run in runs if run["completed"]]
            partial = [run for run in runs if not run["completed"]]
            totals = [sum(run[key] for run in partial) for key in ("candidates", "accepted", "wrong")]
            lines.append(f'| {profile} | {kernel} | {arm} | {len(complete)} / {len(runs)} | {statistic(complete, "accepted")} | {statistic(complete, "wrong")} | {totals[0]} | {totals[1]} | {totals[2]} |')
    if not groups:
        lines.append("No experiment logs were found. No GPU result is claimed.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    records = []
    for (study, profile, kernel, arm), runs in sorted(groups.items()):
        record = dict(study=study, kernel=kernel, arm=arm, runs=runs)
        if study == "agent":
            record.update(profile=profile, attempts=len(runs), completed=sum(run["completed"] for run in runs))
        records.append(record)
    (out / "runs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return out / "report.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(write_report(args.results))


if __name__ == "__main__":
    main()
