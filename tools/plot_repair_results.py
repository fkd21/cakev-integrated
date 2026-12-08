"""Plot the 12-session repair experiment directly from raw candidate/selection logs.

The figure is descriptive: private verifier outcomes color the candidates, including
Arm A's hidden shadow results. The black ring is the agent's actual finish selection.
No generated summary, fastest-correct oracle, or model ranking is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


CASES = [(kernel, fault) for kernel in ("f32_add", "f32_mul")
         for fault in ("dup_store_race", "tail_overrun")]
EXPECTED = [(kernel, fault, arm, 0) for kernel, fault in CASES for arm in "ABC"]
CATEGORIES = {
    "numerical_failure": {"label": "Numerical test failed", "color": "#D55E00"},
    "race": {"label": "Race", "color": "#E69F00"},
    "out_of_bounds": {"label": "Out of bounds", "color": "#CC79A7"},
    "equivalent": {"label": "Equivalent", "color": "#009E73"},
    "other": {"label": "Other / unproved", "color": "#7C8793"},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_rows(path):
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object: {path}:{number}")
            rows.append(value)
    return rows


def category(row):
    """Numerical failure takes precedence; proof success needs a passed GPU test."""
    numerical = row.get("numeric") or {}
    if numerical.get("passed") is False:
        return "numerical_failure"
    verdict = (row.get("verifier") or {}).get("verdict")
    if verdict in ("race", "out_of_bounds"):
        return verdict
    if verdict == "equivalent" and numerical.get("passed") is True:
        return "equivalent"
    return "other"


def collect_data(results):
    root = Path(results).resolve()
    if not root.is_dir():
        raise ValueError("--results must name one repair attempt directory")
    observed, sources = {}, {}
    for config_path in sorted(root.glob("*/run.json")):
        config = read_json(config_path)
        key = (config.get("workload"), config.get("repair_case"),
               config.get("arm"), config.get("repeat", 0))
        if key not in EXPECTED:
            raise ValueError(f"Unexpected session (expected four cases, A/B/C, repeat 0): {key}")
        if key in observed:
            raise ValueError(f"Duplicate session: {key}")
        if (config.get("profile") != "repair" or config.get("candidate_budget") != 4
                or config.get("target") != "sm_75"):
            raise ValueError(f"Expected T4 repair profile with candidate budget 4: {config_path}")
        run = config_path.parent
        ledger_path = run / "private/candidates.jsonl"
        selection_path = run / "private/selection.json"
        rows = read_rows(ledger_path)
        iterations, ids = set(), set()
        for row in rows:
            iteration = row.get("iteration")
            candidate_id = row.get("candidate_id")
            if type(iteration) is not int or not 0 <= iteration <= 3:
                raise ValueError(f"Candidate iteration outside 0..3: {ledger_path}: {iteration}")
            if iteration in iterations or candidate_id in ids:
                raise ValueError(f"Duplicate iteration or candidate ID: {ledger_path}")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError(f"Missing candidate ID: {ledger_path}")
            if (row.get("candidate") or {}).get("kernel") != key[0]:
                raise ValueError(f"Candidate workload mismatch: {ledger_path}")
            iterations.add(iteration)
            ids.add(candidate_id)
        if [row["iteration"] for row in rows] != list(range(len(rows))):
            raise ValueError(f"Non-contiguous or out-of-order candidate ledger: {ledger_path}")
        selection = read_json(selection_path) if selection_path.is_file() else None
        selected_id = selection.get("candidate_id") if selection else None
        if selected_id is not None and (selected_id not in ids or selection.get("completed") is not True):
            raise ValueError(f"Selection is absent from ledger or not completed: {selection_path}")
        if selected_id is not None:
            selected_row = next(row for row in rows if row["candidate_id"] == selected_id)
            if selected_row.get("accepted") is not True:
                raise ValueError(f"Actual selection was not accepted: {selection_path}")
            if selection.get("selected_iteration") != selected_row["iteration"]:
                raise ValueError(f"Selection iteration differs from ledger: {selection_path}")
        points = []
        for row in rows:
            points.append(dict(iteration=row["iteration"], candidate_id=row["candidate_id"],
                               candidate=row["candidate"], category=category(row),
                               numerical_passed=(row.get("numeric") or {}).get("passed"),
                               private_verdict=(row.get("verifier") or {}).get("verdict"),
                               agent_visible_verifier=(row.get("feedback") or {}).get("verifier"),
                               accepted=row.get("accepted"), stage=row.get("stage"),
                               selected=row["candidate_id"] == selected_id))
        observed[key] = dict(workload=key[0], repair_case=key[1], arm=key[2], repeat=key[3],
                             run=run.relative_to(root).as_posix(), observed=True,
                             ledger_present=ledger_path.is_file(),
                             selection_present=selection is not None,
                             selection_completed=selection.get("completed") is True if selection else False,
                             selection_outcome=selection.get("outcome") if selection else None,
                             selected_candidate_id=selected_id, candidates=points)
        for path in (config_path, ledger_path, selection_path):
            if path.is_file():
                sources[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    runs = []
    for key in EXPECTED:
        runs.append(observed.get(key, dict(workload=key[0], repair_case=key[1], arm=key[2], repeat=key[3],
                                          run=None, observed=False, ledger_present=False,
                                          selection_present=False, selection_completed=False,
                                          selection_outcome=None, selected_candidate_id=None, candidates=[])))
    return dict(schema_version=1, generated_utc=datetime.now(timezone.utc).isoformat(),
                results=str(root), expected_sessions=12, observed_sessions=len(observed),
                evaluated_candidates=sum(len(run["candidates"]) for run in runs),
                category_legend=CATEGORIES, source_sha256=sources, runs=runs,
                notes=["Colors are private post hoc outcomes. Arm A does not see shadow-verifier results.",
                       "Black rings mark actual completed finish selections, never the best correct candidate.",
                       "Candidate 0 is prescribed; subsequent candidates are model choices within the recipe space.",
                       "Empty positions are unevaluated. Missing sessions remain visible.",
                       "One repeat per session; the figure does not estimate statistical superiority."])


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7})
    fig = plt.figure(figsize=(9.0, 6.4), facecolor="white")
    ax = fig.add_axes([0.25, 0.25, 0.70, 0.60])
    ax.axvspan(-0.38, 0.38, color="#F1F3F5", zorder=0)
    labels = []
    for index, run in enumerate(data["runs"]):
        kernel = run["workload"].removeprefix("f32_")
        fault = "race" if run["repair_case"] == "dup_store_race" else "OOB"
        label = f"{kernel} / {fault}   {run['arm']}"
        if not run["observed"]:
            label += "  (missing)"
        elif not run["selection_completed"]:
            label += "  (no finish)"
        labels.append(label)
        points = run["candidates"]
        if len(points) > 1:
            ax.plot([p["iteration"] for p in points], [index] * len(points),
                    color="#CFD4DA", linewidth=1.4, zorder=1)
        for point in points:
            ax.scatter(point["iteration"], index, s=110,
                       color=CATEGORIES[point["category"]]["color"],
                       edgecolor="white", linewidth=0.5, zorder=3)
            if point["selected"]:
                ax.scatter(point["iteration"], index, s=185, facecolors="none",
                           edgecolors="black", linewidths=1.6, zorder=4)
        if not points:
            text = "Missing session" if not run["observed"] else "No evaluated candidates"
            ax.text(1.5, index, text, ha="center", va="center", color="#777777", fontsize=8, style="italic")
    for boundary in (2.5, 5.5, 8.5):
        ax.axhline(boundary, color="#D5D9DE", linewidth=0.8, zorder=0)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(11.6, -0.6)
    ax.set_xticks([0, 1, 2, 3], ["0\nStarting proposal", "1", "2", "3"])
    ax.set_xlabel("Candidate iteration (maximum four evaluations per session)", labelpad=8)
    ax.set_yticks(range(12), labels)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E8EAED", linewidth=0.7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    fig.suptitle("Bounded agent repair trajectories on T4", x=0.52, y=0.965, fontsize=14, fontweight="bold")
    fig.text(0.52, 0.913, "Two kernels × two starting faults × three feedback arms; one session per condition",
             ha="center", fontsize=9, color="#454A50")
    handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=item["color"],
                      markeredgecolor="none", markersize=7, label=item["label"]) for item in CATEGORIES.values()]
    handles.append(Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                          markeredgecolor="black", markeredgewidth=1.5, markersize=9, label="Actual final selection"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.083),
               ncol=3, frameon=False, columnspacing=1.6, handletextpad=0.5, fontsize=9)
    fig.text(0.52, 0.047, "Colors use private post hoc verification. Arm A never receives shadow-verifier feedback.",
             ha="center", fontsize=8.5)
    fig.text(0.52, 0.020, "Empty positions were not evaluated. Black rings reflect recorded finish choices, not an oracle optimum.",
             ha="center", fontsize=8.2, color="#555555")
    files = {}
    for suffix in ("png", "pdf"):
        path = output / ("repair_trajectories." + suffix)
        fig.savefig(path, dpi=300, facecolor="white", metadata={"Creator": "CAKE-V raw-evidence plot"})
        files[suffix] = str(path.resolve())
    plt.close(fig)
    data_path = output / "repair_trajectories_data.json"
    data_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files["data"] = str(data_path.resolve())
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="One repair attempt directory containing session folders")
    parser.add_argument("--out", type=Path, required=True, help="Directory for PNG, PDF and raw-derived figure data")
    args = parser.parse_args(argv)
    data = collect_data(args.results)
    files = plot(data, args.out)
    print(json.dumps(dict(**files, observed_sessions=data["observed_sessions"],
                         evaluated_candidates=data["evaluated_candidates"])))


if __name__ == "__main__":
    main()
