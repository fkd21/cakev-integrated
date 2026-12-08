"""Tables and figures for the write-up, built from the folders that ``mutants``,
``bench`` and ``demo`` write (``results/{mutants,bench,demo}``).

``aggregate_runs`` is also used by ``demo`` to summarise several seeds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

METRICS = (
    "accepted",
    "incorrect_acceptances",
    "verified_fraction_of_accepted",
    "iterations_to_first_verified",
    "iterations_to_first_correct_accept",
    "verification_gating_s",
    "verification_shadow_s",
    "verification_overhead_fraction",
    "reference_export_s",
    "best_valid_latency_us",
)

# Categorical slots 1-3 of the reference chart palette (blue, orange, aqua);
# validated all-pairs for colour-vision deficiency on the light surface.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
AXIS = "#c9c8c2"


# ---- aggregation over seeds -------------------------------------------------------


def _stats(values: Sequence[Any]) -> Dict[str, Any]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = sum(present) / len(present)
    std = (
        math.sqrt(sum((value - mean) ** 2 for value in present) / (len(present) - 1))
        if len(present) > 1
        else 0.0
    )
    return {"n": len(present), "mean": mean, "std": std, "min": min(present), "max": max(present)}


def _num(value: float) -> str:
    if float(value).is_integer() and abs(value) < 1e6:
        return str(int(value))
    if abs(value) >= 100:
        return "%.1f" % value
    return "%.3g" % value


def _fmt(stat: Dict[str, Any], runs: int) -> str:
    if stat["mean"] is None:
        return "n/a"
    text = _num(stat["mean"])
    if runs > 1:
        text += " ± " + _num(stat["std"])
    if stat["n"] < runs:
        text += " (%d/%d runs)" % (stat["n"], runs)
    return text


def aggregate_runs(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mean, sample std, min and max of every metric per (kernel, config).

    A metric that is undefined in some runs (for example no verified candidate,
    so no ``iterations_to_first_verified``) is averaged over the runs where it is
    defined, and ``n`` says how many those were.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in summaries:
        groups.setdefault((row["kernel"], row["config"]), []).append(row)
    result = []
    for (kernel, config), rows in groups.items():
        metrics = {name: _stats([row.get(name) for row in rows]) for name in METRICS}
        display: Dict[str, Any] = {"kernel": kernel, "config": config, "runs": len(rows)}
        for name, stat in metrics.items():
            display[name] = _fmt(stat, len(rows))
        first = rows[0]
        result.append(
            {
                "kernel": kernel,
                "config": config,
                "runs": len(rows),
                "seeds": [row.get("seed") for row in rows],
                "budget": first.get("budget"),
                "proposer": first.get("proposer"),
                "verifier": first.get("verifier"),
                "target": first.get("target"),
                "metrics": metrics,
                "display": display,
            }
        )
    return result


# ---- report -----------------------------------------------------------------------


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _md_table(rows: Sequence[Dict[str, Any]], columns: Sequence[Tuple[str, str]]) -> str:
    lines = [
        "| " + " | ".join(header for _, header in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = _num(value)
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _environment_section(env: Optional[Dict[str, Any]]) -> List[str]:
    if not env:
        return ["No `env.json` found; GPU and software versions are unknown.", ""]
    capability = env.get("capability")
    if isinstance(capability, (list, tuple)) and len(capability) == 2:
        capability = "%d.%d" % tuple(capability)
    lines = [
        "| | |",
        "| --- | --- |",
        "| GPU | %s (capability %s) |" % (env.get("gpu", "?"), capability or "?"),
        "| cake-ir target | `%s`%s |"
        % (env.get("target"), " (development-only target)" if env.get("target_is_dev_only") else ""),
        "| nvcc | %s |" % env.get("nvcc_version", "?"),
        "| torch | %s (CUDA %s) |" % (env.get("torch", "?"), env.get("torch_cuda", "?")),
        "| cake-ir | %s |" % env.get("cake_ir", "?"),
        "| Python | %s |" % env.get("python", "?"),
        "| Created (UTC) | %s |" % env.get("created_utc", "?"),
        "",
    ]
    if env.get("target_is_dev_only"):
        lines += [
            "> **Note:** this GPU uses a development-only target that cake-ir does not "
            "support upstream. Use these latencies for debugging, not as headline numbers.",
            "",
        ]
    return lines


def _mutants_section(rows: List[Dict[str, Any]]) -> List[str]:
    columns = [
        ("kernel", "Kernel"),
        ("rewrite", "Rewrite"),
        ("correct", "Correct"),
        ("numeric", "Numeric test"),
        ("mismatches", "Mismatches"),
        ("unwritten", "Unwritten"),
        ("expected_verifier", "Expected verifier verdict"),
        ("as_expected", "Numeric as expected"),
    ]
    silent = sorted(
        {row["rewrite"] for row in rows if not row.get("correct") and row.get("numeric") == "pass"}
    )
    lines = ["## Rewrites under the FP32 numeric test", "", _md_table(rows, columns), ""]
    if silent:
        lines += [
            "Incorrect rewrites that pass the numeric test: %s. Only a verifier gate can "
            "reject these." % ", ".join("`%s`" % name for name in silent),
            "",
        ]
    return lines


def _end_label_positions(values: List[float], min_gap: float) -> List[float]:
    """Nudge end-of-line labels apart so they do not overlap."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    placed = list(values)
    for previous, current in zip(order, order[1:]):
        if placed[current] - placed[previous] < min_gap:
            placed[current] = placed[previous] + min_gap
    return placed


def _plot_bench(rows: List[Dict[str, Any]], path: Path, device: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    timed = [row for row in rows if row.get("median_us") is not None]
    if not timed:
        return False
    kernels = list(dict.fromkeys(row["kernel"] for row in timed))
    widths = sorted({row["vector_width"] for row in timed})
    threads = sorted({row["threads"] for row in timed})
    # These kernels are bandwidth bound, so every schedule lands in a narrow band.
    # A zero baseline would flatten the whole plot into one line, so the axis covers
    # the data's own range and the subtitle says so and gives the spread.
    values = [row["median_us"] for row in timed]
    low, high = min(values), max(values)
    pad = (high - low) * 0.35 or high * 0.02
    bottom, top = low - pad, high + pad
    spread = (high - low) / low * 100.0

    fig, axes = plt.subplots(
        1, len(kernels), figsize=(4.4 * len(kernels), 3.6), dpi=150, sharey=True, squeeze=False
    )
    fig.patch.set_facecolor(SURFACE)
    handles = []
    for ax, kernel in zip(axes[0], kernels):
        ax.set_facecolor(SURFACE)
        ends: List[Tuple[float, float, str]] = []
        for index, width in enumerate(widths):
            points = sorted(
                (row["threads"], row["median_us"])
                for row in timed
                if row["kernel"] == kernel and row["vector_width"] == width
            )
            if not points:
                continue
            xs, ys = zip(*points)
            color = SERIES[index % len(SERIES)]
            (line,) = ax.plot(
                xs, ys, color=color, linewidth=1.6, marker=MARKERS[index % len(MARKERS)],
                markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                label="vector_width = %d" % width, zorder=3,
            )
            if ax is axes[0][0]:
                handles.append(line)
            ends.append((ys[-1], xs[-1], "w=%d" % width))
        # Direct labels at the line ends (nudged apart), in text ink, not series colour.
        placed = _end_label_positions(
            [value for value, _, _ in ends], min_gap=(top - bottom) * 0.07
        )
        for (_value, x_end, label), y in zip(ends, placed):
            ax.annotate(label, (x_end, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT_SECONDARY, annotation_clip=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks(threads)
        ax.set_xticklabels([str(value) for value in threads])
        ax.minorticks_off()
        ax.set_ylim(bottom, top)
        ax.set_title(kernel, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("threads per block", fontsize=9, color=TEXT_SECONDARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axes[0][0].set_ylabel("median latency (µs), cold L2", fontsize=9, color=TEXT_SECONDARY)
    fig.suptitle("Latency by schedule on %s" % device, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.text(
        0.01, 0.905,
        "Fastest and slowest schedule differ by %.0f%%; the y axis covers that range and does "
        "not start at zero." % spread,
        fontsize=8, color=TEXT_SECONDARY, ha="left",
    )
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=8,
               labelcolor=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 0.97, 0.87))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return True


def _bench_section(rows: List[Dict[str, Any]], out: Path, device: str) -> List[str]:
    lines = ["## GPU timing over the schedule space", ""]
    figure = out / "bench_latency.png"
    if _plot_bench(rows, figure, device):
        lines += ["![Latency by schedule](%s)" % figure.name, ""]
    for kernel in dict.fromkeys(row["kernel"] for row in rows):
        mine = [row for row in rows if row["kernel"] == kernel]
        widths = sorted({row["vector_width"] for row in mine})
        grid: Dict[int, Dict[str, Any]] = {}
        for row in mine:
            cell = grid.setdefault(row["threads"], {"threads": row["threads"]})
            if row.get("median_us") is None:
                cell["w%d" % row["vector_width"]] = row.get("numeric", "export failed")
            else:
                mark = "" if row.get("numeric") == "pass" else " (numeric fail)"
                cell["w%d" % row["vector_width"]] = "%s µs, %s GB/s%s" % (
                    _num(row["median_us"]), _num(row.get("gbps") or 0.0), mark)
        columns = [("threads", "threads")] + [("w%d" % w, "vector_width %d" % w) for w in widths]
        lines += ["### %s (median latency, effective bandwidth)" % kernel, "",
                  _md_table([grid[key] for key in sorted(grid)], columns), ""]
        valid = [row for row in mine if row.get("median_us") is not None and row.get("numeric") == "pass"]
        if valid:
            best = min(valid, key=lambda row: row["median_us"])
            worst = max(valid, key=lambda row: row["median_us"])
            lines += [
                "Best: threads=%d, vector_width=%d at %s µs (%s GB/s). Slowest: threads=%d, "
                "vector_width=%d at %s µs, %.2fx the best."
                % (best["threads"], best["vector_width"], _num(best["median_us"]),
                   _num(best.get("gbps") or 0.0), worst["threads"], worst["vector_width"],
                   _num(worst["median_us"]), worst["median_us"] / best["median_us"]),
                "",
            ]
    return lines


def _demo_section(summaries: List[Dict[str, Any]], aggregated: List[Dict[str, Any]]) -> List[str]:
    verifiers = sorted({str(row.get("verifier")) for row in summaries})
    proposers = sorted({str(row.get("proposer")) for row in summaries})
    seeds = sorted({row.get("seed") for row in summaries if row.get("seed") is not None})
    budget = sorted({row.get("budget") for row in summaries})
    lines = ["## A/B/C search loop", ""]
    if any("label-oracle" in name for name in verifiers):
        lines += [
            "> **Warning:** these runs used `label-oracle`, a test-only stand-in that answers "
            "from the ground-truth labels. The verification numbers below are not verification "
            "results; they only show that the loop and the metrics work.",
            "",
        ]
    lines += [
        "Verifier: %s. Proposer: %s. Budget: %s candidates per run. Seeds: %s."
        % (", ".join(verifiers), "; ".join(proposers), ", ".join(str(b) for b in budget),
           ", ".join(str(s) for s in seeds) or "n/a"),
        "",
        "Values are mean ± sample standard deviation over seeds. Every configuration with the "
        "same seed sees the same candidate stream from a feedback-blind proposer.",
        "",
    ]
    columns = [
        ("kernel", "Kernel"),
        ("config", "Config"),
        ("runs", "Runs"),
        ("accepted", "Accepted"),
        ("incorrect_acceptances", "Incorrect accepted"),
        ("verified_fraction_of_accepted", "Verified fraction"),
        ("iterations_to_first_verified", "Iterations to first verified"),
        ("verification_gating_s", "Gating time (s)"),
        ("verification_overhead_fraction", "Gating share of loop"),
        ("reference_export_s", "Reference export (s)"),
        ("best_valid_latency_us", "Best valid latency (µs)"),
    ]
    lines += [_md_table([row["display"] for row in aggregated], columns), ""]
    return lines


def write_report(results: Path, out: Optional[Path] = None) -> Path:
    out = out or results / "report"
    out.mkdir(parents=True, exist_ok=True)
    env = None
    for name in ("bench", "demo", "mutants"):
        env = _load(results / name / "env.json")
        if env:
            break
    device = (env or {}).get("gpu", "unknown GPU")
    lines = ["# CAKE-V results", "", "Generated by `python -m cakev report` from `%s`." % results,
             "", "## Environment", ""]
    lines += _environment_section(env)

    mutants = _load(results / "mutants" / "mutants.json")
    if mutants:
        lines += _mutants_section(mutants)
    bench = _load(results / "bench" / "bench.json")
    if bench:
        lines += _bench_section(bench, out, device)
    summaries = _load(results / "demo" / "summary.json")
    if summaries:
        aggregated = _load(results / "demo" / "aggregate.json") or aggregate_runs(summaries)
        lines += _demo_section(summaries, aggregated)
    if not (mutants or bench or summaries):
        lines += ["No results found under `%s`." % results, ""]

    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
