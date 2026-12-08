import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AGENT = "#2a78d6"
RANDOM = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    optimum = report["optimum"]

    plt.rcParams.update({"font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)

    steps = range(1, len(report["random"]) + 1)
    ax.fill_between(steps, [s["p10"] for s in report["random"]], [s["p90"] for s in report["random"]],
                    color=RANDOM, alpha=0.15, linewidth=0, label="Random search (p10 to p90)")
    ax.plot(steps, [s["median"] for s in report["random"]], color=RANDOM, linewidth=2.5,
            label="Random search (median)")
    for index, run in enumerate(report["runs"]):
        curve = run["curve"]
        ax.plot(range(1, len(curve) + 1), curve, color=AGENT, linewidth=2.5, marker="o", markersize=5,
                alpha=0.9, label="Codex agent (3 runs)" if index == 0 else None)

    ax.axhline(optimum, color=MUTED, linewidth=1.5, linestyle="--")
    ax.text(len(steps), optimum + 0.02, "sweep optimum %.2fx" % optimum, ha="right", va="bottom", color=MUTED)

    ax.set_xlabel("Candidates submitted")
    ax.set_ylabel("Best speedup vs reference")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlim(0.7, len(steps) + 0.3)
    ax.set_ylim(0, 1.65)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".svg"))


if __name__ == "__main__":
    main()
