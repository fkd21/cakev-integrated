"""Build the paper figure from the saved, independently audited raw ledgers."""
from pathlib import Path
import importlib.util
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("repair_plot", ROOT / "tools/plot_repair_results.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
data = module.collect_data(ROOT / "results/t4_repair_20261204/artifacts/repair")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.32, 3.00))
fig.subplots_adjust(left=0.29, right=0.98, top=0.98, bottom=0.29)
colors = {"race": "#D59000", "out_of_bounds": "#A55089", "equivalent": "#007D5C"}
markers = {"race": "s", "out_of_bounds": "^", "equivalent": "o"}
ax.axvspan(-0.30, 0.30, color="#F0F0F0", zorder=0)
labels = []
for i, run in enumerate(data["runs"]):
    kernel = run["workload"].removeprefix("f32_")
    fault = "race" if run["repair_case"] == "dup_store_race" else "OOB"
    labels.append(f"{kernel}/{fault}  {run['arm']}")
    pts = run["candidates"]
    ax.plot([p["iteration"] for p in pts], [i]*len(pts), color="#BFBFBF", lw=0.7, zorder=1)
    for p in pts:
        c = p["category"]
        ax.scatter(p["iteration"], i, s=28, c=colors[c], marker=markers[c], zorder=3)
        if p["selected"]:
            ax.scatter(p["iteration"], i, s=75, facecolors="none", edgecolors="black", linewidths=0.9, zorder=4)
for boundary in (2.5, 5.5, 8.5):
    ax.axhline(boundary, color="#D0D0D0", lw=0.7)
ax.set(xlim=(-0.45,3.45), ylim=(11.6,-0.6), xticks=[0,1,2,3], yticks=range(12), yticklabels=labels)
ax.set_xlabel("Candidate index (0 = start)", fontsize=8.5, labelpad=4)
ax.tick_params(axis="y", length=0, pad=5)
ax.tick_params(axis="x", length=2)
for side in ("top","right","left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#A0A0A0")
handles = [Line2D([],[],color=colors[c],marker=markers[c],ls="",markersize=4.5,label=label)
           for c,label in [("race","Race"),("out_of_bounds","Out of bounds"),("equivalent","Equivalent")]]
handles.append(Line2D([],[],color="black",marker="o",markerfacecolor="none",ls="",markersize=6,label="Final selection"))
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(0.51,0.005),ncol=2,frameon=False,
           fontsize=8,handletextpad=0.4,columnspacing=1.2)
out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "repair_trajectories.pdf")
fig.savefig(out / "repair_trajectories.png",dpi=300)
plt.close(fig)
(out / "repair_trajectories_data.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
print(f"Generated figure from {data['observed_sessions']} sessions and {data['evaluated_candidates']} candidates.")

# Baseline comparison: derive every bar from the saved candidate/selection
# records, retaining the different denominators of the two experiments.
pool = ROOT / "results/t4_pilot_20261203/artifacts/pilot-t4-development-20261204T054350Z-61423145"
fixed = {arm: dict(correct_accepted=0, incorrect_accepted=0, rejected=0, total=0) for arm in "ABC"}
source_hashes = {}
for kernel in ("f32_add", "f32_mul"):
    paired_ids = None
    for arm in "ABC":
        path = pool / f"{kernel}-{arm}-seed0/candidates.jsonl"
        raw = path.read_bytes()
        source_hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        ids = [r["candidate_id"] for r in rows]
        if len(rows) != 63 or len(set(ids)) != 63:
            raise ValueError(f"Incomplete or duplicated fixed pool: {path}")
        if paired_ids is not None and ids != paired_ids:
            raise ValueError(f"Unpaired candidate order: {path}")
        paired_ids = ids
        for row in rows:
            if type(row["accepted"]) is not bool or type(row["ground_truth_correct"]) is not bool:
                raise ValueError(f"Missing correctness/admission label: {path}")
            label = ("correct_accepted" if row["ground_truth_correct"] else "incorrect_accepted") if row["accepted"] else "rejected"
            fixed[arm][label] += 1
            fixed[arm]["total"] += 1

repair = {arm: dict(correct_final=0, total=0) for arm in "ABC"}
if data["observed_sessions"] != 12:
    raise ValueError("Expected all twelve repair sessions")
for run in data["runs"]:
    selected = [p for p in run["candidates"] if p["selected"]]
    if not run["selection_completed"] or len(selected) != 1:
        raise ValueError(f"Missing final selection: {run['run']}")
    repair[run["arm"]]["total"] += 1
    repair[run["arm"]]["correct_final"] += int(selected[0]["category"] == "equivalent")
if any(v["total"] != 4 for v in repair.values()):
    raise ValueError("Expected four final selections per arm")

comparison = dict(fixed_pool=fixed, repair=repair, fixed_source_sha256=source_hashes,
                  repair_source_sha256=data["source_sha256"],
                  notes=["Fixed-pool correctness uses injected recipe labels.",
                         "Repair uses actual finish selections and numeric-pass/equivalent outcomes.",
                         "The fixed pool enumerates paired candidates; repair has one session per case/arm."])
(out / "baseline_comparison_data.json").write_text(json.dumps(comparison,indent=2)+"\n",encoding="utf-8")

from matplotlib.patches import Patch
fig = plt.figure(figsize=(7.0,2.65))
left = fig.add_axes([0.14,0.31,0.41,0.48])
right = fig.add_axes([0.70,0.31,0.27,0.48])
palette = {"correct_accepted":"#007D5C","incorrect_accepted":"#C75A3B","rejected":"#D8DCE0"}
fig.text(0.14,0.95,"(a) Fixed pool",fontweight="bold",fontsize=10,va="top")
fig.text(0.14,0.87,"126 matched candidates per arm",fontsize=9,va="top")
fig.text(0.70,0.95,"(b) Real-agent repair",fontweight="bold",fontsize=10,va="top")
fig.text(0.70,0.87,"4 starting cases per arm",fontsize=9,va="top")
for i,arm in enumerate("ABC"):
    offset = 0
    for key in ("correct_accepted","incorrect_accepted","rejected"):
        count = fixed[arm][key]
        left.barh(i,count,left=offset,color=palette[key],height=0.56,edgecolor="white",linewidth=0.7)
        if count:
            left.text(offset+count/2,i,str(count),ha="center",va="center",fontsize=9,
                      color="#212121" if key=="rejected" else "white",fontweight="bold")
        offset += count
    successes = repair[arm]["correct_final"]
    right.barh(i,successes,color=palette["correct_accepted"],height=0.56)
    if successes:
        right.text(successes-0.12,i,f"{successes}/4",ha="right",va="center",fontsize=10,color="white",fontweight="bold")
    else:
        right.plot([0],[i],marker="|",markersize=12,color="#333333",clip_on=False)
        right.text(0.15,i,"0/4",ha="left",va="center",fontsize=10,color="#333333",fontweight="bold")
left.set(xlim=(0,126),xticks=[0,36,72,108,126],yticks=[0,1,2],yticklabels=["A  Baseline","B  Gate","C  Gate +\ndiagnostics"])
right.set(xlim=(0,4),xticks=range(5),yticks=[0,1,2],yticklabels=["A","B","C"])
left.set_xlabel("Candidate count",fontsize=9)
right.set_xlabel("Correct final selections",fontsize=9)
for ax in (left,right):
    ax.set_ylim(2.55,-0.55)
    ax.tick_params(axis="y",length=0,pad=6,labelsize=9)
    ax.tick_params(axis="x",length=3,labelsize=8.5,color="#999999")
    for side in ("top","right","left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
handles=[Patch(facecolor=palette[k],label=label) for k,label in
         [("correct_accepted","Correct accepted"),("incorrect_accepted","Incorrect accepted"),("rejected","Rejected")]]
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(0.50,0.015),ncol=3,
           frameon=False,fontsize=9,handlelength=1.1,columnspacing=2.2)
fig.savefig(out / "baseline_comparison.pdf")
fig.savefig(out / "baseline_comparison.png",dpi=300)
plt.close(fig)
print(json.dumps(comparison["fixed_pool"]))
print(json.dumps(comparison["repair"]))
