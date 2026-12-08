"""Read-only fixed-pool latency audit; Python standard library only.

Example (from the project root):
  python tmp/pdfs/latency_revision_20261207/analysis/audit_fixed_pool_latency.py \
    --evidence-dir integrated/results/t4_pilot_20261203 \
    --out-dir tmp/pdfs/latency_revision_20261207/analysis

No GPU operations, imports of production code, or source-data writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one path, found {paths}")
    return paths[0]


def compact(row):
    return {
        "candidate_id": row["candidate_id"],
        "iteration_zero_based": row["iteration"],
        "schedule": row["candidate"]["schedule"],
        "rewrites": row["candidate"]["rewrites"],
        "accepted": row["accepted"],
        "numeric_passed": row["numeric"]["passed"],
        "ground_truth_correct": row["ground_truth_correct"],
        "verifier_passed": (row.get("verifier") or {}).get("passed"),
        "verifier_verdict": (row.get("verifier") or {}).get("verdict"),
        "timing": row["timing"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence_dir.resolve()
    artifacts = evidence / "artifacts"
    pilot = one(artifacts.glob("pilot-t4-development-*"))
    executed = one(artifacts.glob("evidence-t4-development/*/source_effective.zip"))
    manifest = json.loads((artifacts / "SHA256.json").read_text())
    input_hashes = {}

    def check_input(path):
        relative = path.relative_to(artifacts).as_posix()
        digest = sha256(path)
        if manifest.get(relative) != digest:
            raise ValueError(f"Frozen manifest mismatch: {relative}")
        input_hashes[relative] = digest

    check_input(executed)
    check_input(executed.with_name("16-pilot.json"))
    check_input(executed.with_name("source_snapshot_note.json"))
    with zipfile.ZipFile(executed) as source:
        source_names = ["integrated/cakev/" + name for name in (
            "timing.py", "pipeline.py", "contracts.py", "experiment.py",
            "contracts/f32_add.json", "contracts/f32_mul.json")]
        source_hashes = {name: hashlib.sha256(source.read(name)).hexdigest()
                         for name in source_names}
        contracts = {kernel: json.loads(source.read(f"integrated/cakev/contracts/{kernel}.json"))
                     for kernel in ("f32_add", "f32_mul")}

    groups = []
    all_timings = []
    for kernel in ("f32_add", "f32_mul"):
        for arm in ("A", "B", "C"):
            directory = pilot / f"{kernel}-{arm}-seed0"
            summary_path = directory / "summary.json"
            rows_path = directory / "candidates.jsonl"
            check_input(summary_path)
            check_input(rows_path)
            summary = json.loads(summary_path.read_text())
            rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
            if len(rows) != 63 or [r["iteration"] for r in rows] != list(range(63)):
                raise ValueError(f"Unexpected candidate ledger: {directory}")
            if len({r["candidate_id"] for r in rows}) != 63:
                raise ValueError(f"Duplicate candidate ids: {directory}")
            accepted = [r for r in rows if r["accepted"]]
            timed = [r for r in rows if r.get("timing") is not None]
            eligible = [r for r in accepted if r.get("timing") is not None]
            if len(accepted) != summary["accepted"] or len(accepted) != len(timed):
                raise ValueError(f"Accepted/timed count disagreement: {directory}")
            expected_timed = 45 if arm == "A" else 18
            if len(timed) != expected_timed:
                raise ValueError(f"Unexpected timed count: {directory}")
            for row in timed:
                timing = row["timing"]
                if (timing["warmup"], timing["iterations"], timing["flush_l2"]) != (20, 200, True):
                    raise ValueError(f"Unexpected timing protocol: {directory}")
                if timing["device"]["name"] != "Tesla T4":
                    raise ValueError(f"Unexpected timing GPU: {directory}")
                all_timings.append(timing)
            selected = one(r for r in rows if r["candidate_id"] == summary["selected_candidate_id"])
            measured_min = min(eligible, key=lambda r: r["timing"]["median_us"])
            if measured_min["candidate_id"] != selected["candidate_id"]:
                raise ValueError(f"Summary does not select first minimum: {directory}")
            if summary["selected_candidate_correct"] != selected["ground_truth_correct"]:
                raise ValueError(f"Summary correctness mismatch: {directory}")
            verified = [r for r in timed if r["ground_truth_correct"] and r["numeric"]["passed"]
                        and r["verifier"]["passed"] and r["verifier"]["verdict"] == "equivalent"]
            if len(verified) != 18:
                raise ValueError(f"Unexpected verified candidate count: {directory}")
            valid_minimum = min(r["timing"]["median_us"] for r in verified)
            if summary["best_valid_latency_us"] != valid_minimum:
                raise ValueError(f"Summary best-valid latency mismatch: {directory}")
            clean = [r for r in timed if r["candidate"]["rewrites"] == []]
            selected_schedule = selected["candidate"]["schedule"]
            tile = selected_schedule["threads"] * selected_schedule["vector_width"]
            aligned = next({"threads": tile // width, "vector_width": width}
                           for width in (1, 2, 4) if tile % width == 0 and tile // width <= 1024)
            def clean_at(schedule):
                found = [r for r in clean if r["candidate"]["schedule"] == schedule]
                return compact(one(found)) if found else None
            groups.append({
                "kernel": kernel, "arm": arm, "seed": 0, "shape": summary["shape"],
                "candidate_count": len(rows), "eligible_timed_count": len(eligible),
                "verified_timed_count": len(verified),
                "selected": compact(selected),
                "selected_is_first_measured_minimum_of_eligible": True,
                "eligible_minimum_tied_candidate_ids": [r["candidate_id"] for r in eligible
                    if r["timing"]["median_us"] == selected["timing"]["median_us"]],
                "fastest_verified_median_us": valid_minimum,
                "fastest_verified_tied_candidates": [compact(r) for r in verified
                    if r["timing"]["median_us"] == valid_minimum],
                "same_schedule_no_rewrite": clean_at(selected_schedule),
                "contract_reference_schedule": contracts[kernel]["reference_schedule"],
                "contract_reference_schedule_no_rewrite": clean_at(contracts[kernel]["reference_schedule"]),
                "selected_verifier_aligned_reference_schedule": aligned,
                "selected_verifier_aligned_reference_no_rewrite": clean_at(aligned),
                "all_no_rewrite_candidates": [compact(r) for r in clean],
                "source_summary": summary_path.relative_to(evidence).as_posix(),
                "source_candidates": rows_path.relative_to(evidence).as_posix(),
            })

    timing_keys = sorted(set().union(*(t.keys() for t in all_timings)))
    if any(k in timing_keys for k in ("samples", "samples_us", "raw_samples", "p25_us", "p75_us")):
        raise ValueError("Additional sample/quartile evidence found: update audit before interpreting")
    result = {
        "schema": "cakev.fixed-pool-latency-audit/v1",
        "evidence_dir": str(evidence), "input_sha256": input_hashes,
        "artifact_manifest_sha256": sha256(artifacts / "SHA256.json"),
        "analysis_script_sha256": sha256(Path(__file__)),
        "executed_source_members_sha256": source_hashes,
        "checks_passed": True, "groups": groups,
        "measurement": {
            "gpu": "Tesla T4", "target": "sm_75", "shape": 127,
            "warmup": 20, "iterations": 200, "flush_l2": True,
            "timing_reports": len(all_timings),
            "event_samples_computed_but_not_serialized": sum(t["iterations"] for t in all_timings),
            "available_timing_keys": timing_keys, "p25_p75_available": False,
            "raw_event_samples_serialized": False,
            "unit": "microseconds", "independent_pool_repeats": 1,
            "timed_region": "CUDA current-stream start/end events around one asynchronous kernel launch; flush precedes start event",
            "percentile_definition": "sorted_samples[round(q*(n-1))] (Python rounding), q=0.10 or 0.90",
        },
        "interpretation": [
            "Selected means first minimum measured median among each arm's accepted and timed candidates, including ties.",
            "A accepts numerical passes and only shadow-verifies; both selected A candidates have actual out_of_bounds verdicts.",
            "B/C accept only numerical passes with equivalent verifier result; their selected candidates are verified within this verifier's scope.",
            "p10/p90 summarize 200 launches of one timing batch; they are not confidence intervals on a median or an across-run comparison.",
            "No raw event samples, quartiles, standard deviations, or confidence intervals were saved by the executed TimingReport.",
            "One fixed-pool seed and fixed A/B/C execution order do not establish statistically fastest schedules or speedup.",
            "No-rewrite comparisons reuse actual measurements from the same group/shape/protocol. The contract reference schedule is 256x4; semantic verification uses a CTA-aligned reference which can differ.",
            "These 127-element kernel latency measurements are separate from agent wall time and search-cost metrics in later studies.",
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "fixed_pool_latency_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["Fixed-pool latency audit (microseconds; observed minima, not statistical winners)",
             "kernel arm threads/vw rewrite median p10 p90 valid eligible minimum_ties fastest_verified"]
    for g in groups:
        s = g["selected"]; t = s["timing"]; schedule = s["schedule"]
        lines.append(f"{g['kernel']} {g['arm']} {schedule['threads']}/{schedule['vector_width']} "
                     f"{','.join(s['rewrites']) or 'none'} {t['median_us']:.6f} {t['p10_us']:.6f} "
                     f"{t['p90_us']:.6f} {s['ground_truth_correct']} {g['eligible_timed_count']} "
                     f"{len(g['eligible_minimum_tied_candidate_ids'])} {g['fastest_verified_median_us']:.6f}")
    lines += ["", *result["interpretation"], "", "Input hashes (relative to artifacts):"]
    lines += [f"{digest}  {name}" for name, digest in sorted(input_hashes.items())]
    (args.out_dir / "fixed_pool_latency_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"Checked {len(input_hashes)} frozen input hashes; wrote {args.out_dir}")


if __name__ == "__main__":
    main()
