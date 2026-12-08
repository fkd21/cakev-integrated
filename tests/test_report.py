"""Seed aggregation and the report writer (no GPU needed)."""

import json

from cakev.cli import _seeds
from cakev.report import aggregate_runs, write_report


def _summary(seed, config, incorrect, verified):
    return {
        "kernel": "f32_add",
        "config": config,
        "seed": seed,
        "budget": 4,
        "accepted": 3,
        "incorrect_acceptances": incorrect,
        "verified_fraction_of_accepted": verified,
        "iterations_to_first_verified": None if verified is None else 1,
        "verification_gating_s": 0.0,
        "best_valid_latency_us": 10.0 + seed,
        "verifier": "label-oracle (test only)",
        "proposer": "random(seed=%d,p_rewrite=0.50)" % seed,
        "target": "sm_80",
    }


def test_seed_ranges():
    assert _seeds("3") == [3]
    assert _seeds("0-2,5") == [0, 1, 2, 5]


def test_aggregate_runs():
    rows = aggregate_runs(
        [_summary(0, "A", 2, 0.5), _summary(1, "A", 4, None), _summary(0, "B", 0, 1.0)]
    )
    first = rows[0]
    assert (first["kernel"], first["config"], first["runs"], first["seeds"]) == ("f32_add", "A", 2, [0, 1])
    assert first["metrics"]["incorrect_acceptances"]["mean"] == 3.0
    assert abs(first["metrics"]["incorrect_acceptances"]["std"] - 2 ** 0.5) < 1e-12
    # Undefined in one run: averaged over the run where it is defined, and labelled.
    assert first["metrics"]["verified_fraction_of_accepted"]["n"] == 1
    assert "(1/2 runs)" in first["display"]["verified_fraction_of_accepted"]
    assert rows[1]["config"] == "B" and rows[1]["display"]["incorrect_acceptances"] == "0"


def test_write_report(tmp_path):
    (tmp_path / "demo").mkdir()
    summaries = [_summary(0, "A", 2, 0.5), _summary(0, "B", 0, 1.0)]
    (tmp_path / "demo" / "summary.json").write_text(json.dumps(summaries), encoding="utf-8")
    (tmp_path / "bench").mkdir()
    bench = [
        {"kernel": "f32_add", "threads": t, "vector_width": w, "numeric": "pass",
         "median_us": 100.0 * w + t / 32, "gbps": 200.0}
        for t in (32, 64) for w in (1, 2)
    ]
    (tmp_path / "bench" / "bench.json").write_text(json.dumps(bench), encoding="utf-8")
    text = write_report(tmp_path).read_text(encoding="utf-8")
    assert "label-oracle" in text and "Warning" in text
    assert "Best: threads=32, vector_width=1" in text
    assert "| f32_add | B | 1 |" in text
