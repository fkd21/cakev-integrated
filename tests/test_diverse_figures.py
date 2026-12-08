"""Censoring and early-success arithmetic in publication summaries."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("diverse_figures", Path(__file__).parents[1] / "final_report/make_diverse_figures.py")
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


def test_last_attempt_success_and_failure_share_cost_but_not_success_rate():
    value = figures.summarize([{"cost": 4, "distance": 3}, {"cost": None, "distance": 3}])
    assert value["capped_cost"] == value["conditional_cost"] == 4
    assert value["repaired"] == value["censored"] == 1
    assert value["capped_excess"] == 1
    assert [row["successes"] for row in value["success_by_k"]] == [0, 0, 0, 0, 1]


def test_early_stop_cost_excludes_seed_and_failed_runs_remain_in_capped_mean():
    value = figures.summarize([{"cost": 2, "distance": 2}, {"cost": 3, "distance": 3}, {"cost": None, "distance": 2}])
    assert value["capped_cost"] == 3 and value["conditional_cost"] == 2.5
    assert value["capped_excess"] == pytest.approx(2 / 3)
    assert [row["successes"] for row in value["success_by_k"]] == [0, 0, 1, 2, 2]


def test_no_valid_sessions_is_unknown_not_zero_success_rate():
    value = figures.summarize([])
    assert value["n"] == 0 and value["capped_cost"] is value["conditional_cost"] is None
    assert all(row["n"] == 0 for row in value["success_by_k"])
