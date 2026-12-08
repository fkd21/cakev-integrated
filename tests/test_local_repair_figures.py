"""Reporting regressions; synthetic data stays in pytest's temporary directory."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "local_repair_figures", Path(__file__).resolve().parents[1] / "final_report/make_local_repair_figures.py")
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


def path(cost):
    return [{"iteration": i, "outcome": "correct" if cost is not None and i >= cost else "incorrect"}
            for i in range(5)]


def test_discovery_budget_and_censoring_are_not_conditional_mean():
    rows = [{"trajectory": path(cost), "final_correctness": result}
            for cost, result in [(1, "correct"), (3, "correct"), (None, None)]]
    data = figures.summarize(rows)
    assert [point["successes"] for point in data["success_by_k"]] == [0, 1, 1, 2, 2]
    assert data["conditional_first_repair_mean"] == 2
    assert data["restricted_mean_new_evaluations_cap_4"] == pytest.approx(8 / 3)
    assert data["censored"] == data["no_accepted_candidate"] == 1
    assert data["first_repair_new_evaluations"] == [1, 3, None]


def test_unknown_outcome_is_not_a_verified_repair():
    steps = path(None)
    steps[1]["outcome"] = "unknown"
    assert figures.first_repair(steps) is None


@pytest.fixture
def reports(tmp_path):
    shared = {"target": "sm_75", "preflight_sha256": "a" * 64, "protocol_sha256": "b" * 64}
    runs, trials = [], []
    for workload in figures.WORKLOADS:
        for case in figures.CASES:
            case_cost = 1 if case == "case_1" else 2
            for arm in figures.ARMS:
                for repeat in range(3):
                    cost = None if arm == "A" else case_cost
                    runs.append({"workload": workload, "repair_case": case, "arm": arm, "repeat": repeat,
                                 "observed": True, "protocol_complete": True, "trajectory": path(cost),
                                 "repair": {"observed": cost is not None, "post_seed_charged_candidates": cost},
                                 "final_selection": {"outcome": "selected", "correctness": "incorrect" if arm == "A" else "correct"}})
            for trial in range(3):
                cost = case_cost if trial else None
                trials.append({"workload": workload, "repair_case": case, "trial": trial,
                               "path": path(cost), "repair": {"post_seed_candidates": cost},
                               "selections": {"R-A": {"correctness": "incorrect"},
                                              "R-V": {"correctness": "correct" if cost else None}}})
    ledger = tmp_path / "trajectories.jsonl"
    ledger.write_text("".join(json.dumps(trial) + "\n" for trial in trials), encoding="utf-8")
    agent = {**shared, "profile": "local_repair", "protocol_complete": True, "errors": [],
             "runs": runs, "arms": {arm: {} for arm in figures.ARMS}}
    random = {**shared, "profile": "local_repair_random_replay", "execution_kind": "offline_replay",
              "gpu_evaluations_added": 0, "model_sessions_added": 0, "candidate_budget_including_seed": 5,
              "trials_per_case": 3,
              "trajectory_ledger": {"path": ledger.name, "sha256": figures.sha256(ledger), "records": len(trials)}}
    files = [tmp_path / "agent.json", tmp_path / "random.json"]
    for file, value in zip(files, (agent, random)):
        file.write_text(json.dumps(value), encoding="utf-8")
    return files


def test_full_report_and_offline_control_remain_separate(reports):
    data = figures.collect(*reports)
    assert data["complete_agent_sessions"] == data["expected_agent_sessions"] == 36
    assert data["offline_trajectories"] == 12
    assert data["overall"]["A"]["censored"] == 12
    assert data["overall"]["C"]["restricted_mean_new_evaluations_cap_4"] == 1.5
    assert data["cases"]["case_2"]["C"]["denominator"] == 6
    assert data["overall"]["R-V"]["repaired"] == 8
    assert data["overall"]["R-V"]["correct_final"] == 8
    assert data["overall"]["R-A"]["correct_final"] == 0
    table = figures.latex_table(data)
    assert "R-V & " in table and "Policy & Found & Final & Cens." in table


@pytest.mark.parametrize("mutation", ["hash", "source", "matrix", "incomplete"])
def test_unmatched_or_incomplete_evidence_fails_closed(reports, mutation):
    agent_path, random_path = reports
    agent, random = figures.read_json(agent_path), figures.read_json(random_path)
    if mutation == "hash":
        random["trajectory_ledger"]["sha256"] = "0" * 64
    elif mutation == "source":
        random["preflight_sha256"] = "0" * 64
    elif mutation == "matrix":
        agent["runs"][-1] = deepcopy(agent["runs"][0])
    else:
        agent["protocol_complete"] = False
    agent_path.write_text(json.dumps(agent), encoding="utf-8")
    random_path.write_text(json.dumps(random), encoding="utf-8")
    with pytest.raises(ValueError):
        figures.collect(*reports)
