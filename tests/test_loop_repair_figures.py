"""Reporting checks using synthetic fixtures confined to pytest temporary files."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "loop_repair_figures", Path(__file__).resolve().parents[1] / "final_report/make_loop_repair_figures.py")
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


def trajectory(cost):
    # A later regression must not erase discovery of an earlier correct node.
    return [{"iteration": i, "outcome": "correct" if i == cost else "incorrect"} for i in range(5)]


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def reports(tmp_path):
    shared = {"target": "sm_75", "preflight_sha256": "a" * 64, "protocol_sha256": "b" * 64}
    runs, trials = [], []
    for workload in figures.WORKLOADS:
        for case in figures.CASES:
            for condition in figures.CONDITIONS:
                arm, loop = condition.split("_")
                for repeat in range(3):
                    cost = {"B_old": 4, "C_old": 3, "B_new": 3, "C_new": None}[condition]
                    runs.append({"workload": workload, "repair_case": case, "condition": condition,
                        "arm": arm, "loop": loop, "repeat": repeat, "observed": True,
                        "protocol_complete": True, "errors": [], "trajectory": trajectory(cost),
                        "repair": {"observed": cost is not None, "post_seed_charged_candidates": cost},
                        "final_selection": {"outcome": "selected" if cost is not None else "no_accepted_candidate",
                                            "correctness": "correct" if cost is not None else None},
                        "wall_s": 10.5, "tool_calls": 8,
                        "transcript": {"usage": {"input_tokens": 100, "cached_input_tokens": 75, "output_tokens": 12}},
                        "behavior": {"successful_submissions": 5, "duplicate_submissions": 0,
                                     "invalid_submissions": 0, "comparisons": 4 if loop == "new" else 0,
                                     "alternatives_recorded": 8 if loop == "new" else 0}})
            for trial in range(3):
                cost = (3, 4, None)[trial]
                trials.append({"workload": workload, "repair_case": case, "trial": trial,
                    "path": trajectory(cost), "repair": {"post_seed_candidates": cost},
                    "selections": {"R-V": {"correctness": "correct" if cost is not None else None}}})
    ledger = tmp_path / "trajectories.jsonl"
    ledger.write_text("".join(json.dumps(trial) + "\n" for trial in trials), encoding="utf-8")
    agent = {**shared, "profile": "loop_repair", "protocol_complete": True, "errors": [],
             "expected_sessions": 48, "runs": runs, "execution_source_sha256": {"source.py": "c" * 64}}
    random = {**shared, "profile": "loop_repair_random_replay", "execution_kind": "offline_replay",
              "gpu_evaluations_added": 0, "model_sessions_added": 0, "candidate_budget_including_seed": 5,
              "source_sha256": agent["execution_source_sha256"], "trials_per_case": 3,
              "trajectory_ledger": {"path": ledger.name, "sha256": figures.digest(ledger), "records": len(trials)}}
    files = [tmp_path / "agent.json", tmp_path / "random.json"]
    for file, value in zip(files, (agent, random)):
        save(file, value)
    return files


def test_discovery_includes_late_success_but_capped_cost_does_not_distinguish_failure():
    rows = [{"cost": cost, "final_correctness": "correct" if cost is not None else None}
            for cost in (3, 4, None)]
    data = figures.summarize(rows)
    assert [item["successes"] for item in data["success_by_k"]] == [0, 0, 0, 1, 2]
    assert data["conditional_first_repair_mean"] == 3.5
    assert data["restricted_mean_new_evaluations_cap_4"] == pytest.approx(11 / 3)
    assert data["first_repair_new_evaluations"] == [3, 4, None]
    assert data["censored"] == data["no_accepted_candidate"] == 1
    success, failure = figures.summarize(rows[1:2]), figures.summarize(rows[2:])
    assert success["restricted_mean_new_evaluations_cap_4"] == failure["restricted_mean_new_evaluations_cap_4"] == 4
    assert success["repaired"] == 1 and failure["repaired"] == 0
    path = trajectory(3)
    path[1]["outcome"] = "unknown"
    assert figures.first_repair(path) == 3


def test_complete_matrix_and_replay_have_separate_denominators_and_provenance(reports):
    data = figures.collect(*reports)
    assert data["complete_agent_sessions"] == data["expected_agent_sessions"] == 48
    assert data["offline_trajectories"] == 12
    assert data["random_gpu_evaluations_added"] == data["random_model_sessions_added"] == 0
    assert data["overall"]["C_new"]["censored"] == 12
    assert data["overall"]["R-V"]["repaired"] == 8
    assert data["cases"]["case_2"]["B_old"]["denominator"] == 6
    assert data["workload_cases"]["f32_add/case_1"]["C_old"]["denominator"] == 3
    assert data["completion"]["B_old"] == {"expected": 12, "observed": 12, "complete": 12, "missing": 0, "invalid_observed": 0}
    assert len(data["source_sha256"]) == 3
    assert data["generator_sha256"] == figures.digest(figures.__file__)
    table = figures.latex_table(data)
    assert r"B\_old & 12/12 & 12/12 & 0 & 4.00" in table
    assert r"C\_new & 0/12 & 0/12 & 12 & 4.00" in table
    assert "R-V & 8/12 & 8/12 & 4 & 3.67" in table


def test_resource_totals_use_input_minus_cached_with_missing_coverage(reports):
    agent_path, _ = reports
    agent = figures.read_json(agent_path)
    data = figures.collect(*reports)
    resource = data["resources"]["B_new"]
    assert resource["input_tokens"]["total"] == 1200
    assert resource["uncached_input_tokens"]["total"] == 300
    assert resource["output_tokens"]["total"] == 144
    assert resource["behavior"]["alternatives_recorded"]["total"] == 96
    selected = next(run for run in agent["runs"] if run["condition"] == "B_new")
    selected["transcript"]["usage"]["cached_input_tokens"] = None
    save(agent_path, agent)
    resource = figures.collect(*reports)["resources"]["B_new"]
    assert resource["input_tokens"]["total"] == 1200
    assert resource["uncached_input_tokens"] == {"observed_sessions": 12, "known_sessions": 11,
        "known_total": 275, "total": None, "mean": 25}


def test_factorial_contrasts_match_cells_and_keep_interaction_sign(reports):
    contrasts = figures.collect(*reports)["factorial_contrasts"]
    assert contrasts["diagnostic_old"]["mean_capped_cost_difference"] == -1
    assert contrasts["diagnostic_new"]["mean_capped_cost_difference"] == 1
    assert contrasts["loop_B"]["mean_capped_cost_difference"] == -1
    assert contrasts["loop_C"]["mean_capped_cost_difference"] == 1
    assert contrasts["interaction"]["mean_capped_cost_difference"] == 2
    assert contrasts["diagnostic_new"]["mean_repair_rate_difference"] == -1
    assert contrasts["interaction"]["mean_repair_rate_difference"] == -1
    assert contrasts["interaction"]["complete_blocks"] == 12
    assert all(value["complete_pairs"] == 12 for key, value in contrasts.items() if key != "interaction")


def test_partial_runs_require_explicit_opt_in_and_do_not_hide_missing_cells(reports):
    agent_path, _ = reports
    agent = figures.read_json(agent_path)
    agent["protocol_complete"] = False
    first = agent["runs"][0]
    first.update(observed=False, protocol_complete=False, errors=["session missing"])
    second = next(run for run in agent["runs"] if run["condition"] == "C_old")
    second.update(protocol_complete=False, errors=["interrupted"])
    save(agent_path, agent)
    with pytest.raises(ValueError, match="incomplete experiment"):
        figures.collect(*reports)
    data = figures.collect(*reports, allow_incomplete=True)
    assert data["complete_agent_sessions"] == 46
    assert data["completion"]["B_old"]["missing"] == 1
    assert data["completion"]["C_old"]["invalid_observed"] == 1
    assert data["overall"]["C_old"]["denominator"] == 11
    assert data["resources"]["B_old"]["input_tokens"]["observed_sessions"] == 11
    assert data["resources"]["C_old"]["input_tokens"]["observed_sessions"] == 12
    assert data["factorial_contrasts"]["diagnostic_old"]["complete_pairs"] == 11
    assert data["factorial_contrasts"]["interaction"]["complete_blocks"] == 11
    assert "Incomplete experiment" in figures.latex_table(data)


@pytest.mark.parametrize("mutation", ["hash", "source", "protocol", "matrix", "factor", "repair", "final", "tokens", "false_complete"])
def test_conflicting_or_unmatched_evidence_is_rejected(reports, mutation):
    agent_path, random_path = reports
    agent, random = figures.read_json(agent_path), figures.read_json(random_path)
    if mutation == "hash":
        random["trajectory_ledger"]["sha256"] = "0" * 64
    elif mutation == "source":
        random["source_sha256"] = {"source.py": "0" * 64}
    elif mutation == "protocol":
        random["protocol_sha256"] = "0" * 64
    elif mutation == "matrix":
        agent["runs"][-1] = deepcopy(agent["runs"][0])
    elif mutation == "factor":
        agent["runs"][0]["loop"] = "new"
    elif mutation == "repair":
        agent["runs"][0]["repair"]["post_seed_charged_candidates"] = 3
    elif mutation == "final":
        agent["runs"][0]["final_selection"]["correctness"] = "incorrect"
    elif mutation == "tokens":
        agent["runs"][0]["transcript"]["usage"]["cached_input_tokens"] = 101
    else:
        agent["runs"][0]["protocol_complete"] = False
    save(agent_path, agent)
    save(random_path, random)
    with pytest.raises(ValueError):
        figures.collect(*reports)


def test_cli_writes_new_artifacts_and_preserves_earlier_figures(reports, tmp_path):
    out = tmp_path / "figures"
    out.mkdir()
    previous = out / "local_repair_search.pdf"
    previous.write_bytes(b"previous experiment artifact")
    figures.main(["--agent-report", str(reports[0]), "--random-report", str(reports[1]), "--out", str(out)])
    assert previous.read_bytes() == b"previous experiment artifact"
    assert (out / "loop_repair_search.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "loop_repair_search.png").read_bytes().startswith(b"\x89PNG")
    assert figures.read_json(out / "loop_repair_search_data.json")["protocol_complete"] is True
    assert (out / "loop_repair_table.tex").is_file()
