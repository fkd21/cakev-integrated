"""Cross-check independent auditing against the public domain, including attacks."""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location("independent_test_diverse_domain", Path(__file__).parents[1] / "cakev/diverse_repair.py")
domain = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = domain
spec.loader.exec_module(domain)
all_variants, production_screen, render_store, starting_variant = (
    domain.all_variants, domain.bounds_screen, domain.render_store, domain.starting_variant)
from tools.diverse_evidence import (TASKS, accesses, adjacent, all_nodes, bounds_key, bounds_result,
    bounds_screen, candidate_identity, expected_matrix, expected_source_block, node_key, seed_node)
from tools.replay_diverse_random import replay_one


def test_frozen_matrix_and_distinct_task_identities():
    cells = expected_matrix()
    assert len(cells) == len({(cell["task_id"], cell["condition"], cell["repeat"]) for cell in cells}) == 72
    identities = set()
    for task in TASKS:
        assert seed_node(task) == starting_variant(task).to_dict()
        assert [node.to_dict() for node in all_variants(task)] == all_nodes(task)
        for node in all_nodes(task):
            candidate = dict(kernel=TASKS[task]["workload"], schedule=dict(threads=128, vector_width=1), rewrites=[], diverse_repair=node)
            identities.add(candidate_identity(candidate, "sm_75")[0])
    assert len(identities) == 96


@pytest.mark.parametrize("task", list(TASKS))
def test_independent_source_and_bounds_match_all_nodes(task):
    normalize = lambda source: "".join(line.strip() for line in source.splitlines())
    for node in all_nodes(task):
        screen = production_screen(node)
        assert screen["elapsed_s"] >= 0
        assert {key: value for key, value in screen.items() if key != "elapsed_s"} == bounds_result(node)
        assert normalize(render_store(node, TASKS[task]["workload"].split("_")[1])) == normalize(expected_source_block(node))


def test_screen_is_only_new_bounds_and_seed_bypasses():
    seed = seed_node("tile_loop")
    unsafe_edit = copy.deepcopy(seed)
    unsafe_edit["params"]["stride"] = 64
    assert bounds_result(seed)["status"] == "pass"
    assert bounds_screen(seed, unsafe_edit)["blocked"]
    assert not bounds_screen(None, unsafe_edit)["blocked"]
    safe_parent = copy.deepcopy(seed)
    safe_parent["params"]["guard"] = "lt"
    safe_child = copy.deepcopy(safe_parent)
    safe_child["params"]["stride"] = 64
    assert not bounds_screen(safe_parent, safe_child)["blocked"]
    # Changing the issuing thread alone cannot create a new violation key.
    event = bounds_result(unsafe_edit)["unsafe_accesses"][0]
    moved = dict(event, thread_id=(event["thread_id"] + 1) % 128)
    assert bounds_key(event) == bounds_key(moved)
    assert bounds_key(event) != bounds_key(dict(event, source_site="another.site"))


def test_cross_task_and_boolean_parameters_rejected():
    assert not adjacent(seed_node("read_index"), seed_node("tile_loop"))
    node = seed_node("read_index")
    node["params"]["x_shift"] = True
    with pytest.raises(ValueError):
        node_key(node)


def fake_table(task, correct_keys=()):
    nodes = {}
    for node in all_nodes(task):
        correct = node_key(node) in correct_keys
        nodes[node_key(node)] = dict(candidate_id=str(node_key(node)), source={"test": True},
            record=dict(numeric=dict(passed=correct), verifier=dict(verifier="volta", log_dir="fake",
                verdict="equivalent", passed=True) if correct else None))
    return dict(nodes=nodes)


def test_random_blocked_nodes_do_not_become_parents_and_have_cost():
    found = False
    for trial in range(100):
        result = replay_one(fake_table("tile_loop"), "tile_loop", trial, 9)
        assert result["candidate_attempts"] == 5
        assert result["prechecks"] == 5
        assert len({node_key(step["node"]) for step in result["path"]}) == 5
        for step in result["path"][1:]:
            parent = result["path"][step["parent_iteration"]]
            assert parent["full_evaluation"]
            assert adjacent(parent["node"], step["node"])
        if result["blocked_attempts"]:
            found = True
            assert result["full_evaluations"] < result["candidate_attempts"]
    assert found


def test_random_proposals_ignore_future_outcomes_and_stop_at_first_success():
    table = fake_table("read_index")
    baseline = replay_one(table, "read_index", 0, 20)
    success = next(step for step in baseline["path"][1:] if step["full_evaluation"])
    changed = fake_table("read_index", {node_key(success["node"])})
    result = replay_one(changed, "read_index", 0, 20)
    assert result["repair"]["observed"]
    assert result["candidate_attempts"] == success["iteration"] + 1
    assert [step["node"] for step in result["path"]] == [step["node"] for step in baseline["path"][:len(result["path"])]]


def test_round_preflight_constructs_matching_cli_without_launch(monkeypatch, tmp_path):
    from tools import run_diverse_round as runner
    commands = []
    class Recorder:
        def run(self, label, argv, **kwargs):
            commands.append((label, [str(part) for part in argv]))
    monkeypatch.setattr(runner, "freeze", lambda root: None)
    monkeypatch.setattr(runner, "check_frozen", lambda root: None)
    monkeypatch.setenv("VOLTA", "test-no-execution")
    for relative in ("preflight/preflight.json", "random/diverse_random_report.json"):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
    runner.preflight(tmp_path, Recorder())
    replay_command = dict(commands)["random-replay"]
    assert "--trials-per-task" in replay_command and "--trials-per-case" not in replay_command
    assert "tools/replay_diverse_random.py" in replay_command
    assert "tools/preflight_diverse.py" in dict(commands)["gpu-preflight"]
    assert len(runner.frozen_configuration()["expected_matrix"]) == 72
    assert (tmp_path / "preflight_ready.json").exists()


def test_aggregate_keeps_early_failures_and_unknown_costs_visible():
    from tools.summarize_diverse_results import aggregate
    success = dict(observed=True, protocol_complete=True, repair=dict(observed=True, post_seed_attempts=2,
        attempts_including_seed=3, excess_attempts=0), selected_correct=True, final_selection=dict(correctness="correct"),
        shortest_screened_repair_edits=2, candidate_attempts=3, full_evaluations=3, transcript=dict(usage=None))
    failure = dict(success, repair=dict(observed=False), selected_correct=False,
                   final_selection=dict(outcome="no_accepted_candidate"), candidate_attempts=5, full_evaluations=4)
    partial = dict(observed=True, protocol_complete=False, candidate_attempts=1, full_evaluations=1, transcript=dict(usage=None))
    data = aggregate([success, failure, partial, dict(observed=False)], 4)
    assert data["repaired_sessions"] == 1
    assert data["repair_rate_denominator"] == 2
    assert data["restricted_mean_post_seed_attempts_cap4"]["mean"] == 3
    assert data["resources"]["candidate_attempts"]["total"] == 9
    assert data["tokens"]["input_tokens"]["total"] is None
    assert data["missing_sessions"] == data["incomplete_or_invalid_observed_sessions"] == 1
