"""Planner invariants: endpoint filtering must not destroy intermediate paths."""
import importlib
from pathlib import Path
import sys
import types

import pytest

NAME = '_repair_planner_cpu_tests'
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).parents[1] / 'cakev')]
sys.modules[NAME] = package
planner = importlib.import_module(NAME + '.repair_planner')
domain = importlib.import_module(NAME + '.diverse_repair')
diagnostics = importlib.import_module(NAME + '.executable_diagnostics')


def seed(task='tile_loop', **changes):
    node = domain.starting_variant(task)
    return dict(task_id=task, params=dict(node.params) | changes)


def tile_witness():
    return diagnostics.extract_witness(seed(), dict(code='DATA_RACE', message=
        'data race on Global[0x1400fc]: write by t63 at pc:21 conflicts with write by t0 at pc:28'))


def edits(plan):
    return [(item['field'], item['value']) for item in plan['edits']]


def test_two_step_goal_retains_racing_guard_prefix_and_charges_real_inspections():
    inspector = planner.SourceInspector()
    menu = planner.generate_plans(seed(), inspector=inspector, witnesses=[tile_witness()])
    assert any(edits(plan) == [('guard', 'lt'), ('stride', 64)] for plan in menu['repair_plans'])
    assert any(edits(plan) == [('guard', 'lt')] for plan in menu['prefix_plans'])
    assert menu['counts']['witness_excluded_endpoints'] > 0
    assert menu['counts']['generated_paths'] == 16
    assert inspector.resources()['bounds_inspections'] > 1
    assert inspector.resources()['witness_candidate_inspections'] > 1
    assert inspector.resources()['witness_replays'] == inspector.resources()['witness_candidate_inspections']
    for plan in menu['repair_plans'] + menu['prefix_plans']:
        parent = domain.normalize(seed())
        for value in plan['candidates']:
            child = domain.normalize(value)
            assert domain.is_adjacent(parent, child)
            parent = child


def test_clearing_witness_does_not_claim_repair_or_remove_numeric_test_need():
    menu = planner.generate_plans(seed(), inspector=planner.SourceInspector(), witnesses=[tile_witness()])
    active = next(plan for plan in menu['repair_plans'] if edits(plan) == [('active', 63)])
    assert active['purpose'] == 'possible_repair'
    assert active['witness_status'] == 'cleared'
    assert 'verified' not in active and 'correct' not in active


def test_b_and_c_text_share_the_same_planner_without_executable_witnesses():
    first = planner.generate_plans(seed(), inspector=planner.SourceInspector())
    second = planner.generate_plans(seed(), inspector=planner.SourceInspector())
    assert first['repair_plans'] == second['repair_plans']
    assert not first['prefix_plans'] and first['counts']['witness_excluded_endpoints'] == 0
    assert first['resources']['witness_replays'] == 0


def test_unknown_witness_does_not_exclude_any_endpoint():
    unknown = diagnostics.extract_witness(seed(), dict(code='UNSUPPORTED', message='not a witness'))
    plain = planner.generate_plans(seed(), inspector=planner.SourceInspector())
    unknown_menu = planner.generate_plans(seed(), inspector=planner.SourceInspector(), witnesses=[unknown])
    assert {p['plan_id'] for p in plain['repair_plans']} == {p['plan_id'] for p in unknown_menu['repair_plans']}
    assert unknown_menu['counts']['witness_excluded_endpoints'] == 0


def test_bounds_cache_does_not_cache_parent_dependent_blocking_as_node_failure():
    inspector = planner.SourceInspector()
    child = seed('paired_ownership', owners=1)
    safe_parent = seed('paired_ownership', owners=1, guard='lt')
    old_fault_parent = seed('paired_ownership')
    assert inspector.edge(safe_parent, child)['blocked']
    assert not inspector.edge(old_fault_parent, child)['blocked']
    assert inspector.resources()['bounds_inspections'] == 3
    assert inspector.resources()['inspection_cache_hits'] == 1


def test_budget_exhaustion_is_missing_information_not_negative_evidence():
    inspector = planner.SourceInspector(max_inspections=1)
    menu = planner.generate_plans(seed(), inspector=inspector, witnesses=[tile_witness()])
    assert inspector.resources()['source_inspections'] == 1
    assert menu['unchecked_plans']
    assert menu['counts']['witness_excluded_endpoints'] == 0
    assert not menu['bounds_blocked_plans']


def test_cache_survives_reconstruction_and_does_not_hide_replay_cost():
    cache, ledger = {}, []
    first = planner.SourceInspector(cache=cache, ledger=ledger)
    witness = tile_witness()
    first.witnesses(seed(), [witness])
    restored = planner.SourceInspector(cache=cache, ledger=ledger)
    restored.witnesses(seed(), [witness])
    assert restored.resources()['witness_candidate_inspections'] == 1
    assert restored.resources()['witness_replays'] == 1
    assert restored.resources()['inspection_cache_hits'] == 1
    assert ledger[0]['status'] == 'completed'


def test_inspection_is_charged_and_persisted_before_semantic_work():
    states = []
    inspector = planner.SourceInspector(persist=lambda: states.append([e['status'] for e in inspector.ledger]))
    inspector.bounds(seed())
    assert states[0] == ['running'] and states[-1] == ['completed']


def test_last_budget_step_cannot_be_presented_as_prefix_with_another_step_remaining():
    menu = planner.generate_plans(seed(), inspector=planner.SourceInspector(), witnesses=[tile_witness()], remaining_attempts=1)
    assert not menu['prefix_plans']
    assert all(p['length'] == 1 for p in menu['repair_plans'])
    assert any(not e['repair_goal_eligible'] for e in menu['inspected_endpoints'])
    assert not any(e['prefix_eligible'] for e in menu['inspected_endpoints'])


def test_zero_remaining_budget_has_no_plans_or_unaccounted_inspections():
    inspector = planner.SourceInspector()
    result = planner.generate_plans(seed(), inspector=inspector, remaining_attempts=0)
    assert result['counts']['generated_paths'] == 0
    assert inspector.resources()['source_inspections'] == 0


@pytest.mark.parametrize('remaining', [-1, 5, True, 1.0])
def test_invalid_budget_rejected(remaining):
    with pytest.raises(ValueError):
        planner.generate_plans(seed(), inspector=planner.SourceInspector(), remaining_attempts=remaining)
