"""Independent oracle tests; synthetic fixtures below are not GPU results."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import audit_executable_diagnostics as audit
from tools.diverse_evidence import candidate_identity


def node(task="tile_loop", **changes):
    result=audit.seed_node(task)
    result["params"].update(changes)
    return result


def race():
    return dict(code="DATA_RACE",message="data race on Global[0x1400fc]: write by t63 at pc:21 "
                "conflicts with write by t0 at pc:28")


GOOD = {
    "warp_transpose": dict(warp_shift=5,warp_stride=4,read_basis="mapped",guard="lt"),
    "vector_tail": dict(active=32,stride=4,last_offset=3,guard="lt"),
    "parity_partition": dict(even_cut=127,odd_mod=2,odd_residue=1,guard="lt"),
    "paired_ownership": dict(owners=1,pair_stride=2,second_offset=1,guard="lt"),
    "read_index": dict(x_shift=0,y_shift=0,output_xor=0,guard="lt"),
    "tile_loop": dict(active=64,rounds=2,stride=64,guard="lt"),
}


def fake_table():
    rows={}
    for task in audit.TASKS:
        for n in audit.all_nodes(task):
            candidate=dict(kernel=audit.TASKS[task]["workload"],schedule=dict(threads=128,vector_width=1),
                           rewrites=[],diverse_repair=n)
            cid=candidate_identity(candidate,"sm_75")[0]
            correct=n["params"]==GOOD[task]
            is_seed_race=n==node()
            verifier=(dict(verifier="volta",log_dir="synthetic",verdict="equivalent" if correct else "race",
                passed=correct,diagnostics=[] if correct else [race()]) if correct or is_seed_race else None)
            rows[audit.node_key(n)]=dict(task_id=task,node=n,candidate_id=cid,source={"synthetic_unit_fixture":True},
                record=dict(candidate_id=cid,candidate=candidate,numeric=dict(passed=correct or is_seed_race),verifier=verifier))
    return dict(nodes=rows)


def graph(task="tile_loop"):
    good=audit.node_key(dict(task_id=task,params=GOOD[task]))
    return audit.PathOracle(task,{good})


def test_independent_loop_instances_follow_source_not_address():
    old=audit.independent_events(node())
    current={e["event_id"]:e for e in audit.independent_events(node(stride=64,guard="lt"))}
    historical=next(e for e in old if e["thread_id"]==0 and e["instance"]==[1] and e["buffer"]=="Out")
    assert historical["relative_index"]==63
    assert current[historical["event_id"]]["relative_index"]==64
    assert len({e["event_id"] for e in old})==len(old)


def test_independent_oracle_distinguishes_persistence_clear_and_unknown():
    w=audit.expected_extract(node(),race())
    assert w["confidence"]=="source_reconstructed"
    assert audit.expected_replay(w,node(guard="lt"))=="persists"
    assert audit.expected_replay(w,node(guard="lt",stride=64))=="cleared"
    assert audit.expected_replay(w,node(active=63))=="cleared"
    assert audit.expected_replay(w,node("read_index"))=="unknown"
    # Original event 63+stride moves out of bounds rather than proving alias-free.
    shifted=deepcopy(w)
    shifted["events"]=[e for e in audit.independent_events(node()) if
        (e["thread_id"],e["instance"],e["buffer"]) in ((63,[1],"Out"),(0,[0],"Out"))]
    assert audit.expected_replay(shifted,node(stride=64))=="unknown"


def test_ambiguous_and_incomplete_diagnostics_are_unknown():
    paired=dict(code="DATA_RACE",message="data race on Global[0x140000]: write by t0 at pc:1 "
                "conflicts with write by t1 at pc:2")
    assert audit.expected_extract(node("paired_ownership"),paired)["confidence"]=="unknown"
    assert audit.expected_extract(node(),dict(code="DATA_RACE",message="race t0 t63"))["confidence"]=="unknown"
    oob=dict(code="OUT_OF_BOUNDS",message="t127: out-of-bounds Global access at 0x100 (width 4) at pc:1")
    assert audit.expected_extract(node("read_index"),oob)["confidence"]=="unknown"


def test_real_module_matches_independent_synthetic_witness_grid():
    result,graphs=audit.audit_witnesses(fake_table(),audit.load_subject())
    assert not result["errors"]
    assert result["diagnostic_records"]==1
    assert sum(result["replay_counts"].values())==16
    assert result["correct_endpoint_checks"]==1
    assert not result["correct_endpoint_false_exclusions"]
    assert result["strict_reduction_witnesses"]==1
    assert all(w["path_preservation"]["lost_viable_states"]==0 for w in result["witnesses"])


def test_oracle_rejects_replayer_that_always_says_cleared():
    real=audit.load_subject()
    liar=SimpleNamespace(extract_witness=real.extract_witness,replay_witness=lambda *args,**kwargs:
        dict(status="cleared",endpoint_only=True,clear_is_equivalence=False))
    result,_=audit.audit_witnesses(fake_table(),liar)
    assert any("independent event oracle" in message for message in result["errors"])


def test_oracle_detects_correct_endpoint_false_exclusion():
    real=audit.load_subject()
    liar=SimpleNamespace(extract_witness=real.extract_witness,replay_witness=lambda *args,**kwargs:
        dict(status="persists",endpoint_only=True,clear_is_equivalence=False))
    result,_=audit.audit_witnesses(fake_table(),liar)
    assert len(result["correct_endpoint_false_exclusions"])==1
    assert result["witnesses"][0]["path_preservation"]["lost_viable_states"]>0


@pytest.mark.parametrize("task,distance",[(task,2 if task in ("tile_loop","paired_ownership") else 3) for task in GOOD])
def test_history_sensitive_graph_has_expected_fixture_distance(task,distance):
    g=graph(task)
    assert g.minimum(g.initial)==distance
    assert all(state[1] & ~state[0]==0 and state[0].bit_count()<=5 for state in g.reachable())


def test_terminal_filter_preserves_persistent_prefix_and_bad_global_filter_does_not():
    g=graph();w=audit.expected_extract(node(),race())
    excluded=[i for i,n in enumerate(g.nodes) if audit.expected_replay(w,n)=="persists"]
    assert g.terminal_preservation(excluded)["lost_viable_states"]==0
    # With only the two required edits left, globally banning persistent nodes
    # wrongly forbids guard=lt, although it must precede stride=64.
    allowed=g.all_mask ^ sum(1<<i for i in excluded)
    two=graph();two.budget=3
    assert two.minimum(two.initial)==2
    assert two.minimum(two.initial,prefix_mask=allowed) is None


def test_blocked_first_result_is_charged_and_cannot_be_retried_or_used_as_parent():
    g=graph();bad=g.index[audit.node_key(node(stride=64))]
    bad_state=next(s for s,p,c,blocked in g.transitions(g.initial) if c==bad and blocked)
    assert bad_state[0].bit_count()==2 and bad_state[1].bit_count()==1
    assert all(parent!=bad and child!=bad for s,parent,child,b in g.transitions(bad_state))
    tight=g.index[audit.node_key(node(guard="lt"))]
    tight_state=next(s for s,p,c,b in g.transitions(bad_state) if c==tight)
    assert all(child!=bad for s,p,child,b in g.transitions(tight_state))


def test_history_audit_retains_72_seed_only_sessions_and_rejects_tampered_nodes(tmp_path):
    table=fake_table();graphs={task:graph(task) for task in audit.TASKS}
    for i,cell in enumerate(audit.expected_matrix()):
        folder=tmp_path/str(i);(folder/"private").mkdir(parents=True)
        (folder/"run.json").write_text(json.dumps(cell))
        entry=table["nodes"][audit.node_key(audit.seed_node(cell["task_id"]))]
        attempt=dict(attempt_index=0,diverse_repair=entry["node"],candidate_id=entry["candidate_id"],
            parent_candidate_id=None,status="evaluated",full_evaluation_iteration=0)
        (folder/"private/attempts.jsonl").write_text(json.dumps(attempt)+"\n")
        (folder/"private/candidates.jsonl").write_text(json.dumps(entry["record"])+"\n")
    result=audit.audit_histories(tmp_path,table,graphs,audit.Evidence())
    assert not result["errors"] and result["observed_sessions"]==72 and result["prefix_states"]==72
    path=tmp_path/"0/private/attempts.jsonl"
    bad=json.loads(path.read_text());bad["candidate_id"]="tampered";path.write_text(json.dumps(bad)+"\n")
    result=audit.audit_histories(tmp_path,table,graphs,audit.Evidence())
    assert any("identity" in error for error in result["errors"])


def test_help_does_not_import_pipeline_or_torch():
    code="from tools.audit_executable_diagnostics import load_subject; load_subject(); import sys; "\
         "assert 'torch' not in sys.modules; assert 'cakev' not in sys.modules; "\
         "assert not any(n.endswith('.pipeline') for n in sys.modules)"
    result=subprocess.run([sys.executable,"-c",code],cwd=Path(__file__).parents[1],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_planner_keeps_two_step_repair_with_persistent_first_edit():
    p=audit.load_planner();w=audit.load_subject().extract_witness(node(),race())
    inspector=p.SourceInspector()
    menu=p.generate_plans(node(),inspector=inspector,witnesses=[w],remaining_attempts=2)
    expected=audit.expected_extract(node(),race())
    checked=audit.check_menu(menu,graph(),node(),[expected],2)
    assert not checked["errors"]
    desired=audit.plan_key([node(guard="lt"),node(guard="lt",stride=64)])
    assert any(audit.plan_key(plan["candidates"])==desired for plan in menu["repair_plans"])
    assert checked["terminal_hypotheses_removed"]>0
    assert not audit.check_inspections(inspector)


def test_missing_persistent_prefix_is_detected_even_with_correct_endpoint_retained():
    p=audit.load_planner();w=audit.load_subject().extract_witness(node(),race())
    menu=p.generate_plans(node(),inspector=p.SourceInspector(),witnesses=[w],remaining_attempts=4)
    assert menu["prefix_plans"]
    menu["prefix_plans"]=[]
    checked=audit.check_menu(menu,graph(),node(),[audit.expected_extract(node(),race())],4)
    assert checked["correct_endpoint_false_exclusions"]==0
    assert any("necessary-prefix" in error for error in checked["errors"])


def test_inspection_exhaustion_keeps_unknown_paths_unchecked_not_hard_pruned():
    p=audit.load_planner();w=audit.load_subject().extract_witness(node(),race())
    inspector=p.SourceInspector(max_inspections=1,max_replays=0)
    menu=p.generate_plans(node(),inspector=inspector,witnesses=[w],remaining_attempts=4)
    assert menu["unchecked_plans"]
    checked=audit.check_menu(menu,graph(),node(),[audit.expected_extract(node(),race())],4)
    assert not checked["errors"] and checked["unchecked_paths"]>0
    assert not audit.check_inspections(inspector)
    assert p.public_plan_menu(menu)["fallback"]


def test_work_ledger_tamper_cannot_hide_per_witness_replay_charge():
    p=audit.load_planner();w=audit.load_subject().extract_witness(node(),race())
    inspector=p.SourceInspector()
    inspector.witnesses(node(),[w,w])
    assert not audit.check_inspections(inspector)
    inspector.ledger[0]["reserved_replays"]=1
    assert any("not reserved" in error for error in audit.check_inspections(inspector))


def test_all_synthetic_applicable_graph_contexts_pass_independent_planner_audit():
    table=fake_table();witness,graphs=audit.audit_witnesses(table,audit.load_subject())
    result=audit.audit_planner(table,witness,graphs,{"runs":[]},audit.load_planner())
    assert not result["errors"]
    assert result["applicable_finite_contexts"]>0
    assert all(result["tile_regression"].values())
    assert result["correct_short_endpoint_checks"]>0
