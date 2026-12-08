"""Independent new-domain evidence checks; synthetic files are not GPU results."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import filter_evidence as audit


def candidate(node):
    return dict(kernel=audit.TASKS[node["task_id"]]["workload"],schedule=dict(threads=128,vector_width=1),
                rewrites=[],parent=None,rationale="synthetic fixture",exec_repair=node)


def test_frozen_27_cell_matrix_uses_three_distinct_tasks_and_balanced_order():
    matrix=audit.expected_matrix()
    assert len(matrix)==len({(x["task_id"],x["condition"],x["repeat"]) for x in matrix})==27
    assert [x["matrix_index"] for x in matrix]==list(range(27))
    for task in audit.TASKS:
        rows=[x for x in matrix if x["task_id"]==task]
        assert [x["condition"] for x in rows[::3]]==list(audit.CONDITIONS)
    assert all(sum(x["condition"]==c for x in matrix)==9 for c in audit.CONDITIONS)


@pytest.mark.parametrize("task",list(audit.TASKS))
def test_independent_addresses_bounds_and_identities_match_public_source_contract(task):
    domain=audit.public_domain()
    actual_nodes=[x.to_dict() for x in domain.all_variants(task)]
    assert actual_nodes==audit.all_nodes(task)
    assert domain.starting_variant(task).to_dict()==audit.seed_node(task)
    ids=set()
    for node in actual_nodes:
        screen=domain.bounds_screen(node)
        assert {k:v for k,v in screen.items() if k!="elapsed_s"}==audit.bounds_result(node)
        snapshot=domain.source_event_provider(node)
        actual=[dict(source_site=e.source_site,instance=list(e.instance),thread_id=e.thread_id,
                     buffer=e.buffer,access_kind=e.access_kind,index=e.relative_index) for e in snapshot.events]
        assert actual==audit.accesses(node)
        assert domain.normalize(node).metadata_token==audit.tag(node)
        ids.add(audit.candidate_identity(candidate(node)))
    assert len(ids)==len(audit.all_nodes(task))


def test_boolean_parameters_do_not_alias_integer_values():
    node=audit.seed_node("packet_sweep");node["params"]["reverse_rows"]=0
    with pytest.raises(ValueError,match="parameter"):
        audit.node_key(node)
    node=audit.seed_node("dispatch_scatter");node["params"]["d0"]=True
    with pytest.raises(ValueError,match="parameter"):
        audit.node_key(node)


def test_bounds_identity_retains_loop_phase_but_not_issuing_thread():
    event=dict(source_site="bitclear_pass.phase",instance=[0],thread_id=127,buffer="Out",access_kind="write",index=127)
    assert audit.bounds_key(event)!=audit.bounds_key(dict(event,instance=[1]))
    assert audit.bounds_key(event)==audit.bounds_key(dict(event,thread_id=0))


def test_source_identity_binds_operation_launch_and_excludes_legacy_edits():
    value=candidate(audit.seed_node("dispatch_scatter"))
    baseline=audit.candidate_identity(value)
    changed=deepcopy(value);changed["exec_repair"]["params"]["d0"]=0
    assert audit.candidate_identity(changed)!=baseline
    for field,new in (("kernel","f32_mul"),("schedule",dict(threads=256,vector_width=1)),
                     ("schedule",dict(threads=128,vector_width=True)),("rewrites",["commute"]),("diverse_repair",{})):
        changed=deepcopy(value);changed[field]=new
        with pytest.raises(ValueError):audit.candidate_identity(changed)


def numeric_failure_artifact(tmp_path,target="sm_75"):
    node=audit.seed_node("dispatch_scatter");cand=candidate(node);cid=audit.candidate_identity(cand,target)
    folder=tmp_path/cid;folder.mkdir()
    paths={kind:str(folder/name) for kind,name in (("cuda","kernel.cu"),("ptx","kernel.ptx"),("ir","ir.json"))}
    export=dict(ok=True,candidate_id=cid,exec_repair=node,target=target,kernel=cand["kernel"],
                schedule=cand["schedule"],rewrites=[],files=paths,kernel_symbol="synthetic_entry",
                launch=dict(block=[128,1,1],grid=[1,1,1]),diagnostics=[])
    source="constexpr int64_t numel = 127LL;\n// "+audit.tag(node)+"\n"+audit.public_domain().render_store(node,"add")
    Path(paths["cuda"]).write_text(source)
    Path(paths["ptx"]).write_text(".version 9.0\n.target "+target+"\n.visible .entry synthetic_entry() {}\n")
    ir=dict(metadata=dict(cakev=dict(rewrites=[audit.tag(node)])),block_dim=[128,1,1],
        parameters=[dict(type=dict(shape=[127],dtype="f32")) for _ in range(3)],
        body=[dict(opcode="elementwise",attrs=dict(kind="add"))])
    Path(paths["ir"]).write_text(json.dumps(ir));(folder/"export.json").write_text(json.dumps(export))
    return dict(candidate_id=cid,candidate=cand,export=export,numeric=dict(passed=False,checked=127,error=None),
                verifier=None,timing=None),folder


def test_raw_source_binding_and_extra_store_tamper(tmp_path):
    row,folder=numeric_failure_artifact(tmp_path);errors=[]
    audit.audit_artifacts(row,tmp_path,"sm_75",audit.Evidence(),errors)
    assert not errors
    source=folder/"kernel.cu";source.write_text(source.read_text()+"\nOut[0] = X[0];\n")
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_75",audit.Evidence(),errors)
    assert any("extra or missing" in error for error in errors)


@pytest.mark.parametrize("tamper",["ptx_entry","export_metadata","numerics_without_verifier"])
def test_saved_artifact_or_verifier_omission_is_rejected(tmp_path,tamper):
    row,folder=numeric_failure_artifact(tmp_path)
    if tamper=="ptx_entry":(folder/"kernel.ptx").write_text(".target sm_75\n.entry other(){}")
    elif tamper=="export_metadata":(folder/"export.json").write_text("{}")
    else:row["numeric"]["passed"]=True
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_75",audit.Evidence(),errors)
    assert errors


def test_invalid_preflight_retains_unresolved_record_instead_of_inventing_truth(tmp_path):
    row,folder=numeric_failure_artifact(tmp_path)
    row.update(ground_truth_correct=True,numeric=None,stage="evaluation_error")
    ledger=tmp_path/"candidates.jsonl";ledger.write_text(json.dumps(row)+"\n")
    node=row["candidate"]["exec_repair"]
    data=dict(schema_version=1,profile="filter_repair_preflight",domain_version=audit.DOMAIN_VERSION,status="failed",target="sm_75",
        protocol_sha256="a"*64,offline_gate_sha256="b"*64,source_sha256={"fake.py":"c"*64},
        device=dict(cuda_available=True,capability="7.5"),seed_checks=[],nodes=[dict(task_id=node["task_id"],workload="f32_add",node=node,
        candidate_id=row["candidate_id"],record=row,source=dict(ledger_path="candidates.jsonl",line=1,sha256=audit.digest(ledger)))])
    path=tmp_path/"preflight.json";path.write_text(json.dumps(data))
    result=audit.load_preflight(path)
    assert not result["valid"] and len(result["nodes"])==1
    assert any("unresolved" in error for error in result["errors"])
    assert audit.outcome(row)=="unknown" # injected label is ignored




def test_aggregation_keeps_invalid_resources_unknown_tokens_and_actual_early_stop():
    good=dict(observed=True,protocol_complete=True,repair=dict(observed=True,post_seed_full_evaluations=2,full_evaluations_including_seed=3),
              full_evaluations=3,wall_s=10,transcript=dict(usage=dict(input_tokens=100,cached_input_tokens=80,output_tokens=10)))
    bad=dict(observed=True,protocol_complete=False,full_evaluations=1,wall_s=2,transcript=dict(usage=None))
    failure=dict(good,repair=dict(observed=False,post_seed_full_evaluations=None,full_evaluations_including_seed=None),full_evaluations=2)
    result=audit.aggregate([good,bad,failure,dict(observed=False)],4)
    assert result['protocol_complete_sessions']==2 and result['repaired_sessions']==1
    assert result['capped_post_seed_full_evaluation_score']['mean']==3
    assert result['resources_all_observed']['full_evaluations']['total']==6
    assert result['tokens_all_observed']['input_tokens']['total'] is None
    assert result['resources_valid']['full_evaluations']['total']==5


def test_all_63_source_nodes_bounds_safe_and_geometric_path_oracle():
    expected={'dispatch_scatter':(27,1,3),'packet_sweep':(18,2,2),'epilogue_readback':(18,2,2)}
    for task,(count,good_count,distance) in expected.items():
        nodes=audit.all_nodes(task);assert len(nodes)==count
        good=set()
        for node in nodes:
            accesses=audit.accesses(node)
            assert all(0<=a['index']<127 for a in accesses)
            owners={};race=False
            for a in accesses:
                owners.setdefault((a['buffer'],a['index']),[]).append(a)
            for events in owners.values():
                writes={e['thread_id'] for e in events if e['access_kind']=='write'}
                readers={e['thread_id'] for e in events if e['access_kind']=='read'}
                if len(writes)>1 or (writes and any(r not in writes for r in readers)):race=True;break
            if not race:good.add(audit.node_key(node))
        assert len(good)==good_count # source geometry only; not actual verifier labels
        assert audit.shortest_repair(task,good)==audit.shortest_repair(task,good,True)==distance

def test_preflight_mechanism_gate_checks_record_labels_and_prefix_paths():
    from test_filter_state import diagnostic,domain
    nodes={}
    for task in audit.TASKS:
        for node in audit.all_nodes(task):
            # Synthetic labels only; no experiment artifact is written here.
            p=node['params']
            good=(p=={'d0':0,'d1':1,'d2':2} if task=='dispatch_scatter' else
                  p['row_step']==p['col_step']==0 if task=='packet_sweep' else p['probe_a']==p['probe_b']==0)
            ds=[diagnostic(domain.normalize(node))] if node==audit.seed_node(task) else []
            row=dict(numeric=dict(passed=True),verifier=dict(verdict='equivalent' if good else 'race',diagnostics=ds))
            nodes[audit.node_key(node)]=dict(node=node,candidate_id=audit.candidate_identity(candidate(node)),record=row)
    result=audit.audit_preflight_mechanism(nodes)
    assert result['passed'],result['errors']
    assert result['diagnostic_sources']==3 and result['replay_comparisons']==63
    assert result['correct_terminal_false_exclusions']==result['budget_path_losses']==0
    assert result['persistent_endpoint_exposures']>0
