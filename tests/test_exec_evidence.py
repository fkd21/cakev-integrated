"""Independent new-domain evidence checks; synthetic files are not GPU results."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import exec_evidence as audit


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
    assert len(ids)==16


def test_boolean_parameters_do_not_alias_integer_values():
    node=audit.seed_node("bitclear_pass");node["params"]["reverse_order"]=0
    with pytest.raises(ValueError,match="parameter"):
        audit.node_key(node)
    node=audit.seed_node("halo_handoff");node["params"]["left_shift"]=True
    with pytest.raises(ValueError,match="parameter"):
        audit.node_key(node)


def test_bounds_identity_retains_loop_phase_but_not_issuing_thread():
    event=dict(source_site="bitclear_pass.phase",instance=[0],thread_id=127,buffer="Out",access_kind="write",index=127)
    assert audit.bounds_key(event)!=audit.bounds_key(dict(event,instance=[1]))
    assert audit.bounds_key(event)==audit.bounds_key(dict(event,thread_id=0))


def test_source_identity_binds_operation_launch_and_excludes_legacy_edits():
    value=candidate(audit.seed_node("halo_handoff"))
    baseline=audit.candidate_identity(value)
    changed=deepcopy(value);changed["exec_repair"]["params"]["left_shift"]=0
    assert audit.candidate_identity(changed)!=baseline
    for field,new in (("kernel","f32_mul"),("schedule",dict(threads=256,vector_width=1)),
                     ("schedule",dict(threads=128,vector_width=True)),("rewrites",["commute"]),("diverse_repair",{})):
        changed=deepcopy(value);changed[field]=new
        with pytest.raises(ValueError):audit.candidate_identity(changed)


def numeric_failure_artifact(tmp_path,target="sm_75"):
    node=audit.seed_node("halo_handoff");cand=candidate(node);cid=audit.candidate_identity(cand,target)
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
    data=dict(schema_version=1,profile="exec_repair_preflight",domain_version=audit.DOMAIN_VERSION,status="failed",target="sm_75",
        protocol_sha256="a"*64,offline_gate_sha256="b"*64,source_sha256={"fake.py":"c"*64},
        device=dict(cuda_available=True,capability="7.5"),seed_checks=[],nodes=[dict(task_id=node["task_id"],workload="f32_add",node=node,
        candidate_id=row["candidate_id"],record=row,source=dict(ledger_path="candidates.jsonl",line=1,sha256=audit.digest(ledger)))])
    path=tmp_path/"preflight.json";path.write_text(json.dumps(data))
    result=audit.load_preflight(path)
    assert not result["valid"] and len(result["nodes"])==1
    assert any("unresolved" in error for error in result["errors"])
    assert audit.outcome(row)=="unknown" # injected label is ignored


def test_aggregation_preserves_invalid_resource_cost_and_unknown_token_usage():
    good=dict(observed=True,protocol_complete=True,repair=dict(observed=True,post_seed_attempts=2,attempts_including_seed=3),
              candidate_attempts=3,wall_s=10,transcript=dict(usage=dict(input_tokens=100,cached_input_tokens=80,output_tokens=10)))
    bad=dict(observed=True,protocol_complete=False,candidate_attempts=1,wall_s=2,transcript=dict(usage=None))
    failure=dict(good,repair=dict(observed=False,post_seed_attempts=None,attempts_including_seed=None),candidate_attempts=2)
    result=audit.aggregate([good,bad,failure,dict(observed=False)],4)
    assert result["protocol_complete_sessions"]==2 and result["repaired_sessions"]==1
    assert result["invalid_observed_sessions"]==result["missing_sessions"]==1
    assert result["capped_post_seed_attempt_score"]["mean"]==3
    assert result["resources_all_observed"]["candidate_attempts"]["total"]==6
    assert result["resources_valid"]["candidate_attempts"]["total"]==5
    assert result["tokens_all_observed"]["input_tokens"]["total"] is None


def test_partial_matrix_keeps_all_scheduled_denominators_and_complete_pair_counts(tmp_path,monkeypatch):
    table=dict(valid=True,errors=[],data=dict(target="sm_75"),nodes={},seed_checks=[],path="synthetic",sha256="a"*64)
    monkeypatch.setattr(audit,"load_preflight",lambda _:table)
    for i,cell in enumerate(audit.expected_matrix()[:3]):
        directory=tmp_path/str(i);directory.mkdir();(directory/"run.json").write_text(json.dumps(cell))
    def run(path,**kwargs):
        cell=json.loads((path/"run.json").read_text());valid=cell["condition"]!="B"
        return dict(**cell,observed=True,passed=valid,protocol_complete=valid,errors=[] if valid else ["service failure"],
                    repair=dict(observed=valid,post_seed_attempts=3 if valid else None,attempts_including_seed=4 if valid else None))
    monkeypatch.setattr(audit,"audit_run",run)
    result=audit.collect_report(tmp_path,"unused")
    assert not result["protocol_complete"] and len(result["runs"])==27 and result["observed_sessions"]==3
    assert result["conditions"]["B"]["invalid_observed_sessions"]==1
    assert result["paired_contrasts"]["C_exec_minus_C_text"]["complete_pairs"]==1
    assert result["paired_contrasts"]["C_exec_minus_B"]["complete_pairs"]==0


def test_imports_remain_cpu_only():
    result=subprocess.run([sys.executable,"-c","from tools.exec_evidence import public_domain; public_domain(); import sys; "
        "assert 'torch' not in sys.modules; assert 'cakev' not in sys.modules; assert not any(n.endswith('.pipeline') for n in sys.modules)"],
        cwd=Path(__file__).parents[1],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def controller_bundle(tmp_path,condition="B",target="sm_75"):
    """Real controller output with an explicitly synthetic evaluation callback."""
    from test_exec_state import write_run,open_session,Evaluator,execute,edit
    config=write_run(tmp_path,condition,target=target)
    cell=next(x for x in audit.expected_matrix(target) if x["task_id"]=="halo_handoff" and x["repeat"]==0 and x["condition"]==condition)
    hardware=audit.TARGETS[target]
    config.update(cell,agent="codex",model="gpt-6-luna",preflight_sha256="a"*64,
        protocol_sha256="b"*64,offline_gate_sha256="c"*64,source_sha256={"synthetic.py":"d"*64},
        expected_matrix=audit.expected_matrix(target),gpu_profile=hardware["profile"],
        device=dict(name="NVIDIA "+hardware["device_name"],capability=hardware["capability"],cuda_available=True))
    (tmp_path/"run.json").write_text(json.dumps(config))
    class FakeEvidence(Evaluator):
        def __call__(self,*args,**kwargs):
            row,feedback=super().__call__(*args,**kwargs)
            row["export"]=dict(ok=True,diagnostics=[],target=self.target,candidate_id=row["candidate_id"])
            if row["verifier"]:row["verifier"]["verifier"]="volta"
            return row,feedback
    session=open_session(tmp_path,evaluator=FakeEvidence(accept_at=3,target=target))
    initial=execute(session)
    assert "steps" in initial,session.data["calls"][-1]
    seed=initial["steps"][0]
    session.call("plan_candidates",dict(parent_candidate_id=seed["candidate_id"]))
    response=execute(session,seed["candidate_id"],[edit("guard","lt"),edit("left_shift",0)])
    last=execute(session,response["steps"][-1]["candidate_id"],[edit("right_shift",0)])
    assert last["selection"]["candidate_id"]
    session.call("finish",dict(candidate_id=last["selection"]["candidate_id"]))
    transcript=tmp_path/"transcript";transcript.mkdir()
    events=[dict(type="item.completed",item=dict(type="mcp_tool_call",server="cakev",tool=c["name"],
        arguments=c["arguments"],result=dict(structuredContent=c["response"]))) for c in session.data["calls"]]
    events.append(dict(type="turn.completed",usage=dict(input_tokens=100,cached_input_tokens=80,output_tokens=20)))
    (transcript/"agent.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    (transcript/"command.json").write_text(json.dumps(["codex","exec","synthetic-unit-fixture"]))
    (transcript/"stderr.txt").write_text("")
    (tmp_path/"execution.json").write_text(json.dumps(dict(state="finished",exit_code=0,timeout=False,error=None,wall_s=1.5)))
    (tmp_path.parent/"environment.json").write_text(json.dumps({k:config[k] for k in ("device","gpu_profile","source_sha256")}))
    table=dict(valid=True,errors=[],data={k:config[k] for k in ("target","gpu_profile","device","protocol_sha256","offline_gate_sha256","source_sha256")},
        sha256=config["preflight_sha256"],seed_checks=[dict(task_id="halo_handoff",shortest_screened_repair_edits=3)],
        nodes={audit.node_key(n):{} for task in audit.TASKS for n in audit.all_nodes(task)})
    return session,table


@pytest.mark.parametrize("condition",audit.CONDITIONS)
@pytest.mark.parametrize("target",audit.TARGETS)
def test_full_report_layer_audits_actual_controller_ledgers(tmp_path,monkeypatch,condition,target):
    session,table=controller_bundle(tmp_path,condition,target)
    # GPU/export authenticity is tested separately; this fixture exercises the
    # complete protocol, visibility, checkpoint, CLI and result-report wiring.
    monkeypatch.setattr(audit,"audit_artifacts",lambda *args:None)
    result=audit.audit_run(tmp_path,table=table)
    assert result["passed"],result["errors"]
    assert result["repair"]["post_seed_attempts"]==3
    assert result["candidate_attempts"]==4 and result["full_evaluations"]==4
    assert result["transcript"]["usage"]["output_tokens"]==20


def test_full_report_layer_rejects_forged_first_selection(tmp_path,monkeypatch):
    session,table=controller_bundle(tmp_path)
    monkeypatch.setattr(audit,"audit_artifacts",lambda *args:None)
    session.data["selection"]["candidate_id"]=session.data["candidates"][0]["candidate_id"]
    session.persist()
    result=audit.audit_run(tmp_path,table=table)
    assert not result["passed"]
    assert any("selection" in error for error in result["errors"])


def test_hardware_matrices_have_equal_design_but_distinct_candidate_ids():
    assert audit.expected_matrix("sm_75")==audit.expected_matrix("sm_80")==audit.expected_matrix("sm_89")
    value=candidate(audit.seed_node("halo_handoff"))
    assert len({audit.candidate_identity(value,target) for target in audit.TARGETS})==3
    with pytest.raises(ValueError):audit.expected_matrix("sm_90")


def test_a100_artifact_is_bound_to_sm80_and_rejects_t4_ptx(tmp_path):
    row,folder=numeric_failure_artifact(tmp_path,"sm_80")
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_80",audit.Evidence(),errors)
    assert not errors
    ptx=folder/"kernel.ptx";ptx.write_text(ptx.read_text().replace("sm_80","sm_75"))
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_80",audit.Evidence(),errors)
    assert any("PTX target" in error for error in errors)


@pytest.mark.parametrize("substituted_target",["sm_75","sm_80"])
def test_l4_artifact_rejects_other_hardware_ptx(tmp_path,substituted_target):
    row,folder=numeric_failure_artifact(tmp_path,"sm_89")
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_89",audit.Evidence(),errors)
    assert not errors
    ptx=folder/"kernel.ptx";ptx.write_text(ptx.read_text().replace("sm_89",substituted_target))
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_89",audit.Evidence(),errors)
    assert any("PTX target" in error for error in errors)


def test_l4_export_cannot_be_relabelled_as_another_target(tmp_path):
    row,folder=numeric_failure_artifact(tmp_path,"sm_89")
    errors=[];audit.audit_artifacts(row,tmp_path,"sm_80",audit.Evidence(),errors)
    assert any("candidate identity" in error for error in errors)
    assert any("source export" in error for error in errors)


@pytest.mark.parametrize("target,device",[("sm_80",dict(name="Tesla T4",capability="7.5",cuda_available=True)),
    ("sm_75",dict(name="NVIDIA A100-SXM4-40GB",capability="8.0",cuda_available=True)),
    ("sm_80",dict(name="RTX 3090",capability="8.0",cuda_available=True)),
    ("sm_89",dict(name="NVIDIA L40",capability="8.9",cuda_available=True)),
    ("sm_89",dict(name="NVIDIA L4",capability="8.0",cuda_available=True)),
    ("sm_80",dict(name="NVIDIA L4",capability="8.9",cuda_available=True))])
def test_preflight_rejects_wrong_actual_gpu_even_with_declared_target(tmp_path,target,device):
    path=tmp_path/"preflight.json"
    path.write_text(json.dumps(dict(target=target,device=device,nodes=[])))
    data=audit.load_preflight(path)
    assert not data["valid"]
    assert any("device/capability" in error for error in data["errors"])


def test_actual_device_binding_requires_name_word_and_exact_capability():
    assert audit.device_matches(dict(name="Tesla T4",capability="7.5",cuda_available=True),"sm_75")
    assert audit.device_matches(dict(name="NVIDIA A100-SXM4-40GB",capability="8.0",cuda_available=True),"sm_80")
    assert not audit.device_matches(dict(name="NOT4",capability="7.5",cuda_available=True),"sm_75")


@pytest.mark.parametrize("name",["L4","NVIDIA L4","  nvidia l4  "])
def test_actual_l4_device_accepts_exact_model_names(name):
    assert audit.device_matches(dict(name=name,capability="8.9",cuda_available=True),"sm_89")


@pytest.mark.parametrize("name,capability,cuda",[
    ("NVIDIA L40","8.9",True),("NVIDIA L4S","8.9",True),("NOTL4","8.9",True),
    ("NVIDIA L4 alias","8.9",True),("Tesla T4","8.9",True),
    ("NVIDIA A100-SXM4-40GB","8.9",True),("NVIDIA L4","7.5",True),
    ("NVIDIA L4",8.9,True),("NVIDIA L4","8.9",False)])
def test_actual_l4_device_rejects_alias_wrong_capability_or_no_cuda(name,capability,cuda):
    assert not audit.device_matches(dict(name=name,capability=capability,cuda_available=cuda),"sm_89")


def test_duplicate_sessions_cannot_select_a_favorable_valid_run(tmp_path,monkeypatch):
    table=dict(valid=True,errors=[],data=dict(target="sm_75"),nodes={},seed_checks=[],path="synthetic",sha256="a"*64)
    monkeypatch.setattr(audit,"load_preflight",lambda _:table)
    cell=audit.expected_matrix()[0]
    for folder in (tmp_path/"first",tmp_path/"retry"):
        folder.mkdir();(folder/"run.json").write_text(json.dumps(cell))
    monkeypatch.setattr(audit,"audit_run",lambda path,**kwargs:dict(**cell,observed=True,passed=True,protocol_complete=True,
        errors=[],candidate_attempts=4,repair=dict(observed=True,post_seed_attempts=3,attempts_including_seed=4)))
    result=audit.collect_report(tmp_path,"unused")
    assert not result["protocol_complete"]
    assert result["conditions"]["B"]["protocol_complete_sessions"]==0
    assert len(result["unexpected_run_results"])==1
    assert result["unexpected_observed_resources"]["candidate_attempts"]["total"]==4
