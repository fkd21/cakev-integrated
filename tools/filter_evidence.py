"""Independent finite-domain and artifact evidence for the filter ablation.

No ExecSession, Pipeline, torch, production bounds screen or production event
enumerator is used to decide expected outcomes. The public renderer is read only
to bind saved source to the declared template; addresses are enumerated here.
"""
from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import re
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.local_repair_evidence import (Evidence,admitted,audit_verifier_evidence,digest,
    finite,hash_value,native_path,outcome,seconds)
from tools.loop_repair_evidence import artifact_path
from tools.diverse_evidence import reference_artifact_path
from tools.audit_agent_artifacts import volta_arguments
from tools.audit_executable_diagnostics import hash_json,load_subject

DOMAIN_VERSION="cakev.filter-repair/v1"
TARGETS={"sm_75":dict(capability="7.5",device_name="T4",profile="t4"),
         "sm_80":dict(capability="8.0",device_name="A100",profile="a100"),
         "sm_89":dict(capability="8.9",device_name="L4",profile="l4")}
CONDITIONS=("B_plan","C_text","C_filter")
BUDGET,TOOL_BUDGET,INSPECTION_BUDGET,REPLAY_BUDGET,TIMEOUT,REPEATS=5,24,256,512,900,3
TOKEN_BUDGET=300000
TASKS={
    "dispatch_scatter":dict(workload="f32_add",parameters={"d0":(0,1,2),"d1":(0,1,2),"d2":(0,1,2)},seed=(1,2,0)),
    "packet_sweep":dict(workload="f32_mul",parameters={"row_step":(0,1,2),"col_step":(0,1,2),"reverse_rows":(False,True)},seed=(1,2,False)),
    "epilogue_readback":dict(workload="f32_add",parameters={"probe_a":(0,1,2),"probe_b":(0,1,2),"reverse_probes":(False,True)},seed=(1,2,False)),
}


def public_domain():
    load_subject()
    return importlib.import_module("_executable_diagnostics_audit_subject.filter_repair")


def device_matches(device,target):
    spec=TARGETS.get(target)
    name=str(device.get("name"," ")).strip() if isinstance(device,dict) else ""
    name_matches=(re.fullmatch(r"(?:NVIDIA\s+)?L4",name,re.I) if target=="sm_89" else
                  re.search(r"\b"+re.escape(spec["device_name"])+r"\b",name,re.I) if spec else None)
    return bool(spec and isinstance(device,dict) and device.get("cuda_available") is True
                and device.get("capability")==spec["capability"]
                and name_matches)


def node_key(node):
    if not isinstance(node,dict) or set(node)!={"task_id","params"} or node["task_id"] not in TASKS:
        raise ValueError("invalid exec task node")
    fields=TASKS[node["task_id"]]["parameters"]
    if not isinstance(node["params"],dict) or set(node["params"])!=set(fields):
        raise ValueError("exec parameter fields mismatch")
    for name,allowed in fields.items():
        value=node["params"][name]
        if type(value) is not type(allowed[0]) or value not in allowed:
            raise ValueError("invalid exec parameter: "+name)
    return (node["task_id"],*(node["params"][name] for name in fields))


def all_nodes(task):
    fields=TASKS[task]["parameters"]
    return [dict(task_id=task,params=dict(zip(fields,values))) for values in itertools.product(*fields.values())]


def seed_node(task):
    return dict(task_id=task,params=dict(zip(TASKS[task]["parameters"],TASKS[task]["seed"])))


def adjacent(left,right):
    a,b=node_key(left),node_key(right)
    return a[0]==b[0] and sum(x!=y for x,y in zip(a[1:],b[1:]))==1


def expected_matrix(target="sm_75"):
    if target not in TARGETS:raise ValueError("frozen target is sm_75, sm_80 or sm_89")
    cells=[]
    for task,spec in TASKS.items():
        for repeat in range(3):
            for condition in CONDITIONS[repeat:]+CONDITIONS[:repeat]:
                cells.append(dict(task_id=task,workload=spec["workload"],repeat=repeat,
                                  condition=condition,arm="B" if condition=="B_plan" else "C",matrix_index=len(cells)))
    return cells


def tag(node):
    node_key(node)
    literal=lambda v: str(v).lower() if type(v) is bool else str(v)
    return DOMAIN_VERSION+":task="+node["task_id"]+"".join(":"+k+"="+literal(node["params"][k]) for k in TASKS[node["task_id"]]["parameters"])


def candidate_identity(candidate,target="sm_75"):
    if target not in TARGETS:raise ValueError("unsupported frozen GPU target")
    node=candidate.get("exec_repair");node_key(node)
    if (candidate.get("kernel")!=TASKS[node["task_id"]]["workload"]
            or candidate.get("schedule")!={"threads":128,"vector_width":1}
            or any(type(v) is not int for v in candidate.get("schedule",{}).values())
            or candidate.get("rewrites")!=[]
            or any(candidate.get(k) is not None for k in ("local_repair","hard_repair","diverse_repair"))):
        raise ValueError("candidate changed fixed exec contract")
    payload=dict(kernel=candidate["kernel"],schedule=candidate["schedule"],rewrites=[tag(node)],target=target)
    return hash_json(payload)[:12]


def accesses(node):
    """Independent scalar address equations, including volatile output reads.

    This function never calls the source provider, bounds_screen, renderer or
    correctness lookup. The loop identities are semantic row/column/phase values,
    rather than their incidental execution-order positions.
    """
    task,*_=node_key(node);p=node["params"];events=[]
    def access(thread,site,instance,buffer,kind,index):
        events.append(dict(source_site=task+"."+site,instance=list(instance),
            thread_id=thread,buffer=buffer,access_kind=kind,index=index))
    def store(thread,site,instance,index):
        for buffer,kind in (("X","read"),("Y","read"),("Out","write")):
            access(thread,site,instance,buffer,kind,index)
    for thread in range(128):
        if task=="dispatch_scatter":
            if thread<127:store(thread,"base",[],thread)
            if thread<126:
                lane=thread%3
                store(thread,"dispatch",[],thread-lane+p[("d0","d1","d2")[lane]])
        elif task=="packet_sweep":
            for lane in range(4):
                index=4*thread+lane
                if thread<32 and index<127:store(thread,"base",[lane],index)
            if thread<31:
                for position in range(2):
                    row=1-position if p["reverse_rows"] else position
                    for col in range(2):
                        index=4*((thread+row*p["row_step"]+col*p["col_step"])%31)
                        store(thread,"sweep",[row,col],index)
        elif thread<127:
            store(thread,"base",[],thread)
            for position in range(2):
                phase=1-position if p["reverse_probes"] else position
                index=(thread+p[("probe_a","probe_b")[phase]])%127
                access(thread,"probe",[phase],"Out","read",index)
    return events


def bounds_result(node):
    events=accesses(node);unsafe=[e for e in events if not 0<=e["index"]<127]
    return dict(schema="cakev.filter-bounds/v1",method="finite-thread-access-enumeration",
                status="unsafe" if unsafe else "pass",checked_threads=128,checked_accesses=len(events),unsafe_accesses=unsafe)


def bounds_key(event):
    return (event["source_site"],tuple(event.get("instance",[])),event["buffer"],event["access_kind"],event["index"])


def bounds_screen(parent,node):
    after=bounds_result(node)
    if parent is None:
        return dict(blocked=False,seed_bypass=True,new_unsafe_accesses=[],candidate_status=after["status"],unsafe_accesses=after["unsafe_accesses"])
    before=bounds_result(parent);old={bounds_key(e) for e in before["unsafe_accesses"]}
    introduced=[e for e in after["unsafe_accesses"] if bounds_key(e) not in old]
    return dict(blocked=bool(introduced),new_unsafe_accesses=introduced,
                parent_status=before["status"],candidate_status=after["status"],seed_bypass=False)


def shortest_repair(task,good,screen=False):
    seed=seed_node(task);queue=deque([(seed,0)]);seen={node_key(seed)}
    while queue:
        current,distance=queue.popleft()
        if node_key(current) in good:return distance
        for child in all_nodes(task):
            key=node_key(child)
            if key not in seen and adjacent(current,child) and (not screen or not bounds_screen(current,child)["blocked"]):
                seen.add(key);queue.append((child,distance+1))
    return None


def audit_artifacts(row,root,target,evidence,errors):
    """Bind genuine numerical/Volta output to source, PTX, IR and reference."""
    cid=row.get("candidate_id","unknown")
    def check(value,message):
        if not value:errors.append(str(cid)+": "+message)
    try:
        candidate=row["candidate"];node=candidate["exec_repair"];exported=row["export"]
        check(candidate_identity(candidate,target)==cid==exported["candidate_id"],"candidate identity mismatch")
        check(exported.get("exec_repair")==node and exported["ok"] and exported["target"]==target,"source export mismatch")
        check(exported["schedule"]==candidate["schedule"] and exported["rewrites"]==[],"export schedule or rewrites mismatch")
        check(all(exported.get(k) is None for k in ("local_repair","hard_repair","diverse_repair")),"mixed source template")
        paths={kind:artifact_path(root,exported["files"][kind],evidence) for kind in ("cuda","ptx","ir")}
        check(len({p.parent for p in paths.values()})==1,"artifact directories disagree")
        snapshot=evidence.json(paths["ptx"].parent/"export.json",errors) or {}
        check(snapshot==exported,"saved export metadata differs")
        source,ptx=evidence.text(paths["cuda"]),evidence.text(paths["ptx"])
        ir=evidence.json(paths["ir"],errors) or {}
        expected=public_domain().render_store(node,TASKS[node["task_id"]]["workload"].removeprefix("f32_"))
        normalize=lambda text:"".join(line.strip() for line in text.splitlines())
        check(normalize(expected) in normalize(source) and tag(node) in source,"rendered source/template identity mismatch")
        check(source.count("// source_site:")==expected.count("// source_site:") and
              all(len(re.findall(r"\b"+buffer+r"\[[^\]]+\]",source))==len(re.findall(r"\b"+buffer+r"\[[^\]]+\]",expected)) for buffer in ("X","Y","Out","fr_observe")),"extra or missing source stores")
        check("constexpr int64_t numel = 127LL;" in source,"shape not specialized")
        check(bool(re.search(r"\.entry\s+"+re.escape(exported["kernel_symbol"])+r"\s*\(",ptx)),"PTX entry missing")
        check(bool(re.search(r"\.target\s+"+re.escape(target)+r"(?:\s|,|$)",ptx)),"PTX target mismatch")
        launch=exported["launch"]
        check(launch["block"]==[128,1,1] and launch["grid"]==[1,1,1],"launch coverage mismatch")
        check(ir["metadata"]["cakev"]["rewrites"]==[tag(node)] and ir["block_dim"]==[128,1,1],"IR identity/launch mismatch")
        check(all(p["type"]["shape"]==[127] and p["type"]["dtype"]=="f32" for p in ir["parameters"]),"IR buffer shape mismatch")
        operation=TASKS[node["task_id"]]["workload"].removeprefix("f32_")
        check(len(ir["body"])==1 and ir["body"][0]["opcode"]=="elementwise" and ir["body"][0]["attrs"]["kind"]==operation,"IR operation mismatch")
        numeric=row.get("numeric") or {}
        check(type(numeric.get("passed")) is bool and numeric.get("checked")==127 and not numeric.get("error"),"invalid numerical evidence")
        check(row.get("timing") is None,"repair unexpectedly timed latency")
        if numeric.get("passed") is not True:
            check(row.get("verifier") is None,"verification after numeric failure")
            return
        audit_verifier_evidence(row,root,evidence,errors)
        directory=artifact_path(root,str(row["verifier"]["log_dir"]).rstrip("/")+"/job.json",evidence).parent
        job=evidence.json(directory/"job.json",errors) or {};ann=job["annotations"]
        check(job["candidate_id"]==cid and job["kernel"]==candidate["kernel"] and job["candidate_rewrites"]==[],"verifier proposal identity mismatch")
        check(job["candidate_ptx"]==exported["files"]["ptx"] and job["candidate_entry"]==exported["kernel_symbol"],"verifier PTX binding mismatch")
        check(ann["grid_dim"]==[1,1,1] and ann["ctas_to_check"]==[0] and ann["block_dim"]==ann["reference_block_dim"]==[128,1,1],"verifier launch contract mismatch")
        params=ann["ptx_parameters"]
        check([(p["name"],p["role"],p["ptx_param_index"]) for p in params]==[("X","input",0),("Y","input",1),("Out","output",2)],"formal parameter binding mismatch")
        check(all(p["dtype"]=="f32" and p["shape"]==[127] for p in params) and ann["outputs"]==["Out"],"formal shape/output mismatch")
        ref=reference_artifact_path(root,paths["ptx"],exported["files"]["ptx"],job["reference_ptx"],candidate["kernel"],target)
        refmeta=evidence.json(ref.parent/"export.json",errors) or {};refsource=evidence.text(ref.parent/"kernel.cu")
        evidence.text(ref);evidence.text(ref.parent/"ir.json")
        check(refmeta.get("ok") and refmeta.get("candidate_id")==ref.parent.name and refmeta.get("kernel_symbol")==job["reference_entry"] and refmeta.get("target")==target,"independent reference identity mismatch")
        symbol="+" if operation=="add" else "*"
        check(f"if (index < numel) Out[index] = X[index] {symbol} Y[index];" in refsource and DOMAIN_VERSION not in refsource,"reference is not independent pointwise source")
        for child in directory.glob("volta-*"):
            process=evidence.json(child/"process.json",errors) or {}
            check(process.get("command",[])[1:]==volta_arguments(job),"exact Volta invocation mismatch")
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        errors.append(str(cid)+": missing/invalid raw artifacts: "+str(exc))


def audit_preflight_mechanism(nodes):
    """Compare the subject against independently enumerated actual-label paths.

    This is offline preflight work only. It is never exposed to model tools and
    is not counted as observed online invocation. Known-persistent prefixes are
    allowed; only a terminal goal can be excluded by a known witness.
    """
    from tools.filter_feedback_audit import expected_extract,expected_replay
    subject=load_subject();domain=public_domain();errors=[];sources=[]
    replay_count=mapped=unknown=correct_false=contracted=path_checks=path_losses=0
    for key,entry in sorted(nodes.items()):
        origin=entry['node'];row=entry['record'];task=key[0]
        task_nodes=[e['node'] for k,e in sorted(nodes.items()) if k[0]==task]
        good={k for k,e in nodes.items() if k[0]==task and outcome(e['record'])=='correct'}
        graph={node_key(n):[node_key(m) for m in task_nodes if adjacent(n,m)] for n in task_nodes}
        for index,diagnostic in enumerate((row.get('verifier') or {}).get('diagnostics',[])):
            actual=subject.extract_witness(origin,diagnostic,event_provider=domain.source_event_provider)
            expected=expected_extract(origin,diagnostic)
            if actual!=expected:errors.append('extract mismatch: '+entry['candidate_id']+'/'+str(index))
            reconstructed=expected['confidence']=='source_reconstructed'
            mapped+=reconstructed;unknown+=not reconstructed
            statuses={};false=[]
            for candidate in task_nodes:
                replay=subject.replay_witness(actual,candidate,event_provider=domain.source_event_provider)
                oracle=expected_replay(expected,candidate);replay_count+=1
                if replay!=oracle:errors.append('replay mismatch: '+entry['candidate_id']+'/'+str(index)+'/'+tag(candidate))
                statuses[node_key(candidate)]=oracle['status']
                if node_key(candidate) in good and oracle['status']=='persists':false.append(node_key(candidate))
            correct_false+=len(false);contracted+=sum(v=='persists' for v in statuses.values())
            # BFS retains every legal prefix regardless of witness persistence.
            # Compare minimum distance to an actual verified terminal before and
            # after applying the terminal-only predicate, at each horizon <=4.
            distances={key:0};queue=deque([key])
            while queue:
                here=queue.popleft()
                if distances[here]>=4:continue
                for nxt in graph[here]:
                    if nxt not in distances:distances[nxt]=distances[here]+1;queue.append(nxt)
            for horizon in range(1,5):
                before=any(distances.get(g,999)<=horizon for g in good)
                after=any(distances.get(g,999)<=horizon and statuses[g]!='persists' for g in good)
                path_checks+=1;path_losses+=before and not after
            sources.append(dict(candidate_id=entry['candidate_id'],task_id=task,diagnostic_index=index,
                confidence=expected['confidence'],reason=expected['reason'],same_task_nodes=len(task_nodes),
                persists=sum(v=='persists' for v in statuses.values()),cleared=sum(v=='cleared' for v in statuses.values()),
                unknown=sum(v=='unknown' for v in statuses.values()),correct_terminal_false_exclusions=len(false)))
    if correct_false:errors.append('verified correct terminal excluded by witness')
    if path_losses:errors.append('budget-reachable verified terminal path lost')
    return dict(passed=not errors,errors=errors,diagnostic_sources=len(sources),source_reconstructed=mapped,
        unknown=unknown,replay_comparisons=replay_count,persistent_endpoint_exposures=contracted,
        correct_terminal_false_exclusions=correct_false,budget_path_checks=path_checks,budget_path_losses=path_losses,
        sources=sources,scope='Offline actual-preflight diagnostic replay; terminal-only prefix-preserving path oracle, not online usage or exhaustive dynamic menu histories.')


def load_preflight(path,evidence=None):
    evidence=evidence or Evidence();errors=[];path=native_path(path)
    data=evidence.json(path,errors) or {};nodes={};ledgers={}
    target=data.get("target")
    if (data.get("schema_version"),data.get("profile"),data.get("domain_version"),data.get("status"))!=(1,"filter_repair_preflight",DOMAIN_VERSION,"passed") or target not in TARGETS:
        errors.append("preflight schema/profile/domain/status/target mismatch")
    if not hash_value(data.get("protocol_sha256")) or not hash_value(data.get("offline_gate_sha256")) or not data.get("source_sha256") or not all(hash_value(v) for v in data.get("source_sha256",{}).values()):
        errors.append("missing protocol, development-gate or execution-source hashes")
    device=data.get("device") or {}
    if not device_matches(device,target) or data.get("gpu_profile")!=TARGETS.get(target,{}).get("profile"):
        errors.append("preflight GPU device/capability does not match declared target")
    for entry in data.get("nodes",[]):
        try:
            row,source,node=entry["record"],entry["source"],entry["node"];key=node_key(node)
            if key in nodes:errors.append("duplicate preflight node")
            nodes[key]=entry
            if (row.get("candidate") or {}).get("exec_repair")!=node or entry["candidate_id"]!=row.get("candidate_id") or entry["task_id"]!=key[0] or entry["workload"]!=TASKS[key[0]]["workload"]:
                errors.append("preflight record/node identity disagreement")
            relative=Path(source["ledger_path"]);ledger=(path.parent/relative).resolve()
            if relative.is_absolute() or not ledger.is_relative_to(path.parent.resolve()):raise ValueError("preflight ledger escapes evidence subtree")
            if ledger not in ledgers:ledgers[ledger]=evidence.text(ledger)
            if source["sha256"]!=evidence.files[str(ledger)]["sha256"] or type(source["line"]) is not int or source["line"]<1:raise ValueError("ledger hash/line mismatch")
            if json.loads(ledgers[ledger].splitlines()[source["line"]-1])!=row:raise ValueError("preflight record differs from raw ledger")
            audit_artifacts(row,path.parent,target,evidence,errors)
            if outcome(row)=="unknown":errors.append("unresolved preflight candidate: "+entry["candidate_id"])
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:errors.append("invalid preflight record: "+str(exc))
    expected={node_key(n) for task in TASKS for n in all_nodes(task)}
    if len(data.get("nodes",[]))!=63 or set(nodes)!=expected:errors.append("preflight does not contain exactly 63 real nodes")
    seeds=[]
    for task,spec in TASKS.items():
        good={key for key,e in nodes.items() if key[0]==task and outcome(e["record"])=="correct"}
        row=(nodes.get(node_key(seed_node(task))) or {}).get("record",{})
        raw=shortest_repair(task,good);screened=shortest_repair(task,good,True)
        label=outcome(row)
        if label!="incorrect" or screened is None or not 1<=screened<=4:errors.append(task+": seed is not a known budget-repairable bug")
        seeds.append(dict(task_id=task,workload=spec["workload"],seed_numeric_pass=(row.get("numeric") or {}).get("passed"),
            seed_verdict=(row.get("verifier") or {}).get("verdict"),seed_outcome=label if label!="unknown" else "unresolved",
            correct_nodes=len(good),shortest_repair_edits=raw,shortest_screened_repair_edits=screened))
    if data.get("seed_checks")!=seeds:errors.append("preflight seed checks differ from independently reconstructed graph")
    mechanism=audit_preflight_mechanism(nodes) if not errors else None
    if mechanism is not None:errors.extend(mechanism['errors'])
    return dict(valid=not errors,errors=errors,data=data,nodes=nodes,seed_checks=seeds,evidence=evidence,mechanism_audit=mechanism,
                path=str(path.resolve()),sha256=evidence.files.get(str(path.resolve()),{}).get("sha256"))


def analyze_run(root,config,table,evidence=None):
    evidence=evidence or Evidence();root=Path(root);errors=[]
    rows=evidence.jsonl(root/"private/candidates.jsonl",errors)
    attempts=evidence.jsonl(root/"private/attempts.jsonl",errors)
    calls=evidence.jsonl(root/"private/tool_calls.jsonl",errors)
    inspections=evidence.jsonl(root/"private/inspections.jsonl",errors)
    checkpoint=evidence.json(root/"private/checkpoint.json",errors) or {}
    menus=evidence.jsonl(root/"private/menus.jsonl",errors)
    extractions=evidence.jsonl(root/"private/witness_extractions.jsonl",errors)
    selection=evidence.json(root/"private/selection.json",errors,required=False)
    events=evidence.jsonl(root/"transcript/agent.jsonl",errors)
    execution=evidence.json(root/"execution.json",errors) or {}
    command=evidence.json(root/"transcript/command.json",errors)
    environment=evidence.json(root.parent/"environment.json",errors) or {}
    try:evidence.text(root/"transcript/stderr.txt")
    except (OSError,UnicodeError) as exc:errors.append("missing CLI stderr: "+str(exc))
    for field,expected in (("schema","cakev.filter-checkpoint/v1"),("calls",calls),("attempts",attempts),
                           ("candidates",rows),("inspections",inspections),("menus",menus),("witness_extractions",extractions),
                           ("config_sha256",hash_json(config)),("selection",selection)):
        if checkpoint.get(field)!=expected:errors.append("checkpoint/projection disagreement: "+field)
    if not table["valid"]:errors.append("preflight failed independent validation")
    target=table["data"].get("target")
    expected_config=dict(agent="codex",model="gpt-6-luna",profile="filter_repair",target=target,full_evaluation_budget=5,token_budget=300000,
        max_tool_calls=24,max_source_inspections=256,max_witness_replays=512,timeout=900,
        preflight_sha256=table["sha256"],protocol_sha256=table["data"].get("protocol_sha256"),
        offline_gate_sha256=table["data"].get("offline_gate_sha256"),source_sha256=table["data"].get("source_sha256"),
        gpu_profile=table["data"].get("gpu_profile"),device=table["data"].get("device"))
    for field,value in expected_config.items():
        if config.get(field)!=value:errors.append("protocol configuration mismatch: "+field)
    if not device_matches(environment.get("device"),target) or environment.get("gpu_profile")!=TARGETS.get(target,{}).get("profile"):
        errors.append("observed agent-session GPU does not match preflight target")
    if environment.get("source_sha256")!=table["data"].get("source_sha256"):
        errors.append("agent environment/execution source hashes differ")
    task,condition=config.get("task_id"),config.get("condition")
    if task not in TASKS or condition not in CONDITIONS:raise ValueError("unknown task/condition")
    if config.get("arm")!=("B" if condition=="B_plan" else "C") or config.get("workload")!=TASKS[task]["workload"]:
        errors.append("workload/feedback arm mismatch")
    if config.get("starting_candidate")!=seed_node(task):errors.append("prescribed seed mismatch")
    cell=next((c for c in expected_matrix(target) if (c["task_id"],c["condition"],c["repeat"])==(task,condition,config.get("repeat"))),None)
    if cell is None or config.get("matrix_index")!=cell["matrix_index"]:errors.append("invalid frozen matrix cell/order")
    if config.get("expected_matrix")!=expected_matrix(target):errors.append("run declared matrix differs from frozen matrix")
    if not isinstance(command,list) or not command or not events:errors.append("missing exact CLI command/nonempty transcript")
    if [r.get("iteration") for r in rows]!=list(range(len(rows))):errors.append("nonconsecutive full-evaluation iterations")
    if [a.get("attempt_index") for a in attempts]!=list(range(len(attempts))):errors.append("nonconsecutive attempt ledger")
    if [c.get("sequence") for c in calls]!=list(range(len(calls))):errors.append("nonconsecutive tool-call ledger")
    if sum(a.get("full_evaluation_charged") is True for a in attempts)>5:errors.append("full evaluation count outside frozen cap")
    if len(inspections)>256 or sum(i.get("reserved_replays",0) for i in inspections)>512:errors.append("inspection/replay cap exceeded")
    for index,call in enumerate(calls):
        if call.get("budget_charged") is not (index<24):errors.append("tool charge differs from shared cap")
        if call.get("status")!="completed":errors.append("unfinished or infrastructure-failed tool call")
    by_id={};first_row=None
    for row in rows:
        try:
            cid=row["candidate_id"];node=row["candidate"]["exec_repair"]
            if cid in by_id or node_key(node) not in table["nodes"]:errors.append("duplicate/unknown full candidate")
            parent=row["candidate"].get("parent")
            if not by_id:
                if node!=seed_node(task) or parent is not None:errors.append("first full evaluation is not parentless seed")
            elif parent not in by_id or not adjacent(by_id[parent]["candidate"]["exec_repair"],node):
                errors.append("full candidate lacks prior evaluated neighboring parent")
            if first_row is not None:errors.append("full evaluation after first verified success")
            if row.get("accepted") is not admitted(row,"B"):errors.append("acceptance differs from real numeric/equivalence gate")
            audit_artifacts(row,root,target,evidence,errors)
            preflight_row=(table['nodes'].get(node_key(node)) or {}).get('record',{})
            if outcome(row)!=outcome(preflight_row) or (row.get('verifier') or {}).get('verdict')!=(preflight_row.get('verifier') or {}).get('verdict'):
                errors.append('live/preflight numerical-verifier outcome disagreement: '+cid)
            if outcome(row)=="correct" and first_row is None:first_row=row
            by_id[cid]=row
        except (ValueError,KeyError,TypeError) as exc:errors.append("invalid full candidate: "+str(exc))
    if rows and outcome(rows[0])!="incorrect":errors.append("seed not an observed actual bug")
    # This helper independently interprets calls/inspection ledgers; it never
    # invokes ExecSession to fabricate its expected public responses.
    from tools.filter_feedback_audit import audit_state
    from tools.filter_transcript_audit import audit_transcript
    try:transcript=audit_transcript(root,config,calls,evidence,errors)
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        errors.append("native transcript could not be reconstructed: "+str(exc))
        transcript=dict(usage=None,transcript_valid=False,token_stop_valid=False,wall_stop_valid=False)
    stop=transcript.get("final_stop") if (transcript.get("token_stop_valid") or transcript.get("wall_stop_valid")) else None
    try:state=audit_state(config,rows,attempts,calls,checkpoint,errors,external_stop=stop)
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        errors.append("state could not be reconstructed: "+str(exc));state={}
    clean_ledger=(checkpoint.get("pending_refresh") is None and
        all(c.get("status")=="completed" for c in calls) and
        all(i.get("status")=="completed" for i in inspections) and
        all(a.get("status") in ("evaluated","blocked","bounds_unchecked_budget","external_or_time_stop") for a in attempts) and
        sum(a.get("full_evaluation_charged") is True for a in attempts)==len(rows))
    clean_external=stop is not None and clean_ledger and not execution.get("error")
    if not rows and not clean_external:errors.append("seed not evaluated before non-budget termination")
    if stop is not None and not clean_ledger:errors.append("external stop interrupted committed ledger work")
    selected=by_id.get((selection or {}).get("candidate_id"))
    first_attempt=next((a for a in attempts if a.get("status")=="evaluated" and first_row is not None and a.get("candidate_id")==first_row["candidate_id"]),None)
    if first_row:
        if (selected is not first_row or (selection or {}).get("completed") is not True
                or selection.get("selected_iteration")!=first_row["iteration"]
                or selection.get("verifier")!=first_row.get("verifier")
                or selection.get("stop_reason")!="first_verified_repair"):
            errors.append("selection is not the actual first verified row")
        if first_attempt is None or first_attempt is not attempts[-1]:errors.append("attempt after first verified success")
    elif (selection or {}).get("outcome")=="no_accepted_candidate":
        if selection.get("candidate_id") is not None or selection.get("completed") is not True or not state.get("exhaustion_valid"):
            errors.append("null selection lacks genuinely exhausted resource budget")
    elif not clean_external:errors.append("session has no auditable final selection or clean external budget stop")
    if not clean_external and (execution.get("state")!="finished" or execution.get("exit_code")!=0 or execution.get("timeout") or execution.get("error")):
        errors.append("CLI process did not finish cleanly")
    wall=execution.get("wall_s")
    if not finite(wall):errors.append("CLI wall time missing/invalid");wall=None
    distance=next((s["shortest_screened_repair_edits"] for s in table["seed_checks"] if s["task_id"]==task),None)
    repair_index=first_attempt["full_evaluation_index"] if first_attempt else None
    opportunities=[r for r in rows if (r.get("numeric") or {}).get("passed") is True and r.get("verifier") and r["verifier"].get("verdict")!="equivalent"]
    report=dict(path=str(root),**{k:config.get(k) for k in ("task_id","workload","condition","repeat","target","arm","matrix_index")},
        observed=True,passed=not errors,protocol_complete=not errors,errors=errors,
        repair=dict(observed=first_attempt is not None,post_seed_full_evaluations=repair_index,
            full_evaluations_including_seed=repair_index+1 if repair_index is not None else None,
            candidate_id=first_row["candidate_id"] if first_row else None,
            excess_full_evaluations=repair_index-distance if repair_index is not None and distance is not None else None,
            actual_post_seed_full_evaluations_at_stop=max(0,sum(a.get("full_evaluation_charged") is True for a in attempts)-1) if not first_attempt else None),
        shortest_screened_repair_edits=distance,
        stop_reason=(selection or {}).get("stop_reason") or ((stop or {}).get("reason") if clean_external else None),
        final_selection=dict(outcome=(selection or {}).get("outcome","external_budget_exhausted" if clean_external else "incomplete"),candidate_id=(selection or {}).get("candidate_id"),
                             correctness=outcome(selected) if selected else "unknown"),
        selected_correct=selected is not None and outcome(selected)=="correct",candidate_attempts=len(attempts),
        full_evaluations=sum(a.get("full_evaluation_charged") is True for a in attempts),full_evaluations_completed=len(rows),
        blocked_attempts=sum(a.get("status")=="blocked" for a in attempts),
        verifier_calls=sum(bool(r.get("verifier")) for r in rows),tool_calls=len(calls),
        tool_calls_charged=sum(c.get("budget_charged") is True for c in calls),cache_hits=sum(c.get("cache_hits",0) for c in calls),
        source_inspections=len(inspections),bounds_inspections=sum(i.get("kind")=="bounds" for i in inspections),
        witness_extractions=sum(i.get("kind")=="witness_extract" for i in inspections),
        witness_candidate_inspections=sum(i.get("kind")=="witness_set" for i in inspections),
        witness_replays_charged=sum(i.get("reserved_replays",0) for i in inspections),
        witness_replays=sum((i.get("result") or {}).get("replay_count",0) for i in inspections if i.get("status")=="completed"),
        inspection_cache_hits=sum(c.get("cache_hits",0) for c in checkpoint.get("inspection_cache",{}).values()),
        inspection_wall_s=sum(i.get("elapsed_s") or 0 for i in inspections),
        full_evaluation_wall_s=sum(a.get("evaluation_elapsed_s") or 0 for a in attempts),wall_s=wall,
        transcript=transcript,trajectory=state.get("trajectory",[]),behavior=state.get("behavior",{}),
        diagnostic_opportunities=dict(failing_verifier_results=len(opportunities),
            exposed_records=sum(len(((r.get("feedback") or {}).get("verifier") or {}).get("diagnostics",[])) for r in rows),
            sessions_with_opportunity=int(bool(opportunities))),
        evidence_files=evidence.files)
    return report


def audit_run(run_dir,*,preflight_path=None,table=None):
    evidence=Evidence();errors=[];root=Path(run_dir)
    config=evidence.json(root/"run.json",errors) or {}
    try:
        if table is None:
            path=preflight_path or config.get("preflight")
            if not path:raise ValueError("real preflight required")
            table=load_preflight(path)
        result=analyze_run(root,config,table,evidence)
        result["errors"][:0]=errors
        result["passed"]=result["protocol_complete"]=not result["errors"]
        return result
    except (OSError,ValueError,KeyError,TypeError,IndexError,ImportError) as exc:
        return dict(path=str(root),**{k:config.get(k) for k in ("task_id","workload","condition","repeat")},
                    observed=True,passed=False,protocol_complete=False,errors=errors+["independent audit could not reconstruct session: "+str(exc)],evidence_files=evidence.files)


def summary(values):
    known=[value for value in values if finite(value)]
    return dict(known_sessions=len(known),observed_sessions=len(values),known_total=sum(known) if known else None,
                total=sum(known) if known and len(known)==len(values) else None,mean=statistics.mean(known) if known else None)


RESOURCE_FIELDS=("candidate_attempts","full_evaluations","full_evaluations_completed","blocked_attempts","verifier_calls",
    "tool_calls","tool_calls_charged","cache_hits","source_inspections","bounds_inspections","witness_extractions",
    "witness_candidate_inspections","witness_replays","witness_replays_charged","inspection_cache_hits","inspection_wall_s","full_evaluation_wall_s","wall_s")


def token_value(run,key):
    usage=((run.get('transcript') or {}).get('usage') or {})
    if key=='uncached_input_tokens':
        a,b=usage.get('input_tokens'),usage.get('cached_input_tokens')
        return a-b if type(a) is int and type(b) is int else None
    return usage.get(key)


def aggregate(runs,expected_count):
    observed=[r for r in runs if r.get("observed")];valid=[r for r in observed if r.get("protocol_complete")]
    repaired=[r for r in valid if r["repair"]["observed"]]
    costs=[r["repair"]["post_seed_full_evaluations"] if r["repair"]["observed"] else 4 for r in valid]
    return dict(expected_sessions=expected_count,observed_sessions=len(observed),protocol_complete_sessions=len(valid),
        missing_sessions=sum(not r.get("observed") for r in runs),invalid_observed_sessions=len(observed)-len(valid),
        repaired_sessions=len(repaired),repair_rate=len(repaired)/len(valid) if valid else None,repair_rate_denominator=len(valid),
        capped_post_seed_full_evaluation_score=summary(costs),conditional_repair_full_evaluations=summary([r["repair"]["post_seed_full_evaluations"] for r in repaired]),
        repair_rate_scheduled_denominator=expected_count,repaired_fraction_scheduled=len(repaired)/expected_count if expected_count else None,
        stop_reasons={reason:sum(str(r.get("stop_reason"))==reason for r in valid) for reason in sorted({str(r.get("stop_reason")) for r in valid})},
        success_by_k=[dict(full_evaluations_including_seed=k,successes=sum(r["repair"]["observed"] and r["repair"]["full_evaluations_including_seed"]<=k for r in valid),denominator=len(valid)) for k in range(1,6)],
        resources_all_observed={key:summary([r.get(key) for r in observed]) for key in RESOURCE_FIELDS},
        resources_valid={key:summary([r.get(key) for r in valid]) for key in RESOURCE_FIELDS},
        tokens_all_observed={key:summary([token_value(r,key) for r in observed]) for key in ("input_tokens","cached_input_tokens","uncached_input_tokens","output_tokens","reasoning_output_tokens","total_tokens")})


def collect_report(results,preflight):
    results=Path(results);table=load_preflight(preflight);errors=list(table["errors"]);found={};extra=[];duplicate_cells=set()
    target=table["data"].get("target")
    matrix=expected_matrix(target) if target in TARGETS else expected_matrix()
    for path in sorted(results.glob("*/run.json")):
        try:config=json.loads(path.read_text(encoding="utf-8"));key=(config.get("task_id"),config.get("condition"),config.get("repeat"))
        except (OSError,ValueError,AttributeError) as exc:
            errors.append(str(path)+": invalid run configuration: "+str(exc));continue
        if key in found:
            errors.append("duplicate scheduled cell: "+str(key));duplicate_cells.add(key);extra.append(str(path.parent));continue
        found[key]=path.parent
    runs=[];expected={(c["task_id"],c["condition"],c["repeat"]) for c in matrix}
    for cell in matrix:
        key=(cell["task_id"],cell["condition"],cell["repeat"])
        run=audit_run(found[key],preflight_path=preflight,table=table) if key in found else dict(**cell,observed=False,passed=False,protocol_complete=False,errors=["session missing"])
        if key in duplicate_cells:
            run["errors"].append("ambiguous scheduled cell has multiple observed sessions; no preferred run selected")
            run["passed"]=run["protocol_complete"]=False
        runs.append(run)
    for key,path in found.items():
        if key not in expected:extra.append(str(path));errors.append("unexpected cell: "+str(key))
    extra_results=[audit_run(Path(path),preflight_path=preflight,table=table) for path in extra]
    conditions={condition:aggregate([r for r in runs if r.get("condition")==condition],9) for condition in CONDITIONS}
    cases={task+"/"+condition:aggregate([r for r in runs if r.get("task_id")==task and r.get("condition")==condition],3) for task in TASKS for condition in CONDITIONS}
    paired={};valid={(r["task_id"],r["condition"],r["repeat"]):r for r in runs if r.get("protocol_complete")}
    for left,right in (("B_plan","C_text"),("C_text","C_filter"),("B_plan","C_filter")):
        rows=[]
        for task,repeat in itertools.product(TASKS,range(3)):
            a,b=valid.get((task,left,repeat)),valid.get((task,right,repeat))
            if a is None or b is None:continue
            score=lambda r:r["repair"]["post_seed_full_evaluations"] if r["repair"]["observed"] else 4
            rows.append(dict(task_id=task,repeat=repeat,left_repaired=a["repair"]["observed"],right_repaired=b["repair"]["observed"],
                             right_minus_left_capped_full_evaluations=score(b)-score(a),
                             right_minus_left_actual_full_evaluations=b["full_evaluations"]-a["full_evaluations"],
                             right_minus_left_source_inspections=b["source_inspections"]-a["source_inspections"],
                             right_minus_left_witness_replays=b["witness_replays"]-a["witness_replays"]))
        paired[right+"_minus_"+left]=dict(expected_pairs=9,complete_pairs=len(rows),pairs=rows,
            mean_capped_full_evaluation_difference=statistics.mean(p["right_minus_left_capped_full_evaluations"] for p in rows) if rows else None,
            right_only_repairs=sum(p["right_repaired"] and not p["left_repaired"] for p in rows),left_only_repairs=sum(p["left_repaired"] and not p["right_repaired"] for p in rows))
    return dict(schema_version=1,profile="filter_repair",target=target,gpu_profile=table["data"].get("gpu_profile"),device=deepcopy(table["data"].get("device")),expected_sessions=27,
        observed_sessions=sum(r["observed"] for r in runs),protocol_complete=not errors and all(r["protocol_complete"] for r in runs),
        errors=errors,unexpected_runs=extra,unexpected_run_results=extra_results,
        unexpected_observed_resources={field:summary([r.get(field) for r in extra_results]) for field in RESOURCE_FIELDS},
        runs=runs,conditions=conditions,cases=cases,paired_contrasts=paired,
        preflight_path=table["path"],preflight_sha256=table["sha256"],task_metadata=table["seed_checks"],preflight_mechanism_audit=table.get("mechanism_audit"),
        protocol_sha256=table["data"].get("protocol_sha256"),offline_gate_sha256=table["data"].get("offline_gate_sha256"),
        execution_source_sha256=table["data"].get("source_sha256"),
        analysis_source_sha256={path.relative_to(ROOT).as_posix():digest(path) for path in
            (Path(__file__),ROOT/"tools/filter_feedback_audit.py",ROOT/"tools/filter_transcript_audit.py",ROOT/"tools/local_repair_evidence.py",
             ROOT/"tools/loop_repair_evidence.py") if path.exists()},
        notes=["Outcomes derive from actual numerical/Volta artifacts, not ground-truth labels or checkpoint selection alone.",
               "Success statistics use protocol-valid sessions; missing/invalid cases remain explicit and unreplaced.",
               "A failure gets capped score four; early resource exhaustion is not evidence that four actual edits occurred.",
               "All observed resource costs are retained; unknown token usage is not zero and cached input is a subset of input.",
               "Pairs match task/repetition, not model random seeds. Three source structures are the independent task settings."])


def write_report(report,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"filter_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    lines=["Automatic-filter ablation experiment",f"Protocol complete: {report['protocol_complete']}",
           "Condition | Valid/9 | Repairs | Missing | Invalid"]
    for condition,row in report["conditions"].items():
        lines.append(f"{condition} | {row['protocol_complete_sessions']}/9 | {row['repaired_sessions']} | {row['missing_sessions']} | {row['invalid_observed_sessions']}")
    lines+=report["errors"]
    for run in report["runs"]:
        lines += [f"{run.get('task_id')}/{run.get('condition')}/r{run.get('repeat')}: {error}" for error in run["errors"]]
    (out/"filter_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True);parser.add_argument("--preflight",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();report=collect_report(args.results,args.preflight);write_report(report,args.out)
    print(json.dumps(dict(protocol_complete=report["protocol_complete"],observed_sessions=report["observed_sessions"])))
    return 0 if report["protocol_complete"] else 1


if __name__=="__main__":raise SystemExit(main())
