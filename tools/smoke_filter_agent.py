"""Opt-in App Server/MCP technical smoke, or a local zero-model fixture check.

No held-out source, candidate, oracle, GPU, or experimental controller is used.
Existing outputs are never overwritten. Model execution requires --run-model.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
EXPECTED={'describe_task':{},'execute_plan':{'menu_revision':{'integer','null'},'plan_id':{'string','null'},'rationale':{'string'}},
          'list_candidates':{},'finish':{'candidate_id':{'string','null'}}}
PROMPT=(
    'This is a technical transport smoke test, not a repair experiment. Use only the cakev MCP tools. '
    'Call describe_task. Then call execute_plan(menu_revision=null,plan_id=null,rationale="Check synthetic seed."). '
    'Read its returned menu and make the second execute_plan call using revision1 and plan_id smoke-next, '
    'with a short rationale. After the synthetic accepted result, call finish(candidate_id="smoke-result"). '
    'Do not call shell, filesystem, browser, or delegation tools. Do not inspect any source files. '
    'End with one short sentence that the synthetic transport sequence completed. There are no GPU evaluations.'
)


def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def ensure(value,message):
    if not value:raise ValueError(message)


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def schema_types(schema):
    if 'anyOf' in schema:return set().union(*(schema_types(item) for item in schema['anyOf']))
    value=schema.get('type');return set(value) if isinstance(value,list) else {value}


def inventory_check(inventory):
    servers=inventory.get('data',[])
    ensure(not inventory.get('nextCursor') and len(servers)==1 and servers[0].get('name')=='cakev','Unexpected MCP server inventory')
    server=servers[0];tools={tool.get('name',key):tool for key,tool in server.get('tools',{}).items()}
    ensure(set(tools)==set(EXPECTED) and not server.get('toolsError'),'Unexpected tool inventory/error')
    ensure(not server.get('resources') and not server.get('resourceTemplates'),'Unexpected resources')
    for name,expected in EXPECTED.items():
        schema=tools[name].get('inputSchema',{})
        properties=schema.get('properties',{})
        ensure(set(properties)==set(expected) and set(schema.get('required',[]))==set(expected),'Tool arguments differ: '+name)
        for field,kinds in expected.items():ensure(schema_types(properties[field])==kinds,'Tool argument type differs: '+name+'.'+field)
    return dict(server='cakev',tools=sorted(tools),argument_schemas_verified=True)


def sequence_check(run):
    state=read(run/'private/smoke_state.json');calls=state['calls']
    ensure(state.get('synthetic') is True and state.get('completed') is True,'Synthetic sequence did not complete')
    ensure(state['actual_gpu_evaluations']==state['repair_trial_sessions']==0,'Fixture claims experimental work')
    ensure(not any('error' in row['response'] for row in calls),'A fixture tool returned an error')
    execution=[row for row in calls if row['name']=='execute_plan']
    ensure(len(execution)==2,'Expected exactly two synthetic execute_plan calls')
    ensure(execution[0]['arguments']['menu_revision'] is None and execution[0]['arguments']['plan_id'] is None,'Synthetic seed differs')
    ensure(execution[1]['arguments']['menu_revision']==1 and execution[1]['arguments']['plan_id']=='smoke-next','Synthetic second step differs')
    ensure(any(row['name']=='describe_task' for row in calls) and calls[-1]['name']=='finish','Missing describe/finish ordering')
    return dict(tool_calls=len(calls),execute_plan_calls=2,completed=True,actual_gpu_evaluations=0,repair_trial_sessions=0)


def smoke_command(original,run,model):
    command=original(run,model)
    prefix='mcp_servers.cakev.args='
    indices=[i for i,value in enumerate(command) if value.startswith(prefix)]
    ensure(len(indices)==1,'Expected one production MCP argument setting')
    command[indices[0]]=prefix+json.dumps([str(PROJECT/'tools/filter_smoke_server.py'),str(run)])
    return command


def perform(args):
    out=args.out.absolute()
    ensure(not out.exists() and not any(p.is_symlink() for p in (out,*out.parents)),'Output must be NEW and non-linked')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('private','public','transcript'):(out/name).mkdir()
    receipt=dict(schema='cakev.filter-transport-smoke/v1',started_utc=now(),synthetic=True,passed=False,
        mode='local_fixture_self_test' if args.self_test else 'real_codex_transport_smoke',
        requested_model=args.model,repair_trial_sessions=0,gpu_evaluations=0,
        source_sha256={name:sha(PROJECT/name) for name in ('tools/filter_smoke_server.py','tools/smoke_filter_agent.py','cakev/filter_agent.py','cakev_agent/launch.py')})
    (out/'public/TASK.md').write_text(PROMPT+'\n',encoding='utf-8')
    try:
        if args.self_test:
            fixture=load_file('filter_transport_fixture',PROJECT/'tools/filter_smoke_server.py').SmokeState(out)
            fixture.call('describe_task',{})
            fixture.call('execute_plan',dict(menu_revision=None,plan_id=None,rationale='Synthetic seed.'))
            fixture.call('execute_plan',dict(menu_revision=1,plan_id='smoke-next',rationale='Synthetic result.'))
            fixture.call('finish',dict(candidate_id='smoke-result'))
            receipt['real_model_sessions_requested']=0
        else:
            version=subprocess.run(['codex','--version'],capture_output=True,text=True,check=False)
            (out/'transcript/cli-version.txt').write_text(version.stdout+version.stderr,encoding='utf-8')
            ensure(version.returncode==0 and version.stdout.strip()=='codex-cli 0.174.0','Pinned Codex CLI 0.174.0 required')
            agent=load_file('filter_transport_agent_harness',PROJECT/'cakev/filter_agent.py')
            original=agent.appserver_command
            agent.appserver_command=lambda run,model:smoke_command(original,run,model)
            receipt['real_model_sessions_requested']=1
            try:process=agent.run_agent(out,args.model,PROMPT,timeout=args.timeout,token_budget=300000)
            finally:agent.appserver_command=original
            receipt['process']=process
            ensure(process['exit_code']==0 and process['turn_status']=='completed' and process.get('error') is None,'Native App Server turn failed')
            ensure(process['usage_updates']>0 and isinstance(process['usage'],dict),'Native usage is unknown')
            ensure(process['usage']['total_tokens']==process['usage']['input_tokens']+process['usage']['output_tokens'],'Native usage total differs')
            receipt['inventory']=inventory_check(read(out/'transcript/mcp_inventory.json'))
            events=[json.loads(line) for line in (out/'transcript/agent.jsonl').read_text().splitlines() if line.strip()]
            items=[e['item'] for e in events if e.get('type')=='item.completed']
            ensure(all(item.get('type') in ('reasoning','agent_message','mcp_tool_call') for item in items),'Unexpected built-in tool/item in smoke')
            tools=[item for item in items if item.get('type')=='mcp_tool_call']
            ensure(all(item.get('server')=='cakev' and item.get('tool') in EXPECTED for item in tools),'Unexpected MCP tool in native transcript')
            ensure(sum(item.get('tool')=='execute_plan' for item in tools)==2,'Native transcript lacks the two fixture executions')
        receipt['sequence']=sequence_check(out)
        receipt['passed']=True
    except Exception as error:
        receipt['error']=dict(type=type(error).__name__,message=str(error))
    finally:
        receipt['finished_utc']=now()
        receipt['artifact_sha256']={path.relative_to(out).as_posix():sha(path) for path in sorted(out.rglob('*')) if path.is_file()}
        (out/'smoke_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test',action='store_true');modes.add_argument('--run-model',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',default='gpt-6-luna');parser.add_argument('--timeout',type=int,default=180)
    args=parser.parse_args();receipt=perform(args)
    print(json.dumps({k:receipt.get(k) for k in ('passed','mode','sequence','error')},indent=2))
    return 0 if receipt['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
