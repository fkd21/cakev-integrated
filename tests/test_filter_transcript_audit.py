"""Synthetic native-event fixtures; no model, GPU or harness invocation."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import PurePosixPath

import pytest

from tools.filter_transcript_audit import audit_transcript, DISABLED, ENFORCEMENT, UNIT
from tools.local_repair_evidence import Evidence


def usage(inputs=100, outputs=20, cached=50):
    return dict(input_tokens=inputs, cached_input_tokens=cached, output_tokens=outputs,
                reasoning_output_tokens=7, total_tokens=inputs + outputs)


def native_usage(value):
    return dict(inputTokens=value['input_tokens'], cachedInputTokens=value['cached_input_tokens'],
                outputTokens=value['output_tokens'], reasoningOutputTokens=value['reasoning_output_tokens'],
                totalTokens=value['total_tokens'])


def fixture(root, *, mode='normal'):
    for name in ('transcript', 'private', 'public'):
        (root/name).mkdir(parents=True, exist_ok=True)
    run='/content/study/agents/'+root.name
    config=dict(model='gpt-6-luna',token_budget=300000)
    command=['codex','app-server','--listen','stdio://']
    for name in sorted(DISABLED):command += ['--disable',name]
    for key,value in {'approval_policy':'never','web_search':'disabled',
        'mcp_servers.cakev.default_tools_approval_mode':'approve',
        'mcp_servers.cakev.args':['-m','cakev.filter_server',run]}.items():
        command += ['-c',key+'='+json.dumps(value)]
    prompt='Synthetic public task, not a model request.'
    requests=[dict(id=0,method='initialize',params={'clientInfo':{'name':'test'}}),
        dict(method='initialized',params={}),
        dict(id=1,method='thread/start',params=dict(model='gpt-6-luna',cwd=run+'/public',
            approvalPolicy='never',sandbox='read-only',ephemeral=True,
            developerInstructions='Use only the cakev MCP tools. Do not use filesystem, shell, browser, delegation or any other tools.')),
        dict(id=2,method='turn/start',params=dict(threadId='t',input=[dict(type='text',text=prompt)]))]
    inventory=dict(data=[dict(name='cakev',resources=[],resourceTemplates=[],tools={name:dict(name=name,
        inputSchema=dict(type='object',properties={field:{} for field in (
            ['menu_revision','plan_id','rationale'] if name=='execute_plan' else ['candidate_id'] if name=='finish' else [])},
            required=['menu_revision','plan_id','rationale'] if name=='execute_plan' else ['candidate_id'] if name=='finish' else []))
        for name in ('describe_task','execute_plan','list_candidates','finish')})],nextCursor=None)
    requests.insert(3,dict(id=3,method='mcpServerStatus/list',params=dict(threadId='t',detail='full',limit=100)))
    native=[dict(id=0,result={}),dict(id=1,result={'thread':{'id':'t'},'model':'gpt-6-luna'}),
        dict(id=3,result=inventory),
        dict(id=2,result={'turn':{'id':'u'}}),dict(method='turn/started',params={'threadId':'t','turn':{'id':'u'}})]
    expected=[dict(type='thread.started',thread_id='t'),dict(type='turn.started')]
    response={'synthetic':True,'budget':{'full_evaluations':0}}
    call=dict(name='describe_task',arguments={},response=response)
    item=dict(id='call1',type='mcpToolCall',server='cakev',tool='describe_task',arguments={},status='inProgress',result=None,error=None)
    native.append(dict(method='item/started',params=dict(threadId='t',turnId='u',item=deepcopy(item))))
    expected.append(dict(type='item.started',item=dict(deepcopy(item),type='mcp_tool_call')))
    item.update(status='completed',result=dict(structuredContent=response,content=[dict(type='text',text=json.dumps(response))]))
    native.append(dict(method='item/completed',params=dict(threadId='t',turnId='u',item=deepcopy(item))))
    expected.append(dict(type='item.completed',item=dict(deepcopy(item),type='mcp_tool_call')))
    counts=[usage(),usage()] if mode=='normal' else [usage(299990,20),usage(300010,25)] if mode=='token' else [] if mode=='wall_unknown' else [usage()]
    for value in counts:
        native.append(dict(method='thread/tokenUsage/updated',params=dict(threadId='t',turnId='u',
            tokenUsage=dict(total=native_usage(value),last=native_usage(value)))))
    status='interrupted' if mode in ('token','wall_unknown') else 'failed' if mode=='service' else 'completed'
    turn=dict(id='u',status=status)
    if mode=='service':turn['error']={'message':'Invalid prompt: your prompt was flagged as potentially violating our usage policy.'}
    native.append(dict(method='turn/completed',params={'threadId':'t','turn':turn}))
    if counts:expected.append(dict(type='turn.completed',usage=counts[-1],native_turn_status=status))
    start=datetime(2026,12,7,0,0,tzinfo=timezone.utc)
    stop=None
    if mode in ('token','wall_unknown'):
        requests.append(dict(id=90,method='turn/interrupt',params={'threadId':'t','turnId':'u'}))
        stop=dict(schema='cakev.external-budget-stop/v1',reason='token_budget_exhausted' if mode=='token' else 'wall_time_budget_exhausted',
            observed_utc=(start+timedelta(seconds=10 if mode=='token' else 900)).isoformat(),
            usage=counts[0] if counts else None,threshold=300000,token_budget=300000,
            token_overshoot=counts[0]['total_tokens']-300000 if counts else 0,
            event_sequence=8 if counts else 7)
    process=dict(schema='cakev.filter-agent-process/v1',harness='codex-app-server-stdio',command=command,
        requested_model='gpt-6-luna',started_utc=start.isoformat(),finished_utc=(start+timedelta(seconds=910)).isoformat(),
        timeout_s=900,token_budget=300000,token_budget_unit=UNIT,token_budget_enforcement=ENFORCEMENT,
        token_budget_exhausted=mode=='token',token_overshoot=max(0,counts[-1]['total_tokens']-300000) if counts else 0,
        usage=counts[-1] if counts else None,usage_updates=len(counts),state='finished',exit_code=0 if status=='completed' else 1,
        timeout=mode=='wall_unknown',error=None if counts else 'No native token usage was reported; usage remains unknown',
        thread_id='t',turn_id='u',turn_status=status,turn_error=turn.get('error'),
        native_events=len(native),thread_start_model='gpt-6-luna',mcp_tools=sorted(inventory['data'][0]['tools']),wall_s=910)
    public=PurePosixPath(run)/'public'
    checked={'/etc/codex/config.toml','/etc/codex/managed_config.toml','/root/.codex/config.toml',
             '/root/.codex/AGENTS.md','/root/.codex/AGENTS.override.md'}
    for parent in (public,*public.parents):
        checked.update(str(parent/name) for name in ('.codex/config.toml','AGENTS.md','AGENTS.override.md'))
    isolation=dict(schema='cakev.clean-config-check/v1',passed=True,checked_utc=start.isoformat(),
                   checks=[dict(path=p,exists=False) for p in sorted(checked)])
    data=dict(config=config,calls=[call],native=native,requests=requests,normalized=expected,process=process,
        execution=deepcopy(process),command=command,stop=stop,attempts=[],prompt=prompt,inventory=inventory,isolation=isolation)
    save(root,data)
    return data


def save(root,data):
    for name,key in [('transcript/appserver.jsonl','native'),('transcript/requests.jsonl','requests'),
                     ('transcript/agent.jsonl','normalized'),('private/attempts.jsonl','attempts')]:
        (root/name).write_text(''.join(json.dumps(x)+'\n' for x in data[key]),encoding='utf-8')
    for name,key in [('transcript/command.json','command'),('transcript/agent-process.json','process'),('execution.json','execution'),
                     ('transcript/config_isolation.json','isolation'),('transcript/mcp_inventory.json','inventory')]:
        (root/name).write_text(json.dumps(data[key]),encoding='utf-8')
    if data['stop'] is not None:(root/'private/external_budget_stop.json').write_text(json.dumps(data['stop']),encoding='utf-8')
    (root/'public/TASK.md').write_text(data['prompt']+'\n',encoding='utf-8')
    (root/'transcript/stderr.txt').write_text('',encoding='utf-8')


def audit(root,data):
    evidence,errors=Evidence(),[]
    result=audit_transcript(root,data['config'],data['calls'],evidence,errors)
    return result,errors,evidence


def test_native_cumulative_counters_are_not_summed_or_cached_twice(tmp_path):
    data=fixture(tmp_path);result,errors,evidence=audit(tmp_path,data)
    assert errors==[]
    assert result['usage']['total_tokens']==120 and result['native_usage_records']==2
    assert result['observed_models']==['gpt-6-luna']
    assert len(evidence.files)==11


def test_token_stop_binds_first_crossing_and_preserves_later_overshoot(tmp_path):
    data=fixture(tmp_path,mode='token');result,errors,evidence=audit(tmp_path,data)
    assert errors==[] and result['token_stop_valid']
    assert result['token_overshoot']==35 and result['final_stop']['token_overshoot']==10
    assert result['usage']['total_tokens']==300035 and len(evidence.files)==12


def test_wall_stop_before_first_usage_is_valid_but_cost_remains_unknown(tmp_path):
    data=fixture(tmp_path,mode='wall_unknown');result,errors,_=audit(tmp_path,data)
    assert result['wall_stop_valid'] and result['usage'] is None
    assert errors==['filter transcript: native token usage unavailable; cost is unknown']


def test_service_rejection_retains_observed_cost_and_is_not_resource_failure(tmp_path):
    data=fixture(tmp_path,mode='service');result,errors,_=audit(tmp_path,data)
    assert result['model_service_rejection'] and result['usage']['total_tokens']==120
    assert not result['token_stop_valid'] and not result['wall_stop_valid']
    assert any('without validated resource stop' in error for error in errors)


@pytest.mark.parametrize('mutation,match',[
    ('normalized','exact native-event projection'),('arguments','arguments/order'),
    ('response','MCP response differs'),('text','text/structured responses disagree'),
    ('foreign','non-protocol MCP'),('counter','native total differs'),
    ('decrease','cumulative token counters decreased'),('other_thread','usage belongs'),
    ('process','process metadata mismatch'),('request','sent task prompt differs'),
])
def test_detects_tampered_raw_projection_tools_and_counters(tmp_path,mutation,match):
    data=fixture(tmp_path)
    if mutation=='normalized':data['normalized'][0]['thread_id']='changed'
    elif mutation=='arguments':data['calls'][0]['arguments']={'extra':'hidden'}
    elif mutation=='response':data['calls'][0]['response']={'invented':True}
    elif mutation=='text':data['native'][6]['params']['item']['result']['content'][0]['text']='{"private":true}'
    elif mutation=='foreign':data['native'][6]['params']['item']['server']='filesystem'
    elif mutation=='counter':data['native'][8]['params']['tokenUsage']['total']['totalTokens']=999
    elif mutation=='decrease':data['native'][8]['params']['tokenUsage']['total']=native_usage(usage(90,20))
    elif mutation=='other_thread':data['native'][7]['params']['threadId']='another'
    elif mutation=='process':data['process']['usage']['total_tokens']=999
    elif mutation=='request':data['requests'][4]['params']['input'][0]['text']='Changed task.'
    save(tmp_path,data);_,errors,_=audit(tmp_path,data)
    assert any(match in error for error in errors),errors


def test_token_receipt_cannot_move_stop_to_later_notification(tmp_path):
    data=fixture(tmp_path,mode='token');data['stop']['event_sequence']=9
    save(tmp_path,data);result,errors,_=audit(tmp_path,data)
    assert not result['token_stop_valid'] and any('first observed threshold' in error for error in errors)


def test_new_pipeline_attempt_after_stop_is_rejected(tmp_path):
    data=fixture(tmp_path,mode='token')
    data['attempts']=[dict(full_evaluation_charged=True,started_utc='2026-12-07T00:00:11+00:00')]
    save(tmp_path,data);_,errors,_=audit(tmp_path,data)
    assert any('after external stop' in error for error in errors)


def test_audit_does_not_import_production_harness_or_normalizer():
    import inspect
    import tools.filter_transcript_audit as subject
    source=inspect.getsource(subject)
    assert 'from cakev' not in source and 'import cakev' not in source


@pytest.mark.parametrize('mutation',['extra_tool','hidden_resources','missing_schema','missing_ancestor','present_config'])
def test_configuration_and_full_tool_inventory_gate(tmp_path,mutation):
    data=fixture(tmp_path)
    if mutation=='extra_tool':data['inventory']['data'][0]['tools']['read_file']={'name':'read_file'}
    elif mutation=='hidden_resources':data['inventory']['data'][0]['resources']=[{'uri':'private://results'}]
    elif mutation=='missing_schema':data['inventory']['data'][0]['tools']['execute_plan']['inputSchema'].pop('required')
    elif mutation=='missing_ancestor':data['isolation']['checks']=[r for r in data['isolation']['checks'] if r['path']!='/AGENTS.md']
    elif mutation=='present_config':data['isolation']['checks'][0]['exists']=True
    save(tmp_path,data);result,errors,_=audit(tmp_path,data)
    assert errors and not (result['configuration_isolation_valid'] and result['mcp_inventory_valid'])


@pytest.mark.parametrize('structured,text_mode,valid',[
    ('null','correct',True), ('absent','correct',True),
    ('null','missing',False), ('null','mismatch',False),
    ('different','correct',False), ('empty_object','correct',False),
    ('false','correct',False), ('zero','correct',False),
    ('matching','literal_null',False), ('matching','correct',True),
])
def test_optional_structured_null_is_absent_not_a_second_response(tmp_path,structured,text_mode,valid):
    # Match the real SDK representation while keeping the native/normalized
    # projection identical, so this exercises response consistency itself.
    data=fixture(tmp_path)
    item=next(event['params']['item'] for event in data['native']
              if event.get('method')=='item/completed')
    response=data['calls'][0]['response']
    values={'null':None,'different':{'changed':True},'empty_object':{},
            'false':False,'zero':0,'matching':deepcopy(response)}
    payload=item['result']
    if structured=='absent':payload.pop('structuredContent')
    else:payload['structuredContent']=values[structured]
    if text_mode=='missing':payload['content']=[]
    elif text_mode=='mismatch':payload['content'][0]['text']='{"changed":true}'
    elif text_mode=='literal_null':payload['content'][0]['text']='null'
    normalized=next(event for event in data['normalized'] if event.get('type')=='item.completed')
    normalized['item']=dict(deepcopy(item),type='mcp_tool_call')
    save(tmp_path,data)
    result,errors,_=audit(tmp_path,data)
    assert result['transcript_valid'] is valid
    if valid:assert errors==[]
    else:
        assert errors and all(error in {
            'filter transcript: MCP response differs from durable public response',
            'filter transcript: MCP text/structured responses disagree'} for error in errors)
