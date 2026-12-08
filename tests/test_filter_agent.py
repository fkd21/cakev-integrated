"""Native usage accounting/stop behavior without model or GPU requests."""
import io
import importlib
import json
from pathlib import Path
import sys
import types

import pytest

PACKAGE = '_filter_agent_cpu_tests'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).parents[1] / 'cakev')]
sys.modules[PACKAGE] = package
module = importlib.import_module(PACKAGE + '.filter_agent')


def test_tokens_include_cached_input_and_do_not_double_count_reasoning():
    usage = module.usage_fields(dict(inputTokens=100, cachedInputTokens=80,
        outputTokens=20, reasoningOutputTokens=10))
    assert usage['total_tokens'] == 120
    assert usage['reasoning_output_tokens'] == 10
    with pytest.raises(ValueError):
        module.usage_fields(dict(inputTokens=5,cachedInputTokens=6,outputTokens=1))
    with pytest.raises(ValueError):
        module.usage_fields(dict(inputTokens=None,cachedInputTokens=0,outputTokens=1))


def test_unexpected_tool_preserved_for_audit():
    assert module.normalized_item({'type':'commandExecution','command':'x'})['type']=='commandExecution'
    assert module.normalized_item({'type':'userMessage'}) is None
    assert module.normalized_item({'type':'mcpToolCall','tool':'execute_plan'})['type']=='mcp_tool_call'


@pytest.mark.parametrize('used,stop',[(120,False),(300020,True)])
def test_native_usage_stream_drives_common_stop(tmp_path, monkeypatch, used, stop):
    (tmp_path/'private').mkdir()
    (tmp_path/'public').mkdir()
    total=dict(inputTokens=used-20,cachedInputTokens=50,outputTokens=20,reasoningOutputTokens=7)
    events=[{'id':0,'result':{}}, {'id':1,'result':{'thread':{'id':'t'},'model':'gpt-6-luna'}},
        {'id':3,'result':{'data':[{'name':'cakev','tools':{name:{'name':name,'inputSchema':{}}
            for name in module.EXPECTED_TOOLS},'resources':[],'resourceTemplates':[]}]}},
        {'id':2,'result':{'turn':{'id':'u'}}},
        {'method':'thread/tokenUsage/updated','params':{'threadId':'t','turnId':'u',
            'tokenUsage':{'total':total,'last':total}}},
        {'method':'turn/completed','params':{'turn':{'id':'u','status':'interrupted' if stop else 'completed'}}}]
    fake=type('FakeProcess',(),{})()
    fake.pid=912345
    fake.stdin=io.BytesIO()
    fake.stdout=io.BytesIO(b''.join((json.dumps(x)+'\n').encode() for x in events))
    fake.poll=lambda: 0
    fake.wait=lambda **kw: 0
    fake.kill=lambda: None
    monkeypatch.setattr(module,'appserver_command',lambda *a:['codex','app-server'])
    monkeypatch.setattr(module,'configuration_isolation',lambda *a:None)
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**kw:fake)
    if hasattr(module.os,'killpg'):
        monkeypatch.setattr(module.os,'killpg',lambda *a:None)
    result=module.run_agent(tmp_path,'gpt-6-luna','synthetic',timeout=10)
    assert result['usage']['total_tokens']==used
    assert result['token_budget_exhausted'] is stop
    assert result['token_overshoot']==max(used-300000,0)
    assert (tmp_path/'private/external_budget_stop.json').exists() is stop
    requests=[json.loads(x) for x in fake.stdin.getvalue().decode().splitlines()]
    assert any(x.get('method')=='turn/interrupt' for x in requests) is stop
    normalized=[json.loads(x) for x in (tmp_path/'transcript/agent.jsonl').read_text().splitlines()]
    assert normalized[-1]['usage']['total_tokens']==used


def test_unrelated_mcp_inventory_is_rejected():
    with pytest.raises(ValueError):
        module.validate_inventory({'data':[{'name':'unrelated','tools':{}}]})


def test_new_transport_keeps_historical_identity():
    pytest.importorskip('cake_ir', reason='real compiler transport integration is checked in the GPU environment')
    from cakev.agent_api import Candidate
    from cakev.contracts import ScheduleParams
    from cakev import exec_repair,filter_repair
    for domain in (exec_repair,filter_repair):
        for task in domain.TASKS:
            node=domain.starting_variant(task)
            candidate=Candidate(domain.task_spec(task)['kernel'],ScheduleParams(128,1),(),exec_repair=node)
            assert Candidate.from_dict(candidate.to_dict()).id('sm_75')==candidate.id('sm_75')
            assert candidate.exec_repair.to_dict()==node.to_dict()
