"""Dependency-free four-tool adapter tests; no GPU or installed MCP claims."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import types
import pytest

from test_filter_state import state,domain,write_run,diagnostic


class FakeServer:
    def __init__(self,name,instructions):self.tools={}
    def tool(self):
        def register(function):self.tools[function.__name__]=function;return function
        return register


class Schedule:
    def __init__(self,threads,vector_width):self.threads=threads;self.vector_width=vector_width


class Candidate:
    def __init__(self,kernel,schedule,rewrites,*,parent,rationale,exec_repair):
        self.node=exec_repair
        self.data=dict(kernel=kernel,schedule=dict(threads=schedule.threads,vector_width=schedule.vector_width),
            rewrites=list(rewrites),parent=parent,rationale=rationale,exec_repair=exec_repair.to_dict())


def scope_for(evaluated):
    class Pipeline:
        def __init__(self,contract,arm,verifier,**kwargs):
            self.target=kwargs['target'];assert self.target in ('sm_75','sm_89')
            assert kwargs['time_accepted'] is False and kwargs['verify_timeout_s']==120
            assert contract.kernel=='f32_add' and arm in ('B','C')
        def evaluate(self,candidate,iteration):
            assert isinstance(candidate.node,domain.FilterRepairParams)
            evaluated.append(candidate.data)
            row=dict(candidate_id=state.node_id(candidate.node,self.target),candidate=candidate.data,iteration=iteration,
                accepted=False,numeric={'passed':True},verifier=dict(verdict='race',passed=False,diagnostics=[diagnostic(candidate.node)]),
                stage='verifier',timing=None,wall_s={},verifier_gating=True)
            feedback={k:deepcopy(row[k]) for k in ('candidate_id','candidate','iteration','accepted','numeric','verifier','stage')}
            feedback.update(diagnostics=[],latency_us=None)
            return types.SimpleNamespace(to_dict=lambda:row,feedback=feedback)
        def feedback_for_agent(self,record):return types.SimpleNamespace(to_dict=lambda:record.feedback)
    path=Path(__file__).parents[1]/'cakev/filter_server.py'
    tree=ast.parse(path.read_text());body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))]
    scope=dict(__name__='filter_boundary_test',Path=Path,json=json,domain=domain,FilterSession=state.FilterSession,
        Candidate=Candidate,ScheduleParams=Schedule,Pipeline=Pipeline,MCPServer=FakeServer,
        real_verifier=lambda:None,small_contract=lambda workload:types.SimpleNamespace(kernel=workload))
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(path),'exec'),scope)
    return scope


@pytest.mark.parametrize('target',['sm_75','sm_89'])
def test_four_common_tools_target_and_real_callback_arguments(tmp_path,target):
    write_run(tmp_path,target=target);evaluated=[];scope=scope_for(evaluated)
    server=scope['create_server'](tmp_path)
    expected=dict(describe_task=[],execute_plan=['menu_revision','plan_id','rationale'],list_candidates=[],finish=['candidate_id'])
    assert set(server.tools)==set(expected)
    for name,arguments in expected.items():assert list(inspect.signature(server.tools[name]).parameters)==arguments
    task=server.tools['describe_task']();assert task['target']==target
    assert task['limits']['full_evaluations']==5 and task['limits']['source_inspections']==256
    result=server.tools['execute_plan'](None,None,'Evaluate the prescribed seed.')
    assert result['menu']['plans'] and len(evaluated)==1
    assert evaluated[0]['exec_repair']==domain.starting_variant('dispatch_scatter').to_dict()
    assert evaluated[0]['schedule']==dict(threads=128,vector_width=1)


def test_shared_source_budget_and_c_text_prefix_contract():
    scope=scope_for([]);tasks=[]
    for condition in state.CONDITIONS:
        tasks.append(scope['task_spec'](dict(condition=condition,target='sm_75',task_id='dispatch_scatter',
            starting_candidate=domain.starting_variant('dispatch_scatter').to_dict())))
    assert all(t['task']==tasks[0]['task'] and t['limits']==tasks[0]['limits'] for t in tasks)
    assert tasks[2]['instructions'].startswith(tasks[1]['instructions'])
    assert 'automatically' in tasks[0]['instructions'] and 'filtered_terminal' in tasks[2]['instructions']
