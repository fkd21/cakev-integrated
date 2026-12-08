"""Synthetic CPU controller tests, not experimental outcomes."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import types

import pytest

PACKAGE='_filter_state_cpu_tests'
package=types.ModuleType(PACKAGE);package.__path__=[str(Path(__file__).parents[1]/'cakev')]
sys.modules[PACKAGE]=package
state=importlib.import_module(PACKAGE+'.filter_state')
domain=importlib.import_module(PACKAGE+'.filter_repair')


def write_run(path,condition='B_plan',task='dispatch_scatter',target='sm_89'):
    path.mkdir(parents=True,exist_ok=True)
    config=dict(profile='filter_repair',condition=condition,arm='B' if condition=='B_plan' else 'C',
        task_id=task,workload=domain.task_spec(task)['kernel'],target=target,full_evaluation_budget=5,
        max_tool_calls=24,max_source_inspections=256,max_witness_replays=512,timeout=900,token_budget=300000,
        starting_candidate=domain.starting_variant(task).to_dict())
    (path/'run.json').write_text(json.dumps(config),encoding='utf-8');return config


def diagnostic(node):
    events=[e for e in domain.source_event_provider(node.to_dict()).events if e.buffer=='Out' and e.access_kind=='write']
    pairs={}
    for i,a in enumerate(events):
        for b in events[i+1:]:
            if a.thread_id!=b.thread_id and a.relative_index==b.relative_index:
                pairs.setdefault(tuple(sorted((a.thread_id,b.thread_id))),[]).append((a,b))
    unique=next((items[0] for items in pairs.values() if len(items)==1),None)
    pair=unique or next((items[0] for items in pairs.values()),None)
    if pair is None: return dict(code='UNSUPPORTED_SYNTHETIC',message='No supported source witness supplied.')
    a,b=pair
    return dict(code='DATA_RACE',message=f'data race on Global[0x990000]: write by t{a.thread_id} at pc:1 conflicts with write by t{b.thread_id} at pc:2',
        hint='PRIVATE_HINT',hint_source='PRIVATE',source_mapping={'private':True})


class Evaluator:
    def __init__(self,accept_at=None,fail_at=None,numeric_fail=False,mutate=None,target='sm_89'):
        self.calls=[];self.accept_at=accept_at;self.fail_at=fail_at;self.numeric_fail=numeric_fail;self.mutate=mutate;self.target=target
    def __call__(self,arguments,iteration):
        self.calls.append(deepcopy(arguments))
        if iteration==self.fail_at: raise RuntimeError('synthetic failure')
        node=domain.normalize(arguments['exec_repair']);accepted=iteration==self.accept_at
        candidate=dict(kernel=domain.task_spec(node.task_id)['kernel'],schedule=dict(threads=128,vector_width=1),
            rewrites=[],exec_repair=node.to_dict(),parent=arguments['parent_candidate_id'],rationale=arguments['rationale'])
        numeric=dict(passed=not self.numeric_fail,checked=127,unwritten=0)
        verifier=None if self.numeric_fail else dict(verdict='equivalent' if accepted else 'race',passed=accepted,
            diagnostics=[] if accepted else [diagnostic(node)],log_dir='PRIVATE_PATH',elapsed_s=.01)
        row=dict(candidate_id=state.node_id(node,self.target),candidate=candidate,iteration=iteration,
            accepted=accepted,numeric=numeric,verifier=verifier,ground_truth_correct=None,
            stage='accepted' if accepted else 'numeric' if self.numeric_fail else 'verifier',
            timing=None,wall_s={'numeric':.01},verifier_gating=True)
        feedback={k:deepcopy(row[k]) for k in ('candidate_id','candidate','iteration','accepted','numeric','stage')}
        feedback.update(diagnostics=[],latency_us=None,verifier=deepcopy(verifier))
        if self.mutate:self.mutate(row,feedback)
        return row,feedback


def open_session(path,condition='B_plan',evaluator=None,task='dispatch_scatter',target='sm_89'):
    if not (path/'run.json').exists():write_run(path,condition,task,target)
    return state.FilterSession(path,{'synthetic':True},evaluator or Evaluator(target=target))


def seed(session):return session.call('execute_plan',dict(menu_revision=None,plan_id=None,rationale='Evaluate the seed.'))


def execute(session,plan):
    return session.call('execute_plan',dict(menu_revision=session.data['current_menu']['revision'],plan_id=plan['plan_id'],rationale='Test the source edit.'))


def first_plan(session,length=1):
    return next(p for p in session.data['current_menu']['selectable_plans'] if p['length']==length)


@pytest.mark.parametrize('condition',state.CONDITIONS)
def test_seed_automatically_builds_common_bounds_menu_and_two_step_charges(tmp_path,condition):
    ev=Evaluator(numeric_fail=True);s=open_session(tmp_path,condition,ev)
    response=seed(s)
    assert response['budget']['full_evaluations']==1 and response['menu']['plans']
    assert len(s.data['menus'])==1 and s.data['menus'][0]['counts']['base_distinct_endpoints']>6
    assert s.budget()['bounds_inspections']>1
    plan=first_plan(s,2);result=execute(s,plan)
    assert len(result['steps'])==2 and result['budget']['full_evaluations']==3
    assert len(ev.calls)==3 and [r['iteration'] for r in s.data['candidates']]==[0,1,2]
    assert ev.calls[2]['parent_candidate_id']==s.data['candidates'][1]['candidate_id']
    assert len(s.data['calls'][-1]['refresh_revisions'])==2
    assert len(s.data['calls'][-1]['between_prefix_reassessments'])==1
    assert len(s.data['current_menu']['all_evaluated_parents'])==3


def test_shared_base_menu_and_identical_c_text_feedback(tmp_path):
    sessions={c:open_session(tmp_path/c,c) for c in state.CONDITIONS}
    responses={c:seed(s) for c,s in sessions.items()}
    assert responses['C_text']['steps']==responses['C_filter']['steps']
    assert responses['B_plan']['steps'][0]['verifier']=={'gate':'rejected'}
    for c,s in sessions.items():
        text=json.dumps(s.call('list_candidates',{}))
        assert 'PRIVATE_HINT' not in text and 'PRIVATE_PATH' not in text
        if c=='B_plan': assert 'DATA_RACE' not in text
    paths=lambda s:[(p['plan_id'],p['candidates'],p['bounds_status']) for p in s.data['menus'][0]['paths']]
    assert paths(sessions['B_plan'])==paths(sessions['C_text'])==paths(sessions['C_filter'])
    filtered=sessions['C_filter'];m=filtered.data['current_menu']
    assert filtered.data['witnesses'] and filtered.budget()['witness_replays']>0
    assert m['counts']['witness_excluded_goal_endpoints']>0
    for p in m['selectable_plans']:
        if p['witness_status']=='persists': assert p['purpose']=='intermediate_prefix' and p['length']==1
    for c in ('B_plan','C_text'):
        assert sessions[c].data['witnesses']==[] and sessions[c].budget()['witness_replays']==0


def test_first_verified_prefix_stops_and_durable_selection_is_idempotent(tmp_path):
    ev=Evaluator(accept_at=1);s=open_session(tmp_path,evaluator=ev);seed(s)
    result=execute(s,first_plan(s,2))
    assert len(result['steps'])==1 and result['budget']['full_evaluations']==2 and result['menu'] is None
    cid=result['selection']['candidate_id']
    assert s.call('finish',{'candidate_id':cid})['outcome']=='selected'
    restored=open_session(tmp_path,evaluator=ev)
    assert restored.data['selection']['candidate_id']==cid and len(ev.calls)==2
    assert 'ground_truth_correct' not in json.dumps(result)


def test_stale_menu_and_arbitrary_edit_bypass_are_rejected_without_pipeline(tmp_path):
    ev=Evaluator();s=open_session(tmp_path,evaluator=ev);seed(s)
    old=s.data['current_menu']['revision'];p=first_plan(s);execute(s,p)
    n=len(ev.calls)
    r=s.call('execute_plan',dict(menu_revision=old,plan_id=p['plan_id'],rationale='Try old choice.'))
    assert r['error']=='current_menu_revision_required' and len(ev.calls)==n
    r=s.call('execute_plan',dict(menu_revision=s.data['current_menu']['revision'],plan_id='invented',rationale='Try arbitrary edits.'))
    assert r['error']=='selectable_plan_id_required' and len(ev.calls)==n


def test_all_parents_retained_and_canonical_endpoint_dedup(tmp_path):
    s=open_session(tmp_path,evaluator=Evaluator(numeric_fail=True));seed(s);execute(s,first_plan(s))
    m=s.data['current_menu'];evaluated={state.node_key(r['candidate']['exec_repair']) for r in s.data['candidates']}
    assert len(m['all_evaluated_parents'])==2
    assert len({state.node_key(e['candidate']) for e in m['endpoints']})==len(m['endpoints'])
    assert all(state.node_key(p['candidates'][0]) not in evaluated and state.node_key(p['candidates'][-1]) not in evaluated for p in m['paths'])
    for endpoint in m['endpoints']:
        alternatives=[p for p in m['paths'] if p['plan_id'] in endpoint['alternative_plan_ids']]
        assert endpoint['canonical_plan_id']==min(alternatives,key=lambda p:p['ordering'])['plan_id']


def test_pipeline_error_keeps_charge_and_does_not_create_parent(tmp_path):
    ev=Evaluator(fail_at=1);s=open_session(tmp_path,evaluator=ev);seed(s)
    result=execute(s,first_plan(s,2))
    assert result['error']=='tool_error' and len(ev.calls)==2 and s.budget()['full_evaluations']==2
    assert len(s.data['candidates'])==1 and s.data['attempts'][-1]['status']=='error'
    assert s.data['current_menu']['all_evaluated_parents']==[s.data['candidates'][0]['candidate_id']]
    restored=open_session(tmp_path,evaluator=ev)
    assert len(ev.calls)==2 and restored.budget()['full_evaluations']==2


def test_external_token_stop_prevents_new_pipeline_entry_and_allows_null_finish(tmp_path):
    ev=Evaluator();s=open_session(tmp_path,evaluator=ev);seed(s)
    (s.private/'external_budget_stop.json').write_text(json.dumps(dict(schema='cakev.external-budget-stop/v1',reason='token_budget_exhausted',threshold=300000,
        usage={'input_tokens':290000,'output_tokens':11000,'total_tokens':301000})))
    r=execute(s,first_plan(s))
    assert r['error']=='tool_time_or_token_budget_exhausted' and len(ev.calls)==1
    assert s.call('finish',{'candidate_id':None})['stop_reason']=='token_budget_exhausted'


def test_five_full_entries_not_menu_previews_limit_work(tmp_path):
    ev=Evaluator(numeric_fail=True);s=open_session(tmp_path,evaluator=ev);seed(s)
    for _ in range(4):execute(s,first_plan(s))
    assert len(ev.calls)==s.budget()['full_evaluations']==5 and s.budget()['source_inspections']>5
    assert s.call('finish',{'candidate_id':None})['stop_reason']=='full_evaluation_budget_exhausted'


def test_unknown_mapping_keeps_every_base_endpoint(tmp_path):
    ev=Evaluator(numeric_fail=True);s=open_session(tmp_path,'C_filter',ev);seed(s)
    m=s.data['current_menu'];assert m['counts']['remaining_goal_endpoints']==m['counts']['base_distinct_endpoints']
    assert m['counts']['witness_excluded_goal_endpoints']==0


def test_restart_rejects_config_target_change(tmp_path):
    s=open_session(tmp_path);seed(s)
    config=json.loads((tmp_path/'run.json').read_text());config['target']='sm_75'
    (tmp_path/'run.json').write_text(json.dumps(config))
    with pytest.raises(ValueError,match='checkpoint/config'):open_session(tmp_path)


def test_wall_stop_before_first_usage_preserves_unknown_and_allows_finish(tmp_path):
    s=open_session(tmp_path)
    (s.private/'external_budget_stop.json').write_text(json.dumps(dict(schema='cakev.external-budget-stop/v1',
        reason='wall_time_budget_exhausted',usage=None)))
    assert s.call('finish',{'candidate_id':None})['stop_reason']=='wall_time_budget_exhausted'
    assert s.budget()['full_evaluations']==0


def test_external_stop_arriving_during_bounds_does_not_reserve_pipeline(tmp_path,monkeypatch):
    ev=Evaluator();s=open_session(tmp_path,evaluator=ev);original=s.inspector.bounds
    def bounds(value):
        result=original(value)
        (s.private/'external_budget_stop.json').write_text(json.dumps(dict(schema='cakev.external-budget-stop/v1',
            reason='wall_time_budget_exhausted',usage=None)))
        return result
    monkeypatch.setattr(s.inspector,'bounds',bounds)
    result=seed(s)
    assert result['steps'][0]['status']=='external_or_time_stop'
    assert not ev.calls and s.budget()['full_evaluations']==0


def test_committed_result_and_pending_auto_refresh_resume_without_gpu_retry(tmp_path,monkeypatch):
    ev=Evaluator();s=open_session(tmp_path,'C_filter',ev);original=s.inspector.witnesses
    def interrupt_after_commit(value,witnesses):
        original(value,witnesses)
        raise KeyboardInterrupt('synthetic process interruption')
    monkeypatch.setattr(s.inspector,'witnesses',interrupt_after_commit)
    with pytest.raises(KeyboardInterrupt):seed(s)
    assert len(ev.calls)==1 and s.data['pending_refresh'] is not None
    restored=open_session(tmp_path,'C_filter',ev)
    assert len(ev.calls)==1 and restored.budget()['full_evaluations']==1
    assert restored.data['pending_refresh'] is None and len(restored.data['menus'])==1
    assert len(restored.data['witness_extractions'])==1
    assert restored.data['calls'][0]['status']=='interrupted'
    assert json.loads((restored.private/'checkpoint.json').read_text())['candidates']==restored.data['candidates']


def find_persistent_two_step(session):
    diag_api=importlib.import_module(PACKAGE+'.executable_diagnostics')
    for plan in session.data['current_menu']['selectable_plans']:
        if plan['length']!=2:continue
        first=domain.normalize(plan['candidates'][0])
        witness=diag_api.extract_witness(first.to_dict(),diagnostic(first),event_provider=domain.source_event_provider)
        if (witness['confidence']=='source_reconstructed' and
                diag_api.replay_witness(witness,plan['candidates'][1],event_provider=domain.source_event_provider)['status']=='persists'):
            return plan
    raise AssertionError('No suitable synthetic dependency path found')


def test_newly_observed_persistent_terminal_stops_without_spending_last_entry(tmp_path):
    class LaterDiagnostic(Evaluator):
        def __call__(self,arguments,iteration):
            self.numeric_fail=iteration<3
            return super().__call__(arguments,iteration)
    ev=LaterDiagnostic();s=open_session(tmp_path,'C_filter',ev);seed(s)
    execute(s,first_plan(s));execute(s,first_plan(s))
    assert s.budget()['full_evaluations']==3
    result=execute(s,find_persistent_two_step(s))
    assert [r['status'] for r in result['steps']]==['evaluated','filtered_terminal']
    assert len(ev.calls)==4 and s.budget()['full_evaluations']==4
    reassessment=s.data['calls'][-1]['between_prefix_reassessments'][0]
    assert reassessment['status']=='filtered_terminal' and reassessment['remaining_full_evaluations']==1


def test_persistent_second_prefix_still_executes_when_future_budget_remains(tmp_path):
    class LaterDiagnostic(Evaluator):
        def __call__(self,arguments,iteration):
            self.numeric_fail=iteration==0
            return super().__call__(arguments,iteration)
    ev=LaterDiagnostic();s=open_session(tmp_path,'C_filter',ev);seed(s)
    result=execute(s,find_persistent_two_step(s))
    assert [r['status'] for r in result['steps']]==['evaluated','evaluated']
    assert s.data['calls'][-1]['between_prefix_reassessments'][0]['status']=='continue_prefix'
    assert len(ev.calls)==3


def test_replay_cap_leaves_unknown_goals_and_does_not_spend_full_budget(tmp_path,monkeypatch):
    ev=Evaluator();s=open_session(tmp_path,'C_filter',ev)
    monkeypatch.setattr(s.inspector,'max_replays',0)
    seed(s);m=s.data['current_menu']
    assert s.data['witnesses'] and m['counts']['witness_excluded_goal_endpoints']==0
    assert m['counts']['base_distinct_endpoints']==m['counts']['remaining_goal_endpoints']
    assert all(p['witness_status']=='unknown' for p in m['selectable_plans'])
    assert s.exhausted() is None
    execute(s,first_plan(s));assert len(ev.calls)==2


def test_interrupted_preview_reservation_stays_charged_on_resume(tmp_path,monkeypatch):
    ev=Evaluator(numeric_fail=True);s=open_session(tmp_path,evaluator=ev)
    original=domain.bounds_screen;calls=0
    def fail_once(node):
        nonlocal calls
        calls+=1
        if calls==2:raise KeyboardInterrupt('interrupted during uncached source preview')
        return original(node)
    monkeypatch.setattr(domain,'bounds_screen',fail_once)
    with pytest.raises(KeyboardInterrupt):seed(s)
    assert len(ev.calls)==1 and len(s.data['inspections'])==2
    assert s.data['inspections'][1]['status']=='error'
    monkeypatch.setattr(domain,'bounds_screen',original)
    restored=open_session(tmp_path,evaluator=ev)
    assert len(ev.calls)==1 and restored.data['inspections'][1]['status']=='error'
    assert restored.data['current_menu']['resources_before']['source_inspections']==1
    assert restored.data['current_menu']['resources_after']['source_inspections']==len(restored.data['inspections'])
    assert len(restored.data['inspection_cache'])==len(restored.data['inspections'])-1


def test_interrupted_pipeline_reservation_is_not_automatically_retried(tmp_path):
    class Interrupted(Evaluator):
        def __call__(self,arguments,iteration):
            self.calls.append(deepcopy(arguments));raise KeyboardInterrupt('synthetic Pipeline interruption')
    ev=Interrupted();s=open_session(tmp_path,evaluator=ev)
    with pytest.raises(KeyboardInterrupt):seed(s)
    assert s.budget()['full_evaluations']==1
    restored=open_session(tmp_path,evaluator=ev)
    assert len(ev.calls)==1 and restored.budget()['full_evaluations']==1 and not restored.data['candidates']
