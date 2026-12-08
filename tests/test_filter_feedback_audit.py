"""Independent audit against real synthetic controller ledgers; no GPU outcomes."""
from copy import deepcopy
from datetime import datetime,timezone
import json
import pytest
from test_filter_state import open_session,Evaluator,seed,execute,first_plan,state
from tools.filter_feedback_audit import audit_state,expected_task


def audit(session,data=None,stop=None):
    data=deepcopy(data or session.data);errors=[]
    result=audit_state(session.config,data['candidates'],data['attempts'],data['calls'],data,errors,external_stop=stop)
    return errors,result


def complete(path,condition='C_filter',target='sm_89'):
    session=open_session(path,condition,Evaluator(accept_at=2,target=target),target=target)
    session.task=expected_task(session.config)
    session.call('describe_task',{})
    seed(session);execute(session,first_plan(session,2))
    session.call('list_candidates',{})
    session.call('finish',{'candidate_id':session.data['selection']['candidate_id']})
    return session


@pytest.mark.parametrize('condition',state.CONDITIONS)
@pytest.mark.parametrize('target',['sm_75','sm_89'])
def test_actual_controller_menu_feedback_and_primary_charges(tmp_path,condition,target):
    session=complete(tmp_path,condition,target)
    errors,result=audit(session)
    assert not errors,errors
    assert len(session.data['candidates'])==3
    assert result['behavior']['two_step_calls']==1
    assert result['resources']['witness_replays']>0 if condition=='C_filter' else result['resources']['witness_replays']==0


@pytest.mark.parametrize('tamper',['menu_endpoint','menu_path','public_feedback','full_charge','raw_numeric','inspection_result','selection','parent','task_source','public_count'])
def test_tampered_checkpoint_or_response_rejected(tmp_path,tamper):
    session=complete(tmp_path);data=deepcopy(session.data)
    if tamper=='menu_endpoint':data['menus'][0]['endpoints'][0]['repair_goal_eligible']=not data['menus'][0]['endpoints'][0]['repair_goal_eligible']
    elif tamper=='menu_path':data['menus'][0]['paths'][0]['parent_candidate_id']='unobserved'
    elif tamper=='public_feedback':data['calls'][1]['response']['steps'][0]['verifier']['diagnostics'][0]['hint']='invented hint'
    elif tamper=='full_charge':data['attempts'][1]['full_evaluation_charged']=False
    elif tamper=='raw_numeric':data['candidates'][-1]['numeric']['passed']=False
    elif tamper=='inspection_result':data['inspections'][0]['result']['status']='unsafe'
    elif tamper=='selection':data['selection']['candidate_id']=data['candidates'][0]['candidate_id']
    elif tamper=='parent':data['attempts'][1]['parent_candidate_id']=data['candidates'][-1]['candidate_id']
    elif tamper=='task_source':data['calls'][0]['response']['task']['source_template']+='\nOut[0]=0;'
    elif tamper=='public_count':data['calls'][1]['response']['menu']['counts']['remaining_goal_endpoints']+=1
    try:errors,_=audit(session,data)
    except (ValueError,KeyError,IndexError):return
    assert errors


def test_stale_menu_and_tool_exhaustion_are_normal_rejections(tmp_path):
    session=open_session(tmp_path,'B_plan',Evaluator(numeric_fail=True))
    seed(session)
    response=session.call('execute_plan',dict(menu_revision=0,plan_id='bad',rationale='Stale menu.'))
    assert response['error']=='current_menu_revision_required'
    for _ in range(23):session.call('list_candidates',{})
    session.call('finish',{'candidate_id':None})
    errors,result=audit(session)
    assert not errors,errors
    assert result['exhaustion_valid']
    assert len(session.data['calls'])==26 and sum(c['budget_charged'] for c in session.data['calls'])==24


def token_receipt(session):
    receipt=dict(schema='cakev.external-budget-stop/v1',reason='token_budget_exhausted',observed_utc=datetime.now(timezone.utc).isoformat(),threshold=300000,
        usage=dict(input_tokens=299000,output_tokens=1001,total_tokens=300001))
    (session.private/'external_budget_stop.json').write_text(json.dumps(receipt))
    return receipt


def test_clean_external_stop_preserves_completed_ledger_without_synthetic_finish(tmp_path):
    session=open_session(tmp_path,'C_filter');seed(session)
    stop=token_receipt(session)
    errors,result=audit(session,stop=stop)
    assert not errors,errors
    assert session.data['selection'] is None
    assert len(session.data['attempts'])==1
    session.call('list_candidates',{})
    session.call('finish',{'candidate_id':None})
    errors,result=audit(session,stop=stop)
    assert not errors,errors
    assert result['exhaustion_valid']


def test_boundary_after_pipeline_before_refresh_uses_unknown_not_fake_checks(tmp_path):
    session=None;stop=None
    ev=Evaluator()
    def evaluate(args,iteration):
        nonlocal stop
        result=ev(args,iteration)
        stop=token_receipt(session)
        return result
    session=open_session(tmp_path,'C_filter',evaluate)
    seed(session)
    errors,_=audit(session,stop=stop)
    assert not errors,errors
    assert session.data['menus'][0]['unchecked_plan_ids']
    assert len(session.data['candidates'])==1


def test_inflight_pipeline_error_is_not_clean_censoring(tmp_path):
    session=open_session(tmp_path,'B_plan',Evaluator(fail_at=0));seed(session)
    try:errors,_=audit(session)
    except (ValueError,KeyError,IndexError):return
    assert errors
