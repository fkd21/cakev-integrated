"""Four-tool transport fixture: synthetic values only, never a repair trial.

This module imports no kernel, domain, compiler, torch, verifier or oracle.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading


def now():return datetime.now(timezone.utc).isoformat()


class SmokeState:
    def __init__(self,run_dir):
        self.folder=Path(run_dir).resolve()/'private';self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'smoke_state.json'
        self.data=json.loads(self.path.read_text()) if self.path.exists() else dict(
            schema='cakev.filter-transport-smoke-state/v1',synthetic=True,stage=0,calls=[],completed=False,
            actual_gpu_evaluations=0,repair_trial_sessions=0)
        self.lock=threading.RLock()

    def call(self,name,arguments):
        with self.lock:
            if name=='describe_task':
                response=dict(profile='filter_transport_smoke',synthetic=True,
                    instruction='Evaluate the synthetic seed with null revision/plan; execute the returned smoke-next plan; then finish(smoke-result). No kernel or repair task is present.',
                    actual_gpu_evaluations=0,repair_trial_sessions=0)
            elif name=='list_candidates':response=dict(stage=self.data['stage'],synthetic=True)
            elif name=='execute_plan':
                if not isinstance(arguments.get('rationale'),str) or not arguments['rationale'].strip():
                    response=dict(error='nonempty_rationale_required')
                elif self.data['stage']==0 and arguments.get('menu_revision') is None and arguments.get('plan_id') is None:
                    self.data['stage']=1
                    response=dict(synthetic=True,steps=[dict(candidate_id='smoke-seed',status='synthetic_seed',accepted=False)],
                        menu=dict(revision=1,plans=[dict(plan_id='smoke-next',purpose='synthetic_transport_step')]))
                elif self.data['stage']==1 and type(arguments.get('menu_revision')) is int and arguments['menu_revision']==1 and arguments.get('plan_id')=='smoke-next':
                    self.data['stage']=2
                    response=dict(synthetic=True,steps=[dict(candidate_id='smoke-result',status='synthetic_result',accepted=True)],
                        selection=dict(candidate_id='smoke-result',completed=True),menu=None)
                else:response=dict(error='incorrect_synthetic_sequence',synthetic=True)
            elif name=='finish':
                if self.data['stage']==2 and arguments.get('candidate_id')=='smoke-result':
                    self.data['completed']=True
                    response=dict(synthetic=True,candidate_id='smoke-result',completed=True,
                        actual_gpu_evaluations=0,repair_trial_sessions=0)
                else:response=dict(error='synthetic_result_required')
            else:response=dict(error='unknown_tool')
            self.data['calls'].append(dict(sequence=len(self.data['calls']),name=name,arguments=arguments,
                response=response,finished_utc=now()))
            temporary=self.path.with_suffix('.tmp');temporary.write_text(json.dumps(self.data,indent=2)+'\n',encoding='utf-8')
            temporary.replace(self.path)
            (self.folder/'smoke_calls.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.data['calls']),encoding='utf-8')
            return response


def create_server(run_dir):
    from mcp.server import MCPServer
    state=SmokeState(run_dir)
    server=MCPServer('cakev',instructions='Technical transport smoke only. Follow describe_task; no actual GPU or repair task exists.')

    @server.tool()
    def describe_task()->dict:
        """Read the synthetic transport-only sequence."""
        return state.call('describe_task',{})

    @server.tool()
    def execute_plan(menu_revision:int|None,plan_id:str|None,rationale:str)->dict:
        """Advance one of two synthetic states; no Pipeline evaluation occurs."""
        return state.call('execute_plan',dict(menu_revision=menu_revision,plan_id=plan_id,rationale=rationale))

    @server.tool()
    def list_candidates()->dict:
        """Read the synthetic state, without task source or kernel candidates."""
        return state.call('list_candidates',{})

    @server.tool()
    def finish(candidate_id:str|None)->dict:
        """Acknowledge the synthetic result; this is not a repair result."""
        return state.call('finish',dict(candidate_id=candidate_id))

    return server


if __name__=='__main__':create_server(sys.argv[1]).run()
