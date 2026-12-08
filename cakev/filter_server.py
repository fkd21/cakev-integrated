"""Four common MCP tools for automatic bounds-preview and witness-filter arms."""
from __future__ import annotations
import json
from pathlib import Path
import sys

from mcp.server import MCPServer
from .agent_api import Candidate
from .contracts import ScheduleParams
from . import filter_repair as domain
from .filter_state import FilterSession
from .experiment import small_contract, real_verifier
from .pipeline import Pipeline


COMMON = (
    'Repair the supplied kernel by selecting from the automatically refreshed plan menu. '
    'First execute_plan(menu_revision=null, plan_id=null, rationale=...) evaluates the prescribed seed. '
    'Then execute_plan supplies the current integer menu revision and a listed plan_id. '
    'Every actual one-parameter prefix receives a separate real Pipeline evaluation; plans have at most two prefixes. '
    'All fully evaluated candidates remain available as parents. Menus deterministically deduplicate endpoints '
    'over all evaluated parents, preferring a bounds-checked path, then the shortest path, the earliest parent '
    'evaluation, and field/value order. Previously evaluated endpoints and detours through an evaluated '
    'first prefix are omitted because the evaluated node is already an available parent. '
    'The common source-bounds preview runs automatically after each failed evaluation; no planning-tool discovery '
    'is required. A preview is never an evaluated parent or a proof of correctness. '
    'The primary budget is five full Pipeline entries including the seed; compiler/runtime errors also consume '
    'an entry. Shared bounds rejection consumes source work but no full entry. There are also 24 tool calls, '
    '256 source inspections, 512 individual witness replays and 900 seconds. Each uncached candidate bounds '
    'inspection, candidate/known-witness-set inspection, or witness extraction costs one source inspection. '
    'Individual replays are additionally counted. Cache hits are recorded without a new semantic-inspection charge. '
    'The launcher monitors cumulative input plus output tokens, with cached input included once, against a '
    '300000-token threshold at usage updates; an observed crossing stops further entries and reports overshoot. '
    'Unknown or unavailable evidence does not establish failure. A first numeric-pass/verifier-equivalent '
    'evaluation automatically selects and stops; cleared source evidence alone never accepts a candidate. '
    'A successful first prefix stops before the second. Bounds rejection, execution error, or resource stop ends '
    'the current plan. Keep rationale to 1--240 characters. finish(candidate_id) acknowledges a selected repair; '
    'finish(null) requires an exhausted resource or no admissible remaining plan. Do not abandon early. '
    'No latency optimization follows repair.'
)


def task_spec(config):
    instructions=COMMON
    if config['condition']=='B_plan':
        instructions+=' Verifier feedback gives only gate passed/rejected; numeric, compiler and bounds feedback is shared.'
    else:
        instructions+=' Verifier feedback includes the actual verdict and raw diagnostic text, identical in C_text and C_filter.'
    if config['condition']=='C_filter':
        instructions+=(
            ' After every failed evaluation, supported unique source witnesses are retained automatically and '
            'replayed against every base-menu endpoint. Endpoints with a persisting witness are removed as repair '
            'goals, while their one-step intermediate prefixes remain selectable when at least two full entries '
            'remain. Unknown/ambiguous checks remain selectable. This filtering also refreshes between two '
            'committed prefixes: if the next endpoint now has a persisting witness with only one full entry '
            'remaining, the plan stops as filtered_terminal without spending that entry; with more budget it '
            'may continue as an intermediate prefix. This is source evidence about known faults, not equivalence.')
    return dict(profile='filter_repair',condition=config['condition'],target=config['target'],
        task=domain.public_task(config['task_id']),starting_candidate=config['starting_candidate'],
        limits=dict(full_evaluations=5,tool_calls=24,source_inspections=256,witness_replays=512,
                    timeout_s=900,observed_token_threshold=300000),instructions=instructions)


def create_server(run_dir):
    run_dir=Path(run_dir).resolve();config=json.loads((run_dir/'run.json').read_text(encoding='utf-8'))
    contract=small_contract(config['workload'])
    pipeline=Pipeline(contract,config['arm'],real_verifier(),target=config['target'],
                      out_dir=run_dir/'private/build',verify_timeout_s=120,time_accepted=False)
    def evaluate(arguments,iteration):
        candidate=Candidate(contract.kernel,ScheduleParams(128,1),(),parent=arguments['parent_candidate_id'],
            rationale=arguments['rationale'],exec_repair=domain.normalize(arguments['exec_repair']))
        record=pipeline.evaluate(candidate,iteration)
        return record.to_dict(),pipeline.feedback_for_agent(record).to_dict()
    session=FilterSession(run_dir,task_spec(config),evaluate)
    server=MCPServer('cakev',instructions='Read describe_task, evaluate the seed, then select automatically generated menu plans.')

    @server.tool()
    def describe_task()->dict:
        """Read source, automatic-menu semantics and resource limits."""
        return session.call('describe_task',{})

    @server.tool()
    def execute_plan(menu_revision:int|None,plan_id:str|None,rationale:str)->dict:
        """Evaluate the seed or a listed one/two-step plan with actual prefix charges."""
        return session.call('execute_plan',dict(menu_revision=menu_revision,plan_id=plan_id,rationale=rationale))

    @server.tool()
    def list_candidates()->dict:
        """Read actual feedback, retained parents and the already-generated menu."""
        return session.call('list_candidates',{})

    @server.tool()
    def finish(candidate_id:str|None)->dict:
        """Acknowledge selected repair or an exhausted-budget outcome."""
        return session.call('finish',dict(candidate_id=candidate_id))

    return server


if __name__=='__main__': create_server(sys.argv[1]).run()
