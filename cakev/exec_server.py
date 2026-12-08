"""Same five MCP tools for B, C_text and C_exec, with real GPU evaluation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from mcp.server import MCPServer
from .agent_api import Candidate
from .contracts import ScheduleParams
from . import exec_repair as domain
from .exec_state import ExecSession
from .experiment import small_contract, real_verifier
from .pipeline import Pipeline


COMMON = (
    'Repair the supplied source using only the allowed parameter edits. First call execute_plan with '
    'parent_candidate_id=null, edits=[], and a concise rationale to evaluate the exact prescribed seed. '
    'After that, each execute_plan supplies a fully evaluated parent and one or two edits, each with '
    'exact fields {field,value}. Each step changes one parameter and consumes a separate attempt '
    'before bounds screening. A second step executes only after the first is fully evaluated; '
    'it may intentionally remain incorrect as an intermediate repair. Blocking or execution error '
    'stops the sequence; the first numeric-pass/verifier-equivalent result automatically selects and '
    'stops. There are five charged attempts including the seed, 24 tool calls, 64 source inspections, '
    '128 individual witness replays, and 900 seconds. A bounds candidate inspection or a candidate '
    'inspection against the known witness set each costs one source inspection; individual replays '
    'are counted separately. Actual source-witness extraction also costs an inspection. Cache hits '
    'reuse results without new inspection charges. A fully evaluated candidate is cached; a blocked '
    'edge is cached only for that parent, and a different-parent retry costs another attempt. '
    'All groups may call plan_candidates for the same budgeted one/two-step source planner. It checks '
    'only public source bounds and any executable evidence available to the condition. Plan previews '
    'are hypotheses, never evaluated parents. You may instead submit legal edits directly; missing '
    'inspection information is not evidence of failure. A screen rejects newly introduced out-of-bounds '
    'events relative to the parent, not all remaining faults. The seed bypasses blocking. Clearing a '
    'known witness does not prove equivalence. Keep rationale to 1--240 characters. Acknowledge a '
    'selected repair with finish(candidate_id). Without a repair, finish(null) requires a resource '
    'cap to be exhausted. Do not abandon a session early. No latency optimization follows repair.'
)


def task_spec(config):
    condition = config['condition']
    instructions = COMMON
    if condition == 'B':
        instructions += ' Verifier feedback is gate passed/rejected only; rejection does not measure partial progress.'
    else:
        instructions += ' Verifier feedback includes actual verdict and diagnostic text. Numeric/compiler/bounds evidence is shared.'
    if condition == 'C_exec':
        instructions += (
            ' A unique supported source witness is retained automatically. Planner repair goals exclude '
            'endpoints where that witness is actually replayed and persists; intermediate-prefix plans '
            'remain selectable when budget remains. Unknown or ambiguous mapping never excludes a goal. '
            'Choose a short sequence that respects dependent edits; do not infer total correctness from '
            'clearing one witness. plan_candidates applies the accumulated executable evidence.')
    return dict(profile='exec_repair', condition=condition, target=config['target'], task=domain.public_task(config['task_id']),
        starting_candidate=config['starting_candidate'],
        limits=dict(candidate_attempts=5, tool_calls=24, source_inspections=64, witness_replays=128, timeout_s=900),
        instructions=instructions)


def create_server(run_dir):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir/'run.json').read_text(encoding='utf-8'))
    contract = small_contract(config['workload'])
    pipeline = Pipeline(contract, config['arm'], real_verifier(), target=config['target'],
                        out_dir=run_dir/'private/build', verify_timeout_s=120, time_accepted=False)

    def evaluate(arguments, iteration):
        candidate = Candidate(contract.kernel, ScheduleParams(128, 1), (),
            parent=arguments['parent_candidate_id'], rationale=arguments['rationale'],
            exec_repair=domain.normalize(arguments['exec_repair']))
        record = pipeline.evaluate(candidate, iteration)
        return record.to_dict(), pipeline.feedback_for_agent(record).to_dict()

    session = ExecSession(run_dir, task_spec(config), evaluate)
    server = MCPServer('cakev', instructions='Read describe_task for source, exact edit schema, budgets and stopping rule.')

    @server.tool()
    def describe_task() -> dict:
        """Read the source task, three-condition feedback and shared two-step rules."""
        return session.call('describe_task', {})

    @server.tool()
    def plan_candidates(parent_candidate_id: str) -> dict:
        """Inspect shared one/two-edit plans; every semantic inspection is charged."""
        return session.call('plan_candidates', dict(parent_candidate_id=parent_candidate_id))

    @server.tool()
    def execute_plan(parent_candidate_id: str | None, edits: list[dict], rationale: str) -> dict:
        """Execute the seed or at most two edits, charging and validating each step."""
        return session.call('execute_plan', dict(parent_candidate_id=parent_candidate_id, edits=edits, rationale=rationale))

    @server.tool()
    def list_candidates() -> dict:
        """Read actual public attempt feedback and available executable witnesses."""
        return session.call('list_candidates', {})

    @server.tool()
    def finish(candidate_id: str | None) -> dict:
        """Acknowledge first verified repair, or exhausted-budget non-repair."""
        return session.call('finish', dict(candidate_id=candidate_id))

    return server


if __name__ == '__main__':
    create_server(sys.argv[1]).run()
