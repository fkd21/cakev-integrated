"""MCP adapter for the diverse repair controller; positional argument: RUN_DIR."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from mcp.server import MCPServer
from .agent_api import Candidate
from .contracts import ScheduleParams
from .diverse_repair import normalize, public_task, task_spec as domain_task_spec
from .diverse_feedback import MAPPING_POLICY
from .diverse_state import DiverseSession
from .experiment import small_contract, real_verifier
from .pipeline import Pipeline


COMMON_INSTRUCTIONS = (
    "Submit starting_candidate.diverse_repair exactly first, with parent_candidate_id=null. "
    "Every subsequent candidate changes one allowed parameter from any previously fully evaluated parent. "
    "Preserve the source template, operation, shape and fixed schedule. Each new selected node consumes "
    "one of five distinct attempts BEFORE a common bounds-only screen. The screen rejects only new "
    "definite out-of-bounds accesses relative to its evaluated parent; passing does not prove correctness "
    "or race freedom. The seed records its screen but always reaches the real pipeline. A screen-blocked "
    "node cannot be a parent. A node's first attempt result is fixed for this session, including blocking: "
    "resubmitting through a different legal parent returns the original result without another screen "
    "or attempt charge. Every tool call consumes the common tool budget while it is available. "
    "Stop on the first numeric-pass and verifier-equivalent candidate: the server automatically commits "
    "that selection and prohibits further submissions. finish(candidate_id) acknowledges it idempotently. "
    "Without success, finish(null) is valid only after the attempt, charged-tool or time cap is exhausted; "
    "finish remains available after exhaustion. There is no latency optimization objective. "
    "Keep rationale to 1--240 characters. Unsupported, timeout and errors are not verified repairs."
)
V2_INSTRUCTIONS = (
    " The compact state_delta identifies the latest observation and revision. Observations apply only "
    "to their own candidate; a changed result does not resolve historical witnesses. Before each non-seed "
    "submission acknowledge EXACTLY the latest observation and selected evaluated parent's observation "
    "(deduplicated), copying their IDs and statuses, with the current revision. Select continue, backtrack, "
    "or switch and explain in 1--240 characters. A review checks references, not the truth of reasoning. "
    "Queue updates are optional: save a concrete alternative only when useful, not two options every time. "
    "A queued plan retains an evaluated parent, parameters, a 1--240 character hypothesis and public "
    "evidence IDs. At most eight plans may remain pending. Plans are never evaluated parents and receive "
    "no semantic checks before selection. Select an existing pending plan with plan_id and matching "
    "parameters/parent, or submit a fresh plan directly. Plan status attempted means selected for a "
    "charged or cached attempt, not necessarily GPU execution. Seed planning fields must all be null. "
    "Use list_candidates for full public history and queue when needed."
)


def task_spec(config):
    spec = domain_task_spec(config["task_id"])
    verifier = {"gate": "passed | rejected"}
    if config["arm"] == "C":
        verifier.update(verdict="actual verifier verdict", diagnostics="actual diagnostics with conservative/unmapped source_mapping",
                        mapping_policy=MAPPING_POLICY)
    task = dict(kernel=spec["kernel"], task_id=config["task_id"], shape=127,
        threads=[128], vector_width=[1], rewrites=[], diverse_domain=public_task(config["task_id"]),
        starting_candidate=config["starting_candidate"],
        limits=dict(candidate_attempts=5, charged_tool_calls=24, timeout_s=900, pending_plans=8 if config["loop"] == "v2" else 0),
        feedback_schema=dict(verifier=verifier, numeric="actual GPU numeric report or null",
            precheck="common selected-only bounds observations; never proof of correctness",
            observation="immutable {observation_id,candidate_id,attempt_index,status}"), instructions=COMMON_INSTRUCTIONS)
    if config["loop"] == "v2":
        task["instructions"] += V2_INSTRUCTIONS
        task["review_schema"] = dict(state_revision="current integer revision",
            acknowledged=[{"observation_id": "latest or parent ID; exact set, deduplicate", "observed_status": "copy its exact status"}],
            decision="continue | backtrack | switch", reason="nonempty string <=240 characters")
        task["queue_updates_schema"] = dict(add=[dict(parent_candidate_id="fully evaluated ID",
            diverse_repair="complete task_id/params object", hypothesis="nonempty string <=240 characters",
            evidence_refs=["existing public observation IDs; nonempty unique list"])], discard=["unselected pending plan IDs"])
        task["plan_id_schema"] = "null for direct submission, or existing pending plan ID matching parent and parameters"
    return task


def create_server(run_dir):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    spec = domain_task_spec(config["task_id"])
    contract = small_contract(spec["kernel"])
    pipeline = Pipeline(contract, config["arm"], real_verifier(), target=config["target"],
                        out_dir=run_dir / "private/build", verify_timeout_s=120, time_accepted=False)

    def evaluate(arguments, iteration):
        candidate = Candidate(contract.kernel, ScheduleParams(128, 1), (),
                              parent=arguments.get("parent_candidate_id"), rationale=arguments["rationale"],
                              diverse_repair=normalize(arguments["diverse_repair"]))
        record = pipeline.evaluate(candidate, iteration)
        return record.to_dict(), pipeline.feedback_for_agent(record).to_dict()

    session = DiverseSession(run_dir, task_spec(config), evaluate)
    server = MCPServer("cakev", instructions="Use describe_task first for exact schemas, source, budgets and stopping rules.")

    @server.tool()
    def describe_task() -> dict:
        """Read the visible task, common screen, feedback policy and exact schemas."""
        return session.call("describe_task", {})

    if config["loop"] == "v2":
        @server.tool()
        def submit_candidate(diverse_repair: dict, parent_candidate_id: str | None, rationale: str,
                             plan_id: str | None = None, queue_updates: dict | None = None,
                             review: dict | None = None) -> dict:
            """Screen and evaluate only the selected node; optional persistent alternatives are hypotheses."""
            return session.call("submit_candidate", dict(diverse_repair=diverse_repair,
                parent_candidate_id=parent_candidate_id, rationale=rationale,
                plan_id=plan_id, queue_updates=queue_updates, review=review))
    else:
        @server.tool()
        def submit_candidate(diverse_repair: dict, parent_candidate_id: str | None, rationale: str) -> dict:
            """Screen and evaluate a single proposed node, stopping automatically at the first repair."""
            return session.call("submit_candidate", dict(diverse_repair=diverse_repair,
                parent_candidate_id=parent_candidate_id, rationale=rationale))

    @server.tool()
    def list_candidates() -> dict:
        """Read all attempted/evaluated public feedback and, for v2, the plan queue."""
        return session.call("list_candidates", {})

    @server.tool()
    def finish(candidate_id: str | None) -> dict:
        """Acknowledge automatic success, or record no repair after any budget is exhausted."""
        return session.call("finish", {"candidate_id": candidate_id})

    return server


if __name__ == "__main__":
    create_server(sys.argv[1]).run()
