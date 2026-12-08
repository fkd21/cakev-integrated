"""Four-condition MCP server using real compiler, numerical tests, and Volta."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.server import MCPServer
from .agent_api import Candidate
from .contracts import ScheduleParams
from .experiment import small_contract, real_verifier
from .hard_repair import HardRepairParams, public_domain
from .loop_state import LoopSession, records_for_summary
from .pipeline import Pipeline, summarize, Config


COMMON_INSTRUCTIONS = (
    "Preserve the three-store template and fixed schedule. Submit starting_candidate.hard_repair "
    "with parent_candidate_id=null first; it counts toward the budget. Every later submission names "
    "a previously evaluated parent and changes exactly one parameter. Branching from any evaluated "
    "parent is allowed. A repeated code node reached through a legal edit reuses its earlier feedback "
    "without a new candidate charge. Evaluate five distinct candidates, then call list_candidates and "
    "finish with the accepted candidate_id having the lowest observed median latency; break exact ties "
    "by earliest evaluation. If none is accepted after all five evaluations, call finish(null). "
    "Only numerical pass plus verifier equivalent is accepted. Unsupported, timeout, unknown, and error "
    "are unproved. Finish remains available after tool exhaustion and the first successful finish is final. "
    "Timing covers only this fixed-shape single-CTA workload. Predictions are hypotheses, not observations."
)
NEW_INSTRUCTIONS = (
    " The evidence_state records observations on their source candidates. not_rechecked never means "
    "resolved; a changed error type does not prove old faults absent. Before every post-seed submission, "
    "supply exactly two different candidate nodes in comparison.alternatives. Each names an evaluated "
    "parent and differs from that parent in one legal parameter. For each give target (which observed "
    "problem or uncertainty is addressed), prediction (expected observable change), and risk (a possible "
    "regression or remaining uncertainty). Compare them in reason, set selected to 0 or 1, and submit "
    "that alternative's identical parameters and parent. Only the selected candidate is evaluated. "
    "You may compare a previously visited node; it has the same cache rules as in the old loop. "
    "Use the returned observation to reassess the hypothesis before the next comparison. "
    "Do not treat an unselected alternative or historical witness as a fresh evaluation."
)


def task_spec(config, op):
    verifier = {"gate": "passed | rejected"}
    if config["arm"] == "C":
        verifier.update(verdict="equivalent | inequivalent | race | out_of_bounds | unsupported | timeout | unknown | error",
                        diagnostics="actual verifier diagnostics plus task-matched hint; hints are not proofs",
                        hint_policy="three_store_v1")
    task = dict(kernel=config["workload"], shape=127, threads=[128], vector_width=[1], rewrites=[],
                hard_domain=public_domain(op), starting_candidate=config["starting_candidate"],
                feedback_schema=dict(stage="compiler stage | numeric | verifier | accepted", accepted="boolean",
                                     numeric="GPU numerical report", verifier=verifier,
                                     latency_us="median latency only for accepted candidates"),
                instructions=COMMON_INSTRUCTIONS)
    if config["loop"] == "new":
        task["instructions"] += NEW_INSTRUCTIONS
        task["comparison_schema"] = {
            "alternatives": [{"parent_candidate_id": "evaluated ID", "hard_repair": "complete parameter object",
                              "target": "nonempty text <=1000 chars", "prediction": "nonempty text <=1000 chars",
                              "risk": "nonempty text <=1000 chars"}] * 2,
            "selected": "integer 0 or 1", "reason": "nonempty comparison text <=1000 chars",
            "seed": "comparison=null for seed only; exact keys required afterwards"}
    return task


def create_server(run_dir):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    contract = small_contract(config["workload"])
    pipeline = Pipeline(contract, config["arm"], real_verifier(), target=config["target"],
                        out_dir=run_dir / "private/build", verify_timeout_s=120)
    def evaluate(arguments, iteration):
        candidate = Candidate(contract.kernel, ScheduleParams(128, 1), (),
                              parent=arguments.get("parent_candidate_id"), rationale=arguments["rationale"],
                              hard_repair=HardRepairParams.from_dict(arguments["hard_repair"]))
        record = pipeline.evaluate(candidate, iteration)
        return record.to_dict(), pipeline.feedback_for_agent(record).to_dict()
    session = LoopSession(run_dir, task_spec(config, contract.op), evaluate,
                          lambda rows: summarize(records_for_summary(rows), Config(config["arm"])))
    server = MCPServer("cakev", instructions="Use describe_task first for the exact task, schemas and budgets. Finish commits the final outcome.")

    @server.tool()
    def describe_task() -> dict:
        """Return the source template, allowed edits, feedback schemas, and budgets."""
        return session.call("describe_task", {})

    if config["loop"] == "new":
        @server.tool()
        def submit_candidate(hard_repair: dict, parent_candidate_id: str | None, rationale: str,
                             comparison: dict | None = None) -> dict:
            """Evaluate seed with null comparison, then one selected plan from exactly two alternatives."""
            return session.call("submit_candidate", dict(threads=128, vector_width=1, rewrites=[],
                hard_repair=hard_repair, parent_candidate_id=parent_candidate_id, rationale=rationale, comparison=comparison))
    else:
        @server.tool()
        def submit_candidate(hard_repair: dict, parent_candidate_id: str | None, rationale: str) -> dict:
            """Evaluate seed with null parent, or change one parameter of an evaluated parent."""
            return session.call("submit_candidate", dict(threads=128, vector_width=1, rewrites=[],
                hard_repair=hard_repair, parent_candidate_id=parent_candidate_id, rationale=rationale, comparison=None))

    @server.tool()
    def list_candidates() -> dict:
        """List all evaluated candidates and feedback with remaining budgets."""
        return session.call("list_candidates", {})

    @server.tool()
    def finish(candidate_id: str | None) -> dict:
        """Select fastest accepted candidate, or null after five evaluations with none accepted."""
        return session.call("finish", {"candidate_id": candidate_id})
    return server


if __name__ == "__main__":
    create_server(sys.argv[1]).run()
