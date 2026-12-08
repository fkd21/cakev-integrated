"""MCP tools backed by the real compiler, GPU tests and Volta gate."""
from __future__ import annotations
import json
import sys
from pathlib import Path

from mcp.server import MCPServer
from .agent_api import Candidate
from .agent_state import AgentSession, records_for_summary
from .contracts import ScheduleParams
from .experiment import small_contract, real_verifier
from .pipeline import Pipeline, summarize, Config
from .rewrites import agent_catalog
from .local_repair import LocalRepairParams, public_domain


def create_server(run_dir):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    is_local = config.get("profile") == "local_repair"
    contract = small_contract(config["workload"])
    pipeline = Pipeline(contract, config["arm"], real_verifier(), target=config["target"],
                        out_dir=run_dir / "private" / "build", verify_timeout_s=120)

    def evaluate(arguments, iteration):
        candidate = Candidate(contract.kernel, ScheduleParams(arguments["threads"], arguments["vector_width"]),
                              tuple(arguments["rewrites"]), rationale=arguments["rationale"],
                              parent=arguments.get("parent_candidate_id") if is_local else None,
                              local_repair=LocalRepairParams.from_dict(arguments["local_repair"]) if is_local else None)
        record = pipeline.evaluate(candidate, iteration)
        return record.to_dict(), pipeline.feedback_for_agent(record).to_dict()

    verifier_schema = None if config["arm"] == "A" else {"gate": "passed | rejected"}
    if config["arm"] == "C":
        verifier_schema.update(verdict="equivalent | inequivalent | race | out_of_bounds | unsupported | timeout | unknown | error",
                               diagnostics="list of verifier diagnostics")
    task = {
        "kernel": contract.kernel, "shape": 127, "threads": [128, 256, 512], "vector_width": [1, 2, 4],
        "rewrites": [r for r in agent_catalog() if r["name"] != "scale_roundtrip"],
        "feedback_schema": {"stage": "compiler stage | numeric | verifier | accepted", "accepted": "boolean",
                            "numeric": "GPU numerical report", "verifier": verifier_schema,
                            "latency_us": "median latency only for accepted candidates"},
        "instructions": "Submit zero or one listed rewrite. This is the fixed-pool single-CTA shape; timing is not a large-workload speedup. "
                        "Use finish with an accepted candidate_id after min_candidates completed evaluations. "
                        "Only equivalent passes a verification gate; unsupported/timeout/error are unproved, not detected bugs. "
                        "Duplicate candidates reuse feedback without consuming candidate budget. Finish remains available after tool budget exhaustion. "
                        "The first successful finish is final; further submissions or a different selection are rejected.",
    }
    if is_local:
        task.update(threads=[128], vector_width=[1], rewrites=[], local_domain=public_domain(contract.op),
                    instructions=("Preserve the two-store implementation and fixed schedule. Submit starting_candidate.local_repair "
                                  "with parent_candidate_id=null first; this evaluation counts toward the budget. "
                                  "Every later submission names a previously evaluated candidate as parent and changes exactly one "
                                  "local parameter to another allowed value. Legacy rewrites and an identity replacement are unavailable. "
                                  "A repeated node reached through a legal edit reuses its earlier feedback without a new candidate charge. "
                                  "Evaluate five distinct candidates, then call list_candidates and finish with the accepted candidate_id "
                                  "having the lowest observed median latency; break exact ties by earliest evaluation. "
                                  "If all five evaluations are exhausted and no candidate is accepted, call finish(null). "
                                  "Only equivalent passes a verification gate; unsupported, timeout, unknown, and error are unproved. "
                                  "Finish remains available after tool exhaustion and the first successful finish is final. "
                                  "Timing covers only this fixed-shape single-CTA workload."))
    if config.get("profile") in ("repair", "local_repair"):
        task["starting_candidate"] = config["starting_candidate"]
        if not is_local:
            task["instructions"] += (" Submit starting_candidate exactly as your first candidate; it consumes one candidate evaluation. "
                                     "Then use returned feedback to choose subsequent candidates. If the candidate budget is exhausted "
                                     "and no candidate is accepted, call finish(null) to record that outcome.")
    session = AgentSession(run_dir, task, evaluate,
                           lambda rows: summarize(records_for_summary(rows), Config(config["arm"])))
    server = MCPServer("cakev", instructions="Use describe_task for the exact tool feedback schema and budgets. Finish commits one accepted candidate.")

    @server.tool()
    def describe_task() -> dict:
        """Return allowed candidates, exact feedback schema and persistent budgets."""
        return session.call("describe_task", {})

    if is_local:
        @server.tool()
        def submit_candidate(local_repair: dict, parent_candidate_id: str | None, rationale: str) -> dict:
            """Evaluate the seed with null parent, or change one parameter of an evaluated parent."""
            return session.call("submit_candidate", dict(threads=128, vector_width=1, rewrites=[],
                local_repair=local_repair, parent_candidate_id=parent_candidate_id, rationale=rationale))
    else:
        @server.tool()
        def submit_candidate(threads: int, vector_width: int, rewrites: list[str], rationale: str) -> dict:
            """Evaluate one schedule with zero or one rewrite and return redacted feedback."""
            return session.call("submit_candidate", dict(threads=threads, vector_width=vector_width, rewrites=rewrites, rationale=rationale))

    @server.tool()
    def list_candidates() -> dict:
        """List redacted candidate feedback, including candidates from before a restart."""
        return session.call("list_candidates", {})

    @server.tool()
    def finish(candidate_id: str | None) -> dict:
        """Select an accepted candidate; repair runs may use null after exhaustion with none accepted."""
        return session.call("finish", {"candidate_id": candidate_id})

    return server


if __name__ == "__main__":
    create_server(sys.argv[1]).run()
