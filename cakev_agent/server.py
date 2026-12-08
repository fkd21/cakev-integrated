from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from pathlib import Path

from mcp.server import MCPServer

from . import policy
from .backends import load_backends
from .pipeline import Pipeline
from .store import RunStore
from .types import Status
from .workloads import WORKLOADS

INSTRUCTIONS = (
    "Tools for optimizing one GPU kernel schedule. Call describe_task first. "
    "verify_schedule runs cheap pre-compile checks; submit_candidate runs the full "
    "evaluation and uses one unit of the candidate budget per new schedule."
)


def create_server(run_dir: Path) -> MCPServer:
    store = RunStore(run_dir)
    arm = store.config["arm"]
    workload = dataclasses.replace(WORKLOADS[store.config["workload"]], target=store.config["target"])
    pipeline = Pipeline(
        workload, load_backends(store.config["backends"]), store.private / "nvcc-cache"
    )
    # Export the reference PTX on the first submission so the MCP handshake stays fast.
    reference: dict[str, Path | None] = {}

    def reference_ptx() -> Path | None:
        if "ptx" not in reference:
            reference["ptx"] = pipeline.export_reference_ptx(store.private / "reference")
        return reference["ptx"]

    def budget() -> dict:
        return {
            "candidate_budget_left": store.candidate_budget_left,
            "tool_calls_left": store.tool_calls_left,
        }

    mcp = MCPServer("cakev", instructions=INSTRUCTIONS)

    def tool(function):
        @functools.wraps(function)
        def wrapper(**arguments) -> dict:
            start = time.perf_counter()
            if store.tool_calls_left <= 0:
                response = {"error": "budget_exhausted", "message": "tool call limit reached; stop and summarize"}
            else:
                response = function(**arguments)
            store.log_call(function.__name__, arguments, response, time.perf_counter() - start)
            return response

        mcp.add_tool(wrapper, structured_output=False)
        return wrapper

    @tool
    def describe_task() -> dict:
        """Describe the workload, the schedule parameters, the reference schedule, and the remaining budget."""
        return {"workload": workload.describe(), **budget()}

    @tool
    def verify_schedule(params: dict[str, int]) -> dict:
        """Build the IR for a schedule and run the compiler verifier without compiling. Free of
        candidate budget. params: one integer per schedule parameter listed by describe_task."""
        error = workload.check_params(params)
        if error:
            return {"error": "invalid_params", "message": error}
        kernel, result = pipeline.check(params)
        return {
            "key": kernel.digest[:12],
            "ok": result.status is Status.PASSED,
            "verify": result.to_dict(),
            **budget(),
        }

    @tool
    def submit_candidate(params: dict[str, int], rationale: str) -> dict:
        """Evaluate a schedule end to end: verify, lower, compile, numeric test, and timing
        interleaved with the reference schedule. params: one integer per schedule parameter
        listed by describe_task. rationale: the hypothesis behind this schedule and the effect
        you expect, for example 'fewer blocks reduce scheduling overhead; expect about 3% lower
        latency'."""
        error = workload.check_params(params)
        if error:
            return {"error": "invalid_params", "message": error}
        key = workload.build(params).digest[:12]
        if key in store.candidates:
            note = "already submitted; this is the stored result. Use compare_candidates to re-measure."
            return {"duplicate": True, "note": note, **store.candidates[key]["feedback"], **budget()}
        if store.candidate_budget_left <= 0:
            return {"error": "budget_exhausted", "message": "candidate budget used up; stop and summarize"}
        result = pipeline.run(params, store.candidate_dir(key), reference_ptx())
        feedback = policy.render_feedback(result, arm)
        feedback["artifacts_dir"] = "candidates/" + key
        store.save_candidate(key, result, rationale, feedback, policy.visible_stages(arm))
        return {**feedback, **budget()}

    @tool
    def compare_candidates(keys: list[str], rounds: int = 3) -> dict:
        """Re-measure 1-4 submitted candidates that passed the numeric test, together with the
        reference schedule, in fresh interleaved rounds (1-5 rounds). Uses no candidate budget.
        Use it to check whether a latency difference is larger than measurement noise before
        you rely on it."""
        if not 1 <= len(keys) <= 4 or not 1 <= rounds <= 5:
            return {"error": "invalid_argument", "message": "pass 1-4 keys and 1-5 rounds"}
        unknown = [key for key in keys if key not in store.candidates]
        if unknown:
            return {"error": "unknown_candidate", "message": "not submitted: %s" % ", ".join(unknown)}
        untimed = [key for key in keys if store.candidates[key]["stages"]["numeric"]["status"] != "passed"]
        if untimed:
            message = "only candidates that passed the numeric test can be timed: %s" % ", ".join(untimed)
            return {"error": "not_timed", "message": message}
        programs = {key: store.candidates[key]["params"] for key in keys}
        timing = pipeline.measure(programs, rounds)
        directory = store.public / "comparisons"
        directory.mkdir(exist_ok=True)
        path = directory / ("%d.json" % (len(list(directory.iterdir())) + 1))
        path.write_text(json.dumps(timing, indent=2))
        summary = {
            name: {field: value for field, value in entry.items() if field != "raw_samples_us"}
            for name, entry in timing["programs"].items()
        }
        return {"method": timing["method"], "programs": summary, "details": str(path.relative_to(store.public))}

    @tool
    def list_candidates() -> dict:
        """List submitted candidates with their parameters, rationale, outcome, and timing."""
        return {
            "candidates": [
                {
                    "key": record["key"],
                    "params": record["params"],
                    "rationale": record["rationale"],
                    "accepted": record["accepted"],
                    "rejected_at": record["rejected_at"],
                    "timing": record["stages"]["numeric"]["metrics"],
                }
                for record in store.candidates.values()
            ],
            **budget(),
        }

    @tool
    def list_artifacts(directory: str = "") -> dict:
        """List files under the readable run directory, for example 'candidates/<key>'."""
        try:
            root = store.resolve_public(directory)
        except ValueError as error:
            return {"error": "invalid_path", "message": str(error)}
        if not root.is_dir():
            return {"error": "not_found", "message": "no such directory: %s" % directory}
        files = sorted(str(path.relative_to(store.public)) for path in root.rglob("*") if path.is_file())
        return {"files": files}

    @tool
    def read_artifact(path: str, start_line: int = 1, max_lines: int = 200) -> dict:
        """Read a text file under the readable run directory, such as kernel.cu, build.log, or feedback.json."""
        try:
            target = store.resolve_public(path)
        except ValueError as error:
            return {"error": "invalid_path", "message": str(error)}
        if not target.is_file():
            return {"error": "not_found", "message": "no such file: %s" % path}
        lines = target.read_text(errors="replace").splitlines()
        selected = lines[max(start_line, 1) - 1 : max(start_line, 1) - 1 + max_lines]
        return {"path": path, "total_lines": len(lines), "start_line": start_line, "content": "\n".join(selected)}

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    create_server(parser.parse_args().run_dir).run()


if __name__ == "__main__":
    main()
