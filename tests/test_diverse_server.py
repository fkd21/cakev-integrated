"""Exercise actual server adapter functions with CPU-only pipeline/MCP shims."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import types

import pytest

from test_diverse_state import domain, state, Evaluator, edit, write_run


@pytest.mark.parametrize("arm,loop", [(arm, loop) for arm in "BC" for loop in ("simple", "v2")])
def test_server_exposes_correct_tools_and_disables_timing(tmp_path, arm, loop):
    config = write_run(tmp_path, arm, loop)
    path = Path(__file__).resolve().parents[1] / "cakev/diverse_server.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    names = {"COMMON_INSTRUCTIONS", "V2_INSTRUCTIONS"}
    selected = [item for item in parsed.body if isinstance(item, ast.FunctionDef) or
                isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in item.targets)]
    observed = {}
    evaluator = Evaluator(accept_at=1)

    class Server:
        def __init__(self, *args, **kwargs): self.tools = {}
        def tool(self):
            def register(function):
                self.tools[function.__name__] = function
                return function
            return register

    class Candidate:
        def __init__(self, kernel, params, rewrites, parent, rationale, diverse_repair):
            self.kernel, self.params, self.rewrites = kernel, params, rewrites
            self.parent, self.rationale, self.diverse_repair = parent, rationale, diverse_repair

    class Pipeline:
        def __init__(self, contract, configured_arm, verifier, **kwargs):
            observed.update(kwargs)
            assert configured_arm == arm and contract.kernel == config["workload"]

        def evaluate(self, candidate, iteration):
            assert candidate.params == (128, 1) and candidate.rewrites == ()
            row, feedback = evaluator(dict(diverse_repair=candidate.diverse_repair.to_dict(),
                parent_candidate_id=candidate.parent, rationale=candidate.rationale), iteration)
            return types.SimpleNamespace(to_dict=lambda: row, feedback=feedback)

        def feedback_for_agent(self, record):
            return types.SimpleNamespace(to_dict=lambda: deepcopy(record.feedback))

    scope = dict(json=json, Path=Path, MCPServer=Server, Candidate=Candidate,
                 ScheduleParams=lambda t, v: (t, v), normalize=domain.normalize,
                 public_task=domain.public_task, domain_task_spec=domain.task_spec,
                 MAPPING_POLICY="diverse_actual_witness_v1", DiverseSession=state.DiverseSession,
                 small_contract=lambda kernel: types.SimpleNamespace(kernel=kernel), real_verifier=lambda: object(), Pipeline=Pipeline)
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(path), "exec"), scope)
    server = scope["create_server"](tmp_path)
    assert set(server.tools) == {"describe_task", "submit_candidate", "list_candidates", "finish"}
    assert observed["time_accepted"] is False and observed["verify_timeout_s"] == 120
    task = server.tools["describe_task"]()
    assert task["diverse_domain"] == domain.public_task(config["task_id"])
    assert "first attempt result is fixed" in task["instructions"]
    assert ("review_schema" in task) == (loop == "v2")
    schema_fields = set(inspect.signature(server.tools["submit_candidate"]).parameters)
    expected = {"diverse_repair", "parent_candidate_id", "rationale"}
    assert schema_fields == expected | ({"review", "plan_id", "queue_updates"} if loop == "v2" else set())
    if arm == "B": assert task["feedback_schema"]["verifier"] == {"gate": "passed | rejected"}
    seed = server.tools["submit_candidate"](config["starting_candidate"]["diverse_repair"], None, "Prescribed seed")
    args = dict(diverse_repair=edit(seed["candidate"]["diverse_repair"], "guard"),
                parent_candidate_id=seed["candidate_id"], rationale="Check a legal local change")
    if loop == "v2":
        obs = seed["observation"]
        args["review"] = dict(state_revision=seed["state_delta"]["revision"], decision="continue", reason="Use returned rejection",
            acknowledged=[dict(observation_id=obs["observation_id"], observed_status=obs["status"])])
    repaired = server.tools["submit_candidate"](**args)
    assert repaired["completed"] and repaired["accepted"] and repaired["candidate_attempts"] == 2
    assert server.tools["finish"](repaired["candidate_id"])["completed"]
    assert len(evaluator.calls) == 2
