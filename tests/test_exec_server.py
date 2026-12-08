"""Dependency-free MCP registration and real server-to-controller adapter tests.

The fake decorator captures Python tool signatures; these checks do not claim
to validate a particular installed MCP release's JSON-schema implementation.
"""
import ast
from copy import deepcopy
import importlib
import inspect
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).parents[1]
PACKAGE = "_exec_server_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "cakev")]
sys.modules[PACKAGE] = package
state = importlib.import_module(PACKAGE + ".exec_state")
domain = importlib.import_module(PACKAGE + ".exec_repair")


def configuration(path, condition="B", target="sm_75"):
    config = dict(profile="exec_repair", condition=condition, arm="B" if condition == "B" else "C",
                  task_id="halo_handoff", workload="f32_add", target=target, candidate_budget=5,
                  max_tool_calls=24, max_source_inspections=64, max_witness_replays=128, timeout=900,
                  starting_candidate=domain.starting_variant("halo_handoff").to_dict())
    (path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    return config


class FakeServer:
    def __init__(self, name, instructions):
        self.name, self.instructions, self.tools = name, instructions, {}

    def tool(self):
        def register(function):
            assert function.__name__ not in self.tools
            self.tools[function.__name__] = function
            return function
        return register

    def call(self, name, **arguments):
        result = self.tools[name](**arguments)
        assert isinstance(result, dict)
        return json.loads(json.dumps(result))


class Schedule:
    def __init__(self, threads, vector_width):
        self.threads, self.vector_width = threads, vector_width


class Candidate:
    def __init__(self, kernel, params, rewrites, *, parent, rationale, exec_repair):
        self.kernel, self.params, self.rewrites = kernel, params, rewrites
        self.parent, self.rationale, self.exec_repair = parent, rationale, exec_repair

    def to_dict(self):
        return dict(kernel=self.kernel, schedule=dict(threads=self.params.threads, vector_width=self.params.vector_width),
                    rewrites=list(self.rewrites), parent=self.parent, rationale=self.rationale,
                    exec_repair=self.exec_repair.to_dict())


def server_scope(evaluated):
    class Pipeline:
        def __init__(self, contract, arm, verifier, **options):
            assert contract.kernel == "f32_add" and contract.numel == 127
            assert arm in ("B", "C") and verifier == "synthetic-verifier"
            assert options["target"] in ("sm_75", "sm_80", "sm_89") and options["verify_timeout_s"] == 120
            self.target = options["target"]
            assert options["time_accepted"] is False
            assert str(options["out_dir"]).endswith(str(Path("private/build")))

        def evaluate(self, candidate, iteration):
            assert candidate.kernel == "f32_add" and candidate.rewrites == ()
            assert (candidate.params.threads, candidate.params.vector_width) == (128, 1)
            assert isinstance(candidate.exec_repair, domain.ExecRepairParams)
            evaluated.append(candidate.to_dict())
            diagnostic = dict(code="DATA_RACE", message="data race on Global[0x990000]: write by t0 at pc:1 conflicts with write by t1 at pc:2",
                              hint="PRIVATE_HINT", source_mapping={"private": True})
            row = dict(candidate_id=state.node_id(candidate.exec_repair, self.target), candidate=candidate.to_dict(),
                       iteration=iteration, accepted=False, stage="verifier", numeric={"passed": True},
                       verifier=dict(verdict="race", passed=False, diagnostics=[diagnostic], log_dir="PRIVATE_LOG"),
                       ground_truth_correct=None, timing=None, wall_s={}, verifier_gating=True)
            feedback = {key: deepcopy(row[key]) for key in ("candidate_id", "candidate", "iteration", "accepted", "stage", "numeric")}
            feedback.update(diagnostics=[], latency_us=None, verifier=deepcopy(row["verifier"]))
            return types.SimpleNamespace(to_dict=lambda: row, feedback=feedback)

        def feedback_for_agent(self, record):
            return types.SimpleNamespace(to_dict=lambda: record.feedback)

    path = ROOT / "cakev/exec_server.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    retained = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    scope = dict(__name__="exec_server_boundary_test", Path=Path, json=json, sys=sys, domain=domain,
                 ExecSession=state.ExecSession, Candidate=Candidate, ScheduleParams=Schedule,
                 Pipeline=Pipeline, MCPServer=FakeServer, real_verifier=lambda: "synthetic-verifier",
                 small_contract=lambda workload: types.SimpleNamespace(kernel=workload, numel=127))
    exec(compile(ast.fix_missing_locations(ast.Module(body=retained, type_ignores=[])), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize("condition", state.CONDITIONS)
@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
def test_five_shared_tool_signatures_and_execution_adapter(tmp_path, condition, target):
    configuration(tmp_path, condition, target)
    evaluated = []
    scope = server_scope(evaluated)
    server = scope["create_server"](tmp_path)
    expected = {"describe_task": [], "plan_candidates": ["parent_candidate_id"],
                "execute_plan": ["parent_candidate_id", "edits", "rationale"],
                "list_candidates": [], "finish": ["candidate_id"]}
    assert set(server.tools) == set(expected)
    for name, parameters in expected.items():
        signature = inspect.signature(server.tools[name])
        assert list(signature.parameters) == parameters
        assert all(p.annotation is not inspect.Parameter.empty for p in signature.parameters.values())
    task = server.call("describe_task")
    assert task["target"] == target
    assert task["task"]["shape"] == 127 and task["starting_candidate"] == domain.starting_variant("halo_handoff").to_dict()
    assert task["limits"] == dict(candidate_attempts=5, tool_calls=24, source_inspections=64, witness_replays=128, timeout_s=900)
    seed = server.call("execute_plan", parent_candidate_id=None, edits=[], rationale="Evaluate the prescribed seed.")["steps"][0]
    result = server.call("execute_plan", parent_candidate_id=seed["candidate_id"],
                         edits=[dict(field="guard", value="lt"), dict(field="left_shift", value=0)],
                         rationale="Check two consecutive local edits.")
    assert len(evaluated) == 3 and result["budget"]["attempts_used"] == 3
    assert evaluated[1]["parent"] == seed["candidate_id"]
    assert evaluated[2]["parent"] == result["steps"][0]["candidate_id"]
    assert evaluated[1]["exec_repair"]["params"]["guard"] == "lt"
    public = json.dumps(server.call("list_candidates"))
    assert "PRIVATE_HINT" not in public and "PRIVATE_LOG" not in public
    if condition == "B":
        assert "DATA_RACE" not in public and seed["verifier"] == {"gate": "rejected"}
    else:
        assert seed["verifier"]["diagnostics"][0]["code"] == "DATA_RACE"
        assert ("executable_evidence" in seed) == (condition == "C_exec")
    assert server.call("finish", candidate_id=None)["error"] == "no_verified_repair_or_budget_still_available"


def test_same_source_budgets_and_raw_c_contract_across_three_conditions(tmp_path):
    scope = server_scope([])
    tasks = []
    for condition in state.CONDITIONS:
        config = dict(condition=condition, target="sm_75", task_id="halo_handoff", starting_candidate=domain.starting_variant("halo_handoff").to_dict())
        tasks.append(scope["task_spec"](config))
    assert all(t["task"] == tasks[0]["task"] and t["limits"] == tasks[0]["limits"] for t in tasks)
    assert "gate passed/rejected only" in tasks[0]["instructions"]
    assert "actual verdict and diagnostic text" in tasks[1]["instructions"]
    assert tasks[2]["instructions"].startswith(tasks[1]["instructions"])
    assert "submit legal edits directly" in tasks[0]["instructions"]
    assert "intermediate-prefix plans" in tasks[2]["instructions"]
