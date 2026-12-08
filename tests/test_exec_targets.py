"""Independent CPU checks of hardware identity, cache and server target routing.

Uses the production controller and AST-extracted production Candidate/server
functions, with only the optional compiler/GPU/MCP dependencies replaced.
"""
import ast
from copy import deepcopy
import dataclasses
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).parents[1]
PACKAGE = "_exec_targets_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "cakev")]
sys.modules[PACKAGE] = package
domain = importlib.import_module(PACKAGE + ".exec_repair")
state = importlib.import_module(PACKAGE + ".exec_state")


class Schedule:
    def __init__(self, threads, vector_width):
        self.threads, self.vector_width = threads, vector_width
    def to_dict(self):
        return {"threads": self.threads, "vector_width": self.vector_width}
    @classmethod
    def from_dict(cls, value):
        return cls(**value)


def actual_candidate_class():
    scope = dict(dataclass=dataclasses.dataclass, ScheduleParams=Schedule,
                 json=json, hashlib=hashlib, __name__=__name__)
    for prefix in ("local", "hard", "diverse", "exec"):
        module = importlib.import_module(PACKAGE + "." + prefix + "_repair")
        scope["normalize_" + prefix + "_repair"] = module.normalize
        scope[("" if prefix == "local" else prefix + "_") + "identity_rewrites"] = module.identity_rewrites
    for name, file in (("candidate_id", "kernels.py"), ("Candidate", "agent_api.py")):
        path = ROOT / "cakev" / file
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    return scope["Candidate"]


Candidate = actual_candidate_class()


def config(path, target, condition="B"):
    path.mkdir(parents=True, exist_ok=True)
    value = dict(profile="exec_repair", condition=condition, arm="B" if condition == "B" else "C",
        target=target, task_id="halo_handoff", workload="f32_add", candidate_budget=5,
        max_tool_calls=24, max_source_inspections=64, max_witness_replays=128, timeout=900,
        starting_candidate=domain.starting_variant("halo_handoff").to_dict())
    (path / "run.json").write_text(json.dumps(value))
    return value


class Evaluator:
    def __init__(self, target, change=None):
        self.target, self.change, self.calls = target, change, []
    def __call__(self, arguments, iteration):
        self.calls.append(deepcopy(arguments))
        node = domain.normalize(arguments["exec_repair"])
        candidate = Candidate(domain.task_spec(node.task_id)["kernel"], Schedule(128, 1),
            parent=arguments["parent_candidate_id"], rationale=arguments["rationale"], exec_repair=node)
        row = dict(candidate=candidate.to_dict(), candidate_id=candidate.id(self.target), iteration=iteration,
            export={"target": self.target, "candidate_id": candidate.id(self.target)}, accepted=False,
            numeric={"passed": True}, verifier={"passed": False, "verdict": "race", "diagnostics": []},
            stage="verifier", ground_truth_correct=False, timing=None, wall_s={}, verifier_gating=True)
        if self.change:
            self.change(row)
        feedback = {k: deepcopy(row[k]) for k in ("candidate", "candidate_id", "iteration", "accepted", "numeric", "verifier", "stage")}
        feedback.update(diagnostics=[], latency_us=None)
        return row, feedback


def execute(session, parent=None, edits=()):
    return session.call("execute_plan", dict(parent_candidate_id=parent, edits=list(edits), rationale="Check the selected local edit."))


@pytest.mark.parametrize("task", domain.TASKS)
def test_same_source_has_distinct_hardware_candidate_ids_but_stable_source_events(task):
    for node in domain.all_variants(task):
        candidate = Candidate(domain.task_spec(task)["kernel"], Schedule(128, 1), exec_repair=node)
        ids = [candidate.id(target) for target in ("sm_75", "sm_80", "sm_89")]
        assert len(set(ids)) == 3
        for target, cid in zip(("sm_75", "sm_80", "sm_89"), ids):
            assert state.node_id(node, target) == cid
            payload = dict(kernel=candidate.kernel, schedule={"threads": 128, "vector_width": 1},
                           rewrites=[node.metadata_token], target=target)
            assert cid == hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        snapshot = domain.source_event_provider(candidate.to_dict())
        assert snapshot.source_hash == domain.source_event_provider(node.to_dict()).source_hash


@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
def test_controller_caches_only_same_target_identity_and_rejects_foreign_parent(tmp_path, target):
    c = config(tmp_path, target)
    evaluator = Evaluator(target)
    session = state.ExecSession(tmp_path, {"target": target}, evaluator)
    seed = execute(session)["steps"][0]
    assert seed["candidate_id"] == state.node_id(c["starting_candidate"], target)
    parent = execute(session, seed["candidate_id"], [{"field": "guard", "value": "lt"}])["steps"][0]
    again = execute(session, parent["candidate_id"], [{"field": "guard", "value": "le"}])
    assert again["steps"][0]["status"] == "cached_evaluation"
    assert len(evaluator.calls) == again["budget"]["attempts_used"] == 2
    assert session.data["calls"][-1]["cache_hits"] == 1
    foreign = state.node_id(c["starting_candidate"], "sm_80" if target == "sm_75" else "sm_75")
    result = execute(session, foreign, [{"field": "guard", "value": "lt"}])
    assert result["error"] == "evaluated_parent_and_one_or_two_edits_required"
    assert len(evaluator.calls) == 2


@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
def test_wrong_target_pipeline_id_is_rejected_before_caching(tmp_path, target):
    config(tmp_path, target)
    evaluator = Evaluator("sm_80" if target == "sm_75" else "sm_75")
    session = state.ExecSession(tmp_path, {}, evaluator)
    assert execute(session)["error"] == "tool_error"
    assert session.data["attempts"][0]["status"] == "error" and not session.data["candidates"]


@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
@pytest.mark.parametrize("field", ["export_target", "candidate_kernel"])
def test_wrong_target_or_kernel_label_cannot_hide_behind_matching_id(tmp_path, target, field):
    config(tmp_path, target)
    def corrupt(row):
        if field == "export_target":
            row["export"]["target"] = "sm_80" if target == "sm_75" else "sm_75"
        else:
            row["candidate"]["kernel"] = "f32_mul"
    session = state.ExecSession(tmp_path, {}, Evaluator(target, corrupt))
    assert execute(session)["error"] == "tool_error"
    assert not session.data["candidates"] and session.data["selection"] is None


@pytest.mark.parametrize("old_target,new_target", [("sm_75", "sm_80"), ("sm_75", "sm_89"), ("sm_89", "sm_80")])
def test_changed_target_cannot_relabel_existing_checkpoint(tmp_path, old_target, new_target):
    original = config(tmp_path, old_target)
    session = state.ExecSession(tmp_path, {}, Evaluator(old_target))
    execute(session)
    (tmp_path / "run.json").write_text(json.dumps(original | {"target": new_target}))
    with pytest.raises(ValueError, match="candidate identity"):
        state.ExecSession(tmp_path, {}, Evaluator(new_target))


@pytest.mark.parametrize("field", ["export_target", "candidate_kernel"])
@pytest.mark.parametrize("target", ["sm_80", "sm_89"])
def test_reopened_cached_row_rejects_conflicting_hardware_or_kernel_label(tmp_path, field, target):
    config(tmp_path, target)
    session = state.ExecSession(tmp_path, {}, Evaluator(target))
    execute(session)
    checkpoint = json.loads(session.path.read_text())
    row = checkpoint["candidates"][0]
    if field == "export_target": row["export"]["target"] = "sm_75"
    else: row["candidate"]["kernel"] = "f32_mul"
    session.path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError):
        state.ExecSession(tmp_path, {}, Evaluator(target))


@pytest.mark.parametrize("target", ["sm_70", "sm_86", "sm_90a", "T4", None])
def test_unsupported_target_labels_fail_closed(tmp_path, target):
    config(tmp_path, target)
    with pytest.raises(ValueError, match="configuration"):
        state.ExecSession(tmp_path, {}, Evaluator("sm_75"))


class FakeServer:
    def __init__(self, name, instructions): self.tools = {}
    def tool(self):
        def register(function):
            self.tools[function.__name__] = function
            return function
        return register


@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
@pytest.mark.parametrize("condition", ["B", "C_text", "C_exec"])
def test_real_server_function_routes_described_target_to_pipeline_and_controller(tmp_path, target, condition):
    config(tmp_path, target, condition)
    constructed, evaluated = [], []
    class Pipeline:
        def __init__(self, contract, arm, verifier, **options):
            constructed.append((contract, arm, options))
            self.evaluator = Evaluator(options["target"])
        def evaluate(self, candidate, iteration):
            evaluated.append(candidate)
            row, feedback = self.evaluator(dict(exec_repair=candidate.exec_repair.to_dict(),
                parent_candidate_id=candidate.parent, rationale=candidate.rationale), iteration)
            return types.SimpleNamespace(to_dict=lambda: row, feedback=feedback)
        def feedback_for_agent(self, record):
            return types.SimpleNamespace(to_dict=lambda: record.feedback)
    path = ROOT / "cakev/exec_server.py"
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    scope = dict(__name__=__name__, Path=Path, json=json, sys=sys, domain=domain,
        ExecSession=state.ExecSession, Candidate=Candidate, ScheduleParams=Schedule, Pipeline=Pipeline,
        MCPServer=FakeServer, real_verifier=lambda: object(),
        small_contract=lambda kernel: types.SimpleNamespace(kernel=kernel, numel=127))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), scope)
    server = scope["create_server"](tmp_path)
    task = server.tools["describe_task"]()
    assert task["target"] == constructed[0][2]["target"] == target
    assert constructed[0][1] == ("B" if condition == "B" else "C")
    assert constructed[0][2]["time_accepted"] is False
    seed = server.tools["execute_plan"](None, [], "Evaluate the prescribed seed.")["steps"][0]
    assert seed["candidate_id"] == evaluated[0].id(target)
    assert seed["candidate_id"] != evaluated[0].id("sm_80" if target == "sm_75" else "sm_75")
    assert set(server.tools) == {"describe_task", "plan_candidates", "execute_plan", "list_candidates", "finish"}
