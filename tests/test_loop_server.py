"""Actual MCP schemas and the hard-domain compiler adapter boundary."""
import ast
import asyncio
import json
from pathlib import Path
import types

import pytest


ROOT = Path(__file__).parents[1]


def test_task_spec_adds_planning_only_in_new_loop():
    path = ROOT / "cakev/loop_server.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    selected = [node for node in parsed.body if
                isinstance(node, ast.FunctionDef) and node.name == "task_spec" or
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                {"COMMON_INSTRUCTIONS", "NEW_INSTRUCTIONS"} for t in node.targets)]
    scope = {"public_domain": lambda op: {"schema": "test_domain", "op": op}}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(path), "exec"), scope)
    config = {"workload": "f32_add", "arm": "B", "loop": "old", "starting_candidate": {"hard_repair": {}}}
    old = scope["task_spec"](config, "add")
    new = scope["task_spec"](config | {"loop": "new"}, "add")
    assert old["hard_domain"] == new["hard_domain"]
    assert old["feedback_schema"] == new["feedback_schema"]
    assert "comparison_schema" not in old and "comparison_schema" in new
    assert old["feedback_schema"]["verifier"] == {"gate": "passed | rejected"}
    c_old = scope["task_spec"](config | {"arm": "C"}, "add")
    c_new = scope["task_spec"](config | {"arm": "C", "loop": "new"}, "add")
    assert c_old["feedback_schema"] == c_new["feedback_schema"]
    assert c_old["feedback_schema"]["verifier"]["hint_policy"] == "three_store_v1"


@pytest.mark.parametrize("arm,loop", [("B", "old"), ("C", "old"), ("B", "new"), ("C", "new")])
def test_real_mcp_schema_and_selected_candidate_reach_pipeline(tmp_path, monkeypatch, arm, loop):
    pytest.importorskip("cake_ir")
    pytest.importorskip("mcp")
    from cakev import loop_server
    from cakev.hard_repair import public_domain, starting_variant

    initial = starting_variant("case_1").to_dict()
    config = {"workload": "f32_mul", "target": "sm_75", "arm": arm, "loop": loop,
              "profile": "loop_repair", "repair_case": "case_1", "candidate_budget": 5,
              "min_candidates": 5, "max_tool_calls": 24,
              "starting_candidate": {"threads": 128, "vector_width": 1, "rewrites": [], "hard_repair": initial}}
    (tmp_path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    evaluated = []

    class FakePipeline:
        def __init__(self, contract, configured_arm, verifier, **kwargs):
            assert contract.numel == 127 and contract.kernel == "f32_mul"
            assert configured_arm == arm and kwargs["target"] == "sm_75"

        def evaluate(self, candidate, iteration):
            evaluated.append(candidate)
            assert candidate.params.threads == 128 and candidate.params.vector_width == 1
            assert candidate.local_repair is None and candidate.rewrites == ()
            assert candidate.kernel == "f32_mul"
            cid = candidate.id("sm_75")
            diagnostics = [{"code": "DATA_RACE", "message": "test-only overlapping writes",
                            "hint": "test-only legacy barrier advice"}]
            verifier = {"verifier": "unit-test only", "verdict": "race", "passed": False, "diagnostics": diagnostics}
            row = dict(iteration=iteration, candidate=candidate.to_dict(), candidate_id=cid,
                       accepted=False, stage="verifier", ground_truth_correct=False, numeric={"passed": True},
                       verifier=verifier, verifier_gating=True, timing=None, wall_s={"verifier": 0.1})
            feedback = {key: row[key] for key in ("iteration", "candidate", "candidate_id", "accepted", "stage", "numeric")}
            feedback.update(diagnostics=[], latency_us=None, ground_truth_correct=False,
                            verifier={"gate": "rejected", "verdict": "race", "diagnostics": diagnostics})
            return types.SimpleNamespace(to_dict=lambda: row, feedback=feedback)

        def feedback_for_agent(self, record):
            return types.SimpleNamespace(to_dict=lambda: record.feedback)

    monkeypatch.setattr(loop_server, "Pipeline", FakePipeline)
    server = loop_server.create_server(tmp_path)

    def call(name, arguments):
        result = asyncio.run(server.call_tool(name, arguments))
        return json.loads(result.content[0].text)

    task = call("describe_task", {})
    assert task["hard_domain"] == public_domain("mul")
    assert ("evidence_state" in task) == (loop == "new")
    first = call("submit_candidate", {"hard_repair": initial, "parent_candidate_id": None, "rationale": "test seed"})
    assert first["candidate"]["hard_repair"] == initial and first["candidate"]["parent"] is None
    assert "ground_truth_correct" not in first
    if arm == "B":
        assert first["verifier"] == {"gate": "rejected"}
        assert "test-only overlapping" not in json.dumps(first)
    else:
        assert first["verifier"]["verdict"] == "race"
        assert first["verifier"]["hint_policy"] == "three_store_v1"
        assert "test-only legacy barrier" not in json.dumps(first)
    tools = asyncio.run(server.list_tools())
    tool_list = getattr(tools, "tools", tools)
    assert {tool.name for tool in tool_list} == {"describe_task", "submit_candidate", "list_candidates", "finish"}
    submit = next(tool for tool in tool_list if tool.name == "submit_candidate")
    schema = getattr(submit, "input_schema", None)
    if schema is None:
        schema = submit.inputSchema
    assert set(schema["properties"]) == ({"hard_repair", "parent_candidate_id", "rationale", "comparison"}
                                         if loop == "new" else {"hard_repair", "parent_candidate_id", "rationale"})
    next_node = initial | {"cut0": 42}
    arguments = dict(hard_repair=next_node, parent_candidate_id=first["candidate_id"], rationale="test one change")
    if loop == "new":
        alternatives = [dict(parent_candidate_id=first["candidate_id"], hard_repair=node,
                             target="observed rejection", prediction="test hypothesis", risk="still unproved")
                        for node in (next_node, initial | {"guard": "le"})]
        arguments["comparison"] = {"alternatives": alternatives, "selected": 0, "reason": "compare two legal edits"}
    second = call("submit_candidate", arguments)
    assert second["candidate"]["hard_repair"] == next_node
    assert second["candidate"]["parent"] == first["candidate_id"]
    assert len(evaluated) == 2, "unselected alternative must not be evaluated"
    assert evaluated[1].hard_repair.to_dict() == next_node
    assert call("list_candidates", {})["budget_left"] == 3
