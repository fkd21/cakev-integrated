"""Local-edit session constraints; simulated GPU outcomes are confined to tests."""
import ast
import asyncio
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).parents[1]
package = types.ModuleType("_local_repair_session_test")
package.__path__ = [str(ROOT / "cakev")]
sys.modules[package.__name__] = package
state = importlib.import_module(package.__name__ + ".agent_state")
domain = importlib.import_module(package.__name__ + ".local_repair")
tree = ast.parse((ROOT / "cakev/pipeline.py").read_text(encoding="utf-8"))
summary_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "summarize")
summary_module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                summary_node], type_ignores=[])
scope = {}
exec(compile(ast.fix_missing_locations(summary_module), "pipeline-summary", "exec"), scope)


def arguments(local=None, parent=None):
    return dict(threads=128, vector_width=1, rewrites=[],
                local_repair=local or domain.starting_variant("case_1").to_dict(),
                parent_candidate_id=parent, rationale="test-only observed-feedback hypothesis")


def write_run(path, arm="C", case="case_1"):
    initial = dict(threads=128, vector_width=1, rewrites=[], local_repair=domain.starting_variant(case).to_dict())
    config = dict(workload="f32_add", target="sm_75", arm=arm, profile="local_repair", repair_case=case,
                  starting_candidate=initial, candidate_budget=5, min_candidates=5, max_tool_calls=24)
    (path / "run.json").write_text(json.dumps(config))
    return config


def open_session(path, config, evaluate=None, reject_all=False):
    def fake_evaluate(args, iteration):
        local = args["local_repair"]
        correct = not reject_all and local == dict(cut=64, offset=64, guard="lt")
        accepted = config["arm"] == "A" or correct
        cid = hashlib.sha256(json.dumps(local, sort_keys=True).encode()).hexdigest()[:12]
        candidate = dict(kernel="f32_add", schedule=dict(threads=128, vector_width=1), rewrites=[],
                         local_repair=local, parent=args["parent_candidate_id"], rationale=args["rationale"])
        verifier = dict(verifier="unit-test only", verdict="equivalent" if correct else "race", passed=correct)
        row = dict(iteration=iteration, candidate=candidate, candidate_id=cid, ground_truth_correct=correct,
                   accepted=accepted, stage="accepted" if accepted else "verifier", verifier=verifier,
                   verifier_gating=config["arm"] != "A", numeric=dict(passed=True),
                   timing=dict(median_us=iteration + 1) if accepted else None,
                   wall_s=dict(export=1, numeric=1, verifier=1))
        feedback = {key: row[key] for key in ("iteration", "candidate", "candidate_id", "accepted", "stage", "numeric")}
        feedback.update(diagnostics=[], latency_us=iteration + 1 if accepted else None, ground_truth_correct=correct,
                        verifier=dict(gate="passed" if correct else "rejected", verdict=verifier["verdict"],
                                      diagnostics=[dict(code="TEST_ONLY")], private="not public"))
        return row, feedback
    task = dict(threads=[128], vector_width=[1], rewrites=[], local_domain=domain.public_domain("add"))
    return state.AgentSession(path, task, evaluate or fake_evaluate,
        lambda rows: scope["summarize"](state.records_for_summary(rows), types.SimpleNamespace(value=config["arm"])))


def submit(session, local=None, parent=None):
    return session.call("submit_candidate", arguments(local, parent))


@pytest.mark.parametrize("case", ["case_1", "case_2"])
def test_seed_is_a_real_charged_submission_and_must_match(tmp_path, case):
    config = write_run(tmp_path, case=case)
    session = open_session(tmp_path, config)
    assert session.saved == [] and session.budget()["budget_left"] == 5
    assert submit(session, dict(cut=64, offset=64, guard="lt"))["error"] == "starting_candidate_required"
    seed = config["starting_candidate"]["local_repair"]
    assert submit(session, seed, "foreign")["error"] == "seed_parent_must_be_null"
    first = submit(session, seed)
    assert first["candidate"]["local_repair"] == seed and first["candidate"]["parent"] is None
    assert len(session.saved) == 1 and session.budget()["budget_left"] == 4
    assert [call["candidate_budget_charged"] for call in session.calls] == [False, False, True]


@pytest.mark.parametrize("change,error", [
    ({"local_repair": None}, "invalid_local_repair"),
    ({"local_repair": {}}, "invalid_local_repair"),
    ({"local_repair": dict(cut=True, offset=64, guard="lt")}, "invalid_local_repair"),
    ({"local_repair": dict(cut=65, offset=64, guard="lt", identity=True)}, "invalid_local_repair"),
    ({"local_repair": dict(cut=128, offset=64, guard="lt")}, "invalid_local_repair"),
    ({"rewrites": ["commute"]}, "legacy_rewrites_forbidden"),
    ({"threads": 256}, "fixed_schedule_required"),
    ({"vector_width": 2}, "fixed_schedule_required"),
])
def test_identity_and_legacy_or_schedule_bypasses_are_rejected_without_candidate_charge(tmp_path, change, error):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config)
    result = session.call("submit_candidate", arguments() | change)
    assert result["error"] == error
    assert not session.saved and session.budget()["budget_left"] == 5
    assert session.calls[-1]["candidate_budget_charged"] is False


def test_every_post_seed_submission_requires_existing_parent_and_exactly_one_edit(tmp_path):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config)
    seed = submit(session)
    parent = seed["candidate_id"]
    assert submit(session, dict(cut=64, offset=64, guard="lt"))["error"] == "parent_candidate_required"
    assert submit(session, dict(cut=64, offset=64, guard="lt"), "other-run")["error"] == "unknown_parent_candidate"
    assert submit(session, parent=parent)["error"] == "single_parameter_edit_required"
    assert submit(session, dict(cut=63, offset=65, guard="lt"), parent)["error"] == "single_parameter_edit_required"
    child = submit(session, dict(cut=63, offset=64, guard="lt"), parent)
    assert child["candidate"]["parent"] == parent  # 65 -> 63 is one field, not two edits.
    assert len(session.saved) == 2 and session.budget()["budget_left"] == 3


def test_duplicate_node_from_a_legal_parent_reuses_result_without_rewriting_provenance(tmp_path):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config)
    seed = submit(session)
    a = submit(session, dict(cut=64, offset=64, guard="lt"), seed["candidate_id"])
    b = submit(session, dict(cut=64, offset=64, guard="le"), a["candidate_id"])
    original_ledger = session.ledger.read_bytes()
    session = open_session(tmp_path, config)
    repeated = submit(session, a["candidate"]["local_repair"], b["candidate_id"])
    assert repeated == a and repeated["candidate"]["parent"] == seed["candidate_id"]
    assert session.ledger.read_bytes() == original_ledger and session.budget()["budget_left"] == 2
    assert session.calls[-1]["arguments"]["parent_candidate_id"] == b["candidate_id"]
    assert not session.calls[-1]["candidate_budget_charged"]
    assert state._candidate_key(arguments(a["candidate"]["local_repair"], seed["candidate_id"])) == state._candidate_key(arguments(a["candidate"]["local_repair"], b["candidate_id"]))


def five_nodes(session):
    nodes = [submit(session)]
    for local in (dict(cut=64, offset=64, guard="lt"), dict(cut=64, offset=64, guard="le"),
                  dict(cut=64, offset=63, guard="le"), dict(cut=63, offset=63, guard="le")):
        nodes.append(submit(session, local, nodes[-1]["candidate_id"]))
    return nodes


def test_full_five_candidate_minimum_and_null_finish_are_durable(tmp_path):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config, reject_all=True)
    assert session.call("finish", {"candidate_id": None})["error"] == "minimum_candidates_not_met"
    five_nodes(session)
    assert session.budget()["budget_left"] == 0
    outcome = session.call("finish", {"candidate_id": None})
    assert outcome == dict(selected=None, completed=True, outcome="no_accepted_candidate")
    data = session.selection_path.read_bytes()
    session = open_session(tmp_path, config)
    assert session.call("finish", {"candidate_id": None}) == outcome
    assert session.call("submit_candidate", arguments())["error"] == "run_completed"
    assert session.selection_path.read_bytes() == data


def test_actual_selection_is_separate_from_any_repaired_candidate(tmp_path):
    config = write_run(tmp_path, arm="A")
    session = open_session(tmp_path, config)
    nodes = five_nodes(session)
    assert nodes[1]["accepted"]
    assert session.call("finish", {"candidate_id": None})["error"] == "select_an_accepted_candidate"
    assert session.call("finish", {"candidate_id": nodes[1]["candidate_id"]})["error"] == "select_fastest_accepted_candidate"
    assert session.call("finish", {"candidate_id": nodes[0]["candidate_id"]})["completed"]
    assert session.selection["ground_truth_correct"] is False


def test_new_candidate_after_five_evaluations_is_not_charged(tmp_path):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config)
    nodes = five_nodes(session)
    response = submit(session, dict(cut=63, offset=64, guard="le"), nodes[-1]["candidate_id"])
    assert response["error"] == "candidate_budget_exhausted"
    assert len(session.saved) == 5 and not session.calls[-1]["candidate_budget_charged"]


def test_failed_seed_cannot_be_replaced_or_refunded_after_restart(tmp_path):
    config = write_run(tmp_path)
    def fail(args, iteration):
        raise RuntimeError("simulated compiler failure")
    session = open_session(tmp_path, config, fail)
    assert submit(session)["error"] == "tool_error"
    session = open_session(tmp_path, config)
    assert submit(session)["error"] == "candidate_incomplete"
    assert submit(session, dict(cut=64, offset=64, guard="lt"))["error"] == "starting_candidate_required"
    assert session.budget()["budget_left"] == 4 and session.saved == []


def test_evaluator_cannot_replace_parent_provenance(tmp_path):
    config = write_run(tmp_path)
    evaluator = open_session(tmp_path, config).evaluate
    def changed(args, iteration):
        row, feedback = evaluator(args, iteration)
        row["candidate"]["parent"] = "invented-parent"
        return row, feedback
    session = open_session(tmp_path, config, changed)
    assert submit(session)["error"] == "tool_error"
    assert session.saved == [] and session.budget()["budget_left"] == 4


def test_restored_graph_rejects_a_future_or_foreign_parent(tmp_path):
    config = write_run(tmp_path)
    session = open_session(tmp_path, config)
    seed = submit(session)
    submit(session, dict(cut=64, offset=64, guard="lt"), seed["candidate_id"])
    rows = state._read_lines(session.ledger)
    rows[1]["candidate"]["parent"] = "not-an-earlier-node"
    session._write_lines(session.ledger, rows)
    with pytest.raises(ValueError, match="invalid parent edit"):
        open_session(tmp_path, config)


@pytest.mark.parametrize("arm,keys", [("A", None), ("B", {"gate"}), ("C", {"gate", "verdict", "diagnostics"})])
def test_local_graph_metadata_does_not_disclose_private_outcomes(tmp_path, arm, keys):
    config = write_run(tmp_path, arm=arm)
    session = open_session(tmp_path, config)
    first = submit(session)
    session = open_session(tmp_path, config)
    listed = session.call("list_candidates", {})["candidates"][0]
    assert first == listed and "ground_truth_correct" not in first
    assert first["verifier"] is None if keys is None else set(first["verifier"]) == keys
    assert "not public" not in json.dumps(listed)
    assert listed["candidate"]["local_repair"] == config["starting_candidate"]["local_repair"]


def test_real_mcp_registration_only_exposes_local_parameters(tmp_path, monkeypatch):
    pytest.importorskip("cake_ir")
    pytest.importorskip("mcp")
    from cakev import agent_server
    config = write_run(tmp_path)
    evaluator = open_session(tmp_path, config).evaluate
    class FakePipeline:
        def __init__(self, *args, **kwargs):
            pass
        def evaluate(self, candidate, iteration):
            row, feedback = evaluator(arguments(candidate.local_repair.to_dict(), candidate.parent), iteration)
            return types.SimpleNamespace(to_dict=lambda: row, feedback=feedback)
        def feedback_for_agent(self, record):
            return types.SimpleNamespace(to_dict=lambda: record.feedback)
    monkeypatch.setattr(agent_server, "Pipeline", FakePipeline)
    server = agent_server.create_server(tmp_path)
    def call(name, args):
        result = asyncio.run(server.call_tool(name, args))
        return json.loads(result.content[0].text)
    task = call("describe_task", {})
    assert task["threads"] == [128] and task["vector_width"] == [1] and task["rewrites"] == []
    assert task["local_domain"] == domain.public_domain("add")
    first = call("submit_candidate", dict(local_repair=config["starting_candidate"]["local_repair"], parent_candidate_id=None, rationale="test"))
    assert first["candidate"]["parent"] is None
    tools = asyncio.run(server.list_tools())
    tool_list = getattr(tools, "tools", tools)
    submit_tool = next(tool for tool in tool_list if tool.name == "submit_candidate")
    # MCP 2.x exposes Python field names in snake_case; older versions used
    # the wire-format alias directly. Check the same actual schema on both.
    schema = getattr(submit_tool, "input_schema", None)
    if schema is None:
        schema = submit_tool.inputSchema
    assert set(schema["properties"]) == {"local_repair", "parent_candidate_id", "rationale"}
