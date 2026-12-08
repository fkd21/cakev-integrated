"""Protocol/receipt guards without starting a GPU, subprocess, or model."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from tools import preflight_exec, run_exec_round


def load_launcher():
    path = ROOT / "cakev/exec_experiment.py"
    spec = importlib.util.spec_from_file_location("exec_launcher_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_gate(tmp_path):
    sources = {}
    for name in ("tools/audit_executable_diagnostics.py", "tools/diverse_evidence.py", "cakev/executable_diagnostics.py",
                 "cakev/diverse_repair.py", "cakev/repair_planner.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# controlled test fixture\n")
        sources[name.replace("/", "\\")] = preflight_exec.digest(path)
    checks = {key: True for key in ("real_preflight_valid", "exactly_96_nodes", "exactly_six_verified_endpoints",
        "independent_reconstruction_and_replay_match", "correct_endpoint_false_exclusions_zero",
        "terminal_filter_preserves_budget_paths", "nontrivial_terminal_shrink_observed",
        "all_historical_candidate_states_valid", "shared_planner_independent_checks_pass", "no_pipeline_or_torch_import")}
    data = dict(profile="executable_diagnostics_development_audit", passed=True, planner_audited=True,
                nodes=96, checks=checks, analysis_source_sha256=sources)
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(data))
    return path, data


def test_offline_gate_binds_all_checks_and_exact_tested_sources(tmp_path):
    path, data = fake_gate(tmp_path)
    gate = preflight_exec.verify_offline_gate(path, tmp_path)
    assert gate["sha256"] == preflight_exec.digest(path) and len(gate["analysis_source_sha256"]) == 5
    (tmp_path / "cakev/repair_planner.py").write_text("# changed after audit\n")
    with pytest.raises(ValueError, match="source differs"):
        preflight_exec.verify_offline_gate(path, tmp_path)


@pytest.mark.parametrize("failure", ["failed_check", "missing_check", "missing_source", "truthy_flag", "path_escape"])
def test_offline_gate_refuses_partial_truthy_or_unbound_receipts(tmp_path, failure):
    path, data = fake_gate(tmp_path)
    if failure == "failed_check": data["checks"]["terminal_filter_preserves_budget_paths"] = False
    if failure == "missing_check": data["checks"].pop("shared_planner_independent_checks_pass")
    if failure == "missing_source": data["analysis_source_sha256"].pop("cakev\\repair_planner.py")
    if failure == "truthy_flag": data["passed"] = "true"
    if failure == "path_escape": data["analysis_source_sha256"]["../outside.py"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        preflight_exec.verify_offline_gate(path, tmp_path)


@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
def test_round_command_and_launcher_agree_on_27_cells_and_all_five_caps(target):
    launcher = load_launcher()
    root = Path("test-evidence")
    command = run_exec_round.matrix_command(root, target)
    index = command.index("cakev.exec_experiment")
    parsed = launcher.parser().parse_args([str(x) for x in command[index + 1:]])
    assert (parsed.budget, parsed.max_tool_calls, parsed.max_source_inspections, parsed.max_witness_replays, parsed.timeout) == (5, 24, 64, 128, 900)
    assert parsed.target == target
    assert run_exec_round.frozen_configuration(target)["gpu_profile"] == {"sm_75":"t4", "sm_80":"a100", "sm_89":"l4"}[target]
    assert preflight_exec.parser().parse_args(["--target", target, "--offline-gate", "gate", "--out", "out"]).target == target
    matrix = launcher.expected_matrix(target)
    assert matrix == run_exec_round.frozen_configuration(target)["expected_matrix"]
    assert len(matrix) == 27 and len({(r["task_id"], r["repeat"], r["condition"]) for r in matrix}) == 27
    for task in launcher.TASK_IDS:
        rows = [r for r in matrix if r["task_id"] == task]
        assert [rows[i]["condition"] for i in (0, 3, 6)] == ["B", "C_text", "C_exec"]
    assert [r["matrix_index"] for r in matrix] == list(range(27))


@pytest.mark.parametrize("target,name,capability,expected", [
    ("sm_75", "Tesla T4", "7.5", "t4"),
    ("sm_80", "NVIDIA A100-SXM4-40GB", "8.0", "a100"),
    ("sm_80", "NVIDIA A100-PCIE-80GB", "8.0", "a100"),
    ("sm_89", "NVIDIA L4", "8.9", "l4"),
    ("sm_89", "L4", "8.9", "l4"),
])
def test_device_binding_requires_both_gpu_name_and_capability(target, name, capability, expected):
    device = dict(cuda_available=True, name=name, capability=capability)
    assert preflight_exec.validate_device(device, target) == expected
    with pytest.raises(ValueError):
        preflight_exec.validate_device(device, "sm_80" if target == "sm_75" else "sm_75")
    with pytest.raises(ValueError):
        preflight_exec.validate_device(device | {"cuda_available": False}, target)
    with pytest.raises(ValueError):
        preflight_exec.validate_device(device | {"name": "A30"}, target)


@pytest.mark.parametrize("name,capability", [("L40", "8.9"), ("NVIDIA L4S", "8.9"),
    ("NOTL4", "8.9"), ("NOT L4", "8.9"), ("NVIDIA T4", "8.9"), ("NVIDIA A100", "8.9"),
    ("NVIDIA L4", "8.0"), ("NVIDIA L4", "7.5")])
def test_l4_device_binding_rejects_aliases_and_other_capabilities(name, capability):
    with pytest.raises(ValueError, match="Expected actual L4"):
        preflight_exec.validate_device(dict(cuda_available=True, name=name, capability=capability), "sm_89")


def test_existing_matrix_marker_blocks_retry_before_any_runtime_or_source_access(tmp_path):
    (tmp_path / "agents_started.json").write_text("{}")
    with pytest.raises(FileExistsError, match="already attempted"):
        run_exec_round.agents(tmp_path, object())


def test_preflight_outcomes_require_real_observations_not_ground_truth_labels():
    assert preflight_exec.outcome({"ground_truth_correct": True}) == "unresolved"
    assert preflight_exec.outcome({"numeric": {"passed": False}, "ground_truth_correct": True}) == "incorrect"
    assert preflight_exec.outcome({"numeric": {"passed": True}, "verifier": {"verdict": "race"}}) == "incorrect"
    assert preflight_exec.outcome({"numeric": {"passed": True}, "verifier": {"verdict": "equivalent", "passed": True}}) == "correct"
    assert preflight_exec.outcome({"numeric": {"passed": True}, "verifier": {"verdict": "unknown"}}) == "unresolved"


def test_all_condition_prompts_share_seed_and_two_prefix_charges():
    launcher = load_launcher()
    for condition in launcher.CONDITIONS:
        prompt = launcher.agent_prompt(condition, {"task_id": "fixture", "params": {}})
        assert "edits=[]" in prompt and "two-edit plan is not one candidate" in prompt
        assert "64 source inspections" in prompt and "128 individual witness replays" in prompt
        assert "Do not voluntarily abandon" in prompt


def test_shortest_screened_path_distinguishes_semantic_loop_instances():
    class Node:
        def __init__(self, index): self.index = index
        def to_dict(self): return {"index": self.index}
    nodes = [Node(i) for i in range(3)]
    bad = lambda phase: {"unsafe_accesses": [dict(source_site="loop.store", instance=[phase],
        buffer="Out", access_kind="write", index=127, thread_id=127)]}
    domain = types.SimpleNamespace(starting_variant=lambda _: nodes[0], all_variants=lambda _: nodes,
        neighbors=lambda node: nodes[node.index+1:node.index+2],
        bounds_screen=lambda node: bad(node.index) if node.index < 2 else {"unsafe_accesses": []})
    good = {preflight_exec.node_key(nodes[2])}
    assert preflight_exec.shortest(domain, "fixture", good) == 2
    # An existing phase-0 violation does not excuse a new phase-1 violation
    # at the same buffer/index/source line; this edge must be blocked.
    assert preflight_exec.shortest(domain, "fixture", good, screened=True) is None
    domain.bounds_screen = lambda node: bad(0) if node.index < 2 else {"unsafe_accesses": []}
    assert preflight_exec.shortest(domain, "fixture", good, screened=True) == 2
