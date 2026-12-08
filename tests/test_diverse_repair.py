"""Domain/compiler boundaries and bounds-only screening without a GPU oracle."""
import ast
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import pytest

ROOT = Path(__file__).parents[1]


def load_domain(name):
    spec = importlib.util.spec_from_file_location("test_diverse_" + name, ROOT / "cakev" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


domain = load_domain("diverse_repair")
local = load_domain("local_repair")
hard = load_domain("hard_repair")


def edit(node, **changes):
    return domain.DiverseRepairParams(node.task_id, dict(node.params) | changes)


@pytest.mark.parametrize("task", domain.TASKS)
def test_each_source_task_has_16_connected_nodes_and_neutral_public_contract(task):
    nodes = domain.all_variants(task)
    assert len(set(nodes)) == 16
    assert len({node.metadata_token for node in nodes}) == 16
    assert all(len(domain.neighbors(node)) == 4 for node in nodes)
    seen, pending = {nodes[0]}, [nodes[0]]
    while pending:
        for other in domain.neighbors(pending.pop()):
            if other not in seen:
                seen.add(other)
                pending.append(other)
    assert seen == set(nodes)
    task_view = domain.public_task(task)
    assert task_view["starting_candidate"] == domain.starting_variant(task).to_dict()
    assert task_view["shape"] == 127 and task_view["schedule"] == {"threads": 128, "vector_width": 1}
    assert len(task_view["variants"]) == 16
    assert not {"correct", "ground_truth", "shortest_repair_edits", "distance"}.intersection(task_view)
    assert len({domain.render_store(node, domain.task_spec(task)["op"]) for node in nodes}) == 16
    for field in domain.task_spec(task)["parameters"]:
        assert field in task_view["source_template"].lower()
    for site in domain.source_sites(task):
        assert "source_site: " + site in task_view["source_template"]


def test_task_identity_is_canonical_and_cross_task_edits_are_disallowed():
    node = domain.starting_variant("warp_transpose")
    assert node.metadata_token == "cakev.diverse-repair/v1:task=warp_transpose:warp_shift=4:warp_stride=3:read_basis=mapped:guard=le"
    assert domain.normalize(node.to_dict()) == node
    assert domain.changed_fields(node, edit(node, guard="lt")) == ("guard",)
    assert not domain.is_adjacent(node, node)
    assert not domain.is_adjacent(node, domain.starting_variant("read_index"))
    with pytest.raises(ValueError, match="same task"):
        domain.changed_fields(node, domain.starting_variant("read_index"))
    with pytest.raises(TypeError):
        node.params["warp_shift"] = 5
    with pytest.raises(ValueError, match="legacy rewrites"):
        domain.identity_rewrites(["commute"], node)
    with pytest.raises(ValueError, match="frozen"):
        domain.render_store(node, "mul")


@pytest.mark.parametrize("value", [
    {"task_id": "unknown", "params": {}}, {"task_id": [], "params": {}},
    {"task_id": "read_index", "params": {"x_shift": True, "y_shift": 1, "output_xor": 0, "guard": "lt"}},
    {"task_id": "read_index", "params": {"x_shift": 0.0, "y_shift": 1, "output_xor": 0, "guard": "lt"}},
    {"task_id": "read_index", "params": {"x_shift": 0, "y_shift": 1, "output_xor": 0, "guard": "<"}},
    {"task_id": "read_index", "params": {}}, {"task_id": "read_index", "params": {}, "correct": True}, None,
])
def test_invalid_node_shapes_values_and_labels_are_rejected(value):
    with pytest.raises(ValueError):
        domain.DiverseRepairParams.from_dict(value)


def test_bounds_screen_reports_addresses_but_does_not_act_as_correctness_oracle():
    # Both these nodes have accesses confined to the arrays. The screen makes
    # no assertion about duplicated ownership or missing output coverage.
    for node in [domain.starting_variant("tile_loop"), domain.starting_variant("vector_tail")]:
        screen = domain.bounds_screen(node)
        assert screen["status"] == "pass" and screen["unsafe_accesses"] == []
        assert not {"correct", "race", "coverage", "accepted"}.intersection(screen)
    paired = domain.bounds_screen(domain.starting_variant("paired_ownership"))
    assert paired["checked_accesses"] == 768
    assert {(x["thread_id"], x["source_site"], x["buffer"], x["index"]) for x in paired["unsafe_accesses"]} == {
        (thread, "paired_ownership.second", buffer, 127) for thread in (126, 127) for buffer in ("X", "Y", "Out")}
    read = domain.bounds_screen(domain.starting_variant("read_index"))
    assert {(x["buffer"], x["index"]) for x in read["unsafe_accesses"]} == {
        ("X", 127), ("X", 128), ("Y", 127), ("Y", 128), ("Out", 127)}


def test_source_bound_regression_can_require_guard_before_other_local_edit():
    parent = domain.starting_variant("parity_partition")
    assert domain.bounds_screen(parent)["unsafe_accesses"] == []
    child = edit(parent, odd_mod=2)
    unsafe = domain.bounds_screen(child)["unsafe_accesses"]
    assert {(x["source_site"], x["index"]) for x in unsafe} == {("parity_partition.odd", 127)}
    assert domain.bounds_screen(edit(child, guard="lt"))["unsafe_accesses"] == []


@pytest.mark.parametrize("task", domain.TASKS)
def test_all_node_bounds_reports_use_public_sites_and_local_addresses(task):
    for node in domain.all_variants(task):
        report = domain.bounds_screen(node)
        assert report["checked_threads"] == 128 and report["checked_accesses"] % 3 == 0
        assert report["elapsed_s"] >= 0
        assert report["status"] == ("unsafe" if report["unsafe_accesses"] else "pass")
        for access in report["unsafe_accesses"]:
            assert access["source_site"] in domain.source_sites(task)
            assert access["index"] in (127, 128)
            assert 0 <= access["thread_id"] < 128


def test_actual_witness_links_are_conservative_and_no_address_base_is_assumed():
    node = domain.starting_variant("paired_ownership")
    diag = {"code": "DATA_RACE", "message": "data race on Global[0x990000]: write by t0 at pc:7 conflicts with write by t1 at pc:7"}
    links = domain.map_diagnostic(node, diag)
    assert links["mapping_level"] == "conservative"
    assert links["source_sites"] == ["paired_ownership.first", "paired_ownership.second"]
    assert links["witness"] == {"thread_ids": [0, 1], "addresses": ["0x990000"], "pcs": [7]}
    assert links["parameters"] == list(node.params)
    for missing in [{"code": "DATA_RACE", "message": "race"},
                    {"code": "DATA_RACE", "message": "write by t1"},
                    {"code": "UNSUPPORTED", "message": diag["message"]}]:
        unmapped = domain.map_diagnostic(node, missing)
        assert unmapped["mapping_level"] == "unmapped" and unmapped["parameters"] == []


def candidate_class_without_compiler():
    class Schedule:
        def to_dict(self): return {"threads": 128, "vector_width": 1}
        @classmethod
        def from_dict(cls, value): return cls()
    scope = {"dataclass": dataclasses.dataclass, "normalize_local_repair": local.normalize,
             "normalize_hard_repair": hard.normalize, "normalize_diverse_repair": domain.normalize,
             "identity_rewrites": local.identity_rewrites, "hard_identity_rewrites": hard.identity_rewrites,
             "diverse_identity_rewrites": domain.identity_rewrites, "ScheduleParams": Schedule,
             "json": json, "hashlib": hashlib, "__name__": __name__}
    for file, name in [("kernels.py", "candidate_id"), ("agent_api.py", "Candidate")]:
        path = ROOT / "cakev" / file
        node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope["Candidate"], Schedule


def test_96_candidate_hashes_roundtrip_and_no_construction_truth_labels():
    Candidate, Schedule = candidate_class_without_compiler()
    truth_path = ROOT / "cakev/pipeline.py"
    truth = next(node for node in ast.parse(truth_path.read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef) and node.name == "_ground_truth")
    scope = {"is_correct": lambda _: pytest.fail("diverse candidate consulted legacy truth lookup")}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), truth], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(truth_path), "exec"), scope)
    ids = set()
    for task in domain.TASKS:
        for node in domain.all_variants(task):
            candidate = Candidate(domain.task_spec(task)["kernel"], Schedule(), diverse_repair=node.to_dict())
            assert Candidate.from_dict(candidate.to_dict()).to_dict() == candidate.to_dict()
            payload = dict(kernel=candidate.kernel, schedule=candidate.params.to_dict(), rewrites=[node.metadata_token], target="sm_75")
            expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
            assert candidate.id("sm_75") == expected and scope["_ground_truth"](candidate) is None
            assert dataclasses.replace(candidate, parent="different").id("sm_75") == expected
            ids.add(expected)
    assert len(ids) == 96
    with pytest.raises(ValueError, match="mutually exclusive"):
        Candidate("f32_add", Schedule(), hard_repair=hard.starting_variant("case_1"), diverse_repair=domain.starting_variant("read_index"))


def test_pipeline_evaluation_preserves_legacy_export_call_and_passes_new_domain_by_keyword():
    """Existing injected exporters must not need an additional positional arg."""
    path = ROOT / "cakev/pipeline.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    pipeline = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Pipeline")
    method = next(node for node in pipeline.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
    test_class = ast.ClassDef(name="ProbePipeline", bases=[], keywords=[], body=[method], decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), test_class], type_ignores=[])
    scope = {"time": time, "_ground_truth": lambda candidate: None,
             "CandidateRecord": lambda **values: types.SimpleNamespace(**values, wall_s={})}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    instance = scope["ProbePipeline"]()
    calls = []

    def legacy_export(params, rewrites, local_repair, hard_repair):
        calls.append((params, rewrites, local_repair, hard_repair))
        return types.SimpleNamespace(ok=False, stage="contract")

    Candidate, Schedule = candidate_class_without_compiler()
    instance.export = legacy_export
    candidate = Candidate("f32_add", Schedule())
    assert instance.evaluate(candidate, 0).stage == "contract" and len(calls) == 1

    def diverse_export(params, rewrites, local_repair, hard_repair, *, diverse_repair):
        assert diverse_repair.to_dict() == domain.starting_variant("read_index").to_dict()
        return types.SimpleNamespace(ok=False, stage="contract")

    instance.export = diverse_export
    candidate = Candidate("f32_add", Schedule(), diverse_repair=domain.starting_variant("read_index"))
    assert instance.evaluate(candidate, 0).stage == "contract"


def compiler_contract(task):
    pytest.importorskip("cake_ir")
    from cakev.contracts import load_contract
    base = load_contract(domain.task_spec(task)["kernel"])
    return dataclasses.replace(base, numel=127, arguments=tuple(dataclasses.replace(arg, shape=(127,)) for arg in base.arguments))


@pytest.mark.parametrize("task", domain.TASKS)
def test_all_task_exports_bind_identity_source_ir_and_independent_reference(task, tmp_path):
    contract = compiler_contract(task)
    from cakev.agent_api import Candidate
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    schedule, ids = ScheduleParams(128, 1), set()
    for node in domain.all_variants(task):
        result = export_candidate(contract, schedule, diverse_repair=node.to_dict(), target="sm_80", out_dir=tmp_path, emit_ptx=False, build_library=False)
        assert result.ok, result.diagnostics
        assert result.candidate_id == Candidate(contract.kernel, schedule, diverse_repair=node.to_dict()).id("sm_80")
        source = Path(result.files["cuda"]).read_text(encoding="utf-8")
        assert all(line.strip() in source for line in domain.render_store(node, contract.op).splitlines())
        ir = json.loads(Path(result.files["ir"]).read_text(encoding="utf-8"))
        assert ir["metadata"]["cakev"]["rewrites"] == [node.metadata_token]
        assert result.to_dict()["diverse_repair"] == node.to_dict()
        assert "constexpr int64_t numel = 127LL;" in source and ", numel);" not in source
        ids.add(result.candidate_id)
    reference = export_candidate(contract, schedule, target="sm_80", out_dir=tmp_path, emit_ptx=False, build_library=False)
    assert reference.ok and reference.candidate_id not in ids and len(ids) == 16
    assert "if (index < numel) Out[index]" in Path(reference.files["cuda"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["operation", "shape", "schedule", "domain", "rewrites"])
def test_diverse_export_rejects_outside_frozen_compiler_contract(change, tmp_path):
    contract = compiler_contract("read_index")
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    extra = {}
    if change == "operation": contract = compiler_contract("tile_loop")
    if change == "shape": contract = dataclasses.replace(contract, numel=128)
    if change == "domain": extra["hard_repair"] = hard.starting_variant("case_1").to_dict()
    result = export_candidate(contract, ScheduleParams(256 if change == "schedule" else 128, 1),
        ["commute"] if change == "rewrites" else (), diverse_repair=domain.starting_variant("read_index").to_dict(),
        target="sm_80", out_dir=tmp_path, emit_ptx=False, build_library=False, **extra)
    assert not result.ok and any(item["code"].startswith("CAKEV-DIVERSE") for item in result.errors)
