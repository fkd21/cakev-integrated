"""Domain and compiler-boundary checks; no GPU verdict is inferred here."""
import ast
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

import pytest

if importlib.util.find_spec("cake_ir") is not None:
    from cakev import local_repair as domain
else:
    # The domain itself is dependency-free; cakev.__init__ registers compiler
    # targets, so load just this module on machines without the compiler.
    spec = importlib.util.spec_from_file_location("local_repair_under_test", Path(__file__).parents[1] / "cakev/local_repair.py")
    domain = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = domain
    spec.loader.exec_module(domain)

LocalRepairParams = domain.LocalRepairParams
all_variants = domain.all_variants
changed_fields = domain.changed_fields
identity_rewrites = domain.identity_rewrites
is_adjacent = domain.is_adjacent
neighbors = domain.neighbors
public_domain = domain.public_domain
render_store = domain.render_store
starting_variant = domain.starting_variant


def test_complete_finite_edit_graph_and_neutral_catalog():
    nodes = all_variants()
    assert len(nodes) == len(set(nodes)) == 18
    assert [node.name for node in nodes] == ["v%02d" % i for i in range(1, 19)]
    assert all(len(neighbors(node)) == 5 for node in nodes)
    visited, pending = {nodes[0]}, [nodes[0]]
    while pending:
        for neighbor in neighbors(pending.pop()):
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    assert visited == set(nodes)
    public = public_domain("add")
    assert public["parameters"]["guard"] == {"lt": "<", "le": "<="}
    assert len(public["variants"]) == 18
    assert all(set(item) == {"name", "cut", "offset", "guard"} for item in public["variants"])
    assert "index + offset GUARD numel" in public["source_template"]
    assert "X[index + offset] + Y[index + offset]" in public["source_template"]


def test_edit_is_one_parameter_not_numeric_distance_or_parent_identity():
    parent = LocalRepairParams(63, 64, "lt")
    assert is_adjacent(parent, {"cut": 65, "offset": 64, "guard": "lt"})
    assert changed_fields(parent, LocalRepairParams(63, 64, "le")) == ("guard",)
    assert not is_adjacent(parent, parent)
    assert not is_adjacent(parent, LocalRepairParams(65, 65, "lt"))
    assert starting_variant("case_1") == LocalRepairParams(65, 64, "lt")
    assert starting_variant("case_2") == LocalRepairParams(65, 64, "le")
    with pytest.raises(ValueError):
        starting_variant("missing")


@pytest.mark.parametrize("value", [
    {"cut": True, "offset": 64, "guard": "lt"},
    {"cut": 64.0, "offset": 64, "guard": "lt"},
    {"cut": 62, "offset": 64, "guard": "lt"},
    {"cut": 64, "offset": 66, "guard": "lt"},
    {"cut": 64, "offset": 64, "guard": "<"},
    {"cut": 64, "offset": 64, "guard": "lt", "correct": True},
    {"cut": 64, "offset": 64},
    None,
])
def test_domain_rejects_noncanonical_parameter_sets(value):
    with pytest.raises(ValueError):
        LocalRepairParams.from_dict(value)


def test_store_template_keeps_both_stores_and_public_math():
    source = render_store(starting_variant("case_2"), "mul", ("A", "B"), "C", "  ")
    assert source.splitlines() == [
        "  if (index < 65) C[index] = A[index] * B[index];",
        "  if (index < 65 && index + 64 <= numel) C[index + 64] = A[index + 64] * B[index + 64];",
    ]
    assert len({identity_rewrites([], node) for node in all_variants()}) == 18
    assert identity_rewrites(["commute"], None) == ("commute",)
    with pytest.raises(ValueError):
        identity_rewrites(["commute"], starting_variant("case_1"))


def test_frozen_candidate_normalization_without_compiler_dependency():
    # Exercise the production dataclass initializer even on a CPU-only host
    # without cake-ir. This catches assignment in a frozen __post_init__.
    path = Path(__file__).parents[1] / "cakev/agent_api.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    candidate_class = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "Candidate")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), candidate_class], type_ignores=[])
    scope = {"dataclass": dataclasses.dataclass, "normalize_local_repair": domain.normalize, "__name__": __name__}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    candidate_type = scope["Candidate"]
    legacy = candidate_type("f32_add", object())
    assert legacy.local_repair is None
    local = candidate_type("f32_add", object(), local_repair={"cut": 65, "offset": 64, "guard": "lt"})
    assert local.local_repair == starting_variant("case_1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        local.local_repair = None


def _compiler_contract(name):
    pytest.importorskip("cake_ir")
    from cakev.contracts import load_contract
    base = load_contract(name)
    return dataclasses.replace(base, numel=127,
                               arguments=tuple(dataclasses.replace(arg, shape=(127,)) for arg in base.arguments))


@pytest.mark.parametrize("name, operator", [("f32_add", "+"), ("f32_mul", "*")])
def test_every_node_has_distinct_ir_source_identity_and_candidate_roundtrip(name, operator, tmp_path):
    contract = _compiler_contract(name)
    from cakev.agent_api import Candidate
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    params = ScheduleParams(128, 1)
    ids, digests, symbols = set(), set(), set()
    for node in all_variants():
        candidate = Candidate(name, params, (), parent="parent-a", rationale="local edit", local_repair=node)
        restored = Candidate.from_dict(candidate.to_dict())
        assert restored == candidate
        assert restored.local_repair == node
        assert dataclasses.replace(candidate, parent="parent-b").id("sm_80") == candidate.id("sm_80")
        exported = export_candidate(contract, params, local_repair=node, target="sm_80", out_dir=tmp_path,
                                    emit_ptx=False, build_library=False)
        assert exported.ok, exported.diagnostics
        assert exported.candidate_id == candidate.id("sm_80")
        assert exported.to_dict()["local_repair"] == node.to_dict()
        assert exported.rewrites == []
        ir = json.loads(Path(exported.files["ir"]).read_text())
        assert ir["metadata"]["cakev"]["rewrites"] == [node.metadata_token]
        source = Path(exported.files["cuda"]).read_text()
        assert render_store(node, contract.op).splitlines()[0] in source
        assert render_store(node, contract.op).splitlines()[1] in source
        assert "if (index < numel) Out[index]" not in source
        assert "constexpr int64_t numel = 127LL;" in source
        assert "cudaStream_t stream)" in source
        assert ", numel);" not in source
        assert "X[index] %s Y[index]" % operator in source
        ids.add(exported.candidate_id)
        digests.add(exported.ir_digest)
        symbols.add(exported.kernel_symbol)
    assert len(ids) == len(digests) == len(symbols) == 18
    ordinary = Candidate(name, params)
    ordinary_export = export_candidate(contract, params, target="sm_80", out_dir=tmp_path,
                                       emit_ptx=False, build_library=False)
    assert ordinary_export.ok
    assert ordinary_export.candidate_id == ordinary.id("sm_80")
    assert ordinary_export.candidate_id not in ids
    assert "local_repair" not in ordinary.to_dict()
    assert "local_repair" not in ordinary_export.to_dict()


@pytest.mark.parametrize("changes", [
    {"rewrites": ["commute"]},
    {"schedule": (256, 1)},
    {"schedule": (128, 2)},
    {"shape": 128},
    {"node": {"cut": 66, "offset": 64, "guard": "lt"}},
])
def test_export_rejects_out_of_domain_before_lowering(changes, tmp_path):
    contract = _compiler_contract("f32_add")
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    if "shape" in changes:
        contract = dataclasses.replace(contract, numel=changes["shape"])
    exported = export_candidate(contract, ScheduleParams(*changes.get("schedule", (128, 1))),
                                changes.get("rewrites", ()), local_repair=changes.get("node", starting_variant("case_1")),
                                target="sm_80", out_dir=tmp_path, emit_ptx=False, build_library=False)
    assert not exported.ok
    assert exported.stage == "contract"
    assert exported.kernel_symbol is None
    assert any(item["code"].startswith("CAKEV-LOCAL") for item in exported.errors)


def test_lowering_cannot_use_local_params_with_an_unkeyed_kernel():
    contract = _compiler_contract("f32_add")
    from cake_ir.backends.cuda import LoweringError
    from cakev.contracts import ScheduleParams
    from cakev.kernels import build_kernel
    from cakev.lowering import CakeVCodegen
    kernel = build_kernel(contract, ScheduleParams(128, 1), target="sm_80")
    with pytest.raises(LoweringError, match="LOCAL003"):
        CakeVCodegen(local_repair=starting_variant("case_1")).lower(kernel)
