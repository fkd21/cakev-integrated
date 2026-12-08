"""Three-store domain, candidate identity and compiler-boundary regressions.

No test-supplied label is used by the experiment runtime. Compiler tests run on
the configured Linux checkout; pure-domain checks also run without cake-ir.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]


def load_domain(name):
    spec = importlib.util.spec_from_file_location("test_hard_" + name, ROOT / "cakev" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


domain = load_domain("hard_repair")
legacy = load_domain("local_repair")


def test_full_64_node_edit_graph_and_neutral_public_catalog():
    nodes = domain.all_variants()
    assert len(nodes) == len(set(nodes)) == 64
    assert [node.name for node in nodes] == ["h%02d" % i for i in range(1, 65)]
    assert all(len(domain.neighbors(node)) == 6 for node in nodes)
    seen, pending = {nodes[0]}, [nodes[0]]
    while pending:
        for node in domain.neighbors(pending.pop()):
            if node not in seen:
                seen.add(node)
                pending.append(node)
    assert seen == set(nodes)
    public = domain.public_domain("add")
    assert public["schema"] == "cakev.hard-repair/v1"
    assert len(public["variants"]) == 64
    assert all(set(row) == {"name", *domain.FIELDS} for row in public["variants"])
    assert public["parameters"]["guard"] == {"lt": "<", "le": "<="}
    assert public["source_template"].count("Out[") == 3
    assert "correct" not in public and "shortest_repair_edits" not in public
    assert domain.starting_variant("case_1").to_dict() == dict(cut0=43, cut1=43, offset1=41, offset2=84, cut2=44, guard="lt")
    assert domain.changed_fields(domain.starting_variant("case_1"), domain.starting_variant("case_2")) == ("offset2",)
    assert not domain.is_adjacent(nodes[0], nodes[0])
    assert not domain.is_adjacent(nodes[0], nodes[-1])


@pytest.mark.parametrize("mutation", [
    {"cut0": True}, {"cut1": 42.0}, {"offset1": 40}, {"offset2": 85},
    {"cut2": 42}, {"guard": "<"}, {"correct": True},
])
def test_domain_rejects_noncanonical_or_label_parameters(mutation):
    value = domain.starting_variant("case_1").to_dict() | mutation
    with pytest.raises(ValueError):
        domain.HardRepairParams.from_dict(value)


def test_missing_parameter_and_unknown_seed_rejected():
    value = domain.starting_variant("case_1").to_dict()
    value.pop("guard")
    for invalid in (value, None, []):
        with pytest.raises(ValueError):
            domain.HardRepairParams.from_dict(invalid)
    with pytest.raises(ValueError):
        domain.starting_variant("unknown")


def test_three_store_source_and_distinct_metadata_are_preserved():
    node = domain.starting_variant("case_1")
    assert node.metadata_token == "cakev.hard-repair/v1:cut0=43:cut1=43:offset1=41:offset2=84:cut2=44:guard=lt"
    assert domain.render_store(node, "mul", ("A", "B"), "C", "  ").splitlines() == [
        "  if (index < 43) C[index] = A[index] * B[index];",
        "  if (index < 43 && index + 41 < numel) C[index + 41] = A[index + 41] * B[index + 41];",
        "  if (index < 44 && index + 84 < numel) C[index + 84] = A[index + 84] * B[index + 84];",
    ]
    assert len({domain.render_store(node, "add") for node in domain.all_variants()}) == 64
    assert len({domain.identity_rewrites([], node) for node in domain.all_variants()}) == 64
    with pytest.raises(ValueError):
        domain.identity_rewrites(["commute"], node)
    assert domain.identity_rewrites(["commute"], None) == ("commute",)


def candidate_class_without_compiler():
    class Schedule:
        def to_dict(self):
            return {"threads": 128, "vector_width": 1}

        @classmethod
        def from_dict(cls, value):
            assert value == {"threads": 128, "vector_width": 1}
            return cls()

    scope = {"dataclass": dataclasses.dataclass, "normalize_local_repair": legacy.normalize,
             "normalize_hard_repair": domain.normalize, "identity_rewrites": legacy.identity_rewrites,
             "hard_identity_rewrites": domain.identity_rewrites, "ScheduleParams": Schedule,
             "json": json, "hashlib": hashlib, "__name__": __name__}
    for filename, classname in (("kernels.py", "candidate_id"), ("agent_api.py", "Candidate")):
        path = ROOT / "cakev" / filename
        node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == classname)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope["Candidate"], Schedule


def test_candidate_roundtrip_hash_and_domain_exclusion_without_compiler():
    Candidate, Schedule = candidate_class_without_compiler()
    ids = set()
    for node in domain.all_variants():
        candidate = Candidate("f32_add", Schedule(), hard_repair=node.to_dict(), parent="earlier", rationale="one edit")
        restored = Candidate.from_dict(candidate.to_dict())
        assert restored.to_dict() == candidate.to_dict()
        assert "local_repair" not in candidate.to_dict()
        payload = dict(kernel="f32_add", schedule={"threads": 128, "vector_width": 1},
                       rewrites=[node.metadata_token], target="sm_75")
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        assert candidate.id("sm_75") == expected
        assert dataclasses.replace(candidate, parent="another").id("sm_75") == expected
        ids.add(expected)
    assert len(ids) == 64
    ordinary = Candidate("f32_add", Schedule())
    assert "hard_repair" not in ordinary.to_dict()
    local = Candidate("f32_add", Schedule(), local_repair=legacy.starting_variant("case_1"))
    assert local.id("sm_75") not in ids and ordinary.id("sm_75") not in ids
    with pytest.raises(ValueError, match="mutually exclusive"):
        Candidate("f32_add", Schedule(), local_repair=legacy.starting_variant("case_1"), hard_repair=domain.starting_variant("case_1"))
    with pytest.raises(ValueError, match="legacy rewrites"):
        Candidate("f32_add", Schedule(), rewrites=("commute",), hard_repair=domain.starting_variant("case_1")).id("sm_75")


def compiler_contract(name):
    pytest.importorskip("cake_ir")
    from cakev.contracts import load_contract
    base = load_contract(name)
    return dataclasses.replace(base, numel=127,
                               arguments=tuple(dataclasses.replace(arg, shape=(127,)) for arg in base.arguments))


@pytest.mark.parametrize("name", ["f32_add", "f32_mul"])
def test_all_64_exports_key_source_ir_and_reference_separately(name, tmp_path):
    contract = compiler_contract(name)
    from cakev.agent_api import Candidate
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    ids, ir_digests, symbols = set(), set(), set()
    schedule = ScheduleParams(128, 1)
    for node in domain.all_variants():
        candidate = Candidate(name, schedule, hard_repair=node.to_dict())
        result = export_candidate(contract, schedule, hard_repair=node.to_dict(), target="sm_80", out_dir=tmp_path,
                                  emit_ptx=False, build_library=False)
        assert result.ok, result.diagnostics
        assert result.candidate_id == candidate.id("sm_80")
        assert result.to_dict()["hard_repair"] == node.to_dict() and "local_repair" not in result.to_dict()
        source = Path(result.files["cuda"]).read_text(encoding="utf-8")
        ir = json.loads(Path(result.files["ir"]).read_text(encoding="utf-8"))
        assert ir["metadata"]["cakev"]["rewrites"] == [node.metadata_token]
        assert all(line in source for line in domain.render_store(node, contract.op).splitlines())
        assert "if (index < numel) Out[index]" not in source
        assert "constexpr int64_t numel = 127LL;" in source and "cudaStream_t stream)" in source
        assert ", numel);" not in source
        ids.add(result.candidate_id)
        ir_digests.add(result.ir_digest)
        symbols.add(result.kernel_symbol)
    assert len(ids) == len(ir_digests) == len(symbols) == 64
    reference = export_candidate(contract, schedule, target="sm_80", out_dir=tmp_path,
                                 emit_ptx=False, build_library=False)
    assert reference.ok and reference.candidate_id not in ids
    source = Path(reference.files["cuda"]).read_text(encoding="utf-8")
    assert "if (index < numel) Out[index]" in source and "cakev.hard-repair/" not in source


@pytest.mark.parametrize("changes", [
    {"rewrites": ["commute"]}, {"schedule": (256, 1)}, {"schedule": (128, 2)}, {"shape": 128},
    {"local_repair": {"cut": 65, "offset": 64, "guard": "lt"}},
    {"node": dict(cut0=44, cut1=43, offset1=41, offset2=84, cut2=44, guard="lt")},
])
def test_export_rejects_out_of_domain_hard_parameters(changes, tmp_path):
    contract = compiler_contract("f32_add")
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    if "shape" in changes:
        contract = dataclasses.replace(contract, numel=changes["shape"])
    result = export_candidate(contract, ScheduleParams(*changes.get("schedule", (128, 1))),
                              changes.get("rewrites", ()), hard_repair=changes.get("node", domain.starting_variant("case_1").to_dict()),
                              local_repair=changes.get("local_repair"), target="sm_80", out_dir=tmp_path,
                              emit_ptx=False, build_library=False)
    assert not result.ok and result.stage == "contract"
    assert any(item["code"].startswith("CAKEV-HARD") for item in result.errors)


def test_unkeyed_hard_lowering_is_rejected():
    contract = compiler_contract("f32_add")
    from cake_ir.backends.cuda import LoweringError
    from cakev.contracts import ScheduleParams
    from cakev.kernels import build_kernel
    from cakev.lowering import CakeVCodegen
    kernel = build_kernel(contract, ScheduleParams(128, 1), target="sm_80")
    with pytest.raises(LoweringError, match="HARD003"):
        CakeVCodegen(hard_repair=domain.starting_variant("case_1").to_dict()).lower(kernel)


def test_hard_candidates_have_no_construction_truth_labels():
    Candidate, Schedule = candidate_class_without_compiler()
    path = ROOT / "cakev/pipeline.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "_ground_truth")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])

    def forbidden_label_lookup(*_):
        raise AssertionError("hard candidates must not consult the rewrite-label oracle")

    scope = {"is_correct": forbidden_label_lookup}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    assert all(scope["_ground_truth"](Candidate("f32_add", Schedule(), hard_repair=node.to_dict())) is None
               for node in domain.all_variants())
