"""CPU source/event checks plus compiler-boundary tests for the held-out domain."""
import ast
from collections import defaultdict
import dataclasses
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import types

import pytest


ROOT = Path(__file__).parents[1]
PACKAGE = "_exec_repair_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "cakev")]
sys.modules[PACKAGE] = package
domain = importlib.import_module(PACKAGE + ".exec_repair")
diagnostics = importlib.import_module(PACKAGE + ".executable_diagnostics")
local = importlib.import_module(PACKAGE + ".local_repair")
hard = importlib.import_module(PACKAGE + ".hard_repair")
diverse = importlib.import_module(PACKAGE + ".diverse_repair")


def edit(node, **changes):
    return domain.ExecRepairParams(node.task_id, dict(node.params) | changes)


@pytest.mark.parametrize("task", domain.TASKS)
def test_each_heldout_source_has_16_connected_nodes_and_no_answer_labels(task):
    nodes = domain.all_variants(task)
    assert len(set(nodes)) == len({node.metadata_token for node in nodes}) == 16
    assert all(len(domain.neighbors(node)) == 4 for node in nodes)
    found, pending = {nodes[0]}, [nodes[0]]
    while pending:
        for node in domain.neighbors(pending.pop()):
            if node not in found:
                found.add(node); pending.append(node)
    assert found == set(nodes)
    public = domain.public_task(task)
    assert public["shape"] == 127 and public["schedule"] == {"threads": 128, "vector_width": 1}
    assert len(public["variants"]) == 16
    assert public["starting_candidate"] == domain.starting_variant(task).to_dict()
    assert not {"correct", "ground_truth", "shortest_repair_edits", "distance"}.intersection(public)
    assert len({domain.render_store(node, domain.task_spec(task)["op"]) for node in nodes}) == 16
    for field in domain.task_spec(task)["parameters"]:
        assert field in public["source_template"].lower()
    for site in domain.source_sites(task):
        assert "source_site: " + site in public["source_template"]


def test_canonical_identity_boolean_types_and_cross_task_boundary():
    node = domain.starting_variant("bitclear_pass")
    assert node.metadata_token == "cakev.exec-repair/v1:task=bitclear_pass:low_mask=1:high_mask=2:reverse_order=false:guard=le"
    assert domain.normalize(node.to_dict()) == node
    assert domain.changed_fields(node, edit(node, guard="lt")) == ("guard",)
    assert not domain.is_adjacent(node, node)
    assert not domain.is_adjacent(node, domain.starting_variant("halo_handoff"))
    with pytest.raises(ValueError, match="same task"):
        domain.changed_fields(node, domain.starting_variant("halo_handoff"))
    with pytest.raises(TypeError):
        node.params["guard"] = "lt"
    with pytest.raises(ValueError, match="legacy rewrites"):
        domain.identity_rewrites(["commute"], node)
    with pytest.raises(ValueError, match="frozen"):
        domain.render_store(node, "add")


@pytest.mark.parametrize("value", [None, {}, {"task_id": "missing", "params": {}},
    {"task_id": [], "params": {}},
    {"task_id": "halo_handoff", "params": {"left_shift": True, "right_shift": 1, "tile": 32, "guard": "le"}},
    {"task_id": "bitclear_pass", "params": {"low_mask": 1, "high_mask": 2, "reverse_order": 0, "guard": "le"}},
    {"task_id": "mirrored_branches", "params": {"reflect_low": True, "reflect_high": True, "pivot": 64.0, "guard": "lt"}},
    {"task_id": "halo_handoff", "params": {}, "correct": True}])
def test_bad_parameter_shapes_types_and_extra_labels_are_rejected(value):
    with pytest.raises(ValueError):
        domain.ExecRepairParams.from_dict(value)


def independent_writes(node):
    """Declarative source equations; does not call the production enumerator."""
    task, p = node.task_id, node.params
    result = {(task + ".base", (), t, t) for t in range(127)}
    limit = 127 if p["guard"] == "lt" else 128
    if task == "halo_handoff":
        for t in range(0, 128, p["tile"]):
            j = t + p["left_shift"]
            if 0 <= j < limit: result.add((task + ".left", (), t, j))
        for t in range(p["tile"] - 1, 128, p["tile"]):
            j = t - p["right_shift"]
            if 0 <= j < limit: result.add((task + ".right", (), t, j))
    elif task == "bitclear_pass":
        for phase, bit, field in ((0, 1, "low_mask"), (1, 2, "high_mask")):
            for t in range(128):
                if t & bit:
                    j = t - (t & p[field])
                    if j < limit: result.add((task + ".phase", (phase,), t, j))
    else:
        for t in range(128):
            side = "low" if t < p["pivot"] else "high"
            j = 126 - t if p["reflect_" + side] else t
            if 0 <= j < limit: result.add((task + "." + side, (), t, j))
    return result


@pytest.mark.parametrize("task", domain.TASKS)
def test_all_48_source_snapshots_match_independent_memory_equations(task):
    for node in domain.all_variants(task):
        snapshot = domain.source_event_provider(node.to_dict())
        expected_writes = independent_writes(node)
        expected = {(site, instance, tid, buffer, kind, j)
                    for site, instance, tid, j in expected_writes
                    for buffer, kind in (("X", "read"), ("Y", "read"), ("Out", "write"))}
        actual = {(e.source_site, e.instance, e.thread_id, e.buffer, e.access_kind, e.relative_index)
                  for e in snapshot.events}
        assert actual == expected and len(actual) == len(snapshot.events)
        assert len({e.event_id for e in snapshot.events}) == len(snapshot.events)
        assert snapshot.buffer_lengths == {"X": 127, "Y": 127, "Out": 127}
        assert snapshot.complete is snapshot.synchronization_free is snapshot.buffers_disjoint is True
        assert snapshot.thread_count == 128 and len(snapshot.source_hash) == 64
        assert snapshot.source_family == domain.DOMAIN_VERSION + ":" + task
        screen = domain.bounds_screen(node)
        expected_bad = {(site, instance, tid, buffer, kind, j) for site, instance, tid, buffer, kind, j in expected
                        if not 0 <= j < 127}
        actual_bad = {(e["source_site"], tuple(e["instance"]), e["thread_id"], e["buffer"], e["access_kind"], e["index"])
                      for e in screen["unsafe_accesses"]}
        assert actual_bad == expected_bad and screen["checked_accesses"] == len(expected)
        assert screen["status"] == ("unsafe" if expected_bad else "pass")
        assert not {"correct", "race", "coverage", "accepted"}.intersection(screen)


@pytest.mark.parametrize("task,change,site", [
    ("halo_handoff", {"right_shift": 0}, "right"),
    ("bitclear_pass", {"low_mask": 0}, "phase"),
    ("bitclear_pass", {"high_mask": 0}, "phase"),
])
def test_seed_bounds_are_safe_but_guard_is_needed_before_ownership_change(task, change, site):
    seed = domain.starting_variant(task)
    assert domain.bounds_screen(seed)["unsafe_accesses"] == []
    child = edit(seed, **change)
    bad = domain.bounds_screen(child)["unsafe_accesses"]
    assert {(e["source_site"], e["thread_id"], e["index"]) for e in bad} == {(task + "." + site, 127, 127)}
    assert {e["buffer"] for e in bad} == {"X", "Y", "Out"}
    assert domain.bounds_screen(edit(child, guard="lt"))["unsafe_accesses"] == []


@pytest.mark.parametrize("task,expected", [("halo_handoff", 3), ("bitclear_pass", 3), ("mirrored_branches", 2)])
def test_source_geometry_design_distance_is_not_a_gpu_outcome(task, expected):
    seed = domain.starting_variant(task)
    safe_ownership = []
    for node in domain.all_variants(task):
        owners = defaultdict(set)
        for _, _, thread, address in independent_writes(node):
            owners[address].add(thread)
        if set(owners) == set(range(127)) and all(len(threads) == 1 for threads in owners.values()):
            safe_ownership.append(node)
    assert min(len(domain.changed_fields(seed, node)) for node in safe_ownership) == expected
    # No geometry-derived truth/distance is exposed by the production domain.
    assert not hasattr(domain, "correct") and not hasattr(domain, "shortest_distance")


def race(t1, t2):
    return {"code": "DATA_RACE", "message":
            f"data race on Global[0xdeadbeef]: write by t{t1} at pc:7 conflicts with write by t{t2} at pc:11"}


@pytest.mark.parametrize("task,change", [("halo_handoff", {"left_shift": 0}), ("bitclear_pass", {"low_mask": 0})])
def test_injected_provider_replays_only_specific_witness_and_guard_prefix(task, change):
    seed = domain.starting_variant(task)
    provider = domain.source_event_provider
    witness = diagnostics.extract_witness(seed.to_dict(), race(0, 1), event_provider=provider)
    assert witness["confidence"] == "source_reconstructed"
    assert diagnostics.replay_witness(witness, seed.to_dict(), event_provider=provider)["status"] == "persists"
    prefix = edit(seed, guard="lt")
    assert diagnostics.replay_witness(witness, prefix.to_dict(), event_provider=provider)["status"] == "persists"
    cleared = diagnostics.replay_witness(witness, edit(prefix, **change).to_dict(), event_provider=provider)
    assert cleared["status"] == "cleared" and not cleared["clear_is_equivalence"]


def test_semantic_loop_identity_survives_execution_order_change_and_mirror_stays_ambiguous():
    seed = domain.starting_variant("bitclear_pass")
    first = domain.source_event_provider(seed.to_dict())
    other = domain.source_event_provider(edit(seed, reverse_order=True).to_dict())
    assert first.source_hash != other.source_hash
    assert {e.event_id for e in first.events} == {e.event_id for e in other.events}
    phase_order = lambda snapshot: [e.instance for e in snapshot.events if e.thread_id == 3 and e.access_kind == "write"]
    assert phase_order(first) == [(), (0,), (1,)] and phase_order(other) == [(), (1,), (0,)]
    witness = diagnostics.extract_witness(seed.to_dict(), race(0, 1), event_provider=domain.source_event_provider)
    assert diagnostics.replay_witness(witness, edit(seed, reverse_order=True).to_dict(), event_provider=domain.source_event_provider)["status"] == "persists"
    mirror = domain.starting_variant("mirrored_branches")
    uncertain = diagnostics.extract_witness(mirror.to_dict(), race(0, 126), event_provider=domain.source_event_provider)
    assert uncertain["confidence"] == "unknown" and uncertain["reason"] == "ambiguous_source_conflict"


@pytest.mark.parametrize("change", [
    {"schedule": {"threads": 256, "vector_width": 1}},
    {"schedule": {"threads": 128, "vector_width": True}},
    {"kernel": "f32_mul"}, {"rewrites": ["commute"]},
    {"diverse_repair": {"task_id": "read_index", "params": {}}},
])
def test_source_provider_rejects_launch_operation_or_transformation_drift(change):
    value = dict(kernel="f32_add", schedule={"threads": 128, "vector_width": 1}, rewrites=[],
                 exec_repair=domain.starting_variant("halo_handoff").to_dict())
    with pytest.raises(ValueError):
        domain.source_event_provider(value | change)


def candidate_class_without_compiler():
    class Schedule:
        def to_dict(self): return {"threads": 128, "vector_width": 1}
        @classmethod
        def from_dict(cls, value): return cls()
    scope = {"dataclass": dataclasses.dataclass, "ScheduleParams": Schedule,
             "json": json, "hashlib": hashlib, "__name__": __name__}
    for prefix, module in (("local", local), ("hard", hard), ("diverse", diverse), ("exec", domain)):
        scope["normalize_" + prefix + "_repair"] = module.normalize
        scope[("" if prefix == "local" else prefix + "_") + "identity_rewrites"] = module.identity_rewrites
    for file, name in (("kernels.py", "candidate_id"), ("agent_api.py", "Candidate")):
        path = ROOT / "cakev" / file
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    return scope["Candidate"], Schedule


def test_all_candidate_identities_roundtrip_with_no_old_identity_changes():
    Candidate, Schedule = candidate_class_without_compiler()
    ids = set()
    for task in domain.TASKS:
        for node in domain.all_variants(task):
            candidate = Candidate(domain.task_spec(task)["kernel"], Schedule(), exec_repair=node.to_dict())
            assert Candidate.from_dict(candidate.to_dict()).to_dict() == candidate.to_dict()
            payload = dict(kernel=candidate.kernel, schedule=candidate.params.to_dict(), rewrites=[node.metadata_token], target="sm_75")
            expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
            assert candidate.id("sm_75") == expected
            assert dataclasses.replace(candidate, parent="another").id("sm_75") == expected
            ids.add(expected)
    assert len(ids) == 48
    legacy = Candidate("f32_add", Schedule())
    assert legacy.id("sm_75") == "a8bd4ab296d5" and "exec_repair" not in legacy.to_dict()
    for extra in ({"local_repair": local.starting_variant("case_1")},
                  {"hard_repair": hard.starting_variant("case_1")},
                  {"diverse_repair": diverse.starting_variant("read_index")}):
        with pytest.raises(ValueError, match="mutually exclusive"):
            Candidate("f32_add", Schedule(), exec_repair=domain.starting_variant("halo_handoff"), **extra)


def test_pipeline_passes_exec_domain_by_keyword_without_consulting_legacy_truth():
    path = ROOT / "cakev/pipeline.py"
    tree = ast.parse(path.read_text())
    truth = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_ground_truth")
    pipeline = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Pipeline")
    method = next(n for n in pipeline.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate")
    probe = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), truth, probe], type_ignores=[])
    scope = {"time": time, "is_correct": lambda _: pytest.fail("consulted legacy labels"),
             "CandidateRecord": lambda **v: types.SimpleNamespace(**v, wall_s={})}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    Candidate, Schedule = candidate_class_without_compiler()
    candidate = Candidate("f32_add", Schedule(), exec_repair=domain.starting_variant("halo_handoff"))
    assert scope["_ground_truth"](candidate) is None
    instance = scope["Probe"]()
    def exporter(params, rewrites, local_repair, hard_repair, *, exec_repair):
        assert exec_repair == candidate.exec_repair
        return types.SimpleNamespace(ok=False, stage="contract")
    instance.export = exporter
    assert instance.evaluate(candidate, 0).stage == "contract"


@pytest.mark.parametrize("numeric_pass,verdict,expected", [
    (False, None, False), (True, "race", False), (True, "equivalent", True), (True, "unknown", None)])
def test_exec_pipeline_labels_are_only_actual_numeric_and_verifier_observations(monkeypatch, numeric_pass, verdict, expected):
    path = ROOT / "cakev/pipeline.py"
    tree = ast.parse(path.read_text())
    pipeline = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Pipeline")
    method = next(n for n in pipeline.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate")
    probe = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), probe], type_ignores=[])
    scope = {"__package__": PACKAGE, "time": time, "_ground_truth": lambda _: None,
             "Config": types.SimpleNamespace(B="B", C="C"),
             "CandidateRecord": lambda **v: types.SimpleNamespace(**v, wall_s={}, accepted=False, stage="export")}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    module_numeric = types.ModuleType(PACKAGE + ".numeric")
    module_numeric.numeric_check = lambda *a, **kw: types.SimpleNamespace(passed=numeric_pass, to_dict=lambda: {"passed": numeric_pass})
    monkeypatch.setitem(sys.modules, PACKAGE + ".numeric", module_numeric)
    Candidate, Schedule = candidate_class_without_compiler()
    candidate = Candidate("f32_add", Schedule(), exec_repair=domain.starting_variant("halo_handoff"))
    instance = scope["Probe"]()
    instance.export = lambda *a, **kw: types.SimpleNamespace(ok=True)
    instance._runtime = lambda _: object()
    instance._tensors = lambda: {}
    instance.reference_for = lambda _: object()
    instance._verify = lambda *a: types.SimpleNamespace(verdict=types.SimpleNamespace(value=verdict), passed=verdict == "equivalent")
    instance.contract, instance.config, instance.time_accepted, instance.shadow_verify = object(), "B", False, True
    record = instance.evaluate(candidate, 0)
    assert record.ground_truth_correct is expected
    assert record.accepted is (numeric_pass and verdict == "equivalent")


def compiler_contract(task):
    pytest.importorskip("cake_ir")
    from cakev.contracts import load_contract
    base = load_contract(domain.task_spec(task)["kernel"])
    return dataclasses.replace(base, numel=127, arguments=tuple(dataclasses.replace(arg, shape=(127,)) for arg in base.arguments))


@pytest.mark.parametrize("task", domain.TASKS)
@pytest.mark.parametrize("target", ["sm_75", "sm_80", "sm_89"])
def test_all_48_exports_bind_actual_source_and_keep_reference_independent(task, target, tmp_path):
    contract = compiler_contract(task)
    from cakev.agent_api import Candidate
    from cakev.contracts import ScheduleParams
    from cakev.exec_repair import source_event_provider as actual_provider
    from cakev.export import export_candidate
    schedule, ids = ScheduleParams(128, 1), set()
    for node in domain.all_variants(task):
        exported = export_candidate(contract, schedule, exec_repair=node.to_dict(), target=target,
                                    out_dir=tmp_path, emit_ptx=False, build_library=False)
        assert exported.ok, exported.diagnostics
        candidate = Candidate(contract.kernel, schedule, exec_repair=node.to_dict())
        assert exported.candidate_id == candidate.id(target)
        source = Path(exported.files["cuda"]).read_text()
        canonical_block = "\n".join(line.strip() for line in domain.render_store(node, contract.op).splitlines())
        canonical_source = "\n".join(line.strip() for line in source.splitlines())
        assert canonical_source.count(canonical_block) == 1
        snapshot = actual_provider(candidate.to_dict())
        expected_snapshot = domain.source_event_provider(node.to_dict())
        assert snapshot.source_hash == expected_snapshot.source_hash
        assert [e.to_dict() for e in snapshot.events] == [e.to_dict() for e in expected_snapshot.events]
        assert {(e.source_site, e.instance, e.thread_id, e.relative_index) for e in snapshot.events
                if e.buffer == "Out"} == independent_writes(node)
        ir = json.loads(Path(exported.files["ir"]).read_text())
        assert ir["metadata"]["cakev"]["rewrites"] == [node.metadata_token]
        assert exported.to_dict()["exec_repair"] == node.to_dict()
        assert "constexpr int64_t numel = 127LL;" in source
        ids.add(exported.candidate_id)
    reference = export_candidate(contract, schedule, target=target, out_dir=tmp_path, emit_ptx=False, build_library=False)
    assert reference.ok and reference.candidate_id not in ids and len(ids) == 16
    assert "exec_repair" not in reference.to_dict()


@pytest.mark.parametrize("change", ["operation", "shape", "schedule", "domain", "rewrites"])
def test_compiler_rejects_contract_drift_and_combined_domains(change, tmp_path):
    contract = compiler_contract("halo_handoff")
    from cakev.contracts import ScheduleParams
    from cakev.export import export_candidate
    extra = {}
    if change == "operation": contract = compiler_contract("bitclear_pass")
    if change == "shape": contract = dataclasses.replace(contract, numel=128)
    if change == "domain": extra["diverse_repair"] = diverse.starting_variant("read_index").to_dict()
    exported = export_candidate(contract, ScheduleParams(256 if change == "schedule" else 128, 1),
        ["commute"] if change == "rewrites" else (), exec_repair=domain.starting_variant("halo_handoff").to_dict(),
        target="sm_80", out_dir=tmp_path, emit_ptx=False, build_library=False, **extra)
    assert not exported.ok and any(e["code"].startswith("CAKEV-EXEC") for e in exported.errors)
