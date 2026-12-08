"""CPU source invariants and synthetic-witness checks, not GPU proof labels."""
import ast
from collections import defaultdict, deque
import importlib
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).parents[1]
PACKAGE = "_filter_repair_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "cakev")]
sys.modules[PACKAGE] = package
domain = importlib.import_module(PACKAGE + ".filter_repair")
diagnostics = importlib.import_module(PACKAGE + ".executable_diagnostics")


def edit(node, **changes):
    return domain.FilterRepairParams(node.task_id, dict(node.params) | changes)


def independent_events(node):
    """Declarative source equations; never call the production enumerator."""
    task, p = node.task_id, node.params
    stores, probes = [], []
    if task == "packet_sweep":
        stores = [("base", (index % 4,), index // 4, index) for index in range(127)]
        for row in (0, 1):
            for col in (0, 1):
                displacement = row * p["row_step"] + col * p["col_step"]
                stores.extend(("sweep", (row, col), owner, 4 * ((owner + displacement) % 31))
                              for owner in range(31))
    else:
        stores = [("base", (), index, index) for index in range(127)]
        if task == "dispatch_scatter":
            for block in range(42):
                stores.extend(("dispatch", (), 3 * block + lane, 3 * block + p["d" + str(lane)])
                              for lane in range(3))
        else:
            for phase, field in enumerate(("probe_a", "probe_b")):
                probes.extend(("probe", (phase,), index, "Out", "read", (index + p[field]) % 127)
                              for index in range(127))
    result = {(task + "." + site, instance, owner, buffer, kind, index)
              for site, instance, owner, index in stores
              for buffer, kind in (("X", "read"), ("Y", "read"), ("Out", "write"))}
    result.update((task + "." + site, instance, owner, buffer, kind, index)
                  for site, instance, owner, buffer, kind, index in probes)
    return result


def source_geometry_safe(node):
    """Independent ownership/coverage predicate, used exclusively in tests."""
    events = independent_events(node)
    writers = defaultdict(set)
    for _, _, thread, buffer, kind, index in events:
        if buffer == "Out" and kind == "write":
            writers[index].add(thread)
    if set(writers) != set(range(127)) or any(len(owners) != 1 for owners in writers.values()):
        return False
    return all(writers[index] == {thread} for _, _, thread, buffer, kind, index in events
               if buffer == "Out" and kind == "read")


def first_conflict(node):
    by_address = defaultdict(list)
    for event in sorted(independent_events(node)):
        by_address[event[3], event[5]].append(event)
    for events in by_address.values():
        for index, left in enumerate(events):
            for right in events[index + 1:]:
                if left[2] != right[2] and "write" in (left[4], right[4]):
                    return left, right
    return None


def synthetic_race(left, right):
    # This deliberately invented diagnostic validates mechanics only. It is
    # never presented as an actual Volta result or a measured preflight label.
    return {"code": "DATA_RACE", "message":
        f"data race on Global[0xdeadbeef]: {left[4]} by t{left[2]} at pc:7 "
        f"conflicts with {right[4]} by t{right[2]} at pc:11"}


@pytest.mark.parametrize("task,size,distance,safe_count", [
    ("dispatch_scatter", 27, 3, 1), ("packet_sweep", 18, 2, 2), ("epilogue_readback", 18, 2, 2)])
def test_finite_connected_public_domains_and_source_geometry(task, size, distance, safe_count):
    nodes = domain.all_variants(task)
    assert len(nodes) == len(set(nodes)) == len({n.metadata_token for n in nodes}) == size
    assert len({domain.render_store(n, domain.task_spec(task)["op"]) for n in nodes}) == size
    pending, seen = [nodes[0]], {nodes[0]}
    while pending:
        for child in domain.neighbors(pending.pop()):
            assert domain.is_adjacent(child, child) is False
            if child not in seen:
                seen.add(child); pending.append(child)
    assert seen == set(nodes)
    safe = [n for n in nodes if source_geometry_safe(n)]
    assert len(safe) == safe_count
    assert min(len(domain.changed_fields(domain.starting_variant(task), n)) for n in safe) == distance
    public = domain.public_task(task)
    assert public["shape"] == 127 and public["schedule"] == {"threads": 128, "vector_width": 1}
    assert public["starting_candidate"] == domain.starting_variant(task).to_dict()
    assert len(public["variants"]) == size
    assert not {"correct", "ground_truth", "distance", "shortest_repair_edits", "preferred_edit"}.intersection(public)
    assert all(field in public["source_template"] for field in public["parameters"])
    assert all("source_site: " + site in public["source_template"] for site in public["source_sites"])
    assert not hasattr(domain, "source_geometry_safe") and not hasattr(domain, "shortest_distance")


@pytest.mark.parametrize("task", domain.TASKS)
def test_all_63_nodes_have_exact_complete_independent_source_events_and_safe_bounds(task):
    for node in domain.all_variants(task):
        expected = independent_events(node)
        snapshot = domain.source_event_provider(node.to_dict())
        actual = {(e.source_site, e.instance, e.thread_id, e.buffer, e.access_kind, e.relative_index)
                  for e in snapshot.events}
        assert actual == expected and len(actual) == len(snapshot.events)
        assert len({e.event_id for e in snapshot.events}) == len(snapshot.events)
        assert all(0 <= event[5] < 127 for event in expected)
        assert snapshot.buffer_lengths == {"X": 127, "Y": 127, "Out": 127}
        assert snapshot.thread_count == 128 and snapshot.complete and snapshot.synchronization_free and snapshot.buffers_disjoint
        assert snapshot.source_family == domain.DOMAIN_VERSION + ":" + task
        assert len(snapshot.source_hash) == 64
        screen = domain.bounds_screen(node)
        assert screen["status"] == "pass" and screen["unsafe_accesses"] == []
        assert screen["checked_accesses"] == len(expected)
        assert not {"race", "correct", "accepted", "coverage"}.intersection(screen)


def test_canonical_metadata_and_backward_compatible_candidate_transport():
    node = domain.starting_variant("dispatch_scatter")
    assert node.metadata_token == "cakev.filter-repair/v1:task=dispatch_scatter:d0=1:d1=2:d2=0"
    assert domain.normalize(node.to_dict()) == node
    assert domain.changed_fields(node, edit(node, d0=0)) == ("d0",)
    assert domain.identity_rewrites([], node) == (node.metadata_token,)
    wrapper = dict(kernel="f32_add", schedule={"threads": 128, "vector_width": 1}, rewrites=[], exec_repair=node.to_dict())
    assert domain.source_event_provider(wrapper) == domain.source_event_provider(node.to_dict())
    with pytest.raises(TypeError):
        node.params["d0"] = 0
    with pytest.raises(ValueError, match="legacy rewrites"):
        domain.identity_rewrites(["commute"], node)
    with pytest.raises(ValueError):
        domain.render_store(node, "mul")
    assert not domain.is_adjacent(node, domain.starting_variant("packet_sweep"))


@pytest.mark.parametrize("value", [None, {}, {"task_id": "missing", "params": {}},
    {"task_id": "dispatch_scatter", "params": {"d0": True, "d1": 2, "d2": 0}},
    {"task_id": "dispatch_scatter", "params": {"d0": 1.0, "d1": 2, "d2": 0}},
    {"task_id": "dispatch_scatter", "params": {"d0": 3, "d1": 2, "d2": 0}},
    {"task_id": "packet_sweep", "params": {"row_step": 1, "col_step": 2, "reverse_rows": 0}},
    {"task_id": "epilogue_readback", "params": {}, "correct": True}])
def test_bad_nodes_types_and_extra_labels_rejected(value):
    with pytest.raises(ValueError):
        domain.FilterRepairParams.from_dict(value)


@pytest.mark.parametrize("change", [{"kernel": "f32_mul"}, {"rewrites": ["commute"]},
    {"schedule": {"threads": 64, "vector_width": 1}}, {"schedule": {"threads": 128, "vector_width": True}},
    {"diverse_repair": {"task_id": "read_index", "params": {}}}])
def test_source_provider_rejects_compilation_or_launch_drift(change):
    node = domain.starting_variant("epilogue_readback")
    candidate = dict(kernel="f32_add", schedule={"threads": 128, "vector_width": 1}, rewrites=[], exec_repair=node.to_dict())
    with pytest.raises(ValueError):
        domain.source_event_provider(candidate | change)


def test_structures_and_volatile_readback_are_not_old_task_aliases():
    dispatch = domain.render_store(domain.starting_variant("dispatch_scatter"), "add")
    packet = domain.render_store(domain.starting_variant("packet_sweep"), "mul")
    readback = domain.render_store(domain.starting_variant("epilogue_readback"), "add")
    assert "switch (fr_lane)" in dispatch and "3 * (index / 3) + fr_dst" in dispatch
    assert "for (int fr_lane" in packet and "for (int fr_rstep" in packet and "for (int fr_col" in packet
    assert "const volatile float* fr_observe = Out" in readback and "fr_observe[fr_j]" in readback
    assert readback.index("Out[index] =") < readback.index("fr_observe[fr_j]")
    assert not {"halo_handoff", "bitclear_pass", "mirrored_branches"}.intersection(domain.TASKS)


@pytest.mark.parametrize("task,field", [("packet_sweep", "reverse_rows"), ("epilogue_readback", "reverse_probes")])
def test_semantic_instance_identity_survives_order_change(task, field):
    seed = domain.starting_variant(task)
    before, after = [domain.source_event_provider(n.to_dict()) for n in (seed, edit(seed, **{field: True}))]
    assert before.source_hash != after.source_hash
    assert {e.event_id for e in before.events} == {e.event_id for e in after.events}
    assert [e.event_id for e in before.events] != [e.event_id for e in after.events]


def test_synthetic_unique_and_ambiguous_witness_cases_abstain_honestly():
    provider = domain.source_event_provider
    dispatch = domain.starting_variant("dispatch_scatter")
    unique = diagnostics.extract_witness(dispatch.to_dict(), {"code": "DATA_RACE", "message":
        "data race on Global[0xdeadbeef]: write by t0 at pc:7 conflicts with write by t1 at pc:11"}, event_provider=provider)
    assert unique["confidence"] == "source_reconstructed"
    assert diagnostics.replay_witness(unique, edit(dispatch, d0=2).to_dict(), event_provider=provider)["status"] == "cleared"
    assert not source_geometry_safe(edit(dispatch, d0=2))
    readback = domain.starting_variant("epilogue_readback")
    message = {"code": "DATA_RACE", "message":
        "data race on Global[0xdeadbeef]: read by t0 at pc:7 conflicts with write by t1 at pc:11"}
    mapped = diagnostics.extract_witness(readback.to_dict(), message, event_provider=provider)
    assert mapped["confidence"] == "source_reconstructed"
    ambiguous = diagnostics.extract_witness(edit(readback, probe_b=1).to_dict(), message, event_provider=provider)
    assert ambiguous["confidence"] == "unknown" and ambiguous["reason"] == "ambiguous_source_conflict"
    packet = domain.starting_variant("packet_sweep")
    left, right = first_conflict(packet)
    abstention = diagnostics.extract_witness(packet.to_dict(), synthetic_race(left, right), event_provider=provider)
    assert abstention["confidence"] == "unknown" and abstention["reason"] == "ambiguous_source_conflict"


@pytest.mark.parametrize("task", domain.TASKS)
def test_synthetic_replay_matches_independent_events_and_never_excludes_geometry_safe_endpoint(task):
    """Synthetic CPU gate; real diagnostics and verified endpoints require GPU preflight."""
    nodes, provider = domain.all_variants(task), domain.source_event_provider
    safe = [node for node in nodes if source_geometry_safe(node)]
    witnesses = []
    for origin in nodes:
        conflict = first_conflict(origin)
        if conflict is None:
            assert source_geometry_safe(origin)
            continue
        witness = diagnostics.extract_witness(origin.to_dict(), synthetic_race(*conflict), event_provider=provider)
        witnesses.append(witness)
        for candidate in nodes:
            actual = diagnostics.replay_witness(witness, candidate.to_dict(), event_provider=provider)
            if witness["confidence"] == "unknown":
                assert actual["status"] == "unknown"
                continue
            independent = {event[:5]: event for event in independent_events(candidate)}
            historical = [(e["source_site"], tuple(e["instance"]), e["thread_id"], e["buffer"], e["access_kind"])
                          for e in witness["events"]]
            current = [independent.get(identity) for identity in historical]
            expected = "persists" if all(current) and current[0][3] == current[1][3] and current[0][5] == current[1][5] else "cleared"
            assert actual["status"] == expected
            assert actual["endpoint_only"] and not actual["clear_is_equivalence"]
            if candidate in safe:
                assert actual["status"] != "persists"
    # Endpoints and traversal prefixes are distinct: keeping every legal prefix
    # while filtering only complete goals preserves all source-safe endpoints.
    terminal = [n for n in safe if all(diagnostics.replay_witness(w, n.to_dict(), event_provider=provider)["status"] != "persists" for w in witnesses)]
    seed = domain.starting_variant(task)
    pending, seen, distance = deque([(seed, 0)]), {seed}, None
    while pending:
        parent, depth = pending.popleft()
        if parent in terminal:
            distance = depth; break
        for child in domain.neighbors(parent):
            if child not in seen:
                seen.add(child); pending.append((child, depth + 1))
    assert distance == min(len(domain.changed_fields(seed, node)) for node in safe)


def test_runtime_domain_does_not_import_or_read_oracle_artifacts():
    tree = ast.parse((ROOT / "cakev/filter_repair.py").read_text())
    imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(name.startswith(("tools", "torch", "cake_ir")) for name in imports)
    calls = [n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id if isinstance(n.func, ast.Name) else ""
             for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not {"open", "read_text", "read_bytes", "load_preflight", "shortest_repair"}.intersection(calls)
