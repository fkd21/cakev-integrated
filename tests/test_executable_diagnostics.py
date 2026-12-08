"""CPU-only checks of candidate-scoped witness identity, not GPU labels."""
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys
import types

import pytest


# Import the pure source modules without cakev's optional compiler dependency.
PACKAGE = "_executable_diagnostics_cpu_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).parents[1] / "cakev")]
sys.modules[PACKAGE] = package
ed = importlib.import_module(PACKAGE + ".executable_diagnostics")
domain = importlib.import_module(PACKAGE + ".diverse_repair")


def node(task="tile_loop", **changes):
    seed = domain.starting_variant(task)
    return {"task_id": task, "params": dict(seed.params) | changes}


def race(t1=63, t2=0, address="0x1400fc", pc1=21, pc2=28):
    return {"code": "DATA_RACE", "message":
            f"data race on Global[{address}]: write by t{t1} at pc:{pc1} "
            f"conflicts with write by t{t2} at pc:{pc2}"}


def oob(thread=127, kind="access", width=4):
    return {"code": "OUT_OF_BOUNDS", "message":
            f"t{thread}: out-of-bounds Global {kind} at 0x1201fc (width {width}) at pc:16"}


def test_tile_unique_event_pair_and_loop_identity_survive_source_edits():
    witness = ed.extract_witness(node(), race())
    assert witness["confidence"] == "source_reconstructed"
    assert "not_exact_ptx_mapping" in witness["reason"]
    assert [(e["thread_id"], e["instance"], e["buffer"], e["relative_index"])
            for e in witness["events"]] == [(63, [0], "Out", 63), (0, [1], "Out", 63)]
    original = ed.replay_witness(witness, node())
    strict = ed.replay_witness(witness, node(guard="lt"))
    repaired = ed.replay_witness(witness, node(guard="lt", stride=64))
    assert original["status"] == strict["status"] == "persists"
    assert repaired["status"] == "cleared"
    assert strict["candidate_source_hash"] != witness["source_hash"]
    assert [e["event_id"] for e in strict["events"]] == [e["event_id"] for e in witness["events"]]
    assert repaired["events"][1]["relative_index"] == 64
    assert repaired["endpoint_only"] and not repaired["clear_is_equivalence"]


def test_disabling_an_event_clears_only_old_witness_not_missing_output_fault():
    witness = ed.extract_witness(node(), race())
    result = ed.replay_witness(witness, node(active=63))
    assert result["status"] == "cleared"
    assert result["events"][0] is None
    # This branch loses output 126. Replay never claims coverage/equivalence.
    writes = {e.relative_index for e in ed.diverse_event_provider(node(active=63)).events
              if e.access_kind == "write"}
    assert 126 not in writes
    assert not result["clear_is_equivalence"]
    assert not {"correct", "accepted", "equivalent"}.intersection(result)


def test_absolute_address_and_old_ptx_pc_do_not_disambiguate_source_events():
    first = ed.extract_witness(node(), race())
    renamed = ed.extract_witness(node(), race(address="0xdeadbeef", pc1=800, pc2=999))
    assert first["events"] == renamed["events"]
    assert first["source_hash"] == renamed["source_hash"]
    assert first["witness_id"] != renamed["witness_id"]  # provenance is retained
    ambiguous = ed.extract_witness(node("paired_ownership"), race(0, 1))
    assert ambiguous["confidence"] == "unknown"
    assert ambiguous["reason"] == "ambiguous_source_conflict"
    assert ed.replay_witness(ambiguous, node("paired_ownership", owners=1))["status"] == "unknown"


def test_race_does_not_choose_legal_event_over_an_unresolved_oob_event():
    witness = ed.extract_witness(node("paired_ownership"), race(126, 127))
    assert witness["confidence"] == "unknown"
    assert "unresolved_out_of_bounds" in witness["reason"]


def test_actual_generic_oob_format_is_unknown_when_buffer_or_operation_is_ambiguous():
    # Three enabled operations by t127 have the same relative index, but their
    # allocation bases and PTX-to-source identities are not in this diagnostic.
    candidate = node("read_index", x_shift=0, y_shift=0)
    witness = ed.extract_witness(candidate, oob())
    assert witness["confidence"] == "unknown"
    assert witness["reason"] == "ambiguous_out_of_bounds_event"
    assert ed.replay_witness(witness, node("read_index", x_shift=0, y_shift=0, guard="lt"))["status"] == "unknown"


def test_unique_oob_source_event_can_be_replayed_without_guessing_allocation_base():
    candidate = node("read_index", x_shift=1, y_shift=0)
    witness = ed.extract_witness(candidate, oob(126))
    assert witness["confidence"] == "source_reconstructed"
    assert witness["events"][0]["buffer"] == "X"
    assert witness["events"][0]["relative_index"] == 127
    assert ed.replay_witness(witness, candidate)["status"] == "persists"
    cleared = ed.replay_witness(witness, node("read_index", x_shift=0, y_shift=0))
    assert cleared["status"] == "cleared"
    assert not cleared["clear_is_equivalence"]  # t127 still has other OOB events


def test_explicit_access_kind_can_disambiguate_oob_but_not_multiple_reads():
    candidate = node("read_index", x_shift=0, y_shift=0)
    assert ed.extract_witness(candidate, oob(kind="write"))["confidence"] == "source_reconstructed"
    assert ed.extract_witness(candidate, oob(kind="read"))["confidence"] == "unknown"
    assert ed.extract_witness(candidate, oob(width=8))["confidence"] == "unknown"


@pytest.mark.parametrize("diagnostic", [
    {}, {"code": "UNINITIALIZED_READ", "message": "not supported"},
    {"code": "DATA_RACE", "message": "t0 conflicts with t63"},
    {"code": "DATA_RACE", "message": "write by t0 at pc:8 conflicts with t63 on 0x1400"},
    {"code": "OUT_OF_BOUNDS", "message": "t127 at pc:99 on 0xFFFF"},
    None,
])
def test_incomplete_or_unsupported_diagnostics_never_trigger_source_checks(diagnostic):
    def forbidden(_):
        pytest.fail("provider called without a usable diagnostic")
    result = ed.extract_witness(node(), diagnostic, event_provider=forbidden)
    assert result["confidence"] == "unknown" and result["cost"]["candidate_checks"] == 0


def test_cross_task_wrong_launch_malformed_witness_and_oob_race_move_are_unknown():
    witness = ed.extract_witness(node(), race())
    assert ed.replay_witness(witness, node("vector_tail"))["status"] == "unknown"
    modified = json.loads(json.dumps(witness))
    modified["events"][0]["relative_index"] += 1
    assert ed.replay_witness(modified, node())["status"] == "unknown"
    full = {"diverse_repair": node(), "kernel": "f32_mul",
            "schedule": {"threads": 256, "vector_width": 1}}
    assert ed.extract_witness(full, race())["confidence"] == "unknown"
    full["schedule"] = {"threads": 128, "vector_width": True}
    assert ed.extract_witness(full, race())["confidence"] == "unknown"
    full["schedule"] = {"threads": 128, "vector_width": 1}
    assert ed.extract_witness(full, race())["confidence"] == "source_reconstructed"
    full["rewrites"] = ["commute"]
    assert ed.extract_witness(full, race())["confidence"] == "unknown"


@pytest.mark.parametrize("task", domain.TASKS)
def test_all_96_nodes_match_source_bounds_without_consulting_any_labels(task):
    for candidate in domain.all_variants(task):
        snapshot = ed.diverse_event_provider(candidate.to_dict())
        ed._validate_snapshot(snapshot)
        expected = domain.bounds_screen(candidate)
        actual = {(e.thread_id, e.source_site, e.buffer, e.access_kind, e.relative_index)
                  for e in snapshot.events if not 0 <= e.relative_index < 127}
        assert actual == {(e["thread_id"], e["source_site"], e["buffer"], e["access_kind"], e["index"])
                          for e in expected["unsafe_accesses"]}
        assert len(snapshot.events) == expected["checked_accesses"]
        assert len({e.event_id for e in snapshot.events}) == len(snapshot.events)


def synthetic_provider(candidate):
    """Different future source family using exactly the same replay interface."""
    offset = candidate.get("offset", 2)
    events = (
        ed.SourceEvent("heldout.store", (0,), 0, "A", "write", offset),
        ed.SourceEvent("heldout.store", (0,), 1, "A", "write", candidate.get("other", offset)),
    )
    return ed.SourceSnapshot("heldout-source/v1", "heldout-provider/v1",
                             ed._digest(candidate), {"A": 8}, 2, events)


def test_injected_provider_supports_new_family_and_tracks_moved_relative_indices():
    witness = ed.extract_witness({"offset": 2}, race(0, 1), event_provider=synthetic_provider)
    assert witness["confidence"] == "source_reconstructed"
    for offset in (3, 5):
        result = ed.replay_witness(witness, {"offset": offset}, event_provider=synthetic_provider)
        assert result["status"] == "persists"
        assert {e["relative_index"] for e in result["events"]} == {offset}
    assert ed.replay_witness(witness, {"offset": 3, "other": 4}, event_provider=synthetic_provider)["status"] == "cleared"
    assert ed.replay_witness(witness, {"offset": 8}, event_provider=synthetic_provider)["status"] == "unknown"


@pytest.mark.parametrize("change", [
    {"complete": False}, {"synchronization_free": False}, {"buffers_disjoint": False},
    {"complete": "yes"}, {"thread_count": 3}, {"buffer_lengths": {"A": 9}},
    {"provider_version": "incompatible-v2"}, {"source_family": "unrelated-family"},
])
def test_untrusted_missing_events_or_changed_model_semantics_never_clear_witness(change):
    witness = ed.extract_witness({}, race(0, 1), event_provider=synthetic_provider)
    provider = lambda c: replace(synthetic_provider(c), **change)
    assert ed.replay_witness(witness, {}, event_provider=provider)["status"] == "unknown"


def test_duplicate_identity_is_unknown_and_work_is_counted_per_candidate():
    provider = lambda c: replace(synthetic_provider(c), events=(synthetic_provider(c).events[0],) * 2)
    assert ed.extract_witness({}, race(0, 1), event_provider=provider)["confidence"] == "unknown"
    witness = ed.extract_witness(node(), race())
    assert witness["cost"] == {"candidate_checks": 1, "events_enumerated": 384,
                                "event_tests": 384, "pair_tests": 4}
    result = ed.replay_witness(witness, node(guard="lt"))
    assert result["cost"] == {"candidate_checks": 1, "events_enumerated": 384,
                              "event_tests": 2, "pair_tests": 1}
    assert json.loads(json.dumps(witness)) == witness
    assert json.loads(json.dumps(result)) == result
