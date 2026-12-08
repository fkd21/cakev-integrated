"""Replay one supplied verifier witness against source-level memory events.

This is neither an equivalence checker nor a search policy. ``cleared`` means
only that the reconstructed event(s) no longer exhibit the old fault. A node
with a persistent witness can still be a necessary intermediate repair node.
Absolute GPU addresses and PTX PCs are retained as provenance, never used as
source identities or translated using an assumed allocation base.

The default provider covers the six existing data-independent, single-CTA,
FP32 templates. New domains supply an explicit ``SourceSnapshot`` provider;
that provider must enumerate *all enabled* memory events with stable identities
and truthfully declare its synchronization/aliasing assumptions. No preflight,
correctness labels, reference outputs, compiler or GPU calls are used here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Callable, Mapping


SCHEMA = "cakev.executable-witness/v1"
REPLAY_SCHEMA = "cakev.witness-replay/v1"
PROVIDER_VERSION = "cakev.diverse-source-events/v1"


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode()).hexdigest()


@dataclass(frozen=True)
class SourceEvent:
    """An enabled scalar access; instance identifies dynamic loop iterations.

    Relative indices are in FP32 elements. Identity deliberately excludes the
    index, so the same source operation can move when a parameter changes.
    """
    source_site: str
    instance: tuple[int, ...]
    thread_id: int
    buffer: str
    access_kind: str
    relative_index: int
    width_bytes: int = 4

    @property
    def event_id(self) -> str:
        return _digest([self.source_site, list(self.instance), self.thread_id,
                        self.buffer, self.access_kind])

    def to_dict(self) -> dict[str, Any]:
        return dict(event_id=self.event_id, source_site=self.source_site,
                    instance=list(self.instance), thread_id=self.thread_id,
                    buffer=self.buffer, access_kind=self.access_kind,
                    relative_index=self.relative_index, width_bytes=self.width_bytes)


@dataclass(frozen=True)
class SourceSnapshot:
    """Trusted provider contract for a single candidate, not a correctness label.

    ``source_hash`` must identify the rendered source and its launch/buffer
    contract. ``source_family`` and ``provider_version`` must change if event
    identities or their semantics cease to be compatible across candidates.
    The current replay implementation supports FP32 scalar events only.
    """
    source_family: str
    provider_version: str
    source_hash: str
    buffer_lengths: Mapping[str, int]
    thread_count: int
    events: tuple[SourceEvent, ...]
    complete: bool = True
    synchronization_free: bool = True
    buffers_disjoint: bool = True


EventProvider = Callable[[Mapping[str, Any]], SourceSnapshot]


def _diverse_node(candidate: Mapping[str, Any]):
    from .diverse_repair import normalize, task_spec
    if not isinstance(candidate, Mapping):
        raise ValueError("candidate must be a mapping")
    if "diverse_repair" in candidate:
        value = candidate["diverse_repair"]
        if candidate.get("rewrites") or candidate.get("local_repair") or candidate.get("hard_repair"):
            raise ValueError("unsupported source transformations")
        schedule = candidate.get("schedule", {"threads": 128, "vector_width": 1})
        if (schedule != {"threads": 128, "vector_width": 1}
                or any(type(v) is not int for v in schedule.values())):
            raise ValueError("unsupported launch schedule")
    else:
        value = candidate
    node = normalize(value)
    if node is None:
        raise ValueError("missing diverse node")
    if "kernel" in candidate and candidate["kernel"] != task_spec(node.task_id)["kernel"]:
        raise ValueError("kernel and source task disagree")
    return node


def diverse_event_provider(candidate: Mapping[str, Any]) -> SourceSnapshot:
    """Enumerate the public six-template source, retaining loop instances."""
    from .diverse_repair import DOMAIN_VERSION, SHAPE, THREADS, render_store, task_spec
    node = _diverse_node(candidate)
    task, p = node.task_id, node.params
    events = []

    def guarded(j):
        return j < SHAPE if p["guard"] == "lt" else j <= SHAPE

    def store(t, site, instance, out, x=None, y=None):
        x, y = out if x is None else x, out if y is None else y
        for buffer, kind, index in (("X", "read", x), ("Y", "read", y), ("Out", "write", out)):
            events.append(SourceEvent(task + "." + site, instance, t, buffer, kind, index))

    for t in range(THREADS):
        if task == "warp_transpose":
            j = (t & 31) * p["warp_stride"] + (t >> p["warp_shift"])
            if guarded(j):
                read = t if p["read_basis"] == "index" else j
                store(t, "mapped", (), j, read, read)
        elif task == "vector_tail" and t < p["active"]:
            for lane, offset in enumerate((0, 1, 2, p["last_offset"])):
                j = t * p["stride"] + offset
                if guarded(j):
                    store(t, "lane%d" % lane, (), j)
        elif task == "parity_partition":
            if t < p["even_cut"] and t % 2 == 0:
                store(t, "even", (), t)
            if t % p["odd_mod"] == p["odd_residue"] and guarded(t):
                store(t, "odd", (), t)
        elif task == "paired_ownership" and (t & 1) < p["owners"]:
            j = (t >> 1) * p["pair_stride"]
            for site, offset in (("first", 0), ("second", p["second_offset"])):
                if guarded(j + offset):
                    store(t, site, (), j + offset)
        elif task == "read_index":
            j = t ^ p["output_xor"]
            if guarded(j):
                store(t, "indexed", (), j, t + p["x_shift"], t + p["y_shift"])
        elif task == "tile_loop" and t < p["active"]:
            for tile in range(p["rounds"]):
                j = t + tile * p["stride"]
                if guarded(j):
                    store(t, "tile", (tile,), j)
    context = dict(source=render_store(node, task_spec(task)["op"]), shape=SHAPE,
                   threads=THREADS, dtype="fp32", buffers_disjoint=True,
                   synchronization_free=True, domain=DOMAIN_VERSION)
    return SourceSnapshot(DOMAIN_VERSION + ":" + task, PROVIDER_VERSION,
                          _digest(context), {"X": SHAPE, "Y": SHAPE, "Out": SHAPE},
                          THREADS, tuple(events))


def _validate_snapshot(snapshot: SourceSnapshot) -> None:
    if not isinstance(snapshot, SourceSnapshot):
        raise ValueError("provider must return SourceSnapshot")
    if (snapshot.complete is not True or snapshot.synchronization_free is not True
            or snapshot.buffers_disjoint is not True):
        raise ValueError("incomplete, synchronized or aliasing source model unsupported")
    if (not isinstance(snapshot.source_family, str) or not snapshot.source_family
            or not isinstance(snapshot.provider_version, str) or not snapshot.provider_version
            or not re.fullmatch(r"[0-9a-f]{64}", snapshot.source_hash)
            or type(snapshot.thread_count) is not int or snapshot.thread_count < 1
            or not isinstance(snapshot.events, tuple) or not snapshot.buffer_lengths
            or any(not isinstance(k, str) or not k or type(v) is not int or v < 0
                   for k, v in snapshot.buffer_lengths.items())):
        raise ValueError("invalid source contract")
    ids = set()
    for event in snapshot.events:
        if (not isinstance(event, SourceEvent) or not isinstance(event.source_site, str)
                or not event.source_site or not isinstance(event.instance, tuple)
                or any(type(i) is not int or i < 0 for i in event.instance)
                or type(event.thread_id) is not int or not 0 <= event.thread_id < snapshot.thread_count
                or event.buffer not in snapshot.buffer_lengths
                or event.access_kind not in ("read", "write")
                or type(event.relative_index) is not int
                or type(event.width_bytes) is not int or event.width_bytes != 4
                or event.event_id in ids):
            raise ValueError("invalid or duplicated source event")
        ids.add(event.event_id)


def _cost() -> dict[str, int]:
    return dict(candidate_checks=1, events_enumerated=0, event_tests=0, pair_tests=0)


def _snapshot(candidate, provider, cost):
    value = (provider or diverse_event_provider)(candidate)
    if isinstance(value, SourceSnapshot):
        cost["events_enumerated"] = len(value.events)
    _validate_snapshot(value)
    return value


def _outside(event, snapshot):
    return not 0 <= event.relative_index < snapshot.buffer_lengths[event.buffer]


def _contract(snapshot):
    return dict(buffer_lengths=dict(snapshot.buffer_lengths), thread_count=snapshot.thread_count,
                dtype="fp32", synchronization_free=True, buffers_disjoint=True)


def _conflict(left, right):
    return (left.thread_id != right.thread_id and left.buffer == right.buffer
            and left.relative_index == right.relative_index
            and "write" in (left.access_kind, right.access_kind))


_RACE = re.compile(r"data race on Global\[(0x[0-9a-fA-F]+)\]: "
                   r"(read|write) by t(\d+) at pc:(\d+) conflicts with "
                   r"(read|write) by t(\d+) at pc:(\d+)")
_OOB = re.compile(r"t(\d+): out-of-bounds Global (access|read|write) at "
                  r"(0x[0-9a-fA-F]+) \(width (\d+)\) at pc:(\d+)")


def extract_witness(candidate_dict: Mapping[str, Any], diagnostic: Mapping[str, Any], *,
                    event_provider: EventProvider | None = None) -> dict[str, Any]:
    """Reconstruct one unique source witness, or return an explicit unknown.

    The caller must supply an actual verifier diagnostic for this candidate.
    This API does not authenticate the verifier log; it records the supplied
    code/message and checks that the source admits exactly one matching fault.
    """
    cost = _cost()
    code = diagnostic.get("code") if isinstance(diagnostic, Mapping) else None
    message = diagnostic.get("message") if isinstance(diagnostic, Mapping) else None
    result = dict(schema=SCHEMA, kind=code, confidence="unknown", reason=None,
                  source_family=None, provider_version=None, source_hash=None,
                  source_contract=None,
                  events=[], diagnostic={"code": code, "message": message},
                  endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(reason, events=()):
        result["reason"] = reason
        result["events"] = [event.to_dict() for event in events]
        if events:
            result["confidence"] = "source_reconstructed"
        result["witness_id"] = _digest(result)
        return result

    if code not in ("DATA_RACE", "OUT_OF_BOUNDS") or not isinstance(message, str):
        cost["candidate_checks"] = 0
        return finish("unsupported_diagnostic")
    pattern = _RACE if code == "DATA_RACE" else _OOB
    match = pattern.fullmatch(message.strip())
    if match is None:
        cost["candidate_checks"] = 0
        return finish("unrecognized_or_incomplete_event_identity")
    try:
        snapshot = _snapshot(candidate_dict, event_provider, cost)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return finish("unsupported_source_model: " + str(exc))
    result.update(source_family=snapshot.source_family, provider_version=snapshot.provider_version,
                  source_hash=snapshot.source_hash, source_contract=_contract(snapshot))
    if code == "DATA_RACE":
        _, kind1, t1, _, kind2, t2, _ = match.groups()
        t1, t2 = int(t1), int(t2)
        if t1 == t2:
            return finish("same_thread_is_not_an_interthread_race")
        left = [e for e in snapshot.events if e.thread_id == t1 and e.access_kind == kind1]
        right = [e for e in snapshot.events if e.thread_id == t2 and e.access_kind == kind2]
        cost["event_tests"] = len(snapshot.events)
        if any(_outside(event, snapshot) for event in left + right):
            # The absolute witness address cannot tell us whether it belongs
            # to the legal event or to another allocation reached out of bounds.
            return finish("reported_threads_have_unresolved_out_of_bounds_events")
        pairs = []
        for a in left:
            for b in right:
                cost["pair_tests"] += 1
                # Out-of-bounds events cannot be assigned a legal buffer alias
                # using the reported absolute address, so never map them here.
                if not _outside(a, snapshot) and not _outside(b, snapshot) and _conflict(a, b):
                    pairs.append((a, b))
        if len(pairs) != 1:
            return finish("ambiguous_source_conflict" if pairs else "no_legal_source_conflict")
        return finish("unique_legal_conflict_for_reported_threads_not_exact_ptx_mapping", pairs[0])
    thread, kind, _, width, _ = match.groups()
    if int(width) != 4:
        return finish("unsupported_access_width")
    possible = []
    for event in snapshot.events:
        cost["event_tests"] += 1
        if (event.thread_id == int(thread) and (kind == "access" or event.access_kind == kind)
                and _outside(event, snapshot)):
            possible.append(event)
    if len(possible) != 1:
        return finish("ambiguous_out_of_bounds_event" if possible else "no_out_of_bounds_source_event")
    return finish("unique_out_of_bounds_event_not_exact_ptx_mapping", possible)


def replay_witness(witness: Mapping[str, Any], candidate_dict: Mapping[str, Any], *,
                   event_provider: EventProvider | None = None) -> dict[str, Any]:
    """Check only the mapped historical event(s), never global correctness."""
    cost = _cost()
    result = dict(schema=REPLAY_SCHEMA, status="unknown", reason=None,
                  witness_id=witness.get("witness_id") if isinstance(witness, Mapping) else None,
                  origin_source_hash=None, candidate_source_hash=None, events=[],
                  endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(status, reason):
        result.update(status=status, reason=reason)
        return result

    if not isinstance(witness, Mapping) or witness.get("confidence") != "source_reconstructed":
        cost["candidate_checks"] = 0
        return finish("unknown", "witness_not_uniquely_mapped")
    try:
        body = {k: v for k, v in witness.items() if k != "witness_id"}
        if witness.get("schema") != SCHEMA or _digest(body) != witness.get("witness_id"):
            raise ValueError("witness checksum or schema mismatch")
        kind = witness["kind"]
        original = witness["events"]
        if kind not in ("DATA_RACE", "OUT_OF_BOUNDS") or len(original) != (2 if kind == "DATA_RACE" else 1):
            raise ValueError("invalid witness event count")
        origin_ids = []
        for old in original:
            event = SourceEvent(old["source_site"], tuple(old["instance"]), old["thread_id"],
                                old["buffer"], old["access_kind"], old["relative_index"], old["width_bytes"])
            if event.to_dict() != old:
                raise ValueError("invalid stable event identity")
            origin_ids.append(event.event_id)
        if len(set(origin_ids)) != len(origin_ids):
            raise ValueError("duplicate witness event")
        snapshot = _snapshot(candidate_dict, event_provider, cost)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return finish("unknown", "unsupported_witness_or_source: " + str(exc))
    result.update(origin_source_hash=witness["source_hash"], candidate_source_hash=snapshot.source_hash)
    if (snapshot.source_family != witness["source_family"]
            or snapshot.provider_version != witness["provider_version"]):
        return finish("unknown", "incompatible_source_family_or_provider")
    if _contract(snapshot) != witness.get("source_contract"):
        return finish("unknown", "incompatible_launch_or_buffer_contract")
    by_id = {event.event_id: event for event in snapshot.events}
    current = [by_id.get(key) for key in origin_ids]
    result["events"] = [event.to_dict() if event else None for event in current]
    cost["event_tests"] = len(origin_ids)
    if any(event is None for event in current):
        return finish("cleared", "historical_event_disabled_in_complete_source_model")
    if kind == "OUT_OF_BOUNDS":
        persists = _outside(current[0], snapshot)
    else:
        # If an event moved outside its declared allocation, logical-buffer
        # equality cannot establish its actual physical aliasing anymore.
        if any(_outside(event, snapshot) for event in current):
            return finish("unknown", "historical_race_event_now_out_of_bounds")
        cost["pair_tests"] = 1
        persists = _conflict(*current)
    return finish("persists" if persists else "cleared",
                  "historical_fault_reproduced" if persists else "historical_fault_not_reproduced")
