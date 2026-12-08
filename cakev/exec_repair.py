"""Three held-out source structures for executable-diagnostic repair.

This domain contains source, finite parameter choices and memory events only.
It has no correctness labels, preferred edits, repair distances or preflight
lookups. The common screen reports bounds alone; real numeric/Volta outcomes
remain properties of actual pipeline evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
import json
import re
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping, Sequence


DOMAIN_VERSION = "cakev.exec-repair/v1"
PROVIDER_VERSION = "cakev.exec-source-events/v1"
SHAPE, THREADS, VECTOR_WIDTH = 127, 128, 1
GUARD_OPERATORS = {"lt": "<", "le": "<="}

# Field order fixes identities only, never a recommended edit order.
TASKS = {
    "halo_handoff": {
        "op": "add", "parameters": {"left_shift": (0, 1), "right_shift": (0, 1),
            "tile": (16, 32), "guard": ("lt", "le")},
        "seed": {"left_shift": 1, "right_shift": 1, "tile": 32, "guard": "le"}},
    "bitclear_pass": {
        "op": "mul", "parameters": {"low_mask": (0, 1), "high_mask": (0, 2),
            "reverse_order": (False, True), "guard": ("lt", "le")},
        "seed": {"low_mask": 1, "high_mask": 2, "reverse_order": False, "guard": "le"}},
    "mirrored_branches": {
        "op": "add", "parameters": {"reflect_low": (False, True), "reflect_high": (False, True),
            "pivot": (63, 64), "guard": ("lt", "le")},
        "seed": {"reflect_low": True, "reflect_high": True, "pivot": 64, "guard": "lt"}},
}


def task_spec(task_id: str) -> dict[str, Any]:
    if not isinstance(task_id, str) or task_id not in TASKS:
        raise ValueError("unknown executable repair task %r" % task_id)
    raw = TASKS[task_id]
    return dict(task_id=task_id, op=raw["op"], kernel="f32_" + raw["op"],
        shape=SHAPE, threads=THREADS, vector_width=VECTOR_WIDTH,
        parameters={key: tuple(values) for key, values in raw["parameters"].items()},
        seed=dict(raw["seed"]))


def _literal(value) -> str:
    return ("true" if value else "false") if type(value) is bool else str(value)


@dataclass(frozen=True)
class ExecRepairParams:
    task_id: str
    params: Mapping[str, Any]

    def __post_init__(self):
        spec = task_spec(self.task_id)
        if not isinstance(self.params, Mapping) or set(self.params) != set(spec["parameters"]):
            raise ValueError("exec params must contain exactly " + ", ".join(spec["parameters"]))
        canonical = {}
        for name, allowed in spec["parameters"].items():
            value = self.params[name]
            if type(value) is not type(allowed[0]) or value not in allowed:
                raise ValueError("%s must be one of %s" % (name, allowed))
            canonical[name] = value
        object.__setattr__(self, "params", MappingProxyType(canonical))

    def __hash__(self):
        return hash((self.task_id, tuple(self.params.items())))

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"task_id", "params"}:
            raise ValueError("exec_repair must contain exactly task_id and params")
        return cls(value["task_id"], value["params"])

    @property
    def name(self) -> str:
        index = 0
        for name, allowed in TASKS[self.task_id]["parameters"].items():
            index = index * len(allowed) + allowed.index(self.params[name])
        return self.task_id + "-v%02d" % (index + 1)

    @property
    def metadata_token(self) -> str:
        return DOMAIN_VERSION + ":task=" + self.task_id + "".join(
            ":%s=%s" % (key, _literal(value)) for key, value in self.params.items())


def normalize(value) -> ExecRepairParams | None:
    return value if value is None or isinstance(value, ExecRepairParams) else ExecRepairParams.from_dict(value)


def identity_rewrites(rewrites: Sequence[str], params) -> tuple[str, ...]:
    params = normalize(params)
    if params is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("executable repair cannot be combined with legacy rewrites")
    return (params.metadata_token,)


def all_variants(task_id: str) -> tuple[ExecRepairParams, ...]:
    fields = task_spec(task_id)["parameters"]
    return tuple(ExecRepairParams(task_id, dict(zip(fields, values)))
                 for values in product(*fields.values()))


def starting_variant(task_id: str, case_id: str = "case_1") -> ExecRepairParams:
    if case_id != "case_1":
        raise ValueError("exec tasks have one frozen seed: case_1")
    return ExecRepairParams(task_id, task_spec(task_id)["seed"])


def changed_fields(parent, child) -> tuple[str, ...]:
    parent, child = normalize(parent), normalize(child)
    if parent is None or child is None or parent.task_id != child.task_id:
        raise ValueError("an executable repair edit requires two nodes in the same task")
    return tuple(name for name in parent.params if parent.params[name] != child.params[name])


def is_adjacent(parent, child) -> bool:
    parent, child = normalize(parent), normalize(child)
    return bool(parent is not None and child is not None and parent.task_id == child.task_id
                and len(changed_fields(parent, child)) == 1)


def neighbors(params) -> tuple[ExecRepairParams, ...]:
    params = normalize(params)
    if params is None:
        raise ValueError("executable repair parameters are required")
    return tuple(node for node in all_variants(params.task_id) if is_adjacent(params, node))


def source_sites(task_id: str) -> dict[str, list[str]]:
    task_spec(task_id)
    sites = {"base": []}
    if task_id == "halo_handoff":
        sites.update(left=["left_shift", "tile", "guard"], right=["right_shift", "tile", "guard"])
    elif task_id == "bitclear_pass":
        sites.update(phase=["low_mask", "high_mask", "reverse_order", "guard"])
    else:
        sites.update(low=["reflect_low", "pivot", "guard"], high=["reflect_high", "pivot", "guard"])
    return {task_id + "." + site: fields for site, fields in sites.items()}


def _render(task_id, p, op, inputs, output):
    symbol = "+" if op == "add" else "*"
    guard = GUARD_OPERATORS.get(p["guard"], "GUARD")
    left, right = inputs

    def store(site, condition, address):
        return ["// source_site: " + task_id + "." + site,
                f"if ({condition}) {output}[{address}] = {left}[{address}] {symbol} {right}[{address}];"]

    lines = store("base", "index < numel", "index")
    if task_id == "halo_handoff":
        lines += [f"if ((index % {p['tile']}) == 0) {{",
                  f"  const int64_t er_j = index + {p['left_shift']};"]
        lines += ["  " + line for line in store("left", f"0 <= er_j && er_j {guard} numel", "er_j")]
        lines += ["}", f"if ((index % {p['tile']}) == ({p['tile']} - 1)) {{",
                  f"  const int64_t er_j = index - {p['right_shift']};"]
        lines += ["  " + line for line in store("right", f"0 <= er_j && er_j {guard} numel", "er_j")]
        lines += ["}"]
    elif task_id == "bitclear_pass":
        reverse = _literal(p["reverse_order"])
        lines += ["#pragma unroll", "for (int er_step = 0; er_step < 2; ++er_step) {",
                  f"  const int er_phase = {reverse} ? (1 - er_step) : er_step;",
                  "  const int64_t er_bit = er_phase == 0 ? 1 : 2;",
                  f"  const int64_t er_mask = er_phase == 0 ? {p['low_mask']} : {p['high_mask']};",
                  "  if ((index & er_bit) != 0) {", "    const int64_t er_j = index & ~er_mask;"]
        lines += ["    " + line for line in store("phase", f"er_j {guard} numel", "er_j")]
        lines += ["  }", "}"]
    else:
        low, high = _literal(p["reflect_low"]), _literal(p["reflect_high"])
        lines += [f"if (index < {p['pivot']}) {{",
                  f"  const int64_t er_j = {low} ? (126 - index) : index;"]
        lines += ["  " + line for line in store("low", f"0 <= er_j && er_j {guard} numel", "er_j")]
        lines += ["} else {", f"  const int64_t er_j = {high} ? (126 - index) : index;"]
        lines += ["  " + line for line in store("high", f"0 <= er_j && er_j {guard} numel", "er_j")]
        lines += ["}"]
    return ["{"] + ["  " + line for line in lines] + ["}"]


def render_store(params, op: str, inputs: Sequence[str] = ("X", "Y"), output: str = "Out", indent: str = "") -> str:
    params = normalize(params)
    if params is None or op != task_spec(params.task_id)["op"] or len(inputs) != 2:
        raise ValueError("exec task requires its frozen add/mul operation and two inputs")
    return "\n".join(indent + line for line in _render(params.task_id, params.params, op, inputs, output))


def public_task(task_id: str) -> dict[str, Any]:
    spec = task_spec(task_id)
    return dict(schema=DOMAIN_VERSION, task_id=task_id, kernel=spec["kernel"], op=spec["op"], shape=SHAPE,
        schedule={"threads": THREADS, "vector_width": VECTOR_WIDTH},
        index_definition="One CTA: index = threadIdx.x, 0 through 127; each buffer has 127 FP32 elements, valid indices 0 through 126.",
        parameters={key: list(values) for key, values in spec["parameters"].items()}, guard_operators=dict(GUARD_OPERATORS),
        source_template="\n".join(_render(task_id, {key: key for key in spec["parameters"]}, spec["op"], ("X", "Y"), "Out")),
        source_sites=source_sites(task_id), starting_candidate=starting_variant(task_id).to_dict(),
        variants=[{"name": node.name, **node.to_dict()} for node in all_variants(task_id)],
        edit_rule="Choose a previously fully evaluated parent in this task and change exactly one allowed parameter per step.",
        implementation_constraint="Preserve this source template, operation, schedule and shape; no extra statements or legacy rewrites.")


def _accesses(params):
    """All enabled source accesses, without ownership or value assessment."""
    node = normalize(params)
    if node is None:
        raise ValueError("executable repair parameters are required")
    task, p = node.task_id, node.params
    guarded = lambda j: j < SHAPE if p["guard"] == "lt" else j <= SHAPE
    for thread in range(THREADS):
        stores = [("base", (), thread)] if thread < SHAPE else []
        if task == "halo_handoff":
            if thread % p["tile"] == 0:
                j = thread + p["left_shift"]
                if j >= 0 and guarded(j): stores.append(("left", (), j))
            if thread % p["tile"] == p["tile"] - 1:
                j = thread - p["right_shift"]
                if j >= 0 and guarded(j): stores.append(("right", (), j))
        elif task == "bitclear_pass":
            for phase in ((1, 0) if p["reverse_order"] else (0, 1)):
                bit, mask = (1, p["low_mask"]) if phase == 0 else (2, p["high_mask"])
                if thread & bit:
                    j = thread & ~mask
                    if guarded(j): stores.append(("phase", (phase,), j))
        else:
            site, reflect = ("low", p["reflect_low"]) if thread < p["pivot"] else ("high", p["reflect_high"])
            j = 126 - thread if reflect else thread
            if j >= 0 and guarded(j): stores.append((site, (), j))
        for site, instance, address in stores:
            for buffer, kind in (("X", "read"), ("Y", "read"), ("Out", "write")):
                yield dict(source_site=task + "." + site, instance=list(instance), thread_id=thread,
                           buffer=buffer, access_kind=kind, index=address)


def bounds_screen(params) -> dict[str, Any]:
    start = perf_counter()
    accesses = list(_accesses(params))
    unsafe = [event for event in accesses if not 0 <= event["index"] < SHAPE]
    return dict(schema="cakev.exec-bounds/v1", method="finite-thread-access-enumeration",
                status="unsafe" if unsafe else "pass", checked_threads=THREADS,
                checked_accesses=len(accesses), unsafe_accesses=unsafe, elapsed_s=perf_counter() - start)


def _candidate_node(candidate):
    if not isinstance(candidate, Mapping):
        raise ValueError("candidate must be a mapping")
    if "exec_repair" in candidate:
        if any(candidate.get(key) for key in ("rewrites", "local_repair", "hard_repair", "diverse_repair")):
            raise ValueError("unsupported source transformations")
        schedule = candidate.get("schedule", {"threads": THREADS, "vector_width": VECTOR_WIDTH})
        if schedule != {"threads": THREADS, "vector_width": VECTOR_WIDTH} or any(type(v) is not int for v in schedule.values()):
            raise ValueError("unsupported launch schedule")
        node = normalize(candidate["exec_repair"])
    else:
        node = normalize(candidate)
    if node is None:
        raise ValueError("missing exec node")
    if "kernel" in candidate and candidate["kernel"] != task_spec(node.task_id)["kernel"]:
        raise ValueError("kernel and source task disagree")
    return node


def source_event_provider(candidate):
    """SourceSnapshot provider; no GPU, compiler, oracle or archive access."""
    from .executable_diagnostics import SourceEvent, SourceSnapshot
    node = _candidate_node(candidate)
    contract = dict(schema=DOMAIN_VERSION, source=render_store(node, task_spec(node.task_id)["op"]),
                    launch={"threads": THREADS, "vector_width": VECTOR_WIDTH, "ctas": 1},
                    buffer_lengths={"X": SHAPE, "Y": SHAPE, "Out": SHAPE}, dtype="f32", buffers_disjoint=True)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    events = tuple(SourceEvent(event["source_site"], tuple(event["instance"]), event["thread_id"],
                               event["buffer"], event["access_kind"], event["index"])
                   for event in _accesses(node))
    return SourceSnapshot(source_family=DOMAIN_VERSION + ":" + node.task_id,
        provider_version=PROVIDER_VERSION, source_hash=digest,
        buffer_lengths=contract["buffer_lengths"], thread_count=THREADS, events=events,
        complete=True, synchronization_free=True, buffers_disjoint=True)


def map_diagnostic(params, diagnostic):
    """Conservative text links only; executable reconstruction is separate."""
    node = normalize(params)
    if node is None or not isinstance(diagnostic, Mapping):
        raise ValueError("candidate parameters and an actual diagnostic are required")
    message = str(diagnostic.get("message", ""))
    threads = sorted({int(t) for t in re.findall(r"\bt(\d+)\b", message) if int(t) < THREADS})
    addresses = sorted(set(re.findall(r"0x[0-9a-fA-F]+", message)))
    pcs = sorted({int(pc) for pc in re.findall(r"\bpc[: ]+(\d+)\b", message)})
    supported = diagnostic.get("code") in {"DATA_RACE", "OUT_OF_BOUNDS", "UNINITIALIZED_READ"}
    sites = sorted({e["source_site"] for e in _accesses(node)
                    if supported and threads and addresses and e["thread_id"] in threads})
    fields = {field for site in sites for field in source_sites(node.task_id)[site]}
    return dict(schema="cakev.exec-witness-links/v1", code=diagnostic.get("code"),
        mapping_level="conservative" if sites else "unmapped", source_sites=sites,
        parameters=[field for field in node.params if field in fields],
        witness={"thread_ids": threads, "addresses": addresses, "pcs": pcs},
        note="Possible public source sites only; absolute addresses and PTX PCs are not mapped to source lines.")
