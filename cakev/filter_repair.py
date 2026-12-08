"""Three new bounded source structures for automatic-filter repair.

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


DOMAIN_VERSION = "cakev.filter-repair/v1"
PROVIDER_VERSION = "cakev.filter-source-events/v1"
SHAPE, THREADS, VECTOR_WIDTH = 127, 128, 1

# Field order fixes identities only, never a recommended edit order.
TASKS = {
    "dispatch_scatter": {
        "op": "add", "parameters": {"d0": (0, 1, 2), "d1": (0, 1, 2), "d2": (0, 1, 2)},
        "seed": {"d0": 1, "d1": 2, "d2": 0}},
    "packet_sweep": {
        "op": "mul", "parameters": {"row_step": (0, 1, 2), "col_step": (0, 1, 2), "reverse_rows": (False, True)},
        "seed": {"row_step": 1, "col_step": 2, "reverse_rows": False}},
    "epilogue_readback": {
        "op": "add", "parameters": {"probe_a": (0, 1, 2), "probe_b": (0, 1, 2), "reverse_probes": (False, True)},
        "seed": {"probe_a": 1, "probe_b": 2, "reverse_probes": False}},
}


def task_spec(task_id: str) -> dict[str, Any]:
    if not isinstance(task_id, str) or task_id not in TASKS:
        raise ValueError("unknown automatic-filter repair task %r" % task_id)
    raw = TASKS[task_id]
    return dict(task_id=task_id, op=raw["op"], kernel="f32_" + raw["op"],
        shape=SHAPE, threads=THREADS, vector_width=VECTOR_WIDTH,
        parameters={key: tuple(values) for key, values in raw["parameters"].items()},
        seed=dict(raw["seed"]))


def _literal(value) -> str:
    return ("true" if value else "false") if type(value) is bool else str(value)


@dataclass(frozen=True)
class FilterRepairParams:
    task_id: str
    params: Mapping[str, Any]

    def __post_init__(self):
        spec = task_spec(self.task_id)
        if not isinstance(self.params, Mapping) or set(self.params) != set(spec["parameters"]):
            raise ValueError("filter params must contain exactly " + ", ".join(spec["parameters"]))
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


def normalize(value) -> FilterRepairParams | None:
    return value if value is None or isinstance(value, FilterRepairParams) else FilterRepairParams.from_dict(value)


def identity_rewrites(rewrites: Sequence[str], params) -> tuple[str, ...]:
    params = normalize(params)
    if params is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("automatic-filter repair cannot be combined with legacy rewrites")
    return (params.metadata_token,)


def all_variants(task_id: str) -> tuple[FilterRepairParams, ...]:
    fields = task_spec(task_id)["parameters"]
    return tuple(FilterRepairParams(task_id, dict(zip(fields, values)))
                 for values in product(*fields.values()))


def starting_variant(task_id: str, case_id: str = "case_1") -> FilterRepairParams:
    if case_id != "case_1":
        raise ValueError("filter tasks have one frozen seed: case_1")
    return FilterRepairParams(task_id, task_spec(task_id)["seed"])


def changed_fields(parent, child) -> tuple[str, ...]:
    parent, child = normalize(parent), normalize(child)
    if parent is None or child is None or parent.task_id != child.task_id:
        raise ValueError("an automatic-filter repair edit requires two nodes in the same task")
    return tuple(name for name in parent.params if parent.params[name] != child.params[name])


def is_adjacent(parent, child) -> bool:
    parent, child = normalize(parent), normalize(child)
    return bool(parent is not None and child is not None and parent.task_id == child.task_id
                and len(changed_fields(parent, child)) == 1)


def neighbors(params) -> tuple[FilterRepairParams, ...]:
    params = normalize(params)
    if params is None:
        raise ValueError("automatic-filter repair parameters are required")
    return tuple(node for node in all_variants(params.task_id) if is_adjacent(params, node))


def source_sites(task_id: str) -> dict[str, list[str]]:
    spec = task_spec(task_id)
    mutable_site = {"dispatch_scatter": "dispatch", "packet_sweep": "sweep", "epilogue_readback": "probe"}[task_id]
    return {task_id + ".base": [], task_id + "." + mutable_site: list(spec["parameters"])}


def _render(task_id, p, op, inputs, output):
    symbol = "+" if op == "add" else "*"
    left, right = inputs

    def store(site, address):
        return ["// source_site: " + task_id + "." + site,
                f"{output}[{address}] = {left}[{address}] {symbol} {right}[{address}];"]

    lines = []
    if task_id == "packet_sweep":
        lines += ["if (index < 32) {", "  #pragma unroll", "  for (int fr_lane = 0; fr_lane < 4; ++fr_lane) {",
                  "    const int64_t fr_base = 4 * index + fr_lane;", "    if (fr_base < numel) {"]
        lines += ["      " + line for line in store("base", "fr_base")]
        lines += ["    }", "  }", "}", "if (index < 31) {", "  #pragma unroll",
                  "  for (int fr_rstep = 0; fr_rstep < 2; ++fr_rstep) {",
                  f"    const int fr_row = {_literal(p['reverse_rows'])} ? (1 - fr_rstep) : fr_rstep;",
                  "    #pragma unroll", "    for (int fr_col = 0; fr_col < 2; ++fr_col) {",
                  f"      const int64_t fr_packet = (index + fr_row * {p['row_step']} + fr_col * {p['col_step']}) % 31;",
                  "      const int64_t fr_j = 4 * fr_packet;"]
        lines += ["      " + line for line in store("sweep", "fr_j")]
        lines += ["    }", "  }", "}"]
    else:
        lines += ["if (index < numel) {"]
        lines += ["  " + line for line in store("base", "index")]
        if task_id == "dispatch_scatter":
            lines += ["}", "if (index < 126) {", "  const int fr_lane = static_cast<int>(index % 3);",
                      "  int fr_dst;", "  switch (fr_lane) {",
                      f"    case 0: fr_dst = {p['d0']}; break;",
                      f"    case 1: fr_dst = {p['d1']}; break;",
                      f"    default: fr_dst = {p['d2']}; break;", "  }",
                      "  const int64_t fr_j = 3 * (index / 3) + fr_dst;"]
            lines += ["  " + line for line in store("dispatch", "fr_j")]
        else:
            lines += [f"  const volatile float* fr_observe = {output};", "  #pragma unroll",
                      "  for (int fr_step = 0; fr_step < 2; ++fr_step) {",
                      f"    const int fr_phase = {_literal(p['reverse_probes'])} ? (1 - fr_step) : fr_step;",
                      f"    const int64_t fr_offset = fr_phase == 0 ? {p['probe_a']} : {p['probe_b']};",
                      "    const int64_t fr_j = (index + fr_offset) % numel;",
                      "    // source_site: epilogue_readback.probe",
                      "    const float fr_seen = fr_observe[fr_j];", "    (void)fr_seen;", "  }"]
        lines += ["}"]
    return ["{"] + ["  " + line for line in lines] + ["}"]


def render_store(params, op: str, inputs: Sequence[str] = ("X", "Y"), output: str = "Out", indent: str = "") -> str:
    params = normalize(params)
    if params is None or op != task_spec(params.task_id)["op"] or len(inputs) != 2:
        raise ValueError("filter task requires its frozen add/mul operation and two inputs")
    return "\n".join(indent + line for line in _render(params.task_id, params.params, op, inputs, output))


def public_task(task_id: str) -> dict[str, Any]:
    spec = task_spec(task_id)
    return dict(schema=DOMAIN_VERSION, task_id=task_id, kernel=spec["kernel"], op=spec["op"], shape=SHAPE,
        schedule={"threads": THREADS, "vector_width": VECTOR_WIDTH},
        index_definition="One CTA: index = threadIdx.x, 0 through 127; each buffer has 127 FP32 elements, valid indices 0 through 126.",
        parameters={key: list(values) for key, values in spec["parameters"].items()},
        source_template="\n".join(_render(task_id, {key: key for key in spec["parameters"]}, spec["op"], ("X", "Y"), "Out")),
        source_sites=source_sites(task_id), starting_candidate=starting_variant(task_id).to_dict(),
        variants=[{"name": node.name, **node.to_dict()} for node in all_variants(task_id)],
        edit_rule="Choose a previously fully evaluated parent in this task and change exactly one allowed parameter per step.",
        implementation_constraint="Preserve this source template, operation, schedule and shape; no extra statements or legacy rewrites.")


def _accesses(params):
    """All enabled source memory events; no race, value or correctness test."""
    node = normalize(params)
    if node is None:
        raise ValueError("automatic-filter repair parameters are required")
    task, p = node.task_id, node.params
    for thread in range(THREADS):
        stores = []
        probes = []
        if task == "packet_sweep":
            if thread < 32:
                stores.extend(("base", (lane,), 4 * thread + lane)
                              for lane in range(4) if 4 * thread + lane < SHAPE)
            if thread < 31:
                for row in ((1, 0) if p["reverse_rows"] else (0, 1)):
                    for col in range(2):
                        address = 4 * ((thread + row * p["row_step"] + col * p["col_step"]) % 31)
                        stores.append(("sweep", (row, col), address))
        else:
            if thread < SHAPE:
                stores.append(("base", (), thread))
            if task == "dispatch_scatter" and thread < 126:
                stores.append(("dispatch", (), 3 * (thread // 3) + p["d" + str(thread % 3)]))
            elif task == "epilogue_readback" and thread < SHAPE:
                for phase in ((1, 0) if p["reverse_probes"] else (0, 1)):
                    offset = p["probe_a"] if phase == 0 else p["probe_b"]
                    probes.append((phase, (thread + offset) % SHAPE))
        for site, instance, address in stores:
            for buffer, kind in (("X", "read"), ("Y", "read"), ("Out", "write")):
                yield dict(source_site=task + "." + site, instance=list(instance), thread_id=thread,
                           buffer=buffer, access_kind=kind, index=address)
        for phase, address in probes:
            yield dict(source_site=task + ".probe", instance=[phase], thread_id=thread,
                       buffer="Out", access_kind="read", index=address)


def bounds_screen(params) -> dict[str, Any]:
    start = perf_counter()
    accesses = list(_accesses(params))
    unsafe = [event for event in accesses if not 0 <= event["index"] < SHAPE]
    return dict(schema="cakev.filter-bounds/v1", method="finite-thread-access-enumeration",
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
    """SourceSnapshot provider; source volatile reads are explicit Out/read events."""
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
    return dict(schema="cakev.filter-witness-links/v1", code=diagnostic.get("code"),
        mapping_level="conservative" if sites else "unmapped", source_sites=sites,
        parameters=[field for field in node.params if field in fields],
        witness={"thread_ids": threads, "addresses": addresses, "pcs": pcs},
        note="Possible public source sites only; absolute addresses and PTX PCs are not mapped to source lines.")
