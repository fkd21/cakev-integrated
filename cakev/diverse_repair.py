"""Six source-visible local-edit templates and a bounds-only source screen.

This module has no correctness labels, preflight lookups, ownership checker, or
repair-distance oracle. The screen enumerates data-independent memory accesses
to report only addresses outside the declared buffers. Numerical and Volta
outcomes remain properties of real pipeline evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import re
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping, Sequence


DOMAIN_VERSION = "cakev.diverse-repair/v1"
SHAPE, THREADS, VECTOR_WIDTH = 127, 128, 1
GUARD_OPERATORS = {"lt": "<", "le": "<="}

# Order is part of the identity encoding, not an ordering of preferred edits.
TASKS = {
    "warp_transpose": {
        "op": "add", "parameters": {"warp_shift": (4, 5), "warp_stride": (3, 4),
            "read_basis": ("index", "mapped"), "guard": ("lt", "le")},
        "seed": {"warp_shift": 4, "warp_stride": 3, "read_basis": "mapped", "guard": "le"}},
    "vector_tail": {
        "op": "mul", "parameters": {"active": (31, 32), "stride": (3, 4),
            "last_offset": (2, 3), "guard": ("lt", "le")},
        "seed": {"active": 31, "stride": 3, "last_offset": 3, "guard": "le"}},
    "parity_partition": {
        "op": "add", "parameters": {"even_cut": (126, 127), "odd_mod": (2, 4),
            "odd_residue": (0, 1), "guard": ("lt", "le")},
        "seed": {"even_cut": 126, "odd_mod": 4, "odd_residue": 1, "guard": "le"}},
    "paired_ownership": {
        "op": "mul", "parameters": {"owners": (1, 2), "pair_stride": (1, 2),
            "second_offset": (0, 1), "guard": ("lt", "le")},
        "seed": {"owners": 2, "pair_stride": 2, "second_offset": 1, "guard": "le"}},
    "read_index": {
        "op": "add", "parameters": {"x_shift": (0, 1), "y_shift": (0, 1),
            "output_xor": (0, 1), "guard": ("lt", "le")},
        "seed": {"x_shift": 1, "y_shift": 1, "output_xor": 0, "guard": "le"}},
    "tile_loop": {
        "op": "mul", "parameters": {"active": (63, 64), "rounds": (1, 2),
            "stride": (63, 64), "guard": ("lt", "le")},
        "seed": {"active": 64, "rounds": 2, "stride": 63, "guard": "le"}},
}


def task_spec(task_id: str) -> dict[str, Any]:
    if not isinstance(task_id, str) or task_id not in TASKS:
        raise ValueError("unknown diverse repair task %r" % task_id)
    raw = TASKS[task_id]
    return dict(task_id=task_id, op=raw["op"], kernel="f32_" + raw["op"],
                shape=SHAPE, threads=THREADS, vector_width=VECTOR_WIDTH,
                parameters={key: tuple(values) for key, values in raw["parameters"].items()},
                seed=dict(raw["seed"]))


@dataclass(frozen=True)
class DiverseRepairParams:
    task_id: str
    params: Mapping[str, Any]

    def __post_init__(self):
        spec = task_spec(self.task_id)
        if not isinstance(self.params, Mapping) or set(self.params) != set(spec["parameters"]):
            raise ValueError("diverse params must contain exactly " + ", ".join(spec["parameters"]))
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
    def from_dict(cls, value: Mapping[str, Any]) -> "DiverseRepairParams":
        if not isinstance(value, Mapping) or set(value) != {"task_id", "params"}:
            raise ValueError("diverse_repair must contain exactly task_id and params")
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
            ":%s=%s" % pair for pair in self.params.items())


def normalize(value: DiverseRepairParams | Mapping[str, Any] | None) -> DiverseRepairParams | None:
    return value if value is None or isinstance(value, DiverseRepairParams) else DiverseRepairParams.from_dict(value)


def identity_rewrites(rewrites: Sequence[str], params) -> tuple[str, ...]:
    params = normalize(params)
    if params is None:
        return tuple(rewrites)
    if rewrites:
        raise ValueError("diverse repair cannot be combined with legacy rewrites")
    return (params.metadata_token,)


def all_variants(task_id: str) -> tuple[DiverseRepairParams, ...]:
    fields = task_spec(task_id)["parameters"]
    return tuple(DiverseRepairParams(task_id, dict(zip(fields, values)))
                 for values in product(*fields.values()))


def starting_variant(task_id: str, case_id: str = "case_1") -> DiverseRepairParams:
    if case_id != "case_1":
        raise ValueError("diverse tasks have one frozen seed: case_1")
    return DiverseRepairParams(task_id, task_spec(task_id)["seed"])


def changed_fields(parent, child) -> tuple[str, ...]:
    parent, child = normalize(parent), normalize(child)
    if parent is None or child is None or parent.task_id != child.task_id:
        raise ValueError("a diverse edit requires two nodes in the same task")
    return tuple(name for name in parent.params if parent.params[name] != child.params[name])


def is_adjacent(parent, child) -> bool:
    parent, child = normalize(parent), normalize(child)
    return bool(parent is not None and child is not None and parent.task_id == child.task_id
                and len(changed_fields(parent, child)) == 1)


def neighbors(params) -> tuple[DiverseRepairParams, ...]:
    params = normalize(params)
    if params is None:
        raise ValueError("diverse parameters are required")
    return tuple(node for node in all_variants(params.task_id) if is_adjacent(params, node))


def source_sites(task_id: str) -> dict[str, list[str]]:
    fields = list(task_spec(task_id)["parameters"])
    suffixes = {"warp_transpose": ["mapped"], "vector_tail": ["lane0", "lane1", "lane2", "lane3"],
                "parity_partition": ["even", "odd"], "paired_ownership": ["first", "second"],
                "read_index": ["indexed"], "tile_loop": ["tile"]}[task_id]
    result = {task_id + "." + suffix: list(fields) for suffix in suffixes}
    if task_id == "vector_tail":
        for suffix in ("lane0", "lane1", "lane2"):
            result[task_id + "." + suffix].remove("last_offset")
    elif task_id == "parity_partition":
        result[task_id + ".even"] = ["even_cut"]
        result[task_id + ".odd"] = ["odd_mod", "odd_residue", "guard"]
    elif task_id == "paired_ownership":
        result[task_id + ".first"].remove("second_offset")
    return result


def _render(task_id, p, op, inputs, output):
    symbol, guard = ("+" if op == "add" else "*"), GUARD_OPERATORS.get(p["guard"], "GUARD")
    left, right = inputs

    def store(site, condition, out_index, x_index=None, y_index=None):
        x_index = out_index if x_index is None else x_index
        y_index = out_index if y_index is None else y_index
        return ["// source_site: " + task_id + "." + site,
                f"if ({condition}) {output}[{out_index}] = {left}[{x_index}] {symbol} {right}[{y_index}];"]

    if task_id == "warp_transpose":
        read = "index" if p["read_basis"] == "index" else "dr_j" if p["read_basis"] == "mapped" else "READ_BASIS(read_basis, index, dr_j)"
        lines = [f"const int64_t dr_j = (index & 31) * {p['warp_stride']} + (index >> {p['warp_shift']});"]
        lines += store("mapped", f"dr_j {guard} numel", "dr_j", read, read)
    elif task_id == "vector_tail":
        lines = [f"if (index < {p['active']}) {{", f"  const int64_t dr_base = index * {p['stride']};"]
        for lane, offset in enumerate((0, 1, 2, p["last_offset"])):
            address = f"dr_base + {offset}"
            lines += ["  " + line for line in store("lane" + str(lane), f"{address} {guard} numel", address)]
        lines += ["}"]
    elif task_id == "parity_partition":
        lines = store("even", f"index < {p['even_cut']} && (index % 2) == 0", "index")
        lines += store("odd", f"(index % {p['odd_mod']}) == {p['odd_residue']} && index {guard} numel", "index")
    elif task_id == "paired_ownership":
        lines = [f"if ((index & 1) < {p['owners']}) {{", f"  const int64_t dr_j = (index >> 1) * {p['pair_stride']};"]
        lines += ["  " + line for line in store("first", f"dr_j {guard} numel", "dr_j")]
        address = f"dr_j + {p['second_offset']}"
        lines += ["  " + line for line in store("second", f"{address} {guard} numel", address)]
        lines += ["}"]
    elif task_id == "read_index":
        lines = [f"const int64_t dr_j = index ^ {p['output_xor']};"]
        lines += store("indexed", f"dr_j {guard} numel", "dr_j", f"index + {p['x_shift']}", f"index + {p['y_shift']}")
    elif task_id == "tile_loop":
        lines = [f"if (index < {p['active']}) {{", "  #pragma unroll",
                 f"  for (int dr_tile = 0; dr_tile < {p['rounds']}; ++dr_tile) {{",
                 f"    const int64_t dr_j = index + dr_tile * {p['stride']};"]
        lines += ["    " + line for line in store("tile", f"dr_j {guard} numel", "dr_j")]
        lines += ["  }", "}"]
    else:
        raise ValueError("unknown diverse task")
    return ["{"] + ["  " + line for line in lines] + ["}"]


def render_store(params, op: str, inputs: Sequence[str] = ("X", "Y"), output: str = "Out", indent: str = "") -> str:
    params = normalize(params)
    if params is None or op != task_spec(params.task_id)["op"] or len(inputs) != 2:
        raise ValueError("diverse task requires its frozen add/mul operation and two inputs")
    return "\n".join(indent + line for line in _render(params.task_id, params.params, op, inputs, output))


def public_task(task_id: str) -> dict[str, Any]:
    spec = task_spec(task_id)
    return dict(schema=DOMAIN_VERSION, task_id=task_id, kernel=spec["kernel"], op=spec["op"], shape=SHAPE,
        schedule={"threads": THREADS, "vector_width": VECTOR_WIDTH},
        index_definition="One CTA: index = threadIdx.x, 0 through 127; each buffer has 127 FP32 elements, valid indices 0 through 126.",
        parameters={key: list(values) for key, values in spec["parameters"].items()}, guard_operators=dict(GUARD_OPERATORS),
        source_template="\n".join(_render(task_id, {key: key for key in spec["parameters"]}, spec["op"], ("X", "Y"), "Out")),
        source_sites=source_sites(task_id), starting_candidate=starting_variant(task_id).to_dict(),
        read_basis_definition={"index": "original thread index", "mapped": "computed output index dr_j"} if task_id == "warp_transpose" else None,
        variants=[{"name": node.name, **node.to_dict()} for node in all_variants(task_id)],
        edit_rule="Choose a previously fully evaluated parent in this task and change exactly one allowed parameter.",
        implementation_constraint="Preserve this source template, operation, schedule and shape; no extra statements or legacy rewrites.")


def _accesses(params):
    """Concrete source addresses; intentionally no ownership/value assessment."""
    params = normalize(params)
    if params is None:
        raise ValueError("diverse parameters are required")
    task, p = params.task_id, params.params
    guard = lambda address: address < SHAPE if p["guard"] == "lt" else address <= SHAPE
    for thread in range(THREADS):
        stores = []
        if task == "warp_transpose":
            j = (thread & 31) * p["warp_stride"] + (thread >> p["warp_shift"])
            read = thread if p["read_basis"] == "index" else j
            if guard(j): stores.append(("mapped", j, read, read))
        elif task == "vector_tail" and thread < p["active"]:
            for lane, offset in enumerate((0, 1, 2, p["last_offset"])):
                j = thread * p["stride"] + offset
                if guard(j): stores.append(("lane" + str(lane), j, j, j))
        elif task == "parity_partition":
            if thread < p["even_cut"] and thread % 2 == 0: stores.append(("even", thread, thread, thread))
            if thread % p["odd_mod"] == p["odd_residue"] and guard(thread): stores.append(("odd", thread, thread, thread))
        elif task == "paired_ownership" and (thread & 1) < p["owners"]:
            for suffix, offset in (("first", 0), ("second", p["second_offset"])):
                j = (thread >> 1) * p["pair_stride"] + offset
                if guard(j): stores.append((suffix, j, j, j))
        elif task == "read_index":
            j = thread ^ p["output_xor"]
            if guard(j): stores.append(("indexed", j, thread + p["x_shift"], thread + p["y_shift"]))
        elif task == "tile_loop" and thread < p["active"]:
            for tile in range(p["rounds"]):
                j = thread + tile * p["stride"]
                if guard(j): stores.append(("tile", j, j, j))
        for suffix, out_index, x_index, y_index in stores:
            for buffer, kind, address in (("X", "read", x_index), ("Y", "read", y_index), ("Out", "write", out_index)):
                yield dict(source_site=task + "." + suffix, buffer=buffer, access_kind=kind,
                           index=address, thread_id=thread)


def bounds_screen(params) -> dict[str, Any]:
    start = perf_counter()
    accesses = list(_accesses(params))
    unsafe = [event for event in accesses if not 0 <= event["index"] < SHAPE]
    return dict(schema="cakev.diverse-bounds/v1", method="finite-thread-access-enumeration",
                status="unsafe" if unsafe else "pass", checked_threads=THREADS,
                checked_accesses=len(accesses), unsafe_accesses=unsafe, elapsed_s=perf_counter() - start)


def map_diagnostic(params, diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    """Conservative links from an actual thread witness, never inferred labels.

    PTX PCs and absolute addresses are retained but are not claimed to identify a
    source line. All possible sites accessed by the reported threads are shown.
    """
    params = normalize(params)
    if params is None or not isinstance(diagnostic, Mapping):
        raise ValueError("candidate parameters and an actual diagnostic are required")
    message = str(diagnostic.get("message", ""))
    threads = sorted({int(value) for value in re.findall(r"\bt(\d+)\b", message) if int(value) < THREADS})
    addresses = sorted(set(re.findall(r"0x[0-9a-fA-F]+", message)))
    pcs = sorted({int(value) for value in re.findall(r"\bpc[: ]+(\d+)\b", message)})
    supported = diagnostic.get("code") in {"DATA_RACE", "OUT_OF_BOUNDS", "UNINITIALIZED_READ"}
    sites = sorted({event["source_site"] for event in _accesses(params)
                    if supported and threads and addresses and event["thread_id"] in threads})
    site_fields = source_sites(params.task_id)
    related = {name for site in sites for name in site_fields[site]}
    return dict(schema="cakev.diverse-witness-links/v1", code=diagnostic.get("code"),
                mapping_level="conservative" if sites else "unmapped", source_sites=sites,
                parameters=[name for name in params.params if name in related],
                witness={"thread_ids": threads, "addresses": addresses, "pcs": pcs},
                note=("Possible public source sites for the actual reported threads; absolute addresses and PTX PCs are not mapped to source lines."
                      if sites else "No supported thread-and-address witness can be linked to the public source."))
