"""Independent CPU domain, bounds and raw-evidence audit for diverse repair.

The production generator and screening implementation are not imported. Bounds
checks establish only finite-address facts, never equivalence or race freedom.
"""
from __future__ import annotations

from collections import deque
import hashlib
import itertools
import json
from pathlib import Path, PurePosixPath
import re

from tools.local_repair_evidence import (Evidence, admitted, audit_verifier_evidence,
    digest, finite, hash_value, latency, native_path, outcome, seconds)
from tools.loop_repair_evidence import artifact_path
from tools.audit_agent_artifacts import volta_arguments

DOMAIN_VERSION = "cakev.diverse-repair/v1"
CONDITIONS = ("B_simple", "C_simple", "B_v2", "C_v2")
BUDGET, TOOL_BUDGET, TIMEOUT, REPEATS = 5, 24, 900, 3
TASKS = {
    "warp_transpose": {"workload": "f32_add", "parameters": {
        "warp_shift": (4, 5), "warp_stride": (3, 4), "read_basis": ("index", "mapped"), "guard": ("lt", "le")},
        "seed": (4, 3, "mapped", "le")},
    "vector_tail": {"workload": "f32_mul", "parameters": {
        "active": (31, 32), "stride": (3, 4), "last_offset": (2, 3), "guard": ("lt", "le")},
        "seed": (31, 3, 3, "le")},
    "parity_partition": {"workload": "f32_add", "parameters": {
        "even_cut": (126, 127), "odd_mod": (2, 4), "odd_residue": (0, 1), "guard": ("lt", "le")},
        "seed": (126, 4, 1, "le")},
    "paired_ownership": {"workload": "f32_mul", "parameters": {
        "owners": (1, 2), "pair_stride": (1, 2), "second_offset": (0, 1), "guard": ("lt", "le")},
        "seed": (2, 2, 1, "le")},
    "read_index": {"workload": "f32_add", "parameters": {
        "x_shift": (0, 1), "y_shift": (0, 1), "output_xor": (0, 1), "guard": ("lt", "le")},
        "seed": (1, 1, 0, "le")},
    "tile_loop": {"workload": "f32_mul", "parameters": {
        "active": (63, 64), "rounds": (1, 2), "stride": (63, 64), "guard": ("lt", "le")},
        "seed": (64, 2, 63, "le")},
}


def node_key(node):
    if not isinstance(node, dict) or set(node) != {"task_id", "params"} or node["task_id"] not in TASKS:
        raise ValueError("diverse node requires a known task_id and params")
    parameters, params = TASKS[node["task_id"]]["parameters"], node["params"]
    if not isinstance(params, dict) or set(params) != set(parameters):
        raise ValueError("diverse parameter fields mismatch")
    for field, allowed in parameters.items():
        if params[field] not in allowed or type(params[field]) is not type(allowed[0]):
            raise ValueError("invalid diverse parameter " + field)
    return (node["task_id"], *(params[field] for field in parameters))


def all_nodes(task_id):
    parameters = TASKS[task_id]["parameters"]
    return [dict(task_id=task_id, params=dict(zip(parameters, values))) for values in itertools.product(*parameters.values())]


def seed_node(task_id):
    task = TASKS[task_id]
    return dict(task_id=task_id, params=dict(zip(task["parameters"], task["seed"])))


def adjacent(left, right):
    first, second = node_key(left), node_key(right)
    return first[0] == second[0] and sum(a != b for a, b in zip(first[1:], second[1:])) == 1


def row_node(row):
    return (row.get("candidate") or {}).get("diverse_repair")


def tag(node):
    node_key(node)
    return DOMAIN_VERSION + ":task=" + node["task_id"] + "".join(
        f":{field}={node['params'][field]}" for field in TASKS[node["task_id"]]["parameters"])


def candidate_identity(candidate, target):
    node = candidate.get("diverse_repair")
    node_key(node)
    if (candidate.get("kernel") != TASKS[node["task_id"]]["workload"] or
        candidate.get("schedule") != {"threads": 128, "vector_width": 1} or candidate.get("rewrites") != [] or
        candidate.get("local_repair") is not None or candidate.get("hard_repair") is not None):
        raise ValueError("diverse candidate changed fixed task, schedule or template")
    tags = [tag(node)]
    payload = dict(kernel=candidate["kernel"], schedule=candidate["schedule"], rewrites=tags, target=target)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12], tags


def expected_matrix():
    result, block = [], 0
    for task_id, task in TASKS.items():
        for repeat in range(REPEATS):
            offset = block % len(CONDITIONS)
            for condition in CONDITIONS[offset:] + CONDITIONS[:offset]:
                arm, loop = condition.split("_")
                result.append(dict(task_id=task_id, workload=task["workload"], repeat=repeat,
                                   arm=arm, loop=loop, condition=condition))
            block += 1
    return result


def accesses(node):
    """Enumerate every active read/write address from the public fixed source."""
    node_key(node)
    task, p, result = node["task_id"], node["params"], []
    permitted = lambda value: value < 127 if p["guard"] == "lt" else value <= 127
    def store(thread, site, output, x=None, y=None):
        x, y = output if x is None else x, output if y is None else y
        suffix = {"warp_transpose": ("mapped",), "vector_tail": ("lane0", "lane1", "lane2", "lane3"),
                  "parity_partition": ("even", "odd"), "paired_ownership": ("first", "second"),
                  "read_index": ("indexed",), "tile_loop": ("tile",)}[task]
        site_name = task + "." + suffix[0 if task == "tile_loop" else site]
        result.extend(dict(source_site=site_name, buffer=memory, access_kind="write" if memory == "Out" else "read",
                           index=address, thread_id=thread) for memory, address in (("X", x), ("Y", y), ("Out", output)))
    for i in range(128):
        if task == "warp_transpose":
            j = (i & 31) * p["warp_stride"] + (i >> p["warp_shift"])
            if permitted(j):
                read = i if p["read_basis"] == "index" else j
                store(i, 0, j, read, read)
        elif task == "vector_tail" and i < p["active"]:
            for site, offset in enumerate((0, 1, 2, p["last_offset"])):
                j = i * p["stride"] + offset
                if permitted(j):
                    store(i, site, j)
        elif task == "parity_partition":
            if i < p["even_cut"] and i % 2 == 0:
                store(i, 0, i)
            if i % p["odd_mod"] == p["odd_residue"] and permitted(i):
                store(i, 1, i)
        elif task == "paired_ownership" and (i & 1) < p["owners"]:
            for site, offset in enumerate((0, p["second_offset"])):
                j = (i >> 1) * p["pair_stride"] + offset
                if permitted(j):
                    store(i, site, j)
        elif task == "read_index":
            j = i ^ p["output_xor"]
            if permitted(j):
                store(i, 0, j, i + p["x_shift"], i + p["y_shift"])
        elif task == "tile_loop" and i < p["active"]:
            for tile in range(p["rounds"]):
                j = i + tile * p["stride"]
                if permitted(j):
                    store(i, tile, j)
    return result


def invalid_accesses(node):
    return [access for access in accesses(node) if not 0 <= access["index"] < 127]


def bounds_result(node):
    events = accesses(node)
    unsafe = [event for event in events if not 0 <= event["index"] < 127]
    return dict(schema="cakev.diverse-bounds/v1", method="finite-thread-access-enumeration",
                status="unsafe" if unsafe else "pass", checked_threads=128,
                checked_accesses=len(events), unsafe_accesses=unsafe)


def bounds_key(event):
    return tuple(event[field] for field in ("source_site", "buffer", "access_kind", "index"))


def bounds_screen(parent, node):
    """New bounds violations relative to the actual selected full-evaluation parent."""
    child = bounds_result(node)
    previous = bounds_result(parent) if parent is not None else None
    old = {bounds_key(event) for event in previous["unsafe_accesses"]} if previous else set()
    added = [event for event in child["unsafe_accesses"] if bounds_key(event) not in old]
    return dict(blocked=parent is not None and bool(added), seed_bypass=parent is None,
                candidate=child, parent=previous, new_unsafe_accesses=added)


def expected_source_block(node):
    """Independently expand the frozen template for source/identity binding."""
    node_key(node)
    task, p = node["task_id"], node["params"]
    op = "+" if TASKS[task]["workload"] == "f32_add" else "*"
    guard = "<" if p["guard"] == "lt" else "<="
    def store(site, condition, destination, x=None, y=None):
        x, y = destination if x is None else x, destination if y is None else y
        return [f"// source_site: {task}.{site}", f"if ({condition}) Out[{destination}] = X[{x}] {op} Y[{y}];"]
    if task == "warp_transpose":
        read = "index" if p["read_basis"] == "index" else "dr_j"
        lines = [f"const int64_t dr_j = (index & 31) * {p['warp_stride']} + (index >> {p['warp_shift']});"]
        lines += store("mapped", f"dr_j {guard} numel", "dr_j", read, read)
    elif task == "vector_tail":
        lines = [f"if (index < {p['active']}) {{", f"const int64_t dr_base = index * {p['stride']};"]
        for lane, offset in enumerate((0, 1, 2, p["last_offset"])):
            index = f"dr_base + {offset}"
            lines += store("lane" + str(lane), f"{index} {guard} numel", index)
        lines += ["}"]
    elif task == "parity_partition":
        lines = store("even", f"index < {p['even_cut']} && (index % 2) == 0", "index")
        lines += store("odd", f"(index % {p['odd_mod']}) == {p['odd_residue']} && index {guard} numel", "index")
    elif task == "paired_ownership":
        lines = [f"if ((index & 1) < {p['owners']}) {{", f"const int64_t dr_j = (index >> 1) * {p['pair_stride']};"]
        lines += store("first", f"dr_j {guard} numel", "dr_j")
        index = f"dr_j + {p['second_offset']}"
        lines += store("second", f"{index} {guard} numel", index) + ["}"]
    elif task == "read_index":
        lines = [f"const int64_t dr_j = index ^ {p['output_xor']};"]
        lines += store("indexed", f"dr_j {guard} numel", "dr_j", f"index + {p['x_shift']}", f"index + {p['y_shift']}")
    else:
        lines = [f"if (index < {p['active']}) {{", "#pragma unroll",
                 f"for (int dr_tile = 0; dr_tile < {p['rounds']}; ++dr_tile) {{",
                 f"const int64_t dr_j = index + dr_tile * {p['stride']};"]
        lines += store("tile", f"dr_j {guard} numel", "dr_j") + ["}", "}"]
    return "\n".join(["{", *lines, "}"])


def shortest_repair(task_id, good, screen=None):
    seed = seed_node(task_id)
    queue, seen = deque([(seed, 0)]), {node_key(seed)}
    universe = all_nodes(task_id)
    while queue:
        node, depth = queue.popleft()
        if node_key(node) in good:
            return depth
        for other in universe:
            key = node_key(other)
            if key not in seen and adjacent(node, other) and (screen is None or not screen(node, other)["blocked"]):
                seen.add(key)
                queue.append((other, depth + 1))
    return None


def reference_artifact_path(root, candidate_ptx, candidate_original, reference_original, kernel, target):
    """Relocate a reference only inside its already-validated candidate context.

    Multiple tasks legitimately export the same reference ID. The original job
    must point to the candidate's sibling reference in the same export/kernel
    directory; neither a global basename search nor cross-task hash matching is
    an acceptable substitute for that provenance.
    """
    candidate_logged = PurePosixPath(str(candidate_original).replace("\\", "/"))
    reference_logged = PurePosixPath(str(reference_original).replace("\\", "/"))
    if any(part == ".." for path in (candidate_logged, reference_logged) for part in path.parts):
        raise ValueError("reference/candidate path traverses directories")
    payload = dict(kernel=kernel, schedule=dict(threads=128, vector_width=1), rewrites=[], target=target)
    reference_id = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    export_directory = candidate_logged.parent.parent
    if (candidate_logged.name != "kernel.ptx" or export_directory.name != kernel or
        export_directory.parent.name != "export" or
        reference_logged != export_directory / reference_id / "kernel.ptx"):
        raise ValueError("reference is not the expected identity in the candidate export context")
    candidate_local, root = native_path(candidate_ptx), native_path(root)
    if not candidate_local.is_file() or not candidate_local.resolve().is_relative_to(root.resolve()):
        raise ValueError("candidate PTX is outside the supplied evidence subtree")
    reference = candidate_local.parent.parent / reference_id / "kernel.ptx"
    if not reference.is_file() or not reference.resolve().is_relative_to(root.resolve()):
        raise ValueError("missing same-context reference PTX")
    return reference


def audit_artifacts(row, root, target, evidence, errors):
    """Independently bind candidate identity, source, IR, PTX and Volta inputs."""
    label = str(row.get("candidate_id", "unknown"))
    def check(ok, detail):
        if not ok:
            errors.append(label + ": " + detail)
    try:
        candidate, exported = row["candidate"], row["export"]
        node = row_node(row)
        cid, tags = candidate_identity(candidate, target)
        check(cid == row["candidate_id"] == exported["candidate_id"], "candidate identity mismatch")
        check(exported.get("diverse_repair") == node and exported.get("local_repair") is None and exported.get("hard_repair") is None, "export template mismatch")
        check(exported["ok"] and exported["target"] == target and exported["kernel"] == candidate["kernel"], "export failed or target/kernel mismatch")
        check(exported["schedule"] == candidate["schedule"] and exported["rewrites"] == [], "export schedule/rewrites mismatch")
        paths = {kind: artifact_path(root, exported["files"][kind], evidence) for kind in ("cuda", "ir", "ptx")}
        check(len({path.parent for path in paths.values()}) == 1, "candidate export paths disagree")
        snapshot = evidence.json(paths["ptx"].parent / "export.json", errors)
        check(snapshot == exported, "saved export differs from candidate ledger")
        source, ptx = evidence.text(paths["cuda"]), evidence.text(paths["ptx"])
        ir = evidence.json(paths["ir"], errors) or {}
        check(bool(re.search(r"\.entry\s+" + re.escape(exported["kernel_symbol"]) + r"\s*\(", ptx)), "PTX entry missing")
        check(bool(re.search(r"\.target\s+" + re.escape(target) + r"(?:\s|,|$)", ptx)), "PTX target mismatch")
        check("constexpr int64_t numel = 127LL;" in source and "int64_t numel) {" not in source, "static shape not specialized")
        operation = "+" if candidate["kernel"] == "f32_add" else "*"
        normalized = lambda text: "".join(line.strip() for line in text.splitlines())
        expected = expected_source_block(node)
        check(normalized(expected) in normalized(source) and tags[0] in source, "CUDA source block or identity tag mismatch")
        check(source.count("// source_site:") == expected.count("// source_site:") and
              len(re.findall(r"\bOut\[[^\]]+\]\s*=", source)) == expected.count("Out["), "extra or missing diverse stores")
        check(ir["metadata"]["cakev"]["rewrites"] == tags and ir["metadata"]["cakev"]["schedule"] == candidate["schedule"], "IR identity mismatch")
        check(ir["block_dim"] == [128, 1, 1], "IR block dimensions mismatch")
        check(all(p["type"]["shape"] == [127] and p["type"]["dtype"] == "f32" for p in ir["parameters"]), "IR shape/type mismatch")
        kind = "add" if operation == "+" else "mul"
        check(len(ir["body"]) == 1 and ir["body"][0]["opcode"] == "elementwise" and ir["body"][0]["attrs"]["kind"] == kind,
              "IR operation mismatch")
        numeric = row.get("numeric") or {}
        check(type(numeric.get("passed")) is bool and numeric.get("checked") == 127 and not numeric.get("error"), "invalid GPU numerical evidence")
        if numeric.get("passed") is not True:
            check(not row.get("verifier"), "unexpected verification after numerical failure")
            return
        check(row.get("timing") is None, "diverse repair unexpectedly optimized latency")
        audit_verifier_evidence(row, root, evidence, errors)
        directory = artifact_path(root, str(row["verifier"]["log_dir"]).rstrip("/") + "/job.json", evidence).parent
        job = evidence.json(directory / "job.json", errors) or {}
        annotations = job["annotations"]
        check(job["candidate_id"] == cid and job["kernel"] == candidate["kernel"] and job["candidate_rewrites"] == [], "verifier job proposal mismatch")
        check(job["candidate_ptx"] == exported["files"]["ptx"] and job["candidate_entry"] == exported["kernel_symbol"], "verifier candidate PTX mismatch")
        check(annotations["grid_dim"] == [1, 1, 1] and annotations["ctas_to_check"] == [0] and
              annotations["block_dim"] == annotations["reference_block_dim"] == [128, 1, 1], "verification launch coverage mismatch")
        parameters = annotations["ptx_parameters"]
        check([(p["name"], p["role"], p["ptx_param_index"]) for p in parameters] == [("X", "input", 0), ("Y", "input", 1), ("Out", "output", 2)], "formal parameter binding mismatch")
        check(all(p["dtype"] == "f32" and p["shape"] == [127] for p in parameters) and annotations["outputs"] == ["Out"], "formal output/shape mismatch")
        reference = reference_artifact_path(root, paths["ptx"], exported["files"]["ptx"],
                                            job["reference_ptx"], candidate["kernel"], target)
        reference_meta = evidence.json(reference.parent / "export.json", errors) or {}
        reference_source = evidence.text(reference.parent / "kernel.cu")
        evidence.text(reference)
        evidence.text(reference.parent / "ir.json")
        check(reference_meta.get("ok") and reference_meta.get("candidate_id") == reference.parent.name
              and reference_meta.get("target") == target and reference_meta.get("kernel_symbol") == job["reference_entry"]
              and reference_meta.get("rewrites") == [] and reference_meta.get("diverse_repair") is None and reference_meta.get("hard_repair") is None and reference_meta.get("local_repair") is None,
              "reference export mismatch")
        check(f"if (index < numel) Out[index] = X[index] {operation} Y[index];" in reference_source and
              "cakev.diverse-repair/" not in reference_source, "reference is not independent one-store kernel")
        adapter = evidence.json(directory / "process.json", errors) or {}
        check(adapter.get("command", [])[-3:-1] == ["-m", "cakev_verify.job_adapter"], "adapter command mismatch")
        children = list(directory.glob("volta-*"))
        for child in children:
            proc = evidence.json(child / "process.json", errors) or {}
            check(proc.get("command", [])[1:] == volta_arguments(job), "exact Volta command mismatch")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(label + ": missing/invalid diverse artifact: " + str(exc))


def load_preflight(path, evidence=None):
    evidence, errors = evidence or Evidence(), []
    path = native_path(path)
    data = evidence.json(path, errors) or {}
    if (data.get("schema_version") != 1 or data.get("profile") != "diverse_repair_preflight" or
        data.get("domain_version") != DOMAIN_VERSION or data.get("status") != "passed" or data.get("target") != "sm_75"):
        errors.append("preflight schema/domain/status/target mismatch")
    hashes = data.get("source_sha256")
    if not isinstance(hashes, dict) or not hashes or not all(hash_value(value) for value in hashes.values()) or not hash_value(data.get("protocol_sha256")):
        errors.append("preflight source/protocol hashes missing")
    if not (data.get("device") or {}).get("cuda_available") or (data.get("device") or {}).get("capability") != "7.5":
        errors.append("preflight does not declare actual T4 capability 7.5")
    nodes, source_text = {}, {}
    for entry in data.get("nodes", []):
        try:
            row, source, node = entry["record"], entry["source"], entry["node"]
            key = node_key(node)
            if key in nodes:
                errors.append("duplicate preflight node " + str(key))
            nodes[key] = entry
            if (row_node(row) != node or entry["task_id"] != key[0] or
                row["candidate"]["kernel"] != entry["workload"] or entry["workload"] != TASKS[key[0]]["workload"] or
                entry["candidate_id"] != row["candidate_id"]):
                errors.append("preflight node/record/task mismatch")
            relative = Path(source["ledger_path"])
            ledger = (path.parent / relative).resolve()
            if relative.is_absolute() or not ledger.is_relative_to(path.parent.resolve()):
                raise ValueError("preflight ledger escapes evidence subtree")
            if ledger not in source_text:
                source_text[ledger] = evidence.text(ledger)
            if source["sha256"] != evidence.files[str(ledger)]["sha256"] or type(source["line"]) is not int or source["line"] < 1:
                raise ValueError("source line/hash mismatch")
            if json.loads(source_text[ledger].splitlines()[source["line"] - 1]) != row:
                raise ValueError("embedded record differs from raw ledger")
            audit_artifacts(row, path.parent, data.get("target"), evidence, errors)
            if outcome(row) == "unknown":
                errors.append("unresolved preflight outcome " + entry["candidate_id"])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append("preflight record invalid: " + str(exc))
    expected = {node_key(node) for task in TASKS for node in all_nodes(task)}
    if set(nodes) != expected or len(data.get("nodes", [])) != len(expected):
        errors.append("preflight does not contain exactly 96 distinct real nodes")
    seed_checks = []
    for task_id, task in TASKS.items():
        good = {key for key, entry in nodes.items() if key[0] == task_id and outcome(entry["record"]) == "correct"}
        row = (nodes.get(node_key(seed_node(task_id))) or {}).get("record", {})
        raw_distance = shortest_repair(task_id, good)
        screened_distance = shortest_repair(task_id, good, bounds_screen)
        if outcome(row) != "incorrect":
            errors.append(task_id + ": seed is not an observed concrete failure")
        if not good or screened_distance is None or not 1 <= screened_distance <= BUDGET - 1:
            errors.append(task_id + ": no verified repair reachable under common screen within attempt budget")
        seed_checks.append(dict(task_id=task_id, workload=task["workload"],
            seed_numeric_pass=(row.get("numeric") or {}).get("passed"),
            seed_verdict=(row.get("verifier") or {}).get("verdict"), seed_outcome=outcome(row),
            correct_nodes=len(good), shortest_repair_edits=raw_distance,
            shortest_screened_repair_edits=screened_distance))
    if data.get("seed_checks") != seed_checks:
        errors.append("preflight seed checks differ from independently observed graph")
    return dict(data=data, nodes=nodes, errors=errors, valid=not errors, seed_checks=seed_checks,
                sha256=evidence.files.get(str(path.resolve()), {}).get("sha256"), path=str(path.resolve()), evidence=evidence)

