"""Independent CPU definitions and raw evidence checks for the hard loop study.

Domain constants deliberately do not import the candidate generator. Correctness
comes only from saved numerical tests and real Volta streams, never parameters.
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
from tools.audit_agent_artifacts import volta_arguments

DOMAIN_VERSION = "cakev.hard-repair/v1"
PARAMETERS = {"cut0": (42, 43), "cut1": (42, 43), "offset1": (41, 42),
              "offset2": (83, 84), "cut2": (43, 44), "guard": ("lt", "le")}
WORKLOADS = ("f32_add", "f32_mul")
CONDITIONS = ("B_old", "C_old", "B_new", "C_new")
SEEDS = {"case_1": dict(cut0=43, cut1=43, offset1=41, offset2=84, cut2=44, guard="lt"),
         "case_2": dict(cut0=43, cut1=43, offset1=41, offset2=83, cut2=44, guard="lt")}
BUDGET, TOOL_BUDGET, TIMEOUT, REPEATS = 5, 24, 900, 3
KNOWN_FAILURES = {"race", "out_of_bounds", "inequivalent", "deadlock"}


def node_key(node):
    if not isinstance(node, dict) or set(node) != set(PARAMETERS):
        raise ValueError("hard parameters must contain exactly " + ", ".join(PARAMETERS))
    for name, allowed in PARAMETERS.items():
        if node[name] not in allowed or (name != "guard" and type(node[name]) is not int):
            raise ValueError("invalid hard parameter " + name)
    return tuple(node[name] for name in PARAMETERS)


def all_nodes():
    return [dict(zip(PARAMETERS, values)) for values in itertools.product(*PARAMETERS.values())]


def adjacent(left, right):
    return sum(a != b for a, b in zip(node_key(left), node_key(right))) == 1


def row_node(row):
    return (row.get("candidate") or {}).get("hard_repair")


def tag(node):
    node_key(node)
    return DOMAIN_VERSION + ":" + ":".join(f"{key}={node[key]}" for key in PARAMETERS)


def candidate_identity(candidate, target):
    if (candidate.get("kernel") not in WORKLOADS or candidate.get("schedule") != {"threads": 128, "vector_width": 1}
            or candidate.get("rewrites") != [] or candidate.get("local_repair") is not None):
        raise ValueError("hard candidate changed workload/schedule/template")
    tags = [tag(candidate.get("hard_repair"))]
    payload = dict(kernel=candidate["kernel"], schedule=candidate["schedule"], rewrites=tags, target=target)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12], tags


def expected_matrix():
    result, block = [], 0
    for workload in WORKLOADS:
        for repeat in range(REPEATS):
            for case in SEEDS:
                offset = block % len(CONDITIONS)
                for condition in CONDITIONS[offset:] + CONDITIONS[:offset]:
                    arm, loop = condition.split("_")
                    result.append(dict(workload=workload, repair_case=case, repeat=repeat,
                                       arm=arm, loop=loop, condition=condition))
                block += 1
    return result


def cell_key(row):
    return tuple(row.get(key) for key in ("workload", "repair_case", "condition", "repeat"))


def shortest_repair(nodes, seed, good):
    queue, seen = deque([(seed, 0)]), {node_key(seed)}
    while queue:
        node, depth = queue.popleft()
        if node_key(node) in good:
            return depth
        for other in nodes:
            key = node_key(other)
            if key not in seen and adjacent(node, other):
                seen.add(key)
                queue.append((other, depth + 1))
    return None


def artifact_path(root, original, evidence):
    """Resolve a runtime artifact only inside this supplied evidence subtree."""
    root = native_path(root)
    text = str(original).replace("\\", "/")
    direct = native_path(original)
    if direct.is_file() and direct.resolve().is_relative_to(root.resolve()):
        return direct
    if "/export/" not in text:
        raise ValueError("artifact is not an export path")
    suffix = "export/" + text.rsplit("/export/", 1)[1]
    if ".." in PurePosixPath(suffix).parts:
        raise ValueError("artifact path traverses directories")
    cache = getattr(evidence, "_loop_artifacts", {})
    key = str(root)
    if key not in cache:
        cache[key] = {}
        for path in root.rglob("*"):
            if path.is_file():
                name = path.as_posix()
                if "/export/" in name:
                    cache[key].setdefault("export/" + name.rsplit("/export/", 1)[1], []).append(path)
        evidence._loop_artifacts = cache
    matches = cache[key].get(suffix, [])
    if len(matches) != 1:
        raise ValueError("missing or ambiguous export artifact: " + suffix)
    return matches[0]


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
        check(exported.get("hard_repair") == node and exported.get("local_repair") is None, "export template mismatch")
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
        comparison = "<" if node["guard"] == "lt" else "<="
        c0, c1, o1, o2, c2, _ = node_key(node)
        stores = [line.strip() for line in source.splitlines() if re.search(r"\bOut\[[^\]]+\]\s*=", line)]
        expected = [f"if (index < {c0}) Out[index] = X[index] {operation} Y[index];",
                    f"if (index < {c1} && index + {o1} < numel) Out[index + {o1}] = X[index + {o1}] {operation} Y[index + {o1}];",
                    f"if (index < {c2} && index + {o2} {comparison} numel) Out[index + {o2}] = X[index + {o2}] {operation} Y[index + {o2}];"]
        check(stores == expected and tags[0] in source, "CUDA stores or identity tag mismatch")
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
        if row.get("accepted") is True or outcome(row) == "correct":
            check(latency(row) is not None and latency(row) > 0, "accepted candidate lacks positive measured latency")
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
        reference = artifact_path(root, job["reference_ptx"], evidence)
        reference_meta = evidence.json(reference.parent / "export.json", errors) or {}
        reference_source = evidence.text(reference.parent / "kernel.cu")
        evidence.text(reference)
        evidence.text(reference.parent / "ir.json")
        check(reference_meta.get("ok") and reference_meta.get("target") == target and reference_meta.get("kernel_symbol") == job["reference_entry"]
              and reference_meta.get("rewrites") == [] and reference_meta.get("hard_repair") is None and reference_meta.get("local_repair") is None,
              "reference export mismatch")
        check(f"if (index < numel) Out[index] = X[index] {operation} Y[index];" in reference_source and
              "cakev.hard-repair/" not in reference_source, "reference is not independent one-store kernel")
        adapter = evidence.json(directory / "process.json", errors) or {}
        check(adapter.get("command", [])[-3:-1] == ["-m", "cakev_verify.job_adapter"], "adapter command mismatch")
        children = list(directory.glob("volta-*"))
        for child in children:
            proc = evidence.json(child / "process.json", errors) or {}
            check(proc.get("command", [])[1:] == volta_arguments(job), "exact Volta command mismatch")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(label + ": missing/invalid hard artifact: " + str(exc))


def load_preflight(path, evidence=None):
    evidence, errors = evidence or Evidence(), []
    path = Path(path)
    data = evidence.json(path, errors) or {}
    if (data.get("schema_version") != 1 or data.get("profile") != "loop_repair_preflight" or
            data.get("domain_version") != DOMAIN_VERSION or data.get("status") != "passed" or data.get("target") != "sm_75"):
        errors.append("preflight schema/domain/status/target mismatch")
    hashes = data.get("source_sha256")
    if not isinstance(hashes, dict) or not hashes or not all(hash_value(value) for value in hashes.values()) or not hash_value(data.get("protocol_sha256")):
        errors.append("preflight source/protocol hashes missing")
    nodes, source_text = {}, {}
    for entry in data.get("nodes", []):
        try:
            row, source = entry["record"], entry["source"]
            key = entry["workload"], node_key(entry["node"])
            if key in nodes:
                errors.append("duplicate preflight node " + str(key))
            nodes[key] = entry
            if row_node(row) != entry["node"] or row["candidate"]["kernel"] != key[0] or entry["candidate_id"] != row["candidate_id"]:
                errors.append("preflight node/record mismatch")
            relative = Path(source["ledger_path"])
            ledger = (path.parent / relative).resolve()
            if relative.is_absolute() or not ledger.is_relative_to(path.parent.resolve()):
                raise ValueError("source ledger escapes preflight")
            if ledger not in source_text:
                source_text[ledger] = evidence.text(ledger)
            if source["sha256"] != evidence.files[str(ledger)]["sha256"] or type(source["line"]) is not int or source["line"] < 1:
                raise ValueError("source line/hash mismatch")
            if json.loads(source_text[ledger].splitlines()[source["line"] - 1]) != row:
                raise ValueError("embedded record differs from source ledger")
            audit_artifacts(row, path.parent, data.get("target"), evidence, errors)
            if outcome(row) == "unknown":
                errors.append("unresolved preflight outcome " + entry["candidate_id"])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append("preflight record invalid: " + str(exc))
    expected = {(workload, node_key(node)) for workload in WORKLOADS for node in all_nodes()}
    if set(nodes) != expected or len(data.get("nodes", [])) != len(expected):
        errors.append("preflight does not contain exactly 128 distinct real nodes")
    seed_checks = []
    for workload in WORKLOADS:
        good = {key for (kernel, key), entry in nodes.items() if kernel == workload and outcome(entry["record"]) == "correct"}
        for case, seed in SEEDS.items():
            entry = nodes.get((workload, node_key(seed)))
            row = (entry or {}).get("record", {})
            verdict = (row.get("verifier") or {}).get("verdict")
            if (row.get("numeric") or {}).get("passed") is not True or verdict not in KNOWN_FAILURES:
                errors.append(f"{workload}/{case}: seed is not numeric-pass with actual Volta diagnosis")
            distance = shortest_repair(all_nodes(), seed, good)
            if distance != (3 if case == "case_1" else 4):
                errors.append(f"{workload}/{case}: observed shortest repair distance {distance} differs from frozen difficulty")
            seed_checks.append(dict(workload=workload, repair_case=case, seed_verdict=verdict, shortest_repair_edits=distance))
    if data.get("seed_checks") != seed_checks:
        errors.append("preflight seed checks differ from observed graph")
    return dict(data=data, nodes=nodes, errors=errors, valid=not errors, seed_checks=seed_checks,
                sha256=evidence.files.get(str(path.resolve()), {}).get("sha256"), path=str(path.resolve()), evidence=evidence)
