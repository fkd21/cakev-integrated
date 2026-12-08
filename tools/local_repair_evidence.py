"""Independent, CPU-only definitions and provenance checks for local repair logs."""
from __future__ import annotations

from datetime import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

PARAMETERS = {"cut": (63, 64, 65), "offset": (63, 64, 65), "guard": ("lt", "le")}
WORKLOADS = ("f32_add", "f32_mul")
SEEDS = {"case_1": {"cut": 65, "offset": 64, "guard": "lt"},
         "case_2": {"cut": 65, "offset": 64, "guard": "le"}}
KNOWN_FAILURES = {"race", "out_of_bounds", "inequivalent", "deadlock"}
BUDGET = 5


def native_path(path):
    """Allow deeply nested downloaded compiler artifacts on Windows."""
    path = Path(path)
    text = str(path.resolve())
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        text = "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text
    return Path(text)


def digest(path):
    return hashlib.sha256(native_path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def hash_value(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def node_key(node):
    if not isinstance(node, dict) or set(node) != set(PARAMETERS):
        raise ValueError("local parameters must contain exactly cut, offset, guard")
    for field, allowed in PARAMETERS.items():
        if node[field] not in allowed or (field != "guard" and type(node[field]) is not int):
            raise ValueError(f"invalid local parameter {field}: {node[field]!r}")
    return tuple(node[field] for field in PARAMETERS)


def all_nodes():
    return [dict(zip(PARAMETERS, values)) for values in itertools.product(*PARAMETERS.values())]


def adjacent(left, right):
    return sum(a != b for a, b in zip(node_key(left), node_key(right))) == 1


def row_node(row):
    return (row.get("candidate") or {}).get("local_repair")


def outcome(row):
    """Three-valued evidence outcome; injected labels are deliberately not used."""
    numeric = (row.get("numeric") or {}).get("passed")
    verifier = row.get("verifier") or {}
    if numeric is False:
        return "incorrect"
    if verifier.get("verifier") != "volta" or not verifier.get("log_dir"):
        return "unknown"
    verdict = verifier.get("verdict")
    if numeric is True and verdict == "equivalent" and verifier.get("passed") is True:
        return "correct"
    if verdict in KNOWN_FAILURES and verifier.get("passed") is False:
        return "incorrect"
    return "unknown"


def admitted(row, policy):
    if (row.get("export") or {}).get("ok") is not True or (row.get("numeric") or {}).get("passed") is not True:
        return False
    return policy in ("A", "R-A") or outcome(row) == "correct"


def latency(row):
    value = (row.get("timing") or {}).get("median_us")
    return value if finite(value) else None


def seconds(first, last):
    try:
        elapsed = (datetime.fromisoformat(last.replace("Z", "+00:00")) -
                   datetime.fromisoformat(first.replace("Z", "+00:00"))).total_seconds()
        return elapsed if elapsed >= 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


class Evidence:
    """Record the exact bytes consumed, including evidence from partial sessions."""
    def __init__(self):
        self.files = {}

    def text(self, path):
        path = Path(path)
        payload = native_path(path).read_bytes()
        self.files[str(path.resolve())] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        return payload.decode("utf-8-sig")

    def json(self, path, errors, required=True):
        try:
            return json.loads(self.text(path))
        except (OSError, ValueError, UnicodeError) as exc:
            if required or Path(path).exists():
                errors.append(f"{path}: {exc}")
            return None

    def jsonl(self, path, errors):
        rows = []
        try:
            content = self.text(path)
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path}: {exc}")
            return rows
        for line, text in enumerate(content.splitlines(), 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                rows.append(row)
            except ValueError as exc:
                errors.append(f"{path}:{line}: {exc}")
        return rows


def audit_verifier_evidence(row, artifact_root, evidence, errors):
    """Check saved adapter and Volta streams; record their exact source hashes."""
    verifier = row.get("verifier") or {}
    if (row.get("numeric") or {}).get("passed") is not True:
        return
    label = str(row.get("candidate_id", "unknown candidate"))
    if verifier.get("verifier") != "volta" or not verifier.get("log_dir"):
        errors.append(label + ": missing real Volta evidence")
        return
    original = str(verifier["log_dir"]).replace("\\", "/")
    root = native_path(artifact_root)
    directory = None
    # Original runtime paths work during collection. Relocated archives retain
    # the uniquely named adapter directory under the supplied artifact root.
    if native_path(original).is_dir():
        directory = native_path(original)
    else:
        matches = [p for p in root.rglob(original.rsplit("/", 1)[-1]) if p.is_dir()]
        if len(matches) == 1:
            directory = matches[0]
    if directory is None:
        errors.append(label + ": missing/ambiguous raw verifier directory")
        return
    try:
        adapter = evidence.json(directory / "process.json", errors) or {}
        raw_lines = [line for line in evidence.text(directory / "stdout.log").splitlines() if line.strip()]
        evidence.text(directory / "stderr.log")
        raw = json.loads(raw_lines[-1])
        if (adapter.get("state") != "finished" or adapter.get("timed_out") or adapter.get("error")
                or adapter.get("returncode") != 0 or not isinstance(adapter.get("command"), list)):
            errors.append(label + ": adapter process did not complete successfully")
        if raw.get("verdict") != verifier.get("verdict") or raw.get("diagnostics") != verifier.get("diagnostics"):
            errors.append(label + ": raw adapter verdict/diagnostic mismatch")
        job = evidence.json(directory / "job.json", errors) or {}
        if job.get("candidate_id") != row.get("candidate_id"):
            errors.append(label + ": verifier job candidate ID mismatch")
        children = list(directory.glob("volta-*"))
        if len(children) != 1:
            errors.append(label + ": expected exactly one saved Volta subprocess")
            return
        process = evidence.json(children[0] / "process.json", errors) or {}
        stdout = evidence.text(children[0] / "stdout.log")
        stderr = evidence.text(children[0] / "stderr.log")
        details = raw.get("details") or {}
        if (process.get("state") != "finished" or process.get("timed_out") or process.get("error")
                or process.get("command") != details.get("command") or not process.get("command")):
            errors.append(label + ": incomplete/mismatched real Volta subprocess")
        verdict = verifier.get("verdict")
        if verdict == "equivalent" and (process.get("returncode") != 0 or
                "EQUIVALENT" not in stdout.splitlines() or details.get("status") != "EQUIVALENT"):
            errors.append(label + ": equivalent verdict lacks raw equivalence evidence")
        if verdict in ("race", "out_of_bounds"):
            needle = "data race" if verdict == "race" else "out-of-bounds"
            if needle not in stderr.lower():
                errors.append(label + ": safety verdict lacks raw diagnostic")
        if verdict == "unsupported" and details.get("status") != "UNSUPPORTED":
            errors.append(label + ": unsupported mapping disagrees with raw status")
        if not stdout and not stderr:
            errors.append(label + ": empty Volta output")
    except (OSError, UnicodeError, ValueError, IndexError, TypeError) as exc:
        errors.append(label + ": invalid raw verifier evidence: " + str(exc))


def load_preflight(path, evidence=None):
    """Validate a complete real-evaluation table against its raw source ledgers.

    source.ledger_path is relative to the preflight JSON directory and source.line
    is a one-based physical line number. source.sha256 hashes the entire ledger.
    This verifies provenance and recorded evidence, not a fresh GPU execution.
    """
    evidence = evidence or Evidence()
    path = Path(path)
    errors = []
    data = evidence.json(path, errors) or {}
    if not isinstance(data, dict):
        data = {}
        errors.append("preflight must be an object")
    if data.get("schema_version") != 1 or data.get("profile") != "local_repair_preflight":
        errors.append("preflight schema/profile mismatch")
    if "status" in data and data["status"] != "passed":
        errors.append("preflight collection did not finish successfully")
    if not isinstance(data.get("target"), str) or not data["target"]:
        errors.append("preflight missing target")
    if not hash_value(data.get("protocol_sha256")):
        errors.append("preflight missing protocol SHA256")
    source_hashes = data.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes or not all(hash_value(v) for v in source_hashes.values()):
        errors.append("preflight missing valid execution-source hashes")
    nodes, source_text = {}, {}
    entries = data.get("nodes", [])
    if not isinstance(entries, list):
        errors.append("preflight nodes must be a list")
        entries = []
    for index, entry in enumerate(entries):
        label = f"preflight node {index}"
        if not isinstance(entry, dict):
            errors.append(label + ": expected an object")
            continue
        row, source = entry.get("record"), entry.get("source") or {}
        try:
            key = (entry.get("workload"), node_key(entry.get("node")))
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if key in nodes:
            errors.append(f"{label}: duplicate node {key}")
        nodes[key] = entry
        if not isinstance(row, dict):
            errors.append(label + ": missing raw record")
            continue
        if row_node(row) != entry["node"] or (row.get("candidate") or {}).get("kernel") != key[0]:
            errors.append(label + ": record/node mismatch")
        if not entry.get("candidate_id") or entry["candidate_id"] != row.get("candidate_id"):
            errors.append(label + ": candidate ID mismatch")
        if (row.get("export") or {}).get("target") != data.get("target"):
            errors.append(label + ": target mismatch")
        numeric = (row.get("numeric") or {}).get("passed")
        if type(numeric) is not bool:
            errors.append(label + ": missing real numerical result")
        verifier = row.get("verifier") or {}
        if numeric is True:
            if verifier.get("verifier") != "volta" or not verifier.get("log_dir"):
                errors.append(label + ": numeric-pass node missing real Volta invocation")
            if (row.get("export") or {}).get("ok") is not True or latency(row) is None:
                errors.append(label + ": numeric-pass node lacks successful export/timing for R-A")
        relative, line = source.get("ledger_path"), source.get("line")
        try:
            if not isinstance(relative, str) or Path(relative).is_absolute():
                raise ValueError("source ledger_path must be relative")
            ledger = (path.parent / relative).resolve()
            if not ledger.is_relative_to(path.parent.resolve()):
                raise ValueError("source ledger is outside the preflight directory")
            if ledger not in source_text:
                source_text[ledger] = evidence.text(ledger)
            if source.get("sha256") != evidence.files[str(ledger)]["sha256"]:
                raise ValueError("source ledger SHA256 mismatch")
            if type(line) is not int or line < 1:
                raise ValueError("source.line must be a positive physical line number")
            original = json.loads(source_text[ledger].splitlines()[line - 1])
            if original != row:
                raise ValueError("embedded record differs from source ledger line")
        except (OSError, UnicodeError, ValueError, IndexError) as exc:
            errors.append(f"{label}: {exc}")
        artifact_root = source.get("artifact_root", ".")
        if not isinstance(artifact_root, str) or Path(artifact_root).is_absolute():
            errors.append(label + ": artifact_root must be relative")
        else:
            root = (path.parent / artifact_root).resolve()
            if not root.is_relative_to(path.parent.resolve()):
                errors.append(label + ": artifact_root escapes preflight directory")
            else:
                audit_verifier_evidence(row, root, evidence, errors)
    expected = {(kernel, node_key(node)) for kernel in WORKLOADS for node in all_nodes()}
    if set(nodes) != expected:
        errors.append(f"preflight domain incomplete: missing={len(expected-set(nodes))}, unexpected={len(set(nodes)-expected)}")
    if len(entries) != 36:
        errors.append(f"preflight has {len(entries)} records, expected 36")
    return {"data": data, "nodes": nodes, "errors": errors, "valid": not errors,
            "sha256": evidence.files.get(str(path.resolve()), {}).get("sha256"),
            "path": str(path.resolve()), "evidence": evidence}
