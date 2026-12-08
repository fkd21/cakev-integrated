"""Independent artifact provenance regressions, without a GPU or compiler."""
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("local_artifact_audit_under_test", Path(__file__).parents[1] / "tools/audit_agent_artifacts.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def example(tmp_path, local=True):
    """A numerical-failure fixture: raw compiler artifacts still need auditing."""
    run = tmp_path / "run"
    candidate = dict(kernel="f32_add", schedule=dict(threads=128, vector_width=1), rewrites=[], parent=None, rationale="unit fixture")
    if local:
        candidate["local_repair"] = dict(cut=63, offset=64, guard="lt")
    cid, tags = audit.candidate_identity(candidate, "sm_75")
    root = run / "private/build/export/f32_add" / cid
    root.mkdir(parents=True)
    entry = "fixture_kernel_" + cid
    source = "__global__ void %s() {\nconstexpr int64_t numel = 127LL;\n" % entry
    if local:
        source += "// " + tags[0] + "\n"
        source += "if (index < 63) Out[index] = X[index] + Y[index];\n"
        source += "if (index < 63 && index + 64 < numel) Out[index + 64] = X[index + 64] + Y[index + 64];\n"
    else:
        source += "if (index < numel) Out[index] = X[index] + Y[index];\n"
    (root / "kernel.cu").write_text(source + "}\n", encoding="utf-8")
    (root / "kernel.ptx").write_text(".version 9.0\n.target sm_75\n.visible .entry %s() {}\n" % entry, encoding="utf-8")
    ir = dict(metadata=dict(cakev=dict(rewrites=tags, schedule=candidate["schedule"])),
              block_dim=[128, 1, 1], parameters=[dict(name=name, type=dict(dtype="f32", shape=[127])) for name in ("X", "Y", "Out")],
              body=[dict(opcode="elementwise", attrs=dict(kind="add", vector_width=1))])
    write_json(root / "ir.json", ir)
    exported = dict(ok=True, candidate_id=cid, kernel="f32_add", target="sm_75", schedule=candidate["schedule"], rewrites=[], kernel_symbol=entry,
                    files={kind: str(root / name) for kind, name in (("cuda", "kernel.cu"), ("ptx", "kernel.ptx"), ("ir", "ir.json"))})
    if local:
        exported["local_repair"] = candidate["local_repair"]
    write_json(root / "export.json", exported)
    row = dict(iteration=0, candidate=candidate, candidate_id=cid, export=exported,
               numeric=dict(passed=False, checked=127, mismatches=1), verifier=None)
    write_json(run / "run.json", dict(workload="f32_add", target="sm_75", arm="B", profile="local_repair" if local else "repair"))
    (run / "private/candidates.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (run / "private/tool_calls.jsonl").write_text("", encoding="utf-8")
    return run, root, row


def test_local_hash_includes_all_parameters_and_keeps_legacy_hash():
    candidate = dict(kernel="f32_add", schedule=dict(threads=128, vector_width=1), rewrites=[])
    payload = {**candidate, "target": "sm_75"}
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    assert audit.candidate_identity(candidate, "sm_75")[0] == expected
    hashes = set()
    for cut, offset, guard in itertools.product((63, 64, 65), (63, 64, 65), ("lt", "le")):
        modified = {**candidate, "local_repair": dict(cut=cut, offset=offset, guard=guard)}
        cid, tags = audit.candidate_identity(modified, "sm_75")
        assert tags == [f"cakev.local-repair/v1:cut={cut}:offset={offset}:guard={guard}"]
        hashes.add(cid)
    assert len(hashes) == 18 and expected not in hashes


@pytest.mark.parametrize("local", [True, False])
def test_numeric_failure_still_has_valid_auditable_artifacts(tmp_path, local):
    run, _, _ = example(tmp_path, local=local)
    report = audit.audit_run(run)
    assert report["clean"], report
    assert report["candidates"] == 1 and report["real_verifier_calls"] == 0


@pytest.mark.parametrize("tampering, expected_error", [
    ("cuda_guard", "local CUDA stores"),
    ("extra_store", "local CUDA stores"),
    ("ir_metadata", "local IR identity"),
    ("export_params", "export metadata differs"),
    ("ptx_entry", "PTX entry absent"),
    ("ptx_target", "PTX target differs"),
    ("stale_hash", "candidate provenance hash"),
])
def test_numeric_failure_cannot_hide_local_provenance_tampering(tmp_path, tampering, expected_error):
    run, root, row = example(tmp_path)
    if tampering in ("cuda_guard", "extra_store"):
        path = root / "kernel.cu"
        text = path.read_text()
        text = text.replace("index + 64 < numel", "index + 64 <= numel") if tampering == "cuda_guard" else text + "Out[0] = 0;\n"
        path.write_text(text, encoding="utf-8")
    elif tampering == "ir_metadata":
        ir = audit.read(root / "ir.json")
        ir["metadata"]["cakev"]["rewrites"] = []
        write_json(root / "ir.json", ir)
    elif tampering == "export_params":
        metadata = audit.read(root / "export.json")
        metadata["local_repair"]["cut"] = 64
        write_json(root / "export.json", metadata)
    elif tampering.startswith("ptx"):
        path = root / "kernel.ptx"
        text = path.read_text().replace(row["export"]["kernel_symbol"], "other_kernel") if tampering == "ptx_entry" else path.read_text().replace("sm_75", "sm_80")
        path.write_text(text, encoding="utf-8")
    else:
        legacy = copy.deepcopy(row["candidate"])
        legacy.pop("local_repair")
        row["candidate_id"] = audit.candidate_identity(legacy, "sm_75")[0]
        (run / "private/candidates.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit.audit_run(run)
    assert not report["passed"]
    assert any(expected_error in error for error in report["errors"]), report


def test_local_profile_rejects_missing_domain_parameters(tmp_path):
    run, _, _ = example(tmp_path, local=False)
    config = audit.read(run / "run.json")
    config["profile"] = "local_repair"
    write_json(run / "run.json", config)
    report = audit.audit_run(run)
    assert not report["passed"]
    assert any("missing its parameters" in error for error in report["errors"])
