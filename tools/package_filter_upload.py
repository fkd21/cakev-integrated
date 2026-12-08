"""Create a fresh source upload with its passed development-gate receipt.

Uses the established source allowlist, including upstream parser/test sources.
No GPU/model work runs here. The final upload is created only when this CLI is
explicitly invoked after all execution and independent-audit files are ready.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tools.package_agent_evidence import files_under, protected, SOURCE_EXCLUDE, SOURCE_SUFFIXES, CREDENTIAL_NAMES
from tools.preflight_exec import verify_offline_gate

FOLDERS = ("cakev", "cakev_agent", "cakev_verify", "tools", "tests", "upstream")
ROOT_FILES = ("pyproject.toml", "README.md", "SOURCES.json", "VALIDATION.md", "env.sh")
GATE_MEMBER = "integrated/exec_development_gate.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selected_sources(project):
    project = Path(project).resolve()
    paths = []
    for name in ROOT_FILES:
        path = project / name
        if path.is_file() and not path.is_symlink():
            paths.append(path)
    for folder in FOLDERS:
        directory = project / folder
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path, local in files_under(directory):
            relative = Path(folder) / local
            if (protected(relative) or set(relative.parts) & SOURCE_EXCLUDE or path.suffix not in SOURCE_SUFFIXES
                    or any(part.lower() in CREDENTIAL_NAMES for part in relative.parts)):
                continue
            paths.append(path)
    # Keep the report's reproducible figure scripts, without old reports/results.
    report = project / "final_report"
    if report.is_dir() and not report.is_symlink():
        paths.extend(p for p in report.glob("*.py") if p.is_file() and not p.is_symlink() and not protected(p.relative_to(project)))
    return sorted(set(paths))


def package_upload(offline_gate, output, *, project=PROJECT):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("Choose a new .zip output")
    manifest_path, receipt_path = output.with_suffix(".manifest.json"), output.with_suffix(".receipt.json")
    for path in (output, manifest_path, receipt_path):
        if path.exists():
            raise FileExistsError("Preserve existing output; choose a fresh name: " + str(path))
    gate = verify_offline_gate(offline_gate, project)
    payload = {"integrated/" + path.relative_to(project).as_posix(): path.read_bytes()
               for path in selected_sources(project)}
    required = {"integrated/pyproject.toml", "integrated/README.md",
                "integrated/upstream/verifier/tests/test_parse.py",
                "integrated/cakev/exec_repair.py", "integrated/cakev/exec_server.py",
                "integrated/cakev/exec_state.py",
                "integrated/cakev/exec_experiment.py", "integrated/tools/exec_protocol.md",
                "integrated/tools/exec_evidence.py", "integrated/tools/exec_feedback_audit.py",
                "integrated/tools/preflight_exec.py", "integrated/tools/run_exec_round.py",
                "integrated/cakev/filter_agent.py", "integrated/cakev/filter_repair.py",
                "integrated/cakev/filter_state.py", "integrated/cakev/filter_server.py",
                "integrated/cakev/filter_experiment.py", "integrated/cakev/exec_domain.py",
                "integrated/tools/filter_protocol.md", "integrated/tools/filter_evidence.py",
                "integrated/tools/filter_transcript_audit.py", "integrated/tools/filter_feedback_audit.py",
                "integrated/tools/preflight_filter.py", "integrated/tools/run_filter_round.py"}
    if not required.issubset(payload):
        raise ValueError("Execution/audit upload is not ready; missing: " + ", ".join(sorted(required - payload.keys())))
    payload[GATE_MEMBER] = Path(offline_gate).read_bytes()
    if sha(payload[GATE_MEMBER]) != gate["sha256"]:
        raise ValueError("Development gate changed while packaging")
    for relative, expected in gate["analysis_source_sha256"].items():
        if sha(payload["integrated/" + relative]) != expected:
            raise ValueError("Development-tested source changed while packaging: " + relative)
    manifest = {name: sha(data) for name, data in sorted(payload.items())}
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(name, data)
        archive.writestr("SOURCE_SHA256.json", manifest_bytes)
    with manifest_path.open("xb") as stream:
        stream.write(manifest_bytes)
    receipt = dict(schema="cakev.filter-source-upload/v1", created_utc=datetime.now(timezone.utc).isoformat(),
        path=str(output), bytes=output.stat().st_size, sha256=sha(output.read_bytes()),
        source_members=len(manifest), source_sha256=manifest,
        manifest_path=str(manifest_path), manifest_sha256=sha(manifest_bytes),
        offline_gate=dict(member=GATE_MEMBER, sha256=gate["sha256"], development_nodes=96, passed=True),
        supported_targets={"sm_75": "T4", "sm_80": "A100", "sm_89": "L4"}, isolated_preflight_nodes_per_gpu=63,
        isolated_model_sessions_per_gpu=27,
        exclusion_policy=dict(folders=sorted(SOURCE_EXCLUDE), hidden=True, credentials=True,
                              symlinks=True, suffixes=sorted(SOURCE_SUFFIXES)))
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2); stream.write("\n")
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline-gate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    receipt = package_upload(args.offline_gate, args.out)
    print(json.dumps({key: value for key, value in receipt.items() if key != "source_sha256"}, indent=2))


if __name__ == "__main__":
    main()
