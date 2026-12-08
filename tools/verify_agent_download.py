"""Verify, safely extract, and independently re-audit downloaded agent evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_members(bundle):
    """Reject traversal, Windows aliases/ADS, duplicate names, credentials and links."""
    names, folded = set(), set()
    for item in bundle.infolist():
        name = item.filename
        path = PurePosixPath(name)
        reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
        if (not name or "\\" in name or path.is_absolute() or
                any(not part or part in (".", "..") or ":" in part or part.endswith((" ", ".")) or
                    part.split(".")[0].upper() in reserved for part in name.rstrip("/").split("/")) or
                any(part.startswith(".") for part in path.parts) or
                path.name.lower() in {"auth.json", "credentials", "credentials.json", "credentials.json.enc"} or
                name in names or name.casefold() in folded or
                stat.S_ISLNK(item.external_attr >> 16)):
            raise ValueError("Unsafe, protected or duplicate archive member: " + name)
        names.add(name)
        folded.add(name.casefold())
    return {name for name in names if not name.endswith("/")}


def validate_archive(archive, project=None):
    project = Path(project or Path(__file__).resolve().parents[1])
    current_source_differences, source_checks = [], []
    with zipfile.ZipFile(archive) as bundle:
        files = safe_members(bundle)
        manifest = json.loads(bundle.read("SHA256.json"))
        if files != set(manifest) | {"SHA256.json"}:
            raise ValueError("Archive file inventory does not match SHA256.json")
        for name, expected in manifest.items():
            if digest(bundle.read(name)) != expected:
                raise ValueError("Manifest hash mismatch: " + name)
        cache_manifest = json.loads(bundle.read("compiled_artifacts_manifest.json"))
        with zipfile.ZipFile(io.BytesIO(bundle.read("compiled_artifacts.zip"))) as cache:
            cache_files = safe_members(cache)
            expected_cache = [row["archive_path"] for row in cache_manifest]
            if cache_files != set(expected_cache) or len(expected_cache) != len(set(expected_cache)):
                raise ValueError("Compiler cache inventory mismatch")
            for row in cache_manifest:
                data = cache.read(row["archive_path"])
                if len(data) != row["bytes"] or digest(data) != row["sha256"]:
                    raise ValueError("Compiler cache hash mismatch: " + row["archive_path"])
        with zipfile.ZipFile(io.BytesIO(bundle.read("source_effective.zip"))) as source:
            safe_members(source)
            for name in sorted(files):
                if PurePosixPath(name).name != "environment.json":
                    continue
                environment = json.loads(bundle.read(name))
                for relative, expected in environment.get("source_sha256", {}).items():
                    archived = digest(source.read("integrated/" + relative))
                    if archived != expected:
                        raise ValueError("Executed source hash mismatch: " + relative)
                    source_checks.append(dict(environment=name, path=relative, sha256=expected))
                    local = project / relative
                    local_digest = digest(local.read_bytes()) if local.is_file() else None
                    if local_digest != archived:
                        current_source_differences.append(dict(path=relative, archived=archived, current=local_digest))
        collection_errors = json.loads(bundle.read("collection_errors.json")) if "collection_errors.json" in files else []
    return dict(manifest_files_verified=len(manifest), cache_files_verified=len(cache_manifest),
                source_files_verified=len(source_checks), source_matches_executed_hashes=bool(source_checks),
                current_source_differences=current_source_differences, collection_errors=collection_errors)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extended_path(path):
    path = path.resolve()
    return Path("\\\\?\\" + str(path)) if os.name == "nt" and not str(path).startswith("\\\\?\\") else path


def verify(archive, output, notebook=None, expected_sha256=None):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    project = Path(__file__).resolve().parents[1]
    archive_hash = digest(archive.read_bytes())
    if expected_sha256 and archive_hash != expected_sha256.lower():
        raise ValueError("Downloaded archive does not match supplied SHA-256")
    validation = validate_archive(archive, project)
    output.mkdir(parents=True, exist_ok=True)
    extracted = extended_path(output / "artifacts")
    if extracted.exists():
        raise FileExistsError("Preserve existing extracted evidence; choose a new --out-dir")
    extracted.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(extracted)
    destination = output / archive.name
    if destination != archive:
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copy2(archive, destination)
    receipt = dict(verified_utc=datetime.now(timezone.utc).isoformat(), archive=archive.name,
                   archive_bytes=archive.stat().st_size, archive_sha256=archive_hash,
                   expected_archive_sha256=expected_sha256, **validation)
    if notebook:
        notebook = Path(notebook).resolve()
        parsed = json.loads(notebook.read_text(encoding="utf-8"))
        if not isinstance(parsed.get("cells"), list):
            raise ValueError("Invalid notebook")
        notebook_out = output / notebook.name
        if notebook_out != notebook:
            if notebook_out.exists():
                raise FileExistsError(notebook_out)
            shutil.copy2(notebook, notebook_out)
        receipt.update(notebook=notebook.name, notebook_bytes=notebook.stat().st_size,
                       notebook_sha256=digest(notebook.read_bytes()), notebook_cells=len(parsed["cells"]))
    agent = load_module("download_agent_audit", project / "cakev/agent_audit.py")
    raw = load_module("download_artifact_audit", project / "tools/audit_agent_artifacts.py")
    recheck_source = {relative: digest((project / relative).read_bytes()) for relative in
                      ("cakev/agent_audit.py", "tools/audit_agent_artifacts.py", "tools/verify_agent_download.py")}
    attempts = {}
    repair_reports = {}
    recheck = output / "recheck"
    recheck.mkdir(exist_ok=True)
    for path in sorted(extracted.rglob("attempt.json")):
        relative = path.parent.relative_to(extracted).as_posix()
        attempts[relative] = agent.audit_attempt(path.parent)
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("profile") == "repair":
            report_dir = recheck / ("repair-" + digest(relative.encode())[:12])
            report_source = project / "tools/summarize_repair_results.py"
            recheck_source["tools/summarize_repair_results.py"] = digest(report_source.read_bytes())
            reporter = load_module("download_repair_report", report_source)
            result = reporter.write_report(path.parent, report_dir)
            repair_reports[relative] = dict(protocol_complete=result["protocol_complete"],
                                            report_directory=str(report_dir),
                                            report_sha256=digest((report_dir / "repair_report.json").read_bytes()))
    raw_result = raw.audit(extracted)
    receipt.update(attempts=attempts, artifact_audit=raw_result, repair_reports=repair_reports,
                   recheck_source_sha256=recheck_source,
                   evidence_integrity_verified=True,
                   audits_passed=bool(attempts) and all(a["passed"] for a in attempts.values()) and raw_result["passed"],
                   raw_artifacts_clean=raw_result["clean"])
    receipt["verification_passed"] = (receipt["audits_passed"] and not validation["collection_errors"]
                                       and all(r["protocol_complete"] for r in repair_reports.values()))
    (output / "download_verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sha256", help="Digest printed by the runtime packaging step")
    args = parser.parse_args(argv)
    receipt = verify(args.archive, args.out_dir, args.notebook, args.sha256)
    print(json.dumps({key: value for key, value in receipt.items()
                      if key not in ("attempts", "artifact_audit", "repair_reports")}))
    return 0 if receipt["verification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
