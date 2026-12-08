"""Verify a downloaded diverse-task archive without running GPU code or a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verify_agent_download import validate_archive, extended_path, safe_members
from tools.diverse_evidence import digest, load_preflight
from tools.summarize_diverse_results import write_report
from tools.replay_diverse_random import replay


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(archive, output, expected_sha256, notebook=None):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    if digest(archive) != expected_sha256.lower():
        raise ValueError("Downloaded archive hash differs from runtime packaging")
    integrity = validate_archive(archive)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("artifacts", "recheck", "download_verification.json"):
        if (output / name).exists():
            raise FileExistsError("Preserve existing evidence: " + str(output / name))
    target = output / archive.name
    if target != archive:
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(archive, target)
    artifacts = extended_path(output / "artifacts")
    artifacts.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(artifacts)
    notebook_info = {}
    if notebook:
        notebook = Path(notebook).resolve()
        parsed = read(notebook)
        if not isinstance(parsed.get("cells"), list):
            raise ValueError("Invalid executed notebook")
        dest = output / notebook.name
        if notebook != dest:
            if dest.exists():
                raise FileExistsError(dest)
            shutil.copy2(notebook, dest)
        notebook_info = dict(notebook=notebook.name, notebook_bytes=notebook.stat().st_size,
                             notebook_sha256=digest(notebook), notebook_cells=len(parsed["cells"]))
    preflight = artifacts / "preflight/preflight.json"
    table = load_preflight(preflight)
    environment = read(artifacts / "environment.json")
    ready = read(artifacts / "preflight_ready.json")
    frozen = artifacts / "source_frozen.zip"
    with zipfile.ZipFile(frozen) as source:
        safe_members(source)
        import hashlib
        frozen_preflight_sources_match = all(hashlib.sha256(source.read("integrated/" + name)).hexdigest() == expected ==
            environment["source_sha256"].get(name) for name, expected in table["data"]["source_sha256"].items())
    recheck = output / "recheck"
    recheck.mkdir()
    report = write_report(artifacts / "agents", preflight, recheck / "report")
    remote = read(artifacts / "report/diverse_report.json")
    random = read(artifacts / "random/diverse_random_report.json")
    regenerated = replay(preflight, recheck / "random", random["trials_per_task"], random["master_seed"])
    old_ledger = artifacts / "random" / random["trajectory_ledger"]["path"]
    new_ledger = recheck / "random" / regenerated["trajectory_ledger"]["path"]
    old_paths = [json.loads(line) for line in old_ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    new_paths = [json.loads(line) for line in new_ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = ("schema_version", "profile", "target", "expected_sessions", "observed_sessions", "protocol_complete",
              "errors", "conditions", "cases", "strata", "task_metadata", "paired_v2_vs_simple", "preflight_sha256", "protocol_sha256")
    clean_runs = lambda data: [{key: value for key, value in run.items() if key != "path"} for run in data["runs"]]
    checks = dict(
        no_collection_errors=not integrity["collection_errors"],
        archived_sources_match_execution=integrity["source_matches_executed_hashes"],
        frozen_preflight_sources_match=frozen_preflight_sources_match,
        source_freeze_archive_hash_valid=digest(frozen) == environment.get("source_archive_sha256"),
        ready_preflight_hash_valid=digest(preflight) == ready.get("preflight_sha256"),
        ready_random_hash_valid=digest(artifacts / "random/diverse_random_report.json") == ready.get("random_report_sha256"),
        protocol_hash_valid=digest(artifacts / "diverse_protocol.md") == table["data"].get("protocol_sha256"),
        preflight_valid=table["valid"], diverse_protocol_complete=report["protocol_complete"],
        full_matrix_observed=report["expected_sessions"] == report["observed_sessions"] == 72,
        remote_report_matches=all(remote[field] == report[field] for field in fields) and clean_runs(remote) == clean_runs(report),
        random_trajectories_match=old_paths == new_paths,
        random_outcomes_match=random["cases"] == regenerated["cases"],
        random_original_ledger_hash_valid=digest(old_ledger) == random["trajectory_ledger"]["sha256"],
    )
    receipt = dict(verified_utc=datetime.now(timezone.utc).isoformat(), profile="diverse_repair_download",
        archive=archive.name, archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
        expected_archive_sha256=expected_sha256, **integrity, **notebook_info,
        checks=checks, verification_passed=all(checks.values()),
        preflight_nodes=len(table["nodes"]), preflight_errors=table["errors"],
        agent_sessions=report["observed_sessions"], agent_attempts=sum(run.get("candidate_attempts", 0) for run in report["runs"]),
        agent_full_evaluations=sum(run.get("full_evaluations", 0) for run in report["runs"]),
        report_errors=report["errors"], invalid_sessions=[{key: run.get(key) for key in ("condition", "workload", "task_id", "repeat", "errors")}
                                                       for run in report["runs"] if not run["protocol_complete"]],
        random_trajectories=len(old_paths), random_bytes_identical=old_ledger.read_bytes() == new_ledger.read_bytes(),
        random_newline_note="Platform newline differences do not change parsed trajectories; original archive bytes are retained.",
        recheck_report="recheck/report/diverse_report.json", recheck_report_sha256=digest(recheck / "report/diverse_report.json"),
        gpu_evaluations_added=0, model_sessions_added=0,
        analysis_source_sha256={name: digest(Path(__file__).with_name(name)) for name in
            ("verify_diverse_download.py", "summarize_diverse_results.py", "audit_diverse_runs.py", "diverse_evidence.py", "diverse_feedback_audit.py", "replay_diverse_random.py")})
    (output / "download_verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args(argv)
    receipt = verify(args.archive, args.out_dir, args.sha256, args.notebook)
    print(json.dumps({key: receipt[key] for key in ("verification_passed", "checks", "agent_sessions", "agent_attempts", "agent_full_evaluations", "random_trajectories")}, indent=2))
    return 0 if receipt["verification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
