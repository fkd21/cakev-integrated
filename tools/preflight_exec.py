"""Record all 48 held-out nodes on one real T4, A100 or L4 numeric/Volta pipeline."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_device(device, target):
    expected = {"sm_75": ("t4", "7.5", "T4"), "sm_80": ("a100", "8.0", "A100"),
                "sm_89": ("l4", "8.9", "L4")}
    if target not in expected:
        raise ValueError("Unsupported frozen GPU target: " + target)
    profile, capability, name = expected[target]
    device_name = str(device.get("name", "")).strip()
    name_matches = (re.fullmatch(r"(?:NVIDIA\s+)?L4", device_name, re.IGNORECASE) if target == "sm_89"
                    else re.search(r"\b" + name + r"\b", device_name, re.IGNORECASE))
    if (device.get("cuda_available") is not True or device.get("capability") != capability
            or name_matches is None):
        raise ValueError(f"Expected actual {name} capability {capability} for {target}; observed {device!r}")
    return profile


def verify_offline_gate(path, project=PROJECT):
    """Bind the completed 96-node development gate to its tested source files."""
    path, project = Path(path).resolve(), Path(project).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    required_checks = {"real_preflight_valid", "exactly_96_nodes", "exactly_six_verified_endpoints",
        "independent_reconstruction_and_replay_match", "correct_endpoint_false_exclusions_zero",
        "terminal_filter_preserves_budget_paths", "nontrivial_terminal_shrink_observed",
        "all_historical_candidate_states_valid", "shared_planner_independent_checks_pass", "no_pipeline_or_torch_import"}
    if (data.get("profile") != "executable_diagnostics_development_audit" or data.get("passed") is not True
            or data.get("planner_audited") is not True or data.get("nodes") != 96
            or not required_checks.issubset(data.get("checks", {}))
            or any(value is not True for value in data["checks"].values())):
        raise ValueError("A passed complete 96-node witness/path/shared-planner development audit is required")
    sources = data.get("analysis_source_sha256", {})
    required_sources = {"tools/audit_executable_diagnostics.py", "tools/diverse_evidence.py",
                        "cakev/executable_diagnostics.py", "cakev/diverse_repair.py", "cakev/repair_planner.py"}
    canonical = {}
    for relative, expected in sources.items():
        relative = relative.replace("\\", "/")
        source = (project / relative).resolve()
        if not source.is_relative_to(project) or not source.is_file() or digest(source) != expected:
            raise ValueError("Development gate source differs or is unavailable: " + relative)
        canonical[relative] = expected
    if not required_sources.issubset(canonical):
        raise ValueError("Development gate lacks required source provenance")
    return dict(path=str(path), sha256=digest(path), profile=data["profile"], nodes=96,
                checks=data["checks"], analysis_source_sha256=canonical)


def outcome(row):
    numeric, verifier = row.get("numeric") or {}, row.get("verifier") or {}
    if numeric.get("passed") is False:
        return "incorrect"
    if numeric.get("passed") is True and verifier.get("verdict") == "equivalent" and verifier.get("passed") is True:
        return "correct"
    if numeric.get("passed") is True and verifier.get("verdict") in {"race", "out_of_bounds", "inequivalent", "deadlock"}:
        return "incorrect"
    return "unresolved"


def node_key(node):
    return json.dumps(node.to_dict() if hasattr(node, "to_dict") else node, sort_keys=True, separators=(",", ":"))


def shortest(domain, task_id, good, *, screened=False):
    seed = domain.starting_variant(task_id)
    pending, seen = deque([(seed, 0)]), {node_key(seed)}
    screens = {node_key(node): domain.bounds_screen(node) for node in domain.all_variants(task_id)} if screened else {}
    def unsafe(screen):
        return {(e["source_site"], tuple(e.get("instance", [])), e["buffer"], e["access_kind"], e["index"])
                for e in screen["unsafe_accesses"]}
    while pending:
        parent, depth = pending.popleft()
        if node_key(parent) in good:
            return depth
        for child in domain.neighbors(parent):
            key = node_key(child)
            if key in seen:
                continue
            if screened and unsafe(screens[key]) - unsafe(screens[node_key(parent)]):
                continue
            seen.add(key)
            pending.append((child, depth + 1))
    return None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("sm_75", "sm_80", "sm_89"), default="sm_75")
    p.add_argument("--offline-gate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    gate = verify_offline_gate(args.offline_gate)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    sources = [p for folder in ("cakev", "cakev_agent", "cakev_verify", "tools")
               for p in (PROJECT / folder).rglob("*.py")]
    meta = dict(schema_version=1, profile="exec_repair_preflight", domain_version="cakev.exec-repair/v1",
        target=args.target, status="running", started_utc=now(), protocol_sha256=digest(PROJECT / "tools/exec_protocol.md"),
        source_sha256={p.relative_to(PROJECT).as_posix(): digest(p) for p in sorted(sources)},
        offline_gate_sha256=gate["sha256"], nodes=[], seed_checks=[], errors=[])
    path = args.out / "preflight.json"
    def save():
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        from cakev import exec_repair as domain
        from cakev.agent_api import Candidate
        from cakev.contracts import ScheduleParams
        from cakev.experiment import small_contract, real_verifier
        from cakev.pipeline import Pipeline
        from cakev.timing import device_info
        meta["device"] = device_info()
        meta["gpu_profile"] = validate_device(meta["device"], args.target)
        for task_id in domain.TASKS:
            spec = domain.task_spec(task_id)
            folder = args.out / task_id
            folder.mkdir()
            pipeline = Pipeline(small_contract(spec["kernel"]), "A", real_verifier(), target=args.target,
                out_dir=folder / "build", verify_timeout_s=120, time_accepted=False)
            ledger, entries = folder / "candidates.jsonl", []
            with ledger.open("x", encoding="utf-8") as stream:
                for iteration, node in enumerate(domain.all_variants(task_id)):
                    candidate = Candidate(spec["kernel"], ScheduleParams(128, 1), (),
                        rationale="Exhaustive held-out real GPU/Volta preflight; no screening shortcuts", exec_repair=node)
                    try:
                        row = pipeline.evaluate(candidate, iteration).to_dict()
                    except Exception as error:
                        trace = folder / f"evaluation-{iteration:02d}-error.txt"
                        trace.write_text(traceback.format_exc(), encoding="utf-8")
                        row = dict(iteration=iteration, candidate=candidate.to_dict(), candidate_id=candidate.id(args.target),
                            accepted=False, ground_truth_correct=None, stage="evaluation_error", export=None,
                            numeric=None, verifier=None, verifier_gating=False, timing=None, wall_s={},
                            error=repr(error), traceback_path=trace.relative_to(args.out).as_posix())
                        meta["errors"].append(f"{task_id}/{iteration}: {type(error).__name__}")
                    row["feedback"] = None
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    entry = dict(task_id=task_id, workload=spec["kernel"], node=node.to_dict(),
                        candidate_id=row["candidate_id"], record=row,
                        source=dict(ledger_path=ledger.relative_to(args.out).as_posix(), line=iteration + 1, sha256=None))
                    entries.append(entry); meta["nodes"].append(entry)
                    save()
                    print(json.dumps(dict(task_id=task_id, iteration=iteration,
                        numeric=(row.get("numeric") or {}).get("passed"), verdict=(row.get("verifier") or {}).get("verdict"))), flush=True)
            for entry in entries:
                entry["source"]["sha256"] = digest(ledger)
            good = {node_key(e["node"]) for e in entries if outcome(e["record"]) == "correct"}
            seed = next(e["record"] for e in entries if e["node"] == domain.starting_variant(task_id).to_dict())
            distance = shortest(domain, task_id, good, screened=True)
            meta["seed_checks"].append(dict(task_id=task_id, workload=spec["kernel"],
                seed_numeric_pass=(seed.get("numeric") or {}).get("passed"), seed_verdict=(seed.get("verifier") or {}).get("verdict"),
                seed_outcome=outcome(seed), correct_nodes=len(good), shortest_repair_edits=shortest(domain, task_id, good),
                shortest_screened_repair_edits=distance))
            if outcome(seed) != "incorrect" or not good or distance is None or not 1 <= distance <= 4:
                meta["errors"].append(task_id + ": seed must be a real fault with a verified screened-path repair within four edits")
        meta["verdict_counts"] = dict(Counter((e["record"].get("verifier") or {}).get("verdict", "not_run") for e in meta["nodes"]))
        if len(meta["nodes"]) != 48 or any(outcome(e["record"]) == "unresolved" for e in meta["nodes"]):
            meta["errors"].append("Full 48-node preflight contains missing or unresolved real outcomes")
        if meta["errors"]:
            raise RuntimeError("Preflight failed; preserve all outcomes without task replacement: " + "; ".join(meta["errors"]))
        meta.update(status="passed", finished_utc=now())
        save()
        from tools.exec_evidence import load_preflight
        audit = load_preflight(path)
        if not audit["valid"]:
            raise RuntimeError("Independent held-out preflight audit failed: " + "; ".join(audit["errors"]))
    except BaseException:
        meta["status"] = "failed"
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        meta["finished_utc"] = now()
        save()


if __name__ == "__main__":
    main()
