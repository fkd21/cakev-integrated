"""Evaluate all 128 hard-domain nodes on the real T4 before model sessions."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.loop_repair_evidence import (DOMAIN_VERSION, SEEDS, WORKLOADS, all_nodes,
    load_preflight, node_key, outcome, shortest_repair)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("sm_75",), default="sm_75")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    sources = [p for folder in ("cakev", "cakev_agent", "cakev_verify", "tools") for p in (root / folder).rglob("*.py")]
    protocol = root / "tools/loop_repair_protocol.md"
    meta = dict(schema_version=1, profile="loop_repair_preflight", domain_version=DOMAIN_VERSION,
                target=args.target, status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                source_sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
                nodes=[], seed_checks=[])
    path = args.out / "preflight.json"
    def save():
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        from cakev.agent_api import Candidate
        from cakev.contracts import ScheduleParams
        from cakev.experiment import small_contract, real_verifier
        from cakev.hard_repair import HardRepairParams
        from cakev.pipeline import Pipeline
        from cakev.timing import device_info
        device = device_info()
        if not device.get("cuda_available") or device.get("capability") != "7.5":
            raise RuntimeError("Frozen loop study requires actual T4 capability 7.5: " + repr(device))
        meta["device"] = device
        for workload in WORKLOADS:
            folder = args.out / workload
            folder.mkdir()
            pipeline = Pipeline(small_contract(workload), "A", real_verifier(), target=args.target,
                                out_dir=folder / "build", verify_timeout_s=120)
            ledger, entries = folder / "candidates.jsonl", []
            with ledger.open("x", encoding="utf-8") as stream:
                for iteration, node in enumerate(all_nodes()):
                    candidate = Candidate(workload, ScheduleParams(128, 1), (), rationale="Exhaustive hard-domain GPU preflight; no model",
                                          hard_repair=HardRepairParams.from_dict(node))
                    row = pipeline.evaluate(candidate, iteration).to_dict()
                    row["feedback"] = None
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    entry = dict(workload=workload, node=node, candidate_id=row["candidate_id"], record=row,
                                 source=dict(ledger_path=ledger.relative_to(args.out).as_posix(), line=iteration + 1, sha256=None))
                    entries.append(entry)
                    meta["nodes"].append(entry)
                    save()
                    print(json.dumps(dict(workload=workload, iteration=iteration, node=node,
                          numeric=(row.get("numeric") or {}).get("passed"), verdict=(row.get("verifier") or {}).get("verdict"))), flush=True)
            ledger_hash = hashlib.sha256(ledger.read_bytes()).hexdigest()
            for entry in entries:
                entry["source"]["sha256"] = ledger_hash
            good = {node_key(entry["node"]) for entry in entries if outcome(entry["record"]) == "correct"}
            for case, seed in SEEDS.items():
                row = next(entry["record"] for entry in entries if entry["node"] == seed)
                meta["seed_checks"].append(dict(workload=workload, repair_case=case,
                    seed_verdict=(row.get("verifier") or {}).get("verdict"), shortest_repair_edits=shortest_repair(all_nodes(), seed, good)))
        meta["verdict_counts"] = dict(Counter((entry["record"].get("verifier") or {}).get("verdict", "not_run") for entry in meta["nodes"]))
        meta["status"] = "passed"
        save()
        independent = load_preflight(path)
        if not independent["valid"]:
            raise RuntimeError("Independent hard-domain preflight audit failed:\n" + "\n".join(independent["errors"]))
    except BaseException:
        meta["status"] = "failed"
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
