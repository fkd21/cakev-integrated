"""Evaluate the complete 96-node diverse task domain on the real T4."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.diverse_evidence import (DOMAIN_VERSION, TASKS, all_nodes, bounds_screen,
    digest, load_preflight, node_key, outcome, seed_node, shortest_repair)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("sm_75",), default="sm_75")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parents[1]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    sources = [path for folder in ("cakev", "cakev_agent", "cakev_verify", "tools")
               for path in (project / folder).rglob("*.py")]
    meta = dict(schema_version=1, profile="diverse_repair_preflight", domain_version=DOMAIN_VERSION,
                target=args.target, status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                protocol_sha256=digest(project / "tools/diverse_protocol.md"),
                source_sha256={path.relative_to(project).as_posix(): digest(path) for path in sorted(sources)},
                nodes=[], seed_checks=[])
    path = args.out / "preflight.json"
    def save():
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        from cakev.agent_api import Candidate
        from cakev.contracts import ScheduleParams
        from cakev.experiment import small_contract, real_verifier
        from cakev.diverse_repair import DiverseRepairParams
        from cakev.pipeline import Pipeline
        from cakev.timing import device_info
        device = device_info()
        if not device.get("cuda_available") or device.get("capability") != "7.5":
            raise RuntimeError("The diverse study requires actual T4 capability 7.5: " + repr(device))
        meta["device"] = device
        for task_id, task in TASKS.items():
            folder = args.out / task_id
            folder.mkdir()
            pipeline = Pipeline(small_contract(task["workload"]), "A", real_verifier(), target=args.target,
                                out_dir=folder / "build", verify_timeout_s=120, time_accepted=False)
            ledger, entries = folder / "candidates.jsonl", []
            with ledger.open("x", encoding="utf-8") as stream:
                for iteration, node in enumerate(all_nodes(task_id)):
                    candidate = Candidate(task["workload"], ScheduleParams(128, 1), (),
                        rationale="Exhaustive diverse-domain real-GPU preflight; no model or screening shortcut",
                        diverse_repair=DiverseRepairParams.from_dict(node))
                    row = pipeline.evaluate(candidate, iteration).to_dict()
                    row["feedback"] = None
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    entry = dict(task_id=task_id, workload=task["workload"], node=node,
                        candidate_id=row["candidate_id"], record=row,
                        source=dict(ledger_path=ledger.relative_to(args.out).as_posix(), line=iteration + 1, sha256=None))
                    entries.append(entry)
                    meta["nodes"].append(entry)
                    save()
                    print(json.dumps(dict(task_id=task_id, iteration=iteration, node=node,
                        numeric=(row.get("numeric") or {}).get("passed"),
                        verdict=(row.get("verifier") or {}).get("verdict"))), flush=True)
            for entry in entries:
                entry["source"]["sha256"] = digest(ledger)
            good = {node_key(entry["node"]) for entry in entries if outcome(entry["record"]) == "correct"}
            seed = next(entry["record"] for entry in entries if entry["node"] == seed_node(task_id))
            meta["seed_checks"].append(dict(task_id=task_id, workload=task["workload"],
                seed_numeric_pass=(seed.get("numeric") or {}).get("passed"),
                seed_verdict=(seed.get("verifier") or {}).get("verdict"),
                seed_outcome=outcome(seed), correct_nodes=len(good),
                shortest_repair_edits=shortest_repair(task_id, good),
                shortest_screened_repair_edits=shortest_repair(task_id, good, bounds_screen)))
        meta["verdict_counts"] = dict(Counter((entry["record"].get("verifier") or {}).get("verdict", "not_run") for entry in meta["nodes"]))
        meta["status"] = "passed"
        save()
        audited = load_preflight(path)
        if not audited["valid"]:
            raise RuntimeError("Independent diverse preflight audit failed:\n" + "\n".join(audited["errors"]))
    except BaseException:
        meta["status"] = "failed"
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
