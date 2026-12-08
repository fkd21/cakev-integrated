from __future__ import annotations

import argparse
import json
from pathlib import Path


def token_usage(run_dir: Path) -> dict[str, int]:
    agent = json.loads((run_dir / "run.json").read_text())["agent"]
    path = run_dir / "transcript" / "agent.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")] if path.exists() else []
    # Codex reports usage once per turn; Claude Code repeats usage on every message and gives
    # the session total only in its final result event.
    kind = {"codex": "turn.completed", "claude": "result"}[agent]
    totals: dict[str, int] = {}
    for event in events:
        if event.get("type") == kind:
            for field, value in event.get("usage", {}).items():
                if isinstance(value, int):
                    totals[field] = totals.get(field, 0) + value
    return totals


def best_so_far(records: list[dict]) -> list[float | None]:
    # Best speedup over the reference among accepted candidates within the first i submissions.
    curve: list[float | None] = []
    best = None
    for record in records:
        speedup = record["stages"]["numeric"]["metrics"].get("speedup_vs_reference")
        if record["accepted"] and speedup is not None:
            best = speedup if best is None else max(best, speedup)
        curve.append(best)
    return curve


REPAIR_WINDOW = 3


def repairs(records: list[dict], verified: list[dict]) -> tuple[int, int]:
    # A failure counts as repaired when a verified candidate follows within REPAIR_WINDOW
    # submissions. Ground truth is used in every arm, so arm A gives the chance rate.
    verified_indices = {record["index"] for record in verified}
    failures = [record["index"] for record in records if record["stages"]["equivalence"]["status"] == "failed"]
    repaired = sum(
        any(index + step in verified_indices for step in range(1, REPAIR_WINDOW + 1)) for index in failures
    )
    return len(failures), repaired


def compute(run_dir: Path) -> dict:
    path = run_dir / "private" / "candidates.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
    # Verified means every stage, including equivalence, passed. It ignores the arm and serves as
    # the ground truth for correctness.
    verified = [
        record
        for record in records
        if all(stage["status"] == "passed" for stage in record["stages"].values())
    ]
    accepted = [record for record in records if record["accepted"]]
    equivalence = [record["stages"]["equivalence"] for record in records]
    latencies = [
        record["stages"]["numeric"]["metrics"]["latency_us"]
        for record in verified
        if "latency_us" in record["stages"]["numeric"]["metrics"]
    ]
    failures, repaired = repairs(records, verified)
    return {
        "candidates": len(records),
        "accepted": len(accepted),
        "verified": len(verified),
        "verified_fraction": len(verified) / len(records) if records else 0.0,
        "incorrect_acceptances": sum(
            record["stages"]["equivalence"]["status"] == "failed" for record in accepted
        ),
        "unproved_acceptances": sum(
            record["stages"]["equivalence"]["status"] not in ("passed", "failed") for record in accepted
        ),
        "equivalence_failures": failures,
        "repaired_failures": repaired,
        "repair_rate": repaired / failures if failures else None,
        # Kept apart from failures: the checker gave no verdict, which is not evidence of a bug.
        "no_verdict_candidates": sum(stage["status"] in ("unproved", "error") for stage in equivalence),
        "iterations_to_first_verified":verified[0]["index"] if verified else None,
        "verification_seconds": sum(stage["seconds"] for stage in equivalence),
        "best_verified_latency_us": min(latencies) if latencies else None,
        "best_accepted_speedup_by_candidate": best_so_far(records),
        "tokens": token_usage(run_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(compute(parser.parse_args().run_dir), indent=2))


if __name__ == "__main__":
    main()
