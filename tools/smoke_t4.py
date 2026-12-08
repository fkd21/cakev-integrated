"""Four real single-CTA checks for the explicitly selected T4 development target."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="New output directory; existing attempts are never overwritten")
    parser.add_argument("--target", choices=("sm_75",), default="sm_75")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (args.out / "smoke_source.py").write_bytes(source)
    started = time.monotonic()
    metadata = {
        "study": "T4 development smoke; not the fixed-pool pilot",
        "target": args.target, "development_target": True, "shape": 127,
        "expected_candidates": 4, "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(source).hexdigest(),
    }
    metadata_path = args.out / "smoke.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summaries = []
    try:
        from cakev.agent_api import Candidate, ReplayProposer
        from cakev.contracts import ScheduleParams
        from cakev.experiment import real_verifier, small_contract
        from cakev.pipeline import Pipeline, run_search
        from cakev.timing import device_info
        from cakev_verify.volta import Volta

        device = device_info()
        assert device.get("cuda_available") and device.get("capability") == "7.5", device
        metadata["device"] = device
        volta = Volta.from_env()
        metadata["volta"] = volta.version
        assert volta.runnable, volta.version
        for name in ("f32_add", "f32_mul"):
            folder = args.out / name
            pipeline = Pipeline(
                small_contract(name), "B", real_verifier(), target=args.target,
                out_dir=folder / "build", verify_timeout_s=120,
            )
            candidates = [Candidate(name, ScheduleParams(128, 1), ()),
                          Candidate(name, ScheduleParams(128, 4), ("commute",))]
            log = folder / "candidates.jsonl"
            summary = run_search(pipeline, ReplayProposer(candidates), 2, log)
            summary["study"] = "t4_development_smoke"
            (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            summaries.append(summary)
            rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            assert len(rows) == 2, f"{name}: incomplete candidate log"
            for row in rows:
                assert row["export"]["ok"], row["export"]
                assert row["numeric"] and row["numeric"]["passed"], row["numeric"]
                assert row["verifier"] and row["verifier"]["verdict"] == "equivalent", row["verifier"]
                assert row["accepted"] and row["timing"]["median_us"] > 0, row["timing"]
                evidence = Path(row["verifier"]["log_dir"])
                assert all((evidence / file).is_file() for file in
                           ("job.json", "process.json", "stdout.log", "stderr.log")), evidence
                assert any((child / "process.json").is_file() and
                           (child / "stdout.log").is_file() and
                           (child / "stderr.log").is_file()
                           for child in evidence.glob("volta-*")), evidence
            print(name, "2/2 real equivalent, numerical and timing checks passed", flush=True)
        metadata.update(status="passed", completed_candidates=4)
    except BaseException:
        metadata["status"] = "failed"
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        metadata.update(summaries=summaries, elapsed_s=time.monotonic() - started,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
