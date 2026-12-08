"""Audit one real fixed-pool pilot from its saved records, without rerunning kernels."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def audit(root):
    errors, warnings, arms, streams, decisions = [], [], {}, {}, {}

    def check(ok, message):
        if not ok:
            errors.append(message)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    expected = {(t, w, r) for t in (128, 256, 512) for w in (1, 2, 4)
                for r in ((), ("commute",), ("wrong_operand",), ("value_trap",),
                          ("tail_drop",), ("tail_overrun",), ("dup_store_race",))}
    total, totals = 0, Counter()
    try:
        env, overall = read(root / "env.json"), read(root / "summary.json")
        check(env["shape"] == 127 and env["cuda_available"], "environment/shape")
        check(env.get("development_target") == (env["target"] in ("sm_75", "sm_86")), "development target metadata")
        check(len(overall) == 6, "root summary count")
    except Exception as exc:
        errors.append(f"root metadata: {exc}")
        env, overall = {}, []
    for kernel in ("f32_add", "f32_mul"):
        for arm in "ABC":
            name = f"{kernel}-{arm}-seed0"
            folder = root / name
            try:
                rows = [json.loads(s) for s in (folder / "candidates.jsonl").read_text().splitlines() if s.strip()]
                summary = read(folder / "summary.json")
                total += len(rows)
                keys = [(r["candidate"]["schedule"]["threads"], r["candidate"]["schedule"]["vector_width"],
                         tuple(r["candidate"]["rewrites"])) for r in rows]
                check(len(rows) == 63 and set(keys) == expected, name + ": candidate pool")
                check([r["iteration"] for r in rows] == list(range(63)), name + ": iterations")
                streams[name] = [r["candidate"] for r in rows]
                counts, accepted, outcomes = Counter(), [], []
                for row, key in zip(rows, keys):
                    label = name + ":" + str(row["iteration"])
                    correct = key[2] in ((), ("commute",))
                    numeric, verifier = row.get("numeric") or {}, row.get("verifier") or {}
                    verdict = verifier.get("verdict", "not_run")
                    counts[verdict] += 1
                    check(row["ground_truth_correct"] == correct, label + ": truth label")
                    check(row["candidate"]["kernel"] == kernel and row["export"]["target"] == env.get("target"), label + ": provenance")
                    check(row["export"]["ok"] and not numeric.get("error"), label + ": export/launch failure")
                    check(verdict not in ("error", "timeout", "unknown"), label + ": " + verdict)
                    passed = bool(numeric.get("passed"))
                    check(not passed or bool(verifier), label + ": missing verifier")
                    check(not correct or (passed and verdict == "equivalent"), label + ": correct candidate failed")
                    check(correct or verdict != "equivalent", label + ": incorrect candidate proved equivalent")
                    check(row["accepted"] == (passed and (arm == "A" or verdict == "equivalent")), label + ": gate decision")
                    if verifier:
                        check(row["verifier_gating"] == (arm != "A"), label + ": gate mode")
                        check(verifier["verifier"] in ("volta", "ptx-census"), label + ": verifier identity")
                    if verdict == "unsupported" and key[2] != ("value_trap",):
                        warnings.append(label + ": unsupported " + str(key[2]))
                    if verifier.get("verifier") == "volta":
                        evidence = folder / "build" / "export" / kernel / row["candidate_id"] / "verification" / Path(verifier["log_dir"]).name
                        job = read(evidence / "job.json")
                        check(job["candidate_id"] == row["candidate_id"] and job["candidate_rewrites"] == list(key[2]), label + ": verifier job")
                        check(job["annotations"]["grid_dim"] == [1, 1, 1], label + ": CTA coverage")
                        check(job["annotations"]["block_dim"] == [key[0], 1, 1] and all(p["shape"] == [127] for p in job["annotations"]["ptx_parameters"]), label + ": verification dimensions")
                        output = [s for s in (evidence / "stdout.log").read_text().splitlines() if s.strip()]
                        check(json.loads(output[-1])["verdict"] == verdict, label + ": raw adapter verdict")
                        children = list(evidence.glob("volta-*"))
                        check(len(children) == 1, label + ": Volta evidence count")
                        for directory in [evidence] + children:
                            meta = read(directory / "process.json")
                            check(meta["state"] == "finished" and not meta["timed_out"] and not meta["error"] and isinstance(meta["returncode"], int) and meta["returncode"] >= 0, label + ": process failure")
                            check(all((directory / f).is_file() for f in ("stdout.log", "stderr.log")) and bool(meta["command"]), label + ": raw evidence")
                    if row["accepted"]:
                        latency = row["timing"]["median_us"]
                        check(math.isfinite(latency) and latency > 0, label + ": timing")
                        accepted.append(row)
                    outcomes.append((row["accepted"], verdict))
                decisions[name] = outcomes
                wrong = sum(not r["ground_truth_correct"] for r in accepted)
                selected = min(accepted, key=lambda r: r["timing"]["median_us"]) if accepted else None
                check(summary in overall and summary["budget"] == len(rows) and summary["accepted"] == len(accepted) and summary["incorrect_acceptances"] == wrong, name + ": summary counts")
                check((summary["kernel"], summary["config"], summary["seed"], summary["target"], summary["shape"], summary["study"]) == (kernel, arm, 0, env.get("target"), 127, "fixed_pool"), name + ": summary identity")
                check(summary["stage_counts"] == dict(Counter(r["stage"] for r in rows)), name + ": summary stages")
                check(selected is not None and summary["selected_candidate_id"] == selected["candidate_id"] and summary["selected_candidate_correct"] == selected["ground_truth_correct"], name + ": selection")
                if (len(accepted), wrong) != ((45, 27) if arm == "A" else (18, 0)):
                    warnings.append(name + ": counts differ from catalog prediction")
                totals.update(counts)
                arms[name] = dict(candidates=len(rows), accepted=len(accepted), wrong_accepted=wrong,
                                  verdicts=dict(counts), selected=summary["selected_candidate_id"],
                                  selected_correct=summary["selected_candidate_correct"])
            except Exception as exc:
                errors.append(name + ": " + repr(exc))
        check(streams.get(f"{kernel}-A-seed0") == streams.get(f"{kernel}-B-seed0") == streams.get(f"{kernel}-C-seed0"), kernel + ": unpaired streams")
        if decisions.get(f"{kernel}-B-seed0") != decisions.get(f"{kernel}-C-seed0"):
            warnings.append(kernel + ": B/C outcomes differ; inspect diagnostics")
    return dict(passed=not errors, target=env.get("target"), development_target=env.get("development_target"), candidates=total, verdicts=dict(totals), arms=arms,
                errors=errors, warnings=warnings,
                interpretation="Correctness labels describe injected mutations; unsupported is not a detected bug. One fixed-pool repeat does not measure adaptive agent learning.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Audit JSON path; default: RESULTS/audit.json")
    args = parser.parse_args()
    source = Path(__file__).read_bytes()
    (args.results / "audit_source.py").write_bytes(source)
    result = audit(args.results)
    result["audit_source_sha256"] = hashlib.sha256(source).hexdigest()
    output = args.out or args.results / "audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    compact = {**result, "errors": result["errors"][:20], "warnings": result["warnings"][:20],
               "error_count": len(result["errors"]), "warning_count": len(result["warnings"])}
    print(json.dumps(compact, separators=(",", ":")))
    sys.exit(0 if result["passed"] else 1)
