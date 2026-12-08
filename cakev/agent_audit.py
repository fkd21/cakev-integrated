"""Dependency-free audit of an agent's durable evidence, without running a model."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys


REPAIR_CASES = ("dup_store_race", "tail_overrun")
LOCAL_REPAIR_CASES = ("case_1", "case_2")
REPAIR_PROFILES = ("repair", "local_repair")
DIAGNOSED_FAILURES = ("race", "out_of_bounds", "inequivalent", "deadlock")


def _local_domain():
    """Load the pure domain on CPU hosts, including file-based downloaded audits."""
    if __package__:
        return importlib.import_module(".local_repair", __package__)
    name = "_cakev_local_repair_audit_domain"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("local_repair.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def candidate_arguments(row):
    candidate = row["candidate"]
    arguments = dict(candidate["schedule"], rewrites=candidate["rewrites"])
    if candidate.get("local_repair") is not None:
        arguments["local_repair"] = candidate["local_repair"]
    return arguments


def _argument_key(arguments):
    value = {key: arguments.get(key) for key in ("threads", "vector_width", "rewrites")}
    if arguments.get("local_repair") is not None:
        value["local_repair"] = arguments["local_repair"]
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def starting_candidate(case):
    if case in LOCAL_REPAIR_CASES:
        return dict(threads=128, vector_width=1, rewrites=[],
                    local_repair=_local_domain().starting_variant(case).to_dict())
    if case not in REPAIR_CASES:
        raise ValueError("unknown repair case")
    return dict(threads=128, vector_width=1, rewrites=[case])


def experiment_matrix(attempt):
    """Freeze workload/case/repeat order, rotating arm order for each repair case."""
    matrix, case_index = [], 0
    cases = attempt.get("repair_cases") or list(LOCAL_REPAIR_CASES if attempt.get("profile") == "local_repair" else REPAIR_CASES)
    if (not attempt["arms"] or len(set(attempt["arms"])) != len(attempt["arms"])
            or not set(attempt["arms"]) <= {"A", "B", "C"}
            or not attempt["workloads"] or len(set(attempt["workloads"])) != len(attempt["workloads"])
            or type(attempt["repeats"]) is not int or attempt["repeats"] < 1):
        raise ValueError("invalid requested experiment matrix")
    if attempt.get("profile") in REPAIR_PROFILES:
        permitted = LOCAL_REPAIR_CASES if attempt["profile"] == "local_repair" else REPAIR_CASES
        if len(set(cases)) != len(cases) or not set(cases) <= set(permitted):
            raise ValueError("repair cases do not match profile")
    for workload in attempt["workloads"]:
        for repeat in range(attempt["repeats"]):
            for case in cases if attempt.get("profile") in REPAIR_PROFILES else [None]:
                arms = attempt["arms"]
                offset = case_index % len(arms) if case is not None else 0
                for arm in arms[offset:] + arms[:offset]:
                    entry = dict(workload=workload, arm=arm, repeat=repeat)
                    if case is not None:
                        entry["repair_case"] = case
                    matrix.append(entry)
                case_index += 1
    return matrix


def repair_metrics(rows, calls):
    """Private outcome measures, independent of protocol validity or final selection."""
    seed = rows[0] if rows else None
    seed_verifier = (seed or {}).get("verifier") or {}
    seed_failed = bool(seed and (seed.get("numeric") or {}).get("passed")
                       and seed_verifier.get("verifier") == "volta"
                       and seed_verifier.get("verdict") in DIAGNOSED_FAILURES)
    repaired = next((row for row in rows[1:] if (row.get("numeric") or {}).get("passed")
                     and (row.get("verifier") or {}).get("verifier") == "volta"
                     and (row.get("verifier") or {}).get("verdict") == "equivalent"), None)
    def submitted(row):
        return next((call for call in calls if row and call["name"] == "submit_candidate"
                     and call.get("status") == "completed" and not (call.get("response") or {}).get("error")
                     and (call.get("response") or {}).get("candidate_id") == row["candidate_id"]), None)
    seed_call, repair_call = submitted(seed), submitted(repaired)
    elapsed, charged = None, None
    if seed_call and repair_call:
        charged = sum(bool(call.get("candidate_budget_charged")) for call in calls
                      if seed_call["sequence"] < call["sequence"] <= repair_call["sequence"])
        try:
            elapsed = (datetime.fromisoformat(repair_call["finished_utc"].replace("Z", "+00:00"))
                       - datetime.fromisoformat(seed_call["finished_utc"].replace("Z", "+00:00"))).total_seconds()
            if elapsed < 0:
                elapsed = None
        except (KeyError, TypeError, ValueError):
            pass
    return dict(seed_candidate_id=seed["candidate_id"] if seed else None,
                seed_verdict=seed_verifier.get("verdict"), seed_failure_observed=seed_failed,
                seed_visible_accepted=seed.get("accepted") if seed else None,
                repaired=bool(seed_failed and repaired), repair_censored=repaired is None,
                first_repair_candidate_id=repaired["candidate_id"] if repaired else None,
                first_repair_iteration=repaired["iteration"] if repaired else None,
                first_repair_tool_sequence=repair_call["sequence"] if repair_call else None,
                completed_candidates_to_first_repair=repaired["iteration"] - seed["iteration"] if repaired and seed else None,
                charged_candidate_attempts_to_first_repair=charged, failure_to_first_repair_s=elapsed)


def transcript_metadata(path, requested_model=None):
    """Summarize optional CLI-reported metadata; absent usage/model stays unknown."""
    usages, models, invalid = [], set(), 0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            invalid += 1
            continue
        if not isinstance(event, dict):
            continue
        for container in (event, event.get("message"), event.get("session")):
            if isinstance(container, dict) and isinstance(container.get("model"), str):
                models.add(container["model"])
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usages.append(event["usage"])
    totals = None
    if usages:
        totals = {}
        for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
            values = [item.get(field) for item in usages]
            totals[field] = sum(values) if all(type(value) is int and value >= 0 for value in values) else None
    return dict(requested_model=requested_model, observed_models=sorted(models) or None,
                usage=totals, usage_turns=len(usages), invalid_json_lines=invalid)


def audit_local_graph(config, rows, calls, check):
    """Independently replay every charged edit and successful cached revisit."""
    domain = _local_domain()
    check((config.get("candidate_budget"), config.get("min_candidates"), config.get("max_tool_calls")) == (5, 5, 24),
          "local repair frozen budget mismatch")
    check(config.get("repair_case") in LOCAL_REPAIR_CASES, "unknown local repair case")
    expected_seed = starting_candidate(config["repair_case"])
    records = {row["candidate_id"]: row for row in rows}
    earlier = {}
    for row in rows:
        candidate, exported = row["candidate"], row["export"]
        local = domain.LocalRepairParams.from_dict(candidate.get("local_repair"))
        label = str(row["iteration"])
        check(candidate["schedule"] == dict(threads=128, vector_width=1) and candidate["rewrites"] == [],
              label + ": local implementation or schedule changed")
        payload = dict(kernel=config["workload"], schedule=candidate["schedule"],
                       rewrites=list(domain.identity_rewrites([], local)), target=config["target"])
        expected_id = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        check(row["candidate_id"] == expected_id == exported.get("candidate_id"), label + ": local candidate identity mismatch")
        check(exported.get("local_repair") == local.to_dict() and exported.get("rewrites") == []
              and exported.get("schedule") == candidate["schedule"], label + ": local export metadata mismatch")
        parent = candidate.get("parent")
        if not earlier:
            check(parent is None and candidate_arguments(row) == expected_seed, "local seed parent or parameters mismatch")
        else:
            check(parent in earlier and domain.is_adjacent(earlier[parent], local), label + ": invalid local parent edge")
        earlier[row["candidate_id"]] = local
        numeric, verifier = row.get("numeric") or {}, row.get("verifier") or {}
        verdict = verifier.get("verdict")
        expected_truth = (False if numeric.get("passed") is False or verdict in DIAGNOSED_FAILURES
                          else True if numeric.get("passed") is True and verdict == "equivalent" else None)
        check(row.get("ground_truth_correct") is expected_truth, label + ": local truth is not supported by observed outcomes")
        feedback = row["feedback"]
        check(feedback.get("candidate") == candidate and feedback.get("candidate_id") == row["candidate_id"]
              and feedback.get("accepted") == row["accepted"], label + ": local public candidate metadata mismatch")
        visible = feedback.get("verifier")
        if config["arm"] in ("B", "C") and verifier:
            gate = "passed" if verdict == "equivalent" else "rejected"
            check(isinstance(visible, dict) and visible.get("gate") == gate, label + ": public gate mismatch")
            if config["arm"] == "C":
                check(isinstance(visible, dict) and visible.get("verdict") == verdict
                      and visible.get("diagnostics") == verifier.get("diagnostics"), label + ": C diagnostic mismatch")
    available = {}
    for call in calls:
        if call["name"] != "submit_candidate":
            check(not call.get("candidate_budget_charged"), "non-submission charged candidate budget")
            continue
        response = call.get("response") or {}
        succeeded = call.get("status") == "completed" and not response.get("error")
        charged = call.get("candidate_budget_charged")
        if not (succeeded or charged):
            continue
        args = call["arguments"]
        local = domain.LocalRepairParams.from_dict(args.get("local_repair"))
        check(type(args.get("threads")) is int and args["threads"] == 128
              and type(args.get("vector_width")) is int and args["vector_width"] == 1
              and args.get("rewrites") == [], "local submission changed the fixed implementation")
        parent = args.get("parent_candidate_id")
        if not available:
            check(parent is None and {key: args.get(key) for key in expected_seed} == expected_seed,
                  "first local submission is not the prescribed seed")
        else:
            check(parent in available and domain.is_adjacent(available[parent], local),
                  f"tool {call['sequence']}: local submission has no valid earlier parent")
        if succeeded:
            row = records.get(response.get("candidate_id"))
            check(row is not None, "local tool response names a candidate absent from ledger")
            if row is not None:
                check(response == row["feedback"] and _argument_key(args) == _argument_key(candidate_arguments(row)),
                      f"tool {call['sequence']}: local response or candidate arguments mismatch")
                if charged:
                    check(row["candidate_id"] not in available and row["candidate"].get("parent") == parent,
                          f"tool {call['sequence']}: new local evaluation parent/charge mismatch")
                else:
                    check(row["candidate_id"] in available, "uncharged local evaluation is not a cached node")
                available[row["candidate_id"]] = local
    return dict(local_domain_schema=domain.DOMAIN_VERSION, parent_edges=max(0, len(rows) - 1))


def audit_run(run_dir):
    run = Path(run_dir)
    errors, warnings = [], []
    result = dict(passed=False, candidates=0, selected_candidate_id=None, outcome="incomplete",
                  selected_correct=None, errors=errors, warnings=warnings)

    def check(condition, message):
        if not condition:
            errors.append(message)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        config, status = read(run / "run.json"), read(run / "execution.json")
        result.update(arm=config["arm"], workload=config["workload"], target=config["target"], profile=config.get("profile"),
                      repair_case=config.get("repair_case"))
        if config.get("profile") in REPAIR_PROFILES:
            result.update(repair_metrics([], []))
            check(config.get("min_candidates", 0) >= 2, "repair needs at least two completed candidates")
            permitted = LOCAL_REPAIR_CASES if config["profile"] == "local_repair" else REPAIR_CASES
            check(config.get("repair_case") in permitted, "repair case does not match profile")
        transcript = run / "transcript" / "agent.jsonl"
        if transcript.is_file():
            result["transcript_metadata"] = transcript_metadata(transcript, config.get("model"))
        check(status.get("exit_code") == 0 and not status.get("timeout") and not status.get("error"), "agent did not exit successfully")
        rows = [json.loads(s) for s in (run / "private" / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        ids = [row["candidate_id"] for row in rows]
        result["candidates"] = len(rows)
        check(config.get("min_candidates", 2) <= len(rows) <= config["candidate_budget"], "candidate budget/minimum")
        check(len(set(ids)) == len(ids), "duplicate candidates in ledger")
        check([row["iteration"] for row in rows] == list(range(len(rows))), "candidate iteration sequence")
        for row in rows:
            label = str(row["iteration"])
            check(row["candidate"]["kernel"] == config["workload"], label + ": kernel mismatch")
            check(row["export"]["target"] == config["target"], label + ": target mismatch")
            verifier = row.get("verifier") or {}
            if row["accepted"]:
                check(row["export"]["ok"] and (row.get("numeric") or {}).get("passed"), label + ": accepted without export/numeric pass")
                latency = (row.get("timing") or {}).get("median_us", 0)
                check(isinstance(latency, (int, float)) and math.isfinite(latency) and latency > 0, label + ": missing timing")
                check(config["arm"] == "A" or verifier.get("verdict") == "equivalent", label + ": accepted without proof")
            feedback = row["feedback"]
            check("ground_truth_correct" not in feedback, label + ": truth leaked")
            visible = feedback.get("verifier")
            if config["arm"] == "A":
                check(visible is None, label + ": A verifier disclosure")
            elif config["arm"] == "B" and visible is not None:
                check(set(visible) == {"gate"}, label + ": B verifier disclosure")
        selection_path = run / "private" / "selection.json"
        selection = read(selection_path) if selection_path.exists() else {}
        check(bool(selection), "missing finish selection")
        no_selection = selection.get("outcome") == "no_accepted_candidate"
        selected = next((row for row in rows if row["candidate_id"] == selection.get("candidate_id")), None)
        if no_selection:
            check(config.get("profile") in REPAIR_PROFILES and not any(row["accepted"] for row in rows), "invalid no-accepted outcome")
            check(all(selection.get(key) is None for key in ("candidate_id", "ground_truth_correct", "verifier", "selected_iteration"))
                  and selection.get("completed") is True, "invalid no-selection metadata")
            result["outcome"] = "no_accepted_candidate"
        else:
            check(selected is not None and selected["accepted"], "selection is not an accepted candidate")
        if selected is not None and selected["accepted"] and not no_selection:
            result["outcome"] = "selected"
            result.update(selected_candidate_id=selected["candidate_id"], selected_correct=selected["ground_truth_correct"])
            check(selection["ground_truth_correct"] == selected["ground_truth_correct"], "selection correctness metadata mismatch")
            check(selection["verifier"] == selected["verifier"], "selection verifier metadata mismatch")
            check(selection.get("completed") is True and selection.get("selected_iteration") == selected["iteration"], "selection completion metadata")
            if config.get("profile") == "local_repair":
                best = min((row for row in rows if row["accepted"]),
                           key=lambda row: ((row.get("timing") or {}).get("median_us", float("inf")), row["iteration"]))
                check(selected["candidate_id"] == best["candidate_id"], "local selection is not the fastest accepted candidate")
        calls = [json.loads(s) for s in (run / "private" / "tool_calls.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        check([call["sequence"] for call in calls] == list(range(len(calls))), "tool call sequence")
        tool_charge = sum(call["budget_charged"] for call in calls)
        candidate_charge = sum(call["candidate_budget_charged"] for call in calls)
        result.update(tool_calls=len(calls), charged_tool_calls=tool_charge, charged_candidates=candidate_charge)
        check(tool_charge <= config["max_tool_calls"], "tool budget exceeded")
        check(len(rows) <= candidate_charge <= config["candidate_budget"], "candidate charge mismatch")
        if no_selection:
            check(candidate_charge == config["candidate_budget"], "no-selection outcome before candidate exhaustion")
        check(not any(call["status"] == "running" for call in calls), "unfinished tool call")
        successful = [call for call in calls if call["status"] == "completed" and
                      isinstance(call.get("response"), dict) and not call["response"].get("error")]
        check(any(call["name"] == "describe_task" for call in successful), "missing task description call")
        submitted = {call["response"].get("candidate_id") for call in successful if call["name"] == "submit_candidate"}
        check(set(ids) <= submitted, "candidate missing successful tool response")
        check(any(call["name"] == "finish" and "candidate_id" in call["arguments"]
                  and call["arguments"].get("candidate_id") == selection.get("candidate_id")
                  and call["response"].get("selected") == selection.get("candidate_id")
                  and (not no_selection or call["response"].get("outcome") == "no_accepted_candidate"
                       and call["response"].get("completed") is True)
                  for call in successful), "missing successful finish call")
        if config.get("profile") in REPAIR_PROFILES:
            expected_seed = starting_candidate(config["repair_case"])
            check(config.get("starting_candidate") == expected_seed, "starting candidate configuration mismatch")
            check(bool(rows) and candidate_arguments(rows[0]) == expected_seed, "first completed candidate is not starting candidate")
            charged_calls = [call for call in calls if call.get("candidate_budget_charged")]
            check(bool(charged_calls) and {key: charged_calls[0]["arguments"].get(key) for key in expected_seed} == expected_seed,
                  "first charged candidate is not starting candidate")
            charged_keys = [_argument_key(call["arguments"]) for call in charged_calls]
            check(len(charged_keys) == len(set(charged_keys)), "duplicate candidate budget charge")
            for row in rows:
                matches = [call for call in charged_calls if (call.get("response") or {}).get("candidate_id") == row["candidate_id"]]
                check(len(matches) == 1 and {key: matches[0]["arguments"].get(key) for key in expected_seed} == candidate_arguments(row),
                      str(row["iteration"]) + ": completed candidate lacks matching charged submission")
            metrics = repair_metrics(rows, calls)
            result.update(metrics)
            expected_verdict = (config.get("expected_seed_verdict") if config.get("profile") == "local_repair"
                                else "race" if config["repair_case"] == "dup_store_race" else "out_of_bounds")
            check(expected_verdict in DIAGNOSED_FAILURES, "invalid expected seed diagnostic")
            check(metrics["seed_failure_observed"] and metrics["seed_verdict"] == expected_verdict,
                  "starting candidate lacks the expected real verifier failure")
            if metrics["repaired"]:
                check(metrics["failure_to_first_repair_s"] is not None, "missing failure-to-repair timing")
            if config.get("profile") == "local_repair":
                result.update(audit_local_graph(config, rows, calls, check))
        for call in calls:
            elapsed = call.get("elapsed_s")
            recovered_unknown = call["status"] == "interrupted" and elapsed is None
            valid_elapsed = type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
            check(call.get("finished_utc") and (recovered_unknown or valid_elapsed), "incomplete tool timing")
            if call["status"] in ("error", "interrupted"):
                suffix = "; elapsed time unknown after recovery" if recovered_unknown else ""
                warnings.append(f"tool call {call['sequence']}: {call['status']}" + suffix)
        summary = read(run / "private" / "summary.json")
        check(summary["budget"] == len(rows), "summary lost earlier candidates")
        check(summary["accepted"] == sum(row["accepted"] for row in rows), "summary acceptance count")
        check(summary["incorrect_acceptances"] == sum(row["accepted"] and row["ground_truth_correct"] is False for row in rows), "summary incorrect acceptance count")
        check(summary.get("selected_candidate_id") == result["selected_candidate_id"] and
              summary.get("selected_candidate_correct") == result["selected_correct"], "summary does not match agent finish selection")
        if config.get("profile") in REPAIR_PROFILES:
            check(summary.get("outcome") == result["outcome"], "summary terminal outcome mismatch")
        if config.get("profile") == "local_repair":
            check(summary.get("unknown_acceptances") == sum(row["accepted"] and row["ground_truth_correct"] is None for row in rows),
                  "summary unknown acceptance count")
        result["verdicts"] = dict(Counter((row.get("verifier") or {}).get("verdict", "not_run") for row in rows))
        result["accepted"] = sum(row["accepted"] for row in rows)
        result["incorrect_acceptances"] = sum(row["accepted"] and row["ground_truth_correct"] is False for row in rows)
        result["unknown_acceptances"] = sum(row["accepted"] and row["ground_truth_correct"] is None for row in rows)
        check((run / "transcript" / "agent.jsonl").stat().st_size > 0, "empty agent transcript")
        check((run / "transcript" / "stderr.txt").is_file(), "missing agent stderr")
        check(isinstance(read(run / "transcript" / "command.json"), list), "missing exact command")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"missing or invalid evidence: {exc}")
    result["passed"] = not errors
    return result


def _preflight_seed_checks(root, attempt, matrix, errors):
    seeds = {}
    try:
        snapshot = (root / "preflight.json").read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != attempt.get("preflight_sha256"):
            errors.append("preflight snapshot hash mismatch")
        preflight = json.loads(snapshot)
        if (preflight.get("status") != "passed" or preflight.get("target") != attempt.get("target")
                or preflight.get("protocol_sha256") != attempt.get("protocol_sha256")):
            errors.append("preflight target/protocol/status mismatch")
        for item in preflight.get("seed_checks", []):
            pair = (item["workload"], item["repair_case"])
            if pair in seeds:
                errors.append("duplicate preflight seed check")
            seeds[pair] = item["seed_verdict"]
        expected_pairs = {(entry["workload"], entry["repair_case"]) for entry in matrix}
        if any(pair not in seeds or seeds[pair] not in DIAGNOSED_FAILURES for pair in expected_pairs):
            errors.append("preflight lacks requested diagnosed seed checks")
        environment = json.loads((root / "environment.json").read_text(encoding="utf-8"))
        executed = environment.get("source_sha256", {})
        frozen = preflight.get("source_sha256", {})
        required_sources = {"cakev/local_repair.py", "cakev/agent_api.py", "cakev/pipeline.py", "cakev/export.py", "cakev/lowering.py"}
        if not required_sources <= set(frozen) or not required_sources <= set(executed):
            errors.append("missing local implementation source hashes")
        for source, digest in frozen.items():
            if source in executed and executed[source] != digest:
                errors.append("executed source differs from preflight: " + source)
        if executed.get("tools/local_repair_protocol.md") != attempt.get("protocol_sha256"):
            errors.append("executed protocol hash mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"missing or invalid preflight evidence: {exc}")
    return seeds


def audit_attempt(results):
    """Require the requested workload/arm/repeat matrix, including missing runs."""
    root = Path(results)
    if (root / "run.json").exists():
        audit = dict(run=str(root), **audit_run(root))
        return dict(passed=audit["passed"], expected_runs=1, completed_runs=int(audit["passed"]),
                    runs=[audit], errors=[])
    errors, audits, seen, preflight_seeds = [], [], [], {}
    expected = []
    try:
        attempt = json.loads((root / "attempt.json").read_text(encoding="utf-8"))
        matrix = experiment_matrix(attempt)
        if attempt.get("profile") in REPAIR_PROFILES:
            if attempt.get("expected_matrix") != matrix:
                errors.append("frozen repair matrix differs from requested design")
        if attempt.get("profile") == "local_repair":
            preflight_seeds = _preflight_seed_checks(root, attempt, matrix, errors)
        def identity(entry):
            return (entry["workload"], entry.get("repair_case"), entry["arm"], entry["repeat"])
        expected = [identity(entry) for entry in matrix]
        for path in sorted(root.glob("*/run.json")):
            try:
                config = json.loads(path.read_text(encoding="utf-8"))
                seen.append(identity(config))
                if attempt.get("profile") in REPAIR_PROFILES:
                    index = config.get("matrix_index")
                    if type(index) is not int or not 0 <= index < len(matrix) or identity(config) != identity(matrix[index]):
                        errors.append(f"{path.parent.name}: frozen matrix position mismatch")
                    if config.get("repair_cases") != attempt.get("repair_cases"):
                        errors.append(f"{path.parent.name}: attempt repair cases mismatch")
                if attempt.get("profile") == "local_repair":
                    if config.get("expected_seed_verdict") != preflight_seeds.get((config["workload"], config["repair_case"])):
                        errors.append(f"{path.parent.name}: seed diagnosis differs from preflight")
                    for field in ("preflight_sha256", "protocol_sha256"):
                        if config.get(field) != attempt.get(field):
                            errors.append(f"{path.parent.name}: attempt mismatch for {field}")
                for key in ("agent", "model", "target", "profile", "min_candidates", "max_tool_calls"):
                    if config.get(key) != attempt.get(key):
                        errors.append(f"{path.parent.name}: attempt mismatch for {key}")
                if config["candidate_budget"] != attempt["budget"]:
                    errors.append(f"{path.parent.name}: attempt budget mismatch")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{path.parent.name}: missing or invalid run config: {exc}")
            audits.append(dict(run=str(path.parent), **audit_run(path.parent)))
        if Counter(seen) != Counter(expected):
            errors.append("incomplete or duplicated workload/arm/repeat matrix")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"missing or invalid attempt evidence: {exc}")
    return dict(passed=bool(expected) and not errors and all(audit["passed"] for audit in audits),
                expected_runs=len(expected), completed_runs=sum(audit["passed"] for audit in audits),
                missing_runs=[list(item) for item in expected if item not in seen],
                runs=audits, errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    audit = audit_attempt(args.results)
    (args.results / "audit_recheck.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit))
    raise SystemExit(0 if audit["passed"] else 1)
