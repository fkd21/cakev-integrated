"""Evidence integrity, full-budget accounting, and feedback-blind random replay."""
from copy import deepcopy
import json
from pathlib import Path
import random

import pytest

from tools import local_repair_evidence as evidence
from tools import replay_local_random as replay
from tools import summarize_local_repair_results as report


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def raw_row(root, kernel, node, verdict=None):
    cid = str(evidence.WORKLOADS.index(kernel)) + str(node["cut"] - 63) + str(node["offset"] - 63) + str(node["guard"] == "le")[0]
    verdict = verdict or ("equivalent" if node["cut"] == node["offset"] and node["guard"] == "lt" else
                          "out_of_bounds" if node["guard"] == "le" else "race")
    # Keep synthetic paths short enough for Windows' default temporary root.
    directory = root / "v" / ("a" + cid)
    command = ["volta", "compare", "reference.ptx", "candidate.ptx"]
    status = "EQUIVALENT" if verdict == "equivalent" else "UNSUPPORTED" if verdict == "unsupported" else "FAILURE"
    raw = {"verdict": verdict, "diagnostics": [], "details": {"status": status, "command": command}}
    save(directory / "process.json", {"state": "finished", "timed_out": False, "error": None,
                                     "returncode": 0, "command": ["python", "adapter"]})
    save(directory / "job.json", {"candidate_id": cid})
    (directory / "stdout.log").write_text(json.dumps(raw), encoding="utf-8")
    (directory / "stderr.log").write_text("", encoding="utf-8")
    child = directory / "volta-test"
    save(child / "process.json", {"state": "finished", "timed_out": False, "error": None,
                                  "returncode": 0 if verdict == "equivalent" else 1, "command": command})
    (child / "stdout.log").write_text("EQUIVALENT\n" if verdict == "equivalent" else "", encoding="utf-8")
    (child / "stderr.log").write_text({"race": "data race", "out_of_bounds": "out-of-bounds", "unsupported": "unsupported"}.get(verdict, ""), encoding="utf-8")
    return {"candidate_id": cid, "candidate": {"kernel": kernel, "schedule": {"threads": 128, "vector_width": 1},
                                                "rewrites": [], "local_repair": dict(node), "parent": None},
            "numeric": {"passed": True, "checked": 127}, "export": {"ok": True, "target": "sm_75"},
            "verifier": {"verdict": verdict, "passed": verdict == "equivalent", "verifier": "volta",
                         "log_dir": str(directory), "diagnostics": []},
            "timing": {"median_us": 2.0 if verdict == "equivalent" else 1.0},
            "ground_truth_correct": "deliberately ignored"}


def preflight_fixture(root, unknown=False):
    rows = [raw_row(root, kernel, node,
                    "unsupported" if unknown and kernel == "f32_add" and node == {"cut": 63, "offset": 65, "guard": "le"} else None)
            for kernel in evidence.WORKLOADS for node in evidence.all_nodes()]
    ledger = root / "nodes.jsonl"
    lines(ledger, rows)
    data = {"schema_version": 1, "profile": "local_repair_preflight", "target": "sm_75",
            "protocol_sha256": "a" * 64, "source_sha256": {"local_repair.py": "b" * 64},
            "nodes": [{"workload": row["candidate"]["kernel"], "node": row["candidate"]["local_repair"],
                       "candidate_id": row["candidate_id"], "record": row,
                       "source": {"ledger_path": "nodes.jsonl", "line": i + 1, "sha256": evidence.digest(ledger)}}
                      for i, row in enumerate(rows)]}
    path = root / "preflight.json"
    save(path, data)
    return path


def run_fixture(root, table, cell=None, *, repair=True, finish=True, usage=True, count=5,
                selected_iteration=None):
    cell = cell or report.expected_cells("sm_75")[0]
    cfg = dict(cell, agent="codex", model="gpt-6-luna", profile="local_repair", target="sm_75",
               candidate_budget=5, min_candidates=5, max_tool_calls=24, timeout_s=900,
               preflight_sha256=table["sha256"], protocol_sha256=table["data"]["protocol_sha256"],
               starting_candidate={"local_repair": evidence.SEEDS[cell["repair_case"]]})
    case, arm = cfg["repair_case"], cfg["arm"]
    save(root / "run.json", cfg)
    save(root / "execution.json", {"state": "finished", "exit_code": 0, "timeout": False, "error": None, "wall_s": 40.0})
    save(root / "transcript/command.json", ["codex", "exec", "--model", "gpt-6-luna"])
    (root / "transcript/stderr.txt").write_text("", encoding="utf-8")
    if repair and case == "case_1":
        params = [(65, 64, "lt"), (64, 64, "lt"), (64, 65, "lt"), (63, 65, "lt"), (63, 63, "lt")]
    elif repair:
        params = [(65, 64, "le"), (65, 64, "lt"), (64, 64, "lt"), (64, 65, "lt"), (64, 65, "le")]
    elif case == "case_1":
        params = [(65, 64, "lt"), (65, 63, "lt"), (65, 63, "le"), (64, 63, "le"), (64, 63, "lt")]
    else:
        params = [(65, 64, "le"), (65, 63, "le"), (65, 63, "lt"), (64, 63, "lt"), (64, 63, "le")]
    rows, calls, events = [], [], [{"type": "thread.started", "thread_id": "test"}]

    def call(name, args, response, charge=False):
        seq = len(calls)
        calls.append({"sequence": seq, "name": name, "arguments": args, "response": deepcopy(response), "status": "completed",
                      "started_utc": f"2026-12-05T00:00:{2*seq:02d}+00:00", "finished_utc": f"2026-12-05T00:00:{2*seq+1:02d}+00:00",
                      "elapsed_s": 1, "budget_charged": True, "candidate_budget_charged": charge})
        events.append({"type": "item.completed", "item": {"id": str(seq), "type": "mcp_tool_call", "server": "cakev",
                       "tool": name, "arguments": args, "result": {"content": [{"type": "text", "text": json.dumps(response)}]}}})

    call("describe_task", {}, {})
    for iteration, values in enumerate(params[:count]):
        node = dict(zip(evidence.PARAMETERS, values))
        row = raw_row(root, cfg["workload"], node)
        row["iteration"] = iteration
        row["candidate"]["parent"] = rows[-1]["candidate_id"] if rows else None
        row["accepted"] = evidence.admitted(row, arm)
        visible = None if arm == "A" else {"gate": "passed" if row["accepted"] else "rejected"}
        if arm == "C":
            visible.update(verdict=row["verifier"]["verdict"], diagnostics=[])
        row["feedback"] = {"candidate_id": row["candidate_id"], "iteration": iteration, "candidate": row["candidate"],
                           "accepted": row["accepted"], "numeric": row["numeric"], "verifier": visible}
        rows.append(row)
        call("submit_candidate", node, row["feedback"], True)
    if finish:
        selected = min((row for row in rows if row["accepted"]),
                       key=lambda row: (row["timing"]["median_us"], row["iteration"]), default=None)
        if selected_iteration is not None:
            selected = rows[selected_iteration]
        selection = {"candidate_id": selected["candidate_id"] if selected else None, "completed": True,
                     "selected_iteration": selected["iteration"] if selected else None,
                     "verifier": selected["verifier"] if selected else None,
                     "outcome": "selected" if selected else "no_accepted_candidate"}
        save(root / "private/selection.json", selection)
        call("finish", {"candidate_id": selection["candidate_id"]}, {"selected": selection["candidate_id"], "completed": True})
    if usage:
        events.append({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20}})
    lines(root / "private/candidates.jsonl", rows)
    lines(root / "private/tool_calls.jsonl", calls)
    lines(root / "transcript/agent.jsonl", events)
    return cfg, rows, calls


@pytest.fixture
def table(tmp_path):
    return evidence.load_preflight(preflight_fixture(tmp_path / "preflight"))


def test_real_preflight_validates_36_source_records_and_raw_streams(table):
    assert table["valid"], table["errors"]
    assert len(table["nodes"]) == 36
    assert len(table["evidence"].files) > 36


@pytest.mark.parametrize("mutation", ["missing", "oracle", "source_hash", "raw_output", "missing_timing"])
def test_preflight_rejects_incomplete_or_fabricated_evidence(tmp_path, mutation):
    path = preflight_fixture(tmp_path)
    data = json.loads(path.read_text())
    entry = data["nodes"][0]
    if mutation == "missing":
        data["nodes"].pop()
    elif mutation == "oracle":
        entry["record"]["verifier"]["verifier"] = "oracle"
    elif mutation == "source_hash":
        entry["source"]["sha256"] = "0" * 64
    elif mutation == "missing_timing":
        entry["record"]["timing"] = None
    else:
        directory = Path(entry["record"]["verifier"]["log_dir"])
        (directory / "volta-test/stdout.log").write_text("not a proof\n")
    save(path, data)
    assert not evidence.load_preflight(path)["valid"]


def test_unsupported_remains_unknown_and_is_not_formal_failure(tmp_path):
    table = evidence.load_preflight(preflight_fixture(tmp_path, unknown=True))
    assert table["valid"], table["errors"]
    row = table["nodes"][("f32_add", (63, 65, "le"))]["record"]
    assert evidence.outcome(row) == "unknown"
    assert evidence.admitted(row, "R-A") and not evidence.admitted(row, "R-V")


def test_five_candidates_repair_and_finish_are_recomputed(tmp_path, table):
    cell = dict(report.expected_cells("sm_75")[0], arm="B")
    cfg, rows, calls = run_fixture(tmp_path / "run", table, cell)
    save(tmp_path / "run/private/summary.json", {"selected_candidate_correct": False})
    item = report.analyze_run(tmp_path / "run", cfg, table)
    assert item["protocol_complete"], item["errors"]
    assert item["repair"]["post_seed_charged_candidates"] == 1
    assert item["repair"]["seed_feedback_to_repair_feedback_s"] == 2
    assert item["final_selection"]["correctness"] == "correct"
    assert item["transcript"]["observed_models"] is None


@pytest.mark.parametrize("arm,selected_iteration", [("A", 1), ("B", 4)])
def test_selection_rejects_slower_admitted_candidate_and_late_tie(tmp_path, table, arm, selected_iteration):
    cell = dict(report.expected_cells("sm_75")[0], arm=arm)
    cfg, _, _ = run_fixture(tmp_path / "run", table, cell, selected_iteration=selected_iteration)
    item = report.analyze_run(tmp_path / "run", cfg, table)
    assert not item["protocol_complete"]
    assert "final selection violates minimum median latency/earliest evaluation rule" in item["errors"]


def test_C_diagnostics_must_match_raw_private_result_even_when_transcript_agrees(tmp_path, table):
    root = tmp_path / "run"
    cell = dict(report.expected_cells("sm_75")[0], arm="C")
    cfg, rows, calls = run_fixture(root, table, cell)
    rows[0]["feedback"]["verifier"]["diagnostics"] = [{"code": "INVENTED_DIAGNOSIS"}]
    calls[1]["response"] = deepcopy(rows[0]["feedback"])
    events = [json.loads(line) for line in (root / "transcript/agent.jsonl").read_text().splitlines()]
    events[2]["item"]["result"]["content"][0]["text"] = json.dumps(rows[0]["feedback"])
    lines(root / "private/candidates.jsonl", rows)
    lines(root / "private/tool_calls.jsonl", calls)
    lines(root / "transcript/agent.jsonl", events)
    item = report.analyze_run(root, cfg, table)
    assert not item["protocol_complete"]
    assert item["errors"] == ["candidate 0: C diagnostics inconsistent with private result"]


def test_censored_bad_A_selection_is_complete_not_zero_repair(tmp_path, table):
    cfg, _, _ = run_fixture(tmp_path / "run", table, repair=False)
    item = report.analyze_run(tmp_path / "run", cfg, table)
    assert item["protocol_complete"], item["errors"]
    assert item["repair"]["censored"]
    assert item["repair"]["post_seed_charged_candidates"] is None
    assert item["repair"]["seed_feedback_to_repair_feedback_s"] is None
    assert item["final_selection"]["correctness"] == "incorrect"


def test_no_accepted_candidate_is_completed_unsuccessful_not_unknown(tmp_path, table):
    cell = dict(report.expected_cells("sm_75")[0], arm="B")
    cfg, _, _ = run_fixture(tmp_path / "run", table, cell, repair=False)
    item = report.analyze_run(tmp_path / "run", cfg, table)
    assert item["protocol_complete"], item["errors"]
    agg = report.aggregate([item], 1)
    assert agg["correct_final_rate"] == 0 and agg["final_selection_denominator"] == 1
    assert agg["no_accepted_candidate"] == 1 and agg["unknown_final_selections"] == 0


@pytest.mark.parametrize("mutation", ["illegal_edge", "truth_leak", "fake_gate", "early_finish", "missing_selection", "missing_raw", "transcript_call"])
def test_protocol_violations_exclude_success(tmp_path, table, mutation):
    root = tmp_path / "run"
    cfg, rows, calls = run_fixture(root, table, count=4 if mutation == "early_finish" else 5)
    if mutation == "illegal_edge":
        rows[2]["candidate"]["parent"] = rows[0]["candidate_id"]
    elif mutation == "truth_leak":
        rows[0]["feedback"]["verifier"] = {"gate": "rejected"}
    elif mutation == "fake_gate":
        rows[0]["accepted"] = False
    elif mutation == "missing_selection":
        (root / "private/selection.json").unlink()
    elif mutation == "missing_raw":
        (Path(rows[1]["verifier"]["log_dir"]) / "volta-test/stdout.log").unlink()
    elif mutation == "transcript_call":
        events = [json.loads(line) for line in (root / "transcript/agent.jsonl").read_text().splitlines()]
        events.pop(1)
        lines(root / "transcript/agent.jsonl", events)
    lines(root / "private/candidates.jsonl", rows)
    assert not report.analyze_run(root, cfg, table)["protocol_complete"]


def test_full_matrix_and_missing_usage_denominators(tmp_path, table):
    root = tmp_path / "attempt"
    expected = report.expected_cells("sm_75")
    save(root / "attempt.json", {"profile": "local_repair", "target": "sm_75", "expected_matrix": expected,
                                 "preflight_sha256": table["sha256"], "protocol_sha256": table["data"]["protocol_sha256"]})
    run_fixture(root / "one", table, expected[0], usage=False)
    data = report.write_report(root, table["path"], tmp_path / "out")
    assert data["expected_sessions"] == 36 and data["observed_sessions"] == 1
    assert data["arms"]["A"]["missing_sessions"] == 11
    assert data["arms"]["A"]["tokens"]["input_tokens"]["total"] is None
    assert data["arms"]["B"]["repair_rate"] is None
    assert data["arms"]["A"]["success_by_k"][0]["successes"] == 0
    assert data["arms"]["A"]["success_by_k"][1]["successes"] == 1


def test_duplicate_sessions_cannot_inflate_success_denominator(tmp_path, table):
    root = tmp_path / "attempt"
    expected = report.expected_cells("sm_75")
    save(root / "attempt.json", {"profile": "local_repair", "target": "sm_75", "expected_matrix": expected,
                                 "preflight_sha256": table["sha256"], "protocol_sha256": table["data"]["protocol_sha256"]})
    run_fixture(root / "one", table)
    run_fixture(root / "two", table)
    data = report.collect_report(root, table["path"])
    assert data["arms"]["A"]["repair_rate_denominator"] == 0
    assert any("duplicate" in error for error in data["errors"])


def test_all_36_complete_sessions_keep_per_case_and_arm_denominators(tmp_path, table):
    root = tmp_path / "attempt"
    expected = report.expected_cells("sm_75")
    save(root / "attempt.json", {"profile": "local_repair", "target": "sm_75", "expected_matrix": expected,
                                 "preflight_sha256": table["sha256"], "protocol_sha256": table["data"]["protocol_sha256"]})
    for index, cell in enumerate(expected):
        run_fixture(root / str(index), table, cell, repair=cell["arm"] != "A")
    data = report.collect_report(root, table["path"])
    assert data["protocol_complete"], [run["errors"] for run in data["runs"]]
    assert data["observed_sessions"] == 36
    assert data["arms"]["A"]["repaired_sessions"] == 0
    assert data["arms"]["B"]["repaired_sessions"] == 12
    assert data["arms"]["C"]["correct_final_selections"] == 12
    assert all(case["protocol_complete_sessions"] == 3 for case in data["cases"].values())


def test_partial_session_resources_are_retained_without_repair_success(tmp_path, table):
    cfg, _, _ = run_fixture(tmp_path / "run", table, finish=False, count=2, usage=False)
    item = report.analyze_run(tmp_path / "run", cfg, table)
    assert not item["protocol_complete"] and item["repair"]["observed"]
    agg = report.aggregate([item], 1)
    assert agg["repair_rate_denominator"] == 0 and agg["repair_rate"] is None
    assert agg["observed_run_wall_s"]["total"] == 40
    assert agg["tokens"]["input_tokens"]["total"] is None


def test_random_paths_are_unique_neighbors_and_reproducible():
    first = replay.trajectory(evidence.SEEDS["case_2"], random.Random(42))
    assert first == replay.trajectory(evidence.SEEDS["case_2"], random.Random(42))
    assert len(first) == 5 and len({evidence.node_key(step["node"]) for step in first}) == 5
    for step in first[1:]:
        assert evidence.adjacent(first[step["parent_iteration"]]["node"], step["node"])
        assert step["parent_iteration"] == next(i for i, prior in enumerate(first[:step["iteration"]])
                                               if evidence.adjacent(prior["node"], step["node"]))


def test_random_proposals_are_feedback_blind_and_policies_share_paths(table):
    first = replay.replay_one(table, "f32_add", "case_1", 0, 42)
    altered = deepcopy({key: value for key, value in table.items() if key != "evidence"})
    for entry in altered["nodes"].values():
        if entry["node"] != evidence.SEEDS["case_1"]:
            entry["record"]["verifier"]["verdict"] = "unsupported"
            entry["record"]["verifier"]["passed"] = False
    second = replay.replay_one(altered, "f32_add", "case_1", 0, 42)
    assert [step["node"] for step in first["path"]] == [step["node"] for step in second["path"]]
    assert set(first["selections"]) == {"R-A", "R-V"}
    assert first["selections"]["R-A"]["correctness"] == "incorrect"


def test_random_replay_keeps_zero_gpu_count_and_source_hashes(tmp_path, table):
    data = replay.replay(table["path"], tmp_path / "out", trials_per_case=5, master_seed=7)
    assert data["gpu_evaluations_added"] == 0 and data["model_sessions_added"] == 0
    assert data["trajectory_ledger"]["records"] == 20
    assert data["preflight_sha256"] == table["sha256"]
    assert all(item["offline_trajectories"] == 5 for item in data["cases"].values())
    trials = [json.loads(line) for line in (tmp_path / "out/local_random_trajectories.jsonl").read_text().splitlines()]
    assert [trial["paired_display_repeat"] for trial in trials[:5]] == [0, 1, 2, None, None]


def test_A100_matrix_remains_separate():
    assert len(report.expected_cells("sm_80")) == 12
    assert len(report.expected_cells("sm_75")) == 36
