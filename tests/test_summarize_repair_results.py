"""The repair report must expose missing/censored evidence and recompute outcomes."""
import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "summarize_repair_results", Path(__file__).parents[1] / "tools/summarize_repair_results.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def fixture(root, cell=None, *, repair=True, finish=True, usage=True, null_finish=False):
    cell = cell or report.EXPECTED[0]
    arm, fault = cell["arm"], cell["repair_case"]
    cfg = dict(cell, agent="codex", model="gpt-6-luna", profile="repair", target="sm_75",
               candidate_budget=4, min_candidates=2, max_tool_calls=24,
               starting_candidate=dict(threads=128, vector_width=1, rewrites=[fault]))
    save(root / "run.json", cfg)
    save(root / "execution.json", dict(state="finished", exit_code=0, timeout=False, error=None, wall_s=45))
    save(root / "transcript/command.json", ["codex", "exec", "--model", "gpt-6-luna"])
    (root / "transcript/stderr.txt").write_text("", encoding="utf-8")
    events = [dict(type="thread.started", thread_id="test")]
    if usage:
        events.append(dict(type="turn.completed", usage=dict(input_tokens=100, cached_input_tokens=40, output_tokens=20)))
    lines(root / "transcript/agent.jsonl", events)
    calls, rows = [], []

    def call(name, args, response, at, charged=False):
        sequence = len(calls)
        calls.append(dict(sequence=sequence, name=name, arguments=args, response=response, status="completed",
                          started_utc=f"2026-12-04T00:00:{at-1:02d}+00:00", finished_utc=f"2026-12-04T00:00:{at:02d}+00:00",
                          elapsed_s=1, budget_charged=True, candidate_budget_charged=charged))

    call("describe_task", {}, {}, 1)
    for iteration in range(4 if null_finish else 2):
        good = repair and iteration == 1
        candidate = dict(kernel=cell["workload"], schedule=dict(threads=128 if iteration == 0 else 256 + iteration * 128, vector_width=1),
                         rewrites=[] if good else [fault], rationale="observed feedback")
        verdict = "equivalent" if good else report.FAULTS[fault]
        verifier = dict(verdict=verdict, verifier="volta", log_dir="/content/volta_logs/test", diagnostics=[])
        visible = None if arm == "A" else dict(gate="passed" if good else "rejected")
        if arm == "C":
            visible.update(verdict=verdict, diagnostics=[dict(code=verdict)])
        accepted = arm == "A" or good
        feedback = dict(candidate_id=f"c{iteration}", iteration=iteration, candidate=candidate, verifier=visible,
                        accepted=accepted, stage="accepted" if accepted else "verifier", diagnostics=[],
                        numeric=dict(passed=True), latency_us=2 if accepted else None)
        row = dict(candidate_id=f"c{iteration}", iteration=iteration, candidate=candidate,
                   verifier=verifier, accepted=accepted, ground_truth_correct=good,
                   numeric=dict(passed=True), export=dict(target="sm_75"), feedback=feedback)
        rows.append(row)
        call("submit_candidate", dict(candidate["schedule"], rewrites=candidate["rewrites"]), feedback, 10 + 5 * iteration, True)
    if finish:
        call("list_candidates", {}, dict(candidates=[row["feedback"] for row in rows]), 31)
        if null_finish:
            selection = dict(candidate_id=None, ground_truth_correct=None, verifier=None, selected_iteration=None,
                             outcome="no_accepted_candidate", completed=True)
            call("finish", dict(candidate_id=None), dict(selected=None, completed=True, outcome="no_accepted_candidate"), 32)
        else:
            selected = rows[1] if repair else rows[0]
            selection = dict(candidate_id=selected["candidate_id"], ground_truth_correct=selected["ground_truth_correct"],
                             verifier=selected["verifier"], selected_iteration=selected["iteration"], completed=True)
            call("finish", dict(candidate_id=selected["candidate_id"]), dict(selected=selected["candidate_id"], completed=True), 32)
        save(root / "private/selection.json", selection)
    lines(root / "private/candidates.jsonl", rows)
    lines(root / "private/tool_calls.jsonl", calls)
    return cfg, rows, calls


def test_repair_uses_raw_feedback_times_and_separate_truth(tmp_path):
    cfg, rows, calls = fixture(tmp_path)
    save(tmp_path / "audit.json", {"passed": False})
    save(tmp_path / "private/summary.json", {"selected_candidate_correct": False})
    item = report.analyze_run(tmp_path, cfg)
    assert item["protocol_complete"], item["errors"]
    assert item["seed"]["agent_visible_verifier"] is None
    assert item["seed"]["matched_real_failure"]
    assert item["repair"]["post_seed_charged_candidates"] == 1
    assert item["repair"]["seed_feedback_to_repair_feedback_s"] == 5
    assert item["final_selection"]["ground_truth_correct"] is True
    assert item["incorrect_acceptances"] == 1
    assert item["transcript"]["usage"] == dict(input_tokens=100, cached_input_tokens=40, output_tokens=20)
    assert item["transcript"]["observed_models"] is None


def test_no_repair_is_censored_not_zero_and_bad_a_selection_is_valid(tmp_path):
    cfg, _, _ = fixture(tmp_path, repair=False)
    item = report.analyze_run(tmp_path, cfg)
    assert item["protocol_complete"], item["errors"]
    assert item["repair"]["censored"] and not item["repair"]["observed"]
    assert item["repair"]["iteration_zero_based"] is None
    assert item["repair"]["post_seed_charged_candidates"] is None
    assert item["repair"]["seed_feedback_to_repair_feedback_s"] is None
    assert item["repair"]["censored_at_post_seed_candidates"] == 1
    assert item["repair"]["censored_at_feedback_elapsed_s"] == 5
    assert item["final_selection"]["ground_truth_correct"] is False


def test_missing_cells_and_usage_preserve_denominators(tmp_path):
    save(tmp_path / "attempt.json", {"expected_matrix": report.EXPECTED})
    fixture(tmp_path / "one", usage=False)
    data = report.write_report(tmp_path, tmp_path / "analysis")
    assert data["observed_sessions"] == 1 and not data["protocol_complete"]
    assert len(data["runs"]) == 12
    assert sum(not run["observed"] for run in data["runs"]) == 11
    assert data["arms"]["A"]["repair_rate_denominator"] == 1
    assert data["arms"]["A"]["missing_sessions"] == 3
    assert data["arms"]["B"]["repair_rate"] is None
    assert data["arms"]["A"]["tokens"]["input_tokens"]["total"] is None
    assert "missing" in (tmp_path / "analysis/repair_report.md").read_text(encoding="utf-8")


def test_all_twelve_cells_complete_and_c_feedback_is_visible(tmp_path):
    save(tmp_path / "attempt.json", {"expected_matrix": report.EXPECTED})
    for index, cell in enumerate(report.EXPECTED):
        fixture(tmp_path / str(index), cell)
    data = report.collect_report(tmp_path)
    assert data["protocol_complete"], [run["errors"] for run in data["runs"]]
    assert data["observed_sessions"] == 12
    assert all(item["repair_rate"] == 1 and item["repair_rate_denominator"] == 4 for item in data["arms"].values())
    c = next(run for run in data["runs"] if run["arm"] == "C")
    assert c["seed"]["agent_visible_verifier"]["verdict"] == "race"


def test_reversed_repair_timestamps_are_unknown_and_not_ranked(tmp_path):
    cfg, _, calls = fixture(tmp_path)
    calls[2]["finished_utc"] = "2026-12-04T00:00:05+00:00"
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    item = report.analyze_run(tmp_path, cfg)
    assert item["repair"]["observed"]
    assert item["repair"]["seed_feedback_to_repair_feedback_s"] is None
    assert not item["protocol_complete"]


def test_oracle_verdict_does_not_qualify_as_real_seed(tmp_path):
    cfg, rows, _ = fixture(tmp_path)
    rows[0]["verifier"]["verifier"] = "oracle"
    lines(tmp_path / "private/candidates.jsonl", rows)
    item = report.analyze_run(tmp_path, cfg)
    assert not item["seed"]["matched_real_failure"] and not item["protocol_complete"]


def test_unresolved_no_accepted_finish_is_valid_and_censored(tmp_path):
    cfg, _, _ = fixture(tmp_path, report.EXPECTED[1], repair=False, null_finish=True)
    item = report.analyze_run(tmp_path, cfg)
    assert item["protocol_complete"], item["errors"]
    assert item["repair"]["censored"]
    assert item["final_selection"]["outcome"] == "no_accepted_candidate"
    assert item["final_selection"]["ground_truth_correct"] is None
    assert not item["final_selection"]["observed"]


def test_lost_selection_after_successful_finish_is_evidence_error(tmp_path):
    cfg, _, _ = fixture(tmp_path)
    (tmp_path / "private/selection.json").unlink()
    item = report.analyze_run(tmp_path, cfg)
    assert not item["protocol_complete"]
    assert item["final_selection"]["ground_truth_correct"] is None


def test_no_finish_remains_incomplete_even_if_repair_was_observed(tmp_path):
    cfg, _, _ = fixture(tmp_path, finish=False)
    item = report.analyze_run(tmp_path, cfg)
    assert item["repair"]["observed"]
    assert not item["protocol_complete"]
    assert not item["final_selection"]["observed"]


def test_duplicate_cells_are_excluded_from_success_denominator(tmp_path):
    save(tmp_path / "attempt.json", {"expected_matrix": report.EXPECTED})
    fixture(tmp_path / "one")
    fixture(tmp_path / "duplicate")
    data = report.collect_report(tmp_path)
    assert not data["protocol_complete"]
    assert data["arms"]["A"]["repair_rate_denominator"] == 0
    assert any("duplicate" in error for error in data["errors"])


def test_a_verifier_disclosure_is_not_accepted(tmp_path):
    cfg, rows, calls = fixture(tmp_path)
    rows[0]["feedback"]["verifier"] = {"gate": "rejected"}
    calls[1]["response"] = rows[0]["feedback"]
    lines(tmp_path / "private/candidates.jsonl", rows)
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    item = report.analyze_run(tmp_path, cfg)
    assert not item["protocol_complete"]
    assert any("leaked" in error for error in item["errors"])
