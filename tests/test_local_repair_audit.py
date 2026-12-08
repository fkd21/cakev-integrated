"""Pure evidence tests: invented GPU records are test fixtures, never experiment results."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("local_audit_from_download_test", ROOT / "cakev/agent_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
domain = audit._local_domain()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def fixture(root, arm="C", repaired=True, unknown=False, config_override=None):
    config = dict(profile="local_repair", arm=arm, workload="f32_add", target="sm_75", repair_case="case_1",
                  candidate_budget=5, min_candidates=5, max_tool_calls=24, model="test-only-model", agent="codex", repeat=0)
    config.update(config_override or {})
    arm = config["arm"]
    case = config["repair_case"]
    config.update(starting_candidate=audit.starting_candidate(case),
                  expected_seed_verdict="race" if case == "case_1" else "out_of_bounds")
    write(root / "run.json", config)
    write(root / "execution.json", dict(exit_code=0, state="finished", timeout=False, error=None, wall_s=10))
    if case == "case_1":
        nodes = [(65, 64, "lt"), (64, 64, "lt"), (64, 64, "le"), (64, 63, "le"), (63, 63, "le")]
    else:
        nodes = [(65, 64, "le"), (65, 64, "lt"), (64, 64, "lt"), (64, 63, "lt"), (63, 63, "lt")]
    rows, calls = [], [dict(name="describe_task", arguments={}, response={})]
    for index, values in enumerate(nodes):
        params = domain.LocalRepairParams(*values)
        correct = repaired and values == (64, 64, "lt")
        truth = None if unknown and index == 4 else correct
        verdict = ("unsupported" if truth is None else "equivalent" if correct
                   else config["expected_seed_verdict"] if index == 0 else "race")
        accepted = arm == "A" or correct
        schedule = dict(threads=128, vector_width=1)
        payload = dict(kernel=config["workload"], schedule=schedule,
                       rewrites=list(domain.identity_rewrites([], params)), target=config["target"])
        cid = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        parent = rows[-1]["candidate_id"] if rows else None
        candidate = dict(kernel=config["workload"], schedule=schedule, rewrites=[], local_repair=params.to_dict(), parent=parent)
        verifier = dict(verifier="volta", verdict=verdict, diagnostics=[dict(code="TEST_ONLY")])
        visible = None if arm == "A" else dict(gate="passed" if correct else "rejected")
        if arm == "C":
            visible.update(verdict=verdict, diagnostics=verifier["diagnostics"])
        feedback = dict(candidate_id=cid, candidate=candidate, accepted=accepted, verifier=visible)
        row = dict(iteration=index, candidate_id=cid, candidate=candidate, accepted=accepted,
                   ground_truth_correct=truth, numeric=dict(passed=True), verifier=verifier,
                   timing=dict(median_us=5 + index) if accepted else None, feedback=feedback,
                   export=dict(ok=True, candidate_id=cid, target=config["target"], schedule=schedule,
                               rewrites=[], local_repair=params.to_dict()))
        rows.append(row)
        calls.append(dict(name="submit_candidate", arguments=dict(schedule, rewrites=[], local_repair=params.to_dict(),
                            parent_candidate_id=parent, rationale="test-only hypothesis"), response=feedback))
    selected = min((row for row in rows if row["accepted"]), key=lambda row: (row["timing"]["median_us"], row["iteration"]), default=None)
    outcome = "selected" if selected else "no_accepted_candidate"
    selection = dict(candidate_id=selected["candidate_id"] if selected else None,
                     ground_truth_correct=selected["ground_truth_correct"] if selected else None,
                     verifier=selected["verifier"] if selected else None,
                     selected_iteration=selected["iteration"] if selected else None, completed=True, outcome=outcome)
    calls.append(dict(name="list_candidates", arguments={}, response=dict(candidates=[row["feedback"] for row in rows])))
    calls.append(dict(name="finish", arguments=dict(candidate_id=selection["candidate_id"]),
                      response=dict(selected=selection["candidate_id"], outcome=outcome, completed=True)))
    for index, call in enumerate(calls):
        call.update(sequence=index, status="completed", budget_charged=True,
                    candidate_budget_charged=call["name"] == "submit_candidate",
                    finished_utc=f"2026-12-05T00:00:{index:02d}Z", elapsed_s=0.5)
    lines(root / "private/candidates.jsonl", rows)
    lines(root / "private/tool_calls.jsonl", calls)
    write(root / "private/selection.json", selection)
    write(root / "private/summary.json", dict(budget=5, accepted=sum(row["accepted"] for row in rows),
        incorrect_acceptances=sum(row["accepted"] and row["ground_truth_correct"] is False for row in rows),
        unknown_acceptances=sum(row["accepted"] and row["ground_truth_correct"] is None for row in rows),
        selected_candidate_id=selection["candidate_id"], selected_candidate_correct=selection["ground_truth_correct"], outcome=outcome))
    lines(root / "transcript/agent.jsonl", [dict(type="test-only fixture")])
    (root / "transcript/stderr.txt").write_text("")
    write(root / "transcript/command.json", ["test-only-cli"])
    return config, rows, calls


@pytest.mark.parametrize("arm", ["A", "B", "C"])
@pytest.mark.parametrize("case", ["case_1", "case_2"])
def test_local_downloaded_audit_accepts_parent_graph_and_real_outcome_shape(tmp_path, arm, case):
    fixture(tmp_path, arm=arm, config_override=dict(repair_case=case))
    result = audit.audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert result["repaired"] and result["selected_correct"] == (arm != "A")
    assert result["parent_edges"] == 4 and result["charged_candidates"] == 5
    assert result["first_repair_iteration"] == (1 if case == "case_1" else 2)


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_valid_unrepaired_result_remains_censored(tmp_path, arm):
    fixture(tmp_path, arm=arm, repaired=False)
    result = audit.audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert not result["repaired"] and result["repair_censored"]
    assert result["selected_correct"] is (False if arm == "A" else None)
    assert result["outcome"] == ("selected" if arm == "A" else "no_accepted_candidate")


def test_unknown_truth_is_not_counted_as_incorrect(tmp_path):
    fixture(tmp_path, arm="A", unknown=True)
    result = audit.audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert result["unknown_acceptances"] == 1 and result["incorrect_acceptances"] == 3


def test_local_selection_cannot_substitute_a_slower_correct_candidate(tmp_path):
    _, rows, calls = fixture(tmp_path, arm="A")
    chosen = rows[1]
    selection = dict(candidate_id=chosen["candidate_id"], ground_truth_correct=True, verifier=chosen["verifier"],
                     selected_iteration=1, completed=True, outcome="selected")
    write(tmp_path / "private/selection.json", selection)
    calls[-1]["arguments"]["candidate_id"] = chosen["candidate_id"]
    calls[-1]["response"]["selected"] = chosen["candidate_id"]
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    summary_path = tmp_path / "private/summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(selected_candidate_id=chosen["candidate_id"], selected_candidate_correct=True)
    write(summary_path, summary)
    result = audit.audit_run(tmp_path)
    assert not result["passed"] and result["repaired"] and result["selected_correct"]
    assert "local selection is not the fastest accepted candidate" in result["errors"]


@pytest.mark.parametrize("mutation,expected", [
    ("parent", "invalid local parent edge"),
    ("charge_parent", "new local evaluation parent/charge mismatch"),
    ("identity", "local submission changed the fixed implementation"),
    ("export", "local export metadata mismatch"),
    ("hash", "local candidate identity mismatch"),
    ("truth", "local truth is not supported"),
])
def test_audit_rejects_local_graph_and_metadata_tampering(tmp_path, mutation, expected):
    _, rows, calls = fixture(tmp_path)
    if mutation == "parent":
        rows[1]["candidate"]["parent"] = rows[4]["candidate_id"]
    elif mutation == "charge_parent":
        calls[2]["arguments"]["parent_candidate_id"] = rows[2]["candidate_id"]
    elif mutation == "identity":
        calls[2]["arguments"]["rewrites"] = ["commute"]
    elif mutation == "export":
        rows[1]["export"]["local_repair"] = rows[0]["candidate"]["local_repair"]
    elif mutation == "hash":
        rows[1]["export"]["candidate_id"] = "incorrect-hash"
    else:
        rows[0]["ground_truth_correct"] = True
    lines(tmp_path / "private/candidates.jsonl", rows)
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    result = audit.audit_run(tmp_path)
    assert not result["passed"] and any(expected in error for error in result["errors"]), result["errors"]


def test_legal_cached_revisit_keeps_original_parent_and_charge(tmp_path):
    _, rows, calls = fixture(tmp_path)
    revisit = dict(calls[3], arguments=dict(calls[2]["arguments"], parent_candidate_id=rows[2]["candidate_id"]),
                   response=rows[1]["feedback"], candidate_budget_charged=False)
    calls.insert(4, revisit)
    for index, call in enumerate(calls):
        call["sequence"] = index
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    result = audit.audit_run(tmp_path)
    assert result["passed"], result["errors"]
    assert result["charged_candidates"] == 5
    calls[4]["arguments"]["parent_candidate_id"] = rows[1]["candidate_id"]
    lines(tmp_path / "private/tool_calls.jsonl", calls)
    assert not audit.audit_run(tmp_path)["passed"]


def test_five_required_evaluations_and_private_seed_diagnosis_are_frozen(tmp_path):
    config, _, _ = fixture(tmp_path)
    config.update(min_candidates=2, max_tool_calls=30, expected_seed_verdict="unsupported")
    write(tmp_path / "run.json", config)
    result = audit.audit_run(tmp_path)
    assert not result["passed"]
    assert "local repair frozen budget mismatch" in result["errors"]
    assert "invalid expected seed diagnostic" in result["errors"]


def test_three_repeat_matrix_balances_every_arm_position():
    matrix = audit.experiment_matrix(dict(profile="local_repair", repeats=3, workloads=["f32_add", "f32_mul"], arms=list("ABC")))
    assert len(matrix) == 36
    for workload in ("f32_add", "f32_mul"):
        for case in audit.LOCAL_REPAIR_CASES:
            cells = [entry for entry in matrix if entry["workload"] == workload and entry["repair_case"] == case]
            positions = {(arm, position): 0 for arm in "ABC" for position in range(3)}
            for repeat in range(3):
                group = [entry for entry in cells if entry["repeat"] == repeat]
                for position, entry in enumerate(group):
                    positions[entry["arm"], position] += 1
            assert set(positions.values()) == {1}


def test_full_matrix_snapshot_and_each_run_are_independently_checked(tmp_path):
    attempt = dict(profile="local_repair", repeats=3, workloads=["f32_add", "f32_mul"], arms=list("ABC"),
                   repair_cases=list(audit.LOCAL_REPAIR_CASES), budget=5, min_candidates=5, max_tool_calls=24,
                   agent="codex", model="test-only-model", target="sm_75", protocol_sha256="test-only-protocol")
    attempt["expected_matrix"] = audit.experiment_matrix(attempt)
    source_hashes = {name: "test-only-hash" for name in ("cakev/local_repair.py", "cakev/agent_api.py", "cakev/pipeline.py",
                    "cakev/export.py", "cakev/lowering.py")}
    preflight = dict(status="passed", target="sm_75", protocol_sha256=attempt["protocol_sha256"], source_sha256=source_hashes,
        seed_checks=[dict(workload=workload, repair_case=case, seed_verdict="race" if case == "case_1" else "out_of_bounds")
                     for workload in attempt["workloads"] for case in attempt["repair_cases"]])
    write(tmp_path / "preflight.json", preflight)
    attempt["preflight_sha256"] = hashlib.sha256((tmp_path / "preflight.json").read_bytes()).hexdigest()
    write(tmp_path / "environment.json", dict(source_sha256=source_hashes | {"tools/local_repair_protocol.md": attempt["protocol_sha256"]}))
    write(tmp_path / "attempt.json", attempt)
    for index, cell in enumerate(attempt["expected_matrix"]):
        fixture(tmp_path / str(index), config_override=attempt | cell | dict(matrix_index=index, candidate_budget=5))
    result = audit.audit_attempt(tmp_path)
    assert result["passed"] and result["completed_runs"] == result["expected_runs"] == 36, result
    preflight["target"] = "sm_80"
    write(tmp_path / "preflight.json", preflight)
    result = audit.audit_attempt(tmp_path)
    assert not result["passed"] and "preflight snapshot hash mismatch" in result["errors"]
    assert "preflight target/protocol/status mismatch" in result["errors"]
    (tmp_path / "preflight.json").unlink()
    result = audit.audit_attempt(tmp_path)
    assert not result["passed"] and len(result["runs"]) == 36
    assert any("missing or invalid preflight evidence" in error for error in result["errors"])
    (tmp_path / "0/run.json").write_text("broken JSON")
    result = audit.audit_attempt(tmp_path)
    assert not result["passed"] and len(result["runs"]) == 36
    assert result["completed_runs"] == 35
