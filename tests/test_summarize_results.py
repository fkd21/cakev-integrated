"""Reporting must separate adaptive profiles and retain failed attempts."""
import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "summarize_results", Path(__file__).parents[1] / "tools" / "summarize_results.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def agent(root, profile, *, audit=True, completed=True, rows=None):
    save(root / "run.json", {"study": "agent", "profile": profile, "workload": "f32_add", "arm": "C"})
    save(root / "audit.json", {"passed": audit})
    save(root / "execution.json", {"completed": completed})
    if completed:
        save(root / "private" / "selection.json", {"completed": True})
    if rows is not None:
        path = root / "private" / "candidates.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def candidate(correct=True):
    return {"accepted": True, "ground_truth_correct": correct, "verifier": {"verdict": "equivalent"}}


def test_agent_profiles_and_partial_attempts(tmp_path):
    agent(tmp_path / "smoke", "smoke", rows=[candidate(), candidate()])
    agent(tmp_path / "abc", "abc", rows=[candidate()] * 4)
    agent(tmp_path / "unfinished", "abc", audit=False, completed=False, rows=[candidate(False)])
    agent(tmp_path / "early-failure", "abc", audit=False, completed=False)
    text = report.write_report(tmp_path).read_text(encoding="utf-8")
    data = json.loads((tmp_path / "analysis" / "runs.json").read_text(encoding="utf-8"))
    by_profile = {entry["profile"]: entry for entry in data}
    assert by_profile["smoke"]["completed"] == by_profile["smoke"]["attempts"] == 1
    assert by_profile["abc"]["completed"] == 1 and by_profile["abc"]["attempts"] == 3
    assert "| smoke | f32_add | C | 1 / 1 | 2 (one run) |" in text
    assert "| abc | f32_add | C | 1 / 3 | 4 (one run) | 0 (one run) | 1 | 1 | 1 |" in text


def test_completion_requires_both_statuses_and_selection(tmp_path):
    agent(tmp_path / "no-execution-completion", "abc", completed=False, rows=[candidate()])
    agent(tmp_path / "failed-audit", "abc", audit=False, rows=[candidate()])
    agent(tmp_path / "missing-selection", "abc", rows=[candidate()])
    (tmp_path / "missing-selection" / "private" / "selection.json").unlink()
    text = report.write_report(tmp_path).read_text(encoding="utf-8")
    assert "| abc | f32_add | C | 0 / 3 | — | — | 3 | 3 | 0 |" in text


def test_fixed_pool_counts_and_layout_unchanged(tmp_path):
    run = tmp_path / "fixed"
    save(run / "summary.json", {"study": "fixed_pool", "kernel": "f32_add", "config": "A"})
    (run / "candidates.jsonl").write_text("\n".join(json.dumps(row) for row in
                                                    [candidate(), candidate(False)]), encoding="utf-8")
    text = report.write_report(tmp_path).read_text(encoding="utf-8")
    assert "| fixed_pool | f32_add | A | 1 | 2 (one run) | 1 (one run) |" in text
    assert "Agent attempts" not in text
