import asyncio
import json
import shutil

import pytest

from cakev_agent import metrics
from cakev_agent.backends import REGISTRY
from cakev_agent.server import create_server
from cakev_agent.types import StageResult, Status

pytestmark = pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc (module load cuda)")

GOOD = {"block_threads": 256, "num_warps": 8, "vector_width": 4, "alignment": 16}
# Test double: the equivalence check rejects vector_width=2, simulating a bug the numeric test misses.
BUGGY = {**GOOD, "vector_width": 2, "alignment": 8}
ILLEGAL = {**GOOD, "vector_width": 8}


class FakePtx:
    def export(self, kernel, cuda_source, out_dir):
        (out_dir / "kernel.ptx").write_text("// ptx for " + kernel.digest)
        return StageResult("ptx", Status.PASSED, artifacts={"ptx": "kernel.ptx"})


class FakeGpu:
    def check(self, kernel, artifact, workload, out_dir):
        return StageResult("numeric", Status.PASSED)

    def time(self, programs, workload, rounds):
        stats = {
            "median_us": 10.0,
            "p10_us": 9.9,
            "p90_us": 10.1,
            "std_us": 0.1,
            "samples": 20 * rounds,
            "round_medians_us": [10.0] * rounds,
            "round_spread_pct": 0.0,
            "raw_samples_us": [10.0] * 20 * rounds,
        }
        return {"method": {"rounds": rounds}, "programs": {name: dict(stats) for name in programs}}


class FakeEquivalence:
    def check(self, reference_ptx, candidate_ptx, workload, out_dir):
        (out_dir / "volta.log").write_text("volta report")
        ir = json.loads(candidate_ptx.parent.joinpath("kernel.json").read_text())
        width = ir["body"][0]["attrs"]["vector_width"]
        status = Status.FAILED if width == 2 else Status.PASSED
        diagnostics = [{
            "code": "VOLTA_INEQUIVALENT",
            "message": "Out[1048575] differs",
            "counterexample": {"output": "Out", "index": 1048575, "expected": "X + Y", "actual": "X"},
        }] if width == 2 else []
        return StageResult("equivalence", status, diagnostics, artifacts={"log": "volta.log"})


@pytest.fixture(autouse=True)
def fake_backends(monkeypatch):
    monkeypatch.setitem(REGISTRY["ptx"], "fake", FakePtx)
    monkeypatch.setitem(REGISTRY["gpu"], "fake", FakeGpu)
    monkeypatch.setitem(REGISTRY["equivalence"], "fake", FakeEquivalence)


def make_run(tmp_path, arm, budget=3, max_tool_calls=50):
    run_dir = tmp_path / arm
    run_dir.mkdir()
    config = {
        "workload": "f32_add",
        "target": "sm_80",
        "agent": "codex",
        "arm": arm,
        "candidate_budget": budget,
        "max_tool_calls": max_tool_calls,
        "backends": {"ptx": "fake", "gpu": "fake", "equivalence": "fake"},
    }
    (run_dir / "run.json").write_text(json.dumps(config))
    return run_dir, create_server(run_dir)


def call(server, tool, **arguments):
    result = asyncio.run(server.call_tool(tool, arguments))
    return json.loads(result.content[0].text)


def submit(server, params):
    return call(server, "submit_candidate", params=params, rationale="test")


@pytest.mark.parametrize(
    ("arm", "buggy_accepted", "incorrect_acceptances"),
    [("A", True, 1), ("B", False, 0), ("C", False, 0)],
)
def test_scripted_session(tmp_path, arm, buggy_accepted, incorrect_acceptances):
    run_dir, server = make_run(tmp_path, arm, budget=4)

    good = submit(server, GOOD)
    assert good["accepted"] is True
    assert good["candidate_budget_left"] == 3

    buggy = submit(server, BUGGY)
    assert buggy["accepted"] is buggy_accepted
    leaked = "VOLTA" in json.dumps(buggy) or "volta.log" in str(call(server, "list_artifacts"))
    assert leaked is (arm == "C")

    illegal = submit(server, ILLEGAL)
    assert illegal["rejected_at"] == "verify"

    repaired = submit(server, {**GOOD, "block_threads": 128, "num_warps": 4})
    assert repaired["accepted"] is True
    assert repaired["candidate_budget_left"] == 0

    duplicate = submit(server, GOOD)
    assert duplicate["duplicate"] is True and duplicate["accepted"] is True

    exhausted = submit(server, {**GOOD, "block_threads": 512, "num_warps": 16})
    assert exhausted["error"] == "budget_exhausted"

    result = metrics.compute(run_dir)
    assert result["candidates"] == 4
    assert result["incorrect_acceptances"] == incorrect_acceptances
    assert result["iterations_to_first_verified"] == 1
    # The verified candidate two submissions after the failure repairs it; the illegal one does not.
    assert (result["equivalence_failures"], result["repaired_failures"]) == (1, 1)


def test_read_artifact_is_confined_to_public(tmp_path):
    run_dir, server = make_run(tmp_path, "C")
    good = submit(server, GOOD)
    source = call(server, "read_artifact", path=good["artifacts_dir"] + "/kernel.cu")
    assert "cake_launch_f32_add" in source["content"]
    for path in ("../private/candidates.jsonl", "../run.json", "/etc/passwd"):
        assert call(server, "read_artifact", path=path)["error"] == "invalid_path"


def test_compare_candidates_remeasures_without_using_candidate_budget(tmp_path):
    run_dir, server = make_run(tmp_path, "A")
    good = submit(server, GOOD)
    illegal = submit(server, ILLEGAL)
    assert good["stages"]["numeric"]["metrics"]["speedup_vs_reference"] == 1.0
    assert "timing.json" in str(call(server, "list_artifacts", directory=good["artifacts_dir"]))

    result = call(server, "compare_candidates", keys=[good["digest"][:12]], rounds=2)
    assert set(result["programs"]) == {good["digest"][:12], "reference"}
    assert "raw_samples_us" not in json.dumps(result["programs"])
    assert "raw_samples_us" in call(server, "read_artifact", path=result["details"])["content"]
    assert call(server, "list_candidates")["candidate_budget_left"] == 1

    invalid = submit(server, {"block_threads": 256})
    assert invalid["error"] == "invalid_params"
    assert call(server, "list_candidates")["candidate_budget_left"] == 1

    assert call(server, "compare_candidates", keys=["nope"])["error"] == "unknown_candidate"
    assert call(server, "compare_candidates", keys=[illegal["digest"][:12]])["error"] == "not_timed"
    assert call(server, "compare_candidates", keys=[good["digest"][:12]], rounds=9)["error"] == "invalid_argument"


def test_tool_call_limit_and_restart_keep_counts(tmp_path):
    run_dir, server = make_run(tmp_path, "B", max_tool_calls=3)
    submit(server, GOOD)
    call(server, "describe_task")
    # After a restart the server restores its counters from the ledger.
    restarted = create_server(run_dir)
    assert call(restarted, "list_candidates")["candidates"][0]["accepted"] is True
    assert call(restarted, "describe_task")["error"] == "budget_exhausted"
