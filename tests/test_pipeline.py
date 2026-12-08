"""Pipeline bookkeeping that needs no GPU: redaction by config and metrics."""

from cakev.agent_api import Candidate, RandomProposer, ReplayProposer
from cakev.contracts import ScheduleParams, load_contract
from cakev.export import ExportResult
from cakev.pipeline import CandidateRecord, Config, Pipeline, summarize
from cakev.verifier_api import (
    CommandVerifier,
    LabelOracleVerifier,
    UnconfiguredVerifier,
    Verdict,
    VerificationJob,
    VerifierResult,
)


def _record(iteration, rewrites, accepted, verdict, latency, gating=True):
    candidate = Candidate("f32_add", ScheduleParams(256, 4), tuple(rewrites))
    export = ExportResult("f32_add", "id%d" % iteration, {"threads": 256, "vector_width": 4},
                          list(rewrites), "sm_80", ok=True, stage="done")
    record = CandidateRecord(iteration, candidate, export, ground_truth_correct=not rewrites or
                             rewrites == ["commute"])
    record.accepted = accepted
    record.stage = "accepted" if accepted else "verifier"
    record.verifier = VerifierResult(Verdict(verdict), "test", 0.5, [{"code": "X"}])
    record.verifier_gating = gating
    record.timing = {"median_us": latency} if accepted else None
    record.wall_s = {"export": 1.0, "verifier": 0.5}
    return record


def _pipeline(config):
    return Pipeline(load_contract("f32_add"), config, UnconfiguredVerifier(), target="sm_80")


def test_feedback_redaction_by_config():
    record = _record(0, ["tail_overrun"], False, "out_of_bounds", None)
    assert _pipeline("B").feedback_for_agent(record).verifier == {"gate": "rejected"}
    view_c = _pipeline("C").feedback_for_agent(record).verifier
    assert view_c["verdict"] == "out_of_bounds" and view_c["diagnostics"]
    shadow = _record(0, ["tail_overrun"], True, "out_of_bounds", 10.0, gating=False)
    assert _pipeline("A").feedback_for_agent(shadow).verifier is None
    # Ground truth never leaks to the agent.
    assert "ground_truth_correct" not in _pipeline("C").feedback_for_agent(record).to_dict()


def test_summary_metrics():
    records = [
        _record(0, ["tail_overrun"], True, "out_of_bounds", 5.0, gating=False),
        _record(1, [], True, "equivalent", 12.0, gating=False),
        _record(2, ["commute"], True, "equivalent", 9.0, gating=False),
    ]
    summary = summarize(records, Config.A)
    assert summary["accepted"] == 3
    assert summary["incorrect_acceptances"] == 1
    assert summary["iterations_to_first_verified"] == 2
    assert summary["best_valid_latency_us"] == 9.0  # the faster incorrect one does not count
    assert summary["verification_gating_s"] == 0.0
    assert summary["verification_shadow_s"] == 1.5
    assert summary["reference_export_s"] == 0.0


def test_reference_export_is_not_verification_time():
    records = [_record(0, [], True, "equivalent", 5.0), _record(1, [], True, "equivalent", 6.0)]
    records[0].wall_s["reference"] = 2.0
    summary = summarize(records, Config.B)
    assert summary["verification_gating_s"] == 1.0
    assert summary["reference_export_s"] == 2.0
    assert summary["loop_s"] == 5.0


def test_label_oracle_and_unconfigured_fail_closed():
    job = VerificationJob("f32_add", "id", "r.ptx", "r", "c.ptx", "c", {}, candidate_rewrites=())
    assert LabelOracleVerifier().check(job).verdict is Verdict.EQUIVALENT
    bad = VerificationJob("f32_add", "id", "r.ptx", "r", "c.ptx", "c", {},
                          candidate_rewrites=("dup_store_race",))
    assert LabelOracleVerifier().check(bad).verdict is Verdict.RACE
    assert not UnconfiguredVerifier().check(job).passed


def test_command_verifier_protocol(tmp_path):
    import sys

    script = tmp_path / "adapter.py"
    script.write_text(
        "import json, sys\n"
        "job = json.load(open(sys.argv[1]))\n"
        "print(json.dumps({'verdict': 'equivalent' if job['candidate_entry'] == 'ok' else 'banana'}))\n",
        encoding="utf-8",
    )
    verifier = CommandVerifier([sys.executable, str(script), "{job}"])
    ok = VerificationJob("f32_add", "id", "r.ptx", "r", str(tmp_path / "c.ptx"), "ok", {})
    weird = VerificationJob("f32_add", "id", "r.ptx", "r", str(tmp_path / "c.ptx"), "other", {})
    assert verifier.check(ok).passed
    assert verifier.check(weird).verdict is Verdict.UNKNOWN  # unknown verdicts fail closed

    silent = tmp_path / "silent.py"
    silent.write_text("pass\n", encoding="utf-8")
    assert CommandVerifier([sys.executable, str(silent)]).check(ok).verdict is Verdict.ERROR


def test_proposers():
    contract = load_contract("f32_add")
    random_a = RandomProposer(seed=3)
    random_b = RandomProposer(seed=3)
    assert random_a.propose(contract, [], 5) == random_b.propose(contract, [], 5)
    replay = ReplayProposer([Candidate("f32_add", ScheduleParams(64, 1))])
    assert replay.propose(contract, [], 1).params == ScheduleParams(64, 1)
