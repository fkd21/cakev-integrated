import pytest

from cakev_agent import policy
from cakev_agent.launch import agent_prompt
from cakev_agent.pipeline import STAGES, CandidateResult
from cakev_agent.types import StageResult, Status


def candidate(equivalence: Status) -> CandidateResult:
    stages = {name: StageResult(name, Status.PASSED) for name in STAGES}
    stages["equivalence"] = StageResult(
        "equivalence", equivalence, [{"code": "VOLTA_X", "message": "detail"}]
    )
    return CandidateResult({"tile_m": 16, "tile_n": 16, "tile_k": 16}, "d" * 64, stages)


@pytest.mark.parametrize(
    ("arm", "equivalence", "accepted"),
    [
        ("A", Status.FAILED, True),
        ("B", Status.FAILED, False),
        ("C", Status.FAILED, False),
        ("B", Status.UNPROVED, False),
        ("C", Status.ERROR, False),
        ("C", Status.NOT_RUN, False),
        ("B", Status.PASSED, True),
    ],
)
def test_gate(arm, equivalence, accepted):
    assert policy.accept(candidate(equivalence), arm)[0] is accepted


def test_numeric_not_run_is_never_accepted():
    result = candidate(Status.PASSED)
    result.stages["numeric"] = StageResult.not_run("numeric", "no GPU")
    for arm in policy.ARMS:
        assert policy.accept(result, arm) == (False, "numeric")


def test_feedback_exposes_equivalence_only_in_arm_c():
    result = candidate(Status.FAILED)
    a, b, c = (policy.render_feedback(result, arm) for arm in policy.ARMS)
    assert "equivalence" not in a["stages"] and a["rejected_at"] is None
    assert "equivalence" not in b["stages"] and b["rejected_at"] == "verification_gate"
    assert "VOLTA_X" not in str(b)
    assert c["stages"]["equivalence"]["diagnostics"][0]["code"] == "VOLTA_X"


def test_prompt_mentions_verification_only_in_gated_arms():
    a, b, c = (agent_prompt(arm) for arm in policy.ARMS)
    assert "equivalence" not in a
    assert "verification_gate" in b and "VOLTA" not in b
    assert "VOLTA_INEQUIVALENT" in c
