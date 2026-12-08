from __future__ import annotations

from typing import TYPE_CHECKING

from .types import Status

if TYPE_CHECKING:
    from .pipeline import CandidateResult

# The arm is read only in this file (docs/design.md §3, rule 3).
ARMS = ("A", "B", "C")
REQUIRED_STAGES = ("verify", "lower", "compile", "numeric")


def accept(result: CandidateResult, arm: str) -> tuple[bool, str | None]:
    for stage in REQUIRED_STAGES:
        if result.stages[stage].status is not Status.PASSED:
            return False, stage
    if arm in ("B", "C") and result.stages["equivalence"].status is not Status.PASSED:
        return False, "verification_gate"
    return True, None


def visible_stages(arm: str) -> tuple[str, ...]:
    stages = REQUIRED_STAGES + ("ptx",)
    return stages + ("equivalence",) if arm == "C" else stages


def verification_rules(arm: str) -> str:
    if arm == "A":
        return ""
    if arm == "B":
        return """Verification gate: an accepted candidate must also pass a formal equivalence check of
its PTX against the reference kernel. `rejected_at: verification_gate` means the check did not
prove the candidate correct; no further detail is given. Such a candidate is not a valid result,
however fast it is."""
    return """Verification gate: an accepted candidate must also pass a formal equivalence check of
its PTX against the reference kernel (VOLTA). Its result is the `equivalence` stage:
- `failed`: the kernel is wrong for some inputs or thread schedules, even if the numeric test
  passed (codes VOLTA_INEQUIVALENT, VOLTA_RACE, VOLTA_DEADLOCK). Read the diagnostic, its
  `counterexample` when present, and the log; state the cause in the next rationale and change
  the parameter responsible. A failed kernel is not a valid result, however fast it is.
- `unproved` or `error`: the checker reached no verdict (unsupported kernel, timeout, or a tool
  failure). This is not evidence of a bug and needs no fix, but the candidate is not accepted."""


def render_feedback(result: CandidateResult, arm: str) -> dict:
    accepted, rejected_at = accept(result, arm)
    return {
        "digest": result.digest,
        "params": result.params,
        "accepted": accepted,
        "rejected_at": rejected_at,
        "stages": {name: result.stages[name].to_dict() for name in visible_stages(arm)},
    }
