from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    # The verifier reached no conclusion (inconclusive, timeout, unsupported); never passes the gate.
    UNPROVED = "unproved"
    ERROR = "error"
    NOT_RUN = "not_run"


@dataclass
class StageResult:
    stage: str
    status: Status
    diagnostics: list[dict] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0

    @classmethod
    def not_run(cls, stage: str, reason: str) -> StageResult:
        return cls(stage, Status.NOT_RUN, [{"code": "NOT_RUN", "message": reason}])

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "status": self.status.value,
            "diagnostics": self.diagnostics,
            "artifacts": self.artifacts,
            "metrics": self.metrics,
            "seconds": round(self.seconds, 4),
        }
