"""Interface between the integration loop and the candidate proposer (agent).

Yuchen's LLM agent implements ``Proposer``. Two simple proposers live here so
the loop can be exercised before the agent is ready:

* ``RandomProposer`` - seeded random search over the bounded space (a baseline);
* ``ReplayProposer`` - replays a fixed candidate list (for deterministic tests).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .contracts import KernelContract, ScheduleParams
from .kernels import candidate_id
from .local_repair import LocalRepairParams, identity_rewrites, normalize as normalize_local_repair
from .hard_repair import HardRepairParams, identity_rewrites as hard_identity_rewrites, normalize as normalize_hard_repair
from .diverse_repair import DiverseRepairParams, identity_rewrites as diverse_identity_rewrites, normalize as normalize_diverse_repair
from .exec_domain import ExecRepairParams, identity_rewrites as exec_identity_rewrites, normalize as normalize_exec_repair
from .rewrites import REWRITES

try:
    from typing import Protocol
except ImportError:  # pragma: no cover
    Protocol = object  # type: ignore


@dataclass(frozen=True)
class Candidate:
    kernel: str
    params: ScheduleParams
    rewrites: Tuple[str, ...] = ()
    parent: Optional[str] = None
    rationale: str = ""
    local_repair: Optional[LocalRepairParams] = None
    hard_repair: Optional[HardRepairParams] = None
    diverse_repair: Optional[DiverseRepairParams] = None
    exec_repair: Optional[ExecRepairParams] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_repair", normalize_local_repair(self.local_repair))
        if self.hard_repair is not None:
            object.__setattr__(self, "hard_repair", normalize_hard_repair(self.hard_repair))
            if self.local_repair is not None:
                raise ValueError("local_repair and hard_repair are mutually exclusive")
        if self.diverse_repair is not None:
            object.__setattr__(self, "diverse_repair", normalize_diverse_repair(self.diverse_repair))
            if self.local_repair is not None or self.hard_repair is not None:
                raise ValueError("local_repair, hard_repair and diverse_repair are mutually exclusive")
        if self.exec_repair is not None:
            object.__setattr__(self, "exec_repair", normalize_exec_repair(self.exec_repair))
            if self.local_repair is not None or self.hard_repair is not None or self.diverse_repair is not None:
                raise ValueError("local_repair, hard_repair, diverse_repair and exec_repair are mutually exclusive")

    def id(self, target: str = "") -> str:
        tags = (exec_identity_rewrites(self.rewrites, self.exec_repair) if self.exec_repair is not None
                else diverse_identity_rewrites(self.rewrites, self.diverse_repair) if self.diverse_repair is not None
                else hard_identity_rewrites(self.rewrites, self.hard_repair) if self.hard_repair is not None
                else identity_rewrites(self.rewrites, self.local_repair))
        return candidate_id(self.kernel, self.params, tags, target)

    def to_dict(self) -> Dict[str, Any]:
        value = {
            "kernel": self.kernel,
            "schedule": self.params.to_dict(),
            "rewrites": list(self.rewrites),
            "parent": self.parent,
            "rationale": self.rationale,
        }
        if self.local_repair is not None:
            value["local_repair"] = self.local_repair.to_dict()
        if self.hard_repair is not None:
            value["hard_repair"] = self.hard_repair.to_dict()
        if self.diverse_repair is not None:
            value["diverse_repair"] = self.diverse_repair.to_dict()
        if self.exec_repair is not None:
            value["exec_repair"] = self.exec_repair.to_dict()
        return value

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "Candidate":
        return cls(
            kernel=str(value["kernel"]),
            params=ScheduleParams.from_dict(value["schedule"]),
            rewrites=tuple(value.get("rewrites", ())),
            parent=value.get("parent"),
            rationale=str(value.get("rationale", "")),
            local_repair=value.get("local_repair"),
            hard_repair=value.get("hard_repair"),
            diverse_repair=value.get("diverse_repair"),
            exec_repair=value.get("exec_repair"),
        )


@dataclass
class Feedback:
    """What the proposer is allowed to see about one evaluated candidate.

    The pipeline redacts verifier details by configuration: in A the agent
    never hears from the verifier, in B it only learns that the gate rejected
    the candidate, in C it gets the verdict and diagnostics.
    """

    iteration: int
    candidate: Dict[str, Any]
    candidate_id: str
    accepted: bool
    stage: str
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    numeric: Optional[Dict[str, Any]] = None
    verifier: Optional[Dict[str, Any]] = None
    latency_us: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "candidate": self.candidate,
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "stage": self.stage,
            "diagnostics": self.diagnostics,
            "numeric": self.numeric,
            "verifier": self.verifier,
            "latency_us": self.latency_us,
        }


class Proposer(Protocol):
    name: str

    def propose(
        self, contract: KernelContract, history: Sequence[Feedback], remaining: int
    ) -> Candidate: ...


class RandomProposer:
    """Uniform over schedules; adds one random rewrite with probability ``p_rewrite``."""

    def __init__(self, seed: int = 0, p_rewrite: float = 0.5) -> None:
        self.rng = random.Random(seed)
        self.p_rewrite = p_rewrite
        self.name = "random(seed=%d,p_rewrite=%.2f)" % (seed, p_rewrite)

    def propose(
        self, contract: KernelContract, history: Sequence[Feedback], remaining: int
    ) -> Candidate:
        def key(value: Dict[str, Any]) -> str:
            return json.dumps([value["schedule"], value["rewrites"]], sort_keys=True)

        seen = {key(item.candidate) for item in history}
        candidate = None
        for _ in range(64):
            params = ScheduleParams(
                threads=self.rng.choice(contract.schedule_space["threads"]),
                vector_width=self.rng.choice(contract.schedule_space["vector_width"]),
            )
            rewrites: Tuple[str, ...] = ()
            if self.rng.random() < self.p_rewrite:
                rewrites = (self.rng.choice(sorted(REWRITES)),)
            candidate = Candidate(contract.kernel, params, rewrites, rationale="random sample")
            if key(candidate.to_dict()) not in seen:
                break
        assert candidate is not None
        return candidate


class ReplayProposer:
    """Replays candidates in order (cycling if the budget is larger)."""

    def __init__(self, candidates: Sequence[Candidate], name: str = "replay") -> None:
        if not candidates:
            raise ValueError("ReplayProposer needs at least one candidate")
        self.candidates = list(candidates)
        self.name = name
        self._next = 0

    @classmethod
    def from_jsonl(cls, path: Union[str, Path]) -> "ReplayProposer":
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        candidates = [Candidate.from_dict(item.get("candidate", item)) for item in records]
        return cls(candidates, name="replay(%s)" % Path(path).name)

    def propose(
        self, contract: KernelContract, history: Sequence[Feedback], remaining: int
    ) -> Candidate:
        candidate = self.candidates[self._next % len(self.candidates)]
        self._next += 1
        return candidate
