from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .pipeline import CandidateResult


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


class RunStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self.config = json.loads((self.run_dir / "run.json").read_text())
        self.public = self.run_dir / "public"
        self.private = self.run_dir / "private"
        self.public.mkdir(parents=True, exist_ok=True)
        self.private.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.private / "ledger.jsonl"
        self.candidates_path = self.private / "candidates.jsonl"
        # The agent may restart the server process, so restore the counters from disk.
        self.candidates = {record["key"]: record for record in _read_jsonl(self.candidates_path)}
        self.tool_calls = len(_read_jsonl(self.ledger_path))

    @property
    def candidate_budget_left(self) -> int:
        return self.config["candidate_budget"] - len(self.candidates)

    @property
    def tool_calls_left(self) -> int:
        return self.config["max_tool_calls"] - self.tool_calls

    def log_call(self, tool: str, arguments: dict, response: dict, seconds: float) -> None:
        self.tool_calls += 1
        _append_jsonl(
            self.ledger_path,
            {
                "time": time.time(),
                "tool": tool,
                "arguments": arguments,
                "response": response,
                "seconds": round(seconds, 4),
            },
        )

    def candidate_dir(self, key: str) -> Path:
        return self.private / "candidates" / key

    def save_candidate(
        self,
        key: str,
        result: CandidateResult,
        rationale: str,
        feedback: dict,
        visible: tuple[str, ...],
    ) -> dict:
        record = {
            "key": key,
            "index": len(self.candidates) + 1,
            "time": time.time(),
            "digest": result.digest,
            "params": result.params,
            "rationale": rationale,
            "accepted": feedback["accepted"],
            "rejected_at": feedback["rejected_at"],
            "stages": {name: stage.to_dict() for name, stage in result.stages.items()},
            "feedback": feedback,
        }
        self.candidates[key] = record
        _append_jsonl(self.candidates_path, record)
        self._publish(key, result, rationale, feedback, visible)
        return record

    def _publish(
        self,
        key: str,
        result: CandidateResult,
        rationale: str,
        feedback: dict,
        visible: tuple[str, ...],
    ) -> None:
        # Copy only files from visible stages into public/; everything else stays in private/.
        target = self.public / "candidates" / key
        target.mkdir(parents=True, exist_ok=True)
        for name in visible:
            for filename in result.stages[name].artifacts.values():
                shutil.copy2(self.candidate_dir(key) / filename, target / filename)
        (target / "params.json").write_text(
            json.dumps({"params": result.params, "rationale": rationale}, indent=2)
        )
        (target / "feedback.json").write_text(json.dumps(feedback, indent=2))

    def resolve_public(self, relative: str) -> Path:
        path = (self.public / relative).resolve()
        if not path.is_relative_to(self.public):
            raise ValueError("path is outside the readable directory: %s" % relative)
        return path
