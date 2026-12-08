"""Durable state for the four-condition three-store repair experiment."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import traceback
from types import SimpleNamespace


def _now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _read_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _candidate_key(arguments):
    key = arguments["threads"], arguments["vector_width"], tuple(arguments["rewrites"])
    local = arguments.get("hard_repair")
    if local is not None:
        key += (tuple(local[field] for field in ("cut0", "cut1", "offset1", "offset2", "cut2", "guard")),)
    return key


def _row_key(row):
    return _candidate_key({**row["candidate"]["schedule"], "rewrites": row["candidate"]["rewrites"],
                           "hard_repair": row["candidate"].get("hard_repair")})


def records_for_summary(rows):
    """Restore the fields used by Pipeline.summarize, including pre-restart rows."""
    return [SimpleNamespace(
        iteration=row["iteration"], accepted=row["accepted"], stage=row["stage"],
        ground_truth_correct=row["ground_truth_correct"], timing=row.get("timing"),
        wall_s=row["wall_s"], verifier_gating=row["verifier_gating"],
        verified=(row.get("verifier") or {}).get("verdict") == "equivalent",
        export=SimpleNamespace(candidate_id=row["candidate_id"]),
    ) for row in rows]


from .loop_feedback import public_feedback, evidence_state


class LoopSession:
    def __init__(self, run_dir, task, evaluate, summarize):
        self.run_dir = Path(run_dir).resolve()
        self.config = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        self.private = self.run_dir / "private"
        self.private.mkdir(parents=True, exist_ok=True)
        self.ledger = self.private / "candidates.jsonl"
        self.calls_path = self.private / "tool_calls.jsonl"
        self.selection_path = self.private / "selection.json"
        self.saved, self.calls = _read_lines(self.ledger), _read_lines(self.calls_path)
        self.selection = json.loads(self.selection_path.read_text(encoding="utf-8")) if self.selection_path.exists() else None
        self.task, self.evaluate, self.summarize = task, evaluate, summarize
        self.limit = int(self.config["candidate_budget"])
        self.tool_limit = int(self.config.get("max_tool_calls", max(32, self.limit * 8)))
        self.minimum = int(self.config.get("min_candidates", 1))
        self.starting_candidate = self.config.get("starting_candidate")
        self.is_hard_repair = self.config.get("profile") == "loop_repair"
        if self.config.get("profile") != "loop_repair" or self.config.get("loop") not in ("old", "new") or self.config["arm"] not in ("B", "C") or not 1 <= self.minimum <= self.limit or self.tool_limit < 1:
            raise ValueError("invalid agent run budget/arm")
        if len({_row_key(row) for row in self.saved}) != len(self.saved):
            raise ValueError("duplicate candidates in durable ledger")
        if self.is_hard_repair:
            from .hard_repair import starting_variant
            expected = dict(threads=128, vector_width=1, rewrites=[],
                            hard_repair=starting_variant(self.config["repair_case"]).to_dict())
            if self.starting_candidate != expected or (self.limit, self.minimum, self.tool_limit) != (5, 5, 24):
                raise ValueError("invalid local repair seed or frozen budgets")
            self._validate_saved_hard_graph()
        self.current_candidate_id = next((c["response"]["candidate_id"] for c in reversed(self.calls)
            if c.get("name") == "submit_candidate" and c.get("status") == "completed"
            and isinstance(c.get("response"), dict) and c["response"].get("candidate_id")),
            self.saved[-1]["candidate_id"] if self.saved else None)
        self.lock = threading.RLock()
        for call in self.calls:
            if call["status"] == "running":
                call.update(status="interrupted", error="server restarted before the tool response was saved",
                            finished_utc=_now(), elapsed_s=None)
        self._save_calls()
        if self.selection:
            if self.selection.get("outcome") == "no_accepted_candidate":
                if (self.config.get("profile") not in ("loop_repair",) or self.selection.get("candidate_id") is not None
                        or any(r["accepted"] for r in self.saved) or self._used_candidates() < self.limit
                        or len(self.saved) < self.minimum):
                    raise ValueError("saved no-selection outcome is not justified")
            else:
                selected = next((r for r in self.saved if r["candidate_id"] == self.selection["candidate_id"] and r["accepted"]), None)
                if selected is None:
                    raise ValueError("saved selection does not identify an accepted candidate")
                if self.selection["ground_truth_correct"] != selected["ground_truth_correct"] or self.selection["verifier"] != selected["verifier"]:
                    raise ValueError("saved selection differs from the candidate ledger")
                if self.is_hard_repair:
                    best = min((row for row in self.saved if row["accepted"]),
                               key=lambda row: (row["timing"]["median_us"], row["iteration"]))
                    if len(self.saved) != self.minimum or selected["candidate_id"] != best["candidate_id"]:
                        raise ValueError("saved local selection violates budget or selection rule")
        self.persist()

    def _validate_saved_hard_graph(self):
        """A restart must preserve the same seed and evaluated parent graph."""
        from .hard_repair import HardRepairParams, is_adjacent
        parents = {}
        for index, row in enumerate(self.saved):
            candidate = row["candidate"]
            local = HardRepairParams.from_dict(candidate.get("hard_repair"))
            if candidate["schedule"] != dict(threads=128, vector_width=1) or candidate["rewrites"]:
                raise ValueError("saved local candidate changes the fixed implementation")
            parent = candidate.get("parent")
            if index == 0:
                if _row_key(row) != _candidate_key(self.starting_candidate) or parent is not None:
                    raise ValueError("saved local seed is not the prescribed starting candidate")
            elif parent not in parents or not is_adjacent(parents[parent], local):
                raise ValueError("saved local candidate has an invalid parent edit")
            parents[row["candidate_id"]] = local

    def _validate_hard_submission(self, arguments):
        """Validate the edit before charging or consulting a cached candidate."""
        from .hard_repair import HardRepairParams, is_adjacent
        if (type(arguments.get("threads")) is not int or arguments["threads"] != 128
                or type(arguments.get("vector_width")) is not int or arguments["vector_width"] != 1):
            return {"error": "fixed_schedule_required"}
        if arguments.get("rewrites") != []:
            return {"error": "legacy_rewrites_forbidden"}
        try:
            local = HardRepairParams.from_dict(arguments.get("hard_repair"))
        except (TypeError, ValueError) as exc:
            return {"error": "invalid_hard_repair", "message": str(exc)}
        parent_id = arguments.get("parent_candidate_id")
        if not self.saved:
            if _candidate_key(arguments) != _candidate_key(self.starting_candidate):
                return {"error": "starting_candidate_required", "starting_candidate": self.starting_candidate}
            if parent_id is not None:
                return {"error": "seed_parent_must_be_null"}
        else:
            if not isinstance(parent_id, str) or not parent_id:
                return {"error": "parent_candidate_required"}
            parent = next((row for row in self.saved if row["candidate_id"] == parent_id), None)
            if parent is None:
                return {"error": "unknown_parent_candidate"}
            if not is_adjacent(parent["candidate"]["hard_repair"], local):
                return {"error": "single_parameter_edit_required"}
        return self._validate_comparison(arguments)

    def _validate_comparison(self, arguments):
        from .hard_repair import HardRepairParams, is_adjacent
        comparison = arguments.get("comparison")
        if self.config["loop"] == "old" or not self.saved:
            return None if comparison is None else {"error": "comparison_must_be_null"}
        if not isinstance(comparison, dict) or set(comparison) != {"alternatives", "selected", "reason"}:
            return {"error": "two_alternative_comparison_required"}
        options = comparison["alternatives"]
        def short_text(value):
            return isinstance(value, str) and bool(value.strip()) and len(value) <= 1000
        if (not isinstance(options, list) or len(options) != 2
                or type(comparison["selected"]) is not int or comparison["selected"] not in (0, 1)
                or not short_text(comparison["reason"])):
            return {"error": "invalid_comparison"}
        nodes = []
        for option in options:
            if (not isinstance(option, dict) or set(option) !=
                    {"parent_candidate_id", "hard_repair", "target", "prediction", "risk"}
                    or not all(short_text(option[key]) for key in ("target", "prediction", "risk"))):
                return {"error": "invalid_alternative"}
            try:
                node = HardRepairParams.from_dict(option["hard_repair"])
            except (TypeError, ValueError):
                return {"error": "invalid_alternative_parameters"}
            parent = next((row for row in self.saved if row["candidate_id"] == option["parent_candidate_id"]), None)
            if parent is None or not is_adjacent(parent["candidate"]["hard_repair"], node):
                return {"error": "alternative_requires_evaluated_adjacent_parent"}
            nodes.append(node)
        if nodes[0] == nodes[1]:
            return {"error": "alternatives_must_be_different_nodes"}
        selected = options[comparison["selected"]]
        if (selected["hard_repair"] != arguments["hard_repair"]
                or selected["parent_candidate_id"] != arguments.get("parent_candidate_id")):
            return {"error": "submission_must_match_selected_alternative"}
        return None

    def _with_state(self, response):
        if self.config["loop"] == "new":
            return {**response, "evidence_state": evidence_state(
                [row["feedback"] for row in self.saved], self.config["arm"], self.current_candidate_id)}
        return response

    def _write_lines(self, path, rows):
        _atomic_text(path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

    def _save_calls(self):
        self._write_lines(self.calls_path, self.calls)

    def _used_candidates(self):
        keys = {_row_key(row) for row in self.saved}
        keys.update(_candidate_key(c["arguments"]) for c in self.calls if c.get("candidate_budget_charged"))
        return len(keys)

    def budget(self):
        return {
            "budget_left": self.limit - self._used_candidates(),
            "tool_calls_left": max(0, self.tool_limit - sum(c["budget_charged"] for c in self.calls)),
            "min_candidates": self.minimum, "completed_candidates": len(self.saved),
            "completed": self.selection is not None,
        }

    def persist(self):
        summary = self.summarize(self.saved)
        summary["best_observed_candidate_id"] = summary.pop("selected_candidate_id")
        summary["best_observed_candidate_correct"] = summary.pop("selected_candidate_correct")
        summary["selected_candidate_id"] = self.selection["candidate_id"] if self.selection else None
        summary["selected_candidate_correct"] = self.selection["ground_truth_correct"] if self.selection else None
        summary["outcome"] = self.selection.get("outcome", "selected") if self.selection else "incomplete"
        summary.update(kernel=self.config["workload"], target=self.config["target"], study="agent",
                       shape=127, candidate_budget_used=self._used_candidates(), **self.budget())
        _atomic_text(self.private / "summary.json", json.dumps(summary, indent=2) + "\n")

    def call(self, name, arguments):
        """Persist a pending call before executing it; serialize GPU evaluation."""
        with self.lock:
            started = time.perf_counter()
            charged = self.budget()["tool_calls_left"] > 0
            call = dict(sequence=len(self.calls), name=name, arguments=arguments,
                        response=None, status="running", started_utc=_now(), finished_utc=None,
                        elapsed_s=None, error=None, budget_charged=charged,
                        candidate_budget_charged=False)
            self.calls.append(call)
            self._save_calls()
            try:
                if not charged and name != "finish":
                    response = {"error": "tool_budget_exhausted", "message": "Use finish to select an accepted candidate."}
                else:
                    response = self._dispatch(name, arguments, call)
                call.update(response=response, status="completed")
            except BaseException as exc:
                call.update(status="error", error=traceback.format_exc(),
                            response={"error": "tool_error", "message": type(exc).__name__})
                if not isinstance(exc, Exception):
                    raise
            finally:
                call.update(finished_utc=_now(), elapsed_s=time.perf_counter() - started)
                self._save_calls()
                self.persist()
            return call["response"]

    def _dispatch(self, name, arguments, call):
        if name == "describe_task":
            return self._with_state({**self.task, **self.budget()})
        if name == "list_candidates":
            return self._with_state({"candidates": [public_feedback(r["feedback"], self.config["arm"]) for r in self.saved], **self.budget()})
        if name == "finish":
            return self._finish(arguments["candidate_id"])
        if name != "submit_candidate":
            return {"error": "unknown_tool"}
        if self.selection:
            return {"error": "run_completed", "selected": self.selection["candidate_id"]}
        failure = self._validate_hard_submission(arguments)
        if failure:
            return failure
        key = _candidate_key(arguments)
        if not self.saved and self.starting_candidate and key != _candidate_key(self.starting_candidate):
            return {"error": "starting_candidate_required", "starting_candidate": self.starting_candidate}
        for old in self.saved:
            if _row_key(old) == key:
                self.current_candidate_id = old["candidate_id"]
                return self._with_state(public_feedback(old["feedback"], self.config["arm"]))
        if any(c is not call and c.get("candidate_budget_charged") and _candidate_key(c["arguments"]) == key for c in self.calls):
            return {"error": "candidate_incomplete", "message": "A previous evaluation failed or was interrupted; its budget remains used."}
        if self._used_candidates() >= self.limit:
            return {"error": "candidate_budget_exhausted"}
        call["candidate_budget_charged"] = True
        self._save_calls()
        # The candidate ledger numbers completed evaluations consecutively;
        # failed/interrupted attempts retain their separate durable budget charge.
        row, feedback = self.evaluate(arguments, len(self.saved))
        if self.is_hard_repair and (_row_key(row) != key or row["candidate"].get("parent") != arguments.get("parent_candidate_id")):
            raise ValueError("evaluation changed the local candidate or parent provenance")
        feedback = public_feedback(feedback, self.config["arm"])
        updated = self.saved + [{**row, "feedback": feedback}]
        self._write_lines(self.ledger, updated)
        self.saved = updated
        self.current_candidate_id = feedback["candidate_id"]
        return self._with_state(feedback)

    def _finish(self, candidate_id):
        if self.selection:
            if candidate_id == self.selection["candidate_id"]:
                return {"selected": candidate_id, "completed": True, "outcome": self.selection.get("outcome", "selected")}
            return {"error": "run_completed", "selected": self.selection["candidate_id"]}
        if len(self.saved) < self.minimum:
            return {"error": "minimum_candidates_not_met", "minimum": self.minimum}
        if candidate_id is None and self.config.get("profile") in ("loop_repair",):
            if any(row["accepted"] for row in self.saved):
                return {"error": "select_an_accepted_candidate"}
            if self._used_candidates() < self.limit:
                return {"error": "candidate_budget_remaining", "budget_left": self.budget()["budget_left"]}
            selection = {"candidate_id": None, "ground_truth_correct": None, "verifier": None,
                         "selected_iteration": None, "completed": True, "selected_utc": _now(),
                         "outcome": "no_accepted_candidate"}
            _atomic_text(self.selection_path, json.dumps(selection, indent=2) + "\n")
            self.selection = selection
            return {"selected": None, "completed": True, "outcome": "no_accepted_candidate"}
        item = next((r for r in self.saved if r["candidate_id"] == candidate_id and r["accepted"]), None)
        if item is None:
            return {"error": "select_an_accepted_candidate"}
        if self.is_hard_repair:
            best = min((row for row in self.saved if row["accepted"]),
                       key=lambda row: (row["timing"]["median_us"], row["iteration"]))
            if candidate_id != best["candidate_id"]:
                return {"error": "select_fastest_accepted_candidate", "candidate_id": best["candidate_id"]}
        selection = {"candidate_id": candidate_id, "ground_truth_correct": item["ground_truth_correct"],
                     "verifier": item["verifier"], "selected_iteration": item["iteration"],
                     "completed": True, "selected_utc": _now(), "outcome": "selected"}
        _atomic_text(self.selection_path, json.dumps(selection, indent=2) + "\n")
        self.selection = selection
        return {"selected": candidate_id, "completed": True, "outcome": "selected"}
