"""Durable selected-only bounds screening and optional evidence/plan controller."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import traceback

from .diverse_repair import normalize, starting_variant, task_spec, is_adjacent, bounds_screen
from .diverse_feedback import public_feedback, precheck_feedback, observation, state_delta


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value, lines=False):
    text = ("".join(json.dumps(row, sort_keys=True) + "\n" for row in value) if lines
            else json.dumps(value, indent=2) + "\n")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def node_id(value, target):
    node = normalize(value)
    payload = dict(kernel=task_spec(node.task_id)["kernel"], schedule=dict(threads=128, vector_width=1),
                   rewrites=[node.metadata_token], target=target)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def unsafe_key(event):
    return tuple(event[key] for key in ("source_site", "buffer", "access_kind", "index"))


def short_text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 240


class DiverseSession:
    def __init__(self, run_dir, task, evaluate):
        self.run_dir = Path(run_dir).resolve()
        self.config = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        self.task, self.evaluate = task, evaluate
        config = self.config
        if (config.get("profile"), config.get("candidate_budget"), config.get("max_tool_calls"),
                config.get("timeout"), config.get("min_candidates", 0)) != ("diverse_repair", 5, 24, 900, 0):
            raise ValueError("invalid frozen diverse budgets/profile")
        if config.get("arm") not in ("B", "C") or config.get("loop") not in ("simple", "v2"):
            raise ValueError("invalid diverse condition")
        if config.get("condition") != config["arm"] + "_" + config["loop"]:
            raise ValueError("condition does not match feedback/controller factors")
        spec = task_spec(config["task_id"])
        if config.get("workload") != spec["kernel"] or config.get("target") != "sm_75":
            raise ValueError("incorrect diverse task kernel/target")
        expected = dict(threads=128, vector_width=1, rewrites=[],
                        diverse_repair=starting_variant(config["task_id"]).to_dict())
        if config.get("starting_candidate") != expected:
            raise ValueError("incorrect prescribed diverse seed")
        self.private = self.run_dir / "private"
        self.private.mkdir(parents=True, exist_ok=True)
        self.calls_path, self.attempts_path = self.private / "tool_calls.jsonl", self.private / "attempts.jsonl"
        self.rows_path, self.state_path = self.private / "candidates.jsonl", self.private / "state.json"
        self.selection_path = self.private / "selection.json"
        self.checkpoint_path = self.private / "checkpoint.json"
        self.calls, self.attempts, self.saved = read_lines(self.calls_path), read_lines(self.attempts_path), read_lines(self.rows_path)
        self.state = (json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else
                      dict(schema="cakev.diverse-durable/v1", started_utc=now(), revision=0,
                           current_observation_id=None, next_plan_index=0, plans=[]))
        self.selection = json.loads(self.selection_path.read_text(encoding="utf-8")) if self.selection_path.exists() else None
        # One atomic transaction is authoritative. JSONL/state files are readable
        # projections that a crash can leave at different revisions; rebuild them
        # from the checkpoint before accepting another call.
        if self.checkpoint_path.exists():
            checkpoint = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint.get("schema") != "cakev.diverse-checkpoint/v1":
                raise ValueError("unknown diverse checkpoint")
            self.calls, self.attempts, self.saved = checkpoint["calls"], checkpoint["attempts"], checkpoint["candidates"]
            self.state, self.selection = checkpoint["state"], checkpoint["selection"]
        self.lock = threading.RLock()
        self._validate_ledgers()
        for call in self.calls:
            if call["status"] == "running":
                call.update(status="interrupted", error="server restarted before response persistence", finished_utc=now())
        for attempt in self.attempts:
            if attempt["status"] == "running":
                row = next((row for row in self.saved if row["candidate_id"] == attempt["candidate_id"]), None)
                if row is not None:
                    attempt.update(status="evaluated", full_evaluation_iteration=row["iteration"], feedback=deepcopy(row["feedback"]))
                else:
                    attempt.update(status="interrupted", feedback=self._synthetic_feedback(attempt, "interrupted"))
                attempt["finished_utc"] = now()
                self._make_current(attempt)
        accepted = [row for row in self.saved if self._verified(row)]
        if accepted and self.selection is None:
            self._select_success(accepted[0])
        self._validate_selection()
        self.persist()

    def _validate_ledgers(self):
        if len(self.attempts) > 5 or [a["attempt_index"] for a in self.attempts] != list(range(len(self.attempts))):
            raise ValueError("invalid attempt ledger order/count")
        if len({a["candidate_id"] for a in self.attempts}) != len(self.attempts):
            raise ValueError("duplicate distinct attempt identity")
        if [row["iteration"] for row in self.saved] != list(range(len(self.saved))):
            raise ValueError("invalid full-evaluation order")
        rows = {row["candidate_id"]: row for row in self.saved}
        if len(rows) != len(self.saved):
            raise ValueError("duplicate evaluated node")
        evaluated = {}
        for index, attempt in enumerate(self.attempts):
            node = normalize(attempt["diverse_repair"])
            if node.task_id != self.config["task_id"] or node_id(node, self.config["target"]) != attempt["candidate_id"]:
                raise ValueError("attempt identity changed")
            parent = attempt["parent_candidate_id"]
            if index == 0:
                if parent is not None or node.to_dict() != self.config["starting_candidate"]["diverse_repair"]:
                    raise ValueError("saved seed changed")
            elif parent not in evaluated or not is_adjacent(evaluated[parent], node):
                raise ValueError("saved parent was not fully evaluated before attempt")
            if attempt["candidate_id"] in rows:
                row = rows[attempt["candidate_id"]]
                candidate = row["candidate"]
                if (candidate.get("diverse_repair") != node.to_dict() or candidate.get("parent") != parent
                        or candidate.get("schedule") != dict(threads=128, vector_width=1) or candidate.get("rewrites") != []):
                    raise ValueError("saved candidate differs from attempt")
                evaluated[attempt["candidate_id"]] = node
        if set(rows) - {a["candidate_id"] for a in self.attempts}:
            raise ValueError("full evaluation has no charged attempt")
        charged = [c for c in self.calls if c.get("candidate_budget_charged")]
        if len(charged) != len(self.attempts):
            raise ValueError("attempt and tool-charge ledgers disagree")
        if sum(c.get("budget_charged", False) for c in self.calls) > 24:
            raise ValueError("charged tool cap exceeded")
        ids = {a["feedback"]["observation"]["observation_id"] for a in self.attempts if a.get("feedback")}
        if self.state["current_observation_id"] is not None and self.state["current_observation_id"] not in ids:
            raise ValueError("current observation absent from durable ledger")
        plans = self.state["plans"]
        if len({p["id"] for p in plans}) != len(plans) or sum(p["status"] == "pending" for p in plans) > 8:
            raise ValueError("invalid persisted queue")
        for plan in plans:
            parent = rows.get(plan["parent_candidate_id"])
            if parent is None or not is_adjacent(parent["candidate"]["diverse_repair"], plan["diverse_repair"]):
                raise ValueError("persisted plan lacks legal evaluated parent")
            if not set(plan["evidence_refs"]) <= ids or not short_text(plan["hypothesis"]):
                raise ValueError("persisted plan has invalid evidence/hypothesis")

    @staticmethod
    def _verified(row):
        return (row.get("accepted") is True and (row.get("numeric") or {}).get("passed") is True
                and (row.get("verifier") or {}).get("verdict") == "equivalent")

    def _validate_selection(self):
        if self.selection is None:
            return
        accepted = [row for row in self.saved if self._verified(row)]
        if self.selection["outcome"] == "selected":
            if not accepted or accepted[0]["candidate_id"] != self.selection["candidate_id"]:
                raise ValueError("saved success is not the first verified repair")
            first = next(a for a in self.attempts if a["candidate_id"] == accepted[0]["candidate_id"])
            if first["attempt_index"] != len(self.attempts) - 1:
                raise ValueError("attempt occurred after first verified repair")
        elif self.selection["outcome"] != "no_accepted_candidate" or accepted or not self._exhausted():
            raise ValueError("saved null selection is not justified")

    def _elapsed(self):
        return max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(self.state["started_utc"])).total_seconds())

    def budget(self):
        return dict(budget_left=5 - len(self.attempts), candidate_attempts=len(self.attempts),
                    tool_calls_left=max(0, 24 - sum(c.get("budget_charged", False) for c in self.calls)),
                    completed_candidates=len(self.saved), full_evaluations=sum(c.get("full_evaluation_charged", False) for c in self.calls),
                    prechecks=sum(c.get("precheck_charged", False) for c in self.calls),
                    time_remaining_s=max(0.0, 900 - self._elapsed()), completed=self.selection is not None)

    def _exhausted(self):
        budget = self.budget()
        return ("attempt_budget_exhausted" if budget["budget_left"] == 0 else
                "tool_budget_exhausted" if budget["tool_calls_left"] == 0 else
                "time_budget_exhausted" if budget["time_remaining_s"] == 0 else None)

    def _observation(self, observation_id):
        return next((a["feedback"]["observation"] for a in self.attempts if a.get("feedback")
                     and a["feedback"]["observation"]["observation_id"] == observation_id), None)

    def _make_current(self, attempt):
        self.state["revision"] += 1
        self.state["current_observation_id"] = attempt["feedback"]["observation"]["observation_id"]

    def persist(self):
        atomic(self.checkpoint_path, dict(schema="cakev.diverse-checkpoint/v1", calls=self.calls,
            attempts=self.attempts, candidates=self.saved, state=self.state, selection=self.selection))
        atomic(self.calls_path, self.calls, lines=True)
        atomic(self.attempts_path, self.attempts, lines=True)
        atomic(self.rows_path, self.saved, lines=True)
        atomic(self.state_path, self.state)
        if self.selection is not None:
            atomic(self.selection_path, self.selection)
        atomic(self.private / "summary.json", dict(profile="diverse_repair", task_id=self.config["task_id"],
            condition=self.config["condition"], outcome=self.selection["outcome"] if self.selection else "incomplete",
            selected_candidate_id=self.selection["candidate_id"] if self.selection else None, **self.budget()))

    def call(self, name, arguments):
        with self.lock:
            start = time.perf_counter()
            previous = self.state["current_observation_id"]
            before_plans = deepcopy(self.state["plans"])
            call = dict(sequence=len(self.calls), name=name, arguments=deepcopy(arguments), response=None,
                        status="running", started_utc=now(), finished_utc=None, elapsed_s=None, error=None,
                        budget_charged=self.budget()["tool_calls_left"] > 0, candidate_budget_charged=False,
                        full_evaluation_charged=False, precheck_charged=False, cache_hit=False)
            self.calls.append(call)
            self.persist()
            try:
                if name != "finish" and not call["budget_charged"]:
                    response = {"error": "tool_budget_exhausted"}
                elif name != "finish" and self._elapsed() >= 900:
                    response = {"error": "time_budget_exhausted"}
                else:
                    response = self._dispatch(name, arguments, call)
                call.update(response=response, status="completed")
            except BaseException as exc:
                call.update(status="error", error=traceback.format_exc(),
                            response={"error": "tool_error", "message": type(exc).__name__})
                if not isinstance(exc, Exception):
                    raise
            finally:
                response = dict(call["response"] or {"error": "interrupted"}, **self.budget())
                if self.config["loop"] == "v2":
                    response["state_delta"] = state_delta(self.state["revision"],
                        self._observation(self.state["current_observation_id"]), previous, before_plans, self.state["plans"])
                call.update(response=response, finished_utc=now(), elapsed_s=time.perf_counter() - start)
                self.persist()
            return deepcopy(call["response"])

    def _dispatch(self, name, arguments, call):
        if name == "describe_task":
            return deepcopy(self.task)
        if name == "list_candidates":
            value = dict(candidates=[deepcopy(r["feedback"]) for r in self.saved],
                         attempts=[deepcopy(a["feedback"]) for a in self.attempts if a.get("feedback")])
            if self.config["loop"] == "v2":
                value["plans"] = deepcopy(self.state["plans"])
            return value
        if name == "finish":
            return self._finish(arguments.get("candidate_id"))
        if name != "submit_candidate":
            return {"error": "unknown_tool"}
        if self.selection:
            return {"error": "run_completed", "selected": self.selection["candidate_id"]}
        failure, node, parent = self._validate_submission(arguments)
        if failure:
            return failure
        plans, failure = self._updated_plans(arguments, node)
        if failure:
            return failure
        cid = node_id(node, self.config["target"])
        old = next((a for a in self.attempts if a["candidate_id"] == cid), None)
        if old is not None:
            call["cache_hit"] = True
            self.state["plans"] = plans
            self._mark_plans(node, old["attempt_index"])
            self._make_current(old)
            return deepcopy(old["feedback"])
        if len(self.attempts) >= 5:
            return {"error": "candidate_budget_exhausted"}
        index = len(self.attempts)
        seed = index == 0
        parent_attempt = next((a for a in self.attempts if parent and a["candidate_id"] == parent["candidate_id"]), None)
        attempt = dict(attempt_index=index, candidate_id=cid, diverse_repair=node.to_dict(),
            parent_candidate_id=arguments.get("parent_candidate_id"), rationale=arguments["rationale"],
            status="running", full_evaluation_iteration=None,
            precheck=dict(candidate=None, parent=deepcopy(parent_attempt["precheck"]["candidate"]) if parent_attempt else None,
                          new_unsafe_accesses=[], blocked=False, seed_bypass=seed),
            started_utc=now(), finished_utc=None, elapsed_s=None, evaluation_elapsed_s=None, feedback=None)
        self.attempts.append(attempt)
        self.state["plans"] = plans
        self._mark_plans(node, index)
        call.update(candidate_budget_charged=True, precheck_charged=True)
        self.persist()
        start = time.perf_counter()
        try:
            screen = bounds_screen(node)
            before = {unsafe_key(event) for event in (attempt["precheck"]["parent"] or {}).get("unsafe_accesses", [])}
            new_unsafe = [event for event in screen["unsafe_accesses"] if unsafe_key(event) not in before]
            attempt["precheck"].update(candidate=screen, new_unsafe_accesses=new_unsafe,
                                      blocked=bool(new_unsafe) and not seed)
            self.persist()
            if attempt["precheck"]["blocked"]:
                attempt.update(status="blocked", feedback=self._synthetic_feedback(attempt, "bounds_blocked"))
            else:
                call["full_evaluation_charged"] = True
                self.persist()
                evaluated_start = time.perf_counter()
                try:
                    row, feedback = self.evaluate(arguments, len(self.saved))
                finally:
                    attempt["evaluation_elapsed_s"] = time.perf_counter() - evaluated_start
                candidate = row["candidate"]
                if (row["candidate_id"] != cid or candidate.get("diverse_repair") != node.to_dict()
                        or candidate.get("parent") != arguments.get("parent_candidate_id")
                        or candidate.get("schedule") != dict(threads=128, vector_width=1)
                        or candidate.get("rewrites") != [] or row["iteration"] != len(self.saved)):
                    raise ValueError("evaluation changed identity, schedule or provenance")
                if row.get("accepted") is True and not self._verified(row):
                    raise ValueError("acceptance lacks numeric pass and actual equivalence")
                feedback = public_feedback(feedback, self.config["arm"])
                if (feedback["candidate_id"] != cid or feedback["candidate"] != candidate
                        or feedback["accepted"] != row["accepted"] or feedback["numeric"] != row["numeric"]
                        or (self._verified(row) != ((feedback.get("verifier") or {}).get("gate") == "passed"))):
                    raise ValueError("public feedback differs from pipeline evidence")
                feedback["precheck"] = precheck_feedback(attempt["precheck"])
                feedback["observation"] = observation(feedback, index)
                self.saved.append({**row, "feedback": feedback})
                attempt.update(status="evaluated", full_evaluation_iteration=row["iteration"], feedback=feedback)
                if self._verified(row):
                    self._select_success(row)
            self._make_current(attempt)
        except BaseException:
            attempt.update(status="error", feedback=self._synthetic_feedback(attempt, "evaluation_error"))
            self._make_current(attempt)
            raise
        finally:
            attempt.update(finished_utc=now(), elapsed_s=time.perf_counter() - start)
            self.persist()
        response = deepcopy(attempt["feedback"])
        if self.selection:
            response.update(selected=self.selection["candidate_id"], outcome=self.selection["outcome"])
        return response

    def _validate_submission(self, arguments):
        if set(arguments) - {"diverse_repair", "parent_candidate_id", "rationale", "plan_id", "queue_updates", "review"}:
            return {"error": "unknown_submission_fields"}, None, None
        if not short_text(arguments.get("rationale")):
            return {"error": "rationale_must_be_nonempty_at_most_240_chars"}, None, None
        try:
            node = normalize(arguments.get("diverse_repair"))
            if node is None or node.task_id != self.config["task_id"]:
                raise ValueError("wrong task")
        except (TypeError, ValueError):
            return {"error": "invalid_diverse_repair"}, None, None
        parent = next((row for row in self.saved if row["candidate_id"] == arguments.get("parent_candidate_id")), None)
        if not self.attempts:
            if arguments.get("parent_candidate_id") is not None or node.to_dict() != self.config["starting_candidate"]["diverse_repair"]:
                return {"error": "prescribed_seed_required"}, None, None
        elif parent is None or not is_adjacent(parent["candidate"]["diverse_repair"], node):
            return {"error": "fully_evaluated_adjacent_parent_required"}, None, None
        if self.config["loop"] == "simple" or not self.attempts:
            if any(arguments.get(key) is not None for key in ("review", "queue_updates", "plan_id")):
                return {"error": "planning_fields_must_be_null"}, None, None
        else:
            review = arguments.get("review")
            if not isinstance(review, dict) or set(review) != {"state_revision", "acknowledged", "decision", "reason"}:
                return {"error": "evidence_review_required"}, None, None
            if (type(review["state_revision"]) is not int or review["state_revision"] != self.state["revision"]
                    or review["decision"] not in ("continue", "backtrack", "switch") or not short_text(review["reason"])):
                return {"error": "stale_or_invalid_review"}, None, None
            expected = {self.state["current_observation_id"], parent["feedback"]["observation"]["observation_id"]}
            ack = review["acknowledged"]
            if (not isinstance(ack, list) or len(ack) != len(expected)
                    or any(not isinstance(item, dict) or set(item) != {"observation_id", "observed_status"} for item in ack)
                    or any(not isinstance(item["observation_id"], str) or not isinstance(item["observed_status"], str) for item in ack)
                    or {item["observation_id"] for item in ack} != expected
                    or any(item["observed_status"] != self._observation(item["observation_id"])["status"] for item in ack)):
                return {"error": "review_must_match_latest_and_parent_observations"}, None, None
        return None, node, parent

    def _updated_plans(self, arguments, selected_node):
        plans = deepcopy(self.state["plans"])
        if self.config["loop"] == "simple" or not self.attempts:
            return plans, None
        plan_id = arguments.get("plan_id")
        if plan_id is not None:
            plan = next((p for p in plans if p["id"] == plan_id and p["status"] == "pending"), None)
            if plan is None or plan["diverse_repair"] != selected_node.to_dict() or plan["parent_candidate_id"] != arguments["parent_candidate_id"]:
                return None, {"error": "selected_plan_must_match_candidate_and_parent"}
        updates = arguments.get("queue_updates")
        if updates is None:
            return plans, None
        if not isinstance(updates, dict) or set(updates) != {"add", "discard"} or not isinstance(updates["add"], list) or not isinstance(updates["discard"], list):
            return None, {"error": "invalid_queue_updates"}
        if any(not isinstance(pid, str) for pid in updates["discard"]) or len(set(updates["discard"])) != len(updates["discard"]):
            return None, {"error": "invalid_discard_ids"}
        revision = self.state["revision"] + 1
        for pid in updates["discard"]:
            plan = next((p for p in plans if p["id"] == pid and p["status"] == "pending"), None)
            if plan is None or pid == plan_id:
                return None, {"error": "discard_requires_unselected_pending_plan"}
            plan.update(status="discarded", updated_revision=revision)
        existing_ids = {a["feedback"]["observation"]["observation_id"] for a in self.attempts if a.get("feedback")}
        next_index = self.state["next_plan_index"]
        for item in updates["add"]:
            if (not isinstance(item, dict) or set(item) != {"parent_candidate_id", "diverse_repair", "hypothesis", "evidence_refs"}
                    or not short_text(item["hypothesis"])):
                return None, {"error": "invalid_queued_hypothesis"}
            try:
                node = normalize(item["diverse_repair"])
                parent = next((r for r in self.saved if r["candidate_id"] == item["parent_candidate_id"]), None)
                valid = node is not None and parent is not None and is_adjacent(parent["candidate"]["diverse_repair"], node)
            except (TypeError, ValueError):
                valid = False
            refs = item["evidence_refs"]
            if (not valid or not isinstance(refs, list) or not refs or any(not isinstance(x, str) for x in refs)
                    or len(set(refs)) != len(refs) or not set(refs) <= existing_ids):
                return None, {"error": "queued_plan_requires_evaluated_parent_and_public_evidence"}
            if any(p["status"] == "pending" and p["diverse_repair"] == node.to_dict() and p["parent_candidate_id"] == item["parent_candidate_id"] for p in plans):
                return None, {"error": "duplicate_pending_plan"}
            plans.append(dict(id=f"plan-{next_index:03d}", parent_candidate_id=item["parent_candidate_id"],
                diverse_repair=node.to_dict(), hypothesis=item["hypothesis"], evidence_refs=list(refs),
                status="pending", created_revision=revision, updated_revision=revision))
            next_index += 1
        pending_after_choice = sum(p["status"] == "pending" and p["diverse_repair"] != selected_node.to_dict() for p in plans)
        if pending_after_choice > 8:
            return None, {"error": "pending_queue_limit_8"}
        return plans, None

    def _mark_plans(self, node, index):
        for plan in self.state["plans"]:
            if plan["status"] == "pending" and plan["diverse_repair"] == node.to_dict():
                plan.update(status="attempted", updated_revision=self.state["revision"] + 1, attempt_index=index)
        self.state["next_plan_index"] = max([int(p["id"].split("-")[1]) + 1 for p in self.state["plans"]] + [0])

    def _synthetic_feedback(self, attempt, status):
        candidate = dict(kernel=self.config["workload"], schedule=dict(threads=128, vector_width=1), rewrites=[],
                         diverse_repair=deepcopy(attempt["diverse_repair"]), parent=attempt["parent_candidate_id"],
                         rationale=attempt["rationale"])
        feedback = dict(iteration=None, candidate=candidate, candidate_id=attempt["candidate_id"], accepted=False,
                        stage="bounds_precheck" if status == "bounds_blocked" else "evaluation", diagnostics=[],
                        numeric=None, verifier=None, latency_us=None, precheck=precheck_feedback(attempt["precheck"]))
        feedback["observation"] = observation(feedback, attempt["attempt_index"], status)
        return feedback

    def _select_success(self, row):
        if self.selection is not None:
            raise ValueError("success selection is already final")
        attempt = next(a for a in self.attempts if a["candidate_id"] == row["candidate_id"])
        self.selection = dict(candidate_id=row["candidate_id"], selected_iteration=row["iteration"],
            selected_attempt_index=attempt["attempt_index"], completed=True, outcome="selected", selected_utc=now(),
            stop_reason="first_verified_repair", ground_truth_correct=row.get("ground_truth_correct"), verifier=row["verifier"])

    def _finish(self, candidate_id):
        if self.selection:
            if candidate_id != self.selection["candidate_id"]:
                return {"error": "run_completed", "selected": self.selection["candidate_id"]}
            return dict(selected=candidate_id, completed=True, outcome=self.selection["outcome"], stop_reason=self.selection["stop_reason"])
        if candidate_id is not None:
            return {"error": "no_verified_candidate"}
        reason = self._exhausted()
        if reason is None:
            return {"error": "budget_remaining_run_incomplete"}
        self.selection = dict(candidate_id=None, selected_iteration=None, selected_attempt_index=None,
            completed=True, outcome="no_accepted_candidate", stop_reason=reason, selected_utc=now(),
            ground_truth_correct=None, verifier=None)
        return dict(selected=None, completed=True, outcome="no_accepted_candidate", stop_reason=reason)
