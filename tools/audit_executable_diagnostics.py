"""Independent CPU audit of witness replay and the old finite repair graph.

Only the two public functions of executable_diagnostics are tested. Expected
events come from the older, independent tools.diverse_evidence implementation;
no production event provider, conflict predicate, pipeline, or torch is used as
an oracle. This is a DEVELOPMENT audit of witness and shared-planner semantics,
not a held-out result or an audit of the prospective online controller.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.diverse_evidence import (BUDGET, TASKS, Evidence, accesses, adjacent,
    all_nodes, bounds_screen, digest, expected_matrix, load_preflight, node_key,
    outcome, seed_node)


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode()).hexdigest()


def load_subject():
    """Load the pure module without executing cakev.__init__/compiler imports."""
    name = "_executable_diagnostics_audit_subject"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / "cakev")]
        sys.modules[name] = package
    return importlib.import_module(name + ".executable_diagnostics")


def load_planner():
    load_subject()
    return importlib.import_module("_executable_diagnostics_audit_subject.repair_planner")


def independent_events(node):
    """Add stable dynamic identity to the pre-existing independent addresses.

    In tile_loop the old enumerator visits enabled rounds in source order.
    Its positive stride/guard means round one cannot be enabled if round zero
    is disabled, so the occurrence ordinal is the source loop instance.
    """
    node_key(node)
    counts, result = Counter(), []
    for access in accesses(node):
        identity = tuple(access[k] for k in ("source_site", "thread_id", "buffer", "access_kind"))
        instance = [counts[identity]] if node["task_id"] == "tile_loop" else []
        counts[identity] += 1
        event = dict(source_site=access["source_site"], instance=instance,
                     thread_id=access["thread_id"], buffer=access["buffer"],
                     access_kind=access["access_kind"], relative_index=access["index"], width_bytes=4)
        event["event_id"] = hash_json([event["source_site"], instance, event["thread_id"],
                                     event["buffer"], event["access_kind"]])
        result.append(event)
    if len({event["event_id"] for event in result}) != len(result):
        raise ValueError("independent event identities are not unique")
    return result


def parse_diagnostic(diagnostic):
    """Parse the published diagnostic grammar independently of the subject."""
    if not isinstance(diagnostic, dict) or not isinstance(diagnostic.get("message"), str):
        return None
    code, message = diagnostic.get("code"), diagnostic["message"].strip()
    if code == "DATA_RACE":
        parts = message.split(" conflicts with ")
        if len(parts) != 2 or not re.fullmatch(r"data race on Global\[0x[0-9a-fA-F]+\]: .*", parts[0]):
            return None
        actors = []
        for text in (parts[0].split(": ", 1)[1], parts[1]):
            match = re.fullmatch(r"(read|write) by t([0-9]+) at pc:([0-9]+)", text)
            if not match:
                return None
            kind, thread, _ = match.groups()
            actors.append((int(thread), kind))
        return dict(kind=code, actors=actors)
    if code == "OUT_OF_BOUNDS":
        match = re.fullmatch(r"t([0-9]+): out-of-bounds Global (access|read|write) at "
                            r"0x[0-9a-fA-F]+ \(width ([0-9]+)\) at pc:([0-9]+)", message)
        if match:
            thread, kind, width, _ = match.groups()
            return dict(kind=code, thread=int(thread), access_kind=kind, width=int(width))
    return None


def expected_extract(node, diagnostic):
    """Derive unique source events; neither absolute address nor PC is mapped."""
    parsed = parse_diagnostic(diagnostic)
    result = dict(confidence="unknown", kind=diagnostic.get("code") if isinstance(diagnostic, dict) else None,
                  task_id=node["task_id"], events=[])
    if parsed is None:
        return result
    events = independent_events(node)
    if parsed["kind"] == "DATA_RACE":
        (t1, k1), (t2, k2) = parsed["actors"]
        if t1 == t2:
            return result
        first = [e for e in events if (e["thread_id"], e["access_kind"]) == (t1, k1)]
        second = [e for e in events if (e["thread_id"], e["access_kind"]) == (t2, k2)]
        if any(not 0 <= e["relative_index"] < 127 for e in first + second):
            return result
        matches = [(a, b) for a in first for b in second
                   if a["buffer"] == b["buffer"] and a["relative_index"] == b["relative_index"]
                   and (a["access_kind"] == "write" or b["access_kind"] == "write")]
        if len(matches) == 1:
            result.update(confidence="source_reconstructed", events=list(matches[0]))
    elif parsed["width"] == 4:
        matches = [e for e in events if e["thread_id"] == parsed["thread"]
                   and (parsed["access_kind"] == "access" or e["access_kind"] == parsed["access_kind"])
                   and not 0 <= e["relative_index"] < 127]
        if len(matches) == 1:
            result.update(confidence="source_reconstructed", events=matches)
    return result


def expected_replay(expected_witness, node):
    """Replay historical identities, NOT all conflicts on the target node."""
    if (expected_witness["confidence"] != "source_reconstructed"
            or node["task_id"] != expected_witness["task_id"]):
        return "unknown"
    indexed = {event["event_id"]: event for event in independent_events(node)}
    current = [indexed.get(event["event_id"]) for event in expected_witness["events"]]
    if any(event is None for event in current):
        return "cleared"
    outside = [not 0 <= event["relative_index"] < 127 for event in current]
    if expected_witness["kind"] == "OUT_OF_BOUNDS":
        return "persists" if outside[0] else "cleared"
    if any(outside):
        return "unknown"
    a, b = current
    conflict = (a["thread_id"] != b["thread_id"] and a["buffer"] == b["buffer"]
                and a["relative_index"] == b["relative_index"]
                and (a["access_kind"] == "write" or b["access_kind"] == "write"))
    return "persists" if conflict else "cleared"


class PathOracle:
    """Full history-sensitive finite state graph under the frozen old budget.

    State=(attempted mask, fully-evaluated mask). A blocked first result stays
    cached and cannot become a parent through a different edge. Every distinct
    attempt costs one. Only candidate-budget reachability is modeled, not model
    decisions, tool/time exhaustion, or the prospective two-step planner.
    """
    def __init__(self, task_id, good_keys, budget=BUDGET):
        self.task_id, self.budget = task_id, budget
        self.nodes = all_nodes(task_id)
        self.index = {node_key(node): i for i, node in enumerate(self.nodes)}
        self.good_mask = sum(1 << self.index[key] for key in good_keys)
        seed = self.index[node_key(seed_node(task_id))]
        self.initial = (1 << seed, 1 << seed)  # seed screening is bypassed
        self.edges = {i: [(j, bounds_screen(node, other)["blocked"])
                         for j, other in enumerate(self.nodes) if adjacent(node, other)]
                      for i, node in enumerate(self.nodes)}
        self.all_mask = (1 << len(self.nodes)) - 1

    def transitions(self, state, prefix_mask=None):
        attempted, evaluated = state
        if attempted.bit_count() >= self.budget or evaluated & self.good_mask:
            return []
        allowed = self.all_mask if prefix_mask is None else prefix_mask
        results = {}
        for parent in range(len(self.nodes)):
            if not evaluated & (1 << parent):
                continue
            for child, blocked in self.edges[parent]:
                bit = 1 << child
                if attempted & bit or not allowed & bit:
                    continue
                successor = (attempted | bit, evaluated if blocked else evaluated | bit)
                # Different parents can produce distinct blocked/evaluated states.
                results.setdefault(successor, (parent, child, blocked))
        return [(state, *step) for state, step in sorted(results.items())]

    @lru_cache(maxsize=None)
    def minimum(self, state, terminal_mask=None, prefix_mask=None):
        allowed = self.all_mask if terminal_mask is None else terminal_mask
        if state[1] & self.good_mask & allowed:
            return 0
        possibilities = []
        for successor, *_ in self.transitions(state, prefix_mask):
            future = self.minimum(successor, terminal_mask, prefix_mask)
            if future is not None:
                possibilities.append(1 + future)
        return min(possibilities) if possibilities else None

    def reachable(self):
        seen, queue = {self.initial}, deque([self.initial])
        while queue:
            state = queue.popleft()
            for successor, *_ in self.transitions(state):
                if successor not in seen:
                    seen.add(successor)
                    queue.append(successor)
        return sorted(seen, key=lambda s: (s[0].bit_count(), *s))

    def describe(self, state):
        return dict(attempted=[i for i in range(len(self.nodes)) if state[0] & (1 << i)],
                    evaluated=[i for i in range(len(self.nodes)) if state[1] & (1 << i)],
                    attempts_used=state[0].bit_count(), attempts_remaining=self.budget-state[0].bit_count(),
                    minimum_future_attempts=self.minimum(state))

    def terminal_preservation(self, excluded_indices):
        terminal = self.all_mask ^ sum(1 << i for i in set(excluded_indices))
        states, lost, changed = self.reachable(), [], []
        for state in states:
            baseline = self.minimum(state)
            if baseline is None:
                continue
            filtered = self.minimum(state, terminal)
            if filtered is None:
                lost.append(self.describe(state))
            elif filtered != baseline:
                changed.append(self.describe(state) | {"filtered_minimum": filtered})
        return dict(reachable_states=len(states), viable_states=sum(self.minimum(s) is not None for s in states),
                    lost_viable_states=len(lost), changed_minimum_states=len(changed),
                    lost_examples=lost[:5], changed_examples=changed[:5],
                    prefix_filter_applied=False,
                    scope="terminal-only witness mask; prospective planner not yet audited")


def audit_witnesses(table, subject):
    errors, witnesses, replay_counts, reconstruction = [], [], Counter(), Counter()
    checked_correct, false_exclusions = 0, []
    graphs = {}
    for task in TASKS:
        good = {key for key, entry in table["nodes"].items()
                if key[0] == task and outcome(entry["record"]) == "correct"}
        graphs[task] = PathOracle(task, good)
    for origin_key, entry in sorted(table["nodes"].items()):
        for diagnostic_index, diagnostic in enumerate((entry["record"].get("verifier") or {}).get("diagnostics", [])):
            expected = expected_extract(entry["node"], diagnostic)
            actual = subject.extract_witness(entry["record"]["candidate"], diagnostic)
            label = f"{entry['candidate_id']}/diagnostic-{diagnostic_index}"
            reconstruction[actual.get("confidence", "missing")] += 1
            if actual.get("confidence") != expected["confidence"] or actual.get("events") != expected["events"]:
                errors.append(label + ": extraction differs from independent source events")
            if actual.get("endpoint_only") is not True or actual.get("clear_is_equivalence") is not False:
                errors.append(label + ": invalid proof/prefix scope declaration")
            if actual.get("witness_id") != hash_json({k: v for k, v in actual.items() if k != "witness_id"}):
                errors.append(label + ": invalid witness checksum")
            if actual.get("confidence") == "source_reconstructed":
                contract = dict(buffer_lengths={"X":127, "Y":127, "Out":127}, thread_count=128,
                                dtype="fp32", synchronization_free=True, buffers_disjoint=True)
                if actual.get("source_contract") != contract:
                    errors.append(label + ": source launch/buffer contract mismatch")
            rows, excluded = [], []
            graph = graphs[origin_key[0]]
            for index, node in enumerate(graph.nodes):
                target = table["nodes"][node_key(node)]
                expected_status = expected_replay(expected, node)
                result = subject.replay_witness(actual, target["record"]["candidate"])
                status = result.get("status")
                replay_counts[status or "missing"] += 1
                if status != expected_status:
                    errors.append(label + "/" + target["candidate_id"] + ": replay differs from independent event oracle")
                if result.get("endpoint_only") is not True or result.get("clear_is_equivalence") is not False:
                    errors.append(label + ": replay asserts invalid proof/prefix scope")
                correct = outcome(target["record"]) == "correct"
                checked_correct += int(correct)
                if status == "persists":
                    excluded.append(index)
                    if correct:
                        false_exclusions.append(dict(witness=label, candidate_id=target["candidate_id"]))
                rows.append(dict(candidate_id=target["candidate_id"], node=node,
                                 actual=status, expected=expected_status, correct_endpoint=correct,
                                 cost=result.get("cost"), reason=result.get("reason")))
            paths = graph.terminal_preservation(excluded)
            witnesses.append(dict(origin_candidate_id=entry["candidate_id"], task_id=origin_key[0],
                diagnostic_index=diagnostic_index, diagnostic=diagnostic, source=entry["source"],
                witness=actual, expected_reconstruction=expected, replays=rows,
                terminal_candidates_before=16, terminal_candidates_after=16-len(excluded),
                strictly_shrinks=bool(excluded) and len(excluded)<16,
                correct_endpoint_false_exclusions=sum(row["correct_endpoint"] and row["actual"] == "persists" for row in rows),
                path_preservation=paths))
    return dict(errors=errors, witnesses=witnesses, diagnostic_records=len(witnesses),
                reconstruction_counts=dict(reconstruction), replay_counts=dict(replay_counts),
                correct_endpoint_checks=checked_correct, correct_endpoint_false_exclusions=false_exclusions,
                strict_reduction_witnesses=sum(w["strictly_shrinks"] for w in witnesses),
                path_oracles={task:dict(seed_minimum=graph.minimum(graph.initial),
                    reachable_states=len(graph.reachable()), budget=graph.budget) for task,graph in graphs.items()}), graphs


def audit_histories(agents, table, graphs, evidence):
    """Rebuild all saved attempted/evaluated prefix states, including invalid runs.

    This checks graph history/provenance, not the already separate transcript,
    tool/time accounting or complete-session audit.
    """
    errors, runs, cells = [], [], []
    agents = Path(agents)
    for config_path in sorted(agents.glob("*/run.json")):
        config = evidence.json(config_path, errors) or {}
        task = config.get("task_id")
        if task not in graphs:
            errors.append(str(config_path) + ": unknown task")
            continue
        attempts = evidence.jsonl(config_path.parent / "private/attempts.jsonl", errors)
        rows = evidence.jsonl(config_path.parent / "private/candidates.jsonl", errors)
        graph, attempted, evaluated, previous, history = graphs[task], 0, 0, {}, []
        for ordinal, attempt in enumerate(attempts):
            try:
                node, cid = attempt["diverse_repair"], attempt["candidate_id"]
                index, entry = graph.index[node_key(node)], table["nodes"][node_key(node)]
                if entry["candidate_id"] != cid or attempted & (1 << index) or attempt["attempt_index"] != ordinal:
                    raise ValueError("identity, uniqueness or attempt order mismatch")
                parent_id = attempt.get("parent_candidate_id")
                if ordinal == 0:
                    if node != seed_node(task) or parent_id is not None:
                        raise ValueError("incorrect prescribed seed")
                    blocked = False
                else:
                    if parent_id not in previous or not evaluated & (1 << previous[parent_id]):
                        raise ValueError("parent was not fully evaluated")
                    parent = graph.nodes[previous[parent_id]]
                    if not adjacent(parent,node):
                        raise ValueError("non-adjacent edit")
                    blocked = bounds_screen(parent,node)["blocked"]
                if attempt["status"] not in ("blocked", "evaluated") or (attempt["status"] == "blocked") != blocked:
                    raise ValueError("attempt outcome differs from common selected bounds screen")
                if evaluated & graph.good_mask:
                    raise ValueError("search continued after verified success")
                attempted |= 1 << index
                if not blocked:
                    evaluated |= 1 << index
                    row = rows[attempt["full_evaluation_iteration"]]
                    if (row.get("candidate_id") != cid or outcome(row) != outcome(entry["record"])
                            or (row.get("candidate") or {}).get("diverse_repair") != node):
                        raise ValueError("full-evaluation ledger/preflight disagreement")
                previous[cid] = index
                state = (attempted,evaluated)
                if state not in reachable_cache(graph):
                    raise ValueError("observed state absent from independent reachable graph")
                history.append(dict(attempt_index=ordinal,candidate_id=cid,blocked=blocked,**graph.describe(state)))
            except (KeyError,ValueError,TypeError,IndexError) as exc:
                errors.append(str(config_path.parent.name) + ": " + str(exc))
                break
        cell = (task, config.get("condition"), config.get("repeat"))
        cells.append(cell)
        runs.append(dict(run=config_path.parent.name,task_id=task,condition=cell[1],repeat=cell[2],
                         attempt_states=history,attempt_records=len(attempts)))
    expected = {(cell["task_id"],cell["condition"],cell["repeat"]) for cell in expected_matrix()}
    if len(cells) != 72 or len(set(cells)) != 72 or set(cells) != expected:
        errors.append("historical matrix does not contain exactly the 72 scheduled cells")
    return dict(errors=errors,observed_sessions=len(runs),prefix_states=sum(len(r["attempt_states"]) for r in runs),
                scope="candidate-history audit; does not reclassify invalid model sessions",runs=runs)


@lru_cache(maxsize=None)
def reachable_cache(graph):
    return frozenset(graph.reachable())


def plan_key(path):
    return tuple(node_key(node) for node in path)


def expected_plans(graph,parent,witnesses,remaining):
    """Enumerate short paths independently; never use production plan helpers."""
    paths=[]
    if remaining:
        for child in graph.nodes:
            if not adjacent(parent,child):
                continue
            paths.append([child])
            if remaining>=2:
                paths += [[child,end] for end in graph.nodes
                          if adjacent(child,end) and node_key(end)!=node_key(parent)]
    result={}
    for path in paths:
        chain=[parent]+path
        if any(bounds_screen(left,right)["blocked"] for left,right in zip(chain,chain[1:])):
            category="blocked"
            status=None
        else:
            statuses=[expected_replay(w,path[-1]) for w in witnesses]
            status=("persists" if "persists" in statuses else "unknown" if "unknown" in statuses
                    else "cleared" if statuses else "no_witness")
            category=("prefix" if remaining>len(path) else "withheld_terminal") if status=="persists" else "repair"
        result[plan_key(path)]=dict(category=category,witness_status=status,path=path)
    return result


def check_menu(menu,graph,parent,witnesses,remaining):
    """Compare eligible short plans to independent edges and local witnesses."""
    errors=[];expected=expected_plans(graph,parent,witnesses,remaining)
    actual={};unchecked=set()
    for field,category in (("repair_plans","repair"),("prefix_plans","prefix")):
        for plan in menu.get(field,[]):
            key=plan_key(plan["candidates"])
            if key in actual:
                errors.append("plan occurs more than once or in both menus")
            actual[key]=category
            row=expected.get(key)
            if row is None or row["category"]!=category or plan.get("witness_status")!=row["witness_status"]:
                errors.append("plan classification differs from independent bounds/witness oracle")
            if plan.get("parent")!=parent or plan.get("length")!=len(key):
                errors.append("plan parent/length mismatch")
    for plan in menu.get("unchecked_plans",[]):
        key=plan_key(plan["candidates"])
        if key not in expected or key in actual:
            errors.append("unchecked path unknown or also certified inspected")
        unchecked.add(key)
    for key,row in expected.items():
        if row["category"] in ("repair","prefix") and key not in unchecked and actual.get(key)!=row["category"]:
            errors.append("eligible terminal or necessary-prefix menu entry omitted")
    if menu.get("remaining_attempts")!=remaining or menu.get("parent")!=parent:
        errors.append("menu context mismatch")
    correct_targets={key for key,row in expected.items() if row["category"]!="blocked"
                     and graph.good_mask & (1<<graph.index[node_key(row["path"][-1])])}
    false_excluded=sum(key not in unchecked and actual.get(key)!="repair" for key in correct_targets)
    if false_excluded:
        errors.append("verified short-plan endpoint excluded")
    return dict(errors=errors,correct_endpoint_plans=len(correct_targets),
                correct_endpoint_false_exclusions=false_excluded,
                persistent_prefix_plans=sum(row["category"]=="prefix" for row in expected.values()),
                terminal_hypotheses_removed=sum(row["category"] in ("prefix","withheld_terminal") for row in expected.values()),
                checked_plan_paths=len(expected)-len(unchecked),unchecked_paths=len(unchecked))


def check_inspections(inspector):
    """Recount charged work and cache identities from the concrete ledger."""
    errors=[];ledger=inspector.ledger
    if len(ledger)>inspector.max_inspections:
        errors.append("inspection cap exceeded")
    reserved=sum(item.get("reserved_replays",0) for item in ledger)
    if reserved>inspector.max_replays:
        errors.append("replay cap exceeded")
    for index,item in enumerate(ledger):
        key=hash_json(dict(kind=item["kind"],candidate=item["candidate"],extra=item["extra"]))[:16]
        if item["sequence"]!=index or item["key"]!=key:
            errors.append("inspection provenance/sequence mismatch")
        expected_reserved=len(item["extra"]) if item["kind"]=="witness_set" else 0
        if item.get("reserved_replays")!=expected_reserved:
            errors.append("per-witness replay work not reserved")
        if item["status"]=="completed" and item["kind"]=="witness_set":
            result=item["result"]
            if result["replay_count"]!=expected_reserved or len(result["results"])!=expected_reserved:
                errors.append("witness replay ledger undercounts actual work")
    resources=inspector.resources()
    if resources["source_inspections"]!=len(ledger) or resources["witness_replays_charged"]!=reserved:
        errors.append("resource summary disagrees with inspection ledger")
    return errors


def audit_planner(table,witness_audit,graphs,histories,planner):
    """Audit all finite applicable contexts plus cumulative saved-history replay.

    Each graph context gets a fresh bounded inspector to test menu semantics.
    Separately, every old session is replayed with one persistent inspector and
    one menu after each pre-success observation, using its latest evaluated
    parent. Neither scenario is claimed to reproduce an unobserved model choice.
    """
    errors=[];contexts={};preserved=0;semantic_rows=[]
    sources={entry["candidate_id"]:entry for entry in table["nodes"].values()}
    by_node={}
    for witness in witness_audit["witnesses"]:
        entry=sources[witness["origin_candidate_id"]]
        by_node.setdefault(node_key(entry["node"]),[]).append(witness)
    # A context includes every diagnostic actually available from fully
    # evaluated nodes in that abstract history, including ambiguous witnesses.
    for task,graph in graphs.items():
        for state in graph.reachable():
            remaining=graph.budget-state[0].bit_count()
            if not remaining or state[1]&graph.good_mask:
                continue
            available=[w for i,n in enumerate(graph.nodes) if state[1]&(1<<i)
                       for w in by_node.get(node_key(n),[])]
            if not available:
                continue
            available=sorted(available,key=lambda w:w["witness"]["witness_id"])
            for index,parent in enumerate(graph.nodes):
                if state[1]&(1<<index):
                    key=(task,index,tuple(w["witness"]["witness_id"] for w in available),remaining)
                    contexts.setdefault(key,(graph,parent,available,remaining))
    for key,(graph,parent,available,remaining) in contexts.items():
        inspector=planner.SourceInspector(max_inspections=64,max_replays=128)
        menu=planner.generate_plans(parent,inspector=inspector,
            witnesses=[w["witness"] for w in available],remaining_attempts=remaining)
        checked=check_menu(menu,graph,parent,[w["expected_reconstruction"] for w in available],remaining)
        errors += [str(key)+": "+error for error in checked["errors"]+check_inspections(inspector)]
        preserved += checked["correct_endpoint_plans"]
        semantic_rows.append(dict(task_id=graph.task_id,parent_index=key[1],witness_ids=list(key[2]),
            remaining_attempts=remaining,**checked,resources=inspector.resources()))
    cumulative=[]
    for run in histories["runs"]:
        inspector=planner.SourceInspector(max_inspections=64,max_replays=128)
        graph=graphs[run["task_id"]];known=[];expected_known=[];latest=None;menus=0;unchecked=0;limited=0
        for step in run["attempt_states"]:
            entry=sources[step["candidate_id"]]
            if not step["blocked"]:
                latest=entry["node"]
                for diagnostic in (entry["record"].get("verifier") or {}).get("diagnostics",[]):
                    try:
                        witness=inspector.extract(latest,diagnostic)
                    except planner.InspectionLimit:
                        limited+=1
                        continue
                    if witness["witness_id"] not in {w["witness_id"] for w in known}:
                        known.append(witness);expected_known.append(expected_extract(latest,diagnostic))
            if outcome(entry["record"])=="correct" and not step["blocked"]:
                break
            if step["attempts_remaining"]<=0:
                continue
            menu=planner.generate_plans(latest,inspector=inspector,witnesses=known,
                                        remaining_attempts=step["attempts_remaining"])
            checked=check_menu(menu,graph,latest,expected_known,step["attempts_remaining"])
            errors += [run["run"]+": "+error for error in checked["errors"]]
            unchecked+=checked["unchecked_paths"];menus+=1
        errors += [run["run"]+": "+error for error in check_inspections(inspector)]
        cumulative.append(dict(run=run["run"],menus=menus,unchecked_paths=unchecked,
            extraction_budget_limits=limited,resources=inspector.resources()))
    # Direct regression case from real preflight, not a fabricated witness.
    tile=graphs["tile_loop"];tile_sources=by_node.get(node_key(seed_node("tile_loop")),[])
    tile_check=dict(applicable=bool(tile_sources),persistent_first_step=False,two_step_repair_available=False)
    if tile_sources:
        inspector=planner.SourceInspector(max_inspections=64,max_replays=128)
        menu=planner.generate_plans(seed_node("tile_loop"),inspector=inspector,
            witnesses=[w["witness"] for w in tile_sources],remaining_attempts=2)
        first=seed_node("tile_loop");first["params"]["guard"]="lt"
        end=json.loads(json.dumps(first));end["params"]["stride"]=64
        tile_check["persistent_first_step"]=any(expected_replay(w["expected_reconstruction"],first)=="persists" for w in tile_sources)
        tile_check["two_step_repair_available"]=any(plan_key(p["candidates"])==plan_key([first,end]) for p in menu["repair_plans"])
        if not all(tile_check.values()):
            errors.append("tile real witness regression loses persistent-prefix two-step repair")
    return dict(errors=errors,applicable_finite_contexts=len(contexts),correct_short_endpoint_checks=preserved,
        semantic_contexts=semantic_rows,cumulative_historical_runs=cumulative,tile_regression=tile_check,
        cumulative_history_scenario="one menu after each nonterminal observed prefix, latest fully evaluated parent; all real diagnostics supplied counterfactually to C_exec",
        limitations=["Menu/path eligibility is audited; the prospective online controller and automatic two-step executor are not.",
                     "Finite-context checks use fresh inspectors; cumulative saved-history checks separately enforce shared 64/128 caps.",
                     "Direct legal-edit fallback is not counted as an automatically chosen repair or an observed success."])


def audit(preflight, agents=None):
    evidence = Evidence()
    table = load_preflight(preflight,evidence)
    if not table["valid"]:
        raise ValueError("invalid original preflight:\n"+"\n".join(table["errors"]))
    before = set(sys.modules)
    subject = load_subject()
    witness,graphs = audit_witnesses(table,subject)
    agents = Path(agents) if agents else Path(preflight).parent.parent / "agents"
    history = audit_histories(agents,table,graphs,evidence)
    planner=load_planner()
    plan_report=audit_planner(table,witness,graphs,history,planner)
    correct_count = sum(outcome(entry["record"]) == "correct" for entry in table["nodes"].values())
    added_modules = set(sys.modules)-before
    forbidden = sorted(name for name in added_modules if name == "torch" or name.startswith("torch.")
                       or name.endswith(".pipeline") or name == "cakev")
    checks = dict(real_preflight_valid=table["valid"],exactly_96_nodes=len(table["nodes"])==96,
        exactly_six_verified_endpoints=correct_count==6,
        independent_reconstruction_and_replay_match=not witness["errors"],
        correct_endpoint_false_exclusions_zero=not witness["correct_endpoint_false_exclusions"],
        terminal_filter_preserves_budget_paths=all(w["path_preservation"]["lost_viable_states"]==0
            and w["path_preservation"]["changed_minimum_states"]==0 for w in witness["witnesses"]),
        nontrivial_terminal_shrink_observed=witness["strict_reduction_witnesses"]>0,
        all_historical_candidate_states_valid=not history["errors"],
        shared_planner_independent_checks_pass=not plan_report["errors"],
        no_pipeline_or_torch_import=not forbidden)
    sources = {str(path.relative_to(ROOT)):digest(path) for path in (
        Path(__file__),ROOT/"tools/diverse_evidence.py",ROOT/"cakev/executable_diagnostics.py",ROOT/"cakev/diverse_repair.py",ROOT/"cakev/repair_planner.py")}
    return dict(schema_version=1,profile="executable_diagnostics_development_audit",
        stage="witness_path_oracle_and_shared_planner",passed=all(checks.values()),checks=checks,
        planner_audited=True,online_controller_audited=False,heldout_evaluation=False,gpu_evaluations_added=0,model_sessions_added=0,
        preflight_path=table["path"],preflight_sha256=table["sha256"],agents_path=str(agents.resolve()),
        nodes=96,verified_endpoints=correct_count,witness_audit=witness,historical_paths=history,planner_audit=plan_report,
        forbidden_imports=forbidden,analysis_source_sha256=sources,evidence_files=evidence.files,
        notes=["All numerical/verifier truth is retained real preflight evidence; no labels are synthesized.",
               "Expected events use older independent source enumeration, not production replay predicates.",
               "Terminal exclusion never filters prefixes; persists may be a necessary intermediate state.",
               "Path search models candidate attempts, cached blocked nodes and evaluated parents, not tool/time caps.",
               "Strict shrink counts terminal hypotheses, not demonstrated savings in online agent search.",
               "This development result does not audit the prospective controller/executor or held-out source provider."])


def write_report(report,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"executable_diagnostics_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    witness=report["witness_audit"]
    lines=["Executable-diagnostics development audit",f"Passed witness/path-oracle checks: {report['passed']}",
           "Shared planner audited: True; online controller/held-out result: False",f"Checks: {json.dumps(report['checks'],sort_keys=True)}",
           f"Witnesses: {witness['diagnostic_records']}; reconstruction: {witness['reconstruction_counts']}",
           f"Replays: {witness['replay_counts']}; correct-endpoint false exclusions: {len(witness['correct_endpoint_false_exclusions'])}",
           f"Strictly shrinking witnesses: {witness['strict_reduction_witnesses']}",
           f"Historical sessions/prefix states: {report['historical_paths']['observed_sessions']}/{report['historical_paths']['prefix_states']}"]
    lines += witness["errors"]+report["historical_paths"]["errors"]+report["planner_audit"]["errors"]
    (out/"executable_diagnostics_audit.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",type=Path,required=True)
    parser.add_argument("--agents",type=Path,help="Original 72-run directory; defaults to the preflight sibling agents/")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.preflight,args.agents)
    write_report(report,args.out)
    print(json.dumps(dict(passed=report["passed"],checks=report["checks"],planner_audited=True)))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
