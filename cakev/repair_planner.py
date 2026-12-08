"""Budgeted source inspection and shared one/two-edit plans, without result labels.

A persistent witness may exclude a *repair endpoint*. It never globally forbids
that program as an evaluated intermediate parent. Every inspected candidate and
witness replay is separately accounted for; plan generation is not a GPU run.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from time import perf_counter

from . import diverse_repair as development_domain
from .executable_diagnostics import extract_witness, replay_witness


def node_key(value):
    node = value.to_dict() if hasattr(value, 'to_dict') else value
    return json.dumps(node, sort_keys=True, separators=(',', ':'))


def token(value):
    return hashlib.sha256(node_key(value).encode()).hexdigest()[:16]


def unsafe_key(event):
    return tuple(event[key] for key in ('source_site', 'buffer', 'access_kind', 'index')) + (tuple(event.get('instance', ())),)


class InspectionLimit(RuntimeError):
    pass


class SourceInspector:
    """Caller owns/persists cache and ledger; charges are recorded before work.

    One bounds inspection or one candidate/known-witness-set inspection is one
    unit. The latter additionally records its individual replay count. Cache
    hits are counted but do not invent another inspection. A changed witness set
    has a different key. Selected-edge blocking is recomputed against its parent,
    never cached as an unconditional candidate rejection.
    """
    def __init__(self, *, domain=None, event_provider=None, cache=None, ledger=None,
                 max_inspections=64, max_replays=128, persist=None):
        self.domain = domain or development_domain
        self.event_provider = event_provider
        self.cache = cache if cache is not None else {}
        self.ledger = ledger if ledger is not None else []
        self.max_inspections = max_inspections
        self.max_replays = max_replays
        self.persist = persist or (lambda: None)

    def _run(self, kind, value, extra, operation, reserved_replays=0):
        key = token(dict(kind=kind, candidate=value, extra=extra))
        existing = self.cache.get(key)
        if existing is not None:
            existing['cache_hits'] += 1
            self.persist()
            return deepcopy(existing['result'])
        if len(self.ledger) >= self.max_inspections:
            raise InspectionLimit('source_inspection_budget_exhausted')
        if sum(item.get('reserved_replays', 0) for item in self.ledger) + reserved_replays > self.max_replays:
            raise InspectionLimit('witness_replay_budget_exhausted')
        entry = dict(sequence=len(self.ledger), kind=kind, key=key,
                     candidate=deepcopy(value), extra=deepcopy(extra), status='running',
                     elapsed_s=None, result=None, reserved_replays=reserved_replays)
        self.ledger.append(entry)
        self.persist()
        start = perf_counter()
        try:
            result = operation()
            entry.update(status='completed', result=deepcopy(result))
            self.cache[key] = dict(result=deepcopy(result), cache_hits=0)
            return result
        except BaseException as error:
            entry.update(status='error', error=type(error).__name__)
            raise
        finally:
            entry['elapsed_s'] = perf_counter() - start
            self.persist()

    def bounds(self, value):
        node = self.domain.normalize(value)
        return self._run('bounds', node.to_dict(), None,
                         lambda: self.domain.bounds_screen(node))

    def witnesses(self, value, witnesses):
        if not witnesses:
            return dict(status='no_witness', replay_count=0, results=[])
        node = self.domain.normalize(value)
        # The complete validated witness content is part of the cache identity.
        extra = sorted((deepcopy(w) for w in witnesses), key=node_key)

        def check():
            rows = [replay_witness(w, node.to_dict(), event_provider=self.event_provider) for w in extra]
            statuses = {row['status'] for row in rows}
            status = ('persists' if 'persists' in statuses else
                      'unknown' if 'unknown' in statuses else 'cleared')
            return dict(status=status, replay_count=len(rows), results=rows)
        return self._run('witness_set', node.to_dict(), extra, check, reserved_replays=len(extra))

    def extract(self, value, diagnostic):
        node = self.domain.normalize(value)
        return self._run('witness_extract', node.to_dict(), diagnostic,
                         lambda: extract_witness(node.to_dict(), diagnostic, event_provider=self.event_provider))

    def edge(self, parent, child):
        before, after = self.bounds(parent), self.bounds(child)
        previous = {unsafe_key(event) for event in before['unsafe_accesses']}
        introduced = [event for event in after['unsafe_accesses'] if unsafe_key(event) not in previous]
        return dict(blocked=bool(introduced), new_unsafe_accesses=introduced,
                    parent_status=before['status'], candidate_status=after['status'])

    def resources(self):
        finished = [item for item in self.ledger if item['status'] == 'completed']
        return dict(source_inspections=len(self.ledger),
                    bounds_inspections=sum(x['kind'] == 'bounds' for x in self.ledger),
                    witness_candidate_inspections=sum(x['kind'] == 'witness_set' for x in self.ledger),
                    witness_extractions=sum(x['kind'] == 'witness_extract' for x in self.ledger),
                    witness_replays=sum((x.get('result') or {}).get('replay_count', 0) for x in finished),
                    witness_replays_charged=sum(x.get('reserved_replays', 0) for x in self.ledger),
                    inspection_cache_hits=sum(x['cache_hits'] for x in self.cache.values()),
                    inspection_elapsed_s=sum(x.get('elapsed_s') or 0 for x in self.ledger),
                    inspections_remaining=max(0, self.max_inspections-len(self.ledger)),
                    witness_replays_remaining=max(0, self.max_replays-sum(x.get('reserved_replays', 0) for x in self.ledger)))


def generate_plans(parent, *, inspector, witnesses=(), remaining_attempts=4):
    """Return compact repair-goal and intermediate-prefix menus, never labels.

    Both menus may be selected. A persistent endpoint may be a prefix only while
    another attempt remains; every prefix still requires a real full evaluation
    before a child can be executed. Bounds-feasible speculative edges do not
    confer evaluated-parent status. Unknown witness checks never exclude a goal.
    """
    if type(remaining_attempts) is not int or not 0 <= remaining_attempts <= 4:
        raise ValueError('remaining_attempts must be an integer from zero to four')
    domain = inspector.domain
    start = domain.normalize(parent)
    depth = min(2, remaining_attempts)
    paths = []
    if depth:
        for child in domain.neighbors(start):
            paths.append((child,))
            if depth == 2:
                for end in domain.neighbors(child):
                    if node_key(end) != node_key(start):
                        paths.append((child, end))
    goals, prefixes, blocked, unchecked = [], [], [], []
    endpoints = {}
    for path in paths:
        steps, previous, edges = [], start, []
        try:
            for node in path:
                field, = domain.changed_fields(previous, node)
                steps.append(dict(field=field, value=node.params[field]))
                edge = inspector.edge(previous.to_dict(), node.to_dict())
                edges.append(edge)
                previous = node
                if edge['blocked']:
                    break
            plan = dict(plan_id=token(dict(parent=start.to_dict(), steps=[n.to_dict() for n in path])),
                        edits=steps, candidates=[node.to_dict() for node in path],
                        parent=start.to_dict(), length=len(path))
            if any(edge['blocked'] for edge in edges):
                blocked.append(dict(plan_id=plan['plan_id'], edits=steps, reason='new_bounds_violation'))
                continue
            evidence = inspector.witnesses(path[-1].to_dict(), witnesses)
            plan['witness_status'] = evidence['status']
            key = node_key(path[-1])
            endpoints[key] = dict(candidate=path[-1].to_dict(), witness_status=evidence['status'],
                                  repair_goal_eligible=evidence['status'] != 'persists',
                                  prefix_eligible=remaining_attempts > len(path))
            if evidence['status'] == 'persists':
                # Do not discard the path: a later edit may be necessary.
                plan['purpose'] = 'intermediate_prefix'
                if remaining_attempts > len(path):
                    prefixes.append(plan)
            else:
                plan['purpose'] = 'possible_repair'
                goals.append(plan)
        except InspectionLimit:
            # No negative semantic conclusion can be inferred from missing work.
            unchecked.append(dict(candidates=[node.to_dict() for node in path], reason='inspection_budget_exhausted'))
    order = lambda plan: (plan['length'], plan['plan_id'])
    return dict(schema='cakev.repair-plans/v1', parent=start.to_dict(), remaining_attempts=remaining_attempts,
                repair_plans=sorted(goals, key=order), prefix_plans=sorted(prefixes, key=order),
                bounds_blocked_plans=blocked, unchecked_plans=unchecked,
                inspected_endpoints=list(endpoints.values()),
                counts=dict(generated_paths=len(paths), repair_plans=len(goals), prefix_plans=len(prefixes),
                            bounds_blocked_paths=len(blocked), unchecked_paths=len(unchecked),
                            endpoint_candidates=len(endpoints),
                            witness_excluded_endpoints=sum(not e['repair_goal_eligible'] for e in endpoints.values())),
                resources=inspector.resources(),
                interpretation='Possible repair means no replayed witness persists, not verified correctness. '
                'Prefix plans may still fail; evaluate each step before using it as a parent.')


def public_plan_menu(menu):
    """Keep source candidates in the durable private plan ledger, not every prompt."""
    def compact(plan):
        return {key: deepcopy(plan[key]) for key in ('plan_id', 'edits', 'length', 'purpose', 'witness_status')}
    return dict(schema=menu['schema'], repair_plans=[compact(p) for p in menu['repair_plans']],
                prefix_plans=[compact(p) for p in menu['prefix_plans']], counts=deepcopy(menu['counts']),
                resources=deepcopy(menu['resources']), interpretation=menu['interpretation'],
                unchecked_count=len(menu['unchecked_plans']),
                fallback='You may submit any legal one/two-edit sequence directly. An unchecked plan '
                'has no negative semantic result. Its selected steps still require bounds checking '
                'within the remaining inspection budget before GPU evaluation.')
