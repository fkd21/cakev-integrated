"""Durable three-condition controller with shared budgeted two-step execution."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from time import perf_counter
import traceback

from . import exec_repair as domain
from .repair_planner import SourceInspector, InspectionLimit, generate_plans, public_plan_menu, node_key, unsafe_key

CONDITIONS = ('B', 'C_text', 'C_exec')


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value, *, lines=False):
    data = ''.join(json.dumps(x, sort_keys=True)+'\n' for x in value) if lines else json.dumps(value, indent=2)+'\n'
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(data)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


def node_id(value, target='sm_75'):
    node = domain.normalize(value)
    payload = dict(kernel=domain.task_spec(node.task_id)['kernel'], schedule=dict(threads=128, vector_width=1),
                   rewrites=[node.metadata_token], target=target)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]


def verified(row):
    return (row.get('accepted') is True and (row.get('numeric') or {}).get('passed') is True
            and (row.get('verifier') or {}).get('verdict') == 'equivalent')


def public_selection(selection):
    if selection is None:
        return None
    return {key: deepcopy(selection[key]) for key in
            ('candidate_id', 'selected_iteration', 'outcome', 'stop_reason', 'completed', 'selected_utc')
            if key in selection}


class ExecSession:
    def __init__(self, run_dir, task, evaluate):
        self.run_dir = Path(run_dir).resolve()
        self.config = json.loads((self.run_dir/'run.json').read_text(encoding='utf-8'))
        c = self.config
        if (c.get('profile'), c.get('candidate_budget'), c.get('max_tool_calls'),
            c.get('max_source_inspections'), c.get('max_witness_replays'), c.get('timeout')) != (
            'exec_repair', 5, 24, 64, 128, 900) or c.get('target') not in ('sm_75', 'sm_80', 'sm_89'):
            raise ValueError('incorrect frozen executable-repair configuration')
        if c.get('condition') not in CONDITIONS or c.get('arm') != ('B' if c['condition'] == 'B' else 'C'):
            raise ValueError('feedback condition/arm mismatch')
        spec = domain.task_spec(c['task_id'])
        if c['workload'] != spec['kernel'] or c['starting_candidate'] != domain.starting_variant(c['task_id']).to_dict():
            raise ValueError('task or starting candidate mismatch')
        self.task, self.evaluate = task, evaluate
        self.private = self.run_dir/'private'
        self.private.mkdir(parents=True, exist_ok=True)
        self.path = self.private/'checkpoint.json'
        self.data = (json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else
            dict(schema='cakev.exec-checkpoint/v1', started_utc=now(), calls=[], attempts=[], candidates=[],
                 inspection_cache={}, inspections=[], witnesses=[], witness_extractions=[], plan_requests=[], selection=None))
        self.lock = threading.RLock()
        self.inspector = SourceInspector(domain=domain, event_provider=domain.source_event_provider,
            cache=self.data['inspection_cache'], ledger=self.data['inspections'], max_inspections=64,
            max_replays=128, persist=self.persist)
        self._validate()
        for collection in ('calls', 'attempts', 'inspections'):
            for item in self.data[collection]:
                if item.get('status') == 'running':
                    item.update(status='interrupted', finished_utc=now())
        for row in self.data['candidates']:
            if verified(row) and self.data['selection'] is None:
                self._select(row)
        self.persist()
        if self.data.get('pending_source_analysis') is not None:
            raise RuntimeError('interrupted_source_analysis: preserve this session as incomplete; do not resume or replace it')

    def _validate(self):
        d = self.data
        if d['schema'] != 'cakev.exec-checkpoint/v1' or len(d['attempts']) > 5 or len(d['inspections']) > 64:
            raise ValueError('invalid checkpoint or budget')
        if sum(x.get('budget_charged', False) for x in d['calls']) > 24:
            raise ValueError('too many charged calls')
        if sum(x.get('reserved_replays', 0) for x in d['inspections']) > 128:
            raise ValueError('too many charged witness replays')
        if [a['attempt_index'] for a in d['attempts']] != list(range(len(d['attempts']))):
            raise ValueError('attempt order changed')
        if [r['iteration'] for r in d['candidates']] != list(range(len(d['candidates']))):
            raise ValueError('evaluation order changed')
        if len({r['candidate_id'] for r in d['candidates']}) != len(d['candidates']):
            raise ValueError('duplicate full evaluation')
        seen = {}
        for a in d['attempts']:
            node = domain.normalize(a['exec_repair'])
            if node.task_id != self.config['task_id'] or node_id(node, self.config['target']) != a['candidate_id']:
                raise ValueError('candidate identity changed')
            if a['attempt_index'] == 0:
                if a['parent_candidate_id'] is not None or node.to_dict() != self.config['starting_candidate']:
                    raise ValueError('first attempt not prescribed seed')
            elif a['parent_candidate_id'] not in seen or not domain.is_adjacent(seen[a['parent_candidate_id']], node):
                raise ValueError('parent not fully evaluated before attempt')
            if a['status'] == 'evaluated':
                row = next(r for r in d['candidates'] if r['candidate_id'] == a['candidate_id'])
                if (row['candidate']['exec_repair'] != node.to_dict()
                        or row['candidate'].get('parent') != a['parent_candidate_id']
                        or row['candidate'].get('kernel') != self.config['workload']):
                    raise ValueError('row/attempt provenance mismatch')
                self._validate_export(row, a['candidate_id'])
                seen[a['candidate_id']] = node
        if self.config['condition'] != 'C_exec' and (d['witnesses'] or d['witness_extractions']):
            raise ValueError('executable evidence leaked across conditions')
        selected = d['selection']
        if selected and selected['candidate_id'] is not None:
            good = [r for r in d['candidates'] if verified(r)]
            if not good or good[0]['candidate_id'] != selected['candidate_id']:
                raise ValueError('selection not first verified repair')
            if d['attempts'][-1]['candidate_id'] != selected['candidate_id']:
                raise ValueError('attempt after verified repair')

    def persist(self):
        atomic(self.path, self.data)
        for key, name in (('calls', 'tool_calls.jsonl'), ('attempts', 'attempts.jsonl'),
                          ('candidates', 'candidates.jsonl'), ('inspections', 'inspections.jsonl')):
            atomic(self.private/name, self.data[key], lines=True)
        if self.data['selection'] is not None:
            atomic(self.private/'selection.json', self.data['selection'])

    def _validate_export(self, row, cid):
        export = row.get('export')
        if isinstance(export, dict) and (export.get('target') != self.config['target']
                or export.get('candidate_id') != cid):
            raise ValueError('export target or candidate identity mismatch')

    def elapsed(self):
        return max(0.0, (datetime.now(timezone.utc)-datetime.fromisoformat(self.data['started_utc'])).total_seconds())

    def budget(self):
        return dict(attempts_used=len(self.data['attempts']), attempts_remaining=max(0, 5-len(self.data['attempts'])),
            full_evaluations=len(self.data['candidates']),
            tool_calls_used=sum(c.get('budget_charged', False) for c in self.data['calls']),
            tool_calls_remaining=max(0, 24-sum(c.get('budget_charged', False) for c in self.data['calls'])),
            time_remaining_s=max(0, 900-self.elapsed()), completed=self.data['selection'] is not None,
            **self.inspector.resources())

    def exhausted(self):
        b = self.budget()
        return ('attempt_budget_exhausted' if b['attempts_remaining'] == 0 else
                'tool_budget_exhausted' if b['tool_calls_remaining'] == 0 else
                'time_budget_exhausted' if b['time_remaining_s'] == 0 else
                'source_inspection_budget_exhausted' if b['inspections_remaining'] == 0 else
                'witness_replay_budget_exhausted' if b['witness_replays_remaining'] == 0 else None)

    def call(self, name, arguments):
        with self.lock:
            if self.data.get('pending_source_analysis') is not None:
                raise RuntimeError('interrupted_source_analysis: preserve this session as incomplete; do not resume or replace it')
            call = dict(sequence=len(self.data['calls']), name=name, arguments=deepcopy(arguments),
                        status='running', started_utc=now(), elapsed_s=None, response=None,
                        budget_charged=self.budget()['tool_calls_remaining'] > 0, attempt_indices=[], cache_hits=0)
            self.data['calls'].append(call)
            self.persist()
            start = perf_counter()
            try:
                if name != 'finish' and (not call['budget_charged'] or self.elapsed() >= 900):
                    response = dict(error='tool_or_time_budget_exhausted')
                else:
                    response = self._dispatch(name, arguments, call)
                call.update(status='completed', response=response)
            except Exception as error:
                call.update(status='error', response=dict(error='tool_error', message=type(error).__name__),
                            traceback=traceback.format_exc())
            finally:
                call.update(finished_utc=now(), elapsed_s=perf_counter()-start)
                call['response'] = dict(call['response'] or {}, budget=self.budget())
                self.persist()
            return deepcopy(call['response'])

    def _dispatch(self, name, arguments, call):
        if name == 'describe_task':
            return deepcopy(self.task)
        if name == 'list_candidates':
            return dict(attempts=[deepcopy(a.get('feedback')) for a in self.data['attempts']],
                        witnesses=deepcopy(self.data['witnesses']))
        if name == 'finish':
            return self._finish(arguments.get('candidate_id'))
        if self.data['selection']:
            return dict(error='run_completed', selection=public_selection(self.data['selection']))
        if name == 'plan_candidates':
            parent = self._parent(arguments.get('parent_candidate_id'))
            if parent is None:
                return dict(error='fully_evaluated_parent_required')
            menu = generate_plans(parent['candidate']['exec_repair'], inspector=self.inspector,
                witnesses=self.data['witnesses'], remaining_attempts=self.budget()['attempts_remaining'])
            self.data['plan_requests'].append(dict(call_sequence=call['sequence'], parent_candidate_id=parent['candidate_id'],
                witness_ids=[w['witness_id'] for w in self.data['witnesses']], menu=menu))
            return public_plan_menu(menu)
        if name != 'execute_plan':
            return dict(error='unknown_tool')
        rationale = arguments.get('rationale')
        edits = arguments.get('edits')
        if not isinstance(rationale, str) or not 1 <= len(rationale.strip()) <= 240:
            return dict(error='rationale_requires_1_to_240_characters')
        parent = self._parent(arguments.get('parent_candidate_id'))
        if not self.data['attempts']:
            if arguments.get('parent_candidate_id') is not None or edits != []:
                return dict(error='seed_requires_null_parent_and_empty_edits')
            nodes = [domain.normalize(self.config['starting_candidate'])]
        else:
            if parent is None or not isinstance(edits, list) or not 1 <= len(edits) <= 2:
                return dict(error='evaluated_parent_and_one_or_two_edits_required')
            nodes, current = [], domain.normalize(parent['candidate']['exec_repair'])
            for edit in edits:
                if not isinstance(edit, dict) or set(edit) != {'field', 'value'} or edit['field'] not in current.params:
                    return dict(error='invalid_edit')
                try:
                    child = domain.normalize(dict(task_id=current.task_id, params=dict(current.params) | {edit['field']: edit['value']}))
                except (TypeError, ValueError):
                    return dict(error='invalid_edit_value')
                if not domain.is_adjacent(current, child):
                    return dict(error='each_step_must_change_one_field')
                nodes.append(child)
                current = child
        results, parent_id = [], arguments.get('parent_candidate_id')
        for step, node in enumerate(nodes):
            result = self._attempt(node, parent_id, rationale, call, step)
            results.append(result)
            if result.get('accepted') is True or result.get('status') not in ('evaluated', 'cached_evaluation'):
                break
            parent_id = result['candidate_id']
        return dict(steps=results, selection=public_selection(self.data['selection']))

    def _parent(self, cid):
        return next((r for r in self.data['candidates'] if r['candidate_id'] == cid), None)

    def _attempt(self, node, parent_id, rationale, call, step):
        cid = node_id(node, self.config['target'])
        previous = self._parent(cid)
        if previous is not None:
            call['cache_hits'] += 1
            return dict(previous['feedback'], status='cached_evaluation')
        blocked = next((a for a in self.data['attempts'] if a['candidate_id'] == cid
                        and a['parent_candidate_id'] == parent_id and a['status'] == 'blocked'), None)
        if blocked is not None:
            call['cache_hits'] += 1
            return dict(blocked['feedback'], status='cached_blocked_edge')
        if self.budget()['attempts_remaining'] == 0 or self.elapsed() >= 900:
            return dict(status='budget_exhausted')
        parent = self._parent(parent_id)
        attempt = dict(attempt_index=len(self.data['attempts']), candidate_id=cid, exec_repair=node.to_dict(),
                       parent_candidate_id=parent_id, rationale=rationale, call_sequence=call['sequence'], plan_step=step,
                       status='running', started_utc=now(), finished_utc=None, elapsed_s=None,
                       full_evaluation_charged=False, precheck=None, feedback=None)
        self.data['attempts'].append(attempt)
        call['attempt_indices'].append(attempt['attempt_index'])
        self.persist()
        start = perf_counter()
        try:
            if parent is None:
                screen = self.inspector.bounds(node.to_dict())
                precheck = dict(blocked=False, seed_bypass=True, new_unsafe_accesses=[],
                                candidate_status=screen['status'], unsafe_accesses=screen['unsafe_accesses'])
            else:
                precheck = self.inspector.edge(parent['candidate']['exec_repair'], node.to_dict())
                precheck['seed_bypass'] = False
            attempt['precheck'] = precheck
            if precheck['blocked']:
                attempt.update(status='blocked', feedback=dict(candidate_id=cid, candidate=node.to_dict(),
                    status='blocked', accepted=False, numeric=None, verifier=None, precheck=deepcopy(precheck)))
            else:
                attempt['full_evaluation_charged'] = True
                self.persist()
                arguments = dict(exec_repair=node.to_dict(), parent_candidate_id=parent_id, rationale=rationale)
                row, feedback = self.evaluate(arguments, len(self.data['candidates']))
                candidate = row['candidate']
                self._validate_export(row, cid)
                if (row['candidate_id'] != cid or candidate.get('exec_repair') != node.to_dict()
                        or candidate.get('kernel') != self.config['workload']
                        or candidate.get('parent') != parent_id or candidate.get('rewrites') != []
                        or candidate.get('schedule') != dict(threads=128, vector_width=1)
                        or row['iteration'] != len(self.data['candidates'])):
                    raise ValueError('pipeline changed candidate identity or provenance')
                if row.get('accepted') and not verified(row):
                    raise ValueError('acceptance without numeric pass and equivalence')
                if (feedback['candidate_id'] != cid or feedback['candidate'] != candidate
                        or feedback['accepted'] != row['accepted'] or feedback['numeric'] != row.get('numeric')):
                    raise ValueError('public feedback does not match real row')
                feedback = deepcopy(feedback)
                actual_verifier = row.get('verifier')
                if actual_verifier is None:
                    feedback['verifier'] = None
                elif self.config['condition'] == 'B':
                    feedback['verifier'] = dict(gate='passed' if verified(row) else 'rejected')
                else:
                    raw = [{k: deepcopy(v) for k, v in diag.items() if k not in ('hint', 'hint_source', 'source_mapping')}
                           for diag in actual_verifier.get('diagnostics', [])]
                    feedback['verifier'] = dict(gate='passed' if verified(row) else 'rejected',
                                                verdict=actual_verifier['verdict'], diagnostics=raw)
                feedback.update(status='evaluated', precheck=deepcopy(precheck))
                attempt.update(status='evaluated', feedback=feedback)
                self.data['candidates'].append(dict(row, feedback=feedback))
                if verified(row):
                    self._select(row)
                # Commit the genuine GPU result before optional source analysis.
                if self.config['condition'] == 'C_exec' and not verified(row):
                    self.data['pending_source_analysis'] = cid
                self.persist()
                if self.config['condition'] == 'C_exec' and not verified(row):
                    additions = []
                    for diag in (feedback.get('verifier') or {}).get('diagnostics', []):
                        try:
                            witness = self.inspector.extract(node.to_dict(), diag)
                        except InspectionLimit:
                            additions.append(dict(confidence='unknown', reason='inspection_budget_exhausted'))
                            break
                        self.data['witness_extractions'].append(dict(candidate_id=cid, witness=deepcopy(witness)))
                        additions.append(dict(witness_id=witness['witness_id'], confidence=witness['confidence'], reason=witness['reason']))
                        if witness['confidence'] == 'source_reconstructed':
                            # Equivalent source event identities represent one retained constraint.
                            semantic = lambda w: node_key(dict(kind=w['kind'], family=w['source_family'],
                                provider=w['provider_version'], contract=w['source_contract'],
                                ids=sorted(e['event_id'] for e in w['events'])))
                            if semantic(witness) not in {semantic(w) for w in self.data['witnesses']}:
                                self.data['witnesses'].append(witness)
                    feedback['executable_evidence'] = additions
                    self.data['pending_source_analysis'] = None
        except InspectionLimit:
            attempt.update(status='inspection_exhausted', feedback=dict(candidate_id=cid, status='inspection_exhausted',
                accepted=False, numeric=None, verifier=None, error='source_inspection_budget_exhausted'))
        except BaseException:
            if attempt['status'] == 'running':
                attempt.update(status='error', feedback=dict(candidate_id=cid, status='error', accepted=False,
                                                            error='evaluation_error'))
            raise
        finally:
            attempt.update(finished_utc=now(), elapsed_s=perf_counter()-start)
            self.persist()
        return deepcopy(attempt['feedback'])

    def _select(self, row):
        self.data['selection'] = dict(candidate_id=row['candidate_id'], selected_iteration=row['iteration'],
            outcome='selected', stop_reason='first_verified_repair', completed=True, selected_utc=now(),
            ground_truth_correct=row.get('ground_truth_correct'), verifier=deepcopy(row['verifier']))

    def _finish(self, cid):
        selected = self.data['selection']
        if selected:
            return public_selection(selected) if cid == selected['candidate_id'] else dict(error='selection_already_committed', selection=public_selection(selected))
        reason = self.exhausted()
        if cid is not None or reason is None:
            return dict(error='no_verified_repair_or_budget_still_available')
        self.data['selection'] = dict(candidate_id=None, outcome='no_accepted_candidate', stop_reason=reason,
                                      completed=True, selected_utc=now(), ground_truth_correct=None)
        return public_selection(self.data['selection'])
