"""Shared automatic all-parent planning with a separately charged witness filter.

Only real Pipeline entries spend the primary budget. Source previews never
establish an evaluated parent or correctness. The checkpoint is the sole commit
record; JSONL files are rebuildable views. No preflight/result table is read.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from time import perf_counter
import traceback

from . import filter_repair as domain
from .repair_planner import SourceInspector, InspectionLimit, node_key, unsafe_key

CONDITIONS = ('B_plan', 'C_text', 'C_filter')
SCHEMA = 'cakev.filter-checkpoint/v1'
MENU_SCHEMA = 'cakev.filter-menu/v1'


def now(): return datetime.now(timezone.utc).isoformat()


def atomic(path, value, *, lines=False):
    data = ''.join(json.dumps(x, sort_keys=True)+'\n' for x in value) if lines else json.dumps(value, indent=2)+'\n'
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(data); stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def node_id(value, target='sm_89'):
    node = domain.normalize(value)
    return digest(dict(kernel=domain.task_spec(node.task_id)['kernel'],
        schedule=dict(threads=128, vector_width=1), rewrites=[node.metadata_token], target=target))[:12]


def verified(row):
    return (row.get('accepted') is True and (row.get('numeric') or {}).get('passed') is True
            and (row.get('verifier') or {}).get('verdict') == 'equivalent')


def public_selection(selection):
    if selection is None: return None
    return {key: deepcopy(selection[key]) for key in
            ('candidate_id', 'selected_iteration', 'outcome', 'stop_reason', 'completed', 'selected_utc') if key in selection}


def semantic_witness(witness):
    return node_key(dict(kind=witness['kind'], family=witness['source_family'],
        provider=witness['provider_version'], contract=witness['source_contract'],
        ids=sorted(event['event_id'] for event in witness['events'])))


class FilterSession:
    def __init__(self, run_dir, task, evaluate):
        self.run_dir = Path(run_dir).resolve()
        self.config = json.loads((self.run_dir/'run.json').read_text(encoding='utf-8'))
        c = self.config
        if (c.get('profile'), c.get('full_evaluation_budget'), c.get('max_tool_calls'),
            c.get('max_source_inspections'), c.get('max_witness_replays'), c.get('timeout')) != (
                'filter_repair', 5, 24, 256, 512, 900):
            raise ValueError('incorrect frozen automatic-filter configuration')
        if c.get('target') not in ('sm_75', 'sm_80', 'sm_89'):
            raise ValueError('unsupported target')
        if c.get('token_budget',300000)!=300000:
            raise ValueError('incorrect observed token threshold')
        if c.get('condition') not in CONDITIONS or c.get('arm') != ('B' if c['condition']=='B_plan' else 'C'):
            raise ValueError('feedback condition/arm mismatch')
        if (c.get('workload') != domain.task_spec(c['task_id'])['kernel'] or
                c.get('starting_candidate') != domain.starting_variant(c['task_id']).to_dict()):
            raise ValueError('task or prescribed seed mismatch')
        self.task, self.evaluate = task, evaluate
        self.private = self.run_dir/'private'; self.private.mkdir(parents=True, exist_ok=True)
        self.path = self.private/'checkpoint.json'
        self.data = (json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else
            dict(schema=SCHEMA, config_sha256=digest(c), started_utc=now(), calls=[], attempts=[], candidates=[],
                inspection_cache={}, inspections=[], witnesses=[], witness_extractions=[], menus=[],
                current_menu=None, pending_refresh=None, selection=None, recoveries=[]))
        self.lock = threading.RLock()
        self.inspector = SourceInspector(domain=domain, event_provider=domain.source_event_provider,
            cache=self.data['inspection_cache'], ledger=self.data['inspections'], max_inspections=256,
            max_replays=512, persist=self.persist)
        self._validate()
        recovered = []
        for collection in ('calls', 'attempts', 'inspections'):
            for item in self.data[collection]:
                if item.get('status') in ('running', 'screening', 'evaluating'):
                    item.update(status='interrupted', finished_utc=now())
                    recovered.append(dict(collection=collection, index=item.get('sequence', item.get('attempt_index'))))
        if recovered:
            self.data['recoveries'].append(dict(at=now(), interrupted=recovered,
                rule='Interrupted reservations remain charged; no Pipeline entry is automatically rerun.'))
        for attempt in self.data['attempts']:
            if attempt['status']=='evaluated' and attempt.get('finished_utc') is None:
                attempt.update(finished_utc=now(),recovered_committed_result=True)
        for row in self.data['candidates']:
            if verified(row) and self.data['selection'] is None: self._select(row)
        self.persist()
        if self.data['pending_refresh'] is not None and self.data['selection'] is None:
            self._refresh()

    def _validate(self):
        d = self.data
        if d['schema'] != SCHEMA or d['config_sha256'] != digest(self.config):
            raise ValueError('checkpoint/config identity changed')
        if (sum(a.get('full_evaluation_charged', False) for a in d['attempts']) > 5 or
                len(d['inspections']) > 256 or sum(i.get('reserved_replays', 0) for i in d['inspections']) > 512 or
                sum(c.get('budget_charged', False) for c in d['calls']) > 24):
            raise ValueError('checkpoint exceeds frozen resource budget')
        if [a['attempt_index'] for a in d['attempts']] != list(range(len(d['attempts']))):
            raise ValueError('attempt order changed')
        charged = [a for a in d['attempts'] if a.get('full_evaluation_charged')]
        if [a['full_evaluation_index'] for a in charged] != list(range(len(charged))):
            raise ValueError('Pipeline reservation order changed')
        rows = {r['candidate_id']:r for r in d['candidates']}
        if len(rows) != len(d['candidates']): raise ValueError('duplicate completed evaluation')
        seen = {}
        for a in d['attempts']:
            node = domain.normalize(a['exec_repair'])
            if node.task_id != self.config['task_id'] or node_id(node,self.config['target']) != a['candidate_id']:
                raise ValueError('candidate identity changed')
            if a['attempt_index']==0:
                if a['parent_candidate_id'] is not None or node.to_dict()!=self.config['starting_candidate']:
                    raise ValueError('first attempt not prescribed seed')
            elif a['parent_candidate_id'] not in seen or not domain.is_adjacent(seen[a['parent_candidate_id']],node):
                raise ValueError('parent not previously evaluated')
            if a['status']=='evaluated':
                row=rows[a['candidate_id']]
                self._validate_row(row,node,a['parent_candidate_id'],a['full_evaluation_index'])
                seen[a['candidate_id']]=node
        if self.config['condition']!='C_filter' and (d['witnesses'] or d['witness_extractions']):
            raise ValueError('executable evidence leaked across conditions')
        good=[r for r in d['candidates'] if verified(r)]
        if good and (len(good)!=1 or d['candidates'][-1]['candidate_id']!=good[0]['candidate_id']):
            raise ValueError('evaluation after verified repair')
        selected=d['selection']
        if selected and selected['candidate_id'] is not None:
            if not good or selected['candidate_id']!=good[0]['candidate_id']:
                raise ValueError('selection is not first verified repair')

    def persist(self):
        atomic(self.path,self.data)
        for key in ('calls','attempts','candidates','inspections','menus','witness_extractions'):
            name='tool_calls' if key=='calls' else key
            atomic(self.private/(name+'.jsonl'),self.data[key],lines=True)
        if self.data['selection'] is not None: atomic(self.private/'selection.json',self.data['selection'])

    def elapsed(self):
        return max(0.0,(datetime.now(timezone.utc)-datetime.fromisoformat(self.data['started_utc'])).total_seconds())

    def budget(self):
        full=sum(a.get('full_evaluation_charged',False) for a in self.data['attempts'])
        calls=sum(c.get('budget_charged',False) for c in self.data['calls'])
        return dict(full_evaluations=full,full_evaluations_remaining=max(0,5-full),
            completed_evaluations=len(self.data['candidates']),attempt_records=len(self.data['attempts']),
            tool_calls_used=calls,tool_calls_remaining=max(0,24-calls),time_remaining_s=max(0,900-self.elapsed()),
            completed=self.data['selection'] is not None,**self.inspector.resources())

    def exhausted(self):
        b=self.budget()
        external=self.external_stop()
        if external is not None: return external['reason']
        if not b['full_evaluations_remaining']: return 'full_evaluation_budget_exhausted'
        if not b['tool_calls_remaining']: return 'tool_budget_exhausted'
        if not b['time_remaining_s']: return 'time_budget_exhausted'
        menu=self.data['current_menu']
        if menu and not menu['selectable_plans']:
            return 'no_admissible_plan_within_remaining_budget'
        if menu and not b['inspections_remaining'] and not any(p['bounds_status']=='pass' for p in menu['selectable_plans']):
            return 'source_budget_prevents_required_bounds'
        return None

    def external_stop(self):
        path=self.private/'external_budget_stop.json'
        if not path.exists(): return None
        receipt=json.loads(path.read_text(encoding='utf-8'))
        if (receipt.get('schema')!='cakev.external-budget-stop/v1' or
                receipt.get('reason') not in ('token_budget_exhausted','wall_time_budget_exhausted')):
            raise ValueError('invalid external budget stop receipt')
        if receipt['reason']=='token_budget_exhausted':
            usage=receipt.get('usage')
            if not isinstance(usage,dict): raise ValueError('token stop requires observed usage')
            inputs=usage.get('input_tokens');outputs=usage.get('output_tokens')
            if (receipt.get('threshold')!=300000 or type(inputs) is not int or type(outputs) is not int
                    or min(inputs,outputs)<0 or inputs+outputs<300000 or usage.get('total_tokens')!=inputs+outputs):
                raise ValueError('token stop does not document an observed threshold crossing')
        return receipt

    def _parent(self,cid):
        return next((r for r in self.data['candidates'] if r['candidate_id']==cid),None)

    def public_menu(self):
        m=self.data['current_menu']
        if m is None: return None
        fields=('plan_id','parent_candidate_id','edits','length','purpose','witness_status','bounds_status')
        return dict(schema=MENU_SCHEMA,revision=m['revision'],plans=[{k:deepcopy(p[k]) for k in fields} for p in m['selectable_plans']],
            counts=deepcopy(m['counts']),parent_count=len(self.data['candidates']),
            interpretation='Possible repair is not verified correctness. Persistent one-step prefixes remain selectable when another full evaluation remains. Unknown evidence never excludes a plan.')

    def call(self,name,arguments):
        with self.lock:
            if self.data['pending_refresh'] is not None and self.data['selection'] is None: self._refresh()
            call=dict(sequence=len(self.data['calls']),name=name,arguments=deepcopy(arguments),status='running',
                started_utc=now(),elapsed_s=None,response=None,budget_charged=self.budget()['tool_calls_remaining']>0,
                attempt_indices=[],cache_hits=0,refresh_revisions=[],between_prefix_reassessments=[])
            self.data['calls'].append(call);self.persist();start=perf_counter()
            try:
                if name!='finish' and (not call['budget_charged'] or self.elapsed()>=900 or self.external_stop() is not None):
                    response=dict(error='tool_time_or_token_budget_exhausted')
                else: response=self._dispatch(name,arguments,call)
                call.update(status='completed',response=response)
            except Exception as error:
                call.update(status='error',response=dict(error='tool_error',message=type(error).__name__),traceback=traceback.format_exc())
            finally:
                call.update(finished_utc=now(),elapsed_s=perf_counter()-start)
                call['response']=dict(call['response'] or {},menu=self.public_menu(),budget=self.budget())
                self.persist()
            return deepcopy(call['response'])

    def _dispatch(self,name,args,call):
        if name=='describe_task': return deepcopy(self.task)
        if name=='list_candidates':
            return dict(candidates=[deepcopy(a.get('feedback')) for a in self.data['attempts']],
                evaluated_parents=[dict(candidate_id=r['candidate_id'],exec_repair=r['candidate']['exec_repair'],iteration=r['iteration']) for r in self.data['candidates']])
        if name=='finish': return self._finish(args.get('candidate_id'))
        if name!='execute_plan': return dict(error='unknown_tool')
        if self.data['selection']: return dict(error='run_completed',selection=public_selection(self.data['selection']))
        rationale=args.get('rationale')
        if not isinstance(rationale,str) or not 1<=len(rationale.strip())<=240: return dict(error='rationale_requires_1_to_240_characters')
        if not self.data['attempts']:
            if args.get('menu_revision') is not None or args.get('plan_id') is not None:
                return dict(error='seed_requires_null_revision_and_plan')
            plan=dict(plan_id='seed',parent_candidate_id=None,candidates=[self.config['starting_candidate']],length=1,purpose='seed')
        else:
            menu=self.data['current_menu']
            if menu is None or type(args.get('menu_revision')) is not int or args['menu_revision']!=menu['revision']:
                return dict(error='current_menu_revision_required')
            plan=next((p for p in menu['selectable_plans'] if p['plan_id']==args.get('plan_id')),None)
            if plan is None: return dict(error='selectable_plan_id_required')
            plan=deepcopy(plan)
        call['selected_plan']=deepcopy(plan);self.persist()
        results=[];parent_id=plan['parent_candidate_id']
        for step,value in enumerate(plan['candidates']):
            if step:
                reassessment=self._reassess(value,parent_id,call,step)
                call['between_prefix_reassessments'].append(reassessment);self.persist()
                if reassessment['status']=='filtered_terminal':
                    results.append(dict(status='filtered_terminal',candidate_id=node_id(value,self.config['target']),
                        accepted=False,full_evaluation_charged=False,witness_status='persists'))
                    break
            result=self._attempt(domain.normalize(value),parent_id,rationale,call,step)
            results.append(result)
            if result.get('accepted') is True or result.get('status') not in ('evaluated','cached_evaluation'): break
            parent_id=result['candidate_id']
        return dict(steps=results,selection=public_selection(self.data['selection']))

    def _bounded(self,operation):
        if self.elapsed()>=900 or self.external_stop() is not None: raise InspectionLimit('time_or_token_budget_exhausted')
        return operation()

    def _edge(self,parent,child):
        before=self._bounded(lambda:self.inspector.bounds(parent))
        after=self._bounded(lambda:self.inspector.bounds(child))
        keys={unsafe_key(e) for e in before['unsafe_accesses']}
        new=[e for e in after['unsafe_accesses'] if unsafe_key(e) not in keys]
        return dict(blocked=bool(new),new_unsafe_accesses=new,parent_status=before['status'],candidate_status=after['status'])

    def _validate_row(self,row,node,parent_id,iteration):
        cid=node_id(node,self.config['target']);candidate=row['candidate'];export=row.get('export')
        if isinstance(export,dict) and (export.get('target')!=self.config['target'] or export.get('candidate_id')!=cid):
            raise ValueError('export target/candidate identity mismatch')
        if (row['candidate_id']!=cid or row['iteration']!=iteration or candidate.get('exec_repair')!=node.to_dict()
                or candidate.get('kernel')!=self.config['workload'] or candidate.get('parent')!=parent_id
                or candidate.get('rewrites')!=[] or candidate.get('schedule')!=dict(threads=128,vector_width=1)):
            raise ValueError('Pipeline changed candidate identity/provenance')
        if row.get('accepted') and not verified(row): raise ValueError('acceptance without numeric pass and equivalence')

    def _feedback(self,row,feedback,precheck):
        if (feedback['candidate_id']!=row['candidate_id'] or feedback['candidate']!=row['candidate']
                or feedback['accepted']!=row['accepted'] or feedback['numeric']!=row.get('numeric')):
            raise ValueError('public feedback differs from actual row')
        result=deepcopy(feedback);actual=row.get('verifier')
        if actual is None: result['verifier']=None
        elif self.config['condition']=='B_plan': result['verifier']=dict(gate='passed' if verified(row) else 'rejected')
        else:
            raw=[{k:deepcopy(v) for k,v in diag.items() if k not in ('hint','hint_source','source_mapping')} for diag in actual.get('diagnostics',[])]
            result['verifier']=dict(gate='passed' if verified(row) else 'rejected',verdict=actual['verdict'],diagnostics=raw)
        result.update(status='evaluated',precheck=deepcopy(precheck),full_evaluation_charged=True)
        return result

    def _schedule_refresh(self,attempt):
        self.data['pending_refresh']=dict(trigger_attempt=attempt['attempt_index'],trigger_candidate_id=attempt['candidate_id'],
            extract_candidate_id=attempt['candidate_id'] if attempt['status']=='evaluated' else None,
            extraction_index=0,revision=len(self.data['menus'])+1,started_utc=now(),resources_before=self.inspector.resources())
        self.persist();self._refresh()

    def _attempt(self,node,parent_id,rationale,call,step):
        cid=node_id(node,self.config['target']);previous=self._parent(cid)
        if previous is not None:
            call['cache_hits']+=1
            return dict(previous['feedback'],status='cached_evaluation',full_evaluation_charged=False)
        if not self.budget()['full_evaluations_remaining'] or self.elapsed()>=900 or self.external_stop() is not None:
            return dict(status='budget_exhausted',candidate_id=cid,full_evaluation_charged=False)
        parent=self._parent(parent_id)
        if parent_id is not None and (parent is None or not domain.is_adjacent(parent['candidate']['exec_repair'],node)):
            return dict(status='invalid_parent_edge',candidate_id=cid,full_evaluation_charged=False)
        attempt=dict(attempt_index=len(self.data['attempts']),candidate_id=cid,exec_repair=node.to_dict(),
            parent_candidate_id=parent_id,rationale=rationale,call_sequence=call['sequence'],plan_step=step,
            status='screening',started_utc=now(),finished_utc=None,elapsed_s=None,full_evaluation_charged=False,
            full_evaluation_index=None,precheck=None,feedback=None)
        self.data['attempts'].append(attempt);call['attempt_indices'].append(attempt['attempt_index']);self.persist();start=perf_counter()
        try:
            if parent is None:
                screen=self._bounded(lambda:self.inspector.bounds(node.to_dict()))
                precheck=dict(blocked=False,seed_bypass=True,candidate_status=screen['status'],unsafe_accesses=screen['unsafe_accesses'],new_unsafe_accesses=[])
            else: precheck=dict(self._edge(parent['candidate']['exec_repair'],node.to_dict()),seed_bypass=False)
            attempt['precheck']=precheck
            if precheck['blocked']:
                attempt.update(status='blocked',feedback=dict(candidate_id=cid,status='bounds_blocked',accepted=False,
                    numeric=None,verifier=None,precheck=deepcopy(precheck),full_evaluation_charged=False))
            else:
                if self.elapsed()>=900 or self.external_stop() is not None:
                    attempt.update(status='external_or_time_stop',feedback=dict(candidate_id=cid,status='external_or_time_stop',
                        accepted=False,full_evaluation_charged=False))
                    return deepcopy(attempt['feedback'])
                attempt.update(full_evaluation_index=self.budget()['full_evaluations'],full_evaluation_charged=True,status='evaluating')
                self.persist();pipeline_start=perf_counter()
                try: row,feedback=self.evaluate(dict(exec_repair=node.to_dict(),parent_candidate_id=parent_id,rationale=rationale),attempt['full_evaluation_index'])
                finally: attempt['evaluation_elapsed_s']=perf_counter()-pipeline_start
                self._validate_row(row,node,parent_id,attempt['full_evaluation_index'])
                feedback=self._feedback(row,feedback,precheck)
                attempt.update(status='evaluated',feedback=feedback)
                self.data['candidates'].append(dict(row,feedback=feedback))
                if verified(row): self._select(row)
            if self.data['selection'] is None:
                self._schedule_refresh(attempt);call['refresh_revisions'].append(self.data['current_menu']['revision'])
            else: self.persist()
        except InspectionLimit:
            attempt.update(status='bounds_unchecked_budget',feedback=dict(candidate_id=cid,status='bounds_unchecked_budget',
                accepted=False,numeric=None,verifier=None,full_evaluation_charged=False))
        except BaseException as error:
            if attempt['status'] in ('screening','evaluating'):
                attempt.update(status='error',feedback=dict(candidate_id=cid,status='evaluation_error',accepted=False,
                    full_evaluation_charged=attempt['full_evaluation_charged']))
                self.data['pending_refresh']=dict(trigger_attempt=attempt['attempt_index'],trigger_candidate_id=cid,
                    extract_candidate_id=None,extraction_index=0,revision=len(self.data['menus'])+1,
                    started_utc=now(),resources_before=self.inspector.resources())
                self.persist()
                if isinstance(error,Exception): self._refresh()
            raise
        finally:
            attempt.update(finished_utc=now(),elapsed_s=perf_counter()-start);self.persist()
        return deepcopy(attempt['feedback'])

    def _paths(self,remaining):
        evaluated={node_key(r['candidate']['exec_repair']) for r in self.data['candidates']}
        paths=[]
        if not remaining: return paths
        for row in self.data['candidates']:
            parent=domain.normalize(row['candidate']['exec_repair']);field_order=list(parent.params)
            for first in domain.neighbors(parent):
                if node_key(first) in evaluated: continue
                candidates=[(first,)]
                if remaining>=2:
                    candidates += [(first,last) for last in domain.neighbors(first)
                                   if node_key(last) not in evaluated and node_key(last)!=node_key(first)]
                for nodes in candidates:
                    previous=parent;edits=[];ordering=[]
                    for node in nodes:
                        field,=domain.changed_fields(previous,node)
                        edits.append(dict(field=field,value=node.params[field]))
                        ordering.append((field_order.index(field),node_key(node.params[field])));previous=node
                    plan_id=digest(dict(parent=row['candidate_id'],nodes=[n.to_dict() for n in nodes]))[:16]
                    paths.append(dict(plan_id=plan_id,parent_candidate_id=row['candidate_id'],parent_iteration=row['iteration'],
                        parent=parent.to_dict(),candidates=[n.to_dict() for n in nodes],edits=edits,length=len(nodes),
                        endpoint_key=node_key(nodes[-1]),ordering=(len(nodes),row['iteration'],tuple(ordering))))
        return sorted(paths,key=lambda p:p['ordering'])

    def _refresh(self):
        pending=self.data['pending_refresh']
        if pending is None: return
        start=perf_counter();before=pending['resources_before'];remaining=self.budget()['full_evaluations_remaining']
        paths=self._paths(remaining);feasible={};blocked=[];unchecked=[]
        # Shared bounds stage always precedes condition-specific extraction/replay.
        needed={node_key(value):value for path in paths for value in [path['parent'],*path['candidates']]}
        bounds={}
        for key,value in sorted(needed.items()):
            try: bounds[key]=self._bounded(lambda:self.inspector.bounds(value))
            except InspectionLimit: bounds[key]=None
        for path in paths:
            previous=path['parent'];edges=[]
            unknown=False
            for child in path['candidates']:
                left,right=bounds[node_key(previous)],bounds[node_key(child)]
                if left is None or right is None:
                    unknown=True;edges.append(dict(blocked=None,status='unknown'))
                else:
                    keys={unsafe_key(event) for event in left['unsafe_accesses']}
                    new=[event for event in right['unsafe_accesses'] if unsafe_key(event) not in keys]
                    edges.append(dict(blocked=bool(new),new_unsafe_accesses=new,parent_status=left['status'],candidate_status=right['status']))
                previous=child
                if edges[-1]['blocked'] is True: break
            path['bounds_status']='blocked' if any(e['blocked'] is True for e in edges) else 'unknown' if unknown else 'pass'
            path['bounds_edges']=edges
            if path['bounds_status']=='blocked': blocked.append(path);continue
            if path['bounds_status']=='unknown': unchecked.append(path['plan_id'])
            feasible.setdefault(path['endpoint_key'],[]).append(path)
        if self.config['condition']=='C_filter' and pending['extract_candidate_id'] is not None:
            row=self._parent(pending['extract_candidate_id'])
            diagnostics=(row['feedback'].get('verifier') or {}).get('diagnostics',[])
            for index in range(pending['extraction_index'],len(diagnostics)):
                try: witness=self._bounded(lambda:self.inspector.extract(row['candidate']['exec_repair'],diagnostics[index]))
                except InspectionLimit:
                    witness=dict(confidence='unknown',reason='inspection_or_time_budget_exhausted')
                self.data['witness_extractions'].append(dict(candidate_id=row['candidate_id'],diagnostic_index=index,
                    refresh_revision=pending['revision'],witness=deepcopy(witness)))
                if witness.get('confidence')=='source_reconstructed' and semantic_witness(witness) not in {semantic_witness(w) for w in self.data['witnesses']}:
                    self.data['witnesses'].append(witness)
                pending['extraction_index']=index+1;self.persist()
        endpoints=[];selectable=[]
        for key,alternatives in feasible.items():
            # Prefer checked paths over unchecked paths, then fixed structural order.
            canonical=min(alternatives,key=lambda p:(p['bounds_status']!='pass',p['ordering']))
            evidence=dict(status='no_witness',replay_count=0,results=[])
            if self.config['condition']=='C_filter':
                try: evidence=self._bounded(lambda:self.inspector.witnesses(canonical['candidates'][-1],self.data['witnesses']))
                except InspectionLimit: evidence=dict(status='unknown',replay_count=0,results=[],reason='inspection_or_time_budget_exhausted')
            persistent=evidence['status']=='persists'
            plan=deepcopy(canonical);plan['witness_status']=evidence['status']
            plan['purpose']='intermediate_prefix' if persistent else 'possible_repair'
            eligible=not persistent or (canonical['length']==1 and remaining>=2)
            endpoints.append(dict(candidate=canonical['candidates'][-1],candidate_id=node_id(canonical['candidates'][-1],self.config['target']),
                canonical_plan_id=canonical['plan_id'],alternative_plan_ids=[p['plan_id'] for p in alternatives],
                canonical_reason='bounds_checked_then_shortest_path_then_first_parent_iteration_then_field_value_order',
                witness_evidence=evidence,repair_goal_eligible=not persistent,prefix_eligible=persistent and eligible))
            if eligible: selectable.append(plan)
        menu=dict(schema=MENU_SCHEMA,revision=pending['revision'],trigger=deepcopy(pending),remaining_full_evaluations=remaining,
            all_evaluated_parents=[r['candidate_id'] for r in self.data['candidates']],
            witness_ids=[w['witness_id'] for w in self.data['witnesses']],paths=paths,bounds_blocked_paths=blocked,
            unchecked_plan_ids=unchecked,endpoints=endpoints,selectable_plans=selectable,
            counts=dict(generated_paths=len(paths),bounds_blocked_paths=len(blocked),bounds_unchecked_paths=len(unchecked),
                base_distinct_endpoints=len(endpoints),witness_excluded_goal_endpoints=sum(not e['repair_goal_eligible'] for e in endpoints),
                remaining_goal_endpoints=sum(e['repair_goal_eligible'] for e in endpoints),
                retained_prefix_endpoints=sum(e['prefix_eligible'] for e in endpoints),selectable_endpoints=len(selectable)),
            resources_before=before,resources_after=self.inspector.resources(),elapsed_s=perf_counter()-start,finished_utc=now())
        self.data['menus'].append(menu);self.data['current_menu']=menu;self.data['pending_refresh']=None;self.persist()

    def _reassess(self,value,parent_id,call,step):
        menu=self.data['current_menu'];remaining=self.budget()['full_evaluations_remaining']
        evidence=dict(status='no_witness',replay_count=0,results=[])
        if self.config['condition']=='C_filter':
            try: evidence=self._bounded(lambda:self.inspector.witnesses(value,self.data['witnesses']))
            except InspectionLimit: evidence=dict(status='unknown',replay_count=0,results=[],reason='inspection_or_time_budget_exhausted')
        filtered=evidence['status']=='persists' and remaining==1
        return dict(step=step,parent_candidate_id=parent_id,candidate_id=node_id(value,self.config['target']),
            menu_revision=menu['revision'] if menu else None,witness_ids=[w['witness_id'] for w in self.data['witnesses']],
            remaining_full_evaluations=remaining,witness_evidence=evidence,
            status='filtered_terminal' if filtered else 'continue_prefix' if evidence['status']=='persists' else 'continue',
            full_evaluation_charged=False,resources=self.inspector.resources())

    def _select(self,row):
        self.data['selection']=dict(candidate_id=row['candidate_id'],selected_iteration=row['iteration'],
            outcome='selected',stop_reason='first_verified_repair',completed=True,selected_utc=now(),
            ground_truth_correct=row.get('ground_truth_correct'),verifier=deepcopy(row['verifier']))
        self.data['pending_refresh']=None
        self.data['current_menu']=None

    def _finish(self,cid):
        selected=self.data['selection']
        if selected:
            return public_selection(selected) if cid==selected['candidate_id'] else dict(error='selection_already_committed',selection=public_selection(selected))
        reason=self.exhausted()
        if cid is not None or reason is None: return dict(error='no_verified_repair_or_budget_still_available')
        self.data['selection']=dict(candidate_id=None,outcome='no_accepted_candidate',stop_reason=reason,completed=True,selected_utc=now())
        return public_selection(self.data['selection'])
