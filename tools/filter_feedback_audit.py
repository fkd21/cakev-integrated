"""Independent replay of public feedback, charged source work and plan menus.

Expected addresses come from tools.filter_evidence, not the running controller or
its event provider. Source rendering is used only to bind a source hash. No GPU,
model, production controller, planner, extract_witness or replay_witness call is
made to fabricate an expected result. Timing fields remain observed quantities.
"""
from copy import deepcopy
from datetime import datetime
import ast
import json
import math
from pathlib import Path

from tools.filter_evidence import (TASKS, accesses, adjacent, all_nodes, bounds_result,
    bounds_screen, candidate_identity, hash_json, node_key, public_domain, seed_node)
from tools.audit_executable_diagnostics import parse_diagnostic


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def without_elapsed(value):
    if isinstance(value, dict):
        return {k: without_elapsed(v) for k, v in value.items() if k != "elapsed_s"}
    if isinstance(value, list):
        return [without_elapsed(v) for v in value]
    return value


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def source_events(node):
    events = []
    for access in accesses(node):
        event = {k: deepcopy(access[k]) for k in ("source_site", "instance", "thread_id", "buffer", "access_kind")}
        event.update(relative_index=access["index"], width_bytes=4)
        event["event_id"] = hash_json([event[k] for k in ("source_site", "instance", "thread_id", "buffer", "access_kind")])
        events.append(event)
    return events


def source_hash(node):
    source = public_domain().render_store(node, TASKS[node["task_id"]]["workload"].removeprefix("f32_"))
    return hash_json(dict(schema="cakev.filter-repair/v1", source=source,
        launch=dict(threads=128, vector_width=1, ctas=1),
        buffer_lengths=dict(X=127, Y=127, Out=127), dtype="f32", buffers_disjoint=True))


def contract():
    return dict(buffer_lengths=dict(X=127, Y=127, Out=127), thread_count=128,
                dtype="fp32", synchronization_free=True, buffers_disjoint=True)


def expected_extract(node, diagnostic):
    """Independent scalar event matching for an actual recorded diagnostic."""
    parsed = parse_diagnostic(diagnostic)
    cost = dict(candidate_checks=0, events_enumerated=0, event_tests=0, pair_tests=0)
    code, message = diagnostic.get("code"), diagnostic.get("message")
    result = dict(schema="cakev.executable-witness/v1", kind=code, confidence="unknown", reason=None,
        source_family=None, provider_version=None, source_hash=None, source_contract=None, events=[],
        diagnostic=dict(code=code, message=message), endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(reason, matched=()):
        result.update(reason=reason, events=list(matched))
        if matched:
            result["confidence"] = "source_reconstructed"
        result["witness_id"] = hash_json(result)
        return result

    if code not in ("DATA_RACE", "OUT_OF_BOUNDS") or not isinstance(message, str):
        return finish("unsupported_diagnostic")
    if parsed is None:
        return finish("unrecognized_or_incomplete_event_identity")
    events = source_events(node)
    cost.update(candidate_checks=1, events_enumerated=len(events))
    result.update(source_family="cakev.filter-repair/v1:" + node["task_id"],
                  provider_version="cakev.filter-source-events/v1", source_hash=source_hash(node), source_contract=contract())
    if code == "DATA_RACE":
        (t1, k1), (t2, k2) = parsed["actors"]
        if t1 == t2:
            return finish("same_thread_is_not_an_interthread_race")
        first = [e for e in events if (e["thread_id"], e["access_kind"]) == (t1, k1)]
        second = [e for e in events if (e["thread_id"], e["access_kind"]) == (t2, k2)]
        cost["event_tests"] = len(events)
        if any(not 0 <= e["relative_index"] < 127 for e in first + second):
            return finish("reported_threads_have_unresolved_out_of_bounds_events")
        pairs = [(a, b) for a in first for b in second if a["buffer"] == b["buffer"]
                 and a["relative_index"] == b["relative_index"] and "write" in (a["access_kind"], b["access_kind"])]
        cost["pair_tests"] = len(first) * len(second)
        if len(pairs) != 1:
            return finish("ambiguous_source_conflict" if pairs else "no_legal_source_conflict")
        return finish("unique_legal_conflict_for_reported_threads_not_exact_ptx_mapping", pairs[0])
    if parsed["width"] != 4:
        return finish("unsupported_access_width")
    cost["event_tests"] = len(events)
    matches = [e for e in events if e["thread_id"] == parsed["thread"]
               and (parsed["access_kind"] == "access" or parsed["access_kind"] == e["access_kind"])
               and not 0 <= e["relative_index"] < 127]
    if len(matches) != 1:
        return finish("ambiguous_out_of_bounds_event" if matches else "no_out_of_bounds_source_event")
    return finish("unique_out_of_bounds_event_not_exact_ptx_mapping", matches)


def expected_replay(witness, node):
    cost = dict(candidate_checks=1, events_enumerated=0, event_tests=0, pair_tests=0)
    result = dict(schema="cakev.witness-replay/v1", status="unknown", reason=None,
        witness_id=witness["witness_id"], origin_source_hash=None, candidate_source_hash=None, events=[],
        endpoint_only=True, clear_is_equivalence=False, cost=cost)

    def finish(status, reason):
        result.update(status=status, reason=reason)
        return result

    if witness["confidence"] != "source_reconstructed":
        cost["candidate_checks"] = 0
        return finish("unknown", "witness_not_uniquely_mapped")
    events = source_events(node)
    cost["events_enumerated"] = len(events)
    result.update(origin_source_hash=witness["source_hash"], candidate_source_hash=source_hash(node))
    if witness["source_family"] != "cakev.filter-repair/v1:" + node["task_id"]:
        return finish("unknown", "incompatible_source_family_or_provider")
    indexed = {e["event_id"]: e for e in events}
    current = [indexed.get(e["event_id"]) for e in witness["events"]]
    result["events"] = current
    cost["event_tests"] = len(current)
    if any(e is None for e in current):
        return finish("cleared", "historical_event_disabled_in_complete_source_model")
    outside = [not 0 <= e["relative_index"] < 127 for e in current]
    if witness["kind"] == "OUT_OF_BOUNDS":
        persists = outside[0]
    elif any(outside):
        return finish("unknown", "historical_race_event_now_out_of_bounds")
    else:
        a, b = current
        cost["pair_tests"] = 1
        persists = a["thread_id"] != b["thread_id"] and a["buffer"] == b["buffer"] and a["relative_index"] == b["relative_index"] and "write" in (a["access_kind"], b["access_kind"])
    return finish("persists" if persists else "cleared", "historical_fault_reproduced" if persists else "historical_fault_not_reproduced")


class Limit(Exception):
    pass


class InspectionAudit:
    """Consume the actual work ledger as independently requested work occurs."""
    def __init__(self, ledger, check):
        self.ledger, self.check, self.position, self.cache = ledger, check, 0, {}
        self.allow_boundary_stop=False;self.final_cache={}

    def run(self, kind, node, extra, expected, reserved=0):
        key = hash_json(dict(kind=kind, candidate=node, extra=extra))[:16]
        if self.allow_boundary_stop and self.position>=len(self.ledger):
            remaining_hits=(self.final_cache.get(key) or {}).get('cache_hits',0)-(self.cache.get(key) or {}).get('cache_hits',0)
            if key not in self.cache or remaining_hits<=0:raise Limit()
        if key in self.cache:
            self.cache[key]["cache_hits"] += 1
            return deepcopy(self.cache[key]["result"])
        charged = sum(i.get("reserved_replays", 0) for i in self.ledger[:self.position])
        if self.position >= 256 or charged + reserved > 512:
            raise Limit()
        if self.position >= len(self.ledger):
            raise ValueError("missing charged source inspection")
        actual = self.ledger[self.position]
        for field, value in dict(sequence=self.position, kind=kind, key=key, candidate=node,
                                 extra=extra, status="completed", reserved_replays=reserved).items():
            self.check(actual.get(field) == value, "inspection %d %s mismatch" % (self.position, field))
        self.check(finite(actual.get("elapsed_s")), "invalid inspection elapsed time")
        self.check(without_elapsed(actual.get("result")) == without_elapsed(expected()), "inspection result differs from independent source calculation")
        self.position += 1
        # Actual nondeterministic timing is retained, after semantic comparison.
        self.cache[key] = dict(result=deepcopy(actual["result"]), cache_hits=0)
        return deepcopy(actual["result"])

    def bounds(self, node):
        return self.run("bounds", node, None, lambda: bounds_result(node))

    def edge(self, parent, child):
        self.bounds(parent)
        self.bounds(child)
        expected = bounds_screen(parent, child)
        return {k: v for k, v in expected.items() if k != "seed_bypass"}

    def extract(self, node, diagnostic):
        return self.run("witness_extract", node, diagnostic, lambda: expected_extract(node, diagnostic))

    def witnesses(self, node, witnesses):
        if self.allow_boundary_stop and self.position>=len(self.ledger) and not witnesses:raise Limit()
        if not witnesses:
            return dict(status="no_witness", replay_count=0, results=[])
        ordered = sorted(deepcopy(witnesses), key=canonical)
        def expected():
            results = [expected_replay(w, node) for w in ordered]
            states = {r["status"] for r in results}
            return dict(status="persists" if "persists" in states else "unknown" if "unknown" in states else "cleared",
                        replay_count=len(results), results=results)
        return self.run("witness_set", node, ordered, expected, len(ordered))

    def resources(self):
        done = self.ledger[:self.position]
        charged = sum(x.get("reserved_replays", 0) for x in done)
        return dict(source_inspections=self.position, bounds_inspections=sum(x["kind"] == "bounds" for x in done),
            witness_candidate_inspections=sum(x["kind"] == "witness_set" for x in done),
            witness_extractions=sum(x["kind"] == "witness_extract" for x in done),
            witness_replays=sum((x.get("result") or {}).get("replay_count", 0) for x in done),
            witness_replays_charged=charged, inspection_cache_hits=sum(x["cache_hits"] for x in self.cache.values()),
            inspection_elapsed_s=sum(x["elapsed_s"] for x in done),
            inspections_remaining=max(0, 256-self.position), witness_replays_remaining=max(0, 512-charged))


def identity(node,target):
    return candidate_identity(dict(kernel=TASKS[node['task_id']]['workload'],exec_repair=node,
        schedule=dict(threads=128,vector_width=1),rewrites=[]),target)


def verified(row):
    return row.get('accepted') is True and (row.get('numeric') or {}).get('passed') is True and (row.get('verifier') or {}).get('verdict')=='equivalent'


def public_selection(selection):
    return None if selection is None else {k:deepcopy(selection[k]) for k in
        ('candidate_id','selected_iteration','outcome','stop_reason','completed','selected_utc') if k in selection}


def public_row(row,condition,precheck):
    result={k:deepcopy(row[k]) for k in ('iteration','candidate','candidate_id','accepted','stage','numeric')}
    result.update(diagnostics=[d for d in (row.get('export') or {}).get('diagnostics',[]) if d.get('severity')!='info'],
                  latency_us=None,verifier=None,status='evaluated',precheck=deepcopy(precheck),full_evaluation_charged=True)
    verifier=row.get('verifier')
    if verifier is not None:
        result['verifier']=dict(gate='passed' if verified(row) else 'rejected')
        if condition!='B_plan':
            result['verifier'].update(verdict=verifier['verdict'],diagnostics=[
                {k:deepcopy(v) for k,v in d.items() if k not in ('hint','hint_source','source_mapping')}
                for d in verifier.get('diagnostics',[])])
    return result


def witness_key(witness):
    return canonical(dict(kind=witness['kind'],family=witness['source_family'],provider=witness['provider_version'],
        contract=witness['source_contract'],ids=sorted(e['event_id'] for e in witness['events'])))


def enumerate_paths(rows,remaining):
    """Independent finite graph expansion followed by the declared tie break."""
    if not remaining:return []
    seen={node_key(r['candidate']['exec_repair']) for r in rows};paths=[]
    for row in rows:
        parent=row['candidate']['exec_repair'];nodes=all_nodes(parent['task_id'])
        neighbors=[n for n in nodes if adjacent(parent,n) and node_key(n) not in seen]
        for first in neighbors:
            choices=[[first]]
            if remaining>=2:
                choices.extend([first,n] for n in nodes if adjacent(first,n) and node_key(n) not in seen)
            for steps in choices:
                previous=parent;edits=[];order=[]
                for child in steps:
                    changed=[f for f in TASKS[parent['task_id']]['parameters'] if child['params'][f]!=previous['params'][f]]
                    if len(changed)!=1:raise ValueError('independent path has nonlocal edit')
                    field=changed[0]
                    edits.append(dict(field=field,value=child['params'][field]))
                    order.append([list(TASKS[parent['task_id']]['parameters']).index(field),canonical(child['params'][field])])
                    previous=child
                paths.append(dict(plan_id=hash_json(dict(parent=row['candidate_id'],nodes=steps))[:16],
                    parent_candidate_id=row['candidate_id'],parent_iteration=row['iteration'],parent=parent,candidates=steps,
                    edits=edits,length=len(steps),endpoint_key=canonical(steps[-1]),ordering=[len(steps),row['iteration'],order]))
    return sorted(paths,key=lambda p:p['ordering'])


def refresh(rows,attempt,condition,target,remaining,inspector,witnesses,extractions,actual):
    """Rebuild a mandatory menu using independent bounds and witness events."""
    before=inspector.resources();paths=enumerate_paths(rows,remaining);feasible={};blocked=[];unchecked=[]
    required={canonical(n):n for path in paths for n in [path['parent'],*path['candidates']]}
    bounds={}
    for key,node in sorted(required.items()):
        try:bounds[key]=inspector.bounds(node)
        except Limit:bounds[key]=None
    for path in paths:
        previous=path['parent'];edges=[];unknown=False
        for child in path['candidates']:
            if bounds[canonical(previous)] is None or bounds[canonical(child)] is None:
                unknown=True;edge=dict(blocked=None,status='unknown')
            else:
                edge={k:v for k,v in bounds_screen(previous,child).items() if k!='seed_bypass'}
            edges.append(edge);previous=child
            if edge['blocked'] is True:break
        path['bounds_status']='blocked' if any(e['blocked'] is True for e in edges) else 'unknown' if unknown else 'pass'
        path['bounds_edges']=edges
        if path['bounds_status']=='blocked':blocked.append(path)
        else:
            if path['bounds_status']=='unknown':unchecked.append(path['plan_id'])
            feasible.setdefault(path['endpoint_key'],[]).append(path)
    extraction_count=0
    if condition=='C_filter' and attempt['status']=='evaluated':
        row=next(r for r in rows if r['candidate_id']==attempt['candidate_id'])
        for i,diagnostic in enumerate((row['feedback'].get('verifier') or {}).get('diagnostics',[])):
            try:witness=inspector.extract(row['candidate']['exec_repair'],diagnostic)
            except Limit:witness=dict(confidence='unknown',reason='inspection_or_time_budget_exhausted')
            extractions.append(dict(candidate_id=row['candidate_id'],diagnostic_index=i,refresh_revision=actual['revision'],witness=deepcopy(witness)))
            extraction_count+=1
            if witness.get('confidence')=='source_reconstructed' and witness_key(witness) not in {witness_key(w) for w in witnesses}:
                witnesses.append(witness)
    endpoints=[];selectable=[]
    for alternatives in feasible.values():
        chosen=min(alternatives,key=lambda p:(p['bounds_status']!='pass',p['ordering']))
        evidence=dict(status='no_witness',replay_count=0,results=[])
        if condition=='C_filter':
            try:evidence=inspector.witnesses(chosen['candidates'][-1],witnesses)
            except Limit:evidence=dict(status='unknown',replay_count=0,results=[],reason='inspection_or_time_budget_exhausted')
        persists=evidence['status']=='persists';prefix=persists and chosen['length']==1 and remaining>=2
        endpoints.append(dict(candidate=chosen['candidates'][-1],candidate_id=identity(chosen['candidates'][-1],target),
            canonical_plan_id=chosen['plan_id'],alternative_plan_ids=[p['plan_id'] for p in alternatives],
            canonical_reason='bounds_checked_then_shortest_path_then_first_parent_iteration_then_field_value_order',
            witness_evidence=evidence,repair_goal_eligible=not persists,prefix_eligible=prefix))
        if not persists or prefix:
            selectable.append(dict(deepcopy(chosen),witness_status=evidence['status'],purpose='intermediate_prefix' if persists else 'possible_repair'))
    trigger=dict(trigger_attempt=attempt['attempt_index'],trigger_candidate_id=attempt['candidate_id'],
        extract_candidate_id=attempt['candidate_id'] if attempt['status']=='evaluated' else None,
        extraction_index=extraction_count,revision=actual['revision'],started_utc=actual['trigger']['started_utc'],resources_before=before)
    return dict(schema='cakev.filter-menu/v1',revision=actual['revision'],trigger=trigger,remaining_full_evaluations=remaining,
        all_evaluated_parents=[r['candidate_id'] for r in rows],witness_ids=[w['witness_id'] for w in witnesses],
        paths=paths,bounds_blocked_paths=blocked,unchecked_plan_ids=unchecked,endpoints=endpoints,selectable_plans=selectable,
        counts=dict(generated_paths=len(paths),bounds_blocked_paths=len(blocked),bounds_unchecked_paths=len(unchecked),
            base_distinct_endpoints=len(endpoints),witness_excluded_goal_endpoints=sum(not e['repair_goal_eligible'] for e in endpoints),
            remaining_goal_endpoints=sum(e['repair_goal_eligible'] for e in endpoints),retained_prefix_endpoints=sum(e['prefix_eligible'] for e in endpoints),
            selectable_endpoints=len(selectable)),resources_before=before,resources_after=inspector.resources(),
        elapsed_s=actual['elapsed_s'],finished_utc=actual['finished_utc'])


def public_menu(menu,parent_count):
    if menu is None:return None
    return dict(schema='cakev.filter-menu/v1',revision=menu['revision'],plans=[
        {k:deepcopy(p[k]) for k in ('plan_id','parent_candidate_id','edits','length','purpose','witness_status','bounds_status')}
        for p in menu['selectable_plans']],counts=deepcopy(menu['counts']),parent_count=parent_count,
        interpretation='Possible repair is not verified correctness. Persistent one-step prefixes remain selectable when another full evaluation remains. Unknown evidence never excludes a plan.')



def expected_task(config):
    tree=ast.parse((Path(__file__).resolve().parents[1]/'cakev/filter_server.py').read_text(encoding='utf-8'))
    common=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='COMMON' for t in n.targets))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='task_spec')
    # Only concatenate literal strings in the public task descriptor. No server
    # import or controller code participates in semantic menu reconstruction.
    suffixes=[]
    for n in fn.body:
        if isinstance(n,ast.If):
            if ast.unparse(n.test)=="config['condition'] == 'B_plan'":branch=n.body if config['condition']=='B_plan' else n.orelse
            elif ast.unparse(n.test)=="config['condition'] == 'C_filter'":branch=n.body if config['condition']=='C_filter' else []
            else:raise ValueError('unrecognized public instruction condition')
            suffixes.extend(ast.literal_eval(x.value) for x in branch if isinstance(x,ast.AugAssign))
    return dict(profile='filter_repair',condition=config['condition'],target=config['target'],
        task=public_domain().public_task(config['task_id']),starting_candidate=config['starting_candidate'],
        limits=dict(full_evaluations=5,tool_calls=24,source_inspections=256,witness_replays=512,timeout_s=900,observed_token_threshold=300000),
        instructions=common+''.join(suffixes))

def audit_state(config,rows,attempts,calls,checkpoint,errors,*,external_stop=None):
    """Replay call effects and every mandatory refresh without the controller."""
    def check(ok,message):
        if not ok:errors.append('filter state: '+message)
    equal=lambda a,b:canonical(a)==canonical(b)
    inspector=InspectionAudit(checkpoint.get('inspections',[]),check)
    inspector.final_cache=checkpoint.get('inspection_cache',{})
    completed=[];seen_attempts=[];witnesses=[];extractions=[];menus=[]
    full=0;charged_calls=0;selection=None;current=None;exhaustion_valid=False
    available={r['candidate_id']:r for r in rows};condition=config['condition'];target=config['target']
    trajectory=[];two_step=0;filtered_steps=0

    def external_at(timestamp):
        if external_stop is None:return False
        try:return datetime.fromisoformat(timestamp)>=datetime.fromisoformat(external_stop['observed_utc'])
        except (ValueError,KeyError,TypeError):
            check(False,'invalid external stop/call time');return False

    def timed_out(timestamp):
        try:return (datetime.fromisoformat(timestamp)-datetime.fromisoformat(checkpoint['started_utc'])).total_seconds()>=900
        except (ValueError,KeyError,TypeError):
            check(False,'missing session/call time');return False

    def exhaustion(response):
        if external_at(call.get('finished_utc')):return external_stop['reason']
        if full>=5:return 'full_evaluation_budget_exhausted'
        if charged_calls>=24:return 'tool_budget_exhausted'
        if (response.get('budget') or {}).get('time_remaining_s',1)==0:return 'time_budget_exhausted'
        if current and not current['selectable_plans']:return 'no_admissible_plan_within_remaining_budget'
        if current and not inspector.resources()['inspections_remaining'] and not any(p['bounds_status']=='pass' for p in current['selectable_plans']):
            return 'source_budget_prevents_required_bounds'
        return None

    def menu_after(attempt):
        nonlocal current
        index=len(menus);actual=checkpoint['menus'][index]
        check(actual.get('revision')==index+1,'nonconsecutive automatic menu revision')
        check(finite(actual.get('elapsed_s')),'invalid automatic-menu elapsed time')
        expected=refresh(completed,attempt,condition,target,5-full,inspector,witnesses,extractions,actual)
        check(equal(actual,expected),'automatic menu differs from independent all-parent construction at revision '+str(index+1))
        menus.append(expected);current=expected

    for index,call in enumerate(calls):
        check(call.get('sequence')==index,'tool sequence mismatch')
        check(call.get('budget_charged') is (charged_calls<24),'tool budget charge mismatch')
        charged_calls+=int(call.get('budget_charged') is True)
        check(call.get('status')=='completed','interrupted/error tool call')
        check(finite(call.get('elapsed_s')),'invalid tool elapsed time')
        args=call.get('arguments') or {};name=call.get('name');actual=call.get('response') or {}
        inspector.allow_boundary_stop=external_at(call.get('finished_utc')) or timed_out(call.get('finished_utc'))
        result=None;expected_indices=[];expected_refreshes=[];reassessments=[];cache_hits=0;selected_plan=None
        if name!='finish' and (not call.get('budget_charged') or external_at(call.get('started_utc')) or timed_out(call.get('started_utc'))):
            result=dict(error='tool_time_or_token_budget_exhausted')
        elif name=='list_candidates':
            result=dict(candidates=[deepcopy(a.get('feedback')) for a in seen_attempts],
                evaluated_parents=[dict(candidate_id=r['candidate_id'],exec_repair=r['candidate']['exec_repair'],iteration=r['iteration']) for r in completed])
        elif name=='finish':
            cid=args.get('candidate_id')
            if selection is not None:
                result=public_selection(selection) if cid==selection['candidate_id'] else dict(error='selection_already_committed',selection=public_selection(selection))
            else:
                reason=exhaustion(actual)
                if cid is not None or reason is None:result=dict(error='no_verified_repair_or_budget_still_available')
                else:
                    saved=checkpoint.get('selection') or {}
                    selection=dict(candidate_id=None,outcome='no_accepted_candidate',stop_reason=reason,completed=True,selected_utc=saved.get('selected_utc'))
                    result=public_selection(selection);exhaustion_valid=True
        elif name=='describe_task':
            result=expected_task(config)
        elif name!='execute_plan':result=dict(error='unknown_tool')
        elif selection is not None:result=dict(error='run_completed',selection=public_selection(selection))
        elif not isinstance(args.get('rationale'),str) or not 1<=len(args['rationale'].strip())<=240:
            result=dict(error='rationale_requires_1_to_240_characters')
        else:
            if not seen_attempts:
                if args.get('menu_revision') is not None or args.get('plan_id') is not None:result=dict(error='seed_requires_null_revision_and_plan')
                else:selected_plan=dict(plan_id='seed',parent_candidate_id=None,candidates=[seed_node(config['task_id'])],length=1,purpose='seed')
            elif current is None or type(args.get('menu_revision')) is not int or args['menu_revision']!=current['revision']:
                result=dict(error='current_menu_revision_required')
            else:
                selected_plan=next((deepcopy(p) for p in current['selectable_plans'] if p['plan_id']==args.get('plan_id')),None)
                if selected_plan is None:result=dict(error='selectable_plan_id_required')
            if selected_plan is not None:
                check(equal(call.get('selected_plan'),selected_plan),'selected plan differs from current canonical menu')
                two_step+=int(selected_plan['length']==2);steps=[];parent_id=selected_plan['parent_candidate_id']
                for step,node in enumerate(selected_plan['candidates']):
                    cid=identity(node,target)
                    if step:
                        evidence=dict(status='no_witness',replay_count=0,results=[])
                        if condition=='C_filter':
                            try:evidence=inspector.witnesses(node,witnesses)
                            except Limit:evidence=dict(status='unknown',replay_count=0,results=[],reason='inspection_or_time_budget_exhausted')
                        filtered=evidence['status']=='persists' and 5-full==1
                        reassessments.append(dict(step=step,parent_candidate_id=parent_id,candidate_id=cid,
                            menu_revision=current['revision'] if current else None,witness_ids=[w['witness_id'] for w in witnesses],
                            remaining_full_evaluations=5-full,witness_evidence=evidence,status='filtered_terminal' if filtered else
                            'continue_prefix' if evidence['status']=='persists' else 'continue',full_evaluation_charged=False,resources=inspector.resources()))
                        if filtered:
                            steps.append(dict(status='filtered_terminal',candidate_id=cid,accepted=False,full_evaluation_charged=False,witness_status='persists'))
                            filtered_steps+=1;break
                    previous=next((r for r in completed if r['candidate_id']==cid),None)
                    if previous is not None:
                        cache_hits+=1;feedback=dict(deepcopy(previous['feedback']),status='cached_evaluation',full_evaluation_charged=False)
                    elif full>=5 or (len(seen_attempts)>=len(attempts) and (external_at(call.get('finished_utc')) or timed_out(call.get('finished_utc')))):
                        feedback=dict(status='budget_exhausted',candidate_id=cid,full_evaluation_charged=False)
                    else:
                        position=len(seen_attempts);attempt=attempts[position]
                        expected_indices.append(position)
                        for field,value in dict(attempt_index=position,candidate_id=cid,exec_repair=node,parent_candidate_id=parent_id,
                                rationale=args['rationale'],call_sequence=index,plan_step=step).items():
                            check(attempt.get(field)==value,'attempt '+str(position)+' '+field+' mismatch')
                        parent=next((r for r in completed if r['candidate_id']==parent_id),None)
                        check((parent_id is None and not completed) or (parent is not None and adjacent(parent['candidate']['exec_repair'],node)),
                              'attempt parent is not evaluated adjacent source')
                        try:
                            if parent is None:
                                bounds=inspector.bounds(node)
                                precheck=dict(blocked=False,seed_bypass=True,candidate_status=bounds['status'],unsafe_accesses=bounds['unsafe_accesses'],new_unsafe_accesses=[])
                            else:precheck=dict(inspector.edge(parent['candidate']['exec_repair'],node),seed_bypass=False)
                        except Limit:
                            precheck=None
                        check(equal(attempt.get('precheck'),precheck),'selected precheck mismatch')
                        if precheck is None:
                            feedback=dict(candidate_id=cid,status='bounds_unchecked_budget',accepted=False,numeric=None,verifier=None,full_evaluation_charged=False)
                            check(attempt.get('status')=='bounds_unchecked_budget' and attempt.get('full_evaluation_charged') is False,'unchecked bounds wrongly charged full entry')
                        elif precheck['blocked']:
                            feedback=dict(candidate_id=cid,status='bounds_blocked',accepted=False,numeric=None,verifier=None,precheck=precheck,full_evaluation_charged=False)
                            check(attempt.get('status')=='blocked' and attempt.get('full_evaluation_charged') is False,'blocked bounds wrongly charged full entry')
                        elif attempt.get('status')=='external_or_time_stop':
                            check(external_at(attempt.get('finished_utc')) or timed_out(attempt.get('finished_utc')),'uncharged external stop lacks observed budget boundary')
                            check(attempt.get('full_evaluation_charged') is False and attempt.get('full_evaluation_index') is None,'external stop charged Pipeline')
                            feedback=dict(candidate_id=cid,status='external_or_time_stop',accepted=False,full_evaluation_charged=False)
                        else:
                            check(attempt.get('full_evaluation_charged') is True and attempt.get('full_evaluation_index')==full,'full-entry reservation mismatch')
                            row=available[cid]
                            check(row['iteration']==full,'full row iteration differs from reservation')
                            check(attempt.get('status')=='evaluated','full entry did not complete')
                            feedback=public_row(row,condition,precheck)
                            check(equal(row.get('feedback'),feedback),'row feedback leaks or differs from actual evidence')
                            full+=1;completed.append(dict(row,feedback=feedback))
                            if verified(row):
                                saved=checkpoint.get('selection') or {}
                                selection=dict(candidate_id=cid,selected_iteration=row['iteration'],outcome='selected',stop_reason='first_verified_repair',completed=True,
                                    selected_utc=saved.get('selected_utc'),ground_truth_correct=row.get('ground_truth_correct'),verifier=deepcopy(row['verifier']))
                                current=None
                        check(equal(attempt.get('feedback'),feedback),'attempt feedback differs')
                        check(finite(attempt.get('elapsed_s')),'invalid attempt wall time')
                        seen_attempts.append(attempt);trajectory.append(dict(attempt_index=position,candidate_id=cid,status=attempt.get('status'),full_evaluation_charged=attempt.get('full_evaluation_charged')))
                        if selection is None and precheck is not None and attempt.get('status')!='external_or_time_stop':
                            menu_after(attempt);expected_refreshes.append(current['revision'])
                    steps.append(feedback)
                    if feedback.get('accepted') is True or feedback.get('status') not in ('evaluated','cached_evaluation'):break
                    parent_id=cid
                result=dict(steps=steps,selection=public_selection(selection))
        check(call.get('attempt_indices')==expected_indices,'tool attempt attribution differs')
        check(call.get('refresh_revisions')==expected_refreshes,'tool automatic refresh attribution differs')
        check(equal(call.get('between_prefix_reassessments'),reassessments),'between-prefix filtering differs')
        check(call.get('cache_hits')==cache_hits,'full evaluation cache charge differs')
        expected_menu=public_menu(current,len(completed));check(equal(actual.get('menu'),expected_menu),'public menu differs/leaks')
        expected_budget=dict(full_evaluations=full,full_evaluations_remaining=max(0,5-full),completed_evaluations=len(completed),
            attempt_records=len(seen_attempts),tool_calls_used=charged_calls,tool_calls_remaining=max(0,24-charged_calls),completed=selection is not None,**inspector.resources())
        actual_budget=dict(actual.get('budget') or {});remaining_time=actual_budget.pop('time_remaining_s',None)
        check(finite(remaining_time) and remaining_time<=900,'invalid public time budget')
        check(equal(actual_budget,expected_budget),'public charged-resource budget differs')
        public_result={k:v for k,v in actual.items() if k not in ('menu','budget')}
        check(equal(public_result,result),'public tool result differs from independently reconstructed effects')
    check(len(seen_attempts)==len(attempts),'unattributed attempt records')
    check(len(completed)==len(rows),'unattributed full evaluations')
    check(len(menus)==len(checkpoint.get('menus',[])),'unattributed automatic menus')
    check(inspector.position==len(inspector.ledger),'uncharged/unattributed source inspection')
    for field,expected in (('witnesses',witnesses),('witness_extractions',extractions),('current_menu',current),('selection',selection),('pending_refresh',None),('inspection_cache',inspector.cache)):
        check(equal(checkpoint.get(field),expected),'checkpoint '+field+' differs')
    return dict(exhaustion_valid=exhaustion_valid,trajectory=trajectory,resources=inspector.resources(),
        behavior=dict(two_step_calls=two_step,between_prefix_filtered_terminals=filtered_steps,automatic_menus=len(menus),
            retained_executable_witnesses=len(witnesses),witness_extraction_attempts=len(extractions),
            uniquely_mapped_extractions=sum(e['witness'].get('confidence')=='source_reconstructed' for e in extractions),
            unknown_extractions=sum(e['witness'].get('confidence')!='source_reconstructed' for e in extractions)))
