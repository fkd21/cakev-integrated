"""Evaluate every local-domain node on the real GPU before freezing model runs."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=('sm_75', 'sm_80'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    protocol = root / 'tools/local_repair_protocol.md'
    sources = [p for folder in ('cakev', 'cakev_agent', 'cakev_verify', 'tools') for p in (root/folder).rglob('*.py')]
    meta = dict(schema_version=1, profile='local_repair_preflight', target=args.target,
                status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                source_sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(sources)}, nodes=[])
    path = args.out/'preflight.json'
    def save():
        path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    save()
    try:
        from cakev.agent_api import Candidate
        from cakev.contracts import ScheduleParams
        from cakev.experiment import small_contract, real_verifier
        from cakev.local_repair import all_variants, starting_variant, is_adjacent
        from cakev.pipeline import Pipeline
        from cakev.timing import device_info
        device = device_info()
        assert device.get('cuda_available'), device
        assert device['capability'].replace('.', '') == args.target.removeprefix('sm_'), device
        meta['device'] = device
        for workload in ('f32_add', 'f32_mul'):
            folder = args.out/workload
            folder.mkdir()
            pipeline = Pipeline(small_contract(workload), 'A', real_verifier(), target=args.target,
                                out_dir=folder/'build', verify_timeout_s=120)
            ledger = folder/'candidates.jsonl'
            entries = []
            with ledger.open('w', encoding='utf-8') as stream:
                for index, node in enumerate(all_variants()):
                    candidate = Candidate(workload, ScheduleParams(128, 1), (),
                                          rationale='Exhaustive preflight, no model', local_repair=node)
                    record = pipeline.evaluate(candidate, index).to_dict()
                    record['feedback'] = None
                    stream.write(json.dumps(record, sort_keys=True)+'\n')
                    stream.flush()
                    entry = dict(workload=workload, node=node.to_dict(), candidate_id=record['candidate_id'],
                                 record=record, source=dict(ledger_path=ledger.relative_to(args.out).as_posix(),
                                                           line=index+1, sha256=None))
                    entries.append(entry)
                    meta['nodes'].append(entry)
                    save()
                    print(json.dumps(dict(workload=workload, node=node.to_dict(), numeric=record['numeric'],
                                          verdict=(record.get('verifier') or {}).get('verdict'))), flush=True)
            digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
            for entry in entries:
                entry['source']['sha256'] = digest
            assert len({e['candidate_id'] for e in entries}) == 18, 'candidate identity collision'
            assert all(e['record']['export']['ok'] for e in entries), 'export failed'
            assert all((not e['record']['numeric']['passed']) or
                       (e['record']['verifier']['verifier'] == 'volta' and
                        e['record']['verifier']['verdict'] in ('equivalent', 'race', 'out_of_bounds', 'inequivalent', 'deadlock')
                        and (e['record'].get('timing') or {}).get('median_us', 0) > 0)
                       for e in entries), 'numeric-pass node lacks conclusive real verification/timing'
            for case in ('case_1', 'case_2'):
                seed = starting_variant(case)
                entry = next(e for e in entries if e['node'] == seed.to_dict())
                assert entry['record']['numeric']['passed'], 'seed must pass numerical tests'
                assert entry['record']['verifier']['verdict'] in ('race','out_of_bounds','inequivalent','deadlock'), 'seed lacks observed fault'
                good = [e['node'] for e in entries if e['record']['numeric']['passed'] and
                        (e['record'].get('verifier') or {}).get('verdict') == 'equivalent']
                queue, seen = deque([(seed.to_dict(), 0)]), {seed.name}
                distance = None
                while queue:
                    node, depth = queue.popleft()
                    if node in good:
                        distance = depth
                        break
                    for other in all_variants():
                        if other.name not in seen and is_adjacent(node, other):
                            seen.add(other.name)
                            queue.append((other.to_dict(), depth+1))
                assert distance is not None and distance <= 4, 'no reachable repair within budget'
                meta.setdefault('seed_checks', []).append(dict(workload=workload, repair_case=case,
                    seed_verdict=entry['record']['verifier']['verdict'], shortest_repair_edits=distance))
        meta['verdict_counts'] = dict(Counter((e['record'].get('verifier') or {}).get('verdict', 'not_run') for e in meta['nodes']))
        meta['status'] = 'passed'
    except BaseException:
        meta['status'] = 'failed'
        (args.out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
