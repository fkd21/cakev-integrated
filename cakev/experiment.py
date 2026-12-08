"""Reproducible real-verifier experiments; no oracle accepted here."""
from __future__ import annotations
import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path

from .contracts import load_contract
from .agent_api import Candidate, ReplayProposer
from .pipeline import Pipeline, run_search
from .verifier_api import CommandVerifier
from .contracts import ScheduleParams
from .targets import is_dev_target

def small_contract(name):
    base = load_contract(name)
    return dataclasses.replace(base, numel=127,
        arguments=tuple(dataclasses.replace(a, shape=(127,)) for a in base.arguments),
        schedule_space={"threads": (128, 256, 512, 1024), "vector_width": (1, 2, 4)})

def real_verifier():
    return CommandVerifier([sys.executable, "-m", "cakev_verify.job_adapter", "{job}"], name="volta")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/fixed_pool"))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--target", default="sm_80")
    args=p.parse_args()
    from cakev_verify.volta import Volta
    if not Volta.from_env().runnable:
        raise SystemExit("A runnable real Volta binary is required; set VOLTA and LD_LIBRARY_PATH.")
    from .timing import device_info
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'env.json').write_text(json.dumps({**device_info(), 'verifier':Volta.from_env().version,
        'target':args.target, 'development_target':is_dev_target(args.target),
        'shape':127, 'study':'fixed candidate pool; not adaptive agent'},indent=2))
    summaries=[]
    for name in ('f32_add','f32_mul'):
        contract=small_contract(name)
        # Every mutation appears in every repeat; order is paired across arms.
        pool=[Candidate(name,ScheduleParams(t,v),rw) for t in (128,256,512) for v in (1,2,4)
              for rw in [(),('commute',),('wrong_operand',),('value_trap',),('tail_drop',),('tail_overrun',),('dup_store_race',)]]
        for seed in range(args.seeds):
            candidates=list(pool);random.Random(seed).shuffle(candidates)
            for arm in ('A','B','C'):
                out=args.out/f'{name}-{arm}-seed{seed}'
                pipeline=Pipeline(contract,arm,real_verifier(),target=args.target,out_dir=out/'build',verify_timeout_s=120)
                summary=run_search(pipeline,ReplayProposer(candidates),len(candidates),out/'candidates.jsonl')
                summary.update(seed=seed,study='fixed_pool',shape=127)
                (out/'summary.json').write_text(json.dumps(summary,indent=2))
                summaries.append(summary)
                (args.out/'summary.json').write_text(json.dumps(summaries,indent=2))
                print(name,arm,seed,summary['incorrect_acceptances'],flush=True)

if __name__=='__main__': main()
