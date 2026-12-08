"""Build two vector paper figures from audited data (no model/GPU calls).

Original derivation:
  python make_main_figures.py --study-root /path/to/filter_ablation_t4_20261207 --out-dir /NEW/figures
Editable regeneration from the small bundled data:
  python make_main_figures.py --data main_figures_data.json --out-dir /NEW/figures
Requires matplotlib. All coordinates, text, and colors remain editable here.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter

COLORS={'B_plan':'#667085','C_text':'#0072B2','C_filter':'#D55E00','verified':'#009E73'}
POLICIES=['B_plan','C_text','C_filter']
META={'Creator':'make_main_figures.py / matplotlib','CreationDate':datetime(2026,12,7,tzinfo=timezone.utc),'ModDate':datetime(2026,12,7,tzinfo=timezone.utc)}


def metadata(path):
    raw=path.read_bytes()
    return {'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}


def derive(root):
    paths={'metrics':root/'analysis_metrics/filter_metrics.json','cases':root/'analysis_cases/case_review.json',
           'interpretation':root/'analysis_cases/interpretation/case_interpretation.json'}
    inputs={name:{'path':path.relative_to(root).as_posix(),**metadata(path)} for name,path in paths.items()}
    metrics=json.loads(paths['metrics'].read_text());cases=json.loads(paths['cases'].read_text())
    interpretation=json.loads(paths['interpretation'].read_text())
    assert metrics['audit_protocol_complete'] and cases['protocol_complete'] and cases['observed_sessions']==27
    tasks=sorted({c['task_id'] for c in cases['cases']})
    assert tasks==['dispatch_scatter','epilogue_readback','packet_sweep']
    policies=[]
    for policy in POLICIES:
        rows=[c for c in cases['cases'] if c['condition']==policy]
        m=metrics['conditions'][policy]
        assert len(rows)==m['valid']==9
        repaired=sum(c['repair']['observed'] for c in rows)
        full=sum(c['actual_full_evaluations'] for c in rows)
        assert repaired==m['repaired'] and full==m['resources_all_observed']['full_evaluations']['total']
        assert {c['task_id'] for c in rows}==set(tasks)
        for c in rows:
            path=root/'artifacts/agents'/c['run']/'run.json';config=json.loads(path.read_text())
            inputs['config/'+c['run']]={'path':path.relative_to(root).as_posix(),**metadata(path)}
            assert config['full_evaluation_budget']==5
        policies.append(dict(policy=policy,sessions=9,repaired=repaired,full_evaluations=full))
    assert [(p['repaired'],p['full_evaluations']) for p in policies]==[(6,35),(9,30),(5,36)]
    trace={}
    for policy in ['C_text','C_filter']:
        rows=[next(c for c in cases['cases'] if c['task_id']=='dispatch_scatter' and c['condition']==policy and c['repeat']==r) for r in (1,2)]
        def sequence(c):
            return [dict(params=[s['node']['params'][f] for f in ('d0','d1','d2')],candidate_id=s['candidate_id'],
                parent_candidate_id=s['parent_candidate_id'],full_evaluation_index=s['full_evaluation_index'],
                call_sequence=s['call_sequence'],plan_step=s['plan_step'],best_visited_distance=s['posthoc_best_visited_distance'],
                remaining=s['remaining_full_evaluations']) for s in c['steps']]
        assert sequence(rows[0])==sequence(rows[1])
        trace[policy]=dict(repeats=[1,2],run_ids=[c['run'] for c in rows],nodes=sequence(rows[0]),
            repaired=rows[0]['repair']['observed'],full_evaluations=rows[0]['actual_full_evaluations'])
    text_nodes=trace['C_text']['nodes'];filtered_nodes=trace['C_filter']['nodes']
    assert text_nodes[2]['call_sequence']==text_nodes[3]['call_sequence']!=text_nodes[1]['call_sequence']
    assert filtered_nodes[4]['parent_candidate_id']==filtered_nodes[1]['candidate_id']
    assert filtered_nodes[3]['best_visited_distance']==2 and filtered_nodes[3]['remaining']==1
    matches=[m for m in interpretation['matched_text_plan_availability'] if m['task_id']=='dispatch_scatter']
    assert len(matches)==4 and all(m['still_selectable'] for m in matches)
    for r in (1,2):
        c=next(c for c in cases['cases'] if c['task_id']=='dispatch_scatter' and c['condition']=='C_filter' and c['repeat']==r)
        for i in (2,3):
            e=next(e for e in c['menus'][i-1]['endpoints'] if e['candidate']==c['steps'][i]['node'])
            assert e['witness_evidence']['status']=='cleared' and e['witness_evidence']['replay_count']==2
            assert c['steps'][i]['private_actual_verdict']['verdict']=='race'
    data=dict(schema='cakev.paper-main-figures/v1',tasks=tasks,policies=policies,budget_full_evaluations_including_seed=5,
        repeats_per_task=3,target='sm_75',gpu='T4',dispatch_trace=trace,
        trace_facts={'both_detours_clear_two_known_witnesses_but_still_race':True,
                     'correct_two_edit_plan_remained_selectable_before_both_detours':True,
                     'last_filter_evaluation_branches_from_retained_second_node':True,
                     'text_last_two_edits_are_one_precommitted_plan':True},
        source_sha256={k:v['sha256'] for k,v in inputs.items() if not k.startswith('config/')})
    return data,inputs


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
        'xtick.labelsize':8,'ytick.labelsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,
        'savefig.facecolor':'white','figure.facecolor':'white'})


def save(fig,out,stem):
    fig.savefig(out/(stem+'.pdf'),metadata=META)
    fig.savefig(out/(stem+'.png'),dpi=220,metadata={'Software':'matplotlib / make_main_figures.py'})
    plt.close(fig)


def results_figure(data,out):
    fig,axes=plt.subplots(1,2,figsize=(6.7,1.85))
    fig.subplots_adjust(left=.105,right=.97,bottom=.27,top=.79,wspace=.47)
    for ax,field,title in [(axes[0],'repaired','(a) Repair rate'),(axes[1],'full_evaluations','(b) Full evaluations (total)')]:
        for i,row in enumerate(data['policies']):
            value=row[field]/row['sessions'] if field=='repaired' else row[field]
            ax.barh(i,value,height=.54,color=COLORS[row['policy']],edgecolor=COLORS[row['policy']],linewidth=.6,
                hatch=['//','','..'][i],zorder=3)
            label=f"{row['repaired']}/{row['sessions']}" if field=='repaired' else str(row[field])
            ax.text(value+(.025 if field=='repaired' else .8),i,label,va='center',ha='left',fontsize=8.5,fontweight='bold')
        ax.set_yticks(range(3),POLICIES);ax.invert_yaxis();ax.set_title(title,loc='left',pad=9,fontweight='bold')
        ax.tick_params(axis='y',length=0,pad=5);ax.spines['left'].set_visible(False)
        ax.grid(axis='x',color='#D0D5DD',linewidth=.5,zorder=0);ax.set_axisbelow(True)
        if field=='repaired':
            ax.set_xlim(0,1.15);ax.set_xticks([0,.5,1]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        else:ax.set_xlim(0,42);ax.set_xticks([0,20,40])
    fig.text(.5,.075,'3 tasks × 3 repeats per policy; cap = 5 full evaluations per session, including the seed.',ha='center',fontsize=8)
    save(fig,out,'main_results')


def trace_figure(data,out):
    fig=plt.figure(figsize=(6.7,2.1));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,6.7);ax.set_ylim(0,2.1);ax.axis('off')
    xs=[1.47,2.52,3.57,4.62,5.56];ys={'C_text':1.43,'C_filter':.69};w,h=.76,.29
    for i,x in enumerate(xs):ax.text(x,1.94,f'Eval {i+1}'+(' (seed)' if i==0 else ''),ha='center',va='center',fontsize=8,color='#475467')
    # The two evaluated prefixes of C_text's second selected plan share this band.
    ax.add_patch(FancyBboxPatch((xs[2]-.44,1.16),xs[3]-xs[2]+.88,.49,boxstyle='round,pad=.015,rounding_size=.04',
        facecolor='#EAF4FA',edgecolor=COLORS['C_text'],linewidth=.6,linestyle='--'))
    ax.text((xs[2]+xs[3])/2,1.08,'one committed two-edit plan',ha='center',va='center',fontsize=8,color=COLORS['C_text'])
    for policy in ('C_text','C_filter'):
        y=ys[policy];nodes=data['dispatch_trace'][policy]['nodes']
        ax.text(.04,y,policy+'\nr1 and r2',ha='left',va='center',fontsize=9,fontweight='bold',color=COLORS[policy],linespacing=1.2)
        index_by_id={n['candidate_id']:i for i,n in enumerate(nodes)}
        for i,n in enumerate(nodes):
            good=policy=='C_text' and i==3
            color=COLORS['verified'] if good else COLORS[policy]
            ax.add_patch(FancyBboxPatch((xs[i]-w/2,y-h/2),w,h,boxstyle='round,pad=.015,rounding_size=.035',
                facecolor='#E5F5EF' if good else 'white',edgecolor=color,linewidth=1.1))
            ax.text(xs[i],y,'('+','.join(map(str,n['params']))+')',ha='center',va='center',fontsize=8.5,fontweight='bold' if good else 'normal')
            if i:
                parent=index_by_id[n['parent_candidate_id']]
                if policy=='C_filter' and i==4:
                    ax.add_patch(FancyArrowPatch((xs[parent],y-h/2-.02),(xs[i],y-h/2-.02),
                        arrowstyle='-|>',mutation_scale=8,linewidth=1,color=COLORS[policy],connectionstyle='arc3,rad=.21'))
                    ax.text(4.03,.32,'d1=1; retained parent',ha='center',va='center',fontsize=8,color=COLORS[policy])
                else:
                    ax.add_patch(FancyArrowPatch((xs[parent]+w/2+.025,y),(xs[i]-w/2-.025,y),
                        arrowstyle='-|>',mutation_scale=8,linewidth=.9,color=COLORS[policy]))
        if policy=='C_text':ax.text(5.25,y,'verified\n4 evaluations',ha='left',va='center',fontsize=8.5,color=COLORS['verified'],fontweight='bold')
        else:ax.text(6.01,y,'budget\nexhausted',ha='left',va='center',fontsize=8,color=COLORS[policy])
    ax.text((xs[2]+xs[3])/2,.94,'2 known witnesses cleared; still race',ha='center',va='center',fontsize=8,color='#7A2E0E')
    ax.text(3.35,.055,'Correct two-edit plan stayed available before the detours. Arrows show actual parent edges.',ha='center',fontsize=8)
    save(fig,out,'dispatch_trace')


def main(args):
    out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    generated=['main_results.pdf','main_results.png','dispatch_trace.pdf','dispatch_trace.png','figure_source_receipt.json']
    assert not any((out/name).exists() for name in generated),'Choose a new output directory to preserve earlier figures.'
    if args.study_root:
        data,inputs=derive(args.study_root);mode='derived_from_audited_metrics_cases_and_actual_configs'
    else:
        data=json.loads(args.data.read_text());inputs={'derived_data':{'path':args.data.name,**metadata(args.data)}};mode='editable_regeneration_from_bundled_derived_data'
        assert data['schema']=='cakev.paper-main-figures/v1'
    encoded=(json.dumps(data,indent=2)+'\n').encode();data_path=out/'main_figures_data.json'
    if data_path.exists():assert data_path.read_bytes()==encoded
    else:data_path.write_bytes(encoded)
    style();results_figure(data,out);trace_figure(data,out)
    files={name:metadata(out/name) for name in ['main_results.pdf','main_results.png','dispatch_trace.pdf','dispatch_trace.png','main_figures_data.json']}
    receipt=dict(schema='cakev.paper-figure-source-receipt/v1',mode=mode,inputs=inputs,script=metadata(Path(__file__)),outputs=files,
        matplotlib_version=matplotlib.__version__,figure_inches={'main_results':[6.7,1.85],'dispatch_trace':[6.7,2.1]},
        minimum_text_points=8,palette=COLORS,font='DejaVu Sans',pdf_fonttype=42,error_bars=False,
        no_error_bars_reason='Descriptive observed counts from nine sessions per policy; no unsupported uncertainty model.',
        experiment_calls_added=0,gpu_evaluations_added=0)
    (out/'figure_source_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'out':str(out),'outputs':files}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--study-root',type=Path);source.add_argument('--data',type=Path)
    parser.add_argument('--out-dir',type=Path,required=True);main(parser.parse_args())
