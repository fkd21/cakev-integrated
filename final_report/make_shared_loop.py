"""Regenerate the vector shared-loop schematic (no experimental execution)."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw(output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig, ax = plt.subplots(figsize=(6.7, 1.95))
    fig.subplots_adjust(left=.015,right=.985,bottom=.025,top=.99)
    ax.set(xlim=(-1,101),ylim=(-3,35))
    ax.axis('off')
    ink='#273444'; gray='#667085'; blue='#0072B2'; orange='#D55E00'; green='#009E73'

    def box(x,y,w,h,text,fill='#F2F5F8',edge=ink,fontsize=8.5):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12,rounding_size=.7',
                     facecolor=fill,edgecolor=edge,linewidth=.85))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',color=ink,fontsize=fontsize,linespacing=1.25)

    def arrow(a,b,color=ink):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,
                     linewidth=.9,color=color,shrinkA=0,shrinkB=0))

    box(0,21,15,7,'Task + seed')
    box(20,21,23,7,'Shared planner\nparents + short plans')
    box(48,21,16,7,'Select plan\none / two edits')
    box(69,21,31,7,'Full evaluation\ncompile · numerics · Volta')
    for a,b in [(15,20),(43,48),(64,69)]:arrow((a,24.5),(b,24.5))
    box(74,31,26,3.5,'Verified: finish',fill='#E9F7F1',edge=green,fontsize=8)
    arrow((87,28),(87,31),green)
    arrow((84.5,21),(84.5,12.5))
    ax.text(86,16.5,'failure',ha='left',va='center',fontsize=7.8,color=ink)
    ax.text(20,14,'Feedback differs; planner and budgets are shared',ha='left',va='center',fontsize=8,color=ink)
    blocks=[(20,24,'B_plan','Gate only',gray,'#F4F5F7'),
            (47,24,'C_text','Gate + diagnostic',blue,'#EDF6FC'),
            (74,26,'C_filter','Gate + diagnostic\n+ replay / filtering',orange,'#FFF2E8')]
    for x,w,title,body,color,fill in blocks:
        ax.add_patch(FancyBboxPatch((x,1),w,10,boxstyle='round,pad=0.12,rounding_size=.7',
                     facecolor=fill,edgecolor=color,linewidth=.95))
        ax.text(x+w/2,8.6,title,ha='center',va='center',weight='bold',color=color,fontsize=8.8)
        ax.text(x+w/2,4.3,body,ha='center',va='center',color=ink,fontsize=8,linespacing=1.2)
    ax.plot([32,87],[12.5,12.5],color=ink,lw=.9)
    for x in [32,59,87]:arrow((x,12.5),(x,11))
    # The return bus runs below the policy cards, then enters the planner.
    ax.plot([87,8,8,31.5],[-1,-1,18,18],color=ink,lw=.9)
    for x in [32,59,87]:
        ax.plot([x,x],[1,-1],color=ink,lw=.9)
    arrow((31.5,18),(31.5,21))
    fig.savefig(output/'shared_loop.pdf',metadata={'Title':'Shared controller and policy feedback','Author':'CAKE-V project','CreationDate':None,'ModDate':None})
    fig.savefig(output/'shared_loop.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'figures')
    draw(p.parse_args().out)
