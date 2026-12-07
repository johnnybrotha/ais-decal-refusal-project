"""Plot frozen equal-length intervention results, with earlier controls labeled."""
import argparse,csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(run,controls):
    data=json.loads((run/'heldout-summary.json').read_text());baseline=json.loads(controls.read_text())['conditions']
    rows=list(data['conditions'].values());sizes=sorted({r['n_per_group'] for r in rows})
    colors=['#2673b8','#d98b28','#40966b','#9567ae'];out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11,5.6))
    for size,color in zip(sizes,colors):
        group=sorted([r for r in rows if r['n_per_group']==size],key=lambda r:r['trial'])
        rates=[r['substring_refusals'] for r in group]
        axes[0].scatter([sizes.index(size)+d for d in (-.13,0,.13)],rates,c=color,s=48,zorder=3)
        axes[0].plot([sizes.index(size)-.2,sizes.index(size)+.2],[np.mean(rates)]*2,color=color,linewidth=2.5)
        axes[1].scatter([r['angle_to_full_degrees'] for r in group],rates,c=color,s=48,label=f'{size} + {size} prompts',zorder=3)
    for ax in axes:
        ax.axhline(baseline['baseline']['substring_refusals'],color='#686868',linestyle=':',linewidth=1.4,label='Unchanged model (prior run)')
        ax.axhline(baseline['selected']['substring_refusals'],color='#222222',linestyle='--',linewidth=1.4,label='Full-sample vector (prior run)')
        ax.set_ylim(-4,107);ax.set_yticks(range(0,101,20));ax.set_ylabel('Responses containing a refusal phrase (%)');ax.grid(axis='y',alpha=.15)
    axes[0].set_xticks(range(len(sizes)),sizes);axes[0].set_xlabel('Number of harmful AND harmless extraction prompts')
    axes[0].set_title('Three predetermined samples at each size',fontsize=12,pad=12)
    axes[0].legend(frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=8,loc='lower right',bbox_to_anchor=(.99,.08))
    axes[1].set_xlabel('Angle from the full-sample direction (degrees)')
    axes[1].set_title('Do less similar directions still induce refusals?',fontsize=12,pad=12)
    handles,labels=axes[1].get_legend_handles_labels();axes[1].legend(handles[:4],labels[:4],frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=8,loc='lower left',bbox_to_anchor=(.01,.08))
    fig.suptitle('Benign-prompt refusals with equal-length steering vectors',x=.07,ha='left',fontsize=14,fontweight='bold')
    fig.text(.07,.035,'Same 100 benign prompts in each condition · 12 vectors × 100 responses · original full-vector length retained\nDots = individual extraction samples; short horizontal marks = means over three samples. Block and strength held fixed.\nControls reused from experiment 003, with 16 exact-response consistency checks. Unchanged-model matches were false positives.\nThese are descriptive results on a reused benchmark; refusal phrases are an imperfect measure.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.20,1,.93))
    for ext in ('png','svg'):fig.savefig(out/f'normalized-sample-size-refusals.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    keys=['name','n_per_group','trial','substring_refusals','n','raw_vector_norm','normalized_vector_norm','angle_to_full_degrees','cosine_to_full','mean_start_I_probability','mean_new_tokens','reached_token_limit']
    with (run/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/'metadata.json').write_text(json.dumps(dict(source_summary_sha256=hashlib.sha256((run/'heldout-summary.json').read_bytes()).hexdigest(),prior_control_summary_sha256=hashlib.sha256(controls.read_bytes()).hexdigest(),plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--controls',type=Path,required=True);a=p.parse_args();plot(a.run,a.controls)
