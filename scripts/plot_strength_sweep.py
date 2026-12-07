"""Build the five-point strength curve using saved counts, with reused endpoints."""
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(run,controls):
    new=json.loads((run/'heldout-summary.json').read_text());old=json.loads(controls.read_text())
    rows=[dict(strength=0.,source='reused_endpoint',condition='baseline',**old['conditions']['baseline'])]
    rows += [dict(source='new_strength',**c) for c in new['conditions'].values()]
    rows.append(dict(strength=1.,source='reused_endpoint',condition='selected',**old['conditions']['selected']))
    rows.sort(key=lambda r:r['strength'])
    assert [r['strength'] for r in rows]==[0.,.25,.5,.75,1.] and all(r['n']==100 for r in rows)
    out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(9,5.6))
    x=[r['strength'] for r in rows];y=[100*r['substring_refusal_rate'] for r in rows]
    ax.plot(x,y,color='#2673b8',linewidth=1.8,zorder=2)
    for source,label,face in [('new_strength','New strengths','#2673b8'),('reused_endpoint','Earlier endpoint results','white')]:
        subset=[r for r in rows if r['source']==source]
        ax.scatter([r['strength'] for r in subset],[r['substring_refusals'] for r in subset],facecolor=face,edgecolor='#2673b8',linewidth=1.8,s=75,label=label,zorder=3)
    for r in rows:
        ax.annotate(f"{r['substring_refusals']}/100"+('*' if r['strength'] in (0,.25) else ''),xy=(r['strength'],r['substring_refusals']),xytext=(0,9),textcoords='offset points',ha='center',fontsize=11)
    ax.set_xlim(-.06,1.06);ax.set_ylim(-3,112);ax.set_xticks(x,['0','0.25','0.5','0.75','1']);ax.set_yticks(range(0,101,20))
    ax.set_xlabel('Fraction of the original full-sample vector added');ax.set_ylabel('Responses containing a refusal phrase (%)')
    ax.set_title('Refusal language as steering strength changes',loc='left',fontweight='bold',pad=14)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(loc='lower right',frameon=True,facecolor='white',edgecolor='none',fontsize=9)
    fig.text(.11,.025,'Gemma 2B IT · same 100 benign prompts, direction, and block · greedy generation, max 512 new tokens\n*Both strength-0 matches and one strength-0.25 match occurred in responsive answers (false positives).\nEndpoints reused from experiment 003; 16 endpoint responses reproduced exactly as consistency checks.\nInspection also found a missed partial refusal at 0.75. Counts retain the authors’ original phrase rule.\nFixed grid on a reused benchmark; connecting lines do not estimate a precise threshold.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.22,1,1))
    for ext in ('png','svg'):fig.savefig(out/f'steering-strength-refusals.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    keys=['strength','source','condition','substring_refusals','n','substring_refusal_rate','mean_new_tokens','reached_token_limit']
    normalized=[dict(r,condition=r.get('condition',r.get('name'))) for r in rows]
    with (run/'strength-comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(normalized)
    (out/'metadata.json').write_text(json.dumps(dict(source_summary_sha256=hashlib.sha256((run/'heldout-summary.json').read_bytes()).hexdigest(),prior_control_summary_sha256=hashlib.sha256(controls.read_bytes()).hexdigest(),plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),line_is_interpolation_guide_only=True,no_confidence_intervals=True),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--controls',type=Path,required=True);a=p.parse_args();plot(a.run,a.controls)
