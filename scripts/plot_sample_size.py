"""Plot saved local subset analysis; does not load model or activation caches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(run):
    source=run/'summary.json'
    data=json.loads(source.read_text());rows=data['summaries']
    out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11,5.4))
    for ax,key,label,color in zip(axes,('angle_to_full_degrees','angle_between_disjoint_degrees'),('Compared with the full-sample direction','Compared with a separate, equal-sized sample'),('#2673b8','#bf6d20')):
        selected=[r for r in rows if key in r]
        x=[r['n_per_group'] for r in selected]
        ax.fill_between(x,[r[key]['p10'] for r in selected],[r[key]['p90'] for r in selected],color=color,alpha=.18,label='10th–90th percentiles')
        ax.plot(x,[r[key]['median'] for r in selected],'-o',color=color,label='Median')
        ax.set_xscale('log',base=2);ax.set_xticks(data['sizes'],data['sizes']);ax.set_ylim(0,80)
        ax.set_xlabel('Number of harmful AND harmless prompts')
        ax.set_ylabel('Angle between directions (degrees)')
        ax.set_title(label,fontsize=12,pad=12);ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,fontsize=9)
    axes[1].text(64,5,'No disjoint\npair at 64',ha='center',fontsize=9,color='#555555')
    fig.suptitle('Larger prompt samples give more consistent directions',x=.07,ha='left',fontweight='bold',fontsize=14)
    fig.text(.07,.035,'Gemma 2B IT · fixed block 11, token “model” · 200 random trials per size · 0° means identical direction\nLeft: reference uses all 119 harmful and 127 harmless prompts, including the sampled prompts.\nRight: no shared prompts within each pair. Bands show variation across subsets, not confidence intervals.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.17,1,.93))
    for ext in ('png','svg'):fig.savefig(out/f'direction-stability.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    csv_rows=[]
    for row in rows:
        record={'n_per_group':row['n_per_group'],'repeats':data['repeats']}
        for key in ('cosine_to_full','angle_to_full_degrees','norm_ratio_to_full','cosine_between_disjoint','angle_between_disjoint_degrees'):
            for stat in ('p10','median','p90'):record[f'{key}_{stat}']=row.get(key,{}).get(stat)
        csv_rows.append(record)
    with (run/'plot-data.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csv_rows[0]),lineterminator='\n');w.writeheader();w.writerows(csv_rows)
    metadata={'source_summary_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'plot_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'band_definition':'10th–90th percentiles across random subsets; not population confidence intervals'}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);plot(p.parse_args().run)
