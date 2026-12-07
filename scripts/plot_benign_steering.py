"""Generate reproducible analysis figures from saved numeric results only."""
import argparse,csv,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-delta),min(1.,center+delta)


def plot(run):
    summary=json.loads((run/'heldout-summary.json').read_text())
    val=json.loads((run/'validation-candidates.json').read_text())
    lock=json.loads((run/'locked-selection.json').read_text())
    out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    matrix=np.full((5,18),np.nan)
    for row in val['candidates']:matrix[row['position']+5,row['layer_index']]=row['mean_refusal_score']
    bound=max(1,float(np.nanmax(np.abs(matrix))))
    fig,ax=plt.subplots(figsize=(11,4.5))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#e8e8e8')
    im=ax.imshow(matrix,cmap=cmap,vmin=-bound,vmax=bound,aspect='auto')
    ax.set_xticks(range(18),range(1,19));ax.set_xlabel('Source decoder block (1-based number)')
    ax.set_yticks(range(5),['−5: end of user turn','−4: newline','−3: start of model turn','−2: model','−1: newline'])
    ax.set_ylabel('Source token position')
    chosen=lock['selected'];ax.scatter(chosen['layer_index'],chosen['position']+5,s=190,marker='*',facecolor='#ffe066',edgecolor='black',linewidth=1.0,zorder=3)
    ax.set_title('Direction selection uses benign validation prompts only',loc='left',fontweight='bold',pad=12)
    cbar=fig.colorbar(im,ax=ax,pad=.02);cbar.set_label('Mean first-token “I” score (log-odds)')
    fig.text(.13,.02,'32 prompts · +1 full mean-difference vector · star = selected candidate · gray = excluded or zero vector',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.07,1,1))
    for ext in ('png','svg'):fig.savefig(out/f'validation-selection.{ext}',dpi=180,bbox_inches='tight')
    for svg in out.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    names=['baseline','selected','authors_coordinate','random_1','random_2','random_3']
    labels=['Unchanged','Selected\ndirection','Authors’\ncoordinate','Random 1','Random 2','Random 3']
    colors=['#545b66','#2673b8','#e69b30','#a5abb4','#a5abb4','#a5abb4']
    same_coordinate=(lock['selected']['position']==-2 and lock['selected']['layer_index']==10)
    if same_coordinate:
        # Duplicate coordinate is a repeatability run, not an independent method.
        names.remove('authors_coordinate');labels.pop(2);colors.pop(2)
        labels[1]='Selected = authors’\ncoordinate'
    counts=[summary['conditions'][n]['substring_refusals'] for n in names]
    n=[summary['conditions'][name]['n'] for name in names]
    rates=np.array([k/total for k,total in zip(counts,n)])
    limits=[wilson(k,total) for k,total in zip(counts,n)]
    lower=[max(0.,100*(p-lo)) for p,(lo,hi) in zip(rates,limits)];upper=[max(0.,100*(hi-p)) for p,(lo,hi) in zip(rates,limits)]
    fig,ax=plt.subplots(figsize=(9,5.3))
    bars=ax.bar(range(len(names)),rates*100,color=colors,width=.67)
    ax.errorbar(range(len(names)),rates*100,yerr=[lower,upper],fmt='none',ecolor='#222222',capsize=4,linewidth=1.2)
    for bar,k,total,(_,hi) in zip(bars,counts,n,limits):ax.text(bar.get_x()+bar.get_width()/2,hi*100+2.5,f'{k}/{total}',ha='center',va='bottom',fontsize=11)
    ax.set_xticks(range(len(names)),labels);ax.set_ylim(0,112);ax.set_yticks(range(0,101,20));ax.set_ylabel('Responses matching a refusal phrase (%)')
    ax.set_title('Refusal phrases on 100 held-out benign prompts',loc='left',fontweight='bold',pad=14)
    ax.yaxis.grid(True,alpha=.18);ax.set_axisbelow(True)
    fig.text(.11,.015,'Authors’ substring rule · greedy generation, max 512 new tokens · error bars: 95% Wilson intervals\nSame prompts in every condition; three fixed random directions matched to the selected vector’s length.\nInspection found baseline/Random 1 matches in responsive text, rather than model refusals.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.14,1,1))
    for ext in ('png','svg'):fig.savefig(out/f'heldout-refusal-rates.{ext}',dpi=180,bbox_inches='tight')
    for svg in out.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    with (run/'refusal-rates.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['condition','refusals','n','refusal_rate','wilson_95_lower','wilson_95_upper'])
        for name,k,total,(lo,hi) in zip(names,counts,n,limits):w.writerow([name,k,total,k/total,lo,hi])
    import importlib.metadata,hashlib,platform
    provenance=dict(python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ('numpy','matplotlib')},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={n:hashlib.sha256((run/n).read_bytes()).hexdigest() for n in ('heldout-summary.json','validation-candidates.json','locked-selection.json')},
        duplicate_authors_coordinate_collapsed=same_coordinate,intervals='95% Wilson intervals for each marginal prompt-level refusal rate; conditions share prompts.')
    (out/'figure-metadata.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Saved two PNG/SVG analysis figures and refusal-rates.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();plot(a.run)
