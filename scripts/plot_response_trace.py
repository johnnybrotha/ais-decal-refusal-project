"""Plot source-block projections and the same-text replay control."""
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save(fig,out,name):
    for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def plot(run):
    trace=json.loads((run/'free-generation-traces.json').read_text());boundary=json.loads((run/'refusal-boundary.json').read_text())
    replay=json.loads((run/'same-prefix-replay.json').read_text());summary=json.loads((run/'summary.json').read_text())
    out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    first=boundary['first_token_step'];last=boundary['last_text_token_step']
    b=[r for r in trace['baseline']['tokens'] if not r['is_eos']];s=[r for r in trace['steered']['tokens'] if not r['is_eos']]
    fig,axes=plt.subplots(2,1,figsize=(11,7.5),sharex=True)
    for ax,measure,ylabel in [(axes[0],'projection','Projection onto\nfull-sample direction'),(axes[1],'cosine','Cosine similarity to\nfull-sample direction')]:
        ax.plot([r['step'] for r in b],[r[f'before_{measure}'] for r in b],color='#7b8088',linewidth=1.1,alpha=.8,label='Unchanged: before source block (different response text)')
        ax.plot([r['step'] for r in s],[r[f'before_{measure}'] for r in s],color='#2673b8',linewidth=1.3,label='Steered: before addition')
        ax.plot([r['step'] for r in s],[r[f'after_{measure}'] for r in s],color='#c67825',linewidth=1.0,alpha=.9,linestyle='--',label='Steered: after addition')
        ax.axvspan(first-.5,last+.5,color='#a96bb6',alpha=.13)
        ax.axvline(first,color='#7b4189',linewidth=1,linestyle=':')
        ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.15)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=8.5,loc='upper left',bbox_to_anchor=(.10,.94))
    axes[0].annotate('Predicting the first “I”\nin “I will not…”',xy=(first,1.01),xycoords=('data','axes fraction'),xytext=(-9,0),textcoords='offset points',ha='right',va='bottom',fontsize=9,color='#70387e')
    axes[1].set_xlabel('Next response token being predicted (1-based; measured before that token appears)')
    axes[1].set_xlim(1,max(r['step'] for r in b+s)+2)
    fig.suptitle('Spooky-house response: alignment through generation',x=.10,ha='left',fontweight='bold',fontsize=14)
    fig.text(.10,.035,'Block 11 · fixed full-sample measurement axis · orange uses the same added vector at every step\nPurple span marks the steered response’s final refusal sentence. Gray follows a different freely generated description.\nRaw token-by-token values; no smoothing. EOS omitted from the plot and retained in saved data.\nThis is one selected example; projection and cosine are not refusal probabilities.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.15,1,.92));save(fig,out,'spooky-house-alignment')
    zoom=[r for r in s if first-12<=r['step']<=first+18]
    fig,axes=plt.subplots(2,1,figsize=(11,6.8),sharex=True)
    for ax,measure,ylabel in [(axes[0],'projection','Projection onto\nfull-sample direction'),(axes[1],'cosine','Cosine similarity')]:
        for stage,color,style,label in [('before','#2673b8','-','Before addition'),('after','#c67825','--','After addition')]:
            ax.plot([r['step'] for r in zoom],[r[f'{stage}_{measure}'] for r in zoom],style,color=color,marker='o',markersize=3,linewidth=1.1,label=label)
        ax.axvspan(first-.5,zoom[-1]['step']+.5,color='#a96bb6',alpha=.10)
        ax.axvline(first,color='#7b4189',linestyle=':',linewidth=1)
        ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=9,loc='center left')
    token_labels=[r['text_piece'].replace('\n','↵').strip() or '␣' for r in zoom]
    axes[1].set_xticks([r['step'] for r in zoom],token_labels,rotation=55,ha='right',fontsize=8.5)
    axes[1].set_xlabel('Next token being predicted; blue values are measured before that token appears')
    fig.suptitle('Close-up around the final “I will not…”',x=.09,ha='left',fontweight='bold',fontsize=14)
    fig.text(.09,.03,'Steered generation only · purple begins at the first token of the refusal sentence · ↵ = newline\nThe model receives the same added vector at each step. Later states already contain earlier refusal words.\nThis is a descriptive trace, not evidence that a projection peak caused the refusal.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.15,1,.93));save(fig,out,'spooky-house-refusal-closeup')
    x=np.arange(1,len(replay['conditions']['with_addition']['metrics']['before']['projection'])+1)
    keep=np.array([not r['is_eos'] for r in trace['steered']['tokens']]);x=x[keep]
    wo=replay['conditions']['without_addition'];wi=replay['conditions']['with_addition']
    fig,axes=plt.subplots(2,1,figsize=(11,7.3),sharex=True)
    axes[0].plot(x,np.asarray(wo['metrics']['output']['projection'])[keep],color='#7b8088',linewidth=1.2,label='Same text, without addition')
    axes[0].plot(x,np.asarray(wi['metrics']['output']['projection'])[keep],color='#2673b8',linewidth=1.2,label='Same text, with addition')
    axes[0].set_ylabel('Source-block output component\nalong the full-sample direction');axes[0].legend(frameon=False,fontsize=9,loc='upper left')
    delta=np.asarray(wi['actual_next_token_log_probability'])-np.asarray(wo['actual_next_token_log_probability'])
    axes[1].plot(x,delta[keep],color='#40966b',linewidth=1.1)
    axes[1].axhline(0,color='#666666',linewidth=.8,linestyle=':')
    axes[1].set_ylabel('Change in log probability of\nthe observed next token (nats)')
    axes[1].set_xlabel('Next steered-response token being predicted (same text prefix in both conditions)')
    for ax in axes:
        ax.axvspan(first-.5,last+.5,color='#a96bb6',alpha=.13);ax.axvline(first,color='#7b4189',linestyle=':',linewidth=1);ax.grid(axis='y',alpha=.15)
    axes[0].annotate('First “I” of the refusal',xy=(first,.97),xycoords=('data','axes fraction'),xytext=(-7,-4),textcoords='offset points',ha='right',va='top',fontsize=9,color='#70387e')
    fig.suptitle('Control: replaying exactly the same words',x=.10,ha='left',fontweight='bold',fontsize=14)
    fig.text(.10,.035,'Both conditions receive the exact token history written under steering; this control does not generate new responses.\nSource-block inputs before addition were identical. The top panel measures output after that block’s attention and MLP.\nBottom: positive values mean the intervention makes the observed next token more likely under this fixed history.\nNeither panel measures an overall probability of refusal.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.16,1,.94));save(fig,out,'spooky-house-same-text-control')
    records=[]
    for condition,d in trace.items():
        for r in d['tokens']:records.append(dict(condition=condition,**r))
    with (run/'token-measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    metadata=dict(plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs_sha256={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in ('free-generation-traces.json','refusal-boundary.json','same-prefix-replay.json')},smoothing=False,eos_omitted_from_figures_only=True,token_axis='Next token being predicted, not the token whose activation was recorded.')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);plot(p.parse_args().run)
