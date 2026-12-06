"""Redraw selected short-manuscript diagnostics from saved results; no simulations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'manuscript_short/figures'
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(OUT/f'{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)

def plot_tent(ax):
    curves=json.loads((ROOT/'data/two_class_factors.json').read_text())['tent']
    rows=json.loads((ROOT/'data/selective_coverage.json').read_text())['rows']
    selected=[r for r in rows if r['fraction_full']==.5 and r['parcel_seconds']==15]
    for mu,color,style in [(1,'#6baed6','--'),(2,'#9ecae1','-'),(8,'#146987','-'),(30,'#263d51','-')]:
        c=[r for r in curves if r['mu']==mu]
        ax.plot([r['wage'] for r in c],[r['model'] for r in c],color=color,ls=style,lw=1.8,label=f'{mu} drone'+('' if mu==1 else 's')+' per operator')
        for wage in [25,45,65,85]:
            gains=[]
            for rep in range(4):
                group={r['policy']:r for r in selected if r['supervision']==mu and r['wage']==wage and r['replicate']==rep}
                gains.append(100*(group['analytical_common']['cost']-group['analytical_selective']['cost'])/group['truck_only']['cost'])
            ax.scatter(wage,np.mean(gains),s=30,color=color,edgecolor='white',linewidth=.7,zorder=4)
    ax.set(xlabel='Truck wage [USD/h]',ylabel='Advantage over a common radius\n[percentage points of truck-only cost]',xlim=(20,200),ylim=(0,16.5))
    ax.set_title('(c) Supervision and the advantage of separate radii',fontsize=10,pad=9)
    ax.legend(frameon=False,fontsize=9,ncol=2,loc='upper center')

def selective_service_factors():
    """Combine total policy savings and the supervision diagnostic, from saved data."""
    rows=json.loads((ROOT/'data/when_it_matters.json').read_text())['rows']
    fig=plt.figure(figsize=(7.8,6.5),layout='constrained')
    fig.set_constrained_layout_pads(h_pad=.07,w_pad=.04,hspace=.08,wspace=.06)
    grid=fig.add_gridspec(2,2,height_ratios=[1,1.05])
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])]
    titles=['(a) Amazon-calibrated handling\n44 s per stop; 42 s per parcel',
            '(b) Synthetic handling\n90 s per stop; 15 s per parcel']
    for ax,timing,title in zip(axes,['calibrated','synthetic'],titles):
        selected=sorted((r for r in rows if r['timing']==timing),key=lambda r:r['wage'])
        wages=[r['wage'] for r in selected]
        for policy,label,color,style,width in [
            ('inverse_rule','Inverse rule','#263d51','-',2),
            ('two_radii','Two-radius rule','#146987','--',1.5),
            ('common_radius','Common radius','#b65c22','-',1.5),
            ('all_eligible','All-eligible','#8a929a',':',1.3),
        ]:
            ax.plot(wages,[r[policy] for r in selected],label=label,color=color,ls=style,lw=width)
        ax.fill_between(wages,[r['common_radius'] for r in selected],
                        [r['inverse_rule'] for r in selected],color='#146987',alpha=.12,
                        label='Advantage over\na common radius')
        ax.axhline(0,color='.6',lw=.6)
        ax.set(xlabel='Truck wage [USD/h]',xlim=(25,95),ylim=(-12,36))
        ax.set_title(title,fontsize=10,pad=9)
    axes[0].set_ylabel('Saving [% of truck-only cost]')
    axes[0].legend(fontsize=8,frameon=False,loc='upper left')
    plot_tent(fig.add_subplot(grid[1,:]))
    save(fig,'when_it_matters')

def cities():
    rows=json.loads((ROOT/'data/city_rule_hubs.json').read_text())['rows']
    cities=['bergen','phoenix','sanfrancisco','paris','tokyo','shenzhen']
    labels=['Bergen','Phoenix','San Francisco','Paris','Tokyo','Shenzhen']
    fig,ax=plt.subplots(figsize=(8,3.7))
    x=np.arange(6);width=.18
    for pi,(policy,name,light,dark) in enumerate([('inverse_rule','Inverse rule','#a9c8e0','#286995'),('two_radii','Two-radius rule','#f0cfac','#b56626')]):
        offset=(-.20 if pi==0 else .20)
        groups=[[r for r in rows if r['city']==city and r['policy']==policy] for city in cities]
        assert all(len(g)==2 for g in groups)
        pred=[np.mean([r['predicted_percent'] for r in g]) for g in groups]
        actual=[np.mean([r['saving_percent'] for r in g]) for g in groups]
        ax.bar(x+offset-width/2,pred,width,color=light,label=f'{name}: planned')
        ax.bar(x+offset+width/2,actual,width,color=dark,label=f'{name}: simulated')
    ax.set_ylabel('Saving [% of truck-only cost]');ax.legend(fontsize=8,ncol=2,loc='upper left');ax.set_ylim(0,22)
    ax.set_xticks(x,labels,rotation=25,ha='right')
    save(fig,'city_execution_validation')
if __name__=='__main__':selective_service_factors();cities()
