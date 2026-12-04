import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys
root=Path(sys.argv[1]); out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
variants=['dqn','double','dueling','double_dueling']; labels=['DQN','Double','Dueling','Double + Dueling']; colors=['#465669','#126aab','#b86d21','#7555a5']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':11})
def read(ver,setting,v):
 return {p.parent.name:pd.read_csv(p) for p in sorted((root/ver/setting/v).glob('seed*/eval.csv')) if (p.parent/'DONE').exists()}
def stats(ver,s,v):
 return pd.DataFrame([{'seed':k,'bias':d.q_bias.mean(),'auc':np.trapezoid(d.return_mean,d.step)/(d.step.iloc[-1]-d.step.iloc[0]),'late':d.loc[d.step>800000,'return_mean'].mean()} for k,d in read(ver,s,v).items()]).set_index('seed')
for ver,sets in [('v1',['asterix_full','breakout_full','breakout_minimal','seaquest_full']),('v2',['breakout_full'])]:
 for s in sets:
  print(ver,s,[(v,stats(ver,s,v).mean().round(3).to_dict()) for v in variants]); print('bias paired',[(a,b, (stats(ver,s,b).bias-stats(ver,s,a).bias<0).sum()) for a,b in [('dqn','double'),('dueling','double_dueling')]])
fig,axs=plt.subplots(1,3,figsize=(10.7,3.15),sharex=True)
for ax,s in zip(axs,['breakout_full','asterix_full','seaquest_full']):
 for v,l,c in zip(variants,labels,colors):
  ds=list(read('v1',s,v).values()); y=np.array([d.return_mean for d in ds]); x=ds[0].step/1e6; m=y.mean(0); se=y.std(0,ddof=1)/np.sqrt(len(y)); ax.plot(x,m,label=l,color=c,lw=1.6); ax.fill_between(x,m-se,m+se,color=c,alpha=.13)
 ax.set_title(s.split('_')[0].title()); ax.set_xlabel('Million steps'); ax.grid(alpha=.15); ax.set_xlim(0,1)
axs[0].set_ylabel('Evaluation return'); fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.03)); fig.tight_layout(rect=(0,0,1,.89)); fig.savefig(out/'learning.pdf',bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(9.7,3.3)); rng=np.random.default_rng(4)
sets=['asterix_full','breakout_full','breakout_minimal','seaquest_full'];
for i,s in enumerate(sets):
 for j,(a,b) in enumerate([('dqn','double'),('dueling','double_dueling')]):
  d=stats('v1',s,b).bias-stats('v1',s,a).bias; x=i+(j-.5)*.25; c=[colors[1],colors[3]][j]; ax.scatter(x+rng.uniform(-.055,.055,len(d)),d,s=25,color=c,alpha=.75,label=['Standard head','Dueling head'][j] if i==0 else None); ax.plot([x-.08,x+.08],[d.mean()]*2,color=c,lw=3)
ax.axhline(0,color='black',lw=.8,ls='--'); ax.set_xticks(range(4),['Asterix','Breakout (6)','Breakout (3)','Seaquest']); ax.set_ylabel('Change in mean prediction gap\n(Double minus non-Double)'); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.16)); ax.grid(axis='y',alpha=.15); fig.tight_layout(); fig.savefig(out/'bias.pdf',bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9.8,3.4));
for ax,metric,title in zip(axs,['bias','auc'],['Mean prediction gap','Evaluation-return AUC']):
 for i,v in enumerate(variants):
  d=stats('v2','breakout_full',v)[metric]; ax.scatter(i+rng.uniform(-.09,.09,len(d)),d,s=25,color=colors[i],alpha=.75); ax.plot([i-.17,i+.17],[d.mean()]*2,color=colors[i],lw=3)
 ax.set_xticks(range(4),['DQN','Double','Dueling','Both']); ax.set_title(title); ax.grid(axis='y',alpha=.15)
fig.tight_layout(); fig.savefig(out/'replication.pdf',bbox_inches='tight'); plt.close(fig)
