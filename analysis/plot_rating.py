from pathlib import Path
import numpy as np, csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.chdir(Path(__file__).resolve().parent)
data={ (v['corpus'],v['measure']):float(v['value']) for v in csv.DictReader(open('attribution.csv'))}
ink='#152f46';gold='#bc4a2a';blue='#175775'
plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':'#cad7e2','xtick.color':ink,'ytick.color':ink})
fig,axs=plt.subplots(2,2,figsize=(8,4.25),sharex=True,sharey=True)
for ax,k,t in zip(axs.flat,['en','es','news','flores'],['English originals','Spanish originals','News','FLORES articles']):
 b,e,rate=[data[k,m]for m in ['shared','separate','threshold']]
 ax.set_title(t,weight='bold',size=10.5,loc='left',pad=3)
 ax.axhline(0,color=ink,lw=.85)
 ax.plot([0,rate*100],[b,0],color=blue,lw=2.2)
 ax.plot([rate*100,100],[0,e],color=gold,lw=2.2)
 ax.plot(rate*100,0,marker='o',ms=5.2,color=ink)
 ax.annotate(f'{rate*100:.1f}%',(rate*100,0),xytext=(0,9),textcoords='offset points',ha='center',weight='bold')
 ax.grid(axis='y',color='#e3e7ea',lw=.6);ax.set_axisbelow(True)
 ax.set(ylim=(-.11,.235),xlim=(-1,101),xticks=[0,25,50,75,100],yticks=[-.1,0,.1,.2])
fig.supylabel('Spanish minus English score',x=.015,fontsize=10)
fig.supxlabel('Original difference between paired word ratings retained (%)',y=.018,fontsize=10)
fig.tight_layout(rect=(.035,.05,1,1),pad=.65)
fig.savefig('Figure2.png',dpi=340,bbox_inches='tight')
