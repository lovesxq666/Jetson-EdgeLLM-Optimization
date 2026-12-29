#!/usr/bin/env python3
"""Regenerate README figures using the archived summary CSVs (matplotlib, numpy)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((root/"benchmarks/summary/e2e_summary.csv").open()))[:4]
dr = list(csv.DictReader((root/"benchmarks/summary/dispatch_summary.csv").open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','xtick.color':'#334155','ytick.color':'#334155','text.color':'#172B43','figure.facecolor':'white'})
labels=['KV 128','KV 512','KV 1024','KV 512\n(no graph)']
fig,ax=plt.subplots(1,2,figsize=(11.8,4.5),gridspec_kw={'width_ratios':[1.7,1]})
x=np.arange(4);b=[float(r['baseline_tps']) for r in rows];o=[float(r['optimized_tps']) for r in rows]
ax[0].bar(x-.18,b,.36,label='Baseline',color='#8BA2B7');ax[0].bar(x+.18,o,.36,label='INT4 dispatch',color='#16836E')
for i,(v,w) in enumerate(zip(b,o)):
    ax[0].text(i-.18,v+.25,f'{v:.2f}',ha='center',fontsize=8);ax[0].text(i+.18,w+.25,f'{w:.2f}',ha='center',fontsize=8)
ax[0].set(xticks=x,xticklabels=labels,ylim=(0,50),ylabel='Decode throughput (tokens/s)');ax[0].legend(frameon=False,loc='upper center',ncol=2);ax[0].grid(axis='y',alpha=.17);ax[0].set_axisbelow(True)
v=[float(r['latency_reduction_pct']) for r in rows];ax[1].barh(np.arange(4),v,color='#16836E',height=.52)
for i,z in enumerate(v):ax[1].text(z+.035,i,f'{z:.3f}%',va='center',fontsize=10)
ax[1].set(yticks=np.arange(4),yticklabels=labels,xlim=(0,1.12),xlabel='Latency reduction (%)');ax[1].invert_yaxis();ax[1].grid(axis='x',alpha=.17);ax[1].set_axisbelow(True)
fig.suptitle('Same-engine A/B comparison • batch 1 • five repeats',fontweight='bold',fontsize=14,y=.99)
fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(root/'assets/e2e_decode.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,4.1));x=np.arange(len(dr));a=[float(r['v0_us']) for r in dr];b=[float(r['dispatch_us']) for r in dr];ax.bar(x-.18,a,.36,label='V0',color='#8BA2B7');ax.bar(x+.18,b,.36,label='Dispatch',color='#16836E')
for i,(v,w) in enumerate(zip(a,b)):
    ax.text(i-.18,v+2.5,f'{v:.1f}',ha='center',fontsize=8);ax.text(i+.18,w+2.5,f'{w:.1f}',ha='center',fontsize=8)
ax.set(xticks=x,xticklabels=['Gate/up','Down','Q/O','K/V','Fallback'],ylim=(0,165),ylabel='Mean kernel latency (µs)');ax.legend(frameon=False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(root/'assets/int4_kernels.png',dpi=180,bbox_inches='tight');plt.close(fig)
