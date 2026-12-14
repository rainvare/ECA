"""Gráfico de penetración de IA por campo a partir de outputs/ia_proyeccion_2030.csv."""
import csv
from collections import defaultdict
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=list(csv.DictReader(open('outputs/ia_proyeccion_2030.csv')))
F=defaultdict(lambda:[0.0]*6)
cols=['penetracion_2020','penetracion_2025','proyeccion_2030','p10_2030','p90_2030']
for r in R:
    w=float(r['trabajos_2025']); f=F[r['campo']]; f[0]+=w
    for c,k in enumerate(cols,1): f[c]+=w*float(r[k])
rows=sorted(((k,*[v/f[0] for v in f[1:]]) for k,f in F.items()), key=lambda x:x[3])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(8.5,9),dpi=150)
for i,(k,a,b,c,lo,hi) in enumerate(rows):
    ax.plot([lo,hi],[i,i],color='#f47230',alpha=0.30,lw=5,solid_capstyle='round',zorder=1)
    ax.plot([a,b],[i,i],color='#9fc3ee',lw=2,zorder=2)
    ax.plot([b,c],[i,i],color='#f47230',lw=2,ls=(0,(2,2)),zorder=2)
    ax.scatter([a],[i],s=36,color='#9fc3ee',edgecolor='white',lw=1.5,zorder=3)
    ax.scatter([b],[i],s=40,color='#257de0',edgecolor='white',lw=1.5,zorder=3)
    ax.scatter([c],[i],s=44,color='#f47230',edgecolor='white',lw=1.5,zorder=3)
    ax.text(hi*1.08,i,f"{c:.1f}%",va='center',color='#191919',fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],color='#191919')
ax.set_xscale('log'); ax.set_xlim(0.05,100)
ax.set_xticks([0.05,0.1,0.3,1,3,10,30]); ax.set_xticklabels(['0,05%','0,1%','0,3%','1%','3%','10%','30%'],color='#666666')
ax.grid(axis='x',color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
h=[Line2D([],[],marker='o',ls='',color='#9fc3ee',ms=7,label='2020'),Line2D([],[],marker='o',ls='',color='#257de0',ms=7,label='2025'),
   Line2D([],[],marker='o',ls='',color='#f47230',ms=7,label='Proyección 2030'),Line2D([],[],color='#f47230',alpha=0.3,lw=5,label='Rango 80% (errores de backtest)')]
ax.legend(handles=h,loc='lower right',frameon=False,fontsize=8)
ax.set_title('Penetración de la IA por campo (% de trabajos con el subcampo IA)\nOpenAlex Topics, ponderado por volumen · proyección: curva S por subcampo',loc='left',fontsize=10,color='#191919')
fig.tight_layout(); fig.savefig('outputs/ia_penetracion_por_campo.png',dpi=150)
