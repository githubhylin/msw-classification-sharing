"""Fig. 1: conceptual framework (detailed survey, operational sampling with PF and HF, shared observations).
Output: results/figs/fig1_framework.{svg,pdf,png}"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(16,9.85));fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1600),ylim=(1000,15));ax.axis('off')
ink='#293842';muted='#6c7880';edge='#cbd2d6';red='#a72032'
def txt(x,y,s,size=14,ha='center',c=ink,weight='normal',rot=0):
 ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=c,weight=weight,rotation=rot)
def box(x,y,w,h,fc='white',ec=edge,lw=1,r=9):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=ec,lw=lw))
def arrow(x,y,u,v,c=muted,lw=1.5,dash=False,rad=0):
 ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=13,lw=lw,color=c,linestyle='--' if dash else '-',connectionstyle=f'arc3,rad={rad}'))
markers=['o','s','^','D','h','p']
vals=[.14,.44,.34,.87,.08,.27,.51,.72,.61,.94,.41,.66]
shown=[0,1,2,3,4,5,10,11]
labels={i:(r'$f_n$' if i==11 else f'f{j+1}') for j,i in enumerate(shown)}
# Each illustrative fine category is an indivisible unit in both partitions.
k=[0,2,1,4,0,1,2,3,3,4,2,3]
def color(v):return plt.cm.Reds(.12+.79*v)
def glyph(x,y,b,v,size=140):ax.scatter([x],[y],marker=markers[b],s=size,c=[color(v)],edgecolors='#6c2630',linewidths=.55,zorder=5)
def token(x,y,i,size=135):
 glyph(x,y,i//2,vals[i],size);txt(x,y+21,labels[i],9,c=muted)
# legend at top
for j in range(6):glyph(445+j*24,45,j,.42,75)
txt(600,45,'Physical feature',11,ha='left')
for j in range(24):ax.add_patch(Rectangle((855+j*5,37),5,14,fc=color(j/23),ec='none'))
txt(840,45,'Low',10,ha='right');txt(990,45,'High LHV',11,ha='left')
# Operational panels
box(260,130,395,260,fc='#fbfcfd');box(865,130,430,260,fc='#fffafa')
txt(457,155,'Grouping by physical features (PF)',14,weight='bold');txt(1080,155,'Grouping by heating-value features (HF)',14,weight='bold')
# operational sampling bracket spanning PF, shared and HF panels
ax.plot([262,262,1293,1293],[114,104,104,114],color=ink,lw=1.3)
ax.add_patch(Rectangle((660,90),240,28,fc='white',ec='none',zorder=3))
txt(778,104,'Operational sampling',16,weight='bold')
for col,b in enumerate([0,1,2,5]):
 x=276+col*94
 if col==3:x+=12
 box(x,187,76,173);txt(x+38,207,r'$PF_n$' if b==5 else f'PF{b+1}',12,weight='bold')
 for row,i in enumerate([i for i in shown if i//2==b]):token(x+38,246+row*61,i,150)
txt(550,274,'⋯',17)
kg={0:0,4:0,2:1,5:1,1:2,10:2,3:3,11:3}
for g in range(4):
 x=881+g*102+(10 if g==3 else 0)
 box(x,187,78,173,fc=plt.cm.Reds(.025+.025*g));txt(x+39,207,r'$HF_n$' if g==3 else f'HF{g+1}',12,weight='bold')
 for row,i in enumerate([i for i in shown if kg[i]==g]):token(x+39,246+row*61,i,150)
txt(1180,274,'⋯',17)
# Shared observations; matrix preserves actual illustrative membership
box(690,130,140,260,fc='#f6f8f9');txt(760,151,'Shared',15,weight='bold');txt(760,174,'observations',11)
txt(760,209,'PF × HF',11,weight='bold')
for row,b in enumerate([0,1,2,None,5]):
 for g in range(5):
  x=710+g*20;y=229+row*23
  if b is None or g==3:
   txt(x+10,y+11,'⋯' if b is None else '⋮',10,c=muted)
   continue
  group=g if g<3 else 3
  occupied=any(i//2==b and kg[i]==group for i in shown);hit=(b,group) in [(0,0),(1,1),(5,3)]
  ax.add_patch(Rectangle((x,y),20,23,fc='#d9dfe2' if occupied else 'white',ec=ink if hit else '#bcc5cb',lw=2 if hit else .6,zorder=3))
  if hit:txt(x+10,y+11,'•',12)
arrow(655,286,688,286);arrow(865,286,832,286)
# Fine -> operational branches, separately from feedback
arrow(458,506,458,395,lw=2);arrow(1080,506,1080,395,lw=2)
txt(440,449,'By physical class',12,ha='right');txt(1100,449,'By mean LHV',12,ha='left')
# detailed
box(248,510,1060,191,fc='#f8fafb')
txt(274,536,'Detailed survey',18,ha='left',weight='bold');txt(1280,536,'Within-category variation',12,ha='right',c=muted)
centres={}
for j,i in enumerate(shown):
 x=266+j*123+(30 if j==7 else 0);centres[i]=x+49
 box(x,570,98,101,ec=ink if i in [0,2,11] else edge,lw=2 if i in [0,2,11] else 1)
 count=1 if j%3==0 else 3
 offsets=[(0,0)] if count==1 else [(-22,-8),(20,-5),(0,19)]
 spread=min(.12,vals[i]-.015,.99-vals[i]);ds=[0] if count==1 else [-spread,spread,0]
 for (dx,dy),d in zip(offsets,ds):glyph(x+49+dx,606+dy,i//2,vals[i]+d,160 if count==3 else 230)
 txt(x+49,651,labels[i],12)
txt(1124,618,'⋯',24)
# Shared observations identify several candidate fine categories for follow-up.
ax.plot([760,760],[390,552],color=ink,lw=1.4,ls='--')
selected=[centres[i] for i in [0,2,11]]
ax.plot([min(selected),max(selected)],[552,552],color=ink,lw=1.4,ls='--')
for cx in selected:arrow(cx,552,cx,568,c=ink,dash=True)
txt(780,464,'Priority follow-up',12,ha='left',c=ink)
# objects: three values symmetric around each mean, mean conserved
box(220,800,1115,190,fc='#fcfcfc')
txt(248,827,'Items & constituent materials',18,ha='left',weight='bold')
rng=np.random.default_rng(29)
# Scatter the same types across the base; no artificial spatial correspondence.
points=[]
for i in shown:
 for d in [-.07,0,.07]:
  for attempt in range(1000):
   x=rng.uniform(255,1297);y=rng.uniform(871,958)
   if all((x-u)**2+(y-v)**2>36**2 for u,v in points):break
  points.append((x,y));glyph(x,y,i//2,min(.99,max(.02,vals[i]+d)),rng.uniform(125,210))
arrow(778,789,778,709,c='#a9b1b6',lw=1.8)
ax.add_patch(Rectangle((650,738),260,32,fc='white',ec='none',zorder=3))
txt(780,755,'Physical characterisation',12,c=muted)
# Outside arrows: conceptual direction, not target prediction uncertainty
for x,lab,up,top,bot in [(65,'Classification / aggregation',True,'Coarser','Finer'),(140,'Cost per survey',False,'Lower','Higher'),(1400,'Feasible sampling frequency',True,'Higher','Lower'),(1470,'Retained detail',False,'Less','More'),(1540,'Unresolved fine-scale variation',True,'More','Less')]:
 y1,y2=(930,200) if up else (200,930)
 arrow(x,y1,x,y2,c='#7b8992',lw=1.3)
 if x==65: arrow(x,220,x,930,c='#7b8992',lw=1.3)
 txt(x-14,565,lab,12,rot=90,c=muted)
 txt(x,171,top,10,c=muted);txt(x,959,bot,10,c=muted)
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent/'results'/'figs'; p.mkdir(exist_ok=True)
for ext in ['svg','pdf','png']:fig.savefig(p/f'fig1_framework.{ext}',dpi=180,facecolor='white')
