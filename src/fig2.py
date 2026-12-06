import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(14,11.5));fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1400),ylim=(1150,0));ax.axis('off')
ink='#273844';muted='#6d7d88';line='#9cabb4';blue='#eaf2f7';blueedge='#7695ac';rose='#fbefed';red='#9f4a45'
def text(x,y,s,size=14,bold=False,c=ink):ax.text(x,y,s,fontsize=size,ha='center',va='center',color=c,weight='bold' if bold else 'normal',linespacing=1.5,zorder=6)
def box(x,y,w,h,s='',size=14,fill='white',edge=line,bold=False):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=10',fc=fill,ec=edge,lw=1.2,zorder=2))
 if s:text(x+w/2,y+h/2,s,size,bold)
def arrow(x,y,u,v,c=line,dashed=False):
 ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=16,color=c,lw=1.6,linestyle='--' if dashed else '-',zorder=1))
def route(points,c=line,dashed=False):
 for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],c=c,lw=1.6,ls='--' if dashed else '-',zorder=1)
 arrow(*points[-2],*points[-1],c,dashed)
text(700,30,'Aligning composition and calorific-value data',21,True)
box(530,65,340,65,'Ed sampling\nSame sampled waste',15,blue,blueedge,True)
# Ed published data section
text(135,168,'ED DATA',11,True,c=muted)
box(125,185,330,68,'Riber classification',16,blue,blueedge,True)
box(945,185,330,68,'Götze classification',16,blue,blueedge,True)
route([(585,130),(585,157),(290,157),(290,183)])
route([(815,130),(815,157),(1110,157),(1110,183)])
box(520,185,360,100,'Category contents & correspondence\nEd supplementary material',13,blue,blueedge)
arrow(700,130,700,183)
box(125,300,330,78,'Ed–Riber\nWet-mass proportions',15,blue,blueedge,True)
box(945,300,330,78,'Ed–Götze\nWet-mass proportions',15,blue,blueedge,True)
arrow(290,253,290,298);arrow(1110,253,1110,298)
# Derivation in this study
ax.plot([90,1310],[413,413],c='#d7dfe4',lw=1)
text(170,434,'THIS STUDY',11,True,c=muted)
box(495,455,410,210,fill='#f7f9fa')
text(700,477,'Cross-classification constraints',15,True)
text(700,504,'Götze categories',11,c=muted)
# symbolic grid, merged cell signals unresolved combination
x0,y0=632,522;cw,ch=47,30
for r in range(3):
 for c in range(3):
  ax.add_patch(Rectangle((x0+c*cw,y0+r*ch),cw,ch,fc='white',ec='#aab8c1',lw=.8,zorder=3))
  if (r,c) not in [(1,1),(1,2)]:text(x0+c*cw+cw/2,y0+r*ch+ch/2,'•' if (r+c)%2==0 else '',12,c=muted)
ax.add_patch(Rectangle((x0+cw,y0+ch),cw*2,ch,fc='#dfe9ef',ec=blueedge,lw=1.4,zorder=4))
text(x0+cw*2,y0+ch*1.5,'…',16)
ax.text(610,567,'Riber categories',fontsize=10,ha='center',va='center',rotation=90,color=muted)
text(700,642,'Item-type or combined-unit proportions',12,True)
arrow(700,285,700,453)
route([(290,378),(290,558),(493,558)])
route([(1110,378),(1110,558),(907,558)])
text(387,482,'Known row totals',11,c=muted);text(1013,482,'Known column totals',11,c=muted)
# Central dry-matter input and common dry composition; side streams carry LHV.
box(535,690,330,65,'Riber dry-matter fractions',13,blue,blueedge)
box(520,795,360,85,'Aligned dry-mass composition\nCommon analytical units',15,fill='#eff4f6',bold=True)
arrow(700,755,700,793)
route([(495,630),(480,630),(480,837),(518,837)])
text(805,775,'Wet-to-dry conversion',10,c=muted)
box(125,795,330,85,'Riber fine-category LHV\nDry basis',14,rose,'#c39b96',True)
box(945,795,330,85,'Götze fine-category LHV\nDry basis',14,rose,'#c39b96',True)
# output pairing - common composition leads to both
route([(700,880),(700,952),(390,952),(390,988)])
route([(700,952),(1010,952),(1010,988)])
route([(290,880),(290,988)])
route([(1110,880),(1110,988)])
box(140,990,430,97,'Ed–Riber\nEd dry-mass composition × Riber LHV',13,fill='#f9f0ef',edge='#b98982',bold=True)
box(830,990,430,97,'Ed–Götze\nEd dry-mass composition × Götze LHV',13,fill='#f9f0ef',edge='#b98982',bold=True)
text(784,922,'Matched units',11,c=muted)
text(700,1120,'Scenario inputs and mass-weighted mixture LHV',14,True)
p=Path(__file__).resolve().parent.parent/'results'/'figs'; p.mkdir(parents=True, exist_ok=True)
for ext in ['png','svg','pdf']:fig.savefig(p/f'RCR_Fig2_Data_alignment_en.{ext}',dpi=190,facecolor='white')
