"""Figure 11 (revised): external test on 120 ImageCAS-X scans. Reads revision_results/external_all_per_branch.csv and Paper2_external_120_analysis.xlsx (outputs of external_120_scans.py / external_120_analysis.py)."""
import os, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
HERE=os.path.dirname(os.path.abspath(__file__)); RR=os.path.join(HERE,'..','..','revision_results'); OUT=os.path.join(HERE,'..','..','regenerated_figures'); os.makedirs(OUT,exist_ok=True)
import matplotlib.pyplot as plt, openpyxl
from sklearn.metrics import roc_auc_score
Br=pd.read_csv(os.path.join(RR,'external_all_per_branch.csv')).dropna(subset=['sten_learned','sten_classic'])
wb=openpyxl.load_workbook(os.path.join(RR,'Paper2_external_120_analysis.xlsx'),data_only=True)
r=list(wb['per_scan'].values); S=pd.DataFrame(r[1:],columns=r[0])
print(Br.groupby('disease').size(), Br.groupby('disease')[['sten_learned','sten_classic']].mean())
OR,BL='#D55E00','#0072B2'; rng=np.random.default_rng(0)
plt.rcParams.update({'font.size':9.5,'font.family':'DejaVu Sans'})
fig,(a,b)=plt.subplots(1,2,figsize=(7.8,3.6),gridspec_kw=dict(width_ratios=[1.15,1]),dpi=600)
for k,dis in enumerate([False,True]):
    d=Br[Br.disease==dis]; x0=k*2.6; n=len(d); ns=d.id.nunique()
    jc=x0+rng.uniform(-.18,.18,n); jl=x0+1+rng.uniform(-.18,.18,n)
    for i in range(n): a.plot([jc[i],jl[i]],[d.sten_classic.iloc[i],d.sten_learned.iloc[i]],color='#bbbbbb',lw=.2,alpha=.35,zorder=1)
    a.scatter(jc,d.sten_classic,s=2.5,color=OR,zorder=2); a.scatter(jl,d.sten_learned,s=2.5,color=BL,zorder=2)
    a.plot([x0-.3,x0+.3],[d.sten_classic.median()]*2,color=OR,lw=2.2,zorder=3); a.plot([x0+.7,x0+1.3],[d.sten_learned.median()]*2,color=BL,lw=2.2,zorder=3)
    a.text(x0+.5,114,('without disease' if not dis else 'with disease')+f'\n({n} branches, {ns} scans)',ha='center',va='center')
a.axhline(50,ls='--',color='#666',lw=1); a.text(4.08,52,'50%',color='#666',ha='right',fontsize=8.5)
a.set_xticks([0,1,2.6,3.6]); a.set_xticklabels(['classic','learned','classic','learned']); a.set_ylim(-3,124); a.set_xlim(-.5,4.1)
a.set_yticks(range(0,101,20)); a.set_ylabel('branch stenosis (%)'); a.set_title('(a) stenosis per branch; bars = median',loc='left',fontsize=9.5)
a.grid(axis='y',color='#e5e5e5'); a.set_axisbelow(True)
for s in ['top','right']: a.spines[s].set_visible(False); b.spines[s].set_visible(False)
nd,nf=int(S.disease.sum()),int((~S.disease.astype(bool)).sum())
for k,(c,col,lab) in enumerate([('p95_classic+calcium',OR,'classic + calcium'),('p95_healthy+calcium',BL,'healthy + calcium')]):
    au=roc_auc_score(S.disease.astype(bool),S[c])
    for j,dis in enumerate([False,True]):
        v=S[S.disease.astype(bool)==dis][c]; x=k*2.4+j+rng.uniform(-.25,.25,len(v))
        b.scatter(x,v,s=6,color=col,alpha=.8)
    b.text(k*2.4+.5,1.04,f'{lab}\nAUC {au:.2f}',ha='center',va='center',color=col)
b.set_xticks([0,1,2.4,3.4]); b.set_xticklabels(['no\ndisease','disease','no\ndisease','disease'])
b.set_ylim(0.6,1.09); b.set_ylabel('95th percentile of P(plaque) per scan'); b.grid(axis='y',color='#e5e5e5'); b.set_axisbelow(True)
b.set_title(f'(b) scan score ({nd} with, {nf} without disease)',loc='left',fontsize=9.5)
plt.tight_layout(); plt.savefig(os.path.join(OUT,'Figure_11_external_120.png'),dpi=600); 
