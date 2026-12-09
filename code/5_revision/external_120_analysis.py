import os
HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "..", "source_data")
RR = os.path.join(HERE, "..", "..", "revision_results")
OD = os.path.join(HERE, "..", "..", "revision_outputs"); os.makedirs(OD, exist_ok=True)
os.chdir(OD)
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
S=pd.read_csv(os.path.join(RR, 'external_all_per_scan.csv')); B=pd.read_csv(os.path.join(RR, 'external_all_per_branch.csv'))
B=B.merge(S[['id','set','quality']],on='id').dropna(subset=['sten_learned','sten_classic']); rng=np.random.default_rng(1); NB=2000
def boot_scan(df, f):
    ids=df.id.unique(); g={i:d for i,d in df.groupby('id')}; v=[]
    for _ in range(NB):
        s=rng.choice(ids,len(ids)); v.append(f(pd.concat([g[i] for i in s])))
    return np.percentile(v,[2.5,97.5])
out=[]
for name,sel in [('new 100',S.set!='original 20'),('original 20',S.set=='original 20'),('all 120',S.set.notna())]:
    ids=S[sel].id
    for dis in [False,True]:
        b=B[B.id.isin(ids)&(B.disease==dis)]
        d=lambda x:(x.sten_classic-x.sten_learned).mean()
        ci=boot_scan(b,d); ps=b.groupby('id')[['sten_learned','sten_classic']].mean()
        f50=lambda x,c:(x[c]>=50).mean()*100
        cl=boot_scan(b,lambda x:f50(x,'sten_learned')); cc=boot_scan(b,lambda x:f50(x,'sten_classic'))
        out.append(dict(set=name,disease=dis,scans=b.id.nunique(),branches=len(b),learned=round(b.sten_learned.mean(),1),classic=round(b.sten_classic.mean(),1),
          diff=f"{d(b):.1f} ({ci[0]:.1f}–{ci[1]:.1f})",ge50_learned=f"{f50(b,'sten_learned'):.1f} ({cl[0]:.1f}–{cl[1]:.1f})",ge50_classic=f"{f50(b,'sten_classic'):.1f} ({cc[0]:.1f}–{cc[1]:.1f})",
          p_scan_wilcoxon=f"{wilcoxon(ps.sten_classic,ps.sten_learned).pvalue:.1e}"))
E2=pd.DataFrame(out); print(E2.to_string())
for name,sel in [('new 100',S.set!='original 20'),('all 120',S.set.notna())]:
    s=S[sel]['p95_healthy+calcium'].round(6); print(name,'most common p95 value count:',s.value_counts().iloc[0], 'unique',s.nunique())
rows=[]
for q in sorted(S.quality.unique()):
    s=S[S.quality==q]; b=B[(B.quality==q)&(~B.disease)]
    def auc(c):
        if s.disease.nunique()<2: return 'n/a'
        a=roc_auc_score(s.disease,s[c]); v=[]
        for _ in range(NB):
            t=s.sample(len(s),replace=True,random_state=rng.integers(1e9))
            if t.disease.nunique()==2: v.append(roc_auc_score(t.disease,t[c]))
        return f"{a:.2f} ({np.percentile(v,2.5):.2f}–{np.percentile(v,97.5):.2f})"
    rows.append(dict(quality=q,scans=len(s),with_disease=int(s.disease.sum()),AUC_healthy_cal=auc('p95_healthy+calcium'),AUC_classic_cal=auc('p95_classic+calcium'),
       dice=round(s.healthy_dice.mean(),3),free_branches=len(b),free_learned=round(b.sten_learned.mean(),1),free_classic=round(b.sten_classic.mean(),1)))
Q=pd.DataFrame(rows); print(Q.to_string())
from scipy.stats import spearmanr; print('quality vs dice rho',spearmanr(S.quality,S.healthy_dice))
with pd.ExcelWriter('Paper2_external_120_analysis.xlsx') as w:
    E2.to_excel(w,'E2_with_scan_CI',index=False); Q.to_excel(w,'by_image_quality',index=False); S.to_excel(w,'per_scan',index=False)
