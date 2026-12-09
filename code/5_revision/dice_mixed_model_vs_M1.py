import os
HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "..", "source_data")
RR = os.path.join(HERE, "..", "..", "revision_results")
OD = os.path.join(HERE, "..", "..", "revision_outputs"); os.makedirs(OD, exist_ok=True)
os.chdir(OD)
import pandas as pd, numpy as np, warnings, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
L4 = pd.read_csv(f"{SD}/boundary_v2_lesion_extent.csv")
L4 = L4.assign(dice0=L4.dice1d.fillna(0), lesion_id=L4.volume + "_" + L4.segment.astype(str) + "_" + L4.lesion.astype(str))
L4["setting"] = pd.Categorical(L4.setting, categories=["M1", "M0", "M2", "M3", "M4", "M5"])
m = smf.mixedlm("dice0 ~ C(setting)", L4, groups="volume", vc_formula={"lesion": "0 + C(lesion_id)"}).fit(reml=True, method="lbfgs")
ci = m.conf_int(); rows=[]
for k in [i for i in m.params.index if i.startswith("C(setting)")]:
    rows.append(dict(term=k[13:-1], est=f"{m.params[k]:+.3f} ({ci.loc[k,0]:+.3f} to {ci.loc[k,1]:+.3f})", p=m.pvalues[k]))
d = pd.DataFrame(rows); from statsmodels.stats.multitest import multipletests
d["p_holm"] = multipletests(d.p, method="holm")[1]; print(d.to_string()); d.to_csv("R8b_dice_vs_M1.csv", index=False)
