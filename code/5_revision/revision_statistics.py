import os
HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, "..", "..", "source_data")
RR = os.path.join(HERE, "..", "..", "revision_results")
OD = os.path.join(HERE, "..", "..", "revision_outputs"); os.makedirs(OD, exist_ok=True)
os.chdir(OD)
import os, sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R10 = SD
G = {"__name__": "lib", "QUICK_TEST": False}
exec(compile(open(os.path.join(HERE, "..", "2_external", "paper2_core.py")).read(), "lib", "exec"), G)
P2 = G["P2"]; ref_diameter = G["ref_diameter"]; nested_cut = G["p2_nested_cut"]
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, confusion_matrix, f1_score, cohen_kappa_score
from sklearn.ensemble import HistGradientBoostingClassifier
NB = int(os.environ.get("NB", 2000)); rng = np.random.default_rng(2026)
B = pd.read_csv(os.path.join(RR, "points_baseline (published).csv.gz"))
VEND = pd.read_csv(f"{SD}/vendors.csv").set_index("volume").vendor.to_dict()
B["vendor"] = B.volume.map(VEND); B["y"] = B.lesion > 0
VOLS = np.array(sorted(B.volume.unique()))
SETS3 = ["classic+calcium", "healthy+calcium", "all"]
OUT = {}


def auc(s, y):
    return G["p2_auc"](s, y)


def boot(df, fn, nb=NB, key="volume"):
    groups = {v: g for v, g in df.groupby(key)}; ids = list(groups); vals = []
    for _ in range(nb):
        pk = rng.choice(ids, len(ids))
        try:
            v = fn(pd.concat([groups[i] for i in pk], ignore_index=True))
            if v is not None and np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def fmt(v, ci, d=3, pct=False):
    if pct:
        return f"{100 * v:.1f} ({100 * ci[0]:.1f}–{100 * ci[1]:.1f})"
    return f"{v:.{d}f} ({ci[0]:.{d}f}–{ci[1]:.{d}f})"


for s in SETS3:
    B[f"det_{s}"], _ = nested_cut(B, f"pl_{s}", B.y)
    for spec in (0.80, 0.90):
        col = f"fs{int(spec * 100)}_{s}"; B[col] = False
        for f in B.fold.unique():
            tr = B[(B.fold != f) & ~B.y]; thr = np.quantile(tr[f"pl_{s}"], spec)
            B.loc[B.fold == f, col] = B.loc[B.fold == f, f"pl_{s}"] >= thr


def opmetrics(d, col):
    y, p = d.y.values, d[col].values
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1),
                bal=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)))


rows = []
prev = B.y.mean()
for s in SETS3:
    a = auc(B[f"pl_{s}"], B.y); ap = average_precision_score(B.y, B[f"pl_{s}"])
    r = dict(feature_set=s, AUC=fmt(a, boot(B, lambda d: auc(d[f"pl_{s}"], d.y))),
             AUPRC=fmt(ap, boot(B, lambda d: average_precision_score(d.y, d[f"pl_{s}"]))), prevalence=f"{100 * prev:.1f} %")
    for lab, col in [("Youden", f"det_{s}"), ("spec 0.80", f"fs80_{s}"), ("spec 0.90", f"fs90_{s}")]:
        m = opmetrics(B, col)
        for k in ["sens", "spec", "ppv", "npv", "bal"]:
            r[f"{lab} {k}"] = fmt(m[k], boot(B, lambda d, c=col, kk=k: opmetrics(d, c)[kk]))
    rows.append(r)
T1 = pd.DataFrame(rows); OUT["R1_cross_section_operating"] = T1
rows = []
for s in ["healthy+calcium", "all"]:
    for t, tn in [(1, "non-calcified"), (2, "calcified"), (3, "mixed")]:
        d = B[(B.ptype == t) | ~B.y]
        rows.append(dict(feature_set=s, plaque_type=tn, cross_sections=int((B.ptype == t).sum()),
                         AUC_vs_lesion_free=fmt(auc(d[f"pl_{s}"], d.ptype == t), boot(d, lambda x: auc(x[f"pl_{s}"], x.ptype == t))),
                         sensitivity_Youden=fmt(B[B.ptype == t][f"det_{s}"].mean(), boot(B[B.ptype == t], lambda x: x[f"det_{s}"].mean()))))
OUT["R2_per_type_cross_section"] = pd.DataFrame(rows)

LES = []
for (v, sg, l), g in B[B.y].groupby(["volume", "segment", "lesion"]):
    r = dict(volume=v, segment=sg, lesion=l, ptype=int(g.ptype.max()), fold=int(g.fold.iloc[0]))
    for s in SETS3:
        r[f"det_{s}"] = bool(g[f"det_{s}"].any()); r[f"fs90_{s}"] = bool(g[f"fs90_{s}"].any()); r[f"max_{s}"] = float(g[f"pl_{s}"].max())
        r[f"p_{s}"] = g[[f"p1_{s}", f"p2_{s}", f"p3_{s}"]].sum().values
    LES.append(r)
LES = pd.DataFrame(LES)
free = B[~B.y]
rows = []
for s in SETS3:
    rows.append(dict(feature_set=s, lesions_detected=f"{int(LES[f'det_{s}'].sum())}/{len(LES)}",
                     detection_rate=fmt(LES[f"det_{s}"].mean(), boot(LES, lambda d: d[f"det_{s}"].mean()), pct=True),
                     lesion_free_flagged=fmt(free[f"det_{s}"].mean(), boot(free, lambda d: d[f"det_{s}"].mean()), pct=True),
                     detected_at_spec90=f"{int(LES[f'fs90_{s}'].sum())}/{len(LES)}",
                     lesion_free_flagged_spec90=f"{100 * free[f'fs90_{s}'].mean():.1f} %"))
OUT["R3_table3_lesion_detection_CI"] = pd.DataFrame(rows)

import statsmodels.api as sm
import statsmodels.formula.api as smf
long = LES.melt(id_vars=["volume", "segment", "lesion"], value_vars=[f"det_{s}" for s in SETS3], var_name="set", value_name="det")
long["set"] = long.set.str.replace("det_", ""); long["det"] = long.det.astype(int)
long["set"] = pd.Categorical(long.set, categories=["healthy+calcium", "classic+calcium", "all"])
gee = []
try:
    m = smf.gee("det ~ C(set)", groups="volume", data=long, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    for k in m.params.index[1:]:
        ci = m.conf_int().loc[k]
        gee.append(dict(model="GEE logistic, patient clusters (exchangeable); reference = healthy+calcium", term=k,
                        odds_ratio=f"{np.exp(m.params[k]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})", p=f"{m.pvalues[k]:.3f}"))
except Exception as e:
    gee.append(dict(model="GEE failed", term=str(e)))
OUT["R4_table3_GEE"] = pd.DataFrame(gee)

rows = []
for target in (0.20, 0.30):
    r = dict(lesion_free_flag_rate=f"{int(target * 100)} %")
    for s in SETS3:
        det = pd.Series(False, index=B.index)
        for f in B.fold.unique():
            thr = np.quantile(B[(B.fold != f) & ~B.y][f"pl_{s}"], 1 - target); det[B.fold == f] = B.loc[B.fold == f, f"pl_{s}"] >= thr
        d2 = B.assign(dd=det); nl = d2[d2.y].groupby(["volume", "segment", "lesion"]).dd.any()
        r[s] = f"{int(nl.sum())}/{len(nl)}"
    rows.append(r)
OUT["R5_table3_anomaly_matched_flag_rate"] = pd.DataFrame(rows)

yt = LES.ptype.values; yp = np.array([1 + int(np.argmax(p)) for p in LES["p_all"]])
cm = confusion_matrix(yt, yp, labels=[1, 2, 3])
prec, rec, f1 = [], [], []
for c in [1, 2, 3]:
    tp = ((yp == c) & (yt == c)).sum(); prec.append(tp / max((yp == c).sum(), 1)); rec.append(tp / max((yt == c).sum(), 1))
    f1.append(2 * prec[-1] * rec[-1] / max(prec[-1] + rec[-1], 1e-9))
acc_ci = boot(LES.assign(c=(yt == yp)), lambda d: d.c.mean())
T3 = pd.DataFrame(cm, index=["true non-calcified", "true calcified", "true mixed"], columns=["pred non-calcified", "pred calcified", "pred mixed"])
T3b = pd.DataFrame(dict(class_=["non-calcified", "calcified", "mixed"], n=[int((yt == c).sum()) for c in [1, 2, 3]],
                        precision=np.round(prec, 3), recall_sensitivity=np.round(rec, 3), F1=np.round(f1, 3)))
T3c = pd.DataFrame([dict(accuracy=fmt((yt == yp).mean(), acc_ci), macro_F1=f"{np.mean(f1):.3f}", cohen_kappa=f"{cohen_kappa_score(yt, yp):.3f}",
                         majority_class_accuracy=f"{max(np.bincount(yt)[1:]) / len(yt):.3f}", chance_accuracy=f"{np.sum((np.bincount(yt)[1:] / len(yt)) ** 2):.3f}")])
OUT["R6_type_confusion"] = T3.reset_index(); OUT["R6_type_per_class"] = T3b; OUT["R6_type_summary"] = T3c

L4 = pd.read_csv(f"{SD}/boundary_v2_lesion_extent.csv")
pub4 = pd.read_csv(f"{SD}/Table_4.csv")
fpp = dict(zip(["M0", "M1", "M2", "M3", "M4", "M5"], pub4["False plaques per patient"].values))
rows = []
for mth, g in L4.groupby("setting"):
    d = g[g.detected]; tp = int(g.detected.sum()); fp_total = fpp[mth] * g.volume.nunique()
    rows.append(dict(method=mth, detected=f"{tp}/{len(g)}", detection_rate=fmt(g.detected.mean(), boot(g, lambda x: x.detected.mean()), pct=True),
                     Dice_all_lesions_missed0=fmt(g.dice1d.fillna(0).mean(), boot(g, lambda x: x.dice1d.fillna(0).mean())),
                     Dice_detected_only=f"{d.dice1d.mean():.3f}", start_err_detected_median=f"{d.start_err.abs().median():.1f}",
                     end_err_detected_median=f"{d.end_err.abs().median():.1f}", false_plaques_total=f"{fp_total:.0f}",
                     lesion_level_PPV=f"{tp / (tp + fp_total):.2f}"))
OUT["R7_table4_integrated"] = pd.DataFrame(rows)
mm = []
L4 = L4.assign(dice0=L4.dice1d.fillna(0), lesion_id=L4.volume + "_" + L4.segment.astype(str) + "_" + L4.lesion.astype(str))
L4["setting"] = pd.Categorical(L4.setting, categories=["M0", "M1", "M2", "M3", "M4", "M5"])
for outcome, data, note in [("dice0", L4, "Dice 1D, missed lesions = 0"),
                            ("abs_start", L4[L4.detected].assign(abs_start=lambda x: x.start_err.abs()), "|start error| mm, detected lesions"),
                            ("abs_end", L4[L4.detected].assign(abs_end=lambda x: x.end_err.abs()), "|end error| mm, detected lesions")]:
    try:
        m = smf.mixedlm(f"{outcome} ~ C(setting)", data, groups="volume", vc_formula={"lesion": "0 + C(lesion_id)"}).fit(reml=True, method="lbfgs")
        for k in [i for i in m.params.index if i.startswith("C(setting)")]:
            ci = m.conf_int().loc[k]
            mm.append(dict(outcome=note, model="linear mixed model: random intercept patient + lesion within patient; reference M0",
                           term=k.replace("C(setting)[T.", "").replace("]", ""), estimate=f"{m.params[k]:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f})", p=f"{m.pvalues[k]:.2g}"))
    except Exception as e:
        mm.append(dict(outcome=note, model="failed", term=str(e)[:80]))
g1 = L4[L4.setting.isin(["M1", "M2", "M3", "M4", "M5"])].copy(); g1["setting"] = pd.Categorical(g1.setting.astype(str), categories=["M1", "M2", "M3", "M4", "M5"])
try:
    m = smf.gee("detected ~ C(setting)", groups="volume", data=g1.assign(detected=g1.detected.astype(int)), family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    for k in m.params.index[1:]:
        ci = m.conf_int().loc[k]
        mm.append(dict(outcome="lesion detected", model="GEE logistic, patient clusters; reference M1 (M0 detects all lesions)",
                       term=k.replace("C(setting)[T.", "").replace("]", ""), estimate=f"OR {np.exp(m.params[k]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})", p=f"{m.pvalues[k]:.2g}"))
except Exception as e:
    mm.append(dict(outcome="lesion detected", model="GEE failed", term=str(e)[:80]))
OUT["R8_table4_mixed_models"] = pd.DataFrame(mm)

PV = pd.read_csv(f"{SD}/points_v3.csv").sort_values(["volume", "segment", "s"]); S0 = pd.read_csv(f"{SD}/segments_v3.csv")
END, MINREF = 4.0, 1.5; ndi = G["ndimage"]
rows = []
for (v, sg), g in PV.groupby(["volume", "segment"], sort=False):
    s = g.s.values; inner = (s >= END) & (s <= s[-1] - END)
    for w in [1, 3, 5, 7, 9]:
        da = ndi.median_filter(g.d_act.values, size=w, mode="nearest"); dh = ndi.median_filter(g.d_healthy.values, size=w, mode="nearest")
        dc = ref_diameter(s, da)
        refs = {"learned": dh, "classic": dc, "max": np.fmax(dh, dc), "mean": np.nanmean(np.vstack([dh, dc]), 0)}
        r = dict(volume=v, segment=sg, fold=int(g.fold.iloc[0]), qca=g.qca.iloc[0], win=w)
        for k, ref in refs.items():
            ref = ndi.median_filter(ref, size=w, mode="nearest")
            st = np.clip(1 - da / np.where(ref > 0, ref, np.nan), 0, 1) * 100
            el = inner & (da > 0) & (np.nan_to_num(ref) >= MINREF) & np.isfinite(st)
            r[k] = float(np.nanmax(st[el])) if el.any() else 0.0
        rows.append(r)
A = pd.DataFrame(rows).dropna(subset=["qca"]); A = A[A.qca >= 0]
LONG = A.melt(id_vars=["volume", "segment", "fold", "qca", "win"], value_vars=["learned", "classic", "max", "mean"], var_name="ref", value_name="sten")
LONG["err"] = (LONG.sten - LONG.qca).abs()
crit_bal = lambda d: 0.5 * (d[d.qca == 0].err.mean() + d[d.qca > 0].err.mean())
crit_all = lambda d: d.err.mean()


def nested(refs, crit):
    sel, ch = [], []
    for f in sorted(LONG.fold.unique()):
        tr = LONG[(LONG.fold != f) & LONG.ref.isin(refs)]
        best = min(((crit(g), w, r) for (w, r), g in tr.groupby(["win", "ref"])))
        sel.append(LONG[(LONG.fold == f) & (LONG.win == best[1]) & (LONG.ref == best[2])]); ch.append(f"{best[2]} {best[1] * 0.5:.1f} mm")
    return pd.concat(sel), ch


SETT = {"Default, classic reference (4.5 mm)": (LONG[(LONG.win == 9) & (LONG.ref == "classic")], "fixed"),
        "Default, learned reference (4.5 mm)": (LONG[(LONG.win == 9) & (LONG.ref == "learned")], "fixed"),
        "Criterion overall MAE (learned or hybrid)": nested(["learned", "classic", "max", "mean"], crit_all),
        "Criterion balanced MAE, learned only": nested(["learned"], crit_bal),
        "Criterion balanced MAE, learned or hybrid": nested(["learned", "classic", "max", "mean"], crit_bal)}
mae = lambda d: float(d.err.mean())
rows, cad = [], []
for name, (S, ch) in SETT.items():
    r = dict(setting=name, chosen_per_fold=", ".join(ch) if isinstance(ch, list) else ch)
    for gname, gf in [("All", lambda x: x), ("QCA 0%", lambda x: x[x.qca == 0]), ("QCA > 0%", lambda x: x[x.qca > 0]), ("QCA >= 50%", lambda x: x[x.qca >= 50])]:
        sub = gf(S); r[f"{gname} (n={len(sub)})"] = fmt(mae(sub), boot(S, lambda d, gf=gf: mae(gf(d))), d=1)
    rows.append(r)
    for thr in (50, 70):
        f = lambda d, t=thr: dict(sens=((d.sten >= t) & (d.qca >= t)).sum() / max((d.qca >= t).sum(), 1),
                                 spec=((d.sten < t) & (d.qca < t)).sum() / max((d.qca < t).sum(), 1),
                                 ppv=((d.sten >= t) & (d.qca >= t)).sum() / max((d.sten >= t).sum(), 1),
                                 npv=((d.sten < t) & (d.qca < t)).sum() / max((d.sten < t).sum(), 1),
                                 bal=0.5 * (((d.sten >= t) & (d.qca >= t)).sum() / max((d.qca >= t).sum(), 1) + ((d.sten < t) & (d.qca < t)).sum() / max((d.qca < t).sum(), 1)))
        v = f(S); cad.append(dict(setting=name, threshold=f"QCA >= {thr}%", positives=int((S.qca >= thr).sum()),
                                  **{k: fmt(v[k], boot(S, lambda d, kk=k: f(d)[kk])) for k in v}))
OUT["R9_table6_with_CI"] = pd.DataFrame(rows); OUT["R10_stenosis_cadrads3"] = pd.DataFrame(cad)

S0v = S0.dropna(subset=["qca"]); S0v = S0v[S0v.qca >= 0].assign(vendor=lambda d: d.volume.map(VEND))
PV["vendor"] = PV.volume.map(VEND); PV["y"] = PV.lesion > 0
rows = []
for v in ["PHILIPS", "SIEMENS", "TOSHIBA"]:
    d = PV[PV.vendor == v]; sg = S0v[S0v.vendor == v]
    rows.append(dict(vendor=v, patients=d.volume.nunique(), detection_AUC_all=fmt(auc(d.p_lesion_gbm, d.y), boot(d, lambda x: auc(x.p_lesion_gbm, x.y))),
                     segments_with_QCA=len(sg), MAE_learned=fmt((sg.sten_v1 - sg.qca).abs().mean(), boot(sg, lambda x: (x.sten_v1 - x.qca).abs().mean()), d=1),
                     MAE_classic=fmt((sg.sten_classic - sg.qca).abs().mean(), boot(sg, lambda x: (x.sten_classic - x.qca).abs().mean()), d=1)))
OUT["R11_table7_vendor_CI"] = pd.DataFrame(rows)

rows = []
for v in VOLS:
    d = B[B.volume != v]
    rows.append(dict(left_out=v, vendor=VEND[v], **{f"AUC {s}": auc(d[f"pl_{s}"], d.y) for s in SETS3}))
LO = pd.DataFrame(rows); LO["diff healthy-classic"] = LO["AUC healthy+calcium"] - LO["AUC classic+calcium"]
OUT["R12_leave_one_patient_out"] = pd.concat([LO, pd.DataFrame([dict(left_out="min", **LO.drop(columns=["left_out", "vendor"]).min()),
                                                                 dict(left_out="max", **LO.drop(columns=["left_out", "vendor"]).max())])])
X = G["v3_gbm_point_features"](B); yc = np.clip(B.ptype.values, 0, 3)
cols = {s: (list(X.columns) if G["SETS"][s] is None else G["SETS"][s]) for s in SETS3}
rep = []
for k in range(int(os.environ.get("NREP", 20))):
    r2 = np.random.default_rng(100 + k); fold = {}
    for v in ["PHILIPS", "SIEMENS", "TOSHIBA"]:
        vv = r2.permutation([x for x in VOLS if VEND[x] == v])
        for i, x in enumerate(vv):
            fold[x] = i % 3
    fv = B.volume.map(fold).values; res = {}
    for s in SETS3:
        p = np.zeros(len(B))
        for f in range(3):
            tr, te = fv != f, fv == f
            gb = HistGradientBoostingClassifier(max_iter=G["P3"]["G_MAX_ITER"], class_weight="balanced", random_state=G["P3"]["SEED"]).fit(X.loc[tr, cols[s]], yc[tr])
            pr = gb.predict_proba(X.loc[te, cols[s]]); p[te] = 1 - pr[:, list(gb.classes_).index(0)]
        res[s] = auc(p, B.y)
    rep.append(dict(repeat=k, **{f"AUC {s}": v for s, v in res.items()}, diff=res["healthy+calcium"] - res["classic+calcium"]))
RP = pd.DataFrame(rep)
OUT["R13_repeated_cv"] = pd.concat([RP, pd.DataFrame([dict(repeat="mean", **RP.drop(columns="repeat").mean()), dict(repeat="SD", **RP.drop(columns="repeat").std()),
                                                      dict(repeat="min", **RP.drop(columns="repeat").min()), dict(repeat="max", **RP.drop(columns="repeat").max())])])

base = ["d_act_m", "d_healthy_m", "d_classic", "sten_learned", "sten_classic", "hu_deficit", "cal_area", "plaque_area_learned", "plaque_area_classic"]
base = [c for c in base if c in X.columns]
OUT["R14_feature_correlation_spearman"] = X[base].corr(method="spearman").round(2).reset_index()
from statsmodels.stats.outliers_influence import variance_inflation_factor
Z = (X[base] - X[base].mean()) / X[base].std(); Z = sm.add_constant(Z.fillna(0))
OUT["R15_VIF"] = pd.DataFrame(dict(feature=base, VIF=[round(variance_inflation_factor(Z.values, i + 1), 1) for i in range(len(base))]))
GROUPS = {"learned reference": [c for c in X.columns if any(k in c for k in ["healthy", "learned", "hu_deficit", "score_combined"])],
          "classic reference": [c for c in X.columns if "classic" in c],
          "calcium": [c for c in X.columns if "cal_area" in c],
          "lumen size": [c for c in X.columns if c in ("d_act_m", "area_act", "d_act")],
          "position": [c for c in X.columns if c in ("segment", "rel_pos")]}
rows = []
for f in sorted(B.fold.unique()):
    tr, te = B.fold.values != f, B.fold.values == f
    gb = HistGradientBoostingClassifier(max_iter=G["P3"]["G_MAX_ITER"], class_weight="balanced", random_state=G["P3"]["SEED"]).fit(X.loc[tr], yc[tr])
    prb = lambda Xt: 1 - gb.predict_proba(Xt)[:, list(gb.classes_).index(0)]
    a0 = auc(prb(X.loc[te]), B.y.values[te]); r = dict(fold=f, AUC=a0)
    for gname, gc in GROUPS.items():
        drops = []
        for rep_ in range(5):
            Xp = X.loc[te].copy(); perm = np.random.default_rng(rep_).permutation(len(Xp))
            Xp[gc] = Xp[gc].values[perm]; drops.append(a0 - auc(prb(Xp), B.y.values[te]))
        r[f"drop {gname}"] = float(np.mean(drops))
    rows.append(r)
GI = pd.DataFrame(rows)
from scipy.stats import kendalltau
ranks = GI[[c for c in GI.columns if c.startswith("drop")]].rank(axis=1, ascending=False)
taus = [kendalltau(ranks.iloc[i], ranks.iloc[j])[0] for i in range(len(ranks)) for j in range(i + 1, len(ranks))]
GI.loc[len(GI)] = dict(fold="Kendall tau between folds (mean)", AUC=np.nan, **{c: (np.mean(taus) if c == GI.columns[2] else np.nan) for c in GI.columns[2:]})
OUT["R16_grouped_permutation_by_fold"] = GI

with pd.ExcelWriter("Paper2_revision_analyses.xlsx") as xw:
    for k, v in OUT.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
for k, v in OUT.items():
    v.to_csv(f"{k}.csv", index=False)
json.dump(dict(prevalence=float(prev), n_cross_sections=int(len(B)), n_lesion_cross_sections=int(B.y.sum()), n_lesions=int(len(LES))), open("meta.json", "w"))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for s, c in zip(SETS3, ["#888888", "#1f5f8b", "#d08c2b"]):
    pr, rc, _ = precision_recall_curve(B.y, B[f"pl_{s}"]); ax[0].plot(rc, pr, c=c, label=f"{s} (AUPRC {average_precision_score(B.y, B[f'pl_{s}']):.2f})")
ax[0].axhline(prev, c="k", ls="--", lw=0.8); ax[0].text(0.02, prev + 0.01, f"prevalence {prev:.2f}", fontsize=8)
ax[0].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision–recall, cross-sections", xlim=(0, 1), ylim=(0, 1)); ax[0].legend(fontsize=8, frameon=False)
ax[1].imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax[1].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[1].set_xticks(range(3)); ax[1].set_yticks(range(3)); ax[1].set_xticklabels(["non-calc.", "calcified", "mixed"]); ax[1].set_yticklabels(["non-calc.", "calcified", "mixed"])
ax[1].set(xlabel="Predicted", ylabel="Reference", title=f"Plaque type, lesion level (accuracy {(yt == yp).mean():.2f})")
fig.tight_layout(); fig.savefig("Fig_PR_confusion.png", dpi=200)
print("done")
for k, v in OUT.items():
    print("\n=====", k); print(v.to_string(index=False)[:3000])
