# =====================================================================================================
# PAPER 2 – TABLE 3: confidence intervals for ALL five feature sets   (one Google Colab cell, CPU is enough)
#
# Re-evaluates the PUBLISHED cross-fitted features (MyDrive/rotterdam_plaque_v3/feats) with exactly the paper's
# gradient-boosting settings, for all five feature sets (position, classic+calcium, healthy+calcium, healthy only, all),
# and computes Table 3 with 95% CIs from 2000 patient-level bootstrap samples:
#   lesions detected (rate, CI), lesion-free cross-sections flagged (CI), plaque-type accuracy (CI), cross-section AUC (CI)
# The cut-off is chosen by Youden's index on the other folds (p2_nested_cut), as in the paper.
#
# Needs in Google Drive: paper2_core.py (anywhere in My Drive), rotterdam_plaque_v3/feats/fold*_train_*.csv and
# fold*_test_*.csv (from the Paper 2 runs). No GPU, no images. About 10–20 minutes.
# Output: MyDrive/Paper2_revision/Table3_all_sets_CI.csv + Table3_all_sets_report.txt (+ download)
# The per-cross-section predictions are saved ONLY to your Drive (Rotterdam-derived: do not make them public).
# =====================================================================================================
import os, sys, glob, time
from google.colab import drive
drive.mount("/content/drive")
MY = "/content/drive/MyDrive"
RV = os.path.join(MY, "Paper2_revision"); os.makedirs(RV, exist_ok=True)
hits = sorted(glob.glob(os.path.join(MY, "paper2_core*.py")) + glob.glob(os.path.join(MY, "**", "paper2_core*.py"), recursive=True))
if not hits:
    sys.exit("paper2_core.py not found in Google Drive – upload it and run again.")
G = {"__name__": "paper2_core", "QUICK_TEST": False}
exec(compile(open(hits[0]).read(), hits[0], "exec"), G)
np, pd = G["np"], G["pd"]
P3, SETS = G["P3"], G["SETS"]
from sklearn.ensemble import HistGradientBoostingClassifier
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

V3F = os.path.join(MY, P3["OUT_NAME"], "feats")
ORDER = ["position", "classic+calcium", "healthy+calcium", "healthy only", "all"]
PUBLISHED_AUC = {"position": 0.716, "classic+calcium": 0.753, "healthy+calcium": 0.815, "healthy only": 0.789, "all": 0.823}
PUBLISHED_T3 = {"position": (94, 37.2, 0.378), "classic+calcium": (98, 33.8, 0.523), "healthy+calcium": (106, 28.2, 0.550),
                "healthy only": (105, 34.6, 0.532), "all": (99, 31.3, 0.541)}

# ------------------------------------------------------------------ 1. out-of-fold predictions (same code as the paper)
folds = sorted({int(os.path.basename(p).split("_")[0][4:]) for p in glob.glob(os.path.join(V3F, "fold*_test_*.csv"))})
if not folds:
    sys.exit(f"no published features in {V3F}")
Tall = []
for f in folds:
    trf = sorted(glob.glob(os.path.join(V3F, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(V3F, f"fold{f}_test_*.csv")))
    Ttr = pd.concat([pd.read_csv(p) for p in trf], ignore_index=True)
    Xtr = G["v3_gbm_point_features"](Ttr); ytr = np.clip(Ttr.ptype.values, 0, 3)
    models = {}
    for name in ORDER:
        cols = list(Xtr.columns) if SETS[name] is None else SETS[name]
        models[name] = (cols, HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced",
                                                             random_state=P3["SEED"]).fit(Xtr[cols], ytr))
    for p in tef:
        T = pd.read_csv(p); X = G["v3_gbm_point_features"](T)
        for name, (cols, gc) in models.items():
            pr = gc.predict_proba(X[cols])
            pr = np.column_stack([pr[:, list(gc.classes_).index(c)] if c in gc.classes_ else np.zeros(len(T)) for c in range(4)])
            T[f"pl_{name}"] = 1 - pr[:, 0]
            for c in [1, 2, 3]:
                T[f"p{c}_{name}"] = pr[:, c]
        T["fold"] = f; Tall.append(T)
    log(f"fold {f} done ({len(tef)} test patients)")
B = pd.concat(Tall, ignore_index=True)
B.to_csv(os.path.join(RV, "points_all_five_sets.csv.gz"), index=False)      # private, Drive only
B["y"] = B.lesion > 0

# ------------------------------------------------------------------ 2. Table 3 quantities
rng = np.random.default_rng(2026); NB = 2000
for name in ORDER:
    B[f"det_{name}"], _ = G["p2_nested_cut"](B, f"pl_{name}", B.y)
LES = []
for (v, sg, l), g in B[B.y].groupby(["volume", "segment", "lesion"]):
    r = dict(volume=v, ptype=int(g.ptype.max()))
    for name in ORDER:
        r[f"det_{name}"] = bool(g[f"det_{name}"].any())
        r[f"ok_{name}"] = (1 + int(np.argmax(g[[f"p{c}_{name}" for c in (1, 2, 3)]].sum().values))) == r["ptype"]
    LES.append(r)
LES = pd.DataFrame(LES); FREE = B[~B.y]
vols = np.array(sorted(B.volume.unique()))
gB = {v: d for v, d in B.groupby("volume")}; gL = {v: d for v, d in LES.groupby("volume")}; gF = {v: d for v, d in FREE.groupby("volume")}


def boot(groups, fn):
    vals = []
    for _ in range(NB):
        pk = rng.choice(vols, len(vols))
        d = pd.concat([groups[i] for i in pk if i in groups], ignore_index=True)
        try:
            x = fn(d)
            if np.isfinite(x):
                vals.append(x)
        except Exception:
            pass
    return np.percentile(vals, [2.5, 97.5])


rows, rep = [], []
for name in ORDER:
    auc = G["p2_auc"](B[f"pl_{name}"], B.y)
    auc_ci = boot(gB, lambda d: G["p2_auc"](d[f"pl_{name}"], d.y))
    nd = int(LES[f"det_{name}"].sum()); rate = LES[f"det_{name}"].mean()
    rate_ci = boot(gL, lambda d: d[f"det_{name}"].mean())
    fl = FREE[f"det_{name}"].mean(); fl_ci = boot(gF, lambda d: d[f"det_{name}"].mean())
    acc = LES[f"ok_{name}"].mean(); acc_ci = boot(gL, lambda d: d[f"ok_{name}"].mean())
    rows.append({"feature set": name,
                 "AUC (95% CI)": f"{auc:.3f} ({auc_ci[0]:.3f}–{auc_ci[1]:.3f})",
                 "Lesions detected (of 111) (%; 95% CI)": f"{nd} ({100*rate:.1f}; {100*rate_ci[0]:.1f}–{100*rate_ci[1]:.1f})",
                 "Lesion-free flagged (95% CI)": f"{100*fl:.1f}% ({100*fl_ci[0]:.1f}–{100*fl_ci[1]:.1f})",
                 "Plaque-type accuracy (95% CI)": f"{acc:.3f} ({acc_ci[0]:.3f}–{acc_ci[1]:.3f})"})
    pub = PUBLISHED_T3[name]
    match = (abs(auc - PUBLISHED_AUC[name]) < 0.0015) and nd == pub[0] and abs(100 * fl - pub[1]) < 0.15 and abs(acc - pub[2]) < 0.0015
    rep.append(f"{name:16s} AUC {auc:.3f} (paper {PUBLISHED_AUC[name]:.3f}) | detected {nd} (paper {pub[0]}) | flagged {100*fl:.1f}% "
               f"(paper {pub[1]}%) | type acc {acc:.3f} (paper {pub[2]:.3f}) -> {'MATCHES THE PAPER' if match else 'DIFFERS – check'}")
    log(rep[-1])
R = pd.DataFrame(rows)
R.to_csv(os.path.join(RV, "Table3_all_sets_CI.csv"), index=False)
with open(os.path.join(RV, "Table3_all_sets_report.txt"), "w") as fh:
    fh.write("TABLE 3 – all five feature sets, 95% CIs from 2000 patient-level bootstrap samples\n\n")
    fh.write(R.to_string(index=False) + "\n\nCheck against the published Table 3:\n" + "\n".join(rep) + "\n")
print("\n" + R.to_string(index=False))
print("\n".join(rep))
try:
    from google.colab import files
    files.download(os.path.join(RV, "Table3_all_sets_report.txt")); files.download(os.path.join(RV, "Table3_all_sets_CI.csv"))
except Exception as e:
    print("download skipped:", e)
