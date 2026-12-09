RUN_C1, RUN_C2, RUN_C3 = True, True, True
QUICK = False

import os, sys, glob, json, time, shutil, zipfile, subprocess, importlib.util
for pkg in ["pydicom", "nibabel"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg], check=True)
from google.colab import drive
drive.mount("/content/drive")
MY = "/content/drive/MyDrive"
RV = os.path.join(MY, "Paper2_revision"); os.makedirs(RV, exist_ok=True)
hits = sorted(glob.glob(os.path.join(MY, "paper2_core*.py")) + glob.glob(os.path.join(MY, "**", "paper2_core*.py"), recursive=True))
if not hits:
    sys.exit("paper2_core.py not found in Google Drive – upload it (drive.google.com -> New -> File upload) and run again.")
G = {"__name__": "paper2_core", "QUICK_TEST": False}
exec(compile(open(hits[0]).read(), hits[0], "exec"), G)
np, pd, torch, ndimage, stats = G["np"], G["pd"], G["torch"], G["ndimage"], G["stats"]
P2, P3, CFG, SETS = G["P2"], G["P3"], G["CFG"], G["SETS"]
from sklearn.ensemble import HistGradientBoostingClassifier
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
log("library:", hits[0], "| device:", G["DEV"])
if str(G["DEV"]) == "cpu":
    print("WARNING: no GPU. Runtime -> Change runtime type -> T4 GPU")

OUT1 = os.path.join(MY, CFG["OUT_NAME"]); XS = os.path.join(MY, P2["OUT_NAME"], "xsec"); V3F = os.path.join(MY, P3["OUT_NAME"], "feats")
folds = json.load(open(os.path.join(OUT1, "folds.json")))
names = sorted(n for n in folds if os.path.exists(os.path.join(XS, f"{n}_D_calcium_aware.npz")))
if not names:
    sys.exit(f"no cross-sections in {XS}")
PRE = os.path.join(MY, CFG["OUT_NAME"] + "_preprocessed")


def vendor(n):
    f = os.path.join(PRE, n + ".npz.json")
    try:
        return G["vendor_of"](json.load(open(f))) if os.path.exists(f) else "unknown"
    except Exception:
        return "unknown"


VEND = {n: vendor(n) for n in names}
log(f"{len(names)} patients; vendors {pd.Series(VEND).value_counts().to_dict()}")
NEAR = P2["CTX_CANDIDATES"]["near"]
ITERS, INNER = (200, 100) if QUICK else (P2["ITERS"], P2["INNER_ITERS"])
RAW = {}
for n in names:
    with np.load(os.path.join(XS, f"{n}_D_calcium_aware.npz")) as z:
        RAW[n] = {k: z[k] for k in z.files}


def transform(d0, lum_mode, n):
    d = dict(d0); lum = d0["lum"]
    if lum_mode == "erode":
        lum = ndimage.grey_erosion(lum, size=(1, 3, 3))
    elif lum_mode == "dilate":
        lum = ndimage.grey_dilation(lum, size=(1, 3, 3))
    elif lum_mode == "missing":
        rng = np.random.default_rng(sum(ord(c) for c in n) + 2026); lum = lum.copy(); N = len(lum)
        st, en = G["p2_seg_bounds"](d0["seg"]); target = int(0.05 * N); done = np.zeros(N, bool)
        while done.sum() < target:
            i = int(rng.integers(N)); j = np.arange(i, min(i + 4, en[i] + 1))
            lum[j] = 0; done[j] = True
    d["lum"] = lum
    d["xn"], d["lumen_hu"] = G["p2_norm"](d["hu"], lum); d["ctx"] = G["p2_context_index"](d, NEAR)
    return d


def healthy_mask(d, mode):
    base = G["p2_healthy_mask"](d, NEAR)
    if mode == "strict":
        ok = np.zeros(len(d["seg"]), bool)
        for sid in np.unique(d["seg"]):
            m = d["seg"] == sid; q = d["qca"][m][0]
            if d["les"][m].max() == 0 and d["grade"][m].max() == 0 and (np.isnan(q) or q <= 0):
                ok[m] = True
        return base & ok
    if mode == "mild":
        return base | ((d["les"] > 0) & (d["grade"] <= 1))
    if mode == "all":
        return np.ones(len(d["seg"]), bool)
    return base


VARIANTS = {}
if RUN_C1:
    VARIANTS.update({"C1_erode": ("erode", "usual"), "C1_dilate": ("dilate", "usual"), "C1_missing5": ("missing", "usual")})
if RUN_C2:
    VARIANTS.update({"C2_strict": (None, "strict"), "C2_mild": (None, "mild"), "C2_all": (None, "all")})


def run_variant(tag, lum_mode, hmode):
    VD = os.path.join(RV, tag); FD = os.path.join(VD, "feats"); CK = os.path.join(VD, "ckpt")
    for p in [FD, CK]:
        os.makedirs(p, exist_ok=True)
    Dv = {n: transform(RAW[n], lum_mode, n) for n in names}
    hm = {n: healthy_mask(Dv[n], hmode) for n in names}
    log(f"[{tag}] healthy training cross-sections: {sum(int(h.sum()) for h in hm.values())} of {sum(len(h) for h in hm.values())}"
        f" (lesion cross-sections among them: {sum(int((h & (Dv[n]['les'] > 0)).sum()) for n, h in hm.items())})")

    def stack(nl):
        off = 0; D = {k: [] for k in ["xn", "lum", "healthy", "ctx"]}
        for n in nl:
            d = Dv[n]; D["xn"].append(d["xn"]); D["lum"].append(d["lum"]); D["healthy"].append(hm[n]); D["ctx"].append(d["ctx"] + off); off += len(d["xn"])
        D = {k: np.concatenate(v) for k, v in D.items()}
        if D["healthy"].sum() < 4 * P2["BATCH"]:
            log(f"[{tag}] only {int(D['healthy'].sum())} training centres in this subset -> usual lesion-free mask used for this model")
            D["healthy"] = np.concatenate([G["p2_healthy_mask"](Dv[n], NEAR) for n in nl])
        return D

    def feats(model, n, f, path):
        if os.path.exists(path):
            return
        T, _, _ = G["p2_run_config"](model, Dv[n], NEAR, None, n, f); T.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)

    for f in sorted(set(folds[n] for n in names)):
        tr = [n for n in names if folds[n] != f]; te = [n for n in names if folds[n] == f]
        if QUICK:
            tr, te = tr[:4], te[:2]
        need = [os.path.join(FD, f"fold{f}_test_{n}.csv") for n in te] + [os.path.join(FD, f"fold{f}_train_{n}.csv") for n in tr]
        if all(os.path.exists(p) for p in need):
            continue
        by_v = {}
        for n in tr:
            by_v.setdefault(VEND[n], []).append(n)
        inner = {n: k % 2 for lst in by_v.values() for k, n in enumerate(sorted(lst))}
        for k in [0, 1]:
            grp = [n for n in tr if inner[n] == k]
            if all(os.path.exists(os.path.join(FD, f"fold{f}_train_{n}.csv")) for n in grp):
                continue
            m = G["p2_train"](f, stack([n for n in tr if inner[n] != k]), os.path.join(CK, f"inner_fold{f}_k{k}.pt"), NEAR, INNER)
            for n in grp:
                feats(m, n, f, os.path.join(FD, f"fold{f}_train_{n}.csv"))
            del m
        m = G["p2_train"](f, stack(tr), os.path.join(CK, f"fold{f}.pt"), NEAR, ITERS)
        for n in te:
            feats(m, n, f, os.path.join(FD, f"fold{f}_test_{n}.csv"))
        del m; torch.cuda.empty_cache()
        log(f"[{tag}] fold {f} done")
    return FD


EVAL_SETS = ["classic+calcium", "healthy+calcium", "all"]


def seg_table(T):
    T = T.copy(); T["d_hybrid"] = (T.d_healthy_m + T.d_classic) / 2
    T["sten_hybrid"] = np.clip(1 - T.d_act_m / T.d_hybrid.where(T.d_hybrid > 0), 0, 1) * 100
    rows = []
    for (v, sid), g in T.groupby(["volume", "segment"]):
        s = g.s.values; inner = (s >= P2["END_MM"]) & (s <= s[-1] - P2["END_MM"]); r = dict(volume=v, segment=sid, qca=g.qca.iloc[0])
        for m, ref in [("learned", "d_healthy_m"), ("classic", "d_classic"), ("hybrid", "d_hybrid")]:
            el = inner & (g.d_act_m.values > 0) & (np.nan_to_num(g[ref].values) >= P2["MIN_REF_MM"])
            r[m] = float(np.nanmax(g[f"sten_{m}"].values[el])) if el.any() else 0.0
        rows.append(r)
    return pd.DataFrame(rows).dropna(subset=["qca"])


def evaluate(FD, tag):
    Tall = []
    for f in sorted(set(folds.values())):
        trf = sorted(glob.glob(os.path.join(FD, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(FD, f"fold{f}_test_*.csv")))
        if not trf or not tef:
            continue
        Ttr = pd.concat([pd.read_csv(p) for p in trf], ignore_index=True); Xtr = G["v3_gbm_point_features"](Ttr); ytr = np.clip(Ttr.ptype.values, 0, 3)
        for p in tef:
            T = pd.read_csv(p); X = G["v3_gbm_point_features"](T)
            for name in EVAL_SETS:
                cols = list(Xtr.columns) if SETS[name] is None else SETS[name]
                gc = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr[cols], ytr)
                pr = gc.predict_proba(X[cols]); pr = np.column_stack([pr[:, list(gc.classes_).index(c)] if c in gc.classes_ else np.zeros(len(T)) for c in range(4)])
                T[f"pl_{name}"] = 1 - pr[:, 0]
                for c in [1, 2, 3]:
                    T[f"p{c}_{name}"] = pr[:, c]
            T["fold"] = f; Tall.append(T)
    T = pd.concat(Tall, ignore_index=True); T.to_csv(os.path.join(RV, f"points_{tag}.csv.gz"), index=False)
    r = dict(variant=tag, patients=T.volume.nunique())
    y = T.lesion > 0
    for name in EVAL_SETS:
        r[f"AUC {name}"] = G["p2_auc"](T[f"pl_{name}"], y)
    lo, hi = G["p2_boot_auc_diff"](T, y, "pl_healthy+calcium", "pl_classic+calcium", 1000 if not QUICK else 50)
    r["AUC diff healthy-classic (+cal)"] = r["AUC healthy+calcium"] - r["AUC classic+calcium"]; r["diff 95% CI"] = f"{lo:+.3f} to {hi:+.3f}"
    Tl = T.copy(); Tl["y"] = y
    for name in ["healthy+calcium", "all"]:
        det, _ = G["p2_nested_cut"](Tl, f"pl_{name}", Tl.y); Tl["det"] = det
        les = Tl[Tl.y].groupby(["volume", "segment", "lesion"]).agg(det=("det", "max"))
        r[f"lesions detected ({name})"] = f"{int(les.det.sum())}/{len(les)}"; r[f"lesion-free flagged % ({name})"] = 100 * Tl[~Tl.y].det.mean()
    LES = list(T[y].groupby(["volume", "segment", "lesion"]))
    yt = np.array([int(g.ptype.max()) for _, g in LES]); yp = np.array([1 + int(np.argmax(g[[f"p{c}_all" for c in [1, 2, 3]]].sum().values)) for _, g in LES])
    r["plaque-type accuracy (all)"] = float(np.mean(yt == yp))
    free = (T.lesion == 0) & (T.qca.fillna(0) == 0)
    r["healthy |d_healthy - d_act| mm (lesion-free)"] = float((T.d_healthy_m[free] - T.d_act_m[free]).abs().mean())
    S = seg_table(T); groups = {"all": S.qca >= 0, "QCA 0": S.qca == 0, "QCA>0": S.qca > 0, "QCA>=50": S.qca >= 50}
    for m in ["learned", "classic", "hybrid"]:
        for gname, gm in groups.items():
            r[f"MAE {m} {gname}"] = float(np.abs(S[m][gm] - S.qca[gm]).mean())
        pos = S.qca >= 50; p = S[m] >= 50
        r[f">=50% sens {m}"] = float((p & pos).sum() / max(pos.sum(), 1)); r[f">=50% spec {m}"] = float((~p & ~pos).sum() / max((~pos).sum(), 1))
    return r


rows = []
if VARIANTS:
    if glob.glob(os.path.join(V3F, "fold*_test_*.csv")):
        log("baseline: re-evaluating the published features ...")
        rows.append(evaluate(V3F, "baseline (published)"))
    else:
        log(f"baseline skipped: no published features in {V3F}")
    for tag, (lm, hmode) in VARIANTS.items():
        log(f"=== {tag}")
        FD = run_variant(tag, lm, hmode)
        rows.append(evaluate(FD, tag))
        pd.DataFrame(rows).to_csv(os.path.join(RV, "C1_C2_summary.csv"), index=False)
    R = pd.DataFrame(rows).set_index("variant").T
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    rep = "C1 / C2 SUMMARY (rows = measures, columns = variants)\n" + R.to_string()
    open(os.path.join(RV, "C1_C2_report.txt"), "w").write(rep); print(rep)

if RUN_C3:
    c6 = sorted(glob.glob(os.path.join(MY, "**", "06_plaque_boundary_refinement*.py"), recursive=True))
    c7 = sorted(glob.glob(os.path.join(MY, "**", "07_plaque_boundary_models_v2*.py"), recursive=True))
    if not c6 or not c7:
        log("C3 skipped: upload 06_plaque_boundary_refinement.py and 07_plaque_boundary_models_v2.py to My Drive")
    else:
        src6, src7 = open(c6[0]).read(), open(c7[0]).read()
        for s in [0, 1, 2]:
            for src, mainf, old_out, key in [(src6, "main_boundary()", 'BR = dict(OUT_NAME="rotterdam_plaque_boundary",', "BR"),
                                             (src7, "main_v2()", 'B2 = dict(OUT_NAME="rotterdam_plaque_boundary_v2", PREV_NAME="rotterdam_plaque_boundary",', "B2")]:
                out_name = ("rotterdam_plaque_boundary" if key == "BR" else "rotterdam_plaque_boundary_v2") + f"_seed{s}"
                if os.path.exists(os.path.join(MY, out_name, "tables", "summary.csv")):
                    continue
                new_out = (f'BR = dict(OUT_NAME="{out_name}",' if key == "BR" else
                           f'B2 = dict(OUT_NAME="{out_name}", PREV_NAME="rotterdam_plaque_boundary_seed{s}",')
                code = src.replace(old_out, new_out)
                code = code.replace("SEEDS=[0, 1, 2]", f"SEEDS=[{s}]")
                code = code[:code.rstrip().rfind(mainf)]
                assert code.count(new_out) == 1 and f"SEEDS=[{s}]" in code, "C3: could not patch the boundary code"
                log(f"C3: {key} seed {s} ...")
                NS = {"__name__": "boundary_seed"}
                exec(compile(code, f"{key}_seed{s}", "exec"), NS)
                NS[mainf[:-2]]()
        rows3 = []
        for s in [0, 1, 2]:
            f = os.path.join(MY, f"rotterdam_plaque_boundary_v2_seed{s}", "tables", "summary.csv")
            if os.path.exists(f):
                for keep in ["M2", "M5"]:
                    t = pd.read_csv(f); t = t[t.model.str.startswith(keep)]
                    for _, r in t.iterrows():
                        rows3.append(dict(seed=s, model=keep, lesions_detected=r["lesions detected"], lesion_dice=r["lesion Dice 1D (95 % CI)"],
                                          start_mm=r["|start| mm"], end_mm=r["|end| mm"], false_length_100mm=r["false length / 100 mm"],
                                          cross_section_AUC=r["cross-section AUC"], type_accuracy=r["type accuracy"]))
        if rows3:
            S3 = pd.DataFrame(rows3); S3.to_csv(os.path.join(RV, "C3_seed_variance.csv"), index=False)
            S3["dice"] = S3.lesion_dice.astype(str).str.split(" ").str[0].astype(float)
            S3["detected"] = S3.lesions_detected.astype(str).str.split("/").str[0].astype(float)
            agg = S3.groupby("model")[["dice", "detected", "cross_section_AUC", "type_accuracy", "false_length_100mm"]].agg(["mean", "std"])
            rep3 = "C3 SEED VARIANCE (single-seed runs)\n" + S3.drop(columns=["dice", "detected"]).to_string(index=False) + "\n\nmean and SD over seeds\n" + agg.round(3).to_string()
            open(os.path.join(RV, "C3_report.txt"), "w").write(rep3); print(rep3)

zp = "/content/Paper2_revision_results.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(RV, "*")):
        if os.path.isfile(f):
            z.write(f, os.path.basename(f))
log("DONE. Results in", RV, "| zip:", zp)
try:
    from google.colab import files
    files.download(zp)
except Exception as e:
    log("automatic download did not start – download the folder Paper2_revision from Google Drive")
