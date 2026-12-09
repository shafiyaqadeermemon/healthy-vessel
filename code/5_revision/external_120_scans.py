N_PER_GROUP = 50
SEED = 20261205
ORIGINAL_20 = ["3", "9", "14", "30", "41", "42", "43", "45", "52", "63", "69", "80", "85", "87", "88", "95", "100", "102", "103", "109"]

import os, sys, glob, json, time, subprocess, importlib.util
for pkg in ["pydicom", "nibabel", "openpyxl", "scikit-image"]:
    if importlib.util.find_spec(pkg if pkg != "scikit-image" else "skimage") is None:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg], check=True)
from google.colab import drive
drive.mount("/content/drive")
MY = "/content/drive/MyDrive"; ICX = os.path.join(MY, "ImageCAS_X"); RV = os.path.join(MY, "Paper2_revision")
os.makedirs(RV, exist_ok=True); os.makedirs(os.path.join(ICX, "filelist"), exist_ok=True)
hits = sorted(glob.glob(os.path.join(MY, "paper2_core*.py")) + glob.glob(os.path.join(MY, "**", "paper2_core*.py"), recursive=True))
if not hits:
    sys.exit("paper2_core.py not found in Google Drive")
src = open(hits[0]).read()
assert 'EXT2 = dict(ICX_DIR="ImageCAS_X", OUT_NAME="rotterdam_plaque_external",' in src and src.count('"paper2_external_100.txt"') == 2
src = src.replace('EXT2 = dict(ICX_DIR="ImageCAS_X", OUT_NAME="rotterdam_plaque_external",', 'EXT2 = dict(ICX_DIR="ImageCAS_X", OUT_NAME="rotterdam_plaque_external_rev100",')
src = src.replace('"paper2_external_100.txt"', '"paper2_revision_100.txt"')
G = {"__name__": "paper2_core", "QUICK_TEST": False}
exec(compile(src, hits[0], "exec"), G)
np, pd = G["np"], G["pd"]

LIST = os.path.join(ICX, "filelist", "paper2_revision_100.txt")
if not os.path.exists(LIST):
    dp = os.path.join(ICX, "Descriptors.xlsx")
    desc = pd.read_excel(dp) if os.path.exists(dp) else pd.read_csv(os.path.join(ICX, "Descriptors.csv"))
    idc = [c for c in desc.columns if "scan" in str(c).lower() or str(c).lower() in ("id", "case")][0]
    dc = [c for c in desc.columns if "disease" in str(c).lower()][0]
    lab = {}
    for a, b in zip(desc[idc], desc[dc]):
        if pd.notna(a) and pd.notna(b) and str(b).strip().lower() in ("yes", "no", "1", "0", "true", "false"):
            lab[str(int(a))] = str(b).strip().lower() in ("yes", "1", "true")
    have = [i for i in lab if os.path.exists(os.path.join(ICX, "volumes", f"{i}.img.nii.gz")) and os.path.exists(os.path.join(ICX, "segmentations", f"{i}.coronary.nii.gz"))]
    pool = [i for i in have if i not in set(ORIGINAL_20)]
    yes, no = sorted([i for i in pool if lab[i]], key=int), sorted([i for i in pool if not lab[i]], key=int)
    if len(yes) < N_PER_GROUP or len(no) < N_PER_GROUP:
        sys.exit(f"not enough scans: {len(yes)} with and {len(no)} without disease available")
    rng = np.random.default_rng(SEED)
    pick = sorted(list(rng.choice(yes, N_PER_GROUP, replace=False)) + list(rng.choice(no, N_PER_GROUP, replace=False)), key=int)
    open(LIST, "w").write("\n".join(pick) + "\n")
    open(os.path.join(RV, "external_100_prespecification.txt"), "w").write(
        f"Written {time.strftime('%Y-%m-%d %H:%M')} before the external run.\n"
        f"Pool: {len(have)} downloaded ImageCAS-X scans with a disease label; the 20 scans of the original external test excluded "
        f"-> {len(yes)} with and {len(no)} without disease.\nRandom sample (numpy default_rng, seed {SEED}): {N_PER_GROUP} + {N_PER_GROUP} scans.\n"
        "Models and settings unchanged from the paper (no re-training, no tuning). Endpoints: E1 scan-level disease AUC "
        "(p95 of the lesion probability; healthy+calcium vs classic+calcium), E2 branch stenosis learned vs classic in scans "
        "without / with disease, E3 healthy-lumen Dice. Reported for the 100 new scans and for all 120 scans.\n"
        f"Scans: {', '.join(pick)}\n")
    print(open(os.path.join(RV, "external_100_prespecification.txt")).read())
else:
    print("using the fixed list", LIST)

G["main_external2"]()

from scipy.stats import wilcoxon
R = []
for folder in ["rotterdam_plaque_external", "rotterdam_plaque_external_rev100"]:
    for f in glob.glob(os.path.join(MY, folder, "cases", "*.json")):
        r = json.load(open(f))
        if "error" not in r and (folder.endswith("rev100") or r["id"] in ORIGINAL_20):
            r["set"] = "new 100" if folder.endswith("rev100") else "original 20"; R.append(r)
S = pd.DataFrame([{k: v for k, v in r.items() if k != "branches"} for r in R]).drop_duplicates("id")
B = pd.concat([pd.DataFrame(r["branches"]).assign(id=r["id"], disease=r["disease"]) for r in R], ignore_index=True).drop_duplicates()
rep = [f"PAPER 2 – EXTERNAL TEST, ALL SCANS   ({time.strftime('%Y-%m-%d %H:%M')})"]
rng = np.random.default_rng(0)
for lab, sub in [("new 100", S[S.set == "new 100"]), ("original 20", S[S.set == "original 20"]), ("all 120", S)]:
    y = sub.disease.values.astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        continue
    rep.append(f"\n{lab}: {len(sub)} scans ({int(y.sum())} with disease, {int((~y).sum())} without)")
    for name in G["EXT_SETS"]:
        a = G["p2_auc"](sub[f"p95_{name}"], y); ci, _ = G["boot_ci"](y, sub[f"p95_{name}"], 2000, rng)
        rep.append(f"   E1 {name:20s} AUC {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f})")
    d = G["p2_auc"](sub["p95_healthy+calcium"], y) - G["p2_auc"](sub["p95_classic+calcium"], y)
    ci, vals = G["boot_ci"](y, sub["p95_healthy+calcium"], 2000, rng, other=sub["p95_classic+calcium"])
    rep.append(f"   E1 healthy+calcium - classic+calcium {d:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f}), bootstrap p = {min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean())):.3f}")
    Bs = B[B.id.isin(sub.id)]
    for dl, bb in [("without disease", Bs[~Bs.disease]), ("with disease", Bs[Bs.disease])]:
        ok = bb.dropna(subset=["sten_learned", "sten_classic"])
        if len(ok) >= 5:
            rep.append(f"   E2 {dl:16s} {len(ok)} branches: learned mean {ok.sten_learned.mean():.1f}, classic {ok.sten_classic.mean():.1f}; "
                       f">= 50 %: learned {(ok.sten_learned >= 50).mean():.1%}, classic {(ok.sten_classic >= 50).mean():.1%}; "
                       f"Wilcoxon p = {wilcoxon(ok.sten_learned, ok.sten_classic).pvalue:.2g}")
    rep.append(f"   E3 healthy-lumen Dice: without disease {sub[~sub.disease.astype(bool)].healthy_dice.mean():.3f}, with disease {sub[sub.disease.astype(bool)].healthy_dice.mean():.3f}")
txt = "\n".join(rep); print(txt)
open(os.path.join(RV, "external_all_report.txt"), "w").write(txt)
S.to_csv(os.path.join(RV, "external_all_per_scan.csv"), index=False); B.to_csv(os.path.join(RV, "external_all_per_branch.csv"), index=False)
import zipfile
zp = "/content/Paper2_external_results.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["external_all_report.txt", "external_all_per_scan.csv", "external_all_per_branch.csv", "external_100_prespecification.txt"]:
        if os.path.exists(os.path.join(RV, f)):
            z.write(os.path.join(RV, f), f)
    rp = os.path.join(MY, "rotterdam_plaque_external_rev100", "report.txt")
    if os.path.exists(rp):
        z.write(rp, "report_new100.txt")
print("DONE. zip:", zp, "| also in", RV)
try:
    from google.colab import files
    files.download(zp)
except Exception:
    print("automatic download did not start – download the folder Paper2_revision from Google Drive")
