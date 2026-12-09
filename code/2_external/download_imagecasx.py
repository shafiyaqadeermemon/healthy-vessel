N_CASES = 20
KAGGLE_DATASET = "xiaoweixumedicalai/imagecas"
ZENODO_RECORD = "21887809"
DOWNLOAD_LABELS = True

import os, sys, re, json, glob, shutil, zipfile, subprocess, importlib.util
from google.colab import drive
drive.mount("/content/drive")
MY = "/content/drive/MyDrive"; ROOT = os.path.join(MY, "ImageCAS_X")
VOL, SEG, FL = (os.path.join(ROOT, d) for d in ["volumes", "segmentations", "filelist"])
TMP = "/content/icx_tmp"
for d in [VOL, SEG, FL, TMP]:
    os.makedirs(d, exist_ok=True)
for pkg in ["kaggle", "nibabel", "requests"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg], check=True)
import nibabel as nib, requests


def say(*a):
    print(*a, flush=True)


def read_ids(name):
    for p in [os.path.join(FL, name), os.path.join(ROOT, name)] + glob.glob(os.path.join(MY, "**", name), recursive=True):
        if os.path.exists(p):
            return [l.strip() for l in open(p) if l.strip()]
    return None

test = read_ids("test.txt")
if test is None:
    sys.exit("test.txt not found: put it into MyDrive/ImageCAS_X/filelist/")
excl = set(read_ids("exclude.txt") or [])
if not os.path.exists(os.path.join(FL, "test.txt")):
    open(os.path.join(FL, "test.txt"), "w").write("\n".join(test))
WANT = sorted([i for i in test if i not in excl], key=int)[:N_CASES]
say(f"{len(WANT)} test scans wanted: {', '.join(WANT)}")


def vol_ok(i):
    return os.path.exists(os.path.join(VOL, f"{i}.img.nii.gz"))


def seg_ok(i):
    return os.path.exists(os.path.join(SEG, f"{i}.coronary.nii.gz"))


def id_of(name, kind):
    b = os.path.basename(name)
    m = re.match(r"^(\d+)\.(img|label|coronary)\.nii(\.gz)?$", b)
    return m.group(1) if m and m.group(2) == kind else None


def extract_members(zpath, kind, dest, suffix):
    got = []
    with zipfile.ZipFile(zpath) as z:
        for mem in z.namelist():
            i = id_of(mem, kind)
            if i in WANT and not os.path.exists(os.path.join(dest, f"{i}{suffix}")):
                tmp = os.path.join(TMP, os.path.basename(mem));
                with z.open(mem) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 24)
                if not tmp.endswith(".gz"):
                    im = nib.load(tmp); nib.save(im, tmp + ".gz"); os.remove(tmp); tmp = tmp + ".gz"
                shutil.move(tmp, os.path.join(dest, f"{i}{suffix}")); got.append(i)
    return got


todo = [i for i in WANT if not vol_ok(i)]
if todo:
    key = None
    for p in [os.path.join(MY, "kaggle.json")] + glob.glob(os.path.join(MY, "**", "kaggle.json"), recursive=True):
        if os.path.exists(p):
            key = p; break
    if key is None:
        sys.exit("kaggle.json not found in MyDrive (see the instructions at the top)")
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    shutil.copy(key, os.path.expanduser("~/.kaggle/kaggle.json")); os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    files, token = [], None
    while True:
        try:
            res = api.dataset_list_files(KAGGLE_DATASET, page_token=token, page_size=200)
        except TypeError:
            res = api.dataset_list_files(KAGGLE_DATASET)
        files += [str(getattr(f, "name", f)) for f in getattr(res, "files", [])]
        token = getattr(res, "next_page_token", None) or getattr(res, "nextPageToken", None)
        if not token:
            break
    say(f"Kaggle dataset: {len(files)} files, e.g. {files[:6]}")
    single = {id_of(f, "img"): f for f in files if id_of(f, "img")}
    archives = [f for f in files if f.lower().endswith((".zip", ".rar", ".7z", ".tar", ".tar.gz", ".tgz", ".change2zip"))]
    if single:
        for i in todo:
            if i not in single:
                say(f"  scan {i}: not in the Kaggle file list"); continue
            say(f"  downloading CT {i} ...")
            api.dataset_download_file(KAGGLE_DATASET, single[i], path=TMP, force=True, quiet=True)
            b = os.path.basename(single[i]); cand = [os.path.join(TMP, b), os.path.join(TMP, b + ".zip")]
            if os.path.exists(cand[1]):
                extract_members(cand[1], "img", VOL, ".img.nii.gz"); os.remove(cand[1])
            elif os.path.exists(cand[0]):
                shutil.move(cand[0], os.path.join(VOL, f"{i}.img.nii.gz"))
    elif archives:
        def rng_of(name):
            m = re.search(r"(\d+)\s*[-_~]\s*(\d+)", os.path.basename(name))
            return (int(m.group(1)), int(m.group(2))) if m else None
        need = []
        for a in archives:
            r = rng_of(a)
            if r is None or any(r[0] <= int(i) <= r[1] for i in todo):
                need.append(a)
        say(f"CT is stored in {len(archives)} archive parts; downloading {len(need)}: {need}")
        for a in need:
            if not [i for i in WANT if not vol_ok(i)]:
                break
            say(f"  downloading {a} (large, please wait) ...")
            api.dataset_download_file(KAGGLE_DATASET, a, path=TMP, force=True, quiet=False)
            b = os.path.join(TMP, os.path.basename(a))
            zp = b if zipfile.is_zipfile(b) else (b + ".zip" if os.path.exists(b + ".zip") else b)
            if os.path.exists(zp) and zipfile.is_zipfile(zp):
                got = extract_members(zp, "img", VOL, ".img.nii.gz")
                with zipfile.ZipFile(zp) as z:
                    inner = [m for m in z.namelist() if m.lower().endswith(".zip")]
                    for m in inner:
                        z.extract(m, TMP); got += extract_members(os.path.join(TMP, m), "img", VOL, ".img.nii.gz"); os.remove(os.path.join(TMP, m))
                say(f"    extracted CT of {len(got)} scans")
            else:
                say(f"    {a}: not a zip file - please send a screenshot of the file list above")
            for p in [b, b + ".zip"]:
                if os.path.exists(p):
                    os.remove(p)
    else:
        say("Unknown Kaggle layout. Full file list:"); [say("   ", f) for f in files[:300]]
        sys.exit("Please send a screenshot of this list.")

if DOWNLOAD_LABELS and [i for i in WANT if not seg_ok(i)]:
    rec = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=60).json()
    zf = [(f["key"], f["links"]["self"], f.get("size", 0)) for f in rec.get("files", [])]
    say("Zenodo files:"); [say(f"   {k}  ({s / 1e9:.2f} GB)") for k, _, s in zf]
    pick = [x for x in zf if re.search(r"label|segment|mask|coronary|annot|gt", x[0], re.I) and not re.search(r"weight|model|checkpoint|mesh|surface|centerline", x[0], re.I)]
    if not pick:
        pick = [x for x in zf if x[0].lower().endswith(".zip") and not re.search(r"weight|model|checkpoint", x[0], re.I)]
    if not pick:
        sys.exit("Could not tell which Zenodo file holds the labels - please send a screenshot of the list above.")
    for k, url, size in pick:
        if not [i for i in WANT if not seg_ok(i)]:
            break
        dst = os.path.join(TMP, k); say(f"  downloading {k} ({size / 1e9:.2f} GB) ...")
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dst, "wb") as out:
                for ch in r.iter_content(1 << 24):
                    out.write(ch)
        if zipfile.is_zipfile(dst):
            got = extract_members(dst, "coronary", SEG, ".coronary.nii.gz"); say(f"    extracted labels of {len(got)} scans")
            with zipfile.ZipFile(dst) as z:
                for m in z.namelist():
                    b = os.path.basename(m)
                    if b in ("test.txt", "train.txt", "val.txt", "exclude.txt") and not os.path.exists(os.path.join(FL, b)):
                        with z.open(m) as s_, open(os.path.join(FL, b), "wb") as o_:
                            shutil.copyfileobj(s_, o_)
                    if b == "Descriptors.xlsx" and not os.path.exists(os.path.join(ROOT, b)):
                        with z.open(m) as s_, open(os.path.join(ROOT, b), "wb") as o_:
                            shutil.copyfileobj(s_, o_)
        os.remove(dst)

say("\nCHECK")
ok = 0
for i in WANT:
    v, s = os.path.join(VOL, f"{i}.img.nii.gz"), os.path.join(SEG, f"{i}.coronary.nii.gz")
    msg = f"  {i:>4}: "
    if os.path.exists(v):
        im = nib.load(v); msg += f"CT {im.shape} {tuple(round(float(z), 3) for z in im.header.get_zooms()[:3])} mm"
    else:
        msg += "CT missing"
    msg += " | label " + ("ok" if os.path.exists(s) else "missing")
    ok += os.path.exists(v) and os.path.exists(s); say(msg)
say(f"\n{ok}/{len(WANT)} scans complete in {ROOT}")
shutil.rmtree(TMP, ignore_errors=True)
if ok:
    say("Next: run the external-validation code (External_Validation_ImageCASX). Set its MAX_CASES to", ok, "or leave 60.")
