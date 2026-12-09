RUN_STEPS = []
QUICK_TEST = False

CFG = dict(
    ZIP_NAME="rotterdam centreline.zip",
    OUT_NAME="rotterdam_stenosis",
    TARGET_MM=0.4,
    STRATEGIES=["D_calcium_aware"],
    CAL_MM=3.5,
    CAL_MIN_HU=450,
    CAL_FACTOR=1.5,
    N_FOLDS=3,
    PATCH=96, BASE=16, BATCH=2, ITERS=4000, LR=1e-3, WORKERS=2, INFER_BATCH=4,
    CORE_MM=0.6,
    CORE_MIN_HU=150,
    PSEUDO_MM=3.0,
    BG_DIST_MM=6.0,
    RING_MM=1.5,
    W_PSEUDO=0.5,
    THR=0.5,
    MIN_CC_MM3=5.0,
    MIN_REF_MM=1.5,
    SIG_QCA=50.0,
    CTA_SIG_GRADE=2,
    QCA_ZERO_IS_NORMAL=True,
    SAVE_PREPROCESSED_TO_DRIVE=True,
    CKPT_EVERY=250,
    SEED=0,
)
if QUICK_TEST:
    CFG.update(ITERS=1500, FOLDS_TO_RUN=[0])

import os, sys, glob, re, json, time, subprocess, importlib.util, zipfile, shutil
for _pkg in ["pydicom", "pandas", "matplotlib", "scipy"]:
    if importlib.util.find_spec(_pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", _pkg], check=True)
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage, stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath

AHA = {1: "RCA prox", 2: "RCA mid", 3: "RCA dist", 4: "R-PDA", 5: "LM", 6: "LAD prox", 7: "LAD mid", 8: "LAD dist",
       9: "D1", 10: "D2", 11: "LCX prox", 12: "OM1", 13: "LCX mid", 14: "OM2", 15: "LCX dist", 16: "L-PDA",
       17: "Ramus / R-PLB"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_npz(path, **arrays):
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def vendor_of(meta):
    txt = (meta.get("manufacturer", "") + " " + meta.get("model", "")).upper()
    for key, v in [("PHILIPS", "PHILIPS"), ("BRILLIANCE", "PHILIPS"), ("SIEMENS", "SIEMENS"), ("DEFINITION", "SIEMENS"),
                   ("SOMATOM", "SIEMENS"), ("TOSHIBA", "TOSHIBA"), ("CANON", "TOSHIBA"), ("AQUILION", "TOSHIBA"),
                   ("GE ", "GE"), ("LIGHTSPEED", "GE"), ("REVOLUTION", "GE")]:
        if key in txt + " ":
            return v
    return txt.split()[0] if txt.split() else "UNKNOWN"


def npz_ok(path):
    try:
        with np.load(path) as z:
            return len(z.files) > 0
    except Exception:
        return False


def jdump(o, p):
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(o, f, indent=1)
    os.replace(tmp, p)


def find_root(path):
    if os.path.isdir(os.path.join(path, "DICOM")):
        return path
    sub = [d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(os.path.join(d, "DICOM"))]
    return sub[0] if sub else path


def read_ct(root):
    files = glob.glob(os.path.join(root, "DICOM", "*.dcm")) or glob.glob(os.path.join(root, "DICOM", "*"))
    dss = [pydicom.dcmread(f) for f in files]
    dss = [d for d in dss if hasattr(d, "ImagePositionPatient")]
    dss.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    h0 = dss[0]
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
                    + float(getattr(d, "RescaleIntercept", 0)) for d in dss])
    zs = np.array([float(d.ImagePositionPatient[2]) for d in dss])
    ps = [float(v) for v in h0.PixelSpacing]
    origin = np.array([float(v) for v in h0.ImagePositionPatient])
    spacing = np.array([ps[1], ps[0], float(np.median(np.diff(zs)))])
    meta = dict(manufacturer=str(getattr(h0, "Manufacturer", "")).strip(),
                model=str(getattr(h0, "ManufacturerModelName", "")).strip(),
                age=str(getattr(h0, "PatientAge", "")), sex=str(getattr(h0, "PatientSex", "")))
    return np.clip(vol, -1024, 3071), origin, spacing, meta


def read_vtk_lines(path):
    tok = open(path).read().split()
    n = int(tok[tok.index("POINTS") + 1]); i0 = tok.index("POINTS") + 3
    pts = np.array(tok[i0:i0 + 3 * n], float).reshape(-1, 3)
    j = tok.index("LINES"); nl = int(tok[j + 1]); k = j + 3; lines = []
    for _ in range(nl):
        m = int(tok[k]); lines.append(pts[np.array(tok[k + 1:k + 1 + m], int)]); k += m + 1
    return lines


def read_annotations(root):
    segs = {}
    for d in sorted(glob.glob(os.path.join(root, "seg_*"))):
        sid = int(re.findall(r"\d+", os.path.basename(d))[0])
        rc = os.path.join(d, "reference_CTA.txt")
        cl = np.loadtxt(rc, ndmin=2) if os.path.exists(rc) and os.path.getsize(rc) else None
        if cl is not None and len(cl) < 2:
            cl = None
        obs = [read_vtk_lines(v) for v in sorted(glob.glob(os.path.join(d, "lumenSegmentation_obs*.vtk")))]
        segs[sid] = dict(cl=cl, obs=[o for o in obs if o])
    qca = {}
    qf = os.path.join(root, "reference_QCA.txt")
    if os.path.exists(qf):
        for tok in re.findall(r"seg_?(\d+)\s+(-?[\d.]+)", open(qf).read()):
            qca[int(tok[0])] = float(tok[1])
    return segs, qca


def resample_polyline(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < step:
        return P[:1].copy(), np.zeros(1), np.zeros(1, int)
    s = np.arange(0, d[-1] + 1e-9, step)
    Q = np.stack([np.interp(s, d, P[:, k]) for k in range(3)], 1)
    near = np.clip(np.searchsorted(d, s), 0, len(P) - 1)
    return Q, s, near


def contour_sections(seg):
    obs = seg["obs"]
    if not obs:
        return []
    base_i = int(np.argmax([len(o) for o in obs]))
    cents = [np.array([ln.mean(0) for ln in o]) for o in obs]
    out = []
    for ln in obs[base_i]:
        c0 = ln.mean(0); group = []
        for o, cs in zip(obs, cents):
            j = int(np.argmin(np.linalg.norm(cs - c0, axis=1)))
            group.append(o[j] if np.linalg.norm(cs[j] - c0) < 2.0 else None)
        P = np.vstack([g for g in group if g is not None]); c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        n = vt[2] / np.linalg.norm(vt[2]); e1 = vt[0] / np.linalg.norm(vt[0]); e2 = np.cross(n, e1)
        polys = [None if g is None else np.c_[(g - c) @ e1, (g - c) @ e2] for g in group]
        out.append(dict(c=c, n=n, e1=e1, e2=e2, polys=polys, n_obs=len(obs)))
    return out


def preprocess(vol_dir, cache_dir, drive_cache):
    name = os.path.basename(vol_dir.rstrip("/"))
    out = os.path.join(cache_dir, name); os.makedirs(out, exist_ok=True)
    mfile = os.path.join(out, "meta.json")
    if os.path.exists(mfile):
        return json.load(open(mfile))
    dz = os.path.join(drive_cache, name + ".npz")
    if os.path.exists(dz) and os.path.exists(dz + ".json"):
        try:
            with np.load(dz) as z:
                for k in z.files:
                    np.save(os.path.join(out, k + ".npy"), z[k])
            shutil.copy(dz + ".json", mfile)
            log(f"{name}: restored pre-processed data from Drive")
            return json.load(open(mfile))
        except Exception as e:
            log(f"{name}: Drive copy unreadable ({e}), pre-processing again")
    t0 = time.time(); root = find_root(vol_dir); t = CFG["TARGET_MM"]
    hu, origin, sp, meta = read_ct(root)
    sp_zyx = sp[::-1]
    shape = tuple(int(v) for v in np.floor((np.array(hu.shape) - 1) * sp_zyx / t) + 1)
    ct = ndimage.affine_transform(hu, t / sp_zyx, output_shape=shape, order=1, mode="nearest")
    del hu
    ct = np.round(ct).astype(np.int16)
    segs, qca = read_annotations(root)
    w2i = lambda P: ((np.asarray(P, float) - origin) / t)[..., ::-1]

    pts, sidv = [], []
    for sid, s in sorted(segs.items()):
        if s["cl"] is None:
            continue
        P, _, _ = resample_polyline(s["cl"][:, :3], 0.2)
        pts.append(P); sidv.append(np.full(len(P), sid))
    pts = np.concatenate(pts); sidv = np.concatenate(sidv)
    I = w2i(pts)
    margin = 10.0 / t
    lo = np.maximum(np.floor(I.min(0) - margin).astype(int), 0)
    hi = np.minimum(np.ceil(I.max(0) + margin).astype(int) + 1, np.array(shape))
    sub = ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    Ir = np.clip(np.round(I).astype(int) - lo, 0, np.array(sub.shape) - 1)
    hu_pt = sub[tuple(Ir.T)]
    L = np.empty_like(hu_pt)
    for sid in np.unique(sidv):
        m = sidv == sid
        L[m] = ndimage.median_filter(hu_pt[m], size=25, mode="nearest")
    thr_lo = np.maximum(150.0, 0.55 * L)
    thr_hi = 1.6 * L + 150.0
    core_ok = hu_pt >= CFG["CORE_MIN_HU"]

    seed = np.zeros(sub.shape, np.int32); seed[tuple(Ir.T)] = np.arange(len(pts)) + 1
    dist, inds = ndimage.distance_transform_edt(seed == 0, sampling=t, return_indices=True)
    nearest = seed[tuple(inds)] - 1
    del inds
    dist = dist.astype(np.float32)
    within = dist <= CFG["PSEUDO_MM"]
    core = (dist <= CFG["CORE_MM"]) & core_ok[nearest]
    pf = within & core_ok[nearest] & (sub >= thr_lo[nearest]) & (sub <= thr_hi[nearest])
    cc, _ = ndimage.label(pf | core)
    keep = np.unique(cc[core]); keep = keep[keep > 0]
    pf = np.isin(cc, keep) & within
    del cc
    pb = within & ~pf & (dist > CFG["CORE_MM"])
    del nearest

    cfg_, cbg = np.zeros(sub.shape, bool), np.zeros(sub.shape, bool)
    n_sec = 0
    for sid, s in segs.items():
        for sec in contour_sections(s):
            R = max(np.abs(p).max() for p in sec["polys"] if p is not None) + CFG["RING_MM"]
            a = np.floor(w2i(sec["c"] - R - t)).astype(int) - lo
            b = np.ceil(w2i(sec["c"] + R + t)).astype(int) - lo + 1
            a, b = np.minimum(a, b), np.maximum(a, b)
            a = np.clip(a, 0, sub.shape); b = np.clip(b, 0, sub.shape)
            if np.any(b - a <= 0):
                continue
            K, Rr, C = np.mgrid[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
            W = origin + np.stack([C + lo[2], Rr + lo[1], K + lo[0]], -1) * t
            V = W - sec["c"]
            m = (np.abs(V @ sec["n"]) <= 0.6 * t)
            u, v = V @ sec["e1"], V @ sec["e2"]
            m &= (np.abs(u) <= R) & (np.abs(v) <= R)
            uv = np.c_[u[m], v[m]]
            votes = np.zeros(len(uv), int)
            for p in sec["polys"]:
                if p is not None:
                    votes += MPath(p).contains_points(uv)
            idx = (K[m], Rr[m], C[m])
            fgm = votes * 2 > sec["n_obs"]
            cfg_[idx[0][fgm], idx[1][fgm], idx[2][fgm]] = True
            bgm = votes == 0
            cbg[idx[0][bgm], idx[1][bgm], idx[2][bgm]] = True
            n_sec += 1
    cbg &= ~cfg_

    labs = {}
    Lb = np.zeros(sub.shape, np.uint8); Lb[dist > CFG["BG_DIST_MM"]] = 1; Lb[core] = 2; Lb[cbg] = 1; Lb[cfg_] = 2
    free = Lb == 0; Lb[free & pb] = 3; Lb[free & pf] = 4
    for key, arr in [("lumen", Lb)]:
        full = np.ones(shape, np.uint8)
        full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = arr
        labs[key] = full
    centres = np.round(I[core_ok][::5]).astype(np.int32)

    arrays = dict(ct=ct, dist=dist.astype(np.float16), centres=centres, **{"lab_" + k: v for k, v in labs.items()})
    for k, v in arrays.items():
        np.save(os.path.join(out, k + ".tmp.npy"), v); os.replace(os.path.join(out, k + ".tmp.npy"), os.path.join(out, k + ".npy"))
    meta.update(name=name, root=root, origin=origin.tolist(), spacing_orig=sp.tolist(), t=t, shape=list(shape),
                lo=lo.tolist(), hi=hi.tolist(), n_sections=n_sec,
                label_counts={k: np.bincount(v.ravel(), minlength=5).tolist() for k, v in labs.items()})
    jdump(meta, mfile)
    if CFG["SAVE_PREPROCESSED_TO_DRIVE"]:
        os.makedirs(drive_cache, exist_ok=True)
        save_npz(dz, **arrays); shutil.copy(mfile, dz + ".json.part"); os.replace(dz + ".json.part", dz + ".json")
    log(f"{name}: {vendor_of(meta)} {shape} voxels, {n_sec} contour sections, "
        f"core {int(core.sum())} vox, pseudo-lumen {int(pf.sum())} vox  ({time.time() - t0:.0f} s)")
    return meta


def block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=False), nn.InstanceNorm3d(o, affine=True),
                         nn.LeakyReLU(0.01, inplace=True),
                         nn.Conv3d(o, o, 3, padding=1, bias=False), nn.InstanceNorm3d(o, affine=True),
                         nn.LeakyReLU(0.01, inplace=True))


class UNet3D(nn.Module):
    def __init__(self, b=16, depth=4, out_ch=1):
        super().__init__()
        ch = [min(b * 2 ** i, 320) for i in range(depth + 1)]
        self.depth = depth
        self.enc = nn.ModuleList([block(1, ch[0])] + [block(ch[i - 1], ch[i]) for i in range(1, depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(depth)])
        self.out = nn.Conv3d(ch[0], out_ch, 1)

    def forward(self, x):
        x = self.enc[0](x); skips = [x]
        for i in range(self.depth):
            x = self.enc[i + 1](F.max_pool3d(x, 2)); skips.append(x)
        for i in reversed(range(self.depth)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)


def norm_ct(x):
    return (np.clip(x.astype(np.float32), -300, 1200) - 150.0) / 350.0


def crop_pad(arr, start, P, fill):
    out = np.full((P, P, P), fill, arr.dtype)
    s = np.maximum(start, 0); e = np.minimum(start + P, arr.shape)
    if np.any(e <= s):
        return out
    o = s - start
    out[o[0]:o[0] + e[0] - s[0], o[1]:o[1] + e[1] - s[1], o[2]:o[2] + e[2] - s[2]] = \
        arr[s[0]:e[0], s[1]:e[1], s[2]:e[2]]
    return out


def n_out(strategy):
    return 2 if strategy.startswith("D") else 1


def lumen_key(strategy):
    return "lumen"


def make_calcium_labels(d, meta):
    f = os.path.join(d, "cal_D.npy")
    if os.path.exists(f):
        return
    lo, hi = meta["lo"], meta["hi"]; cut = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    labC = np.load(os.path.join(d, "lab_lumen.npy"))
    ct = np.load(os.path.join(d, "ct.npy"), mmap_mode="r")[cut].astype(np.float32)
    dist = np.load(os.path.join(d, "dist.npy")).astype(np.float32)
    lc = labC[cut]
    lmed = float(np.median(ct[lc == 2])) if (lc == 2).any() else 300.0
    thr = max(CFG["CAL_MIN_HU"], CFG["CAL_FACTOR"] * lmed)
    calc = (dist <= CFG["CAL_MM"]) & (ct >= thr)
    cal = np.where(labC > 0, 1, 0).astype(np.uint8)
    sub = cal[cut]
    sub[calc] = 2
    sub[calc & ((lc == 2) | (lc == 4))] = 0
    cal[cut] = sub
    np.save(f + ".tmp.npy", cal); os.replace(f + ".tmp.npy", f)
    meta["calcium"] = dict(threshold_hu=thr, lumen_median_hu=lmed, voxels=int(calc.sum()))
    log(f"{meta['name']}: calcium labels, threshold {thr:.0f} HU, {int(calc.sum())} calcium voxels")


class Patches(torch.utils.data.Dataset):
    def __init__(self, items, strategy, n, seed):
        self.items, self.strategy, self.n, self.seed, self.mm = items, strategy, n, seed, {}

    def __len__(self):
        return self.n

    def arr(self, d, key):
        k = (d, key)
        if k not in self.mm:
            self.mm[k] = np.load(os.path.join(d, key + ".npy"), mmap_mode="r")
        return self.mm[k]

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        it = self.items[rng.integers(len(self.items))]; P = CFG["PATCH"]
        d = it["dir"]; ct = self.arr(d, "ct"); lab = self.arr(d, "lab_" + lumen_key(self.strategy))
        cen = self.arr(d, "centres")
        if rng.random() < 0.7 and len(cen):
            c = np.asarray(cen[rng.integers(len(cen))]) + rng.integers(-P // 4, P // 4 + 1, 3)
        else:
            c = rng.integers(it["lo"], np.maximum(np.array(it["hi"]), np.array(it["lo"]) + 1))
        st = c - P // 2
        x = norm_ct(crop_pad(ct, st, P, -1024))
        y = crop_pad(lab, st, P, 0)[None]
        if n_out(self.strategy) == 2:
            y = np.concatenate([y, crop_pad(self.arr(d, "cal_D"), st, P, 0)[None]])
        x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1) + rng.normal(0, 0.03, x.shape).astype(np.float32)
        return torch.from_numpy(x[None].astype(np.float32)), torch.from_numpy(y.astype(np.int64))


def masked_loss(logits, lab):
    w = torch.zeros_like(logits); tgt = torch.zeros_like(logits)
    w[(lab == 1) | (lab == 2)] = 1.0
    w[(lab == 3) | (lab == 4)] = CFG["W_PSEUDO"]
    tgt[(lab == 2) | (lab == 4)] = 1.0
    bce = (F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    p = torch.sigmoid(logits)
    inter = (p * tgt * w).sum()
    dice = 1 - (2 * inter + 1.0) / ((p * w).sum() + (tgt * w).sum() + 1.0)
    return bce + dice


def train_model(strategy, fold, items, ckpt_dir):
    final = os.path.join(ckpt_dir, f"{strategy}_fold{fold}_final.pt")
    part = os.path.join(ckpt_dir, f"{strategy}_fold{fold}_partial.pt")
    model = UNet3D(CFG["BASE"], out_ch=n_out(strategy)).to(DEV)
    if os.path.exists(final):
        model.load_state_dict(torch.load(final, map_location=DEV)); log(f"  {strategy} fold {fold}: trained model found")
        return model
    torch.manual_seed(CFG["SEED"] + fold)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["LR"], weight_decay=1e-5)
    use_amp = DEV.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    it0 = 0
    if os.path.exists(part):
        try:
            ck = torch.load(part, map_location=DEV)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); it0 = ck["it"]
            log(f"  {strategy} fold {fold}: resuming at iteration {it0}")
        except Exception as e:
            log(f"  {strategy} fold {fold}: checkpoint unreadable ({e}), starting this run again")
    N = CFG["ITERS"]
    ds = Patches(items, strategy, (N - it0) * CFG["BATCH"], seed=CFG["SEED"] * 1000 + fold * 100 + it0)
    dl = torch.utils.data.DataLoader(ds, batch_size=CFG["BATCH"], num_workers=CFG["WORKERS"],
                                     pin_memory=use_amp, drop_last=True)
    model.train(); t0 = time.time(); run = []
    for k, (x, y) in enumerate(dl):
        it = it0 + k
        for g in opt.param_groups:
            g["lr"] = CFG["LR"] * (1 - it / N) ** 0.9
        x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        loss = sum(masked_loss(logits[:, c:c + 1], y[:, c:c + 1]) for c in range(logits.shape[1]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(opt); scaler.update(); run.append(loss.item())
        if (it + 1) % 100 == 0 or it == N - 1:
            log(f"  {strategy} fold {fold}: it {it + 1}/{N} loss {np.mean(run[-100:]):.4f} "
                f"({(time.time() - t0) / (k + 1):.2f} s/it)")
        if (it + 1) % CFG["CKPT_EVERY"] == 0 and it + 1 < N:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), it=it + 1), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(model.state_dict(), final + ".tmp"); os.replace(final + ".tmp", final)
    if os.path.exists(part):
        os.remove(part)
    return model


def body_box(ct):
    small = ct[::4, ::4, ::4] > -500
    if not small.any():
        small[:] = True
    sl = []
    for ax in range(3):
        nz = np.where(small.any(tuple(a for a in range(3) if a != ax)))[0]
        sl.append(slice(max(nz.min() * 4 - 8, 0), min(nz.max() * 4 + 12, ct.shape[ax])))
    return tuple(sl)


@torch.no_grad()
def predict(model, ct):
    model.eval(); P = CFG["PATCH"]; st = P // 2
    sl = body_box(ct)
    sub = ct[tuple(sl)]
    shp = np.maximum(np.array(sub.shape), P)
    x = np.full(shp, -1024, np.int16); x[:sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
    x = norm_ct(x)
    g = np.exp(-0.5 * ((np.arange(P) - (P - 1) / 2) / (P / 8)) ** 2)
    gw = (g[:, None, None] * g[None, :, None] * g[None, None, :]).astype(np.float32); gw = np.maximum(gw, 1e-3)
    nc = model.out.out_channels
    acc = np.zeros((nc,) + tuple(shp), np.float32); wsum = np.zeros(shp, np.float32)
    starts = [sorted(set(list(range(0, s - P + 1, st)) + [s - P])) for s in shp]
    pos = [(a, b, c) for a in starts[0] for b in starts[1] for c in starts[2]]
    use_amp = DEV.type == "cuda"
    for i in range(0, len(pos), CFG["INFER_BATCH"]):
        pp = pos[i:i + CFG["INFER_BATCH"]]
        xb = torch.from_numpy(np.stack([x[a:a + P, b:b + P, c:c + P] for a, b, c in pp])[:, None]).to(DEV)
        with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=use_amp):
            pr = torch.sigmoid(model(xb).float()).cpu().numpy()
        for (a, b, c), p in zip(pp, pr):
            acc[:, a:a + P, b:b + P, c:c + P] += p * gw; wsum[a:a + P, b:b + P, c:c + P] += gw
    outs = []
    for k in range(nc):
        prob = (acc[k] / np.maximum(wsum, 1e-6))[:sub.shape[0], :sub.shape[1], :sub.shape[2]]
        out = np.zeros(ct.shape, np.uint8)
        out[tuple(sl)] = np.round(prob * 255).astype(np.uint8)
        outs.append(out)
    return outs


def postprocess(prob8, t):
    b = prob8 >= int(round(CFG["THR"] * 255))
    lab, n = ndimage.label(b)
    if n == 0:
        return b
    sz = np.bincount(lab.ravel())
    keep = np.where(sz * t ** 3 >= CFG["MIN_CC_MM3"])[0]; keep = keep[keep > 0]
    return np.isin(lab, keep)


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")


def sample(vol, origin, t, P, order=1):
    I = ((np.asarray(P, float) - origin) / t)[..., ::-1]
    flat = I.reshape(-1, 3).T
    return ndimage.map_coordinates(vol, flat, order=order, mode="constant", cval=0,
                                   output=np.float32).reshape(I.shape[:-1])


def plane_grid(c, e1, e2, half, step):
    g = np.arange(-half, half + 1e-9, step)
    A, B = np.meshgrid(g, g, indexing="ij")
    return c + A[..., None] * e1 + B[..., None] * e2, A, B


def component_at_centre(mask, step, max_mm=1.0):
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask)
    c = mask.shape[0] // 2
    if lab[c, c] > 0:
        return lab == lab[c, c]
    yy, xx = np.nonzero(lab)
    d = np.hypot(yy - c, xx - c) * step
    j = int(np.argmin(d))
    return lab == lab[yy[j], xx[j]] if d[j] <= max_mm else np.zeros_like(mask)


def dice2(a, b):
    s = a.sum() + b.sum()
    return np.nan if s == 0 else 2 * (a & b).sum() / s


def eval_lumen(prob8, meta, segs):
    origin = np.array(meta["origin"]); t = meta["t"]; step = 0.1; rows = []
    for sid, s in segs.items():
        for k, sec in enumerate(contour_sections(s)):
            polys = [p for p in sec["polys"] if p is not None]
            if len(polys) < 2:
                continue
            half = max(np.abs(p).max() for p in polys) + 1.5
            W, A, B = plane_grid(sec["c"], sec["e1"], sec["e2"], half, step)
            uv = np.c_[A.ravel(), B.ravel()]
            om = [MPath(p).contains_points(uv).reshape(A.shape) for p in polys]
            pm = component_at_centre(sample(prob8, origin, t, W) >= CFG["THR"] * 255, step)
            inter = [dice2(om[i], om[j]) for i in range(len(om)) for j in range(i + 1, len(om))]
            rows.append(dict(segment=sid, section=k, dice_model=np.nanmean([dice2(pm, o) for o in om]),
                             dice_interobs=np.nanmean(inter), area_model=pm.sum() * step ** 2,
                             area_obs=np.mean([o.sum() for o in om]) * step ** 2))
    return rows


def eval_tree(binm, meta, segs, dist_crop):
    origin = np.array(meta["origin"]); t = meta["t"]; lo, hi = meta["lo"], meta["hi"]
    sub = binm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    r = max(1, int(round(1.0 / t)))
    dil = ndimage.binary_dilation(sub, ndimage.generate_binary_structure(3, 1), iterations=r).astype(np.float32)
    rows = []
    for sid, s in segs.items():
        if s["cl"] is None:
            continue
        P, _, _ = resample_polyline(s["cl"][:, :3], 0.5)
        I = ((P - origin) / t)[:, ::-1] - np.array(lo)
        v = ndimage.map_coordinates(dil, I.T, order=0, mode="constant", cval=0)
        rows.append(dict(segment=sid, annotated=bool(s["obs"]), length_mm=0.5 * (len(P) - 1),
                         recall=float(v.mean())))
    far = (sub & (dist_crop.astype(np.float32) > CFG["BG_DIST_MM"])).sum() + (binm.sum() - sub.sum())
    return rows, float(far * t ** 3), float(binm.sum() * t ** 3)


def ref_diameter(s, d):
    ok = d > 0
    if ok.sum() < 5:
        return np.full_like(d, np.nan)
    m = ok.copy(); c = np.polyfit(s[m], d[m], 1)
    for _ in range(3):
        r = d - np.polyval(c, s)
        q1, q2 = np.quantile(r[ok], [0.4, 0.9]); m2 = ok & (r >= q1) & (r <= q2)
        if m2.sum() < 4:
            break
        c = np.polyfit(s[m2], d[m2], 1)
    return np.maximum(np.polyval(c, s), 0.5)


def diameter_profile(prob8, meta, P, step_s=0.5):
    origin = np.array(meta["origin"]); t = meta["t"]; gs = 0.2; half = 6.0
    Ps = ndimage.gaussian_filter1d(P, 2, axis=0, mode="nearest")
    T = np.gradient(Ps, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    a = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    E1 = np.cross(T, a); E1 /= np.linalg.norm(E1, axis=1, keepdims=True); E2 = np.cross(T, E1)
    g = np.arange(-half, half + 1e-9, gs); A, B = np.meshgrid(g, g, indexing="ij")
    W = P[:, None, None, :] + A[None, ..., None] * E1[:, None, None, :] + B[None, ..., None] * E2[:, None, None, :]
    V = sample(prob8, origin, t, W)
    out = {}
    for key, thr in [("d50", 0.5), ("d25", 0.25)]:
        S = V >= thr * 255
        out[key] = np.array([2 * np.sqrt(component_at_centre(S[i], gs).sum() * gs ** 2 / np.pi) for i in range(len(P))])
    return out


GRADE_DEFAULT = dict(thr="d50", zeros="occlusion", end_mm=1.0, ref="fit", win=5)


def local_reference(s, d):
    ref = np.full(len(d), np.nan)
    for i in range(len(d)):
        m = (np.abs(s - s[i]) >= 3) & (np.abs(s - s[i]) <= 10) & (d > 0)
        if m.sum() >= 3:
            ref[i] = np.percentile(d[m], 75)
    return ref


def grade(pr, prm):
    s = pr["s"]; d = pr[prm["thr"]]
    dm = ndimage.median_filter(d, size=prm["win"], mode="nearest")
    ref = ref_diameter(s, dm) if prm["ref"] == "fit" else local_reference(s, dm)
    sten = np.clip(1 - dm / np.where(np.nan_to_num(ref) > 0, ref, np.nan), 0, 1) * 100
    nz = np.where(dm > 0)[0]; last = nz.max() if len(nz) else -1
    elig = (s >= prm["end_mm"]) & (s <= s[-1] - prm["end_mm"]) & (np.arange(len(dm)) < last) \
        & (np.nan_to_num(ref) >= CFG["MIN_REF_MM"]) & np.isfinite(sten)
    if prm["zeros"] == "exclude":
        elig &= dm > 0
    if not elig.any():
        return 0.0, None, dm, ref
    j = int(np.argmax(np.where(elig, sten, -1)))
    return float(sten[j]), j, dm, ref


GRADE_EDGES = [20, 50, 70, 95]
PLAQUE = {"1": "non-calcified", "2": "calcified", "3": "mixed", "": "no plaque annotated"}


def kappa_linear(a, b, k=5):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) < 2:
        return np.nan
    O = np.zeros((k, k));
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() > 0 else np.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return ""
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{max(c - h, 0):.2f}-{min(c + h, 1):.2f}"


def binary_stats(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    f = lambda a, b: a / b if b else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, sens=f(tp, tp + fn), spec=f(tn, tn + fp), ppv=f(tp, tp + fp),
                npv=f(tn, tn + fn), acc=f(tp + tn, tp + tn + fp + fn))


def main():
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        ZIP = os.path.join("/content/drive/MyDrive", CFG["ZIP_NAME"])
        if not os.path.exists(ZIP):
            hits = glob.glob("/content/drive/MyDrive/**/" + CFG["ZIP_NAME"], recursive=True)
            if not hits:
                sys.exit(f"'{CFG['ZIP_NAME']}' not found in MyDrive.")
            ZIP = hits[0]
        DATA = "/content/rotterdam_centreline"
        OUT = os.path.join("/content/drive/MyDrive", CFG["OUT_NAME"] + ("_quicktest" if QUICK_TEST else ""))
        CACHE = "/content/rs_cache"
        if not os.path.exists(DATA):
            log("unzipping", ZIP)
            with zipfile.ZipFile(ZIP) as z:
                z.extractall(DATA)
    else:
        DATA, OUT = sys.argv[1], sys.argv[2]; CACHE = os.path.join(OUT, "local_cache")
    for d in ["ckpt", "preds", "tables"]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    DRIVE_CACHE = os.path.join(os.path.dirname(OUT.rstrip("/")), CFG["OUT_NAME"] + "_preprocessed")
    log("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "(no GPU: training will be very slow)")
    json.dump(dict(CFG, QUICK_TEST=QUICK_TEST), open(os.path.join(OUT, "config.json"), "w"), indent=1)

    vols = sorted({os.path.dirname(d.rstrip("/")) for d in glob.glob(os.path.join(DATA, "**", "DICOM/"), recursive=True)},
                  key=os.path.basename)
    vols = [v for v in vols if "__MACOSX" not in v]
    log(f"{len(vols)} volumes found")

    metas = {}
    for v in vols:
        m = preprocess(v, CACHE, DRIVE_CACHE)
        metas[m["name"]] = m
    names = sorted(metas)

    ffile = os.path.join(OUT, "folds.json")
    if os.path.exists(ffile):
        folds = json.load(open(ffile))
    else:
        rng = np.random.default_rng(CFG["SEED"]); folds = {n: -1 for n in names}
        by_v = {}
        for n in names:
            by_v.setdefault(vendor_of(metas[n]), []).append(n)
        k = 0
        for vend in sorted(by_v):
            lst = list(by_v[vend]); rng.shuffle(lst)
            for n in lst:
                folds[n] = k % CFG["N_FOLDS"]; k += 1
        jdump(folds, ffile)
    log("folds:", {f: [n for n in names if folds[n] == f] for f in range(CFG["N_FOLDS"])})
    run_folds = CFG.get("FOLDS_TO_RUN", list(range(CFG["N_FOLDS"])))

    for n in names:
        make_calcium_labels(os.path.join(CACHE, n), metas[n])
    strat = CFG["STRATEGIES"][0]
    os.makedirs(os.path.join(OUT, "preds", strat), exist_ok=True)
    for f in run_folds:
        test = [n for n in names if folds[n] == f]
        todo = [n for n in test if not npz_ok(os.path.join(OUT, "preds", strat, n + ".npz"))]
        if not todo:
            continue
        items = [dict(dir=os.path.join(CACHE, n), lo=metas[n]["lo"], hi=metas[n]["hi"])
                 for n in names if folds[n] != f]
        log(f"=== fold {f}: train on {len(items)}, test on {test}")
        model = train_model(strat, f, items, os.path.join(OUT, "ckpt"))
        for n in todo:
            ct = np.load(os.path.join(CACHE, n, "ct.npy"))
            t0 = time.time(); outs = predict(model, ct)
            thr8 = int(round(CFG["THR"] * 255))
            save_npz(os.path.join(OUT, "preds", strat, n + ".npz"),
                     prob=np.where(outs[1] >= thr8, 0, outs[0]).astype(np.uint8), cal=outs[1])
            log(f"  predicted {n} ({time.time() - t0:.0f} s)")
        del model
        if DEV.type == "cuda":
            torch.cuda.empty_cache()

    L_rows, P_rows = [], []
    for n in names:
        if folds[n] not in run_folds:
            continue
        pf = os.path.join(OUT, "preds", strat, n + ".npz")
        if not os.path.exists(pf):
            continue
        meta = metas[n]; segs, qca = read_annotations(meta["root"])
        dist = np.load(os.path.join(CACHE, n, "dist.npy"))
        prob8 = np.load(pf)["prob"]
        binm = postprocess(prob8, meta["t"])
        prob8 = np.where(binm, prob8, np.minimum(prob8, int(CFG["THR"] * 255) - 1)).astype(np.uint8)
        base = dict(volume=n, vendor=vendor_of(meta), fold=folds[n])
        lr = eval_lumen(prob8, meta, segs); L_rows += [dict(base, **r) for r in lr]
        tr, far, tot = eval_tree(binm, meta, segs, dist)
        P_rows.append(dict(base, lumen_dice=np.nanmean([r["dice_model"] for r in lr]) if lr else np.nan,
                           interobs_dice=np.nanmean([r["dice_interobs"] for r in lr]) if lr else np.nan,
                           centreline_coverage=np.average([r["recall"] for r in tr], weights=[r["length_mm"] for r in tr])))
        log(f"evaluated {n}: lumen Dice {P_rows[-1]['lumen_dice']:.3f}, centreline coverage {P_rows[-1]['centreline_coverage']:.3f}")
    Ldf, Pdf = pd.DataFrame(L_rows), pd.DataFrame(P_rows)
    Ldf.to_csv(os.path.join(OUT, "tables", "lumen_sections.csv"), index=False)
    Pdf.to_csv(os.path.join(OUT, "tables", "per_patient.csv"), index=False)
    rep = [f"Lumen and calcium segmentation   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"folds run={run_folds}  iterations={CFG['ITERS']}  patients evaluated={len(Pdf)}", ""]
    if len(Pdf):
        rep += [f"in-plane lumen Dice (mean over test patients): {Pdf.lumen_dice.mean():.3f}",
                f"inter-observer Dice: {Pdf.interobs_dice.mean():.3f}",
                f"centreline coverage (length-weighted): {Pdf.centreline_coverage.mean():.3f}"]
    open(os.path.join(OUT, "report.txt"), "w").write("\n".join(rep))
    print("\n".join(rep))

    zp = os.path.join("/content" if IN_COLAB else OUT, f"results_segmentation_{time.strftime('%Y%m%d_%H%M')}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fp in glob.glob(os.path.join(OUT, "tables", "*")):
            z.write(fp, os.path.join("tables", os.path.basename(fp)))
        for fp in ["report.txt", "config.json", "folds.json"]:
            if os.path.exists(os.path.join(OUT, fp)):
                z.write(os.path.join(OUT, fp), fp)
    log("results zip:", zp, "| everything is also in", OUT)
    if IN_COLAB:
        from google.colab import files
        files.download(zp)


P2 = dict(
    LUMEN_STRATEGY="D_calcium_aware",
    OUT_NAME="rotterdam_plaque",
    STEP=0.5,
    NPX=64, PX=0.125,
    CTX_MM=[3.0, 4.0, 5.0, 6.0],
    CTX_CANDIDATES={"near": [3.0, 4.0, 5.0, 6.0], "wide": [4.0, 6.0, 8.0, 10.0], "far": [6.0, 7.0, 8.0, 10.0, 12.0]},
    TWO_PASS_THR=[None, 20.0, 35.0],
    TWO_PASS_MAX_MM=15.0,
    INNER_ITERS=2000,
    HEALTHY_MARGIN_MM=2.0,
    ITERS=4000, BATCH=32, LR=1e-3, BASE=32,
    END_MM=4.0, WIN=9, MIN_REF_MM=1.5,
    NBOOT=1000, SEED=0,
)


def p2_frames(P):
    Ps = ndimage.gaussian_filter1d(P, 2, axis=0, mode="nearest")
    T = np.gradient(Ps, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    a = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    E1 = np.cross(T, a); E1 /= np.linalg.norm(E1, axis=1, keepdims=True); E2 = np.cross(T, E1)
    return E1, E2


def p2_grid():
    g = (np.arange(P2["NPX"]) - (P2["NPX"] - 1) / 2) * P2["PX"]
    return np.meshgrid(g, g, indexing="ij")


def p2_xsections(n, meta, CACHE, pred_dir, cal_ok):
    segs, qca = read_annotations(meta["root"]); origin = np.array(meta["origin"]); t = meta["t"]
    ct = np.load(os.path.join(CACHE, n, "ct.npy")).astype(np.float32)
    z = np.load(os.path.join(pred_dir, n + ".npz"))
    lum8 = z["prob"]; cal8 = z["cal"] if ("cal" in z.files and cal_ok) else np.zeros_like(lum8)
    A, B = p2_grid(); out = {k: [] for k in ["hu", "lum", "cal", "seg", "s", "les", "ptype", "grade", "qca", "xyz"]}
    for sid, sg in sorted(segs.items()):
        if sg["cl"] is None:
            continue
        P, s, near = resample_polyline(sg["cl"][:, :3], P2["STEP"])
        if s[-1] < 4.0:
            continue
        E1, E2 = p2_frames(P)
        W = P[:, None, None, :] + A[None, ..., None] * E1[:, None, None, :] + B[None, ..., None] * E2[:, None, None, :]
        out["hu"].append(np.round(sample(ct, origin, t, W)).astype(np.int16))
        out["lum"].append(np.round(sample(lum8, origin, t, W)).astype(np.uint8))
        out["cal"].append(np.round(sample(cal8, origin, t, W)).astype(np.uint8))
        ext = sg["cl"][near, 4:7].astype(int) if sg["cl"].shape[1] >= 7 else np.zeros((len(P), 3), int)
        q = qca.get(sid, np.nan); q = np.nan if q < 0 else q
        out["seg"].append(np.full(len(P), sid)); out["s"].append(s); out["les"].append(ext[:, 0])
        out["ptype"].append(ext[:, 1]); out["grade"].append(ext[:, 2]); out["qca"].append(np.full(len(P), q))
        out["xyz"].append(P)
    del ct
    return {k: np.concatenate(v) for k, v in out.items()}


def p2_norm(hu, lum):
    c = P2["NPX"] // 2
    core = lum[:, c - 2:c + 3, c - 2:c + 3] >= 128
    ref = float(np.median(hu[:, c - 2:c + 3, c - 2:c + 3][core])) if core.sum() > 50 else 300.0
    return np.clip(hu.astype(np.float32) / max(ref, 100.0), -1.0, 4.0), ref


def p2_seg_bounds(seg):
    n = len(seg); st = np.zeros(n, int); en = np.zeros(n, int)
    for i in range(n):
        st[i] = i if (i == 0 or seg[i] != seg[i - 1]) else st[i - 1]
    for i in range(n - 1, -1, -1):
        en[i] = i if (i == n - 1 or seg[i] != seg[i + 1]) else en[i + 1]
    return st, en


def p2_context_index(d, ctx_mm=None):
    seg, n = d["seg"], len(d["seg"])
    offs = [int(round(m / P2["STEP"])) for m in (ctx_mm or P2["CTX_MM"])]
    idx = np.zeros((n, 2 * len(offs)), int)
    starts = {}
    for i in range(n):
        if i == 0 or seg[i] != seg[i - 1]:
            st = i
        starts[i] = st
    ends = {}
    for i in range(n - 1, -1, -1):
        if i == n - 1 or seg[i] != seg[i + 1]:
            en = i
        ends[i] = en
    for i in range(n):
        cols = [i - o for o in offs[::-1]] + [i + o for o in offs]
        idx[i] = np.clip(cols, starts[i], ends[i])
    return idx


def p2_two_pass_index(d, ctx_mm, susp):
    seg, n = d["seg"], len(d["seg"]); st, en = p2_seg_bounds(seg)
    offs = [int(round(m / P2["STEP"])) for m in ctx_mm]; mx = int(round(P2["TWO_PASS_MAX_MM"] / P2["STEP"]))
    idx = np.zeros((n, 2 * len(offs)), int)
    for i in range(n):
        cols = []
        for sgn, oo in [(-1, offs[::-1]), (1, offs)]:
            for o in oo:
                j0 = int(np.clip(i + sgn * o, st[i], en[i])); j = j0; k = 0
                while susp[j] and k < mx and st[i] <= j + sgn <= en[i]:
                    j += sgn; k += 1
                cols.append(j if not susp[j] else j0)
        idx[i] = cols
    return idx


def p2_healthy_mask(d, ctx_mm=None):
    rad = int(round((max(ctx_mm or P2["CTX_MM"]) + P2["HEALTHY_MARGIN_MM"]) / P2["STEP"]))
    les = d["les"] > 0; ok = np.ones(len(les), bool)
    for sid in np.unique(d["seg"]):
        m = np.where(d["seg"] == sid)[0]
        near = ndimage.binary_dilation(les[m], iterations=rad) if les[m].any() else np.zeros(len(m), bool)
        ok[m] = ~near
    q = d["qca"]
    ok &= ~(np.nan_to_num(q) >= CFG["SIG_QCA"])
    return ok


class UNet2D(nn.Module):
    def __init__(self, cin, b=32, cout=2):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.01, True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.01, True))
        self.e1, self.e2, self.e3, self.e4 = blk(cin, b), blk(b, 2 * b), blk(2 * b, 4 * b), blk(4 * b, 8 * b)
        self.u3, self.u2, self.u1 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), nn.ConvTranspose2d(2 * b, b, 2, 2)
        self.d3, self.d2, self.d1 = blk(8 * b, 4 * b), blk(4 * b, 2 * b), blk(2 * b, b)
        self.out = nn.Conv2d(b, cout, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        x = self.d3(torch.cat([self.u3(e4), e3], 1)); x = self.d2(torch.cat([self.u2(x), e2], 1)); x = self.d1(torch.cat([self.u1(x), e1], 1))
        return self.out(x)


def p2_inputs(D, idx):
    xs, ls = D["xn"][idx], D["lum"][idx].astype(np.float32) / 255.0
    return np.concatenate([xs, ls], 1)


def p2_train(fold, Dtr, ckpt, ctx_mm=None, iters=None):
    ctx_mm = ctx_mm or P2["CTX_MM"]; iters = iters or P2["ITERS"]
    model = UNet2D(4 * len(ctx_mm), P2["BASE"]).to(DEV)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEV)); log(f"  healthy-vessel model fold {fold}: found"); return model
    rng = np.random.default_rng(P2["SEED"] + fold); torch.manual_seed(P2["SEED"] + fold)
    cand = np.where(Dtr["healthy"])[0]
    log(f"  healthy-vessel model {os.path.basename(ckpt)}: {len(cand)} healthy training cross-sections, context {ctx_mm} mm")
    opt = torch.optim.AdamW(model.parameters(), lr=P2["LR"], weight_decay=1e-5)
    A, B = p2_grid(); roi = torch.from_numpy((np.hypot(A, B) <= 3.0).astype(np.float32)).to(DEV)
    model.train(); t0 = time.time(); run = []
    for it in range(iters):
        for g in opt.param_groups:
            g["lr"] = P2["LR"] * (1 - it / iters) ** 0.9
        b = rng.choice(cand, P2["BATCH"])
        x = p2_inputs(Dtr, Dtr["ctx"][b]); yx = Dtr["xn"][b][:, None]; yl = Dtr["lum"][b][:, None].astype(np.float32) / 255.0
        k = int(rng.integers(4)); fl = bool(rng.integers(2))
        x, yx, yl = [np.rot90(a, k, axes=(2, 3)) for a in (x, yx, yl)]
        if fl:
            x, yx, yl = [a[..., ::-1] for a in (x, yx, yl)]
        x, yx, yl = [torch.from_numpy(np.ascontiguousarray(a)).float().to(DEV) for a in (x, yx, yl)]
        x = x + 0.02 * torch.randn_like(x)
        o = model(x)
        loss = (torch.abs(o[:, :1] - yx) * roi).sum() / (roi.sum() * len(b)) + F.binary_cross_entropy_with_logits(o[:, 1:], yl)
        opt.zero_grad(); loss.backward(); opt.step(); run.append(loss.item())
        if (it + 1) % 1000 == 0 or it == iters - 1:
            log(f"  fold {fold}: it {it + 1}/{iters} loss {np.mean(run[-500:]):.4f} ({(time.time() - t0) / (it + 1):.3f} s/it)")
    torch.save(model.state_dict(), ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    return model


@torch.no_grad()
def p2_predict(model, D, idx=None):
    model.eval(); hx, hl = [], []; idx = D["ctx"] if idx is None else idx
    for i in range(0, len(D["xn"]), 128):
        x = torch.from_numpy(p2_inputs(D, idx[i:i + 128])).float().to(DEV)
        o = model(x).float().cpu().numpy()
        hx.append(o[:, 0]); hl.append(1 / (1 + np.exp(-o[:, 1])))
    return np.concatenate(hx), np.concatenate(hl)


def p2_point_table(D, hx, hl, vol, fold):
    px2 = P2["PX"] ** 2; A, B = p2_grid(); rows = []
    for i in range(len(D["xn"])):
        act = component_at_centre(D["lum"][i] >= 128, P2["PX"]); hea = component_at_centre(hl[i] >= 0.5, P2["PX"])
        a_act, a_h = act.sum() * px2, hea.sum() * px2
        calm = D["cal"][i] >= 128
        reg = hea & ~calm
        hu_def = float(np.clip(hx[i] - D["xn"][i], 0, None)[reg].mean()) if reg.any() else 0.0
        rows.append(dict(volume=vol, fold=fold, segment=int(D["seg"][i]), s=float(D["s"][i]), lesion=int(D["les"][i]),
                         ptype=int(D["ptype"][i]), grade=int(D["grade"][i]), qca=float(D["qca"][i]),
                         area_act=a_act, area_healthy=a_h, d_act=2 * np.sqrt(a_act / np.pi), d_healthy=2 * np.sqrt(a_h / np.pi),
                         hu_deficit=hu_def, cal_area=float((calm & (np.hypot(A, B) <= 3.0)).sum() * px2)))
    T = pd.DataFrame(rows)
    T["d_act_m"] = T["d_healthy_m"] = T["d_classic"] = np.nan
    for sid, g in T.groupby("segment"):
        da = ndimage.median_filter(g.d_act.values, size=P2["WIN"], mode="nearest")
        dh = ndimage.median_filter(g.d_healthy.values, size=P2["WIN"], mode="nearest")
        T.loc[g.index, "d_act_m"] = da; T.loc[g.index, "d_healthy_m"] = dh
        T.loc[g.index, "d_classic"] = ref_diameter(g.s.values, da)
    T["sten_learned"] = np.clip(1 - T.d_act_m / T.d_healthy_m.where(T.d_healthy_m > 0), 0, 1) * 100
    T["sten_classic"] = np.clip(1 - T.d_act_m / T.d_classic.where(T.d_classic > 0), 0, 1) * 100
    T["plaque_area_learned"] = np.clip(T.area_healthy - T.area_act, 0, None)
    T["plaque_area_classic"] = np.clip(np.pi * (T.d_classic / 2) ** 2 - T.area_act, 0, None)
    T["score_combined"] = T.sten_learned.fillna(0) / 100 + T.hu_deficit
    return T


def p2_run_config(model, D, ctx_mm, thr, vol, fold):
    hx, hl = p2_predict(model, D, p2_context_index(D, ctx_mm)); T = p2_point_table(D, hx, hl, vol, fold)
    if thr is not None:
        susp = (T.sten_learned.fillna(0).values >= thr) | (T.hu_deficit.values >= 0.5)
        hx, hl = p2_predict(model, D, p2_two_pass_index(D, ctx_mm, susp)); T = p2_point_table(D, hx, hl, vol, fold)
    return T, hx, hl


def p2_auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool); ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = stats.rankdata(score)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def p2_boot_auc_diff(T, mask_pos, s1, s2, nb):
    vols = T.volume.unique(); rng = np.random.default_rng(P2["SEED"]); diffs = []
    groups = {v: T.index[T.volume == v].values for v in vols}
    for _ in range(nb):
        idx = np.concatenate([groups[v] for v in rng.choice(vols, len(vols))])
        sub = T.loc[idx]; y = mask_pos.loc[idx]
        diffs.append(p2_auc(sub[s1], y) - p2_auc(sub[s2], y))
    d = np.array(diffs); d = d[np.isfinite(d)]
    return (np.percentile(d, 2.5), np.percentile(d, 97.5)) if len(d) > 20 else (np.nan, np.nan)


def p2_segment_table(T):
    rows = []
    for (v, sid), g in T.groupby(["volume", "segment"]):
        s = g.s.values; inner = (s >= P2["END_MM"]) & (s <= s[-1] - P2["END_MM"])
        r = dict(volume=v, fold=int(g.fold.iloc[0]), segment=sid, qca=g.qca.iloc[0], cta_grade=int(g.grade.max()),
                 ptypes=" ".join(str(x) for x in sorted(set(g.ptype) - {0})))
        for m, ref in [("learned", "d_healthy_m"), ("v1", "d_healthy_v1"), ("classic", "d_classic")]:
            if ref not in g:
                continue
            el = inner & (g.d_act_m.values > 0) & (np.nan_to_num(g[ref].values) >= P2["MIN_REF_MM"])
            r[f"sten_{m}"] = float(np.nanmax(g[f"sten_{m}"].values[el])) if el.any() else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def p2_nested_cut(df, score, y):
    det = pd.Series(False, index=df.index); cuts = {}
    for f in sorted(df.fold.unique()):
        tr, te = df[df.fold != f], df[df.fold == f]
        vals = np.unique(np.percentile(tr[score].dropna(), np.linspace(1, 99, 99)))
        yt = y.loc[tr.index].values
        best, cut = -1, vals[0] if len(vals) else 0
        for c in vals:
            p = tr[score].values >= c
            you = (p & yt).sum() / max(yt.sum(), 1) + (~p & ~yt).sum() / max((~yt).sum(), 1) - 1
            if you > best:
                best, cut = you, c
        det.loc[te.index] = te[score].values >= cut; cuts[int(f)] = float(cut)
    return det, cuts


def p2_contour_eval(T_all, metas, names):
    area = lambda p: 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
    rows = []
    for n in names:
        Tn = T_all[T_all.volume == n]
        if not len(Tn):
            continue
        segs, _ = read_annotations(metas[n]["root"])
        for sid, sg in segs.items():
            secs = contour_sections(sg); g = Tn[Tn.segment == sid]
            if len(secs) < 3 or not len(g):
                continue
            P, s, near = resample_polyline(sg["cl"][:, :3], P2["STEP"])
            info = []
            for sec in secs:
                j = int(np.argmin(np.linalg.norm(P - sec["c"], axis=1)))
                k = int(np.argmin(np.abs(g.s.values - s[j])))
                info.append(dict(s=s[j], obs=np.mean([area(p) for p in sec["polys"] if p is not None]), row=g.iloc[k]))
            info.sort(key=lambda r: r["s"])
            free = [r for r in info if r["row"].lesion == 0]
            for r in info:
                if r["row"].lesion == 0:
                    ideal = r["obs"]
                else:
                    bef = [f for f in free if f["s"] < r["s"]]; aft = [f for f in free if f["s"] > r["s"]]
                    if bef and aft:
                        a, b = bef[-1], aft[0]; w = (r["s"] - a["s"]) / (b["s"] - a["s"]); ideal = (1 - w) * a["obs"] + w * b["obs"]
                    elif bef or aft:
                        ideal = (bef[-1] if bef else aft[0])["obs"]
                    else:
                        continue
                row = r["row"]
                rows.append(dict(volume=n, segment=sid, s=r["s"], lesion=int(row.lesion), ptype=int(row.ptype),
                                 ref_plaque=max(ideal - r["obs"], 0.0), obs_area=r["obs"],
                                 learned=row.plaque_area_learned, v1=row.get("plaque_area_v1", np.nan),
                                 classic=row.plaque_area_classic))
    return pd.DataFrame(rows)


def p2_figures(OUT2, T, S, C, Dsamples):
    os.makedirs(os.path.join(OUT2, "figures"), exist_ok=True)
    if Dsamples:
        k = min(len(Dsamples), 4)
        fig, axs = plt.subplots(k, 4, figsize=(10, 2.6 * k)); axs = np.atleast_2d(axs)
        A_, B_ = p2_grid(); out_roi = np.hypot(A_, B_) > 3.0
        for r, ex in enumerate(Dsamples[:k]):
            ex = dict(ex); ex["hx"] = np.where(out_roi, np.nan, ex["hx"])
            for c, (img, tt, cm) in enumerate([(ex["xn"], "actual (HU / lumen HU)", "gray"), (ex["hx"], "learned healthy", "gray"),
                                               (np.clip(ex["hx"] - ex["xn"], 0, None), "deficit (healthy - actual)", "magma"),
                                               (ex["xn"], "lumen: actual (red) vs healthy (cyan)", "gray")]):
                ax = axs[r, c]; ax.imshow(img, cmap=cm, vmin=0 if c == 2 else -0.3, vmax=1.0 if c == 2 else 1.4); ax.axis("off")
                if c == 3:
                    ax.contour(ex["lum"] >= 0.5, [0.5], colors="red", linewidths=1); ax.contour(ex["hl"] >= 0.5, [0.5], colors="cyan", linewidths=1, linestyles="--")
                if r == 0:
                    ax.set_title(tt, fontsize=8)
            axs[r, 0].text(1, 6, ex["label"], color="yellow", fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(OUT2, "figures", "examples_cross_sections.png"), dpi=130); plt.close(fig)
    sig = S[S.qca >= CFG["SIG_QCA"]].head(8)
    if len(sig):
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.5)); axs = axs.ravel()
        for ax, (_, r) in zip(axs, sig.iterrows()):
            g = T[(T.volume == r.volume) & (T.segment == r.segment)]
            ax.plot(g.s, g.d_act_m, "k-", lw=1.3, label="actual lumen")
            ax.plot(g.s, g.d_healthy_m, color="#00A087", ls="--", lw=1.3, label="learned healthy (v2)")
            ax.plot(g.s, g.d_classic, color="#E64B35", ls=":", lw=1.3, label="classic linear fit")
            if "d_healthy_v1" in g:
                ax.plot(g.s, g.d_healthy_v1, color="#8491B4", ls="-.", lw=1.0, label="learned v1")
            for _, gl in g[g.lesion > 0].groupby("lesion"):
                ax.axvspan(gl.s.min(), gl.s.max(), color="grey", alpha=0.2)
            ax.set_title(f"{r.volume} seg {int(r.segment)}: QCA {r.qca:.0f}%  v2 {r.sten_learned:.0f}%  v1 {r.sten_v1:.0f}%  classic {r.sten_classic:.0f}%", fontsize=8)
            ax.set_xlabel("distance along centreline (mm)", fontsize=8); ax.set_ylabel("diameter (mm)", fontsize=8)
        axs[0].legend(fontsize=7)
        for ax in axs[len(sig):]:
            ax.axis("off")
        fig.suptitle("Grey: annotated lesions", fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(OUT2, "figures", "profiles_learned_vs_classic.png"), dpi=120); plt.close(fig)
    y = T.lesion > 0
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for sc, lab, col, ls in [("sten_learned", "learned healthy reference", "#00A087", "-"), ("sten_classic", "classic linear reference", "#E64B35", ":"),
                             ("hu_deficit", "HU deficit (learned)", "#3C5488", "--"), ("score_combined", "combined", "k", "-.")]:
        sv = T[sc].fillna(0).values; o = np.argsort(-sv); yy = y.values[o]
        tpr = np.r_[0, np.cumsum(yy) / max(yy.sum(), 1)]; fpr = np.r_[0, np.cumsum(~yy) / max((~yy).sum(), 1)]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.3, label=f"{lab} (AUC {p2_auc(sv, y):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.6); ax.set_xlabel("1 - specificity", fontsize=8.5); ax.set_ylabel("sensitivity", fontsize=8.5)
    ax.legend(fontsize=7, loc="lower right"); ax.set_title("Annotated lesion cross-sections", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT2, "figures", "roc_lesion_points.png"), dpi=130); plt.close(fig)
    if len(C):
        Cl = C[C.lesion > 0]
        fig, axs = plt.subplots(1, 2, figsize=(8.5, 4), sharey=True)
        for ax, m, col, mk in [(axs[0], "learned", "#00A087", "o"), (axs[1], "classic", "#E64B35", "^")]:
            ax.scatter(Cl.ref_plaque, Cl[m], s=16, marker=mk, facecolors="none", edgecolors=col)
            mx = max(Cl.ref_plaque.max(), Cl[m].max(), 1); ax.plot([0, mx], [0, mx], "k:", lw=0.8)
            r_ = stats.spearmanr(Cl.ref_plaque, Cl[m])[0] if len(Cl) > 2 else np.nan
            ax.set_title(f"{m}: Spearman r = {r_:.2f} (n = {len(Cl)})", fontsize=9); ax.set_xlabel("reference plaque area (mm$^2$)", fontsize=8.5)
        axs[0].set_ylabel("estimated plaque area (mm$^2$)", fontsize=8.5)
        fig.tight_layout(); fig.savefig(os.path.join(OUT2, "figures", "plaque_area_vs_reference.png"), dpi=130); plt.close(fig)


def main_plaque():
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        ZIP = os.path.join("/content/drive/MyDrive", CFG["ZIP_NAME"])
        if not os.path.exists(ZIP):
            hits = glob.glob("/content/drive/MyDrive/**/" + CFG["ZIP_NAME"], recursive=True)
            if not hits:
                sys.exit(f"'{CFG['ZIP_NAME']}' not found in MyDrive.")
            ZIP = hits[0]
        DATA = "/content/rotterdam_centreline"; CACHE = "/content/rs_cache"
        OUT1 = os.path.join("/content/drive/MyDrive", CFG["OUT_NAME"])
        OUT2 = os.path.join("/content/drive/MyDrive", P2["OUT_NAME"])
        if not os.path.exists(DATA):
            log("unzipping", ZIP)
            with zipfile.ZipFile(ZIP) as z:
                z.extractall(DATA)
    else:
        DATA, OUT1, OUT2 = sys.argv[1], sys.argv[2], sys.argv[3]; CACHE = os.path.join(OUT1, "local_cache")
    DRIVE_CACHE = os.path.join(os.path.dirname(OUT1.rstrip("/")), CFG["OUT_NAME"] + "_preprocessed")
    for d in ["xsec", "ckpt", "tables", "figures"]:
        os.makedirs(os.path.join(OUT2, d), exist_ok=True)
    log("=" * 90); log("PAPER 2 v2 (PAPER2_plaque_healthy_vessel_v2): learned healthy-vessel reconstruction   results ->", OUT2); log("=" * 90)
    log("device:", DEV)
    vols = sorted({os.path.dirname(d.rstrip("/")) for d in glob.glob(os.path.join(DATA, "**", "DICOM/"), recursive=True)}, key=os.path.basename)
    vols = [v for v in vols if "__MACOSX" not in v]
    metas = {}
    for v in vols:
        m = preprocess(v, CACHE, DRIVE_CACHE); metas[m["name"]] = m
    names = sorted(metas)
    folds = json.load(open(os.path.join(OUT1, "folds.json")))
    strat = P2["LUMEN_STRATEGY"]; pred_dir = os.path.join(OUT1, "preds", strat); cal_ok = True
    names = [n for n in names if os.path.exists(os.path.join(pred_dir, n + ".npz"))]
    log(f"lumen from test-fold predictions of {strat} ({len(names)} patients)")

    Dv = {}
    for n in names:
        f = os.path.join(OUT2, "xsec", f"{n}_{strat}.npz")
        if not npz_ok(f):
            t0 = time.time(); d = p2_xsections(n, metas[n], CACHE, pred_dir, cal_ok); save_npz(f, **d)
            log(f"{n}: {len(d['seg'])} cross-sections ({time.time() - t0:.0f} s)")
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        d["xn"], d["lumen_hu"] = p2_norm(d["hu"], d["lum"]); d["ctx"] = p2_context_index(d)
        Dv[n] = d
    def stack(nlist, ctx_mm):
        off = 0; D = {k: [] for k in ["xn", "lum", "healthy", "ctx"]}
        for n in nlist:
            d = Dv[n]; D["xn"].append(d["xn"]); D["lum"].append(d["lum"]); D["healthy"].append(p2_healthy_mask(d, ctx_mm))
            D["ctx"].append(p2_context_index(d, ctx_mm) + off); off += len(d["xn"])
        return {k: np.concatenate(v) for k, v in D.items()}

    def model_for(nlist, ctx_name, ckpt, iters, f):
        cm = P2["CTX_CANDIDATES"][ctx_name]
        return p2_train(f, stack(nlist, cm), ckpt, cm, iters)

    sel_rows, chosen, Ts, examples = [], {}, [], []
    for f in sorted(set(folds[n] for n in names)):
        tr = [n for n in names if folds[n] != f]; te = [n for n in names if folds[n] == f]
        by_v = {}
        for n in tr:
            by_v.setdefault(vendor_of(metas[n]), []).append(n)
        inner = {n: k % 2 for lst in by_v.values() for k, n in enumerate(sorted(lst))}
        res = {}
        for cname, cm in P2["CTX_CANDIDATES"].items():
            for k in [0, 1]:
                itr = [n for n in tr if inner[n] != k]; iva = [n for n in tr if inner[n] == k]
                mdl = model_for(itr, cname, os.path.join(OUT2, "ckpt", f"inner_{strat}_fold{f}_{cname}_k{k}.pt"), P2["INNER_ITERS"], f)
                for thr in P2["TWO_PASS_THR"]:
                    for n in iva:
                        Tq, _, _ = p2_run_config(mdl, Dv[n], cm, thr, n, f)
                        Sq_ = p2_segment_table(Tq).dropna(subset=["qca"])
                        res.setdefault((cname, thr), []).extend(np.abs(Sq_.sten_learned - Sq_.qca).tolist())
                del mdl
        for (cname, thr), e in res.items():
            sel_rows.append(dict(fold=f, context=cname, two_pass_thr=thr, inner_mae=float(np.mean(e)), n=len(e)))
        best = min(res, key=lambda k: np.mean(res[k])); chosen[f] = best
        log(f"fold {f}: inner CV chose context '{best[0]}', second pass {best[1]} (inner MAE {np.mean(res[best]):.1f})")
        m1 = model_for(tr, "near", os.path.join(OUT2, "ckpt", f"healthy_{strat}_fold{f}.pt"), P2["ITERS"], f)
        m2 = m1 if best[0] == "near" else model_for(tr, best[0], os.path.join(OUT2, "ckpt", f"healthy_{strat}_{best[0]}_fold{f}.pt"), P2["ITERS"], f)
        for n in te:
            T1, _, _ = p2_run_config(m1, Dv[n], P2["CTX_CANDIDATES"]["near"], None, n, f)
            T, hx, hl = p2_run_config(m2, Dv[n], P2["CTX_CANDIDATES"][best[0]], best[1], n, f)
            T["sten_v1"] = T1.sten_learned.values; T["d_healthy_v1"] = T1.d_healthy_m.values
            T["plaque_area_v1"] = T1.plaque_area_learned.values; T["score_combined_v1"] = T1.score_combined.values
            T.to_csv(os.path.join(OUT2, "tables", f"points_{n}.csv"), index=False); Ts.append(T)
            for pt in [1, 2, 3]:
                c = T[(T.ptype == pt)].sort_values("sten_learned", ascending=False).head(1)
                for i in c.index:
                    examples.append(dict(xn=Dv[n]["xn"][i], hx=hx[i], hl=hl[i], lum=Dv[n]["lum"][i] / 255.0,
                                         label=f"{n} seg{int(T.segment[i])} {PLAQUE.get(str(pt), '')} {T.sten_learned[i]:.0f}%"))
            log(f"  {n}: healthy-vessel reconstruction done (v1 + v2)")
        del m1, m2
    T = pd.concat(Ts, ignore_index=True); T.to_csv(os.path.join(OUT2, "tables", "points_all.csv"), index=False)
    pd.DataFrame(sel_rows).to_csv(os.path.join(OUT2, "tables", "inner_cv_selection.csv"), index=False)

    rep = [f"PAPER 2 - learned healthy-vessel reconstruction   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"lumen/calcium from {strat} test-fold predictions; {len(names)} patients; folds = stenosis pipeline folds",
           "v1 = fixed design (context 3-6 mm, one pass); v2 = context design + lesion-aware second pass chosen per fold by",
           "inner CV on the training patients (lowest segment MAE vs QCA); classic = robust linear fit (hand-crafted)", ""]
    rep.append("Chosen per fold (inner CV, training patients only): " +
               ", ".join(f"fold {f}: context '{c[0]}' {P2['CTX_CANDIDATES'][c[0]]} mm, second pass {c[1]}" for f, c in chosen.items()))
    rep.append("")
    free = T.lesion == 0
    rep.append("A. Lesion detection, cross-section level: AUC (annotated lesion vs lesion-free cross-sections)")
    rep.append(f"   {'plaque type':16s} {'n pos':>6s} {'v2':>7s} {'v1':>7s} {'classic':>8s} {'HU def':>7s} {'comb v2':>8s}  v2-classic (95% CI)        v2-v1 (95% CI)")
    for pt, lab in [(None, "any"), (1, "non-calcified"), (2, "calcified"), (3, "mixed")]:
        pos = (T.lesion > 0) if pt is None else (T.ptype == pt)
        sel = pos | free; Tt = T[sel]; y = pos[sel]
        aucs = [p2_auc(Tt[s], y) for s in ["sten_learned", "sten_v1", "sten_classic", "hu_deficit", "score_combined"]]
        c1 = p2_boot_auc_diff(Tt, y, "sten_learned", "sten_classic", P2["NBOOT"]); c2 = p2_boot_auc_diff(Tt, y, "sten_learned", "sten_v1", P2["NBOOT"])
        rep.append(f"   {lab:16s} {int(y.sum()):6d} {aucs[0]:7.3f} {aucs[1]:7.3f} {aucs[2]:8.3f} {aucs[3]:7.3f} {aucs[4]:8.3f}  "
                   f"{aucs[0] - aucs[2]:+.3f} ({c1[0]:+.3f} to {c1[1]:+.3f})  {aucs[0] - aucs[1]:+.3f} ({c2[0]:+.3f} to {c2[1]:+.3f})")
    rep.append("")
    rep.append("B. Lesion level (cut-off on the other folds; a lesion is detected if any cross-section exceeds it)")
    Tl = T.copy(); Tl["y"] = Tl.lesion > 0
    for sc in ["sten_learned", "sten_v1", "sten_classic", "score_combined", "score_combined_v1"]:
        det, cuts = p2_nested_cut(Tl, sc, Tl.y)
        Tl["det"] = det
        les = Tl[Tl.lesion > 0].groupby(["volume", "segment", "lesion"]).agg(det=("det", "max"), ptype=("ptype", "max"))
        fpp = Tl[~Tl.y].det.mean()
        parts = [f"{PLAQUE.get(str(p), p)} {int(les[les.ptype == p].det.sum())}/{int((les.ptype == p).sum())}" for p in [1, 2, 3]]
        rep.append(f"   {sc.replace('sten_learned', 'sten_v2').replace('score_combined_v1', 'combined_v1').replace('score_combined', 'combined_v2'):14s} "
                   f"lesions detected {int(les.det.sum())}/{len(les)} ({', '.join(parts)}); lesion-free cross-sections flagged {fpp * 100:.1f}%")

    S = p2_segment_table(T); S.to_csv(os.path.join(OUT2, "tables", "segments.csv"), index=False)
    Sq = S.dropna(subset=["qca"])
    rep += ["", f"C. Segment stenosis vs QCA (n = {len(Sq)} segments; end {P2['END_MM']} mm, median window {P2['WIN']}, "
            f"reference >= {P2['MIN_REF_MM']} mm; cut-off nested)"]
    for m, lab in [("learned", "v2"), ("v1", "v1"), ("classic", "classic")]:
        det, cuts = p2_nested_cut(Sq, f"sten_{m}", Sq.qca >= CFG["SIG_QCA"])
        b = binary_stats(det.values, (Sq.qca >= CFG["SIG_QCA"]).values)
        rep.append(f"   {lab:8s} Spearman {stats.spearmanr(Sq[f'sten_{m}'], Sq.qca)[0]:.3f}  MAE {np.mean(np.abs(Sq[f'sten_{m}'] - Sq.qca)):.1f}  "
                   f"bias {np.mean(Sq[f'sten_{m}'] - Sq.qca):+.1f}  sens {b['sens']:.2f} ({wilson(b['TP'], b['TP'] + b['FN'])})  "
                   f"spec {b['spec']:.2f} ({wilson(b['TN'], b['TN'] + b['FP'])})  PPV {b['ppv']:.2f}  "
                   f"kappa(CTA) {kappa_linear(np.digitize(Sq[f'sten_{m}'], GRADE_EDGES), Sq.cta_grade):.3f}")
    for a_, b_ in [("learned", "classic"), ("learned", "v1")]:
        ea, eb = np.abs(Sq[f"sten_{a_}"] - Sq.qca), np.abs(Sq[f"sten_{b_}"] - Sq.qca)
        if len(Sq) > 5 and np.any(ea != eb):
            rep.append(f"   paired Wilcoxon on absolute error ({a_.replace('learned', 'v2')} vs {b_}): p = {stats.wilcoxon(ea, eb).pvalue:.3f}")
    sev = Sq[Sq.qca >= 70]
    if len(sev):
        rep.append(f"   severe (QCA >= 70 %, n = {len(sev)}): mean measured v2 {sev.sten_learned.mean():.0f} %, v1 {sev.sten_v1.mean():.0f} %, "
                   f"classic {sev.sten_classic.mean():.0f} %, QCA {sev.qca.mean():.0f} %")

    C = p2_contour_eval(T, metas, names); C.to_csv(os.path.join(OUT2, "tables", "plaque_area_sections.csv"), index=False)
    rep += ["", "D. Plaque area at the observers' cross-sections (reference: interpolated lesion-free observer area - observer lumen)"]
    for lab, Cm in [("all lesion sections", C[C.lesion > 0] if len(C) else C), ("non-calcified", C[C.ptype == 1] if len(C) else C),
                    ("lesion-free (should be ~0)", C[C.lesion == 0] if len(C) else C)]:
        if len(Cm) < 3:
            rep.append(f"   {lab}: too few sections ({len(Cm)})"); continue
        parts = []
        for m, ml in [("learned", "v2"), ("v1", "v1"), ("classic", "classic")]:
            sp = stats.spearmanr(Cm[m], Cm.ref_plaque)[0] if Cm.ref_plaque.std() > 0 else np.nan
            parts.append(f"{ml}: MAE {np.mean(np.abs(Cm[m] - Cm.ref_plaque)):.2f}, r {sp:.2f}, mean {Cm[m].mean():.2f}")
        rep.append(f"   {lab:28s} n={len(Cm):4d} (ref mean {Cm.ref_plaque.mean():.2f} mm2)  " + " | ".join(parts))

    open(os.path.join(OUT2, "report.txt"), "w").write("\n".join(rep)); print("\n".join(rep))
    p2_figures(OUT2, T, S, C, examples)
    json.dump(dict(P2=P2, lumen_strategy=strat), open(os.path.join(OUT2, "config.json"), "w"), indent=1)
    zp = os.path.join("/content" if IN_COLAB else OUT2, f"PAPER2_v2_plaque_results_{time.strftime('%Y%m%d_%H%M')}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OUT2, sub, "*")):
                if not os.path.basename(fp).startswith("points_dataset"):
                    z.write(fp, os.path.join(sub, os.path.basename(fp)))
        for fp in ["report.txt", "config.json"]:
            z.write(os.path.join(OUT2, fp), fp)
    keep = os.path.join(OUT2, "downloads"); os.makedirs(keep, exist_ok=True)
    shutil.copy(zp, os.path.join(keep, os.path.basename(zp)))
    log("results zip:", os.path.basename(zp), "| also saved in", keep)
    if IN_COLAB:
        from google.colab import files
        try:
            files.download(zp)
        except Exception as e:
            log(f"automatic download blocked by the browser ({e}); get the zip from Drive: {keep}")


P3 = dict(
    TAG="PAPER2_v3_transformer_classifier_masked",
    OUT_NAME="rotterdam_plaque_v3",
    T_DMODEL=96, T_LAYERS=2, T_HEADS=4, T_ITERS=3000, T_BATCH=8, T_LR=3e-4, T_MAXLEN=320, T_REG_W=1.0,
    G_MAX_ITER=300,
    M_DMODEL=64, M_LAYERS=2, M_HEADS=4, M_ITERS=3000, M_BATCH=32, M_LR=5e-4, M_SPAN_MM=5.0,
    SEED=0,
)
FEATS = ["d_act_m", "d_healthy_m", "d_classic", "sten_learned", "sten_classic", "hu_deficit", "cal_area",
         "area_act", "area_healthy"]
CLASSES = ["none", "non-calcified", "calcified", "mixed"]


def v3_features(model, D, n, f, cache):
    if os.path.exists(cache + ".csv") and npz_ok(cache + ".npz"):
        return pd.read_csv(cache + ".csv"), np.load(cache + ".npz")["hx"]
    T, hx, _ = p2_run_config(model, D, P2["CTX_CANDIDATES"]["near"], None, n, f)
    T.to_csv(cache + ".csv", index=False); save_npz(cache + ".npz", hx=hx.astype(np.float16))
    return T, hx.astype(np.float16)


def v3_segments(D, T, hx, vol):
    out = []
    for sid in pd.unique(D["seg"]):
        m = np.where(D["seg"] == sid)[0]
        img = np.stack([D["xn"][m], D["lum"][m].astype(np.float32) / 255.0, hx[m].astype(np.float32)], 1).astype(np.float16)
        out.append(dict(vol=vol, seg=int(sid), idx=m, img=img, feat=T.loc[m, FEATS].fillna(0).values.astype(np.float32),
                        y=np.clip(D["ptype"][m], 0, 3).astype(np.int64), les=D["les"][m], s=D["s"][m].astype(np.float32),
                        qca=float(D["qca"][m[0]])))
    return out


def sinus(s, d):
    i = torch.arange(d // 2, device=s.device, dtype=torch.float32)
    w = 1.0 / (200.0 ** (2 * i / d))
    a = s[..., None] * w
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class SegTransformer(nn.Module):
    def __init__(self, nf, d=96, layers=2, heads=4, ch=16):
        super().__init__()
        def c(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.01, True))
        self.cnn = nn.Sequential(c(3, ch), c(ch, 2 * ch), c(2 * ch, 4 * ch), c(4 * ch, 4 * ch), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(4 * ch, d // 2))
        self.fp = nn.Sequential(nn.Linear(nf, d // 2), nn.LeakyReLU(0.01))
        self.segemb = nn.Embedding(19, d)
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(lay, layers)
        self.cls = nn.Linear(d, 4); self.att = nn.Linear(d, 1); self.reg = nn.Linear(d, 1); self.d = d

    def forward(self, img, feat, seg, s, valid):
        B, L = feat.shape[:2]
        e = self.cnn(img.reshape(B * L, *img.shape[2:])).reshape(B, L, -1)
        h = torch.cat([e, self.fp(feat)], -1) + sinus(s, self.d) + self.segemb(seg)[:, None]
        h = self.tr(h, src_key_padding_mask=~valid)
        a = self.att(h)[..., 0].masked_fill(~valid, -1e4).softmax(-1)
        pooled = (a[..., None] * h).sum(1)
        return self.cls(h), torch.sigmoid(self.reg(pooled))[:, 0] * 100


class ProfileTransformer(nn.Module):
    def __init__(self, nin=4, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(nin, d); self.segemb = nn.Embedding(19, d); self.d = d
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(lay, layers); self.out = nn.Linear(d, 1)

    def forward(self, x, seg, s, valid):
        h = self.inp(x) + sinus(s, self.d) + self.segemb(seg)[:, None]
        return F.softplus(self.out(self.tr(h, src_key_padding_mask=~valid))[..., 0])


def v3_pad(seqs, maxlen, with_img=True):
    L = min(max(len(q["y"]) for q in seqs), maxlen); B = len(seqs)
    out = dict(feat=np.zeros((B, L, len(FEATS)), np.float32), y=np.full((B, L), -1, np.int64), s=np.zeros((B, L), np.float32),
               valid=np.zeros((B, L), bool), seg=np.array([q["seg"] for q in seqs]), qca=np.array([q["qca"] for q in seqs], np.float32))
    if with_img:
        out["img"] = np.zeros((B, L) + seqs[0]["img"].shape[1:], np.float32)
    for b, q in enumerate(seqs):
        n = min(len(q["y"]), L)
        out["feat"][b, :n] = q["featn"][:n]; out["y"][b, :n] = q["y"][:n]; out["s"][b, :n] = q["s"][:n]; out["valid"][b, :n] = True
        if with_img:
            out["img"][b, :n] = q["img"][:n]
    return out


def v3_train_transformer(train_seqs, ckpt, f):
    model = SegTransformer(len(FEATS), P3["T_DMODEL"], P3["T_LAYERS"], P3["T_HEADS"]).to(DEV)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEV)); return model
    rng = np.random.default_rng(P3["SEED"] + f); torch.manual_seed(P3["SEED"] + f)
    cnt = np.bincount(np.concatenate([q["y"] for q in train_seqs]), minlength=4).astype(float)
    w = torch.tensor(np.clip(cnt.sum() / (4 * np.maximum(cnt, 1)), 0.2, 10), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=P3["T_LR"], weight_decay=1e-4); model.train(); t0 = time.time(); run = []
    for it in range(P3["T_ITERS"]):
        for g in opt.param_groups:
            g["lr"] = P3["T_LR"] * min(1, (it + 1) / 200) * (1 - it / P3["T_ITERS"]) ** 0.9
        batch = [train_seqs[i] for i in rng.integers(len(train_seqs), size=P3["T_BATCH"])]
        P = v3_pad(batch, P3["T_MAXLEN"])
        k = int(rng.integers(4)); P["img"] = np.ascontiguousarray(np.rot90(P["img"], k, axes=(3, 4)))
        if rng.integers(2):
            P["img"] = np.ascontiguousarray(P["img"][..., ::-1])
        tt = {kk: torch.from_numpy(v).to(DEV) for kk, v in P.items()}
        logits, reg = model(tt["img"], tt["feat"], tt["seg"], tt["s"], tt["valid"])
        loss = F.cross_entropy(logits.reshape(-1, 4), tt["y"].reshape(-1), weight=w, ignore_index=-1)
        hq = torch.isfinite(tt["qca"])
        if hq.any():
            loss = loss + P3["T_REG_W"] * F.smooth_l1_loss(reg[hq] / 100, tt["qca"][hq] / 100)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); run.append(loss.item())
        if (it + 1) % 500 == 0:
            log(f"  transformer fold {f}: it {it + 1}/{P3['T_ITERS']} loss {np.mean(run[-500:]):.4f} ({(time.time() - t0) / (it + 1):.3f} s/it)")
    torch.save(model.state_dict(), ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    return model


@torch.no_grad()
def v3_predict_transformer(model, seqs):
    model.eval(); res = []
    for q in seqs:
        P = v3_pad([q], 10 ** 6); tt = {k: torch.from_numpy(v).to(DEV) for k, v in P.items()}
        logits, reg = model(tt["img"], tt["feat"], tt["seg"], tt["s"], tt["valid"])
        res.append((logits.softmax(-1)[0].cpu().numpy(), float(reg[0])))
    return res


def v3_profile_tokens(q):
    fi = {k: i for i, k in enumerate(FEATS)}
    return np.stack([q["feat"][:, fi["d_act_m"]] / 4.0, q["feat"][:, fi["area_act"]] / 10.0,
                     q["feat"][:, fi["cal_area"]] / 5.0, np.zeros(len(q["y"]), np.float32)], 1).astype(np.float32)


def v3_train_profile(train_seqs, ckpt, f):
    model = ProfileTransformer(4, P3["M_DMODEL"], P3["M_LAYERS"], P3["M_HEADS"]).to(DEV)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEV)); return model
    rng = np.random.default_rng(P3["SEED"] + 10 + f); torch.manual_seed(P3["SEED"] + 10 + f)
    half = int(round(P3["M_SPAN_MM"] / 2 / P2["STEP"]))
    pool = []
    for qi, q in enumerate(train_seqs):
        if np.nan_to_num(q["qca"]) >= CFG["SIG_QCA"]:
            continue
        les = q["les"] > 0
        for c in range(half, len(les) - half):
            if not les[c - half:c + half + 1].any():
                pool.append((qi, c))
    log(f"  masked profile model fold {f}: {len(pool)} lesion-free training spans")
    opt = torch.optim.AdamW(model.parameters(), lr=P3["M_LR"], weight_decay=1e-4); model.train(); t0 = time.time(); run = []
    for it in range(P3["M_ITERS"]):
        for g in opt.param_groups:
            g["lr"] = P3["M_LR"] * min(1, (it + 1) / 200) * (1 - it / P3["M_ITERS"]) ** 0.9
        pick = [pool[i] for i in rng.integers(len(pool), size=P3["M_BATCH"])]
        L = min(max(len(train_seqs[qi]["y"]) for qi, _ in pick), P3["T_MAXLEN"])
        X = np.zeros((len(pick), L, 4), np.float32); S = np.zeros((len(pick), L), np.float32); V = np.zeros((len(pick), L), bool)
        Y = np.zeros((len(pick), L), np.float32); M = np.zeros((len(pick), L), bool); SG = np.zeros(len(pick), np.int64)
        for b, (qi, c) in enumerate(pick):
            q = train_seqs[qi]; tok = v3_profile_tokens(q); n = len(tok)
            st = 0 if n <= L else int(np.clip(c - L // 2, 0, n - L)); en = st + min(n, L); cc = c - st
            tok = tok[st:en]; target = tok[:, 0].copy()
            mk = np.zeros(en - st, bool); mk[max(cc - half, 0):cc + half + 1] = True
            if rng.random() < 0.3:
                c2 = int(rng.integers(en - st)); mk[max(c2 - half, 0):c2 + half + 1] = True
            tok[mk, :3] = 0; tok[mk, 3] = 1
            X[b, :en - st] = tok; S[b, :en - st] = q["s"][st:en]; V[b, :en - st] = True; Y[b, :en - st] = target
            M[b, max(cc - half, 0):cc + half + 1] = True; SG[b] = q["seg"]
        t = lambda a: torch.from_numpy(a).to(DEV)
        pred = model(t(X), t(SG), t(S), t(V))
        loss = (torch.abs(pred - t(Y)) * t(M)).sum() / t(M).sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); run.append(loss.item())
        if (it + 1) % 500 == 0:
            log(f"  masked profile fold {f}: it {it + 1}/{P3['M_ITERS']} loss {np.mean(run[-500:]):.4f} ({(time.time() - t0) / (it + 1):.3f} s/it)")
    torch.save(model.state_dict(), ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    return model


@torch.no_grad()
def v3_predict_profile(model, q):
    model.eval(); tok = v3_profile_tokens(q); n = len(tok); half = int(round(P3["M_SPAN_MM"] / 2 / P2["STEP"])); out = np.zeros(n)
    for i0 in range(0, n, 64):
        cs = list(range(i0, min(i0 + 64, n))); X = np.repeat(tok[None], len(cs), 0)
        for b, c in enumerate(cs):
            X[b, max(c - half, 0):c + half + 1, :3] = 0; X[b, max(c - half, 0):c + half + 1, 3] = 1
        t = lambda a: torch.from_numpy(a).to(DEV)
        pr = model(t(X), t(np.full(len(cs), q["seg"])), t(np.repeat(q["s"][None], len(cs), 0)), t(np.ones((len(cs), n), bool)))
        out[cs] = pr.cpu().numpy()[np.arange(len(cs)), cs] * 4.0
    return out


def v3_gbm_point_features(T):
    X = T[FEATS].fillna(0).copy()
    for c in ["sten_learned", "hu_deficit", "cal_area", "sten_classic"]:
        for w in [5, 11]:
            g = T.groupby(["volume", "segment"])[c]
            X[f"{c}_max{w}"] = g.transform(lambda v: v.rolling(w, center=True, min_periods=1).max()).fillna(0)
            X[f"{c}_mean{w}"] = g.transform(lambda v: v.rolling(w, center=True, min_periods=1).mean()).fillna(0)
    X["segment"] = T.segment.values
    X["rel_pos"] = T.groupby(["volume", "segment"]).s.transform(lambda v: v / max(v.max(), 1e-3)).values
    return X


def v3_gbm_segment_features(T):
    rows = []
    for (v, sid), g in T.groupby(["volume", "segment"], sort=False):
        s = g.s.values; inner = (s >= P2["END_MM"]) & (s <= s[-1] - P2["END_MM"]); gi = g[inner] if inner.any() else g
        rows.append(dict(volume=v, segment=sid, qca=g.qca.iloc[0], length=s[-1],
                         sl_max=gi.sten_learned.max(), sl_mean=gi.sten_learned.mean(), sc_max=gi.sten_classic.max(),
                         hu_max=gi.hu_deficit.max(), hu_mean=gi.hu_deficit.mean(), cal_max=gi.cal_area.max(), cal_sum=gi.cal_area.sum(),
                         dmin=gi.d_act_m.min(), dh_mean=gi.d_healthy_m.mean(), frac30=float((gi.sten_learned > 30).mean())))
    return pd.DataFrame(rows)


def v3_segment_stenosis(s, d_act, d_ref):
    inner = (s >= P2["END_MM"]) & (s <= s[-1] - P2["END_MM"])
    ref = ndimage.median_filter(d_ref, size=P2["WIN"], mode="nearest")
    st = np.clip(1 - d_act / np.where(ref > 0, ref, np.nan), 0, 1) * 100
    el = inner & (d_act > 0) & (ref >= P2["MIN_REF_MM"]) & np.isfinite(st)
    return (float(np.nanmax(st[el])) if el.any() else 0.0), st


def main_v3():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        ZIP = os.path.join("/content/drive/MyDrive", CFG["ZIP_NAME"])
        if not os.path.exists(ZIP):
            hits = glob.glob("/content/drive/MyDrive/**/" + CFG["ZIP_NAME"], recursive=True)
            if not hits:
                sys.exit(f"'{CFG['ZIP_NAME']}' not found in MyDrive.")
            ZIP = hits[0]
        DATA = "/content/rotterdam_centreline"; CACHE = "/content/rs_cache"
        OUT1 = os.path.join("/content/drive/MyDrive", CFG["OUT_NAME"]); OUT2 = os.path.join("/content/drive/MyDrive", P2["OUT_NAME"])
        OUT3 = os.path.join("/content/drive/MyDrive", P3["OUT_NAME"])
        if not os.path.exists(DATA):
            log("unzipping", ZIP)
            with zipfile.ZipFile(ZIP) as z:
                z.extractall(DATA)
    else:
        DATA, OUT1, OUT2, OUT3 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; CACHE = os.path.join(OUT1, "local_cache")
    DRIVE_CACHE = os.path.join(os.path.dirname(OUT1.rstrip("/")), CFG["OUT_NAME"] + "_preprocessed")
    for d in ["feats", "ckpt", "tables", "figures", "downloads"]:
        os.makedirs(os.path.join(OUT3, d), exist_ok=True)
    for d in ["xsec", "ckpt"]:
        os.makedirs(os.path.join(OUT2, d), exist_ok=True)
    log("=" * 90); log(f"{P3['TAG']}: transformer + gradient boosting + masked profile transformer   results -> {OUT3}"); log("=" * 90)
    log("device:", DEV)
    vols = sorted({os.path.dirname(d.rstrip("/")) for d in glob.glob(os.path.join(DATA, "**", "DICOM/"), recursive=True)}, key=os.path.basename)
    metas = {}
    for v in [v for v in vols if "__MACOSX" not in v]:
        m = preprocess(v, CACHE, DRIVE_CACHE); metas[m["name"]] = m
    names = sorted(metas); folds = json.load(open(os.path.join(OUT1, "folds.json")))
    strat = P2["LUMEN_STRATEGY"]; pred_dir = os.path.join(OUT1, "preds", strat); cal_ok = True
    names = [n for n in names if os.path.exists(os.path.join(pred_dir, n + ".npz"))]
    Dv = {}
    for n in names:
        fx = os.path.join(OUT2, "xsec", f"{n}_{strat}.npz")
        if not npz_ok(fx):
            save_npz(fx, **p2_xsections(n, metas[n], CACHE, pred_dir, cal_ok)); log(f"{n}: cross-sections")
        with np.load(fx) as z:
            d = {k: z[k] for k in z.files}
        d["xn"], _ = p2_norm(d["hu"], d["lum"]); d["ctx"] = p2_context_index(d); Dv[n] = d
    near = P2["CTX_CANDIDATES"]["near"]

    def healthy_model(nlist, ckpt, iters, f):
        off = 0; D = {k: [] for k in ["xn", "lum", "healthy", "ctx"]}
        for n in nlist:
            d = Dv[n]; D["xn"].append(d["xn"]); D["lum"].append(d["lum"]); D["healthy"].append(p2_healthy_mask(d, near))
            D["ctx"].append(p2_context_index(d, near) + off); off += len(d["xn"])
        return p2_train(f, {k: np.concatenate(v) for k, v in D.items()}, ckpt, near, iters)

    Tall, Sall, Lall = [], [], []
    for f in sorted(set(folds[n] for n in names)):
        tr = [n for n in names if folds[n] != f]; te = [n for n in names if folds[n] == f]
        log(f"=== fold {f}: train {len(tr)} patients, test {te}")
        by_v = {}
        for n in tr:
            by_v.setdefault(vendor_of(metas[n]), []).append(n)
        inner = {n: k % 2 for lst in by_v.values() for k, n in enumerate(sorted(lst))}
        feats = {}
        for k in [0, 1]:
            grp = [n for n in tr if inner[n] == k]
            mdl = healthy_model([n for n in tr if inner[n] != k], os.path.join(OUT2, "ckpt", f"inner_{strat}_fold{f}_near_k{k}.pt"), P2["INNER_ITERS"], f)
            for n in grp:
                feats[n] = v3_features(mdl, Dv[n], n, f, os.path.join(OUT3, "feats", f"fold{f}_train_{n}"))
            del mdl
        mdl = healthy_model(tr, os.path.join(OUT2, "ckpt", f"healthy_{strat}_fold{f}.pt"), P2["ITERS"], f)
        for n in te:
            feats[n] = v3_features(mdl, Dv[n], n, f, os.path.join(OUT3, "feats", f"fold{f}_test_{n}"))
        del mdl
        seqs = {n: v3_segments(Dv[n], feats[n][0], feats[n][1], n) for n in tr + te}
        mu = np.concatenate([q["feat"] for n in tr for q in seqs[n]]).mean(0)
        sd = np.concatenate([q["feat"] for n in tr for q in seqs[n]]).std(0) + 1e-6
        for n in tr + te:
            for q in seqs[n]:
                q["featn"] = ((q["feat"] - mu) / sd).astype(np.float32)
        trs = [q for n in tr for q in seqs[n]]; tes = [(n, q) for n in te for q in seqs[n]]
        tm = v3_train_transformer(trs, os.path.join(OUT3, "ckpt", f"transformer_{strat}_fold{f}.pt"), f)
        tp = v3_predict_transformer(tm, [q for _, q in tes]); del tm
        pm = v3_train_profile(trs, os.path.join(OUT3, "ckpt", f"profile_{strat}_fold{f}.pt"), f)
        Ttr = pd.concat([feats[n][0] for n in tr], ignore_index=True)
        Xtr = v3_gbm_point_features(Ttr); ytr = np.clip(Ttr.ptype.values, 0, 3)
        gc = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr, ytr)
        Str = v3_gbm_segment_features(Ttr).dropna(subset=["qca"]); fcols = [c for c in Str.columns if c not in ("volume", "qca")]
        gr = HistGradientBoostingRegressor(max_iter=P3["G_MAX_ITER"], random_state=P3["SEED"]).fit(Str[fcols], Str.qca)
        for n in te:
            T = feats[n][0].copy()
            pg = gc.predict_proba(v3_gbm_point_features(T)); pg = np.column_stack([pg[:, list(gc.classes_).index(c)] if c in gc.classes_ else np.zeros(len(T)) for c in range(4)])
            T[[f"pg_{c}" for c in range(4)]] = pg
            T[[f"pt_{c}" for c in range(4)]] = np.nan; T["d_ref_masked"] = np.nan; T["sten_masked"] = np.nan
            segrows = []
            Sg = v3_gbm_segment_features(T); Sg["sten_gbm"] = np.clip(gr.predict(Sg[fcols]), 0, 100)
            for (nn_, q), (probs, reg) in zip([x for x in tes if x[0] == n], [p for x, p in zip(tes, tp) if x[0] == n]):
                T.loc[q["idx"], [f"pt_{c}" for c in range(4)]] = probs
                dref = v3_predict_profile(pm, q); T.loc[q["idx"], "d_ref_masked"] = dref
                smax, st = v3_segment_stenosis(q["s"], T.loc[q["idx"], "d_act_m"].values, dref); T.loc[q["idx"], "sten_masked"] = st
                g = T.loc[q["idx"]]
                v1max, _ = v3_segment_stenosis(q["s"], g.d_act_m.values, g.d_healthy_m.values)
                clmax, _ = v3_segment_stenosis(q["s"], g.d_act_m.values, g.d_classic.values)
                segrows.append(dict(volume=n, fold=f, segment=q["seg"], qca=q["qca"], cta_grade=int(g.grade.max()),
                                    ptypes=" ".join(str(x) for x in sorted(set(g.ptype) - {0})), sten_transformer=reg,
                                    sten_gbm=float(Sg[Sg.segment == q["seg"]].sten_gbm.iloc[0]), sten_masked=smax,
                                    sten_v1=v1max, sten_classic=clmax))
            T["p_lesion_transformer"] = 1 - T.pt_0; T["p_lesion_gbm"] = 1 - T.pg_0
            Tall.append(T); Sall.append(pd.DataFrame(segrows))
            T.to_csv(os.path.join(OUT3, "tables", f"points_{n}.csv"), index=False)
            log(f"  {n}: predictions done")
        del pm
    T = pd.concat(Tall, ignore_index=True); S = pd.concat(Sall, ignore_index=True)
    T.to_csv(os.path.join(OUT3, "tables", "points_all.csv"), index=False); S.to_csv(os.path.join(OUT3, "tables", "segments.csv"), index=False)

    rep = [f"{P3['TAG']}   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"lumen/calcium from {strat}; {len(names)} patients; patient-level folds of the stenosis pipeline; hyper-parameters fixed in advance",
           "methods: transformer = segment transformer (CNN tokens + healthy-reference features); gbm = gradient boosting;",
           "         masked = masked profile transformer reference; v1 = learned healthy CNN reference; classic = linear fit", ""]
    T["sten_v1"] = T.sten_learned
    scores = [("transformer", "p_lesion_transformer"), ("gbm", "p_lesion_gbm"), ("masked", "sten_masked"),
              ("v1", "sten_v1"), ("classic", "sten_classic"), ("combined_v1", "score_combined")]
    free = T.lesion == 0
    rep.append("A. Lesion detection, cross-section level: AUC; difference vs v1 with 95% CI (patient bootstrap)")
    rep.append("   " + f"{'plaque type':15s} {'n':>5s} " + " ".join(f"{m:>11s}" for m, _ in scores))
    for pt, lab in [(None, "any"), (1, "non-calcified"), (2, "calcified"), (3, "mixed")]:
        pos = (T.lesion > 0) if pt is None else (T.ptype == pt)
        sel = pos | free; Tt = T[sel].copy(); y = pos[sel]
        au = [p2_auc(Tt[c].fillna(0), y) for _, c in scores]
        rep.append("   " + f"{lab:15s} {int(y.sum()):5d} " + " ".join(f"{a:11.3f}" for a in au))
        for m, c in scores[:3]:
            Tt[c] = Tt[c].fillna(0)
            ci = p2_boot_auc_diff(Tt, y, c, "sten_v1", P2["NBOOT"])
            rep.append(f"      {m} - v1: {au[[x[0] for x in scores].index(m)] - au[3]:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f})")
    rep += ["", "B. Lesion level (nested cut-off; detected if any cross-section of the lesion exceeds it)"]
    Tl = T.copy(); Tl["y"] = Tl.lesion > 0
    for m, c in scores:
        Tl[c] = Tl[c].fillna(0); det, _ = p2_nested_cut(Tl, c, Tl.y); Tl["det"] = det
        les = Tl[Tl.y].groupby(["volume", "segment", "lesion"]).agg(det=("det", "max"), ptype=("ptype", "max"))
        parts = [f"{CLASSES[p]} {int(les[les.ptype == p].det.sum())}/{int((les.ptype == p).sum())}" for p in [1, 2, 3]]
        rep.append(f"   {m:12s} detected {int(les.det.sum())}/{len(les)} ({', '.join(parts)}); lesion-free cross-sections flagged {Tl[~Tl.y].det.mean() * 100:.1f}%")
    rep += ["", "C. Plaque type of the annotated lesions (lesion level: class with the highest summed probability)"]
    LES = T[T.lesion > 0].groupby(["volume", "segment", "lesion"])
    for m, pre in [("transformer", "pt_"), ("gbm", "pg_")]:
        rows = []
        for _, g in LES:
            pr = g[[f"{pre}{c}" for c in [1, 2, 3]]].sum().values; rows.append((int(g.ptype.max()), 1 + int(np.argmax(pr))))
        yt, yp = np.array(rows).T
        cm = pd.crosstab(pd.Series([CLASSES[a] for a in yt], name="true"), pd.Series([CLASSES[b] for b in yp], name="predicted"))
        rep.append(f"   {m}: accuracy {np.mean(yt == yp):.3f} (n = {len(yt)} lesions; chance ~{max(np.bincount(yt)[1:]) / len(yt):.2f})")
        rep += ["      " + l for l in cm.to_string().splitlines()]
    Sq = S.dropna(subset=["qca"])
    rep += ["", f"D. Segment stenosis vs QCA (n = {len(Sq)} segments; nested cut-off for >= {CFG['SIG_QCA']:.0f} %)"]
    for m in ["transformer", "gbm", "masked", "v1", "classic"]:
        c = f"sten_{m}"; det, _ = p2_nested_cut(Sq, c, Sq.qca >= CFG["SIG_QCA"]); b = binary_stats(det.values, (Sq.qca >= CFG["SIG_QCA"]).values)
        rep.append(f"   {m:12s} Spearman {stats.spearmanr(Sq[c], Sq.qca)[0]:.3f}  MAE {np.mean(np.abs(Sq[c] - Sq.qca)):.1f}  bias {np.mean(Sq[c] - Sq.qca):+.1f}  "
                   f"sens {b['sens']:.2f} ({wilson(b['TP'], b['TP'] + b['FN'])})  spec {b['spec']:.2f} ({wilson(b['TN'], b['TN'] + b['FP'])})  "
                   f"PPV {b['ppv']:.2f}  kappa(CTA) {kappa_linear(np.digitize(Sq[c], GRADE_EDGES), Sq.cta_grade):.3f}")
    for m in ["transformer", "gbm", "masked", "classic"]:
        ea, eb = np.abs(Sq[f"sten_{m}"] - Sq.qca), np.abs(Sq.sten_v1 - Sq.qca)
        if np.any(ea != eb):
            rep.append(f"   paired Wilcoxon |error| {m} vs v1: p = {stats.wilcoxon(ea, eb).pvalue:.3f}")
    sev = Sq[Sq.qca >= 70]
    if len(sev):
        rep.append(f"   severe (QCA >= 70 %, n = {len(sev)}), mean measured: " + ", ".join(f"{m} {sev[f'sten_{m}'].mean():.0f}%" for m in
                                                                                       ["transformer", "gbm", "masked", "v1", "classic"]) + f", QCA {sev.qca.mean():.0f}%")
    open(os.path.join(OUT3, "report.txt"), "w").write("\n".join(rep)); print("\n".join(rep))

    cols = {"transformer": "#3C5488", "gbm": "#F39B7F", "masked": "#8491B4", "v1": "#00A087", "classic": "#E64B35", "combined_v1": "k"}
    lss = {"transformer": "-", "gbm": "--", "masked": "-.", "v1": "-", "classic": ":", "combined_v1": "--"}
    fig, ax = plt.subplots(figsize=(4.8, 4.6)); y = T.lesion > 0
    for m, c in scores:
        sv = T[c].fillna(0).values; o = np.argsort(-sv); yy = y.values[o]
        ax.plot(np.r_[0, np.cumsum(~yy) / max((~yy).sum(), 1)], np.r_[0, np.cumsum(yy) / max(yy.sum(), 1)], color=cols[m], ls=lss[m], lw=1.3,
                label=f"{m} (AUC {p2_auc(sv, y):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.6); ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("1 - specificity", fontsize=8.5); ax.set_ylabel("sensitivity", fontsize=8.5); ax.set_title("Annotated lesion cross-sections", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT3, "figures", "roc_all_methods.png"), dpi=130); plt.close(fig)
    ms = ["transformer", "gbm", "masked", "v1", "classic"]; mk = ["o", "s", "D", "^", "v"]
    fig, axs = plt.subplots(1, 5, figsize=(19, 4), sharey=True)
    for ax, m, k in zip(axs, ms, mk):
        ax.scatter(Sq.qca, Sq[f"sten_{m}"], s=16, marker=k, facecolors="none", edgecolors=cols[m]); ax.plot([0, 100], [0, 100], "k:", lw=0.8)
        ax.set_title(f"{m}: r = {stats.spearmanr(Sq[f'sten_{m}'], Sq.qca)[0]:.2f}", fontsize=9); ax.set_xlabel("QCA (%)", fontsize=8.5)
        ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    axs[0].set_ylabel("predicted stenosis (%)", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT3, "figures", "stenosis_vs_qca_all_methods.png"), dpi=130); plt.close(fig)
    sig = S[S.qca >= CFG["SIG_QCA"]].head(8)
    if len(sig):
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.5)); axs = axs.ravel()
        for ax, (_, r) in zip(axs, sig.iterrows()):
            g = T[(T.volume == r.volume) & (T.segment == r.segment)]
            ax.plot(g.s, g.d_act_m, "k-", lw=1.3, label="actual lumen"); ax.plot(g.s, g.d_healthy_m, color=cols["v1"], ls="--", lw=1.1, label="v1 healthy CNN")
            ax.plot(g.s, ndimage.median_filter(g.d_ref_masked.values, size=P2["WIN"], mode="nearest"), color=cols["masked"], ls="-.", lw=1.3, label="masked transformer")
            ax.plot(g.s, g.d_classic, color=cols["classic"], ls=":", lw=1.1, label="classic")
            for _, gl in g[g.lesion > 0].groupby("lesion"):
                ax.axvspan(gl.s.min(), gl.s.max(), color="grey", alpha=0.2)
            ax.set_title(f"{r.volume} seg {int(r.segment)}: QCA {r.qca:.0f}%  tr {r.sten_transformer:.0f}  masked {r.sten_masked:.0f}  v1 {r.sten_v1:.0f}", fontsize=7.5)
            ax.set_xlabel("distance along centreline (mm)", fontsize=8); ax.set_ylabel("diameter (mm)", fontsize=8)
        axs[0].legend(fontsize=6.5)
        for ax in axs[len(sig):]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(OUT3, "figures", "profiles_reference_methods.png"), dpi=120); plt.close(fig)
    json.dump(dict(P3=P3, P2=P2, lumen_strategy=strat), open(os.path.join(OUT3, "config.json"), "w"), indent=1)
    zp = os.path.join("/content" if IN_COLAB else OUT3, f"{P3['TAG']}_results_{time.strftime('%Y%m%d_%H%M')}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OUT3, sub, "*")):
                if not os.path.basename(fp).startswith("points_dataset"):
                    z.write(fp, os.path.join(sub, os.path.basename(fp)))
        for fp in ["report.txt", "config.json"]:
            z.write(os.path.join(OUT3, fp), fp)
    shutil.copy(zp, os.path.join(OUT3, "downloads", os.path.basename(zp)))
    log("results zip:", os.path.basename(zp), "| also saved in", os.path.join(OUT3, "downloads"))
    if IN_COLAB:
        from google.colab import files
        try:
            files.download(zp)
        except Exception as e:
            log(f"automatic download blocked ({e}); the zip is in {os.path.join(OUT3, 'downloads')}")


EXT = dict(OUT_NAME="rotterdam_plaque_extended", V4_NAME="rotterdam_plaque_v4_ablation",
           THR=0.5, GAP_MM=1.0, MIN_MM=1.5,
           NBOOT=2000, LONG_ITERS=8000, EVAL_EVERY=250, NVAL=1500)
SET_ORDER = ["all", "healthy+calcium", "classic+calcium", "healthy only", "position"]
TNAME = {1: "non-calcified", 2: "calcified", 3: "mixed"}
GROUP_COL = {"healthy-vessel": "#0072B2", "classic reference": "#D55E00", "calcium": "#56B4E9",
             "lumen size": "#999999", "position": "#E69F00"}


def feature_group(c):
    if c.startswith(("d_healthy", "area_healthy", "sten_learned", "hu_deficit")):
        return "healthy-vessel"
    if c.startswith(("d_classic", "sten_classic")):
        return "classic reference"
    if c.startswith("cal_area"):
        return "calcium"
    if c in ("segment", "rel_pos"):
        return "position"
    return "lumen size"


def bool_runs(m):
    out, st = [], None
    for i, v in enumerate(list(m) + [False]):
        if v and st is None:
            st = i
        if not v and st is not None:
            out.append((st, i - 1)); st = None
    return out


def predicted_runs(s, p, thr):
    runs = bool_runs(p >= thr)
    merged = []
    for a, b in runs:
        if merged and s[a] - s[merged[-1][1]] - P2["STEP"] <= EXT["GAP_MM"] + 1e-6:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if s[b] - s[a] + P2["STEP"] >= EXT["MIN_MM"] - 1e-6]


def extent_eval(T, pcol, setting, cuts):
    L, F, S = [], [], []
    for (v, sid), g in T.groupby(["volume", "segment"], sort=False):
        g = g.sort_values("s"); s = g.s.values; les = g.lesion.values; p = g[pcol].fillna(0).values
        pr = predicted_runs(s, p, cuts[int(g.fold.iloc[0])]); pm = np.zeros(len(s), bool)
        for a, b in pr:
            pm[a:b + 1] = True
        tm = les > 0; used = set()
        for lid in sorted(set(les[tm])):
            idx = np.where(les == lid)[0]; a0, b0 = idx.min(), idx.max()
            ts, te = s[a0], s[b0] + P2["STEP"]; tmask = np.zeros(len(s), bool); tmask[a0:b0 + 1] = True
            hit = [k for k, (a, b) in enumerate(pr) if b >= a0 and a <= b0]
            row = dict(setting=setting, volume=v, segment=int(sid), lesion=int(lid), ptype=int(np.max(g.ptype.values[idx])),
                       grade=int(np.max(g.grade.values[idx])), qca=g.qca.iloc[0], true_start=ts, true_end=te, true_len=te - ts,
                       coverage=float(pm[tmask].mean()), detected=bool(hit))
            if hit:
                used.update(hit); a1 = min(pr[k][0] for k in hit); b1 = max(pr[k][1] for k in hit)
                ps, pe = s[a1], s[b1] + P2["STEP"]; hm = np.zeros(len(s), bool)
                for k in hit:
                    hm[pr[k][0]:pr[k][1] + 1] = True
                row.update(pred_start=ps, pred_end=pe, pred_len=pe - ps, start_err=ps - ts, end_err=pe - te,
                           len_err=(pe - ps) - (te - ts), dice1d=2 * (hm & tmask).sum() / (hm.sum() + tmask.sum()))
            else:
                row.update(pred_start=np.nan, pred_end=np.nan, pred_len=np.nan, start_err=np.nan, end_err=np.nan,
                           len_err=np.nan, dice1d=0.0)
            L.append(row)
        for k, (a, b) in enumerate(pr):
            if k not in used:
                F.append(dict(setting=setting, volume=v, segment=int(sid), start=s[a], length=s[b] - s[a] + P2["STEP"]))
        S.append(dict(setting=setting, volume=v, segment=int(sid), has_lesion=bool(tm.any()),
                      lesion_free_mm=float((~tm).sum() * P2["STEP"]), seg_dice1d=(2 * (pm & tm).sum() / (pm.sum() + tm.sum()))
                      if tm.any() or pm.any() else np.nan))
    return pd.DataFrame(L), pd.DataFrame(F), pd.DataFrame(S)


def cluster_boot(df, fn, nboot, seed=0):
    rng = np.random.default_rng(seed); vols = df.volume.unique(); out = []
    groups = {v: df[df.volume == v] for v in vols}
    for _ in range(nboot):
        out.append(fn(pd.concat([groups[v] for v in rng.choice(vols, len(vols))], ignore_index=True)))
    out = np.array(out, float)
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5), out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[j])); adj[j] = run
    return adj


def step1_extent(Tp, sets, OP):
    allL, allF, allS = [], [], []; yl = Tp.ptype.clip(0, 3) > 0; cut_rows = []
    for name in sets:
        _, cuts = p2_nested_cut(Tp, f"pl_{name}", yl)
        cut_rows += [dict(setting=name, fold=k, nested_cutoff=v) for k, v in cuts.items()]
        L, Fp, Sg = extent_eval(Tp, f"pl_{name}", name, cuts); allL.append(L); allF.append(Fp); allS.append(Sg)
        L5, _, _ = extent_eval(Tp, f"pl_{name}", name + " (fixed 0.5)", {k: EXT["THR"] for k in cuts}); allL.append(L5)
    pd.DataFrame(cut_rows).to_csv(os.path.join(OP, "tables", "extent_cutoffs.csv"), index=False)
    L = pd.concat(allL, ignore_index=True); Fp = pd.concat(allF, ignore_index=True) if allF else pd.DataFrame(); Sg = pd.concat(allS, ignore_index=True)
    for df, nm in [(L, "lesion_extent"), (Fp, "false_plaques"), (Sg, "segment_extent")]:
        df.to_csv(os.path.join(OP, "tables", nm + ".csv"), index=False)
    rows = []
    for name in sets + [x + " (fixed 0.5)" for x in sets]:
        l = L[L.setting == name]; d = l[l.detected]; f = Fp[Fp.setting == name] if len(Fp) else Fp
        free = Sg[Sg.setting == name].lesion_free_mm.sum(); nested = not name.endswith("(fixed 0.5)")
        lo, hi, _ = cluster_boot(l, lambda x: x.dice1d.mean(), EXT["NBOOT"])
        rows.append({"setting": name, "lesions detected": f"{int(l.detected.sum())}/{len(l)}",
                     "lesion Dice 1D (undetected = 0)": f"{l.dice1d.mean():.3f} ({lo:.3f}-{hi:.3f})",
                     "coverage of lesion length": f"{l.coverage.mean():.2f}",
                     "|start error| mm, median (IQR)": f"{d.start_err.abs().median():.1f} ({d.start_err.abs().quantile(.25):.1f}-{d.start_err.abs().quantile(.75):.1f})",
                     "|end error| mm, median (IQR)": f"{d.end_err.abs().median():.1f} ({d.end_err.abs().quantile(.25):.1f}-{d.end_err.abs().quantile(.75):.1f})",
                     "start bias mm": f"{d.start_err.mean():+.1f}", "end bias mm": f"{d.end_err.mean():+.1f}",
                     "length error mm (mean)": f"{d.len_err.mean():+.1f}",
                     "false plaques per patient": f"{len(f) / max(1, l.volume.nunique()):.1f}" if nested else "-",
                     "false-plaque length per 100 mm lesion-free": f"{100 * (f.length.sum() if len(f) else 0) / max(free, 1):.1f} mm" if nested else "-"})
    Sm = pd.DataFrame(rows); Sm.to_csv(os.path.join(OP, "tables", "extent_summary.csv"), index=False)
    main = L[L.setting == "all"]
    bytype = main.groupby("ptype").agg(n=("dice1d", "size"), detected=("detected", "sum"), dice1d=("dice1d", "mean"),
                                       start_abs=("start_err", lambda v: v.abs().median()), end_abs=("end_err", lambda v: v.abs().median()))
    bytype.index = [TNAME.get(i, i) for i in bytype.index]
    sev = main.assign(severity=np.where(main.grade >= 2, "CTA grade >= 2 (>= 50 %)", "CTA grade 0-1")).groupby("severity").agg(
        n=("dice1d", "size"), detected=("detected", "sum"), dice1d=("dice1d", "mean"), start_abs=("start_err", lambda v: v.abs().median()),
        end_abs=("end_err", lambda v: v.abs().median()))
    tests = []
    if "classic+calcium" in sets:
        for a in [x for x in ["all", "healthy+calcium"] if x in sets]:
            pa = L[L.setting == a].set_index(["volume", "segment", "lesion"]); pb = L[L.setting == "classic+calcium"].set_index(["volume", "segment", "lesion"])
            j = pa.join(pb, lsuffix="_a", rsuffix="_b")
            dd = j.dice1d_a - j.dice1d_b
            p = stats.wilcoxon(j.dice1d_a, j.dice1d_b).pvalue if (dd != 0).any() else 1.0
            jj = j.reset_index(); lo, hi, _ = cluster_boot(jj, lambda x: (x.dice1d_a - x.dice1d_b).mean(), EXT["NBOOT"])
            tests.append(dict(test=f"lesion Dice 1D: {a} vs classic+calcium", diff=dd.mean(), lo=lo, hi=hi, p=p, n=len(j)))
            both = j.dropna(subset=["start_err_a", "start_err_b"])
            for e in ["start_err", "end_err"]:
                x, y = both[f"{e}_a"].abs(), both[f"{e}_b"].abs()
                p = stats.wilcoxon(x, y).pvalue if (x != y).any() and len(both) >= 5 else np.nan
                tests.append(dict(test=f"|{e.replace('_err', ' error')}| (lesions found by both): {a} vs classic+calcium",
                                  diff=(x - y).mean(), lo=np.nan, hi=np.nan, p=p, n=len(both)))
    Tt = pd.DataFrame(tests)
    if len(Tt):
        Tt["p_holm"] = holm(Tt.p.fillna(1)); Tt.to_csv(os.path.join(OP, "tables", "extent_tests.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3))
    d = main[main.detected]
    for ax, (a, b, lab) in zip(axs[:2], [("true_start", "pred_start", "Plaque start (mm from segment origin)"),
                                         ("true_end", "pred_end", "Plaque end (mm from segment origin)")]):
        for t, c in [(1, "#E69F00"), (2, "#56B4E9"), (3, "#009E73")]:
            dt = d[d.ptype == t]; ax.scatter(dt[a], dt[b], s=18, color=c, label=TNAME[t], edgecolor="k", linewidth=0.3)
        mx = np.nanmax(d[[a, b]].values) if len(d) else 1
        ax.plot([0, mx], [0, mx], "k--", lw=0.8); ax.set_xlabel("doctors"); ax.set_ylabel("model"); ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    vals = [L[L.setting == n].dice1d.values for n in sets]
    axs[2].boxplot(vals, widths=0.55, showfliers=False, medianprops=dict(color="k"))
    axs[2].set_xticks(range(1, len(sets) + 1)); axs[2].set_xticklabels(sets, rotation=30, ha="right", fontsize=8.5)
    axs[2].set_title("Overlap of plaque extent per lesion (Dice 1D)", fontsize=10); axs[2].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OP, "figures", "plaque_extent.png"), dpi=300); plt.close(fig)
    rep = ["STEP 1 - PLAQUE EXTENT (where a plaque starts and ends along the centreline)", "",
           f"Rules fixed in advance: probability >= the nested cut-off (max Youden on the OTHER folds, the same rule as the lesion-",
           f"detection results; secondary: fixed {EXT['THR']}), gaps <= {EXT['GAP_MM']} mm closed, plaques < {EXT['MIN_MM']} mm removed.",
           "A doctors' lesion is detected when a predicted plaque overlaps it; start/end errors use the union of the overlapping",
           "predicted plaques (negative = model starts/ends earlier, i.e. more proximal). Test-fold predictions only.", "",
           Sm.set_index("setting").T.to_string(), "", "Main model ('all') by plaque type:", bytype.round(2).to_string(), "",
           "Main model by severity:", sev.round(2).to_string()]
    if len(Tt):
        rep += ["", "Paired tests (Holm-corrected within this step; CI = patient bootstrap):",
                Tt.round(4).to_string(index=False)]
    return rep


def step2_shap(fdir, folds, OP):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    try:
        import shap
    except ImportError:
        sh(f"{sys.executable} -m pip -q install shap"); import shap
    SV, XS, AUCS, GI, TI, EX = [], [], [], [], [], []
    rng = np.random.default_rng(0)
    for f in sorted(set(folds.values())):
        trf = sorted(glob.glob(os.path.join(fdir, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(fdir, f"fold{f}_test_*.csv")))
        if not trf or not tef:
            log(f"STEP 2 fold {f}: saved features missing, skipped"); continue
        Ttr = pd.concat([pd.read_csv(p) for p in trf], ignore_index=True); Tte = pd.concat([pd.read_csv(p) for p in tef], ignore_index=True)
        Xtr, Xte = v3_gbm_point_features(Ttr), v3_gbm_point_features(Tte)
        ytr4, yte4 = np.clip(Ttr.ptype.values, 0, 3), np.clip(Tte.ptype.values, 0, 3)
        ytr, yte = (ytr4 > 0).astype(int), (yte4 > 0).astype(int)
        gb = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr, ytr)
        g4 = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr, ytr4)
        pb = gb.predict_proba(Xte)[:, 1]
        p4 = g4.predict_proba(Xte); p4 = np.column_stack([p4[:, list(g4.classes_).index(c)] if c in g4.classes_ else np.zeros(len(Xte)) for c in range(4)])
        AUCS.append(dict(fold=f, auc_binary_model=roc_auc_score(yte, pb), auc_4class_model=roc_auc_score(yte, 1 - p4[:, 0]), n_test_points=len(yte)))
        try:
            ex = shap.TreeExplainer(gb); sv = ex.shap_values(Xte)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
            base = ex.expected_value[1] if np.ndim(ex.expected_value) else ex.expected_value
        except Exception as e:
            log(f"TreeExplainer not available ({e}); using the model-agnostic explainer on 1500 points")
            sub = rng.choice(len(Xte), min(1500, len(Xte)), replace=False)
            Xte, yte, yte4, pb, p4, Tte = Xte.iloc[sub], yte[sub], yte4[sub], pb[sub], p4[sub], Tte.iloc[sub]
            ex = shap.Explainer(lambda z: gb.predict_proba(pd.DataFrame(z, columns=Xtr.columns))[:, 1],
                                shap.maskers.Independent(Xtr.sample(200, random_state=0)))
            e2 = ex(Xte); sv = e2.values; base = float(np.mean(e2.base_values))
        SV.append(pd.DataFrame(sv, columns=Xte.columns)); XS.append(Xte.reset_index(drop=True))
        if not EX:
            T2 = Tte.reset_index(drop=True)
            hit = np.where((yte4 == 2) & (pb > 0.8))[0] if len(yte4) == len(pb) else []
            fa = np.where((yte == 0) & (pb > 0.8))[0]
            for lab, ix in [("detected calcified plaque", hit), ("false alarm (lesion-free)", fa)]:
                if len(ix):
                    k = int(ix[0]); EX.append(dict(label=lab, values=sv[k], base=base, x=Xte.iloc[k], vol=T2.volume.iloc[k],
                                                   seg=int(T2.segment.iloc[k]), s=float(T2.s.iloc[k]), p=float(pb[k])))
        les = yte4 > 0
        base_auc = roc_auc_score(yte, pb)
        base_ba = balanced_accuracy_score(yte4[les], np.argmax(p4[les, 1:], 1) + 1) if les.sum() > 10 else np.nan
        for grp in GROUP_COL:
            cols = [c for c in Xte.columns if feature_group(c) == grp]
            for r in range(10):
                Xp = Xte.copy(); perm = rng.permutation(len(Xp))
                Xp[cols] = Xte[cols].values[perm]
                GI.append(dict(fold=f, group=grp, rep=r, auc_drop=base_auc - roc_auc_score(yte, gb.predict_proba(Xp)[:, 1])))
                if les.sum() > 10:
                    q4 = g4.predict_proba(Xp); q4 = np.column_stack([q4[:, list(g4.classes_).index(c)] if c in g4.classes_ else np.zeros(len(Xp)) for c in range(4)])
                    TI.append(dict(fold=f, group=grp, rep=r, type_bal_acc_drop=base_ba - balanced_accuracy_score(yte4[les], np.argmax(q4[les, 1:], 1) + 1)))
        log(f"STEP 2 fold {f}: SHAP and permutation importance done")
    if not SV:
        return ["STEP 2 - SHAP: no saved features found (run the plaque v3 code first)."]
    SVd = pd.concat(SV, ignore_index=True); Xd = pd.concat(XS, ignore_index=True)
    imp = SVd.abs().mean().sort_values(ascending=False)
    It = pd.DataFrame(dict(feature=imp.index, mean_abs_shap=imp.values, group=[feature_group(c) for c in imp.index]))
    It.to_csv(os.path.join(OP, "tables", "shap_feature_importance.csv"), index=False)
    gsh = It.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
    Gd = pd.DataFrame(GI); Td = pd.DataFrame(TI); Ad = pd.DataFrame(AUCS)
    Gd.to_csv(os.path.join(OP, "tables", "group_permutation_detection.csv"), index=False)
    Td.to_csv(os.path.join(OP, "tables", "group_permutation_type.csv"), index=False); Ad.to_csv(os.path.join(OP, "tables", "shap_model_auc.csv"), index=False)
    gsum = Gd.groupby("group").auc_drop.agg(["mean", "std"]).sort_values("mean", ascending=False)
    tsum = Td.groupby("group").type_bal_acc_drop.agg(["mean", "std"]).sort_values("mean", ascending=False) if len(Td) else pd.DataFrame()
    top = It.head(20)[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    axs[0].barh(top.feature, top.mean_abs_shap, color=[GROUP_COL[g] for g in top.group])
    axs[0].set_xlabel("mean |SHAP value| (log-odds of 'plaque')"); axs[0].set_title("Top 20 features, lesion detection", fontsize=10)
    axs[0].tick_params(labelsize=8)
    axs[1].bar(gsum.index, gsum["mean"], yerr=gsum["std"], color=[GROUP_COL[g] for g in gsum.index], capsize=3)
    axs[1].set_ylabel("drop in lesion AUC when the group is shuffled"); axs[1].set_title("Feature groups (test folds)", fontsize=10)
    axs[1].tick_params(axis="x", rotation=30, labelsize=8.5); axs[1].grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COL.items()], fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OP, "figures", "shap_importance.png"), dpi=300); plt.close(fig)
    try:
        plt.figure(); shap.summary_plot(SVd.values, Xd, max_display=15, show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OP, "figures", "shap_beeswarm.png"), dpi=300); plt.close("all")
    except Exception as e:
        log("beeswarm plot skipped:", e)
    for k, e in enumerate(EX):
        try:
            plt.figure()
            shap.plots.waterfall(shap.Explanation(values=e["values"], base_values=e["base"], data=e["x"].values,
                                                  feature_names=list(e["x"].index)), max_display=10, show=False)
            plt.title(f"{e['label']}: {e['vol']}, segment {e['seg']}, {e['s']:.1f} mm, p = {e['p']:.2f}", fontsize=9)
            plt.tight_layout(); plt.savefig(os.path.join(OP, "figures", f"shap_example_{k + 1}.png"), dpi=300); plt.close("all")
        except Exception as ee:
            log("waterfall plot skipped:", ee)
    rep = ["STEP 2 - SHAP EXPLANATIONS OF THE GRADIENT-BOOSTING PLAQUE MODEL", "",
           "SHAP explains a lesion-vs-no-lesion gradient-boosting model with the same features and settings as the main",
           "model (trained per fold on training patients, explained on the test patients). Its AUC matches the main model:",
           Ad.round(3).to_string(index=False), "", "Sum of mean |SHAP| per feature group:", gsh.round(4).to_string(), "",
           "Top 15 features:", It.head(15).round(4).to_string(index=False), "",
           "Group permutation importance (10 shuffles per fold): drop in lesion AUC", gsum.round(4).to_string()]
    if len(tsum):
        rep += ["", "Group permutation importance: drop in plaque-type balanced accuracy (4-class model, lesion points)", tsum.round(4).to_string()]
    return rep


def step3_curves(xdir, strat, folds, OP):
    names = sorted(os.path.basename(f)[:-len(f"_{strat}.npz")] for f in glob.glob(os.path.join(xdir, f"*_{strat}.npz")))
    names = [n for n in names if n in folds]
    if not names:
        return ["STEP 3 - training curves: cross-sections not found."]
    near = P2["CTX_CANDIDATES"]["near"]; Dv = {}
    for n in names:
        with np.load(os.path.join(xdir, f"{n}_{strat}.npz")) as z:
            d = {k: z[k] for k in z.files}
        d["xn"], _ = p2_norm(d["hu"], d["lum"]); Dv[n] = d
    A, B = p2_grid(); roi_np = (np.hypot(A, B) <= 3.0).astype(np.float32); roi = torch.from_numpy(roi_np).to(DEV)

    def stack(nlist):
        off = 0; D = {k: [] for k in ["xn", "lum", "healthy", "ctx"]}
        for n in nlist:
            d = Dv[n]; D["xn"].append(d["xn"]); D["lum"].append(d["lum"]); D["healthy"].append(p2_healthy_mask(d, near))
            D["ctx"].append(p2_context_index(d, near) + off); off += len(d["xn"])
        return {k: np.concatenate(v) for k, v in D.items()}

    def evaluate(model, Dva, vidx):
        model.eval(); ls, inter, tot = [], 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(vidx), 128):
                b = vidx[i:i + 128]
                x = torch.from_numpy(p2_inputs(Dva, Dva["ctx"][b])).float().to(DEV)
                yx = torch.from_numpy(Dva["xn"][b][:, None]).float().to(DEV); yl = torch.from_numpy(Dva["lum"][b][:, None].astype(np.float32) / 255.0).to(DEV)
                o = model(x)
                ls.append(float(((torch.abs(o[:, :1] - yx) * roi).sum() / (roi.sum() * len(b)) + F.binary_cross_entropy_with_logits(o[:, 1:], yl)).item()) * len(b))
                pm = (o[:, 1:] > 0).float() * roi; tm = (yl >= 0.5).float() * roi
                inter += float((pm * tm).sum()); tot += float(pm.sum() + tm.sum())
        model.train()
        return sum(ls) / len(vidx), 2 * inter / max(tot, 1e-6)

    rows = []
    for f in sorted(set(folds[n] for n in names)):
        tr = [n for n in names if folds[n] != f]; te = [n for n in names if folds[n] == f]
        Dtr, Dva = stack(tr), stack(te)
        vc = np.where(Dva["healthy"])[0]; vidx = np.random.default_rng(1).choice(vc, min(EXT["NVAL"], len(vc)), replace=False)
        for iters in [P2["ITERS"], EXT["LONG_ITERS"]]:
            cf = os.path.join(OP, "tables", f"curve_fold{f}_{iters}it.csv")
            if os.path.exists(cf):
                rows.append(pd.read_csv(cf)); continue
            model = UNet2D(4 * len(near), P2["BASE"]).to(DEV)
            rng = np.random.default_rng(P2["SEED"] + f); torch.manual_seed(P2["SEED"] + f)
            cand = np.where(Dtr["healthy"])[0]
            opt = torch.optim.AdamW(model.parameters(), lr=P2["LR"], weight_decay=1e-5); model.train(); run, rec = [], []
            for it in range(iters):
                for g in opt.param_groups:
                    g["lr"] = P2["LR"] * (1 - it / iters) ** 0.9
                b = rng.choice(cand, P2["BATCH"])
                x = p2_inputs(Dtr, Dtr["ctx"][b]); yx = Dtr["xn"][b][:, None]; yl = Dtr["lum"][b][:, None].astype(np.float32) / 255.0
                k = int(rng.integers(4)); fl = bool(rng.integers(2))
                x, yx, yl = [np.rot90(a, k, axes=(2, 3)) for a in (x, yx, yl)]
                if fl:
                    x, yx, yl = [a[..., ::-1] for a in (x, yx, yl)]
                x, yx, yl = [torch.from_numpy(np.ascontiguousarray(a)).float().to(DEV) for a in (x, yx, yl)]
                x = x + 0.02 * torch.randn_like(x)
                o = model(x)
                loss = (torch.abs(o[:, :1] - yx) * roi).sum() / (roi.sum() * len(b)) + F.binary_cross_entropy_with_logits(o[:, 1:], yl)
                opt.zero_grad(); loss.backward(); opt.step(); run.append(loss.item())
                if (it + 1) % EXT["EVAL_EVERY"] == 0 or it == iters - 1:
                    vl, vd = evaluate(model, Dva, vidx)
                    rec.append(dict(fold=f, schedule=iters, iteration=it + 1, train_loss=float(np.mean(run[-EXT["EVAL_EVERY"]:])),
                                    heldout_loss=vl, heldout_healthy_lumen_dice=vd))
            R = pd.DataFrame(rec); R.to_csv(cf + ".part", index=False); os.replace(cf + ".part", cf); rows.append(R)
            log(f"STEP 3 fold {f}, {iters} iterations: final held-out loss {R.heldout_loss.iloc[-1]:.4f}, healthy-lumen Dice {R.heldout_healthy_lumen_dice.iloc[-1]:.3f}")
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
    C = pd.concat(rows, ignore_index=True); C.to_csv(os.path.join(OP, "tables", "training_curves.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for (f, it_), g in C.groupby(["fold", "schedule"]):
        ls = "-" if it_ == P2["ITERS"] else "--"; col = ["#0072B2", "#E69F00", "#009E73"][int(f) % 3]
        axs[0].plot(g.iteration, g.train_loss, ls, color=col, lw=1)
        axs[1].plot(g.iteration, g.heldout_loss, ls, color=col, lw=1, label=f"fold {f}, {it_} it")
        axs[2].plot(g.iteration, g.heldout_healthy_lumen_dice, ls, color=col, lw=1)
    for ax, t in zip(axs, ["training loss", "held-out loss (healthy test cross-sections)", "held-out healthy-lumen Dice"]):
        ax.set_title(t, fontsize=10); ax.set_xlabel("iteration"); ax.grid(alpha=0.3)
        ax.axvline(P2["ITERS"], color="grey", lw=0.8, ls=":")
    axs[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OP, "figures", "training_curves.png"), dpi=300); plt.close(fig)
    fin = C.groupby(["schedule", "fold"]).tail(1).groupby("schedule")[["heldout_loss", "heldout_healthy_lumen_dice"]].agg(["mean", "std"])
    last = C[C.schedule == P2["ITERS"]]
    q = last[last.iteration >= 0.75 * P2["ITERS"]].groupby("fold").heldout_loss.agg(lambda v: (v.max() - v.min()) / v.mean() * 100)
    return ["STEP 3 - TRAINING CURVES OF THE HEALTHY-VESSEL NETWORK", "",
            f"Re-trained with the identical recipe ({P2['ITERS']} iterations, same seeds) while recording the loss; held-out = lesion-free",
            "cross-sections of the fold's test patients (used only for this check, never for any choice). A second run with a",
            f"{EXT['LONG_ITERS']}-iteration schedule shows whether longer training would help. Weights are not saved and the",
            "original models are not changed.", "", "Final values (mean, SD over folds):", fin.round(4).to_string(), "",
            "Spread of the held-out loss over the last 25 % of the original schedule (% of its mean), per fold:",
            q.round(2).to_string()]


def step4_stats(Tp, sets, Sseg, OP):
    from sklearn.metrics import roc_auc_score
    rows = []
    pairs = [("healthy+calcium", "classic+calcium"), ("all", "classic+calcium"), ("healthy only", "position"), ("classic+calcium", "position")]
    pairs = [(a, b) for a, b in pairs if a in sets and b in sets]
    les = (Tp.ptype.clip(0, 3) > 0).astype(int)
    for typ in ["any", 1, 2, 3]:
        sub = Tp if typ == "any" else Tp[(Tp.ptype.clip(0, 3) == typ) | (Tp.ptype.clip(0, 3) == 0)]
        y = (sub.ptype.clip(0, 3) > 0).astype(int).values
        for a, b in pairs:
            auc = lambda df, c: roc_auc_score((df.ptype.clip(0, 3) > 0).astype(int), df[f"pl_{c}"]) if df.ptype.clip(0, 3).gt(0).any() and df.ptype.clip(0, 3).eq(0).any() else np.nan
            d0 = auc(sub, a) - auc(sub, b)
            lo, hi, bs = cluster_boot(sub, lambda df: auc(df, a) - auc(df, b), EXT["NBOOT"])
            p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); p = max(p, 1 / EXT["NBOOT"])
            rows.append(dict(family="lesion detection AUC", subset=TNAME.get(typ, typ), comparison=f"{a} - {b}", estimate=d0, lo=lo, hi=hi, p=p))
    if Sseg is not None and len(Sseg):
        S = Sseg.dropna(subset=["qca"])
        for a, b in [("sten_v1", "sten_classic"), ("sten_gbm", "sten_v1"), ("sten_transformer", "sten_v1"), ("sten_masked", "sten_v1")]:
            if a not in S or b not in S:
                continue
            ea, eb = (S[a] - S.qca).abs(), (S[b] - S.qca).abs()
            p = stats.wilcoxon(ea, eb).pvalue
            lo, hi, _ = cluster_boot(S, lambda df: (df[a] - df.qca).abs().mean() - (df[b] - df.qca).abs().mean(), EXT["NBOOT"])
            rows.append(dict(family="stenosis |error| vs QCA (MAE, %-points)", subset="all segments", comparison=f"{a} - {b}",
                             estimate=ea.mean() - eb.mean(), lo=lo, hi=hi, p=p))
        for c in ["sten_v1", "sten_classic", "sten_gbm"]:
            if c in S:
                lo, hi, _ = cluster_boot(S, lambda df: (df[c] - df.qca).abs().mean(), EXT["NBOOT"])
                rows.append(dict(family="stenosis MAE vs QCA (%-points)", subset="all segments", comparison=c,
                                 estimate=(S[c] - S.qca).abs().mean(), lo=lo, hi=hi, p=np.nan))
    R = pd.DataFrame(rows)
    m = R.p.notna(); R.loc[m, "p_holm"] = holm(R.loc[m, "p"].values)
    R.to_csv(os.path.join(OP, "tables", "main_results_ci_holm.csv"), index=False)
    return ["STEP 4 - MAIN RESULTS WITH 95 % CI (patient bootstrap) AND HOLM CORRECTION", "",
            f"{EXT['NBOOT']} patient bootstraps; AUC p-values from the bootstrap distribution, stenosis p-values from paired Wilcoxon.",
            "Holm correction over all tests in this table.", "", R.round(4).to_string(index=False)]


def main_ext():
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive"); MY = "/content/drive/MyDrive"
    else:
        MY = sys.argv[1]
    OUT1, OUT2, OUT3 = (os.path.join(MY, x) for x in (CFG["OUT_NAME"], P2["OUT_NAME"], P3["OUT_NAME"]))
    V4 = os.path.join(MY, EXT["V4_NAME"]); OP = os.path.join(MY, EXT["OUT_NAME"])
    for d in ["tables", "figures", "downloads"]:
        os.makedirs(os.path.join(OP, d), exist_ok=True)
    log("=" * 90); log(f"PLAQUE EXTENDED EXPERIMENTS -> {OP}"); log("device:", DEV); log("=" * 90)
    folds = json.load(open(os.path.join(OUT1, "folds.json")))
    pa = os.path.join(V4, "tables", "points_ablation.csv")
    if os.path.exists(pa):
        Tp = pd.read_csv(pa); sets = [s for s in SET_ORDER if f"pl_{s}" in Tp]
    else:
        log("points_ablation.csv not found: extent and AUC tests use the main model only")
        Tp = pd.read_csv(os.path.join(OUT3, "tables", "points_all.csv")); Tp["pl_all"] = Tp.p_lesion_gbm; sets = ["all"]
    Sseg = pd.read_csv(os.path.join(OUT3, "tables", "segments.csv")) if os.path.exists(os.path.join(OUT3, "tables", "segments.csv")) else None
    rep = [f"PLAQUE ANALYSIS - EXTENDED EXPERIMENTS   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"{Tp.volume.nunique()} patients, test-fold predictions of the earlier runs; nothing is re-tuned.", ""]
    for k, fn in [(1, lambda: step1_extent(Tp, sets, OP)), (2, lambda: step2_shap(os.path.join(OUT3, "feats"), folds, OP)),
                  (3, lambda: step3_curves(os.path.join(OUT2, "xsec"), P2["LUMEN_STRATEGY"], folds, OP)),
                  (4, lambda: step4_stats(Tp, sets, Sseg, OP))]:
        if k not in RUN_STEPS:
            continue
        log(f"----- STEP {k}")
        try:
            rep += fn() + ["", "=" * 100, ""]
        except Exception as e:
            import traceback; traceback.print_exc()
            rep += [f"STEP {k} failed: {e}", ""]
        open(os.path.join(OP, "report.txt"), "w").write("\n".join(rep))
    print("\n".join(rep))
    zp = os.path.join("/content" if IN_COLAB else OP, "results_plaque_extended.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OP, sub, "*")):
                if not fp.endswith(".part"):
                    z.write(fp, os.path.join(sub, os.path.basename(fp)))
        z.write(os.path.join(OP, "report.txt"), "report.txt")
    shutil.copy(zp, os.path.join(OP, "downloads", os.path.basename(zp)))
    log("results:", zp, "(copy in", os.path.join(OP, "downloads") + ")")
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(zp)
        except Exception as e:
            log("automatic download blocked; the zip is in", os.path.join(OP, "downloads"))


BR = dict(OUT_NAME="rotterdam_plaque_boundary", INNER_FOLDS=3, SEEDS=[0, 1, 2], EPOCHS=80, HIDDEN=64, LR=1e-3,
          TGRID=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], NBOOT=2000)


def seg_groups(T):
    T = T.reset_index(drop=True)
    return T, [g.sort_values("s").index.values for _, g in T.groupby(["volume", "segment"], sort=False)]


def gbm_fit_predict(Ttr, Tte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr, Xte = v3_gbm_point_features(Ttr), v3_gbm_point_features(Tte)
    m = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"])
    m.fit(Xtr, np.clip(Ttr.ptype.values, 0, 3))
    pr = m.predict_proba(Xte)
    return np.column_stack([pr[:, list(m.classes_).index(c)] if c in m.classes_ else np.zeros(len(Xte)) for c in range(4)])


def inner_split(vols, k, seed):
    v = sorted(vols); rng = np.random.default_rng(seed); rng.shuffle(v)
    return {x: i % k for i, x in enumerate(v)}


def stacked_gbm(Ttr):
    sp = inner_split(Ttr.volume.unique(), BR["INNER_FOLDS"], 11); out = np.zeros((len(Ttr), 4))
    for k in range(BR["INNER_FOLDS"]):
        tr = Ttr.volume.map(sp).values != k
        out[~tr] = gbm_fit_predict(Ttr[tr], Ttr[~tr])
    return out, sp


def hyst(s, p, lo, hi):
    m = p >= lo; keep = np.zeros(len(p), bool)
    for a, b in bool_runs(m):
        if (p[a:b + 1] >= hi).any():
            keep[a:b + 1] = True
    return keep


def masks_from_prob(T, groups, p, lo, hi=None):
    out = np.zeros(len(T), bool)
    for idx in groups:
        s = T.s.values[idx]; q = p[idx]
        m = hyst(s, q, lo, hi) if hi is not None else q >= lo
        for a, b in predicted_runs(s, m.astype(float), 0.5):
            out[idx[a:b + 1]] = True
    return out


def pooled_dice(T, mask):
    y = T.lesion.values > 0; d = []
    for v in T.volume.unique():
        m = T.volume.values == v; a, b = mask[m], y[m]
        d.append(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    return float(np.mean(d))


class SeqNet(nn.Module):
    def __init__(self, nin, h):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(nin, h, 5, padding=2), nn.GELU(), nn.Conv1d(h, h, 5, padding=2), nn.GELU())
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(2 * h, 4)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        z, _ = self.gru(z)
        return self.head(z)


def seq_inputs(T, gbm4):
    X = v3_gbm_point_features(T).drop(columns=["segment"]).astype(np.float32)
    X["p_les_gbm"] = 1 - gbm4[:, 0]
    for c in range(1, 4):
        X[f"p_t{c}_gbm"] = gbm4[:, c]
    return X


def train_seq(Xtr, ytr, gtr, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = SeqNet(Xtr.shape[1], BR["HIDDEN"]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=BR["LR"], weight_decay=1e-4)
    cnt = np.bincount(ytr, minlength=4).astype(float); w = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    Xn = ((Xtr - mu) / sd).astype(np.float32).values
    seqs = [(torch.from_numpy(Xn[i][None]).to(DEV), torch.from_numpy(ytr[i].astype(np.int64)).to(DEV)) for i in gtr]
    net.train()
    for ep in range(BR["EPOCHS"]):
        for g in opt.param_groups:
            g["lr"] = BR["LR"] * (1 - ep / BR["EPOCHS"]) ** 0.9
        for j in rng.permutation(len(seqs)):
            x, y = seqs[j]; o = net(x)[0]
            pl = 1 - torch.softmax(o, -1)[:, 0]; tl = (y > 0).float()
            loss = F.cross_entropy(o, y, weight=w) + 1 - (2 * (pl * tl).sum() + 1) / (pl.sum() + tl.sum() + 1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    net.eval()
    return net, mu, sd


@torch.no_grad()
def predict_seq(models, X, groups):
    out = np.zeros((len(X), 4))
    for net, mu, sd in models:
        Xn = ((X - mu) / sd).astype(np.float32).values
        for i in groups:
            out[i] += torch.softmax(net(torch.from_numpy(Xn[i][None]).to(DEV))[0], -1).cpu().numpy()
    return out / len(models)


def lesion_type_accuracy(T, prob4):
    ok = []
    for (v, sid, lid), g in T[T.lesion > 0].groupby(["volume", "segment", "lesion"]):
        true = int(np.max(g.ptype.values)); pred = int(np.argmax(prob4[g.index.values, 1:].sum(0)) + 1)
        ok.append(true == pred)
    return float(np.mean(ok)), len(ok)


def main_boundary():
    from sklearn.metrics import roc_auc_score
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive"); MY = "/content/drive/MyDrive"
    else:
        MY = sys.argv[1]
    OUT1, OUT3 = os.path.join(MY, CFG["OUT_NAME"]), os.path.join(MY, P3["OUT_NAME"])
    OP = os.path.join(MY, BR["OUT_NAME"])
    for d in ["tables", "figures", "downloads", "cache"]:
        os.makedirs(os.path.join(OP, d), exist_ok=True)
    log("=" * 90); log(f"PLAQUE BOUNDARY REFINEMENT -> {OP}  (device {DEV})"); log("=" * 90)
    folds = json.load(open(os.path.join(OUT1, "folds.json"))); fdir = os.path.join(OUT3, "feats")
    allT, choices = [], []
    for f in sorted(set(folds.values())):
        cf = os.path.join(OP, "cache", f"fold{f}.csv")
        if os.path.exists(cf):
            allT.append(pd.read_csv(cf)); log(f"fold {f}: cached"); continue
        trf = sorted(glob.glob(os.path.join(fdir, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(fdir, f"fold{f}_test_*.csv")))
        Ttr, gtr = seg_groups(pd.concat([pd.read_csv(p) for p in trf], ignore_index=True))
        Tte, gte = seg_groups(pd.concat([pd.read_csv(p) for p in tef], ignore_index=True))
        log(f"fold {f}: {Ttr.volume.nunique()} training / {Tte.volume.nunique()} test patients")
        g_tr, sp = stacked_gbm(Ttr); g_te = gbm_fit_predict(Ttr, Tte)
        p_tr, p_te = 1 - g_tr[:, 0], 1 - g_te[:, 0]
        best = (-1, None)
        for lo in BR["TGRID"]:
            for hi in [h for h in BR["TGRID"] + [0.9] if h >= lo]:
                sc = pooled_dice(Ttr, masks_from_prob(Ttr, gtr, p_tr, lo, hi))
                if sc > best[0]:
                    best = (sc, (lo, hi))
        lo1, hi1 = best[1]
        Xtr, Xte = seq_inputs(Ttr, g_tr), seq_inputs(Tte, g_te); ytr = np.clip(Ttr.ptype.values, 0, 3)
        oof = np.zeros((len(Ttr), 4))
        for k in range(BR["INNER_FOLDS"]):
            itr = Ttr.volume.map(sp).values != k
            Ta, ga = seg_groups(Ttr[itr]); Tb, gb = seg_groups(Ttr[~itr])
            ia, ib = np.where(itr)[0], np.where(~itr)[0]
            ms = [train_seq(Xtr.iloc[ia].reset_index(drop=True), ytr[ia], ga, sd) for sd in BR["SEEDS"]]
            oof[ib] = predict_seq(ms, Xtr.iloc[ib].reset_index(drop=True), gb)
            log(f"fold {f}: inner fold {k} done")
        best2 = max(((pooled_dice(Ttr, masks_from_prob(Ttr, gtr, 1 - oof[:, 0], t)), t) for t in BR["TGRID"]))
        t2 = best2[1]
        ms = [train_seq(Xtr, ytr, gtr, sd) for sd in BR["SEEDS"]]
        q_te = predict_seq(ms, Xte, gte)
        yl = Ttr.lesion.values > 0; vals = np.unique(np.percentile(p_tr, np.linspace(1, 99, 99))); you = []
        for c in vals:
            pp = p_tr >= c; you.append((pp & yl).sum() / max(yl.sum(), 1) + (~pp & ~yl).sum() / max((~yl).sum(), 1) - 1)
        c0 = float(vals[int(np.argmax(you))])
        Tte = Tte.copy(); Tte["fold"] = f
        Tte["p_gbm"] = p_te; Tte["p_seq"] = 1 - q_te[:, 0]
        for c in range(4):
            Tte[f"g{c}"] = g_te[:, c]; Tte[f"q{c}"] = q_te[:, c]
        Tte["m_M0"] = masks_from_prob(Tte, gte, p_te, c0).astype(float)
        Tte["m_M1"] = masks_from_prob(Tte, gte, p_te, lo1, hi1).astype(float)
        Tte["m_M2"] = masks_from_prob(Tte, gte, 1 - q_te[:, 0], t2).astype(float)
        choices.append(dict(fold=f, M0_youden_cut=c0, M1_low=lo1, M1_high=hi1, M1_inner_dice=best[0], M2_threshold=t2, M2_inner_dice=best2[0]))
        Tte.to_csv(cf + ".part", index=False); os.replace(cf + ".part", cf); allT.append(Tte)
        jdump(choices, os.path.join(OP, "cache", f"choices_fold{f}.json"))
    T = pd.concat(allT, ignore_index=True)
    ch = [json.load(open(p))[-1] for p in sorted(glob.glob(os.path.join(OP, "cache", "choices_fold*.json")))]
    pd.DataFrame(ch).to_csv(os.path.join(OP, "tables", "settings_chosen_on_training_patients.csv"), index=False)
    names = {"M0": "GBM, Youden cut-off (earlier)", "M1": "GBM + hysteresis (nested)", "M2": "Sequence model (nested)"}
    L_all, F_all, S_all, rows = [], [], [], []
    for k, nm in names.items():
        L, Fp, Sg = extent_eval(T, f"m_{k}", k, {f: 0.5 for f in T.fold.unique()})
        L_all.append(L); F_all.append(Fp); S_all.append(Sg)
        d = L[L.detected]; free = Sg.lesion_free_mm.sum()
        lo, hi, _ = cluster_boot(L, lambda x: x.dice1d.mean(), BR["NBOOT"])
        rows.append({"method": nm, "lesions detected": f"{int(L.detected.sum())}/{len(L)}",
                     "lesion Dice 1D": f"{L.dice1d.mean():.3f} ({lo:.3f}-{hi:.3f})",
                     "pooled plaque Dice (all points)": f"{pooled_dice(T, T[f'm_{k}'].values > 0):.3f}",
                     "|start| mm median": f"{d.start_err.abs().median():.1f}", "|end| mm median": f"{d.end_err.abs().median():.1f}",
                     "length error mm (mean)": f"{d.len_err.mean():+.1f}",
                     "false plaques / patient": f"{len(Fp) / T.volume.nunique():.1f}",
                     "false length / 100 mm lesion-free": f"{100 * (Fp.length.sum() if len(Fp) else 0) / max(free, 1):.1f}"})
    L = pd.concat(L_all, ignore_index=True); L.to_csv(os.path.join(OP, "tables", "lesion_extent.csv"), index=False)
    pd.concat(F_all, ignore_index=True).to_csv(os.path.join(OP, "tables", "false_plaques.csv"), index=False)
    Sm = pd.DataFrame(rows); Sm.to_csv(os.path.join(OP, "tables", "summary.csv"), index=False)
    y = T.lesion.values > 0
    auc_g, auc_q = roc_auc_score(y, T.p_gbm), roc_auc_score(y, T.p_seq)
    acc_g, n_les = lesion_type_accuracy(T, T[["g0", "g1", "g2", "g3"]].values); acc_q, _ = lesion_type_accuracy(T, T[["q0", "q1", "q2", "q3"]].values)
    lo_a, hi_a, _ = cluster_boot(T, lambda x: roc_auc_score(x.lesion > 0, x.p_seq) - roc_auc_score(x.lesion > 0, x.p_gbm), BR["NBOOT"])
    tests = []
    for a, b in [("M0", "M2"), ("M1", "M2"), ("M0", "M1")]:
        pa = L[L.setting == a].set_index(["volume", "segment", "lesion"]); pb = L[L.setting == b].set_index(["volume", "segment", "lesion"])
        j = pa.join(pb, lsuffix="_a", rsuffix="_b"); dd = j.dice1d_b - j.dice1d_a
        p = stats.wilcoxon(j.dice1d_a, j.dice1d_b).pvalue if (dd != 0).any() else 1.0
        jj = j.reset_index(); lo, hi, _ = cluster_boot(jj, lambda x: (x.dice1d_b - x.dice1d_a).mean(), BR["NBOOT"])
        both = j.dropna(subset=["len_err_a", "len_err_b"])
        pl = stats.wilcoxon(both.len_err_a.abs(), both.len_err_b.abs()).pvalue if len(both) >= 5 else np.nan
        tests.append(dict(comparison=f"{b} vs {a}", lesion_dice_diff=dd.mean(), ci_lo=lo, ci_hi=hi, p_dice=p,
                          abs_length_err_a=both.len_err_a.abs().mean(), abs_length_err_b=both.len_err_b.abs().mean(), p_length=pl))
    Tt = pd.DataFrame(tests); Tt["p_dice_holm"] = holm(Tt.p_dice.values); Tt.to_csv(os.path.join(OP, "tables", "tests.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    cols = ["#999999", "#E69F00", "#0072B2"]
    for ax, (key, lab) in zip(axs, [("dice1d", "Lesion extent Dice 1D"), ("len_err", "Length error (mm), detected lesions"),
                                     ("start_err", "|start| and |end| error (mm)")]):
        if key == "start_err":
            for i, k in enumerate(names):
                d = L[(L.setting == k) & L.detected]
                ax.boxplot([d.start_err.abs(), d.end_err.abs()], positions=[i * 3, i * 3 + 1], widths=0.7, showfliers=False,
                           patch_artist=True, boxprops=dict(facecolor=cols[i]), medianprops=dict(color="k"))
            ax.set_xticks([0.5, 3.5, 6.5]); ax.set_xticklabels(["M0", "M1", "M2"])
        else:
            vals = [L[(L.setting == k) & (L.detected if key == "len_err" else True)][key].dropna() for k in names]
            b = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
            for patch, c in zip(b["boxes"], cols):
                patch.set_facecolor(c)
            ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["M0", "M1", "M2"])
            if key == "len_err":
                ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title(lab, fontsize=10); ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, "M0 GBM (Youden cut-off)   M1 GBM + hysteresis (nested)   M2 sequence model (nested)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OP, "figures", "boundary_summary.png"), dpi=300); plt.close(fig)
    les = T[T.lesion > 0].groupby(["volume", "segment"]).size().sort_values(ascending=False).index[:6]
    COLT = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73"}
    fig, axs = plt.subplots(len(les), 1, figsize=(11, 1.25 * len(les) + 0.6))
    for ax, (v, sid) in zip(np.atleast_1d(axs), les):
        g = T[(T.volume == v) & (T.segment == sid)].sort_values("s"); s = g.s.values
        rows_ = [("doctors", np.where(g.lesion > 0, np.clip(g.ptype, 1, 3), 0)),
                 ("M0 GBM", np.where(g.m_M0 > 0, np.argmax(g[["g1", "g2", "g3"]].values, 1) + 1, 0)),
                 ("M2 sequence", np.where(g.m_M2 > 0, np.argmax(g[["q1", "q2", "q3"]].values, 1) + 1, 0))]
        for r, (lab, arr) in enumerate(rows_[::-1]):
            for a, b in bool_runs(arr > 0):
                i = a
                while i <= b:
                    j = i
                    while j + 1 <= b and arr[j + 1] == arr[i]:
                        j += 1
                    ax.add_patch(plt.Rectangle((s[i], r + 0.15), s[j] - s[i] + 0.5, 0.7, color=COLT[int(arr[i])], ec="k", lw=0.4))
                    i = j + 1
            ax.text(-1, r + 0.5, lab, ha="right", va="center", fontsize=8)
        ax.set_xlim(0, s[-1] + 0.5); ax.set_ylim(0, 3); ax.set_yticks([]); ax.tick_params(labelsize=7.5)
        ax.set_title(f"{v}, segment {sid} ({AHA.get(int(sid), '')})", fontsize=8.5, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("distance along the centreline (mm)", fontsize=8.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLT[t], label=n) for t, n in {1: "non-calcified", 2: "calcified", 3: "mixed"}.items()],
               loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0.06, 0, 1, 0.97)); fig.savefig(os.path.join(OP, "figures", "boundary_examples.png"), dpi=300); plt.close(fig)
    rep = [f"PLAQUE BOUNDARY REFINEMENT   ({time.strftime('%Y-%m-%d %H:%M')})", "",
           "All settings (hysteresis thresholds, sequence-model threshold, Youden cut-off) were chosen on the TRAINING patients of",
           "each outer fold (out-of-fold predictions from 3 inner folds); the 6 test patients of a fold were never used for any choice.",
           f"Sequence model: 1D conv + 2-layer bidirectional GRU (hidden {BR['HIDDEN']}), inputs = the GBM point features + out-of-fold",
           f"GBM probabilities, 4 classes per cross-section, CE + soft Dice, {BR['EPOCHS']} epochs, ensemble of seeds {BR['SEEDS']}.",
           "Same post-processing for every method: gaps <= 1 mm closed, plaques < 1.5 mm removed.", "",
           "Settings chosen per fold:", pd.DataFrame(ch).round(3).to_string(index=False), "",
           Sm.set_index("method").T.to_string(), "",
           f"Cross-section AUC (lesion vs none): GBM {auc_g:.3f}, sequence model {auc_q:.3f} (difference 95 % CI {lo_a:+.3f} to {hi_a:+.3f})",
           f"Plaque-type accuracy of the annotated lesions (n = {n_les}): GBM {acc_g:.3f}, sequence model {acc_q:.3f}", "",
           "Paired tests per lesion (Holm over the three Dice comparisons; CI = patient bootstrap):", Tt.round(4).to_string(index=False)]
    open(os.path.join(OP, "report.txt"), "w").write("\n".join(rep)); print("\n".join(rep))
    zp = os.path.join("/content" if IN_COLAB else OP, "results_plaque_boundary.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OP, sub, "*")):
                z.write(fp, os.path.join(sub, os.path.basename(fp)))
        z.write(os.path.join(OP, "report.txt"), "report.txt")
    shutil.copy(zp, os.path.join(OP, "downloads", os.path.basename(zp)))
    log("results:", zp)
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(zp)
        except Exception:
            log("automatic download blocked; the zip is in", os.path.join(OP, "downloads"))


B2 = dict(OUT_NAME="rotterdam_plaque_boundary_v2", PREV_NAME="rotterdam_plaque_boundary", INNER_FOLDS=3, SEEDS=[0, 1, 2],
          CRF_EPOCHS=60, UNET_EPOCHS=60, LR=1e-3, NRAD=16, RMAX=4.0,
          TGRID=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], NBOOT=2000)
CTX_COLS = ["sten_learned", "hu_deficit", "cal_area", "sten_classic", "d_act_m", "d_healthy_m"]


def ctx_features(T):
    X = v3_gbm_point_features(T)
    g = T.groupby(["volume", "segment"], sort=False)
    for c in CTX_COLS:
        for w in [21, 41]:
            r = g[c].transform(lambda v: v.rolling(w, center=True, min_periods=1).mean()).fillna(0)
            X[f"{c}_m{w}"] = r.values
            X[f"{c}_x{w}"] = g[c].transform(lambda v: v.rolling(w, center=True, min_periods=1).max()).fillna(0).values
            X[f"{c}_n{w}"] = g[c].transform(lambda v: v.rolling(w, center=True, min_periods=1).min()).fillna(0).values
        X[f"{c}_grad"] = g[c].transform(lambda v: v.shift(-4) - v.shift(4)).fillna(0).values
        X[f"{c}_rel11"] = (T[c].fillna(0).values - X[f"{c}_m41"].values)
    X["dist_start"] = T.s.values
    X["dist_end"] = g.s.transform("max").values - T.s.values
    return X.astype(np.float32)


def gbm4(Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr, ytr)
    pr = m.predict_proba(Xte)
    return np.column_stack([pr[:, list(m.classes_).index(c)] if c in m.classes_ else np.zeros(len(Xte)) for c in range(4)])


def stacked(Xtr, ytr, vol, sp, fn):
    out = np.zeros((len(Xtr), 4))
    for k in range(B2["INNER_FOLDS"]):
        tr = vol.map(sp).values != k
        out[~tr] = fn(Xtr[tr], ytr[tr], Xtr[~tr])
    return out


class ChainCRF(nn.Module):
    def __init__(self, nin):
        super().__init__()
        self.emit = nn.Sequential(nn.Linear(nin, 16), nn.Tanh(), nn.Linear(16, 2))
        self.trans = nn.Parameter(torch.tensor([[2.0, -2.0], [-2.0, 2.0]]))
        self.start = nn.Parameter(torch.zeros(2))

    def _alpha(self, e):
        a = self.start + e[0]; out = [a]
        for t in range(1, len(e)):
            a = torch.logsumexp(a[:, None] + self.trans, 0) + e[t]; out.append(a)
        return torch.stack(out)

    def nll(self, x, y):
        e = self.emit(x); al = self._alpha(e)
        gold = self.start[y[0]] + e[0, y[0]] + (self.trans[y[:-1], y[1:]] + e[torch.arange(1, len(y)), y[1:]]).sum()
        return torch.logsumexp(al[-1], 0) - gold

    @torch.no_grad()
    def marginals(self, x):
        e = self.emit(x); al = self._alpha(e); L = len(e)
        be = [torch.zeros(2, device=e.device)]
        for t in range(L - 1, 0, -1):
            be.append(torch.logsumexp(self.trans + e[t] + be[-1], 1))
        be = torch.stack(be[::-1])
        lm = al + be
        return torch.softmax(lm, 1)[:, 1].cpu().numpy()


def crf_inputs(T, prob4, X):
    p = np.clip(1 - prob4[:, 0], 1e-4, 1 - 1e-4)
    Z = np.column_stack([np.log(p / (1 - p)), p, prob4[:, 1:], X["sten_learned_max11"].values / 100.0,
                         X["hu_deficit_max11"].values, X["cal_area_max5"].values, X["sten_learned_grad"].values / 100.0])
    return Z.astype(np.float32)


def train_crf(Z, y, groups, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    m = ChainCRF(Z.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    seqs = [(torch.from_numpy(((Z[i] - mu) / sd).astype(np.float32)).to(DEV), torch.from_numpy((y[i] > 0).astype(np.int64)).to(DEV)) for i in groups]
    for ep in range(B2["CRF_EPOCHS"]):
        for j in rng.permutation(len(seqs)):
            x, yy = seqs[j]; loss = m.nll(x, yy) / len(yy)
            opt.zero_grad(); loss.backward(); opt.step()
    return m, mu, sd


def predict_crf(models, Z, groups):
    out = np.zeros(len(Z))
    for m, mu, sd in models:
        for i in groups:
            out[i] += m.marginals(torch.from_numpy(((Z[i] - mu) / sd).astype(np.float32)).to(DEV))
    return out / len(models)


def radial_matrix():
    A, B = p2_grid(); r = np.hypot(A, B).ravel()
    edges = np.linspace(0, B2["RMAX"], B2["NRAD"] + 1); M = np.zeros((len(r), B2["NRAD"]), np.float32)
    for k in range(B2["NRAD"]):
        m = (r >= edges[k]) & (r < edges[k + 1]); M[m, k] = 1.0 / max(m.sum(), 1)
    return M


def radial_profiles(xdir, strat, n, T_n, cache):
    cf = os.path.join(cache, f"radial_{n}.npy")
    if not os.path.exists(cf) and not os.path.exists(os.path.join(xdir, f"{n}_{strat}.npz")):
        log(f"WARNING: cross-sections of {n} not found; its radial profiles are set to zero")
        return np.zeros((len(T_n), 3 * B2["NRAD"]), np.float32), np.zeros(len(T_n), bool)
    if os.path.exists(cf):
        R = np.load(cf)
    else:
        with np.load(os.path.join(xdir, f"{n}_{strat}.npz")) as z:
            hu, lum, cal, seg, s = z["hu"], z["lum"], z["cal"], z["seg"], z["s"]
        xn, _ = p2_norm(hu, lum); M = radial_matrix(); N = len(xn)
        prof = [xn.reshape(N, -1) @ M, (lum.reshape(N, -1).astype(np.float32) / 255.0) @ M, (cal.reshape(N, -1).astype(np.float32) / 255.0) @ M]
        R = np.concatenate(prof, 1).astype(np.float32)
        key = np.round(s * 2).astype(int) + 100000 * seg.astype(int)
        np.save(cf.replace(".npy", "_key.npy"), key); np.save(cf, R)
    key = np.load(cf.replace(".npy", "_key.npy")); lut = {k: i for i, k in enumerate(key)}
    want = np.round(T_n.s.values * 2).astype(int) + 100000 * T_n.segment.values.astype(int)
    idx = np.array([lut.get(k, -1) for k in want])
    out = np.zeros((len(T_n), R.shape[1]), np.float32); ok = idx >= 0; out[ok] = R[idx[ok]]
    return out, ok


def unet_inputs(T, R):
    sc = np.column_stack([T.d_healthy_m.fillna(0).values, T.d_act_m.fillna(0).values, T.sten_learned.fillna(0).values / 100.0,
                          T.hu_deficit.fillna(0).values]).astype(np.float32)
    return np.concatenate([R, sc], 1)


class UNet1D(nn.Module):
    def __init__(self, nin, b=32):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.GroupNorm(8, o), nn.GELU(), nn.Dropout(0.1),
                                 nn.Conv1d(o, o, 5, padding=2), nn.GroupNorm(8, o), nn.GELU())
        self.e1, self.e2, self.e3 = blk(nin, b), blk(b, 2 * b), blk(2 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose1d(4 * b, 2 * b, 2, stride=2), blk(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose1d(2 * b, b, 2, stride=2), blk(2 * b, b)
        self.out = nn.Conv1d(b, 4, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(F.max_pool1d(a, 2)); c = self.e3(F.max_pool1d(b, 2))
        b = self.d2(torch.cat([self.u2(c), b], 1)); a = self.d1(torch.cat([self.u1(b), a], 1))
        return self.out(a)


def _pad4(x):
    L = x.shape[0]; P = int(np.ceil(L / 4) * 4)
    return np.pad(x, ((0, P - L), (0, 0))), L


def train_unet(X, y, groups, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = UNet1D(X.shape[1]).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=B2["LR"], weight_decay=1e-4)
    cnt = np.bincount(y, minlength=4).astype(float); w = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    seqs = []
    for i in groups:
        xp, L = _pad4(((X[i] - mu) / sd).astype(np.float32))
        seqs.append((torch.from_numpy(xp.T[None].copy()).to(DEV), torch.from_numpy(y[i].astype(np.int64)).to(DEV), L))
    net.train()
    for ep in range(B2["UNET_EPOCHS"]):
        for g in opt.param_groups:
            g["lr"] = B2["LR"] * (1 - ep / B2["UNET_EPOCHS"]) ** 0.9
        for j in rng.permutation(len(seqs)):
            x, yy, L = seqs[j]
            x = x * (1 + 0.05 * torch.randn(1, x.shape[1], 1, device=DEV)) + 0.05 * torch.randn_like(x)
            o = net(x)[0, :, :L].T
            pl = 1 - torch.softmax(o, -1)[:, 0]; tl = (yy > 0).float()
            loss = F.cross_entropy(o, yy, weight=w) + 1 - (2 * (pl * tl).sum() + 1) / (pl.sum() + tl.sum() + 1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    net.eval()
    return net, mu, sd


@torch.no_grad()
def predict_unet(models, X, groups):
    out = np.zeros((len(X), 4))
    for net, mu, sd in models:
        for i in groups:
            xp, L = _pad4(((X[i] - mu) / sd).astype(np.float32))
            out[i] += torch.softmax(net(torch.from_numpy(xp.T[None].copy()).to(DEV))[0, :, :L].T, -1).cpu().numpy()
    return out / len(models)


def best_threshold(T, groups, p, hyst_grid=False):
    best = (-1, None)
    for lo in B2["TGRID"]:
        his = [h for h in B2["TGRID"] + [0.9] if h >= lo] if hyst_grid else [None]
        for hi in his:
            sc = pooled_dice(T, masks_from_prob(T, groups, p, lo, hi))
            if sc > best[0]:
                best = (sc, (lo, hi))
    return best


def main_v2():
    from sklearn.metrics import roc_auc_score
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive"); MY = "/content/drive/MyDrive"
    else:
        MY = sys.argv[1]
    OUT1, OUT2, OUT3 = (os.path.join(MY, x) for x in (CFG["OUT_NAME"], P2["OUT_NAME"], P3["OUT_NAME"]))
    OP = os.path.join(MY, B2["OUT_NAME"]); PREV = os.path.join(MY, B2["PREV_NAME"], "cache")
    for d in ["tables", "figures", "downloads", "cache"]:
        os.makedirs(os.path.join(OP, d), exist_ok=True)
    log("=" * 90); log(f"PLAQUE BOUNDARY MODELS v2 -> {OP}  (device {DEV})"); log("=" * 90)
    folds = json.load(open(os.path.join(OUT1, "folds.json"))); fdir = os.path.join(OUT3, "feats"); xdir = os.path.join(OUT2, "xsec")
    strat = P2["LUMEN_STRATEGY"]; cache = os.path.join(OP, "cache"); allT, ch = [], []
    for f in sorted(set(folds.values())):
        cf = os.path.join(cache, f"fold{f}.csv")
        if os.path.exists(cf):
            allT.append(pd.read_csv(cf)); ch.append(json.load(open(cf + ".json"))); log(f"fold {f}: cached"); continue
        trf = sorted(glob.glob(os.path.join(fdir, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(fdir, f"fold{f}_test_*.csv")))
        Ttr, gtr = seg_groups(pd.concat([pd.read_csv(p) for p in trf], ignore_index=True))
        Tte, gte = seg_groups(pd.concat([pd.read_csv(p) for p in tef], ignore_index=True))
        ytr = np.clip(Ttr.ptype.values, 0, 3).astype(int); sp = inner_split(Ttr.volume.unique(), B2["INNER_FOLDS"], 11)
        info = dict(fold=f)
        Xa_tr, Xa_te = v3_gbm_point_features(Ttr), v3_gbm_point_features(Tte)
        ga_tr = stacked(Xa_tr, ytr, Ttr.volume, sp, gbm4); ga_te = gbm4(Xa_tr, ytr, Xa_te)
        yl = Ttr.lesion.values > 0; p = 1 - ga_tr[:, 0]; vals = np.unique(np.percentile(p, np.linspace(1, 99, 99)))
        you = [(p >= c)[yl].mean() + (p < c)[~yl].mean() - 1 for c in vals]; c0 = float(vals[int(np.argmax(you))])
        b1 = best_threshold(Ttr, gtr, 1 - ga_tr[:, 0], hyst_grid=True)
        info.update(M0_cut=c0, M1_low=b1[1][0], M1_high=b1[1][1])
        log(f"fold {f}: reference GBM done")
        Xc_tr, Xc_te = ctx_features(Ttr), ctx_features(Tte)
        gc_tr = stacked(Xc_tr, ytr, Ttr.volume, sp, gbm4); gc_te = gbm4(Xc_tr, ytr, Xc_te)
        b3 = best_threshold(Ttr, gtr, 1 - gc_tr[:, 0], hyst_grid=True); info.update(M3_low=b3[1][0], M3_high=b3[1][1])
        log(f"fold {f}: context GBM done")
        Z_tr, Z_te = crf_inputs(Ttr, gc_tr, Xc_tr), crf_inputs(Tte, gc_te, Xc_te)
        oof = np.zeros(len(Ttr))
        for k in range(B2["INNER_FOLDS"]):
            it = Ttr.volume.map(sp).values != k; ia, ib = np.where(it)[0], np.where(~it)[0]
            _, ga = seg_groups(Ttr[it]); _, gb = seg_groups(Ttr[~it])
            ms = [train_crf(Z_tr[ia], ytr[ia], ga, sd) for sd in B2["SEEDS"]]
            oof[ib] = predict_crf(ms, Z_tr[ib], gb)
        b4 = best_threshold(Ttr, gtr, oof); info.update(M4_thr=b4[1][0])
        q4 = predict_crf([train_crf(Z_tr, ytr, gtr, sd) for sd in B2["SEEDS"]], Z_te, gte)
        log(f"fold {f}: CRF done")
        Rtr = np.zeros((len(Ttr), 3 * B2["NRAD"]), np.float32); Rte = np.zeros((len(Tte), 3 * B2["NRAD"]), np.float32); miss = 0
        for TT, RR in [(Ttr, Rtr), (Tte, Rte)]:
            for n in TT.volume.unique():
                m = TT.volume.values == n; r, ok = radial_profiles(xdir, strat, n, TT[m], cache); RR[m] = r; miss += int((~ok).sum())
        info["radial_rows_missing"] = miss
        U_tr, U_te = unet_inputs(Ttr, Rtr), unet_inputs(Tte, Rte)
        oof5 = np.zeros((len(Ttr), 4))
        for k in range(B2["INNER_FOLDS"]):
            it = Ttr.volume.map(sp).values != k; ia, ib = np.where(it)[0], np.where(~it)[0]
            _, ga = seg_groups(Ttr[it]); _, gb = seg_groups(Ttr[~it])
            ms = [train_unet(U_tr[ia], ytr[ia], ga, sd) for sd in B2["SEEDS"]]
            oof5[ib] = predict_unet(ms, U_tr[ib], gb)
            log(f"fold {f}: U-Net inner fold {k} done")
        b5 = best_threshold(Ttr, gtr, 1 - oof5[:, 0]); info.update(M5_thr=b5[1][0])
        q5 = predict_unet([train_unet(U_tr, ytr, gtr, sd) for sd in B2["SEEDS"]], U_te, gte)
        log(f"fold {f}: U-Net done")
        Tte = Tte.copy(); Tte["fold"] = f
        Tte["p_M0"] = Tte["p_M1"] = 1 - ga_te[:, 0]; Tte["p_M3"] = 1 - gc_te[:, 0]; Tte["p_M4"] = q4; Tte["p_M5"] = 1 - q5[:, 0]
        for c in range(4):
            Tte[f"ga{c}"] = ga_te[:, c]; Tte[f"gc{c}"] = gc_te[:, c]; Tte[f"u{c}"] = q5[:, c]
        Tte["m_M0"] = masks_from_prob(Tte, gte, Tte.p_M0.values, c0).astype(float)
        Tte["m_M1"] = masks_from_prob(Tte, gte, Tte.p_M1.values, *b1[1]).astype(float)
        Tte["m_M3"] = masks_from_prob(Tte, gte, Tte.p_M3.values, *b3[1]).astype(float)
        Tte["m_M4"] = masks_from_prob(Tte, gte, q4, b4[1][0]).astype(float)
        Tte["m_M5"] = masks_from_prob(Tte, gte, Tte.p_M5.values, b5[1][0]).astype(float)
        Tte.to_csv(cf + ".part", index=False); os.replace(cf + ".part", cf); jdump(info, cf + ".json")
        allT.append(Tte); ch.append(info)
    T = pd.concat(allT, ignore_index=True)
    prev = sorted(glob.glob(os.path.join(PREV, "fold*.csv")))
    if prev:
        Pv = pd.concat([pd.read_csv(p)[["volume", "segment", "s", "m_M2", "p_seq", "q0", "q1", "q2", "q3"]] for p in prev], ignore_index=True)
        T = T.merge(Pv.rename(columns={"p_seq": "p_M2"}), on=["volume", "segment", "s"], how="left")
        T["m_M2"] = T.m_M2.fillna(0)
    names = {"M0": "GBM, Youden cut-off", "M1": "GBM + hysteresis", "M2": "GRU sequence model (previous run)",
             "M3": "Context GBM + hysteresis", "M4": "Context GBM + CRF", "M5": "Straightened-vessel 1D U-Net"}
    names = {k: v for k, v in names.items() if f"m_{k}" in T}
    typecols = {"M0": "ga", "M1": "ga", "M3": "gc", "M4": "gc", "M5": "u", "M2": "q"}
    L_all, rows = [], []
    y = T.lesion.values > 0
    for k, nm in names.items():
        L, Fp, Sg = extent_eval(T, f"m_{k}", k, {f: 0.5 for f in T.fold.unique()}); L_all.append(L)
        d = L[L.detected]; free = Sg.lesion_free_mm.sum(); lo, hi, _ = cluster_boot(L, lambda x: x.dice1d.mean(), B2["NBOOT"])
        tc = typecols[k]; pc = [f"{tc}{c}" for c in range(4)]
        acc = lesion_type_accuracy(T, T[pc].fillna(0).values)[0] if all(c in T for c in pc) else np.nan
        pcol = f"p_{k}"; auc = roc_auc_score(y, T[pcol].fillna(0)) if pcol in T else np.nan
        rows.append({"model": f"{k}: {nm}", "lesions detected": f"{int(L.detected.sum())}/{len(L)}",
                     "lesion Dice 1D (95 % CI)": f"{L.dice1d.mean():.3f} ({lo:.3f}-{hi:.3f})",
                     "pooled plaque Dice": f"{pooled_dice(T, T[f'm_{k}'].values > 0):.3f}",
                     "|start| mm": f"{d.start_err.abs().median():.1f}", "|end| mm": f"{d.end_err.abs().median():.1f}",
                     "length error mm": f"{d.len_err.mean():+.1f}", "false plaques / patient": f"{len(Fp) / T.volume.nunique():.1f}",
                     "false length / 100 mm": f"{100 * (Fp.length.sum() if len(Fp) else 0) / max(free, 1):.1f}",
                     "cross-section AUC": f"{auc:.3f}", "type accuracy": f"{acc:.3f}"})
    L = pd.concat(L_all, ignore_index=True); L.to_csv(os.path.join(OP, "tables", "lesion_extent.csv"), index=False)
    Sm = pd.DataFrame(rows); Sm.to_csv(os.path.join(OP, "tables", "summary.csv"), index=False)
    pd.DataFrame(ch).to_csv(os.path.join(OP, "tables", "settings_chosen_on_training_patients.csv"), index=False)
    tests = []
    for b in [k for k in ["M3", "M4", "M5"] if k in names]:
        for a in ["M0", "M1"]:
            pa = L[L.setting == a].set_index(["volume", "segment", "lesion"]); pb = L[L.setting == b].set_index(["volume", "segment", "lesion"])
            j = pa.join(pb, lsuffix="_a", rsuffix="_b"); dd = j.dice1d_b - j.dice1d_a
            p = stats.wilcoxon(j.dice1d_a, j.dice1d_b).pvalue if (dd != 0).any() else 1.0
            lo, hi, _ = cluster_boot(j.reset_index(), lambda x: (x.dice1d_b - x.dice1d_a).mean(), B2["NBOOT"])
            pd_a = pooled_dice(T, T[f"m_{a}"].values > 0); pd_b = pooled_dice(T, T[f"m_{b}"].values > 0)
            tests.append(dict(comparison=f"{b} vs {a}", lesion_dice_diff=dd.mean(), ci_lo=lo, ci_hi=hi, p=p, pooled_dice_a=pd_a, pooled_dice_b=pd_b))
    Tt = pd.DataFrame(tests); Tt["p_holm"] = holm(Tt.p.values); Tt.to_csv(os.path.join(OP, "tables", "tests.csv"), index=False)
    keys = list(names); cols = {"M0": "#999999", "M1": "#E69F00", "M2": "#CC79A7", "M3": "#009E73", "M4": "#0072B2", "M5": "#D55E00"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    b = axs[0].boxplot([L[L.setting == k].dice1d for k in keys], widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
    for patch, k in zip(b["boxes"], keys):
        patch.set_facecolor(cols[k])
    axs[0].set_title("Lesion extent Dice 1D (undetected = 0)", fontsize=10)
    b = axs[1].boxplot([L[(L.setting == k) & L.detected].len_err for k in keys], widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
    for patch, k in zip(b["boxes"], keys):
        patch.set_facecolor(cols[k])
    axs[1].axhline(0, color="k", ls="--", lw=0.8); axs[1].set_title("Length error of detected plaques (mm)", fontsize=10)
    det = [L[L.setting == k].detected.mean() for k in keys]; pdice = [pooled_dice(T, T[f"m_{k}"].values > 0) for k in keys]
    for k, xv, yv in zip(keys, det, pdice):
        axs[2].scatter(xv, yv, s=80, color=cols[k], edgecolor="k", zorder=3); axs[2].annotate(k, (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=9)
    axs[2].set_xlabel("fraction of lesions detected"); axs[2].set_ylabel("pooled plaque Dice (all cross-sections)")
    axs[2].set_title("Sensitivity vs boundary precision", fontsize=10)
    for ax in axs[:2]:
        ax.set_xticks(range(1, len(keys) + 1)); ax.set_xticklabels(keys)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.text(0.01, 0.005, "   ".join(f"{k} {v}" for k, v in names.items()), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OP, "figures", "models_summary.png"), dpi=300); plt.close(fig)
    COLT = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73"}
    les = T[T.lesion > 0].groupby(["volume", "segment"]).size().sort_values(ascending=False).index[:6]
    show = [("doctors", None)] + [(k, k) for k in ["M0", "M1", "M3", "M4", "M5"] if k in names]
    fig, axs = plt.subplots(len(les), 1, figsize=(11, (0.32 * len(show) + 0.45) * len(les) + 0.5))
    for ax, (v, sid) in zip(np.atleast_1d(axs), les):
        g = T[(T.volume == v) & (T.segment == sid)].sort_values("s"); s = g.s.values
        for r, (lab, k) in enumerate(show[::-1]):
            if k is None:
                arr = np.where(g.lesion > 0, np.clip(g.ptype, 1, 3), 0)
            else:
                tc = typecols[k]; arr = np.where(g[f"m_{k}"] > 0, np.argmax(g[[f"{tc}1", f"{tc}2", f"{tc}3"]].fillna(0).values, 1) + 1, 0)
            i = 0
            while i < len(arr):
                if arr[i] > 0:
                    j = i
                    while j + 1 < len(arr) and arr[j + 1] == arr[i]:
                        j += 1
                    ax.add_patch(plt.Rectangle((s[i], r + 0.15), s[j] - s[i] + 0.5, 0.7, color=COLT[int(arr[i])], ec="k", lw=0.3))
                    i = j + 1
                else:
                    i += 1
            ax.text(-1, r + 0.5, lab, ha="right", va="center", fontsize=7.5)
        ax.set_xlim(0, s[-1] + 0.5); ax.set_ylim(0, len(show)); ax.set_yticks([]); ax.tick_params(labelsize=7)
        ax.set_title(f"{v}, segment {sid} ({AHA.get(int(sid), '')})", fontsize=8.5, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("distance along the centreline (mm)", fontsize=8.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLT[t], label=n) for t, n in {1: "non-calcified", 2: "calcified", 3: "mixed"}.items()], loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0.06, 0, 1, 0.98)); fig.savefig(os.path.join(OP, "figures", "models_examples.png"), dpi=300); plt.close(fig)
    rep = [f"PLAQUE BOUNDARY MODELS v2   ({time.strftime('%Y-%m-%d %H:%M')})", "",
           "All models and settings were fixed before this run; every threshold was chosen on the TRAINING patients of each outer",
           "fold (3 inner folds, out-of-fold predictions); test patients were never used for any choice. Same post-processing for all.",
           "M3 adds +-5/+-10 mm context, gradients and distance-to-segment-end features to the GBM; M4 is a linear-chain CRF",
           "on the context-GBM output; M5 is a 1D U-Net on the straightened vessel (16-ring radial profiles of CT, lumen and calcium",
           "probability + learned healthy diameter), ensemble of seeds 0-2. M2 (GRU) is taken from the previous run.", "",
           "Settings chosen per fold:", pd.DataFrame(ch).round(3).to_string(index=False), "",
           Sm.set_index("model").T.to_string(), "",
           "Paired tests per lesion (lesion Dice 1D; Holm over all comparisons below; CI = patient bootstrap):",
           Tt.round(4).to_string(index=False)]
    open(os.path.join(OP, "report.txt"), "w").write("\n".join(rep)); print("\n".join(rep))
    zp = os.path.join("/content" if IN_COLAB else OP, "results_plaque_boundary_v2.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OP, sub, "*")):
                z.write(fp, os.path.join(sub, os.path.basename(fp)))
        z.write(os.path.join(OP, "report.txt"), "report.txt")
    shutil.copy(zp, os.path.join(OP, "downloads", os.path.basename(zp)))
    log("results:", zp)
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(zp)
        except Exception:
            log("automatic download blocked; the zip is in", os.path.join(OP, "downloads"))


main_v2()
