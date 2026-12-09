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


if __name__ == "__main__":
    if os.environ.get("RS_LOCAL_TEST"):
        CFG.update(TARGET_MM=0.8, PATCH=32, BASE=4, BATCH=1, ITERS=6, WORKERS=0, INFER_BATCH=8, FOLDS_TO_RUN=[0, 1])
    main()
