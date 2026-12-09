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


ABL = dict(TAG="PAPER2_v4_ablation_features", OUT_NAME="rotterdam_plaque_v4_ablation", V3_NAME="rotterdam_plaque_v3")
_ROLL = lambda cols: [f"{c}_{a}{w}" for c in cols for a in ("max", "mean") for w in (5, 11)]
POS = ["segment", "rel_pos"]
SETS = {
    "position": POS,
    "classic+calcium": ["d_act_m", "area_act", "d_classic", "sten_classic", "cal_area"] + _ROLL(["sten_classic", "cal_area"]) + POS,
    "healthy+calcium": ["d_act_m", "area_act", "d_healthy_m", "area_healthy", "sten_learned", "hu_deficit", "cal_area"]
                       + _ROLL(["sten_learned", "hu_deficit", "cal_area"]) + POS,
    "healthy only": ["d_act_m", "area_act", "d_healthy_m", "area_healthy", "sten_learned", "hu_deficit"] + _ROLL(["sten_learned", "hu_deficit"]) + POS,
    "all": None,
}
SEG_SETS = {
    "position": ["segment"],
    "classic+calcium": ["segment", "length", "sc_max", "cal_max", "cal_sum", "dmin"],
    "healthy+calcium": ["segment", "length", "sl_max", "sl_mean", "hu_max", "hu_mean", "dh_mean", "frac30", "cal_max", "cal_sum", "dmin"],
    "healthy only": ["segment", "length", "sl_max", "sl_mean", "hu_max", "hu_mean", "dh_mean", "frac30", "dmin"],
    "all": None,
}


def main_ablation():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT1 = os.path.join("/content/drive/MyDrive", CFG["OUT_NAME"]); V3 = os.path.join("/content/drive/MyDrive", ABL["V3_NAME"])
        OUT4 = os.path.join("/content/drive/MyDrive", ABL["OUT_NAME"])
    else:
        OUT1, V3, OUT4 = sys.argv[1], sys.argv[2], sys.argv[3]
    for d in ["tables", "figures", "downloads"]:
        os.makedirs(os.path.join(OUT4, d), exist_ok=True)
    log("=" * 90); log(f"{ABL['TAG']}: feature ablation of the gradient-boosting model   results -> {OUT4}"); log("=" * 90)
    folds = json.load(open(os.path.join(OUT1, "folds.json")))
    fdir = os.path.join(V3, "feats")
    if not glob.glob(os.path.join(fdir, "*.csv")):
        sys.exit(f"no saved features in {fdir}: run PAPER2_v3_transformer_classifier_masked first")
    Tall, Sall = [], []
    for f in sorted(set(folds.values())):
        trf = sorted(glob.glob(os.path.join(fdir, f"fold{f}_train_*.csv"))); tef = sorted(glob.glob(os.path.join(fdir, f"fold{f}_test_*.csv")))
        if not trf or not tef:
            log(f"fold {f}: features missing, skipped"); continue
        Ttr = pd.concat([pd.read_csv(p) for p in trf], ignore_index=True)
        Xtr_all = v3_gbm_point_features(Ttr); ytr = np.clip(Ttr.ptype.values, 0, 3)
        Str_all = v3_gbm_segment_features(Ttr).dropna(subset=["qca"])
        for p in tef:
            T = pd.read_csv(p); X = v3_gbm_point_features(T); Sg = v3_gbm_segment_features(T)
            for name, cols in SETS.items():
                cols = list(Xtr_all.columns) if cols is None else cols
                gc = HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xtr_all[cols], ytr)
                pr = gc.predict_proba(X[cols]); pr = np.column_stack([pr[:, list(gc.classes_).index(c)] if c in gc.classes_ else np.zeros(len(T)) for c in range(4)])
                T[f"pl_{name}"] = 1 - pr[:, 0]
                for c in [1, 2, 3]:
                    T[f"p{c}_{name}"] = pr[:, c]
                sc = [c for c in Str_all.columns if c not in ("volume", "qca")] if SEG_SETS[name] is None else SEG_SETS[name]
                gr = HistGradientBoostingRegressor(max_iter=P3["G_MAX_ITER"], random_state=P3["SEED"]).fit(Str_all[sc], Str_all.qca)
                Sg[f"sten_{name}"] = np.clip(gr.predict(Sg[sc]), 0, 100)
            Sg["fold"] = f; T["fold"] = f
            Tall.append(T); Sall.append(Sg)
        log(f"fold {f}: {len(tef)} test patients done")
    T = pd.concat(Tall, ignore_index=True); S = pd.concat(Sall, ignore_index=True)
    T.to_csv(os.path.join(OUT4, "tables", "points_ablation.csv"), index=False); S.to_csv(os.path.join(OUT4, "tables", "segments_ablation.csv"), index=False)
    names = list(SETS)
    rep = [f"{ABL['TAG']}   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"{T.volume.nunique()} patients; cross-fitted features from PAPER2_v3; identical gradient-boosting settings for all feature sets",
           "main pre-specified comparison: healthy+calcium vs classic+calcium (same calcium information, only the reference differs)", ""]
    free = T.lesion == 0
    rep.append("A. Lesion detection, cross-section level: AUC")
    rep.append("   " + f"{'plaque type':15s} {'n':>5s} " + " ".join(f"{n:>16s}" for n in names))
    diffs = []
    for pt, lab in [(None, "any"), (1, "non-calcified"), (2, "calcified"), (3, "mixed")]:
        pos = (T.lesion > 0) if pt is None else (T.ptype == pt)
        sel = pos | free; Tt = T[sel]; y = pos[sel]
        au = {n: p2_auc(Tt[f"pl_{n}"], y) for n in names}
        rep.append("   " + f"{lab:15s} {int(y.sum()):5d} " + " ".join(f"{au[n]:16.3f}" for n in names))
        for a, b in [("healthy+calcium", "classic+calcium"), ("all", "classic+calcium"), ("classic+calcium", "position"), ("healthy only", "position")]:
            ci = p2_boot_auc_diff(Tt, y, f"pl_{a}", f"pl_{b}", P2["NBOOT"])
            diffs.append(dict(type=lab, comparison=f"{a} - {b}", diff=au[a] - au[b], lo=ci[0], hi=ci[1]))
    D = pd.DataFrame(diffs); D.to_csv(os.path.join(OUT4, "tables", "auc_differences.csv"), index=False)
    rep += ["", "   AUC differences (95% CI, patient bootstrap)"]
    rep += [f"   {r.type:15s} {r.comparison:36s} {r['diff']:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})" for _, r in D.iterrows()]
    rep += ["", "B. Lesion level (nested cut-off; detected if any cross-section of the lesion exceeds it)"]
    Tl = T.copy(); Tl["y"] = Tl.lesion > 0
    for n in names:
        det, _ = p2_nested_cut(Tl, f"pl_{n}", Tl.y); Tl["det"] = det
        les = Tl[Tl.y].groupby(["volume", "segment", "lesion"]).agg(det=("det", "max"), ptype=("ptype", "max"))
        parts = [f"{CLASSES[p]} {int(les[les.ptype == p].det.sum())}/{int((les.ptype == p).sum())}" for p in [1, 2, 3]]
        rep.append(f"   {n:16s} detected {int(les.det.sum())}/{len(les)} ({', '.join(parts)}); lesion-free cross-sections flagged {Tl[~Tl.y].det.mean() * 100:.1f}%")
    rep += ["", "C. Plaque type of the annotated lesions (lesion-level accuracy)"]
    LES = list(T[T.lesion > 0].groupby(["volume", "segment", "lesion"]))
    for n in names:
        yt = np.array([int(g.ptype.max()) for _, g in LES]); yp = np.array([1 + int(np.argmax(g[[f"p{c}_{n}" for c in [1, 2, 3]]].sum().values)) for _, g in LES])
        rec = ", ".join(f"{CLASSES[c]} {np.mean(yp[yt == c] == c):.2f}" for c in [1, 2, 3] if (yt == c).any())
        rep.append(f"   {n:16s} accuracy {np.mean(yt == yp):.3f}  (recall: {rec})")
    Sq = S.dropna(subset=["qca"])
    rep += ["", f"D. Segment stenosis vs QCA (gradient-boosting regressor; n = {len(Sq)} segments)"]
    for n in names:
        c = f"sten_{n}"; det, _ = p2_nested_cut(Sq, c, Sq.qca >= CFG["SIG_QCA"]); b = binary_stats(det.values, (Sq.qca >= CFG["SIG_QCA"]).values)
        rep.append(f"   {n:16s} Spearman {stats.spearmanr(Sq[c], Sq.qca)[0]:.3f}  MAE {np.mean(np.abs(Sq[c] - Sq.qca)):.1f}  "
                   f"sens {b['sens']:.2f}  spec {b['spec']:.2f}  PPV {b['ppv']:.2f}")
    ea, eb = np.abs(Sq["sten_healthy+calcium"] - Sq.qca), np.abs(Sq["sten_classic+calcium"] - Sq.qca)
    if np.any(ea != eb):
        rep.append(f"   paired Wilcoxon |error| healthy+calcium vs classic+calcium: p = {stats.wilcoxon(ea, eb).pvalue:.3f}")
    open(os.path.join(OUT4, "report.txt"), "w").write("\n".join(rep)); print("\n".join(rep))
    fig, ax = plt.subplots(figsize=(8, 3.8)); w = 0.16; types = ["any", "non-calcified", "calcified", "mixed"]
    hatch = ["", "//", "..", "xx", "\\\\"]; colsb = ["#BBBBBB", "#E64B35", "#00A087", "#8491B4", "#3C5488"]
    for k, n in enumerate(names):
        vals = []
        for pt in [None, 1, 2, 3]:
            pos = (T.lesion > 0) if pt is None else (T.ptype == pt); sel = pos | free
            vals.append(p2_auc(T[sel][f"pl_{n}"], pos[sel]))
        ax.bar(np.arange(4) + (k - 2) * w, vals, w, label=n, color=colsb[k], hatch=hatch[k], edgecolor="k", lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(types, fontsize=8.5); ax.set_ylim(0.4, 1.0); ax.axhline(0.5, color="grey", lw=0.6)
    ax.set_ylabel("AUC (lesion cross-sections)", fontsize=8.5); ax.legend(fontsize=7, ncol=3); ax.set_title("Feature ablation of the gradient-boosting model", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT4, "figures", "ablation_auc.png"), dpi=140); plt.close(fig)
    zp = os.path.join("/content" if IN_COLAB else OUT4, f"{ABL['TAG']}_results_{time.strftime('%Y%m%d_%H%M')}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["tables", "figures"]:
            for fp in glob.glob(os.path.join(OUT4, sub, "*")):
                if not fp.endswith("points_ablation.csv"):
                    z.write(fp, os.path.join(sub, os.path.basename(fp)))
        z.write(os.path.join(OUT4, "report.txt"), "report.txt")
    shutil.copy(zp, os.path.join(OUT4, "downloads", os.path.basename(zp)))
    log("results zip:", os.path.basename(zp), "| also saved in", os.path.join(OUT4, "downloads"))
    if IN_COLAB:
        from google.colab import files
        try:
            files.download(zp)
        except Exception as e:
            log(f"automatic download blocked ({e}); the zip is in {os.path.join(OUT4, 'downloads')}")


EXT2 = dict(ICX_DIR="ImageCAS_X", OUT_NAME="rotterdam_plaque_external", MIN_BRANCH_MM=10.0, NBOOT=2000, SEED=0)
BRANCH = {1: "LM", 2: "LAD", 3: "LCx", 4: "D1", 5: "D2", 6: "OM1", 7: "OM2", 8: "IM", 9: "RCA", 10: "R-PDA",
          11: "R-PLA", 12: "L-PDA", 13: "L-PLA"}
_R = lambda cols: [f"{c}_{a}{w}" for c in cols for a in ("max", "mean") for w in (5, 11)]
EXT_SETS = {
    "classic+calcium": ["d_act_m", "area_act", "d_classic", "sten_classic", "cal_area"] + _R(["sten_classic", "cal_area"]),
    "healthy+calcium": ["d_act_m", "area_act", "d_healthy_m", "area_healthy", "sten_learned", "hu_deficit", "cal_area"]
                       + _R(["sten_learned", "hu_deficit", "cal_area"]),
    "all (no position)": None,
}


def load_lps(path):
    import nibabel as nib
    im = nib.as_closest_canonical(nib.load(path))
    a = np.asanyarray(im.dataobj)[::-1, ::-1, :]
    sp = np.array(im.header.get_zooms()[:3], float)
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0))), sp[::-1]


def zoom_to(a, sp, t, order):
    return ndimage.zoom(a, np.asarray(sp) / t, order=order, mode="nearest", grid_mode=False)


def longest_path(skel):
    pts = np.argwhere(skel)
    if len(pts) < 2:
        return pts
    index = {tuple(p): k for k, p in enumerate(pts)}
    offs = [np.array(o) for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)]
    nbr = [[index[q] for q in (tuple(p + o - 1) for o in offs) if q in index] for p in pts]

    def bfs(src):
        dist = np.full(len(pts), -1); prev = np.full(len(pts), -1); dist[src] = 0; queue = [src]; h = 0
        while h < len(queue):
            u = queue[h]; h += 1
            for v in nbr[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1; prev[v] = u; queue.append(v)
        return dist, prev
    d0, _ = bfs(0); a = int(np.argmax(d0)); d1, prev = bfs(a); b = int(np.argmax(d1))
    path = [b]
    while path[-1] != a and prev[path[-1]] >= 0:
        path.append(prev[path[-1]])
    return pts[path[::-1]]


def branch_centrelines(lab, t):
    from skimage.morphology import skeletonize
    out = {}
    for k in BRANCH:
        m = lab == k
        if m.sum() < 30:
            continue
        lab_c, n = ndimage.label(m, ndimage.generate_binary_structure(3, 3))
        if n > 1:
            m = lab_c == (np.argmax(np.bincount(lab_c.ravel())[1:]) + 1)
        zz, yy, xx = np.where(m); lo = np.maximum([zz.min() - 2, yy.min() - 2, xx.min() - 2], 0)
        sub = m[lo[0]:zz.max() + 3, lo[1]:yy.max() + 3, lo[2]:xx.max() + 3]
        sk = skeletonize(sub.astype(np.uint8)) > 0
        path = longest_path(sk)
        if len(path) < 2:
            continue
        P = (path + lo)[:, ::-1].astype(float) * t
        P = ndimage.gaussian_filter1d(P, 2, axis=0, mode="nearest")
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        if L >= EXT2["MIN_BRANCH_MM"]:
            out[k] = P
    return out


def ext_xsections(ct_r, lum8, cal8, cls, t):
    origin = np.zeros(3); A, B = p2_grid(); out = {k: [] for k in ["hu", "lum", "cal", "seg", "s"]}
    for sid, P0 in sorted(cls.items()):
        P, s, _ = resample_polyline(P0, P2["STEP"])
        if s[-1] < 4.0:
            continue
        E1, E2 = p2_frames(P)
        W = P[:, None, None, :] + A[None, ..., None] * E1[:, None, None, :] + B[None, ..., None] * E2[:, None, None, :]
        out["hu"].append(np.round(sample(ct_r, origin, t, W)).astype(np.int16))
        out["lum"].append(np.round(sample(lum8, origin, t, W)).astype(np.uint8))
        out["cal"].append(np.round(sample(cal8, origin, t, W)).astype(np.uint8))
        out["seg"].append(np.full(len(P), sid)); out["s"].append(s)
    d = {k: np.concatenate(v) for k, v in out.items()}
    n = len(d["s"]); d["les"] = np.zeros(n, int); d["ptype"] = np.zeros(n, int); d["grade"] = np.zeros(n, int); d["qca"] = np.full(n, np.nan)
    d["xn"], _ = p2_norm(d["hu"], d["lum"])
    return d


def branch_stenosis(T):
    rows = []
    for sid, g in T.groupby("segment"):
        s = g.s.values; inner = (s >= P2["END_MM"]) & (s <= s[-1] - P2["END_MM"])
        r = dict(branch=BRANCH.get(int(sid), str(sid)), length_mm=float(s[-1]))
        for m, ref in [("learned", "d_healthy_m"), ("classic", "d_classic")]:
            el = inner & (g.d_act_m.values > 0) & (np.nan_to_num(g[ref].values) >= P2["MIN_REF_MM"])
            r[f"sten_{m}"] = float(np.nanmax(g[f"sten_{m}"].values[el])) if el.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def healthy_dice(D, hl):
    out = []
    for i in range(len(hl)):
        a = component_at_centre(D["lum"][i] >= 128, P2["PX"]); h = component_at_centre(hl[i] >= 0.5, P2["PX"])
        if a.any() or h.any():
            out.append(2 * (a & h).sum() / max(a.sum() + h.sum(), 1))
    return np.array(out)


def boot_ci(y, s, nb, rng, other=None):
    y = np.asarray(y, bool); s = np.asarray(s, float); vals = []
    for _ in range(nb):
        k = rng.integers(0, len(y), len(y))
        if y[k].all() or (~y[k]).all():
            continue
        a = p2_auc(s[k], y[k]); vals.append(a - p2_auc(np.asarray(other)[k], y[k]) if other is not None else a)
    return np.percentile(vals, [2.5, 97.5]), np.asarray(vals)


def main_external2():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.stats import wilcoxon
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    if IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive"); MY = "/content/drive/MyDrive"
    else:
        MY = sys.argv[1]
    for pkg in ["nibabel", "openpyxl", "scikit-image"]:
        if importlib.util.find_spec(pkg if pkg != "scikit-image" else "skimage") is None:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg], check=True)
    ICX = os.path.join(MY, EXT2["ICX_DIR"]); OP = os.path.join(MY, EXT2["OUT_NAME"])
    for d in ["cases", "tables", "downloads"]:
        os.makedirs(os.path.join(OP, d), exist_ok=True)
    OUT1 = os.path.join(MY, CFG["OUT_NAME"]); OUT2 = os.path.join(MY, P2["OUT_NAME"]); V3 = os.path.join(MY, "rotterdam_plaque_v3")
    log("=" * 90); log(f"PAPER 2 - EXTERNAL TEST ON ImageCAS-X -> {OP}  (device {DEV})"); log("=" * 90)
    strat = P2["LUMEN_STRATEGY"]
    need = [os.path.join(OUT1, "ckpt", f"{strat}_fold{f}_final.pt") for f in range(3)] + \
           [os.path.join(OUT2, "ckpt", f"healthy_{strat}_fold{f}.pt") for f in range(3)]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        sys.exit("missing model files:\n  " + "\n  ".join(miss))
    feat_files = sorted(glob.glob(os.path.join(V3, "feats", "fold*_test_*.csv")))
    if len(feat_files) < 18:
        sys.exit(f"only {len(feat_files)} Rotterdam feature files in {V3}/feats (18 expected)")
    dpath = [p for p in [os.path.join(ICX, "Descriptors.xlsx"), os.path.join(ICX, "Descriptors.csv")] if os.path.exists(p)]
    if not dpath:
        sys.exit(f"Descriptors.xlsx not found in {ICX}")
    desc = pd.read_excel(dpath[0]) if dpath[0].endswith(".xlsx") else pd.read_csv(dpath[0])
    idc = [c for c in desc.columns if "scan" in str(c).lower() or str(c).lower() in ("id", "case")][0]
    dc = [c for c in desc.columns if "disease" in str(c).lower()][0]
    qc = [c for c in desc.columns if "quality" in str(c).lower()]
    dis = {str(int(a)): str(b).strip().lower() in ("yes", "1", "true", "y") for a, b in zip(desc[idc], desc[dc]) if pd.notna(a)}
    qual = {str(int(a)): b for a, b in zip(desc[idc], desc[qc[0]])} if qc else {}
    vdir, gdir = os.path.join(ICX, "volumes"), os.path.join(ICX, "segmentations")
    lst = os.path.join(ICX, "filelist", "paper2_external_100.txt")
    if os.path.exists(lst):
        ids = [l.split(",")[0].strip() for l in open(lst) if l.strip()]; split = "paper2_external_100.txt"
    else:
        tst = [l.strip() for l in open(os.path.join(ICX, "filelist", "test.txt")) if l.strip()]
        exc = {l.strip() for l in open(os.path.join(ICX, "filelist", "exclude.txt")) if l.strip()} if os.path.exists(os.path.join(ICX, "filelist", "exclude.txt")) else set()
        ids = [i for i in tst if i not in exc]; split = "PILOT: all downloaded test scans (paper2_external_100.txt not found)"
    ids = sorted([i for i in ids if i in dis and os.path.exists(os.path.join(vdir, f"{i}.img.nii.gz"))
                  and os.path.exists(os.path.join(gdir, f"{i}.coronary.nii.gz"))], key=int)
    log(f"{len(ids)} scans ({split}): {sum(dis[i] for i in ids)} with disease, {sum(not dis[i] for i in ids)} without")
    if len(ids) < 4:
        sys.exit("too few scans")
    t = CFG["TARGET_MM"]
    segm = []
    for f in range(3):
        m = UNet3D(CFG["BASE"], out_ch=2).to(DEV); m.load_state_dict(torch.load(need[f], map_location=DEV)); m.eval(); segm.append(m)
    near = P2["CTX_CANDIDATES"]["near"]; hmods = []
    for f in range(3):
        m = UNet2D(4 * len(near), P2["BASE"]).to(DEV); m.load_state_dict(torch.load(need[3 + f], map_location=DEV)); m.eval(); hmods.append(m)
    Tr = pd.concat([pd.read_csv(p) for p in feat_files], ignore_index=True)
    Xr = v3_gbm_point_features(Tr).drop(columns=["segment", "rel_pos"]); yr = np.clip(Tr.ptype.values, 0, 3)
    gbm = {}
    for name, cols in EXT_SETS.items():
        cols = list(Xr.columns) if cols is None else cols
        gbm[name] = (cols, HistGradientBoostingClassifier(max_iter=P3["G_MAX_ITER"], class_weight="balanced", random_state=P3["SEED"]).fit(Xr[cols], yr))
    log(f"gradient boosting trained on {Tr.volume.nunique()} Rotterdam patients, {len(Tr)} cross-sections")
    for n_done, i in enumerate(ids):
        cf = os.path.join(OP, "cases", f"{i}.json")
        if os.path.exists(cf):
            continue
        t0 = time.time()
        ct, sp = load_lps(os.path.join(vdir, f"{i}.img.nii.gz")); gt, sp2 = load_lps(os.path.join(gdir, f"{i}.coronary.nii.gz"))
        ct_r = np.clip(zoom_to(ct.astype(np.float32), sp, t, 1), -1024, 3071).astype(np.int16); del ct
        gt_r = zoom_to(gt.astype(np.uint8), sp2, t, 0)
        sh_ = np.minimum(ct_r.shape, gt_r.shape); ct_r = ct_r[:sh_[0], :sh_[1], :sh_[2]]; gt_r = gt_r[:sh_[0], :sh_[1], :sh_[2]]
        pr = [predict(m, ct_r) for m in segm]
        lum8 = np.round(np.mean([p[0].astype(np.float32) for p in pr], 0)).astype(np.uint8)
        cal8 = np.round(np.mean([p[1].astype(np.float32) for p in pr], 0)).astype(np.uint8); del pr
        cls = branch_centrelines(gt_r, t)
        if not cls:
            jdump(dict(id=i, error="no branch centreline"), cf); continue
        D = ext_xsections(ct_r, lum8, cal8, cls, t); D["ctx"] = p2_context_index(D, near)
        del ct_r, lum8, cal8, gt_r
        Ts, probs, dices = [], {k: [] for k in EXT_SETS}, []
        for f, hm in enumerate(hmods):
            hx, hl = p2_predict(hm, D, D["ctx"]); T = p2_point_table(D, hx, hl, i, f); Ts.append(T)
            X = v3_gbm_point_features(T)
            for name, (cols, g) in gbm.items():
                pp = g.predict_proba(X[cols]); probs[name].append(1 - pp[:, list(g.classes_).index(0)])
            dices.append(healthy_dice(D, hl))
        T = Ts[0].copy()
        for c in ["d_healthy_m", "sten_learned", "hu_deficit", "area_healthy"]:
            T[c] = np.mean([x[c].values for x in Ts], 0)
        bs = branch_stenosis(T)
        res = dict(id=i, disease=bool(dis[i]), quality=str(qual.get(i, "")), n_sections=int(len(T)), n_branches=int(len(cls)),
                   centreline_mm=float(sum(len(x) for x in [T]) * P2["STEP"]), healthy_dice=float(np.mean(np.concatenate(dices))),
                   hu_deficit_mean=float(T.hu_deficit.mean()), branches=bs.to_dict(orient="list"))
        for name in EXT_SETS:
            p = np.mean(probs[name], 0)
            res[f"p95_{name}"] = float(np.percentile(p, 95)); res[f"frac50_{name}"] = float((p >= 0.5).mean())
        jdump(res, cf)
        log(f"[{n_done + 1}/{len(ids)}] scan {i} ({'disease' if dis[i] else 'no disease'}): {len(cls)} branches, {len(T)} sections, "
            f"p95 healthy+calcium {res['p95_healthy+calcium']:.3f}, healthy Dice {res['healthy_dice']:.3f}  ({time.time() - t0:.0f} s)")
    R = [json.load(open(os.path.join(OP, "cases", f"{i}.json"))) for i in ids if os.path.exists(os.path.join(OP, "cases", f"{i}.json"))]
    R = [r for r in R if "error" not in r]
    S = pd.DataFrame([{k: v for k, v in r.items() if k != "branches"} for r in R]); S.to_csv(os.path.join(OP, "tables", "per_scan.csv"), index=False)
    B = pd.concat([pd.DataFrame(r["branches"]).assign(id=r["id"], disease=r["disease"]) for r in R], ignore_index=True)
    B.to_csv(os.path.join(OP, "tables", "per_branch.csv"), index=False)
    rng = np.random.default_rng(EXT2["SEED"]); y = S.disease.values
    rep = [f"PAPER 2 - EXTERNAL TEST ON ImageCAS-X   ({time.strftime('%Y-%m-%d %H:%M')})",
           f"{len(S)} scans ({split}): {int(y.sum())} with coronary disease, {int((~y).sum())} without",
           "gradient boosting trained on all 18 Rotterdam patients, no position features; lumen/calcium = mean of 3 fold models of D;",
           "healthy reference = each of the 3 fold healthy-vessel networks, probabilities and reference values averaged", ""]
    rep.append("E1. Scan-level disease, AUC of the 95th percentile of the lesion probability (95% CI, scan bootstrap)")
    for name in EXT_SETS:
        a = p2_auc(S[f"p95_{name}"], y); ci, _ = boot_ci(y, S[f"p95_{name}"], EXT2["NBOOT"], rng)
        a2 = p2_auc(S[f"frac50_{name}"], y)
        rep.append(f"   {name:20s} AUC {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f})   [secondary: fraction of centreline with p >= 0.5, AUC {a2:.3f}]")
    d = p2_auc(S["p95_healthy+calcium"], y) - p2_auc(S["p95_classic+calcium"], y)
    ci, vals = boot_ci(y, S["p95_healthy+calcium"], EXT2["NBOOT"], rng, other=S["p95_classic+calcium"])
    p_one = min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))
    rep.append(f"   healthy+calcium - classic+calcium: {d:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f}), bootstrap p = {p_one:.3f}")
    rep += ["", "E2. Branch stenosis (%) in scans WITHOUT disease (true value ~0; lower is better) and WITH disease"]
    for lab, sub in [("without disease", B[~B.disease]), ("with disease", B[B.disease])]:
        ok = sub.dropna(subset=["sten_learned", "sten_classic"])
        if len(ok) < 5:
            continue
        p = wilcoxon(ok.sten_learned, ok.sten_classic).pvalue
        rep.append(f"   {lab:16s} {len(ok)} branches in {ok.id.nunique()} scans: learned mean {ok.sten_learned.mean():.1f} (median {ok.sten_learned.median():.1f}), "
                   f"classic mean {ok.sten_classic.mean():.1f} (median {ok.sten_classic.median():.1f}); "
                   f">= 50 %: learned {(ok.sten_learned >= 50).mean():.1%}, classic {(ok.sten_classic >= 50).mean():.1%}; Wilcoxon p = {p:.2g}")
    rep += ["", "E3. Agreement of the predicted healthy lumen with the measured lumen (Dice, mean per scan)"]
    for lab, sub in [("without disease", S[~S.disease]), ("with disease", S[S.disease])]:
        rep.append(f"   {lab:16s} {sub.healthy_dice.mean():.3f} (SD {sub.healthy_dice.std():.3f}, n = {len(sub)})   [Rotterdam lesion-free: 0.835]")
    rep.append(f"   HU deficit, mean per scan: without disease {S[~S.disease].hu_deficit_mean.mean():.3f}, with disease {S[S.disease].hu_deficit_mean.mean():.3f}")
    if S.quality.astype(str).str.len().max() > 0:
        rep += ["", "By image quality: n, AUC (healthy+calcium)"]
        for q, sub in S.groupby("quality"):
            yy = sub.disease.values
            rep.append(f"   quality {q}: n = {len(sub)}, AUC {p2_auc(sub['p95_healthy+calcium'], yy):.3f}" if 0 < yy.sum() < len(yy) else f"   quality {q}: n = {len(sub)}")
    txt = "\n".join(rep); open(os.path.join(OP, "report.txt"), "w").write(txt); print(txt)
    zp = os.path.join(OP, "downloads", f"results_paper2_external_{time.strftime('%Y%m%d_%H%M')}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(OP, "report.txt"), "report.txt")
        for p in glob.glob(os.path.join(OP, "tables", "*.csv")):
            z.write(p, os.path.join("tables", os.path.basename(p)))
    log("results zip:", zp)
    if IN_COLAB:
        try:
            from google.colab import files
            files.download(zp)
        except Exception as e:
            log(f"automatic download blocked ({e}); the zip is in {os.path.join(OP, 'downloads')}")


if __name__ == "__main__":
    main_external2()
