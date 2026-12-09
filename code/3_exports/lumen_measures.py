import os, glob, numpy as np, pandas as pd
from scipy import ndimage
from google.colab import drive, files
drive.mount("/content/drive")
X = "/content/drive/MyDrive/rotterdam_plaque/xsec"; PX = 0.125; N = 64
g = (np.arange(N) - (N - 1) / 2) * PX; A, B = np.meshgrid(g, g, indexing="ij"); ROI = np.hypot(A, B) <= 3.0
ANG = np.deg2rad(np.arange(0, 180, 5)); DIRS = np.stack([np.cos(ANG), np.sin(ANG)], 1)


def centre_component(mask, max_mm=1.0):
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask)
    c = N // 2
    if lab[c, c] > 0:
        return lab == lab[c, c]
    yy, xx = np.nonzero(lab); d = np.hypot(yy - c, xx - c) * PX; j = int(np.argmin(d))
    return lab == lab[yy[j], xx[j]] if d[j] <= max_mm else np.zeros_like(mask)


def min_caliper(m):
    if m.sum() < 2:
        return 2 * np.sqrt(m.sum() * PX * PX / np.pi)
    pts = np.argwhere(m) * PX
    proj = pts @ DIRS.T
    return float((proj.max(0) - proj.min(0)).min() + PX)


rows = []
for f in sorted(glob.glob(os.path.join(X, "*_D_calcium_aware.npz"))):
    vol = os.path.basename(f).split("_")[0]
    with np.load(f) as z:
        lum, seg, s = z["lum"].astype(np.float32) / 255.0, z["seg"], z["s"]
    for i in range(len(s)):
        p = lum[i]
        m50 = centre_component(p >= 0.5); m30 = centre_component(p >= 0.3)
        region = ndimage.binary_dilation(m30, iterations=2) & ROI if m30.any() else np.zeros_like(m30)
        a_soft = float(p[region].sum()) * PX * PX
        rows.append((vol, int(seg[i]), round(float(s[i]), 3), 2 * np.sqrt(m50.sum() * PX * PX / np.pi), 2 * np.sqrt(m30.sum() * PX * PX / np.pi),
                     2 * np.sqrt(a_soft / np.pi), min_caliper(m50)))
    print(vol, len(s), "sections")
D = pd.DataFrame(rows, columns=["volume", "segment", "s", "d_eq50", "d_eq30", "d_soft", "d_min50"])
out = "/content/paper2_lumen_measures.csv"; D.to_csv(out, index=False, float_format="%.4f"); print(len(D), "rows ->", out)
files.download(out)
