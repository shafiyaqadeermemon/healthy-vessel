import os, glob, numpy as np, pandas as pd
from google.colab import drive, files
drive.mount("/content/drive")
X = "/content/drive/MyDrive/rotterdam_plaque/xsec"
fs = sorted(glob.glob(os.path.join(X, "*_D_calcium_aware.npz"))) or sorted(glob.glob(os.path.join(X, "*.npz")))
print(len(fs), "cross-section files found in", X)
rows = []
for f in fs:
    vol = os.path.basename(f).split("_")[0]
    with np.load(f) as z:
        if "xyz" not in z.files:
            print("no xyz in", f); continue
        P, seg, s = z["xyz"], z["seg"], z["s"]
    rows.append(pd.DataFrame(dict(volume=vol, segment=seg.astype(int), s=np.round(s.astype(float), 3), x=P[:, 0], y=P[:, 1], z=P[:, 2])))
    print(f"{vol}: {len(s)} points")
D = pd.concat(rows, ignore_index=True)
out = "/content/paper2_centreline_xyz.csv"; D.to_csv(out, index=False, float_format="%.3f")
print(f"{D.volume.nunique()} patients, {len(D)} points -> {out}")
files.download(out)
