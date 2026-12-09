import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from google.colab import drive, files
drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive/rotterdam_plaque"
PICK = [("non-calcified", "dataset05", 3, 32.5), ("calcified", "dataset10", 3, 35.5), ("mixed", "dataset05", 9, 8.0), ("lesion-free", "dataset01", 4, 8.5)]
FOLD = {"dataset05": 0, "dataset10": 2, "dataset01": 1}
CTX, STEP, NPX = [3.0, 4.0, 5.0, 6.0], 0.5, 64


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


def norm(hu, lum):
    c = NPX // 2; core = lum[:, c - 2:c + 3, c - 2:c + 3] >= 128
    ref = float(np.median(hu[:, c - 2:c + 3, c - 2:c + 3][core])) if core.sum() > 50 else 300.0
    return np.clip(hu.astype(np.float32) / max(ref, 100.0), -1.0, 4.0)


out = {}
for name, vol, seg, s0 in PICK:
    with np.load(os.path.join(ROOT, "xsec", f"{vol}_D_calcium_aware.npz")) as z:
        d = {k: z[k] for k in ["hu", "lum", "cal", "seg", "s"]}
    xn = norm(d["hu"], d["lum"])
    m = np.where(d["seg"] == seg)[0]; i = m[np.argmin(np.abs(d["s"][m] - s0))]
    offs = [int(round(c / STEP)) for c in CTX]; idx = np.clip([i - o for o in offs[::-1]] + [i + o for o in offs], m.min(), m.max())
    x = np.concatenate([xn[idx], d["lum"][idx].astype(np.float32) / 255.0], 0)[None]
    net = UNet2D(4 * len(CTX)); net.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", f"healthy_D_calcium_aware_fold{FOLD[vol]}.pt"), map_location="cpu")); net.eval()
    with torch.no_grad():
        o = net(torch.from_numpy(x).float())[0].numpy()
    out[name] = np.stack([xn[i], d["lum"][i] / 255.0, d["cal"][i] / 255.0, o[0], 1 / (1 + np.exp(-o[1]))]).astype(np.float32)
    print(name, vol, seg, float(d["s"][i]), "ok")
np.savez_compressed("/content/paper2_cross_sections.npz", **out)
files.download("/content/paper2_cross_sections.npz")
