"""Why W2S's GAT residual std is 0.80-0.91 at 8-11 photons (micro_diag.py, 62016766), not ~1. One channel, the first
`n` training FOVs, the pooled (a, b) from w2s.json. Per fine photon bin: the measured temporal variance over the
fitted a m + b (1 if the linear Poisson-Gaussian model holds there) and the GAT residual std; both again after
dividing each frame by its global intensity relative to the field mean (removes the per-frame gain fluctuation).
    python w2s_resid_check.py <W2S_raw.zip> <w2s.json> <channel> <n>"""
import json
import sys
import zipfile

import numpy as np

from micro_diag import gat

EDGES = [0, 4, 6, 8, 10, 12, 15, 20, 30, 50, np.inf]


def table(z, a, b):
    m, v = z.mean(0), z.var(0, ddof=1)
    f = gat(z, a, b)
    n = len(f)
    r = (f - (f.sum(0) - f) / (n - 1)) / np.sqrt(1 + 1 / (n - 1))   # every frame's leave-one-out residual
    ph, ratio, std = m / a, v / (a * m + b), r.std(0)                # per pixel
    return ph, ratio, std


def main(archive, stats, ch, n):
    s = json.load(open(stats))[f"channel{ch}"]
    a, b = s["a"], s["b"]
    zf = zipfile.ZipFile(archive)
    rows = {k: [] for k in ("raw", "gain-corrected")}
    for fov in range(1, n + 1):
        with zf.open(f"raw/Image{fov:03d}/wf_channel{ch}.npy") as fh:
            z = np.load(fh).astype(np.float32) / 65535
        rows["raw"].append(table(z, a, b))
        g = z.mean((1, 2)) / z.mean()                                  # per-frame global gain
        rows["gain-corrected"].append(table(z / g[:, None, None], a, b))
        print(f"FOV {fov}: frame gain std {g.std():.4f}", flush=True)
    for name, parts in rows.items():
        ph, ratio, std = (np.concatenate([p[i].ravel() for p in parts]) for i in range(3))
        print(f"\n{name}: channel {ch}, {n} FOVs; photons | share | var / (a m + b) | residual std (mean over pixels)")
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            k = (ph >= lo) & (ph < hi)
            if k.mean() > 1e-4:
                print(f"  {lo:>4}-{hi:<4} {k.mean():.3f}  {ratio[k].mean():.3f}  {std[k].mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
