"""Hagen 20x actin preparation and checks for the viability pilot (brief, 2026-12-07), ahead of the data module.
1 Data: the 100 high- (clean) and low-SNR (noisy) actin pages -> uint16 stacks. Overlapping fields (pairwise
  phase-correlation peak > 0.1 on 4x-downsampled clean images) are grouped; groups go whole to one split; a seeded
  20 test fields, the other 80 train; arm A = a seeded 8 (10%) of the train fields.
2 Transform: per field low ~ alpha high + beta (least squares on 8 x 8-binned means of the brighter half); the
  low-exposure noise z ~ a Poisson + Gaussian fit pooled over train fields from var(low - prediction) against
  the prediction; generalized Anscombe f = GAT(., a, b); clean -> f(alpha high + beta), noisy -> f(low);
  x = (f - shift) / scale with the mean and std of the clean train fields' f; noisy sigma = 1 / scale.
3 Input scaling: quantiles of x, per-tile min/max, the share of pixels near the bottom.
4 Foreground filter (512 tiles, stride 64): per kind (clean x; noisy x after a 3 x 3 mean), m0 = mode and s =
  1.4826 MAD below the mode of the train images' pixels; a pixel is foreground above m0 + 3 s; a tile is kept if
  at least f of its pixels are; tile counts and examples near the cut for f in FRACS.
    python hagen_prep.py <hagen_dir with the TIFFs> <out_dir>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from candidates_diag import shift

SEED, TEST_FIELDS, ARM_A, TILE, STRIDE, FRACS = 0, 20, 8, 512, 64, (0.10, 0.25, 0.50)


def pages(path):
    im = Image.open(path)
    out = []
    for i in range(im.n_frames):
        im.seek(i)
        out.append(np.asarray(im, np.uint16))
    return np.stack(out)


def groups(clean):
    small = [ndimage.zoom(x.astype(np.float32), 0.25, order=1) for x in clean]
    parent = list(range(len(small)))
    find = lambda i: i if parent[i] == i else find(parent[i])
    pairs = []
    for i in range(len(small)):
        for j in range(i + 1, len(small)):
            peak = shift(small[i], small[j])[1]
            if peak > 0.1:
                pairs.append((i, j, round(peak, 3)))
                parent[find(i)] = find(j)
    out = {}
    for i in range(len(small)):
        out.setdefault(find(i), []).append(i)
    return sorted(out.values(), key=lambda g: g[0]), pairs


def split(gs):
    rng = np.random.default_rng(SEED)
    test = []
    for k in rng.permutation(len(gs)):
        if len(test) + len(gs[k]) <= TEST_FIELDS:
            test += gs[k]
        if len(test) == TEST_FIELDS:
            break
    train = sorted(i for g in gs for i in g if i not in test)
    return train, sorted(test), sorted(rng.choice(train, ARM_A, replace=False).tolist())


def bin8(x):
    return x.reshape(x.shape[0] // 8, 8, x.shape[1] // 8, 8).mean((1, 3))


def gat(z, a, b):
    return 2 / a * np.sqrt(np.maximum(a * z + 3 * a * a / 8 + b, 0))


def mode_mad(v):
    hist, edges = np.histogram(v, 2000, range=tuple(np.quantile(v, [0.0005, 0.9])))
    m0 = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
    return float(m0), float(1.4826 * np.median(m0 - v[v < m0]))


def fg_fraction(fg):
    """Foreground fraction of every TILE x TILE tile at STRIDE, row-major, via an integral image."""
    c = np.pad(fg.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = np.arange(0, fg.shape[0] - TILE + 1, STRIDE)
    i, j = np.meshgrid(s, s, indexing="ij")
    return ((c[i + TILE, j + TILE] - c[i, j + TILE] - c[i + TILE, j] + c[i, j]) / TILE ** 2).ravel()


def main(d, out):
    d, out = Path(d), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    high, low = pages(d / "actin-20x-noise1-highsnr.tif"), pages(d / "actin-20x-noise1-lowsnr.tif")
    np.save(out / "clean.npy", high)
    np.save(out / "noisy.npy", low)
    gs, pairs = groups(high)
    train, test, arm_a = split(gs)
    fits = []
    for h, l in zip(high.astype(np.float32), low.astype(np.float32)):
        bh, bl = bin8(h), bin8(l)
        bright = bh > np.median(bh)
        fits.append(np.polyfit(bh[bright], bl[bright], 1))
    means, vars_ = [], []
    for k in train:
        pred = fits[k][0] * high[k].astype(np.float32) + fits[k][1]
        r = low[k].astype(np.float32) - pred
        edges = np.quantile(pred, np.linspace(0, 1, 65))
        idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, 63).ravel()
        cnt = np.bincount(idx, minlength=64)
        ok = cnt > 0
        means.append(np.bincount(idx, pred.ravel(), 64)[ok] / cnt[ok])
        vars_.append(np.bincount(idx, (r ** 2).ravel(), 64)[ok] / cnt[ok])
    a, b = np.polyfit(np.concatenate(means), np.concatenate(vars_), 1)
    f_clean = lambda k: gat(fits[k][0] * high[k].astype(np.float64) + fits[k][1], a, b)
    train_f = np.concatenate([f_clean(k)[::4, ::4].ravel() for k in train])
    shift_, scale = float(train_f.mean()), float(train_f.std())
    norm = lambda f: ((f - shift_) / scale).astype(np.float32)
    clean_x = {k: norm(f_clean(k)) for k in range(len(high))}
    noisy_x = {k: norm(gat(low[k].astype(np.float64), a, b)) for k in train}
    meta = {"groups_multi": [g for g in gs if len(g) > 1], "overlap_pairs": pairs, "train": train, "test": test,
            "arm_a": arm_a, "alpha_beta": [[float(x) for x in f] for f in fits], "a": float(a), "b": float(b),
            "shift": shift_, "scale": scale, "noisy_sigma": 1 / scale}
    # 3 input scaling
    xs = {"clean": np.concatenate([clean_x[k].ravel() for k in train]), "noisy": np.concatenate([noisy_x[k].ravel() for k in train])}
    scaling = {}
    for kind, v in xs.items():
        q = np.quantile(v, [0, 0.001, 0.01, 0.5, 0.99, 0.999, 1])
        tmin = [x[i:i + TILE, j:j + TILE].min() for x in (clean_x if kind == "clean" else noisy_x).values()
                for i in range(0, 2048 - TILE + 1, 4 * STRIDE) for j in range(0, 2048 - TILE + 1, 4 * STRIDE)]
        scaling[kind] = {"quantiles_0_0.1_1_50_99_99.9_100pct": np.round(q, 3).tolist(),
                         "share_near_bottom": round(float((v < q[1] + 0.05 * (q[5] - q[1])).mean()), 4),
                         "tile_min_quantiles_1_50_99": np.round(np.quantile(tmin, [0.01, 0.5, 0.99]), 3).tolist()}
    meta["scaling"] = scaling
    # 4 foreground filter
    smooth = lambda x: ndimage.uniform_filter(x, 3)
    obs = {"clean": {k: clean_x[k] for k in range(len(high))}, "noisy": {k: smooth(noisy_x[k]) for k in train}}
    cut = {kind: mode_mad(np.concatenate([obs[kind][k][::4, ::4].ravel() for k in train])) for kind in obs}
    meta["foreground_m0_s"] = cut
    frac = {kind: {k: fg_fraction(x > cut[kind][0] + 3 * cut[kind][1]) for k, x in obs[kind].items()} for kind in obs}
    sets = {"train clean (all 80)": ("clean", train), "arm A clean (8)": ("clean", arm_a),
            "train noisy (80)": ("noisy", train), "test clean (20)": ("clean", test)}
    per = (2048 - TILE) // STRIDE + 1
    meta["tile_counts"] = {f"f={f:.2f}": {name: int(sum((frac[kind][k] >= f).sum() for k in ks))
                                          for name, (kind, ks) in sets.items()} for f in FRACS}
    meta["tiles_before_filter"] = {name: len(ks) * per * per for name, (kind, ks) in sets.items()}
    print(json.dumps({k: v for k, v in meta.items() if k not in ("alpha_beta", "overlap_pairs")}, indent=1), flush=True)
    (out / "hagen-prep.json").write_text(json.dumps(meta, indent=1))
    lo, hi = np.quantile(xs["clean"], [0.005, 0.995])
    fig, axes = plt.subplots(4 * len(FRACS), 8, figsize=(12, 1.55 * 4 * len(FRACS)))
    pos = [(i, j) for i in range(0, 2048 - TILE + 1, STRIDE) for j in range(0, 2048 - TILE + 1, STRIDE)]
    for r, f in enumerate(FRACS):
        for c, kind in enumerate(("clean", "noisy")):
            items = [(k, t, frac[kind][k][t]) for k in train for t in range(per * per)]
            v = np.array([x for *_, x in items])
            drop = [items[i] for i in np.where(v < f)[0][np.argsort(-v[v < f])][:8]]
            keep = [items[i] for i in np.where(v >= f)[0][np.argsort(v[v >= f])][:8]]
            for row, sel, label in ((4 * r + 2 * c, drop, "dropped"), (4 * r + 2 * c + 1, keep, "kept")):
                for ax in axes[row]:
                    ax.axis("off")
                for ax, (k, t, ff) in zip(axes[row], sel):
                    i, j = pos[t]
                    img = (clean_x if kind == "clean" else noisy_x)[k][i:i + TILE:4, j:j + TILE:4]
                    ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1), cmap="gray", vmin=0, vmax=1)
                    ax.set_title(f"{100 * ff:.0f}%", fontsize=6)
                axes[row][0].set_title(f"f = {int(100 * f)}%: {kind}, {label} nearest the cut   {100 * sel[0][2]:.0f}%"
                                       if sel else f"f = {int(100 * f)}%: {kind}, {label}: none", fontsize=7, loc="left")
    fig.suptitle("Hagen 20x actin, 512 x 512 tiles (stride 64): foreground-fraction filter; fixed range "
                 "(0.5-99.5% of clean train pixels); titles: the tile's foreground fraction", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hagen-filter.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:3])
