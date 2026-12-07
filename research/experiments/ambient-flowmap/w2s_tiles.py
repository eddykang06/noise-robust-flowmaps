"""W2S tiles and the background filter (lead, 2026-12-07; a diagnostic and the pilot's data prep, not the pipeline).
Training FOVs 1-80 minus 4 validation FOVs (seeded), 8 of the rest clean (seeded), the others noisy; test FOVs 81-120.
An image is the 3 channels stacked. Clean = the 400-frame average. Noisy = per FOV one consecutive block of k frames
for each k in KS, back to back in a seeded order from a seeded start (same frames in every channel); no gain correction.
Training tiles 64 x 64 at stride 32 (225 per image) x 8 dihedral symmetries; validation and test at stride 64.
Filter (drops pure background only): per channel, from the tile means of the clean training tiles (all 76 training
FOVs' averages, stride 32): m0 = their histogram mode, s = 1.4826 x the median absolute deviation of the means below m0
(the left half is pure background), threshold = m0 + 3 s; a tile is dropped if its mean is below the threshold in every
channel; the same rule, on each tile's own mean, on every split.
Writes w2s-tiles.json, w2s-tiles.png (borderline dropped and kept tiles), and averages.npy [120, 3, 512, 512]
(float32, codes / 65535; FOV i at row i - 1) with w2s-split.json for the pilot.
    python w2s_tiles.py <W2S_raw.zip> <out_dir> <averages_dir>"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED, TILE, KS, AVG = 0, 64, (1, 2, 4, 8), 400
TRAIN, TEST = list(range(1, 81)), list(range(81, 121))


def corners(stride):
    s = range(0, 512 - TILE + 1, stride)
    return [(i, j) for i in s for j in s]


def tile_means(img, stride):
    return np.array([img[:, i:i + TILE, j:j + TILE].mean((1, 2)) for i, j in corners(stride)])


def background_threshold(x, width=0.25 / 65535):
    """Mode of the tile means (histogram of `width` bins up to the 99th percentile) plus 3 robust stds of the
    background, from the means below the mode, mirrored."""
    hist, edges = np.histogram(x, np.arange(x.min(), np.percentile(x, 99) + width, width))
    m0 = float(edges[hist.argmax()] + width / 2)
    s = 1.4826 * float(np.median(m0 - x[x < m0]))
    return m0 + 3 * s, m0, s


def split():
    rng = np.random.default_rng(SEED)
    val = sorted(rng.choice(TRAIN, 4, replace=False).tolist())
    rest = [f for f in TRAIN if f not in val]
    clean = sorted(rng.choice(rest, 8, replace=False).tolist())
    noisy = [f for f in rest if f not in clean]
    blocks = {}
    for f in noisy:
        order, start, sl = rng.permutation(KS), int(rng.integers(0, AVG - sum(KS) + 1)), {}
        for k in order:
            sl[int(k)] = (start, start + int(k))
            start += int(k)
        blocks[f] = sl
    return val, rest, clean, noisy, blocks


def main(archive, out, avg_dir):
    out, avg_dir = Path(out), Path(avg_dir)
    out.mkdir(parents=True, exist_ok=True)
    avg_dir.mkdir(parents=True, exist_ok=True)
    val, train, clean, noisy, blocks = split()
    zf = zipfile.ZipFile(archive)
    averages = np.zeros((120, 3, 512, 512), np.float32)
    noisy_imgs = {k: {} for k in KS}
    for f in TRAIN + TEST:
        for c in range(3):
            with zf.open(f"raw/Image{f:03d}/wf_channel{c}.npy") as fh:
                z = np.load(fh)
            averages[f - 1, c] = z.mean(0, dtype=np.float64) / 65535
            for k, (a, b) in blocks.get(f, {}).items():
                noisy_imgs[k].setdefault(f, np.zeros((3, 512, 512), np.float32))[c] = z[a:b].mean(0, dtype=np.float64) / 65535
        print(f, flush=True)
    np.save(avg_dir / "averages.npy", averages)

    train_means = np.concatenate([tile_means(averages[f - 1], 32) for f in train])
    fits = [background_threshold(train_means[:, c]) for c in range(3)]
    thr = np.array([f[0] for f in fits])
    px = averages[[f - 1 for f in train]]
    stats = {"mean": px.mean((0, 2, 3)).tolist(), "std": px.std((0, 2, 3)).tolist(),
             "display_lo": [float(np.percentile(px[:, c], 0.5)) for c in range(3)],
             "display_hi": [float(np.percentile(px[:, c], 99.5)) for c in range(3)]}
    (avg_dir / "w2s-split.json").write_text(json.dumps(
        {"seed": SEED, "validation": val, "train": train, "clean": clean, "noisy": noisy, "test": TEST,
         "background_threshold": thr.tolist(), "stats": stats}, indent=1))

    kinds = {"clean (arm A)": ([averages[f - 1] for f in clean], 32, 8),
             "all training averages (arm B)": ([averages[f - 1] for f in train], 32, 8),
             **{f"noisy k={k}": ([noisy_imgs[k][f] for f in noisy], 32, 8) for k in KS},
             "validation": ([averages[f - 1] for f in val], 64, 1), "test": ([averages[f - 1] for f in TEST], 64, 1)}
    report = {"seed": SEED, "validation_fovs": val, "clean_fovs": clean, "n_noisy_fovs": len(noisy),
              "threshold_codes": (thr * 65535).round(2).tolist(), "mode_codes": [round(f[1] * 65535, 2) for f in fits],
              "background_std_codes": [round(f[2] * 65535, 3) for f in fits], "splits": {}}
    for name, (imgs, stride, sym) in kinds.items():
        m = np.concatenate([tile_means(x, stride) for x in imgs])
        drop = np.all(m < thr, axis=1)
        report["splits"][name] = {"scenes": len(imgs), "tiles_before": int(len(m) * sym),
                                  "tiles_after": int((~drop).sum() * sym), "dropped_pct": round(100 * float(drop.mean()), 2)}
    print(json.dumps(report, indent=1))
    (out / "w2s-tiles.json").write_text(json.dumps(report, indent=1))

    # figure: the 16 dropped and 16 kept tiles closest to the threshold (margin = max over channels of mean / thr - 1)
    lo, hi = np.array(stats["display_lo"]), np.array(stats["display_hi"])
    fig, axes = plt.subplots(4, 16, figsize=(16, 4.6))
    for row, (name, imgs, kept) in enumerate([("clean", [averages[f - 1] for f in train], True),
                                              ("clean", [averages[f - 1] for f in train], False),
                                              ("noisy k=1", [noisy_imgs[1][f] for f in noisy], True),
                                              ("noisy k=1", [noisy_imgs[1][f] for f in noisy], False)]):
        tiles = [(n, i, j) for n in range(len(imgs)) for i, j in corners(32)]
        m = np.concatenate([tile_means(x, 32) for x in imgs])
        margin = (m / thr - 1).max(1)
        idx = np.where(margin >= 0)[0] if kept else np.where(margin < 0)[0]
        pick = idx[np.argsort(np.abs(margin[idx]))[:16]]
        for ax in axes[row]:
            ax.axis("off")
        for ax, t in zip(axes[row], pick):
            n, i, j = tiles[t]
            img = imgs[n][:, i:i + TILE, j:j + TILE].transpose(1, 2, 0)
            ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1))
        axes[row][0].set_title(f"{name}: {'kept' if kept else 'dropped'}, nearest the threshold", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out / "w2s-tiles.png", dpi=120)


if __name__ == "__main__":
    main(*sys.argv[1:4])
