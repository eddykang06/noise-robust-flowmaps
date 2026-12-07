"""Examples of the W2S background cut at c = 3 on the tile mean (lead, 2026-12-07): per channel, threshold = m0 + 3 s
(m0 = mode of the clean training tile means, s = 1.4826 x their median deviation below m0); a tile is dropped if its
mean is below the threshold in every channel. Clean tiles: the 76 training FOVs' 400-frame averages; noisy: the k = 1
frames of the 68 noisy FOVs (w2s_tiles.split). Each tile is shown twice: (a) a global stretch, one fixed range for
all tiles (m0 to the clean training pixels' 99.5th percentile), so black is black; (b) a per-tile 1-99% stretch.
Writes w2s-c3-dropped.png, w2s-c3-kept.png (16 nearest the cut, then 16 random) and w2s-c3-noisy.png.
    python w2s_c3_figs.py <W2S_raw.zip> <averages_dir> <out_dir>"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from w2s_tiles import TILE, background_threshold, corners, split

C, PER_ROW, GAP, PAIR_GAP, ROW_GAP, SCALE = 3, 8, 3, 16, 18, 1.5   # SCALE: screen px per data px (64 -> 96)


def tiles_of(imgs):
    """All stride-32 tiles of the images [n, 3, 64, 64] and their means [n, 3]."""
    t = np.stack([img[:, i:i + TILE, j:j + TILE] for img in imgs for i, j in corners(32)])
    return t, t.mean((2, 3))


def stretch(t, lo, hi):
    return np.clip((t - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1).transpose(1, 2, 0)


def figure(rows, path, title, lo, hi):
    """rows: lists of tiles [3, 64, 64]; each tile drawn as (global | per-tile), PER_ROW per row."""
    pair = 2 * TILE + GAP
    w, h = PER_ROW * pair + (PER_ROW - 1) * PAIR_GAP, len(rows) * TILE + (len(rows) - 1) * ROW_GAP
    canvas = np.ones((h, w, 3))
    for r, row in enumerate(rows):
        y = r * (TILE + ROW_GAP)
        for k, t in enumerate(row):
            x = k * (pair + PAIR_GAP)
            canvas[y:y + TILE, x:x + TILE] = stretch(t, lo, hi)
            p1, p99 = np.percentile(t, [1, 99], axis=(1, 2))
            canvas[y:y + TILE, x + TILE + GAP:x + pair] = stretch(t, p1, p99 + 1e-12)
    fig = plt.figure(figsize=(w * SCALE / 100, (h * SCALE + 70) / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, h * SCALE / (h * SCALE + 70)])
    ax.imshow(canvas, interpolation="nearest")
    ax.axis("off")
    fig.suptitle(title, fontsize=10, y=0.99)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(archive, avg_dir, out):
    out = Path(out)
    avg = np.load(Path(avg_dir) / "averages.npy", mmap_mode="r")
    stats = json.loads((Path(avg_dir) / "w2s-split.json").read_text())["stats"]
    val, train, clean, noisy, blocks = split()
    zf = zipfile.ZipFile(archive)
    clean_t, clean_m = tiles_of([np.asarray(avg[f - 1]) for f in train])
    fits = [background_threshold(clean_m[:, c]) for c in range(3)]
    thr, m0, s = (np.array([f[i] for f in fits]) for i in range(3))
    k1 = []
    for f in noisy:
        a, b = blocks[f][1]
        img = np.zeros((3, 512, 512), np.float32)
        for c in range(3):
            with zf.open(f"raw/Image{f:03d}/wf_channel{c}.npy") as fh:
                img[c] = np.load(fh)[a:b].mean(0) / 65535
        k1.append(img)
    noisy_t, noisy_m = tiles_of(k1)
    lo, hi = m0, np.array(stats["display_hi"])
    rng = np.random.default_rng(0)
    rule = (f"drop if tile mean < m0 + {C}s in every channel (m0 = mode, s = robust background std); "
            f"thresholds {', '.join(f'{v * 65535:.1f}' for v in thr)} codes. Each tile: global stretch | per-tile stretch")
    for name, (t, m) in {"clean": (clean_t, clean_m), "noisy": (noisy_t, noisy_m)}.items():
        margin = ((m - thr) / s).max(1)   # in background stds; < 0: dropped
        drop, keep = np.where(margin < 0)[0], np.where(margin >= 0)[0]
        near_drop, near_keep = drop[np.argsort(-margin[drop])], keep[np.argsort(margin[keep])]
        rows = lambda idx: [list(t[idx[i:i + PER_ROW]]) for i in range(0, len(idx), PER_ROW)]
        if name == "clean":
            figure(rows(np.r_[near_drop[:16], rng.choice(drop, 16, replace=False)]), out / "w2s-c3-dropped.png",
                   f"Clean 400-frame averages, DROPPED (rows 1-2: nearest the cut; rows 3-4: random; {100 * len(drop) / len(m):.1f}% dropped)\n{rule}", lo, hi)
            figure(rows(np.r_[near_keep[:16], rng.choice(keep, 16, replace=False)]), out / "w2s-c3-kept.png",
                   f"Clean 400-frame averages, KEPT (rows 1-2: just above the cut; rows 3-4: random)\n{rule}", lo, hi)
        else:
            figure(rows(np.r_[near_drop[:8], near_keep[:8]]), out / "w2s-c3-noisy.png",
                   f"Noisy single frames (k = 1): row 1 dropped nearest the cut, row 2 kept just above "
                   f"({100 * len(drop) / len(m):.1f}% dropped)\n{rule}", lo, hi)
    print("thresholds", (thr * 65535).round(2), "m0", (m0 * 65535).round(2), "s", (s * 65535).round(3))


if __name__ == "__main__":
    main(*sys.argv[1:4])
