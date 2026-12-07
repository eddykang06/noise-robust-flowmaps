"""W2S background-cut sweep (lead, 2026-12-07): which cut drops only background-noise tiles and keeps any structure.
Per channel, from the clean training tiles (the 76 training FOVs' 400-frame averages, 64 x 64 at stride 32):
m0 = histogram mode of the statistic, s = 1.4826 x the median of (m0 - values below m0), threshold = m0 + c s,
c in CS; a tile is dropped only if below the threshold in every channel. Statistics: the tile mean (all splits:
clean A, clean B, noisy k = 1, test) and the tile's 95th-percentile pixel (clean data: A, B, test).
Figure: per statistic and c, the 12 dropped training tiles closest to the cut and 6 kept just above it, each
contrast-stretched on its own (1-99%) so dim structure shows.
    python w2s_cut_sweep.py <W2S_raw.zip> <averages_dir> <out_dir>"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from w2s_tiles import TEST, TILE, corners, split

CS = (1, 2, 3, 5, 8)
STATS = {"mean": lambda t: t.mean((1, 2)), "p95": lambda t: np.percentile(t.reshape(3, -1), 95, axis=1)}


def tile_stats(img, stride, stat):
    return np.array([STATS[stat](img[:, i:i + TILE, j:j + TILE]) for i, j in corners(stride)])


def cut(x, c, width=0.25 / 65535):
    hist, edges = np.histogram(x, np.arange(x.min(), np.percentile(x, 99) + width, width))
    m0 = edges[hist.argmax()] + width / 2
    s = 1.4826 * np.median(m0 - x[x < m0])
    return m0 + c * s, s


def main(archive, avg_dir, out):
    out = Path(out)
    avg = np.load(Path(avg_dir) / "averages.npy", mmap_mode="r")
    val, train, clean, noisy, blocks = split()
    zf = zipfile.ZipFile(archive)
    k1 = {}
    for f in noisy:   # the k = 1 frame of each noisy FOV, as w2s_tiles.py chooses it
        a, b = blocks[f][1]
        img = np.zeros((3, 512, 512), np.float32)
        for c in range(3):
            with zf.open(f"raw/Image{f:03d}/wf_channel{c}.npy") as fh:
                img[c] = np.load(fh)[a:b].mean(0) / 65535
        k1[f] = img
    print("k=1 frames read", flush=True)
    imgs = {"clean A": [avg[f - 1] for f in clean], "clean B": [avg[f - 1] for f in train],
            "noisy k=1": [k1[f] for f in noisy], "test": [avg[f - 1] for f in TEST]}
    stride = {"test": 64}
    report, fig_rows = {}, []
    for stat in STATS:
        vals = {n: np.concatenate([tile_stats(np.asarray(x), stride.get(n, 32), stat) for x in v])
                for n, v in imgs.items() if stat == "mean" or n != "noisy k=1"}
        train_vals = vals["clean B"]
        for c in CS:
            thr, s = np.array([cut(train_vals[:, ch], c) for ch in range(3)]).T
            report[f"{stat} c={c}"] = {"threshold_codes": (thr * 65535).round(1).tolist(),
                                       **{f"dropped_pct {n}": round(100 * float(np.all(v < thr, 1).mean()), 1)
                                          for n, v in vals.items()}}
            margin = ((train_vals - thr) / s).max(1)   # in background stds; < 0: dropped
            drop, keep = np.where(margin < 0)[0], np.where(margin >= 0)[0]
            fig_rows.append((f"{stat}, c={c}", drop[np.argsort(-margin[drop])[:12]], keep[np.argsort(margin[keep])[:6]]))
        print(stat, "done", flush=True)
    print(json.dumps(report, indent=1))
    (out / "w2s-cut-sweep.json").write_text(json.dumps(report, indent=1))

    tiles = [(f, i, j) for f in train for i, j in corners(32)]
    fig, axes = plt.subplots(len(fig_rows), 19, figsize=(19, 1.3 * len(fig_rows)), gridspec_kw={"hspace": 0.45, "wspace": 0.05})
    for row, (label, drop, keep) in zip(axes, fig_rows):
        for ax in row:
            ax.axis("off")
        for ax, t in zip(list(row[:12]) + list(row[13:]), list(drop) + list(keep)):
            f, i, j = tiles[t]
            x = np.asarray(avg[f - 1])[:, i:i + TILE, j:j + TILE].transpose(1, 2, 0)
            lo, hi = np.percentile(x, [1, 99], axis=(0, 1))
            ax.imshow(np.clip((x - lo) / np.maximum(hi - lo, 1e-12), 0, 1))
        row[0].set_title(f"{label}: 12 dropped nearest the cut | 6 kept just above", fontsize=8, loc="left", x=0, y=1.02)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01)
    fig.savefig(out / "w2s-cut-sweep.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:4])
