"""Whole W2S fields of view, microscopy style (lead, 2026-12-07): do 64 x 64 tiles capture meaningful structure?
Rows: 3 clean training FOVs. Columns: each channel's 400-frame average in grayscale (fixed per-channel range: the
background mode to the training averages' 99.5th percentile); a fluorescence composite with fixed colours (channels
0/1/2 assumed 488/561/640 nm, the paper's order; the readme gives no mapping: green / magenta / blue); one raw frame
(frame 0) of channel 1 on its average's scale. The first composite carries the 64-px tile grid and a 128-px box.
    python w2s_fields.py <W2S_raw.zip> <averages_dir> <out.png>"""
import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from w2s_tiles import TILE, background_threshold, corners, split

FOVS_SHOWN = 3
COLOURS = np.array([[0, 1, 0], [1, 0, 1], [0.2, 0.4, 1]])   # 488 green, 561 magenta, 640 blue
RAW_CHANNEL = 1


def main(archive, avg_dir, out):
    avg = np.load(Path(avg_dir) / "averages.npy", mmap_mode="r")
    stats = json.loads((Path(avg_dir) / "w2s-split.json").read_text())["stats"]
    _, train, clean, _, _ = split()
    means = np.stack([np.asarray(avg[f - 1])[:, i:i + TILE, j:j + TILE].mean((1, 2)) for f in train for i, j in corners(32)])
    lo = np.array([background_threshold(means[:, c])[1] for c in range(3)])   # the background mode
    hi = np.array(stats["display_hi"])
    fovs = clean[:FOVS_SHOWN]
    zf = zipfile.ZipFile(archive)
    fig, axes = plt.subplots(FOVS_SHOWN, 5, figsize=(16, 3.4 * FOVS_SHOWN))
    for r, f in enumerate(fovs):
        img = np.asarray(avg[f - 1])
        u = np.clip((img - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1)
        for c in range(3):
            axes[r, c].imshow(u[c], cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_title(f"FOV {f:03d}, channel {c} ({(488, 561, 640)[c]} nm?), 400-frame average", fontsize=8)
        composite = np.clip(np.einsum("chw,ck->hwk", u, COLOURS), 0, 1)
        axes[r, 3].imshow(composite)
        axes[r, 3].set_title("composite: 488 green, 561 magenta, 640 blue", fontsize=8)
        if r == 0:
            for k in range(0, 513, TILE):
                axes[r, 3].axhline(k - 0.5, color="white", lw=0.4, alpha=0.6)
                axes[r, 3].axvline(k - 0.5, color="white", lw=0.4, alpha=0.6)
            axes[r, 3].add_patch(Rectangle((191.5, 191.5), 128, 128, fill=False, ec="yellow", lw=1.5))
            axes[r, 3].set_title("composite with the 64-px tile grid; yellow: 128 x 128", fontsize=8)
        with zf.open(f"raw/Image{f:03d}/wf_channel{RAW_CHANNEL}.npy") as fh:
            raw = np.load(fh, mmap_mode=None)[0] / 65535
        axes[r, 4].imshow(np.clip((raw - lo[RAW_CHANNEL]) / (hi - lo)[RAW_CHANNEL], 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[r, 4].set_title(f"one raw frame (k = 1), channel {RAW_CHANNEL}, same scale", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("W2S training fields of view (512 x 512 px). Grey ranges: background mode to the 99.5th percentile, "
                 "fixed per channel", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:4])
