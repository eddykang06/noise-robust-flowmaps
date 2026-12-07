"""W2S tile counts under the spec as decided so far (lead, 2026-12-07); a diagnostic, not the pipeline.
Training FOVs 1-80 minus 4 validation FOVs (seeded), 8 of the rest clean (seeded), the others noisy; test FOVs 81-120.
An image is the 3 channels stacked. Clean = the 400-frame average (sigma 0). Noisy = per FOV one consecutive block of
k frames for each k in KS, the 4 blocks back to back in a seeded order from a seeded start (non-overlapping, same frames
in every channel); no gain correction. Training tiles 64 x 64 at stride 32 (225 per image) x 8 dihedral symmetries;
validation and test tiles at stride 64 (64 per image), no symmetries, on the clean averages.
Background filter: per channel, background bg = the mode of the clean training averages' pixel histogram; a tile is
dropped only if in every channel |tile mean - bg| <= 3 x the std of a pure-background tile mean, from the noise model
sqrt((a bg + b) / k / TILE^2) (k = 400 for the averages; spatially white noise, as measured).
    python w2s_tiles.py <W2S_raw.zip> <w2s.json> <out_dir>"""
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


def starts(stride):
    return range(0, 512 - TILE + 1, stride)


def tile_means(img, stride):
    """img [3, 512, 512] -> [n_tiles, 3] means, and the tiles' (row, col) corners."""
    corners = [(i, j) for i in starts(stride) for j in starts(stride)]
    return np.array([img[:, i:i + TILE, j:j + TILE].mean((1, 2)) for i, j in corners]), corners


def load(zf, fov, blocks=None):
    """The clean average [3, 512, 512] and, with `blocks` {k: frame slice}, the noisy block averages."""
    clean, noisy = [], {k: [] for k in (blocks or {})}
    for c in range(3):
        with zf.open(f"raw/Image{fov:03d}/wf_channel{c}.npy") as fh:
            z = np.load(fh)
        clean.append(z.mean(0, dtype=np.float64) / 65535)
        for k, sl in (blocks or {}).items():
            noisy[k].append(z[sl].mean(0, dtype=np.float64) / 65535)
    return np.stack(clean).astype(np.float32), {k: np.stack(v).astype(np.float32) for k, v in noisy.items()}


def main(archive, stats, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fit = json.load(open(stats))
    a = np.array([fit[f"channel{c}"]["a"] for c in range(3)])
    b = np.array([fit[f"channel{c}"]["b"] for c in range(3)])
    rng = np.random.default_rng(SEED)
    val = sorted(rng.choice(TRAIN, 4, replace=False).tolist())
    rest = [f for f in TRAIN if f not in val]
    clean_fovs = sorted(rng.choice(rest, 8, replace=False).tolist())
    noisy_fovs = [f for f in rest if f not in clean_fovs]
    blocks = {}
    for f in noisy_fovs:
        order, start, sl = rng.permutation(KS), int(rng.integers(0, AVG - sum(KS) + 1)), {}
        for k in order:
            sl[int(k)] = slice(start, start + int(k))
            start += int(k)
        blocks[f] = sl
    zf = zipfile.ZipFile(archive)

    means = {"clean": [], **{f"noisy_k{k}": [] for k in KS}, "validation": [], "test": []}
    keep_img = {"clean": [], "noisy_k1": []}   # images for the figure
    clean_pixels = [[] for _ in range(3)]
    for f in clean_fovs:
        img, _ = load(zf, f)
        means["clean"].append(tile_means(img, 32))
        keep_img["clean"].append(img)
        for c in range(3):
            clean_pixels[c].append(img[c].ravel())
    for f in noisy_fovs:
        _, noisy = load(zf, f, blocks[f])
        for k in KS:
            means[f"noisy_k{k}"].append(tile_means(noisy[k], 32))
        if len(keep_img["noisy_k1"]) < 8:
            keep_img["noisy_k1"].append(noisy[1])
    for name, fovs in (("validation", val), ("test", TEST)):
        for f in fovs:
            img, _ = load(zf, f)
            means[name].append(tile_means(img, 64))
        print(name, "done", flush=True)

    bg = []
    for c in range(3):
        px = np.concatenate(clean_pixels[c])
        hist, edges = np.histogram(px, bins=np.arange(px.min(), px.max() + 2 / 65535, 1 / 65535))
        bg.append(float(edges[hist.argmax()] + 0.5 / 65535))
    bg = np.array(bg)
    hi = np.array([np.percentile(np.concatenate(clean_pixels[c]), 99) for c in range(3)])
    frames = {"clean": AVG, "validation": AVG, "test": AVG, **{f"noisy_k{k}": k for k in KS}}
    tol = {name: 3 * np.sqrt((a * bg + b) / k / TILE ** 2) for name, k in frames.items()}

    report = {"seed": SEED, "validation_fovs": val, "clean_fovs": clean_fovs, "n_noisy_fovs": len(noisy_fovs),
              "noisy_blocks_example": {str(noisy_fovs[0]): {k: [s.start, s.stop] for k, s in blocks[noisy_fovs[0]].items()}},
              "background_codes": (bg * 65535).round(2).tolist(),
              "tolerance_codes": {n: (t * 65535).round(3).tolist() for n, t in tol.items()}, "splits": {}}
    dropped_tiles = {}
    for name, per_img in means.items():
        sym = 8 if name in ("clean",) or name.startswith("noisy") else 1
        m = np.concatenate([x[0] for x in per_img])
        drop = np.all(np.abs(m - bg) <= tol[name], axis=1)
        report["splits"][name] = {"images": len(per_img), "scenes": len(per_img), "tiles_before": int(len(m) * sym),
                                  "tiles_after": int((~drop).sum() * sym), "dropped_pct": round(100 * float(drop.mean()), 2),
                                  "distinct_positions_after": int((~drop).sum()), "symmetries": sym}
        dropped_tiles[name] = (drop, [c for x in per_img for c in x[1]])
    report["distinct_scenes"] = {"train_clean": len(clean_fovs), "train_noisy": len(noisy_fovs), "validation": len(val),
                                 "test": len(TEST)}
    print(json.dumps(report, indent=1))
    (out / "w2s-tiles.json").write_text(json.dumps(report, indent=1))

    # figure: 16 kept and 16 dropped tiles, clean and k = 1, channels as RGB on one stretch per channel
    # (background to the clean training averages' 99th percentile), so background looks dark
    fig, axes = plt.subplots(4, 16, figsize=(16, 4.6))
    for row, (name, kept) in enumerate([("clean", True), ("clean", False), ("noisy_k1", True), ("noisy_k1", False)]):
        drop, corners = dropped_tiles[name]
        n_img = len(keep_img[name])
        idx = [i for i in range(n_img * 225) if drop[i] != kept]
        pick = np.random.default_rng(1).choice(idx, min(16, len(idx)), replace=False) if idx else []
        for ax in axes[row]:
            ax.axis("off")
        for ax, i in zip(axes[row], pick):
            r, c = corners[i]
            t = keep_img[name][i // 225][:, r:r + TILE, c:c + TILE].transpose(1, 2, 0)
            ax.imshow(np.clip((t - bg) / (hi - bg), 0, 1))
        axes[row][0].set_title(f"{name}: {'kept' if kept else 'dropped'}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out / "w2s-tiles.png", dpi=120)


if __name__ == "__main__":
    main(*sys.argv[1:4])
