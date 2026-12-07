"""Calibrating the Hagen noisy-tile foreground test against the clean pair (lead, 2026-12-07), and the GAT floor.
On the 80 train fields (hagen_prep.py's split and transform): clean tiles are kept by the rule (foreground above m0 + 3 s
of the clean pixels, at least f of a tile). For each noisy smoothing k (k x k mean), the noisy threshold is set so that
the share of foreground pixels in the smoothed noisy images equals the clean images' share (paired fields; training
never sees a noisy tile's pair). Reports, per k and f, the agreement of each noisy tile's keep/drop decision with its
clean pair's and the kept counts; and, at the chosen k, the share of noisy pixels at the GAT floor (a z + 3a^2/8 + b
<= 0) within kept noisy tiles.
    python hagen_calib.py <prep_dir: clean.npy, noisy.npy, hagen-prep.json> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from hagen_prep import FRACS, STRIDE, TILE, fg_fraction, gat, mode_mad

KS = (3, 5, 7, 9)


def main(d, out):
    d = Path(d)
    meta = json.loads((d / "hagen-prep.json").read_text())
    high, low = np.load(d / "clean.npy", mmap_mode="r"), np.load(d / "noisy.npy", mmap_mode="r")
    a, b, shift, scale, train = meta["a"], meta["b"], meta["shift"], meta["scale"], meta["train"]
    norm = lambda f: ((f - shift) / scale).astype(np.float32)
    clean = {k: norm(gat(meta["alpha_beta"][k][0] * np.asarray(high[k], np.float64) + meta["alpha_beta"][k][1], a, b))
             for k in train}
    noisy = {k: norm(gat(np.asarray(low[k], np.float64), a, b)) for k in train}
    m0, s = mode_mad(np.concatenate([clean[k][::4, ::4].ravel() for k in train]))
    clean_fg = {k: clean[k] > m0 + 3 * s for k in train}
    share = float(np.mean([clean_fg[k].mean() for k in train]))
    clean_frac = np.concatenate([fg_fraction(clean_fg[k]) for k in train])
    report = {"clean_cut": [m0, s], "clean_foreground_share": round(share, 4), "by_smoothing": {}}
    best = None
    for ks in KS:
        smooth = {k: ndimage.uniform_filter(noisy[k], ks) for k in train}
        thr = float(np.quantile(np.concatenate([smooth[k][::4, ::4].ravel() for k in train]), 1 - share))
        frac = np.concatenate([fg_fraction(smooth[k] > thr) for k in train])
        row = {"threshold": round(thr, 4)}
        for f in FRACS:
            keep_c, keep_n = clean_frac >= f, frac >= f
            row[f"f={f:.2f}"] = {"agreement": round(float((keep_c == keep_n).mean()), 4),
                                 "kept_clean": int(keep_c.sum()), "kept_noisy": int(keep_n.sum()),
                                 "noisy_kept_clean_dropped": int((keep_n & ~keep_c).sum()),
                                 "noisy_dropped_clean_kept": int((~keep_n & keep_c).sum())}
        report["by_smoothing"][f"k={ks}"] = row
        if best is None or row["f=0.25"]["agreement"] > report["by_smoothing"][f"k={best}"]["f=0.25"]["agreement"]:
            best = ks
    report["best_k_at_f=0.25"] = best
    # GAT floor within kept noisy tiles (f = 0.25, best k)
    row = report["by_smoothing"][f"k={best}"]
    floor_share, kept = [], 0
    pos = [(i, j) for i in range(0, 2048 - TILE + 1, STRIDE) for j in range(0, 2048 - TILE + 1, STRIDE)]
    for k in train:
        z = np.asarray(low[k], np.float64)
        at_floor = a * z + 3 * a * a / 8 + b <= 0
        fr = fg_fraction(ndimage.uniform_filter(noisy[k], best) > row["threshold"])
        for t in np.where(fr >= 0.25)[0]:
            i, j = pos[t]
            floor_share.append(at_floor[i:i + TILE, j:j + TILE].mean())
        kept += int((fr >= 0.25).sum())
    fs = np.array(floor_share)
    report["gat_floor_in_kept_noisy_tiles"] = {"tiles": kept, "pixel_share_mean": round(float(fs.mean()), 5),
                                               "tile_share_quantiles_50_90_99": np.round(np.quantile(fs, [0.5, 0.9, 0.99]), 5).tolist(),
                                               "all_noisy_pixels_share": round(float(np.mean([(a * np.asarray(low[k], np.float64) + 3 * a * a / 8 + b <= 0).mean() for k in train])), 5)}
    print(json.dumps(report, indent=1))
    Path(out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
