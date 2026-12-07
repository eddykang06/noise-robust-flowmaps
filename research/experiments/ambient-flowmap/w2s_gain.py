"""Per-frame brightness (gain) in W2S, to judge whether it may stay uncorrected (lead, 2026-12-07). Training FOVs 1-80,
3 channels. Per FOV: s = frames minus the channel's dark offset (-b/a, w2s.json); avg = the 400-frame mean of s;
g_f = least squares of frame f on avg over pixels above avg's median, normalized to mean 1. Reports per channel:
(1) std of g_f (%), 1-99% range; (2) lag-1 autocorrelation and the linear trend's total change over the 400 frames;
(3) the gain term's share of the noise: mean over pixels of Var_f[(g_f - 1) avg] over the mean per-pixel temporal
variance, all pixels and pixels above the median; (4) correlation of g_f between channels of the same FOV.
    python w2s_gain.py <W2S_raw.zip> <w2s.json> <out.json>"""
import json
import sys
import zipfile

import numpy as np

FOVS = range(1, 81)   # raw/readme.txt: 001-080 train


def gains(s):
    avg = s.mean(0)
    bright = avg > np.median(avg)
    a = avg[bright]
    g = s[:, bright] @ a / (a @ a)
    g = g / g.mean()
    v = s.var(0, ddof=1)
    gain_var = g.var(ddof=1) * avg ** 2
    t = np.arange(len(g))
    slope = np.polyfit(t, g, 1)[0]
    return g, {"std_pct": 100 * g.std(ddof=1), "lag1": np.corrcoef(g[:-1], g[1:])[0, 1],
               "trend_pct": 100 * slope * (len(g) - 1),
               "detrended_std_pct": 100 * (g - np.polyval(np.polyfit(t, g, 1), t)).std(ddof=1),
               "share_all": gain_var.mean() / v.mean(), "share_bright": gain_var[bright].mean() / v[bright].mean()}


def main(archive, stats, out):
    fit = json.load(open(stats))
    zf = zipfile.ZipFile(archive)
    per, series = {c: [] for c in range(3)}, {c: [] for c in range(3)}
    for fov in FOVS:
        for c in range(3):
            off = -fit[f"channel{c}"]["b"] / fit[f"channel{c}"]["a"]
            with zf.open(f"raw/Image{fov:03d}/wf_channel{c}.npy") as fh:
                s = np.load(fh).astype(np.float32) / 65535 - off
            g, r = gains(s)
            per[c].append(r)
            series[c].append(g)
        print(fov, {c: round(per[c][-1]["std_pct"], 3) for c in range(3)}, flush=True)
    report = {}
    for c in range(3):
        g = np.concatenate(series[c])
        med = {k: float(np.median([r[k] for r in per[c]])) for k in per[c][0]}
        report[f"channel{c}"] = {**{f"median_{k}": v for k, v in med.items()},
                                 "pooled_std_pct": float(100 * g.std()),
                                 "range_1_99": [float(x) for x in np.percentile(g, [1, 99])],
                                 "max_share_bright": float(max(r["share_bright"] for r in per[c]))}
    report["cross_channel_corr_median"] = {
        f"{i}-{j}": float(np.median([np.corrcoef(series[i][k], series[j][k])[0, 1] for k in range(len(FOVS))]))
        for i, j in ((0, 1), (0, 2), (1, 2))}
    print(json.dumps(report, indent=1))
    open(out, "w").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
