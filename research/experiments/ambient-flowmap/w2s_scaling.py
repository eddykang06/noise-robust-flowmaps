"""How the W2S pilot scales uint16 tiles into the model's input (brief, 2026-12-07): per channel the z-score used
(training FOVs' mean and std, w2s-split.json), and the resulting values on the arm A and arm B training tiles
(w2s_pilot.tiles: 256 x 256, stride 32, background filter): quantiles, and the share of pixels near the bottom
(within 5% of the channel's 0.1-99.9% range above its 0.1% quantile) and below the background mode.
    NRFM_DATA=<dir with w2s/> python w2s_scaling.py <out.json>"""
import json
import sys

import numpy as np

import w2s_pilot as pilot

Q = [0.0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1.0]


def main(out):
    s = pilot.meta()["stats"]
    report = {"zscore_mean_codes": [round(m * 65535, 2) for m in s["mean"]],
              "zscore_std_codes": [round(v * 65535, 2) for v in s["std"]],
              "display_range_codes": [[round(a * 65535, 1), round(b * 65535, 1)] for a, b in zip(s["display_lo"], s["display_hi"])]}
    for arm in ("A", "B"):
        x = pilot.training_tiles(arm).numpy()
        rows = {}
        for c in range(3):
            v = x[:, c].ravel()
            q = np.quantile(v, Q)
            lo, hi = q[1], q[7]
            raw_mode = np.bincount(np.round(v * s["std"][c] * 65535 + s["mean"][c] * 65535).astype(np.int64).clip(0)).argmax()
            mode_z = (raw_mode / 65535 - s["mean"][c]) / s["std"][c]
            rows[f"channel{c}"] = {"quantiles": dict(zip(map(str, Q), np.round(q, 3).tolist())),
                                   "std": round(float(v.std()), 3), "mean": round(float(v.mean()), 3),
                                   "share_near_bottom": round(float((v < lo + 0.05 * (hi - lo)).mean()), 4),
                                   "background_mode_z": round(float(mode_z), 3),
                                   "share_within_0.1_of_mode": round(float((np.abs(v - mode_z) < 0.1).mean()), 4)}
        report[f"arm_{arm}"] = {"tiles": len(x), **rows}
    print(json.dumps(report, indent=1))
    open(out, "w").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
