"""Loss weighting on the GMM toy (brief, 2026-12-07): mean +- SE over seeds 42-44 of the error against the exact flow map
(map_mse@1, map_mse@2, u_mse, and u_mse by t bin) per arm and evaluation step, from research/runs/ambient-flowmap.jsonl (records of the
gmm config at GIT), and the brief's fixed prediction:
  (a) arm 2 (adaptive, norm_p 1) ends above arm 1 (plain) by more than seed SE on noisy data, and by less or not at
      all on clean data;
  (b) arm 3 (inverse variance) ends within seed SE of arm 1 or below, and reaches arm 1's final error in fewer steps.
SE of a difference: sqrt(SE1^2 + SE2^2). Writes <out>/gmm-summary.json and <out>/gmm-curves.png.
    python gmm_summary.py <runs.jsonl> <out>"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GIT = "06188ba"
METRICS = ("map_mse@1", "map_mse@2", "u_mse")
ARMS = ("plain", "adaptive", "inverse_variance", "plain-clean", "adaptive-clean")


def arm(cfg: dict) -> str:
    name = "inverse_variance" if cfg["objective"].get("weighting") == "inverse_variance" else \
        "adaptive" if cfg["objective"]["norm_p"] == 1.0 else "plain"
    return name + ("-clean" if cfg["corruption"]["clean_frac"] == 1.0 else "")


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def main(runs: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    table = defaultdict(lambda: defaultdict(dict))   # arm -> step -> seed -> metrics (last record wins)
    bins = set()
    for line in runs.read_text().splitlines():
        r = json.loads(line)
        if r.get("config", {}).get("data", {}).get("name") == "gmm" and r["git"].startswith(GIT):
            table[arm(r["config"])][r["step"]][r["seed"]] = r["metrics"]
            bins |= {k for k in r["metrics"] if k.startswith("u_mse_t[")}
    bins = sorted(bins)
    summary = {a: {step: {"seeds": sorted(seeds), **{m: mean_se([s[m] for s in seeds.values()]) for m in (*METRICS, *bins)}}
                   for step, seeds in sorted(table[a].items())} for a in ARMS if a in table}
    final = {a: s[max(s)] for a, s in summary.items()}
    verdict = {}
    for m in METRICS:
        v = {}
        if {"plain", "adaptive"} <= final.keys():
            d = final["adaptive"][m][0] - final["plain"][m][0]
            se = np.hypot(final["adaptive"][m][1], final["plain"][m][1])
            v["a_noisy"] = {"diff": d, "se": se, "holds": bool(d > se)}
        if {"plain-clean", "adaptive-clean"} <= final.keys():
            d = final["adaptive-clean"][m][0] - final["plain-clean"][m][0]
            se = np.hypot(final["adaptive-clean"][m][1], final["plain-clean"][m][1])
            v["a_clean"] = {"diff": d, "se": se, "smaller_than_noisy": bool("a_noisy" in v and d < v["a_noisy"]["diff"])}
        if {"plain", "inverse_variance"} <= final.keys():
            d = final["inverse_variance"][m][0] - final["plain"][m][0]
            se = np.hypot(final["inverse_variance"][m][1], final["plain"][m][1])
            target, plain_step = final["plain"][m][0], max(summary["plain"])
            reach = next((s for s, x in summary["inverse_variance"].items() if x[m][0] <= target), None)
            v["b"] = {"diff": d, "se": se, "within_or_below": bool(d <= se), "reaches_plain_final_at": reach,
                      "plain_final_step": plain_step, "faster": bool(reach is not None and reach < plain_step)}
        verdict[m] = v
    (out / "gmm-summary.json").write_text(json.dumps({"git": GIT, "summary": summary, "verdict": verdict}, indent=1))
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.2))
    for ax, m in zip(axes, METRICS):
        for a, s in summary.items():
            steps = np.array(list(s))
            mu, se = np.array([s[k][m][0] for k in s]), np.array([s[k][m][1] for k in s])
            ax.errorbar(steps, mu, yerr=se, label=a, capsize=2, linestyle="--" if a.endswith("clean") else "-")
        ax.set_xlabel("training step")
        ax.set_ylabel(m)
        ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gmm-curves.png", dpi=150)
    for m in (*METRICS, *bins):   # u_mse_t[lo,hi): t bins at the noise levels' edges t = s / (1 + s), s in SIGMA_EDGES
        print(m, {a: f"{final[a][m][0]:.4f} +- {final[a][m][1]:.4f} (n={len(final[a]['seeds'])})" for a in final})
    print(json.dumps(verdict, indent=1, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
