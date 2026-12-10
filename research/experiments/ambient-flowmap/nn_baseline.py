"""Real-data baseline for the memorization check (brief 2026-12-10): final_eval's nn_similarity exactly as main runs it
for the sweep (the run's saved config; nn_references: DINOv2 class tokens of the clean training tiles, the 8 clean
fields' 3,414 tiles in all 8 symmetries, cropped CHUNK rows at a time; metrics.nn_scores), applied to real clean test
tiles instead of samples: 3 disjoint sets of N kept clean test tiles from one permutation seeded with the run's seed,
mirroring N samples x 3 sampling seeds. Writes <out>/set<k>-arrays.npz (nn_clean_similarity, nn_clean_index, as
final_eval saves them) and <out>/nn_baseline.json (median, p90, p99, max, share above the threshold, per set and pooled).
    python nn_baseline.py <run_dir> <out>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from nrfm.config import Config
from nrfm.datasets import hagen
from nrfm.metrics import nn_scores
from scripts.eval.final_eval import nn_references

N, SETS = 1024, 3


def summary(sim: np.ndarray, threshold: float) -> dict:
    median, p90, p99 = np.quantile(sim.astype(np.float64), [0.5, 0.9, 0.99])
    return {"median": float(median), "p90": float(p90), "p99": float(p99), "max": float(sim.max()),
            "above": float((sim > threshold).mean())}


def main(run_dir: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    fe = cfg.final_eval
    nn = {"features": fe["nn_features"], "threshold": fe["nn_threshold"], "references": nn_references(cfg, fe["nn_features"])}
    test = hagen.tiles_of(hagen.load()[2]["test"], "clean", cfg, 0.0)
    perm = torch.randperm(len(test), generator=torch.Generator().manual_seed(cfg.seed))
    result = {"run_dir": str(run_dir), "seed": cfg.seed, "n": N, "test_tiles": len(test),
              "references": len(nn["references"]["clean"]), "features": fe["nn_features"],
              "symmetries": bool(fe.get("nn_symmetries")), "threshold": fe["nn_threshold"], "sets": []}
    sims = []
    for k in range(SETS):
        idx = perm[k * N:(k + 1) * N]
        scores = nn_scores(hagen.to_images(test[idx].crop().x), nn)
        sim, index = scores["nn_clean_similarity"].numpy(), scores["nn_clean_index"].numpy()
        np.savez(out / f"set{k}-arrays.npz", nn_clean_similarity=sim, nn_clean_index=index, test_index=idx.numpy())
        result["sets"].append({"set": k, "arrays": f"set{k}-arrays.npz", **summary(sim, fe["nn_threshold"])})
        sims.append(sim)
    result["pooled"] = summary(np.concatenate(sims), fe["nn_threshold"])
    (out / "nn_baseline.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
