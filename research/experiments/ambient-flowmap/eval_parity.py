"""Final-eval PR, ImageNet 256: evaluator parity (brief bar 1), check 1 (our Inception features
reproduce ADM's) and check 2 (real images against the reference). Ours is src.metrics.FINAL with
imagenet.final_reference, exactly as scripts/final_eval.py scores; ADM's numbers are parsed from
its unmodified evaluator's output. Bars, fixed in the brief: FID within 0.1 absolute, IS within
1% relative, precision and recall within 0.01.
Usage: python eval_parity.py <tf_acts.npz> <sample.npz> <adm_sample.txt> <real.npz> <adm_real.txt>
(run from the PR tree, NRFM_DATA set)."""
import re
import sys

import numpy as np
import torch

from src.config import load
from src.datasets import imagenet
from src.metrics import FINAL, frechet_stats, inception_features, mean_cov

acts, sample_npz, adm_sample, real_npz, adm_real = sys.argv[1:]
cfg = load("configs/imagenet.yaml", ["slug=parity"])
ref = imagenet.final_reference(cfg)
adm_mu, adm_sigma = ref["stats"]["adm"]
imf_mu, imf_sigma = ref["stats"]["imf"]
print("reference source:", ref["source"])
tf = np.load(acts)

# Check 1: features of the reference batch's own images, ours against ADM's TensorFlow graph.
ours_ref, tf_ref = ref["features"].double().cpu().numpy(), tf["ref"].astype(np.float64)
err = np.abs(ours_ref - tf_ref)
print(f"check 1: ref-batch features, max |ours - ADM| {err.max():.3g}, mean {err.mean():.3g} "
      f"(feature mean magnitude {np.abs(tf_ref).mean():.3g}); relative L2 {np.linalg.norm(ours_ref - tf_ref) / np.linalg.norm(tf_ref):.3g}")
print(f"check 1: FID(our ref-batch stats, ADM's ref-batch stats) {frechet_stats(*mean_cov(torch.from_numpy(ours_ref)), *mean_cov(torch.from_numpy(tf_ref))):.4f}")
print(f"check 1: ADM's stored mu/sigma are ImageNet-train statistics, not those of its 10k images: FID(10k-image stats, "
      f"stored) ours {frechet_stats(*mean_cov(torch.from_numpy(ours_ref)), adm_mu, adm_sigma):.4f}, "
      f"ADM features {frechet_stats(*mean_cov(torch.from_numpy(tf_ref)), adm_mu, adm_sigma):.4f} (finite-sample gap)")
print(f"FID between stored train statistics, iMF vs ADM: {frechet_stats(imf_mu, imf_sigma, adm_mu, adm_sigma):.4f}")


def ours(path):
    feats, probs = inception_features(torch.from_numpy(np.load(path)["arr_0"]).permute(0, 3, 1, 2))
    out = {}
    for name in cfg.final_eval["metrics"]:
        out |= FINAL[name](feats, probs, None, ref)
    return feats.double().cpu().numpy(), out


def adm(path):
    text = open(path).read()
    get = lambda label: float(re.search(rf"^{label}: (\S+)$", text, re.M).group(1))
    return {"fid": get("FID"), "is": get("Inception Score"), "precision": get("Precision"), "recall": get("Recall")}


status = 0
for name, npz, txt in [("ADM sample batch", sample_npz, adm_sample), ("real ImageNet val", real_npz, adm_real)]:
    feats, mine = ours(npz)
    theirs = adm(txt)
    print(f"{name}: FID vs iMF's statistics (primary) {mine['fid']:.4f}, vs ADM's {mine['fid_adm']:.4f}")
    mine["fid"] = mine["fid_adm"]   # ADM's evaluator scores against ADM's statistics
    err = np.abs(feats - tf["real" if name.startswith("real") else "sample"].astype(np.float64))
    print(f"{name}: max |feature diff| {err.max():.3g}, mean {err.mean():.3g}")
    checks = {"fid": abs(mine["fid"] - theirs["fid"]) <= 0.1, "is": abs(mine["is"] / theirs["is"] - 1) <= 0.01,
              "precision": abs(mine["precision"] - theirs["precision"]) <= 0.01,
              "recall": abs(mine["recall"] - theirs["recall"]) <= 0.01}
    for k, ok in checks.items():
        print(f"bar 1 [{name}] {k}: ours {mine[k]:.4f}, ADM {theirs[k]:.4f} -> {'PASS' if ok else 'FAIL'}")
        status |= not ok
print("bar 1:", "FAIL" if status else "PASS")
