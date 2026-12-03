"""PR B: size of the Inception-score convention gap on one fixed batch (ADM's released 50k samples, already
images). ADM's evaluator (and ours): softmax without the output bias, 5000-sample splits in order. iMF's
utils/fid_util.py: softmax of the full logits (with bias), 10 splits after a RandomState(2020) permutation.
Usage: python is_convention.py <samples.npz>  (PR tree, NRFM_DATA set)."""
import sys

import numpy as np
import torch

from src.metrics import inception, inception_score

images = torch.from_numpy(np.load(sys.argv[1])["arr_0"]).permute(0, 3, 1, 2)
net, nobias, bias = inception(), [], []
with torch.no_grad():
    for chunk in images.split(250):
        chunk = chunk.cuda()
        nobias.append(net(chunk, no_output_bias=True).double().cpu())
        bias.append(net(chunk).double().cpu())
nobias, bias = torch.cat(nobias), torch.cat(bias)


def imf_is(probs, splits=10):
    p = probs.numpy()[np.random.RandomState(2020).permutation(len(probs))]
    size = len(p) // splits
    scores = []
    for i in range(splits):
        part = p[i * size:(i + 1) * size]
        kl = (part * (np.log(part + 1e-10) - np.log(part.mean(0, keepdims=True) + 1e-10))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores))


print(f"ADM convention (no output bias, 5000 splits): {inception_score(nobias):.2f} (ADM's evaluator: 215.84)")
print(f"iMF convention (output bias, 10 random splits): {imf_is(bias):.2f}")
print(f"ratio iMF / ADM convention: {imf_is(bias) / inception_score(nobias):.4f}")
