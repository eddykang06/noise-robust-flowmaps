"""nn-similarity PR, GPU check of the DINOv2 features on 256 ImageNet validation images: self-similarity
(1, own index), horizontally flipped copies (near-duplicates), distinct images (non-duplicates),
determinism. Run from the PR tree, NRFM_DATA set."""
import numpy as np
import torch

from src.datasets import imagenet
from src.similarity import nn_similarity

x = next(imagenet.real("val"))[:256]
q = lambda s: np.round(np.percentile(s.numpy(), [0, 1, 50, 99, 100]), 4).tolist()
sim, index = nn_similarity(x, x, "dinov2")
print(f"self: min sim {sim.min():.6f}, own index {(index == torch.arange(256)).float().mean():.4f}")
again = nn_similarity(x, x, "dinov2")
print("deterministic:", torch.equal(sim, again[0]) and torch.equal(index, again[1]))
sim, index = nn_similarity(x.flip(-1), x, "dinov2")
print(f"flipped copies: quantiles 0/1/50/99/100 {q(sim)}, nearest is the original {(index == torch.arange(256)).float().mean():.4f}")
sim, _ = nn_similarity(x[:128], x[128:], "dinov2")
print(f"distinct images: quantiles 0/1/50/99/100 {q(sim)}, above 0.95 {(sim > 0.95).float().mean():.4f}")
