"""Spiral (configs/ambient_imf.yaml) under old main's corruption (gaussian_uniform_var, var_max 1, half clean)
-> npz, for comparison with the new pipeline. Usage: python spiral_old.py <out.npz>  (old main tree)."""
import sys

import numpy as np

from src.config import load
from src.training import build_dataset

cfg = load("configs/ambient_imf.yaml", ["slug=stats", "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}"])
obs = build_dataset(cfg)
np.savez(sys.argv[1], x=obs.x.numpy(), sigma=obs.sigma.numpy())
