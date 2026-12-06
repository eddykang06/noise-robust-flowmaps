"""Training objectives, each `loss(net, batch, **kwargs) -> (scalar, logs)`.

A new objective is one module here plus one entry below.
"""

from src.objectives import ambient_mf, imf, noise_robust_imf

OBJECTIVES = {"imf": imf.loss, "noise_robust_imf": noise_robust_imf.loss,
              "ambient_imf": noise_robust_imf.loss,  # the name before 2026-12-06: old run dirs load and resume
              "ambient_mf": ambient_mf.loss}
