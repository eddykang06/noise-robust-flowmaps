"""Training objectives, each `loss(net, batch, **kwargs) -> (scalar, logs)`.

A new objective is one module here plus one entry below.
"""

from nrfm.objectives import imf, noise_robust_imf, noise_robust_mf

OBJECTIVES = {"imf": imf.loss, "noise_robust_imf": noise_robust_imf.loss, "noise_robust_mf": noise_robust_mf.loss}
