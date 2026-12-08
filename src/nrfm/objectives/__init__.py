"""Training objectives, each `loss(net, batch, **kwargs) -> (scalar, logs)`.

A new objective is one module here plus one entry below.
"""

from nrfm.objectives import imf, noise_robust_imf, noise_robust_mf

OBJECTIVES = {"imf": imf.loss, "noise_robust_imf": noise_robust_imf.loss, "noise_robust_mf": noise_robust_mf.loss,
              # legacy names, so run dirs saved under them load and resume: iMF before 2026-12-06, MeanFlow in #20
              "ambient_imf": noise_robust_imf.loss, "ambient_mf": noise_robust_mf.loss}
