"""Training objectives, each `loss(net, batch, **kwargs) -> (scalar, logs)`.

A new objective is one module here plus one entry below. An objective that trains on partly noisy data
also exposes its time sampler, `times(n, generator, **kwargs) -> (t, r)`, so the time-first and rejection
streams (src/nrfm/data.py `TimeFirstSampler`, `RejectionSampler`) can draw the times along with the images; its
loss then takes `Batch.t` and `Batch.r` when set.
"""

from nrfm.objectives import imf, noise_robust_imf, noise_robust_mf

OBJECTIVES = {"imf": imf.loss, "noise_robust_imf": noise_robust_imf.loss, "noise_robust_mf": noise_robust_mf.loss,
              # legacy names, so run dirs saved under them load and resume: iMF before 2026-12-06, MeanFlow in #20
              "ambient_imf": noise_robust_imf.loss, "ambient_mf": noise_robust_mf.loss}
TIME_SAMPLERS = {"noise_robust_imf": noise_robust_imf.times, "noise_robust_mf": noise_robust_mf.times,
                 "ambient_imf": noise_robust_imf.times, "ambient_mf": noise_robust_mf.times}
