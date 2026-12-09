"""Training objectives, each `loss(net, batch, **kwargs) -> (scalar, logs)`.

A new objective is one module here plus one entry below. An objective that trains on partly noisy data
also exposes its time sampler, `times(n, generator, **kwargs) -> (t, r)`, so the time-first stream
(src/data.py `TimeFirstSampler`) can draw the times before choosing the images; its loss then takes
`Batch.t` and `Batch.r` when set.
"""

from src.objectives import ambient_mf, imf, noise_robust_imf

OBJECTIVES = {"imf": imf.loss, "noise_robust_imf": noise_robust_imf.loss,
              "ambient_imf": noise_robust_imf.loss,  # the name before 2026-12-06: old run dirs load and resume
              "ambient_mf": ambient_mf.loss}
TIME_SAMPLERS = {"noise_robust_imf": noise_robust_imf.times, "ambient_imf": noise_robust_imf.times,
                 "ambient_mf": ambient_mf.times}
