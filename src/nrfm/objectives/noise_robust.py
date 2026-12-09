"""The noise-robust target shared by every flow-map objective (noise_robust_imf, noise_robust_mf).

An observation y = x + sigma * eta (sigma = 0 if clean) sits on the interpolant at t_sigma = sigma / (1 + sigma). For
t > t_sigma, `renoise` adds only the missing noise, z_t = (1 - t) y + t sqrt(1 - c) e with c = sigma^2 (1 - t)^2 / t^2,
so that (z_t, x) has the law of (x_t, x), and returns the unbiased velocity target v_hat with E[v_hat | z_t] =
E[e - x | x_t = z_t]. For a clean sample it is the plain interpolant and v_hat = e - y.
"""

from nrfm.path import bcast


def renoise(y, sigma, t, e):
    """z_t from an observation at noise level sigma, and the unbiased velocity target."""
    t_ = bcast(t, y)
    c = (bcast(sigma, y) * (1 - t_) / t_) ** 2
    a = (1 - c).clamp_min(0).sqrt()
    z = (1 - t_) * y + t_ * a * e
    return z, a * (1 + c / ((1 - t_) * (1 - c))) * e - y
