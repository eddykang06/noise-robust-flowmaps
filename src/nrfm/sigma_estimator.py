"""Time estimator for noisy training points with unknown sigma (progress.tex, Section 2).

A noisy point y = x + sigma * eta lies, rescaled by 1 / (1 + sigma), on the path at time
t = sigma / (1 + sigma); logit t = log sigma. A network g from `ESTIMATORS` (`sigma_estimator.name`)
is trained on clean points corrupted with a known sigma drawn from a prior in `PRIORS`
(`sigma_estimator.prior`) to predict mu = logit t = log sigma by squared error. The default prior,
`flow_schedule`, draws t as the objective does (sigma = `nrfm.path.noise_level(t)`); `log_uniform`
and `uniform_t`, on [`sigma_min`, `sigma_max`], are ablations. With `uncertainty`, g also predicts
s >= S_MIN and is trained by the Gaussian likelihood in log sigma. Each noisy point is labelled once
with sigma_hat = e^mu = t_hat / (1 - t_hat); training reads the labels via `data.sigma_hat`.

The estimator sees what the generator sees: with a posterior (`Batch.x_std`, ImageNet latents)
every input is a fresh draw x + x_std * eps. Checks and labels use an EMA of g's weights (`ema`);
`eval_batch` is the points per forward pass when scoring and labelling.
"""

import copy
import hashlib
import json
import math

import torch
from torch import nn

from nrfm.data import Batch
from nrfm.objectives.imf import sample_tr
from nrfm.objectives.noise_robust_mf import sample_tr_v0
from nrfm.path import bcast, noise_level


def mlp(shape: tuple, uncertainty: bool) -> nn.Module:
    """For flat data [B, D]."""
    return nn.Sequential(nn.Linear(shape[0], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2 if uncertainty else 1))


def cnn(shape: tuple, uncertainty: bool) -> nn.Module:
    """For images [B, C, H, W]: 3x3 convolutions, global average pooling, a linear head."""
    return nn.Sequential(nn.Conv2d(shape[0], 64, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
                         nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
                         nn.Conv2d(128, 128, 3, padding=1), nn.SiLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2 if uncertainty else 1))


ESTIMATORS = {"mlp": mlp, "cnn": cnn}


def fingerprint(cfg) -> str:
    """What a labels file must match: the training set's data (but for `sigma_hat`, `keep_noisy`,
    `as_clean` and `phantom_noisy`, which act after labelling), corruption and seed."""
    data = {k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "keep_noisy", "as_clean", "phantom_noisy")}
    content = {"data": data, "corruption": cfg.corruption, "seed": cfg.seed}
    return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()


def flow_schedule(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    """t exactly as the objective draws it (its global-RNG draws), sigma = t / (1 - t): MeanFlow's v0 sampler for an
    objective with its keys (P_mean_t, ...), iMF's otherwise."""
    o = cfg.objective
    if "P_mean_t" in o:
        t = sample_tr_v0(n, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], device)[0]
    else:
        t = sample_tr(n, o["P_mean"], o["P_std"], o["data_proportion"], device)[0]
    return noise_level(t)


def log_uniform(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device)
    lo, hi = math.log(cfg.sigma_estimator["sigma_min"]), math.log(cfg.sigma_estimator["sigma_max"])
    return torch.exp(lo + u * (hi - lo))


def uniform_t(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    """t uniform on the times of [`sigma_min`, `sigma_max`]: the ablations share their support and
    differ only in shape (unbounded uniform t would draw sigma up to ~1e6)."""
    lo, hi = (s / (1 + s) for s in (cfg.sigma_estimator["sigma_min"], cfg.sigma_estimator["sigma_max"]))
    return noise_level(lo + torch.rand(n, generator=gen, device=device) * (hi - lo))


PRIORS = {"flow_schedule": flow_schedule, "log_uniform": log_uniform, "uniform_t": uniform_t}


S_MIN = 0.01  # floor of s, in log sigma: 1% of sigma; keeps 1 / s^2 bounded so the likelihood cannot blow up


def split(out: torch.Tensor):
    """mu = predicted log sigma, and s = softplus(.) + S_MIN (None without uncertainty)."""
    return (out[:, 0], nn.functional.softplus(out[:, 1]) + S_MIN) if out.shape[1] == 2 else (out[:, 0], None)


def loss(g: nn.Module, y: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    mu, s = split(g(y))
    err = sigma.log() - mu
    if s is None:
        return err.square().mean()
    return (err.square() / (2 * s.square()) + s.log()).mean()


@torch.no_grad()
def predict(g: nn.Module, data: Batch, idx: torch.Tensor, est: dict, device, noise=None):
    """mu and s (None without uncertainty) for the points `idx` of `data`, `eval_batch` at a time,
    on what the generator sees; `noise(x, i)` adds synthetic noise to the chunk starting at i."""
    mus, ss = [], []
    for i in range(0, len(idx), est["eval_batch"]):
        x = data[idx[i:i + est["eval_batch"]]].to(device).resample().x
        mu, s = split(g(x if noise is None else noise(x, i)))
        mus.append(mu)
        ss.append(s)
    return torch.cat(mus), None if ss[0] is None else torch.cat(ss)


def load_predictor(path, device) -> nn.Module:
    """The estimator a labels file from scripts/estimate_sigma.py saved (`predictor`), ready to apply."""
    p = torch.load(path, map_location="cpu")["predictor"]
    g = ESTIMATORS[p["name"]](tuple(p["shape"]), p["uncertainty"])
    g.load_state_dict(p["state"])
    return g.to(device).eval()


@torch.no_grad()
def residual_sigma(g: nn.Module, x: torch.Tensor, batch: int = 256) -> torch.Tensor:
    """sigma_hat = exp(mu) of samples x (model space, the estimator's input), `batch` at a time: the noise level the
    estimator reads in them (0 for clean data, up to its training floor)."""
    device = next(g.parameters()).device
    return torch.cat([split(g(c.to(device).float()))[0].exp().cpu() for c in x.split(batch)])


def checks(mu: torch.Tensor, s, sigma: torch.Tensor) -> dict:
    """RMS error of log sigma_hat and, with uncertainty, the fraction with sigma < sigma_hat e^{2s}."""
    out = {"rms_log_err": (mu - sigma.log()).square().mean().sqrt().item()}
    if s is not None:
        out["covered"] = (sigma < (mu + 2 * s).exp()).float().mean().item()
    return out


@torch.no_grad()
def validate(g: nn.Module, data: Batch, hold: torch.Tensor, cfg, device) -> dict:
    """Checks of g on the validation points `hold`, corrupted with the training prior under a fixed
    seed: the same noisy inputs at every call, and the caller's RNG state is left untouched."""
    devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg.seed + 1)
        gen = torch.Generator(device).manual_seed(cfg.seed + 1)
        sigma = PRIORS[cfg.sigma_estimator["prior"]](len(hold), cfg, gen, device)
        mu, s = predict(g, data, hold, cfg.sigma_estimator, device, lambda x, i: x + bcast(sigma[i:i + len(x)], x)
                        * torch.randn(x.shape, generator=gen, device=device))
    return checks(mu, s, sigma)


def fit(data: Batch, clean: torch.Tensor, cfg, device) -> tuple[nn.Module, dict, int, int]:
    """Trains g (section `cfg.sigma_estimator`) on 90% of the clean points (indices `clean` into
    `data`, which may stay off `device`: it is indexed where it lives) to convergence: every
    `eval_every` steps the EMA of g's weights (decay `ema`) is scored on the other 10%
    (`validate`); training stops once the RMS error has not improved by more than `min_delta`
    (relative) over `patience` evaluations, after `min_steps` and at most `max_steps`. Returns the
    best EMA weights, their validation checks with the stop step, whether `max_steps` was hit and
    every evaluation's error, and the two split sizes. Seed the global RNG first: it initializes g
    (and draws posterior samples and `flow_schedule`'s times)."""
    est, seed, draw = cfg.sigma_estimator, cfg.seed, PRIORS[cfg.sigma_estimator["prior"]]
    perm = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed)).to(clean.device)
    n_hold = len(clean) // 10
    hold, train = clean[perm[:n_hold]], clean[perm[n_hold:]]
    g = ESTIMATORS[est["name"]](tuple(data.x.shape[1:]), est["uncertainty"]).to(device)
    ema = copy.deepcopy(g).requires_grad_(False)
    opt = torch.optim.Adam(g.parameters(), lr=est["lr"])
    gen = torch.Generator(device).manual_seed(seed)
    best, ref, since, evals, converged = math.inf, math.inf, 0, [], False
    for step in range(1, est["max_steps"] + 1):
        idx = torch.randint(len(train), (est["batch"],), generator=gen, device=device)
        x = data[train[idx.to(train.device)]].to(device).resample().x
        sigma = draw(est["batch"], cfg, gen, device)
        y = x + bcast(sigma, x) * torch.randn(x.shape, generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        loss(g, y, sigma).backward()
        opt.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), g.parameters()):
                e.lerp_(p, 1 - est["ema"])
        if step % est["eval_every"]:
            continue
        err = validate(ema, data, hold, cfg, device)["rms_log_err"]
        evals.append(err)
        if err < best:
            best, best_state = err, copy.deepcopy(ema.state_dict())
        if err < ref * (1 - est["min_delta"]):  # improved on the last improvement by more than min_delta
            ref, since = err, 0
        else:
            since += 1
        if step >= est["min_steps"] and since >= est["patience"]:
            converged = True
            break
    ema.load_state_dict(best_state)
    info = {**validate(ema, data, hold, cfg, device), "stop_step": step, "hit_max": not converged, "evals": evals}
    return ema, info, len(train), n_hold


def label(mu: torch.Tensor, s, noisy: torch.Tensor) -> dict:
    """sigma_hat (and s, with uncertainty) for every point: e^mu where `noisy`, 0 elsewhere."""
    zero = torch.zeros_like(mu)
    out = {"sigma_hat": torch.where(noisy, mu.exp(), zero).cpu()}
    if s is not None:
        out["s"] = torch.where(noisy, s, zero).cpu()
    return out
