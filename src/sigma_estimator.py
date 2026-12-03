"""Per-sample noise-level estimator for corrupted training data with unknown sigma.

A network g(y) from `ESTIMATORS` (`sigma_estimator.name`) is trained on the clean training points
only, each step corrupting a batch with fresh Gaussian noise of a known level drawn from a prior in
`PRIORS` (`sigma_estimator.prior`): y = x + sigma * eta. The default, `flow_schedule`, draws t as
the objective does and sets sigma = t / (1 - t) (`src.path.noise_level`), so the estimator trains on
the noise levels the flow map trains on; `log_uniform` and `uniform_t` (log-uniform in sigma or
uniform in t, both on [`sigma_min`, `sigma_max`]) are ablations. Nothing downstream depends on the prior. It predicts mu = log sigma; with
`uncertainty` it also predicts log s and is trained by the Gaussian likelihood in log sigma,
(log sigma - mu)^2 / (2 s^2) + log s, otherwise by plain squared error. Each noisy training
point is then labelled once with sigma_hat = e^mu; training reads the labels through
`data.sigma_hat` (src/training.py). In D dimensions with data near a k-dimensional set, the RMS
error of log sigma_hat is about 1 / sqrt(2 (D - k)).

The estimator sees what the generator sees: with a posterior (`Batch.x_std`, ImageNet latents)
every input is a fresh draw x + x_std * eps, so posterior noise is not read as sigma. The config
section `sigma_estimator` holds `name`, `prior`, `steps`, `batch`, `lr`, `sigma_min`, `sigma_max`
(the ablation priors' support), `uncertainty` and `eval_batch` (points per forward pass when scoring and
labelling).
"""

import hashlib
import json
import math

import torch
from torch import nn

from src.data import Batch
from src.objectives.imf import sample_tr
from src.path import noise_level

BINS = (0.0, 0.25, 0.5, 0.75, 1.0)  # sigma bins of `checks`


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
    """What a labels file must match: the training set's data (but for `sigma_hat` and
    `keep_noisy`, which act after labelling), corruption and seed."""
    data = {k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "keep_noisy")}
    content = {"data": data, "corruption": cfg.corruption, "seed": cfg.seed}
    return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()


def flow_schedule(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    """t exactly as the objective draws it (its global-RNG draws), sigma = t / (1 - t)."""
    o = cfg.objective
    return noise_level(sample_tr(n, o["P_mean"], o["P_std"], o["data_proportion"], device)[0])


def log_uniform(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device)
    lo, hi = math.log(cfg.sigma_estimator["sigma_min"]), math.log(cfg.sigma_estimator["sigma_max"])
    return torch.exp(lo + u * (hi - lo))


def uniform_t(n: int, cfg, gen: torch.Generator, device) -> torch.Tensor:
    """t uniform between the times of `sigma_min` and `sigma_max`: the ablations share their
    support and differ only in shape (unbounded uniform t would draw sigma up to ~1e6)."""
    lo, hi = (s / (1 + s) for s in (cfg.sigma_estimator["sigma_min"], cfg.sigma_estimator["sigma_max"]))
    return noise_level(lo + torch.rand(n, generator=gen, device=device) * (hi - lo))


PRIORS = {"flow_schedule": flow_schedule, "log_uniform": log_uniform, "uniform_t": uniform_t}


def per_sample(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return v.view(-1, *[1] * (x.dim() - 1))


def split(out: torch.Tensor):
    """mu = predicted log sigma, and log s (None without uncertainty)."""
    return (out[:, 0], out[:, 1]) if out.shape[1] == 2 else (out[:, 0], None)


def loss(g: nn.Module, y: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    mu, log_s = split(g(y))
    err = sigma.log() - mu
    if log_s is None:
        return err.square().mean()
    return (err.square() / (2 * (2 * log_s).exp()) + log_s).mean()


@torch.no_grad()
def predict(g: nn.Module, data: Batch, idx: torch.Tensor, cfg: dict, device, noise=None):
    """mu and s (None without uncertainty) for the points `idx` of `data`, `eval_batch` at a
    time, on what the generator sees; `noise(x, i)` adds the checks' synthetic noise to the chunk
    starting at position i."""
    mus, ss = [], []
    for i in range(0, len(idx), cfg["eval_batch"]):
        x = data[idx[i:i + cfg["eval_batch"]]].to(device).resample().x
        mu, log_s = split(g(x if noise is None else noise(x, i)))
        mus.append(mu)
        ss.append(None if log_s is None else log_s.exp())
    return torch.cat(mus), None if ss[0] is None else torch.cat(ss)


def checks(mu: torch.Tensor, s, sigma: torch.Tensor, bins: bool = False) -> dict:
    """RMS error of log sigma_hat and, with uncertainty, the fraction with sigma < sigma_hat e^{2s};
    with `bins`, also per sigma bin with its count."""
    err = mu - sigma.log()
    covered = None if s is None else (sigma < (mu + 2 * s).exp()).float()

    def summary(m):
        out = {"rms_log_err": err[m].square().mean().sqrt().item()}
        if covered is not None:
            out["covered"] = covered[m].mean().item()
        return out

    out = summary(torch.ones_like(err, dtype=torch.bool))
    if bins:
        for lo, hi in zip(BINS, BINS[1:]):
            m = (sigma > lo) & (sigma <= hi)
            out[f"bin {lo}-{hi}"] = {"n": int(m.sum()), **summary(m)}
    return out


def fit(data: Batch, clean: torch.Tensor, cfg, device) -> tuple[nn.Module, dict, int, int]:
    """Trains g (section `cfg.sigma_estimator`) on 90% of the clean points (indices `clean` into
    `data`, which may stay off `device`: it is indexed where it lives); returns g, its checks on
    the other 10% with fresh noise, and the two split sizes. Seed the global RNG first: it
    initializes g (and draws posterior samples and `flow_schedule`'s times)."""
    est, seed, draw = cfg.sigma_estimator, cfg.seed, PRIORS[cfg.sigma_estimator["prior"]]
    perm = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed)).to(clean.device)
    n_hold = len(clean) // 10
    hold, train = clean[perm[:n_hold]], clean[perm[n_hold:]]
    g = ESTIMATORS[est["name"]](tuple(data.x.shape[1:]), est["uncertainty"]).to(device)
    opt = torch.optim.Adam(g.parameters(), lr=est["lr"])
    gen = torch.Generator(device).manual_seed(seed)
    for _ in range(est["steps"]):
        idx = torch.randint(len(train), (est["batch"],), generator=gen, device=device)
        x = data[train[idx.to(train.device)]].to(device).resample().x
        sigma = draw(est["batch"], cfg, gen, device)
        y = x + per_sample(sigma, x) * torch.randn(x.shape, generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        loss(g, y, sigma).backward()
        opt.step()
    sigma = draw(len(hold), cfg, gen, device)
    noise = lambda x, i: x + per_sample(sigma[i:i + len(x)], x) * torch.randn(x.shape, generator=gen, device=device)
    held = checks(*predict(g, data, hold, est, device, noise), sigma)
    return g, held, len(train), n_hold


def label(mu: torch.Tensor, s, noisy: torch.Tensor) -> dict:
    """sigma_hat (and s, with uncertainty) for every point: e^mu where `noisy`, 0 elsewhere."""
    zero = torch.zeros_like(mu)
    out = {"sigma_hat": torch.where(noisy, mu.exp(), zero).cpu()}
    if s is not None:
        out["s"] = torch.where(noisy, s, zero).cpu()
    return out
