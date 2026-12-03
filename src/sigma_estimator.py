"""Per-sample noise-level estimator for corrupted training data with unknown sigma.

A small MLP g(y) is trained on the clean training points only, each step corrupting a batch
with fresh Gaussian noise of a known level, sigma ~ log-uniform[`sigma_min`, `sigma_max`]:
y = x + sigma * eta. It predicts mu = log sigma; with `uncertainty` it also predicts log s and is
trained by the Gaussian likelihood in log sigma, (log sigma - mu)^2 / (2 s^2) + log s, otherwise
by plain squared error. Each noisy training point is then labelled once with sigma_hat = e^mu;
training reads the labels through `data.sigma_hat` (src/training.py). In D dimensions with data
near a k-dimensional set, the RMS error of log sigma_hat is about 1 / sqrt(2 (D - k)).

Flat data (the spiral) only for now. The section `sigma_estimator` of the config holds `steps`,
`batch`, `lr`, `sigma_min`, `sigma_max` and `uncertainty`.
"""

import hashlib
import json
import math

import torch
from torch import nn

BINS = (0.0, 0.25, 0.5, 0.75, 1.0)  # sigma bins of `checks`


def fingerprint(cfg) -> str:
    """What a labels file must match: the training set's data (but for `sigma_hat` and
    `keep_noisy`, which act after labelling), corruption and seed."""
    data = {k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "keep_noisy")}
    content = {"data": data, "corruption": cfg.corruption, "seed": cfg.seed}
    return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()


def net(dim: int, uncertainty: bool) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2 if uncertainty else 1))


def draw_sigma(n: int, cfg: dict, gen: torch.Generator, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device)
    lo, hi = math.log(cfg["sigma_min"]), math.log(cfg["sigma_max"])
    return torch.exp(lo + u * (hi - lo))


def predict(g: nn.Module, y: torch.Tensor):
    """mu = predicted log sigma, and s (None without uncertainty)."""
    out = g(y)
    return (out[:, 0], out[:, 1].exp()) if out.shape[1] == 2 else (out[:, 0], None)


def loss(g: nn.Module, y: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    out = g(y)
    err = sigma.log() - out[:, 0]
    if out.shape[1] == 1:
        return err.square().mean()
    log_s = out[:, 1]
    return (err.square() / (2 * (2 * log_s).exp()) + log_s).mean()


@torch.no_grad()
def checks(g: nn.Module, y: torch.Tensor, sigma: torch.Tensor, bins: bool = False) -> dict:
    """RMS error of log sigma_hat and, with uncertainty, the fraction with sigma < sigma_hat e^{2s};
    with `bins`, also per sigma bin with its count."""
    mu, s = predict(g, y)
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


def fit(clean: torch.Tensor, cfg: dict, seed: int) -> tuple[nn.Module, dict, int, int]:
    """Trains g on 90% of the clean points (on their device); returns g, its checks on the other
    10% with fresh noise, and the two split sizes. Seed the global RNG first: it initializes g."""
    device = clean.device
    perm = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed)).to(device)
    n_hold = len(clean) // 10
    hold, train = clean[perm[:n_hold]], clean[perm[n_hold:]]
    g = net(clean.shape[1], cfg["uncertainty"]).to(device)
    opt = torch.optim.Adam(g.parameters(), lr=cfg["lr"])
    gen = torch.Generator(device).manual_seed(seed)
    for _ in range(cfg["steps"]):
        x = train[torch.randint(len(train), (cfg["batch"],), generator=gen, device=device)]
        sigma = draw_sigma(cfg["batch"], cfg, gen, device)
        y = x + sigma[:, None] * torch.randn(x.shape, generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        loss(g, y, sigma).backward()
        opt.step()
    sigma = draw_sigma(len(hold), cfg, gen, device)
    held = checks(g, hold + sigma[:, None] * torch.randn(hold.shape, generator=gen, device=device), sigma)
    return g, held, len(train), n_hold


@torch.no_grad()
def label(g: nn.Module, x: torch.Tensor, noisy: torch.Tensor) -> dict:
    """sigma_hat (and s, with uncertainty) for every point: the estimate where `noisy`, 0 elsewhere."""
    mu, s = predict(g, x)
    zero = torch.zeros_like(mu)
    out = {"sigma_hat": torch.where(noisy, mu.exp(), zero).cpu()}
    if s is not None:
        out["s"] = torch.where(noisy, s, zero).cpu()
    return out
