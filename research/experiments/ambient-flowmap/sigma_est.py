"""Unknown-sigma quick pass (brief, eddy 847819b / ac0270e): a small MLP g(y) -> (mu, log s),
mu = predicted log sigma, trained on the clean training points only, then used to label each
noisy training point once with sigma_hat = e^mu.

    python research/experiments/ambient-flowmap/sigma_est.py <out.pt> --config <yaml> [overrides]

Training: 90% of the clean points, fresh noise every step, sigma ~ log-uniform[0.01, 2],
y = x + sigma * eta, Gaussian NLL in log sigma; Adam 1e-3, 20k steps, batch 1024. Checks on the
other 10% with fresh noise: RMS error of log sigma_hat and the fraction with sigma < sigma_hat
e^{2s}; the same on the noisy training points against their true sigma (used only to score).
Saves {sigma_hat, s} over the whole training set (0 for clean points) and appends one record to
the runs file. Skips everything if <out.pt> exists, so a requeued job reuses the labels.
`fit` and `checks` are shared with sigma_robust.py.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from src.config import load
from src.training import REPO, build_dataset, git_state

STEPS, BATCH, LR, SIG_MIN, SIG_MAX = 20_000, 1024, 1e-3, 0.01, 2.0
BINS = [0.0, 0.25, 0.5, 0.75, 1.0]  # sigma bins of the checks on noisy points (sigma <= 1 here)


def net(dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))


def draw_sigma(n: int, gen: torch.Generator, device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device)
    return torch.exp(math.log(SIG_MIN) + u * (math.log(SIG_MAX) - math.log(SIG_MIN)))


def checks(g, y, sigma, bins=False) -> dict:
    """RMS error of log sigma_hat and coverage of sigma < sigma_hat e^{2s}; with `bins`, also per
    sigma bin (with its count)."""
    with torch.no_grad():
        mu, log_s = g(y).unbind(1)
    err, covered = mu - sigma.log(), (sigma < (mu + 2 * log_s.exp()).exp()).float()
    out = {"rms_log_err": err.square().mean().sqrt().item(), "covered": covered.mean().item()}
    if bins:
        for lo, hi in zip(BINS, BINS[1:]):
            m = (sigma > lo) & (sigma <= hi)
            out[f"bin {lo}-{hi}"] = {"n": int(m.sum()), "rms_log_err": err[m].square().mean().sqrt().item(),
                                     "covered": covered[m].mean().item()}
    return out


def fit(clean: torch.Tensor, seed: int):
    """Trains g on 90% of `clean` (fresh noise every step); returns g, its checks on the other 10%
    with fresh noise, and the two split sizes."""
    device = clean.device
    perm = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed)).to(device)
    n_hold = len(clean) // 10
    hold, train = clean[perm[:n_hold]], clean[perm[n_hold:]]
    g = net(clean.shape[1]).to(device)
    opt = torch.optim.Adam(g.parameters(), lr=LR)
    gen = torch.Generator(device).manual_seed(seed)
    for step in range(1, STEPS + 1):
        x = train[torch.randint(len(train), (BATCH,), generator=gen, device=device)]
        sigma = draw_sigma(BATCH, gen, device)
        y = x + sigma[:, None] * torch.randn(x.shape, generator=gen, device=device)
        mu, log_s = g(y).unbind(1)
        loss = ((sigma.log() - mu).square() / (2 * (2 * log_s).exp()) + log_s).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 5000 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    sigma = draw_sigma(len(hold), gen, device)
    held = checks(g, hold + sigma[:, None] * torch.randn(hold.shape, generator=gen, device=device), sigma)
    return g, held, len(train), n_hold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    out = Path(args.out)
    if out.exists():
        print(f"{out} exists; reusing it")
        return
    cfg = load(args.config, args.overrides)
    device = "cuda"
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg).to(device)
    g, held, n_fit, n_hold = fit(data.x[data.sigma == 0], cfg.seed)
    noisy = data.sigma > 0
    on_noisy = checks(g, data.x[noisy], data.sigma[noisy], bins=True)
    with torch.no_grad():
        mu, log_s = g(data.x).unbind(1)
    sigma_hat = torch.where(noisy, mu.exp(), torch.zeros_like(mu)).cpu()
    s = torch.where(noisy, log_s.exp(), torch.zeros_like(mu)).cpu()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"sigma_hat": sigma_hat, "s": s}, out)

    run_id = f"sigma-est-c{round(100 * cfg.corruption['clean_frac'])}-d{cfg.data['dim']}-s{cfg.seed}"
    record = {"run_id": run_id, "slug": cfg.slug, **git_state(), "seed": cfg.seed,
              "step": STEPS, "metrics": {"held_out": held, "noisy_train": on_noisy,
                                         "n_fit": n_fit, "n_hold": n_hold},
              "config": {"estimator": {"steps": STEPS, "batch": BATCH, "lr": LR,
                                       "sigma_range": [SIG_MIN, SIG_MAX]},
                         "data": cfg.data, "corruption": cfg.corruption}}
    with open(REPO / cfg.runs_dir / f"{cfg.slug}.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record["metrics"]), flush=True)


if __name__ == "__main__":
    main()
