"""The time-matched clean control's times against the noisy run's (configs/cifar10/README.md, "phantom noisy").

    python -m scripts.check_phantom_times [--n 1000000] [--batch 128] [--seed-for-scale 43]
        [--noisy configs/cifar10/clean10_gauss-std0.50_known_rejection.yaml]
        [--control configs/cifar10/clean10_timematch-gauss-std0.50.yaml]

Builds both minibatch streams exactly as training does (src/nrfm/training.py `build_dataset` and `stream`, rank 0's seed,
`--batch` samples per rank: 128 for the global batch of 1024 on 8 GPUs), draws `--n` samples from each and prints, for
both: the share of t below the noisy images' threshold sigma / (1 + sigma) + t_margin, the mean and the 10/25/50/75/90th
percentiles of t and of t - r, the share of samples with r = t, and the largest gap between the two cumulative
distributions of t. For the control also: the share of samples at sigma 0 (must be 100%) and the share of admissible
(valid) slots. Pass: the shares below the threshold differ by less than 0.005 and the largest gap is below 0.005. For
scale, the same gaps between the noisy run's stream and itself under another seed (`--seed-for-scale`). The noisy run's
stored set is indexed with its pixels cut away (x[:, :0]): only its levels drive the sampler, no stored image is read.
CPU only, about a minute per million samples; no GPU needed. Exit status 1 if the pass condition fails.
"""

import argparse
import sys
import time
from dataclasses import replace

import torch

from nrfm.config import load
from nrfm.path import admissible
from nrfm.training import build_dataset, stream

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def draw(cfg, data, n: int, batch: int, seed: int | None = None):
    """n samples' (sigma, t, r) and the share of admissible slots, from the stream training builds for rank 0 on
    `data` (the config's training set from `build_dataset`); `seed` replaces the config's for the sampler alone."""
    cfg = cfg if seed is None else replace(cfg, seed=seed)
    data = replace(data, x=data.x[:, :0])  # the levels alone drive the sampler; no pixel is read
    minibatches, _ = stream(cfg, data, batch, rank=0)
    sigma, t, r, valid, slots = [], [], [], 0.0, 0
    while slots < n:
        b = next(minibatches)
        sigma.append(b.sigma), t.append(b.t), r.append(b.r)
        valid += admissible(b.sigma, b.t, cfg.objective["t_margin"]).float().sum().item()
        slots += len(b)
    sigma, t, r = (torch.cat(v)[:n] for v in (sigma, t, r))
    return sigma, t, r, valid / slots


def cumulative_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    """The largest gap between the two samples' empirical cumulative distributions (the two-sample KS statistic)."""
    grid = torch.cat([a, b]).sort().values
    fa = torch.searchsorted(a.sort().values, grid, right=True) / len(a)
    fb = torch.searchsorted(b.sort().values, grid, right=True) / len(b)
    return (fa - fb).abs().max().item()


def stats(t: torch.Tensor, r: torch.Tensor, threshold: float) -> dict:
    q = lambda v: [torch.quantile(v, p).item() for p in QUANTILES]
    return {"share of t below threshold": (t < threshold).float().mean().item(),
            "mean t": t.mean().item(), "t percentiles 10/25/50/75/90": q(t),
            "mean t - r": (t - r).mean().item(), "t - r percentiles 10/25/50/75/90": q(t - r),
            "share of r = t": (r == t).float().mean().item()}


def fmt(v) -> str:
    return "  ".join(f"{x:.4f}" for x in v) if isinstance(v, list) else f"{v:.4f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--batch", type=int, default=128, help="samples per rank, as in training")
    parser.add_argument("--seed-for-scale", type=int, default=43)
    parser.add_argument("--noisy", default="configs/cifar10/clean10_gauss-std0.50_known_rejection.yaml")
    parser.add_argument("--control", default="configs/cifar10/clean10_timematch-gauss-std0.50.yaml")
    args = parser.parse_args()
    noisy, control = load(args.noisy), load(args.control)
    if not control.data.get("phantom_noisy") or control.data.get("phantom_noisy") == noisy.data.get("phantom_noisy"):
        sys.exit("--control must set data.phantom_noisy and --noisy must not")
    sigma_noisy = noisy.corruption["ops"][0]["sigma"]
    threshold = sigma_noisy / (1 + sigma_noisy) + noisy.objective["t_margin"]
    start = time.time()
    data_noisy, data_control = build_dataset(noisy), build_dataset(control)
    s_a, t_a, r_a, valid_a = draw(noisy, data_noisy, args.n, args.batch)
    s_b, t_b, r_b, valid_b = draw(control, data_control, args.n, args.batch)
    _, t_scale, _, _ = draw(noisy, data_noisy, args.n, args.batch, seed=args.seed_for_scale)  # the same set, another sampler seed
    a, b = stats(t_a, r_a, threshold), stats(t_b, r_b, threshold)
    print(f"{args.n:,} samples each, batch {args.batch} per rank, seed {noisy.seed}, threshold t = {threshold:.4f} "
          f"(sigma {sigma_noisy}, t_margin {noisy.objective['t_margin']}); {time.time() - start:.0f}s")
    print(f"{'':36} {'(a) noisy run':>40}   {'(b) control':>40}")
    for k in a:
        print(f"{k:36} {fmt(a[k]):>40}   {fmt(b[k]):>40}")
    print(f"{'share of samples at sigma 0':36} {(s_a == 0).float().mean().item():>40.4f}   {(s_b == 0).float().mean().item():>40.4f}")
    print(f"{'share of batch slots valid':36} {valid_a:>40.4f}   {valid_b:>40.4f}")
    gap = cumulative_gap(t_a, t_b)
    below = abs(a["share of t below threshold"] - b["share of t below threshold"])
    print(f"largest gap between the cumulative distributions of t (a vs b): {gap:.6f}")
    print(f"difference of the shares below the threshold (a vs b): {below:.6f}")
    print(f"bitwise identical t and r (a vs b): {torch.equal(t_a, t_b) and torch.equal(r_a, r_b)}")
    print(f"for scale, (a) against itself under seed {args.seed_for_scale}: largest gap {cumulative_gap(t_a, t_scale):.6f}, "
          f"shares below the threshold differ by {abs((t_scale < threshold).float().mean().item() - a['share of t below threshold']):.6f}")
    ok = below < 0.005 and gap < 0.005 and (s_b == 0).all()
    print("PASS" if ok else "FAIL", "(shares below the threshold within 0.005, largest gap below 0.005, control all at sigma 0)")
    sys.exit(0 if ok else 1)
