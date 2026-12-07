"""A two-mode Gaussian mixture in 2D with a closed-form velocity, so the exact flow map is known (by RK4 on the ODE):
a reference to score a flow map against, not used in training.

p0 = 1/2 N(-MU, S^2 I) + 1/2 N(MU, S^2 I), MU = (1, 0), S = 0.25. On the path x_t = (1 - t) x0 + t eps, given mode k,
x_t ~ N((1 - t) mu_k, s_t^2 I) with s_t^2 = (1 - t)^2 S^2 + t^2, and
E[x0 | x_t, k] = mu_k + (1 - t) S^2 / s_t^2 (x_t - (1 - t) mu_k),  E[eps | x_t, k] = t / s_t^2 (x_t - (1 - t) mu_k),
so v(x, t) = E[eps - x0 | x_t = x] is their mixture under the modes' posterior weights. The flow map Phi_{t->r} integrates
dx/dt = v from t down to r with RK4; the exact average velocity is u(x, r, t) = (x - Phi_{t->r}(x)) / (t - r).

`exact_scores(net, cfg)` (training.evaluate adds it to the metric): the MSE of the 1- and 2-step samples against
Phi_{1->0}(eps) on fixed eps, and of u_theta(x, r, t) against u on fixed (x, r, t) draws (x from p_t), overall and by t
bin, with bin edges sigma / (1 + sigma) for sigma in SIGMA_EDGES: noisy training samples of level sigma train only at
t > sigma / (1 + sigma), so the bin below an edge sees no noisy sample above that sigma."""

import torch

from nrfm.config import Config
from nrfm.data import Batch

PIXELS = False  # points
ON_DEVICE = True
MU, S = torch.tensor([1.0, 0.0]), 0.25
RK4_STEPS = 400           # per unit time; the exact map's error is far below the models'
N_EXACT, EXACT_SEED = 4096, 30_000
SIGMA_EDGES = (0.25, 0.5, 0.75, 1.0)


def sample(n: int, gen: torch.Generator) -> torch.Tensor:
    sign = 2 * torch.randint(0, 2, (n, 1), generator=gen) - 1
    return sign * MU + S * torch.randn(n, 2, generator=gen)


def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """v(x, t) for x [N, 2], t [N] (float64 inside)."""
    x, t = x.double(), t.double()[:, None]
    mus = torch.stack([-MU, MU]).to(x)                          # [2, 2]
    st2 = (1 - t) ** 2 * S ** 2 + t ** 2                        # [N, 1]
    d = x[:, None] - (1 - t)[:, None] * mus                     # [N, 2 modes, 2]
    logw = -(d ** 2).sum(-1) / (2 * st2)                        # equal priors, equal covariances
    w = torch.softmax(logw, 1)[..., None]                       # [N, 2, 1]
    e_x0 = mus + ((1 - t) * S ** 2 / st2)[:, None] * d
    e_eps = (t / st2)[:, None] * d
    return (w * (e_eps - e_x0)).sum(1)


def flow(x: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Phi_{t->r}(x) by RK4 with ceil(RK4_STEPS (t - r)) steps for the largest gap, all points stepping in lockstep."""
    x, t, r = x.double(), t.double(), r.double()
    n = max(int(torch.ceil(RK4_STEPS * (t - r).max()).item()), 1)
    h = (r - t) / n                                             # negative: towards the data
    for _ in range(n):
        k1 = velocity(x, t)
        k2 = velocity(x + h[:, None] / 2 * k1, t + h / 2)
        k3 = velocity(x + h[:, None] / 2 * k2, t + h / 2)
        k4 = velocity(x + h[:, None] * k3, t + h)
        x, t = x + h[:, None] / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + h
    return x


def exact_u(x: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (x.double() - flow(x, t, r)) / (t - r).double()[:, None]


def build(cfg: Config, gen: torch.Generator) -> Batch:
    return Batch(x=sample(cfg.data["n"], gen), sigma=torch.zeros(cfg.data["n"]))


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    return Batch(x=sample(n, gen), sigma=torch.zeros(n))


def exact_draws(device):
    """The fixed scoring sets: eps for the samples; (x, r, t) for u, t ~ U[0.02, 1], r ~ U[0, t), x ~ p_t."""
    gen = torch.Generator().manual_seed(EXACT_SEED)
    eps = torch.randn(N_EXACT, 2, generator=gen)
    t = 0.02 + 0.98 * torch.rand(N_EXACT, generator=gen)
    r = t * torch.rand(N_EXACT, generator=gen)
    x = (1 - t)[:, None] * sample(N_EXACT, gen) + t[:, None] * torch.randn(N_EXACT, 2, generator=gen)
    return eps.to(device), x.to(device), r.to(device), t.to(device)


@torch.no_grad()
def exact_scores(net, cfg: Config) -> dict:
    from nrfm.training import draw
    device = next(net.parameters()).device
    eps, x, r, t = exact_draws(device)
    target = flow(eps, torch.ones(len(eps), device=device), torch.zeros(len(eps), device=device))
    out = {}
    for steps in (1, 2):
        sample_ = draw(net, cfg, eps, steps, None, 1.0)
        out[f"map_mse@{steps}"] = ((sample_.double() - target) ** 2).sum(1).mean().item()
    one, zero = torch.ones_like(t), torch.zeros_like(t)
    null = torch.full((len(t),), net.num_classes, device=device)
    u = net(x, t, t - r, one, zero, one, null)[0].double()
    err = ((u - exact_u(x, r, t)) ** 2).sum(1)
    out["u_mse"] = err.mean().item()
    edges = [0.0, *[s / (1 + s) for s in SIGMA_EDGES], 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t < hi) if hi < 1 else (t >= lo)
        out[f"u_mse_t[{lo:.3f},{hi:.3f})"] = err[m].mean().item()
    return out


def final_reference(cfg: Config) -> dict:
    seed = cfg.final_eval["reference"]
    batch = reference(cfg, cfg.final_eval["n_samples"], torch.Generator().manual_seed(seed))
    return {"batch": batch, "shape": (2,), "source": {"seed": seed}}


def figure(cfg: Config, data: Batch, ref: Batch, generated: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 1 + len(generated), figsize=(3.2 * (1 + len(generated)), 3.2), squeeze=False)
    for ax, (name, pts) in zip(axes[0], [("reference", ref.x), *((f"{k} step(s)", v) for k, v in generated.items())]):
        p = pts.detach().cpu()[:2000]
        ax.scatter(p[:, 0], p[:, 1], s=1)
        ax.set(title=name, xlim=(-2.5, 2.5), ylim=(-2, 2))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
