"""objective.weighting: inverse_variance of the noise-robust objective. (a) The weight is a function of (t, sigma)
and past batches only; (b) it keeps the minimiser; (c) Var(v_hat | z_t) is the clean part plus the exact excess
d sigma^2 / (t^2 (1 - c)). (b) and (c) on a self-contained 1-D Gaussian x_0, where v(z) and Var(eps - x_0 | z) are
closed-form."""

import json
from dataclasses import replace

import pytest
import torch

from nrfm.config import kwargs, load
from nrfm.models import MODELS
from nrfm.objectives import OBJECTIVES, noise_robust_imf
from nrfm.training import build_dataset, train

M, S, T = 0.5, 0.8, 0.7   # x_0 ~ N(M, S^2) in 1-D, at one time T
D = (1 - T) ** 2 * S ** 2 + T ** 2   # Var(z)
SLOPE = (T - (1 - T) * S ** 2) / D   # v(z) = E[eps - x_0 | z] = SLOPE (z - (1 - T) M) - M
V_CLEAN = 1 + S ** 2 - (T - (1 - T) * S ** 2) ** 2 / D   # Var(eps - x_0 | z), the same for every z
SIGMAS = (0.0, 0.3, 0.6)   # all below T / (1 - T): every sample is valid at T
NOISY = ["slug=test", "data.n=512", "objective.weighting=inverse_variance",
         "corruption={clean_frac: 0.33, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"]


def toy(n: int, seed: int):
    """Observations y = x_0 + sigma eta at mixed sigma, noised to time T: (sigma, z, v_hat, exact v(z))."""
    gen = torch.Generator().manual_seed(seed)
    draw = lambda: torch.randn(n, 1, generator=gen, dtype=torch.float64)
    sigma = torch.tensor(SIGMAS, dtype=torch.float64)[torch.randint(len(SIGMAS), (n,), generator=gen)]
    y = M + S * draw() + sigma[:, None] * draw()
    z, v_hat = noise_robust_imf.ambient_noising(y, sigma, torch.full((n,), T, dtype=torch.float64), draw())
    return sigma, z[:, 0], v_hat[:, 0], SLOPE * (z[:, 0] - (1 - T) * M) - M


def excess(sigma: float) -> float:
    return noise_robust_imf.noise_excess(torch.tensor(T, dtype=torch.float64), torch.tensor(sigma, dtype=torch.float64), 1).item()


def test_c_the_target_variance_is_the_clean_part_plus_the_exact_excess():
    sigma, _, v_hat, v = toy(1_000_000, 0)
    for s in SIGMAS:
        r = (v_hat - v)[sigma == s]
        assert abs(r.mean().item()) < 5 * r.std().item() / len(r) ** 0.5, s   # no bias: E[v_hat | z] = v(z)
        total = (r ** 2).mean().item()
        assert abs(total / (V_CLEAN + excess(s)) - 1) < 0.01, (s, total, V_CLEAN + excess(s))


def test_b_the_weighting_keeps_the_minimiser():
    """Least squares of v_hat on (z, 1), a free table that holds the exact v(z): with the option's weights and
    without, both reach the exact coefficients."""
    sigma, z, v_hat, _ = toy(1_000_000, 1)
    net = torch.nn.Linear(1, 1)
    noise_robust_imf._clean[net] = {"v_clean": torch.full((noise_robust_imf.T_BINS,), V_CLEAN, dtype=torch.float64), "waited": 1}
    w = noise_robust_imf.inverse_variance(net, torch.full_like(z, T), sigma, torch.ones_like(z, dtype=torch.bool), 1)
    assert w[sigma == 0].mean() > w[sigma == 0.3].mean() > w[sigma == 0.6].mean()
    exact = torch.tensor([SLOPE, -SLOPE * (1 - T) * M - M], dtype=torch.float64)
    x = torch.stack([z, torch.ones_like(z)], 1)
    for weights in (torch.ones_like(w), w):
        coef = torch.linalg.solve(x.T @ (weights[:, None] * x), x.T @ (weights * v_hat))
        assert torch.allclose(coef, exact, atol=0.01), (coef, exact)


def test_a_the_weight_depends_on_t_sigma_and_past_batches_only(monkeypatch):
    """With (t, r, sigma) and the running state fixed, changing an example's y or its noise eps leaves its weight
    unchanged; the batch's own losses enter the state only after its weights are fixed."""
    cfg = load("configs/noise_robust_imf.yaml", NOISY)
    batch = build_dataset(cfg)
    assert (batch.sigma > 0).any() and (batch.sigma == 0).any()
    torch.manual_seed(0)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    gen = torch.Generator().manual_seed(2)
    t = 0.05 + 0.9 * torch.rand(len(batch.sigma), generator=gen)
    tr = (t, t * torch.rand(len(t), generator=gen), torch.zeros(len(t), dtype=torch.bool))
    monkeypatch.setattr(noise_robust_imf, "sample_tr", lambda *a: tr)
    state = {"v_clean": 1 + torch.rand(noise_robust_imf.T_BINS, generator=gen), "waited": 1}
    weights, inverse_variance = [], noise_robust_imf.inverse_variance
    monkeypatch.setattr(noise_robust_imf, "inverse_variance", lambda *a: weights.append(inverse_variance(*a)) or weights[-1])
    for x, seed in ((batch.x, 1), (batch.x + 0.5, 1), (batch.x, 2)):   # then y changed, then eps changed
        noise_robust_imf._clean[net] = {"v_clean": state["v_clean"].clone(), "waited": 1}
        torch.manual_seed(seed)
        OBJECTIVES[cfg.objective["name"]](net, replace(batch, x=x), **kwargs(cfg.objective))
        assert not torch.equal(noise_robust_imf._clean[net]["v_clean"], state["v_clean"])
    assert torch.equal(weights[0], weights[1]) and torch.equal(weights[0], weights[2])
    valid = (batch.sigma == 0) | (t > batch.sigma / (1 + batch.sigma) + cfg.objective["t_margin"])
    noise_robust_imf._clean[net] = {"v_clean": state["v_clean"].clone(), "waited": 1}
    assert torch.equal(weights[0], inverse_variance(net, t, batch.sigma, valid, noise_robust_imf.real_entries(batch.x, None)))
    assert torch.allclose(weights[0][valid].mean(), torch.tensor(1.0)) and (weights[0][~valid] == 0).all()


def test_the_excess_counts_only_real_entries_of_a_masked_batch(monkeypatch):
    cfg = load("configs/noise_robust_imf.yaml", NOISY)
    batch = build_dataset(cfg)
    mask = torch.rand(batch.x.shape, generator=torch.Generator().manual_seed(3)) < 0.7
    seen = []
    monkeypatch.setattr(noise_robust_imf, "noise_excess", lambda t, sigma, d: seen.append(d) or 0 * t)
    torch.manual_seed(0)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    noise_robust_imf._clean[net] = {"v_clean": torch.ones(noise_robust_imf.T_BINS), "waited": 1}
    OBJECTIVES[cfg.objective["name"]](net, replace(batch, mask=mask), **kwargs(cfg.objective))
    assert torch.equal(seen[0], mask.flatten(1).sum(1).float())


def test_training_without_clean_samples_raises(monkeypatch):
    cfg = load("configs/noise_robust_imf.yaml", [*NOISY[:3], "corruption={clean_frac: 0.0, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"])
    batch = build_dataset(cfg)
    assert (batch.sigma > 0).all()
    monkeypatch.setattr(noise_robust_imf, "CLEAN_WAIT", 3)
    torch.manual_seed(0)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    for _ in range(2):
        OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective))
    with pytest.raises(ValueError, match="clean"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_weighted_run_resumes_bitwise(tmp_path, monkeypatch):
    """Interrupted at its first checkpoint and resumed, a weighted run ends with the same records and the same
    checkpoint, running state included, as an uninterrupted one."""
    extra = [*NOISY[2:], "train.steps=400", "train.eval_every=200", "train.lr=1.0e-3", "metric.n_samples=256"]
    run = lambda name: train(load("configs/noise_robust_imf.yaml", [f"slug={name}", f"out_root={tmp_path}/{name}",
                                                                     f"runs_dir={tmp_path}", *extra]))
    run("whole")
    real_save = torch.save
    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run("resumed")
    monkeypatch.undo()
    run("resumed")
    records = {n: [json.loads(l)["metrics"] for l in (tmp_path / f"{n}.jsonl").read_text().splitlines()] for n in ("whole", "resumed")}
    assert records["whole"][-1] == records["resumed"][-1]   # the interrupted run stopped before its first record
    ckpts = {n: torch.load(next((tmp_path / n).rglob("ckpt.pt")), map_location="cpu") for n in ("whole", "resumed")}
    assert torch.equal(ckpts["whole"]["objective_states"][0]["v_clean"], ckpts["resumed"]["objective_states"][0]["v_clean"])
    assert all(torch.equal(ckpts["whole"]["net"][k], ckpts["resumed"]["net"][k]) for k in ckpts["whole"]["net"])


def test_the_option_is_off_by_default_and_refused_with_the_adaptive_weight():
    cfg = load("configs/noise_robust_imf.yaml", NOISY[:2] + NOISY[3:])
    assert "weighting" not in cfg.objective   # no config sets it: every run id is unchanged (test_sigma_estimator pins them)
    batch = build_dataset(cfg)
    out = []
    for extra in ({}, {"weighting": "none"}):
        torch.manual_seed(0)
        net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
        torch.manual_seed(1)
        out.append(OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective), **extra)[0])
    assert torch.equal(*out)
    with pytest.raises(ValueError, match="norm_p"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "norm_p": 1.0, "weighting": "inverse_variance"})
    with pytest.raises(ValueError, match="none or inverse_variance"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "weighting": "adaptive"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_running_state_updates_under_deterministic_algorithms_on_cuda():
    gen = torch.Generator().manual_seed(4)
    t, loss_v, clean = torch.rand(512, generator=gen), torch.rand(512, generator=gen), torch.rand(512, generator=gen) < 0.5
    on_cpu, on_gpu = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    noise_robust_imf.record_clean(on_cpu, loss_v, t, clean)
    torch.use_deterministic_algorithms(True)
    try:
        noise_robust_imf.record_clean(on_gpu, loss_v.cuda(), t.cuda(), clean.cuda())
    finally:
        torch.use_deterministic_algorithms(False)
    assert torch.allclose(noise_robust_imf._clean[on_gpu]["v_clean"].cpu(), noise_robust_imf._clean[on_cpu]["v_clean"], equal_nan=True)
