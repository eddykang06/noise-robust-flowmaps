"""x-prediction (`model.prediction: x`, nrfm.models.build): off by default with every network and run id unchanged,
an exact reparameterization of the iMF signature, and a working training step."""

from dataclasses import asdict

import pytest
import torch
import yaml
from torch import nn

from nrfm.config import kwargs, load
from nrfm.models import MODELS, T_MIN, XPrediction, build
from nrfm.objectives import OBJECTIVES
from nrfm.path import bcast
from nrfm.training import build_dataset, load_run

CONFIG = "configs/noise_robust_imf.yaml"
GAUSS = "corruption={clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"


class AsX(nn.Module):
    """A u-prediction network's outputs rewritten as clean-image estimates: x_u = z - t u, x_v = z - t v."""

    def __init__(self, net):
        super().__init__()
        self.net, self.num_classes = net, net.num_classes

    def forward(self, z, t, h, *args):
        u, v = self.net(z, t, h, *args)
        return z - bcast(t, z) * u, z - bcast(t, z) * v


def inputs(n, dim, num_classes, gen, t_lo=T_MIN):
    t = t_lo + (1 - t_lo) * torch.rand(n, generator=gen)
    h = t * torch.rand(n, generator=gen)
    one = torch.ones(n)
    return torch.randn(n, dim, generator=gen), t, h, one, 0 * one, one, torch.full((n,), num_classes)


def nontrivial(net):
    """Random weights everywhere (the heads start at zero)."""
    torch.manual_seed(3)
    for p in net.parameters():
        nn.init.normal_(p, std=0.1)
    return net


def test_default_is_the_network_itself():
    cfg = load(CONFIG, ["slug=test"])
    assert "prediction" not in cfg.model
    torch.manual_seed(0)
    built = build(cfg.model)
    torch.manual_seed(0)
    plain = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    assert type(built) is type(plain)
    assert all(torch.equal(a, b) for a, b in zip(built.state_dict().values(), plain.state_dict().values()))


def test_x_prediction_is_an_exact_reparameterization():
    cfg = load(CONFIG, ["slug=test"])
    torch.manual_seed(0)
    net = nontrivial(MODELS[cfg.model["name"]](**kwargs(cfg.model)))
    args = inputs(64, cfg.data["dim"], net.num_classes, torch.Generator().manual_seed(1))
    u, v = net(*args)
    xu, xv = XPrediction(AsX(net))(*args)
    # float32 cancellation in (z - (z - t u)) / t: about eps |z| / t, t >= T_MIN
    assert torch.allclose(xu, u, rtol=1e-4, atol=1e-5) and torch.allclose(xv, v, rtol=1e-4, atol=1e-5)


def test_the_loss_and_its_gradients_match_under_the_reparameterization(monkeypatch):
    """Through the noise-robust iMF objective (its JVP included), with the floor at 1e-3 (the objective draws t below
    0.05 now and then, where the floor departs from u-prediction by design); float32 tolerances."""
    monkeypatch.setattr("nrfm.models.T_MIN", 1e-3)
    cfg = load(CONFIG, ["slug=test", "data.n=256", GAUSS])
    batch = build_dataset(cfg)
    out = []
    for wrap in (lambda n: n, lambda n: XPrediction(AsX(n))):
        torch.manual_seed(0)
        net = nontrivial(MODELS[cfg.model["name"]](**kwargs(cfg.model)))
        torch.manual_seed(1)
        loss, _ = OBJECTIVES[cfg.objective["name"]](wrap(net), batch, **kwargs(cfg.objective))
        loss.backward()
        out.append((loss.detach(), [p.grad for p in net.parameters()]))
    (la, ga), (lb, gb) = out
    assert torch.allclose(la, lb, rtol=1e-3)
    assert all(torch.allclose(a, b, rtol=1e-2, atol=1e-4) for a, b in zip(ga, gb) if a is not None)


def test_small_times_use_the_floor():
    cfg = load(CONFIG, ["slug=test"])
    net = XPrediction(nontrivial(MODELS[cfg.model["name"]](**kwargs(cfg.model))))
    args = list(inputs(8, cfg.data["dim"], net.num_classes, torch.Generator().manual_seed(2)))
    args[1] = torch.zeros(8)
    xu, _ = net.net(*args)
    u, _ = net(*args)
    assert torch.isfinite(u).all() and torch.allclose(u, (args[0] - xu) / T_MIN, rtol=1e-6)


def test_a_training_step_runs_changes_the_run_id_and_reloads(tmp_path):
    cfg = load(CONFIG, ["slug=test", "data.n=256", GAUSS, "model.prediction=x", f"out_root={tmp_path}"])
    assert cfg.run_id != load(CONFIG, ["slug=test", "data.n=256", GAUSS, f"out_root={tmp_path}"]).run_id
    torch.manual_seed(0)
    net = build(cfg.model)
    assert isinstance(net, XPrediction)
    loss, _ = OBJECTIVES[cfg.objective["name"]](net, build_dataset(cfg), **kwargs(cfg.objective))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    run = tmp_path / cfg.run_id
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.save({"ema": net.state_dict(), "step": 1}, run / "ckpt.pt")
    _, loaded, step = load_run(run)
    assert isinstance(loaded, XPrediction) and step == 1


def test_an_unknown_prediction_is_refused():
    with pytest.raises(ValueError, match="u or x"):
        build({**load(CONFIG, ["slug=test"]).model, "prediction": "eps"})
