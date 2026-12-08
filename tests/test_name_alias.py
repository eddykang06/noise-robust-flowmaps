"""The rename of ambient iMF to noise-robust iMF (2026-12-06) is backward compatible: `ambient_imf` stays
an alias in OBJECTIVES, so run directories, checkpoints and records from before it load, evaluate,
sample, final-evaluate and resume, and old configs keep their run ids."""

from dataclasses import asdict

import torch
import yaml

from scripts.eval.final_eval import final_eval
from nrfm.config import kwargs, load
from nrfm.data import DEVICE
from nrfm.models import MODELS
from nrfm.objectives import OBJECTIVES
from nrfm.training import build_dataset, draw, evaluate, load_run, reference

GAUSS = "corruption={clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"


def test_both_names_give_bitwise_identical_losses_and_gradients():
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "data.n=256", GAUSS])
    batch = build_dataset(cfg)
    assert (batch.sigma > 0).any() and (batch.sigma == 0).any()
    out = []
    for name in ("noise_robust_imf", "ambient_imf"):
        torch.manual_seed(0)
        net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
        torch.manual_seed(1)
        loss, _ = OBJECTIVES[name](net, batch, **kwargs(cfg.objective))
        loss.backward()
        out.append((loss.detach(), [p.grad for p in net.parameters()]))
    (loss_a, grads_a), (loss_b, grads_b) = out
    assert torch.equal(loss_a, loss_b)
    assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(grads_a, grads_b))


def test_an_old_config_keeps_its_run_id_and_differs_only_in_the_name():
    """configs/noise_robust_imf.yaml with the old objective name is configs/ambient_imf.yaml at main 471de4b:
    the run id hashes the whole config, so the pinned id also shows nothing else changed."""
    old = load("configs/noise_robust_imf.yaml", ["slug=demo", "seed=42", "objective.name=ambient_imf", GAUSS])
    new = load("configs/noise_robust_imf.yaml", ["slug=demo", "seed=42", GAUSS])
    assert old.run_id == "ambient_imf-s42-ed9ba52b"
    assert new.run_id.startswith("noise_robust_imf-s42-") and new.objective == {**old.objective, "name": "noise_robust_imf"}
    assert {k: v for k, v in asdict(new).items() if k != "objective"} == {k: v for k, v in asdict(old).items() if k != "objective"}


def test_a_run_dir_from_before_the_rename_loads_evaluates_and_samples(tmp_path):
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "objective.name=ambient_imf", f"out_root={tmp_path}",
                                                 f"runs_dir={tmp_path}", "data.n=500", "metric.n_samples=64", GAUSS])
    torch.manual_seed(0)
    run = tmp_path / cfg.run_id
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.save({"ema": MODELS[cfg.model["name"]](**kwargs(cfg.model)).state_dict(), "step": 3}, run / "ckpt.pt")
    loaded, net, step = load_run(run)
    assert loaded.objective["name"] == "ambient_imf" and loaded.run_id == cfg.run_id and step == 3
    assert all(torch.isfinite(torch.tensor(v)) for v in evaluate(net, loaded, reference(loaded).to(DEVICE)).values())
    assert draw(net, loaded, torch.randn(8, cfg.data["dim"], device=DEVICE), 1, None, 1.0).shape == (8, cfg.data["dim"])
    final_eval(run, ["final_eval.n_samples=64", "final_eval.steps=[1]", "final_eval.metrics=[wasserstein2]"])
    assert '"kind": "final_eval"' in (tmp_path / "test.jsonl").read_text()
