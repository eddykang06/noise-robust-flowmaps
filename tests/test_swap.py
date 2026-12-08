"""The pipeline is general: a flow map (MeanFlow or iMF) and a corruption are each chosen by config alone. For every
pair, the same code builds the data, the network and the objective, takes an optimizer step and samples."""
import numpy as np
import pytest
import torch

from nrfm import corrupt as corrupt_module
from nrfm.config import kwargs, load
from nrfm.corrupt import save_split
from nrfm.datasets import cifar10
from nrfm.models import build
from nrfm.objectives import OBJECTIVES
from nrfm.training import build_dataset, samples

FLOW_MAPS = {"mf": "configs/cifar10.yaml", "imf": "configs/cifar10_imf.yaml"}
CORRUPTIONS = {  # each a corruption section override; non-Gaussian ones train as Gaussian at their recorded level
    "gaussian": ["corruption.ops=[{name: additive, noise: gaussian, sigma: 0.5, seed: 42}]"],
    "laplace": ["corruption.ops=[{name: additive, noise: laplace, sigma: 0.5, seed: 42}]", "objective.nongaussian=as_gaussian"],
    "blur": ["corruption.ops=[{name: blur, sigma_px: 0.8}]", "objective.nongaussian=as_gaussian"],
    "clean only": ["data.keep_noisy=false"],
}


@pytest.fixture
def cifar_files(tmp_path, monkeypatch):
    """100 training images (10 per class), 20 test images, and the class-stratified 10% split."""
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    corrupt_module.load_levels.cache_clear(); cifar10.load.cache_clear()
    rng = np.random.default_rng(0)
    (tmp_path / "cifar10").mkdir()
    for split, n in [("train", 100), ("test", 20)]:
        np.savez(tmp_path / "cifar10" / f"{split}.npz", images=rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8),
                 labels=np.arange(n) % 10)
    save_split(tmp_path / "cifar10/splits/clean0.10-seed42.json", torch.arange(100) % 10, 0.1, seed=42)
    yield tmp_path
    corrupt_module.load_levels.cache_clear(); cifar10.load.cache_clear()


@pytest.mark.parametrize("corruption", CORRUPTIONS)
@pytest.mark.parametrize("flow_map", FLOW_MAPS)
def test_any_flow_map_trains_and_samples_on_any_corruption(cifar_files, flow_map, corruption):
    cfg = load(FLOW_MAPS[flow_map], ["slug=test", "out_root=/tmp", "sampler.steps=[1, 2]", "sampler.batch=2",
                                    *CORRUPTIONS[corruption]])
    data = build_dataset(cfg)
    corrupted = (data.sigma > 0) | (data.nongaussian if data.nongaussian is not None else False)  # blur keeps sigma 0
    assert corrupted.any() != (corruption == "clean only")             # corrupted samples present unless dropped
    batch = data[torch.arange(min(4, len(data)))]
    torch.manual_seed(0)
    net = build(cfg.model)
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=cfg.train["lr"])
    loss, logs = OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    out = samples(net.eval(), cfg, batch[:2])                          # the generic sampler, every step count
    assert set(out) == {1, 2} and all(o.shape == batch.x[:2].shape and torch.isfinite(o).all() for o in out.values())


def test_the_two_flow_maps_share_everything_but_model_and_objective():
    """Swapping MeanFlow for iMF is a config choice: the data, corruption and evaluation sections are the same kind."""
    mf, imf = (load(c, ["slug=test", "out_root=/tmp"]) for c in FLOW_MAPS.values())
    assert mf.data == imf.data and mf.corruption == imf.corruption
    assert mf.metric["name"] == imf.metric["name"] == "fid" and mf.sampler["name"] == imf.sampler["name"]
    assert (mf.model["name"], mf.objective["name"]) == ("mf_unet", "noise_robust_mf")
    assert (imf.model["name"], imf.objective["name"]) == ("imfDiT_B_2", "noise_robust_imf")
