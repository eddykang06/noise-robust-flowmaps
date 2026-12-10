"""Hagen 20x actin (nrfm.datasets.hagen) on synthetic TIFFs: the overlap-aware split, the transform, the tile filter,
lazy crops, build_dataset with and without estimated sigma, a training step, the sigma estimator, and train.dihedral."""


import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from nrfm.config import kwargs, load
from nrfm.data import Batch
from nrfm.datasets import hagen
from nrfm.metrics import FEATURES
from nrfm.models import build as build_model, meanflow
from nrfm.objectives import OBJECTIVES
from nrfm.sigma_estimator import fingerprint, fit
from nrfm.training import build_dataset, dihedral
from scripts.eval import final_eval as final_eval_script

# 512 px fields give 128 px split thumbnails, where chance phase-correlation peaks stay well below OVERLAP. Blob
# centres keep 3 widths (EDGE px) from the borders: blobs cut by the border make edge steps whose correlation peaks at
# zero shift along an axis reach OVERLAP between unrelated fields (62076530) and chain all fields into one group.
SIZE, TILE, STRIDE, BLOBS, EDGE = 512, 32, 64, 64, 42
SMALL = ["slug=test", f"data.tile={TILE}", f"data.stride={STRIDE}", "data.average=1",
         "sigma_estimator.batch=16", "sigma_estimator.eval_batch=32", "sigma_estimator.max_steps=3",
         "sigma_estimator.min_steps=0", "sigma_estimator.eval_every=3", "sigma_estimator.patience=1"]


@pytest.fixture(autouse=True)
def tiny_unet(monkeypatch):
    """The Hagen U-Net architecture at the test tiles' size (32 px), two levels, 16 channels."""
    monkeypatch.setitem(meanflow.ARCHS, "hagen256", {**meanflow.CONFIG, "img_resolution": TILE, "in_channels": 1,
                                                    "out_channels": 1, "channel_mult": [1, 1], "attn_resolutions": [16],
                                                    "model_channels": 16, "num_blocks": 1})


def save_stack(path, images):
    pages = [Image.fromarray(x.astype(np.uint16)) for x in images]
    pages[0].save(path, save_all=True, append_images=pages[1:])


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """100 fields of BLOBS blobby cells; field 1 is field 0 shifted (an overlap); high = offset + signal, low = offset +
    a Poisson count of a thirtieth of it, scaled by the gain 4."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    big = np.zeros((SIZE + 16, SIZE + 16))
    fields = []
    for k in range(100):
        s = np.zeros((SIZE + 16, SIZE + 16))
        for _ in range(BLOBS):
            i, j = rng.integers(8 + EDGE, SIZE + 8 - EDGE, 2)
            yy, xx = np.ogrid[:SIZE + 16, :SIZE + 16]
            s += 3000 * np.exp(-((yy - i) ** 2 + (xx - j) ** 2) / (2 * rng.uniform(6, 14) ** 2))
        big = s if k == 0 else big
        fields.append(big[8:8 + SIZE, 16:16 + SIZE] if k == 1 else s[8:8 + SIZE, 8:8 + SIZE])
    signal = np.stack(fields)
    high = 100 + signal + rng.normal(0, 5, signal.shape)
    low = 100 + 4 * rng.poisson(signal / 120) + rng.normal(0, 3, signal.shape)
    (root / "hagen" / "raw").mkdir(parents=True)
    save_stack(root / "hagen" / "raw" / hagen.FILES["clean"], np.clip(high, 0, 65535))
    save_stack(root / "hagen" / "raw" / hagen.FILES["noisy"], np.clip(low, 0, 65535))
    mp = pytest.MonkeyPatch()
    mp.setenv("NRFM_DATA", str(root))
    hagen.assemble()
    yield root
    mp.undo()


@pytest.fixture
def meta(data_root):
    return hagen.load()[2]


def config(*extra):
    return load("configs/hagen.yaml", [*SMALL, *extra])


def test_split_keeps_overlapping_fields_together(meta):
    assert len(meta["train"]) == 80 and len(meta["test"]) == 20 and not set(meta["train"]) & set(meta["test"])
    assert any({0, 1} <= set(g) for g in meta["groups"])
    assert (0 in meta["train"]) == (1 in meta["train"])


def test_the_map_puts_the_clean_fields_percentiles_at_plus_minus_one(data_root, meta):
    cfg = config()
    high, cal = hagen.load()[0], hagen.calibration(cfg)
    x = np.concatenate([hagen.transform(np.asarray(high[k]), k, "clean", cal)[::4, ::4].ravel()
                        for k in hagen.clean_fields(meta, cfg)])
    assert np.allclose(np.quantile(x, [0.005, 0.995]), [-1, 1], atol=0.02)


def test_tile_counts_and_the_filter_rule(data_root, meta):
    every = build_dataset(config("data.fg_frac=0", "data.clean_frac=1.0"))
    per = ((SIZE - TILE) // STRIDE + 1) ** 2
    assert len(every) == 80 * per
    high, cal = hagen.load()[0], hagen.calibration(config("data.clean_frac=1.0"))
    k = meta["train"][0]
    x = hagen.transform(np.asarray(high[k]), k, "clean", cal)
    kept = hagen.positions(x, "clean", cal, TILE, STRIDE, 0.25)
    brute = [(i, j) for i in range(0, SIZE - TILE + 1, STRIDE) for j in range(0, SIZE - TILE + 1, STRIDE)
             if (x[i:i + TILE, j:j + TILE] > cal["cut"]["clean"]).mean() >= 0.25]
    assert [tuple(p) for p in kept.tolist()] == brute


def test_crops_equal_explicit_slices(data_root, meta):
    data = build_dataset(config("data.clean_frac=1.0"))
    high, cal = hagen.load()[0], hagen.calibration(config("data.clean_frac=1.0"))
    batch = data[torch.arange(0, len(data), max(len(data) // 7, 1))].crop()
    order = sorted(meta["train"])   # clean_frac 1: every train field is clean, in sorted order
    for x, (f, i, j) in zip(batch.x, data[torch.arange(0, len(data), max(len(data) // 7, 1))].pos.tolist()):
        k = order[f]
        assert torch.equal(x[0], torch.from_numpy(hagen.transform(np.asarray(high[k]), k, "clean", cal))[i:i + TILE, j:j + TILE])


class Reads:
    """An array that records which fields (first index) are read."""
    def __init__(self, a, seen):
        self.a, self.seen = a, seen

    def __getitem__(self, k):
        self.seen.add(int(k))
        return self.a[k]

    def __len__(self):
        return len(self.a)


def test_a_run_reads_only_its_clean_fields_high_exposures_and_no_test_field(data_root, meta, monkeypatch):
    """Calibration and the training set read the high exposure only of the run's clean fields, the low exposure only
    of train fields (clean: calibration; others: training), and nothing of the test fields."""
    high, low, _ = hagen.load()
    seen = {"high": set(), "low": set()}
    monkeypatch.setattr(hagen, "load", lambda: (Reads(high, seen["high"]), Reads(low, seen["low"]), meta))
    monkeypatch.setattr(hagen, "_CALIBRATIONS", {})
    cfg = config()
    build_dataset(cfg)
    assert seen["high"] == set(hagen.clean_fields(meta, cfg)) and len(seen["high"]) == 8
    assert seen["low"] <= set(meta["train"]) and not (seen["high"] | seen["low"]) & set(meta["test"])


def test_runs_with_the_same_clean_fields_share_one_calibration(data_root, monkeypatch):
    monkeypatch.setattr(hagen, "_CALIBRATIONS", {})
    a, b = hagen.calibration(config()), hagen.calibration(config("data.keep_noisy=false"))
    assert a is b
    other = hagen.calibration(config("data.clean_frac=0.2"))
    assert other["a"] != a["a"] and other["lo"] != a["lo"]


def test_sigma_labels_split_and_keep_noisy(data_root, meta):
    data = build_dataset(config())
    noisy = data.sigma > 0
    cal = hagen.calibration(config())
    assert torch.allclose(data.sigma[noisy], torch.tensor(2 / (cal["hi"] - cal["lo"])))
    assert len(torch.unique(data.pos[~noisy, 0])) <= 8 and len(torch.unique(data.pos[noisy, 0])) <= 72
    clean_only = build_dataset(config("data.keep_noisy=false"))
    assert len(clean_only) == int((~noisy).sum()) and (clean_only.sigma == 0).all()


def test_reference_comes_from_test_fields(data_root, meta):
    ref = hagen.reference(config(), 16, torch.Generator().manual_seed(0))
    assert ref.x.shape == (16, 1, TILE, TILE) and (ref.sigma == 0).all()


def test_x_gives_shape_and_device_but_no_values(data_root):
    data = build_dataset(config())
    assert data.x.shape == (len(data), 1, TILE, TILE) and data.x.device == torch.device("cpu")
    with pytest.raises(TypeError):
        data.x[0]


def test_build_dataset_takes_estimated_sigma(data_root, tmp_path):
    cfg = config()
    data = build_dataset(cfg)
    sigma_hat = torch.where(data.sigma > 0, 0.5 * torch.ones(len(data)), torch.zeros(len(data)))
    torch.save({"sigma_hat": sigma_hat, "fingerprint": fingerprint(cfg)}, tmp_path / "labels.pt")
    labelled = build_dataset(config(f"data.sigma_hat={tmp_path / 'labels.pt'}"))
    assert torch.equal(labelled.sigma, sigma_hat) and torch.equal(labelled.pos, data.pos)


def test_a_cpu_training_step_with_a_tiny_unet(data_root):
    cfg = config()
    data = build_dataset(cfg)
    batch = data[torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:4]].to("cpu")
    torch.manual_seed(0)
    net = build_model(cfg.model)
    loss, _ = OBJECTIVES[cfg.objective["name"]](net, dihedral(batch), **kwargs(cfg.objective))
    loss.backward()
    assert torch.isfinite(loss)


def test_the_sigma_estimator_fits_on_tiles(data_root):
    cfg = config()
    data = build_dataset(cfg)
    g, val, n_fit, n_hold = fit(data, torch.nonzero(data.sigma == 0).squeeze(1), cfg, "cpu")
    assert n_fit + n_hold > 0 and np.isfinite(val["rms_log_err"])


def test_dihedral_gives_the_eight_symmetries():
    x = torch.arange(16.0).view(1, 1, 4, 4).expand(400, 1, 4, 4).contiguous()
    torch.manual_seed(0)
    out = dihedral(Batch(x=x, sigma=torch.zeros(400))).x
    distinct = {tuple(o.flatten().tolist()) for o in out}
    assert len(distinct) == 8 and all(sorted(o.flatten().tolist()) == list(range(16)) for o in out)
    with pytest.raises(ValueError, match="square"):
        dihedral(Batch(x=torch.zeros(2, 1, 4, 6), sigma=torch.zeros(2)))


def test_dihedral_moves_a_per_pixel_mask_with_its_pixels():
    """x and its mask under the same symmetry: masked entries stay where the values they mask went; sigma is kept."""
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 1, 5, 5, generator=gen)
    mask = torch.rand(64, 1, 5, 5, generator=gen) < 0.5
    sigma = torch.rand(64, generator=gen)
    torch.manual_seed(0)
    out = dihedral(Batch(x=x, sigma=sigma, mask=mask))
    assert torch.equal(out.sigma, sigma)
    for i in range(64):   # the masked values are the same set before and after, and the mask moved with them
        assert torch.equal(out.x[i][out.mask[i]].sort().values, x[i][mask[i]].sort().values)
    assert not torch.equal(out.mask, mask)
    with pytest.raises(ValueError, match="partly per-pixel"):
        dihedral(Batch(x=x, sigma=sigma, mask=torch.ones(64, 1, 5, dtype=torch.bool)))


def test_average_option_averages_the_crop_and_halves_sigma(data_root, meta):
    plain, averaged = build_dataset(config("data.average=1")), build_dataset(config("data.average=2"))
    assert torch.equal(plain.pos, averaged.pos) and torch.allclose(averaged.sigma, plain.sigma / 2)
    assert averaged.x.shape == (len(plain), 1, TILE // 2, TILE // 2)
    idx = torch.arange(0, len(plain), max(len(plain) // 7, 1))
    full, small = plain[idx].crop().x, averaged[idx].crop().x
    assert torch.allclose(small, full.reshape(len(idx), 1, TILE // 2, 2, TILE // 2, 2).mean((3, 5)), atol=1e-6)


def clean_slices():
    """The clean training tiles sliced explicitly from the transformed fields, as uint8 images."""
    data = build_dataset(config())
    keep = data.sigma == 0
    tiles = torch.stack([data.fields[f, :, i:i + TILE, j:j + TILE] for f, i, j in data.pos[keep].tolist()])
    return hagen.to_images(tiles)


def test_nn_references_are_the_clean_tiles_cropped_chunk_by_chunk(data_root, monkeypatch):
    monkeypatch.setattr(final_eval_script, "CHUNK", 7)   # chunks cut through the set
    cfg = config("final_eval.nn_symmetries=false")
    refs = final_eval_script.nn_references(cfg, "raw")
    assert set(refs) == {"clean"} and torch.equal(refs["clean"], clean_slices().flatten(1).float())


def test_nn_references_with_the_eight_symmetries(data_root, monkeypatch):
    monkeypatch.setattr(final_eval_script, "CHUNK", 7)
    refs = final_eval_script.nn_references(config(), "raw")["clean"]
    tiles = clean_slices()
    assert len(refs) == 8 * len(tiles)
    for k in range(8):
        assert torch.equal(refs[k * len(tiles):(k + 1) * len(tiles)], final_eval_script.symmetry(tiles, k).flatten(1).float())


def test_final_eval_scores_hagen_end_to_end(data_root, tmp_path, monkeypatch):
    """An untrained tiny run directory: FID against every clean test tile and nearest-neighbour similarity to the
    clean training tiles in 8 symmetries, with stand-in Inception features."""
    monkeypatch.setitem(FEATURES, "inception", lambda images: (images.flatten(1).float()[:, :6], None))
    cfg = config(f"out_root={tmp_path}", f"runs_dir={tmp_path}")
    torch.manual_seed(0)
    net = build_model(cfg.model)
    run = tmp_path / cfg.run_id
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.save({"ema": net.state_dict(), "step": 3}, run / "ckpt.pt")
    from nrfm.sigma_estimator import ESTIMATORS
    g = ESTIMATORS["cnn"]((1, TILE, TILE), False)
    torch.save({"predictor": {"state": g.state_dict(), "name": "cnn", "shape": (1, TILE, TILE), "uncertainty": False}},
               tmp_path / "labels.pt")
    final_eval_script.final_eval(run, ["final_eval.n_samples=16", "final_eval.steps=[1]", "final_eval.seeds=[42]",
                                       "final_eval.nn_features=raw", f"final_eval.sigma_predictor={tmp_path / 'labels.pt'}",
                                       # fd_openphenom needs 256 px tiles: tests/test_fd.py scores it end to end
                                       "final_eval.metrics=[fid, precision_recall, energy_distance, nn_similarity]"])
    record = json.loads((tmp_path / "test.jsonl").read_text().splitlines()[-1])
    test = hagen.tiles_of(hagen.load()[2]["test"], "clean", cfg, 0.0)
    assert record["reference"]["split"] == "test" and record["reference"]["tiles"] == len(test)
    assert np.isfinite(record["metrics"]["fid"]) and 0 <= record["metrics"]["nn_clean_above"] <= 1
    m = record["metrics"]
    assert all(np.isfinite(m[k]) for k in ("energy_features", "energy_pixels", "precision", "recall"))
    assert m["residual_sigma_median"] > 0 and len(np.load(record["arrays"])["residual_sigma"]) == 16
    index = np.load(record["arrays"])["nn_clean_index"]
    assert len(index) == 16 and index.max() < 8 * len(clean_slices())


def test_the_naive_switch_trains_every_tile_as_clean(data_root):
    robust, naive = build_dataset(config()), build_dataset(config("data.naive=true"))
    assert (robust.sigma > 0).any() and (naive.sigma == 0).all()
    assert torch.equal(naive.pos, robust.pos) and len(naive) == len(robust)
    with pytest.raises(ValueError, match="naive"):
        build_dataset(config("data.naive=true", "data.sigma_hat=labels.pt"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_estimate_sigma_on_hagen_saves_labels_and_a_predictor(data_root, tmp_path):
    """Algorithm 2 on Hagen: the estimator fit on the clean fields labels the noisy tiles, and its predictor is saved."""
    import subprocess
    import sys
    from nrfm.sigma_estimator import load_predictor, residual_sigma
    labels = tmp_path / "labels.pt"
    subprocess.run([sys.executable, "-m", "scripts.estimate_sigma", str(labels), "--config", "configs/hagen.yaml",
                    *SMALL, f"runs_dir={tmp_path}"], check=True)
    saved = torch.load(labels)
    data = build_dataset(config(f"data.sigma_hat={labels}"))
    assert ((data.sigma > 0) == (build_dataset(config()).sigma > 0)).all() and (data.sigma[data.sigma > 0] > 0).all()
    g = load_predictor(labels, "cuda")
    assert residual_sigma(g, torch.zeros(4, 1, TILE, TILE)).shape == (4,) and saved["predictor"]["name"] == "cnn"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_interrupted_hagen_run_resumes_bitwise(data_root, tmp_path, monkeypatch):
    """Hagen's batches come from the CPU RNG (its tiles live off the device): a run interrupted at its first checkpoint
    and resumed ends bitwise where an uninterrupted one does."""
    from nrfm.training import train
    monkeypatch.setitem(FEATURES, "inception", lambda images: (images.flatten(1).float()[:, :6], images.new_ones(len(images), 2).float() / 2))
    extra = ["train.steps=4", "train.eval_every=2", "train.log_every=1", "train.compile=false", "train.deterministic=true",
             "train.batch_size=4", "metric.n_samples=4", "sampler.steps=[1]", "sampler.batch=4"]
    run = lambda name: train(config(f"slug={name}", f"out_root={tmp_path}/{name}", f"runs_dir={tmp_path}", *extra))
    run("whole")
    real_save = torch.save
    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run("resumed")
    monkeypatch.setattr(torch, "save", real_save)
    run("resumed")
    ckpts = {n: torch.load(next((tmp_path / n).rglob("ckpt.pt")), map_location="cpu") for n in ("whole", "resumed")}
    assert ckpts["whole"]["step"] == ckpts["resumed"]["step"] == 4
    for part in ("net", "ema"):
        assert all(torch.equal(ckpts["whole"][part][k], ckpts["resumed"][part][k]) for k in ckpts["whole"][part])
