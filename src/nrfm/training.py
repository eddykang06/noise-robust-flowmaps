"""The training loop, shared by every objective and dataset (src/nrfm/datasets/).

A run lives in `<out_root>/<slug>/<run_id>/` (resolved config, checkpoint and
`true-vs-generated.png` after the last step). At each evaluation milestone the EMA
network is sampled, scored against fresh clean samples (src/nrfm/metrics.py), checkpointed,
and one record is appended to `<runs_dir>/<slug>.jsonl`. Rerunning the same config
resumes from the checkpoint. Relative paths are taken from the repository root.

Launched by torchrun on several GPUs (WORLD_SIZE > 1), training is data-parallel: `train.batch_size`
is the global batch, split over the ranks as evenly as it goes (the first `batch_size % WORLD_SIZE`
ranks take one sample more); each rank draws its own minibatches and objective noise (seed + rank),
and the gradients are averaged over the ranks before every update, each rank's weighted by its share
of the global batch (so the update is the global batch's mean gradient whatever the split), so every
rank holds the same weights. Rank 0 evaluates, checkpoints and writes the records. On one GPU nothing
changes. A run resumes only with the world size it was checkpointed with.

`train.sampling` picks the minibatch stream (src/nrfm/data.py): `uniform` (the default when absent) draws
images uniformly and the objective draws the times and masks noisy samples below their level;
`time_first` draws each slot's times first, with the objective's own time sampler, then an image
admissible at them, walking a shuffled pass over the dataset as Ambient Omni's sampler does, so no
sample is masked; `rejection` draws images and times as `uniform` does but redraws a slot whose image
is not admissible at its t instead of masking it, so the batch is full and the pairs follow the law
of the ones `uniform` keeps. A sampler's state is checkpointed with the RNG states of every rank.

`data.phantom_noisy` (default false) is the time-matched clean control of a `time_first` or `rejection` run:
the training set's levels are computed without its noise (src/nrfm/corrupt.py `levels`), the sampler runs on them
exactly as in that run (same thresholds, same seed: the same (image, t, r) stream and accept decisions), and
every slot whose image is noisy trains a uniformly random clean image at the slot's t and r instead
(src/nrfm/data.py `PhantomNoisy`). The minibatches hold clean images only (sigma 0: no noise added, no noise-robust
correction, the clean augmentation); no noisy pixel is loaded.
"""

import copy
import datetime
import json
import os
import subprocess
import time
import uuid
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from nrfm.config import REPO, Config, kwargs
from nrfm.corrupt import corrupt, levels
from nrfm.data import DEVICE, Batch, PhantomNoisy, RejectionSampler, TimeFirstSampler, batches, timed_batches
from nrfm.datasets import DATASETS, root, sha256
from nrfm.metrics import METRICS
from nrfm.models import build
from nrfm.objectives import OBJECTIVES, TIME_SAMPLERS
from nrfm.path import time_threshold
from nrfm.sampling import SAMPLERS
from nrfm.sigma_estimator import fingerprint

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "tf32": torch.float32}  # tf32: fp32 with TF32 matmuls
SAMPLERS_BY_MODE = {"time_first": TimeFirstSampler, "rejection": RejectionSampler}  # `train.sampling` values with a sampler


def build_dataset(cfg: Config) -> Batch:
    """The fixed training set: the dataset's observed data, corrupted for every dataset by the
    `corruption` section (src/nrfm/corrupt.py); depends only on the data, corruption and seed (off-device
    datasets cache the corrupted x under the labels' fingerprint: a plug-in run reuses it). With
    `data.sigma_hat` (a labels file from scripts/estimate_sigma.py), noisy points take their
    estimated sigma in place of the true one; clean points keep 0. With `data.naive`, every point gets sigma 0 (noisy
    ones trained as if clean; all are kept). With `data.as_clean` (default false), the noisy points' level is dropped
    after `keep_noisy`: they train as clean (sigma 0), flagged non-Gaussian so they keep the corrupted samples'
    augmentation (the naive baseline, as a blurred image at level 0). With `data.phantom_noisy` (default false;
    the time-matched clean control, see the module docstring) the corruption assigns its levels and flags but
    adds no noise: x stays the clean originals and the stored set, if any, is not opened (its stored levels are
    checked against the computed ones), and `stream` lets training reach the clean rows only. A stored
    corruption gets a `manifest.json` recording how it was built (`write_manifest`)."""
    if cfg.data.get("naive") and cfg.data.get("sigma_hat"):
        raise ValueError("data.naive sets every sigma to 0: it does not take data.sigma_hat")
    gen = torch.Generator().manual_seed(cfg.seed)
    dataset = DATASETS[cfg.data["name"]]
    cache = None if dataset.ON_DEVICE else root() / cfg.data["name"] / "observed" / fingerprint(cfg)[:12]
    if cfg.data.get("phantom_noisy", False):
        if not cfg.data["keep_noisy"] or cfg.data.get("as_clean", False) or cfg.data.get("naive", False):
            raise ValueError("data.phantom_noisy keeps the noisy images' levels for the sampler: not with "
                             "keep_noisy false, as_clean or naive")
        data = levels(dataset.build(cfg, gen), cfg.corruption, gen)  # no noise drawn or added; x.npy never opened
        if cache is not None and (cache / "sigma.npy").exists():  # the noisy run's stored set: the same levels
            stored = torch.from_numpy(np.load(cache / "sigma.npy"))
            if not torch.equal(stored, data.sigma):
                raise ValueError(f"{cache}/sigma.npy differs from the levels computed for data.phantom_noisy")
    else:
        data = corrupt(dataset.build(cfg, gen), cfg.corruption, gen, cache, dataset.PIXELS)
        if cache is not None and (cache / "sigma.npy").exists():
            write_manifest(cfg, cache, data)
    if cfg.data.get("sigma_hat"):
        labels = torch.load(cfg.data["sigma_hat"])
        sigma_hat = labels["sigma_hat"]
        if (labels.get("fingerprint") != fingerprint(cfg) or len(sigma_hat) != len(data)
                or not torch.equal(sigma_hat > 0, data.sigma > 0)):
            raise ValueError(f"{cfg.data['sigma_hat']} does not label this training set: estimate "
                             "sigma with this config's data, corruption and seed")
        data = replace(data, sigma=sigma_hat.to(data.sigma))
    if cfg.data.get("naive"):   # noisy samples trained as if clean (sigma 0): the naive baseline
        return replace(data, sigma=torch.zeros_like(data.sigma))
    if not cfg.data["keep_noisy"]:
        data = data[data.sigma == 0]
    if cfg.data.get("as_clean", False):
        noisy = data.sigma > 0
        flagged = data.nongaussian if data.nongaussian is not None else torch.zeros_like(noisy)
        data = replace(data, sigma=torch.zeros_like(data.sigma), nongaussian=flagged | noisy)
    return data


def write_manifest(cfg: Config, cache: Path, data: Batch):
    """<cache>/manifest.json: the seed, data and corruption sections, the checksums of the files the
    corruption reads (its split and levels files, under the data root) and the stored set's counts.
    Written once; a later build whose files no longer match it is refused, as the stored data would be stale."""
    paths = [cfg.corruption.get("split"), *(op.get("levels") for op in cfg.corruption["ops"])]
    files = {p: sha256(root() / p) for p in paths if p}
    path = cache / "manifest.json"
    if path.exists():
        if json.loads(path.read_text())["files"] != files:
            raise ValueError(f"{cache} was built from other versions of {sorted(files)}: delete it to rebuild")
        return
    noisy = data.sigma > 0
    record = {"fingerprint": fingerprint(cfg), "seed": cfg.seed, "corruption": cfg.corruption, "files": files,
              "data": {k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "keep_noisy", "as_clean", "phantom_noisy")},
              "n": len(data), "n_sigma_positive": int(noisy.sum()),
              "n_nongaussian": int(data.nongaussian.sum()) if data.nongaussian is not None else 0,
              "sigma_mean_positive": data.sigma[noisy].mean().item() if noisy.any() else 0.0,
              "shape": list(data.x.shape), "dtype": str(data.x.dtype), **git_state(),
              "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tmp = path.with_name(f"manifest.{uuid.uuid4().hex}.tmp")  # concurrent builds each rename a whole file into place
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def reference(cfg: Config) -> Batch:
    """Fresh clean samples, disjoint in randomness from the training set."""
    gen = torch.Generator().manual_seed(10_000 + cfg.seed)
    return DATASETS[cfg.data["name"]].reference(cfg, cfg.metric["n_samples"], gen)


@torch.no_grad()
def samples(net, cfg: Config, ref: Batch) -> dict:
    """Samples for every sampler step count, from the same seeded noise and without
    touching the training RNG. Class-conditional runs (`objective.guidance`) sample the
    reference's labels. A list of guidance scales `sampler.omega` samples each one, keyed
    "<steps>_w<omega>"; a single scale keys by step count alone."""
    gen = torch.Generator(ref.x.device).manual_seed(cfg.seed)
    eps = torch.randn(ref.x.shape, generator=gen, device=ref.x.device)
    y = ref.cond if cfg.objective["guidance"] else None
    omega = cfg.sampler["omega"]
    if isinstance(omega, list):
        return {f"{steps}_w{w:g}": draw(net, cfg, eps, steps, y, w)
                for steps in cfg.sampler["steps"] for w in omega}
    return {steps: draw(net, cfg, eps, steps, y, omega) for steps in cfg.sampler["steps"]}


def evaluate(net, cfg: Config, ref: Batch) -> dict:
    """Scores the samples of every sampler step count against the reference."""
    return METRICS[cfg.metric["name"]](cfg, samples(net, cfg, ref), ref)


def draw(net, cfg: Config, eps, steps: int, y, omega: float):
    """Samples from `eps` with the configured sampler at guidance scale `omega`, `y` the
    labels or None for the null class, `sampler.batch` noise vectors at a time if set."""
    options = {k: v for k, v in kwargs(cfg.sampler).items() if k not in ("steps", "batch", "omega")}
    size = cfg.sampler.get("batch") or len(eps)
    ys = [None] * len(eps.split(size)) if y is None else y.split(size)
    return torch.cat([SAMPLERS[cfg.sampler["name"]](net, e, steps, c, omega=omega, **options)
                      for e, c in zip(eps.split(size), ys)])


def symmetry(x: torch.Tensor, k: int) -> torch.Tensor:
    """The k-th of the 8 symmetries of the square on images [..., H, W] (k < 4: rotations; k >= 4: after a flip)."""
    return torch.rot90(x.flip(-1) if k >= 4 else x, k % 4, (-2, -1))


def dihedral(batch: Batch) -> Batch:
    """Each sample under a uniformly drawn one of the 8 symmetries of the square (`train.dihedral`), applied alike to
    every field shaped like its pixels (x, and e.g. a per-pixel mask: trailing dims H, W); per-sample fields are kept.
    A pixel permutation, so i.i.d. noise stays i.i.d. with the same sigma."""
    h, w = batch.x.shape[-2:]
    if h != w:
        raise ValueError(f"train.dihedral needs square images, got {(h, w)}")
    k = torch.randint(8, (len(batch.x),), device=batch.x.device)

    def apply(v: torch.Tensor) -> torch.Tensor:
        if v.ndim < 3 or v.shape[-2:] != (h, w):
            if v.ndim >= 3 and v.shape[-1] == h:
                raise ValueError(f"train.dihedral: a field of shape {tuple(v.shape)} is only partly per-pixel")
            return v
        out = torch.empty_like(v)
        for s in range(8):
            m = k == s
            out[m] = symmetry(v[m], s)
        return out

    return batch.map(apply)


def build_optimizer(net, train: dict):
    """Adam with the official iMF `warmup_const` schedule: linear from 0 over
    `warmup_steps` (the first update has lr 0, as in optax), then constant."""
    opt = torch.optim.Adam(net.parameters(), lr=train["lr"], betas=(0.9, train["adam_b2"]))
    warmup = train["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / warmup) if warmup else 1.0)
    return opt, sched


@torch.no_grad()
def update_ema(ema, net, decay: float):
    """The official update: ema = decay * ema + (1 - decay) * params."""
    for e, p in zip(ema.parameters(), net.parameters()):
        e.lerp_(p, 1 - decay)


def git_state() -> dict:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "scripts", "configs"],
                           cwd=REPO, capture_output=True, text=True)
    return {"git": sha.stdout.strip(), "dirty": bool(dirty.stdout.strip())}


def distributed() -> tuple[int, int]:
    """(rank, world size), joining the process group when torchrun launched several ranks."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return 0, 1
    if not dist.is_initialized():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(hours=3))  # rank 0 evaluates alone
    return dist.get_rank(), world


def rank_batch(batch_size: int, world: int, rank: int) -> int:
    """This rank's share of the global batch: batch_size // world, plus one for the first batch_size % world ranks."""
    return batch_size // world + (rank < batch_size % world)


@torch.no_grad()
def average_gradients(net, share: float):
    """Averages the gradients over the ranks in one flat all-reduce, this rank's weighted by `share`
    (its fraction of the global batch; the shares sum to 1)."""
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    flat = torch.cat([g.flatten() for g in grads])
    flat *= share
    dist.all_reduce(flat)
    for g, part in zip(grads, flat.split([g.numel() for g in grads])):
        g.copy_(part.view_as(g))


def stream(cfg: Config, data: Batch, batch_size: int, rank: int):
    """This rank's minibatch stream and, under `train.sampling: time_first` or `rejection`, the sampler
    behind it (None under uniform sampling): its state goes into the checkpoint. With `data.phantom_noisy`
    the sampler is built on `data`'s levels as it would be and wrapped in `PhantomNoisy`, and the stream
    indexes the clean rows of `data` alone: no noisy row can reach a minibatch."""
    mode = cfg.train.get("sampling", "uniform")
    phantom = cfg.data.get("phantom_noisy", False)
    if mode == "uniform":
        if phantom:
            raise ValueError("data.phantom_noisy needs train.sampling time_first or rejection: under uniform sampling the "
                             "objective draws the times after the forward pass and masks by the image's level")
        return batches(data, batch_size), None
    if mode not in SAMPLERS_BY_MODE:
        raise ValueError(f"train.sampling is uniform, time_first or rejection, not {mode!r}")
    if cfg.objective["name"] not in TIME_SAMPLERS:
        raise ValueError(f"train.sampling {mode} needs an objective with a time sampler "
                         f"({', '.join(sorted(TIME_SAMPLERS))}), not {cfg.objective['name']}")
    times = partial(TIME_SAMPLERS[cfg.objective["name"]], **kwargs(cfg.objective))
    sampler = SAMPLERS_BY_MODE[mode](time_threshold(data.sigma, cfg.objective["t_margin"]), batch_size, times, cfg.seed + rank)
    if phantom:
        noisy = data.sigma > 0
        sampler, data = PhantomNoisy(sampler, noisy, cfg.seed + rank), data[~noisy]
        assert (data.sigma == 0).all() and not (data.nongaussian.any() if data.nongaussian is not None else False), \
            "the phantom stream must hold clean images only"
    return timed_batches(data, sampler), sampler


def train(cfg: Config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    rank, world = distributed()
    device = f"cuda:{torch.cuda.current_device()}" if world > 1 else "cuda"
    if cfg.train.get("deterministic", True):
        torch.use_deterministic_algorithms(True)
    else:  # as py-meanflow: cuDNN picks the fastest (non-deterministic) algorithms; runs are not bitwise reproducible
        torch.backends.cudnn.benchmark = True
    run_dir = REPO / cfg.out_root / cfg.slug / cfg.run_id
    runs_file = REPO / cfg.runs_dir / f"{cfg.slug}.jsonl"
    per_rank = rank_batch(cfg.train["batch_size"], world, rank)
    if per_rank == 0:
        raise ValueError(f"train.batch_size {cfg.train['batch_size']} is less than the {world} ranks")
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        runs_file.parent.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    torch.manual_seed(cfg.seed + rank)

    dataset = DATASETS[cfg.data["name"]]
    if world > 1:  # rank 0 builds and stores the corrupted set first; the others read the store
        if rank == 0:
            build_dataset(cfg)
        dist.barrier()
    data, ref = build_dataset(cfg), reference(cfg).to(device)
    data = data.to(device) if dataset.ON_DEVICE else data
    net = build(cfg.model).to(device)
    if world > 1:  # every rank starts from rank 0's initialization
        for t in net.state_dict().values():
            dist.broadcast(t, 0)
    ema = copy.deepcopy(net).requires_grad_(False).eval()  # starts at the initial weights; eval: no dropout
    opt, sched = build_optimizer(net, cfg.train)
    loss_fn = partial(OBJECTIVES[cfg.objective["name"]], **kwargs(cfg.objective))
    dtype = DTYPES[cfg.train["precision"]]
    if cfg.train.get("compile"):  # as py-meanflow, which compiles its train step
        loss_fn = torch.compile(loss_fn)
    if cfg.train["precision"] == "tf32":  # TF32 matmuls and convolutions; src/nrfm/data.py turns them off by default
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    minibatches, sampler = stream(cfg, data, per_rank, rank)
    step, elapsed = 0, 0.0
    ckpt = run_dir / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        if state.get("world", 1) != world:
            raise ValueError(f"{ckpt} was trained on {state.get('world', 1)} ranks, not {world}")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step, elapsed = state["step"], state["elapsed"]
        torch.cuda.set_rng_state((state["rngs"][rank] if "rngs" in state else state["rng"]).cpu())
        if "cpu_rngs" in state or "cpu_rng" in state:   # the CPU RNG draws an off-device dataset's batches
            torch.set_rng_state((state["cpu_rngs"][rank] if "cpu_rngs" in state else state["cpu_rng"]).cpu())
        if sampler is not None:
            if "samplers" not in state:
                raise ValueError(f"{ckpt} holds no sampler state: it was trained with uniform sampling")
            sampler.load_state_dict(state["samplers"][rank])
        if rank == 0:
            print(f"resumed {run_dir} at step {step}")

    if rank == 0:
        print(f"run {run_dir}: {len(data)} training samples, {int((data.sigma > 0).sum())} noisy"
              + (" (phantom: their slots train random clean images, no noisy pixel loaded)" if cfg.data.get("phantom_noisy") else "")
              + f", {cfg.train.get('sampling', 'uniform')} sampling, "
              f"{world} rank(s) of {sorted({rank_batch(cfg.train['batch_size'], world, r) for r in range(world)}, reverse=True)}",
              flush=True)
    start = time.time() - elapsed
    while step < cfg.train["steps"]:
        batch = next(minibatches).to(device).resample()
        if cfg.train.get("dihedral"):
            batch = dihedral(batch)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss, logs = loss_fn(net, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            average_gradients(net, per_rank / cfg.train["batch_size"])
        opt.step()
        sched.step()
        update_ema(ema, net, cfg.train["ema"])
        step += 1

        if step % cfg.train["log_every"] == 0 and rank == 0:
            print(f"step {step} {time.time() - start:.0f}s loss {loss.item():.4f} "
                  + " ".join(f"{k} {v.item():.4f}" for k, v in logs.items()), flush=True)
        if (step % cfg.train["eval_every"] == 0 or step == cfg.train["steps"]) and world > 1:
            states = [None] * world  # every rank's RNG and sampler states, for a bitwise resume
            dist.all_gather_object(states, (torch.cuda.get_rng_state(), torch.get_rng_state(),
                                            sampler.state_dict() if sampler is not None else None))
        if (step % cfg.train["eval_every"] == 0 or step == cfg.train["steps"]) and rank == 0:
            generated = samples(ema, cfg, ref)
            metrics = METRICS[cfg.metric["name"]](cfg, generated, ref)
            elapsed = time.time() - start
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "elapsed": elapsed,
                        "rng": torch.cuda.get_rng_state(), "cpu_rng": torch.get_rng_state(),
                        **({"world": world, "rngs": [s[0] for s in states], "cpu_rngs": [s[1] for s in states]}
                           if world > 1 else {}),
                        **({"samplers": [s[2] for s in states] if world > 1 else [sampler.state_dict()]}
                           if sampler is not None else {})}, ckpt)
            record = {"run_id": cfg.run_id, "slug": cfg.slug, **git_state(),
                      "job": os.environ.get("SLURM_JOB_ID"), "seed": cfg.seed, "step": step, "world": world,
                      "wall_clock_s": round(elapsed, 1), "metrics": metrics, "config": asdict(cfg)}
            with open(runs_file, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"step {step} " + " ".join(f"{k} {v:.5f}" for k, v in metrics.items()), flush=True)
            if step == cfg.train["steps"]:
                dataset.figure(cfg, data, ref, generated, run_dir / "true-vs-generated.png")
        if (step % cfg.train["eval_every"] == 0 or step == cfg.train["steps"]) and world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


def load_run(run_dir: Path) -> tuple[Config, torch.nn.Module, int]:
    """A finished or in-progress run's config, EMA network and checkpoint step."""
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    if "ops" not in cfg.corruption:
        raise ValueError(f"{run_dir}: config predates the corruption pipeline (#11): re-create the run dir")
    ema = build(cfg.model)
    ckpt = torch.load(run_dir / "ckpt.pt", map_location="cpu")
    ema.load_state_dict(ckpt["ema"])
    return cfg, ema.to(DEVICE).eval(), ckpt["step"]
