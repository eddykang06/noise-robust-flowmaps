"""The training loop, shared by every objective and dataset (src/nrfm/datasets/).

A run lives in `<out_root>/<slug>/<run_id>/` (resolved config, checkpoint and
`true-vs-generated.png` after the last step). At each evaluation milestone the EMA
network is sampled, scored against fresh clean samples (src/nrfm/metrics.py), checkpointed,
and one record is appended to `<runs_dir>/<slug>.jsonl`. Rerunning the same config
resumes from the checkpoint. Relative paths are taken from the repository root.

Launched by torchrun on several GPUs (WORLD_SIZE > 1), training is data-parallel: `train.batch_size`
is the global batch, split evenly over the ranks; each rank draws its own minibatches and objective
noise (seed + rank), and the gradients are averaged over the ranks before every update, so every rank
holds the same weights. Rank 0 evaluates, checkpoints and writes the records. On one GPU nothing
changes. A run resumes only with the world size it was checkpointed with.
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

import torch
import torch.distributed as dist
import yaml

from nrfm.config import REPO, Config, kwargs
from nrfm.corrupt import corrupt
from nrfm.data import DEVICE, Batch, batches
from nrfm.datasets import DATASETS, root, sha256
from nrfm.metrics import METRICS
from nrfm.models import build
from nrfm.objectives import OBJECTIVES
from nrfm.sampling import SAMPLERS
from nrfm.sigma_estimator import fingerprint

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "tf32": torch.float32}  # tf32: fp32 with TF32 matmuls


def build_dataset(cfg: Config) -> Batch:
    """The fixed training set: the dataset's observed data, corrupted for every dataset by the
    `corruption` section (src/nrfm/corrupt.py); depends only on the data, corruption and seed (off-device
    datasets cache the corrupted x under the labels' fingerprint: a plug-in run reuses it). With
    `data.sigma_hat` (a labels file from scripts/estimate_sigma.py), noisy points take their
    estimated sigma in place of the true one; clean points keep 0. With `data.naive`, every point gets sigma 0 (noisy
    ones trained as if clean; all are kept). A stored corruption gets a
    `manifest.json` recording how it was built (`write_manifest`)."""
    if cfg.data.get("naive") and cfg.data.get("sigma_hat"):
        raise ValueError("data.naive sets every sigma to 0: it does not take data.sigma_hat")
    gen = torch.Generator().manual_seed(cfg.seed)
    dataset = DATASETS[cfg.data["name"]]
    cache = None if dataset.ON_DEVICE else root() / cfg.data["name"] / "observed" / fingerprint(cfg)[:12]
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
    return data if cfg.data["keep_noisy"] else data[data.sigma == 0]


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
              "data": {k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "keep_noisy")},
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
            out[m] = torch.rot90(v[m].flip(-1) if s >= 4 else v[m], s % 4, (-2, -1))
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


@torch.no_grad()
def average_gradients(net, world: int):
    """Averages the gradients over the ranks in one flat all-reduce."""
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat)
    flat /= world
    for g, part in zip(grads, flat.split([g.numel() for g in grads])):
        g.copy_(part.view_as(g))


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
    if cfg.train["batch_size"] % world:
        raise ValueError(f"train.batch_size {cfg.train['batch_size']} does not split over {world} ranks")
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
    if cfg.train.get("compile") is True:  # the loss only; "step" compiles the whole step (train_step), as py-meanflow
        loss_fn = torch.compile(loss_fn)
    if cfg.train["precision"] == "tf32":  # TF32 matmuls and convolutions; src/nrfm/data.py turns them off by default
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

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
            torch.set_rng_state(state["cpu_rngs"][rank] if "cpu_rngs" in state else state["cpu_rng"])
        if rank == 0:
            print(f"resumed {run_dir} at step {step}")

    if rank == 0:
        print(f"run {run_dir}: {len(data)} training samples, {int((data.sigma > 0).sum())} noisy, "
              f"{world} rank(s) of {cfg.train['batch_size'] // world}", flush=True)
    stream, start = batches(data, cfg.train["batch_size"] // world), time.time() - elapsed
    def train_step(batch):
        """Symmetry, loss and gradients of one minibatch (compiled whole with train.compile: step)."""
        if cfg.train.get("dihedral"):
            batch = dihedral(batch)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss, logs = loss_fn(net, batch)
        loss.backward()
        return loss, logs
    if cfg.train.get("compile") == "step":
        train_step = torch.compile(train_step)
    while step < cfg.train["steps"]:
        batch = next(stream).to(device).resample()
        opt.zero_grad(set_to_none=True)
        loss, logs = train_step(batch)
        if world > 1:
            average_gradients(net, world)
        opt.step()
        sched.step()
        update_ema(ema, net, cfg.train["ema"])
        step += 1

        if step % cfg.train["log_every"] == 0 and rank == 0:
            print(f"step {step} {time.time() - start:.0f}s loss {loss.item():.4f} "
                  + " ".join(f"{k} {v.item():.4f}" for k, v in logs.items()), flush=True)
        if (step % cfg.train["eval_every"] == 0 or step == cfg.train["steps"]) and world > 1:
            rngs = [torch.empty(0)] * world  # every rank's RNG states, for a bitwise resume
            dist.all_gather_object(rngs, (torch.cuda.get_rng_state(), torch.get_rng_state()))
        if (step % cfg.train["eval_every"] == 0 or step == cfg.train["steps"]) and rank == 0:
            generated = samples(ema, cfg, ref)
            metrics = METRICS[cfg.metric["name"]](cfg, generated, ref)
            elapsed = time.time() - start
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "elapsed": elapsed,
                        "rng": torch.cuda.get_rng_state(), "cpu_rng": torch.get_rng_state(),
                        **({"world": world, "rngs": [r[0] for r in rngs], "cpu_rngs": [r[1] for r in rngs]}
                           if world > 1 else {})}, ckpt)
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
