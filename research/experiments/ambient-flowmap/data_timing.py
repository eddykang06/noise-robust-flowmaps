"""Is data loading a bottleneck in Hagen training? (brief 2026-12-09, sweep step 1.) The training step of
nrfm.training.train, replicated (net, optimizer and scheduler, compiled loss, EMA update, dihedral, determinism as the
config says), timed after WARMUP steps over STEPS steps each:
(i) real: batches from the training stream (`next(stream).to(device)`) as train() draws them;
(ii) compute-only: one fixed batch already on the GPU, reused;
(iii) data wait: host time per step inside `next(stream).to(device)` during (i);
plus mean GPU utilization during (i) and (ii) (nvidia-smi every second) and peak GPU memory (allocated, reserved). Loading is a bottleneck if (i) exceeds (ii)
by more than 5%. Prints one JSON line.
    python data_timing.py <config> [override ...]"""
import json
import subprocess
import sys
import threading
import time
from functools import partial

import torch

from nrfm.config import kwargs, load
from nrfm.data import batches
from nrfm.models import build
from nrfm.objectives import OBJECTIVES
from nrfm.training import DTYPES, build_dataset, build_optimizer, dihedral, update_ema

WARMUP, STEPS = 100, 200


def utilization(stop, samples):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        samples.append(int(out[0]) if out else 0)
        stop.wait(1)


def main(config: str, overrides: list[str]):
    cfg = load(config, overrides)
    if cfg.train.get("deterministic", True):
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
    if cfg.train["precision"] == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    net = build(cfg.model).cuda()
    ema = build(cfg.model).cuda().requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    opt, sched = build_optimizer(net, cfg.train)
    loss_fn = partial(OBJECTIVES[cfg.objective["name"]], **kwargs(cfg.objective))
    if cfg.train.get("compile"):
        loss_fn = torch.compile(loss_fn)
    dtype = DTYPES[cfg.train["precision"]]
    stream = batches(data, cfg.train["batch_size"])

    def step(batch):
        if cfg.train.get("dihedral"):
            batch = dihedral(batch)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss, _ = loss_fn(net, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        update_ema(ema, net, cfg.train["ema"])

    def draw():
        return next(stream).to("cuda").resample()

    for _ in range(WARMUP):   # compilation and allocator warm-up
        step(draw())
    torch.cuda.synchronize()

    def timed(get, wait):
        stop, util = threading.Event(), []
        threading.Thread(target=utilization, args=(stop, util), daemon=True).start()
        start = time.perf_counter()
        for _ in range(STEPS):
            t = time.perf_counter()
            batch = get()
            wait.append(time.perf_counter() - t)
            step(batch)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / STEPS
        stop.set()
        return elapsed, sum(util) / max(len(util), 1)

    real_wait, fixed_wait = [], []
    real, real_util = timed(draw, real_wait)
    fixed = draw()
    compute, compute_util = timed(lambda: fixed, fixed_wait)
    print(json.dumps({"real_s_per_step": round(real, 4), "compute_only_s_per_step": round(compute, 4),
                      "real_over_compute": round(real / compute, 3), "data_wait_s_per_step": round(sum(real_wait) / STEPS, 4),
                      "gpu_util_real": round(real_util, 1), "gpu_util_compute": round(compute_util, 1),
                      "batch": cfg.train["batch_size"], "tiles": len(data), "steps": STEPS,
                      "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                      "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
