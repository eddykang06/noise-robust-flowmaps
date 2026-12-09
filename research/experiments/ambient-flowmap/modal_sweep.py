"""Hagen four-run sweep on Modal (brief 2026-12-09; human: Modal cap $275 for the whole sweep). Containers: 1 x H100 with
4 CPUs and 32 GB (the measured ~$4.6/h size).
`--mode timing`: data_timing.py on configs/hagen.yaml as run 3 trains (8 clean + 72 noisy fields, batch 64): real,
compute-only and data-wait seconds per step, and GPU utilization (sweep step 1). Bound: 30 min, about $2.3.
`--mode compile`: step 2b, train.compile true vs step (equivalence over 50 steps, time over steps 100-400), ~25 min.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_sweep.py --mode timing"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/sweep-tree"   # claude/hagen-sweep (the timing ran on main fab3050)
HERE = Path(__file__).parent
COMPILE = "true"   # train.compile for the smokes: set from step 2b's measurement
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}

app = modal.App("nrfm-sweep")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "data_timing.py", "/opt/sweep/data_timing.py"))


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def timing(overrides: list[str]):
    os.chdir("/repo")
    subprocess.run([sys.executable, "/opt/sweep/data_timing.py", "configs/hagen.yaml", "slug=timing", *overrides], check=True)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=45 * 60, cpu=4, memory=32768)
def compile_check():
    """Step 2b: train.compile true (the loss) vs step (the whole step) through scripts.train, run 3's data, seed 42.
    Equivalence: 50 steps logged every step, `true` twice (its run-to-run spread) and `step` once. Timing: 400 steps
    logged every 100, one run per mode (seconds per step over steps 100-400)."""
    os.chdir("/repo")
    common = ["seed=42", "metric.n_samples=64", "sampler.steps=[1]", "out_root=/tmp/compile", "runs_dir=/tmp/compile/runs"]
    logs = {}
    for name, extra in [("true-a", ["train.compile=true", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("true-b", ["train.compile=true", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("step-a", ["train.compile=step", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("true-time", ["train.compile=true", "train.steps=400", "train.log_every=100", "train.eval_every=400"]),
                        ("step-time", ["train.compile=step", "train.steps=400", "train.log_every=100", "train.eval_every=400"])]:
        out = subprocess.run([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml", f"slug=compile-{name}",
                              *common, *extra], capture_output=True, text=True)
        logs[name] = [l for l in out.stdout.splitlines() if l.startswith("step ") and " loss " in l]
        print(name, out.returncode, logs[name][-1] if logs[name] else out.stderr[-2000:], flush=True)
    return logs


RUNS = {1: ["data.naive=true"], 2: ["data.keep_noisy=false"], 3: [], 4: []}   # run 4 adds data.sigma_hat (smoke)
SMOKE = ["seed=42", "train.steps=1000", "train.eval_every=500", "train.log_every=50", "metric.n_samples=64",
         "sampler.steps=[1]"]


def train_logged(args, out: Path, kill_at=None, snapshot_at=None):
    """scripts.train with `args`; with kill_at, SIGKILLed as soon as its checkpoint reaches that step; with snapshot_at,
    that step's checkpoint is copied to <out>/ckpt-<step>.pt once training is past it. Returns the logged (step, loss)
    pairs and the 'run ...' line."""
    import shutil
    import torch
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml", *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    losses, header = [], ""
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("run "):
            header = line.strip()
        if line.startswith("step ") and " loss " in line:
            losses.append((int(line.split()[1]), float(line.split(" loss ")[1].split()[0])))
            if snapshot_at and losses[-1][0] > snapshot_at and not (out / f"ckpt-{snapshot_at}.pt").exists():
                ckpt = next(out.rglob("ckpt.pt"))
                shutil.copy(ckpt, out / "ckpt-copy.tmp")
                assert torch.load(out / "ckpt-copy.tmp", map_location="cpu")["step"] == snapshot_at
                (out / "ckpt-copy.tmp").rename(out / f"ckpt-{snapshot_at}.pt")
            if kill_at and losses[-1][0] >= kill_at:
                ckpt = next(out.rglob("ckpt.pt"), None)
                while ckpt is None or torch.load(ckpt, map_location="cpu")["step"] < kill_at:
                    time.sleep(5)
                    ckpt = next(out.rglob("ckpt.pt"), None)
                proc.kill()
                proc.wait()
                return losses, header
    if proc.wait():
        raise RuntimeError(f"scripts.train exited with {proc.returncode}")
    return losses, header


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def smoke(run: int, compile: str):
    """One run's 1,000-step smoke: finite and falling loss, finite weights and Adam moments that changed from step
    500 to 1,000, the tile counts and the clean fields."""
    import math
    import torch
    from nrfm.config import load
    from nrfm.datasets import hagen
    os.chdir("/repo")
    out = Path(f"/tmp/smoke{run}")
    extra = list(RUNS[run])
    if run == 4:   # a briefly trained sigma predictor on the clean fields
        subprocess.run([sys.executable, "-m", "scripts.estimate_sigma", str(out / "labels.pt"), "--config",
                        "configs/hagen.yaml", f"slug=smoke-{run}-sigma", "seed=42", "sigma_estimator.max_steps=2000", "sigma_estimator.min_steps=0",
                        "sigma_estimator.eval_every=500", "sigma_estimator.patience=2", f"runs_dir={out}/runs"], check=True)
        extra.append(f"data.sigma_hat={out / 'labels.pt'}")
    args = [f"slug=smoke-{run}", *SMOKE, f"train.compile={compile}", f"out_root={out}", f"runs_dir={out}/runs", *extra]
    losses, header = train_logged(args, out, snapshot_at=500)
    first = torch.load(out / "ckpt-500.pt", map_location="cpu")
    last = torch.load(next(out.rglob("ckpt.pt")), map_location="cpu")
    finite = all(torch.isfinite(v).all() for k in ("net", "ema") for v in last[k].values())
    moments = all(torch.isfinite(t).all() for st in last["opt"]["state"].values() for t in st.values() if torch.is_tensor(t))
    changed = any(not torch.equal(first["net"][k], last["net"][k]) for k in last["net"])
    cfg = load("configs/hagen.yaml", args)
    values = [l for _, l in losses]
    return {"run": run, "header": header, "steps": losses[-1][0], "loss_finite": all(map(math.isfinite, values)),
            "loss_mean_first_quarter": round(sum(values[:5]) / 5, 4), "loss_mean_last_quarter": round(sum(values[-5:]) / 5, 4),
            "weights_finite": finite, "adam_moments_finite": moments, "weights_changed_500_to_1000": changed,
            "clean_fields": hagen.clean_fields(hagen.load()[2], cfg)}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=75 * 60, cpu=4, memory=32768)
def resume(compile: str):
    """Kill-and-resume: run 3 straight to 1,000 steps vs killed right after its step-500 checkpoint and resumed;
    deterministic algorithms, so the two must agree bitwise (net, EMA, optimizer)."""
    import torch
    os.chdir("/repo")
    common = ["seed=42", "train.steps=1000", "train.eval_every=500", "train.log_every=50", "metric.n_samples=64",
              "sampler.steps=[1]", f"train.compile={compile}", "train.deterministic=true"]
    states = {}
    for name, kill in (("straight", None), ("killed", 500)):
        out = Path(f"/tmp/resume-{name}")
        args = [f"slug=resume-{name}", *common, f"out_root={out}", f"runs_dir={out}/runs"]
        train_logged(args, out, kill_at=kill)
        if kill:
            train_logged(args, out)   # resumes from the step-500 checkpoint
        states[name] = torch.load(next(out.rglob("ckpt.pt")), map_location="cpu")
    a, b = states["straight"], states["killed"]
    diff = {part: max(float((a[part][k].float() - b[part][k].float()).abs().max()) for k in a[part]) for part in ("net", "ema")}
    opt_equal = all(torch.equal(x, y) for sa, sb in zip(a["opt"]["state"].values(), b["opt"]["state"].values())
                    for x, y in zip(sa.values(), sb.values()) if torch.is_tensor(x))
    return {"steps": (a["step"], b["step"]), "max_abs_diff": diff, "optimizer_equal": opt_equal,
            "bitwise": all(v == 0 for v in diff.values()) and opt_equal}


@app.local_entrypoint()
def main(mode: str = "timing", run: int = 0):
    if mode == "timing":
        timing.remote(["train.batch_size=64"])
    if mode == "smoke":   # step 3: the four runs' smokes and the kill-and-resume test, in parallel (--run n: that smoke only)
        import json
        calls = [smoke.spawn(run, COMPILE)] if run else [smoke.spawn(r, COMPILE) for r in RUNS] + [resume.spawn(COMPILE)]
        for c in calls:
            try:
                print(json.dumps(c.get()), flush=True)
            except Exception as e:
                print(f"failed: {e!r}", flush=True)
    if mode == "compile":
        import json
        logs = compile_check.remote()
        loss = lambda name: [float(l.split(" loss ")[1].split()[0]) for l in logs[name]]
        secs = lambda name: {int(l.split()[1]): float(l.split()[2].rstrip("s")) for l in logs[name]}
        a, b, c = loss("true-a"), loss("true-b"), loss("step-a")
        spread = max(abs(x - y) / abs(x) for x, y in zip(a, b))
        diff = max(abs(x - y) / abs(x) for x, y in zip(a, c))
        rate = lambda name: (secs(name)[400] - secs(name)[100]) / 300
        print(json.dumps({"loss_rel_spread_true_vs_true": spread, "loss_rel_diff_true_vs_step": diff,
                          "s_per_step_true": round(rate("true-time"), 4), "s_per_step_step": round(rate("step-time"), 4),
                          "steps_compared": len(a)}), flush=True)
