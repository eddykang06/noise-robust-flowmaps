"""Hagen four-run sweep on Modal (brief 2026-12-09; human: Modal cap $275 for the whole sweep). Containers: 1 x H100 with
4 CPUs and 32 GB (the measured ~$4.6/h size).
`--mode timing`: data_timing.py on configs/hagen.yaml as run 3 trains (8 clean + 72 noisy fields, batch 64): real,
compute-only and data-wait seconds per step, and GPU utilization (sweep step 1). Bound: 30 min, about $2.3.
`--mode compile`: step 2b, train.compile true vs step (equivalence over 50 steps, time over steps 100-400), ~25 min.
`--mode smoke [--run n]`: step 3, the four runs' 1,000-step smokes and the kill-and-resume test (or smoke n alone).
`--mode launch`: runs 2 and 3 (configs/hagen.yaml as is, 100k steps), one H100 each. Each copies every 10k checkpoint to
/vol/out/sweep/run<n>/ckpt-step<k>.pt (all kept) and spawns its scoring on an L4 (pilot_scores.py: EMA and online
weights, FID vs 2,000 clean test tiles at 1 and 2 steps, sample grids). The entrypoint reads Modal's billing for the
sweep (apps nrfm-sweep and nrfm-suites, since 2026-12-09) every 10 min and cancels training at STOP_AT. Run with
`modal run --detach`: if this client dies, training and scoring go on, bounded by the 24 h timeout (2 x 24 h x $4.6/h
plus scoring, about $240 with the $15 spent before launch, under the $275 cap); a timed-out run resumes from its
checkpoint when spawned again.
`--mode sigma`: the sweep's sigma predictor (human "go", 2026-12-09): scripts.estimate_sigma on configs/hagen.yaml as
is (seed 42, fit on the 8 clean fields to its stopping rule) to /vol/out/sweep/sigma/labels.pt, one H100, 60 min timeout
(about $4.6, the $5 cap); prints its metrics (held-out error, error on the noisy tiles) and sigma_hat on the real
noisy tiles against the calibration's sigma.
`--mode hashes`: size and sha256 of every file the archive keeps for runs 2 and 3 (ckpt-step*.pt, scores.jsonl,
train.log, samples-*.png, training.png), computed on the volume; written to sweep-hashes.json for archive_sweep.py.
`--mode denoise`: denoise_eval.py on runs 2 and 3's 100k EMA weights (brief 2026-12-10), one L4, outputs in
/vol/out/sweep/denoise/; prints the table and each output's size and sha256 (for the archive's check).
`--mode final --run n [--predictor <labels.pt on the volume>]`: scripts.eval.final_eval on run n's final checkpoint (the
config's final_eval: 1,024 samples at 1, 2, 4 and 8 steps, seeds 42-44; residual sigma_hat only with a predictor, none for runs 2 and 3: the human cancelled it), one
H100; records go to /vol/out/sweep/run<n>/runs/sweep-<n>.jsonl. Resumable: recorded settings are skipped.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_sweep.py --mode timing"""
import json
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
         .add_local_file(HERE / "data_timing.py", "/opt/sweep/data_timing.py")
         .add_local_file(HERE / "pilot_scores.py", "/opt/sweep/pilot_scores.py")
         .add_local_file(HERE / "denoise_eval.py", "/opt/sweep/denoise_eval.py"))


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


OUT = Path("/vol/out/sweep")
CAP, STOP_AT = 275.0, 265.0


def run_args(run: int) -> list[str]:
    return [f"slug=sweep-{run}", "seed=42", f"out_root={OUT / f'run{run}'}", f"runs_dir={OUT / f'run{run}'}/runs", *RUNS[run]]


def snapshot(out: Path):
    """Copies the run's checkpoint, once settled for 30 s, to <out>/ckpt-step<k>.pt; returns k if it is new."""
    import shutil
    import torch
    for ckpt in out.glob("sweep-*/*/ckpt.pt"):
        if time.time() - ckpt.stat().st_mtime < 30:
            continue
        shutil.copy(ckpt, out / "ckpt-copy.tmp")
        step = int(torch.load(out / "ckpt-copy.tmp", map_location="cpu")["step"])
        if not (out / f"ckpt-step{step}.pt").exists():
            (out / "ckpt-copy.tmp").rename(out / f"ckpt-step{step}.pt")
            return step
    return None


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=24 * 3600, cpu=4, memory=32768)
def train_run(run: int) -> list[str]:
    """scripts.train for the run (in-loop evaluation cut to 64 samples at 1 step), its output in <out>/train.log;
    each new 10k snapshot is scored
    on its own L4. Returns the scoring calls' ids."""
    os.chdir("/repo")
    out = OUT / f"run{run}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")   # this run's output, committed with each snapshot
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml", *run_args(run),
                             "metric.n_samples=64", "sampler.steps=[1]"], stdout=log, stderr=subprocess.STDOUT)
    scorers = []
    while True:
        finished = proc.poll() is not None
        if finished:
            time.sleep(30)   # let the last checkpoint settle
        step = snapshot(out)
        if step is not None:
            vol.commit()
            scorers.append(score.spawn(run, step).object_id)
        if finished:
            break
        time.sleep(60)
    if proc.returncode:
        raise RuntimeError(f"scripts.train exited with {proc.returncode}")
    return scorers


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def score(run: int, step: int):
    import torch
    os.chdir("/repo")
    sys.path.insert(0, "/opt/sweep")
    from pilot_scores import record, score as scored, setup
    vol.reload()
    out = OUT / f"run{run}"
    cfg, ref, images = setup("configs/hagen.yaml", out, run_args(run)[:2] + run_args(run)[4:])
    record(out, {"run": run, **scored(cfg, torch.load(out / f"ckpt-step{step}.pt", map_location="cpu"), ref, images, out, step)})
    vol.commit()


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3 * 3600, cpu=4, memory=32768)
def final(run: int, predictor: str):
    os.chdir("/repo")
    vol.reload()
    run_dir = next((OUT / f"run{run}" / f"sweep-{run}").iterdir())
    subprocess.run([sys.executable, "-m", "scripts.eval.final_eval", str(run_dir),
                    *([f"final_eval.sigma_predictor={predictor}"] if predictor else [])], check=True)
    vol.commit()


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def sigma() -> dict:
    import torch
    from nrfm.config import load
    from nrfm.training import build_dataset
    os.chdir("/repo")
    out = OUT / "sigma"
    args = ["slug=sweep-sigma", "seed=42", f"runs_dir={out}/runs"]
    start = time.time()
    subprocess.run([sys.executable, "-m", "scripts.estimate_sigma", str(out / "labels.pt"), "--config", "configs/hagen.yaml",
                    *args], check=True)
    vol.commit()
    data = build_dataset(load("configs/hagen.yaml", args))
    noisy = data.sigma > 0
    hat, true = torch.load(out / "labels.pt")["sigma_hat"][noisy].double(), data.sigma[noisy].double()
    stats = lambda x: {"mean": round(float(x.mean()), 4), "median": round(float(x.median()), 4)}
    return {"minutes": round((time.time() - start) / 60, 1), "n_noisy": int(noisy.sum()), "sigma_hat": stats(hat),
            "calibration_sigma": stats(true), "ratio_hat_over_calibration": stats(hat / true)}


ARCHIVE = ("ckpt-step*.pt", "scores.jsonl", "train.log", "samples-*.png", "training.png")


@app.function(image=image, volumes={"/vol": vol}, timeout=30 * 60, cpu=2, memory=4096)
def hashes() -> dict:
    import hashlib
    out = {}
    for run in (2, 3):
        for pattern in ARCHIVE:
            for f in sorted((OUT / f"run{run}").glob(pattern)):
                h = hashlib.sha256()
                with open(f, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 24), b""):
                        h.update(block)
                out[f"run{run}/{f.name}"] = {"size": f.stat().st_size, "sha256": h.hexdigest()}
    return out


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def denoise() -> dict:
    import hashlib
    os.chdir("/repo")
    out = OUT / "denoise"
    subprocess.run([sys.executable, "/opt/sweep/denoise_eval.py", str(out), *[str(OUT / f"run{r}" / "ckpt-step100000.pt")
                                                                           for r in (2, 3)]], check=True)
    vol.commit()
    return {f.name: {"size": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            for f in sorted(out.iterdir())}


def spent() -> float:
    """The sweep's Modal spend: posted (complete) UTC days since 2026-12-09 plus today's partial day."""
    total = 0.0
    for args in (["--start", "2026-12-09"], ["--for", "today"]):
        rows = json.loads(subprocess.run([os.path.expanduser("~/.local/bin/modal"), "billing", "report", *args, "--json"],
                                         capture_output=True, text=True).stdout or "[]")
        total += sum(float(r["cost"]) for r in rows if r.get("description") in ("nrfm-sweep", "nrfm-suites"))
    return total


@app.local_entrypoint()
def main(mode: str = "timing", run: int = 0, predictor: str = ""):
    if mode == "timing":
        timing.remote(["train.batch_size=64"])
    if mode == "smoke":   # step 3: the four runs' smokes and the kill-and-resume test, in parallel (--run n: that smoke only)
        calls = [smoke.spawn(run, COMPILE)] if run else [smoke.spawn(r, COMPILE) for r in RUNS] + [resume.spawn(COMPILE)]
        for c in calls:
            try:
                print(json.dumps(c.get()), flush=True)
            except Exception as e:
                print(f"failed: {e!r}", flush=True)
    if mode == "launch":
        runs = {r: train_run.spawn(r) for r in (2, 3)}
        print(f"app {app.app_id}: runs 2 and 3 launched; spent ${spent():.2f} of ${CAP:.0f}", flush=True)
        scorers = []
        while runs:
            time.sleep(600)
            for r, call in list(runs.items()):
                try:
                    scorers += call.get(timeout=0)
                    del runs[r]
                    print(f"run {r} finished", flush=True)
                except (TimeoutError, modal.exception.TimeoutError):
                    pass
                except Exception as e:
                    print(f"run {r} stopped: {e!r}", flush=True)
                    del runs[r]
            cost = spent()
            print(f"{time.strftime('%m-%d %H:%M')} spent ${cost:.2f} of ${CAP:.0f}", flush=True)
            if cost >= STOP_AT:
                print(f"cancelling runs {sorted(runs)} at ${cost:.2f} (stop at ${STOP_AT:.0f})", flush=True)
                for call in runs.values():
                    call.cancel()
                runs = {}
        for i in scorers:
            modal.FunctionCall.from_id(i).get()
    if mode == "sigma":
        print(json.dumps(sigma.remote()), flush=True)
    if mode == "hashes":
        (HERE / "sweep-hashes.json").write_text(json.dumps(hashes.remote(), indent=1, sort_keys=True))
    if mode == "denoise":
        print(json.dumps(denoise.remote()), flush=True)
    if mode == "final":
        final.remote(run, predictor)
    if mode == "compile":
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
