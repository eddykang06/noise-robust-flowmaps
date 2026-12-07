"""Why pixel samples are patch grids (brief, 2026-12-07; human: Modal 1 x H100 for these tests, cap $10 total; the O2
GPU queue starts days out). Tree: a standalone clone of claude/x-prediction (TREE, with .git). Volume nrfm-w2s-pilot
holds the Hagen arrays, the weights and the pilot's arm-B 20k checkpoint; the MNIST run and the official iMF-B/2
weights are uploaded to it once.
`--mode t1`: token_mixing.py on CPU (Hagen, MNIST, ImageNet latents; init and trained).
`--mode t2 --patches 16,8 [--extra "<overrides>" --tag <suffix> --tests "<files>"]`: hagen_overfit.py on 2 x 2-averaged 256 tiles (data.average=2), x-prediction, one patch size
per H100 call, 8 fixed tiles, 3000 steps, batch 8; 1- and 8-step samples next to the tiles.
`--mode t3`: overfit.py on online weights: MNIST x-pred and u-pred (patch 4, unconditional), and the Hagen tiles at
patch 16 with plain flow matching (objective.data_proportion=1) sampled by a 50-step Euler ODE; 8 samples, 3k steps.
`--mode t4`: mnist_timescale.py, configs/mnist.yaml as on main, scored every 5k steps up to 30k (50-min timeout).
Cost bound from the timeouts at ~$4.6/h per H100 container: t1 15 min CPU (~$0.1); t2 40 min per patch ($3.1).
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_diag.py --mode t1"""
import subprocess
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-pilot-tree"   # claude/x-prediction d1f0fdf
MNIST = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/robustness/61621298/mnist/imf-s42-672e5f16"
IMF = "/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/weights/imf/iMF-B-2.pth"
HAGEN_B = "/vol/out/hagen-pilot/hagen-pilot2-B/noise_robust_imf-s42-2339ad5e/ckpt-step20000.pt"
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "8",
       "PYTHONUNBUFFERED": "1"}

app = modal.App("nrfm-diag")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "token_mixing.py", "/opt/diag/token_mixing.py")
         .add_local_file(HERE / "hagen_overfit.py", "/opt/diag/hagen_overfit.py")
         .add_local_file(HERE / "overfit.py", "/opt/diag/overfit.py")
         .add_local_file(HERE / "mnist_timescale.py", "/opt/diag/mnist_timescale.py"))
MNIST_DATA = "/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/mnist"
HAGEN_256 = "data.clean_frac=0.1 data.keep_noisy=false train.dihedral=false data.average=2 model.input_size=256"
T3 = {"mnist-x": ("configs/mnist.yaml", "objective.guidance=false model.prediction=x"),
      "mnist-u": ("configs/mnist.yaml", "objective.guidance=false"),
      "hagen-fm-p16": ("configs/hagen.yaml", f"--euler {HAGEN_256} model.patch_size=16 model.layerscale_init=0.1 "
                                              "objective.data_proportion=1.0")}


def sh(cmd):
    out = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-8000:], out.stderr[-3000:], flush=True)
    out.check_returncode()
    return out.stdout


@app.function(image=image, volumes={"/vol": vol}, timeout=15 * 60, cpu=8, memory=24576)
def t1():
    return sh(f"python /opt/diag/token_mixing.py {HAGEN_B} /vol/diag/mnist /vol/diag/iMF-B-2.pth 2>&1 | grep -v Warn")


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=40 * 60, cpu=4, memory=32768)
def t2(patch, name, extra, tests):
    out = Path("/vol/out/diag")
    checked = sh(f"python -m pytest -q {tests} 2>&1 | tail -3") if tests else ""
    log = sh(f"python /opt/diag/hagen_overfit.py {name} 8 3000 8 {out} data.average=2 model.input_size=256 "
             f"model.patch_size={patch} {extra} 2>&1")
    vol.commit()
    return {"log": checked + "\n".join(l for l in log.splitlines() if l.startswith(("step", "{"))),
            **{p.name: p.read_bytes() for p in out.glob(f"overfit-{name}.*")}}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def t3(name):
    out = Path("/vol/out/diag")
    config, extra = T3[name]
    log = sh(f"python /opt/diag/overfit.py {config} {name} 8 3000 8 {out} {extra} 2>&1")
    vol.commit()
    return {"log": "\n".join(l for l in log.splitlines() if l.startswith(("step 3000", "{"))),
            **{p.name: p.read_bytes() for p in out.glob(f"overfit-{name}.*")}}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=50 * 60, cpu=4, memory=32768)
def t4(steps):
    """MNIST positive-control timescale; each scored point is committed as it lands (the timeout bounds the cost)."""
    import os
    import sys
    os.chdir("/repo")
    sys.path.insert(0, "/opt/diag")
    from mnist_timescale import main as timescale
    for _ in timescale(Path("/vol/out/diag/mnist-timescale"), steps):
        vol.commit()


@app.local_entrypoint()
def main(mode: str = "t1", patches: str = "16,8", extra: str = "", tag: str = "", tests: str = ""):
    if mode == "t1":
        try:
            vol.listdir("diag/iMF-B-2.pth")
        except modal.exception.NotFoundError:
            with vol.batch_upload() as up:
                up.put_file(IMF, "diag/iMF-B-2.pth")
                for f in ("config.yaml", "ckpt.pt"):
                    up.put_file(f"{MNIST}/{f}", f"diag/mnist/{f}")
        print(t1.remote())
        return
    dest = HERE / "figures" / "patch-ladder"
    dest.mkdir(parents=True, exist_ok=True)
    if mode == "t4":
        try:
            t4.remote(30000)
        except Exception as e:
            print(f"t4 ended: {e!r}", flush=True)
        return
    if mode == "t3":
        try:
            vol.listdir("data/mnist")
        except modal.exception.NotFoundError:
            with vol.batch_upload() as up:
                up.put_directory(MNIST_DATA, "data/mnist")
        for name, c in [(n, t3.spawn(n)) for n in T3]:
            try:
                r = c.get()
            except Exception as e:
                print(f"{name} failed: {e!r}", flush=True)
                continue
            print(f"{name}:\n{r.pop('log')}", flush=True)
            for f, data in r.items():
                (dest / f).write_bytes(data)
        return
    for p, c in [(p, t2.spawn(int(p), f"p{p}{tag}", extra, tests)) for p in patches.split(",")]:
        try:
            r = c.get()
        except Exception as e:
            print(f"patch {p} failed: {e!r}", flush=True)
            continue
        print(f"patch {p}:\n{r.pop('log')}", flush=True)
        for name, data in r.items():
            (dest / name).write_bytes(data)
