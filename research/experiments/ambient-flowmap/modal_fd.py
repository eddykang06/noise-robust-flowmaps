"""Frechet distance on OpenPhenom features for the Hagen sweep (OpenPhenom only: human) (brief 2026-12-10), from the PR tree
claude/fd-features (TREE), one L4 per call (about $0.8/h).
`--mode nn-baseline`: nn_baseline.py (real clean test tiles through final_eval's nn_similarity; brief 2026-12-10).
`--mode final10k`: the 10,000-sample final evaluation of runs 2 and 3 on one H100 (brief 2026-12-10).
`--mode validate`: fd_validate.py's fixed checks; outputs in /vol/out/sweep/fd/.
`--mode score`: only if every OpenPhenom check passed: scripts.eval.final_eval on runs 2 and 3 with final_eval.metrics
[fd_openphenom], which reuses the saved 1,024-sample sets (no resampling) and appends records to each run's
runs file.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_fd.py --mode validate"""
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/metrics-tree"   # claude/final-metric-set (fd-features is merged)
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
OUT = Path("/vol/out/sweep")

app = modal.App("nrfm-sweep")   # billed with the sweep
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "fd_validate.py", "/opt/fd/fd_validate.py")
         .add_local_file(HERE / "denoise_eval.py", "/opt/fd/denoise_eval.py")
         .add_local_file(HERE / "nn_baseline.py", "/opt/fd/nn_baseline.py")
         .add_local_file(HERE / "spectral_check.py", "/opt/fd/spectral_check.py")
         .add_local_file(HERE / "spec2.json", "/opt/fd/spec2.json"))


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def validate() -> dict:
    os.chdir("/repo")
    subprocess.run([sys.executable, "/opt/fd/fd_validate.py", str(OUT / "fd")], check=True)
    vol.commit()
    return json.loads((OUT / "fd" / "fd_validate.json").read_text())


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def score(run: int):
    os.chdir("/repo")
    vol.reload()
    run_dir = next((OUT / f"run{run}" / f"sweep-{run}").iterdir())
    subprocess.run([sys.executable, "-m", "scripts.eval.final_eval", str(run_dir),
                    "final_eval.metrics=[fd_openphenom]"], check=True)
    vol.commit()


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=90 * 60, cpu=4, memory=32768)
def nn_baseline() -> dict:   # H100: nn_references encodes all 29,609 training rows x 8 symmetries (keeps the clean ones)
    """nn_baseline.py with run 3's saved config (the reference set is the same for run 2); outputs in /vol/out/sweep/nn-baseline/,
    returned with each file's size and sha256 for the archive's check."""
    import hashlib
    os.chdir("/repo")
    vol.reload()
    out = OUT / "nn-baseline"
    subprocess.run([sys.executable, "/opt/fd/nn_baseline.py", str(next((OUT / "run3" / "sweep-3").iterdir())), str(out)],
                   check=True)
    vol.commit()
    return {f.name: {"size": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(out.iterdir())}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3 * 3600, cpu=4, memory=32768)
def final10k():
    """Runs 2 and 3 in turn on one H100: final_eval at 10,000 samples, sampling seed 42, NFE 1/2/4/8, metrics fid,
    energy_distance and fd_openphenom (brief 2026-12-10); samples stay in each run's final_eval/ for the spectral metric."""
    os.chdir("/repo")
    vol.reload()
    for run in (2, 3):
        run_dir = next((OUT / f"run{run}" / f"sweep-{run}").iterdir())
        subprocess.run([sys.executable, "-m", "scripts.eval.final_eval", str(run_dir), "final_eval.n_samples=10000",
                        "final_eval.seeds=[42]", "final_eval.steps=[1, 2, 4, 8]",
                        "final_eval.metrics=[fid, energy_distance, fd_openphenom]"], check=True)
        vol.commit()


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def spectral_check():
    os.chdir("/repo")
    vol.reload()
    subprocess.run([sys.executable, "/opt/fd/spectral_check.py", str(OUT), "/opt/fd/spec2.json"], check=True)


@app.local_entrypoint()
def main(mode: str = "validate"):
    if mode == "nn-baseline":
        print(json.dumps(nn_baseline.remote()), flush=True)
    if mode == "final10k":
        final10k.remote()
    if mode == "spectral-check":
        spectral_check.remote()
    if mode == "validate":
        print(json.dumps(validate.remote()), flush=True)
    if mode == "score":
        import tempfile
        local = Path(tempfile.mkdtemp()) / "fd_validate.json"
        subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "-e", "Noise-Robust-Flow-Maps",
                        "nrfm-w2s-pilot", "out/sweep/fd/fd_validate.json", str(local)], capture_output=True, check=True)
        checks = json.loads(local.read_text())["checks"]
        failed = [k for k, ok in checks["openphenom"].items() if not ok]
        if failed:
            sys.exit(f"validation failed, not scoring: {failed}")
        for call in [score.spawn(r) for r in (2, 3)]:
            call.get()
