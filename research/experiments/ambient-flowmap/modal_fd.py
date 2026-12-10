"""Frechet distances on DINOv2 and OpenPhenom features for the Hagen sweep (brief 2026-12-10), from the PR tree
claude/fd-features (TREE), one L4 per call (about $0.8/h).
`--mode validate`: fd_validate.py's fixed checks; outputs in /vol/out/sweep/fd/.
`--mode score`: only if every check passed: scripts.eval.final_eval on runs 2 and 3 with final_eval.metrics
[fd_dinov2, fd_openphenom], which reuses the saved 1,024-sample sets (no resampling) and appends records to each run's
runs file.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_fd.py --mode validate"""
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/fd-tree"   # claude/fd-features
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
         .add_local_file(HERE / "denoise_eval.py", "/opt/fd/denoise_eval.py"))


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
                    "final_eval.metrics=[fd_dinov2, fd_openphenom]"], check=True)
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "validate"):
    if mode == "validate":
        print(json.dumps(validate.remote()), flush=True)
    if mode == "score":
        import tempfile
        local = Path(tempfile.mkdtemp()) / "fd_validate.json"
        subprocess.run([os.path.expanduser("~/.local/bin/modal"), "volume", "get", "-e", "Noise-Robust-Flow-Maps",
                        "nrfm-w2s-pilot", "out/sweep/fd/fd_validate.json", str(local)], capture_output=True, check=True)
        checks = json.loads(local.read_text())["checks"]
        failed = [f"{e}: {k}" for e, c in checks.items() if e != "inception" for k, ok in c.items() if not ok]
        if failed:
            sys.exit(f"validation failed, not scoring: {failed}")
        for call in [score.spawn(r) for r in (2, 3)]:
            call.get()
