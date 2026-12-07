"""A PR tree's test suites on Modal (human-approved for the inverse-variance PR, 2026-12-07, about $1-2; O2's queues
are hours to days out): the non-GPU suite on CPU and the full suite on one L4, from a standalone clone with its .git
(TREE, `git clone --depth 1 --branch <pr>`). Bound from the timeouts: 20 min CPU + 60 min L4 at ~$1.1/h, about $1.2.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_suites.py"""
import subprocess

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/iv-tree"   # claude/inverse-variance
ENV = {"NRFM_OUT": "/tmp", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4"}

app = modal.App("nrfm-suites")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"]))


def pytest(args):
    out = subprocess.run(f"git log -1 --oneline && python -m pytest {args}", shell=True, cwd="/repo",
                         capture_output=True, text=True)
    return out.stdout[-6000:] + out.stderr[-2000:]


@app.function(image=image, cpu=4, memory=8192, timeout=20 * 60)
def cpu():
    return pytest("-q -rs")


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=60 * 60)
def gpu():
    return pytest("-q -rfEs --tb=short")


@app.local_entrypoint()
def main():
    calls = {"CPU": cpu.spawn(), "GPU (L4)": gpu.spawn()}
    for name, call in calls.items():
        try:
            print(f"===== {name}\n{call.get()}", flush=True)
        except Exception as e:
            print(f"===== {name} failed: {e!r}", flush=True)
