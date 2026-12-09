"""A PR tree's test suites on Modal (human-approved for the inverse-variance PR, 2026-12-07, about $1-2; O2's queues
are hours to days out): the non-GPU suite on CPU and the full suite as SHARDS round-robin shards, one L4 each in parallel, from a standalone clone with its .git
(TREE, `git clone --depth 1 --branch <pr>`). Bound from the timeouts: 20 min CPU + 60 min L4 at ~$1.1/h, about $1.2.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_suites.py"""
import subprocess
import sys
import time

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/sweep-tree"   # claude/hagen-sweep (the sweep PR)
SHARDS = 4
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
def gpu(shard: int):
    """Every SHARDS-th collected test from `shard` (round-robin, so heavy tests spread), with per-test durations."""
    ids = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd="/repo", capture_output=True,
                         text=True).stdout.splitlines()
    ids = [i for i in ids if "::" in i][shard::SHARDS]
    return pytest("-q -rfEs --tb=short --durations=0 " + " ".join(f"'{i}'" for i in ids))


NUMBERS = """
from tests.test_inverse_variance import toy, excess, V_CLEAN, SIGMAS, T
sigma, _, v_hat, v = toy(1_000_000, 0)
print(f"t = {T}, Var(eps - x0 | z) = {V_CLEAN:.5f}")
for s in SIGMAS:
    r = (v_hat - v)[sigma == s]
    print(f"sigma {s}: n {len(r)}  bias {r.mean().item():+.5f} (SE {r.std().item() / len(r) ** 0.5:.5f})  "
          f"MC E[(v_hat - v)^2] {(r ** 2).mean().item():.5f}  clean + excess {V_CLEAN + excess(s):.5f} "
          f"(excess {excess(s):.5f})")
"""


@app.function(image=image, cpu=2, memory=4096, timeout=10 * 60)
def numbers():
    return subprocess.run(["python", "-c", NUMBERS], cwd="/repo", capture_output=True, text=True).stdout


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=30 * 60)
def only(tests: str):
    """Selected tests on one L4 with full tracebacks (diagnosing failures)."""
    out = subprocess.run(f"git log -1 --oneline && python -m pytest -q -rfE --tb=long {tests}", shell=True, cwd="/repo",
                         capture_output=True, text=True)
    return out.stdout[-30000:] + out.stderr[-3000:]


@app.local_entrypoint()
def main(numbers_only: bool = False, tests: str = ""):
    if tests:
        print(only.remote(tests))
        return
    if numbers_only:
        print(numbers.remote())
        return
    start = time.time()
    calls = {"CPU": cpu.spawn(), **{f"GPU shard {k} (L4)": gpu.spawn(k) for k in range(SHARDS)}}
    for name, call in calls.items():
        try:
            print(f"===== {name}\n{call.get()}", flush=True)
        except Exception as e:
            print(f"===== {name} failed: {e!r}", flush=True)
    print(f"wall clock {time.time() - start:.0f} s", flush=True)
