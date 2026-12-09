"""A PR tree's test suites on Modal (human-approved for the inverse-variance PR, 2026-12-07, about $1-2; O2's queues
are hours to days out): the non-GPU suite on CPU and the full suite as SHARDS shards of whole test files, one L4 each in parallel, balanced by the last run's
per-file seconds (suite-durations.json, written each run), from a standalone clone with its .git
(TREE, `git clone --depth 1 --branch <pr>`). Bound from the timeouts: 20 min CPU + 60 min L4 at ~$1.1/h, about $1.2.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_suites.py"""
import subprocess
import sys
import time

from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/sweep-tree"   # claude/hagen-sweep (the sweep PR)
SHARDS = 4
HERE = Path(__file__).parent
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
def gpu(files: list[str]):
    """Whole test files (tests in a file can share module state), with the seconds each file took."""
    out = subprocess.run(f"git log -1 --oneline && python -m pytest -q -rfEs --tb=short --durations=0 {' '.join(files)}",
                         shell=True, cwd="/repo", capture_output=True, text=True)
    seconds = {}
    for line in out.stdout.splitlines():   # "12.34s call     tests/test_x.py::test_y"
        parts = line.split()
        if len(parts) >= 3 and parts[0].endswith("s") and "::" in parts[2]:
            f = parts[2].split("::")[0]
            seconds[f] = seconds.get(f, 0.0) + float(parts[0][:-1])
    return out.stdout[-6000:] + out.stderr[-2000:], seconds


def shards(files: list[str], seconds: dict) -> list[list[str]]:
    """Files packed into SHARDS bins, longest first, each into the least-loaded bin (unknown files count the mean)."""
    mean = sum(seconds.values()) / len(seconds) if seconds else 1.0
    bins = [[0.0, []] for _ in range(SHARDS)]
    for f in sorted(files, key=lambda f: -seconds.get(f, mean)):
        b = min(bins, key=lambda b: b[0])
        b[0] += seconds.get(f, mean)
        b[1].append(f)
    return [b[1] for b in bins]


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
    import json
    durations = HERE / "suite-durations.json"
    seconds = json.loads(durations.read_text()) if durations.exists() else {}
    files = sorted(str(p.relative_to(TREE)) for p in Path(TREE).glob("tests/test_*.py"))
    start = time.time()
    calls = {"CPU": cpu.spawn(), **{f"GPU shard {k} (L4)": gpu.spawn(fs) for k, fs in enumerate(shards(files, seconds))}}
    measured = {}
    for name, call in calls.items():
        try:
            result = call.get()
            text, got = result if isinstance(result, tuple) else (result, {})
            measured |= got
            print(f"===== {name}\n{text}", flush=True)
        except Exception as e:
            print(f"===== {name} failed: {e!r}", flush=True)
    if measured:
        durations.write_text(json.dumps(measured, indent=1, sort_keys=True))
    print(f"wall clock {time.time() - start:.0f} s", flush=True)
