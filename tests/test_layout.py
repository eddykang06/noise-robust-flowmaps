"""The package layout (src/nrfm, scripts/eval, scripts/tools; 2026-12-07) changes no behaviour: the path anchors
resolve to the same repository and data directories as before, every script starts, and nothing refers to the old
`src` package."""

import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import nrfm
from nrfm.config import REPO, load
from nrfm.datasets import root

TOP = Path(__file__).resolve().parents[1]
SCRIPTS = ["scripts.train", "scripts.sample", "scripts.prepare_data", "scripts.estimate_sigma", "scripts.build_dataset",
           "scripts.eval.eval", "scripts.eval.final_eval", "scripts.eval.nn_similarity", "scripts.eval.nn_plot",
           "scripts.eval.plot", "scripts.tools.import_imf", "scripts.tools.omni_classifier"]


def test_runs_and_data_resolve_to_the_same_absolute_paths(monkeypatch):
    monkeypatch.delenv("NRFM_DATA", raising=False)
    assert REPO == TOP and root() == TOP / "data"
    cfg = load("configs/imf.yaml", ["slug=test"])
    assert (REPO / cfg.runs_dir) == TOP / "runs"


def test_every_script_starts():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TOP / "src"), str(TOP)])}
    for module in SCRIPTS:
        out = subprocess.run([sys.executable, "-m", module, "--help"], cwd=TOP, env=env, capture_output=True, text=True)
        assert out.returncode == 0 and "usage" in out.stdout, (module, out.stderr[-500:])


def test_nothing_refers_to_the_old_src_package():
    stale = subprocess.run(["git", "grep", "-n", "-E", r"(^|[^A-Za-z0-9_/.])src\.[A-Za-z_]|from src import|import src( |$)",
                            "--", "src", "scripts", "tests", ":!tests/test_layout.py"], cwd=TOP, capture_output=True, text=True)
    assert stale.stdout == "", stale.stdout
    for info in pkgutil.walk_packages(nrfm.__path__, "nrfm."):
        importlib.import_module(info.name)
    assert not [m for m in sys.modules if m == "src" or m.startswith("src.")]


def test_old_locations_are_gone():
    assert all(p.name.startswith("nrfm") for p in (TOP / "src").iterdir())   # the package (and an egg-info)
    for old in ("scripts/final_eval.py", "scripts/eval.py", "scripts/import_imf.py", "configs/cifar10"):
        assert not (TOP / old).exists(), old
