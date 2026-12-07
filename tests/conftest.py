import os
import tempfile
from pathlib import Path

import pytest
import torch

# configs/imf.yaml reads $NRFM_OUT; tests that train set out_root explicitly.
os.environ.setdefault("NRFM_OUT", tempfile.gettempdir())
# Subprocesses (python -m scripts...) find nrfm and scripts as pytest does (pytest.ini: pythonpath).
TOP = Path(__file__).resolve().parents[1]
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(TOP / "src"), str(TOP), os.environ.get("PYTHONPATH")) if p)


def pytest_collection_modifyitems(items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="needs CUDA")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def gen():
    return lambda seed: torch.Generator().manual_seed(seed)
