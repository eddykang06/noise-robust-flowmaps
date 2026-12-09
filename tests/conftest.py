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


@pytest.fixture(autouse=True)
def torch_flags():
    """train() sets process-wide flags (TF32, determinism, cuDNN benchmark) for its run; restore them so a test that
    trains in-process does not change the precision of later tests (e.g. test_similarity's GPU matmuls)."""
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled())
    yield
    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
     deterministic) = flags
    torch.use_deterministic_algorithms(deterministic)
