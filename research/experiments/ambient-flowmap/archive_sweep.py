"""Archives the Hagen sweep's runs 2 and 3 to the private Hugging Face repo (brief 2026-12-10), after the final
evaluation. Reads sweep-hashes.json (`modal_sweep.py --mode hashes`: size and sha256 of each file on the Modal volume),
downloads each file to $RI_SCRATCH, checks it against the volume's size and sha256, uploads the verified files under
ambient-flowmap/hagen-sweep/run<n>/, then checks every repo file's size and sha256 as the Hub reports them. Prints one
line per file and a summary; exits non-zero if anything does not match. The volume copies are left in place.
    python archive_sweep.py"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO, PREFIX = "eddykang06/noise-robust-flowmaps", "ambient-flowmap/hagen-sweep"
HERE = Path(__file__).parent
LOCAL = Path("/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-sweep-archive")
MODAL = os.path.expanduser("~/.local/bin/modal")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


expected = json.loads((HERE / "sweep-hashes.json").read_text())
bad = []
for name, want in expected.items():   # name: run<n>/<file>
    local = LOCAL / name
    local.parent.mkdir(parents=True, exist_ok=True)
    if not (local.exists() and local.stat().st_size == want["size"] and sha256(local) == want["sha256"]):
        subprocess.run([MODAL, "volume", "get", "-e", "Noise-Robust-Flow-Maps", "nrfm-w2s-pilot", f"out/sweep/{name}",
                        str(local), "--force"], check=True, capture_output=True)
    ok = local.stat().st_size == want["size"] and sha256(local) == want["sha256"]
    print(f"download {name}: {'ok' if ok else 'MISMATCH'}", flush=True)
    bad += [] if ok else [f"download {name}"]
if bad:
    sys.exit(f"not uploading: {bad}")

api = HfApi()
for run in sorted({n.split("/")[0] for n in expected}):
    api.upload_folder(repo_id=REPO, repo_type="model", folder_path=LOCAL / run, path_in_repo=f"{PREFIX}/{run}",
                      commit_message=f"ambient-flowmap: Hagen sweep {run} checkpoints, scores, logs and sample grids")
info = {f.path: f for f in api.get_paths_info(REPO, [f"{PREFIX}/{n}" for n in expected], repo_type="model")}
for name, want in expected.items():
    f = info.get(f"{PREFIX}/{name}")
    if f is None:
        got = (None, None)
    elif f.lfs:   # LFS files: the Hub stores their sha256
        got = (f.size, f.lfs.sha256)
    else:   # small git files: the Hub stores only a git SHA-1, so download the repo copy and hash it
        got = (f.size, sha256(Path(hf_hub_download(REPO, f"{PREFIX}/{name}", repo_type="model"))))
    ok = got == (want["size"], want["sha256"])
    print(f"hub {PREFIX}/{name}: {'ok' if ok else f'MISMATCH {got}'}", flush=True)
    bad += [] if ok else [f"hub {name}"]
print(f"{len(expected) - len(bad)} of {len(expected)} files verified on {REPO}/{PREFIX}", flush=True)
sys.exit(1 if bad else 0)
