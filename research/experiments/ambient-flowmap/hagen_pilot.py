"""Hagen 20x actin viability pilot (brief, 2026-12-07): the evaluation of a run trained by scripts.train on
configs/hagen.yaml (branch claude/x-prediction). Per snapshot, at 1 and 8 sampling steps, from N_EVAL fixed noises:
DINOv2 nearest-neighbour similarity of the generated tiles to the run's training tiles in all 8 symmetries (read
through the data module's lazy crops), against the same for N_EVAL test tiles (the baseline); FID (Inception) against
all kept test tiles. Figures at the last snapshot: training tiles, generated tiles above their nearest training tile
(most similar, then random), similarity histograms (scripts.eval.nn_plot).
    python hagen_pilot.py <run_dir> <out_dir> <snapshot.pt ...>"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from nrfm.config import Config
from nrfm.datasets import hagen
from nrfm.metrics import frechet, inception_features
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.similarity import dinov2_features, nearest
from nrfm.training import build_dataset, draw

N_EVAL, CHUNK = 2000, 128


def symmetry(x: torch.Tensor, k: int) -> torch.Tensor:
    return torch.rot90(x.flip(-1) if k >= 4 else x, k % 4, (-2, -1))


def stats(s: torch.Tensor) -> dict:
    q = torch.quantile(s.float(), torch.tensor([0.25, 0.5, 0.75]))
    return {"median": round(float(q[1]), 4), "iqr": [round(float(q[0]), 4), round(float(q[2]), 4)],
            "pct_above_0.95": round(100 * float((s > 0.95).float().mean()), 2)}


def crops(tiles):
    for i in range(0, len(tiles), CHUNK):
        yield tiles[torch.arange(i, min(i + CHUNK, len(tiles)))].crop().x


def dino(x: torch.Tensor) -> torch.Tensor:
    return dinov2_features(hagen.to_images(x)).cpu()


def inception(chunks) -> torch.Tensor:
    return torch.cat([inception_features(hagen.to_images(c))[0].cpu() for c in chunks])


def main(run_dir: Path, out: Path, snapshots: list[Path]):
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    arm = run_dir.parent.name
    train = build_dataset(cfg)
    high, _, meta = hagen.load()
    test = hagen.tiles_of(meta["test"], "clean", high, meta, cfg, 0.0)
    ref = [dino(symmetry(c, k)) for k in range(8) for c in crops(train)]   # index k * len(train) + i
    nn = lambda x: nearest(torch.cat([dino(c) for c in x.split(CHUNK)]), ref)
    pick = torch.randperm(len(test), generator=torch.Generator().manual_seed(1))[:N_EVAL]
    base, _ = nn(test[pick].crop().x)
    test_inc = inception(crops(test))
    report = {"run": str(run_dir), "training_tiles": len(train), "test_tiles": len(test),
              "test_baseline": stats(base), "snapshots": {}}
    arrays = {"test": base.numpy()}
    eps = torch.randn((N_EVAL, 1, cfg.data["tile"], cfg.data["tile"]), generator=torch.Generator().manual_seed(0))
    neighbour = lambda j: symmetry(train[torch.tensor([j % len(train)])].crop().x, j // len(train))[0]
    for path in snapshots:
        state = torch.load(path, map_location="cpu")
        net = build(cfg.model)
        net.load_state_dict(state["ema"])
        net = net.cuda().eval()
        step = int(state["step"])
        for steps in (1, 8):
            with torch.no_grad():
                g = draw(net, cfg, eps.cuda(), steps, None, 1.0).float().cpu()
            s, j = nn(g)
            report["snapshots"][f"{step}@{steps}"] = {**stats(s), "fid_vs_test": round(frechet(inception(g.split(250)), test_inc), 2)}
            arrays[f"gen{step}_{steps}"], arrays[f"gen{step}_{steps}_index"] = s.numpy(), j.numpy()
            if path == snapshots[-1]:
                top = s.argsort(descending=True)[:12]
                rand = torch.randperm(N_EVAL, generator=torch.Generator().manual_seed(2))[:12]
                near = lambda idx: hagen.to_images(torch.stack([neighbour(int(j[i])) for i in idx]))
                image_grid(hagen.to_images(g[top]), {"nearest (most similar)": near(top), "generated (random)": hagen.to_images(g[rand]),
                                                     "nearest (random)": near(rand)},
                           out / f"nearest-{arm}-step{step}-{steps}step.png", top="generated (most similar)")
        print(json.dumps(report["snapshots"]), flush=True)
    np.savez(out / f"arrays-{arm}.npz", **arrays)
    (out / f"memorization-{arm}.json").write_text(json.dumps(report, indent=1))
    idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(3))[:12]
    image_grid(hagen.to_images(train[idx].crop().x), {}, out / f"training-tiles-{arm}.png", top=f"{arm}: training tiles")
    last = max(int(k.split("@")[0]) for k in report["snapshots"])
    curves = []
    for label, key in (("test (baseline)", "test"), ("generated, 1 step", f"gen{last}_1"), ("generated, 8 steps", f"gen{last}_8")):
        f = out / f"curve-{arm}-{key}.npz"
        np.savez(f, nn_clean_similarity=arrays[key])
        curves.append(f"{label}={f}")
    subprocess.run([sys.executable, "-m", "scripts.eval.nn_plot", str(out / f"hist-{arm}.png"), *curves,
                    "--features", f"dinov2, {arm}, step {last}"], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
