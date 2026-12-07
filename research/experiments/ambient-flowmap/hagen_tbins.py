"""The Hagen pilot's training loss split by t (lead, 2026-12-07): with x-prediction u = (z - x_hat) / max(t, T_MIN), so an
x error is amplified by 1 / t^2 in the loss. For a run's checkpoint (online net), N_BATCH training batches through the
configured objective; per t bin: share of samples, share of the loss, loss_u and loss_v per pixel, and the x-space
error ||x_hat_v - x||^2 per pixel = loss_v * max(t, T_MIN)^2 (exact for clean samples, where v - target = (x - x_hat_v) / t).
    python hagen_tbins.py <run_dir> <ckpt.pt> <out.json>"""
import json
import sys
from pathlib import Path

import torch
import yaml

from nrfm.config import Config, kwargs
from nrfm.models import T_MIN, build
from nrfm.objectives import OBJECTIVES, noise_robust_imf
from nrfm.training import build_dataset

N_BATCH, EDGES = 64, (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def main(run_dir: Path, ckpt: Path, out: Path):
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    data = build_dataset(cfg)
    net = build(cfg.model)
    state = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(state["net"])
    net = net.cuda().eval()
    seen = {"tr": [], "err": []}
    sample_tr, adp = noise_robust_imf.sample_tr, noise_robust_imf.adp_wt_fn
    noise_robust_imf.sample_tr = lambda *a: (lambda o: seen["tr"].append(o[:2]) or o)(sample_tr(*a))
    noise_robust_imf.adp_wt_fn = lambda err, *a: (seen["err"].append(err.detach()), adp(err, *a))[1]
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    for _ in range(N_BATCH):
        batch = data[torch.randint(len(data), (cfg.train["batch_size"],), generator=gen)].to("cuda").resample()
        OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective))
    t = torch.cat([tr[0] for tr in seen["tr"]]).cpu()
    loss_u, loss_v = (torch.cat(seen["err"][k::2]).cpu() / data.x.shape[1:].numel() for k in (0, 1))
    x_err = loss_v * t.clamp_min(T_MIN) ** 2
    total = (loss_u + loss_v).sum()
    bins = {}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (t >= lo) & (t < hi)
        if m.any():
            bins[f"[{lo}, {hi})"] = {"share_samples": round(float(m.float().mean()), 4),
                                     "share_loss": round(float((loss_u + loss_v)[m].sum() / total), 4),
                                     "loss_u_per_px": round(float(loss_u[m].mean()), 4),
                                     "loss_v_per_px": round(float(loss_v[m].mean()), 4),
                                     "x_err_per_px": round(float(x_err[m].mean()), 5)}
    report = {"run": str(run_dir), "step": int(state["step"]), "samples": len(t), "pixels": data.x.shape[1:].numel(),
              "P_mean": cfg.objective["P_mean"], "P_std": cfg.objective["P_std"],
              "mean_loss_per_sample": round(float(total / len(t)) * data.x.shape[1:].numel(), 1), "bins": bins}
    print(json.dumps(report, indent=1), flush=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
