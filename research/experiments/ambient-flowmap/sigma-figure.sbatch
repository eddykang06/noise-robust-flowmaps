#!/usr/bin/env bash
# Rescoring and figure for the unknown-sigma quick pass (brief, eddy 847819b / 2ec1266), after
# the oracle and naive arms (61494968) and the plug-in arm (sigma-plugin.sbatch) finish: each arm's
# final checkpoint (must be at 50k) is scored with five sampling seeds at 1, 2, 4 and 8 steps
# (W2 in 64-D and in the plane, as resample.sbatch), then sampled at seed 42 and projected onto
# the spiral's plane with the clean reference for figures/sigma-quick-samples.png (figures.py).
# Sized from resample 60226916 (23 min, 1.2 GB).
#   DESC=... interns/bin/submit <this> --dependency=afterany:61494968,afterok:<plug-in job>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export NRFM_OUT=/n/scratch/users/e/edk005/nrfm
export OMP_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD
D=research/experiments/ambient-flowmap
LOGS=$NRFM_OUT/ambient-flowmap/logs/sigma-quick && mkdir -p $LOGS
python - "$NRFM_OUT" "$LOGS" <<'EOF'
import json, sys
from dataclasses import replace
from pathlib import Path
import torch
from src.config import load
from src.embed import frame
from src.training import load_run, reference, samples, score

out, logs = Path(sys.argv[1]), Path(sys.argv[2])
d = "research/experiments/ambient-flowmap"
common = ["data.n=100000", "data.dim=64", "model.dim=64", "train.steps=50000", "train.eval_every=10000",
          "sampler.steps=[1, 2, 4, 8]", "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.25}"]
runs = {"oracle": load(f"{d}/spiral-ambient.yaml", common), "naive": load(f"{d}/spiral-imf.yaml", common)}
runs["plugin"] = replace(runs["oracle"], data={**runs["oracle"].data,
                         "sigma_hat": f"{out}/ambient-flowmap/sigma-est/s42-d64-n100k-c25-var1.pt"})
nets = {}
for arm, cfg in runs.items():
    run_dir = out / cfg.slug / cfg.run_id
    step = torch.load(run_dir / "ckpt.pt", map_location="cpu")["step"]
    assert step == 50_000, f"{arm} ({cfg.run_id}) stopped at step {step}"
    nets[arm] = load_run(run_dir)[1]

with open(logs / "resample.jsonl", "w") as f:
    for arm, cfg in runs.items():
        for seed in range(1, 6):
            c = replace(cfg, seed=seed)
            ref = reference(c).to("cuda")
            row = {"arm": arm, "run": cfg.run_id, "sample_seed": seed, **score(c, samples(nets[arm], c, ref), ref)}
            f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

ref = reference(runs["oracle"]).to("cuda")
plane = lambda x: frame(x)[:, :2].cpu().tolist()
result = {"true": plane(ref.x)}
for arm, cfg in runs.items():
    result[arm] = {str(k): plane(x) for k, x in samples(nets[arm], cfg, ref).items()}
(logs / "plane-samples.json").write_text(json.dumps(result))
EOF
PYTHONPATH=$PWD/$D python -c "from pathlib import Path; from figures import fig_sigma_quick; fig_sigma_quick(Path('$D/figures'))"
ls -l $D/figures/sigma-quick-samples.png
