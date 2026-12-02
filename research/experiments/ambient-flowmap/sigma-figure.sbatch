#!/usr/bin/env bash
# Figure for the unknown-sigma quick pass (brief, eddy 2ec1266): samples the three arms of
# 61494968 at seed 42 (the evaluation's own noise) at 1, 2, 4 and 8 steps, projects them onto the
# spiral's plane with the clean reference, saves plane-samples.json, then draws
# figures/sigma-quick-samples.png with figures.py. Sized from resample 60226916 (23 min, 1.2 GB).
#   DESC=... interns/bin/submit <this> --dependency=afterok:61494968
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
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
mkdir -p $NRFM_OUT/ambient-flowmap/logs/sigma-quick
python - "$NRFM_OUT" <<'EOF'
import json, sys
from dataclasses import replace
from pathlib import Path
from src.config import load
from src.embed import frame
from src.training import load_run, reference, samples

out = Path(sys.argv[1])
d = "research/experiments/ambient-flowmap"
common = ["data.n=100000", "data.dim=64", "model.dim=64", "train.steps=50000", "train.eval_every=10000",
          "sampler.steps=[1, 2, 4, 8]", "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.25}"]
runs = {"oracle": load(f"{d}/spiral-ambient.yaml", common), "naive": load(f"{d}/spiral-imf.yaml", common)}
runs["plugin"] = replace(runs["oracle"], data={**runs["oracle"].data,
                         "sigma_hat": f"{out}/ambient-flowmap/sigma-est/s42-d64-n100k-c25-var1.pt"})
ref = reference(runs["oracle"]).to("cuda")
plane = lambda x: frame(x)[:, :2].cpu().tolist()
result = {"true": plane(ref.x)}
for arm, cfg in runs.items():
    _, net = load_run(out / cfg.slug / cfg.run_id)
    result[arm] = {str(k): plane(x) for k, x in samples(net, cfg, ref).items()}
(out / "ambient-flowmap/logs/sigma-quick/plane-samples.json").write_text(json.dumps(result))
print("saved plane samples for", list(result))
EOF
PYTHONPATH=$PWD/$D python -c "from pathlib import Path; from figures import fig_sigma_quick; fig_sigma_quick(Path('$D/figures'))"
ls -l $D/figures/sigma-quick-samples.png
