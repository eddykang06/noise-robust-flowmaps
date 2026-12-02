#!/usr/bin/env bash
# 50% clean (brief, eddy 110e79f, step 2; three arms, human): the spiral in D = 64, n = 100k,
# sigma^2 ~ U[0, 1] per noisy point, seed 42, 100k updates evaluated every 10k at 1, 2, 4 and 8
# steps with W2 and in-plane precision/recall (r = 0.05; train_arm.py). Oracle (ambient iMF, true
# sigma) and naive (iMF, noisy as clean) start at once; the sigma estimator (sigma_est.py) trains
# alongside, then the plug-in arm (ambient iMF, sigma := sigma_hat). Then five sampling seeds per
# arm and figures/sigma-half-samples.png. Requeue-safe (checkpoints, labels file reused).
# Sized from 61494968 (two 50k arms in parallel: 52 min, peak 2.08 GB): three 100k arms ~2-3 h.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=05:00:00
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
LOGS=$NRFM_OUT/ambient-flowmap/logs/sigma-half && mkdir -p $LOGS
LABELS=$NRFM_OUT/ambient-flowmap/sigma-est/s42-d64-n100k-c50-var1.pt
COMMON=(data.n=100000 data.dim=64 model.dim=64 train.steps=100000 train.eval_every=10000
        "sampler.steps=[1, 2, 4, 8]" "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}")
nvidia-smi --query-gpu=name --format=csv,noheader
echo "$(git rev-parse --short HEAD); logs in $LOGS"

python $D/train_arm.py --config $D/spiral-ambient.yaml "${COMMON[@]}" > $LOGS/oracle.log 2>&1 & p1=$!
python $D/train_arm.py --config $D/spiral-imf.yaml "${COMMON[@]}" > $LOGS/naive.log 2>&1 & p2=$!
{ python $D/sigma_est.py $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}" \
  && python $D/train_arm.py --labels $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}"; } > $LOGS/plugin.log 2>&1 & p3=$!
status=0
for p in $p1 $p2 $p3; do wait $p || status=1; done
(( status == 0 )) || { echo "an arm failed; see $LOGS"; exit 1; }

python - "$NRFM_OUT" "$LOGS" "$LABELS" "${COMMON[@]}" <<'PY'
import json, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "research/experiments/ambient-flowmap")
import train_arm  # noqa: F401  (adds precision/recall to src.training.score)
from src.config import load
from src.embed import frame
from src.training import load_run, reference, samples, score

out, logs, labels, common = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
d = "research/experiments/ambient-flowmap"
runs = {"oracle": load(f"{d}/spiral-ambient.yaml", common), "naive": load(f"{d}/spiral-imf.yaml", common)}
runs["plugin"] = replace(runs["oracle"], data={**runs["oracle"].data, "sigma_hat": labels})
nets = {arm: load_run(out / cfg.slug / cfg.run_id)[1] for arm, cfg in runs.items()}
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
PY
PYTHONPATH=$PWD/$D python -c "from pathlib import Path; from figures import fig_sigma_quick, LOGS
fig_sigma_quick(Path('$D/figures'), LOGS / 'sigma-half' / 'plane-samples.json', 'sigma-half-samples',
                'Unknown σ, spiral in 64-D, 50% clean, σ² ~ U[0, 1], 100k updates, seed 42')"
ls -l $D/figures/sigma-half-samples.png
