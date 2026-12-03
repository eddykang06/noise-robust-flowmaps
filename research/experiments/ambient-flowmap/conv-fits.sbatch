#!/usr/bin/env bash
# Sigma estimator trained to convergence (brief, eddy, "trains to convergence"): main's
# scripts.estimate_sigma on the PR branch at its defaults (flow_schedule prior, plain mode, EMA 0.999,
# plateau stop: eval every 1k, patience 5, min_delta 1%, 5k-200k steps), D = 64 and D = 8, 50% clean,
# sigma^2 ~ U[0, 1], n = 100k, seed 42. Reports stop step, hit_max, validation and noisy-point RMS
# log-sigma error (theory 1/sqrt(2(D-2))). Sized from 61612376 (four 50k fits: 7 min 41 s, 0.9 GB).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=01:30:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=1
PR=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-conv
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/conv-fits/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_OUT=$OUT
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
for dim in 64 8; do
  python -m scripts.estimate_sigma $OUT/d$dim.pt --config configs/ambient_imf.yaml slug=conv runs_dir=$OUT \
    data.n=100000 data.dim=$dim model.dim=$dim "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}"
done
python - $OUT <<'PY'
import json, sys
for r in map(json.loads, open(f"{sys.argv[1]}/conv.jsonl")):
    d, m = r["config"]["data"]["dim"], r["metrics"]
    v = m["validation"]
    print(f"D={d}: stopped at step {v['stop_step']} (hit_max {v['hit_max']}, {len(v['evals'])} evals); "
          f"validation RMS {v['rms_log_err']:.4f}; noisy-point RMS {m['noisy']['rms_log_err']:.4f} "
          f"(theory {1 / (2 * (d - 2)) ** 0.5:.3f})")
PY
