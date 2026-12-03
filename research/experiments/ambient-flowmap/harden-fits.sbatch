#!/usr/bin/env bash
# Final estimator fits of the hardening PR (human, 2026-12-02: 50k steps, EMA 0.999, push the setup,
# no strict bar): main's scripts.estimate_sigma (PR head, default flow_schedule prior) at D = 64 and
# D = 8, both modes, 50% clean, sigma^2 ~ U[0, 1], n = 100k, seed 42. Reports RMS log-sigma error on
# the noisy points (theory 1/sqrt(2(D-2))) and coverage. Sized from 61608041 (five 20k fits, 5 min).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=1
PR=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-harden
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/harden-fits/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_OUT=$OUT
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
for dim in 64 8; do
  for u in false true; do
    python -m scripts.estimate_sigma $OUT/d$dim-$u.pt --config configs/ambient_imf.yaml slug=fits runs_dir=$OUT \
      data.n=100000 data.dim=$dim model.dim=$dim "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}" \
      sigma_estimator.uncertainty=$u
  done
done
python - $OUT <<'PY'
import json, sys
for r in map(json.loads, open(f"{sys.argv[1]}/fits.jsonl")):
    d, u, m = r["config"]["data"]["dim"], r["config"]["sigma_estimator"]["uncertainty"], r["metrics"]["noisy"]
    cov = f", coverage {m['covered']:.4f}" if "covered" in m else ""
    print(f"D={d} uncertainty={u}: RMS {m['rms_log_err']:.4f} (theory {1 / (2 * (d - 2)) ** 0.5:.3f}){cov}")
PY
