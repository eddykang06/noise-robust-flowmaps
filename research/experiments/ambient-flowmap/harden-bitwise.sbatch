#!/usr/bin/env bash
# Item 1 of "verify and harden the sigma estimator on main" (brief): 2k-step training of
# configs/imf.yaml and configs/ambient_imf.yaml with clean, Gaussian and uniform corruption
# (sigma 0.5, 50% clean) on main 1fdefbe, main 0c90585 and the PR head (sigma-harden), one GPU,
# deterministic, trees in parallel; then bitwise_train.py compares checkpoints and runs-file
# metrics. Sized from 61494968 (two 50k arms in parallel: 52 min, 2.1 GB): 18 runs of 2k steps.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=1
S=/n/scratch/users/e/edk005/nrfm
declare -A TREES=([1fdefbe]=$S/main-parquet [0c90585]=$S/ambient-flowmap/main-0c90585 [pr]=$S/ambient-flowmap/pr-harden)
OUT=$S/ambient-flowmap/harden-bitwise/$SLURM_JOB_ID && mkdir -p $OUT
D=$SLURM_SUBMIT_DIR/research/experiments/ambient-flowmap
nvidia-smi --query-gpu=name --format=csv,noheader
run_tree() {
  local name=$1 tree=${TREES[$1]}
  cd $tree && echo "$name: $(git log -1 --oneline) $(git status --porcelain src scripts configs | wc -l) uncommitted"
  for config in configs/imf.yaml configs/ambient_imf.yaml; do
    for corr in "{name: none}" "{name: gaussian, sigma: 0.5, clean_frac: 0.5}" "{name: uniform, sigma: 0.5, clean_frac: 0.5}"; do
      NRFM_OUT=$OUT/$name python -m scripts.train --config $config slug=bw out_root=$OUT/$name/runs runs_dir=$OUT/$name \
        "corruption=$corr" train.steps=2000 train.eval_every=1000 metric.n_samples=1024
    done
  done
}
for name in 1fdefbe 0c90585 pr; do run_tree $name > $OUT/$name.log 2>&1 & done
wait
python $D/bitwise_train.py $OUT 1fdefbe 0c90585 pr
