#!/usr/bin/env bash
# PR B (brief, bar 3): official iMF-B/2 (iMF-B-2.pth, sha256 5923f151…) imported as a run directory, then
# final_eval at iMF's published setting: 1 step, omega 8.0, interval [0.4, 0.65], FID-50K (50 per class) against
# iMF's ImageNet-train statistics (`fid`; bar: within 2% of 3.39, i.e. 3.32-3.46), ADM's beside (`fid_adm`), IS,
# precision/recall. Memory: 61633650 peaked at 2.7 GB before decoding; 50k uint8 images (9.8 GB) now sit on the host.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-b}
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/imf-parity/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=$DATA NRFM_OUT=$OUT OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$HOME/.conda/envs/nrfm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
sha256sum $DATA/weights/imf/iMF-B-2.pth
$PY -m scripts.import_imf $DATA/weights/imf/iMF-B-2.pth $OUT/run runs_dir=$OUT
start=$(date +%s)
$PY -m scripts.final_eval $OUT/run "final_eval.steps=[1]" "final_eval.omega=[8.0]"
echo "final_eval: $(( $(date +%s) - start )) s"
$PY -c "
import json; r = [json.loads(l) for l in open('$OUT/imf-official.jsonl')][-1]; m = r['metrics']
print(json.dumps({k: r[k] for k in ('checkpoint_step', 'setting', 'reference')}))
print(f\"FID-50K vs iMF's statistics {m['fid']:.4f} (published 3.39 paper / 3.37 repo; bar 3.32-3.46: {'PASS' if abs(m['fid'] / 3.39 - 1) <= 0.02 else 'FAIL'}), vs ADM's {m['fid_adm']:.4f}; IS {m['is']:.1f} (published 255.3 / 256.0); precision {m['precision']:.4f}, recall {m['recall']:.4f}\")"
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
