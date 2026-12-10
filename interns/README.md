# Noise-Robust Flow Maps: project notebook

<!-- Agents read this file every turn and must follow it. Moved here from
research/README.md, research/baseline.md and research/CLAUDE.md (2026-12-01). -->

## Goal

<!-- TODO(human): state the durable project goal in a paragraph: what a
noise-robust flow map is, what "robust" is measured against (the corruption
schedule in src/nrfm/corrupt.py), and which data it must work on (toy
distributions in src/toy.py, CelebA, ImageNet, AFDB). -->

## Criteria for choosing experiments

<!-- TODO(human): what makes a method worth testing here. -->

Before training a new method, state the mechanism, its cost, one falsifiable
prediction and a bounded test. Start on the toy distributions before scaling
to images. Keep diagnostics distinct from candidate methods, and do not treat a
better number on one benchmark as sufficient progress.

## Conventions

- Environment: conda `nrfm` (Python 3.11), activated inside each job script.
- Entry points: `scripts/train.py`, `scripts/sample.py`, `scripts/prepare_data.py`,
  `scripts/estimate_sigma.py` and `scripts/eval/` (eval, final_eval, nn_similarity), run as
  `python -m scripts....` and configured by `configs/*.yaml`. The code is the `nrfm` package in
  `src/nrfm/` (`import nrfm`). Script defaults do not authorize a budget.
- Extend the model, data and evaluation modules in `src/nrfm/` only for a selected
  scientific need; retain abstractions only where they remove real duplication.
- Request `--mem` at about 1.5 times the measured peak of the last comparable
  job (`sacct -j <id> -o MaxRSS`), never a round guess: O2 lowers the priority
  of users whose jobs mostly use under half their request.
- Record each submission's `#SBATCH` header and job ID under current state in
  your note, so the human can audit it.
- Do not create a status manifest, launch, review or comparison wrapper,
  registry, packaging chain or per-run freeze system.
- Keep unique scientific material once, and verify a retained copy before
  deleting a sole source or result.
- Record a redirection (a brief change or a typed message) under current state,
  so the change of course stays visible.
- Do not silently revise a mathematical claim while reporting on it.
- Housekeeping authorizes no experiments: do not submit, retry, recover, cancel
  or rerun jobs outside your direction and the human's current request.
- Precision (human, 2026-12-03): fp32 everywhere: no bf16/fp16 autocast and no TF32
  (`torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 =
  False`, set explicitly, since PyTorch enables TF32 for cuDNN convolutions by default).
  Update (human, 2026-12-06): TF32 is allowed globally (`train.precision: tf32`); bf16/fp16 stay
  off. Existing configs keep `fp32` (precision is in the run id, so switching them would orphan
  their runs); new configs may use `tf32`. TF32 does nothing on V100 or RTX 8000.
- No Slurm emails (human, 2026-12-03): never set `--mail-type` in job scripts or on submit.
- Objective (human, 2026-12-02): adaptive loss weighting stays off everywhere
  (`norm_p: 0`, plain squared error) for every arm, clean baselines included; it
  would bias the ambient target. Loss weights may depend only on (t, r, σ).
- Invariants agents must preserve: <!-- TODO(human): the time convention (which
  end is data, which is noise), the flow-map parameterization, the corruption
  schedule in src/nrfm/corrupt.py, precision. -->

## Baselines

Optional. None are set yet; until the human fills this in, report results
against whatever comparison your brief asks for. Candidates from the earlier
baseline.md:

| name | what it is | overrides |
|---|---|---|
| `flowmap-clean` | standard flow map trained on clean data | TODO |
| `flowmap-corrupt` | standard flow map trained on corrupted data, no robustness mechanism | TODO |

If baselines are set here, every result is compared against them under their
protocol, matching compute by training FLOPs or forward passes (state both
counts and wall-clock time), with seeds 42, 43 and 44.

## Standards of evidence

A claim of improvement requires more than one seed, reported as mean ± SE. A
difference inside seed variance is not a result; say so and run more seeds.
State the kill criterion before the first run and do not weaken it after
seeing data.

## Resources

- Paper: `https://git.overleaf.com/6ab4a23403f9bb5f0e75d53a` (Overleaf), cloned at `paper/`.
- Hugging Face repo for kept artifacts: `eddykang06/noise-robust-flowmaps` (private model repo; human, 2026-12-10). Upload under `<direction>/` with the `hf` CLI.
- Job output, checkpoints and large artifacts: `$RI_SCRATCH`
  (`/n/scratch/users/e/edk005/nrfm/<direction>/`), never Git.

## Retired directions

A direction that meets its kill criterion is recorded here; its branch stays as
the record, so the question is not reopened in three months.

| direction | retired | why |
|---|---|---|
