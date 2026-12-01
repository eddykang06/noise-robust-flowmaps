# Noise-Robust Flow Maps: project notebook

<!-- Agents read this file every turn and must follow it. Moved here from
research/README.md, research/baseline.md and research/CLAUDE.md (2026-12-01). -->

## Goal

<!-- TODO(human): state the durable project goal in a paragraph: what a
noise-robust flow map is, what "robust" is measured against (the corruption
schedule in src/corrupt.py), and which data it must work on (toy
distributions in src/toy.py, CelebA, ImageNet, AFDB). -->

## Criteria for choosing experiments

<!-- TODO(human): what makes a method worth testing here. -->

Before training a new method, state the mechanism, its cost, one falsifiable
prediction and a bounded test. Start on the toy distributions before scaling
to images. Keep diagnostics distinct from candidate methods, and do not treat a
better number on one benchmark as sufficient progress.

## Conventions

- Environment: conda `nrfm` (Python 3.11), activated inside each job script.
- Entry points: `scripts/train.py`, `scripts/sample.py`, `scripts/eval.py` and
  `scripts/make_data.py`, configured by `configs/*.yaml`. Script defaults do not
  authorize a budget.
- Extend the model, data and evaluation modules in `src/` only for a selected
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
- Invariants agents must preserve: <!-- TODO(human): the time convention (which
  end is data, which is noise), the flow-map parameterization, the corruption
  schedule in src/corrupt.py, precision. -->

## Baselines

Every comparison in every direction is made against these baselines, under
this protocol. A comparison against any other configuration, budget or metric
is not a result.

<!-- TODO(human): fill in once scripts/train.py and configs/ exist. -->

| name | what it is | overrides |
|---|---|---|
| `flowmap-clean` | standard flow map trained on clean data | TODO |
| `flowmap-corrupt` | standard flow map trained on corrupted data, no robustness mechanism | TODO |

- Command: TODO, e.g.
  `python scripts/train.py --config configs/<data>.yaml <overrides> seed=<seed>`,
  with seeds 42, 43 and 44 and a fixed number of updates.
- Metrics: TODO (e.g. FID or energy distance from `scripts/eval.py`, sample
  count, number of sampling steps), reported as mean ± SE over seeds.
- Match compute by training FLOPs or forward passes, not by updates or steps;
  state both counts and wall-clock time for the candidate and the baseline.
- Reference results: none recorded yet. Until they are, run the baseline you
  compare against under this protocol and report its numbers beside yours, with
  job IDs.

A claim of improvement requires more than one seed. A difference inside seed
variance is not a result; say so and run more seeds. State the kill criterion
before the first run and do not weaken it after seeing data.

## Resources

- Paper: TODO Overleaf git URL (`https://git.overleaf.com/<id>`), cloned at `paper/`.
- Hugging Face repo for kept artifacts: TODO `<org>/<repo>`.
- Job output, checkpoints and large artifacts: `$RI_SCRATCH`
  (`/n/scratch/users/e/edk005/nrfm/<direction>/`), never Git.

## Retired directions

A direction that meets its kill criterion is recorded here; its branch stays as
the record, so the question is not reopened in three months.

| direction | retired | why |
|---|---|---|
