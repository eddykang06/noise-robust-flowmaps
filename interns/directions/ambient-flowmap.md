---
status: active
---

## ambient-flowmap

**Question.** Can we learn a flow map that learns from noisy data and learns to generate clean samples?

**Mechanism.** The instantiation of the flow map will be mean flow, and the noisy learning framework will be ambient diffusion (for now). These are the lowest-hanging fruit, but we hope to contribute more novel methods.

**Synthetic setup.** Our synthetic data setup consists of two target 2D distribution: 1) 2-armed spiral, 2) checkerboard. I want to setup a couple different corruption schemes for our training data. The  axes of variation are:
1. Type of corruption: Gaussian or non-Gaussian (e.g. masking)
2. Strength of corruption:

**First experiment.** Directly port ambient training to MeanFlow. 

We will use training data from the 2-armed spiral distribution. For the data with Gaussian corruption, 33% of the data will be clean. The remaining 66% will randomly sample a variance $\sigma^2 \in [0,1]$ and add corresponding Gaussian noise to the clean training point. 

For the non-Gaussian corruption, we will keep 33% clean data. The $remaining 66% $ will randomly sample a variance $\sigma^2 \in [0,1]$ and add corresponding Uniform noise to the clean training point. 

We can sweep the following directions as a first pass.
	1. iMF; standard iMF training (no noise adjustment); clean data (all training points clean)
	2. iMF; standard iMF training (no noise adjustment); Gaussian corruption
	3. iMF; ambient training; noisy data; Gaussian corruption
	4. iMF; ambient training: noisy data; non-Gaussian corruption
	5. iMF; standard iMF training (no noise adjustment); non-Gaussian corruption

Each arm: three seeds (42, 43, 44); 50k training steps; W2 at 1 and 2 sampling steps.


## Paths

This direction predates `interns/`. Its note stays at
`research/experiments/ambient-flowmap/README.md`, its runs file at
`research/runs/ambient-flowmap.jsonl`, and its scripts under
`research/experiments/ambient-flowmap/`; keep using them, since queued jobs and
scripts depend on these paths. Keep the note's existing sections and content;
do not condense it to `interns/templates/experiment.md` (its `## Blocked on`
is the **Needs you** section). `research/bin/` is gone: submit with
`interns/bin/submit` (no direction argument) and run `interns/bin/news`.

## Decisions

- 2026-12-01: no robotics in this direction. The Push-T proposal is not approved
  and the 2026-11-27 robotics redirect is withdrawn; drop both from the note.
- 2026-12-01: baselines are optional (`interns/README.md`); compare against the
  arms this brief names.
