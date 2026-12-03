# Project framing (human, 2026-12-02)

The human adopted this framing as the project's from now on (verbatim):

---

Yes. That's the cleanest framing. Concisely:

**1. Method (in σ).** Data are pairs (y, σ) with y = x + σ·γ, and σ = 0 for clean points. The ambient step trains each point only at t > σ/(1+σ) + δ, with the unbiased target built from c = σ²(1−t)²/t². With known σ, the expected loss equals the clean-data loss.

**2. Unknown σ: one identity.** If σ̃ ~ p(σ | y), the exact posterior, then (y, σ̃) has the same joint distribution as (y, σ). So training with σ̃ has the same expected loss and the same minimizer. Unknown σ reduces to posterior sampling; known σ is the case of a point-mass posterior. With an approximate posterior p̂, the bias is at most sup|ℓ| · E_y TV(p̂, p).

**3. Estimation, in t (a change of variables, so exactly equivalent).** Let t = σ/(1+σ), so σ = t/(1−t). This map is a bijection, so a posterior over t is a posterior over σ, and step 2 is unchanged. We estimate in t because:
- **It's bounded,** t ∈ [0, 1), so the posterior needs no σ range.
- **Its error is the one that matters:** the window is t > t_y + δ, so an error in t shifts it one for one.

Estimator:
- **The posterior:** cross-entropy over bins of t on simulated pairs gives the calibrated posterior under a uniform reference prior.
- **The noise-level distribution:** EM on the noisy set reweights to the actual distribution of noise levels.

Report σ̂ = t̂/(1−t̂).

**4. Why it's cheap in high D.** The posterior width is about t(1−t)/√(2(D − k)). As D − k grows, the posterior becomes a point mass, so the plug-in estimate becomes exact. In low D you need the full posterior.

The paper's story: **ambient training in σ → unknown σ = posterior sampling (exact) → estimated in t (equivalent, bounded) → nearly free in high dimension.**
