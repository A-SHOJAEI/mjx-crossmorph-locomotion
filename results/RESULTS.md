# Results

## 1. Per-morph locomote-to-target policies (from-scratch mjx PPO)

Trained directly on `LocomoteToTargetEnv` from scratch (30M steps, dense velocity-tracking
reward). Reached fraction = base reaches within 0.4 m of targets sampled at 0.5–0.8 m,
evaluated batched (256 envs) in mjx.

| morph    | PPO reward | reached @0.5–0.8m | notes |
|----------|-----------|-------------------|-------|
| anymal_c | 1.06 | **99.6%** | large/stable → easiest |
| a1       | 1.13 | 85% | |
| go1      | 1.14 | 81% | |
| go2      | 0.93 | 21% | smallest/lightest → hardest to get a precise gait |
| spot     | —    | mjx OOM | heavier collision geometry; deferred |

Morphology distances (normalized 13-D feature vectors): go2–go1 0.72 (closest), a1–go1 1.64,
go2–a1 1.79, go2–anymal 1.92, anymal–go1 2.47, anymal–a1 2.97 (spot pairs 3.6–5.0).

## 2. Cross-morphology transfer study (the scientific question)

**Question.** Does morphological similarity predict cross-embodiment transfer gain
(TG = success_transfer − success_scratch)? The original program reported a strong positive
(ρ ≈ 0.56–0.70) — but on a velocity-base *kinematic-teleport* task that we proved is
morphology-INVARIANT (every morph scored an identical 0.65). This re-tests on the genuine
joint-space task above, with proper baselines and a morphology-conditioned mechanism.

**Result — robustly NEGATIVE across three regimes:**

| regime | finding |
|--------|---------|
| Frozen-core transfer, **manipulation** (arm reach, n_adapt 5/10/30) | mean TG ≈ 0 (transfer ≈ scratch); ρ(dist,TG) n.s. at every regime; ceiling ruled out. |
| Frozen-core transfer, **real locomotion** (4 quads, headroom) | mean TG ≈ 0; ρ(dist,TG) = +0.35 (wrong-signed artifact on ~0 TG) / −0.18 (n.s., conditioned). |
| **Zero-shot LOO**, real locomotion (shared morph-conditioned policy, held-out morph) | zero-shot 11.7% vs in-dist 42.9%; **ρ(dist, zero-shot) = +0.80** — the *wrong* sign: closest held-out morphs (go2, go1) transfer worst, farthest (anymal) best, because zero-shot tracks the held-out morph's intrinsic ease, not its morphological closeness. |

**Conclusion.** Cross-morphology behavior-cloning transfer is governed by **target
trainability, not morphological similarity**. The original positive signal was an artifact
of the morphology-invariant teleport task plus missing baselines. This holds across both
manipulation and real locomotion, with a morphology-conditioned mechanism that does not
rescue it, including in the zero-shot regime where morphology should matter most.

Result files (in the parent project): `stage_c_transfer.json` (manipulation),
`locomote_transfer.json` (locomotion frozen-core), `locomote_zeroshot_loo.json` (zero-shot).
