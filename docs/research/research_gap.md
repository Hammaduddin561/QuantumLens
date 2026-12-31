# QuantumLens V3 — Research gaps (Milestone 1)

Companion to [`literature_review.md`](literature_review.md) and [`novelty_matrix.csv`](novelty_matrix.csv).  
Gaps are **open questions**, not claims that QuantumLens already closes them.

---

## Gap A — Architecture: sequential menus vs dual-drive / locked NV

**Observation.** Dual-resonance NV platforms often cancel common-mode \(D(T)\) drift by simultaneous dual-frequency tracking or closed-loop locking [@Clevenson2018; @Liu2023arXiv], while classical metrology already supplies ABBA-class sequences [@SwansonSchlamminger2010].

**Gap.** When is a *sequential* A/B order menu the right abstraction, versus when hardware dual-tone / lock-in already removes the drift V2 models?

**V3 implication.** Document operating regimes (controller constraints, single-tone hardware, multiplexed vs simultaneous MW) before claiming sensing relevance. Until then, keep the contribution labeled as a **numerical schedule-menu case study**.

---

## Gap B — Priority vs robust / maximin experimental design

**Observation.** Maximin DOE under parameter uncertainty is classical [@PronzatoWalter1988]. V2’s PRIORITY CHECK (paper §3) against finite adaptability, robust design, minimax regret, and drift-cancelling sequences remains only partly executed.

**Closest prior work found so far.** Trend-free run orders with few level changes [@CosterCheng1988] and K-adaptability [@BertsimasCaramanis2010; @HanasusantoKuhnWiesemann2015]. See the literature review, sections 3.3 and 5.4.

**Gap.** Side-by-side comparison of V2’s discrete relative-regret menus against (i) known drift-eliminating sequences under curvature, (ii) maximin information designs, and (iii) unrestricted vs \(m=2\) menus.

**V3 implication.** Expand related work beyond the original OpenAlex shortlist; avoid “first robust schedule” language.

---

## Gap C — Calibration uncertainty model (discrete neighborhoods ≠ DRO)

**Observation.** Sensor calibration can be learned from training data [@Cimini2019; @Cimini2021Applied]. DRO uses ambiguity sets over distributions [@WiesemannKuhnSim2014; @MohajerinEsfahaniKuhn2018]; regret-DRO formulations exist [@Bitar2024arXiv; @AgarwalZhang2022].

**Gap.** V2 uses hard index-radius neighborhoods on an illustrative \((K,R)\) grid. Missing:

1. Continuous priors / posteriors on \((K,R)\);
2. Cost of estimating the calibration cell \(q\);
3. Misspecification when true drift is outside box second-difference bounds;
4. Explicit Wasserstein/KL DRO (or MRO) over operating conditions.

**Status.** Item 3 is partly addressed (off-grid truth inside the box; disturbances up to 4x larger in [`joint_design.md`](joint_design.md)) and item 4 by a bounded-density ambiguity set in [`robustness.md`](robustness.md). Items 1 and 2, and Wasserstein sets, remain open.

**V3 implication.** Treat discrete radius-\(r\) balls as a **proxy**, not a calibrated sensor-uncertainty model. Any DRO extension should be new work with clear ambiguity-set definitions.

---

## Gap D — Adaptive metrology contrast (do not conflate)

**Observation.** Adaptive Bayesian / RL quantum metrology chooses controls online [@BerryWiseman2000; @Hincks2018; @Fiderer2021; @Valeri2023; @Belliardo2024].

**Gap.** V2 selection is once-per-block from a stored menu. Literature does not establish that menu design dominates or matches adaptive frequency design under the same physical noise.

**V3 implication.** Keep adaptive metrology as a **contrast class**. Optional later study: finite adaptability (update menu mid-experiment) under switching cost \(h\).

---

## Gap E — Estimator and comparison class

**Observation.** V2 compares orders under a fixed least-squares contrast (paper §5 COMPARISON CLASS). Real ODMR uses lock-in demodulation, nonlinear spectral fits, GLS, or closed-loop discriminators [@ElElla2017; @Fujiwara2020; @Clevenson2018].

**Gap.** Rankings may change under jointly robust weights, estimated noise covariance, or simultaneous channel readout.

**Status.** Minimax linear weights are compared in [`robustness.md`](robustness.md): they change the ranking, and tuned pairs beat OLS pairs in every case tested. [`joint_design.md`](joint_design.md) can also protect against assumed noise correlation or 1/f noise. Estimated noise covariance and simultaneous readout remain open.

**V3 implication.** Either justify the LS contrast as the intended comparison class, or add estimator-robust ablations — without claiming physical optimality.

---

## Gap F — Dead time / switching cost realism

**Observation.** Uniform variance inflation \(1/(1-hM/n)\) is a modeling convenience.

**Gap.** Settling dynamics, lock-in recovery, correlated residuals after switches, and duty-cycle limits are thin relative to the \(h\)-sensitivity tables.

**Status.** Sensitivity to a second-sample transient, and designs that protect against it, are in [`joint_design.md`](joint_design.md). [`physical_mapping.md`](physical_mapping.md) derives settling from a lock-in filter. Measured settling remains open.

**V3 implication.** Prefer physically motivated transient models or mark \(h\) results as parametric sensitivity only.

---

## Gap G — Empirical external validity and reproducibility scope

**Observation.** Software reproducibility guidance exists for quantum experiments [@MauererScherzinger2022]. V2 reproduces numerically; hardware validation is not claimed.

**Gap.** No photon statistics, spin Hamiltonian, or lab artifact. Relative regret ≠ magnetometer error.

**V3 implication.** Separate tracks: (1) strengthen numerical reproducibility and uncertainty modeling; (2) only later, if authorized, hardware protocols. Do not present model percentages as measured field performance.

---

## Gap H — Menu-size and selector economics

**Observation.** Two presets are a design constraint, not a known controller requirement (paper §2). Unrestricted menus still lower worst-case regret at \(r=1\).

**Gap.** Cost–benefit of menu size \(m=1,2,3,\ldots\) vs storage, and of robust vs point selectors under realistic calibration-error distributions.

**V3 implication.** Justify \(m=2\) economically or treat it as a computational case study parameter.

**Status.** The regret side is computed exactly in [`menu_size.md`](menu_size.md). Storage cost and realistic calibration-error distributions remain open.

---

## Recommended V3 reading order (to close gaps)

1. Swanson & Schlamminger (2010) — drift sequences and statistical cost.  
2. Clevenson et al. (2018) + Liu et al. (arXiv:2304.07998) — dual-resonance / dual-frequency drift cancellation.  
3. Pronzato & Walter (1988) + Agarwal & Zhang (2022) — maximin design vs minimax regret.  
4. Wiesemann et al. (2014) + Mohajerin Esfahani & Kuhn (2018) — DRO baselines if continuous uncertainty is pursued.  
5. Hincks et al. (2018) + Belliardo et al. (2024) — adaptive NV / Bayesian design contrast.  
6. Cimini et al. (2019, 2021) — calibration-learning contrast.

---

## One-sentence research-gap statement

**The open scientific problem is not “invent ABBA for NV,” but to determine whether finite minimax-regret schedule menus under realistic calibration uncertainty remain useful once dual-drive architectures, adaptive frequency design, richer estimators, and distributional (not merely discrete) uncertainty are fairly included — a comparison the present literature and V2 numerics do not yet settle.**
