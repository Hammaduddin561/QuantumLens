# QuantumLens V3 — Literature review (Milestone 1)

**Author posture:** working notes for an open numerical research project.  
**Scope:** situate QuantumLens V2’s *minimax-relative-regret measurement scheduling under calibration uncertainty* among verified prior work.  
**Verification:** bibliographic metadata checked against arXiv Atom API and/or Crossref on 2026-12-20. BibTeX: [`references/references.bib`](../../references/references.bib). Matrix: [`novelty_matrix.csv`](novelty_matrix.csv). Gaps: [`research_gap.md`](research_gap.md).

**Non-claims.** This review does **not** assert that QuantumLens is the first use of ABBA, the first NV dual-resonance method, a general DRO theorem, a hardware-validated magnetometer improvement, or a quantum-advantage sensing protocol. V2 outputs remain **model predictions** (relative schedule RMSE regret), not field-error measurements.

---

## 1. QuantumLens problem in one paragraph

V2 studies a normalized linear dual-channel (A/B) reading model motivated by sequential dual-resonance NV magnetometry. Schedules are length-\(n=12\) balanced binary orders. Disturbances are curvature-bounded drift plus switch transients; dead time \(h\) inflates noise variance. Calibration uncertainty is a discrete \(\ell_\infty\) neighborhood of radius \(r\) on a \((K,R)\) grid. The design stores a small menu of schedules and selects under worst-case *relative* RMSE regret. That places the work at an **intersection** of drift-cancelling measurement sequences, robust/minimax experimental design, regret decision theory, and quantum-sensor calibration practice — not inside any single mature specialty alone.

---

## 2. Quantum sensing calibration and calibration uncertainty

### 2.1 Learning a sensor map

Cimini et al. train neural networks to map probe statistics to a phase estimate for a photonic quantum sensor, approaching Cramér–Rao performance when the training grid is fine enough [@Cimini2019; DOI `10.1103/PhysRevLett.123.230502`, arXiv:1904.10392]. A follow-on demonstrates multiparameter calibration of integrated photonic devices via machine learning [@Cimini2021Applied; DOI `10.1103/PhysRevApplied.15.044003`, arXiv:2009.07122]. These papers address *transduction calibration* (device response ↔ parameter), not *schedule-menu selection under uncertain operating boxes*.

**Relation to QuantumLens.** V2 does not learn a calibrator. It assumes an estimated grid cell \(q\) and protects against true cells in a neighborhood \(N(q)\). That is a coarse, discrete stand-in for calibration uncertainty. Replacing index balls with continuous priors, estimation cost of \(q\), or ML calibration residual models remains open (see [`research_gap.md`](research_gap.md)).

### 2.2 Multipoint ODMR and instrumental artifacts

Fujiwara et al. analyze multipoint ODMR temperature estimation, quantifying artifacts from optical power, spectral shape, and hardware, and proposing practical corrections [@Fujiwara2020; DOI `10.1103/PhysRevResearch.2.043415`, arXiv:2006.06901]. El-Ella et al. show that lock-in frequency-modulation parameters strongly affect CW-ODMR slope and sensitivity for NV ensembles [@ElElla2017; DOI `10.1364/OE.25.014809`, arXiv:1707.00916].

**Relation.** These results reinforce that schedule comparisons must hold modulation and readout settings fixed — consistent with V2’s modeling caveat that it optimizes *order alone* with a fixed least-squares contrast.

---

## 3. Sensor drift and dual-resonance NV practice

### 3.1 Classical AB differencing and drift-eliminating sequences

Swanson and Schlamminger treat A−B differencing under zero-point drift: sequences such as ABA/ABBA cancel linear drift; they also propose ABAB… with post-hoc polynomial filters and analyze statistical cost [@SwansonSchlamminger2010; DOI `10.1088/0957-0233/21/11/115104`, arXiv:1009.1894]. ABBA is therefore **classical metrology**, not an NV-specific invention.

### 3.2 Hardware paths that cancel common-mode \(D\) drift

NV dual-resonance / dual-frequency practice often tracks \(D\pm\gamma B\) transitions so that common-mode temperature shifts of \(D\) cancel in the differential channel. Examples:

- Closed-loop / frequency-locked high-dynamic-range NV vector magnetometry [@Clevenson2018; DOI `10.1063/1.5034216`, arXiv:1802.09713].
- Dual-frequency modulation for temperature-drift suppression in diamond magnetometer current sensing [@Liu2023arXiv; arXiv:2304.07998; no journal DOI on arXiv record at verification time].

- Frequency-division multiplexing that reads field and temperature at the same time from an ensemble, presented as an alternative to time-division readout [@Shim2022; DOI `10.1103/PhysRevApplied.17.014009`, arXiv:2104.12211].

**Architecture implication.** If both resonances are excited/read concurrently (or locked continuously), the *sequential A/B order menu* studied in V2 may be solving a controller problem that many platforms already avoid. Any V3 novelty narrative must map when sequential scheduling is required versus when dual-tone lock-in already removes the dominant common-mode drift.

### 3.3 Trend-free run orders

Design of experiments has long studied run orders whose effect estimates are free of time trend while the number of factor-level changes, and so the cost, is kept small [@CosterCheng1988; DOI `10.1214/aos/1176350955`].

**Relation.** With one two-level factor, channel A/B, this is close to V2: cancel drift, but do not switch too often. V2 differs in bounding residual curvature instead of eliminating a polynomial trend, and in scoring regret under calibration error. It should be cited as the nearest design-theory precedent.

---

### 3.4 Run orders under correlated noise

Zhou chooses the run order whose variance changes least when observations become
serially correlated [@Zhou2001; DOI `10.1198/00401700152672555`]. Wiens shows that
designs optimal for independent errors are minimax over broad covariance classes
[@Wiens2024; DOI `10.1093/biomet/asae001`, arXiv:2310.00445].

**Relation.** The classes in Wiens are bounded by a matrix norm and include a scaled
identity as the worst case, so independence is already the least favourable member.
`design` instead minimizes *relative* regret over a few specific covariances, each with
its own oracle. Designs for white noise are then not robust, as
[`joint_design.md`](joint_design.md) shows. The two results do not conflict.

### 3.5 Noise and filtering in published NV sensors

Low-frequency noise in NV magnetometers is often 1/f rather than white [@Fescenko2020;
@Krumins2025; @Liu2023arXiv]. The filter settings and coefficients used to interpret the
model are in [`physical_mapping.md`](physical_mapping.md).

Sections 3.4 and 3.5 were added 2026-12-30. The arXiv full texts of Wiens, Fescenko,
Krumins, Liu and Clevenson were consulted; for Zhou only the abstract was seen.

---

## 4. Measurement scheduling vs adaptive quantum metrology

### 4.1 Adaptive Bayesian / RL metrology (different control variables)

Adaptive quantum metrology classically adjusts interferometer / probe controls from measurement outcomes:

- Berry & Wiseman: nearly optimal adaptive interferometric measurements [@BerryWiseman2000; DOI `10.1103/PhysRevLett.85.5098`].
- Broader phase-estimation survey and methods [@BerryHiggins2009; DOI `10.1103/PhysRevA.80.052114`, arXiv:0907.0014].
- Neural-network heuristics for adaptive Bayesian frequency estimation under dephasing [@Fiderer2021; DOI `10.1103/PRXQuantum.2.020303`, arXiv:2003.02183].
- Experimental adaptive multiparameter metrology on integrated photonics [@Valeri2023; DOI `10.1103/PhysRevResearch.5.013138`, arXiv:2208.14473].
- Deep RL for multiparameter Bayesian estimation without full model knowledge [@Cimini2023AP; DOI `10.1117/1.AP.5.1.016005`, arXiv:2209.00671].
- Model-aware RL for Bayesian experimental design in quantum metrology, with NV-oriented tooling [@Belliardo2024; DOI `10.22331/q-2024-12-10-1555`, arXiv:2312.16985].

On NV hardware specifically, Hincks et al. demonstrate *online Bayesian experiment design* for Hamiltonian learning, choosing Rabi/Ramsey settings adaptively [@Hincks2018; arXiv:1806.02427].

**Relation.** These lines optimize **microwave / probe settings over time**, usually under a Bayesian model. QuantumLens V2 optimizes **offline binary channel order** for a fixed block, then selects among a tiny stored menu. Overlap is thematic (resource allocation under imperfect knowledge), not methodological identity. Claiming “adaptive quantum metrology” as V2’s contribution would be inaccurate.

### 4.2 Foundational quantum metrology (out of scope for V2 claims)

Reviews of SQL/Heisenberg scaling and noisy quantum estimation [@GiovannettiLloydMaccone2011; DOI `10.1038/nphoton.2011.35`, arXiv:1102.2318] and quantum estimation theory [@Paris2009; DOI `10.1142/S0219749909004839`] frame ultimate precision limits. V2’s linear classical measurement model does **not** claim entanglement-enhanced sensing; those reviews are background only.

---

## 5. Robust experimental design, minimax regret, and DRO

### 5.1 Maximin / robust DOE

Pronzato & Walter formulate robust experiment design via maximin optimization when nonlinear-model parameters lie in an admissible set without a prior [@PronzatoWalter1988; DOI `10.1016/0025-5564(88)90097-1`]. That literature optimizes information criteria over continuous design measures — adjacent in spirit to V2’s worst-case envelopes, different in objects (Fisher information vs schedule RMSE regret; continuous designs vs finite binary sequences).

### 5.2 Minimax regret

Savage’s decision-theoretic treatment popularizes loss-as-regret relative to the best act in each state [@Savage1951; DOI `10.1080/01621459.1951.10500768`]. Engineering applications contrast minimax cost vs minimax regret under uncertainty (e.g., IEEE power-systems planning) [@ChenWang2014; DOI `10.1109/TPWRS.2014.2313841`]. Agarwal & Zhang show that optimizing worst-case *risk* (DRO) need not yield uniform *regret* under distribution shift, and propose minimax regret optimization (MRO) [@AgarwalZhang2022; PMLR 178:2704–2729, arXiv:2202.05436].

**Relation.** V2’s cell-normalized relative regret \(L(s,p)=C(s,p)/\min_{s'}C(s',p)-1\) is a **finite, model-specific** regret score. It is philosophically aligned with regret minimax thinking, but V2 is not a general MRO theorem and should not be marketed as one.

### 5.3 Distributionally robust optimization (DRO)

Canonical DRO frameworks treat ambiguity sets of probability laws and optimize worst-case expectation [@WiesemannKuhnSim2014; DOI `10.1287/opre.2014.1314`]. Wasserstein data-driven DRO admits tractable reformulations and finite-sample guarantees [@MohajerinEsfahaniKuhn2018; DOI `10.1007/s10107-017-1172-1`]. Regret-based DRO over Wasserstein balls is an active formulation [@Bitar2024arXiv; arXiv:2412.15406].

**Relation.** V2’s radius-\(r\) *index* neighborhoods are **hard uncertainty sets on a discrete grid**, not ambiguity sets over distributions of \((K,R)\). Calling V2 “DRO” without a probabilistic ambiguity set would be a category error. Extending to Wasserstein/KL DRO (or regret-DRO) over continuous \((K,R)\) is a genuine research option for V3, not an accomplished result.

### 5.4 Finite adaptability

Finite adaptability commits to a small set of contingency plans in advance [@BertsimasCaramanis2010]. In K-adaptability, K policies are fixed up front and the best one is used once the uncertainty is observed [@HanasusantoKuhnWiesemann2015; DOI `10.1287/opre.2015.1392`].

**Relation.** A stored schedule menu is this idea with `K = m` and an imperfect observation of the uncertain parameter. The menu concept is therefore **not** novel; the finite instance and its application are the contribution.

### 5.5 Minimax linear estimation

Estimators for models that are only approximately linear trade worst-case bias against variance [@SacksYlvisaker1978; DOI `10.1214/aos/1176344315`; @Donoho1994; DOI `10.1214/aos/1176325367`].

**Relation.** For a fixed schedule, V2's curvature and transient bounds define such a problem, and OLS is generally not its solution. [`robustness.md`](robustness.md) quantifies the difference.

---

## 6. Reproducibility

Mauerer & Scherzinger give IEEE SANER guidance on reproduction packages for quantum software experiments [@MauererScherzinger2022; DOI `10.1109/SANER53432.2022.00148`]. QuantumLens V2 already emphasizes deterministic CLI reproduction, an independent verifier path, and pytest acceptance oracles (see [`docs/validation.md`](../validation.md) and [`v2_reproduction.md`](v2_reproduction.md)). That is an **engineering strength**, not scientific priority over the literatures above. Hardware reproducibility remains absent.

---

## 7. Synthesis for V3 positioning (hedged)

| Claim type | Status after this review |
| --- | --- |
| Reproducible finite minimax-relative-regret schedule-menu case study under box disturbances + discrete calibration neighborhoods | **Defensible** as numerical contribution (internal to the model) |
| Novel ABBA / first drift cancellation for NV | **Unsupported** — classical + dual-tone NV practice |
| Instance of adaptive quantum metrology | **Mislabel** — offline order menus ≠ sequential Bayesian/RL controls |
| DRO method for quantum sensors | **Not yet** — discrete hard neighborhoods only |
| Hardware / field-error improvement | **Not claimed** — no hardware validation |

Highest-value V3 literature work is therefore: (1) finish the priority check vs classical drift-eliminating designs and dual-drive NV architectures; (2) decide whether to keep discrete neighborhoods or move toward continuous / DRO / Bayesian calibration uncertainty; (3) keep adaptive-metrology literature as a *contrast class*, not a claimed ancestor.

---

## 8. Citation verification log

| Key | Title check | Authors / year / venue | DOI or arXiv |
| --- | --- | --- | --- |
| Savage1951 | OK (Crossref) | L. J. Savage, 1951, JASA 46:55–67 | `10.1080/01621459.1951.10500768` |
| PronzatoWalter1988 | OK | Pronzato & Walter, 1988, Math. Biosci. 89:161–176 | `10.1016/0025-5564(88)90097-1` |
| BerryWiseman2000 | OK | Berry & Wiseman, 2000, PRL 85:5098–5101 | `10.1103/PhysRevLett.85.5098` |
| SwansonSchlamminger2010 | OK | Swanson & Schlamminger, 2010, Meas. Sci. Technol. 21:115104 | `10.1088/0957-0233/21/11/115104` / arXiv:1009.1894 |
| GiovannettiLloydMaccone2011 | OK | Giovannetti, Lloyd, Maccone, 2011, Nat. Photon. 5:222–229 | `10.1038/nphoton.2011.35` / arXiv:1102.2318 |
| WiesemannKuhnSim2014 | OK | Wiesemann, Kuhn, Sim, 2014, Oper. Res. 62 | `10.1287/opre.2014.1314` |
| ChenWang2014 | OK | Chen et al., 2014, IEEE Trans. Power Syst. 29:3069–3077 | `10.1109/TPWRS.2014.2313841` |
| ElElla2017 | OK | El-Ella et al., 2017, Opt. Express 25:14809–14821 | `10.1364/OE.25.014809` / arXiv:1707.00916 |
| MohajerinEsfahaniKuhn2018 | OK | Mohajerin Esfahani & Kuhn, 2018, Math. Program. 171:115–166 | `10.1007/s10107-017-1172-1` |
| Clevenson2018 | OK | Clevenson et al., 2018, Appl. Phys. Lett. 112 | `10.1063/1.5034216` / arXiv:1802.09713 |
| Hincks2018 | OK (arXiv) | Hincks et al., 2018 | arXiv:1806.02427 |
| Cimini2019 | OK | Cimini et al., 2019, PRL 123:230502 | `10.1103/PhysRevLett.123.230502` / arXiv:1904.10392 |
| Fujiwara2020 | OK | Fujiwara et al., 2020, Phys. Rev. Research 2:043415 | `10.1103/PhysRevResearch.2.043415` / arXiv:2006.06901 |
| Fiderer2021 | OK | Fiderer, Schuff, Braun, 2021, PRX Quantum 2:020303 | `10.1103/PRXQuantum.2.020303` / arXiv:2003.02183 |
| Cimini2021Applied | OK | Cimini et al., 2021, Phys. Rev. Applied 15:044003 | `10.1103/PhysRevApplied.15.044003` / arXiv:2009.07122 |
| AgarwalZhang2022 | OK | Agarwal & Zhang, 2022, PMLR 178:2704–2729 | arXiv:2202.05436 |
| MauererScherzinger2022 | OK | Mauerer & Scherzinger, 2022, IEEE SANER | `10.1109/SANER53432.2022.00148` |
| Valeri2023 | OK | Valeri et al., 2023, Phys. Rev. Research 5:013138 | `10.1103/PhysRevResearch.5.013138` / arXiv:2208.14473 |
| Cimini2023AP | OK | Cimini et al., 2023, Adv. Photon. 5:016005 | `10.1117/1.AP.5.1.016005` / arXiv:2209.00671 |
| Liu2023arXiv | OK (arXiv only) | Liu et al., 2023 | arXiv:2304.07998 |
| Belliardo2024 | OK | Belliardo et al., 2024, Quantum 8:1555 | `10.22331/q-2024-12-10-1555` / arXiv:2312.16985 |
| Bitar2024arXiv | OK (arXiv) | Bitar, 2024 | arXiv:2412.15406 |
| Paris2009 | OK | Paris, 2009, IJQI 07:125–137 | `10.1142/S0219749909004839` |
| BerryHiggins2009 | OK | Berry et al., 2009, PRA 80:052114 | `10.1103/PhysRevA.80.052114` / arXiv:0907.0014 |

Added 2026-12-29. Bibliographic details were checked against Crossref on 2026-12-30. The full texts were not read; the descriptions above rest on abstracts and search summaries.

| Key | Venue | DOI |
| --- | --- | --- |
| SacksYlvisaker1978 | Ann. Statist. 6:1122–1137 | `10.1214/aos/1176344315` |
| CosterCheng1988 | Ann. Statist. 16:1188–1205 | `10.1214/aos/1176350955` |
| Donoho1994 | Ann. Statist. 22:238–270 | `10.1214/aos/1176325367` |
| RockafellarUryasev2002 | J. Bank. Finance 26:1443–1471 | `10.1016/S0378-4266(02)00271-6` |
| BertsimasCaramanis2010 | IEEE Trans. Autom. Control 55:2751–2766 | not recorded |
| HanasusantoKuhnWiesemann2015 | Oper. Res. 63:877–891 | `10.1287/opre.2015.1392` |
| Shim2022 | Phys. Rev. Applied 17:014009 | `10.1103/PhysRevApplied.17.014009` |

Entries without a journal DOI are labeled as arXiv preprints in the BibTeX notes. No citation above was invented.
