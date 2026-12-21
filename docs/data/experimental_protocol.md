# Experimental protocol draft (V3 Milestone 1)

This document drafts how QuantumLens could obtain **real** dual-resonance schedule traces suitable for hardware validation. It extends the Phase A–D outline already summarized in `docs/validation.md` §2 and does **not** claim that any such campaign has been run.

**Non-claims (mandatory):**

- No fabricated sensor logs.
- No synthetic series presented as experimental.
- No institutional affiliation, partnership, or endorsement of any third party.
- Open deposits catalogued in `dataset_catalog.md` are **not** substitutes for this protocol.

---

## 1. Goal

Compare fixed and menu-based A/B measurement schedules on a physical dual-resonance NV (or equivalent dual-channel) magnetometer using **SI field error** as the primary endpoint, while keeping model regret figures labeled as **model predictions** only.

Success means: schema-valid traces + pre-registered analysis that can retain or abandon the two-preset controller under stated abandon criteria — not a reproduction of V2 percentage regret on the bench.

---

## 2. Pre-registration checklist

Before inspecting holdout sessions, write down and freeze:

1. DUT `device_id`, diamond notes, firmware.
2. Reading definition and `units` (e.g. lock-in \(X\) in V, fitted line center in Hz).
3. Optical power, MW/FM settings, dwell, and blanking/dead-time policy (maps to model \(h\) only after measurement).
4. How resonances A and B are identified (`channel_a_label`, `channel_b_label`).
5. Reference instrument / coil chain and uncertainty budget.
6. Schedule arms, block length \(n\), randomization rule, and wall-clock budget (including calibration).
7. Primary endpoint (e.g. RMSE vs reference field in T or µT) and abandon margin vs best fixed schedule.
8. Schema version (`quantumlens.trace.v1`) and file layout.

---

## 3. Campaign phases

### Phase A — Device characterization

1. Apply bias; verify two assignable, non-overlapping peaks A/B over the planned envelope.
2. Fix and log laser, MW, FM, photodetector, and dwell settings.
3. Acquire characterization ODMR (not schedule comparison yet).
4. Document reference magnetometer or calibrated coil.
5. **Exit:** setup card only. Do **not** claim model menus are hardware-optimal.

### Phase B — Map model assumptions to the bench

Measure in **reading units** (never invent):

- Switch command → settled sample latency; multi-sample settling flags.
- Noise covariance; baseline second differences; per-switch transient amplitudes.
- Channel gain ratio A vs B under interleaved equal-time blocks.
- Field stability over one block duration vs reference (static-\(b\) check).
- Temperature / power sweeps that stress equal-gain and drift assumptions.

**Decision gate:** if settling is multi-sample, gains unequal, or disturbances are not box-like, **stop** treating V2 schedule rankings as transferable. Revise the physical model; collect new data. Do not retune the discrete \((K,R)\) grid post hoc to prefer a ranking.

### Phase C — Controlled schedule comparison

Example arms (all same \(n\), dwell, optics/MW, reading definition):

| Arm | Role |
| --- | --- |
| Fixed ABBA (tiled to length \(n\)) | Classical drift-cancelling baseline |
| Alternating AB | Simple alternating baseline |
| Device-tuned fixed | Chosen from Phase B only; document selection rule |
| Point selector on menu P | Model-derived candidate — not an oracle |
| Robust selector on menu B | Model-derived candidate — not an oracle |

Design rules:

1. Randomize arm order; pair blocks close in time.
2. Log every sample under `docs/validation.md` §3.
3. Include calibration time in practical scores.
4. Report SI field RMSE / bias / rejection rate **beside** any recomputed model predictions on a measured envelope.

### Phase D — Frozen policy holdout

1. Freeze menu + selector + calibration rule before holdout.
2. Run new days / thermal cycles without peeking.
3. Report session-resampled intervals.
4. Optionally invite independent replication on a second `device_id` under a written data-sharing agreement.

---

## 4. Data products (experimental only)

| Product | Kind |
| --- | --- |
| Run metadata + sample table + reference table | Physical sensor / reference readings |
| Block / decision table | Which schedule/selector ran |
| Setup card + uncertainty budget | Provenance |
| Analysis notebooks recomputing model envelopes | Model-assisted analysis — keep separate from trace files |
| V2 `reproduce` / `sweep` outputs | Model predictions — never merge into traces |

Ingest gates from `docs/validation.md` §3 apply: reject rows with missing `units`, invalid `channel`, empty `device_id`, or “measured” claims without instrument provenance.

---

## 5. Future lab path: Quantum Village Uncut Gem

Quantum Village Inc. publishes **Uncut Gem**, an open-source NV-center diamond magnetometer stack (hardware, firmware, and build guide) under AGPL-3.0 on GitHub: [QuantumVillage/UncutGem](https://github.com/QuantumVillage/UncutGem). Public materials describe a **CW microwave sweep / ODMR-style** educational magnetometer using COTS parts. Full characterization is described by the authors as still incomplete in their 2025 overview preprint ([arXiv:2509.18329](https://arxiv.org/abs/2509.18329)).

QuantumLens has **no** partnership, sponsorship, affiliation, endorsement, or data agreement with Quantum Village. Uncut Gem is not asserted to implement dual-resonance A/B scheduling, Ramsey magnetometry, or QuantumLens menus. No results from Uncut Gem are claimed, and no sensitivity or validation figures from that project are attributed to QuantumLens. No physical sensor testing is claimed for QuantumLens; its reported results are numerical model predictions.

Public search found no QuantumLens-compatible open schedule dataset (`dataset_catalog.md`). An accessible open hardware platform is one possible future route to generate schema-valid traces, subject to independent capability assessment and an explicit written collaboration. Any future evaluation would first need to establish whether dual resolved transitions can be addressed sequentially under software control, whether timestamps and a reference field can be logged, and whether data sharing would use a license that QuantumLens can cite. Model regret percentages must not be presented as hardware claims.

---

## 6. Alternative acquisition paths (also non-endorsing)

| Path | Notes |
| --- | --- |
| University / independent NV lab | Prefer labs that already run dual-resonance or can hop two MW tones; negotiate license + schema up front |
| Re-instrumenting an open ODMR setup | May require firmware changes for schedule blocks and reference sync |
| Purchased commercial NV magnetometer | Only if A/B (or equivalent) channel commands and raw readings are exportable |

---

## 7. Reporting language

Allowed after a completed Phase C/D campaign with real traces:

- “On device `…`, schedule arm X achieved RMSE … vs reference …”

Not allowed without that campaign:

- “QuantumLens is experimentally validated”
- “26.50% regret observed on hardware”
- Presenting simulated or numerical `runs/` artifacts as sensor data
- Implying a Quantum Village (or any) partnership

---

## 8. Cross-references

- Schema and ingest gates: `docs/validation.md` §3
- Required fields and gaps: `docs/data/data_requirements.md`
- Public deposit survey: `docs/data/dataset_catalog.md`
