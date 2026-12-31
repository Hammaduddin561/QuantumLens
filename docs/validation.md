# Validation

This document separates **numerical model reproduce checks** from a **proposed hardware protocol**.  
Relative regret percentages from QuantumLens V2 are **model predictions**, not sensor field errors.

No fabricated sensor logs are included here.

---

## 1. Numerical reproduce (model predictions)

### Environment

- Python ≥ 3.11, NumPy, pytest
- Local virtualenv recommended

```bash
cd /path/to/QuantumLens
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,robust]"
```

### Commands

```bash
.venv/bin/python -m quantumlens reproduce --config configs/v2.toml --out runs/base
.venv/bin/python -m quantumlens sweep --config configs/v2.toml --out runs/sensitivity
.venv/bin/python -m quantumlens recommend --config configs/v2.toml --kappa 0.2 --rho 0.4
.venv/bin/python -m pytest -q
```

Artifacts under `runs/base/` (`summary.json`, `policy.csv`, `designs.csv`, `comparison.md`) are labeled as model predictions.

### Acceptance oracles (dead time `h = 0.2`)

Compare **raw regret ratios** with absolute tolerance `1e-8`:

| Key | Raw ratio |
| --- | ---: |
| Best fixed `V1` (radius 1) | `0.4785762968434992` |
| Exact-calibration pair (`r = 0`) | `0.12057316124540662` |
| Bounded pair `V2` (radius 1) | `0.2650237532303543` |
| Menu P + point selector @ true radius 1 | `0.905898465155844` |

Do **not** hardcode these values as package outputs. Compute from the model; then compare.

### Combinatorial fixtures

| Check | Expected |
| --- | ---: |
| Schedules `n = 12` | 924 |
| Grid cells | 42 |
| Unordered pairs including repeats | 427350 |
| Schedules `n = 4` | 6 |

### Independent cross-check

`src/quantumlens/_verify_independent.py` re-derives weights, tail-sum curvature gain, per-cell relative regret, envelopes, and `V1`/`V2`/`V∞` **without importing** `risk.py`. Tests compare primary vs independent paths within `1e-8`.

Regret pipeline (normative): per-cell oracle minimum, then maximum over the ℓ∞ neighborhood of the estimate. Do not swap min/max or use a global denominator.

### Extension checks

Tests that need the `robust` extra are skipped when it is not installed.

| Area | Checked against |
| --- | --- |
| Menu size (`test_menus.py`) | V2 objectives, brute force on small and `n=12` cases |
| Off-grid bounds (`test_uncertainty.py`) | Dense sampling |
| Estimator weights (`test_robust_weights.py`) | OLS limit, local optimality, simulated RMSE |
| Joint design (`test_design.py`) | Tabulated weights, exported policy, simulated correlated noise |
| 1/f noise, lock-in and drift conversions (`test_physical.py`) | Spectral integrals, gamma function, second differences |
| Batched solver (`test_batch.py`) | Clarabel, with NumPy in place of CUDA |

Continuous integration has no GPU. The CUDA path was run by hand on an NVIDIA
A100 and matched Clarabel within `2e-7` at `n=12`.

### Reproduction route

Run the package CLI with `configs/v2.toml`, then run the test suite. The independent verifier in `src/quantumlens/_verify_independent.py` and the reference oracles in this document provide the cross-check for the reported values.

---

## 2. Hardware protocol (physical experiments)

Proposed protocol; no campaign has been run.  
Keep lab campaigns separate from numerical reproduce pipelines.

### Principles

1. V2 regret / normalized RMSE / menus P·B / ABBA remain **model predictions** until a freeze-policy experiment says otherwise.
2. Physical success metrics: field error in SI units, bias, uncertainty coverage, wall-clock including calibration.
3. Pre-register abandon criteria before inspecting holdout sessions.
4. Hold optical power, MW/FM settings, and reading definition fixed when comparing schedules.
5. Store raw traces under the schema below; never invent timestamps or readings.

### Phase A — Device characterization

- Select DUT; record `device_id`, diamond/firmware notes.
- Verify two assignable resonances A/B under planned bias.
- Fix and document laser power, MW/FM, photodetector, dwell, and the scalar “reading” definition + units.
- Characterize a reference instrument or calibrated coil.
- Exit: setup card only — **no** claim that model menus are hardware-optimal.

### Phase B — Map model parameters to the bench

- Measure switch latency / settling under hops.
- Log blocks across temperature and power changes.
- Estimate noise covariance, baseline second differences, and per-switch transients **in reading units**.
- Record the single-channel Allan deviation. A flat section at one reading time means 1/f noise.
- Report lag-one noise correlation and the second-sample transient relative to the first. These values decide between the designs in `docs/research/joint_design.md`; `docs/research/physical_mapping.md` estimates them from filter settings.
- Test equal channel gains and static half-splitting vs reference.
- Decide whether the one-step additive model (and radius-`r` neighborhoods) is defensible.
- If settling is multi-sample or gains unequal, stop treating V2 rankings as transferable.

### Phase C — Controlled schedule comparison

Arms (examples): fixed ABBA, alternating AB, device-tuned fixed, point selector on menu P, robust selector on menu B.  
Randomize paired blocks; same `n`/dwell/optics; include calibration time in practical scores.  
Primary endpoint: RMSE vs reference field (SI). Report physical endpoints **beside** any recomputed model predictions on the measured envelope.

### Phase D — Frozen policy holdout

Freeze menu + selector + calibration rule before holdout. Report field RMSE, bias, rejection rate, and session-resampled intervals. Invite replication on a second `device_id`.

### Abandon / retain

If the best fixed sequence matches the two-preset policy within the pre-registered margin after setup costs, retain the simpler method. If errors fall outside the calibration contract, report failure and revise assumptions on fresh data. Do not silently retune the model grid to prefer a schedule ranking.

---

## 3. Source-data schema (traces)

Schema-only. Populate only from real instruments. Empty tables are acceptable until data exist.



### Run metadata (one record per session)

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `run_id` | string | yes | Unique run id |
| `device_id` | string | yes | Instrument / controller id |
| `started_at` | ISO-8601 UTC | yes | Run start |
| `reading_definition` | string | yes | Meaning of one sample |
| `channel_a_label` | string | yes | How A was identified |
| `channel_b_label` | string | yes | How B was identified |
| `bias_field_note` | string | yes | Orientation / magnitude note |
| `optical_power_note` | string | yes | Laser setting as recorded |
| `mw_fm_note` | string | yes | MW/FM settings held fixed |
| `schema_version` | string | yes | e.g. `quantumlens.trace.v1` |
| `reference_instrument_id` | string | no | Reference magnetometer / coil |
| `firmware_version` | string | no | |
| `operator` | string | no | |
| `notes` | string | no | Free text; no invented numbers |

### Sample table (one row per DUT sample)

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `timestamp` | ISO-8601 or epoch | yes | Acquisition time |
| `timestamp_encoding` | `iso8601` \| `unix_ns` \| `unix_s` | yes | |
| `run_id` | string | yes | |
| `device_id` | string | yes | |
| `sample_index` | int ≥ 0 | yes | Index within block |
| `block_id` | string | yes | |
| `channel` | `A` \| `B` | yes | Commanded channel |
| `schedule_id` | string | yes | Executed order id |
| `units` | string | yes | Unit of `reading` |
| `reading` | number | yes | **Sensor reading** (not a model prediction) |
| `settling_flag` | bool | no | |
| `rejected` | bool | no | |
| `temperature_c` | number | no | |

### Reference field table

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `timestamp` | ISO-8601 or epoch | yes | |
| `timestamp_encoding` | enum | yes | |
| `run_id` | string | yes | |
| `device_id` | string | yes | DUT id for join |
| `reference_instrument_id` | string | yes | |
| `units` | string | yes | e.g. `T`, `uT` |
| `reference_field` | number | yes | Reference magnetic field |
| `uncertainty` | number | no | |
| `uncertainty_kind` | string | no | e.g. `1sigma` |

### Keep out of trace files

Relative regret, schedule-search scores, and numerical drift witnesses belong in reproduce/analysis artifacts — not in sensor tables.

### Ingest gates

Reject purported hardware data if `units` is missing when `reading` is present, `channel ∉ {A,B}`, `device_id` is empty, or rows claim “measured” status without instrument provenance.

---

## 4. Separation statement

| Artifact | Kind |
| --- | --- |
| `runs/*/summary.json`, regret tables, pytest reference checks | Model predictions / numerical validation |
| Trace tables under this schema | Physical sensor / reference readings |

**Model regret ≠ sensor field error.** A regret of 26.50% means worst-case modeled RMSE ≤ about 1.265× the cell-specific oracle in the discrete study — not a 26.50% magnetometer error.
