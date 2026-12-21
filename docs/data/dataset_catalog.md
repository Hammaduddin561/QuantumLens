# Experimental dataset catalog (V3 Milestone 1)

**Search date:** 2026-12-20  
**Repositories queried:** Zenodo, Figshare, Dryad, plus closely related open repositories that surfaced in the same searches (DaRUS, WRAP).  
**Scope:** open NV-diamond magnetometry / ODMR / Ramsey experimental deposits with a DOI (or equivalent persistent identifier).  
**QuantumLens target schema:** `docs/validation.md` §3 (`quantumlens.trace.v1`) — dual-channel A/B schedule traces with timestamps, units, readings, device IDs, and optional reference-field rows.

## Compatibility verdict (read first)

**No surveyed public deposit is QuantumLens-compatible for hardware schedule validation.**

QuantumLens needs sequential dual-resonance **channel orders** (A/B samples inside blocks with `schedule_id`, `channel ∈ {A,B}`, wall-clock timestamps, reading units, and preferably a reference field). Public NV datasets are overwhelmingly:

- CW / pulsed ODMR spectra or imaging maps,
- Ramsey / Hahn-echo **coherence** curves (τ sweeps for \(T_2^*\) / \(T_2\)),
- figure-reproduction tables (sensitivity, noise spectra),
- or single-frequency Ramsey magnetometry without commanded A/B schedule metadata.

None provide dual-channel schedule blocks that can pass the ingest gates in `docs/validation.md` §3. Closest scientific neighbors are noted below as **context / partial reuse only** — never as QuantumLens experimental validation.

**Synthetic or model outputs from this repository (`runs/`, numerical figures) are not experimental data** and are excluded from this catalog.

**No partnerships, endorsements, or institutional affiliations are claimed.** Listings are third-party open deposits discovered by public search.

---

## Compatibility rubric

| Grade | Meaning |
| --- | --- |
| **Compatible** | Can populate `quantumlens.trace.v1` sample + run tables for A/B schedule comparison without inventing fields. |
| **Partial** | Real experimental NV/Ramsey/ODMR content useful for physics context or Phase B parameter *estimation ideas*; missing channel/schedule/reference fields required for QuantumLens ingest. |
| **Incompatible** | Wrong modality, unstructured media, figure-only exports, license/provenance blockers, or mixed sim/exp without separable schedule traces. |

---

## Catalog entries

### 1. Neu & Nimba — ELO diamond NV ODMR + Ramsey/echo (Zenodo)

| Field | Value |
| --- | --- |
| Title | Dataset for: Nitrogen-Vacancy Centers in Epitaxial Laterally Overgrown Diamond… |
| DOI | [10.5281/zenodo.14697917](https://doi.org/10.5281/zenodo.14697917) (concept DOI [10.5281/zenodo.14697916](https://doi.org/10.5281/zenodo.14697916)) |
| Host | Zenodo |
| License | CC BY 4.0 |
| Creators | Elke Neu; Oshnik Nimba |
| Published | 2025-01-20 |
| Hardware (from deposit) | Single-NV confocal-style ODMR and pulsed coherence on epitaxial laterally overgrown diamond; filenames encode MW frequency (≈2.74–2.80 GHz) and power (e.g. 0 dBm / −20…−25 dBm) |
| Contents inspected | ZIP with `Data/ODMR/` text spectra and `Data/…/Ramsey_*.txt`, `Spinecho_*.txt` |
| Units / columns (Ramsey sample) | CSV header `tau [ns],Data,Fit,Envelope` — free-evolution time in ns; `Data` are photon/PL counts (not SI field); fit/envelope are processed overlays |
| Missing for QuantumLens | `channel` A/B, `schedule_id`, block IDs, acquisition timestamps per sample, `device_id`, reading definition as dual-resonance lock-in/fit, reference magnetometer stream, switch/settling flags |
| Compatibility | **Partial** (excellent open Ramsey+ODMR raw-ish text; **not** schedule traces) |

### 2. Gentile / Santagati et al. — Ramsey magnetometry learning (Figshare)

| Field | Value |
| --- | --- |
| Title | Experimental Datasets |
| DOI | [10.6084/m9.figshare.7855118](https://doi.org/10.6084/m9.figshare.7855118) |
| Host | Figshare |
| License | **Not stated** in Figshare API metadata (`license` null as of 2026-12-20). Do not redistribute or re-license until clarified with depositors / Figshare terms. |
| Creators | Antonio A. Gentile; Raffaele Santagati; Simon Schmitt; Liam P. McGuinness |
| Related paper | Santagati et al., Phys. Rev. X 9, 021019 (2019); arXiv:1807.09753 |
| Hardware (from paper/deposit notes) | Room-temperature confocal NV; ≈450 G axial bias; 532 nm PL readout on APD; single-NV Ramsey at one MW frequency (N-15 polarized); Ulm / Jelezko-group setup |
| Contents inspected | `Experimental Dataset arXiv1807.09753.zip` with `.mat` / `.dat` Ramsey sweeps (including per-sweep storage), Rabi auxiliaries, polarized/unpolarized sets |
| Units | τ grids in ns–µs; PL signal / normalize channels (machine-learning magnetometry inputs). Field estimates discussed in µT in the paper — **not** dual-channel schedule logs |
| Missing for QuantumLens | Dual resonances A/B, schedule IDs, QuantumLens schema fields, stated open license in metadata |
| Compatibility | **Partial / blocked for redistribution** until license is confirmed; scientifically nearest large open Ramsey corpus, still **not** A/B schedule data |

### 3. Zhang — Subpicotesla ensemble magnetometry replication tables (DaRUS)

| Field | Value |
| --- | --- |
| Title | Replication Data for: Diamond magnetometry and gradiometry towards subpicotesla DC field measurement |
| DOI | [10.18419/darus-2817](https://doi.org/10.18419/darus-2817) |
| Host | DaRUS (University of Stuttgart) |
| License | CC BY 4.0 |
| Creator | Chen Zhang |
| Related paper | Phys. Rev. Applied 15, 064075 (2021) |
| Hardware / methods (metadata) | Ensemble NV magnetometry/gradiometry; CW / pulsed / CE ODMR; CE Ramsey; mixed **simulation and experiment** plot data |
| Contents | Spreadsheets / TSV per figure panel; MATLAB/Python helpers |
| Units (examples from deposit docs) | Sensitivity \(\eta\) in T/√Hz; fluorescence (normalized a.u.); Rabi frequency in Hz; laser power in mW; minimum detectable field in nT |
| Missing for QuantumLens | Separable dual-channel schedule time series; many panels are figure extracts and/or simulations — must not be labeled as QuantumLens experimental traces |
| Compatibility | **Incompatible** for ingest; **Partial** as literature sensitivity benchmarks only if each file’s sim vs exp provenance is checked |

### 4. Sengottuvel et al. — Microwave-free NV imaging magnetometry (Zenodo)

| Field | Value |
| --- | --- |
| Title | Dataset for “…Microwave-free imaging magnetometry with nitrogen-vacancy centers in nanodiamonds at near-zero field” |
| DOI | [10.5281/zenodo.14833488](https://doi.org/10.5281/zenodo.14833488) |
| Host | Zenodo |
| License | CC BY 4.0 |
| Creators | Saravanan Sengottuvel; Omkar Dhungel; Mariusz Mrózek; Adam Wojciechowski (deposit); paper also lists additional coauthors |
| Hardware | Wide-field, **microwave-free** nanodiamond NV imaging via near-zero-field cross-relaxation (Oct 2023–Mar 2024) |
| Contents | `.7z` of NumPy/CSV figure data + images (per README) |
| Units | Imaging magnetometry maps / derived arrays (see article Phys. Rev. Applied 23, 034001) |
| Missing for QuantumLens | No MW dual-resonance A/B hopping; not sequential schedule magnetometry |
| Compatibility | **Incompatible** (different sensing modality) |

### 5. Shonibare — “NV diamond magnetometer experiments” (Zenodo)

| Field | Value |
| --- | --- |
| Title | NV diamond magnetometer experiments |
| DOI | [10.5281/zenodo.13766213](https://doi.org/10.5281/zenodo.13766213) |
| Host | Zenodo |
| License | CC BY 4.0 |
| Creator | Oluwatayo Shonibare |
| Hardware | Not documented beyond title; archive is primarily RF-frequency-labeled PNG images |
| Contents inspected | Large ZIP of PNGs under `NV Diamond Images against RF Frequency/` (GHz filenames) — no tabular Ramsey/ODMR traces found in the listing inspected |
| Units | Image intensities; no declared SI field / channel schedule schema |
| Missing for QuantumLens | Structured readings, metadata, A/B channels, reference field, provenance card |
| Compatibility | **Incompatible** |

### 6. Shalev et al. — Hybrid NV–Rb magnetometry (Dryad)

| Field | Value |
| --- | --- |
| Title | Data from: Hybrid magnetometry using diamond nitrogen-vacancy centers and rubidium cells |
| DOI | [10.5061/dryad.g1jwstr8p](https://doi.org/10.5061/dryad.g1jwstr8p) |
| Host | Dryad |
| License | CC0 1.0 |
| Creators | Ittai Shalev; Kfir Levi; Rotem Malkinson; Amir Hen; Nir Bar-Gill; Liron Stern |
| Published | 2026-11-23 |
| Hardware | Bulk diamond NV vector sensing + micromachined Rb vapor-cell scalar magnetometer; electromagnet / permanent-magnet experiments |
| Contents (README) | MATLAB workspaces, CSV source_data for plots, provenance scripts, simulations |
| Units | Hybrid field magnitude/direction estimates; NV multi-axial + Rb scalar (see deposit README) |
| Missing for QuantumLens | Dual-resonance A/B **schedule** comparison; QuantumLens trace schema; login may be required for Dryad download |
| Compatibility | **Partial** (real magnetometry archive; wrong experiment design for V2 menus) |

### 7. Guo et al. — Photonic diamond chip ODMR / Ramsey figure data (Figshare / Cardiff)

| Field | Value |
| --- | --- |
| Title | Enhanced quantum magnetometry with a femtosecond laser-written integrated photonic diamond chip — dataset |
| DOI | [10.17035/cardiff.28796201](https://doi.org/10.17035/cardiff.28796201) |
| Host | Figshare (Cardiff Research Portal) |
| License | CC BY 4.0 |
| Creators | Yanzhao Guo; Giulio Coccia; Vinaya Kumar Kavatamane; et al. |
| Hardware | Laser-written waveguide diamond; ensemble NV; CW ODMR, pulsed ODMR, Rabi, FID/Ramsey-family, Hahn echo, relaxometry |
| Contents | Per-figure Excel sheets (PL maps, ODMR, coherence) |
| Units | PL rate (kHz) for maps; normalized ODMR / coherence amplitudes per figure notes |
| Missing for QuantumLens | A/B schedule blocks, timestamps, reference field stream for schedule RMSE |
| Compatibility | **Partial** (coherence characterization only) |

### 8. Patel et al. — Fiber-coupled ensemble ODMR magnetometer (WRAP)

| Field | Value |
| --- | --- |
| Title | Data for Subnanotesla magnetometry with a fiber-coupled diamond sensor |
| Persistent URL | [WRAP 141730](https://wrap.warwick.ac.uk/id/eprint/141730/) |
| Host | University of Warwick WRAP |
| License | CC BY 4.0 |
| Hardware | Fiber-coupled ensemble NV ODMR magnetometer; Picoscope voltage traces; on/off resonance and electronic-noise spectra |
| Contents | ZIP of CSV/MAT ODMR and sensitivity FFT files |
| Units | Voltage traces; sensitivity in pT/√Hz in the related paper |
| Missing for QuantumLens | Dual-channel schedules; QuantumLens schema |
| Compatibility | **Partial** (CW ODMR magnetometry noise context) |

### 9. AIP Figshare — MagPI portable ensemble magnetometer collection

| Field | Value |
| --- | --- |
| Title | High dynamic-range and portable magnetometer using ensemble nitrogen-vacancy centers in diamond |
| Collection DOI | [10.60893/figshare.rsi.c.7296703](https://doi.org/10.60893/figshare.rsi.c.7296703) |
| Host | AIP Figshare |
| Notes | Journal collection / supplementary materials for a closed-loop ensemble ODMR magnetometer (~10 nT/√Hz class). Not a QuantumLens schedule corpus. |
| Compatibility | **Incompatible** for ingest (supplementary article materials; no A/B schedule schema) |

---

## Explicit non-findings

| Query intent | Result |
| --- | --- |
| Dual-resonance **A/B schedule** time series with reference field | **Not found** in Zenodo / Figshare / Dryad searches |
| Public deposit labeled for QuantumLens / minimax-regret NV scheduling | **Not found** |
| Quantum Village Uncut Gem open **experimental** Ramsey/schedule dataset | **Not found** (open hardware/firmware exist; see `experimental_protocol.md` — no endorsement) |

---

## How to use this catalog ethically

1. Cite DOIs and respect licenses (especially the Santagati Figshare deposit with **unset** license metadata).
2. Never relabel coherence curves, imaging maps, or figure CSVs as QuantumLens hardware validation.
3. Never mix repository **model predictions** (`runs/*/summary.json`, regret tables) into experimental catalogs.
4. If a future deposit meets the schema, add a new row here and re-grade it before any “experimental validation” claim.

## Search notes (reproducibility)

Representative queries: `NV Ramsey dataset`, `nitrogen-vacancy magnetometry Zenodo`, `ODMR Ramsey Dryad`, `Figshare NV Ramsey experimental`, `dual resonance NV schedule data`. Hits were screened against the QuantumLens schema; deposits without DOIs or without experimental NV content were omitted.
