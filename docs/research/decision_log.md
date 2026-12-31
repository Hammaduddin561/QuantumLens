# QuantumLens V3 — Decision log

Append-only research decisions. Prefer short, dated entries with rationale and consequences.

---

## Milestone 1 — Audit + V2 reproduction (2026-12-20)

### D1.1 — V2 baseline

- **Decision:** Keep the V2 numerical release as the stable baseline for Milestone 1 documentation and reproduction checks.
- **Rationale:** A fixed baseline makes numerical comparisons reproducible and prevents silent drift in the reported reference values.
- **Consequence:** Milestone 1 documents are recorded alongside the V2 package, configuration, tests, and validation notes.

### D1.2 — Preserve V2 public API

- **Decision:** Treat `quantumlens` 0.2.0 CLI (`reproduce` / `sweep` / `recommend`) and library modules as the stable baseline. Milestone 1 performs audit + reproduction only — no unnecessary rewrites.
- **Rationale:** acceptance reference values already pass; rewriting would risk silent numerical drift.
- **Consequence:** Future V3 features should add modules/configs or versioned entry points rather than breaking V2 commands.

### D1.3 — Normative reproduction path

- **Decision:** Accept the package CLI, `tests/`, and `_verify_independent.py` as the normative V2 reproduction path.
- **Rationale:** Independently computed objectives match reference targets within ~`1e-15` (≪ `1e-8`); combinatorial fixtures match (924 / 42 / 427350 / 12).
- **Consequence:** Reproduction uses the installable package, `configs/v2.toml`, the test suite, and the independent verifier.

### D1.4 — Numerical acceptance

- **Decision:** Keep absolute tolerance `1e-8` on raw regret ratios; report percentages to four decimals for human comparison with the study specification.
- **Observed:** fixed 47.8576%, exact pair 12.0573%, naive 90.5898%, bounded 26.5024%; `checks_pass=True`; pytest 34 passed.
- **Consequence:** Any later algorithmic change that moves these beyond `1e-8` must be explained in this log and in `docs/research/v2_reproduction.md` (or a successor).

---

## Menu size study (2026-12-29)

### D2.1 — Exact menus of any size

- **Decision:** Add `menus.py` and the `menu-size` command. The V2 pair search and its outputs are unchanged.
- **Rationale:** Gap H asks whether two presets are justified. Bisection with exact set cover answers this without enumerating menus.
- **Observed (`h=0.2`, `r=1`):** 47.86%, 26.50%, 17.52%, 15.82%, 15.46% for one to five presets; five reach the unrestricted floor.
- **Consequence:** Two presets remain the V2 case study, but are not the point of diminishing returns at radius 1.

### D2.2 — Acceptance targets apply only to the reference study

- **Decision:** `reproduce` reports `checks_pass` as `null` and exits 0 when the configuration differs from the reference instance.
- **Rationale:** The targets are defined at `h=0.2`, `r=1` on the V2 grid. Any other valid configuration was previously reported as a failure.
- **Consequence:** Automation must test `checks_pass is True`, as CI already does.

---

## Stress tests (2026-12-29)

### D3.1 — Report estimator results under two oracles

- **Decision:** Report tuned-weight results against both the V2 oracle and the best linear estimator.
- **Rationale:** The claim that one tuned schedule beats every OLS menu holds only on the linear oracle. On the V2 oracle it fails at `h=0.2`, radius 1.
- **Consequence:** The supported claim is that tuned pairs beat OLS pairs in all 18 cases tested.

### D3.2 — Keep OLS as the V2 default

- **Decision:** Tuned weights live in `robust_weights.py` behind the `robust` extra. V2 commands and values are unchanged.
- **Consequence:** Making tuned weights the main method would be a V3 decision.

### D3.3 — Do not claim the menu concept as novel

- **Decision:** Cite K-adaptability and trend-free run orders as the nearest precedents.

---

## Joint design (2026-12-30)

### D4.1 — Add joint schedule and weight design

- **Decision:** Add `design.py` and the `design` command. V2 commands and values are unchanged.
- **Observed (`h=0.2`, `r=1`, V2 oracle):** 15.93%, 9.02%, 4.83% for one to three schedules, against 47.86%, 26.50%, 17.52% with OLS.
- **Consequence:** Under a wrong model the joint pair still beat the OLS pair in all ten changed scenarios, but its margin is smallest for slow settling and small disturbances.

### D4.2 — Add hardened design and correct D4.1

- **Decision:** `design` can also protect against noise correlation and a second-sample transient. Both default to zero.
- **Correction:** D4.1 says the joint pair beat the OLS pair in all changed scenarios. Under a harder one added since (second-sample transient equal to the first) it does not: 56.25% against 55.21%.
- **Consequence:** The choice between plain and hardened designs needs measured noise correlation and settling.

### D4.3 — Check joint design at longer blocks

- **Observed:** For `n=12` to `20`, joint menus of one to three schedules have lower worst-case regret than OLS menus of the same size (V2 oracle, `h=0.2`, `r=1`).
- **Decision:** Keep the cloud script outside the package and its dependencies.

### D4.4 — Add a CUDA solver

- **Decision:** Add `batch.py` and `design --device cuda` behind the `gpu` extra. The CPU path stays the default.
- **Reason:** Clarabel solves one problem per call and cannot use a GPU, so the search needed a batched solver.
- **Consequence:** CI tests the solver with NumPy only. The CUDA path needs a manual check after changes to `batch.py`.

### D4.5 — Report the price of protection

- **Observed:** Protection up to 0.2 costs 1.2 percentage points under the V2 assumptions and lowers the worst case at level 0.6 by about 12.
- **Decision:** Keep protection off by default so `design` still matches the reported values. State the trade-off in the README.

### D4.6 — Add 1/f noise and bench conversions

- **Reason:** Published NV sensors report 1/f noise at low frequency, which AR(1) correlation does not describe.
- **Observed:** With pure 1/f noise the joint pair is slightly worse than one OLS schedule (39.56% against 39.07%). A pair designed for it has 18.17%.
- **Decision:** Add `--max-flicker`, off by default, and `physical.py` to convert filter settings and temperature drift to model parameters.
- **Consequence:** An Allan deviation record is now the first thing to ask of a lab.
