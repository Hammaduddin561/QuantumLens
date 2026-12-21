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
