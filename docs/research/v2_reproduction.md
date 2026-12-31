# V2 reproduction (Milestone 1)

Date: 2026-12-20  
Package: `quantumlens` 0.2.0  
Environment: Python 3.12.3, NumPy 2.5.5, pytest (dev extra)  
Config: `configs/v2.toml` (`n=12`, `dead_time=0.2`, default radius 1)

All values below are **numerical model predictions**, not sensor readings.

> This is a dated record of Milestone 1. Commands and studies added later are
> described in the [README](../../README.md), [`menu_size.md`](menu_size.md),
> [`robustness.md`](robustness.md) and [`joint_design.md`](joint_design.md). The V2
> values below have not changed.

## Commands

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m quantumlens reproduce --config configs/v2.toml --out runs/base
python -m quantumlens sweep --config configs/v2.toml --out runs/sensitivity
python -m quantumlens recommend --config configs/v2.toml --kappa 0.2 --rho 0.4
python -m pytest -q
```

## Combinatorial fixtures

| Check | Expected | Observed |
| --- | ---: | ---: |
| Balanced schedules (`n=12`) | 924 | 924 |
| Grid cells (`6×7`) | 42 | 42 |
| Unordered pairs incl. self-pairs | 427350 | 427350 |
| Sensitivity configs (`3×4`) | 12 | 12 |

## Primary objectives (`h=0.2`)

Tolerance: absolute `1e-8` on raw regret ratios (see `docs/validation.md`). Percentages are `100 × ratio`.

| Objective | Reference ratio | Reference % | Computed ratio | Computed % | \|Δ\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best fixed V1 (radius 1) | `0.4785762968434992` | ~47.8576% | `0.4785762968434986` | 47.8576% | `6.661e-16` |
| Exact-calibration pair (`r=0`) | `0.12057316124540662` | ~12.0573% | `0.1205731612454073` | 12.0573% | `6.661e-16` |
| Bounded / robust pair V2 (`r=1`) | `0.2650237532303543` | ~26.5024% | `0.2650237532303554` | 26.5024% | `1.110e-15` |
| Naive: Menu P + point selector @ true `r=1` | `0.905898465155844` | ~90.5898% | `0.9058984651558446` | 90.5898% | `5.551e-16` |

`reproduce` reported `checks_pass=True`. Unrestricted lower bound at `r=1`: `0.15461173750646462` (~15.4612%), consistent with the expected value of about 15.46%.

PAPER reference menus recovered as optimal pairs:

- Exact (`r=0`): `AABBBBAAAABB`, `ABAABBAABBAB`
- Bounded (`r=1`): `AABBBAAABBBA`, `ABBAABABBAAB`
- Fixed ABBA regret equals optimized fixed V1 at this grid: `ABBAABBAABBA`

## Sensitivity sweep (`dead ∈ {0, 0.2, 0.5}` × `radius ∈ {0, 1, 2, 6}`)

| h | r | fixed % | pair % | unrest % |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0 | 47.1450 | 12.5152 | 0.0000 |
| 0.0 | 1 | 47.1450 | 27.8927 | 15.3344 |
| 0.0 | 2 | 47.1450 | 32.8148 | 32.8148 |
| 0.0 | 6 | 47.1450 | 47.1450 | 47.1450 |
| 0.2 | 0 | 47.8576 | 12.0573 | 0.0000 |
| 0.2 | 1 | 47.8576 | 26.5024 | 15.4612 |
| 0.2 | 2 | 47.8576 | 33.4910 | 33.4910 |
| 0.2 | 6 | 47.8576 | 47.8576 | 47.8576 |
| 0.5 | 0 | 49.8582 | 11.2195 | 0.0000 |
| 0.5 | 1 | 49.8582 | 21.1815 | 15.0020 |
| 0.5 | 2 | 49.8582 | 35.1144 | 35.1144 |
| 0.5 | 6 | 49.8582 | 49.8582 | 49.8582 |

Monotonicity in radius at fixed `h` holds for V1 / V2 / V∞. At full-grid radius 6, V1 = V2 = V∞.

## pytest

```text
34 passed in ~1.4s
```

Suite covers n=4 hand checks, affine rejection, neighborhoods, menu/optimization, CLI smoke, invalid configs, n=12 combinatorial + reference oracles, and independent-verifier cross-check (`_verify_independent.py` vs primary path within `1e-8`).

## Discrepancies

**None material.** All primary reference oracles agree within float64 roundoff (~`1e-15` … `1e-16`), far below the `1e-8` acceptance tolerance. Percentage round-trips match the Milestone 1 reference strings (~47.8576%, ~12.0573%, ~90.5898%, ~26.5024%).

### Known non-blocking gaps (not numerical failures)

1. **Reproduction route.** Reproduction relies on the installable package, `configs/v2.toml`, the independent verifier, and the reference oracles documented in `docs/validation.md`.
2. **Licensing.** Code is covered by the root Apache License 2.0 file, and documentation and figures are covered by `docs/LICENSE` under CC BY 4.0.
3. **`runs/` artifacts are gitignored**; local reproduce and sweep outputs are regenerated on demand.

## Public API preserved

Milestone 1 did not change package modules. CLI surface remains:

- `python -m quantumlens reproduce|sweep|recommend`
- Immutable defaults in `configs/v2.toml`
- Library modules under `src/quantumlens/` (schedules, estimators, risk, neighborhood, optimization, reporting, config)
