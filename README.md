# QuantumLens

Minimax regret measurement scheduling for dual resonance NV diamond
magnetometry under calibration uncertainty.

Version 0.2.0 is a numerical study. It contains an installable Python
package, a command line interface, a validation suite, and the figures and
documents from the study. No hardware results are included.

## Overview

A dual resonance NV sensor estimates the magnetic field from two readout
channels. In practice the calibration of those channels is never exact, and
a measurement schedule that is optimal under perfect calibration can perform
poorly once the calibration drifts.

QuantumLens addresses this with a simplified two channel model. Schedules
are selected to minimise the worst case relative regret over a bounded set
of calibration errors. The V2 study uses $n = 12$ time slots, a dead time of $h = 0.2$,
$924$ candidate schedules, and $42$ grid cells.

## Key result

Under the study settings, the worst case relative regret falls from
$47.86\%$ for the best fixed schedule to $26.50\%$ for the
recommended schedule. These figures are model predictions from a
normalised linear measurement model. They are not sensor readings, and
relative regret is not a magnetic field error.

## Formulation

Let $C[s, p]$ be the modelled cost of schedule $s$ in operating cell $p$.
Relative regret compares each schedule with the best schedule for the same
cell:

$$L[s, p] = \frac{C[s, p]}{\min_{s'} C[s', p]} - 1$$

Calibration uncertainty is handled through a neighbourhood $N(q)$ around
each estimated cell $q$. The robust envelope of a schedule is its worst
regret inside that neighbourhood:

$$E[s, q] = \max_{p \in N(q)} L[s, p]$$

The fixed schedule objective then chooses the schedule with the smallest
worst case envelope:

$$\min_{s} \max_{q} E[s, q]$$

The order matters. The per cell minimum is taken first, and the maximum
over the neighbourhood second. Swapping them gives a different quantity.

## Scope and limitations

1. Results are numerical only. No physical sensor has been tested.
2. The model is not a full NV simulator. Spin Hamiltonian dynamics, photon
  detection, and optical readout are outside its scope.
3. Modelling assumptions include a static field, equal channel gains, and
  independent bounded disturbances. See `docs/validation.md` for the full
  list and for a proposed hardware protocol.
4. V3 Milestone 1 documents in this repository cover the literature review
  and a survey of open experimental datasets. No public dataset was found
  to be compatible with schedule validation, and none is presented as
  experimental validation.

## Installation

Requirements: Python 3.11 or later, and NumPy.

```bash
git clone https://github.com/Hammaduddin561/QuantumLens.git
cd QuantumLens
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows, the activation command is `.venv\Scripts\activate`.

## Usage

```bash
python -m quantumlens reproduce --config configs/v2.toml --out runs/base
python -m quantumlens sweep --config configs/v2.toml --out runs/sensitivity
python -m quantumlens recommend --config configs/v2.toml --kappa 0.2 --rho 0.4
python -m pytest -q
```

| Command | Description |
| --- | --- |
| `reproduce` | Runs the V2 study and writes `summary.json`, `policy.csv`, `designs.csv`, and `comparison.md` to the output directory. Exits with a nonzero status if the acceptance checks fail. |
| `sweep` | Evaluates dead times 0, 0.2, 0.5 and radii 0, 1, 2, 6, and writes `sensitivity.csv` and `summary.json`. |
| `recommend` | Prints the selected schedule and the worst case relative regret bound for one grid cell. Inputs outside the grid are rejected. |

Experiment figures require the optional dependencies:

```bash
pip install -e ".[experiments]"
python scripts/experiments/run_all.py
```

## Validation

The test suite checks the model against fixed acceptance values at dead
time $h = 0.2$, with an absolute tolerance of $10^{-8}$.

| Case | Raw regret ratio | As a percentage |
| --- | ---: | ---: |
| Best fixed schedule, $r = 1$ | $0.4785762968434992$ | $47.8576\%$ |
| Exact calibration pair, $r = 0$ | $0.12057316124540662$ | $12.0573\%$ |
| Bounded pair, $r = 1$ | $0.2650237532303543$ | $26.5024\%$ |
| Menu with point selector, true $r = 1$ | $0.905898465155844$ | $90.5898\%$ |

An independent implementation in `src/quantumlens/_verify_independent.py`
recomputes gains, regret, and envelopes without sharing the main risk
module. The tests compare both implementations. The model is deterministic
and uses float64 arithmetic throughout, so results reproduce exactly under
the same configuration.

## Repository structure

| Path | Contents |
| --- | --- |
| `configs/v2.toml` | Study configuration: grid, menus, and search limits |
| `src/quantumlens/` | Python package and command line interface |
| `tests/` | Validation and regression tests |
| `docs/validation.md` | Numerical checks and proposed hardware protocol |
| `docs/figures/` | Figures from the study |
| `docs/research/` | Literature review and research notes |
| `docs/data/` | Experimental data survey and requirements |
| `scripts/experiments/` | Sweep, ablation, and figure scripts |

## License

Code in this repository is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). See [`LICENSE`](LICENSE) for the full text.

Documentation and figures are licensed under the [Creative Commons
Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [`docs/LICENSE`](docs/LICENSE) for details.
