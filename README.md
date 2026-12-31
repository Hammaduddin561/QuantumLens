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
recommended pair of schedules. These figures are model predictions from a
normalised linear measurement model. They are not sensor readings, and
relative regret is not a magnetic field error.

### How many presets are worth storing?

`menu-size` finds the exact optimal menu for each number of stored
schedules. At $h = 0.2$ and radius $1$:

| Presets stored | Worst case relative regret |
| ---: | ---: |
| 1 | $47.86\%$ |
| 2 | $26.50\%$ |
| 3 | $17.52\%$ |
| 4 | $15.82\%$ |
| 5 | $15.46\%$ |
| all 924 | $15.46\%$ |

A third preset removes most of the remaining gap, and five presets match
storing every schedule. See `docs/research/menu_size.md`.

### How much depends on the estimator?

V2 analyses every schedule with least-squares weights. Weights tuned to the
calibration estimate need no extra stored schedule. With the V2 pair unchanged,
they lower worst case regret from $26.50\%$ to $12.87\%$ in the same model.
Designing schedules and weights together with `design` gives:

| Schedules stored | Least squares (V2) | Joint design |
| ---: | ---: | ---: |
| 1 | $47.86\%$ | $15.93\%$ |
| 2 | $26.50\%$ | $9.02\%$ |
| 3 | $17.52\%$ | $4.83\%$ |

Regret here is measured against the best least-squares schedule, as in V2. The
advantage shrinks when noise is correlated or settling is slow;
`--max-noise-correlation` and `--max-transient-tail` protect against that, at the
cost of higher regret when the V2 assumptions hold. See
`docs/research/joint_design.md` and `docs/research/robustness.md`.

A little protection is cheap. Covering noise correlation and slow settling up to
0.2 raises regret for the joint pair from $9.02\%$ to $10.19\%$ when the V2
assumptions hold. If both true values can reach 0.6, it lowers the worst case
found from $42.10\%$ to $29.92\%$.

Published NV sensors often show 1/f noise at low frequency. With pure 1/f noise the
joint pair has $39.56\%$ regret and the V2 pair $51.56\%$; a pair designed with
`--max-flicker 1` has $18.17\%$, at a cost of $17.02\%$ with white noise. See
`docs/research/physical_mapping.md` for how filter settings and temperature drift
map to the model.

### Does it hold for longer blocks?

Worst case regret with two stored schedules, against the V2 reference:

| Block length $n$ | Balanced schedules | Least squares | Joint design |
| ---: | ---: | ---: | ---: |
| 12 | 924 | $26.50\%$ | $9.02\%$ |
| 14 | 3,432 | $34.78\%$ | $10.45\%$ |
| 16 | 12,870 | $31.70\%$ | $7.55\%$ |
| 18 | 48,620 | $29.19\%$ | $6.79\%$ |
| 20 | 184,756 | $27.30\%$ | $7.22\%$ |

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
  independent bounded disturbances. Noise correlation and settling have not been
  measured, and the best design depends on them. See `docs/validation.md` for the full
  list and for a proposed hardware protocol.
4. V3 Milestone 1 documents in this repository cover the literature review
  and a survey of open experimental datasets. No public dataset was found
  to be compatible with schedule validation, and none is presented as
  experimental validation.

## Installation

Requirements: Python 3.11 or later, and NumPy. The `robust` extra adds
Clarabel and SciPy for the tuned estimator weights. The `gpu` extra adds CuPy for
NVIDIA GPUs with CUDA 13.

```bash
git clone https://github.com/Hammaduddin561/QuantumLens.git
cd QuantumLens
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,robust]"
```

On Windows, the activation command is `.venv\Scripts\activate`.

### GPU

```bash
pip install -e ".[gpu]"
python -m quantumlens design --device cuda --oracle v2 --out runs/design
```

The GPU pays off for long blocks: on one A100, the search takes about 10 seconds
at $n = 16$ and 3 minutes at $n = 20$. At $n = 12$ a CPU is enough, because
starting up CUDA took about 28 seconds. Results match the CPU solver within
$2 \times 10^{-7}$.

## Usage

```bash
python -m quantumlens reproduce --config configs/v2.toml --out runs/base
python -m quantumlens sweep --config configs/v2.toml --out runs/sensitivity
python -m quantumlens menu-size --config configs/v2.toml --out runs/menu_size
python -m quantumlens design --config configs/v2.toml --out runs/design --oracle v2
python -m quantumlens recommend --config configs/v2.toml --kappa 0.2 --rho 0.4
python -m pytest -q
```

| Command | Description |
| --- | --- |
| `reproduce` | Runs the V2 study and writes `summary.json`, `policy.csv`, `designs.csv`, and `comparison.md` to the output directory. Exits with a nonzero status if the acceptance checks fail. The checks are skipped, and reported as `n/a`, when the configuration differs from the reference study. |
| `sweep` | Evaluates dead times 0, 0.2, 0.5 and radii 0, 1, 2, 6, and writes `sensitivity.csv` and `summary.json`. |
| `menu-size` | Finds the optimal menu for 1, 2, 3, ... presets at each radius, stopping when a larger menu cannot help or at `--max-size`. Writes `menu_size.csv` and `summary.json`. |
| `design` | Designs stored schedules and estimator weights together, and writes `design_policy.csv` with the schedule and weights for every grid cell. Needs the `robust` extra. `--oracle v2` measures regret as V2 does; the default compares with the best linear estimator. `--device cuda` runs the search on an NVIDIA GPU. |
| `recommend` | Prints the selected schedule and the worst case relative regret bound for one grid cell. Inputs outside the grid are rejected. `--menu-size` sets the number of stored presets (default 2). |

Experiment figures require the optional dependencies:

```bash
pip install -e ".[experiments]"
python scripts/experiments/run_all.py
python scripts/experiments/robustness.py --out runs/robustness
python scripts/experiments/misspecification.py --out runs/misspecification
python scripts/experiments/protection.py --out runs/protection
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
| `scripts/experiments/` | Sweep, ablation, robustness, block length, and figure scripts |

## License

Code in this repository is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). See [`LICENSE`](LICENSE) for the full text.

Documentation and figures are licensed under the [Creative Commons
Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [`docs/LICENSE`](docs/LICENSE) for details.
