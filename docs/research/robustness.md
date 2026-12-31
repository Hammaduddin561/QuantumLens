# Stress tests of the V2 conclusions

Addresses Gaps C and E in [`research_gap.md`](research_gap.md). All values are
**numerical model predictions**, not sensor readings.

```bash
pip install -e ".[experiments]"
python scripts/experiments/robustness.py --out runs/robustness --figures docs/figures
```

Unless stated otherwise: `n=12`, `h=0.2`, radius 1.

## 1. Estimator weights (Gap E)

V2 fixes ordinary least-squares (OLS) weights. Any weights that cancel offset and
slope and are unbiased for the contrast are also valid. `robust_weights.py` finds
the ones with the smallest worst-case RMSE for each schedule and cell, in the
tradition of minimax linear estimation [@SacksYlvisaker1978; @Donoho1994].
The weights are chosen from the calibration estimate and applied after
acquisition, so they need no extra stored schedule.

Worst-case regret depends on the oracle it is measured against:

- **V2 oracle:** the best OLS schedule in each cell, as in V2.
- **Linear oracle:** the best schedule and weights in each cell. It is up to 36%
  better than the V2 oracle (median over cells 2%).

| Schedules stored | V2 oracle, OLS | V2 oracle, tuned | Linear oracle, OLS | Linear oracle, tuned |
| --- | ---: | ---: | ---: | ---: |
| 1 (best) | 47.86% | 20.38% | 57.11% | 27.75% |
| 2 (best) | 26.50% | 9.52% | 42.77% | 20.37% |
| 3 (best) | 17.52% | 6.31% | 41.13% | 18.90% |
| V2 Menu B | 26.50% | 12.87% | 55.88% | 25.37% |

![Effect of estimator weights](../figures/fig_estimator_vs_menu.png)

**What holds in every case tested** (`h` in 0, 0.2, 0.5; radius 0, 1, 2; both
oracles): the best tuned pair beats the best OLS pair.

**What does not:** one tuned schedule does not always beat the best OLS pair. It
does so in all nine cases on the linear oracle, but on the V2 oracle it loses at
radius 0 and at `h=0.5`, radius 1 (22.45% against 21.18%). Nor does it match the
full OLS menu on the V2 oracle at `h=0.2`, radius 1 (20.38% against 15.46%).

**Without any calibration**, one schedule (`ABBAABBAABBA`) with a single tuned
weight vector reaches 29.81% on the V2 oracle, against 47.86% for the best fixed
OLS schedule and 26.50% for the calibrated OLS pair.

Implication: the V2 benefit of a second schedule is measured with an estimator
that leaves most of the available improvement unused. A schedule study should
state its estimator and include tuned weights as a baseline.

## 2. True parameters between grid nodes (Gap C)

V2 checks regret only at grid nodes. Costs increase in both parameters, which
gives certified bounds over the continuous box around each estimate. For the
optimal menus of every size at radius 1 and 2, regret over the box exceeds the
grid value by at most `1e-4` (0.01 percentage points).

The V2 guarantee therefore extends to true values anywhere in the box. The
*estimate* must still be a grid node. This check covers OLS menus only.

## 3. Average and distributionally robust error (Gap C)

The maximum over a neighbourhood is replaced by the conditional value at risk
(CVaR) [@RockafellarUryasev2002] with the true cell uniform on the neighbourhood.
This equals the worst expected regret over distributions whose density relative
to uniform is at most `1/(1-alpha)`, so it is a simple distributionally robust
model. `alpha=0` is the average and `alpha=1` is V2. The menu is re-optimized for
each `alpha`, and the maximum over estimate cells is kept.

| Presets | alpha = 0 | 0.5 | 0.8 | 1 (V2) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24.43% | 36.82% | 47.86% | 47.86% |
| 2 | 10.84% | 19.08% | 24.99% | 26.50% |
| 3 | 6.13% | 10.07% | 15.53% | 17.52% |
| 4 | 4.97% | 9.41% | 12.75% | 15.82% |
| 5 | 3.48% | 6.91% | 11.51% | 15.46% |

Expected regret is well below the worst case, but the shape is the same: the
second and third presets bring most of the gain.

## 4. Block length

| Presets | n = 6 | 8 | 10 | 12 | 14 | 16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.65% | 29.73% | 41.93% | 47.86% | 54.68% | 57.49% |
| 2 | 19.18% | 23.32% | 20.63% | 26.50% | 34.78% | 31.70% |
| 3 | 17.98% | 14.46% | 16.32% | 17.52% | 23.54% | 21.60% |
| Smallest menu matching all schedules | 3 | 4 | 4 | 5 | 4 | 5 |

Three to five presets match the full menu at every length tested. The
`(K, R)` grid is the same per-sample grid throughout. Lengths 18 and 20, with joint
design, are in [`joint_design.md`](joint_design.md).

## Checks

- Each weight problem is convex; the largest duality gap is below `2e-8` on the
  squared cost.
- `tests/test_robust_weights.py` checks feasibility, local optimality, recovery of
  OLS without disturbances, and agreement with a simulated RMSE.
- `tests/test_uncertainty.py` checks the off-grid bounds against dense sampling.

## Limits

- Tuned weights are taken from the 42 cell-optimal vectors plus OLS, so tuned
  regrets are upper bounds. [`joint_design.md`](joint_design.md) removes this
  restriction and tests the policies under a wrong model.
- Tuning needs `K` and `R` in units of the noise level. V2 selection needs the same
  information, but weights are only as good as the disturbance model.
- White noise, one-sample transients and equal channel gains are assumed here.
  `joint_design.md` relaxes the first two.
