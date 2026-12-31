# Joint design of schedules and weights

Extends [`robustness.md`](robustness.md). All values are **numerical model
predictions**, not sensor readings. Settings: `n=12`, `h=0.2`, radius 1.

## Method

`robustness.md` picks weights from a table of 43 candidates. Here the weights for
each schedule and estimate cell are optimized directly for the whole
neighbourhood, as a second-order cone program. The result is an envelope over
schedules and cells, so the exact menu search from
[`menu_size.md`](menu_size.md) applies unchanged. Schedules and weights are then
jointly optimal within the model and grid.

```bash
pip install -e ".[robust]"
python -m quantumlens design --menu-size 2 --out runs/design
python scripts/experiments/misspecification.py --out runs/misspecification
```

`design_policy.csv` lists, for each estimate cell, the schedule to run and the
weights to apply to its readings.

## Results

| Schedules stored | V2 oracle, OLS | V2 oracle, joint | Linear oracle, OLS | Linear oracle, joint |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.86% | 15.93% | 57.11% | 27.65% |
| 2 | 26.50% | 9.02% | 42.77% | 15.67% |
| 3 | 17.52% | 4.83% | 41.13% | 15.33% |

The V2 oracle is the best OLS schedule per cell; the linear oracle is the best
schedule and weights per cell. One jointly designed schedule comes close to
storing all 924 schedules with OLS weights on the V2 oracle (15.46%), but does
not beat it.

## When the model is wrong

Policies are designed under the V2 assumptions (V2 oracle) and evaluated under
different true conditions. Regret is against the best OLS schedule *for the true
conditions*.

| True conditions | OLS, 1 | Joint, 1 | OLS pair | Joint pair | Hardened pair | 1/f pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| As designed | 47.86% | 15.93% | 26.50% | 9.02% | 21.77% | 17.02% |
| Noise correlation 0.3 | 39.33% | 24.95% | 34.46% | 22.57% | 22.68% | 17.96% |
| Noise correlation 0.6 | 47.76% | 36.29% | 55.51% | 42.10% | 24.46% | 21.12% |
| Noise correlation 0.8 | 52.81% | 45.16% | 66.65% | 51.31% | 27.92% | 25.80% |
| Second-sample transient 0.3 | 64.53% | 32.83% | 33.28% | 21.55% | 21.77% | 39.38% |
| Second-sample transient 0.6 | 79.97% | 52.84% | 40.78% | 36.29% | 24.46% | 65.29% |
| Second-sample transient 1.0 | 98.12% | 79.70% | 55.21% | 56.25% | 29.85% | 99.35% |
| Correlation and tail both 0.3 | 45.00% | 24.95% | 34.46% | 22.57% | 22.68% | 20.67% |
| Correlation and tail both 0.6 | 50.98% | 36.29% | 55.51% | 42.10% | 24.29% | 34.61% |
| 1/f noise share 0.25 | 31.04% | 19.29% | 27.21% | 8.32% | 20.51% | 14.93% |
| 1/f noise share 0.5 | 33.63% | 23.62% | 29.51% | 15.94% | 21.32% | 15.89% |
| 1/f noise share 1.0 | 39.07% | 38.31% | 51.56% | 39.56% | 32.49% | 18.17% |
| K and R 1.5x larger | 77.53% | 18.01% | 41.79% | 10.84% | 25.61% | 27.20% |
| K and R 2x larger | 99.98% | 20.53% | 55.48% | 14.06% | 32.05% | 39.07% |
| K and R 4x larger | 150.99% | 35.11% | 88.76% | 31.69% | 57.09% | 73.57% |
| K 2x larger | 46.59% | 26.31% | 41.20% | 16.03% | 23.90% | 20.63% |
| R 2x larger | 113.50% | 26.26% | 64.45% | 21.77% | 39.11% | 46.33% |
| K and R 2x smaller | 19.12% | 18.12% | 13.69% | 11.72% | 24.55% | 18.68% |

The second-sample transient is relative to the first. The 1/f share is the part of
the one-reading Allan variance due to 1/f noise.

- The joint pair beats the OLS pair in every row but one: with a second-sample
  transient as large as the first, it is slightly worse (56.25% against 55.21%).
- Underestimated disturbances are where it helps most.
- Its advantage shrinks with correlated noise and slow settling. From noise
  correlation 0.6, one joint schedule does better than two.
- Dense sampling between grid nodes gives the same regrets as the nodes. This is
  a sampled check, not a certified bound.

## Hardened design

The *hardened pair* is designed for noise correlation and second-sample
transient at every combination of 0 and 0.6, not only for the V2 assumptions:

```bash
python -m quantumlens design --oracle v2 --out runs/hardened \
  --max-noise-correlation 0.6 --max-transient-tail 0.6
```

- **Benefit:** it stays at or below 24.46% in the tested conditions within that
  range, where the joint pair reaches 42.10%. Beyond it (correlation 0.8 or
  transient 1.0) it stays below 30%.
- **Cost:** when the V2 assumptions hold, regret is 21.77% instead of 9.02%.
- **It does not protect against everything.** It is worse than the joint pair in
  every row where only `K` or `R` is wrong, and worse than the OLS pair when both
  are 2x smaller than assumed.

Which design is better therefore depends on measured noise correlation and
settling. If both are small, use the plain joint design.

### 1/f noise

Published NV sensors show 1/f noise at low frequency (see
[`physical_mapping.md`](physical_mapping.md)), which a short-range correlation
does not describe. The *1/f pair* is designed for both white and pure 1/f noise:

```bash
python -m quantumlens design --oracle v2 --max-flicker 1 --out runs/flicker
```

- With pure 1/f noise it has 18.17% regret. The joint pair has 39.56%, slightly
  worse than a single OLS schedule (39.07%), and the V2 pair 51.56%.
- With white noise it costs 17.02% instead of 9.02%.
- Up to a 1/f share of 0.5, the plain joint pair does about as well or better.
- It gives no protection against slow settling: 65.29% at a tail of 0.6.

### How much protection to buy

This table covers noise correlation and slow settling, not 1/f noise.


Each row is one pair designed for correlation and tail up to the given level.
Each column is its worst regret when both true values lie between 0 and that
level (a 4 x 4 grid of sampled values, not a certified bound).

| Protected up to | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9.02% | 12.78% | 16.99% | 22.57% | 30.07% | 36.60% | 42.10% |
| 0.1 | 9.56% | 10.92% | 16.22% | 25.21% | 34.25% | 42.26% | 48.56% |
| 0.2 | 10.19% | 10.99% | 12.63% | 17.67% | 23.26% | 27.70% | 29.92% |
| 0.3 | 15.60% | 15.60% | 15.60% | 16.69% | 21.61% | 25.21% | 27.75% |
| 0.4 | 17.85% | 17.85% | 17.98% | 18.30% | 20.68% | 24.13% | 27.72% |
| 0.5 | 16.34% | 18.11% | 19.70% | 21.06% | 22.20% | 23.24% | 25.79% |
| 0.6 | 21.77% | 21.77% | 21.77% | 22.68% | 23.42% | 24.14% | 24.46% |

Protection up to 0.2 is cheap: regret under the V2 assumptions rises from 9.02%
to 10.19%, and at level 0.6 it falls from 42.10% to 29.92%. The benefit is not
monotone: protection up to 0.1 is worse than none from level 0.3 on.

```bash
python scripts/experiments/protection.py --out runs/protection
```

## Longer blocks

Worst-case regret against the V2 oracle, with the same `K` and `R` grid,
`h=0.2` and radius 1. "All OLS" means every balanced schedule is stored.

| `n` | Schedules | OLS, 1 / 2 / 3 | All OLS | Joint, 1 / 2 / 3 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 924 | 47.86 / 26.50 / 17.52% | 15.46% | 15.93 / 9.02 / 4.83% |
| 14 | 3,432 | 54.68 / 34.78 / 23.54% | 20.86% | 18.53 / 10.45 / 6.41% |
| 16 | 12,870 | 57.49 / 31.70 / 21.60% | 19.53% | 17.15 / 7.55 / 5.85% |
| 18 | 48,620 | 60.11 / 29.19 / 23.72% | 18.31% | 15.73 / 6.79 / 4.89% |
| 20 | 184,756 | 62.13 / 27.30 / 25.46% | 15.26% | 15.10 / 7.22 / 4.68% |

- The advantage of joint design is not specific to `n=12`.
- From `n=14` to `n=20`, one jointly designed schedule has lower worst-case
  regret than storing every OLS schedule. At `n=20` the margin is only 0.16
  percentage points; at `n=12` it does not hold.
- Each row is relative to the oracle for its own `n`. The table does not say
  which block length measures best.

Computed with Clarabel on cloud CPUs. The GPU solver below gives the same joint
values within `2e-7` at every length. The OLS values for `n=16` and `n=18` were
also recomputed locally. `scripts/experiments/block_length.py` repeats the study
on one cloud GPU and needs a Modal account.

## GPU solver

`batch.py` solves thousands of weight problems at once with a log-barrier
interior-point method in batched array operations. It runs on an NVIDIA GPU
through CuPy, or on a CPU through NumPy with the same code.

```bash
pip install -e ".[gpu]"
python -m quantumlens design --device cuda --oracle v2 --out runs/design
```

Time to compute the full envelope (one A100 40 GB, 42 cells):

| `n` | Problems | GPU |
| ---: | ---: | ---: |
| 12 | 19,404 | 1.0 s |
| 14 | 72,072 | 2.7 s |
| 16 | 270,270 | 10.4 s |
| 18 | 1,021,020 | 46.9 s |
| 20 | 3,879,876 | 175.1 s |

- The first call in a new process took about 29 s in total; later calls do not.
- At `n=12`, Clarabel took 42.4 s on one core of the same machine.
- Without a GPU, the default Clarabel path is faster than the NumPy path for the
  plain design (8.7 s on 4 processes against 25.0 s on one).
- The solver returns a bound on the distance from the optimum for each problem.
  Problems with a bound of `1e-6` or more are solved again with Clarabel.
- The GPU only runs the search. The exported weights are always computed with
  Clarabel.

## Checks

`tests/test_design.py` checks local optimality of the convex problem, agreement
with the single-point weights and the tabulated candidates, and that the exported
policy attains its reported regret. Costs with correlated noise and a two-sample
transient are also compared with a direct simulation. `tests/test_batch.py`
compares the batched solver with Clarabel using NumPy; continuous integration has
no GPU, so the CUDA path was checked by hand on an A100.

## Limits

- The policy needs `K` and `R` in units of the per-sample noise, and an estimate
  that is a grid node.
- The scenarios change one assumption at a time and were chosen for this study.
  They are not measured sensor behaviour.
