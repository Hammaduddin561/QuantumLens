# Menu size study

Addresses the regret side of Gap H in [`research_gap.md`](research_gap.md).
All values are **numerical model predictions**, not sensor readings.

## Question

V2 stores two presets as a design constraint. How much does each further preset
reduce worst-case relative regret, and when does a larger menu stop helping?

## Method

For a menu \(M\) with the robust selector,

\[V_m = \min_{|M| \le m} \max_q \min_{s \in M} E[s, q].\]

A menu achieves regret \(t\) exactly when every estimate cell has a member with
\(E[s, q] \le t\). The optimum is an entry of \(E\), so `src/quantumlens/menus.py`
bisects over those entries and solves an exact set-cover problem at each one.

```bash
python -m quantumlens menu-size --config configs/v2.toml --out runs/menu_size
```

## Results (`n=12`, `h=0.2`)

| Presets | r = 0 | r = 1 | r = 2 | r = 6 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.8576% | 47.8576% | 47.8576% | 47.8576% |
| 2 | 12.0573% | 26.5024% | 33.4910% | |
| 3 | 7.7984% | 17.5172% | | |
| 4 | 3.8019% | 15.8242% | | |
| 5 | 2.0799% | 15.4612% | | |
| 6 | 0.2850% | | | |
| 7 | 0.2673% | | | |
| 8 | 0.0000% | | | |
| All 924 | 0.0000% | 15.4612% | 33.4910% | 47.8576% |

Blank cells: the previous size already matches the full menu.

- At radius 1, the third preset closes about 81% of the gap between two presets
  and the floor. The fifth adds under 0.4 percentage points.
- The more uncertain the calibration, the fewer presets are useful: 8, 5, 2 and 1
  at radii 0, 1, 2 and 6.

One optimal menu at radius 1 with three presets is `ABAABBAABBAB`,
`ABBAABBAABBA`, `ABBBAAABBBAA`. Optimal menus need not be unique.

## Checks

`tests/test_menus.py` compares sizes 1 and 2 with the V2 objectives, size 3 at
`n=12` with a brute-force search over all distinct envelope profiles, and small
random instances with full enumeration.

## Limits

The menu is always used with the robust selector, on the discrete V2 grid and
index-radius neighbourhoods, with least-squares weights. Storage and controller
costs are not modelled. [`joint_design.md`](joint_design.md) repeats the study with
optimized weights, which need fewer presets for the same regret.
