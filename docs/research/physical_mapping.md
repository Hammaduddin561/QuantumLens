# From bench quantities to model parameters

The study uses normalized parameters. This note links them to quantities an NV
experiment knows, using published values where they exist. The results are
**calculations from stated assumptions**, not measurements. The code is
`src/quantumlens/physical.py`.

## What the papers report

The full texts of these papers were searched and the relevant sections read.

| Source | Relevant content |
| --- | --- |
| Clevenson et al. [@Clevenson2018] | Locks both resonances of one orientation at once, then steps through the four orientations with 0.1 s dwell. Temperature shift about -74 kHz/K, gyromagnetic ratio about 28 Hz/nT. |
| Fescenko et al. [@Fescenko2020] | Lock-in filter 12 dB/octave, 100 us. Single-resonance noise is nearly 1/f below about 300 Hz; dual-resonance noise stays flat within a factor of two down to about 10 Hz. |
| Krumins et al. [@Krumins2025] | Lock-in filter 24 dB/octave, 1 ms. Noise floor 2.26 nT/sqrt(Hz). At low test currents the Allan deviation is flat at short averaging times, which the authors attribute to flicker noise. |
| Liu et al. [@Liu2023arXiv] | Allan deviation falls as white noise up to 0.5 s; 1/f noise dominates at low frequency. The sensor follows a current step in about 30 ms, limited by microwave switching and lock-in demodulation. |

None of them reports the error of single readings after a switch between two
resonances, which this model needs. Fescenko, Krumins and Liu drive both resonances together, so they
do not need an A/B schedule at all (Gap A).

## Settling and noise correlation from the lock-in filter

Suppose the lock-in filter is the only cause of settling, input noise is white, and
each reading is the output at the end of its dwell. The filter then fixes the
residual of a channel step and the correlation of consecutive readings.

| Dwell / time constant | 12 dB/oct: correlation | 12 dB/oct: tail | 24 dB/oct: correlation | 24 dB/oct: tail |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.199 | 0.087 | 0.468 | 0.234 |
| 4 | 0.092 | 0.033 | 0.287 | 0.098 |
| 5 | 0.040 | 0.012 | 0.164 | 0.039 |
| 6 | 0.017 | 0.005 | 0.089 | 0.015 |
| 8 | 0.003 | 0.001 | 0.023 | 0.002 |

- Within this filter model, a dwell of 3 time constants (12 dB/octave) or 5
  (24 dB/octave) keeps both values at or below 0.2, where protection is cheap.
- The model's noise correlation decays geometrically. A filter's does not exactly;
  only the lag-one value is matched here.
- Residuals of a channel step are proportional to the step, which includes the
  signal. The model treats them as independent bounded errors.
- Microwave source and spin settling would add to these values.

## Drift parameter from temperature

If one resonance is read at a time, a temperature swing looks like a field change of
74 / 28 = 2.6 uT/K. `K` is the largest second difference of that baseline, in units of
the noise per reading. For an **assumed** sinusoidal swing of 0.1 K and the noise
floor of Krumins et al.:

| Time per reading | Period 30 s | Period 60 s | Period 600 s |
| ---: | ---: | ---: | ---: |
| 0.03 s | 0.0011 | 0.00028 | 0.0000028 |
| 0.1 s | 0.023 | 0.0057 | 0.000057 |
| 0.3 s | 0.36 | 0.089 | 0.00089 |
| 1 s | 7.2 | 1.8 | 0.018 |

`K` grows as the reading time to the power 2.5. The study grid, 0.01 to 1, therefore
covers less than a factor of ten in reading time for a given drift. Fast readings
fall below the grid, where drift hardly matters; slow ones exceed it.

This counts only smooth drift. With 1/f noise, use the noise setting instead.

## What to measure first

1. The Allan deviation of a single-channel record. A flat section at one reading
   time means 1/f noise and points to `--max-flicker`.
2. The response to a channel switch, sampled faster than the dwell. It gives the
   first residual and the tail.
3. The lag-one correlation of consecutive readings.
