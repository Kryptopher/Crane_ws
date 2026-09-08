# Removing the 1.014 Scale: Amplitude Bias Campaign Report

Last updated: 2026-09-04

Configuration: X axis, L = 0.9017 m, 1100 mm travel, 750 mm/s, robust NZIC
with a +/-5 percent band. Ten hardware runs, all initiated by the operator.

## Headline

```text
residual p2p        1.600 deg  ->  0.123 deg      13x reduction
vs tuned 1.014      0.288 deg  ->  0.123 deg      2.3x better
corrected omega spread                 0.06 percent over 7 runs, 2 amplitudes
empirical frequency scale              1.000 (removed)
```

## The problem

Multiple independent identification methods agreed on the payload frequency
to within 0.1 percent, yet residual swing was consistently better when that
identified frequency was multiplied by an empirical constant near 1.014. The
scale had no physical justification and did not transfer reliably across rope
lengths.

The identification was not wrong. It was measuring a different quantity from
the one the linear shaper needs.

## Diagnosis

Two historical batches each contained a genuine shaper-frequency tuning curve,
and the rope was re-rigged between them, so they are independent tests.

```text
                                    batch 1 (Sep-1)   batch 2 (Sep-2)
online ID omega at ~17 deg swing         3.2235            3.2520
+ finite-amplitude softening            +0.69%            +0.69%
small-angle omega, measured directly     3.2473            3.2787
+ residual gap                          +0.72%            +0.48%
empirically optimal shaper omega         3.2706            3.2944
total scale versus raw ID                1.0146            1.0130
```

The optimal shaper frequency tracked the physical pendulum across the re-rig,
so the scale was reproducible but the pendulum was not what changed. Two
separate effects were being absorbed into one constant.

### Effect one: the estimator measures the wrong quantity

The free-swing fit is taken at roughly 18 degrees amplitude. A pendulum at
finite amplitude oscillates slower than its small-angle pole, but the input
shaper is a linear design that needs the pole. Pooling 22 sliding-window fits
spanning 6.7 to 11.8 degrees and fitting `omega = omega_0 (1 - c theta_0^2)`:

```text
c = 0.0743 +/- 0.0061      versus ideal simple pendulum 1/16 = 0.0625
```

The payload is not a point mass.

### Effect two: velocity-step-dependent drive delay

Regressing 100 switch events from 25 controller-timed runs:

```text
tau = 8.73 ms + 8.725 ms per (m/s) of |delta v|        p = 0.004
  |dv| <  100 mm/s  -> median tau  9.4 ms
  |dv| 600-800 mm/s -> median tau 17.1 ms
```

The staircase opens with a small step and follows it with a large one, so the
large impulse lands later and the effective impulse spacing is stretched.
Raising the design frequency shortens the commanded spacing, which is why the
empirical scale helped by accident.

## Corrections implemented

Both are disabled by default; existing commands are unchanged.

`--nonzero-ic-nonlinearity-gain 1.19` scales the departure of the elliptic
finite-amplitude correction from unity by `c_measured / 0.0625`. It corrects
omega only. The amplitude enters solely to compute `theta_0`, and peak/state
prediction continues to use the uncorrected fit, because the physical swing
really does evolve at the finite-amplitude rate.

`--timed-profile-delay-compensation` advances each staircase knot by the drive
delay of its own velocity step, relative to the first knot. Only the
differential is removed; a delay common to every switch merely translates the
profile and changes neither travel nor cancellation. Measured net commanded
travel change: +0.001 mm.

## Results

```text
config                        n   shaper omega   scale    p2p deg   RMS deg
A  raw fit (baseline)         1      3.2461      1.000     1.600     0.5654
B  + amplitude correction     3      3.2711      1.000     0.274     0.0869
C  + delay compensation       3      3.2712      1.000     0.123     0.0349
D  empirical scale 1.014      1      3.2892      1.014     0.288     0.0909

B replicates (p2p):  0.221  0.263  0.339
C replicates (p2p):  0.155  0.111  0.103
```

B and C separate cleanly with no overlap across three replicates each; every
C run is below every B run.

```text
B -> C  p2p   0.2741 -> 0.1229   -55.2%   t = 3.96   p = 0.017
B -> C  RMS   0.0869 -> 0.0349   -59.8%   t = 3.87   p = 0.018

share of total improvement from baseline:
  A -> B   1.358 deg    92.6%
  B -> C   0.109 deg     7.4%
```

## Amplitude invariance

The central evidence. Across seven amplitude-corrected runs at two amplitudes:

```text
  14.21 deg   fit 3.2548  ->  3.2697
  18.24 deg   fit 3.2465  ->  3.2711
  18.34 deg   fit 3.2468  ->  3.2717
  18.35 deg   fit 3.2462  ->  3.2711
  18.35 deg   fit 3.2464  ->  3.2713
  18.44 deg   fit 3.2453  ->  3.2705
  18.47 deg   fit 3.2459  ->  3.2711

raw fit spread        0.0095 rad/s   (tracks amplitude)
corrected spread      0.0020 rad/s   (0.06 percent)
corrected mean        3.2709 rad/s
```

The independently measured pole, fitted from the post-move free decay of run A
(0.83 deg amplitude, cart parked, NRMSE 0.052), is **3.2697 rad/s**. The
correction recovers it from a biased measurement seven times over.

## Single-decay amplitude sweep (definitive)

One release from 20 degrees, logged for 408 s of free decay, sliding-window ID
throughout. `log/decay_sweep_L0p9017_20deg_rep01.csv`, analysed with
`scripts/analyze_free_decay_sweep.py`. 164 windows, 19.79 -> 2.72 deg.

Because the late windows sit near 3 degrees, where softening is under 0.02
percent, the run carries its own ground truth: the raw estimate there *is* the
small-angle pole, same rope, same session, no separate measurement.

```text
amplitude    raw omega    corrected (gain 1.14)
  19.79 deg    3.2416           3.2687
  15.03 deg    3.2532           3.2687
  10    deg   ~3.2620           3.2687
   4    deg    3.2684           3.2687
   2.72 deg    3.2687           3.2687

raw spread        0.0279 rad/s  (0.86 percent, monotonic with amplitude)
corrected spread  0.0033 rad/s  (8.5x reduction)
internal pole     3.2687 rad/s  (mean of 33 windows below 4.08 deg)
```

Softening law fitted across the whole sweep:

```text
omega_0 = 3.2687 +/- 0.0001 rad/s
c       = 0.0712 +/- 0.0006      ideal 1/16 = 0.0625   -> 14.5 sigma
fit rmse  0.00067 rad/s          (2.4 percent of the range it explains)
```

**This supersedes the earlier c = 0.0743 +/- 0.0061** from 22 windows spanning
only 6.7-11.8 degrees. Limitation 3 below is retired.

### The gain should be 1.14, not 1.19

Sweeping the gain and measuring the residual slope of corrected omega against
theta squared -- zero slope means the amplitude dependence is fully removed:

```text
gain    slope vs theta^2      sd     mean vs internal pole
1.00        -0.0288        0.00106        -0.025%
1.10        -0.0084        0.00071        -0.008%
1.14        -0.0002        0.00067        -0.002%     <- optimal
1.19        +0.0100        0.00072        +0.007%
1.25        +0.0222        0.00092        +0.017%
```

Gain 1.14 nulls the slope, and `0.0712 / 0.0625 = 1.139` agrees independently.
The A/B/C runs above used 1.19; at 18 degrees the difference is 0.03 percent of
frequency, inside what those runs could resolve, but 1.14 is the correct value.

### Incidental: damping is amplitude-independent

Median `lambda = 0.00500 1/s` (zeta = 0.00153) in every amplitude band from 20
down to 2.7 degrees, indicating linear viscous drag rather than quadratic. That
means a single lambda is valid across a whole maneuver, which matters for the
damping-aware projection work. Caveat: the lambda grid quantises at 0.0025, so
this is consistent-with rather than proof-of; refit on a finer grid to confirm.

Encoder offset drift over the 7 minutes was +/-0.05 deg, absorbed by the
per-window offset term.

## Amplitude generalisation

Commanding 12 degrees excitation; the exciter delivered 14.2 degrees.

```text
config at ~14 deg swing    fit omega   shaper omega   err vs pole   p2p    RMS
amplitude-corrected          3.2548       3.2697        +0.00%     0.282  0.0928
empirical scale 1.014        3.2549       3.3004        +0.94%     0.529  0.1759
                                                          ratio     1.88x  1.90x
```

Both runs identified the same frequency to four decimals, confirming estimator
reproducibility at a new amplitude. The fixed scale degraded as predicted; the
correction stayed on the pole.

The predicted direction was right. The predicted magnitude was not: 1.5 to 2.5
deg p2p was expected and 0.529 was observed. See the corrections below.

## Corrections to the analysis

Three claims made during the campaign did not survive. Recorded so they do not
propagate into the manuscript.

1. **Delay compensation was wrongly rejected mid-campaign.** It was dismissed
   because per-switch delay scatters +/-8 to 10 ms while the correction is only
   about 2.5 ms. That was the wrong test: a bias correction operates on the
   mean, and high variance around a correct mean does not invalidate it, it
   only means a single switch cannot verify it. Three replicate pairs
   subsequently separated with no overlap at p = 0.017.

2. **Frequency-error sensitivity is not strongly asymmetric.** An apparent 3x
   penalty for under-shooting the pole versus over-shooting was inferred from
   runs differing in day, amplitude, and replicate count. Sweeping the model
   over the actual run-C schedule predicts only 3 to 5 percent asymmetry. The
   observation was confounded and must not be cited as a design rule without a
   fixed-amplitude sweep in both directions.

3. **Delay compensation does not increase travel.** A predicted 3.3 mm travel
   increase was reasoned from the start-side knot alone. The stop-side advance
   cancels it; net is +0.001 mm. The area-equivalent delay is by construction
   the quantity for which lost travel equals `delta_v * tau`, so compensating
   it restores timing without moving the endpoint.

## Implementation and verification

```text
scripts/nonzero_ic_shaper.py           ActuationDelayModel,
                                       delay_compensated_profile_events,
                                       nonlinearity_gain on the elliptic correction
scripts/adaptive_paper_tdf_player.py   4 new flags, validation, CSV column
test/test_nonzero_ic_shaper.py         +21 tests

156 tests pass (135 baseline + 21 new)
gantry_control and payload_perception build
flake8 unchanged at 15 pre-existing violations
both features default off
```

Applied per-knot advances are logged to `timed_profile_delay_advances_ms` in
every run CSV, so the compensation can be audited against the timing-audit
measurement of the same run.

## Limitations

1. **Baselines are n = 1.** Configurations A and D have a single run each. Only
   B and C are replicated.
2. **One rope length, one travel, one speed.** Everything reported here is
   L = 0.9017 m, 1100 mm, 750 mm/s, robust +/-5 percent. Generalisation across
   rope length is untested since the corrections were implemented.
3. **The nonlinearity coefficient is now well determined** by the decay sweep:
   c = 0.0712 +/- 0.0006, 14.5 sigma from the ideal 1/16, on one rig. Still one
   rig and one rope length. Most of the residual benefit comes from enabling
   the correction at all; the calibrated gain has not had its own A/B on
   residual performance, only on estimator flatness.
4. **The delay model is fitted from pre-repair timing audits** with r = 0.28;
   the binned medians are the stronger evidence. Refit as post-repair runs
   accumulate.
5. **Peak prediction remains 4 to 5 percent high** in every run at every
   amplitude, the zero-damping fit averaging a decaying envelope. Untouched by
   this work and the largest identified error remaining.
6. **Workspace limits are unreconciled.** The player is configured to 1213.5 mm
   while `config/gantry.yaml` enforces 1150 mm; one earlier run finished 0.3 mm
   inside that limit.

## Next

1. Damping-aware state projection for the peak-prediction overshoot. Offline
   development, validated against existing CSVs, then one A/B.
2. Replicate A and D so every cell carries error bars.
3. A gain 1.0 versus 1.19 pair, to establish whether the calibrated coefficient
   earns its place.
4. Repeat at a second rope length. Effect one is multiplicative, effect two is a
   fixed time offset, so their relative weight must shift with the period.
5. Instrument solver and service-acknowledgement time, then replace the fixed
   0.75 s robust lead with a measured budget.

## Evidence files

```text
log/nonzero_ic_ab_a_baseline_18deg_1100mm_v750_rep01.csv
log/nonzero_ic_ab_b_gain119_18deg_1100mm_v750_rep01..03.csv
log/nonzero_ic_ab_c_gain119_delaycomp_18deg_1100mm_v750_rep01..03.csv
log/nonzero_ic_amp12_C_gain119_delaycomp_1100mm_v750_rep01.csv
log/nonzero_ic_amp12_D_scale1p014_1100mm_v750_rep01.csv
log/nonzero_ic_robust5pct_scaled1p014_18deg_1100mm_v750_rep01.csv
log/estimator_check_L0p9017_A05_rep01_multimethod_windows.csv
log/estimator_check_L0p9017_A10_rep01_multimethod_windows.csv
```

Statistics are two-sided equal-variance t-tests on n = 3 per group. No hardware
was commanded by the analysis tooling.
