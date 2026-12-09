# Adaptive Input Shaping Paper — Handoff

Oct 26, 2026

## Status at a glance

The paper's experiments section has two parts, both drafted in Overleaf with hardware data behind them. The headline adaptive nonzero-initial-condition (NZIC) run cut residual swing by 97.7%: from 35.82° to 0.817° peak-to-peak over the final 5 s. The robust five-switch shaper beat the nonrobust two-switch shaper under a +10.9% frequency error: 0.475° vs 1.683° p2p.

- **Done:** adaptive NZIC experiment (18° excitation, 1000 mm move at 750 mm/s, L = 0.9144 m), written up in `adaptive_experiments_section_rep02.tex`.
- **Done:** two-switch vs five-switch robustness comparison (nominal and shortened rope), written up in `two_vs_five_switch/experiments_section_rep01.tex` with figures.
- **Open:** both write-ups use single representative trials, not repeated statistics.
- **Open:** the finite-amplitude gain γ = 1.19 in the paper conflicts with the 1.14 that the 2026-09-04 amplitude sweep says is correct.
- **Open:** the Overleaf text describes an ID model with a drift term b₁t. The live estimator in the code fits b₀ + C cos + S sin only, with no drift term.
- **Open:** sensitivity to errors in the initial-state estimate is untested. The robustness section says so explicitly.

Code lives on branch `amplitude-bias-correction` at commit `9cadab0` (2026-09-16), plus uncommitted plotting and experiment work. The newest system write-up is `FULL_CONTROL_SYSTEM_REPORT_2026-10-21.md`.

## What the method is

The paper's controller is an adaptive nonzero-initial-condition (NZIC) input shaper. It moves the trolley a set distance while cancelling a payload swing that already exists when the move starts. Every hardware run goes through the same automated state machine in `adaptive_paper_tdf_player.py --profile nonzero-ic`:

1. **Excite.** A bounded raised-cosine trolley motion pumps the payload up to the target swing (18° for the adaptive run). The trolley then returns to its anchor.
2. **Capture t₀.** The first confirmed positive swing peak defines x₀ = r(t₀), with v₀ = 0. Here r = L sin θ is the encoder angle converted to displacement.
3. **Identify.** The trolley holds still while a 401-point grid fit (2.6–4.0 rad/s, then quadratic refinement) fits b₀ + C cos ωt + S sin ωt to the free swing. The fit runs on a worker thread. It is accepted only if N ≥ 100, amplitude ≥ 10 mm, NRMSE ≤ 0.05, and the frequency is not at a grid edge.
4. **Correct for amplitude.** The fitted large-angle frequency is mapped to the small-angle pole using the elliptic-integral pendulum factor, scaled by an empirical gain (1.19 in the runs).
5. **Solve and arm.** A closed-form two-switch schedule gives A₀, A₁ and Tₛ. The four velocity knots are loaded atomically into the C++ controller with a future start epoch, so ROS callback jitter cannot shift the switches.
6. **Maneuver, then residual.** The profile runs, and the payload is recorded for 10–15 s afterwards. Residual swing is scored over the final 5 s as p2p and demeaned RMS.

The two-switch velocity profile is:

```latex
\dot x(t_m)=\begin{cases}A_0V,&0\le t_m<T_s\\V,&T_s\le t_m<T_p\\A_1V,&T_p\le t_m<T_p+T_s\\0,&t_m\ge T_p+T_s\end{cases}\qquad A_0+A_1=1,\ T_p=D/V
```

The robustness comparison used three schedules, all solved for the same start state (x₀ = 0, v₀ = 350 mm/s):

| Schedule | Flag | Frequency source | Gains / timing |
| --- | --- | --- | --- |
| Adaptive NZIC two-switch | `--nonzero-ic-adaptive-frequency` | Identified online on every run | Solved per run |
| Nonrobust two-switch | `--nonzero-ic-two-switch-professor` | Fixed at 3.2955 rad/s | A = [0.6636, 0.3364], T₁ = 0.8408 s |
| Robust five-switch | `--nonzero-ic-five-switch` | Fixed at 3.2955 rad/s | A = [0.5288, 0.1828, 0.2032, 0.0609, 0.0244] at quarter-period spacing, 2.66 s long |

The earlier June work on this rig was a different, zero-initial-condition comparison: pulse, ZV, robust ZVD, and the IS1/IS2 adaptive time-delay filters, run through `paper_single_test.py`. That data is in `log/paper_single_tests/Final_Async_1000mm_v150_20260622/`. It is not in the NZIC Overleaf sections.

## Experiment log

All hardware runs were on the X axis and scored with the gimbal rope-angle encoder. Dates are file dates in `~/crane_ws/log/`, newest first.

| Date | Campaign | Setup | Outcome | Files |
| --- | --- | --- | --- | --- |
| 2026-09-24/25 | Short-rope adaptive demos | L = 0.747–0.762 m, 18°, 1100 mm at 700–800 mm/s, τ = 4 s | ID repeatable (NRMSE ≈ 0.009). Residual poor: 2.5–3.0° final-5 s p2p, because the full-speed segment lasted only about 87 ms | `nzic_adaptive_demo_L07*` |
| 2026-09-17 | Short-rope adaptive, gain 1.19 | L = 0.71755 m, 1100 mm at 750/800 mm/s | Exploratory, not in the paper | `nonzero_ic_adaptive_shortrope_L071755_*` |
| 2026-09-16 | **Two- vs five-switch robustness (paper)** | x₀ = 0, v₀ = 350 mm/s, 375 mm at 500 mm/s, design ω = 3.2955 rad/s. Nominal L = 0.88265 m, perturbed L = 0.71755 m (ω ≈ 3.654, +10.9%). 2 reps × 4 conditions | Under the perturbation, five-switch cut mean p2p by 77.4% vs two-switch | `nzic_two_vs_five_switch_campaign_20260916/` (+ `_final.zip`) |
| 2026-09-14 | **Adaptive NZIC reference (paper)** | L = 0.9144 m, 18° excitation, 1000 mm at 750 mm/s, gain 1.19 | rep02: 0.817° final-5 s p2p, 999.97 mm travel. Also run: 10° and 18° at 400 mm/s | `nzic_position_peak_18deg_1000mm_v750_rep02*` |
| 2026-09-04 | Amplitude-bias campaign | L = 0.9017 m, 1100 mm at 750 mm/s, robust NZIC ±5%, 10 runs | Removed the empirical 1.014 frequency scale. Residual 1.600° → 0.123°. Best nonlinearity gain 1.14 | `AMPLITUDE_BIAS_CAMPAIGN_2026-09-04.md` |
| 2026-09-02 | First Overleaf NZIC bundle | L = 0.9017 m, 18°, 1100 mm at 750 mm/s, rep01/rep02 | Superseded by the 09-14 reference run | `docs/overleaf_nonzero_ic/nonzero_ic_L0p9017m_*` |
| 2026-09-01 | Bounded 5° NZIC, streamed switching | L ≈ 0.90 m, 800 mm at 600 mm/s, 4 reps | 2.1–2.8° final-5 s p2p. Switch jitter explained the travel error, which led to controller-timed profiles | `bounded_nonzero_ic_5deg_rep0*` |
| 2026-06-22 | Zero-IC comparison: pulse / ZV / robust / IS2 | L = 0.90 m, 1000 mm at 150 mm/s, 5 reps each | Earlier study, not in the NZIC sections | `paper_single_tests/Final_Async_1000mm_v150_20260622/L090/` |

The per-run two- vs five-switch metrics are in `campaign_metrics.csv` inside the campaign folder. The free-swing ID that set the perturbed frequency is in its `system_id/` folder.

## Exact commands

These are copied verbatim from `~/.bash_history`. Only the operator runs them, after homing, checking the E-stop and standing clear. Bump the `rep` number in `--log-csv` for every new trial.

Start the lightweight stack first:

```bash
cd ~/crane_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch gantry_control mission_planner.launch.py start_encoder:=true start_joy:=false \
  start_tracker:=false start_phase1_tracker:=false start_ic_cart:=false
```

The encoder node turns angle into displacement using its own `rope_length_m` parameter. The last value set in your shell history was 0.747 m (2026-09-25). Before any run, set it to the physical rope length and check it:

```bash
ros2 param set /encoder_serial_node rope_length_m 0.9144   # or 0.88265 / 0.71755
ros2 param get /encoder_serial_node rope_length_m
```

**Adaptive NZIC reference run** (2026-09-14, rep02):

```bash
ros2 run gantry_control adaptive_paper_tdf_player.py --profile nonzero-ic --axis x \
  --target-distance-mm 1000 --vmax-mm-s 750 --nonzero-ic-max-command-speed-mm-s 750 \
  --max-travel-mm 1050 --workspace-min-mm 0 --workspace-max-mm 1150 --workspace-margin-mm 5 \
  --tau 4.0 --robust-rope-length-m 0.9144 \
  --nonzero-ic-adaptive-frequency --nonzero-ic-angle-identification \
  --nonzero-ic-finite-amplitude-correction --nonzero-ic-nonlinearity-gain 1.19 \
  --nonzero-ic-start-at-peak --controller-timed-profile --timed-profile-lead-s 1.0 \
  --timed-profile-actuation-lead-ms 0 --timed-profile-delay-compensation \
  --excite --excite-target-angle-deg 18 --excite-angle-tolerance-deg 1 --excite-angle-band-deg 5 \
  --excite-speed-mm-s 40 --excite-initial-excursion-mm 10 --excite-excursion-step-mm 5 \
  --excite-travel-budget-mm 60 --excite-position-kp-s 2 --excite-return-speed-mm-s 20 \
  --excite-return-tolerance-mm 1 --excite-slew-mm-s2 200 --excite-timeout-s 60 \
  --excite-settle-cycles 1 --excite-standclear-s 5 --excite-abort-angle-deg 30 \
  --residual-window 10 --auto-plot \
  --log-csv ~/crane_ws/log/nzic_position_peak_18deg_1000mm_v750_rep02.csv
```

**Robustness campaign, nominal rope** (L = 0.88265 m). This is the robust five-switch run. For the nonrobust run, swap `--nonzero-ic-five-switch --nonzero-ic-five-switch-delay-s 0` for `--nonzero-ic-two-switch-professor --nonzero-ic-two-switch-delay-s 0`, and change the log name to `professor_nonrob_two_switch_…`.

```bash
ros2 run gantry_control adaptive_paper_tdf_player.py --profile nonzero-ic --axis x \
  --target-distance-mm 375 --vmax-mm-s 500 --nonzero-ic-max-command-speed-mm-s 500 \
  --max-travel-mm 425 --workspace-min-mm 0 --workspace-max-mm 1150 --workspace-margin-mm 5 \
  --stream-rate-hz 100 --gantry-fresh-timeout 0.25 --require-encoder-health \
  --nonzero-ic-max-payload-queue-delay-ms 15 --robust-rope-length-m 0.88265 \
  --no-nonzero-ic-adaptive-frequency --nonzero-ic-omega-rad-s 3.2955 \
  --nonzero-ic-five-switch --nonzero-ic-five-switch-delay-s 0 \
  --nonzero-ic-direct-state-start --no-nonzero-ic-start-at-peak \
  --nonzero-ic-direct-target-swing-mm 0 --nonzero-ic-direct-target-velocity-mm-s 350 \
  --nonzero-ic-direct-swing-tolerance-mm 2.5 --nonzero-ic-direct-velocity-tolerance-mm-s 3 \
  --nonzero-ic-direct-state-min-wait-s 8 --nonzero-ic-direct-state-timeout-s 90 \
  --nonzero-ic-direct-fit-window-s 1.5 --nonzero-ic-direct-use-target-state \
  --controller-timed-profile --timed-profile-lead-s 0.15 --timed-profile-actuation-lead-ms 14 \
  --excite --excite-omega-rad-s 3.2955 --excite-target-angle-deg 6.90 \
  --excite-angle-tolerance-deg 0.15 --excite-angle-band-deg 0.5 --excite-speed-mm-s 20 \
  --excite-initial-excursion-mm 3 --excite-excursion-step-mm 0.5 --excite-travel-budget-mm 40 \
  --excite-position-kp-s 1.5 --excite-return-speed-mm-s 8 --excite-return-tolerance-mm 0.5 \
  --excite-slew-mm-s2 100 --excite-timeout-s 90 --excite-settle-cycles 1 --excite-standclear-s 5 \
  --excite-abort-angle-deg 15 --residual-window 15 --auto-plot \
  --log-csv ~/crane_ws/log/professor_robust_five_switch_x0_v350_nominal_L088265_w3p2955_rep02.csv
```

**Robustness campaign, perturbed rope** (L = 0.71755 m). Shorten the rope physically, then tell the encoder node the new length:

```bash
ros2 param set /encoder_serial_node rope_length_m 0.71755
```

Then run the nominal command with four changes:

- `--robust-rope-length-m 0.71755`
- `--excite-omega-rad-s 3.654 --excite-target-angle-deg 7.0`
- `--nonzero-ic-direct-state-min-wait-s 2`
- log name `professor_<method>_x0_v350_perturbed_L071755_actualw3p654_designw3p2955_repNN.csv`

Keep `--nonzero-ic-omega-rad-s 3.2955`. The shaper must not be redesigned for the short rope.

## Key results

Residual swing is always scored over the final 5 s after the move, as p2p and demeaned RMS in degrees.

**Adaptive NZIC reference** (`nzic_position_peak_18deg_1000mm_v750_rep02`, L = 0.9144 m):

| Quantity | Value |
| --- | --- |
| Fitted swing amplitude / initial state | 17.91° / x₀ = 279.14 mm, v₀ = 0 |
| Raw fitted ω → corrected shaper ω | 3.28114 → 3.30512 rad/s (factor 1.00731), NRMSE 0.0110 |
| Schedule | A₀ = 0.86124, A₁ = 0.13876, Tₛ = 0.73202 s (646 → 750 → 104 → 0 mm/s) |
| Travel | 999.97 mm of 1000 mm |
| Residual, final 5 s | 0.817° p2p, 0.275° RMS |
| Reduction vs pre-maneuver swing (35.82° p2p) | 97.7% |

**Two- vs five-switch robustness** (2026-09-16, design ω = 3.2955 rad/s throughout):

| Plant | Schedule | Rep 1 p2p / RMS (°) | Mean of 2 reps p2p / RMS (°) |
| --- | --- | --- | --- |
| Nominal, L = 0.88265 m | Two-switch | 0.650 / 0.224 | 0.633 / 0.224 |
| Nominal, L = 0.88265 m | Five-switch | 0.427 / 0.152 | 0.460 / 0.165 |
| Short rope, L = 0.71755 m (+10.9% ω) | Two-switch | 1.683 / 0.594 | 1.804 / 0.638 |
| Short rope, L = 0.71755 m (+10.9% ω) | Five-switch | 0.475 / 0.168 | 0.409 / 0.143 |

The Overleaf text quotes the Rep 1 numbers (71.8% reduction under perturbation). The two-rep means give 77.4% p2p and 77.5% RMS. Every maneuver landed within 0.3 mm of the 375 mm target.

**Amplitude bias** (2026-09-04): the old empirical frequency scale of 1.014 was hiding a finite-amplitude frequency bias. Replacing it with the elliptic-integral correction took residual from 1.600° to 0.123° p2p. Corrected ω spread was 0.06% over 7 runs at 2 amplitudes. A later single-decay sweep found that a gain of **1.14**, not 1.19, fully removes the amplitude dependence. Damping is about ζ = 0.0015 and does not depend on amplitude.

**Short-rope failure case** (L = 0.747 m, 1100 mm at 800 mm/s): identification was excellent (ω = 3.5576 rad/s, NRMSE 0.0094), but the residual was 2.5–3.0° final-5 s p2p. The full-speed segment lasted only about 87 ms, so the motor reached about 602 of the commanded 800 mm/s. The ideal velocity impulses were never realized. This is an actuator limit, not an ID error.

**Novelty** (`INPUT_SHAPING_NOVELTY_AUDIT_2026-09-04.md`): NZIC shaping, online frequency ID, and amplitude-dependent ω (Daqaq & Masoud 2006) are all prior art. The defensible claim is narrow: correcting an *online-identified* frequency for the amplitude of the swing it was identified from. Daqaq & Masoud 2006 still needs a full read before that claim is written.

## Where everything lives

Paths are relative to `~/crane_ws/src/gantry_control/gantry_control/` unless they start with `~`. The repo is on branch `amplitude-bias-correction`. Both Overleaf experiment sections, the full system report and a plotting change are **not committed yet**.

| Path | What it is |
| --- | --- |
| `scripts/adaptive_paper_tdf_player.py` | Experiment state machine: excite, ID, arm, maneuver, residual, logging |
| `scripts/nonzero_ic_shaper.py` | Frequency estimator, finite-amplitude correction, two-switch and five-switch NZIC solvers |
| `scripts/nonzero_ic_exciter.py` | Bounded automatic excitation |
| `scripts/plot_adaptive_paper_run.py` | Per-run PNG/SVG/JSON summaries (uncommitted edits) |
| `src/gantry_controller.cpp`, `srv/ExecuteTimedProfile.srv` | 100 Hz controller and the atomic controller-timed profile |
| `test/test_nonzero_ic_shaper.py` | Solver and state-machine unit tests |
| `docs/overleaf_nonzero_ic/adaptive_experiments_section_rep02.tex` | Overleaf: adaptive NZIC experiments section (uncommitted) |
| `docs/overleaf_nonzero_ic/two_vs_five_switch/` | Overleaf: robustness section, figures and `make_rep01_paper_figures.py` (uncommitted) |
| `docs/overleaf_nonzero_ic/nonzero_ic_*.tex` | Older 2026-09-02 bundle (L = 0.9017 m), superseded |
| `docs/FULL_CONTROL_SYSTEM_REPORT_2026-10-21.md` | Newest whole-system write-up (uncommitted) |
| `docs/AMPLITUDE_BIAS_CAMPAIGN_2026-09-04.md` | Finite-amplitude correction derivation and the 1.14 gain |
| `docs/INPUT_SHAPING_NOVELTY_AUDIT_2026-09-04.md` | Literature audit and the defensible novelty claim |
| `~/crane_ws/log/nzic_position_peak_18deg_1000mm_v750_rep02*` | Adaptive reference run: CSV, plot, summary JSON |
| `~/crane_ws/log/nzic_two_vs_five_switch_campaign_20260916/` | Robustness campaign: runs, `campaign_metrics.csv`, figures, system ID |

The `.orig` and `.bak_encoder_debug` files in `scripts/` and `test/` are leftover backups. They can be deleted once you've confirmed they hold nothing you need.

To rebuild and test after code changes:

```bash
cd ~/crane_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select gantry_control payload_perception --symlink-install
source install/setup.bash && python3 -m pytest -q src/gantry_control/gantry_control/test
```

## Open issues and next steps

Fix the paper text first. Two places describe an estimator that the code does not run.

- [ ] **ID model mismatch.** `adaptive_experiments_section_rep02.tex` gives the fit as b₀ + b₁(t−t₀) + c cos + d sin, chosen by minimum NRMSE. `estimate_free_swing_frequency` in `nonzero_ic_shaper.py` fits b₀ + C cos + S sin, with **no b₁ drift term**, chosen by minimum mean squared residual. Either change the text or add the term to the code and rerun.
- [ ] **Nonlinearity gain.** The paper says γ = 1.19, calibrated from a free-decay test. The 2026-09-04 single-decay sweep says 1.14 is optimal. Either justify 1.19 as the value actually used in the reference run, or rerun with 1.14.
- [ ] **Robustness numbers.** The text quotes the Rep 1 values (71.8%). Decide whether to report Rep 1 or the two-rep means (77.4%), and say which in the text.
- [ ] **Read Daqaq & Masoud 2006 in full** before writing the novelty claim. If they identify ω from measurement, the main claim becomes incremental.
- [ ] **Repeats.** The adaptive NZIC result rests on one run (rep02), and the robustness result on 2 reps per condition. Plan at least 3–5 reps of the reference condition if reviewers will expect statistics.
- [ ] **Initial-state sensitivity.** The robustness section leaves this for future work. A small sweep of x₀/v₀ tolerance would close the gap.
- [ ] **Short-rope limit.** Either state the minimum full-speed segment length as a constraint in the method, or reject schedules where Tₛ is close to Tₚ.
- [ ] **Commit the work.** The two Overleaf sections, the full system report and the `plot_adaptive_paper_run.py` changes are uncommitted on `amplitude-bias-correction`.
- [ ] **Figure files.** The adaptive section points to `Figures_R0/06_Experiments_Nonzero_Adaptive.eps`. The robustness section has a TODO to swap in the final Fig. 7/8 file names. Check that both exist in Overleaf.

A further open item from the system report: the delayed closed-form solution uses the corrected frequency to propagate the free swing from t₀. A cleaner version would propagate with the raw fitted frequency and use the corrected one only for the shaper design.
