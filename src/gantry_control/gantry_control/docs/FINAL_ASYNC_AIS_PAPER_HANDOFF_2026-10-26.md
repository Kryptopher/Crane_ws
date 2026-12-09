# Adaptive Input Shaping (AIS) Paper — Final Async Campaign Handoff

Oct 26, 2026

## Status at a glance

The Final Async campaign is complete: 5 rope lengths × 4 methods × 5 reps = 100 runs, on 2026-06-22 and 2026-06-23. Every run moved 1000 mm on X at 150 mm/s. Paper figures were made with a MATLAB script, `ops/make_final_async_paper_svgs.m`. That script reads a copy of the data on the Windows OneDrive machine, not on the Jetson.

The headline result is mixed and has to be framed carefully:

- **AIS (IS2) works at every rope length without a model.** Residual swing is 1.26–1.73° p2p and 0.07–0.19° RMS from 0.5 m to 1.3 m.
- **Robust ZVD, designed only for L = 0.90 m, beats AIS on p2p at every length from 0.7 to 1.3 m** (0.74–0.81° p2p). It only loses at 0.5 m, where its frequency error is +31% (3.22° vs 1.58°).
- **AIS costs move time.** The command finishes at about 12.1–12.6 s, versus 6.67 s for pulse, 7.62 s for ZV and 8.57 s for ZVD.

So the honest claim is "comparable to a well-tuned robust shaper with no prior model, and better when the model is badly wrong". It is not "AIS beats robust".

## What was compared

All four methods run through `paper_single_test.py`, which calls `adaptive_paper_tdf_player.py`. Swing is measured by the gimbal encoder on `/payload/pose_e_rel`.

| Label in paper | `--method` | Player profile | How it is designed |
| --- | --- | --- | --- |
| Pulse | `pulse` | `pulse` | Unshaped. 150 mm/s for tf = D/V = 6.667 s, then stop |
| Nonrobust | `nonrobust` / `zv` | `zv` | ZV from an **L = 0.90 m model** at every physical length: ω = 3.3010 rad/s, T = 0.9517 s, A = [0.5, 0.5] |
| Robust | `robust` | `robust` | ZVD from the same **0.90 m model**: A = [0.25, 0.50, 0.25] at 0, T, 2T, ζ = 0 |
| AIS | `is2` | `colleague-paper-closed` | Starts at K·Vmax = 0.2 × 150 = 30 mm/s. Identifies ω online for τ = 3.7 s by zero-ζ least squares, then switches using the paper's closed form at τ+T, τ+2T, tf, tf+τ+T, tf+τ+2T |

The rope length is the only thing that changes between conditions. ZV and robust are never redesigned, so the rope sweep doubles as a frequency-error sweep for them. Using the AIS-identified ω as ground truth (June runs only; an earlier version of this table wrongly gave 3.389 at 0.90 m by averaging in the later 06-24 and 09-10 runs):

| Physical L (m) | ω identified by AIS (rad/s) | Error of the 0.90 m model |
| --- | --- | --- |
| 0.50 | 4.326 | model 31% too low |
| 0.70 | 3.689 | model 12% too low |
| 0.90 | 3.246 | model 2% too high |
| 1.10 | 2.947 | model 11% too high |
| 1.30 | 2.698 | model 18% too high |

AIS used ζ = 0 at every length. Its middle and last gains (A₀ = 0.2) were A₁/A₂ = 0.30/0.50 (0.5 m), 0.37/0.43 (0.7 m), 0.43/0.37 (0.9 m), 0.34/0.46 (1.1 m) and 0.30/0.50 (1.3 m).

## Results

Residual swing is measured over the full **10 s** after the command reaches zero (guard 0 s), in degrees, as mean ± sd over 5 reps. This is a different window from the NZIC paper, which uses the final 5 s. Recomputed from each run's `residual_report.txt`, main June runs only.

**Peak-to-peak (°):**

| L (m) | Pulse | Nonrobust ZV | Robust ZVD | AIS |
| --- | --- | --- | --- | --- |
| 0.50 | 13.81 ± 0.14 | 6.01 ± 0.08 | 3.22 ± 0.08 | **1.58 ± 0.05** |
| 0.70 | 5.29 ± 0.25 | 1.66 ± 0.12 | **0.79 ± 0.08** | 1.35 ± 0.11 |
| 0.90 | 10.94 ± 0.05 | 1.57 ± 0.05 | **0.81 ± 0.00** | 1.26 ± 0.09 |
| 1.10 | 5.31 ± 0.14 | 1.49 ± 0.05 | **0.74 ± 0.04** | 1.55 ± 0.10 |
| 1.30 | 5.40 ± 0.17 | 1.91 ± 0.15 | **0.76 ± 0.05** | 1.73 ± 0.04 |

**Demeaned RMS (°):**

| L (m) | Pulse | Nonrobust ZV | Robust ZVD | AIS |
| --- | --- | --- | --- | --- |
| 0.50 | 4.51 | 2.02 | 0.96 | **0.19** |
| 0.70 | 1.09 | 0.19 | **0.06** | 0.07 |
| 0.90 | 3.73 | 0.15 | **0.05** | 0.07 |
| 1.10 | 1.55 | 0.27 | **0.07** | 0.08 |
| 1.30 | 1.16 | 0.29 | **0.08** | 0.09 |

How to read this:

- On RMS, AIS and robust are within about 0.02° of each other from 0.7 to 1.3 m. AIS's p2p is higher than robust's, while its RMS is almost the same. That points to short spikes or higher-frequency content in the AIS residual, not a larger fundamental swing. The modal decomposition in the MATLAB script (`modal_final_v3_quant_filtered/`) was built to separate these. A second rope/payload mode near 5.06 Hz was found from the L = 0.90 m pulse runs (see `ROBUST_2D_SQUARE.md`).
- Pulse residual depends strongly on how tf = 6.667 s lines up with the swing period. That is why 0.5 m and 0.9 m are much worse than the other lengths. It is a baseline, not a trend.
- Nonrobust ZV is about 2× robust at every length, and it collapses at 0.5 m.

## Exact commands

Run from `~/crane_ws` with the lightweight stack running (`ros2 launch gantry_control mission_planner.launch.py start_encoder:=true start_joy:=false start_tracker:=false start_phase1_tracker:=false start_ic_cart:=false`). Each run asks for Enter before moving. Leave off `--execute` for a dry run. Change `L090` and `--rope-length-m` for other lengths; keep `--robust-*` at the 0.90 m model.

Set the encoder node's rope length to the physical length first. It was last left at 0.747 m (2026-09-25):

```bash
ros2 param set /encoder_serial_node rope_length_m 0.90
```

Pulse:

```bash
ros2 run gantry_control paper_single_test.py --method pulse \
  --root ~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/L090 \
  --rope-length-m 0.90 --axis x --target-distance-mm 1000 --vmax-mm-s 150 \
  --max-travel-mm 1050 --residual-window 10 \
  --trial pulse_physical_L090_rep06 --execute
```

Nonrobust ZV (0.90 m model):

```bash
ros2 run gantry_control paper_single_test.py --method nonrobust \
  --root ~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/L090 \
  --rope-length-m 0.90 --axis x --target-distance-mm 1000 --vmax-mm-s 150 \
  --max-travel-mm 1050 --residual-window 10 \
  --robust-zeta 0 --robust-t-scale 1.0 \
  --trial nonrobust_L090model_physical_L090_rep06 --execute
```

Robust ZVD (0.90 m model):

```bash
ros2 run gantry_control paper_single_test.py --method robust \
  --root ~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/L090 \
  --rope-length-m 0.90 --axis x --target-distance-mm 1000 --vmax-mm-s 150 \
  --max-travel-mm 1050 --residual-window 10 \
  --robust-zeta 0 --robust-t-scale 1.0 \
  --trial robust_L090model_physical_L090_rep06 --execute
```

AIS (IS2):

```bash
ros2 run gantry_control paper_single_test.py --method is2 \
  --root ~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/L090 \
  --rope-length-m 0.90 --axis x --target-distance-mm 1000 --vmax-mm-s 150 \
  --max-travel-mm 1050 --residual-window 10 \
  --k 0.2 --tau 3.7 --min-id-duration 0.45 --id-period 4.2 \
  --id-method zero-zeta-ls --eq21-input-model ideal_k --final-id-source zero_zeta \
  --zero-zeta-history-s 4.2 --zero-zeta-after-s 0.8 --is2-selection-mode latest \
  --estimate-deadline 3.6 --zv-t-min 0.2 --zv-t-max 1.45 \
  --trial isa_zerozeta_physical_L090_rep06 --execute
```

The full player command for every past run is saved as `RUN_COMMAND.sh` in its run folder.

## Where everything lives

| Path | What it is |
| --- | --- |
| `~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/L050 … L130/` | One folder per run: `raw.csv`, `residual_report.txt`, `RUN_COMMAND.sh`, `terminal.log`, `metadata.json`, `plots/`. Pulse and AIS runs also have `summary_metrics.csv` and a `.zip` |
| `scripts/paper_single_test.py` | Operator wrapper: one method, one length, one trial, self-contained output folder |
| `scripts/adaptive_paper_tdf_player.py` | Profiles `pulse`, `zv`, `robust`, `colleague-paper-closed` (IS2), plus online ID |
| `scripts/plot_residual_energy.py` | Residual energy per unit mass, E/m = ½ẋ² + ½(g/L)x² |
| `~/crane_ws/ops/make_final_async_paper_svgs.m` | MATLAB paper figures: representative time series (L = 1.30 m, rep 5), online ID convergence, residual energy and reduction vs pulse, modal decomposition. Writes PDF/PNG/SVG plus `paper_figure_statistics_report.txt` |
| OneDrive: `…/Project_05_Camera_Crane/Experiment/Final_Async_1000mm_v150_20260622/` | `BASE_DIR` for the MATLAB script. Holds `Figures_FinalAsync_SVG/` and `modal_final_v3_quant_filtered/modal_10s_results_gates_bestof10.csv`. **Not on the Jetson** |
| `docs/PAPER_TEST_PLAN_ADAPTIVE_INPUT_SHAPING.md` | Original test plan: methods, metrics, fairness rules |

Earlier campaigns leading up to this one, all in `paper_single_tests/`:

| Dates | Folder(s) | What changed |
| --- | --- | --- |
| 2026-06-08 | `encoder_L100_v150_x750`, `residual_energy_analysis/` | First encoder-based pulse/IS2/robust at L = 1.0 m, energy metric introduced |
| mid-June | `Initial_Data_Set_*`, `Second_Data_Set_L090_v150_x750` | 750–850 mm moves, multiple lengths |
| 2026-06-18 | `Final_IS2_L050 … L130_v150_x750` | IS2 at K = 0.05, τ = 2.0 s, integral ID, 750 mm |
| 2026-06-22/23 | `Final_Async_1000mm_v150_20260622` | **Final campaign:** 1000 mm, K = 0.2, τ = 3.7 s, zero-ζ ID |

The code for this campaign was committed on 2026-06-10 as `78bce78` ("Improve adaptive IS2 gantry experiments").

## Open issues before writing

- [x] **Extra L = 0.90 m runs moved out (2026-10-26, Jetson copy).** `L090/` held 9 later runs, not 6 as first written: 2026-06-24 (1 IS2, 1 ZV, 1 robust, 2 pulse) and 2026-09-10 (2 IS2 + 2 robust; one IS2 is labelled `unknown_physical_L`). They are now in `L090_extra/`, and `L090/` holds exactly 5 reps × 4 methods. The OneDrive copy that MATLAB reads still needs the same move.
- [ ] **Decide the framing.** Robust ZVD beats AIS on p2p at 4 of 5 lengths. The defensible story is: AIS needs no model, holds about 1.3–1.7° p2p / ≤ 0.19° RMS everywhere, and wins clearly when the model error is large (+31% at 0.5 m). A further sweep below 0.5 m or with a deliberately wrong robust model would strengthen this.
- [ ] **Explain AIS's p2p vs RMS gap.** Use the modal decomposition to show whether the extra AIS p2p is second-mode (≈ 5 Hz) or encoder content rather than the pendulum mode.
- [ ] **Report the move-time cost.** AIS finishes about 3.5–4 s after ZVD because of the slow K·Vmax identification phase. Reviewers will ask about this.
- [ ] **Name the metric window.** State that residuals cover the full 10 s from command stop (guard 0 s), and whether the paper uses the 0.2 s guard (the MATLAB modal analysis filters to `gate_after_stop_s = 0.20`).
- [ ] **Sync the figures.** Make sure the OneDrive copy matches the Jetson folder, and commit `make_final_async_paper_svgs.m`. It sits in `ops/`, outside the package; check whether `ops/` is tracked.
