# Where the paper data lives

Surveyed on the Jetson on 2026-12-09. `crane_ws/log/`, `crane_ws/logs/` and `AIS/ais_sim/out/` are ignored by git,
so everything marked "Jetson only" exists only on the Jetson's SD card. On 2026-12-09 the CEP, MSSP and adaptive NZIC
data listed below were copied to the lab PC in `~/paper_data_backup/` (same paths below it; file counts checked).

## CEP paper (adaptive input shaping, AIS)

| What | Where | Size | Backed up |
|---|---|---|---|
| Hardware experiments, L = 0.5 to 1.3 m | `~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/` (L050, L070, L090, L090_extra, L110, L130) | 255 MB | PC backup; a copy is also on OneDrive (`Project_05_Camera_Crane/Experiment/`), per `FINAL_ASYNC_AIS_PAPER_HANDOFF_2026-10-26.md` |
| Simulation code, paper sections, final figures | `~/AIS` (git, pushed) and `~/ais-release` (public) | | GitHub |
| Simulation outputs the figures are redrawn from | `~/AIS/ais_sim/out/` (514 files) | 190 MB | PC backup |
| Experiment analysis: MATLAB modal analysis and boxplots (8 `.m`), results `modal_final_v3_quant_filtered/`, 38 figures in `Figures_FinalAsync_SVG/`, boxplot tables and run copies in `extras/` | `~/from_windows/` | 347 MB | PC `~/paper_data_backup/from_windows` |

## MSSP paper (nonzero initial condition, NZIC)

| What | Where | Size | Backed up |
|---|---|---|---|
| Set 1 (0.9 m, X / V / XV, zero-IC vs IC-aware) and set 2 (robustness, L080 to L100), paper section and figures, analysis scripts | `~/crane_ws/log/nzic_ic/` | 1.1 GB | PC backup |

## Adaptive NZIC paper (adaptive input shaping with a nonzero initial condition)

Described in `src/gantry_control/gantry_control/docs/ADAPTIVE_IS_PAPER_HANDOFF_2026-10-26.md`; Overleaf sections in
`docs/overleaf_nonzero_ic/`. The reference runs, the professor campaign folder, the `professor_*` files, the mismatch zip and `decay_sweep_*` are in the PC backup; the earlier development runs are Jetson only.

| What | Where | Dates |
|---|---|---|
| Adaptive NZIC reference run (L = 0.9144 m, 18°, 1000 mm at 750 mm/s; rep02 is the paper run) | `log/nzic_position_peak_18deg_1000mm_v750_rep*`, also the 10° runs `log/nzic_position_peak_10deg_*` | 2026-09-14 |
| Two- vs five-switch robustness for the professor (nominal L = 0.88265 m, perturbed L = 0.71755 m) | `log/nzic_two_vs_five_switch_campaign_20260916/` (runs, `campaign_metrics.csv`, figures, `system_id/`), the loose `log/professor_*` files (159) and `log/nzic_professor_mismatch_four_runs_20260916.zip` | 2026-09-15 to 16 |
| Amplitude-bias campaign behind the gain 1.14 (supporting) | `log/decay_sweep_*` and the runs listed in `docs/AMPLITUDE_BIAS_CAMPAIGN_2026-09-04.md` | 2026-09-04 |
| Earlier adaptive NZIC development (`nonzero_ic_adaptive_*`, `nzic_adaptive_demo_*`, `final_nonzero_ic_*`, five-switch tuning `nonzero_ic_five_switch_*`) | loose files in `log/` | 2026-08 to 2026-09 |

## HMIS (human-machine input shaping)

No recorded hardware runs were found on the Jetson: nothing named hmis, no CSV with the HMIS topics
(`/hmis/human_cmd`, `/hmis/shaped_cmd`), no HMIS controller in the dashboard logs, and no rosbags after June.
The package README only writes simulation CSVs to `/tmp`. If HMIS runs exist they were recorded elsewhere.

## Earlier work, not cited by any paper's current files

Kept for now.

| What | Where | Dates |
|---|---|---|
| Other runs in `paper_single_tests` (Final_IS2_L*_v150_x750, encoder tests, drift tests) | `log/paper_single_tests/` minus the Final_Async folder | 2026-06 to 2026-09 |
| Other NZIC runs (`nonzero_ic_*` not listed above) | loose files in `log/` | 2026-08 to 2026-09 |
| Pendulum identification (`pulse_free_swing_id*`, `coupling_id_*`, `pulse_id*`) | `log/` | 2026-09 |
| Early AIS tests and plots (`Adaptive_Input_Shaping_*`, `plots*`, `*compare_pulse*`, `IS2_step_*`) | `log/` | 2026-06-04 |
| Payload stabilizer runs | `log/payload_stabilizer/` (232 MB) | 2026-06 to 2026-12 |
| Payload tracker / camera logs | `~/payload_logs` (533 files), `crane_ws/logs/robust_2d`, `ops/Payload_Tracker_Updated/logs` | 2026-05 to 2026-08 |
