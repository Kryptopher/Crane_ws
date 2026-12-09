# Where the paper data lives

Surveyed on the Jetson on 2026-12-09. `crane_ws/log/`, `crane_ws/logs/` and `AIS/ais_sim/out/` are ignored by git,
so everything marked "Jetson only" exists only on the Jetson's SD card until it is backed up.

## CEP paper (adaptive input shaping, AIS)

| What | Where | Size | Backed up |
|---|---|---|---|
| Hardware experiments, L = 0.5 to 1.3 m | `~/crane_ws/log/paper_single_tests/Final_Async_1000mm_v150_20260622/` (L050, L070, L090, L090_extra, L110, L130) | 255 MB | Jetson only; a copy is on OneDrive (`Project_05_Camera_Crane/Experiment/`), per `FINAL_ASYNC_AIS_PAPER_HANDOFF_2026-10-26.md` |
| Simulation code, paper sections, final figures | `~/AIS` (git, pushed) and `~/ais-release` (public) | | GitHub |
| Simulation outputs the figures are redrawn from | `~/AIS/ais_sim/out/` (514 files) | 190 MB | Jetson only |

## MSSP paper (nonzero initial condition, NZIC)

| What | Where | Size | Backed up |
|---|---|---|---|
| Set 1 (0.9 m, X / V / XV, zero-IC vs IC-aware) and set 2 (robustness, L080 to L100), paper section and figures, analysis scripts | `~/crane_ws/log/nzic_ic/` | 1.1 GB | Jetson only |

## Earlier work, not cited by either paper's current files

Kept for now. Not referenced by the AIS repo, the NZIC paper folder or its analysis scripts.

| What | Where | Dates |
|---|---|---|
| Other runs in `paper_single_tests` (Final_IS2_L*_v150_x750, encoder tests, drift tests) | `log/paper_single_tests/` minus the Final_Async folder | 2026-06 to 2026-09 |
| Two- vs five-switch NZIC campaign | `log/nzic_two_vs_five_switch_campaign_20260916/` and 4 zips of it | 2026-09-16 |
| Earlier NZIC runs (`nonzero_ic_*`, `professor_*`, `nzic_*` loose CSVs) | loose files in `log/` | 2026-08 to 2026-09 |
| Pendulum identification (`pulse_free_swing_id*`, `coupling_id_*`, `decay_sweep_*`, `pulse_id*`) | `log/` | 2026-09 |
| Early AIS tests and plots (`Adaptive_Input_Shaping_*`, `plots*`, `*compare_pulse*`, `IS2_step_*`) | `log/` | 2026-06-04 |
| Payload stabilizer runs | `log/payload_stabilizer/` (232 MB) | 2026-06 to 2026-12 |
| Payload tracker / camera logs | `~/payload_logs` (533 files), `crane_ws/logs/robust_2d`, `ops/Payload_Tracker_Updated/logs` | 2026-05 to 2026-08 |
