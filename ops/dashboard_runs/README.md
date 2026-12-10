# Dashboard run presets

Each `*.json` here appears in the dashboard's **Runs** tab. The dashboard runs
`bash <script> <tag>` in the script's folder, shows its output, and on exit
reads the newest file matching `summary_glob` (with `{tag}` replaced).

Fields: `name`, `description`, `setup` (shown before starting), `script`,
`summary_glob`, optional `reference` (`label` plus `[min, max]` per summary key).
Paths may start with `~`. Stop sends Ctrl+C to the run, as in a terminal.

## Method comparison set (`m1`–`m6`)

Every method makes the same 1000 mm X move at vmax 375 mm/s on the 0.9 m rope; logs go to
`~/crane_ws/log/pc_compare/L090/methods_x1000_v375/runs/<method>_<tag>.csv`. The scripts are in
`scripts/`.

| Preset | Method | Start | Source of the arguments |
|---|---|---|---|
| m1 | Unshaped pulse | rest | paper `--profile pulse` (v150 runs), vmax 375 |
| m2 | ZV, zero IC | rest | paper `--profile zv`, 0.9 m model |
| m3 | ZVD, zero IC | rest | paper `--profile robust`, 0.9 m model |
| m4 | Adaptive IS2 (online ID) | rest | paper `colleague-paper-closed` (A0 0.2, tau 3.7 s); paper ran 150 mm/s |
| m5 | NZIC non-robust (two-switch) | 6° swing, phase-locked | paper set 2 nominal (MSSPNZIC_phaselock) |
| m6 | NZIC robust (three-pulse) | 6° swing, phase-locked | paper set 2 nominal (MSSPNZIC_phaselock) |
