# Dashboard run presets

Each `*.json` here appears in the dashboard's **Runs** tab. The dashboard runs
`bash <script> <tag>` in the script's folder, shows its output, and on exit
reads the newest file matching `summary_glob` (with `{tag}` replaced).

Fields: `name`, `description`, `setup` (shown before starting), `script`,
`summary_glob`, optional `reference` (`label` plus `[min, max]` per summary key).
Paths may start with `~`. Stop sends Ctrl+C to the run, as in a terminal.
