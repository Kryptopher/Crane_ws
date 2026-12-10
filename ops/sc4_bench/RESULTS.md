# SC4-HUB timing and move-buffer tests (lab PC, 2026-12-09)

Tools in this folder:
- `sc4_bench.cpp`: read-only, motors disabled.
- `sc4_motion_bench.cpp`: streams X velocity, ±16 mm, zero net travel, with safety box and workspace checks.

Raw CSVs are on the PC in `~/crane_port/sc4_bench/results/`.

Setup:
- Cart at (500, 400) mm.
- Crane stack stopped.
- 2 ClearPath-SC nodes on one SC4-HUB (/dev/ttyXRUSB0).

## 1. Read transactions (motors disabled)

Times are median ms per cycle. "par" = the reads issued from separate threads, so they overlap on the network.

| baud | 1 read | 2 seq | 2 par | 4 seq | 4 par (queue 3) | 4 par (queue 6) |
|---|---|---|---|---|---|---|
| 115200 | 1.82 | 3.52 | 2.67 | 7.33 | 4.41 | – |
| 230400 (current) | 1.07 | 2.10 | 1.45 | 4.25 | 2.56 | 2.34 |
| 460800 | 0.64 | 1.29 | 0.90 | 2.67 | – | 1.42 |
| 921600 | 0.53 | 1.03 | 0.70 | 2.10 | – | 1.06 |
| 1036800 | port open fails (Linux serial layer) | | | | | |

- There were no errors in any run that opened.
- Queue limit 1 makes the parallel reads as slow as sequential ones. This confirms that the gain comes from sFoundation's commands-in-flight (`infcSetCmdQueueLimit`, default 3, max 14).
- Wire time vs overhead (from the 115200 and 230400 single-read times): about 0.75 ms of each 1.07 ms read at 230400 is wire time, and about 0.32 ms is fixed overhead. So baud rate matters.
- 460800 and 921600 are above Teknic's documented SC-HUB range. The nodes accepted them, and 230400 opened normally afterwards.

## 2. Velocity streaming and the 16-move buffer (motors enabled)

How the controller sends velocity today: `cpmForkMoveVelEx(..., MG_MOVE_VEL_IMMEDIATE)`.
- sFoundation ignores that style and sends a normal queued velocity move.
- The return code and the move buffers left are discarded.

The tests call `iscForkMoveVelQueued` directly and log both.

| run (5 s, 100 mm/s peak) | cycles done | min free buffers | write errors | cycle work (median) | cmd → motor velocity lag |
|---|---|---|---|---|---|
| 230400, 100 Hz, seq (as today, vel every cycle) | 500/500 | 14 | 0 | 7.3 ms | 11 ms |
| 230400, 100 Hz, par | 500/500 | 14 | 0 | 4.8 ms | 10.5 ms |
| 230400, 200 Hz, seq | 700/1000 (can't keep up) | 14 | 0 | 7.0 ms | 10 ms |
| 230400, 200 Hz, par | 1000/1000 | 14 | 0 | 4.6 ms | 7 ms |
| 230400, 250 Hz, par (×6 runs) | about 1075/1250 | 3-14 | 0 | 4.6 ms | 7-7.5 ms |
| 230400, 250 Hz, par, send-on-change (×2) | 1250/1250 | 14 | 0 | 3.2 ms | 6.5-7 ms |
| 921600, 250 Hz, par | 1250/1250 | 13 | 0 | 2.4 ms | 6 ms |
| 921600, 400 Hz, par | 2000/2000 | **0** | **631 MN_ERR_CMD_MV_FULL** | 2.4 ms | **50 ms** |
| 921600, 500 Hz, par | 2050/2500 | **0** | **798** | 2.4 ms | **50 ms** |
| 921600, 500 Hz, par, send-on-change | 2500/2500 | 0 (during the sine) | 242 | 1.6 ms | – |

Findings:
1. **The drive retires at most about 330-340 velocity moves per second (about 3 ms each).**
   - Command faster than that and the 16-move buffer fills, then every write fails with `MN_ERR_CMD_MV_FULL`.
   - Accepted moves then run about 16 × 3 ms ≈ 50 ms late. That is the measured lag.
   - This is the buffer problem seen before.
2. **Below that rate, the buffer normally holds 14 free (2 in use) at every rate, and the style byte (0 or 16) makes no difference.**
   - At 250 Hz, short dips (down to 3-5 free) happen when the same zero velocity is sent repeatedly right after a stop. They drain about 1 slot per 2 cycles.
   - Sending only when the command changes (plus a keepalive) removed the dips in every run.
3. **The lag is dominated by the command period, not the drive.**
   - Lag is about 10.5-11 ms at 100 Hz, about 7 ms at 200 Hz and about 6 ms at 250 Hz. The velocity read precedes the write in each cycle, so lag ≈ period + about 1-2 ms of drive response.
   - The 15-24 ms estimated earlier from the paper-run logs, with velocity read every 2nd cycle, overstated the drive's share.
4. **Overlapping the per-motor I/O (one thread per motor, queue limit 6) cuts a full cycle from 7.3 to 4.6 ms at 230400, and to 2.4 ms at 921600.**
   - A full cycle here means both positions, both velocities and both writes.

## Suggested controller changes (not made yet)

1. Check the return code and `bufsLeft` of every velocity write.
   - Log them.
   - If free buffers fall low, skip or flag the command and warn.
   - Never drop commands silently.
2. Send a velocity only when it changes, plus a keepalive.
3. Do motor I/O on one thread per motor, with `infcSetCmdQueueLimit(…, 6)`.
4. Raise the control rate to 200 Hz, with velocity read every cycle. This works at 230400.
5. Optionally, 250 Hz at 921600 after a long soak test with the motors running. 921600 is outside Teknic's documented range.
6. Keep the command rate well under about 330 Hz.

## 3. Long-stroke runs (2026-12-10, ±250 mm, 300 mm/s, 1000 mm/s²)

Setup:
- `--profile long`: from (500, 500) mm, go +250, then -250, then back to the start.
- Each run took about 5.1 s.
- Overlapped I/O, queue 6. "dd100" = send-on-change with a 100 ms keepalive.

| run | cycles | min free buffers | write errors | cycle work median / p99 | end offset |
|---|---|---|---|---|---|
| 230400, 100 Hz, seq (as today) | 514/514 | 14 | 0 | 7.20 / 7.70 ms | 0.09 mm |
| 230400, 100 Hz, par | 514/514 | 14 | 0 | 4.69 / 5.34 ms | 0.03 mm |
| 230400, 200 Hz, par | 1027/1027 | 13 | 0 | 4.58 / 5.04 ms (period 5 ms) | 0.05 mm |
| 230400, 200 Hz, par, dd100 | 1027/1027 | 14 | 0 | 3.21 / 5.07 ms | 0.06 mm |
| 230400, 250 Hz, par, dd100 | 1284/1284 | 14 | 0 | 3.17 / 5.01 ms (period 4 ms) | 0.28 mm |
| 921600, 200 Hz, par | 1027/1027 | 13 | 0 | 2.41 / 2.72 ms | 0.05 mm |
| 921600, 250 Hz, par | 1284/1284 | 11 | 0 | 2.41 / 2.78 ms | 0.00 mm |
| 921600, 250 Hz, par, dd100 | 1284/1284 | 14 | 0 | 1.75 / 2.75 ms | 0.00 mm |
| 921600, 250 Hz, par, dd100, 375 mm/s | 1173/1173 | 14 | 0 | 2.06 / 2.78 ms | 0.05 mm |

Findings:
- **Tracking is the same in every configuration.** The RMS difference between commanded and measured velocity was 2.0-2.6 mm/s at 300 mm/s.
  - The lag fit is not reliable on these smooth trapezoids, so use the step tests (section 2) for lag.
- **At 230400, 200-250 Hz has no headroom.** The p99 cycle work is about 5 ms, at or above the period.
- **At 921600, 250 Hz uses under 3 ms of the 4 ms period.**
- **Buffers dip to 11-13 free without send-on-change, and never go below 14 with it.**

## 4. In the controller (motor-io-timing branch, mission planner on the PC)

| step | settings | result |
|---|---|---|
| 1 | defaults | 8558 writes, 0 errors, buffers 14 |
| 2 | parallel I/O, queue 6 | 0 errors. Read 2.6/4.2 ms vs 3.3/5.5 before; the E-stop read makes node B's job 3 transactions |
| 3 | + 921600 | read 1.1-1.9 ms. **242 MV_FULL drops: JOG started while a MISSION move was still running** (the velocity commands queued behind the position move). Not related to the baud rate |
| 4 | + 200 Hz, velocity every cycle | read about 1.8 ms. **Buffer full about 60 ms after the payload stabilizer finished**: TRAJ kept writing the same zero every cycle. Led to `velocity_write_on_change` |
| 5 | step 4 + `velocity_write_on_change:=true` | 1994 writes sent, 7246 skipped, 0 errors, buffers 14 through homing, moves, jog and a stabilizer run. Fixes the step 4 problem |

## 5. Tracking a continuously changing trajectory (2026-12-10, `traj_track_test.py`)

Reference: 60.5 s of X and Y sine sweeps (0.9 → 3 Hz), small circles at varying speed, and a 0.9–4 Hz multisine. It stays within 70 mm of the start, at ≤ 300 mm/s and ≤ 3 m/s². The script streams it on `/traj_cmd` at 500 Hz. It logs the controller's cart position every cycle and fits the delay that best lines the cart up with the reference. Payload on, L ≈ 0.9 m. Raw logs: PC `~/crane_port/sc4_bench/results/track/`.

| run | controller settings | lag | error RMS / max | RMS with lag removed | cycle p99 / max | write drops | end offset x, y |
|---|---|---|---|---|---|---|---|
| A | default: 100 Hz, sequential, 230400 | 19.0 ms | 2.70 / 6.25 mm | 0.24 mm | 16.2 / 16.7 ms | 0 | −0.16, −0.22 mm |
| B | 200 Hz, parallel, queue 6, 921600, write on change | 10.0 ms | 1.46 / 3.40 mm | 0.15 mm | 7.4 / 7.9 ms | 0 | −0.30, −0.05 mm |
| C | as B at 250 Hz | 10.5 ms | 1.70 / 4.06 mm | 0.83 mm | 7.3 / 7.8 ms | **202 (motor A)** | 1.05, −0.67 mm |
| D | as B, reference streamed 10 ms early | −0.5 ms | 0.51 / 1.02 mm | 0.50 mm | 7.4 / 8.6 ms | 0 | −0.30, 0.58 mm |

Findings:
- **On a continuously changing trajectory the error is almost entirely delay.** Removing the best-fit lag leaves 0.15–0.24 mm RMS in A and B.
- **200 Hz with overlapped I/O at 921600 halves the delay (19 → 10 ms) and the error (2.70 → 1.46 mm RMS).** The 100 Hz loop's irregular cycles (up to 16.7 ms) account for much of A's 19 ms, more than the bench's 11 ms estimate.
- **250 Hz overflows motor A's 16-move buffer** when every cycle carries a new velocity: 202 commands dropped, causing drift. Motor B stayed at 14 free. **200 Hz is the practical limit** for streamed, continuously changing commands.
- **Lead compensation works.** Streaming the reference 10 ms early removes the lag. The error drops to 0.51 mm RMS, about 5× better than today, and what's left is slow drift, because the stream sends velocity only. A position-correction term in the streamer would remove that drift.

## 6. Drive (ClearView) settings (2026-12-10, `sc4_drive_settings.cpp`, read-only)

Both drives: CPM-SCSK-2331S-RLSA, firmware 1.7.12. Full ClearView configs are backed up in `drive_config/` (load them in ClearView to restore).

| setting | value (both drives) |
|---|---|
| Jerk limiting | RAS, time **off** (ClearView); register `CmdTuneReg = &H00050080` |
| Delay the drive reports for it (`JrkLimitDelay`) | 2.66 ms. RAS is already off, so this is a fixed drive delay, not smoothing that can be turned down |
| Acceleration / velocity limit | 100,000 RPM/s, 2800 RPM (the controller writes these at every enable) |
| Stop deceleration | 136,718 counts/s², about 4.3 m/s² at the cart |
| Following-error shutdown | 800 counts = 1 motor revolution, about 25 mm of belt |
| Torque limit / max motor speed | 100 % / about 4100 RPM |
| RMS max (ClearView) | 3 % |

The two drives have different servo tuning gains (Kv, Kp, Ki, Kfv, Kfa) from separate auto-tuning; they were left as they are.

Lag budget at 200 Hz (10 ms total, section 5): about 2.5 ms waiting for the next cycle, about 1–2 ms ROS stream and hub write, about 1–2 ms measurement offset (timestamp after the read), about 2.7 ms fixed drive delay. None of the drive settings can reduce it further. Lead compensation (run D) is the practical fix.

Note: the RAS register is stored in drive flash (sFoundation `PT_CFG_T`), so a change from software would survive a power cycle.

## 7. Small velocity commands stall the drive queue (2026-12-10, `sc4_small_vel_probe.cpp`)

Symptom on the crane: dashboard shapes (CSV mode, 200 Hz, write-on-change) filled a drive's
16-move queue within 0.1 s of starting; once it was 17,000+ commands dropped, lasting through
IDLE/JOG until an E-stop. Drive status at the time: no alert, not blocked, no armed trigger,
MoveDone=0, InMotion=0.

Bench (motors enabled, sub-mm motion, 230400 baud):
- After a velocity move of 0.1–5 counts/s, the following zero-velocity move never reports done,
  and later moves are then consumed at roughly one per encoder count of motion, so at slow speeds
  they pile up (6 writes 5 ms apart: 14 → 8 buffers free). After a 20 counts/s move the stop
  completes in about 28 ms and the queue behaves normally.
- Shape-like profile (1 Hz sine, 100 counts/s peak, 0.5 s (1-cos) ramps, 200 Hz, write-on-change),
  two runs back to back per motor:

| Per-motor speeds below this sent as zero | Lowest free buffers | Dropped per run | Final stop done |
|---|---|---|---|
| none | 0 | 31–422 | never |
| 2 counts/s | 0 | 15–84 | 71–225 ms |
| 10 counts/s | 6 | 0 | 1.4 ms |
| 25 counts/s | 14 | 0 | 1.8 ms |

Fix: `gantry_controller` parameter `velocity_deadband_cps` (default 25 counts/s = 0.8 mm/s of
belt; 0 disables). Backstop: a full buffer logs the drive status, and if it stays full for 50 ms
both queues are flushed (NodeStop) — note this flush alone does not clear the stalled state.
