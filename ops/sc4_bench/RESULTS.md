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
