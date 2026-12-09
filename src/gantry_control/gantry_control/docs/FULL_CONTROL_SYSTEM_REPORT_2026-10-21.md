# Full Crane Control System Report

**System:** Two-axis CoreXY overhead crane research platform  
**Software:** ROS 2 Humble on NVIDIA Jetson Orin Nano  
**Workspace:** `/home/sanjay/crane_ws`  
**Report date:** October 21, 2026  
**Repository state used for this report:** branch `amplitude-bias-correction`, commit `9cadab0`, with additional uncommitted experimental and plotting work

## 1. System purpose

The platform is a two-axis overhead crane used to study payload-swing suppression during planar trolley motion. The control stack supports conventional motion, shaped zero-initial-condition motion, adaptive nonzero-initial-condition (NZIC) motion, robust multi-switch NZIC experiments, and one- or two-mode shaped square maneuvers.

The main research objective is to move the trolley to a commanded location while minimizing residual payload oscillation. Unlike a conventional input-shaping experiment that assumes a stationary payload, the NZIC work explicitly allows the payload to have nonzero displacement and/or velocity before trolley motion begins.

## 2. Physical system

### 2.1 Gantry

- Two ClearPath servo motors drive a CoreXY belt transmission through a Teknic SC4-HUB.
- The Jetson communicates with the SC4-HUB through USB at a configured network rate of 230400 baud.
- The effective motor-to-belt radius used by the controller is
  \[
  r_{\mathrm{eff}}=\frac{0.01989}{5}=0.003978\ \mathrm{m},
  \]
  using a 19.89 mm pulley radius and a 5:1 transmission ratio.
- The motor feedback conversion uses 800 counts per motor revolution.
- The controller-level Cartesian velocity ceiling is 1.0 m/s; experiments normally use lower limits.
- The configured workspace limit is 1.15 m per Cartesian axis. Mission-position targets are restricted to the positive homed workspace; the low-level velocity safety check trips if the magnitude of either Cartesian coordinate exceeds 1.15 m.

The CoreXY kinematics are implemented as

\[
\ell_A=-x-y,\qquad \ell_B=-x+y,
\]

and therefore

\[
x=-\frac{\ell_A+\ell_B}{2},\qquad
y=\frac{\ell_B-\ell_A}{2}.
\]

The same transformation is applied to velocity. Cartesian commands are converted to the two motor speeds, and the two motor commands are written as a synchronized velocity pair.

### 2.2 Payload and suspension

- The payload is suspended as a pendulum beneath the trolley.
- Rope length is adjustable and is entered at runtime because it is used to convert measured angles to relative displacement.
- The current encoder configuration file contains a nominal 36 in value, or 0.9144 m, but individual experiments have used other measured lengths.
- The controller treats pitch as X-axis swing and roll as Y-axis swing.
- Positive pitch corresponds to payload motion in +X.
- The roll measurement is inverted in software so positive Y payload motion has the positive control-system sign.

For encoder angles \(\theta_x\) and \(\theta_y\), the encoder bridge computes

\[
r_x=L\sin\theta_x,\qquad
r_y=L\sin\theta_y,
\]

\[
r_z=-L\cos\theta_x\cos\theta_y.
\]

Here \(r_x,r_y,r_z\) are payload position relative to the trolley. Relative velocity is obtained from timestamped finite differences and an exponential moving average. For an NZIC calculation, absolute payload velocity along an axis is the relative payload velocity plus the measured trolley velocity.

### 2.3 Payload encoder hardware

- An Arduino Mega 2560 collects two 21-bit absolute magnetic encoder channels.
- Resolution is \(2^{21}=2{,}097{,}152\) counts/revolution, approximately 0.000172 deg/count.
- The serial connection operates at 500000 baud.
- The ROS publisher is configured for 100 Hz and capped at 200 Hz.
- The Arduino acquisition timestamp is unwrapped and mapped to the Jetson monotonic clock, allowing derivatives to use sample time rather than USB arrival time.
- Absolute-count wrapping is removed before applying the software zero.
- The node keeps a latest-sample queue and discards superseded queued observations instead of replaying stale samples as current data.
- A packet is considered stale after 25 ms under the present configuration; stale pose samples are not republished as live measurements.
- Gyroscope and radio-status fields are supported by the serial protocol, but the encoder measurements are the active swing-feedback source for the experiments described here.

Primary encoder topics are:

| Topic | Contents |
|---|---|
| `/payload/pose_e` | Time, pitch angle, roll angle, pitch count, roll count |
| `/payload/pose_e_rel` | Angles, relative XYZ displacement, filtered and raw relative velocity, sample age |
| `/payload/encoder/diagnostics` | Raw counts, timing, parse errors, stale flag, wrapping, sequence and queue diagnostics |

### 2.4 Optional camera perception

An OAK camera and AprilTag payload tracker are available as an independent perception path. The camera is fixed on a tripod, not mounted on the trolley. The tracker can publish `/payload/state`, legacy pose arrays, and an annotated compressed image. Mount rotation and sign calibration transform camera coordinates into the crane frame.

Camera tracking is currently opt-in in the Mission Planner launch because encoder feedback is the primary experimental signal and disabling the camera reduces processor and executor load. The separate initial-condition cart is also opt-in and is not part of the present adaptive NZIC demonstration.

## 3. Computing and communications

- Main computer: NVIDIA Jetson Orin Nano development kit.
- Operating system environment: Linux with ROS 2 Humble.
- The Jetson has been tested in `MAXN_SUPER` power mode with six CPU cores fixed at 1.728 GHz, GPU at 1.02 GHz, memory controller at 3.199 GHz, and fan at full speed.
- ROS 2 DDS shared-memory transport is disabled through the supplied Fast DDS profile to avoid local shared-memory transport problems.
- Gantry control, encoder publication, dashboard service, data logging, and research controllers run as separate ROS 2 nodes.

## 4. ROS 2 architecture

```mermaid
flowchart LR
    E[Payload pitch/roll encoders] --> M[Arduino Mega 2560]
    M -->|500 kbaud USB serial| EN[encoder_serial_node]
    EN -->|pose_e_rel + diagnostics| EXP[Research trajectory player]

    CAM[Optional OAK + AprilTags] --> PT[payload tracker]
    PT -->|PayloadState + image| UI[Mission Planner dashboard]

    EXP -->|atomic timed profile service or TrajCmd stream| GC[gantry_controller]
    JOY[Joystick] --> GC
    UI -->|mode, enable, home, move, E-stop| GC

    GC -->|CoreXY motor commands| HUB[Teknic SC4-HUB]
    HUB --> A[ClearPath motor A]
    HUB --> B[ClearPath motor B]
    A -->|position + velocity| GC
    B -->|position + velocity| GC
    GC -->|GantryState + timing diagnostics| EXP
    GC --> UI

    EXP --> LOG[Per-run CSV]
    LOG --> PLOT[Automatic PNG/SVG + JSON summary]
```

### 4.1 Default Mission Planner composition

`mission_planner.launch.py` currently starts:

- `gantry_controller`;
- `joy_node`;
- `encoder_serial_node` at 100 Hz;
- `crane_dashboard_server` on port 8081.

Camera trackers, the general experiment logger, and the separate IC cart are disabled by default. This lightweight arrangement is deliberate for timing-sensitive encoder experiments.

### 4.2 Principal ROS interfaces

| Interface | Role |
|---|---|
| `/gantry/state` | Homed Cartesian position and velocity, motor feedback, mode, enable, E-stop and timing state |
| `/traj_cmd` | Buffered, streamed and playback trajectory messages |
| `/gantry/set_mode` | Select IDLE, HOME, JOG, CSV, TRAJ, MISSION or ZV_JOG |
| `/gantry/enable`, `/gantry/disable` | Motor enable/disable |
| `/gantry/move_to` | Point-to-point Cartesian mission move |
| `/gantry/force_home` | Begin or establish the homing reference |
| `/gantry/estop`, `/gantry/clear_estop` | Software E-stop and explicit reset |
| `/gantry/execute_timed_profile` | Atomically load a future-start staircase profile |
| `/gantry/home_sensors` | Raw SC4 digital inputs plus interpreted home states |
| `/gantry/read_timing` | Per-read and per-write timing breakdown |
| `/gantry/traj_latency` | Command receipt, application, motor-write and feedback timestamps |

## 5. Low-level gantry controller

### 5.1 Control loop

The C++ gantry controller runs a 100 Hz control loop. Every cycle performs:

1. physical E-stop input check;
2. motor-position reads and selected motor-velocity reads;
3. CoreXY forward kinematics;
4. workspace validation;
5. execution of the active mode;
6. timing and state publication.

Motor velocities can be polled less frequently than motor positions because each SC4 value read is a separate network transaction. The current setting reads measured motor velocity every second control cycle. Trolley velocity is selected from Teknic measured velocity by default; a filtered position derivative is also logged.

### 5.2 Motion modes

- **IDLE:** zero motion.
- **HOME:** sequential sensor-based homing.
- **JOG:** dead-man joystick Cartesian velocity with a command watchdog.
- **MISSION:** position moves using the Teknic position interface and configured velocity/acceleration limits.
- **CSV:** time-indexed staircase playback from a stored velocity profile.
- **TRAJ:** buffered waypoints, realtime STREAM commands, or an atomic controller-timed profile.
- **ZV_JOG:** shaped manual motion using a three-impulse ZVD sequence.

### 5.3 Controller-timed profiles

Timing-critical input-shaping profiles are sent through `/gantry/execute_timed_profile`. The request contains an absolute ROS start epoch and up to 16 velocity knots. The controller requires:

- enabled, homed, non-E-stopped TRAJ mode;
- an initial knot at zero relative time;
- strictly increasing finite knot times;
- velocities within the 1.0 m/s controller limit;
- a final zero-velocity knot;
- total profile duration below 60 s; and
- a start epoch 0.10--5.0 s in the future.

The complete profile is accepted atomically. It is then mapped to the controller's steady clock. Near the requested epoch or switch, the 100 Hz control thread sleeps only for the final fraction of a cycle, capped at approximately 12 ms. For precise profiles, a motor API write occurs only at the initial knot and actual switch boundaries, avoiding repeated multi-millisecond USB writes between constant-velocity segments.

Realtime STREAM mode remains available for continuously changing research commands and has a 0.5 s watchdog. If commands stop arriving, commanded velocity goes to zero.

## 6. Homing and safety

### 6.1 Homing

The active homing mode reads SC4-HUB digital inputs directly:

| Function | SC4 input | Polarity |
|---|---|---|
| Back/Y home | Node 0 input A | Active low |
| Left/X home | Node 1 input B | Active high |
| E-stop backup | Node 1 input A | Active low, normally closed |

Homing first seeks in negative Y until the back sensor is active, then seeks in negative X until the left sensor is active. Three consecutive active samples are required. The current motor encoder positions become the home offsets and Cartesian position is set to zero.

Automatic homing is enabled before TRAJ and mission execution when the controller has not yet established a home reference.

### 6.2 Safety layers

1. The primary safety path should be the SC4 Global Stop or another external safety-rated circuit.
2. A normally closed E-stop is also monitored in the 100 Hz controller loop. Activation or a broken wire commands an abrupt `NodeStop` on both motors and latches E-stop state.
3. Releasing the button does not resume motion; an explicit clear-E-stop command is required.
4. Encoder-derived workspace limits clamp outward velocity near the boundary and latch an E-stop if position exceeds the configured limit.
5. Research players independently check start position, predicted switch-event positions, directional travel, feedback freshness, encoder health, controller mode, enable state and E-stop state.
6. NZIC profiles are rejected when gains violate their configured command-speed bound or when forward-only motion is required but the solution contains reversal.
7. All hardware motion is initiated by the human operator. Development and analysis tools do not enable, home, jog or run the gantry.

## 7. Payload dynamic model

For one horizontal axis, the undamped linear model is

\[
\ddot p+\omega_n^2(p-q)=0,\qquad \dot q=u,
\]

where \(p\) is absolute payload position, \(q\) is trolley position, and \(u\) is commanded trolley velocity. With relative swing \(r=p-q\), trolley acceleration acts as the excitation input:

\[
\ddot r+\omega_n^2r=-\ddot q.
\]

The ideal simple-pendulum small-angle frequency is

\[
\omega_0=\sqrt{g/L}.
\]

In the real apparatus, the effective dynamic length can differ from a tape-measured hinge-to-center length because the payload is extended, its center of mass is uncertain, the suspension is not an ideal point mass, and structural compliance contributes additional dynamics.

## 8. Control methods available

### 8.1 Pulse baseline

A constant trolley velocity is commanded for \(t_p=D/V\), followed by zero. This is used as an unshaped baseline and for forced-response identification.

### 8.2 Zero-vibration and ZVD shaping

For an undamped single mode, a ZV shaper uses two impulses separated by

\[
T=\frac{\pi}{\omega_n},
\]

with amplitudes \([0.5,0.5]\). A ZVD shaper uses three impulses at \([0,T,2T]\) with amplitudes \([0.25,0.50,0.25]\) for zero damping. ZVD additionally forces the first derivative of residual vibration with respect to frequency to zero, trading additional duration for robustness to frequency error.

ZVD is available in manual shaped jog and model-based trajectory experiments.

### 8.3 Robust two-dimensional square

The square player executes +X, +Y, -X and -Y legs. A rope-mode ZVD can be convolved with a second structural-mode ZVD, producing nine positive impulses. The same shaper is applied to X and Y under the small-angle assumption. Each leg finishes its shaped stopping sequence before the next axis begins, preventing diagonal corner cutting.

The optional second mode is centered near 5.06 Hz from encoder-only pulse data. The NZIC square extension estimates initial pitch and roll with a robust sinusoidal fit. It corrects the first +X leg from measured pitch and replans +Y at the first corner from the newly measured roll state. All acceleration and deceleration weights are constrained nonnegative so a leg speeds up and slows down without reversing.

### 8.4 Adaptive nonzero-initial-condition shaping

This is the main one-axis experimental controller. Its phases are:

```text
telemetry/countdown
    -> bounded excitation
    -> capture positive swing peak t0
    -> fixed free-swing identification window
    -> solve and atomically arm profile
    -> shaped maneuver
    -> residual measurement
    -> automatic CSV/PNG/SVG/JSON output
```

#### Bounded excitation

The excitation controller moves the trolley away from and back to an anchor with a positive-axis raised-cosine reference. Excursion is increased cycle by cycle until measured swing amplitude reaches the requested band. Speed, slew rate, workspace, total excursion, angle and timeout bounds are enforced. The trolley returns to its anchor before free-swing identification starts.

#### Initial-condition definition

After excitation, the trolley holds zero. A confirmed positive position maximum defines \(t_0\). At that instant,

\[
x_0=r(t_0),\qquad v_0=0,
\]

where the zero velocity is imposed by the detected position extremum rather than a noisy one-sample derivative. The peak time is backdated to the encoder sample timestamp, removing the confirmation delay from the modeled initial condition.

#### Online frequency estimator

Over the fixed free-swing window, the system fits

\[
r(t)=b_0+C\cos\bigl(\omega(t-t_r)\bigr)
       +S\sin\bigl(\omega(t-t_r)\bigr).
\]

For every candidate frequency, \(b_0,C,S\) are solved by linear least squares. The selected frequency minimizes mean squared residual. The implementation evaluates a 401-point grid over 2.6--4.0 rad/s and refines the best interior grid cell. The fitted amplitude and normalized error are

\[
A=\sqrt{C^2+S^2},\qquad
\mathrm{NRMSE}=\frac{\mathrm{RMSE}}{A}.
\]

For the fixed ID-start method, the accepted window must span at least 99% of the requested \(\tau\), contain at least 100 samples, have amplitude at least 10 mm, have NRMSE no greater than 0.05, and not select a frequency within one grid step of either search boundary. Fitting runs in a worker thread so a 400-sample grid search does not block encoder callbacks.

The diagnostic effective length

\[
L_{\mathrm{eff}}=\frac{g}{\hat\omega^2}
\]

is a dynamic equivalent, not automatically the physical hinge-to-center length.

#### Finite-amplitude correction

The free-swing frequency measured near 18--20 deg is lower than the linear small-angle pole. The ideal pendulum correction uses the complete elliptic integral. The implementation evaluates it through the arithmetic-geometric mean. When encoder angle amplitude \(\theta_0\) is directly fitted, the correction does not require rope length.

The experimentally used form is

\[
\omega_{\mathrm{shaper}}
=\omega_{\mathrm{fit}}
\left[1+k_{\mathrm{nl}}\left(c_{\mathrm{pend}}(\theta_0)-1\right)\right],
\]

where \(c_{\mathrm{pend}}\) is the ideal finite-amplitude-to-small-angle factor. Several demonstrations used \(k_{\mathrm{nl}}=1.19\), an empirical gain accounting for the rig's stronger-than-ideal amplitude softening.

#### Closed-form two-switch NZIC schedule

Let \(D\) be target travel, \(V\) maximum command speed, and

\[
t_p=\frac{D}{V}.
\]

The command is formed by two shifted rectangular pulses:

\[
u(t)=
\begin{cases}
A_0V,&0\le t<T_s,\\
V,&T_s\le t<t_p,\\
A_1V,&t_p\le t<t_p+T_s,\\
0,&t\ge t_p+T_s,
\end{cases}
\]

with \(A_0+A_1=1\), so total travel is exactly \(Vt_p=D\).

For a captured state \((x_0,v_0)\) followed by a modeled delay \(\tau_d\), define

\[
\delta=\omega\left(\tau_d+\frac{t_p}{2}\right),
\]

\[
R=\frac{\omega x_0\cos\delta+v_0\sin\delta}
        {2V\sin(\omega t_p/2)},
\qquad
I=\frac{\omega x_0\sin\delta-v_0\cos\delta}
        {2V\sin(\omega t_p/2)}.
\]

With \(\alpha=(R-1)/I\), the switch phase is evaluated with a numerically stable `atan2` form equivalent to

\[
\phi_s=\operatorname{atan2}
\left(\frac{2\alpha}{1+\alpha^2},
      \frac{1-\alpha^2}{1+\alpha^2}\right),
\qquad T_s=\frac{\phi_s}{\omega},
\]

and

\[
A_1=-\frac{I}{\sin\phi_s},\qquad A_0=1-A_1.
\]

The implementation substitutes the solution back into the terminal dynamics and requires a numerically negligible modeled terminal displacement and velocity. It also rejects singular pulse durations, \(T_s\) outside the monotonic interval, excessive speed, workspace violations, or non-forward gains when forward-only execution is requested.

### 8.5 Five-switch robust NZIC experiment

A separate exact five-switch formulation adds specified insensitivity to frequency error. In the representative campaign, the compared schedules were:

\[
\mathbf A_2=[0.6635815,\ 0.3364185],
\quad
\mathbf T_2=[0,\ 0.8408474]\ \mathrm{s},
\]

and

\[
\mathbf A_5=[0.5287637,\ 0.1827541,\ 0.2031640,
0.0609180,\ 0.0244003],
\]

\[
\mathbf T_5=[0,\ 0.4766489,\ 0.9532977,
1.4299466,\ 1.9065955]\ \mathrm{s}.
\]

Both acceleration and deceleration sequences preserve unit gain and exact travel. The five-switch conditions additionally suppress the sensitivity derivative at the nominal frequency.

## 9. Timing characterization

The command path is

```text
research node -> ROS 2 service/topic -> C++ controller
-> SC4 motor API write -> ClearPath response -> motor encoder feedback
```

Instrumented 600 mm/s step tests measured approximately:

| Quantity | Start step | Stop step |
|---|---:|---:|
| Publisher to controller receive | 1.70 ms | 0.41 ms |
| Controller receive to apply | 3.99 ms | 7.77 ms |
| Motor API write duration | 2.51 ms | 2.72 ms |
| Publisher to motor-write completion | 8.20 ms | 10.91 ms |
| Motor-write completion to measured-velocity 50% crossing | 8.87 ms | 14.59 ms |

Across a larger timing dataset, an area-equivalent motor-step delay was modeled as

\[
\tau_a\,[\mathrm{ms}]
=8.73+8.725\,|\Delta v|\,[\mathrm{m/s}].
\]

Only differential delay between unequal velocity steps changes the effective input-shaper impulse spacing. Optional timing compensation advances individual profile knots according to this model while leaving a common profile translation to the controller-timed start epoch.

## 10. Representative experimental results

### 10.1 Adaptive NZIC reference result

The selected reference run is:

`nzic_position_peak_18deg_1000mm_v750_rep02`

| Parameter or result | Value |
|---|---:|
| Requested travel | 1000 mm |
| Maximum speed | 750 mm/s |
| Measured travel | 999.968 mm |
| ID-start swing | 279.143 mm |
| ID-start velocity | 0 mm/s |
| Raw fitted frequency | 3.281142 rad/s |
| Corrected shaper frequency | 3.305117 rad/s |
| Fitted swing amplitude | 17.908 deg |
| Fit NRMSE | 0.0110 |
| Nonlinear correction factor | 1.007307 |
| Modeled delay from captured peak to actuation | 5.0 s |
| \(A_0,A_1\) | 0.861239, 0.138761 |
| \(T_s\) | 0.732023 s |
| 10 s residual p2p | 1.774 deg |
| Final 5 s residual p2p | 0.817 deg |
| Final 5 s demeaned RMS | 0.275 deg |

The nearest measured command-start state was approximately -201.8 mm and 599.9 mm/s, compared with a modeled -213.9 mm and 588.5 mm/s.

### 10.2 Robust two-switch versus five-switch result

The comparison used a nominal 0.88265 m rope configuration, a 375 mm move, 500 mm/s maximum velocity, and target initial state \(x_0=0\) mm, \(v_0=350\) mm/s. The perturbation shortened the rope to 0.71755 m while leaving the design frequency unchanged.

Representative Rep 1 final-5-second residuals were:

| Condition | Two-switch p2p / RMS | Five-switch p2p / RMS |
|---|---:|---:|
| Nominal | 0.650 / 0.224 deg | 0.427 / 0.152 deg |
| Frequency mismatch | 1.683 / 0.594 deg | 0.475 / 0.168 deg |

Under the frequency mismatch, the five-switch schedule reduced peak-to-peak residual swing by approximately 71.8% relative to the two-switch schedule.

### 10.3 Short-rope adaptive demonstration and actuator limitation

At an entered rope length of 0.747 m, two repeated 1100 mm, 800 mm/s demonstrations produced highly repeatable identification but larger residual swing:

| Quantity | Rep 1 | Rep 2 |
|---|---:|---:|
| Raw fitted frequency | 3.557591 | 3.557481 rad/s |
| Corrected shaper frequency | 3.589357 | 3.588946 rad/s |
| Fit NRMSE | 0.00943 | 0.00942 |
| \(A_0\) | 0.08478 | 0.09225 |
| \(T_s\) | 1.28867 | 1.28696 s |
| 10 s residual p2p | 7.006 | 7.850 deg |
| Final 5 s residual p2p | 3.047 | 2.546 deg |

Because \(t_p=1100/800=1.375\) s, the full-speed section lasted only about 86--88 ms. In Rep 1 the ideal command was approximately 67.8 -> 800 -> 732.2 -> 0 mm/s. The measured mean speed during the eight-sample 800 mm/s interval was only about 602 mm/s because the actuator was still transitioning. A residual fit near 3.593 rad/s agreed closely with the designed 3.589 rad/s pole, indicating that the poor result was not primarily a frequency-identification error. Instead, the near-boundary schedule and finite actuator response substantially changed the realized velocity impulses.

## 11. Logging and reproducibility

Every adaptive run can produce:

- a raw CSV containing command, trolley, payload, encoder, estimator, timing and phase-state fields;
- a PNG summary plot;
- an SVG summary plot suitable for publication; and
- a JSON summary containing the fitted frequency, corrected frequency, initial conditions, schedule, travel and residual metrics.

The automatic plot separates excitation, ID, profile arming, maneuver and residual phases. Payload swing is displayed in degrees for interpretation, while the solver internally uses consistent displacement and velocity units. Residual RMS is reported both directly and after removing the residual-window mean; peak-to-peak is unaffected by demeaning.

## 12. Validated strengths

- The CoreXY Cartesian conversion and motor-encoder odometry are integrated into the same 100 Hz controller that applies commands.
- Payload angles have high resolution and acquisition timestamps independent of USB-arrival jitter.
- Adaptive frequency estimates are repeatable and include explicit amplitude, duration, boundary and NRMSE gates.
- Controller-timed profiles remove four independent ROS callback times from the critical staircase switches.
- Homing, E-stop, workspace, stale-data and speed checks are layered between the experiment node and motor controller.
- The reference adaptive NZIC experiment achieved approximately 0.82 deg final-5-second p2p residual while moving almost exactly 1 m.
- The five-switch robust formulation maintained low residual swing under a deliberate frequency mismatch and substantially outperformed the nonrobust two-switch schedule in that campaign.

## 13. Limitations and open work

1. The main plant model is undamped and single-mode. Structural modes, rope/payload geometry, damping and drive dynamics are not included in the closed-form two-switch equations.
2. The finite-amplitude correction gain is empirical. It has shown consistency within selected configurations but is not yet a universal parameter across every rope length and payload arrangement.
3. The current adaptive paper path uses the selected shaper frequency in the delayed closed-form solution. When raw finite-amplitude frequency and corrected small-angle frequency differ, a cleaner formulation would propagate the pre-actuation free-swing state with the raw fitted frequency and use the corrected frequency only for shaper design.
4. A mathematically valid profile can contain a very short velocity segment. If that segment is comparable with the motor response time, the realized impulses differ from the ideal model even when switch commands are timed accurately.
5. The software-monitored E-stop is a backup and is not a replacement for a safety-rated hardwired stop.
6. Camera tracking is available but is not the primary signal in the reported encoder experiments. Camera and encoder results should not be mixed without explicit frame, scale and timestamp alignment.
7. Results from different rope lengths, initial amplitudes, speeds or travel distances are not direct controller comparisons unless those conditions are intentionally matched.

## 14. Poster-ready concise description

**Experimental platform.** A two-axis CoreXY overhead crane is driven by two ClearPath servo motors through a Teknic SC4-HUB. An NVIDIA Jetson Orin Nano runs ROS 2 Humble and executes a 100 Hz Cartesian gantry controller. Two 21-bit absolute magnetic encoders mounted at the payload suspension measure pitch and roll through an Arduino Mega at 100 Hz. Encoder acquisition timestamps are mapped to the Jetson monotonic clock, and measured angles are converted into payload displacement relative to the trolley.

**Control architecture.** The gantry controller performs CoreXY kinematics, motor feedback acquisition, homing, workspace supervision, E-stop handling and trajectory execution. Timing-critical input-shaped trajectories are loaded atomically into the C++ controller with a future start epoch, after which the controller applies all velocity switches from one steady clock. The research node supervises feedback freshness, workspace, speed, initial-condition and system-identification quality gates.

**Adaptive NZIC method.** The trolley first creates a bounded payload oscillation and returns to its anchor. A measured positive swing peak defines the initial condition. During a fixed free-swing window, an online sinusoidal least-squares estimator identifies the dominant oscillation frequency and phase. A finite-amplitude correction maps the measured large-angle frequency to the small-angle shaper pole. A closed-form two-switch solution then determines the velocity gains and switching time required to achieve the specified trolley travel while canceling the modeled terminal payload displacement and velocity.

**Robust extension.** A five-switch specified-insensitivity formulation adds frequency-error robustness while preserving exact travel and forward-only velocity increments. In a representative deliberate frequency-mismatch experiment, it reduced final peak-to-peak residual swing from 1.683 deg to 0.475 deg relative to the nonrobust two-switch schedule.

## 15. Key files

| File | Purpose |
|---|---|
| `src/gantry_control/gantry_control/src/gantry_controller.cpp` | Low-level gantry control, feedback, safety and timed trajectories |
| `src/gantry_control/gantry_control/config/gantry.yaml` | Hardware, homing, E-stop, workspace and TRAJ parameters |
| `src/payload_perception/payload_perception/encoder_serial_node.py` | Arduino encoder bridge, timestamping and angle/displacement publication |
| `src/gantry_control/gantry_control/scripts/adaptive_paper_tdf_player.py` | Adaptive NZIC state machine, gates, logging and controller arming |
| `src/gantry_control/gantry_control/scripts/nonzero_ic_shaper.py` | Frequency estimator, finite-amplitude correction and NZIC solvers |
| `src/gantry_control/gantry_control/scripts/nonzero_ic_exciter.py` | Bounded automatic payload excitation |
| `src/gantry_control/gantry_control/scripts/robust_2d_square_player.py` | One-/two-mode shaped square controller |
| `src/gantry_control/gantry_control/scripts/plot_adaptive_paper_run.py` | Automatic publication plots and JSON summaries |
| `src/gantry_control/gantry_control/launch/mission_planner.launch.py` | Lightweight operational stack |
| `src/gantry_control/gantry_control/web/crane_ops.html` | Browser-based Mission Planner interface |

