# Input Shaping Novelty Audit

Last updated: 2026-09-04

A screening literature review testing one claim against the published record:
that adaptive input shapers identify a payload frequency biased by the
amplitude they identify it at, and that nobody corrects for it.

Basis: 14 web searches, 9 sources read at abstract level or better, 1 read in
full. Several were blocked at the publisher. **This is a screen, not a
systematic review.** Verify every citation before it enters a manuscript.

## Verdict

The nonzero-initial-condition (NZIC) shaping space is crowded, and using an
amplitude-dependent frequency in shaper design has been done before, by
Daqaq and Masoud in 2006. The claim survives only in its narrow form: nobody
found appears to correct an *online-identified* frequency for the amplitude of
the swing it was identified from.

That distinction has to carry the paper, so it must be stated precisely.

**The claim as originally stated is too strong.** "Nobody uses an
amplitude-corrected frequency for input shaping" is false and any reviewer in
this field will know the counter-example.

## Thread A: nonzero initial conditions -- TAKEN

Densely populated, with an active Kuwait University / Georgia Tech / Louisiana
line of work. Treat NZIC shaping as established background, never contribution.

- **Mohammed, Alghanim & Andani**, "A robust input shaper for trajectory
  control of overhead cranes with non-zero initial states", Int. J. Dynamics
  and Control 9:230-239 (2021). *Read in full.* ZVIC and MVIC shapers.
  Critically, their robustness axis is **initial-condition uncertainty, not
  frequency**; they prove at Eq. 24 that extra independent inputs do not buy
  IC-insensitivity. Small-angle linearised at Eq. 1 -> 2. Simulation only.
- **Dhanda, Vaughan & Singhose**, "Vibration reduction using near time-optimal
  commands for systems with nonzero initial conditions", ASME J. Dyn. Sys.
  Meas. Control 138(4):041006 (2016). Optimal-control formulation, solution
  shown to be bang-bang. *Not accessed in full -- needs reading.*
- **Newman & Vaughan**, "Command shaping of a boom crane subject to nonzero
  initial conditions", IEEE CCTA pp. 1189-1194 (2017).
- **Veciana, Cardona & Catala**, "Minimizing residual vibrations for non-zero
  initial states: application to an emergency stop of a crane", Int. J.
  Precision Eng. and Manufacturing 14(11):1901 (2013).
- **Moonmangmee, Juyploy & Chatlatanagulchai**, "Input Shaping for Flexible
  Systems with Non-Zero Initial Conditions", Trends in Sciences (2023).
  NI-ZVDk modifies the impulse sequence at the start of the move. Simulation
  only, 2-mass benchmark. No amplitude treatment.
- "The Design of Input Shapers Which Eliminate Nonzero Initial Conditions",
  ASME JDSMC 140(10):101005 (2018). *Blocked, 403.*
- **Alhazza and co-workers**, waveform command shaping with nonzero initial
  conditions: Int. J. Dyn. Control (2024); Asian J. Control 10.1002/asjc.3301
  (double pendulum, 2024).

## Thread B: robustness, and which axis -- PARTLY OPEN

The classical robust-shaper families are settled ground: ZV and ZVD from Singer
and Seering (1990); the EI and specified-insensitivity families from Singhose
and co-workers; Vaughan, Yano and Singhose, "Comparison of robust input
shapers", J. Sound and Vibration 315(4-5):797 (2008).

But in the NZIC literature specifically, "robust" has meant robust to *initial
conditions*. Frequency-band robustness for NZIC looks less occupied.

**A useful asymmetry.** Mohammed et al. prove extra impulses buy no
insensitivity to initial conditions. Our data shows extra impulses do buy
insensitivity to frequency: robust worst-case residual fraction 0.305 against
0.388 for the two-impulse solution on the same run. Same structural question,
opposite answers on two different axes. That is a citable framing rather than a
conflict, and it motivates the axis this rig optimises: the initial condition
is measured directly from the encoder, so IC-robustness is largely not needed.

Mohammed et al. also independently find (their Fig. 8b) that a positive initial
swing aligned with the motion shortens maneuver time, which supports the
start-at-a-predicted-positive-peak strategy used here.

## Thread C: adaptive and online frequency identification -- TAKEN

Very well populated. **Every paper found attributes frequency variation to
cable length and payload mass. None attributes it to swing amplitude.** This
absence is the foundation of the claim.

- "An adaptive algorithm for the tuning of two input shaping methods",
  Automatica (1998). Online adaptation from output signals without prior
  knowledge of natural frequency or damping.
- Neural-network input shapers for tower and overhead cranes under hoisting and
  mass variation: Mech. Syst. Signal Processing (2018, 2022); Trans. Inst.
  Meas. Control (2020). Shaper parameters updated in real time as cable length
  and payload mass change.
- "Adaptive input shaper for payload swing control of a 5-DOF tower crane with
  parameter uncertainties", Automation in Construction (2023).
- "Adaptive input shaping for single-link flexible manipulators using an
  algebraic identification", Control Engineering Practice (2011).
  Methodologically the closest analogue to our grid-search sinusoid fit, in a
  non-crane domain.
- "Estimation of the gantry crane natural frequency using a MEMS
  accelerometer". Online frequency estimation from payload-mounted sensing.
  Worth reading to check whether excitation amplitude is discussed at all.

## Thread D: nonlinearity and amplitude-dependent frequency -- CONTESTED

This is where the claim lives or dies.

- **Daqaq & Masoud**, "Nonlinear input-shaping controller for quay-side
  container cranes", Nonlinear Dynamics (2006). **THE CRITICAL REFERENCE.
  NOT READ IN FULL.** A four-bar model reduced to a constrained double
  pendulum; a *nonlinear approximation of the oscillation frequency* is derived
  and used to set switching times for a bang-off-bang shaper. Commands were
  generated from "both a linear and a nonlinear frequency approximation" and
  compared. Numerical *and* experimental, on a full-size 65-tonne crane.
  Zero initial conditions; frequency derived from geometry, not measurement.
- **Masoud & Nayfeh**, "A graphical approach to input-shaping control design for
  container cranes with hoist", IEEE Trans. Control Systems Technology (2006).
- Singhose group, "Command Shaping for Nonlinear Crane Dynamics" and "Advanced
  Command Shaping Algorithm for Nonlinear Tower Crane Dynamics". *Blocked.*
  Study how nonlinear crane dynamics degrade shaping performance; framed as
  robustness-to-nonlinearity, not as a correctable bias.
- Nonlinear pendulum period is a standard result:
  `T = 4 sqrt(L/g) K(sin^2(theta_0/2))`, first order `dT = (1/16) theta_0^2 T_0`.
  The physics is not the contribution and must not be presented as such.

## What survives as novel

```text
candidate                                    status        blocked by / basis
NZIC input shaping                           TAKEN         Thread A, 7+ papers
amplitude-dependent omega in shaper design   TAKEN         Daqaq & Masoud 2006
adaptive / online frequency ID               TAKEN         Thread C, crowded
amplitude bias in the ID -> design step      OPEN          no source found
experimental amplitude-invariance recovery   OPEN          0.0095 -> 0.0020 rad/s
frequency-band (SI) robustness for NZIC      PARTLY OPEN   check Dhanda 2016
calibrated coefficient c != 1/16             MINOR         1.9 sigma, one rig
```

### The defensible sentence

Adaptive input shapers identify the payload frequency from observed
oscillation, and the oscillation is largest exactly when shaping matters most.
A large free swing oscillates at its finite-amplitude fundamental, not the
small-angle pole the linear shaper is designed around. The bias is therefore
structural to the identify-then-design pipeline and grows with the amplitude
being cancelled. Prior work either assumes the frequency known and derives its
nonlinear value from a model, or identifies it online while attributing
variation only to cable length and payload mass.

## Risks to the claim

1. **Daqaq & Masoud 2006 has not been read in full.** If they identify the
   frequency from measurement rather than geometry, or discuss the
   identification bias, the primary claim collapses to an incremental one.
   Read this before writing anything.
2. **Absence of evidence.** "Nobody noticed" rests on 14 searches, several
   blocked at the paywall.
3. **Only crane literature was searched.** The same bias would appear in
   flexible manipulators, MEMS resonators, spacecraft appendages and vibration
   energy harvesting. In micromechanical timekeeping the amplitude-frequency
   coupling is a named effect (the "a-f effect") -- precisely a community that
   would have noticed a frequency estimate biased by its own drive amplitude.
4. **Effect size is rig-specific.** The correction is 0.76 percent of frequency
   at 18 degrees. A reviewer will ask whether that matters on cranes with
   different geometry, and the answer needs a sensitivity argument, not one
   rig's residuals.

## Read before drafting

1. **Daqaq & Masoud (2006), Nonlinear Dynamics.** Decides whether the primary
   claim stands. LSU access should reach it.
2. **Dhanda, Vaughan & Singhose (2016), ASME JDSMC 138(4):041006.** Determines
   whether frequency-robust NZIC is genuinely open.
3. **Singhose (2009)**, "Command shaping for flexible systems: a review of the
   first 50 years", Int. J. Precision Eng. Manuf. If the amplitude bias is
   nowhere in the field's own review, that is a citable absence.
4. **Vaughan, Yano & Singhose (2008), JSV 315(4-5):797.** Positions the SI-band
   choice against the alternatives.
5. **Mohammed, Alghanim & Andani (2021).** Already read. Cite for the
   IC-robustness result and the positive-initial-swing timing finding.

Then search outside cranes: flexible manipulators, MEMS resonators and energy
harvesting, for amplitude-frequency coupling in identification.
