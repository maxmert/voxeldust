# THE PHYSICS, STEP 1 — the slices and each gate's tolerance

Status: ACCEPTED by the owner, 2026-12-12 (ruling PH11: "Please proceed"). The owner saw this file BEFORE any gate
of step 1 ran (ruling PH-Q14). S1.1 RUN: every gate passes (§3.17). S1.2 BUILT AND RUN: every gate passes (§3.18). S1.3 BUILT AND RUN (§3.21): one `G·M`
bit for bit, the exact word the star system states (ruling PH15, built and run); the step at every bound owes the owner's word (§6 question 2),
and a body past the ladder's edge stands level at its drawn radius (ruling PH12, §3.19), and so does every body with no solid
surface (ruling PH13, §3.20). The owner wants to test the physics in the window (PH11 item 3); the first window session comes after S1.6 and shows S1.5's and S1.6's changes together (ruling PH14, §4).

Step 1 puts every body of the planet realm under the one law (ruling PH6; `physics_design.md` §14). This file
gives:
- the order of the slices (§2);
- each gate's known answer, its tolerance and the reason for the tolerance (§3);
- what a player and the owner see change (§4);
- what step 1 does not do (§5);
- the owner's questions that come at their slices (§6).

The binding inputs: the design `docs/investigation/2026-12-11/physics_design.md` (Revision 3, corrected), the
rulings PH0–PH10 and PH-Q1–PH-Q18 in `docs/design/owner_decisions_2026-12-11_physics.md`, and the registry
entry D-PHYS-1.

The tolerances come from a model of the design's step: `step1_tolerances.c` in this folder. The model is the
split step of the design's §5.1 in the home planet's own turning frame, with the level field of PH-Q2, the
record's grids of PH-Q4 and Boris' turn. It runs no game code and no engine. Its output is in Appendix A.

---

## 1. The rule for the tolerances (PH-Q14)

- Each tolerance is written here BEFORE its gate runs.
- Each tolerance comes from one of three sources: the fine cell (1/1024 m), the step's order and the record's
  grids (measured in the model), or the owner.
- After a failed run, nobody widens a tolerance without the owner's word (B38 item 4).
- Each gate runs at the tick (0.02 s) and at half the tick (the G-STEP rule of the design's §13).
- Each gate that can fail has a control that the gate must refuse, where one exists. Example: G-ORBIT refuses
  today's fold of the centrifugal term.

---

## 2. The slices, in order

The slices with closed answers and no cluster come first. The walker and the tools' eye come last. The
autopilot comes BEFORE the kinematic tools' eye retires (the design's §7), because every render stand and flight
of the terrain track uses that eye.

| Slice | Content | Where (today's code) | Gates |
|---|---|---|---|
| S1.1 | THE RECORD, THE STEP AND THE LEVEL FIELD'S ARITHMETIC. The body's record (PH-Q4): the place as `LatticePos` (an integer cell and a micrometre offset), the velocity on a nanometre-per-second grid, the attitude and the spin on the told row's grids, half to even. The split step (§5.1): half kick, half Boris turn, half exact drag, drift, and back. The level field's pure part (PH-Q2: `level_pull`, `level_potential`). Pure functions, no shard. RUN 2026-12-12: EVERY GATE PASSES (§3.17); nothing in the game calls them yet. | `crates/core/src/law.rs` (new functions beside `step_with_contact`; their units in its tests); the gates in `crates/core/tests/physics_step1_gates.rs` | In the suite: the units (G-ROUND part 1, G-LEVEL's two checks, the record's carry), G-FALL, G-CORIOLIS, G-DRAG. Release readings (`just physics-step1-readings`): G-STEP, G-ORBIT, G-ROUND part 2 |
| S1.2 | THE LEVEL FIELD IN THE GAME (PH-Q2). The composition root builds each realm's field from the told turn and the realm's own level: the point mass and `V₂` on the sea's sphere. The fold leaves `law.rs` (`turning_terms` keeps the whole centrifugal term). BUILT AND RUN 2026-12-12: every gate passes (§3.18). | `crates/core/src/law.rs:63`; the composition root `crates/bins/src/lib.rs:1201` (`with_own_body`) | G-LEVEL and G-FALL on the realm's own field; a body with no level surface (a turning station) gets no `V₂` |
| S1.3 | ONE `G·M` (PH-Q5; PH15). The star system's field for a body and the body's realm read the one `G·M` word that the star system states in the body's charter (`gm_m3_s2`; before PH15: the two charter words, the gravity word and the stated radius). The moons' tide at the home realm's bound is computed here (G-SEAM's owed number). BUILT AND RUN 2026-12-12 (§3.21): G-ONE-GM bit for bit on all 23 bodies; the bound on the change failed for 20 of them on the floored word, so the owner ruled PH15 (the exact `G·M` word, told once) — BUILT AND RUN, every bound of §3.8 passes. G-SEAM's step at every body's bound is 5.5 % to 43 % of the body's own pull (§6 question 2). | `crates/physics/src/worldgen/charter.rs:139` (`field_masses_of`), `:169` | G-ONE-GM; `home_body_pin` and `celestial_ephemeris_pin` unchanged; the change of each star-system flight test MEASURED and reported |
| S1.4 | THE PARENT'S STEP ON THE RECORD. First the fence: the source scan of the crossing and containment modules with a planted control (§6.2); it fails today, so the slice first cuts the integrator's names from `exterior.rs:26`, `containment.rs:209`, `aoi.rs:284`. Then the integrator of driven children moves from semi-implicit Euler to the split step on the record. Each body takes the one step length (§5.4). | `crates/sim/src/stub/drive.rs:213` (`advance_driven_at`), `placement.rs:73`, `transient.rs:212`, `:241` | the fence and its control; G-IDENTICAL; G-HOVER (open loop); every `vd-sim` test of a driven hull, each changed number derived again from a known answer |
| S1.5 | REST BY LAW (PH-Q3, PH-Q11). PARKED is deleted as a state of a body (`stand.rs:84`). Rest is derived: a support, Coulomb's hold on the radial floor, and slow for 1 s under 0.977 mm/s. A body at rest is not stepped and no pass visits it. A push, a contact or a change of its support wakes it. | `crates/sim/src/stub/stand.rs`, `drive.rs` | G-REST, G-SCALE |
| S1.6 | THE WALKER'S BODY (PH5, B145). The body record (legs: walk 1.4 m/s, run 6 m/s, 3 m/s²) and the suit record (the login suit: cruise 15 m/s, boost 500 m/s, 50 m/s²) as facts of the occupant. The walker becomes a body under the law: the legs push only where the ground holds the push (`law.rs:180`, `legs_push`), the suit pushes anywhere. The walker's speed law and the throttle ladder retire. | `crates/sim/src/stub/dot.rs` (`walk`), the client's stick | G-LEGS, G-SUIT, G-IDENTICAL |
| S1.7 | ★ NOT NOW (PH21, 2026-12-13: "Autopilot should be part of the ship, so we don't touch it for now at all"). THE AUTOPILOT AND THE TOOLS' EYE (B144). The autopilot is software that presses the stick through the client's input lane (HR6; "no special path"). The tools' eye wears the login suit, and the autopilot holds it. Then `walk_to` and the kinematic spawn retire. | `vdctl`, `VD_SPAWN_POSES`, `walk_to` (35 test and harness files name `move_speed`, 7 `walk_stick`, 4 `walk_to`) | G-HOVER (closed loop); G-STAND; the render stands' pictures at their poses (B71) |
| S1.8 | LOOSE THINGS. A loose thing (a rock, a crate) is a body under the same law: it falls, it rests, it wakes. Contact between two bodies waits for the engine (step 3). ★ BUILT AND RUN (2026-12-14, PH39's "Proceed"; §3.45–§3.47; NOT A RULING; COMMITTED AND PUSHED on PH41's word): every gate passes except one clause: the p3 scenario test FAILED as written (gates 5 and 8) on the record's grids (6.375 µm against 1 µm), its known answer on those grids the track's PROPOSED CORRECTION (★ KEPT BY PH40); the interest fold's n² walk cured (2 400 things at rest 2.11 → 0.25 ms a tick); the riders (s) and (e) built and run; the law's pass is in `crates/sim/src/stub/loose.rs`. | `crates/sim/src/stub/transient.rs` | G-FALL, G-REST, G-IDENTICAL for a loose thing |
| S1.9 | THE CROSSING. The carrier of the body record and the suit record (D-31's trait); the record carries its tick; the destination advances the body over the gap with its own ordinary step through an injected function (PH-Q6). A0's measured size goes to the owner (SL6, PH-Q15) BEFORE the wire changes. ★ PART 1 (the gap by the law, no new data) BUILT AND RUN (2026-12-14, §3.29–§3.30): G-SEAM-GAP 1–4 and G-SEAM-PICTURE PASS; G-SEAM FAILED in the cruise (its tolerance counts the level's turn only, not the facing's twist; along the meridian it holds; the twist's cure recommended first, the owner's word owed — ★ CURED BY PART 2 on PH32's word, G-SEAM PASS). Part 2 (the records cross) waits for the SL6 word — ★ BUILT BY PH32 (§3.31–§3.32) and PH33 (the table of kinds, the re-home from the bytes; §3.33–§3.34), COMMITTED LOCALLY (`20667c02`, pushed by PH41); §3.35–§3.36: the source keeps a thing whose kind has no row (built and run, COMMITTED LOCALLY on PH36's word, pushed by PH41); §3.37–§3.39: F1, the hull's re-home after its new parent's death (built and run, COMMITTED LOCALLY on PH36's word, pushed by PH41); §3.40–§3.44: F1b, a realm that comes back from its file releases its stale copy of a hull, with its correction (built and run, COMMITTED LOCALLY on PH38's word, pushed by PH41). Part 3 (the ghost band reads the walker's own suit, D-PHYS-1 (m)) ★ BUILT AND RUN BY PH42 (§3.48–§3.53: the copy at the seam follows the thing's own reach, `law::window_travel_m`; the matrix of real crossings 9 PASS and M4 (f) FAILED as predicted), COMMITTED AND PUSHED on PH43's word. The e2e gates (an e2e G-SEAM across two fields, a hull's hand-over G-IDENTICAL) stay owed: the plan of 2026-12-14 (`docs/investigation/2026-12-14/physics_plan.md`). | `transient.rs:239–240`, `StampedPose`, D-31 | G-SEAM; the fence of S1.4 still holds |

Each slice ends with its gates green, the registry's entries updated in the same change, and a short report to
the owner. No slice merges into `perf` without the owner's word (PH7).

---

## 3. The gates: known answers and tolerances

All examples use the home planet's numbers (the pinned charter): `G·M` = 3.984775 × 10¹⁴ m³/s² (`g·R²` with the
stated radius); the sea's sphere `r₀` = 6 345 330 m; the turn rate `Ω` = 2.420361 × 10⁻⁵ rad/s; `J₂` =
−1.2520 × 10⁻⁴ (PH-Q2's level field).

### 3.1 G-FALL (S1.1, S1.2, S1.5, S1.8)

- **The fixture.** A body at rest in the realm's own frame, 100 m over the sea's sphere, falls to the sphere.
  The equator and 45° north.
- **The known answer (CHANGED from the design's §13).** The fall under a pull that grows as the body falls:
  `t = arcosh(1/(1 − γ·h/g₀)) / √γ`, with `g₀` the effective pull at the place on the sea's sphere (from
  `G·M`, `r₀` and `Ω`) and `γ = 2·G·M/r₀³`.
  - The equator: `g₀` = 9.89124 m/s², `t` = 4.496715 s. 45°: `g₀` = 9.89588 m/s², `t` = 4.495660 s.
  - The reason for the change: the design's form `√(2h/g₀)` ignores the pull's growth over the 100 m. Its own
    error is 59 µs (MEASURED in the model against a reference at 0.1 ms). The new form's own error is under
    0.03 µs.
- **The reading.** The landing time inside the last tick is read on the cubic through both ends' places and
  velocities (Hermite). That cubic is exact under a uniform pull. A straight line between the two ends errs by
  up to `g·dt²/(8·v)` = 11 µs.
- **The tolerance: 1 µs**, at the tick and at half the tick. The model gives at most 0.3 µs (the record's grids
  included).
- **The control.** Today's fold gives `g₀` = 9.8930 m/s² at the equator: the fall then takes 423 µs less. The
  gate refuses it.

### 3.2 G-CORIOLIS (S1.1, S1.2)

- **The fixture.** G-FALL's fall. The reading: the eastward place at the landing.
- **The known answer.** `(2/3)·Ω·cos φ·√(2h³/g₀)`: 7.2557 mm at the equator, 5.1293 mm at 45°. Its own error is
  0.1 µm (MEASURED in the model).
- **The tolerance: 1 % of the known answer** (73 µm at the equator, 51 µm at 45°). The reason: the record rounds
  the place to the micrometre at each tick, and that rounding walks. Its standard deviation is
  `0.29 µm·√(ticks)`: 4.3 µm at the tick, 6.1 µm at half the tick. 1 % is eight of those deviations at 45°.
  The model gives at most 3.4 µm (half the tick, 45°). A wrong factor in the Coriolis term gives 50 % or more.
- The existing test (`crates/sim/src/stub/drive.rs:1083`, 3 %, a 1 ms step) moves to the game's tick and the
  injected turn rate.

### 3.3 G-STEP (S1.1)

- **The fixture.** The orbit of G-ORBIT (§3.5) for one period, 6 458.30 s: a whole number of ticks.
- **The known answer.** The same step at 1/64 of the tick. The step is second order, so the place's error
  falls by 4 at half the tick.
- **The tolerance: the ratio of the two errors between 3.5 and 4.5.** The model gives 7.832 mm at the tick and
  1.986 mm at half the tick: a ratio of 3.94 (4.00 from half to a quarter of the tick).
- **The record's rounding is OFF for this gate.** Over one period the rounding walks about 0.2 mm, so it would
  hide the order at half the tick. The step function and the rounding are separate functions; G-ROUND gates the
  rounding.

### 3.4 G-ROUND (S1.1)

- **Part 1, the unit (exact).** An exact tie rounds to even on both grids (the micrometre place and the
  nanometre-per-second velocity), for both signs and on both sides of zero. The told row keeps its own rule
  (half away from zero; `intershard.rs:713`).
- **Part 2, the long reading.** A 400 km circle from the numerics review's 12 starts, 256 turns at the tick,
  against the same step without the rounding, under the level field. Three tolerances:
  - **the median place over the 12 starts: at most 20 m from the unrounded path;**
  - **the energy (the Jacobi integral): every start within 6.5 × 10⁻⁹ of its start;**
  - **the energy's sign: from 1 to 11 of the 12 starts gain energy** (an unbiased rounding gives all 12 of one
    sign by chance in 0.05 % of runs).
  - The worst single start is a reading, with no tolerance: the largest of 12 random walks spreads too far.
  - The reason for each number: the model ran 24 draws of the rounding (each start moved by a few millimetres, so
    the orbit is the same and only the rounding's draws differ). The medians were 3.1–9.9 m, the worst energies
    1.1–3.1 × 10⁻⁹, and 2–8 of 12 starts gained energy. The place's and the energy's tolerances are twice the
    largest draw; the sign's range is the coin's law for 12 starts.
  - CORRECTED 2026-12-12, before any run: the first proposal ("every start within 25 m, the energy within
    3 × 10⁻⁹") came from ONE draw of a model that rounded the place differently from the game. Over 24 draws of the
    game's own grid, a worst start reached 29.8 m and an energy 3.1 × 10⁻⁹, so that proposal fails by chance.
- **The control.** Ties away from zero (the spike's rule) must fail all three. In 12 draws: medians 79.9–89.1 m,
  worst energies 1.14–1.40 × 10⁻⁸, and 12 of 12 starts gained energy in every draw.
- Part 2 runs as a release reading on its own `just` line, not in the debug suite (about 2 × 10⁹ steps).

### 3.5 G-ORBIT (S1.1 on the pure field; S1.2 again on the realm's own field)

- **The fixture.** Perigee 400 km over the sea's sphere, eccentricity 0.1, 45° of inclination, engines off,
  86 400 s at the tick, on the record's grids, under the level field.
- **Known answer 1: the orbit's energy holds.** In the turning frame the energy is the Jacobi integral
  `½v² − G·M/r + V₂(r) − ½|Ω × r|²`. **The tolerance: the largest relative change over the day at most
  2 × 10⁻⁹.** The model ran 12 draws of the rounding (the start moved by a few millimetres) at the tick and at half
  the tick: 1.1–4.8 × 10⁻¹⁰ at the tick, 1.8–6.4 × 10⁻¹⁰ at half the tick (3.9 × 10⁻¹¹ without the rounding: the
  rounding's walk is most of it). The tolerance is three times the largest draw.
- **Known answer 2: the plane turns.** `−(3/2)·n·J₂·(r₀/p)²·cos i` = +0.46772° in 86 400 s. **The tolerance:
  1 % of the rate.** The model's least-squares slope of the inertial node gives +0.46758° (−0.03 %; the same at
  half the tick, so the step is not the cause: it is the first-order theory and the fit).
- **Known answer 3: the perigee turns.** `(3/4)·n·J₂·(r₀/p)²·(5cos²i − 1)` = −0.49609° in 86 400 s. **The
  tolerance: 1 % of the rate.** The model gives −0.49482° (−0.26 %; the same at half the tick; the short-period
  terms of the argument of perigee are larger at a small eccentricity).
- **The controls.** The pure point mass (the model: the plane and the perigee do not turn, 0.00000°) fails
  known answers 2 and 3. Today's fold fails known answer 1: it changes a circle's energy by 8 × 10⁻⁸ in ONE
  turn and an eccentric orbit's by 1.4 × 10⁻⁵ (the design's §4.2).

### 3.6 G-LEVEL (S1.1 on the pure field; S1.2 again on the realm's own field)

- On the sea's sphere the pull, the whole centrifugal term and `V₂`'s part together are radial. **The
  tolerance: a sideways rest of at most 10⁻¹² m/s²** at any point of the sphere. The model gives 10⁻¹⁵.
- The field is the gradient of its potential. **The tolerance: 10⁻⁸ m/s²** for a central difference of 10 m.
  The model gives 2 × 10⁻¹⁰.
- A body whose charter gives no level surface (a station that spins) gets no `V₂` and the whole centrifugal
  term (the design's §4.2). A unit shows it.

### 3.7 G-DRAG (S1.1)

- The half drag `u ← u/(1 + k·|u|·dt/2)` is the exact solution of `du/dt = −k·|u|·u` along the velocity's line.
  Two halves equal one whole step. **The tolerance: 10⁻¹² of the speed.**
- The fixture from the design's §5.1: a hull meets the sea at 300 m/s with `k` = 0.25 /m. Today's explicit step
  turns the hull round at half its speed. The split step keeps the direction and gives `300/(1 + 1.5)` =
  120 m/s after one tick (the exact solution).
- The air's own law waits for step 2. Step 1 keeps today's density in each realm.

### 3.8 G-ONE-GM (S1.3)

- For the home planet and for its moon: the planet's realm and the star system read the same `G·M`, **bit for
  bit**.
- The celestial placements are closed forms and do not read the field: `home_body_pin` and
  `celestial_ephemeris_pin` stay green with no change.
- The change of each star-system flight test is MEASURED and reported to the owner (at most 10⁻⁴ of the
  planet's pull).
- ★ REWRITTEN FOR PH15, BEFORE ITS RUN (2026-12-12; PH-Q14). The one number is the told word `gm_m3_s2`:
  - For each of the 23 bodies, the realm's `G·M` (its told word) and the star system's are equal **bit for bit**.
  - The word lies within one rounding of `G × mass`: `0 ≤ G × mass − word < 1 m³/s²` for every charter (the
    physics unit test), and for every planet with a moon against the `μ` its moons' closed forms read (the bins test).
  - So §3.8's bound holds by construction: the star system's pull of a body changes by less than one part in its
    `G·M` from the `G × mass` it read before S1.3.
  - The realm's pull at its outline radius `R`: at or above its gravity word less one rounding of the `G·M` word
    (`1 m³/s² / R²`), and under the word plus 1 mm/s² — the gravity word's own floor.
  - `celestial_ephemeris_pin` unchanged; `home_body_pin` changes only by the new word, recorded.
- ★ RUN (2026-12-12, §3.21's PH15 bullet): every item above PASSES with the tolerances as written; the two planted
  controls fail.

### 3.9 G-SEAM (S1.3 computes its bound; S1.9 gates it)

- **The fixture.** A hull coasts out of the home planet's realm at its bound (30 127 km) and back.
- **The acceleration's step at the bound.** **The tolerance: the sum of the registered differences** — the
  star's tide 1.97 × 10⁻⁶ m/s², the quadrupole's rest 7.3 × 10⁻⁶ m/s² (at a pole), the two `G·M` 0 (after
  S1.3), and the moons' tide at the bound (computed in S1.3 from the pinned words; the owner sees the number
  before S1.9's gate runs). Without the moons: 9.3 × 10⁻⁶ m/s².
- **The speed's step at a crossing.** **The tolerance: the acceleration's tolerance times the gap, plus 2 nm/s**
  (one rounding onto the velocity grid on each side). Example: a gap of 4 ticks gives 9.3 × 10⁻⁶ × 0.08 =
  7.4 × 10⁻⁷ m/s, plus 2 × 10⁻⁹ m/s.
- **The control.** Today's gap advance with zero acceleration: at the bound it loses `g × gap` = 0.035 m/s for
  four ticks (the design's §11). The gate refuses it.
- ★ MEASURED AT S1.3 (2026-12-12; the tolerance above is unchanged, PH-Q14). The reading
  `g_seam_reading_the_step_at_every_bodys_bound` reads the step at the bound of all 23 bodied children of the home
  system. At every bound the step is 5.5 % to 43 % of the body's own pull there. The home planet's step is
  6.09 × 10⁻² m/s², about 6 500 times the tolerance without the moons. The rows and their causes are in §3.21; the
  question is §6 question 2.
- ★ REWRITTEN BY PH16 (2026-12-12, before S1.9's run; PH-Q14). Inside a realm only that realm's pull acts, and the step
  at an edge is accepted: it is the pull that the inner realm does not count. The acceleration tolerance above retires.
  G-SEAM checks:
  - **The step at each edge is exactly the uncounted pull.** For every bodied child of the home system, at its bound:
    the star system's pull, less the frame's acceleration, less the body's own pull, equals the sum of its three
    measured parts (§3.21): the star's tide, the siblings' tides, and the frame's lack at the body's centre (the
    siblings' pull there, which the frame's closed form does not count), within 10⁻⁹ of the step plus 10⁻¹⁴ m/s² (the
    reading's own sum check). A step from any other cause fails. The step's size is reported, never a failure.
  - **Place and speed at a crossing.** The speed's step at a crossing: at most the measured step at that point times
    the gap, plus 2 nm/s (one rounding onto the velocity grid on each side); the place's step: half the measured step
    times the gap squared, plus one rounding of the place grid on each side. Example: the home planet's edge on the
    moon's side, a gap of 4 ticks: 6.1 × 10⁻² × 0.08 = 4.9 mm/s and 0.2 mm.
  - **The control** stays: today's gap advance with zero acceleration fails it.

### 3.10 G-IDENTICAL (S1.4, S1.6, S1.8; HR4)

- **The fixture.** The same body record, the same injected field and frame, 3 000 ticks (60 s), on a planet
  shard and on a star system shard.
- **The tolerance: the two records are equal byte for byte.** In vacuum the step uses add, subtract, multiply,
  divide and square root only (the design's §5.1, Boris' form), so the same inputs give the same bits.

### 3.11 G-HOVER (S1.4 open loop; S1.7 closed loop)

- **Open loop.** A suit pushes the reverse of the effective pull at its place, on the drive grid (10⁻⁶ m/s²),
  100 m over the sea at 45°. **The tolerance: 1.7 mm of movement in 60 s.** The reason: the drive grid leaves
  at most `(√3/2)·10⁻⁶ m/s²`, which moves the body `½·a·t²` = 1.56 mm in 60 s; the record's rounding adds
  about 0.02 mm; the pull's growth under a lower body grows a move by a factor 1.005 in 60 s. The model gives
  0.6 µm (its push happened to sit near the grid).
- **Closed loop (the autopilot).** The tolerance comes with S1.7's question (§6, question 2).

### 3.12 G-REST (S1.5, S1.8)

1. A hull parked 200 m over the ground with no push falls. Its landing time follows G-FALL's known answer over
   the ground's radius at that place: **1 µs**.
2. A body at rest on the radial floor moves **0 µm** in 10 000 ticks, and the count of its visits is **0**.
3. A push wakes it at the tick of the push (**the same tick**).
4. The rest test's two numbers (PH-Q11): 1 s and `(1/1024 m)/1 s` = 976 562.5 nm/s. On the velocity grid a body
   at 976 562 nm/s for 50 ticks rests; a body at 976 563 nm/s does not (**exact**).
5. A body whose support goes away (the tile under it changes to a lower ground, or the body under it wakes) is
   no longer at rest at that tick (**the same tick**).

### 3.13 G-SCALE (S1.5)

- **The structural part (exact).** A body at rest is not stepped: a counter of the bodies stepped in a tick
  equals the count of the bodies NOT at rest. With 600 and 2 400 hulls at rest it reads 0.
- **The timing part (a reading for the owner).** First five runs of 1 000 ticks with no hull: the noise is the
  spread of their medians, stated before the loaded runs. Then 600 and 2 400 hulls at rest: their medians within
  that noise. Then 600 hulls in orbit: reported, with its growth (the registered debt of the design's §16).

### 3.14 G-LEGS and G-SUIT (S1.6)

- **G-LEGS.** A walker on the radial floor at a full stick: the speed rises at the rated 3 m/s² and reaches
  1.4 m/s at tick 24 (`⌈(1.4/3)/0.02⌉`); then it holds. **The tolerance: the ramp ends within one tick of 24,
  and the speed holds within 1 mm/s of the stick's target** (the drive grid and the tick give 2 × 10⁻⁸ m/s; the
  Coriolis turn of 2.9 × 10⁻³ rad a minute changes the direction, and the legs correct it). With the run
  rating: 6 m/s at tick 100.
- A walker in the air: the legs give **zero** push (exact).
- The legs' push never passes `μ·N` (exact; `law.rs:180`).
- **G-SUIT.** The login suit: 15 m/s at tick 15 at 50 m/s², 500 m/s at tick 500 with the boost. The same
  tolerances.

### 3.15 G-STAND (S1.7)

- The tools' eye reaches each render stand and holds it while the capture runs. The tolerance comes with
  question 2 (§6).
- The render stands' frozen pictures (B71): each pair beside its frozen picture; a picture that changes goes to
  the owner, and nothing is frozen again without the owner's word.

### 3.16 The fence (S1.4)

- The crossing and containment modules may not name the law's module, the integrator's state or the seam's
  trait (the design's §6.2). **Pass or fail.** A planted name in a copy of a scanned module must fail the scan
  (the observed-failing control, as `tests/tests/crate_isolation.rs:177–203`).
- **The list, written 2026-12-12 (the owner's word "Proceed with all", PH17) before the scan's first run.**
  - The scanned modules: the crossing and containment path in `crates/sim/src/stub/` — `containment.rs`,
    `exterior.rs`, `aoi.rs`, `conversion.rs`, `crossing_receive.rs`, `handoff.rs`, `saga_arms.rs`,
    `realm_head.rs`, `lineage.rs`, `transient.rs`, `regions.rs`. The placement writer (`placement.rs`) is not in
    the list: it is the one place where the physics pass hands its result to the placements (SL4's junction).
  - The forbidden names, each matched as a WHOLE identifier anywhere in the file (code and comments):
    - the law's module: a path through it (`law::`);
    - the integrator's state and its step: `DrivenChildren`, `DrivenChild`, `DrivenState`, `advance_driven`,
      `advance_driven_at`, `advance_all_in`, `BodyFacts`, `Ambient`, `RealmField`, `MotionRecord`, `LoneFacts`,
      `split_step`, `step_with_contact`;
    - the narrow book's doors to the integrator's own book and its writer for the stand, which only the physics pass,
      the up-lanes and the stand may call: `integrator_mut`, `integrator_book`, `stand_at` (★ corrected after the
      first run and before the cut built these doors: the list first named one writer `step_each`, a name the cut never
      built; the first run's result does not depend on it);
    - ADDED with S1.4's parts 2 and 3, each before its run: the record's writer on the book (`motion_record`: the
      crossing carries the record from S1.9, and S1.9 takes the name off this list in the same change), the step
      between two instants and its driven form (`split_step_between`, `advance_driven_between`);
    - ADDED with S1.9 part 1, before its run (§3.29 item 6): the catch-up's names (`catch_up_arrivals`,
      `step_driven_child`, `live_arrivals`), with a planted control. `motion_record` stays on the list: part 1 adopts a
      hull at its flushed pose (`AuthoredMotion::new`) and does not call it. The fence's first run FAILED on a comment
      in `exterior.rs` that named `placement::live_arrivals`; CORRECTED (the comment reworded), then PASS (§3.30);
    - the seam's trait: none exists before step 3. Step 3 adds its name to this list in the same change.
  - The cut gives the crossing code ONE narrow book with private fields (`stub::authored::MovingChildren`): it reads
    a moving child's authored motion and its keys, holds and frees a child for a hand-over, adopts and releases a
    child. The integrator's own book (what each child states it does and is) stays in `drive.rs`, out of reach.
  - **The control.** The scanner runs over a planted line (`fn f(book: &DrivenChildren) {}`) and must report it. A
    lawful line (`fn f(book: &MovingChildren) {}`) and a name glued to another word (`ReDrivenChildren`, "re-driven")
    must pass.
  - **Expected at the first run: FAIL** in `containment.rs`, `exterior.rs`, `aoi.rs`, `saga_arms.rs`,
    `realm_head.rs`, `lineage.rs` and `regions.rs` (counted by a script before the run). The cut must change no
    number in any test.

### 3.17 S1.1's run (2026-12-12)

The owner's word: "Please proceed". No tolerance changed after this file was written. Every control failed as
required.

- **In the suite** (`cargo test -p vd-core`, debug): 401 unit tests pass (396 before S1.1, 5 new). The three fast
  gates pass: G-FALL and G-CORIOLIS (0° and 45°; the tick and half the tick; unrounded and on the record), the
  G-FALL control (the point mass alone and today's fold both miss by more than 1 µs), G-DRAG (the explicit
  control turns the hull round at 150 m/s).
- **The release readings** (`just physics-step1-readings`, 30 s on 12 threads):

| Gate | Tolerance | Reading | The model (Appendix A) |
|---|---|---|---|
| G-ORBIT energy, the tick | ≤ 2e-9 | 4.05e-10 | 1.1–4.8e-10 |
| G-ORBIT energy, half the tick | ≤ 2e-9 | 2.36e-10 | 1.8–6.4e-10 |
| G-ORBIT node in 86 400 s | ±1 % of +0.46772° | +0.46758° (−0.03 %) | +0.46758° |
| G-ORBIT perigee in 86 400 s | ±1 % of −0.49609° | −0.49482° (−0.26 %) | −0.49482° |
| G-ORBIT control, the point mass | must fail | node 0, perigee 0 | node 0, perigee 0 |
| G-ORBIT control, today's fold | must fail | energy 2.58e-4 | — |
| G-STEP ratio | 3.5–4.5 | 3.944 (7.832 mm, 1.986 mm) | 3.944 (7.832 mm, 1.986 mm) |
| G-ROUND median place | ≤ 20 m | 8.43 m | 3.1–9.9 m |
| G-ROUND energy's worst | ≤ 6.5e-9 | 2.75e-9 | 1.1–3.1e-9 |
| G-ROUND starts that gained energy | 1 to 11 of 12 | 5 | 2–8 |
| G-ROUND control, ties away from zero | must fail all three | 88.71 m, 1.32e-8, 12 of 12 | 79.9–89.1 m, 1.14–1.40e-8, 12 |

- **A reading only, not a gate:** G-ROUND's worst single start is 22.74 m (start 9). The model's 24 draws gave
  worst starts up to 29.8 m. That is why §3.4 gates the median and not the worst start.
- **What this proves.** The game's own `law::split_step` and `law::MotionRecord` give the model's numbers. G-STEP
  runs unrounded and equals the model to the last printed digit. The node and the perigee run on the record's
  grids: their rounding draws exist but do not show in the printed digits, so they also equal the model. The
  energy and G-ROUND carry visible draws, and they fall inside the model's spread. Example: a hull in a 400 km orbit over the home planet, stepped by the game's
  code and written to the record each tick for 86 400 s, keeps its energy to 4 parts in 10¹⁰, and its plane turns
  +0.468°, the other way from Earth's, as the closed form says.
- **What it does not prove.** Nothing in the game calls these functions yet. A hull in the window moves as before
  until S1.4.
- **NOT RUN: HR5's coverage of the new lines in `law.rs`.** The units were written to reach every branch, but no
  coverage run measured them. A `vd-core` coverage run needs the owner's word (B74); it is owed before step 1
  closes.

### 3.18 S1.2's run (2026-12-12)

What was built:
- `law::turning_terms` keeps the whole centrifugal term (the fold is gone).
- `drive::RealmLevel` holds the realm's level: the sea level that the realm states, or the ladder's datum where it
  states no sea. `None` for a realm with no level surface (a hull, a station, a star system).
- `drive::Ambient::pull_at` gives the realm's field plus the level part (`law::level_pull`) of its told turn. The
  integrator (`advance_driven_at`) reads its pull there.
- The composition root states the level: `body_start::level_of` and `state_level` at the body's start, and again
  in the shard the tick a first solve lands.

The gates (`crates/bins/tests/one_law_field.rs`), on the home planet's realm as its composition root builds it.
The known answers come from the pinned words alone, never from `law::level_pull`:

| Gate | Tolerance | Reading |
|---|---|---|
| G-LEVEL: the sideways rest on the realm's own level sphere (6 345 330.037 m) | ≤ 1e-12 m/s² | 3.8e-15 m/s² |
| G-LEVEL: the pull against the pinned potential's gradient (10 m difference) | ≤ 1e-8 m/s² | 7.5e-10 m/s² |
| G-LEVEL: a realm with no level (a turning station) | the field alone; its floor leans | yes |
| G-FALL, 0° and 45°, the tick and half the tick | 1 µs | at most 0.17 µs |
| G-CORIOLIS, the same four falls | 1 % | at most 0.06 % |
| G-FALL control: the realm without its level part | must fail | −422.3 µs |
| G-ORBIT energy, the tick / half the tick (release reading) | ≤ 2e-9 | 4.54e-10 / 1.99e-10 |
| G-ORBIT node / perigee in 86 400 s | ±1 % of +0.46772° / −0.49609° | +0.46758° / −0.49482° |
| G-ORBIT control: the realm without its level part | must fail | node 0, perigee 0 |

- **A slip in the test code, corrected before the gates ran to the end.** The test's datum literal was rounded
  (6 341 670 m). The realm's datum is the ladder's radius, 6 341 670.037 m (pinned in `vd_core::grid::shell`). The
  test's own check of the level stopped the first run. The literal now holds the pinned value. No tolerance
  changed.
- **The wire to the integrator** (`vd-sim`, `stub::tests::stand`): one run of the placement writer with the realm's
  field, its told turn and its level. A hull at rest on the level sphere at 45° keeps no sideways velocity after a
  tick; with no level it gains `Ω²r/2 · dt`. The observed-failing control: with the writer's `level_m` planted as
  `None`, the test fails (9.4e-5 m/s sideways).
- **The tests that could move, all green:** `vd-core` 401; `vd-sim` 698 (696 before; new: `pull_at`'s branches and
  the wire test); `vd-node` 211 + 5; `own_motion_fence` 2; `home_body_pin` 4; the 18 `vd-tests` scenario files
  (`frame_conversion_e2e` left out: two registered reds and two slow tests, as in §7); the whole workspace compiles
  with its tests. No existing test needed a change of its number: the drive's Coriolis test stands at the equator,
  where the fold and the whole term agree.
- **NOT RUN:** the `vd-bins` library tests (stopped by me: their debug moon solves do not touch S1.2), the cluster
  and flight tests, and HR5's coverage of the new lines.
- **RULED (PH12): a body too large for the ladder stands level at its drawn radius.** The ladder ends at a radius
  of about 42 700 km (`N_MAX` = 2²⁶ cells a face edge). A giant over that (a Jupiter-size or a Saturn-size body)
  gets its field and its told turn, but no body definition. Before PH12 it got no level: the fold hid the sideways
  part before S1.2, and after S1.2 a hull at 45° in such a realm felt the whole centrifugal term's sideways part,
  `Ω²R/2` (about 1.1 m/s² for a giant of Jupiter's size and day). Now `body_start::realm_level` gives the realm
  its own outline radius (`look_r`) as its level. See §3.19.

### 3.19 PH12's gate: G-LEVEL on a giant (written 2026-12-12, before the run)

- **The realm.** The first body of the home system whose drawn radius the ladder refuses, read from THE world
  (SL5): its region's outline radius, its told charter (gravity word, day), no body definition. If the home
  system holds no such body, the test fails and says so; no other world is made for it.
- **The path.** The level comes from `body_start::state_level` on a world that holds the realm's level resource,
  with the body that `BodyDefinition::from_seed` gives (`None`) and the outline radius, as `start_body` calls it.
- **The known answers, from the words alone** (`R` the outline radius, `Ω = 2π/day`, `s` and `c` the sine and
  the cosine of the latitude, `r` the distance from the centre):
  - the level is `R` exactly;
  - on the sphere of radius `R` the pull plus the whole centrifugal term has no sideways part;
  - at a height `h` over it the sideways part points to the equator and is `Ω²·s·c·(r − R⁵/r⁴)` (≈ `5h·Ω²·s·c`):
    the plumb line bends with height, as over a real giant;
  - the control (no level, as before PH12): the sideways part on the sphere is `Ω²·R·s·c`.
- **The tolerances.**
  - On the sphere, at every 5° of latitude and 30° of longitude: the sideways part ≤ 10⁻¹² m/s² (as G-LEVEL).
  - At 1 000 km over the sphere at 45°: within 10⁻⁹ of the closed form, relative.
  - The control at 45°: within 10⁻⁹ of `Ω²R/2`, relative.
- **THE RUN (2026-12-12): EVERY TOLERANCE HOLDS, none changed.** The test
  `g_level_a_giant_past_the_ladders_edge_stands_level_at_its_drawn_radius` (`crates/bins/tests/one_law_field.rs`).

  | Reading | Tolerance | Result |
  |---|---|---|
  | The level | the drawn radius exactly | 44 545 347.08 m, equal |
  | The sideways rest on the drawn sphere | ≤ 10⁻¹² m/s² | 1.87 × 10⁻¹⁷ m/s² |
  | 1 000 km up at 45° against the closed form | 10⁻⁹ relative | 7.483606 × 10⁻⁴ m/s², equal |
  | The control (no level) at 45° against `Ω²R/2` | 10⁻⁹ relative | 6.966467 × 10⁻³ m/s², equal |

  - **The body.** The home system holds ONE body past the ladder's edge: `planet-6f7df12934403809`, the drawn radius
    44 545 km, the day 355 271 s, the gravity word 49 mm/s², the density word 4 kg/m³. Its small numbers come from
    its small `Ω` and its weak pull, not from the law.
  - **The path.** The test starts the giant as the shard does (`body_start::start_body` on a world that holds the
    realm's field, level and configuration; a giant reads no store) and reads the realm's own field and level from
    that world. This is stronger than §3.19's written path (`state_level` alone); the tolerances are unchanged.
  - **The planted defects.** With `realm_level` made to ignore the radius, the test fails (`None` against the radius).
    With `None` planted in place of `look_r` at `start_body`'s call, the test fails the same way. Both restored.
  - **The other envelope bodies (a reading, not a gate).** The home system holds three more bodies with no solid
    surface, under the ladder's edge, so with a body definition. Their level is the ladder's datum, 0.2–0.4 % off the
    drawn radius. On the drawn sphere at 45° the sideways part is 3.7 × 10⁻³ m/s² (`planet-57b37d222be8beb8`, drawn
    17 081 km, datum 17 022 km), −7.3 × 10⁻⁴ m/s² (`planet-f61ccab01290a9c3`, drawn 37 922 km, datum 38 050 km) and
    3.2 × 10⁻⁴ m/s² (`planet-c4a1b8e340311a97`). REGISTERED in D-PHYS-1; PH12 does not reach them. ★ RULED BY PH13 the same day (§3.20): they now stand
    level at their drawn radius.
  - **The other tests of the file** still pass (5, and G-ORBIT ignored as a release reading); the workspace compiles
    with its tests; clippy `-D warnings` on `vd-bins` (lib, tests, bins) is clean.
  - **FOUND: the body is not physical** (density 4 kg/m³, about a quarter of the Earth's mass in 7 Earth radii; a
    second one, `planet-f61ccab01290a9c3`, at 19 kg/m³).
    The taxonomy keeps an envelope on a small cold body. REGISTERED as D-TAXON-1 (a world change; the owner's word on
    when). PH12 does not depend on it: the rule states the level of any body past the ladder's edge.

- **REGISTERED (D-PHYS-1): the level moves once at a first solve.** While a body's first solve runs, the realm
  states no sea, so its level is the datum. When the solve lands, the level moves up by the sea's height (3 660 m on
  the home planet). The level part then changes by at most 1.1 × 10⁻⁵ m/s², once. A realm whose store holds its
  world states the right level from its first tick.
- **What a player sees.** Nothing. Example: a hull at rest on the home planet's sea weighs 0.019 % less at the
  equator and 0.038 % more at the poles than before; nothing slides on the sea.

---

### 3.20 PH13's gate: every body with no solid surface stands level at its drawn radius (written 2026-12-12, before the run)

- **The rule (ruling PH13).** A body whose told charter states no solid surface stands level at its own outline radius,
  with or without a body definition. A body with a solid surface keeps PH-Q2's level: its datum plus its stated sea.
- **The realms.** Every body of the home system, read from THE world (SL5): the four with no solid surface (one past
  the ladder's edge, three under it) and every body with a solid surface.
- **The path.** Each body with no solid surface starts as the shard starts it (`body_start::start_body`; such a body
  reads no store). A body with a solid surface needs its first solve to start, so its level is read from
  `body_start::realm_level` with its own body definition and its told charter.
- **The known answers, from the words alone** (as §3.19):
  - a body with no solid surface: the level is its outline radius `R` exactly, and on the sphere of radius `R` the
    pull plus the whole centrifugal term has no sideways part;
  - a body with a solid surface: the level is its datum (its body's ladder radius) plus its stated sea, as before;
  - the control (PH12's rule, the datum, on a body with no solid surface under the edge): on its drawn sphere at 45°
    the sideways part is `Ω²·s·c·(R − r₀⁵/R⁴)`, `r₀` the datum.
- **The tolerances.**
  - The level of a body with no solid surface: equal to `R`.
  - Its sideways part on the drawn sphere, at every 5° of latitude and 30° of longitude: ≤ 10⁻¹² m/s².
  - The level of a body with a solid surface: equal to PH-Q2's level (`level_of`).
  - The control at 45°: within 10⁻⁹ of the closed form, relative.
- **THE RUN (2026-12-12). EVERY TOLERANCE HOLDS.** The test:
  `g_level_every_body_with_no_solid_surface_stands_level_at_its_drawn_radius` (`crates/bins/tests/one_law_field.rs`).

  | Body | Drawn radius `R` | Datum | Level | Most sideways on the drawn sphere | The control at 45° (the datum's lean) |
  |---|---|---|---|---|---|
  | `planet-6f7df12934403809` | 44 545 347 m | none (past the edge) | `R` | 1.9 × 10⁻¹⁷ m/s² | none (no datum) |
  | `planet-f61ccab01290a9c3` | 37 921 657 m | 38 050 020 m | `R` | 5.7 × 10⁻¹⁷ m/s² | 7.34 × 10⁻⁴ m/s² |
  | `planet-57b37d222be8beb8` | 17 081 088 m | 17 022 377 m | `R` | 8.9 × 10⁻¹⁶ m/s² | 3.70 × 10⁻³ m/s² |
  | `planet-c4a1b8e340311a97` | 28 109 645 m | 28 036 857 m | `R` | 2.9 × 10⁻¹⁴ m/s² | 3.18 × 10⁻⁴ m/s² |

  - The control column is the size of the lean that PH12's rule (the datum) gave; each equals its closed form within
    10⁻⁹. The new rule removes it.
  - The 19 bodies with a solid surface keep PH-Q2's level (`level_of`: the datum plus the stated sea).
  - The path: the four bodies start through `start_body`, as the shard starts them; the bodies with a solid surface
    through `realm_level` with their own body definition (their start needs a first solve).
  - Two defects planted, each FAILS the test: the rule that ignores the charter's word (`solid || true`: "planet-
    f61ccab01290a9c3: the level is the drawn radius", 38 050 020.2 against 37 921 656.8), and `true` in place of the
    charter's word at `start_body`'s call. Both restored; the test passes again.
  - No tolerance changed. The file's other tests pass (6 in all, G-ORBIT ignored as a release reading); clippy
    `-D warnings` on `vd-bins` and `vd-sim` (lib, tests, bins) is clean; the workspace compiles with its tests.
  - The second call site (the shard's artifact-landed block, `shard.rs`) reads the charter's word as
    `own_charter.is_some_and(solid_surface)`; an absent charter would read "no solid surface". It cannot be absent
    there: the shard sets its body and its boot only in the block that first sets its charter (`shard.rs:686–706`), and
    the artifact-landed block needs the boot. This site has NO planted control (no test runs the shard's main loop).
  - What a player sees: nothing today (no gate or flight test visits a gas planet's cloud tops). Example: a hull
    parked on the cloud tops of `planet-57b37d222be8beb8` at 45° got a sideways push toward the equator of 3.7 mm/s²;
    now it feels no sideways push (what holds it up there is step 2's, the air).

### 3.21 S1.3's run (2026-12-12)

- **The change.** One function, `vd_core::law::gm_of_words` (`g·R²` from the gravity word and the outline radius). The
  planet's realm reads it (`vd_bins::with_own_body`), and the star system's field reads it for every bodied child
  (`charter.rs`, `child_gm`: the told charter's gravity word at the child's own outline radius). A child with no charter
  or no drawn shell keeps `G × mass` (no realm reads a pull of its own; the world makes neither shape; a hand forest
  covers both arms).
- **G-ONE-GM PASSES, for every bodied child, not only the home planet and its moon.** The test:
  `g_one_gm_every_child_and_the_star_system_read_one_gm` (`crates/bins/tests/one_law_field.rs`). For each of the 23
  bodies, the radius from the child's OWN forest (its shard's `own_look_r`), the word from the charter that the star
  system states: the two `G·M` are equal bit for bit, and the pull at 4.73 radii is the same vector on both sides. The
  count of bodies is 23, as before.
- **The control FAILS, as required.** `G × mass` planted back in `child_gm`: "Planet(17313999383825979787): the realm's
  G·M 3.3733023188780744e16 against the star system's 3.3733500463171924e16". Restored; the test passes again.
- **The pins are unchanged.** `home_body_pin` (4 tests) and `celestial_ephemeris_pin` (1 test) pass with no change; the
  field tests pass (7, G-ORBIT ignored as a release reading).
- **FOUND: the bound of §3.8 ("at most 10⁻⁴ of the planet's pull") FAILS for 20 of the 23 bodies.** The change is the
  gravity word's floor to whole mm/s², up to one part in the word. MEASURED before the edit (`G × mass` against the
  words):

  | Body (gravity word) | The change of its pull in the star system |
  |---|---|
  | the home planet (9 818) | −8.8 × 10⁻⁵ |
  | the four solid planets with words 5 663 to 52 258 | −1.4 × 10⁻⁵ to −4.0 × 10⁻⁵ |
  | the gas planets: 50 837 / 2 154 / 210 / 49 | −1.4 × 10⁻⁵ / −2.3 × 10⁻⁴ / −4.5 × 10⁻³ / −2.0 × 10⁻² |
  | a solid planet (2 757) | −2.8 × 10⁻⁴ |
  | the 14 moons (words 110 to 726) | −2.7 × 10⁻⁵ to −4.2 × 10⁻³ |

  The ruling's question (PH-Q5) stated "up to 0.01 %"; that holds for the home planet only. No tolerance is widened: the
  owner's word is owed (PH-Q14; §6 question 1).
- **THE TRADE, BOTH SIDES.**
  - What S1.3 removed: at each body's bound, a step of the same fraction of the body's pull (1.4 × 10⁻⁵ to 2.0 × 10⁻²
    of it). Example: before S1.3, a hull that left the home planet's realm felt the planet 8.8 × 10⁻⁵ stronger outside.
  - What S1.3 moved to another place: each moon's closed-form orbit reads `μ = G × its planet's mass` (`generate.rs`,
    `central_mass`), and the star system's field now reads the planet's floored word. So a moon's frame and a hull near
    the moon feel their planet differently. The reading below measures it directly, as "the frame's lack" at each
    moon's bound: 3.3 × 10⁻⁵ m/s² at the home planet's moon, 3.3 × 10⁻⁴ m/s² at the moon of the word-210 gas planet
    (the floor's part of the planet's pull at the moon's centre).
  - Example: a hull on the home moon's orbit, on the far side of the planet from the moon, at the moon's speed. The hull
    is in the star system's realm. It falls a little slower than the moon's closed form, and its place along the orbit
    parts from the moon's by about 35 km each moon orbit of 15.2 hours (`4π·ε·r`, ε = 8.8 × 10⁻⁵, r = 31 200 km; an
    estimate for a circular orbit). The worst cases are the two gas planets with the coarsest words, and each of them
    has a moon. On the orbit of the word-210 planet's moon the hull parts by about 3 700 km each 52-hour orbit (6 % of
    the orbit's radius). On the orbit of the word-49 planet's moon it parts by about 54 000 km each 23.6-day orbit
    (25 % of the radius).
- **The star system's flight tests are NOT RUN** (cluster tests; B74, the owner's word). The candidates, found by a
  keyword search: `acceptance_flight`, `flight_table`, `two_ships`, `warp_pixels`, `rlm_demand_login`,
  `dual_cluster_crossing_smoke`. The size of the change is the table above.
- **THE STEP AT EVERY BOUND (G-SEAM; §6 question 2), MEASURED.** The reading:
  `g_seam_reading_the_step_at_every_bodys_bound` (ignored; a reading, not a gate). For each of the 23 bodies: 400
  directions on its bound plus the bound's points nearest to and farthest from every other body; 64 instants over the
  moons' longest period (45 days) and 64 over each moon period that the body takes part in. Each row agrees with its
  cause's closed form at the nearest approach to the third digit.
  - A body's realm holds its own pull in a frame that moves by its closed form. The star system holds the star, every
    planet and every moon. So the step at a bound is exactly three parts, and the reading sums them back to the whole:
    the star's tide across the bound, the other bodies' tides across it, and what the frame lacks of the field at the
    body's centre (a planet's frame has no wobble toward its moons; a moon's frame reads `G × mass` for its planet).
  - The results, as the closed form at the nearest approach (m/s², and the part of the body's own pull at its bound):

    | The bodies | The largest cause | The step |
    |---|---|---|
    | the 2 planets with no moon (words 52 258 and 12 652; bounds 2.0 million and 0.73 million km) | the star's tide | 3.5 × 10⁻³ (43 %) and 2.4 × 10⁻⁴ (19 %) |
    | the 7 planets with moons | one moon's WHOLE pull (its tide plus the frame's lack of it) | 2.9 × 10⁻⁴ to 7.4 × 10⁻² (5.5 % to 16 %) |
    | the 14 moons | the host planet's tide | 9.9 × 10⁻⁵ to 2.2 × 10⁻² (15 % to 38 %) |

    On a moon the largest step is on the far side from its host. There the host's tide and the frame's lack (S1.3's
    floor part) point the same way. With that part the moons' step reaches 43 % (the moon of the word-49 gas planet:
    a far-side tide of 9.2 × 10⁻⁵ plus a lack of 4.2 × 10⁻⁵ m/s²); §6 question 1's road (b) removes that part.

  - The home planet's row: its one moon, `Planet(2918819812335288845)` (`G·M` 4.11 × 10¹⁰ m³/s², its orbit 30 949 to
    31 487 km from the planet's centre, period 54 899 s), passes 822 km outside the bound of 30 127 km. At the bound's
    point nearest the moon, the hull misses the moon's whole pull, 6.09 × 10⁻² m/s². That is about 6 500 times §3.9's
    tolerance without the moons (9.3 × 10⁻⁶ m/s²), and 14 % of the planet's own pull there (0.44 m/s²). The star's tide
    there is 2.1 × 10⁻⁶ m/s².
  - What the parts mean. One acceleration stated down for the body's centre (PH3's form for the inside of a hull) cures
    only the frame's lack: up to 4.3 × 10⁻⁵ m/s² on a planet, the floor's part on a moon. The tides are the change of the
    field across the realm's volume. At a planet's bound with a moon just outside it, the tide is the moon's whole pull,
    and no short series about the planet's centre holds it.
  - The planet's shard is told only its own place (`ToldRow`). No code tells a realm the places or the masses of its
    siblings, so a realm cannot add any of these pulls without new data (SL6). The plan's old question 1 said that the
    star system states the moons' places to the planet already (B137 Q2). That was wrong; §6 is corrected.
  - In short: S1.3 removed a step of 1.4 × 10⁻⁵ to 2.0 × 10⁻² of the body's pull from a seam whose measured step is
    5.5 × 10⁻² to 0.43 of it.
  - This blocks nothing through S1.6. The step is S1.9's gate (the crossing). The window session after S1.6 (PH14) is
    near the ground, where the moon's tide is about 1.8 × 10⁻⁵ m/s² (`2·GM·R/d³` at the moon's closest approach), two
    millionths of the planet's pull.

- **★ PH15 BUILT AND RUN (2026-12-12).** The owner ruled road (b) (§6 question 1), on the condition that no realm or
  body calculates its own place.
  - The change: `BodyCharter::gm_m3_s2`, the body's `G·M` in whole m³/s² (`G` × its mass, floored), written by the star
    system with the charter (`charter.rs`). One function reads it, `vd_core::law::gm_of_word`. It has two readers: the
    star system's field (`child_gm`) and the body's realm (`with_own_body`, installed by `start_body`). No placement code
    reads it; the body's place stays the parent's `ToldRow`. The wire's minor and floor move to 47 (a field append in the
    charter's `TAG_CHARTER` field; 49 since the track moved onto `perf` on 2026-12-13, where 47 and 48 were taken); the widest self-look bag grows 251 → 261 bytes.
  - G-ONE-GM PASSES on all 23 bodies, bit for bit, with §3.8's rewritten tolerances:
    - every charter's word lies within one rounding under `G × mass` (`every_told_gm_word_lies_within_one_rounding_under_g_times_mass`);
    - every planet's word lies within one rounding under the `μ` its moons' closed forms read (14 moons);
    - so the star system's pull of a body is back to `G × mass` within one part in its `G·M`; the bound of 10⁻⁴ passes;
    - every realm's pull at its outline radius lies inside its gravity word's floor. The rise over the word: +8.8 × 10⁻⁵
      on the home planet (9.818 → 9.81887 m/s²), +2.0 % on the word-49 gas planet, at most +0.42 % on a body with ground
      (a moon, word 219).
  - The controls FAIL, as required: the field planted back on `G × mass` ("Planet(17782101822166660494): the realm's G·M
    6.91517072748257e14 against the star system's 6.915170727482579e14"); the word planted 2 m³/s² over `G × mass` fails
    both the rounding test and the moons' `μ` check; the realm's call site (`start_body`) planted 10⁹ m³/s² over the
    word fails the gas planets' level gate, which now also reads the installed pull against the word bit for bit
    (`one_law_field.rs`, "the realm's own pull is its told G·M word"). Restored; all pass. That gate starts only the
    bodies with no solid surface; a solid body takes the same line of `start_body`, but no test starts one (it needs a
    store).
  - The pins: `celestial_ephemeris_pin` unchanged; `home_body_pin` changes only by the new word, 398 512 734 331 776
    m³/s². S1.2's gates (`one_law_field`) pass again on the new number with their written tolerances.
  - The seam reading again: each moon's frame now lacks at most 8.7 × 10⁻⁶ m/s² (before: up to 3.3 × 10⁻⁴ m/s²; what
    stays is its sibling moons' pull at its centre). The moons' step is now 15 % to 38 % of their own pull (the host's
    tide alone); the other rows move in the third digit. The step at every bound is question 2, still open.
  - Example (DERIVED from the rounding bound; no flight run measured it): a hull on the moon's orbit of the word-49 gas
    planet drifted 54 000 km from the moon each orbit, for a difference of 2.0 × 10⁻² in the planet's `G·M`. The drift
    scales with that difference. Now the difference is under 1 m³/s², and the lightest planet the generator makes (one
    Mercury mass) has a `G·M` of about 2.2 × 10¹³ m³/s². So the drift is under a millimetre each orbit on every planet.
  - The word's room: the heaviest body the generator makes is a planet at its mass cap (one Jupiter mass), about
    1.27 × 10¹⁷ m³/s², about 145 times under the `u64`'s limit. A star has no charter.
  - The test modules whose charter fixtures gained the word were run too: the gateway's (228), the client's `net::`
    (57) and `chunks::`, the clouds' (17), `look::` (15), `home_body_pin` (4). Two failures were found, both older than
    PH15:
    - The gateway's floor test named floor 40 while HEAD's floor was 46 (red at HEAD). It now reads the floor's own
      constant, so the floor's move to 47 (49 on `perf`) cannot leave it behind; it passes.
    - `chunks::tests::the_sheet_stands_on_the_grounds_own_triangles_and_cuts_only_the_deep_floor` fails on the sheet's
      slope variance (it expects the even 7 m/s trade at every point). It fails at HEAD too, at the same assert (run
      2026-12-12 in a detached worktree of `90303d3f`), so its cause is older than step 1 (probably the sheltered
      water's wind, B348). Not cured here.
  - NOT RUN: the cluster tests (B74) and HR5's coverage of these lines. Two clippy findings in test files that this
    change does not touch (`crates/client/src/waves.rs:1347`, `crates/client-render/src/try_trees.rs:3768`) and the
    example `forest_bench` (a non-exhaustive match over the tree species) fail as before.

- **★ PH16 BUILT AND RUN (2026-12-12).** A realm counts the pull of its children only. The star system's field read the
  star as the star system's own mass at its own centre (`central_gm`, from the star system's own light); now the star is
  its own realm's mass, a child fixed at the place the star system authors for it (`FieldMasses::children` carries each
  child's fixed place; `FieldMasses::own_gm` holds only a star realm's own star). The star system counts nothing of its
  own; a galaxy counts none of its star systems (a region carries its star's light, no mass).
  - The home system's numbers do not move: the star sits at the centre (`at − 0 = at`), and the field sums the fixed
    children first, so the star stays first in the sum. S1.2's gates, G-ONE-GM and the seam reading pass unchanged.
  - New checks: the star system holds no mass of its own and its star is a fixed child at the centre; the star realm's
    own pull equals the mass its star system counts, bit for bit; a fixed child pulls from its authored place (a star
    1 AU off a hand-made realm's centre).
  - The controls FAIL, as required: the star system's own light planted back as its mass ("a star system is no body"),
    and a field that reads a fixed child from the realm's centre. Restored; all pass.
  - Run: `vd-physics` `worldgen::charter` (22), `vd-bins` `one_law_field` (8, and the seam reading); the workspace
    builds with its tests; clippy and fmt clean on `vd-physics` and `vd-bins`.

### 3.22 S1.4's run (2026-12-12, the owner's word "Proceed with all", PH17)

- **Part 1, the fence: BUILT AND RUN.** The scan of §3.16 FAILED at HEAD (`4316671f`) as expected: 18 lines in the seven
  expected modules (containment 3, exterior 6, aoi 2, saga_arms 1, realm_head 1, lineage 2, regions 3). The cut gives the
  crossing code the narrow book `stub::authored::MovingChildren`. After the cut the scan passes. `vd-sim`'s 698 tests
  pass with no number changed (699 with the narrow book's own test), and `hull_crossing_e2e` passes.

- **Part 2, the state on the record (written before its runs).**
  - **The form.** A driven child's authored motion holds its place as the tiered coordinate in its parent's frame (an
    integer cell and an offset, in the realm's tier; no longer an offset from its berth), its velocity, its facing and
    its spin. One constructor puts all four on the record's grids (`MotionRecord::write`, then its reading). The fields
    are private, so no writer can skip the grids. The writers: the crossing's adopt, the stand, the first state by a
    drive, the first state by facts, the step.
  - **Run 2a: the form only** (the grids not yet applied). Expected: every test number unchanged except the last bits
    of an `f64`; no tolerance changes.
  - **Run 2b: the grids applied. The rule for a test number that changes:** a place moves at most ½ µm on an axis at
    each write, a velocity ½ nm/s, a facing component 2⁻³¹, a spin ½ prad/s. A number that changes more is a defect,
    not the grid.
  - **The tests whose tolerance lies under that bound, each with its new known answer:**
    1. `drive::tests::a_push_becomes_speed_and_speed_becomes_distance`: the place 1.6 mm → **1.5995625 mm** (one cell of
       2⁻¹⁰ m and 623 µm; the offset 623.4375 µm rounds to 623 µm). The velocity 0.08 m/s is on the grid.
    2. The tests whose places are whole metres (1 m, 3 m, 5 m) with tolerances of 10⁻⁹ m: **unchanged** (1 m is
       1 024 cells exactly, so the grid holds it).
    3. `drive::tests::a_hull_falls_lands_rests_and_lifts_off_by_the_one_law`: the landing within 1 µm of the floor
       **holds** (the place is off the axis only along the radial, by at most ½ µm); "it rests, exactly" **holds** (the
       floor sets the place back at each tick, and the grid gives the same place each time).
    4. `drive::tests::a_built_hull_flies_and_does_not_know_which_parent_holds_it`: the two parents **equal bit for
       bit**; 98.1 m/s lies on the grid.
    5. (added before run 2b) `stand::the_first_statement_stands_every_buried_or_touching_parked_child_on_its_ground_at_once`:
       "its drive state at rest on that centre" — exactly nought → **within ½ µm on each axis**. The reason: the stand
       authors the child's centre off the grid (`fold_lift`), and the state is on the grid.
    6. (added before run 2b) `containment::a_realm_adopts_an_arriving_exterior_acks_its_promote_and_releases_it_at_the_demote`:
       the berth row's facing against `from_rotation_y(0.6)` — exact → **within 2⁻³¹ on each component**. The
       destination writes the record's facing and place into its berth row, its facings and its centre, so the berth,
       the facings and the motion agree **bit for bit** (that assert stays exact).
    7. (added before run 2b) `drive::tests::a_childs_first_driven_state_starts_in_its_parked_attitude`: the facing
       **equals the parked attitude on the record's grid** (exact), within 2⁻³¹ on each component of
       `from_rotation_x(0.7)`; the place (312 m = 319 488 cells) is on the grid (exact).
    - Every other test: the rule above.
  - **A lawful result of the grid.** A child slower than about 25 µm/s along an axis (½ µm in a tick of 0.02 s) does
    not move along that axis on the record. Its velocity still grows on the nanometre grid. No remainder is carried: the
    record IS the state (the design's §3.3).
  - **The fixed-point gate.** Every writer leaves the motion a fixed point of the grids: its record written and read
    back gives the same motion, bit for bit.
  - **A crossing does not change the speed.** Adopting a motion that is on the grid keeps its velocity, facing and spin
    bit for bit. The place may move by at most ½ µm on an axis where the tier changes (reported; it is G-SEAM's at
    S1.9). The facing crosses as the record holds it, never normalised again.
  - **A child whose berth is not on its parent's roster.** Its first state is the frame's origin plus its lift, as
    today's step read it (`Place::OPEN`). A test holds this branch. Unlike today, a berth that appears later does not
    move it: the place its parent authored stands.
  - **Run 2a: RUN.** `vd-sim`'s tests: 700 pass (699 and the stood place's own test), no number changed. The fence's
    test and `hull_crossing_e2e` pass.
  - **Run 2b: RUN.** 703 tests (700 and three new: the fixed-point gate for the book's writers and for drive's writers,
    and the crossing's speed). 701 passed and 2 FAILED, both by the grid, both inside the rule:
    - `placement::a_driven_childs_published_row_moves_and_a_still_ones_does_not`: 2.0399985 m against 2.04 m. Fifty
      steps write the place fifty times, so the rule allows 50 × ½ µm = 25 µm; the reading is 1.5 µm off.
    - `stand::the_realms_level_reaches_its_integrator_through_the_placement_writer`: the lean without a level is
      0.145 nm/s off its expected value. The step writes x and z to the nanometre per second, so the sideways part
      moves by at most √2 × ½ nm/s; the old tolerance (10⁻⁶ of the value, 0.09 nm/s) lay under the grid.
    - ★ A MISS OF THE LIST, NOT OF THE RULE. The list above named the tests whose tolerance lies under the rule's
      bound; it missed these two. Their new tolerances come from the rule's arithmetic (2.04 m ± 25 µm; the expected
      lean + √2 × ½ nm/s), never from the readings. "Every other test: the rule above" stood before the run.
    - The "on its level" part of the second test (sideways under 10⁻¹⁴ m/s) passes only because the test point has
      x = z, so both parts round alike. It is no evidence that the level holds to 10⁻¹⁴ m/s on the record.
    - The four listed tests pass with their new answers; the fence, `crate_isolation` (7) and `hull_crossing_e2e`
      pass. A compile-only check of the whole workspace (every target) finds one error only: the older
      `forest_bench` example (`Species::DwarfPine` and `Species::Willow` not matched), there before S1.4.

- **Part 3, the split step (written before its runs).**
  - **The core.** `law::split_step_between(facts, origin, pos, vel, (t0, t1), dt)`: the kicks read at the instants
    `t0` and `t1`, the turns, the drag and the drift over `dt`. `split_step(…, t0, dt)` is
    `split_step_between(…, (t0, t0 + dt), dt)`, so it gives the same bits. The gate: the core law tests,
    `physics_step1_gates` and `one_law_field` print every reading the same, bit for bit, before and after (their
    outputs are compared line by line).
  - **The step of a driven child** (`advance_driven_between`):
    - its accelerations at a point `p` and an instant `t`: its own push (turned by its facing at the step's start)
      and the realm's pull there (`Ambient::pull_at_time(p, t)`: the field and its level part);
    - the frame's turn: the realm's told turn, nought where it is told none;
    - the drag: `k = ½·ρ·C_d·A/m`; nought with no facts, in a vacuum, and where `k` is not a finite number;
    - ★ THE CONTACT RULE. A child that touches its floor at the step's start (`|r| ≤ floor + CONTACT_SLOP_M`, with
      ground held under it) takes today's floor step (`step_with_contact`; the field read at `t1`). Any other child
      takes the split step. If the split step ends under the floor, the step is done again as the floor step. So a
      body that nothing touches moves by the split step alone (step 3's engine takes over every contact later).
    - the spin and the facing: unchanged (the turn is integrated as today). REGISTERED: `turned()` uses a sine and a
      cosine, so §3.10's "five operations" covers the place and the velocity, not the attitude.
  - **The instants.** A realm steps once for each universe tick since its last step. The step `j` of `n` ends at the
    tick `end = now − (n − 1 − j)`; its instants are `t0 = end − 1` and `t1 = end` on the clock, in seconds at the
    tick rate. ★ THE TIME FACTOR DILATES THE STEP, NEVER THE CLOCK: the step's length is the tick's length times the
    shard's time factor; the field is read at the clock's own instants. Example: a shard at a factor of 2 steps a hull
    0.04 s each tick, and reads the planet's field at the tick's own two instants, 0.02 s apart.
  - **The known answers, each derived from the law before the run.**
    - The general rule: with a constant acceleration and no turn and no drag, the split step is exact —
      `x = x₀ + v₀·t + ½·a·t²` and `v = v₀ + a·t` at every step (Euler added ½·a·dt·t). So a number changes only
      where the body accelerates. The grid's bounds of part 2 apply at each write.
    1. `drive::tests::a_push_becomes_speed_and_speed_becomes_distance`: the place 1.5995625 mm → **0.8 mm** (800 µm,
       on the grid: exact to 10⁻¹²); the velocity 0.08 m/s unchanged.
    2. `placement::a_driven_childs_published_row_moves_and_a_still_ones_does_not`: 2.04 m → **2.00 m ± 25 µm**
       (fifty writes); the velocity 4 m/s unchanged.
    3. `drive::tests::a_child_that_never_stated_its_facts_coasts_and_is_pushed_without_drag`: the place 5 m →
       **3 m** (1 m/s for 1 s and ½ × 4 m/s² × 1 s²; one write, on the grid); the velocity 5 m/s unchanged; the drag's
       two inequalities hold.
    4. Unchanged: every test of a child at a constant velocity (the step count, the frozen child, containment's
       5 000 m and 310 m), the velocities after a push (`nothing_here_caps…` 800 m/s, `a_built_hull_flies…` 98.1 m/s,
       `a_child_with_facts_and_a_push…` 4 m/s), and the inequalities of drag.
    5. `drive::tests::a_hull_falls_lands_rests_and_lifts_off_by_the_one_law`: **holds** (it lands within 1 µm of the
       floor, rests exactly, and lifts off).
    6. `drive::tests::a_hull_dropped_over_a_turning_equator_lands_east_by_the_coriolis_term`: **holds** within its
       3 % of `(2/3)·Ω·√(2h³/g)`; the reading is reported.
    7. `stand::the_realms_level_reaches_its_integrator_through_the_placement_writer`: the sideways part has two
       parts, and the test reads them apart.
       - The part along the meridian (toward the equator — the level's own question): with the level, at most
         √2 × ½ nm/s (the grid); without it, `½·Ω²·r₀·dt` within 10⁻⁶ of it plus √2 × ½ nm/s.
       - The east–west part: the Coriolis turn of the speed the tick gives. Euler's first tick from rest read the
         Coriolis term at the start's velocity, nought, so it had none. The split step turns the half-kicked velocity
         by `2Ω·dt`: `|v_east| = Ω·g_x·dt²` with `g_x = g_e/√2` the pull's part in the x–z plane's x and
         `g_e = g − ¼·Ω²·r₀` (the pull, the whole centrifugal term and the level part, radial together at 45°).
         With the level: `2.42 × 10⁻⁵ × 9.81706 × 0.05² / √2 = 4.1997 × 10⁻⁷ m/s`, within 10⁻³ of it plus
         √2 × ½ nm/s.
    8. Every other driven-hull test: the general rule. A test not on this list that fails gets its known answer
       derived from the law, not from the run, and is judged against it; a number off its derived answer by more than
       the grid is a defect.
  - **A new test.** A hull that falls over held ground follows the pure split path (`split_step_between` on the record,
    each step written) bit for bit until the tick it touches, and then stands on its floor.
  - **Run 3: RUN.**
    - The core gate passes. The core law tests (13 at HEAD `4316671f`; 14 after, with the new test of the instants),
      `physics_step1_gates` (debug, and its release readings) and `one_law_field` (release, 10 tests) print every
      reading the same, line for line, at HEAD and after. Example: G-ORBIT on the realm's field at 0.02 s reads
      "energy 2.562e-10; node +0.46756°, perigee −0.49480°" in both runs.
    - The new core test: with a(t) = (t, 0, 0) m/s², the instants 1 s and 3 s and a step of 0.5 s, the place is
      0.125 m and the velocity 1.0 m/s, exact. `split_step` equals `split_step_between` bit for bit with a turn and a
      drag.
    - `vd-sim`: 705 passed, 0 failed, 3 ignored (703 and two new tests). Each known answer is met as written: (1) the
      push 0.8 mm, to 10⁻¹²; (2) the row 2.00 m within 25 µm; (3) the coast 3 m; (4) unchanged; (5) holds; (6) holds
      (its reading is in the gates' run below); (7) both parts within their bounds; (8) no other test failed.
    - The new test: the falling hull follows the pure core loop bit for bit at each tick before it touches (more than 90
      ticks). Then it stands within 1 µm of its floor, its velocity nought.
    - The test of the instants (`drive::tests::each_step_reads_the_field_at_the_clocks_own_instants_over_the_dilated_length`):
      with a(t) = (t, 0, 0) m/s², 50 ticks a second and a time factor of 2 (a step of 0.04 s), the one step at tick 9
      gives 0.0068 m/s; the jump to tick 11 gives two steps and 0.0228 m/s, both within 10⁻¹⁵.
    - The fence (`crate_isolation`, 7) and `hull_crossing_e2e` pass.

- **Part 4, one step length (written before its run).**
  - The occupants' re-advance (`transient.rs`: `readvance_dots` and `readvance_transients`) steps by the elapsed ticks
    × the tick's length × the shard's time factor, as the walk (`dot.rs`) and the driven children already do. At the
    factor 1 every number stays byte-identical (a product with 1.0 is exact).
  - The test: a held piece of debris at 10 m/s, stamped two ticks back, in a shard at a factor of 2, moves **2 m**
    (2 × 0.05 s × 2 × 10 m/s), exact.
  - Not here: the crossing's ballistic gap (`exterior.rs`) is S1.9's (PH-Q6).
  - **Run 4: RUN.** The test passes: 2 m, exact. Every other test keeps its number (the factor is 1 there).

- **The gates (written before their runs).**
  - **G-IDENTICAL (HR4).** One fixture on two shard kinds — a star system's shard and a planet's shard, under their
    real profiles. The same realm field (a point mass: 9.818 m/s² at 6 400 km), the same told turn (the home day,
    2π/259 597 s), the same level (6 400 km). A child berthed 100 m over the level at 45°, attested at one node. Its
    drive each tick for 3 000 ticks: the push that holds it against the pull, the whole centrifugal term and the
    level part at the berth (on the drive grid), and 0.05 m/s² east. The gate, with no tolerance (bit for bit):
    - every drive is admitted (3 000, none refused);
    - the child moves (its record changes);
    - at every tick the two shards' records are equal, byte for byte;
    - and both equal a pure loop of the core step (`split_step_between` on the record, with the same push and the
      same instants), byte for byte.
  - **G-HOVER (open loop).** On the home planet's own field (`home_realm()`: the `G·M` word, the told day, the
    level), a hull 100 m over the sea at 45° pushes, for 3 000 ticks of 0.02 s (60 s), the push that holds it at its
    start, written on the drive grid (at most ½ × 10⁻⁶ m/s² off on an axis), through the game's step
    (`advance_driven_between`). The residual `a_res` (the grid push less the exact hold) is at most
    √3 × ½ × 10⁻⁶ m/s². The gates:
    - its place moves **under 1.7 mm** (§3.11's tolerance, accepted with the plan, unchanged: ½ × |a_res| × T² is at
      most 1.56 mm; the model measured the record's rounding at about 0.02 mm). The record's worst case is larger
      (½ µm at each of 3 000 writes); if the gate fails by the grid alone, that is reported, never widened;
    - ★ corrected before any run: its velocity at the end lies, on each axis, within 1 % of `|a_res| × T` plus
      3 000 × ½ nm/s (1.5 µm/s) of `a_res × T` — the 1 % for the Coriolis turn of 2Ω·T = 0.003 rad over the minute
      and the field's change over the millimetres moved; the 1.5 µm/s for the velocity grid's rounding at each write
      (the increment of a tick, about 10 nm/s on an axis, rounds the same way each tick). The first form of this
      bullet missed the second term;
    - READINGS: the residual, the ticks in which the place did not change (the record's dead band: a body slower than
      about 25 µm/s on an axis does not move on the record at 0.02 s a tick), and the end velocity against `a_res × T`.
    - The velocity gate exists because the place gate alone can pass for the wrong reason: while the velocity stays
      under about 25 µm/s, the place cannot move on the record at all.
- **The gates: RUN (2026-12-12).** No gate's tolerance changed after its run. (The two older tests of run 2b are the
  only tolerances set after a run, from the rule written before it; see run 2b.)
  - **G-IDENTICAL: PASSES, bit for bit.** Each shard admits all 3 000 drives and refuses none. The child moves. At every
    tick the star system's shard and the planet's shard hold the same record, byte for byte, and both equal the pure loop
    of the core step.
  - **G-HOVER (open loop): PASSES.** The readings:
    - the residual (3.6375 × 10⁻⁷, 0, 1.5664 × 10⁻⁷) m/s², |a_res| 3.960 × 10⁻⁷ m/s² (the bound: 8.7 × 10⁻⁷);
    - the place moved 0.0000 mm: it stood still in 3 000 of 3 000 ticks;
    - the end velocity (21, 0, 9) µm/s against a_res × T = (21.83, 0, 9.40) µm/s.
  - ★ HOW TO READ G-HOVER.
    - The place gate passes by the record's dead band, not by the law. The velocity stays under about 25 µm/s for the
      whole minute, so the place cannot move on the record.
    - The velocity gate carries the proof: the velocity grows by the residual alone, as the law says.
    - The velocity reads about 4 % low (0.83 µm/s on x, 0.40 µm/s on z), inside its grid term (1.5 µm/s). Each tick adds
      7.27 nm/s on x and 3.13 nm/s on z. The write to the nm/s grid rounds that increment to 7 and 3 nm/s at each tick:
      3 000 × 7 nm/s = 21 µm/s and 3 000 × 3 nm/s = 9 µm/s, exactly the readings.
    - DERIVED FROM THE SAME GRID (registered, not measured apart): a constant acceleration under 2.5 × 10⁻⁸ m/s² on an
      axis (½ nm/s in a tick of 0.02 s) never changes the velocity on the record; a larger one is rounded at each tick.
      The record's form is ruled (PH-Q4); this is its price at the smallest pushes. Example: a hull that coasts in the home planet's
      realm with a net pull of 2 × 10⁻⁸ m/s² left on it keeps its velocity on the record, bit for bit.
  - **G-CORIOLIS (the game's step, 1 ms):** east 21.910 mm against 21.979 mm (−0.31 %, inside 3 %).
  - The runs: `vd-sim` 707 passed, 0 failed, 3 ignored; `crate_isolation` 7; `hull_crossing_e2e` 1; `one_law_field`
    (debug) 9 passed, 2 ignored.
  - Clippy (`-D warnings`) on `vd-core`, `vd-sim`, `one_law_field`, `crate_isolation` and `hull_crossing_e2e` found one
    lint, in the fence's cut (`exterior.rs`: a hand-written `Option::zip`). The cure is the same lookup in one call.
    Then clippy is clean, fmt is clean, and `vd-sim` ran again: 707 passed, 0 failed, 3 ignored; `crate_isolation` and `hull_crossing_e2e` pass.
  - The privacy scan finds no private path and no address in the changed lines. One older committed line of
    `CLAUDE.md` names the asset library's local path; S1.4 does not change it.
  - NOT RUN (the owner's word owed, B74): HR5's coverage of S1.4's lines (§7: a slice that changes a file closes that
    file's misses), the cluster, flight and render gates.

### 3.23 S1.5's run (2026-12-12, the owner's word "Commit and proceed"; this part written before the run)

- **The scope.**
  - A realm that holds ground moves every parked child by the law. The realm holds ground when its ground source is
    armed: a planet or a moon with its world in hand.
  - A parked child enters the law when its realm can answer its support. That is the realm's first statement of where
    its children stand (its ground is here), or the moment its own ground arrives. Before that it stays at its berth,
    as a child over ground that is not held waits today. Never earlier: with no contact, a body falls through the
    planet.
  - REGISTERED (D-PHYS-1): in a realm with no ground (a star system, the galaxy, a hull, a station), a parked child
    stays a static row, as today. With no support a body never rests, so the law would step it forever. Example: a
    hull parked in the home system would fall toward the star.
- **The states of a child that the realm moves by the law** (the integrator's book, `drive.rs`):
  1. AWAKE: the law steps it at each tick.
  2. CARRIED: awake, but its ground carries it over the ramp (B81 Q6). The law does not step it.
  3. AT REST: in the book's rest set. No pass steps it.
  - The book keeps the child's entry across rest (its facts, its fences). Only its set changes.
- **The rest test** (after each step of the law, at the step's end):
  1. A support: the contact at its place exists and `|r| ≤ floor + CONTACT_SLOP_M` (1 mm). Before step 3 the one
     support is the radial floor.
  2. Coulomb's hold. The acceleration `a` is the field with its level part at `t1`, the turning terms and the drag
     (its own push is nought, item 5). The floor presses the body (`−a·up > 0`), and the sideways part of `a` is at
     most `μ` times that press (`μ`: Byerlee's 0.85).
  3. Slow on the record (PH-Q11): `4·|v|² < 1 953 125²`, with `v` the record's velocity in nm/s (in i128). This is
     `|v| < 976 562.5 nm/s`, exactly.
  4. The spin (DERIVED from PH-Q11, not ruled): `|ω| × reach < 0.9765625 mm/s`, with `reach` the circumscribed radius
     of the child's bound. So no point of the body moves one fine cell in 1 s. Example: hull 15's bound reaches 21.1 m,
     so its limit is 4.6 × 10⁻⁵ rad/s.
  5. No push and no turn of its own (fresh), and no hand-over holds it.
  - The time (PH-Q11): `N = ⌈1 s / dt⌉` passing steps in a row, with `dt` the step's length. N is 50 at 0.02 s, 20 at
    the stand rig's 0.05 s and 100 at 0.01 s. A step that fails sets the count to nought. **The fence-post:** the body
    rests at the end of its N-th passing step. Then the seam writes nought speed and nought spin.
- **What happens at rest** (in the placement writer, at the same tick):
  - The rest place and the rest facing fold into the centre that the realm authors for the child (the `land` path; the
    lift goes to nought). So a static row (a station's) and the motion agree.
  - The standing book reads the child's ground patches again at its rest place and keeps that ground (the kept ground
    of 2026-11-23).
- **What wakes it** (an event, never a check at each tick):
  - A drive whose push or turn is not nought. ★ "THE SAME TICK": the physics pass runs before the inbound lane. So the
    child leaves the rest set at the tick its drive is admitted, and the law takes its first step at the next pass, as
    for any drive (a drive admitted at tick k applies at k + 1).
  - A support change: a patch under it changes, and its new floor differs from its place by more than 1 mm. The child
    leaves the rest set at that tick. The ramp carries it to its new floor over 0.5 s (B81 Q6; the design's §6.4: the
    realm moves the body with the ground). At the ramp's end the law holds it on its floor, and it rests again N steps
    later.
  - Arriving facts do not wake it. A crossing's arrival enters awake.
- **What stays as today:** the stand's ramp and its kept ground. A pilot's hull (awake) meets its ground by the law's
  contact, read live at each step.
- **The known answers and the tolerances of §3.12 and §3.13, each fixture written now:**
  - **G-REST item 1.**
    - The fixture: the home planet's realm as its composition root composes it. The point mass of the `G·M` word
      398 512 734 331 776 m³/s², the told turn 2π/259 597 s about z, the level 6 345 330.037 m, a ground that is the
      level's sphere, and the game's tick of 0.02 s. A hull with hull 15's bound (half extents 6, 3, 20 m) in this
      realm's own axes. At the equator its floor `r_f` is the level + 6 m (its support) + 1 m (the clearance); at 45° the
      support is 18.385 m. Its berth stands its centre 200 m over `r_f`. Nobody drives it.
    - **h is the centre's travel from its berth to `r_f`.**
    - The known answer: `t = arcosh(1/(1 − γ·h/g₀))/√γ`. Here `g₀` is the radial pull at `r_f` from the pinned words
      alone: `G·M/r_f² − Ω²·r_f·(1 − s²) + Ω²·r₀⁵·½(3s² − 1)/r_f⁴`, with `s = sin φ` and `r₀` the level. And
      `γ = 2·G·M/r_f³`. At the equator `t` = 6.359125052 s.
    - The formula's own error at 200 m (MEASURED in a model against RK4 at 1 ms, with the whole field and the turning
      terms): +0.014 µs at the equator, −0.053 µs at 45°.
    - The reading: the book redoes the landing step as the floor step, so it cannot give the time. The test reads the
      time at the law's level. From the last state over the floor it takes one split step of the law
      (`split_step_between`, no contact) and reads the crossing of `r_f` on the Hermite cubic, as G-FALL does. The time
      counts from the start of the hull's first step.
    - **The tolerance: 1 µs**, at the equator and at 45°. Then the hull rests at the end of its N-th passing step on its
      floor.
  - **G-REST item 2.** The same hull at rest, 10 000 ticks more. Its record (place, velocity, facing, spin) stays the
    same, bit for bit, at every tick. The law's count of the bodies it stepped reads **0** at every tick (exact).
  - **G-REST item 3.** Two books hold the same child: one at rest, one awake at the same record. The same drive (a push
    of 1 m/s² up its own y, on the drive grid) is admitted to both at tick k. The resting child is awake at the end of
    tick k (exact). From tick k + 1 the two records stay the same, bit for bit, for 100 ticks.
  - **G-REST item 4.** The pure test, exact:
    - 976 562 nm/s on one axis passes; 976 563 nm/s fails.
    - On the diagonal, (690 533, 690 533, 0) nm/s passes and (690 534, 690 534, 0) nm/s fails.
    - N passing steps rest at the N-th step; N − 1 do not; one failing step between them sets the count to nought.
    - N is 50, 20 and 100 for 0.02 s, 0.05 s and 0.01 s.
  - **G-REST item 5.** The hull at rest on a patch of the test ground. The patch drops 2 m at tick k.
    - At the end of the stand's pass at tick k, the hull is not at rest (exact).
    - The ramp carries it to its new floor in 0.5 s: at the ramp's end its place is within 1 µm of its new floor (the
      ramp lands on the record's grid).
    - It rests again N passing steps later.
    - "The body under it wakes": NO FIXTURE before step 3, because before step 3 a body's one support is the radial
      floor (§5). REGISTERED.
  - **G-SCALE, the structural part (exact).** 600 and 2 400 hulls, each berthed over its own floor on the test ground.
    After they rest, the law's count of the bodies stepped reads 0 at every tick for 100 ticks. With k of them woken by
    a push, it reads k.
  - **G-SCALE, the timing part (a reading for the owner).**
    - ★ THE TIMED SCOPE (fixed before the run): the physics passes alone, that is the stand's system and the law's pass
      with its rest handling. NOT the placement book's overlay. The reason: every hull sits in `movers_of` (a ship is
      never a static row, 2026-09-05), so the book's overlay and the window lane author or ship a row for each hull at
      each tick, at rest or not. That row walk is REGISTERED (D-PHYS-1). Its cost is a second reading: the whole
      placement writer's time.
    - Five runs of 1 000 ticks with no hull: the noise is the spread (the largest less the smallest) of their medians,
      stated before the loaded runs. Then 600 and 2 400 hulls at rest: their medians within that noise. Then 600 hulls
      in orbit: reported, with its growth. A release build on this Mac.
- **The older tests whose assertions change** (listed before the run, each with its new known answer):
  1. `stand::the_first_statement_stands_every_buried_or_touching_parked_child_on_its_ground_at_once`: "500 m up it
     hovers" changes. The hull 500 m up enters the book awake at its berth (not stood, no lift). Hull 15 and the pad
     enter the book awake at their stood places.
  2. `stand::a_standing_child_follows_its_ground_over_the_ramp_and_a_hovering_one_moves_only_when_buried`: the ramp now
     carries a child AT REST (the test rests it first). A child 500 m up no longer hovers: it is awake, the law moves
     it, and a rise of the ground under it changes nothing in the stand.
  3. `stand::a_child_that_flies_or_leaves_the_realm_leaves_the_standing_book`: a pilot's push in the ramp ends the
     ramp (the push wakes it). A child that flies keeps its patches until it rests again. A child that the realm no
     longer holds leaves the book.
  4. `stand::the_realm_keeps_the_ground_its_standing_book_reads`: the kept set holds the patches of every child the
     realm moves by the law over its ground, falling or at rest, read again at rest.
  - The rule for every other test: a test that reads a child after the child rested reads it through the book's
    lookup. Its place is unchanged, and its velocity and spin are nought from its rest tick. Any other change is a
    defect.
- **What was built** (2026-12-12):
  - The law's rest rule, pure (`vd_core::law`): `REST_TIME_S`, `REST_SPEED_MPS`, `slow_on_record` (in i128, saturating),
    `spin_slow`, `held_by` (Coulomb), `rest_steps`, `rest_clock`.
  - The integrator's book (`drive.rs`): the awake set, the rest book (`RestBook`) and the count of the bodies stepped in
    the last pass; each entry's rest clock (`slow_steps`) and its CARRIED bit; the rest test after each step
    (`passes_rest`); `rest`, `wake`, `carry`, `land`, `enter`. A drive with a push or a turn wakes the child at its
    admission; facts do not.
  - The narrow book (`authored.rs`): `moves` (awake), `rests`, `held` (both sets), `carried`; the stand's doors
    `enter_law`, `carry_on_ground`, `land_on_floor`. A crossing's arrival enters awake; a release leaves both sets.
  - The stand (`stand.rs`): the standing book reads the patches of every child it enters into the law; a parked child
    over its ground enters the law at its berth and falls (PH-Q3; "it hovers" is deleted); a child at rest whose floor
    moves by more than 1 mm is carried over the ramp, then held by the law; `rested` folds the rest place into the
    centre (`RealmRegions::rest_at`) and reads the patches again there.
  - The placement writer (`placement.rs`): the law's pass is one function, `step_children`, which the writer runs
    first (G-SCALE times it alone); the books are written after it, as before.
  - The containment's live set reads `MovingChildren::held` (a child at rest stays a live exterior).
  - The law's fence (`crate_isolation`), added during the run, before its own run: the stand's three doors have
    distinctive names, so the fence refuses them by name, as it refuses `stand_at`; it also refuses `RestBook`,
    `held_mut` and `step_children`. (The common words `enter`, `carry`, `land` hit 17 lines of the fenced modules.)
- **The gates: RUN (2026-12-12).** No gate's tolerance changed after its run.
  - **G-REST item 1: PASSES.** The law's landing time against the known answer:
    - at the equator: 6.359125011 s against 6.359125052 s, **−0.041 µs** (h 200.000000 m);
    - at 45°: 6.357644573 s against 6.357644420 s, **+0.153 µs**;
    - with the formula's own error (+0.014 µs and −0.053 µs), the law against the RK4 model reads −0.027 µs and
      +0.100 µs.
    - The hull landed at tick 1 317 and rested at tick 1 367 at both latitudes: the landing step fails the rest test,
      and the 50 steps after it pass. The cause is DERIVED, not printed: the Coriolis term's sideways speed at the
      landing, about Ω·g·t² ≈ 9.6 mm/s at the equator, is over the rest speed, and the next floor step's friction
      takes it. It rests
      −1.9 × 10⁻⁷ m and +2.9 × 10⁻⁸ m off its floor, with nought speed and nought spin.
  - **G-REST item 2: PASSES (exact).** 10 000 ticks at rest at each latitude: the record is the same bit for bit at
    every tick, and the law steps 0 bodies at every tick.
  - **G-REST item 3: PASSES (exact).** The resting child is awake at the end of tick k. The two books hold the same
    entry, and the same record at every tick for 100 ticks. The fixture's pull, chosen at the run because the plan did
    not fix it: 0.5 m/s² down, so the push lifts the hull (it rose 5.3 mm). Both rested again at tick k + 67.
  - **G-REST item 4: PASSES (exact)**, in `law.rs` (with i64's extremes: the sum saturates and the body is not slow).
  - **G-REST item 5: PASSES.** At the end of the stand's pass at tick k the hull is not at rest and its ground carries
    it. The ramp landed 25 ticks (0.5 s) after the drop, −1.9 × 10⁻⁷ m off its new floor. The first step on the new
    floor passes, and it rests again at the end of its 50th passing step.
  - **G-SCALE, the structural part: PASSES (exact).** 600 and 2 400 hulls, each berthed 5 m over its floor, all rest by
    tick 1 100. For 100 ticks the law steps 0 bodies. Seven pushes admitted at tick k: the law steps 7 at tick k + 1.
    - The first run of this gate read 14, and the cause was the test: it skipped tick k, so the next pass covered two
      universe ticks and stepped each woken hull twice (the book's own count, "a body stepped twice in a pass of two
      universe ticks counts twice"). The test now runs tick k before the pushes, as the schedule does. The rule and the
      number did not change.
  - **G-SCALE, the timing part (a release build on this Mac; the timer's step is about 42 ns):**
    - no hull: the five medians of the stand and the law 0.125, 0.125, 0.125, 0.125, 0.125 µs; **the noise 0.000 µs**
      (the medians agree to the timer's step);
    - 600 hulls at rest: 0.125 µs; 2 400 hulls at rest: 0.125 µs. **Both within the noise.** The reading can see no
      difference finer than the timer's step;
    - 600 hulls in orbit 400 km up: 252.4 µs, **0.42 µs a hull**; the law stepped 600;
    - the second reading, the whole placement writer: 0.21 µs with no hull, **30.5 µs with 600 hulls at rest and
      160.7 µs with 2 400**. That is the row walk REGISTERED above (each hull's row each tick, a ship is never a static
      row).
  - **Added after the review, before the report** (each passes): the book's doors on a child at rest (facts that
    arrive leave it at rest and are stored; a drive with no push and no turn leaves it at rest; a hold and a free keep
    it at rest; an arrival over it enters awake; a release takes it out of both sets), and the window lane's one set
    of movers: a station's pad parked on its floor is a mover while awake, leaves the set at the tick it rests, and its
    static row stands at its rest place within 1 µm. Both window systems read that one set after the tick's inbound,
    so a child is on exactly one lane at each tick.
  - **Checked by reading:** after the realm's first statement a parked child appears only by an arrival, which enters
    the law awake (a berth's facing is written at boot, at an arrival and at rest). REGISTERED: the fall of a child
    berthed in the air plays once for each start of its realm.
  - **The scope's exact form:** a parked child that stated nothing waits at its berth until its realm can answer its
    support. A child whose drive or facts arrived holds an awake entry in any realm, as before S1.5 (registered item 7
    is the same hole in a planet's realm before its ground is armed).
  - **The older tests:** the four listed tests changed as listed, and pass. One change more than the list: the stand's
    reading `Standing::stands` now means "the realm reads its ground under this child" (the one book of S1.5). So the
    hull over ground that is not held reads `true` in test 1; it still waits at its berth and does not enter the law, as
    before. Every other test passes unchanged.
  - The runs: `vd-sim` 711 passed, 0 failed, 4 ignored (and again on the final code, after the fence's names and fmt:
    711 passed, 0 failed, 4 ignored; and on the final code with the two tests added after the review: 713 passed,
    0 failed, 4 ignored);
    `crate_isolation` 7; `hull_crossing_e2e` 1; `one_law_field` 9 passed, 2 ignored; `vd-core` `law::` 14.
  - Clippy (`-D warnings`, all targets) on `vd-core`, `vd-sim` and `vd-tests` is clean (the timing reading states the
    crate's wall-clock exemption, as the window lane's measurement does). Fmt is clean. `vd-node`, `vd-bins` and
    `vd-harness` build (libraries, binaries, tests).
  - Found beside it, older than step 1: the `vd-bins` example `forest_bench` does not build (`Species::DwarfPine` and
    `Species::Willow` not covered; the example is unchanged since B307–B308, and the kinds came with B319).
  - The privacy scan finds no private path and no address in the changed lines.
  - NOT RUN (the owner's word owed, B74): HR5's coverage of S1.5's lines, the cluster, flight and render gates.

### 3.24 S1.6's build: the walker's body under the law (2026-12-12, the owner's word "Commit and proceed with the next step"; this part written before the run)

The texts do not rule four points that the build needs. Each point below is the author's decision. Each one is NOT
RULED and goes to the owner with the report. The window session after S1.6 (PH14) shows each one.

**What the texts give.**
- B143, B144: one law for every occupant; no walk mode and no fly mode; the legs push where the ground holds the
  occupant; the suit pushes wherever it is worn.
- B145: the legs push 3 m/s², walk 1.4 m/s and run 6 m/s; the login EVA suit pushes 50 m/s², cruises at 15 m/s and
  boosts to 500 m/s; the stick is a fraction of the rating; the walker's speed law, the throttle ladder and `walk_to`
  retire. Its example: "they walk … they fire the suit and rise … landing, their legs walk them again".
- B144 item 3: an autopilot presses the stick to hold the tools' eye (S1.7).
- The suit ruling (2026-09-05): without a suit a character cannot move in space; the suit states its rating.

**Decision 1 — when the suit pushes (NOT RULED; ★ PH26, 2026-12-13: the hold at a released key RULED, option (a); the
fire rule below NOT RULED again, because `Space` on the floor would jump; the suit's behaviour moves onto the suit's own
record; ★ PH27, 2026-12-13: a separate switch, the key `X` (the track's choice), turns on the self-support; ★ PH28,
2026-12-13, which CORRECTS PH27's reading: the switch IS the engagement — off, the suit does nothing and `Space` jumps;
on, the suit holds the walker's level at once and `Space` lifts, with no jump; on the floor the legs walk (the track's
reading, NOT RULED); case 2 below then holds with the switch off only; the login suit's switch OPEN).** A rule must pass five cases: (1) G-LEGS ends at 1.4 m/s, not at the
suit's 15 m/s; (2) a walker who steps off a ledge falls; (3) a pilot at a hull's controls does not drift through the
hull; (4) an eye born in the air holds its place until S1.7's autopilot; (5) a released stick stops a walker in a rig
with no field and no ground. "The suit always holds the stick's speed" fails cases 1 and 2. "A still stick pushes
nothing" fails cases 4 and 5. The rule that passes all five:
- The suit FIRES when the stick asks up (the `Space` key), and when the walker is born or arrives off its floor.
- The suit STOPS when the walker lands: it touches its floor and the stick does not ask up.
- While the suit fires, it holds the stick's velocity: at a still stick it holds the walker still against the pull (it
  hovers); `W` asks 15 m/s; the boost asks 500 m/s.
- While the suit does not fire, the legs push where the floor holds the walker, and nothing pushes in the air.
- Case 3 stays as today: a realm that flies on its occupant's stick steps no walker (the seat's interim).
- Example: a player stands on the home planet's plain. `W` walks at 1.4 m/s; `Shift` runs at 6 m/s. The player walks
  off a 10 m step and falls for 1.43 s. In the air the player presses `Space`: the suit fires and holds. `W` flies at
  15 m/s. `Ctrl` lowers the player to the ground; the suit stops at the touch, and the legs walk again.

**Decision 2 — the suit's software holds the pull first (★ RULED BY PH28, 2026-12-13: the hold-first is the suit's
own, a part of its record's software, and it acts while the switch is on).** `push_toward` scales the whole want, the hold
included. At the start of a boost the want is about 25 000 m/s² against the rating's 50, so a suit that ramps on the
home planet sinks at about 9.2 m/s² while it ramps. The suit's software holds the pull first and spends the rest of its
rating toward the stick's velocity: the largest `s ≤ 1` with `|hold + s·want| ≤ rating`, where `hold = −other`. Where
the pull passes the rating, the push is the hold scaled to the rating. In a vacuum the rule is `push_toward`, bit for bit.
CORRECTED (2026-12-13, the text only; no gate changes): the 9.2 m/s² is the cruise's ramp (a want of 750 m/s²), and it
lasts about 0.3 s. The boost's want of 25 000 m/s² sinks at about 9.8 m/s². In a model of the step (0.02 s, 9.82 m/s²,
50 m/s²; not a gate), a walker that cruises from rest 100 m over the plain sinks 0.22 m, and a walker that boosts from
rest reaches the plain after about 5.0 s. With the hold-first both keep their height.

**Decision 3 — the legs are the walker's friction (★ RULED BY PH29, 2026-12-13: true only while the feet hold. Above
the legs' run speed the feet slide, and the floor step's Coulomb friction brakes the walker at the ground's grip, about
8.35 m/s² on the home planet; the legs give no push while they slide. The slide rule is the track's own, not a
published law; its tolerance is written before its run. A touch at 15 m/s stops in about 17 m, not 37.5 m).**
`legs_push` already reads the grip `μ·N` from the pull. The floor step's own Coulomb friction would brake the legs' push
a second time (8.3 m/s² on the home planet against the legs' 3 m/s²: no walker could walk). So the walker's floor step
gets its contact with no friction of its own; the legs' push is the friction, as `legs_push`'s own text says.

**Decision 4 — the window's stick (★ RULED BY PH30, 2026-12-13: (a), as built — the full stick at the start, `Shift`
the boost bit, the ladder a temporary test tool for a hull's pilot until a hull has its own controls).** The window starts at the normal ladder's tier 10, which is 10⁻⁵ of the
rating: on the legs `W` would ask 14 µm/s. The window now starts at the full stick (the warp ladder's tier 10, which is
1.0). The tier keys stay as a fraction of the stick for a pilot (a hull's fixture rating is 9 × 10¹² m/s²; a pilot lowers
the tier before the push). The geometric meaning of the stick on the server retires with the walker's speed law.
`Shift` is a new action bit (`vd_core::controls::BOOST_INDEX`): the legs' run and the suit's boost. The action bits'
tripwire test (D-41) then covers every bit except the stick's own (the pitch and the boost bits): a held key is a stick,
latest wins, and no world-changing action rides the lossy lane.

**What S1.6 builds.**
- `vd_core::occupant`: the body record (the legs `Actuator`, the eye's reach to the feet, the footprint's half width)
  and the two login records: `HUMAN_BODY` (3 m/s², 1.4 m/s, 6 m/s; the eye 1.8 m over the feet, the moving-eye gate's
  height; a half width of 0.3 m) and `EVA_SUIT` (50 m/s², 15 m/s, 500 m/s).
- The shard's config states the login suit (`StubConfig::login_suit`): the EVA suit in the shard binary; a rig states its
  own occupants' suit (a fact of each entity). Each shard gives the records at birth; S1.9 carries them across.
- The dot holds its walker state: the body, the suit (or none), whether the suit fires, the held boost.
- `stub::walker::step_walkers` replaces `walk_held_sticks`, in its slot after the inbound. For each walker that the
  shard simulates, that does not depart, whose crossing is not latched, in the shard's own frame:
  - the realm's facts as the driven children read them: the field, the told turn and the level (`Ambient`), no drag;
  - the floor: in a realm with an armed ground, the floor under the walker's footprint (the ground's highest point plus
    the eye's reach, with no clearance: `stand::floor_under`); where no ground is held there, the walker WAITS (it is not
    stepped, as a parked hull waits at its berth);
  - the push (decisions 1–3), put on the drive grid, then the one step of the driven children
    (`advance_driven_between`, with the contact rule of S1.4), so the walker's place and velocity are a fixed point of
    the record's grids;
  - its "up" is the reverse of the effective pull (the field, its level part and the centrifugal term) where that pull
    is not nought, and the look's facing is rebuilt on it (D-TERRAIN-4).
- The realm keeps the ground under its walkers (`Ground::keep`, with the standing book's patches).
- Retired: the walker's speed law (`walk`, the governed ceiling and the ramp on the walker); `move_speed_mps` stays as
  the bound of the ghost band and the area of interest's pad (registered).
- The client: the full stick by default and the `Shift` bit (decision 4).
- The law's fence gains `step_walkers` and `walker_step` before its run.

**The gates, with the tolerances, written before the run.** Each gate runs the walker's step at the tick (0.02 s). The
fixtures:
- "The home planet's floor": the home planet's field (its `G·M` word 398 512 734 331 776 m³/s²), its told turn
  (sidereal day 259 597 s) and its level; a round ground at the level's radius; the walker at the equator on its floor.
- "The vacuum": no field, no turn, no ground.
- The steps are counted from the first step that reads the stick (step 1). A speed is the walker's velocity in the
  realm's frame, along the ground where the gate says so.

1. **G-LEGS** (the home planet's floor, the login records, the suit not firing):
   - The full stick: the speed along the ground first reaches 1.4 m/s within 1 mm/s at step 24 (`⌈(1.4/3)/0.02⌉`),
     **±1 step**. From then to step 3 000 the along-ground velocity stays within **1 mm/s** of the stick's target, and
     the walker's radius stays within the contact's slop (1 mm) of its floor at every step.
   - The run (the boost bit): 6 m/s within 1 mm/s at step 100, **±1 step**.
   - A walker 100 m over its floor with no suit: the legs' push is **zero, exact**.
   - On a floor with a weak pull (1 m/s² down: the grip 0.85 m/s² is under the legs' 3 m/s²), the push never passes
     `μ·N` (**exact**, the push before the drive grid).
2. **G-SUIT** (the vacuum, the suit firing): the full stick reaches 15 m/s within 1 mm/s at step 15 **±1**; the boost
   reaches 500 m/s at step 500 **±1**; each then holds within **1 mm/s**. A released stick from 15 m/s stops the walker
   (under 1 mm/s) at step 1 + ⌈15/1⌉ = 16 after the release, **±1**.
   - A reading on the home planet (100 m over its floor, the suit firing, the full stick): the step at which the speed
     first reaches 15 m/s (derived: `15/√(50² − 9.81²)/0.02` → step 16), and the change of the walker's height over
     those steps (derived: no sink, within the record's grid). A reading, not a gate.
3. **The cases** (decision 1): a walker that walks off a 10 m step on the home planet's floor lands on the lower floor
   at step 72 **±2** (`√(2·10/9.81)/0.02` = 71.4), and its suit does not fire; a walker born 100 m over its floor holds
   its place within **1.7 mm** for 60 s (G-HOVER's tolerance: the drive grid's own); `Space` on the floor fires the
   suit and the walker leaves its floor in the next step; `Ctrl` in the air brings it down, and at the touch its suit
   stops; a walker over ground that is not held waits (**exact**: its place does not change).
4. **G-IDENTICAL** (HR4): one walker with the login records, the same injected field, turn, level and round ground, and
   one stick script (walk, run, stop, fire, fly, land) of 3 000 ticks, on a planet's shard and on a star system's
   shard: the walker's pose (place, velocity, facing) is **equal byte for byte** at every tick.
5. **The fence** with the new names: its control fails as before, the gate passes.

**The tests that change, each with its new number derived again from a known answer.** The walker's tests in `vd-sim`
(`tests/movement.rs`) move from the speed law to the law: the rig's suit pushes `move_speed / tick` (it reaches the rig's
speed in one step), so a step from rest covers half the kinematic step (the split step's drift reads the half kick:
`½·a·dt²`), and a stop covers the other half. The containment and crossing scenarios keep their walks; a crossing that
moves by one tick is reported with its cause.

**Owed the owner's word (B74), with the reason.** The process and cluster tests in `crates/bins/tests` fly the kinematic
walker or `walk_to` (`acceptance_flight`, `terrain_moving_eye`, `dev_control_nav`, `look_pixels`, `warp_pixels`,
`node_per_realm_walk`, `rlm_demand_login`, `dual_cluster_crossing_smoke`, `render_crossing_smoke`): S1.6 changes how the
walker moves, and S1.7 builds the autopilot that `walk_to` becomes. They are NOT RUN here.

**S1.6 RUN (2026-12-12). Every gate passes on its first run. No gate's tolerance changed after its run.** The gates are
in `crates/sim/src/stub/tests/walker.rs`; each prints its readings.
- **G-LEGS: PASSES.**
  - The walk: 1.4 m/s at step **24** (due 24 ± 1). After it the along-ground velocity holds within **1.617 × 10⁻⁸ m/s**
    of the stick's target to step 3 000 (the tolerance 1 mm/s). The radius stays within **5.519 × 10⁻⁴ m** of the floor
    (the tolerance: the contact's slop, 1 mm).
  - The run: 6 m/s at step **100** (due 100 ± 1); then within **1.236 × 10⁻⁷ m/s**; the radius within 5.902 × 10⁻⁵ m.
  - In the air with no suit the legs push **nought, exact**.
  - Under the weak pull the push never passes `μ·N`. The comparison allows the length's own rounding (`μ·N·(1 + 4ε)`):
    `push_toward` scales the push to the grip, and the length of the scaled vector can read one or two units in the last
    place over it. The gate also asks the grip to bind (the push over 0.8 `μ·N` at each step), and it does.
- **G-SUIT: PASSES.**
  - 15 m/s at step **15** (due 15 ± 1), then within **1.070 × 10⁻⁸ m/s**; the boost: 500 m/s at step **500** (due
    500 ± 1), then within **1.074 × 10⁻⁸ m/s**.
  - The release from 15 m/s: the walker stops (under 1 mm/s) at step **15** after the release (due 16 ± 1). The plan's
    `1 + ⌈15/1⌉` counted one step too many: the first step after the release already spends a whole 1 m/s.
  - The reading on the home planet, 100 m up: 15 m/s at step **16** (derived 16); the height changed **+5.57 × 10⁻⁷ m**
    over those steps (no sink: decision 2 holds the pull first).
- **The cases: PASS.**
  - Off a 10 m step: the walker left its floor at step 202 and landed at step 273, **a fall of 72 steps** (due 72 ± 2).
    Its suit did not fire.
  - Born 100 m up: the walker held its place within **6.333 × 10⁻⁸ m** for 60 s (the tolerance 1.7 mm).
  - `Space` on the floor fires the suit, and the walker leaves its floor in the next step.
  - `Ctrl` from 5 m up: the walker touched its floor at step 23, and its suit stopped.
  - Over ground that is not held the walker waits: its place does not change (**exact**).
- **G-IDENTICAL: PASSES, bit for bit.** One walker with the EVA suit, the same field, told turn, level and round ground,
  and one stick script of 3 000 ticks (walk, run with the boost, stop, `Space`, fly, `Ctrl`, strafe) on a planet's shard
  and on a star system's shard. At every tick the place's cell, its offset's bits, the velocity's bits, the facing's bits
  and the suit's state are equal.
- **The fence: PASSES** with the two new names (`step_walkers`, `walker_step`); its planted control fails as required.
  `crate_isolation` 7 passed.
- **Corrected after the run (the text above, not a rule):** "whose crossing is not latched" is wrong. The old walk stepped
  a walker whose crossing was latched, and S1.6 keeps that: a walker in flight between two realms keeps moving in the
  realm that still owns it. The build follows the old code; this line of the plan did not.
- **The changed tests (`tests/movement.rs`).** Their numbers are derived again as the plan states: one step from rest is
  half the kinematic step (0.05 m), a held stick reads 2.5 steps after three ticks and 3.0 steps after the stop, and
  dilation compares the steady step (at a time factor of 0.5 the rig's suit needs two ticks to reach its speed). ★ ONE
  TOLERANCE WAS SET AT THE RUN: the old tests compared places within 10⁻¹² m. The new places read 0.25 µm off at 5 cm
  (MEASURED), because the walker's place is now a point of the record's 1 µm grid, read back through the rig's system
  tier. The tests now compare within one step of that grid (`PLACE_GRID_M`, 1 µm). These are not §3.24's gates; the
  owner sees the change here.
- **Retired with the speed law:** three tests of the governed ceiling and of the throttle's ramp (the code they tested is
  gone). One test was renamed (`a_walker_moves_by_the_same_bits_with_and_without_a_forest`). One test was added: the boost
  bit stays on the walker until a newer input.
- **FOUND BY THE RUN, REGISTERED: the walker walks the tangent plane on a curved floor.** In G-LEGS the walker's radius
  rises with the square of its walk, up to 0.55 mm over 84 m. The cause, measured with a print (removed): the walker walks
  south from the X axis. The sphere asks its x coordinate to fall 0.06–0.37 µm a step, which is under the record's 1 µm
  place grid, so x never changes and the walker walks a straight line. The floor step puts it back only when it is under
  its floor. The law: after `s` metres the bend is `s·v·dt/R` a step; while that is under half a grid step the radius
  rises `s²/2R` (1 mm at about 113 m at any speed). At 6 m/s the place starts to bend after about 26 m, while the rise is
  still 0.055 mm (G-LEGS's run read 0.059 mm).
  - **A READING ADDED AFTER THE RUN (not a gate):** `reading_the_walker_on_a_curved_floor_past_the_record_grids_bend`
    walks past 113 m. At 1.4 m/s over 279.7 m the radius stays between −5.0 × 10⁻⁷ m and **+1.000 mm** off its floor,
    and the walker is over the slop for **1 step**; at 0.35 m/s over 175.0 m it is over the slop for **2 steps**. After
    the pace is reached the speed stays within 1.6 × 10⁻⁸ m/s, through the hop too. So the hop is about 1 mm, once in
    about 113 m, and the speed does not change.
  - **What this means for G-LEGS:** its radius clause ("within the slop at every step to step 3 000") passes because
    3 000 steps walk 84 m. A walk past about 113 m is over the slop for a step. The gate is not changed.
  - The cure needs the owner's word: a contact that holds the walker on its floor within the slop, or step 3's engine.
- **★ FOUND BY A READING AFTER THE RUN: A DEFECT OF S1.6 — THE WALKER CANNOT WALK DOWNHILL.** No gate walks a slope
  (every fixture is flat or one ledge). The reading `reading_the_walker_on_a_slope_down_and_up` (not a gate; 500 steps
  with the full stick, then the release) measured:

  | Grade | Pace | Steps that start on the floor | Speed at the end | Stop after the release |
  |---|---|---|---|---|
  | 10 % down | 1.4 and 6 m/s | 9 of 500 | 0.54 m/s | never |
  | 30 % down | 1.4 and 6 m/s | 3 of 500 | 0.18 m/s | never |
  | 30 % up | 1.4 / 6 m/s | 500 of 500 | 1.4 / 6.0 m/s | 24 / 100 steps |

  - **The cause (measured, then read in the code).** The floor step (`law::step_with_contact`) holds a body on the floor
    under the place where its step STARTS, and a body is on its floor within the 1 mm slop. Downhill the walker lands on
    the floor of the place it left; at its next place it stands `v·dt·grade` over the floor. Past 1 mm it is in the air,
    so the legs give no push, and nothing brakes it. The speed settles where `v·dt·grade` = 1 mm: 0.54 m/s at 10 %,
    0.18 m/s at 30 %, the walk and the run alike. On the home planet's hills a player who walks down a slope steeper than
    about 3.6 % at the walk (or 0.8 % at the run) glides at that speed and cannot stop or turn until the ground levels.
  - **Uphill is correct by this reading** (the contact lifts the walker; registered item 10: it costs nothing).
  - **The cure needs its own plan and the owner's word; it blocks the window session, not the commit.** Its true form
    is a contact along the ground's own slope: a body on the ground moves along it and leaves it only where the ground
    falls away faster than the field can turn its path. That changes the floor step that the hulls share (S1.4, S1.5),
    so S1.5's gates run again, and the legs' rating meets the slope's pull (at 30 % the field's pull along the slope is
    2.8 m/s² against the legs' 3 m/s²).
- **Checked by reading (the review's question): can a walker wait in the game?** The shard's ground
  (`crates/bins/src/ground.rs`) reads the finest tile it holds and falls back to the artifact's 8 km rows, which cover the
  whole planet. So once the realm's ground is armed a walker never waits; only a rig whose ground holds nothing under it
  waits. Before the ground is armed the realm has no ground: a walker born there hovers in its suit.
- **REGISTERED for the window session: the floor under an awake walker changes when a finer tile lands.** The realm
  keeps the tiles under each walker, and the shard reads or solves them; until they land the walker stands on the
  coarser ground. When a finer tile lands, a higher floor puts an awake walker on it at once (S1.5's registered item 6:
  only a body at rest rides the ramp), and a lower floor lets it fall. Between the 8 km rows and the 128 m ground the
  difference can be large (B84: a node's mean up to 1 233 m off its row). Example: a player lands on the 8 km ground
  near the spawn while the 128 m tile under it solves; when the tile lands the player is lifted or drops by that tile's
  difference.
- **The runs, on the final code** (after fmt and clippy): `vd-sim` 718 passed, 0 failed, 4 ignored (the gates, the
  tangent reading and every older test; the slope reading came after this run, and it passes alone with the walker's
  other tests, 7; fmt and clippy are clean after it, so `vd-sim` holds 719 tests); `vd-core` 407; `vd-node` 211 + 5; `vd-harness` 98; `vd-client-harness`'s stick ladder
  (`input_map`) 9; `vd-bins`'s `one_law_field` 9 passed, 2 ignored; `vd-tests`: `arrival_race` 6, `crossing_e2e` 7,
  `crossing_nesting` 2, `crossing_same_node` 3, `hull_crossing_e2e` 1, `p0` 3, `p1` 6, `p2` 8, `p3_transient` 13,
  `realm_lifecycle` 12, `ship_flight` 1, `three_shard` 1 + 1, `crate_isolation` 7 — the same counts as the baseline
  (§7) and the fence's new test; `frame_conversion_e2e` 15 passed and its 2 REGISTERED reds (§7's baseline, at the same
  lines), its 2 slow tests skipped as at the baseline.
- Clippy (`-D warnings`) is clean on `vd-core`, `vd-sim`, `vd-tests` and `vd-harness` (all targets), `vd-bins`
  (libraries, binaries, tests) and `vd-client-render`. It found one defect of S1.6 (`u32::MAX & !bits` in the tripwire,
  cured). Found beside it, older than step 1: `vd-client-render`'s tests fail clippy in `try_trees.rs` (`int_plus_one`,
  `assertions_on_constants`; the file last changed in `1c1665f5`); those two lints were allowed for that one run.
  Fmt is clean. The window's two start literals sit in the app's setup, which no unit test reaches; the window session
  checks them.
- The privacy scan finds no private path and no address in the changed lines.
- NOT RUN (the owner's word owed, B74): HR5's coverage of S1.6's lines, the cluster, flight and render gates.

### 3.25 The cure of S1.6's downhill defect: the walker on a slope (a plan, 2026-12-12, the owner's word "Ok, go"; written before any build)

This part is a document only. It changes no code and adds no test. Nothing new crosses a realm boundary: the ground, the
field and the walker are the realm's own, so there is no SL6 ask. The owner's word is owed on the three questions of
item 7, one at a time.

**1. The defect has two causes.**

- **The floor step** (§3.24): the floor step holds a body on the floor under the place where its step STARTS, within the
  1 mm slop. On a smooth slope the walker moves level and leaves its floor.
- **★ The shard's ground is a staircase (read in the code for this plan).** `ShardGround::radius_m`
  (`crates/bins/src/ground.rs`) answers one height for each rung-0 cell, about 1 m of arc (a face edge holds N cells, and
  the radius is 2N/π). The client's own text on `drawn_field_m` calls this read a staircase. B329 gave the client's plants
  and rocks a cure: `drawn_between_m` blends the four cells round a point, as the mesh draws them. The shard did not get
  that cure. `stand::floor_under` takes the highest of 15 samples under the footprint. So on the game's ground a 10 %
  slope is a flight of 0.1 m steps, one in each metre.
- **What the slope reading did not see.** The reading walked a smooth fixture (`Slope`), and the game does not have that
  ground. A contact along the slope on today's staircase reads a level floor inside each cell and a wall at each cell's
  edge. So the cure must first give the shard a smooth ground read. Then the contact can follow that ground.
- **Derived for today's game** (the build's step 0 reads it, item 4):
  - Down 10 % at the walk, the walker walks level on each cell. It falls 0.10 m off the cell's edge (0.143 s, 7 steps in
    the air) once in each 36 steps. Down 30 % it falls 0.30 m (12 steps) once in each 36 steps. At the run a cell passes
    in about 8 steps, so the walker is in the air for most of its run.
  - Up 10 %, the floor step lifts the walker 0.10 m in one step at each cell's edge. The eye jumps.
  - Into a wall, the floor step lifts the walker up the whole wall in one step. Example: a player walks into a 10 m cliff
    on the home planet and stands on its top one step later.

**2. The cure has four parts.**

**A. The floor between the cells** (it lasts: step 3's collider must stand on the same surface, SL10).

- **The read: a smooth curve over the cells.** The floor at a point is the Catmull–Rom curve over the 4 × 4 cells round
  the point (their centres' heights). This is the form the fine level itself uses one level up: `fine/read.rs:775`
  (`catmull_rom_16`) carries a 16 m or 128 m tile to each 1 m cell on that curve. The read lives in the leaf crate
  `vd-seed`, beside the face bend. `vd-core` re-exports the bend (`vd_core::grid::bend`, a glob), so the sim's fixtures
  reach the read with no new crate edge. The leaf's float fence (`crates/seed/clippy.toml`) allows its operations (add,
  multiply, floor, clamp).
- **Why not B329's bilinear blend** (`drawn_between_m`, the client's plants and rocks): a bilinear blend runs straight
  from cell to cell, so it puts a crease at each cell line. The crease is the curve's change of slope over one cell. On a
  crest of 10 m radius it is 10 % at each metre. Part B's follow rule (B3) leaves the floor at a convex crease where
  `v·Δgrade > ½·g·dt`: 7.0 % at the walk, 1.6 % at the run. So at the run the walker flies about 6 steps of each 8 over
  that crest (`2·v·Δgrade/g` = 0.12 s at each crease), and the smooth law keeps it on the ground (`v²/ρ` = 3.6 m/s²,
  under g). The Catmull–Rom read has no crease (its slope is continuous), and it gives a quadratic exactly, so a crest read
  through the cells keeps its own curvature.
- **The footprint adds no crest.** F takes the highest of 15 samples. Where the highest sample changes, the new one rises
  faster, so the slope of F increases there: a valley crease, never a crest. A valley crease only puts the body back onto
  its floor.
- The shard's `ShardGround::radius_m` calls the read with its own cell read (the 16 m tile, the 128 m tile, the 8 km
  rows, each cell on its own). `ShardGround::patches` names the patches of the 16 cells, so the realm keeps every tile
  that its floor reads.
- The client does not change. Its plants and rocks keep B329's blend, and the client never computes a floor (no
  prediction). Part A edits `crates/seed` (one new function) and `crates/bins`; no byte of the world changes.
- What moves: every reader of the shard's ground.
  - A walker's floor.
  - A parked hull's stand (`floor_of`): the hull stands on the curve's highest point under its footprint, not on the
    highest cell. The change is at most about half a cell's rise: 5 cm at 10 %, 15 cm at 30 %, 0.45 m at 42°. At the
    shard's next start the stand's first statement puts each parked hull on its new floor at once (`stand.rs`, `settle`):
    the change is under the 1 m clearance on every slope under 63°. A drop over the clearance would let the hull fall.
  - The sim's tests read their own fixture grounds, so part A changes none of them.
  - Registered item 16 (the floor changes when a finer tile lands) and S1.5's ramp stay as they are.
- The cost: 16 cell reads for each ground read, and a floor read is 15 ground reads. A memo of the cells that one step
  reads holds about 25 cells for a walker; the build measures it (item 5's readings).
- The residual: the client draws a mesh (surface nets) that runs straight between the cells, not the curve. The curve
  stands off that chord by about `κ·(0.5 m)²/2`: 1.25 cm on a crest of 10 m radius, 0.1 mm on a plain (κ ≈ 10⁻³ /m). The
  window session measures the eye's height over the drawn ground on a slope.

**B. The contact along the ground** (interim: from step 3 the engine takes every contact).

- **B1. One floor function.** `F(p)` is today's floor (`floor_under` for a walker, `floor_of` for a hull): the highest
  ground under the footprint plus the support. The touch test (`|p| ≤ F(p) + 1 mm`), the normal and the put-back all read
  F. The seven places that test the radial floor today (`law.rs:187` and `:201`; `drive.rs:339`, `:342` and `:913`;
  `walker.rs:137`; `stand.rs:258`) call one function.
- **B2. The normal is the floor's own.** `n ∝ p̂ − ∇F`, with `∇F` from forward differences of F along two directions
  across the radial, over one fine cell (2⁻¹⁰ m). This costs two more floor reads. On a round fixture floor the
  differences are nought, so `n` is the radial exactly, bit for bit. In the game the differences carry the read's
  rounding over 2⁻¹⁰ m: a grade noise of about 2 × 10⁻⁵, which Byerlee's grip holds. Example: hull 15 at rest on the home
  planet's plain feels a contact within 2 × 10⁻⁵ rad of today's.
- **B3. The step reads its floor at its end place too** (one more floor read; the drive's `Place` carries the floor
  function, not one radius).
  - A body that ends under its floor goes back onto it along the end place's normal (the gap along the normal), and it
    loses its velocity into the floor along that normal. On a round floor this is today's radial put-back. On steep
    ground it is a wall, so the body goes back sideways. Example: a player who walks into a 10 m cliff stops near its
    foot.
  - **★ THE FOLLOW RULE.** A body that touches its floor at the step's start, that the whole acceleration of its step
    presses into the floor (`−a·n > 0`, with `a` the push, the field, the turning terms and the drag: the floor step's own
    `pressing` today), and that ends over its floor by no more than a free fall over the step (`½·(−a·p̂)·dt²`, 1.96 mm
    on the home planet at 0.02 s) goes onto its floor along the end place's normal. A body that ends higher leaves its
    floor. The follow moves the place only; it never changes the velocity. Example: a hull whose engines lift it at a net
    0.1 m/s² is not pressed, so the rule never holds it down; it leaves its floor at its first step.
  - **The law behind it.** A body on a convex crest of curvature κ stays on it while `v²·κ ≤ g·cos θ` (the field's part
    into the ground), and leaves it where `v²·κ > g·cos θ`. Over one step the crest falls `½·κ·(v·dt)²` under the body's
    path, and a free fall drops `½·g·dt²`. So the rule is that law, step by step. Example: a player who runs at 6 m/s
    over a crest of 3 m radius leaves the ground (12 m/s², over g); at the walk the player stays on it (0.65 m/s²).
  - The follow rule also cures registered item 12 (the tangent plane): a walker on the round plain stays within the
    record's 1 µm grid of its floor.
- **Why not less (each refuted with numbers):**
  - Wait for step 3's engine: that is weeks of work, and the window session waits.
  - Keep the radial normal and add the follow rule: the walker still moves level. The floor falls `v·dt·grade` under it
    in each step, and a free fall drops only `½·g·dt²` in a step. So the walker leaves where `v·grade > ½·g·dt`
    (0.098 m/s): at 10 % above 0.98 m/s, at 30 % above 0.33 m/s. It still glides at the walk.
  - The start place's plane only (no read at the end place): it cures a straight slope with one floor read less. It
    leaves item 12 and the crest to the 1 mm slop, and it lets a body stand inside a wall's footprint for one step. It is
    the fallback if part B's cost reading is too high.

**C. The legs on a slope** (it lasts: the walker's push law; from step 3 the engine gives the contact, and the legs still
push). ★ THE OWNER'S FIRST QUESTION.

- **What part B brings.** With the normal along the slope, the field pulls the walker along the slope (`g·sin θ`). Today
  `legs_push` spends one rating (3 m/s²) on the hold and on the pace together, and the floor step gives the walker no
  friction (decision 3). So:
  - The walker cannot stand on a slope steeper than asin(3/9.82) = 17.8° (32 %); it slides down. The 16 m ground holds
    soil to tan 35° (70 %, B97), so the slopes from 32 % to 70 % are ground that a walker cannot stand on.
  - Down 30 %, the walker stops from the walk in 7.9 s (393 steps) and from the run in 33.7 s.
- **RECOMMENDED: THE LEGS HOLD THE SLOPE'S PULL FIRST, WITHIN THE GRIP, AND THEIR RATING IS THE CHANGE OF SPEED ALONG THE
  GROUND.** This is the suit's form (decision 2):
  - the push is the hold (the other accelerations along the ground, reversed) plus the stick's change of speed, which is
    at most the rating (3 m/s²);
  - the whole push stays within the grip `μ·N` (Byerlee's 0.85);
  - the stick's pace is a speed along the ground: the stick's level direction is laid onto the ground's plane, and its
    length is kept.
- **The results (derived):**
  - The walker stands on every slope to atan 0.85 = 40.4° (85 %). Past it, it slides as a block of rock does.
  - It reaches the pace in 24 / 100 steps and stops in 24 / 100 steps, up and down, on every slope to 26.9° (51 %). There
    the grip covers the hold and the rating (`μ·g·cos θ ≥ g·sin θ + 3`).
  - On a steeper slope the grip limits the start up the slope and the stop down it. On 70 % (35°) the change of speed is
    1.21 m/s², so 59 / 249 steps. The start down the slope and the stop up it stay at 24 / 100 steps.
  - On the flat it is today's walk, with the same steps (G-LEGS).
- **Registered with it:**
  - The climb costs no power. The rating is a change of speed, so a walker of 80 kg runs up 30 % at 6 m/s (1.35 kW).
    The legs' power is a fact of the body, for the characters' track (B146). Registered item 10 takes this form.
  - The grip is Byerlee's rock law on every ground until the ground's substances state their own (soil, ice, mud).

**D. The hulls share it** (interim until step 3; B143: one floor step for every occupant).

- A hull's floor is `floor_of` (with its clearance). Its normal and its end place come from part B. Its friction stays
  Byerlee's, in the floor step.
- **What changes:**
  - A hull rests on a slope while Byerlee's grip holds it (to 40.4°), and it slides past that. Today it rests on any
    slope, because the field presses straight into its radial floor.
  - The rest test (`held_by`) reads the slope's normal: it is Coulomb's test on the slope.
  - A hull that lands on a slope keeps its speed along the slope, and it slides until the friction stops it. Example:
    S1.5's hull let go 200 m over a 10 % slope touches at 62.7 m/s and slides 2.7 m. The impulse form of Coulomb's law
    stops it at the touch; step 3's engine brings that form (registered).
  - A hull parked on ground steeper than 40.4° slides at its realm's next start. Which hulls stand on such ground is a
    reading of the stored world, for the window session (this slot holds no realm store).

**3. What lasts and what is interim.** Part A lasts (step 3's collider stands on the same surface). Part C lasts (the
walker's push law). Parts B and D are interim: from step 3 the engine takes every contact, with its normals from the
collider, Coulomb's impulse form and tipping.

**4. The order of the build (after the owner's word).**

0. **A reading on today's code (no change).** A fixture `Cells`: one height for each rung-0 cell on a straight 10 % and
   30 % ramp, read as the shard reads it (the cell's height at every point in the cell). The derived result is item 1's:
   the falls down the ramp and the one-step lifts up it. The reading prints the steps in the air, each fall and each
   lift.
1. Part A: the read in the leaf; the shard calls it.
2. Part B: the one floor function, the normal, the end read, the put-back along the normal and the follow rule. The fence
   gets the new names before its run.
3. Part C: the legs' rule.
4. Part D: nothing more to build (the hulls take part B through `place_of`).
5. The gates (item 5), the readings, then the records: PH20 on the owner's rulings, D-PHYS-1 and this section's run.

**5. The gates, each tolerance written now (PH-Q14).**

The fixtures:
- `Slope`: the smooth ramp of §3.24's reading;
- `Cells`: the per-cell ramp, read through part A's read, as the shard will read it;
- `Round`: the plain;
- `Crest`: a level plain that rounds over into a 60 % slope down (31°) along a circle arc of radius ρ, read as cells
  through part A's read; ρ = 10 m (an arc of 5.4 m) and ρ = 3 m (1.6 m). A crest under about 3 m is finer than the 1 m
  cells can hold;
- S1.6's 10 m ledge, and a 10 m wall: cells from a smooth rise of 10 m over 4 m (`3t² − 2t³`; its steepest part 75°).
  The read rings over a sudden riser (a 0.74 m ditch at the foot of a 10 m step between two cells), so the wall rises
  over several cells, as the game's ground does.

The home planet's field and told turn apply (g ≈ 9.82 m/s² at the level; each gate computes its g from the charter's
`G·M`, as the slope reading does).

- **G-SLOPE 1, on the ground.** On `Slope` and `Cells`, 10 % and 30 %, down, up and along the contour, at the walk and the
  run: 500 steps with the stick, then 500 steps after the release. **Every step starts on the floor, and the radius stays
  within 1 µm of the floor** (the record's place grid: a put-back lands within √3/2 µm). This is derived, not hoped: on a
  straight ramp the floor's plane is the path, and the follow rule puts the body back at each step. Along the contour the
  radius changes less than 1 mm over the 500 steps.
- **G-SLOPE 2, the pace and the stop.** The same runs. The speed along the ground reaches the pace (1.4 / 6 m/s) at step
  24 / 100, within one step, and holds within 1 mm/s (G-LEGS's tolerance). After the release it falls under 1 mm/s at
  step 24 / 100, within one step. On a 70 % `Slope`: up, the pace at step 59 / 249; down, the stop at step 59 / 249; the
  start down and the stop up at step 24 / 100; each within one step.
- **G-SLOPE 3, the still stick.** On 30 %, 50 % and 70 % slopes, a walker with a still stick stands: its place moves less
  than 1 µm over 1 000 steps. On 100 % (45°, past the grip) it slides down at `g·(sin θ − μ·cos θ)` = 1.042 m/s², within
  0.1 % over 50 steps.
- **G-SLOPE 4, the crest.** The law: a body leaves where `v²·κ > g·cos θ`. With ρ = 10 m, every step starts on the
  floor at the walk and at the run (`v²/ρ` = 0.20 and 3.6 m/s², under `g·cos θ` ≥ 8.4 m/s²). With ρ = 3 m, every step
  starts on the floor at the walk (0.65 m/s²). At the run (12 m/s², over g) the walker leaves its floor within one step
  of the first place where F's curvature passes `g·cos θ/v²` (the test reads that curvature off F by differences, so the
  known answer reads the floor as the shard reads it). It lands within two steps of the step that the closed-form flight
  gives: a projectile from that place against F, solved by bisection in the test.
- **G-SLOPE 5, the ledge and the wall.** S1.6's 10 m ledge: the fall takes 72 steps, as before, within one step. At the
  10 m wall, 500 steps with a full stick into it, at the walk and at the run, the walker does not climb it. Its radius
  never rises over the floor before the wall by more than `h₄₀ + v²/(2g)` + 5 cm: `h₄₀` is the height where the face
  passes the grip's 40.4° (0.10 m), `v²/(2g)` is the most its speed can carry it higher, and the put-back along the face's
  normal leaves it at most `v·dt·s/(1 + s²)` up the face (0.7 cm at the walk, 3.0 cm at the run, at the steepest
  `s` = 3.75). Derived: 0.25 m at the walk, 2.0 m at the run, against today's lift of the whole 10 m in one step.
  - ★ CORRECTED BEFORE ITS RUN (2026-12-13, at the build, by a model of the walker on the wall; no gate ran). The bound
    above forgets the legs: past 40.4° part C's legs still push up the face with the whole grip, so the walker slows at
    `g·(sin θ − μ·cos θ)`, not at `g`. The energy bound is `½v² = ∫ g·(1 − μ·cot θ) dh` from `h₄₀` (the legs' most work,
    no loss at the put-back): 0.42 m at the walk and 2.96 m at the run. A model of the step (the put-back's loss
    included) reaches 0.419 m and 2.43 m. **The gate's bound: 0.47 m at the walk, 3.0 m at the run** (the energy bound
    plus the plan's 5 cm), against today's 10 m.
- ★ **THE BUILD'S READING OF THE GATES, WRITTEN BEFORE ANY RUN (2026-12-13; no tolerance changes):**
  - The due steps and the slide come from the field at the walker's place, as the rule above says. The home planet's
    field with its turn gives 9.894 m/s² at the level, not 9.82. So on 70 % the change up the slope is 1.216 m/s²: the
    pace up and the stop down at step **58 / 247** (the plan's 59 / 249 read g as 9.82). On 100 % the slide is
    **1.049 m/s²** (the plan's 1.042 read g as 9.82). Each within one step and 0.1 %, as written.
  - "The pace" in G-SLOPE 2: the walker's velocity within 1 mm/s of the stick's pace laid on the floor's plane (the
    legs' own target: the stick's level direction on the plane, its length kept). "The stop": its speed under 1 mm/s.
  - G-SLOPE 3's still stick and G-SLOPE 1 run on `Slope` and on `Cells` (part A's read).
  - G-SLOPE 4's curvature is F's second difference over ±5 cm along the walker's level direction of motion; θ is F's
    slope there; g is the field with the turn at the place. The landing step is the first step after the take-off that
    starts on the floor; the closed form's step is `⌈t/dt⌉` after the take-off's step.
  - G-SLOPE 7, the hull: its height over its floor is over nought after its first step and grows at every step (the
    follow rule never puts it back). For its first 6 steps it stays within the slop, where the start's friction presses
    nothing: the semi-implicit step lifts it `a·dt²·k(k+1)/2` in k steps, 0.84 mm at step 6 and 1.12 mm at step 7
    (corrected before the run: a first note read `½·a·t²` and said 7 steps). The walker's suit lifts it 3 mm in its first step, past the slop.
  - G-REST-SLOPE on 50 %: as on the flat (G-REST item 1), the hull rests at the end of its N-th passing step in a row
    (N = 50) on its floor within the slop; the steps of its slide before its first passing step are a reading.
- **G-SLOPE 6, the plain (the cure of item 12).** On `Round`: 10 000 steps at 1.4 m/s (280 m) and 25 000 steps at
  0.35 m/s. Every step starts on the floor, and the radius stays within 1 µm of the floor. Today the peak is 1.000 mm,
  with 1 and 2 steps over the slop.
- **G-SLOPE 7, the lift-off.** A hull on its floor whose engines push it up at a net 0.1 m/s², and a walker whose suit
  fires at a small up stick (0.01), leave the floor at their first step and never touch it again in 500 steps (derived:
  neither is pressed, so the follow rule never applies).
- **G-REST-SLOPE (new).** A hull let go 1 cm over a 50 % `Slope` rests 1 s after it touches, as on the flat. On 100 % it
  never rests, and it slides at 1.042 m/s², within 0.1 %.
- **Again, with their tolerances unchanged:** G-REST and G-SCALE (§3.12, §3.13), G-LEGS, G-SUIT and the cases (§3.14,
  §3.24), the fence, the core law's contact tests (`law.rs:689`–`807`) and the drive's contact tests (`drive.rs:1415`–
  `2997`, `grid.rs:77`). These build `Contact { floor_m }` today, so their code changes with the contact's form.
  Derived: on a round floor the normal is the radial exactly, and the end place's floor is the same radius. So a body at
  rest and a straight fall keep their bits. A body that slides or walks on a round floor can change its last bits (the
  follow rule, the legs' new rule), but its steps do not change.
- **G-IDENTICAL:** S1.6's script, plus 1 000 steps on `Cells` at 30 % (down, up, along the contour, still), bit for bit
  on a planet's shard and on a star system's shard.
- **Part A's gate:** a test of the leaf's read on cells from a linear ramp and from a parabola gives the ramp and the
  parabola within 10⁻⁷ m (sixteen rounded products at the planet's radius; the curve gives a quadratic exactly). Across a
  cell's edge the read and its slope are continuous: two points 2⁻²⁰ of a cell apart differ in height by no more than
  the slope times their distance plus 10⁻⁷ m, and the slopes on the two sides of the edge (by differences over 2⁻¹⁰ m)
  differ by under 10⁻⁴. The client's tests do not change (the client does not change).
- **Readings, not gates:**
  - the cost of one walker's step in a release build, today's against the cure's (up to six floor reads in a step against
    one; each floor read is 15 ground reads; each ground read in the shard is 16 cell reads after part A, through a memo
    of the step's cells);
  - the same cost for G-SCALE's seven pushed hulls;
  - the eye's height over the ground under the walker's centre on a slope (the box's footprint puts the eye
    `0.3 m × grade` higher: 9 cm at 30 %).
  - If the cost is too high, a memo of the cells that one step reads comes first, then the fallback of part B.
- **Registered, for the build to check:** a fixture with a true step (the stand's and the rest's patch grounds) reads a
  wall in F's differences where the footprint's last sample on the upper side stands within 2⁻¹⁰ m of the step. No gate
  stands a body at rest there; the build checks this. The walker of the ledge's case passes that place in one step, and
  the follow rule then lets it fall (its floor falls 10 m). The game's ground after part A has no true step.

**6. What a player and the owner see change** (in the window session after the cure):

- A player walks down and up slopes at the pace, stands still on a slope to 40°, and slides on steeper rock.
- The eye no longer jumps 10 cm at each metre of a slope (part A).
- A wall stops the player near its foot (a run carries the player a little way up). Today the floor step lifts the
  player onto it in one step.
- A hull on steep ground slides.
- Example: a player walks down a 20 % side of the spaceport valley at 1.4 m/s, stops on the slope when the stick is
  released, and walks back up at the same pace.

**7. The owner's questions, one at a time, each with a recommendation.**

1. **The legs on a slope (part C).** The legs hold the slope's pull first, within the grip, and their rating is the
   change of speed along the ground. RECOMMENDED. The other way is today's rule: no standing past 32 %, and a 7.9 s stop
   down 30 %.
   - ★ ANSWERED (2026-12-13, the owner: "Agree, but can we do that depends on the type of the ground? So when it's wet
     mud it should be different, etc"): the rule is agreed; the owner asks for the grip by the ground's kind
     (question 1a).
1a. **The grip by the ground's kind** (the owner's ask with question 1). The grip is a fact of the ground under the foot
   and of the foot's sole: rock, soil, sand, snow, ice, and their water (dry, wet, mud). On rock the grip grows with the
   weight (`μ·N`). In mud the mud itself shears under the sole, and the grip is the mud's own strength over the sole's
   area. Every occupant reads the same grip (B143): a hull that lands in a wet hollow also slides farther than on rock.
   It amends B144 item 2 (Byerlee's 0.85 on every ground). What it needs:
   - The shard knows the ground's kind at the foot. The rock at a point (`structure::outcrop::rock_at`) and the soil
     (`vd_terrain::soil`) are on both hosts today. The wet hollows (`vd_client::wet`, B221) and the snow (the client's
     snow line and gully deposit, B277–B283) are the client's look only. They move into the shared terrain crate (one
     function, both hosts; SL10, B233), so the walker slips where the player sees mud. No new data crosses: the shard
     holds the 16 m ground, the climate record's seasons and the season's angle. The wet law reads 1 km round its cell,
     so the shard holds the tiles round the walker's tile too (to be measured at the slice).
   - Each kind's grip comes from published measurements, read at source first (no number from memory; T9, B38).
   - The sole's grip is a fact of the body record (B145), as the legs' rating is.
   - The weather's live water (rain on the ground, lying snow) waits for the weather step; the season's wetness first.
   - Registered: a new case for the rest rule. A hull rests on a slope, and its ground's grip falls when the wet season
     comes. Facts do not wake a resting body (PH18).
   - A correction: the soil's own grip is its friction angle (the 16 m ground holds soil to 35°, B97). With it, a walker
     only just stands on the steepest soil and cannot start or stop there. The reading "a walker stands on every soil
     slope" holds only for the cure's Byerlee grip.
   RECOMMENDED: the cure carries the grip as the ground's fact (one function of the ground gives the grip at the foot
   with the floor; Byerlee's 0.85 on every ground now; each fixture states its own 0.85, so the gates' tolerances
   stand). The grip by the ground's kind is its own slice after the first window session: the sources first, the wet
   law and the snow on both hosts, the grip by kind, its gates and the owner's look.
   - ★ ANSWERED (2026-12-13, the owner: "Proceed with the cure"): the build starts. The word is taken as the
     recommendations of questions 1a, 2 and 3 (the grip the ground's fact, 0.85 on every ground now; parts A and B; part
     D); the grip by the ground's kind after the first window session.
2. **The cure's extent (parts A and B).** The floor between the cells (a smooth curve over the cells, the fine level's
   own form), and the contact along it with the end read and the follow rule. RECOMMENDED. The fallback is the start
   place's plane only. Part A edits the shared leaf crate `vd-seed` (one new function, no byte of the world moves) and
   `vd-bins` from this physics worktree (PH7).
3. **The hulls (part D).** One floor step for every occupant: a hull slides past 40.4°, and a hull that lands on a slope
   slides until the friction stops it (2.7 m in the example), until step 3. RECOMMENDED.

**8. ★ THE BUILD AND ITS RUN (2026-12-13, the owner's word "Proceed with the cure").** No commit until the owner asks.

What is built:
- **Part A** (`vd_seed::bend`): `cell_stencil` (the 4 × 4 cell centres round a direction and the place between the
  middle cells), `catmull_rom` (the curve, rows first, the middle cell's height taken out first so that the sums stay
  small at the planet's radius) and `between_cells` (the read: `None` where any cell is not held). The shard's ground
  (`vd_bins::ground::ShardGround::radius_m`) reads its ground through it, each cell its finest ground held; its patches
  are the sixteen cells' patches. The client does not change.
- **Part B** (`vd_core::law`): the floor as a function of the place (`ContactFloor`, `FloorAt`; `SphereFloor` for a
  round floor), the one touch test (`touches_floor`), the floor's own normal by its differences over 2⁻¹⁰ m
  (`contact_with`, `contact_at`; a missing read counts as level), and the step's end read with the put-back along the
  end place's normal and the follow rule (`step_with_contact` takes `OnFloor`). The realm's floor under a body is
  `stand::BodyFloor` (the highest ground under the footprint, the body's reach below its centre, its clearance and the
  ground's grip). The driven children's `Place` holds that floor.
- **Part C** (`law::legs_push`): the legs hold the slope's pull first, the rating is the change of speed along the
  ground, the whole push within the grip (`hold_first`, the suit's rule shared); the stick's pace is laid on the floor's
  plane, its length kept.
- **Part D**: the hulls take part B through `placement::place_of` (their own facing, the clearance, the grip).
- **The grip** (B144 item 2 as question 1a's recommendation amends it): the ground states it at a place
  (`Ground::grip`); every ground states Byerlee's 0.85 now.
- The fence: the ten new names joined the law's list before its run.

Corrections written before a run, each with its cause (no tolerance widened after a run):
- G-SLOPE 5's wall bound: 0.47 m at the walk, 3.0 m at the run (the legs push up the face past 40.4°; item 5).
- The due steps and the slide from the field (9.894 m/s², not 9.82): 58 / 247 and 1.049 m/s² (item 5).
- G-SLOPE 7's hull passes the slop at its 7th step (the semi-implicit step; item 5).

The gates, every one PASSES:
- **Part A's gate:** the ramp and the parabola within 1.9 nm; across a cell's edge a jump of 1.6 nm and a kink of
  7.2 × 10⁻⁶ (gates 10⁻⁷ m and 10⁻⁴).
- **G-SLOPE 1:** on `Slope` and `Cells`, 10 % and 30 %, down, up and along, at the walk and the run: every step starts
  on the floor; the radius within 0.65 µm of the floor at worst (gate 1 µm); along the contour the radius changed at
  most 0.42 µm (gate 1 mm).
- **G-SLOPE 2:** the pace at step 24 / 100 and the stop at step 24 / 100 on every run, as due; the pace held within
  10.6 µm/s (gate 1 mm/s). On 70 %: up, the pace at step 58 / 247 and the stop down at step 58 / 247, as due; the legs'
  rate up the slope 1.2156 m/s².
- **G-SLOPE 3:** the still walker moved at most 0.19 µm on 30 %, 0.13 µm on 50 % and 0.001 µm on 70 % in 1 000 steps
  (gate 1 µm). On 100 % it slides at 1.049213 m/s² on `Slope` and 1.049214 on `Cells` against the law's 1.049216
  (−0.0003 %; gate 0.1 %).
- **G-SLOPE 4:** with ρ = 10 m at the walk and the run, and ρ = 3 m at the walk, every step starts on the floor. With
  ρ = 3 m at the run, F's curvature passes `g·cos θ/v²` in step 135, the walker leaves at step 136 and lands at step
  140, the closed form's step 140.
  - ★ ITS FIRST RUN FAILED BY THE TEST'S MEASUREMENT, NOT THE LAW: the test read F's curvature only at each step's
    start (0.260 at step 135 against the bound 0.275), and the place where it passes lies inside step 135. The plan says
    "the first place": the test now reads it at eight places along each step. The tolerances did not change.
  - A reading from the trace: the walker hops 4 steps (the gap at most 6 mm), touches for two steps, then flies 23 steps
    from 0.98 m to 3.7 m past the crest's start onto the 60 % slope. The crest's 3 m is near the law's radius at the run
    (`v²/g` = 3.64 m), so the read's small waves decide where it touches.
- **G-SLOPE 5:** the ledge's fall 72 steps (gate 72 ± 1). At the wall the walker rose at most 0.389 m at the walk and
  1.751 m at the run (bounds 0.47 m and 3.0 m), against S1.6's lift of the whole 10 m in one step.
- **G-SLOPE 6:** on the plain, 10 000 steps at 1.4 m/s (279.7 m) and 25 000 at 0.35 m/s (175 m): every step starts on
  the floor; the radius within ±0.50 µm (gate 1 µm). Before the cure: the peak 1.000 mm and steps in the air.
- **G-SLOPE 7:** the walker's suit lifts it 3.0 mm in its first step, and it never touches again; the hull passes the
  slop at its 7th pushed step and its height grows at every step (5.0 m after 500 steps).
- **G-REST-SLOPE:** on 50 % the hull lands at its first tick and rests 49 ticks later (the fence-post: 50 passing steps),
  0.12 µm off its floor. On 100 % it never rests and slides at 1.049270 m/s² against the law's 1.049267 (+0.0003 %).
- **G-IDENTICAL:** S1.6's script and the new 1 000 ticks on `Cells` at 30 % (down, up, along, still): bit for bit on a
  star system's shard and a planet's shard.
- **Again, unchanged:** G-LEGS, G-SUIT, the cases, G-REST, G-SCALE, the core law's tests (408 in `vd-core`) and the
  drive's tests (the whole `vd-sim` lib below).
- A new core test: the floor's own normal on a tilted floor, a missing read counted as level, the follow rule (the
  velocity bit for bit the free step's), the put-back under a valley's floor, a floor the end place cannot read, and the
  legs' target along the normal (no push). Its first run failed by the test: it read the normal after the put-back, and
  the law reads it at the end place before the put-back (as part B says); the test now reads it there.

Readings:
- Step 0 (S1.6's code, before the cure; `Cells` as a staircase): item 1's derived falls and lifts, confirmed — down 10 %
  at the walk 396 of 500 steps start on the floor (13 stretches in the air, the longest 8 steps); down 30 % at the run 64
  of 500 (the longest 241 steps) and 34.4 m walked; up, lifts of 0.10 m and 0.30 m in one step (14 at the walk, 54 at
  the run). The same reading now runs the cured law over the staircase (the game's ground is no longer one): up, the
  lifts stand (0.100 m and 0.300 m: a staircase has true steps); down, the walker still falls off each step's edge.
- The eye on a slope: 3.0 cm, 9.0 cm and 21.0 cm over the reach on 10 %, 30 % and 70 %, as derived (`0.3 m × grade`).
- The cost of a step (release builds on this Mac; the median of five runs of 2 000 steps; the code before the cure
  against the cure):
  - a walker on the plain: 0.370 µs → 1.919 µs;
  - a walker on `Slope` at 30 %: 0.387 µs → 1.873 µs;
  - a walker on `Cells` at 30 %: 19.8 µs with part A's read, 4.04 µs over the staircase (the fixture's cell read is a
    closure of a few nanoseconds);
  - 600 hulls at rest and 7 pushed on their floor: 2.50 µs → 13.2 µs a tick.
- ★ THE COST ON THE REAL GROUND, DERIVED, NOT MEASURED (no realm store in this worktree's slot):
  - One walker step makes 135 ground reads, walking or still: 9 floor reads × 15 footprint points (counted on
    `Ground::radius_m` with a temporary counter, then removed). The plan expected up to 6 floor reads (90 ground reads).
    Part A reads 16 cells for each ground read, so a step reads 2 160 cells. Before the cure a step made one floor read:
    15 cells.
  - One rung-0 cell read of a held 128 m tile costs 41 ns in the terrain crate's book alone, and 110 ns with the rivers'
    cut (a temporary release reading, then removed). A cell with no fine tile reads the octaves: `height_m` at rung 0
    costs 255 ns. The shard's `cell_m` also takes the fine book's lock twice for each cell (the 16 m book, then the
    128 m book).
  - So one walker step on the shard's real ground costs about 0.1 to 0.9 ms. A hull pushed on its floor costs about the
    same. The tick is about 20 ms. Example: one walker on the home planet's shard takes up to about 5 % of a tick; ten
    walkers can take about half of it.
  - ★ A DEVIATION FROM THIS PLAN: THE MEMO IS NOT BUILT. Part A's text says the build measures a memo of the cells one
    step reads (about 25 cells for a walker), and item 5's readings say a ground read goes through it. The build has no
    memo, did not measure one, and did not measure the shard's own read. The window session reads the real step's cost
    first. If it is too high, the memo comes first (item 5's order): the 2 160 reads fall in about 16 to 36 cells, and
    the memo changes no bit (the same cells give the same heights).
  - One step reads one version of the ground: the fine books change only in the fine source's tick
    (`fine_source::FineWork::tick`; the solve threads only send answers), and the shard's schedule runs on one thread.
    Example: a 16 m tile that lands under the walker at login joins the book between two steps, never inside one, so
    part A's curve never mixes the old cells with the new ones.

Registered (found or kept by the build):
- **The curve is not monotone.** Part A's curve (Catmull–Rom) rises a little over a level plain just before a sharp
  fall: derived 3.1 mm before the crest of ρ = 3 m (the cell before the edge). Step 3's collider stands on the same
  surface. A walker meets it only at the edge of a sharp change.
- **The face's edge.** At a cube face's edge the stencil reads the next face's cells at this face's grid places
  (`bend::direction` past ±1), not the next face's own cells: there the curve is not the 1 m cells' own. To be checked
  at the window's first face edge.
- **A true step's brink** (item 5's registered case): no gate stands a body at rest there; the game's ground after part
  A has no true step.
- **The shard's ground on the real world**: no test reads `ShardGround` through part A on the stored home planet; the
  window session is its first reading.
- The rest rule's wet-season case and the grip by kind (question 1a): after the first window session.
- The vd-bins bench examples `column_bench.rs` and `l1_speed.rs` fail clippy's `-D warnings` (older than this track;
  untouched).

⬜ NOT RUN (B74): HR5's coverage of the cure's lines, the cluster, flight and render gates.

### 3.26 The floor before the final ground: a body waits for it (the window session's finding; PH21, PH22; written 2026-12-13 before any build or run)

**The finding.** In the first window session (the owner's stored home planet, slot 34) a parked hull 100 m over the
stand fell at the shard's start onto a floor 360 m over the drawn valley, rested there, and the ramp carried it 455 m
down in 0.5 s when the fine tile came (the shard's log: `floor_m=6345250.09`; the drawn ground 6 344 886.8 m). In the
owner's first look the hull hung over the surface, and a walker born at login stood on the same false floor and fell
361 m when the fine tile came.

**The cause, measured** (`crates/bins/examples/floor_levels.rs`, bench only, the store read and nothing written). The
shard's floor (`vd_bins::ground::ShardGround::cell_m`) reads the 16 m tile, then the whole 128 m tile, and where neither
is held the artifact at rung 0: the 8 km rows WITH THEIR OCTAVES. At the hull's berth, at the walker's stand and at the
hull's rest place:

| the level | radius over the 16 m ground |
|---|---|
| the rows with their octaves, rung 0 (the floor before the fine tile) | +351.5 / +364.3 / +360.0 m |
| the node's row alone, rung 13 | −65.2 / −55.7 / −58.5 m |
| the 128 m tile's far copy, rung 9 (512 m cells) | +1.1 / +5.7 / +4.7 m |
| the far copy, rung 12 | −21.6 / −11.9 / −14.8 m |
| the whole 128 m tile, rung 0 | −0.19 / −0.29 / −0.03 m |

The octaves stand about 420 m over the row here. Over the store's whole tiles (`floor_levels --scan`, every interior
point of an 8 × 8 grid of each tile):

| a body that stands first on | its later move when the final ground comes: median | p90 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| the rows with their octaves (4 327 tiles, 276 928 points; to the 128 m tile) | 301 m | 608 m | 982 m | 2 223 m | 4 240 m |
| the far copy, rung 9 (the same points) | 4.8 m | 45 m | 89 m | 118 m | 938 m |
| the whole 128 m tile (1 192 16 m tiles, 71 456 points; to the 16 m tile) | 0.33 m | 7.1 m | 16 m | 23 m | 269 m |
| the 16 m tile | 0 | 0 | 0 | 0 | 0 |

**The ruling (PH22, road (a)).** A body waits for the final ground. What the build does:

1. **The ground states its final ground.** `stub::stand::Ground` gains `final_at(dir) -> bool`: whether its answer
   along `dir` is the final ground. Its default is `true` (a ground that has one level only). The shard's ground answers
   `true` where the body has no fine level (its rows are final), and else only where each of the sixteen cells its read
   takes (the curve between the cells, PH20 part A) is answered by the 16 m tile. Its radius read does not change: the
   rows stay its answer where no fine tile is held (the safety net below).
2. **The stand waits.** `settle` stands a parked child or carries a resting one only where every point of its footprint
   is on final ground (`stand::final_under`); elsewhere the child waits, as it waits today where the ground is not held.
   Its patches stay kept (both levels' tiles under its footprint), so the shard reads or solves them. When they join,
   their patches change and `settle` runs again: the child stands, or (higher than the clearance) it enters the law and
   falls (PH-Q3), once, onto the final ground.
3. **A walker born at login waits.** `stub::walker::Walker` gains `waits`: `true` only at the birth of a login
   (`Walker::born`); while it is `true` and its realm's ground under its footprint is not final, the walker is not
   stepped (it holds its place bit for bit); at the first step over final ground it becomes `false` for good. ★
   CORRECTED after G-FINAL 5's first run (below): the first text added "or in a realm with no ground", and that ended
   the wait of a walker born before its planet's body started. Where the realm holds no ground the walker is stepped
   as before PH22 and the wait stays. An arrival never waits (`Walker::arrive` sets it `false`): it keeps its speed (the movement
   ruling: a transfer never changes a speed).
4. **What does not wait.** An awake body (a pilot's hull, a falling body, a walker after its birth) reads the floor as
   today: the finest ground held, the rows as a safety net, so it never passes through the ground. REGISTERED: such a
   body that meets ground whose fine tiles are not held yet meets the rows.
5. **The log for the gates**: one line when a child waits for its final ground, one when a resting child's support
   changes and the ground carries it (its two radii), one when a newborn walker's final ground is held.

**The tolerances, written before any run (PH-Q14).**

- **G-FINAL 1 (vd-sim, a test ground whose final flag the test sets).** A parked child over ground that is not final
  keeps its centre and its lift bit for bit for 120 ticks, is not in the law and is not on a ramp. When the ground
  becomes final (its patches change), a child higher than its clearance enters the law and falls exactly as a child
  whose first statement is on that ground: its record bit for bit at each of 120 more ticks. (A child within its
  clearance is stood by the ramp, the existing rule that G-REST item 5 bounds; corrected before any run.)
- **G-FINAL 2.** A resting child whose ground stops being final is not carried (its place bit for bit) until its ground
  is final again.
- **G-FINAL 3.** A walker born at login over ground that is not final keeps its place bit for bit for 120 ticks while
  its patches stay kept; when the ground becomes final, it moves by the law (its suit fires at birth, holds the pull and
  stops at the touch: its place after 120 more ticks equals a walker born at that instant on final ground, bit for bit).
- **G-FINAL 4.** An arriving walker and an awake hull over ground that is not final are stepped as today: their places
  equal today's path bit for bit (the default `final_at` keeps every older test unchanged, bit for bit).
- **G-FINAL 5 (the window reproduction on the stored world, slot 34).** Hull 21's berth set back 100 m over the
  window stand (`vd-build-ship`), the walker at its stand of the third run, the cluster started cold:
  - the hull's fall line names a floor at most 30 m over the 16 m ground at its berth's centre (6 344 893.24 m; the
    hull's support, its clearance and the footprint's relief; today's line said +357 m), and it comes only after the
    hull's wait line;
  - after the hull rests, no carry line for it over 0.10 m in 5 minutes;
  - the walker's body stands 1.80 m ± 0.10 m over the drawn surface (`vdctl state`) once the loading screen is gone,
    and its height over it never changed by more than 0.10 m after that while the stick was still.
- The cost: `final_at` reads the same sixteen cells as the radius (16 ground reads more a footprint point). Measured
  in the release build on the cell fixture and reported; no tolerance (a reading, PH20's memo still owed).

**★ G-FINAL 5's FIRST RUN (2026-12-13, the release build, slot 34, the cluster started cold): THE HULL PASSES, THE WALKER
FAILS.** G-FINAL 1–4 passed on their first run (vd-sim; 735 tests of the crate pass).
- **Hull 21: PASS — ★ BY THE ARRIVAL ORDER ONLY (the second run below fails it).** Its wait line at 13:56:39.27 (radius
  6 345 350.09 m: its berth, 100 m over the rows' floor). Its fall line at 13:57:24.64, after its wait
  line, onto the floor 6 344 901.45 m: 8.21 m over the 16 m ground at its berth's centre (the bound 30 m; the first
  session's line said +357 m). No carry line for it in the next 14 minutes (the bound: none over 0.10 m in 5 minutes).
  It rests 49.4 m from the walker at the radius 6 344 894.78 m (`vdctl state`).
- **The walker: FAILED.** The client's eye probe (one reading a second) read the walker at 6 344 885.53 m from the login
  to 13:57:24, at 6 345 247.82 m at 13:57:25 (362 m up: on the rows with their octaves), and back at 6 344 880.03 m at
  13:57:47: 368 m of motion after the loading screen went (the bound 0.10 m). Its end state is right (1.865 m over the
  drawn surface); its path is not. THE CAUSE: the line "a newborn walker moves on its final ground" came at
  13:56:32.76, 4 s before the body started from its told charter (13:56:36.71) and 6 s before the shard armed its ground
  (13:56:39.17). Item 3's words "or in a realm with no ground" ended the wait while the realm had no ground YET.
- **Item 3 CORRECTED (before the second run).** Only a ground that answers final ends the wait. Where the realm holds no
  ground (its body not started, its world not in hand, open space) the walker is stepped as before PH22 and the wait
  stays. So G-FINAL 3's last clause ("in a realm with no ground, and at the frame's centre, a newborn walker does not
  wait") is wrong by this finding. It is replaced: there the walker is stepped bit for bit as a walker that does not
  wait, and its wait stays.
- **G-FINAL 6, THE RUN'S ORDER (vd-sim; written before its run).** A walker born at login on the home planet's floor:
  60 steps in a realm with no field and no ground, then 60 steps with the field and no ground — at each step its push
  and its pose equal those of the same walker with no wait, bit for bit, and its wait stays; then 120 steps over a ground
  that answers but is not final — no push, its pose bit for bit; then the ground is final — at each of 120 more steps its
  push and its pose equal those of the same walker with no wait from that instant, bit for bit, and its wait ends at the
  first of them.
- **What the run found besides (not this track's work; reported).** (1) The client's loading screen went at its first
  frame (13:56:35, `wanted=0`): it judged the ground complete before it wanted any piece, about 50 s before the hull's
  16 m ground was held (B86's and B383's judge, the terrain track's). (2) The planet's tick stalled 51.6 s at its start
  (`tick pace slowest_ms=51567`, 13:56:39–13:57:24, after "the advance calculation begins"). The first session (before
  the cure) stalled 47.3 s in the same place, so the cure does not cause it. Most of the hull's 45 s wait is this stall.
  (3) The second stored hull (`…541996544`, radius 6 347 774.42 m) still waited for its final ground after 14 minutes.

**★ G-FINAL 5's SECOND RUN (2026-12-13, 14:25–14:38 UTC, the walker's cure in the release build, the cluster started
cold): THE WALKER'S PATH IS CURED, THE HULL FAILS.**
- **Hull 21: FAILED.** The hull's own shard started at 14:25:32.5, 7 s before the planet's body (14:25:39.20); its facts
  and its nought drive reached the planet first. Its wait line came at 14:25:41.53 (radius 6 345 350.09 m), but no fall
  line came. The planet's tick then stalled 71.0 s (`slowest_ms=70998.8`, 14:25:41–14:26:45). At 14:26:46.33 a carry
  line: from 6 345 250.05 m (the rows' floor) to 6 344 901.56 m, a ramp of 348.49 m (the bound: none over 0.10 m). THE
  CAUSE: the up-lanes open a child's entry AWAKE when its facts or drive arrive (`drive::DrivenChildren::held_or_open`),
  and the law steps every awake entry (`advance_all_in`). The stand's wait withheld only the stand's own entry into the
  law. So the law dropped the hull 100 m onto the rows, it rested there, and the 16 m tile's change carried it down.
  The first run passed only because there the stand's first statement came before the hull's facts.
- **The walker: its path is cured; the clause as written FAILS by 0.044 m.** Its release line came at 14:26:46.33,
  after the ground was armed and after the stall. The eye probe read 6 344 885.527 m from the login (14:25:36.8) to
  14:26:46, then 6 344 885.671 m at 14:26:47: a step of +0.144 m at the release, then no motion with a still stick
  (the bound 0.10 m "once the loading screen is gone"). Two causes: the loading screen went at its first frame again
  (so the bound reads from the login), and the login's height comes from the client's drawn surface, not from the
  shard's final floor. From 14:31 the stick moved the walker (up to +27 m); the window closed at about 14:35.
- **Item 4's word "awake" DEFINED (after this run).** A body is awake when a push that is not nought woke it, when the
  stand entered it into the law, or when it arrived by a crossing — never because its facts or a nought drive arrived.
  In a realm that holds ground, facts and a nought drive are recorded and do not put a parked child into the law; the
  stand does that on final ground. In a realm that holds no ground the law steps such a child as before PH22.
- **G-FINAL 7, THE HULL'S ORDER (vd-sim; written before its run).** A parked child in a realm with ground that is not
  final, whose facts and nought drive are admitted (a) before the stand's first statement and (b) after it: for 120
  ticks its centre, its lift and its record stay bit for bit, it is not in the law, the law steps no body, and it is on
  no ramp. When the ground becomes final (its patches change), it enters the law at its berth and falls: its record at
  each of 120 more ticks equals, bit for bit, that of a child given the same facts and drive at the same ticks whose
  ground was final from its first statement. A push that is not nought, admitted while it waits, puts it in the law at
  that tick: its record then equals, bit for bit, that of a child over the same ground whose facts and push first arrive
at that tick (the up-lane opens its entry with the push, today's path). In a realm
  with no ground, a child opened by its facts alone is stepped bit for bit as before PH22.
- **The cure (built after the tolerance; G-FINAL 7 FAILED on the code before it, both tests).** `drive::DrivenChild`
  gains `in_law`. An entry that the up-lanes open (facts, a drive) starts out of the law; `DrivenChildren::enter` (the
  stand), `wake` (a push that is not nought) and `MovingChildren::adopt` (a crossing) put it in the law. `advance_all_in`
  takes `holds_ground` (the realm's ground source is present) and, with it, does not step an entry out of the law.
  `stand::settle` asks `in_law` and `law_steps` in place of today's `still` test (folded in: a child out of the law is
  parked at its berth until the stand enters it). `moves` answers false for an entry that waits.
- **The run of the tests (2026-12-13).** G-FINAL 1–4, 6 and 7 pass: (a) and (b) waited 120 ticks at the berth with the
  law stepping no body, then fell 28.487469 m in 120 ticks bit for bit; the push put the hull in the law at once (it rose
  28.629431 m in 119 ticks, bit for bit); in a realm with no ground the hull fell 28.487469 m, bit for bit with a hull in
  the law. vd-sim's library: 738 tests pass, 7 ignored, none fail; fmt and clippy (`--no-deps`, vd-sim, vd-bins) clean.

**★ G-FINAL 5's THIRD RUN (2026-12-13, 14:55–15:04 UTC, the in-law cure in the release build, the cluster started
cold): THE HULL PASSES; IT IS NOT SHOWN THAT ITS FACTS CAME FIRST. THE WALKER'S CLAUSES FAIL BY THE LOADING SCREEN.**
- **The order is not shown.** The hull's shard started at 14:57:09.47, the planet's body at 14:57:12.59 and its fine
  tiles were armed at 14:57:15.34. But the hull's shard started first in run 1 too (13:56:32.80 against 13:56:36.71),
  and run 1 passed on the code before the cure; so the shards' start order does not show when the facts arrived. No
  line of the planet's log names the facts' arrival, and the stand prints the same fall line in both cases. Run 2's
  failure is explained by the stall: the pass after a 71.0 s stall steps every awake child through about 3 550 ticks at
  once, so the hull fell 100 m onto the rows and rested inside one pass.
- **Hull 21: PASS.** Its wait line at 14:57:15.34 (radius 6 345 350.09 m, its berth). It came inside one planet tick of
  63.3 s (from about 14:57:09.6 to 14:58:12.9; the tick also holds the body's start and the fine tiles' arm), 57.6 s
  before the tick's end (corrected after the fourth run: this record first read "the tick then stalled 63.3 s"). Its
  fall line at 14:58:12.95, after the wait line, onto the floor 6 344 901.45 m: 8.21 m over the 16 m ground
  at its berth's centre (the bound 30 m). No carry line for it to the end of the watch (15:04:09, more than 5 minutes
  after its fall). It rests at the radius 6 344 894.78 m, the same place as in run 1 (`vdctl state`).
- **The walker: its path holds; two clauses FAIL as written.** The release line came at 14:58:14.13, after the hull's
  fall. The eye probe read 6 344 885.527 m from the login (14:57:11.9) to the release, then 6 344 885.671 m, and no
  change to the end (15:04): one step of +0.144 m (0.146 m in all) at its release, as in run 2. (1) The release step
  passes the bound of 0.10 m after the loading screen, which went at its first frame again (14:57:11.94, `wanted=0`).
  (2) At 15:04 the body stood 1.944 m over the drawn surface (the bound 1.80 ± 0.10 m), but the window had drawn 123
  pieces with 4 549 pending, and its drawn surface rose 0.29 m between two readings 6 minutes apart; so this reading is
  not of the final drawn ground. ★ MEASURED AFTER THE RUN (`floor_levels`, the store only): the 16 m ground at the
  walker's point is 6 344 883.73 m — the drawn surface at 15:04 (6 344 883.727 m; the first reading, 6 344 883.43 m,
  was the 128 m ground). So the drawn surface and the shard's ground agree here. Around the walker's footprint (0.6 m
  wide) the 16 m ground stands 0.00 to 0.24 m over the ground at its centre (a slope of about 30° at the steepest
  corner). The walker's rule stands the eye 1.8 m over the highest ground under its footprint (`walker.rs`, clearance
  0): 6 344 885.671 − 1.8 = 6 344 883.871 m, 0.144 m over the centre. So the login's pose, 1.80 m over the ground at the
  centre, was 0.144 m low by the footprint rule; the release step is that, and the 1.944 m reading is the footprint
  rule on a slope (the clause's band reads the centre's surface). ★ CORRECTED by PH23's re-read (below): the 0.00 to
  0.24 m (and the 30°) were the CELLS' own heights at the footprint's edge points (one height a cell), not the shard's
  read. By the shard's read (the curve between the cells, PH20) the footprint's relief is 0.069 m at a corner 0.424 m
  from the centre (about 9°), and the curve stands 0.075 m over the cell's height at the centre. The 0.144 m is the two
  together; the footprint rule is half of it.
- **Not this cure's (reported).** The loading screen at frame 1 (B86's and B383's judge, the terrain track's); the
  planet's boot stall (63.3 s here, 71.0 s and 51.6 s before); the second stored hull still waits (no 16 m tile in the
  store under it).
- **The review after the run found two holes in the cure and one gap in its evidence (written before their fixes and
  runs).**
  1. *The fold dropped half of `still`.* The old test also asked "has not moved". An entry that its facts opened in a
     realm whose field is told but whose ground is not yet armed is stepped by the law and falls; when the ground comes
     it is still out of the law, so the pass freezes it where it fell, with its speed kept, and the stand treats it as
     parked at its berth. On a stored world no tick runs between the field's statement and the ground's arm (one call,
     `body_start::start_body`); on a first solve the ground comes when the solve lands (hours).
  2. *A waiting hull still counted as a mover.* `MovingChildren::children`, `iter` and `is_empty` read the whole awake
     map, so the window's lane split, the area of interest and the containment sweep saw a waiting hull every tick.
  3. *The evidence.* A log line is owed where an up-lane opens an entry, and G-FINAL 5 runs again with it.
- **G-FINAL 8, THE HULL'S ORDER WITH NO GROUND FIRST (vd-sim; written before its run).** Hull 15 berthed 200 m over its
  floor; its facts and a nought drive admitted every tick. (1) 60 ticks in a realm with no field and no ground: its
  record stays bit for bit and it is not in the law (the law steps it and it does not move). (2) The field is told, no
  ground, 60 ticks: it falls, in the law from its first step that moves it, its record bit for bit with a hull put in
  the law at the field's tick. (3) The ground comes, not final, 60 ticks; then final, 60 ticks: it does not wait (a body
  in flight, item 4), its record bit for bit with that hull at every tick.
- **G-FINAL 9, A WAITING HULL IS NOT A MOVER (vd-sim; written before its run).** While hull 15 waits (G-FINAL 7's
  order), it is not among the realm's moving children (`RealmRegions::moving_children_of`), nor in
  `MovingChildren::children` or `iter`, and the book `is_empty`. At the tick the stand enters it, it is among them.
- **The fixes (after G-FINAL 8 and 9 FAILED on the code before them: G-FINAL 8 at its tick 1060, "in the law"; G-FINAL 9
  at its first tick, "not a mover").** (1) `advance_all_in`: an entry out of the law that a step moves is in the law from
  that step (a body in flight never waits); with no field it does not move, so it stays out (G-FINAL 8's first phase held
  on the code before the fix too). (2) `MovingChildren::children`, `iter` and `is_empty` read the entries that move
  (`DrivenChildren::moving`: in the law, or the realm held no ground at the last pass). (3) `drive::lane_entry` logs one
  line when an up-lane opens a child's entry.
- **G-FINAL 9's first run FAILED its first clause for hull 15 by an older rule, not the cure's**: every ship is among the
  moving children by the 2026-09-05 placement rule (`RealmRegions`: a ship's row is always the overlay's, at rest too),
  so a waiting ship is a mover there as a resting ship is. The clause's text is kept; it is checked on station 5 (a
  lawful driven child, as the pad's test checks rest), the book's clauses on both. The owner's word on the ship rule is
  not asked: a ship at rest costs the same row today.
- **The run after the fixes (2026-12-13).** G-FINAL 1–4 and 6–9 pass: G-FINAL 8 stood still 60 ticks with no field, then
  was in the law from its first moving step and fell 64.096925 m in 180 ticks, bit for bit with a hull put in the law at
  the field's tick, through the ground's arrival (not final) and its final change; G-FINAL 9 on station 5 and on hull 15's
  book. vd-sim's library: 740 tests pass, 7 ignored, none fail (the G-IDENTICAL tests of the walker and the driven child
  among them).
- **vd-bins's library after the fixes: two tests FAIL in the terrain's code.** The run with the other test targets
  stopped at its 30-minute bound: 131 tests passed, 9 ignored, 2 failed, and one did not finish
  (`artifact_boot::tests::a_shard_solves_once_then_reads_and_refuses_a_lying_store`). The two failed tests, run alone
  (550.6 s), FAIL again:
  1. `artifact_source::tests::the_moons_artifact_as_a_source`: the artifact's head states `records: true`; the test
     expects `false`.
  2. `solve_copy::tests::the_control_is_the_games_own_solve`: the copy's report differs from the game's solve.
  Both tests read the moon's terrain solve and nothing that this track changes. Against its base (`6b374048`, the
  remote `perf` at the rebase; the remote has one newer commit now, `0e30ec77`, which does not change the two test
  files and does not name the head's `records`), the track changes in vd-bins only the field's code (`lib.rs`),
  `ground.rs` (`final_at`) and its tests, and in vd-seed it only adds `bend::between_cells`; vd-terrain depends on
  vd-recipe and vd-seed only. The two tests did not run on the base, so the cause is not proven; it is the terrain
  track's to read. After the fixes and the format: clippy (`--no-deps`, vd-sim, vd-bins, `-D warnings`) is clean, and
  `one_law_field` passes (9 tests; its 2 readings ignored).

**★ G-FINAL 5's FOURTH RUN (2026-12-13, 15:54–16:04 UTC; the fixes and the up-lane's log line in the release build;
the cluster started cold; a second cluster from another worktree ran on the same machine): THE HULL PASSES AGAIN. THE
STAND CAME FIRST, SO THE ORDER THAT THE CURE IS FOR DID NOT OCCUR.**
- **No up-lane opened the hull's entry.** The new line ("an up-lane opens a child's entry") is in no realm's log.
  The planet's 51 ticks to 15:58:19.20 hold one tick of 52.6 s; the other 50 together take a few milliseconds of work.
  So that tick ran from about 15:57:26.6 to 15:58:19.2. It holds the body's start (15:57:30.02), the fine tiles' arm
  (15:57:31.82), the wait line (15:57:31.82) and the start of the advance calculation (15:57:31.92); then no line for
  47.3 s. Hull 21's first shard started at 15:57:26.36 and took its first tick at about 15:57:27.7, 1.06 s after the
  planet's long tick began. The cluster stopped it at 15:57:40.24 ("drained on shutdown signal"), inside that tick; no
  log line gives the cause. The planet reads its inbound lanes only in a tick, after the stand. So at the next tick
  (15:58:19.25) the stand put the hull in the law first, and any queued facts or drive found its entry open. The
  hull's second shard started at 15:58:20.48, after the fall line.
- **The same timing in every run (read in the saved logs after this run).** The hull's first tick against the start of
  the planet's long tick:

  | Run | The planet's long tick | The hull's first tick | The result |
  |---|---|---|---|
  | before PH22 (13:07 UTC; no wait) | 47.3 s, from about 13:07:51.6 | 13:07:52.69 (+1.09 s) | — |
  | 1 (the code before the in-law cure) | 51.6 s, from about 13:56:33.0 | 13:56:34.17 (+1.16 s) | PASS |
  | 2 (the code before the in-law cure) | 71.0 s, from about 14:25:35.0 | 14:25:34.75 (−0.24 s) | FAIL |
  | 3 (the cure) | 63.3 s, from about 14:57:09.6 | 14:57:10.87 (+1.30 s) | PASS |
  | 4 (the cure and the fixes) | 52.6 s, from about 15:57:26.6 | 15:57:27.68 (+1.06 s) | PASS |

  In every run the hull's first shard stopped inside the long tick, and its second shard started after it. Only in
  run 2 did the hull tick before the planet's long tick began, so only there could its facts or a drive open its entry
  before the stand. That is run 2's likely mechanism in the game; it is inferred from the timing and not shown (no
  up-lane line in that build). In runs 1 and 3 the timing and the tick's order put the stand first; the line shows it
  in run 4 only. So the cure of run 2's order is shown in vd-sim alone (G-FINAL 7 and 8); in the game the cure passes in
  the order "the stand first".
- **Hull 21: PASS.** Its wait line came at 15:57:31.82 (radius 6 345 350.09 m, the berth). Its fall line came at
  15:58:19.25, onto the floor at 6 344 901.45 m (8.21 m over the 16 m ground at the berth's centre; the bound is
  30 m). No carry line came to 16:03:48, 5 min 29 s after the fall. The hull rests at the radius 6 344 894.78 m
  (`vdctl state`), as in runs 1 and 3. The second stored hull still waits.
- **The walker: as in run 3.** Its release line came at 15:58:20.39, after the hull's fall. The eye stood at
  6 344 885.671 m to the end. The loading screen went at frame 1 (15:57:28.31, `wanted=0`). At 16:03:48 the body stood
  1.944 m over the drawn surface (6 344 883.727 m, the 16 m ground), with 1 514 pieces drawn and 3 397 pending. This is
  the footprint rule on the slope (above). ★ CORRECTED by PH23's re-read (below): half of it is the footprint rule,
  half the shard's curve over the cell's height.
- **The planet's start stall is not PH22's.** The run before PH22 (13:07 UTC) had a long tick of 47.3 s with the same
  lines (the body's start, the arm, the stand, the advance calculation's start). In every run the long part follows the
  line "the advance calculation begins" (B217, the terrain track's); which call takes it is not read. The stop of the
  hull's first shard inside that tick (in every run) is its own item: a demand that lapses while the planet does not
  tick is a likely cause, not shown.

**★ THE WALKER'S CLAUSE BY PH23 (the owner's word "Agree", 2026-12-13): RE-READ ON THE FOURTH RUN.** The clause now
reads the eye 1.80 ± 0.10 m over the highest ground under the walker's footprint. NOT RULED: the track reads "the
ground" as the walker rule reads it, the shard's curve between the cells (PH20). `vdctl`'s surface (`surface_m`) is a
different read: `vd_client::chunks::drawn_surface_m`, the height of the rung-0 cell under the eye, one height a cell. The
bench `floor_levels --walker` (the store only) reads both at the fifteen points of the human body's footprint. Its
footprint is a copy of the sim's rule (five points along, three across, the walker's frame from the radial up), because
that rule is private to the sim. So the bench does not check the rule a second time: it shows that the walker rests on
its floor and that this floor is the store's final 16 m ground.

| the place | the curve under the centre | the curve's highest under the footprint | the cell under the centre | the highest cell under the footprint | final | the eye by the rule | the eye read |
|---|---|---|---|---|---|---|---|
| the login's pose (`VD_SPAWN_POSES`) | 6 344 883.8066 m | 6 344 883.8759 m (+0.0693 m, 0.424 m from the centre) | 6 344 883.7271 m | 6 344 883.9654 m | yes | 6 344 885.6759 m | 6 344 885.5271 m (−0.1488 m) |
| the walker's final place (`vdctl state`, 16:03) | 6 344 883.8016 m | 6 344 883.8709 m (+0.0693 m, 0.424 m from the centre) | 6 344 883.7271 m | 6 344 883.9654 m | yes | 6 344 885.6709 m | 6 344 885.6709 m (0.0000 m) |

- **The clause's first part: PASS by the shard's read and by the cells' read.** At its final place the eye stands
  1.8000 m over the curve's highest ground under its footprint, and 1.706 m over the highest cell under it. Both are
  inside 1.80 ± 0.10 m. Over the cell under its centre (the clause as first written) it stands 1.944 m.
- **The release step, decomposed.** The login's pose stood 1.80 m over the cell's height at the centre. The rule stands
  the eye 0.0796 m higher by the curve over the cell at the centre, and 0.0693 m higher by the footprint's relief:
  0.1488 m in all. The release moved the walker 0.1437 m up and 0.0269 m along the ground (the contact along the slope,
  PH20).
- **The clause's second part: FAILED as written.** The release step came after the loading screen went at the first
  frame. The cause is the loader (the terrain track's item) and the login's hand-set pose.
- **The reference changes by 0.075 m here.** The shard's curve and the cells' own heights are two reads of one ground.
  A walker's feet stand on the curve; the client's `surface_m` reads the cell. On a slope the two differ by some
  centimetres. Registered with PH20's curve; the owner's word on the clause's ground owed. ★ RULED BY PH25 (2026-12-13,
  "(a)"): the clause measures from the shard's curve, the ground the walker stands on; the cells' own heights are a
  reading only; the tolerance does not change.

**★ THE GROUND THAT COMES (PH22's open item; the track's decision under PH23's condition, NOT RULED here; written
2026-12-13 before any build or run). ★ RULED AS BUILT BY PH24 (2026-12-13, "(a)"): a solve the run holds is ground that
comes; the cost below is accepted.**

*The finding.* On a first solve the realm's field is told when its charter comes, but its ground is armed only when the
solve lands (minutes to hours; never in a run that holds the solve). In that time a body that its facts or a nought
drive opened is stepped as in open space: it falls and meets no floor. The same is true in the ticks before the charter
comes, where the told turn alone can move it (the charter and the told row are two statements; either can come first).
A body the law moved is in the law for good (PH22's in-law rule), so it does not wait when the ground comes. A walker
born at login is stepped as in open space too.

*The decision (lawful, generic, never a sim).* The realm holds one fact: whether its ground comes
(`stub::stand::GroundComing`).
1. A realm whose frame is a body's frame and that draws itself (a shell: it has an outline radius) holds `true` from its
   boot, because it does not know yet whether its body has a solid surface. This is the condition `start_body` uses to
   define a body; it reads the realm's frame, never a kind of shard.
2. When its told charter starts the body, it holds `true` only where the body has a solid surface the recipe defines
   (`body_start::solid_surface`, PH13; its first solve begins). A gas planet and a giant past the ladder's edge then hold
   `false`. A hull, a station and a star system hold `false` from their boot.
3. When the ground is armed, it holds `false`: the ground is here.

While the ground comes and is not here:
1. an entry that its facts or a nought drive opened is not stepped (as over ground that is not final, G-FINAL 7) and is
   not a mover (G-FINAL 9);
2. a walker born at login waits (as over ground that is not final, G-FINAL 3);
3. a body in flight (a push woke it, a crossing brought it, the law moved it) and an arriving walker are stepped as
   before: they meet no floor. REGISTERED with PH22's "a body in flight meets the rows". To stop a body in flight would
   be a sim.
4. A solve that the run holds (`VD_WORLD_SOLVES`), or that ends with nothing, leaves the ground coming for the whole run,
   and a waiting body waits for the whole run. REGISTERED beside the refused tile.

It amends item 3's correction above ("where the realm holds no ground … the walker is stepped as before PH22") for a
realm whose ground comes. G-FINAL 6 stays as written and as passed: it is now the case of a realm whose ground does not
come.

*Example.* A player logs in on a moon whose first solve runs. Its hull's berth is 100 m over the moon's surface-to-be.
The hull's facts come before the moon's charter. The hull holds its berth and is not stepped. When the 16 m tile under
the hull is held, it falls once onto it. The player's walker holds its place until the same moment.

*The tolerances, written before any run (PH-Q14).*
- **G-FINAL 10 (vd-sim, the hull).** Hull 15 berthed 200 m over its floor; its facts and a nought drive admitted every
  tick; the realm's ground comes and is not here.
  1. 60 ticks with the told turn and no field (before the charter): its record bit for bit; not in the law; not among
     `MovingChildren::children` or `iter`, and the book `is_empty`; the law steps no body.
  2. 60 ticks with the field and the turn (the body started, its solve running): the same.
  3. The ground armed (it no longer comes), not final, 60 ticks: the same.
  4. The ground final: at each of 120 more ticks its record equals, bit for bit, the record of a hull with the same facts
     and drive at the same ticks whose ground is final from its first statement, and that hull falls.
  5. The control: with the ground not coming, phase 1 moves the hull by the turn alone, and it is in the law from its
     first moving step (the hole this decision closes). G-FINAL 8 passes unchanged.
- **G-FINAL 11 (vd-sim, the walker).** A walker born at login on the home planet's floor, its realm's ground coming and
  not here: 60 steps with no field, then 60 steps with the field — no push, its pose bit for bit, its wait stays. Then
  the ground answers, not final, 60 steps: the same. Then final: at each of 120 more steps its push and its pose equal
  those of the same walker with no wait from that instant, bit for bit, and its wait ends at the first. An arriving
  walker, in the same realm with no ground: stepped bit for bit as in a realm whose ground does not come.
- **G-FINAL 12 (vd-bins).** The boot's fact is `true` for a body's frame with an outline radius and `false` for every
  other frame, or with no outline radius. The charter's fact is `true` for a solid surface the recipe defines and
  `false` for a body with no solid surface and for no body.

*The build and the run (2026-12-13).*
- **The build.** `stub::stand::GroundComing` (a resource, `false` by default); the placement writer's pass reads the
  realm "holds ground" where its ground is here or comes (`step_children`); the walker's step waits for a newborn walker
  where its ground comes and is not here (`WalkerRealm::coming`); the law's five realm facts are one type
  (`placement::RealmFacts`). In vd-bins: `body_start::ground_comes_at_boot` (the shard's boot), `ground_comes` (the
  charter, in `start_body`), and `arm_sources` ends it. No wire change, no new data across a boundary (SL6), no match on a
  kind of shard (HR3).
- **G-FINAL 10: PASS on the first run.** The hull held its berth 180 ticks (the turn with no field, the field with no
  ground, the ground not final), then fell 28.487469 m in 120 ticks, bit for bit with a hull on final ground from its
  first statement. The control (no ground coming) moved at tick 1 000, its first tick, and was in the law from that step:
  the hole is real, and the decision closes it. ★ CORRECTED after the first run (a review): the first fixture kept the
  realm's level before the charter, but the shard states the level only with the field (`start_body`); the level's part
  at the equator adds half the centrifugal term, so the first control rose 4.014 mm (1.5 × ½·ω²·r·t²). With no level the
  control rises 2.679 mm in 60 ticks, ½·ω²·r·t² (the turn alone); the walker's no-field fixture lost its level too. The
  tolerances did not move; G-FINAL 10 and 11 pass again.
- **G-FINAL 11: PASS on the first run (and again on the corrected fixture).** The walker held its place 180 steps, then moved bit for bit with a walker with
  no wait (6.3 × 10⁻⁸ m over its floor after 120 steps); the arrival was stepped bit for bit as where no ground comes.
- **G-FINAL 12: PASS on the first run**, and `one_law_field`'s giant and gas planets hold no ground that comes.
- **The other tests.** vd-sim's library: 742 pass, 7 ignored, none fail (G-FINAL 1–4 and 6–9 among them, G-FINAL 6 and 8
  unchanged). `one_law_field`: 9 pass, 2 ignored. `crate_isolation` (the law's fence): 7 pass. fmt clean; clippy
  (`--no-deps`, vd-sim and vd-bins, the libraries, binaries, tests and `floor_levels`, `-D warnings`) clean.
- **The game changes on a stored world too (CORRECTED after a review; the first text said it changed nothing there).**
  The boot's fact holds from the shard's boot, and the body starts only when its charter comes (about 4 s after the login
  in run 1). In those seconds a newborn walker now holds its place (before, it was stepped and its suit held it), and a
  hull whose facts come first is not stepped (before, the told turn moved it into the law where the told row came before
  the charter; in run 4 the charter came first). Three log lines show the fact: at the boot, by the charter, and when the
  ground is here. G-FINAL 5's fifth run (below) shows them in the game. HR5's coverage and the cluster gates are not run
  (B74).
- **The cost (registered).** Where the ground comes and is never armed, a walker born at login never moves, its suit
  included; before this decision it could fly. That is so on every planet whose solve the run holds
  (`VD_WORLD_SOLVES=held`, the owner's standing control, B269), on a solve that ends with nothing, and where the charter
  never comes. A parked hull there waits for the whole run.

**★ G-FINAL 5's FIFTH RUN (the stored world, slot 34, the same reproduction as runs 1–4; its clauses written
2026-12-13 before the run).**
- The clauses of runs 1–4 stand: the hull's fall line at most 30 m over the 16 m ground at its berth's centre, after its
  wait line; no carry line for it over 0.10 m in 5 minutes after it rests; the walker's eye 1.80 ± 0.10 m over the
  highest ground under its footprint (PH23; read by `floor_levels --walker`), and its height not changed by more than
  0.10 m after the loading screen goes while the stick is still.
- New: the planet's log states the ground at its boot (`coming=true`), then by its told charter (`coming=true`), then
  "the ground is here", in that order, all before the hull's wait line. A hull's shard and the star system's shard state
  `coming=false` at their boot.
- New: the client's eye probe reads the walker at its login pose, bit for bit (6 344 885.527 m), from the login to its
  release line.

**Registered with it.** The octaves under the rows stand hundreds of metres off the solved ground (B179 Q7: they retire
once a body's fine levels apply, after the owner's look — the terrain track's). A body in flight over ground whose
fine tiles are not held meets them (item 4). A tile whose finish is refused (`fine_source`'s `refused`) never comes, so
a body over it waits at its berth for good.

**★ G-FINAL 5's FIFTH RUN: THE RESULT (2026-12-13, 16:58–17:09 UTC; the release build of the ground that comes; the
cluster started cold; the same berth reset, spawn pose and window client as runs 1–4).**
- **The ground's three lines: PASS.** The home planet (`planet-37edd5324e685aed`) stated `coming=true` at its boot
  (17:00:56.246), `coming=true` by its told charter (17:01:01.942), then "the ground is here" (17:01:04.057). All three
  came before the hulls' wait lines (17:01:04.096).
- **The other realms' boot: PASS.** Hull 21's two shards (17:00:58.52 and 17:02:01.96), the star system, the star, the
  galaxy and the universe stated `coming=false` at their boot. Each of the eight body realms that started stated
  `coming=true` at its boot. By their told charters, three stated `coming=false`; each of the three logged "it has no
  solid surface to solve". The other four far planets stated `coming=true`; their solves were held by the run's control
  (`VD_WORLD_SOLVES=held`), so their ground came for the whole run. That is the registered cost. ★ CORRECTED after a
  review: the first text also said no walker and no hull was there to wait; no log line can show that (the stand logs
  nothing where a realm holds no ground), so it is deleted.
- **The walker before its release: PASS.** The client's eye probe read the walker at its login pose bit for bit
  (`own_world` = the spawn pose; 6 344 885.527 m) in each of its 54 readings from the login (17:01:00.23) to the
  release line (17:02:00.16). In run 4, before this decision, its 44 readings held one value, 0.33 µm from the login
  pose. ★ CORRECTED after a review (the first text said the suit held the walker within 0.33 µm): run 4's place in its
  cell was (0.000228, 0.000307, 0.000567) m, exact micrometres, so a step rounded the pose to the 1 µm place grid; in
  this run no step ran before the release, and the pose kept the spawn's full precision.
- **Hull 21: PASS.** Its wait line came at 17:01:04.10 (radius 6 345 350.09 m, the berth). Its fall line came at
  17:01:58.92, after the wait line, onto the floor at 6 344 901.45 m (8.21 m over the 16 m ground at the berth's centre;
  the bound is 30 m). It fell about 455 m from its berth. No carry line came to 17:08:51, 6 min 52 s after the fall. The
  hull stood at the radius 6 344 894.7818 m in both `vdctl` states (17:02:48 and 17:07:07), bit for bit with each other
  and with run 4's state; runs 1 and 3 recorded the same radius to the centimetre. The second stored hull still waits.
- **The walker after its release.** Its release line came at 17:02:00.16, after the hull's fall. The release moved the
  eye 0.1462 m to the radius 6 344 885.6709 m, and the eye stood there to the end (both `vdctl` states), bit for bit at
  run 4's final place.
- **The walker's floor by PH23: PASS.** `floor_levels --walker` at the final place (the store, after the cluster went
  down) read the same numbers as on run 4: the eye 1.8000 m over the curve's highest ground under the footprint
  (6 344 883.8709 m), 1.706 m over the highest cell under it, and the ground final. Both reads are inside
  1.80 ± 0.10 m.
- **The clause "no change over 0.10 m after the loading screen": FAILED, as in runs 3 and 4.** The loading screen went
  at frame 1 (17:01:00.23, `wanted=0`), before the planet held its ground. The cause is the loader (the terrain track's
  item) and the login's hand-set pose.
- **The order did not change.** The planet's long tick took 61.5 s (from about 17:00:57.39 to 17:01:58.86), after the
  line "the advance calculation begins". Hull 21's first shard ticked first at about 17:00:58.5 (+1.1 s), just after its boot line, and stopped at
  17:01:11.07 ("drained on shutdown signal"), inside that tick. No up-lane opened the hull's entry. So the stand came
  first again, as in runs 1, 3 and 4. The case that the ground that comes closes (a hull's facts before the charter)
  is shown in vd-sim alone (G-FINAL 10).

### 3.27 The suit's record, its switch, the jump and the slide (PH26–PH30; written 2026-12-13 before the build and before any run)

**What the owner ruled.**
- PH26: an engaged suit holds the walker still at a released key. The behaviour belongs to the suit's own record. A jump
  where the self-support is not engaged or no suit is worn.
- PH27 and PH28: a separate switch is the suit's engagement. OFF, the suit does nothing. ON, the suit holds the walker's
  level at once.
- PH29: a walker whose feet slide is braked by the floor step's Coulomb friction at the ground's grip.
- PH30: the track builds by its own recommendations, for the best playability. Decision 4 is (a).

**The track's decisions under PH30.** The owner did not rule them one by one; the owner may change any of them.
1. **The suit's record.** `vd_core::occupant::Suit` holds the suit's facts (its rating, an `Actuator`), its state (the
   switch, `engaged`) and its software (`pushes`, `push`, `turn_over`). The walker's step reads only these. The shard's
   config keeps the login suit's rating (`StubConfig::login_suit`). The record crosses at S1.9; until then an arrival
   from another shard takes the login records (registered).
2. **The switch at a login and at an arrival.** At its first step the suit's software sets its switch from its contact:
   ON where the walker stands on no floor, OFF where it stands on its floor. Reason: the best playability. A player born
   on the ground walks, jumps and falls off a ledge (case 1). A player born or arriving in the air is held (cases 2 and
   4). No kind of thing or realm is named. An arrival on the same shard (`Dot::adopt_pose`) keeps its suit's switch. An
   arrival that takes the login records sets the switch at its first step (registered: a walker that crosses switched
   off in the air arrives switched on, until S1.9).
3. **The switch's lane.** One action bit, `vd_core::controls::SUIT_SWITCH_INDEX` (3): the parity of the switch key's
   presses. The window flips the bit at each press, and every datagram carries it (latest wins). The walker notes the
   bit it read last (`Walker::switch_seen`); the suit turns its switch over when the bit differs. The first read after a
   login or an arrival only notes the bit. A press before the suit's first step is dropped (the walker then waits under
   the loading screen). A lost datagram loses no press, because the next datagram carries the parity, and a switch needs
   only the parity. The seq gate refuses an older datagram, so it cannot turn the switch back. PH27 left the lane's form
   to the owner's word at the build; this is the track's decision under PH30. No wire arm is added and no new data
   crosses a realm boundary (the input lane already carries the mask), so there is no SL6 ask. The tripwire (D-41) then
   covers every bit except the stick's own and the switch's. The dev tool's reset (`ResetInput`) keeps the switch bit,
   because a cleared bit would turn the suit over.
4. **The keys.** `X` is the switch (Space Engineers' jetpack switch; free of the on-foot set). The throttle ladder's swap
   moves from `X` to `\` (a pilot's test tool, PH30 item 3).
5. **The jump.** The take-off speed is a fact of the body record (`BodyRecord::jump_mps`). Where the walker stands on its
   floor, its feet hold, and its suit does not push (the switch off, or no suit), an up stick makes the legs push along
   the walker's up. The push brings the speed along the up to the take-off speed in one step
   (`vd_core::law::jump_push`); the legs never pull down. A held up stick jumps again at each touch. The human body's
   figure is a NAMED EARTH CALIBRATION: Yingling et al. 2018 (PeerJ 6:e4669) measured the countermovement jump of 135
   healthy adults aged 18–39 by flight time (the My Jump app): 43.05 cm mean. It is a reliability study, not a norm.
   Flight time measures the rise of the centre of mass, so the take-off speed is `√(2·g₀·h)` = 2.906 m/s with
   g₀ 9.80665 m/s². The Vertec's reach (51.93 cm in the same study) overstates the rise and is not used. The push-off's
   own time (about 0.25 s) is not modelled: the take-off comes in one step (registered).
6. **The slide (PH29).** The feet slide where the walker's speed along its floor at the step's start (along the contact's
   normal, as `legs_push` reads it) passes the legs' top speed plus one step of their push (`top + push·dt`: 6.06 m/s at
   0.02 s, 6.15 m/s at the game's 0.05 s). The margin keeps the legs' own run from sliding. While the feet slide, the
   legs push nothing (no walk, no jump), and the walker's floor reads friction at the ground's grip
   (`BodyFloor::friction`). A suit that pushes pushes as before. Below the margin the legs walk as today. The run's
   figure is the body's fact (`top_mps`), never the held `Shift`.
7. **The switched-on suit (PH28).** The suit pushes where the walker stands on no floor, or where the stick asks up. Its
   software then holds the pull first and goes toward the stick's velocity (`suit_push`, unchanged). On the floor with
   the stick not up, the legs walk. `Walker::fires` becomes a reading (the suit pushed in the step); the step never reads
   it.

**What a player sees.** Example: a player logs in on the home planet's plain, and the switch is off. The player walks,
holds `Shift` and runs, presses `Space` and jumps about 0.4 m. The player walks off a 10 m step and falls. The player
presses `X`, and the switch is on. The player presses `Space`: the suit lifts the player. The player lets go: the player
hangs still. `Ctrl` brings the player down, and on the floor the legs walk. Off a ledge the suit holds the level.

**The gates, with their tolerances, written before the run.** The fixtures are §3.24's (the home planet's floor, the
vacuum); the step is 0.02 s unless the gate states 0.05 s.
- **G-JUMP.**
  (a) The switch off, a still walker on the plain, an up stick for one step: after the step the speed along the walker's
  up is the take-off speed, 2.906 m/s, within 1 mm/s. The suit does not push. The walker is over its floor.
  (b) A reading: the apex over the floor and the step of the touch. The model of the step: 0.398 m at 0.02 s, 0.355 m at
  0.05 s; `v²/2g` is 0.427 m.
  (c) The up stick held for 200 steps: the walker leaves its floor at least twice (it jumps again at the touch), and the
  suit never pushes.
  (d) A walker with no suit jumps the same way, bit for bit.
  (e) The switch on: the same up stick makes the suit push, and no jump is made.
- **G-SLIDE (PH29).** On the plain, the switch off, the walker set at 15 m/s along its floor, a still stick:
  (a) it stops (under 1 mm/s) after 16.98 m by the step's own model (the closed form gives 17.31 m), within 0.5 m. One
  step's travel at 15 m/s is 0.30 m.
  (b) While its speed passes 6.06 m/s, the legs push nothing (exact: the step's push is nought), and its speed falls by
  `μ·N·dt` in each step within 0.1 %. μ is 0.85. N is the press at its place by the field and the turning terms,
  9.894 m/s², so the brake is 8.410 m/s².
  (c) A reading at the game's step (0.05 s): the model gives 16.55 m.
  G-LEGS stands unchanged: the run's 6 m/s holds within 1 mm/s, so it never reaches the margin.
  CORRECTED (the text only, before the run): PH29's "about 8.35 m/s²" used 9.82 m/s². The press at the walker's place on
  the home planet's level is 9.894 m/s², so the brake is 8.41 m/s².
- **G-SWITCH (the cases of §3.24's decision 1, as the switch changes them).**
  (1) The switch set off at the first step on the floor: the fall off the 10 m step lasts 72 ±2 steps, and the suit never
  pushes (unchanged).
  (2) Born 100 m up: the first step sets the switch on, and the hover holds within 1.7 mm for 60 s (unchanged).
  (3) Off: `Space` jumps (G-JUMP). On: `Space` makes the suit push, and the walker leaves its floor in the step (§3.24's
  case 3).
  (4) Born 5 m up (on): `Ctrl` brings the walker down, and at the touch the suit stops (unchanged).
  (5) Over ground that is not held, the walker waits (unchanged).
  (6) NEW, THE LEDGE HOLD: the switch on, on the plain, a full stick toward the 10 m step. The walker leaves its floor at
  the brink. In 500 steps its radius never falls more than 1 mm under its radius on the plain, and the suit pushes in
  every step after the brink. The model: no sink (the brink's step ends with no speed into the floor, and then the hold
  holds the whole pull).
  (7) NEW, THE HANDOVER (the advisor's finding: with the switch on, any loss of contact gives the stick to the suit). The
  switch on, 500 steps with a full stick: the walks of G-SLOPE 1–2 (`Slope` and `Cells`, 10 % and 30 %, down, up and
  along, at the walk and at the run) and the round crests of G-SLOPE 4 (ρ 10 m at both paces; ρ 3 m at the walk). The suit
  never pushes (exact), and every step starts on its floor, at 0.02 s and at 0.05 s. On the sharp crest (ρ 3 m at the
  run) the law throws the walker (`v²κ > g·cos θ`): a reading of the step at which the suit catches it and of how far it
  then stands over the crest's top.
  (8) THE SWITCH'S LANE, in the dot's input path: the first datagram notes the bit (no turn); a changed bit turns the
  suit over once; the same bit again changes nothing; two presses inside one lost datagram change nothing (exact);
  `adopt_pose` forgets the bit (the next read notes it); the tripwire (D-41) with the switch bit added to its exception
  passes.
- **G-IDENTICAL (§3.24 gate 4; the script changed before the run).** Walk (ticks 0–300), run (300–600), still (600–700),
  `Space` (700–760: jumps, the switch off), still (760–900), the switch bit set from tick 900 (the switch on), `Space`
  (900–950: the suit lifts), `W` (950–1 500: it flies), `Ctrl` (1 500–2 700: it lands), strafe (2 700–3 000). The pose
  is equal bit for bit on a star system's shard and on a planet's shard. The script did what it says: the suit does not
  push at ticks 100 and 730; the walker is over its floor at a tick in 700–760; the suit pushes at ticks 920 and 1 400,
  and not at 2 999; the walker is 5 m over its floor at 1 400 and on it at 2 999; its speed passes 5.9 m/s at 599.
- **The vd-core tests** of the new law and records name each branch (HR5's discipline). The coverage run is owed on the
  owner's word (B74).
- **The other gates in the touched crates** (G-LEGS, G-SUIT, G-SLOPE 1–7, G-FINAL, G-REST, S1.4–S1.6) run as targeted
  tests and pass as before. Two fixtures assumed the old suit and get the switch on, stated here: §3.24's case 3 (now
  G-SWITCH (3)) and G-SLOPE 7 (the suit lifts on a 0.01 up stick).

**What runs.** The targeted tests of vd-core, vd-sim (the walker, the movement and the slope tests), vd-client (the
input) and a build of the window (no window session). No suite, gate or coverage run (B74).

### 3.28 §3.27's run (2026-12-13, under PH30; targeted tests only, no suite, gate or coverage run)

**What was built.**
- `vd_core`: the suit's record (`occupant::Suit`: the rating, the switch, `pushes`, `push`, `turn_over`); the body's
  jump (`BodyRecord::jump_mps`, 2.906 m/s); the law's `feet_slide` and `jump_push`; the switch bit
  (`controls::SUIT_SWITCH_INDEX`, 3).
- vd-sim: the walker's step reads the suit's record, the jump and the slide (`stub::walker`); the input path reads the
  switch bit (`Walker::read_switch`); an arrival forgets the bit and keeps the switch (`Walker::arrive`).
- The client: `X` flips the switch bit; the ladder's swap is on `\`; the dev reset keeps the switch bit
  (`InputState::reset_held`).

**The gates.**
- **G-JUMP: PASS.** (a) The take-off speed is 2.906000 m/s (within 1 mm/s); the suit did not push. (c) Seven lift-offs in
  200 steps with the up stick held; the suit never pushed. (d) The walker with no suit jumped bit for bit the same. (e)
  The switch on: the suit pushed, and no jump was made.
  (b) The reading: the apex is 0.4848 m over the floor, and the touch is at step 33. ★ CORRECTED (the model only, after
  the run): the plan's model (0.398 m) integrated the flight wrongly. It took the pull off before the first move, and it
  left out the take-off step's own travel. The drive's free flight follows the closed form, so the apex is the take-off
  step's travel plus `v²/2g`: 0.0581 + 0.4267 = 0.4848 m. The reading matches this to the fourth decimal. At the game's
  0.05 s the derived apex is 0.145 + 0.427 = 0.572 m (★ MEASURED later: 0.5720 m, below): the one-step take-off's travel grows with the step
  (registered with the push-off's own time).
- **G-SLIDE: PASS.** (a) From 15 m/s the walker stopped after 16.986 m at step 153 (the model 16.98 m ±0.5 m); its feet
  slid for 54 steps. (b) In each step that slid, the legs' push was nought, and the brake matched `μ·N·dt` within
  0.0000 % (the print's four decimals). (c) The reading at 0.05 s: 16.551 m at step 61 (the model 16.55 m); 22 steps slid.
- **G-SWITCH: PASS.** (1) The fall lasted 72 steps. (2) The hover drifted at most 6.3 × 10⁻⁸ m in 60 s. (3) Both halves
  passed. (4) `Ctrl` from 5 m up touched the floor at step 23. (5) Passed. (6) The walker left the brink at step 202; it
  sank at most 7.6 × 10⁻⁷ m in 500 steps, and it flew on at 15.000 m/s. (7) 54 walks at 0.02 s and 0.05 s: every step
  started on its floor, and the suit never pushed. The reading on the sharp crest: at 0.02 s the suit caught the walker
  at step 136 (the step at which G-SLOPE 4's law throws it), 0.76 mm over the plain's radius and 8.4 mm over the floor;
  by step 500, under the boost's ramp, it stood 0.96 m under the plain's radius and 808 m over the falling ground. At
  0.05 s it was caught at step 58, 0.19 m under the plain's radius and 0.11 m over the floor. (8) The switch's lane
  passed every clause.
- **G-IDENTICAL: PASS.** The new script flew bit for bit on a star system's shard and on a planet's shard; every check of
  the script passed (the jump at 700–760 with the switch off, the lift at 920, the flight at 1 400, the landing at 2 999).
- **The older gates in the touched crates: PASS.** G-LEGS (1.4 m/s at step 24, 6 m/s at step 100), G-SUIT (15 m/s at
  step 15, 500 m/s at step 500, the stop 15 steps after the release, as S1.6's run), G-SLOPE 1–7, G-FINAL and the rest:
  vd-sim's library tests 747 passed, 7 ignored; vd-core's 413 passed.
- **vd-client's library tests: 572 passed, 1 FAILED, not by this build.** The failing test is the water sheet's
  (`chunks::tests::the_sheet_stands_on_the_grounds_own_triangles_and_cuts_only_the_deep_floor`): its glint's slope
  variance reads 0.003 at every point, where the test asks the open sea's 7 m/s. The sheet now reads the calm river wind
  of the terrain track's shelter law (B348–B349). This build changes in vd-client only the dev reset's input. It is
  registered for the terrain track; this track does not change it.
- **The format check passed** on the four touched crates. **Clippy** (`-D warnings`, `--no-deps`) passed on vd-core,
  vd-sim and vd-client's library. It stops on lints in files this build does not touch: vd-client's tests (`chunks.rs`,
  `ecotone.rs`, `waves.rs`), vd-client-render's library (`try_trees.rs`) and, in a run with the dependencies,
  vd-terrain (`artifact.rs`, `plants`). These lints came with the remote `perf`; they are registered for the terrain
  track.

**Clauses ADDED after this run (a review's finding; each written here before its own run).**
- **The switch through the wait (G-FINAL 3 and G-FINAL 11).** The question: does a walker that waits for its final
  ground (PH22) or for the ground that comes (PH24) ask its suit before the wait ends? If it does, the suit sees no floor
  and sets the switch on, and a player who logs in on the home planet's floor cannot jump. The clauses, exact (no
  tolerance): through every step of the wait the switch is unset (`engaged == None`); at the first step on final ground
  it is set from the contact — off on the floor (G-FINAL 3 at 0 m, G-FINAL 11), on at 3 m over it (G-FINAL 3).
- **The take-off at the game's step (G-JUMP (f)).** At 0.05 s the take-off speed is the body's 2.906 m/s within 1 mm/s
  (the one-step law gives it at any step). The apex is a reading (the derived 0.572 m).
- **Their run: PASS.** G-FINAL 3: the switch unset through 120 steps of waiting at 0 m and at 3 m; at the first step on
  final ground off at 0 m and on at 3 m (there the suit holds the walker 3.000 m over its floor). G-FINAL 11: unset
  through the 120 steps while the ground came and the 60 steps while it was not final; off at the first step on its
  floor. G-JUMP (f): the take-off 2.906000 m/s; the apex 0.5720 m (the derived 0.572 m; now a MEASURED reading). The
  reading's text in G-JUMP (b) now names the corrected model (0.4848 m), not the plan's first 0.398 m.

**What stays owed.** HR5's coverage of the new law and records (the unit tests name each branch); the cluster gates; a
window session to judge the jump, the switch and the slide by play (on the owner's word).

### 3.29 S1.9 part 1: the gap by the law (2026-12-13; written before the build and before any run)

**The owner's word.** "Let's skip window. Proceed with 1.9, but please make sure that you understand the seamless
requirements from the ground laws. Also the code that transfer from one realm to another was already built and I tested
it awhile ago, I traveled from the planet into the galaxy and all worked quite fine. Did we miss something there? Can you
pelase check and report what's missing?" The window session is skipped. Each choice below is the track's decision under
PH30.

**The seamless requirements that bind this part.**
- PLAN.md: every transition is seamless (no reconnect, no loading screen); P2's POSE-CONTINUITY, NO-VANISH and
  INPUT-CONSERVATION.
- M-A (2026-08-27): a transfer never changes a speed; a jump is a seam.
- PH-Q6: the record carries its tick; the destination advances the body from that tick to its own tick with ITS OWN law,
  the ordinary step, once for each tick of the gap, through an injected function. The owner's condition: the crossing is
  believable and seamless, and G-SEAM binds.
- PH16 (§3.9 as PH16 rewrote it): inside a realm only that realm's pull acts; the step at an edge is the pull that the
  inner realm does not count, and the speed's step at a crossing is at most that step times the gap, plus 2 nm/s.

**What the check found (reported to the owner on 2026-12-13).** The crossing's machinery works: the targeted crossing
tests pass at `ae1cb2d8` (the two red tests of `frame_conversion_e2e` are red on the remote `perf` too). But the law does
not cross with the body:
1. **The source ships a walker one tick old.** The flush is answered in the inbound, before this tick's walker step, and
   the pose is stamped with this tick. Example: at the suit's boost (500 m/s) the destination gets the walker 10 m behind
   its true place; at a walk, 28 mm. A hull's flush is not old: the book's pass runs before the inbound.
2. **The destination does not step the gap by its law.** A hull goes on a straight line with no pull
   (`StampedPose::advanced_ballistic`); a walker is not stepped until its next stick.
3. **An arrival with no stick hangs.** The arrival drops the held stick (`Dot::adopt_pose`), so the walker is not stepped:
   a faller stops in the air.
4. **(Older than S1.9; registered, not cured here.)** A walker is stepped once a local tick, also where the universe's
   tick jumps by two or stands still.

**The design of part 1.** No new data crosses a realm boundary, and no wire arm changes.
1. **The source ships the walker after its step.** The inbound puts an occupant's flush on a due list
   (`PendingFlushes`'s second field). A new system, `saga_arms::ship_due_flushes`, runs right after the walker step of
   the same tick and ships it. A flush refused as stale is kept for the retry as today (`flush_kept`). A hull's flush does
   not change.
2. **★ THE HOLD RULE: during a hand-over a walker's own push holds its speed.** This AMENDS the design's §11, which PH-Q6
   accepted ("the body's own push is zero over the gap on both sides"), for a walker only:
   - The suit, where it pushes, pushes toward the walker's own velocity: its software holds the pull only
     (`Suit::hold`).
   - The legs, on the floor, push toward the walker's own velocity along the floor: they hold the slope only.
   - The jump never fires. Where the feet slide, the floor's friction brakes as always. A walker whose suit is off falls in
     the air by the law.
   - At the source: from the shipped flush while the walker's crossing stays in flight (`RequestInFlight`). A commit or
     an abort clears the latch, and the hold ends.
   - At the destination: from the arrival until the first stick that the destination applies.
   - A hull keeps its nought push on both sides (unchanged): its drive comes from its own shard.
   - **Why not the nought push for a walker.** A suit that holds a hovering walker stops: the walker drops 0.78 m/s and
     3 cm in a gap of 4 ticks of 0.02 s, and 3.9 m/s and 0.78 m in 20 ticks.
   - **Why not a still stick.** The software brakes a moving walker: 0.24 m/s at a walk and 4 m/s at the suit's cruise,
     in 4 ticks of 0.02 s.
   - **Why not the held stick.** The destination does not hold the stick; it can cross only as new data (SL6).
   - **The cost.** The stick waits for the gap. A walker that speeds up or turns at the moment of its crossing does not
     speed up or turn over the gap: at most the rating times the gap (0.24 m/s for the legs and 4 m/s for the suit, in 4
     ticks of 0.02 s). A walker at a steady speed (a walk, a run, a cruise, a hover) crosses with no step.
3. **The destination steps a walker over the gap.** At its first step after an arrival the walker takes one ordinary step
   for each tick from its record's tick to the realm's tick, each at its own two instants, by the realm's own law. The
   steps of the gap hold. The last step holds, or it reads a stick that came before it.
   - A record whose tick is after the realm's tick is not stepped, and it is counted (`arrival_ahead`).
   - A gap longer than the ledger's window (`placement_window_ticks`: every instant that a lane can still ask for; at
     least one second of ticks in the game) is refused: the walker takes the one ordinary step of the tick, and the
     refusal is counted (`arrival_gap_refused`).
4. **The destination steps a hull over the gap.** The destination adopts a hull at its flushed record, not on a straight
   line. A new system, `placement::live_arrivals`, runs right after the inbound. It steps each new arrival from its
   record's tick to the tick of the book's last pass through the book's own step (`step_driven_child`: the body of
   `advance_all_in`'s loop, made one function). So the catch-up is bit for bit the pass that the destination would have
   made. Then the system writes the region's centre, the facing and the berth row. The bound and the counters are the
   walker's.
5. **The counters.** `arrival_gap_ticks_max` (the longest gap stepped), `arrival_ahead`, `arrival_gap_refused`.
6. **The fence (SL4).** `catch_up_arrivals`, `step_driven_child` and `live_arrivals` join the law's fenced names, with the
   planted control. `adopt_arrival` (the hull's adoption at its record) stays outside the fence, because the exterior's
   arm calls it.

**Example.** A player cruises in the suit at 15 m/s out of a hull's realm into the home planet's realm. The hull's shard
steps the player at tick N and then ships the player's record, stamped N. From the flush it holds the player's speed until
the crossing commits. The planet's shard takes the record at N + 4 and steps the player four times by its own field and
turn, at the instants N to N + 4, the suit holding the speed. The player cruises on at 15 m/s with no hitch.

**The gates (each tolerance written here before its run; PH-Q14).**
- **G-SEAM-GAP 1 (a hull, the book).** A hull adopted at its record of tick F and caught up to F + k equals, bit for bit,
  the same hull stepped by the book's own passes from F to F + k (k = 1, 4, 10; the home planet's field and turn, in
  the air). One more pass of both: equal again. **The control:** a straight line from F (no pull) misses the caught-up
  speed by `g·k·dt` within 1 %.
- **G-SEAM-GAP 2 (a walker, the catch-up's mechanics).** Through `step_walkers`: an arrival of tick N in a realm at tick
  N + k takes k steps (k = 0, 3, 9), and its state equals, bit for bit, a reference walker stepped by the hold at the same
  instants. Its stamp is N + k. `arrival_gap_ticks_max` reads k.
- **G-SEAM-GAP 3 (the flush's instant).** The shipped pose is stamped N, and it equals, bit for bit, the walker's state
  after its own step at N. **The control:** the walker's state before that step differs from the shipped place by the
  step's own travel.
- **G-SEAM-GAP 4 (the bound and the future).** An arrival whose record is older than the window takes one step, and
  `arrival_gap_refused` reads 1. An arrival whose record is after the realm's tick takes no step, and `arrival_ahead`
  reads 1. Both are exact.
- **G-SEAM (the hand-over, through the real flow).** Walker A walks on without a crossing for N + k ticks. Walker B is
  the same walker on a source rig; at tick N the source takes the flush (the real `FlushSource`), and a destination rig
  with the same field, turn and ground takes the shipped record (`OpenInputSlot`, the directory's head, the crossing, the
  promote at N + k with the stick). Three cases, each from a steady state: a walk on the floor (the switch off), a
  hover (the switch on, a still stick), and a cruise at 15 m/s (the switch on). **The tolerance:** the same field on both
  sides, so the uncounted pull is nought; the speed's step at most `k × 1 µm/s² × dt` (one unit of the drive's grid in
  each step) plus 2 nm/s; the place's step at most `½ × k² × 1 µm/s² × dt²` plus one rounding of the place grid on each
  side (1 µm). For the cruise the level frame turns under the walker over the gap: its tolerance adds `v²/r × k × dt` to
  the speed and `½ × v²/r × (k × dt)²` to the place (`r` the walker's distance from the centre; 2.8 × 10⁻⁶ m/s for
  k = 4). The source's own steps from N + 1 to N + k meet the same tolerance against A. **The control:** the still stick
  (the destination brakes) fails the walk and the cruise.
  - **Added before the run (2026-12-14, the gates' code written, nothing run).** The gaps are k = 2, 4 and 10 ticks
    (the crossing reaches the destination at N + 1, the promote at N + k). The destination meets the tolerance at its
    promote AND for the twenty steps after it, with the walker's stick. The source's latch is planted at N (the
    containment's own latch, as the crossing tests plant it), and its input stops after N (the gateway froze it). The
    control's still stick comes with the promote, at k = 4. G-SEAM-GAP 1 runs in `stub::drive`'s tests; G-SEAM-GAP 2–4,
    G-SEAM and the fall's reading in `stub::tests::walker::seam`. The catch-up's edges (a hull that comes to rest during
    its gap, a record ahead, a gap past the bound, an arrival at rest before its catch-up) have an exact test beside
    G-SEAM-GAP 1.
- **The fall (a READING in part 1).** A walker whose switch is off falls through the crossing. The destination gives it
  the login suit, whose first step sets the switch on in the air: the reading's model is a speed step of `g·k·dt`. Part
  2 (the records cross, SL6) makes it a gate.
- **The tests that this part changes, named before the run.**
  - `crossing::flush_source_ships_the_held_dots_pose`, part (b): the shipped pose is the walker's state after its step in
    the flush's tick.
  - `movement::a_departing_walker_stands_and_an_arrival_drops_the_held_stick`: an arrival is stepped by the hold.
  - `containment::a_realm_adopts_an_arriving_exterior_acks_its_promote_and_releases_it_at_the_demote`: the centre and the
    berth stay at 310 m (two steps in the vacuum); the facing is the arrival's attitude turned by its spin over the gap
    (0.6 rad + 2 × 0.05 s × 0.25 rad/s about y), within two half steps of the record's grid (2 × 2⁻³¹) in each component.
  - The crossing e2e binaries (`crossing_e2e`, `crossing_nesting_e2e`, `crossing_same_node_e2e`, `hull_crossing_e2e`,
    `p2_transfer_gates`): no assertion pins an arrival's place or speed; the prediction is that all pass.
- **Also run:** the fence (`crate_isolation`), vd-sim's and vd-core's library tests, fmt and clippy on the touched crates.

**Registered (not built in part 1).**
- The records cross in part 2 (the SL6 ask: the body and the suit records in the crossing's existing state bytes, about
  36 bytes once a crossing; the size is to be measured first). Until then an arrival takes the login records, and the
  owner's PH-Q6 example (a crew member who jumps from a hovering hull's ramp) is NOT seamless: the faller's new suit
  switches on in the air.
- A hull's own push is nought over the gap on both sides (§11 unchanged for a hull): a hull that holds itself against
  the pull drops by `g × gap` over the gap (0.78 m/s for 4 ticks of 0.02 s at the home planet's surface). Its cure needs
  the hull's drive across the gap, an SL6 question for part 2.
- The source's Ghost stands frozen between the demote and the promote; the client fills the hole.
- The gap's length in the cluster: NOT MEASURED.
- An arrival from another frame whose record is older than the window loses its gap.
- The orphan re-home's new dot is not an arrival.
- Finding 4 (a walker stepped once a local tick).
- An arrival over ground that is not held waits frozen. (CORRECTED by §3.30: `readvance_dots` carries it on a straight line
  with no pull, and its gap is never stepped by the law.)
- An arrival before the realm's first pass is not caught up.
- A stick that comes between the adoption and the promote acts from the promote (a latency of that time).
- An arrival whose record is ahead keeps its state, and the next tick's step treats it as the state of the tick before.
- The ghost band reads `VD_SPEED` (part 3).
- `transient.rs:239–240` (loose things re-advanced with no pull) moves to S1.8.

### 3.30 S1.9 part 1's first run (2026-12-14; the tolerances of §3.29, unchanged)

**The run.** `cargo test -p vd-sim --lib -- g_seam_gap_1 the_catch_up_rests_an_arrival` (the drive's two tests) and
`cargo test -p vd-sim --lib -- stub::tests::walker::seam`.

**The results.**
- **G-SEAM-GAP 1 (a hull, the book): PASS**, bit for bit at k = 1, 4 and 10, and after one more pass. The control: the
  straight line misses the caught-up speed by 0.196239, 0.784955 and 1.962388 m/s; the model `g·k·dt` gives 0.196360,
  0.785440 and 1.963600 m/s (within 0.07 %).
- **The catch-up's edges** (the exact test beside GAP 1): PASS.
- **G-SEAM-GAP 2: PASS** (the cruise and the walk; k = 0, 3 and 9).
- **G-SEAM-GAP 3: PASS.** The control: the walker's state before the step stands one step's travel from the shipped
  place: 0.300000 m in the cruise and 0.028000 m in the walk.
- **G-SEAM-GAP 4: PASS.**
- **The fall** (a reading, k = 4): the speed's step at the promote 0.4065 m/s and the place's step 0.0197 m; the model
  `g·k·dt` gives 0.7856 m/s. The model is wrong; the cause is in "The readings after the review" below.
- **G-SEAM: FAILED in the cruise.** The walk and the hover pass.

| G-SEAM case | k | the destination (m/s; m) | the source (m/s; m) | the tolerance (m/s; m) | verdict |
|---|---|---|---|---|---|
| a walk, the switch off | 2 | 0; 0 | 0; 0 | 4.200 × 10⁻⁸; 1.001 × 10⁻⁶ | PASS |
| a walk, the switch off | 4 | 0; 0 | 2.0 × 10⁻⁸; 0 | 8.200 × 10⁻⁸; 1.003 × 10⁻⁶ | PASS |
| a walk, the switch off | 10 | 0; 0 | 6.0 × 10⁻⁸; 0 | 2.020 × 10⁻⁷; 1.020 × 10⁻⁶ | PASS |
| a hover, the switch on | 2 | 0; 0 | 2.0 × 10⁻⁸; 0 | 4.200 × 10⁻⁸; 1.001 × 10⁻⁶ | PASS |
| a hover, the switch on | 4 | 0; 0 | 2.0 × 10⁻⁸; 0 | 8.200 × 10⁻⁸; 1.003 × 10⁻⁶ | PASS |
| a hover, the switch on | 10 | 0; 0 | 6.0 × 10⁻⁸; 0 | 2.020 × 10⁻⁷; 1.020 × 10⁻⁶ | PASS |
| a cruise at 15 m/s, the switch on | 2 | 0; 0 | **1.994 × 10⁻⁶**; 0 | 1.460 × 10⁻⁶; 1.029 × 10⁻⁶ | **FAILED** |
| a cruise at 15 m/s, the switch on | 4 | 0; 0 | **4.017 × 10⁻⁶**; 0 | 2.919 × 10⁻⁶; 1.117 × 10⁻⁶ | **FAILED** |
| a cruise at 15 m/s, the switch on | 10 | 0; 0 | **1.006 × 10⁻⁵**; 0 | 7.294 × 10⁻⁶; 1.729 × 10⁻⁶ | **FAILED** |

- The gate stopped at its first failure (the cruise at k = 2). The cruise's rows at k = 4 and 10 and the control come
  from a reading that called the gate's own function (`hand_over`) after the run. The reading's code is removed.
- **The control** (a still stick at the promote, k = 4): the walk 0.0600 m/s and 1.20 mm, the cruise 0.980 m/s and
  9.80 mm. Both are past the tolerance, as the control must be.

**The cause (measured).** The stick waits for the gap. The gateway freezes the source's input at the freeze and buffers
the player's inputs for the destination, which gets them at the commit (INPUT-CONSERVATION). Over the gap the suit's hold
keeps the walker's velocity on a straight line. Walker A, which never crossed, follows its stick, and the stick's target
turns with A's facing. The facing turns in two parts:
1. **The level's turn** under the walker, `v/r`. The tolerance counts it.
2. **The facing's twist about the up.** The facing is `orient_in_frame` (the shortest arc from the realm's +Y, then the
   yaw), so a walker with a fixed yaw does not walk a great circle. Its heading turns by `tan(α/2)·v⊥/r`, where α is the
   walker's angle from the realm's +Y and `v⊥` is its speed across the +Y meridian. **The tolerance does not count
   it.**

The readings (the cruise at +X, along −Z, k = 4):
- A's velocity turns by 1.0 × 10⁻⁶ m/s each tick, in two equal parts: −7.14 × 10⁻⁷ along the up and −7.00 × 10⁻⁷ to the
  side (`v²/r·dt` = 7.09 × 10⁻⁷).
- A's forward's y falls by 4.73 × 10⁻⁸ each tick (0.3 m ÷ r).
- The source's step after j ticks is j times A's own step: 9.90 × 10⁻⁷, 1.994 × 10⁻⁶, 3.013 × 10⁻⁶ and
  4.017 × 10⁻⁶ m/s at j = 1 to 4.

The discriminating readings (the source's step ÷ `v²/r·k·dt`, at k = 2 and k = 10):

| the place, the heading | the ratio | the model `√(1 + τ²)`, `τ = tan(α/2)·v⊥/v` |
|---|---|---|
| +X, along −Z (the gate's case) | 1.406; 1.418 | √2 = 1.414 |
| +X, along −Y (the +Y meridian; the strafe stick) | 1.015; 1.007 | 1 |
| 135° from +Y, along −Z | 2.619; 2.615 | √(1 + tan² 67.5°) = 2.613 |
| 135° from +Y, along the meridian (the strafe stick) | 1.007; 1.003 | 1 |

- **The legs.** On a floor the legs follow the level's turn, because the floor's contact lays the velocity on the floor
  at each step. They do not follow the twist. The walk's source steps are the twist alone: 6.0 × 10⁻⁸ m/s at k = 10,
  against `v²/r·k·dt` = 6.2 × 10⁻⁸. At 1.4 m/s it stays under the drive's grid term. At a run (6 m/s) it does not: the
  prediction is 2.3 × 10⁻⁷ m/s at k = 2, against the walk's 4.2 × 10⁻⁸. (The gate has no run case.)

**The picture has no jump (measured after the run, with a reading that called the gate's flow).** The destination's
state at its promote equals, bit for bit, one ordinary stick step from the source's last row (B at N + k − 1), in all
nine cases (the walk, the hover and the cruise, at k = 2, 4 and 10). So the player sees one lawful path: the source's held
rows, which are the destination's own catch-up, and then the destination's step with the stick. The cruise's speed step
at the promote, past A's own step, is the suit steering back to the turned target within its rating: 9.9 × 10⁻⁷,
3.0 × 10⁻⁶ and 9.1 × 10⁻⁶ m/s at k = 2, 4 and 10 (at k = 10 that is 4.5 × 10⁻⁴ m/s², against the suit's 50 m/s²). The
walk and the hover step 0 to 6 × 10⁻⁸ m/s there. This is the hold rule's stated cost (§3.29 item 2): the stick waits
for the gap. The facing was not in this reading; it was read after the review (below): within 7.7 × 10⁻²² rad.

**Why the destination's rows read exactly nought.** The destination's last catch-up step applies the stick that comes
with the promote. One step of the suit at a stick reaches its target on the drive's grid, so it cancels the gap's turn
at once, and the place's difference stays under the 1 µm grid. So the destination's clause does not show the hold's
fidelity. G-SEAM-GAP 2 shows it: the catch-up equals the hold's reference, bit for bit.

**The worst case** (the suit's boost, 500 m/s; `v²/r` = 0.0394 m/s² at the home planet's surface):
- At k = 10 (0.2 s): the level's turn 7.9 × 10⁻³ m/s; with the twist at the gate's place (√2), 1.1 × 10⁻² m/s.
- At the window's edge (52 ticks, 1.04 s): 4.1 × 10⁻² m/s; at the gate's place 5.8 × 10⁻² m/s; at 135° from +Y
  0.11 m/s. Near the realm's −Y the twist has no bound (the facing's singular point).
- The place: the hold's straight line leaves the level by `½·v²/r·t²`: 0.8 mm at k = 10 and 2.1 cm at the window's
  edge. PH28 says that the engaged suit holds the walker's level; the hold does not.

**What was NOT done (PH-Q14).**
- The tolerance is NOT widened, and the turn term is NOT multiplied by √2.
- The case is NOT moved to a heading along the meridian.
- The hold is NOT changed to turn with the facing. That needs new walker state and changes G-SEAM-GAP 2's reference.
- The gap does NOT follow a held stick. A stick that changes in the gap would then make a jump at the promote: the
  destination would apply the new stick over the whole gap while the source showed the old one (up to the rating times
  the gap: 3 m/s for the suit in 3 ticks of 0.02 s).
- Each of these is the owner's choice.

**A tolerance that counts the twist (an option for the owner; NOT RULED; ★ NOT RECOMMENDED after the review).** Each
moving case would add the turn that the hold does not follow:
- The suit in the air: `√(1 + τ²)·v²/r·k·dt` to the speed and `½·√(1 + τ²)·v²/r·(k·dt)²` to the place.
- The legs on a floor: `τ·v²/r·k·dt` and `½·τ·v²/r·(k·dt)²`.
- `τ = tan(α/2)·v⊥/v`. At the gate's place τ = 1.
- **Why it is not recommended.** The allowance depends on the place: τ reads the walker's angle from the realm's +Y. It
  has no bound near the realm's −Y, so there the gate cannot fail. It is a widening fitted to a registered defect.

**CORRECTED after the run** (the gate's code; its cases and tolerances unchanged):
1. G-SEAM computes every row before it asserts, so one run shows every row and the control.
2. **G-SEAM-PICTURE (a new exact gate, added after the first run; its tolerance written here before its run):** the
   destination's state at its promote equals, bit for bit, one ordinary stick step from the source's last row (the
   three cases, k = 2, 4 and 10). The gate compares the place's cell and offset, the velocity and the up, bit for bit,
   and the suit's fire and switch. It does not compare the facing: the adoption derives the look's angles from the
   facing again (an older rule that part 1 does not change). This is M-A's seam itself.

**Registered.**
- **The facing's twist** (`orient_in_frame`, the shortest arc from the realm's +Y): a walker with a fixed yaw does not
  walk a great circle; its heading turns by `tan(α/2)·v⊥/r`, with no bound near the realm's −Y. It acts at every walker
  step, not only at a crossing (measured after the review: 16.3°/s at a walk 10 m from the realm's −Y point). Not cured
  here.
- **An arrival over a realm that holds no ground yet** (corrects the item "an arrival over ground that is not held waits
  frozen"): its first step is refused, and `step_walkers` clears `catches_up` before the loop, so its gap is never
  stepped by the law. Each tick `readvance_dots` carries it on a straight line with no pull until the ground comes.
- **The source's fresh stamps.** At HEAD a latched walker with a held stick is stepped and stamped each tick, as before
  part 1. Part 1 adds a walker with no stick, from the flush to the commit. `readvance_dots` freezes a latched dot's
  stamp because a fresh source row can make the client's track flip between the two spaces in the saga's tail. The
  crossing e2e binaries are the check.

**The second run (after the corrections, 2026-12-14).**
- G-SEAM-GAP 1, the catch-up's edges, G-SEAM-GAP 2, 3 and 4 and the fall's reading: as in the first run.
- **G-SEAM-PICTURE: PASS**, bit for bit, in all nine cases.
- **G-SEAM: FAILED**, with exactly the three cruise rows of the table. Its control, now inside the gate: the walk
  6.000 × 10⁻² m/s and the cruise 9.802 × 10⁻¹ m/s, against 8.200 × 10⁻⁸ and 2.919 × 10⁻⁶ (both past the tolerance).
- **The three tests named before the run, CORRECTED as §3.29 named them, then PASS:**
  - `crossing::flush_source_ships_the_held_dots_pose`, part (b): it expects the walker's state after its step in the
    flush's tick; the control (that state differs from the state before the step) holds.
  - `movement::a_departing_walker_stands_and_an_arrival_drops_the_held_stick`: it passed unchanged, because the rig's
    clock stands at its tick, so the arrival's gap is nought ticks. Its message ("no stick, no step") gave the wrong
    reason and is corrected. A check is added: on the next tick the arrival takes one step by the hold (the speed
    held, the place moved).
  - `containment::a_realm_adopts_an_arriving_exterior_acks_its_promote_and_releases_it_at_the_demote`: the centre and
    the berth stay at 310 m; the facing reads sin(0.3125) = 0.30744 in y (0.6 rad + 2 × 0.05 s × 0.25 rad/s), within
    2 × 2⁻³¹ in each component.
- **The fence (`crate_isolation`): FAILED in its first run** on a comment in `exterior.rs` that named
  `placement::live_arrivals`. CORRECTED (the comment reworded); then 7 of 7 PASS.
- **The crossing e2e binaries: PASS** (`crossing_e2e` 7, `crossing_nesting_e2e` 2, `crossing_same_node_e2e` 3,
  `hull_crossing_e2e` 1, `p2_transfer_gates` 8), as predicted.
- **vd-core's library: 414 passed. vd-sim's library: 754 passed, 7 ignored, 1 failed** (G-SEAM, above).
- **fmt:** applied to the five files of this change that it named; then clean. **clippy** (`-D warnings`, all
  targets) on vd-core and vd-sim: clean, after one `needless_borrow` in `seam.rs` was cured. On vd-tests it stops in
  `vd-connection-plane` (`gateway/artifact.rs:1112` and `:1410`, two `type_complexity` lints in a file that this change
  does not touch).
- **After fmt and the clippy cure** (the same day): the seam module, the drive's two tests, the three named tests and the
  fence again: as above (G-SEAM's three cruise rows red, every other test passes; the fence 7 of 7).

**The readings after the review (2026-12-14).** Temporary reading code called the gates' own flow; it is removed.
- **The facing at the promote.** The destination's facing against one ordinary stick step from the source's last row:
  the hover bit for bit; the walk 3.0 × 10⁻²³ rad (the yaw 2.6 × 10⁻²³ rad); the cruise 4.8 × 10⁻²² to 7.7 × 10⁻²² rad
  (the pitch 4.4 × 10⁻²² rad). It is not bit for bit, because the adoption derives the look's angles again. So the
  picture has no jump in the facing either, to the rounding of the angles.
- **The cruise along the +Y meridian** (the strafe stick at the gate's place, where the twist is nought), against
  G-SEAM's tolerance as written: the source 1.440 × 10⁻⁶, 2.860 × 10⁻⁶ and 7.140 × 10⁻⁶ m/s against 1.460 × 10⁻⁶,
  2.919 × 10⁻⁶ and 7.294 × 10⁻⁶ m/s at k = 2, 4 and 10; the destination and the place 0. All within. So the tolerance
  as written fails only where the twist acts.
- **The fall's cause (FOUND; tick by tick, k = 4).**
  1. The jump leaves the floor at 2.906 m/s at N − 5. A then slows by 0.19784 m/s each tick (the pull at the place is
     9.892 m/s²). At N, A and the record rise at 1.917 m/s.
  2. From its arrival (N + 1) to its promote (N + 4) the destination's dot does not simulate. It stands at the record's
     state.
  3. At the promote it steps the gap. The login suit's first step sets the switch on in the air, and three Hold steps
     keep 1.917 m/s.
  4. The last step reads the still stick that came with the promote. With the switch on, a still stick holds still
     (PH28): the suit brakes at its full rating, 1.0 m/s in one step, and the pull adds 0.198 m/s. The destination reads
     0.719 m/s up against A's 1.125 m/s. The step is 1.0 + 0.198 − 4 × 0.198 = 0.406 m/s, exact to five digits.
  5. From N + 5 the destination hovers at 0 m/s. A rises on and then falls.
  - The model `g·k·dt` counted only the hold, so it was wrong. The catch-up has no fault here. For a player: a walker who
    crosses in a jump with its switch off stops in the air at the destination and hovers. Part 2 cures it (the switch
    crosses with the records).
- **The twist's size.** A walk at 1.4 m/s with a still look, on the plain. Against a facing carried by the smallest
  turn of the up, the facing turns by:
  - 2.2 × 10⁻⁷ rad/s at the gate's place;
  - 2.8 × 10⁻³ rad/s (0.16°/s) at 1 km from the realm's −Y point;
  - 2.8 × 10⁻² rad/s (1.6°/s) at 100 m;
  - 0.28 rad/s (16.3°/s) at 10 m.
  The model `tan(α/2)·v⊥/r` (about `2v/d` at `d` metres from −Y) gives the same. A player who walks near that point of a
  planet turns by itself.
- **`frame_conversion_e2e` after part 1** (the chord-error test skipped: it walks every orbital mover over sixteen
  seeds and reads no walker code; a full run of the binary was stopped after 15 minutes in that test, and at HEAD it
  also ran past 60 s): 16 passed, 2 failed. The two are the tests that are red at HEAD and on the remote `perf`, with
  the same messages and the same numbers.

**G-IDENTICAL for the hand-over (HR4; added after the review, 2026-12-14; its tolerance written here before its run).**
Part 1 had no G-IDENTICAL: the walker's G-IDENTICAL (§3.24 gate 4) flies no crossing, and every rig of G-SEAM's flow
stood on a planet's shard.
- **The gate.** G-SEAM's flow, with the source, the destination and the reference walker all on a star system's shard,
  equals, byte for byte, the same flow on planets' shards. It compares every tick: the source's walker from N to the
  promote, and the destination's walker from the promote to twenty ticks after it. It compares the place's cell and
  offset, the velocity, the facing, the up, the suit's fire and the switch. G-SEAM's three cases, at k = 4.
- **The hull.** `live_arrivals` runs in the one common schedule of every shard kind (`register.rs`). G-SEAM-GAP 1
  proves that its catch-up equals the book's own passes, bit for bit, and S1.4's G-IDENTICAL proves those passes equal
  on two kinds. That is an argument, not a measurement: a hull's hand-over through the real flow on two kinds is OWED.
- **The run: PASS**, byte for byte, in the three cases (26 rows each: the source at N and over the gap, then the
  destination from the promote). `hand_over` now takes the shard's kind (`hand_over_on`) and keeps its rows; G-SEAM's
  nine rows are unchanged by that change. fmt is clean, and clippy (`-D warnings`, all targets) on vd-sim is clean.

**What the twist does in the game (read after the review).**
- **The window's camera does not twist.** It builds its frame once, at the scene swap, from the facing that the shard
  delivers (`client-render/src/lib.rs`, the swap's up and the look's angles by `frame_from_up`). After that it does not
  follow the up: its forward is `forward_in_frame(cam.up, cam.yaw, cam.pitch)` with the swap's up. The shard's facing
  rebuilds its frame from the up at every step. So near the realm's −Y point the walk turns away from where the eye
  looks: `W` leads the walker sideways while the view stays still. (The pilot capture view draws the shard's facing, so
  there the view turns.)
- **Where the point is.** The game's ground reads the realm's direction straight into the terrain's cube face
  (`bins/src/ground.rs`), and the terrain's pole is Z (`vd_recipe::height::POLE_AXIS`). So on the home planet the
  realm's −Y point is on the equator at 90° W, about 2 100 km from the future spaceport (B254).

**The options for the owner (NOT RULED).** Part 2 waits for the SL6 word in any case, so the choice is about the gap
until then.
1. **★ Recommended: cure the twist now, while the SL6 answer is open, and keep G-SEAM's tolerance as written.** The
   walker's facing is carried from step to step by the smallest turn of the up, so a still look walks a great circle,
   and no point of a planet turns the walk away from the view.
   - This changes no tolerance, so PH-Q14 needs no ruling; under PH30 it is the next slice.
   - The price: the shard only. The dot gains a carried frame; no new data crosses (the facing crosses already); the
     look's angles count from the carried frame. `Dot::face` changes: that is the 2026-08-21 boarding fix ("two stores
     of one truth"), so its test, `crossing::an_arriving_crossing_keeps_the_facing_the_conversion_computed`, is the
     cure's control. The window's camera needs no change (it does not twist); the two agree to the up's own change.
   - **The prediction (written before that run):** G-SEAM passes with its tolerance as written, as along the meridian
     (where the margin is only 1.4–2.1 %). It is a prediction, not a result.
   - G-SEAM stays red until then, so a commit now carries one red test in vd-sim's library.
2. **Count the twist in the tolerance** (the formula above). Not recommended: the allowance depends on the place and has
   no bound near −Y.

### 3.31 S1.9 part 2: the records cross; the facing and the hold follow the level (2026-12-14; PH32; written before the build and before any run)

**The owner's word (PH32).** "Commit before you proceed. 1. … shard should not give the suit to a player … if player
jumps from the hull with suit on, but it was not switched on and player didn't press space, then player should just
fall. 2. We definitely need to fix this. 3. … if it's a problem and we are don't building the sim, but fixing the law to
make proper calculations, do it." The commit is `70d877c3` (local). Each choice below is the track's decision under PH30.

**What this part cures.**
1. **The suit is the player's own item.** A shard never gives one. Three places gave a login suit (PH32's check): the
   crossing's input slot, the re-home's orphan and the login. A walker that crosses in a fall with its switch off
   hovers at the destination (§3.30, the fall's cause).
2. **The twist.** Near the realm's −Y point of each planet a walk with a still look turns by itself (§3.30: 16.3°/s at
   10 m).
3. **The hold's turn.** Over a hand-over the suit's hold flies straight, while the stick's target follows the level
   (§3.30: the cruise's step over the gap, 7.14 µm/s at 15 m/s and ten ticks).
4. **The pitch at an arrival (PH32).** The destination takes the walker's up from the crossed facing, which is the
   head's up for a pitched look. The first step levels the look: the forward turns 0.535 rad for a look pitched 0.4 rad
   (measured on `70d877c3`).

**The design.** No new wire arm. No tolerance of an older gate changes.
1. **The facing is carried by the smallest turn of the up (cure 2).**
   - A new pure function, `vd_core::kinematics::twist_between(from, to)`: the turn about the new up that the frame of
     `frame_from_up` adds when the up moves from `from` to `to`. It is `2·atan2(q.y, q.w)` with
     `q = frame_from_up(to)⁻¹ · frame_from_up(from)`, and it has no branch.
   - The identity: `frame_from_up(to) · Ry(twist_between(from, to)) = carry(from, to) · frame_from_up(from)`, where
     `carry` is the smallest turn from `from` to `to` (item 3). The reason: `q` is a turn about `+Y` (the twist) after a
     turn about a level axis (the swing), and the twist's half angle is `atan2(q.y, q.w)`.
   - At the end of each walker step, where the up moves, the look's yaw takes the twist: `yaw += twist_between(old up,
     new up)`. Then the step rebuilds the facing from the new up, the yaw and the pitch, as today. So the new facing is
     the old facing turned by the smallest turn of the up, and a still look walks a great circle at every place.
   - For an up that does not move, the twist is nought, exactly (the frame's `y` part is nought, so `q.y` is a product
     minus the same product).
   - `Dot::face` does not change, and the facing keeps its two stores (the look's angles and the quaternion). This
     CORRECTS §3.30's option 1, which named a carried frame on the dot and a change to `Dot::face`: the yaw takes the
     twist, so no new store is needed.
   - The window's camera does not change: it keeps the frame of its scene swap (§3.30).
   - Example: a player walks at 1.4 m/s with a still look, 10 m from the home planet's point on the equator at 90° W.
     Before the cure the walk turns 16.3°/s; after the cure the player walks straight on.
2. **An arrival takes the realm's up (V11: "UP is the server's"; cure 4).**
   - `Walker::arrive` sets a new flag, `takes_up`. The walker's first step on this shard reads the up from the realm's
     effective pull at the walker's place and at the step's first instant (the same function that sets the up at the
     end of a step). Then it derives the look's yaw and pitch from the crossed facing in that frame, the pitch clamped
     as `Dot::face` clamps it. The step's end rebuilds the facing, as at every step.
   - The step's first instant is the source's last instant, and the place is the record's place. So the destination's
     up is the source's up, bit for bit.
   - In a realm with no pull, the arrival keeps the up of its facing (as today).
   - A login does not take the up: its first step carries the spawn's radial up to the realm's up by the twist (the
     facing turns by the centrifugal's tilt only, 1.9 × 10⁻⁴ rad at 45° on the home planet).
   - REGISTERED: at the promote's tick the inbound runs before the walker's step, so a look that comes with the promote
     turns about the crossed facing's own up. The first step then derives the angles again. For a pitched look, that
     one look's turn is not exactly about the level's up.
   - Example: a player crosses from a hull's realm into the home planet's realm and looks 0.4 rad down at the ground.
     Before the cure the first step levels the look and turns the forward by 0.535 rad. After the cure the look keeps
     its 0.4 rad.
3. **The hold follows the level (cure 3).**
   - Over a hand-over the suit's software keeps the walker's velocity at its angle to the realm's level. The hold's
     target is the velocity at the step's start, turned by the smallest turn between two ups: the up at the walker's
     place and the up at the place that the velocity reaches in the step. Both ups come from the realm's effective pull
     at the step's last instant, the same function that sets the up at the end of a step. In a realm with no pull the
     target is the velocity (as in part 1).
   - A new pure function, `vd_core::kinematics::carry(from, to)`: the smallest turn from `from` to `to`, the quaternion
     `(from × to, 1 + from·to)` normalized; no branch. It is exact for small turns. (glam's `from_rotation_arc` gives the
     identity under 3 × 10⁻⁸ rad, and on the home planet a 15 m/s cruise turns the up 4.7 × 10⁻⁸ rad in one step, a
     5 m/s cruise 1.6 × 10⁻⁸ rad.)
   - `Suit::hold` takes the hold's target as an argument: `hold(target, vel, other, dt)` is the law's suit push toward
     `target`.
   - The hold keeps no state: it reads the velocity at each step, as part 1's hold does.
   - WHY THE PLACE AHEAD, AND NOT A HELD VELOCITY. The stick's own flight reads its target from the facing at the step's
     start, so its velocity at a step's end is one step's turn behind the level. A hold that kept the velocity and turned
     it after each step would stay one step's turn behind the stick: `v²/r × dt`, 0.71 µm/s at 15 m/s, for the whole
     gap. The turn over the step ahead is the turn that the stick's facing made over the step before, to the second
     order. So the hold and the stick turn alike.
   - This is not a sim. The hold moves nothing by a model. It reads the realm's own field at two places, as the step's
     end reads it, and it turns its target with the level, as the stick's target turns with the facing.
   - The legs' hold on the floor does not change: the floor's contact keeps a walk on the level.
   - REGISTERED: two opposite ups give no turn (`carry` is not a number). That needs a step across the height where the
     pull and the centrifugal balance (88 000 km from the home planet's centre).
   - Example: a player cruises at 15 m/s, 10 m over the home planet's plain, and crosses. Over a gap of ten ticks the
     hold of part 1 flew straight, and the speed's step was 7.14 µm/s. After the cure the hold turns with the level as
     the stick does.
4. **The records cross with the occupant (cure 1; B144, B145).**
   - THE RECORDS: a new type, `vd_core::occupant::Records`: the body (`BodyRecord`), the suit (`Option<Suit>`, with its
     switch) and the switch key's parity last read (`Option<bool>`).
   - The parity crosses, so that a press of `X` during a crossing is applied once (P2's INPUT-CONSERVATION). The window
     keeps its parity across a scene swap (`CameraState::suit_switch`), and the gateway gives the destination the inputs
     after the source's last one. This CORRECTS §3.27's arrival rule ("the switch bit read there is forgotten"): an
     arrival keeps the parity that it brings, and a re-home onto the same shard keeps its own.
   - THE BLOB: the kind's TLV form (`vd_core::tlv`), with the schema and the cap of the entity's kind (`EntityKind::def`:
     the player's `SchemaId(1)` and 4 096 bytes). Three required tags: 1 the body, 2 the suit, 3 the parity. The types
     `Actuator`, `BodyRecord` and `Suit` take serde's derives.
   - THE SOURCE ships the blob in its flush (`SourceFlushed.state`: empty for an occupant until now; D-31's insertion
     point). The orchestrator copies it into the crossing, as it copies a hull's exterior.
   - THE DESTINATION reads the blob at the crossing's envelope, after the pose is placed and before it finds or buffers
     the walker. It REFUSES a crossing whose records it cannot read: the walker is not adopted, the crossing is not
     buffered and not acked, the refusal is counted (`crossing_records_refused`) and logged as an error. This is the
     rule for a pose that the shard cannot place and for an exterior that it cannot read. The reasons:
     - the entity's id names no kind;
     - the blob is longer than its kind's cap;
     - the blob does not parse under its kind's schema, or a record is missing;
     - the blob requires a tag that this shard does not know (the reader's version floor, `TlvReader::floor_ok`);
     - a figure is not a finite number of at least nought.
   - HR2: never a default. The price: such a refusal after the commit strands the player, as the two older refusals do.
     D-31's version floor at PREPARE makes it the hard abort that HR2 rules (the player stays alive on the source).
     REGISTERED with D-31.
   - A buffered crossing carries the records that were read (`PendingCrossing`). The walker takes them with its pose at
     the crossing's first apply.
   - THE PLACEHOLDER: before the crossing lands, the destination's input slot holds the human body with no suit
     (`Walker::placeholder`). The promote waits for the crossing's apply (pose before promote), so the placeholder never
     moves.
   - THE RE-HOME'S ORPHAN (the re-home of a killed owner): its command carries a pose only (`ReHomeState::PoseOnly`). It
     now takes the placeholder, so it wears no suit (PH32 item 1: a shard never gives a suit). Its records need a new
     wire arm (SL6): this is the one question to the owner. Also registered there: the orphan does not arrive (it steps
     no gap, holds no speed and takes its up from its facing).
   - THE LOGIN stays B145's interim (`Walker::login`, `StubConfig::login_suit`) until the characters' ECS (B146).
   - THE SIZE (the SL6 row; the forecast, written before the run): the header 9 bytes; the body 6 + 48; the suit 6 + 27
     (its switch set), 6 + 26 (not set yet) or 6 + 1 (no suit); the parity 6 + 2 (read) or 6 + 1 (none yet). A login
     walker after its first input, its switch set: 104 bytes. A walker with no suit: 78 bytes. Each is under the kind's
     cap of 4 096 bytes.
   - Example: a player stands on a hull's deck in the home planet's air with the suit on and its switch off. The player
     walks off the edge and presses nothing. The hull's shard ships the player's records with the pose. The planet's
     shard reads the suit with its switch off, and the player falls on.
5. **The wording (PH32 item 1).** The docs of `vd_core::occupant`, `Suit`, `Walker::login` and `Dot::adopt_pose` (it
   said: "`up` is the pose's own up") state what the code does.

**The gates (the tolerances written here, before any run; each new gate runs red before its cure).**
1. **G-HEADING (new; cure 2).** The home planet's floor (the field, the turn and the level) and the plain. The stands:
   `d` = 10 m, 100 m and 1 km from the realm's −Y point, on the equator of the turn's axis: the direction
   `(sin θ, −cos θ, 0)` with `θ = d / R`, on the floor (`floor_at`). The facing toward −Z: the yaw derived in the up's
   frame, the pitch nought.
   - The walks: the full stick forward with the switch off, 500 steps (10 s, 14 m), at each stand.
   - The look turned: at 100 m, the yaw 0.7 rad more and the pitch 0.3 rad, the same walk.
   - The cruise: at 100 m and 10 m over the floor with the switch on, the yaw 0.7 rad more and the pitch 0.3 rad, the
     full stick forward, 100 steps (2 s).
   - The plane: through the realm's centre, the place after the first step and the velocity after the first step.
   - THE TOLERANCES: every place within 1 mm of the plane (the place grid alone moves a place at most √3/2 µm a step,
     0.43 mm in 500 steps); the look's pitch against the level, `asin(gaze · up)`, within 10⁻⁹ rad of its first value
     at every step.
   - THE FORECAST: before the cure (§3.30's model, a curvature of about `2/d`) the 1 km walk leaves the plane by about
     0.19 m and the 100 m walk by about 2 m; the 10 m walk and the 100 m cruise leave it by metres. After the cure: within
     the tolerance. The pitch holds before and after (the step rebuilds the facing on the level): it is the cure's
     control.
2. **G-LOOK-ARRIVAL (new; cure 4).** A walker hovers 10 m over the plain at the gate's place (`+X`), its switch on and
   still. It adopts the facing `orient_in_frame(level_up, 2.5, 0.4)` by `Dot::adopt_pose` (`level_up` is the realm's up
   at the step's first instant) and takes one hold step.
   - THE TOLERANCES: the forward turns by at most 10⁻⁹ rad; the pitch against the level is 0.4 rad within 10⁻⁹ rad.
   - THE FORECAST: before cure 4 the forward turns 0.535 rad and the pitch reads nought (cure 2 alone does not change
     that: the twist carries the head's up onto the level). After cure 4: within the tolerance.
3. **G-SEAM as written (§3.29).** THE FORECAST: it passes after cure 2 (the cruise as along the meridian, §3.30: 1.44,
   2.86 and 7.14 µm/s against 1.460, 2.919 and 7.294 µm/s), and with a wide margin after cure 3.
4. **G-SEAM-LEVEL (new; cure 3).** G-SEAM's flow and cases at k = 2, 4 and 10, against G-SEAM's tolerance WITHOUT the
   level's turn (`seam_tolerance(k, seam, false)`) in every case: the source over the gap, and the destination at its
   promote and for twenty steps after it. The control: a still stick at the promote fails the walk and the cruise.
   THE FORECAST: red after cure 2 and before cure 3, in the cruise (the source 1.44, 2.86 and 7.14 µm/s against 0.042,
   0.082 and 0.202 µm/s); after cure 3 it passes (the steps are the drive's grid only).
5. **G-SEAM-FALL (new; cure 1; it replaces the reading `reading_a_walker_falls_through_a_crossing_with_its_switch_off`).**
   A walk on the floor with the switch off; `Space` at N − 5 only (the jump); then a still stick. The source ships its
   records, and the destination's crossing carries the shipped bytes. k = 2, 4 and 10. A variant holds `Space` from the
   jump on.
   - THE TOLERANCES: G-SEAM's tolerance without the level's turn, for the source and the destination (the speed and the
     place); at every row of the source and the destination the switch reads off and the suit does not fire.
   - THE FORECAST: bit for bit. Before cure 1 the destination hovers (the step 0.406 m/s at k = 4, §3.30) and its switch
     turns on.
6. **G-RECORDS (new; cure 1).**
   - Through the real flow (the source's flush, the shipped bytes, the destination's crossing), three walkers: the switch
     off (born on the floor, its first input read), the switch on (`X` pressed) and no suit. Each arrives with the
     source's body, suit, switch and parity, and with the other state that `Walker::arrive` sets.
   - THE SIZE: the shipped blobs are 104, 104 and 78 bytes exactly (the forecast above), each within the kind's cap.
   - THE REFUSALS, each on a destination whose input slot holds the placeholder: an empty blob; the ship's schema; a blob
     without the suit's tag; a NaN in the legs' push; a negative reach; a blob that requires a tag 4 (the version floor);
     a blob one byte over the kind's cap (an unknown optional tag fills it); good records under an id of no kind
     (tag 99). THE TOLERANCE: each refusal counts one, acks nothing, applies nothing (`crossings_applied` stays), and
     leaves the placeholder. The controls: a crossing with the same transfer and good records then applies; an unknown
     optional tag under the cap is read and skipped (the forward skip of `vd_core::tlv`).
   - vd-core's unit tests: the codec's round trip and every refusal; `twist_between` (the identity within 10⁻⁹ rad for
     ups at least 10⁻⁶ rad from −Y and turns over 3 × 10⁻⁸ rad, and nought for an up that does not move); `carry` (it
     takes `from` to `to` within 10⁻¹⁵ and keeps a vector's length within 10⁻¹⁵ relative).
7. **G-IDENTICAL (HR4).** The hand-over's G-IDENTICAL (§3.30) takes G-SEAM-FALL's case at k = 4 as its fourth case:
   byte for byte, a star system's shard against planets' shards.
8. **The re-runs (their tolerances unchanged).** G-SEAM-GAP 1–4, G-SEAM-PICTURE, the walker's gates (G-LEGS, G-SUIT,
   decision 1's cases, G-SLOPE, G-REST-SLOPE, G-JUMP, G-SLIDE, G-SWITCH, G-FINAL, the walker's G-IDENTICAL), the
   crossing, movement, containment and hand-off tests, the fence (`crate_isolation`), vd-core's library and vd-sim's
   library; the e2e binaries `crossing_e2e`, `crossing_nesting_e2e`, `crossing_same_node_e2e`, `hull_crossing_e2e`,
   `p2_transfer_gates` and `arrival_race_e2e`. THE FORECAST: they pass.
   - NAMED BEFORE THE RUN, to be CORRECTED (their text states what this part cures or moves):
     - the flush's `state: vec![]` for an occupant: G-SEAM-GAP 3, `hand_over_on` and the three flush tests in
       `tests/crossing.rs` (the records' blob);
     - the helper `crossing_msg` (it carries the login records' blob, as a source ships them; a new helper carries any
       bytes);
     - `Suit::hold`'s unit test (the target is an argument);
     - every full `Walker` literal in the tests (the new field `takes_up`);
     - a test that expects an arrival to forget the parity, or a slot's or an orphan's walker to wear the login suit.

**What stays registered.** The hull's push over the gap (a hovering hull drops `g` × the gap: 0.78 m/s in four ticks);
the re-home's records (the wire arm, the one question) and the orphan's arrival; D-31's version floor at PREPARE and the
strand of a refused crossing after the commit; an e2e G-SEAM across two fields (the up's step at an edge, PH16); a
hull's hand-over G-IDENTICAL; `carry` for opposite ups; the first look at the promote; HR5's coverage; the cluster gates.

### 3.32 S1.9 part 2's run (2026-12-14; the tolerances of §3.31, unchanged)

**The order.** The track wrote §3.31's gates first and ran them red. Then it built the cures one at a time: cure 2, cure
4, cure 3 and cure 1. Before cure 1's code, it ran cure 1's gates red again. No tolerance changed.

**The red run (the gates only, on `70d877c3`).**
- G-LOOK-ARRIVAL FAILED, as forecast: the forward turned 0.5351 rad (the forecast 0.535), and the pitch against the
  level read nought.
- G-HEADING FAILED, as forecast. Off the plane: 9.590 m at 10 m from the realm's −Y point; 1.858 m at 100 m (the
  forecast about 2 m); 0.1869 m at 1 km (the forecast about 0.19 m); 1.424 m with the look turned; 5.092 m for the
  cruise.
  - ★ CORRECTED FORECAST: §3.31 said that the pitch holds before the cure. At 10 m it did not: the pitch read
    1.158 × 10⁻⁹ rad against 10⁻⁹ rad. The cause: the walk circled to about 1 m from −Y, where the frame of
    `frame_from_up` loses precision (about 2.2 × 10⁻¹⁶ / θ rad, θ the angle from −Y). At 100 m and 1 km the pitch held
    (3.5 × 10⁻¹² and 3.6 × 10⁻¹⁴ rad).
- G-SEAM-LEVEL FAILED in the cruise, as forecast: the source 1.994, 4.017 and 10.06 µm/s at k = 2, 4 and 10, against
  0.042, 0.082 and 0.202 µm/s. The walk and the hover were within the tolerance. The controls failed as they must:
  0.06 m/s (the walk) and 0.9802 m/s (the cruise).

**Cure 2: the twist** (`kinematics::twist_between`; at each step's end the yaw takes the twist).
- G-HEADING PASSES. Off the plane, against 1 mm: 2.206 × 10⁻¹¹ m (10 m), 2.364 × 10⁻¹⁰ m (100 m), 2.364 × 10⁻⁹ m
  (1 km), 9.670 × 10⁻⁶ m (the look turned) and 1.931 × 10⁻⁵ m (the cruise). The pitch: at most 1.147 × 10⁻¹⁰ rad
  against 10⁻⁹ rad. Each walk travelled 13.687 m, and the cruise 27.562 m.
- G-SEAM PASSES as §3.29 wrote it (the forecast): the cruise's source 1.420, 2.860 and 7.140 µm/s against 1.460, 2.919
  and 7.294 µm/s.
- G-SEAM-LEVEL stays red in the cruise, as forecast: 1.420, 2.860 and 7.140 µm/s.
- G-LOOK-ARRIVAL stays red, as forecast. The forward turned 0.400 rad, not the forecast's 0.535 rad: cure 2 removes the
  twist's part of the turn, and the pitch's part stays until cure 4.

**Cure 4: an arrival takes the realm's up** (`Walker::takes_up`).
- G-LOOK-ARRIVAL PASSES: the forward turned 1.1 × 10⁻¹⁶ rad against 10⁻⁹ rad, and the pitch against the level read
  0.400000000000 rad.
- G-SEAM-GAP 1–4 and G-SEAM-PICTURE pass.

**Cure 3: the hold follows the level** (`kinematics::carry`; `Suit::hold` takes its target).
- G-SEAM-LEVEL PASSES: the cruise's source 0.02828, 0.04472 and 0.08485 µm/s against 0.042, 0.082 and 0.202 µm/s.
  These are steps of the velocity's grid only (2√2, √20 and 6√2 nm/s). The destination reads nought in every case, at
  its promote and for twenty steps after it. The controls fail as they must (0.06 and 0.9802 m/s).
- G-SEAM PASSES with a wide margin (the same readings against 1.460, 2.919 and 7.294 µm/s).

**Cure 1's red run (its gates before its code).**
- G-SEAM-FALL FAILED, as forecast. The destination's step: 2.780, 3.132 and 3.312 m/s at k = 2, 4 and 10 (0.862, 0.680
  and 1.226 m/s at the promote). With `Space` held: 17.49, 17.88 and 17.78 m/s. In 21 of the destination's 24, 26 and
  32 rows the switch was on.
  - Note: §3.30 measured 0.406 m/s at the promote at k = 4. This script walks before the jump, so its step at the
    promote reads 0.680 m/s. The law is the same.
- G-RECORDS FAILED, as forecast: the source shipped no bytes; the destination's walker held an unset switch and no
  parity; the input slot and the orphan wore the login suit; every refusal applied and acked (the id of no kind was
  buffered).
- G-IDENTICAL with G-SEAM-FALL's case passed (the same bits on both shard kinds).

**Cure 1: the records cross** (`vd_core::occupant::Records`).
- G-SEAM-FALL PASSES bit for bit: the destination 0 m/s and 0 m from the walker that never crossed, at k = 2, 4 and 10,
  with `Space` at the jump only and with `Space` held. The source reads nought too. No row (of 24, 26 and 32) has the
  switch on or the suit firing.
- G-RECORDS PASSES.
  - The flow: the shipped blobs are 104, 104 and 78 bytes, exactly as forecast. Each walker arrives with its source's
    records and with the state that an arrival sets.
  - The input slot and the orphan wear the human body and no suit.
  - The refusals: each of the eight counts one, acks nothing, applies nothing, buffers nothing and leaves the
    placeholder. The controls apply: good records under the same transfer, and an unknown optional tag under the cap.
- G-IDENTICAL PASSES with its fourth case.
- HR4: the eight refusals ran on a planet's shard only. The read is in the one common receiver (`crossing_receive`), the
  same code on every shard kind. G-IDENTICAL's fourth case carries the records on both shard kinds and reads the same
  bits.

**The corrections (named in §3.31 gate 8, before the run).** After cure 1 the vd-sim library failed 15 tests, all of the
named kinds:
- 11 tests sent `crossing_msg` with no records, so the destination refused the crossing (5 in `tests/crossing.rs`, 6 in
  `tests/handoff.rs`). The helper now carries the records of a walker that logged in on the rig's config. These are the
  records that the destination gave before the cure, so each arrival holds what it held before.
- 3 tests expected an occupant's flush with no bytes (`flush_source_ships_the_held_dots_pose`,
  `a_flush_refused_as_stale_is_kept_and_ships_when_it_becomes_true` and G-SEAM-GAP 3). They now expect the walker's
  records after its step. `hand_over_on` takes the records only.
- G-SWITCH 8 expected an arrival to forget the switch bit. Now an arrival keeps it, and a press made while the crossing
  flies turns the switch over once.
- ★ CORRECTED DURING THE BUILD (the test's construction, before the gate ran green): vd-core's twist test had two bad
  cases.
  1. The side X with the up X gives no turn. The side moved to (0, 1, 0.3).
  2. The up (2 × 10⁻⁸, 1, 10⁻⁸) lies inside glam's floor near +Y (3 × 10⁻⁸ rad, where `from_rotation_arc` gives the
     identity), outside the identity's domain. The case moved to (10⁻⁷, 1, 0). A new case tests the floor apart, with
     the floor's own bound of 3 × 10⁻⁸ rad. The identity's tolerance (10⁻⁹ rad) did not change.

**The re-runs (gate 8; their tolerances unchanged).**
- The vd-sim library: 762 pass, 7 ignored, none fails.
- vd-core's library: 418 pass. vd-node's library (a check outside the list, because the node carries the bytes): 211
  pass.
- The fence (`crate_isolation`): 7 of 7. The fenced modules name `Records` only, never a law's name.
- The e2e binaries all pass: `arrival_race_e2e` 6, `crossing_e2e` 7, `crossing_nesting_e2e` 2, `crossing_same_node_e2e`
  3, `hull_crossing_e2e` 1 and `p2_transfer_gates` 8.
- `cargo fmt --check` and `clippy -D warnings --all-targets` on vd-core, vd-sim, vd-node and vd-wire: clean.
- Checks outside gate 8's list, because the bytes pass through these crates:
  - vd-wire: the library 109 pass, `intershard_closed` 7 pass.
  - vd-core's `physics_step1_gates`: 3 pass, 3 ignored (the long readings). vd-node's `spike0a_virtual`: 5 pass.
  - More e2e binaries: `p1_gates` 6, `p3_crash_matrix` 6, `p3_orch_kill` 5, `p3_transient` 13, `realm_lifecycle_e2e`
    12, `three_shard_round_trip_durable_e2e` 1 and `three_shard_round_trip_e2e` 1. All pass.
  - `frame_conversion_e2e`: 16 pass and 2 fail. The two failures read the same messages and numbers as before part 1
    and after it (D-PHYS-1 item (o)): the chain's set holds `Planet(8)` too, and "0.99 of ticks lossy vs 0.99 clean".
    The slow chord-error test was skipped, as before (it reads no walker code).
  - `cargo check --all-targets` on vd-tests, vd-harness and vd-connection-plane: clean. vd-bins: its library, binaries
    and tests are clean. Its example `forest_bench` does not compile (`Species::DwarfPine` and `Species::Willow` are not
    matched). That example is the terrain track's code, and it failed the same way before this change.
- NOT RUN: `process_parity` (the real-process tier), `terrain_moving_eye` (it needs the solved world), HR5's coverage of
  part 2's lines and the cluster gates (B74).

**The SL6 row (measured).**
- What: the occupant's records (its body, its suit with the switch, the switch key's parity).
- From: the shard of the realm that the occupant leaves. To: the shard of the realm that it enters, through the
  orchestrator.
- The carrier: the existing per-entity bytes (`SourceFlushed.state`, then `StubCrossing.state`). No new wire arm and no
  new field.
- ★ The bytes change their meaning: before part 2 an occupant's `state` was empty, and a shard built before part 2
  ships it empty still. The track checked the wire's versions:
  - No shard link negotiates a wire minor. Only the gateway's client link does (`ProtoVersion::negotiate`). The ledger
    states it at minor 3: the whole cluster runs one build, and a mesh change is "version-visible for the
    release-conformance ledger", with the floor unmoved (so minors 3, 4, 42 and 43).
  - So a move of `PROTO_MINOR_FLOOR` would refuse old clients only, and it would stop no old shard. The floor stays.
  - The ledger records this mesh change as minor 50. The ledger's rule (the owner's ruling of 2026-08-15, checked by a
    test) needs the owner's word for each new minor. So the track did NOT take minor 50 (`PROTO_MINOR` stays 49). The
    one question to the owner asks for it.
- ★ HR2's letter is not met yet: the destination reads the records after the directory's commit, so ANY refusal
  strands the player (the source has let go). In a cluster that runs one build, a refusal comes only from bad bytes (a
  defect). The cure is D-31's version floor at PREPARE, before the commit (registered).
- The size: 104 bytes for a walker with a suit (its switch set, the parity read); 78 bytes with no suit. One message for
  each crossing, never one for each tick.
- Why the destination cannot compute it: the records are what the occupant IS (B144), and only the source holds them.
- Without it: the destination gives a suit (refused by PH32), or it holds a falling walker still.

**The re-home's cost (read in the code; no gate).** A re-home rebuilds a player when its shard died after the directory's
commit (D-37). The re-home's command carries a pose only (`ReHomeState::PoseOnly`).
- Where the target holds nothing of the player, the target mints the human body with no suit (before part 2: the login
  suit). So a player who hovered with the switch on falls after such a re-home, and in a star system that player cannot
  push.
- Where the re-home lands back on the source shard, the held dot keeps its own records.
- Today the rebuilt player has no client until D-36 and D-37's session path is built, so it reads no stick in any case.
- The cure: the orchestrator already holds the records that the source flushed (`LiveSaga.flushed_state`, beside the
  flushed pose that the re-home reads). One new `ReHomeState` arm, generic for every kind of thing, can carry the pose
  and the flushed bytes verbatim (a hull's exterior, a player's records): for a player the same 104 or 78 bytes, once a
  re-home. The type's own doc foresees an additive arm for P7.

**The one question to the owner (SL6 and the wire ledger).** May the records cross as measured (104 bytes, 78 with no
suit): once at each crossing (built), and once at each re-home through the new generic arm (to build), recorded as wire
minor 50 for the shards only (no client is refused)? The track recommends yes. The owner can take the crossing alone;
then a player that a re-home rebuilds on a new shard wears no suit.

**What stays registered.** The one question; the orphan does not arrive; D-31's version floor at PREPARE (any refusal
after the directory's commit strands the player); the hull's push over the gap; an e2e G-SEAM across two fields; a hull's
hand-over G-IDENTICAL; `carry` for opposite ups; the first look at the promote; HR5's coverage; the cluster gates.

Example: a player stands on a hull's deck in the home planet's air with the suit on and its switch off. The player walks
off the edge and presses nothing. The planet's shard reads the player's own suit with its switch off. The player falls
on, bit for bit as a player who never crossed.

### 3.33 PH33: a thing crosses as its own bytes; the crossing code names no kind (2026-12-14; written before the build and before any run)

**The owner's word (PH33).** "1. The player should be transferred or restored … We can't build the player and give
something to it. So the player should be just an any other object that we're passing between realms, and those
mechanisms should not really care what that it, as there are too many variations. 3. Is it generic enough to support
anything, not just a player". The track reads item 1 as the yes to §3.32's one question, on the condition of item 2 (the
rulings file, PH33). Each choice below is the track's decision under PH30.

**What is not generic today (read in the code; told to the owner).**
1. The saga's subject: the source sends a hull by its realm key (`DirectoryKey::Ship`) and an occupant by its entity key.
   The flush and the demote take two paths. This is the transfer's core (D-31, D-37). This step does not change it.
2. The two ends. The receiver asks whether a thing is a hull (`is_ship`). Then it reads a hull's spin and exterior, or a
   player's records (part 2 put the player's read into this common receiver). The source writes the player's records by
   name. A shard builds a stand-in player in two places: the destination's input slot before the crossing lands, and a
   re-home's orphan on a fresh target (it wears no suit).
3. The gap: a walker's suit holds it over the gap; a hull gets no push (D-PHYS-1 (b)).

**The design.**
1. **One table of kinds** (`vd_sim::stub::kinds`, outside the fenced modules). It is the stub's one per-kind surface for
   a thing that crosses, the interim form of HR2's `TransferableKind` (D-31). Each row states, for its kind:
   - the spin that rides with the pose (read from the bytes before the receiver places the pose; nought for a kind that
     states none);
   - where the thing lands and how it lands from its bytes: a hull as its new parent's child (`exterior::adopt_exterior`);
     a player as an occupant, its records read whole by its kind's schema;
   - the bytes out at the source's flush, with the start of the thing's own hold over the hand-over (a player: its
     records, and its suit's hold);
   - the login's first spawn (a player: B145's login records; the one registered place that makes a player until P7).
   A kind with no row is refused at the receiver and counted (`crossing_kind_refused`); its bytes are never read as a
   default. Today the table has two rows, the player and the hull. A new kind is one new row, and the crossing code does
   not change.
   The mismatch with the binding trait (registered against D-31): the trait takes a `World` and an `Entity`; the stub
   holds `Dots` and the moving children's book. The rows take the stub's stores.
2. **No thing before its bytes.** An occupant's own state (`Dot.walker`) is `None` from the destination's input slot until
   the crossing's bytes land. An input that comes before the bytes states the stick and the look only. The law never
   steps an occupant with no state (counted, `occupants_without_state`). A flush of an occupant with no state ships
   nothing (counted, `flush_without_state`).
3. **A re-home restores the thing from its bytes.** The orchestrator's saga keeps the flushed bytes beside the flushed
   pose, on disk (`SagaSnapshot.flushed_state`). A new arm, `ReHomeState::PoseAndState { pose, state }`, carries both
   verbatim for any kind; the orchestrator ships it when the saga holds bytes, else `PoseOnly`. The target:
   - holds nothing of the thing: the thing lands from the bytes, at the pose the re-home placed;
   - holds the thing's retained ghost: the ghost takes the bytes' state (the saga's record, as the pose is);
   - receives `PoseOnly` (a saga written by an older build): a held thing that holds its state keeps it; otherwise the
     target refuses, counts it (`re_home_without_state`) and builds nothing;
   - cannot read the bytes: it refuses and counts it (`re_home_state_refused`).
   The standing re-home (an owner shard died with no transfer in flight) has no pose and no bytes. It parks today, and
   it waits for P7's saved record (D-37 slice 4).
4. **The fence** (`tests/tests/crate_isolation.rs`, beside the law's fence). The crossing modules may not name `Records`,
   `Walker`, `ExteriorState`, `is_ship`, `placeholder`, `shipped_spin`, an `EntityKind` variant, or an occupant's own
   state field (`.walker`). The modules: the law fence's list without `exterior.rs` (the hull's row), with `session.rs`
   (the input slot and the login). A control proves that the scanner catches each planted name and passes each lawful
   line.

**The SL6 row (PH33 item 1, read as the yes).**
- What: a thing's own bytes at a re-home, beside the pose, in one new arm of `ReHomeState` that carries the bytes of any
  kind verbatim.
- From where to where: from the orchestrator (the saga's flushed record) to the re-home's target shard.
- Why the target cannot compute it: the bytes are what the thing IS (B144), and the dead shard's store is sealed (HR1).
- The size: today a player's 104 bytes (with a suit) or 78 bytes (no suit), bounded by the kind's cap (4 096 bytes for a
  player); once for each re-home (after a destination's permanent death), never once a tick.
- Without it: a re-home builds a player with no suit, which PH33 refuses.
- The wire: minor 50, for the shards only. The floor stays 49: no shard link negotiates a minor (the ledger's note at
  minor 3), and no client sees the arm.

**The gates. Each tolerance is exact (bit for bit, or a count).**
1. **G-KIND-FENCE.** Each planted line is caught; each lawful line passes; the fenced modules hold no line.
2. **G-NO-BUILT-THING.**
   a. A destination's input slot holds no state for its thing.
   b. An input that comes before the bytes sets the stick and the look; the state stays `None`.
   c. The crossing lands the thing's records bit for bit (the body, the suit with its switch, the parity), in an
      arrival's state.
   d. The law does not step an occupant with no state: over 10 ticks its pose stays bit for bit, and the counter counts
      each tick.
   e. A flush for an occupant with no state ships nothing and is counted once.
3. **G-REHOME-RESTORE.**
   a. A re-home to a fresh target with `PoseAndState` lands the thing's records bit for bit (a suit with its switch on),
      at the pose that the re-home placed (equal to a `PoseOnly` re-home's place, bit for bit).
   b. `PoseOnly` to a fresh target: no occupant, no ack, `re_home_without_state` 1.
   c. Bytes that do not read: no occupant, no ack, `re_home_state_refused` 1.
   d. The flip with `PoseAndState` takes the bytes' records. The flip with `PoseOnly` keeps the ghost's own. The flip
      with `PoseOnly` onto a ghost with no state refuses (counted) and builds nothing.
   e. The orchestrator ships `PoseAndState` with the saga's flushed bytes verbatim when it holds them, and `PoseOnly`
      when it holds none.
4. **G-KIND-ROUTE.** A durable crossing of a kind with no row (a dropped block) is refused at the receiver: counted
   (`crossing_kind_refused` 1), not buffered, not acked. A hull and a player land through the one call (the older
   exterior and crossing gates, unchanged).
5. **G-IDENTICAL (HR4).** Gates 2c and 3a run on a star system's shard and on a planet's shard with equal results, bit
   for bit.
6. **The wire.** The closed-set gate holds the new arm (its tripwire, its encoding); the ledger holds minor 50 with its
   citation; the floor stays 49.
7. **The older gates.** Every older test of vd-core, vd-sim, vd-node and vd-wire, the fences and the crossing's e2e
   binaries pass, their numbers unchanged. A test that builds a stand-in or reads the state field directly is CORRECTED
   in its form only, and named.

**Not in this step** (each is new data, and each needs its own ask with its measured size): D-31's version floor at
PREPARE (the wire holds `PrepareReject::VersionFloor` already); a hull's own push over the gap; the saga's subject key
(layer 1). D-31 stays 🟧: its end condition also names the `kind_blob_evolution` gate.

Example: a player hovers over the home planet's sea with the suit's switch on and flies into a hull's realm. The hull's
shard dies after the directory's commit. The orchestrator re-homes the player to the planet's shard with the pose and the
player's own 104 bytes. The planet's shard lands the player with the suit and its switch on. The player hovers on, and
no shard built anything for the player.

### 3.34 PH33's run (2026-12-14; the tolerances of §3.33, unchanged)

**What the build changed.** Each item is the track's decision under PH30.
1. **The table of kinds** (`crates/sim/src/stub/kinds.rs`). The receiver makes one call, `kinds::land`. The table finds
   the thing's row by its id and lands it:
   - the player: an occupant, its records read whole (`Records::from_blob`), then `Walker::from_records`;
   - the hull: its new parent's child (`exterior::adopt_exterior`), its spin read from its exterior bytes
     (`kinds::spin_of`);
   - a kind with no row: refused and counted (`crossing_kind_refused`), never read as a default.
   The other rows: `kinds::restore` (a re-home's bytes), `kinds::hand_over` (the bytes at the source's flush, and the
   start of the hold), `kinds::born_at_login` (B145's interim, the one place that still makes a player).
2. **No thing before its bytes.** `Dot.walker` is an `Option`. The input slot holds `None`. `Walker::placeholder` and
   `Walker::adopt` are deleted. The law skips a thing with no state and counts it (`occupants_without_state`). An input
   before the bytes sets the stick and the look only. A flush of a thing with no state ships nothing, counts it
   (`flush_without_state`) and is never retried: the saga times out and aborts, and the source keeps the thing.
3. **The re-home restores the thing.** The orchestrator ships `ReHomeState::PoseAndState` when its saga holds flushed
   bytes, else `PoseOnly` (`rehome::rehome_state`). The target:
   - holds nothing of the thing: it lands the thing from the bytes;
   - holds the thing: the thing takes the bytes' state, or keeps its own state with `PoseOnly`;
   - else: it refuses, counts (`re_home_without_state`, `re_home_state_refused`) and builds nothing. A pose-only
     refusal is not journaled, so a redelivery is refused again.
   ★ CHANGED: every re-home now lands as an arrival (`adopt_pose`, then `arrive()`), as a crossing does. Before PH33 a
   fresh target's thing did not arrive: no gap stepped, no speed held, its up from its facing (part 2's registered
   (q)). Now the walker system catches it up in the same tick, as at a crossing's promote: within the ledger's window
   it steps the gap; past the window the gap is refused, and the thing takes one step from now (rows f and g).
4. **The wire.** `ReHomeState::PoseAndState { pose, state }` at index 1; minor 50 in the ledger with PH33's citation;
   the floor stays 49.
5. **The fence.** `hr2_the_crossing_modules_cannot_name_a_kind_or_a_things_own_state` in `tests/tests/crate_isolation.rs`,
   with its control (14 planted lines, 9 lawful lines).

**The gate rows added at the build, before the run.**
- G-NO-BUILT-THING b: the switch key's press made during the crossing turns the switch over once, at the first input
  after the landing.
- G-REHOME-RESTORE c: a dropped block's id and a hull's id, each with a player's records (no occupant row: refused,
  counted on `re_home_state_refused`).
- G-REHOME-RESTORE d4: a held slot with no state takes the state of a `PoseAndState` re-home.

**The rows added after the first run (written here before their run; PH-Q14).** The first run's re-home gates stepped
no gap: their record (tick 200) lies after the rigs' tick (100). These rows step a true gap. The rigs stand on the home
planet's field, turn, level and plain ground at the game's step (as G-SEAM). The cases are G-SEAM's three: a walk on the
floor with the switch off, a hover with the switch on, a cruise at 15 m/s with the switch on. A source ships its record
and its bytes at the tick N (the real flush).
- G-REHOME-RESTORE f (a gap within the ledger's window, k = 3 and 9 ticks): a fresh target takes the re-home with the
  shipped pose and bytes at N + k. A second target takes the input slot, the head, the crossing at N + 1 and the promote
  at N + k (no stick). Each tolerance is exact. The two walkers are equal bit for bit: the cell, the offset, the
  velocity, the facing, the up, the look's two angles and the walker's whole state. Both stamps read N + k. On both,
  `arrival_gap_ticks_max` reads k and `arrival_gap_refused` reads 0. The re-homed walker's `takes_up` reads false (a step
  ran).
- G-REHOME-RESTORE g (a gap past the window, w + 3 ticks, w the window): the same two targets at N + w + 3. The two
  walkers are equal bit for bit, both stamps read N + w + 3, and on both `arrival_gap_refused` reads 1 and
  `arrival_gap_ticks_max` reads 0. A reading (not a gate): the place's step against the walker that never crossed.
- ★ ADDED AFTER THE SECOND REVIEW (written here before its run; PH-Q14): rows f and g ran on a planet's shard only. Now
  each row runs on a star system's shard and on a planet's shard (HR4), and every tolerance of f and g above holds on
  each kind. G-IDENTICAL: for each case and each k, the two kinds' re-homed walkers are equal bit for bit (the cell, the
  offset, the velocity, the facing, the up, the look's two angles, the walker's whole state, the stamp and the two gap
  counters), and the two kinds' windows are equal.

**The results.**

| Gate | Result |
|---|---|
| G-KIND-FENCE | PASS: each of the 14 planted lines caught, each of the 9 lawful lines passes, the 11 fenced modules hold no line |
| G-NO-BUILT-THING a | PASS: the slot holds `None` |
| G-NO-BUILT-THING b | PASS: the stick `[1, 0, 0]`, the yaw 0.25 and the pitch 0.125 bit for bit, the sequence 6, the state `None`; after the landing the state is the bytes' whole; the first input after it turns the switch off once |
| G-NO-BUILT-THING c | PASS on both shard kinds: the records bit for bit, an arrival's state, 1 crossing applied, 0 refused |
| G-NO-BUILT-THING d | PASS: the pose bit for bit over 10 ticks, `occupants_without_state` 10; the step returns `None` and moves nothing |
| G-NO-BUILT-THING e | PASS: nothing ships, `flush_without_state` 1 after two ticks, the pending book empty |
| G-REHOME-RESTORE a | FAILED at the first run (below); PASS after the correction: the records bit for bit, Owned at fence 2, acked, the place equal bit for bit to a pose-only flip's |
| G-REHOME-RESTORE b, c | PASS: no occupant, no ack; `re_home_without_state` 2 (the second a redelivery), `re_home_redelivered` 0; `re_home_state_refused` 3 |
| G-REHOME-RESTORE d | d1 and d2 FAILED at the first run (below); PASS after the correction. d3 PASS (refused, counted, the slot unchanged); d4 PASS |
| G-REHOME-RESTORE e | PASS (`vd-node`) |
| G-REHOME-RESTORE f | PASS at its first run: for the three cases at k = 3 and 9, the re-homed walker equals the crossed walker bit for bit; both stamps N + k; on both `arrival_gap_ticks_max` k and `arrival_gap_refused` 0; `takes_up` false |
| G-REHOME-RESTORE g | PASS at its first run: at k = w + 3 = 55 (the window w is 52 ticks at the game's step), the walkers are equal bit for bit; both stamps N + 55; on both `arrival_gap_refused` 1 and `arrival_gap_ticks_max` 0 |
| G-REHOME-RESTORE f and g on two shard kinds | PASS at its first run (added after the second review): every tolerance of f and g holds on a star system's shard and on a planet's shard; G-IDENTICAL: the two kinds' re-homed walkers equal bit for bit at each case and k, the windows equal (52) |
| G-KIND-ROUTE | PASS: the dropped block refused (`crossing_kind_refused` 1, not buffered, not acked, no dot); a player lands through the same call |
| G-IDENTICAL | PASS: gates 2c and 3a equal bit for bit on a star system's shard and a planet's shard |
| The wire | FAILED at the first run (below); PASS after the correction: the closed-set gate with its tripwire, the ledger at 50 with its citation, the floor 49 |

**The first run's failures (FAILED, with their numbers).**
1. G-REHOME-RESTORE a, d1 and d2: the landed state held `catches_up` false; the gates expected true. Every other field
   was equal, bit for bit. The cause: a re-home makes the thing Owned at once, so the walker system catches it up in the
   same tick and takes the catch-up flag. In these rigs the record's tick (200) lies after the rigs' tick (100): the gap
   is "ahead", so no step ran (`takes_up` stayed set). A crossing's landing makes a ghost, which the walker system does
   not touch before the promote, so its flag stays. The code is right, and the gates' expected state was wrong.
   CORRECTED: the re-home gates expect the flag taken (`stepped_arrival_of`). The tolerance stays exact. ★ CORRECTED
   AGAIN after a review: this record first said that the law stepped the gap in these rigs; it stepped nothing. Rows f
   and g measure a true gap.
2. `vd_wire::version::tests::current_is_self_compatible_and_displays`: the display read "v1.50"; the pin read "v1.49".
   The build moved the minor's other pin and missed this one. CORRECTED: the pin reads "v1.50".

**The readings of rows f and g** (the re-homed walker against the walker that never crossed; not gates):
- within the window (k = 3 and 9): a walk 0 m/s and 0 m; a hover 2.0 × 10⁻⁸ and 6.0 × 10⁻⁸ m/s, 0 m; a cruise
  4.5 × 10⁻⁸ and 8.5 × 10⁻⁸ m/s, 0 m (the crossing's own numbers: the two walkers are equal bit for bit);
- past the window (k = 55): a walk 1.512 m behind and a cruise 16.20 m behind (each misses 54 steps of its travel:
  54 × 0.02 s × 1.4 m/s and × 15 m/s); a hover 0 m (it holds still).

**A reading of the real flow (not a gate; added after the second review).** `p3_kill_dest_pre_freeze_forward_rehomes_to_a_live_shard`
(the crash matrix: the destination killed at PREPARE, the saga commits, the orchestrator confirms the death and re-homes
the player to the live source) now prints the source's counters (`vd_tests::shard_stats`). The source held the
player's ghost, so the flip arm ran with the bytes: `re_home_flipped` 1, `re_home_adopted` 1, `re_home_without_state` 0,
`re_home_state_refused` 0, and the source holds the player with its state. The saga re-drove the adopt 9 more times
(`re_home_redelivered` 9): each was journal-gated, and nothing landed twice. The arrival's gap was 38 ticks, inside the
rig's window, and the law stepped it (`arrival_gap_refused` 0, `arrival_ahead` 0). The rig's death comes before the
flush, so its confirmation and the flush overlap.

**The older tests, CORRECTED in their form only.**
- 76 lines in the vd-sim tests (`movement.rs` 7, `walker.rs` 38, `crossing.rs` 3, `authority.rs` 2, `containment.rs` 1,
  `window_lane.rs` 1, `mod.rs` 3, `walker/slope.rs` 3, `walker/seam.rs` 20): a read of the state is `dot.walker()`, a
  write is `dot.walker_mut()`, a literal is `Some(…)`. The same in `tests/tests/ship_flight_e2e.rs` and
  `tests/tests/hull_crossing_e2e.rs`.
- `stub/tests/mod.rs`'s `re_home_msg` carries `PoseAndState` with the login records (its 8 callers in `handoff.rs` and
  `walker/seam.rs`).
- CORRECTED BY PH33 in their claims: `g_records_a_shard_gives_no_suit_to_an_input_slot_or_an_orphan` (the slot and a
  pose-only orphan now hold nothing: `(None, None)`); `g_records_the_destination_refuses_…` (its row of an id with no
  kind counts on `crossing_kind_refused`).

**The older sets.** `vd-core` 418 and `physics_step1_gates` 3 (3 ignored); `vd-node` 212 and `spike0a_virtual` 5;
`vd-sim` 771 (7 ignored; the count holds rows f and g); `vd-wire` 109 and `intershard_closed` 7. The scenario tests:
`arrival_race_e2e` 6, `crate_isolation` 8, `crossing_e2e` 7, `crossing_nesting_e2e` 2, `crossing_same_node_e2e` 3,
`hull_crossing_e2e` 1,
`p0_gates` 3, `p1_gates` 6, `p2_transfer_gates` 8, `p3_crash_matrix` 6, `p3_orch_kill` 5, `p3_transient` 13,
`realm_lifecycle_e2e` 12, `ship_flight_e2e` 1, `three_shard_round_trip_durable_e2e` 1, `three_shard_round_trip_e2e` 1:
all pass. `cargo fmt` is clean. Clippy (`-D warnings`) is clean on `vd-core`, `vd-node`, `vd-sim` and `vd-wire` (every
target) and on `vd-tests` (its own targets). Outside this change: clippy finds two `type_complexity` lints in
`crates/connection-plane/src/gateway/artifact.rs` (lines 1112 and 1410, a file this change does not touch), and the
workspace's `forest_bench` example does not compile (`Species::DwarfPine` and `Species::Willow` not covered, the
terrain track's file). `frame_conversion_e2e` (its slow chord-error test skipped, as in part 2: it reads no walker
code): 16 pass and 2 fail. The two failures are the reds from before part 1, with the same messages and numbers (D-PHYS-1
item (o)): the chain's set holds `Planet(8)` too, and "0.99 of ticks lossy vs 0.99 clean".

**Not run.** HR5's coverage, the cluster gates (B74), `galaxy_adopt_measure`, `voxel_pins`, the `vd-bins` tests,
`vd-connection-plane` and the client.

**Registered (not built).**
- The saga's subject key: a hull's saga is keyed by its realm (`DirectoryKey::Ship`), and the stub's re-home reads only
  an entity key (`re_home_no_entity`). So a hull's re-home uses no bytes (D-37: "Realm/Ship re-home owed").
- The rows take the stub's stores, not the binding trait's `World` and `Entity` (D-31).
- The login still makes a player (B145's interim) until P7's saved player record.
- D-31's version floor at PREPARE, a hull's own push over the gap, and the items that part 2 registered.
- A re-home's gap past the ledger's window (52 ticks at the game's step, 1.04 s) is not stepped: the thing resumes from
  its flushed place and speed (row g). A crossing's promote past the window does the same. A real forward re-home fires
  only after two waits: the death's confirmation (three failed dials, whose run spread is 60 ticks at 50 Hz,
  `transport_run_spread_ticks(3, 3, 50 ms, 5 s, 50)`), then the saga's abort budget (24 ticks by default,
  `DEFAULT_ABORT_DEADLINE_TICKS`, counted from the first promote timeout that sees the confirmed death). So if the
  destination dies after the flush, the gap is at least 84 ticks (1.68 s). That is past the window: 52 ticks, or 77 under
  a demand orchestrator, whose hand-off hold is the arrival shield (76 ticks by the defaults at 50 Hz). The player then
  resumes from the flush's place and speed. A walker loses its walk over the gap, and a player who falls with the switch
  off falls again from the flush's place. If the destination dies before the flush, the two waits overlap, and the gap
  can be inside the window (the crash matrix's reading: 38 ticks, stepped). NOT MEASURED in a process cluster.
- ★ A KIND WITH NO ROW STRANDS AFTER THE COMMIT (found by the second review in the saga's code). The crossing rides the
  commit's batch (`EmitCrossing` beside `CommitAuthority`), so the destination refuses a kind with no row after the
  directory's commit. The route swaps, the source demotes the thing to a ghost, the destination defers the promote (no
  `STUB_CROSSING_STEP` journal), and the saga re-drives the promote without end. No shard owns the thing whole. So a third
  kind is not supported today: its row must exist, or the refusal must move to PREPARE (D-31's floor), before the commit.
  G-KIND-ROUTE measured the destination's refusal only, not the saga's end. ★ CURED BY §3.35 in one build: the source
  asks the table before it requests and keeps the thing (`crossing_kind_held`); §3.36 holds the run. D-31's floor for a
  cluster of mixed builds stays owed (an SL6 ask).
- Wire minor 50 rests on the track's reading of PH33's point 1 as the SL6 YES to PH32's one question. The owner's word
  "Commit and proceed" (2026-12-14) committed it with the rest; that word is not a ruling on the minor. A later word can
  reverse the reading; the re-home then carries the pose alone, as in part 2.
- A re-home that its target refuses strands the thing (the twin of part 2's (r)). The re-home's commit names the target
  at the bumped fence before the adopt; the target acks nothing; the saga re-drives the adopt at each timeout without
  end (D-37 Slice 2d: a re-homed promote never aborts). The thing is held nowhere. In a one-build cluster this needs a
  defect: a pose alone reaches a target only where the saga holds no bytes (a saga written by an older build), and bytes
  that do not restore are bad bytes. Before PH33 the same path built a stand-in player.

Example: a player hovers over the home planet's sea with the switch on and crosses into a hull's realm. The hull's shard
dies after the directory's commit. The orchestrator ships the pose and the player's 104 bytes to the shard that owns the
realm of the pose: the planet's shard. The planet's shard lands the player with the suit's switch on, and the player
hovers on. At rest, the player stands where the flush
placed it, within the ledger's window or past it. A player who fell with the switch off would resume its fall from the
flush's place if the gap passed the window.

### 3.35 The source keeps a thing whose kind has no row (2026-12-14; the owner's word "Commit and proceed"; written before the build and before any run)

**The defect (registered in §3.34).** A durable crossing of a kind with no row strands the thing. The crossing rides the
commit's batch, so the destination refuses it after the directory's commit. The source demotes the thing to a ghost, the
destination never promotes it, and the saga re-drives the promote without end.

**Why the source, and not PREPARE (read in the code).**
- The destination's input slot (`OpenInputSlot`) goes out at the gateway's `apply_commit`, after the commit. A refusal
  there is the same strand.
- PREPARE (`PrepareSubscribe`) goes to the gateway and names no subject. The subject reaches the gateway first on
  `CommitAuthority`.
- A hull's exterior walk has no PREPARE: it starts at the flush.

So a refusal at the destination or at the orchestrator before the commit needs new data on the wire (an SL6 ask). In one
build, the table of kinds gives the same answer on every shard. So the source is the earliest shard that can know, and it
needs no new data.

**The design (each item the track's decision under PH30).**
1. **One predicate on the table** (`kinds::crosses`): a thing can cross on a durable lane when its kind has a row (a
   child or an occupant). The receiver's refusal (`land`) reads the same row, so the two answers cannot differ.
2. **The source asks before it requests** (`containment::fan_out_crossing`), on the two durable lanes only: the
   occupant's (`CrossingRequest`) and the exterior's (`ExteriorCrossingRequest`). A thing whose kind has no row gets no
   request, no latch and no re-drive. The source counts it (`crossing_kind_held`) and arms the dwell (`last_commit_tick`),
   so it decides again once per dwell (`k_dwell`, 5 ticks by default). The thing stays whole at the source, and the law
   steps it there.
3. **The transient lane does not ask.** Every transient kind crosses by the batch (`adopt_transient_batch`), which holds
   any transient kind. The table has no row for a transient kind and needs none.
4. **The receiver's refusal stays** as the second guard (`crossing_kind_refused`).

**What it is not.** It is not D-31's floor. The floor lets the orchestrator refuse, at PREPARE, a destination that cannot
hold the kind in a cluster of mixed builds: each shard states its known kinds when it joins. That is new data (an SL6
ask), and it stays owed until a cluster runs mixed builds.

**Reachability (read in the code).** Today no production code makes a durable thing whose kind has no row: the login makes
players (`dot.rs`), and the hull tools make hulls. So the strand cannot happen in today's game. The fix makes the next
durable kind safe before its row exists.

**CORRECTED (the wording of PH33's record).** The table's examples, item (aa) and G-KIND-ROUTE's doc named a dropped block
as the kind with no row on the durable lane. In the real flow a dropped block is transient: it crosses by the batch and
never rides the durable envelope. The durable kind with no row today is `NamedConstruction`. The example of `land` also
said "the saga times out and aborts". After the commit the saga never aborts: it re-drives the promote.

**Example.** A named construction (a future durable kind with no row yet) drifts out of a hull's realm. The hull's shard
asks the table, finds no row, keeps the construction and requests nothing. No saga starts, and the directory never moves
it. A player at the same place crosses as before.

**The gates (written before the run; PH-Q14).**
1. **G-KIND-HELD (a), the occupant's lane.** A `NamedConstruction` dot walks into a child realm. Over the run (the dwell
   passes at least once):
   - no `CrossingRequest` goes out;
   - `crossing_kind_held` is 1 at the first decision, and 2 after one more dwell (exact counts);
   - no latch (`RequestInFlight` holds nothing for it);
   - the dot stays in the shard's table, owned.

   The control: a player dot at the same place in the same rig gets exactly one `CrossingRequest`.
2. **G-KIND-HELD (b), the exterior's lane.** A driven child of kind `NamedConstruction`, whose exterior this realm holds,
   leaves its parent's bound: no `ExteriorCrossingRequest`, `crossing_kind_held` 1, no latch. The control: the hull of
   today's test gets exactly one request.
3. **G-KIND-BOTH-SIDES.** For each kind in `EntityKind::ALL` and for an unknown tag:
   - the receiver refuses a durable crossing by its kind (`crossing_kind_refused` moves) if and only if `crosses` says no;
   - on the occupant's lane, a thing of a durable class gets a request if and only if `crosses` says yes. A thing of a
     transient class takes the transient lane, as before.
4. **G-IDENTICAL.** Gates 1 and 2 run on two shard kinds (a star system's shard and a planet's shard) with equal results.
5. **The older gates that can see a change** pass unchanged: the containment, crossing and kinds tests of `vd-sim`, the
   fence (`crate_isolation`), and the scenario files `p3_transient`, `crossing_e2e`, `hull_crossing_e2e` and
   `ship_flight_e2e`.

No tolerance changes. A failure is recorded as FAILED, with its numbers.

### 3.36 §3.35's run (2026-12-14; the tolerances of §3.35, unchanged)

1. **G-KIND-HELD (a) and (b), with G-IDENTICAL: PASS at the first run.** The star system's shard and the planet's shard
   give equal results.
   - The occupant's lane: the named construction gets no `CrossingRequest`. `crossing_kind_held` is 1 at the first
     decision and 2 after one more dwell. No latch holds it. The dot stays in the shard's table, owned at its fence
     (`Fence(1)`).
   - The control on that lane: a player at the same place gets exactly one request and one latch, and the counter stays
     0.
   - The exterior's lane: the construction gets no `ExteriorCrossingRequest`, the counter is 1, and no latch holds it.
   - The control on that lane: the hull of today's test gets exactly one request and one latch.
2. **G-KIND-BOTH-SIDES: PASS at the first run.** The test reads the seven kinds of `EntityKind::ALL` and one unknown tag
   (99).
   - The receiver refuses a durable crossing by its kind exactly where `crosses` says no.
   - On the occupant's lane, a durable kind gets one request exactly where `crosses` says yes. Where it says no, the
     source keeps the thing (the counter 2 at the end).
   - A transient kind and the unknown tag get no durable request and no count. The gate reads only these two numbers;
     the transient lane itself is held by `p3_transient` (13 pass, item 4).
3. **The control (the discrimination check).** The track turned the two checks off in a copy of the source. Both new
   gates FAILED, as they must, at the named construction (tag 2):
   - G-KIND-BOTH-SIDES read (1, 1, 0) against the expected (1, 0, 2);
   - G-KIND-HELD saw a request and a latch for the construction.

   The track then restored the source from the copy and checked the restore (the two real checks, no disabled one).
4. **The older gates (§3.35's gate 5): PASS.**
   - The containment, crossing, kinds and transients tests of `vd-sim`: 150 pass.
   - The whole `vd-sim` library set: 773 pass, 0 fail, 7 ignored (218 s).
   - The kinds tests again, after the doc comment below changed: 10 pass.
   - The scenario files: `crate_isolation` 8 (the crossing fence holds), `crossing_e2e` 7, `crossing_nesting_e2e` 2,
     `crossing_same_node_e2e` 3, `hull_crossing_e2e` 1, `p3_crash_matrix` 6, `p3_transient` 13, `ship_flight_e2e` 1.
   - `cargo fmt` and `cargo clippy` (all targets, `-D warnings`) are clean on `vd-sim`, run again on the final source
     after the doc comment of item 5.
5. **CORRECTED after the run (a comment only).** G-KIND-ROUTE's doc now says that a dropped block is transient in the
   real flow. The test's dropped block stands for any durable crossing of a kind with no row that a source did not keep.
   No assert changed.
6. **Not run:** HR5's coverage of the new lines and the cluster gates (B74). No file of `vd-bins`,
   `vd-connection-plane` or the client changed.
7. **Not committed at the run.** The owner's word "Commit and proceed" committed part 2 and PH33 (`20667c02`). This fix
   waited for its own commit word. ★ COMMITTED LOCALLY on PH36's word, with F1 (`75e3368f`), pushed by PH41.

Example: a named construction drifts out of a hull's realm. The hull's shard keeps it and counts it once a dwell (5
ticks). No saga starts. A player at the same place crosses as before.

### 3.37 F1, the hull's re-home (2026-12-14; ruling PH35, "Please proceed with your plan"; written before the red test, the build and any run)

**What the code does today (read in the code, not run).** A hull's exterior crosses on its `Ship` key. At the
directory's commit the walk sends the crossing envelope to the destination and the demote to the source together. At the
demote the source RELEASES the hull (`exterior::release_exterior`): it takes the hull off its roster and out of its
moving children's book, and drops its lease. When the destination's shard dies after the commit, four things break:
1. The orchestrator confirms the death and waits the abort budget (24 ticks). Then it re-homes the hull to the live
   owner of the flushed pose's realm (`select_rehome_target`). For an upward crossing, that owner is the source. The
   re-home's commit moves the `Ship` key to the source, but `build_rehome` stops on the `Ship` key (`rehome.rs:41`). So
   no adopt goes out (the log says "ReHomeAdopt skipped"), and the saga re-drives the adopt every 8 ticks without end.
2. The target refuses every key that is not an `Entity` key (`re_home_apply`, counted `re_home_no_entity`).
3. The saga machine enters `Promoting` from the re-home's commit with `dest_delivered: false`. An exterior walk has no
   observer to deliver to, so its saga can never end, even after the target's ack. The exterior's first commit takes
   `dest_delivered: true` for this reason; the re-home's commit does not.
4. A loop. When the hull is back at its old parent, the old parent's containment asks again to move it, because the hull
   is outside its shell. The orchestrator starts that crossing toward the dead destination. The commit, the release, the
   time with no holder and the re-home come again, without end.

**CORRECTED (the F1 text of `docs/investigation/2026-12-14/physics_plan.md` §4.1, read in the code before any build).**
- The text said "only the source holds the hull, as a frozen ghost". The source releases the hull at the demote, so
  after the death NO shard holds it. The re-home must adopt the hull from its bytes; there is no held copy to flip.
- The text named three parts. The code shows four: items 3 and 4 above are new.

**The cure (each item the track's decision under PH30).**
1. **The orchestrator** builds the re-home of an exterior walk's `Ship` key by the rule that `build_crossing` already
   uses (one helper for both): the key names the hull's entity. A `Ship` key outside an exterior walk, a `Realm` key and
   a `Session` key still build nothing. The wire does not change: the re-home command already carries any key and the
   thing's bytes (`PoseAndState`, minor 50, ruled by PH35). So there is no SL6 ask and no ledger entry.
2. **The saga machine** enters `Promoting` from a re-home's commit with `dest_delivered` equal to the walk's exterior
   flag, as the exterior's first commit does. The target's ack then ends an exterior walk (`Done`). An occupant's
   re-home does not change.
3. **The target** routes the re-home by the form of its key, the directory's own key space (as `build_crossing` does):
   - An `Entity` key lands an occupant. This is today's code, unchanged (moved into its own function).
   - A `Ship` key lands a child realm. The thing's row on the table of kinds must be a child, else the target refuses
     it (`re_home_state_refused`). A pose with no bytes builds nothing (`re_home_without_state`). The target places the
     pose and the spin from the bytes by the call of the crossing's receiver (`place_arriving_motion`; else
     `arrivals_unplaceable`). Then it adopts the exterior from its bytes (`exterior::adopt_child`, the effect of
     `adopt_exterior` with no journal and no ack; unreadable bytes are refused, `exterior_arrival_refused`).
     `adopt_exterior` keeps its journal and its ack as before.
   - A landed re-home counts `re_home_adopted`, is journaled on `RE_HOME_STEP` and is acked (`PromoteAck`), as today.
     A refusal is not journaled and not acked, as today.
   - The realm head's `ReHome` arm passes the stores that a child lands in: the roster, the moving children's book, the
     exterior leases, the lineage owed and the tick.
   - The adopt makes the target the hull's parent again. It holds the lease at the re-home's fence. It owes the hull
     its lineage, so the hull is told. It steps the hull over the gap by its own law (S1.9's arrival,
     `placement::live_arrivals`).
4. **The orchestrator starts no crossing toward a dead destination.** `handle_crossing_request` and
   `handle_exterior_crossing_request` read the liveness latch of the destination realm's owner (`is_latched_dead`: a
   failed delivery sets it, and any message from that node clears it). When the latch is set, no saga starts. The
   orchestrator counts the request (`crossing_dest_dead`) and replies nothing, as it does for a destination with no
   head. The source re-drives the same request, aborts locally after its budget and asks again after its dwell (all
   unchanged). The thing stays whole at its source, and the law steps it there. When the dead realm comes back on the
   same node (its first message clears the latch) or on another node (a new head), the next request starts the crossing.
   - The transient lane does not change: a transient batch toward a dead destination is an accounted loss by design
     (D-7d). Registered for S1.8.
   - A destination that dies when the orchestrator sends it nothing is not latched yet. Its first crossing commits, the
     re-home brings the thing back after the budget, and that crossing's failed sends set the latch. So there is at most
     one round.

**Example.** A hull flies out of System 7 toward the galaxy. The galaxy's shard dies just after the directory's commit,
and System 7 has let the hull go. About 40 ticks later (the confirmation and the abort budget), the orchestrator
re-homes the hull to System 7 with its exterior bytes. System 7 adopts the hull at the flushed place, steps it over the
gap and tells the hull that System 7 is its parent. The hull's next push reaches System 7 with the same six numbers.
System 7 asks again to move the hull into the galaxy. The orchestrator sees that the galaxy's shard is dead and starts
nothing, so the hull flies on in System 7.

**Durability and performance (PH35's condition).**
- What a crash of each machine loses:
  - The destination's shard after the commit, on an UPWARD crossing (a hull leaves its parent for the grandparent):
    nothing. The orchestrator's saga holds the pose and the exterior bytes (the redb snapshot), and the re-home lands
    them on the old parent. CORRECTED after the run (§3.39): this holds while the destination stays dead past the
    confirmation and the abort budget, the case that G-HULL-REHOME runs. The other cases (it comes back before the
    re-home, or from its file after it) are read in the code, NOT RUN.
  - The destination's shard after the commit, on a DOWNWARD crossing (a hull enters a child realm, for example a
    planet's realm from its star system): nothing is lost, but the hull is STUCK (read in the code, NOT RUN; the label
    ADDED after the run). The flushed pose is in the dead realm's frame, so the only target that can place it is a live
    owner of that realm. The saga keeps the pose and the bytes and parks until that realm has an owner again (registered
    below; F1 does not cure it).
  - The orchestrator during the re-home: nothing (read in the code, NOT RUN; the label ADDED after the run). The saga
    rehydrates from its snapshot (the state, the pose and the bytes) and re-drives (unchanged). Its liveness latch lives
    in RAM only, so after a restart it can start one crossing toward a dead node before the latch is set again (the
    round above).
  - The re-home's target (read in the code, NOT RUN; the label ADDED after the run): the saga re-drives the adopt. If
    the target is dead too, the saga stays parked until the pose's realm has a live owner (D-37 slice 4, registered).
  - The source before its release: unchanged (D-37 cell 1, the dead source's self-promote).
- The cost: no per-tick path. The target's adopt runs once a re-home (map inserts). The orchestrator's check is one map
  lookup a request. The source's re-drive toward a dead destination is today's re-drive: one request for each thing at
  the boundary each `request_ttl_ticks`, then a local abort and a dwell. So the cost grows with the things at the
  boundary, never with the count of things in the realm (SL9).

**The gates (written before the run; PH-Q14).**
1. **G-HULL-REHOME (`tests/tests/hull_crossing_e2e.rs`; the red test first).** The rig of the ruler switch. The hull
   leaves System 7, and the galaxy's shard dies (`FaultFabric::kill`) at the first step at which the hull's saga reads
   (i) `Demoting` (the commit has happened; the galaxy has not adopted), and in a second run (ii) `Promoting` (the
   galaxy has adopted). In each run:
   - (a) within 1 500 steps of the death, exactly one live shard holds the hull as a driven child, and it is System 7;
     the orchestrator holds no live saga;
   - (b) the directory's head of the hull's `Ship` key names System 7;
   - (c) within 600 more steps the hull's push reaches System 7 again with the identical six numbers
     (`held_drive == sys7_drive`), and the hull's own coord is System 7's plus its level (its lineage told again);
   - (d) for 1 000 more steps with the galaxy's shard dead: a live shard holds the hull on every step, and it is System
     7; from (a) to the end of these steps the orchestrator starts no new exterior crossing
     (`exterior_crossings_started` does not change), and it refuses at least one toward the galaxy (`crossing_dest_dead`
     at least 1);
   - (e) the steps with no live holder (from System 7's release to its adopt) are at most 100: the re-drive deadline
     (8), the abort budget (24), the liveness window (64) and 4 more. Measured and recorded.

   Recorded, not gated: the re-home's gap at System 7 (`arrival_gap_ticks_max`, `arrival_gap_refused`), F2's
   measurement. If a gap is refused, the run states the hull's jump in metres, and F2 is its cure.

   ADDED after the red run (§3.38), before the cure's first run (the red run stopped at (a), so (c) to (e) never ran):
   - (c) also proves that the hull was TOLD. In run (i) the hull's own coord and up-lane name System 7 from its boot,
     so the coord and the six numbers alone can pass with no statement applied. So after the return: the hull's
     `lineage_applied` is larger than at the death; its `lineage_discarded` and `lineage_misrouted` keep their values
     at the death; and System 7 owes the hull nothing (`LineageOwed` does not hold it), which proves that the hull
     stated its facts again.
   - The two kill moments differ: the galaxy's `exterior_adopted` is 0 at the death in run (i) and 1 in run (ii).
2. **The saga machine (`vd-sim`, `saga.rs`).** An exterior walk's re-home commit enters `Promoting` with
   `dest_delivered: true`, and the target's ack ends it (`Done`, `Tombstone`). An occupant's re-home commit is unchanged
   (`dest_delivered: false`). Exact states and actions.
3. **The orchestrator (`vd-node`).**
   - `build_rehome` builds a `ReHome` for an exterior walk's `Ship` key, with the pose and the bytes verbatim. It builds
     none for a `Ship` key outside an exterior walk, and none for a `Realm` key (the old test, unchanged).
   - Each request handler starts no saga toward a latched-dead destination and counts `crossing_dest_dead` (1). After a
     message from that node, the same request starts the saga (`crossings_started` or `exterior_crossings_started` 1).
4. **The target (`vd-sim`, the kinds tests).**
   - A re-home of a hull's `Ship` key with its exterior bytes adopts the hull: it is on the roster as this realm's child
     and in the moving children's book, its lease is at the re-home's fence, its lineage is owed, one `PromoteAck` goes
     out, and `re_home_adopted` and `exterior_adopted` are 1. A redelivery acks again and adopts nothing more
     (`re_home_redelivered` 1).
   - The same key with the pose alone is refused (`re_home_without_state`), with no ack. With unreadable bytes it is
     refused (`exterior_arrival_refused`), with no ack, and a later redelivery with good bytes adopts (the refusal was
     not journaled). A player's id under a `Ship` key is refused (`re_home_state_refused`), with no ack.
   - G-IDENTICAL: the first case on a star system's shard and on a planet's shard, with equal results.
5. **The older gates that can see a change pass unchanged:** the handoff, kinds, containment, crossing and saga tests of
   `vd-sim` (G-REHOME-RESTORE a–g keep their counts, and a `Realm` key still counts `re_home_no_entity`); the
   `saga_runtime` tests of `vd-node`; the scenario files `hull_crossing_e2e` (the old test), `p3_crash_matrix`,
   `p3_orch_kill`, `crossing_e2e`, `crate_isolation` and `ship_flight_e2e`.
6. **The control (the discrimination check).** The track turns each of the four parts off in turn, in a copy. With each
   part off, G-HULL-REHOME must fail. The track restores the source after each.

No tolerance changes. A failure is recorded as FAILED, with its numbers.

**Registered, not built.**
- A downward crossing whose destination dies after the commit parks until the destination's realm has a live owner
  again. The flushed pose is in the destination's frame, so the owner of that realm is the only target that can place it
  (the same for an occupant; D-37 slice 4).
- The steps with no live holder (gate 1e): the hull flies with no parent to author it for that time. Their length is
  D-37's confirmation and budget.
- The re-home's gap past the ledger's window (F2).
- A LOSS PATH found in the reading for F1, before F1 and not changed by it: an exterior that its destination refuses
  after the commit is held nowhere. The destination journals the crossing's step before it reads the bytes, so it
  refuses only the first delivery; and its promote acks a `Ship` key without a check that it holds the exterior. So the
  walk ends `Done` while the source has released the hull. Two refusals reach it: unreadable bytes (a mixed build or a
  defect) and a destination realm that is not the shard's own realm (a shard that co-hosts the destination realm). F1
  keeps `adopt_exterior`'s order byte for byte. The cure (the promote acks a `Ship` key only where the exterior is held,
  and D-31's floor refuses at PREPARE) is registered (D-PHYS-1).

### 3.38 F1's red run (2026-12-14; the tolerances of §3.37, before any cure)

The red test G-HULL-REHOME (§3.37 gate 1) ran on the code of §3.36 with one inert addition: the orchestrator's counter
`crossing_dest_dead` and its getter, which nothing sets yet, so the test compiles.

1. **(i) The galaxy's shard dies at the commit (the saga reads `Demoting`): FAILED at (a).** For 1 500 steps after the
   death, no live shard held the hull (1 500 steps with no live holder).
   - The orchestrator's one live saga read `Promoting { new_fence: Fence(3), promote_acked: false, dest_delivered:
     false, rehome_target: Some(NodeId(3)) }`. So the re-home's commit had moved the hull's `Ship` key to System 7
     (`NodeId(3)`) at `Fence(3)`, and the directory named System 7.
   - System 7 had released the hull (`exterior_released` 1) and received no re-home: `re_home_adopted`,
     `re_home_no_entity`, `re_home_without_state` and `re_home_state_refused` were all 0. So the orchestrator built no
     adopt (break 1 of §3.37), and the saga re-drove nothing that could land.
   - The hull kept its push going (`child_drive_sent` 1 555), and no shard took it.
2. **(ii) The galaxy's shard dies after its adopt (the saga reads `Promoting`): FAILED at (a), with the same numbers**
   (the hull's `child_drive_sent` 1 557).
3. Breaks 3 and 4 of §3.37 cannot show in this run: the run stops at the first break.

Example: the hull flies out of System 7, and the galaxy's shard dies at the commit. The directory says that System 7
holds the hull again, but System 7 holds nothing, and the hull flies on with no parent for the whole run.

### 3.39 F1's run (2026-12-14; the gates and tolerances of §3.37, written before the run; NOT A RULING; COMMITTED LOCALLY on PH36's word, pushed by PH41)

The cure of §3.37 (items 1–4) ran against the gates of §3.37. No tolerance changed. Each item is the track's decision
under PH30.

1. **G-HULL-REHOME (gate 1): PASS at the first run with the cure, in both runs.**
   - (i) The galaxy's shard dies at the commit (the saga reads `Demoting`; the galaxy's `exterior_adopted` is 0 at the
     death):
     - (a) System 7 holds the hull again 36 steps after the death, and the orchestrator holds no live saga.
     - (b) The head of the hull's `Ship` key names System 7.
     - (c) The hull's push reaches System 7 again with the identical six numbers. The hull applied System 7's statement
       (`lineage_applied` grew), discarded and misrouted none, and stated its facts again (System 7 owes it nothing).
       Its own coord is System 7's plus its level.
     - (d) For 1 000 more steps System 7 holds the hull at every step. The orchestrator starts no new exterior crossing
       (`exterior_crossings_started` stays 1) and refuses 18 requests toward the dead galaxy (`crossing_dest_dead` 18).
     - (e) 34 steps have no live holder (the tolerance: at most 100).
   - (ii) The galaxy's shard dies after its adopt (the saga reads `Promoting`; the galaxy's `exterior_adopted` is 1 at
     the death): the same, with the return 34 steps after the death and 32 steps with no live holder.
   - Recorded, not gated: the re-home's gap at System 7 is 36 ticks at most, and no gap is refused
     (`arrival_gap_refused` 0). The gap lies inside the rig's window, so F2 does not show in the rig. System 7 counts
     `re_home_adopted` 1, `exterior_adopted` 1 and `lineage_stated` 1 in each run.
   - The old test in the same file keeps its numbers ("berth 7 steps, out 56, told 2, down 528, told again 2").
   - ADDED at the test's build, before its first run past (a) (the red run stopped at (a)): System 7 holds the hull at
     every step of (c) too. ADDED after the first green run: one printed line with the started and the refused counts (a
     print only).
2. **The saga machine (gate 2): PASS** at the first run
   (`saga::exterior_walk_tests::g_hull_rehome_saga_a_hulls_re_home_ends_at_the_targets_ack`). An exterior walk's re-home
   commit enters `Promoting` with `dest_delivered: true`, and the target's ack ends the walk (`Done`, `Tombstone`). An
   occupant's re-home commit keeps `dest_delivered: false`.
3. **The orchestrator (gate 3): PASS** at the first run, three tests in `crates/node/src/saga_runtime/tests.rs`:
   - b: `build_rehome` builds the hull's re-home with the hull's key, the new fence, the pose and the bytes verbatim. A
     `Ship` key outside an exterior walk builds none.
   - c and d: with the destination latched dead, the occupant's request and the exterior's request start no saga and
     count `crossing_dest_dead` 1; nothing goes to the source or the gateway. After the destination's lease renewal (the
     message from that node), the same request starts the saga (`crossings_started` 1, `exterior_crossings_started` 1).
4. **The target (gate 4): PASS** at the first run, two tests in `crates/sim/src/stub/tests/kinds.rs`:
   - e: the hull's re-home with its exterior bytes adopts the hull on a star system's shard and on a planet's shard,
     equal bit for bit (G-IDENTICAL). The hull is on the roster at 310 m (its gap of two ticks stepped) and in the
     moving children's book with the speed and the spin unchanged. Its lease is at the re-home's fence, its lineage is
     owed, and the directory is asked who runs it. One `PromoteAck` goes out, and `re_home_adopted` and
     `exterior_adopted` are 1. A redelivery acks again and adopts nothing more (`re_home_redelivered` 1).
   - f: a player's id under a `Ship` key (`re_home_state_refused`), the pose alone (`re_home_without_state`) and
     unreadable bytes (`exterior_arrival_refused`) each land nothing and ack nothing. The good bytes after them adopt
     the hull as a first delivery (`re_home_redelivered` 0).
   - ADDED at the build, before the run: in e, the checks of the place (310 m), the speed, the spin and the directory's
     head read, all from the exterior's arrival test. In f the player's case has its own transfer, so the hull's later
     delivery is not read as the player's step.
5. **The older gates (gate 5): PASS.** vd-sim 776 pass (7 ignored, as before; 773 and 3 new); vd-node 215 pass (212 and
   3 new); the scenario files `hull_crossing_e2e` 3, `p3_crash_matrix` 6 (its PH33 reading unchanged: flipped 1, adopted
   1, redelivered 9, the gap 38 ticks), `p3_orch_kill` 5, `crossing_e2e` 7, `crate_isolation` 8 (the fence) and
   `ship_flight_e2e` 1. fmt and clippy (`-D warnings`) are clean on vd-sim, vd-node, vd-wire and vd-tests.
   - A reading, not a gate (a temporary print in the two new arms; the file restored and checked identical): the new arm
     fires 0 times in `crossing_e2e`, `p3_crash_matrix` and `p3_orch_kill`. So no older scenario meets a dead
     destination at a request, and their results do not depend on item 4.
6. **The control (gate 6): each part off FAILS G-HULL-REHOME in both runs.** Each file was restored and checked
   identical after its run, and the restored tree passes again (3, 3 and 3).
   - Part 1 off (the re-home's build reads the occupant's rule): FAILED at (a), as in the red run. No adopt goes out;
     1 500 steps have no live holder; System 7's re-home counts are all 0.
   - Part 2 off (the re-home's commit takes `dest_delivered: false`): FAILED at (a). System 7 adopts the hull
     (`re_home_adopted` 1; 34 and 32 steps with no live holder), but the saga stays live in `Promoting { promote_acked:
     true, dest_delivered: false }` for 1 500 steps.
   - Part 3 off (the target counts a `Ship` key as `re_home_no_entity`): FAILED at (a). System 7 refuses the re-home 184
     times, and no shard holds the hull for 1 500 steps.
   - Part 4 off (no check of the destination's latch): FAILED at (d). The log shows the failed assertion only: no live
     shard holds the hull, where (d) wants System 7. CORRECTED after the run, the rest is a reading of the code, not
     shown by the log: after the return, System 7 asks again to move the hull, the orchestrator starts the walk toward
     the dead galaxy, and System 7 releases the hull.

7. **ADDED after the run (a review of F1's claims; each tolerance written here before its own run).**
   - e: the target's own store holds the hull's berth row, the row that a restart re-plants. `hull_target` gains a
     store in memory (`RealmStore`). After the first tick the store holds exactly one berth row: for the hull, at
     `Fence(9)`, its offset equal bit for bit to the hull's centre on the roster (310 m). After the redelivery the rows
     do not change. The star system's shard and the planet's shard write the same rows (inside G-IDENTICAL).
   - f: the three refusals write no berth row. The good bytes after them write one row, for the hull, at `Fence(9)`.
   - g (a new test): a re-home of the hull whose pose is in a frame that this realm cannot place (a planet's frame that
     System 7 does not hold) lands nothing. `arrivals_unplaceable` is 1; no `PromoteAck` goes out; the hull is not on
     the roster, not in the moving children's book and holds no lease; no berth row is written; `re_home_adopted` and
     `exterior_adopted` stay 0.
   - The run: e, f and g PASS at the first run (`cargo test -p vd-sim --lib g_hull_rehome`: 4 pass, with the saga's
     test). In e the berth row's offset is the roster's 310 m bit for bit on both shard kinds. fmt and clippy (`-D
     warnings`) are clean on vd-sim.
8. **Found after the run (read in the code, NOT RUN): a realm that comes back from its file re-plants a hull that the
   directory names elsewhere.** Registered (D-PHYS-1 (ii)); its cure is F1b in
   `docs/investigation/2026-12-14/physics_plan.md`.
   - At its boot a shard re-plants every berth row of its realm's file (`crates/bins/src/bin/shard.rs`,
     `read_realm_store`): the hull goes back on the roster as a built child. The realm holds no lease for it, so it asks
     for one at each run of its grants' system (`exterior_keys_wanted`, a `LeaseGrant` at the first fence; each tick, by
     a reading). The directory refuses and answers with the head. When the head names another shard,
     `resolve_exterior_head` drops the lease only (there is none). The roster row and the berth row stay.
   - So the realm holds a STALE COPY of the hull for ever: it authors a placement that it does not own and sends one
     lease request a tick. Nothing is lost: the directory and the hull's true parent are right. What the copy sends to
     the hull, and whether a window draws it, is not read to the end.
   - Two ways in, both older than F1 (CORRECTED before the report: the first text called the second way F1's, and it did
     not read the saga for the first). (1) A source shard that dies after the directory's commit and before its demote,
     and is confirmed dead: the saga self-promotes the destination (D-37 cell 1) and sends the source nothing more, so
     the berth row stays in its file. While the source is not confirmed dead, the saga re-drives the demote, and the
     demote deletes the row (read in `saga.rs`). (2) In run (ii) the galaxy adopts the hull and writes its berth row;
     then it dies, the re-home's commit moves the hull's key to System 7 (§3.38 shows that commit before F1), and the
     galaxy comes back from its file. What F1 changes: System 7 now holds the hull, so the copy duplicates a live hull.
     Before F1 the copy was the hull's only trace.
   - The rig cannot show it: its shards hold no file, and the boot's re-plant is in the shard program (`vd-bins`).
   - The cure (the track's proposal, F1b): at a `Ship` head that names another shard at a fence past the berth row's own
     fence, the realm releases the child whole, as at a demote (`release_exterior`: the roster, the moving children's
     book, the tables and the berth row). At the berth's own fence the head can name the realm's own old node (its own
     restart before the reaper clears the record), so the realm keeps the child there: a release there would lose the
     hull. An absent head keeps today's rule. Its red test needs a rig in which a shard comes back from its file.
   - Not covered by the proposed cure (inferred from the code, NOT RUN): a realm that is cut off from the orchestrator
     past the confirmation, but stays alive, keeps the hull and its lease in RAM. The liveness tracker counts a long cut
     as a death (its own text: "an ongoing partition"). The realm's lease renewals get no reply (`LeaseRenew`,
     `orchestrator.rs`), and it asks for no head while it holds the lease, so it never reads the head that names System
     7. With F1 System 7 holds the hull too: a duplicate. Before F1 the realm was the only holder. Whether D-3's
     self-fence or another message releases it is not read. F1b's design answers this before the records call F1b the
     whole cure.

Example: the galaxy's shard adopts a hull, writes its berth row and dies. The re-home brings the hull back to System 7.
An hour later the galaxy's shard restarts from its file and puts the hull on its roster again. The directory says that
System 7 holds the hull, so the galaxy drops only the lease, keeps the row and asks for the lease again each tick.

**Durability and performance (PH35's condition), as measured.** CORRECTED after the run: the first text said "On an
UPWARD crossing, nothing" with no condition, and it did not say which claims a run shows. Only the first claim of the
second list ran.
- The build adds no per-tick path. The target's adopt runs once a re-home. The orchestrator's check is one map lookup a
  request. In the rig the orchestrator refused 18 requests for one hull in the steps after its return (the told wait and
  1 000 more steps): the source's re-drive and dwell, unchanged. So the cost grows with the things at the edge of a dead
  realm, never with the count of things in a realm (SL9).
- What a crash of each machine loses:
  - The destination's shard after the commit, on an UPWARD crossing, while it stays dead past the confirmation and the
    abort budget: nothing (RUN: G-HULL-REHOME (i) and (ii)).
  - The same destination when it comes back on the same node before the re-home starts: nothing (read in the code, NOT
    RUN). Its first message clears the latch, and the saga's re-drive in `Promoting` sends the crossing's envelope again
    with the promote, so it adopts the hull before it acks. The rig cannot show it: its `crash` holds the traffic and
    sets no latch, and its `kill` has no return.
  - The same destination when it comes back from its file after the re-home: nothing is lost, but it holds a stale copy
    of the hull (read in the code, NOT RUN; item 8).
  - The destination's shard after the commit, on a DOWNWARD crossing: nothing is lost, but the hull is STUCK until the
    dead realm has a live owner again (read in the code, NOT RUN; registered in §3.37).
  - The orchestrator during the hull's re-home: nothing (read in the code, NOT RUN). The saga rehydrates from its
    snapshot and re-drives.

Example: the hull flies out of System 7, and the galaxy's shard dies at the commit. 36 steps later System 7 holds the
hull again, and the hull's push reaches System 7 with the same six numbers. For the next 1 000 steps the hull flies on
in System 7, and the orchestrator refuses each request toward the dead galaxy.

### 3.40 F1b, the stale copy of a hull (2026-12-14; ruling PH37, "Got it. Please proceed"; written before the red test, the build and any run)

**What the code does today (read in the code, NOT RUN; §3.39 item 8).** A shard's boot re-plants every berth row of its
realm's file on its roster (`read_realm_store`, `boot_world_built`). A re-planted hull has no lease, so the realm asks
for its `Ship` key at `GENESIS.next()` on every tick (`request_pending_grants`). When the directory's reply names
another shard, the realm drops only a lease that it does not hold (`resolve_exterior_head`). It keeps the hull on its
roster and the row in its file, and it asks again on the next tick, without end.

**Six facts that the design reads (read in the code, NOT RUN).**
1. The ship builder writes a new berth row at `Fence::GENESIS` (`build-ship`). Every first lease is asked for and
   granted at `GENESIS.next()` (`request_pending_grants`; `DirectoryCore::grant` takes the asked fence when the key has
   no record). So a hull that was built in place and never crossed has its row at fence 0 and its lease at fence 1.
2. The realm manager starts a realm's new shard under a fresh node id: the launcher's ids only grow and are never used
   again. Each sweep first revokes the `Realm` and the `Ship` keys of every retired node (`reap_retired_heads`). A
   minted node is retired as soon as it leaves the launcher's live set (a kill or a crash). A zombie's `ForceReap` and a
   `Kill` revoke the realm key only, and the new shard starts in a later sweep, after that sweep's reap. So for a minted
   node, the new shard holds its realm head only after the old node's unlocked `Ship` keys are revoked. A `Ship` key
   that a transfer locks stays through the reap.
3. After a revoke the key has no record, and every grant asks at `GENESIS.next()`. So the key's fence starts again at 1
   (for example 9, then 1).
4. A static node (a node that a configuration books, below the launcher's mint band) is never retired. The lease reaper
   skips `Ship` keys (`reap_lapsed_leases`), and a `Kill` or a `ForceReap` revokes the realm key only. So the `Ship`
   keys of a dead static node stay for ever. The realm manager's ledger takes every realm that a shard asks for
   (`record_demand`), so it can start a static node's realm again on a minted node. That new shard then reads heads that
   name the dead static node at the fences that the dead node held. Two links of this path are not read: whether a
   static node's realm is asked for in a real cluster, and whether a minted shard opens the same realm file
   (`VD_REALM_STORE_DIR` is not in `spawn_anchor_keys`, but the process's environment can carry it).
5. D-3's self-fence (`self_fence_lapsed_realm`) clears the realm's authority and its transients only. It does not touch
   the exterior leases, the roster or the berth rows. A realm asks for no head of a child whose lease it holds.
6. No code reads `Berth.fence` except the row's encoder. So a change of that fence, also a change down (9 to 1), breaks
   no reader.

**Why one test of the fence is not sufficient.** The rule "release at a head that names another shard at a fence past
the row's fence" fails in two directions:
- Fact 1: after its own restart, a never-crossed hull's head can name the realm's old node at fence 1, past the row's
  fence 0. The rule then deletes the hull's only row, and the hull is LOST.
- Fact 3: after a revoke, the key's fence starts again below the row's fence. A later crossing commits at fence 2, and a
  stale row at fence 9 stays.
The rule "release at a head that names another node", with no fence, fails at fact 4: the new shard of a dead static
node's realm deletes the rows of hulls that the dead node still names. No shard can hold those hulls, but their rows are
their only durable trace.

**The cure (each item the track's decision under PH30).**
1. **The release.** At a `Ship` head for a direct child of this realm, the realm releases the child whole, as at a
   demote (`release_exterior`: the roster, the moving children's book, the lease, the tables and the berth row), counted
   `exterior_stale_released`, when all four conditions are true:
   (a) the realm did not hold the child's lease before this reply. The realm reads this before `resolve_exterior_head`
       drops a lease. A held child keeps today's rule: a late head drops only its lease.
   (b) the realm holds its own realm head (`RealmAuthority`).
   (c) the head names another node, and no transfer locks it.
   (d) the realm's berth row for the child exists, and the head's fence is past the larger of the row's fence and
       `GENESIS.next()`.
   The checks (a) to (c) read memory only and run first. The check (d) reads one row of the realm's store.
2. **The re-stamp.** At a `Ship` head that names this shard for a direct child (the lease affirmed), the realm writes
   the head's fence into its berth row when the row exists and its fence is different, counted `berth_restamped`. The
   other fields stay bit for bit. The re-stamp never makes a row: a row comes only from an adoption's catch-up
   (`put_berth`), as today.
3. In every other case the realm keeps today's rule.

**Why this cure makes no false release.**
- A minted node's restart: (b) is true only after the reap of fact 2, so then no unlocked head names the dead node. A
  locked head fails (c).
- A static node's restart under the same node id: the head names this shard, so the realm re-stamps and never releases.
- A dead static node's realm on a minted node (fact 4): the head names the dead node at the fence that it held. The
  re-stamp wrote that fence into the row while the node was alive. Else the row's fence is higher (a grant again after a
  revoke) or 0 (the floor). So (d) is false.
- A crossing away from this realm: the directory's commit moves the key to the fence after the one that the realm held,
  and the re-stamp wrote the held fence into the row. So (d) is true.

**What F1b does not cure (registered in DEFERRED, D-PHYS-1).**
- R1, THE FENCE STARTS AGAIN AFTER A REVOKE (fact 3). The re-stamp repairs the holder's own row, not a stale row in
  another realm. Example: the galaxy adopts the hull at fence 9 and dies. F1 brings the hull back to System 7 at fence
  10. Later System 7 restarts on a minted node: the reaper revokes the key, System 7 gets it again at fence 1 and
  re-stamps its row to 1. Then the galaxy comes back with its row at fence 9, reads "System 7 at fence 1" and keeps its
  stale copy. Also, after a revoke, two realms that both hold a row ask for the key at `GENESIS.next()`, and the stale
  realm can win. The root: every grant asks at `GENESIS.next()`. The cure belongs to the directory (a fence that a
  revoke keeps), as its own item.
- R2, THE `Ship` KEYS OF A DEAD STATIC NODE STAY FOR EVER (fact 4, older than F1b): no shard can hold those hulls again.
  F1b keeps their rows; it does not cure the stuck hulls.
- R3, A REALM THAT IS CUT OFF BUT ALIVE (fact 5): it keeps the hull and its lease in RAM. F1b does not cover it. Its
  cure needs its own red test (for example: the realm drops its exterior leases when it loses its realm head, so that
  the one head rule decides).
- R4, THE CRASH WINDOWS: a re-stamp that does not land before a crash gives a false keep in R1's form. A false release
  needs R2's path and also a stale row under an adoption's catch-up write that did not land.

**Durability and cost (PH35's condition), as designed.**
- No per-tick path in a steady state: a realm asks for no head of a child whose lease it holds.
- A child with no lease asks once a tick (today's rule). With F1b the realm reads one row at each reply that passes (a)
  to (c). The realm releases a stale child at its first such reply, and then nothing more happens. A child that F1b
  keeps after (a) to (c) (the stuck hulls of R1 and R2) costs one row read a tick, beside today's request and reply.
  G-BERTH-READ measures that read.
- The re-stamp: one row read for each lease that the realm gets, and at most one row write.
- What a crash of each machine loses:
  - The stale realm's shard after the release's commit: nothing. The row is gone, so a restart re-plants nothing.
  - The same shard before that commit: nothing. The restart re-plants the row again, and the next head releases it
    again.
  - The orchestrator: nothing. Its records are durable, and the realm asks again.
  - The live holder: F1b does not touch its row or its key.

**The rig.** The boot's re-plant is in the shard program (`vd-bins`), and the rig's shards hold no file. So the rig
stands the restart as the boot leaves it: the hull's region on the roster from the start (a built child), the berth row
in the realm's store, and no lease. A real restart is owed in the cluster session
(`docs/investigation/2026-12-14/physics_plan.md`, item 5).

**The gates (each tolerance written before any run, PH-Q14).**
1. G-STALE-HULL, in the stub rig of vd-sim, on two shard kinds (a star system and a planet, as F1's gates). G-IDENTICAL:
   each row gives the same result on both kinds. Each row is one reply from the orchestrator.
   - "Keep" means: the hull on the roster, its berth row bit for bit, no lease, `exterior_stale_released` 0, and a
     request for the key on the next tick.
   - "Release" means: the hull off the roster and out of the moving children's book, no berth row, no lease,
     `exterior_stale_released` 1, and no request for the key on the next tick.
   - The tolerance is exact: counts equal, rows bit for bit.

| # | Row | Realm head | Lease before | Head | Expect |
|---|---|---|---|---|---|
| 1 | fence 0 | not held | no | another node at 1 | keep |
| 2 | fence 9 | held | no | another node at 10 | release |
| 3 | fence 9 | held | no | another node at 10, locked | keep |
| 4 | fence 9 | held | no | another node at 9 | keep (fact 4: a dead static node) |
| 5 | fence 0 | held | no | another node at 1 | keep (the floor) |
| 6 | fence 9 | held | no | another node at 2 | keep: a RESIDUE (R1) |
| 7 | fence 9 | held | no | this shard at 1 | lease 1; the row's fence 1, the rest bit for bit; `berth_restamped` 1 |
| 8 | row 7's store, a restart | held | no | another node at 2 | release |
| 9 | no row | held | no | another node at 10 | keep (no row made) |
| 10 | no row | held | no | this shard at 1 | lease 1, no row made, `berth_restamped` 0 |
| 11 | fence 6 | held | yes, at 6 | another node at 7 | the lease dropped only: on the roster, the row bit for bit |
| 12 | fence 6 | held | no | this shard at 6 | lease 6, the row bit for bit, `berth_restamped` 0 |
| 13 | no store | held | no | another node at 10, then this shard at 1 | keep, then lease 1 |
| 14 | fence 9 | held | no | absent | keep (today's rule) |
| 15 | fence 9 | held | no | another node at 10, two times | release at the first head; the second head changes nothing (ADDED after the red run, before the cure's run) |

2. THE CONTROL: with the release off for one run, rows 2 and 8 fail; with the re-stamp off for one run, rows 7 and 8
   fail.
3. THE OLDER GATES pass unchanged: vd-sim's `g_hull_rehome` tests (4) and the exterior lease tests of `aoi_demand` and
   `containment`; the scenario files `hull_crossing_e2e`, `p3_crash_matrix`, `ship_flight_e2e` and `crossing_e2e`. Their
   rigs hold no realm file, so F1b's store paths do nothing there; they show that the head's arm still works.
4. G-BERTH-READ (a reading with a tolerance): one berth row read on the production store (`RedbStore`, a real file) that
   holds 1 000 berth rows. The tolerance: the median of 10 000 reads is 20 µs or less on this Mac (a debug build, which
   is slower than the release build). If it fails, the design keeps each row's fence in memory beside the facings, and
   the reply's path reads no store.

Example: System 7's shard comes back from its file with the hull that it parked before the hull flew to the galaxy. The
directory says that the galaxy holds the hull at fence 10, and System 7's row says fence 9. System 7 holds its own realm
head, so it releases the hull and deletes the row. The sky shows one hull, at the galaxy.

### 3.41 F1b's red run (2026-12-14; the tolerances of §3.40, before any cure)

The four tests of G-STALE-HULL ran on today's code, with only the two new counts added (no behaviour). Two tests FAILED,
as §3.40 says that they must:
- Row 2 FAILED (the star system's shard, the first kind that the test reads). After the head "another node at fence 10"
  over a row at fence 9, the shard kept the hull on its roster, kept its row bit for bit, held no lease, counted no
  release, and asked for the key again on the next tick. That is the stale copy of D-PHYS-1 (ii), now in a rig.
- Row 7 FAILED. After the head "this shard at fence 1" over a row at fence 9, the shard held the lease at fence 1, but
  its row kept fence 9 (one byte of the row differs: 9, not 1), and `berth_restamped` stayed 0.
- Rows 1 and 9 to 14 PASSED (today's rule keeps the hull in each). Rows 3 to 6 and row 8 were not reached: each test
  stops at its first failed check, and row 8 starts from row 7's file.
- The rig stands the boot's re-plant as §3.40 says: before each reply of rows 1 to 6 the hull was on the roster with its
  row, held no lease and asked for the key (those checks passed). A re-planted hull is not in the moving children's book
  in this rig.

Example: System 7 comes back with the hull that the galaxy now holds. Today System 7 keeps the hull, keeps the row at
fence 9, and asks the directory for the key on every tick.

### 3.42 F1b's run (2026-12-14; the tolerances of §3.40; NOT A RULING; COMMITTED LOCALLY on PH38's word, pushed by PH41)

No tolerance changed. Row 15 of G-STALE-HULL and the deeper file of G-BERTH-READ are ADDED (each before its own run),
and the second control run on row 8 is ADDED after the first control run.

**What was built (each item the track's decision under PH30, as §3.40 designed it).**
- `exterior::settle_berth_at_head`, called in the `Ship` head's arm of `on_directory_reply` (`realm_head.rs`) right
  after `resolve_exterior_head`. The arm reads whether the realm held the child's lease before that call drops a lease.
- A head that names this shard for a direct child: `restamp_berth` writes the head's fence into the berth row when the
  row exists and its fence is different, and commits at once, as `put_berth` does. The other fields stay bit for bit.
  Counted `berth_restamped`.
- A head that names another node: the three checks in memory first (the lease held before, the realm head, the lock),
  then one row read (`berth_fence`), then the release by `release_exterior` when the head's fence is past the larger of
  the row's fence and `GENESIS.next()`. Counted `exterior_stale_released`, with one warning line.
- No wire change, no new data across a realm boundary, no new kind of store row (the re-stamp writes only a row that
  exists).

**G-STALE-HULL: PASS at the first run of the cure, on both shard kinds.** The five tests (rows 1 to 15) passed on a star
system's shard and on a planet's shard, with the same result on both (G-IDENTICAL). Each tolerance was exact, as §3.40
wrote it.
- Row 2: the hull off the roster and out of the moving children's book, no berth row, no lease, one release counted, no
  request on the next tick.
- Row 7: the lease at fence 1; the row is the row at fence 1 with every other field bit for bit; one re-stamp counted.
- Row 8: a new rig on row 7's file (a restart) re-planted the row at fence 1; the head "another node at 2" released the
  hull.
- Rows 1, 3 to 6 and 9 to 14 gave §3.40's results. Row 6 is the residue R1: the hull stays a stale copy.
- Row 15 (ADDED after the red run, before the cure's run): the first head released the hull; a second head changed
  nothing (no second release counted, no request).

**THE CONTROL (§3.40, gate 2), with `exterior.rs` restored byte for byte after each run (compared).**
- The release off for one run: three tests FAILED and two passed. Row 2 FAILED (the hull kept). Row 8 FAILED (row 7
  passed in the same test). Row 15 FAILED at its first head. So rows 2 and 8 fail, as §3.40 says.
- The re-stamp off for one run: one test FAILED and four passed. Row 7 FAILED (the row kept fence 9, `berth_restamped`
  0). Row 8 was NOT REACHED: a test stops at its first failed check, and §3.40 said "rows 7 and 8 fail".
- ADDED after the first control run: a second run with the re-stamp off set aside row 7's two checks (row 7's outcome,
  and the check that row 8 re-plants the re-stamped row) for that run only. Then row 8 FAILED: the hull stayed on the
  roster, its row kept fence 9 (the fence's byte 9), no release was counted, and the realm asked for the key on the next
  tick. So without the re-stamp, fence 2 is not past the row's fence 9. Both files were restored byte for byte
  (compared), and the five tests passed again.

**G-BERTH-READ: PASS** (`crates/io-prod/tests/berth_read_cost.rs`; the production store, `RedbStore`, on a real file; a
debug build on this Mac).
- 1 000 berth rows (a file of 1.5 MiB): one read 5.5 µs at the median (the tolerance 20 µs), 8.0 µs at the 99th
  percentile, 43 µs at the most. With the decode, as `berth_fence` does it: 8.1 µs at the median, 12.0 µs at the 99th
  percentile.
- ADDED before its run, a reading only: the same berth rows with 100 000 other rows of 1 KiB (a file of 257.5 MiB, a
  deeper tree): one read 8.0 µs at the median, 12.0 µs at the 99th percentile; with the decode 10.5 µs at the median,
  16.0 µs at the 99th percentile.
- The reads come after the boot's scan of the berth rows, as in the shard, so the rows' pages are in memory. A planet's
  real store is much larger (its tiles); the reading does not measure a read from a cold disk.

**THE OLDER GATES (§3.40, gate 3).**
- vd-sim's library: 782 passed, 0 failed, 7 ignored (the older timing readings). That is the 777 tests before F1b and
  the five new tests. Among them are the four `g_hull_rehome` tests and the exterior lease tests of `aoi_demand` and
  `containment`.
- The scenario files: `crossing_e2e` 7 passed, `hull_crossing_e2e` 3, `p3_crash_matrix` 6 and `ship_flight_e2e` 1. Their
  rigs hold no realm file, so F1b's store paths do nothing there; they show that the head's arm still works.

**The lints.** `cargo clippy -p vd-sim --all-targets -- -D warnings`, `cargo clippy -p vd-io-prod --test berth_read_cost
-- -D warnings` and the format checks of both crates pass.

**A fact read in the code during the run (NOT RUN).** The production store's `commit` gives the batch to its writer
thread, and `get` reads only the committed state. So a later read sees a re-stamp only after the writer applies it (one
disk sync). A head for the same hull that names another node needs a new ask of this realm, and the realm asks only
after it loses the lease (a lapse or a revoke, many ticks later). So that gap gives no wrong read (inferred, NOT RUN).

**Durability and cost (PH35's condition), as built and measured.**
- In a steady state F1b adds nothing. A held hull gets no head: the renewals get no reply, and every head read in the
  code uses a `Realm` key, never a `Ship` key. CORRECTED by §3.43 (read in the code): the head reads use a `Realm` key,
  or an `Entity` key in the adopt pump, so a realm gets a `Ship` head only as the reply to its own grant ask.
- A re-planted hull that another node holds: one row read and one release, once. Then nothing.
- A stuck hull (R1, R2): one row read a tick, about 8 µs with the decode in a debug build, beside today's request and
  reply. Example: ten stuck hulls in one realm cost about 80 µs a tick.
- A lease that the realm gets: one row read, and at most one row write with its commit. REPLACED by §3.44's measured
  cost (§3.43).
- What a crash of each machine loses: nothing on §3.40's list. R4 stays: a re-stamp that does not land before a crash
  gives a false keep in R1's form, and a false release (a lost hull) needs R2's path, an older stale row and an
  adoption's catch-up write that did not land, all three together.

**What stays owed.** A real restart of a shard from its file (the rig stands the boot's re-plant; the cluster session,
`docs/investigation/2026-12-14/physics_plan.md`, section 5, item 5). HR5's coverage of F1b's lines (B74). The residues
R1 to R4 are registered in DEFERRED (D-PHYS-1 (jj) to (mm)). F1b is not the whole cure of the stale copy: §3.40's fact 5
shows that D-3's self-fence does not release a hull, so a realm that is cut off but alive keeps its copy (R3).

Example: System 7's shard comes back from its file with the hull that it parked before the hull flew to the galaxy. The
directory says that the galaxy holds the hull at fence 10, and System 7's row says fence 9. At the first reply System 7
releases the hull, deletes the row and counts one release. The sky shows one hull, at the galaxy.

### 3.43 F1b CORRECTED after a review of its run (2026-12-14; written before the correction's build and its runs)

A review of §3.42 found three gaps that the gates did not cover. Each is read in the code, NOT RUN:
1. THE RE-STAMP'S WRITE. `restamp_berth` commits once a hull, and the production store's `commit` waits until the batch
   before it is on the disk (`RedbStore::commit`, "block on prior"). So K re-stamps in one drain wait for about K − 1
   disk syncs. Two cases write many rows: the first lease of each hull that was built in place (row 0, lease 1), and
   each hull that crossed in, after the realm's restart on a minted node (row 9, lease 1: the reaper's revoke started
   each key again at 1). G-BERTH-READ timed reads only.
2. THE FIRST LEASE OF A HULL BUILT IN PLACE: the write from 0 to 1 changes no decision, because the release's test
   already raises the row's fence to `GENESIS.next()`.
3. A SECOND HEAD THAT NAMES THIS SHARD: the realm asks on each tick until the lease lands, so a second reply that names
   this shard can come. The production store's `get` reads only the committed state, so the second reply can read the
   old fence and write and commit again. The rig's `MemStore` commits at once and hides this.

The correction (each item the track's decision under PH30):
(a) The re-stamp runs only when the reply gives the realm a lease that it did not hold before the reply (the same "held
    before" that the release reads).
(b) The re-stamp writes nothing when the row's fence and the head's fence are equal after each is raised to
    `GENESIS.next()`.
(c) The re-stamps of one inbound drain are staged (`put` only), and `process_inbound` commits them once after its loop.
    A drain with no re-stamp adds no commit.

The release keeps its commit for each hull (`release_exterior`, which the demote shares). A stale release comes only
from a crossing in flight at a shard's death, so a drain holds few of them; G-RESTAMP-WRITE's third reading shows that
cost.

The record's other corrections:
- §3.42 says that "every head read in the code uses a `Realm` key". CORRECTED (read in the code): the head reads use a
  `Realm` key, or an `Entity` key in the adopt pump; the only revoke that a shard sends is a player's logout, on an
  `Entity` key; the orchestrator's reaper revokes inside the orchestrator and sends no reply. So a realm gets a `Ship`
  head only as the reply to its own grant ask.
- G-BERTH-READ is a timing reading. It is marked `#[ignore]` with its reason, as the track's other timing readings
  (`rest`, `walker`), so the suite does not write its 257 MiB file or test a wall clock on each run. It runs by hand.
- §3.42's line "a lease that the realm gets: one row read, and at most one row write with its commit" is replaced by
  §3.44's measured cost.
- Read in the code for the review (NOT RUN): a source that restarts during a live saga can release the hull by F1b
  before the saga's re-driven demote comes. The demote arm (`on_saga_demote`) then calls `release_exterior` on a child
  that is gone (each step a no-op; the store deletes an absent row) and acks without a condition, so the saga goes on.

The new gates (each tolerance written before its run):
1. G-STALE-HULL, three rows ADDED, in the same stub rig on two shard kinds (G-IDENTICAL). All earlier rows (1 to 15)
   must pass unchanged. Row 18 counts the store's commits with a counting wrapper round the rig's `MemStore` (test code
   only). Each tolerance is exact.

| # | Row | Realm head | Lease before | Head | Expect |
|---|---|---|---|---|---|
| 16 | fence 0 | held | no | this shard at 1 | lease 1; the row bit for bit at fence 0; `berth_restamped` 0 |
| 17 | fence 9 | held | yes, at 1 | this shard at 1 | lease 1; the row bit for bit at fence 9; `berth_restamped` 0 |
| 18 | two hulls, each fence 9 | held | no | this shard at 1 for each hull, in one drain | both leases 1; both rows at fence 1, every other field bit for bit; `berth_restamped` 2; ONE commit of the store in the reply's tick |

2. THE CONTROL: with (a) off for one run, row 17 fails; with (b) off for one run, row 16 fails; with (c) off for one run
   (a commit at each re-stamp), row 18 fails.
3. THE OLDER GATES again: vd-sim's library, `crate_isolation` and the four scenario files of §3.40.
4. G-RESTAMP-WRITE (a reading with a tolerance, marked `#[ignore]` as G-BERTH-READ; the production store on a real file
   with 1 000 berth rows; a debug build on this Mac): one drain's 100 re-stamps (for each row a read, a decode, an
   encode and a staged write; then one commit; no batch in flight before), timed from the first read to the commit's
   return: 5 ms or less (50 µs a hull). Two readings with no tolerance: the same with one batch in flight before (the
   commit waits for it), and the old form (100 re-stamps, each with its own commit). A stale release also commits once a
   hull, so the old form shows that cost too.

Example: a star system with 300 hulls that crossed in restarts on a new node, and the 300 replies come in one drain.
Before the correction the realm commits 300 times and waits for about 299 disk syncs. After it, the realm stages 300
writes and commits once.

### 3.44 The correction's run (2026-12-14; the tolerances of §3.43; NOT A RULING; COMMITTED LOCALLY on PH38's word, pushed by PH41)

No tolerance changed. ADDED before its run: G-RESTAMP-WRITE also counts how many of each drain's commits waited for the
batch before them (the store's own counter), and it checks that each re-stamped row reads back at fence 1 and that each
other row keeps fence 9. CHANGED after the first runs, with the same behaviour: the form of `commit_staged_berths` (see
below); rows 1 to 18 and the three controls ran again after it, with the same results. A first run of the older gates
was stopped before its end, with no result read, when that form changed. ADDED after the older gates' run, before its
own run (a review asked for it): row 18 also counts the commits in its quiet tick before the reply and in its quiet tick
after it, and each must be 0 (a drain with no re-stamp adds no commit). Its control: for one run the commit after the
drain runs without the flag's test, and row 18 must fail. CORRECTED after the older gates' run, a comment only: the doc
of `berth_restamped` still named the first lease of a hull built in place, which (b) no longer writes. The older gates
then ran once more, on the final code.

**What was built (each item the track's decision under PH30, as §3.43 designed it).**
- (a) `settle_berth_at_head` calls `restamp_berth` only when the realm did not hold the child's lease before the reply.
- (b) `restamp_berth` writes nothing when the row's fence and the head's fence are equal after each is raised to
  `GENESIS.next()`.
- (c) `restamp_berth` stages its write (`put` only) and sets the drain's flag. `process_inbound` holds the flag
  (`berths_staged`) and passes it through `on_directory_reply`. After its loop it calls `commit_staged_berths`, which
  commits the store once when the flag is set.
- CHANGED after the first runs: `commit_staged_berths` first tested the flag and the store as two values. Now it filters
  the store by the flag (`Option::filter`). A re-stamp is staged only into a store that exists, so "staged with no
  store" never occurs, and the new form gives that case no branch of its own (HR5). The behaviour is the same.
- The release keeps its commit for each hull (`release_exterior`). No wire change, no new data across a realm boundary,
  no new kind of store row.

**G-STALE-HULL: PASS at the first run, on both shard kinds.** The seven tests (rows 1 to 18) passed on a star system's
shard and on a planet's shard, with the same result on both (G-IDENTICAL). Rows 1 to 15 passed unchanged. Each tolerance
was exact, as §3.43 wrote it.
- Row 16: the lease at fence 1; the row bit for bit at fence 0; `berth_restamped` 0; no request on the next tick.
- Row 17: no change at all (the lease at fence 1, the row bit for bit at fence 9, `berth_restamped` 0).
- Row 18: both leases at fence 1; both rows at fence 1, every other field bit for bit; `berth_restamped` 2; ONE commit
  of the store in the reply's tick, counted by the wrapper round the rig's `MemStore`.
- ADDED (row 18's quiet ticks): PASS, no commit in the quiet tick before the reply and none in the quiet tick after it.
  Its control FAILED as it must: with the commit after the drain run without the flag's test, each quiet tick committed
  once ([1, 1] against [0, 0]); `exterior.rs` was restored byte for byte (compared).

**THE CONTROL (§3.43, gate 2), with `exterior.rs` restored byte for byte after each run (compared).** In each run one
test FAILED and six passed, at the row that §3.43 names.
- (a) off: row 17 FAILED. The reply for a lease already held wrote the row at fence 1 (the fence's byte changed) and
  counted one re-stamp.
- (b) off: row 16 FAILED. The first lease wrote the row from fence 0 to fence 1 and counted one re-stamp.
- (c) off (a commit at each re-stamp, and the one commit after the drain): row 18 FAILED with three commits in the
  reply's tick, against one.

**G-RESTAMP-WRITE: PASS** (`crates/io-prod/tests/berth_read_cost.rs`, marked `#[ignore]`, run by hand with `--ignored
--nocapture --test-threads=1`; the production store, `RedbStore`, on a real file with 1 000 berth rows; a debug build on
this Mac).
- One drain's 100 re-stamps and one commit, with no batch in flight before: 1.33 ms (the tolerance 5 ms), about 13 µs a
  hull. No commit waited.
- A reading: the same drain with one batch in flight before: 4.12 ms. The commit waited once, for the batch before it
  (2.8 ms more than the drain with no batch in flight).
- A reading: the old form, a commit at each re-stamp: 405 ms. 99 of the 100 commits waited, about 4.1 ms a disk sync. A
  stale release also commits once a hull, so K stale releases in one drain cost about the same, about 4 ms each after
  the first (inferred from this reading, NOT RUN as releases).
- Every re-stamped row read back at fence 1, and every other berth row kept fence 9.
- G-BERTH-READ ran in the same run (now also marked `#[ignore]`): one read 5.5 µs at the median (the tolerance 20 µs);
  on the deeper file 8.0 µs.
- Without `--ignored` the suite runs neither test: 0 passed and 2 ignored, each with its reason.

**THE OLDER GATES (§3.43, gate 3), on the final code.** The run before row 18's ADDED check and the comment gave the
same counts (vd-sim in 219 s).
- vd-sim's library: 784 passed, 0 failed, 7 ignored (the older timing readings), in 221 s. That is §3.42's 782 tests and
  the two new tests.
- `crate_isolation`: 8 passed.
- The scenario files: `crossing_e2e` 7 passed, `hull_crossing_e2e` 3, `p3_crash_matrix` 6 and `ship_flight_e2e` 1.

**The lints.** `cargo clippy -p vd-sim --all-targets -- -D warnings` (after a touch of the crate's root, so the crate
was checked again), `cargo clippy -p vd-io-prod --test berth_read_cost -- -D warnings` and the format checks of both
crates pass.

**A fact read in the code during the run (NOT RUN).** `release_exterior` and the adoption's catch-up write (`put_berth`)
each commit the store at once, and the store's `commit` takes every staged write. The store's `commit` also waits for
the batch before it, even with nothing staged. So a drain that holds a stale release and a re-stamp waits for one more
disk sync at most, in either order: the commit after the drain waits for the release's batch. That is one sync a drain,
never one a hull. Such a drain needs a restart from the file with stale copies and new leases in the same drain.

**Read in the code at the review's ask (NOT RUN).** The loop of `process_inbound` has no `return`, no `break` and no
`?`, and its one `continue` stays in the loop. So every re-stamp that the loop stages reaches the one commit after the
loop, in the same call. Only `crate_isolation` reads `realm_head.rs` among the fences, and no fence reads `register.rs`.

**Durability and cost (PH35's condition), as built and measured.** These lines replace §3.42's line on a lease that the
realm gets.
- In a steady state F1b adds nothing (§3.42, unchanged).
- A lease that the realm gets: one row read with its decode (about 8 µs in a debug build, G-BERTH-READ), and a staged
  write only when the release's test would read a different fence. The drain commits once, whatever the number of leases
  in it. A drain with no re-stamp adds no commit (row 18's quiet ticks, ADDED).
- Example: 100 leases in one drain cost 1.33 ms with no batch in flight and 4.12 ms with one. The old form cost 405 ms.
- A reply for a lease already held: no read and no write.
- The first lease of a hull built in place: one row read and no write.
- A stale release: one row read and one release with its own commit, as before. K stale releases in one drain wait for
  about K − 1 disk syncs (about 4 ms each on this Mac, inferred from the old form's reading). A stale release comes only
  from a crossing in flight at a shard's death, so a drain holds few.
- What a crash of each machine loses: nothing on §3.40's list. R4 stays, unchanged in kind. The re-stamps now reach the
  store's writer at the end of their drain, not at each hull. For one re-stamp the window grows by the rest of its
  drain. For many it shrinks, because the old form waited for one disk sync a hull before each hand-over.

**What stays owed.** As §3.42: a real restart of a shard from its file (the cluster session), HR5's coverage of F1b's
lines (B74), the residues R1 to R4 (D-PHYS-1 (jj) to (mm)), and F1c for R3.

Example: System 7 restarts on a new node with 300 hulls that crossed in before. The reaper's revoke started each hull's
key again at 1, so the 300 leases come at fence 1 in one drain. System 7 reads 300 rows, stages 300 writes and commits
once: about 4 ms of work and at most one disk-sync wait by G-RESTAMP-WRITE's numbers, against about 1.2 s (299 disk
syncs) in the old form (inferred, NOT RUN at 300).

### 3.45 S1.8, loose things under the law (2026-12-14; ruling PH39, "Proceed"; written before the red test, the build and any run)

**Today (read in the code).**
- `readvance_transients` moves each held loose thing by its kind's continuity. A debris or a projectile goes on in a
  straight line with no pull. A dropped block or a rocket only takes a new stamp. Nothing falls and nothing rests.
- Four per-tick walks read every loose thing: containment, the interest rows, the batch emit and the adoption re-drive.
- No production code makes a loose thing today. Only tests seed them. The producers come with P6 (blocks) and P11
  (debris, projectiles, rockets).

**The design (each item the track's decision under PH30).**
1. **One law, no kind (PH1, B143).** A new module, `stub::loose`, steps each held loose thing by the realm's law: the
   realm's pull at the step's two instants (its field, its told turn, its level), the floor contact on the realm's
   ground, and rest by law. It calls the hull's step (`advance_driven_between`) with no push, no turn and no facts. It
   names no kind, so a dropped block and a rocket fall too (today neither moves). A rocket's guidance is its push, which
   comes with P11 as what the rocket DOES. The kinds' continuity column is not read for a loose thing any more. It stays
   for the players' re-stamp (`readvance_dots`).
2. **A point body.** A loose thing states no facts yet, so the law steps it as a point: no drag (B144: a body without
   its facts still moves), no spin, and its floor is the ground under its centre, held by the ground's grip. The floor
   reads the ground once (`stand::PointFloor`), not at the walker's 15 footprint points. Registered: the shape, the mass
   and the drag of a loose thing come with its producer (P6, P11). They will cross in the existing `TransientItem.state`
   bytes: an SL6 ask then, with the measured size.
3. **The step.** The pass takes the slot of `readvance_transients` (group B, after containment and before the batch
   emit; the group stays at eight systems). The synced clock gates it, as it gates the placement writer: a clock before
   its first sync writes no place (D-Finding-1). Each moving loose thing steps from its stamp to the realm's tick, one
   ordinary step a tick at that tick's two instants, within the ledger's window (`Gap::of`, as the walker's gap, §3.29):
   - normally one step;
   - at the promote, an arrival's whole gap (PH-Q6: the gap by the ordinary step);
   - a gap past the window is refused and takes one step, as the walker's (counted, `arrival_gap_refused`);
   - a stamp after the realm's tick takes no step (counted, `arrival_ahead`).

   A thing in a frame other than the realm's own takes the open ambient and no ground, as the walker does.
4. **Rest by law (PH-Q3, PH-Q11).** A step passes when it ends on the floor, Coulomb holds the pull there, the speed on
   the record is under 976 562.5 nm/s, and the thing is settled (`Held{outbound: None}`: no crossing holds it). After 50
   passing steps in a row (1 s at 0.02 s) the thing rests, and its velocity on the record is nought. The rest test is
   the hull's, moved into one shared function (`drive::rests_at_end`), so a hull and a loose thing pass by the same
   code.
5. **A thing at rest leaves the moving book.** The realm's book of loose things (`OwnedTransients`) gets a second part,
   the things at rest (`still`): each thing's record and the patches under it. Rest moves a thing into it, and a wake
   moves it back. So no walk over the moving map reads a thing at rest (the law's pass, containment, the batch emit, the
   adoption re-drive), and its old stamp never reaches the ledger (no `placement_book_miss`). The walks that must see
   every held thing read both parts:
   - the interest rows: a thing at rest is an observer at its place, and it keeps its realm alive, as today;
   - containment's live set: the thing's state stays while it rests, as a hull's does (S1.5);
   - the self-fence: it drops and counts both parts;
   - the harness's report (`owned_transients`, `held_transient_poses`).

   A thing at rest is never in a crossing: rest needs a settled thing, and containment never scans a thing at rest. A
   grant that comes for it is the existing counted no-op (`transient_grant_noop`). A region that moves over a thing at
   rest does not take it in, as for a hull at rest (S1.5); the contact of step 3 will wake it. Registered.
6. **The wake (G-REST item 5).** The stand stays the one caller of `Ground::changed` (the call drains the list). It
   leaves this tick's list on its book, and the loose step reads it later in the same tick. Each thing at rest over a
   changed patch wakes at that tick: it goes back to the moving map with the stamp of the tick before (it rested until
   then: its place held, its velocity nought), and the law steps it at once. G-REST item 3 (a push wakes it) does not
   apply: nothing pushes a loose thing yet.
7. **No door into the law.** A thing in the moving map moves by the law, with no call. A promote (`Arriving` to `Held`),
   a producer's mint (later) and a test's seed put it there. A release or a removal takes it out, and it leaves the law
   with it. The rest clock's counts live in the law's own small book, rebuilt at each pass from the things that the pass
   stepped, so the book keeps nothing for a thing that is gone. The things at rest and their patch lookup live in the
   second part, so the self-fence clears them together.
8. **No ground kept for a loose thing.** A loose thing at rest does not make the realm keep or solve the tile under it
   (`Ground::keep`), unlike a hull or a walker. A thousand rocks on a planet must not make its shard hold a thousand
   tiles with no viewer. The thing's patches are only the wake's lookup. Registered: when its tile leaves memory and
   comes back, the change wakes it, and the law steps it again (it falls or rests again).
9. **The fences.** `loose.rs` is outside the three fences. The crossing modules read the second part by a neutral name
   (`still`). The law's fence gains the new names before the run (gate 7).
10. **The comments that go stale.** D-7b's "a closed form, NEVER a physics re-step" is amended by PH-Q6 (the crossing's
    gap by the ordinary step, on the condition of a seamless crossing). The build CORRECTS the doc of
    `kinematics::advance_continuity` (its transient arms), the text of `register.rs` on `readvance_transients`,
    containment's "re-advances AFTER this scan" (the law steps after the scan; the order stays), and the doc of
    `placement_window_ticks` (its "+1" stays true for the moving things).

**PH35's condition.**
- A crash: a loose thing is of the transient class (D-7d). A crash of its shard loses it, at rest too, counted by its
  kind's budget. A thing at rest is only in its shard's memory, as a player at rest is until P7 (D-PHYS-1 (cc)). A
  crash of the orchestrator or the gateway loses nothing more than today.
- The cost: one law step for each moving thing each tick (about four ground reads with the contact: the start, the
  normal's two neighbours and the end; none in open space). A thing at rest costs the law nothing, and it is outside the
  four walks over the moving map. The interest rows still read it (an older walk; gate 3 reads its cost).

**The gates (written before the red test and the run; PH-Q14).** The rig: the shard's own schedule (the unit tests'
`Rig`) at the game's tick (0.02 s), with G-REST's home planet planted (§3.23: its `G·M` word, its told turn, its level,
the test ground of five patches at the level).

1. **G-LOOSE-FALL (G-FALL for a loose thing; the red run first).** A debris at rest in the realm's own frame, 100 m over
   the level's sphere, at the equator and at 45°. Nothing pushes it. The landing time is read as §3.1 reads it (the
   Hermite cubic on the free step through the floor), counted from the start of its first step. The known answers come
   from the pinned words: 4.496715 s and 4.495660 s. **Tolerance 1 µs.** Red: on today's code the debris does not fall
   (FAIL expected).
2. **G-LOOSE-REST (G-REST items 1, 2, 4 and 5).**
   - Item 1: the debris let go 200 m over the floor lands by the known answer (1 µs) and rests at the end of its 50th
     passing step (exact).
   - Item 2: 10 000 ticks more at rest. At each tick its record is the same bit for bit, the pass steps 0 things, it is
     in the still part, containment's `placement_book_miss` stays 0, and no `Empty` demand goes to the orchestrator (the
     interest rows count it). All exact.
   - Item 3 does not apply (nothing pushes a loose thing; recorded).
   - Item 4: the shared rest test (`rests_at_end`) on a loose thing on its floor, held: 976 562 nm/s passes and
     976 563 nm/s does not (exact).
   - Item 5: the debris at rest on patch 1; the patch drops 2 m at tick k. At the end of tick k it is in the moving map,
     and the pass stepped it (exact). It falls to the new floor and rests again after 50 passing steps (exact), within
     the contact's slop (1 mm) of the new floor.
3. **G-LOOSE-SCALE.**
   - Structural (exact): at each tick the pass's stepped count equals the count of moving things. With 600 and 2 400
     things at rest it reads 0.
   - Timing (a reading for the owner, PH35; a release build, run by hand): first five runs of 1 000 ticks with no loose
     thing, the noise stated first; then 600 and 2 400 things at rest (the shard's whole tick); then 600 and 2 400
     falling things (the pass alone) against today's closed form on the same poses. Reported per thing per tick.
4. **G-LOOSE-SEAM-GAP (PH-Q6; PH16's G-SEAM).** A debris falls under the home planet's field. Run A steps it 40 ticks.
   Run B ships its record of tick 20 as the batch carries it, adopts it from the batch envelope at tick 21
   (`Arriving`), promotes it on the orchestrator's drop at tick 24, and lets the law step the gap. At tick 40 the two
   records are equal bit for bit. A gap past the window takes one step and counts `arrival_gap_refused` 1; a stamp
   after the realm's tick takes no step and counts `arrival_ahead` 1. All exact.
5. **G-LOOSE-LINE (today's line where nothing pulls).** With no field, no turn and no ground, the law gives today's
   straight line. A debris at (10, 0, 0) m/s stamped at tick 98 lies at (2, 0, 0) m at tick 100 with the time factor 2,
   exactly (today's `readvance_dilates_…` test, unchanged). The grids: when a step `v·dt` is a whole number of µm, N
   steps give the closed form exactly; otherwise each step rounds the place to the µm (at most 0.5 µm a step). The two
   p3 scenario tests seed steps of (1, 0, −0.4) m and (30, 6, 0) m a tick at 20 Hz (whole µm), and their gaps (about 10
   and 18 ticks) lie inside the window (at least 22 ticks at 20 Hz), so their 1 µm check holds unchanged.
6. **G-IDENTICAL (HR4).** Gates 1, 2 (items 1, 2 and 5) and 4 on a star system's shard and on a planet's shard: equal
   records, byte for byte.
7. **G-FENCE-LOOSE.** Before the run, the law's fence gains `step_loose_things`, `LooseLaw`, `PointFloor` and
   `rests_at_end`, and a planted line with each new name fails the scan (the control). The kinds' fence is unchanged:
   `loose.rs` names no kind.
8. **The older tests that can see a change.** Expected unchanged: the transient, movement, containment, crossing and
   placement tests of `vd-sim`; `crate_isolation`; the scenario files `p3_transient` and `frame_conversion_e2e`. A test
   that changes is CORRECTED at the run, with its reason.
9. **The plan's two riders, (s) and (e), each with its own gate.**
   - (s) **G-CARRY-OPPOSITE.** `carry(u, −u)` gives a half turn (a unit quaternion that turns `u` onto `−u` within
     10⁻¹²) for the six axis ups and for 100 spread ups. Every other input gives the same bits as the old form: the new
     arm acts only where the old form gives no number.
   - (e) **G-ARRIVAL-NO-GROUND.** A walker arrives with a gap of 4 ticks over a realm that holds ground, but none under
     the walker (`floor_at` answers nothing). It steps its whole gap with no floor (an arrival never waits, PH22), and
     its record equals the record of the same steps in open space, bit for bit. Red: on today's code it waits and loses
     its gap (FAIL expected).

No tolerance changes. A failure is recorded as FAILED, with its numbers.

**Example.** A hull sheds a piece of debris 100 m over the home planet's plain. The planet's shard steps it by the
planet's pull each tick: it lands 4.5 s later, slides to a stop, and rests 1 s after that. From then on no pass steps
it, until the ground under it changes.

### 3.46 S1.8's red run (2026-12-14; G-LOOSE-FALL on today's code, before the build)

- **The test.** `stub::tests::loose::g_loose_fall_a_debris_falls_by_the_known_answer_on_both_shard_kinds`: the shard's
  own schedule at 0.02 s, with the home planet's field, told turn, level and test ground planted.
- **The result: FAILED, as expected.** After 2 000 ticks (40 s) the debris stands 99.9999998 m over its floor (its start
  place on the µm grid). It never moved: today's re-advance moves a debris only along its velocity, and its velocity is
  nought.
- **CORRECTED (the plan's figures, not the gate).** Gate 1 of §3.45 states the known answers 4.496715 s and 4.495660 s.
  These figures are the S1.1 spike's, which read `G × mass` (3.984775 × 10¹⁴ m³/s²) before PH15. The gate reads the
  pinned words, as its text says: PH15's `G·M` word (398 512 734 331 776 m³/s²) gives 4.496516 s at the equator and
  4.495461 s at 45° from 100 m, and 6.359118 s and 6.357625 s from 200 m (gate 2 item 1). The rule and the tolerance
  (1 µs) do not change.

### 3.47 S1.8's build and its runs (2026-12-14; PH39's "Proceed"; NOT A RULING; COMMITTED AND PUSHED on PH41's word)

**What is built.** The design of §3.45, items 1–10, as written. Each choice is the track's decision under PH30.
- The law's pass `loose::step_loose_things` runs in group B, after containment. It wakes each thing at rest whose patch
  changed this tick (`Standing::changed_now`). It steps each held moving thing by the law's one step
  (`drive::advance_driven_between`), with the gap by `Gap::of`, as a walker's. It moves a thing that rests into the
  book's second part (`StillThings`, with the patches under it).
- A hull and a loose thing pass one rest test (`drive::rests_at_end`). The point floor reads the ground under the
  thing's centre once (`stand::PointFloor`).
- The closed form `readvance_transients` is deleted (D-PHYS-1 (n) CURED). The walks that must see every held thing read
  both parts: the interest rows, containment's live set, the self-fence and the harness's report.
- The law's fence gains `step_loose_things`, `LooseLaw`, `PointFloor` and `rests_at_end`.

**The runs, gate by gate.** The tolerances are those of §3.45. The red run is in §3.46.

1. **G-LOOSE-FALL: PASS.** From 100 m at the equator the law lands at 4.496516409 s, and the known answer is 4.496516391
   s (+0.0181 µs). At 45° the difference is +0.2034 µs. The tolerance is 1 µs. The two shard kinds give the same
   records.
2. **G-LOOSE-REST: PASS.**
   - Item 1: from 200 m the law lands at 6.359118098 s, and the known answer is 6.359118031 s (+0.0662 µs). The debris
     lands at tick 418 and rests at tick 468, at the end of its 50th passing step (exact). It lies 0.000187 mm under its
     floor, inside the slop of 1 mm.
   - Item 2: 10 000 ticks at rest pass every exact check. The control: with the still part emptied by hand, the realm
     reports `Empty` at tick 10 550.
   - Item 4: 976 562 nm/s passes and 976 563 nm/s does not (exact).
   - Item 5: the patch drops 2 m. The debris wakes at tick 10 469, the pass steps it, and it rests again at tick 10 549,
     0.000187 mm under its new floor.
   - The two shard kinds give the same records (HR4).
3. **G-LOOSE-SCALE.**
   - Structural: PASS. With 600 and 2 400 things at rest (all rest at tick 150), the pass steps 0 things.
   - Timing, the first run (a release build on this Mac; the one-minute load average stayed between 5 and 10 in both
     runs, and another program used about 215 % of a core). With no loose thing the five medians read 2.000–2.291 µs
     (the noise 0.291 µs). 600 things at rest add 99.250 µs to the whole tick, and 2 400 add 2 110.583 µs: the cost
     grows faster than the count. The law's pass for 600 falling things: 158.625 µs (0.2644 µs a thing), and the old
     closed form 3.833 µs (0.0064 µs a thing). For 2 400: 645.916 µs (0.2691 µs a thing), and 15.208 µs (0.0063 µs a
     thing).
   - THE CAUSE, older than S1.8 (read in the code, then cured). The interest fold's memory keeps the memories of this
     tick's observers. For each memory it walked every observer (`aoi.rs`, `query_memo.0.retain(|id, _|
     observers.iter().any(..))`): n² a tick. Each held thing is an observer (a moving one before S1.8 too), and so is
     each player. ADDED after the first run (the track's decision under PH30): the observers' ids go into a set, and
     each memory takes one lookup. The same memories stay.
   - Timing, the second run (the same machine; the noise 0.458 µs, 2.209–2.667 µs with no loose thing). 600 things at
     rest add 47.709 µs (0.080 µs a thing), and 2 400 add 252.250 µs (0.105 µs a thing). The law's pass: 164.833 µs for
     600 falling things (0.2747 µs a thing) and 666.750 µs for 2 400 (0.2778 µs a thing). The old closed form: 0.0081
     and 0.0064 µs a thing.
   - So a thing at rest costs the LAW nothing, and the whole tick still pays the interest fold for it: each thing at
     rest is an observer at its place (§3.45 item 5, an older walk). This rig holds no child realm. The fold visits each
     candidate child for each observer, so a realm with children pays more: NOT MEASURED (registered, D-PHYS-1 (qq)).
     CORRECTED: the names of the timing test and the rest test said that things at rest "cost nothing". The new names
     say what the tests read.
   - THE RIG'S GROUND (ADDED after a review): both runs plant the test ground, the level's sphere (`Ball`), where a read
     is one radius. So the law's figures hold its arithmetic and a trivial ground. On the game's ground a read takes
     sixteen cells (`bins::ground::ShardGround`, the floor between the cells), and a step over ground reads it (§3.45:
     about four reads a step with the contact). A falling thing's cost on the game's ground: NOT MEASURED.
4. **G-LOOSE-SEAM-GAP: PASS** on both shard kinds, bit for bit at tick 40. A gap past the window takes one step and
   counts `arrival_gap_refused` 1. A record ahead takes no step and counts `arrival_ahead` 1.
5. **G-LOOSE-LINE.** Today's two `readvance_…` tests pass unchanged. The p3 scenario test FAILED as written: gates 5 and
   8 of §3.45 said that its 1 µm check "holds unchanged".
   - `p3_moving_debris_re_advances_continuously_across_the_cut` read (35, 5, −6.399993625) m against the closed form's
     (35, 5, −6.4) m after 31 ticks of 0.05 s: 6.375 µm off.
   - THE CAUSE: the record's grids (ruling PH-Q4). The place is a cell of 2⁻¹⁰ m and whole micrometres in it, and the
     cell (976.5625 µm) is not a whole number of micrometres. A step of −0.4 m is −409.6 cells. Each step rounds:
     −0.0625 µm where the place stays in its cell, and +0.375 µm where it crosses into the next cell (6 steps of 10).
     That is +0.2 µm a step, one way. An exact replay of the record's write in rationals gives −6.399993625 m: the law's
     answer to the bit.
   - CORRECTED, gate 5's text: "when a step `v·dt` is a whole number of µm, N steps give the closed form exactly" is
     false. A line lands on the closed form exactly when its step is a whole number of cells. The fast p3 debris steps
     30 m and 6 m (30 720 and 6 144 cells) and reads 0.000 µm.
   - ADDED: a hull coasts as a loose thing does (`a_coasting_hull_and_a_loose_thing_drift_alike_on_the_records_grids`).
     The law's one step from (4, 5, 6) m at (20, 0, −8) m/s, 31 steps of 0.05 s, with a hull's facts and with none,
     gives the same record bit for bit: the cell (35 840, 5 120, −6 554) and the offset (0, 0, 397) µm, 6.375 µm off the
     true line. So the drift is the grid's, and it is older than S1.8: a hull coasts through the record since S1.4.
   - A finding beside PH-Q4. PH-Q4 measured an orbit, where "half to even" leaves a random walk. At a steady speed whose
     step is not a whole number of cells, the rounding goes one way. At the game's tick (0.02 s), an exact replay of the
     record's rounding (not a run of the game) gives 0.16 µm a step at 8 m/s (28.8 mm an hour) and 0.20 µm a step at 15
     m/s (36 mm an hour). ★ CORRECTED by PH40's replay: the sign turns with the direction of the motion, but the speed
     decides whether the place leads or lags its true line (at +8 m/s it leads, at +15 m/s it lags).
   - ★ THE TRACK'S PROPOSED CORRECTION (★ KEPT BY PH40; the one question of this report). The p3 test's known
     answer becomes the straight line written onto the record's grids at each tick (`on_the_record_grid`, a replay of
     `MotionRecord::write`). The 1 µm check stays. ADDED after a review, inside the same proposal: on each axis the
     debris must also stand within 0.5 µm a write of the true line (the start's write and one write a tick), the bound
     that gate 5's text states before the run. That check does not read the record's code. The test prints the distance
     to the true line as a reading. With both checks p3 passes 13 of 13: 6.375 µm against a bound of 16 µm after 31
     ticks, and 0.000 µm after 55 ticks. Against the true line's 1 µm the proposal is a wider tolerance, which PH-Q14
     keeps for the owner. The proposal is in the working tree, so the owner's answer comes before any commit. If the
     owner refuses it, the test goes back to the true line and stays red until the record's grid changes. ★ KEPT BY PH40
     (the track's judgment that the owner's condition holds; the rulings file's PH40).
6. **G-IDENTICAL (HR4): PASS.** Gates 1, 2 (items 1, 2 and 5) and 4 give the same records on a star system's shard and
   on a planet's shard.
7. **G-FENCE-LOOSE: PASS** (`crate_isolation` 8). Each planted line with a new name fails the scan.
8. **The older tests.** `vd-sim` 795 pass and 8 ignored (the whole lib, run again after the last edits). `vd-core` 419
   and `vd-harness` 98 pass; `p3_transient` 13 (with the proposed correction) and `realm_lifecycle_e2e` 12 pass. ADDED
   after a review (the files that seed or read a loose thing, and the crates that depend on `vd-sim`): `vd-node` 215,
   `crossing_e2e` 7, `three_shard_round_trip_e2e` 1, `hull_crossing_e2e` 3, `p3_crash_matrix` 6 and `ship_flight_e2e` 1
   pass. `cargo check --all-targets --keep-going` on `vd-node`, `vd-bins`, `vd-connection-plane` and `vd-io-prod`
   compiles every target but one: the example `forest_bench` of `vd-bins`, an older fault (its match on `Species` lacks
   `DwarfPine` and `Willow`, which `perf` added; S1.8 touches neither file). `frame_conversion_e2e`: 16 pass, and its 2
   registered reds keep the same messages and numbers (D-PHYS-1 (o)); its slow chord-error test is skipped (the track
   stopped its own first full run after 18 minutes in that test). The older walker tests that build a `WalkerRealm` by
   hand (in `kinds.rs`, `walker.rs`, `facing.rs` and `seam.rs`) take rider (e)'s new field, and their expectations do
   not change. ADDED for HR5's arms: a loose thing in another frame moves in open space. It FAILED at its first run
   (3.19999975 m against the 3.2 m that it asked for: one write onto the record's grid), and it is CORRECTED to the
   closed form on the record's grid.
9. **The riders.**
   - (s) **G-CARRY-OPPOSITE.** The red run: the form before gives no number for 73 of 106 opposite ups and no turn at
     all for 33 (the first failure: (1, 0, 0) gave NaN). CORRECTED, the gate's text "the new arm acts only where the old
     form gives no number": the arm also acts where the old form gives no turn (the identity, where the up's length
     differs from one by a rounding). THE FIX: where the cross product is nought and the dot is negative, `carry` takes
     half a turn about `from`'s `any_orthonormal_vector`. Green: the 106 ups within 10⁻¹², and 10 200 other pairs with
     the same bits as before; `vd-core`'s kinematics tests 16 pass. Registered (rr).
   - (e) **G-ARRIVAL-NO-GROUND.** The red run: on a star system's shard, in the cruise, the arrival over ground that
     answers nothing stood at its record (cell z −16 080). In open space it moved 1.2 m (cell z −17 309). THE FIX (the
     track's decision under PH30): `WalkerRealm::catching_up`. In a step of an arrival's catch-up, its last step too, a
     ground that answers nothing under the walker is no floor, so the step is the step of open space. Green: both cases
     on both shard kinds equal open space bit for bit, with the stamp N + 4 and the gap 4, and the two kinds give the
     same bits. S1.6's case (5) (a walker that is not an arrival waits) is unchanged: the walker tests 39 pass.
   - (e), ADDED for its two registered items. Item 1: after its gap, over ground that still answers nothing, the walker
     waits. It FAILED at its first run on its stamp clause (N + 5 against the N + 4 that the clause asked for). A
     player's continuity is `Frozen`, so the re-advance gives a walker that waits the realm's tick and leaves its place.
     CORRECTED; its state is the same bit for bit. Item 2, a reading: when the ground comes back after the gap, the
     floor puts the walker back onto it in one step: 0.0317 m after a gap of 4 ticks, and 5.3496 m after 52 ticks (the
     ledger's window). That step is a seam of that size (PH16), registered (ss).
10. `cargo fmt --check`, and clippy with `-D warnings --all-targets` on `vd-core`, `vd-sim` and `vd-harness`, and on
    `vd-tests` with `--no-deps` (again after p3's added bound): clean.

**PH35's statement.**
- A crash, as §3.45 states: a crash of a loose thing's shard loses it, at rest too, counted by its kind's budget. A
  crash of the orchestrator or the gateway loses nothing more than today.
- The cost per thing per tick, at a realm's count (this Mac, a release build, on the test ground): a falling thing
  0.27–0.28 µs a step of the law (2 400 falling things: 0.67 ms a tick). A thing at rest: nothing in the law, and
  0.08–0.105 µs in the interest fold in a realm with no child realm (2 400 things: 0.25 ms a tick). On the game's ground
  and with child realms: NOT MEASURED.
- A thing at rest keeps its realm awake: it counts as an occupant (gate 2 item 2's control: emptied, the realm reports
  `Empty`). A held moving loose thing did the same before S1.8. Registered (qq).

**Not run.** HR5's coverage of S1.8's lines, the cluster gates (B74), a reading with child realms (D-PHYS-1 (qq)), a
reading on the game's ground, a run in the game, the compile of the client crate (it names none of the changed items),
and the scenario files that read no loose thing (`arrival_race_e2e`, `crossing_nesting_e2e`, `crossing_same_node_e2e`,
`p0_gates`, `p1_gates`, `p2_transfer_gates`, `p3_orch_kill`, `three_shard_round_trip_durable_e2e`,
`galaxy_adopt_measure`, `voxel_pins`).

**The one question owed:** the p3 test's proposed correction (item 5). ★ ANSWERED BY PH40: kept, on the owner's
condition, which the track judges to hold (the rulings file's PH40; D-PHYS-1 (vv)).

### 3.48 S1.9 part 3, the copy at the seam follows the thing's own motion (2026-12-15; ruling PH42; written before the matrix's first run, the build and any run)

**Today (read in the code).**
- A crossing between two nodes leaves a copy on the source. The source's dot stays as a retained ghost
  (`Authority::Ghost`): it is the target of a return crossing and P5's collision skeleton. At the promote the
  destination registers the copy (`GhostColliderRegistration`), with the landing's place as the copy's anchor
  (`saga_arms.rs`, `register_and_spawn_source_ghost`). A crossing inside one node makes no copy. A hull's exterior and
  a loose thing make no copy.
- Each tick the destination's sweep (`ghost.rs`, `feed_source_ghosts`) deletes the copy when its dot passes one edge
  from the anchor: 20 ticks of travel at ONE speed for the whole server (`config.move_speed_mps`, from `VD_SPEED`). The
  edge is 2.0 m in the scenario rigs (2 m/s at 0.05 s) and 200 m in the dev cluster (500 m/s at 0.02 s). In the dev
  cluster a walker at 1.4 m/s keeps its copy for 143 s, and a jumper from a hull at 3 km/s loses it in 0.07 s.
- The sweep finds the dot of each copy by a walk over all the dots. The cost is the copies × the dots, each tick.
- Only the band exit ends a registration. A player that leaves the destination by another crossing, or logs out,
  leaves its registration for ever: the sweep counts a skip for it each tick (`ghost_feed_skipped`), and nothing
  deletes the copy on the first source (a chain A → B → C keeps A's copy).
- The source deletes ANY retained ghost of the entity at a delete (`remove_retained_ghost`). It compares no fence. A
  return crossing lands on the retained ghost (`crossing_target`), and the dot stays `Ghost` until its promote. So a
  late delete from the first crossing's destination, between the return's landing and its promote, removes the
  return's target: the promote finds no dot, and the other side already demoted (read in the code, NOT RUN).
- The interest check (`aoi.rs`) releases a child past its band's tear-down radius. The band's pad comes from the world
  build's one speed (`VD_SPEED`, `AoiConfig::for_velocity_safe`). A fast observer gets no more room than a slow one.
- The gateway reads `VD_SPEED` only at its boot, for the world's bands. No gateway code reads a band at run time (by
  search). So the plan's item 2 ("the gateway's band") needs no new data and no SL6 ask. The build CORRECTS that line.
- The seat's interim: a shard that flies on its occupant's stick (a ship profile with a body) steps no walker, and the
  stick drives the hull (`dot::flies_on_a_stick`). So a player aboard a real hull cannot walk or fly out of it today,
  and no law states its motion there.

**The design (each item the track's decision under PH30).**
1. **The thing's own reach (a law in vd-core).** `law::window_travel_m` bounds how far a thing can go in a window from
   its state now:

   `reach = (v + min(a·W, max(top − v, 0)) + kick + g·W) · W`
   - `v` is its speed now, and `W` is the window: 20 steps of the law (`MOTION_BAND_DESTROY_TRAVELS` × the tick × the
     time factor), the window of today's edge.
   - `a` is the larger push of its actuators (the legs or the suit: one of them acts in a step), and `top` is the larger
     of their top speeds. `kick` is its body's take-off speed (the jump).
   - `g` is the size of the realm's effective pull at its place (the field, the level and the centrifugal). The Coriolis
     does no work. The floor, the friction and the drag only slow.
   - Why it holds: an actuator moves the velocity toward a target no faster than its top, by at most its push in a step,
     so it never lifts the speed past the larger of the speed and the top. The pull adds at most `g` each second. A jump
     sets the speed along the up to the take-off speed, and a landing first takes the speed into the floor, so the speed
     along the up stays under `kick + g·W`. G-REACH-BOUND tests the claim on the law's real step.
   - The figures: a walker at 1.4 m/s with the login suit under the home planet's pull (9.8 m/s²) reaches 11.3 m in the
     0.4 s window; at the suit's boost (500 m/s), 202.7 m. In the scenario rigs (the rig's suit, 2 m/s,
     no pull, the window 1.0 s) a walker reaches 8.9 m, and 7.9 m with no suit. A jumper from a hull at 3 km/s reaches
     about 1.2 km.
2. **The walker states its reach.** At the end of each step the law stores the figure on the walker
   (`Walker::window_travel_m`), from the step's end speed, the walker's records and the effective pull that the step
   already computes for the up. A walker that was not stepped since its login, its birth, its landing or its arrival
   states none (`None`). The records do not carry it, so their measured sizes (104 and 78 bytes, PH35) do not change.
3. **The copy's edge.** The registration keeps the copy's session, its fence (the promote's) and its edge. At the first
   sweep where the dot states its reach, the edge is fixed once: the distance from the anchor now (the gap's catch-up)
   plus the reach. The sweep deletes the copy at the first tick where the dot is past the edge. So the copy goes 20 or
   more steps after the edge is fixed. The sweep reads the reach through one row of the table of kinds (`kinds`), so
   `ghost.rs` names no kind and no thing's own state. It reads no server speed (`move_speed_mps` leaves the sweep). It
   finds the dot by its session (one lookup, not a walk). A dot that states no reach keeps its copy, and the sweep
   counts it (`ghost_band_unstated`): today that is a player aboard a hull that flies on its stick.
4. **The owner leaves.** When the dot of a registration is gone (a logout, or the next destination deleted its retained
   ghost), the sweep sends the delete with the registration's own fence, ends the registration and counts it
   (`ghost_owner_left`). A dot that departs or is a retained ghost keeps its registration, as today (counted
   `ghost_feed_skipped`), because a delete at that time can reach a return's target in flight. So a chain cleans
   itself: C's band exit deletes B's copy, and then B's registration sees its dot gone and deletes A's copy.
5. **The late delete.** The source deletes a retained ghost only where the ghost's fence is the delete's fence (the copy
   of that crossing, not a newer copy). The receiver keeps a short book of the crossings that landed on a dot and wait
   for their promote (`LandedCrossings`: the entity and its transfer, set at the landing's first apply, ended at the
   promote's flip or when the dot goes). A delete for an entity in that book is refused and counted
   (`ghost_despawn_refused_landed`). Registered: a return that lands and then aborts keeps its copy until the player's
   next crossing or its logout.
6. **The interest pad follows each observer.** The release side of the interest check widens by each observer's own
   travel: `K_SAFETY` × its speed × the law's tick (`AoiConfig::in_range_padded`). Each observer gets it: a player, a
   loose thing and an occupied child (at the velocity its parent authors). The baked pad of the world's bands (from
   `VD_SPEED`) stays as the floor in this slice. Registered: it goes when the world's bands are built again (a world
   change). So a fast observer keeps a child alive past the old edge, and no child is released earlier than today.
7. **The riders**, each after the core and each with its own gate:
   - (t) **The look at the promote's tick.** A look turned after the landing and before the arrival's first step acts
     about the up that the first step takes (the realm's up), not about the up of the facing that crossed.
   - (x) **An input before the bytes.** The dot keeps the latest input's action bits. When the bytes land, the landing
     applies the boost and the switch's parity once, so a press made while the crossing flew does not wait for the next
     input.
   - PH30's (i) **A press before the suit's first step.** The walker keeps the press (on `Walker`, not in the records),
     and the first step turns the switch over once after it sets the switch from the contact.

**The matrix of real crossings (PH42).** One new scenario file, `tests/tests/crossing_matrix_e2e.rs`. Each cell logs a
player in through the gateway and moves it by its own stick (the client's script), or lets the law move a loose thing,
or flies a hull by its occupant's stick. No cell teleports a thing across a seam. The matrix runs FIRST on today's code
(`67edfaa1`, §3.49), and then on the build with no edit (§3.50). A cell that is red on today's code shows an older
defect, and it is recorded with its numbers. The tier: the in-process harness (the virtual clock and the fault fabric),
a real login through the gateway, the real shard profiles where the rig has them. The process cluster session (real
processes and sockets) stays owed (B74).

| Cell | The rig | What crosses, and how | What it exercises |
|---|---|---|---|
| M1 | `p2_cluster_planet_in_system` (Planet 7 → System 7, two nodes), the cell's own regions | A logged-in player with the login suit walks out of Planet 7 by its stick, walks on until its copy is deleted, then turns back and walks into Planet 7 again | The copy's band (part 3's core); a return with no copy |
| M2 | As M1 | The same player turns back at once after its promote | A return that lands on the copy (item 5's path) |
| M3a | As M1 | A player with no suit coasts at 3 m/s across the seam (no pull) | The records with no suit; the speed kept; the copy's figure with no suit |
| M3b | As M1, with each realm's pull planted (Planet 7's body at its own centre: the planet's field on its shard, the same body at its authored place on the star system's shard) | A player with no suit falls across the seam by the pull | The lawful fall through a crossing (PH32) on two realms' fields |
| M4 | `hull_crossing_cluster` (System 7, the galaxy, System 8: real profiles; a ship shard), the cell's own regions | A logged-in player flies by its suit into a berthed hull's shell; the ship shard takes it; its stick flies the hull out of System 7, through the galaxy, into System 8 | A player's crossing into a ship shard; the hull's crossings with an occupant aboard; the seat's interim |
| M5 | As M4 | A loose thing on the ship shard coasts out of the hull's shell into System 7, and on into the galaxy | A loose thing's crossing out of a ship shard by the law |
| M6 | As M4 | A logged-in player walks out of System 7 into the galaxy, walks on until its copy is deleted, then turns back | The copy's band between real profiles (a star system and the galaxy) |
| M7 | `p2_cluster_cohost` (System 7 ⊃ Planet 7 on one node) | A logged-in player walks from System 7 into Planet 7 | The control: a crossing inside one node makes no copy |

The tolerances of the matrix (written before its first run; PH-Q14):
- **M1 and M6.** (a) The crossing out commits within 600 ticks of the first input, and the head moves to the far node.
  (b) The records on the far node equal the records the source shipped, bit for bit. (c) The source holds the copy
  after the promote. Within 3 000 ticks the far node counts one band exit and the source one delete. A reading: the
  ticks and the distance from the promote to the delete. (d) The return commits within 600 ticks of the turn, the head
  comes back, the records equal bit for bit, and the source applies the player's input again.
- **M2.** The return lands on the source's copy (the source counts a crossing applied on its retained ghost) and its
  promote flips it (no promote finds no dot), within 600 ticks of the turn. The records equal bit for bit. A reading:
  the path the return took (onto the copy, or onto a new slot).
- **M3a.** The crossing commits, the far node's walker wears no suit (exact), and its speed equals the speed the
  source shipped, bit for bit (no pull acts; 3 m/s is a whole number on the record's grids).
- **M3b.** The fall carries the player across the seam: the crossing commits, the far node's walker wears no suit
  (exact), and its speed on the far node is larger than its speed when it left the planet's shell (it falls toward
  the body). A reading: the speeds on each side and the gap's steps.
- **M4.** (a) The boarding commits within 600 ticks of the first input, and the player's head moves to the ship shard;
  the records equal bit for bit, the suit included. (b) The hull's push reaches System 7 after the boarding. (c) The
  galaxy holds the hull, then System 8 holds it, within 4 000 ticks. (d) No node registers a copy of the hull (exact).
  (e) The player's head stays on the ship shard during the hull's crossings (exact). A reading: the player's copy on
  System 7 and its registration on the ship shard (kept: the seat's interim states no reach).
- **M5.** (a) System 7 holds the loose thing within 600 ticks. (b) At every tick after its crossing its place in System
  7's frame is the berth plus its place in the hull's frame at the seed tick plus its velocity × the time since, within
  1 µm, and its velocity is the seeded velocity, bit for bit. (c) No node registers a copy of it (exact). (d) The
  galaxy holds it within 4 000 ticks, with the same velocity, bit for bit.
- **M7.** No registration is made on the node (exact), and its counts of band exits, deletes and skips stay 0 (exact).

**PH35's condition.**
- A crash. The edge lives on the existing registration, in the destination's memory. A crash of the destination loses
  the registration with the dot, as today. A crash of the source loses only the copy (a mirror). The delete goes on the
  reliable lane (`GhostReliable`), as today. No new durable record and no new wire arm.
- The cost. A walker's step adds one figure (a few products; the effective pull is already computed for the up). A
  copy costs the sweep one lookup by its session and one distance test each tick (today a walk over all the dots: the
  copies × the dots). The interest check adds one product and one sum for each pair of an observer and a candidate
  child. G-SWEEP-SCALE measures the sweep at a realm's count.

**The gates (written before the red tests and the runs; PH-Q14).** The rig: the shard's own schedule (the unit tests'
`Rig`) at the rig's tick, unless a gate says another.
1. **G-REACH (vd-core).** `window_travel_m` gives its known answers: the rig's walker with its suit at 2 m/s, no pull,
   `W` = 1.0 s: 8.906 m; the same with no suit: 7.906 m; the login suit at 1.4 m/s under 9.8 m/s², `W` = 0.4 s:
   11.2904 m; a speed past every top (600 m/s with the login suit, no pull, `W` = 0.4 s): 241.1624 m (no actuator
   gain). **Tolerance 10⁻¹² of the answer** (arithmetic only).
2. **G-REACH-BOUND (vd-sim).** The law's own step, from 40 start states (speeds 0–30 m/s, with and without a suit, the
   switch on and off, on the test ground and in the air, under the home planet's field): each tick the stick takes a
   new value from a fixed list (the up included, so the walker jumps on the floor), and the boost turns on and off. For
   each start the distance travelled in the next 20 steps is at most the figure the walker stated at the start, plus
   the record's grid (1 µm). Exact inequality.
3. **G-REACH-STATED (vd-sim).** A stepped walker states its figure at the end of each step, equal bit for bit to
   `window_travel_m` on that step's end state. A login, a birth, a walker from records and an arrival state none until
   their first step (exact). The records' bytes do not change (104 and 78 bytes, exact).
4. **G-COPY-EDGE (vd-sim; the red run first).** A crossing promotes a walker that holds the stick full forward. The copy
   stays while the dot is within the edge and goes at the first sweep past it: one delete with the promote's fence, the
   registration ended, one band exit (exact). The control: the server speed set ten times larger moves no tick of the
   delete (exact). Red: on today's code the delete comes at the server speed's edge (FAIL expected).
5. **G-COPY-UNSTATED (vd-sim).** On a ship profile with a body (the seat's interim), the dot of a promoted player is
   never stepped: its copy stays for 500 ticks, and the sweep counts `ghost_band_unstated` once each tick (exact).
6. **G-COPY-OWNER-LEFT (vd-sim; the red run first).** (a) The dot logs out: the next sweep sends one delete with the
   registration's fence, ends the registration and counts `ghost_owner_left` 1 (exact). (b) The dot departs, or is a
   retained ghost: the registration stays (`ghost_feed_skipped` counts, exact). (c) The chain: when the next
   destination deletes that retained ghost, the next sweep deletes the first copy (exact). Red: on today's code (a)
   keeps the registration (FAIL expected).
7. **G-COPY-LATE-DELETE (vd-sim; the red run first).** A return crossing lands on the copy, a late delete of the first
   crossing arrives, and then the return's promote: the dot is promoted with the landed records and the landed place
   (exact), and the source counts the refused delete. A delete with another fence removes no copy (exact). Red: on
   today's code the promote finds no dot (FAIL expected).
8. **G-PAD-OWN (vd-sim).** An observer at 50 m/s, beside a member child, inside the release side widened by its own pad
   and outside today's release side, keeps the child demanded for 200 ticks (exact). The control: the same place at
   rest releases the child after the band's grace (exact).
9. **G-IDENTICAL (HR4).** Gates 4, 6 and 7 on a star system's shard and on a planet's shard: equal results, bit for bit.
10. **G-SWEEP-SCALE (a reading for the owner, PH35; a release build, run by hand).** The sweep alone, with 1, 600 and
    2 400 copies and as many dots, five runs of 1 000 ticks each, the noise stated first; today's walk beside it on the
    same rig. Reported per copy per tick.
11. **G-FENCE-COPY.** Before the run, the law's fence gains `window_travel_m` and `Actuation` (the crossing modules must
    not name them). The kinds' fence stays: `ghost.rs` reads the figure through `kinds`. A planted line with each new
    name fails the scan (the control).
12. **The riders' gates (vd-sim; each red run first).**
    - **G-LOOK-PROMOTE (t).** An arrival whose crossed facing stands 30° off the realm's up takes a look of +10° of yaw
      before its first step. After that step its facing is the facing of the crossed look in the realm's up, turned
      +10° about that up (within 10⁻¹² rad). Red: today the turn acts about the crossed up (FAIL expected).
    - **G-INPUT-BEFORE-BYTES (x).** An input with the boost on and a changed switch parity reaches the input slot before
      the bytes. The bytes land, and no input follows: the walker's boost is on and its switch turned over once (exact).
      The next input with the same bits turns nothing (exact). Red: today the boost is off and the switch waits (FAIL
      expected).
    - **G-SWITCH-EARLY (PH30's (i)).** A walker born in the air gets one press before its first step: after that step
      its switch is off (the contact set it on, the press turned it once). With two presses it is on. Exact. Red: today
      one press leaves it on (FAIL expected).
13. **The older tests that can see a change** (the predictions; a test that changes is CORRECTED at the run, with its
    reason):
    - `handoff.rs`, `the_dest_feed_despawns_on_band_exit_and_deregisters`, moves the dot 3 m against the edge of 2.0 m.
      Its crossing's pose is stamped at tick 200, ahead of the rig's clock, so the walker takes no step and states no
      reach. Expected: the copy stays, the test FAILS as written and needs a new form (a pose at the rig's tick, a
      stated reach, then a move past the edge).
    - `handoff.rs`, the two skip tests (a registration with no Owned dot): where no dot is left, item 4 now deletes and
      ends the registration (CORRECTED); a retained-ghost dot is still skipped.
    - `p2_transfer_gates.rs`, `p2_dod_band_exit_tears_down_the_retained_dot_after_the_leaver_vanished_at_hold_closure`,
      waits 80 ticks for the exit from about 0.5 m against the edge of 2.0 m. Under part 3 the rig's edge is about 8.9
      m plus the catch-up. Expected: FAIL as written; the wait reads the band exit's count with a bound from the figure.
    - Expected unchanged: the crossing, handoff, ghost, re-home and interest tests of vd-sim not named here; the
      scenario files `p2_transfer_gates` (its other tests), `crossing_e2e`, `crossing_same_node_e2e`,
      `hull_crossing_e2e`, `frame_conversion_e2e` and `p3_transient`.

No tolerance changes. A failure is recorded as FAILED, with its numbers.

**Example.** A player with the login suit walks at 1.4 m/s out of an area on the home planet (a realm on its own node)
into the planet's realm. Today the area's node keeps its copy of the player for 143 s, until the player is 200 m
away. With part 3 the planet's law states that the player can go 11.3 m in the next 0.4 s, so the copy goes once
the player is 11.3 m past the place it crossed, about 8 s later. A player that boosts away at 500 m/s states 202.7 m,
and its copy stays until it is past that edge.

### 3.49 The matrix of real crossings on today's code (2026-12-15; ruling PH42; `67edfaa1`, no product change)

The runs: `cargo test -p vd-tests --test crossing_matrix_e2e -- --test-threads=1 --nocapture`, the in-process harness
(§3.48's tier). The tolerances are §3.48's, written before the first run.

1. **The first run** (the file as §3.48 wrote it): 4 PASS (M3a, M3b, M4, M7) and 4 FAILED.
   - M1 (d) and M6 (d) FAILED: no return started in 600 ticks (the head stayed on the far node, no saga ran).
   - M2 FAILED: no return in 600 ticks.
   - M5 (b) FAILED: the place in System 7 was 31.75 µm off the berth plus the coast, against 1 µm.
2. **The causes**, read with two probes (deleted after the reading):
   - M1, M2 and M6: a fault of the fixture, not of the product. The harness's scripted client pauses when it stamps
     the cut marker, and a scenario must resume it. The shipped client never pauses. Since S6 the cut is
     server-timed, the shipped client ignores the cut request (`net.rs`, `the_client_never_stamps_a_cut_marker`), and
     the gateway routes a stamped marker as an ordinary input (`transfer.rs`, the note after `apply_release`). The
     probe showed it: after the crossing out, the far node applied 1 input and then none, and it discarded none,
     while the player kept 2.0 m/s by the arrival's hold.
   - M5 (b): the record's grid, as PH40 found it for p3. The hull stays at its berth bit for bit (at rest at
     0, 0, −30 m). The loose thing drifts 0.2 µm a step along its motion at 3 m/s: in the hull's frame 23.69 µm
     at its 118th step, in System 7 31.75 µm at its 157th step. The seam adds about 0.26 µm, inside one step's
     grid bound (0.5 µm).
3. **The corrections** (CORRECTED after the first run, PH-Q14):
   - The fixture: the scenario resumes the scripted client before each tick (`tick`), so the client sends its stick
     as the shipped client does. No cell's check changed with it.
   - M5 (b): its check is now PH40's claim, the grid's bound (0.5 µm a step on each axis since the seed), as PH40
     kept it for p3. The 1 µm clause stays FAILED as written.
4. **The second run:** 8 PASS. The readings:
   - M1: the copy went 15 ticks after the promote, the player 2.1 m from the place it crossed, at 2.0 m/s (one band
     exit, one delete at the source). After the return, the planet's node registers 1 copy (the far node's).
   - M2: the return took 73 ticks. But the planet deleted the copy before the return (its deletes 0 → 1), so the
     cell did not test its claim (item 5).
   - M3a: the records are 78 bytes; no copy at the read; one band exit.
   - M3b: 3.647051 m/s at the promote up, 0.018867 m/s at the slowest, 9.327070 m/s at the promote down, at
     12.7176 m from the planet's centre.
   - M4: the hull flew through the galaxy into System 8; no node holds a copy of the hull; its head stays on the ship
     shard. The player's copy on System 7 stays, and the ship shard registers it with no band exit and no skip (the
     seat's interim, §3.48 "Today").
   - M5: at most 31.750 µm off, 0.406 of the grid's bound; the velocity bit for bit; no copy; the galaxy holds it.
   - M6: as M1, with the galaxy in place of the planet's star system.
   - M7: no registration; the counts are 0.
5. **M2's claim** (ADDED after the second run): the cell reads the tick of each event, and it checks that the copy
   stays until the return's promote and that the return lands on it. **The third run (M2 only): FAILED.** The planet
   deleted the copy at universe tick 284, and the return landed and promoted at tick 324. The cause, read in the code
   and the rig's numbers: the copy's edge is the server's one speed (2.0 m in the rigs), and a player that turns back
   must cross the containment's dead zone before it can enter again: the inset 2.0 m plus the outset 2.0 m
   (`ContainmentBand::for_containment_velocity_safe(2.0, 2.0, 2.0, 0.05, 1.0)`). So the player passes the copy's
   edge about 2 m before it can enter. This is the one-speed edge of §3.48 "Today", seen in a real crossing. It
   loses nothing: the return lands on a new dot and works (M1 (d)). Part 3's edge in the rig (about 8.9 m, §3.48
   item 1) is past the dead zone, so M2 is expected to pass after the build.

Registered: the harness's scripted client still pauses at the cut marker (the client-timed cut's legacy). A scenario
that crosses by a stick and does not resume the client stops the stick at its first crossing. The older p2 gates use
the pause to test the cut's buffer, so the harness keeps it in this slice.

**Example.** A player walks out of Planet 7's shell into System 7 and turns back at once. Today System 7's node
deletes the player's copy on the planet's node 2 m past the place it crossed, and the return lands on a new dot 2 s
later. With part 3 the copy stays until the player is about 8.9 m past that place. The seam's dead zone (4 m) is
shorter than that, so the return lands on the copy.

**The frozen matrix.** The reviewer's additions, ADDED after the second run and before the build (PH-Q14: each
tolerance written before its run). The matrix is frozen with them.

6. **The additions:**
   - M1, M3a and M6 check part 3's claim: the copy goes only past the law's reach. The reach is 8.906 m for the rig's
     walker at its cruise, and also for a player with no suit thrown at 3 m/s (G-REACH's first answer, §3.48 item 1).
   - M2 reads the tick of each event and checks its claim (item 5). Its condition is the track's decision under PH30:
     the return lands on the copy where the seam's dead zone is shorter than the player's reach. The shipped band law
     gives a realm under 45 km the dead zone min(60 m, half its inscribed size), with a 3 m floor where the cap allows
     it. So an area has 1.5 m, a station 2.5 m, and a realm 20 m across 10 m, each shorter than a walker's 11.3 m. On
     a wider seam the copy goes first, and the return lands on a new dot (as in M1 (d)). Today the dev cluster's edge
     is 200 m, so a turn-back lands on the copy on every seam narrower than that.
   - M4 (f): once its hull has left System 7, no node keeps a copy of the player there. Part 3 does not reach it,
     because a pilot states no reach and the seam itself moved. The track's decision under PH30: OUT of this slice,
     registered as the seam that left.
   - M5 (a′): the seam's own step stays within one step's grid bound (0.5 µm on each axis).
   - M8 (new): a player that logs out near the seam leaves no copy (the owner leaves, §3.48 item 4).
   - M9 (new): a delete held on the link does not remove a return that landed on the copy (the late delete, §3.48
     item 5). The fixture holds the star system's link to the planet's node from the promote to the landing. Then it
     holds the orchestrator's link (with the promote on it) for 10 ticks while the delete goes.
   - The frozen file: `tests/tests/crossing_matrix_e2e.rs`, 1 329 lines, SHA-256 `34f29f290591f358` (the first 16
     hex digits).
7. **The fourth run, the baseline** (the frozen file on `67edfaa1`): 3 PASS (M3b, M5, M7) and 7 FAILED. Each red cell
   shows an older defect:
   - M1 (c) and M6 (c): the copy went at 2.1000 m (the one-speed edge), against the claim of more than 8.906 m.
   - M2: the copy went at universe tick 284, and the return landed and promoted at tick 324.
   - M3a: the copy went at 2.1000 m.
   - M4 (f): System 7's node keeps the copy, and the ship shard registers it (no band exit, no skip).
   - M5: the seam's own step was 0.0000 µm (System 7's first stamp and the ship shard's sample, both at tick 132;
     the bound 0.5 µm). The place was at most 31.750 µm off the line, 0.406 of the grid's bound.
   - M8: the player stood 0.85 m from the place it crossed, and logged out. 600 ticks after its release, the
     planet's node still keeps its copy, and the star system still registers it. A leak: nothing ends either.
   - M9: the race was set (at the landing the planet's dot was the copy, waiting for its promote). The held delete
     removed that dot. A probe (deleted after the reading) read the state for 3 000 ticks after that: the directory
     names the planet's node (fence 3), the planet's node holds no dot of the player, the star system keeps a
     retained ghost, and the saga stays in `Promoting` (the promote acked, the delivery never confirmed). **The
     player is stranded: no node simulates it.** This is older than part 3 (§3.48 "Today" read it in the code). Now
     a real crossing shows it.
8. The first run's passes of M3a, M3b and M4 ran with the client paused after its first crossing (in M4 the stick
   after the boarding never reached the ship shard). They are not a baseline; the fourth run is.
9. M5's correction (item 3), under PH-Q14: FAILED as written; the track's correction under PH40's claim; the owner's
   word owed on it.
10. Told plainly: a hull and a loose thing make no copy (M4 (d), M5 (c)), so part 3 acts on a player's copy only.

Next, the build in this order: items 1–5 of §3.48 (the law, the stated reach, the copy's edge, the owner leaves, the
late delete), then the frozen matrix with no edit (§3.50), then item 6 (the pad) and item 7 (the riders), each with
its own gates. So a cell that changes has one cause.

### 3.50 Items 1–5 built, and the frozen matrix again (2026-12-15; ruling PH42; on `67edfaa1`; COMMITTED AND PUSHED on PH43's word)

**What was built** (§3.48 items 1–5; each choice the track's decision under PH30):
- The law (vd-core): `law::Actuation` and `law::window_travel_m`; `Records::actuation` (the larger push and top of
  the legs and the suit, the body's jump as the kick).
- The stated reach: `Walker::window_travel_m`, set at the end of each step by the law; `None` after a login, a birth,
  a landing from records and an arrival.
- The copy's edge (`ghost.rs`): the registration keeps the copy's session, its fence and its edge. The edge is fixed
  once, at the first sweep where the dot states its reach: the distance from the anchor then, plus the reach. The
  sweep reads the reach through one row of the table of kinds (`kinds::stated_reach_m`) and finds the dot by its
  session. It reads no server speed: no system of the shard reads `move_speed_mps` now (its doc says so).
- The owner leaves: a registration whose dot is gone sends the delete with its own fence, ends and counts
  (`ghost_owner_left`). A dot that departs or is a retained ghost keeps its registration (`ghost_feed_skipped`).
- The late delete: the source deletes only the copy whose fence is the delete's fence, and it refuses a delete older
  than the dot's fence (`ghost_despawn_refused_landed`). **CORRECTED** (§3.48 item 5): no `LandedCrossings` book.
  The crossing's landing records the crossing's fence on the dot (`entity_fence`), so a landed return refuses the
  late delete by the fence alone. This also cures an older defect, read in the code and NOT RUN: a return that landed
  on its copy kept the copy's old fence, so its lease renewals and its logout's revoke named a stale fence.
- G-FENCE-COPY: `ghost.rs` is **ADDED** to both fences (the law's names and the kinds' names; it names neither), and
  the law's fence refuses `window_travel_m` and `Actuation` in the crossing modules. The two planted lines fail the
  scan (the control).

**The red run** (the old rule re-enacted in `ghost.rs` and `crossing_receive.rs` for this run only, then the build
restored byte for byte, its SHA-256 checked). The three gates FAILED as §3.48 predicted:
- G-COPY-EDGE: the delete came at the server speed's edge (the dot 2.050 m from the anchor, the thing's edge 8.956 m).
- G-COPY-OWNER-LEFT: no delete after the logout.
- G-COPY-LATE-DELETE: the late delete removed the copy that the return landed on.

**The green run** (the unit gates, the rig's tick 0.05 s):
- G-REACH: the four answers within 10⁻¹² (8.906, 7.906, 11.2904 and 241.1624 m). PASS.
- G-REACH-BOUND: 40 starts, each path within its stated figure. The longest path 11.449024 m; the least slack
  2.433766 m (start 1: at rest, no suit, 10 m up). PASS.
- G-REACH-STATED: **FAILED as written** (103 bytes against 104). The cause: the fixture read no input, so the switch
  key's parity was not set, and postcard writes an unset value one byte shorter. §3.31 measured 104 bytes with the
  parity read. **CORRECTED** (the fixture reads one input before it measures); then PASS.
- G-COPY-EDGE: the delete at the 91st tick after the first stick, at the edge 8.956 m (the first step 0.05 m and the
  reach 8.906 m), the dot 9.050018 m from the anchor (18 µm of the record's grid, inside PH40's bound). The control
  (the server speed ten times larger) gives the same tick. PASS.
- G-COPY-UNSTATED, G-COPY-OWNER-LEFT (2 skips while departing, 1 owner left, 2 skips as a copy, the chain's delete
  1, its owner left 1), G-COPY-LATE-DELETE (1 refused, 1 with no copy, no delete, 1 promote; the dot's fence the
  return's, **ADDED**) and G-IDENTICAL (gates 4, 6 and 7 on a star system's and a planet's shard). PASS.
- vd-sim's library: 799 pass and 3 FAILED. Two were predicted (§3.48 gate 13, `handoff.rs`); the third was NOT
  predicted: `crossing.rs`, `producer_less_reliable_flows_push_with_the_retained_marker`, part (b), which reuses the
  band-exit setup (the same cause). The three are **CORRECTED**: they move the dot past the edge that the walker
  stated, and a registration with no dot now ends with one delete. vd-core 421 pass; `crate_isolation` 8 pass.

**The frozen matrix with no edit** (run 5; the file's SHA-256 `34f29f290591f358`, checked before the run): 9 PASS
and 1 FAILED. Six cells turned green, and each cell's cause is the build:

| Cell | Run 4 (§3.49, today's code) | Run 5 (items 1–5) |
|---|---|---|
| M1 | FAILED: the copy went at 2.1000 m | PASS: the copy went 91 ticks after the promote, at 9.7000 m, at 2.0 m/s |
| M2 | FAILED: the copy went at tick 284, the return landed at 324 | PASS: no delete; the return landed on the copy at 320 and promoted at 324 |
| M3a | FAILED: the copy went at 2.1000 m | PASS: 78 bytes; the copy went at 9.8999870625 m |
| M3b | PASS | PASS (the same numbers) |
| M4 | FAILED (f) | FAILED (f), as predicted: System 7 keeps the player's copy; the ship shard registers it |
| M5 | PASS | PASS (the same numbers: the seam's step 0.0000 µm; 31.750 µm, 0.406 of the bound) |
| M6 | FAILED: the copy went at 2.1000 m | PASS: as M1 |
| M7 | PASS | PASS |
| M8 | FAILED: the copy and its registration stayed 600 ticks | PASS: one tick after the release, no dot and no registration |
| M9 | FAILED: the player stranded | PASS: the held delete refused, the copy kept; the return promoted after 2 ticks |

M4 (f) is the seam that left (§3.49 item 6): the pilot states no reach (the seat's interim), so the ship shard keeps its
registration and counts it each tick (`ghost_band_unstated`), and System 7 keeps the copy. It is out of this slice.

**Gate 13's scenario files** (the binaries built from items 1–5 alone, before item 6's edits; run directly):
`crossing_e2e` 7, `crossing_same_node_e2e` 3, `hull_crossing_e2e` 3, `p2_transfer_gates` 8 and `p3_transient` 13
pass. `frame_conversion_e2e`: 16 pass, and its 2 registered reds keep their messages and numbers (D-PHYS-1 (o)); its
slow chord-error test is skipped, as before.
- **The prediction was wrong.** §3.48 predicted that
  `p2_dod_band_exit_tears_down_the_retained_dot_after_the_leaver_vanished_at_hold_closure` FAILS as written. It PASSES
  as written. A probe (deleted after the reading) shows why: at the settle the player stands 1.9 m from the anchor
  (the test's comment said about 0.5 m) and walks at 2.0 m/s from the first tick. It stated its reach (8.906 m) when it
  stood 0.600 m away, so its edge is 9.506 m, and it passes the edge at the 77th of the test's 80 ticks. The margin is
  3 ticks (registered). The test's comment is **CORRECTED** to these numbers; no check changed.
- A first combined run of the six files was stopped by the track: it ran the slow test (it is skipped in every run
  since part 1), and its output was lost. The run above replaced it.

Registered (D-PHYS-1): a registration is one per entity, so a return to B before the chain's delete (A → B → C → B)
overwrites B's registration toward A at the promote, and A's copy stays (older than part 3; read in the code, NOT RUN);
the p2 test's margin of 3 ticks; the harness's scripted client still pauses at the cut marker.

**Example.** A player walks out of Planet 7 into System 7 and turns back at once. Before the build, System 7 deleted
the player's copy on the planet's node 2.1 m past the place it crossed, and the return landed on a new dot. Now the
copy stays until the player is 8.9 m past that place, so the return lands on its copy and promotes it.

### 3.51 Item 6 built: the interest pad follows each observer (2026-12-15; ruling PH42; on `67edfaa1`; COMMITTED AND PUSHED on PH43's word)

**What is built** (§3.48 item 6):
- `vd_core::geometry::travel_pad_m(speed, step)` is `K_SAFETY` (2.0) × the speed × the law's step.
  `AoiConfig::in_range_padded(was_in, distance, pad)` releases past the larger of today's release side and the
  acquire side plus the pad. The acquire side does not change, and a band with no acquire side stays inert.
- Each observer entry of the interest fold (`stub::aoi`) carries its own pad, read once when the entry is made: a
  player's and a loose thing's from its own velocity, an occupied child's from the velocity its parent authors. The
  interest proxy's pad is nought. The law's step is the tick times the time factor.
- **CORRECTED during the build:** the first form kept the pads in a new list for each fold. Now the pad is a field of
  the observer's entry, so the fold makes no new allocation.
- **The track's decision under PH30:** the pad reads the observer's own speed, as the fold's prediction does (it also
  reads the observer's velocity alone). Registered (D-PHYS-1): a child's own motion toward a still observer is not in
  the pad. In this slice the world's baked pad (from `VD_SPEED`) covers it up to that speed. When the world's bands are
  built again (a world change), the pad and the prediction read the speed relative to the child.

**The gates** (each tolerance written before its run, §3.48 gate 8):
- **G-PAD-OWN (vd-core): PASS.** A band of 1 000 m with a release side of 1 000.2 m. A pad of 5.0 m holds the child at
  1 005 m and releases it at 1 005.001 m; with no pad it releases it at 1 003 m. A pad never acquires. A pad under the
  band's own gap changes nothing. At rest the rule gives `in_range` exactly, at seven distances and both latches. A pad
  that is not a number widens nothing, and an inert band stays inert. A jumper at 3 km/s with 0.02 s a step has a pad
  of 120 m.
- **G-PAD-OWN (vd-sim).** One observer 1 003 m from a child whose band is 1 000 m. **The red run** (the fold's line set
  back to `in_range` for one run, then the file restored and its SHA-256 checked): FAILED as expected. The observer at
  50 m/s kept the child 3 ticks (the grace) and then released it; the gate wants 200 ticks. **The green run: PASS.** At
  50 m/s the child stays alive for all 200 ticks; a still observer keeps it 3 ticks and releases it for the other 17.
- **G-IDENTICAL for G-PAD-OWN (HR4): ADDED** after the reviewer's word and written before its run: the same verbs, tick
  for tick, on a star system's shard and on a planet's shard (50 m/s and still). PASS.
- The crates: vd-sim 804 pass (8 timing tests ignored, as always), vd-core 422 pass, `crate_isolation` 8 pass.

**The frozen matrix on items 1–6** (run 6; the file's SHA-256 `34f29f290591f358`, checked before the run): the same as
run 5, reading for reading. 9 PASS, and M4 FAILED at (f) with the same numbers. So item 6 changed no cell.

**The scenario files that read the interest check** (rebuilt on items 1–6, because gate 13's binaries were older than
item 6): `realm_lifecycle_e2e` 12, `ship_flight_e2e` 1, `hull_crossing_e2e` 3, `three_shard_round_trip_e2e` 1,
`three_shard_round_trip_durable_e2e` 1, `crossing_e2e` 7, `crossing_same_node_e2e` 3, `p2_transfer_gates` 8 and
`p3_transient` 13 pass. `frame_conversion_e2e`: 16 pass, its 2 registered reds keep their messages (D-PHYS-1 (o)),
and its slow chord-error test is skipped, as before.

**G-SWEEP-SCALE (gate 10; a reading for the owner, PH35).** A release build on this Mac, with other programs running:
not a clean reading. The sweep alone (`ghost::feed_source_ghosts`), five runs of 1 000 ticks for each count. Each dot
stands 1 m from its copy's anchor, so no copy goes during a run. Beside it, the sweep before part 3 (a walk over all
the dots for each copy) replayed on the same rig. The first run did not start (the test ran one system on five
worlds); **CORRECTED:** one schedule for each rig.

| Copies | The sweep, a tick (the noise) | A copy, a tick | The walk before part 3, a tick (the noise) | A copy, a tick |
|---|---|---|---|---|
| 1 | 0.125 µs (0.041 µs) | 0.125 µs | 0.083 µs (0.041 µs) | 0.083 µs |
| 600 | 6.750 µs (6.333 µs: one run's median 13.0 µs) | 0.011 µs | 256.3 µs (3.2 µs) | 0.43 µs |
| 2 400 | 30.6 µs (2.1 µs) | 0.013 µs | 5 152 µs (126 µs) | 2.15 µs |

So the sweep grows with the count of copies, and the walk before part 3 grew with its square: at 2 400 copies it took
5.2 ms of each tick.

**PH35: what a crash loses, and the cost.**
- Item 6 holds nothing across ticks: each fold reads each observer's velocity again. A crash of any machine loses
  nothing more than before.
- Items 1–5: the reach is a reading of the walker's last step (it does not cross and it is not stored). The
  registration keeps three more words (the session, the fence, the edge) in the destination's memory, beside the
  anchor it kept before. A crash of the destination loses them with the registration, as before part 3.
- The cost: the sweep's reading above. The pad adds one product to each observer entry and one larger-of to each pair
  of an observer and a child that the fold already visits (not measured alone).

**Example.** A player jumps out of a hull at 3 km/s toward System 7's moon. The moon's band releases it at 1 000.2 m
today. Now the player's own pad (120 m) holds the moon alive to 1 120 m, so a fast player does not drop the moon at
the band's old edge and wake it again on the next tick.

### 3.52 Item 7, the riders: the build and the gates before the code (2026-12-15; the track's decisions under PH30)

Written before any rider code and before any rider run. Each tolerance is fixed here; a clause beyond §3.48 is marked
ADDED. Two facts read first: the window sends an input at 20 Hz in all states (`vd_client::net`), and it draws the
shard's facing (it interpolates the shard's poses; no prediction). So a look that the shard throws away is a camera
that stops while the mouse moves.

**(t) The look before the first step acts about the realm's up.**
- The look stays live: each input turns the facing at once, about the up the dot holds, as today. A pilot's look too:
  a pilot's walker is never stepped (the seat's interim), so a look must not wait for a step.
- The walker keeps the look summed since its arrival (`Walker::looked`): the facing before the first look that is not
  nought, and the summed yaw and pitch. A look of nought adds nothing. An arrival clears it.
- At the take-up (the arrival's first step in a realm with a pull) the angles are rebuilt from that facing in the
  realm's up, plus the sum: the yaw plus the summed yaw, the pitch plus the summed pitch, clamped after the sum. With no
  look since the arrival the take-up reads the dot's facing, as today (the same bits). In a realm with no pull there is
  no take-up, as today, and the sum is dropped.
- Registered: a pilot's sum is never used (its walker is not stepped); the next arrival clears it.

**(x) An input before the bytes is applied once when they land.**
- An input that the destination's slot applies before the thing's bytes land keeps its action bits (the latest) and
  its look (summed) on the dot (`Dot::before_bytes`).
- When the bytes land, the one write of an arrival (`Dot::adopt_pose`: the crossing, the re-home flip and the orphan)
  applies it once after the arrival's clear. The kept look turns the crossed facing about the crossed up, as a look
  after the landing does, and it enters (t)'s sum. The boost is set from the kept bits, and the switch bit is read once.
  The kept input is then gone.
- **ADDED:** the look (§3.48 named the bits only). Today the look before the bytes is thrown away at the landing.
- The stick before the bytes is not kept: an arrival holds its speed until its first stick here (§3.29's hold rule),
  and the window states the stick again within 50 ms.
- Registered (read in the code, NOT RUN; older than part 3): a return that lands on the player's login copy does not
  arm the slot (`adopt_input_slot` arms only a dot that is not granted), so each input from the slot's opening to the
  promote is dropped (`PendingAuthority`), its look with it. A return that lands on a copy that was an adopt applies
  those inputs to the copy's old state, which the bytes then replace. A cure needs its own design: on a return the
  landing can come before the slot's opening.

**(i) A press before the suit's first step.**
- The walker keeps a press made while the suit's switch is not set (`Walker::pressed_early`, a parity: two presses
  cancel). A set switch turns over at a press, as today. The suit's own rule does not change: `Suit::turn_over` on a
  switch that is not set does nothing.
- The suit's first step sets the switch from the contact and turns it once more for a kept press, in one expression
  (`Suit::pushes(on_floor, asks_up, pressed)`: `engaged.get_or_insert(!on_floor ^ pressed)`). The push follows the
  switch so set, so a walker born in the air with one press does not fire at all.
- The press is not in the records, so their sizes (104 and 78 bytes, PH35) stay. Registered: a walker that crosses
  before its first step loses a kept press.

**The gates** (vd-sim and vd-core; each red run first; every tolerance below):
1. **G-LOOK-PROMOTE (t).** The home planet's field, a walker 10 m over the plain with its switch on and still. It
   adopts a facing whose up stands 30° off the realm's up. Walker A takes no look; walker B takes a look of +10° of
   yaw (as the window sends it, an `f32`) before its first step. After that step, B's forward and B's own up are A's
   turned by that yaw about A's up: each within 10⁻¹² rad. Red: today B's turn acts about the crossed up (FAIL
   expected). **ADDED:** (b) the same with +5° of pitch beside the yaw: B equals `orient_in_frame(A's up, A's yaw +
   yaw, clamp(A's pitch + pitch))` within 10⁻¹² rad. (c) The look is live: right after B's look, before any step,
   B's facing is `orient_in_frame(the crossed up, the crossed yaw + yaw, the crossed pitch)`, bit for bit. (d) In open
   space (no pull) B's facing after its step equals today's rule, bit for bit: the look about the crossed up.
2. **G-INPUT-BEFORE-BYTES (x).** A star system's shard opens the slot; an input with the boost on and the switch
   parity off (the records' parity is on) and a look of 0.25 rad of yaw and 0.125 rad of pitch reaches the slot before
   the bytes. The bytes land (the records with the switch on), and no input follows: the walker's boost is on and its
   switch turned over once (off; the parity read off). Exact. The next input with the same bits turns nothing (exact).
   Red: today the boost is off and the switch waits (FAIL expected). **ADDED:** (b) right after the landing the facing
   is the crossed facing turned by the kept look about the crossed up:
   `orient_in_frame(the crossed up, the crossed yaw + 0.25, clamp(the crossed pitch + 0.125))`, bit for bit (red
   expected: today the look is lost). (c) The same crossing delivered again turns nothing (bit for bit). (d) A landing
   with no input before it is today's landing, bit for bit (the walker and the facing).
3. **G-SWITCH-EARLY (i).** A walker with the login records born 10 m over the plain (its switch not set). The first
   input notes the parity; one press before its first step. After that step its switch is off (the contact set it on,
   the press turned it once), and its suit did not fire. With two presses it is on, and the suit fired. Exact. Red:
   today one press leaves it on (FAIL expected). **ADDED:** (b) born on the floor with one press, the switch is on after
   its first step (the contact set it off). (c) In vd-core: `Suit::pushes(false, false, true)` on a new suit sets the
   switch off and gives no push; `pushes(true, false, true)` sets it on.
4. **G-IDENTICAL for the riders (HR4): ADDED.** Gates 1 (through the real slot, landing, promote and step), 2 and 3
   (through the walker system) on a star system's shard and on a planet's shard: the same readings, bit for bit.
5. **The older tests that can see a change** (a test that changes is CORRECTED at the run, with its reason):
   `kinds.rs` G-NO-BUILT-THING a/b's middle check reads "the early boost and parity touched nothing" (the rule (x)
   changes: now the landing applies them); its last check stays (the next input turns nothing). vd-core's switch test
   takes the third argument (no change of meaning). No other test presses or looks before a first step or a landing
   (searched).

### 3.53 Item 7, the riders: the runs (2026-12-15; ruling PH42; on `67edfaa1`; COMMITTED AND PUSHED on PH43's word)

**The red run.** For this run only, four marked lines re-enacted today's rules: the take-up reads no sum, the landing
drops the kept input, and the suit's first step reads no kept press (in vd-sim and in vd-core). The three product files
were saved before the run and restored after it, and their SHA-256 values were checked; no marked line stays. Each new
gate FAILED as §3.52 predicted:
- G-LOOK-PROMOTE: (a) B's forward 7.769 × 10⁻² rad and B's own up 7.688 × 10⁻² rad off A's frame turned by the look
  (the tolerance 10⁻¹² rad); the reading of (b) 8.477 × 10⁻² rad and 6.793 × 10⁻² rad. So before the riders a look of
  10° before the first step left the view about 4.5° away from the direction that the look gives on the realm's level.
- G-INPUT-BEFORE-BYTES: (a) the boost off, the switch on, the parity on, and no look kept. Its clauses (b)–(d) were not
  reached: the first clause stops the test.
- G-SWITCH-EARLY: a walker born in the air with one press has its switch on and its suit fired (the gate wants the
  switch off and no fire). In vd-core, clause (c): `pushes(false, false, true)` gave a push and the switch on (the gate
  wants no push and the switch off).
- G-IDENTICAL for the riders, the walker's side: FAILED at gate 3's first tick, which it checks first (the reading of
  G-SWITCH-EARLY, the same on both kinds).
- Not red, as expected: G-IDENTICAL for G-INPUT-BEFORE-BYTES (both kinds lose the input alike), G-NO-BUILT-THING a/b
  (it checks today's rule) and vd-core's older switch test.

**The green run** (the build):
- G-LOOK-PROMOTE: PASS. (a) the forward 5.551 × 10⁻¹⁷ rad and the own up 7.473 × 10⁻¹⁷ rad off; (b) 0 rad and 0 rad;
  (c) the live look and (d) open space, bit for bit.
- **ADDED after a review** (a reading, no tolerance): the take-up step itself turns B's forward 7.769 × 10⁻² rad
  against B's facing just before it. The rule before the rider turned it 3.1 × 10⁻¹⁶ rad, and A (no look)
  2.5 × 10⁻¹⁶ rad. So the rider moves the look's axis into the take-up step. The check in the code below shows when a
  window can draw the facing before that step: only in the two cases of (fff). G-LOOK-PROMOTE ran again alone with the
  reading: PASS.
- G-INPUT-BEFORE-BYTES (a)–(d): PASS, exact and bit for bit.
- G-SWITCH-EARLY: PASS (in the air, one press: off and no fire; two presses: on and fired; on the floor, one press: on).
  vd-core's clause (c): PASS.
- Both G-IDENTICAL gates: PASS, bit for bit.
- G-NO-BUILT-THING a/b FAILED at its middle check, as §3.52 item 5 predicted: the landed walker has the boost on, the
  switch off, the parity off and the look summed (0.25 rad of yaw and 0.125 rad of pitch from the crossed facing). The
  check is **CORRECTED** to that walker, exact, because the rule (x) changes: the landing now applies the kept input.
  Its last check did not change, and it PASSES: the next input with the same bits turns nothing. Its message and the
  test's doc are CORRECTED to say so.
- vd-core's older switch test takes the third argument `false` (no change of meaning): PASS.
- The crates: vd-sim 809 pass (9 tests ignored: the 8 timing and measuring tests as always, and G-SWEEP-SCALE, a
  timing reading run by hand), vd-core 423 pass, `crate_isolation` 8 pass. The 809 are §3.51's 804 and the five new
  rider gates; no test was lost.

**The frozen matrix on items 1–7** (run 7; the file's SHA-256 `34f29f290591f358`, checked before the run): the same
as runs 5 and 6, reading for reading (12 readings). 9 PASS, and M4 FAILED at (f) with the same numbers (System 7 keeps
the player's copy; the ship shard registers it). So the riders changed no cell.
- After run 7, rustfmt changed the file's layout only: line breaks, two closure bodies put in braces, and one trailing
  comma. No check, name or number changed. **CORRECTED after a review** (the line said "line breaks only, no token
  changed"): with the spaces, the braces and the commas removed, the file before and the file after are the same,
  character for character (a mechanical comparison). The file's SHA-256 is now `c1b8f09449d855ca` (1 337 lines).
  Run 8 on it gives run 7's result, reading for reading.

**The scenario files** (rebuilt on items 1–7): `crossing_e2e` 7, `crossing_same_node_e2e` 3, `hull_crossing_e2e` 3,
`p2_transfer_gates` 8 (the band-exit test among them), `p3_transient` 13, `p3_crash_matrix` 6 (**ADDED**: the riders
change the landing that the re-home arms use), `realm_lifecycle_e2e` 12, `ship_flight_e2e` 1,
`three_shard_round_trip_durable_e2e` 1 and `three_shard_round_trip_e2e` 1 pass. `frame_conversion_e2e`: 16 pass, its 2
registered reds keep their messages (D-PHYS-1 (o)), and its slow chord-error test is skipped, as before.
- **CORRECTED:** `ship_flight_e2e` and `hull_crossing_e2e` build a dot by its fields, so their first build failed (the
  new field). Each now states `before_bytes: None`. No check changed.
- **ADDED after a review:** the other seven files of vd-tests ran on items 1–7 too, and pass: `arrival_race_e2e` 6,
  `crossing_nesting_e2e` 2, `galaxy_adopt_measure` 1, `p0_gates` 3, `p1_gates` 6, `p3_orch_kill` 5 and `voxel_pins` 1.
  So all 20 files of vd-tests ran: the matrix as above, `frame_conversion_e2e` with its 2 registered reds, and 18
  files pass whole (`crate_isolation` among them).

**The dependents** (**ADDED after a review**): `cargo check --all-targets` on vd-wire, vd-physics, vd-weather-shard,
vd-node, vd-connection-plane, vd-io-prod, vd-harness and vd-bins (vd-client's library builds with them) finds no error
from part 3. One error is older than part 3: the terrain track's example `forest_bench` (vd-bins) does not match two
tree kinds (`Species::DwarfPine` and `Species::Willow`), and part 3 changes neither of its files. The other targets of
vd-bins check clean. The libraries' tests: vd-harness 98 pass, vd-node 215 pass.

**fmt and clippy:** clean on vd-core, vd-sim and vd-tests. **CORRECTED** to get there: clippy refused three
`assert_eq!` lines with a literal bool (G-PAD-OWN in vd-core, two lines, and its rig in vd-sim, one line; item 6's)
and one doc line that began with `+` (G-LOOK-PROMOTE). Each check is now an `assert!` with its message, and the doc
is wrapped again. rustfmt changed the layout only. The three crates were then run again whole: vd-sim 809 pass
(9 ignored), vd-core 423 pass, `crate_isolation` 8 pass. **ADDED after a review:** the reading's new lines in
G-LOOK-PROMOTE are clean too (rustfmt added one line break; clippy on vd-sim's targets is clean).

**A check read in the code (rider (x)).** On the shipped path the cut is the gateway's own. At `FreezeSource` it takes
its high-water of the inputs that it sent to the source (`marker_seq`), and it keeps each later input for the
destination. At `CommitAuthority` it opens the destination's slot at that seq (`OpenInputSlot { resume_from_seq }`),
and the slot refuses a seq at or under it. The client's own stamped marker is inert (the shipped client never pauses
at a cut). So every input that the slot keeps is newer than every input that the source can apply. The switch bit is
a level (the parity of the presses): each later input carries it, and the walker reads it against the parity in the
records. So a press turns the switch once, on the side that reads it first. This holds also when an input under the
cut reaches the source after its records left. **CORRECTED after a review:** the paragraph cited p2's exactly-once
gate here, which counts the input seqs only and does not see the switch; and it named the client's marker as the
slot's opening, which is the gateway's own high-water.

**A check read in the code (rider (t)): no window draws the facing before the take-up step.**
- Between its landing and its promote, the destination's dot is a `Ghost` with the source fence `GENESIS`. It does not
  emit (`frames::emits` wants a dot that simulates, or a retained copy whose realm holds its source hold), and the law
  does not step it (`step_walkers` steps only a dot that simulates).
- The promote (`on_saga_promote`, inside `process_inbound`) and the arrival's first step (`step_walkers`: an arrival's
  intent is a hold, so it steps at once) run in the same tick, before `emit_frames`. Where its catch-up takes at least
  one step, the destination's first frame holds the facing after the take-up. No early exit of the step is open to the
  steps of an arrival's catch-up (its wait is cleared at the arrival, and a ground that answers nothing is open space
  there).
- So the player sees this: across the gap the window draws the source's copy, frozen at its demote. A look made in the
  gap shows in the destination's first frame, under both rules. The rule decides only the axis of that look. Both
  rules turn the view's up to the realm's level at that frame (30° in the gate).
- **CORRECTED after a second review** (the line said "one exception"): two exceptions, registered (fff). (1) A return
  that lands on its copy before the copy's realm gets the take-over proof of the first crossing. (2) An arrival whose
  record's tick is at or after the realm's tick at its promote: its catch-up takes no step (`drive::Gap`), so its first
  frame holds the facing before the take-up, and the take-up comes at its next step that ends (a step that waits for
  its ground holds the old facing longer).

**The riders through the gateway: NOT RUN.** The harness's scripted client sends no action bits (`action_bits: 0` in
`ScriptedClient::send_input`), so no scenario can press the switch key across a crossing without a change of that
client. A look can be scripted today (the script returns it), but the matrix's script sends a look of nought, so the
look's sum and the kept look stay nought there. A matrix cell that looks across a crossing is OWED. In vd-sim the
riders' twin gates run gate 1 through the shard's own slot, landing, promote and step, and gates 2 and 3 through the
slot and the walker system, on a star system's shard and on a planet's shard. Registered with (yy).

**PH35: what a crash loses, and the cost.**
- The kept input (`Dot::before_bytes`), the look's sum (`Walker::looked`) and the kept press (`Walker::pressed_early`)
  live only in the memory of the shard that holds the dot, as the stick and the look do today. A crash of that shard
  loses them with the dot. The window states the stick and the bits again at its next input (20 Hz); a look made
  before the crash is lost, as today. The records, the wire and the orchestrator's snapshot do not change (104 bytes
  and 78 bytes; no wire arm; no SL6 ask). A crash of the gateway or of the orchestrator loses nothing more than before.
- The cost: no new pass and no walk. Each step of a walker reads and clears one bit (the kept press) inside the step
  that runs today. The take-up reads the look's sum once an arrival. An input adds one sum while the slot waits for
  the bytes or while the walker waits for its take-up. A landing applies the kept input once. At 2 400 walkers in a
  realm this is 2 400 moves of one bit a step. Not measured: the riders add no path, only one move to a path that
  exists.

**Registered** (D-PHYS-1 (bbb)–(fff); each read in the code, NOT RUN; part 3's other items are (ww)–(aaa)):
- A pilot's look sum is never used: a pilot's walker is not stepped (the seat's interim). The next arrival clears it.
- A walker that crosses before its first step loses a kept press: the press does not cross with the records.
- The first step of an arrival builds the suit's stick from the facing before the take-up, because the facing is
  rebuilt at the step's end. It acts for one step, and only when a stick comes before that step (an arrival holds
  until its first stick). Older than part 3.
- A return that lands on the player's login copy drops each input from the slot's opening to the promote (§3.52's
  registration; older than part 3).
- **ADDED after a review** (fff): two cases where a window can draw the facing before the take-up step, so the turn of
  the up to the realm's level shows, and with it rider (t)'s turn of the forward. (1) A return that lands on its copy
  before the copy's realm gets the take-over proof of the first crossing: the copy still emits, so its frames carry the
  landed pose (the place and the facing) before its promote. The proof leaves at the first crossing's promote on the
  reliable lane, before the return can start, but the code does not fix the order of two lanes. (2) An arrival whose
  record's tick is at or after the realm's tick at its promote (a clock behind its source's): no step at the promote,
  so one frame or more holds the facing before the take-up. Both are older than part 3, except rider (t)'s turn.

**Example.** A player steps off a hull whose deck stands 30° off the home planet's level, and moves the mouse 10° right
before the planet's shard steps it. **CORRECTED after a review:** before the riders, the look turned the facing about
the deck's up at once, and the first step kept that forward; the view ended about 4.5° away from a 10° turn on the
planet's level. Now the first step turns the same 10° about the planet's up. In a normal crossing the window draws
neither facing before that step: the player sees the 10° turn on the planet's level in the first frame from the
planet's shard.

### 3.54 PH44: one check of a coast across every crossing, the design and the gates before the code (2026-12-15; the track's decisions under PH30)

Written before any code of this item and before any run. Each tolerance is fixed here (PH-Q14); a change after a run is
marked CORRECTED or ADDED. The owner accepted PH40's bound in its general form as M5's check, on three conditions
(PH44): no ground rule breaks; a thing that crosses a realm's edge stays seamless and close to reality; the check is
generic, so the same check applies to every crossing, a ship's realm included.

**What the check claims (PH40's bound in its general form).**
- A write puts a place onto the record's grid (whole µm in the tier's cell, PH-Q4). One write moves a place by at most
  0.5 µm on each axis, and a velocity by at most 0.5 nm/s on each axis.
- A statement of a coasting thing is at most `record_drift_bound_m(w) + record_velocity_bound_mps(v) × t + 1 nm` off
  its true line on each axis: `w` the count of the place's writes, `v` the count of the velocity's writes, `t` the time
  since the line's start. The 1 nm is the margin for the double's own rounding (a hop's rotation; a row's travel held
  as one double).
- THE COUNT `w` is the sum of four terms:
  1. the seed's write: 1 when the line starts at a place that no write made; 0 when it starts at a statement;
  2. one write for each step of the thing (one step a tick; a gap's catch-up steps tick by tick);
  3. one write for each hop: the receiver writes the converted place again at its first step;
  4. for each hop through the row of a driven carrier (a hull, any moving child), the carrier's own writes at the hop:
     `1 + its steps` for a carrier with a speed, 1 for a carrier with nought speed (its step leaves its place as it
     is). A static row (a region's centre, which no write makes) counts 0.
- A line with nought speed adds no write a step, for the same reason.
- THE COUNT `v`: 1 for the seed, and 2 for each hop (the receiver's write, and the carrier's own velocity).
- WHERE A HOP TURNS THE AXES (a carrier whose facing is not its parent's axes) the check reads the offset's length
  against √3 times the bound, because the turned drift is no longer along the axes.
- An exact replay of the record's arithmetic outside the repo (the game's doubles; the truth in exact fractions) found
  this count, and found the terms needed. Six kinds of hop, 200 speeds to 20 m/s, 240 samples each (48 000 a kind): a
  static row off the cell's corner, up and down; a tier change, fine to galaxy and back; a moving hull; a moving hull
  turned by 30°. With the full count no sample is over the bound in any kind (the worst share 0.973–0.994). Without
  the seed's term 165–576 samples are over (the worst 1.52–1.92). Without the carrier's term 1 052 samples are over
  for the moving hull (the worst 1.68) and 4 for the turned one (1.03). Without the hop's term no sample is over (a
  step's drift is mostly 0.2–0.25 µm, so the samples leave room), but the hop is a real rounding, so the count keeps
  it.

**The truth (the oracle is not the code under test).**
- The truth line starts from the rig's own numbers (the seed's place and velocity), or from a statement the law wrote.
- At each hop the truth line is carried into the next frame through a TRUTH BOOK: a `PlacementBook` built at the hop's
  instant from the rig's numbers (a static region's centre; a carrier's own true line: its berth plus its speed times
  the time, and its facing). The one conversion (`vd_core::frame::transfer_motion`, a pure function) carries it. No
  row of the product enters a truth book.
- Each place is read as the separation of two lattice places (`LatticePos::separation`), never as metres from a
  realm's centre, so the check reads the same at any distance from that centre.

**The gates** (each a clause of every cell that uses the check):
- **T1, each statement.** Each statement of each holder, at its own stamp and in its own frame: on each axis within
  the bound above (after a turned hop, the length within √3 times it).
- **T2, the velocity.** On each axis within `record_velocity_bound_mps(v) + 1 pm/s` of the line's velocity (after a
  turned hop, the length within √3 times it). A reading says "bit for bit" where it is.
- **T3, the seam's own step (the seamless clause).** The receiver's first statement, against the source's statement
  at the hop's instant `T` mapped through the PRODUCT'S book at `T` (the parent's head book at `T`, which the test
  keeps at each tick) and carried on by its velocity to the receiver's stamp `t1`: on each axis within
  `record_drift_bound_m(1 + (t1 − T)) + record_velocity_bound_mps(1) × (t1 − T) × 0.05 s + 1 nm`, and the velocity
  within `record_velocity_bound_mps(1) + 1 pm/s`. So the hop adds no jump past its own write and the gap's steps. The
  instant `T`: for a loose thing and a player, the stamp of the receiver's first statement (the converted pose before
  its first step); for a hull, `T = t_a − g`, with `t_a` the tick of the adoption and `g` the receiver's
  `arrival_gap_ticks_max` after it. That stat is a maximum, so the cell requires it to be 0 before the hop; else the
  cell prints that `T` is not known and does not check T3 for that hop (marked).
  ★ CORRECTED after the first run (§3.55): for a player, `T` is the stamp of the source's last statement at or before
  the receiver's first stamp (the statement it shipped). The receiver steps a player's gap in the tick it lands the
  player, so its first statement is later than `T`. For a hull, `t_a` is the receiver's last pass when it adopts the
  hull (its head book's instant then), not the clock's tick. For a loose thing the reading does not change.
- **T4, the rows.** The product's row of each carrier at `T`, against the truth row: a static row within 1 nm; a
  driven carrier's rows read as a coast of their own (T1 and T2, with the carrier's own count).
- **T5, the path.** Each cell names its legs (the holder and its frame) and a budget of ticks for each hop. A hop past
  its budget FAILS.
- **T6, one holder at each tick.** ★ ADDED after the third run (§3.55). At each tick that a cell observes: no loose
  thing is counted-held by two shards (D-7b's per-tick law, `verify_transient_conservation_tick`); each durable thing
  has exactly one holder, the transfer's own window excused (P1's law, `verify_authority_unique`); and for a carrier
  that changes its parent, at most one parent's book states its row at each instant (SL1: the parent is the only
  writer). No tolerance: the laws' exact count. A second holder that steps the thing on the same line passes T1–T5,
  so T6 reads the holders themselves.

**The code** (tests and two pure functions; no product path changes):
- `vd_core::law::record_drift_bound_m(writes)` and `record_velocity_bound_mps(writes)`: the bound that a count of
  writes allows, read from the grids' own constants, so no test holds the literal `0.5e-6`. Their unit test: 0, 1 and
  157 writes (78.5 µm), and one write of a place on each axis, the cell's edge included. ★ CORRECTED (§3.55): M5's
  clauses (a′) and (b) held the literal; they now read `record_drift_bound_m`, the value unchanged.
- `vd_tests::coast`, THE ONE CHECK: the line and its truth, the count, the carry through a truth book, the seam's
  step, the readings. Its unit tests include a NEGATIVE CONTROL: a statement one write and 1 nm past the bound FAILS;
  a statement at the bound PASSES.
- The matrix reads three kinds of statement with the one check: a loose thing's pose (`OwnedTransients`, in any
  state); a player's pose (`Dots`; a copy, and a slot whose records have not landed, are not statements); a hull's row
  in its parent's head book, read back as a pose. The test keeps each author's head book at each tick, by its instant.
- p3's true-line bound (§3.47) reads `record_drift_bound_m(ticks + 1) + 1 nm`: the same number as its literal.

**The cells** (`tests/tests/crossing_matrix_e2e.rs`), each with its predicted result:
- **M3a (e), ADDED.** The player with no suit coasts out of the planet into the star system (the planet rig; a static
  row on the cell's corner). The line starts at the first statement after the throw's first step. Two legs. Predicted:
  PASS.
- **M5 (e), ADDED.** M5's loose thing: the hull's realm, System 7, the galaxy (a still driven carrier, then a static
  row with a tier change), and 40 ticks in the galaxy (M5 read only its first statement there). Its clauses (a′) and
  (b) stay as written: their count (the steps alone) is tighter than the general count, and it holds here because the
  seed (−5 m), the berth and the galaxy's row stand on the grid. Predicted: PASS.
- **M10, NEW: a loose thing passes through a berthed hull.** Seeded in System 7 off the grids at
  (0.000 123 4, −0.000 045 6, −5.000 000 37) m with the velocity (0.012 345 678 9, −0.006 543 2, −3.000 001 7) m/s. It
  enters the hull's realm on the ship's shard (DOWN), leaves it (UP), coasts on out of System 7 (a 60 m shell) into
  the galaxy, and 40 ticks there. Four legs and three hops; System 7 holds it twice. Budgets: 600 ticks into the hull,
  600 out of it, 4 000 into the galaxy. Predicted: PASS. ★ FAILED at T6, ADDED after the third run (§3.55): System 7
  keeps the thing after the galaxy takes it up (D-PHYS-1 (jjj)).
- **M11, NEW: a loose thing leaves a moving, turned hull.** System 7 adopts the hull again at its berth with the speed
  (1.0, 0.5, −0.7) m/s and a facing of 30° about (0.3, 1, 0.2), on the facing's grid (the rig checks that one write
  leaves that facing as it is). A loose thing seeded in the hull's realm at M10's place and velocity (in the hull's
  frame) leaves the hull's shell into System 7 (a 1 km shell), and 40 ticks there. Two legs and one turned hop through
  a moving carrier; the hull's own rows are checked as its own coast (T4). The cell prints System 7's
  `placement_skew_clamped` before and after. Budget: 600 ticks. Predicted: PASS. ★ CORRECTED after the first run
  (§3.55): the hull's line starts at System 7's last pass at the adoption (its head book's instant then), not at the
  clock's tick.
- **M12, NEW: a loose thing passes through a planet's realm.** The planet rig with the planet's centre OFF the cell's
  corner, at (2 000.000 123 4, −0.000 045 6, 0.000 078 9) m. Seeded in System 7 at that centre plus
  (0.000 123 4, −0.000 045 6, 30.000 000 37) m with M10's velocity: into the planet's realm (DOWN), out of it (UP),
  and 40 ticks in System 7. Three legs and two hops through a static row off the grid, so each hop's write moves the
  place. Budgets: 600 ticks each way. Predicted: PASS.
- **M13, NEW: a player with no suit coasts through the galaxy into the next star system.** The hull rig with no berth
  (System 7 a 60 m shell). The player is put at M10's seed in System 7 and thrown at (0, 0, −20) m/s with no suit. It
  crosses into the galaxy, and from the galaxy into System 8 (DOWN, a tier change; no run before crossed a player from
  the galaxy into a star system), and 40 ticks in System 8. Three legs. The line starts at the first statement after
  the throw's first step. Budgets: 600 ticks into the galaxy, 2 600 into System 8. Predicted: PASS. ★ CORRECTED after
  the second run (§3.55): thrown at (0.012 345 678 9, −0.006 543 2, −20.000 001 7) m/s. The first speed steps exactly
  1 m a tick (1 024 whole cells), so no step rounds and the legs could show no drift.
- **M14, NEW: a hull with no one aboard coasts out of its star system into the galaxy.** System 7 adopts the hull
  again at its berth with M10's velocity. Its statements are its rows in its parent's head book: System 7's, then the
  galaxy's. Two legs and one hop with a tier change; 40 ticks of rows in the galaxy. The cell prints the galaxy's
  `placement_skew_clamped` before and after. Budget: 2 000 ticks. Predicted: PASS.
- A new cell that is red shows an older defect: it is marked FAILED with its numbers and registered, and this item does
  not cure it.

**Not checked (registered).**
- A turning frame (a realm with a told turn, or a carrier with a spin): no rig tells a turn (`tell_rows` tells nothing
  on the rigs), and the law's own error there needs its own tolerance. NOT RUN.
- A player through a hull: a ship's shard steps no walker (the seat's interim, `flies_on_a_stick`), so a player cannot
  coast through a hull on today's code.
- A pull or a push: the line is straight only for a coast. A fall (M3b) and a hull's push (M4) keep their own checks.
- A carrier that speeds up: step 6 (PH3, the inside of a hull).
- The velocity's top: `on_record_grid` saturates near 9.22 × 10⁹ m/s (about 31 c). Read in the code, NOT RUN.

**The ground rules (PH44's first condition).** Tests and two pure functions in vd-core; no product path changes; no
wire arm and no SL6 ask; no cost a tick; nothing that a crash can lose (SL9 and PH35: the check reads, it holds no
state in the game). HR4 and PH1: the check names no kind of thing and no kind of realm; the same code reads a loose
thing, a player and a hull, in a star system's, a planet's, a galaxy's and a ship's realm. HR5: the two vd-core
functions are Tier-A and get their own unit test; vd-tests is not Tier-A. B74: targeted runs only (the new vd-core
test, vd-tests' library tests, the matrix file, the p3 file).

**Example.** A crate of ore drifts out of a hull's cargo bay at 3 m/s while the hull cruises at 1.3 m/s, turned 30°
from its star system's axes. The ship's shard writes the crate's place each tick in the hull's frame. When the crate
leaves the hull's shell, the star system's shard turns and adds the hull's row and writes the crate again in its own
frame. The check carries the crate's true line through the hull's true row, and it holds each statement of both shards
within 0.5 µm a write of that line. At the hop it holds the first statement of the star system within one write and
the gap's steps of the hull's last statement: no jump.

### 3.55 PH44: the runs of the one check of a coast (2026-12-15; the track's decisions under PH30; COMMITTED LOCALLY on PH45's word, pushed by PH47)

Not a ruling. The gates T1–T5 and the predictions are §3.54's, written before the runs; no tolerance changed. T6 was
ADDED after the third run (below); it has no tolerance (the laws' exact count). B74: targeted runs only. Each change
after a run is marked in §3.54 and in the code.

**The first run** (M3a (e), M5 (e), M10–M14): 3 PASS (M5 (e), M10, M12) and 4 FAILED. Each failure was a defect of
the test, not of the game. Each is CORRECTED with its reason:
- **M11 FAILED.** Each statement in System 7 and each row of the hull stood one hull's step off the true line:
  (0.049 999, 0.024 971, −0.034 995) m at the first statement (tick 132), 321 times the bound; 38 of 38 statements and
  158 of 158 rows over. The cause: the rig took the record's instant from the clock that `now_on` reads. A record
  speaks at the writer's last pass, and that pass is one tick before that clock when a test reads it between ticks
  (RUN: the head book's instant is that clock less one). CORRECTED: the instant is System 7's head book instant at the
  adoption. ★ CORRECTED (the review after the third run): the first text also gave a cause for the late clock
  (`observe_clock_syncs` runs after the authors) and cited the order record's example (`crates/node/src/app.rs:213`).
  That example is about Bevy 0.18 and is not a reading of today's schedule, so that cause is NOT MEASURED.
- **M14 FAILED at the rig's own assert.** The rig required the speed on its grid. §3.54 gives M14 M10's speed, which
  is off the grid by design (the seed's write counts it). CORRECTED: the rig asserts the facing only, because the
  truth's row reads the facing. The hop's instant read the same clock as M11's rig; CORRECTED to the galaxy's head
  book instant at the adoption, less the gap.
- **M3a (e) and M13 FAILED before their legs.** T3's lookup wanted the source's statement at the receiver's first
  stamp (ticks 174 and 84). A player's receiver steps the gap in the tick it lands the player (`live_arrivals`), so its
  first statement is later than the shipped one, and the source states nothing after it ships. CORRECTED: the
  source's last statement at or before the receiver's first stamp (ticks 171 and 81, the shipped ones) and the
  author's book at that instant. `coast::seam` already carried the pose over the gap (3 ticks here); it did not change.
  A loose thing's receiver notes its converted pose at the shipped stamp, so its readings did not change.

**The second run**: 7 PASS. M13's legs in System 7 and in System 8 read 0.0000 µm. The design's speed (0, 0, −20) m/s
steps exactly 1 m a tick (1 024 whole cells), so no step rounds and the legs could show no drift. CORRECTED (the
cell was too weak, not wrong): thrown at (0.012 345 678 9, −0.006 543 2, −20.000 001 7) m/s, the bound unchanged. The
third run: M13 PASS.

**The review after the third run: a second holder that no coast clause sees.** The third run read 7 of 7 PASS. A
review found that M10's leg "System 7, after the hull" held 104 statements to tick 439, while the galaxy held the
thing from tick 398. A probe (removed after its run) read both shards at the run's end: System 7 held the thing as
`Held { outbound: Some(batch) }`, the galaxy as `Held { outbound: None }`. System 7 counted 2 batches sent, 1
hand-over and 2 release no-ops (`transient_release_noop`). The law steps a second holder's thing on the same true
line, so T1–T5 pass it. ADDED: T6, one holder at each tick (§3.54), in the one check (`Trace::note_holders`,
`Trace::row_authors`) with two negative controls. Every cell that calls the check reads T6 (`assert_coast`), and M14
also reads its hull's one parent. M10 also prints each change of System 7's state of the thing.
★ CORRECTED with it:
- §3.54 said that no test holds the literal `0.5e-6`. M5's clauses (a′) and (b) held it. They now read
  `record_drift_bound_m`, the value unchanged.
- The third run's text gave 9 hops of a loose thing and 13 hops in all. These were counting errors: 8 hops of a loose
  thing (M5 (e) 2, M10 3, M11 1, M12 2) and 12 hops in all (also M3a (e) 1, M13 2, M14 1).

**The fourth run** (the final run; the whole matrix file): 13 PASS. M10 FAILED at T6, as T6 must. M4 FAILED at its
clause (f), as PH42 registered it (the seam that left). T1–T5's readings did not change.
- **M10 FAILED at T6.** 37 of 426 ticks read with two holders: System 7's node and the galaxy's node, from tick 404
  (the galaxy takes the thing up) to tick 440 (the run's end). System 7's states of the thing (RUN):
  `Held { outbound: None }` from tick 15; `Held { outbound: Some(X) }` from tick 66 (it ships the thing into the hull);
  `Departing` from tick 69; gone from tick 73; `Arriving` with the batch X from tick 334 (the hull ships the thing
  back, under the same id); `Held { outbound: None }` from tick 338; `Held { outbound: Some(X) }` from tick 399, and
  never `Departing` after it. X is `TransferId(76804549420016832574894647386227712257)` at each of the three
  hand-overs.
- **The cause** (read in the code; the one id RUN). The orchestrator makes a loose thing's batch id from the thing, the
  source realm's lease fence and the attempt 0 (`crossing_transfer_id(req.subject, req.src_realm_fence, 0)` in
  `handle_transient_crossing_request`, `crates/node/src/saga_runtime/crossing.rs`). Each realm of the rig holds its
  lease at one fence, so each hand-over of the thing takes the same id. The source records its release by that id
  (`on_transient_release`, `crates/sim/src/stub/transient.rs`). At the third hand-over System 7 finds its own first
  release, does nothing, and still sends the acknowledgement that lets the galaxy take the thing up. The thing then
  exists twice, and System 7 steps its copy on the same line without end. The journal keeps each step for the
  shard's life (`AppliedSteps`, a set with no prune), so the collision comes at any later time while the shard holds
  that lease. The defect is older than PH44 (the batched hand-over of slice 3f-C, P3). It was NOTED BEFORE: C-6c's
  round-trip gate (DEFERRED.md) gave each leg a fresh thing to avoid it, on the premise that production fences
  advance per re-home. A realm's lease fence advances only when its lease is granted again (a renewal keeps it,
  `Directory::renew`; read in the code), so that premise does not hold within one lease. M10 reproduces the
  collision on the shipped path. NOT CURED (§3.54's rule: a red cell shows an older defect); registered as D-PHYS-1
  (jjj). Read in the code, NOT RUN: out, back and out again between the same two realms leaves the thing at its
  source (the destination's journal also holds the id, so it acknowledges an adopt that it does not make); T5
  catches that form, T6 does not. Neither form needs a hull.
- **T6 PASS in every other cell** (one holder at each tick read): M3a (e) 220 ticks, M5 (e) 227, M11 160, M12 393,
  M13 2 050, M14 203. M14's hull: one parent's row at each of 203 instants (System 7's rows to tick 176, the galaxy's
  from tick 177).

**The readings** (the fourth run; the same as the third). Each line is the worst statement of a leg; the share is of
the bound at that statement (after a turned hop, the length against √3 times the bound). Every velocity is within
0.200 of its bound, bit for bit where the speed was on its grid.

| Cell | Leg or seam | Statements (ticks) | Worst off the line | Share |
|---|---|---|---|---|
| M3a (e) | the planet's realm | 157 (15–171) | 0.375 µm | 0.749 |
| M3a (e) | System 7 | 61 (174–234) | 43.375 µm | 0.400 |
| M3a (e) | T4, the planet's static rows in System 7 | 220 | 0 | 0 |
| M3a (e) | T3 out of the planet (T 171, first 174) | — | 0.250 µm | 0.125 |
| M5 (e) | the still hull's realm | 120 (15–134) | 0.750 µm | 0.500 |
| M5 (e) | System 7 | 66 (132–201) | 36.750 µm | 0.397 |
| M5 (e) | the galaxy | 38 (199–240) | 37.063 µm | 0.394 |
| M5 (e) | T4, the hull's rows; System 7's rows in the galaxy | 227 each | 0 | 0 |
| M5 (e) | T3 out of the hull (132), into the galaxy (199) | — | 0 | 0 |
| M10 | System 7, before the hull | 53 (15–67) | 0.684 µm | 0.683 |
| M10 | the hull's realm | 266 (65–334) | 90.065 µm | 0.563 |
| M10 | System 7, after the hull | 104 (332–439) | 119.990 µm | 0.562 |
| M10 | the galaxy | 38 (398–439) | 108.613 µm | 0.558 |
| M10 | T4, the hull's rows; System 7's rows in the galaxy | 426 each | 0 | 0 |
| M10 | T3 into the hull (65), out of it (332), into the galaxy (398) | — | 0 | 0 |
| M11 | the moving, turned hull's realm | 120 (15–134) | 0.684 µm | 0.683 |
| M11 | System 7, turned | 38 (132–173) | 29.225 µm | 0.144 |
| M11 | T4, the moving hull's rows in System 7 | 159 (15–173) | 1.563 µm | 0.521 |
| M11 | T3 out of the hull (132) | — | 0 | 0 |
| M12 | System 7, before the planet | 87 (15–101) | 23.450 µm | 0.565 |
| M12 | the planet's realm | 265 (99–367) | 100.300 µm | 0.567 |
| M12 | System 7, after the planet | 38 (365–406) | 110.375 µm | 0.566 |
| M12 | T4, the planet's rows (its centre off the grid) | 393 | 0 | 0 |
| M12 | T3 into the planet (99), out of it (365) | — | 0 | 0 |
| M13 | System 7 | 66 (16–81) | 0.403 µm | 0.803 |
| M13 | the galaxy | 1 938 (84–2 021) | 546.882 µm | 0.545 |
| M13 | System 8 | 41 (2 024–2 064) | 545.643 µm | 0.543 |
| M13 | T4, System 7's and System 8's rows in the galaxy | 2 050 each | 0 | 0 |
| M13 | T3 into the galaxy (T 81, first 84) | — | 1.477 µm | 0.738 |
| M13 | T3 into System 8 (T 2 021, first 2 024) | — | 1.523 µm | 0.761 |
| M14 | the hull's rows in System 7 | 162 (15–176) | 0.920 µm | 0.613 |
| M14 | the hull's rows in the galaxy | 41 (177–217) | 45.855 µm | 0.556 |
| M14 | T4, System 7's rows in the galaxy | 203 | 0 | 0 |
| M14 | T3 into the galaxy (T 174: the pass 176 less the gap 2; first 177) | — | 0.855 µm | 0.427 |

M11 and M14 printed `placement_skew_clamped` 0 before and 0 after. The worst share of all legs is 0.803 (M13's first
leg, 66 statements). M10's leg "System 7, after the hull" includes the second thing's statements after tick 398: they
pass T1–T5, because System 7's law steps the second thing on the same line.

**The other runs** (on the final tree). vd-core's library: 424 PASS; after a later fix of a doc comment in `law.rs`,
its bound test PASS again. vd-tests' library: 14 PASS (the coast check's 8, three negative controls among them).
`p3_transient`: 13 PASS. `cargo fmt` and `cargo clippy` (vd-core and vd-tests, all targets, no deps, `-D warnings`):
clean. M5's correction, owed since PH42 (PH40's grid bound), is this item: M5 (e).

**PH44's three conditions, as the runs read them** (the track's judgment, not a ruling):
1. **No ground rule breaks by this build.** No line of the game changed: `crates/sim`, `crates/node` and
   `crates/wire` are as before. Two pure functions in `vd_core::law`, which only tests read now; T6 reads the
   harness's reports only. No new data crosses; no wire arm; no SL6 ask; no cost a tick; nothing that a crash can
   lose. But the check found an older break of a ground rule in the game: on M10's path the hand-over breaks HR2's
   conservation (a second thing, (jjj)).
2. **Seamless and close to reality on the paths run, with one exception.** A loose thing's first statement after a
   hop is the source's statement mapped, with no step (0 µm at 8 hops). A player's is within 1.523 µm of the source's
   statement carried over its 3-tick gap (0.761 of its bound). No hop added a jump past its own write and the gap's
   steps. Over 97 s at 20 m/s, through the galaxy and two hops, the player stood at most 0.55 mm off its true line
   (the bound then about 1.0 mm). A static row is exact, also off the grid. THE EXCEPTION: a thing that leaves one
   realm a second time exists twice (M10, (jjj)); a player sees two crates. THE LIMITS (NOT RUN): each frame of the
   runs is still, but a real planet turns, and the check refuses a turning frame ((ggg)); no pull and no push acts on
   a coast.
3. **Generic on the kinds and realms run.** One check, with no kind of thing and no kind of realm in it, ran on a
   loose thing, a player and a hull's own rows, through a still hull's realm, a moving hull's realm turned 30°, a
   planet's realm with its centre off the grid, two star systems and the galaxy at its 2 m tier: 12 hops, down and
   up. The count follows what the path does (a seed, a step, a hop, a carrier's writes), never what a realm is. T6
   reads a loose thing, a player and a hull by the laws of their durability class and by SL1, never by kind. THE
   LIMITS (NOT RUN): a player in a ship's realm (the owner named Ships; a ship's shard steps no walker today, (hhh));
   a turning frame ((ggg)).

**A fact for later tests (not a defect).** A record that a test puts into a writer's book speaks at that writer's last
pass, one tick before the clock that the shard holds after its tick. A test reads the head book's instant for it.

**Not run, still registered** (§3.54): a turning frame; a player through a hull; a pull or a push; a carrier that
speeds up; the velocity's top. T6 reads each tick that a cell observes (from its first observation; not the rig's
boot), and it reads a hull's one parent in M14 only (the one cell where a hull changes its parent). Owed on the
owner's word: HR5's coverage run, the cluster session and its gates.

**Next** (the track's recommendation): (jjj)'s cure first, because it breaks HR2 in the game today: a short design
(each hand-over needs its own id, and a request sent again must keep its id; the options and their prices, with an
SL6 ask where one needs new data), M10 its red test. Then the coast check in a turning frame ((ggg)).

**Example.** A miner throws a sample bag out of a hull's airlock at 20 m/s toward the next star system. The star
system's shard writes the bag's place each tick, then the galaxy's shard, then the next star system's. Each write
moves the bag at most 0.5 µm on each axis. After 97 s and two crossings the bag stands at most 0.55 mm from the line
that the throw started, and no crossing moves it by more than its own write and the gap's steps. But a crate that
drifts into a berthed hull's realm, drifts out again and then leaves the star system (M10's path) stays in the star
system and also appears in the galaxy: two crates, until (jjj)'s cure.

### 3.56 (jjj)'s cure, each hand-over of a loose thing has its own id: the design and the gates before the code (2026-12-16; ruling PH45, "Commit and proceed"; the track's decisions under PH30; NOT A RULING)

**The defect again, from the code** (the run is M10's, §3.55):
- The orchestrator mints a batch's id from the thing, the source realm's lease fence and the attempt 0
  (`crossing_transfer_id(req.subject, req.src_realm_fence, 0)` in `handle_transient_crossing_request`). A realm's
  fence changes only at a new grant of its lease (`Directory::renew` keeps it), and the first lease of each realm
  takes the same first fence (C-6c's note: every realm of its rig rests at `Fence(1)`). So every hand-over of one
  thing takes one id while those leases last (RUN: one id at M10's three hand-overs, from System 7, the hull and
  System 7).
- Each shard journals each step by its id and its step (`AppliedSteps`), and it never drops a row. A step that the
  journal holds does nothing, but the shard still sends its acknowledgement, so the saga goes on.
- So the defect has THREE FORMS. The role that each shard had before decides the form:
  1. TWO THINGS. The source released this id before, so its release does nothing. The destination never adopted this
     id, so it adopts and promotes. (M10: System 7 and the galaxy; RUN.)
  2. A THING THAT NEVER CROSSES. The source released this id before, and the destination adopted it before. Both do
     nothing, and the thing stays at its source. (Out, back and out again between two realms; read in the code;
     ★ RUN after this design: R1, FAILED as predicted, §3.57.)
  3. A LOST THING. The source never released this id, so it releases and removes its copy. The destination adopted
     this id before, so it adopts nothing. (System 7 → galaxy → System 8 → galaxy: the galaxy adopts a second time
     at the third hand-over; read in the code; ★ RUN after this design: R2, FAILED as predicted, §3.57.)

**What the cure must hold** (written before the options):
- C1: each hand-over of a thing has its own id at the source, at the destination and at the orchestrator.
- C2: a request that the source sends again in one hand-over keeps its id. The source sends the request again each
  5 ticks while it holds the thing outside its realm (`k_dwell`), and this mends a lost grant.
- C3: a grant that arrives late, from an earlier hand-over, never moves the thing of a later stay.
- C4: no order of messages is assumed. The harness's fabric delays each message by its own draw
  (`max_extra_delay_ticks`, read in the code), so a later message can arrive first.
- C5: one machinery that names no kind of thing and no realm (HR2, HR3, PH1); no cost a tick; the least new data, and
  an SL6 ask before any.

**The options, with their prices:**
- (a) THE STAY'S OWN ID (the track's recommendation). ★ CORRECTED before any build (a review after the red runs; read in
  the code): the first text keyed a stay by its instant, the shard's universe tick at the adopt or at a seed. That
  instant can repeat. A shard's universe tick is 0 until its first clock sync (`ClockSample`), and it changes only when
  a sync arrives (`observe_clock_syncs`); the sync is a Membership-class message, which the cluster may lose. A shard
  also adopts a loose thing before its first sync (`process_inbound` has no sync gate). So two stays of one thing at one
  realm could take one instant. NOW: each shard's copy of a thing records the id of the hand-over that began its stay
  (`Transient::stay`, a `TransferId`: the batch's id at the adopt; at a seed, the genesis value `TransferId(0)`), and it
  keeps that id while the thing rests and wakes. The request carries it (one new field, `stay`). The orchestrator mints
  the next id from the thing, the source realm, the source realm's fence and the stay (a new `transient_batch_id`, in
  the crossing namespace `0x39`). The source derives the same id and refuses a grant for another stay (counted). So each
  id names the one before it, and two stays of one thing share an id only if two hashes collide, the risk that every
  transfer id already takes (`namespaced_transfer_id` keeps 120 bits; read in the code). No clock and no sync gate take
  part. A thing's first stay takes the genesis value, because a thing is made once; today the game makes a loose thing's
  record only at the adopt, and the harness and the tests' helpers make one at a seed (read in the code, every crate); a
  maker in the game must never give a new thing the id of an earlier one (the condition (nnn) below). C1–C5 hold. THE
  PRICE: a wire change (the request's new field, wire minor 51; the floor stays 49, as at minor 3, which appended
  `to_parent` to this same request: a mesh carrier, and no shard link negotiates a minor, so a build that mixes old and
  new shards stays D-31's item). THIS IS THE SL6 ASK. The build's items, the costs, G-STAY-STAMP and the example below
  are CORRECTED with it.
- (b) A COUNT OF HAND-OVERS THAT CROSSES WITH THE THING. The batch carries the count to the destination (new data across
  a realm's edge), and the request carries it to the orchestrator (the same wire change as (a)). It is more data than
  option (a) for the same result. Refused. ★ CORRECTED with (a): (a)'s id is about 18 bytes and (b)'s
  count 1 to 3 bytes, so "more data" holds only at the realm's edge. The reason stands there: (b) adds new data that
  crosses a realm's edge with the thing (SL6), and (a) adds none, because the destination already holds the id of the
  batch that it adopts.
- (c) THE ORCHESTRATOR'S LIVE INDEX (no wire change). The orchestrator uses again the id of a live hand-over of the
  same thing from the same realm and fence, and it mints a new id otherwise. It fails C3 and C4. When the source's
  last message of a hand-over is lost or late, the saga stays live while the thing comes back to that realm, and
  the new stay's request takes the old id (the defect again). A late request after the saga ended mints a new id,
  and its grant can move the thing of a later stay toward the old destination. Refused.
- (d) THE DESTINATION REALM IN THE ID (no wire change). It cures form 1 when the two destinations differ (M10), but
  not form 2 or form 3 (one destination twice). Refused.
- (e) THE THING'S STATE IN PLACE OF THE JOURNAL (no wire change). A step acts by the thing's state, not by its id.
  It fails at the destination: a batch that the source's outbox sends again after the promote would land again over
  the promoted copy, and that stale copy would wait as Arriving for ever. That is the reason for the batch's
  journal row (R-6d3c). Refused.

**The build of (a), after the owner's SL6 word** (each item the track's decision under PH30):
1. vd-wire: `TransientCrossingRequest::stay: TransferId`, appended (a postcard field-append, as `to_parent`);
   `transient_batch_id(subject, from_realm, src_realm_fence, stay)`; the wire ledger's minor 51.
2. vd-node: `handle_transient_crossing_request` mints by `transient_batch_id`. Nothing else in the saga changes (read in
   the code: that is the one product site of a loose thing's batch id; the harness's oracle reads a go-token by its
   fence only; the saga's restore and its re-solicit carry the saga's own id).
3. vd-sim: `Transient::stay`, set at the adopt (the batch's id) and at each seed (the genesis value); the request
   carries it; `on_transient_crossing_grant` flips the thing only on the grant of its own stay's id and counts a grant
   for another stay (`transient_grant_other_stay`).
4. vd-harness and vd-tests: each seed sets the genesis stay.
5. The older tests that pin today's rule (the batch's id `crossing_transfer_id(subject, fence, 0)`) are CORRECTED to the
   new rule, each with its reason. They are in vd-node's saga tests, vd-sim's containment and crossing tests and
   `crossing_e2e` (read in the code); some of these pin a durable crossing's id, which does not change, so each is read
   at the build.

**The costs** (PH35):
- A tick: none. No new per-tick path. The source sends its request at the dwell's cadence, as today, with one more field
  (a postcard varint of the id: 18 bytes for an id of the crossing namespace, 1 byte for the genesis value; read from
  the encoding, NOT MEASURED).
- Memory: 16 bytes in each held thing's record (the id's size; the record's padding NOT MEASURED).
- THE LEDGERS. Today the hand-overs of one thing share one id, so they add no row after the first. After the cure, each
  hand-over adds its own rows: one at the source (the release), two at the destination (the batch and the promote), each
  an element of 32 bytes in a set (read from the types, NOT MEASURED), and one go-token at the orchestrator, in its RAM
  and in its store. Neither ledger drops a row today (the journal's retention bound is owed since slice 1d.1;
  `batch_goes` is never collected, as `vd_harness::oracle` states). So the cure makes their growth follow the
  hand-overs, not the things. Example: 10 000 loose things that each cross once a minute add about 30 000 journal rows
  and 10 000 go-tokens a minute across the cluster. A retention bound is owed before many players (registered as (mmm)
  below). ★ ADDED after the owner's question on high load (2026-12-16; MEASURED in a scratch program outside the repo,
  with the same element types and ids spread as hashes, a million hand-overs): a journal row takes about 53 bytes of RAM
  (its 32-byte element and its share of the tree's nodes), and a go-token about 63 bytes, plus its record in the
  orchestrator's store (NOT MEASURED). Example of a high load: 1 000 loose things that cross a realm's edge each second
  add about 570 MB an hour to the shards' RAM and 230 MB an hour to the orchestrator's RAM. Today the rate is the same
  when each thing crosses once (a projectile); the cure adds rows only for a thing that crosses again. With one id for
  each hand-over, each row belongs to one finished hand-over, so the bound can drop it once no message of that hand-over
  can come again; with today's shared id no row can go safely, because a late message of an old hand-over would act on
  the thing's next hand-over.
- A crash: no change. A loose thing lives in its shard's RAM, and a crash of that shard loses it, as today. The
  orchestrator keeps its sagas and its go-tokens in its store, as today.

**The gates and the red tests** (written before any run; no tolerance, because each reads a count of holders or an
exact id):
- G-STAY-ID (vd-wire, unit): two stays of one thing give two ids; one stay gives one id; the id's namespace is
  `0x39`.
- G-STAY-MINT (vd-node, unit): the orchestrator mints from the request's stay; two requests of one stay start one
  saga, and two stays start two.
- G-STAY-GRANT (vd-sim, unit): the source flips on its own stay's grant and refuses another stay's grant (counted); a
  second grant of its own stay is a no-op, as today.
- G-STAY-STAMP (vd-sim, unit): the adopt records the batch's id as the stay; a seed records the genesis value; a thing
  that rests and wakes keeps its stay.
- ★ ADDED before any build (the same review): G-STAY-GRANT and G-STAY-STAMP run on the shard-kind pair (HR4's
  G-IDENTICAL). G-KIND-FENCE and the law-name fence (PH17) still pass after the build: the stay is the crossing's own
  bookkeeping, an id like the outbound batch id that `TransientStatus::Held` holds today, and it names no kind and no
  state of the thing.
- THE RED CELLS, on today's code first (the harness tier, C-6c's rig: System 7's, the galaxy's and System 8's
  shards; ONE thing through every leg; each tick reads every shard's held things; the test prints each realm's
  fence, because the forms depend on one fence for all three realms):
  - R1, OUT, BACK AND OUT (System 7 → galaxy → System 7 → galaxy). PREDICTED on today's code: FAILED at the third
    hand-over, by form 2 (System 7 keeps the thing, and the galaxy never holds it again). After the build: PASS.
  - R2, THE CHAIN (System 7 → galaxy → System 8 → galaxy → System 7). PREDICTED on today's code: FAILED at the third
    hand-over, by form 3 (no shard holds the thing after System 8 releases it). After the build: PASS.
  - M10 (the matrix): FAILED at T6 today (form 1, RUN). After the build: PASS.
  - Each red cell also asserts at most one holder at each tick.
- ★ ADDED before any build (the second review): a leg of R1 and R2 ends only when no saga is live. A request that
  arrives after its hand-over ended starts a saga that never ends ((lll)), and then a leg would read FAILED on a correct
  cure. In this rig that cannot happen: the fabric has no loss, no copy and no extra delay (the default link policy;
  read in the code), so each request arrives before its saga ends. A rig with faulted links is not in this cure's gates.
- After the build, the older gates run again: `p3_transient`, `three_shard_round_trip_e2e`, the matrix (M4 (f) as
  registered), vd-sim's and vd-node's transient tests, and vd-wire's tests.

**Registered by this design** (read in the code, NOT RUN; older than PH45; not in this cure):
- (kkk) A REQUEST SENT AGAIN TOWARD ANOTHER REALM IN ONE HAND-OVER. When the first grant is lost and the thing's
  container changes before the source asks again, the orchestrator grants the live saga's id with the new realm's
  node, but the saga promotes at its first destination. The new destination's copy waits as Arriving (uncounted),
  and the source removes its own copy: the thing is lost.
- (lll) A REQUEST THAT ARRIVES AFTER ITS HAND-OVER ENDED starts its saga again (a saga leaves the orchestrator at its
  tombstone), and that saga waits in AwaitAdopt while its source lives (the probe is a no-op at a live source).
  Today its grant can move the thing of a later stay. With the cure the source refuses that grant, so the thing stays
  whole; the saga stays.
- (mmm) THE LEDGERS' RETENTION. The shards' step journal and the orchestrator's go-tokens drop no row (above). A
  bound is owed before many players. A row can go only when no message can bring its step again; the destination's
  batch row needs a bound on the outbox's replay.

**A condition of the cure** (★ ADDED with (a)'s correction; read in the code; NOT RUN): (nnn) THE GAME'S MAKER OF A
LOOSE THING (S1.8's debris, projectiles, dropped blocks and rockets; today the game makes a record only at the adopt)
must never give a new thing the id of an earlier one, because the first stay of each thing takes the genesis value.

**Example.** A crate drifts out of System 7 into the galaxy, back into System 7, and out into the galaxy again. Today
the third crossing finds its id in both journals: System 7 keeps the crate, and the galaxy never holds it again. With
the cure, the crate's second stay in System 7 began under the id of its second crossing, so the third crossing has its
own id, and the galaxy holds the crate again.

### 3.57 (jjj)'s red runs on today's code (2026-12-16; ruling PH45; on `db8fc1f3`, no product change)

Not a ruling. The predictions are §3.56's, written before the first run. The cells have no tolerance: each reads a
count of holders. B74: targeted runs only.

**The rig** (`tests/tests/three_shard_round_trip_e2e.rs`): C-6c's rig, with System 7's, the galaxy's and System 8's
shards. ONE thing (a crate) goes through every leg. The rig seeds the crate at System 7's centre under System 7's
realm fence. At each tick the rig writes the leg's waypoint into every copy of the crate (C-6c's scripted position),
steps once and reads every shard's held things. A leg ends when its shard holds the crate alone and no saga is live.
A leg that does not end in 200 ticks is FAILED, and the drive stops there. Each cell asserts that every leg ends and
that no tick has two holders.

**The fences** (RUN; each cell prints them): System 7, the galaxy and System 8 hold their leases at `Fence(1)`. So
every hand-over of the crate takes one batch id, `crossing_transfer_id(the crate, Fence(1), 0)`, from any source
realm.

**R1, out, back and out again (System 7 → galaxy → System 7 → galaxy): FAILED at leg 3, as predicted (form 2).**
- Leg 1 PASS. Leg 2 PASS. Leg 3 FAILED: after 200 ticks System 7 still holds the crate, and the galaxy never holds it
  again.
- System 7 counts 2 release no-ops (`transient_release_noop`): its journal holds its release of leg 1, so it does
  nothing. The galaxy counts 1 adopt redelivered (`transients_adopt_redelivered`) and 1 promote no-op
  (`transient_drop_noop`): its journal holds its adopt and its promote of leg 1, so it sends the acknowledgements and
  does nothing. ★ ADDED after the first run (a reading only, no new assert): each shard's counts at the end of each
  leg. Every count is 0 after legs 1 and 2, so all four come in leg 3. In leg 3 the galaxy counts one adopt and one
  promote, but System 7 counts two releases: the cause of the second release is NOT MEASURED.
- 227 ticks read. No tick with two holders.

**R2, the chain (System 7 → galaxy → System 8 → galaxy → System 7): FAILED at leg 3, as predicted (form 3).**
- Leg 1 PASS. Leg 2 PASS. Leg 3 FAILED: after System 8 releases the crate, no shard holds it. A LOST THING. Leg 4
  did not run.
- System 8 counts no no-op: it never released the id before, so its release applies. The galaxy counts 1 adopt
  redelivered and 1 promote no-op (its rows of leg 1). System 7 counts none.
- 227 ticks read. No tick with two holders: the one-holder assert does not see form 3, and the leg's own assert sees
  it.

**The other runs** (the final tree: the test file after `rustfmt`, its module note and the leg's counts):
- C-6c's round trip (`three_shard_round_trip_flips_the_holder_through_the_full_chain_both_ways`, a fresh thing at
  each leg): PASS.
- `cargo fmt -p vd-tests -- --check`: clean.
- `cargo clippy -p vd-tests --tests --no-deps -- -D warnings`: clean.

**What the runs show.** The three forms of (jjj) are RUN: two things (M10), a thing that never crosses (R1) and a lost
thing (R2). The role that each shard had in the earlier hand-over with the same id decides the form:
- The source released the id before, and the destination never adopted it: two things.
- The source released the id before, and the destination adopted it before: the thing stays at its source.
- The source never released the id, and the destination adopted it before: no shard holds the thing.

No form needs a hull, and each form breaks HR2's conservation. C-6c's note gave a fresh thing to each leg on the
premise that a fence advances at each re-home. That premise does not hold for a loose thing: CORRECTED in the test
file's module note.

**Next**: the owner's SL6 word on §3.56's one new field (in the request, the id of the hand-over that began the
thing's stay; wire minor 51). Then the build by §3.56's items 1–5. After the build R1, R2 and M10 must PASS, and the
older gates run again.

**Example.** A crate drifts out of System 7 into the galaxy and on into System 8. Then it drifts out of System 8 into
the galaxy again, and today it vanishes. System 8 lets the crate go, but the galaxy finds the crate's first crossing
under the same id in its journal, so it takes nothing up.

### 3.58 PH46: the cure built, and the end of a hand-over that moves no thing (2026-12-16; ruling PH46, "Build it please"; the track's decisions under PH30; NOT A RULING)

Not a ruling. PH46 gives the SL6 word on §3.56's one new field (`stay`, wire minor 51, the floor 49). It asks for the
cure and the limit on the two ledgers in one step of two slices: the cure first, then the limit with its design and
gates before its code. It is not a commit word. B74: targeted runs only.

**Slice 1 as built by §3.56's items 1–5** (committed and pushed on PH47's word):
1. vd-wire: `TransientCrossingRequest::stay`, appended; `GENESIS_STAY`, the first stay of each thing;
   `transient_batch_id(subject, from_realm, src_realm_fence, stay)` in the namespace `0x39`; `PROTO_MINOR` 51, the
   floor 49.
2. vd-node: `handle_transient_crossing_request` mints the batch's id by `transient_batch_id` from the request's stay.
3. vd-sim: `Transient::stay` (the adopt sets the batch's id; a seed sets the genesis value). The request carries the
   thing's stay. A dot that carries a loose thing's tag has no stay, so it sends no request, and the shard counts it
   (`crossing_transient_no_stay`). The grant flips a settled thing only when the grant's id is the id of the thing's
   own stay. The shard counts another stay's grant (`transient_grant_other_stay`) and a grant that it gets with no
   lease for its realm (`transient_grant_no_lease`).
4. vd-harness and vd-tests: each seed sets the genesis stay (38 records).
5. Three older tests CORRECTED, each with its reason in its comment: vd-sim's
   `the_grant_demux_flips_a_source_transient_to_crossing` granted the made-up id 77, and now the grant carries the id
   of the thing's stay; vd-node's `transient_request_grants_resolved_dest` and
   `transient_request_grant_starts_a_batchhandoff_awaitadopt_saga` pinned the old id, and now they pin the id that the
   request's stay gives. No durable crossing's id changes.

**The runs of slice 1** (no tolerance: each check reads a count, an exact id or a holder):
- vd-wire: 110 unit tests and `intershard_closed`'s 7 PASS, with G-STAY-ID.
- vd-node: 216 PASS, with G-STAY-MINT and the two CORRECTED tests.
- vd-sim (the modules of loose things, containment, crossing, the law of loose things, movement, placement and the
  table of kinds): 241 PASS and 1 ignored, with G-STAY-GRANT, G-STAY-STAMP and the lane with no stay, each on
  `system_kind()` and `planet_kind()` with equal readings (G-IDENTICAL). G-STAY-GRANT with the lease: the first stay's
  grant is refused, the own stay's grant flips the crate and ships its batch, a second own grant does nothing; with no
  lease each grant is counted and the crate stays settled. G-STAY-STAMP: the crate is adopted at tick 101, rests at
  tick 181, wakes at tick 182 and rests again at tick 262, and at each of the 162 readings its stay is the batch's id.
- vd-harness: 98 PASS.
- vd-tests: `crossing_e2e` 7, `p3_transient` 13 and `p3_orch_kill` 5 PASS. The matrix: 14 PASS, and M4 (f) FAILED as
  registered. ★ M10 PASSES (FAILED at T6 before the cure, §3.55). `frame_conversion_e2e`: 16 PASS and its 2
  registered reds (D-PHYS-1 (o)); its slow chord-error test skipped, as before.
- `cargo check --workspace --all-targets --keep-going`: every target compiles except the terrain track's
  `forest_bench` example (`Species::DwarfPine` and `Species::Willow` not covered), as before.
- The red cells (§3.57's rig): R1 PASSES (its 3 legs, one holder at each of 43 ticks, no journal hit). R2 FAILED at
  leg 3 (System 8 → galaxy): the galaxy holds the crate alone, but a saga stays in AwaitAdopt for the leg's 200
  ticks. C-6c's round trip (`three_shard_round_trip_flips_the_holder_through_the_full_chain_both_ways`) FAILED at its
  third leg by the same cause; it PASSED before the cure.

**The cause, RUN** (a probe in the test that prints each copy, each live saga and each shard's counts at each tick;
deleted after the reading):
1. At leg 3's adopt the galaxy places the crate at System 8's point in its own frame (x ≈ 203.3 m) and seeds the
   crate's previous point there.
2. The next tick the rig writes the leg's waypoint (the gap, x ≈ 73.3 m) into the galaxy's copy: a jump of 130 m
   across System 8 (its centre at x ≈ 130 m).
3. The galaxy's swept test reads the line from 203.3 m to 73.3 m. The line passes through System 8, so the galaxy
   asks to hand the crate to System 8.
4. The orchestrator mints a new id from the crate's stay (the id of leg 3), starts that saga and grants it. The galaxy
   flips the crate to `Crossing`.
5. The emit's entry check refuses, because System 8 does not hold the point 73.3 m (the galaxy counts
   `flush_stale_entry` 1, `flush_stale_exit` 0 and `placement_book_miss` 0). The galaxy keeps the crate as
   `Held{None}` and ships no batch.
6. The saga waits in AwaitAdopt without end: the orchestrator re-solicits the galaxy each 8 ticks, and a live source
   does nothing on a re-solicit.

Before the cure the galaxy's request took `crossing_transfer_id(the crate, Fence(1), 0)`, the id of System 8's leg-3
saga, which was still live. So the request joined that saga, and the wait did not show. The wait is older than the cure:
it is (lll)'s family, in order, with no late message. The cure shows it.

**A second reading, RUN** (the same probe, with leg 3 let end while its saga waits): leg 4 (galaxy → System 7) LOSES
the crate.
- The refusal did not move the crate's stay, so the galaxy's next request, toward System 7, minted the id of the
  waiting saga.
- The orchestrator granted that id with System 7's node. The saga was live, so the orchestrator started nothing.
- System 7 adopted the crate as `Arriving`. The saga, whose destination is System 8, sent its promote to System 8,
  which held no copy. The galaxy released and retired its copy.
- At the end no shard holds the crate, System 7's copy waits as `Arriving`, and no saga is live: (kkk)'s loss with no
  lost grant.

**The track's decision under PH30: the end of such a hand-over moves into slice 1.** Each id must serve at most one
hand-over (§3.56's C1). A refusal leaves an id that no batch used and that the thing can mint again, and the second
reading shows the loss. So R2 and C-6c are red cells of the cure itself, and their cure belongs to slice 1. The limit
on the two ledgers stays slice 2.

**The rules of the end** (the track's decisions under PH30; written before any code):
- **E-1, AN EMIT THAT REFUSES ITS THING.** When the emit's check refuses a thing (a stale exit, a stale entry or a
  missing placement), the batch still ships, with no item, and the thing takes the batch's id as its stay. The source
  keeps the thing, as today.
- **E-2, A GRANT THAT THE SOURCE DOES NOT TAKE.** Each grant that the source gets gives one batch:
  - The thing is in the hand-over of the grant's batch (`Crossing`, `Held{Some}` or `Departing` with that id): the
    source does nothing, because that batch exists or comes (a grant sent again).
  - A settled thing whose stay gives the grant's id: the thing flips, as today.
  - Any other case (another stay's grant, a thing at rest, a thing that this shard does not hold, a thing in another
    batch's hand-over): a batch with no item ships at once. A thing at rest whose stay gives the grant's id takes that
    id as its stay.
- **E-3, THE DESTINATION ACKNOWLEDGES A BATCH WITH NO THING AGAIN.** When the destination applies a batch for the
  first time and adopts no item from it (the batch had none, or the destination refused each item), it keeps the
  batch's id until the batch's promote, its discard or the realm's self-fence. It acknowledges the kept batch at each
  tick, as it does a batch whose things wait as `Arriving`. A batch that the journal holds already gets one
  acknowledgement, as today.
- THE STAY'S MEANING, WIDENED: the stay is the id of the last hand-over that ended with this copy holding the thing
  (the hand-over that brought it, or one that moved nothing). The field's documentation says so; its bytes do not
  change.
- **★ CORRECTED before any code: E-2 NARROWED** (the track's decision under PH30). E-2 as written above ships a batch
  with no item for each grant that the source does not take, toward the grant's node. A grant sent again can name
  another node than its saga's own, because the orchestrator resolves the destination again at each request ((kkk)).
  That node keeps the batch's id by E-3, but the saga's promote and discard go to the saga's own node, so the keeper
  acknowledges the id at each tick without end. So E-2 as built has ONE new arm:
  - a thing AT REST whose stay gives the grant's id takes that id as its stay and stays at rest; its batch with no
    item ships at this tick's emit (the shard counts `transient_grant_at_rest`);
  - each other arm keeps today's behaviour: a settled moving copy whose stay gives the id flips; another stay's grant
    is counted (`transient_grant_other_stay`); a grant to a copy in a hand-over or to a thing that this shard does not
    hold is a counted no-op (`transient_grant_noop`).

  Why the other arms can wait for slice 2 (read in the code, NOT RUN): the id is a function of the thing, the realm, its
  fence and the stay, so two requests of one stay at one fence give one id. The stay moves only at an adopt, at E-1 and
  at the at-rest arm, each time on the id of that stay. So a grant that a copy does not take names a hand-over that
  already ended its stay, unless a grant was lost or the realm's fence changed (D-PHYS-1 (ooo)). Its saga waits only
  when a late request started that saga again after its end ((lll)). The end of those arms moves to slice 2 with
  (lll)'s end, after the (kkk) re-grant echo (the orchestrator grants a live saga's id with the saga's own node, realm
  and fence). The risk that stays, registered with (kkk): when a first grant is lost and a grant sent
  again names another node, E-1's or the at-rest arm's batch with no item reaches that node, which keeps the id for
  ever (today a real batch is lost there instead). The echo cures it.

**Why the rules hold** (read in the code; the runs come after the build):
- A batch with no item takes the ordinary steps. The destination journals it and acknowledges it. The release finds no
  copy in that batch, the promote finds no `Arriving` copy, the source's retire finds nothing, and the saga ends
  (`Done`). No step at a shard changes a thing.
- No real batch can follow a batch with no item under the same id. The copy whose stay gave the id moves its stay (E-1,
  E-2), and a stay only moves forward. Each other case names an id that no copy in this shard can mint.
- A grant sent again for a live hand-over reaches the source before that hand-over ends. The lanes are ordered: the
  source's acknowledgements of the hand-over follow its request, and the orchestrator's retire command follows its
  grant. So the grant finds the copy in the batch's hand-over, and E-2 does nothing.

**No new message, arm or field (SL6):** a batch with no item is the existing `TransientBatch` with `items: []`; the
acknowledgement is the existing `BatchAdopted`, and the steps are the existing steps. No new data crosses. The report
states this to the owner.

**The costs** (PH35):
- A tick: no new path for each thing. The emit's walk over the moving map is today's. E-2's queue empties at the next
  emit. E-3 adds the kept batches to the acknowledgement walk, at most one for each saga toward this shard.
- Memory: one entry for each refused grant until the next emit (one tick); one kept id for each batch with no thing
  until its promote (a few ticks).
- Messages: a hand-over that moves no thing takes the messages of a hand-over, and one more acknowledgement each tick
  until its promote.
- A crash:
  - The source: its queue goes with its RAM, and the saga of a dead source ends by today's discard. A shipped batch
    with no item is retained and replayed at the source's boot; the destination's journal holds it, so the destination
    acknowledges once.
  - The destination: its kept ids and its journal go with its RAM. The orchestrator's abandon finds no copy in that
    batch at the source (the kept thing is `Held{None}`), so nothing is lost.
  - The orchestrator: a kill in AwaitAdopt after a batch with no thing ends after the restart, because the destination
    acknowledges the kept batch at each tick (G-END-KILL).

**What the end does not cover** (registered as D-PHYS-1 (ooo); read in the code, NOT RUN). A saga waits while its
source lives when:
- a grant never reaches the source (an orchestrator crash after the saga's commit and before the grant leaves), and
  the thing stops asking;
- a grant reaches a shard with no lease for its realm (it ships nothing without a fence);
- the one acknowledgement of a batch that the destination's journal holds is lost (the orchestrator's kill before it
  reads it).

- ★ ADDED with E-2's correction: a grant that the source does not take outside the at-rest arm (another stay's grant,
  a grant to a copy in another hand-over, a grant for a thing that this shard does not hold). Its saga waits as today
  when such a grant names a hand-over that never shipped; slice 2.

Their end needs the source to answer the re-solicit. The re-solicit names only the saga's id and the fence
(`TransientHandoff`). It names no thing and no destination, and the source cannot find a thing from an id without a walk
over its things (SL9). So that end needs a new field: an SL6 question, asked in the report. ★ ANSWERED BY PH47: SL6 YES
for a new arm of the re-solicit that carries the thing's key and the hand-over's own destination (wire minor 52, the
floor 49), on four conditions (robust, scalable, lawful, and generic for everything that can cross); built in slice 2
(§3.59). Also registered: a thing that comes to rest between its request and its grant stays where it rests until it
wakes (E-2 takes its id). The pass-through that the entry check refuses is registered already (the arrival flush guard's
guarantee, in DEFERRED's S5 notes): a durable crossing's refusal aborts its saga, and now a loose thing's refusal ends
its saga too.

**The gates** (written before the code; each red run on today's tree comes first; no tolerance: each reads a count, an
id or a holder):
- **G-END-EMIT** (vd-sim, unit, on both shard kinds): a source holds a crate in `Crossing` toward a realm whose region
  does not hold the crate's point. PREDICTED on today's tree: FAILED (no batch ships, and the stay stays the genesis
  value). After E-1: one batch ships with the grant's id, node, realm and fence and no item; the crate is `Held{None}`
  with that id as its stay; `flush_stale_entry` reads 1; both kinds read the same.
- **G-END-GRANT** (vd-sim, unit, on both kinds): (i) another stay's grant to a settled crate; (ii) the grant of a
  resting crate's own stay; (iii) a grant for a crate that this shard does not hold; (iv) a grant sent again while the
  crate is `Crossing`, `Held{Some}` and `Departing` in that grant's batch. PREDICTED on today's tree: (i)–(iii) FAILED
  (no batch ships), (iv) PASS. After E-2: (i)–(iii) each ship one batch with no item, and the crate does not change
  except (ii)'s stay, which becomes the grant's id; (iv) ships only the one real batch.
  ★ CORRECTED before any code (with E-2): (i) and (iii) keep today's counted no-op, so they PASS on today's tree and
  after it. PREDICTED on today's tree: (ii) FAILED (no batch ships, and the stay does not move), (i), (iii) and (iv)
  PASS. After E-2: (ii) ships one batch with no item and its stay becomes the grant's id; (i) and (iii) ship nothing;
  (iv) ships only its one real batch. The crates are stamped at the rig's tick, so no step of the law and no rest
  clock runs during the gate.
- **G-END-ACK** (vd-sim, unit, on both kinds): a destination applies a batch with no item. PREDICTED on today's tree:
  FAILED (one acknowledgement, and none after). After E-3: one acknowledgement at the adopt and one at each tick until
  the batch's promote, and none after; the same until a discard; a batch whose one item the destination refuses is
  kept alike; a second delivery of the batch gives one acknowledgement and keeps nothing more.
- **G-END-KILL** (vd-tests, with the orchestrator's retained store, as `p3_orch_kill`): a crate in `Crossing` whose
  point the emit refuses, so its batch ships with no item; the orchestrator is killed (`kill`: the fabric drops each
  message toward it) before the destination's acknowledgement reaches it, and then it is rebuilt from its store.
  PREDICTED on today's tree: FAILED (no batch ships, and the saga waits). After E-1–E-3: the saga ends after the
  rebuild, the source holds the crate alone, and no saga is live. A control (E-3 cut in a scratch run, then put
  back): FAILED.
- **The cells again:** R1, R2, C-6c and M10 PASS, with one holder at each tick and no live saga at each leg's end. The
  older gates run again: the matrix (M4 (f) as registered), `p3_transient`, `p3_orch_kill`, `crossing_e2e` and the
  unit tests of vd-wire, vd-node, vd-sim and vd-harness.

**Example.** A projectile from a ship's gun passes through a small hull's realm in one tick and leaves on the far side.
The star system's swept test sees the line cross the hull's realm and asks to hand the projectile to it. At the emit
the hull's realm does not hold the projectile's point, so the star system keeps the projectile and ships an empty
batch. The hand-over ends with no thing moved, the projectile takes that hand-over's id as its stay, and its next
crossing has its own id.

**★ ADDED after the build: the end as built** (slice 1; committed and pushed on PH47's word):
- vd-sim, `stub::transient`: the book of loose things gains a third part, `EmptyBatches`. It holds the batches with no
  item that wait for this tick's emit (the at-rest arm of E-2) and the ids that this shard applied with no adopted item
  (E-3). The emit starts its batches from the waiting ones. A refused thing keeps its group, so its batch ships with no
  item (E-1). The adopt keeps an id when it adopts no item. The acknowledgement walk adds the kept ids. The promote and
  the discard of an id end it, and the realm's self-fence clears the part. `StillThings::get_mut` lets the grant
  handler move a resting thing's stay.
- Three new counters: `transient_grant_at_rest`, `transient_batches_with_no_thing` (also counted in
  `transients_emitted`) and `transient_batches_kept`.
- vd-tests: `run_orch_kill_empty_batch` (G-END-KILL's rig) and `transient_grants_on_orchestrator` (the cells' reports
  read the orchestrator's grants and its requests with no destination head beside each shard's grant arms).
- One older test CORRECTED and renamed: vd-sim's `a_transient_whose_flush_refuses_returns_to_held_and_ships_nothing`
  is now `a_transient_whose_flush_refuses_stays_held_and_its_batch_ships_with_no_item`. Under E-1 the refused crate
  stays `Held{None}`, its batch ships with no item, and the crate takes the batch's id as its stay.
- One new unit test of the part's counts and its clear at the self-fence:
  `the_hand_overs_that_move_no_thing_are_counted_and_cleared_by_the_self_fence`.

**★ ADDED: the runs of the end** (in the order written; no tolerance: each check reads a count, an id or a holder):
1. The red runs on the tree before E-1–E-3, each FAILED as predicted:
   - G-END-EMIT: no batch ships; the crate is `Held{None}` with the genesis stay; `flush_stale_entry` reads 1 and
     `transients_emitted` 0.
   - G-END-GRANT: (ii) FAILED (no batch ships, and the resting crate's stay stays `0x51`); (i), (iii) and (iv) PASS.
   - G-END-ACK: one acknowledgement at the adopt and none after it, for the batch with no item and for the batch whose
     one item the destination refuses.
   - G-END-KILL: one saga is live after the 200 ticks of re-drive (predicted 0). ★ ADDED before the build: the gate
     first reads the source's `flush_stale_exit` 1, so the refusal happens in the run (it read 1).
2. After the build the four gates PASS, and each unit gate reads the same on `system_kind()` and `planet_kind()`
   (G-IDENTICAL). G-END-ACK reads two acknowledgements at the adopt's tick (the adopt's own and the walk's), one at the
   next tick, the promote's `DropApplied`, and then none; a late copy gets one; the batch whose one item is refused
   reads two, then one, then none after its discard.
3. The control (E-3 cut in a scratch run, then put back and checked): G-END-KILL FAILED with one saga live.
4. vd-sim's unit tests: 814 PASS, 9 ignored and 1 FAILED as predicted, the older test above. After its correction the
   module of loose things reads 28 PASS, with the new count test, and the whole of vd-sim's unit tests again reads
   816 PASS and 9 ignored.
5. The cells (§3.57's rig): R1 PASS (3 legs, 43 ticks, one holder at each tick, no live saga at each leg's end); R2 PASS
   (4 legs, 57 ticks, the same); C-6c PASS. In R2 the end acts once: at leg 3 the galaxy ships one batch with no thing
   (E-1), and System 8 keeps its id until the promote (E-3). The reports account for each request: R1's 5 requests
   give 3 grants and 2 requests with no destination head, R2's 7 give 5 and 2. A print in the orchestrator, RUN once
   and then removed, read their realms: System 7 → Planet 7 and System 8 → Planet 8. A leg's scripted jump from a
   system's centre to the gap passes through that system's planet, and no shard runs the planet in this rig. So the
   orchestrator counts the request and sends nothing, and the system's next request names the galaxy.
6. The older gates: the matrix 14 PASS (M10 among them) and M4 (f) FAILED as registered; `crossing_e2e` 7,
   `p3_orch_kill` 6 (G-END-KILL among them), `p3_transient` 13 and the round-trip file 3 PASS; `frame_conversion_e2e`
   16 PASS and its 2 registered reds (D-PHYS-1 (o)), its slow chord-error test skipped; vd-wire 110 and
   `intershard_closed` 7, vd-node 216 and `spike0a_virtual` 5, vd-harness 98 PASS.
7. The checks: `cargo fmt` clean; clippy with `-D warnings` clean on vd-wire, vd-node, vd-sim, vd-harness and vd-tests
   (`--no-deps`); `cargo check --workspace --all-targets --keep-going` compiles each target except the terrain track's
   `forest_bench` example, as before.

**★ ADDED: found while reading, older than PH46** (read in the code, NOT MEASURED; registered as D-PHYS-1 (ppp)): each
step of a hand-over walks the whole moving map to find the batch's things (the source's release and retire, the
destination's promote, discard and abandon). So one hand-over costs about three walks of the shard's moving things. Its
cure, an index from a batch's id to its things, belongs to slice 2's load design.

### 3.59 PH46/PH47: slice 2, the limit and the ends: the design and the gates before the code (2026-12-16; rulings PH46 and PH47; the track's decisions under PH30; NOT A RULING)

Not a ruling. PH46 orders the limit on the two ledgers, its design and gates before its code. PH47 gives the SL6
word for the re-solicit's new arm (the thing's key and the hand-over's own destination; wire minor 52, the floor 49)
on four conditions: robust, scalable, lawful and generic. B74: targeted runs only. Each item below is read in the
code and NOT RUN, unless it says RUN.

**1. The delivery model (it decides how long a row must live).**
1. The test fabric (`vd_harness::fabric`) delivers a message at least once. It sends the message again until the
   receiver survives the step that drained it. It can make a second copy, delay a copy, and hold a copy behind a
   partition until the link heals.
2. The real mesh (`vd_io_prod::mesh`, `classify_reliable`) keeps one ledger in RAM for each sender and class. Inside
   one life of the receiver, it drops a second copy of a frame. A `Retained` frame stays in the sender's durable
   outbox until the receiver's transport ack, and the sender sends it again at its next boot (`replay_outbox`). The
   loose thing's batch is a `Retained` frame (`emit_transient_batch`).
3. The epoch at the envelope's ingress is the cluster's fixed epoch (`OrchestratorConfig::epoch`). It does not move
   in a run, so it refuses no late copy in a run.
4. The batch's `source_tick` is the source's own tick count since its boot, so no other shard can compare it. An
   item's pose carries a universe instant, and a batch with no item carries none. The destination's book reads an old
   instant at its head, by design (`stub::conversion`: a retried hand-off is never refused for its age).
5. So a late copy of a step can come at any later time. Example: System 7 sends a crate's batch to the galaxy and
   crashes before the galaxy's transport ack reaches it. It boots one hour later, and its outbox sends the batch
   again. The galaxy gets the copy one hour after the hand-over ended. No life of a row, and no stamp that the wire
   carries today, can refuse that copy.
6. THE LEVER IS THE THING'S OWN STATE at the receiver (its fence, its stay, its tier) and the orchestrator's set of
   live sagas. A row is only the first, cheap answer. A dropped row must change no result.

**2. The red runs on today's code (each prediction written before its run).** The tests assert the cure's result,
so each one fails on today's code. A failure as predicted is an older defect, not a defect of slice 1.
- G-LATE-1 (vd-sim, `stub::tests::late`): a loose thing's batch comes again to a destination that has no row for it
  (a journal that a restart emptied, or a row that a limit dropped). The thing rests there, promoted by that batch.
  Predicted: the copy puts an `Arriving` copy in place of the held one, so the thing leaves the counted set (a lost
  thing), and the shard acknowledges the batch at each tick from then on.
- G-LATE-2 (vd-sim): a player's crossing (step 8) comes again with no row, after the promote, and the dot has moved
  since. Predicted: the dot jumps back to the crossing's pose (a seam).
- G-LATE-3 (vd-sim): a Promote (step 10) comes again with no row for step 10 and the row of step 8 kept, from
  another node. Predicted: the shard PANICS (`promote_apply`'s `.expect`).
- G-LATE-4 (vd-sim): a Demote (step 9, which has no row) comes again after the player came back to this shard at a
  newer fence. Predicted: the shard PANICS (`self_fence_foreign_entity`'s `.expect`).
- G-LATE-5 (vd-node): the orchestrator gets a `BatchAdopted` for an id that has no live saga. Predicted: it drops the
  acknowledgement and sends nothing, so an `Arriving` copy that a late batch made for a thing that left acknowledges
  at each tick for ever.
- G-LATE-6 (vd-node): the orchestrator handles a loose thing's request. Predicted: the grant leaves at the end of
  that tick, but the saga's store record comes one tick later (`process_starts` runs before the inbox, so the
  new saga waits for the next tick). So an orchestrator crash in that tick leaves a grant with no saga, against the
  orchestrator's own law (persist-before-effect, `commit_barrier`).
- G-COUNT (vd-tests, the census): a crate goes out of System 7 into the galaxy and back, N and then 2N times, by the
  real path. Then nothing moves for W ticks. The gate reads the exact size of each kept set and the messages and
  store writes in one tick at rest. Predicted: the journals hold 6 rows a round trip (3 at each end: steps 11 and 12
  at the destination, 13 at the source), so 6N and then 12N; the orchestrator holds 2N and then 4N go-tokens, with as
  many store records; no kept id, no `Arriving` copy, no pending crossing; at rest no hand-over counter moves (a
  request, a grant, a batch, an acknowledgement again) and the store's saga and token records do not change. The
  gate asks for no row and no token of an ended hand-over at rest, so it FAILS on the rows and the tokens.

**2a. The runs of 2a (RUN, 2026-12-16; each FAILED as predicted; the tests stay red until their cure is built).**
- G-LATE-1 (vd-sim): the late batch put an `Arriving` copy in place of the held crate. (Tier, stay, adopts,
  `Arriving` copies) read (`Arriving`, the batch, 2, 1) against (`Held`, the batch, 1, 0). So the crate left the
  counted set, its adopt counted twice, and its copy acknowledges the batch at each tick. ★ ADDED after the first
  run (★ CORRECTED: this line first said "before the run"): the test then gives the batch's discard (D2's end) and
  asks that the crate stays held, with no kept id and no loss counted. The re-run FAILED at the same first assert,
  so the added asserts are NOT RUN.
- G-LATE-2 (vd-sim): `crossings_applied` read 2 against 1. The late crossing moved the owned player back to the
  crossing's pose.
- G-LATE-3 (vd-sim): the shard PANICKED at `saga_arms.rs:322` (`promote_apply`'s `.expect`).
- G-LATE-4 (vd-sim): the shard PANICKED at `saga_arms.rs:89` (`self_fence_foreign_entity`'s `.expect`). This needs
  no dropped row: the Demote keeps none. So on today's code, a copy of a Demote that comes after the player came
  back at a newer fence stops the shard. The fabric can deliver a delayed copy after a newer step
  (`max_extra_delay_ticks`); the order on one lane of the real mesh is read in the code, NOT RUN.
- G-LATE-5 (vd-node): the orchestrator sent nothing, against the discard to the destination.
- G-LATE-6 (vd-node): in the tick that sent the grant, (grants, saga record, token record, live sagas) read
  (1, no, no, 0) against (1, yes, yes, 1). ★ ADDED after the first run: an assert of the store's census
  (`hand_over_records`: one saga record and one token record). The re-run FAILED at the same first assert, so the
  added assert is NOT RUN.
- G-COUNT (vd-tests, `three_shard_round_trip_e2e`, one crate, every leg PASS): after 2 round trips and a rest of
  300 ticks, the rows read 6 at System 7, 6 at the galaxy and 0 at System 8, with 4 go-tokens and 4 token
  records. After 4 round trips, 12, 12 and 0, with 8 tokens and 8 records. Every other set was empty (no kept id,
  no `Arriving` or `Departing` copy, no pending crossing, no live saga, no saga record). Across 50 ticks at rest no
  hand-over counter moved and the records did not change. So the rows and the tokens grow with each hand-over and
  never shrink, as predicted.
- The census's readers: `AppliedSteps::len`, `PendingCrossings::len`, `vd_node::saga_runtime::hand_over_records`,
  and vd-tests' `p3_galaxy_cluster_durable_orch`, `hand_over_census` and `hand_over_counters`. Their unit test
  passes.
- ★ ADDED after a review of these runs: four more red runs. Each prediction was stated in the review and in the
  track's working notes before its run. Neither is in the repo, so this record (written after the runs) cannot
  prove that order; the tests assert the cure's result, as written before their runs.
  - G-LATE-6b (vd-node; D2a across a kill): the orchestrator stops in the tick that sends a crate's grant, and it is
    built again from its store; then the destination acknowledges the batch. Predicted: nothing is sent (the store
    holds no saga). RUN: FAILED as predicted. (The release to the source, a discard to the destination) read
    (no, no) against (yes, no).
  - G-LATE-7 (vd-sim; THE LATE DOUBLE): a crate rested in a shard (batch B1) and then left it in its next
    hand-over (B2). The shard's rows of B1 are gone (a restart, or the limit W). A late copy of B1's batch comes,
    then a late copy of B1's promote. Predicted: the shard holds the crate again, so two shards hold it. RUN:
    FAILED as predicted. (The shard holds the crate, the promotes) read (yes, 2) against (no, 1). The test runs one
    shard through direct calls of its handlers: the second holder (the realm that the crate went to) and the real
    mesh's path to both late copies are read in the code, NOT RUN. D1 to D3 do not
    cure it: the crate is unknown at that shard in this case and in a first hand-over, so no local state tells
    the two apart, and D2's discard comes one round trip after the late promote can act. Its cure is D10.
  - G-LATE-8 (vd-sim; the durable twin): a player's crossing (step 8) comes to a shard that has no dot for the
    player (the player left, or never came). Predicted: the crossing waits in `PendingCrossings` for ever. RUN:
    FAILED as predicted. (The crossings that wait after the copy, and W ticks later) read (1, 1) against (1, 0),
    with W the proposed 256 ticks.
  - G-LATE-9 (vd-node; D2's condition at a dead source): the source dies after the destination adopted a crate,
    and the orchestrator promotes the destination's copy by itself. Predicted: the saga ends in the step that sends
    the promote. With D2, an acknowledgement that the destination sent before the promote came would then bring a
    discard, and the discard can overtake the promote and remove the crate's only copy. RUN: FAILED as predicted.
    (The promote sent, live sagas after it, a discard after the late acknowledgement) read (yes, 0, no) against
    (yes, 1, no). The discard is absent today only because D2 is not built. Its last assert (no live saga after
    the destination's proof) is NOT RUN. ★ ADDED after the first run: a pin of the release's bytes after the first
    acknowledgement (the bytes that G-LATE-6b expects). RUN: PASS today, and the test FAILED at the same later
    assert.

**3. The design (the track's decisions under PH30).**
- D1. THE STATE GUARDS. Each handler gives the same result with its row and without it:
  - the loose adopt (step 11) never puts a copy in place of a counted copy (moving or at rest), and never in place
    of an `Arriving` copy of another hand-over. It replaces only a `Departing` copy (the thing came back before its
    old source retired it). A refused item is counted, and the batch is still acknowledged;
  - ★ CORRECTED before any build (the stay, slice 1): the loose adopt also refuses an item where the shard holds a
    copy whose stay is this batch, in any tier (this batch began that stay here already). So a late copy of the
    batch of the current stay never takes the place of a `Departing` copy. THE LIMIT (read in the code, NOT RUN):
    a late copy of the batch of an OLDER stay that comes while the thing leaves this shard in a newer hand-over
    takes the `Departing` copy's place for one round trip. No thing is lost or doubled. But D2's discard counts
    one loss that is not a loss, and an abandon of the newer hand-over then counts none. The batch carries no
    word that tells the two apart, and a new word is new data (registered, not asked);
  - the player's crossing (step 8) never moves a dot that this shard already owns at the crossing's fence or a newer
    one: it acknowledges only;
  - the Promote (step 10) at a dot that this shard already owns acknowledges only (no flip and no panic);
  - the Demote (step 9) at a dot that this shard owns at a fence newer than the Demote's acknowledges only (no
    panic);
  - the hull's envelope and the re-home (step 16) at a child or a dot that this realm holds at the step's fence or a
    newer one acknowledge only;
  - the release (13), the batch's promote (12), the discard (17) and the abandon (15) act only on the things of
    their own batch (true today). With one id for each hand-over (slice 1), a late copy finds none.
- D2. THE END OF A COPY OF AN ENDED HAND-OVER (no new message, arm or field): the orchestrator answers a
  `BatchAdopted` for an id with no live saga with the existing `TransientDiscard` to the node that sent it. That node
  removes the batch's `Arriving` copies and ends its kept id. So a copy that a late batch made lives one round trip.
  Example: the crate left the galaxy for System 8, and a late batch from System 7 makes an `Arriving` crate in the
  galaxy; its first acknowledgement brings the discard, and the galaxy removes it. A restarted orchestrator reads
  its live sagas from its store at boot. The limit of D2: the discard counts the removed copy on today's discard
  counters (a hand-over loss in the stats), though no thing is lost; a count of its own needs the destination to
  know that the hand-over ended, which is new data (registered, not asked). ★ ADDED: D2 changes one older test,
  vd-node's `a_transient_handoff_ack_with_no_go_token_is_a_loud_noop` (its destination now gets the discard); it is
  ★ CORRECTED at the build. The tombstoned saga's test that calls `deliver` directly keeps its result, because D2
  acts in the orchestrator's inbox, before `deliver`. ★ ADDED after a review (read in the code, NOT RUN): the
  shard's dispatch (`stub::realm_head`) and the wire's classification read only a `TransientHandoff`'s id and step,
  never its fence, so D2's discard at `Fence::GENESIS` passes the shard's ingress. The build moves G-LATE-1's
  discard part to the stub rig's inbox, so the real ingress runs it.
- D2a. D2's CONDITION, PERSIST-BEFORE-EFFECT FOR THE GRANT: "no live saga" must mean "the hand-over ended". So the
  orchestrator stores a loose thing's saga in the tick that sends its grant: the request's handler starts the saga
  at once, and the commit barrier stores it before the outbox sends the grant (G-LATE-6). A durable start keeps its
  tick. Without D2a, D2 plus an orchestrator crash in that tick could lose a thing: the discard marks the batch as
  applied at the destination, and a saga that a late request starts again then promotes no copy there.
- D2b. ★ ADDED after a review (G-LATE-9): D2's CONDITION AT A DEAD SOURCE. A saga never ends while its promote can
  still act at the destination. The orchestrator's own promote at a dead source (`SourceUnreachable` after the
  adopt) keeps the saga live until the destination's proof (`DropApplied` of step 12), and each timeout sends the
  promote again. A dead destination then ends it as today (`DestUnreachable`). So D2's discard comes only after the
  promote acted, and it removes no copy (a promoted copy is held, and the discard removes only `Arriving` copies).
  Example: System 7 dies after the galaxy adopted its crate. The orchestrator promotes the galaxy's copy and waits
  for the galaxy's proof. A late acknowledgement from the galaxy meets the live saga, so it brings no discard. An
  abandon stays as today: the source drops its copy as a counted loss, because the orchestrator holds the
  destination dead (the crash's own loss, PH35). If that destination lives on, the late promote or D2's discard,
  whichever comes first, decides whether its copy stays; neither makes a double. No new data. The waiting saga
  answers its deadline with a timeout (the promote again), never a second dead-source event, so the resolution
  counts once. D2b changes two older tests, each ★ CORRECTED at the build: vd-sim's
  `batch_handoff_resolves_terminally_on_a_dead_participant` (its dead-source part ends in one step today) and
  vd-node's `scan_deadlines_resolves_a_batch_handoff_with_a_dead_participant` (no live saga after the resolution
  today). vd-tests' `p3_transient_source_kill_self_promotes_the_dest_zero_loss` keeps its end state and its one
  resolution (predicted; checked at the build).
- D3. THE ROW'S LIFE. Each shard drops all rows of one hand-over together, W ticks of its own clock after the last
  step of that hand-over at this shard. One queue in the order of the ticks, so no pass walks the rows. W is one
  value in the transfer tuning (proposed 256 ticks, about 5 s at 50 Hz). With D1 and D2, W decides no result; it
  decides only how often a late copy reaches D1 and D2. ★ CORRECTED after a review (G-LATE-7): W decides one result.
  Past W, or after a restart of the destination, a late batch and a late promote of one old hand-over make a second
  holder, and D1 and D2 do not stop it (its cure is D10). ★ ADDED: the queue holds the discard's rows too (step 17,
  and the poison of step 11). Each crossing that waits for its dot (`PendingCrossings`, G-LATE-8) leaves W ticks
  after it came, counted. A real crossing that still waits comes again from its saga: each timeout of `Promoting`
  emits the crossing again (`saga::step`; read in the code, NOT RUN).
- D4. THE GO-TOKENS. The orchestrator removes a batch's token and its store record at the saga's end, at each end
  (★ AMENDS D-7d's "NOT on the crash-path Done" by name: no production code reads a token, and the counts at rest read
  the write counter). The oracle's ground truth moves into the harness: after each step the topology adds each token
  that it sees to its own set, which equals today's set that never shrinks (a batch's end needs two round trips, so
  no token lives less than one step). The gates that read `batch_goes` at rest are ★ CORRECTED, each with its
  prediction before the build: p3_transient's G-TIER gates (one token, three tokens: zero at rest, the write counter
  1 and 3), vd-harness's topology test of a non-empty ledger, vd-node's saga_runtime tests that read
  `batch_goes()`, and the oracle's `NoGoToken`.
- D5. THE RE-SOLICIT'S NEW ARM (PH47; wire minor 52, the floor 49). It carries the saga's id, the thing's key, and
  the hand-over's own destination as the grant names it (the node, the realm and the realm's fence). A live source
  that does not hold that thing in that hand-over answers with the hand-over's batch with no item to that
  destination (E-1's form, on the existing `TransientBatch` arm), so the saga ends by its normal steps. A source
  that holds the thing in that hand-over ships its batch again (the existing emit). This ends (ooo)'s waits and the
  sagas that a late request starts again ((lll)).
- D6. (kkk) THE RE-GRANT ECHO: the orchestrator grants a live saga's id with the saga's own node, realm and fence
  (no new field).
- D7. (lll) E-2's WIDE FORM: a grant for another stay, or for a thing that this shard does not hold, is answered
  with that hand-over's batch with no item to the grant's destination (with D6, the saga's own), so the saga ends.
- D8. (ppp), which is D-7c's older SCALE-1 with the same cure: each shard keeps an index from a batch's id to its
  things, at the emit and the adopt. The release, the retire, the promote, the discard and the abandon read the
  index, never the whole map.
- D9. THE WAITS OF A PLAYER'S OR A HULL'S HAND-OVER ARE NOT IN SLICE 2 (★ CORRECTS the track's reading after PH47).
  The re-solicit goes to the source. A durable hand-over waits after its commit at the destination or the gateway
  (leads from a reading by an agent, NOT VERIFIED: a destination with no lease for its realm; a crossing that the
  destination refused; a re-home target that refuses; a standing re-home saga). The source cannot end those waits,
  so the new arm does not fit them. Each one needs its own cure where it waits, a red test first, and its own SL6
  question if it needs new data. The gateway's waits stay with DEFERRED's items. The limit (D1–D4) acts on every
  crossing, durable and loose. The new arm acts on every loose thing, because the batch is the one step that no
  orchestrator command drives again (DEFERRED D-6, precondition 1).
- D10. ★ ADDED after a review: THE LATE DOUBLE'S CURE (G-LATE-7; the track's recommendation; an SL6 question;
  NOT BUILT; ★ CORRECTED after a second review, before the report: the id's source, a second adopt inside a live
  hand-over, and the form). Each adopt of a batch gets its own id, kept with its `Arriving` copy. The orchestrator
  promotes and discards only the copy of an id. So a late batch makes a copy with a new id, a late promote finds
  no copy of its id, and the next acknowledgement of the new copy brings its discard.
  - The id's source: unique across the destination's lives, or the double comes back after a restart (the trap
    that §3.57 corrected for the stay). The proposal: a boot count in the realm's own store
    (`stub::exterior::RealmStore`, through the store seam), read and raised once at each boot before the shard
    adopts anything, with a count of adopts in that life. A shard with no store has no such count; its source (an
    entropy draw through the seam, which no shard holds today) is an open point of the design. Gate G-ADOPT-ID: a
    restarted shard's adopt ids never repeat an id of its earlier lives.
  - A second adopt inside a live hand-over: the destination restarts after its adopt, the batch comes again, and
    the saga holds the first id. Today the promote turns the new copy into a held one, so the crate survives the
    restart. D10 keeps that: until the promote is proven, the saga takes the id of the newest acknowledgement; the
    promote's proof carries the id and says whether a copy of that id was promoted; a promote that finds no copy
    of its id proves nothing, and the next acknowledgement brings a promote with the new id. A red test first
    (G-LATE-10: the destination restarts inside a live hand-over; the crate must stay at the destination, held
    once).
  - The form: the id rides four messages (the acknowledgement, the promote, the promote's proof, the discard), 8
    bytes each and one byte of the proof's outcome. Two choices: new arms for these four (recommended: no shared
    shape changes), or a field on the shared shapes (`TransientHandoff` carries six commands, `DropApplied`
    carries every step's proof). One wire minor after D5's.
  - Without D10 the owner's choice is between (b) no limit on the destination's rows of steps 11 and 12 (2 rows a
    hand-over for ever: about 106 bytes, PH46's 53 bytes a row; about 380 MB an hour over the shards at 1 000
    hand-overs a second, against PH46's limit and PH47's scalable condition), and (c) the limit with the double
    past W accepted as a registered limit. The choices with no new data fail (read in the code): the adopt has no
    fence gate (it is lease-free by design); a gate on the realm's fence or on the item's instant refuses a first
    batch after a restart of the destination or a long delay, and the batch then ships again with the same fence
    (a wait with no end), or with a fresh instant (D5), which leaves the double after a quick restart.

**4. The gates after the build (predicted to PASS).**
- G-LATE-1 to G-LATE-6. ★ ADDED after a review: G-LATE-6b, G-LATE-8 and G-LATE-9; G-LATE-7 only with D10.
- G-COUNT on a loose thing, a player and a hull, each on two shard kinds (HR4): at rest, no row older than W, no
  token and no token record of an ended batch, no kept id, no `Arriving` copy, no pending crossing; no `Saga` message
  and no store write in a tick at rest.
- G-RETIRED: the fabric holds a copy of each step of a finished hand-over. The test drops the rows, releases the
  copies, and builds the orchestrator again from its store. No thing moves, doubles or vanishes, and each copy ends
  within one round trip. ★ CORRECTED after a review: it is G-LATE-7 at full scale, so it is predicted to PASS only
  with D10.
- G-RESOLICIT ((ooo)), G-ECHO ((kkk)), G-STALE-GRANT ((lll)).
- G-INDEX: a hand-over's step reads only its batch's things (a count of reads).
- G-BURST: 10 000 things at rest and 100 hand-overs at once; the cost of a step and the size of each kept set.
- G-KIND-FENCE over each new module; the crossing matrix and the older gates again.

**5. The order.** 2a the red runs (G-LATE, G-COUNT); 2b D1, D2a, D2 and D3 (the journal's limit); 2c D4 (the
go-tokens); 2d D6, D7 and D5 (the ends, minor 52); 2e D8 and G-BURST; then the matrix and the older gates.
★ ADDED after a review: D2b goes into 2b before D2; D10 goes into 2d after the owner's word. ★ CORRECTED after a
second review: D3 waits for the owner's answer on D10, because today no row leaves, so inside one life the rows
refuse a late batch; D3 opens that window on the fabric. So 2b builds D1, D2a, D2b and D2 now (no new data), and G-COUNT
stays red on the rows until D3.

**6. SL6.** D1–D4 and D6–D8 add no data. D5 is PH47's arm, with the fields above. The durable waits (D9) come later,
each with its own question if it needs one. ★ ADDED after a review: D2b adds no data; D10 asks for new data (one id
on four messages, one wire minor), the owner's word first (★ CORRECTED: "three messages" before the second review).

**7. What a crash loses, and the cost (PH35).** No crash loses more than today. A shard that restarts loses its
journal (RAM, as today), so D1 and D2 answer a late copy there too. An orchestrator that restarts reads its live
sagas and their tokens from its store; an ended batch's token is gone, and nothing reads it. The cost is no new pass
over things a tick: one queue entry a journaled step, one discard a late copy, and one index entry a thing in a
hand-over. ★ ADDED after a review: D2b keeps a saga live one round trip longer at a dead source (no pass). D10 adds
8 bytes to an `Arriving` copy and to four messages of a hand-over (the acknowledgement, the promote, its proof, the
discard), one byte of the proof's outcome, and one store write at each boot of a shard; no pass.

### 3.60 PH48: slice 2's build: D10's design fixed, D2b's phase, the order, and the red runs before the code (2026-12-16; ruling PH48; the track's decisions under PH30; NOT A RULING)

Not a ruling. PH48 chooses (a), the limit on the rows (D3) with the adopt's own id (D10), and gives the SL6 word for
D10's data. Its condition: durable and scalable (the track's reading of it is PH48 item 3). B74: targeted runs only.
Each item below is read in the code and NOT RUN, unless it says RUN. Each name of a new type or arm is the track's
proposal and can change at the build; a change is marked there.

**1. The order (the track's decision under PH30).** ★ CORRECTED after a review, before any code: D2 moves to 2c
(its discard is the new arm of one copy, so its gates turn green once), and the minor numbers do not swap.
1. 2b: D1, D2a and D2b (no new data). Its gates: G-LATE-1's first part, G-LATE-2, G-LATE-3, G-LATE-4, G-LATE-6,
   G-LATE-6b and G-LATE-9.
2. 2c: D10's promote exit closed first (item 2a, with its red gates); then D5's arm (wire minor 52, PH47) and
   D10's four arms (wire minor 53, PH48), D2, D10, and the parts of D5 and D8 that D10's ends need. Its gates:
   G-LATE-1's discard part, G-LATE-5, G-LATE-7, G-LATE-10, G-LATE-11, G-WRONG-NODE, G-ADOPT-ID and item 2a's.
3. 2d: D3 (the rows' life). Its gates: G-LATE-8 and G-COUNT's rows.
4. 2e: D4 (the go-tokens). Its gate: G-COUNT's tokens.
5. 2f: the rest of D5, with D6 and D7 (the ends). Their gates: G-RESOLICIT, G-ECHO and G-STALE-GRANT.
6. 2g: the rest of D8, and G-BURST; then the crossing matrix and the older gates (targeted).
7. THE MINOR NUMBERS (★ CORRECTED: this item first swapped them). D5's arm takes wire minor 52, as PH47 named it,
   and D10's four arms take 53, as PH48 named them. The ledger needs one entry for each minor in order
   (`every_ledger_minor_from_9_up_carries_an_owner_citation`), so D5's arm comes first in 2c, with its ledger
   entry. Both stay mesh-only, and the floor stays 49.

**2. D10, fixed.**
1. THE ID'S SOURCE. Each life of a shard draws one 64-bit number at its boot (the life's draw), before it adopts
   anything. An adopt id is the life's draw plus the count of that life's new ids (wrapping). For one batch, an id
   of a late promote equals the id of a copy of another life only when the two draws differ by the difference of
   the two counts: about one chance in 2^64 for each such pair.
   - Production: the shard program draws through the entropy seam (`vd_sim::io::Entropy` with
     `vd_io_prod::entropy::OsEntropy`, the operating system's own random source), as the weather epoch does. A boot
     that cannot draw stops with an error; no default number exists.
   - The harness and the tests: `register_stub_shard` takes the life's draw as an argument, so no caller can leave
     it out. A rig that builds a shard again gives it a new number.
   - Refused: a boot count in the realm's store (a shard with no store, every harness shard among them, has none);
     the universe tick (0 until the first clock sync: the trap that §3.57 corrected for the stay); the realm's lease
     fence (an adopt needs no lease, and the fence starts again after a revoke, D-PHYS-1 (jj)).
2. THE COPY. An `Arriving` copy keeps its adopt id beside its batch. A kept batch with no item (rule E-3) keeps its
   id too.
3. THE DESTINATION.
   - An application of a batch adopts each item that has no copy of this hand-over at the shard (D1). The new
     copies take the id of this batch's copies that wait here as `Arriving`, found by each item's key (no walk), so
     one batch has one id at one shard. With no such copy, they take a new id.
   - It acknowledges on the new arm: the batch, the step and the id. The re-drive acknowledges each distinct
     (batch, id) at each tick.
   - A promote (new arm) promotes only the `Arriving` copies of its (batch, id), and it ends a kept batch of its
     (batch, id). Its proof (new arm) names the id and says whether it promoted a copy or ended a kept batch.
   - A discard of one copy (new arm) removes only the `Arriving` copies of its (batch, id) and ends the kept batch
     of its (batch, id). It counts each removed copy as a late copy (a new counter), never as a loss, so D2's false
     loss count (§3.59 D2's limit) goes.
   - The old discard (`TransientDiscard`, no id) stays for the resolution before the adopt at a dead source. It
     removes every copy of its batch and counts the loss, as today.
   - An application that the rows call "applied" acknowledges the id of its items' `Arriving` copies, found by each
     item's key. With no such copy it sends nothing: the re-drive acknowledges each copy that waits.
4. THE ORCHESTRATOR.
   - The latch `LiveSaga::dest_adopted` (a flag) becomes the id of the newest acknowledgement from the saga's
     destination (`None`: no acknowledgement in this life of the orchestrator). It stays in RAM only, as the latch
     was: a restarted orchestrator learns it again from the destination's re-drive.
   - Until the promote's proof, an acknowledgement from the saga's destination node sets the id. An acknowledgement
     from another node brings the discard of that copy to that node (the promote goes only to the saga's
     destination, so a copy at another node can never be promoted).
   - The promote names the id. With no id (after a restart of the orchestrator), no promote is sent; the next
     timeout tries again after the next acknowledgement.
   - A proof moves the saga on only if it names the saga's id and says "promoted". Any other proof is counted and
     changes nothing; the saga's timeout sends the promote again with the newest id.
   - After the proof (`AwaitComplete`), an acknowledgement of another id brings the discard of that copy. With no
     live saga, D2 sends the discard of the acknowledged copy.
   - The FSM (`vd_sim::saga`) stays pure: it sees `BatchAdopted` and `DestDropApplied` as today. The runtime holds
     the id, puts it into the promote and the discard, and filters the proofs, as it holds the latch today.
5. THE FOUR NEW ARMS (wire minor 52, each appended; the floor 49): `TransferAck::CopyAdopted { transfer_id,
   step_id, adopt }`, `TransferAck::PromoteProof { transfer_id, step_id, adopt, promoted }`, and
   `InterShardFlow::TransientPromote` and `InterShardFlow::TransientDiscardCopy`, which carry one shape
   (`TransientCopy { transfer, step_id, fence, adopt }`). The old arms (`BatchAdopted`, the promote's
   `DropApplied`, `TransientDrop`) stay readable, and this build no longer sends them. A shard of an older build in
   the same cluster stalls a loose hand-over at its promote (registered with D-31's floor for mixed builds).
6. THE COST AND A CRASH (PH35). 8 bytes on an `Arriving` copy, on a kept batch, on the acknowledgement, the promote
   and the discard; 9 bytes on the proof; one draw at each boot of a shard; no pass; no store write (the id is in
   RAM at both ends). A restarted shard loses its copies (as today), and its new ids are new. A restarted
   orchestrator loses the ids and learns them again from the re-drive of its first acknowledgements (★ CORRECTED
   after a review: false after the promote, because no acknowledgement comes then; item 2a).

**2a. ★ ADDED after a review, before any code: D10 IS NOT CLOSED (its promote's exit).** Today each promote proves,
so `AwaitPromote` always ends. Item 2.4 lets only a proof of the saga's own id with "promoted" end it, and it
learns the id only from acknowledgements, which stop once the copy is promoted. So three cases wait for ever:
1. The orchestrator is built again after the destination promoted. The saga reads `AwaitPromote` with no id, and
   no acknowledgement comes.
2. The proof is lost, and the promote comes again. The copy is held, and the id lives only on an `Arriving` copy,
   so the answer is "no copy" each time, with the row of step 12 or without it.
3. The destination restarts while its copy waits, and the batch does not come again. The answer is "no copy" each
   time. (Today the saga ends, and the thing is lost with no count.)

The direction (the track's; fixed before 2c's code, each case with a red gate and its prediction first):
1. The outcome comes from the thing's state: a promoted thing keeps its adopt id beside its stay, found by D8's
   index (a batch's things by key) or by an item's key, never by a walk.
2. The id survives a restart of the orchestrator (in a store family of its own, so the older saga records still
   decode), or a rebuilt saga takes its destination's "promoted" proof.
3. "No copy" for the newest id, with no newer acknowledgement, brings D5's re-solicit. A source that holds the
   thing in that hand-over ships its batch again: the destination answers with the proof of a held copy, or
   adopts the batch again with a new id. A source that does not hold it ends the hand-over (D5's batch with no
   item). With the source dead, the saga ends with a counted loss.
4. The old arms (`BatchAdopted`, the promote's `DropApplied`, `TransientDrop`) are counted on receipt and do
   nothing, so no message passes the id's check.
5. The pre-scan latch and the inbox match route the new arms (today they end in `if let` and `_ => {}`, so a new
   arm compiles with no route), and they check the sender (G-WRONG-NODE).
6. The red gates: G-EXIT-1 (the orchestrator is built again after the promote), G-EXIT-2 (a lost proof) and
   G-EXIT-3 (the destination restarts before the promote, and the promote comes before the batch's second
   delivery).

**3. D2b, fixed.** A new phase, `PromoteAlone`, is appended to `BatchHandoffPhase` (so the saga's store record
reads the old phases unchanged). At a dead source after the adopt (`AwaitRelease` or `AwaitPromote`), the saga
promotes the destination by itself and waits in `PromoteAlone` for the proof. A timeout sends the promote again;
the dead-shard producer gives a timeout in this phase, never a second dead-source event, so the resolution counts
once. A dead destination ends it as today (the abandon). `AwaitComplete` at a dead source ends at once: its
promote is proven, and the dead source holds the only other copy.

**4. The red runs before the build (each prediction written before its run).** The tests of 2b exist (§3.59
item 2a). The tests of 2c need the new arms to compile, so 2c adds the arms and the id with today's rules first,
runs its tests red, and then builds the rules.
- G-LATE-10 (vd-sim; D10's second adopt): a destination adopts a crate's batch (id a1); it restarts and adopts the
  batch again (a2); the promote of a1 comes, then the promote of a2. ★ ADDED after a review: the restart builds the
  shard's World again with a new draw (no rig of the harness builds a shard again today: `crash` and `resurrect`
  keep the World), so the claim across lives at the harness level stays NOT RUN.
  Required: the promote of a1 promotes nothing and its proof says so; the promote of a2 promotes the copy, which
  is held once, and its proof says "promoted". Predicted with the arms and today's rules: the promote of a1
  promotes the a2 copy.
- G-LATE-11 (vd-node; the saga follows the newest id): the saga holds a1 and has sent its promote; the destination
  then acknowledges a2 and proves a1 with "no copy". Required: the saga stays in `AwaitPromote`, and its next
  promote names a2; the proof of a2 with "promoted" moves it to `AwaitComplete`. Predicted with the arms and
  today's rules: the proof of a1 moves the saga on.
- G-WRONG-NODE (vd-node): an acknowledgement from a node that is not the saga's destination. Required: the discard
  of that copy goes to that node, and the saga's phase and id do not change. Predicted on today's rules: the saga
  takes the acknowledgement and sends the release.
- G-ADOPT-ID (vd-sim): a shard built again with a new draw gives a new id to the same batch, and in one life each
  new id differs from the ids before it. A gate of a new property, so it has no red run.
- The older tests that send or read the old arms are ★ CORRECTED at the build to the new arms, each with its old
  meaning (a list at the build).

### 3.61 PH48: slice 2's build, part 2b: the state guard (D1), the loose saga's start (D2a) and the promote alone (D2b) (2026-12-16; ruling PH48; the track's decisions under PH30; NOT A RULING)

Not a ruling. The build of 2b in §3.60's order. No new data, no wire arm and no change to a store record. B74:
targeted runs only. Each result says RUN or NOT RUN. COMMITTED LOCALLY on PH49's word, pushed by PH50 (PH48 is not
a commit word).

**1. D1, the state guard, as built.**
1. ONE RULE (`vd_sim::authority::Authority::step_is_late`): an owned copy is late against a step at its own fence
   or an older one. A ghost or a frozen copy is late only against a step older than its own fence.
   ★ CORRECTED from §3.59 item 3 (each guard read "a newer fence"): a ghost or a frozen copy at the step's own
   fence is not late. Reason: when one shard holds both ends of a crossing, the Demote leaves a ghost at the new
   fence, and the Promote at that same fence must still flip it.
   Example: System 7 holds both ends of a player's crossing at fence 3. The Demote leaves a ghost at fence 3, and
   the Promote at fence 3 flips it to owned. A copy of that Promote after this meets an owned copy at fence 3, so
   it is late.
2. WHERE IT ACTS. Each late step changes nothing, is counted, and is acknowledged as before (no new row):
   - the player's envelope (`crossing_receive::apply_crossing`, `crossings_late`);
   - the Promote (`saga_arms::promote_apply`, the new outcome `Late`, `promotes_late`);
   - the Demote of a player (`self_fence_foreign_entity`, which now tells its caller that the Demote is late, so
     the caller keeps the crossing's latch and opens no hold) and of a hull (`on_saga_demote`, by
     `ExteriorAuthority::holds_at_or_past`), both counted in `demotes_late`;
   - the re-home of a player or a hull (`re_home_is_late`, `re_homes_late`);
   - the hull's envelope (`exterior::adopt_exterior`, `exterior_envelopes_late`);
   - an item of a loose batch (`transient::item_may_land`, `transient_items_already_here`).
3. ★ CORRECTED from §3.59 item 3 (the Demote): an owned copy at the Demote's own fence is late too (item 1's rule).
   Read in the code, NOT RUN: before D1, a copy of a Demote that came after the Promote of a crossing with both
   ends on one shard met the owned copy at that fence, and the step `Owned → Frozen → Ghost` stopped the shard
   (the step to a ghost needs a strictly newer fence, and its `expect` panics). The same panic came when the thing
   came back at a newer fence (§3.59 G-LATE-4).
4. THE LOOSE ITEM. An item lands only where no copy holds its thing. Two copies give way:
   - a `Departing` copy of another stay (the source's old copy, which its release ends);
   - a held copy whose outbound batch is this batch (a crossing into a child realm that the same shard hosts;
     the test `a_held_transient_re_homing_into_a_cohosted_child_emits_a_transient_request_with_its_parent`).
   Every other copy refuses the item: a copy at rest, a held copy with no outbound batch or with another one, a
   crossing copy, an `Arriving` copy, and a `Departing` copy of this stay. ★ CORRECTED from the code before D1:
   the adopt no longer removes a copy at rest. A copy at rest is a held copy, so it refuses the item.
   Example: a crate at rest in the galaxy refuses a late batch from System 7, so the galaxy keeps one crate.
5. THE KEPT BATCH (E-3) is unchanged: a batch whose items all found a copy here is kept and acknowledged until its
   promote, its discard (D2, in 2c) or the shard's self-fence. The track's decision under PH30: the
   acknowledgement keeps the saga live, so a lost acknowledgement never strands a hand-over.
6. THE COST (PH35). No pass and no store write. Each guard reads the copy that its step already reads (a dot, a
   lease, a loose copy by its key). One exception: `re_home_is_late` finds a player's dot by one pass over the
   shard's dots, as the re-home's own landing does. It runs once for each re-home message, never at each tick.
   A crash loses what it lost before D1.

**2. D2a, the loose saga's start, as built.** The orchestrator starts a loose thing's saga in the tick of its
request (`saga_runtime::systems::process_loose_starts`, after the inbox and before the reaper), so the commit
barrier stores the saga before the outbox sends the grant. A durable start keeps its place at the start of the
next tick. Example: System 7 asks to hand a crate to the galaxy; the saga is in the store before the grant leaves.
The cost: one partition of the waiting starts at each tick (a short list: the starts of one tick).

**3. D2b, the promote alone: the predictions, written before its code.**
1. vd-sim `batch_handoff_resolves_terminally_on_a_dead_participant`: predicted to FAIL after the code, in its part
   with a dead source. `AwaitRelease` and `AwaitPromote` then give `PromoteAlone` with the promote (no tombstone),
   and `AwaitComplete` gives `Done` with the tombstone and no promote. It is ★ CORRECTED to the new arms. Its part
   with a dead destination stays and adds `PromoteAlone` to its list.
2. vd-node `scan_deadlines_resolves_a_batch_handoff_with_a_dead_participant`: predicted to FAIL after the code at
   "the dead-source resolution tombstoned the saga" (one live saga, not none). It is ★ CORRECTED: one live saga in
   `PromoteAlone`, the promote to the destination and one resolution; then the destination's proof ends it.
3. vd-node G-LATE-9 (§3.59): predicted to PASS after the code.
4. vd-node, a new test of `rehome_event_for` in `PromoteAlone`: a dead source past its budget gives a timeout (the
   promote again, no second resolution); a dead destination past its budget gives `DestUnreachable`.
5. vd-tests `p3_transient_source_kill_self_promotes_the_dest_zero_loss`: predicted to keep its end state and its
   one resolution (§3.59 D2b).

**4. The runs so far (RUN).**
- vd-sim, the tests of D1 with the late gates (`cargo test -p vd-sim --lib -- stub::tests::late authority::tests`):
  19 PASS, 2 FAILED: G-LATE-7 (late.rs:684) and G-LATE-8 (late.rs:710), as predicted (D10 in 2c, D3 in 2d).
- vd-sim, the whole crate's own tests: 826 PASS, the same 2 FAILED, 9 ignored (204.5 s). No older test changed.
- vd-node `g_late_`: G-LATE-6 and G-LATE-6b PASS (D2a). G-LATE-5 FAILED at tests.rs:5669 (D2, in 2c), and G-LATE-9
  FAILED at tests.rs:5832 (D2b, before its code), each as predicted.
- The new tests of D1 (G-D1-GHOST, G-D1-HULL, G-D1-REHOME and G-D1-ITEM in late.rs, and the rule's own test in
  authority.rs) were written with the code, so they had NO red run. Predicted red before D1 (read in the code,
  NOT RUN): G-D1-GHOST panics, G-D1-HULL's late Demote releases the hull that came back, and G-D1-REHOME lands
  the thing again.

**5. Found at the build (registered for 2d; read in the code, NOT RUN).** A HULL'S LATE ENVELOPE AFTER THE HULL
LEFT. The realm then holds no lease of the hull, so D1 cannot see the envelope as late, and the realm adopts the
hull again: a second holder. The lease's doc says that the realm drops a lease that the directory names on another
node, so the second holder is expected to end at the realm's next renewal of its leases (NOT RUN). Today the
envelope's row stops this within one life of the shard, so only a restart opens it. D3 (2d) drops the rows after
W ticks and so opens it within one life. 2d starts with its red test.
Example: a hull leaves System 7 for the galaxy at fence 9; a copy of its envelope into System 7 at fence 7 comes
300 ticks later; System 7 places the hull again.

**6. D2b, as built, and its runs (RUN; the predictions of item 3 held).**
- The build: the phase `PromoteAlone` is appended to `BatchHandoffPhase`. At a dead source the resolution from
  `AwaitRelease` or `AwaitPromote` sends the promote and waits in `PromoteAlone`; from `AwaitComplete` it ends at
  once and sends nothing. In `PromoteAlone` a timeout sends the promote again, the proof (`DestDropApplied`) ends the
  saga and sends nothing, a dead destination brings the abandon (as in every phase), and every other event changes
  nothing. The producer: `rehome::dest_holds_the_batch` (total over the phases) makes `PromoteAlone` defer to the
  destination, so a dead source there gives a timeout.
- With the code built and the older tests not yet changed: vd-sim's
  `batch_handoff_resolves_terminally_on_a_dead_participant` FAILED at saga.rs:1845 as predicted: (`PromoteAlone`,
  the promote) against (`Done`, the promote and the tombstone). vd-node's
  `scan_deadlines_resolves_a_batch_handoff_with_a_dead_participant` FAILED at tests.rs:3364 as predicted: one live
  saga against none. G-LATE-9 PASS, as predicted.
- Both older tests ★ CORRECTED as item 3 says. The vd-node test also asks (★ ADDED) for the promote again at the
  next deadline with one resolution, and for the end at the proof. The new tests (written with the code, so no red
  run): vd-sim's `promote_alone_waits_for_the_destinations_proof` and vd-node's
  `rehome_event_for_promote_alone_never_resolves_the_dead_source_again`.
- vd-sim's saga tests: 45 PASS. vd-node's own tests: 220 PASS and 1 FAILED, G-LATE-5 (D2, in 2c), as predicted.
  So D2a and D2b change no other test of vd-node.

**7. The targeted runs after 2b (RUN).** The files of vd-tests that cross or hand over a thing:
- PASS: crossing_e2e 7, crossing_nesting_e2e 2, crossing_same_node_e2e 3, hull_crossing_e2e 3,
  p2_transfer_gates 8, p3_crash_matrix 6, p3_orch_kill 6, three_shard_round_trip_durable_e2e 1, and p3_transient 13
  (`p3_transient_source_kill_self_promotes_the_dest_zero_loss` keeps its end state and its one resolution, as item
  3 predicted).
- crossing_matrix_e2e: 14 PASS, and M4 (f) FAILED as registered (§3.49: the seam that left).
- three_shard_round_trip_e2e: 3 PASS, and G-COUNT FAILED with the numbers of its red run (the rows 6, 6, 0 and then
  12, 12, 0; the tokens and their records 4 and then 8), as predicted until D3 (2d) and D4 (2e).
- vd-harness's own tests: 98 PASS. fmt is clean; clippy with `-D warnings` is clean on vd-sim, vd-node and vd-tests
  (`--no-deps`); the added lines name no private path.
- NOT RUN: HR5's coverage (owed) and the cluster gates.

### 3.62 PH48: slice 2's build, part 2c's design: D10's promote exit closed, before any code of 2c (2026-12-16; ruling PH48; the track's decisions under PH30; NOT A RULING)

Not a ruling. This item closes §3.60 item 2a before any code of 2c. Each item below is read in the code and NOT RUN,
unless it says RUN. Each name of a new type, event or counter is the track's proposal; a change at the build is
marked there.

**1. The facts that the design reads (read in the code).**
1. Only a counted copy asks to cross: the boundary scan reads the `is_held()` things of the moving map only
   (`stub::containment`). An `Arriving` copy, a `Departing` copy and a thing at rest never ask. The law steps only
   counted copies, and only a settled one rests (`stub::loose`), so an `Arriving` or `Departing` copy never rests.
2. A copy's stay is set at its adopt (the batch's id), or at the source of a hand-over that moved no thing (rules E-1
   and E-2: the thing stays at its source and takes that hand-over's id). The release, the promote, the rest and the
   wake keep it.
3. So at a destination D, a copy whose stay is B, in any tier but `Arriving`, proves that hand-over B ended at D: D
   promoted B's copy there, or B moved no thing and the thing stayed at D (a co-hosted hand-over). The proof is a fact
   about the past, so it stays true while the copy lives. Example: the galaxy holds a crate at rest whose stay is B;
   B's promote acted in the galaxy, whether or not its proof reached the orchestrator.
4. A loose saga's subject today is the destination realm's key, and the saga never reads it ("INERT provenance" in
   `handle_transient_crossing_request`). The loose saga takes no directory lock and no commit (`locks_directory_key`
   is false; the go-token is in RAM), and it never aborts. Each other reader of a saga's subject reads it only for a
   durable saga, an exterior walk or a key that has a directory record: the executor's flush, demote, promote, commit,
   re-home and lock clear, the abort reply, the reaper's live-saga check, the oracle's excuse (durable holders only) and
   the deadline scan (its `BatchHandoff` arm reads the source and the destination, never the subject's owner). So the
   thing's key can take the realm's place with no change of result.

**2. The destination's answer to a promote (★ CORRECTS §3.60 item 2.3's promote).** The promote names (B, a). The
destination answers from the thing's state, never from a row, in this order:
1. An `Arriving` copy of (B, a): it promotes the copy (counted, its anchor the promote's fence). The proof says
   "promoted".
2. A kept batch (B, a) (rule E-3): it ends the batch. The proof says "ended".
3. A copy whose stay is B in any other tier (fact 1.3): the proof says "promoted". This answers a proof that was
   lost, and a saga that a restart of the orchestrator rebuilt.
4. An `Arriving` copy or a kept batch of B with another id: no proof. The re-drive acknowledges that copy at each
   tick, so the saga learns the newest id, and its next promote names it.
5. Nothing of B: the proof says "no copy".
The answer is the same with the step's row and without it; the row only counts a promote that came again. ★ CORRECTS
§3.60 item 4's G-LATE-10: the promote of a1 promotes nothing and sends no proof (item 2.4), and the next
acknowledgement names a2.

**3. The destination's index by stay (a part of D8; the track's decision under PH30).** Items 2.3 and 2.4 find a copy
by its stay, and the promote names no thing (the thing's key on the promote is new data, not asked under SL6). A walk
over the things at rest at each promote is a new pass, which S1.8 refused. So each shard keeps one index: the pairs
(stay, thing) of every copy, moving or at rest, except `GENESIS_STAY`. The adopt, rule E-1 and rule E-2 add a pair
(and remove the pair of a copy that the adopt replaces); the retire, the abandon, the discard, the discard of one copy
and the self-fence remove pairs. A lookup checks the copy (it exists in one of the two parts, and its stay is the one
asked), so a stale pair changes no result; only a missing pair could. The promote and both discards read the index in
place of today's walk over the moving map. The source's walks (the release, the retire, the abandon) and the
re-drive's walk at each tick stay for 2g.

**4. The query (★ CORRECTS §3.60 item 2.4's "with no id, no promote is sent").** A saga that holds no id (after a
restart of the orchestrator) sends its promote with the id 0. No adopt id is 0 (the mint skips it), so the query
promotes nothing and ends nothing. It gets "promoted" by item 2.3, no proof by item 2.4 (the re-drive then gives the
id), or "no copy" by item 2.5.

**5. The request proves the promote.** A loose thing's request from the node of a live saga's destination, for the
saga's thing (its subject, fact 1.4), from the saga's destination realm, with the saga's id as its stay, proves fact
1.3: only a counted copy asks (fact 1.1), and only B's adopt gave the copy that stay at that node. While the saga
waits in `AwaitPromote` or `PromoteAlone`, the orchestrator gives it the destination's proof (`DestDropApplied`)
before it handles the request. The lookup is by the saga's id (the stay), never a walk over the sagas. No new data:
the request carries the stay since minor 51. Example: the galaxy promoted a crate from System 7 in hand-over B, and
the proof was lost. The crate flies on toward System 8, and its request names stay B. The saga of B takes the request
as the proof and retires System 7's copy, and then the orchestrator grants the new hand-over.

**6. The orchestrator.**
1. The latch `dest_adopted` (a flag) becomes the newest adopt id that the saga's destination acknowledged (RAM, as the
   latch was; `None` after a restart of the orchestrator).
2. An acknowledgement (B, a) from node n:
   - a live saga B, n its destination, before the proof: the saga's id becomes a (the last acknowledgement's id; a
     late acknowledgement of an older copy is replaced by the re-drive's next one); in `AwaitAdopt` the saga also
     takes `BatchAdopted`;
   - a live saga B, n its destination, after the proof (`AwaitComplete`): the discard of that copy goes to n;
   - a live saga B, n not its destination: the discard of that copy goes to n (G-WRONG-NODE); the saga does not
     change;
   - no live saga B: the discard of that copy goes to n (D2).
3. The promote names the saga's id, or 0 (item 4).
4. A proof (B, a, outcome) from the saga's destination while the saga waits in `AwaitPromote` or `PromoteAlone`:
   - "promoted" or "ended", for any id: the saga takes `DestDropApplied` (fact 1.3 and item 2.2 state facts about the
     past, so an older id's proof is still true);
   - "no copy" for the saga's own id (0 for a query): the saga takes a new event, `DestHoldsNoCopy`. In
     `AwaitPromote` it sends D5's re-solicit to its source (item 7). In `PromoteAlone` (its source is dead) it ends
     with a counted loss;
   - any other proof is counted and changes nothing.
5. The old arms (`BatchAdopted`, the promote's `DropApplied` of step 12, and at the shard `TransientDrop`) are counted
   on receipt and do nothing, so no message passes around the id.

**7. D5's re-solicit in 2c (PH47; wire minor 52).** The new arm carries the saga's id, the thing's key and the
hand-over's destination (the node, the realm and the realm's fence) as the grant named it. The source finds the thing
by its key (two lookups, no walk):
- it holds the thing in that hand-over (`Crossing` of that batch, `Held` with that batch as its outbound, or
  `Departing` of that batch): it ships the batch again to that destination, with the thing at its current pose, by
  the emit's own conversion (a refused conversion is rule E-1);
- else: it ships the batch with no item (rule E-1's form), counted;
- with no realm lease: it ships nothing, counted (registered).
In 2c the saga sends it only for "no copy" in `AwaitPromote`. 2f adds the other senders (the `AwaitAdopt` probe, D6
and D7).

**8. The batch at the destination (★ CORRECTS §3.60 item 2.3's adopt).** One application of a batch B has one adopt
id: the id of an `Arriving` copy of B that an item finds by its key, else a new id. A first application adopts each
item that may land (D1) with that id. An item that finds a copy whose stay is B (in any tier) adds no copy. The batch
is acknowledged with its id when an item adopted, or found its `Arriving` copy of B. A first application in which no
item adopted and no item found a copy whose stay is B keeps the batch with a new id (rule E-3) and acknowledges it. An
application that the rows call "applied" acknowledges the id of its items' `Arriving` copies of B, or of the kept
batch B; with neither it sends nothing (a copy of B that is held, or a kept batch that ended, needs no
acknowledgement).

**9. The discard of one copy.** It removes the `Arriving` copies of (B, a) (found by the index), ends the kept batch
(B, a), and writes the row of step 11 (so a later copy of the batch in this life adds no copy). It acts by the state
at each delivery, never gated by a row of its own: a later copy with a newer id gets its own discard. Each removed
copy is counted as a late copy (`transient_late_copies_discarded`), never as a loss, so D2's false loss count goes.
The old discard (`TransientDiscard`, no id) stays for the resolution before the adopt at a dead source, as today.

**10. What a crash loses, and the cost (PH35).**
- A restarted shard loses its copies, its kept batches and its index (RAM), as today. Its new ids are new (the life's
  draw).
- A restarted orchestrator loses the ids (RAM). The query (item 4) and the request's proof (item 5) end each saga
  that waits after its promote; the re-drive's acknowledgements give the id to each saga that waits before it. No
  store write is added.
- The cost: 8 bytes on an `Arriving` copy, on a kept batch and on four messages, 1 byte on the proof; one index pair
  for each copy that crossed at least once (16 bytes of key and the tree's own room); two index operations at an adopt
  or a removal; the promote and the discards read the index in place of a walk over the moving map (a lookup against
  a pass over every moving thing). No new pass; no store write; no new per-tick message.

**11. The limits (registered in DEFERRED's D-PHYS-1, NOT CURED in 2c).**
1. D1's refusal: an `Arriving` copy of another batch refuses a new item. A late copy of an older hand-over waits at
   a destination for about one round trip (until its first acknowledgement brings its discard). If the thing comes
   back to that shard in that window, its new batch adopts nothing, the hand-over ends as one that moved no thing,
   and the thing is lost with no count. It needs a late batch past the row's life (D3) or after a restart of that
   shard. Its cure (two copies of one thing, keyed by hand-over, or a rule that orders the two hand-overs) is designed
   before D3 opens the window.
2. A re-ship after a destination's restart (item 7) restores the thing at the pose of its `Departing` copy (the
   source froze it at the release): the thing's motion between the release and the destination's crash is lost with
   that crash (PH35).
3. A thing destroyed at a destination whose proof was lost could come back by item 7 after that destination's
   restart. No destroy exists today; when one is built, it must end its thing's hand-over first.
4. A source with no realm lease answers no re-solicit; the saga waits until the lease returns or the source dies.
5. A shard of an older build in the same cluster stalls a loose hand-over at its promote (the old arms do nothing),
   registered with D-31's floor for mixed builds.

**12. The gates (each prediction written before its run).** 2c adds the arms and the id with today's rules first
(the new arms carry today's meaning: each promote proves "promoted", each acknowledgement is taken, the loose saga's
subject is the realm's key), runs the gates, and then builds the rules.
- G-EXIT-1 (vd-node + vd-sim; §3.60 item 2a case 1): a saga rebuilt from the store in `AwaitPromote` with no id; the
  destination holds the crate promoted by B (moving, and in a second run at rest). Required: the saga's promote is the
  query (id 0); the destination proves "promoted" and its copy does not change; the saga moves to `AwaitComplete`.
  Predicted on today's rules: PASS (today each promote proves). A gate that the rules must keep.
- G-EXIT-2 (vd-sim; case 2): the promote of (B, a) acted, its proof is lost, the crate comes to rest, and the promote
  comes again. Required: "promoted", and the copy does not change. Predicted on today's rules: PASS.
- G-EXIT-3 (vd-sim + vd-node; case 3): the destination is built again (a new World and a new draw) after its adopt;
  the promote comes before the batch's second delivery. Required: the proof says "no copy"; the saga sends the
  re-solicit to the source; the source ships the batch again; the destination adopts it with a new id; the promote of
  that id promotes it; the crate is held once at the destination, and then the source retires its copy. In
  `PromoteAlone` the same proof ends the saga with one counted loss. Predicted on today's rules: FAILS at its first
  assert (the proof says "promoted" with no copy).
- G-EXIT-4 (vd-node; item 5): a saga in `AwaitPromote`; a request from its destination for its thing, from its
  destination realm, with its id as the stay. Required: the saga moves to `AwaitComplete` and sends the retire to the
  source before the grant; a request from another node, for another thing or with another stay changes no saga.
  Predicted on today's rules: FAILS (the saga stays in `AwaitPromote`).
- G-LATE-10 (★ CORRECTED by item 2), G-LATE-11, G-WRONG-NODE and G-ADOPT-ID: as §3.60 item 4.
- G-INDEX-DEST (vd-sim; a part of G-INDEX): after each handler of a run (adopts, promotes, rests, wakes, departures,
  discards, a self-fence) the index holds exactly the pairs of the shard's copies. A gate of a new property, so it has
  no red run.
- G-LATE-1's discard part (★ CORRECTED to the new arm, through the rig's inbox), G-LATE-5 and G-LATE-7.

### 3.63 PH48: slice 2's build, part 2c built: the arms and the ids, then the rules; the runs; E-3 again for a batch with no item (2026-12-16; ruling PH48; the track's decisions under PH30; NOT A RULING)

Not a ruling. The build of 2c by §3.62, in its two stages (§3.62 item 12): first the arms and the ids with today's
meaning, then the rules. B74: targeted runs only. Each result says RUN or NOT RUN. COMMITTED LOCALLY on PH49's
word, pushed by PH50 (PH48 is not a commit word).

**1. Stage 1, as built: the arms and the ids with today's meaning.**
1. THE WIRE. Minor 52 (PH47): `InterShardFlow::TransientReSolicit` (disc 46). Minor 53 (PH48): on `InterShardFlow`,
   `TransientPromote` (disc 47) and `TransientDiscardCopy` (disc 48), which share one shape (`TransientCopy`); on
   `TransferAck`, `CopyAdopted` and `PromoteProof` (its outcome one byte, `CopyOutcome`: promoted, ended or no copy).
   All are appended, and the floor stays 49. `BatchAdopted`, the promote's `DropApplied` and `TransientDrop` stay
   readable, and no shard sends them now.
2. THE LIFE'S DRAW (§3.60 item 2.1). The shard binary draws its `AdoptLife` from the operating system's random source
   at its boot, before it adopts anything. A boot with no draw refuses to boot. An id (`AdoptIds::mint`) is the draw
   plus the life's count, and never 0 (the query's id). The track's decision under PH30: a rig's shard takes
   `0x5eed_0000_0000_0000 ^ its node id`, so two shards of one rig never share an id (no rig builds a shard again).
3. THE IDS IN THE BOOK. The minter is the book's fourth part (`OwnedTransients.3`), so each handler that adopts or
   keeps reaches it with no new parameter (the track's decision under PH30). An `Arriving` copy carries its id, and a
   kept batch carries its id (`EmptyBatches`). §3.62 item 8 (one application of a batch, one id) was built in stage 1
   with the id (the track's decision under PH30: the id has no meaning without it).
4. THE INDEX BY STAY (§3.62 item 3; a part of D8). The track's decision under PH30: the index is STRUCTURAL. Each
   part of the book (the moving part, `MovingThings`, and the part at rest) keeps its own pairs, and only its own
   insert, remove and `restay` change them, so no handler can forget a pair. G-INDEX-DEST reads
   `stay_index_is_exact` after each handler.
5. THE ORCHESTRATOR. The latch becomes the saga's newest id (`live.adopt`, RAM only). The promote names it, or 0 when
   the saga holds none (the query). The old probe `EmitReSolicit` (the old arm in `AwaitAdopt`) stays until 2f (the
   track's decision under PH30: 2f gives the new arm its other senders).
6. TODAY'S MEANING (§3.62 item 12): each promote proved "promoted", each acknowledgement was taken, and the loose
   saga's subject was the realm's key.

**2. Stage 1's red run (RUN; each failure at the point written before its run).**
- vd-sim's own tests: 830 PASS, 5 FAILED, 9 ignored (206.7 s):
  - G-EXIT-3's source part (`adopt.rs:288`): nothing shipped (the arm had no route);
  - G-EXIT-3's destination part (`adopt.rs:205`): the proof said "promoted" with no copy;
  - G-LATE-10 (`adopt.rs:167`): the promote of a1 promoted the copy of a2 (held, one promote) and proved it;
  - G-LATE-7 (`late.rs:712`): the late promote promoted the late copy (two promotes counted) and proved it;
  - G-LATE-8 (`late.rs:759`): (1, 1) against (1, 0), for D3 (2d).
- vd-node's own tests: 221 PASS, 6 FAILED:
  - G-EXIT-3 (`tests.rs:6174`): `AwaitComplete` and the retire, against `AwaitPromote` and the re-solicit;
  - G-EXIT-3 in `PromoteAlone` (`tests.rs:6237`): no loss counted, against one;
  - G-EXIT-4 (`tests.rs:6325`): the saga stayed in `AwaitPromote`;
  - G-LATE-5 (`tests.rs:5887`): no discard went;
  - G-LATE-11 (`tests.rs:6350`): the proof of a1 moved the saga to `AwaitComplete`;
  - G-WRONG-NODE (`tests.rs:6402`): the saga took System 7's acknowledgement (`AwaitRelease`, and the release went).
- PASS at their first run: G-ADOPT-ID and G-INDEX-DEST (gates of a new property, so they have no red run), and
  G-EXIT-1 and G-EXIT-2 (predicted to PASS on today's rules: gates that the rules must keep).
- vd-harness's own tests: 98 PASS. vd-tests, 19 files (all but `voxel_pins`): each file PASS except the registered
  and predicted reds. `crossing_matrix_e2e`: 14 PASS, and M4 (f) FAILED as registered (§3.49). `frame_conversion_e2e`:
  16 PASS and its 2 registered reds (D-PHYS-1 (o)). The run's command did not skip the slow chord-error test (a defect
  of the command), so the track stopped that test after about 29 minutes; the other runs skip it.
  `three_shard_round_trip_e2e`: 3 PASS, and G-COUNT FAILED with §3.61 item 7's numbers (the rows 6, 6, 0 and then 12,
  12, 0; the tokens and their records 4 and then 8), as predicted until D3 (2d) and D4 (2e).

**3. Stage 2, as built: the rules of §3.62.**
1. THE DESTINATION'S PROMOTE BY THE STATE (item 2; `on_transient_promote`). The moving part promotes the `Arriving`
   copies of (B, a), found by the index (`promote_copies`). The kept batch (B, a) ends (`end_copy`). A copy of stay B
   in any other tier, moving or at rest, proves B. An `Arriving` copy or a kept batch of B with another id gives no
   proof (`transient_promote_other_copy`). The answer (`promote_outcome`): "ended" where only the keep ended,
   "promoted" where a copy was promoted or a copy of B is held, no proof where only another id waits, else "no copy".
2. THE DISCARD OF ONE COPY (item 9; `on_transient_discard_copy`). It writes the row of step 11, removes the
   `Arriving` copies of (B, a) (counted in `transient_late_copies_discarded`) and ends the kept batch (B, a).
3. THE RE-SOLICIT AT THE SOURCE (item 7; `on_transient_re_solicit`). With no realm lease it ships nothing (counted in
   `transient_re_solicits_no_lease`). Else it finds the thing by its key. A thing in `Crossing { B }`,
   `Held { Some(B) }` or `Departing { B }` (`holds_in`) ships again in the batch (`transient_re_solicits_reshipped`),
   and a `Crossing` copy becomes `Held { Some(B) }`. Else the batch ships with no item
   (`transient_re_solicits_empty`). A refused conversion is rule E-1 (★ CORRECTED by rule R1, §3.64 item 4: E-1 only
   for a `Crossing` copy). The emit and the re-solicit share one function that ships a batch (`ship_batch`; the track's
   decision under PH30).
4. THE ORCHESTRATOR (item 6). The sender's rule (`takes_adopt_id`, `adopt_for`), the proof's rule (`proof_for`,
   `proof_event`; other proofs counted in `transient_other_proofs`), the request's proof (`request_proves`, item 5),
   the saga machine's new event `DestHoldsNoCopy` and new action `EmitTransientReSolicit` (both appended), the
   executor's re-solicit, and the loose saga's subject is the thing's key (item 1.4).
5. The track's decisions under PH30 at the build:
   - "Before the proof" is the four phases `AwaitAdopt`, `AwaitRelease`, `AwaitPromote` and `PromoteAlone`. Only
     `AwaitAdopt` takes `BatchAdopted`; in the other three phases an acknowledgement only sets the id. Reason: the
     runtime stages a store write at each delivery, also where the state does not change. So the re-drive's
     acknowledgement at each tick would write an unchanged saga at each tick.
   - The deadline scan's `drop_applied_event` keeps two arms: the release's row gives `SourceDropApplied`, and any
     other row gives `SourceRetired`. The promote's old `DropApplied` no longer moves a saga (item 6.5).

**4. The first run of the rules (RUN) and its corrections.**
- vd-node's own tests: 226 PASS, 2 FAILED: `latch_adopted_from_inbox_latches_only_a_present_sagas_batch_adopted` and
  `pre_scan_latch_suppresses_the_await_adopt_over_discard_on_the_maturity_tick`. Their acknowledgements came from the
  orchestrator's own node id (the helper `flow_inbound`), so the sender's rule (item 6.2) sent their discards and
  moved no saga. Defects of the two tests: ★ CORRECTED, the acknowledgements come from System 8's node
  (`inbound_from`); and ★ ADDED, an acknowledgement from System 7's node with another id gets its discard and moves
  no saga.
- vd-sim's own tests: 835 PASS, 3 FAILED, 9 ignored (214.6 s):
  - the re-solicit's tier table (`adopt.rs`): each case shipped the batch with no item (rule E-1). The test's ledger
    held no head book, so the emit's conversion refused each pose (`placement_book_miss`). A defect of the test:
    ★ CORRECTED, its ledger holds System 7's head book at the clock's instant (`ledger_at`, as the other tests of the
    conversion do);
  - G-EXIT-3's source part: the shipped pose's instant read 100 against the written 5. The emit's conversion stamps
    the pose with the head book's instant and does not move a still thing; the written value kept the copy's old
    instant. A defect of the written value: ★ CORRECTED to the tick's instant. The run confirms limit 11.2: a
    `Departing` copy that moves loses its motion since the release;
  - G-LATE-8: (1, 1) against (1, 0), for D3 (2d), as predicted.
- Each other red of stage 1 PASSES on the rules: G-EXIT-3's destination part, G-LATE-10 and G-LATE-7 (vd-sim);
  G-EXIT-3, G-EXIT-3 in `PromoteAlone`, G-EXIT-4, G-LATE-5, G-LATE-11 and G-WRONG-NODE (vd-node).

**5. Limit (d), found at the build (read in the code, then RUN), and its cure: E-3 AGAIN FOR A BATCH WITH NO ITEM.**
★ CORRECTED by §3.64 item 1.4: each half ran with messages that the test wrote; the whole loop ran in §3.64 item 6.
1. THE CASE. A hand-over B moves no thing (rule E-1 or E-2), so its destination keeps the batch with no item. B's
   promote ends the keep, and the orchestrator dies before the proof "ended" comes. The rebuilt saga sends the query.
   The destination holds nothing of B, so it answers "no copy". The saga re-solicits, and the source ships the batch
   with no item again. The destination's row calls it applied, and no keep names it, so §3.62 item 8 sent nothing.
   The saga then re-solicits without end: three messages at each re-drive period, and the saga and its go-token never
   end. No thing is lost or doubled.
2. THE CURE (the track's decision under PH30; ★ CORRECTS §3.62 item 8's "with neither it sends nothing" for a batch
   with no item). A batch with no item that comes again after its keep ended is kept again with a new id and
   acknowledged (`transient::keep_again`). The row of the batch's step guards a THING against a second copy, and a
   batch with no item holds no thing. With no live saga, the orchestrator answers that acknowledgement with the
   discard of that copy (D2). So a late copy of such a batch costs one keep, one acknowledgement and one discard. A
   batch with an item keeps item 8's rule. The cure also ends limit (a) (item 6) for a batch with no item.
   Example: a crate comes to rest in System 7 between its request and its grant, so hand-over B moves no thing. The
   galaxy keeps B, and B's promote ends the keep. The orchestrator dies before the proof comes. At its next boot the
   saga asks the galaxy with the query and finds no copy, so it re-solicits System 7, which ships B with no item
   again. The galaxy keeps B again with a new id, and the saga promotes that id and ends.
   ★ CORRECTED by §3.64 items 1.1 and 3: this first form kept B again beside a waiting copy of B. The guard sends that
   copy's id and keeps nothing.
3. THE GATES (written before their run; RUN):
   - vd-sim G-END-AGAIN, on a star system's and a planet's shard kind with equal readings (HR4): the batch, the
     promote of a1 ("ended"), the query ("no copy"), the batch again (two acknowledgements of a2), the promote of a2
     ("ended"), an empty tick (nothing); two keeps and one batch delivered again. PASS. The control (the cure off):
     FAILED as predicted. At the batch again nothing went out, the promote of a2 got "no copy", and the counts read
     (1, 1) against (2, 1).
   - vd-node G-END-AGAIN: a rebuilt saga, the query's "no copy", the re-solicit to System 7, the acknowledgement of
     a2, the promote of a2, its proof "ended", `AwaitComplete` and the retire. PASS (the orchestrator's rules of 2c;
     the cure acts at the destination).
   - G-END-ACK ★ CORRECTED AGAIN: the late copy of the ended batch is kept again with the second id and acknowledged,
     the discard of that copy ends it at the next tick, and the refused batch takes the third id. With the cure off
     it FAILED (the control): the late copy sent nothing, and the refused batch took the second id.

**6. The limits after 2c (registered in DEFERRED's D-PHYS-1; NOT CURED).**
- §3.62 items 11.1, 11.3, 11.4 and 11.5 stand. Item 11.2 is RUN (item 4: G-EXIT-3's source part).
- (a) A SELF-FENCED DESTINATION keeps its rows and drops its copies. A re-ship of a batch with an item meets its row,
  so nothing is sent, and the saga re-solicits at each re-drive period. It ends when a node of the hand-over dies, or
  when 2d's limit drops the row (then the batch lands, and the thing comes back). Not reachable today: a realm moves
  to another shard only with P8 and P10. E-3 again ends it for a batch with no item (item 5).
- (b) TWO APPLICATIONS OF ONE BATCH after D3 drops its row (2d) can give two ids in turn at one shard. A design item
  of 2d: keep the row while a kept batch or an `Arriving` copy of B lives.
- (c) THE SELF-FENCE COUNTS A DROPPED `Arriving` COPY AS LOST in a hand-over. A later re-ship that lands (after 2d
  drops the row) brings that thing back, so the count can say more than the true losses. It is an over-count, never a
  second holder.

**7. What a crash loses, and the cost (PH35).** As §3.62 item 10. E-3 again keeps a batch with no item only until
its promote or its discard (about one round trip with no live saga). It adds no store write, and no message at each
tick beyond the keep's own re-drive. A re-solicit reads two maps by key. No new pass over things, rows, sagas or
children.

**8. The runs after the corrections (RUN).**
- vd-node's own tests: 228 PASS; with G-END-AGAIN, 229 PASS (★ CORRECTED by §3.64 item 1.4: a sum of two runs; the
  whole library in one run in §3.64 item 9).
- vd-sim's own tests: 837 PASS, 1 FAILED (G-LATE-8, for 2d), 9 ignored (206.0 s). G-END-AGAIN and G-END-ACK then
  PASS (with their control, item 5.3).
- vd-harness's own tests: 98 PASS. vd-wire: 110 + 7 PASS.
- vd-tests, the same 19 files (the chord-error test skipped): each result as in stage 1 (item 2). M4 (f) FAILED as
  registered. `frame_conversion_e2e`'s 2 registered reds keep their messages (the chain's set holds `Planet(8)` too,
  and "0.99 of ticks lossy vs 0.99 clean"). G-COUNT FAILED with the same numbers. Each other test PASS
  (`arrival_race_e2e` 6, `crate_isolation` 8, `crossing_e2e` 7, `crossing_matrix_e2e` 14, `crossing_nesting_e2e` 2,
  `crossing_same_node_e2e` 3, `frame_conversion_e2e` 16, `galaxy_adopt_measure` 1, `hull_crossing_e2e` 3,
  `p0_gates` 3, `p1_gates` 6, `p2_transfer_gates` 8, `p3_crash_matrix` 6, `p3_orch_kill` 6, `p3_transient` 13,
  `realm_lifecycle_e2e` 12, `ship_flight_e2e` 1, `three_shard_round_trip_durable_e2e` 1,
  `three_shard_round_trip_e2e` 3).
- fmt: clean (★ CORRECTED by §3.64 item 1.4: read before three later edits; it ran again in §3.64 item 9).
  clippy with `-D warnings`: clean on vd-sim, vd-node, vd-wire and vd-harness (all targets) and on
  vd-tests (`--no-deps`); one test helper's return type is ★ NAMED for clippy (`ReSolicitReading`). vd-bins' one lint
  is in `disk_cache.rs` (the terrain track's file, unchanged since `0e30ec77`); the shard binary compiles. The added
  lines name no private path.
- NOT RUN: HR5's coverage (owed) and the cluster gates.

**9. Next: 2d** (D3, the limit on the rows): its red test first (§3.61 item 5: a hull's late envelope after the
hull left), G-LATE-8 and G-COUNT's rows, and the design of limits 11.1 and (b) before D3 opens the row's window.

### 3.64 PH48: a review of 2c: one batch, one id at one shard (the guard); rule R1; the destination's gates on both shard kinds; E-3 again end to end; the records corrected (2026-12-16; ruling PH48; the track's decisions under PH30; NOT A RULING)

Not a ruling. The track asked for a review of 2c before its report. The review found one defect in E-3 again, one
second holder that rule E-1 can make at a re-solicit, two gaps of HR4, and four claims in §3.63 and DEFERRED that said
more than the runs. This item cures the defect and the second holder, closes the gaps and corrects the claims. No new
data, no wire arm and no change to a store record. B74: targeted runs only. Each result says RUN or NOT RUN.
COMMITTED LOCALLY on PH49's word, pushed by PH50 (PH48 is not a commit word).

**1. The findings (read in the code; items 2 to 6 run them).**
1. THE GAP IN E-3 AGAIN (★ CORRECTS §3.63 item 5.2). A batch with no item that came again read only the kept batch of
   its stay. It did not read a copy that waits as `Arriving` in the same stay. So batch B with no item that met the
   copy (B, a1) was kept again as a2. The saga takes the newest id from its destination, so it promoted a2. That
   promote proved "ended", and the saga ended. The next acknowledgement of a1 then met no live saga, so the
   orchestrator sent the discard of a1, and the thing's only copy went. The count called it a late copy, not a loss.
   The route: two re-solicits of B are on their way. The first ships the thing again, and its copy waits at the
   destination as (B, a1). Then the source's shard restarts. The second re-solicit finds no copy at the source, so B
   ships again with no item.
   Example: a crate leaves System 7 for the galaxy in hand-over B. The galaxy adopts the crate's re-ship as (B, a1).
   Then System 7's shard restarts, and the second re-solicit ships B with no item. Before the cure, the galaxy kept B
   as a2, the saga promoted a2 and ended, and the discard of a1 removed the crate. No realm held the crate.
2. RULE E-1 AT A RE-SOLICIT (★ CORRECTS §3.63 item 3.3). Where the conversion refused the thing's pose at a re-solicit,
   the source took the thing back (rule E-1: B ships with no item, and the copy becomes `Held { None }`). That is safe
   only where no batch carried the thing yet (`Crossing { B }`). A copy that a batch carried (`Held { Some(B) }` or
   `Departing { B }`) can wait at the destination, or come there late. The promote of that copy then makes a second
   holder beside the thing that the source took back.
   Example: hand-over B ships a crate from System 7 to the galaxy, and its envelope is late. The saga's query finds no
   copy at the galaxy, so the saga re-solicits System 7. System 7's conversion refuses the crate's pose (for example,
   its head book for that instant is missing), so E-1 takes the crate back into System 7. Then the late envelope lands,
   the galaxy adopts the crate, and the saga promotes it. Two realms hold the crate.
3. HR4. Four of 2c's destination gates ran on one shard kind (`NodeKind::StubShard`): G-ADOPT-ID's item 3, G-LATE-10,
   G-EXIT-3's destination part and the discard of one copy. G-EXIT-3's source part also ran on one kind.
4. THE RECORDS. §3.63 item 8's "with G-END-AGAIN, 229 PASS" was the sum of two runs (228, then 1). §3.63 item 8's
   "fmt: clean" was read before three later edits. §3.63 item 5's "(read in the code, then RUN)" and DEFERRED's "CURED"
   for limit (d) said more than the runs: each half of E-3 again ran with messages that the test wrote (vd-sim's
   G-END-AGAIN at the destination, vd-node's G-END-AGAIN at the orchestrator), and the whole loop through a real loss
   of the orchestrator did not run. G-EXIT-3's destination part grants the second life the same realm fence (1), and a
   real restart grants a newer fence (item 7).

**2. The red run (RUN on 2c's code with only the new counter; the predictions written before the run).** The
predictions: the tier table at its case 4, G-EXIT-3's source part at its item 4 and G-ONE-ID at its item 2 FAIL; the
four destination gates PASS on both kinds (their handlers read no shard kind). The result
(`cargo test -p vd-sim --lib -- stub::tests::adopt`): 4 PASS and 3 FAILED, as predicted.
- The tier table at case 4: the `Departing { B }` copy and the `Held { Some(B) }` copy each shipped B with no item and
  became `Held { None }`, with the counts (0, 1, 0, 0) against (0, 0, 0, 1).
- G-EXIT-3's source part at item 4, on a star system's shard kind (the first kind that it runs): B with no item,
  `Held { None }` and the counts (1, 0), against no flow, `Departing { B }` and (0, 1).
- G-ONE-ID at item 2. The flows at the five ticks: [a1, a1], [a2, a1, a2], [the proof of a1 "promoted", a2], [a2, a2]
  and [a2], with one keep. The written values: [a1, a1], [a1, a1], [the proof of a1 "promoted"], [] and [], with no
  keep.
- PASS on both kinds: G-ADOPT-ID, G-LATE-10, G-EXIT-3's destination part and the discard of one copy.

**3. THE GUARD, as built: one batch, one id at one shard (the track's decision under PH30; `transient::keep_again`).**
A batch that comes again reads the kept batch of its stay first (§3.63, unchanged). With no kept batch, it reads the
index by stay before it mints an id (two lookups by key, no walk):
1. A copy of the stay waits here as `Arriving`: the batch sends that copy's id again and keeps nothing.
2. Else a copy of the stay is held here, moving or at rest: the hand-over ended here, so the batch keeps nothing and
   sends nothing (§3.62 item 8's rule; a saga that lost its id gets its proof from the query).
3. Else a batch with no item is kept again with a new id (E-3 again, §3.63 item 5). A batch with an item sends
   nothing.

Example: the galaxy holds the crate's copy (B, a1), and B comes again with no item. The galaxy sends a1 again and keeps
nothing. The saga promotes a1, and the crate stays in the galaxy.

**4. RULE R1, as built (the track's decision under PH30; `transient::re_ship_items`, `on_transient_re_solicit`).** At a
re-solicit, where the conversion refuses a copy that the hand-over shipped (`Held { Some(B) }` or `Departing { B }`),
the source ships nothing and keeps the copy as it is. It counts the refusal (`transient_re_solicits_refused`), and the
saga asks again at its next timeout. Rule E-1 stays for a `Crossing { B }` copy only (no batch carried it). Where the
source holds no copy of the hand-over, B ships with no item, as before.
Example: System 7's conversion refuses the crate's `Departing` pose at a re-solicit. System 7 ships nothing and keeps
the crate as `Departing { B }`. At the saga's next timeout the conversion passes, and System 7 ships the crate again.

**5. The cure runs and the controls (RUN).**
- With both cures (`stub::tests::adopt`, `g_end_`, `g_late_`, `g_index` and `g_exit`): 18 PASS and 1 FAILED. G-LATE-8
  FAILED with (1, 1) against (1, 0), as predicted for 2d. Each red of item 2 PASSES. G-END-ACK, G-END-GRANT,
  G-END-EMIT, G-END-AGAIN, G-LATE-1, 2, 3, 4 and 7, G-EXIT-1 and 2 and G-INDEX-DEST PASS.
- Control 1, the guard's second part and R1 off: 3 FAILED, as predicted. G-ONE-ID FAILED at item 4 (after the promote,
  B with no item was kept again as a2: [a2, a2], then [a2], with one keep). The tier table and G-EXIT-3's source part
  FAILED at R1's items with item 2's numbers.
- Control 2, the guard's first part off: G-ONE-ID FAILED at item 2, as predicted ([a1] against [a1, a1]: the batch got
  no acknowledgement of its own, and the acknowledgement of a1 at each tick still went). No second id came: the
  guard's second part reads the waiting `Arriving` copy too.
- So each part of the guard alone stops the second id while a copy waits. Only the second part stops a needless keep
  after the promote. Only the first part gives the batch its own acknowledgement.

**6. E-3 AGAIN END TO END (★ ADDED; vd-tests `p3_orch_kill`, G-END-AGAIN-KILL; written before its run).** The source
refuses a crate as a stale exit, so hand-over B ships with no item (E-1), and the destination keeps B (E-3). The saga's
promote ends the keep. At the first tick at which the keep has ended, the harness kills the orchestrator, so the proof
"ended" goes nowhere. The orchestrator is rebuilt from its kept store, and the saga waits in `AwaitPromote` with no id.
The run then steps for at most 1 000 ticks with the conservation check at each tick. The written values: the saga
waits in `AwaitPromote` at the kill and after the rebuild; no live saga at the end; two keeps at the destination; at
least one re-solicit that shipped no item; and the crate held by exactly one shard, the source's (the hand-over moved
no thing), with no loss. PASS. The control (the keep again off): FAILED as predicted, with (1 live saga, 1 keep, true)
against (0, 2, true). G-END-KILL PASSES in the same run.

**7. NOT RUN, and registered (DEFERRED's D-PHYS-1 (aaaa) and (bbbb)).**
- (aaaa) THE ANCHOR AFTER A REAL RESTART OF THE DESTINATION, A PREDICTED RED of the harness's standing check (read in
  the code, NOT RUN). A new life holds its realm at a newer fence than the saga's. The promote of a re-shipped copy
  anchors it at the saga's older fence. No rule of the game reads the anchor today, but the harness's quiescent check
  (`verify_transient_authority_held`) wants a live lease's fence and a go-token's fence. So a test that restarts a
  real destination, lets the re-ship land and then calls that check will FAIL with an anchor mismatch. The gates' rig
  grants the second life the same fence, so no gate reaches it.
- (bbbb) R1'S WAIT CAN BE A STRAND (read in the code, NOT RUN). The re-ship converts the copy's frozen pose at the
  head book's instant of now (`flush_pose_for_dest`, with its exit and entry re-checks). Two refusals can last for as
  long as the source lives:
  1. DOWNWARD into a child that moves (a planet on its orbit, a flying hull). The conversion subtracts the child's
     placement of now, and the entry re-check refuses where the child's region no longer holds the frozen pose. The
     refusal lasts while the child stays away from that pose: a hull that flies on, for ever; a planet, until its
     orbit brings it back.
  2. UPWARD or sideways. The exit re-check refuses where the source's own region holds the frozen pose. The law
     moves a `Held { Some(B) }` copy (`is_held`), so a thing can come back inside between the emit and the release,
     and the release freezes it there.

  In both cases R1 ships nothing at each re-solicit. The thing stays `Departing { B }` at its source, where no realm
  draws, moves or counts it. Its saga re-solicits at each timeout (three messages a period) and never ends, so its
  go-token never ends either (D4, in 2e, removes a go-token only at its saga's end). This is a strand, not a wait. It
  needs a destination that lost its copy after its acknowledgement (a restart or a self-fence), because a re-solicit
  comes only after "no copy". R1 stays: a strand is less bad than a second holder. Before R1, rule E-1 took the thing
  back into the source, and its law moved it on. THE END OF R1'S WAIT is a design item of 2d (item 10). The
  candidates (NOT RULED, NOT BUILT): (a) the re-ship of a frozen copy ships without the two re-checks, so the
  destination's own scan decides (where the frozen place lies outside, the thing goes back out through the
  destination: one holder at each tick, no new data); (b) the retire carries the proof's outcome, so "ended" gives the
  copy back to its source (new data: an SL6 ask). The abandon is not an end: it drops the copy as a counted loss.
  Example: a crate falls from System 7's space into a planet's realm, and the planet's shard restarts before the
  promote. Some seconds later the saga re-solicits System 7. The planet moved on along its orbit, so the crate's
  frozen place is outside the planet's realm now. System 7 ships nothing at each re-solicit, and no realm holds the
  crate.
- THE SECOND HOLDER THAT R1 STOPS needs a real source and a real destination with a refused re-ship between two
  re-solicits. Each half is a unit gate (the tier table and G-ONE-ID), and the two together are NOT RUN as one run.
- THE GUARD'S LOSS ROUTE (item 1.1: a source's restart between two re-solicits, the saga that takes a2, the discard of
  a1) is read in the code and NOT RUN as one run. G-ONE-ID shows its cause (a second id at the destination) with
  messages that the test wrote, and G-END-AGAIN-KILL crosses only the guard's third case. Only E-3 again ran end to
  end.

**8. What a crash loses, and the cost (PH35).** No change to what a crash loses (§3.62 item 10): the copy of a re-ship
lives in RAM only, at the source and at the destination. The guard adds two lookups by key in the index by stay when a
batch comes again, with no walk and no write. R1 adds one read of the copy's tier at a refused re-solicit and writes
only a counter. No message at each tick, no store write and no pass over things, rows, sagas or children.
Example: a galaxy that holds 10 000 crates in flight pays two lookups for each batch that comes again, and nothing at
the other ticks.

**9. The final runs (RUN).**
- vd-sim's own tests: 849 tests; 839 PASS, 1 FAILED (G-LATE-8, for 2d) and 9 ignored (205.2 s). After clippy's named
  type (below), the adopt gates ran again: 7 PASS.
- vd-node's own tests: 229 PASS in one run.
- vd-tests, six files with `--no-fail-fast` (the first run stopped at the matrix's registered red, so four files did
  not run in it): `crossing_e2e` 7 PASS; `crossing_matrix_e2e` 14 PASS and M4 (f) FAILED as registered (§3.49);
  `p3_crash_matrix` 6 PASS; `p3_orch_kill` 7 PASS (G-END-AGAIN-KILL with them); `p3_transient` 13 PASS;
  `three_shard_round_trip_e2e` 3 PASS and G-COUNT FAILED with §3.63's numbers (the rows 6, 6, 0 and then 12, 12, 0;
  the tokens and their records 4 and then 8), as predicted until 2d and 2e.
- fmt: `cargo fmt` changed the review's new test code in two files (adopt.rs and p3_orch_kill.rs); the check then
  passed, and it passed again after the last edit.
- clippy with `-D warnings`: the first run found one complex return type in a new helper of adopt.rs, ★ NAMED for
  clippy (`SourceReading`). Then clean on vd-sim, vd-node, vd-wire and vd-harness (all targets) and on vd-tests
  (`--no-deps`).
- vd-harness's own tests: 98 PASS. vd-tests, the other 13 files (`--no-fail-fast`, the chord-error test skipped):
  each PASS except `frame_conversion_e2e`'s 2 registered reds (D-PHYS-1 (o)), with their messages unchanged (the
  chain's set holds `Planet(8)` too, and "0.99 of ticks lossy vs 0.99 clean"): `arrival_race_e2e` 6,
  `crate_isolation` 8, `crossing_nesting_e2e` 2, `crossing_same_node_e2e` 3, `frame_conversion_e2e` 16,
  `galaxy_adopt_measure` 1, `hull_crossing_e2e` 3, `p0_gates` 3, `p1_gates` 6, `p2_transfer_gates` 8,
  `realm_lifecycle_e2e` 12, `ship_flight_e2e` 1, `three_shard_round_trip_durable_e2e` 1. vd-wire: no change in this
  item, not run again.
- After the runs, two doc comments only (the refusal counter and the re-solicit's handler name (bbbb)); fmt and
  clippy on vd-sim's library pass again.
- NOT RUN: HR5's coverage (owed) and the cluster gates.

**10. Next: 2d** (D3, the limit on the rows), as §3.63 item 9. Its design list before D3 opens the row's window:
limits 11.1 and (b), and the end of R1's wait (item 7, (bbbb)).

### 3.65 PH49: slice 2's part 2d: the rows' life (D3) and the guards that it needs first: the design and the gates before the code (2026-12-17; ruling PH49; the track's decisions under PH30; NOT A RULING)

Not a ruling. PH49 says "proceed", and the item that the report named is 2d: D3, the limit on the rows (§3.59 D3; §3.60
item 1.3). §3.64 item 10 puts three items on 2d's list before D3 opens the row's window: limit 11.1, limit (b) and the
end of R1's wait ((bbbb)). This section is the design and the gates, written before any code of 2d. Each item is the
track's decision under PH30. Each fact is read in the code and NOT RUN, unless it says RUN. No item needs a new field or
a new wire arm (item 10). B74: targeted runs only.

**1. What a dropped row opens (read in the code, NOT RUN).** Today a shard keeps each row for its whole life, so in one
life a late copy of a step meets its row. D3 drops the rows. Then each step must answer a late copy from the state
alone. The steps that keep a row, and their answer with no row:
- the loose batch at a destination (step 11): D10 gives a late copy a new id, and the orchestrator discards it
  (G-LATE-7). Two limits stay: 11.1 (item 3) and (b) (item 4);
- the loose release, retire and abandon at a source, and the loose promote (step 12) and discard (step 17) at a
  destination: each acts on a copy by its batch or by its id, so a late copy finds no copy and changes nothing;
- the durable crossing (step 8) with no dot: it waits in `PendingCrossings` for an adopt that does not come (G-LATE-8;
  item 5);
- the durable promote and demote: D1 on the dot; with no dot each is a counted no-op;
- H1, A HULL'S ENVELOPE AFTER THE HULL LEFT (§3.61 item 5): no state guard. The realm holds no lease of the hull, so it
  adopts the hull again: a second holder;
- ★ H2, A RE-HOME AFTER ITS THING LEFT THE TARGET (found by this design): no state guard. `re_home_is_late` finds no dot
  and no lease, so `re_home_apply` restores the thing from its bytes again: a second holder, for a player and for a
  hull.

H1 and H2 are older than D3: a restart of the destination drops its rows today (the rows are in RAM). So their red tests
need no D3. Example: a re-home lands a player in System 7 at fence 4, and the player then crosses into the galaxy at
fence 5. System 7's shard restarts, and a copy of the re-home comes after that. Today System 7 restores the player from
the bytes, so the player exists in System 7 and in the galaxy.

**2. THE HEAD DECIDES A STEP THAT PLACES A THING (the cure of H1 and H2).** A hull's envelope and a re-home each carry
the fence of the directory's commit, and the orchestrator sends each one only after that commit (`saga.rs`:
`EmitCrossing` and `ReHomeAdopt` in the `CasWon` batch). So at a first delivery the directory names the receiver at the
step's fence, and at a late copy it names another node or a newer fence. The rule:
1. THE HEAD COMES RIGHT AFTER THE STEP. In the commit's batch, and at each re-send of the step, the orchestrator sends
   the subject's head (the existing `DirectoryReply::Head`, the record that its directory holds) to the receiver right
   after the hull's envelope and right after a re-home. One lane carries both (`MsgClass::Saga`), and a lane keeps its
   order (`sim::io::Transport` contract 3), so the head comes in the step's own delivery. A player's crossing does not
   get it: its dot is adopted only on its own grant from the head (`OpenInputSlot`, `HeadRead`, the grant), which is
   this rule already.
2. A placing step that meets no row and no state guard (D1) waits (`PlacingSteps`, keyed by its subject; the step with
   the larger fence stays). D1 reads the state when the step comes, before the head behind it, so a head never makes its
   own step look late.
3. A head of the subject decides its waiting step before the head does what it does today: a head that names this node
   at the step's fence applies the step (journaled and acknowledged, as today); a head at a newer fence, a head that
   names another node at the step's fence, or no record refuses it, counted (`placing_steps_refused`), with no row and
   no acknowledgement; a head at an older fence leaves it waiting.
4. A step that still waits at the end of its drain asks for the head (`DirectoryOp::HeadRead`). A step that waits W
   ticks leaves, counted (`placing_steps_waited_out`). A live saga sends its step again.

★ CORRECTED before any code (2026-12-17): the first form sent the head BEFORE the step, and the receiver kept each head
to the end of the next tick (`KnownHeads`). But a head does what a head does today as it comes. At a realm that holds a
copy of the hull re-planted from its file (F1b's boot window, before the realm's own head read is answered), a head
before the envelope gives the realm the lease at the step's fence (`resolve_exterior_head`), and D1 then refuses the
envelope as late: the stale copy stays, and the hull's true state is lost. With the head after the step, D1 reads the
realm's state first. `KnownHeads` is deleted: after this correction it saves only one head read, after a head that comes
before its step.

Cost: one head for each hull crossing and each re-home, and a head read only where the head did not come in the step's
delivery (a lost or reordered head, a restart). No pass. Crash: a restarted shard loses `PlacingSteps` (RAM); a late
copy there waits for a head read, and a live saga sends its step again. THE LIMITS (registered, NOT RUN): (1) a late
copy of a step and a late copy of its head that come together, in that order, still place the thing. Both copies must
come late, one after the other. A mesh that loses messages (today's) sends no such copies; a fabric that sends a message
twice makes the pair only by chance. (2) A fabric that puts a head before its step (the test fabric can) brings back the
corrected fault, only in F1b's boot window. Example: a copy of a hull's envelope into System 7 at fence 7 comes after
the hull left for the galaxy at fence 9. System 7 asks for the hull's head, which names the galaxy at fence 9, so System
7 refuses the envelope, and the hull flies on in the galaxy only.

**3. LIMIT 11.1: A THING THAT COMES BACK MEETS A LATE COPY.** Today an item that meets an `Arriving` copy of another
batch is refused (D1), and its batch is kept with no item (E-3). Where the waiting copy is the late one, the saga then
promotes the kept batch and retires the source's copy, so the thing is lost with no count. Of the two hand-overs one is
late, because a source starts a hand-over only for a thing that it holds. The cure:
1. such an item waits: its batch is not applied (no row, no copy, no acknowledgement), counted
   (`transient_items_waited`);
2. its saga waits in `AwaitAdopt`. The timeout there sends D5's re-solicit (★ MOVED from 2f into 2d; it replaces the old
   probe `ReSolicitBatch`, which a live source answers with nothing; the new arm is also a send to the source, so it
   keeps the probe's part for a dead source). The source ships the batch again (`re_ship_items`);
3. the late copy's acknowledgement brings its discard (no saga), so the next delivery lands;
4. where the waiting copy is the current one, the late batch has no saga, so nothing sends it again.

Example: a late copy of a crate's old batch waits in the galaxy as (B1, a1), and the crate comes back from System 7 in
B2. The galaxy does not apply B2. The orchestrator discards (B1, a1), and at B2's next timeout System 7 ships B2 again;
the galaxy adopts it.

**4. LIMIT (b): A HAND-OVER'S ROWS OUTLIVE ITS COPIES HERE.** When a hand-over's rows come due, an `Arriving` copy of
its batch or a kept batch of it that lives here keeps them: its queue entry comes again at that tick (one lookup by stay
and one in the kept set; no walk). So one batch never gets two ids in turn at one shard.

**5. D3, THE ROWS' LIFE (§3.59's D3), with these choices:**
1. a step of a hand-over at this shard is each `journal_step` and each `is_applied` of it (a redelivery is a step), so a
   live saga's re-drive keeps its rows;
2. one queue in the order of the ticks, with an entry (tick, hand-over) for each step; an entry whose hand-over has a
   newer step is passed over (one lookup). Each tick drops the rows of the due hand-overs (a range of the set by
   hand-over);
3. W = 32 × the saga's re-drive period: 256 ticks at the defaults, about 5 s at 50 Hz, so a step that is lost 31 times
   in a row still meets its row. One value in `StubConfig`, derived as `request_ttl_ticks` is (no literal);
4. the discard's rows and its poison (step 11) are in the same queue;
5. a crossing that waits for its dot (`PendingCrossings`) leaves W ticks after it came, counted (`crossings_waited_out`;
   G-LATE-8), and `PlacingSteps` (item 2) leaves the same way.

Cost: one queue entry for each step; each tick a pass over the due entries only; no walk over the rows, the things, the
sagas or the children. A shard keeps about W ticks of rows.

**6. THE END OF R1'S WAIT ((bbbb)), candidate (a).** A re-ship of a copy that the hand-over shipped (`Held { Some(B) }`
or `Departing { B }`) converts its pose without the exit and entry re-checks. The destination's own scan then decides
where the thing goes next, with one holder at each tick. A conversion that cannot run (no head book at its instant)
still ships nothing (R1); the book's next instant ends that wait. Candidate (b), the retire with the proof's outcome,
needs a new field, so it is refused. Example: a crate falls from System 7's space into a planet's realm, and the
planet's shard restarts before the promote. The planet moves on along its orbit. At the re-solicit System 7 ships the
crate at its frozen place, now outside the planet's realm. The planet adopts it; after the promote, its scan hands the
crate up into System 7. ★ ADDED before the run (PH1 and PH16): for those ticks the planet's law steps a thing that
lies outside the planet's region. Only the planet's own pull acts on it, so the error is the parent's pull that is not
counted, the same kind as PH16's step at an edge, for more ticks. It ends at the scan's hand-over. Registered, not
measured.

**7. The gates (each prediction is written before its run).**
- G-PLACE-HULL (vd-sim; a star system's and a planet's shard kind; H1): a realm with no row and no lease of a hull gets
  the hull's envelope at fence 7, and after it the hull's head (i) at fence 9 on another node, (ii) at fence 7 on this
  node, (iii) none, (iv) at fence 6 on this node. Required: (i) no adoption, no row, no acknowledgement,
  `placing_steps_refused` 1; (ii) the hull adopted and acknowledged once; (iii) and (iv) a head read sent, and the step
  waits (nothing adopted, nothing acknowledged). Predicted on today's code: (i), (iii) and (iv) FAIL (the hull is
  adopted and acknowledged at once; in (i) the head then drops only the lease); (ii) PASS (a gate that the rule must
  keep).
- G-PLACE-REHOME (vd-sim; both kinds; H2): a target with no row and no dot gets a player's re-home at fence 4, and in a
  second run a hull's re-home, each with a head after it as in G-PLACE-HULL (i) to (iv). Predicted on today's code: (i),
  (iii) and (iv) FAIL (the thing is restored and acknowledged at once); (ii) PASS.
- G-PLACE-WAIT (vd-sim): a placing step with no head leaves after W ticks, counted. A gate of a new set (no red run).
- ★ G-PLACE-STALE (vd-sim; both kinds; the correction): a realm that holds a copy of the hull re-planted from its file,
  with no lease (F1b's boot window), gets the envelope at fence 9 and then the head at fence 9 that names it. Required:
  the hull is adopted from the envelope (its place and motion the envelope's, its lease at fence 9), acknowledged once.
  Predicted on today's code: PASS (today the envelope adopts at once); after the build: PASS. Its control, the head
  BEFORE the envelope, is predicted to FAIL after the build (the envelope refused as late, the copy's place kept): the
  reason for the correction. ★ ADDED before the run: the control FAILS on today's code too (D1 since PH48 refuses the
  envelope once the head gives the lease). Its test asserts the failure's readings, so it stays green while the fault
  shows, and it pins the limit (2) of item 2.
- G-HEAD-PUSH (vd-node): a hull's exterior walk and a re-home send the subject's head right after the step, in the
  commit's batch and at each re-send. Predicted on today's code: FAILS (no head is sent). ★ ADDED before the run (its
  cases): (a) the exterior walk's commit through the whole path: the destination gets the envelope, then the head that
  names it at the new fence; (b) the promote's timeout: the envelope, the head, then the promote; (c) the re-home's
  commit: the re-home, then the head that names the target; (d) the re-home's timeout: the re-home and the head again;
  (e) a player's envelope at the promote's timeout: the envelope and the promote, and no head. (a) to (d) are predicted
  to FAIL today; (e) is predicted to PASS today and after the build.
- G-COMEBACK (vd-sim; both kinds; 11.1): a destination holds (B1, a1) of a crate as `Arriving`, and batch B2 brings the
  crate. Required: no row for B2, no acknowledgement, `transient_items_waited` 1; after the discard of (B1, a1) and B2's
  next delivery, the crate is `Arriving` under B2 and acknowledged. Predicted on today's code: FAILS at its first assert
  (B2 is kept with no item and acknowledged).
- G-ADOPT-RESOLICIT (vd-sim's saga and vd-node): a saga in `AwaitAdopt` sends D5's re-solicit at its timeout. Predicted
  on today's code: FAILS (it sends `ReSolicitBatch`).
- G-STRAND (vd-sim; both kinds; (bbbb)): a source holds a crate as `Departing { B }` at a frozen place that its
  destination's region no longer holds (the entry re-check refuses). At a re-solicit, required: the batch ships the
  crate at the converted place; `transient_re_solicits_refused` 0. Predicted on today's code: FAILS (nothing ships;
  refused 1). ★ CORRECTED before the run: the rig is G-EXIT-3's, so its re-check is the exit's (the frozen place lies
  inside the source's own realm again). One flag (`stale_exit_check`) controls the exit's and the entry's re-check, so
  the exit's refusal stands for the entry's. G-EXIT-3's item 4 (R1 in the same rig) is CORRECTED at the build into R1's
  other cause, a missing head book.
- G-ROWS-DROP (vd-sim): a hand-over's rows stay W − 1 ticks after its last step and are gone at W; a step at tick t + k
  keeps them to t + k + W. A gate of a new property (no red run); its control (no drop) FAILS.
- G-TWO-IDS (vd-sim; (b)): a batch's rows come due while its `Arriving` copy waits, and a copy of the batch comes.
  Required: it takes the waiting copy's id. A gate of a new property; its control (rule 4 off) is predicted to FAIL with
  two ids.
- G-LATE-8 and G-COUNT's rows: predicted to PASS after D3 (G-COUNT's tokens stay red for 2e).
- The older tests that give a rig a hull's envelope or a re-home with no head: predicted to FAIL after item 2, each
  ★ CORRECTED with the head that its commit sends (listed at the build).
- After the build: G-IDENTICAL for each rule, and the crossing matrix with the coast check (T1–T6) on its hull and
  re-home cells. Their bounds do not change.

**8. What a crash loses, and the cost (PH35).** No crash loses more than today. A restarted shard loses its rows, its
queue, `PlacingSteps` and `PendingCrossings` (RAM, as today); the guards answer each late copy, and a live saga sends
its step again. The cost: one queue entry for each step, and each tick a pass over the due entries; one head for each
hull crossing and each re-home; a re-solicit only at an `AwaitAdopt` timeout. No pass over the things, the rows, the
sagas or the children.

**9. The order.** 2d-1: the red runs of G-PLACE-HULL, G-PLACE-REHOME, G-HEAD-PUSH, G-COMEBACK, G-ADOPT-RESOLICIT and
G-STRAND on today's code, with G-PLACE-STALE's run; then items 2, 3 and 6 with their gates and the older tests. 2d-2:
items 4 and 5 (D3) with G-ROWS-DROP, G-TWO-IDS, G-LATE-8 and G-COUNT's rows. Then the targeted runs (vd-sim, vd-node,
vd-harness and the 19 files of vd-tests) and the records.

**10. SL6.** No new field and no new arm. The head is the existing reply with the record that the receiver gets when it
asks; the commit only sends it right after the step. D5's arm (PH47) is sent at one more phase. The batch arm is the
existing one.

### 3.66 PH49: slice 2's part 2d-1: the red runs on today's code (2026-12-17; ruling PH49; the track's decision under PH30)

NOT A RULING. The gates of §3.65 item 7 ran on `2890088d` with this change's tests, before any code of the build. Each
prediction was written before its run. Every reading below agrees with its prediction.

1. G-PLACE-HULL (vd-sim; the test stops at its first shard kind, a star system's): FAILED as predicted. The readings
   are (adoptions, the place along x, the lease, acknowledged, the row, refused, a head read):
   - (i) the head at fence 9 on another node: (1, 300 m, none, yes, yes, 0, no). The hull is adopted and acknowledged
     at once, and then the head removes only the lease;
   - (ii) the head at fence 7 on this node: (1, 300 m, fence 7, yes, yes, 0, no), as required;
   - (iii) no head: (1, 300 m, fence 7, yes, yes, 0, no);
   - (iv) the head at fence 6 on this node: (1, 300 m, fence 6, yes, yes, 0, no). ★ FOUND: an older head lowers a
     held lease (fence 7 → 6).
2. G-PLACE-REHOME: FAILED as predicted. The player: each case restores the player at once (owned at fence 4,
   acknowledged, its row kept); (ii) as required. The hull: the readings of G-PLACE-HULL, at 900 m.
3. G-PLACE-STALE: PASS as predicted. Its control shows the fault on today's code, as predicted: the copy stays at
   300 m, the lease at fence 9, the envelope is acknowledged as late, and the adoptions stay at 1.
4. G-HEAD-PUSH (vd-node): (a) FAILED as predicted (the destination gets the envelope alone; the required head names it
   at fence 2); (c) FAILED as predicted (the target gets the re-home alone); (e) PASS as predicted. (b) and (d) did not
   run (each test stops at its first failed assert).
5. G-COMEBACK: FAILED at its first assert, as predicted. At B2's first delivery the destination keeps B2 with no item,
   acknowledges it with a new adopt id and journals it. The discard of (B1, a1) then removes the crate. At B2's next
   delivery the destination acknowledges B2 again. At the end no copy of the crate is held. ★ This is the loss that
   limit 11.1 cures: the orchestrator promotes the empty B2, and System 7 releases the crate.
6. G-ADOPT-RESOLICIT: FAILED as predicted, in vd-sim's saga (`EmitReSolicit`) and in vd-node (`ReSolicitBatch` at
   fence 2).
7. G-STRAND: FAILED as predicted (nothing ships, the copy stays `Departing`, refused 1).
8. A defect of the test, CORRECTED before the build: G-PLACE-REHOME's first run stopped in a test helper, because the
   shard also sends the orchestrator a message of another type at a re-home, which does not decode as a flow. The new
   gates read the flows as the older re-home tests do (`saga_ack_to_orch`: a message that does not decode is passed
   over). G-PLACE-HULL and G-PLACE-REHOME now compare their four cases in one assert, so a red run shows every reading.

REGISTERED, NOT CURED by 2d: (iv)'s lowered lease. A head that names this node sets the hull's lease at the head's
fence, also when the head is older than the held lease. On the orchestrator's FIFO lane each head is the directory's
record at its sending, so an older head after a newer one needs a fabric that reorders. A rule that keeps the larger
fence would conflict with D-PHYS-1 (jj) (the fence starts again after a revoke). Its cost after D3: example, the galaxy
holds a hull at fence 7, and a reordered head at fence 6 lowers its lease. When the hand-over's rows are gone, a late
copy of its envelope at fence 7 passes the state guard and waits; the next head names the galaxy at fence 7 and applies
it, and the hull goes back to the envelope's place. It needs a reordered head and a late copy past W, both on a lane
that the transport's contract 3 keeps in order.

### 3.67 PH49: slice 2's part 2d-1: the build, its choices and its new gates (2026-12-17; ruling PH49; the track's decisions under PH30; NOT A RULING)

NOT A RULING. §3.65 items 2, 3 and 6 are built. This section states the choices that the build made, the older tests
that it corrected, and the new gates. Each prediction below was written before its run; the readings are in item 5.

**1. What was built.**
- vd-sim: `stub/placing.rs`, the book of steps that wait for their head (`PlacingSteps`), the head's verdict, the asks
  and the wait-out; the two landing paths (`exterior::adopt_exterior`, `saga_arms::on_re_home`) wait there where the
  step has no row and no state guard; each head decides its waiting step before it does what it did before.
- vd-sim: limit 11.1 in `transient::adopt_transient_batch`; (bbbb)'s end in `transient::re_ship_items`; the saga's
  `AwaitAdopt` timeout sends D5's re-solicit.
- vd-node: `crossing::push_head_after` sends the subject's head right after a hull's envelope and after a re-home, in
  the commit's batch and at each re-send.
- W is one value, `rows_life_ticks` (32 re-drive periods, 256 ticks at the defaults). Both launchers state it to each
  shard (`VD_ROWS_LIFE_TICKS`); 0 disarms it, in the unit rigs only.

**2. The choices that the build made (each is the track's decision under PH30).**
1. One generic call decides at each head, whatever the key names. So a re-home whose key names no thing waits too, and
   then gets its old answer (`re_home_no_entity`).
2. An envelope's pose is placed in this realm's frame when the envelope comes, as before, and waits placed. A re-home
   waits as its command, and its landing places it, as before.
3. A decided step goes through the same landing path again, so the row and the state guard are read again there.
4. A re-home that its head applies after the shard lost its realm's lease leaves, counted (`re_home_without_realm`), as
   at its arrival. A live saga sends it again.
5. The head's lock (`in_transfer`) is not read, as before.
6. The shard asks once in a drain for each subject whose step came in that drain and still waits.

**3. ★ FOUND BY READING THE BUILD, before its gate's first run: A STEP IS ITS HAND-OVER AND ITS FENCE.** The book's
first form took a step for a second delivery when its hand-over was the same. But a saga's re-home keeps the saga's id,
and a second re-home of the same saga has a newer fence. Example: the galaxy's shard dies after a hull's commit; the
saga re-homes the hull to System 7 at fence 8, and the head is lost; the orchestrator loses contact with System 7 and
re-homes the hull at fence 9, again to System 7 when the contact is back. If System 7 still waits with the step at fence
8, the first form keeps the old step and drops the new one. The head at fence 9 then refuses the old step, so the hull
lands only at the saga's next re-send. The cure: a second delivery has the same hand-over and the same fence.
G-PLACE-BOOK d is its red test.

**4. The new gates (each prediction is written before its run).**
- G-PLACE-WAIT (vd-sim; both kinds; a hull's envelope and a player's re-home): a step with no head comes at the local
  tick 10, with W = 256. Required: it waits at tick 265, and at tick 266 it is gone, counted once
  (`placing_steps_waited_out`), with nothing landed, no row and no acknowledgement. The shard asks for the head at tick
  10, and not at tick 11. The step comes again at tick 267 with its head, and it lands. With W = 0 the step still waits
  at tick 2 570. Predicted: PASS.
- G-PLACE-BOOK (vd-sim; the book alone): (a) the same step again keeps the wait and its start; (b) a step at a smaller
  fence is refused, counted, and the waiting one stays; (c) a step of another hand-over at a larger fence takes the
  place, the old one is counted as refused, and its wait starts again; (d) the same hand-over at a larger fence takes
  the place too. Predicted on the book's first form: (a) to (c) PASS, (d) FAILS. After the cure: PASS.
- G-PLACE-VERDICT (vd-sim): the verdict's cases for a step at fence 7: no record, fence 9 on this node, fence 9 on
  another node and fence 7 on another node refuse it; fence 7 on this node applies it; fence 6 on either node leaves it
  waiting. Predicted: PASS.
- G-PLACE-LEASE (vd-sim; both kinds): a player's re-home waits, the shard loses its realm's lease, and the head names
  this shard at the re-home's fence. Required: nothing lands, no acknowledgement, `re_home_without_realm` 1, and the
  book is empty. Predicted: PASS.
- The fences of `tests/tests/crate_isolation.rs`: `stub/placing.rs` joins the three lists of crossing modules that may
  not name a realm's own position, the law, or a kind of thing. Predicted: PASS.

**5. The readings (2026-12-17; targeted runs, B74).**
1. The gates of §3.65 after the build: G-PLACE-HULL, G-PLACE-REHOME, G-PLACE-STALE with its control, G-HEAD-PUSH (a) to
   (e), G-COMEBACK, G-ADOPT-RESOLICIT and G-STRAND PASS.
2. G-PLACE-VERDICT, G-PLACE-LEASE and the fences PASS at their first run. G-PLACE-WAIT's first run stopped in a test
   helper (it took the subject's entity from the key, and a `Ship` key gives none there), CORRECTED; then it PASSES.
3. ★ G-PLACE-BOOK FAILED at (d) on the book's first form, as predicted: the step at fence 7 waits, 0 refused, its wait
   from tick 10; the required reading is the step at fence 9, 1 refused, its wait from tick 20. (a) to (c) read as
   required. After the cure of item 3 it PASSES. ★ ADDED with the cure, before its run: (e) the same hand-over at a
   smaller fence is refused, counted, and the waiting step stays.
4. The older tests that this build corrected, each ★ CORRECTED in its text, as §3.65 item 7 predicted:
   - with the head that their commit sends: `handoff.rs` 4, `containment.rs` 2, `crossing.rs` 1, `late.rs` G-LATE-4,
     G-D1-HULL and G-D1-REHOME, `kinds.rs` G-REHOME-RESTORE a, b, c, d and G-HULL-REHOME e, f, g, and
     `walker/seam.rs` G-REHOME-RESTORE f, g;
   - `adopt.rs`: G-EXIT-3 item 4 (R1's other cause, a missing head book) and the table of the re-solicit (its case 4 in
     two parts: the exit's refusal ships, the missing head book does not);
   - vd-node: two tests of the old probe at `AwaitAdopt`, which is D5's re-solicit now.
5. The whole runs of the changed crates: vd-sim's library 851 PASS, G-LATE-8 FAILED as predicted (2d-2), 9 ignored;
   vd-node's library 233 PASS; vd-harness's library 98 PASS.
6. vd-tests (20 files and the library; the chord-error test skipped, as before): the crossing matrix 14 PASS, with the
   coast check's bounds unchanged. The reds are the known ones, with unchanged messages: M4 (f) (the seam that left),
   the 2 registered tests of `frame_conversion_e2e`, and G-COUNT for 2d-2 and 2e (6 rows at each shard after two round
   trips, 12 after four; 4 and 8 go-tokens).
7. `cargo fmt` clean; clippy with `-D warnings` clean on vd-sim, vd-node, vd-harness and vd-tests. vd-bins shows one
   lint, in `disk_cache.rs:158`, a file that this track does not touch.
8. NOT RUN: vd-bins' own tests, HR5's coverage, the cluster gates (B74; they are owed).

### 3.68 PH49: slice 2's part 2d-2: the rows' life (D3): the design corrected and the gates before the code (2026-12-17; ruling PH49; the track's decisions under PH30; NOT A RULING)

NOT A RULING. §3.65 items 4 and 5 are the first design of this part. A reading of the code before the build found faults
in that design and one older fault beside it. This section corrects them and states the gates. It is written before any
code of 2d-2. Each item is the track's decision under PH30. Each fact is read in the code and NOT RUN, unless it says
RUN. No item needs a new field or a new arm. B74: targeted runs only.

**1. ★ CORRECTED: THE ROWS' LIFE COUNTS FROM THE LAST NEW ROW (it replaces §3.65 item 5.1).** The first form renewed the
life at each step, a redelivery too. Then a live saga that sends its step again in each period keeps the row for ever.
Where the row is what stops the step, the hand-over never ends. Example: the galaxy adopts a crate, and then loses its
realm's lease for some seconds. It drops the waiting copy and keeps the batch's row. The saga asks System 7 again in
each period, and System 7 ships the crate again. The row says "applied", so the galaxy sends nothing (§3.63 item 6,
limit (a)). With a renewal at each delivery this never ends. With the corrected rule the row leaves W ticks after the
adopt, and the next delivery lands the crate. The rule:
1. all rows of one hand-over at one shard leave together;
2. their life counts from the last step that made a new row there. A redelivery and a probe (`is_applied`) change
   nothing;
3. a life starts at the end of the drain that wrote the row. So no row can leave too early.

**2. The three books share one rule.** A row, a crossing that waits for its dot and a placing step that waits for its
head each leave W ticks after their start. One helper holds the starts (`stub/lives.rs`, `Lives`): the start of each
key, and the same starts in the order of the ticks. Each drain reads the due entries only. The book of §3.67 takes the
helper in place of its own index (HR3).

**3. ★ CORRECTED: THE LOOSE ADOPT READS THE STATE FIRST (it replaces §3.65 item 4).** The first form kept a row alive
while a copy of its batch lives here. That needs two lookups at each due entry, and a kept row brings back the wait of
item 1. The corrected form lets the row leave, and the adopt answers from the state, so it gives the same result with
its row and without it:
1. a copy of this batch waits here as `Arriving`, or the batch is kept here: its id goes again. Nothing lands, and
   nothing new is kept;
2. the shard holds the thing in this batch's stay (held, leaving or at rest): an item changes nothing and gets no
   answer, as today (G-LATE-1). A batch with no item is kept at its first delivery, as today, because the source and the
   destination can be one shard (E-1 and E-2 give the thing this batch's id there);
3. the shard holds nothing of this batch: at a first delivery the item lands or the batch is kept (E-3); at a
   redelivery a batch with no item is kept again, and a batch with an item gets no answer.
So one batch never gets two ids at one shard, also after its row left. ★ Two faults of the first draft of this rule,
found by reading before any code: it kept nothing in case 2, so a hand-over inside one shard that moves no thing would
wait without end; and it let an item land beside a kept batch, so one batch had two ids.

**4. ★ CORRECTED: A CROSSING THAT WAITS FOR ITS DOT (`PendingCrossings`, §3.65 item 5.5).** Today the book takes each
delivery in place of the one that waits. So a late copy of an older crossing takes the place of the newer one. The rule
is the one of the placing steps (§3.67 item 2):
1. the same crossing again (the same hand-over at the same fence) keeps its wait and its start;
2. an older fence never takes the place of a newer one: refused, counted (`crossings_stale`);
3. another crossing at an equal or newer fence takes the place, and its wait starts (`crossings_buffered`). ★ ADDED
   before the code: the crossing that gives its place is counted as refused (`crossings_stale`), as a placing step is;
4. a crossing that waits W ticks leaves, counted (`crossings_waited_out`).
★ CORRECTED: the claim that a live crossing never leaves is wrong. In `Demoting` the saga sends only the Demote again.
So a crossing can leave there. Then the first timeout of `Promoting` sends the crossing and the Promote again, and the
player lands: the cost is one re-drive period (8 ticks).

**5. ★ FOUND BY READING: A LATE REQUEST STARTS A FINISHED CROSSING AGAIN (older than D3; the cure joins this part).**
For a loose thing this is (lll). For a player and a hull it is not registered before. The orchestrator takes a crossing
request of a player, reads who holds the player now, and starts a crossing. It does not compare the request's fence with
the directory's. Example: a player goes from System 7 into the galaxy and comes back. A late copy of the first request
comes, at fence 1; the directory names System 7 at fence 3. The orchestrator starts the first crossing again, with the
first id, from System 7 to the galaxy. A hull's request has one more check (the sender must hold the hull), and a hull
that came back passes it. In one life the galaxy still holds the first crossing's rows, so it acknowledges the crossing
and the Promote and does nothing: no shard holds the player whole until the rows leave. THE GUARD (D1 at the request):
a durable request at a fence older than its subject's head is late. It starts nothing and is counted
(`crossing_request_late`). No new data: the request carries its fence today. ★ ADDED after a review, before any code: a
wrong refusal would not heal (no reply; the source's latch keeps its fence), so the guard needs this fact: THE HOLDER'S
FENCE IS THE HEAD'S FENCE. The evidence, read in the code:
1. in the directory only the two commits of a saga (the crossing's and the re-home's) raise a player's or a hull's
   fence. A shard asks a grant of such a key at the first fence only, which raises nothing, and no program of the game
   sends the abort that raises a fence (`AbortCas`);
2. the new holder takes the commit's fence with the thing: a player from the Promote or the re-home, a hull from the
   envelope or the re-home. After a login or a restart the holder takes it from the directory's own reply;
3. a source's latch repeats its request at the fence of that request. The Demote clears the latch, and a saga starts a
   re-home only after its Demote. The lane keeps its order, so no newer fence meets an older latch;
4. the one lag is §3.66's lowered lease (a head that a fabric reorders). There the guard refuses the hull's request and
   the hull stays whole at its parent. Today the orchestrator starts the crossing under an old id, the destination's
   rows say "applied", and no realm holds the hull.
   ★ CORRECTED after the build (§3.70 item 8): in that lag the hull stays at its parent and cannot leave it. So the
   refusal of a hull's late request now answers its sender with the hull's head, and the parent's next attempt crosses.
   A player's late request gets no answer: a head changes only a dot that is not granted yet.
The handler's doc says that the head may be newer than the request "by design"; that is the late case, and it is
corrected with the guard. G-RETIRED shows the fact on real crossings: a shard that got the thing back asks again, and no
request is refused before the late copies come.

**6. THE INPUT SLOT KEEPS NO LIFE.** `PendingInputSlots` waits for the same adopt as a crossing. But the gateway sends
the slot once, so a slot that leaves strands a live adopt. It stays as it is, registered; its doc names the reason.

**7. The end of the drain.** `process_inbound` ends the three books in one place, after the staged berths are written:
the rows, the crossings that wait, the placing steps that wait. W is `rows_life_ticks` (§3.67); 0 disarms it (unit rigs
only).

**8. What a late copy does after its rows left (read in the code; G-RETIRED runs it).**
- a late release, retire, abandon or old discard finds no copy of its batch and changes nothing; a late Demote and a
  late Promote meet D1 on the dot, or no dot;
- ★ ADDED before G-RETIRED's run: a late flush sends the thing's place to the orchestrator, which has no saga for it and
  drops it. A player keeps its own push, unless another crossing of it is in flight. A hull loses its push: item 12;
- a late batch lands as an uncounted copy with a new id, and its acknowledgement brings the discard of that copy (D10);
- a late player's crossing meets D1 on a dot, or waits W ticks and leaves; a late envelope and a late re-home wait for
  their head and are refused (§3.65 item 2); a late durable request meets item 5's guard;
- a late loose request starts its saga again ((lll)). Its grant is refused, the re-solicit of `AwaitAdopt` brings the
  batch with no item, and the saga ends. No thing moves.

**9. THE LIMITS (registered; read in the code, NOT RUN).**
1. THE LATE PAIR OF A LOOSE THING: a late copy of an ended hand-over's request and a late copy of its batch come within
   about one re-drive period, and the thing left the destination before. The request starts the saga again, the batch
   lands there, and the saga promotes that copy: a second holder. The mesh keeps a lane's order and refuses a second
   delivery in one life of the receiver. So the pair needs a restart of the orchestrator and of the destination, and the
   two transport acknowledgements lost through the whole hand-over. D3 does not bring it: a restart of the destination
   drops its rows today. The cure needs a word on the release's proof (what the source held), which is new data;
2. a player's crossing or a hull's that waits longer than W between its steps is sent again by its saga (item 4);
3. statistics only: a Promote of a hull after W counts `exterior_promotes` twice, and an old discard after W that meets
   a late copy counts one loss twice;
4. the limit (xxx) of D1 gets a wider window: after W a late batch of an older stay can take the place of a `Departing`
   copy for one round trip. No thing is lost or doubled;
5. the gateway's own messages are not in G-RETIRED (§3.59 D9);
6. after a revoke a key's fence starts again at 1 (D-PHYS-1 (jj)). So a late request of the key's older life carries a
   larger fence and passes item 5's guard. A player's old session has no record, so its request starts nothing; a hull's
   needs a revoke of the hull's own key.
7. ★ ADDED with item 12: a source that restarts between a hull's request and its flush has lost its latch (RAM). The
   flush still sends the hull's place, as today, and nothing holds the hull there. So the pilot's push of the few ticks
   up to the Demote is lost at the new parent, and the picture steps back. Example: at the rated 100 m/s² over 8 ticks
   of 0.02 s the step is about 1.3 m. The same comes where the source gave its crossing up (its re-drives are spent) and
   the orchestrator's saga still lives: the orchestrator was down for longer than that. A player has both cases today.

**10. The gates (each prediction is written before its run; the vd-sim gates run on both shard kinds).**
- G-ROWS-DROP (vd-sim): (a) the journal alone, W = 256: two rows of one hand-over written at the local tick 10 are there
  at tick 265 and gone at 266; a new row at tick 100 keeps both to 356; a redelivery at tick 200 changes nothing; a
  second hand-over keeps its own life; W = 0 drops nothing. (b) through a shard: a crate's batch at tick 10 leaves one
  row at 265 and none at 266. A gate of a new property (no red run); its control (no drop) FAILS.
- G-TWO-IDS (vd-sim): the rows are gone (an empty journal), and batch B comes, where the shard holds: (a) a copy (B, a1)
  that waits, B with its item; (b) the same, B with no item; (c) B kept as a1, B with no item; (d) B kept as a1, B with
  its item; (e) the thing in the stay B that this shard gave it (E-1), B with no item for the first time; (f) the thing
  held in the stay B, B with its item; ★ ADDED after the review: (g) the thing held in another stay, B with its item.
  Required: (a) to (d) a1 is acknowledged and nothing else changes; (e) B is kept and acknowledged; (f) nothing is sent
  and nothing changes; (g) the item is refused and counted, and B is kept and acknowledged, as today (E-3: a counted
  refusal ends its hand-over). Predicted on today's code: (a), (e), (f) and (g) PASS; (b), (c) and (d) FAIL with a
  second id. Two controls at the build: the first draft of item 3 FAILS (d) and (e).
- G-SELF-FENCE-BACK (vd-sim; item 1): a destination adopts (B, a1) at the local tick 10 and loses its copies at tick 12
  (the self-fence). B comes again with its item in each re-drive period. Required: nothing is sent up to tick 265; the
  first delivery after that lands with a new id and is acknowledged. Predicted on today's code: FAILS (nothing in 3 × W
  ticks). Its control after the build (the life renewed at each redelivery) FAILS in the same way.
- G-LATE-8 (vd-sim): ★ CORRECTED before its run: its rig states no W (0, disarmed) and its local tick does not move, so
  the gate could not pass after the build. The rig now states W = 256 and moves the local tick. (a) a crossing with no
  dot waits at tick 265 and is gone at 266, counted once; (b) the same crossing at tick 100 does not extend the wait;
  (c) an older crossing does not take the place of a newer one, counted; (d) a newer one takes the place, and its wait
  starts. Predicted on today's code: (a) and (c) FAIL.
  ★ CORRECTED before its run: each case reads the first tick with no waiting crossing, so (b) and (d) FAIL too (no
  crossing ever leaves today). ★ ADDED: the landing: the newer crossing lands after an older one came in its wait.
  Predicted on today's code: FAILS (the older one takes the place, and the adopt refuses it, so nothing lands).
- G-LATE-REQUEST (vd-node; item 5): (a) a player's request at fence 1 after its crossing committed (the head at fence 2
  on the destination); (b) the same request after the player came back (the head at fence 3 on the source); (c) a hull's
  request at fence 1 from its holder at fence 3. Required: no saga starts, counted once each. Predicted on today's code:
  FAIL (a saga starts in each). The requests at the head's fence start as before (the older tests).
- G-COUNT (vd-tests): its rows read nought at rest, and its tokens stay red for 2e.
- G-RETIRED (vd-tests; the in-process cluster, real crossings): a player by its stick, a loose thing by the law and a
  hull cross by the shipped path, each out of System 7 into the galaxy, back into System 7, and out again (★ CORRECTED
  after the review: the hull had another path, on which no shard that got it back asks again). The fabric keeps a copy
  of each message (a small addition to the harness). After a rest of W and a margin no shard holds a row, a waiting
  step or a kept batch, and no saga is live. Then each step of the three hand-overs comes again, one at a time, in its
  order. ★ CORRECTED after the review: the next copy waits for a condition and not for a time: no live saga, no
  `Arriving` copy and no kept batch in the cluster. A late request of the loose thing starts its saga again, and a copy
  of its batch in that saga's life is limit 1 of item 9: that pair is excluded here and NOT RUN. The player's stick
  changes all the time in both runs, so a step that only holds the player for one tick shows. Required:
  (i) one holder at each tick (T6);
  (ii) the thing's holder, place, motion and records at each tick are bit for bit those of a run with no late copy;
  (iii) no request is refused as late before the copies come;
  (iv) at the end no saga is live, and after another W no row is held.
  Predicted: on the build without item 5, the player's and the hull's runs FAIL at (ii) at the late request of a
  hand-over that left System 7; with item 5, all three PASS.
  ★ CORRECTED before its first run (item 12, and a reading of the orchestrator's check of the sender). The hull's run
  has a fourth hand-over before the three: its pilot boards it from System 7 by the suit, and the pilot's stick flies
  the hull. The hull's push changes all the time, so a held hull shows. The predictions, one run after the other:
  1. without item 5 and item 12: the player's run FAILS at (ii) at the copy of its first request. The hull's run FAILS
     at (ii) at the copy of the boarding's request, the first copy there. The loose thing's run PASSES;
  2. with item 5: the player's run PASSES. The hull's run FAILS at (ii) at the copy of the galaxy's flush of the hull
     (its second hand-over). The loose thing's run PASSES;
  3. with item 5 and item 12: all three PASS.
  The orchestrator refuses as late 3 requests of the player's run, 2 of the hull's (the boarding's and the galaxy's) and
  none of the loose thing's. The two requests that System 7 sent for the hull stop at today's check: the sender does not
  hold the hull (`exterior_request_unattested`, 2).
  ★ CORRECTED after its first run (the test's own flight; no claim and no tolerance changed). The hull's run FAILED at
  (iii): System 7 held two rows after the rest. The hull had stopped about 2 m past the seam. The pilot's push takes
  some ticks to come, so the hull drifted back at 0.3 m/s and crossed a fourth time in the rest. Now the pilot flies on
  to 100 m from System 7's centre and brakes the hull there.
- G-LATE-FLUSH (vd-sim; ★ ADDED with item 12; both shard kinds): (a) a realm holds a hull with no crossing in flight,
  and a copy of an older flush comes: the pilot's push still moves the hull, and the flush is counted. (b) The flush of
  the crossing in flight holds the hull, as today. (c) An abort of an older crossing frees nothing, and the abort of the
  crossing in flight frees the hull. (d) The local abort (its re-drives are spent) frees the hull. ★ ADDED before its
  run: (e) a player asked for a new crossing, and a copy of an older flush comes before its own flush: nothing holds the
  player, and the flush is counted; its own flush holds it. Predicted on today's code: (a), (c), (d) and (e) FAIL, and
  (b) PASSES. Two older tests send a flush with no crossing in flight at the source, and the shipped path never does
  that: `a_parent_flushes_its_hulls_exterior_verbatim_in_its_own_frame_and_freezes_its_drive` and G-SEAM-GAP 3. With the
  cure they must state the crossing in flight first. No other claim of the two changes.
- The older gates of 2c and 2d-1, the crossing matrix and the files of vd-tests read as in §3.67 item 5.

**11. What a crash loses, and the cost (PH35).** A crash loses the rows and their starts (RAM), as today, and the state
answers. The cost: at a new row one entry, at each drain a pass over the due entries; no walk over the rows, the things,
the sagas or the children. Example: 1 000 hand-overs a second over W = 5.12 s keep about 5 120 hand-overs, 15 000 rows,
about 1 MB in all shards together, against 570 MB an hour without the limit ((mmm)).

**12. ★ ADDED BEFORE G-RETIRED's RUN: A LATE FLUSH STOPS A HULL'S ENGINE (older than D3; the cure joins this part).**
Found by reading, then RUN red (§3.69). A flush asks the source for a thing's place and motion. From then on the source
holds the thing: its own push does not move it, so the place that went out stays true. A player's hold ends when none of
its crossings is in flight (S1.9 part 1). A hull's hold ends only with an abort, or when the hull leaves the realm. So a
late copy of a flush, at a realm that holds the hull again, takes the hull's engine away there: the hull coasts, and a
hull that rests on the ground cannot lift off. Example: a hull flies from the galaxy into System 7 and back into the
galaxy. A copy of the galaxy's flush comes. The pilot pushes the stick, and the hull does not answer until it leaves the
galaxy's realm. Three more faults of the same hold:
1. the source's local abort (its re-drives are spent) leaves the hull held;
2. an abort of an older crossing frees a hull that a newer crossing holds;
3. a late flush holds a player that asked for a newer crossing, before that crossing's own flush.

THE RULE, one for every thing: A HAND-OVER'S HOLD LASTS WHILE ITS CROSSING IS IN FLIGHT HERE. The source's latch names
that crossing (`RequestInFlight`).
1. a flush holds the thing, a player or a hull, only where the latch names the flush's own hand-over. In any other case
   the place goes out, as today, nothing holds the thing, and the flush is counted (`flushes_late`);
2. each abort that ends the latch frees the thing: the orchestrator's abort of that hand-over, and the local abort. An
   abort of another hand-over frees nothing.
No new field and no new arm. The cost: one lookup at a flush. Refused: no answer at all to a flush with no latch. A saga
that a tool starts has no latch at its source, and it needs the place.

### 3.69 PH49: slice 2's part 2d-2: the red runs on the code before the build (2026-12-17; NOT A RULING)

The tests of §3.68 item 10 that need no new code are written first and run on the code of 2d-1 (each reading RUN, on a
star system's and a planet's shard kind where a shard runs). The counter `crossing_request_late` is there already, and
nothing raises it. Each gate FAILED, and each reading is the predicted one:

| Gate | Required | Read |
|---|---|---|
| G-TWO-IDS (a), (e), (f), (g) | one id | as required |
| G-TWO-IDS (b) | a1 acknowledged, nothing kept | a1 and a second id, B kept with the second |
| G-TWO-IDS (c) | B kept as a1 | B kept with a second id |
| G-TWO-IDS (d) | B kept as a1, nothing lands | B kept as a1, and the crate lands with a second id |
| G-ROWS-DROP (b) | the row gone after tick 266 | the row never leaves (read to tick 400) |
| G-SELF-FENCE-BACK | the crate lands at tick 268 with a new id | nothing sent in 3 × W ticks |
| G-LATE-8 (a) to (d) | gone after tick 266, 266, 266 and 356 | no crossing leaves (read to tick 400) |
| G-LATE-8, the landing | the newer crossing lands | nothing lands |
| G-LATE-REQUEST (a), (b), (c) | no saga, counted once | one saga starts in each case, not counted |

★ ADDED: G-LATE-FLUSH (§3.68 item 12), on the code with the rows' life (items 1 to 4, 6 and 7) and without item 12's
cure. Each reading is the predicted one. A failed check stops at the first shard kind, the star system's:

| Case | Required | Read |
|---|---|---|
| (a) an older flush, no crossing in flight | the place goes out, the push moves the hull, counted | the hull is held, not counted: FAILED |
| (b) the flush of the crossing in flight | the hull is held | as required |
| (c) the abort of an older crossing | the hull stays held | the hull is free: FAILED |
| (d) the source's local abort | the hull is free | the hull stays held: FAILED |
| (e) an older flush, the player's new crossing in flight | nothing holds the player, counted | the player is held, not counted: FAILED |

### 3.70 PH49: slice 2's part 2d-2: the build, its controls and its runs (2026-12-17; ruling PH49; the track's decisions under PH30; NOT A RULING)

NOT A RULING. §3.68 is built: a hand-over's rows leave W ticks after the last new one, and the state answers a late
copy. Every reading here is RUN (targeted, B74).

**1. What was built.**
- vd-sim: `stub/lives.rs`, the one rule and the one index of a life, read by three books: the rows (`AppliedSteps`),
  the crossings that wait for their dot (`PendingCrossings`) and the placing steps that wait for their head
  (`PlacingSteps`). `process_inbound` ends the due entries at one place, after the drain.
- vd-sim: `transient::adopt_transient_batch` reads the state first and the row second (§3.68 item 3).
- vd-sim, THE HOLD'S RULE (§3.68 item 12): `RequestInFlight::names` is the one test. A flush holds a player or a hull
  only for the crossing in flight here; the shared abort body frees the hull, so both aborts do; each late flush is
  counted (`flushes_late`).
- vd-node, THE GUARD AT THE REQUEST (§3.68 item 5): both durable handlers refuse a request at a fence older than its
  subject's head, counted (`crossing_request_late`).
- vd-harness: the fabric keeps the messages of a class on request and sends a kept one again as its sender's own
  (`keep_sent`, `take_sent`, `send_again`); its own test passes.
- vd-tests: one census of what the shards and the orchestrator hold (`hand_over_sets`), read by G-COUNT and G-RETIRED.

**2. G-RETIRED, the three runs, each with its prediction of §3.68 item 10.** A player by its stick, a loose thing by the
law, and a hull that its pilot flies go out of System 7, back and out again. After a rest of W and 16 ticks no shard
holds a row, and no saga is live. Then every step of every hand-over comes a second time, one at a time, in its order:
45, 30 and 42 copies. A second flight with the same seed and no copy is the known answer, read bit for bit at each tick.

| Run | The player | The loose thing | The hull and its pilot |
|---|---|---|---|
| 1. without item 5 and item 12 | FAILED at (ii): the copy of System 7's first request | PASSED | FAILED at (ii): the copy of the boarding's request |
| 2. with item 5 | PASSED | PASSED | FAILED at (ii): the copy of the galaxy's flush of the hull |
| 3. with item 5 and item 12 | PASSED | PASSED | PASSED |

- The orchestrator refused 3 late requests of the player, none of the loose thing, and 2 of the hull's run; 2 more of
  the hull's run stopped at the check of the sender. Each count is the predicted one.
- The holder is one at each of 724, 706 and 712 ticks. The hull has one parent at each of 712 ticks.
- What run 1 shows in the game's terms: a player flew out of System 7, back and out again, and stands in the galaxy. The
  copy of the first request starts the first crossing again, and the player's stick stops for some ticks.
- What it does not show: the late pair of a loose thing (§3.68 item 9, limit 1; excluded by the gate's wait), the
  gateway's own messages (limit 5), and a late message of the directory (§3.66's lowered lease).
- ★ ADDED after the review, where the late copies ran: at a star system's shard (System 7) and at the galaxy's, in all
  three flights. The ship's shard gets the boarding's copies only, as the destination. No planet's shard takes part: its
  evidence is the unit gates of item 3, on a star system's and on a planet's shard kind.

**3. The gates of vd-sim and vd-node after the build.** Each one that FAILED in §3.69 PASSES: G-TWO-IDS, G-ROWS-DROP (a)
and (b), G-SELF-FENCE-BACK, G-LATE-8 (a) to (d) and its landing, G-LATE-REQUEST (a) to (c), G-LATE-FLUSH (a) to (e).
The controls, each a change of the code for one run, put back after it:
- one run with three changes: a redelivery renews the rows' life, so G-ROWS-DROP (a) and G-SELF-FENCE-BACK FAIL; the two
  faults of the first draft of §3.68 item 3 (an item lands beside a kept batch; a first batch with no item is not kept
  where the thing is held in its stay), so G-TWO-IDS (c), (d) and (e) FAIL;
- one run with no drop at all: G-ROWS-DROP (a) and (b) and G-SELF-FENCE-BACK FAIL;
- G-RETIRED's runs 1 and 2 are the controls of items 5 and 12, and §3.69's table is the control of each case.

**4. The older tests that this build corrected**, each ★ CORRECTED in its text. §3.68 item 10 named the two of item 12
before their run: `a_parent_flushes_its_hulls_exterior_verbatim_in_its_own_frame_and_freezes_its_drive` and G-SEAM-GAP 3
now state the crossing in flight first, as the shipped path always has it. No claim of the two changed.

**5. What a crash loses, and the cost (PH35).** No crash loses more than before. A shard that restarts loses the rows,
the two waits and the latches (RAM, as before); the state answers a late copy, and a live saga sends its step again. The
one new reading after a restart is limit 7: nothing holds a hull whose source lost its latch, so a push of some ticks is
lost at the new parent. The cost: one entry for each hand-over at a shard, a pass over the due entries at the end of a
drain, one comparison at a request, and one lookup at a flush and at an abort. No walk over the rows, the things, the
sagas or the children. Example: 1 000 crates a second cross a realm's edge; all shards together keep about 15 000 rows
(5.12 s of them, about 1 MB), where the shards of today keep 570 MB more after each hour.
★ ADDED: item 11 measures the cost of the path that runs at each tick.

**6. The whole runs of the changed crates (targeted, B74).**
- vd-sim's library: 862 PASS, 0 FAILED, 9 ignored, in two runs (830 PASS without the window lane, then its 32 PASS).
- vd-node's library: 234 PASS, and its file `spike0a_virtual` 5 PASS. vd-harness's library: 99 PASS. vd-wire: 110 PASS
  and 7 PASS.
- vd-tests (20 files and the library; the chord-error test skipped, as before): the crossing matrix 17 PASS, three more
  than in §3.67 item 5 (G-RETIRED). The reds are the known ones, with unchanged messages: M4 (f), the 2 registered tests
  of `frame_conversion_e2e`, and G-COUNT for 2e.
- ★ G-COUNT, the limit's own reading: after two round trips of a crate and a rest, and after four, each of the three
  shards holds 0 rows, 0 copies and 0 waiting steps (2d-1 read 6, 6, 0 and 12, 12, 0 rows). The go-tokens and their
  records are 4 and then 8: part 2e's work.
- G-RETIRED a fourth time, after one lint in its own text was cured: the three runs PASS with the same counts.
- vd-bins: the one test that this part changed PASSES (both launchers state the rows' life with the re-drive values).
- `cargo fmt` clean; clippy with `-D warnings` clean on vd-sim, vd-node, vd-harness and vd-tests. vd-bins' library,
  programs and tests show the one lint of §3.67 item 5.7. ★ One of its examples, `water_probe.rs:204`, does not pass
  clippy: the water track's file, read and not touched.
- ★ ADDED, the same runs after the cure of item 8: vd-node's library 234 PASS. vd-tests (20 files and the library) 143
  PASS and 4 FAILED: the same 4 known reds, with the same messages. The matrix has 23 tests now, and 22 PASS. Two of the
  22 need their limits beside them: the pin of D-36 passes while that fault is there, and the player's test of item 7
  passes with its claim (a) ★ CORRECTED (one saga stays). G-RETIRED PASSES a fifth time, with the same counts. vd-sim's
  library without the window lane: 830 PASS again, with one more ignored test (the reading of item 11); none of its
  production code changed after the first whole run.
- NOT RUN: vd-bins' other tests, HR5's coverage, the cluster gates and a window session (B74; they are owed).

**7. ★ ADDED after a review of 2d: G-REHOME-AGAIN, the guard at the request after a re-home (written before its run).**
Item 5 of §3.68 rests on one fact: the fence at which a shard holds a thing is the fence of the directory's head. For a
re-home that fact was read in the code and not run. The gate, for a player by its stick and for a hull by its pilot's
stick (`crossing_matrix_e2e.rs`): the thing flies out of System 7; at the first tick at which its saga demotes the
source (the directory names the galaxy's shard then) the galaxy's shard dies. Required:
- (a) within 1 500 ticks the re-home brings the thing back: System 7 holds it, the directory names System 7, no saga
  lives;
- (b) it flies on outward for 200 ticks: the orchestrator refuses at least one of its requests toward the dead galaxy.
  The check of the fence comes before that one, so such a request passed it;
- (c) the galaxy's shard lives again (the same world, as a shard that was cut off): within 1 200 ticks the thing is in
  the galaxy, and its hand-over ended;
- (d) no request was refused as late or from a wrong sender; at each tick at most one live shard simulates the thing,
  and at most one parent states a hull's row.

Predicted on the code of items 1 to 6: PASS, both. A failure at (b) or (c) with late requests means that the guard
strands a thing that a re-home brought back.

★ THE FIRST RUN, on that code:
- The hull PASSED, as predicted: out after 68 ticks at fence 2; back after 36 ticks at fence 3; 3 requests refused
  toward the dead galaxy; in the galaxy 40 ticks after its shard lives again, at fence 4; (0, 0) refused; one parent at
  each of 310 ticks.
- The player FAILED at (a) as written, and that was not predicted. The player came back (the directory names System 7 at
  fence 3), 3 of its requests passed the check of the fence, and (0, 0) were refused, so the guard is not the cause. But
  the re-home's saga never ends. It waits for the gateway's word that the picture of the new holder reached the client,
  and the gateway still looks at the dead galaxy's shard.
- The cause is D-36, registered in phase 3 with D-37 ("the D-36 starved-watermark park after re-home"), older than part
  2d. This track did not read that item before it wrote the claim.

What D-36 means for the player, read in the code: the gateway sends the stick to the shard that the last commit named,
and a re-home does not change that. So the player sees System 7, but its stick goes to the dead shard. ★ ADDED: the
player comes back as an arrival, with no stick, and an arrival holds its speed until its first stick there (§3.29 item
2). None comes. So the player flies straight on at the speed of its return until it leaves System 7 again, and that
hand-over gives the stick back ((c), RUN). A player that comes back at rest has no such hand-over: no key helps it (read
in the code, NOT RUN).

★ CORRECTED, the gate for its second run, written before that run:
- (a) and (c): one saga stays live for the player, its re-home's own one; none for the hull.
- (e) ★ ADDED, the part that is part 2d's own duty: the saga that stays sends its re-home to System 7 at each re-drive,
  and the row that refused such a copy before this part leaves after W. For two lives of the rows (512 ticks) after (c)
  the thing must stay in the galaxy at its fence, and System 7 must refuse each copy: by the row while it lives, by the
  thing's own state while System 7 holds the player or its copy, and then by the directory's head.
- A pin of D-36, a test of its own: the player lets the stick go at its return, and 60 ticks later its speed is still 2
  m/s. Its suit would stop it in one tick. The cure of D-36 turns the pin round.

Predicted for the second run, with the cure of item 8: PASS, both. The player's (e) reads 64 copies in the 512 ticks
(one in 8), more than half of them refused by the head; the hull's reads none. The pin reads 2 m/s and 2 m/s.

★ THE SECOND RUN: PASS, both, and the pin. Each reading is the predicted one.
- The player: out after 233 ticks at fence 2; back after 35 ticks at fence 3; one saga stays, in `Promoting` toward
  System 7; 4 requests refused toward the dead galaxy; in the galaxy 50 ticks after its shard lives again, at fence 4;
  (0, 0) refused; at each tick at most one live shard simulates the player.
- The player's (e): up to (c) System 7's row refused 31 copies of the re-home. In the 512 ticks after (c) 64 copies
  came, and the row refused none of them: the player's own state refused 10, and then the directory's head refused 54.
  The player stayed in the galaxy at fence 4.
- The hull: as in the first run, with one parent at each of 822 ticks. No copy of a re-home came.
- The pin of D-36: 2 m/s at the return, and 2 m/s 60 ticks after the player let the stick go.

D-36 is not cured in this part (the track's decision under PH30): it is older, and its cure is the gateway's own change.
It is registered with this reading and with the road of its cure, which needs no new arm (D-PHYS-1 (kkkk)).

**8. ★ ADDED after the same review: G-LOWERED-LEASE, a fault that the guard adds (written before its run).** §3.66 found
that an older head lowers the lease at which a parent holds its hull (limit (eeee)). Read in the code now: such a parent
never reads the hull's head again (it asks for a lease that it does not hold; the orchestrator answers no renewal). Its
requests state the lowered fence. Before item 5 such a request crossed; with item 5 each one is refused with no reply,
so the hull cannot leave its parent until the parent's shard starts again: stuck, not lost. A held player cannot have
this: a head changes only a dot that is not granted yet (`flip_grant`).

The gate: a pilot flies a hull out of System 7 and back (and, in the second case, out again). Then a second copy of the
first head that the orchestrator sent to the hull's parent comes (fence 1 at System 7, fence 2 at the galaxy). Required:
- (a) the fixture: the late head lowers the lease, from 3 to 1 at System 7 and from 4 to 2 at the galaxy;
- (b) the pilot then turns the hull round, and within 1 200 ticks the hull is at the other parent, its hand-over ended;
- (c) the orchestrator refused 4 of its requests as late: the first one and its 3 re-drives, which state the same fence.

Predicted on the code of items 1 to 6: (a) holds and (b) FAILS, both cases.

The cure, after the red run: the refusal of a hull's late request answers the sender with the hull's head (the same
reply that a shard gets when it asks; no new data and no new arm). The late check stands after the check of the sender,
so the head always names the one that gets it, and the lease takes the head's own fence. The parent's first attempt then
ends by its own budget (4 windows of 57 ticks, 228 ticks), and the next one crosses. A late copy's answer changes
nothing at a parent that holds the true lease. The cost: one message for each refused request of a hull. With the cure:
PASS, both.

★ THE RED RUN, on the code of items 1 to 6: (a) holds and (b) FAILS, both cases, as predicted. At System 7 the lease
went from 3 to 1, and 20 requests were refused in 1 200 ticks (5 attempts). At the galaxy it went from 4 to 2, and 4
were refused: one attempt only.

★ CORRECTED before the second run, the galaxy's fixture: the hull came into System 7 at about 20 m/s and left its 120 m
on the other side before the attempt's 228 ticks (11.4 s at the rig's step) were over, so no second attempt could come,
with or without the cure. The pilot now brakes and stops at System 7's centre. No claim changes.

Predicted for the second run, with the cure: PASS, both, with (4, 0) refused. G-RETIRED's hull stays bit for bit the
same: the 2 late requests of its run now get an answer each, which its parent holds already. The node gate
G-LATE-REQUEST (c) is ★ CORRECTED: exactly one message goes out, the hull's head to its holder; a player's late request
still sends nothing.

★ THE SECOND RUN: PASS, both, as predicted. At System 7 the lease went from 3 to 1, and the hull was in the galaxy 279
ticks after the pilot turned it round. At the galaxy it went from 4 to 2, and the hull was in System 7 after 278 ticks.
(4, 0) refused in each: the first attempt with its 3 re-drives. The node gate PASSES, and G-RETIRED's hull stayed bit
for bit the same.

**9. ★ ADDED after the same review: EACH END OF A HULL'S LATCH ENDS ITS HOLD (read in the code; no run of its own).**
Item 12 of §3.68 ties the hold to the latch. A latch that ends while the hold stays would leave a hull without its
engine. The ends of a hull's latch:
- the orchestrator's abort of this crossing and the source's local abort: one shared body ends the latch and frees the
  hull (G-LATE-FLUSH (c) and (d)), awake or at rest (a unit test of the book in `stub/drive.rs` frees a hull at rest);
- the Demote: the whole hull leaves the realm, and its hold goes with it. A late Demote ends neither;
- the release of a stale copy after a restart (F1b): the whole hull leaves, its hold with it, and the sweep of the next
  item ends a latch that stays;
- the sweep of the things that are gone: it keeps the latch of each hull that the realm's book of children holds, and
  the hold is in that book.
A player's hold reads the latch itself. At each tick the player's step comes after the messages and before the scan that
can start a new crossing, so the hold of an old crossing never passes to a new one.

**10. ★ ADDED: the crates that use the changed ones (the list by `cargo tree`).** `cargo check` with all targets of
vd-io-prod, vd-connection-plane and vd-client is clean; none of the three has a changed file. vd-client reads vd-sim's
`io` module only, and this part changed nothing there. NOT CHECKED: vd-client-harness and vd-client-render, which reach
vd-sim through vd-client only. After the cure of item 8 `cargo fmt` is clean, and so is clippy with `-D warnings` on
vd-sim, vd-node and vd-tests.

**11. ★ ADDED: G-ROWS-COST, the cost of the end of a drain (PH35; a reading in a release build; written before its
run).** PH35 asks for a measured number where a build adds a path at each tick. This part adds one: three books end
their due entries at the end of each drain. The reading runs the three calls alone, with real hand-over ids, for 1 000
ticks after one life of the rows; five runs, the middle one and the spread:
- AT REST: no hand-over. Tolerance: 1 µs a tick. Predicted: under 0.1 µs;
- BUSY: 20 new hand-overs a tick with 3 rows each, and 20 that leave a tick (1 000 a second, all on one shard). The
  shard holds 5 120 hand-overs and 15 360 rows. The time holds the writing of the rows too. Tolerance: 100 µs a tick
  (0.5 % of a 20 ms tick, 5 µs a hand-over). Predicted: about 40 µs.

★ THE READING (three programs of five runs each, on this Mac with other programs at work): AT REST 0.009, 0.021 and
0.009 µs a tick; BUSY 20.2, 17.1 and 17.2 µs a tick, about 1 µs for a hand-over over its whole life. The largest single
run was 32.6 µs. Both are inside their tolerances. The busy prediction was two times too large. Example: 1 000 shells a
second cross into the galaxy, and the rows take 0.1 % of its shard's tick. Only the rows were loaded: no crossing waited
for its player, and no step waited for its head.

### 3.71 PH48: slice 2's part 2e: the go-tokens' bound (D4): the design and the gates before the code (2026-12-17; rulings PH46 and PH48; the track's decisions under PH30; NOT A RULING)

NOT A RULING. PH46 orders a limit on two records. Part 2d built the one on the shards' rows. This part builds the one on
the orchestrator's go-tokens (§3.59's D4). Each item is read in the code and NOT RUN, unless it says RUN.

**1. What stands today.** A go-token is the orchestrator's stored word that a loose hand-over may go: the hand-over's
id, the fence of its commit, its source and its destination. It is stored in the tick that sends the grant (G-LATE-6).
No production code reads a token: the live saga holds the same four facts, and it drives each step. Only the harness's
checks read the tokens. Nothing removes one. So G-COUNT reads 4 tokens and 4 store records after two round trips of a
crate, and 8 and 8 after four (RUN). PH46's measure: about 63 bytes a token in RAM, so about 230 MB an hour at 1 000
hand-overs a second, and one store record beside each.

**2. The design.**
1. THE END. A token leaves in the step that removes its saga: from the RAM, and its store record in the same write as
   the saga's own record. A saga leaves the orchestrator's book at one place only (the tombstone branch of
   `execute::commit_result`), so this one place is each end of a loose hand-over. A player's or a hull's hand-over has
   no token, and its end changes nothing here.
2. THE RESTART. A boot loads a token only with its live saga. A token with no live saga is a record that an older
   program left. The boot stages its delete, and the first tick's one write removes it. So an older store is clean after
   one boot.
3. THE WRITE COUNTER (`batch_go_writes`) counts the token writes of one life. A restart starts it at the number of live
   tokens, as today. So at rest it says how many loose hand-overs this life let go. After a restart at rest it says 0
   (today: the number of all tokens ever written).
4. THE HARNESS'S OWN LIST (D4). After each step of an orchestrator the topology adds each token that it sees to its own
   list, which never shrinks. The check of a loose thing's authority reads that list in place of the orchestrator's. A
   token lives for at least one round trip, so the list misses none. Its limit: it also holds a token that only the RAM
   of a killed orchestrator held. So in a cell that kills the orchestrator the check no longer proves that the token was
   STORED. G-LATE-6 (the record in the grant's tick) and G-TOKEN-RESTART (item 7) carry that claim.
5. THE INVARIANT, new: no token without its live hand-over, and no live loose hand-over past its go without its token.
   The topology asserts it after each step of each orchestrator, in every test that uses the topology. So the bound is
   not one gate's reading at rest: it holds at each tick of each scenario. The words are exact on purpose. A loose
   hand-over that waits by a registered limit ((ooo)) keeps its token until it ends.

**3. The older texts.** `generic_transfer.md` §A2 forbids a promote before the token is stored. That rule stays as it
is: the token is stored before the grant leaves. PLAN.md's check TRANSIENT-AUTHORITY-HELD asks for "a matching durable
`TransientGo` token" for each loose thing. With PH46's limit the record of an ended hand-over is gone, so at the end of
a run the check reads the harness's own list (item 2.4). PLAN.md is not changed here. `d7d_transient_crash.md` and
DEFERRED's D-7d keep the token at the end of a crash path. ★ AMENDED by D4, by name: their two reasons were this check
and a count at rest. The check reads the harness's list now, and the count reads the write counter.

**4. A form that was weighed and NOT BUILT.** A loose saga's own record holds the token's four facts, and both records
are written and removed together. So the token could be a reading of the saga, with no second record: one store write
and one store delete fewer for each loose hand-over, and no two records that can disagree. PLAN.md and
`generic_transfer.md` name a separate token, so this form needs the owner's word. Registered as D-PHYS-1 (mmmm). The
track's recommendation: decide it with the numbers of G-BURST (part 2g).

**5. SL6, a crash and the cost (PH35, PH48).**
- SL6: no new data, no new field and no new arm.
- A crash of the orchestrator loses nothing more than before. The two deletes are in one write. So after a crash both
  records stand, and the hand-over goes on to its end, or both are gone. A crash of a shard changes nothing here: no
  shard holds a token.
- The cost: one lookup and one store delete at each loose hand-over's end, and one lookup for each token record at a
  boot. No pass over tokens, sagas, things or children, and nothing in a tick at rest. This part adds no path that runs
  at each tick, so it has no cost reading of its own (NOT MEASURED). G-BURST (2g) reads the whole step. Example: 1 000
  crates a second cross a realm's edge. The orchestrator holds the tokens of the crates that are in a hand-over at that
  moment, and none of the ended ones.

**6. The orchestrator's other kept sets (an audit; read in the code, NOT RUN).** PH48 asks for a bound on each kept set.
Of a hand-over:
- the sagas and their records: until the saga's end, at the one place of item 2.1;
- the new starts, the re-home starts and a hull's change of parent: taken at each tick, also where the realm manager is
  off;
- the replies to an aborted crossing: until the source's answer, or until the thing has another owner;
- the refused transfers: a ring of 1 024, with a counted loss;
- the hand-overs whose arrival shield is over: cut back to the live sagas at each sweep;
- the directory: one record for each live player, hull, realm and session; a record leaves at its revoke.

Not of a hand-over, and growing by one entry for each realm program that ended: the launcher's two lists of ended
programs (`rlm_spawn.rs`, `killed` and `dead`) and the liveness book's entry of a node that died and never answers
again. Registered as D-PHYS-1 (nnnn). Slice 2 does not cure them.

**7. The gates, each with its prediction (PH-Q14).**
- G-TOKEN-END (vd-node). A table of the five phases of a loose hand-over against every event of the saga. Required at
  each pair: the saga and its token leave together or not at all; an end stages exactly one delete of each record, and
  no other pair stages a delete. The ends are exactly ten: the source dead before the adopt, or the destination dead
  (`AwaitAdopt`); the destination dead (`AwaitRelease`, `AwaitPromote`); the source retired, the source dead, or the
  destination dead (`AwaitComplete`); the promote's proof, no copy at the destination, or the destination dead
  (`PromoteAlone`). And the end of a player's hand-over stages the saga's delete and no token's. Predicted today: FAILS
  at the first end (`AwaitAdopt`, the source dead before the adopt): the token stays.
- G-TOKEN-RESTART (vd-node, the orchestrator's real path on a kept store). In the middle of a crate's hand-over: one
  token, the counter 1, the store's saga and token records (1, 1). After a kill and a boot: the same. After the
  hand-over's last step: no token, the counter 1, records (0, 0). After a second kill at rest: no token, the counter 0.
  Predicted today: FAILS after the last step (one token, records (0, 1)).
- G-TOKEN-OLD-STORE (vd-node). A store as today's program leaves it: a live hand-over with its token, and the token of
  an ended one. The boot loads the live token only, and the counter reads 1. After one tick the records read (1, 1).
  Predicted today: FAILS at the boot (two tokens, the counter 2).
- G-TOKEN-LEDGER (vd-harness, the invariant's own rule): equal lists pass; a token with no live hand-over is refused; a
  live hand-over with no token is refused. It tests the check and not the game, so it PASSES today too.
- THE INVARIANT in each topology test. Predicted today: each test in which a loose hand-over ENDS stops at that tick.
  `p3_transient`: 12 of 13 FAIL there, and `p3_durable_subset_moves_when_durable_saga_perturbed` PASSES (it has no loose
  thing). `three_shard_round_trip_e2e`: all 4 FAIL, at the first leg's end. vd-harness: the composed crossing FAILS, and
  each other test PASSES.
- ★ CORRECTED, the readings at rest. The four tests that read the orchestrator's tokens at rest (vd-harness's composed
  crossing; `p3_transient`'s headline and its two burst gates) read the harness's list now. It must hold the same ids
  and fences as before: 1, 1, 1 and 3 tokens. The write counter reads the same numbers as before (1, 1, 1 and 3). And
  the orchestrator's own tokens at rest must be none. vd-node's tests read a token in the middle of a hand-over, so they
  stay as written. The check's refusal `NoGoToken` keeps its claim on the harness's list.
- G-COUNT PASSES as a whole for the first time: after two round trips and after four, each count reads 0. G-RETIRED
  reads the tokens at rest too: 0 in its three flights.
- THE CONTROL, after the green runs, the end of item 2.1 off for one run: G-TOKEN-END and G-TOKEN-RESTART FAIL as in the
  red run, G-TOKEN-OLD-STORE PASSES (the boot still cleans), and the invariant stops the same tests.

**8. The order.** First the invariant, the harness's list and the gates, with the game's code unchanged: the red runs.
Then items 2.1 and 2.2. Then the targeted runs (B74): vd-node, vd-harness, vd-sim's saga tests and vd-tests as a whole.
Then the control, and §3.72 with the readings.

### 3.72 PH48: slice 2's part 2e: the go-tokens' bound (D4): the readings (2026-12-17; rulings PH46 and PH48; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's word)

The design, the gates and the predictions are in §3.71. Each reading here is RUN, in the debug build, unless it says
otherwise.

**1. The red runs, with the game's code unchanged.** Each as predicted (§3.71 item 7).
- vd-node: G-TOKEN-END FAILED at its first end (`AwaitAdopt`, the source dead before the adopt): the saga left and its
  token stayed. G-TOKEN-RESTART FAILED after the last step: one token and the records (0, 1), and the same after a kill
  at rest. G-TOKEN-OLD-STORE FAILED at the boot: two tokens and the counter 2. After one tick the store still held both
  token records.
- vd-harness: 99 PASS, G-TOKEN-LEDGER among them. The composed crossing FAILED in the invariant, with one token and no
  live hand-over.
- `p3_transient`: 12 of 13 FAILED in the invariant, and the one test with no loose thing PASSED.
  `three_shard_round_trip_e2e`: 4 of 4 FAILED in it, each with one token, so at the end of its first leg.

**2. What was built.** No new field and no new arm.
1. THE END (`execute.rs`, `commit_result`): the one place where a saga ends removes its token too. The delete of the
   token's record is staged beside the delete of the saga's, so one write removes both.
2. THE RESTART (`store.rs`, `rehydrate`): a token loads only with its live saga. The delete of each other token is
   staged, and the first tick's one write removes it.
3. THE HARNESS: its own list of each token that it saw at the orchestrator (`InspectReport::committed_goes`), and the
   invariant (`oracle::verify_go_tokens`) after each step of each node.
4. ★ CORRECTED with it: each text in the code that said that a token is never collected.

**3. The green runs, with the build.**
- vd-node 237 and 5 PASS, vd-harness 100 PASS, vd-wire 110 and 7 PASS, vd-sim's saga tests 63 PASS.
- vd-tests as a whole: 144 PASS and 3 FAILED. The three are registered and older than this part: M4 (f), and the frame
  file's two. The matrix of real crossings reads 22 of 23, as before.
- ★ G-COUNT PASSES as a whole, for the first time. After 2 round trips of a crate and after 4, each count is 0: the
  rows, the copies, the waits, the live sagas, the tokens, and the store's two kinds of records. Across 50 ticks at rest
  no counter moves.
- G-RETIRED reads the tokens at rest too, and PASSES: 0 tokens after the hand-overs of a player, a crate and a hull, and
  0 after every step of them came a second time.
- The invariant held after each step of each orchestrator in each test that uses the topology (vd-harness and vd-tests).
  A failure of it stops its test.
- `cargo fmt` clean; clippy with `-D warnings` clean on vd-sim, vd-node, vd-harness and vd-tests. The first run on
  vd-tests found one complex return type in `p3_transient`'s new helper, ★ NAMED for clippy (`GoTokens`); the file's 13
  tests PASS again.

**4. The control.** The end (item 2.1) off for one run, then put back. As predicted: G-TOKEN-END and G-TOKEN-RESTART
FAILED as in the red run, and G-TOKEN-OLD-STORE PASSED. One reading differs: after a kill at rest the boot dropped the
old token from the RAM, because the restart's rule stayed on. The invariant stopped the same 17 tests: the composed
crossing in vd-harness, 12 of 13 in `p3_transient`, and 4 of 4 in `three_shard_round_trip_e2e`.

**5. Found while reading (read in the code, NOT RUN).** Before this part, a late request of a loose thing could start an
ended hand-over again while its old token still stood ((lll)). The RAM then kept the old token's fence, and the store
took the new one. After a change of the destination's lease the two disagreed until the orchestrator's next boot. No
token of an ended hand-over stands now, so the two cannot disagree that way.

**6. A crash and the cost (PH35, PH48).** As designed (§3.71 item 5). A crash of the orchestrator loses nothing more
than before: both records stand, or both are gone (G-TOKEN-RESTART). The cost is one lookup and one store delete at each
loose hand-over's end; nothing runs in a tick at rest. NOT MEASURED: G-BURST (2g) reads it. Example: the orchestrator
runs for a week, and 1 000 crates a second cross a realm's edge. It holds the tokens of the crates in flight at that
moment. Before this part it held one token for each crate that ever crossed.

**7. Registered and owed.** Registered: (mmmm), the token as a reading of its saga; (nnnn), the launcher's and the
liveness book's entries of ended programs. Owed: HR5's coverage of 2b to 2e, the cluster gates and the window session
(the owner's word, B74). NEXT: part 2f, the re-grant echo ((kkk)), the stale grant, the rest of D5, D6 and D7, and the
tombstone of `ReSolicitBatch`. Then 2g, the acceptance.

### 3.73 PH48: slice 2's part 2f: one id, one destination, one batch (D6, the rest of D5, D7): the design and the gates before the code (2026-12-17; rulings PH46 to PH48; the track's decisions under PH30; NOT A RULING)

NOT A RULING. Part 2f ends the list of §3.60 item 1.5: the rest of D5, with D6 and D7. Reading for it found a hole that
part 2d opened (item 2) and an older one (item 5). Each item is read in the code and NOT RUN, unless it says RUN. No new
field and no new arm, so no SL6 question.

**1. What stands after 2c, 2d and 2e.** A loose hand-over has one id. The thing's stay gives that id: the same thing, in
the same realm, at the same fence and in the same stay always asks for the same id.
- D5, the question that the orchestrator sends to the source (the re-solicit): its answer is built (2c), and it goes out
  at the hand-over's first timeout too (2d).
- D6, the echo: not built (item 4).
- D7, the answer to a grant that moves nothing: ★ NOT NEEDED. Part 2d's question ends each hand-over that a late request
  started again. G-RETIRED sends each late request of a crate again: each one starts an ended hand-over, that hand-over
  ends, and no thing moves (RUN).
- The old question's arm (`ReSolicitBatch`): nothing sends it, and its text does not say so (item 6).

**2. ★ THE HOLE THAT PART 2d OPENED.** A source that does not hold the thing in hand-over B answers the question with
B's batch with no item. So the id B is spent: the destination keeps it and ends it. But a thing that is FREE here (held
and in no hand-over, or at rest) and whose own stay gives B keeps that stay. So a later grant of B still moves it, and B
leaves a second time, now with the thing in it. Before part 2d the question at the first timeout got no answer, so B
never left with no item there.

Example. A crate flies out of System 7 and asks. The orchestrator stores the hand-over B and dies before its grant
leaves. The crate falls back into System 7, so it asks no more. The orchestrator starts again, and at B's timeout it
asks System 7 for B's batch. System 7 ships B with no item. The crate flies out again and asks in the same stay, so it
gets the grant of B. What then comes depends on the moment of that grant (read in the code):

- before B's release comes: the release takes the crate into B, the galaxy says that B ended, and System 7 removes its
  copy. NO SHARD HOLDS THE CRATE, and no counter says so;
- between the release and B's end: the crate stays in a hand-over that is over. It never asks again, so it flies on in
  System 7's book for ever;
- after B's end, and inside the rows' life: the crate waits up to 256 ticks, and where System 7's row of the release
  still stands, the galaxy promotes it and System 7 keeps it: TWO HOLDERS.

It needs a lost grant, and that needs the orchestrator's death in one tick, so it is rare. But part 2d is not good
without its cure.

**3. THE CURE, RULE R2: a batch that leaves with no item spends its id.** Where the question of B finds the thing free
here and its own stay gives B, the thing takes B as its stay and stays free, moving or at rest. B's batch leaves with no
item, as today. So no later grant of B moves the thing (it is another stay's grant), and its next request has an id of
its own. This is what the rules E-1 and E-2 do at a grant. The three rules together say: ONE ID LEAVES ITS SOURCE WITH
ITS THING OR WITHOUT IT, NEVER BOTH.

The other form, refused: let the question stand in for the lost grant, so that the thing leaves in B at once. It saves
one round trip in the rare case. But:
- the question can name a destination that died. A thing in a hand-over toward a dead destination is destroyed by the
  abandon (D-7d). A free thing is not;
- it needs the conversion and its two re-checks in one more place. R2 is one sentence for a moving and for a resting
  thing.

What a player sees while a crate waits one round trip more: nothing. System 7 holds the crate and steps it by the law.

**4. D6, THE ECHO: one id, one destination ((kkk)).** A hand-over that lives answers each request of its id with its own
destination: the node, the realm and the realm's fence that its saga stores. Today the orchestrator reads the directory
again at each request. So a second grant of one id can name another shard than the hand-over waits for: the thing asked
toward another realm, or the realm runs on a new node. Parts 2c and 2d already stop the loss that (kkk) names: the wrong
shard's copy gets its discard, and the thing leaves again toward the right one. But it is a detour, and the thing then
lands with no entry re-check. With the echo the second grant is the first one again.

- A hand-over that a request of THIS tick queued counts as live. This tick's loose starts become a map by id, so the
  answer is one lookup and never a walk over the queue.
- The grant's fence is then always the fence of the stored go-token.
- Where the thing no longer fits that destination (it left the planet's realm and flies toward the galaxy), the source's
  re-check refuses it, rule E-1 spends the id, and the next request goes to the new realm.

**5. ★ NO LOOSE HAND-OVER STARTS TOWARD A DEAD SHARD (F1's rule, which loose things do not have).** The orchestrator
refuses a player's or a hull's request toward a shard that it holds dead (F1, §3.37 item 4). It does not refuse a loose
thing's. So a crate that flies toward the galaxy while the galaxy's shard is dead starts a hand-over, and after the
abort budget the abandon removes the crate from System 7, which lives and holds it. PH47: "it should be generic and
support everything that can cross". The cure is the same guard with the same counter (`crossing_dest_dead`), for a new
hand-over and for the echo: no grant names a shard that is held dead. The crate stays in System 7 and flies on there, as
a hull does, and asks again each dwell. When the realm runs again, the next request crosses.

**6. The old question's arm becomes a tombstone.** `InterShardFlow::ReSolicitBatch` keeps its number and its shape for
ever. Its text says that nothing sends it and that a shard only counts it. Text only: no byte changes, so no new minor.

**7. (ooo)'s four waits, one by one.**
- A grant that is lost while the thing asks no more: ended by 2d's question, safe with R2.
- The lost acknowledgement of a batch that the destination's rows hold: ended by 2d (a waiting copy or a kept batch is
  acknowledged at each tick, with its row and without it).
- A destination that restarts and then keeps a late batch with no item: ended by 2c (an acknowledgement with no live
  hand-over gets the discard of that copy).
- A source with no lease for its realm answers nothing. The wait ends when the lease comes back, or when the source is
  held dead. It stays a limit (§3.62 item 11.4).

**8. A crash and the cost (PH35, PH48).** No crash loses more than before. No new kept set: the map of the loose starts
is empty again at the end of its tick. The cost:
- at a request: one lookup in that map and one in the book of dead nodes; a live hand-over's request reads the directory
  no more;
- at a question that finds the thing free: one id calculated and one change of the stay (one pair in the index by stay).
  Nothing runs in a tick at rest. NOT MEASURED: G-BURST (2g) reads it.

**9. The gates, each prediction written before its run.**
- G-SPENT-ID (vd-sim; a star system's and a planet's shard kind, with equal readings): System 7's shard holds the crate
  free, moving and, in a second run, at rest; its stay gives B. Four ticks: the question of B, the same question again
  (the saga asks at each timeout), a grant of B, a grant of the crate's next id C (from the stay B). Required, all
  exact. Moving: B leaves with no item and the crate takes the stay B; the second question changes nothing more; the
  grant of B moves nothing and is counted as another stay's; the grant of C moves the crate, and C leaves with it. At
  rest: the same first three steps; C leaves with no item, and the crate rests with the stay C. Predicted on today's
  code: FAILS at the first step (the stay does not change), and the grant of B then ships B again, with the crate in it
  where it moves.
- The table of the question's cases (`adopt.rs`), case 2, pins today's answer for a free crate (its stay does not
  change). ★ CORRECTED with the build: the free crate takes the stay B. The other cases do not change.
- G-LOST-GRANT (vd-tests, the matrix's rig, the shipped path): a crate coasts at 3 m/s out of System 7. The link from
  the orchestrator to System 7's shard holds its messages back, so that the question of B arrives before the grants of
  B. That order stands for the lost grant: a real lane keeps its order, and the harness cannot lose a message. Required:
  the question came first (the fixture); at each tick some live shard has a copy of the crate, and never two hold it;
  within 200 ticks the galaxy holds it, settled, and no hand-over lives. Predicted on today's code: FAILS, no shard has
  a copy from about 8 ticks after the question.
- G-ECHO (vd-node): (a) a request of the same stay toward another realm, (b) the destination's realm now on another node
  at a newer fence, (c) two requests of one stay in one tick, (d) a request toward a realm with no head. Required: each
  grant of B names B's own node, realm and fence, and one hand-over lives. (e) the control: the next stay's request
  toward the other realm names that realm's own node. Predicted on today's code: (a) to (d) FAIL, (e) PASSES.
- G-LOOSE-DEAD-DEST (vd-node), the twin of G-HULL-REHOME c: (a) a request toward a dead shard starts nothing and gets no
  grant, one refusal counted, and after the shard speaks the same request crosses; (b) a live hand-over whose
  destination died gets no second grant; (c) the same where the realm runs again on a new node. Predicted on today's
  code: all FAIL.
- G-LOOSE-DEAD-DEST in the matrix's rig (vd-tests): the galaxy's shard dies before the crate flies out of System 7.
  Required for 200 ticks: System 7 holds the crate, at least one request is refused as toward a dead shard, and no
  abandon; then the galaxy's shard lives again, and within 200 ticks the galaxy holds the crate, settled, and no
  hand-over lives; never two holders. Predicted on today's code: FAILS, the abandon removes the crate.
- The older gates do not change: G-RETIRED, G-COUNT, G-STAY-GRANT, G-END-GRANT, G-STRAND, G-COMEBACK and the matrix.
- THE CONTROLS, after the green runs, one at a time: R2 off: G-SPENT-ID and G-LOST-GRANT FAIL; the echo off: G-ECHO
  FAILS; the guard off: the two G-LOOSE-DEAD-DEST gates FAIL.

**10. Registered, not built.**
- (oooo) THE ABANDON DESTROYS A THING THAT ITS LIVING SOURCE STILL HOLDS. With item 5 it needs a destination that dies
  inside the hand-over's first round trips. Where no release came, the source's copy is still its own, and no promote
  was ever sent. So the source could keep the thing and spend the id; the dead shard's copy, if it lives on, gets its
  discard (2c). The track proposes it. D-7d's LOCKED choice 1 ("drop within budget, for all transient kinds") is older
  than the discard of one copy, and its change needs the owner's word.
- An abandon that comes before the grant of the same hand-over leaves that id unspent. It needs a fabric that changes
  the order of one lane; the mesh keeps it.

**11. The order.** First the gates with the game's code unchanged: the red runs. Then R2 (vd-sim), then the echo and the
guard (vd-node), then the tombstone's text (vd-wire). Then the targeted runs (B74), the controls, and §3.74 with the
readings.

### 3.74 PH48: slice 2's part 2f: one id, one destination, one batch: the readings (2026-12-17; rulings PH46 to PH48; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's word)

The design, the gates and the predictions are in §3.73. Each reading here is RUN, in the debug build, unless it says
otherwise.

**1. The red runs, with the game's code unchanged.** Each as predicted (§3.73 item 9).
- vd-sim: G-SPENT-ID FAILED. The moving crate: B left with no item twice, the grant of B then shipped B again with the
  crate in it, and the grant of C did nothing. At rest: B left with no item three times, then C. The table of the
  question's cases FAILED at the free crate.
- vd-node: G-ECHO FAILED. In one tick the second grant of B named another node, realm and fence than the first one; the
  same for a later request toward the galaxy; after System 8's realm moved, the new node and fence; toward a realm with
  no head, no grant. Its control (e) was NOT REACHED: the test stops at its first failure. G-LOOSE-DEAD-DEST a, b and c
  FAILED: a hand-over and a go-token toward the dead shard, and a second and a third grant of the live one.
- vd-tests, the shipped path: G-LOST-GRANT FAILED: from 7 ticks after the question (predicted: about 8) no shard had a
  copy of the crate, to the end of the run, and no counter said so. G-LOOSE-DEAD-DEST d FAILED: no request was refused,
  one hand-over ended by the abandon, and from tick 83 no shard had a copy, although System 7 lives. So on the code
  before this part a crate was LOST in both cases.

**2. What was built.** No new field and no new arm.
1. RULE R2 (`stub/transient.rs`, `spend_id`), at the question's answer. Two lookups by the thing's key.
2. THE ECHO (`saga_runtime/crossing.rs`): a grant is read from the hand-over's own record alone, for a new hand-over and
   for each later request of its id. This tick's loose starts wait in a map by id (`loose_starts`), empty again at the
   end of the tick. The record of a loose hand-over now carries the request's dead field `to_parent` too, so each grant
   of one id is the same, byte for byte.
3. THE GUARD, in the same place: no grant names a shard that is held dead. It counts in `crossing_dest_dead`, with the
   players' and the hulls' requests.
4. THE TOMBSTONE of `ReSolicitBatch`: its text in the wire crate, at its counter and at its receiver. ★ ADDED to the
   design's item 6: `TransientDrop`, which nothing sends since minor 53, says so too.

**3. The green runs, with the build.**
- G-SPENT-ID and the table PASS, on both shard kinds. G-ECHO (a to e) and G-LOOSE-DEAD-DEST (a, b, c) PASS.
- G-LOST-GRANT PASSES: the question comes 3 ticks after the link opens, before every grant; the late grants of B move
  nothing (3 counted as another stay's); the crate leaves under its next id, and the galaxy holds it, settled, 10 ticks
  after the question. At each tick some shard has a copy, and never two hold it.
- G-LOOSE-DEAD-DEST d PASSES: for 200 ticks System 7 holds the crate free, 41 requests are refused and no hand-over is
  abandoned; 14 ticks after the galaxy's shard lives again the galaxy holds the crate, settled.
- vd-sim 863 PASS, vd-node 240 and 5 PASS, vd-harness 100 PASS, vd-wire 110 and 7 PASS.
- vd-tests as a whole: 146 PASS and 3 FAILED. The three are registered and older than this part: M4 (f), and the frame
  file's two. The matrix of real crossings reads 24 of 25.
- `cargo fmt` clean; clippy with `-D warnings` clean on vd-sim, vd-node, vd-harness, vd-wire and vd-tests.

**4. The controls: one cure off in each run, then put back.** Each as predicted.
- R2 off: G-SPENT-ID and the table FAILED (B left a second time, with the crate in it), and G-LOST-GRANT FAILED (no
  shard has a copy of the crate).
- The echo off: G-ECHO FAILED. G-LOOSE-DEAD-DEST c FAILED too: the prediction stated before the run names it, and §3.73
  item 9 does not. Without the echo the request reads the realm's new node, and that node lives.
- The guard off: G-LOOSE-DEAD-DEST a, b, c and d FAILED.
- ★ A limit of the proof: with the echo off no test of the shipped path FAILED. A second grant toward another shard
  needs a thing near the edges of two realms, and no cell of the matrix has that. So the echo is RUN at the orchestrator
  alone (G-ECHO).
- After the last control both source files are the build's again (their hashes agree), and the new gates PASS again.

**5. A crash and the cost (PH35, PH48).** As designed (§3.73 item 8). The orchestrator's death between its store's write
and its grant now costs a crate one round trip more, and no thing is lost. A dead destination costs a free thing
nothing: it flies on in its realm. The cost: two lookups more at a request, one id and one change of the index at a
question that finds the thing free, and nothing in a tick at rest. NOT MEASURED: G-BURST (2g) reads it. Example: the
galaxy's shard is down, and 1 000 crates stand past System 7's edge. Each asks once in 5 ticks. The orchestrator refuses
each request with four lookups and one count. It starts no hand-over and writes nothing to its store, and no crate is
lost.

**6. What this ends.** (kkk), with the echo. (ooo)'s waits: the lost grant is safe now, the lost acknowledgement and the
late batch with no item ended in 2c and 2d, and a source with no lease stays a limit. (lll): 2d's question ends each
hand-over that a late request started again, so D7 is NOT NEEDED. The hole of §3.73 item 2 stood in the work tree only,
between part 2d and this part; no commit holds it.

**7. Registered and owed.** Registered: (oooo), the abandon destroys a thing that its living source still holds; its
cure needs no new data, but it changes D-7d's LOCKED choice 1, so it needs the owner's word. Owed: HR5's coverage of 2b
to 2f, the cluster gates and the window session (the owner's word, B74). NEXT: part 2g, the acceptance: the rest of D8
with G-INDEX, (ppp)'s walks, G-BURST, and the count of D-36's standing hand-over.

### 3.75 PH48: slice 2's part 2g, the acceptance: no walk at a hand-over's step (D8, (ppp)), the burst, the count for each thing: the design and the gates before the code (2026-12-17; rulings PH46 to PH48; the track's decisions under PH30; NOT A RULING)

NOT A RULING. Part 2g is the last part of slice 2. It ends D8 (the steps of a hand-over read only their own things), and
it measures the whole slice under a burst. Each item is read in the code and NOT RUN, unless it says RUN. No new field
and no new arm, so no SL6 question.

**1. What walks today.** A shard keeps its moving loose things in one map. These steps read the whole map to find the
few copies of one hand-over:
- at each tick: the emit (the copies that wait to leave) and the re-drive of the acknowledgements (the copies that wait
  for their promote);
- at each message: the release, the retire, the abandon, and the old discard;
- once when the shard loses its realm: the count of the things that the self-fence loses inside a hand-over.

The promote and the discard of one copy read the index by stay since part 2c, so they do not walk. Example: shells fly
out of System 7 at 1 000 a second, and System 7 holds 10 000 moving shells. Each shell needs one release and one retire,
so System 7 reads about 400 000 copies at each tick only to find 40.

**2. The index by hand-over.** The book of the moving things keeps a second index beside the index by stay: one entry
for each copy that is in a hand-over, with the copy's place in it, the hand-over's id, and the thing.
- The four places: waits to leave (`Crossing`), left and not released (`Held` with the batch), released (`Departing`),
  waits for its promote (`Arriving`). A free thing has no entry.
- Each insert, each removal and each change of a copy's tier goes through the book, and the book moves the entry. So no
  step can forget it.
- Each step of item 1 reads its own range of the index: the emit reads the copies that wait to leave, the release reads
  the copies of its batch that left, and so on. The order of the messages does not change: a batch's things stay in the
  order of their ids.
- The index holds only copies in a hand-over. With nothing in a hand-over it is empty, and a tick's emit and re-drive
  read nothing.

**3. The book gets its own module, and a walk gets one name.** ★ CORRECTS §3.62 item 3, which left the map's own reads
open to every caller (`Deref`).
- The book's types move into `stub::loose_book`. Its fields are private there, so the module of the steps
  (`stub::transient`) cannot reach the map.
- `Deref` goes. A lookup by the thing's id stays. The pass over all moving things has one name to read (`walk`) and one
  to change a motion (`walk_motions`). The second gives the place, the speed and the last place of each copy to change,
  and its tier and its stay to read only (★ CORRECTED at the build: the law's pass reads them). So no pass can change a
  tier behind the index.
- A text fence in `crate_isolation.rs` refuses both names in the module of the steps. ★ CORRECTED at the build, before
  its run: it reads each production source of vd-sim, vd-node and vd-bins, and only three listed modules may make a
  pass, each with its reason: the law's step, the containment, and the fold of the areas of interest. The exactness
  check of item 5 is a whole pass, so the fence refuses it there too. The new module joins the three older fences (a
  realm's own place, the law, the kinds).

**4. What stays a pass, and why.**
- The law's step and the containment's scan visit each moving thing at each tick. Each of them works on each thing: it
  moves, and its new place is tested. They are not steps of a hand-over.
- Two passes of each tick read the things AT REST too: the containment's list of the things that live here, and the fold
  of the areas of interest. Both are older than slice 2. The containment's is registered as D-PHYS-1 (pppp); the fold's
  is S1.8's (qq), with 0.105 µs a thing (★ CORRECTED: this text first gave one letter to both). Item 6 measures them.
  Example: 10 000 crates rest on the home planet, and the planet's shard visits each one twice a tick, although none of
  them moves.
- ★ FOUND WHILE READING, older than slice 2: A STEP OF A PLAYER'S HAND-OVER SEARCHES THE PLAYERS OF THE SHARD. Their
  book is kept by the session, and the steps name the thing: the demote, the flush, the crossing, the promote and the
  late checks each search it. The release of a hull passes the table of the areas of interest once. A shard passes its
  players several times in each tick in any case, so one search costs less than a tick already pays. Registered as
  D-PHYS-1 (qqqq); item 6 measures it; its cure is an index by the thing in that book.
- The orchestrator's scan of the deadlines passes all live hand-overs at each tick (older; its own text says so). Item 6
  measures it, with a rule written before the run.

**5. The gates, each written before its run, with the prediction.**
- G-INDEX (vd-sim, both shard kinds, exact). The instrument: the map holds one copy of hand-over B that the index knows,
  and 1 000 more copies of B that only the map knows. A step that reads the index acts on 1 copy; a step that walks acts
  on 1 001. Read for ten steps (★ CORRECTED: the text said nine, and it named ten): the emit, the re-drive, the release,
  the retire, the abandon before and after the release, the old discard, the self-fence's count, the promote, and the
  discard of one copy. Predicted on today's code: 1 001 at each step except the last two, which read 1 (the instrument's
  control). After the build: 1 at each.
- THE INDEX IS EXACT (G-INDEX-EXACT). (a) vd-sim, both shard kinds: after each step of a run through every change of a
  tier, both indexes equal the indexes built from the copies whole. (b) The harness asserts the same after each step of
  each shard in every topology test, as it does for the go-tokens (§3.71). ★ ADDED at the build: each tick of each rig
  of vd-sim asserts it too, and the check has its own control (an entry that is missing, and an entry too many).
- G-SAME-MESSAGES (vd-sim, both shard kinds, exact): a book with five copies that wait to leave in three hand-overs (one
  of them refused by the source's own check) and three copies that wait for their promote. The test states each message
  of the tick, in its order. Predicted: PASS on today's code and after the build.
- THE NO-WALK FENCE (text; ★ CORRECTED with item 3): no production module outside the list makes a pass over the book,
  and each listed module makes one. Its planted controls come first.
- G-BURST a (vd-sim, both shard kinds, exact): 10 000 things at rest, 1 000 that move, and 100 hand-overs each way at
  once. Required: the peaks are 100 copies that left, 100 released and 100 that wait for their promote, 300 rows, and no
  kept, waiting or pending step (★ CORRECTED with the gate's code: a copy waits to leave only inside one tick, because
  its grant and the emit run in the same tick); after the rows' life, 32 ticks in this gate, each of them is 0; the 10
  000 things at rest are the same bit for bit.
- G-BURST b (vd-tests, the shipped path, exact): 1 000 crates drift in System 7. At once 100 of them cross out into the
  galaxy and 100 others cross from the galaxy into System 7. Required: at each tick each crate has a copy at some shard,
  and no crate has two holders; the peaks are 200 live hand-overs and 200 go-tokens at the orchestrator, and at each of
  the two shards 300 rows, 100 released copies and 100 copies that wait for their promote (★ CORRECTED with the gate's
  code: the text said 600 rows and 100 waiting copies at each shard, and 600 is the sum of the two); after the rows'
  life each count is 0, with no saga record and no token record in the store; the first, the middle and the last crate
  of each group move bit for bit as the same crate that crosses alone.
- G-STORE-COUNT (vd-node, exact): the orchestrator's store operations for one loose hand-over from its request to its
  end. Predicted: four writes and one removal of the saga's record, one write and one removal of the token's.
- G-COUNT FOR EACH THING (vd-tests, the shipped path): a player, a crate and a hull with its pilot cross out, back and
  out (the flights of G-RETIRED). After the rows' life no hand-over's set holds anything, and the store holds no saga
  record and no token record. Predicted: PASS on today's code. The one exception stays D-36: a player that a re-home
  brought back keeps one live hand-over, and G-REHOME-AGAIN states that count.

**6. The measurements (a release build on this Mac; five runs each, the middle one is the reading, with the spread).**
The computer runs other programs, so a time is a reading with its load, and the counts of item 5 decide.
- c1, the steps of one busy tick beside 10 000 moving things: 100 releases, 100 retires, 100 promotes, one emit of 100
  copies and one re-drive of 100. Tolerance after the build: 1 ms together. Predicted: 5 to 40 ms today, 0.1 to 0.3 ms
  after.
- c2, the emit and the re-drive in a tick in which nothing crosses, beside 10 000 moving things. Tolerance after the
  build: 1 µs together. Predicted: 50 to 400 µs today, under 0.2 µs after.
- c3, the whole tick with 10 000 things at rest, and its two passes over them, each alone: a reading. Predicted: about 1
  ms, by S1.8's 0.105 µs a thing. ★ ADDED after the first reading: the two passes in turn, because the two alone did not
  add up to the tick.
- c4, one demote of a player beside 1 000 players ((qqqq)): a reading. Predicted: under 20 µs.
- d, the orchestrator's deadline scan with 100, 1 000 and 10 000 live hand-overs and none due. Tolerance: 100 µs at 1
  000, which is about 3 000 hand-overs a second at 16 ticks each. THE RULE: inside it the scan stays as it is; over it a
  queue in the order of the deadlines becomes its own item, with its own design. 2g builds no such queue.
- THE RULE FOR (mmmm), the token as a reading of its saga: the separate token of PLAN.md stays, unless its records cost
  a store commit of their own or more than half of a hand-over's store operations. Predicted: no commit of their own,
  and 2 of 7 operations, so it stays.

**7. The controls, after the green runs, one at a time.**
- One change of a tier leaves its entry behind: the exactness gates FAIL, in vd-sim and in the harness.
- The release walks the map again: G-INDEX FAILS at the release alone, and the no-walk fence names the line.

**8. What a crash loses, and the cost (PH35).** Nothing changes: the index lives in the shard's memory with the copies
that it names, and a new life starts with both empty. A copy costs one entry while it is in a hand-over, and one move of
that entry at each change of its tier: two at a source and one at a destination. A thing at rest, a free thing and a
tick with no hand-over pay nothing.

**9. The order.** The gates and the measurements with the game's code unchanged: the red runs and the "before" readings.
Then the book's module, the index and the fence (vd-sim), then the harness's check. Then the targeted runs (B74), the
controls, the measurements, and §3.76 with the readings.

### 3.76 PH48: slice 2's part 2g, the acceptance: the readings (2026-12-17; rulings PH46 to PH48; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's word)

The design, the gates and the predictions are in §3.75. Each reading here is RUN, in the debug build, unless it says
otherwise.

**1. The runs with the game's code unchanged.**
- vd-sim: G-INDEX FAILED as predicted, on both shard kinds: 1 001 copies at each of the eight steps that walk, and 1 at
  the promote and at the discard of one copy. G-SAME-MESSAGES and G-BURST a PASSED as predicted.
- vd-node: G-STORE-COUNT PASSED as predicted: four writes and one removal of the saga's record, one write and one
  removal of the token's, and one commit a tick with a hand-over or without one.
- vd-tests: G-COUNT FOR EACH THING PASSED as predicted. After the flights of a player, a crate, and a hull with its
  pilot, no shard holds anything of their hand-overs, and the orchestrator's store holds no record of them.
- vd-tests: G-BURST b FAILED at its first run, by a defect of its own fixture: the edge of System 7 stood 20 m from its
  centre, so the crates that came in flew out again on the far side inside the gate's rest. ★ CORRECTED to 60 m: PASS.

**2. What was built.** No new field and no new arm.
1. THE BOOK'S OWN MODULE (`stub/loose_book.rs`): the record of one copy, its tiers, the four parts of the book, and the
   indexes. Its maps are private. `stub/transient.rs` keeps the steps only.
2. THE INDEX BY HAND-OVER: one entry (the tier, the hand-over, the thing) for each moving copy in a hand-over. The
   book's own insert, removal, change of a tier, promote and clear are the only ways to change a tier, and each one
   moves the entry. The emit, the re-drive, the release, the retire, the abandon, the old discard and the self-fence's
   count each read their own range of it.
3. THE FENCES (`crate_isolation.rs`): the no-walk fence of §3.75 item 3, and the book's module in the three older ones.
4. THE HARNESS'S CHECK (`Topology::step`): after each step of each shard, in every test that uses the topology, each
   index of the shard's book equals the index that is built from its copies. Each tick of each rig of vd-sim asserts the
   same. The check is `indexes_are_exact`; it takes the place of 2c's `stay_index_is_exact` and reads both indexes.

**3. The green runs, with the build** (the whole targeted set again after the controls of item 4, on the final code).
- G-INDEX PASSES: 1 at each of the ten steps, on both shard kinds. G-INDEX-EXACT PASSED at its first run: 26 steps
  through every change of a tier, on both shard kinds. G-SAME-MESSAGES, G-BURST a and b, G-STORE-COUNT and G-COUNT FOR
  EACH THING PASS.
- vd-sim 870 PASS (13 ignored: readings that a person starts), vd-harness 101 PASS, vd-node 241 and 5 PASS, vd-wire 110
  and 7 PASS.
- vd-tests as a whole: 148 PASS and 3 FAILED. The three are registered and older than this part: M4 (f), and the frame
  file's two. The matrix of real crossings reads 25 of 26.
- `cargo fmt` clean; clippy with `-D warnings` clean on vd-sim, vd-harness, vd-node, vd-wire and vd-tests.

**4. The controls: one defect in each run, then the code put back.** Each as predicted.
- A change of a tier leaves its old entry behind: G-INDEX-EXACT FAILED at its first step, at a star system's shard. The
  test stops there, so the planet's kind was NOT REACHED in this control. The check of the indexes also stopped 10 other
  tests of vd-sim (RUN in six of its test modules), the composed crossing in vd-harness, 12 of 13 in `p3_transient`, and
  8 cells of the matrix, each with a loose thing in it. G-INDEX PASSED, as predicted: it reads the steps, not the
  index's upkeep.
- The release walks the book again: G-INDEX FAILED at the release alone (1 001 on both shard kinds, and 1 at the nine
  other steps), and the no-walk fence named the file and the line. ★ Every other gate that ran reads as on the good
  code, because a walk finds the same copies: five test modules of vd-sim PASSED, and the matrix reads 25 of 26 with M4
  (f) red, as before. So only these two gates can see a walk.
- After the second control both files are the build's again (their hashes agree).

**5. The burst** (PH46's question: *"Will that solution work on scale, on the high load?"*).
- G-BURST b, by the shipped path. 100 crates fly out of System 7 into the galaxy, and 100 others fly from the galaxy
  into System 7, all in the same tick, beside 900 crates that stand there. At each tick each crate has a copy at some
  shard, and none has two holders. The peaks: 200 live hand-overs and 200 go-tokens at the orchestrator, and at each of
  the two shards 300 rows, 100 released copies and 100 copies that wait for their promote. After the rows' life nothing
  is left: no row, no copy, no hand-over, no token, and no record in the store. The first, the middle and the last crate
  of each group fly bit for bit as the same crate that crosses alone.
- G-BURST a, at one shard of each kind: the same peaks beside 10 000 things at rest, and not one bit of those things
  changes.

**6. The measurements** (a release build on this Mac; the computer ran other programs too, load 36 to 39; three rounds,
before and after in turn; each number is the middle of five runs).

| Reading | Before | After | Its rule |
|---|---|---|---|
| c1, the steps of a busy tick beside 10 000 moving things, together | 3 689 to 3 891 µs | 310 to 696 µs | 1 ms: PASS |
| of it, 100 releases | 1 755 to 1 824 µs | 33 to 78 µs | |
| of it, 100 retires | 1 578 to 1 868 µs | 25 to 64 µs | |
| of it, 100 promotes (by the index by stay since 2c) | 25 to 33 µs | 26 to 56 µs | |
| of it, the emit of 100 and the re-drive of 100 | 282 to 297 µs | 227 to 499 µs | |
| c2, the emit and the re-drive in a tick with no hand-over | 34.1 to 39.3 µs | 0.095 to 0.104 µs | 1 µs: PASS |
| c4, one demote of a player beside 1 000 players (code not changed) | 1.0 to 1.3 µs | 1.2 to 1.3 µs | a reading |
| d, the scan of the deadlines with 1 000 live hand-overs (code not changed) | 2.2 to 3.2 µs | 2.2 to 2.3 µs | 100 µs: PASS |

- c1's shard holds 100 copies at each of the four places of a hand-over, so each of the five steps acts 100 times in the
  tick. What is left of c1 is the work of the steps themselves: the emit builds 100 batches, and the re-drive builds 100
  acknowledgements.
- The predictions. Met: c2 after the build, c4, and the tolerance of d. MISSED: c1 before (5 to 40 ms) and after (0.1 to
  0.3 ms), c2 before (50 to 400 µs), and c3 (about 1 ms). Each tolerance holds.
- d with 10 000 live hand-overs: 26 to 34 µs. By the rule of §3.75 the scan stays as it is.
- c3, 10 000 things at rest and no hand-over: the tick takes 2.65 ms before and 2.75 ms after (the spreads 0.13 and 0.22
  ms, so no change), against 2.4 µs with no loose thing. The containment's pass alone takes 0.75 to 0.84 ms, the fold
  alone 1.43 to 1.64 ms, and the two in turn 2.62 ms: they are the whole tick. The reading times the shard's own
  schedule, so the test rig's check of the indexes is not in it. That is about 0.27 µs a thing, 2.5 times S1.8's 0.105
  µs at 2 400 things. Example: 10 000 crates rest on the home planet, none of them moves, and they take 13 % of each 20
  ms tick of the planet's shard.
- THE RULE FOR (mmmm): the token's records cost no commit of their own, and 2 of the 7 store operations of a hand-over.
  So the separate token of PLAN.md stays.

**7. THE ACCEPTANCE OF SLICE 2: the conditions of PH47 and PH48 against the evidence** (the track's reading, NOT RULED).
- ROBUST AND DURABLE. No thing is lost or doubled in the burst (G-BURST b), under late copies of every step after the
  rows left (G-RETIRED), after a lost grant (G-LOST-GRANT), and when a machine dies (the crash matrix, the
  orchestrator's kill, G-TOKEN-RESTART). An adopt id does not repeat across the lives of a shard: each life starts at a
  random draw of the operating system (G-ADOPT-ID). THE LIMITS: the late pair of a loose thing after two restarts can
  make a second holder ((cccc); its cure needs new data, an SL6 question, not asked); the abandon destroys a thing that
  its living source still holds ((oooo), the owner's word); a player that a re-home brought back has no stick ((kkkk),
  F4); a thing lives in the memory of its shard only (PH35, the owner's later topic).
- SCALABLE. No step of a loose thing's hand-over walks the things of the shard, and each kept set is empty after its
  hand-overs end. Slice 2 adds no pass over things, rows, hand-overs or children to a tick. THE PASSES THAT STAND, each
  older than slice 2 and measured here: the orchestrator's scan of the deadlines reads each live hand-over; the
  containment and the fold read each thing at rest ((pppp), (qq)); a step of a PLAYER's hand-over searches the players
  of the shard ((qqqq)). ★ The scan of the deadlines is an exception to PH48's words, as the track read them ("no pass
  in a tick walks … the sagas"). It stays by the rule that §3.75 wrote before the run: 2.2 to 3.2 µs at 1 000 live
  hand-overs, inside 100 µs. Two kept sets have an exception. A player that a re-home brought back keeps one live
  hand-over ((kkkk)). The orchestrator's lists of ended programs grow with time ((nnnn)): they are older, and no
  hand-over makes an entry there.
- LAWFUL. Parts 2d to 2g add no new data and no new arm (SL6). The modules of the steps name no kind of a thing (HR2),
  no place of a realm's own (SL1) and no law of motion (SL4); the text fences read the new modules too.
- GENERIC. A player, a crate, and a hull with its pilot cross by one machinery, and none of them leaves anything behind
  (G-RETIRED, G-COUNT FOR EACH THING). Each gate at a shard reads the same on two shard kinds (HR4).

**8. A crash and the cost (PH35, PH48).** As designed (§3.75 item 8). The index lives in the shard's memory with its
copies, so a crash loses nothing more than before. The cost: one entry for each copy in a hand-over, and one move of it
at each change of its tier. A thing at rest, a free thing and a tick with no hand-over pay nothing (c2).

**9. What this ends, what is registered, and what is owed.** 🟩 CURED: D8 and (ppp), with the older note of D-7c that
asked for the same index and for this burst (SCALE-1). ★ SLICE 2's BUILD IS COMPLETE: parts 2b to 2g, all committed and
pushed (PH49, PH50). Registered: (pppp), (qqqq). Owed: HR5's coverage of 2b to 2g, the cluster gates and the window
session (the owner's word, B74). NEXT, the track's recommendation: F4, the stick of a player that a re-home brought
back; then one move onto the new `perf` ((llll)).

### 3.77 PH50: F4, the stick of a player that a re-home brought back (D-36, D-PHYS-1 (kkkk)): the design and the gates before the code (2026-12-17; ruling PH50; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH51's word)

NOT A RULING. F4 is the physics plan's section 4.1. Each fact is read in the code and NOT RUN, unless it says RUN. F4
needs no new field, no new arm and no new wire minor, so it has no SL6 question (item 8).

**1. The fault.** A player flies from System 7 into the galaxy. The directory names the galaxy's shard as the holder,
and then that shard dies. The orchestrator gives the player back to System 7 at the next fence (the re-home, D-37). RUN
(§3.70 item 7): the player is back after 35 ticks, and then no key helps it. The suit stops a player in 1 tick when the
stick is let go, but 60 ticks later this player still flies on at 2 m/s. The cause: at the commit the gateway learned
that the galaxy's shard holds the player, and nobody tells it more. So it sends each stick to the dead shard.
- The same cause holds the hand-over open without end, because the gateway waits for a picture from the dead shard. The
  open hand-over sends the re-home again at each 8 ticks (RUN: 64 copies in 512 ticks). It is the one exception to
  PH48's bound on each kept set.
- ★ A SECOND FORM, NOT RUN. The galaxy's picture reached the client before the galaxy died, but the galaxy's word
  "promoted" did not reach the orchestrator. The gateway then reports a picture at each tick, so the hand-over ends. At
  its end the gateway closes the picture of System 7, because it takes the galaxy's shard as the holder. The player then
  has no picture and no stick.
- ★ A THIRD FORM, for a hull, NOT RUN (a fault of F1, §3.37 to §3.39). At each commit of a hull the orchestrator writes
  a note: this child moved to this parent. The note always names the destination of the hand-over, also at the commit of
  a re-home. So System 7 holds the hull, but the realm lifecycle keeps the hull under the galaxy, and the gateways tell
  those aboard that the dead galaxy is the hull's parent.

**2. One rule for each thing that can cross** (PH47). WHOEVER A COMMIT TOLD WHERE A THING WENT IS TOLD WHERE ITS RE-HOME
TOOK IT.

| Who is told at a commit | By what | At a re-home today | With F4 |
|---|---|---|---|
| the gateway of a player | `CommitAuthority` | nothing | the directory's head of the player |
| the new holder, that the player's client comes | the input slot from the gateway | nothing | the same input slot |
| the gateway, that the new holder shows the player | `SubscriptionReady` from the new holder | nothing | the same word |
| the realm lifecycle, and the gateways of those aboard a hull | the note "this child moved to this parent" | the note names the dead destination | the note names the parent that holds the hull |
| the hull's own shard | the head of the hull, which it reads by itself, and the lineage statement of the new parent | the same two | no change; a gate runs it |

A loose thing has no re-home: its hand-over ends at its source ((oooo), the owner's word is owed).

**3. Why the directory's head.** The directory is the only commit point, and each reader believes a head by its fence.
The gateway reads the heads of its sessions and of the realms on the same lane today. F4 adds one key to them. Refused:
- the gateway asks for the head when a shard does not answer: one question for each session at each beat, and a second
  detector of deaths, in the gateway;
- the new holder says to the gateway "I hold the player": a shard never makes itself the holder; the directory decides;
- a second `CommitAuthority`: it names no destination, so it needs a new field (SL6);
- a whole new hand-over: its source is dead and cannot take part.

**4. The orchestrator.**
- At the commit of a re-home, and at each re-drive of it, the orchestrator sends the head of the thing to the gateway of
  the session too. The head is read from the directory at that moment, so a re-driven head is never old. A hull's
  hand-over has no gateway, so it sends none.
- The note of a hull's commit names the parent and the node that hold the hull after the event. One pure function gives
  them: the re-home's target with the realm of the flushed pose where the commit is a re-home's, else the destination of
  the hand-over.
- No head goes out before the release. The lane keeps its order and sends a message again after a broken link, so the
  gateway reads the head before the release of the same hand-over.

**5. The gateway.**
- It finds the session by the player's number with a new index: one row for each session in the world, written at the
  attach, removed with the session. No walk.
- It keeps one new fact on the session: the newest fence at which a commit or a head gave the player its shard. A head
  acts only where its fence is newer. So a late head of an older hand-over moves nothing.
- A head does nothing while a newer hand-over of the player stands before its own commit: that commit moves the route by
  itself. If that hand-over aborts, the next re-driven head moves the route. So a head never touches a cut.
- The move is ONE function, and the commit and the head both use it (HR3): send the input slot to the new holder, move
  the route, keep the fence, claim the new shard, and name the shard that the player leaves.
- The open hand-over then takes the new holder as its destination, so its wait for the picture reads a living shard and
  the hand-over ends. The gateway closes the picture of the shard that the player leaves, where one is open.
- Where the new holder's picture is open already (System 7 is the old source), the gateway points the avatar, the eye
  and the chain of realms at it again. One function does it, and a new picture uses the same one.
- ★ ONLY THE ROUTE'S OWN SHARD SPEAKS FOR THE PLAYER. The word "the player is here" (`SubscriptionReady`) from a shard
  that is not the route's own moves nothing, and a counter counts it. Example: the galaxy's shard was only cut off; the
  orchestrator took it as dead, and the player came back to System 7; then the link is good again, and the galaxy's old
  word reaches the gateway. Today that word moves the avatar to the galaxy's old copy. A lawful word always comes from
  the route's own shard, because a holder is promoted only after the gateway's `Committed`. The rule has no exemption
  before the first commit: an older unit test that sends the word with no commit gets the commit first.
- Three counters, each in the admin view: heads that moved a route, heads that moved nothing, and words of a former
  holder that were refused.

**6. The shard.**
- The word "the player is here" gets one function. Beside the promote it gets two more callers: (a) each landing of a
  re-home whose body has a client; (b) an input slot that meets a player who lives there already. Item 7 shows that each
  of the two is needed.
- THE JOIN. A shard that held nothing of the player lands it with no client, under a key made from the player's number.
  The gateway's slot comes one tick later, under the key of the session. Today that slot makes a SECOND body for one
  player. With F4 the slot first looks for the body with no client (one lookup) and takes it: the key of the session,
  the gateway, the account, the session's fence and the number of the last stick. The row of the ghost book gets the new
  key too.
- So one player has at most one body in both orders of the messages.

**7. The order of the messages.** T is the tick of the re-home's commit, for a player that comes back to System 7.

| Tick | What happens |
|---|---|
| T | the orchestrator sends the re-home and the head to System 7, and the head to the gateway |
| T + 1 | System 7 lands the player; the gateway moves the route, sends the slot, and reports the picture, because the picture of System 7 is open |
| T + 2 | System 7 reads the slot and the first stick; the orchestrator sends the release |
| T + 3 | the gateway does not close the picture of the player's own shard (the rule of a hand-over inside one node: one count and one warning), and it answers |
| T + 4 | the hand-over is at its end |

- The re-home comes after the slot. At the old source the kept body flips in place, and the slot changed nothing. At a
  shard that held nothing, the slot made an empty body, the re-home lands on it, and (a) says the word.
- The head to the gateway comes late. The word of (a) is refused, because the route still names the dead shard. The next
  head comes at most 8 ticks later, the slot follows it, and (b) says the word.
- ★ A window that stays (to register). In the second form of item 1 the orchestrator can send the release 2 ticks after
  the re-home. If the orchestrator dies then, and the link to the gateway did not carry the head yet, the restart sends
  only the release. The stick then stays dead until the next crossing.

**8. The data, a crash, the cost.**
- SL6. The gateway is not a realm (the clarification of SL2, 2026-08-24). The arm (`DirectoryReply::Head`), its sender,
  its receiver and its lane exist. The head says which node holds the player, at which fence; the gateway learns the
  same at each commit today. An older gateway ignores the head of a player.
- A crash (PH35). The orchestrator: the open hand-over is in its durable store, and its next re-drive sends the re-home
  and the heads again. The gateway: its sessions are in its memory only, as today. The new holder: the player is lost
  with it, or the open hand-over brings the player home once more, at the next fence (the owner's later topic).
- The cost (PH48). One re-home costs one message more at its commit and at each 8 ticks while it waits, one lookup, one
  slot and one word. A session costs one row of the index. Nothing is added for each thing, and nothing in each tick.

**9. What F4 does not cure.** Each item is older than F4 and read in the code. Each one gets its letter with the
readings. The track proposes them as one later fix (F6), after F5.
- THE LOG-OUT. A player that logs out after the commit and before the end of its hand-over leaves the hand-over open
  without end (D-23's form after the commit). After a re-home its body stays in System 7 with no client (D-34). It can
  happen at each crossing, and in an outage it is the likely act of a player.
- OVERTAKEN. The next hand-over of the player starts at the gateway before the end of the one before it. The older one
  then closes no picture, or it waits without end.
- A destination that starts again under its own node number inside a hand-over never gets its input slot again.
- A destination that was only cut off and that promotes late is a second holder (the class of F1c).
- The wait for the picture asks whether the sessions of that shard got a frame, not whether this player's session did.
  And it walks all sessions for each open hand-over at each tick.
- The window of item 7.

**10. The gates, each written before its run, with the prediction.**
- G-REHOME-STICK (vd-tests, the shipped path, exact), on two pairs of realms (HR4): out of System 7 with the death of
  the galaxy's shard, and out of the planet with the death of System 7's shard. The test counts the ticks from the
  client's change of the stick to the player's change of speed: before the player leaves, and after it is back.
  Required: the same count, and at most 3; the speed goes from 2.0 to 0.0 m/s; the stick inward then gives 2.0 m/s
  inward after the same count. Today: FAILED, the speed stays 2.0 m/s (RUN for the first pair). It takes the place of
  the pin of D-36.
- G-REHOME-ENDS (vd-tests, exact): no hand-over stays. G-REHOME-AGAIN's count of the hand-overs that stay goes from 1 to
  0 for a player, as for a hull, and its claim (e) reads no copy of the re-home. The exception in G-COUNT FOR EACH THING
  goes away. Predicted: the player is back, with its hand-over at its end, at most 40 ticks after the death (35 ticks
  today, with the hand-over open).
- G-REHOME-PICTURE (vd-tests, exact): the second form of item 1. The test holds the galaxy's messages to the
  orchestrator, waits for the galaxy's picture at the client, and then the galaxy's shard dies. Required after the
  return: the one open picture is System 7's, frames come on it, the chain of realms is the galaxy and then System 7,
  and the stick works as in G-REHOME-STICK. Today: FAILED, no picture is open on a living shard.
- G-LATE-HEAD (vd-connection-plane, exact, and vd-tests on the shipped path): the player is back at fence 3, the
  galaxy's shard lives again, and the player is in the galaxy at fence 4. Then a copy of the head at fence 3 comes to
  the gateway. Required: the stick still works in the galaxy, and the count of heads that moved nothing rises by 1.
- G-ONE-BODY (vd-sim, on both shard kinds, exact): (i) the landing, then the slot; (ii) the slot, its grant, then the
  landing; (iii) the kept body flips, then the slot. Required: one body in each order, with the same place, speed,
  records, fence, gateway and number of the last stick in (i) and (ii); the word is said once in (i), by the slot, once
  in (ii), by the landing, and twice in (iii). Today: (i) has two bodies, and no order says the word.
- G-FORMER-HOLDER (vd-connection-plane, exact; a reading in vd-tests): a word from a shard that is not the route's own
  moves nothing after a commit, and it is counted. The reading: the galaxy's shard is only cut off until the player is
  back in System 7. It also reads whether the galaxy then simulates a second player (item 9), and for how long.
- G-REHOME-PARENT (vd-node, exact; vd-tests on the shipped path): after a hull's re-home the note names System 7 and its
  node; the lifecycle's row of the hull stands under System 7; the chain of the pilot is the galaxy, System 7, the hull;
  the pilot's push turns the hull at 2 m/s². Predicted today: the note, the row and the chain name the galaxy; the push
  works.
- THE LOG-OUT (vd-tests, a reading that states a defect): the player logs out in the outage. Predicted: one hand-over
  stays open, and one body stays in System 7 with no client.
- The unit gates: each arm of the gateway's code (HR5); the index holds exactly the sessions in the world after a login,
  a crossing, a re-home and a log-out; the claims on the shards come back to 0; the orchestrator sends the head at the
  commit and at each re-drive, and none for a hull.

**11. The controls.** One at a time, each must FAIL a gate: the orchestrator's head off (G-REHOME-STICK); the check of
the fence off (G-LATE-HEAD); the rule of the route's own shard off (G-FORMER-HOLDER); the join off (G-ONE-BODY (i)); the
word of the landing off (G-ONE-BODY (ii)); the word of the slot off (G-ONE-BODY (i)); the hull's note as today
(G-REHOME-PARENT).

**12. The order of work.** The tests first, with their red runs on today's code. Then the orchestrator, the gateway and
the shard in one step, because the gateway's slot makes a second body without the join. Then the controls, the targeted
runs and the readings (§3.78). HR5's coverage run, the cluster gates and the window session stay owed (B74).

### 3.78 PH50: F4, the stick of a player that a re-home brought back: the red runs, the build, its controls and the readings (2026-12-17; ruling PH50; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH51's word)

The design, the gates and the predictions are in §3.77. Each reading here is RUN, in the debug build, unless it says
otherwise. In each player's cell the player flies out at 2.0 m/s. "The stick 3 and 3" means: the player stops 3 ticks
after the client lets the stick go, and it flies inward 3 ticks after the client pulls the stick.

**1. The red runs, on the game's code before F4.**
- G-REHOME-STICK and G-REHOME-ENDS, on both pairs of realms: FAILED as predicted. Before the player leaves, the stick is
  3 and 3. The player is back 35 ticks after the death, it flies on at 2.0 m/s, and no key changes its speed. Its
  hand-over stays open without end.
- G-REHOME-PICTURE: FAILED as predicted. The one open picture is the dead galaxy's, the chain of realms names the
  galaxy, and the client draws the player 18 ticks old. The player has no picture and no stick.
- G-REHOME-PARENT: FAILED as predicted at the pilot's chain, which names the dead galaxy as the hull's parent.
  ★ CORRECTED: the prediction said that the lifecycle's row names the galaxy. The hull has two rows, one under System 7
  and one under the dead galaxy (item 2).
- G-ONE-BODY: FAILED as predicted on a star system's shard (the test stops there). In the first order the player has two
  bodies, and the stick reaches the empty one. No order says the word.
- G-LATE-HEAD: FAILED, because nothing counted the late head yet. The three gates of the orchestrator: FAILED as
  predicted.
- G-FORMER-HOLDER: the galaxy's shard STOPPED (item 2). THE LOG-OUT: as predicted.

**2. Four faults that these runs found. Each one is older than F4.**
- ★ A LATE PROMOTE STOPPED THE GALAXY'S SHARD (the guard of part 2b, §3.61). The galaxy's shard is only cut off when a
  player arrives at fence 2, so the player goes home at fence 3. Then the links are good again, and the order to promote
  comes late: the galaxy now owns a second body of the player. The player flies into the galaxy again at fence 4. The
  next order to promote finds a body that this shard owns at an older fence. The guard did not know that state, and the
  shard stopped, and everyone in the galaxy lost it. 🟩 CURED: that body takes the new fence and the arriving records,
  and it is the player's one body there (G-OLDER-BODY).
- ★ A BODY WITH NO CLIENT ASKED FOR A CROSSING. After a re-home to a new shard the body stands for one tick with no
  client. Where it leaves the realm in that tick, its shard asked under a key that no session has. The orchestrator can
  start nothing for such a request, and the request kept the player's own one back for 228 ticks (11.4 s). 🟩 CURED: a
  body with no client asks for no crossing. It asks in the tick when its input slot comes (G-NO-CLIENT).
- ★ A HULL HAS TWO LIFECYCLE ROWS AFTER EACH ORDINARY CROSSING. The last keep-alive of the old parent comes one tick
  after the commit and makes a row under the old path again. RUN over 1 600 ticks with three crossings of a hull: one
  row at a commit, two rows one tick later, two rows at the end. NOT CURED, registered as (xxxx): the right cure refuses
  a demand from a realm that is not the parent, and the owner's ruling of 2026-08-15 (item 11) keeps that check an
  observer. F4's note moves every row of the hull, so one row stands after a re-home.
- ★ AN OLD CROSSING REQUEST IS SAID AGAIN after the thing came back inside its realm. 🟩 CURED: §3.79.
- ★ ADDED: the cells of a review found a fifth one, THE FROZEN PICTURE: a shard that starts again under its own number
  shows a still picture. 🟩 CURED: §3.80.

**3. The fixtures that were corrected** (★ CORRECTED; each one is a fault of a test, not of the game).
- The first runs of the cells: the held link closes at the galaxy's promote, not at the commit; a player that was cut
  off flies inward after its return, else it crosses again by itself; the coordinates of the hull's rig start at the
  galaxy, so the chain after the return starts there too; the gate reads every row of the hull, not the first one.
- G-FORMER-HOLDER lets the stick go for its wait of 600 ticks. With the stick of F4 the player flew out again in that
  wait.
- §3.77 item 5 named one older unit test that says "the player is here" with no commit before it. There are 11 of them.
  Ten get the commit first, and each keeps its claim. The test of the roster keeps its word with no commit, and reads
  that the gateway knows the sender as a shard, refuses the word and counts it (before: it opened a picture).

**4. What was built.** No new field, no new arm, no new wire minor.
1. THE ORCHESTRATOR sends the directory's head of the player to the gateway of its session with each re-home and with
   each re-drive of it. The note of a hull's commit names the parent and the node that hold the hull after the commit.
   The lifecycle's move takes every row of the hull and makes one of them.
2. THE GATEWAY finds the session by the player's number (one new index, one row for each session in the world). The
   commit and the head move the route by ONE function. A head acts only where its fence is newer, and it keeps out while
   a newer hand-over stands before its commit. The open hand-over then waits for the picture of the new holder, the
   picture of the dead shard closes, and the avatar, the eye and the chain of realms go to the holder's picture where
   that one is open.
3. ONLY THE ROUTE'S OWN SHARD SPEAKS FOR THE PLAYER: the word "the player is here" from another shard moves nothing, and
   a counter counts it.
4. THE SHARD says that word by one function at three places: a promote, a landing of a re-home whose body has a client,
   and an input slot that meets a player who lives there. THE JOIN: the slot takes the body that landed with no client.

**5. The gates that were ADDED to §3.77 item 10**, each written before its own run: G-OLDER-BODY, G-NO-CLIENT and the
join at a player's own restarted shard (vd-sim, both shard kinds); one row of two, in both orders (vd-sim), and the move
of every row (vd-node); G-FORMER-HOLDER b, in which the player flies into the cut-off galaxy again (vd-tests); nine unit
gates of the gateway's arms; and G-TRUE-REQUEST (§3.79).

**6. The green readings.**

| Gate | With F4 | Before F4 |
|---|---|---|
| G-REHOME-STICK, out of System 7 and out of the planet | back after 35 ticks; then the stick is 3 and 3, as before the player left | no key acts |
| G-REHOME-ENDS (at most 40 ticks) | a player's hand-over ends 38 ticks after the death, a hull's 36 | never for a player, 36 for a hull |
| G-REHOME-AGAIN, a player | in the galaxy 47 ticks after its shard lives again, at fence 4; System 7 gets no copy of the re-home | 64 copies in two lives of the rows |
| G-REHOME-AGAIN, a hull | in the galaxy after 40 ticks, at fence 4 | the same |
| G-REHOME-PICTURE | back after 33 ticks; the one open picture is System 7's; 10 frames in 10 ticks; the client draws the player 3 ticks old; the chain is the galaxy, System 7; the stick 3 and 3 | no frame, no stick |
| G-LATE-HEAD | in the galaxy again at fence 4; the late head of fence 3 moves nothing and is counted; the stick there 3 and 3 | the same stick, no count |
| G-REHOME-PARENT | the pilot's chain is the galaxy, System 7, the hull; one row, under System 7; the pilot's push turns the hull at 2.0 m/s² | the chain and one of two rows name the dead galaxy |
| G-FORMER-HOLDER | the galaxy's old word is refused once; the route, the picture and the chain stay with System 7; the stick 3 and 3 | the galaxy's shard stops |
| G-FORMER-HOLDER b | in the galaxy again after 43 ticks, at fence 4; one body there; the stick 3 and 3 | the galaxy's shard stops |
| G-ONE-BODY, both shard kinds | one body in each order, bit for bit the same; the word once, once and twice | two bodies in the first order; no word |
| G-OLDER-BODY and G-NO-CLIENT, both shard kinds | PASS, the older body bit for bit as a new one | FAILED |

- ★ THE SECOND HOLDER STAYS, as §3.77 item 9 said (RUN). The galaxy's shard is cut off for 120 ticks. One tick after the
  links are good again, System 7 and the galaxy both simulate the player, and the second body is still there 600 ticks
  later. It moves nothing at the gateway. It ends when the player flies into the galaxy again (G-FORMER-HOLDER b).
  Registered as (uuuu), the class of F1c. ★ ADDED: the client never draws that second body (§3.80 item 7).
- ★ THE LOG-OUT, the reading of an older defect, as predicted. The player logs out 5 ticks after the death. 600 ticks
  later one body with no client flies on in System 7, the gateway holds no session, and one hand-over is open.
  Registered as (rrrr).

**7. The controls**: one build with fourteen switches, one part off in each run.

| The part that is off | The gates that FAIL |
|---|---|
| the orchestrator's head of the player | its own gate; G-REHOME-STICK on both pairs, G-REHOME-AGAIN for a player, G-REHOME-PICTURE, G-LATE-HEAD, G-FORMER-HOLDER |
| the gateway's check of the fence | G-LATE-HEAD at the gateway and on the shipped path |
| the rule of the route's own shard | G-FORMER-HOLDER at the gateway and on the shipped path, one older gateway test |
| the join | G-ONE-BODY, the join at a restarted shard, G-NO-CLIENT |
| the word of the landing | G-ONE-BODY |
| the word of the slot | G-ONE-BODY, G-OLDER-BODY, the join at a restarted shard |
| the note of a hull's re-home | G-REHOME-PARENT at the orchestrator and on the shipped path |
| the promote onto an older body | G-OLDER-BODY, G-FORMER-HOLDER b |
| the move of every row | its own gate in vd-node, G-REHOME-PARENT |
| a body with no client asks for no crossing | G-NO-CLIENT |
| a head keeps out before a commit | its own gate at the gateway |
| the new destination of the open hand-over | two gates at the gateway; G-REHOME-AGAIN for a player, G-LATE-HEAD, G-FORMER-HOLDER b |
| the avatar in the holder's open picture | two gates at the gateway, G-REHOME-PICTURE |
| the close of the picture that was left | three gates at the gateway, G-REHOME-PICTURE |

- Each part that is off fails at least one gate. ★ Three predictions did not hold at first. With the head off,
  G-LATE-HEAD passed, because that cell sends its late head itself. With the rule of the route's own shard off,
  G-FORMER-HOLDER passed, because it did not read the count of the refused words. Both cells got that requirement, and
  both FAIL now. With the new destination off, G-REHOME-PICTURE passes: there the gateway reported the picture before
  the death, so nothing waits.

**8. The data, a crash, the cost (PH35, PH48).** As designed (§3.77 item 8). No new data crosses. A crash of a machine
loses nothing more than before. One re-home costs one message at its commit and one at each re-drive, one lookup, one
slot and one word. A session costs one row of the index. Nothing is added for each thing or in each tick (§3.79 item 7
states the cost of its own rule). ★ Three costs that the design did not state. The move of a hull's rows walks the
lifecycle's rows, at a hull's commit only (older). The landing of a re-home searches the players of its shard, as before
((qqqq)). A body with no client that stays outside its realm costs one count and one log line in each tick (only after a
log-out, (rrrr)).

**9. What this ends, and what is registered.** 🟩 CURED: (kkkk), which is D-36's wedge after a re-home; the second and
the third form of §3.77 item 1; and three of the four faults of item 2. ★ For the hand-overs, PH48's bound on each kept
set still has one exception, and it is older than F4: a hand-over whose player logs out after the commit stays open
(rrrr). Registered in D-PHYS-1, NOT CURED, for one later fix (F6, the track's proposal):
- (rrrr) the log-out; (ssss) the overtaken hand-over; (tttt) a destination that starts again under its own number gets
  no input slot; (uuuu) the late second holder; (vvvv) the wait for the picture asks about the shard's sessions, not
  about this player's, and it walks all sessions; (wwww) the window of §3.77 item 7;
- (xxxx) the second lifecycle row of a hull; (yyyy) the limits of §3.79; (zzzz) the index holds one session for each
  player: a note for P7, where a player can come back with a second session.

### 3.79 PH50: F4, a crossing request is said again only while it is true (G-TRUE-REQUEST): the fault, the rule, the gates and the readings (2026-12-17; ruling PH50; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH51's word)

Each fact is RUN, in the debug build, unless it says otherwise. One life of a request is 57 ticks (2.85 s).

**1. The fault, older than F4.** A player flies out of System 7 toward a galaxy whose shard is dead. System 7's shard
asks for the crossing, and the orchestrator refuses it. The player turns round and stands in System 7 again. The shard
says that old request again at the end of each life, 3 times more (228 ticks, 11.4 s in all), and it never asks whether
the player is still outside. Where the galaxy's shard lives again in that time, a hand-over starts for a player that
stands in System 7. A trace of G-FORMER-HOLDER showed it. It needs no re-home: each thing that turned away from a realm
whose shard comes up late has it.

**2. The rule.** A REQUEST IS SAID AGAIN ONLY WHILE IT IS TRUE. At the end of a request's life the shard reads its own
last scan. Where the thing is in another realm than the one that the request names, the shard takes the request back by
the one local abort. A thing that goes out again asks in that very tick, under the next attempt.
- Why at the end of a life and not at once: a healthy hand-over ends inside one life of its request, so no hand-over of
  this request lives at that moment. And a thing asks at most once in each life, so a player that flies in and out at
  the edge makes no storm of requests.
- A thing whose flush left the shard keeps its request, because its hand-over is on its way.
- The shard decides from what it holds. No new data, no arm and no word to the orchestrator (SL6). The rule names no
  kind of thing or realm. A loose thing has no request that stands: it asks anew from each scan, so it cannot have the
  fault (read in the code).

**3. The gates, each written with its prediction before its run.**
- At the shard (vd-sim, a player and a hull, on both shard kinds, exact), what the shard says at the end of a life: back
  inside its realm, nothing, and out again it asks at once; in a third realm, nothing, and the next tick asks for the
  right realm; still outside, the same request again; inside but with its flush gone, the same request again. And THE
  EARLY START: a hull's request is about the place that the hull reaches in one life, so a hull that flies out still
  asks before it is at the edge.
- On the shipped path (vd-tests, exact): a thing that a re-home brought back asks for the dead realm, comes back inside,
  and then the dead shard lives again. Required: no hand-over opens in 228 ticks, the directory names the home shard at
  one fence, a player's stick answers after 3 ticks, and the thing that flies out again crosses. Four cells: a player of
  System 7, a player of the planet, a hull on its way in, a hull inside.

**4. The red runs and the green runs.** Each red run FAILED as predicted.

| Cell | Before the cure | With the cure |
|---|---|---|
| a player, System 7 and the planet | a hand-over opens 58 ticks after the dead shard lives and is open for 32 ticks; the stick answers after 28 ticks | no hand-over; the stick answers after 3 ticks; out again, it crosses after 46 ticks |
| a hull on its way in | a hand-over opens after 8 ticks: the hull goes to the galaxy at fence 4 and comes back at fence 5 | no hand-over; out again, it crosses after 128 ticks |
| a hull inside | a hand-over opens after 30 ticks, and the hull goes and comes back the same way | no hand-over; out again, it crosses after 129 ticks |
| the shard, both things and both kinds | the old request again in each of the four cases | as required in each case |

- A second gain: a thing that turned into a third realm. Example: a player flies toward the dead galaxy, turns, and
  flies into the home planet's realm. The old request kept it out of the planet's realm for up to 228 ticks, now for up
  to 57 (the unit gate shows the new request; the ticks are read in the code).

**5. One change of the design at the build.** The first design asked in each scan whether the thing's flush left. Now
the scan writes only its own answer, and the question about the flush is asked at the end of the life. The scan does not
visit a hull at rest, and so no tick pays a lookup. ★ CORRECTED in two tests: the unit gate's helper dropped the hold of
a hull, and the hull's cell asked that the request still stands when the hull itself is inside. The shard takes that
request back earlier, so a hull has two cells. The older test of a graze now requires that its request is taken back
(`a_graze_continues_unharmed_and_its_request_is_taken_back`; before: said again 2 times, then given up).

**6. The controls**, each with its prediction written before.
- The rule off: both cases of the unit gate, the test of the graze and the four cells FAILED, as predicted.
- The question about the flush off: the unit gate FAILED at that case, and every cell passed, as predicted.
- The early start off: the gate of the early start and one older test FAILED, as predicted. ★ The prediction for the
  cell of the hull on its way in did not hold: it passed. Without the early start the hull asks later and flies 23 m
  farther out, and its last request ends when the hull itself is inside. So only the unit gate shows the early start.

**7. The cost and a crash (PH35, PH48).** One comparison for each thing that the scan reads, in each tick; one lookup at
the end of a request's life. A request lives in the memory of its shard with its thing, as before, so a crash loses
nothing more. Each request that is taken back is counted (`crossings_taken_back`).

**8. The limits, registered as (yyyy).**
- ★ THE QUICK TURN (RUN, two readings, as predicted). Every shard lives, and a thing turns back in the tick after its
  shard asked. A player that is 5 cm over the edge stays in System 7, but its hand-over is open for 32 ticks, and the
  stick that it lets go in that time stops it after 28 ticks (1.4 s) in place of 3. A hull that asks 20 m before the
  edge and turns back goes to the galaxy and comes back, two crossings. For a player that is the price of the check at
  the flush (the owner's decision of 2026-08-12, `rehome_one_mechanism.md` §4v): one aborted hand-over in place of a
  wrong landing. A source that answers a refused flush at once would end it earlier: an item of F6.
- A copy of a request that waits on a cut link and comes after the thing turned back starts a hand-over as before (read
  in the code, NOT RUN).

**9. The runs of F4's final tree** (§3.78 and this section together).
- vd-sim 877 PASS (13 readings ignored); vd-node 244 PASS (1 ignored); vd-connection-plane 303 PASS; vd-harness 101
  PASS; vd-wire 110 and 7 PASS.
- vd-tests, all 22 test programs: 166 PASS and 3 FAILED. The three are registered and older than F4: M4 (f), and in
  `frame_conversion_e2e` `no_level_of_the_chain_can_place_itself_its_ancestors_or_a_sibling` and
  `the_picture_does_not_compound_staleness_per_level_under_a_lossy_link`. The matrix of real crossings alone: 38 PASS
  and M4 (f). One slow test was skipped, as in the earlier runs:
  `the_linear_carry_chord_error_sizes_the_placement_skew_cap`.
- The format is clean. Clippy with no warning allowed is clean on vd-sim, vd-node, vd-harness, vd-wire and vd-tests. On
  vd-connection-plane and vd-bins it stops at three older places that F4 does not touch (`gateway/artifact.rs` twice,
  `disk_cache.rs` once).
- NOT RUN: HR5's coverage of 2b to 2g and of F4, the cluster gates, the window session (the owner's word, B74).
- ★ CORRECTED: these runs are older than the changes of a review. The runs of the final tree: §3.80 item 11.

### 3.80 PH50: F4 after a review: a home shard that starts again (G-NEW-SHARD), the frozen picture and the order of a subscription's frames (2026-12-17; ruling PH50; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH51's word)

A second reader read F4's code, gates and records before the commit, and found five points. Each fact here is RUN, in
the debug build, unless it says otherwise.

**1. The five points.**
- (1) No cell ran the shard's half of F4 on the shipped path. In each cell the home shard lived on, and the gateway
  still held its picture. The cells of G-NEW-SHARD are ADDED (items 2 to 6). They found one more older fault, THE FROZEN
  PICTURE. 🟩 CURED.
- (2) F4's own code had an `expect`: the gateway would stop at a head whose player has a row in the index but no
  session. No path leaves such a row today (read in the code), but three files hold that rule together, and a gateway
  that stops takes the picture of each of its players. 🟩 CURED: such a head moves nothing and is counted. Its gate
  FAILED before and PASSES.
- (3) G-OLDER-BODY ran one order of the two promotes. The reverse order is ADDED, on both shard kinds, and it PASSES.
- (4) Does the client ever draw the second body of (uuuu)? RUN: no (item 7).
- (5) The runs and the records after all changes: items 8 to 11.

**2. G-NEW-SHARD, the design, written before its first run.** Both shards die at the commit of a player's hand-over.
Then the home realm lives again on a new process that holds nothing of the player. So the re-home lands a body with no
client, the player's input slot joins it, and the word of the new shard opens the picture. Three ways, on two pairs of
realms (System 7 and the galaxy; the planet and System 7):
- ON ANOTHER COMPUTER, 60 ticks (3 s) after the death: the body lands first, and then the slot comes.
- ON ANOTHER COMPUTER, THE SLOT FIRST, 5 ticks after the death: the orchestrator's messages to the new shard wait on
  their link until the slot is there.
- ON THE SAME COMPUTER, 60 ticks after the death: a new process with the number of the old one.
Required, exact: the directory names the new process at fence 3; one body of the player stands there; never two live
shards simulate the player; one picture is open, and a new frame of it comes at each tick; the client draws the player
in its home realm, under the chain of realms from before; the stick answers as before; the hand-over ends.

**3. The first run: 4 PASS, 2 FAILED.** The prediction said that all six pass, so it did not hold. On the same computer,
on both pairs of realms, the newest frame at the client was number 254, and 10 ticks later still number 254. The next
reading gave the cause: in 10 ticks the client refused 10 of 10 frames, and the gateway refused none. The client drew
the player again 253 ticks (12.65 s) after the end of its hand-over. In the four other cells it took 3 ticks.

**4. The fault, older than F4: THE FROZEN PICTURE.** A shard counts its frames from 0 at each start of its process. A
picture can outlive a process: the gateway keeps the subscription of a shard that starts again under its own number. The
client drops each frame whose number is smaller than the newest one that it drew
(`vd_wire::channels::classify_snapshot`, the one gate of every client). So it dropped every frame of the new process
until the new count passed the old one.
- So the picture stands still for as long as the old process had run. Example: System 7's shard has run for one hour
  when it dies during a player's hand-over, and the galaxy's shard dies too. System 7's shard starts again and the
  player is back there, but the player sees a still picture for one hour.
- No test showed the fault before, because no player came back to a process that had started again. Where no re-home
  brings the player back, its body is lost with its shard (PH35's later topic), so that player has no picture of itself
  at all.
- A shard that the lifecycle manager starts gets a new number each time, so it does not have the fault (read in the
  code). The shards of the fixed list have it.

**5. The cure: THE ORDER OF A SUBSCRIPTION'S FRAMES** (`vd_wire::channels::FrameOrder`; the track's decision under
PH30). The universe tick decides first, and then the shard's count. Both numbers stand in each frame today, so no new
data crosses, and no wire minor changes. ★ This changes the one gate that every client shares, outside F4's own files.
- The universe tick never goes back: after a restart the orchestrator's clock goes on with a jump forward, and a shard
  refuses a lower tick (read in the code, `universe_clock.rs`).
- In one life of a shard the verdict on each pair of frames is the same as before (a property test). Chunks of one frame
  still count as one frame. A late frame of the old process is the older one.
- The feed of the realms keeps its plain count, because one gateway counts it for the whole session. A session cannot
  resume on another gateway today: the gateway refuses it. Where that is built, the count starts again there, and it
  needs the same order.
- Two limits. A new process whose first frame carries the same tick as the last frame of the old one is refused until
  its next tick. And a frame from before the first clock sync of a process carries tick 0 and is refused. The next good
  frame ends both.
- ★ THE GATEWAY'S MARK had the same fault in a smaller form: the frames of the dead process counted as the picture that
  the hand-over waits for, so the hand-over ended before a frame of the new process came. 🟩 CURED: the move of a session
  drops the mark, so a frame from after the move ends the wait. Its gate FAILED before and PASSES.
- ★ CORRECTED: one older test of the client sent frame 7 of a shard at tick 19 after its frame 6 at tick 60. No shard's
  tick goes back, so that row now comes from a second shard. What the test requires is unchanged.

**6. The readings with the cures: 6 of 6 PASS**, the same on both pairs of realms.

| The way | The player is back, after the start of the new shard | The hand-over ends | The client draws the player there |
|---|---|---|---|
| on another computer | after 5 ticks | after 10 ticks | 3 ticks after that end |
| on another computer, the slot first | after 2 ticks | after 6 ticks | 3 ticks after that end |
| on the same computer | after 5 ticks | after 10 ticks (8 before the gateway's cure) | 3 ticks after that end (253 before the cure) |

The picture is 3 ticks old, as before the player left, and no frame is refused. The stick answers after 3 and 3 ticks,
as before. The client of the game has the same gate and its own unit test.

**7. The second body is never drawn (point 4).** In G-FORMER-HOLDER b the galaxy still simulates a second body of the
player when the player flies in again. The prediction: from one tick to the next the place drawn moves by at most 0.5 m.
RUN: by 0.10 m, the player's own cruise. In 34 ticks before the second commit that body stands 12.3 m from the player,
so a picture of it would be a step of 12 m. ★ CORRECTED: the first form of this reading took the second body at the
repair of the links, when the galaxy's shard held an empty slot only. Now the cell reads it at each tick, and it
requires a distance of 1 m or more.

**8. The controls**: three parts of F4, one off in each run. Each one fails the predicted cells, and no other cell.

| The part that is off | The cells that FAIL, on both pairs of realms |
|---|---|
| the join | the two ways with the landing first, on another computer and on the same one: two bodies, and no key acts |
| the word of the slot | on another computer with the landing first: no picture opens, and the hand-over stays open |
| the word of the landing | on another computer with the slot first: the same form |

The red runs of items 1, 3 and 5 are the controls of the three cures. These three controls ran on the code with the
cures. The seventeen of §3.78 and §3.79 ran before the changes of the review, and they were not repeated after them.

**9. The data, a crash, the cost (PH35, PH48).** No new data and no new arm. A client compares two numbers for each
frame in place of one. A crash of a machine loses nothing more than before.

**10. What is not shown.**
- The cells start the new shard inside the test's own program. A real restart of a process is owed to the cluster
  session (the owner's word).
- No cell of F4 has a player that leaves or boards a hull while a shard dies. No line of F4 names a kind of realm, but
  that case is NOT RUN.

**11. The runs of F4's final tree** (§3.78, §3.79 and this section together).
- vd-sim 877 PASS (13 readings ignored); vd-node 244 PASS (1 ignored); vd-connection-plane 305 PASS; vd-harness 101
  PASS; vd-wire 112 and 7 PASS; the modules of vd-client that take the frames 186 PASS; vd-client-harness 275 PASS.
- vd-tests, all 22 test programs: 172 PASS and 3 FAILED, the three of §3.79 item 9, registered and older than F4. The
  matrix of real crossings alone: 44 PASS and M4 (f). It ran once more after a change of three names in its file, with
  the same result. The same slow test was skipped. After that only one comment of `channels.rs` changed.
- The format is clean. Clippy with no warning allowed is clean on vd-wire, vd-sim, vd-node, vd-harness and vd-tests. In
  vd-connection-plane (two places), vd-bins (one) and vd-client (three) it stops at older places of other tracks, in
  files that F4 did not change. With that one lint allowed, vd-connection-plane and vd-bins are clean. One line of the
  `shard` program (a count in its log) and the process tests of vd-bins compile, and they are NOT RUN.
- NOT RUN: HR5's coverage of 2b to 2g and of F4, the cluster gates, the window session (the owner's word, B74).

### 3.81 PH51: F5, the things at rest (D-PHYS-1 (pppp) and (qq)): the design and the gates before the code (2026-12-17; ruling PH51; the track's decisions under PH30; NOT A RULING)

NOT A RULING. F5 is the next fix of the physics plan (its §4.1): a thing at rest must cost nothing at each tick. Each
item is read in the code and NOT RUN, unless it says RUN. No new field and no new arm, so no SL6 question. Item 5 has
two forms, and the owner's word decides between them. Nothing of item 5 is built before that word.

**1. What reads a thing at rest at each tick today.** S1.8 keeps a loose thing at rest in the second part of the book
(§3.45), so the law does not step it. Two passes still read each thing at rest at each tick. §3.76 item 6 RAN them with
10 000 things at rest and no child realm: they add 2.62 to 2.75 ms to the tick of the home planet's shard (2.4 µs with
no loose thing).
- The containment's scan (D-PHYS-1 (pppp)), 0.75 to 0.84 ms. Its list of the things that live here holds each thing at
  rest. So each thing at rest keeps its rows (the tick of its last request and its membership bits), and the scan makes
  the list again at each tick.
- The fold of the areas of interest (D-PHYS-1 (qq)), 1.43 to 1.64 ms. Each thing at rest is an observer at its place
  (§3.45 item 5, the track's decision under PH30), so the fold reads it at each tick.

Example: 10 000 crates rest on the home planet. None of them moves, but the planet's shard reads each crate two times at
each tick.

**2. A product that §3.76 did not measure.** The fold visits each candidate child realm. For each child it reads all
observers (`aoi.rs`, the loop over the pairs): one insert into the set of live pairs, one distance, one look into the
memory of the bands, and one transition. A hull is a mover, so the fold visits each hull of the realm at each tick. So
the cost is the count of hulls times the count of observers, and each thing at rest is an observer. Example: 10 000
crates rest on the home planet, and 10 hulls are parked on it. Each tick then makes 100 000 pairs.

THE PREDICTION, written before its run (item 8): a pair costs 0.1 to 0.6 µs (the set of live pairs grows to one million
keys at 100 hulls). So 1 parked hull adds 1 to 6 ms to the tick, 10 hulls add 10 to 60 ms, and 100 hulls add 0.1 to 0.6
s. A tick is 20 ms. The scan alone does not change with the hulls.

The product is older than F5, and it is larger than the things at rest: each player, each moving thing and each occupied
child is an observer too (D-SL9-WALKS job 1; the fold's inversion is deferred to S12, D-MOVE-1 M8). F5 does not cure
that older product. F5 takes the things at rest out of it, because they are the largest count of observers that a realm
can collect: players come and go, but each dropped block and each piece of debris stays at rest until something moves
it.

**3. Part A, the containment: the scan keeps rows only for the things that it scans** (the track's decision under PH30).
The list of the things that live here no longer holds the things at rest. So the rows of a loose thing go at the first
scan after it rests, and the thing wakes with no rows. Why this is safe (read in the code):
- A loose thing has no latch and no re-drive, and its attempt stays 0. Its rows hold only the tick of its last request
  (the dwell) and its membership bits.
- A thing with no membership bits starts from the derived prior: its owning realm and the ancestors of that realm
  (`owned_prior_chain`). An arrival and a restart start in the same way.
- No step of a loose thing's hand-over reads these rows. The grant and E-2 read the book, and `transient.rs` names no
  row of the containment.
- A hull at rest keeps its rows (`driven.held()`), as before. That is older and out of the scope of F5 (item 11).

Two corners change. Each corner has its own gate (item 7):
- C1, THE DWELL. A crate asks to cross at tick t, rests, and wakes before the dwell ends (5 ticks, `k_dwell`). Today
  it asks again only after the dwell. After Part A it asks at the wake. Its stay is the same, so the live hand-over
  answers with its own destination (the echo, §3.73), and no second hand-over starts.
- C2, THE EDGE. A crate holds the membership bit of a child's region. (The containment's band has two edges: the
  acquire edge is inside the region's surface, and the release edge is outside it.) The crate rests between the two
  edges, for example after it asked to cross and moved out past the surface. Today it keeps its bit, and at the wake it
  asks again. After Part A it has no bit, so it asks only when it passes the acquire edge again. Today a crate that
  arrives at that place acts in the same way, and so does each crate of a shard that starts again.

**4. The occupancy from the book** (the track's decision under PH30). Today the fold decides from its observers whether
the realm is occupied. After F5 the realm is occupied when an observer of occupancy is there OR the book holds a thing
at rest. The beat to the parent (`ChildLive`) and its latch move above the early return for an empty list of observers.
Today each thing at rest is an observer, so this changes no byte: it is a refactor, and its gate passes before and
after. It makes the truth of occupancy independent of the form of item 5.

**5. Part B, the fold: two forms, on paper only; the owner's word first.** NOT BUILT. One question of the rulings
decides between them: is a thing at rest a looker? R5 of 2026-09-02 names the lookers of a realm ("Its own occupants.
Exact."), and SL7 wakes a child "within the interest of an occupant I hold". §3.45 item 5 (S1.8) made a thing at rest an
observer by the track's decision under PH30, "as a moving one does". A moving thing looks because the realm that it
flies into must be awake when it arrives. A thing at rest flies into nothing.
- FORM 1, THE THINGS AT REST LOOK AS ONE (it keeps the letter of R5 and SL7). For each visited child, the nearest
  thing at rest is one looker under one row. It uses the child's wake radius only (no hold ring; the grace stays). It
  needs an index by place of the things at rest (over distinct places: a pile of 10 000 crates at one point is one
  leaf), a memory of the nearest thing for each child, the set of the things that rested since the last fold, and the
  set of the children with a new band. About 300 lines and their gates. What changes: in the ring between a child's wake
  radius and its release radius, a thing at rest holds the child awake only for the grace.
- FORM 2, A THING AT REST LOOKS AT NOTHING (the track's recommendation). The fold drops the things at rest from its
  observers, and item 4 keeps their own realm alive. Its cost is zero. What changes: the shard of a parked hull near
  crates at rest can stop. Today it runs for as long as a crate rests inside the hull's wake radius: about 1.6 km for a
  hull of 12 m × 6 m × 40 m, and about 38 km for a station 1 km across. Players, moving things and occupied children
  still wake a realm by the same radius before they come near.
- A hand-over in flight, in both forms: a crate asks to cross into a parked hull and rests before its grant. Its saga
  is live, and the orchestrator keeps the destination wanted while the saga lives (`arriving_dest_realms`: each state of
  a batch up to the release names the destination, for at most `derive_arrival_shield_ticks`). Item 9 runs it.
- Item (nn) (a region that moves over a thing at rest does not take it in; step 3) does not need the index of form 1:
  the book's index by ground patch (`on_patch`) can find the things at rest under a region (read in the code, NOT RUN;
  step 3 decides).

**6. The fence.** The whole pass over the things at rest gets its own name (`StillThings::walk_at_rest`, today `walk`).
A second text fence in `crate_isolation.rs` lists the modules that may make it: only the fold, with its reason ((qq),
until the owner's word on item 5). The containment leaves that list. The harness and the tests read the book whole: they
are instruments, so the fence does not read them. The older fence (§3.75 item 3) takes the new name too.

**7. The gates.** Each is written before its run, and each is exact unless it says otherwise.
- G-REST-ROWS (both shard kinds, HR4): after the first scan after a thing rests, no row of the thing stays in the
  containment's two maps. A moving thing and a hull at rest keep their rows. Predicted: FAILS today, PASSES after Part
  A.
- G-REST-DWELL (C1): a crate asks to cross, rests, and wakes before its dwell ends. After Part A it asks again at the
  wake, with the same stay, and the live hand-over answers. Predicted: FAILS today (no request before the dwell ends),
  PASSES after Part A.
- G-REST-EDGE (C2): a crate rests between the acquire edge and the release edge of a region whose bit it held. After
  Part A it does not ask at the wake. In the same test, a second crate wakes inside the acquire edge and asks at once
  (the scan is live). Predicted: FAILS today (the first crate asks), PASSES after Part A.
- G-OCCUPIED (both shard kinds): a realm whose only things rest sends no `Empty` report, beats `ChildLive` at the
  adopt edge and on the cadence, and keeps its latch. Predicted: PASSES before and after item 4. Its control: the things
  at rest are taken out of the observers without item 4, and the gate must FAIL.
- G-REST-FENCE: the fence of item 6, with its planted controls. Predicted: FAILS today (the new name does not exist
  yet, so the listed fold makes no pass by that name), PASSES after the build. Its control after the build: the
  containment's old line comes back under the new name, and the fence must FAIL.
- The older gates near it: G-IDENTICAL, the gates of S1.8 (§3.45), the gates of slice 2 (§3.75: G-BURST, G-INDEX,
  G-COUNT) and the matrix of real crossings. Predicted: no change.

**8. The readings** (RUN in a release build, before and after the build).
- G-PARKED (new): the shard of the home planet with 10 000 crates at rest and 0, 1, 10 and 100 parked hulls: the whole
  tick, the scan alone and the fold alone. Predicted on today's code: item 2. After Part A the scan alone falls to about
  its value with no loose thing, and the fold does not change.
- §3.75's c3 again (10 000 things at rest, no hull).

**9. The trial of form 2, in the work tree only** (a reading for the owner's question; it is taken out after its run).
The fold without the things at rest, on top of Part A and item 4: G-PARKED; a parked hull's demand ends after the grace;
G-OCCUPIED; a crate that asks to cross into a parked hull and rests before its grant, whose hand-over must still end
(E-2, E-3) with G-COUNT holding. Its patch stays outside the repo, and nothing of it is committed.

**10. What a crash loses, and the cost (PH35).** The rows of a thing at rest were in the shard's memory only, and a
crash lost them before F5 too. Part A loses nothing more: the thing stays in the book, and the book keeps it as before
(PH35, D-PHYS-1 (cc)). The cost: the scan's list then follows the moving things, the players and the held children only.
Item 4 adds one read of the book's count at each tick.

**11. Not in F5** (named, NOT CURED):
- the older product of item 2 (players, moving things and occupied children, times each hull; D-SL9-WALKS job 1, S12);
- a parked hull's own costs: its row of the writer (160.7 µs at 2 400 hulls, §3.23), its rows in the scan's list, and
  its visit in the fold;
- a realm that holds a thing at rest stays alive (the second half of (qq)): item 4 keeps that truth, and P7's
  checkpoints decide whether such a realm may stop.

**12. The order.** This section; G-PARKED and c3 on today's code (RUN); the gates of item 7, red where predicted (RUN);
Part A, item 4 and the fence; the gates and the readings again; the trial of item 9, taken out; the records; the owner's
question on item 5.

### 3.82 PH51: F5's Part A and item 4, the readings, and the trial of form 2 (2026-12-17; ruling PH51; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH53's word)

NOT A RULING. COMMITTED AND PUSHED on PH53's word. The build follows §3.81 in its order (item 12). Each fact here is
RUN, unless it says otherwise. The gates ran in the debug build, and the readings in a release build. Another session
used the same machine at the time (a load of 13 to 34), so each reading can be noisy. No new field and no new arm, so no
SL6 question.

**1. The red runs on today's code (`ee27210b`).** Each one gave the predicted result of §3.81 item 7.
- G-REST-DWELL FAILED: the crate asked at tick 2, rested at tick 3, and woke at tick 4, inside its dwell. It made no
  request at tick 4, and the gate requires one.
- G-REST-EDGE FAILED: at tick 10 both crates asked. Crate A woke between the two edges, so only crate B (inside the
  acquire edge) may ask.
- G-OCCUPIED PASSED: today each thing at rest is an observer of occupancy.
- G-REST-ROWS FAILED, at its check: crate A rested at tick 249, and at tick 250 it still had its crossing state and its
  membership bits. Crate B, which still fell, and the hull kept their rows.
- G-REST-FENCE FAILED: no module makes a pass by the new name yet, so the listed fold makes none. The older fence of
  §3.75 PASSED.
- ★ CORRECTED, the setup of G-REST-ROWS (three runs before its check ran; the check and its prediction did not change).
  (a) The first tick of the rig made the stand's first statement before the rig planted the hulls. Now the rig plants
  the regions before its grant. (b) The stand settles only a child with a berth's facing (`parked_children` reads the
  facings), so the hull waited at its berth. Now the rig berths each hull in the realm's own axes, as the rest rig does.
  (c) The rig gave the hull no exterior lease, so the scan kept no row of the hull, and the hull's part of the check
  compared nothing with nothing. Now the rig gives each hull its lease, as the realm holds it for a hull that it parks.
  The hull then has its three rows at its rest and keeps them.

**2. The readings on today's code (item 8).** G-PARKED: 10 000 crates rest on the home planet's shard (the system kind),
beside 0, 1, 10 and 100 parked hulls. Each number is the median tick of the middle run of three, in µs:

| Parked hulls | The whole tick | The scan alone | The fold alone |
|---|---|---|---|
| 0 | 1 877.88 | 619.58 | 1 025.46 |
| 1 | 2 750.83 | 662.25 | 1 798.54 |
| 10 | 10 756.88 | 750.12 | 11 870.71 |
| 100 | 142 773.46 | 722.04 | 141 416.42 |

- ★ THE PREDICTION OF §3.81 ITEM 2 FAILED at 1 and 10 hulls, on the low side. One hull added 0.87 ms to the whole tick
  (predicted 1 to 6 ms), and 10 hulls added 8.88 ms (predicted 10 to 60 ms; the fold alone added 10.85 ms). 100 hulls
  added 140.9 ms, inside the predicted 0.1 to 0.6 s. A pair cost 0.077 to 0.14 µs (predicted 0.1 to 0.6 µs). The scan
  alone did not grow with the product (0.62 to 0.75 ms), as predicted.
- A limit of the reading: the rig's hulls carry the inert band of the test regions (0 m), so no crate is inside a hull's
  band, and each pair takes the path with no row. A live band adds a row for each thing inside it (NOT MEASURED). The
  trial (item 6) gives its hull a live band: 1 611 m to wake and 3 223 m to release.
- §3.75's c3 again (10 000 things at rest, no hull): the whole tick 1 878.08 µs (2.17 µs with no loose thing), the scan
  alone 640.54 µs, the fold alone 1 041.08 µs, the two in turn 1 911.25 µs.

**3. The build** (the track's decisions under PH30).
- Part A (`containment.rs`): the scan's list of the things that live here holds no thing at rest.
- Item 4 (`aoi.rs`): the realm is occupied when an observer of occupancy is there OR the book holds a thing at rest. The
  beat to the parent and its latch stand above the return for an empty list of observers. The beat still reads the
  occupancy truth, and each of its inputs is set before that return (read in the code).
- Item 6: `StillThings::walk` is now `walk_at_rest`. The fold, the two reads of the harness and two tests use the new
  name. The new fence lists the fold alone. The older fence's reason for the containment now says that it reads no thing
  at rest, and its helper that the change left unused (`walks_the_book`) is removed.
- The tests: G-REST-ROWS, G-OCCUPIED and the reading G-PARKED in `tests/loose.rs`; G-REST-DWELL and G-REST-EDGE in
  `tests/containment.rs`; two items of `tests/rest.rs` made visible to the loose tests. Clippy (warnings as errors, all
  targets of vd-sim, vd-harness and vd-tests) and the format check pass. The formatter changed two test files of this
  build only.

**4. The gates on the build.**
- G-REST-ROWS (both shard kinds), G-REST-DWELL, G-REST-EDGE and G-OCCUPIED (both shard kinds) PASS. G-REST-FENCE and the
  older fence PASS.
- THE CONTROLS FAILED, as they must. The fence's control (the containment's old line back, under the new name): the
  fence names `containment.rs` line 324. G-OCCUPIED's control (the things at rest out of the observers, and no read of
  the book): the realm sends an `Empty` report at tick 1. Each control was taken out after its run.
- The older gates: vd-sim 881 pass and 0 fail (14 readings ignored); vd-node 244 pass (1 ignored); vd-harness 101 pass;
  the crossing matrix 44 pass, and M4 (f) FAILED as registered before F5 (the same cell and the same message); the round
  trip of three shards with G-COUNT 4 pass; the fences of `crate_isolation.rs` 10 pass. After the format and the removed
  helper, the gates of F5 with the older gates of rest (8) and the fences (10) PASS again.

**5. The readings after the build (item 8).**

| Parked hulls | The whole tick | The scan alone | The fold alone |
|---|---|---|---|
| 0 | 1 147.92 | 0.08 | 1 132.54 |
| 1 | 1 822.92 | 0.12 | 1 850.04 |
| 10 | 9 314.79 | 0.38 | 9 287.50 |
| 100 | 133 001.38 | 2.96 | 134 298.17 |

- THE PREDICTION OF ITEM 8 HOLDS: the scan alone falls to 0.08 to 2.96 µs (a tick with no loose thing reads 2.17 µs),
  and the fold does not change beyond the noise (−22 % to +10 %).
- c3 again: the whole tick 1 006.25 µs (1 878.08 before), the scan alone 0.08 µs (640.54 before), the fold alone
  1 016.50 µs (1 041.08 before), the two in turn 1 088.50 µs (1 911.25 before).
- So a thing at rest costs the scan nothing. The cost of the fold stays: about 0.11 µs for each thing at rest with no
  child realm, and the product with each child realm that the fold visits (item 2).

**6. The trial of form 2 (§3.81 item 9).** It ran in the work tree only. Its patch is outside the repo, and nothing of
it is committed. It is the fold without the things at rest, on top of Part A and item 4, and one trial test: a hull
parked with a live band (the test band, re-banded to the hull's reach by its look: 1 611 m to wake, 3 223 m to release,
a grace of 2 runs of the fold) and one crate let go on the floor 60 m beside it. The prediction, written before the run:
under form 2 the last demand for the hull comes at most 2 ticks after the tick of the crate's rest; under today's fold
the demand stays to the end of the run.
- On the build without form 2 the trial test FAILED, as predicted: the crate rested at tick 150, and the realm demanded
  the hull at each of the 400 ticks, to the last one.
- Under form 2 it PASSES on both shard kinds: the realm demanded the hull at 49 ticks, from tick 101 to tick 149, and
  the crate rested at tick 150. No `Empty` report came. The bound held, but by another cause than the prediction said:
  with no observer left, the fold returns before its pass over the children, so the grace does not run (read in the
  code; today the same comes when the last player leaves a realm; registered (ccccc)).
- Under form 2: vd-sim 882 pass and 0 fail (the trial test among them), so no older gate needs a thing at rest as an
  observer. The ends of a hand-over (E-1 to E-3, both shard kinds), the gates of S1.8, G-OCCUPIED and G-REST-ROWS PASS.
  In the e2e files the round trip with G-COUNT passes (4), and the matrix gives 44 pass and M4 (f) as registered. The
  new fence FAILS its check of rot, as expected: the fold makes no pass over the things at rest, so a build of form 2
  empties the fence's list.
- G-PARKED under form 2 (the same table's order): the whole tick 2.21, 2.75, 4.33 and 23.29 µs; the scan alone 0.12,
  0.17, 0.46 and 3.62 µs; the fold alone 0.17, 0.17, 0.17 and 0.21 µs. So 10 000 crates beside 100 parked hulls take
  23 µs of a tick, against 133 ms after Part A and 143 ms before F5. c3 under form 2: 2.42 µs with 10 000 things at
  rest, 2.75 µs with none.
- A fault of an instrument, found by the trial (registered (bbbbb), older than F5): the fold sets its two counts
  (`aoi_candidates_visited`, `aoi_observers`) only past its return for an empty list of observers. So under form 2 the
  label of G-PARKED showed the counts of the last tick before the crates rested (100 children and 10 000 observers), but
  the fold visited no child and read no observer.
- NOT RUN: a parked hull's shard that stops while a crate's hand-over into it is in flight. The test topologies keep the
  reconciler of the realms inert, so no realm stops in a run (registered (aaaaa)). The orchestrator keeps the
  destination of a live hand-over wanted (`arriving_dest_realms`, read in the code; its unit gates in vd-node pass).

**7. What a crash loses, and the cost (PH35).** Part A loses nothing more: the rows of a thing at rest were in the
shard's memory only, and the thing stays in the book (PH35, D-PHYS-1 (cc)). Item 4 adds one read of the book's count at
each tick. The scan's list holds the moving things, the players and the held children only. Measured: 10 000 crates at
rest cost the scan 0.08 µs of a tick, against 0.62 ms before.

**8. What stays open (NOT CURED).**
- The product of the fold (item 2; D-SL9-WALKS job 1), now measured: 0.08 to 0.14 µs a pair, so 10 000 observers beside
  100 parked hulls take 0.13 to 0.14 s of a 20 ms tick. Form 2 takes the things at rest out of it. The players, the
  moving things and the occupied children stay in it (S12).
- A realm that holds a thing at rest stays alive (item 4; P7 decides).
- The owner's word on §3.81 item 5: form 1 or form 2. HR5's coverage of F5 and the cluster gates (B74).

Example: a player drops 10 000 crates of ore beside a parked hull of 12 m × 6 m × 40 m and logs out. After F5's Part A
the whole tick of the planet's shard takes 1.8 ms, nearly all of it in the fold. With form 2 it takes 2.75 µs, and the
hull's shard can stop. The hull wakes again when a player comes within 1.6 km of it.

### 3.83 PH52: form 2 on the owner's two conditions, and a player that keeps its realm awake: the design and the gates before the code (2026-12-18; ruling PH52; the track's decisions under PH30; NOT A RULING)

NOT A RULING. The owner chose form 2 of §3.81 item 5 on two conditions, and the owner added one rule (PH52). This
section is the design and its gates, written before the code. Each item is read in the code and NOT RUN, unless it says
RUN. No new field and no new arm on the wire, so no SL6 question: the new rows are in the realm's own store, which only
its shard reads and writes (HR1).

**1. The owner's words, and the track's reading (NOT RULED).**
- *"I think Form 2 would be good, but in that case the occupant (crate) should be absolutely stale for quite some time,
  and we should have the guarantee that it will be there when the shard is booted again."* Then, while the track read
  the code: *"With players we should not kill shard, even if they are stale"*
- The track reads "stale" as still by law and unchanged: a thing at rest. It reads "quite some time" as a dwell after
  the rest, before the thing stops looking (item 8 gives its length). It reads "the guarantee" as a row in the realm's
  own store, on the disk before the thing stops looking, and read when the realm boots again.
- It reads the two messages together: a realm whose only things are dormant may stop, because their rows bring them
  back. A player has no such row (PH35: the durability of a player is a later topic), so a player keeps its realm awake
  at all times.

**2. Two states of a thing at rest.**
- AWAKE: from its rest until its dwell ends and its row is proven on the disk (item 4). It is an observer of the fold,
  and it keeps its realm occupied, as in F5's build.
- DORMANT: after that. It is no observer (form 2), and it does not keep its realm occupied. A changed patch under it
  still wakes it (S1.8).
- Both states are in the book's second part (`StillThings`). The book keeps the set of the awake things, so the fold
  reads only them, and no pass of a tick reads the dormant things.
- A player is never in the book. A realm counts as an occupant each player that it runs or hands over (`speaks_for`),
  with or without input. So a realm that holds a player never reports itself empty, and this design does not change that
  rule (item 7).

**3. The row follows the rest** (the track's decision under PH30).
- A thing at rest has one row in its realm's own store, from its rest until it leaves the book's second part (a wake, or
  the adopt of a copy with its id). A new family: tag 22 (the new `perf` takes tag 21), schema 43. The key is the tag
  and the thing's id. The value is framed as a berth is: the thing's id, its stamped pose (its place, its facing, its
  velocity nought, the instant of its rest), its stay, and the patches under it. About 150 bytes.
- The book writes each change of its second part into a small log: a rest, a change of stay, a removal. The self-fence
  empties the log and writes nothing, because the realm's next holder reads the rows. A new module (`stub/rest_rows.rs`)
  drains the log once a tick, after the law's step and before the fold. It stages a put for a rest or a change of stay
  and a delete for a removal, and it commits once.
- With no store, the module writes nothing, and no thing goes dormant (item 4). Each test rig and each shard that its
  launcher gives no file has no store.

**4. The proof** (the track's decision under PH30). The production store's commit waits for the batch before it
(`vd_io_prod::store`, block-on-prior). So a row in the batch of commit k is on the disk when commit k + 1 returns. The
module counts its own commits. A thing goes dormant only when its dwell has ended AND a commit after its row's batch has
returned. When a thing waits for that proof, the module makes one commit at that tick, also with nothing staged. That
commit waits only for the disk's last sync, which normally ended long before. So the row of each dormant thing is on the
disk.

**5. No second holder** (the track's decision under PH30). A woken thing's delete is in the batch of its wake. Until a
later commit proves that delete, the moving copy is PINNED: the containment makes no crossing request for it (counted).
So a crash can bring back only a thing that did not leave: a woken thing whose delete is not on the disk comes back at
its place of rest, and it asked for nothing. A pin lasts one or two ticks.

**6. The boot.** At the first tick at which the realm holds its lease and its clock is synced, the module reads its
family in ONE prefix scan (SL9; the boot reads the berths in the same way) and plants each thing at rest, before the
law's step. Its anchor is the realm's fence, its status is held and settled, and its stay and its patches are as
written. A thing whose dwell ended by the universe's clock (the instant of its rest plus the dwell) is dormant at once,
and another one continues its dwell. Its row is proven, because it came from the disk. A row that does not decode is
kept, never planted, never defaulted, and counted. A self-fence empties the book, and the next lease plants the rows
again. ★ CORRECTED by the build (§3.84 items 3 and 4): first the boot waits for every batch that the shard committed,
and then it makes its one scan. A thing read at a boot is awake. The module's first commit in the book's new life proves
its row, so a thing whose dwell ended goes dormant in that tick, not at once. This rule replaces the words "Its row is
proven, because it came from the disk".

**7. Players** (PH52's second message). No rule for players changes. A gate proves it (item 11): a player with no input
for three dwells beside dormant crates keeps its realm occupied at each tick, on both shard kinds.

**8. The length of the dwell** (the track's decision under PH30; NOT RULED). `StubConfig::dormant_after_ticks`; 0 is
disarmed, so no thing goes dormant (each unit rig: no older test changes). The shard's binary derives it beside the
rows' life W: the larger of W (256 ticks, so no step of the thing's last hand-over can come after it) and 60 s (3 000
ticks at 50 Hz), the track's reading of "quite some time". The owner may state another length.

**9. What a crash loses, and the cost** (PH35, SL9).
- A crash loses each moving thing (as before) and each thing at rest whose row is not yet on the disk (at most the last
  batch). It loses no dormant thing. A realm that stops because it is empty loses nothing: only dormant things are left
  in it then, and each one is on the disk.
- At each tick: the log of this tick's changes, the expired front of the dwell's queue, and at most one commit. No pass
  over the things at rest. The fold reads the awake things only, and the containment reads one small set (the pins).
- A rest writes one row, and a wake deletes it. 10 000 crates that rest in one tick make one commit of 10 000 rows
  (about 1.5 MB). A boot reads the family once.

**10. The fences.**
- F5's fence changes: no module of a tick makes the pass over all things at rest (`walk_at_rest`; the harness and the
  tests may), and only the fold makes the pass over the awake things (`walk_awake`).
- Only `rest_rows.rs` (and the store's own module) names the family's codec.
- G-KIND-FENCE: the pin names no kind and no state of a thing.

**11. The gates and their predictions**, written before the runs. In the rigs T = 10 ticks, with a memory store or a
LAGGING store (a test store that makes the batch of commit k durable only at commit k + 1, as the production store
does).
- G-DORMANT-DWELL (both shard kinds): a crate falls and rests 60 m beside a parked hull with a live band, and no player
  is in the realm. While the crate is awake, the realm demands the hull and sends no `Empty`. From the tick rest + T on,
  it sends no demand for the hull and one `Empty` at each tick. Today it FAILS: the demand lasts to the end of the run,
  and no `Empty` comes.
- G-DORMANT-PROOF (the lagging store): the crate goes dormant at rest + T, in the tick of the module's proving commit,
  and not before. The module commits once at the rest, once at rest + T, and never between. Today it FAILS.
- G-DORMANT-RESTORE (both kinds): the crate is dormant, and the shard dies: a new rig on the same store, at fence 2, its
  clock synced later. The new realm holds the crate at rest with its pose, its stay and its patches bit for bit, its
  anchor fence 2, dormant. It reports `Empty`, and the boot stages no write. Today it FAILS: no row is written.
  ★ CORRECTED by the build (§3.84 item 5): the boot makes one commit with nothing staged, which proves the row that it
  read.
- G-DORMANT-RESTORE-DWELL: the shard dies T/2 after the rest. The crate comes back awake, and it goes dormant at rest +
  T by the universe's clock. Today it FAILS. ★ CORRECTED by the build (§3.84 item 5): the new shard makes one commit, at
  rest + T, which proves the row that it read.
- G-DORMANT-WAKE (both kinds): a dormant crate's patch changes at tick w. Its delete commits at w. At w + 1 the
  containment skips it (one pin counted), and from w + 2 the containment reads it. A crash with the lagging store before
  the proof brings it back at its place of rest, dormant, with no request made. Today it FAILS.
- G-DORMANT-NO-STORE (both kinds): T armed and no store: the crate stays awake for 3 T, and no `Empty` comes. Today it
  PASSES (a guard).
- G-PLAYER-STAYS (both kinds): a player with no input for 3 T beside two dormant crates. No `Empty` at any tick, and a
  beat at each cadence. Today it PASSES (a guard).
- G-DORMANT-UNREADABLE: a row of bad bytes beside a good row. The good row's crate comes back, the bad row stays in the
  store, and one row is counted unreadable. Today it FAILS.
- G-DORMANT-COUNT: in a run with rests, wakes, a change of stay and a crossing out, at the end of each tick the store's
  rows are the book's things at rest. Today it FAILS.
- G-DORMANT-FENCE (item 10). Today it FAILS: the fold makes the full pass.
- The readings (release build): G-PARKED with a store and T armed, after the dwell, predicted within twice the trial of
  form 2 (2 to 50 µs at 0 to 100 hulls); a burst of 10 000 rests in one tick, predicted 5 to 50 ms for that tick, once;
  a boot that reads 10 000 rows, predicted 5 to 50 ms, once.

**12. Not in this slice** (registered at the build): a real process restart (the cluster session, B74); a realm that
boots on another node with another file starts with no rows (the store's place is P7's and slice 9's); a restored thing
wakes when its fine ground loads after the boot (older: a load is a change of the ground, S1.8); the tick of a large
burst. ★ ADDED by the build (§3.84 item 10): registered as D-PHYS-1 (ddddd) to (ggggg), with one more, (hhhhh).

**13. The order.** This design, then the scaffold (the setting, the row's codec with its unit tests, the counts), then
the red runs, then the build, then the gates, the controls and the older gates (targeted), then the readings, then the
records, then the report. ★ CORRECTED by the build (§3.84 item 1): no red run on F5's build came before the build, and
the first run of the gates was on the build. The controls stand in for the red runs.

Example: a player drops 10 000 crates of ore on the home planet beside 100 parked hulls and logs out. For 60 s the
crates keep the planet's shard and the hulls awake, and the fold costs what F5's build costs. Then each crate goes
dormant, and the planet's tick takes some µs. With no player left, the planet's shard reports itself empty and can stop.
When a player comes back, the planet boots, reads its 10 000 rows in one scan, and each crate is at its place.

### 3.84 PH52: the build of form 2 on the owner's two conditions, its gates, its controls and its readings (2026-12-18; ruling PH52; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH53's word)

NOT A RULING. COMMITTED AND PUSHED on PH53's word. The build follows §3.83. Each fact here is RUN, unless it says
otherwise. The gates ran in the debug build, and the readings in a release build. Another session used the same machine
at the time (a load of 8 to 21), so each reading can be noisy. No new field and no new arm on the wire, so no SL6
question: the rows are in the realm's own store, which only its shard reads and writes (HR1).

**1. The order (★ CORRECTED from §3.83 item 13).** No red run on F5's build came before the build. The first run of the
gates was on the build, and 12 of 12 PASSED. So each "Today it FAILS" of §3.83 item 11 is a prediction that is NOT RUN.
The controls of item 6 stand in for the red runs: each control takes one part of the build out, and the gates that read
that part FAILED, as predicted. Each of the two defects that the build found (items 3 and 4) had its own red run before
its cure.

**2. The build** (the track's decisions under PH30).
- The setting: `StubConfig::dormant_after_ticks` (0 is disarmed). The shard's binary derives it with
  `stub::rest_rows::derive_dormant_after_ticks`: the larger of the rows' life W and 60 s. With W of 256 ticks at 50 Hz
  it gives 3 000 ticks. The unit rigs, the harness's topologies and the field's fixture keep 0, so no older test
  changes.
- The row (`stub::built_store`): tag 22, schema 43. The key is the tag and the thing's id. The value is framed as a
  berth is: the thing, its stamped pose, its stay and its patches, about 150 bytes. A row that does not decode is
  refused by name, never defaulted. Its unit test round-trips a row and refuses a broken one.
- The book (`stub::loose_book`): the set of the awake things (`walk_awake`, `any_awake`, `is_awake`, `awake_count`,
  `sleep`); the log of changes (`RowChange`: a rest, a change of stay, a removal; one net change for each thing;
  `take_changes`); the life (`life`: a self-fence empties the log and starts the next life); the plant of a row read at
  a boot (`plant`: the thing awake, no entry in the log, refused for a thing that rests already); the pins of the moving
  copies (`pin`, `unpin`, `is_pinned`).
- The module (`stub/rest_rows.rs`, new): `keep_rest_rows` runs once a tick, after the law's step and before the emit of
  the hand-overs, so before the fold; `restore_things_at_rest` runs once in each life of the book, before the law's
  step. Both run only when the clock is synced. With no store, the module writes nothing, and no thing goes dormant.
- The fold (`stub/aoi.rs`) reads the awake things only (`walk_awake`), and the occupancy reads `any_awake`. The
  containment skips a pinned copy and counts it.
- Eight new counts in `StubStats`: `rest_rows_put`, `rest_rows_deleted`, `rest_rows_commits`, `things_gone_dormant`,
  `rest_rows_restored`, `rest_rows_restore_skipped`, `rest_rows_unreadable` and `crossing_pinned`.
- The fences (`tests/tests/crate_isolation.rs`): F5's fence ★ CORRECTED (no module of a tick makes the pass over all
  things at rest, and only the fold makes the pass over the awake things); a new fence of the row's codec (only
  `rest_rows.rs` and `built_store.rs` name it); ★ ADDED `rest_rows.rs` to G-KIND-FENCE's list of the crossing modules
  (it names no kind and no state of a thing).
- The tests: `stub/tests/dormant.rs` (new: 11 gates, 2 unit tests, 3 readings and the test file), and small changes in
  `tests/loose.rs`, `tests/rest.rs`, `tests/containment.rs`, `tests/burst.rs` and `tests/mod.rs`.

**3. A defect found by reading the build: the proof of a row read at a boot.** §3.83 item 6 said that a row read at a
boot is proven, because it came from the disk. But the track's first test file let a read see a committed batch that was
not on the disk yet. So when the lease came back soon after a self-fence, the boot read a crate's row from the batch
that waited for its sync, and the crate went dormant at once on a row that a crash could lose.
- G-DORMANT-REFENCE (★ ADDED, its prediction written before its run) FAILED on the first build, as predicted: at fence 2
  the crate was dormant, and its row was not on the disk; after the crash the crate was not back; the file took 1
  commit.
- THE CURE: a row read at a boot has batch 0, and the module's first commit in the book's new life proves it
  (`RestRows::release`). Until that commit the thing is awake. After the cure the gate PASSED.
- ★ CORRECTED by item 4: the production store's read does not see a batch before its writer has written it, so in
  production a row read at a boot was on the disk already. This defect came from the first test model only. The cure
  stays: it keeps the proof one rule, and its commit waits for nothing.

**4. A second defect, found by reading the production store: the boot's read.** The production store's read
(`RedbStore::scan` and `get`) opens a redb read transaction, so it sees only the batches that its writer has written
(each batch in one transaction with its sync; read in the code). A batch that the shard committed, but that the writer
has not written yet, is not in the read. So when the lease came back soon after a self-fence (the disk slow for one
sync), the boot's one scan missed the rows of that batch, and their things were not in the book until the realm's next
boot. They were not lost: the writer writes the batch, and the next boot reads it (read in the code).
- ★ CORRECTED, the test file: the running shard reads only the durable rows, as the production store does. A test reads
  the rows in the file with `TestFile::holds`. G-DORMANT-REFENCE uses it, and its doc says so (★ CORRECTED, its
  prediction written before its run).
- THE RED RUN: with the corrected test file and no wait at the boot, G-DORMANT-REFENCE FAILED, as predicted: at fence 2
  the crate was not in the book (the panic "the crate rests"). The other 12 PASSED, as predicted.
- THE CURE: the boot first waits for every batch that the shard committed (`Store::flush`; the production store's
  `flush_blocking` returns when its writer has written each batch), and then it makes its one scan.
- After the cure 13 of 13 PASS. G-DORMANT-REFENCE gives the readings that it gave after item 3's cure: after the
  self-fence the book is empty, and the row is in the file but not on the disk; at fence 2 the crate is in the book,
  anchored at fence 2, dormant, and its row is on the disk; after the crash a new shard at fence 3 holds the crate at
  its pose of tick 150; the file took 3 commits.
- The cost: the boot waits for at most one batch's sync (the production store keeps one batch in flight), once in each
  life of the book (read in the code, NOT MEASURED). The memory store's wait does nothing.
- Example: the directory revokes the home planet's lease at tick 151, while the disk still syncs the batch with the row
  of a crate of ore. The lease comes back at tick 161. The boot waits for that sync, then it reads the crate's row, and
  the crate is at its place.

**5. The gates on the build** (the debug build; T = 10 ticks in the rigs; each gate on both shard kinds unless it says
otherwise, with the same readings on both).
- G-DORMANT-DWELL PASSES: the crate rested at tick 150. The realm demanded the hull from tick 101 to tick 159 and sent
  no `Empty`. From tick 160 it sent no demand and one `Empty` at each tick.
- G-DORMANT-PROOF PASSES (the lagging file): the module committed at tick 150 and at tick 160 only. The row was on the
  disk from tick 160, and the crate went dormant in that tick. The file took 2 commits.
- G-DORMANT-RESTORE PASSES (the lagging file): a new rig at fence 2 holds the crate with its pose of tick 150, its stay
  and its patch bit for bit, held and settled, anchored at fence 2, dormant. One row read, no put, one commit, one
  `Empty`. ★ CORRECTED (§3.83 item 11 said that the boot stages no write): the boot makes one commit with nothing
  staged, which proves the row that it read.
- G-DORMANT-RESTORE-DWELL PASSES (the instant file): the shard died 5 ticks after the rest. The crate came back awake
  (ticks 156 to 159) and went dormant at tick 160 by the universe's clock. One row read and one commit (★ CORRECTED, as
  above).
- G-DORMANT-WAKE PASSES (the lagging file): at tick w the crate moves, its copy is pinned, the containment keeps no row
  of it, and the module deletes its row and commits. At w + 1 the containment skips it (1 pin counted), and the module's
  commit proves the delete and ends the pin. At w + 2 the containment keeps the crate's crossing state and its
  membership bits. A crash after tick w brought the crate back at its place of rest, dormant, at fence 2.
- G-DORMANT-REFENCE (★ ADDED) PASSES: item 4.
- G-DORMANT-NO-STORE PASSES (a guard): with no store the crate stayed awake for 3 T, the realm demanded the hull at each
  tick, and no `Empty` came.
- G-PLAYER-STAYS PASSES (a guard): a player with no input beside two crates. The crates went dormant at tick 15 (their
  rest + T), and for 3 T the realm sent no `Empty` and a beat at each tick of its cadence. Its control, the same run
  with no player, sent one `Empty` at each tick from tick 15.
- G-DORMANT-UNREADABLE PASSES: the good row's crate came back dormant at its place. The bad row stayed in the file as it
  was, and 1 row was counted unreadable.
- G-DORMANT-RESTORE-SKIP (★ ADDED before its run) PASSES: the book held crate 1's moving copy and crate 2 at rest at
  another place, and the file held a row of each. At the sync both rows were skipped (restored 0, skipped 2), and each
  crate stayed as the book held it.
- G-DORMANT-COUNT PASSES: at the end of each tick of G-INDEX-DEST's steps the file's rows were the book's things at
  rest; 3 puts, 2 deletes and 7 commits.
- The two unit tests (★ ADDED) PASS: the dwell's length (W = 0 gives 0 ticks; W = 256 gives 3 000 at 50 Hz and 1 200 at
  20 Hz; W = 5 000 gives 5 000; W = 1 gives 3 000), and the book's log (the net changes, the plant, the life, the pins).
- The fences PASS: `crate_isolation.rs` 11 of 11 (F5's fence as corrected, the fence of the row's codec, and
  G-KIND-FENCE with `rest_rows.rs`).

**6. The controls** (the track's work tree only; each one taken out after its run; each prediction written before its
run). They ran after item 3's cure and before item 4's cure. Each result is as predicted.

| Control | What it takes out | FAILED | PASSED |
|---|---|---|---|
| C1 | the fold and the occupancy read every thing at rest | DWELL (at tick 160 the demand and no `Empty`), RESTORE (no `Empty` at the boot), PLAYER-STAYS's control (no `Empty` with no player), F5's fence (`aoi.rs` names `walk_at_rest`) | the other 10 |
| C2 | the module writes nothing | DWELL, PROOF, RESTORE, RESTORE-DWELL, WAKE, REFENCE, PLAYER-STAYS, UNREADABLE, COUNT | NO-STORE, RESTORE-SKIP, the 2 unit tests |
| C3 | the proof (a thing goes dormant at its dwell's end) | PROOF (dormant at tick 160 with no commit, the row not on the disk), RESTORE (not back after the crash), RESTORE-DWELL (no commit), WAKE (the pin ends in the tick of the wake), REFENCE | the other 8 |
| C4 | the pin in the containment | WAKE (at w + 1 the containment keeps the crate's rows, and no pin is counted) | the other 12 |
| C6 and C9 | the new life at a self-fence; the skip of a thing that the moving book holds | REFENCE (no row read at fence 2), the log's unit test, RESTORE-SKIP (restored 1, skipped 1) | the other 10 |

- C3 ran again after item 4's cure: PROOF, RESTORE, RESTORE-DWELL and WAKE FAILED as before, and G-DORMANT-REFENCE
  PASSED, as predicted. The boot's wait puts the row on the disk before the scan, so the crate's state at fence 2 no
  longer needs the module's proof (the file took 1 commit, against 3). The proof stays covered by the four gates that
  failed.
- The other controls do not touch the boot's read, so the track did not run them again (read in the code, NOT RUN
  again).

**7. The older gates** (targeted, B74).
- vd-sim, every unit test, after item 4's cure: 895 PASS, 0 FAIL, 17 ignored (the 3 new readings among them). After item
  3's cure: 895 PASS, 14 ignored.
- Before item 4's cure: vd-node 244 PASS (1 ignored); vd-harness 101 PASS; the field's fixture of vd-bins
  (`one_law_field`) 9 PASS (2 ignored); the round trip of three shards with G-COUNT 4 PASS; the crossing matrix 44 PASS,
  and M4 (f) FAILED as registered before F5 (the same cell and the same message). These runs give no shard a realm store
  (only the shard's binary and the unit rigs of vd-sim do), so they never reach the boot's wait, and item 4 does not
  change them (read in the code).
- Clippy (warnings as errors) on the changed targets is clean: vd-sim (its lib and its tests), vd-harness and vd-tests
  (their libs and tests), the shard's binary and `one_law_field`. The format check is clean. The examples `forest_bench`
  (it does not compile: `Species::DwarfPine` and `Willow` are not covered) and `column_bench` of vd-bins, and a warning
  in `disk_cache.rs`, are in untouched terrain files.

**8. The readings** (a release build; each prediction written before its run, in §3.83 item 11). G-DORMANT-PARKED:
10 000 dormant crates on the home planet's shard (the system kind) beside 0, 1, 10 and 100 parked hulls. The crates
rested by tick 151 (0 hulls) or by tick 249 (1 to 100 hulls), and each one was dormant 10 ticks later. Each number is
the median tick of the middle run of three, 1 000 ticks a run, in µs:

| Parked hulls | The whole tick | The scan alone | The fold alone | The rows' module alone |
|---|---|---|---|---|
| 0 | 2.62 | 0.12 | 0.29 | 0.04 |
| 1 | 2.92 | 0.21 | 0.25 | 0.04 |
| 10 | 4.00 | 0.42 | 0.25 | 0.04 |
| 100 | 20.12 | 3.17 | 0.29 | 0.04 |

- THE PREDICTION HOLDS: each whole tick is within twice the trial of form 2 (§3.82 item 6: 2.21, 2.75, 4.33 and
  23.29 µs). After F5's Part A the same realm took 1 147.92 to 133 001.38 µs (§3.82 item 5). The spread of the middle
  run was 0.00 to 0.50 µs.
- ★ ADDED, the parts alone: the fold does not grow with the hulls (0.25 to 0.29 µs), because it reads no dormant crate.
  The scan grows with the count of hulls (0.12 to 3.17 µs), as in the trial (0.12 to 3.62 µs). The rows' module takes
  0.04 µs a tick when nothing changes.
- G-DORMANT-BURST: 10 000 crates rest in one tick. The whole tick 14.58 ms (the spread 1.06 ms), the rows' module alone
  11.56 ms (the spread 0.25 ms); three fresh rigs, the middle one. THE PREDICTION HOLDS (5 to 50 ms, once). The test
  file keeps its rows in memory, so the disk's own write is not in the reading (NOT MEASURED).
- G-DORMANT-BOOT: a file with 10 000 rows, each dwell ended. The tick that reads them: the whole tick 12.78 ms (the
  spread 1.83 ms); the boot's read alone 10.57 ms (the spread 0.43 ms); the rows' module after it 2.42 ms (the spread
  0.06 ms: the 10 000 dwells end, one commit, each crate dormant). THE PREDICTION HOLDS (5 to 50 ms, once). It ran
  before item 4's cure. Its file does not lag, so the boot's wait does nothing there (read in the code).
- ★ CORRECTED, a fault of the readings' test: in the first run G-DORMANT-BURST and G-DORMANT-BOOT stopped with a panic
  of the test ("mismatched World": each fresh rig ran the schedule of the first rig). Now each fresh rig takes its own
  schedule. The game's code did not change.

**9. What a crash loses, and the cost** (PH35, SL9).
- A crash of a shard loses each moving thing (as before, PH35) and each thing at rest whose row is in the last batch
  that is not on the disk yet. It loses no dormant thing: a thing goes dormant only after its row's proof
  (G-DORMANT-PROOF, G-DORMANT-REFENCE).
- A woken thing whose delete is not on the disk comes back at its place of rest, and it asked for nothing in between
  (the pin; G-DORMANT-WAKE). So a crash makes no second holder.
- A realm that stops because it is empty holds only dormant things then, and each one is on the disk (G-DORMANT-DWELL,
  G-DORMANT-RESTORE). A realm that holds a player does not stop (G-PLAYER-STAYS).
- The cost at each tick: the log of this tick's changes, the expired front of the dwell's queue, and at most one commit.
  No pass over the things at rest (the fences). Measured: the rows' module takes 0.04 µs a tick beside 10 000 dormant
  crates, and the fold reads the awake things only.
- The memory: the module's queues hold the awake things only (the dwell's queue, the waits, the pins), and the book
  keeps the set of the awake things. The store keeps about 150 bytes for each thing at rest (1.5 MB at 10 000).

**10. What stays open** (registered in D-PHYS-1; NOT CURED).
- (ddddd) No real process restart ran: the gates crash a test file in one process. The production store's commit, its
  wait and its read are read in the code, NOT RUN with these rows (the cluster session, B74).
- (eeeee) A realm that boots on another node starts with no rows: a realm's own store is one file on the node that runs
  it, as every row of that store is today (read in the code). So the owner's guarantee holds while the realm boots on
  the same node. P7 and slice 9 decide the store's place.
- (fffff) A restored thing wakes when its fine ground loads after the boot: a load is a change of the ground (S1.8), so
  the thing settles on that ground, rests again and dwells again (read in the code, NOT RUN).
- (ggggg) The tick of a large burst: 10 000 rests in one tick take 14.58 ms of that tick with the test file in memory.
  The disk's write is NOT MEASURED, and nothing spreads the rows over more ticks.
- (hhhhh) The rows of things that never wake have no bound but their count (1.5 MB at 10 000), and a boot reads them all
  in one tick (12.78 ms at 10 000).
- NOT RULED: the dwell's length (60 s, the track's reading of "quite some time").
- (bbbbb) and (ccccc) apply under form 2 too: in G-DORMANT-DWELL the demand for the hull stops in the tick in which the
  crate goes dormant, with no grace.
- NOT RUN: HR5's coverage of F5 and PH52, and the cluster gates (B74). COMMITTED AND PUSHED on PH53's word.

Example: a player drops 10 000 crates of ore on the home planet beside 100 parked hulls and logs out. For 60 s the
crates keep the planet's shard and the hulls awake. Then each crate goes dormant, and the planet's tick takes about
20 µs (133 ms after F5's Part A). The planet's shard reports itself empty and can stop. When a player comes back, the
planet's shard boots on the same node, reads the 10 000 rows in about 13 ms, and each crate is at its place. If the
planet's shard crashes after the crates went dormant, no crate is lost.

### 3.85 PH54: the move onto the new `perf` — one merge, five conflicts, and B403's air in the track's exact step (2026-12-18; ruling PH54; the track's decisions under PH30; NOT A RULING; COMMITTED AND PUSHED on PH55's word)

NOT A RULING. COMMITTED AND PUSHED on PH55's word. The owner's word (PH54) covers the merge in the work tree, the cure
of its conflicts and the targeted runs, not a commit or a push. Each fact here is RUN, unless it says otherwise. Another
session used the same machine at the time (a load of 11 to 45).

**1. What the merge brings.**
- `perf` at `e2e78889` is six commits past the merge base `0e30ec77`: rulings B395 to B406 (the plants' design, the far
  rungs as the fold of the solved ground, the far words, the rung 8/9 wave's notes, the weather's first slices with
  W4.4's medium, and the weather's look). It changed 93 files; the track changed 175 since the same base; 16 files
  changed on both sides, 11 of them merged with no conflict, and 5 conflicted (item 2).
- Its physics part is B403: the realm's medium (`vd_core::law::Medium`, `MediumFn`; `stub::drive::RealmMedium`), the
  air's density by the barometric law from the told charter and the climate's year-mean wind at every height
  (`vd_bins::air`), armed by the composition root (`body_start`) and read by the drag of a driven child.
- Its wire part is minor 49, the far words (B399), with its floor 49.

**2. The five conflicts and their cures** (the track's decisions under PH30).
- `crates/core/src/law.rs`: both sides kept. The track's `gm_of_word` (PH15) and its test, then `perf`'s `Medium`,
  `MediumFn` and its test.
- `crates/sim/src/stub/built_store.rs`: `perf`'s `FINE_FAR_WORDS` keeps tag 21, and the track's `REST` keeps tag 22
  (chosen at PH52 to stand beside it). Schema 43 is free on both sides.
- `crates/sim/src/stub/placement.rs`: the track's writer kept (the law's pass `step_children` first, then the books).
  `perf`'s form of the writer named the medium in its own tuple. The cure puts `RealmMedium` into `RealmFacts`, the one
  set of facts that the one law reads of its realm, so the writer, the arrivals' catch-up, the walkers' pass and the
  loose things' pass read the same facts (B143's one law).
- `crates/sim/src/stub/drive.rs`: the track's split step kept (S1.4), and B403 taken into it (item 3). `perf`'s side was
  the old step (one explicit Euler step through the contact) with the air in it.
- `crates/wire/src/version.rs`: `perf`'s 49 (the far words) stays 49; the track's 49 to 53 become 50 to 54;
  `PROTO_MINOR` 54; `PROTO_MINOR_FLOOR` 50, because the charter's `G·M` word (now 50) is a field append inside the
  charter's field that a minor-49 peer cannot read. The ledger's texts, the floor's texts, the version tests and 57 code
  comments in 15 files that name a minor of the track changed with them. No arm and no field changed.

**3. B403's air in the track's exact step** (the track's decisions under PH30).
- THE LAW. The drag in a steady wind `w` is `dv/dt = −k·|v − w|·(v − w)`. Its exact solution over a time `h` is
  `v(h) = v/(1 + s) + w·(1 − 1/(1 + s))`, with `s = k·|v − w|·h`: the old exact drag (`drag_over`) on the velocity
  relative to the air. This form is exact at each end: in still air it gives `drag_over`'s value (only the sign of a
  nought can change), with no drag it gives the velocity back, and with a drag past any finite number it gives the
  wind's own velocity. Two simpler forms fail one end: `w + drag_over(v − w)` does not give the velocity back with no
  drag, and `(v + w·s)/(1 + s)` is not a number when `s` is past every finite number. `vd_core::law::drag_over_in` holds
  the law; `LoneFacts` gains `wind`; the split step's two half drags use it.
- THE READ. The step reads the realm's medium once a step, at the child's start place and the step's start instant (as
  the old step read it): its density sets the drag's `k`, and its wind goes into `LoneFacts`. The floor step and the
  rest test read the air at the step's end instant (as they read the field). A child whose facts have not landed reads
  no air: its `k` is nought, so its step is the vacuum's, bit for bit. Over one step a hull at 100 m/s moves 2 m, one
  part in 4 200 of the home planet's 8.4 km scale height, so one read a step stays far under the drag's own size
  (registered as (kkkkk)).
- THE REST. A parked hull in a wind feels the wind's push in the rest test. It rests only if the floor's friction holds
  that push. Example: a 50 t hull of 12 m² (drag coefficient 0.82) in a 10 m/s wind feels about 0.012 m/s², and the home
  planet's grip holds about 8.35 m/s² (PH29), so it rests.
- WHAT DOES NOT FEEL THE AIR. A walker and a loose thing hold the realm's medium in their ambient, as they hold its
  field, but their steps read no drag: they state no drag facts (registered as (iiiii)). Open space past a realm's edge
  holds no medium.
- EXAMPLE. A 50 t hull of 12 m² flies at 100 m/s into a 10 m/s headwind at the home planet's sea level (1.227 kg/m³).
  Before the merge the track's step gave it no drag. Now it feels the drag of 110 m/s through the air, about 1.46 m/s².

**4. The tests that the merge changed** (each a fixture of its day, not a tolerance widened).
- ★ CORRECTED: `perf`'s `the_medium_pushes_a_hull_at_rest_downwind_and_spares_one_moving_with_it` expected the old
  step's explicit drag after 1 s at rest in a 10 m/s wind, `k·10²` = 0.012054 m/s. The track's step solves the drag
  exactly: `10 − 10/(1 + k·10·1)` = 0.012039 m/s. The known answer is now the exact law, within one write of the
  record's velocity grid (0.5 nm/s). The old tolerance, 10⁻¹² m/s, is finer than that grid. The test also reads the
  track's record (`vel_mps()`, `with_velocity`) in place of the old state's fields.
- ★ ADDED: `the_drag_in_a_wind_acts_on_the_velocity_relative_to_the_air` (vd-core): still air gives `drag_over`'s value;
  no drag gives the velocity back; at rest in a 10 m/s wind with `k` = 1.2 × 10⁻⁴ /m the body moves at the exact
  `10 − 10/(1 + k·10)` after 1 s (within 10⁻¹⁵ m/s); two halves equal one whole (within 10⁻¹⁴ m/s); a body that moves
  with the air keeps its velocity; a drag past any finite number gives the wind.
- Each test literal of `LoneFacts` (ten, in five files) gains `wind: ZERO`; each literal of `Ambient` in the tests
  (eight, in five files) gains `medium: None`; the charter of `perf`'s air test gains the `G·M` word.
- ★ ADDED after the first runs (item 5): three test worlds that the tests build by hand gain the realm's medium, as the
  shard's registration inserts it: the rest gates' rig, one stand test's world, and the field gates' `body_world`.

**5. The predictions, written before the runs, and the runs** (PH-Q14; B74's targeted runs, the debug build).
- Prediction 1, vd-core: every test passes. PASS: the library's 426 tests (both new tests among them), the step 1 gates'
  3 (their 3 release readings ignored) and 1 doc test.
- Prediction 2, vd-wire: every test passes at `PROTO_MINOR` 54 and the floor 50. PASS: the library's 112, the closed
  set's 7 and 1 doc test.
- Prediction 3, vd-sim's library: every test passes. FAILED: 882 passed, 15 failed and 17 were ignored. The cause: two
  test worlds that the tests build by hand (the rest gates' rig, 14 tests; one stand test's world, 1 test) held no
  realm's medium, and the law's pass now reads it with the realm's other facts (`RealmFacts`), so each stopped at its
  first step. The cure: each of the two fixtures inserts the medium, as the shard's registration does (`register.rs`).
  No line of the game changed for it. The rerun of the three modules (the rest gates, the stand, the driven step): 78
  pass and 2 are ignored; the 15 pass, and `perf`'s corrected medium test passes.
- Prediction 4, vd-node and vd-harness: every test passes. PASS: vd-node's 244 (1 timing reading ignored, as before) and
  its 5 tests on the virtual clock; vd-harness's 101.
- Prediction 5, vd-bins: the library's tests and the field gates' 9 pass. FAILED in two parts. (a) The field gates
  (`one_law_field`): 7 passed and 2 FAILED, G-LEVEL's gates of PH12 and PH13, by the cause of prediction 3: their world
  (`body_world`) held no medium, and `start_body` now writes the body's air into it. The same cure; the rerun: 9 pass,
  and 2 readings are ignored. (b) The library: the track stopped the run after 140 of its 149 tests, because the 9 left
  are the slow solves of a moon (B74; two of them FAIL since PH22's (e)). Of the 140, 128 passed, 9 were ignored and 3
  FAILED: three tests of the client's disk cache, `perf`'s own (registered as (lllll); run alone, 5 pass and 3 FAIL).
  The air's 4 tests and the body start's test pass.
- Prediction 6, vd-tests: the fence's 11 pass; the matrix 44 PASS and M4 (f) FAILED as registered. PASS as predicted: no
  realm of the matrix holds a medium, so its results are the same as before the merge.
- Prediction 7, vd-connection-plane: every test passes. PASS: 306.
- Clippy (`--no-deps`, `-D warnings`) on vd-core, vd-wire and vd-sim with their tests, and on vd-bins's library and the
  field gates: clean. The format: no file that the merge's cures changed needs a change. 27 files of `perf` need one (13
  examples of vd-bins, and files of the client, its render crate, the terrain and the surface import), and `perf`'s own
  copies of them need the same change.
- NOT RUN (B74): the 9 slow tests of vd-bins's library, the other 18 files of vd-tests, the client's tests, HR5's
  coverage of the merged code and the cluster gates.

**6. What stays open** (registered in D-PHYS-1; NOT CURED).
- (iiiii) A walker and a loose thing feel no air: their steps read no drag, because they state no drag facts.
- (jjjjj) A change of the air wakes no body at rest: today's medium does not change with time, so nothing is missed now.
- (kkkkk) The air is read once a step: at 100 m/s a hull moves one part in 4 200 of the scale height in a step
  (NOT MEASURED as a path's error).
- (lllll) Three tests of the client's disk cache FAIL, `perf`'s own since B399 (the terrain track's item).
- NOT RUN: HR5's coverage of the merged code and the cluster gates (B74). COMMITTED AND PUSHED on PH55's word.

Example: a 50 t hull of 12 m² flies at 100 m/s into a 10 m/s headwind over the home planet's sea. Before the merge the
track's step gave it no drag. Now the air slows it by about 1.46 m/s². When the hull parks in the same wind, the wind
pushes it with about 0.012 m/s², and the ground's grip (about 8.35 m/s²) holds it at rest.


### 3.86 PH55: F6, the open ends of a hand-over in an outage: the design and the gates before the code (2026-12-18; ruling PH55; the track's decisions under PH30; NOT A RULING)

NOT A RULING. The owner said "proceed according to the plan" (PH55), and the plan's next item is F6 (the physics plan's
section 4.1): the open ends of a hand-over in an outage, D-PHYS-1 (rrrr), (ssss), (tttt), (uuuu), (vvvv), (wwww) and
(yyyy). This section is the design and its gates, written before the code. Each item is read in the code and NOT RUN,
unless it says RUN. No part adds a field, an arm or a minor on the wire, and no part adds a row to a store, so no part
asks SL6.

**1. The owner's condition, and how F6 meets it.**
- *"Remember, all only based on laws, extremely generic, so it can be applied on any planet to any object, including
  realms (like falling ship realm, landing, etc)"*
- The track reads it as PH55 item 3 states (NOT RULED). F6 changes no law of motion. It changes the crossing machinery,
  which never reads how a thing moves (SL4). Each part reads only the facts of the hand-over: the directory's head, the
  fence of each commit, the shard that each commit named, the session that the hand-over names, and the point that the
  scan asked about. No part names a kind of thing, a kind of realm or a body.
- Each part that a hull can meet runs its gate on a player AND on a hull (a ship realm). Each part that changes a shard
  runs its gate on two shard kinds (HR4).
- F6-2 and F6-4 read a client's session, because only a client holds a stick and watches a picture. A hand-over that
  names no session does not change by them. Example: a pilot flies a hull from System 7 into the galaxy. The hull's
  hand-over names no session, and the pilot stays in the hull's realm and crosses nothing.

**2. The facts that the design reads** (read in the code, NOT RUN, unless it says RUN).
- (a) Each commit tells its source to demote (`SagaAction::Demote`, to `ctx.source`). A re-home's commit
  (`ReHomeCommit`) tells its target to adopt (`ReHome`), and F4 tells the gateway the head. NOTHING tells the shard that
  the earlier commit named, and that shard can be alive: the orchestrator takes a shard as dead from its silence. The
  shard's head arm ignores a head that names another owner, and a renewal of a lease gets no reply.
- (b) The existing `Demote` already ends a copy at its fence (`on_saga_demote`): an owned copy becomes a retained ghost
  at the newer fence, and the later orders of the older fence are late (D1); a ghost is only counted; a hull is released
  whole, unless the shard holds it at that fence or at a newer one.
- (c) An order toward a live shard waits on its lane through a cut, in its order. The test fabric's flap keeps it and
  delivers it after the window. The production mesh keeps each frame that has no acknowledgement in its retry buffer
  (`DEFAULT_RETRY_BUFFER_MAX_BYTES`, 4 MiB a lane) and tries it again; its report of an unreachable peer does not drop
  the frame. So an order that the orchestrator sends during the cut comes after the late promote.
- (d) The orchestrator routes each acknowledgement by the id of its hand-over alone (`deliver`), and it does not read
  the sender. So a late `PromoteAck` of the shard that the first commit named can count for a re-homed hand-over, before
  its target landed the thing.
- (e) A log-out (`end_session_of`) removes the session, sends `DetachSession` to the session's home shard, and revokes
  the session's head. The home shard marks its copy as departing, and it sends the revoke of the thing's record again
  until the directory agrees; the head with no record then removes the copy. The gateway answers no command of a
  hand-over whose session it does not hold (`transfer_unroutable`). Before the commit, a hand-over waits for the gateway
  (its preparation, its cut) and for the source (its freeze); its deadline aborts it, and the abort then waits for the
  gateway's two acknowledgements (`SourceThawed`, `DestAborted`) without end. After the commit, it waits for the
  gateway's `DeliveredToObservers` and `Released` without end (RUN by F4 as (rrrr)).
- (f) A hull's hand-over and a loose thing's hand-over name no session (`SessionId::NONE`).
- (g) The source checks its flush again (`flush_stale_exit`): when its own region still holds the thing's place (the
  point half of the scan's band rule), it ships nothing, keeps the flush, and tries it again at each tick within the
  request's life (`retry_pending_flushes`). The hand-over then aborts at its deadline. A hull skips the check: its scan
  asks about its place led by its velocity over the request's life (the early start, `led_pose`), so its flush ships
  while it is still inside. RUN by F4 as (yyyy).

**3. The parts and their order** (the track's decisions under PH30). Each part has its red run first, then its build,
its controls and its records.

| Part | What it cures | Today | Data on the wire |
|---|---|---|---|
| F6-1 | (uuuu); the hull's form of (ll) after the repair of the links; the late acknowledgement of item 2 (d) | (uuuu) RUN; the hull NOT RUN | none: the existing `Demote` |
| F6-2 | (rrrr) (a) and (b); D-23's WEDGE-1 after the commit; its twin before the commit | (rrrr) RUN; the twin NOT RUN | none |
| F6-3 | (yyyy): the quick turn of a player and of a hull; a late copy of a request | the quick turn RUN; the copy NOT RUN | none: the existing `Rejected` |
| F6-4 | (vvvv): the wait for the picture asks about its own session, with no pass over all sessions | NOT RUN | none |
| F6-5 | (ssss), (tttt), (wwww): the red run of each first, then its design | NOT RUN | stated at its design |

**4. F6-1: the re-home orders the shard that the earlier commit named to demote.**
- THE RULE: each commit that moves a thing away from a shard orders that shard to demote, at the commit's fence. The
  first commit orders its source, as today. A re-home's commit also orders the shard that the directory named before it
  (read in the same step, before the commit), when that shard is not the re-home's target. Each re-drive of the re-home
  sends the same order again to the hand-over's first destination, when the target is another shard. So the order is not
  lost where the orchestrator stops after its commit and before its send.
- The shard does not change: the existing `Demote` ends the copy (item 2 (b)). The order goes on the lane after the late
  promote, so it comes after it (item 2 (c)).
- THE PROMOTE'S OWN ACKNOWLEDGEMENT: a `PromoteAck` counts only from the shard that the hand-over's promote went to (the
  re-home's target, else the destination). The acknowledgement of another sender changes nothing, and it is counted.
  Only the `PromoteAck` needs this check: the former holder's `DemoteAck` comes in a state where it changes nothing.
- EXAMPLE: a player flies from System 7 into the galaxy, and the commit names the galaxy at fence 2. The galaxy's links
  are cut. The orchestrator takes the galaxy's shard as dead, and the re-home brings the player back to System 7 at
  fence 3. Then the links are good again. The held order to promote comes, and after it the order to demote at fence 3.
  The galaxy's copy becomes a ghost at fence 3 and stops. A hull goes the same way: the galaxy releases it.
- THE GATES AND THE PREDICTIONS (written before the run):
  - G-FORMER-HOLDER becomes a requirement: from the repair of the links, over 600 ticks, two shards simulate the player
    in at most 2 ticks (the fabric's delay between two held messages on one lane). Before F6-1: in each tick from the
    late promote to the end of the run (RUN as (uuuu)).
  - G-FORMER-HOLDER b: predicted PASS. Its clause "the older body stands apart from the player" is a clause of the
    fixture, and F6-1 removes that body. ★ CORRECTED with F6-1: the clause becomes the requirement above (the older body
    simulates in at most 2 ticks), and its distance is read only where the body exists. The clause on the drawn steps
    stays.
  - G-FORMER-HULL (NEW): the same cut on a hull that its pilot flies from System 7 into the galaxy (`a_hull_leaves`).
    Before F6-1: the galaxy still carries the hull 600 ticks after the repair. After: from the repair on, the galaxy
    carries or simulates the hull in at most 2 ticks, System 7 alone holds it, and the hull's head names System 7 at
    fence 3.
  - G-DEMOTE-FORMER (vd-node): a re-home's commit sends a `Demote` at the re-home's fence to the shard that the head
    named before the commit, and each re-drive sends it to the first destination; no order goes where that shard is the
    target.
  - G-OWN-PROMOTE-ACK (vd-node): a `PromoteAck` from another sender changes no state, and it is counted.
  - The controls: each of the three parts off; each one fails its gate.
  - A READING, not a requirement: in how many ticks the galaxy's frames carry the player's ghost after the demote.
    Predicted: at most the life of the hand-over hold (`handoff_hold_ttl_ticks`: each launcher of an armed world derives
    it from the arrival shield, and the test rigs derive it in the same way); the run reads its number.
- THE LIMITS (registered):
  - During the cut, both shards hold a hull: the galaxy landed it at its envelope before the cut, and the re-home plants
    it in System 7. That is the partition's form of (ll); its cure is F1c (D-3's self-fence), NOT BUILT. A player's copy
    does not simulate in the galaxy during the cut, because its order to promote waits on the lane.
  - A cut whose backlog fills the lane's retry buffer (4 MiB) sheds the order, and the copy stays until F1c.
  - A second re-home (the first target dies too): each re-drive sends its order to the first destination only, so the
    first target gets its order at the second re-home's commit alone.
  - The retained ghost: the demote opens the hand-over hold, so the galaxy's frames carry the ghost (its last place,
    still) to the galaxy's watchers for the life of the hold. The player's own client does not draw it (F4's rule, RUN
    in §3.80 item 7).
- THE COST AND A CRASH (PH35): one message for each re-home's commit and for each of its re-drives, one head read for
  each re-home's commit, and one comparison for each `PromoteAck`; no per-tick path. A crash of the former holder loses
  its copy of a player (a player is not stored before P7), and its boot releases a stale copy of a hull (F1b). A crash
  of the orchestrator after its commit and before its send: the re-drive sends the order again.

- ★ CORRECTED after the red run, before the code (2026-12-18; the track's decisions under PH30). The red run, the order
  of two held messages, a third part of F6-1 and a correction of the hull's cell:
  - THE RED RUN, on today's code (RUN; 0 passed, 3 failed). G-FORMER-HOLDER FAILED as predicted: two shards simulate the
    player in 600 of 600 ticks, and the galaxy's frames carry no ghost of it. G-FORMER-HOLDER b FAILED as predicted: the
    older body simulates in 34 ticks, and the player is in the galaxy again after 43 ticks. G-FORMER-HULL FAILED, and
    its prediction FAILED AS WRITTEN: two shards hold the hull in 175 of the 600 ticks, not in each of them, and at the
    end the galaxy alone holds the hull, at fence 6.
  - WHAT THE HULL DID (RUN, by a trace of each tick that is not kept). The cell's stick (-1 from the return to the end
    of the cut, and then held) drove the hull back through System 7 at up to 18.4 m/s. The hull left System 7 at its far
    side by a lawful crossing (fence 4), and its envelope took the place of the galaxy's stale copy. Then the galaxy
    sent the hull back into System 7 (fence 5), and System 7 sent it out again (fence 6), all in 10 ticks. Why the hull
    went back in (read in the code, NOT RUN): the galaxy's scan kept the stale copy's last led place as the hull's swept
    prior (`ExteriorScan`), and the line from that place to the new one passed through System 7. That is a second defect
    of the stale copy. F6-1 removes it with the copy: a released hull leaves the scan's live set, so its rows leave at
    the next scan.
  - THE CORRECTION OF THE HULL'S CELL: the pilot stops the hull inside System 7. A pilot of the fixture reads the hull's
    speed along its way out on System 7's shard at each tick of the watch. It pushes against that speed while the speed
    is more than half a push step (0.05 m/s: 2 m/s² for one tick of 0.05 s), and then it lets the stick go. The way out
    is the direction of the hull's velocity before the hull leaves. The cell watches 600 ticks, as before. THE
    PREDICTION for the corrected cell, written before its run: before F6-1, two shards hold the hull in each of the 600
    ticks (the galaxy's stale copy flies on), both hold it at the end, and the head names System 7 at fence 3; after
    F6-1, two shards hold it in at most 2 ticks, System 7 alone holds it at the end, and the head is the same.
  - THE ORDER OF TWO HELD MESSAGES (read in the code, NOT RUN). Fact 2 (c) is half wrong, and it is ★ CORRECTED here.
    The test fabric does not keep the order of two held messages on one lane through a flap: it tries each one again on
    its own beat (`FaultFabric::pump` and `deliver_attempt`: a refused try is tried again `retry_delay_ticks` later), so
    the later message can come first. The transport's contract promises the order on one lane (`Transport`, its item 3),
    and the production mesh keeps it, but a cure that holds in both orders needs no such promise. So in the galaxy the
    order to demote at fence 3 can come before the held promote at fence 2. The galaxy's copy is then a ghost that it
    never promoted, so the demote changes nothing (`self_fence_skipped`). The promote then flips the ghost, and two
    shards simulate the player for ever.
  - THE THIRD PART, THE SHARD'S GUARD: a demote that meets a copy that does not simulate on this shard takes the copy's
    fence up to the demote's fence, never down (`AuthorityCmd::GhostRefresh`). A promote or a crossing of an older fence
    that comes after it is then late (D1, `Authority::step_is_late`), and the shard only acknowledges it. The rest of
    the arm stays as it is: the hold, the latch and the acknowledgement. "The shard does not change" is ★ CORRECTED: the
    shard changes in this one arm, and its gate runs on two shard kinds (HR4). A hull needs no guard: a hull's promote
    only acknowledges its envelope, and a late envelope waits for its head (part 2d-1). Example: the galaxy holds the
    player's arrival as a ghost that it never promoted. The order to demote at fence 3 comes first, and the ghost takes
    fence 3. The held promote at fence 2 comes next, and it is late. The player stays in System 7 alone.
  - THE NEW GATE G-DEMOTE-FIRST (vd-sim, on two shard kinds): a copy that landed as a ghost takes the order to demote at
    fence 3 first, and then the promote and a copy of the crossing at fence 2. The ghost holds fence 3, the promote and
    the crossing are late, and the copy never simulates. The control: with the guard off, the promote flips the copy at
    fence 2. The controls of F6-1 become four, one for each part.
  - THE TWO DEMOTES OF A RE-HOME, made exact: the re-home's adopt (at its commit and at each re-drive) orders the
    hand-over's first destination to demote, when that shard is not the target. The re-home's commit also orders the
    shard that the head named before it, when that shard is neither the target nor the first destination (a second
    re-home). So no shard gets two orders at one commit. G-DEMOTE-FORMER runs both: a first re-home, and a second one
    whose first target died too.
  - THE PROMOTE'S OWN ACKNOWLEDGEMENT, made exact: the check reads the state that a `PromoteAck` changes (`Promoting`).
    There the promoter is the re-home's target, else the first destination. In any other state the acknowledgement
    changes nothing already, so the check passes it on.
  - AN OLDER TEST CORRECTED WITH F6-1 (predicted before the run):
    `a_rehomed_promoting_redrives_the_adopt_to_the_live_target_via_scan_deadlines` asserts that a re-drive sends nothing
    to the first destination. F6-1 sends it the order to demote. So the assert is ★ CORRECTED to its own intent: no
    promote goes there, and the one message there is the order to demote at the re-home's fence.
  - A READING with G-DEMOTE-FIRST: a ghost that never simulated and takes the demote's fence emits for the life of the
    hold, as a demoted copy does (`emits`). So the galaxy's watchers see it still at its arrival place for that life.
    The e2e cells read the number of those ticks (the ghost reading above).
  - REGISTERED (read in the code, NOT RUN): a hull's envelope that lands beside an older copy of the same hull keeps the
    older copy's rows of the scan (its swept prior, its membership and its latch). After F6-1 only a lost order to
    demote (a shed lane, the limit above) or an order that comes after the new envelope leaves such a copy.

- ★ CORRECTED after the build's first and second runs (2026-12-18; the track's decisions under PH30). Two runs of the
  three cells, a fault of the guard that the second run showed, the fixtures of the promote's acknowledgement, and the
  predictions of the gates and the controls:
  - THE BUILD'S FIRST RUN (RUN; 0 passed, 3 failed). G-FORMER-HOLDER FAILED: two shards hold the player in 600 of 600
    ticks. The cause (RUN, by a trace of each tick that is not kept): the order to demote at fence 3 came to the galaxy
    before the held head and the held promote at fence 2. The galaxy's copy was then an arrival that waited for its
    grant (a ghost at the genesis fence, not granted), and the guard's finder looked only for a granted copy. So the
    guard did nothing; the late head granted the copy, and the late promote made it simulate at fence 2. G-FORMER-HOLDER
    b FAILED by the same cause (the older body simulated). G-FORMER-HULL FAILED, and the braking pilot's prediction
    FAILED AS WRITTEN: the re-home put the hull back 71 m out along its way out, past System 7's shell of 60 m, and the
    pilot stopped it at 70.2 m. 29 ticks after the repair of the links, System 7 sent the hull into the galaxy by a
    lawful crossing at fence 4. The galaxy had released its stale copy (two holders in 0 ticks), so F6-1 worked for the
    hull, and the fixture did not.
  - THE CURES OF THE FIRST RUN. (1) THE ARRIVAL'S FINDER: where no granted copy is here, the guard fences an arrival
    that waits for its grant (`arrival_before_grant`: the thing, an adopt, not granted, not departing). Its late grant
    leaves the fence as it is, so its late crossing and its late promote are late too. A login's copy is never an
    arrival, so the guard never fences a login. (2) THE HULL'S PILOT brings the hull back to the berth's place, 30 m
    along its way out, and stops it there (`Leaver::bring_back`): it flies toward that place no faster than the speed
    from which half the push stops it there, and it lets the stick go within half a push step of that speed.
  - THE BUILD'S SECOND RUN (RUN; 2 passed, 1 failed). G-FORMER-HOLDER b PASS. G-FORMER-HULL PASS: two shards hold the
    hull in 0 of 600 ticks, at the end System 7 alone holds it, the head names System 7 at fence 3, and the hull stands
    29.82 m out at -0.6 m/s (the berth at 30 m; the pilot swings it within about 0.3 m of the berth, because the stick
    reads a record one tick old). G-FORMER-HOLDER: two shards hold the player in 0 of 600 ticks, so its requirement
    PASS; but its clause "the gateway refuses one word of a former holder" FAILED AS WRITTEN (0 refused): the galaxy's
    copy never promotes now, so it says no word. ★ CORRECTED: the clause requires no word (0). F4's rule keeps its own
    tests in the gateway's crate. The third run, with the clause corrected and no other change (RUN): 3 of 3 PASS.
  - A FAULT OF THE GUARD (read in the code after the third run, and shown by the first run's trace). The second run read
    "the galaxy's frames carry the player's ghost in 55 ticks". The demote's arm opens a hand-over hold after the guard,
    as after a source's demote. In the order of the runs (the demote before the grant), the late crossing then came late
    and landed no pose and no state. So after its late grant the fenced arrival emitted as a retained ghost at the place
    where an arrival is made, the galaxy's centre, for 55 ticks. The hold also made the galaxy speak for the player. The
    first correction's reading ("its arrival place") is ★ CORRECTED: that is the place in order (a) only. ★ THE CURE: a
    demote that only fences a copy that never simulated here leaves the latch and the hold as they are, as a late demote
    does. That copy was never the hand-over's source, so it has nothing to relay. A copy at the demote's own fence is a
    redelivery at the source, and its hold opens as before. ★ ADDED to G-FORMER-HOLDER: the galaxy's frames carry no
    ghost of the player (0 ticks), a requirement now.
  - THE FIXTURES OF THE PROMOTE'S ACKNOWLEDGEMENT (found by reading before the runs). Four older tests sent a promote's
    acknowledgement from the gateway's node: three through the vd-node rig's `Rig::ack`
    (`durable_happy_path_drives_the_gateway_through_the_direct_commit`,
    `early_delivery_in_demoting_is_carried_into_promoting_and_never_lost`,
    `an_exterior_request_starts_a_session_less_saga_that_walks_to_done_without_a_gateway`) and one in `arrival_race_e2e`
    (`a_healthy_crossing_keeps_the_planet_alive_all_the_way_to_done`). In production only the promoter sends it
    (`on_saga_promote`, the re-home's arm). With F6-1's check of the sender these tests would wait for ever. ★ CORRECTED
    before the runs: they send it from the destination's node (`Rig::promote_ack`, `promote_ack`).
  - THE GATES, as written before their runs. G-DEMOTE-FIRST (vd-sim; a star system's and a planet's shard kind, HR4):
    two orders. (a) THE GRANTED ARRIVAL: the grant and the crossing came, then the order to demote at fence 3, the
    promote at fence 2 and a copy of the crossing (a redelivery: the row stays). (b) THE ARRIVAL BEFORE ITS GRANT: the
    crossing waits, then the order to demote at fence 3, the grant and the promote at fence 2. Required in each order:
    the copy holds fence 3 and never simulates, the shard never holds a hold as the player's source, one promote late,
    one copy fenced and no demote late, one crossing applied in (a) and one late in (b), and both acknowledgements sent.
    The saga's G-DEMOTE-FORMER (the machine's part): an order to demote goes only to a first destination that is not the
    target, at the commit and at each re-drive. G-DEMOTE-FORMER (vd-node): a first re-home orders the first destination
    once, and a second re-home orders the first re-home's target and the first destination once each, and no target gets
    an order. G-OWN-PROMOTE-ACK (vd-node): in `Promoting` only the promoter's acknowledgement moves the saga, another
    node's is counted, and every other acknowledgement goes on.
  - THE PREDICTIONS, written before the runs: every gate above PASS; the three corrected saga tests, the corrected
    re-drive test and the four corrected fixture tests PASS; G-FORMER-HOLDER: two holders in 0 ticks, the ghost in 0
    ticks, no word refused; G-FORMER-HOLDER b and G-FORMER-HULL as in the second run; the matrix's other 43 cells as
    before (42 pass, M4 (f) as registered).
  - THE CONTROLS, one for each part, each a change of the work tree that is undone after its run. (1) No order to the
    first destination (`demote_first_destination` gives nothing): the saga gate fails, and G-FORMER-HOLDER and
    G-FORMER-HULL fail (predicted: two shards hold the player and the hull in each of the 600 ticks, both hold the hull
    at the end, and the head names System 7 at fence 3). (2) No order to the replaced holder: G-DEMOTE-FORMER fails in
    its second case. (3) No check of the sender: G-OWN-PROMOTE-ACK fails. (4a) No guard: G-DEMOTE-FIRST fails in both
    orders. (4b) No arrival's finder: G-DEMOTE-FIRST fails in order (b) only, and G-FORMER-HOLDER fails. (5) A hold for
    a fenced copy: G-DEMOTE-FIRST fails in both orders (the hold), and G-FORMER-HOLDER fails by its ghost.

- ★ CORRECTED after the third run, before the controls (2026-12-18; the track's decisions under PH30). Three holes found
  by reading, the third cure, its gates and the predictions:
  - THE TRANSPORT'S ORDER (read in the code; NOT RUN before this block). The production transport keeps the order of one
    lane (one peer, one class of message); the test fabric does not. In that order the galaxy gets the held head,
    crossing and promote at fence 2 before the re-home's order to demote at fence 3. Its copy then simulates at fence 2
    for a moment (within G-FORMER-HOLDER's bound of 2 ticks), and the order then demotes it as at a source: the arm
    opens a hand-over hold, so the galaxy draws a frozen ghost of the player at the seam for the hold's life and speaks
    for the player. A re-home's replaced target (a copy that a first re-home placed there) does the same at a second
    re-home.
  - A REPEATED ORDER (read in the code; NOT RUN before this block). The saga sends its order to the first destination
    again at each re-drive. A second order at the fence that the guard gave the copy is a redelivery to the guard, so
    the arm opens a hold: the fault of the second run comes back where the saga re-drives during a cut.
  - THE HOLD'S CLAUSE OF G-DEMOTE-FIRST WAS VACUOUS (read in the test). The unit rig's configuration disarms the
    hand-over hold (`handoff_hold_ttl_ticks: 0`), so no hold opened in its runs, and the second correction's control (5)
    predicted a failure that could not come. ★ CORRECTED before any run: the gate's runner arms the hold as the shipped
    configuration does (1 000 ticks), and a case of a true source requires the hold.
  - ★ THE THIRD CURE: A HOLD OPENS ONLY WHERE THE ORDER STOPS THE SOURCE'S OWN SIMULATION. The demote's arm opens the
    hold and clears the latch only where (1) the order makes a ghost of a copy that simulated here (a copy that the
    guard fences, a late order and a repeated order leave both as they are; an order that finds no copy clears the latch
    as before and opens no hold, because a hold of no copy has nothing to draw), and (2) the hand-over did not place the
    thing here: no row of its promote and no row of its re-home is in this shard's journal under the hand-over's id. A
    source never promotes and never re-homes in its own hand-over, and the source's own order comes before any re-home
    (the demote before the promote), so the rule needs no new data, no field and no arm. It reads only the copy's own
    authority and the hand-over's own rows, and it names no kind of thing and no kind of realm. A hull's arm (its
    exterior key) is not changed: it releases the hull's exterior and has no hold.
  - THE COST AND A CRASH. Two reads of the journal's ordered set at each order (logarithmic in its rows), nothing a
    tick, no pass over things, rows, sagas or children. A crash of the former destination loses its copy (PH35's limit);
    after its restart the order finds no copy, so it opens no hold. THE LIMIT: a row stays W ticks after the last new
    row of its hand-over (256 ticks); an order that comes to a former destination later than that opens a hold as
    before. In the transport's order the order comes right behind the promote, and a copy that simulated W ticks fails
    G-FORMER-HOLDER's bound first.
  - THE GATES, written before their runs. G-DEMOTE-FIRST gets four cases more, on both shard kinds, the hold armed in
    all six: (c) A REPEATED ORDER BEFORE THE GRANT: order (b) with the order to demote twice; required as in (b). (d)
    THE TRANSPORT'S ORDER: the grant, the crossing and the promote at fence 2, then the order at fence 3; required: the
    copy simulates (before the order), then holds fence 3, no hold, no promote late, no copy fenced, no order late, one
    crossing applied, both acknowledgements. (e) A RE-HOME'S REPLACED TARGET: a re-home at fence 2 and its head place
    the player here, then a second re-home's order at fence 3; required as in (d) with no crossing (the re-home's
    acknowledgement is a promote's). (f) THE TRUE SOURCE (the anti-vacuity of the hold's clause): the player came here
    by a hand-over with id 7 at fence 2 and leaves by another with id 8 at fence 3; required as in (d), but THE HOLD
    OPENS.
  - THE PREDICTIONS, written before the runs. On the work tree before the third cure, the hold armed: (a), (b) and (f)
    PASS; (c), (d) and (e) FAIL by the hold. After the cure every case PASS, and the older tests of the demote's arm as
    before (`the_saga_demote_flips_the_source_to_ghost_and_acks_unconditionally`, the hold's own tests and the matrix).
    The matrix does not reach (d) and (e): the test fabric's order put the order before the promote in the runs, so its
    readings stay as in the third run.
  - THE CONTROLS, in addition to (1)–(5). (5) now fails G-DEMOTE-FIRST in (a), (b) and (c). (6) A hold where the
    hand-over placed the thing (the cure's condition (2) off): G-DEMOTE-FIRST fails in (d) and (e) only. (7) A hold at a
    repeated order (the cure's condition (1) off for a ghost at the order's own fence): it fails in (c) only.

- ★ RUN after the third cure (2026-12-18; COMMITTED LOCALLY on PH56's word, pushed by PH57). The red run of the third
  cure, the runs after it, the controls, what a crash loses and the cost, and the limits:
  - THE THIRD CURE'S RED RUN (RUN, on the work tree before the cure, the hold armed): (a), (b) and (f) PASS; (c), (d)
    and (e) FAILED by the hold alone, on both shard kinds, as predicted. In (c) the repeated order opened a hold at the
    fenced copy; in (d) the copy that the hand-over promoted here kept a hold after the order; in (e) the copy that the
    re-home placed here did the same.
  - THE RUNS AFTER THE CURE (RUN). G-DEMOTE-FIRST PASS in its six cases on both shard kinds. vd-sim 899 PASS (17
    ignored), vd-node 246 PASS. The matrix 45 PASS, and M4 (f) FAILED as registered. G-FORMER-HOLDER: two shards hold
    the player in 0 of 600 ticks, the galaxy's frames carry no ghost (0 ticks; 55 before the second correction), no word
    refused, the route and the head System 7 (at fence 3), no saga left. G-FORMER-HOLDER b: the player in the galaxy
    again 44 ticks after the repair of the links, the head the galaxy at fence 4, the client drew it from 35.15 to
    39.45 m out, the largest step 0.30 m from one tick to the next (the tolerance 0.5 m). G-FORMER-HULL: two shards hold
    the hull in 0 of 600 ticks, no ghost, at the end System 7 alone holds it, 29.82 m out at -0.6 m/s (the berth at
    30 m), the head System 7 at fence 3, no saga left. The 13 scenario files PASS: `arrival_race_e2e` 6,
    `p2_transfer_gates` 8, `p3_crash_matrix` 6, `p3_orch_kill` 7, `p3_transient` 13, `hull_crossing_e2e` 3,
    `crossing_e2e` 7, `crossing_same_node_e2e` 3, `crossing_nesting_e2e` 2, `three_shard_round_trip_e2e` 4,
    `three_shard_round_trip_durable_e2e` 1, `realm_lifecycle_e2e` 12, `ship_flight_e2e` 1. Clippy is clean on vd-sim,
    vd-node and the two changed test files, and the format holds. Each prediction of the three corrections HOLDS, with
    the additions below.
  - THE CONTROLS (RUN), each a change of the work tree that is undone after its run (each file compared before and
    after). (1) No order to the first destination: the saga gate FAILED, G-DEMOTE-FORMER (vd-node) FAILED in its first
    case, G-FORMER-HOLDER FAILED (two holders in 600 of 600 ticks, one word refused), G-FORMER-HULL FAILED (600 of 600;
    at the end both shards hold the hull; the head System 7 at fence 3), as predicted; G-FORMER-HOLDER b FAILED too (the
    older body simulated in 34 ticks, 12.3 m from the player). (2) No order to the replaced holder: G-DEMOTE-FORMER
    FAILED in its second case, as predicted. (3) No check of the sender: G-OWN-PROMOTE-ACK FAILED (the first
    destination's PromoteAck moved the re-homed saga), as predicted. (4a) No guard: G-DEMOTE-FIRST FAILED in (a), (b)
    and (c) (the copy simulated at fence 2), as predicted for (a) and (b). (4b) No arrival's finder: G-DEMOTE-FIRST
    FAILED in (b) and (c), as predicted for (b); G-FORMER-HOLDER FAILED (600 of 600), as predicted, and G-FORMER-HOLDER
    b FAILED too. (5) A hold for a fenced copy: G-DEMOTE-FIRST FAILED in (a), (b) and (c) by the hold, and
    G-FORMER-HOLDER FAILED by its ghost (55 ticks), as predicted. (6) A hold where the hand-over placed the thing:
    G-DEMOTE-FIRST FAILED in (d) and (e) only, as predicted. (7) A hold at a repeated order: G-DEMOTE-FIRST FAILED in
    (c) only, as predicted.
  - WHAT A CRASH LOSES AND THE COST (PH35, PH48). A crash loses nothing more than before: the orders are the saga's own
    messages on its reliable lane, the saga keeps its state in the orchestrator's snapshot, and a live saga sends the
    order to the first destination again at each re-drive after a restart. The cost: one message more at a re-home's
    commit and one at each re-drive, only where the target is not the first destination; one comparison at each
    promote's acknowledgement; at a shard, two reads of the journal at each order. Nothing a tick, and no pass over
    things, rows, sagas or children.
  - THE LIMITS, registered (D-PHYS-1 (mmmmm) to (ppppp)). (mmmmm) A FENCED COPY STAYS AS A TOMBSTONE (read in the code,
    NOT RUN): the galaxy's fenced ghost of the player stays in its map of copies, where it makes the late steps of the
    older hand-over late, until a return lands on it or the session ends; one copy for each such event, in each pass
    over the copies. (nnnnn) THE B-CELL'S STEP (RUN): the largest drawn step in G-FORMER-HOLDER b is 0.30 m with F6-1
    and before F6-1 0.10 m, as in the runs where the galaxy's copy was not fenced but simulated at fence 2 (the controls
    (1) and (4b)); so the step follows the fenced copy that the second hand-over lands on (inferred from the controls;
    its cause NOT read). (ooooo) TWO WINDOWS (read in the code, NOT RUN): an order that comes to a former destination
    more than W ticks (256) after its hand-over's last new row there opens a hold as before; and where the orchestrator
    dies between the late promote and the order on one lane after its saga ended, no order comes, and the second holder
    of (uuuu) stays. (ppppp) THE TRANSPORT'S ORDER END TO END (NOT RUN): the test fabric does not keep the order of a
    lane through a cut, so no matrix run put the late promote before the order; that order is RUN in vd-sim only
    (G-DEMOTE-FIRST (d) and (e)). There the galaxy's copy simulates at fence 2 for a moment before the order (within
    G-FORMER-HOLDER's bound of 2 ticks).
  - OWED: HR5's coverage of F6-1 and the cluster gates (B74). NEXT: the owner's word on F6-1's commit; then F6-2 (item
    5), its red run first.
- ★ PH56 (2026-12-18, "COmmit and proceed"): items 1 to 4 (F6-1, with this record) are COMMITTED LOCALLY in one commit
  and pushed by PH57 (the word names no push). F6-2 (item 5) starts, its red run first.

**5. F6-2: a hand-over whose session ended ends as a log-out ends.**
- THE RULE AT THE ORCHESTRATOR: at each deadline of a hand-over that names a session, the orchestrator reads the
  session's head. When there is none (the client logged out, or the lease of its gateway lapsed), the hand-over takes
  the new event `SessionEnded`, and it does not wait for the gateway again:
  - before the commit (it waits for the gateway's preparation, its cut or the source's freeze, or for the two
    acknowledgements of its abort): it aborts at once and clears its lock, with no thaw through the gateway, because no
    input is left to give back;
  - after the commit (the swap of the route, the demote, the promote, a re-homed one too, or the release): it is done.
- Then the orchestrator ends the log-out where nobody else can: it revokes the thing's record where the record still
  stands at the fence that this hand-over left (before the commit, the source's fence; after it, the commit's or the
  re-home's), and it sends the head (no record) to each shard that the hand-over named (the source, the destination, the
  re-home's target). Where the record moved on (a newer hand-over took it), it does nothing; that hand-over meets the
  same rule.
- THE RULE AT THE SHARD: a head that says that a thing has no record removes each granted copy of the thing, not only a
  departing one, and it sends `EntityRemoved` to the shard's watchers once. A copy that is not granted does not change
  (a login's race). `SessionDetached` goes only for a copy that has a client.
- WHY A SESSION: only a client holds a stick and watches a picture, so only the end of a session can leave a hand-over
  that waits for a gateway. A hull and a loose thing name none (item 2 (f)), and the rule never acts on them.
- THE END STATE is the end state of a log-out today (B145's interim: a log-out removes the player). At P7 the same point
  saves the player's records first.
- A GATEWAY THAT DIES: its leases lapse, and the reaper revokes the heads of its sessions. A hand-over of such a session
  then ends by this rule, and its player is removed. A player of that gateway outside a hand-over stays where it is,
  with no client, as today: an older fault, registered with F6-2 and NOT CURED by it.
- EXAMPLE: a player flies into the galaxy, and the galaxy's shard dies after the commit. The player logs out 5 ticks
  later, and the log-out goes to the dead shard. The re-home lands the player's body in System 7 with no client. At the
  next deadline of the hand-over the session has no head: the hand-over ends, the record is revoked, and System 7
  removes the body.
- THE GATES AND THE PREDICTIONS:
  - G-LOG-OUT-OUTAGE: the RUN cell of (rrrr) turns round. 600 ticks after the log-out: no body, no session and no open
    hand-over (before: a body, 0 sessions and 1 open hand-over).
  - New cells: (b) a log-out after the re-home landed; (c) a log-out after the commit, with every shard alive (before:
    WEDGE-1, the hand-over open without end); (d) a log-out before the commit (before: the abort waits without end;
    NOT RUN today). In each one: no body, no session and no open hand-over within one deadline after the log-out.
  - G-SESSION-ENDED (vd-node): each state takes `SessionEnded` as above; a hand-over whose session has a head does not
    change; a hand-over that names no session never reads a head.
  - G-NONE-HEAD (vd-sim, two shard kinds): a head with no record removes a granted copy once; a copy that is not granted
    stays.
  - The controls: the event off, the revoke off, the shard's rule off.
- THE COST AND A CRASH: one directory read for each deadline of a hand-over that names a session (a deadline comes once
  in each period of a re-drive or of an abort, never at each tick of a thing), and one revoke and at most three heads,
  once. A crash of the orchestrator after the revoke's commit and before its heads loses the heads, and a copy then
  stays with no client; the net is the head in answer to a refused renewal (D-3), NOT BUILT, registered.
- ★ ADDED BEFORE THE RED RUN (2026-12-18; the track's decisions under PH30; written before its run): THE CELLS, THEIR
  RIGS AND THEIR PREDICTIONS.
  - THE MATRIX (`tests/tests/crossing_matrix_e2e.rs`, `a_log_out`): four cells, each on two pairs of realms (System 7
    into the galaxy, and a planet into System 7), so eight tests. (a) THE LOG-OUT IN THE OUTAGE: the far shard dies at
    the commit, and the player logs out 5 ticks later; F4's reading test becomes this cell, and the cell's comment keeps
    its old name. (b) THE LOG-OUT AFTER THE RE-HOME: the far shard dies at the commit, the home shard's link to the
    gateway is held, and the player logs out 3 ticks after the re-home landed it at home, so the hand-over waits in its
    re-homed promote. (c) THE LOG-OUT AFTER THE COMMIT, with every shard alive. (d) THE LOG-OUT BEFORE THE COMMIT, with
    every shard alive: the orchestrator's link to the gateway is held from the hand-over's start, so the hand-over waits
    for the gateway before its commit. A held link opens 5 ticks after the log-out.
  - REQUIRED in each cell: the cell's fixture at the log-out (one hand-over open in the cell's phase; in (b) a re-homed
    promote and a record that names home; in (d) a locked record); then, within one deadline after the log-out (24 ticks
    after the commit and 40 before it: the deadline of 8 or 24 ticks, the session's revoke and the heads on their
    links), no live shard holds a copy of the player, the directory holds no record of it, the gateway holds no session
    and no hand-over is open; 600 ticks later the same.
  - PREDICTED on `c3a640a6`, read 600 ticks after the log-out: each of the eight tests FAILS. (a): the home shard holds
    the re-homed body, which simulates; the record stands at the re-home's fence; 1 hand-over is open (F4's reading).
    (b): no copy and no record (the body's own revoke ran after its slot joined it, because the re-home's commit cleared
    the lock), and 1 hand-over is open (the re-homed promote waits for a picture that nobody looks at). (c): the home
    shard keeps its retained copy, which does not simulate (nothing tells it that the player left: the galaxy's copy
    never fed it, and the hold's expiry tells the watchers only); 1 hand-over is open (WEDGE-1); the record is gone
    where the destination's copy was granted at the log-out. (d): the home shard keeps a departing copy, which
    simulates, because the lock refuses its revoke; the locked record stands; 1 hand-over is open (its abort waits for
    the gateway's acknowledgement, and the gateway drops each command of a session that it does not hold,
    `transfer_unroutable`).
  - G-NONE-HEAD (`crates/sim/src/stub/tests/late.rs`; each case on a star system's and a planet's shard kind; a
    bystander in the realm; two heads with no record, each in a tick of its own): (a) the login copy and (b) the
    retained copy at the source after its demote: removed, one `SessionDetached` to the gateway, one removal to the
    bystander's gateway at the rig's tick, nothing at the second head; (c) the body with no client that a re-home placed
    here: removed, no `SessionDetached`, one removal; (d1) a login before its grant and (d2) a slot before its head:
    kept, nothing sent; (e) today's log-out, the departing copy: as (a). PREDICTED on `c3a640a6`: (a), (b) and (c) FAIL
    (the copy stays, and nothing is sent); (d1), (d2) and (e) PASS.
- THE RED RUN on `c3a640a6` (2026-12-18): G-NONE-HEAD as predicted: (a), (b) and (c) FAILED on both shard kinds (the
  copy stays, with no `SessionDetached` and no removal), and (d1), (d2) and (e) PASS. The matrix: six of the eight tests
  FAILED as predicted, and the two (b) tests PASSED, so the prediction for (b) FAILED AS WRITTEN. In each cell at most
  one live shard simulated the player at one tick.
  - (a), both rigs: 600 ticks after the log-out the home shard holds the re-homed body, which simulates; the record
    stands at the re-home's fence 3; the re-homed promote is open (F4's reading again).
  - (b), both rigs: nothing is left 6 ticks after the log-out. The cause, read in the code after the run (NOT MEASURED):
    the body's own revoke removed the record; at the hand-over's next deadline the scan reads the owner of a subject
    with no record as the hand-over's first destination (`map_or(ctx.dest, ..)`), which is dead; so the re-home fires
    again toward home, its commit loses on the missing record, and the hand-over ends as `Aborted { reason: CasLost }`.
    So today's code ends this case by an older path, D-37's re-home, and only because the first destination is dead.
    F6-2's rule acts first at the same deadline. With the event off (a control), (b) is predicted to PASS by this older
    path.
  - (c), both rigs: the home shard keeps its retained copy, which does not simulate; the record stands at the commit's
    fence 2 and names the far shard, which holds no copy; the promote waits for a picture (WEDGE-1). By a reading of the
    code (NOT MEASURED): the far shard's slot was not granted yet at the log-out, so its detach dropped the slot with no
    revoke, and the far shard then acknowledged the promote (`promote_acked: true`).
  - (d), both rigs: the home shard keeps a departing copy, which simulates; the locked record stands at fence 1; the
    abort waits for the gateway's acknowledgement
    (`Aborting { reason: PrepareTimeout, awaiting_thaw: false, awaiting_abort_ack: true }`).
- ★ CORRECTED BEFORE THE BUILD'S RUN (2026-12-18; the track's decisions under PH30): THE SLOT, THE STATES THAT ASK, THE
  ACTIONS, THE FIXTURES AND THE BUILD'S PREDICTIONS.
  - THE SHARD'S RULE ALSO REMOVES AN ADOPTING INPUT SLOT. A slot exists only after a commit (the gateway opens it at the
    commit), so a head with no record says that the record went after it, and that the thing has no holder anywhere. The
    slot goes with one `SessionDetached` to its gateway (it has a client: the one rule) and with no removal message (it
    was never granted, so it never emitted). Else it asks for the head at each tick for ever and keeps its realm awake
    (PH52's occupancy). A late slot meets this case: an `OpenInputSlot` that comes after the end's revoke. A login
    before its grant stays, because its own grant makes its record. So G-NONE-HEAD (d2)'s requirement changes from
    "kept" to this removal, and the red run's reading of (d2) (the slot kept, nothing sent) does not meet it.
  - THE STATES THAT ASK (the FSM's `ends_with_session`): before the commit AwaitProvision, Preparing, Cutting, Freezing
    and Aborting; after it Swapping, Demoting, Promoting (a re-homed one too) and Releasing. Not CommittingCas (its
    commit may have won, and its own re-drive decides), not ReHoming (a re-home's commit; the standing re-home's saga
    parks there with a placeholder session, which D-37's Slice 4 must replace with the real session or with none,
    registered), not a loose thing's walk (it names no session), and not the two ends. A gate proves that this set is
    exactly the set of the states that the event changes.
  - THE ACTIONS. Before the commit: `ClearTransferLock`, then `EndSession` at the source's fence (the directory refuses
    to revoke a locked record), then `Tombstone`. No compensator goes to the gateway (it drops each command of a session
    that it does not hold), and no rejection goes to a client that left. The source's latch-clear (Mechanism Y) is owed
    as at each abort of a crossing, and its head-check drops it when the record is gone. After the commit: `EndSession`
    at the commit's fence (or the re-home's) with the re-home's target, then `Tombstone`. The heads go once to each
    distinct shard among the source, the destination and the target. A revoke that the directory refuses (the record
    moved on) sends nothing. A record that is gone already (the body's own revoke) still sends the heads.
  - THE SAGA'S PROPERTY TEST: its invariant "a frozen source is thawed or committed" also accepts `EndSession`, because
    no gateway can carry a thaw of a session that ended, and the head with no record removes the frozen copy instead.
  - SEVEN TESTS OF vd-node ON A DIRECTORY BUILT BY HAND
    (`scan_deadlines_re_drives_a_due_saga_re_arms_it_and_skips_a_fresh_one`,
    `scan_deadlines_re_drives_a_parked_aborting_saga`,
    `scan_deadlines_self_promotes_a_demoting_saga_with_a_confirmed_dead_source`,
    `a_rehomed_promoting_redrives_the_adopt_to_the_live_target_via_scan_deadlines`,
    `g_head_push_a_re_home_brings_the_head_of_its_thing`, `g_head_push_e_a_player_s_crossing_brings_no_head` and
    `g_rehome_stick_the_gateway_gets_the_players_head_at_the_re_home_and_at_each_re_drive`) hold a player's hand-over in
    a state that asks, and no head of its session. So the new rule ends their hand-overs at the deadline. Each of their
    fixtures now states the session's head (`session_head`; in the cluster the gateway's login grants it before any
    hand-over, and a crossing request starts no hand-over without it). No game code changes for them.
  - THE BUILD'S PREDICTIONS:
    - The matrix: the eight G-LOG-OUT-OUTAGE tests PASS: nothing is left within the bound (24 or 40 ticks), and nothing
      600 ticks later. (a) and (c) end at the hand-over's first deadline after the log-out, (d) at its abort deadline,
      and (b) by the new rule or by the older path, whichever comes first. The rest of the matrix as before (M4 (f)
      FAILS, as registered).
    - G-NONE-HEAD: the six cases PASS on both shard kinds, (d2) with its corrected requirement.
    - G-SESSION-ENDED: the three saga gates (each state; no session; the states that ask are the states that change) and
      the six vd-node gates (a to f) PASS, and the saga's property tests PASS.
    - The older gates: vd-sim's, vd-node's (with the seven fixtures above) and the scenario files PASS as before.
      Another vd-node test that waits past a deadline in a state that asks, with no head of its session, is a FAILED
      prediction.
    - THE CONTROLS, each predicted to FAIL a gate. (1) THE EVENT OFF (`session_event` returns its event): the matrix's
      (a), (c) and (d) FAIL, and (b) PASSES by the older path; G-SESSION-ENDED b to e FAIL. (2) THE REVOKE OFF
      (`end_session` sends the heads as the record stands and does not revoke): the matrix's (a) and (c) FAIL (the
      record stays, so the head names it, and no copy goes), and (b) and (d) PASS (the body's own revoke ends them once
      no lock holds the record); G-SESSION-ENDED b to e FAIL. (3) THE SHARD'S RULE OFF (the departing copy alone, as
      before): G-NONE-HEAD (a), (b), (c) and (d2) FAIL; the matrix's (a) and (c) FAIL (the re-homed body and the
      retained copy stay), and (b) and (d) PASS (their copies depart).
- THE BUILD AND ITS RUN (2026-12-18; the track's decisions under PH30; NOT A RULING;
  COMMITTED AND PUSHED on PH57's word). No new field, no new arm and no new row in a store, so no SL6 question.
  - THE BUILD. vd-sim: `AbortReason::SessionEnded`, `SagaEvent::SessionEnded`,
    `SagaAction::EndSession { fence, target }` and `saga::ends_with_session` (the states that ask); the arms before the
    commit and after it, as corrected above; the shard's rule in `stub/realm_head.rs` (a head with no record removes
    each granted copy and each adopting slot of the thing; `SessionDetached` only for a copy that has a client; one
    `EntityRemoved` only where a removed copy was granted). vd-node: `deadlines::session_event` (one read of the
    session's head at each deadline of a hand-over that names a session, in a state that asks), `execute::end_session`
    (the revoke at the action's fence, then the head once to each distinct shard among the source, the destination and
    the target, by the existing `push_head`; a refused revoke sends nothing) and the count `sessions_ended`.
  - THE RUN, after the build. G-LOG-OUT-OUTAGE: the eight tests PASS. (a), both rigs: at the log-out the hand-over waits
    in Promoting at fence 2, and nothing is left 6 ticks after the log-out (the bound 24). (b), both rigs: at the
    log-out the re-homed promote waits at fence 3 with the home shard as its target, and nothing is left after 6 ticks
    (which of the two paths ended it is NOT read). (c), both rigs: at the log-out the hand-over waits in Demoting at
    fence 2, and nothing is left after 13 ticks. (d), both rigs: at the log-out the hand-over waits in Preparing with
    the record locked at fence 1, and nothing is left after 25 ticks (the bound 40). In each cell nothing is left 600
    ticks later, and at most one live shard simulated the player at one tick. G-NONE-HEAD: the six cases PASS on both
    shard kinds. G-SESSION-ENDED: the three saga gates, the six vd-node gates and the saga's property tests PASS. vd-sim
    908 PASS (899 and 9 new), vd-node 252 PASS (246 and 6 new), the matrix 52 PASS and M4 (f) FAILED as registered,
    vd-harness 101 PASS, and the 13 scenario files of F6-1's run PASS (`arrival_race_e2e` 6 after its fixture, below).
    Clippy is clean on vd-sim and vd-node and on the two changed test files, and the format holds.
  - TWO PREDICTIONS FAILED AS WRITTEN, each a fixture that starts a player's hand-over with no head of its session. (1)
    vd-node's `orchestrator_rehydrates_an_in_flight_durable_saga_across_a_kill_9` (not one of the seven named above):
    the first deadline after the rebuild took `SessionEnded`, so the rebuilt orchestrator ended the hand-over in place
    of its re-drive. (2) Three tests of `arrival_race_e2e` (`a_stalled_promote_shields_the_dest_realm_from_the_reap`,
    `the_mutation_control_the_reap_reappears_when_the_shield_cannot_cover_the_window` and
    `the_shield_is_a_leak_bound_not_a_licence_to_pin_a_realm_forever`): their hand-over names session 55, which had no
    head. Each fixture now grants the session's head, as the gateway's login does before any hand-over in the cluster,
    and then each test PASSES. No game code changes for them. A new test that holds a player's hand-over past a deadline
    in a state that asks must state the session's head too.
  - THE CONTROLS (RUN), each a change of the work tree that is undone after its run (each file compared before and
    after). (1) THE EVENT OFF: the matrix's (a), (c) and (d) FAILED on both rigs (at the bound a copy stays at the home
    shard, the record stands and the hand-over is open), and (b) PASSED on both by the older path; G-SESSION-ENDED b to
    e FAILED, and a and f PASS. (2) THE REVOKE OFF: the matrix's (a) and (c) FAILED on both rigs (the hand-over is done,
    but the record stands at fence 2 and the home shard keeps its copy), and (b) and (d) PASSED on both; G-SESSION-ENDED
    b to e FAILED. (3) THE SHARD'S RULE OFF: G-NONE-HEAD (a), (b), (c) and (d2) FAILED, and (d1) and (e) PASS; the
    matrix's (a) and (c) FAILED on both rigs (the hand-over is done and the record is gone, but the home shard keeps its
    copy), and (b) and (d) PASSED on both. Each control FAILED as predicted.
  - WHAT A CRASH LOSES AND THE COST (PH35, PH48). A shard's crash loses nothing more than before. A gateway's crash: its
    sessions' leases lapse, the reaper revokes their heads, and each hand-over of such a session ends by this rule, so
    its player is removed, as at a log-out (B145's interim; at P7 the same point saves the player's records first). An
    orchestrator's crash: the hand-over's state is in its snapshot, so a rebuilt orchestrator reads the session's head
    at the next deadline, and the rule acts; a crash after the revoke's commit and before its heads loses the heads, and
    a copy then stays with no client ((sssss)). The cost: one read of the directory at each deadline of a hand-over that
    names a session, in a state that asks (a deadline comes once in each period of a re-drive or of an abort, never at
    each tick of a thing); at the end one revoke and at most three heads, once; at a shard one pass over its copies at
    each head with no record, as before F6-2. Nothing a tick.
  - THE LIMITS, registered (D-PHYS-1 (qqqqq) to (vvvvv), each NOT CURED). (qqqqq) A GATEWAY THAT IS CUT OFF PAST ITS
    LEASES (read in the code, NOT RUN): the reaper revokes the heads of its sessions, and each hand-over of such a
    session ends by this rule and removes its player; when the links come back, no path resumes the session (D-37, P3).
    (rrrrr) A PLAYER OUTSIDE A HAND-OVER WHOSE GATEWAY DIES (older; read in the code, NOT RUN): its session's head goes,
    but no hand-over is open, so no rule of vd-sim or vd-node ends its copy; the body stays in its realm with no client.
    (sssss) THE HEADS OF THE END IN ONE CRASH WINDOW (read in the code, NOT RUN): an orchestrator that dies after the
    revoke's commit and before the heads go loses the heads, and its hand-over is gone; a granted copy then stays with
    no client (an adopting slot asks for its head again, and the answer removes it); the net is the head in answer to a
    refused renewal (D-3), NOT BUILT. (ttttt) THE STANDING RE-HOME'S PLACEHOLDER SESSION (read in the code, NOT RUN):
    the reaper's standing re-home (`rehome_ctx`) names the session `SessionId(entity)`, which never has a head; today
    its saga parks in ReHoming, which does not ask; when D-37's Slice 4 lets it leave ReHoming, the rule would end it
    and remove the re-homed thing, so Slice 4 must give it the real session or none. (uuuuu) THE OLDER PATH OF (b) (RUN
    by control (1)): the scan reads the owner of a subject with no record as the hand-over's first destination
    (`map_or(ctx.dest, ..)`), so a re-homed hand-over whose record went fires its re-home again and ends only by a lost
    commit; F6-2's rule acts first where the session ended. (vvvvv) A COPY THAT WAITS FOR THE DIRECTORY ASKS AT EACH
    TICK (older; read in the code, NOT RUN as a cost): `request_pending_grants` passes over the shard's copies at each
    tick and sends one message for each copy that waits for its grant, its head or its revoke, also while the
    orchestrator's link is cut.
  - OWED: HR5's coverage of F6-2 and the cluster gates (B74). NEXT: the owner's word on F6-2's commit; then F6-3 (item
    6), its red run first.
- ★ PH57 (2026-12-18, "Commit, push, proceed with the fixes. Please make it robust once and for all. We need to go to
  the physics, i do understand that it's all are prerequisits"): item 5 (F6-2, with this record) is COMMITTED in one
  commit and PUSHED with F6-1 (`c3a640a6`). The fixes proceed, robust once and for all: their list, their order and the
  closing gate come first (§3.87), then F6-3 (item 6).

**6. F6-3: the flush asks the scan's own question again.**
- THE RULE AT THE SOURCE: at the flush, the source asks the band rule about the same point that its scan asked about:
  the place of a dot and of a loose thing, and the place of a driven child led over the request's life (the early start;
  today a hull skips the check). When its own region still holds that point (the member side), the departure is not true
  any more: the source answers at once with the existing `TransferAck::Rejected` at the flush's step
  (`SpatialPrecondition`), and it keeps no flush to try again.
- A refused ENTRY keeps its retry, as today: a walking pilot that boards a moving hull can stand outside the hull's band
  for a tick or two (D-TERRAIN-5 item 15).
- THE RULE AT THE ORCHESTRATOR: a `Rejected` at the flush's step from the hand-over's source is the event `Cancel`
  (before the commit only: the freeze aborts with its thaw, and an exterior's walk aborts as at its deadline). A
  `Rejected` from another shard, or at another step, changes nothing, as today.
- EXAMPLE: a player flies out of System 7 and turns back in the tick after its shard asked for the hand-over. At the
  flush it is inside again. The source answers at once, and the hand-over aborts. Before: the player's stick was cut for
  32 ticks. A pilot turns a hull back in the same way: before, the hull went into the galaxy and came back (two
  crossings); after, it never leaves System 7.
- THE GATES AND THE PREDICTIONS:
  - The quick turn of a player: its hand-over ends within 3 ticks of the flush, and its stick answers within 6 ticks of
    the turn (before: 32 and 28 ticks, RUN).
  - The quick turn of a hull: no crossing, and the hull stays at one fence (before: two crossings, RUN).
  - G-FLUSH-REFUSED (vd-sim, two shard kinds): a refused exit answers at once and keeps nothing; a refused entry keeps
    its retry; the boarding's test (D-TERRAIN-5 item 15) passes.
  - G-FLUSH-REJECT (vd-node): a `Rejected` from the source at the flush's step aborts the hand-over; from another sender
    it changes nothing.
  - The controls: the answer off, the led point off (the old skip), the orchestrator's rule off.
- THE COST: one band question at each flush (the flush of a dot asks it today), and one message for each refusal.
- ★ CORRECTED BEFORE THE BUILD (2026-12-18; the track's decisions under PH30, PH55 and PH57; NOT A RULING). A read of
  the code and of the early start's law changed four parts of this item before any code and before any run:
  1. ONE ANSWER FOR EVERY REFUSAL. A refused ENTRY also answers at once, and nothing is kept. The kept flush and its
     retry (D-TERRAIN-5 item 15, 2026-09-12) go, with their three counters. The reason: the retry was for a pilot whom
     the scan found inside a hull and whom the flush found outside. Its own record measured that case as the test's
     500 m/s stick, which passed through the hull, and at the foot speed ten boardings kept no flush. A refused entry is
     a pass-through, or a turn back of more than the band (2 m). No retry makes it true while the freeze holds the
     stick, so the retry only kept the stick dead until the freeze's deadline (24 ticks). A loose thing answers each
     refusal at once since E-1, so this is one rule for every thing that crosses. Example: a player boosts at 500 m/s
     through a hull's realm of 40 m in one tick. Before, the flush was kept, and the stick was dead for about 28 ticks.
     After, the hand-over aborts within about 3 ticks of the flush.
  2. A HULL ASKS ITS LED POINT ON BOTH SIDES, as its scan does: on the way up, whether its own realm still holds the
     led point; on the way down, whether the destination holds it.
  3. THE HULL'S QUICK TURN STILL CROSSES TWICE, by the early start's law. The led point is the place plus the velocity
     over the request's life (57 ticks, 2.85 s). A turn moves it inward only when the push times the life
     (2 m/s² × 2.85 s = 5.7 m/s) is more than the speed. The test's hull asks at about 7 m/s, 20 m before the edge. So
     its led point goes on outward for about 13 ticks after the turn, and it is back inside only after about 26 ticks.
     At the flush (2 to 4 ticks after the request) the departure is still true. The prediction "no crossing" is
     CORRECTED to "two crossings, as before". The hull's refusal is shown by a hull whose request comes late (part 4).
     The two crossings are registered: two hand-overs where the hull never leaves its star system. A lead by the
     present push too (½·a·L²) would cure them, but it changes the moment at which every hull's crossing starts, so it
     is not a part of F6-3.
  4. A NEW CELL, G-LATE-REQUEST: the second half of (yyyy), NOT RUN until now. The link from the thing's shard to the
     orchestrator is held. The thing flies out, its request waits on the link, and the thing turns back. Its shard takes
     the request back (G-TRUE-REQUEST). Then the link is released, and the request comes late. One cell for a player and
     one for a hull, by the same function.
- THE PREDICTIONS (written before the run; the red run is on today's code with the gates only):
  - The player's quick turn (the cell exists): the hand-over is open for 12 ticks or fewer (before: 32, RUN), and the
    stick that the player lets go at the freeze stops the player within 8 ticks (before: 28, RUN). ★ CORRECTED from 6
    ticks of the turn: the freeze's own round trip is 3 ticks, the stick then reaches the shard in 1 tick, and the suit
    stops the player within 3 ticks more (G-REHOME-STICK). On today's code: FAILED (32 and 28).
  - The hull's quick turn (the cell exists): two crossings, as before. On today's code and after: PASS.
  - G-LATE-REQUEST, a player: the late request's hand-over is open for 12 ticks or fewer, and the head stays at System
    7's shard. On today's code: FAILED (open for about 32 ticks, until the freeze's deadline; the head stays).
  - G-LATE-REQUEST, a hull: no new head, and the late walk is open for 4 ticks or fewer. On today's code: FAILED (the
    late flush ships, because a hull asks nothing; the walk commits; the hull goes to the galaxy and comes back).
  - G-FLUSH-NOT-TRUE (vd-sim, on two shard kinds): (a) an occupant's refused exit and (b) its refused entry answer
    `Rejected` at the flush's step in the same tick and keep nothing; (c) a hull's flush up whose led point is back
    inside and (d) a hull's flush down whose led point is short of the destination answer the same, and the hull's
    drive is not held; (e) a hull's flush whose led point leaves ships, as before; (f) a fault (a thing that this
    shard does not hold) sends nothing, as before. On today's code: (a) to (d) FAILED, (e) and (f) PASS.
  - G-FLUSH-REJECT (vd-node): (a) the source's `Rejected` at the flush's step, while the hand-over waits for its
    flush, aborts it (an occupant's with the thaw, an exterior's at once), and the source gets the abort; (b) the same
    from another shard, (c) at another step, and (d) after the flush landed change nothing. On today's code: (a)
    FAILED, (b) to (d) PASS.
  - ★ ADDED BEFORE THE RUN, when the gates were written (the track's decisions under PH30): (1) G-FLUSH-NOT-TRUE's (c)
    and (d) put the hull's own place on the crossing's side and its led point on the other side (a hull 100 m past
    its realm's edge that flies back in at 3 000 m/s; a hull in the planet that flies out of it), and (e) puts the hull
    inside its edge with its led point out; so a rule that asked the hull's place would ship (c) and (d) and refuse
    (e). (f) runs for a player and for a hull. (2) G-FLUSH-REJECT's (d) is read strictly: the flush landed, and the
    hand-over still waits in `Freezing` for the gateway's freeze; a refusal now is a late or doubled answer, because
    the source holds the thing for a flush that it shipped, so the orchestrator cancels only while no flush landed.
    (3) A NEW CASE (e): a refusal for a hand-over that is not live (a late copy) changes nothing. (4) THE TWO NEW
    COUNTERS of the orchestrator (`flush_refusals`, `flush_refusals_foreign`), added with no logic before the run:
    the gate reads them, so on today's code (b), (d) and (e) leave each hand-over unchanged (PASS) and their counter
    clause FAILS (it reads 0 where the build counts 1); (c) PASSES whole (another step's refusal is not counted).
  - THE OLDER TESTS CORRECTED, named before the run: in vd-sim's crossing tests, the two tests of the kept flush
    (replaced by G-FLUSH-NOT-TRUE, because the kept table goes) and the arm (4) of the flush's test (a refusal now
    answers `Rejected`); in the containment tests, the hull's flush down (the request's life is set, so the led point
    reaches the child, as the scan's early start decided it). PREDICTED: the other vd-sim tests that flush a hull while
    it stands inside its own realm with no lead FAIL AS WRITTEN after the build. Each is corrected by a departure that
    is true (the hull past its edge, or a lead that takes it there), never by a weaker rule.
  - THE CONTROLS: C1 the answer off (a refusal sends nothing), C2 the led point off (a hull's flush asks nothing, as
    before), C3 the orchestrator's rule off (a `Rejected` changes nothing). Each control fails one gate or more.
- WHAT A CRASH LOSES: nothing new. The answer is one message. If it is lost, the freeze's deadline aborts the hand-over,
  as before. THE COST: one band question at each flush (a hull's flush asks it once on its led point), and one message
  for each refusal. The kept table's retry at each tick goes.
- ★ THE RED RUN (RUN on `8cca8d20` with the gates only, 2026-12-18): each result as predicted.
  - G-FLUSH-NOT-TRUE on two shard kinds (G-IDENTICAL held): (a) and (b) sent nothing at the flush and shipped the kept
    flush in the next tick, and (c) and (d) shipped the hull's place and held its drive: FAILED. (e) shipped, and (f)
    sent nothing for a player and for a hull: PASS.
  - G-FLUSH-REJECT: (a) the hand-over stayed in `Freezing`, and (a2) the walk stayed live: FAILED. (b) to (e) left each
    hand-over unchanged, and the counter clause of (b), (d) and (e) read 0 where the build counts 1: FAILED as
    predicted. (c) PASSED whole.
  - The matrix: the player's quick turn (asked 223 ticks after the start, at 2.0 m/s outward) held a hand-over open for
    32 ticks, and the stick that the player let go at its tick 6 stopped it 28 ticks later: FAILED. The hull's quick
    turn (asked after 64 ticks, at 7.0 m/s outward) crossed twice (fences 2 and 3), 12 ticks open in all: PASS.
    G-LATE-REQUEST: a player's late request held a hand-over open for 32 ticks (FAILED at (b)); a hull's late flush
    shipped, and the hull went to the galaxy and came back, 11 ticks open (FAILED at (b) and (c)).
- ★ THE BUILD (2026-12-18; the track's decisions under PH30, PH55 and PH57; NOT A RULING;
  COMMITTED AND PUSHED on PH58's word). No new field, arm or message (`TransferAck::Rejected` and `FLUSH_SOURCE_STEP`
  exist), and no new row in a store, so no SL6 question:
  1. AT THE SOURCE (`stub::saga_arms::answer_not_true`): a flush whose crossing is not true any more is answered at
     once, `Rejected` at the flush's step with `SpatialPrecondition`, and nothing is kept. The source tells a refusal
     from a fault by whether a stale count moved. A fault (no place for the destination, a missing book) sends nothing,
     and the saga's deadline aborts the hand-over, as before. The kept flushes of D-TERRAIN-5 item 15, their retry at
     each tick (`retry_pending_flushes`) and their three counters are gone. `PendingFlushes` holds this tick's due
     flushes only. A new counter: `flush_not_true_answered`.
  2. A HULL'S FLUSH ASKS ITS LED POINT (`exterior::flush_exterior`, with `containment::led_pose`): its place led by its
     own velocity over the request's life, the point that its scan asked about, on both sides (up: does its own realm
     still hold the point; down: does the destination hold it). Where the point answers, the hull's own place ships, as
     before. Where it does not, the answer goes at once, and the hull's drive is not held.
  3. AT THE ORCHESTRATOR (`saga_runtime::systems::flush_refusal_cancels`): a `Rejected` at `FLUSH_SOURCE_STEP` is the
     saga's `Cancel` only when the saga is live, the sender is its source, and the saga still waits for its flush
     (`Freezing` with no flush landed). The saga's own arm aborts it: an occupant's hand-over with the thaw, an
     exterior's walk at once, and the source gets the abort. Each other such refusal changes nothing. The counters
     `flush_refusals` and `flush_refusals_foreign` count both kinds.
- ★ THE RESULTS (RUN, 2026-12-18):
  - G-FLUSH-NOT-TRUE (a) to (f) PASS on two shard kinds (G-IDENTICAL); G-FLUSH-REJECT (a), (a2) and (b) to (e) PASS.
  - The matrix: the player's quick turn holds a hand-over open for 8 ticks (the bound 12), and the stick that the player
    lets go at its tick 6 stops it 4 ticks later (the bound 8): PASS. The hull's quick turn crosses twice, as predicted:
    PASS. G-LATE-REQUEST: a player's late request, open for 8 ticks (the bound 12), the head at System 7's shard: PASS.
    A hull's late request, open for 2 ticks (the bound 4), no new head: PASS.
  - vd-sim 907 PASS, vd-node 255 PASS, the matrix 54 PASS and M4 (f) as registered. Clippy is clean on vd-sim, vd-node
    and the matrix, and the format is clean on each changed file.
  - THE OLDER TESTS, as named before the run: the two tests of the kept flush are gone (G-FLUSH-NOT-TRUE replaces them);
    the arm (4) of the flush's test expects the answer; the hull's flush down FAILED as named and passes with the
    shipped request's life (57 ticks: its led point 570 m on, inside the planet's shell). The class "a hull flushed
    while it stands inside its own realm with no lead" held one test, G-LATE-FLUSH (a). It FAILED as predicted and is
    corrected by a departure that is true (the hull past its edge, with its own crossing in flight), so its late flush
    ships and its counter clause stands.
  - ★ FAILED AS WRITTEN: G-FLUSH-REJECT (a2)'s clause "the source gets the abort after one settle". The abort's reply
    waits for its re-send's cadence (8 ticks) from the orchestrator's tick 0, and the rig ended the walk earlier than
    that. MEASURED: the reply came 3 settles later. Corrected: the reply is recorded at once, and it comes within 8
    settles. A real orchestrator's clock is past 8 at any crossing. No game code changed for it.
- ★ THE CONTROLS (RUN; each restored after its run): C1, the answer off: G-FLUSH-NOT-TRUE FAILED ((a) to (d) sent
  nothing), the player's quick turn FAILED (32 and 28 ticks), and both cells of G-LATE-REQUEST FAILED (open for 32
  ticks, and the hull's for 24). C2, the led point off: G-FLUSH-NOT-TRUE FAILED ((c) shipped), and the hull's cell of
  G-LATE-REQUEST FAILED (two crossings). C3, the orchestrator's rule off: G-FLUSH-REJECT (a) and (a2) FAILED, the
  player's quick turn FAILED, and both cells of G-LATE-REQUEST FAILED. Each as predicted.
- WHAT A CRASH LOSES, AS BUILT: nothing new, as designed. THE COST, AS BUILT: a hull's flush converts twice (its led
  point, then its place), once a crossing; one message for each refusal; nothing a tick, and the retry at each tick is
  gone.
- REGISTERED, D-PHYS-1 (wwwww): A GENTLE TURN STILL CROSSES TWICE (RUN). A hull's led point leads by its velocity only,
  so a hull that turns back gently after its request still crosses into the galaxy and back (item 3 above: two
  hand-overs, 12 ticks open in all, where the hull never leaves its star system). A late request of such a hull is taken
  back only at its second expiry (114 ticks after it was asked, RUN). A lead by the present push too (½·a·L²) would cure
  both, but it changes the moment at which every hull's crossing starts: a design of its own, with the early start's law
  (M-D). Class 5.
- ⬜ NOT RUN: HR5's coverage of F6-3, and the cluster gates (B74).
- NEXT (the track's, §3.87's order): S0, the sweep's tool, and its first run on the code after F6-3.
- ★ PH58 ("Please commit and push. What;s next?"): item 6 (F6-3, with this record) and §3.87 are COMMITTED in one commit
  and PUSHED, forward from `8cca8d20` with no rebase. PH57's proceed stands, so S0 starts (§3.87 section 5).

**7. F6-4: the wait for the picture asks about its own session** ((vvvv); designed at its turn, after the gateway is
read again). The proposal: the gateway answers `DeliveredToObservers` for a hand-over when the crossing session's own
subscription to the destination's shard got a frame after the commit, and it keeps an index of the sessions with a
hand-over in flight, so no tick passes over all sessions. The prediction to measure: under 50 µs a tick for 100
hand-overs among 10 000 sessions. The question to settle at its turn: what the other watchers of the destination need,
because today's rule also waits for their frames (1d.5a).

**8. F6-5: (ssss), (tttt) and (wwww).** Each one gets its red run first, and its design follows the run under the same
condition. (ssss): the read also checks whether the release of the older hand-over can close a subscription that a newer
hand-over back to the same shard uses.

**9. The wire and the stores.** No new field, no new arm, no new minor, and no new row in a store. The `Demote`, the
head and the `Rejected` exist. So there is no SL6 question.

**10. The runs.** Targeted only (B74): the cells of the matrix that each part names, the unit gates of vd-node and
vd-sim, and each control. HR5's coverage and the cluster gates stay owed.

### 3.87 PH57: the crossing closed once and for all: the list, the classes, the order and the closing gate (2026-12-18; ruling PH57; the track's decisions under PH30, PH35 and PH55; NOT A RULING)

NOT A RULING. COMMITTED AND PUSHED on PH58's word. The owner said: *"Commit, push, proceed with the fixes. Please make
it robust once and for all. We need to go to the physics, i do understand that it's all are prerequisits"* (PH57). PH57
item 3 records the track's reading of this word (NOT RULED). This section is the design of that reading: the list of the
open ends of the crossing, the class of each item, the order of the cures, and the gate that closes the crossing. It is
written before any code. Each fact comes from the register or from the code, and it is NOT RUN, unless it says RUN.

**1. The scope of the list.**
- The list holds each open item of the crossing machinery: the hand-over (durable and loose), the re-home, the
  directory's leases and heads as the crossing uses them, and the gateway's route of a stick and a picture through a
  crossing.
- The sources: D-PHYS-1 (each item since S1.9, and F6-3 to F6-5), D-3, D-23, D-31, D-34, D-36 and D-37.
- OUTSIDE THE LIST: the physics items ((iiiii) to (kkkkk), (nn), (oo), (pp), (rr), (s), (tt), (vv)), which belong to
  steps 2 and 3; the items of the things at rest ((fffff) to (hhhhh)); the realm lifecycle's own items ((nnnn),
  (ccccc)); the terrain track's item (lllll).
- A CURED ITEM IS NOT ON THE LIST. This design read these cures again and lists them no more: (aa), (bbbb), (gg)
  (by 2f; its rest is (oooo)), (kkk), (lll), (mmm), (qqq) to (www) (slice 2's parts 2b to 2e), (yyy) 11.1, (zzz),
  (kkkk), (pppp), (qq), (rrrr) and (uuuu).

**2. The classes.** Each item is classed by what it can do to a player. One item can be in two classes, and the
worse class orders it.
- CLASS 1, LOSE: a thing is gone. No live shard holds it, and no hand-over holds its bytes.
- CLASS 2, DOUBLE: two live shards simulate one thing in one tick, or a player sees two of one thing.
- CLASS 3, STRAND: a hand-over that nothing ends, a stick that nothing gives back, or a thing that nothing moves or
  ends.
- CLASS 4, COST: a pass at each tick whose cost grows with the count of things, sessions or children (SL9), or a kept
  set that only a later event of its thing ends.
- CLASS 5, SEAM OR REACH: a bounded step in the picture or in the motion, a count of an instrument, or a case that no
  test runs yet.
- Example: (rrrrr) is in class 3. A player's body stays in its realm with nobody at its stick, and nothing ends it.

**3. The list.** "In reach" means that the track can cure the item now, with no later phase and no word of the
owner. Each cure names its part (section 7).

| Item | What it can do to a player (example) | Class | Today | Its cure, or why it waits |
|---|---|---|---|---|
| (ff) | A pilot flies a hull into a realm that a co-hosting shard holds. The shard refuses the hull after the commit, and the source released it at the demote: the hull is gone. | 1 | read in the code | in reach: F7-1 |
| (oooo) | 1 000 crates fly into the galaxy, and the galaxy's shard dies in their first round trip. System 7 removes the crates that it still holds. | 1 | RUN (2f) | the owner's word on D-7d's LOCKED choice 1 (Q1) |
| (eeeee) | A player drops 10 000 crates on the home planet. The planet boots on another machine with no crates. | 1 | read in the code | P7: a store that every machine reaches (PH53's answer) |
| (cc), D-37's cell 3 | A player stands in System 7 when its shard's machine dies. Nothing holds the player's bytes. | 1 | read in the code | P7's saved record (PH35 item 2: the owner's later topic) |
| (r), (yyy) 11.5, D-31 | A shard of an older build refuses a player's records after the commit, and the player is stranded. | 1, 3 | read in the code | only in a cluster of mixed builds: D-31's floor at PREPARE, an SL6 question (Q4) |
| (ll) | System 7 is cut off from the orchestrator past its lease while its hull flies out. The re-home lands the hull in the galaxy, and System 7 still simulates it until the links come back. | 2 | read in the code | in reach: F7-2 (F1c) |
| (jj), (hhhh), (mm) | The galaxy adopts a hull at fence 9 and dies. System 7 restarts on another machine and gets the hull's key again at fence 1. The galaxy comes back and keeps a copy. | 2 | RUN (G-STALE-HULL row 6) | in reach: F7-3 |
| (ooooo) | The orchestrator dies between a late promote and its order to demote. The galaxy keeps a second player. | 2 | read in the code | in reach: F7-4 |
| (ww) | A player walks from realm A to B, to C and back to B. A keeps a copy of the player at its seam, and A's players see it. | 2 | read in the code | in reach: F7-5, after its red run |
| (dddd), (eeee) | A late copy of a hull's placing step and a late copy of its head come together. A realm that the hull left places it again. | 2, 3 | RUN in a unit rig | S0 reads whether the transport's contract allows the pattern; class 2 only if it does |
| (cccc) | A crate's late request and a late copy of its batch come after two restarts. The galaxy holds a second crate. | 2 | read in the code | the owner's word: SL6 on the release's proof (Q3) |
| (yyyy) | A player turns back in the tick after its shard asked for the hand-over. Its stick is dead for 28 ticks. A hull flies into the galaxy and back. | 3 | RUN | ✅ CURED BY F6-3 (§3.86 item 6, RUN; committed and pushed on PH58's word) |
| (ssss), D-36 | A player's next hand-over starts before the end of the one before it. The older one waits for ever. | 3 | read in the code | in reach: F6-5 |
| (tttt), (ffff), D-36 | The galaxy's shard restarts under its own number during a player's hand-over. The player's stick never answers again. | 3 | read in the code | in reach: F6-5 |
| (wwww) | The orchestrator dies 2 ticks after a re-home. The stick stays dead until the player's next crossing. | 3 | read in the code | in reach: F6-5 |
| D-34 (A1) | A player logs out after a crossing. The detach goes to the old shard, and the new shard keeps the session's entry until its lease check. | 4 | read before F4 | in reach: F6-5 reads it again (F4 moved the route) |
| (vvvv) | 1 000 players stand in the galaxy. One player with no new frame holds a newcomer's hand-over back, and each tick passes over all sessions. | 3, 4 | read in the code | in reach: F6-4 |
| (rrrrr) | 100 players stand on the home planet when their gateway's machine dies. Their bodies stay there for ever. | 3 | read in the code | in reach: F7-6 |
| (sssss) | The orchestrator dies in the tick in which it ends a logged-out player's hand-over. System 7 keeps the body. | 3 | read in the code | in reach: F7-6 (D-3's net) |
| (dd), (uuuuu) | A player walks into its planet, and the planet's shard dies after the commit. The hand-over waits for the planet's next shard, and nothing resumes it there. | 3 | read in the code | in reach: F7-7 |
| (kk) | A static node dies for good. Its hulls' keys stay, so no shard can hold those hulls again, and each hull costs a row read at each tick. | 3, 4 | read in the code | in reach: F7-8, after F7-3 |
| (z) | A re-home's target refuses the thing, and the saga sends it again without end. | 3 | read in the code | a refusal comes only from a defect or a mixed build: with D-31 (Q4) |
| (qqqqq) | The gateway is cut off past its leases while a player flies into the galaxy. The player is removed as at a log-out. | 3 | read in the code | P3: a session that resumes after an outage (D-37) |
| (vvvvv) | 500 players log in at the start of a 2 s cut. The planet's shard sends 50 000 held messages and passes over all its copies at each tick. | 4 | read in the code | in reach: F7-9 |
| (qqqq) | A shard with 10 000 players searches all of them at each step of a hand-over. | 4 | RUN (1.0 to 1.3 µs at 1 000) | in reach: F7-9 |
| (mmmmm) | 100 players come back from a galaxy whose links were cut. The galaxy keeps 100 fenced copies. | 4 | read in the code | in reach: F7-9 |
| (xxxx) | A hull crosses three times. Its realm keeps a second lifecycle row and never shuts down. | 4 | RUN | the owner's word on the ruling of 2026-08-15 item 11 (Q2) |

CLASS 5, registered, with no build in this design:
- Bounded steps: (b) over the gap, (e), (f), (g), (k), (y), (ee), (hh), (gggg), (jjjj), (xxx), (yyy) 11.2 to 11.4,
  (nnnnn), (ccc), (ddd), (eee), (fff), (zz) and ★ (wwwww) (F6-3's build: a gentle turn crosses twice). Example: (y), a
  player resumes 16.2 m behind its flushed place after a shard's death at a cruise.
- The reach of a test: (p), (u), (yy), (uu), (iiii), (ddddd), and (aaaaa) and (ppppp), which join S0.
- A check of the harness: (aaaa), settled in S0. An instrument: (bbbbb).
- Conditions on a later step: (aaa), M4 (f) (the seat, S1.7); (ttttt) (D-37's Slice 4); (zzzz) and D-34 (A2) (P3
  and P7); D-23's keyed map (the SIGNALS slice); D-35 (P8).

**4. The order** (the track's decisions under PH30).
1. F6-3, the quick turn (§3.86 item 6). Its design and its gates exist, and PH57's record names it next. ★ BUILT AND RUN
   (2026-12-18; committed and pushed on PH58's word): every gate PASS, and each control FAILED as predicted. A gentle
   turn still crosses twice: (wwwww), class 5.
2. S0, THE SWEEP'S TOOL, and its first run (section 5). Its red seeds give the later parts their red runs, or they
   find new items.
3. Class 1 in reach: F7-1.
4. Class 2 in reach: F7-2, F7-3, F7-4 and F7-5, and (dddd) and (eeee) if S0 puts them in class 2.
5. Class 3 in reach: F6-5, F7-6, F7-7, F7-8 and F6-4.
6. Class 4 in reach: F7-9.
7. THE CLOSE (section 6), then the owner's questions together, then the physics.
- EACH PART: its red run first (a pinned seed of the sweep, or a cell), its build, its controls and its records. At
  its end it switches on its class of faults in the sweep. Each part states what a crash of each machine loses and its
  cost for each thing at each tick (PH35). No part names a kind of thing, a kind of realm or a body (PH55). A part that
  needs a new field, a new arm or a new row in a store asks SL6 first, and it waits for the answer.
- WHY THIS ORDER: a loss is the worst outcome for a player, then a double, then a strand, then a cost. The sweep comes
  before the cures, because its red seeds find the faults that nobody has read yet. Example: a seed in which a cut and
  a log-out come together can show a strand that no item names.

**5. S0: the sweep of random faults over the real crossing path** (G-SWEEP; the closing gate's tool).
- THE RIGS: the matrix's two rigs, moved into `vd_tests` with no change, so the matrix and the sweep build the same
  topology:
  - Rig A: System 7, the galaxy and System 8 on their own shards, a hull's realm on its own node, one spare node, the
    orchestrator with its store, the gateway and two clients.
  - Rig B: a planet in System 7 on two shards, one spare node, the orchestrator with its store, the gateway and one
    client.
- THE THINGS: in each rig, a player that a client's stick moves and a crate (a loose thing) on a line that crosses the
  seams. In rig A, also a hull that its pilot (the second client) flies by the stick, as in M4. S0's build checks
  that the rig takes two clients.
- THE MOTION: the seed draws each stick as a list of moves (a direction and a length of 5 to 200 ticks) that cross
  each seam more than once. One move in four turns back 1 to 3 ticks after the thing's request (the quick turn). The
  seed also draws the crate's line and its speed.
- THE TAPE: the seed draws 0 to 6 faults, each with its start and its length, from the classes that are switched on:
  - F-a, a cut of one link in both directions: a shard and the orchestrator, two shards, the gateway and a shard, or
    the gateway and the orchestrator. It lasts 1 to 400 ticks, so some cuts outlast a lease.
  - F-b, a shard crashes and comes back under its own number with its file after 3 to 60 ticks.
  - F-c, a shard dies for good, and the spare takes its realm (as G-NEW-SHARD does).
  - F-d, the orchestrator crashes and comes back from its store.
  - F-e, a client logs out and logs in again (B145: a new player).
  - F-f, the gateway dies, and its clients log in again (switched on by F7-6, which also decides its form in the rig).
- THE TRANSPORT'S CONTRACT (★ a change of the test fabric; it closes (ppppp)): the sweep's fabric gives the contract of
  `vd_sim::io::Transport` and nothing more. One lane (a peer and a class) keeps its order through a cut and a retry,
  and two classes have no order between them: the seed draws their order, as the mesh's one stream for each lane
  allows. Today the fabric drains one queue for all classes, and it does not keep a lane's order through a cut. Each
  existing test keeps today's fabric.
- THE LAWS AT EACH TICK (HR2's laws; a crashed or dead node is excluded, as the oracle excludes it today):
  - L1, ONE HOLDER: at most one live shard simulates each thing. The one stated exception is G-FORMER-HOLDER's bound of
    2 ticks (a late promote and its order on two lanes). The bound is never widened.
  - L2, NOTHING LOST: a live shard holds each thing, or a crashed shard that comes back with its file holds it, or a
    hand-over holds its bytes. A thing that a log-out or the end of its session removes is not lost.
  - THE ACCOUNTED LOSSES (counted and reported in each seed, not red until their words come): a crate that D-7d's
    abandon removes ((oooo), Q1); and a thing whose bytes were only in the memory of a shard that crashed or died
    ((cc), D-37's cell 3: a player anywhere in that shard, or a crate in motion or before its dwell's proof; P7).
    Example: System 7's shard crashes while a player stands there. The player is an accounted loss of P7, and the
    sweep logs its client in again (B145), so the laws go on with the new player.
- THE LAWS AFTER THE TAPE (the tape's last fault ends at tick T):
  - L3, EACH HAND-OVER ENDS: every hand-over has ended at T + B_end. B_end is the sum of the armed deadlines (the
    death's confirmation, the abort budget, the re-drive budget and the ledger's window). S0 writes it before its first
    run, and nobody tunes it to pass.
  - L4, NOTHING LEFT: at T + B_end + W + 16 ticks, the census of the hand-overs is nought (`hand_over_census`), no
    shard keeps a fenced copy or a copy with no client, and no node keeps an entry of an ended session.
  - L5, THE STICK ANSWERS: at T + B_end, a change of each live client's stick moves the thing that the stick drives
    within 6 ticks.
  - A READING, NOT A LAW: the largest drawn step of each player, with the fault before it. A shard's death can bring
    (y)'s step, which is registered.
- THE SEEDS: a run draws N seeds for each rig. S0 sets N from its first timing, so that one run takes at most 30
  minutes on this machine with 3 test threads (B74: a targeted run). A red seed replays bit for bit from its seed (the
  ChaosRunner's rule). The track cuts its tape to the smallest red form (it drops each fault in turn while the same law
  still fails). Then the track pins it as a named test that stays (vd-tests never deletes a scenario), and classes it:
  an item of the list, or a new item with its letter.
- BEFORE THE FIRST RUN: (aaaa) is settled. Either the promote anchors a re-shipped copy at the shard's own realm
  fence, or the check reads the hand-over's fence. S0's build decides which, with its red run. (aaaaa): the rigs arm
  no reconciler, so a realm that stops is not in the tape (registered).
- THE FIRST RUN: on the code after F6-3, with F-a to F-e switched on (the ends of each of them are built).
- THE PREDICTIONS (written before the run):
  - P1: each red seed belongs to an item of the list, or it is a new item.
  - P2: L2 holds in every seed, apart from the accounted losses. No fault of the tape refuses a crossing after its
    commit.
  - P3: L1 fails only where a hull's parent is cut off from the orchestrator past its lease during the hull's
    hand-over ((ll)), or where the orchestrator dies inside (ooooo)'s window.
  - P4: L3 or L5 fails only by (ssss), (tttt), (ffff), (vvvv) or (wwww).
  - P5: L4 fails only by (mmmmm), by D-34 (A1), by (rrrrr)'s form (a cut of the gateway past its leases leaves the
    body of a player that was in no hand-over), or by a fenced or stale copy of an item of the list.
- THE CONTROLS (the sweep must catch a known fault): (1) F6-1's order to demote turned off: L1 fails in at least one
  seed with a cut. (2) F6-2's rule turned off: L4 fails in at least one seed with a log-out in a cut. (3) Today's
  fabric in place of the contract's fabric: a reading of what today's fabric hides, with no prediction.
- THE COST: the sweep is a test, and it adds no line to the game. Its time is N times the time of one seed (measured
  in S0).

**6. The close.**
- THE CROSSING CLOSES WHEN:
  - (a) four runs of new seeds pass, N seeds for each rig, with every class of faults switched on;
  - (b) the list holds no item of classes 1 to 4 that the track can cure with no later phase and no word of the
    owner;
  - (c) every pinned red seed passes;
  - (d) the records of each part are written.
- THEN THE OWNER'S QUESTIONS COME TOGETHER, each with the track's recommendation:
  - Q1 (oooo): may a living source keep a crate whose destination died in its first round trips? This changes D-7d's
    LOCKED choice 1. The track recommends yes.
  - Q2 (xxxx): may the realm lifecycle refuse a demand from a realm that is not the realm's parent? Today the check
    only counts it, by the ruling of 2026-08-15 item 11. The track recommends yes, so that a hull's realm can shut down
    by its own emptiness.
  - Q3 (cccc): the track looks first for a form with no new data. If none exists, it asks SL6 for the release's proof
    (what the source held), with its measured size.
  - Q4 (r), (z), (yyy) 11.5 and D-31: the version floor at PREPARE for a cluster of mixed builds (SL6). The track
    recommends to wait until mixed builds are planned, because one cluster runs one build today.
- THE ITEMS THAT WAIT FOR A LATER PHASE stay registered with their reasons: (eeeee), (cc) and D-37's cell 3 (P7);
  (qqqqq) (P3); (zzzz) and D-34 (A2) (P3 and P7); (ttttt) (D-37's Slice 4); (aaa) (the seat); D-23's keyed map (the
  SIGNALS slice); D-35 (P8).
- THE LIMITS OF THE CLOSE (stated now): the sweep runs in one process on the memory fabric, with no real socket and no
  real disk (a real run is owed in the cluster session, (ddddd)). Its faults are those of the transport's contract and
  of a machine's death. A corrupt disk, a clock past its bound, a mixed build and a hostile node are outside it. A
  count of seeds proves no absence of faults. It bounds what the classes of the tape can find.
- THEN THE PHYSICS (PH57 item 4): step 1's close (the owed runs, the cluster session and the window session, each on
  the owner's word), then step 2, the air, with (iiiii) first.

**7. The parts F7-1 to F7-9.** Each part gets its full design and its gates at its turn, after its red run. None
adds a field or an arm on the wire.
- F7-1 (ff), THE REFUSED HULL COMES BACK: (a) a shard's adopt of a hull reads "a realm that this shard holds", not
  "the shard's own realm" (the co-host's refusal); (b) a promote acknowledges a key only where the shard holds the
  thing of that key, for every key; (c) a refusal after the commit becomes a re-home to the realm that the thing came
  from: the hand-over holds the bytes, and F1's re-home lands them by the table of kinds. Example: a pilot flies a
  hull into a planet's realm that System 7's shard co-hosts. Before: the hull is gone. After: the hull lands in the
  planet's realm, and at a refusal for bad bytes it comes back to System 7. A crash loses nothing more: the
  orchestrator's store holds the bytes. The cost is nothing at a tick.
- F7-2 (ll), A REALM THAT FENCES ITSELF STOPS EACH CHILD THAT IT HOLDS BY A LEASE (F1c): at D-3's self-fence, the realm
  also stops simulating each child whose lease it holds, so that only F1b's head rule can give the child back.
  Example: System 7 is cut off past its lease while its hull flies out. At the lapse it stops the hull, the re-home
  lands the hull in the galaxy, and one shard holds it. The cost is one pass over the realm's leased children at its
  self-fence, once and not at each tick.
- F7-3 (jj), (hhhh), (mm), A REVOKE KEEPS THE KEY'S FENCE: the directory's next grant of a key with no record starts
  past the largest fence that the directory gave that key. Its form (one stored number for the directory, or a kept
  fence for each revoked key) is decided at its design with its cost and its bound. Example: in (jj), the galaxy reads
  "System 7 at fence 11" and releases its copy. No data crosses; one value goes into the orchestrator's own store.
- F7-4 (ooooo): its design reads the two windows in the code first.
- F7-5 (ww): its design reads the registration of a copy at the seam first.
- F7-6 (rrrrr), (sssss), A SESSION THAT ENDS ENDS EVERYWHERE: when the reaper revokes a session's head (its gateway
  died, or it was cut off past its leases), the orchestrator ends the session as a log-out ends it (F6-2's end). The
  gateway's own self-fence (D-3) ends the same sessions at the gateway. And D-3's net: a refused renewal of a thing's
  lease is answered with the thing's head on the existing reply (today a renewal gets no reply at all), so F6-2's rule
  removes the copy. Example: the gateway of 100 players dies, and their 100 bodies leave as at a log-out (B145's
  interim; at P7 a log-out saves the player). The cost is one head for each refused renewal, at the renewal's
  interval. The reply's arm exists, and the head already goes to the shards, so no new data crosses.
- F7-7 (dd), (uuuuu), A HAND-OVER THAT WAITS FOR A REALM'S OWNER RESUMES AT ITS NEXT OWNER: when the directory's head of
  the destination realm names a new live shard, the waiting hand-over sends its re-home there with the bytes (the pose
  in that realm's own frame). A missing record reads as "no owner". Example: a player walks into its planet, the
  planet's shard dies after the commit, the spare takes the planet, and the player lands there.
- F7-8 (kk), A DEAD NODE'S KEYS ARE REVOKED: the reaper's force-reap of a node revokes each key that it held, with
  F7-3's kept fence, so that a parent's berth row can take its hull again. Its design first reads whether a static
  node exists in a real cluster.
- F7-9 (vvvvv), (qqqq), (mmmmm), NO PASS OVER ALL AT EACH TICK: an index of the copies that wait for the directory,
  each asked again after a retry interval and not at each tick; an index by the thing in the session's book; and a
  fenced copy that never simulated leaves at the rows' life W (`stub/lives.rs`). Each is measured before and after at
  10 000 copies and 10 000 players.

**8. The wire and the stores.** No part adds a field, an arm or a minor on the wire. F7-3 adds one value to the
orchestrator's own store (no data crosses a realm). A part that finds that it needs more asks SL6 first.

**9. The runs.** Targeted only (B74): the sweep's runs, the cells and the unit gates that each part names, and each
control. HR5's coverage and the cluster gates stay owed.

## 4. What a player and the owner see change

- **S1.2.** The planet's field becomes the level field: an orbit's plane turns slowly the other way from Earth's
  (+0.47° a day at 400 km and 45°). The game's integrator stays today's until S1.4, so the orbit's energy is held
  only from S1.4. On the ground nothing visible changes (the weight at the sea changes by 0.019 % at the equator
  and 0.038 % at the poles).
- **S1.4.** A driven hull's path differs by millimetres from today's (a second-order step), and an orbit keeps its
  energy.
- **S1.5.** A hull whose berth stands in the air and that nobody drove since its realm started falls and lands
  (PH-Q3). Today it hovers (`stand.rs:199–200`). Example: a tool writes a hull's berth 200 m over the spaceport
  valley; after S1.5 the hull falls and then rests at no cost. A hull that a pilot drove already falls today: its
  driven entry stays until it leaves the realm (`exterior.rs:325`). ★ BUILT (§3.23's run): every parked child of a
  realm with ground enters the law, a station's pad too; a child within its clearance stands at once as before, then
  rests after 1 s. On the home planet the hull 200 m up lands in 6.36 s and rests 1 s later.
- **S1.6.** The walker walks at 1.4 m/s and runs at 6 m/s by its legs; it can fall off a ledge. The suit flies
  it anywhere. The dev walk at 500 m/s retires. ★ BUILT (§3.24's run): in the window `W` walks, `Shift` runs (or
  boosts the suit), `Space` fires the suit and `Ctrl` lowers it; the suit stops at the touch. At login the suit fires
  and holds the eye where its shard placed it until the eye touches its floor. The window starts at the full stick, so a
  pilot lowers the tier before pushing a hull.
  ★ CHANGED BY PH30's FIRST BUILD (§3.27–§3.28): the suit has its own switch on `X`. A player who logs in on the floor
  starts with the switch off: `Space` jumps (about 0.48 m), a walk off a ledge falls, and a landing faster than the run
  slides about 17 m from 15 m/s. With the switch on, the suit holds the player's level at once: `Space` lifts, `Ctrl`
  lowers, a released key holds still, and on the floor the legs walk. A player born in the air starts with the switch
  on. The ladder's swap moves from `X` to `\`.
- **S1.7.** The render stands and the flights use the autopilot. A render stand's picture is the same if its
  eye holds the stand's pose (§6, question 2).
- **S1.9.** A walker who jumps from a hull's ramp into the planet's realm falls on with the speed that the law
  gives. No hitch at the crossing.
  - ★ After part 1 (§3.29–§3.30): the destination steps a walker's gap and a hull's gap by its own law. A walker
    crosses with no jump in the picture. Its stick waits for the gap, so a cruising walker goes straight over the gap
    (10 µm/s at 15 m/s over 10 ticks), and its suit then steers back within its rating. A hull's own push is nought
    over the gap (registered). A faller with its suit's switch off is NOT seamless until part 2 (the records cross):
    the destination's login suit switches on in the air and holds the walker still, so the walker hovers.
  - The facing's twist (found by G-SEAM): a walker who walks with a still look near the realm's −Y point turns by itself
    (16.3°/s at a walk 10 m from that point; on the home planet the equator at 90° W). The window's view does not turn,
    so the walk turns away from it. The track recommends its cure before part 2 (§3.30, the owner's word owed).
- **PH54 (the merge of the new `perf`; COMMITTED AND PUSHED on PH55's word).** A hull that flies or falls in the home
  planet's air feels the air's drag against the wind (B403, in the track's exact step). Example: a 50 t hull of 12 m²
  that flies at 100 m/s into a 10 m/s headwind at sea level slows by about 1.46 m/s². A parked hull in a wind feels the
  wind's push and stays at rest while its grip holds it. A walker and a crate feel no air yet ((iiiii)).

---

## 5. What step 1 does not do

- No contact between two bodies: that is the engine, step 3. Before step 3 the contact is the radial floor with
  rock friction (REGISTERED: uphill costs nothing until step 3).
- No new air law: step 2. Step 1 keeps each realm's density as today.
- The upright actuator's rated torque comes from a published source at step 3 (PH-Q13). In step 1 no contact
  makes a torque on the walker, so its upright actuator holds "up" against nothing and its rating never binds
  (REGISTERED as a fact of step 1, not an exemption: the actuator and its "up" are the law's from S1.6).
- No stored row of a body (`WHY_NO_POSITION` stands; correction C1).
- No ghost collider (PH-Q16).

---

## 6. The owner's questions, each at its slice

Each question comes to the owner alone, simply, with a recommendation, when its slice needs the answer.

1. **At S1.3: the price of one `G·M`.** ★ RULED BY PH15 (2026-12-12): road (b), on the owner's condition that no
   realm or body calculates its own place (it holds: the word is what a body IS). MEASURED (§3.21): the floored gravity word moves the star system's pull of
   20 of the 23 bodies by more than §3.8's 10⁻⁴ (up to 2 %), and a hull on a moon's orbit parts from the moon. The
   three roads:
   - (a) Keep it as built. The floored word is the one number for the realm and for the star system's field. Nothing
     more moves. The price: the measured changes are accepted, and a hull on a moon's orbit parts from the moon (35 km
     each orbit at the home planet's moon; 6 % and 25 % of the orbit's radius each orbit at the moons of the two
     coarsest gas planets).
   - (b) RECOMMENDED. The star system states each child's exact `G·M` once, as one more charter word in whole m³/s²
     (an integer, 8 bytes, in the charter that it states already; SL6). The planet's realm and the star system's field
     read it, bit for bit; the moons' closed forms keep `G × mass` (the two differ by less than 10⁻¹⁴).
     - The star system's side: its field returns to `G × mass` within 10⁻¹⁴, so §3.8's bound passes by construction and
       no star-system flight test moves. A hull on a moon's orbit keeps the moon's period.
     - The realm's side, where the change goes: each body's own pull rises by the floor's part. On the home planet's
       surface 9.8180 → 9.8189 m/s². The worst case is the word-49 gas planet: its word says 49 mm/s², its physics
       pulls 49.99 mm/s² (+2.0 %). On a body with ground the worst case is a moon: +0.42 %. There the terrain's laws
       read the word and the physics reads the exact number. The bound for this side, written before any run: each
       realm's pull at its outline radius lies at or above its gravity word and under the word plus 1 mm/s² (the floor's
       own definition), on all 23 bodies.
     - Why the realm cannot compute the number itself (SL6): it holds only its told words. The gravity word gives `G·M`
       to 1 part in 9 818 on the home planet; the escape-velocity word (11 185 m/s) and the density word (5 513 kg/m³)
       give it to about 1.8 parts in 10 000, coarser. And a planet does not compute its own physical facts from the seed
       (B140).
     - What does not move, CHECKED: the word is outside the solve words (their digest folds `SolveWords` only, so no
       body solves again, B141), outside the far shares' input word, and outside the fine tiles' and the disk cache's
       keys (the artifact's digest and the fine versions). No key folds the charter's bag. The terrain keeps the gravity
       word.
     - The price: the charter's bag gains one field (a new tag or a new charter word; the wire's version moves if the
       bag's form changes), `home_body_pin`'s charters gain the word, and S1.2's gates run again on the new number with
       their written tolerances. It amends PH-Q5's "the gravity word and the stated radius" to "the `G·M` word".
   - (c) The moons' closed forms read the floored word. No new data. The price: the periods of the 14 moons change (by
     up to 1 %). A moon's charter reads its own orbit about its planet (`charter_in_forest`, B137 Q2), so its year word
     (and a locked moon's day word) changes, and each moon's world solves again (B141; CHECKED in the code, not run).
     The moon's pin moves. PH-Q5's "the closed-form orbits do not move" breaks.
2. **At S1.3, after question 1 (ruled, PH15): the step at every bound.** ★ RULED BY PH16 (2026-12-12): road (a) — a realm
   counts the pull of its children only; inside a realm only its own pull acts; an occupant crosses only through the
   parent; the step is accepted and G-SEAM is rewritten (§3.9). The star became a child in the star system's field (it
   had been the star system's own mass at its centre). MEASURED (§3.21): 5.5 % to 43 % of the body's own pull at
   every bound of the home system — the star's tide, a moon's whole pull, or the host planet's tide. The question: does
   a body's realm read the other bodies' pull (new data, SL6; one generic rule for every realm, PH1), or is the step
   registered? It comes to the owner alone, with its roads and a recommendation, after question 1. It blocks nothing
   before S1.9. (Corrected 2026-12-12: the old text said that the star system states the moons' places to the planet
   already, B137 Q2. It does not: a realm is told only its own place.)
3. **At S1.7: how the tools' eye reaches a stand.** RECOMMENDED: the realm that contains the stand creates the
   eye at the stand's pose (a spawn: a tool states the pose, which the movement ruling allows; the realm writes
   the placement, SL1), and the suit's autopilot pushes the reverse of the effective pull from the first tick.
   Then the eye stays within 1 mm of the stand for 80 s (G-HOVER's open loop gives 1.56 mm in 60 s; the autopilot
   corrects the rest through the stick). The frozen pictures keep their poses. The other road: the autopilot
   flies the eye from a start to each stand; the pose at the capture then differs by the autopilot's error, and
   every frozen picture moves.
4. **At S1.9: A0's measured size** (the body record and the suit record at a crossing), with SL6's four
   answers (the design's §12).

---

## 7. B142's owed gates — the baseline of HEAD before step 1

The owner's word: "Commit and proceed with all the required steps please" (2026-12-11). The runs record the
state of HEAD `90303d3f` (the star system's physics, D-SPIN-1 steps 4a–5, and everything before it on `perf`).
They are a record, not a gate expected green: the suites and coverage were deferred on `perf` several times
(B102, B177, B273).

Run 2026-12-11 and 2026-12-12 on this Mac, from this worktree at HEAD `90303d3f` with no source changed (the
coverage from an exported copy of the same commit). No pin was recorded again, and no red of another track was
cured. Each red below is outside step 1's code (`law.rs`, `drive.rs`, `stand.rs`, `placement.rs`, `transient.rs`).

**The suites (debug).**

| Set | Result |
|---|---|
| `vd-core`, `vd-node`, `vd-physics`, `vd-sim`, `vd-weather-shard`, `vd-wire` (their libraries and test files) | GREEN: 396, 211 + 5, 233 + 1 (9 ignored), 696 (3 ignored), 14, 109 + 7 |
| `vd-connection-plane` | 292 of 293. RED: `gateway::tests::a_peer_below_the_protocol_floor_is_closed_with_the_floor_named` — the test states the protocol floor 40, the code states 46 (a stale number in the test, `gateway/tests.rs:269`) |
| `vd-client` | 535 of 536. RED: `chunks::tests::the_sheet_stands_on_the_grounds_own_triangles_and_cuts_only_the_deep_floor` (`chunks.rs:5755`) — the water's slope variance reads 0.003 everywhere, not Cox–Munk's at 7 m/s (likely B348's sheltered-water law; the water track's) |
| `vd-terrain` | 463 passed, 5 RED, 111 UNFINISHED. The reds are the retired cap-rock bench's own tests (B202, B248: `body::tests::half_the_home_planets_bed_tops_cap…` and four more `the_bench_…` tests). The 111 waited on a shared moon solve in the debug build that did not land in 88 minutes (the 2-hour bound stopped the run) |
| the client harness and the other library crates | GREEN |
| `vd-tests` | GREEN (`arrival_race` 6, `crate_isolation` 6, `crossing_e2e` 7, `crossing_nesting` 2, `crossing_same_node` 3, `galaxy_adopt_measure` 1, `hull_crossing_e2e` 1, `p0` 3, `p1` 6, `p2` 8, `p3_crash_matrix` 6, `p3_orch_kill` 5, `p3_transient` 13, `realm_lifecycle` 12, `ship_flight` 1, `three_shard` 1 + 1, `voxel_pins` 1), except `frame_conversion_e2e`: 2 REGISTERED reds (`no_level_of_the_chain_can_place_itself…`, `the_picture_does_not_compound_staleness…`; DEFERRED's pre-existing reds), 1 passed, 2 slow tests stopped after 44 minutes (they build the whole 3.5-million-body world in debug) |
| `vd-bins`, each test file alone with a 20-minute bound | GREEN: `home_body_pin` 4, `one_law_field` 2, `own_motion_fence` 2, `one_containment_answer` 7, `boot_counter_crashloop` 1, `boot_mesh_and_replay` 1, `probe_endpoints` 4, `process_parity` 1, `rlm_proc_spawn_smoke` 1, `sigterm_drain` 1. RED: `flight_table` 2 (REGISTERED: they measure the deleted governor). No test in this build: `gpu_no_drift`, `gpu_self_check_refused`, `orchestrator_crash`, `outbox_sigkill_restart`, `rlm_kill9_spawn`, `render_scale`. Stopped: the `vd-bins` library's own tests (a moon solve in the debug build) |

**The coverage (HR5).** The subset `vd-core`, `vd-physics`, `vd-weather-shard`, `vd-devproto`, `vd-wire`,
`vd-sim`, `vd-node`, `vd-connection-plane`, `vd-harness` (the terrain, recipe, seed and client crates wait for the
base freeze: B102, B177). Two parts, 13 and 5 minutes. Every test passed except the gateway's floor test above.
**The gate FAILS: at most 309 real misses (203 lines, 106 branch sides) in 23 files.** ("At most": the full recipe
also merges the client and terrain crates' runs, which may reach some of these lines.) `git blame` at `90303d3f`
names the commit that wrote each missed line:

| Commit | Misses | What it built |
|---|---|---|
| `1c436e17` (2026-10-28, B136–B152) | 90 | 45 in the weather's own files (the weather shard's `list.rs` 26, `season.rs` 9, `laws.rs` 3; the sim's `weather.rs` 4; the gateway's `weather.rs` 3) and 45 in the star system's and shared files (`placement.rs` 22, `charter.rs` 7, `mem.rs` 3, `almanac.rs` 2, `body.rs` 2, `told.rs` 2, `channels.rs` 2, `stand.rs` 2, `frame.rs` 1, `window.rs` 1, `artifact.rs` 1) |
| `e7a5298e` (2026-10-19, lakes and rivers) | 57 | the gateway's artifact relay 51, `fine_ship.rs` 6 |
| `74c51aa8` (2026-10-12, the fine ground's delivery) | 49 | the gateway's artifact relay 48, `client.rs` 1 |
| `d90adb25` (2026-11-20, the world move's S1–S4a) | 41 | `built_store.rs` 31, the artifact relay 8, `artifact_ship.rs` 2 |
| `48e2a7c1` (2026-10-18, the sea) | 29 | the artifact relay |
| 9 more commits | 43 | 2–11 each (the Bevy 0.20 move's `node/src/app.rs` 9 among them) |

So the star system's steps 4a–5, which B142 names, owe at most 45 real misses (the second group; the almanac and
the channels there may be the weather's too); the weather's own files owe 45; the other 219 belong to the terrain
and water delivery and older work.

Example: the gateway's artifact relay holds 160 misses. In these nine crates' tests, no test reaches two arms of its
cache: the arm that holds a sea-wind part (B109, lines 435–487) and the arm that holds a fine record's part (B87,
lines 543–585). The lakes' list's send (lines 1222–1262) is a third.

**Not run, and still owed:** the release pin of the whole home-planet solve (`just artifact-pin`), the cluster and
render gates (`look-pixels`, `acceptance-flight`, `render-crossing-smoke`, `rlm-demand-login`, `warp-pixels`,
`terrain-pictures`) and the owner's window look. This worktree's slot holds no realm store, so a cluster here starts
a home-planet first solve.

**For step 1.** Step 1 changes `law.rs` (no miss), `drive.rs` (no miss), `stand.rs` (3 lines, 2 branch sides),
`placement.rs` (22 lines, 2 branch sides) and `transient.rs` (no miss). A slice that changes a file closes that
file's misses in the same change.

---

## Appendix A. The model's output

Built and run with `cc -O2 -o step1_tolerances step1_tolerances.c -lm && ./step1_tolerances` (2026-12-12, this
Mac, single thread). The record's grids are the game's own: the place as an integer cell of 2⁻¹⁰ m and a micrometre
offset inside it, each number multiplied onto its grid, rounded and divided back (`law::MotionRecord::write`).
CORRECTED 2026-12-12: the first run rounded the place in whole metres from the realm's centre onto a micrometre
grid; the game rounds the offset inside the cell. The two differ only in the rounding's draws; G-ROUND's tolerance
moved with it (§3.4).

```
G*M 3.984775e+14, Om 2.420361e-05, sea 6345330 m, J2 -1.2520e-04
field check: sideways on the sea's sphere 9.93e-16 m/s2; gradient against the field 1.99e-10 m/s2

== G-FALL and G-CORIOLIS, 100 m onto the sea's sphere
lat  0: g_eff 9.89124; closed form t 4.496656 s, east 7.2557 mm; reference (RK4, 0.1 ms) t 4.496715 s, east 7.2558 mm
        the closed form's own error: 59.1 us, 0.0001 mm (0.001 %)
        with the pull's gradient (gamma = 2GM/r0^3 = 3.1194e-06 /s2): t 4.496715 s; its own error -0.00 us
        split step dt 0.02 unrounded            : t 4.496715 s (+0.0 us from the reference), east 7.2558 mm (+0.0001 mm)
        split step dt 0.02 on the record's grids: t 4.496715 s (-0.0 us from the reference), east 7.2550 mm (-0.0008 mm)
        split step dt 0.01 unrounded            : t 4.496715 s (+0.0 us from the reference), east 7.2558 mm (+0.0000 mm)
        split step dt 0.01 on the record's grids: t 4.496716 s (+0.3 us from the reference), east 7.2551 mm (-0.0006 mm)
lat 45: g_eff 9.89588; closed form t 4.495600 s, east 5.1293 mm; reference (RK4, 0.1 ms) t 4.495660 s, east 5.1294 mm
        the closed form's own error: 59.1 us, 0.0000 mm (0.001 %)
        with the pull's gradient (gamma = 2GM/r0^3 = 3.1194e-06 /s2): t 4.495660 s; its own error 0.02 us
        split step dt 0.02 unrounded            : t 4.495660 s (-0.0 us from the reference), east 5.1294 mm (+0.0001 mm)
        split step dt 0.02 on the record's grids: t 4.495660 s (+0.0 us from the reference), east 5.1300 mm (+0.0006 mm)
        split step dt 0.01 unrounded            : t 4.495660 s (-0.0 us from the reference), east 5.1294 mm (+0.0000 mm)
        split step dt 0.01 on the record's grids: t 4.495660 s (+0.2 us from the reference), east 5.1260 mm (-0.0034 mm)

== G-ORBIT: perigee 400 km over the sea, e 0.1, 45 deg, 86 400 s, the level field
closed forms: node +0.46772 deg, perigee -0.49609 deg in 86 400 s; period 6458.3 s
dt 0.02 unrounded            : Jacobi max |dC/C| 3.92e-11; node +0.46758 deg (-0.030 %), perigee -0.49482 deg (-0.258 %)
dt 0.02 on the record's grids: Jacobi max |dC/C| 4.83e-10; node +0.46758 deg (-0.030 %), perigee -0.49482 deg (-0.258 %)
dt 0.01 unrounded            : Jacobi max |dC/C| 1.07e-11; node +0.46758 deg (-0.030 %), perigee -0.49482 deg (-0.258 %)
the pure point mass on the grids (a control: no turn of the plane): Jacobi 1.24e-10, node +0.00000 deg, perigee -0.00000 deg
G-STEP, the place after one period against dt/64: 7.832 mm at 0.02 s, 1.986 mm at 0.01 s, 0.496 mm at 0.005 s; ratios 3.944, 4.000

== the rounding over 16 turns of a 400 km circle at 45 deg (the bias gate)
unrounded           : Jacobi after 16 turns +1.207e-13
half to even        : Jacobi after 16 turns +4.056e-10
half away from zero : Jacobi after 16 turns +6.439e-10

== G-ROUND: 256 turns of a 400 km circle from 12 starts (the numerics review's starts), the level field
half to even        : the place against the unrounded path, median 6.96 m, worst 13.82 m; Jacobi worst 1.09e-09
half away from zero : the place against the unrounded path, median 88.29 m, worst 96.52 m; Jacobi worst 1.29e-08

== G-HOVER: the push equal to the reverse of the effective pull, on the drive grid (1e-6 m/s2)
after 60 s: height change -0.0004 mm; the largest move from the start 0.0006 mm
the bound from the drive grid alone: 0.5 * (sqrt(3)/2 * 1e-6) * 60^2 = 1.5588 mm
```

G-ORBIT's spread over the rounding's draws (§3.5), run with
`for v in $(seq 0 11); do echo "orbit $v 0.02"; echo "orbit $v 0.01"; done | xargs -P 12 -n 3 ./step1_tolerances`:

```
orbit exit=0 secs=1
orbit variant  0 dt 0.01 on the record's grids: Jacobi max |dC/C| 3.737e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  1 dt 0.01 on the record's grids: Jacobi max |dC/C| 4.547e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  2 dt 0.01 on the record's grids: Jacobi max |dC/C| 1.766e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  3 dt 0.01 on the record's grids: Jacobi max |dC/C| 3.048e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  4 dt 0.01 on the record's grids: Jacobi max |dC/C| 5.281e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  5 dt 0.01 on the record's grids: Jacobi max |dC/C| 4.836e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  6 dt 0.01 on the record's grids: Jacobi max |dC/C| 4.369e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  7 dt 0.01 on the record's grids: Jacobi max |dC/C| 6.418e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  8 dt 0.01 on the record's grids: Jacobi max |dC/C| 5.083e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  9 dt 0.01 on the record's grids: Jacobi max |dC/C| 4.086e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant 10 dt 0.01 on the record's grids: Jacobi max |dC/C| 2.964e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant 11 dt 0.01 on the record's grids: Jacobi max |dC/C| 5.456e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  0 dt 0.02 on the record's grids: Jacobi max |dC/C| 4.834e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  1 dt 0.02 on the record's grids: Jacobi max |dC/C| 2.453e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  2 dt 0.02 on the record's grids: Jacobi max |dC/C| 1.404e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  3 dt 0.02 on the record's grids: Jacobi max |dC/C| 3.673e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  4 dt 0.02 on the record's grids: Jacobi max |dC/C| 2.095e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  5 dt 0.02 on the record's grids: Jacobi max |dC/C| 1.142e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  6 dt 0.02 on the record's grids: Jacobi max |dC/C| 3.358e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  7 dt 0.02 on the record's grids: Jacobi max |dC/C| 2.501e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  8 dt 0.02 on the record's grids: Jacobi max |dC/C| 1.706e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant  9 dt 0.02 on the record's grids: Jacobi max |dC/C| 2.920e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant 10 dt 0.02 on the record's grids: Jacobi max |dC/C| 1.210e-10, node +0.46758 deg, perigee -0.49482 deg
orbit variant 11 dt 0.02 on the record's grids: Jacobi max |dC/C| 1.822e-10, node +0.46758 deg, perigee -0.49482 deg
```

G-ROUND's spread over the rounding's draws (§3.4), run with
`(for v in $(seq 0 23); do echo "$v 1"; done; for v in $(seq 0 11); do echo "$v 2"; done) | xargs -P 12 -n 2 ./step1_tolerances spread`
(186 s on 12 cores). Mode 1 rounds half to even, mode 2 half away from zero (the control):

```
exit=0 secs=186
mode 1 variant  0: median 6.96 m, worst 13.82 m, energy worst 1.095e-09, gained 7 of 12
mode 1 variant  1: median 7.75 m, worst 19.29 m, energy worst 1.746e-09, gained 5 of 12
mode 1 variant  2: median 7.74 m, worst 22.15 m, energy worst 2.428e-09, gained 7 of 12
mode 1 variant  3: median 7.97 m, worst 17.96 m, energy worst 2.402e-09, gained 8 of 12
mode 1 variant  4: median 4.46 m, worst 19.84 m, energy worst 2.019e-09, gained 5 of 12
mode 1 variant  5: median 3.95 m, worst 15.81 m, energy worst 1.483e-09, gained 8 of 12
mode 1 variant  6: median 7.00 m, worst 14.60 m, energy worst 1.875e-09, gained 8 of 12
mode 1 variant  7: median 3.48 m, worst 11.01 m, energy worst 1.686e-09, gained 5 of 12
mode 1 variant  8: median 7.15 m, worst 19.06 m, energy worst 1.269e-09, gained 5 of 12
mode 1 variant  9: median 4.98 m, worst 27.70 m, energy worst 3.132e-09, gained 2 of 12
mode 1 variant 10: median 3.10 m, worst 9.84 m, energy worst 1.672e-09, gained 7 of 12
mode 1 variant 11: median 4.66 m, worst 11.90 m, energy worst 2.025e-09, gained 5 of 12
mode 1 variant 12: median 8.48 m, worst 19.83 m, energy worst 1.949e-09, gained 7 of 12
mode 1 variant 13: median 4.48 m, worst 17.03 m, energy worst 1.776e-09, gained 7 of 12
mode 1 variant 14: median 6.49 m, worst 24.72 m, energy worst 2.926e-09, gained 4 of 12
mode 1 variant 15: median 5.33 m, worst 17.79 m, energy worst 1.834e-09, gained 8 of 12
mode 1 variant 16: median 5.91 m, worst 14.33 m, energy worst 1.357e-09, gained 5 of 12
mode 1 variant 17: median 9.93 m, worst 18.74 m, energy worst 2.149e-09, gained 4 of 12
mode 1 variant 18: median 7.64 m, worst 29.84 m, energy worst 2.135e-09, gained 6 of 12
mode 1 variant 19: median 6.22 m, worst 13.59 m, energy worst 2.008e-09, gained 4 of 12
mode 1 variant 20: median 6.30 m, worst 19.05 m, energy worst 1.657e-09, gained 5 of 12
mode 1 variant 21: median 6.25 m, worst 20.80 m, energy worst 2.425e-09, gained 6 of 12
mode 1 variant 22: median 4.87 m, worst 22.89 m, energy worst 2.520e-09, gained 6 of 12
mode 1 variant 23: median 4.34 m, worst 17.96 m, energy worst 1.619e-09, gained 2 of 12
mode 2 variant  0: median 88.29 m, worst 96.52 m, energy worst 1.291e-08, gained 12 of 12
mode 2 variant  1: median 87.68 m, worst 95.58 m, energy worst 1.217e-08, gained 12 of 12
mode 2 variant  2: median 80.08 m, worst 101.14 m, energy worst 1.222e-08, gained 12 of 12
mode 2 variant  3: median 84.71 m, worst 114.26 m, energy worst 1.402e-08, gained 12 of 12
mode 2 variant  4: median 83.16 m, worst 98.01 m, energy worst 1.176e-08, gained 12 of 12
mode 2 variant  5: median 82.54 m, worst 101.87 m, energy worst 1.323e-08, gained 12 of 12
mode 2 variant  6: median 88.80 m, worst 108.51 m, energy worst 1.335e-08, gained 12 of 12
mode 2 variant  7: median 89.06 m, worst 100.30 m, energy worst 1.237e-08, gained 12 of 12
mode 2 variant  8: median 85.80 m, worst 103.10 m, energy worst 1.257e-08, gained 12 of 12
mode 2 variant  9: median 79.88 m, worst 98.42 m, energy worst 1.291e-08, gained 12 of 12
mode 2 variant 10: median 83.85 m, worst 99.80 m, energy worst 1.143e-08, gained 12 of 12
mode 2 variant 11: median 84.06 m, worst 92.41 m, energy worst 1.280e-08, gained 12 of 12
```

How to read it:
- "field check": the level field is radial on the sea's sphere, and it is the gradient of its potential.
- G-FALL's lines: "the closed form" is the design's `√(2h/g₀)`; "with the pull's gradient" is the known answer
  of §3.1; "split step" lines are the step at the tick and at half the tick, with and without the record's grids.
- G-STEP's distances are the places after one period against the same step at 1/64 of the tick.
