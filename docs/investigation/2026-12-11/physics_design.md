# THE PHYSICS — one law in every realm, the planet realm first

**Revision 3 (2026-12-11): the answers to three reviews.** Three agents reviewed Revision 2, each with one lens:
the fit to today's code, the ground laws and rulings, and the numerics. Appendix A lists each finding and its
answer. **Nobody reviewed this revision.**
**The owner answered all 18 questions of §17 on 2026-12-11, one by one** (the rulings file, PH-Q1 to PH-Q18). Where
an answer differs from this revision's PROPOSED text, §17's table of answers says so, and the answer wins.
The rulings that bind it: `docs/design/owner_decisions_2026-12-11_physics.md` (PH0–PH10, and its section of
corrections that are NOT ruled).
The registry entry: `docs/design/DEFERRED.md` D-PHYS-1.

How to read the labels:
- **RULED** — the owner's word. The ruling's number follows.
- **BUILT** — the code holds it today. A file and a line follow.
- **PROPOSED** — this design's choice. A review, a measurement or the owner can change it.
- **MEASURED** — a number from a run. The file that holds the run's output follows, or §15 names it.
- **CHECKED** — arithmetic or a small script with no engine behind it. The script's file follows.
- **ESTIMATED** — arithmetic with no run behind it.
- **REGISTERED** — a stated approximation or an interim. The registry holds it, with the step that ends it.
- **OWED** — a piece that does not exist. Its step follows.

The owner's questions are in §17. A choice that changes an earlier ruling or a binding text is a QUESTION, not
a fact of this design. §18 lists each binding text that the design would amend.

---

## 1. The ground laws that the design keeps

| Law | What it forces here |
|---|---|
| HR1 sealed shards | Each shard keeps its physics world private. The engine's world never leaves a shard. |
| SL1, PH1 | The realm that contains a thing calculates the thing's motion. A child holds its told row as a reading and never corrects its own placement. |
| SL2 | No occupant's pose crosses a realm boundary. A hull states its built structure and its outer shape, never its crew (§8). |
| SL4 | The crossing code knows no physics. A crossing reads a placement and never asks how the thing moves. No physics action must come before a crossing reads a record (§5.3). |
| SL6 | Each new datum across a boundary waits for the owner's word, with the four answers that the law asks for (§12). |
| SL9 | A child at rest costs no tick time, and no pass visits a body at rest. The cost of the physics grows with the count of the bodies that MOVE, as the accepted walkthrough says (V4 step 11: "The per-tick cost grows with the moving children, never with the parked ones"). The registry already holds that walk as a debt for a realm with hundreds of movers (§16). |
| SL10 | The server collides on the shape that the client draws: one generator, one extractor, one field pick, one seal rule (§6.6). No shape that the client does not draw stops a body (§6.7). |
| HR2, B144, PH2 | A body's record crosses unchanged. No engine data rides a transfer or a stored row. |
| HR3, HR4 | The law's code never asks for the kind of a realm. One fixture passes on two shard kinds at EACH step (§14). |
| Movement contract, M-A, M-D | A child states acceleration and facts. A crossing never changes a speed. No clamp stands on a flight path. |
| T9, B23, B38 | Each number comes from a published law with its calibration body. No cap, no tuning knob. A tolerance that the design sets after a run is the owner's question (§17). |
| V4 step 11 (accepted) | A body is never stepped past the frontier of built ground. A late build is a counted gate failure, never a silent tunnel and never a stop in clear air (§6.7). |
| B25 item 1 | The charter's surface words hold at the sea level that the realm states, and at the ladder's datum on a dry body (§4.3). |
| B81 Q6 | A fine tile that goes live under a standing body moves the body with the ground over the 0.5 s ramp (§6.4). |
| `WHY_NO_POSITION` | Nothing writes a placement back from the physics into the store. This design adds no stored row (§3.3). |
| No client prediction | The server moves every body. A client interpolates. |

**Example.** A hull crosses from the star system into the home planet's realm. The hull's record does not change.
The planet's shard now moves the hull with the planet's facts: a pull that grows toward the centre, then air,
then ground. The star system's shard never sees the planet's ground, and the planet's shard never sees the
hull's rooms.

---

## 2. Today's code (read on 2026-12-11; corrected by the code review)

**BUILT:**
- The told row, each tick, to each running child (`crates/wire/src/intershard.rs:692`, `ToldRow`): the child's
  origin, velocity, facing and spin in its parent's frame, on integer grids (:705–710).
- The law's arithmetic (`crates/core/src/law.rs`): `FieldFn` (:26), `point_mass_pull` (:45), `turning_terms`
  with the level rule's fold (:63), Byerlee's friction 0.85 (:73), `step_with_contact` (:102), the actuators
  (`push_toward` :165, `legs_push` :180). The two actuators have no caller outside this file.
- The parent's integrator (`crates/sim/src/stub/drive.rs:213`, `advance_driven_at`): semi-implicit Euler; the
  field at the true place; the turning terms; a contact on a radial floor; a scalar drag `½ρv²·C_d·A/m` (:293).
  `advance_all_in` (:544–574) steps EACH entry of the driven book, with no test for rest. An entry appears at a
  child's first `ChildDrive` (:417) or `ChildFacts` (:483). So a running hull with no push already falls in the
  field and rests on a floor. The step can run 0, 1 or 2 times in one local tick (:344–349, :553).
- The stand (`crates/sim/src/stub/stand.rs`): the floor under a hull is the belly 1 m over the HIGHEST ground
  under a 5 × 3 footprint (:42, :197; `placement.rs:113–114`); the standing book (:106); the ramp when a finer
  ground lands under a standing hull (`STAND_RAMP_S`, :46; ruling B81 Q6); the ground patches that a standing
  hull keeps (`Ground::patches`, `changed`, `keep`, :54 on).
- What a child states: its push and turn each tick (`ChildDrive`, `intershard.rs:1562`); its mass, cross-section,
  drag coefficient and declared states on change (`ChildFacts`, :1589).
- The ground that the sim reads: ONE height along a direction, `Ground::radius_m(dir)` (`stand.rs:54`), served
  by the shard from the finest solved ground that it holds (`crates/bins/src/ground.rs:95–110`). The shard holds
  no chunk and no mesh.
- The realm's time factor: the integrator's step is `tick × factor` (`crates/sim/src/stub/placement.rs:73`;
  `config.rs:118–125`). Loose things use the bare tick (`transient.rs:212`, :241).
- A crossing's carrier: `StampedPose` (`crates/core/src/pose.rs:939`) with a velocity and a quaternion in f64
  and no spin. The destination advances a body over the crossing's gap by a closed form with ZERO acceleration
  (`crates/sim/src/stub/exterior.rs:226–228`; `transient.rs:216`, :245).
- The store's rule (`crates/core/src/built.rs:118–141`, `WHY_NO_POSITION`): "Nothing ever writes a placement
  back from the physics." A hull's berth is written when the hull is built, stored or re-homed, never by a tick.
  A test holds the rule.

**NOT BUILT:**
- Air. The density is zero everywhere (`placement.rs:94`).
- True slopes. The contact's normal is the radial. Uphill costs a walker nothing.
- The walker under the law. The walker is a kinematic dot with a configured speed (`crates/sim/src/stub/dot.rs:495`;
  `config.rs:115`).
- Loose things under the law. Debris and dropped blocks move with zero acceleration (`transient.rs:245`).
- A fall for a child with NO driven entry. Such a child stays where its berth says (`stand.rs:199–200`).
- Contact between bodies. Rotation with inertia (`drive.rs:266` adds the stated turn with no inertia).
- An index of the bodies that move. No occupant index exists. The child index holds child REALMS for the
  containment question, and it does not follow a driven hull in flight (`crates/core/src/child_index.rs:120–124`).
- A carrier for the body record and the suit record at a crossing. The `TransferableKind` trait is owed
  (`crates/core/src/entity_kind.rs:10–18`, registry D-31). B145's figures exist only in the tests of `law.rs`.
- The inside of a hull. The arm `ChildFelt` is planted on the wire (`intershard.rs:635`, :764) behind the
  capability `felt_down`, which is off (`crates/sim/src/capability.rs:100`). No code sends it.
- An asteroid's realm does not integrate its children (`capability.rs:295–301`).
- An engine. No rapier, parry or nalgebra is in the tree.

---

## 3. The model: one law, and each realm's facts are injected

### 3.1 The law (RULED: B143, B144, PH1)

For each body, in the frame of the realm that contains it:

```
acceleration = field(place, time)            the realm's gravity
             + frame terms(place, velocity)  from the turn rate that the parent tells the realm
             + medium forces                 drag, lift and buoyancy from the realm's medium
             + contact                       the ground and the other bodies
             + own push                      what the body states
```

The code of this law is ONE. Each realm gives it four facts as injected functions. The physics differs between
realms because the facts differ. Lift and buoyancy are new terms inside the ruled law.

### 3.2 The realm's facts

| Realm | Field | Frame facts (the parent tells them) | Medium | Ground |
|---|---|---|---|---|
| Galaxy | none today (REGISTERED) | none | vacuum | none |
| Star system | the star and its bodies, Newton's law (BUILT) | none | vacuum | none |
| Planet, moon | its own mass, Newton's law (BUILT), and the level part (§4.2, a QUESTION) | turn rate (BUILT) | air and water by law (§4) | the solved ground and edits |
| Hull, station | none, then gravity blocks | turn rate (BUILT), felt acceleration (PH3) | cabin air, later | its own cells |
| Area | its parent's functions through its told berth (ruling V5) | | | |

The composition root (`vd_bins`) injects each function, as it injects `FieldFn` and `Ground` today. A realm
does not state its own physical facts: its parent computes and states its charter (B140), and the root builds
the functions from that told charter. The sim never names a planet, a hull or a station (HR3). The table's rows
are examples of injected facts. They are not cases in the code.

**Example.** The home planet's realm is the planet and the space around it to 30 127 km. One physics covers
both. Inside it a hull reads only the planet's pull. The star's pull does not show, because the planet falls
freely around the star. The rest is a tide of 1.97 × 10⁻⁶ m/s² at the bound (REGISTERED).

### 3.3 The body's record: its form is ruled; when it is stored is not this design's subject

**The form (RULED: PH2).** A body's record holds:
- its place, velocity, attitude and spin, on integer grids;
- its facts: mass, centre of mass, inertia, outer shape, drag area, actuators (legs, suit, engines).

The engine's world is DERIVED from the records. A shard builds a body in the engine from its record, and it
can do that again at any tick. A crossing carries the record (B144). A record never holds a number whose
meaning comes from the engine (§5.3).

Which data go where:
- The told row carries the pose DOWN to a child, as today.
- A child's statement carries its push and its facts UP, as today. A velocity never crosses upward (the
  movement contract).
- The record of a body lives in the memory of the shard that calculates the body.

**When a record is stored (NOT changed by this design).** PH2 rules what a stored row and a crossing hold. It
does not rule WHICH bodies get a stored row. The standing rule is `WHY_NO_POSITION` (§2): nothing writes a
placement back from the physics, a logout does not save a fight, and a crash saves nothing. This design adds no
stored row. After a stop a hull is at its berth, as today. The checkpoints of roadmap phase P7 are their own
design. When they store a body, they store THIS record (PH2).

Revision 2 was wrong here. It gave each moving body a stored row with two bits, and its gate G-RESTORE promised
a restart that continues a path bit for bit. That amended `WHY_NO_POSITION` in silence. The ruling's own example
("the shard's store keeps the hull's pose and velocity") has the same fault; the rulings file now says so in its
corrections.

**The grids (PROPOSED; question Q4).**
- The told row's grids (`intershard.rs:705`): a micrometre, 2⁻³⁰ for a quaternion's component, a picoradian per
  second.
- The place is the tiered coordinate that the tree already uses: an integer cell and a bounded offset
  (`vd_core::pose::LatticePos`; the told row's `origin_cell` and `origin`). The big part stays an integer, so
  the micrometre grid holds at any distance from the realm's centre. A bare f64 holds a micrometre only to
  9 × 10⁹ m: at the home planet's orbit (1.57 × 10¹¹ m) its step is 30 µm (numerics review, minor 17).
- The velocity grid must be finer than the told row's micrometre per second. One drive unit (10⁻⁶ m/s²) held
  for one tick of 0.02 s changes a speed by 2 × 10⁻⁸ m/s. A micrometre-per-second grid rounds that push away.
  PROPOSED: a nanometre per second.
- The rounding rule: half to even (§5.1 gives the measured reason).

**The record IS the state at each tick's end (PROPOSED).** The integrator reads the grids, steps, and writes
the grids. So the path of a body does not depend on how long the body stayed in memory in a finer form.

MEASURED (§15, L1 and K3; §5.1's table):
- A hull in orbit at 400 km: after ONE turn its place is 16.7 mm off the closed form with the spike's
  rounding, and 7.3 mm off without it. Over many turns the spike's rule (ties away from zero) adds energy to
  the orbit; "half to even" removes that bias (§5.1).
- A stack of crates that rests in the engine: 10 000 ticks with the rounding at each tick move a crate 0.352 mm.
  The same ticks without the rounding move it 0.349 mm.

**Example.** A hull flies from the star system into the home planet's realm. The crossing carries the hull's
record: its place, velocity, attitude and spin as integers, and its facts. The planet's shard builds the hull's
body from that record. No number of the star system's physics rides with it.

### 3.4 Who calculates (RULED: PH1)

The realm that contains a thing calculates the thing's motion. The table is in the rulings file (PH1).

---

## 4. The laws of the planet realm

Home planet's numbers for the examples (the pinned charter, `crates/bins/tests/home_body_pin.rs:311`): gravity
9.818 m/s²; the realm's stated radius 6 370 747 m; `G·M = g·R²` = 3.985 × 10¹⁴ m³/s² (`crates/bins/src/lib.rs`,
`with_own_body`); the ground's datum (the ladder's radius) 6 341 670 m; the sea 3 660 m over the datum; sidereal
day 259 597 s (turn rate `Ω` = 2.420 × 10⁻⁵ rad/s); surface air 101 409 Pa at 288 K; molar mass 28.0 g/mol;
equilibrium temperature 236.8 K.

### 4.1 The pull (BUILT)

Newton's law: `a = −G·M·r̂/r²`, with `G·M = g·R²` from the told charter.

**Found beside: the pull and the ground use two radii (REGISTERED; no change proposed).**
- The shard computes `G·M = g·R²` with the realm's stated radius, 6 370 747 m.
- The ground's datum is the ladder's radius, 6 341 670 m. The ladder snaps a body's radius by up to 1.6 %; that
  rounding is accepted (`crates/seed/src/ladder.rs:10–19`). The datum is 29 077 m under the stated radius.
- So the pull is 9.908 m/s² at the datum and 9.897 m/s² at the sea. At the sea that is 0.80 % over the
  charter's 9.818 m/s².
- Each gate computes the weight that it expects from `G·M` and the place's own radius.

Revision 2 was wrong here twice (code review M6). It said "9.908 at the drawn sea level"; that value holds at
the datum. And its question Q7 recommended a `G·M` from the ladder's radius. That change makes the planet's
field 0.91 % weaker than the star system's field for the same planet, and it opens a step of 4.0 × 10⁻³ m/s² at
the realm's bound. The question is withdrawn.

**Found by the code review: the planet's realm and the star system read two different `G·M` for one planet
(ESTIMATED, M7).** ★ BUILT AT S1.3 (2026-12-12, PH-Q5) from the gravity word; its measured price was larger than
this estimate for small bodies (up to 2 % on a gas planet), so ★ RULED PH15 AND BUILT: both read the exact `G·M` word
that the star system states once (`BodyCharter::gm_m3_s2`, `vd_core::law::gm_of_word`); `physics_step1_plan.md` §3.21. The planet's field reads the charter's gravity word, which is floored to whole mm/s²
(`crates/physics/src/worldgen/charter.rs:56–57`). The star system's field reads `G × mass`
(`charter.rs:169`). From the pinned words the two differ by 6.6 × 10⁻⁵ to 1.0 × 10⁻⁴ of the pull. At the home
realm's bound that is a step of 2.9 × 10⁻⁵ to 4.4 × 10⁻⁵ m/s², 15 to 22 times the star's tide there.
PROPOSED for step 1 (question Q5): both sides read ONE number. The star system computes the charter itself
(B140), so its field for a planet can read the same two words that the planet reads. No datum crosses. The price is OWED a
measurement: the star system's pull of each planet changes by at most 10⁻⁴ of itself (celestial placements are
closed forms and do not move; a test that flies a hull in the star system can move).

REGISTERED approximations:
- The star's tide inside the planet's realm: 1.97 × 10⁻⁶ m/s² at the bound (`2n²r` with the charter's year,
  34 727 239 s; 2.07 × 10⁻⁶ at the orbit's closest point). Revision 2's 2.4 × 10⁻⁶ was the Sun's tide at
  Earth's distance (numerics review, minor 8). ★ MEASURED at S1.3 (2026-12-12): at the far bounds of the two planets
  with no moon, the star's tide is 43 % and 19 % of the planet's own pull (`physics_step1_plan.md` §3.21).
- The moons' pull inside the planet's realm (the moons are the star system's children, B137 Q2). G-SEAM's bound
  counts it; its number is OWED at step 1. ★ MEASURED at S1.3 (2026-12-12) at every bound of the home
  system: 5.5 % to 43 % of the body's own pull — the star's tide at the 2 planets with no moon, a moon's WHOLE pull at
  the 7 planets with moons (6.1 × 10⁻² m/s² at the home planet's bound: the planet's closed form has no wobble toward
  its moon), the host planet's tide at the 14 moons; no realm is told its siblings' places or masses (SL6);
  `physics_step1_plan.md` §3.21 and §6 question 2.
- The pull under the ground: the point mass law also under the reference radius. At 10 km of depth it reads
  0.32 % over the surface's pull and 0.47 % over a uniform sphere's. Earth's own pull stays near 9.8 m/s²
  through its crust.

### 4.2 The turning frame (BUILT) and the level surface (a catch; QUESTION Q2)

The planet's realm turns with the planet. The parent tells the turn rate (B137 Q1). The law adds the Coriolis
term `−2Ω×v` whole and the centrifugal term `−Ω×(Ω×r)`.

B137 Q5 ruled: the sphere stands as the level. The code keeps only the radial part of the centrifugal term
(`law.rs:63`). On the ground that gives the ruled result: without it, loose things drift toward the equator on
a spherical ground (1.86 mm/s² at 45°).

**The catch.** The code's rule is unconditional. It also acts on a hull in orbit, where no ground and no level
exist. Two results:
1. The part that stays has no potential. So nothing keeps an orbit's energy. CHECKED by a numerical orbit at
   400 km and 45° of inclination (`level_field_check.py`): in ONE turn the orbit's energy changes by about
   8 × 10⁻⁸ of itself for a circle, by 1.4 × 10⁻⁵ at an eccentricity of 0.1, and by 2.7 × 10⁻⁴ at 0.3. The
   star system design reports the visible side of this as "the plane's precession under Q5's fold".
2. THE ACCELERATION STEPS AT THE REALM'S BOUND. In the star system no fold exists. At the home realm's bound
   (30 127 km) the folded part is `½Ω²r` = 8.8 × 10⁻³ m/s² at 45°. The local pull there is 0.439 m/s². So the
   step is 2.0 % of the pull, and it is about 4 500 times the star's tide there. A step in acceleration of
   this size bends a path at the seam: 44 m in 100 s.

**Revision 2's cure was wrong physics** (the author's own check, and laws review M11). It kept a sideways-only term and
let it fall with `(R/r)⁴`. That term has no potential either: a hull on an orbit with an eccentricity of 0.1
gains 173 J/kg in each turn under it (numerics review B1). Its reason was false: a real oblate planet's
quadrupole pulls TOWARD the equator, as the centrifugal's sideways part does. Its question said "an orbit is
Kepler's" while 78 % of the term still acted at 400 km.

**PROPOSED: the field that the ruling implies.** The planet turns, and its level surface is a sphere. On a level
surface the pull's potential and the centrifugal potential together are constant. Exactly one field of the
planet's mass gives that on a sphere of radius `r₀`: the point mass's field and ONE quadrupole part.

```
V₂(r) = −(Ω²·r₀⁵/3) · P₂(s) / r³                      s = r̂·ω̂ (the sine of the latitude), P₂(s) = (3s² − 1)/2
a₂(r) = Ω²·r₀·(r₀/r)⁴ · [ s·ω̂ − ½·(5s² − 1)·r̂ ]      ω̂ is the turn's axis
```

**Which sphere.** `r₀` is the sphere on which water rests: the sea level that the realm states, and the
ladder's datum on a dry body. ★ AMENDED by PH12 (2026-12-12): a told body with no body definition (a giant past the
ladder's edge, about 42 700 km) stands level at its own outline radius. ★ AMENDED by PH13 (2026-12-12): so does every
body whose told charter states no solid surface, under the ladder's edge too. It is the same zero as the air column's (§4.3; B25 item 1). For the home planet
`r₀` = 6 341 670 + 3 660 = 6 345 330 m.

The published form: this is the normal gravity field of a level surface, Clairaut's theory. Its first-order
relation between the flattening `f`, the rotation number `m = Ω²r₀³/(G·M)` and the field's `J₂` is
`f = m/2 + 3·J₂/2` (Clairaut 1743; Heiskanen and Moritz 1967, *Physical Geodesy*, chapter 2 — the chapter is
NOT read at source here; the relation is confirmed second-hand). The ruling sets `f = 0`, so `J₂ = −m/3`. For a
sphere the series ends at this term, so the field is exact, not first order (CHECKED below).

CHECKED by numbers (`docs/investigation/2026-12-11/level_field_check.py`):
- On the sea's sphere the pull, the whole centrifugal term and this part together are radial to
  4 × 10⁻¹⁵ m/s². Nothing slides toward the equator, as the ruling asks. The field equals the gradient of `V₂`
  to 5 × 10⁻⁹.
- Off that sphere the level surfaces are not exact spheres, as on each real planet. At a height `h` over the
  sea a sideways rest of `5·Ω²·h·sin φ·cos φ` stays: 7.3 × 10⁻⁶ m/s² on a plateau 5 km over the sea at 45°.
  That is 0.4 % of the drift that the ruling removed (1.86 × 10⁻³ m/s²), and friction holds each loose thing
  against it.
- The weight at the sea changes a little against today's code: 0.019 % less at the equator, 0.009 % more at
  45°, 0.038 % more at the poles.
- The part falls with the fourth power of the distance. At 400 km 78 % of it stays. At the realm's bound 0.2 %
  stays: at most 7.3 × 10⁻⁶ m/s² (at a pole; 4.1 × 10⁻⁶ at 45°). The frame terms are whole there. So the step
  against the star system falls from 8.8 × 10⁻³ m/s² to 7.3 × 10⁻⁶ m/s², about four times the star's tide
  there (REGISTERED: the star system reads the planet as a point mass; G-SEAM's bound counts this rest).
- The part has a potential. So an orbit's energy holds (a numerical orbit: to 1.4 × 10⁻¹⁰ over 20 turns).
- An orbit is NOT Kepler's. It is the orbit of a body with `J₂ = −m/3` = −1.25 × 10⁻⁴, and the closed forms
  of that problem hold. The orbit's plane turns at `−(3/2)·n·J₂·(r₀/a)²·cos i`: at 400 km that is
  0.94° × cos i in 86 400 s. A numerical orbit at 45° gives 0.8459° in 20 turns, and the closed form gives
  0.8461°. A hull that starts with the point mass's circular speed swings 0.8 to 2.2 km in radius during each
  turn, and after one Kepler period it is 3.5 to 14.1 km from the place that Kepler's circle gives (by the
  inclination; the numerics review found the same with the stated radius: 3.6 to 14.3 km). The energy with
  `V₂` and the plane's rate are the known answers for G-ORBIT.
- The price, stated: a real planet that turns is oblate, and its `J₂` is positive (Earth: +1.08 × 10⁻³). Our
  planet's level is a sphere by the ruling, so its `J₂` is negative and 8.6 times smaller than Earth's. Its
  orbits' planes turn the other way, slowly.

The quadrupole part is a fact of the BODY, not of a kind of realm. It follows from two words that the shard
holds: the turn rate that the parent tells, and the radius of the realm's own level. The composition root adds
it to the body's `FieldFn`. A body whose charter gives no level surface has none: a station that spins gets the
whole centrifugal term, and that term IS its gravity (the O'Neill cylinder of ruling V4). The turning terms are
then whole in the law's code, and the fold leaves `law.rs`.

**This is a QUESTION (Q2, §17), because it changes how B137 Q5 is applied and it changes built code.** The
other roads and their prices:
- Keep the fold as built. Price: catch 1 and catch 2 stay; G-ORBIT cannot test an orbit's energy; G-SEAM needs
  a tolerance of 8.8 × 10⁻³ m/s². REGISTERED then as a known defect.
- An oblate ground with the whole centrifugal term and no fold (the physical planet). Price: a world change of
  the terrain and the sea, and it reverses "the sphere stands as the level". Not proposed.

**Example.** A hull orbits the home planet at 400 km over 45° north with its engines off. Under the proposed
field its orbit keeps its energy for ever, and its plane turns 0.66° in 86 400 s by a law that a player can
compute. Under today's fold the same orbit's energy changes at each turn, and nothing predicts it.

### 4.3 The air column (PROPOSED: the climate's own air)

The planet's climate already holds the air's laws. The physics reads the same air, so the clouds, the weather
and a falling hull share one column.

- **The datum.** The column's zero `r₀` is the sea level that the realm states, and the ladder's datum on a dry
  body (RULED: B25 item 1). The charter's pressure and temperature hold there. The column's zero is NOT the
  realm's stated radius: that radius stands 25 km over the sea, and a column that starts there makes the air at
  the sea 6.5 times too dense (CHECKED, `gates_check.py`; laws review M5).
- **The column's gravity word.** The climate's laws read the charter's 9.818 m/s². The pull at the sea is
  9.897 m/s² (§4.1). PROPOSED: the physics reads the climate's column as it is, so that both hold ONE air.
  REGISTERED: with the sea's own pull the scale height is 0.8 % smaller (5 975 m against 6 023 m). It ends when
  the two radii of §4.1 become one.
- **The surface air.** The charter's pressure, and the climate's sea-level air temperature for the place's
  climate cell and season (`vd_terrain::sea_wind::SeaWind::season_t_k`, whole kelvin, server-private).
- **The troposphere.** The body's own lapse rate `Γ = f_moist·g/c_p`, with `c_p = (7/2)·R/μ`
  (`crates/terrain/src/climate.rs:306`). Home planet: 6.29 K/km. REGISTERED: `c_p` assumes a diatomic gas on
  each body, as the climate does.
- **The tropopause.** The law that the weather RUNS today: the skin law, `T_skin = T_eq/2^¼`
  (`crates/bins/src/weather_source.rs:73`, `tropopause_skin_m`). The physics calls the same function. Which law
  serves is the weather design's open question U-W3 (the registry: "the skin law serves, Robinson & Catling
  measured beside — the owner's word owed"). The owner's answer there serves both. For the home planet the skin
  law gives 199.1 K at 14.1 km (CHECKED, `gates_check.py`). Revision 2 quoted "16.3 km and 185 K": that is
  the 0.1 bar level on the physics column's own lapse rate. The weather's own function for Robinson &
  Catling's law (`tropopause_robinson_catling_m`, with the charter's scale-height word) gives 12.2 km. The
  weather does not run that law today (code review M12). RULED (PH-Q8): the physics follows the law that the
  weather runs.
- **Above the tropopause.** One temperature. REGISTERED: a band that stands in for a missing law (ruling T9
  calls that a defect); the owed law is the upper air's heating by the star (a stratosphere and a thermosphere),
  and it is owed when a feature flies there long enough to read it (step 5's entry is the first).
- **Under the sea level** (a dry basin's floor). PROPOSED: the pressure law goes on downward (PH0: law based).
  B26 rules the DRAWN air ("under the sea level every term holds its sea-level value"). So in a basin 7 km under
  the sea level the physical air is 1.8 times as dense as the drawn air shows (CHECKED, `gates_check.py`). This
  is question Q7, at step 2.
- **The pressure.** The hydrostatic law in closed form for each layer, on the geopotential height
  `r₀·z/(r₀ + z)`. The density: the ideal gas law `ρ = p·μ/(R·T)`.

No number is drawn. The moist share 0.666 is the climate's named Earth calibration.

**Example.** At the home planet's sea the air's density is `101 409 × 0.028 / (8.314 × 288)` = 1.186 kg/m³. At
the tropopause (14.1 km) the pressure is 14.6 kPa and the density is 0.247 kg/m³. Above it the density falls by
`e` each 6.0 km.

The law gives no "top of the air". The density falls and never ends. A hull at 300 km meets almost nothing. No
cap is needed (B23).

### 4.4 Wind and current (PROPOSED)

The medium has a velocity. The drag acts on the body's speed THROUGH the medium.

One injected function gives the medium at a place and a time: its density, velocity, temperature and
pressure. The same function serves the air and the water (PROPOSED; PH9 item 1; question Q18).

- The air's velocity: the climate record's season wind for each climate cell, in cm/s at one height
  (`crates/terrain/src/sea_wind.rs:82–83`), and the live storm list (`crates/bins/src/weather_source.rs`). The
  planet's shard holds both.
- Near the ground the wind falls to zero at the ground by the logarithmic profile. The trees read Raupach's
  profile today, but that code is in the client's render crate (`crates/client-render/src/try_trees.rs:1783`).
  OWED at step 2: the profile moves into a crate that both hosts link (a move, never a copy: SL10 forbids a
  port). OWED with sources: the roughness length over bare ground and over the sea.
- The water's velocity: the river list's current (`crates/terrain/src/fine/river_list.rs:60`; B338). The sea
  has no current law today (REGISTERED; ruling W3 names the current as required).

**Example.** A hull hovers in a 6 m/s wind with its engines level. The air pushes it downwind until the hull's
speed through the air is zero. A hull in a river moves with the current by the same drag law.

### 4.5 Drag (formula BUILT; the air is new)

`a = −½·ρ·|u|·u·C_d·A/m`, where `u` is the body's velocity less the medium's velocity.

Step 2 uses the scalar facts that a body states today: mass, cross-section, drag coefficient. Step 5 replaces
the scalar with forces by attitude and by flow regime (§4.8).

### 4.6 Buoyancy (new)

Archimedes' law: the medium pushes a body up with the weight of the medium that the body displaces.
`a = −ρ_medium·V·g_eff/m`. The same law acts in air and in water.

The law needs the body's volume. **The parent computes the volume from the shape that it holds**: the hull's
drawn size today, and the true outer shape when the block system states it (§8). No datum crosses. So ruling
R-21 ("buoyancy volume up: NO until oceans") stays untouched, and Revision 2's ask A2 is withdrawn (laws review
M3). REGISTERED interim: the volume of the drawn size's box, until the true shape.

**Example.** A sealed hull of 20 × 8 × 30 m and 200 t displaces 4 800 m³. At the sea that air weighs 5.7 t, so
the air carries 2.8 % of the hull's weight. In the sea the same hull floats with 0.33 m of its height under
the water (ESTIMATED with Earth's sea water, 1 025 kg/m³; the planet's own sea density is OWED at step 4).

### 4.7 Contact with the ground and with other bodies

- Coulomb's friction. The coefficient comes from the substances that touch. RULED (B144): Byerlee's rock
  friction, 0.85, "on the solved ground until the ground's substances state their own; no new data crosses".
  So until the ground AND a hull's skin state their substances, EVERY pair uses 0.85 (REGISTERED interim; it
  ends when the surface plane's substances reach the shard and A3 carries a substance for each face). Ice,
  snow, sand, mud and metal are OWED, each with its published source.
- The normal comes from the true slope of the collided shape (step 3).
- Restitution (the bounce) per substance pair is OWED with sources. REGISTERED interim: no bounce, until the
  sources are read at step 3. A number with no source would be a drawn number (T9).
- The engine resolves contact, stacks, rolling and joints (RULED: PH2; §6).

**Example.** A rock rests on a slope of 39°. Friction holds it, because `atan(0.85)` = 40.4°. On 42° it slides
with `g·(sin 42° − 0.85·cos 42°)` = 0.37 m/s².

### 4.8 Air forces by attitude, and entry heat (step 5)

No closed law gives the air's force on a free shape at each speed. The plan uses a published law for each flow
regime and names the calibration where a law ends:
- thin air (the mean free path is long against the body): free-molecular flow (Schaaf and Chambré 1958);
- entry speed in dense air: Newtonian impact pressure on each surface that faces the flow (Lees 1955);
- low speed: measured drag and lift data for bluff shapes (Hoerner 1965), a NAMED calibration.

**The parent sums these forces itself, over the outer shape that the hull states (A3).** The parent holds the
shape, the air and the hull's velocity, so it can compute the force and the torque. No table crosses.
Revision 2's ask A4 (an air force table up) is withdrawn: SL6 asks for the local formulation first, and it
exists (laws review M3).

Heat at entry: the stagnation heat flux by Sutton and Graves (1971), radiative heat by Tauber and Sutton (1991).
The parent computes them. What heat does to a hull is gameplay and is not part of this design. The movement
contract says: "The realm holds its own medium; nothing about the medium crosses in either direction." That
sentence stands. Revision 2's ask A5 (a medium sample down, each tick) is withdrawn. If a later feature needs
a fact of the medium inside a hull (a heat load, an air-speed instrument), it is that feature's own ask, for
one number, and it amends that sentence on the owner's word.

### 4.9 Rotation

Euler's equations with the body's inertia tensor about its centre of mass. The torque comes from contact (the
engine), from the air (step 5) and from the body's own turn (stated as an angular acceleration, unchanged).

---

## 5. The step: how the law advances in time

### 5.1 A body that is alone (RULED: our code moves it, PH2)

Today's step is semi-implicit Euler. It has two limits:
- Its error is first order. After 1 s of free fall the place is 0.098 m off the closed form at a 0.02 s tick.
- Its drag step is explicit. A hull that hits the sea at 300 m/s meets `k·v·dt` = 1.5 (with `k = ρ·C_d·A/2m`
  = 0.25 /m). An explicit step then gives the velocity the factor −0.5: the hull turns round at half its speed
  in one tick. That is a numerical fault, not physics.

PROPOSED: a symmetric split step. Each part that has an exact solution uses it.

1. Half a kick by the accelerations that depend on the place: the field, the centrifugal term, buoyancy, own
   push.
2. Half the Coriolis turn: a rotation of the velocity by `−2Ω·dt/2`. It keeps the speed exactly (Boris 1970).
3. Half the drag: exact for `du/dt = −k·|u|·u`: `u ← u/(1 + k·|u|·dt/2)`.
4. The drift: `place += velocity·dt`.
5. Steps 3, 2 and 1 again in reverse order at the new place.

The step is second order (MEASURED, §15 L1: after one orbit turn 7.3 mm at the tick and 1.8 mm at half the
tick). Its drag part and its turn part are exact, so no drag and no turn rate makes it unstable. It costs one
field evaluation a tick.

**Which arithmetic (PROPOSED).** The spike turns the velocity with a sine and a cosine. Boris' own form of the
turn needs the four arithmetic operations only, and it also keeps the speed exactly; its angle differs from the
true angle by the factor `(Ω·dt/2)²/3` (2 × 10⁻¹⁴ on the home planet; 3 × 10⁻⁷ on a station at 0.1 rad/s).
With that form a lone body in vacuum steps with add, subtract, multiply, divide and square root alone, and
those five give the same bits on each target. The air's density needs a power function, so a step in air can
differ in its last bits between two targets (a pin for each target, or a tolerance, as §6.1).

**The rounding onto the record's grids (PROPOSED: half to even).** The step reads the record's grids, steps in
f64, and writes the grids (§3.3). The rule for a tie matters. MEASURED by the numerics reviewer
(`reviews/numerics_scripts/round_orbit.c`, `round_even.c`; a hull's orbit at 400 km, 12 start angles):

| Turns | No rounding | Ties away from zero (the spike's rule) | Ties to even |
|---|---|---|---|
| 1 | 7.3 mm | 10.1 mm median, 16.7 mm worst | — |
| 16 | 0.12 m | 0.78 m median | — |
| 256 | 1.87 m | 180 m median, 198 m worst | 7 to 10 m |

- With ties away from zero the orbit's energy grows by 8.6 × 10⁻¹¹ of itself in each turn, always with the same
  sign. The cause: a tie moves the place AWAY from the realm's centre each time. One rounding in about 2 000
  is an exact tie at that distance.
- With ties to even the bias is gone. The rest is a random walk.
- So the record's rule is "half to even". The told row keeps its own rule (half away from zero,
  `intershard.rs:713`): the told row is a reading and no step reads it back.
- The same run supports the velocity grid of §3.3: on the told row's micrometre-per-second grid the orbit is
  1.2 m off after ONE turn and 3.2 km off after 256 turns.

**The convergence gate (G-STEP, as B39 for the terrain).** Each known answer runs at the tick and at half the
tick. The two readings agree within the gate's tolerance (§13).

### 5.2 A body that something touches (RULED: the engine does the complex physics, PH2)

The engine steps the body. Our code adds the world's forces to it.

MEASURED (§15, K4): **for a body that something touches, the world's forces enter the engine as a FORCE for the
tick.**
- The split maps of §5.1 compute the tick's velocity change `Δv` from the world's forces: the pull, the frame
  terms, the body's own push and the drag. The engine receives `m·Δv/dt` as a force.
- The other way fails in contact. When our code adds `Δv` to the body's velocity before the engine's step, the
  engine's contact does not hold. A crate on a 39° slope slides 11.6 m in 60 s (the law: it holds under
  40.36°). A crate at rest on level ground moves at 0.5 mm/s.
- With the force entry a crate and a 200 t hull hold under the friction angle on one flat collider. Over it
  they slide with the law's acceleration to 0.01 %.

The friction model is the engine's default ("Simplified"). The engine's own text calls it "significantly faster
… but less accurate" (`rapier3d-f64-0.36.1/src/dynamics/integration_parameters.rs:16–25`). Its second model
("Coulomb") is worse in each test that ran: the hull's sliding acceleration at 42° is 119 % too high. §6.2
states where the default model leaves Coulomb's law.

A body that something touches follows the engine's path. That path is first order in the tick (REGISTERED: each
engine of this class resolves contact at first order).

**Example.** A hull stands on a hillside. The planet's shard computes the pull and the frame terms at the
hull's place and gives them to the engine as one force. The engine's friction holds the hull.

### 5.3 The hand-over (MEASURED: K6; PROPOSED rule; gate G-HANDOVER)

A body enters the engine when it comes near something, and it leaves the engine when it is alone again.
- The body's path has no kink at the switch.
- The same body under the same forces follows the same path in the engine and out of it.
- THE RECORD ALWAYS HOLDS OUR FORM (RULED: PH2). No stored or crossing number takes its meaning from the
  engine. Revision 2 broke this: it kept the engine's form of the velocity in the record and marked it with a
  bit (laws review B1). The bit is deleted.

MEASURED (§15, K6; the numerics reviewer's replica `reviews/numerics_scripts/k6_replica.py` gives the same
digits). A body in the engine that NOTHING touches can take the world's forces in two ways:

| Entry | After 10 s in the engine, the place against our own step |
|---|---|
| (a) our own half kicks round the engine's step (the engine only drifts the body and tests it for contact) | 2.1 × 10⁻⁸ m, 2.8 × 10⁻⁹ m and 2.9 × 10⁻¹² m in the three cases: equal to rounding |
| (b) the force entry, with no conversion | 0.245 m, 0.283 m, 0.134 m |
| (c) the force entry, with the velocity converted by half a substep at the engine's edge | 0.107 mm, 0.87 mm, 33 mm |

The three cases: the pull alone; the pull, the planet's turn, a 5 m/s² push and drag; a stress case in a
station's frame (0.1 rad/s, a 30 m/s² push). For scale: our own step at the tick is 1.6 × 10⁻⁴ mm, 1.5 mm and
8.6 mm off THE SAME STEP AT 1/64 TICK in the three cases.

Why (b) and (c) differ from our step (numerics review M1):
- The engine's own integrator is first order. In each of its `n` = 4 substeps it steps the velocity first and
  the place second, with the tick's force held constant. So the engine's velocity is half a substep behind ours.
- The conversion of (c) is exact only for a constant acceleration. The engine's velocity lags by
  `((n−1)/(2n))·dt·(a_in − a_now)`. The gap grows with the time in the engine: under the pull alone 0.107 mm
  after 10 s, 1.46 mm after 30 s, 41 mm after 100 s, 1.15 m after 300 s. A push that changes makes it larger: a
  hull that hovers and then cuts its engine is 0.59 m off after 8 s.
- The conversion is not valid with another substep count, when the engine's motion clamp acts, or in contact.

**PROPOSED: entry (a) while nothing touches the body, and the force entry while something touches it.**
- A body in the engine that nothing touches keeps OUR step. At each tick the seam gives the engine the velocity
  after our first half maps, the engine drifts the body and tests it for contact, and the seam applies our
  second half maps to the result. The record gets our own form at each tick's end, as for a body that is
  alone. Its path is our path to rounding.
- A body that something touches takes the force entry (§5.2). The record gets the engine's velocity at the
  tick's end.
- No conversion by the engine's substep count exists. The substep count enters no record, and a rebuild from
  the record needs no bit.
- "Something touches the body" is DERIVED at each tick from the engine's contact pairs. It is never stored and
  never crosses. A rebuild and a crossing's destination derive it again from the record and their own
  colliders.

NOT MEASURED, OWED at step 3 (G-HANDOVER decides before the choice is final):
- the tick at which a contact starts or ends. In that tick the body takes one entry and the contact solver
  meets the other entry's velocity. ESTIMATED: the error is at most the half kick `|a|·dt/2`, once (0.098 m/s
  under the home planet's pull; zero for a hull that lands on its engines with a net force near zero);
- a body that touches and leaves in turn (a crate that tumbles down a slope);
- the attitude and the spin of a body that tumbles in and out of the engine. K6 read the place and the
  velocity only.

REGISTERED alternatives, if G-HANDOVER refuses (a):
- entry (c) for each body in the engine. The record then gets `engine velocity + Δv/(2n)` at each tick's end
  for a body that nothing touches, and a rebuild converts on the way in. Its bound:
  `|δv| ≤ ((n−1)/(2n))·dt·|Δa|`, with a stated time horizon.
- entry (b): no conversion. The path of a body in the engine is then 0.0245 m/s for each 9.8 m/s² off ours.

**Example.** A hull descends on its engines and comes within its reach of a ridge. It enters the engine in
mid-air. Nothing touches it, so our own step still moves it, and the engine only watches for the touch. The
hull's path has no kink, and the player sees no change. When a landing leg touches the ridge, the engine takes
the forces.

### 5.4 The step's length

The step's length is the realm's tick times the realm's time factor, as the integrator's is today
(`crates/sim/src/stub/placement.rs:73`). Loose things use the bare tick today (`transient.rs:212`, :241). OWED
at step 1: each body of a realm takes the one step length.

A step can run 0, 1 or 2 times in one local tick today (`drive.rs:344–349`, :553). The law's step keeps that
schedule. Each gate that counts ticks counts the steps that ran.

---

## 6. The engine

### 6.1 The choice (RULED: PH2) and its build facts (PROPOSED; the go is question Q1)

`rapier3d-f64`, pinned to one exact version, behind a seam. The engine does the complex physics of a body that
something touches: collisions, stacks, friction, joints, wheels, fast-body checks.

The other engines, and why not (the owner did not take them):
- Avian 0.8 has f64 and supports Bevy 0.20, but it needs Bevy's whole app. Our shards use `bevy_ecs` alone
  behind sealed I/O.
- Jolt is strong for large worlds, but it is C++ behind FFI, and its Rust bindings are young.
- Our own solver on parry costs months for stacks, joints and vehicles.

**The build facts** (code review B1, m1–m3):
- **The engine's `enhanced-determinism` feature stays OFF.** The feature turns on `libm` and `scalar-math` on
  the ONE `glam` 0.33.12 that the workspace shares with the client (`rapier3d-f64-0.36.1/Cargo.toml:74–77` →
  `parry3d-f64` → `glamx` → `glam`). With it the client's f32 vectors lose SIMD, and each sine and cosine
  through glam changes its last bits: the star system's placements and the pins can move.
  MEASURED without the feature (§15, K2): one binary gives the same record bytes twice in one process and in a
  second process, and the K2 hashes are EQUAL to the hashes with the feature. The feature is not neutral
  everywhere: one near-threshold reading differs between the two builds (a hull's 10 s slide at 40.8° on a
  mesh: 9 637.8 mm with the feature, 9 576.9 mm without).
- **No ruled mechanism needs equal engine bits on two machines.** The server alone runs the engine; a crossing
  and a rebuild carry our record (PH2); the determinism rule says that engine state is "never re-simulated
  cross-host". `docs/design/test_harness.md:341–344` already declines bit equality across platforms. So a pin
  of an engine path is a pin for one target, or a tolerance.
- **The pins.** `rapier3d-f64 =0.36.1` is exact in the manifest. The lock holds the others:
  `parry3d-f64 0.31.1` (it owns the contact code and the edge fix), `nalgebra 0.35.0`, `simba 0.10.2`,
  `glamx 0.3.1`, `wide 1.7.1`. PROPOSED: an exact pin for `parry3d-f64` too.
- **New crates.** The engine adds 13 names to the workspace's lock: ena, glamx, matrixmultiply, nalgebra,
  nalgebra-macros, parry3d-f64, profiling-procmacros, rapier3d-f64, rawpointer, safe_arch, simba, spade, wide.
  (11 compile on this Mac; `safe_arch` compiles on x86_64, so a Linux shard builds it; no target compiles
  `spade`, an optional edge.) A new dependency is the
  owner's word (the precedents: `libc` approved for the shard program, B91; the notices in
  `THIRD_PARTY_NOTICES.md`, B107). It is part of question Q1.
- **The dev profile.** The suite runs in the dev profile, and that profile optimises only `bevy_*`
  (`Cargo.toml:112–125`). The spike measured release only. OWED at step 3: `[profile.dev.package]` lines for
  the engine's crates.
- **OWED: the measurement INSIDE the workspace**, as step 3's first action, before any other code of step 3.
  The spike stands outside the workspace, so K1 did not measure it. The action: add the wrapper crate; list
  each feature that a shared crate gains (`cargo tree -e features`, before and after); read the client's frame
  and the pins. A feature that changes a shared crate's arithmetic stops the step.

### 6.2 The seam (PROPOSED)

- A trait in `vd-sim` names what the sim needs: put a body in, take a body out, put a collider in, step, read
  the bodies back. It stands beside the injected traits of today (`Ground`, `crates/sim/src/stub/stand.rs:54`;
  `TileSource`; `FineTiles`; `WeatherProvider`). The sim does not name rapier.
- A NEW crate wraps rapier and implements the trait. Only `vd-bins` links it and injects it
  (`crates/bins/src/body_start.rs:210–215` is the site). The name `vd-physics` is taken (celestial motion and
  world generation), so the crate gets another name.
- `vd-sim` gets no edge to the terrain crate and no edge to the engine. `CLAUDE.md` says today that the
  collider slice adds a terrain edge to `sim`; §18 lists that sentence.
- Each engine parameter stands in ONE tuning struct, with its reason. No inline literal.

Another engine can replace rapier behind this seam.

**The fences (OWED; code review M5).** The gate that holds SL4 today fences ONE thing: a dependency edge to the
crate `vd-physics` (`tests/tests/crate_isolation.rs:134–160`). It cannot fence the law: `vd_core::law` is in
the crate of `frame.rs`, and the integrator is in the crate of the crossing code. The crossing and containment
modules name the integrator's state today (`exterior.rs:26`, `containment.rs:209`, `aoi.rs:284`).
- Step 1: a source scan of the crossing and containment modules with a planted control, as SL1 clause 5 has
  (`crate_isolation.rs:177–203`). The modules may not name the law's module, the integrator's state or the
  seam's trait. The scan fails today, so step 1 first cuts those names. If the scan's list grows, the law and
  the integrator move into their own crate.
- Step 3: only `vd-bins` may link the wrapper (with an observed failure); the client's crates stay off it; the
  gate's list names the true crate (`rapier3d-f64`, where line :343 says `rapier3d`).
- Tiers (HR5): the seam's trait and the law stay in Tier-A crates. PROPOSED: the wrapper is Tier A too. The
  engine's own code is third-party and is not measured.

**The settings (MEASURED, §15).** Each one stands in the tuning struct with its reason.

| Setting | Value | Why (MEASURED) |
|---|---|---|
| the engine's speed clamp | no limit | the default changes 7 000 m/s into 400 m/s in one step (M-D forbids a clamp) |
| the engine's spin clamp | no limit, for each body | the default changes 100 rad/s into 39.27 rad/s (M-D) |
| how the world's forces enter | §5.3: our half kicks while nothing touches the body; a force while something touches it | K6, K4 |
| the friction model | the engine's default | §5.2 |
| the edge fix on each ground mesh (`FIX_INTERNAL_EDGES`) | on | without it a walker at 6 m/s gets vertical kicks of 1.6 to 1.9 m/s at triangle edges |
| contact clustering | OPEN (question Q9, at step 3) | the trade below |
| contact recycling | on (the default) | with clustering on and recycling off, a 1 t box on a mesh does not come to rest (1.5 mm/s) |
| substeps | 4 (the default) | 8 substeps cure neither the large face nor the low friction |
| the rest rule's time and speed | §6.4 | K3 |

**Where the engine's friction leaves Coulomb's law (MEASURED).** B144 rules Byerlee's 0.85. The engine gives it
exactly in ONE case: a body on one flat collider, with its sides along its motion.

1. **A footprint that is not square, turned to its motion: the friction's direction is 4° to 6° off**
   (numerics review M2; `results_x4_slab_clustering_off.txt`). Coulomb's law puts the friction on a body that
   slides without spin exactly against its velocity. On one flat collider a 6 × 4 m box of 5 t, turned 30° to
   the fall line, drifts sideways 4.12 m in 10 s at 45°; a 200 t hull drifts 3.25 m. A square crate drifts
   0.000 m at each turn. The size along the slope stays right (0.14 %), so K4 did not see it. Clustering, more
   solver work and 8 substeps change nothing; the engine's "Coulomb" model is worse (11.7 m). The cause is in
   the engine's source: the tangent solve takes the impulse `−K⁻¹·(sliding velocity)` and then limits its SIZE
   to the cone (`contact_constraint_element.rs:142–159`). So the direction is the effective mass's, not the
   velocity's, and the two differ when the footprint's two axes differ.
   **Example.** A hull skids on level ground at 30 m/s, turned 30° to its motion. It gets 0.62 m/s² sideways
   and leaves its line by about 4 m in a 54 m skid (ESTIMATED from the measured angle).
2. **On a mesh, with more than one contact group under the body, the friction is low** (K4 on a mesh; K7f; the
   numerics reviewer's `results_x4_clustering_off.txt`). With clustering OFF the effective coefficient is 0.3 %
   to 2.3 % low (the lowest reading: an 8 × 8 m box on 1 m cells, `results_k7f_shift.txt`). Under a crate it
   falls as the cells shrink: 0.845–0.847 on 2 m cells, 0.840–0.844 on 1 m,
   0.836–0.837 on 0.5 m, 0.831–0.834 on 0.25 m. A body that the law holds at 40.0° creeps: a crate 4 to 635 mm
   in 60 s on 1 m cells, 73 m on 0.25 m cells; a 6 × 4 m box 3 to 8 m on 1 m cells. A body that starts along
   the fall line leaves it. In 10 s at 45°: a crate by up to 2.8 m on 1 m cells (3.3 m on 0.5 m cells), a
   6 × 4 m box by up to 6.4 m, a hull by 4.3 m. In 10 s at 60°: the box by up to 9.2 m, the hull by 10.0 m.
   The size follows the grid's direction; the least is 0.1 m.
   No solver setting removes it (`results_friction_variants.txt`: two and four inner iterations, two and four
   stabilisation iterations, friction in the bias pass, 8 substeps, no recycling, the "Coulomb" model). The
   cause is OPEN.
3. **With clustering ON the friction on a mesh is right for one face up to 16 × 16 m** (`results_k7f.txt`:
   0.00 % for faces of 6 × 4 m to 16 × 16 m on the grid's own lines; the reviewer's
   `results_x4_clustering_on.txt`: within 0.3 % on a turned grid, and a sideways drift under 0.03 m for a crate
   and for a 6 × 4 m box on cells of 0.5 m to 2 m; the box drifts 0.49 m on 0.25 m cells). But ONE face of
   30 × 20 m does not come to rest: its upward speed reaches 0.13 to 0.14 m/s, and its centre moves 5.1 to
   7.5 mm off its rest height, at each of four places on the mesh (`results_k7f.txt`,
   `results_k7f_shift.txt`). The same hull in pieces rests: as 6 pieces of 10 × 10 m (under 10⁻¹⁷ m/s, 12 µs a
   step, friction 0.84 % low) and as 24 pieces of 5 × 5 m (7 × 10⁻⁶ m/s, 45 µs a step, 0.77 % to 0.78 % low).
   Pieces of 1 m to 2.5 m read 0.4 % to 1.9 % low, and the reading changes with the place on the mesh.

**Contact clustering is a trade, and the choice is OPEN (question Q9, at step 3).** The engine can merge the
contact points of the many triangles under one flat face. That is its default.

| | (A) clustering OFF | (B) clustering ON, each face at most 16 m | (C) clustering ON, a hull in pieces of 5 m or 10 m |
|---|---|---|---|
| Friction on a mesh | 0.3 % to 2.3 % low | within 0.3 % | 0.8 % low (pieces of 1 m to 2.5 m: 0.4 % to 1.9 % low) |
| Sideways drift in a 10 s slide on a mesh | 0.1 to 6.4 m at 45°; up to 10 m at 60° | under 0.03 m (0.49 m for a 6 × 4 m box on 0.25 m cells) | not measured |
| A 30 × 20 m face at rest | rests (under 2 × 10⁻⁵ m/s) | SHAKES at 0.13 to 0.14 m/s — so no face may be larger than 16 m | rests |
| A step with that hull awake on 1 m cells | 2.0 to 2.8 ms | — | 12 to 45 µs at rest, 0.67 to 0.78 ms in a slide |
| A step with one crate on a mesh | 12.6 to 14.3 µs | 3.0 to 3.1 µs | 3.0 to 3.1 µs |
| A 1 t box that is awake at a rebuild, on real relief | slips 0.07 mm | slips 0.51 mm | not measured |
| A walk across tile edges, against one whole mesh | 1.6 mm at most | 14.2 mm at most | not measured |

- Revision 2 proposed (A). The third review's drift and creep numbers weigh against it. On today's numbers (B)
  and (C) cost less wherever one face stays small. The case is NOT closed: nobody measured (C) on real relief,
  nobody measured any friction on the SOLVED ground, and a hull's true outer shape (legs and pads) changes the
  faces.
- G-COULOMB's first pass number was "the sliding acceleration within 2 % of the law". On a mesh with clustering
  off the run FAILED it (6 % to 11 % high at 45°). Revision 2 then wrote a new tolerance (2.5 % of `μ`) after
  the run. A tolerance that follows a failed run is the owner's word (B38 item 4; laws review M12). The first
  number stays in the record as failed, and the tolerance is part of question Q9.
- Step 3 measures the three columns again on the solved ground with a hull's interim shape and brings the owner
  the choice and the tolerance together.

The engine behaviours that the spike found belong to the pinned 0.36.1 and `parry3d-f64 0.31.1`: clustering
with the edge fix, a body that is put in asleep (§6.4), the friction's direction, the low friction on several
contact groups. The spike is the bench to run again before any upgrade of a pin.

### 6.3 Who is in the engine: the "near" rule (PROPOSED)

A body is NEAR when its swept bound can reach a collider within the tick and the build lead:

```
reach = the body's bound radius + |relative speed| × (tick + build lead)
```

The reach grows with the speed. No speed is capped (M-B).

- **Against the ground.** The first test is "cannot touch": the chunk column's highest ground
  (`vd_terrain::chunk::ColumnField`, computed on demand; the shard holds no column today). A body whose swept
  bound stays above it cannot touch the ground. Under it, §6.7's query finds where the body can land.
- **Against other bodies. OWED at step 3: a broad phase for the realm's bodies that move** (code review M4).
  Revision 2 named "the realm's child index and occupant index". No occupant index exists. The child index
  holds child realms for the containment question, and it does not follow a hull in flight
  (`crates/core/src/child_index.rs:120–124`). So this is a new piece: an index of the realm's moving bodies
  (hulls, walkers, loose things) that answers "which bodies are within this reach" by a lookup. A body at rest
  is in it as a fixed entry and costs nothing. Its cost with 600 moving hulls is OWED a measurement (G-SCALE).
- **The build lead is derived, not chosen** (laws review m10). It is the count of ticks that a worker needs for
  the worst measured build, plus one tick for the entry at a tick's start. ESTIMATED from the spike's readings
  on the recipe's relief (a chunk column's cells and mesh 8.4 to 10.3 ms; a 15.5 m tile 2.0 ms at worst; up to
  four columns at a chunk's corner): 2 to 3 ticks. OWED at step 3: the same derivation from the build times on
  the solved ground.

**Example.** 600 hulls orbit the home planet. None is near anything. The engine holds none of them, and their
cost is one split step each a tick. That cost grows with the count of hulls that move, and the registry holds
that walk as a debt (§16).

### 6.4 A body at rest costs nothing (PROPOSED; SL9; question Q3)

Rest is a DERIVED state, never a declared state. The law's own test for rest is Coulomb's. A body rests when
ALL of these hold (laws review M10):
1. something supports it: the ground or a body that rests;
2. the supports can hold the sum of the applied forces and torques by Coulomb's law (the pull, the frame terms,
   the medium's forces, its own push);
3. its speed and its spin stay under the rest rule's limit for the rest rule's time.

The seam then writes zero speed and zero spin into the record, and the body is at rest. A body at rest:
- is not stepped, and no pass visits it;
- is not in the engine, until something comes near it;
- names its supports in the shard's memory: the ground patches and the bodies under it.

**A body wakes on an EVENT, never by a check at each tick:**
- its own push or turn is not zero (B143: it "rests on it until its own push lifts it");
- a contact: something touches it;
- a support changes: a ground patch changes, or the body under it wakes or moves;
- a medium force changes past what the supports can hold (the wind's season step, a storm, a flood, a change
  of the told turn rate). The producer of the change raises the event for the cells that it changed.

**The ground rises or falls under a standing body (RULED: B81 Q6).** When a finer tile lands under a body at
rest, the realm moves the body with the ground over the ruled 0.5 s ramp, and the collider changes at the tick
at which the drawn ground changes. The body does not wake inside the ground. §8 says what remains of today's
stand.

**This replaces today's PARKED state** for a child with no driven entry. Such a child is not integrated today,
so a child that is parked in the air hovers (`stand.rs:199–200`). Under this rule that child has no support, so
it is not at rest, and it falls at step 1. That is the visible change of question Q3. A running hull with a
driven entry already falls today (§2).

**A rebuild checks the support again.** Rest is not a stored fact. After a rebuild of the engine's world, and
at a crossing's destination, the shard finds the supports again. A body with no support is not at rest.

**Example.** 600 hulls stand on a spaceport's field. No tick touches them. A player walks to one hull. That one
hull enters the engine as a sleeping body beside the player. A pilot then fires that hull's engines: the push
is an event, the hull wakes, and it lifts.

MEASURED (§15, K3 and K8): how rest works with the engine.
- **The rest rule has two numbers: a time and a speed.** The engine's default rule (under 0.1 m/s for 0.5 s)
  puts a stack to sleep while it still settles. The next rebuild then moves a crate by 12 mm (the realm's
  frame) to 23 mm (a local origin). With "under 1 mm/s for 1 s" a rebuild moves a crate by 0.004 mm.
  PROPOSED: the time is 1 s (the measured value that passes), and the speed is DERIVED from it: a body that the
  rule calls resting moves less than one fine cell in the rule's time, so the limit is
  `(1/1024 m) / 1 s` = 0.977 mm/s. The spike ran with 1 mm/s, 2.4 % over that. Both are numerical tolerances,
  not physical numbers. Step 3 runs K3 again with the derived value. The numbers are part of question Q11.
- **A body at rest enters the engine ASLEEP at its record's pose.** MEASURED: its shift is 0.000000 mm, on a
  flat pad and on real ground, in a new world and in a world that already runs. This result is true by
  construction (numerics review M6): the bench gives a sleeping body no force, and the engine's `sleep()` sets
  its velocity to zero. The engine wakes each new body that touches something at its first step. So the seam
  does two things: it gives no force to a body at rest in that step, and it puts the body back to sleep after
  that step.
- **The cost shows at the wake.** A stack that wakes after such an entry dips 2.5 mm and ends 0.36 mm to
  0.61 mm off its place. Under a crate's hit the rebuilt stack ends 3.03 mm off, against 2.64 mm for the stack
  that never left the engine. G-REBUILD gates these two numbers against a world that no rebuild touched (§13).
- **A contact wakes it.** A crate that falls 0.3 m onto the sleeping stack wakes the stack at the touch. The
  first dip (29 mm, against 31 mm for the control) is the crate's travel in one tick before the engine finds
  the contact (2.43 m/s × 0.02 s = 49 mm at most). Both runs show it alike.
- **A body that is awake at a rebuild loses the solver's memory.** On a mesh a 1 t box slips 0.07 mm at each
  rebuild, always the same way (0.51 mm with clustering on). In this design an awake body in contact is rebuilt
  only when a tile changes under it and at a crossing (§11); no stored row brings a body back.
- **A sleeping body in the engine is cheap, but it is not free** (laws review M2; the K8 lines of the four
  full runs). All asleep, the engine's step costs 0.12–0.17, 0.71–0.75, 0.75–0.79 and 0.75–0.92 µs for 1,
  100, 600 and 2 400 crates. With one walker awake among them it costs 2.25–2.50, 2.50–3.17, 4.17–4.79 and
  9.92–10.83 µs. The spike's own force pass, which visits each body, adds 0.00, 0.08, 0.71–0.79 and
  4.62–5.00 µs. So the cost
  GROWS a little with the count, and a pass that visits each body grows in line with it. The rule above
  stands for that reason: a body at rest is NOT in the engine, and no pass visits it. The designed tick is not
  measured yet (G-SCALE, step 1 and step 3).

REGISTERED hazards (the pinned 0.36.1):
- A body that is put in asleep and is then woken at once falls freely through its contacts until the solver
  holds it: a hull 51.5 mm in 5 ticks, a crate 201 mm in 10 ticks or more. The seam's two actions above avoid
  it.
- A new pose on a sleeping body can wake it (seen with clustering on: 52 mm; with clustering off the body
  stays asleep, because the engine ignores an equal pose). The seam does not set a pose again after the entry.
- A gate at step 3 holds both.

### 6.5 The engine's frame (MEASURED: K5; PROPOSED; question Q12)

PH2 left the frame open (its list "Not ruled here"). PROPOSED for a planet's realm: the realm's own frame, in
f64. At 6.4 × 10⁶ m from the centre an f64 step is 10⁻⁹ m. The planet's ground does not move in the planet's
own frame (B137), so the ground's colliders are fixed.

MEASURED (§15, K5): a box on a slope has the same hold angle, sliding acceleration, depth and creep at
6.4 × 10⁶ m from the origin and at the origin. Two readings differ between the frames:

| Reading | The realm's frame | A local origin | The tolerance |
|---|---|---|---|
| a resting box's speed | 1.4 × 10⁻⁸ m/s | 7 × 10⁻¹⁶ m/s | 0.977 mm/s (§6.4) |
| a cold stack's settle | 0.35 mm | 2.52 mm | — |

The spike's stated pass was "the same rest quality within a factor of two". These two readings FAIL that rule
(numerics review M7). Both are small against the tolerance, and the realm's frame is the better one on the
settle. The control with no rebuild shows the same difference, so the rebuild is not its cause. The verdict
stands on the absolute numbers: no local origin is needed in a planet's realm.

A star system is different. At the home planet's orbit (1.57 × 10¹¹ m) an f64 step is 3 × 10⁻⁵ m. A lone body
there steps on the tiered place (§3.3). Contact in a star system needs an engine world with a local anchor; it
comes later (§10).

### 6.6 The ground's collider (PROPOSED; PH9 item 3; question Q10)

**SL10 clause 5: the server collides on the shape that the client draws.** Revision 2 said "the shard builds
the same chunk with the same call". That left out the client's chain (code review M1,
`crates/client/src/chunks.rs`):

1. the client picks the solved field for the chunk: whole, rough, coarse, or none yet (`field_of`, :1868);
2. it samples the chunk's cells with that field (`sample_box_in`, :2060);
3. it seals each covered hollow as rock (`sealed_hollows`, :1948, client code today; 41 % of the ground's
   triangles are covered);
4. it draws the water's top and a floor where water stands (`top_of`, `extract_top`), and `extract` elsewhere;
5. it thins flat ground within 1/16 of a cell (B127: 6.25 cm at rung 0);
6. it draws the materials' own relief over the mesh near the eye (B178 Q12: at most 0.5 m; look only);
7. its body has the band of the artifact's head (B55).

**The conditions that make the promise true (each is OWED at step 3):**
- (a) Both hosts hold the same body words, with the head's band. The shard's ground body has the sea only
  today.
- (b) Both hosts hold the same artifact digest and the same fine tiles over the chunk's whole box. While a
  tile is in flight to a client, that client draws a coarser view, and a boot can stand off the drawn ground
  until the tile lands. REGISTERED: the same class as "a hull stood 82 m over the ground every client drew"
  (`stand.rs:20`); the loading rule of B86 bounds it.
- (c) The shard samples with the solved field, never without one.
- (d) ONE seal rule and ONE field pick, in a crate that both hosts link. The two functions MOVE out of the
  client crate (a move, not a copy: SL10 forbids a port). The seal does not move a surface triangle at rung 0
  (the hollows stand 8 m or more under the surface); it sets what is solid under the ground.
- (e) Water: the collider takes the floor. The water is the medium (§4.6).
- (f) A stated tolerance between the drawn ground and the collider: the thin pass's 6.25 cm, and the near-eye
  relief's 0.5 m (look only; a boot stands on the mesh, not on the drawn pebbles). REGISTERED with their
  rulings.
- (g) The collider is rung 0 everywhere. A client draws rung 0 only within about 435 m of its eye. A walker
  that another player sees from farther stands on that viewer's coarser rung. REGISTERED: the rungs hand over
  by the pixel, so the difference is about a pixel at that distance.
- (h) A byte gate. SL10 says that no drift is a measurement: the gate compares the shard's collider mesh with
  the client's built geometry before the thin pass, on each target.

**MEASURED (§15, K7a): one collider for a whole chunk is too large.** A chunk is 62 cells of 1 m. On the
recipe's raw relief a chunk column holds 14 000 to 26 000 triangles (the worst of 121 columns: 51 654). With
the edge fix the engine's mesh costs 0.27 to 0.46 µs and 261 bytes for each triangle. So a whole column costs
3.6 to 12.1 ms to build (the medians of the four full runs; the worst column: 23 ms) and 3.6 to 6.7 MB.

**So the collider is a TILE of the chunk's mesh.** The accepted walkthrough says "one collider per chunk per
realm" (V4 step 11). A tile amends that sentence, so it is question Q10.
- The shard builds a chunk's mesh once and keeps it as integers (209 to 388 KB a column; 8.4 to 10.3 ms to
  generate, off the tick thread).
- The engine receives square tiles of that mesh around each body that is near the ground. A 15.5 m tile costs
  100 to 236 µs and 136 to 228 KB (the worst: 2.0 ms). A 7.75 m tile costs 24 to 69 µs and 35 to 72 KB (the
  worst: 0.7 ms).
- Two walkers on one tile share it.
- A body that is near the ground is a reason to solve and keep the fine tiles under it, as a standing hull's
  kept patch is today. Until a finer tile lands, the body collides with the finest ground that the shard
  holds; when it lands, the ramp of §6.4 moves a body at rest with it.
- An edit changes the chunk's cells. The chunk's mesh and its tiles near bodies are built again (the game
  track's block record).

MEASURED (§15, K7c): a capsule walks at 1.4 m/s and at 6 m/s across tile edges and chunk edges with no kick
beyond the relief's own. At a chunk's seam the largest change of the upward speed in one tick is 0.011 m/s. The
path differs from the walk on one whole mesh by 1.6 mm at most with clustering off and by 14.2 mm with
clustering on. The edge fix is necessary: without it the same walk gets kicks of 0.29 m/s on this relief, and
1.6 to 1.9 m/s at a flat seam (K7b).

**Example.** A player walks on a ridge. The planet's shard holds four 15.5 m tiles around the player in the
engine, 0.5 to 0.9 MB. When the player walks on, new tiles enter ahead and old tiles leave behind.

**The other way: read the contact from the field directly.** It needs no mesh memory. It also means that we
write our own contact generation, which the owner questioned (PH2). MEASURED: a tile's cost is small (K7a). So
this design does not take the other way.

A height field shape cannot hold a dug tunnel. A voxel shape puts the boot on a 1 m staircase under a smooth
drawn surface. The voxel shape is the candidate for BUILT blocks (cells on a hull).

### 6.7 A fast body near the ground (the accepted rule of V4 step 11)

A hull that dives at 250 m/s moves 5 m a tick. At 7 000 m/s it moves 140 m a tick. The accepted walkthrough
rules this case, and this design keeps it:

> "A body is never stepped past the frontier of built chunks. If the frontier falls behind, that is a gate
> failure, never a silent tunnel." "The answer is not a clamp. The shard asks the crate for the surface along
> the segment analytically, cell by cell, builds no chunk, and builds the one chunk a contact lands in."

- **The query.** For a body under the column's highest ground (§6.3), the shard asks the generator for the
  surface along the body's swept path over the tick and the build lead. The query reads the field's cells
  along the path. It builds no chunk.
- **The build.** Where the path meets the surface, the shard asks for the tiles at that place. They are due at
  a stated tick: the ask's tick plus the lead.
- **The contact.** The engine resolves the contact on those true tiles. MEASURED (§15, K7d): the engine sweeps
  a fast body against a fixed mesh by itself. A 0.25 m ball, a crate and a 200 t hull dived at 250, 1 000,
  3 000 and 7 000 m/s, at 90°, 45° and 20°, 16 launches each; none passed through. The engine's "bullet" switch
  changes nothing here: it is for two moving bodies. Two conditions hold this result: the engine's speed clamp
  is lifted (§6.2), and the tiles exist.
- **A late tile.** If a tile is not in the engine at its due tick, the tick thread finishes it before the
  step. The tick is late, and G-FRONTIER counts it as a failure. No body is held alone, no body stops in clear
  air, and no body passes unbuilt ground.

Revision 2 put a coarse ROOF here: a collider at each column's highest ground for a body that outruns the
builds. A roof is a shape that no client draws, and it stops a body in clear air: the relief inside one 62 m
column is 37 to 131 m (laws review B2). The roof is removed. The column's highest ground stays only as the
"cannot touch" test.

**How deep a body dips at the touch (MEASURED by the numerics reviewer, `results_x7_clustering_off.txt`).**
The spike's own "through" test was weak, so the reviewer measured the depth of the deepest of 27 points of a
body under the ground at each tick's end: a ball 0.13 m, a crate 0.19 m (0.47 m with a spin of 60 rad/s), a
walker 0.12 m, a hull 1.21 m at 50 m/s, 1.39 m at 95 m/s, 1.19 m at 110 m/s and 0.85 m at 7 000 m/s. The
deepest cases are UNDER or just over the speed at which the engine starts to sweep a body (more than half its
least half-extent in a tick: 100 m/s for the hull). In the reviewer's three traced launches the hull comes back
out and ends at 0.000 m (`results_x7t_clustering_off.txt`). In the table of 16 launches the worst depth at a
run's last tick is 0.32 m (a hull at 50 m/s and 45°). REGISTERED: a 200 t hull that crashes at 50 to 110 m/s
is up to 1.4 m inside the ground at a tick's end, before the solver pushes it out. NOT measured: the steep
block, and clustering on.

**Example.** A pilot dives a hull at 3 000 m/s into a canyon on the home planet. The canyon's floor lies 100 m
under its rim. The shard's query follows the hull's path between the walls and finds the floor. The tiles of
the floor are in the engine at their due tick, before the hull arrives, and the hull hits the floor that the
pilot sees.

### 6.8 Things that the seed places (OWED at step 3; the work crosses two tracks)

- **Tree trunks.** The forest's placing law is in the generator crate (`vd_terrain::forest::trees_in`), but the
  shard cannot evaluate it today (code review M9, laws review M8): its inputs are in the client crate (the
  canopy field `vd_client::ecotone::Field`, the clump switch, the water filters). Those inputs must MOVE into a
  crate that both hosts link, under the float fence and HR5. Then the shard adds a capsule for each trunk.
- **Rocks and boulders.** Their placing law is in the client crate (`crates/client/src/rocks.rs`, 652 lines). It
  must move in the same way.
- **The move is more than a move.** The canopy law and the rocks' law are float code (`powf`, `ln`, `exp`;
  `ecotone.rs` has 3 191 lines), and the generator crate allows no library curve (the float fence). Two targets
  can differ in a float's last bits, and then a tree at its law's threshold stands on one host only. The roads
  were (question Q17): (a) the laws in the fenced integer form; (b) the shard computes the trunks and the rocks
  and ships each tile's list to the client (an SL6 ask); (c) both hosts run the float laws with a tolerance.
  RULED (PH-Q17): road (a). The integer form can move a tree or a rock at its threshold, so the forest's and the
  rocks' pictures are judged side by side by the owner (B71) before the move lands, before step 3.
- Until both moves land, a walker passes through a tree and a rock (REGISTERED interim, ends at step 3).
- Grass and decoration never collide (RULED: V4). The ruling does not name shrubs and ground plants.
  PROPOSED: they do not collide either.
- §14 names the track that does each move (question Q17).

### 6.9 Threads and the tick's budget

- Collider builds run on worker threads, as the artifact's builds do (`crates/bins/src/artifact_worker.rs`).
- **A tile is due at a stated tick** (code review m7). With threads the wall time decides when a tile is
  ready, and K2's "same bytes" would not hold in a running shard. So a tile enters the engine at its due tick
  and never earlier; a late tile is finished on the tick thread (§6.7). The suite uses the inline worker.
- The tick thread only inserts finished colliders and steps.
- The physics budget of a tick is a READING in the tuning struct, beside the tick's budget
  (`crates/bins/src/bin/shard.rs:672`). A tick over the budget is counted. The budget never holds, slows or
  stops a body (laws review m11).

---

## 7. The player's body (RULED: PH5, B143–B145)

- A capsule with mass. The body record states its facts (B145: human figures).
- Legs: they push only where the ground holds the push. The push cannot pass `μ·N` (`law.rs:180`, BUILT as
  arithmetic). Walk about 1.4 m/s, run about 6 m/s, about 3 m/s².
- A suit: it pushes anywhere. The login suit: cruise about 15 m/s, boost 500 m/s, about 50 m/s².
- No walk mode and no fly mode. The same law runs, and the ground decides whether the legs can push (B144).
- The body is a dynamic body. Other bodies can push it, and it can fall, slide and collide. No kinematic walker
  (B143).
- The stick is a fraction of the rating. The client sends the stick and predicts nothing.

**Upright (PROPOSED; laws review M9).** The body stays upright by an actuator of the body, as it walks by its
legs. The body record states an upright actuator with a rated torque: a fact, like the legs' figures. "Up" is
the reverse of the realm's effective pull at the body's place, from the injected field and frame terms. No code
assumes one "down" (ruling V4, 15.2). A hit that passes the rated torque tips the body over, by law.
- The rated torque is OWED from a published source on human balance, at step 3.
- Revision 2 proposed that the engine holds the capsule's tilt. That lock gives any torque and takes no
  reaction, and it needs a fixed "down". It is an exemption from the law. If step 3 needs it as a first slice,
  it is a REGISTERED interim with its end, and the owner sees it as a question (Q13).

**Example.** A hull's ramp hits a player at the shoulder. The hit's torque passes the body's rated torque, so
the player falls over. On the inner wall of a station that spins, the same body stands upright against the
centrifugal pull, because "up" comes from the station's own frame terms.

**Step 1 is larger than Revision 2 said (code review M11).** It changes, beside the law itself:
- the walker's whole path: `dot.rs`'s `walk`, the configured speed (35 test and harness files name
  `move_speed`, 7 name `walk_stick`, 4 name `walk_to`);
- the tools' eye: `VD_SPAWN_POSES` and `walk_to`. B144 ruled that the tools' eye wears a suit that an autopilot
  holds. No autopilot exists. PROPOSED: the autopilot is software that presses the stick through the client's
  input lane (HR6; B144: "no special path"). Step 1 builds it BEFORE it retires the kinematic eye, because every
  render stand and flight of the terrain track uses that eye;
- the tests that fly a driven hull (six test files of `vd-sim`, `hull_crossing_e2e`, two acceptance tests);
- the carrier of the body record and the suit record (D-31's trait, §11);
- the step's length in a realm whose time factor is not 1 (§5.4).

OWED questions, each at its step:
- The body's drag area and volume, from a published source (Hoerner 1965, to be read at source), at step 2.
- A step up onto a block. A capsule cannot climb a 1 m wall by friction. The answer is a jump and the suit, or
  a reach of the legs that the body record states. It comes with the blocks.

---

## 8. A hull on the ground (RULED in principle: PH4)

The parent calculates the hull's contact. For this the hull states what it is, on change.

**What the statement counts (laws review M4).** The centre of mass and the inertia count the hull's BUILT
STRUCTURE only. They never count an occupant or a loose thing, and they change only when the hull is rebuilt.
If they counted the crew, the statement would change when the crew walks, and it would tell the parent where the
crew's mass sits. SL2 forbids that. REGISTERED approximation: the crew's weight does not load the hull.

| Statement | Content | ESTIMATED size |
|---|---|---|
| centre of mass | 3 integers, in the hull's frame | 12–24 bytes |
| inertia | 6 integers (a symmetric tensor about the centre of mass) | 24–48 bytes |
| outer shape | the parent holds two sizes today (below) | 0 new bytes |

The sizes are ESTIMATED. PH4's condition holds: the measured size and the owner's final word come before
step 3 builds it.

**The interim shape.** The parent holds two sizes of a hull today (`crates/core/src/built.rs:111–112`): the
bound, which is "the slot it was sold, not the size of its hull" (:73–76), and the look, which is the drawn
size. PROPOSED interim: a hull collides as the box of its DRAWN size, because that is what a player sees
(SL10's sense). REGISTERED: until the block system states a true outer shape (landing legs, a ramp, a substance
for each face). The true shape is a later ask with its own measured size (A3).

**The stand at step 3 (code review M10).** A hull stands today with its belly 1 m over the highest ground under
a 5 × 3 footprint (§2). With the true contact that floor rule changes:
- STAYS: the ramp when the ground changes under a standing hull (B81 Q6), and the ground patches that a
  standing hull keeps. They become the rest rule's support events (§6.4).
- CHANGES: the floor. The hull's collider rests on the ground's collider.
- RETIRES: the standing book's own floor rule, when the true contact holds.
- NO DROP at the switch. PROPOSED: when the floor rule changes, each standing hull settles onto its true
  contact over the ruled ramp, once, as it does when a finer ground lands under it. A gate counts each standing
  hull that moves in any other way.

MEASURED (§15, K7e, K7f): one large flat collider on fine ground has a price. A 30 × 20 m face lies on 1 200
triangles. §6.2 gives the numbers and the options. The candidates for step 3: a hull's shape in pieces, the
hull's true outer shape (legs and pads touch few triangles), and the rest rule (a hull at rest costs nothing).

**Example.** A hull lands on one corner on a 20° slope. The planet's shard knows where the hull's built mass
sits. It tips the hull onto its belly by law, and friction holds it there. Ten players then run from the bow to
the stern. The hull's stated centre of mass does not move, and the planet's shard learns nothing about them.

---

## 9. The inside of a hull (RULED: PH3; the last step)

The parent states one vector down: the acceleration that the parent applied to the hull, WITHOUT the field's
pull and without the frame terms, in the hull's own frame. That is the hull's push, the air's force, the
buoyancy and the contact's force, per unit mass.

**The rate (corrected; laws review M1, code review M8).** The statement goes ON CHANGE, past a quantum that the
producer states, quantised in the drive's units, retained. That is the ruled shape of the planted arm (voxel
rulings S4-4: "on change, quantised in the drive's units, reliable like `ChildFacts`"; the arm's own text:
"never per tick").
- A hull at rest on the ground gets ONE statement: the ground's push, which is constant. Then it gets none.
- A hull under a changing force (a burn, an entry) gets a statement at each change past the quantum, at most
  one a tick. So the cost grows with the hulls that a force changes on, never with the parked hulls.
- Revision 2 said "each tick while it is not zero". That sent a row to each parked hull each tick, against its
  own "no tick touches them". The facts that the assistant put to the owner under PH3 also said "each tick"; the ruling's
  own sentence states no rate. The rulings file's corrections say so.
- The quantum is OWED at step 6, derived from the smallest acceleration that moves a floating crew member by
  one fine cell in a stated time. It is a numerical tolerance, named.

Inside the hull, the hull's shard moves its occupants with:
- the reverse of that vector;
- the terms of the hull's own turn about its centre of mass, from its told row;
- its own field (gravity blocks, later).

No leak: the vector says nothing about the planet's mass or place. One hop holds: a shuttle in a carrier's
hangar gets its own vector from the carrier.

**The fallback (RULED with PH3; laws review m4).** If R-20's gate shows that the crossing costs too much, the
hull derives the felt acceleration from the forces that it states itself, and it accepts the error near a
planet. Then a crew in a hull that stands on the ground does not feel the ground. So the fallback is a cure for
a cost fault only, and the gate's numbers come to the owner before anybody takes it.

**A late or missing statement (laws review m6).** The arm is reliable and retained, so the hull's shard holds
the last value. PROPOSED: it holds that value for a stated bound, then it says so and falls back. The bound is
OWED at step 6.

**The arm's own text changes at step 6 (code review M8, laws review m5).** The planted arm's doc says that the
content is "the push plus the parent's own gravity and drag" (`intershard.rs:618–619`). PH3's table needs the
vector WITHOUT the pull (a crew in orbit feels 0 g). §18 lists the sentence.

REGISTERED approximations:
- The hull does not know its parent's turn (one hop). A crew member who walks at 1.4 m/s inside a hull on the
  home planet misses a Coriolis term of 7 × 10⁻⁵ m/s².
- The parent's field differs across a hull's length (a tide). For a 100 m hull at the home planet's ground it
  is 3 × 10⁻⁴ m/s².
- Until step 6 the walker inside a hull stays today's kinematic dot.

R-20's gate stays: the crossing's bytes a tick and its tick cost with 1, 100 and 600 hulls.

**Example.** A hull burns its engine for ten seconds over the home planet and then coasts. The planet's shard
states the felt vector when the burn starts, at each change of the air's force during the burn, and when the
burn ends. During the coast in thin air it states nothing, and the crew floats.

---

## 10. The other realms under the same law

| Realm | What step 1's code does there | What it still needs |
|---|---|---|
| Star system | moves hulls, suits and loose things in the field of the star and its bodies | contact between bodies (docking, impacts): the engine with a local frame (§6.5), later |
| Hull, station | nothing before step 6 | the felt acceleration, its cells as ground |
| Galaxy | moves a hull with no field | the galaxy's field (REGISTERED) |
| Asteroid | nothing: its profile does not integrate its children today, and a drive that a hull sends to it is counted and dropped | the one law, when a feature puts a hull or a walker on an asteroid |
| Area | borrows its parent's functions through its told berth (V5) | its own design, later |

**Example.** A player in a suit leaves a hull in open space. The star system has no ground, so the legs give no
push. The suit alone moves the player. The code is the code that runs on the planet.

---

## 11. A crossing

- The body's facts cross unchanged (B144, HR2). OWED at step 1: their carrier. The `TransferableKind` trait
  does not exist yet (registry D-31), so the body record and the suit record cannot cross today.
- The record's motion crosses in OUR form, always (§5.3). The crossing code reads the record as it stands. No
  physics action comes first (SL4).
- The frame conversion keeps the speed and the spin (`vd_core::frame::transfer_motion`, BUILT; M-A).
- What the destination derives again from the record and from its own colliders: whether the body is near
  something, whether something touches it, and whether it rests. None of these crosses.

**The gap (code review M3; PROPOSED).** Today the destination advances a body over the crossing's gap by a
closed form with ZERO acceleration, while the source's side still pulls the frozen body. The two sides disagree
by `g × gap`. For a gap of four ticks that is 0.035 m/s at the home realm's bound and 0.79 m/s at the sea (an
example; the gap's true length is OWED a measurement). That is a step in speed at a crossing, and M-A forbids
it.
- PROPOSED: the record carries its tick. The destination advances the body from that tick to its own tick with
  ITS OWN law: the ordinary step of §5.1, once for each tick of the gap, through an injected function. The
  crossing code calls the function and cannot see into it, as it calls an injected motion function today. SL4
  holds. The body's own push is zero over the gap on both sides, as today (the source withholds a frozen
  child's drive).
- The advance is our own arithmetic onto the record's integer grids. It is NOT a re-step of an engine's state.
  Only the destination computes it, once, so no two hosts must agree on its bits. In vacuum it uses the five
  exact operations and gives the same bits on each target (§5.1); a realm's bound stands in vacuum.
- Until step 3 the ordinary step holds our own contact on the radial floor. So a walker that leaves a hull onto
  the ground does not sink in the gap. OWED at step 3: the gap for a body that arrives NEAR something. The
  engine cannot step one body alone. RULED by PH-Q6's condition (the crossing is seamless): each tick of the
  gap is the ordinary step plus a sweep of the body's shape along that tick's path against the destination's
  colliders; at the first touch the engine takes the body. No speed is lost. (Revision 3 proposed a straight
  sweep at the record's velocity, with `g × gap` lost once, 0.79 m/s for four ticks at the sea; the owner's
  condition refuses that loss.)
- The binding texts say "a closed form, NEVER a physics re-step" (§18 lists them). Their stated reason is that
  an engine's step "is not cross-binary deterministic". An exact closed form exists only with no drag and no
  turning frame. So this is a QUESTION (Q6, before step 1).
- The other road keeps the texts' letter: today's closed form with the destination's acceleration at the
  record's state, held constant over the gap. The code's own comment planned that road ("same primitive,
  non-zero accel", `transient.rs:239–240`). ESTIMATED: for a gap of four ticks in vacuum it differs from the
  ordinary step by less than 2 µm. The difference grows with the cube of the gap, and in dense air at entry
  speed it reaches centimetres. It is a second integrator beside the step.

**No ghost collider (PROPOSED; code review M13; question Q16).** A body collides only with the things of the
realm that contains it: the ground, the realm's other occupants, and the outer shapes of the realm's children.
So the engine holds no ghost of a body from another realm. SL2 already forbids the other way: a ghost that
collides is an occupant's pose inside another realm's simulation. PLAN's phase P5 names "ghost kinematic
colliders"; §18 lists that text.

G-SEAM: no step in speed at a crossing beyond the gap's own integration error, and no step in acceleration
beyond the registered differences (the star's tide, the moons' pull, the quadrupole part of §4.2).

REGISTERED risks:
- The seam at a hull's door. A walker steps from the planet's ground onto the hull's ramp and then into the
  hull's cells. Two shards hold one floor there. Step 6 measures it. Its limit is SL2: the cure can never be a
  shared pose.
- The space under a hull's belly, with a true outer shape (A3). That space is inside the hull's bound and
  outside its shell. The containment test and the ground under the belly need one owner. It is a question for
  the block system's step.

---

## 12. Data asks (SL6: each waits for the owner's word, with its measured size; question Q15)

SL6 asks four things for each datum: what, from which realm to which, why the receiver cannot compute it, and
what the game loses without it.

**A0 — the body's record at a crossing.** RULED in principle (PH2: "a crossing carries our record of a body";
B144, B145). OWED before step 1 ends: the carrier (D-31) and its measured size.
- What: place, velocity, attitude and spin on the record's grids; the body record and the suit record.
- From → to: the source realm's shard → the destination realm's shard, inside the transfer.
- Why the receiver cannot compute it: it never held the body.
- Without it: a body arrives with no spin, and with f64 fields (today's `StampedPose`).

**A1 — a hull's centre of mass and inertia.** Agreed in principle (PH4). OWED before step 3: the measured size
and the owner's final word.
- What: 9 integers, for the built structure only (§8). On change: only when the hull is rebuilt.
- From → to: the hull's realm → its parent.
- Why the parent cannot compute it: the parent does not see the hull's cells (HR1).
- Without it: the parent takes each hull as a uniform box. A hull then tips about the wrong point.

**A3 — a hull's true outer shape, with a substance for each face.** Agreed in principle (PH4). OWED with the
block system: the form, the measured size and the owner's word.
- From → to: the hull's realm → its parent, on change.
- Why the parent cannot compute it: the parent does not see the hull's cells.
- Without it: the interim box of §8. A hull with legs lands on its box; each pair has rock's friction; the box
  has the measured price of §6.2.

**A6 — the felt acceleration.** The rule is RULED (PH3). The arm is planted. OWED at step 6: R-20's cost gate.
- What: one vector, on change past a quantum (§9).
- From → to: a parent → each of its children that holds occupants.
- Why the child cannot compute it: only the parent calculates the air's force and the contact's force on the
  hull (PH1).
- Without it: the fallback of §9. A crew in a parked hull does not feel the ground.

**Withdrawn after the laws review (M3):**
- A2, a hull's volume up. The parent computes the volume from the shape that it holds (§4.6). R-21 stays.
- A4, an air force table up. The parent computes the air's force from the outer shape (§4.8).
- A5, a medium sample down. The movement contract's sentence stands (§4.8).

No row carries an occupant's pose. Each row is one hop.

---

## 13. The gates: known answers

Each gate compares a run with a known answer. A known answer is a closed form. Where no closed form exists, it
is the same step at 1/64 tick, and the row says so.

The rules for each gate:
- The expected value comes from `G·M` and the place's own radius, never from the charter's 9.818 m/s² (§4.1).
- The tolerance is stated BEFORE the run. It comes from the fine cell, from the step's order, or from the owner
  (question Q14). A tolerance that follows a failed run is the owner's word (B38 item 4).
- Each gate runs at the tick and at half the tick (G-STEP).
- The examples use the home planet's numbers (CHECKED: `docs/investigation/2026-12-11/gates_check.py`).

| Gate | Step | The known answer | Example with the home planet's numbers |
|---|---|---|---|
| G-FALL | 1 | `t = √(2h/g_eff)`, with `g_eff` at the place | 100 m onto the sea at the equator: 4.496 s with today's fold (`g_eff` 9.893 m/s²), 4.497 s with the field of Q2 (9.891 m/s²) |
| G-CORIOLIS | 1 | eastward drift `(2/3)·Ω·cos φ·√(2h³/g_eff)` | 100 m at the equator: 7.26 mm |
| G-ORBIT | 1 | with the field of Q2: the energy with `V₂` holds; the plane turns at `−(3/2)·n·J₂·(r₀/p)²·cos i`; the perigee turns at `(3/4)·n·J₂·(r₀/p)²·(5cos²i − 1)` | perigee 400 km, eccentricity 0.1, 45°: the plane +0.468° and the perigee −0.496° in 86 400 s |
| G-HOVER | 1 | a push equal to the reverse of the effective pull holds the height | the tools' eye in its suit (B144) |
| G-STEP | each | the error falls by 4 at half the tick (second order) | one orbit turn: 7.3 mm and 1.8 mm (MEASURED, L1) |
| G-SEAM | 1 | no step in speed beyond the gap's own integration error; a step in acceleration at most the sum of the registered differences | the list below |
| G-SCALE | 1, 3 | the DESIGNED tick: bodies at rest cost nothing | 600 and 2 400 hulls at rest; 600 hulls in orbit |
| G-TERMINAL | 2 | `v = √(2·m·g_eff/(ρ·C_d·A))` | 90 kg, `C_d·A` = 0.60 m², 1.186 kg/m³: 50.0 m/s at the sea |
| G-ENTRY | 2, 5 | part 1, the drag law alone: Allen and Eggers 1958, peak `v²·sin γ/(2·e·H)` at the speed `v/√e`. Part 2, the whole law: the same step at 1/64 tick | 7 000 m/s, 45°, `H` 6 023 m: 1 058 m/s² at 4 246 m/s |
| G-COULOMB | 3 | hold under `atan μ`; over it `g_eff·(sin θ − μ·cos θ)` along the fall line; no sideways force on a body that slides without spin | 0.85: 40.36°; 1.05 m/s² at 45° |
| G-BOUNCE | 3 | rebound height `e²·h` | after the sources for `e` (§4.7) |
| G-HANDOVER | 3 | §5.3: a free body in the engine follows our own step | MEASURED for entry (a): 2 × 10⁻⁸ m after 10 s |
| G-REBUILD | 3 | §6.4: what a rebuild of the engine's world moves, against a world that no rebuild touched | MEASURED: 0 mm at rest; a dip of 2.5 mm and an end offset of 0.36 to 0.61 mm after a wake |
| G-FRONTIER | 3 | V4 step 11: no body is stepped past the built ground; the count of late tiles is zero | dives at 250, 3 000 and 7 000 m/s into relief |
| G-COLLIDER | 3 | SL10: the shard's collider mesh equals the client's built geometry before the thin pass, byte for byte | each target |
| G-ARCHIMEDES | 4 | a floating box sits at the depth `m/(ρ·A)` | the 200 t hull of §4.6: 0.325 m |
| G-IDENTICAL (HR4) | each | one fixture passes on two shard kinds | the list below |

**Notes.**

- **G-FALL.** Equal readings at the tick and at half the tick show nothing here: the split step is exact in a
  uniform field (numerics review, minor 11). So G-FALL gates the field and the frame terms, and G-STEP reads the
  orbit and the entry.
- **G-CORIOLIS.** A test of this form exists (`crates/sim/src/stub/drive.rs:1083`, 3 %). It runs at a 1 ms step
  with Earth's turn rate and its own radius, and no code holds the gate's name. Step 1 runs it at the game's
  tick with the injected turn rate. Revision 2's form had no `cos φ`; it held on the equator only.
- **G-ORBIT.** The case is inclined and eccentric: an equatorial orbit cannot read the plane's rate. The run
  covers N turns, and its tolerance grows with N: with "half to even" the rounding moves the place by 7 to 10 m
  in 256 turns, and the step's own error is 1.87 m there (§5.1). If the owner keeps today's fold (Q2), the gate
  reads the period and the radius only, and the energy's change stays a REGISTERED defect.
- **G-TERMINAL.** The figure depends on the body record's own mass and drag area (OWED from a source, §7) and
  on the air's density at the place. A skydiver's commonly quoted 54 m/s holds for the thinner air near 1.7 km.
- **G-ENTRY.** The closed form holds for the drag law alone: no pull, flat ground, an air of one scale height.
  With the pull the peak is 3.4 % to 6.8 % higher (MEASURED by the numerics reviewer,
  `reviews/numerics_scripts/orbit2.py`: a start at 80 km and at 120 km, 150 and 2 000 kg/m²). So part 1 runs
  the law's fixture with an injected air and no field. That is a fixture's injected function, not a second
  world (SL5). Part 2 compares the whole law with the same step at 1/64 tick. Revision 2 said "less than 1 %",
  and it gave a 5° reading of 13.5 g with no speed. Both are withdrawn. The 13.5 g holds for 7 690 m/s and
  Earth's scale height of 7 160 m; at 7 000 m/s that air gives 11.2 g. The home planet's upper air has a scale
  height of 6 023 m (§4.3), and there the form gives 16.0 g at 7 690 m/s and 13.3 g at 7 000 m/s.
- **G-COULOMB.** The gate states the footprint and the heading of each case: a square crate on the fall line; a
  6 × 4 m box turned 30°; a hull's interim box turned 30°. Each case runs on one flat collider and on a tile
  mesh, on the grid's lines and on a grid turned 15°. MEASURED today (§6.2): the first stated pass (the
  acceleration within 2 %) FAILED on a mesh with clustering off, and the friction's direction is 4° to 6° off
  for a turned box on each collider. The pass numbers are the owner's (question Q9).
- **G-HANDOVER.** Three parts. (1) A free body in the engine: its place stays within one fine cell of our own
  step after 300 s, in K6's three cases, with the attitude and the spin of a body that tumbles. (2) The tick at
  which a contact starts or ends: the error of the speed is at most `|a|·dt/2`, once. (3) A crate that tumbles
  down a slope and touches and leaves in turn. Parts 2 and 3 are OWED a measurement. If entry (c) of §5.3 is
  taken: `|δv| ≤ ((n−1)/(2n))·dt·|Δa|` over a stated time.
- **G-REBUILD** replaces Revision 2's G-RESTORE. No stored row exists, so no restore of a path exists (§3.3).
  The gate holds what a rebuild of the engine's world costs: a body at rest that enters asleep does not move
  (the seam's two actions, §6.4); after a wake, the dip and the end offset; an awake body in contact, its slip
  at each rebuild; the two registered hazards of §6.4 do not occur.
- **G-SEAM.** The registered differences at the home realm's bound: the star's tide, 1.97 × 10⁻⁶ m/s²; the
  quadrupole's rest, at most 7.3 × 10⁻⁶ m/s² (with Q2; the fold's 8.8 × 10⁻³ m/s² if the fold stays); the two
  `G·M`, 2.9 × 10⁻⁵ to 4.4 × 10⁻⁵ m/s² until the cure of Q5; the moons' pull, OWED a number at step 1.
- **G-SCALE.** It measures the designed tick, not the spike's: our own code, the near lookups, the wake events
  and the told rows. At rest: the tick with 600 hulls and with 2 400 hulls at rest costs what the tick with
  none costs, within the reading's noise (the noise is stated before the run). In motion: the cost with 600
  hulls in orbit is reported; it grows with the count (the registered debt, §16).
- **G-IDENTICAL.** One fixture on two shard kinds at EACH step (laws review M7): step 1, the law with an
  injected field and frame (a planet, a star system); step 2, an injected medium; step 3, an injected ground
  and the engine; step 4, an injected water; step 5, an injected medium with attitude; step 6, a planet and a
  hull.
- **The engine's settings (§6.2).** A gate holds each one: G-FRONTIER's dives and a spin case hold the two
  lifted clamps; G-COULOMB holds the force entry and the friction model; a walk across tile edges (K7c's case,
  with a stated largest change of the upward speed) holds the edge fix; G-REBUILD holds the rest rule.

---

## 14. The order (RULED: PH6, the planet first; PH7, each step merges into `perf` on the owner's word)

| Step | Content | Before it starts | Gates | What the owner sees |
|---|---|---|---|---|
| 0 | this design with reviews; the spike | — | go or no-go for rapier (Q1) | the numbers |
| 1 | every body of the planet realm under the one law: the record's form in memory (§3.3); the split step (§5.1); one `G·M` (Q5); the level field (Q2); rest as a derived state (§6.4); the walker's body with legs and suit; loose things; the carrier of the body record at a crossing and the gap's law (§11); the autopilot and the tools' eye (§7); the source scan that fences the crossing code (§6.2) | the answers to Q2 to Q6 and Q11; B142's owed gates, on the owner's word | G-FALL, G-CORIOLIS, G-ORBIT, G-HOVER, G-STEP, G-SEAM, G-SCALE, G-IDENTICAL | a player and a hull fall by law; a parked hull with no support falls; an orbit holds its energy |
| 2 | the air: the column on the sea's datum, the wind and its profile, drag on the speed through the air, buoyancy in air (the parent computes the volume) | the answers to Q7, Q8 and Q18; the wind profile's move (Q17) | G-TERMINAL, G-ENTRY part 1, G-IDENTICAL | a fall reaches its terminal speed; the air brakes a hull that enters; the wind carries a hull |
| 3 | the true ground contact and the engine. FIRST ACTION: the measurement inside the workspace (§6.1). Then the wrapper crate and the seam; the tiles; the near rule and the index of movers; the hand-over; rest with the engine; the stand's change (§8); tree trunks and rocks (§6.8); players collide; hulls land and tip | the answer to Q1; A1's measured size and the owner's final word (PH4); the answers to Q9, Q10, Q12 and Q13, each with step 3's own measurement where §17 says so; the road of Q17 | G-COULOMB, G-BOUNCE, G-HANDOVER, G-REBUILD, G-FRONTIER, G-COLLIDER, G-SCALE, G-IDENTICAL | a player cannot stand on a 45° slope; a hull lands, slides and tips by law; a player walks into a tree |
| 4 | water: buoyancy, drag, the river's current | the sea's density by law; the terrain track's water volume | G-ARCHIMEDES, G-IDENTICAL | a hull floats; a river carries it |
| 5 | air forces by attitude (the parent sums them over the hull's shape), torque and stability; entry heat's law | the hull's shape: the interim box, or A3 with the block system | published lift and stability cases; G-ENTRY part 2; G-IDENTICAL | a winged hull glides |
| 6 | the inside of a hull: the felt acceleration, the hull's own turn, its cells as ground | R-20's gate numbers; the quantum (§9) | G-IDENTICAL on a planet and in a hull; R-20's cost gate | the crew stands in a parked hull and floats in orbit |
| later | contact in the star system, the galaxy's field, Areas, the asteroid's realm | | | |

**Gates that §13 and this table state apart.** G-STEP is a rule for each gate at each step (§13: each gate
runs at the tick and at half the tick); the table names it at step 1 only. Two gates of this table have no row
in §13. Step 5's published lift and stability cases are OWED with step 5's own design: the cases and their
sources. R-20's cost gate is stated in §9: the crossing's bytes a tick and its tick cost with 1, 100 and 600
hulls.

Before step 3 the contact is today's rule: a radial floor with rock friction (REGISTERED: uphill costs nothing
until step 3).

**Work that crosses the two tracks (laws review m7; question Q17).** PH7 gives the physics its own worktree.
Four pieces of step 2 and step 3 change code of the terrain track:
- the wind's profile moves out of the client's render crate (step 2);
- the field pick and the seal rule move out of the client crate (step 3, §6.6 condition (d));
- the trees' inputs and the rocks' placing law move out of the client crates (step 3, §6.8);
- the tools' eye changes for each render stand and each flight (step 1, §7).

PROPOSED: the physics track does each move as its own change, with no change of behaviour: the client's
pictures and pins do not move, and a byte gate shows it. Each change merges into `perf` on the owner's word,
before the step that needs it. The trees' and the rocks' laws are float code, so their move has three roads
(§6.8); the choice is question Q17. Both tracks change the wire's version numbers and the registry; the physics
branch takes `perf`'s new commits before each merge.

**B142's owed gates (laws review m16).** Step 1 builds on the star system's physics (registry D-SPIN-1, its
step 5). Its gates did not run (B142: "after step 5"). They run on the owner's word, before step 1's own gates
are judged.

**B74 holds at each step:** no suite, gate or coverage run starts without the owner's word.

---

## 15. The spike (step 0)

A standalone crate outside the workspace: `docs/design/spikes/physics-rapier/`. It changes no game code and no
workspace file. It reads the generator crate for real chunk meshes. `RESULTS.md` in that folder names each
results file, its build and its command.

**Two builds.** The first runs had the engine's `enhanced-determinism` feature. The code review found what that
feature does to the workspace's `glam` (§6.1). The spike's default build is now WITHOUT the feature (the cargo
feature `engine-determinism` turns it on), and each case ran again. Each verdict and each physics reading is
equal between the two builds, except ONE reading for each clustering setting (K2's row below). The times are
NOT equal. The machine's load average was 12 to 61 at the ends of the four full runs, and a mesh build took up
to 1.7 times as long in the two runs with the feature. So each time in this design is the range over the four
full runs.

**Its ground is the recipe's own relief (`vd_terrain::sample_box(body, None, key)` and `vd_terrain::extract`),
not the solved ground.** The mesh's structure is the real one: surface nets over 1 m cells in a 62-cell chunk.
The recipe's raw relief is rough: in 121 chunk columns the relief inside one 62 m column is 37 to 131 m, and
37 % of the triangles face the planet's centre. Those are the roofs of hollows under the ground; the client
seals them, and today's ground has no overhang (code review M1). The solved ground is smoother at the metre
scale. So the spike's mesh costs are the upper side, and its friction numbers come from flat, regular meshes
only.

The questions, and the pass numbers that were stated BEFORE the run:

| # | Question | Method | Pass |
|---|---|---|---|
| K1 | Does the pinned engine build beside our tree? | `rapier3d-f64 =0.36.1`, Rust 1.97.1 | it builds; the added crates and the build time reported |
| K2 | Do the same inputs give the same record bytes? | one scene twice in one process, and in two processes | zero differing bytes |
| K3 | What does a rebuild from our record cost? | a 200 t box, a stack of five crates and a capsule at rest on chunk ground; the engine's world dropped and built again from the rounded record | a body at rest shifts at most one fine cell (0.98 mm) for each rebuild, with no growth over 100 rebuilds; the stack stands |
| K4 | How do the world's forces enter the engine? | (a) a velocity change before the step, (b) a force; a box on a tilted plane | it holds under `atan μ` and slides over it, the angle within 0.5°; the sliding acceleration within 2 % of `g·(sin θ − μ·cos θ)`; a resting body's speed under 1 mm/s |
| K5 | Which frame for the engine's world? | the rest scene at the origin and at 6.4 × 10⁶ m | the same rest quality within a factor of two; if not, local origins |
| K6 | Is the hand-over seamless? | one body under the same forces, inside the engine and outside it, switched in mid-flight both ways | no step in velocity beyond rounding; the path difference reported |
| K7 | What does a triangle mesh for each chunk cost? | real chunks: generation, extraction and mesh build time, bytes; a capsule's walk across chunk edges; a 250 m/s dive at a ridge | mesh build at most 1 ms a chunk beside the extraction; no vertical kick over one fine cell a tick at a chunk's edge; no tunnel |
| K8 | Do resting bodies cost tick time? | 1, 100, 600 and 2 400 boxes at rest; then one capsule beside them | the tick cost does not grow with the count of resting bodies |

Dropped from September's list: its S16 and S17 (the ground as a moving kinematic set). B137 made the ground
fixed in the planet's own frame. Its S8 (snapshot and restore) became K3.

**The results (MEASURED, 2026-12-11).** The program: `docs/design/spikes/physics-rapier/src/main.rs`. Each run
lifts the engine's two clamps. The machine: Apple M4 Pro, 14 cores, with other work on it. So each time is a
reading, not a bound.

| # | Verdict against the stated pass | The numbers |
|---|---|---|
| K1 | PASS outside the workspace. NOT measured inside it | It builds on Rust 1.97.1 (a cold build with the generator crate: 24 s, and 22.7 s for the reviewer's copy). 47 third-party crates compile (serde's three not counted). 13 names are new to the workspace's lock (§6.1). Its `glam` is the workspace's 0.33.12; the lock also gains three older `glam` versions as optional edges of `nalgebra`, which no target compiles. |
| K2 | PASS on one machine, in both builds | A hull, 40 tumbling crates and a walker on real relief, 600 ticks: the same state bits and the same record bytes twice in one process and in other processes (the reviewer ran four). The hashes are EQUAL between the build with the feature and the build without it. The one reading that differs between the builds: a hull's 10 s slide at 40.8° on a mesh (9 637.8 mm with the feature and 9 576.9 mm without, clustering off; 6 417.5 mm and 5 862.6 mm, clustering on). NOT measured: a second machine or target. |
| K3 | at rest: PASS, true by construction. Awake: FAIL on "no growth" | A body at rest that enters asleep: 0.000000 mm (the bench gives it no force and the engine sets its velocity to zero). At the wake: a dip of 2.5 mm, and an end offset of 0.36 to 0.61 mm. A stack that is awake at each rebuild, on a flat pad: 0.004 mm under the strict rest rule; 12.4 mm with the rounded record, and 20.4 mm (the realm's frame) to 23.2 mm (a local origin) with the unrounded state, in one rebuild under the engine's default rule; the total after 100 rebuilds is at most 4.52 mm, and the stack stands. A 1 t box that is awake at each rebuild, on real ground: 0.07 mm at EACH rebuild, the same way (1.39 mm after 20); 0.51 mm with clustering on. The record's rounding: no effect (0.352 mm against 0.349 mm). |
| K4 | force entry: PASS on one flat collider for a body along its motion; FAIL in direction for a turned footprint that is not square; FAIL on a mesh with clustering off. Velocity entry: FAIL. "Coulomb" model: FAIL | One flat collider, force entry: a crate and a 200 t hull start to slide at 40.4° (the law: 40.36°; the scan's step is 0.1°); the acceleration at 42°, 45° and 60° is within 0.01 %; the resting speed is 1.4 × 10⁻⁸ and 2.7 × 10⁻⁸ m/s. The direction: §6.2 item 1. Mesh, clustering on: 40.4°; the acceleration within 1.6 % at 42° and 0.3 % at 45°. Mesh, clustering off: 40.0°; the acceleration 19 % to 21 % high at 42°, 6 % to 11 % at 45°, 0.7 % to 2 % at 60°; §6.2 item 2 has the wider set. Velocity entry: the crate slides at the scan's first angle (39.0°) and 208 % too fast at 42°. "Coulomb" model: the hull 119 % too fast at 42°. |
| K5 | FAIL against the stated rule on two readings; both are small | §6.5. The verdict stands on the absolute numbers: a planet's realm needs no local origin. |
| K6 | entry (a): equal to rounding. Entry (c): PASS on the stated rule, and its gap grows with the time. Entry (b): 0.13 to 0.28 m | §5.3. |
| K7 | whole-chunk mesh: FAIL (cost). Tiles: PASS. Walk: PASS. Dive: no body passed through | §6.6 and §6.7. A whole chunk column's mesh: 3.6 to 12.1 ms and 3.6 to 6.7 MB against the stated 1 ms. A 7.75 m tile: 24 to 69 µs (the worst 0.7 ms). The walk: the largest change of the upward speed in one tick is 0.048 m/s at 6 m/s on one whole mesh too (the relief's own), and 0.011 m/s at a chunk's seam. The dive: 0 of 16 launches passed through, in each of 72 cases; the spike's own test was weak, and the reviewer's depth measure confirms the result (§6.7). |
| K7e, K7f | found | One 30 × 20 m face on 1 200 triangles: with clustering on it shakes at 0.13 to 0.14 m/s, at each of four places on the mesh; with clustering off it rests and a step costs 2.0 to 2.8 ms. Faces up to 16 × 16 m rest with clustering on. §6.2 item 3. |
| K8 | FAIL on the letter of the stated pass: the cost grows a little with the count | All asleep: 0.12 to 0.17, 0.71 to 0.75, 0.75 to 0.79 and 0.75 to 0.92 µs a step for 1, 100, 600 and 2 400 crates. One walker awake among them: 2.25 to 2.50, 2.50 to 3.17, 4.17 to 4.79 and 9.92 to 10.83 µs. The bench's own pass over each body adds up to 5.0 µs at 2 400. A crate holds 1.7 to 2.0 KB. The designed case (a body at rest is NOT in the engine) is not measured. §6.4. |
| L1 (our own step, no engine) | PASS for one turn; the rounding rule changed after the review | G-FALL 100 m: 4.5143 s at the tick and at half the tick (the closed form: 4.5143 s, with the spike's own radius). G-ORBIT 400 km, one turn: 7.3 mm off the closed form at the tick and 1.8 mm at half the tick (second order); the energy holds to 1.4 × 10⁻¹³; with the spike's rounding at each tick 16.7 mm. Over 256 turns: §5.1's table (the reviewer's C programs). L1 runs with the point mass alone; no run tests the field of §4.2 inside the spike. |
| the clamps | found | The engine's defaults change 7 000 m/s into 400.0 m/s and 100 rad/s into 39.27 rad/s in one step. With both clamps lifted: 7 000.0 m/s and 100.00 rad/s. |
| x4, x7, x7t (the numerics reviewer's cases; now in the spike's program) | found | The friction's direction on one flat collider; the friction on a mesh by cell size and by the grid's direction; the depth of a fast body under the ground. §6.2 and §6.7. |

Two constants of the spike differ from the game's: its radius is 6 371 200 m (the game's stated radius is
6 370 747 m), so its `G·M` is 0.014 % high; and in K4 the reading "39.0°" means "at or under the scan's first
angle". No verdict moves.

**The verdict: GO for rapier (PROPOSED; question Q1).** The reasons:
- The engine resolves contact, stacks and rest at the quality that the game needs: a stack of crates stands, a
  hull rests, a walker crosses tile edges with no kick, and no fast body passes through a mesh.
- Each failure above is bounded, measured and registered, and the design changed where a failure demanded it.
- The other roads cost more (§6.1).

The GO does not cover three things:
- the friction choices (clustering, the tolerance): question Q9, after step 3's measurement on the solved
  ground;
- the friction's direction for a turned footprint (§6.2 item 1): REGISTERED, with its options in §16;
- the build inside the workspace: step 3's first action can stop the step (§6.1).

**What the spike changed in the design:**
1. The world's forces enter the engine as a force for a body that something touches (§5.2).
2. A body in the engine that nothing touches keeps our own step; no conversion and no bit exist (§5.3).
3. Both of the engine's clamps are lifted; the edge fix is on (§6.2).
4. Rest is a rule of its own with two numbers; a body at rest is outside the engine and enters it asleep (§6.4).
5. The ground's collider is a tile of the chunk's mesh, not the whole chunk (§6.6).
6. One large flat face on fine ground has a measured price (§6.2, §8).
7. The record rounds half to even (§5.1).

**What nobody measured:**
- the solved ground: the collider's cost, and ANY friction on real relief;
- the cause of the low friction on several contact groups (OPEN);
- a second machine or target for K2 (the cross-binary half of the old SPIKE-6a);
- the build inside the workspace, and the engine's speed in the dev profile;
- joints, wheels and a hull's true outer shape; a hull of pieces on real relief;
- many awake bodies on a mesh at once; the tick's whole budget with tile builds on worker threads;
- the hand-over in a running shard: the tick at which a contact starts or ends, and a tumbling body's attitude
  and spin;
- the depth measure on the steep block, and with clustering on;
- tree trunks and rocks;
- the designed tick of G-SCALE.

---

## 16. Registered approximations and risks

Each row has its size and the event that ends it. D-PHYS-1 in the registry holds the same list.

**The world's laws.**

| # | What | Size | It ends when |
|---|---|---|---|
| 1 | The star's tide inside a planet's realm | 1.97 × 10⁻⁶ m/s² at the home realm's bound | it stays; G-SEAM counts it |
| 2 | The moons' pull inside the planet's realm | OWED a number at step 1 | it stays; G-SEAM counts it |
| 3 | The quadrupole's rest at the bound (with Q2): the star system reads the planet as a point mass | at most 7.3 × 10⁻⁶ m/s² | the star system's field for a planet takes the same part (later; the level's radius is then an SL6 ask) |
| 4 | Today's fold (if Q2 keeps it): no orbit keeps its energy, and the acceleration steps at the bound | 8.8 × 10⁻³ m/s² at the bound | Q2 |
| 5 | Two `G·M` for one planet | 2.9 × 10⁻⁵ to 4.4 × 10⁻⁵ m/s² at the bound | step 1 (Q5) |
| 6 | The pull and the ground use two radii | 9.897 m/s² at the sea against the charter's 9.818 | a generator change makes the two radii one (the terrain track's; not proposed here) |
| 7 | The air column reads the charter's gravity word | the scale height 0.8 % large | with row 6 |
| 8 | The pull under the ground is the point mass law | 0.32 % at 10 km of depth | a feature digs deep enough to read it |
| 9 | One temperature above the tropopause | — | a feature flies there long enough to read it; the owed law is the upper air's heating by the star |
| 10 | `c_p` assumes a diatomic gas on each body | — | the climate gets a law for each body's gas |
| 11 | The wind's profile needs a roughness length over bare ground and over the sea | — | step 2, with sources |
| 12 | The sea has no current and no tide; the waves are look only (B106) | no wave moves a hull | the water's laws (ruling W3 requires the current) |
| 13 | The physical air under the sea level is denser than the drawn air (B26 rules the drawn air) | 1.8 times at 7 km under the sea level | Q7 |
| 14 | Byerlee's 0.85 for EVERY pair of substances | — | the ground's substances reach the shard, and A3 states a hull's faces |
| 15 | No bounce | — | step 3, with sources |
| 16 | The contact's normal is the radial; uphill costs nothing | — | step 3 |
| 17 | A hull collides as the box of its drawn size; its buoyancy volume is that box | — | A3, with the block system |
| 18 | The crew's weight does not load the hull (SL2) | — | it stays |
| 19 | Inside a hull the parent's turn and the parent's tide are not felt (one hop) | 7 × 10⁻⁵ and 3 × 10⁻⁴ m/s² | it stays |
| 20 | The walker inside a hull is a kinematic dot | — | step 6 |
| 21 | A walker passes through a tree and a rock | — | step 3, after the moves of §6.8 |

**The drawn ground and the collider.**

| # | What | Size | It ends when |
|---|---|---|---|
| 22 | The thin pass moves flat drawn ground | 6.25 cm at rung 0 | it stays (B127) |
| 23 | The near-eye relief is look only | at most 0.5 m | it stays (B178 Q12) |
| 24 | A client draws rung 0 only near its eye; a far viewer sees a walker on a coarser rung | about a pixel at that distance | it stays |
| 25 | A fine tile in flight to a client: a boot stands off the drawn ground until the tile lands | the difference between two levels | B86's loading rule bounds it |
| 26 | A 16 m tile takes many seconds to solve; a fast body low over new ground collides with the finest ground that the shard holds | — | D-SOLVE-SPEED |
| 27 | The collider's cost on the solved ground is not measured | the spike's relief is the upper side | step 3 |

**The engine (the pinned 0.36.1 and `parry3d-f64 0.31.1`).**

| # | What | Size | It ends when |
|---|---|---|---|
| 28 | A body that something touches follows a first-order path | — | it stays |
| 29 | The friction's direction for a footprint that is not square, turned to its motion | 4° to 6°; a hull leaves its line by about 4 m in a 54 m skid | OPEN. The options for step 3: a later engine version that cures it, a patch of the tangent solve in a vendored copy, or footprints of square pieces. Step 3 measures the true shape first |
| 30 | Friction is low on a mesh with several contact groups | 0.3 % to 2.3 % with clustering off | Q9 |
| 31 | One face over 16 m shakes with clustering on | 0.13 to 0.14 m/s for a 30 × 20 m face | Q9 |
| 32 | A heavy body dips into the ground at a speed near or under the engine's sweep limit | a 200 t hull: up to 1.4 m at a tick's end, at 50 to 110 m/s | OWED a measurement at step 3 (a sweep for such a body) |
| 33 | A body that is awake at a rebuild slips | 0.07 mm; 0.51 mm with clustering on | it stays; G-REBUILD holds it |
| 34 | Two hazards at an entry asleep (§6.4) | 51.5 mm and 201 mm of fall | the seam's two actions; a gate at step 3 |
| 35 | The spike's findings belong to the pins. Rapier's API changed in 0.32 and 0.35 | — | the spike runs again before each upgrade of a pin |

**Cost and process.**

| # | What | It ends when |
|---|---|---|
| 36 | SL9 debt: each body that moves is stepped each tick. The registry holds the same walk for the star system's placement writer (`DEFERRED.md`, D-SPIN-1: "to be measured on a system with many children and cured by interest before any system holds hundreds") | before a realm holds hundreds of movers. The cure: a lone body with no push advances by a closed form, or at its next event |
| 37 | The index of the bodies that move is a new piece; its cost with 600 movers is not measured | step 3 (G-SCALE) |
| 38 | The feel of the walk: the server moves the walker and the client only interpolates | the first slice shows it in the window |
| 39 | The tools' eye: step 1 changes how each render stand holds its eye | step 1 builds the autopilot first (§7) |
| 40 | The seam at a hull's door, and the space under a hull's belly (§11) | step 6, and the block system's step |
| 41 | Two tracks change the wire's versions and the registry; four moves cross the tracks (§14) | Q17 |
| 42 | The measurement inside the workspace can stop step 3 (§6.1) | step 3's first action |
| 43 | Step 1 builds on the star system's physics, whose gates did not run (B142) | the owner's word (B74) |

---

## 17. The owner's questions

Each question stands alone, with its numbers, a recommendation, the text that it amends, and the time at which
the work needs the answer. The questions come to the owner one at a time. Until an answer, the PROPOSED text of
the named section is a proposal, and no code follows it.

**THE ANSWERS (2026-12-11; the rulings file, PH-Q1 to PH-Q18).** The owner answered each question alone. Each
ruled answer makes the named section's PROPOSED text RULED, with the changes in the last column.

| Q | The owner's answer | What differs from this revision's text |
|---|---|---|
| Q1 | Yes, rapier (`=0.36.1`, `parry3d-f64 =0.31.1`, the feature OFF, the shard only) | — |
| Q2 | The true level field | — |
| Q3 | Rest by law; PARKED deleted | — |
| Q4 | This form | — |
| Q5 | One number | — |
| Q6 | The ordinary step, ON THE CONDITION of a believable and seamless crossing | §11's step-3 rule for a body that arrives near something: no `g × gap` loss is accepted; each tick of the gap is the ordinary step plus a sweep of the body's shape along that tick's path, and the engine takes the body at its first touch |
| Q7 | The physical air by law | — |
| Q8 | The physics follows the weather's law (U-W3 stays the weather's question) | The second law's height: 12.2 km as the weather's function computes it; 16.3 km is the 0.1 bar level on the physics column's own lapse rate |
| Q9 | Measure the three options on the solved ground AND find the cause in the engine's source, then choose | the cause's research is added to step 3 |
| Q10 | Tiles | — |
| Q11 | 1 s and 0.977 mm/s | — |
| Q12 | The realm's own frame | — |
| Q13 | The actuator | — |
| Q14 | The rule | — |
| Q15 | Each row with its measured size | — |
| Q16 | No ghost collider; each text with its code | — |
| Q17 | Part 1 as proposed; Part 2 road (a): the trees' and the rocks' laws in the fenced integer form | §6.8: roads (b) and (c) are not taken; the integer form can move a tree at its threshold, so the forest's pictures are judged side by side (B71) before it lands |
| Q18 | One medium | — |

| When | Questions |
|---|---|
| now (step 0's verdict) | Q1 |
| before step 1 | Q2, Q3, Q4, Q5, Q6, Q11 |
| at step 2 | Q7, Q8, Q18 |
| at step 3 | Q9, Q10, Q12, Q13 |
| at each step | Q14, Q15, Q16 |
| before step 2 and step 3 | Q17 |

**Q1 — The go for rapier (step 0's verdict; §6.1, §15).**
- The question: does the game take `rapier3d-f64`, pinned to `=0.36.1`, as the engine for a body that something
  touches (PH2), behind the seam of §6.2?
- What the spike showed: a stack of crates stands; a hull rests; a walker crosses tile edges with no kick; no
  fast body passed through a mesh in 72 cases; one binary gives the same record bytes each time.
- What failed and stays open: the friction on a mesh (Q9); the friction's direction for a turned footprint
  (REGISTERED, §16 row 29); the cost of bodies that sleep inside the engine (so a body at rest stays outside
  it, §6.4).
- The build facts that the answer covers:
  1. The engine's `enhanced-determinism` feature stays OFF. It changes the one `glam` that the client shares.
  2. 13 crate names are new in the workspace's lock (§6.1). Each is under Apache-2.0, or under a choice that
     holds MIT or Apache-2.0 (CHECKED in each crate's manifest). The notices file lists ported code today, not
     Cargo dependencies. PROPOSED: no new entry there.
  3. An exact pin for `rapier3d-f64` and for `parry3d-f64`.
  4. A pin of an engine path holds for one target, or it is a tolerance.
- What the answer does not cover: the build inside the workspace. Step 3's first action measures it, and a
  feature that changes a shared crate's arithmetic stops the step.
- Recommended: yes.
- It amends: nothing ruled (PH2 named rapier). A new dependency is the owner's word (the precedents: B91, B107).
- When: now. No code needs the engine before step 3.

**Q2 — The level field (§4.2).**
- The question: may the planet's field take the one quadrupole part that makes the sea's sphere a level
  surface, in place of the fold in the law's code?
- Today's fold (BUILT): no orbit keeps its energy (in one turn at 400 km it changes by 8 × 10⁻⁸ of itself for
  a circle and by 2.7 × 10⁻⁴ at an eccentricity of 0.3). The acceleration steps at the home realm's bound by
  8.8 × 10⁻³ m/s², 2.0 % of the pull there.
- The proposed field: an orbit's energy holds. The step at the bound is at most 7.3 × 10⁻⁶ m/s². Nothing slides
  on the sea's sphere.
- Its prices:
  - the weight at the sea changes by −0.019 % at the equator and by +0.038 % at the poles;
  - on a plateau 5 km over the sea a sideways rest of 7.3 × 10⁻⁶ m/s² stays, 0.4 % of the drift that B137 Q5
    removed;
  - an orbit is not Kepler's: at 400 km its plane turns 0.94° × cos i in 86 400 s, the other way than round
    Earth;
  - built code and its tests change (`law.rs:63`).
- Not read at source: the textbook chapter (Heiskanen and Moritz 1967). The check is numerical
  (`level_field_check.py`).
- The other road: keep the fold. Then the fold is a REGISTERED defect, G-ORBIT reads no energy, and G-SEAM's
  tolerance is 8.8 × 10⁻³ m/s².
- Recommended: the level field.
- It amends: how B137 Q5 is applied. The ruling's aim stays (the sphere stands as the level). Its mechanism
  changes: a field in place of a fold.
- When: before step 1.

**Q3 — Rest replaces PARKED (§6.4).**
- The question: may rest be a derived state (a support exists, the supports hold the load by Coulomb's law, the
  body is slow for the rule's time), with no PARKED state beside it?
- The visible change: a child with no driven entry stays where its berth says today, also in the air (the
  registry: "a child parked high hovers"). At step 1 such a child has no support, so it falls.
- Recommended: yes.
- It amends: today's behaviour of a parked child.
- When: before step 1.

**Q4 — The record's form (§3.3, §5.1).**
- The question: does a body's record take this form?
  - the place: an integer cell and a bounded offset on the micrometre grid (the tree's tiered coordinate);
  - the velocity on a nanometre-per-second grid; the attitude on 2⁻³⁰; the spin on a picoradian per second;
  - the rounding rule "half to even";
  - the record IS the state at each tick's end;
  - no stored row (`WHY_NO_POSITION` stands).
- The numbers, for a hull's orbit at 400 km after 256 turns: 3.2 km off on a micrometre-per-second grid; 180 m
  with ties away from zero; 7 to 10 m with half to even; 1.87 m with no rounding.
- Recommended: yes.
- It amends: nothing ruled. Today's carrier `StampedPose` (f64, no spin) changes with A0 (§12).
- When: before step 1.

**Q5 — One `G·M` for one planet (§4.1).**
- Today the planet's field reads the charter's gravity word and the stated radius, and the star system's field
  reads `G × mass`. The two differ by 6.6 × 10⁻⁵ to 1.0 × 10⁻⁴ of the pull. At the home realm's bound that is a
  step of 2.9 × 10⁻⁵ to 4.4 × 10⁻⁵ m/s², 15 to 22 times the star's tide.
- The question: may the star system's field for a planet read the two charter words that the planet reads? The
  star system computes the charter itself (B140), so no datum crosses.
- The price: the star system's pull of each planet on a hull changes by at most 10⁻⁴ of itself. Celestial
  placements are closed forms and do not move. A test that flies a hull in the star system can move (OWED a
  measurement).
- Recommended: yes.
- It amends: no ruling. It changes built code.
- When: step 1.

**Q6 — The gap's law at a crossing (§11).**
- Today the destination advances a body over the crossing's gap with ZERO acceleration, and the source's side
  still pulls the frozen body. The two sides disagree by `g × gap`: for a gap of four ticks 0.035 m/s at the
  home realm's bound and 0.79 m/s at the sea (the gap's true length is OWED a measurement). M-A forbids a step
  in speed at a crossing.
- The question: may the destination advance the body over the gap with its own law, by the ordinary step, once
  for each tick of the gap?
- It is not a re-step of an engine's state, and only the destination computes it.
- The other road keeps the binding texts' letter: today's closed form with the destination's acceleration at
  the record's state, held constant over the gap. For four ticks in vacuum the two roads differ by less than
  2 µm (ESTIMATED). It is a second integrator beside the step, and its error grows with the cube of the gap.
- Both roads owe the same rule at step 3 for a body that arrives near something (§11).
- Recommended: the ordinary step.
- It amends (the ordinary step only): "a closed form, NEVER a physics re-step", in the places that §18 lists.
- When: before step 1.

**Q7 — The physical air under the sea level (§4.3).**
- B26 rules the DRAWN air: under the sea level each term holds its sea-level value.
- The question: does the physical air follow the pressure law downward (PH0: law based)?
- The number: in a basin 7 km under the sea level the physical air is 1.8 times as dense as the drawn air shows.
- The other road: the physics holds the sea-level value too. Then one air serves the picture and the physics,
  and the physics holds a rule that no law gives.
- Recommended: the law.
- It amends: nothing. It states a difference between the picture and the physics.
- When: step 2.

**Q8 — The tropopause law (§4.3).**
- The physics calls the function that the weather runs today: the skin law (for the home planet 199.1 K at
  14.1 km). The weather's crate holds a second law, Robinson & Catling's 0.1 bar law: 12.2 km as the
  weather's function computes it (16.3 km and 185.3 K on the physics column's own lapse rate).
- Which law serves is the weather design's open question U-W3. The owner's answer there serves the physics too.
- Recommended for the physics: read the law that the weather runs. Then both hold one column.
- It amends: nothing.
- When: step 2 at the latest. The drag reads the upper air.

**Q9 — Contact clustering, and the tolerance of Byerlee's 0.85 on a mesh (§6.2).**
- The fact: the engine gives 0.85 exactly only on one flat collider. On a mesh the result depends on one
  setting:
  - (A) clustering off: the friction is 0.3 % to 2.3 % low; a crate that the law holds creeps; a slide drifts
    sideways by up to 6.4 m in 10 s at 45° and by up to 10 m at 60°; a hull's large face rests;
  - (B) clustering on, each face at most 16 m: the friction is within 0.3 %; the drift is under 0.03 m; a
    30 × 20 m face shakes at 0.13 to 0.14 m/s;
  - (C) clustering on, a hull in pieces of 5 m or 10 m: the friction is 0.8 % low (0.4 % to 1.9 % low for
    pieces of 1 m to 2.5 m); the hull rests;
    nobody measured it on real relief.
- The first stated pass (the sliding acceleration within 2 % of the law) FAILED with (A).
- No recommendation today. Nobody measured any friction on the solved ground. Step 3 measures the three
  columns there with a hull's interim shape. Then the choice and the tolerance come to the owner together.
- It amends: B144's 0.85 gets a stated tolerance on a mesh. A tolerance after a failed run is the owner's word
  (B38 item 4).
- When: step 3, after its measurement.

**Q10 — The ground's collider as tiles (§6.6; PH9 item 3).**
- The accepted walkthrough says "one collider per chunk per realm" (V4 step 11).
- MEASURED on the recipe's relief: a whole chunk column costs 3.6 to 12.1 ms and 3.6 to 6.7 MB (the worst:
  23 ms). A 15.5 m tile of the same mesh costs 100 to 236 µs and 136 to 228 KB.
- The question: may the collider be tiles of the chunk's one mesh, round each body that is near the ground?
- The other way, a direct read of the field, means that we write our own contact generation. Not taken.
- Recommended: tiles.
- It amends: that sentence of the walkthrough. Its frontier rule and its cost rule stay.
- When: before step 3.

**Q11 — The rest rule's numbers (§6.4).**
- The numbers: 1 s and 0.977 mm/s.
- The time is the measured value that passes K3. The engine's default rule (0.1 m/s for 0.5 s) moves a crate by
  12 to 23 mm at a rebuild; with 1 s the move is 0.004 mm.
- The speed is derived: one fine cell in the rule's time.
- Both are numerical tolerances, not physical numbers.
- Recommended: yes. Step 3 runs K3 again with the derived speed.
- It amends: nothing.
- When: before step 1, because rest lands there. Step 3 measures the numbers again with the engine.

**Q12 — The engine's frame (§6.5; PH2 left it open).**
- The question: does the engine's world stand in the realm's own frame, in f64, for a planet's realm?
- MEASURED: at 6.4 × 10⁶ m from the origin a box holds, slides and sinks as at the origin. An f64 step there is
  10⁻⁹ m. Two readings differ between the frames, and both are small: a resting speed of 1.4 × 10⁻⁸ m/s, and a
  cold settle of 0.35 mm against 2.52 mm at a local origin.
- A star system needs a local anchor for contact. That comes later (§10).
- Recommended: yes.
- It amends: the plan's moving anchor, for a planet's realm (§18).
- When: before step 3.

**Q13 — Upright by an actuator (§7).**
- The question: does the body record state an upright actuator with a rated torque, so that a hit past that
  torque tips the player over?
- The rated torque is OWED from a published source on human balance.
- If step 3's first slice comes before that source, the interim is the engine's tilt lock. The lock is an
  exemption from the law: it gives any torque, and it needs one fixed "down". It is then REGISTERED with its
  end inside step 3.
- Recommended: the actuator. The lock only as that interim.
- It amends: B145's body record gains one figure.
- When: before step 3.

**Q14 — The gates' tolerances (§13).**
- The rule: each gate's tolerance is stated before its run. Its source is the fine cell, the step's order, or
  the owner's number (the precedent: B47, where the owner stated the terrain gate's tolerance).
- Each step brings its gates' tolerances to the owner before its runs. No tolerance changes after a run without
  the owner's word.
- Recommended: yes to the rule.
- When: at each step, before its gates run.

**Q15 — The data that crosses a boundary (§12; SL6).**
- No question today. Each row comes back with its measured size:
  - A0, the body's record at a crossing: RULED in principle (PH2, B144). OWED before step 1 ends: the carrier
    and its measured size.
  - A1, a hull's centre of mass and inertia, for the built structure only: agreed in principle (PH4). OWED
    before step 3: the measured size (ESTIMATED: 36 to 72 bytes on change) and the owner's final word.
  - A3, a hull's true outer shape with a substance for each face: agreed in principle (PH4). It comes with the
    block system.
  - A6, the felt acceleration: the rule is RULED (PH3). OWED at step 6: the quantum and R-20's cost gate.
- Withdrawn: an air force table up and a medium sample down (PH9 items 4 and 5), and the overview's ask for
  a hull's volume up (R-21 stands). The parent computes each from what it holds.

**Q16 — The binding texts (§18).**
- Each text changes in the same change as its code, on the answer to the question that §18 names.
- One line has no other question: no ghost collider (§11). A body collides only with the things of the realm
  that contains it. The plan's phase P5 names "ghost kinematic colliders", and SL2 already forbids them.
- Recommended: that line of the plan goes.
- When: with each step.

**Q17 — The laws that the client holds and the shard needs (§4.4, §6.6, §6.8).**
- The pieces: the wind's profile (step 2); the field pick and the seal rule of the ground's collider (step 3);
  the trees' inputs and the rocks' placing law (step 3).
- Part 1, who moves them. PROPOSED: the physics track, each move as its own change with a byte gate, merged
  into `perf` on the owner's word (§14).
- Part 2, the trees and the rocks. Their laws are float code, and two targets can differ in a float's last
  bits. The roads:
  - (a) the laws in the fenced integer form;
  - (b) the shard computes the trunks and the rocks and ships each tile's list to the client (an SL6 ask);
  - (c) both hosts run the float laws, and a measured, registered tolerance covers a tree at its threshold.
- No recommendation for part 2 today. Nobody measured the size of (b) or the rate of (c). Step 3's entry brings
  both numbers.
- Until then a walker passes through a tree and a rock (REGISTERED).
- When: part 1 before step 2; part 2 before step 3 adds the trunks.

**Q18 — One medium function for air and water (PH9 item 1; §4.3 to §4.6).**
- The question: does ONE injected function give the medium at a place and a time (density, velocity,
  temperature, pressure), for air and for water alike?
- Then the drag and the buoyancy are one code, and the law's code names no air and no water.
- A body that floats is in both media. The parent computes the share of the body's volume under the water's
  surface from the shape that it holds.
- Recommended: yes.
- It amends: nothing.
- When: step 2.

**Choices that this design makes without a question.** Each one is PROPOSED in its section. The owner can call
any of them.
- The hand-over's rule (§5.3). G-HANDOVER decides it at step 3. PH2 left it to the spike.
- The split step, and Boris' form of the turn (§5.1).
- The seam's wrapper crate in Tier A (§6.2).
- The "near" rule and its derived build lead (§6.3).
- A tile is due at a stated tick; the tick's physics budget is a reading (§6.9).
- A hull's interim shape is the box of its DRAWN size (§8).
- A hull's stated centre of mass and inertia count the built structure only (§8).
- Each pair of substances uses 0.85 until the substances reach the shard (§4.7).
- Shrubs and ground plants do not collide (§6.8).
- The physics reads the climate's column as it is (§4.3).
- The autopilot presses the stick through the client's input lane (§7).
- A standing hull settles onto its true contact over the ruled ramp, with no drop (§8).

**What PH9 left open, and where each item is now:** item 1 → Q18; item 2 → Q2; item 3 → Q10; items 4 and 5 →
withdrawn (§12); item 6 → Q15 (A1, A3); item 7 → Q15 (A6).

---

## 18. The binding texts that this design would amend

A text changes only on the ruling or on the answer that the last column names.

| # | The text | Today's words | The new words | By |
|---|---|---|---|---|
| 1 | `docs/design/PLAN.md:122` | "rapier state is Category C — checkpoint-carried" | A body's record is carried. The engine's state is derived from it. | RULED: PH2 |
| 2 | `PLAN.md:175` (phase P5) | "KCC (re-derived)" | The walker is a dynamic body under the one law. | RULED: B143, PH5 |
| 3 | the same line | "ghost kinematic colliders" | No ghost collides. | Q16; SL2 |
| 4 | the same line | "transfers carry exact rapier state" | A transfer carries our record. | RULED: PH2 |
| 5 | `PLAN.md:190`; `docs/design/sealed_shards.md:219` | `SphericalSpace` with `reanchor()` and `AnchorGen`; the stateful frame with anchor generations | A planet's realm needs no anchor. Contact in a star system gets a local anchor, later. | Q12 |
| 6 | `CLAUDE.md`, "Non-negotiable conventions", Determinism | "rapier state is checkpoint-carried, never re-simulated cross-host (Category C)" | A body's record is carried; the engine's state is derived from it and is never re-simulated on another host. | RULED: PH2 |
| 7 | `CLAUDE.md`, "Workspace" | "`sim` and `physics` carry no terrain edge yet (… the collider slice add theirs)" | The collider slice adds no terrain edge to `sim`. The composition root injects the ground and the engine (§6.2). | PROPOSED; with step 3 |
| 8 | `docs/design/identity_persistence.md:258` | "free-fall advance is permitted only via the Category-A closed-form ballistic solve, never a rapier step" | The destination advances a body over a crossing's gap with its own law, by the ordinary step. No engine state is stepped again. | Q6 |
| 9 | `docs/design/generic_transfer.md:120`, `:219` | "Dest re-advances closed-form … Never re-stepped in rapier across the boundary" | as row 8 | Q6 |
| 10 | `sealed_shards.md:128`, `:278` | "closed-form, never a re-stepped rapier for the handoff advance" | as row 8 | Q6 |
| 11 | `crates/core/src/kinematics.rs:134–146` (the rule's comment in the code) | "a closed form, NEVER a physics re-step, which is not cross-binary deterministic" | as row 8 | Q6 |
| 12 | `sealed_shards.md:43`; `docs/design/transfer_protocol.md:376` | a shard's private `rapier3d` world | The wording gains "derived from the records" and the crate's name `rapier3d-f64`. The rule stands (HR1). | RULED: PH2; a wording change |
| 13 | `docs/design/connection_plane.md:200` | "A Ghost slot is FROZEN — kinematic, NO independent physics integration" | It stands. The design adds: a ghost is not in the engine, and it never collides. | Q16 |
| 14 | `docs/design/roadmap.json:7` (SPIKE-6a) | "Rapier3d world snapshot/restore + cross-binary float determinism boundary" | The question changed: what a rebuild from our record costs (§15, K2 and K3, on one machine). No ruled mechanism needs equal engine bits on two targets (§6.1). | RULED: PH2 |
| 15 | `docs/investigation/2026-09-07/00a_walkthrough.md:243` (V4 step 11, accepted) | "one collider per chunk per realm" | Tiles of the chunk's one mesh, round each body that is near the ground. | Q10 |
| 16 | `crates/wire/src/intershard.rs:618–619` (the planted arm's text) | "the push plus the parent's own gravity and drag" | The acceleration that the parent applied, WITHOUT the field's pull and without the frame terms. | RULED: PH3; at step 6 |
| 17 | `crates/core/src/law.rs:63` and its tests | the fold of the centrifugal term | The turning terms whole; the quadrupole part in the body's field. | Q2 |
| 18 | `tests/tests/crate_isolation.rs:343` | `"rapier3d"` | `"rapier3d-f64"`; only `vd-bins` may link the wrapper. | with step 3 |
| 19 | `docs/investigation/2026-10-27/star_system_physics_design.md:546` | "the plane's precession under Q5's fold" | With Q2, the precession is the law of a body with `J₂ = −m/3`. | Q2 |
| 20 | B137 Q5 (how it is applied) | "the centrifugal's sideways part folded" | The sphere stands as the level by the planet's own field. | Q2 |
| 21 | B145's body record | legs and suit figures | It gains the upright actuator's rated torque, and at step 2 a drag area and a volume from a published source. | Q13; step 2 |
| 22 | R-6, R-20, B146 | — | Amended by PH4, PH3 and PH5 (the rulings file states each). | RULED |

**Texts that the design does NOT amend.** Each one stands:
- `crates/core/src/built.rs:118–141` (`WHY_NO_POSITION`). The design adds no stored row (§3.3).
- `identity_persistence.md:273`, the catch-up after a restart. No stored row exists, so this design does not
  touch it. The checkpoints' design (roadmap phase P7) meets the same limit as Q6: an exact closed form exists
  only with no drag and no turning frame.
- The movement contract's sentence on the medium (2026-08-26). No datum of the medium crosses (§4.8).
- R-21, "buoyancy volume up: NO until oceans". The parent computes the volume (§4.6).
- B26, the drawn air under the sea level. Q7 states the physical air beside it.
- B81 Q6, the 0.5 s ramp (§6.4).
- V4 step 11's frontier rule and cost rule (§6.7, §1).
- B144's 0.85. It stays the law; Q9 asks for its tolerance on a mesh.
- `docs/design/test_harness.md:280`, `:341–344`, `:395`. They already decline equal bits across platforms, and
  §6.1 leans on them.

---

## Appendix A. The review ledger

Three agents reviewed Revision 2 on 2026-12-11. Their reports stand unchanged in
`docs/investigation/2026-12-11/reviews/`. The text that they reviewed is kept beside them
(`reviews/physics_design_rev2.md`); the reports' line numbers refer to it. Each finding has its answer here
and the place of the change.
- "Accepted" means: the design changed as the finding asks.
- "Accepted, other cure" means: the fault is real, and the design takes another cure than the reviewer's.
- No finding is rejected.

### A.1 The code review (1 blocker, 13 major, 14 minor)

| Finding | Subject | Answer | Where |
|---|---|---|---|
| B1 | the engine's determinism feature changes the one `glam` that each crate shares | Accepted. The feature is off; each case of the spike ran again without it; the measurement inside the workspace is step 3's first action | §6.1, §15, Q1 |
| M1 | "the same chunk with the same call" leaves out the client's chain | Accepted: conditions (a) to (h); "overhangs and caves" corrected | §6.6, §15 |
| M2 | the store forbids a stored position | Accepted, other cure. The design adds NO stored row; `WHY_NO_POSITION` stands; G-RESTORE became G-REBUILD; the rulings file's corrections name PH2's example | §3.3, §13 |
| M3 | the crossing's gap has no law; the record has no carrier | Accepted | §11, Q6, A0 |
| M4 | no index of the bodies that move | Accepted: a new piece, OWED at step 3, with its cost in G-SCALE | §6.3 |
| M5 | the isolation gate does not fence the law | Accepted: a source scan with a planted control at step 1; the gate lines of step 3; the wrapper's tier | §6.2 |
| M6 | "9.908 at the drawn sea level"; the old Q7 opens a step at the bound | Accepted: the numbers corrected; that question withdrawn | §4.1 |
| M7 | two `G·M` for one planet | Accepted | §4.1, Q5, G-SEAM |
| M8 | the planted arm's contract is not the design's | Accepted: the rate is the arm's ruled shape; the arm's text on the content changes at step 6 | §9, §18 row 16 |
| M9 | the shard cannot evaluate the trees | Accepted | §6.8, Q17 |
| M10 | a running hull already falls; the stand's book is not named | Accepted: §2 corrected; what stays, changes and retires; no drop at the switch | §2, §6.4, §8, §5.4 |
| M11 | step 1 is larger | Accepted: the list; the step's length with a time factor | §7, §5.4 |
| M12 | three wrong references to the air's code | Accepted: the skin law, `season_t_k`, the wind profile's place | §4.3, §4.4, Q8 |
| M13 | binding texts that nobody named | Accepted | §18, Q16, §11 |
| m1 | 13 new names, not 11; the counting rule | Accepted | §6.1, §15 K1 |
| m2 | only one exact pin | Accepted: an exact pin for `parry3d-f64` too; the lock holds the others | §6.1, §16 row 35 |
| m3 | the dev profile | Accepted: OWED at step 3 | §6.1 |
| m4 | the line numbers in `transient.rs` | Accepted | §2, §5.4 |
| m5 | G-CORIOLIS's test today | Accepted | §13 |
| m6 | numbers stand in tuning structs, not in the profile | Accepted | §6.9 |
| m7 | a tile's landing follows wall time | Accepted: a tile is due at a stated tick | §6.9, §6.7 |
| m8 | the shard holds no column today | Accepted | §6.3 |
| m9 | the bound is "the slot it was sold" | Accepted: the interim shape is the DRAWN size | §8 |
| m10 | the spike's radius is 0.014 % high | Accepted as a stated fact; the constant is not changed | §15 |
| m11 | the two bits need a stored row | Accepted: both bits are gone | §5.3, §6.4 |
| m12 | the wind's rows | Accepted | §4.4 |
| m13 | the asteroid's profile | Accepted | §2, §10 |
| m14 | what a body far from each viewer collides with | Accepted: a body near the ground is a reason to solve and keep its tiles | §6.6, §16 row 26 |

### A.2 The laws review (2 blockers, 13 major, 17 minor)

| Finding | Subject | Answer | Where |
|---|---|---|---|
| B1 | a stored row held the engine's form of a velocity | Accepted, other cure. The bit is gone. A body in the engine that nothing touches keeps OUR step, so no conversion exists. The reviewer's cure is the registered alternative (c). No physics action comes before a crossing reads a record | §5.3, §11 |
| B2 | the coarse ROOF stops a fast body in clear air | Accepted: the roof is removed; the accepted frontier rule stands | §6.7, G-FRONTIER |
| M1 | two statements went down to each hull each tick | Accepted: the felt vector goes on change past a quantum; the medium sample is withdrawn; the rulings file's corrections name the "each tick" of PH3's facts | §9, §4.8, §12 |
| M2 | SL9: the spike's cost grows with the count | Accepted: the SL9 row; K8's honest verdict; no pass visits a body at rest; the registry's debt carried; G-SCALE on the designed tick | §1, §6.4, §15, §16 row 36, §13 |
| M3 | data that §12 did not list; R-21's standing NO; the four answers | Accepted: each pair uses 0.85 until A3 carries a substance for each face; the parent computes the volume; the four answers stand in each row; the air force table is withdrawn | §4.7, §4.6, §12, §4.8 |
| M4 | the centre of mass must not follow the crew | Accepted | §8, §16 row 18 |
| M5 | the air's datum and the tropopause law were silent choices | Accepted: `r₀` by B25 item 1; the skin law. The reviewer's open point on the old gravity question: that question is withdrawn (code review M6), and the two radii stay REGISTERED | §4.3, Q7, Q8, §16 row 6 |
| M6 | B81 Q6 was not kept | Accepted | §6.4, §6.6, §8 |
| M7 | G-IDENTICAL was missing at steps 2 to 5 | Accepted | §13, §14 |
| M8 | the server cannot place the client's trees | Accepted | §6.8, Q17 |
| M9 | the upright hold was an exemption | Accepted | §7, Q13 |
| M10 | the rest rule needs four conditions | Accepted: Coulomb's test; the wake events; the derived speed and the measured time; a rebuild checks the support; no stored bit | §6.4, Q11 |
| M11 | the level term: the label, the premise, a rule by kind | Accepted: the exterior field that makes the sphere level (the reviewer's second cure); the true numbers; a fact of the body | §4.2, Q2 |
| M12 | G-COULOMB's tolerance changed after the run | Accepted: the first pass stays in the record as failed; the tolerance is the owner's | §6.2, Q9 |
| M13 | §17 did not hold each open choice | Accepted | §17 |
| m1 | labels that overstate | Accepted, row by row (table (j) below) | — |
| m2 | "a statement" carries the record | Accepted | §3.3 |
| m3 | "each realm states its facts" | Accepted: the parent states the charter (B140); the root injects | §3.2 |
| m4 | PH3's fallback was absent | Accepted | §9 |
| m5 | the planted arm's text | Accepted | §9, §18 row 16 |
| m6 | no rule for a late statement | Accepted: the hull holds the last value for a stated bound (OWED at step 6) | §9 |
| m7 | PH7 and the work across tracks | Accepted | §14, Q17 |
| m8 | no SL6 word was an entry condition | Accepted: the column "Before it starts" | §14 |
| m9 | interims that §16 did not hold | Accepted: each row has "It ends when" | §16 |
| m10 | the build lead had no source | Accepted: derived from the measured build time | §6.3 |
| m11 | the tick's physics budget | Accepted: a reading; it never holds a body | §6.9 |
| m12 | the autopilot's place | Accepted | §7 |
| m13 | the door seam; the space under a hull's belly | Accepted | §11, §16 row 40 |
| m14 | the drawn ground against the collider | Accepted: stated tolerances and a byte gate | §6.6 (f), (h) |
| m15 | HR5 tiers | Accepted | §6.2 |
| m16 | B142's owed gates | Accepted | §14, §16 row 43 |
| m17 | the medium sample's local formulation | Accepted: the ask is withdrawn | §4.8 |
| table (d) | each number and limit | "Lifted" means no limit (§6.2). Each engine setting names its gate (§13, last note). The roof is removed. The tolerances are the owner's (Q9, Q14). Each registered item has its end (§16) | — |
| table (j) | each label RULED | §6.1's label split (the choice RULED, the build facts PROPOSED); the volume row left §8; §9's rate; "V5" for an Area; shrubs are PROPOSED; "by a law" replaced (§4.2); "measured sizes" is now ESTIMATED (§8) | — |

### A.3 The numerics review (1 blocker, 7 major, 18 minor)

| Finding | Subject | Answer | Where |
|---|---|---|---|
| B1 | the level term was not a law; "an orbit is Kepler's" was false | Accepted: the full quadrupole part. The design puts the level on the SEA's sphere, so its numbers differ a little from the reviewer's (`m` 3.756 × 10⁻⁴ against 3.801 × 10⁻⁴) | §4.2, G-ORBIT, G-SEAM, Q2 |
| M1 | the hand-over's conversion is exact only for a constant acceleration | Accepted: entry (a) for a body that nothing touches; the reviewer's numbers and bound; "against the same step at 1/64 tick" | §5.3, G-HANDOVER |
| M2 | the friction's direction is 4° to 6° off for a turned footprint | Accepted as REGISTERED, with its options. The cause is read in the engine's source. The gate states the footprint and the heading and reads the sideways force | §6.2 item 1, §13, §16 row 29 |
| M3 | the mesh friction by cell size; the sideways drift | Accepted | §6.2 item 2, the trade's table, Q9 |
| M4 | the rounding over many turns | Accepted: half to even; G-ORBIT over N turns | §5.1, §3.3, Q4 |
| M5 | the pull changes the entry's peak by 3.4 % to 6.8 % | Accepted: G-ENTRY in two parts | §13 |
| M6 | "0 mm at rest" is true by construction | Accepted: the gate reads the wake | §6.4, G-REBUILD |
| M7 | K5 fails its own rule | Accepted: the verdict stands on the absolute numbers | §6.5, §15 |
| 1 | K7d's weak test; the depth measure | Accepted: the reviewer's measure is in the spike's program; the 1.4 m dip is registered | §6.7, §16 row 32 |
| 2 | K8's "0.83 µs"; the growth | Accepted | §6.4, §15 |
| 3, 4 | ranges that the files do not hold | Accepted: each range is the files' own, over both builds | §6.6, §6.2 |
| 5 | 4.5223 mm; "12 to 23 mm" spans two frames | Accepted | §15 K3, §6.4 |
| 6 | a new pose wakes a body only with clustering on; 5 and 10 ticks | Accepted | §6.4 |
| 7 | 1 mm/s for 1 s is more than one fine cell | Accepted: the derived 0.977 mm/s | §6.4, Q11 |
| 8, 9 | the tide; the pull at 10 km of depth; "3 600 times" | Accepted | §4.1, §4.2 |
| 10 | "numerical explosion" | Accepted: the velocity turns round at half its speed | §5.1 |
| 11 | G-FALL at the ground's own radius | Accepted | §13 |
| 12 | G-CORIOLIS lacked `cos φ` | Accepted | §13 |
| 13 | G-TERMINAL's drag area | Accepted | §13 |
| 14 | "13.5 g" with no speed | Accepted: the reading is withdrawn | §13 |
| 15 | the spike's radius; the comment "parabola"; "39.0" | Accepted: the comment is corrected; the other two are stated | §15 |
| 16 | K7c's 1.6 mm holds with clustering off only | Accepted | §6.6, §6.2 |
| 17 | an f64 at the home planet's orbit | Accepted: the tiered place | §3.3, §6.5 |
| 18 | the 29 mm dip is one tick's travel | Accepted | §6.4 |
| UNFINISHED | the reviewer's open list | The spike ran each case again in both builds. Still not measured: §15's last list | §15 |

### A.4 Errors that the author's own checks found after the reviews

- The level's sphere. The first draft of this revision, and the numerics review's form, put the level on the
  realm's stated radius. That sphere stands 25 km over the sea. Water rests on the sea's sphere, so `r₀` is the
  sea level that the realm states (§4.2).
- G-TERMINAL's example. With the pull at the sea's own radius the figure is 50.0 m/s, not "about 49 m/s"
  (§13; the rulings file's corrections).
- The air column's gravity word. The climate reads the charter's 9.818 m/s², and the pull at the sea is
  9.897 m/s². REGISTERED (§4.3, §16 row 7).
- A wrong claim in a draft: "the gap's advance gives the same bits on every host". It holds in vacuum only
  (§11, §5.1).
- AFTER Revision 3 was written, the author checked each of its numbers against the four full runs, the
  reviewer's result files and the two check scripts. A checker agent did the same; it stopped at a usage limit
  before its report, and its log held ten candidates, each confirmed by the author. The corrections:
  1. The times came from the two runs WITH the engine's determinism feature only. Each time is now the range
     over the four full runs (a whole chunk column 3.6 to 12.1 ms, a 7.75 m tile 24 to 69 µs, K8's three
     rows, a hull's step on a mesh 2.0 to 2.8 ms). "Each reading is equal between the two builds" holds for
     the physics readings only (§15).
  2. The friction on a mesh: 0.3 % to 2.3 % low (not 2.25 %); the sideways drift by size and angle (up to
     6.4 m at 45° and 10 m at 60°, not "2 to 10 m"); the hull in pieces: 0.8 % low for pieces of 5 m and 10 m,
     0.4 % to 1.9 % for pieces of 1 m to 2.5 m (not "0.8 % to 1.3 %"); the shake 0.13 to 0.14 m/s (§6.2, Q9).
  3. A fast hull's depth: also 1.19 m at 110 m/s, so the depth shows just over the sweep speed too; "for one
     tick" is not shown by the data (§6.7, §16 row 32).
  4. K3: the rounded record and the unrounded state were mixed in one sentence (§15).
  5. Small figures: 0.91 % (not 0.92 %); 1.86 mm/s² (not 1.87); 2.9 to 4.4 × 10⁻⁵ m/s² and 15 to 22 tides
     (not 4.5 and 23); G-FALL's two times; 0.62 m/s² (not 0.61); a circle's orbit energy 8 × 10⁻⁸ (not 10⁻⁷).
  6. G-ENTRY: the withdrawn 13.5 g and 11.2 g hold for Earth's scale height (7 160 m). The home planet's
     upper air gives 16.0 g and 13.3 g (§13; `gates_check.py` prints all four).
  7. Wording: §6.5 names PH2 as the ruling that left the frame open; Q15 names the source of each withdrawn
     ask; §14 names the gates that only one of §13 and §14 lists.

### A.5 What nobody reviewed

- This revision.
- The hand-over's rule of §5.3. It is new, and no run tested it in a shard.
- The level field on the sea's sphere. Only the author's script checks it.
- The gap's law of §11, and its rule for a body that arrives near something.
- The three roads of Q17.
- The checker agent's last sections (the appendix and the gates against the reviews). It stopped before them.

---

## Revision log

- **Revision 1 (2026-12-11).** The draft, before the spike and the reviews.
- **Revision 2 (2026-12-11).** The spike's results: §15 filled; §3.3, §4.1, §5.2, §5.3, §6.2, §6.4, §6.5, §6.6,
  §6.7, §8, §13, §16 and §17 changed by them. Before the reviews.
- **Revision 3 (2026-12-11).** The answers to the three reviews (Appendix A). The spike ran again without the
  engine's determinism feature, with the numerics reviewer's cases in its program. The main changes:
  1. §3.3: no stored row; the tiered place; a finer velocity grid; half to even.
  2. §4.1: the two radii stated right; two `G·M` found; the old gravity question withdrawn.
  3. §4.2: a field with a potential on the sea's sphere replaces Revision 2's cure, which was wrong physics.
  4. §4.3: the column's datum (B25 item 1); the skin law; the air under the sea level.
  5. §4.6, §4.8, §12: three data asks withdrawn; the four SL6 answers in each row.
  6. §5.1: the rounding rule with its measured table; Boris' form of the turn.
  7. §5.3: our own step for a body in the engine that nothing touches; no conversion and no bit.
  8. §6.1: the determinism feature off; the build facts; the measurement inside the workspace.
  9. §6.2: the fences; two places where the engine's friction leaves Coulomb's law; clustering OPEN.
  10. §6.3: a new index of the bodies that move; a derived build lead.
  11. §6.4: rest by Coulomb's test with wake events; K8's honest reading.
  12. §6.6: the conditions of the SL10 promise.
  13. §6.7: the roof removed; the accepted frontier rule; the depth of a fast body.
  14. §6.8: the trees and the rocks need the client's laws; three roads.
  15. §7: the upright actuator; step 1's true size.
  16. §8: the built structure only; the drawn size; the stand's change.
  17. §9: the felt vector on change; the fallback; the arm's text.
  18. §11: the gap's law; no ghost collider.
  19. §13: G-REBUILD, G-FRONTIER and G-COLLIDER new; G-ENTRY in two parts; G-IDENTICAL at each step.
  20. §14: entry conditions; the work that crosses tracks.
  21. §15: two builds; a verdict for each stated pass.
  22. §16: each item with its size and its end.
  23. §17 and §18 new in this form; Appendix A new.
- **Revision 3, corrected (2026-12-11).** The numbers that Appendix A.4 lists, after the author's check against
  the result files. No proposal and no question changed.
- **The owner's answers (2026-12-11).** All 18 questions answered one by one (PH-Q1 to PH-Q18); §17's table of
  answers; §4.3, §6.8 and §11 follow PH-Q8, PH-Q17 and PH-Q6.
- **The question numbers changed.** Revision 2's Q1 (one medium function) is Q18. Its Q2 (the level term) is
  Q2 with new content. Its Q3 (the ground's collider) is Q10. Its Q4 (rest) is Q3. Its Q5 (the record) is Q4.
  Its Q6 (the SL6 asks) is Q15. Its Q7 (the pull's radius) is withdrawn. Its Q8 (the go for rapier) is Q1.
