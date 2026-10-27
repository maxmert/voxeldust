# The star system's physics — every child's position AND spin, authored by its parent, one machinery (ruling B136)

**Status: revision 3 — the owner's answers (ruling B137, §8) — two adversarial reviews answered (§7). No code yet.** Ruling B136 (2026-10-27): *"Read the ground
laws before any implementation. Planet realm/shard doesn't know anything about its position. Only star system realm sets
the spin and position. … we should implement whole star system physics now, generic, as we don't build sims"*; on SL1
clause 3 for a planet counting its own turning angle: *"Forbidden"*. This document reads the ground laws first (§1), states
what the tree does today with paths (§2), proposes the one machinery (§3), names the questions only the owner can answer
(§4), and the slices and gates (§5–§6).

## 1. The ground laws this design must keep (quoted, newest first)

- **B136** (2026-10-27): the planet never counts its own spin or angle; the star system sets its children's position and
  spin; the whole star system's physics, generic for every kind of child.
- **B36 Q17** (2026-10-02): the star system states the planet's orbit elements and spin law ONCE; the planet evaluates its
  own sun from them — *a named, fenced exception to SL1 clause 3* (the weather, the melt, the light only). **B136 reads as
  narrowing it** (the planet "doesn't know anything about its position"): see Q3.
- **V12** (2026-09-08): "the parent authors the spin on the row, the recipe lives in the planet's own frame, only the light
  changes on the surface".
- **SL1** (2026-08-24): the parent is the ONLY writer of its direct children's placements (clause 1); it MAY state the
  placement it authored to the child, held stamped and read-only (2); a child never derives, adjusts, computes or states
  its own placement (3); one hop only (4); the placement, containment and crossing machinery may not NAME a realm's own
  position, fenced by a dependency rule (5); a stale reading is refused (6).
- **M2 / M2a** (2026-08-26): UP per tick, in the child's own frame: acceleration + torque only; UP on change: mass,
  cross-section, drag coefficient; DOWN per tick: the authored placement — position, velocity, FACING, SPIN, the instant —
  stamped, read-only. Gravity never needs the child's mass; the parent holds its own mass and its generated bodies' masses.
- **A4** (2026-08-24): a parent never sets a speed; it sums the child's acceleration with its own ambient (gravity, later
  drag) and integrates. **M-A / M-D / M-B** (2026-08-27): a crossing never changes a speed; no ceiling on the flight path;
  the interest radius grows with the closing speed.
- **SL4**: physics produces placements; the crossing machinery consumes them and may not ask how a thing moves (no orbit,
  spin or thrust symbol on the crossing path). **SL3**: a realm draws itself; a parent's per-child message carries a
  placement and nothing else. **SL7**: liveness one bit up; the parent decides interest. **SL9**: unbounded children —
  never a per-tick walk of all of them, never a per-child row on a per-tick lane. **SL2**: no occupant pose crosses.
- **PLAN, determinism**: celestial math is closed-form `f(seed, universe_tick)` (Category A); integrated state is
  checkpoint-carried, never re-simulated on another host (Category C). **SL5**: one world, no test variant. **HR4**: a
  feature above the seam passes the identical fixture on two shard kinds.

## 2. What the tree does today (read 2026-10-27)

- **Orbits, closed form**: `crates/physics/src/celestial.rs` (`orbital_state` :229–262, `OrbitalElements` :136–152, no
  spin field); drawn by `worldgen/generate.rs` (`planet_element_draws` :154–165; planets :1131–1295; moons :1659–1823 with
  `central_mass` the planet's). Each tick `author_book_driven` (`crates/sim/src/stub/regions.rs:1397–1453`) evaluates the
  movers `moving_children(subtree, hosted)` (`worldgen/forest_query.rs:32–41`) — a hosted realm's direct `Orbital`
  children only, so **a moon is authored by its planet's shard, in the planet's frame**.
- **The placement**: `FramePlacement` (`crates/core/src/frame.rs:44–67`) already holds `orientation` and
  `angular_velocity` ("drives the velocity transform's Coriolis term for rotating frames (planet surface, spinning ship)");
  every body's row writes IDENTITY and ZERO (`frame.rs:82–99`; `placement_row` `crates/sim/src/stub/placement.rs:132–168`);
  a driven child (a hull) already carries its integrated attitude and spin (`state.orient`, `state.spin_radps`).
- **Crossings**: `transfer_frame` (`frame.rs:192–292`) already composes a rotated, spinning frame exactly (the Coriolis
  lever term at :250–251, :273), tested (`frame.rs:540`, `:578`, `:703`, `:800`).
- **What carries it**: `HopRow{placement}` (`crates/wire/src/session_flow.rs:718–724`) carries facing and spin;
  `StampedPose` (`crates/core/src/pose.rs:919–924`) has no angular velocity; the gateway's relayed hop writes ω = 0, the
  ledgered P10 owe (`crates/connection-plane/src/window.rs:1083–1097`).
- **The charter**: `BodyCharter` (`crates/core/src/look.rs:109–165`) holds `day_s` (tidal lock = the orbit's period),
  `obliquity_cos_q1024`, `ecc_q16`, `year_s`; drawn by `worldgen/charter.rs` (`spin_s` :373–381, `obliquity_cos`
  :398–405); NO pole azimuth and NO spin phase; the pole is fixed at the planet frame's +Z (`terrain/src/height.rs:237–243`,
  "an obliquity the parent authors per body is a later slice"). Both the planet's shard (`boot_charter`) and the client
  derive the charter from the seed.
- **Integrators**: `advance_driven` (`crates/sim/src/stub/drive.rs:139–182`) — no Coriolis or centrifugal term; the ambient
  pull is NOUGHT (`ambient_of`, `placement.rs:80–85`, "BOTH NUMBERS ARE ZERO TODAY"); a walker is kinematic in its realm's
  frame (`dot.rs:495–549`).
- **The sun**: the client lights each realm from the brightest luminous row in its own render space (`terrain.rs`
  `sun_from`), so a turning facing alone makes the sun cross the sky; the climate reads daily-mean insolation by latitude
  and season (`terrain/src/seasons/sun.rs`), no hour of the day; the tools take the sun as minus the planet's position in
  the planet frame "while the planet does not spin" (`crates/bins/src/lib.rs:1137–1140`).

## 3. The design (revision 2): ONE LAW, its parent's physics writes every placement

### 3.1 One law for every child, not one per kind

Every child a parent holds has ONE law in its parent's physics (SL4): **a state (position, velocity, attitude, spin), the
child's own input (M2: acceleration and torque per tick, in its own frame), and the parent's ambient (gravity now, drag
later)**, integrated each tick. The CLOSED FORMS are this law's exact solution at zero input: Kepler for a body under its
primary's gravity alone, and a constant spin about a fixed pole for a body with no torque — so a generated body is
evaluated in closed form (Category A, `f(seed, tick)`, never accumulated) and a hull, a suit, a rock or a station is
integrated (Category C, checkpointed), by the SAME law, chosen by whether the child has input (SL4: "derived from whether a
child actually has motion — never declared per shard kind"). The parent writes `FramePlacement{origin, velocity,
orientation, angular_velocity}`, the four fields the type already holds; the crossing path never learns which form wrote
a row.

### 3.2 The spin law of a generated body (Category A)

- `orientation(t) = Q_pole · R_z(ω·t + φ)`, `angular_velocity = ω · (Q_pole · ẑ)`; `ω = 2π / day_s` with `day_s` the
  SIDEREAL period (`charter.rs:373–381`; the home planet's 259 597 s = 72.11 h; its SOLAR day 72.65 h).
- `Q_pole` is built on the ORBIT's own node frame, `R_z(Ω)·R_x(i)·R_z(α)·R_x(ε)` (`celestial.rs:249–251`): the obliquity
  `ε` from the charter (measured from the orbit's normal, as the climate reads it, `seasons/sun.rs:4`), about an AZIMUTH
  `α` counted from the ascending node.
- A TIDALLY LOCKED body: its pole is its orbit's normal (the Cassini state: `ε` nought — its charter's tilt word agrees,
  the climate reading the same), `ω` its orbit's mean motion (not the whole-second `day_s`, whose rounding drifts the face
  6.5° every thousand orbits), `φ` so its +X faces its primary at periapsis.
- A retrograde body (`cos ε < 0`, drawn, `charter.rs:230–237`) turns the other way; its solar day is
  `day·year/(year + day)`.
- THE TWO NEW DRAWS (`α`, `φ`) come from a NEW salted, position-addressed stream on the PARENT's side
  (`child_seed(seed, SPIN_SALT, …)`): no existing draw, charter word or pin moves.
- A moon's own orbital plane against its planet's new pole (regular moons orbit in their planet's equatorial plane; today
  they are drawn about the parent's +Z) — REGISTERED, decided at the moons' slice.

### 3.3 The ambient: gravity, as an injected field

Gravity is per child, not one vector per realm (today's `Ambient` is "the same for everything", `drive.rs:112–119`): the
parent's physics evaluates a FIELD at each integrated child's position — its own body's `G·M/r²` plus the generated bodies
whose pull there passes a stated share (a LOOKUP of the few near ones, never a walk of all children: SL9) — injected into
sim as an opaque function, as `MotionFn` is (sim may not name vd-physics: `motion.rs:7–9`).

### 3.4 Inside a turning realm: THE SPIN RATE, never the angle (Q1)

Once a planet's facing turns, its realm's frame is the ground's (V12). Its integrated children then move in a turning
frame, where Newton's law carries the Coriolis `−2Ω×v` and the centrifugal `−Ω×(Ω×r)` terms (0.0256 m/s² at 528 m/s,
3.715 mm/s² at the home equator; recomputed). Without them ballistics and orbits are wrong (an orbit would stand still
over the ground). **The terms need only `Ω` in the realm's OWN axes, the constant `(0, 0, 2π/day_s)`: no angle, no phase,
no told placement** — a fact about what the body IS (like its mass, M2a), which its climate already reads
(`climate.rs:333`, `seasons/chain.rs:380`). G-SPIN-AGREE: the rate the star system turns the planet by equals the rate the
planet's physics reads. Whether that rate is lawful to the planet under B136 is Q1. The same law holds in a spinning hull
or station (its own `Ω` from its own spin): HR4's G-IDENTICAL on a planet and a spinning hull.

The ground is a SPHERE, not the equipotential a turning body would settle to (its bulge ~3 km is not in the recipe), so
the centrifugal term has a sideways part, `Ω²R·sinφ·cosφ` = 1.86 mm/s² at 45°: loose things drift toward the equator
(3.3 m a minute for a hull pushing straight up). Q5.

### 3.5 The moons: the PRIMARY apart from the realm PARENT (Q2)

Today the planet's shard authors its moons in the planet's frame. Once the planet's frame turns, a moon's closed form
there needs the planet's angle — which the planet may not count (B136) and its placement machinery may not name (SL1
clause 5). Two lawful roads, Q2:
- **(a) The star system authors every generated body**, a moon's Kepler about its planet's closed-form position; the moon
  becomes the planet's realm SIBLING. A **primary** relation kept apart from the realm parent is what the charter (the
  tidal torque — read today from the realm parent, `charter.rs:171–184`: re-parented as is, the home planet's tilt would
  flip from 55° to about 125°, Λ ≈ 41), the formation zone (`charter.rs:126–146`), the moon count and the motion bounds
  read, so every charter stays byte-identical (a gate). The planet's bound shrinks inside its moons' orbits (home: from the
  9.9 × 10⁸ m sphere of influence to under ~3 × 10⁷ m; its synchronous orbit at 8.8 × 10⁷ m and flights past ~4.8 radii
  fall in the system's frame); the tides lose their closed form inside the planet (the moon becomes a sibling it is never
  told of) — registered, a later statement.
- **(b) The planet is two realms**: an INERTIAL planet realm (its moons, its orbits, its far space) and a TURNING ground
  realm inside it (the terrain, the air, the surface), whose spin the planet realm authors as any parent authors a child's
  spin. No realm counts its own angle; the moons stay; the tides stay closed form in the planet realm. A new realm level
  under every body; a crossing between the air and the planet's space at up to 153.5 m/s; and the planet realm (not the
  star system) then sets the ground's spin.

### 3.6 The planet's own sun for the weather (Q3)

The LIGHT needs nothing new: the client lights a realm from the drawn star in its own render space, so the sun crosses
the sky once the facing turns (the client derives no pose: the season's LOOK on the client comes from the composed
picture, never from the seed — WQ4 (b′)'s client almanac is withdrawn). The server's WEATHER needs the SEASON (where the
planet is on its orbit) and the HOUR (how it faces): the planet may count neither (B136). Q3:
- **(a) The weather reads the placement its parent TOLD it** (SL1 clause 2, an instrument used only by the weather, the
  melt and the light — B36 Q17's fence kept, "evaluates from the elements" replaced by "reads what it is told"). It needs
  the DOWN arm that does not exist yet (`HopRow` rides only shard → gateway; `DOWNWARD_STATEMENTS` is empty): **an SL6
  ask** — what: the placement the parent authored for the child (position, velocity, facing, spin, instant), from the
  parent to the child, per tick to a running child only; why the child cannot compute it: B136 forbids it; doing without:
  no season and no hour in the weather — built with D-SL1-2's three fences (the staleness fence: a reading past its bound
  is refused and the weather holds its last hour, said aloud). SL9: a row per RUNNING child per tick (the M2/R6 down lane),
  the cost measured on a wide system.
- **(b) The weather has no hour and no season** (today's daily-mean climate), until a later ruling.

The told position places the sun only where the star stands at the parent's origin (one star); a binary's second star is a
sibling the planet is never told of — registered.

### 3.7 What else changes

- **A hull's spin across a crossing**: the exterior hand-over ships the spin in the SOURCE frame's axes and installs it
  unchanged (`exterior.rs:142`, `:226`); it must rotate into the destination's axes and subtract the frame's own `Ω`
  (M-A: a crossing never changes a motion). `StampedPose` (`pose.rs:919–924`) has no `ω`, and the gateway's relayed hop
  is built from it (`window.rs:1083–1097`): carrying the spin is a WIRE change — **an SL6 ask**.
- **The 29.4 AU reach** of a rotated row (`frame.rs:150–164`, 2⁴² m): from a turning home planet the outermost planet's
  apoapsis can sit 29.5 AU off and its row is refused; a brighter star's outer planets always would be. The reach must
  grow (the step of the rotated separation) before the first planet turns.
- **Velocities in a turning frame carry `−Ω×r`** (726 m/s at 3 × 10⁷ m, 23.8 km/s at 9.9 × 10⁸ m): M-B's interest
  widening by closing speed and M-D's swept sizes read them; a turning realm's bound is derived with this in view and
  measured in G-CROSSING.
- **A STRUCTURAL FENCE for B136** (SL4's shape, with an observed-failing control): the planet's shard may not evaluate its
  own orbit or spin law (today it builds its own lineage subtree and holds its own elements, `generate.rs:1330–1345`).
- **The still-planet tools and gates** (`home_orbit`, `bins/src/lib.rs:1137–1150`, ~20 examples; the picture gates'
  "within a day of genesis" assertions, `terrain_pictures.rs:1629–1635`, `:2997–3001`; `terrain_moving_eye.rs:2606–2609`,
  `:3570`): every stand pins a TICK and reads the facing at it (the sun moves 4.95° an hour); B19's "star 15° up" and B36
  Q16's stands re-derived; the frozen references re-frozen once on the owner's look.
- **A known-answer test** for `transfer_frame`'s spin terms (a point at rest on the turning equator reads `Ω×r` in the
  system): today's tests pass a matching sign error on both sides.

### 3.8 What the picture gains

The sun crosses the home planet's sky once a SOLAR day (72.65 h); the far stars once a sidereal day (72.11 h); the seasons
move the sub-solar point over ±55°; night falls; the frozen references re-freeze once on the owner's look.

## 4. The questions only the owner can answer

**Q1 — The spin RATE.** Is the spin's RATE about its own pole — a constant fact of what the body is, like its mass — lawful
to the planet's own physics for the turning frame's two terms (never its angle, never its phase, never its told placement)?
(a) YES, **recommended**: correct flight, ballistics and orbits inside every turning realm, the same law in a spinning hull;
(b) NO: no turning realm can hold correct free flight (a thrown rock and a low orbit go wrong), unless Q2 (b) leaves the
ground realm with no free flight in it.

**Q2 — The moons.** (a) The star system authors every generated body; the moons become the planet's siblings, the PRIMARY
relation kept apart from the realm parent (every charter byte-identical); the planet's realm shrinks inside its moons'
orbits; the tides inside the planet wait for a later statement — **recommended**: it keeps B136's letter (the star system
sets every body's position and spin) and one level of realms. (b) The planet becomes an inertial planet realm with a
turning ground realm inside, whose spin the planet sets; the moons and the tides stay; a new realm level under every body.

**Q3 — The weather's season and hour.** (a) The weather reads its TOLD placement, through a new down arm (an SL6 ask, the
D-SL1-2 fences, a row per running child per tick) — **recommended**; (b) no hour and no season in the weather until a later
ruling.

**Q5 — The centrifugal on a spherical ground.** (a) The sphere stands for the equipotential: the effective gravity is
normal to the ground (the centrifugal's sideways part folded away, a stated approximation consistent with the static sea
on a sphere) — **recommended**; (b) the sideways part kept (loose things drift to the equator, the sea stays a sphere —
inconsistent); (c) the bodies become oblate (a world change: the recipe, the sea, every first solve).

(Q4 of revision 1 is settled by the design: the two new draws on a salted parent-side stream move no existing value.)

## 5. The slices (each with its gate; the owner's look at the end of 5.3)

1. **5.1 The spin law** — the parent-side draws, the closed form in the movers, the locked bodies, the reach of rotated
   rows, the spin across a crossing (Q-dependent wire asks), the fence of §3.7; G-SPIN (the far stars turn once in the
   sidereal `day_s`, the sun once a solar day, at every latitude; a locked body's face holds within a stated drift),
   G-SPIN-AGREE, the known-answer test, the pins.
2. **5.2 The law's integrated half** — the gravity field (§3.3), the turning terms (§3.4, Q1, Q5); G-ORBIT (a hull released
   at circular speed stays in orbit within a stated drift over N turns, in the system and in a turning planet), G-HOVER,
   G-IDENTICAL on a planet and a spinning hull.
3. **5.3 The moons and the sun** — Q2's road, Q3's road; G-CROSSING at the equator and at the planet's bound; the moving-eye
   gate on a turning ground; the stands by tick; the references re-frozen on the owner's look.

## 6. What stays registered

Precession and nutation; drag and the medium; collisions; the band re-solve and the early hand-over (M3, M-D); a moon's
equatorial plane; the tides under Q2 (a); a binary's second sun; the storm list and the clouds' drift (the weather design,
after this).

## 7. The reviews (2026-10-27), answered

Two adversarial reviews (ground laws; code and physics) found: revision 1's Q1 (a) broke SL1 clause 5 (the integrator
that writes the children's placements would have read the told placement) — now Q1 is the RATE alone; the down lane does
not exist (an SL6 ask, now stated in Q3); SL9's per-tick rows and gravity walk (now a lookup, a measured cost); B136 had no
structural fence (now §3.7); Q2 (a) re-parented as drawn flips the home tilt 55° → ~125° and shrinks the bound 33-fold
(now the PRIMARY relation, priced); Q3 split into season and hour, its SL6 ask stated, WQ4's client almanac withdrawn;
"generic" was per kind (now one law, closed forms its zero-input solution, G-IDENTICAL); the sidereal and solar days were
mixed (now named); a locked body's tilt (now the Cassini state); a hull's spin across a crossing, the 29.4 AU reach, the
turning frame's closing speeds, the sideways centrifugal, the still-planet gates — all now in §3.7 or Q5. Citations
corrected: the client holds the charter its realm STATES (it derives none); a parked child carries its berth's facing; the
transfer tests do not pin the spin's sign.

## 8. The owner's answers (ruling B137, 2026-10-27), and what they change

- **Q1 — the rate FROM THE PARENT** (*"It's ok to read it from the parent, but not generate or apply by itself"*): §3.4's
  terms read the angular velocity in the TOLD placement (the down arm of Q3), never the planet's own charter `day_s`; the
  planet never applies a spin to itself. A stale or absent reading: the terms hold the last told rate within its bound, then
  the physics says so (SL1 clause 6). G-SPIN-AGREE reads the told rate against the parent's. OPEN for the next ruling: the
  world's static solve and climate read the charter's `day_s` today (the winds' Coriolis, the cells' count) — the charter
  is the body's own statement (V13 L12); whether that counts as "generating" the rate under this answer is asked at the
  build.
- **Q2 (a)** as §3.5 (a); **Q3 (a)** as §3.6 (a), the down arm an SL6 YES; **Q5 (a)** as §4.
- **The build's order** (each a gate before the next): (1) the foundations that turn nothing — the known-answer test of
  `transfer_frame`'s spin terms, the reach of rotated rows past 29.4 AU, the spin across a crossing (`exterior.rs`), the
  structural fence of §3.7; (2) the down arm (Q3) with its fences; (3) the moons as the star system's children with the
  PRIMARY relation (every charter byte-identical, a gate), the planet's bound; (4) the spin law in the movers and the new
  parent-side draws (the world turns: the pins, the stands by tick); (5) the integrated half — gravity as a field, the
  turning terms from the told rate, G-ORBIT, G-HOVER, G-IDENTICAL; (6) the weather's season and hour from the told
  placement; the owner's look and the re-freeze.
