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
inconsistent); (c) the bodies become oblate (a world change: the recipe, the sea, every first solve). ★ AMENDED 2026-12-12
by PH-Q2 (built at the physics track's slice S1.2): (a)'s aim stays, by a field and not a fold — the centrifugal term is
whole, and the planet's field carries one quadrupole part that makes the sea's sphere level (`law::level_pull`,
`drive::RealmLevel`). The fold named below in §13–§14 is gone.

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

## 9. Progress

- **Step (1) BUILT (2026-10-27)** — nothing turns yet, no world or pin moves: the spin's known answer
  (`frame::tests::a_point_on_a_turning_equator_moves_at_omega_cross_r_in_the_system`); a crossing carries the spin with the
  pose (`frame::transfer_motion`, the sim's `flush_motion_for_dest` / `place_arriving_motion`, the hull's exterior); the
  picture's fold past the 29.4 AU reach (`frame::transfer_frame_for_picture`, the gateway's composition); B136's fence
  (`crates/bins/tests/own_motion_fence.rs`). The registry: D-SPIN-1. NEXT step (2), the down arm.
- **The down arm's place (2026-10-27)**: D-SL1-2 binds the told placement to land "with the first consumer that needs it …
  its own slice, with the three fences in the SAME slice"; its consumers are the turning frame's terms (step 5) and the
  weather's hour (step 6), so the arm is built WITH step 5's consumer, not before it. Step (3) comes first.

## 10. Step (3) measured: the moons and the planets' bounds (2026-10-27)

`cargo run --release -p vd-bins --example moon_bounds` on THE world's home system — every planet holding moons, its realm
bound today (its sphere of influence), and the bound it needs to stand apart from its moons once they are the star
system's children (the innermost moon's periapsis less that moon's own bound):

| planet | look (km) | bound today (km) | moons | innermost moon (planet radii) | bound needed (km) | shrinks |
|---|---|---|---|---|---|---|
| HOME 4030…4909 | 6 371 | 988 650 | 1 | 4.90 | 30 155 (4.73 radii) | 32.8× |
| 6548…8820 | 4 612 | 1 041 500 | 1 | 7.72 | 34 615 | 30.1× |
| 17734…6003 | 37 922 | 2 561 800 | 2 | **0.91 — INSIDE THE PLANET** | 33 528 (0.88 radii) | 76.4× |
| 6319…1384 | 17 081 | 5 828 600 | 3 | 2.57 | 42 780 | 136× |
| 14964…9458 | 4 826 | 3 978 700 | 1 | 20.9 | 97 497 | 40.8× |
| 8033…9929 | 44 545 | 8 048 300 | 1 | 4.45 | 191 640 | 42.0× |
| 14168…7943 | 28 110 | 151 050 000 | 6 | 6.24 | 173 560 | 870× |

**A DEFECT FOUND (already in today's world):** the satellite ladder starts at the fluid Roche radius in its MASS form
(`taxonomy::roche_radius_m`, the planet's radius cancels), which for a puffy planet lies UNDER the planet's surface — so
the first rungs orbit inside the planet. THE world (`worldgen::tests::diag_moons_inside_their_planet`): **12 815 of 935 224
moons (1.4 %) have their periapsis under their planet's surface, on 12 697 of 478 841 moon-holding planets; the deepest at
0.35 of the planet's radius.** The home planet's moon is not one of them. A planet's realm cannot stand inside its moons
while a moon orbits inside it, so step (3) needs the cure first — by law, the satellite disc's inner edge is the larger
of the Roche radius and the planet's surface (a moon cannot orbit inside its primary); a world change for those planets'
moons (their orbits, masses, bounds; their planets' tilts through the tidal torque) — the owner's word.

**THE CURE BUILT (ruling B138, corrected "as ruled")**: `generate::append_moons` starts the ladder at the larger of the Roche
radius and the planet's surface. THE world after it: **910 358 moons on 462 304 planets, none under its planet's surface**
(141 130 planets' ladders moved — the first statement of B138 that only the 12 697 planets with a moon inside would change
was wrong and was corrected to the owner, who kept the law as ruled).

**STEP (3) BUILT (2026-10-27), the world's first move of this arc:**
- A moon is `Placement::Satellite { primary, orbit }` — the STAR SYSTEM's child (`parent` = the system), its planet its
  PRIMARY (`worldgen::primary_of`), its own orbit about the planet (`own_orbit_of`); `orbital_of` stays the orbit about the
  parent's origin (a planet's), so nothing reads a moon as a planet.
- The motion law's new arm `Motion::Satellite { primary, orbit }` (the two closed forms added; its worst instant both
  apoapses in line; its closing speed both periapsis speeds). Every mover roster is a roster of MOTIONS
  (`moving_children`, `moving_children_for_config`, `all_movers_for_config`, `shard_boot_world*`, the bins' boot worlds,
  `motion::motion_fns` into the shard); a planner that wants the planets reads `Motion::kepler_elements`.
- THE PLANET'S BOUND (B137 Q2): the smaller of its sphere of influence and the ROOM inside its moons — each moon's periapsis
  less its own bound and both containment bands' outer edges (`append_moons`' answer, set where the planet is emitted); the
  system shell's solve keeps the sphere of influence at the mass cap, so no star, galaxy or mass cap moves. The home
  planet's realm ends at **30 127 km (4.73 of its radii)**; THE world's moon-holding planets reach **at least 1.60 of their
  radius, 3.98 at the median**; on the test world 102 planets end inside their moons, every one beyond its ground.
- THE CHARTERS ARE BYTE-IDENTICAL for every body whose moons did not move (the home planet's 55° tilt, its moon's words:
  `home_body_pin` green): the charter, the formation zone and the census read the PRIMARY, never the realm parent.
- The physics crate's 228 tests green (18 re-stated for the new shape: the moons by their placement, the D-REAL-1 shell as
  SOI-or-room with the realm holding its ground, the moon at depth THREE under its system, the child lookup's widest answer
  13 → 68 since a system's children now include its moons — the before/after equality holds exactly).
- The flight planners and gates read the planets (the roster's inner and outer bodies, the corridor laws with each planet
  grouped with its moons' reach, `flight::rendezvous_into_body` for a moon); the look gate's planet park restored to the
  (bound, reach) window its own assert foresaw, its moon chase and the lift out landing in the system. THE RENDER AND
  CLUSTER GATES ARE NOT RUN (B74): they wait for the owner's word.
- Found and cured beside it: the `vd-tests` crate had not compiled since commit 342bad8 (the gateway's `fine_lead` never
  stated by its two fixtures).

**THE SATELLITE MADE GENERIC (2026-10-27, after the owner's reminder "we don't build sims — all experience is generic and
seamless, based on laws")**: `Motion::Satellite { about, primary, orbit }` — the primary NAMED (`about`, a sibling realm)
and moving by its OWN motion (`primary: Arc<Motion>`: a planet's orbit, another satellite's chain, any kind), so a moon of a
moon, or a body about any moving thing, is the same arm at any depth (`motion::tests` proves two levels); the forest lowers
every body in its order (`worldgen::motions_by_realm`: a primary is lowered before its satellites) and the planners read
the primary by its realm, never by comparing orbits. Measured green after it: physics 228, sim (the relay pin re-based
2213 → 2692 B: the home system's moons ride its batch), the bins roster and boot, `home_body_pin`, `own_motion_fence`,
`one_containment_answer`, core 387; clippy clean on every touched crate.

**SL9, REGISTERED**: the star system's placement writer evaluates EVERY mover each tick (it did for its planets before);
the moons now join that walk (THE world: ~3.9 moons per system on average (910 358 over 233 222 systems), the home system 14). The cost grows with the
child count — to be measured on a system with many children and cured by evaluating only the children some interest needs,
before any system holds hundreds.

**FOUND, NOT MINE**: `vd-connection-plane`'s `gateway::tests::a_peer_below_the_protocol_floor_is_closed_with_the_floor_named`
expects floor 36 against the wire's 40 (a stale expectation); the release run's two `should_panic` tests rely on
`debug_assert` (they pass in a debug build only).

## 11. Step (4)'s design addendum: THE PARENT'S MOTION STATEMENT (ruling B139, 2026-10-27) — for review, no code yet

### 11.1 What leaves the charter, and what stays

B139: everything about WHERE a body is and HOW it moves is its star system's statement; the charter keeps what the body IS.

| word (today's `BodyCharter`) | after B139 | why |
|---|---|---|
| `day_s`, `obliquity_cos_q1024`, `CHARTER_FLAG_TIDALLY_LOCKED` | **the parent's statement** | the spin: its rate, its pole, its lock |
| `year_s`, `ecc_q16` | **the parent's statement** | the orbit's shape (no phase: §11.2) |
| `insolation_q12` (and the star's class in `flags`) | **the parent's statement** | the parent's light at the child's mean distance |
| `t_eq_mk`, `t_surface_mk`, `tau_ir_q12` | **the child's laws over the stated light** | the temperatures and the greenhouse, computed by the child from the told insolation and its own albedo and air, and stated in its charter as facts about its own surface (law outputs, never the told words passed on) |
| gravity, density, escape velocity, albedo, air (`mu`, scale height, `p_surf`, `tau_vis`), water, sea offset, elastic thickness, the air/solid/sea flags | **the charter** (unchanged) | what the body IS — its formation history (the water's formation zone, the taxon) is the generator's draw-time history, not a position |

### 11.2 The statement carries no phase

SL1 clause 3 forbids a child to compute its own placement, and B136 made it binding: the static statement carries the
orbit's and the spin's SHAPE (year, eccentricity, mean-distance insolation, period, tilt, lock) and NEVER a phase (no node,
no periapsis argument, no mean anomaly, no rotation phase, no pole azimuth) — so the child cannot evaluate where it is or
how it faces at a tick. Where it is and how it faces NOW reach it only as the stamped, read-only live placement (B137 Q3's
down arm, per tick), used by the weather's hour and season and the turning frame's terms (B137 Q1).

### 11.3 Who computes it

The star system's shard, for every child it authors, from the one generator — the same laws (`spin_s`, `obliquity_cos`
with the torque of the child's own satellites through the PRIMARY relation, the orbit's period and eccentricity, the
insolation of the system's star at the orbit) and the same draws, so every word is the integer the charter held: THE
STATIC WORLD DOES NOT MOVE (gate G-WORDS-SAME). Offline tools (the benches, the examples, the pins) are the generator, not a
realm: they call the same parent-side function directly.

### 11.4 How it crosses (B139's SL6 YES, the two lanes it named)

1. **Parent → child shard: `MotionTold`** — a new `InterShardFlow` arm, the static half of B137 Q3's down arm: the motion
   statement, its parent's fence and the world version, sent on the child's spawn and on change (never per tick); the child
   applies it only from the node the directory names as its parent (the lineage statement's rule); its first consumer is the
   child's static solve, so D-SL1-2's three fences land with it (§11.6).
2. **Parent → gateway → client**: the parent's STATIC ROSTER rows (the reliable once-and-on-change lane, slice S10) carry
   each child's motion statement beside its placement; the gateway hands it to every client with the composed picture of that
   child; the client builds the child's solve words from the CHILD's charter (its own look bag) and the PARENT's statement.
3. **One hop**: the child never restates the told words — its charter drops them (a wire schema change of `BodyCharter`,
   PROTO_MINOR bumped, the floor raised with it: an older client cannot read the new charter).

### 11.5 The waits

- The child's shard boots, holds its identity charter, and DOES NOT START its first solve (nor its climate record) until the
  told statement arrives; its parent runs whenever it does (SL7: a live child keeps its parent alive). Its store keys its
  solved world by the statement's digest with the generator version, so a changed statement (a new world) solves again and
  an equal one reads the store.
- The client draws no static shape of a body until it holds both halves (the child's charter and the parent's statement);
  the loading screen already waits for "complete" (B86) — the statement joins that condition.

### 11.6 The fences (D-SL1-2, built in the same slice)

1. **The type fence**: `BodyCharter` carries no motion word (compile time); the solve words are built only by
   `solve_words(charter, told)` from a `MotionTold` the child was told — no constructor from the child's own forest.
2. **The vocabulary fence**: `MotionTold` joins `SL1_TOLD_PLACEMENT_VOCABULARY`; the module fence keeps it out of the
   placement, containment and crossing machinery; the wire pin admits it as a DOWNWARD statement.
3. **The staleness rule**: the static statement carries the world version and the parent's fence; a statement from a deposed
   parent or an older world is refused and counted; the live placement keeps its per-tick bound (§3.6).
4. **B136's fence widened**: the planet's shard reads no orbital element of its own outside the generator's identity
   derivation (`own_motion_fence.rs` grows a case: the child's solve words equal the generator's only through the told
   statement).

### 11.7 Gates

- **G-WORDS-SAME**: for the home planet, its moon and the desert world, the words assembled from the charter and the
  parent's statement equal today's pinned solve words, byte for byte (`home_body_pin`, the terrain pins) — no first solve
  repeats.
- The wire pins (the arm, the charter's schema, the floor), HR5 on the new code, the cluster login (the waits) — then step
  (4)'s turning (the pole azimuth and phase as new parent-side draws, the spin law in the movers, the live down arm) and the
  gates after it (B139 item 2).

### 11.8 The review (2026-10-27), answered — §11 revised

One adversarial review (the ground laws and the code). ADOPTED as corrections:
- **The client lane** (§11.4 item 2 was wrong): the static roster carries only children that do not move
  (`sim/stub/regions.rs` `rebuild_static_rows*`), so no planet or moon would ever reach a client. The statement crosses to
  the gateway on a NEW reliable, on-open and on-change `ShardToGateway` arm carrying the in-range children's statements,
  movers included (B139's SL6 YES "through the composed picture"); the client gains its arm; `RealmSnap` stays a placement.
- **One arm, the reserved spelling**: `PlacementTold` with a static part (the motion statement) and a live part (the
  per-tick placement), not a second `MotionTold`; the parent-side builder stays outside the SL1-fenced modules.
- **"No phase" is not a fence by itself**: the planet's shard builds its system's whole contents (its own elements with
  their phases among them). Fence: a source scan over the serving code (the shard binary, the bins serving functions, sim,
  client) for `orbital_state|kepler_elements|home_orbit|home_system_world|moving_children_for*|all_movers*`, an observed-
  failing control, `shard_boot_world*` only with `hosted == own realm`, a physics identity API that returns charter words and
  never `OrbitalElements`.
- **The wire fences see motion words**: the statement type joins the intershard pin's placement types with a planted
  control; a TLV-tag allowlist over self-look bags; the charter's TLV tag 6 TOMBSTONED and a new tag for the reduced charter
  (postcard does not check trailing bytes, so a reused tag misreads silently); `DevBodyCharter`, vdctl, the version ledger.
- **The waits made live-safe**: the planet's "waiting for my statement" is work in hand only while the statement is
  OWED (its parent runs); a body whose statement cannot come (no seed motion, a word out of its unit) gets a "no statement"
  answer that ends the reason; the statement is applied only from the node the directory names as the PARENT realm's (not the
  exterior head, which only ships have) with the parent's fence; the parent re-sends on every child-head read until the child
  acknowledges; a far planet's view now needs its system's shard running — measured against B87/B88/B86 item 6.
- **The store keeps its key**: a row of the FULL solve words' digest beside the artifact head; absent or different ⇒ the
  solve runs again for that body only, equal ⇒ the store is read. This also cures a LATENT defect: B138 changed far planets'
  tilts (through the torque of their moved moons) without a key change, so their stored artifacts may be stale today.
- **The star's class bits leave the charter** (read by nothing but a pin): dropped, not moved; the star states its own class.
- **SL3's text is amended by B139** for the light (the insolation) on the parent's per-child statement — recorded so.
- **A locked body's tilt**: §3.2's "the pole is the orbit's normal" was WRONG — a tidally locked body keeps a tilt to its
  orbit's normal (the Moon's 6.7°, Cassini state 1); the home moon's drawn 18° stands, its rotation rate its mean motion,
  its face toward its primary on average (a libration in latitude). No world change; `obliquity_cos`'s missing lock branch
  registered for the climate law's own review.
- **The joint refusal kept** (a word out of its unit drops the whole statement, as today the whole charter); the lock bit
  joins the solve words' flags; a moon's year and eccentricity are about its primary (registered for the climate's seasons).

OPEN — the owner's word (§12).

## 12. The owner's answers (ruling B140) and step (4a)'s build order

B140: the star system computes each child's WHOLE charter (the one generator's laws, the same unrounded numbers, so every
word is today's) and STATES it; the planet holds a TOLD charter, draws itself from it and no longer states its physical
facts; the client takes a body's charter from its parent's statement; only a look that reads motion words waits.

So §11.1's split is moot — the charter stays ONE type, its CARRIER moves from the child's self-look bag to its parent's
statement. Step (4a), in order, each with its tests:
1. **The parent-side charter** (physics): `charters_of_children(subtree, parent)` — the charter of every child the parent
   authors, by the one generator (today's `charter_in_forest`, now the parent's); the identity API returns charter words and
   never `OrbitalElements`.
2. **The wire**: `InterShardFlow::PlacementTold` (the reserved spelling; its STATIC part now: the child, its charter, the
   world tag, the parent's fence — its live part with step 5), in `DOWNWARD_STATEMENTS`; a new reliable on-open and on-change
   `ShardToGateway` arm carrying the in-range children's charters, movers included; the self-look bag's charter tag
   TOMBSTONED (a planet states no charter); the version ledger.
3. **The parent's sending**: on every child-head read (the lineage statement's rhythm) until the child is live, and on
   change; to the gateway on a window's open and on change.
4. **The child's holding**: applied only from the node the directory names as its parent realm's, with the parent's fence;
   a told charter of another world refused and counted (D-SL1-2 fence 3 for a static statement).
5. **The deferred boot**: the planet's body, surface statement and artifact boot built when the told charter lands, not at
   boot; "waiting for my charter" is work in hand only while its parent runs; a body whose charter cannot come answers "none".
6. **The client**: a body's charter from the parent's arm; the ground draws when it and the tiles arrive; the snow line when
   its words do.
7. **The store**: a digest row of the full solve words beside the artifact head — absent or different ⇒ that body solves
   again (cures B138's latent far-planet staleness); equal ⇒ read.
8. **The fences**: the SL4-shaped source scan over the serving code; the wire pins; B136's fence widened.
Then step (4b): the turning (the pole azimuth and phase as new parent-side draws, the spin law in the movers, the live
down arm), and the gates after it (B139 item 2).

### 12.1 Step (4a) built (2026-10-27)

Items 1–6 and 8 built as listed (the registry's D-SPIN-1 names every part): the parent-side charters; `PlacementTold`
(`Told::Charter`) and `BodyStmt::Charter` at mesh minor 42; the parent tells on every head read and states on the window
lane for the children in range; the child holds with its fences; the gateway composes the parent's charter and the realm's
own sea (`TAG_SEA`) into the realm's look, so a client's bag is the one it read before; the body start deferred to the
told charter (`vd_bins::body_start`); the source fence over the serving code; the gateway refuses a charter a realm states
about itself (SL1 clause 3: `without_own_charter`, so only the parent's reaches a client even from a shard of an older
build). Found and restated beside it: the wire's and the gateway's floor pins still named 36 and minor 39 (the floor is 40
since minor 40). Item 7 built under ruling B141: the digest of the full solve words beside each stored world, written in
the world's one commit; other words or no row solve that body again — the stores made before it solve once. MEASURED in
the cluster (2026-10-27): the home planet started with `reason=OtherWords`, solved in 87 min on its shard's share of the
cores and landed with the digest it held before (`[0xddad33b972ca7ebb, 0xfcb3cec06fe711ba]`), the moon likewise
(`[0x9777a5f401ef7c7e, 0xcb6fb17ca86e32f3]`) — the told words are the stored ones, so the fine tiles stay valid. Tests green: core 390, wire 107+7, physics 229, sim 684 (the two release-mode `should_panic` artefacts aside),
gateway 292, the bins pins, roster, boot, containment answers and fences; clippy clean.

### 12.2 Step (4b) — the world turns (2026-10-27, in progress)

Built: the spin law (`vd_physics::spin`: §3.2's pole, the sidereal day, the locked body turning with its orbit — a drawn
tilt past 90° on a locked body is the same seasons' tilt turned the orbit's way, since a body cannot be locked against its
own orbit — its meridian toward its primary at periapsis); `Motion::Turning` (any path with its spin; a satellite reads its
primary's centre only, never its attitude); the azimuth and the phase from a new SPIN stream on the parent's side (no
earlier draw moves); every mover with a charter turns, its charter computed over its parent's family alone (the galaxy-wide
roster a lookup a parent, never the forest). On THE world: the home planet turns once in 259 597 s about a pole leaning its
tilt word from its orbit's normal; free and locked bodies both present (`the_home_system_turns_its_bodies_by_the_charters_it_
states`). The stands and the gates read the star in the planet's OWN axes (`vd_bins::sun_in_body`), and the picture gate's
"within a day of genesis" became "the star within a degree of the stand's" (the star crosses a degree in about twelve
minutes now).

A read-only sweep of the picture path (sim → gateway → client) found it correct for a turning planet from inside (the sky
turns about the eye: the stars by the sky anchor's attitude, the sun, planets and moon through their parent) and from
outside (the ground, the clouds and the waves drawn by the row's facing); its small findings are registered (D-SPIN-1).

MEASURED in the cluster (2026-10-27, headless, the r15 servers): the home planet read its store (the words agree); every
other body's box now carries its facing; at the 60 km stand the ground and the clouds stand where they stood (the clouds'
masks align best at no shift) and only the light turned with the star; at tick 5 333 the star the client draws stands at
`[0.421328, −0.398988, −0.814427]` in the planet's frame, the spin law's closed form `[0.4213268, −0.3989896, −0.8144268]`
(1.3 × 10⁻⁶ apart, the interpolation buffer's turn) — the still planet's would be `[−0.030, −0.999, −0.024]`. At genesis the
walker's stand sees its star 74.7° up (24.5° on the still planet), the 60 km stand 58.0° (55.5°), and the orbit stand's
ground stands at night (−4.3°): the stands are re-derived by the tick on the owner's look.


## 13. Step (5)'s build plan (2026-10-27) — what the sim holds today, and the order

MEASURED by a read-only map of the sim: the ambient pull is a HARD ZERO (`stub::placement::ambient_of` returns nought for
every realm; `stub::drive::Ambient` is "the same for everything"); driven hulls step by semi-implicit Euler per tick in their
parent's frame, measured from their berth (`centre + pos_m`); walkers on foot are kinematic with a free vertical axis (their
"up" fixed at birth, D-TERRAIN-4); transients re-advance ballistically with no acceleration; a parked hull is stood on the
ground once and a DRIVEN hull has NO ground contact; no Coriolis or centrifugal term exists; no per-tick downward lane
exists (`PlacementTold` carries only `Told::Charter`, on head reads). `stub::placement` is an SL1-fenced module (it may not
name the told placement); `stub::drive` and `stub::told` are not.

The order, each with its tests:
1. **The live told placement** (B137 Q3, SL6 YES): `Told::Placement { placement }` — the parent's authored row for the child,
   its instant and the parent's fence — per tick to each RUNNING child it moves (a row per running child, never a walk of all
   children); the child holds it as a stamped reading in `stub::told` with D-SL1-2's THIRD FENCE: refused past a derived
   bound (the drive's own stale bound), and the consumer says so; the vocabulary and module fences unchanged.
2. **The turning terms** in `stub::drive`: the frame's rate in its OWN axes, `Ω = q⁻¹·ω` of the told placement (B137 Q1),
   handed to the integrator as part of the ambient the fenced module passes along unnamed; Coriolis `−2Ω×v` whole; the
   centrifugal's RADIAL part only (Q5 (a): the sphere stands as the level); a stale reading holds the last rate within its
   bound, then the terms stop and the drive says so.
3. **Gravity as a field** (§3.3): a new opaque core-typed closure beside `MotionFn` (sim may not name the physics crate),
   injected by the composition root — in a body's realm `−G·M·r̂/r²` from the realm's TOLD charter (`G·M = g·R²`, what the
   body IS); in a star system the star's `G·M` (the orbit's central mass) plus the children near the point found by the
   child index's lookup (never a walk: SL9); the galaxy's own field registered. Evaluated at the child's true place in the
   frame (`centre + pos_m`).
4. **The ground under a driven hull** — the owner's question (gravity with no contact sends a hull through the ground).
5. **The gates**: G-ORBIT (a hull released at circular speed keeps its radius within a stated drift over N turns, in the
   system and in the turning planet; the plane's precession under Q5's fold REPORTED), G-HOVER (a hull pushing exactly
   against the effective gravity holds its height), G-IDENTICAL (the same fixture in a turning planet and a spinning hull).

## 14. Step (5) widened by B143–B144: one law for every occupant — the build order

B143: walkers, hulls, suits and loose rocks move by ONE law; B144: the occupant does not change between realms, the physics
does — the legs push where the ground holds it, the suit wherever it is worn; Byerlee's rock friction at the one contact;
the tools' eye wears a suit an autopilot holds (G-HOVER). The order:

- **A. The live told row** — `Told::Row` (mesh minor 43, `ToldRow` on integer grids: micrometres, 2⁻³⁰, picoradians per
  second), per tick from the parent to each running child it holds a node for (`child_nodes`, a short list); the child holds
  it (`stub::told::ToldPlacement`) with D-SL1-2's three fences, the third the drive's own stale bound; the frame's rate in its
  own axes (`q⁻¹·ω`) handed to the integrator as part of its surroundings, which the fenced placement module passes on unnamed.
- **B. The law's parts in core** — the field as an opaque core-typed closure beside `MotionFn` (`FieldFn`: a point and an
  instant → an acceleration), the turning terms (Coriolis whole, the centrifugal's radial part, Q5), Coulomb friction with
  Byerlee's law, the contact on a ground radius.
- **C. The parent's integrator** (`stub::drive`) on the law: each driven child at its true place (its berth's centre + its
  offset), the field, the turning terms, the ground contact on the realm's `Ground`.
- **D. The fields injected by the composition root**: a body's realm `−G·M·r̂/r²` with `G·M = g·R²` from its told charter; a
  star system's the star's and its bodies' point masses at the instant (a walk of the system's BODIES, registered beside the
  per-tick mover walk, SL9); the galaxy's own field registered.
- **E. The occupant's records**: a character kind (its legs: a rated push and walking speed, published human figures) and a
  suit kind (a rated push and cruise, the suit ruling), granted at login as data records, crossing with the occupant
  unchanged; the walker's step becomes the law's (its legs on contact, its suit anywhere; "up" from the field, D-TERRAIN-4);
  the walk's speed law, ramp and ceilings retire.
- **F. Loose things** (transients) on the same law.
- **G. The tools' eye**: a suit an autopilot holds (the capture pilot presses the stick), so every stand proves G-HOVER.
- **H. The gates**: G-ORBIT, G-HOVER, G-IDENTICAL, the walk's tests restated — then B142's gates and the owner's look.

### 14.1 Steps A–D built (2026-10-27)

A: `Told::Row` (mesh minor 43, integer grids), the parent's `tell_rows` each tick to its running children, the child's
`ToldPlacement` with the three fences, `turn_of_told` → `drive::FrameTurn`. B: `vd_core::law` (`FieldFn`, `point_mass_pull`,
`turning_terms` with Q5's fold, Byerlee's 0.85, `step_with_contact` on the berth's offset). C: `drive::advance_driven_at`
(the field at the true point, the turning terms, the contact on `stand::floor_of`, the ONE floor rule a parked child is stood
by). D: `worldgen::field_masses_of` (a star system's star and its bodies), `vd_bins::field_of_parent` (superposition at the
instant), `vd_bins::with_own_body` (`g·R²` from the told charter, added at the body's start). MEASURED headless (r16): every
running child holds its parent's row with no lapse; the home planet reads its turn `(≈0, ≈0, 2.420 36 × 10⁻⁵)` rad/s — its
sidereal day exactly — and its moon `8.97 × 10⁻⁵` rad/s, its locked orbit; ~10 % of rows refused as no newer than the held
one (duplicates and reorders of the unreliable carrier, harmless). Tested: a hull falls, lands on its stand's floor, rests
exactly and lifts off by its push; dropped 100 m over a turning equator it lands east by the Coriolis term's analytic
`(2/3)·Ω·√(2h³/g)` within 3 %. REGISTERED: a PARKED child states no drive and is not integrated, so a parked child high over
its ground hovers (the parent should integrate every child with a body; a child at rest on its floor needs no recompute —
SL4's static flag decides whether to recompute, never what anyone reads).

## 15. Step E — the occupant's own push (a proposal, for the owner's word)

What changes for a player (B143, B144: one law, the occupant unchanged, the physics differs):
1. **Two records cross with the occupant, unchanged in every realm** (the hull's rating shape, data, never constants):
   its BODY (the character kind) — legs: a rated push along the ground (m/s²) and a rated pace (m/s); its figure's reach
   below its origin (its feet); its mass and drag facts — and the SUIT it wears (optional) — a rated push (m/s²) and a rated
   cruise (m/s), the suit ruling's own shape.
2. **One step for the walker, by the realm holding it**: its legs push only while the ground holds it (toward the stick's
   pace along the ground, limited by the legs' rated push and the ground's grip `μN` — a steep enough slope cannot be
   climbed); its suit pushes anywhere (the stick's fraction of its rating, as a hull's engine); then the field, the turning
   terms, drag and the one contact; its "up" is the field's (D-TERRAIN-4). Space without a suit: no push (the suit ruling).
3. **What retires**: the walker's speed law (the geometric throttle, the ramp, the governed ceilings, the cruise overdrive)
   and the client's geometric throttle ladder (10⁻⁵ … 1 of a speed); the stick becomes a fraction of the rating, as a
   hull's is. The dev tool's `walk_to` becomes an autopilot pressing the stick; the gates fly suits (the suit ruling S4).
4. **The tools' eye**: a suit an autopilot holds (B144 item 3), so every headless stand also proves G-HOVER.
5. **Costs**: the walker's movement code and its tests, the client's input ladder, the dev tools, the moving-eye gates'
   legs (their suits' ratings state the speed each leg needs), and B142's gates over all of it.

## 16. B146–B147: the characters their own track; the weather's foundation — the almanac (2026-10-27)

B146 parked the walker under the law (§15, B145's records and values) for the character track; the built told row, turning
terms, field and hull contact stay. B147 (WA1 SL6 YES) set the weather's foundation in the weather design's order.

BUILT — THE ALMANAC (step 6's first part; the weather design's WP1 almanac): `vd_core::almanac::sun_of_row` — the star at
the parent's origin seen from the told row's origin, carried into the body's own axes by the told facing: its direction,
its SEASON (the declination off the body's equator) and its HOUR (the sub-solar longitude), and its distance; the shard's
`stub::almanac::Almanac` read each tick off the held row (with the row's instant, for each consumer's own bound). A moon's
sun is the same rule (its star at the same parent's origin, B137 Q2). The parent tells each book's rows once
(`told::ToldRowsAt`: MEASURED, 54 % of the rows a planet received had been repeats of a book already told).
MEASURED — G-ALMANAC-AGREE (r17, headless): at tick 5 165 the home planet's almanac puts its star at
`[0.421 358 724 0, −0.398 955 715 9, −0.814 426 892 0]` (declination −54.53°, near its southern solstice under its 55.1° tilt;
sub-solar longitude −43.44°), the spin law's closed form at that tick `[0.421 358 724 0, −0.398 955 716 2, −0.814 426 891 9]`
— 4 × 10⁻¹⁰ apart, the told facing's own grid; the client's drawn star matched the same law to 1.3 × 10⁻⁶ (§12.2).
REGISTERED: the season's light uses the charter's mean-distance insolation (the eccentric orbit's ±3.5 % swing on the home
planet waits: the body holds no orbit to scale it by, and a told statement of the light at its distance would be new data);
a binary's second star.
NEXT: WP2 — the live storm list and its lane (WA1), with a stored row family for an edited storm beside the closed form (so
editing the weather later is an addition, not a redesign).
