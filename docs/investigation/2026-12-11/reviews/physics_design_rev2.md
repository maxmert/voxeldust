# THE PHYSICS — one law in every realm, the planet realm first

**Revision 2 (2026-12-11): the spike ran. Its results are in §15 and in each section that they change. The
reviews come next.**
The rulings that bind it: `docs/design/owner_decisions_2026-12-11_physics.md` (PH0–PH10).
The registry entry: `docs/design/DEFERRED.md` D-PHYS-1.

How to read the labels:
- **RULED** — the owner's word. The ruling's number follows.
- **BUILT** — the code holds it today. A file and a line follow.
- **PROPOSED** — this design's choice. A review or a measurement can change it.
- **MEASURED** — a number from a run. The spike fills these (§15).
- **ESTIMATED** — arithmetic with no run behind it.
- **REGISTERED** — a stated approximation or an interim. The registry holds it.

---

## 1. The ground laws that the design keeps

| Law | What it forces here |
|---|---|
| HR1 sealed shards | Each shard keeps its physics world private. The engine's world never leaves a shard. |
| SL1, PH1 | The realm that contains a thing calculates the thing's motion. A child holds its told row as a reading and never corrects its own placement. |
| SL2 | No occupant's pose crosses a realm boundary. A hull states its outer shape, never its crew. |
| SL4 | The crossing code knows no physics. A crossing reads a placement and never asks how the thing moves. |
| SL6 | Each new datum across a boundary waits for the owner's word (§12). |
| SL9 | No cost grows with a realm's child count. A body at rest costs no tick time. |
| SL10 | The server collides on the shape that the client draws: one generator, one extractor. |
| HR2, B144 | A body's record crosses unchanged. No engine data rides a transfer. |
| HR3, HR4 | The law's code never asks for the kind of a realm. One fixture passes on two shard kinds. |
| Movement contract, M-A, M-D | A child states acceleration and facts. A crossing never changes a speed. No clamp stands on a flight path. |
| T9, B23, B38 | Each number comes from a published law with its calibration body. No cap, no tuning knob. |
| No client prediction | The server moves every body. A client interpolates. |

**Example.** A hull crosses from the star system into the home planet's realm. The hull's record does not change.
The planet's shard now moves the hull with the planet's facts: a pull that grows toward the centre, then air,
then ground. The star system's shard never sees the planet's ground, and the planet's shard never sees the
hull's rooms.

---

## 2. Today's code (read on 2026-12-11)

**BUILT:**
- The told row, each tick, to each running child (`crates/wire/src/intershard.rs:692`, `ToldRow`): the child's
  origin, velocity, facing and spin in its parent's frame, on integer grids.
- The law's arithmetic (`crates/core/src/law.rs`): `FieldFn` (:26), `point_mass_pull` (:45), `turning_terms`
  with the level rule's fold (:63), Byerlee's friction 0.85 (:73), `step_with_contact` (:102), the actuators
  (`push_toward` :165, `legs_push` :180).
- The parent's integrator for a driven hull (`crates/sim/src/stub/drive.rs:213`, `advance_driven_at`):
  semi-implicit Euler; the field at the true place; the turning terms; a contact on a radial floor; a scalar
  drag `½ρv²·C_d·A/m` (:293).
- What a child states: its push and turn each tick (`ChildDrive`, `intershard.rs:1562`); its mass, cross-section,
  drag coefficient and declared states on change (`ChildFacts`, :1589).
- The ground that the sim reads: `Ground::radius_m(dir)` (`crates/sim/src/stub/stand.rs:54`), served by the
  shard from the finest ground that it holds (`crates/bins/src/ground.rs`).

**NOT BUILT:**
- Air. The density is zero everywhere (`crates/sim/src/stub/placement.rs:94`).
- True slopes. The contact's normal is the radial. Uphill costs a walker nothing.
- The walker under the law. The walker is a kinematic dot (`crates/sim/src/stub/dot.rs`).
- Loose things under the law. Debris and dropped blocks move with zero acceleration
  (`crates/sim/src/stub/transient.rs:211`, :239).
- A fall for a parked hull. A parked child is not integrated. A hull with no support stays in the air.
- Contact between bodies. Rotation with inertia (`drive.rs:266` adds the stated turn with no inertia).
- A stored record of a moving body. No store row holds a hull's velocity today.
- The inside of a hull. The arm `ChildFelt` exists on the wire (`intershard.rs:764`). No code sends it.
- An engine. No rapier, parry or other physics library is in the tree.

---

## 3. The model: one law, and each realm states its facts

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
realms because the facts differ.

### 3.2 The realm's facts

| Realm | Field | Frame facts (the parent tells them) | Medium | Ground |
|---|---|---|---|---|
| Galaxy | none today (REGISTERED) | none | vacuum | none |
| Star system | the star and its bodies, Newton's law (BUILT) | none | vacuum | none |
| Planet, moon | its own mass, Newton's law (BUILT) | turn rate (BUILT) | air and water by law (§4) | the solved ground and edits |
| Hull, station | none, then gravity blocks | turn rate (BUILT), felt acceleration (PH3) | cabin air, later | its own cells |
| Area | its parent's functions through its told berth (V4) | | | |

The composition root injects each function (`vd_bins`), as it injects `FieldFn` and `Ground` today. The sim
never names a planet, a hull or a station (HR3).

**Example.** The home planet's realm is the planet and the space around it to 30 127 km. One physics covers
both. Inside it a hull reads only the planet's pull. The star's pull does not show, because the planet falls
freely around the star. The rest is a tide of 2.4 × 10⁻⁶ m/s² at the bound (REGISTERED).

### 3.3 The body's record is the truth (RULED: PH2)

A body's record holds:
- its place, velocity, attitude and spin, on integer grids;
- its facts: mass, centre of mass, inertia, outer shape, drag area, volume, friction pair, actuators (legs, suit,
  engines).

The store, a crossing and a statement carry this record. The engine's world is DERIVED from it. A shard builds
the engine's world from the records, and a shard can build it again at any tick.

PROPOSED grids: the told row's grids (`intershard.rs:705`): a micrometre, 2⁻³⁰ for a quaternion's component,
a picoradian per second. The velocity grid must be finer than the told row's micrometre per second. One drive
unit (10⁻⁶ m/s²) held for one tick of 0.02 s changes a speed by 2 × 10⁻⁸ m/s. A micrometre-per-second grid
rounds that push away. PROPOSED: a nanometre per second at the fine tier.

PROPOSED: the record IS the state at each tick's end. The integrator reads the grids, steps, and writes the
grids. Then a restored shard continues exactly as a shard that never stopped, for each body that is alone
(G-RESTORE).

MEASURED (§15, L1 and K3): the rounding to these grids at each tick does not disturb a body.
- A hull in orbit at 400 km: after one turn its place is 16.7 mm off the closed form with the rounding, and
  7.3 mm off without it.
- A stack of crates that rests in the engine: 10 000 ticks with the rounding at each tick move a crate 0.352 mm.
  The same ticks without the rounding move it 0.349 mm.

**Example.** The planet's shard stops at tick 9 000 and starts again. A hull in orbit at 400 km has the same
record bits before and after. Its path after the restart is the path that it had with no restart.

### 3.4 Who calculates (RULED: PH1)

The realm that contains a thing calculates the thing's motion. The table is in the rulings file (PH1).

---

## 4. The laws of the planet realm

Home planet's numbers for the examples (the pinned charter, `crates/bins/tests/home_body_pin.rs:311`): gravity
9.818 m/s², the realm's stated radius 6 370.7 km, `G·M = g·R²` = 3.985 × 10¹⁴ m³/s² (`crates/bins/src/lib.rs`,
`with_own_body`), sidereal day 259 597 s (turn rate `Ω` = 2.420 × 10⁻⁵ rad/s), surface air 101 409 Pa at 288 K,
molar mass 28.0 g/mol.

### 4.1 The pull (BUILT)

Newton's law: `a = −G·M·r̂/r²`, with `G·M = g·R²` from the told charter.

FOUND BESIDE (the spike read it; no code changed; question Q7): **the pull and the ground use two radii.**
- The shard computes `G·M = g·R²` with the realm's stated radius, 6 370 747 m (`crates/bins/src/body_start.rs`,
  `look_r`; `vd_terrain::home::HOME_PLANET_RADIUS_BITS`).
- The ground's datum is the ladder's radius, 6 341 670 m (`body.ladder().radius_m()`). It is 29 077 m lower.
- So at the drawn sea level the pull is 9.818 × (6 370 747 / 6 341 670)² = 9.908 m/s². That is 0.92 % over the
  charter's 9.818 m/s².
- Until Q7 is answered, each gate computes its expected value from `G·M` and the place's own radius.

REGISTERED approximations:
- The star's tide inside the planet's realm: 2.4 × 10⁻⁶ m/s² at the bound.
- The moons' pull inside the planet's realm (the moons are the star system's children, B137 Q2).
- The pull under the ground: the point mass law also under the reference radius. At 10 km of depth it reads
  0.3 % high against a uniform sphere. Earth's own pull stays near 9.8 m/s² through its crust.

### 4.2 The turning frame (BUILT) and the level rule (a catch, PROPOSED cure)

The planet's realm turns with the planet. The parent tells the turn rate (B137 Q1). The law adds the Coriolis
term `−2Ω×v` whole and the centrifugal term `−Ω×(Ω×r)`.

B137 Q5 ruled: the sphere stands as the level. The code folds the centrifugal's sideways part away
(`law.rs:63`). That is correct ON THE GROUND: without the fold, loose things drift toward the equator on a
spherical ground (1.87 mm/s² at 45°).

**The catch.** The fold is unconditional today. It also acts on a hull in orbit, where no ground and no level
exist. Two results:
1. An orbit inside the planet's realm is not Kepler's orbit. The star system design reports this as "the
   plane's precession under Q5's fold" (G-ORBIT).
2. THE ACCELERATION STEPS AT THE REALM'S BOUND. In the star system no fold exists. At the home realm's bound
   (30 127 km) the folded part is `½Ω²r` = 8.8 × 10⁻³ m/s² at 45°. The local pull there is 0.439 m/s². So the
   step is 2.0 % of the pull, and it is 3 600 times the registered tide. M-A forbids a step in speed at a
   crossing. A step in acceleration of this size bends a path at the seam: 44 m in 100 s.

**PROPOSED cure, by a law.** A real planet that turns is oblate. Its mass's field has a quadrupole part that
cancels the centrifugal's sideways part on its level surface. That part falls with the fourth power of the
distance (MacCullagh's formula). So:

```
level term(r) = −(sideways part of the centrifugal at the ground under r) × (R/r)⁴
```

- On the ground: exactly today's fold. Nothing on the ground changes.
- At 400 km: 78 % of the fold stays.
- At the realm's bound: 0.2 % stays. The frame terms are whole there, and the acceleration agrees with the star
  system's to the registered tide.

The level term is a fact that a realm states, beside its field. A planet states it. A station that spins states
none, so its inside gets the whole centrifugal term. That term IS its gravity (the O'Neill cylinder of ruling V4).

This amends how B137 Q5 is applied above the ground. It is question Q2 of §17.

### 4.3 The air column (PROPOSED: the climate's own air)

The planet's climate already holds the air's laws. The physics reads the same air, so the clouds, the weather
and a falling hull share one column.

- Surface air: the charter's pressure and the climate's surface temperature at the place and the season
  (`vd_terrain::sea_wind::SeasonRows`, server-private).
- The troposphere: the body's own lapse rate `Γ = f_moist·g/c_p`, with `c_p = (7/2)·R/μ` for a diatomic gas
  (`crates/terrain/src/climate.rs:306`). Home planet: 6.29 K/km.
- The tropopause: the weather's own law (`vd-weather-shard`). With the 0.1 bar rule the home column's
  tropopause stands at 16.3 km and 185 K.
- Above the tropopause: one temperature (REGISTERED: no heating law for the upper air, no thermosphere).
- The pressure: the hydrostatic law in closed form for each layer, on the geopotential height `r₀·z/(r₀ + z)`.
  The density: the ideal gas law `ρ = p·μ/(R·T)`.

No number is drawn. The moist share 0.666 is the climate's named Earth calibration.

**Example.** At the home planet's sea the air's density is `101 409 × 0.028 / (8.314 × 288)` = 1.186 kg/m³. At
the tropopause it is 0.182 kg/m³. Above it the density falls by `e` each 5.6 km.

The law gives no "top of the air". The density falls and never ends. A hull at 300 km meets almost nothing. No
cap is needed (B23).

### 4.4 Wind and current (PROPOSED)

The medium has a velocity. The drag acts on the body's speed THROUGH the medium.

- The air's velocity: the climate record's season wind per cell, and the live storm list. The planet's shard
  holds both.
- Near the ground: the wind falls to zero at the ground by the logarithmic profile. The trees already read this
  law (B305, Raupach's profile).
- The water's velocity: the river list's current (B338). The sea has no current law today (REGISTERED; ruling
  W3 names the current as required).

**Example.** A hull hovers in a 6 m/s wind with its engines level. The air pushes it downwind until the hull's
speed through the air is zero. A hull in a river moves with the current by the same drag law.

### 4.5 Drag (formula BUILT; the air is new)

`a = −½·ρ·|u|·u·C_d·A/m`, where `u` is the body's velocity less the medium's velocity.

Step 2 uses the scalar facts that a body states today: mass, cross-section, drag coefficient. Step 5 replaces
the scalar with forces by attitude and by flow regime (§4.8).

### 4.6 Buoyancy (new)

Archimedes' law: the medium pushes a body up with the weight of the medium that the body displaces.
`a = −ρ_medium·V·g_eff/m`. The same law acts in air and in water. It needs one new fact, the body's volume.

### 4.7 Contact with the ground and with other bodies

- Coulomb's friction. The coefficient comes from the substances that touch. Rock on rock: Byerlee's 0.85
  (RULED, B144). Ice, snow, sand, mud and metal are OWED, each with its published source.
- The normal comes from the true slope of the collided shape.
- Restitution (the bounce) per substance pair. OWED with sources.
- The engine resolves contact, stacks, rolling and joints (RULED: PH2; §6).

**Example.** A rock rests on a slope of 39°. Friction holds it, because `atan(0.85)` = 40.4°. On 42° it slides
with `g·(sin 42° − 0.85·cos 42°)` = 0.37 m/s².

### 4.8 Air forces by attitude, and entry heat (step 5)

No closed law gives the air's force on a free shape at each speed. The plan uses a published law for each flow
regime and names the calibration where a law ends:
- thin air (the mean free path is long against the body): free-molecular flow (Schaaf and Chambré 1958);
- entry speed in dense air: Newtonian impact pressure on each surface that faces the flow (Lees 1955);
- low speed: measured drag and lift data for bluff shapes (Hoerner 1965), a NAMED calibration.

The hull sums these over its outer shape and states a table to its parent: force and torque by wind direction
and regime. This is an SL6 ask (§12).

Heat at entry: the stagnation heat flux by Sutton and Graves (1971), radiative heat by Tauber and Sutton (1991).
The parent states the medium's sample down to the hull. What heat does to a hull is gameplay and is not part of
this design.

### 4.9 Rotation

Euler's equations with the body's inertia tensor about its centre of mass. The torque comes from contact (the
engine), from the air (step 5) and from the body's own turn (stated as an angular acceleration, unchanged).

---

## 5. The step: how the law advances in time

### 5.1 A body that is alone (RULED: our code moves it, PH2)

Today's step is semi-implicit Euler. It has two limits:
- Its error is first order. After 1 s of free fall the place is 0.098 m off the closed form at a 0.02 s tick.
- Its drag step is explicit. A hull that hits the sea at 300 m/s meets `k·v·dt` = 1.5 (with `k = ρ·C_d·A/2m`
  = 0.25 /m). An explicit step then reverses the hull's velocity. That is a numerical explosion, not physics.

PROPOSED: a symmetric split step. Each part that has an exact solution uses it.

1. Half a kick by the accelerations that depend on the place: field, centrifugal and level terms, buoyancy, own
   push.
2. Half the Coriolis turn: an exact rotation of the velocity by `−2Ω·dt/2` (Boris 1970).
3. Half the drag: exact for `du/dt = −k·|u|·u`: `u ← u/(1 + k·|u|·dt/2)`.
4. The drift: `place += velocity·dt`.
5. Steps 3, 2 and 1 again in reverse order at the new place.

The step is second order. It is stable for any drag and any turn rate. It costs one field evaluation a tick.

**The convergence gate (G-STEP, as B39 for the terrain).** Each known answer runs at the tick and at half the
tick. The two readings agree within a stated tolerance.

### 5.2 A body that is near something (RULED: the engine does the complex physics, PH2)

The engine steps the body. Our code adds the world's forces to it.

MEASURED (§15, K4): **the world's forces enter the engine as a FORCE for the tick.**
- The split maps of §5.1 compute the tick's velocity change `Δv` from the world's forces: the pull, the turning
  frame's terms, the body's own push and the drag. The engine receives `m·Δv/dt` as a force.
- The other way fails. When our code adds `Δv` to the body's velocity before the engine's step, the engine's
  contact does not hold. A crate on a 39° slope slides 11.6 m in 60 s (the law: it holds under 40.36°). A crate
  at rest on level ground moves at 0.5 mm/s.
- With the force entry a crate and a 200 t hull hold under the friction angle. Over it they slide with the law's
  acceleration (§15, K4).

The friction model is the engine's default model. The engine's second model (its "Coulomb" model) fails the
same test: the hull's sliding acceleration at 42° is 119 % too high.

**Example.** A hull stands on a hillside. The planet's shard computes the pull and the turning terms at the
hull's place and gives them to the engine as one force. The engine's friction holds the hull.

### 5.3 The hand-over (MEASURED: K6; PROPOSED rule; gate G-HANDOVER)

A body enters the engine when it comes near something, and it leaves the engine when it is alone again.
- The body's path has no kink at the switch.
- The same body under the same forces follows the same path in the engine and out of it, within a stated bound.

MEASURED (§15, K6): the engine's own integrator is first order. In each of its 4 substeps it steps the velocity
first and the place second. So the engine's velocity is half a substep behind the velocity of our split step.
When the hand-over ignores this, the two paths separate at 0.0245 m/s for each 9.8 m/s² of acceleration. After
10 s in the engine a falling body is 0.245 m off our own step.

PROPOSED: the seam converts the velocity at the engine's edge.
- In: the engine receives the body's velocity less `Δv/(2n)`. `Δv` is the tick's velocity change by the world's
  forces, and `n` is the count of substeps (4).
- Out: the record receives the engine's velocity plus `Δv/(2n)`.
- MEASURED with this rule, after 10 s in the engine: the place is 0.11 mm off our own step under the pull alone.
  It is 0.87 mm off under the pull, the planet's turn, a 5 m/s² push and drag together. In that second case our
  own step is 1.5 mm off the exact law, so the hand-over adds less than the step's own error.
- The conversion is valid only for a body that nothing touches. A body enters the engine before it touches
  (the "near" rule, §6.3), and it leaves when it is alone. A body at rest is never converted: its velocity is
  zero in both forms.
- While a body is in the engine, its store row holds the engine's form of the velocity. One bit of the row says
  so (IN ENGINE). A restored shard reads the bit and puts the body back with no conversion. The bit does not
  cross (§11).

REGISTERED alternative: no conversion and no bit. Then a body in the engine follows a path that is 0.0245 m/s
for each 9.8 m/s² off our step's path. Step 3 builds the hand-over and decides between the two forms with
G-HANDOVER.

**Example.** A hull descends on its engines and comes within its reach of a ridge. It enters the engine in
mid-air. The seam gives the engine a velocity that is 0.0245 m/s smaller along the pull. The hull's path has no
kink, and the player sees no change.

---

## 6. The engine

### 6.1 The choice (RULED: PH2)

`rapier3d-f64`, pinned to one exact version, behind a seam. The engine does the complex physics of a body that
is near something: collisions, stacks, friction, joints, wheels, fast-body checks.

The other engines, and why not (the owner did not take them):
- Avian 0.8 has f64 and supports Bevy 0.20, but it needs Bevy's whole app. Our shards use `bevy_ecs` alone
  behind sealed I/O.
- Jolt is strong for large worlds, but it is C++ behind FFI, and its Rust bindings are young.
- Our own solver on parry costs months for stacks, joints and vehicles.

### 6.2 The seam (PROPOSED)

- A trait in the sim names what the sim needs: put a body in, take a body out, put a collider in, step, read
  the bodies back. The sim does not name rapier.
- A new crate wraps rapier and implements the trait. The composition root injects it, as it injects the field
  and the ground.
- The crossing and containment code cannot name the engine or the law. The crate isolation gate enforces this
  (SL4).
- Each engine parameter (solver iterations, contact softness, allowed penetration) stands in ONE tuning struct.
  Known answers and the convergence gate validate each value. No inline literal.

Another engine can replace rapier behind this seam.

MEASURED (§15): the settings that the spike found necessary. Each one stands in the tuning struct with its
reason.

| Setting | Value | Why (MEASURED) |
|---|---|---|
| the engine's speed clamp | lifted | the default changes 7 000 m/s into 400 m/s in one step (M-D forbids a clamp) |
| the engine's spin clamp | lifted, for each body | the default changes 100 rad/s into 39.27 rad/s (M-D) |
| how the world's forces enter | as a force | §5.2 |
| the friction model | the engine's default | §5.2 |
| the edge fix on each ground mesh (`FIX_INTERNAL_EDGES`) | on | without it a walker at 6 m/s gets vertical kicks of 1.6 to 1.9 m/s at triangle edges |
| contact clustering | OFF (the engine's default is on) | the trade below |
| contact recycling | on (the default) | with clustering on and recycling off, a 1 t box on a mesh does not come to rest (1.5 mm/s) |
| substeps | 4 (the default) | 8 substeps do not cure the large face |
| the rest rule's speed and time | 1 mm/s, 1 s | §6.4: the default (0.1 m/s, 0.5 s) puts a stack to sleep while it still settles |

**Contact clustering is a trade (MEASURED: K4 on a mesh, K7b, K7e, K3).** The engine can merge the contact
points of the many triangles under one flat face. That is its default.
- Clustering ON. Friction on a mesh is exact: the effective coefficient is within 0.5 % of 0.85. But a hull's
  20 × 30 m face on 1 m triangles does not come to rest. It shakes at 0.13 m/s and ±5 mm. A 1 t box that is put
  back into the engine awake slips 0.51 mm at each rebuild.
- Clustering OFF. The hull rests (under 2 × 10⁻⁵ m/s). The same box slips 0.07 mm. But friction on a mesh is
  0.7 % to 2.1 % low: a crate starts to slide at 40.0° and not at 40.4°, and its acceleration at 45° is 6 % to
  11 % too high. On one flat collider (not a mesh) the friction is exact in both settings.
- PROPOSED: OFF. A hull that cannot rest is a defect that a player sees, and the crew inside would feel it
  (§9). The friction's 2 % is small beside the scatter of measured rock friction, which Byerlee's 0.85 is a fit
  to. REGISTERED: on a mesh G-COULOMB accepts 2.5 % of `μ`. Step 3 measures the choice again with a hull's true
  outer shape.
- The cost with clustering off: a step with one crate on a mesh takes 13 µs (2.9 µs with clustering on). An
  awake hull whose whole face lies on 1 m triangles costs 2.1 to 2.6 ms a step. With clustering on it costs the
  same while it slides. Asleep it costs nothing.

The two engine behaviours that the spike found (clustering with the edge fix; a body that is put in asleep,
§6.4) belong to the pinned version 0.36.1. The spike is the bench to run again before any upgrade of the pin.

### 6.3 Who is in the engine: the "near" rule (PROPOSED)

A body is NEAR when its swept bound can reach a collider within the tick and the build lead:

```
reach = the body's bound radius + |relative speed| × (tick + build lead)
```

The reach grows with the speed. No speed is capped (M-B).

- Against the ground: the body's reach against the highest ground under its path. The chunk column already
  holds its lowest and highest surface radius (`vd_terrain::chunk::ColumnField`). A body above that roof cannot
  touch the ground.
- Against other bodies: a lookup in the realm's child index and occupant index, never a walk (SL9).

**Example.** 600 hulls orbit the home planet. None is near anything. The engine holds none of them, and their
cost is one split step each a tick.

### 6.4 A body at rest costs nothing (PROPOSED; SL9)

Rest is a DERIVED state, never a declared state. A body rests when something supports it and its speed and
spin stay under the rest rule's limit for the rest rule's time (the two numbers are below). The seam then writes
zero speed and zero spin into the record and sets the bit AT REST. A resting body:
- is not stepped;
- is not in the engine, until something comes near it;
- names the ground patches and the body that support it. When a patch changes, or the supporter moves, the body
  wakes.

This replaces today's PARKED state. A parked child is not integrated today, so a child that is parked in the
air hovers. Under this rule that child has no support, so it is not at rest, and it falls.

**Example.** 600 hulls stand on a spaceport's field. No tick touches them. A player walks to one hull. That one
hull enters the engine as a sleeping body beside the player.

MEASURED (§15, K3 and K8): how rest works with the engine.
- **The rest rule has two numbers: a speed and a time.** The engine's default rule (under 0.1 m/s for 0.5 s)
  puts a stack to sleep while it still settles. The next rebuild then moves a crate by 12 to 23 mm. With "under
  1 mm/s for 1 s" a rebuild moves a crate by 0.004 mm. PROPOSED: 1 mm/s for 1 s. This is a numerical
  tolerance, not a physical number: a body that the rule calls resting moves less than one fine cell of the wire
  (0.98 mm) in the rule's time. The measurement validates it, as G-STEP validates the tick. Both numbers stand in
  the tuning struct.
- **The body's store row holds one bit, AT REST.** Our rule derives it. The bit is necessary: a body with zero
  speed that touches a 45° slope is not at rest, so "zero speed and a contact" cannot say it. The bit does not
  cross: the destination's shard derives rest again (§11).
- **A body at rest enters the engine ASLEEP at its record's pose.** MEASURED: its shift is 0.000000 mm, on a
  flat pad and on real ground, in a new world and in a world that already runs. The engine wakes each new body
  that touches something at its first step. So the seam does two things: it gives no force to a body at rest
  in that step, and it puts the body back to sleep after that step.
- **A contact wakes it.** A crate that falls 0.3 m onto the sleeping stack wakes the stack at the touch. The
  stack then moves as a stack that never left the engine (its deepest dip is 29 mm, against 31 mm for the
  control).
- **A body that is awake at a rebuild loses the solver's memory.** A stack dips up to 2.6 mm and comes back to
  within 0.36 mm. On a mesh a 1 t box slips 0.07 mm at each rebuild, always the same way. So a rebuild is exact
  only for a body at rest. A body that moves does not show 0.07 mm.
- **A sleeping body costs almost nothing in the engine:** 0.8 µs a step for 2 400 sleeping crates together. But
  the ground's tiles under it stay in memory (§6.6). So the rule above stays: a resting body is NOT in the
  engine until something comes near it.

REGISTERED hazard (the pinned 0.36.1): a body that is put in asleep and is then woken at once falls through its
contacts for about five ticks (a hull 51 mm, a crate 201 mm). A new pose on a sleeping body also wakes it. The
seam's two actions above avoid both. A gate at step 3 holds this.

### 6.5 The engine's frame (MEASURED: K5)

The realm's own frame, in f64. At 6.4 × 10⁶ m from the centre an f64 step is 10⁻⁹ m. The planet's ground does
not move in the planet's own frame (B137), so the ground's colliders are fixed.

MEASURED (§15, K5): a box on a slope behaves the same at 6.4 × 10⁶ m from the origin and at the origin. The
hold angle, the sliding acceleration, the depth and the creep are equal. The resting speed is 1.4 × 10⁻⁸ m/s
in the realm's frame and 7 × 10⁻¹⁶ m/s at a local origin. Both are far under 1 mm/s. So no local origin is
needed.

### 6.6 The ground's collider (PROPOSED default; PH9 item 3)

**The triangles come from the one extractor.** The client draws `vd_terrain::extract::extract` over the
generator's chunk. The shard builds the same chunk with the same call and gives the triangles to the engine. So
the boot stands on the triangle that the player sees (SL10 clause 5).

**MEASURED (§15, K7a): one collider for a whole chunk is too large.** A chunk is 62 cells of 1 m. On the
recipe's raw relief a chunk column holds 14 000 to 26 000 triangles (the worst of 121 columns: 51 654). With
the edge fix the engine's mesh costs 0.44 µs and 261 bytes for each triangle. So a whole column costs 5.8 to
11.7 ms to build (the worst: 22 ms) and 3.6 to 6.7 MB.

**So the collider is a TILE of the chunk's mesh (PROPOSED).**
- The shard builds a chunk's mesh once and keeps it as integers (209 to 388 KB a column; 9 to 10 ms to
  generate, off the tick thread).
- The engine receives square tiles of that mesh around each body that is near the ground. A 15.5 m tile costs
  125 to 222 µs and 136 to 228 KB (the worst: 2.0 ms). A 7.75 m tile costs 30 to 65 µs and 35 to 72 KB (the
  worst: 0.7 ms).
- Two walkers on one tile share it.
- The shard builds a tile on a worker thread. A finished tile enters the engine at a tick's start. No body
  steps onto ground whose tile is not built.
- An edit changes the chunk's cells. The chunk's mesh and its tiles near bodies are built again (the game
  track's block record).

MEASURED (§15, K7c): a capsule walks at 1.4 m/s and at 6 m/s across tile edges and chunk edges with no kick
beyond the relief's own. At a chunk's seam the largest change of the upward speed in one tick is 0.011 m/s. The
path differs from the walk on one whole mesh by 1.6 mm at most. The edge fix is necessary: without it the same
walk gets kicks of 1.6 to 1.9 m/s.

**Example.** A player walks on a ridge. The planet's shard holds four 15.5 m tiles around the player in the
engine, about 0.7 MB. When the player walks on, new tiles enter ahead and old tiles leave behind.

**The other way: read the contact from the field directly.** It needs no mesh memory. It also means that we
write our own contact generation, which the owner questioned (PH2). MEASURED: a tile's cost is small (K7a). So
this design does not take the other way.

A height field shape cannot hold a cave, an overhang or a dug tunnel. A voxel shape puts the boot on a 1 m
staircase under a smooth drawn surface. The voxel shape is the candidate for BUILT blocks (cells on a hull).

### 6.7 A fast body near the ground (PROPOSED)

A hull that dives at 250 m/s moves 5 m a tick. Two rules keep it out of the ground:
- The engine's continuous collision check sweeps a fast body's shape along its motion.
- The reach of §6.3 asks for chunks ahead of the body, by its speed.

A body that is faster than the tile builds can follow collides with a coarse ROOF: the highest ground of each
chunk column. The roof is never under the ground, so a fast body stops early and never late. At that speed
nobody can see the metre of air that it clips.

MEASURED (§15, K7d): no body passed through the ground. A 0.25 m ball, a crate and a 200 t hull dived at 250,
1 000, 3 000 and 7 000 m/s, at 90°, 45° and 20°, 16 launches each. The engine sweeps a fast body against the
fixed ground by itself. Its "bullet" switch changes nothing here: it is for two moving bodies. Two conditions
hold this result: the engine's speed clamp is lifted (§6.2), and the tiles ahead of the body exist. So the roof
is needed only where the tiles do not exist in time. Step 3 sets that speed from the tile build's cost (§6.6).

### 6.8 Things that the seed places

- Tree trunks: the forest's placing law is in the generator crate (`vd_terrain::forest::trees_in`). The shard
  evaluates it for a chunk and adds a capsule for each trunk.
- Rocks and boulders: their placing law is in the client crate today (`crates/client/src/rocks.rs`). The server
  cannot collide with a rock that only the client places. The law must move into the generator crate first
  (SL10). OWED at step 3.
- Grass, shrubs and ground plants never collide (V4).

### 6.9 Threads and the tick's budget

- Collider builds run off the tick thread.
- The physics budget of a tick is a stated number in the shard's profile.
- The tick thread only inserts finished colliders and steps.

---

## 7. The player's body (RULED: PH5, B143–B145)

- A capsule with mass. The body record states its facts (B145: human figures).
- Legs: they push only where the ground holds the push. The push cannot pass `μ·N` (`law.rs:180`, BUILT as
  arithmetic). Walk about 1.4 m/s, run about 6 m/s, about 3 m/s².
- A suit: it pushes anywhere. The login suit: cruise about 15 m/s, boost 500 m/s, about 50 m/s².
- No walk mode and no fly mode. The same law runs, and the ground decides whether the legs can push (B144).
- The body is a dynamic body. Other bodies can push it, and it can fall, slide and collide. No kinematic walker
  (B143).
- The body stays upright by an actuator of the body, not by an exemption from the law. PROPOSED for step 3: the
  engine holds the capsule's tilt.
- The stick is a fraction of the rating. The client sends the stick and predicts nothing.

OWED questions, each at its step:
- The body's drag area and volume, from a published source (Hoerner 1965, to be read at source).
- A step up onto a block. A capsule cannot climb a 1 m wall by friction. The answer is a jump and the suit, or
  a reach of the legs that the body record states. It comes with the blocks.
- The tools' eye. B144 ruled that the tools' eye wears a suit that an autopilot holds. Every render stand and
  flight of the terrain track uses that eye. Step 1 builds the autopilot BEFORE it retires the kinematic eye.

---

## 8. A hull on the ground (RULED in principle: PH4)

The parent calculates the hull's contact. For this the hull states what it is, on change.

Until the block system builds hulls from parts, a hull is a fact record with a stated bound (a box). So the
first statement is small:

| Statement | Content | ESTIMATED size |
|---|---|---|
| centre of mass | 3 integers, in the hull's frame | 12–24 bytes |
| inertia | 6 integers (a symmetric tensor about the centre of mass) | 24–48 bytes |
| volume | 1 integer (for buoyancy, step 4) | 4–8 bytes |
| outer shape | the stated bound, which the parent holds today | 0 new bytes |

REGISTERED interim: a hull lands on its bound's box until the block system states a true outer shape (landing
legs, a ramp). The true shape is a later ask with its own measured size.

MEASURED (§15, K7e and K4 on a mesh): the bound's box has a price on fine ground. A 20 × 30 m face lies on
1 200 triangles. The step then costs 2.1 to 2.6 ms for that one hull while it is awake. With the engine's
default clustering the same hull also shakes and does not rest (§6.2). REGISTERED risk for step 3. The
candidates: the hull's true outer shape (legs and pads touch few triangles), and the rest rule (a hull at rest
costs nothing).

**Example.** A hull lands on one corner on a 20° slope. The planet's shard knows where the hull's mass sits. It
tips the hull onto its belly by law, and friction holds it there.

---

## 9. The inside of a hull (RULED: PH3; the last step)

The parent states one vector down, each tick while it is not zero: the acceleration that the parent applied to
the hull, WITHOUT the field's pull and without the frame terms, in the hull's own frame. That is the hull's
push, the air's force, the buoyancy and the contact's force, per unit mass.

Inside the hull, the hull's shard moves its occupants with:
- the reverse of that vector;
- the terms of the hull's own turn about its centre of mass, from its told row;
- its own field (gravity blocks, later).

No leak: the vector says nothing about the planet's mass or place. One hop holds: a shuttle in a carrier's
hangar gets its own vector from the carrier.

REGISTERED approximations:
- The hull does not know its parent's turn (one hop). A crew member who walks at 1.4 m/s inside a hull on the
  home planet misses a Coriolis term of 7 × 10⁻⁵ m/s².
- The parent's field differs across a hull's length (a tide). For a 100 m hull at the home planet's ground it
  is 3 × 10⁻⁴ m/s².

R-20's gate stays: the crossing's bytes a tick and its tick cost with 1, 100 and 600 hulls.

---

## 10. The other realms under the same law

| Realm | What step 1's code does there | What it still needs |
|---|---|---|
| Star system | moves hulls, suits and loose things in the field of the star and its bodies | contact between bodies (docking, impacts): the engine, later |
| Hull, station | nothing before step 6 | the felt acceleration, its cells as ground |
| Galaxy | moves a hull with no field | the galaxy's field (REGISTERED) |
| Area | borrows its parent's functions through its told berth | its own design, later |

**Example.** A player in a suit leaves a hull in open space. The star system has no ground, so the legs give no
push. The suit alone moves the player. The code is the code that runs on the planet.

---

## 11. A crossing

- The body's facts cross unchanged (B144, HR2).
- The frame conversion keeps the speed and the spin (`vd_core::frame::transfer_motion`, BUILT; M-A).
- The engine's membership and the store row's two bits (IN ENGINE, AT REST) do not cross. The source's shard
  takes the body out of its engine before the crossing reads the record. The destination's shard derives both
  again from the record and from its own colliders.
- A body that something touches at the crossing keeps its velocity with no conversion on both sides (§5.3). So
  the speed does not change at the crossing (M-A).
- G-SEAM: no step in speed at a crossing, and no step in acceleration beyond the registered tide (§4.2).

REGISTERED risk: the seam at a hull's door. A walker steps from the planet's ground onto the hull's ramp and
then into the hull's cells. Two shards hold one floor there. Step 6 measures it.

---

## 12. Data asks (SL6: each waits for the owner's word, with its measured size)

| # | Data | Direction | When | Step | State |
|---|---|---|---|---|---|
| A1 | centre of mass, inertia | child → parent | on change | 3 | agreed in principle (PH4); size owed |
| A2 | volume | child → parent | on change | 4 | not asked yet |
| A3 | outer shape (true shell) | child → parent | on change | with the block system | agreed in principle (PH4); size owed |
| A4 | air force table | child → parent | on change | 5 | not ruled (PH9) |
| A5 | medium sample (density, temperature, pressure, wind) | parent → child | each tick in a medium | 5 | not ruled (PH9) |
| A6 | felt acceleration (the arm exists) | parent → child | each tick while not zero | 6 | rule ruled (PH3); cost gate owed |

No row carries an occupant's pose. Each row is one hop.

---

## 13. The gates: known answers

Each gate compares a run with a closed form. Each runs at the tick and at half the tick (G-STEP).

| Gate | The known answer | Example with the home planet's numbers |
|---|---|---|
| G-FALL | `t = √(2h/g_eff)` | 100 m at the equator, `g_eff` = 9.8143 m/s²: 4.514 s |
| G-CORIOLIS (BUILT) | eastward drift `(2/3)·Ω·√(2h³/g)` | within 3 % today |
| G-ORBIT | period `2π·√(r³/GM)`; the radius and the energy hold over N turns | 400 km: 5 545 s, 7 672 m/s |
| G-HOVER | a push equal to the effective gravity holds the height | |
| G-TERMINAL | `v = √(2·m·g/(ρ·C_d·A))` | 90 kg, 0.60 m², 1.186 kg/m³: 49.8 m/s |
| G-ENTRY | Allen and Eggers 1958: peak `v²·sin γ/(2·e·H)` at the speed `v/√e` | 7 000 m/s, 45°, H 7 160 m: 890 m/s², at 4 246 m/s |
| G-COULOMB | a body starts to slide at `atan μ`; over it the acceleration is `g·(sin θ − μ·cos θ)`; on a mesh the effective `μ` is within 2.5 % (§6.2) | 0.85: 40.4°; 1.04 m/s² at 45° |
| G-BOUNCE | rebound height `e²·h` | |
| G-ARCHIMEDES | a floating box sits at the depth `m/(ρ·A)` | |
| G-STEP | the readings at `dt` and `dt/2` agree | |
| G-HANDOVER | no kink in the path at the engine's edge; a free body in the engine stays within a stated distance of our own step | MEASURED in the spike: 0.87 mm after 10 s (§5.3) |
| G-RESTORE | a restored shard continues a lone body's path bit for bit; a body at rest does not move at all; a body that is awake in the engine shifts under a stated bound | MEASURED in the spike: 0 mm at rest; 0.07 mm awake on a mesh (§6.4) |
| G-SEAM | no step in speed at a crossing; acceleration within the registered tide | |
| G-SCALE | 600 resting hulls cost no tick time | MEASURED in the spike: 0.8 µs a step for 2 400 sleeping crates |
| G-IDENTICAL (HR4) | one fixture passes on two shard kinds | the planet and the star system at step 1; a hull at step 6 |

Three notes on the figures:
- **The pull's radius.** Each expected value comes from `G·M` and the place's own radius, not from the
  charter's 9.818 m/s² (§4.1, question Q7).
- **G-TERMINAL.** The figure depends on the body record's own mass and drag area and on the air's density at
  the place. A skydiver's commonly quoted 54 m/s holds for the thinner air near 2 km. The record's numbers are
  OWED from a source.
- **G-ENTRY.** The closed form ignores gravity and the planet's curve, and it needs air of one temperature. So
  the gate runs at a steep angle in an injected air of one scale height. There gravity changes the peak by less
  than 1 %. A shallow entry from orbit (5°) is a READING, not a gate: the closed form gives 13.5 g there, and
  the true peak differs.

---

## 14. The order (RULED: PH6, the planet first)

| Step | Content | Gates | What the owner sees |
|---|---|---|---|
| 0 | this design with reviews; the spike | go or no-go for rapier | the numbers |
| 1 | every body of the planet realm under the one law: the record and its store row; the split step; the walker's body with legs and suit; loose things; rest as a derived state; the tools' eye in a suit with an autopilot | G-FALL, G-ORBIT, G-HOVER, G-STEP, G-RESTORE, G-SCALE, G-IDENTICAL | a player and a hull fall by law; a hull with no push falls; an orbit holds |
| 2 | the air: the medium function, the column, the wind, drag on the speed through the air, buoyancy in air | G-TERMINAL, G-ENTRY | a fall reaches its terminal speed; the air brakes a hull that enters |
| 3 | the true ground contact and the engine: slopes, friction by substance, players collide, hulls land and tip, tree trunks, the hand-over, the fast-body rules | G-COULOMB, G-BOUNCE, G-HANDOVER, G-RESTORE (rest) | a player cannot stand on a 45° slope; a hull lands, slides and tips by law |
| 4 | water: buoyancy, drag, the river's current | G-ARCHIMEDES | a hull floats; a river carries it |
| 5 | air forces by attitude (wings), torque and stability; entry heat's law; the medium sample down | published lift and stability cases | a winged hull glides |
| 6 | the inside of a hull: the felt acceleration, its own turn, its cells as ground | G-IDENTICAL on the planet and in a hull; R-20's cost gate | the crew stands in a parked hull and floats in orbit |
| later | contact in the star system, the galaxy's field, Areas | | |

Before step 3 the contact is today's rule: a radial floor with rock friction (REGISTERED: uphill costs nothing
until step 3).

B74 holds at each step: no suite, gate or coverage run starts without the owner's word.

---

## 15. The spike (step 0)

A standalone crate outside the workspace: `docs/design/spikes/physics-rapier/`. It changes no game code and no
workspace file. It reads the generator crate for real chunk meshes.

**Its ground is the recipe's own relief (`vd_terrain::sample_box(body, None, key)` and `vd_terrain::extract`),
not the solved ground.** The mesh's structure is the real one: surface nets over 1 m cells in a 62-cell chunk.
The recipe's raw relief is rough: in 121 chunk columns the relief inside one 62 m column is 37 to 131 m, and
37 % of the triangles face the planet's centre (overhangs and caves). The solved ground is smoother at the
metre scale, so its meshes are smaller. The spike's mesh costs are the upper side.

The questions, and the pass numbers that were stated BEFORE the run:

| # | Question | Method | Pass |
|---|---|---|---|
| K1 | Does the pinned engine build beside our tree? | `rapier3d-f64 =0.36.1` with `enhanced-determinism`, Rust 1.97.1 | it builds; the added crates and the build time reported |
| K2 | Do the same inputs give the same record bytes? | one scene twice in one process, and in two processes | zero differing bytes |
| K3 | What does a rebuild from our record cost? | a 200 t box, a stack of five crates and a capsule at rest on chunk ground; the engine's world dropped and built again from the rounded record | a body at rest shifts at most one fine cell (0.98 mm) for each rebuild, with no growth over 100 rebuilds; the stack stands |
| K4 | How do the world's forces enter the engine? | (a) a velocity change before the step, (b) a force; a box on a tilted plane | it holds under `atan μ` and slides over it, the angle within 0.5°; the sliding acceleration within 2 % of `g·(sin θ − μ·cos θ)`; a resting body's speed under 1 mm/s |
| K5 | Which frame for the engine's world? | the rest scene at the origin and at 6.4 × 10⁶ m | the same rest quality within a factor of two; if not, local origins |
| K6 | Is the hand-over seamless? | one body under the same forces, inside the engine and outside it, switched in mid-flight both ways | no step in velocity beyond rounding; the path difference reported |
| K7 | What does a triangle mesh for each chunk cost? | real chunks: generation, extraction and mesh build time, bytes; a capsule's walk across chunk edges; a 250 m/s dive at a ridge | mesh build at most 1 ms a chunk beside the extraction; no vertical kick over one fine cell a tick at a chunk's edge; no tunnel |
| K8 | Do resting bodies cost tick time? | 1, 100 and 600 boxes at rest; then one capsule beside one box | the tick cost does not grow with the count of resting bodies |

Dropped from September's list: its S16 and S17 (the ground as a moving kinematic set). B137 made the ground
fixed in the planet's own frame. Its S8 (snapshot and restore) became K3.

**The results (MEASURED, 2026-12-11).** The program: `docs/design/spikes/physics-rapier/src/main.rs`. Its whole
output, two runs:
- `results_clustering_off.txt` — the configuration that this design proposes;
- `results_clustering_on.txt` — the engine's default contact clustering, for the comparison of §6.2.

Both runs lift the engine's two clamps. The machine: Apple M4 Pro, 14 cores, with other work on it (load
average 12 to 60). So each time is a reading, not a bound.

| # | Verdict against the stated pass | The numbers |
|---|---|---|
| K1 | PASS | It builds on Rust 1.97.1 (a cold build takes 24 s with the generator crate). `rapier3d-f64` brings 47 crates. 11 names are new to the workspace: ena, glamx, matrixmultiply, nalgebra, nalgebra-macros, parry3d-f64, profiling-procmacros, rapier3d-f64, rawpointer, simba, wide. Its `glam` is the workspace's own 0.33.12. |
| K2 | PASS on one machine | A hull, 40 tumbling crates and a walker on real relief, 600 ticks: the same state bits and the same record bytes twice in one process and in a second process, in both runs. NOT measured: a second target (Linux). |
| K3 | at rest: PASS. Awake: FAIL on "no growth" | A body at rest that enters asleep: 0.000000 mm. A stack that is awake at each rebuild, on a flat pad: 0.004 mm under the strict rest rule; 12 to 23 mm in one rebuild under the engine's default rule (the total after 100 rebuilds stays under 4.5 mm; the stack stands). A 1 t box that is awake at each rebuild, on real ground: 0.07 mm at EACH rebuild, the same way (1.39 mm after 20); 0.51 mm with clustering on. The strict rest rule does not cure this slip. The record's rounding: no effect (0.352 mm against 0.349 mm). |
| K4 | force entry: PASS on a flat collider; on a mesh a trade (§6.2). Velocity entry: FAIL. "Coulomb" model: FAIL | Flat collider, force entry: a crate and a 200 t hull start to slide at 40.4° (the law: 40.36°; the scan's step is 0.1°); the acceleration at 42°, 45° and 60° is within 0.01 %; the resting speed is 1.4 × 10⁻⁸ and 2.7 × 10⁻⁸ m/s; the creep in 60 s is 1.1 mm at 39° and 3.7 mm at 40° (crate), 0.2 mm (hull). Mesh, clustering on: 40.4°; the acceleration is within 1.6 % at 42° and 0.3 % at 45°. Mesh, clustering off: 40.0°; the acceleration is 19 to 21 % high at 42°, 6 to 11 % at 45°, 0.7 to 2 % at 60° (the effective `μ` is 0.832 to 0.844). The 2 % pass number fails there. Velocity entry: the crate slides at 39.0°, +208 % at 42°. |
| K5 | PASS | The realm's frame (6.4 × 10⁶ m) and a local origin give the same hold angle, acceleration, depth and creep. Resting speed 1.4 × 10⁻⁸ against 7 × 10⁻¹⁶ m/s. In K3 the pad's stack settles 0.35 mm in one frame and 2.5 mm in the other; the control with no rebuild shows the same two numbers, so this is the stack's own cold settle and not a frame effect. |
| K6 | PASS with the conversion of §5.3 | Force entry, 10 s in the engine, the place against our own step: 0.245 m with no conversion and 0.11 mm with it (the pull alone); 0.283 m and 0.87 mm (the pull, the planet's turn, a push, drag). A stress case in a station's frame (0.1 rad/s, a 30 m/s² push): 0.134 m and 33 mm, where our own step is 8.6 mm off the exact law. |
| K7 | whole-chunk mesh: FAIL (cost). Tiles: PASS. Walk: PASS. Dive: PASS | §6.6 and §6.7. A whole chunk column's mesh: 5.8 to 11.7 ms and 3.6 to 6.7 MB against the stated 1 ms. A 7.75 m tile: 30 to 65 µs (the worst 0.7 ms). The walk: the largest change of the upward speed in one tick is 0.048 m/s at 6 m/s on one whole mesh too (the relief's own), and 0.011 m/s at a chunk's seam. The dive: 0 of 16 launches passed through, in each of 72 cases. |
| K8 | PASS | All asleep: 0.17, 0.75, 0.79 and 0.83 µs a step for 1, 100, 600 and 2 400 crates. One walker awake among 2 400 sleepers: 10 µs a step. A crate holds 1.7 to 2.0 KB. Awake on a flat collider a crate costs 0.67 to 0.71 µs a step; that is NOT the cost on terrain (one crate on a mesh: 13 µs a step). |
| L1 (our own step, no engine) | PASS | G-FALL 100 m: 4.5143 s at the tick and at half the tick (the closed form: 4.5143 s). G-ORBIT 400 km, one turn: 7.3 mm off the closed form at the tick and 1.8 mm at half the tick (second order); the energy holds to 1.4 × 10⁻¹³; with the record's rounding at each tick 16.7 mm. |
| the clamps | found | The engine's defaults change 7 000 m/s into 400.0 m/s and 100 rad/s into 39.27 rad/s in one step. With both clamps lifted: 7 000.0 m/s and 100.00 rad/s. |

**The verdict: GO for rapier, with the settings of §6.2.** The spike changes the design in six places:
1. The world's forces enter the engine as a force (§5.2).
2. The hand-over converts the velocity by half a substep, and the record gets the bit IN ENGINE (§5.3).
3. Both of the engine's clamps are lifted, clustering is off, the edge fix is on (§6.2).
4. Rest gets its own rule and the record's bit AT REST; a body at rest enters the engine asleep (§6.4).
5. The ground's collider is a tile of the chunk's mesh, not the whole chunk (§6.6).
6. A hull on its bound's box has a measured price on fine ground (§8).

**What the spike did NOT measure:**
- the solved ground (only the recipe's raw relief);
- a second machine or target for K2;
- joints, wheels and a hull's true outer shape;
- many awake bodies on a mesh at once, and the tick's whole budget with tile builds on worker threads;
- the hand-over inside a running shard (K6 uses one free body);
- tree trunks and rocks.

---

## 16. Registered approximations and risks

Approximations:
1. The star's tide inside a planet's realm (2.4 × 10⁻⁶ m/s² at the home realm's bound).
2. The moons' pull inside the planet's realm.
3. The pull under the ground (the point mass law).
4. One temperature above the tropopause; no thermosphere.
5. No current in the sea. The waves are look only (B106), so no wave moves a hull.
6. Inside a hull: the parent's turn and the parent's tide are not felt (§9).
7. A hull lands on its bound's box until the block system states its true outer shape.

Risks:
1. The feel of the walk. The server moves the walker and the client only interpolates. The first slice shows
   the feel in the window.
2. Fast flight low over new ground. A 16 m tile takes many seconds to solve (D-SOLVE-SPEED). A body collides
   with the finest ground that the shard holds.
3. The tools' eye. Step 1 changes how every render stand holds its eye (§7).
4. The seam at a hull's door (§11).
5. The engine's version. Rapier's API changed in 0.32 and 0.35. The pin is exact, and the seam keeps the engine
   out of the sim.
6. Two tracks. The terrain track and the physics track both change the wire's versions and the registry.
7. A hull's large flat face on fine ground: 2.1 to 2.6 ms a step while it is awake (§8).
8. Friction on a mesh is 0.7 % to 2.1 % low with clustering off (§6.2).
9. Two engine behaviours belong to the pinned 0.36.1: clustering with the edge fix, and a body that is put in
   asleep (§6.4). An upgrade of the pin runs the spike again first.
10. The collider's cost on the solved ground is not measured (§15).

---

## 17. Open questions for the owner

To be completed after the reviews. The questions that this revision holds:

- **Q1 — one medium function** for air and water (§4.3–§4.6). Recommended: yes.
- **Q2 — the level term** falls with `(R/r)⁴` above the ground, so an orbit is Kepler's and no acceleration
  steps at the realm's bound (§4.2). It amends how B137 Q5 is applied above the ground. Recommended: yes.
- **Q3 — the ground's collider**: tiles of the one extractor's mesh around each body near the ground (§6.6).
  MEASURED: a whole chunk is too large; a tile costs 30 to 222 µs. Recommended: yes.
- **Q4 — rest is a derived state** and replaces PARKED; the record holds the bit AT REST (§6.4). MEASURED: a
  body at rest comes back with no shift. Recommended: yes.
- **Q5 — the record is the state at each tick's end**, on grids fine enough for one drive unit (§3.3).
  MEASURED: the rounding does not disturb an orbit or a resting stack. Recommended: yes.
- **Q6 — the SL6 asks** A1 and A2 with their measured sizes (§12).
- **Q7 — the radius that the pull holds at** (§4.1, found beside). Today the pull at the drawn sea level is
  9.908 m/s², 0.92 % over the charter's 9.818 m/s², because `G·M` uses the stated radius and the ground uses the
  ladder's radius, 29 km lower. Which radius is the charter's gravity stated at? Recommended: the ground's
  datum, so that the charter's number is the number that a player feels at the sea. It is a change of the
  planet's pull by 0.92 %, so it waits for the owner's word.
- **Q8 — go for rapier** with the settings of §6.2 (§15's verdict). Recommended: yes.

---

## Revision log

- **Revision 1 (2026-12-11).** The draft, before the spike and the reviews.
- **Revision 2 (2026-12-11).** The spike's results: §15 filled; §3.3, §4.1, §5.2, §5.3, §6.2, §6.4, §6.5, §6.6,
  §6.7, §8, §13, §16 and §17 changed by them. Before the reviews.
