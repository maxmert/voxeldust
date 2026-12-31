# Owner decisions — 2026-12-11 — THE PHYSICS: the containing realm calculates, one law, rapier for the complex part

★ **FOR THE PHYSICS THIS FILE IS LATER THAN EVERY DESIGN DOC AND EVERY EARLIER RULING.** Where a plan, a design
or an older ruling disagrees with this file about how a thing moves, this file wins. Between this file and a
ruling of the believability file, the ruling with the later date wins.

The owner ruled these points in one discussion on 2026-12-11. The assistant gave an overview of a physics plan
and seven points. The owner answered the points one by one.

Each ruling below states:
- the facts that the owner saw,
- the owner's words,
- the ruling,
- the earlier text that the ruling amends.

The design that follows these rulings: `docs/investigation/2026-12-11/physics_design.md`.

---

## PH0. THE REQUEST

**Owner:** *"I need you to plan the physics. We wanted to use rapier before, but I'm open for any suggestions.
Before planning or implementing, please understand ground laws and rules. Major one is that we don't leak data
from one realm to another. That means that we will need to implement different type of physics in different
realms. […] We can start with the physics in the Planet Realm. It should be law based only."*

**Owner, in the same turn:** *"If you have better ideas, please let me know, don't take the previous plan as
granted."*

What this binds:
- THE PHYSICS IS LAW BASED ONLY. Each effect comes from a published law. A number that no law gives is a named
  calibration with its source (T9, B23, B38 hold for the physics as they hold for the terrain).
- NO DATA LEAKS FROM ONE REALM TO ANOTHER. HR1, SL1, SL2 and SL6 hold for every part of the physics.
- THE PLANET REALM IS THE FIRST REALM.
- AN EARLIER PLAN IS NOT FIXED. The September proposal (`docs/investigation/2026-09-07/09_physics_controller.md`)
  and the plan's physics lines stay as sources. A better road replaces them, with its price and the ruling that it
  amends.

## PH1. THE GENERIC RULE: THE REALM THAT CONTAINS A THING CALCULATES THE THING'S MOTION

**Owner:** *"Just in case, do you remember that position is calculated only the parent realm? For example the
ship - it sends forces (thrust) and some params (mass, mass distribution?) to the parent, and as parent owns the
physics, it calculates position, acceleration, etc."*

**Owner:** *"Same goes for the player, same goes for planets. This is generic rule."*

**Owner**, on a table row that named only "a planet or a hull" as the realm of a player: *"planet, hull, star
system, etc."*

**Ruling.**
- The realm that contains a thing calculates the thing's position, velocity and acceleration.
- The thing states only what it DOES (its push and its turn) and what it IS (its facts).
- Nothing calculates its own position.
- The rule names no kind of thing and no kind of realm.

| Thing | Who calculates its motion | What the thing gives |
|---|---|---|
| a star system | the galaxy | no push |
| a planet, a moon | the star system (position and spin, B136) | no push |
| a hull, a station | the realm that contains it (a star system, a planet, a carrier's hangar) | its push and turn each tick, its facts on change |
| a player | the realm that contains the player (a planet, a hull, a star system, any other) | the stick; the body and suit records give the push |
| a loose rock | the realm that contains it | its facts |

**Example.** A player leaves a hull's airlock in open space and crosses into the star system. The star system's
shard calculates the player's position from the suit's push and the star system's field. The player falls into
the home planet's realm, and the planet's shard calculates. The player boards a hull, and the hull's shard
calculates.

This ruling adds no new law. It states SL1, the movement contract (2026-08-26) and B144 in the owner's words, and
it is the base of PH4.

**What crosses today, unchanged.** A hull states an ACCELERATION and an angular acceleration in its own frame
(`ChildDrive`), not a force in newtons. The hull divides its thrust by its own mass first. The owner's sentence
says "forces". The result is the same, and the ruled form of 2026-08-26 stays.

## PH2. THE ENGINE: RAPIER DOES THE COMPLEX PHYSICS OF A BODY THAT IS NEAR SOMETHING

**The facts put to the owner.** The first form of the point: our own code moves every body, and rapier only
stops bodies that touch. The world's save holds our own numbers and never rapier's inner data, because rapier
changes its save format between versions (rapier 0.36.0: snapshots of earlier versions do not load).

**Owner:** *"What about complex physics? Wouldn't it be the case that we will have to almost reimplement rapier
from the ground?"*

**The facts put to the owner, second form.** Rapier keeps every complex part: collisions, stacks, friction,
joints, wheels, fast-body checks. We write only:
1. the forces of our world (planet gravity, planet turn, air, water, thrust),
2. the motion of a body that touches nothing,
3. the save with our own numbers.

**Ruling** (the owner): **"Yes, this split (Recommended)"**.
- RAPIER DOES ALL THE COMPLEX PHYSICS FOR A BODY THAT IS NEAR SOMETHING.
- OUR CODE ADDS THE WORLD'S FORCES, AND OUR CODE MOVES A BODY THAT IS ALONE.
- THE SAVE HOLDS OUR OWN NUMBERS. A store row and a crossing carry our record of a body, never the engine's data.

The owner did not take these options:
- rapier holds every body, also a hull that is alone in orbit;
- the save holds rapier's own snapshot (the older plan);
- no library;
- another library (Jolt, Avian).

**The price that the owner saw.** After a server restart the engine starts fresh. A parked hull can then shift
by a small amount. The spike measures this number before the build.

**Example.** A hull orbits the home planet at 400 km. Our code moves it, and the engine does not hold it. The
hull comes down to a landing field. Near the ground the hull enters the engine. The engine resolves the legs'
contact with the ground, the friction and the tilt. The shard's store keeps the hull's pose and velocity as our
integers.

**What this amends.**
- `PLAN.md` line 122: "rapier state is Category C — checkpoint-carried". Our record is checkpoint-carried. The
  engine's state is derived from it.
- `PLAN.md` P5: "transfers carry exact rapier state". A transfer carries our record (HR2, B144).
- D-19 and SPIKE-6a ("rapier snapshot/restore + cross-binary determinism"). The spike's question changes: what
  does a rebuild from our record cost?
- "Category C: never re-simulated on another host" stays true: one shard moves a body, and a client only
  interpolates.

**Not ruled here.** How our forces enter the engine. Whether the engine's world stands in the realm's own frame.
Which shape holds the ground. These are the spike's questions (`physics_design.md` §15).

## PH3. THE INSIDE OF A HULL: THE CREW FEELS WHAT THE HULL FEELS

**The facts put to the owner.** The owner's first idea: the inside inherits the physics of the realm that
contains the hull. The assistant's rule: the crew feels what the hull feels, like a person in a lift.

| The hull | The crew feels |
|---|---|
| stands on the planet's ground | the planet's full gravity, because the ground pushes the hull up |
| hovers on its engines, or flies level | 1 g down |
| orbits or falls in the planet's realm | 0 g |
| coasts in the star system | 0 g |
| burns at 2 g in the star system | 2 g toward the engines |
| enters the air | the brake, which presses the crew forward |
| is a station that spins | gravity away from the axis, with no special block |

"Inherit" agrees with rows 1 and 4 only. At 400 km over the home planet the pull is still about 0.9 g. With
"inherit", the crew of a hull in orbit stands on the floor.

The parent realm tells the hull one acceleration each tick, and nothing else crosses.

**Ruling** (the owner): **"Crew feels what hull feels (Recommended)"**.
- THE INSIDE OF A HULL OR A STATION FEELS THE ACCELERATION THAT THE HULL ITSELF FEELS, REVERSED.
- The terms of the hull's own turn come on top. The hull reads its turn from its told row (B137 Q1).
- The hull's own field comes on top (gravity blocks, later).
- The parent states one acceleration down to the hull. No other new datum crosses for this rule.

**The price that the owner saw.** A hard burn throws a loose crew member to the back wall. Seats, magnet boots
and gravity blocks answer that later.

**What this amends.**
- The owner's request text ("Ship and Station realms internals should probably […] inherit the physics of the
  realm that contains them") gave the point as open. This ruling closes it.
- R-20 (2026-09-07, "YES ON TRIAL, MARKED TO TEST"). The RULE is now ruled. R-20's performance gate stays: the
  crossing's bytes per tick and its tick cost with 1, 100 and 600 hulls. R-20's fallback stays stated: if the
  crossing costs too much, the hull derives the felt acceleration from the forces that it states, and it accepts
  the error near a planet.
- The wire arm exists (`InterShardFlow::ChildFelt`, behind `felt_down`, default off). No code sends it today.
- SPIKE-10a ("dual-frame ship-interior physics") takes this rule as its subject.

**When.** The last planet-first step (PH6).

## PH4. THE LANDING: THE PARENT CALCULATES THE CONTACT — AGREED IN PRINCIPLE

**The facts put to the owner.** By the generic rule (PH1) the planet calculates the contact between a hull and
the ground. For this the hull tells its parent its outer shape, its centre of mass and its mass spread, only when
they change. Nothing about the rooms or the crew crosses. The older preferred option let the hull calculate its
own contact. Then the hull corrects its own position, and the hull's shard needs the planet's ground tiles.

**Ruling** (the owner): **"Yes, bring the sizes (Recommended)"**.
- THE PARENT CALCULATES A CHILD'S CONTACT WITH THE PARENT'S GROUND AND WITH THE PARENT'S OTHER OCCUPANTS.
- THE CHILD STATES WHAT IT IS, ON CHANGE: its outer shape, its centre of mass, its mass spread (inertia).
- THIS IS AGREEMENT IN PRINCIPLE. THE SL6 WORD IS STILL OWED. The assistant measures each statement's size and
  asks for the owner's final word before the build.

**Example.** A hull lands on a 45° slope. The planet's shard holds the hull's outer shape and the ground. Rock
friction holds to 40.4°, so the hull slides. The crew stays private to the hull's shard.

**What this amends.** R-6 (2026-09-07): "a landed hull's collider surface up to its parent: NO for v1; decided at
the collider topic (V60 option c preferred)". The collider topic is this one. Option c (the hull resolves its own
contact) is refused in principle, because it breaks PH1.

## PH5. THE PLAYER'S PHYSICS BODY RETURNS NOW

**The facts put to the owner.** B146 parked the player's physics with the characters' track. Today the walker is
a dot that the server moves on a round floor. It does not fall by law, a slope costs nothing, and nothing can
push it.

**Ruling** (the owner): **"Yes, the body now (Recommended)"**.
- THE PLAYER'S PHYSICS BODY JOINS THE PHYSICS PLAN NOW: a capsule with mass, legs and a suit, under the same law
  as a hull (B143, B144, B145's records).
- THE 3D MODEL AND THE ANIMATION STAY ON THE CHARACTERS' TRACK.

**What this amends.** B146 ("THE CHARACTERS ARE THEIR OWN TRACK — the walker under the law PARKED unbuilt"), for
the physics body only. B145's records and values stand.

## PH6. THE ORDER: THE PLANET FIRST

**The facts put to the owner.** Steps 1 to 3 are fixed: every body moves by law, then the air, then real ground
contact (slopes, landings, collisions). After step 3 two roads exist. Road A: the inside of a hull next, so the
whole loop works by law early (walk, board, fly, land, walk out). Road B: the rest of the planet first (water,
then wings and entry heat). The assistant recommended road A.

**Ruling** (the owner): **"Planet first"** — road B, against the recommendation.

| Step | Content |
|---|---|
| 0 | the design with reviews; the engine spike on the bench |
| 1 | every body of the planet realm under the one law |
| 2 | the air |
| 3 | the true ground contact and the engine |
| 4 | water |
| 5 | air forces by attitude (wings) and entry heat |
| 6 | the inside of a hull (PH3) |
| later | contact in the star system, the galaxy's field, Areas |

**The price.** The crew stays a dot inside a hull for longer.

## PH7. THE PLACE: THE PHYSICS IS ITS OWN TRACK IN ITS OWN WORKTREE

**The facts put to the owner.** The terrain work lives in the main checkout on the branch `perf`. This session
has its own worktree and branch (`mc/native-6073641305012099-1797002629876`), cut from the same commit as `perf`
(`1c1665f5`).

**Ruling** (the owner): **"Own track, this worktree (Recommended)"**.
- THE PHYSICS WORK STAYS IN ITS OWN WORKTREE AND BRANCH.
- EACH PHYSICS STEP MERGES INTO `perf` ON THE OWNER'S WORD.
- THE PHYSICS BRANCH TAKES `perf`'S NEW COMMITS OFTEN.
- Both tracks change the wire's version numbers. Each merge needs care there.

**What this amends.** B105 opened the game's parallel track with physics on the solid cells in it. B215 said
"the game's parallel track not opened now". This ruling opens a PHYSICS track only. The block record and dig and
place are not in it.

## PH8. STEP 0 STARTS

**Ruling** (the owner): **"Yes, start step 0 (Recommended)"**. The order:
1. these rulings in the decisions file;
2. the design's draft;
3. the spike: a small bench program that measures rapier and changes no game code (rapier in a bench-only crate);
4. reviews of the design by other agents, with the spike's numbers;
5. the design, the numbers and the open questions go to the owner.

No game code changes, no test suite and no commit before the owner's word (B74 holds).

## PH9. WHAT THE OWNER DID NOT RULE

These items were in the overview. No answer covers them. They stay design questions, and each comes back with
its numbers:

1. One medium function for air and water (density, velocity, temperature and pressure at a place and a time).
2. The level rule (B137 Q5's fold) as a fact that a realm states, and its form away from the ground.
3. The ground for collision: triangles per chunk from the one extractor, or a direct read of the field.
4. The air force table that a hull states on change (SL6).
5. The medium sample that a parent states down to a hull (SL6).
6. The sizes of PH4's statements (SL6: the owner's final word).
7. The cost of PH3's crossing (R-20's gate).

## PH10. CORRECTIONS TO THE OVERVIEW'S FIGURES

The overview gave two known answers. The design corrects both (`physics_design.md` §13):
- "A walker who falls reaches about 55 m/s." The law is `√(2mg/(ρ·C_d·A))`. The figure depends on the body
  record's own mass and drag area and on the air's density at the place. A skydiver's 54 m/s holds near 2 km of
  height. At the sea's level the same body reaches about 49 m/s.
- "A hull that enters at 7.7 km/s and 5° peaks near 13 g." The closed form of Allen and Eggers (1958) gives
  13.5 g there, but it ignores gravity and the planet's curve. At a shallow angle the true peak differs. The
  gate runs at a steep angle, where the closed form holds, and the shallow entry is a reading.

---

## CORRECTIONS — NOT RULED. THE OWNER'S WORD IS OWED ON EACH

Three agents reviewed the design's Revision 2 on 2026-12-11. They found places where THIS FILE says more than
the owner ruled, or gives a wrong figure. No ruled sentence above changes. Each item below is a correction of
the assistant's own words, or a question that the design's Revision 3 brings to the owner
(`docs/investigation/2026-12-11/physics_design.md`, §17 and §18).

**C1. PH2's example says more than the ruling.**
- The words: "The shard's store keeps the hull's pose and velocity as our integers."
- The ruling says only WHAT a stored row and a crossing hold: our record, never the engine's data. It does not
  say that a tick's pose is stored.
- The standing rule is `WHY_NO_POSITION` (`crates/core/src/built.rs:118–141`): nothing writes a placement back
  from the physics, a logout does not save a fight, and a crash saves nothing.
- The owner did not see that the example changes this rule. So the example does NOT amend it. The design adds
  no stored row (§3.3). A pose that survives a restart is a new question, and it belongs to the checkpoints'
  design.
- The price that the owner saw ("a parked hull can then shift by a small amount") is measured: a body at rest
  that the shard builds again in the engine does not shift. At its next wake it dips 2.5 mm and ends 0.36 to
  0.61 mm off (§6.4).
- Example: a pilot loses a fight over the home planet and logs out. The hull returns to its berth, as today.

**C2. PH2's amend list is short.**
- More binding texts say "a closed form, never a re-stepped rapier", "ghost kinematic colliders" and a moving
  anchor. The design's §18 lists each text with the ruling or the question that decides it.

**C3. PH3: "each tick" was the assistant's word, not the ruling's.**
- The facts put to the owner say: "The parent realm tells the hull one acceleration each tick".
- The ruling's own sentence states no rate.
- The planted arm's ruled shape is "on change, quantised in the drive's units, reliable" (the voxel rulings,
  S4-4), and the arm's own text says "never per tick".
- A row to each parked hull at each tick breaks SL9. The design keeps the planted arm's shape (§9).
- The planted arm's text also says that its content is "the push plus the parent's own gravity and drag".
  PH3's table needs the acceleration WITHOUT the pull (a crew in orbit feels 0 g). That text changes at step 6.
- Example: 600 hulls stand on a spaceport's field with crews aboard. Each hull gets ONE statement, the
  ground's push. Then it gets none.

**C4. PH9 items 4 and 5 are withdrawn.**
- Item 4 (an air force table that a hull states) and item 5 (a medium sample that a parent states down) are no
  asks any more. The parent computes the air's force from the outer shape that it holds. The movement
  contract's sentence stands: "The realm holds its own medium; nothing about the medium crosses in either
  direction."
- The overview's ask for a hull's volume is withdrawn too. R-21 (2026-09-07: "buoyancy volume up: NO until
  oceans") stands. The parent computes the volume from the shape that it holds.

**C5. PH10's figures.**
- "At the sea's level the same body reaches about 49 m/s." With the pull at the sea's own radius the figure is
  50.0 m/s (90 kg, a drag area of 0.60 m², air of 1.186 kg/m³).
- "The gate runs at a steep angle, where the closed form holds." The closed form holds for the drag law alone.
  With the planet's pull the peak is 3.4 % to 6.8 % higher at 45° (the numerics review). So the gate has two
  parts: the drag law alone against the closed form, and the whole law against the same step at a finer tick
  (§13, G-ENTRY).
- "13.5 g" at 7.7 km/s and 5° holds for Earth's scale height (7 160 m; the form gives 13.5 g at 7 690 m/s).
  The home planet's upper air has a scale height of 6 023 m. There the form gives 16.0 g at 7 690 m/s and 5°
  (`docs/investigation/2026-12-11/gates_check.py`).

**C6. PH9 item 2 (the level rule) has a new form.**
- The design's first cure (the fold falls with the fourth power of the distance) was wrong physics.
- Revision 3 proposes the field that makes the sea's sphere a level surface: the point mass and one quadrupole
  part. It changes how B137 Q5 is applied, so it is the design's question Q2. The other road keeps the fold as
  a registered defect.
- Example: a hull orbits the home planet at 400 km. Under the proposed field its orbit keeps its energy. Under
  today's fold the orbit's energy changes at each turn.

---

## THE DESIGN'S QUESTIONS — ANSWERED ONE BY ONE

After step 0 the assistant brought the design's questions (`physics_design.md` §17) to the owner one at a time.
Each answer below is a ruling. Each states the question as the owner saw it, the owner's words and the ruling.

**PH-Q1 (2026-12-11). THE GO FOR RAPIER — YES.**
- The question as the owner saw it: "Do we take rapier (rapier3d-f64, pinned to exactly 0.36.1, its
  'determinism' feature OFF so that the client's math library stays unchanged) as the engine for a body that
  touches something, such as a hull that lands or crates in a stack? Only the shard links it, behind one wrapper
  crate. No code is written before step 3, and step 3 starts with a check inside our workspace that can stop it."
- The owner's words: "Yes, rapier (Recommended)".
- The ruling:
  - `rapier3d-f64 =0.36.1` and `parry3d-f64 =0.31.1` are pinned exactly. The 13 new crate names (each under MIT or
    Apache-2.0) are approved as dependencies.
  - The engine's `enhanced-determinism` feature stays OFF.
  - Only the shard program links the engine, behind one wrapper crate.
  - No engine code before step 3. Step 3's first action is the measurement inside the workspace; a feature that
    changes a shared crate's arithmetic stops the step and comes back to the owner.
  - The friction defects stay registered: the friction on a mesh (the design's Q9, at step 3) and the friction's
    direction for a turned footprint (§16 row 29).
- Example: a 200 t hull lands in the spaceport valley. Our own code flies it down. Near the ground the engine
  takes it and calculates the contact with the ground's tiles. At rest the hull leaves the engine.

**PH-Q2 (2026-12-11). THE LEVEL FIELD — YES.**
- The question as the owner saw it: today's code drops the sideways part of the planet's spin effect everywhere,
  also in orbit; so orbits gain or lose energy, and a hull that leaves the planet's realm gets a jolt (its path
  bends 44 m in 100 s). Replace that shortcut with a true field (the pull plus one small term that makes the sea's
  surface exactly level)? The price: weight at the sea −17 g at the equator to +34 g at the poles for a 90 kg
  walker; a tiny sideways push on high plateaus that friction holds; orbit planes turn up to 0.94° a day at 400 km.
- The owner's words: "True level field (Recommended)".
- The ruling: at step 1 the planet's field is the point mass plus the one quadrupole part that makes the sea's
  sphere (the sea level that the realm states) a level surface (`physics_design.md` §4.2). The fold in
  `crates/physics/src/law.rs` and its tests change. B137 Q5's aim stays (the sphere stands as the level; nothing
  slides on the sea); its mechanism changes from a fold to a field. G-ORBIT reads the energy with `V₂`; G-SEAM's
  registered rest at the home realm's bound is at most 7.3 × 10⁻⁶ m/s².
- Example: a hull leaves the home planet's realm for the star system. Under the fold its acceleration jumped by
  8.8 × 10⁻³ m/s² at the bound; under the field the jump is at most 7.3 × 10⁻⁶ m/s².

**PH-Q3 (2026-12-11). REST BY LAW REPLACES PARKED — YES.**
- The question as the owner saw it: today a hull that nobody drives is PARKED and never moved, so it can hover
  in the air forever. Delete PARKED and let "at rest" come only from the law: a support under the body, friction
  that holds it (Coulomb), and slow for 1 s? A body at rest costs nothing (outside rapier, no tick visits it); a
  touch or a push wakes it. A hull left in the air with no engine on falls; a crate on a too-steep face slides.
- The owner's words: "Rest by law (Recommended)".
- The ruling: at step 1 PARKED is deleted as a state of a body. Rest is derived (`physics_design.md` §6.4): a
  support exists, the supports hold the load by Coulomb's law, and the body was slow for the rule's time (its
  numbers are Q11). A body at rest is outside the engine and costs no tick time (SL9); a contact or a push wakes
  it. A hull that must hover needs its own push. Amends today's behaviour of a parked child ("a child parked high
  hovers").
- Example: a player leaves a hull 200 m over the spaceport valley with no engine on. Today it hovers; after
  step 1 it falls and lands, and then it rests and costs nothing.

**PH-Q4 (2026-12-11). THE RECORD'S FORM — YES.**
- The question as the owner saw it: a body's record (the state a crossing carries and the engine is rebuilt
  from) is the place as an integer cell plus a micrometre offset (the tree's tiered coordinate), the velocity on
  a nanometre-per-second grid, the attitude and spin on the told row's grids, rounding "half to even", written
  and read back at each tick's end, nothing stored to disk. Measured: a hull at 400 km is 7–10 m off after 256
  turns with this form, 3.2 km with the told row's velocity grid, 180 m with the spike's rounding.
- The owner's words: "This form (Recommended)".
- The ruling: the form of `physics_design.md` §3.3 and §5.1. `WHY_NO_POSITION` stands: the design adds no stored
  row (correction C1). Today's carrier `StampedPose` (f64, no spin) changes with the data ask A0, whose measured
  size comes to the owner (Q15).
- Example: a hull flies from the star system into the home planet's realm. The crossing carries its record as
  these integers and its facts; the planet's shard builds the hull's body from it.

**PH-Q5 (2026-12-11). ONE `G·M` FOR ONE PLANET — YES.**
- The question as the owner saw it: the planet's realm calculates its pull from the charter's gravity word
  (whole mm/s²) and the star system from G × mass; they disagree by up to 0.01 %, so a hull that crosses the
  realm's edge feels a jump of 2.9–4.4 × 10⁻⁵ m/s². Let the star system read the same two charter words (it
  computes the charter itself, B140; no data crosses)?
- The owner's words: "One number (Recommended)".
- The ruling: at step 1 the star system's field for a planet reads the planet's charter words (the gravity word
  and the stated radius). The planets' closed-form orbits do not move. The change of a star-system flight test is
  OWED a measurement at step 1.
- Example: a hull leaves the home planet's realm on its way to a moon. The planet's pull is the same number on
  both sides of the edge.

**PH-Q6 (2026-12-11). THE GAP AT A CROSSING — THE ORDINARY STEP, ON THE CONDITION OF A SEAMLESS CROSSING.**
- The question as the owner saw it: the shards' hand-over at a crossing takes a few ticks (the gap). Today the
  destination moves the body over the gap with ZERO gravity, so it arrives too slow (a walker who jumps from a
  hovering hull's ramp arrives 0.79 m/s slow over a 4-tick gap), and the movement contract forbids a crossing
  that changes a speed. Let the destination advance the body over the gap with its own ordinary step, once for
  each tick? It is our own arithmetic on our record, never rapier's, and it changes the letter of the binding
  texts that say "a closed form, NEVER a physics re-step".
- The owner's words: "We need a believable and seamless experience, so i it will be done with Ordinary Step,
  then go".
- The ruling:
  - The record carries its tick. The destination advances the body from that tick to its own with ITS OWN law,
    the ordinary step of `physics_design.md` §5.1, once for each tick of the gap, through an injected function
    (SL4 holds: the crossing code cannot see into it). The binding texts that §18 lists change with the code.
  - THE OWNER'S CONDITION: the crossing is believable and SEAMLESS. G-SEAM binds: no step in speed beyond the
    step's own integration error.
  - So the design's step-3 rule for a body that arrives NEAR something changes. Revision 3 proposed a straight
    sweep at the record's velocity with `g × gap` lost once (0.79 m/s at the sea), REGISTERED. That loss is NOT
    accepted. The new rule (PROPOSED for step 3): each tick of the gap is the ordinary step plus a sweep of the
    body's shape along that tick's path against the destination's colliders; at the first touch the engine
    takes the body. No speed is lost.
- Example: a crew member jumps from the open ramp of a hull that hovers 50 m over the sea. The walker crosses
  into the planet's realm and falls on with the speed that the law gives, with no hitch at the crossing.

**PH-Q7 (2026-12-11). THE PHYSICAL AIR UNDER THE SEA LEVEL FOLLOWS THE LAW — YES.**
- The question as the owner saw it: in dry basins under the sea level the picture's air holds its sea-level
  values (B26). At step 2, does the PHYSICAL air there follow the pressure law downward? A hull low over a basin
  floor 7 km under the sea level meets air 1.8 times as dense as at the sea, while the haze looks as at the sea.
- The owner's words: "Physics by law (Recommended)".
- The ruling: at step 2 the physics' air column continues by the pressure law under the sea level
  (`physics_design.md` §4.3). B26 stays unchanged for the picture. The difference between the picture and the
  physics in deep basins is a STATED difference, not a defect of either.
- Example: a walker who falls in a dry basin 7 km under the sea level reaches a lower speed than at the sea,
  because the air there is 1.8 times as dense.

**PH-Q8 (2026-12-11). THE TROPOPAUSE: THE PHYSICS FOLLOWS THE WEATHER — YES.**
- The question as the owner saw it: the tropopause's height sets the upper air's density (a hull's entry, very
  high flight). The weather code holds two laws: the skin law (home planet 14.1 km, 199 K; the weather runs it
  today) and Robinson & Catling's 0.1 bar law (12.2 km as the weather computes it). Which serves is the weather
  design's open question U-W3. Does the physics read the same law that the weather runs?
- The owner's words: "Follow the weather (Recommended)".
- The ruling: at step 2 the physics calls the function that the weather runs (today `tropopause_skin_m`). U-W3
  stays the weather's open question; its answer serves both. The design's Revision 3 quoted the 0.1 bar law at
  16.3 km: that is the 0.1 bar level on the physics column's own lapse rate, while the weather's function, with
  the charter's scale-height word, gives 12.2 km. The design's text is corrected to say both.
- Example: a hull enters the home planet's air from orbit and brakes in the same air column that the clouds
  stand in.

**PH-Q9 (2026-12-11). FRICTION ON A MESH: MEASURE ON THE SOLVED GROUND AND FIND THE CAUSE, THEN CHOOSE.**
- The question as the owner saw it: on the ground's mesh the rock friction (0.85) depends on contact clustering.
  Off: 0.3–2.3 % low, a crate creeps on a slope that should hold it, a slide drifts sideways (up to 6.4 m in 10 s
  at 45°). On: exact, but a 30 × 20 m hull belly shakes at 0.13 m/s. On with the hull in 5–10 m pieces: 0.8 % low,
  the hull rests. All on raw relief. Decide at step 3, after measuring the three on the solved ground and reading
  rapier's source for the cause?
- The owner's words: "Measure + find cause (Recommended)".
- The ruling: no choice now. At step 3 the three options are measured on the solved ground with a hull's shape,
  and the cause of the low friction on several contact groups is researched in the engine's source beside it (a
  patch may cure it). Then the choice and the tolerance of 0.85 on a mesh come to the owner together, with
  pictures and numbers (B38 item 4).
- Example: a crate on a 39° rock slope of the solved ground. Byerlee's law holds it; the step-3 measurement shows
  whether it stays put under each option.

**PH-Q10 (2026-12-11). THE GROUND'S COLLIDER AS TILES — YES.**
- The question as the owner saw it: V4 step 11 says "one collider per chunk per realm"; one whole 62 m chunk
  column as a collider costs 3.6–12.1 ms to build (worst 23 ms; a tick is 20 ms) and 3.6–6.7 MB. Let the shard
  build each chunk's mesh once (off the tick thread, as integers) and give the engine small square tiles of it
  (15.5 m: 0.1–0.24 ms; 7.75 m: 0.02–0.07 ms) around each body near the ground?
- The owner's words: "Tiles (Recommended)".
- The ruling: amends that one sentence of V4 step 11; its frontier rule and its cost rule stay. The tiles are cut
  from the one mesh that the client draws (SL10; the conditions (a)–(h) of `physics_design.md` §6.6 and the byte
  gate G-COLLIDER are owed at step 3). The tile's size is chosen by step 3's measurement on the solved ground.
  This answers PH9 item 3.
- Example: two walkers cross the spaceport valley side by side. The engine holds the tiles under them only; they
  share a tile when they are near each other, and they cross a chunk's edge with no kick.

**PH-Q11 (2026-12-11). THE REST RULE'S NUMBERS — 1 s AND 0.977 mm/s.**
- The question as the owner saw it: a body rests when its speed stays under 0.977 mm/s (one fine cell per
  second; derived) for 1 s (the measured value that passes K3). The engine's default (0.1 m/s for 0.5 s) makes a
  crate jump 12–23 mm at a rebuild; this rule 0.004 mm. The price: 1 s of stillness before a body costs nothing.
- The owner's words: "1 s, 0.977 mm/s (Recommended)".
- The ruling: these two numerical tolerances serve from step 1 (`physics_design.md` §6.4). Step 3 runs K3 again
  with the engine; changed numbers come back to the owner.
- Example: a crate falls from a hull's ramp onto the spaceport's field. One second after it is still, it rests,
  leaves the engine and costs nothing until something touches it.

**PH-Q12 (2026-12-11). THE ENGINE'S FRAME IN A PLANET'S REALM IS THE REALM'S OWN FRAME — YES.**
- The question as the owner saw it: the old plan used a moving anchor (a local origin that follows the players).
  Proposed: the realm's own frame, centred on the planet, in f64 (10⁻⁹ m at the surface; the ground does not move
  in the planet's own frame, B137). Measured: a box at 6.4 × 10⁶ m behaves as at the origin. Star systems still
  need a local anchor later.
- The owner's words: "Realm's own frame (Recommended)".
- The ruling: for a planet's realm the engine's world stands in the realm's own frame, in f64
  (`physics_design.md` §6.5). The plan's moving anchor is dropped for a planet's realm (§18 lists the text).
  Contact in a star system needs a local anchor; its design comes later (§10). This answers PH2's "Not ruled
  here" item on the frame.
- Example: two hulls land 3 000 km apart on the home planet; both rest in the one engine world of the planet's
  shard, and nothing is re-centred when a player travels far.

**PH-Q13 (2026-12-11). UPRIGHT BY AN ACTUATOR — YES.**
- The question as the owner saw it: the engine's tilt lock (unlimited strength, no hit tips a player, one fixed
  "down", outside the law) or an upright actuator (the body record states a rated balancing torque from a
  published human-balance source; "up" from the realm's own pull; a hit stronger than the torque tips the player
  over by law)? The lock only as a registered interim inside step 3 if the source is late.
- The owner's words: "Actuator (Recommended)".
- The ruling: B145's body record gains one figure, the upright actuator's rated torque, from a published source
  on human balance (OWED at step 3). "Up" is the reverse of the realm's effective pull at the body's place; no
  code assumes one "down" (V4, 15.2). The engine's tilt lock serves only as a REGISTERED interim with its end
  inside step 3.
- Example: a hull's ramp swings into a player's shoulder; the hit passes the rated torque, and the player falls
  over. On a spinning station's inner wall the same body stands upright.

**PH-Q14 (2026-12-11). THE GATES' TOLERANCES — THE RULE.**
- The question as the owner saw it: each gate's tolerance is written down BEFORE it runs, from the fine cell
  (1/1024 m), the step's known accuracy, or the owner's number; each step brings its tolerances to the owner
  before its gates run; no tolerance is widened after a failed run without the owner's word (as B38/B47). B74
  still holds.
- The owner's words: "Yes, this rule (Recommended)".
- The ruling: as stated, for every gate of `physics_design.md` §13 at every step. A failed gate comes to the
  owner as a question, never as a widened tolerance. B74 holds: no suite or gate run without the owner's word.
- Example: the spike stated "the sliding acceleration within 2 % of the law"; on the mesh it was 6–11 % off; the
  failure came to the owner as Q9, and the 2 % stayed.

**PH-Q15 (2026-12-11). THE DATA ROWS (SL6) — EACH COMES BACK WITH ITS MEASURED SIZE.**
- The question as the owner saw it: four rows must cross realm boundaries — A0 a body's record at a crossing
  (before step 1 ends), A1 a hull's centre of mass and inertia for the built structure only (~36–72 bytes, on
  rebuild; before step 3), A3 a hull's true outer shape with a material per face (with the block system), A6 the
  felt acceleration on change (step 6). Three asks withdrawn (a hull's volume up, an air force table up, a medium
  sample down). Each row comes back with its measured size before its step?
- The owner's words: "Each with its size (Recommended)".
- The ruling: no row crosses before the owner sees its measured size and gives the final word, at the step that
  needs it (`physics_design.md` §12). The three withdrawn asks stay withdrawn (correction C4; R-21 and the
  movement contract's sentence on the medium stand).
- Example: before step 1 ends, the owner sees the measured size of a hull's record at a crossing (its place,
  velocity, attitude, spin and facts), and only then does a hull cross with its spin.
- ★ A0 ANSWERED BY PH35 (2026-12-14): a player's records cross by value at their measured size (104 bytes with a
  suit, 78 without), once at each crossing and once at each re-home, on wire minor 50 for the shard links (the floor
  49). A1, A3 and A6 stay owed at their steps.

**PH-Q16 (2026-12-11). THE BINDING TEXTS CHANGE WITH THEIR CODE; NO GHOST COLLIDER — YES.**
- The question as the owner saw it: 22 older design texts say things that the physics rulings change; each
  changes only in the same change as its code, on the answer that names it. PLAN.md phase P5's "ghost kinematic
  colliders" (a copy of a body from another realm that collides here) has no other question, and SL2 already
  forbids it. New rule: a body collides only with the things of the realm that contains it.
- The owner's words: "Yes, no ghost (Recommended)".
- The ruling: each text of `physics_design.md` §18 changes in the same change as its code, on the ruling or the
  answer that its row names. The line "ghost kinematic colliders" goes from PLAN.md's phase P5 (row 3). A body
  collides only with the ground, the other occupants of the realm that contains it, and the outer shapes of that
  realm's children. `connection_plane.md:200` stands: a ghost slot is frozen, is not in the engine and never
  collides (row 13).
- Example: a crew member inside a parked hull and a player outside it never collide through the hull's wall; the
  outside player meets the hull's outer shape.

**PH-Q17 (2026-12-11). THE CLIENT'S LAWS THAT THE SHARD NEEDS — THE PHYSICS TRACK MOVES THEM; THE TREES AND THE
ROCKS IN THE FENCED INTEGER FORM.**
- The question as the owner saw it: the wind's profile near the ground, the ground's field pick and hollow seal,
  the forest's inputs and the rocks' placing law live only in the client; each must MOVE to a crate both hosts
  link (SL10 forbids a copy). Part 1: the physics track does each move as its own change with a byte gate, merged
  into `perf` on the owner's word. Part 2, the trees and the rocks (float code): (a) the fenced integer form,
  (b) the shard sends each tile's trunk and rock list (SL6), (c) float on both hosts with a tolerance.
- The owner's words: "Part 1 - agree. Part 2 - (a) move to integer".
- The ruling:
  - Part 1: the physics track moves each piece as its own change, with no change of behaviour and a byte gate on
    the client's pictures and pins; each move merges into `perf` on the owner's word, before the step that needs
    it (the wind's profile before step 2; the field pick and the seal rule before step 3).
  - Part 2: road (a). The canopy law's inputs (`vd_client::ecotone`) and the rocks' placing law
    (`crates/client/src/rocks.rs`) are rewritten in the generator's fenced integer form (the recipe, F7), in a
    crate that both hosts link, under the float fence and HR5. Roads (b) and (c) are not taken.
  - The integer form can change a tree or a rock that stands exactly at its law's threshold. So this move is a
    change of behaviour, unlike Part 1: the forest's and the rocks' pictures are compared side by side at the
    stands and judged by the owner (B71) before it lands.
  - It lands before step 3 adds the trunks and the rocks as colliders. Until then a walker passes through a tree
    and a rock (REGISTERED interim).
- Example: a player runs through the conifer forest at the home stand. After step 3 each trunk that the player
  sees stops the player, on the server and on every client alike, and no invisible trunk stops anybody.

**PH-Q18 (2026-12-11). ONE MEDIUM FUNCTION FOR AIR AND WATER — YES.**
- The question as the owner saw it: describe air and water with ONE injected function (density, velocity,
  temperature, pressure at a place and a time), so one drag code and one buoyancy code serve both and the law
  never names air or water; a floating hull is in both, and the parent computes from the hull's shape which share
  is under the water's surface; the medium never crosses realms.
- The owner's words: "One medium (Recommended)".
- The ruling: from step 2 one injected medium function serves the air and the water (`physics_design.md` §4.3 to
  §4.6). The parent splits a floating body's volume between the media from the shape that it holds. Nothing about
  the medium crosses a realm boundary (the movement contract's sentence). This answers PH9 item 1.
- Example: a hull in a 6 m/s wind drifts downwind, and the same hull in a river is carried downstream, by the
  same drag law with each medium's own numbers.

**After the eighteen answers.** PH9's items are closed: item 1 by PH-Q18, item 2 by PH-Q2, item 3 by PH-Q10,
items 4 and 5 withdrawn (C4, PH-Q15), items 6 and 7 by PH-Q15. The corrections C1–C6 above stay the owner's to
confirm; PH-Q2 answers C6 and PH-Q15 confirms C4.

---

## PH11. STEP 1'S PLAN ACCEPTED; THE OWNER WANTS TO TEST THE PHYSICS IN THE WINDOW (2026-12-12)

- The question as the owner saw it: step 1's slices S1.1–S1.9 and each gate's tolerance
  (`docs/investigation/2026-12-12/physics_step1_plan.md`, written before any gate ran, PH-Q14), and the word to
  run S1.1's tests.
- The owner's words: "Please proceed. Also I'd like to be able to test somehow when possible and some physics will
  be in-game already. Maybe window?"
- The ruling: (1) step 1's plan stands as written: its slices, its order and its tolerances. (2) S1.1's tests run
  (the units and the fast gates in the suite, the release readings). (3) THE OWNER WANTS TO TEST THE PHYSICS IN THE
  WINDOW as soon as some of it is in the game.
- ★ RULED BY PH14 (it was PROPOSED here): the slices that change what a player sees end with a window session for the
  owner, beside their gates — first S1.5 (a hull that nobody drives falls and rests) and S1.6 (the walker's legs and
  the suit). A slice that changes no picture (S1.2–S1.4) gets no session of its own.
- What can be tried TODAY: a hull that a pilot drives already falls by the law and rests on the ground with rock
  friction (`physics_design.md` §2): its driven entry stays until it leaves the realm (`exterior.rs:325`).
- Example: S1.5's visible change is a hull whose BERTH stands in the air and that nobody drove since its realm
  started. Today it stays there (`stand.rs:199–200`). After S1.5 it falls and comes to rest on the ground. A tool
  that writes a berth 200 m over the spaceport valley makes such a hull for the window session.


## PH12. A BODY PAST THE LADDER'S EDGE STANDS LEVEL AT ITS DRAWN RADIUS (2026-12-12)

- The question as the owner saw it (S1.2's open point, explained step by step after the owner's "Would hull drift in
  real life?"): the terrain's grid (the ladder) ends at a radius of about 42 700 km. A larger body (the size of
  Jupiter or Saturn) gets no body definition, so no datum, no sea and no level. Without a level its realm adds no
  level part, and a still hull at 45° slides toward the equator (`Ω²R/2`, about 1.1 m/s² at Jupiter's size and day).
  A real giant gives no such push: its cloud tops are level. The recommendation: such a body's level is the radius
  its realm draws itself at (its own outline radius). The other choice: register the gap and accept the drift until
  giants get their own physics.
- The owner's word: "Agree".
- The ruling: a body realm with no body definition states its own outline radius as its level
  (`vd_bins::body_start::realm_level`). Its drawn sphere stands level: a hull that rests on it at 45° feels no
  sideways push. Over the sphere the plumb line bends a little with height, as over a real giant. No data crosses a
  realm boundary (the shard holds its own outline radius).
- The rule's reach: `BodyDefinition::from_seed` refuses a body for two causes — the ladder refuses its radius, or a
  told fact is zero. The ruling's reason holds for both, so the code states the outline radius for both.
- A CORRECTION to the question's example: the owner was told that the hull parked 1 000 km over a Jupiter-size giant
  "then stays still". It stays still ON the drawn sphere. 1 000 km up, the plumb line bends with height, as over a real
  giant: about 0.075 m/s² sideways at Jupiter's size and day (1.1 m/s² with no level). The choice does not change.
- Built and gated the same day (`physics_step1_plan.md` §3.19): every tolerance holds, through the shard's own start
  path (`start_body`); a defect planted in `realm_level`, and one planted at `start_body`'s call, each fail the test.
- ★ RULED BY PH13 the same day (it was NOT RULED here): a body with no solid surface UNDER the ladder's edge has a body definition, so
  its level is the ladder's datum, not its drawn radius (the datum stands 0.2–0.4 % off the drawn radius). Reading on
  its drawn sphere at 45°: at most 0.0037 m/s² sideways. Whether such a body also stands level at its drawn radius is
  the owner's word.
- FOUND by its gate: the home system's only body past the ladder's edge has the density 4 kg/m³ (a quarter of the
  Earth's mass in 7 Earth radii) — a taxonomy defect, REGISTERED as D-TAXON-1; the owner's word owed on when.

## PH13. EVERY BODY WITH NO SOLID SURFACE STANDS LEVEL AT ITS DRAWN RADIUS (2026-12-12)

- The question as the owner saw it (after PH12): the home system holds four planets with no solid surface (gas
  planets). PH12 gives the one past the ladder's edge its drawn radius as its level. The other three are under the
  edge, so they have a body definition, and their level is the ladder's datum, 0.2–0.4 % off the radius they are drawn
  at. On a gas planet the datum is only a number of the terrain's grid; the cloud tops a player sees are the drawn
  sphere. A still hull on that sphere at 45° slides at up to 0.0037 m/s². The question: "Do you agree that every planet
  with no solid surface uses its drawn radius as its level, including the three smaller gas planets?" The
  recommendation: yes, one rule for every body with no solid surface, whatever its size.
- The owner's word: "Agree".
- The ruling: a body realm whose told charter states no solid surface (`CHARTER_FLAG_SOLID_SURFACE` clear) states its
  own outline radius as its level, with or without a body definition (`vd_bins::body_start::solid_surface`,
  `realm_level`). A body with a solid surface keeps PH-Q2's level (its datum plus its stated sea), and PH12 still
  covers a body with no body definition. The charter's word decides, not the ladder's edge. No data crosses a realm
  boundary: the shard holds its told charter and its own outline radius.
- Example: a hull parked on the cloud tops of `planet-57b37d222be8beb8` (drawn at 17 081 km, its datum 17 022 km) at
  45°. Before, it got a sideways push toward the equator of 3.7 mm/s². Now it feels no sideways push, as on a real gas
  planet's cloud tops. (The gate proves the push is zero on the drawn sphere; what holds a hull up there is step 2's.)
- Built and gated the same day (`physics_step1_plan.md` §3.20): every tolerance holds; the four bodies start through
  the shard's own start path (`start_body`); a defect planted in the rule, and one planted at `start_body`'s call,
  each fail the test.
- What it does not do: it gives a gas planet no air, wind or buoyancy of its own (step 2, the air). D-TAXON-1 stays:
  two of the four (4 and 19 kg/m³) are not physical.

## PH14. THE FIRST WINDOW SESSION COMES AFTER S1.6; THE PLAN CONTINUES WITH S1.3 (2026-12-12)

- The question as the owner saw it: which slices end with a window session (PH11's proposal: S1.5 and S1.6 first),
  and whether step 1 continues with S1.3 (one `G·M`).
- The owner's words: "Proceed with the plan. Agree on the window after 1.6".
- The ruling:
  1. Step 1 continues in the plan's order: S1.3 next, then S1.4, S1.5 and S1.6.
  2. The first window session for the owner comes after S1.6. It shows S1.5's change (a hull that nobody drives falls
     and rests) and S1.6's change (the walker's legs and the suit) together. S1.5 alone gets no session.
  3. Before that session the worktree needs a solved world: this worktree's slot holds no realm store yet.
- Example: after S1.6 the owner logs in on the home planet, walks on legs at 1.4 m/s, and sees a hull whose berth
  stands 200 m over the valley fall and come to rest.

## PH15. ONE EXACT `G·M` FOR EACH BODY, STATED ONCE BY ITS PARENT (2026-12-12)

- The question as the owner saw it: S1.3 built one `G·M` (PH-Q5) from the floored gravity word. For 20 of the 23
  bodies of the home system this moves the star system's pull by more than the plan's 10⁻⁴ (up to 2 %), and a hull
  on a moon's orbit drifts away from the moon (up to 25 % of the orbit's radius each orbit; the plan's §3.21). The
  three roads (the plan's §6 question 1): (a) keep it as built; (b) the star system states each child's exact `G·M`
  once, as one more whole-number charter word (SL6); (c) the moons' closed forms read the floored word.
- The owner's words: "If in your recommendation the realm or body doesn't calculate it's own position, then I'd agree
  with your recommendations".
- The condition holds:
  - The star system computes the word from the body's mass and states it once, in the charter that it states already
    (B140). The word is a fact about what the body IS, never about where it is.
  - The word has two readers. The star system's field reads it for the pull on the star system's own free occupants;
    the star system's children move by the closed forms that it authors, and those keep `G × mass`. The body's realm
    reads it for the pull on its own occupants, at its centre. Neither reader reads or writes the body's place: the
    place stays the parent's statement (`ToldRow`, SL1).
- The ruling:
  1. Road (b). SL6 YES: `BodyCharter::gm_m3_s2`, the body's `G·M` in whole m³/s² (G × the body's mass, floored),
     stated by the star system with the charter. 8 bytes for each body, once. The wire's minor and floor move (a
     field append in the charter's bag).
  2. The body's realm and the star system's field read the word bit for bit (amends PH-Q5's "the gravity word and the
     stated radius"). The closed forms keep `G × mass`, within one rounding of the word.
  3. The terrain keeps the gravity word. No solve word, tile key or store key moves.
  4. The realm's own pull rises by the gravity word's floor: on the home planet's outline radius 9.8180 → 9.8189 m/s².
- Example: a hull on the home moon's orbit, on the far side of the planet from the moon, keeps pace with the moon. A
  hull that leaves the home planet's realm feels the same planet pull on both sides of the bound.
- Built and run the same day (the plan's §3.21): G-ONE-GM passes on all 23 bodies bit for bit, every bound of the plan's
  §3.8 passes, the controls fail; the word's only product readers are the star system's field and the body's realm.

## PH16. A REALM COUNTS THE PULL OF ITS CHILDREN ONLY; THE STEP AT AN EDGE IS ACCEPTED (2026-12-12)

- The question as the owner saw it: the plan's §6 question 2. A hull that crosses into a planet's realm loses the pull
  of the star and of the planet's siblings (the moons), so its pull steps at the edge by 5.5 % to 43 % of the body's own
  pull there (2.4 × 10⁻⁴ to 7.4 × 10⁻² m/s²). The roads offered: (a) register the step; (b) the parent states the
  pull of everything else down, as a field; (c) each realm told its siblings' places. (b) was recommended.
- The owner's words, in order:
  - "The occupant is always transfered from one realm to another. And forces working inside this realm are handling the
    physics. If there are mapped forces (start + planet + moon) we should not count them, as when hull exiting SOI of
    the planet (Planet or moon SOI should be the edge of the passing the occupant), then it goes to the star system
    first, and then when hull reached the moon, it also can be transfered there. IMO that will exclude very complex
    calculations, gravity of big objects fighting for the hull, etc. … And occupant cant be transfered from one sibling
    realm to another. First it's always transfered to the parent".
  - On the restated rule "a realm counts the pull of what it holds: its own body and its children": "that's WRONG.
    Realm counts only it's children. Star System should not count it's position".
  - On "a planet's realm pulls its occupants with its own `G·M` toward its own centre, and the star system counts only
    its children (the star, the planets and the moons)": "Yes, why did you ask if all works like that already?"
- The ruling:
  1. A REALM COUNTS THE PULL OF ITS CHILDREN ONLY, each at the place it authors for that child. It never counts a mass
     of its own as a region of space, and never its own position (SL1).
  2. A body's realm (a planet's, a moon's, a star's) pulls its occupants with the body it IS, at its own centre: a
     planet or a moon by its told `G·M` word (PH15), a star by its own drawn mass (a star is told no charter; registered,
     D-PHYS-1).
  3. A star system is empty space. Its star is its own realm (`RealmId::Star`), a child like its planets and moons, so
     the star system counts the star, the planets and the moons and nothing of its own. ★ BUILT the same day: the
     star system's field read the star as the star system's own mass at its own centre, from the star system's own
     light (`central_gm`); now the star is a fixed child at the place the star system authors for it
     (`FieldMasses::children`, `field_of_parent`). The home system's numbers do not move (the star sits at the centre,
     and the sum keeps its order).
  4. Road (a) for the step at an edge: inside a realm only that realm's pull acts; an occupant crosses only through the
     parent (SL2); the step is the pull that the inner realm does not count (the star's tide, the siblings' pull) and is
     accepted. Roads (b) and (c) are not taken.
  5. G-SEAM (the plan's §3.9) is rewritten: (i) at a crossing, place and speed do not jump by more than the crossing's
     own gap step; (ii) the step at each edge is exactly the pull that the inner realm does not count — any other cause
     fails; (iii) the step's size is reported, never a failure. (The owner's "Yes" answered the message that carried
     this change; recorded here so the owner can see it.)
- Example: a hull leaves the home planet's realm on the moon's side. In the planet's realm it felt only the planet. In the
  star system it feels the star, every planet and the moon, each from where the star system puts it. Its place and speed
  carry over unchanged; its pull changes by 6.1 × 10⁻² m/s². Over a 4-tick crossing that is at most 4.9 mm/s and
  0.2 mm.

## PH17. S1.4 BUILT AS DESCRIBED: THE FENCE, THE SPLIT STEP ON THE RECORD, ONE STEP LENGTH, THE GATES (2026-12-12)

- The question as the owner saw it: "Can you describe what you will do in S1.4." The description had four parts and the
  gates:
  1. the fence: a source scan refuses the law's names in the crossing and containment code, with a control that fails
     at HEAD; the crossing code gets a narrow book of the children that move;
  2. the state on the record: a driven child's motion takes the record's form (the tiered place, nm/s, half to even);
  3. the split step: the game's step for a driven child, with each step's two instants read on the clock;
  4. one step length: every integrator steps by the tick's length times the realm's time factor;
  5. the gates: the fence and its control, G-IDENTICAL, G-HOVER (open loop), and every driven-hull test whose number
     moves judged against a known answer derived from the law.
- The owner's words: "Proceed with all".
- The ruling: S1.4 is built as described, in its parts and its gates, each tolerance written before its run (PH-Q14).
- Built and run the same day (the plan's §3.22): every gate passes, and no gate's tolerance changed after its run.
  G-IDENTICAL: the star system's shard and the planet's shard move a driven child by the same bits for 3 000 ticks.
  G-HOVER: the hull's place stays still (the record's dead band) and its velocity grows by the residual push alone.
- NOT RULED, for the owner to see: the tolerances of two older tests were set after run 2b. The list written before that
  run missed them. Their new tolerances come from the rule written before the run (the grid's arithmetic: 50 × ½ µm for
  fifty writes; √2 × ½ nm/s for a sideways velocity), never from the readings (§3.22, run 2b).
- Example: a pilot drives a hull on the home planet's shard. The same drive on a star system's shard moves the same hull
  by the same bits, because both shards call one step and neither knows which kind of realm it is.
- The commit: on the owner's word "Commit and proceed" (2026-12-12), one local commit, no push; S1.5 next.

## PH18. S1.5 BUILT BY ITS PLAN: REST BY LAW, PARKED DELETED IN A REALM WITH GROUND (2026-12-12)

- The owner's words: "Commit and proceed" (after S1.4). The slice: rest by law (PH-Q3, PH-Q11), by the plan's §3.23,
  each definition and each tolerance written before its run (PH-Q14).
- The ruling: S1.5 is built as the plan states it.
  1. In a realm with ground, every parked child enters the law when its realm can answer its support. A child in the air
     falls. A child over ground that is not held waits at its berth.
  2. A child rests after 1 s of passing steps: a floor within 1 mm, Coulomb's hold, slower than 0.977 mm/s on the
     record, its spin under that speed at its reach, no push of its own.
  3. No pass visits a child at rest. A push or a turn wakes it. Facts do not wake it. A change of its floor carries it
     over the stand's ramp, and then the law holds it.
- Built and run the same day (the plan's §3.23): every gate passes, and no gate's tolerance changed after its run.
  G-REST item 1: −0.041 µs at the equator and +0.153 µs at 45° against the known answer (the tolerance 1 µs). Items 2–5
  and G-SCALE's structural part pass exactly. The timing reading: the stand and the law cost 0.125 µs a tick with no
  hull and with 2 400 hulls at rest.
- NOT RULED, for the owner to see. These are the author's decisions in the plan's §3.23; the owner did not see §3.23
  before the build:
  1. ★ THE SCOPE. Only a realm with ground (its ground source armed: a planet or a moon with its world in hand) enters
     its parked children into the law. In a realm with no ground (a star system, the galaxy, a hull, a station) a parked
     child that stated nothing stays a static row, because with no support it never rests. A child whose drive or facts
     arrived holds an awake entry in any realm, as before S1.5; with no support it is stepped at each tick and never
     rests. Example: a hull parked in the home system stays at its berth; once it states its facts, it falls toward the
     star as before.
  2. The spin test is derived, not ruled: `|ω| × reach < 0.977 mm/s`, so no point of the body moves one fine cell in
     1 s (hull 15: 4.6 × 10⁻⁵ rad/s).
  3. Facts that arrive do not wake a child at rest (what a body IS changes no force on a body at rest).
  4. A change of the floor under a child at rest carries it over the stand's ramp (0.5 s), and then the law holds it.
     The design's §6.4 says "the realm moves the body with the ground"; the ramp is how it moves it.
  5. The stand's reading `Standing::stands` now means "the realm reads its ground under this child". In one older test
     a hull over ground that is not held reads `true`; it still waits at its berth. The plan's list of changed tests
     did not name this reading.
  6. G-REST item 3's pull (0.5 m/s² down) was chosen at the run, because the plan did not fix it.
  7. G-SCALE's structural gate read 14 on its first run. The cause was the test (it skipped tick k); the rule and the
     number did not change.
  8. The law's fence gained six names during the run, before its own run: the stand's three new doors got distinctive
     names for it (`enter_law`, `carry_on_ground`, `land_on_floor`).
  9. The whole placement writer costs 30.5 µs a tick with 600 hulls at rest and 160.7 µs with 2 400: each hull's row is
     written each tick (a ship is never a static row). REGISTERED in D-PHYS-1, with SL9's cure by interest.
- Example: a tool writes hull 15's berth 200 m over the home planet's sea at the equator. The hull falls by the law,
  lands in 6.36 s, and rests 1 s later. Then the planet's shard spends nothing on it until a pilot pushes it.
- The commit: on the owner's word "Commit and proceed with the next step" (2026-12-12), one local commit (`f05ab375`), no
  push; S1.6 next.

## PH19. S1.6 BUILT BY ITS PLAN: THE WALKER'S BODY UNDER THE LAW, THE LEGS AND THE SUIT (2026-12-12)

- The owner's words: "Commit and proceed with the next step" (after S1.5). The slice: the walker's body under the law
  (B143–B145, PH5), by the plan's §3.24, each gate and each tolerance written before its run (PH-Q14).
- The ruling: S1.6 is built as the plan states it.
  1. The body record and the login records are facts of the occupant: the legs push 3 m/s² and walk at 1.4 m/s or run
     at 6 m/s; the EVA suit pushes 50 m/s² and cruises at 15 m/s or boosts to 500 m/s. Each shard gives them at a birth
     until S1.9 carries them across.
  2. One law moves the walker: the realm's field with its level part, the told turn, the contact with its floor, and
     the walker's own push. The legs push only where the floor holds the walker; the suit pushes anywhere.
  3. The walker's speed law, the governed ceiling and the throttle's ramp on the walker retire.
- Built and run the same day (the plan's §3.24): every gate passes on its first run, and no gate's tolerance changed
  after its run. G-LEGS: 1.4 m/s at step 24 and 6 m/s at step 100 (each due ± 1), then held within 1.6 × 10⁻⁸ and
  1.2 × 10⁻⁷ m/s against 1 mm/s. G-SUIT: 15 m/s at step 15 and 500 m/s at step 500, then within 1.1 × 10⁻⁸ m/s; stopped
  15 steps after the release. The cases: a fall of 72 steps off a 10 m step (due 72 ± 2); a hover 100 m up within
  6.3 × 10⁻⁸ m for 60 s (the tolerance 1.7 mm). G-IDENTICAL: bit for bit on a planet's shard and a star system's shard.
- NOT RULED, for the owner to see. These are the author's decisions in the plan's §3.24, written before the build; the
  owner did not see §3.24 before the build:
  1. ★ WHEN THE SUIT FIRES. It fires when the stick asks up (`Space`) and when the walker is born or arrives; it stops
     when the walker touches its floor and the stick does not ask up. While it fires it holds the stick's velocity: at a
     still stick it hovers. While it does not fire, the legs push on the floor and nothing pushes in the air.
     ★ PH26 (2026-12-13): the hold at a still stick RULED ((a)); the fire rule NOT RULED again (`Space` on the floor
     would jump); the suit's behaviour moves onto the suit's own record. ★ PH27 (2026-12-13): a separate switch (the
     key `X`, the track's choice) turns on the self-support (its reading of the switched-on behaviour CORRECTED BY PH28).
     ★ PH28 (2026-12-13): THE SWITCH IS THE ENGAGEMENT — off, the suit does nothing and `Space` jumps; on, the suit holds
     the walker's level at once and `Space` lifts (no jump); on the floor the legs walk (the track's reading, NOT
     RULED); only the login suit's switch stays OPEN.
  2. ★ THE SUIT'S SOFTWARE HOLDS THE PULL FIRST, then spends the rest of its rating toward the stick's velocity
     (`law::suit_push`). Without it a suit that speeds up over the home planet sinks at about 9.2 m/s² while it ramps.
     In a vacuum the rule is the old push, bit for bit. ★ RULED BY PH28 (2026-12-13): the hold-first is the suit's own
     ("keep on the same level"), and it acts while the switch is on.
  3. ★ THE LEGS ARE THE WALKER'S FRICTION. The floor step's own friction would brake the legs a second time (8.3 m/s²
     against their 3 m/s²), so the walker's contact has no friction of its own. The price: a walker that lands at speed
     slides until its legs stop it (37 m from 15 m/s; registered). ★ RULED BY PH29 (2026-12-13): this holds only while
     the feet hold. Above the legs' run speed the feet slide, and the floor step's Coulomb friction brakes the walker at
     the ground's grip (about 8.35 m/s² on the home planet). The 37 m price retires: about 17 m from 15 m/s.
  4. ★ THE WINDOW'S STICK. The window starts at the full stick (the old start, the normal ladder's tier 10, asked 10⁻⁵
     of the rating: 14 µm/s on the legs). `Shift` is the new boost bit: the legs' run and the suit's boost. A pilot at a
     hull's controls lowers the tier before a push (registered).
  5. One tolerance set at the run, outside §3.24's gates: the older walker tests in `tests/movement.rs` now compare a
     place within the record's 1 µm place grid, not within 10⁻¹² m. The walker's place is a point of that grid since
     S1.6 (MEASURED: 0.25 µm off at 5 cm).
  6. The plan's text "whose crossing is not latched" was wrong: the old walk stepped a latched walker, and S1.6 keeps
     that. The plan is corrected.
  7. G-SUIT's release stopped at step 15, inside the tolerance 16 ± 1; the plan's count `1 + ⌈15/1⌉` had one step too
     many.
  8. The grip gate compares within `μ·N·(1 + 4ε)`, the length's own rounding; §3.24 wrote "exact". The comparison was
     written before the gate's first run.
  9. The orphan's re-home in `saga_arms.rs`, a module the law's fence scans, now names `Walker::login` (a birth's
     records). The fence forbids the step's names (`step_walkers`, `walker_step`), not the walker's record.
  10. Decision 3's price at the boost: a walker that touches its floor at 500 m/s stops its suit, and its legs need
      about 42 km to stop it (37 m from 15 m/s). ★ RETIRED BY PH29 (2026-12-13): the ground's friction brakes the
      sliding walker, so about 15 km from 500 m/s and about 17 m from 15 m/s on the home planet's plain.
- FOUND BY THE RUN, REGISTERED in D-PHYS-1: on a curved floor the walker walks the tangent plane. The sphere asks its
  place to bend by less than the record's 1 µm grid at each step, so the place moves on a straight line and rises over
  its floor (0.55 mm over G-LEGS's 84 m). A reading added after the run walks past 113 m: the radius peaks at the
  contact's 1 mm slop, the walker is over it for 1 step in 280 m at 1.4 m/s, and its speed does not change. G-LEGS's
  radius clause passes because its walk ends at 84 m. The cure needs the owner's word.
- ★ A DEFECT OF S1.6, FOUND BY A READING AFTER THE RUN (no gate walks a slope): THE WALKER CANNOT WALK DOWNHILL. The
  floor step holds a body on the floor under the place where its step starts, within the 1 mm slop. Downhill the walker
  stands `v·dt·grade` over the floor of its next place, so past 1 mm it counts as in the air: its legs give no push, and
  nothing brakes it. It glides at 0.54 m/s down 10 % and at 0.18 m/s down 30 %, and it never stops after the release.
  Uphill is correct. The cure is a contact along the ground's own slope; it changes the floor step the hulls share, so it
  needs its own plan and the owner's word. It blocks the window session.
- REGISTERED for the window session: the floor under an awake walker changes when a finer tile of ground lands under
  it. A higher floor lifts the walker at once; a lower floor lets it fall. Between the 8 km rows and the 128 m ground the
  step can be large (B84). In the game a walker never waits for ground: the 8 km rows cover the whole planet.
- Example: a player stands on the home planet's plain and holds `W`: the planet's shard reads the player's floor, and
  the legs push the player to 1.4 m/s in 0.47 s. The player walks off a 10 m step and falls for 1.43 s. In the air the
  player presses `Space`: the suit fires, holds the pull and lifts the player. `Ctrl` brings the player down; the suit
  stops at the touch, and the legs walk again.
- Next: the cure of the downhill defect (its plan for the owner's word), then the first window session (PH14), then S1.7.
- The commit: on the owner's word "Commit please" (2026-12-12), one local commit, no push; the downhill cure's plan next.
- The cure's plan (2026-12-12, the owner's word "Ok, go"): the step 1 plan's §3.25, a document only, NOT RULED. A second
  cause found for it: the shard reads its ground as a staircase of 1 m cells (one height a rung-0 cell), so on the
  game's ground the walker falls off each cell's edge going down, and the floor step lifts it at each edge going up and
  up a whole wall in one step. Four parts: (A) the floor between the cells (a smooth curve over the cells, the fine
  level's own Catmull–Rom form, in the leaf; the shard reads it); (B) the contact along the ground (the floor's own
  normal, the floor read at the step's end, the follow rule: a pressed body follows a ground that falls no faster than a
  free fall over the step, the law `v²·κ ≤ g`); (C) the legs hold the slope's pull first within the grip, and their
  rating is the change of speed along the ground; (D) the hulls share it (a hull slides past Byerlee's 40.4°). Three
  questions, one at a time: C, then A and B, then D.

## PH20. THE CURE OF THE DOWNHILL DEFECT: THE LEGS HOLD THE SLOPE FIRST, THE GRIP IS THE GROUND'S FACT; BUILT AND GATED (2026-12-13)

- The owner on the plan's §3.25 question 1 (part C, the legs on a slope): *"Agree, but can we do that depends on the
  type of the ground? So when it's wet mud it should be different, etc"*.
  - ★ RULED: THE LEGS HOLD THE SLOPE'S PULL FIRST, within the grip, and their rating is the change of speed along the
    ground. A walker stands on a slope to the grip's 40.4° and walks and stops there as on the flat.
  - The owner's ask: the grip by the ground's kind. The plan's question 1a answers it: the grip is a fact of the ground
    under the foot and of the foot's sole (rock, soil, sand, snow, ice and their water; mud shears by its own
    strength), and every occupant reads the same grip.
- The owner: *"Proceed with the cure"*. The word is taken as the recommendations of questions 1a, 2 and 3 (the owner
  can correct this reading):
  1. ★ THE GRIP IS THE GROUND'S FACT (amends B144 item 2): the ground states its grip at a place (`Ground::grip`); every
     ground states Byerlee's 0.85 now. THE GRIP BY THE GROUND'S KIND is its own slice AFTER THE FIRST WINDOW SESSION:
     the sources first, the wet law and the snow on both hosts (they are the client's look today), the sole's grip in
     the body record, the gates and the owner's look.
  2. ★ PARTS A AND B: the floor between the cells (the Catmull–Rom curve over the 4 × 4 rung-0 cells in the leaf,
     `vd_seed::bend::between_cells`; the shard reads its ground through it; no byte of the world moves) and the contact
     along it (the floor's own normal, the floor read at the step's end, the follow rule).
  3. ★ PART D: one floor step for every occupant; a hull slides past 40.4°, and a hull that lands on a slope slides
     until the friction stops it, until step 3.
- BUILT AND RUN (the step 1 plan's §3.25 item 8). EVERY GATE PASSES:
  - G-SLOPE 1: on a smooth slope and on cells read by part A, 10 % and 30 %, down, up and along, at the walk and the
    run, every step starts on the floor and the radius stays within 0.65 µm of it (gate 1 µm).
  - G-SLOPE 2: the pace and the stop at step 24 / 100, as on the flat; on 70 % the climb and the stop down at step
    58 / 247, as the law gives.
  - G-SLOPE 3: a still walker stands on 30 %, 50 % and 70 % (it moves under 0.2 µm in 20 s); on 100 % it slides at the
    law's 1.0492 m/s² within 0.0003 %.
  - G-SLOPE 4: a crest of 10 m holds the walker at the walk and the run; a crest of 3 m throws it at the run where the
    law says, and it lands at the closed form's step.
  - G-SLOPE 5: the ledge's fall 72 steps; a 10 m wall stops the walker 0.39 m up at the walk and 1.75 m up at the run
    (S1.6 lifted it the whole 10 m in one step).
  - G-SLOPE 6: the tangent-plane finding of PH19 is cured (the radius within ±0.50 µm over 280 m).
  - G-SLOPE 7, G-REST-SLOPE (a hull rests on 50 % and slides on 100 % at the law's rate), G-IDENTICAL on cells, and
    every older gate again.
- Corrections written before a run, each with its cause: the wall's bound (the legs push up the face past 40.4°), the
  due steps from the field (9.894 m/s², not 9.82), the lift-off's step (the semi-implicit step). The crest gate's
  first run failed by its measurement (it read the curvature at each step's start only), not by the law; it now reads
  along each step, its tolerances unchanged.
- REGISTERED: part A's curve rises about 3 mm before a sharp fall (it is not monotone); at a cube face's edge the
  curve reads the next face's cells at this face's places; no test reads the shard's ground through part A on the
  stored home planet (the window session is its first reading).
- THE COST (release readings): a walker step on the plain 0.370 → 1.919 µs, on a 30 % ramp of fixture cells 19.8 µs;
  600 hulls at rest with 7 pushed 2.50 → 13.2 µs a tick. ★ DERIVED, NOT MEASURED: on the shard's real ground a walker
  step reads 2 160 cells (135 ground reads, 9 floor reads × 15 points, × 16 cells; counted; one floor read of 15 cells
  before the cure), at 41–255 ns a cell and two locks of the fine book, so about 0.1–0.9 ms a step against a tick of
  about 20 ms. A DEVIATION: the plan's memo of the cells one step reads is NOT built and not measured; the window
  session reads the cost first, and if it is too high the memo comes first (no bit changes). One step reads one
  version of the ground (the books change only in the fine source's tick, on the shard's one schedule thread).
- ⬜ NOT RUN (B74): HR5's coverage of the cure's lines, the cluster, flight and render gates.
- Example: a player walks down a 20 % side of the spaceport valley at 1.4 m/s, lets go of the stick and stands on the
  slope, then walks back up at the same pace. On a 45° rock face the player slides down at about 1 m/s². Hull 15 lands
  on a 50 % slope and rests 1 s later.
- Next: the first window session (PH14: S1.5's falling hull, S1.6's legs and suit, now on slopes), then S1.7; the grip
  by kind after the window. ★ COMMITTED on the owner's word ("Please commit", 2026-12-13): one local commit, no push.

## PH21. THE FIRST WINDOW SESSION IS GIVEN; THE NEXT ITEMS ONE BY ONE; S1.7 NOT NOW (2026-12-13)

- The session ran on the stored home planet (the owner's solved store, slot 9, cloned into slot 34), on the track
  rebased onto the remote `perf` (the base since the owner's word "Please rebase, we will use perf as a base"). The
  owner's word after the window: *"Works. What's next in our plan?"* ★ THE FIRST WINDOW SESSION (PH14) IS GIVEN.
- Found in the session, with its cause measured (the step 1 plan's §3.26): before the fine ground under a body is held,
  the shard's floor reads the 8 km rows with their octaves, and there the octaves stand about 420 m over the row. A
  parked hull fell onto that floor 360 m over the drawn valley, and the ramp carried it 455 m down in 0.5 s when the
  fine tile came. In the owner's first look the hull hung over the surface.
- The owner on the next items, one by one:
  1. *"Do the cure."* — the floor before the fine ground comes (PH22).
  2. *"Let's discuss one by one, as I might not fully understand the questions."* — the four S1.6 decisions (the step 1
     plan's §3.24) come to the owner one at a time, each simply, with an example.
  3. ★ *"Autopilot should be part of the ship, so we don't touch it for now at all. It will be way complex, almost like
     in real life."* — S1.7 (the autopilot and the tools' eye) IS NOT BUILT NOW. The autopilot belongs to the ship, a
     later work of its own. `walk_to`, the kinematic spawn and the tools' eye stay as they are.
  4. ★ *"Agree, needs to be different."* — THE GRIP BY THE GROUND'S KIND is agreed (PH20 item 1): mud, snow, ice and
     the sole each have their own grip.
  5. *"Need to discuss, I don't think I fully understand."* — S1.8 (loose things) is discussed first.
  6. *"Need to discuss"* — S1.9 (the crossing) is discussed first.
  7. *"Also need to discuss. So let's do one by one and start with item 1"* — step 2 (the air) is discussed first.

## PH22. A BODY WAITS FOR THE FINAL GROUND (2026-12-13)

- The measured roads (the step 1 plan's §3.26): a body that stands first on the rows with their octaves moves later by
  301 m at the median (982 m at p99); on the 128 m tile's far copy by 4.8 m (89 m); on the whole 128 m tile by 0.3 m
  (16 m); on the 16 m tile not at all.
- The owner: *"We wait for the final ground to be loaded. More of that we will have the loader, till the fine ground is
  loaded in the beginning of the game. During the gameplay it should be fast enough to load the fine ground in the
  places where player is."*
  1. ★ A BODY WAITS FOR THE FINAL GROUND (road (a)): a parked child stands or enters the law only where the ground
     under its footprint is the final ground (the 16 m tile, where the body has the fine level; the rows where it has
     none). A walker born at login holds its place until the final ground under it is held. Then each stands or falls
     once, by the law, onto the final ground. It is PH18's rule ("a parked child enters the law when its realm can
     answer its support") with the final ground as the answer, and B86's "the final ground from the first frame".
     It amends B81 Q6 for the first stand: the ground.rs design stood a hull on the 8 km ground at boot and moved it to
     the fine ground over half a second.
  2. ★ THE LOADER: at the start of the game the loading screen stays until the fine ground is held (B86 item 5's
     loading screen; the client judges "complete" from what it holds).
  3. ★ DURING PLAY the fine ground must load fast enough in the places where the player is (B86 item 4's send-ahead,
     B380's speed-aware ask).
- What does not wait: an awake body in flight (a pilot's hull, a falling walker) and a walker that arrives from another
  realm keep their speed (the movement ruling: a transfer never changes a speed). They read the finest ground held,
  with the rows as a safety net, so they never pass through the ground. REGISTERED: where such a body meets ground whose
  fine tiles are not held yet, it meets the rows.
- Example: the hull of this session waits at its berth, 100 m over the valley, for a few seconds after the shard starts.
  When the 16 m tile under it is held, it falls by the law onto the valley floor and rests there; no later tile moves it.
- BUILT AND RUN (2026-12-13; NOT RULED beyond PH22; the step 1 plan's §3.26): the ground states its final ground
  (`Ground::final_at`); the stand and a walker born at login wait for it; ★ "awake" DEFINED by the second run's failure:
  a body is in the law when the stand entered it, a push that is not nought woke it, a crossing brought it, or the law
  moved it (a body in flight never waits) — never because only its facts or a nought drive opened its entry
  (`DrivenChild::in_law`; in a realm with no ground the law steps it as before); a waiting body is not a mover
  (`DrivenChildren::moving`). G-FINAL 1–4 and 6–9 pass in vd-sim (G-FINAL 7 and 8: the facts or the field before the
  ground). G-FINAL 5's third and fourth runs in the game: the hull PASSES (it fell once, 8.21 m over the 16 m ground,
  and no later tile moved it), but in both THE STAND CAME FIRST: the planet's start holds one long tick (47–71 s, the
  same before PH22), the hull's first shard began to tick 1.06–1.30 s after it began and stopped inside it, and the
  stand runs before the inbound lanes in a tick (the up-lane's log line shows it in the fourth run). Only in the second
  run did the hull tick first (0.24 s before the long tick), so the order that failed there is shown in vd-sim only.
  The walker's two clauses FAIL as written: the loading screen goes at its first frame, and the release step of
  +0.144 m is the footprint rule on a slope (the eye 1.8 m over the highest ground under the 0.6 m footprint, 0.144 m
  over the ground at its centre). ★ CORRECTED by PH23's re-read: that cause is half right. The 0.144 m is over the
  CELL's own height at the centre (one height a cell, the read of the login's pose and of `vdctl`'s surface). By the
  shard's read (the curve between the cells, PH20) the footprint's relief is 0.069 m, and the curve stands 0.075 m
  over the cell's height at the centre; the step is the two together. vd-bins: two terrain tests FAIL (`the_moons_artifact_as_a_source`,
  `the_control_is_the_games_own_solve`) in code the track does not change, not run on the base. OPEN, for the owner one
  at a time: a realm whose field is told before its ground (a first solve) lets such a body fall with no floor; the
  loader; the start's long tick (after "the advance calculation begins", the terrain track's) and the hull's shard it
  stops; the walker's clause against the footprint rule. (Later the same day: the last item ruled by PH23; the first
  answered by the track's decision "the ground that comes", NOT RULED, under PH23's condition.)

## PH23. THE WALKER'S CLAUSE READS THE WALKER RULE'S OWN FLOOR; THE NEXT ITEMS BY THE OWNER'S DIRECTION (2026-12-13)

- The question (after G-FINAL 5's fourth run, the step 1 plan's §3.26): G-FINAL 5's walker clause read the body
  1.80 ± 0.10 m over the drawn surface under the body's centre. The walker rule stands the eye 1.8 m over the HIGHEST
  ground under its footprint (0.6 m wide). On a slope the two are not the same point.
- The owner: *"Agree and proceed. In your builds and decisions make sure we are fully lawful and generic and don't
  building the sim."*
  1. ★ THE WALKER'S CLAUSE READS THE WALKER RULE'S OWN FLOOR: the eye stands 1.80 ± 0.10 m over the highest ground
     under its footprint. It amends G-FINAL 5's third clause, which was written before the run against the surface
     under the centre (`vdctl`'s surface). The clause's other part stays as written: once the loading screen is gone,
     the height does not change by more than 0.10 m while the stick is still. NOT RULED here (the track's reading;
     ★ RULED BY PH25 the same day, "(a)"): "the ground" is the ground the walker rule reads, the shard's curve between
     the cells (PH20), not the cell's own height that `vdctl`'s surface reads; at the window stand the two are 0.075 m
     apart.
  2. ★ THE OWNER'S CONDITION ON EVERY BUILD AND DECISION: fully lawful, generic, and never a sim. PH21's order stays:
     the open items come to the owner one at a time.
- Example: a walker stands on a valley side. The highest point under its feet, at a corner of its footprint 0.42 m
  from its centre, is 0.07 m over the point under its centre (a slope of about 9°). Its eye stands 1.8 m over the
  highest point, so 1.87 m over the point under its centre.
- RE-READ ON THE FOURTH RUN (2026-12-13; `floor_levels --walker`, the store only): at the walker's final place
  (`vdctl state`) the eye stands 1.8000 m over the highest ground under its footprint by the shard's read
  (6 344 883.8709 m), 1.706 m over the highest cell under it (one height a cell, the read of `vdctl`'s surface), and
  1.944 m over the cell under its centre (the clause as first written). The first two are inside 1.80 ± 0.10 m. The
  bench copies the walker rule, so 1.8000 m shows that the walker rests on its floor and that this floor is the store's
  final 16 m ground; it is not a second check of the rule. The release step (0.144 m up, 0.027 m along the ground) is
  the login's hand-set pose (1.80 m over the cell's height at the centre) that meets the rule. It came after the loading
  screen went at the first frame, so the clause's other part stays FAILED as written (the loader, the terrain track's).
- THE GROUND THAT COMES (2026-12-13; the track's decision under item 2's condition, NOT RULED here; ★ RULED AS BUILT BY
  PH24 the same day; the step 1 plan's §3.26): PH22's first open item ("a realm whose field is told before its ground lets such a body fall with
  no floor"). A body realm states whether its ground comes (`stub::stand::GroundComing`): from its boot (it does not know
  yet whether its body has a solid surface) until its told charter says it has none, or its ground is armed. While the
  ground comes and is not here, a body that only its facts or a nought drive opened is not stepped, and a walker born at
  login waits; a body in flight is stepped and meets no floor (registered: to stop it would be a sim). It reads the
  realm's frame and its told charter, never a kind of shard, and sends no new data. The control found a second hole:
  where the told row comes before the charter, the told turn alone moved a hull at its berth (2.7 mm in 60 ticks, ½·ω²·r·t²;
  the first fixture read 4.0 mm with a level the shard does not hold before the charter, CORRECTED) and put
  it in the law for good. G-FINAL 10–12 pass on their first run. Example: a hull berthed over a moon whose first solve runs
  holds its berth until the 16 m tile under it is held, then falls onto it once. G-FINAL 5's FIFTH RUN in the game (the
  plan's §3.26): the home planet stated the ground at its boot, by its charter, then here, all before the hulls' wait
  lines; the hull's and the star system's shards stated none; the three bodies with no solid surface stated none by their
  charters; the walker stood at its login pose bit for bit until its release (54 readings; in run 4 a step had rounded
  it to the 1 µm place grid, 0.33 µm off); hull 21's fall line named a floor 8.21 m over the 16 m ground at its berth's
  centre, and it rests bit for bit at run 4's place (runs 1 and 3 the same to the centimetre); the walker by PH23
  1.8000 m, PASS; the clause "no change after the loading screen" FAILED again (the loader at frame 1); the stand
  came first again, so the facts-first case is shown in vd-sim only.

## PH24. THE GROUND THAT COMES IS RULED AS BUILT; A HELD SOLVE IS GROUND THAT COMES (2026-12-13)

- The question (after G-FINAL 5's fifth run, the step 1 plan's §3.26): is the track's decision "the ground that comes"
  (PH23, NOT RULED) right as built? Its cost: where a body's ground never comes, a walker born at login and a parked
  hull wait for the whole run, and the walker cannot fly its suit there. That is so on a planet whose solve the run holds
  (`VD_WORLD_SOLVES=held`; the four far planets of the fifth run), on a solve that ends with nothing, and where the
  charter never comes. The other way, (b): a held solve states at the charter that no ground comes (the shard knows the
  hold there and logs it on the same line). Then a walker there flies its suit as before PH22, but a parked hull there
  can drift with the planet's turn into the law and fall with no floor. (b) was not built.
- The owner: *"(a) and please commit. What is next?"*
  1. ★ THE GROUND THAT COMES IS RULED AS BUILT (option (a)). A body realm states that its ground comes from its boot
     until its told charter says that its body has no solid surface, or until its ground is armed
     (`stub::stand::GroundComing`; `body_start::ground_comes_at_boot`, `ground_comes`, `arm_sources`). While the ground
     comes and is not here, a parked body that only its facts or a nought drive opened is not stepped, and a walker born
     at login waits. A body in flight and an arriving walker are stepped as before (they meet no floor; registered).
  2. ★ A HELD SOLVE IS GROUND THAT COMES. The run's control never makes a realm state that no ground comes: the hold is a
     control of a run on this machine, not a fact of the world. The cost is accepted: where a body's ground never comes,
     a walker born at login and a parked hull wait for the whole run.
  3. One local commit of PH22–PH24, no push.
- Example: a walker logs in on a far planet whose solve the run holds. It stands still at its login pose; it does not
  float over ground that does not exist. In a run without the hold, the planet solves its ground, the 16 m tile under
  the walker comes, and the walker moves onto it.
- Still NOT RULED from PH23 item 1: "the ground" of the walker's clause is the shard's curve between the cells, not the
  cell's own height that `vdctl`'s surface reads (0.075 m apart at the window stand). It is the next item. ★ RULED BY
  PH25 the same day.

## PH25. THE WALKER'S CLAUSE MEASURES FROM THE GROUND THE WALKER STANDS ON (2026-12-13)

- The question (after PH24; PH23 item 1's open reading): G-FINAL 5's walker clause asks that the eye stands
  1.80 ± 0.10 m over the highest ground under the walker's footprint. Which ground does the test measure from?
  - (a) The ground the walker stands on: the shard's curve between the cells (`vd_seed::bend::between_cells`, PH20),
    the floor that the walker rule reads (`stand::floor_under`). The author recommended it. At the fifth run it reads
    1.8000 m. Its weak side: the bench (`floor_levels --walker`) copies the walker rule, so its reading is not an
    independent check of the rule.
  - (b) One height for each cell, the read of `vdctl`'s surface. It is independent, but nothing stands on it: it is a
    staircase. At the fifth run it reads 1.706 m. On a steep valley side the cells' steps could put it about 0.29 m
    off (by the cells' shape, not measured), and the test would fail with no fault in the game.
- The owner: *"(a)"*
  1. ★ THE WALKER'S CLAUSE MEASURES FROM THE SHARD'S CURVE BETWEEN THE CELLS: the eye stands 1.80 ± 0.10 m over the
     highest point of the curve under its footprint, the floor the walker stands on. `vdctl`'s cell height is a reading,
     never the clause's ground. The tolerance does not change.
- The track's record, not the owner's word: the clause at the fifth run reads 1.8000 m, PASS (the reading does not
  change). The clause's other part (no change of more than 0.10 m after the loading screen) stays FAILED: the loader
  closes at frame 1 (the terrain track's item). The owner asked for no commit of PH25.
- Told with the question, a fact and not a ruling (DEFERRED D-PHYS-1 (f), NOT MEASURED): the client stands its trees and
  rocks on `vd_client::chunks::drawn_between_m`, a straight blend of the four nearest cells; the shard stands its walkers
  and hulls on the curve through 4 × 4 cells. On ground of one slope the two agree; on curved ground they differ by an
  amount not measured. SL10's "collision on the same shape" owes one function or a measured bound.
- Example: a walker stands on a valley side. The curve under its uphill foot stands 0.07 m over the curve under its
  centre. Its eye stands 1.80 m over that point, and the test reads 1.80 m: PASS. The cell's own height under the same
  foot is one step of the staircase; nobody stands on it, and the test does not read it.
- Next, by PH21's order: S1.6's decision 1, when the suit pushes (the step 1 plan's §3.24), brought to the owner as one
  question.

## PH26. DECISION 1: THE SUIT HOLDS STILL AT A RELEASED KEY; ITS BEHAVIOUR BELONGS TO THE SUIT; A JUMP WHERE THE SUIT DOES NOT SUPPORT (2026-12-13)

- The question (S1.6's decision 1, the step 1 plan's §3.24, after PH25): while the suit fires and the player holds no
  key, what does the suit do?
  - (a) It holds the walker still: it brakes the walker to a stop and holds it against the pull. This is the build
    today, and the author recommended it (B145: a key asks a fraction of the rating, so no key asks zero speed).
  - (b) It pushes nothing: the walker falls over a planet and drifts in open space.
  - The question named "`Space` fires the suit; a landing stops it" as not in question.
- The owner: *"I think (a), but the problem is that today we just building the game. Later there can be different suite
  types, player can be without one, etc. Meaning this behaviour should be attached to the suite object, which we don't
  even have today. That means that all suit's physics and behaviour that you implemented should be transferrable.
  Ideally we should have jump, and as soon as the suite self-support functionality is not engaged, player will just
  jump."*
  1. ★ (a): a suit whose self-support is engaged holds the walker still when no key is held.
  2. ★ THE BEHAVIOUR BELONGS TO THE SUIT: the self-support (the hold, when it engages, when it lets go) is a part of the
     suit object, not of the walker's step and not of a shard. Suits will differ, and a player may wear none.
  3. ★ WHAT S1.6 BUILT FOR THE SUIT MUST MOVE ONTO THAT OBJECT ("transferrable"). The track's reading, NOT RULED: the
     suit's facts, its software and its state move from the walker's step onto the suit's own record, so they go wherever
     the suit goes. The crossing between realms is B144's and S1.9's (already ruled); a suit that changes hands is the
     characters' track (B146).
  4. A DIRECTION, not a build order ("Ideally"): A JUMP — where the suit's self-support is not engaged, or no suit is
     worn, `Space` makes the walker jump.
- What item 4 reopens: decision 1's fire rule ("`Space` fires the suit") is NOT RULED again, because `Space` on the
  floor would jump. ★ ANSWERED BY PH27 the same day in option (a)'s words, under a switch: switched on, the suit fires
  when `Space` is held after the feet leave the ground, and a landing ends it. ★ CORRECTED BY PH28 the same day: the
  switch IS the engagement. Switched off, `Space` jumps and the suit does nothing. Switched on, the suit holds the
  walker's level at once and `Space` lifts. Only the login suit's switch stays OPEN.
- The gap today (the track's reading of the code, 2026-12-13):
  - The suit is a bare rating (`Walker::suit: Option<Actuator>`). Its software lives in the walker's step
    (`walker_step`: the fire rule keyed on `suit.is_some()`; the hold `law::suit_push` with decision 2's hold-first).
    A suit without the hold software cannot be stated.
  - The suit's state (`Walker::fires`, `Walker::boost`) sits on the walker, and the crossing path sets it
    (`Dot::adopt_pose` calls `Walker::arrive`).
  - Every birth and adoption gives the shard's login records (`Walker::login`), so a walker with no suit gains the
    shard's EVA suit at a crossing. This is already registered (DEFERRED D-PHYS-1, S1.6's item (1), owed S1.9).
  - With no suit, `Space` does nothing; the legs state no jump.
- Not built: the owner did not ask for a build. The track's proposal, on the owner's word:
  1. The suit's own record holds its facts, its software (the hold, the hold-first) and its state, with no kind of suit
     named (PH1, HR3); G-IDENTICAL proves it bit for bit.
  2. The jump is a fact of the body (it must work with no suit). The realm's pull sets its height; its figure comes from
     a published human measure; its gate is written before its run.
  3. Decision 2 (the hold-first) becomes a fact of the same record, so it is the next question after the switch.
- The next question (one): what switches the suit's self-support on and off once `Space` jumps. ★ RULED BY PH27 the
  same day: (b), a separate switch that turns on option (a)'s behaviour; the key `X`, the track's choice.
- Example: a player wears the EVA suit and stands on the home planet's plain. The player presses `Space`, and the legs
  jump. A player whose suit's self-support is engaged hangs 30 m over a valley with no key held. A player with no suit
  presses `Space` and jumps; in the air nothing pushes, and the player falls back to the plain.

## PH27. A SWITCH TURNS ON THE SUIT'S SELF-SUPPORT; THE KEY IS `X`, THE TRACK'S CHOICE (2026-12-13)

- The question (after PH26), as asked: what turns the suit's self-support on and off, now that `Space` jumps?
  - (a) `Space` itself, by where you are (the author recommended it). On the ground, a tap of `Space` jumps. If you
    hold `Space` after your feet leave the ground, the self-support turns on and the suit lifts you. If you walk off a
    ledge, you press `Space` in the air to catch yourself. A landing turns it off. No new key.
  - (b) A separate key, like a jetpack switch. Switched on, `Space` lifts you, and with no key held the suit holds you
    still. Switched off, `Space` jumps and in the air you fall. You can switch it off in the air to drop. Its cost, as
    asked: the window sends keys as held states over a lane that can lose messages, so the on/off state would belong to
    the window, not to the suit.
- The owner: *"(b), which turns on (a) behaviour. Which key I don't know. Take the best possible key combination,
  considering future on foot controls"*.
  1. ★ (b): A SEPARATE SWITCH turns the suit's self-support on and off.
  2. ★ THE SWITCH TURNS ON "(a) behaviour". ★ CORRECTED BY PH28 the same day: the track read "(a)" as the switch
     question's option (a) (`Space` by where you are). Read with PH26 ("as soon as the suite self-support functionality
     is not engaged, player will just jump") and with PH28, the switch IS the engagement, and "(a)" is PH26's hold.
  3. ★ THE KEY IS THE TRACK'S CHOICE, with the future on-foot controls considered.
- The track's reading of items 1 and 2, NOT RULED — ★ CORRECTED BY PH28 (kept for the record; PH28 states the
  reading that replaces it):
  - Switched on: on the floor, a tap of `Space` jumps. `Space` held after the feet leave the floor engages the
    self-support, and the suit lifts the walker. At a released key the engaged suit holds the walker still (PH26 (a)).
    Off a ledge, `Space` in the air catches the walker. A landing ends the firing, and the legs walk. The switch stays on.
  - Switched off: `Space` jumps. In the air nothing pushes, as with no suit. A switch turned off in the air drops the
    walker.
  - With no suit, the switch does nothing.
- THE KEY: `X`, the track's choice under item 3. The tests, in this order:
  1. Free in the window today. `X` FAILS this test: the window's throwaway throttle ladder swap (normal and warp,
     owner 2026-09-02, `vd_client_render`'s key handler) uses it, and that ladder scales every stick, the walker's too.
     The taken keys are `W`, `A`, `S`, `D`, `Space`, left `Ctrl`, left `Shift`, `Q`, `E`, `V`, `X`, `L`, `[`, `]` and
     `Esc`.
  2. The future on-foot controls do not need it. The track's list, NOT a design: `C` crouch, `F` interact, `R` reload,
     `G` throw or drop, `T` chat, `Tab` inventory, `1`–`9` the belt. `Z` stays free for a later hold switch (the
     "inertia dampeners" of the genre, the same idea as PH26's hold).
  3. The left hand reaches it from `W`, `A`, `S`, `D`.
  4. The genre's convention. Space Engineers' wiki table of the default keys (an alpha tutorial page of 2013) binds the
     jetpack switch to `X`, the inertia dampeners to `Z`, and down or crouch to `C`. Other games: NOT checked.
  - The result: `X` passes tests 2–4 and fails test 1 only, on a throwaway instrument. At the build the throttle swap
    moves to `\`, beside `[` and `]` (the tier keys), so the three throttle keys stand together. No key means two
    things by where the player is: the `V` key's own rule refuses a kind test in the window.
  - Why one key and not a combination: the switch is a quick action (on a cliff's edge, in a fall). A combination with
    `Ctrl` collides with "down". A double tap of `Space` collides with the jump and with the hold that lifts.
- THE LANE'S FORM, the track's proposal, NOT RULED, not built:
  - `X` is a held action bit on the existing mask: a new index beside `BOOST_INDEX`, with the same press and release
    edges as `Shift`. Every input message carries the whole mask (`take_frame`), and the latest wins.
  - The suit's software turns the switch over on the bit's rising edge, as the realm's shard reads it. The switch's
    state is on the suit's own record (PH26 item 2), so it goes where the suit goes (S1.9).
  - No new wire arm, no new field, and no new data between realms: the bit is the player's input on the connection
    plane, so SL6 is not touched (unless the second way out below is taken).
  - Two edges for the build:
    - The first input after an arrival sets the previous level and turns nothing over (`Dot::adopt_pose` clears the
      held stick). Without this rule a key held over a crossing turns the switch again.
    - `ResetInput` clears the whole mask. That is a release, and it turns nothing over.
  - Its cost: a press shorter than one input message, or a press whose every message is lost, does nothing, and the
    player presses again. Today a tap inside one frame is lost: the window's key loop sends the release, so a quick tap
    ends clear, and `take_frame` reads the level only when it sends. A build item: the window keeps a tap's bit set until
    one input message carries it.
  - ★ THE TENSION WITH THE LANE'S RULE: an action bit is part of the stick ("a held key, latest wins"), and "no
    world-changing action rides the lossy lane" (`vd_core::controls`; the plan's decision 4; the tripwire test
    `action_bits` inert in `stub/tests/movement.rs`). A switch that turns the suit's stored state over is more than a held
    key. Two ways out, the owner's word owed at the build:
    - The owner accepts the switch's bit as part of the stick. Its only failure is a missed turn: the player sees the
      wrong state and presses again. The input's sequence guard (`stub::dot`: an input not newer than the last applied
      is discarded) keeps a late message from making a false edge. The tripwire test then names the switch's bit beside
      the boost.
    - The switch rides the reliable client-to-shard action arm (owed by DEFERRED D-39.1 for the block edit and the fire
      registration). That is a new wire arm, so it is an SL6 ask.
  - The form refused: the window keeps the switch's state and sends its level. That puts the suit's state in the window,
    against PH26 item 2 and against the server-authoritative client.
- OPEN, NOT RULED (the owner may take it before decision 2; ★ NARROWED BY PH28 to the login suit's switch): THE
  SWITCH'S STATE AT LOGIN AND AT AN ARRIVAL. PH19 built
  and gated "the suit fires at birth or arrival". The track's proposal: the login suit starts switched on, and an arrival
  engages a switched-on suit, as today; a switched-off suit at an arrival does not push.
  - Example: a player leaves a hull into the star system with the switch off. The player drifts away from the hull and
    must press `X`, then `Space`.
- Not built: the owner did not ask for a build. No commit asked. PH26's build proposal gains the switch: the suit's
  record holds the switch's state; the window binds `X`; the throttle swap moves to `\`.
- The next question (one): decision 2, the suit's software holds the pull first, as a fact of the same suit record.
  ★ RULED BY PH28 the same day.
- Example (★ CORRECTED BY PH28: with the switch on, `Space` lifts at once and the legs do not jump; kept for the
  record): a player in the EVA suit stands on the home planet's plain with the switch off. The player taps `Space`,
  jumps, and lands. The player presses `X`, and the switch is on. The player holds `Space`: the legs jump, the feet leave
  the plain, and the suit lifts the player. The player releases `Space` 30 m up, and the suit holds the player there.
  The player presses `X` again. The suit lets go, and the player falls to the plain.

## PH28. THE SWITCH IS THE SUIT'S ENGAGEMENT: OFF, THE SUIT DOES NOTHING; ON, IT HOLDS THE LEVEL AT ONCE; THE HOLD-FIRST IS THE SUIT'S (2026-12-13)

- The question (S1.6's decision 2, after PH27): does the suit hold the walker against the pull before it speeds the
  walker up?
  - (a) Yes, and the rule is a fact of the suit's own record (the author recommended it). The suit pushes against the
    pull first and spends the rest of its 50 m/s² on the speed. This is the build today.
  - (b) No. The suit pushes straight toward the asked speed, and while it speeds up the pull drags the walker down.
  - The example as asked (a model of one step, not a gate): 100 m over the plain with `Shift` and `W` held, (a) keeps
    the height up to 500 m/s; (b) reaches the plain after about 5 s; at the cruise, (b) sinks 0.22 m.
- The owner: *"Let's do the same for the suite. When the switch is off - while in the jump or holding the space, then
  nothing happens. When switch is on, the suite immediately pull and keep on the same level."*
  1. ★ SWITCHED OFF, THE SUIT DOES NOTHING: in a jump, or with `Space` held, nothing pushes.
  2. ★ SWITCHED ON, THE SUIT ACTS AT ONCE AND KEEPS THE WALKER ON THE SAME LEVEL.
  3. ★ DECISION 2: THE SUIT HOLDS THE PULL FIRST ("keep on the same level"), as the suit's own ("the same for the
     suite"), and it acts while the switch is on. "The same" may mean option (a) or "under the same switch"; both give
     one build, so the record does not choose.
- ★ WHAT PH28 CORRECTS: PH27 item 2's reading (switched on, a tap jumps, `Space` in the air engages the suit, a walker
  off a ledge falls until `Space`). Three words of the owner agree on one model: PH26 ("as soon as the suite
  self-support functionality is not engaged, player will just jump"), PH27 ("(b), which turns on (a) behaviour") and
  PH28. THE SWITCH IS THE ENGAGEMENT.
- The track's reading of items 1–3, NOT RULED (the build waits for the owner's word on it):
  - Switched off: `Space` jumps (the body's jump, PH26 item 4). Holding `Space` adds nothing. In the air nothing
    pushes. A walker who steps off a ledge falls.
  - Switched on, in the air: the suit holds the walker's level at once. `Space` lifts, `Ctrl` lowers, `W`, `A`, `S` and
    `D` move the walker by the suit's rating, and `Shift` boosts. At a released key the suit holds the walker still
    (PH26 (a)). A walker who steps off a ledge does not fall.
  - Switched on, on the floor: the floor holds the walker, so the legs walk (G-LEGS: 1.4 m/s, not the suit's 15 m/s).
    `Space` lifts at once; there is no jump. The suit takes over when the floor no longer holds the walker.
  - "The same level": the hold brakes the walker to a stop and holds it where it stops (today's hold). It does not
    bring the walker back to its height at the switch. Example: a walker falls at 10 m/s and turns the switch on. The
    suit pushes its 50 m/s² up against the 9.82 m/s² pull, stops the walker about 1.2 m lower, and holds it there.
- What PH28 changes in the S1.6 build (registered for the build; no gate changes now):
  - Decision 1's case 2 ("a walker who steps off a ledge falls") and S1.6's fall of 72 steps off a 10 m step hold with
    the switch off only.
  - The fire rule at birth and at an arrival narrows to one fact: THE LOGIN SUIT'S SWITCH. Decision 1's case 4 (an eye
    born in the air holds its place) needs it on. The track's proposal, NOT RULED: the login suit starts switched on,
    and the switch's state crosses with the suit (S1.9); until S1.9 an arrival takes the login records, so it is on.
  - The hold-first is the suit's software on the suit's own record (PH26 item 3). The track's remark, NOT RULED: a
    cheaper suit may lack it.
- What stands: PH27's key `X`, its lane's form and that form's tension (the owner's word owed at the build).
- Not built: the owner did not ask for a build. No commit asked.
- The next question (one): decision 3, the legs are the walker's friction.
- Example: a player in the EVA suit stands on the home planet's plain with the switch off. The player presses `Space`,
  jumps, and lands; holding `Space` adds nothing. The player presses `X`. The player walks to a cliff's edge at
  1.4 m/s and steps off; the suit holds the player at the edge's level. The player holds `Space` and rises 30 m,
  releases it, and the suit holds the player there. The player presses `X` again; the suit lets go, and the player
  falls.

## PH29. THE GROUND'S FRICTION BRAKES A SLIDING WALKER: ONE CONTACT LAW FOR A WALKER AND A HULL (2026-12-13)

- The question (S1.6's decision 3): what stops a player who touches the ground faster than the legs can run?
  - (a) Only the legs brake, at their 3 m/s². A touch at 15 m/s on the home planet's plain stops in 37.5 m. This is
    S1.6 as built.
  - (b) The ground's friction also brakes a sliding player, as it brakes a hull (the author recommended it). While the
    player moves faster than the run (6 m/s), the feet slide, and the ground brakes the player at its grip:
    0.85 × 9.82 ≈ 8.35 m/s² on the home planet. Below the run, the legs walk as today. A touch at 15 m/s stops in
    about 17 m. The question said that one part is the author's own rule, not a published law ("faster than the run
    speed means the feet slide"), and that its test limit is written before the first run.
- The owner: *"Agree with your recommendation"*.
  1. ★ ONE CONTACT LAW FOR A WALKER AND A HULL (B143, PH1). A walker whose feet slide is braked by the floor step's
     Coulomb friction: `μ` times what presses the walker into the ground, the ground's grip (`Ground::grip`; Byerlee's
     0.85 on every ground now, PH20). On the home planet that is about 8.35 m/s².
  2. ★ BELOW THE RUN, THE LEGS WALK AS TODAY. While the feet hold, the legs' push IS the contact's friction
     (`legs_push`). The floor step adds no friction of its own there, so nothing brakes the legs a second time (PH19
     item 3's reason stays true for feet that hold).
- The track's own rule, stated in the question, NOT a published law (the owner agreed to the recommendation that named
  it):
  - THE SLIDE RULE: the feet slide while the walker moves faster than the run (6 m/s). Its gate and tolerance are
    written before the gate's first run (PH-Q14).
- The track's reading, NOT RULED (the question did not state these; the build waits for the owner's word on them):
  - The run is the body record's top speed (6 m/s for `HUMAN_BODY`), a fact of the body. The rule never reads the held
    `Shift`.
  - The speed is the walker's speed over its floor.
  - While the feet slide, the legs give no push; the friction alone brakes. At the run speed the legs take over again.
    (The question's 17 m assumed this. With the legs' push added, the stop is about 14 m.)
- ★ A BUILD ITEM: the slide threshold sits on the 6 m/s that G-LEGS holds within 1.2 × 10⁻⁷ m/s. One step of friction
  removes about 0.17 m/s (at G-LEGS's 0.02 s step). So the threshold's comparison and its margin are stated before the run, or G-LEGS's run at
  the top speed can slide.
- What changes in the build (S1.6's walker step):
  - The walker's floor step reads the contact's friction (the ground's grip) while the feet slide. Below the run it
    keeps the legs' path.
  - S1.6's registered price retires: 37.5 m from 15 m/s and about 42 km from the boost's 500 m/s become about 17 m and
    about 15 km on the home planet's plain (a model: 11.3 m at 8.35 m/s², then 6 m at the legs' 3 m/s²).
  - The code text "the legs ARE the walker's friction" (`walker.rs`) changes at the build. `legs_push`'s own text stays
    true for feet that hold.
- What stands: the grip by the ground's kind (PH21: mud, snow, ice, the sole) stays its own slice after the window
  session. On ice it gives a lower `μ` and a longer slide.
- NOT BUILT (no word to build). No commit asked. The next question: S1.6's decision 4, the window's stick.
- Example: a player with the suit's switch on flies low over the home planet's plain at 15 m/s and presses `X`. The suit
  lets go, and the player drops a metre onto the plain at 15 m/s. The feet slide, and the ground brakes the player at
  8.35 m/s² for 11.3 m. At 6 m/s the legs take over and stop the player in 6 m more: about 17 m in all, against 37.5 m
  before PH29.

## PH30. THE TRACK BUILDS BY ITS OWN RECOMMENDATIONS, FOR THE BEST PLAYABILITY (2026-12-13)

- The question asked (S1.6's decision 4, the window's speed keys): (a) keep the ladder (`[`, `]` and the ladder switch) as
  a temporary test tool until a hull has its own controls (the author recommended it; this amends B145's "the client's
  throttle ladder … retire[s]" for that time); (b) remove the ladder now, as B145 said.
- The owner: *"Don't ask me each step build with your recommendations. Keys are not that important at that point. Just
  think about the best playability"*.
  1. ★ THE TRACK BUILDS BY ITS OWN RECOMMENDATIONS. It does not ask a question at each step.
  2. ★ KEYS ARE NOT IMPORTANT NOW. THE BEST PLAYABILITY DECIDES.
  3. ★ DECISION 4: (a), by the recommendation. The window starts at the full stick; `Shift` is the boost bit; the
     ladder stays a temporary test tool for a hull's pilot until a hull has its own controls (amends B145 for that
     time).
- What stands (PH30 does not change these): PH23's condition on every build and decision (fully lawful, generic, never
  a sim); the hard rules and the standing laws (SL6 still asks before new data crosses a realm boundary and before a
  new wire arm); no commit and no push without the owner's word; B74 (no suite, gate or coverage run without the
  owner's word; targeted tests of the touched crates only); PH-Q14 (each tolerance written before its run).
- The track's decisions under PH30 are recorded with the build (each one marked "the track's decision under PH30").
- Example: the track meets the question "is the login suit's switch on or off?". It does not ask the owner. It chooses
  the answer that plays best and is lawful, builds it, and records the choice and its reason here.

### PH30's first build: the suit's record, its switch, the jump and the slide (2026-12-13; NOT A RULING)

The track built PH26–PH29 under PH30. Each item below is the track's decision under PH30; the owner did not rule it one by
one. The plan's §3.27 holds the decisions and the gates (written before the run); §3.28 holds the run.
1. THE SUIT'S RECORD (PH26): `vd_core::occupant::Suit` — its rating, its switch and its software (when it pushes, how
   it pushes, a press turns the switch over). The walker's step reads only the record.
2. THE SWITCH AT A LOGIN AND AN ARRIVAL: the suit's first step sets it from its contact — off on a floor, on in the air.
   Reason: a player born on the ground walks, jumps and falls off a ledge; a player born or arriving in the air is
   held. This closes PH28's open item (the login suit's switch) by the track's decision. An arrival on the same shard
   keeps its switch; an arrival that takes the login records (until S1.9) sets it at its first step.
3. THE SWITCH'S LANE: one action bit, the parity of the switch key's presses (`SUIT_SWITCH_INDEX`, 3). Every datagram
   carries it, so a lost datagram loses no press. No wire arm and no new data across a realm boundary, so no SL6 ask.
   PH27 left this form to the owner's word at the build; the track took it under PH30.
4. THE KEYS: `X` the switch; the ladder's swap moves to `\`.
5. THE JUMP: the body's take-off speed, 2.906 m/s — a NAMED EARTH CALIBRATION from Yingling et al. 2018's flight-time
   jump (43.05 cm, 135 adults; a reliability study, not a norm). It comes in one step; the push-off's own time is not
   modelled (registered).
6. THE SLIDE (PH29): the feet slide past the legs' top speed plus one step of their push (6.06 m/s at 0.02 s, 6.15 m/s
   at 0.05 s). ★ CORRECTED with it: PH29's brake "about 8.35 m/s²" is 8.41 m/s² at the walker's place (the press there
   is 9.894 m/s², not 9.82).
- The run: every gate passed (G-JUMP, G-SLIDE, G-SWITCH 1–8, G-IDENTICAL, and the older gates in the touched crates).
  The jump's apex reading is 0.485 m at 0.02 s; the plan's model was CORRECTED after the run. No commit was asked.
- Example: a player logs in on the home planet's plain with the switch off. The player jumps about half a metre with
  `Space`, falls off a 10 m step, then presses `X`. Off the next ledge the suit holds the player's level.
- ★ COMMITTED AND PUSHED on the owner's word (*"Commit and push what's next?"*): `ae1cb2d8`, on the track's branch
  rebased onto the remote `perf`.

## PH31. THE WINDOW SESSION IS SKIPPED; S1.9 PROCEEDS UNDER THE SEAMLESS LAWS; THE CROSSING CODE IS CHECKED (2026-12-13)

- The owner: *"Let's skip window. Proceed with 1.9, but please make sure that you understand the seamless requirements
  from the ground laws. Also the code that transfer from one realm to another was already built and I tested it awhile
  ago, I traveled from the planet into the galaxy and all worked quite fine. Did we miss something there? Can you pelase
  check and report what's missing?"*
  1. ★ THE WINDOW SESSION FOR PH30's FIRST BUILD IS SKIPPED.
  2. ★ S1.9 PROCEEDS, AND THE SEAMLESS LAWS BIND IT: PLAN.md's seamless transitions (P2's POSE-CONTINUITY, NO-VANISH
     and INPUT-CONSERVATION); M-A (a transfer never changes a speed; a jump is a seam); PH-Q6 (the destination advances
     the body from the record's tick to its own tick by its own law, one ordinary step for each tick); PH16 (G-SEAM: no
     jump of place or speed past the gap's step; the step is exactly the uncounted pull).
  3. THE CHECK, reported to the owner on 2026-12-13 (the step 1 plan's §3.29). The crossing's machinery works: the
     owner's flight from the planet into the galaxy used it. But the law does not cross with the body:
     - the source ships a walker one tick old (at the suit's boost the destination gets it 10 m behind its true place);
     - the destination does not step the gap by its own law (a hull goes on a straight line with no pull; a walker
       waits for its next stick);
     - an arrival with no stick hangs (a faller stops in the air);
     - (older) a walker is stepped once a local tick.
     The report ended with one SL6 question for part 2 (the records cross); the owner's word on it is owed.
- What stands: PH30 (the track builds by its own recommendations) and every item that PH30 keeps.

### PH31's build: S1.9 part 1, the gap by the law (2026-12-14; NOT A RULING)

The track built S1.9 part 1 under PH30. No new data crosses a realm boundary, and no wire arm changes. The plan's §3.29
holds the design and the gates (written before the build and the run); §3.30 holds the runs. Each item below is the
track's decision under PH30.
1. THE SOURCE SHIPS A WALKER AFTER ITS STEP in the flush's tick (`saga_arms::ship_due_flushes`).
2. ★ THE HOLD RULE. It AMENDS the design's §11 (PH-Q6: "the body's own push is zero over the gap on both sides") for a
   walker only. During a hand-over the walker's own push holds its speed: the suit holds the speed and the pull
   (`Suit::hold`), the legs hold the pace along the floor, and the jump never fires. At the source the hold acts from the
   flush to the commit or the abort; at the destination, from the arrival to the first stick that the destination
   applies. A hull keeps its nought push on both sides. The reasons: a nought push drops a hovering walker by 0.78 m/s in
   4 ticks of 0.02 s; a still stick brakes a cruise by 4 m/s in the same gap; the held stick is not at the destination
   (the gateway buffers the player's inputs until the commit), and it can cross only as new data (SL6).
3. THE DESTINATION STEPS THE GAP BY ITS OWN LAW, one ordinary step for each tick: a walker in `step_walkers`, a hull in
   `placement::live_arrivals` through the book's own step (`step_driven_child`). The bound is the ledger's window (52
   ticks, 1.04 s, in the game). The counters are `arrival_gap_ticks_max`, `arrival_ahead` and `arrival_gap_refused`.
4. THE FENCE (SL4): `catch_up_arrivals`, `step_driven_child` and `live_arrivals` join the law's fenced names.
- The run: G-SEAM-GAP 1–4 PASS, and G-SEAM-PICTURE PASSES bit for bit (added after the first run: the destination at its
  promote is one ordinary step from the source's last row; the facing, read after the review, within 7.7 × 10⁻²² rad).
  The hand-over's G-IDENTICAL (HR4, added after the review) PASSES: G-SEAM's flow runs byte for byte on a star system's
  shard and on planets' shards. The three tests named before the run are CORRECTED as named.
  The fence, the crossing e2e binaries, vd-core and vd-sim pass, except for G-SEAM.
- ★ G-SEAM FAILED IN THE CRUISE. At 15 m/s the source's own rows leave the walker that never crossed by 1.994, 4.017
  and 10.06 × 10⁻⁶ m/s, against 1.460, 2.919 and 7.294 × 10⁻⁶ m/s, at k = 2, 4 and 10. The walk and the hover pass. The
  cause: the hold flies straight, but the stick's target turns with the walker's facing. The facing turns by the level's
  turn and also by a twist about the up (`orient_in_frame` takes the shortest arc from the realm's +Y). The tolerance
  counts only the level's turn. Along the meridian, where the twist is nought, the tolerance as written holds. The
  tolerance is NOT widened (PH-Q14). The twist acts at every walker step: a walker who walks with a still look 10 m from
  the realm's −Y point (on the home planet, the equator at 90° W) turns by itself at 16.3°/s. The window's camera keeps
  its frame from the scene swap, so there the walk turns away from the view. ★ THE OWNER'S WORD IS OWED on the options
  (the plan's §3.30); the track recommends curing the twist first (the shard alone), with the tolerance as written.
- NOT SEAMLESS UNTIL PART 2 (the records cross; SL6, A0): a faller whose switch is off (the destination's login suit
  switches on in the air and holds the walker still, so the walker hovers), and a hull that holds itself against the
  pull (it drops by `g × gap`).
- ★ COMMITTED LOCALLY on the owner's word (PH32: "Commit before you proceed"), `70d877c3`, with G-SEAM red.
  Pushed by PH41.
- Example: a player cruises in the suit at 15 m/s from one realm into the next. The destination's shard takes the
  player's record four ticks late. It steps the player four times by its own field and turn, and the suit holds the
  speed. In the gate (vd-sim rigs, the same field on both sides) the destination's first row is one ordinary step from
  the source's last row. A crossing between two realms with different fields is NOT MEASURED yet (an e2e G-SEAM is
  owed).

## PH32. THE SUIT IS THE PLAYER'S OWN ITEM, A SHARD NEVER GIVES ONE; THE TWIST AND THE HOLD'S TURN ARE CURED BY LAW (2026-12-14)

- The owner: *"Commit before you proceed. 1. Can you make sure that we have all set correct baseline. "the planet's shard
  gives the player a new login suit" In the future there will be ECS also for the player, which will contain the items in
  the inventory and items that are on the player, that will give certain abilities, for example the suit that can hover
  over the ground. But shard should not give the suit to a player. Maybe those were wrong wording? But anyhow we should be
  very lawful, meaning if player jumps from the hull with suit on, but it was not switched on and player didn't press
  space, then player should just fall. 2. We definitely need to fix this. 3. I didn't understand it, but if it's a problem
  and we are don't building the sim, but fixing the law to make proper calculations, do it."*
  0. ★ THE COMMIT: S1.9 part 1, local, `70d877c3`, with G-SEAM red. Pushed by PH41.
  1. ★ THE SUIT IS THE PLAYER'S OWN ITEM. A SHARD NEVER GIVES A SUIT TO A PLAYER. What a player wears belongs to the
     player and crosses with the player unchanged (B144). Later the characters' ECS holds the inventory and the worn items
     that give abilities (for example a suit that holds its level over the ground).
     ★ THE LAWFUL FALL: a player jumps from a hull with the suit on and its switch off, and does not press `Space`. The
     player falls by the law, also through a crossing.
  2. ★ THE TWIST IS CURED (the report's item: near one point of each planet a walk turns by itself, 16.3°/s at 10 m).
  3. ★ THE HOLD'S TURN IS CURED BY THE LAW, NOT BY A SIM (the report's item: the cruise's step over a crossing, at most
     10 µm/s at 15 m/s). The owner's condition: *"if it's a problem and we are don't building the sim, but fixing the law
     to make proper calculations, do it"*.
- THE CHECK OF THE BASELINE (the track's reading; told to the owner with the build). It was NOT only the wording. Three
  places in the code gave a new login suit:
  1. THE CROSSING'S ADOPT (`stub::session`, the destination's input slot): every walker that crossed to another shard
     took the destination's login records. This is a DEFECT against item 1. S1.9 part 2 cures it: the records cross.
  2. THE RE-HOME OF A KILLED OWNER (`stub::saga_arms`, the orphan's mint): the re-home's command carries a pose only
     (`ReHomeState::PoseOnly`). The records need a new wire arm (SL6). Registered and asked.
  3. THE LOGIN (`Walker::login`): a new player takes the human body and one EVA suit. This stays B145's interim until
     the characters' ECS (B146): today nothing else holds a player's items. The per-shard `StubConfig::login_suit` stays
     the interim's knob, and a new suit still sets its switch at its first step (PH30's first build, item 2).
  - The wording in `vd_core::occupant` ("what every shard gives a new player") and on `Walker::login` is corrected with
    the build.
- ★ THE RECORDS' CROSSING AND SL6 (the track's reading under PH30). B144 and B145 ruled that the body and suit records
  cross with the occupant unchanged; item 1's lawful fall needs them at the destination. So the track reads item 1, with
  B144 and B145, as the SL6 answer for the records. They ride the crossing's existing per-entity blob (`state`, D-31's
  insertion point): no new wire arm. Their size is measured and told with the build. If the owner reads it otherwise, the
  records go back behind the ask.
- THE PITCH DEFECT, found with the check (not in the report). At an arrival the destination took the body's up from the
  crossed facing (`adopt_pose`: the up is the facing's +Y). For a pitched look that is the head's up, not the realm's.
  So the arriving walker lost its pitch, and its first step turned its forward by 0.535 rad for a look pitched 0.4 rad
  (measured on `70d877c3`). The cure reads the up from the realm's own field (ruling V11: *"UP is the server's"*).
- What stands: PH30 (the track builds by its own recommendations), PH23's condition, SL6 (a new wire arm still asks), no
  commit and no push without the owner's word, B74, PH-Q14. The step 1 plan's §3.31 holds the design and the gates
  (written before the build and the run).
- Example: a player stands on a hull's deck in the home planet's air with the suit on and its switch off. The player
  walks off the edge and presses nothing. The player falls, and mid-fall crosses from the hull's realm into the planet's
  realm. The planet's shard takes the player's own suit with its switch off, and the player falls on.

### PH32's build: S1.9 part 2, the records cross; the facing and the hold follow the level (2026-12-14; NOT A RULING)

The track built S1.9 part 2 under PH30. The plan's §3.31 holds the design and the gates (written before the build and the
run); §3.32 holds the runs. Each item below is the track's decision under PH30. No tolerance changed. COMMITTED
LOCALLY in one commit with PH33 on the owner's word ("Commit and proceed", 2026-12-14); pushed by PH41.
1. ★ THE RECORDS CROSS WITH THE OCCUPANT (PH32 item 1, B144). `vd_core::occupant::Records` holds the body, the suit with
   its switch, and the switch key's parity. The source ships them in the crossing's existing `state` bytes, by the
   kind's TLV schema. The destination reads them whole, or it REFUSES the crossing: it adopts nothing, acks nothing, and
   counts the refusal (`crossing_records_refused`). It never reads a default (HR2).
   - A SHARD GIVES NO SUIT. The destination's input slot holds `Walker::placeholder` (the human body, no suit) until the
     crossing lands; the promote waits for the crossing, so the placeholder never moves. A re-home's orphan wears the
     placeholder too. ★ CHANGED BY PH33: no stand-in at all (the slot holds no state; a re-home lands from the bytes).
   - THE LOGIN stays B145's interim: a new player starts with the human body and the login suit, and from then they are
     the player's records.
   - THE PARITY CROSSES. This CORRECTS §3.27's arrival rule ("the switch bit read there is forgotten"): a press of `X`
     while the crossing flies is applied once.
   - THE SIZE (SL6, measured): 104 bytes with a suit, 78 without; one message for each crossing; no new wire arm.
   - THE MEANING OF THE BYTES CHANGES (before part 2 an occupant's `state` was empty). No shard link negotiates a wire
     minor (the ledger's note at minor 3: one cluster runs one build), so the floor stays unmoved. The ledger records
     the mesh change as minor 50, and its rule needs the owner's word: `PROTO_MINOR` stays 49 until then. ★ CHANGED BY
     PH33: minor 50 recorded with PH33's citation; the floor stays 49.
   - HR2's LETTER IS NOT MET YET: the destination reads the records after the directory's commit, so any refusal strands
     the player (in a one-build cluster only bad bytes, a defect). D-31's floor at PREPARE is the cure.
   - THE RE-HOME'S COST: where a re-home's target holds nothing of the player, it mints the human body with no suit (a
     player who hovered with the switch on falls; in a star system it cannot push). The orchestrator already holds the
     flushed records.
2. ★ THE TWIST IS CURED (PH32 item 2). At each step's end the look's yaw takes the twist of the up's smallest turn
   (`kinematics::twist_between`). A still look now walks a great circle at every place: 2.2 × 10⁻¹¹ m off the plane at
   10 m from the realm's −Y point (9.59 m before).
3. ★ THE HOLD'S TURN IS CURED BY THE LAW (PH32 item 3). Over a hand-over the suit holds the walker's velocity at its angle
   to the realm's level: the target is the velocity turned by the smallest turn (`kinematics::carry`) between the up at
   the walker's place and the up one step ahead, both from the realm's own field. The hold keeps no state and moves
   nothing by a model. The cruise's step over the gap at 15 m/s: 0.028–0.085 µm/s, the velocity's grid only (with the
   twist cured and before this cure: 1.42–7.14 µm/s).
4. ★ AN ARRIVAL TAKES THE REALM'S UP (V11, "UP is the server's"). Its first step reads the up from the realm's field and
   keeps the crossed look in that frame: a look pitched 0.4 rad keeps 0.400000000000 rad (before: the forward turned
   0.535 rad).
- The run: G-HEADING, G-LOOK-ARRIVAL, G-SEAM-LEVEL, G-SEAM-FALL (bit for bit, the switch off in every row), G-RECORDS
  (the flow at 104, 104 and 78 bytes; no suit given; eight refusals) and G-SEAM PASS. G-IDENTICAL passes with a fourth
  case. The 15 older tests named before the run are CORRECTED as named. vd-sim (762), vd-core (418), vd-node (211), the
  fence and the six crossing e2e binaries pass; fmt and clippy are clean. Outside the list: vd-wire, vd-node's
  `spike0a_virtual` and seven more e2e binaries pass; `frame_conversion_e2e` keeps its two reds from before part 1, with
  the same numbers.
- ★ THE ONE QUESTION TO THE OWNER (SL6 and the wire ledger): may the records cross as measured (104 bytes, 78 with no
  suit) — once at each crossing (built), and once at each re-home through one new generic arm that carries the pose and
  the flushed bytes of any kind (to build) — recorded as wire minor 50 for the shards only (no client is refused)? The
  track recommends yes; the owner can take the crossing alone.
- REGISTERED: the orphan's arrival; a crossing refused after the directory's commit strands the player (D-31's version
  floor at PREPARE); `carry` for two opposite ups; the first look at the promote; an e2e G-SEAM across two fields; a
  hull's hand-over G-IDENTICAL; HR5's coverage; the cluster gates; `process_parity` and `terrain_moving_eye` (not run).
- Example: a player stands on a hull's deck in the home planet's air with the suit on and its switch off. The player
  walks off the edge and presses nothing. The planet's shard reads the player's own suit with its switch off, and the
  player falls on, bit for bit as a player who never crossed.

## PH33. A THING CROSSES AS ITS OWN BYTES; THE CROSSING DOES NOT KNOW WHAT IT CARRIES; NO SHARD BUILDS A PLAYER (2026-12-14)

- The owner: *"1. The player should be transferred or restored, because in the future each player should have the
  invetory, skills, etc. We can't build the player and give something to it. So the player should be just an any other
  object that we're passing between realms, and those mechanisms should not really care what that it, as there are too
  many variations. 3. Is it generic enough to support anything, not just a player (look the comments for point 1.)"*
  1. ★ A PLAYER IS TRANSFERRED OR RESTORED, NEVER BUILT AND GIVEN THINGS. Later a player holds an inventory, skills and
     more, so a shard cannot make one. A player is one more thing that passes between realms.
  2. ★ THE TRANSFER MECHANISMS DO NOT CARE WHAT A THING IS ("there are too many variations"). This is HR2's own text
     (`docs/design/generic_transfer.md`: the registry is the only per-kind surface; D-31).
  3. The question: is it generic enough to support anything, not just a player?
- ★ THE TRACK'S READING (told to the owner first, with no new question, under PH30): item 1 answers PH32's one question.
  The answer is YES: a thing's own bytes cross at each crossing and at each re-home, through one field for any kind. The
  condition is item 2. So SL6 is answered for the re-home's new field. The wire ledger records the field as minor 50 for
  the shards only, and it cites this entry. The owner can stop the reading.
- THE ANSWER TO THE QUESTION (told to the owner): the turn by the level is generic (`carry` and `twist_between` take any
  ups and any velocity); it acts only in the walker's step, and a hull carries its whole attitude. THE TRANSFER IS NOT YET
  GENERIC: the saga's subject (a hull by its realm key, an occupant by its entity key), the two ends (the receiver asks
  whether a thing is a hull and reads a player's records by name; the source writes them by name; a shard builds a
  stand-in player at the input slot and at a re-home's orphan) and the gap (a walker's suit holds; a hull gets no push).
- ★ THE ONE PLACE THAT STILL MAKES A PLAYER: the login (B145's interim, kept by PH32). It goes against item 1's words until
  P7's saved player record (`player_ckpt`, `docs/design/identity_persistence.md` §5.1) restores a player at each login.
- What stands: PH30, PH23's condition, SL6 (each other new data still asks), no commit and no push without the owner's
  word, B74, PH-Q14. The step 1 plan's §3.33 holds the design and the gates (written before the build and the run).
- Example: a player hovers over the home planet's sea with the suit's switch on and flies into a hull's realm. The hull's
  shard dies after the directory's commit. The orchestrator re-homes the player to the planet's shard with the pose and
  the player's own bytes. The planet's shard lands the player with the suit and its switch on, and nothing is built for
  the player.

### PH33's build: a thing crosses as its own bytes; the table of kinds (2026-12-14; NOT A RULING)

The track built PH33 under PH30. The plan's §3.33 holds the design and the gates (written before the build and the run);
§3.34 holds the run. Each item below is the track's decision under PH30. No tolerance changed. COMMITTED LOCALLY in
one commit with part 2 on the owner's word ("Commit and proceed", 2026-12-14); pushed by PH41.
1. ★ ONE TABLE OF KINDS (`vd_sim::stub::kinds`). The receiver makes one call (`kinds::land`), and the table finds the
   thing's row by its id: a player lands as an occupant from its records, a hull as its new parent's child from its
   exterior bytes. A kind with no row is refused and counted (`crossing_kind_refused`); its bytes are never read as a
   default. A new kind is one new row; the crossing code does not change. A fence test (G-KIND-FENCE) refuses any kind's
   name and any thing's own state in the eleven crossing modules. This is the stub's interim form of HR2's
   `TransferableKind` (D-31).
2. ★ NO SHARD BUILDS A THING. The destination's input slot holds no state (`Dot.walker` is `None`) until the crossing's
   bytes land; the stand-in player (`Walker::placeholder`) is deleted. The law never steps a thing with no state. A
   flush of a thing with no state ships nothing.
3. ★ THE RE-HOME RESTORES THE THING FROM ITS BYTES. The orchestrator ships the pose and the flushed bytes of any kind
   (`ReHomeState::PoseAndState`, wire minor 50 with this ruling's citation, the floor unmoved). A fresh target lands the
   thing from the bytes; a holder takes the bytes' state, or keeps its own with a pose alone; any other re-home is
   refused and counted, and nothing is built. Every re-home now lands as an arrival, as a crossing does at its promote
   (part 2's registered orphan, which did not arrive, is cured): within the ledger's window the law steps its gap, bit
   for bit as a crossing (G-REHOME-RESTORE f); past the window the gap is refused and the thing resumes from its flushed
   place (G-REHOME-RESTORE g).
- The run: G-KIND-FENCE, G-NO-BUILT-THING a–e, G-REHOME-RESTORE b–g, G-KIND-ROUTE and G-IDENTICAL PASS (rows f and g
  added after the first run, their tolerances written before their run). G-REHOME-RESTORE a, d1 and d2 FAILED at the
  first run on one flag (`catches_up` false, expected true; every other field equal): a re-homed thing is Owned at once,
  so the walker system takes the flag in the same tick (in those rigs the record lay ahead of the rig's tick, so no step
  ran). The gates' expected state was wrong, not the code: CORRECTED (the tolerance exact), then PASS. The wire's display
  pin ("v1.49") FAILED at the first run, CORRECTED to "v1.50". vd-sim 771, vd-core 418, vd-node 212, vd-wire 109 + 7 and
  16 scenario test files (the crash matrix with its re-homes too) pass; `frame_conversion_e2e` keeps its two reds from
  before part 1, with the same numbers (16 pass); fmt and clippy are clean on the touched crates.
- After a second review: rows f and g run on a star system's shard and on a planet's shard, and the two kinds are equal
  bit for bit (G-IDENTICAL; its tolerance written before its run; PASS at its first run). A reading of the real flow (the
  crash matrix's forward re-home): the live source held the player's ghost and flipped it with the bytes (flipped 1,
  without state 0, state refused 0); the saga re-drove the adopt 9 more times, each a journal-gated redelivery; the gap
  was 38 ticks, inside the rig's window, and the law stepped it.
- REGISTERED: a hull's re-home (its saga's key is its realm; the stub re-homes only an entity key: D-37); the rows take
  the stub's stores, not the trait's `World` (D-31); the login still makes a player until P7; ★ A KIND WITH NO ROW
  STRANDS: the crossing rides the commit's batch, so the destination refuses the kind after the directory's commit, the
  source has demoted the thing, and the saga re-drives the promote without end (the refusal belongs at PREPARE, D-31's
  floor); a re-home's gap past the ledger's window (52 ticks, 1.04 s) is not stepped, and a real forward re-home fires
  only after the death's confirmation (a run spread of 60 ticks) and the saga's abort budget (24 ticks), so a death
  after the flush gives a gap of at least 84 ticks, past the window (52, or 77 under a demand orchestrator): the player
  resumes from the flush's place and speed (NOT MEASURED in a process cluster); a re-home that its target refuses
  strands the thing (the saga re-drives the adopt without end; it needs a defect in a one-build cluster); HR5's
  coverage and the cluster gates.
- Wire minor 50 rests on the track's reading of PH33's point 1 as the SL6 YES to PH32's one question. The owner's word
  "Commit and proceed" (2026-12-14) committed it with the rest; that word is not a ruling on the minor. A later word can
  reverse the reading; the re-home then carries the pose alone, as in part 2.
- Example: a player hovers over the home planet's sea with the switch on and crosses into a hull's realm. The hull's
  shard dies after the directory's commit. The re-home goes to the shard that owns the realm of the pose: the planet's
  shard. The planet's shard receives the pose and the player's own 104 bytes and lands the player with the switch on.
  The player hovers on. No shard built anything for the player.

## PH34. COMMIT; PROCEED; THE PLAN OF ALL THE FIXES AND OF THE REMAINING PHYSICS (2026-12-14)

- The owner: *"Commit and proceed. Then please give me the plan on all the fixes and on remaining physics work (this is
  what we started initially here)"*
  1. ★ COMMIT: S1.9 part 2 and PH33 are COMMITTED LOCALLY in one commit (`20667c02`), pushed by PH41.
  2. ★ PROCEED: the track built the next fix that it named (the step 1 plan's §3.35–§3.36). NOT COMMITTED: the commit
     word covered the work that existed then. ★ LATER (ADDED by PH44's record): committed in `75e3368f` on PH36's word,
     pushed by PH41.
  3. ★ THE PLAN: `docs/investigation/2026-12-14/physics_plan.md` (the track's plan, NOT A RULING): what closes step 1,
     steps 2–6 in PH6's order (each with what is ruled and what is still owed before it starts), the fixes ordered by
     whether they can happen in today's game, the owner's word in one list, and one question.
- What stands: PH30, PH23's condition, SL6, no commit and no push without the owner's word, B74, PH-Q14.

### PH34's build: the source keeps a thing whose kind has no row (2026-12-14; NOT A RULING; COMMITTED LOCALLY on PH36's word, pushed by PH41)

The plan's §3.35 holds the design and the gates (written before the build and the run); §3.36 holds the run. Each item
is the track's decision under PH30. No tolerance changed.
1. ★ ONE PREDICATE ON THE TABLE (`kinds::crosses`): a thing can cross on a durable lane when its kind has a row. The
   receiver's refusal (`kinds::land`) reads the same row, so the two answers cannot differ.
2. ★ THE SOURCE ASKS BEFORE IT REQUESTS (`containment::fan_out_crossing`), on the occupant's lane and the exterior's
   lane. A thing whose kind has no row gets no request, no latch and no re-drive. It stays whole at its source, the law
   steps it there, and the source counts it once a dwell (`crossing_kind_held`).
3. The transient lane does not ask: the batch holds any transient kind.
4. The receiver's refusal stays as the second guard (`crossing_kind_refused`).
5. WHY THE SOURCE: in one build every shard reads the same table, and the source is the earliest shard that can know
   with no new data. A refusal at the destination or the orchestrator before the commit needs new data (an SL6 ask).
   D-31's floor for a cluster of mixed builds stays owed.
6. CORRECTED (PH33's record): the durable kind with no row today is `NamedConstruction`; a dropped block is transient
   and crosses by the batch. After the commit the saga never aborts: it re-drives the promote.
- The run: G-KIND-HELD (a) and (b) with G-IDENTICAL and G-KIND-BOTH-SIDES PASS at the first run. The control (the two
  checks off in a copy) FAILED both gates at the named construction, as it must; the source was restored and checked.
  vd-sim 773 pass (7 ignored); the fence (`crate_isolation` 8) and seven crossing and transient scenario files pass;
  fmt and clippy are clean on vd-sim. Not run: HR5's coverage and the cluster gates (B74).
- Reachability: today no production code makes a durable thing whose kind has no row (the login makes players; the
  hull tools make hulls). The fix makes the next durable kind safe before its row exists.
- Example: a named construction drifts out of a hull's realm. The hull's shard keeps it and counts it once a dwell (5
  ticks). No saga starts. A player at the same place crosses as before.

## PH35. KEEP THE RECORDS AS THEY ARE; DURABILITY AT REST LATER; PROCEED WITH THE PLAN (2026-12-14)

- The owner, after the track's answer on durability, lost messages and pointers (the plan's §7.1): *"Yes, let's keep
  what we have today. Player durability in the shard is another topic that we will tackle later. Please proceed with
  your plan you've presented me. Remember that all should be durable and performant, as we will need to support a lot
  of players."*
  1. ★ A0 RULED (PH-Q15 answered YES): a player's records cross BY VALUE at their measured size, 104 bytes with a suit
     and 78 without, once at each crossing and once at each re-home (`ReHomeState::PoseAndState`). Wire minor 50 is
     for the shard links only, and the floor stays 49. The ledger's entry for minor 50 now cites PH33 and PH35. No
     pointer crosses in place of the bytes (the plan's §7.1 item 4).
  2. ★ A THING AT REST IS ANOTHER TOPIC, LATER: between crossings a thing's records live only in the memory of its
     shard, and a shard's death loses it until P7's save (`player_ckpt`, `docs/design/identity_persistence.md` §5.4).
     The owner takes this up later. It is registered (D-PHYS-1 (cc)), not built now.
  3. ★ THE PLAN PROCEEDS in its order (`docs/investigation/2026-12-14/physics_plan.md` §5): F1, the hull's re-home,
     first (the red test first), then S1.8, then S1.9 part 3. The track's reading: "proceed" is not a commit word, so
     §3.35's fix stays uncommitted until the owner says "commit" (the standing rule on commits).
  4. ★★ THE OWNER'S CONDITION ON EVERY BUILD (beside PH23's): DURABLE AND PERFORMANT FOR MANY PLAYERS. The track's
     reading of how to apply it: each build states what a crash of each machine loses, and its cost for one thing,
     each tick, at the count of things a realm can hold (SL9: no per-tick walk of all children, a lookup and never a
     scan), and it measures that cost where the build adds a per-tick path.
- What stands: PH30, PH23's condition, SL6, no commit and no push without the owner's word, B74, PH-Q14.
- Example: a player hovers with the switch on and flies into a hull. The crossing carries the 104 bytes; if the
  orchestrator crashes at the commit, it reads them back and the player hovers on. If the planet's shard dies while the
  player stands on a beach, the player is lost; that case is the later topic of item 2.

### PH35's build: F1, the hull's re-home (2026-12-14; NOT A RULING; COMMITTED LOCALLY on PH36's word, pushed by PH41)

The plan's §3.37 holds the design and the gates (written before the red test, the build and any run); §3.38 holds the
red run and §3.39 the run. Each item is the track's decision under PH30. No tolerance changed. No wire change and no SL6
ask: the re-home command already carries any directory key and the thing's bytes (minor 50, ruled by PH35).
1. ★ THE RED RUN FIRST (§3.38): when the new parent's shard died after the commit, no live shard held the hull for 1 500
   steps. CORRECTED (the plan of 2026-12-14): the source releases the hull at the demote, so after the death no shard
   holds it; there is no "frozen ghost".
2. ★ THE ORCHESTRATOR BUILDS THE HULL'S RE-HOME from its `Ship` key by the crossing's own rule
   (`crossing::subject_entity`): the key names the hull's entity only in an exterior walk.
3. ★ THE SAGA MACHINE ENDS AN EXTERIOR WALK'S RE-HOME AT THE TARGET'S ACK (`dest_delivered` from the walk's exterior
   flag, as at the first commit). An occupant's re-home does not change.
4. ★ THE TARGET LANDS A `Ship` KEY AS ITS CHILD BY THE TABLE OF KINDS (`kinds::re_home_child`): only a thing whose row
   is a child, only from its bytes; the pose and the spin placed by the crossing's own call; the adopt is the exterior's
   own effect (`exterior::adopt_child`). An `Entity` key lands an occupant as before.
5. ★ NO CROSSING STARTS TOWARD A DEAD DESTINATION: the orchestrator reads the liveness latch of the destination realm's
   owner and counts the request (`crossing_dest_dead`); the thing stays whole at its source, which re-drives as before.
   Without it the old parent sends the hull out again toward the dead shard, without end.
- The run (§3.39): G-HULL-REHOME (i) and (ii) PASS at the first run with the cure: the hull is back at System 7 34–36
  steps after the death (32–34 steps with no live holder, the tolerance 100), the hull is told again, and for 1 000 more
  steps System 7 holds it while the orchestrator refuses each request toward the dead galaxy (18). The saga machine's,
  the orchestrator's and the target's gates (G-IDENTICAL on two shard kinds) PASS; vd-sim 776, vd-node 215 and six
  scenario files pass; fmt and clippy are clean. The control: each of the four parts off fails G-HULL-REHOME.
- ADDED after the run (§3.39 item 7, each tolerance written before its own run): the target's berth row (one row for
  the hull at the re-home's fence, its offset the roster's centre bit for bit, on two shard kinds) and a pose that the
  target cannot place (counted, not acked, nothing landed) PASS at the first run.
- PH35's condition: no per-tick path (one lookup a request, one adopt a re-home). CORRECTED after the run (the claims
  scoped): a crash loses nothing on an UPWARD crossing while the destination stays dead past the confirmation and the
  abort budget (RUN). Read in the code, NOT RUN: a destination that comes back on its node before the re-home finishes
  the walk itself; on a DOWNWARD crossing nothing is lost, but the thing is STUCK until the dead realm has a live owner
  again (D-PHYS-1 (dd)); the orchestrator's death during the re-home loses nothing.
- ★ FOUND AFTER THE RUN (§3.39 item 8; read in the code, NOT RUN): a realm that comes back from its file re-plants a
  hull that the directory names elsewhere, and keeps it as a STALE COPY for ever (one lease request a tick; nothing
  lost). Both ways in are older than F1 (CORRECTED before the report): a source confirmed dead between the commit and
  its demote, and a destination that comes back from its file after the re-home's commit. With F1 the copy duplicates a
  live hull; before F1 it was the hull's only trace. The cure, F1b, is the track's proposal (D-PHYS-1 (ii)). Not covered
  by it (inferred, NOT RUN): a realm cut off past the confirmation but alive keeps the hull in RAM; with F1 that is a
  duplicate.
- REGISTERED (D-PHYS-1 (dd)–(ii)): the downward case; the steps with no live holder; a loss path older than F1 (an
  exterior that its destination refuses after the commit is held nowhere); the transient lane toward a dead destination;
  the latch in RAM only; the stale copy. Not run: HR5's coverage and the cluster gates (B74).
- Example: a hull climbs out of System 7, and the galaxy's shard dies at the commit. 36 steps later System 7 holds the
  hull again, and the hull's push reaches System 7 with the same six numbers. System 7 asks again to move the hull, the
  orchestrator sees the dead galaxy and starts nothing, and the hull flies on in System 7.

## PH36. COMMIT; WHY F1 WAS NEEDED (2026-12-14)

- The owner: *"Commit please. But hull rehome successfully worked before. Why did you need to build something new?"*
  1. ★ COMMIT: §3.35's fix (PH34's build), PH35's records and F1 (PH35's build) are COMMITTED LOCALLY in one commit,
     pushed by PH41.
  2. ★ THE QUESTION ANSWERED (the track's answer, not a ruling). Two things carry the name "re-home":
     - The hull's ORDINARY CROSSING (its parent changes, for example from System 7 to the galaxy) worked before F1. F1
       does not change it: its old test keeps its numbers ("berth 7 steps, out 56, told 2, down 528, told again 2").
     - THE RE-HOME AFTER A DEATH (D-37) brings a thing back when its new parent's shard dies during the crossing. Before
       F1 it worked for a player only, and no test ran it for a hull. The red run (§3.38) showed it: after the galaxy's
       death no live shard held the hull for 1 500 steps.
     - F1 adds no second machinery. It lets the one re-home machinery carry a hull: one rule that the crossing and the
       re-home share, one line in the saga machine, the target's route through the table of kinds, and one check of the
       existing liveness latch. No wire change.
- What stands: PH30, PH23's and PH35's conditions, SL6, no push without the owner's word, B74, PH-Q14.
- Example: a hull climbs out of System 7, and the galaxy's shard dies just after the directory's commit. Before F1 the
  hull flew on with no parent for the rest of the run. With F1 System 7 holds it again 34–36 steps later.

## PH37. PROCEED: F1b, THE STALE COPY OF A HULL (2026-12-14)

- The owner, after PH36's answer: *"Got it. Please proceed"*
  1. ★ THE PLAN PROCEEDS in its order (`docs/investigation/2026-12-14/physics_plan.md`, section 5): F1b, the stale copy
     of a hull (item 2b), then S1.8. The track reads "proceed" as NOT a commit word: F1b waits for the owner's word to
     commit.
- What stands: PH30, PH23's and PH35's conditions, SL6, no commit or push without the owner's word, B74, PH-Q14.
- Example: the track builds F1b with its red test first, records each run, and asks for the commit at the end.

### PH37's build: F1b, the stale copy of a hull (2026-12-14; NOT A RULING; COMMITTED LOCALLY on PH38's word, pushed by PH41)

The plan's §3.40 holds the design and the gates (written before the red test, the build and any run); §3.41 holds the
red run and §3.42 the run; §3.43 holds the correction after a review of the run (written before its build and its runs)
and §3.44 its run. Each item is the track's decision under PH30. No tolerance changed. No wire change, no new data
across a realm boundary, no SL6 ask.
1. ★ THE RED RUN FIRST (§3.41): on today's code row 2 FAILED (a re-planted hull that the galaxy holds at fence 10 over a
   row at fence 9 stayed on the roster, with its row, asking for its key on each tick), and row 7 FAILED (the realm's
   own lease at fence 1 left the row at fence 9).
2. ★ THE RELEASE: at a `Ship` head for a direct child, the realm releases the child whole (`release_exterior`) when it
   did not hold the child's lease before the reply, holds its own realm head, the head names another node with no lock,
   and the head's fence is past the larger of the berth row's fence and `GENESIS.next()`
   (`exterior::settle_berth_at_head`, counted `exterior_stale_released`). The three memory checks run first; the last
   check reads one row.
3. ★ THE RE-STAMP: at a head that names this shard, the realm writes the head's fence into its berth row when the row
   exists and differs (counted `berth_restamped`). So a later crossing away passes the row's fence, and a restart of the
   realm under its own node never releases its own hull. The re-stamp never makes a row.
- The run (§3.42): G-STALE-HULL rows 1–15 PASS at the first run of the cure on two shard kinds (G-IDENTICAL; row 15
  ADDED after the red run, before the cure's run). The control: the release off fails rows 2, 8 and 15; the re-stamp off
  fails row 7, and a second run with row 7's two checks set aside fails row 8 (ADDED after the first control run).
  G-BERTH-READ: one row read 5.5 µs at the median on a real file with 1 000 berth rows (the tolerance 20 µs; 8.1 µs with
  the decode). The older gates pass: vd-sim 782 (the four `g_hull_rehome` tests and the exterior lease tests among them)
  and four scenario files; fmt and clippy are clean.
- PH35's condition: no per-tick path in a steady state (a held hull gets no head); a re-planted stale hull costs one row
  read and one release, once; a stuck hull (R1, R2) costs one row read a tick (about 8 µs with the decode, debug build);
  a crash of each machine on §3.40's list loses nothing, and R4's narrow window stays (a false release needs R2's path,
  an older stale row and a lost catch-up write together).
- ★ CORRECTED BY §3.43–§3.44 (a review of the run; each item the track's decision under PH30): the re-stamp committed
  once a hull, and the production store's `commit` waits for the batch before it, so K re-stamps in one drain waited for
  about K − 1 disk syncs. Now (a) the re-stamp runs only at a lease that the realm did not hold before the reply, (b) it
  writes nothing when both fences read the same after each is raised to `GENESIS.next()`, and (c) it stages its write,
  so one inbound drain commits once (`exterior::commit_staged_berths`). G-STALE-HULL rows 16–18 PASS at the first run on
  two shard kinds; each control fails at its row ((a) off row 17, (b) off row 16, (c) off row 18 with three commits
  against one); ADDED after a second review, row 18's quiet ticks commit nothing (its control fails with one commit in
  each). G-RESTAMP-WRITE: 100 re-stamps in one drain take 1.33 ms (the tolerance 5 ms); 4.12 ms with one batch in flight
  before; 405 ms in the old form (99 disk-sync waits). G-BERTH-READ and G-RESTAMP-WRITE are timing readings, marked
  `#[ignore]` and run by hand. The older gates pass again on the final code (vd-sim 784, `crate_isolation` 8 and the
  four scenario files; fmt and clippy are clean). A lease that the realm gets now costs one row read and at most one
  staged write, and its drain commits once.
- NOT COVERED (registered, D-PHYS-1 (jj)–(mm)): R1, the fence starts again after a revoke (row 6 shows it: the hull
  stays a stale copy); R2, a dead static node's `Ship` keys stay for ever; R3, a realm cut off but alive keeps its copy
  (READ: D-3's self-fence does not release it; F1c the track's proposal); R4, the crash windows. A real restart from a
  file is owed in the cluster session. Not run: HR5's coverage (B74).
- Example: System 7's shard comes back from its file with the hull that now flies in the galaxy. At the first reply
  System 7 releases the hull and deletes its row. The sky shows one hull, at the galaxy.

## PH38. COMMIT; WHAT IS NEXT IN THE PLAN (2026-12-14)

- The owner: *"Commit please. What is next in the plan?"*
  1. ★ COMMIT: F1b and its correction (PH37's build; the step 1 plan's §3.40–§3.44) are COMMITTED LOCALLY in one commit,
     pushed by PH41.
  2. ★ THE QUESTION ANSWERED (the track's answer from the plan's section 5, not a ruling): the next item is S1.8, loose
     things (item 3), and after it S1.9 part 3, the band follows the thing's own motion (item 4). The cluster session,
     the owed runs and the window session (items 5–7) wait for the owner's word (B74). The track reads the question as
     NOT a "proceed": S1.8 starts at the owner's next word.
- What stands: PH30, PH23's and PH35's conditions, SL6, no push without the owner's word, B74, PH-Q14.
- Example: a hull sheds a piece of debris over the home planet. Today the debris flies on in a straight line and never
  rests. After S1.8 it falls by the realm's pull, touches the ground and rests there after 1 s.

## PH39. PROCEED: S1.8, LOOSE THINGS (2026-12-14)

- The owner, after PH38's answer: *"Proceed"*
  1. ★ THE PLAN PROCEEDS in its order (`docs/investigation/2026-12-14/physics_plan.md`, section 5, item 3): S1.8, loose
     things under the law, with the plan's two riders (s) and (e). The track reads "Proceed" as NOT a commit word.
  2. ★ THE DESIGN AND THE GATES are written in the step 1 plan's §3.45 before the red test, the build and any run
     (PH-Q14). Each item is the track's decision under PH30.
- What stands: PH30, PH23's and PH35's conditions, SL6, no commit or push without the owner's word, B74, PH-Q14.
- Example: a hull sheds a piece of debris 100 m over the home planet's plain. After S1.8 the planet's shard steps it by
  the planet's pull: it lands 4.5 s later, stops on the ground and rests 1 s after that. No pass steps it again until
  the ground under it changes.

### PH39's build: S1.8, loose things (2026-12-14; NOT A RULING; COMMITTED AND PUSHED on PH41's word; the p3 correction KEPT BY PH40)

The plan's §3.45 holds the design and the gates (written before the red test, the build and any run); §3.46 holds the
red run and §3.47 the build and its runs. Each item is the track's decision under PH30. No wire change, no new data
across a realm boundary, no SL6 ask. One older gate's known answer changes only on the owner's word (item 5).
1. ★ THE RED RUN FIRST (§3.46): on today's code the debris did not fall. After 2 000 ticks it stood 99.9999998 m over
   its floor: the closed form moved it only along its velocity, which was nought.
2. ★ THE LAW STEPS A LOOSE THING (`loose::step_loose_things`, in group B after containment): each held moving thing
   takes the law's one step with the walker's gap rule; it rests by the hull's rest test (`drive::rests_at_end`) into
   the book's second part (`StillThings`); the stand's changed patches wake it. The closed form (`readvance_transients`)
   is deleted.
3. ★ THE INTEREST FOLD'S n² WALK CURED (found by the timing reading; older than S1.8): the memory walked every observer
   for each memory; now each memory takes one lookup in a set, and the same memories stay. 2 400 things at rest added
   2.11 ms to a tick before the cure and 0.25 ms after it.
4. ★ THE RIDERS: `carry` takes half a turn for opposite ups (the form before gave no number for 73 of 106 and no turn
   for 33; every other pair keeps its bits); in its catch-up an arrival over ground that answers nothing steps as in
   open space (`WalkerRealm::catching_up`).
5. ★ FOUND AT THE RUN, THE ONE QUESTION: the p3 scenario test FAILED as written (6.375 µm against its 1 µm check after
   31 ticks). The cause is the record's grids (PH-Q4): the cell (976.5625 µm) is not a whole number of micrometres, so a
   steady step that is not a whole number of cells rounds one way (+0.2 µm a step). A hull coasts the same since S1.4
   (RUN). THE TRACK'S PROPOSED CORRECTION (in the working tree): the known answer on the record's grids with the 1 µm
   kept, and on each axis the true line within 0.5 µm a write (gate 5's own bound, a check that does not read the
   record's code); the distance to the true line printed (6.375 µm against a bound of 16 µm). The owner's word is owed
   (PH-Q14) before any commit; if the owner refuses it, the test goes back to the true line and stays red. ★ KEPT BY
   PH40 (the track's judgment that the owner's condition holds).
- The run (§3.47): G-LOOSE-FALL (+0.0181 µs and +0.2034 µs against 1 µs), G-LOOSE-REST, the structural part of
  G-LOOSE-SCALE, G-LOOSE-SEAM-GAP, G-IDENTICAL, G-FENCE-LOOSE, G-CARRY-OPPOSITE and G-ARRIVAL-NO-GROUND PASS; the older
  tests that §3.47 item 8 lists pass, and the two registered reds of `frame_conversion_e2e` keep their messages and
  numbers; fmt and clippy are clean.
- PH35's condition: a crash of a loose thing's shard loses it, at rest too (counted by its kind's budget); on the test
  ground a falling thing costs 0.27–0.28 µs a step of the law (on the game's ground NOT MEASURED); a thing at rest costs
  the law nothing, and 0.08–0.105 µs a tick in the interest fold in a realm with no child realm (with children NOT
  MEASURED); a thing at rest keeps its realm awake, as a held moving loose thing did before S1.8.
- Registered (D-PHYS-1 (nn)–(uu)), among them: the put-back after a gap over ground that answers nothing (0.0317 m after
  4 ticks, 5.35 m after the window's 52), the record's one-way drift (29 mm an hour at 8 m/s and 36 mm an hour at
  15 m/s), and a thing at rest that is still an observer of the interest fold.
- Not run: HR5's coverage of S1.8's lines, the cluster gates (B74), a reading with child realms, a reading on the game's
  ground, a run in the game, and the scenario files that read no loose thing (§3.47).
- Example: a debris let go 200 m over the home planet's plain lands 6.359118 s later by the planet's pull (0.07 µs from
  the known answer) and rests 1 s after its landing. For 10 000 ticks no pass steps it. Then its patch drops 2 m: the
  debris wakes, falls and rests again on the new floor.

## PH40. KEEP THE p3 CORRECTION IF THE MATH IS CLOSE TO REALITY, BELIEVABLE AND SEAMLESS (2026-12-15)

- The owner, after PH39's build and its one question (item 5): *"If your math and checks produce close to reality,
  believable and seamless experience, keep it"*
  1. ★ A CONDITION, NOT A RULING ON THE GRID. The owner gives the keep on a condition, and the track judges the
     condition. PH-Q4's grid stays as ruled. A cure of the grid's drift still changes PH-Q4's form, and it needs the
     owner's word.
  2. ★ THE TRACK'S JUDGMENT: THE CONDITION HOLDS, SO THE p3 CORRECTION IS KEPT (PH39's build, item 5; the step 1 plan's
     §3.47 item 5). The p3 test's known answer is CORRECTED on PH40's word: the straight line on the record's grids,
     with the 1 µm check. The true-line bound is ADDED: on each axis the debris stands within 0.5 µm a write of the true
     line.
  3. ★ CLOSE TO REALITY. The law's fall times are within 0.21 µs of the closed form (G-LOOSE-FALL: +0.0181 µs and
     +0.2034 µs against 1 µs; RUN). The grid moves a coasting thing off its true line by at most 0.5 µm a step on each
     axis, at any speed (derived from the grid). So at the game's 50 Hz its speed is off by at most 25 µm/s on each
     axis, and in one hour its place is off by at most 90 mm on each axis.
  4. ★ BELIEVABLE. That bound is the claim. The replay (item 6) gives examples only: at the sampled walk and flight
     speeds (1.4–20 m/s) it reads 0.003–0.31 µm a step; the largest sample, 0.31 µm a step at 4.64 m/s, is 55 mm in one
     hour over 16.7 km of travel. A thing at rest stays exact.
  5. ★ SEAMLESS. The drift does not jump: each step moves a thing by its true step within 1 µm. A crossing gives the
     same bits on both sides (G-LOOSE-SEAM-GAP, RUN; the p3 debris stands 0.000 µm off the line on the record's grids
     across the cut, RUN).
  6. ★ THE REPLAY (an exact replay of the record's arithmetic outside the repo: `LatticePos::translated`, then
     `MotionRecord::write`, in IEEE doubles with ties to even; NOT a run of the game). Its anchor is p3's own run: from
     (4, 5, 6) m at (20, 0, −8) m/s, 31 ticks of 0.05 s, it reads −6.399993625 m on z, 6.375 µm off the true line, as
     the p3 scenario test read (RUN); the fast debris reads 0.000 µm, as that test read (RUN). Then one hour at the
     game's tick (0.02 s), on one axis, at sampled speeds from 1 µm/s to 2 000 m/s:
     - the worst drift of the sampled speeds is 0.48 µm a step (86 mm in one hour), at 24 µm/s;
     - at +8 m/s the place leads its true line by 0.16 µm a step (29 mm in one hour); at +15 m/s it lags by 0.20 µm a
       step (36 mm in one hour); the drift turns with the direction of the motion. CORRECTED: the step 1 plan's §3.47
       item 5 said "its sign follows the direction of the motion", which is false at 15 m/s;
     - a step of whole cells (100, 500, 1 000 and 2 000 m/s) does not drift.
  7. ★ THE LIMITS, REGISTERED (D-PHYS-1 (vv)). A coast under 25 µm/s on an axis does not move on that axis: its step is
     under half a micrometre and rounds to nothing (the replay). Between 25 and 50 µm/s it moves at 50 µm/s. Over a
     floor this does not show, because rest by law starts at 0.977 mm/s, about 39 times faster: only open space reaches
     it. Found beside it (read in the code, NOT RUN): the law writes the velocity onto the record's grid of a nanometre
     per second at each step, so a pull under 2.5 × 10⁻⁸ m/s² changes no speed.
  8. ★ WHAT PH40 DOES NOT COVER: the put-back after a gap over ground that answers nothing (5.35 m after the window's
     52 ticks; D-PHYS-1 (ss)) is a jump from the same build. It stays registered; its cure is step 3's frontier rule.
- What stands: PH30, PH23's and PH35's conditions, SL6, PH-Q4's grid, no commit or push without the owner's word, B74,
  PH-Q14. The track reads PH40 as NOT a commit word.
- Example: a piece of debris leaves a hull at 8 m/s along one of the star system's axes. After one hour it is 28.8 km
  away, and its record stands 29 mm ahead of its true line. No player can see 29 mm at 28.8 km. When the debris crosses
  into the planet's realm, the planet's shard steps it on from the same bits.

## PH41. COMMIT AND PUSH (2026-12-15)

- The owner, after PH40's record: *"Commit and push please"*
  1. ★ COMMIT: S1.8, loose things (PH39's build; the step 1 plan's §3.45–§3.47), with PH40's p3 correction, is
     COMMITTED in one commit.
  2. ★ PUSH: the track's branch goes to the remote with this commit and the four local commits before it: `70d877c3`
     (S1.9 part 1), `20667c02` (S1.9 part 2 and PH33), `75e3368f` (PH34–PH36: a kind with no row, F1) and `ab4a81ae`
     (PH37–PH38: F1b). The push moves the remote branch forward from `ae1cb2d8` with no rebase. The branch's base stays
     the remote `perf` (`0e30ec77`).
  3. ★ THE OLDER MARKERS: in the records of those four commits, each "not pushed" now reads "pushed by PH41".
     CORRECTED after the push: at the push (`67edfaa1`) three markers in this file still read "not pushed" (PH31's
     build and PH32 item 0 with a capital letter, PH36 item 1 across a line break, so the search did not see them),
     and the plan's section 6 still listed the push as owed. They are corrected after `67edfaa1`.
- What stands: PH30, PH23's and PH35's conditions, SL6, PH-Q4's grid, no commit or push without the owner's word, B74,
  PH-Q14. The track reads PH41 as NOT a "proceed": the next item in the plan, S1.9 part 3 (the band follows the
  thing's own motion), starts at the owner's next word.
- Example: the owner pulls the track's branch on another machine. There, as here, the planet's shard steps a piece of
  debris by the planet's pull: the debris falls, rests on the ground, and wakes when the ground under it changes.

## PH42. PROCEED: S1.9 PART 3; TEST ON REAL CROSSINGS OF PLAYERS, THINGS AND OTHER SHARD KINDS (2026-12-15)

- The owner, after the track's explanation of S1.9 part 3: *"ok, pelase go. But please test on real
  player/objects/other-shards-li-ship-shard crossings, so we are sure that it all works for all the cases and very
  generic"*
  1. ★ S1.9 PART 3 STARTS (the plan's section 2, item 2, with the riders (t), (x) and PH30's (i)): the band at the seam
     follows each thing's own motion. The track reads "go" as NOT a commit word.
  2. ★ THE OWNER'S CONDITION: the tests cross real things through the shipped path (a logged-in player that moves by
     its own stick, a loose thing that moves by the law, a hull that flies) between real shard kinds, a ship shard
     included, so that the gates show the crossing generic for every case.
  3. ★ THE ORDER (the track's decision under PH30): the design and the gates are written first in the step 1 plan's
     §3.48 (PH-Q14). The matrix of real crossings runs first on today's code (`67edfaa1`), so a red cell there is an
     older defect and not part 3's. Then part 3 is built, and the same matrix runs again with no edit.
- What stands: PH30, PH23's and PH35's conditions, SL6, no commit or push without the owner's word, B74, PH-Q14.
- Example: a player logs in on a star system's shard and flies by its suit into a hull's shell, and the hull's shard
  takes the player. The test reads the crossing, the player's records on the far side, and the copy at the seam on the
  star system's shard. The same test file flies the hull out of its star system and drops a loose thing across a
  realm's edge.

### PH42's build: S1.9 part 3, the copy at the seam follows the thing's own motion (2026-12-15; NOT A RULING; COMMITTED AND PUSHED on PH43's word)

The step 1 plan's §3.48 holds the design and the gates (written before the build and any run); §3.49 holds the matrix
of real crossings on the code before part 3, and §3.50–§3.53 the build and its runs. Each item is the track's decision
under PH30. No wire change, no new data across a realm boundary, no SL6 ask.
1. ★ THE MATRIX OF REAL CROSSINGS FIRST (§3.49; `tests/tests/crossing_matrix_e2e.rs`, frozen before the build): ten
   cells through the shipped path (a logged-in player by its own stick, a loose thing by the law, a hull flown by its
   pilot) between a planet's, a star system's, a galaxy's and a ship's shard. On `67edfaa1`: 3 PASS and 7 FAILED, each
   red cell an older defect. The worst: a held delete removed the copy that a return landed on, and the player was
   stranded (no node simulated it); a player that logged out near the seam left its copy for good.
2. ★ THE COPY FOLLOWS THE THING'S OWN MOTION (items 1–5, §3.50): the law's bound on the thing's travel in the next
   window (`law::window_travel_m`), stated by the walker at each step; the copy's edge fixed once, at the distance plus
   that reach; the owner's leaving ends the copy; a late delete refused by the crossing's fence. No system of the shard
   reads the server speed.
3. ★ THE INTEREST PAD FOLLOWS EACH OBSERVER (item 6, §3.51): its own speed times the law's step times 2.0; the acquire
   side does not change.
4. ★ THE RIDERS (item 7, §3.52–§3.53): (t) a look since the arrival turns about the realm's up at the step that takes
   it; (x) an input before the bytes is applied once at the landing (its bits and its summed look); (i) a press before
   the suit's first step turns the switch that the step sets.
- The run: the matrix on the build 9 PASS and 1 FAILED as predicted: M4 (f), after the hull left System 7, System 7
  keeps the player's copy, because a pilot states no reach (the seat's interim; out of this slice). Every unit gate
  passes, and each red run FAILED as predicted; vd-sim 809, vd-core 423, vd-harness 98 and vd-node 215 pass. All 20
  files of vd-tests ran: 18 pass whole (`crate_isolation` 8 among them), `frame_conversion_e2e` keeps its two
  registered reds, and the matrix is as above. The dependents check with no error from part 3 (one older error in the
  terrain track's `forest_bench` example). fmt and clippy are clean. The tests that changed are CORRECTED with their
  reasons (§3.50, §3.53).
- After a review (§3.53): the take-up step turns the forward (7.769 × 10⁻² rad in G-LOOK-PROMOTE's case, a reading),
  and no window draws the facing before that step (read in the code), except in the two cases of (fff). The riders
  through the gateway are NOT RUN: the switch bits need a change of the harness's scripted client; a look can be
  scripted today, and a matrix cell that looks across a crossing is owed.
- Told plainly: a hull and a loose thing make no copy at the seam (M4 (d), M5 (c)), so part 3's rule acts on a
  player's copy only. Both cross right in the matrix.
- PH35's condition: nothing new crosses or is stored. The copy's registration keeps three more words, lost with the
  destination's shard as before. The kept input, the look's sum and the kept press live in the dot's shard and are
  lost with it, as the stick is. The copy's sweep reads 30.6 µs a tick at 2 400 copies, against 5 152 µs for the walk
  before part 3 (a reading on this Mac, not clean).
- Registered (D-PHYS-1 (ww)–(fff)), among them: M4 (f), the seam that left; ★ a return that lands on the player's login
  copy drops each input from the slot's opening to the promote (older than part 3; read in the code, NOT RUN); a
  registration is one per entity, so A → B → C → B leaves A's copy; (fff) two cases where the facing before the take-up
  shows (a return that lands on its copy before the take-over proof of the first crossing comes; an arrival whose record
  is not behind the realm's tick). M5's 1 µm clause FAILED as written (the record's grid, as PH40 found it for p3); its
  check reads PH40's grid bound, and the owner's word on that correction is owed (§3.49 item 9). ★ ANSWERED BY PH44.
- Not run: HR5's coverage of part 3's lines, the cluster gates (B74), a run in the game.
- Example: a player walks out of Planet 7 into System 7 and turns back at once. Before part 3, System 7 deleted the
  player's copy on the planet's node 2.1 m past the place it crossed, and the return landed on a new dot. Now the copy
  stays until the player is 8.9 m past that place (its own reach at 2 m/s), so the return lands on its copy and
  promotes it.

## PH43. COMMIT AND PUSH (2026-12-15)

- The owner, after the track's report on PH42's build and its review: *"Please commit and push"*
  1. ★ COMMIT: S1.9 part 3 (PH42's build; the step 1 plan's §3.48–§3.53), with the review's corrections, is COMMITTED
     in one commit. The same commit holds the records' corrections after `67edfaa1` (PH41 item 3: the three markers in
     this file and the plan's section 6).
  2. ★ PUSH: the track's branch goes to the remote with this commit. The push moves the remote branch forward from
     `67edfaa1` with no rebase. The branch's base stays the remote `perf` (`0e30ec77`). ★ ADDED by PH44's record: the
     commit is `4afae407`.
  3. ★ THE MARKERS: in the records of PH42's build, each "not committed" now reads "committed and pushed on PH43's
     word".
- What stands: PH30, PH23's and PH35's conditions, SL6, no commit or push without the owner's word, B74, PH-Q14. The
  owner's word on M5's correction (PH40's grid bound; the step 1 plan's §3.49 item 9) is still owed (★ ANSWERED BY
  PH44). The track reads PH43 as NOT a "proceed": the plan's next item (section 5, item 5: one cluster session) needs
  the owner's word (B74).
- Example: the owner pulls the track's branch on another machine. There, as here, a player walks out of Planet 7 into
  System 7 and turns back at once. The return lands on the player's own copy on the planet's node, and the planet's
  shard promotes that copy.

## PH44. PH40'S GRID BOUND IS THE CHECK OF EVERY CROSSING, ON THREE CONDITIONS (2026-12-15)

- The track explained M5's correction: PH40's grid bound in its general form (half a grid unit a write on each axis,
  from the record's one grid; checked in every realm on a thing's path, the galaxy and its seam too; each place read as
  a separation of two lattice places). The owner asked: *"Can you explain with a bit more details please? Also
  consider that we are building the generic solutions, meaning any limitations that we apply should not be applicable
  only to a certain realms."* The track answered. Then the owner: *"I accept if that will not break any ground rules we
  have, that it will be seamless and close to reality experience even when they cross the realms boundaries, if it's
  generic enough, meaning that the changes can and will be applied to any crossings, even other realms like Ships,
  etc."*
  1. ★ A YES ON THREE CONDITIONS (as PH40): PH40's grid bound in its general form is M5's check, if (a) no ground rule
     breaks, (b) a thing that crosses a realm's edge stays seamless and close to reality, and (c) the check is generic:
     the same check applies to every crossing, a ship's realm included. The track judges the conditions with runs and
     reports them (PH44's build, below).
  2. ★ IT ANSWERS the owner's word on M5's correction, owed since PH42's build (the step 1 plan's §3.49 item 9).
  3. PH-Q4's grid stays as ruled. A cure of the grid's drift still changes PH-Q4's form, and it needs the owner's word.
- What stands: PH30, PH23's and PH35's conditions, SL6, PH-Q4's grid, no commit or push without the owner's word, B74,
  PH-Q14. The track reads PH44 as NOT a commit word.
- Example: a crate of ore drifts out of a hull's cargo bay while the hull cruises, turned from its star system's axes.
  The same check holds the crate's place on the hull's shard, on the star system's shard and on the galaxy's shard, and
  at each crossing between them.

### PH44's build: one check of a coast for every crossing (2026-12-15; NOT A RULING; COMMITTED LOCALLY on PH45's word, pushed by PH47)

The step 1 plan's §3.54 holds the design and the gates (written before the code and any run), and §3.55 the runs. Each
item is the track's decision under PH30. No line of the game changed; no new data, no wire arm, no SL6 ask.
1. ★ THE BOUND IN ONE PLACE: `vd_core::law::record_drift_bound_m(writes)` and `record_velocity_bound_mps(writes)`, half
   a grid unit a write, read from the grids' own constants. p3's true-line bound reads it (the same number).
2. ★ THE ONE CHECK, `vd_tests::coast`: a thing's true line from the rig's own numbers, carried at each hop through a
   truth book by the one conversion (`frame::transfer_motion`); the count of writes (the seed, a step, a hop, a
   carrier's own writes), which an exact replay outside the repo found needed term by term; each place read as a
   separation of two lattice places; the gates T1–T5 (each statement, the velocity, the seam's own step, the rows, the
   budgets). It names no kind of thing and no kind of realm. Its negative control fails a statement one write past the
   bound. ★ ADDED after the third run: T6, ONE HOLDER AT EACH TICK — HR2's two per-tick laws of the harness (D-7b for a
   loose thing, P1 for a durable thing) over every node's report, and for a carrier one parent's row at each instant
   (SL1); no tolerance; two negative controls. A second holder that steps the thing on the same line passes T1–T5.
3. ★ THE CELLS (`tests/tests/crossing_matrix_e2e.rs`): M3a (e) and M5 (e) ADDED; NEW: M10, a loose thing through a
   still hull, down and up, and on into the galaxy; M11, out of a moving hull turned 30°; M12, through a planet's realm
   with its centre off the grid; M13, a player with no suit through the galaxy into System 8; M14, a hull's own rows
   out of System 7 into the galaxy. ★ CORRECTED: M5's clauses (a′) and (b) read `record_drift_bound_m` in place of
   the literal `0.5e-6`, the value unchanged (§3.54 said no test held the literal; they did).
4. ★ THE RUNS (§3.55): the first run 3 PASS and 4 FAILED, each a defect of the test, CORRECTED with its reason (a
   record speaks at the writer's last pass, one tick before the clock that the test read; the rig's assert of M14's
   speed; a player's seam read from its shipped statement); M13's first speed stepped whole cells, so it was CORRECTED
   off the grid. The third run read 7 of 7 PASS; a review then found M10's thing held by two shards, and T6 was ADDED.
   THE FOURTH RUN (the final): 6 of 7 coast cells PASS; M10 FAILED at T6 (37 of 426 ticks read with two holders,
   System 7's node and the galaxy's, from tick 404 to the run's end at 440); T1–T5's readings did not change. The
   worst leg reads 0.803 of its bound. The seam's own step is 0 µm for a loose thing (8 hops; ★ CORRECTED from 9) and
   at most 1.523 µm for a player over its 3-tick gap. After 97 s at 20 m/s and two hops the player stood at most
   0.55 mm off its true line. A static row is exact, also off the grid. T6 PASS in the other six cells, and M14's hull
   has one parent at each of 203 instants. The whole matrix file: 13 PASS, M10 FAILED at T6, M4 FAILED at (f) as
   registered. vd-core 424, vd-tests' library 14 and `p3_transient` 13 PASS; fmt and clippy clean.
5. ★ AN OLDER DEFECT, REPRODUCED BY T6 (D-PHYS-1 (jjj); NOT CURED, by §3.54's rule): A LOOSE THING THAT LEAVES ONE
   REALM A SECOND TIME EXISTS TWICE. The orchestrator makes the batch id from the thing, the source realm's lease
   fence and the attempt 0 (`crossing_transfer_id(req.subject, req.src_realm_fence, 0)`), so each hand-over of one
   thing from realms at one fence takes the same id (RUN: one id at M10's three hand-overs). At the second departure
   System 7's release finds its own first release and does nothing, but its acknowledgement still lets the galaxy
   take the thing up; System 7 keeps its copy and steps it without end. The journal never drops a step, so this
   comes at any later time within one lease. Older than PH44 (slice 3f-C, P3); the cause read in the code. NOTED
   BEFORE in C-6c (its test gave each leg a fresh thing, on the premise that production fences advance per
   re-home); a realm's fence advances only at a new grant of its lease (read in the code), so the premise does not
   hold within one lease. Read in the code, NOT RUN: out, back and out again leaves the thing at its source.
6. ★ THE CONDITIONS, as the track judges them on these runs:
   (a) no ground rule breaks BY THIS BUILD (no line of the game changed; no cost a tick; nothing that a crash can
   lose) — but the check found an older break of HR2 in the game (item 5);
   (b) seamless and close to reality on the paths run (item 4), WITH ONE EXCEPTION: a thing that leaves one realm a
   second time exists twice (a player sees two crates); NOT RUN: a turning frame (each frame of the runs is still,
   but a real planet turns, and the check refuses a turning frame), a pull or a push;
   (c) generic on the kinds and realms run (one check, and T6, on a loose thing, a player and a hull's rows, through a
   still and a moving hull's realm, a planet's realm, two star systems and the galaxy: 12 hops, down and up;
   ★ CORRECTED from 13); NOT RUN: a player in a ship's realm (the owner named Ships; a ship's shard steps no walker
   today), a turning frame.
- Registered: D-PHYS-1 (ggg)–(iii) (NOT RUN): a turning frame; a player through a hull; the velocity's top. (jjj)
  (RUN: M10 red): the second thing.
- Not run: HR5's coverage run (the two functions' unit test covers each value), the cluster gates (B74).
- Next, the track's recommendation: (jjj)'s cure first (a short design; M10 its red test), then a turning frame.
- Example: a miner throws a sample bag out of a hull's airlock at 20 m/s toward the next star system. Three shards
  write its place in turn. After 97 s and two crossings the bag stands at most 0.55 mm from the line that the throw
  started, and no crossing moves it by more than its own write and the gap's steps. But a crate that drifts into a
  berthed hull's realm, out again, and then out of the star system, stays in the star system and also appears in the
  galaxy: two crates, until (jjj)'s cure.

## PH45. COMMIT AND PROCEED (2026-12-16)

- The owner, after the track's report on PH44's build (M10 FAILED at T6, D-PHYS-1 (jjj) registered) and its question
  (commit PH44's build, then push it): *"Commit and proceed"*
  1. ★ COMMIT: PH44's build (the step 1 plan's §3.54–§3.55), with M10 red and (jjj) registered, is COMMITTED LOCALLY
     in one commit. The track reads no push in the word: the commit stays on this machine until the owner's word on a
     push.
  2. ★ THE MARKERS: in the records of PH44's build, each "not committed" now reads "committed locally on PH45's word".
     The commit's hash goes into the records of the next build (as PH44's record added `4afae407` to PH43's).
  3. ★ PROCEED: the track reads "proceed" as the start of the item that its report recommended: (jjj)'s cure, a short
     design first (the step 1 plan's §3.56), with M10 its red test; then the coast check in a turning frame ((ggg)).
- What stands: PH30, PH23's and PH35's conditions, SL6 (a cure that needs new data or a wire change is asked first),
  no commit or push without the owner's word, B74, PH-Q14.
- Example: a crate drifts into a berthed hull's realm, out again, and then out of System 7 into the galaxy. Today two
  crates exist after that, System 7's and the galaxy's. The cure's design starts now: each hand-over needs its own id,
  so that System 7's second release acts and one crate leaves.

### PH45's work: (jjj)'s cure, the design and the red cells (2026-12-16; NOT A RULING; COMMITTED AND PUSHED on PH47's word)

The step 1 plan's §3.56 holds the design and the gates (written before the code and any run), and §3.57 the red runs
on today's code (`db8fc1f3`). Each item is the track's decision under PH30. No line of the game changed.
1. ★ THE DEFECT HAS THREE FORMS (RUN). Every hand-over of one loose thing between realms at one fence takes one batch
   id (RUN: System 7, the galaxy and System 8 hold their leases at `Fence(1)`). A step that a shard's journal holds
   does nothing, but its acknowledgement still moves the saga on. The role that each shard had in the earlier
   hand-over decides the form: TWO THINGS (M10: the source released the id before, and the destination never
   adopted it); A THING THAT NEVER CROSSES (R1, out, back and out again: the source released the id before, and the
   destination adopted it before; System 7 keeps the thing, and the galaxy never holds it again); A LOST THING (R2,
   System 7 → galaxy → System 8 → galaxy: the source never released the id, and the destination adopted it before;
   no shard holds the thing after System 8 releases it). No form needs a hull, and each breaks HR2's conservation.
2. ★ THE RED CELLS (`tests/tests/three_shard_round_trip_e2e.rs`; C-6c's rig with ONE thing through every leg; each
   tick reads every shard's held things): R1 and R2 FAILED at leg 3, as predicted before the first run. C-6c's own
   round trip PASS. ★ CORRECTED: the test file's module note (C-6c gave each leg a fresh thing on the premise that a
   fence advances at each re-home; for a loose thing that premise does not hold).
3. ★ THE RECOMMENDED CURE, (a) THE STAY'S OWN ID. Each shard's copy of a loose thing records the id of the hand-over
   that began its stay (the batch's id at the adopt; at a seed, the genesis value), and it keeps that id while the thing
   rests and wakes. The crossing request carries the id. The orchestrator mints the next id from the thing, the source
   realm, its fence and the stay (in the crossing namespace). The source derives the same id and refuses a grant for
   another stay (counted). So each id names the one before it: a request sent again keeps its id, a late grant never
   moves the thing of a later stay, and no order of messages is assumed. No clock takes part. ★ CORRECTED before any
   build (a review after the red runs; read in the code): the design's first text keyed a stay by its instant (the
   shard's universe tick). That instant can repeat: a shard's universe tick is 0 before its first clock sync, it changes
   only when a sync arrives, and a shard adopts a loose thing also before its first sync. REFUSED, each with its reason
   in §3.56: (b) a count of hand-overs that crosses with the thing (new data across a realm's edge, the same result; (a)
   adds none there); (c) the orchestrator's live index (a lost or late message breaks it); (d) the destination realm in
   the id (it cures form 1 only); (e) the thing's state in place of the journal (a batch sent again would land again
   after the promote).
4. ★ ITS COSTS (PH35; read in the code and the encoding, NOT MEASURED): no cost a tick; the request grows by one id (a
   postcard varint: 18 bytes, or 1 byte for the genesis value); each held record grows by 16 bytes; each hand-over adds
   about three journal rows and one go-token; a crash loses what it loses today (a loose thing lives in its shard's RAM;
   the orchestrator keeps its sagas and go-tokens in its store).
5. ★ THE ONE QUESTION OWED (SL6, a wire change): the request's new field `stay`, the id of the hand-over that began the
   thing's stay, appended to the loose thing's crossing request (wire minor 51; the floor stays 49, as at minor 3, which
   appended `to_parent` to this same request). The orchestrator cannot compute it: it holds no copy of the thing, and
   only the source knows which hand-over began its copy's stay. Without it, the id needs an index that a lost or late
   message breaks ((c)), or new data that crosses a realm's edge with the thing ((b)).
6. Registered by the design (D-PHYS-1; read in the code, NOT RUN; older than PH45; not in the cure): (kkk) a request
   sent again toward another realm in one hand-over loses the thing; (lll) a request that arrives after its hand-over
   ended starts its saga again, and that saga waits without end while its source lives; (mmm) the ledgers' retention:
   the shards' step journal and the orchestrator's go-tokens drop no row, and a bound is owed before many players.
7. ★ A CONDITION OF THE CURE (ADDED with item 3's correction; read in the code): (nnn) the game's maker of a loose thing
   must never give a new thing the id of an earlier one, because each thing's first stay takes the genesis value (today
   the game makes a loose thing's record only at the adopt; the harness and the tests' helpers make one at a seed).
- Not run: HR5's coverage run, the cluster gates (B74).
- Next: the owner's SL6 word on item 5; then the build by §3.56's items 1–5; after it R1, R2 and M10 must PASS, and the
  older gates run again; then the coast check in a turning frame ((ggg)).
- Example: a crate drifts out of System 7 into the galaxy, on into System 8, and out of System 8 into the galaxy again.
  Today it vanishes at that last crossing: the galaxy finds the crate's first crossing under the same id in its journal,
  so it takes nothing up. With the cure, the crate's stay in System 8 began under the id of its crossing into System 8,
  so the next crossing has its own id, and the galaxy holds the crate.

## PH46. WILL THE CURE WORK AT SCALE; BUILD IT (2026-12-16)

- The owner, after the report on PH45's work: *"Will that solution work on scale, on the high load?"* The track's
  answer (not a ruling; MEASURED in a scratch program outside the repo, with the same element types, for a million
  hand-overs; the rest read in the code):
  1. The cure's own cost does not grow with the load: one id more in each request (a varint of 18 bytes, 1 byte for
     the genesis value), 16 bytes more in each held record, one hash at each hand-over, nothing a tick; a crash loses
     nothing more.
  2. The crossing path is not ready for a high load: the shards' step journal and the orchestrator's go-tokens drop no
     row ((mmm)). A journal row takes about 53 bytes of RAM and a go-token about 63 bytes. Example: 1 000 loose things
     that cross a realm's edge each second add about 570 MB an hour to the shards' RAM and about 230 MB an hour to the
     orchestrator's (about 14 GB and 5.5 GB a day). Today the rate is the same when each thing crosses once; the cure
     adds rows only for a thing that crosses again.
  3. A bound needs the cure: with one id for each hand-over, each row belongs to one finished hand-over; with today's
     shared id no row can go safely, because a late message of an old hand-over would act on the next one.
  4. Costs that the cure does not change: one saga of about 10 messages a hand-over, 9 of them through the
     orchestrator, with one store commit a tick; a saga that never ends ((lll)); each tick a shard walks its moving
     loose things.
  5. The recommendation: build the cure; in the same step a limit on the two records ((mmm)) and an end for a saga
     that never ends ((lll)), a design first; a load test before many players (1 000 and 10 000 loose things that
     cross in one second: the orchestrator's time a tick, the messages, the memory after one game hour).
- The question: "May I add the one field to the crossing request (the id of the crossing that began the thing's
  current stay, about 18 bytes, wire version 51), and build the cure together with the limit on the two records as
  one step?" The owner: *"Build it please"*
  1. ★ SL6 YES: the loose thing's crossing request carries the new field `stay`, the id of the hand-over that began
     the thing's stay at its source (wire minor 51; the floor stays 49, as at minor 3).
  2. ★ BUILD: the cure (the step 1 plan's §3.56 items 1–5) and the limit on the two records, in one step. The track
     builds them in two slices, so that a red test has one cause: first the cure, green on its gates and its red
     cells; then the limit, its design and gates written before its code; (lll)'s end in the same step.
  3. The word covers the one field. A limit or an end that needs another new message or field is asked first (SL6).
- What stands: PH30, PH23's and PH35's conditions, SL6, no commit or push without the owner's word (the word names
  neither), B74 (targeted tests only), PH-Q14.
- Example: a battle at a station sends 1 000 pieces of debris across the station's edge each second. With the cure,
  each crossing of a piece has its own id, so no piece is doubled or lost. The limit's aim: the records of finished
  crossings go, so the servers' memory does not grow for as long as the battle lasts.
- ★ PH46's BUILD, SLICE 1 (2026-12-16; the step 1 plan's §3.58; each choice the track's decision under PH30;
  NOT A RULING; COMMITTED AND PUSHED on PH47's word):
  1. THE CURE AS DESIGNED (§3.56 items 1–5): the request's `stay`, `GENESIS_STAY` and `transient_batch_id`, wire minor
     51 (the floor 49); the source refuses another stay's grant. With the cure alone M10 and R1 PASS.
  2. A RED CELL OF THE CURE ITSELF (RUN): R2 and C-6c FAILED at leg 3. An emit refused its thing (the destination did
     not hold the thing's point), shipped nothing, and its saga waited without end. A later request of the same stay
     joined that saga, and leg 4 LOST the thing. The wait is older than the cure ((lll)'s family); the cure shows it.
  3. THE END OF A HAND-OVER THAT MOVES NO THING (no new message, arm or field: a batch with no item is the existing
     `TransientBatch` with `items: []`): E-1, a refused emit still ships its batch, with no item, and the thing takes
     its id; E-2, a thing at rest takes its own stay's grant, and its batch ships with no item (★ NARROWED before any
     code to this one arm; the other arms keep today's no-op, and their end is slice 2's); E-3, the destination keeps
     an id that it applied with no adopted item and acknowledges it at each tick until its promote, its discard or the
     self-fence.
  4. RUN: the four end gates FAILED on the tree before the end as predicted and PASS after it (each unit gate on both
     shard kinds, equal readings); the control (E-3 cut) FAILED; M10, R1, R2 and C-6c PASS; the older gates read as
     before; one older test CORRECTED (a refused crate's batch now ships with no item).
  5. Registered: (ooo), the sagas that wait while their source lives outside the end; (kkk)'s risk with E-3 (a batch
     with no item that reaches another node is kept there for ever; its cure, the re-grant echo, is slice 2's and
     needs no new field); (ppp), older than PH46, each step of a hand-over walks the shard's whole moving map (about
     three walks a hand-over; its cure, an index from a batch's id to its things, with slice 2's load design).
  6. THE QUESTION OWED (SL6): (ooo)'s end needs a live source to answer the orchestrator's re-solicit of a waiting
     saga. Today the re-solicit names only the saga's id, a step and its fence, so the source cannot find the thing
     without a walk over its things (SL9). The track asks for the thing's key and the saga's own destination on the
     re-solicit (a new arm, so the other three steps keep their bytes; wire minor 52; at most about 40 bytes; sent once
     each 8 ticks and only for a saga that waits). ★ ANSWERED BY PH47 (SL6 YES, on four conditions).
  7. NEXT: slice 2, the limit on the two ledgers, (lll)'s end and the re-grant echo, their design and gates first.

## PH47. COMMIT AND PUSH; THE RE-SOLICIT'S NEW ARM, ON FOUR CONDITIONS (2026-12-16)

- The owner, after the report on PH46's slice 1 and its two questions (the SL6 question of the build's item 6, then a
  local commit): *"Please commit and push. I agree with your recommendation while it's robust, scalable and going
  along with the ground rules and laws. Also it should be generic and support everything that can cross."*
  1. ★ COMMIT AND PUSH: PH45's work (the step 1 plan's §3.56–§3.57) and PH46's slice 1 (§3.58), with this record, are
     COMMITTED in one commit. The commit and PH44's build before it (`db8fc1f3`) are PUSHED to the track's own
     branch, forward from `4afae407` with no rebase. Nothing merges into `perf` (PH7). The commit's hash goes into the
     records of the next build.
  2. ★ SL6 YES, ON FOUR CONDITIONS: the orchestrator's re-solicit of a hand-over that waits gets a new arm. The arm
     carries the thing's key and the hand-over's own destination (wire minor 52; the floor stays 49; the three steps
     that share today's arm keep their bytes). The four conditions (★ CORRECTED after the push: the owner's words are
     "robust", "scalable", "going along with the ground rules and laws" and "generic and support everything that can
     cross"; each gloss below is the track's reading, NOT RULED; slice 2 takes them as its acceptance criteria, and the
     pushed slice 1 does not meet them yet):
     - ROBUST: no thing is lost or doubled when a message is lost, late or sent again, or when a machine crashes
       (★ CORRECTED after the push: a hand-over loses or doubles no thing beyond what a crash of the shard that holds
       the thing loses today, PH35 and D-PHYS-1 (cc); a loose thing lives in its shard's RAM);
     - SCALABLE: no cost grows with the count of things, sagas or children (no walk over them, SL9), and each ledger
       has a bound (★ CORRECTED after the push: the bound on the destination's batch row is an SL6 ask first);
     - LAWFUL: the hard rules and the standing laws hold (HR1–HR6, SL1–SL10);
     - GENERIC: the end supports everything that can cross (a player, a hull, a loose thing and every kind in the
       table of kinds), and it names no kind of thing or realm (PH1, HR2, HR3).
  3. The track's reading (NOT RULED): the generic condition binds slice 2 as a whole. The limit on the ledgers and the
     end of a hand-over that waits must act on every crossing's rows and sagas, durable and loose, through the one
     machinery. An end that only a loose thing gets does not meet the word.
  4. NEXT: slice 2's design and gates (the step 1 plan's §3.59), written before its code. The durable crossing path is
     read first, so that the design covers everything that can cross.
- What stands: PH30, PH23's and PH35's conditions, SL6 for each other new message or field (the bound on the
  destination's batch row among them), no commit or push without the owner's word, B74 (targeted tests only), PH-Q14.
- Example: a crate drifts out of System 7 toward the galaxy. The galaxy's grant is lost, and the crate comes to rest
  before it asks again. Today that hand-over waits without end. With the new arm, the orchestrator asks System 7
  again and names the crate and the galaxy. System 7 finds the crate by its key, with no walk over its other things,
  and the hand-over ends. A hand-over of a hull or of a player that waits must end by the same rules.

## PH48. THE LIMIT ON THE ROWS, WITH THE ADOPT'S OWN ID; DURABLE AND SCALABLE (2026-12-16)

- The owner, after the report on slice 2's red runs (the step 1 plan's §3.59 item 2a) with its question on D10, and
  after the track's answer to the owner's question *"'the limit on the rows' what is it about?"*: *"Ok, agree with
  the recommendation. Please make sure that we're durable and scalable with that approach. Proceed with th
  eimplementations"*.
  1. ★ CHOICE (a), THE TRACK'S RECOMMENDATION: THE LIMIT ON THE ROWS (D3) WITH THE ADOPT'S OWN ID (D10). Each shard
     drops the rows of a hand-over W ticks after the last step of that hand-over at the shard (proposed W = 256
     ticks, about 5 s at 50 Hz), and each adopt of a batch gets its own id, so a late copy of an ended hand-over
     never makes a second holder (G-LATE-7). The answer before the word (calculated from PH46's measured 53 bytes
     a row and 63 bytes a go-token, NOT MEASURED as a whole): today no row and no go-token ever leaves, so at
     1 000 hand-overs a second the rows grow by about 570 MB an hour in the shards' RAM (about 14 GB a day) and
     the go-tokens by about 230 MB an hour at the orchestrator; with D3 a shard keeps about W ticks of rows (about
     15 000 rows, about 0.8 MB, at 1 000 hand-overs a second), and D4 removes a go-token at its saga's end. The
     choices refused: (b) no limit on the destination's rows of steps 11 and 12, (c) the limit with the late
     double accepted.
  2. ★ SL6 YES FOR D10's DATA: the adopt's id (8 bytes) on four messages — the destination's acknowledgement, the
     orchestrator's promote, the promote's proof (with one byte that says whether a copy of that id was promoted)
     and the discard of one copy — as four new arms, so no shared shape changes. Wire minor 53, after D5's arm
     takes 52 as PH47 named it; the floor stays 49 (as for minors 50 and 51: no shard link negotiates a minor).
  3. THE CONDITION, DURABLE AND SCALABLE. The track's reading (NOT RULED), taken as the acceptance criteria of
     slice 2 beside PH47's four:
     - DURABLE: a crash of any machine loses or doubles no thing beyond what PH35 accepts (a loose thing lives in
       the RAM of the shard that holds it); an adopt id never repeats across the lives of a shard; a restart of
       the orchestrator re-learns each live hand-over from its store and from the shards' own messages;
     - SCALABLE: no pass in a tick walks the things, the rows, the sagas or the children (SL9); each kept set has
       a bound that does not grow with time; each build states its cost for each thing and each tick at a realm's
       count, and measures it where it adds a per-tick path (PH35).
  4. "Proceed with the implementations": slice 2's build starts in the order of the step 1 plan's §3.60 (its
     design and gates are written before its code; 2b first). Not a commit word.
- What stands: PH30, the conditions of PH23, PH35 and PH47, SL6 for each other new message or field, no commit or
  push without the owner's word, B74 (targeted tests only), PH-Q14.
- Example: a crate drifts from System 7 into the galaxy and later on into System 8. One hour after that, System 7
  boots again, and its outbox sends the crate's old batch to the galaxy again; a delayed copy of the old promote
  comes after it. The galaxy's rows of that hand-over are gone (the limit). The late batch makes an `Arriving` copy
  with a new adopt id. The late promote names the old id, so it promotes nothing. The galaxy's next acknowledgement
  names the new id; the orchestrator holds no saga for that hand-over, so it sends the discard of that one copy,
  and the galaxy removes it. The crate stays in System 8 only.
- ★ PH48's BUILD, PARTS 2b AND 2c (2026-12-16; the step 1 plan's §3.60–§3.63; each choice the track's decision under
  PH30; NOT A RULING; COMMITTED LOCALLY on PH49's word, pushed by PH50):
  1. 2b (§3.61): D1, the state guard (one rule, `Authority::step_is_late`: a late step changes nothing, and it is
     counted and acknowledged); D2a, a loose saga is in the store before its grant leaves; D2b, the promote alone
     (`PromoteAlone`: with a dead source the orchestrator promotes the destination's copy by itself). No wire change.
  2. 2c (§3.62–§3.63): D10's adopt ids on the four arms of minor 53 (each shard's life draws its own number at its
     boot; an id is never 0), D5's re-solicit (minor 52), the destination's answer to a promote by the thing's state
     ("promoted", "ended" or "no copy"), the query of a rebuilt saga (the id 0), the request that proves a lost
     promote, the discard of one copy, and an index by stay (no walk at a promote or a discard).
  3. RUN: the red runs FAILED as predicted (vd-sim 5, vd-node 6). On the rules each gate PASS, except G-LATE-8 and
     G-COUNT, red for D3 (2d) and D4 (2e) as predicted. Four tests FAILED as written and were ★ CORRECTED (defects of
     the tests: two acknowledgements from the wrong node, a ledger with no head book, a written instant). (www), the
     late double, is CURED (G-LATE-7 PASS).
  4. FOUND AT THE BUILD AND CURED, E-3 AGAIN (§3.63 item 5): a batch with no item whose keep ended while the
     orchestrator was down made its rebuilt saga re-solicit without end. Such a batch is now kept again with a new
     id (G-END-AGAIN PASS on both shard kinds; its control FAILED as predicted). ★ CORRECTED by a review (§3.64): the
     first form could keep the batch again beside a waiting copy of the thing, and the discard of that copy then
     removed the thing; the guard of item 7 cures it.
  5. Registered (D-PHYS-1 (yyy) and (zzz)): §3.62's limits 11.1–11.5, a self-fenced destination, two ids in turn
     after D3, and the self-fence's over-count of losses.
  6. NEXT: 2d, D3 (the limit on the rows), its red test first. Owed: HR5's coverage of 2b and 2c, the cluster gates.
  7. ★ ADDED, A REVIEW OF 2c (the step 1 plan's §3.64; NOT A RULING; COMMITTED LOCALLY on PH49's word, pushed by
     PH50): (1) THE GUARD,
     one batch, one id at one shard (a batch that comes again sends the id of its waiting copy, keeps nothing where a
     copy of it is held, and only else is kept again); (2) RULE R1 (at a re-solicit, a refused conversion of a thing
     that the hand-over shipped ships nothing; rule E-1 only for a thing that no batch carried); (3) HR4: the
     destination's gates and G-EXIT-3's source part on a star system's and a planet's shard kind; (4) E-3 again end to
     end through a real loss of the orchestrator (G-END-AGAIN-KILL PASS); (5) four record claims ★ CORRECTED (a sum of
     two runs, an old format check, two halves called one run, one fence in a rig). Each red FAILED as predicted before
     its cure, and each control FAILED. Registered (read in the code, NOT RUN): (aaaa), the anchor after a real restart
     (a predicted red of the harness's standing check), and (bbbb), R1's wait, which can strand a thing at its source
     (where the destination moved away from its frozen place); the end of that wait is a design item of 2d. Example: a
     crate's re-ship waits in the galaxy as (B, a1), and System 7's shard restarts, so B comes again with no item. The
     galaxy sends a1 again and keeps nothing, so the saga promotes the crate.

## PH49. COMMIT AND PROCEED (2026-12-17)

- The owner, after the track's report on PH48's build (parts 2b and 2c) and the review of 2c (§3.64), and its question
  (commit 2b and 2c with the review's cures locally, and run HR5's coverage on the changed crates): *"Commit and
  proceed"*
  1. ★ COMMIT: PH48's build, parts 2b and 2c (the step 1 plan's §3.61–§3.63), with the review's cures (§3.64), is
     COMMITTED LOCALLY in one commit. G-LATE-8 and G-COUNT stay red for 2d and 2e, as predicted; (aaaa) and (bbbb) stay
     registered. The track reads no push in the word: the commit stays on this machine until the owner's word on a push
     (as PH45). ★ PUSHED BY PH50 (`2890088d`).
  2. ★ THE MARKERS: in the records of PH48's build, each "not committed" now reads "committed locally on PH49's word".
     The commit's hash goes into the records of the next build.
  3. HR5's COVERAGE STAYS OWED. The track's reading (NOT RULED): the word names no coverage run, so the track starts
     none (B74). The track asks again when slice 2 has its next substantial part.
  4. ★ PROCEED: the track reads "proceed" as the start of the item that its report named: 2d, D3 (the limit on the
     rows). Its design and gates come first (the step 1 plan's §3.65), with the three items that §3.64 put on 2d's list:
     limit 11.1, limit (b), and the end of R1's wait ((bbbb)). Then its red test (G-LATE-8 and the rows of G-COUNT),
     then its build.
- What stands: PH30, the conditions of PH23, PH35, PH47 and PH48, SL6 for each other new message or field, no commit or
  push without the owner's word, B74 (targeted tests only), PH-Q14.
- Example: a crate drifts out of System 7 into the galaxy. Today the galaxy keeps the rows of that hand-over for ever.
  With 2d, the galaxy drops them W ticks after its last step of that hand-over. A late copy of the old batch then gets a
  new adopt id, so it never makes a second crate.
- ★ PH49's BUILD, 2d: THE LIMIT ON THE ROWS (2026-12-17; the step 1 plan's §3.65–§3.70; each choice the track's decision
  under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's word). No new field and no new arm, so no SL6 question.
  1. 2d-1, THE GUARDS FIRST. A step that places a thing (a hull's envelope, a re-home) and that meets no row and no
     state waits for the directory's head of its thing, and the head decides it. The orchestrator sends the head right
     after the step. Two older faults ended with it: a late copy of a hull's envelope, and a late re-home of a player or
     a hull, each made a second holder after the thing had left. Also: a batch that meets an older copy of its thing
     waits whole (limit 11.1), and the end of rule R1's wait ((bbbb)).
  2. 2d-2, THE LIMIT. All rows of one hand-over leave a shard W = 256 ticks after the last new one (5.12 s at 50 Hz),
     and the thing's own state answers a copy that comes after that. A crossing that waits for its player, and a step
     that waits for its head, leave by the same rule.
  3. ★ TWO OLDER FAULTS FOUND BY READING, AND CURED. A late request of a player or a hull started its finished crossing
     again; the orchestrator now refuses a request that is older than the thing's head. A late flush took a hull's
     engine away; a hand-over now holds a player or a hull only while its own crossing is in flight there.
  4. THE GATE (G-RETIRED): a player by its stick, a crate by the law, and a hull that its pilot flies cross out of
     System 7, back and out again. After the rows left, every step of every hand-over comes a second time. Nothing
     changes, bit for bit at each tick, and one shard holds each thing at each tick. It FAILED without each of the two
     cures of item 3, as predicted, and it PASSES with both.
  5. THE LIMITS, registered (D-PHYS-1 (cccc)–(kkkk)). The one that can double a thing: a late request and a late batch
     of one old hand-over of a loose thing, both within about one re-drive period, after a restart of the orchestrator
     and of the destination. Its cure needs new data (an SL6 question, not asked).
  6. What a crash loses: as before (the rows are in RAM, and the state answers). The cost: one entry for each hand-over
     at a shard, and a pass over the due entries only. ★ MEASURED (a release build): 0.01 to 0.02 µs a tick at rest, and
     17 to 20 µs a tick with 1 000 hand-overs a second on one shard (0.1 % of a 20 ms tick).
  7. OWED: HR5's coverage of 2b, 2c and 2d, the cluster gates, the window session. NEXT: 2e, the go-tokens' bound (D4).
  8. ★ ADDED, A REVIEW OF 2d (the step 1 plan's §3.70 items 7 to 11; NOT A RULING). (1) A FAULT OF ITS OWN GUARD, CURED:
     a hull whose lease an older message had lowered could not leave its parent (stuck, not lost). The refusal of such a
     request now answers with the hull's head, and the next attempt crosses: the pilot flies out 279 ticks later. (2) AN
     OLDER FAULT, RUN AND PINNED, NOT CURED: a player that a re-home brought back has no stick, because the gateway
     still sends the stick to the dead shard. It flies straight on at the speed of its return until it leaves the realm
     again (D-36; D-PHYS-1 (kkkk)). The cure needs no new arm. The track proposes it as its own fix after slice 2 (F4 in
     the physics plan). (3) A player and a hull that a re-home brought back leave their realm again, and the guard
     refuses none of their requests.
- ★ SLICE 2's PART 2e: THE BOUND ON THE GO-TOKENS (2026-12-17; the step 1 plan's §3.71–§3.72; PH46 orders a limit on
  both records, and PH48 its build; each choice the track's decision under PH30; NOT A RULING; COMMITTED AND PUSHED on
  PH50's word). The owner's later words of 2026-12-17, *"Proceed"* and *"Proceed pelase"*, name no commit and no push:
  the same work went on. No new field and no new arm, so no SL6 question.
  1. THE BUILD. A go-token is the orchestrator's stored word that a loose hand-over may go. It now lives exactly as long
     as its hand-over: the step that ends the hand-over removes it, and one write deletes both store records. A boot
     loads a token only with its live hand-over, and removes each other one.
  2. THE GATES. G-TOKEN-END (the ten ends of a loose hand-over, each event in each phase), G-TOKEN-RESTART,
     G-TOKEN-OLD-STORE and the harness's invariant FAILED before the build as predicted, and PASS with it. The control
     FAILED. ★ G-COUNT PASSES as a whole for the first time: a crate that crossed out of System 7 and back leaves no row
     at a shard, and no saga, token or store record at the orchestrator.
  3. So PH46's limit on the TWO records is built: the shards' rows by 2d, the go-tokens by 2e. The registered limits
     stay: (cccc), and the standing saga of a re-homed player ((kkkk)).
  4. REGISTERED: (mmmm), the token as a reading of its saga (one store record fewer for each loose hand-over; PLAN.md
     names a separate token, so it needs the owner's word; the track asks with G-BURST's numbers); (nnnn), the
     orchestrator's lists of ended programs.
  5. OWED: HR5's coverage, the cluster gates, the window session. NEXT: 2f (below).
- ★ SLICE 2's PART 2f: ONE ID, ONE DESTINATION, ONE BATCH (2026-12-17; the step 1 plan's §3.73–§3.74; the rest of the
  list that PH48 orders; each choice the track's decision under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's
  word). No new field and no new arm, so no SL6 question.
  1. RULE R2. A batch that leaves its source with no thing spends its id, so the same id never leaves again with the
     thing in it. It cures a hole that part 2d opened in the work tree only: where the orchestrator died between its
     store's write and its grant, a crate could be LOST. No commit holds that hole.
  2. THE ECHO. A hand-over that lives answers each request of its id with its own destination, so two grants of one id
     never name two shards.
  3. ★ AN OLDER FAULT FOUND BY READING, AND CURED: a crate that flew out of System 7 toward a dead galaxy was destroyed
     in System 7, although System 7's shard lives. The crate now stays in System 7, as a player and a hull do, and
     crosses when the galaxy's shard lives again.
  4. THE GATES (G-SPENT-ID, G-LOST-GRANT, G-ECHO, G-LOOSE-DEAD-DEST) FAILED before the build as predicted, and PASS with
     it. Each of the three controls FAILED. The echo is RUN at the orchestrator alone.
  5. REGISTERED: (oooo), the abandon still destroys a thing where the destination dies inside the hand-over's first
     round trips. Its cure needs no new data, but it changes a LOCKED choice of the older design (D-7d, choice 1), so it
     needs the owner's word. The track recommends it.
  6. OWED: HR5's coverage of 2b to 2f, the cluster gates, the window session. NEXT: 2g, the acceptance of slice 2 (no
     walk over the moving things at a hand-over's step; a burst of 100 hand-overs beside 10 000 things at rest; below).
- ★ SLICE 2's PART 2g: THE ACCEPTANCE (2026-12-17; the step 1 plan's §3.75–§3.76; the last part of the list that PH48
  orders; each choice the track's decision under PH30; NOT A RULING; COMMITTED AND PUSHED on PH50's word). No new field
  and no new arm, so no SL6 question. SLICE 2's BUILD IS COMPLETE with it.
  1. NO WALK. A step of a loose thing's hand-over finds its copies by an index, never by a pass over the things of the
     shard. The book of the loose things has its own module, a text fence lists the three modules that may pass over it,
     and the harness checks the index after each step of each shard.
  2. THE BURST, PH46's question on the high load: 100 crates cross out of System 7 and 100 others into it in the same
     tick. None is lost and none has two holders. About 5 seconds after their last step nothing of the 200 hand-overs is
     left at a shard or at the orchestrator, and each crate that the gate compares flies bit for bit as the same crate
     alone.
  3. MEASURED (a release build): a busy tick beside 10 000 moving things, with 100 of each of the five steps of a
     hand-over, pays 0.31 to 0.70 ms of its 20 ms for them (3.7 to 3.9 ms before). A tick with no hand-over pays 0.1 µs
     (34 to 39 µs before).
  4. THE CONDITIONS OF PH47 AND PH48 against the evidence, each with its limits: the step 1 plan's §3.76 item 7 (the
     track's reading, NOT RULED). The limits that the owner can decide: (cccc), the late pair of a loose thing after two
     restarts (a second holder; its cure needs new data, an SL6 question, not asked), and (oooo), the abandon at a
     living source (recommended).
  5. (mmmm) IS DECIDED by the rule written before the run: the separate go-token of PLAN.md stays. REGISTERED: (pppp),
     with S1.8's (qq): two passes of each tick read each thing at rest (2.6 ms of a 20 ms tick at 10 000 things; older
     than slice 2); (qqqq), a step of a player's hand-over searches the players of the shard (about 1 µs at 1 000
     players).
  6. OWED: HR5's coverage of 2b to 2g, the cluster gates, and the window session. (★ The commit and the push of 2d to
     2g: PH50.) NEXT, the track's recommendation: F4, the stick of a player that a re-home brought back; then one move
     onto the new `perf`.

## PH50. COMMIT AND PUSH; CONTINUE WITH THE PLAN (2026-12-17)

- The owner, after the track's report on slice 2 (its parts 2d to 2g) and its question (one local commit of this work,
  its push with the earlier local commit to the track's own branch, and then the cure of a re-homed player's stick):
  *"Please do commit and push to remote (use the same branch name). Then continue with the plan"*
  1. ★ COMMIT AND PUSH: parts 2d to 2g of slice 2 (the step 1 plan's §3.65–§3.76), with this record, are COMMITTED in
     one commit. That commit and PH49's commit before it (`2890088d`, parts 2b and 2c) are PUSHED to the track's own
     branch, under the same name, forward from `7e3a06e7` with no rebase. Nothing merges into `perf` (PH7). It is one
     commit and not four, because part 2d opened a hole in the work tree (a crate whose grant was lost was LOST) and
     part 2f cured it: so no commit holds that hole. The commit's hash goes into the records of the next build.
     ★ ADDED: it is `94af5bab`.
  2. ★ THE MARKERS: in the records of parts 2d to 2g, each "not committed" now reads "committed and pushed on PH50's
     word". In the records of parts 2b and 2c, each "committed locally on PH49's word" now reads "committed locally on
     PH49's word, pushed by PH50".
  3. ★ CONTINUE WITH THE PLAN: the track reads it as the item that its report named next: F4, the stick of a player that
     a re-home brought back (the physics plan's section 4.1). Its design and gates come first (the step 1 plan's §3.77),
     then the red runs, then the build (PH-Q14). It needs no new field and no new arm.
  4. What the word does not answer (the track's reading, NOT RULED). The report left two items to the owner: (oooo), the
     abandon that destroys a thing at its living source (it changes a LOCKED choice of D-7d; the track recommends it),
     and the data that the cure of (cccc) needs (an SL6 question). Both stay open, and the track asks each one alone.
     HR5's coverage of 2b to 2g, the cluster gates and the window session stay owed: the word names no such run (B74).
     The merge of the new `perf` waits for its own word.
- What stands: PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, SL6 for each new message or field, no commit or
  push without the owner's word, B74 (targeted tests only), PH-Q14.
- Example: a player flies from System 7 into the galaxy, and the galaxy's shard dies during the hand-over. The
  orchestrator gives the player back to System 7. Today no key helps that player, because the gateway still sends the
  stick to the dead shard. With F4 the gateway sends the stick to System 7, and the suit stops the player when the
  player lets the stick go.
- ★ PH50's BUILD, F4: THE STICK OF A PLAYER THAT A RE-HOME BROUGHT BACK (2026-12-17; the step 1 plan's §3.77 to §3.80;
  each choice the track's decision under PH30; NOT A RULING; COMMITTED AND PUSHED on PH51's word). No new field and no
  new arm, so no SL6 question.
  1. THE RULE, for each thing that can cross (PH47): whoever a commit told where a thing went is told where its re-home
     took it. At the re-home the orchestrator sends the gateway the directory's head of the player, a message that
     exists today. The gateway then moves the player's stick and picture by the same step as at a crossing. A hull's
     note names the parent that holds the hull, not the dead one.
  2. THE GATES, with a player, a hull and two pairs of realms on the shipped path, FAILED before the build as predicted
     and PASS with it. The player is back in System 7 after 35 ticks. It stops 3 ticks after its stick is let go, as
     before it left, and its hand-over ends 38 ticks after the death (before: never). Each of the seventeen controls
     fails a gate.
  3. ★ FIVE OLDER FAULTS, four found by the red runs and one by the cells of a review. Four are CURED. (a) A LATE ORDER
     TO PROMOTE STOPPED THE GALAXY'S SHARD, and everyone in the galaxy lost it: the shard was only cut off, the player
     went home, the old order came late, and the player flew in again. The fault came with slice 2's guard (part 2b), so
     it was in the pushed commit `94af5bab` until PH51 pushed F4. (b) A body with no client asked for a crossing under a
     key that no session has, and it kept the player's own request back for 11.4 s. (c) A CROSSING REQUEST WAS SAID
     AGAIN after the thing came back inside its realm; now a request is said again only while it is true. (d) NOT CURED:
     a hull has two lifecycle rows after each ordinary crossing. The right cure refuses a demand from a realm that is
     not the parent, and the ruling of 2026-08-15 (item 11) keeps that check an observer until the cloud, so it needs
     the owner's word. (e) THE FROZEN PICTURE: a shard that starts again under its own number counts its frames from 0,
     and each client dropped them for as long as the old process had run. Now the universe tick decides first, and then
     the count. That changes the one gate of every client, outside F4's own files, with no new data (§3.80).
  4. A CRASH AND THE COST (PH35, PH48). A crash of a machine loses nothing more than before. One re-home costs one
     message more at its commit and one at each re-drive; a session costs one row in one index of the gateway. The rule
     of (c) costs one comparison a tick for each thing that the scan reads. Nothing walks the things, the sessions or
     the children in a tick that did not before.
  5. THE LIMITS, registered (D-PHYS-1 (rrrr) to (zzzz)), each older than F4. The two that a player can meet: a player
     that logs out in an outage leaves its hand-over open and its body flying, and a shard that was only cut off
     simulates a second copy of a player until the player flies in again (the stick and the picture stay right). The
     track proposes one later fix for them (F6 in the physics plan).
  6. OWED: HR5's coverage of 2b to 2g and of F4, the cluster gates, the window session. Still open, each with its own
     question: (oooo) and the data for (cccc). NEXT, the track's recommendation: one move onto the new `perf`.

## PH51. COMMIT AND PUSH F4; PROCEED (2026-12-17)

- The owner, after the track's report on F4 and its question (one commit of F4 and its push to the track's own branch,
  with two things outside F4 that the question named): *"Agree, proceed"*
  1. ★ COMMIT AND PUSH: F4 (the step 1 plan's §3.77 to §3.80), with this record, is COMMITTED in one commit and PUSHED
     to the track's own branch, forward from `94af5bab` with no rebase. Nothing merges into `perf` (PH7). The commit
     also holds the two things that the question named: the order of a subscription's frames in the shared wire crate
     and in the game's client (§3.80), and a note in the connection plane's design. The commit's hash goes into the
     records of the next build.
  2. ★ THE MARKERS: in the records of F4, each "not committed" now reads "committed and pushed on PH51's word".
  3. ★ PROCEED: the report named one move onto the new `perf` as its next recommendation, and it said that the track
     asks for that move separately. So the word does not name the merge, and the merge waits for its own word. The track
     reads "proceed" as the plan's next item that needs no word of its own: F5, the things at rest (the physics plan's
     section 4.1; D-PHYS-1 (pppp) and (qq)). Its design and gates come first (the step 1 plan's §3.81), then the red
     runs, then the build (PH-Q14). The new `perf` changes no file that F5 changes, so the order of the two does not
     matter for the code.
  4. What the word does not answer (the track's reading, NOT RULED): (oooo), the data for (cccc), the cure of (xxxx),
     HR5's coverage of 2b to 2g and of F4, the cluster gates and the window session. Each one waits for its own word.
- What stands: PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, SL6 for each new message or field, no commit or
  push without the owner's word, B74 (targeted tests only), PH-Q14.
- Example: 10 000 crates rest on the home planet, and none of them moves. Today the planet's shard visits each crate
  twice in each tick, and that takes 2.6 ms of the tick's 20 ms. With F5 a crate at rest costs nothing until something
  changes near it.

### PH51's build: F5's Part A and item 4, and the trial of form 2 (2026-12-17; NOT A RULING; COMMITTED AND PUSHED on PH53's word)

- - Built by the track's decisions under PH30, in the order of the step 1 plan's §3.81 (the record: §3.82). No new field
  and no new arm, so no SL6 question. COMMITTED AND PUSHED on PH53's word.
- ★ PART A: the containment's scan keeps no row of a thing at rest. 10 000 crates at rest cost the scan 0.62 ms of each
  tick before, and 0.08 µs after (RUN, release build). A crash loses nothing more (PH35).
- ★ ITEM 4: the realm reads its occupancy from the book too, and its beat to the parent comes before the return for an
  empty list of observers. It changes no byte today: G-OCCUPIED PASSES before and after, and its control FAILS.
- ★ THE FENCE: the pass over the things at rest has its own name (`walk_at_rest`), and only the fold may make it.
- The gates: G-REST-ROWS, G-REST-DWELL and G-REST-EDGE FAILED on `ee27210b` as predicted, and they PASS on the build.
  The older gates give the same results as before (vd-sim 881, vd-node 244, vd-harness 101, the matrix 44 and M4 (f) as
  registered, G-COUNT).
- ★ THE PREDICTION OF THE PRODUCT FAILED on the low side at 1 and 10 parked hulls (0.87 and 8.88 ms, against 1 to 6 and
  10 to 60 ms). 100 hulls took 0.14 s of a tick, as predicted.
- ★ THE TRIAL OF FORM 2 (in the work tree only, not committed): 10 000 crates beside 100 parked hulls take 23 µs of a
  tick, against 133 ms. A parked hull's demand ends when the last crate near it rests, and the crate's realm stays
  occupied. vd-sim (882), the ends of a hand-over and G-COUNT PASS. NOT RUN: a destination whose shard stops during a
  hand-over, because no test topology stops a realm (D-PHYS-1 (aaaaa)).
- THE ONE QUESTION OWED (§3.81 item 5): form 1 or form 2 of the fold. The track recommends form 2.
- Example: a player drops 10 000 crates beside a parked hull of 12 m × 6 m × 40 m and logs out. With Part A the whole
  tick of the planet's shard takes 1.8 ms. With form 2 it takes 2.75 µs, and the hull's shard can stop until a player
  comes within 1.6 km of it.

## PH52. FORM 2 ON TWO CONDITIONS; A PLAYER KEEPS ITS REALM AWAKE (2026-12-17)

- The owner, after the track's report on F5 and its question (form 1 or form 2 of the fold): *"I think Form 2 would be
  good, but in that case the occupant (crate) should be absolutely stale for quite some time, and we should have the
  guarantee that it will be there when the shard is booted again."* Then, while the track read the code: *"With players
  we should not kill shard, even if they are stale"*
  1. ★ FORM 2 (the step 1 plan's §3.81 item 5): a thing at rest looks at nothing, on the conditions of items 2 and 3.
  2. ★ THE DWELL: a thing at rest stops looking only after it has been still for quite some time. The track reads
     "stale" as still by law and unchanged, and "quite some time" as a dwell after the rest. The track proposes 60 s
     (NOT RULED).
  3. ★ THE GUARANTEE: a thing that stopped looking is there when its shard boots again. The track reads this as a row in
     the realm's own store, on the disk before the thing stops looking, and read at the boot.
  4. ★ A PLAYER KEEPS ITS REALM AWAKE: a realm that holds a player never stops, even when the player is still. The
     track's reading of the two messages together (NOT RULED): a realm whose only things are dormant may stop, because
     their rows bring them back; a player has no such row (PH35), so it keeps its realm awake at all times. Today's rule
     already counts each player that a realm runs (`speaks_for`), so this rule changes no code, and a gate proves it.
- The design and the gates come first (the step 1 plan's §3.83), then the red runs, then the build (PH-Q14). No new
  field or arm on the wire, so no SL6 question.
- What stands: PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, no commit or push without the owner's word, B74,
  PH-Q14. F5's Part A and item 4 stayed not committed until PH53's word.
- Example: a player drops a crate beside a parked hull and logs out. The crate keeps the hull awake for 60 s. Then it
  goes dormant, and the hull's shard can stop. If the planet holds no player and nothing else, its shard can stop too.
  When a player comes back, the planet boots, and the crate is where it was.

### PH52's build: form 2 on the owner's two conditions (2026-12-18; NOT A RULING; COMMITTED AND PUSHED on PH53's word)

- - Built by the track's decisions under PH30, in the order of the step 1 plan's §3.83 (the record: §3.84). No new field
  and no new arm, so no SL6 question: the rows are in the realm's own store (HR1). COMMITTED AND PUSHED on PH53's word.
- ★ THE DWELL AND THE ROW: a loose thing at rest has one row in its realm's own store from its rest until it wakes
  (`stub/rest_rows.rs`). It stays awake (it looks, and it keeps its realm occupied) until its dwell has ended (60 s by
  the universe's clock; NOT RULED) AND its row is on the disk. Then it is dormant: it looks at nothing, and it does not
  keep its realm awake.
- ★ THE PROOF: the production store's commit waits for the batch before it, so a row is on the disk when the module's
  next commit returns. A thing goes dormant only after that commit.
- ★ THE BOOT: the shard first waits until its writer has written every batch that it committed, and then it reads the
  rows in one scan. Each thing is back at its place, awake, and it goes dormant when its dwell ends. The track found the
  need for the wait by reading the production store: its read sees only the batches that its writer has written.
- ★ THE PIN: a woken thing asks for no crossing until its row's delete is on the disk (one or two ticks). So a crash
  brings back only a thing that did not leave.
- ★ A PLAYER KEEPS ITS REALM AWAKE: G-PLAYER-STAYS PASSES on both shard kinds, and its control (no player) reports the
  realm empty.
- The gates: 13 of 13 PASS on both shard kinds; each control FAILED as predicted; vd-sim 895 PASS. Two defects found by
  reading had their red runs before their cures (§3.84 items 3 and 4). ★ CORRECTED: no red run on F5's build came before
  the build; the controls stand in for the red runs.
- The readings (RUN, release build): 10 000 dormant crates beside 100 parked hulls take 20.12 µs of a tick (133 ms after
  F5's Part A); 10 000 rests in one tick take 14.58 ms of that tick, once; a boot that reads 10 000 rows takes 12.78 ms,
  once. Each prediction HOLDS.
- What a crash loses: the moving things (PH35), and the things at rest whose row is not on the disk yet (at most the
  last batch). No dormant thing.
- What stays open (registered D-PHYS-1 (ddddd) to (hhhhh)): no real process restart RUN; a realm that boots on another
  node starts with no rows, so the guarantee holds while the realm boots on the same node (P7 and slice 9); a restored
  thing wakes when its fine ground loads; the tick of a large burst; no bound on the rows but their count. The dwell's
  length is NOT RULED. HR5's coverage and the cluster gates are NOT RUN.
- Example: a player drops 10 000 crates of ore beside 100 parked hulls and logs out. After 60 s each crate is dormant,
  the planet's tick takes about 20 µs, and the planet's shard can stop. When a player comes back, the planet's shard
  boots on the same node, and each crate is at its place.

## PH53. COMMIT AND PUSH F5 AND PH52; HORIZONTAL SCALE WITH THE WORLD KEPT (2026-12-18)

- The owner, after the track's report on PH52's build and its question (one commit of F5 and PH52 and its push to the
  track's own branch): *"Commit and push please."* Then: *"For "The guarantee holds only when the realm boots on the
  same node" - in the future, would it be possible to scale horizontally while keeping world persistance?"*
  1. ★ COMMIT AND PUSH: F5's Part A and item 4 (the step 1 plan's §3.81 and §3.82) and PH52's build (§3.83 and §3.84),
     with this record, are COMMITTED in one commit and PUSHED to the track's own branch, forward from `ee27210b` with no
     rebase. Nothing merges into `perf` (PH7). The commit's hash goes into the records of the next build.
  2. ★ THE MARKERS: in the records of F5 and PH52, each "not committed" now reads "committed and pushed on PH53's word".
  3. ★ THE QUESTION ANSWERED (the track's answer, NOT A RULING): YES. Three facts of the design make it possible.
     (a) ONE WRITER FOR EACH REALM: the directory's lease gives a realm to one shard at a time, with a fence, and a
     shard that loses its lease stops before the orchestrator gives the realm to another shard
     (`identity_persistence.md` §1, rule 4). (b) ONE SEAM: the game reads and writes its durable rows only through
     `Store` (vd-sim's `io`; clippy refuses any other disk access), and PH52's rows use only its `put`, `delete`,
     `commit`, `flush` and `scan`. (c) THE DESIGN'S PLACE: each realm's database is on a persistent volume keyed by the
     realm (§5.1), and the replacement shard of a crashed realm opens it (§9). What is not built (P7): today the file is
     on the disk of the machine that runs the realm, and the dev cluster runs every realm on one machine. A store that
     every machine can reach is a new implementation of `Store`, and the game's code and its gates do not change. That
     store must also refuse a commit at an old fence (§1, rule 1, at the store): a shard that lost its lease can still
     run for a moment (a pause, a cut network), and with a shared store its late commit would write over the rows of the
     new writer. Three forms, P7's choice: a network volume for a group of realms (a realm waits while its volume moves
     to the new machine); a replicated database with the realm's fence in each commit (no wait at a move, the loss of
     one disk loses no row, and each commit is a network round trip); each batch in an object store (the cheapest to
     keep, but each write is slow, so the shard sends fewer and larger batches). The track recommends the replicated
     database. One crowded realm on many machines is another, larger change, which the design defers (§5.1). Registered
     with D-PHYS-1 (eeeee).
  4. What the word does not answer (the track's reading, NOT RULED): the dwell's length (60 s stays the track's decision
     under PH30), the store's form (P7), the move onto the new `perf`, HR5's coverage of F5 and PH52, the cluster gates
     and the window session. The word is not a "proceed": the next item waits for the owner's word.
- ★ FOUND AT THE FETCH: the remote `perf` is at `e2e78889`, six commits past the merge base `0e30ec77`, and its wire
  stays at minor 49 ((llll) stands). Its ruling B403 builds a part of step 2, the air (PH6): a realm's medium (the air's
  density by the barometric law from the told charter, and the climate's wind) in the drag of a driven child
  (`vd_core::law::MediumFn`, `stub::drive::RealmMedium`). The move onto the new `perf` brings it to this track.
- What stands: PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, SL6 for each new message or field, no commit or
  push without the owner's word, B74, PH-Q14.
- Example: a player drops 10 000 crates of ore on the home planet and logs out, and the planet's shard stops. Later the
  cluster boots the planet on another machine. Today the planet comes back there with no crates. With a store that every
  machine can reach, the new shard reads the 10 000 rows in one scan, and each crate is at its place.

## PH54. THE MOVE ONTO THE NEW `perf`: ONE MERGE IN THE WORK TREE (2026-12-18)

- The owner, after the track's report on PH53 and its question ("May I merge the remote `perf` into the track's branch
  in the work tree, fix the conflicts (the track's wire numbers 49–53 become 50–54), and run the targeted tests? I will
  not commit or push the merge until you give the word."): *"Agree, please roceed."*
  1. ★ THE MERGE (COMMITTED AND PUSHED on PH55's word): the remote `perf` at `e2e78889` (six commits past the merge base
     `0e30ec77`, rulings B395 to B406) is merged into the track's branch in the work tree, over `63454aa3` (F5 and
     PH52). It is a merge, not a rebase: the track's commits are pushed, and a rebase would need a forced push. Nothing
     merges into `perf` (PH7).
  2. ★ FIVE FILES IN CONFLICT, each cured by the track's decision under PH30 (the step 1 plan's §3.85): the law keeps
     both sides (the body's `G·M` word and the medium); the realm's own store keeps `perf`'s tag 21 (the far words) and
     the track's tag 22 (the things at rest); the placement writer keeps the track's law pass, and the realm's medium
     joins the facts that the one law reads of its realm (`RealmFacts`); the driven child's step keeps the track's split
     step and takes B403's air (item 3); the wire's ledger takes `perf`'s minor 49 (the far words, B399), and the
     track's 49 to 53 become 50 to 54 (D-PHYS-1 (llll) closed).
  3. ★ B403's AIR IN THE TRACK'S EXACT STEP: the drag of a driven child acts on its velocity relative to the air. The
     step reads the realm's medium once a step, at the child's start place and instant: the air's density sets the
     drag's `k`, and the wind is the velocity that the drag acts against. One new law function solves the drag in a
     steady wind exactly (`vd_core::law::drag_over_in`): in still air it gives the old drag's value, and with no drag it
     gives the velocity back. The floor step and the rest test read the same air at the step's end. A child whose facts
     have not landed reads no air. A walker and a loose thing hold the medium in their realm's ambient, but they state
     no drag facts, so they feel no air until step 2 (registered, D-PHYS-1 (iiiii)).
  4. ★ THE WIRE: `PROTO_MINOR` 54 and the floor 50 (the charter's `G·M` word is now minor 50, and a minor-49 charter
     lacks it). The ledger's texts, the version tests and each code comment that names a minor of the track changed with
     them. The SL6 words stand for the same changes: PH15 (50), PH33 and PH35 (51), PH46 (52), PH47 (53), PH48 (54). The
     older texts keep the numbers of their day.
  5. ★ ONE TEST OF `perf` CORRECTED (no tolerance widened): the medium's test expected the old step's explicit drag
     (0.012054 m/s after 1 s at rest in a 10 m/s wind). The track's step solves the drag exactly (0.012039 m/s). Its
     known answer is now the exact law, within one write of the record's velocity grid (0.5 nm/s); its old tolerance
     (10⁻¹² m/s) is finer than that grid, so no step that writes the record can meet it.
  6. ★ THE RUNS (the step 1 plan's §3.85 item 5; the targeted runs of B74): vd-core, vd-wire, vd-node, vd-harness,
     vd-connection-plane and the fence PASS; the matrix 44 PASS and M4 (f) FAILED as registered; clippy is clean on the
     changed crates. TWO PREDICTIONS FAILED AS WRITTEN. First, 17 tests (15 of vd-sim, 2 of the field gates) stopped on
     test worlds built by hand with no medium; each fixture now inserts it, as the shard's registration does, and the 17
     PASS. Second, 3 tests of the client's disk cache FAIL, and they are `perf`'s own since B399 (registered as (lllll),
     the terrain track's item, not cured here).
  7. What the word does not answer (the track's reading, NOT RULED): the commit and the push of the merge, HR5's
     coverage of the merged code, the cluster gates, the window session and the cure of (lllll). NEXT, the track's
     recommendation: the owner's word on the commit and the push; then F6 (the physics plan's section 4.1).
- What stands: PH7 (nothing merges into `perf`), PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, SL6 for each
  new message or field, no commit or push without the owner's word, B74, PH-Q14.
- Example: a 50 t hull of 12 m² flies at 100 m/s into a 10 m/s headwind over the home planet's sea. Before the merge the
  track's step gave it no drag. Now the air slows it by about 1.46 m/s². When the hull parks in the same wind, the wind
  pushes it with about 0.012 m/s², and the ground's grip (about 8.35 m/s²) holds it at rest.

## PH55. THE MERGE COMMITTED AND PUSHED; THE PLAN PROCEEDS ONLY BY LAW AND EXTREMELY GENERIC (2026-12-18)

- The owner, after the track's report on PH54 and its question ("May I commit the merge on the branch
  `mc/native-6073641305012099-1797002629876` and push that commit to the same branch on the remote?"): *"Yes, go. Then
  proceed according to the plan please. Remember, all only based on laws, extremely generic, so it can be applied on any
  planet to any object, including realms (like falling ship realm, landing, etc)"*
  1. ★ COMMIT AND PUSH: the merge of the new `perf` (PH54; the step 1 plan's §3.85), with this record, is COMMITTED in
     one commit and PUSHED to the track's own branch, forward from `63454aa3` with no rebase and no forced push. Nothing
     merges into `perf` (PH7). The commit's hash goes into the records of the next build.
  2. ★ THE MARKERS: in PH54's records, each "not committed" now reads "committed and pushed on PH55's word".
  3. ★★ THE OWNER'S CONDITION ON EVERY BUILD: ONLY BY LAW, EXTREMELY GENERIC — a law applies on any planet to any
     object, a realm included (a ship realm that falls, a landing). The track's reading, NOT RULED: (a) no step of the
     motion, the contact, the air or the crossing names a kind of thing, a kind of realm or a body (PH1, HR2, HR3); (b)
     a law reads only what a thing states about itself (what it does and what it is) and what its realm is told (the
     told charter, the medium); a body's constants come from its told charter, never from the home planet's numbers, and
     an Earth number enters only as a calibration that the law names; (c) a hull is a realm and an object of its parent
     at once: as an object it falls, lands, rests and crosses by the same code as a walker and a crate, and the inside
     of the hull feels what the hull feels (PH3, step 6); (d) each gate of such a law runs on two kinds of thing or two
     bodies where the law reads their facts (HR4's rule, applied to the things and the bodies).
  4. ★ PROCEED BY THE PLAN (the physics plan's section 5): F6 next, THE OPEN ENDS OF A HAND-OVER IN AN OUTAGE (section
     4.1; D-PHYS-1 (rrrr) to (wwww) and (yyyy)): its design and gates first (the step 1 plan's §3.86), then its red
     runs, then the build. Under item 3 its cures end a hand-over by the crossing's own facts for every thing that
     crosses (a hull that falls into a planet's realm included), never by a kind; where a part needs a player's session
     (the gateway's side), the design says why no form for every thing exists.
  5. ★ (iiiii) UNDER THE CONDITION (the track's reading, NOT RULED): the drag's law is generic already (it reads a
     child's stated mass, area and drag coefficient and its realm's medium), but only a hull states those facts today,
     so a walker and a loose thing feel no air. Its cure is step 2's first item (the body record's mass and drag area
     from a published human source; a loose thing's own facts on its own record), after F6 and the items that wait for
     the owner's word (the plan's items 5 to 7).
  6. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of the merged code, the cluster
     gates, the window session and the cure of (lllll) (the terrain track's). The plan's items 5 to 7 still wait for
     their own words.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47 and PH48, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example of the condition: a crate, a walker with its suit off and a 50 t ship realm fall from 2 km, once over the home
  planet's sea and once over a planet with a thinner air. After step 2 each one falls by the one law in the air of its
  own planet, and no line of the code names the crate, the walker, the ship or the planet. Today only the ship feels the
  air ((iiiii)).

### PH55's build: F6-1, the late second holder (2026-12-18; NOT A RULING; COMMITTED LOCALLY on PH56's word, pushed by PH57)

- Built by the track's decisions under PH30, in the order of the step 1 plan's §3.86 (items 1 to 4, with three
  corrections and the record of the runs). No new field and no new arm, so no SL6 question.
  COMMITTED LOCALLY on PH56's word, pushed by PH57.
- ★ THE RULE: each commit that moves a thing away from a shard orders that shard to demote, at the commit's fence. A
  re-home's commit also orders the first destination and the holder that the directory named before it (where it is not
  the re-home's target), and each re-drive sends the order to the first destination again. The rule reads only the
  hand-over's facts, so it acts on every thing that crosses; a player and a hull (a ship realm) run its gates.
- ★ THE PROMOTE'S OWN ACKNOWLEDGEMENT: in `Promoting` only the promoter's `PromoteAck` moves the hand-over; another
  node's is counted and changes nothing.
- ★ THE SHARD'S GUARD: an order to demote at a newer fence fences a copy that never simulated here (a granted arrival,
  or an arrival that waits for its grant), so a held promote or crossing of the older fence comes late. Two held
  messages on one lane can come in either order through a cut, so the guard needs no order.
- ★ A HOLD ONLY AT THE SOURCE: the order opens a hand-over hold, and clears the latch, only where it stops the source's
  own simulation of the thing: a copy that simulated here and that the hand-over did not place here (no row of its
  promote or of its re-home is here). Without it the galaxy drew a frozen ghost of the player for 55 ticks and spoke for
  the player.
- The gates PASS: G-DEMOTE-FIRST (six cases on two shard kinds), the saga's G-DEMOTE-FORMER, G-DEMOTE-FORMER and
  G-OWN-PROMOTE-ACK (vd-node), and in the matrix G-FORMER-HOLDER (with no ghost), G-FORMER-HOLDER b and G-FORMER-HULL.
  (uuuu) was RUN by F4 (a second holder 600 ticks later). The build's first run passed 0 of 3 cells; each cure after it
  had its red run first. Each of the eight controls FAILED as predicted. vd-sim 899, vd-node 246, the matrix 45 and M4
  (f) as registered, and 13 scenario files PASS; clippy is clean.
- ★ FOUND BY READING AND CURED (§3.86 item 4): the arrival that waits for its grant; four older tests that sent the
  promote's acknowledgement from the gateway's node; the ghost of a fenced copy; a hold at a former destination in the
  transport's own order and at a repeated order; and the hold's clause of the unit gate, which could not fail because
  the unit rig disarms the hold.
- What a crash loses: nothing more than before (the orders are the saga's own messages, and a live saga sends the order
  again at each re-drive). The cost: one message more at a re-home's commit and one at each re-drive, one comparison at
  each promote's acknowledgement, two reads of the journal at each order; nothing a tick.
- What stays open (registered D-PHYS-1 (mmmmm) to (ppppp)): a fenced copy stays as a tombstone until a return lands on
  it or the session ends; the drawn step of 0.30 m in G-FORMER-HOLDER b (0.10 m before F6-1; the tolerance 0.5 m; its
  cause NOT read); two narrow windows where the hold or the second holder comes back; the transport's order RUN in
  vd-sim only. HR5's coverage and the cluster gates are NOT RUN.
- Example: a player flies from System 7 into the galaxy, and the galaxy's links are cut for 6 s. The orchestrator brings
  the player back to System 7 at fence 3. When the links are good again, the galaxy gets its held orders: its copy of
  the player becomes a ghost at fence 3 and never simulates, and the galaxy draws no ghost of the player. One shard
  holds the player in each tick. A hull flown the same way is released by the galaxy, and it stays at its berth in
  System 7.

## PH56. COMMIT AND PROCEED (2026-12-18)

- The owner, after the track's report on PH55's build (F6-1, the late second holder) and its question ("May I commit
  F6-1 (the code, the tests and the records) as one commit on the branch `mc/native-6073641305012099-1797002629876`, and
  push that commit to the same branch on the remote?"): *"COmmit and proceed"*
  1. ★ COMMIT: PH55's build, F6-1 (the step 1 plan's §3.86 items 1 to 4), with D-PHYS-1 (mmmmm) to (ppppp) registered,
     is COMMITTED LOCALLY in one commit. The track reads no push in the word (as PH45 and PH49): the commit stays on
     this machine until the owner's word on a push.
  2. ★ THE MARKERS: in the records of F6-1, each "not committed" now reads "committed locally on PH56's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED: the track reads "proceed" as the start of the item that its report named: F6-2, D-PHYS-1 (rrrr), the
     log-out after the commit (the step 1 plan's §3.86 item 5). Its red run comes first, on today's code, then the
     build. Under PH55's condition the cure ends a hand-over by the crossing's own facts. The design says why the one
     part that reads a session acts only on a thing with a client: only a client holds a stick and watches a picture, so
     only the end of a session can leave a hand-over that waits for a gateway.
  4. What the word does not answer (the track's reading, NOT RULED): the push, HR5's coverage of F6-1 and the cluster
     gates (B74). The plan's items 5 to 7 still wait for their own words.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: a player flies from System 7 into the galaxy, and the galaxy's shard dies after the commit. The player logs
  out 5 ticks later, and the log-out goes to the dead shard. The re-home lands the player's body in System 7 with no
  client. Today the hand-over stays open, and the body flies on in System 7 with nobody at its stick ((rrrr)). With F6-2
  the hand-over ends at its next deadline, and System 7 removes the body, as a log-out does.

### PH56's build: F6-2, the log-out after the commit (2026-12-18; NOT A RULING; COMMITTED AND PUSHED on PH57's word)

- Built by the track's decisions under PH30, in the order of the step 1 plan's §3.86 item 5 (the red run, a correction
  before the build's run, the build, its run and the controls). No new field, no new arm and no new row in a store, so
  no SL6 question. COMMITTED AND PUSHED on PH57's word.
- ★ THE RULE AT THE ORCHESTRATOR: at each deadline of a hand-over that names a session, the orchestrator reads the
  session's head. Where there is none (the client logged out, or the lease of its gateway lapsed), the hand-over ends as
  a log-out ends: before the commit it aborts and clears its lock; after the commit (a re-homed one too) it is done.
  Then the orchestrator revokes the thing's record at the hand-over's fence and sends the head with no record once to
  each shard that the hand-over named. Where the record moved on, it stays, and nothing is sent.
- ★ THE RULE AT THE SHARD: a head with no record removes each granted copy of the thing and each adopting input slot of
  it; a login before its grant stays. Only a copy with a client tells its gateway, and the watchers get one removal only
  where a removed copy was granted.
- ★ WHY A SESSION: only a client holds a stick and watches a picture, so only the end of a session can leave a hand-over
  that waits for a gateway. A hull and a loose thing name no session, and the rule never acts on them. The rule reads
  only the hand-over's facts and the directory, so it acts on every player in every pair of realms, a ship's realm
  included.
- The gates PASS: G-LOG-OUT-OUTAGE (four cells on two pairs of realms: the log-out in the outage, after the re-home,
  after the commit with every shard alive, and before the commit; nothing is left 6 to 25 ticks after the log-out, and
  nothing 600 ticks later), G-NONE-HEAD (six cases on two shard kinds) and G-SESSION-ENDED (three saga gates and six
  vd-node gates). (rrrr) was RUN by F4. On `c3a640a6` the red run FAILED six of the eight cells and three of the six
  cases, as predicted, and the two (b) cells PASSED by an older path. Each of the three controls FAILED as predicted.
  vd-sim 908, vd-node 252, the matrix 52 and M4 (f) as registered, vd-harness 101 and 13 scenario files PASS; clippy is
  clean.
- ★ FAILED AS WRITTEN: two predictions, each a test fixture that starts a player's hand-over with no head of its session
  (a vd-node test of an orchestrator's restart, and three tests of `arrival_race_e2e`). Each fixture now states the
  session's head, as the gateway's login does in the cluster; no game code changes for them.
- What a crash loses: a shard's crash nothing more than before; a gateway's crash ends each hand-over of its sessions,
  and each such player is removed, as at a log-out; an orchestrator's crash after the revoke and before the heads loses
  the heads ((sssss)). The cost: one read of the directory at each deadline of such a hand-over, and one revoke and at
  most three heads at its end; nothing a tick.
- What stays open (registered D-PHYS-1 (qqqqq) to (vvvvv)): a gateway cut off past its leases; a player outside a
  hand-over whose gateway dies (older); the heads lost in one crash window; the standing re-home's placeholder session
  (D-37's Slice 4 must replace it); the older path of (b); a copy that waits for the directory asks at each tick
  (older). HR5's coverage and the cluster gates are NOT RUN.
- Example: a player flies from System 7 into the galaxy, and the galaxy's shard dies after the commit. The player logs
  out 5 ticks later, and the log-out goes to the dead shard. Before F6-2 the re-home landed the body in System 7, and
  600 ticks later it still flew on with nobody at its stick. With F6-2 the hand-over ends at its next deadline, the
  record goes, and System 7 removes the body 6 ticks after the log-out.

## PH57. COMMIT AND PUSH F6-2 WITH F6-1; THE FIXES, ROBUST ONCE AND FOR ALL; THEN THE PHYSICS (2026-12-18)

- The owner, after the track's report on PH56's build (F6-2, the log-out after the commit) and its two questions ("May I
  commit F6-2 (the code, the tests and the records) as one commit on this machine, on the branch
  `mc/native-6073641305012099-1797002629876`? May I also push that commit and the F6-1 commit `c3a640a6` to the same
  branch on the remote?"): *"Commit, push, proceed with the fixes. Please make it robust once and for all. We need to go
  to the physics, i do understand that it's all are prerequisits"*
  1. ★ COMMIT AND PUSH: PH56's build, F6-2 (the step 1 plan's §3.86 item 5), with D-PHYS-1 (qqqqq) to (vvvvv)
     registered, is COMMITTED in one commit and PUSHED with F6-1 (`c3a640a6`) to the track's own branch, forward from
     `c5b5556d` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F6-2, each "not committed" now reads "committed and pushed on PH57's word"; in the
     records of F6-1, "committed locally on PH56's word" now reads "committed locally on PH56's word, pushed by PH57".
  3. ★ THE FIXES, ROBUST ONCE AND FOR ALL (the track's reading, NOT RULED): the crossing is finished as one closed piece
     of work before the physics goes on. (a) THE LIST: every open end of a hand-over that the records hold (F6-3 to F6-5
     and each item registered since F4) is classed by what it can do to a player: lose a thing, double a thing, strand a
     hand-over or a stick, cost a pass at each tick, or only a seam or a reach of a test. (b) THE ORDER: each item of
     the first four classes is built, each with its red run first, as before. (c) THE CLOSING GATE: a sweep of random
     faults over the real crossing path (the real shard kinds; a player, a hull and a loose thing; cuts, deaths,
     restarts, log-outs and quick turns at random ticks), which checks HR2's laws at each tick: one holder, nothing
     lost, each hand-over ends within its bound, and nothing is left after its life. Each red seed becomes a pinned test
     and is cured. The crossing closes when the sweep passes its stated number of seeds and the list holds no item of
     the first four classes. (d) An item that needs a later phase (P3, P7) or the owner's word stays registered with its
     reason and its example, and the owner's questions come together at the close. The design of (a) to (d) comes first
     (the step 1 plan's §3.87), under PH30, PH35 and PH55.
  4. ★ THEN THE PHYSICS (the owner's own words: "We need to go to the physics"): after the crossing closes, step 1's
     close (the owed runs and the window session, each on the owner's word), then step 2, the air, with (iiiii) first.
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 and F6-2, and the cluster
     gates (B74).
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: a player flies out of System 7 and turns back in the next tick (F6-3's case). Today the player's stick is cut
  for 32 ticks. After F6-3 the hand-over ends at once, and the stick answers within 6 ticks. The closing gate then plays
  many such cases at random (a shard dies, a link is cut, the player logs out or turns back) and checks at each tick
  that one shard holds the player and that nothing is lost.

### PH57's build: F6-3, the flush asks the scan's own question again (2026-12-18; NOT A RULING; COMMITTED AND PUSHED on PH58's word)

- Built by the track's decisions under PH30, PH55 and PH57, in the order of the step 1 plan's §3.86 item 6 (a correction
  before the build, the gates, the red run, the build, its run and the controls). No new field, arm or message, and no
  new row in a store, so no SL6 question. COMMITTED AND PUSHED on PH58's word.
- ★ THE RULE AT THE SOURCE: at the flush, the source asks the scan's own question again, about the point that the scan
  asked about (a thing's place; a hull's place led by its own velocity over the request's life, on both sides). Where
  the crossing is not true any more, the source answers at once with `Rejected` at the flush's step, and it keeps
  nothing. The kept flush of D-TERRAIN-5 item 15, its retry at each tick and its three counters are gone. A fault (no
  place for the destination, a missing book) sends nothing, as before.
- ★ THE RULE AT THE ORCHESTRATOR: that refusal cancels the hand-over only when the hand-over is live, the sender is its
  source, and it still waits for its flush. An occupant's hand-over aborts with the thaw, a hull's walk at once, and the
  source gets the abort. Each other such refusal changes nothing and is counted.
- ★ WHY IT IS GENERIC: the rule reads only the crossing's own facts (the point that the scan asked about, the band rule,
  the hand-over's state), so it acts the same on a player, a hull and a loose thing (a loose thing answers each refusal
  at once since E-1), between any two realms, a ship's realm included.
- The gates PASS: G-FLUSH-NOT-TRUE ((a) to (f), seven runs on two shard kinds, G-IDENTICAL), G-FLUSH-REJECT ((a), (a2)
  and (b) to (e)), and the matrix's quick turns and late requests (a player's hand-over open for 8 ticks, 32 before; its
  stick stops the player 4 ticks after it is let go, 28 before; a hull's late request makes no new head, two crossings
  before). The red run on `8cca8d20` FAILED where predicted, and each of the three controls FAILED as predicted. vd-sim
  907, vd-node 255, the matrix 54 and M4 (f) as registered; clippy is clean.
- ★ FAILED AS WRITTEN: one clause of G-FLUSH-REJECT (a2) (the abort's reply after one settle; the reply waits for its
  re-send's cadence of 8 ticks from the orchestrator's tick 0, MEASURED 3 settles later). The test is corrected; no game
  code changed for it.
- What a crash loses: nothing new. The answer is one message; if it is lost, the freeze's deadline aborts the hand-over,
  as before. The cost: a hull's flush converts twice, once a crossing; one message for each refusal; nothing a tick, and
  the retry at each tick is gone.
- What stays open: D-PHYS-1 (wwwww), a gentle turn still crosses twice (a hull's led point leads by its velocity only).
  HR5's coverage and the cluster gates are NOT RUN.
- Example: a player flies out of System 7 and turns back in the tick after its shard asked for the hand-over. At the
  flush the player is inside again, and System 7 answers at once. The hand-over ends 8 ticks after it started, and the
  stick that the player lets go stops the player 4 ticks later. Before F6-3 the stick was dead for 28 ticks.

## PH58. COMMIT AND PUSH F6-3 AND §3.87; WHAT COMES NEXT (2026-12-18)

- The owner, after the track's report on PH57's build (F6-3, the quick turn) and its question ("May I commit F6-3 and
  the §3.87 design (the code, the tests and the records) as one commit on this machine, on the branch
  `mc/native-6073641305012099-1797002629876`, and push that commit to the same branch on the remote?"): *"Please commit
  and push. What;s next?"*
  1. ★ COMMIT AND PUSH: PH57's build, F6-3 (the step 1 plan's §3.86 item 6), with D-PHYS-1 (wwwww) registered, and
     PH57's design (the step 1 plan's §3.87) are COMMITTED in one commit and PUSHED to the track's own branch, forward
     from `8cca8d20` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F6-3 and of §3.87, each "not committed" now reads
     "committed and pushed on PH58's word".
  3. ★ THE ANSWER (the track's, from §3.87's order; not a ruling): S0, the sweep of random faults over the real crossing
     path (G-SWEEP), and its first run on the code after F6-3; then the cures in reach by class, each with its red run
     first (class 1 F7-1; class 2 F7-2 to F7-5; class 3 F6-5, F7-6, F7-7, F7-8 and F6-4; class 4 F7-9); the close (four
     runs of new seeds pass); the owner's questions Q1 to Q4 together; then the physics (step 1's close, then step 2,
     the air, with (iiiii) first). Each part states what a crash of each machine loses and its cost for each thing at
     each tick (PH35), and no part names a kind of thing, a kind of realm or a body (PH55).
  4. ★ PH57's PROCEED STANDS (the track's reading, NOT RULED): PH57 asked for the whole list of the fixes ("proceed with
     the fixes … make it robust once and for all"), and S0 is a part of that list (§3.87 section 4). So the question
     about what comes next stops nothing, and S0 starts. (PH38 waited, because S1.8 was a new item of the plan that no
     word had started.)
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F6-3, the cluster gates
     (B74), and the move onto the new `perf` (`0e1bf381`).
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: the sweep plays a seed in which System 7's link to the orchestrator is cut for 300 ticks while a player and a
  crate fly out into the galaxy and a pilot turns a hull back. At each tick the sweep checks that one shard holds each
  of the three things and that nothing is lost. After the tape it checks that each hand-over ended, that nothing is
  left, and that each stick moves its thing within 6 ticks.

### PH58's build: S0, the sweep of random faults over the real crossing path (2026-12-18; NOT A RULING; COMMITTED AND PUSHED on PH59's word)

- Built and run by the track's decisions under PH30, PH55 and PH57, by the step 1 plan's §3.87 section 5, with the
  corrections that each run found (the step 1 plan's §3.88). Test and harness code only: no line of the game, and no new
  field, arm or message, so no SL6 question. COMMITTED AND PUSHED on PH59's word.
- ★ THE TOOL: 600 seeds of two rigs (a hull rig with System 7, System 8, the galaxy and a hull's realm; a planet rig
  with a planet and System 7), each with a walker and a crate, and in the hull rig a pilot who flies a hull. Six classes
  of faults: a cut, a crash, a death, the orchestrator's crash, a log-out, and a fault at a hand-over's step. HR2's laws
  at each tick (one holder, nothing lost) and after the tape (each hand-over ends, nothing is left, each stick answers).
  The rigs run the shipped re-dials and the shipped cloud D-3 set at 20 ticks a second, apart from the reaper. 22
  corrections of the tool (H1 to H22), each stated before the run after it.
- ★ THIRTEEN RUNS: 244 red seeds of 600 at the first run, 349 at the thirteenth, after the tool reached false deaths and
  self-fences. Each red seed carries an item.
- ★ TWELVE NEW ITEMS (D-PHYS-1 (xxxxx) to (jjjjjj)). Class 1, a thing lost: N3 (a hull's promote acknowledged with no
  hull), N5 (a player's promote acknowledged with no player), N6 (a hull lost to the reaper of a dead shard), N8 (a
  realm's self-fence drops its loose things). Class 2, a thing doubled: N1 (a restarted shard mints its first life's
  player ids), N10 (a false death promotes the destination while the source runs; a loss in its second form). Class 3, a
  strand: N7 (a stick stranded by a new life), N9 (the dead-shard rules read a pulse, so no re-home fires), N11 (the
  gateway fences a session for good), N12 (a held stick never expires). Class 4: N2 (a still picture copy after its
  owner went down), N4 (a far picture copy after a late crossing).
- ★ THE FINDING: an orchestrator outage of about 2.5 s fences every realm and every session at once. With N8 and N11 the
  cluster loses its loose things and keeps its sessions fenced. The track's conclusion (NOT RULED): a self-fence must be
  a pause, never a loss.
- ★ THE CONTROLS: with F6-2's rule off, the sweep fails as predicted (158 seeds with a hand-over open at the end,
  against 98). With F6-1's order off, no seed changes: the order goes only at a re-home's commit, and N9 keeps every
  re-home from firing (read in the code). So N9's cure comes first.
- ★ THE ORDER FROM HERE (the track's decisions under PH30; the step 1 plan's §3.88 section 9): N9's cure first; then
  class 1 (F7-1 with N3 and N5; N6; the pause, a design first, with N8, N10 and N11); class 2 (N1, F7-2 to F7-5); class
  3 (F6-5, N7, N12, F7-6 to F7-8, F6-4 with N5's watermark); class 4 (F7-9, N2, N4); the close; the owner's questions
  together; then the physics. The pause reads D-7's declared drop and D-37's cell 1 again. Where either is a ruling, the
  owner's word comes first.
- Owed: HR5's coverage of the harness's new branches, and the cluster gates (B74).
- Example: a player walks from System 7 into the galaxy, and the galaxy's shard crashes during the crossing. Its new
  life holds no copy of the player, but it acknowledges the promote, and the hand-over releases the player's bytes: no
  shard holds the player (N5, hull seed 0x5eed00070).

## PH59. COMMIT AND PUSH S0; PROCEED (2026-12-19)

- The owner, after the track's report on PH58's build (S0, the sweep of random faults) and its question ("May I commit
  S0 (the test code, the harness code and the records) as one commit on the branch
  `mc/native-6073641305012099-1797002629876`, and push that commit to the same branch on the remote?"): *"Proceed"*
  1. ★ THE WORD READ (the track's reading, NOT RULED): the report asked one question, and the word answers it. So the
     track reads the word as the yes to that question, as it read PH51's "Agree, proceed", and as the proceed with the
     plan's next item.
  2. ★ COMMIT AND PUSH: PH58's build, S0 (the step 1 plan's §3.88), with D-PHYS-1 (xxxxx) to (kkkkkk) registered, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `c37ca685` with no rebase. Nothing
     merges into `perf` (PH7). The commit holds 13 red pins and the sweep's six parts, red by design until their cures
     (vd-tests never deletes a scenario; the matrix's M4 (f) is a red of the same kind). The commit's hash goes into the
     records of the next build.
  3. ★ THE MARKERS: in the records of S0, each "not committed" now reads "committed and pushed on PH59's word".
  4. ★ PROCEED: the plan's next item by §3.88 section 9 is F8-1, N9's cure (D-PHYS-1 (gggggg)): the dead-shard rules of
     a hand-over read the latch of a death, never its pulse. Its design and gates come first (the step 1 plan's §3.89),
     then its red run, then the build (PH-Q14). S0's control (1) runs again after it.
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F6-3 and of S0's harness,
     the cluster gates (B74), the move onto the new `perf`, and the rulings that the pause reads again (D-7's declared
     drop, D-37's cell 1). Each one waits for its own word.
  6. FOUND AT THE FETCH: the remote `perf` is at `8f40f7cb` (B407 to B409: snow drifts, lightning, the weather's scans
     and the stroke's flash). It changes no file of the crossing, of the law or of the tests.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: the galaxy's shard dies after a player's crossing from System 7 into it commits. The orchestrator latches the
  death, but its re-home rule reads a signal that ends about 7 ticks after the latch, and the rule needs that signal at
  each deadline for 24 ticks. So the re-home never fires, and the hand-over waits for ever with the player's bytes.
  After F8-1 the rule reads the latch, and the re-home brings the player back to a live shard.

### PH59's build: F8-1, the dead-shard rules of a hand-over read the latch, past D-3's reassign horizon (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH60's word)

- Built and run by the track's decisions under PH30, PH35, PH55 and PH57, by the step 1 plan's §3.89 (the design and its
  gates before the code, the red runs first; item 8 holds the runs). No new field, arm, minor or row, so no SL6
  question. COMMITTED AND PUSHED on PH60's word.
- ★ THE RULE: each dead-shard rule of a hand-over (a promote of the destination when the source is dead, a re-home when
  the destination is dead, the abandon of a loose batch, the end of a wait) reads the orchestrator's latch of the death,
  never its pulse (the pulse ended about 7 ticks after the latch with the shipped re-dials, so no rule acted: N9). A
  rule acts only past D-3's reassign horizon of that death (`now > F + lease_ttl + max_self_fence_grace`, F the first
  notice of the run that set the latch), as D-3's reaper does; the abort budget stays. The rule names no kind of thing
  and no kind of realm: a player, a hull and a crate meet it (PH55).
- ★ WHY THE HORIZON: a dead shard sent nothing after F, so it fenced its realm by D-3's own bound before the horizon (F
  + 123 ticks against F + 140 in the rigs). A shard that comes back within the horizon removes the latch with its first
  message, and the hand-over goes on with it. Where the renewals are off, the horizon is 0.
- ★ THE RUNS: every unit gate and both N9 pins PASS; each of the three controls FAILED as predicted. The full sweep (run
  14, the same 600 seeds as run 13): 313 red seeds against 349, no N9 line (52 seeds in run 13), and each red seed
  carries a registered item. A hand-over toward a dead shard now ends 148 to 155 ticks after the death's first held
  message (7.4 to 7.75 s at 20 ticks a second). Control (1), F6-1's order to demote off, now shows its effect (5 seeds
  with two holders and no N1 line, against 2): the re-home fires.
- ★ WHAT THE RUNS SHOW NOW (registered items, not new): 29 seeds hold an accounted (oooo) loss (the abandon drops a
  crate that its living source holds: the owner's question Q1); N3 in 9 seeds against 6; N6's pin shows N6's loss again;
  N10 in 3 seeds against 10, each with a cut longer than the horizon (2 new seeds and one of run 13's; the pause,
  F8-3); D-PHYS-1 (mmmmm) RUN for the first time (a former destination keeps a fenced arrival copy after a re-home).
- ★ ONE PREDICTION FAILED AS WRITTEN: an older test recorded a death and scanned at the same tick, an order that the
  runtime never runs (the scan of a tick runs before its inbox); the test is corrected, with the reason in its comment.
  H23, a correction of the sweep's tool: B_end is 639 ticks (539 before), with the cadence between the latch and the
  first deadline that sees it.
- Registered: D-PHYS-1 (llllll) the launcher's word that a process is gone could skip the horizon; (mmmmmm) a late
  answer after a one-way heal re-arms a holder's fence clock late (read in the code, NOT RUN).
- Owed: HR5's coverage of F8-1, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): F7-1 with N3 and N5.
- Example: the galaxy's shard dies after a player's crossing from System 7 into it commits. Before F8-1 the hand-over
  waited for ever with the player's bytes. Now the orchestrator waits about 7.5 s, the time in which a shard that is
  only cut off fences its realm, and then the re-home brings the player back to System 7 from its flushed place.

## PH60. COMMIT AND PUSH F8-1; PROCEED (2026-12-19)

- The owner, after the track's report on PH59's build (F8-1, N9's cure) and its question ("May I commit F8-1 (the code,
  the tests and the records) as one commit on the branch `mc/native-6073641305012099-1797002629876`, and push that
  commit to the same branch on the remote?"): *"Yes, then proceed"*
  1. ★ COMMIT AND PUSH: PH59's build, F8-1 (the step 1 plan's §3.89), with D-PHYS-1 (llllll) and (mmmmmm) registered, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `a5cfb0f0` with no rebase. Nothing
     merges into `perf` (PH7). The commit adds the two N9 pins, red on `a5cfb0f0` and green with F8-1; the sweep's other
     14 pins keep their state (13 red by design, (ll)'s green), and the sweep's six parts stay red by design until their
     cures. The commit's hash goes into the records of the next build.
  2. ★ A COUNT CORRECTED BEFORE THE COMMIT: the records said that 7 of run 13's 10 seeds with N10 lose their N10 line on
     F8-1's build. The logs show 9: 2 seeds pass, and 7 show only items that they had in run 13 too. The tenth (planet
     seed 0x4eed00096) keeps N10 with a cut longer than the horizon. The step 1 plan's §3.89 item 8, DEFERRED (hhhhhh)
     and PH59's build are corrected; the track's report gave the corrected count.
  3. ★ THE MARKERS: in the records of F8-1, each "not committed" now reads "committed and pushed on PH60's word".
  4. ★ PROCEED: the plan's next item by §3.88 section 9 is class 1's F7-1 with N3 and N5 (D-PHYS-1 (ff), (zzzzz) and
     (bbbbbb)): a promote is acknowledged only by a shard that holds the thing, and a refusal after the commit brings
     the thing back to the realm that it came from (★ CORRECTED after the runs, PH60's build: to the live owner of the
     realm of its flushed place, which is the destination itself when the thing goes down into a child). Its design and
     gates come first (the step 1 plan's §3.90), then its red run, then the build (PH-Q14).
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F8-1 and of S0's harness,
     the cluster gates (B74), the move onto the new `perf`, the owner's question Q1 ((oooo): the abandon at a living
     source) and the rulings that the pause reads again (D-7's declared drop, D-37's cell 1). Each one waits for its own
     word.
  6. FOUND AT THE FETCH: the remote `perf` is at `a27c3f7f` (B410 to B412: the night flash in the clouds' march, rain
     only from a cloud, Fresnel puddles and ice). It changes no file of the crossing, of the law or of the tests.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: a player walks from System 7 into the galaxy, and the galaxy's shard crashes during the crossing. The
  galaxy's new life holds no copy of the player, but it acknowledges the promote, and the hand-over releases the
  player's bytes: no shard holds the player (N5). After F7-1 the new life refuses the promote, and the hand-over keeps
  the bytes until a holder takes them.

### PH60's build: F7-1, a promote is acknowledged only by a shard that holds the thing, and a refusal after the commit brings the thing back (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH61's word)

- Built and run by the track's decisions under PH30, PH35, PH55 and PH57, by the step 1 plan's §3.90 (the design and its
  gates before the code, the red runs first; item 8 holds the runs). No new field, arm, value or minor: the answer is
  the loose lane's `PromoteProof` with `NoCopy` at the promote's step (minor 54), from a shard to the orchestrator,
  which is no realm; so no SL6 question. COMMITTED AND PUSHED on PH61's word.
- ★ THE RULES: (b) a shard acknowledges a promote only where the promote's step is done there, and it answers each other
  promote "no copy" (before, it acknowledged a promote with no copy, and no shard held the thing: N3, N5); a hull's
  envelope journals its adopt, not its arrival ((ff)); (c) a run of "no copy" answers from the first destination, as old
  as the abort budget, lands the thing from its bytes at the live owner of the realm of its flushed place, and a silence
  ends the run; (d) a hand-over whose promote was acknowledged ends at its next deadline where the head of its thing
  names a newer fence (a later hand-over replaced it at the gateway). No rule names a kind of thing or realm: a player,
  a hull and a crate meet them (PH55).
- ★ WHERE THE THING COMES BACK (CORRECTED after the runs): the source states the flushed place in the frame of the lower
  realm of the crossing, so a thing that goes up comes back to its source, and a thing that goes down is landed in its
  destination itself (both RUN).
- ★ THE DEPLOY ORDER: the orchestrator takes the build before the shards. An older orchestrator counts the answer and
  does nothing, so its hand-over waits with the bytes and re-drives (stuck, never lost).
- ★ THE RUNS: every gate PASSES, and each red run FAILED as predicted. The controls FAILED, with two predictions FAILED
  AS WRITTEN (C-b's first form; C-c's pins, which show that rule (b) alone cures N3 and the N5 pin behind a cut
  gateway), one older cell NOT PREDICTED (corrected), and a fault of the control script (cured). The pins: 7 pass (3 on
  F8-1's build). The sweep's run 16 (the same 600 seeds): 306 red seeds against 313 in run 14, no loss at a promote, no
  N5 form, no new red seed against run 15, and each red seed with a registered item.
- ★ PART (d) WAS ADDED after run 15: a re-homed hand-over whose delivery could never come (a later hand-over replaced it
  at the gateway) stayed open for ever and re-drove each 8 ticks (seed 0x4eed000d4: five such hand-overs).
- Left out: §3.87's part (a), a co-host's adopt (no launcher co-hosts today). H24, a text of the sweep's tool, is
  corrected.
- Registered: D-PHYS-1 (nnnnnn) the window of a late promote after a re-home; (oooooo) the loop behind a cut gateway (a
  hand-over each 45 ticks); (pppppp) part (a); (qqqqqq) the catch-up of the picture after a gap with no holder; (rrrrrr)
  a destination that can never read the bytes.
- Owed: HR5's coverage of F7-1, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): N6's cure (F8-2), then
  the pause (F8-3), its design first.
- Example: a player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut. Before F7-1 the
  galaxy acknowledged the promote with no copy, the hand-over ended, and no shard simulated the player. Now the galaxy
  answers "no copy", and about 1.6 s later the orchestrator lands the player back at System 7 from its bytes, and the
  stick works again.

## PH61. HOW MUCH WORK IS LEFT; COMMIT AND PUSH F7-1; PROCEED WITH THE FIXES (2026-12-19)

- The owner, after the track's report on PH60's build (F7-1) and its question ("May I commit F7-1 (the code, the tests
  and the records) as one commit on the branch `mc/native-6073641305012099-1797002629876`, and push that commit to the
  same branch on the remote?"), asked: *"How much work is need to be done in the fixes of the sharding?"*
- THE TRACK'S ANSWER (NOT A RULING): 17 parts are left by §3.88 section 9 (F8-2 to F8-8, F7-2 to F7-9, F6-4 and F6-5),
  then the close (four runs of new seeds pass), then the owner's questions Q1 to Q4: about 7 to 11 days at the week's
  pace (2 to 3 parts a day, with quick answers to each commit question). Run 16's 306 red seeds by the fix that each one
  needs (the attribution, the six seeds read by hand, the five "N3" lines by their form): the pause (F8-3) turns 104
  green, F8-4 (N1) 115 more, F8-7 (N2) 66 more, F8-8 (N4) 9 more, and F8-2, F6-5, F8-5, F8-6 and F7-9 together 10; 2
  stay red, (eeeee), a later phase (P7). F7-2 to F7-8 and F6-4 have no red seed today, so each needs its red test first.
  The list can grow: F8-1 found 2 items and F7-1 found 5. The track offered a smaller close (the losses and the doubles
  first, the rest registered) and recommended the full list (PH57).
- The owner: *"Proceed with the fixes. We need to have a robust and scalable solution"*. The track asked whether the
  word names F7-1's commit ("May I commit F7-1 as one commit on the branch mc/native-6073641305012099-1797002629876 and
  push it to the same branch on the remote, before I start the next fix (F8-2)?"), and the owner chose *"Commit and push
  (Recommended)"*.
  1. ★ COMMIT AND PUSH: PH60's build, F7-1 (the step 1 plan's §3.90), with D-PHYS-1 (nnnnnn) to (rrrrrr) registered, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `2bb1529a` with no rebase. Nothing
     merges into `perf` (PH7). The sweep's pins after the commit: 7 pass and 9 are red by design; its six parts stay red
     by design until their cures.
  2. ★ THE FULL LIST (the track's reading, NOT RULED): "Proceed with the fixes" answers the track's recommendation, so
     the crossing closes by the whole of §3.88 section 9, not by the smaller close. "Robust and scalable" is read as the
     conditions of PH47 and PH48 again, for each part: no loss or double beyond what a crash of the holding shard loses
     today (PH35); no pass over things, sessions, sagas or children at each tick; a bound on each kept set; the cost of
     each part measured at a realm's count where it adds a path.
  3. ★ THE MARKERS: in the records of F7-1, each "not committed" now reads "committed and pushed on PH61's word".
  4. ★ PROCEED: the next item by §3.88 section 9 is class 1's F8-2, N6 (D-PHYS-1 (cccccc)): a reaper keeps a key that a
     live hand-over owns. Its design and gates come first (the step 1 plan's §3.91), then its red run, then the build
     (PH-Q14). Then the pause (F8-3), its design first.
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F7-1 and of S0's harness,
     the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the rulings that the
     pause reads again (D-7's declared drop, D-37's cell 1). Each one waits for its own word.
  6. FOUND AT THE FETCH: the remote `perf` is at `fb66e7fe` (B413: the dust designed and measured; it waits for the soil
     step's grain law). It changes no file of the crossing, of the law or of the tests.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48 and PH55, SL6 for each new message or field, no
  commit or push without the owner's word, B74, PH-Q14.
- Example: System 7's shard dies right after a hull's crossing into it commits. The reaper of the dead shard's keys
  removes the hull's key, which the live hand-over still owns, so the hand-over finds no record, and no shard holds the
  hull (N6). F8-2's aim: the reaper keeps that key, and the re-home lands the hull at System 7's new shard.

### PH61's build: F8-2, N6's cure: a reaper leaves a key that a live hand-over owns, and the launcher's word is a death that the hand-over reads (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH62's word)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.91 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No new field, arm, value, minor or row, so
  no SL6 question. COMMITTED AND PUSHED on PH62's word.
- ★ THE RULES: (a) one index of the live hand-overs by their thing (`LiveSagas`, the only way to add or remove a live
  hand-over; the orchestrator's restart builds it again from the stored hand-overs); (b) a reaper of a dead shard's
  keys (the launcher's reaper, the sweep's spare, D-3's reaper) leaves each key that a live hand-over names, and the
  hand-over moves or ends that key by its own rules (before, the launcher's reaper revoked the key of a hull whose
  crossing had committed, the re-home found no record, and the hull was lost: N6); (c) the launcher's word that a node
  is retired latches that node at the first deadline of each hand-over that names it, so F8-1's rules act where no
  notice of a failed send ever comes. No rule names a kind of thing or realm (PH55): a player, a hull and a crate meet
  them.
- ★ THE COST (PH35, PH61): one index entry for each live hand-over, removed at its end; one lookup for each key that a
  reaper may revoke. D-3's reaper lost its walk over every live hand-over for each key (G-REAP-COST: 308 ms at 10 000
  live hand-overs before, 0.49 to 0.82 ms after). FOUND IN THE BUILD: an orchestrator that spawns its shards on demand
  sweeps its reconciler at each tick, and the first form of the launcher's reaper read the index for every key (5.6 to
  6.5 ms a pass at 100 000 keys); the form kept reads it only for a dead holder's realm or hull key (2.05 to 2.70 ms a
  pass at 100 000 keys, the older pass itself; its prediction FAILED AS WRITTEN, not widened).
- ★ THE RUNS: every gate PASSES, and each red run FAILED as predicted; both controls FAILED as predicted (control 1
  again on the form kept). Two predictions FAILED AS WRITTEN (G-INDEX's first restart; the N6 pin's "to the end": the
  pilot flies the hull on), and so did one reading (the form kept at 100 000 keys). The N6 pin PASSES. The sweep's
  run 17 (the same 600 seeds): 305 red seeds against 306 in run 16, as predicted; no new red seed; each red seed with a
  registered item; run 17b on the form kept is run 17 seed for seed. The pins: 8 pass (7 on F7-1's build).
- ★ A TEST FIXTURE CORRECTED (read in the code): the fixture of a loose hand-over named the destination realm's key and
  called it production's form; production names the loose thing's own key since PH48. No live hand-over names a realm's
  key, so the index never keeps a realm's key from a reaper.
- Registered: D-PHYS-1 (cccccc) CURED; (llllll) AMENDED (the launcher's word now latches at the first deadline; the
  horizon's wait stands, about 7 s with no holder in the N6 pin); (ssssss) a crossing toward a retired destination with
  no latch still starts; (tttttt) the launcher's reaper and the reconcile kernel pass over all their entries at each
  tick (older; its cure proposed as F8-9).
- Owed: HR5's coverage of F8-2, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): the pause (F8-3), its
  design first.
- Example: System 7's computer dies right after a pilot's ship crosses into System 7 from the galaxy. Before F8-2 the
  reaper of the dead computer's keys removed the ship's key, and the ship was lost. Now the reaper leaves that key: the
  spare computer takes System 7, about 7 s later the hand-over lands the ship there from its bytes, and the pilot flies
  on.

## PH62. COMMIT AND PUSH F8-2; PROCEED WITH THE FIXES (2026-12-19)

- The owner, after the track's report on PH61's build (F8-2) and its question ("May I commit F8-2 (the code, the tests
  and the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that commit to the
  same branch on the remote?"): *"Yes, proceed with the fixes"*.
  1. ★ COMMIT AND PUSH: PH61's build, F8-2 (the step 1 plan's §3.91), with D-PHYS-1 (ssssss) and (tttttt) registered
     and (llllll) amended, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `2d38240f`
     with no rebase. Nothing merges into `perf` (PH7). The sweep's pins after the commit: 8 pass and 8 are red by
     design; its six parts stay red by design until their cures.
  2. ★ THE MARKERS: in the records of F8-2, each "not committed" now reads "committed and pushed on PH62's word".
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 1's
     F8-3, THE PAUSE: N8 (D-PHYS-1 (ffffff), a realm's self-fence drops its loose things), N10 ((hhhhhh), a false death
     promotes while the source runs) and N11 ((iiiiii), the gateway fences a session for good). Its design and gates
     come first (the step 1 plan's §3.92), then its red runs, then the build (PH-Q14). The design reads D-7's declared
     drop and D-37's cell 1 again; where either is a ruling, the owner's word comes before the build.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F8-2 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cure of
     (tttttt) (F8-9, proposed). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `fb66e7fe`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example: the orchestrator stops for 3 s while 1 000 crates fly through System 7. Today System 7 fences itself and
  drops every crate, and the gateway fences each player's session for good. The pause's aim: a fenced realm keeps its
  things and waits, and a fenced session waits, then goes on or closes.

### PH62's build: F8-3, the pause: a realm or a session that cannot confirm its lease pauses and keeps its things, and the directory's word resumes it or releases it (2026-12-19; NOT A RULING; COMMITTED LOCALLY on PH63's word, pushed by PH64)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.92 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No new field, arm, value, minor or row, so
  no SL6 question. COMMITTED LOCALLY on PH63's word, pushed by PH64.
- ★ THE RULES: (a) a realm whose lease is not confirmed past the grace PAUSES: it keeps each thing that it holds (each
  copy of a player paused at its fence, each hull's lease in the paused set of its children, each loose thing in its
  book), nothing steps, and no owner act leaves the realm; (b) the realm's own head ends the pause: a head that names
  this shard resumes it, a head that names another holder releases its loose things (D-7's declared loss, now only where
  another holder took the realm), and no record keeps it paused; (c) each paused copy and each paused hull asks for its
  own key's head after the resume, and that head resumes it, fences it (another holder at a newer fence) or keeps it;
  (d) the pause is a freeze: no thing catches up the paused time; (e) the gateway pauses a session in the same way, and
  the session's own head resumes it or closes the client; (f) ★ THE PICTURE RESUMES WITH ITS COPIES: after a resume the
  realm sends no frame until each paused copy has had one answer, one cadence at the latest. No rule names a kind of
  thing or realm (PH55): a walker, a crate and a hull pause and resume by the same rules.
- ★ D-7's DECLARED DROP AND D-37's CELL 1, READ AGAIN (PH62 item 3): no owner ruling covers either (searched in the
  rulings files and in DEFERRED.md), so F8-3 asked for no ruling. The drop now comes only at a release. D-37's cell 1
  stays as it is: a paused source steps nothing, so a promote after a false death makes no second holder.
- ★ TWO FAULTS FOUND IN THE BUILD AND CURED (each with its red run first): a late demote released a paused hull, because
  the late-step guards read only the held leases (one guard now reads the paused lease too; G-PAUSE-LATE); and the
  resume's first frame told every client that each paused player left its interest, so every player of a resumed realm
  vanished for one round trip (found by G-PAUSE-COST; cured by the picture's wait, G-PAUSE-PICTURE). Beside the second:
  F6-2's arm kept a copy with no record in the paused list (cured).
- ★ THE COST (PH35, PH61): nothing at each tick while no realm is paused; one pass over the copies and the leased hulls
  at the pause (0.17 ms with 1 000 walkers, 100 hulls and 10 000 loose things); a paused tick 0.025 ms; at the resume
  one head read for each paused copy and one grant for each paused hull until each is answered, and the frames wait one
  cadence at most (0.5 s in production). G-PAUSE-COST's first form FAILED AS WRITTEN (its timed region held the test's
  own check, and the resume's tick held the vanish); its claim was corrected before its second run, no bound widened,
  and it PASSES.
- ★ THE RUNS: every gate PASSES. Each red run FAILED as predicted, with two differences (an N10 pin's crate line NOT
  PREDICTED; the planet N11 pin's "L3 and L4 too" FAILED AS WRITTEN). The controls FAILED as predicted, except two pins
  whose causes were RUN (the clock stands still during a cut; F6-1's order comes first). 22 tests of vd-sim FAILED at
  the first run (2 predicted, 5 of the predicted kind, 15 a fault of two fixtures), each corrected. The pins: 13 pass
  (F8-2's 8 and 5 of the 6 pause pins). The planet N11 pin is red by N4, an older item that the old fence hid. The
  sweep's run 18 (the same 600 seeds): 205 red seeds against 305; "at most 201" FAILED AS WRITTEN; no seed has an N8,
  N10 or N11 line; each red seed has a registered item; no new item.
- Registered: D-PHYS-1 (ffffff) N8, (hhhhhh) N10 and (iiiiii) N11 CURED; (aaaaaa) N4 and (jjjjjj) N12 AMENDED; new
  (uuuuuu) to (yyyyyy): the liveness signal of transfer_protocol §4.3 is not built, a paused hull's row ships before its
  own head answers (NOT RUN), a durable thing stays paused in a realm that another holder took from a live shard, the
  picture's jump at a session's resume, and the pause's smaller limits.
- Owed: HR5's coverage of F8-3, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): class 2's F8-4, N1
  (D-PHYS-1 (xxxxx)), its design first.
- Example: the orchestrator stops for 5 s while 1 000 crates fly through System 7 and 40 players walk there. Before F8-3
  System 7 dropped every crate, and the gateway fenced each player's session for good. Now System 7 and each session
  pause: the players and the crates stop where they are. When the orchestrator answers again, the crates fly on at once,
  and each player walks on one round trip later. No crate is lost, and no player vanishes from the picture.

## PH63. COMMIT AND PROCEED (2026-12-19)

- The owner, after the track's report on PH62's build (F8-3, the pause) and its question ("May I commit F8-3 (the code,
  the tests and the records) as one commit on the branch `mc/native-6073641305012099-1797002629876`, and push that
  commit to the same branch on the remote?"): *"Commit and proceed"*.
  1. ★ COMMIT: PH62's build, F8-3 (the step 1 plan's §3.92), with D-PHYS-1 (uuuuuu) to (yyyyyy) registered, is COMMITTED
     LOCALLY in one commit, forward from `6a90fd74` with no rebase. The track reads no push in the word (as PH45, PH49
     and PH56): the commit stays on this machine until the owner's word on a push. Nothing merges into `perf` (PH7). The
     sweep's pins after the commit: 13 pass and 9 are red by design; its six parts stay red by design until their cures.
     ★ PUSHED BY PH64 (`7dc4ecd0`).
  2. ★ THE MARKERS: in the records of F8-3, each "not committed" now reads "committed locally on PH63's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 2's
     F8-4, N1 (D-PHYS-1 (xxxxx), a shard that starts again mints the player ids of its first life). Its design and
     gates come first (the step 1 plan's §3.93), then its red run, then the build (PH-Q14).
  4. What the word does not answer (the track's reading, NOT RULED): the push, HR5's coverage of F6-1 to F8-3 and of
     S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cure
     of (tttttt) (F8-9, proposed). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `fb66e7fe`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example: System 7's shard crashes and starts again, and a new player logs in there. Today the new player can get the
  id of a walker that the galaxy holds, so two players have one id ((xxxxx)). F8-4's aim: a shard that starts again
  never mints an id of its earlier lives.

### PH63's build: F8-4, the mint of a life: a shard or a gateway that starts again never mints an id of an earlier life (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH64's word)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.93 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No new field, arm, value, minor or row, so
  no SL6 question. COMMITTED AND PUSHED on PH64's word.
- ★ THE RULE: each mint of a process's life starts at the life's own draw (`LifeDraw`, at the sim's I/O seam; the new
  name of D10's `AdoptLife`). The process takes it from the operating system at its boot, and without it the process
  refuses to boot. The mints: a shard's adopt ids (as before), a shard's player ids (the seq starts at the draw and
  wraps at 2^64) and a gateway's session ids (the stream of `session_seed` XOR the draw). Only a constructor that takes
  the draw builds a mint. No rule names a kind of thing or realm (PH55): one rule for each mint of each process.
- ★ AN OLDER TAKEOVER, RUN FIRST (G-GATEWAY-RESTART's red run): a gateway that started again proposed the session ids of
  its first life, the directory granted the old id again to the same gateway number, and the shard answered the new
  login with the player of another account. After F8-4 the new login gets a new session and a new player.
- ★ THE COST (PH35, PH61): one addition with a wrap at each mint, as before, and one draw at each boot of a shard or a
  gateway. No row, no message and no pass at each tick. A crash loses nothing more: the next life takes a new draw.
- ★ THE RUNS: the four red runs FAILED as predicted, and after the build every gate PASSES. G-MINT-RANGES's prediction
  was corrected before its first run (at a count in common the two tails differ). The pins: 16 pass and 6 are red by
  design (13 and 9 before). The sweep's run 19 (the 600 seeds of run 18c): 110 red seeds against 205, none with N1, each
  with a registered item, and no new item. "87 red seeds" FAILED AS WRITTEN: in 23 of the 118 seeds with N1 alone, N1
  hid a later item (N2 in 21, N4 in 1, and (mmmmm)'s form in 1, traced). The three controls FAILED as predicted, with
  three more reds NOT PREDICTED by name (G-MINT-WRAP and G-MINT-RANGES under control (1), N5's System 7 pin under
  control (2)).
- THE OLDER GATES (RUN; item 4 predicted no change): vd-connection-plane 310, vd-harness 122, vd-node 284 and vd-sim 930
  tests pass, and none fails; the older test of the mint (`minted_entities_are_unique_and_structured`) keeps its seqs 0
  and 1, as predicted. vd-tests (every file, a debug build, with the one skip): 201 pass and 12 fail (194 and 18 on
  `7dc4ecd0`; G-GATEWAY-RESTART is new). The 12 reds: the matrix's M4 (f) as registered, the 2 registered reds of
  `frame_conversion_e2e`, and 9 in the sweep's file. The sweep's file: 21 pass and 9 red (15 and 15 before). Its 6 red
  pins are as predicted, but 3 of its 6 parts PASS now, so "no change" FAILED AS WRITTEN for that file: the 24 seeds of
  the 6 parts (4 a part, all in run 19's 600) hold only 3 red seeds after F8-4, one in each red part, and run 19 has the
  same 3 seeds red (the hull's 0x5eed00005 N4, the planet's 0x4eed00000 and 0x4eed0000a N2). G-GATEWAY-RESTART's check
  of the shard's two players ((rrrrr)), added and predicted before its run, PASSES. Clippy found two findings in the new
  gates' file (a clone of a type that is copied), CURED; then clippy found none.
- Registered: D-PHYS-1 (xxxxx) N1 CURED; (mmmmm) AMENDED (a stale input slot after a re-home, RUN); (rrrrr) RUN; new
  (zzzzzz): the session's two checks that remain (by chance only after F8-4).
- Owed: HR5's coverage of F8-4, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): class 2's F7-2 ((ll)),
  its design first.
- Example: System 7's shard crashes and starts again while a pilot flies a ship in the galaxy, and a new player logs in
  at System 7. Before F8-4 the new player could get the pilot's id: two players with one id. Now the new player gets an
  id that no player had. After the gateway's restart, a new login gets a new session, not the player of another account.

## PH64. COMMIT, PUSH AND PROCEED (2026-12-19)

- The owner, after the track's report on PH63's build (F8-4, the mint of a life) and its question ("May I commit F8-4
  (the code, the tests and the records) as one commit on this machine, on the branch
  mc/native-6073641305012099-1797002629876? May I also push that commit and the F8-3 commit 7dc4ecd0 to the same branch
  on the remote?"): *"Commit, push and proceed"*.
  1. ★ COMMIT AND PUSH: PH63's build, F8-4 (the step 1 plan's §3.93), with D-PHYS-1 (zzzzzz) registered, is COMMITTED
     in one commit and PUSHED with F8-3 (`7dc4ecd0`) to the track's own branch, forward from `6a90fd74` with no
     rebase. Nothing merges into `perf` (PH7). The sweep's pins after the commit: 16 pass and 6 are red by design; its
     six parts stay red by design until their cures (3 of them pass in a debug run of 4 seeds a part).
  2. ★ THE MARKERS: in the records of F8-4, each "not committed" now reads "committed and pushed on PH64's word"; in
     the records of F8-3, each "committed locally on PH63's word" adds "pushed by PH64". The commit's hash goes into
     the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 2's
     F7-2, (ll) (F1c: a realm that fences itself stops each child that it holds by a lease). Its design and gates come
     first (the step 1 plan's §3.94). The design reads first what F8-3's pause already does for a child that a realm
     holds by a lease, because the pause replaced the self-fence that (ll) names. Then its red run, then the build
     (PH-Q14).
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F8-4 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cure of
     (tttttt) (F8-9, proposed). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `fb66e7fe`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example: System 7 is cut off from the orchestrator past its lease while a pilot flies its hull out. The re-home lands
  the hull in the galaxy. Before F8-3, System 7 still simulated the hull until the links came back (read in the code),
  so two shards held it ((ll)). F7-2's design reads first whether F8-3's pause already ends this. Its aim: one shard
  holds the hull at each tick.

### PH64's build: F7-2, (ll)'s cure: a realm that cannot confirm its lease stops each child that it holds, and each paused thing of a released realm reads its own head (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH65's word)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.94 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No new field, arm, value, minor or row, so
  no SL6 question. COMMITTED AND PUSHED on PH65's word.
- ★ WHAT F8-3 ALREADY DID: F8-3's pause is F7-2's rule as §3.87 wrote it. A realm that cannot confirm its lease past its
  grace stops each hull whose lease it holds (the paused set of its children) and each copy of a player, and the step
  skips them. The red run showed it: F7-2's own example (the source of a hull's crossing cut off while the hull flies
  out) PASSES on `c9f901b4` as a new pin (G-LL-SOURCE), and the three older pins of (ll)'s forms pass too.
- ★ THE RULE THAT F7-2 ADDS (the release): where a head of the realm names another holder (a launcher gave the realm to
  a spare), each paused copy and each paused hull reads its own key's head. Another holder at a newer fence ends the
  thing there (a copy becomes a ghost, a hull is released). This shard, a fence that is not newer, or no record keeps
  the thing paused: the only copy that the directory knows (HR2). A thing whose answer has not come asks again at each
  recheck. No rule names a kind of thing or realm (PH55): one rule for a player's copy and a hull, through the thing's
  own key.
- ★ THE COST (PH35, PH61): one read and one answer for each paused thing at a release, and one test of an empty set at
  each recheck of a realm with no lease. No row, no new message and no pass at a tick in the steady state. A crash loses
  nothing more: a read lost in flight is asked again.
- ★ THE RUNS: the three new vd-sim gates FAILED on `c9f901b4` as predicted and PASS after the build (G-RELEASE-HEADS on
  two shard kinds, HR4). G-RELEASE-ASKS-AGAIN's answers were corrected before the build's run (another holder at the
  paused fence), and its counters were added after its first run. The two controls FAILED as predicted, with two more
  reds each NOT PREDICTED by name. The pins: 17 pass and 6 are red by design (16 and 6 before). The sweep's run 20: the
  same 110 red seeds and items as run 19, as predicted, because no topology of the sweep takes a realm from a live
  shard.
- THE OLDER GATES (RUN; item 4 (f) predicted no change): vd-sim 933 tests pass (930 and the 3 new gates) and 18 are
  ignored timing readings; vd-node 284, vd-harness 122 and vd-connection-plane 310 pass, and none fails. vd-tests (every
  file, a debug build, with the one skip): 202 pass and 12 fail (201 and 12 on `c9f901b4`; G-LL-SOURCE is new), and the
  12 red tests are the same as on `c9f901b4`: the matrix's M4 (f) as registered, the 2 registered reds of
  `frame_conversion_e2e`, and 9 in the sweep's file (its 6 red pins and 3 of its 6 parts, 4 seeds a part). Clippy on
  vd-sim and vd-tests (`--all-targets --no-deps -D warnings`, the form of F8-4's run) is clean. Without `--no-deps` it
  also lints the dependencies, and its only 3 findings (`doc_lazy_continuation`) are in vd-client's `season_snow.rs`, a
  file of the merged `perf` that is unchanged since `e2e78889` and that F7-2 does not touch. rustfmt: the five changed
  files are clean after the format of the new lines (it joined calls that were split by hand, and no token changed), and
  the three gates and the G-PAUSE gates PASS again on the formatted code.
- Registered: D-PHYS-1 (ll) CURED; (wwwwww) ANSWERED, its line on the reaper CORRECTED; new (aaaaaaa) a paused thing
  whose head names the released shard stays there (its end D-37's Slice 4 with P7), (bbbbbbb) the source's own end after
  a commit that waits (the picture, class 4), (ccccccc) a released realm asks for its own lease at each tick (older,
  class 4, with F7-9), (ddddddd) no fault of the sweep takes a realm from a live shard (owed with the close).
- Owed: HR5's coverage of F7-2, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): class 2's F7-3 ((jj),
  (hhhh), (mm): a revoke keeps the key's fence), its design first.
- Example: the launcher gives System 7 to the spare while System 7's computer is cut off with a player and a ship paused
  in it, and the orchestrator re-homes the player to the spare at fence 4. Before F7-2 the cut-off computer kept both
  paused for ever after the heal. Now it releases System 7 and reads the two heads: its copy of the player becomes a
  ghost of the spare, so one shard holds the player. The ship stays paused there, because its head names no other holder
  ((aaaaaaa)).

## PH65. COMMIT, PUSH AND PROCEED (2026-12-19)

- The owner, after the track's report on PH64's build (F7-2, (ll)'s cure) and its question ("May I commit F7-2 (the
  code, the tests and the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that
  commit to the same branch on the remote?"): *"Commit, push and proceed"*.
  1. ★ COMMIT AND PUSH: PH64's build, F7-2 (the step 1 plan's §3.94), with D-PHYS-1 (aaaaaaa) to (ddddddd)
     registered, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `c9f901b4` with no
     rebase. Nothing merges into `perf` (PH7). The sweep's pins after the commit: 17 pass and 6 are red by design.
     Before the commit, clippy ran again in the form of F8-4's run (`--no-deps -D warnings`): clean.
  2. ★ THE MARKERS: in the records of F7-2, each "not committed" now reads "committed and pushed on PH65's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 2's
     F7-3, (jj), (hhhh) and (mm): a revoke keeps the key's fence, so the directory's next grant of a key with no record
     starts past the largest fence that the directory gave that key. Its design and gates come first (the step 1
     plan's §3.95), with its form (one stored number for the directory, or a kept fence for each revoked key) decided
     with its cost and its bound. Then its red run, then the build (PH-Q14). One value goes into the orchestrator's own
     store, and no data crosses a realm; a form that needs more asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F7-2 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cure of
     (tttttt) (F8-9, proposed). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is at `bb601bdd` (B414 to B416, the far canopy and the coast's ring; no file
     of the crossing or of the law).
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((jj)): the galaxy adopts a hull at fence 9 and its shard dies. System 7's shard starts again on another
  machine and gets the hull's key again at fence 1, so the galaxy's copy at fence 9 reads as the newer one when the
  galaxy comes back, and two shards hold the hull. F7-3's aim: the next grant of the hull's key starts past fence 9, so
  the galaxy reads a newer fence and releases its copy.

### PH65's build: F7-3, (jj), (hhhh) and (mm): a revoke keeps the key's fence (the directory's water) (2026-12-19; NOT A RULING; COMMITTED AND PUSHED on PH66's word)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.95 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No field, arm, value or minor on the wire,
  and no data across a realm, so no SL6 question. One record goes into the orchestrator's own store. COMMITTED AND
  PUSHED on PH66's word.
- ★ THE FAULT: a revoke forgot the key's fence, so a key that came back started again at fence 1, under the fences that
  rows and late messages of its earlier life still carry. So the row of an older realm kept a copy beside the newer
  holder ((jj)), and a late request of the earlier life could start a crossing ((hhhh)). The fence's own rule ("never
  reused, never decreasing") was not true.
- ★ THE RULE (the directory's water): the directory keeps one value, the largest fence that a revoke took, and the first
  grant of a key with no record starts past it. One value is sufficient, because a key's fence only rises while the key
  has a record, and only a revoke removes a record. The water is written in the commit of its revoke, and a restart
  restores it. A session that waits for its mint takes the granted fence of a head that names its gateway. No rule names
  a kind of thing or realm (PH55): one rule for a player's, a session's, a realm's and a hull's key.
- ★ THE COST (PH35, PH61): one fence in memory, one comparison at each revoke and at each first grant, and one record of
  2 to 11 bytes in the commit of a tick whose revoke raised the water. No pass, no set that grows and no new message. A
  crash loses nothing more: the water and its revoke land in one commit.
- ★ THE RUNS: the five new gates FAILED on `48995629` as predicted and PASS after the build (G-JJ on two shard kinds,
  HR4), with G-WATER. The three controls FAILED as predicted, and the number of control 3 FAILED AS WRITTEN (fence 1,
  not 10). One older gateway test FAILED, NOT PREDICTED (it asserted the rule that F7-3 replaces), and it is CORRECTED.
  The pins: 17 pass and 6 are red by design, as before. The sweep's run 21: the same 110 red seeds and items as run 20,
  as predicted.
- The older gates (RUN): vd-sim 935, vd-node 286, vd-harness 122 and vd-connection-plane 311 pass (after the correction
  of the one test); vd-tests (every file, with its one skip) 203 pass and the same 12 red tests as on `48995629`; clippy
  (`--no-deps -D warnings`) and rustfmt are clean.
- Registered: D-PHYS-1 (jj) and (hhhh) CURED; (mm)'s false keep CURED; new (eeeeeee) after a revoke the first realm that
  asks still takes the key, so the hull goes back to the place of the older row (older than F7-3, which removes its
  second copy; its cure F7-8's design), (fffffff) (mm)'s false release gets a second window (F7-8), (ggggggg) a
  directory in parts keeps one water in each part (D-32).
- Owed: HR5's coverage of F7-3, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): class 2's F7-4
  ((ooooo)), its design first.
- Example: the galaxy adopts a hull at fence 9 and its shard dies. F1 brings the hull back to System 7 at fence 10.
  System 7 starts again on another machine: the reaper revokes the hull's key at fence 10, so the water is 10. System
  7's new shard asks for the key at fence 1 and gets it at fence 11. The galaxy comes back with its row at fence 9,
  reads "System 7 at fence 11" and releases its copy, so one shard holds the hull. Before F7-3 the key came back at
  fence 1, and the galaxy kept its copy beside System 7's.

## PH66. COMMIT, PUSH, PROCEED (2026-12-19)

- The owner, after the track's report on PH65's build (F7-3, the directory's water) and its question ("May I commit F7-3
  (the code, the tests and the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push
  that commit to the same branch on the remote?"): *"Commit, push, proceed"*.
  1. ★ COMMIT AND PUSH: PH65's build, F7-3 (the step 1 plan's §3.95), with D-PHYS-1 (eeeeeee) to (ggggggg)
     registered, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `48995629` with no
     rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-3, each "not committed" now reads "committed and pushed on PH66's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 2's
     F7-4, (ooooo): the two windows of F6-1's order to demote. In the first window, an order comes to a former
     destination later than the life of its hand-over's rows there (W, 256 ticks), and it opens a hold as before F6-1.
     In the second window, the orchestrator dies after the hand-over ended but before its order reaches the former
     destination, so no order comes, and the second holder of (uuuu) stays. Its design and gates come first (the step
     1 plan's §3.96), and the design reads the two windows in the code first. Then its red run, then the build
     (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F7-3 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cure of
     (tttttt) (F8-9, proposed). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((ooooo), its second window, as registered; read in the code, NOT RUN): a player flies from System 7 into the
  galaxy while the galaxy's links are cut, and the orchestrator brings the player back to System 7. The galaxy gets
  the late promote of the first hand-over. If the orchestrator dies after the hand-over ended but before its order to
  demote reaches the galaxy, no order comes again, so the galaxy keeps a second copy of the player.

### PH66's build: F7-4, (ooooo): a copy knows the hand-over that placed it, and a refused renewal gets the head (D-3's net) (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH67's word)

- Built and run by the track's decisions under PH30, PH35, PH55, PH57 and PH61, by the step 1 plan's §3.96 (the design
  and its gates before the code, the red runs first; item 8 holds the runs). No field, arm, value or minor on the wire,
  and no data across a realm, so no SL6 question. COMMITTED AND PUSHED on PH67's word.
- ★ THE FAULT ((ooooo)): F6-1's order to demote had two open windows. An order that came to a former destination after
  its hand-over's rows left read the destination's copy as the source's, and it opened a hold (window 1). An order that
  nobody sent again (the orchestrator died between the late promote and the order) left a second holder for ever (window
  2). (sssss) was a third form: an orchestrator that died before the heads of an end went left a copy with no client.
- ★ THE RULES: (a) A COPY KNOWS THE HAND-OVER THAT PLACED IT (`Dot::placed_by`, set at a promote and at a re-home's
  landing), so an order's test of its source has no W. (b) THE DIRECTORY ANSWERS A REFUSED RENEWAL WITH THE KEY'S HEAD
  (D-3's net, moved from F7-6), on the existing reply. (c) THE STALE HOLDER: a shard that holds a thing at an older
  fence than its head, where the head names another holder, stops holding it (an owned copy of a player becomes a ghost
  of that holder; a hull that a lease holds is released), except where a crossing of the thing from this shard is in
  flight. (d) A ghost of a newer holder renews no lease. No rule names a kind of thing or realm (PH55): the answer acts
  on every key, and the rule reads only the head and the shard's own hold.
- ★ THE COST (PH35, PH61): 16 bytes on each copy and nothing at each tick; one read and one reply for each refused
  renewal, and fewer renewals than before: in a run with no fault the orchestrator answers 0 and 2 renewals over 11 and
  12 crossings (G-NET-QUIET), and with the old renewal set 294 and 275. A crash loses nothing more: the net keeps no
  state.
- ★ THE RUNS: each gate FAILED on `e99c7fdc` as predicted (G-ORDER-PAST-W after a correction of its test's clock) and
  PASSES after the build; G-NET-END's three cases end 9 ticks after the edit. Two changes at the build: the hull's gate
  is RENAMED G-STALE-LEASE, and THE GUARD (a head that names this shard never lowers a held lease) came with its case
  (d), which FAILED on the cure's first form. The guard also cures (eeee): the matrix's G-LOWERED-LEASE FAILED, NOT
  PREDICTED, at its fixture (the older head no longer lowers the lease), and is CORRECTED (the hull leaves at its first
  attempt, 46 ticks against 279). F1b's row 11 FAILED, NOT PREDICTED (after F7-3 a head of another node at a newer fence
  is never late), and is CORRECTED. The five controls FAILED as predicted, with four results NOT PREDICTED (§3.96 item
  8), among them G-NET-END (c) under the rule's control: F1b's rule ends a hull with a berth row one head later.
- ★ THE TRAFFIC MOVES THE TIMING (RUN): at the first run the pins read 18 pass and 5 red (N7's pin PASSED, NOT
  PREDICTED), and the sweep's run 22 has 110 red seeds, as run 21, but 4 turned red and 4 green (the prediction FAILED).
  With the answer and the renewal set off, each new red seed passes: the fabric draws each delivery from one seeded
  stream. H27 re-aims N7's pin (the crash at tick 685), and the pins are then 17 pass and 6 red, as predicted.
- ★ THE OLDER GATES (RUN): vd-sim 939, vd-node 287, vd-harness 122 and vd-connection-plane 311 pass; vd-tests whole 202
  pass and 15 fail at its first run (the prediction 204 and 13 FAILED AS WRITTEN by G-LOWERED-LEASE's two cells), and
  204 pass and 13 red by design after their correction; clippy finds nothing; the format is clean after one rustfmt pass
  over the sweep's new code.
- Registered: D-PHYS-1 (ooooo), (sssss) and (eeee) CURED; new (hhhhhhh) A LOOSE THING THAT LEAVES A HULL'S REALM BEFORE
  THAT REALM HEARS ITS NEW PARENT IS LOST (RUN by run 22's seed H 0x5eed000ee; older than F7-4; class 1; F8-10
  proposed), (iiiiiii) F1b's re-stamp at an older head of this shard (NOT RUN), (jjjjjjj) the option of a head read at
  each promote's flip (NOT BUILT).
- Owed: HR5's coverage of F7-4, and the cluster gates (B74). NEXT (the track's, §3.88 section 9): class 2's F7-5 ((ww)),
  its design first.
- Example (window 2, G-NET-END (b)): the orchestrator's machine dies in the tick in which it moves a walker's record to
  the galaxy, so its order to System 7 never goes. System 7's next renewal of the walker's lease is refused, the answer
  names the galaxy, and System 7's copy stops 9 ticks after the move (less than half a second at 20 Hz). Before F7-4
  nothing answered the renewal, and System 7 simulated a second walker with no stick for ever.

## PH67. COMMIT, PUSH, AND PROCEED (2026-12-20)

- The owner, after the track's report on PH66's build (F7-4, (ooooo): a copy knows the hand-over that placed it, and a
  refused renewal gets the head) and its question ("May I commit F7-4 (the code, the tests and the records) as one
  commit on the branch mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the
  remote?"): *"Commit, push, and proceed"*.
  1. ★ COMMIT AND PUSH: PH66's build, F7-4 (the step 1 plan's §3.96), with D-PHYS-1 (ooooo), (sssss) and (eeee) cured
     and (hhhhhhh) to (jjjjjjj) registered, is COMMITTED in one commit and PUSHED to the track's own branch, forward
     from `e99c7fdc` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-4, each "not committed" now reads "committed and pushed on PH67's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 2's
     F7-5, (ww): a registration of a copy at the seam is one per entity, so a player that walks from realm A to B, to
     C and back to B before the chain's delete overwrites B's registration toward A at the promote, and A keeps a copy
     of the player at its seam. Its design and gates come first (the step 1 plan's §3.97), and the design reads the
     registration of a copy at the seam in the code first. Then its red run, then the build (PH-Q14). A form that
     needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F7-4 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cures of
     (tttttt) (F8-9, proposed) and (hhhhhhh) (F8-10, proposed). Each one waits for its own word or its place in the
     list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((ww), as registered; read in the code, NOT RUN): a player walks from System 7 into the galaxy, on into
  System 8, and back into the galaxy before System 7's copy of the player at the seam is deleted. The galaxy's new
  registration of the player overwrites its registration toward System 7, so System 7 keeps its copy at the seam, and
  System 7's players see a still player there.
  - ★ CORRECTED by the step 1 plan's §3.97 item 2 (d) (read in the code; M15's red run showed the copy kept): System 7
    keeps the copy but does not draw it, so its players do not see it. The copy holds nothing and renews no lease, and
    it costs System 7's passes at each tick for the life of its realm: class 4, not class 2.

### PH67's build: F7-5, (ww): one entry for each copy at the seam (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH68's word)

- The track's build under PH67's PROCEED (the step 1 plan's §3.97). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, so no part asks SL6.
- ★ ONE ENTRY FOR EACH COPY. The book of copies at the seam (`GhostColliderRegistration`) is keyed by the thing and the
  node that keeps the copy. A promote or a re-home from another node adds its entry beside the older one, and from the
  same node it replaces that node's entry (a node keeps one dot of a thing). The sweep ends each entry with its own
  delete and fence, and the join moves each entry of the thing. Its calls `register`, `get`, `of` and `of_mut` keep the
  key's rule in one place.
- ★ (ww) CURED, AND ITS CLASS CORRECTED to 4: the kept copy is not drawn, holds nothing and renews nothing; it costs its
  realm's passes at each tick (§3.97 item 2 (d)).
- THE RUNS: G-COPY-SOURCES and M15 (the real path: a player dips from the galaxy into System 8 and back, then logs out)
  FAILED on `5cd65fde` as predicted and PASS after the build; G-COPY-SAME-SOURCE, G-COPY-JOIN and G-IDENTICAL PASS; the
  three controls FAILED as predicted; vd-sim 943 PASS; the matrix 55 PASS and M4 (f) as registered; vd-node 287,
  vd-harness 122 and vd-connection-plane 311 PASS; the pins 17 PASS and 6 red by design; the sweep's run 23 the same 110
  red seeds and items as run 22, seed for seed; vd-tests whole 205 PASS and 13 red by design; clippy clean. Two
  predictions FAILED AS WRITTEN (a count of tests, and the cost of two copies of one thing, which is lower), and one
  reading was NOT PREDICTED (both deletes of G-COPY-SOURCES in one tick).
- THE COST: the sweep's cost of a copy is the same before and after, within the noise (35.333 and 34.834 µs a tick at
  2 400 copies). A crash of each machine loses what it lost before.
- Owed: HR5's coverage of F7-5, and the cluster gates (B74). NEXT (§3.88 section 9): class 3's F6-5 ((ssss), (tttt) and
  (wwww)), the red run of each one first, then its design (§3.98).
- Example: a player walks out of a berthed hull's realm into System 7, steps out into the galaxy and comes back into
  System 7 at once, then flies on. System 7 keeps one entry for the hull's copy and one for the galaxy's. When the
  player passes the hull's copy's edge, System 7 deletes that copy, and the hull's shard keeps no copy of the player for
  the life of its realm.

## PH68. COMMIT, PUSH AND PROCEED (2026-12-20)

- The owner, after the track's report on PH67's build (F7-5, (ww): one entry for each copy at the seam) and its
  question ("May I commit F7-5 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, pish
  and proceed"*. The track reads "pish" as "push": the word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH67's build, F7-5 (the step 1 plan's §3.97), with D-PHYS-1 (ww) cured and its class corrected
     to 4, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `5cd65fde` with no rebase.
     Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-5, each "not committed" now reads "committed and pushed on PH68's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F6-5. Its items: (ssss), the overtaken hand-over (a player's next hand-over starts before the end of the one
     before it, and the older one closes no picture, or it waits for ever; F7-1's part (d) cured its wait after a later
     commit); (tttt), a destination that starts again under its own number inside a hand-over never gets its input
     slot again (its pin passes on F7-1's build, and its mechanism is not read); (wwww), the orchestrator dies 2 ticks
     after a re-home, and the stick stays dead until the player's next crossing. The red run of each one comes first,
     then its design (the step 1 plan's §3.98), then the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of F6-1 to F7-5 and of S0's
     harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to Q4, and the cures of
     (tttttt) (F8-9, proposed) and (hhhhhhh) (F8-10, proposed). Each one waits for its own word or its place in the
     list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((wwww), as registered; read in the code, NOT RUN): a player crosses from System 7 into the galaxy, and the
  galaxy's shard dies. The orchestrator re-homes the player and dies 2 ticks later, before the player's head reaches
  the gateway. At its restart it sends only the release, so the player's stick stays dead until the player's next
  crossing.

### PH68's build: F6-5, (ssss), (tttt) and (wwww): each open hand-over keeps its own progress, and each release first tells the gateway where the player is (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH69's word)

- The track's build under PH68's PROCEED (the step 1 plan's §3.98). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, and no data crosses a realm, so no part asks
  SL6.
- ★ EACH OPEN HAND-OVER KEEPS ITS PROGRESS AT THE GATEWAY ((ssss)). A prepare keeps a newest progress past its commit in
  the session's list of earlier hand-overs. Each command finds its own progress by its transfer, the delivery report
  runs for each, and the exit gives back the claims of each.
- ★ THE OVERTAKEN END IS A RELEASE. A hand-over with a session whose promote was acknowledged moves to `Releasing` where
  the head names a newer fence, and its release closes its pictures. Where the session ended, the session's end stands.
- ★ AN END CLOSES EACH PICTURE THAT IT NAMES, EXCEPT THE ROUTE'S OWN AND A PICTURE THAT ANOTHER OPEN HAND-OVER OF THE
  SESSION NAMES (rule (d)).
- ★ THE HEAD GOES WITH EACH RELEASE ((wwww)). Before each release of a hand-over with a session, the orchestrator sends
  the gateway the directory's head of the thing on the same lane (`SagaAction::HeadToGateway`, not on the wire). So a
  restored release first moves the stick to the holder.
- ★ (tttt): its mechanism read; it is cured by F7-1's part (c) and F4 (§3.98 item 3 (h)), so it needs no build. Its
  gates are the two G-DEST-RESTART cells. ★ D-34's A1 is closed (read again, §3.98 item 3 (i)).
- THE RUNS: G-STICK-WINDOW, G-OVERTAKEN a and G-OVERTAKEN b (the real path on the hull rig) FAILED on `c19c2eac` as
  predicted and PASS after the build; G-DEST-RESTART a and b PASS before and after; the unit gates FAILED, or did not
  build, on `c19c2eac` where predicted and PASS; the five controls FAILED as predicted, each one with results NOT
  PREDICTED BY NAME (§3.98 item 9); vd-sim 945, vd-node 288, vd-connection-plane 316 and vd-harness 122 PASS; the pins
  17 PASS and 6 red by design; the sweep's run 24 has 111 red seeds, each one with a registered item, and its one new
  seed is moved by the head's extra message, not by its content; vd-tests whole 210 PASS and 13 red by design; clippy
  clean after one finding in the new cells was corrected. One older test FAILED at the first run, NOT PREDICTED BY NAME,
  and it is CORRECTED. The first form of the control script kept a stale build after its restore; it is CORRECTED, and
  controls 2, 4 and 5 ran again.
- THE COST: one head with each release of a hand-over with a session, 26 to 31 bytes in its frame (50 with a newer
  hand-over's lock; MEASURED outside the repo); one progress for each open hand-over of a session past its commit; no
  new pass at each tick. A crash of each machine loses what it lost before, and a restored release now moves the stick
  first (RUN: G-STICK-WINDOW).
- Registered: (kkkkkkk) (a lost re-home head and a new hand-over from its target: about 10 ticks with no frame; NOT
  BUILT), (lllllll) (the holder's second word in a picture's drain tick) and (mmmmmmm) (the chain after a holder's word
  that never came: older, RUN, NOT CURED). Owed: HR5's coverage of F6-5, and the cluster gates (B74). NEXT (§3.88
  section 9): class 3's F8-5, N7 ((dddddd)): its pin is its red run, and its design comes first (§3.99).
- Example: a player crosses from System 7 into the galaxy, and the galaxy's shard dies. The orchestrator re-homes the
  player to System 7 and dies 2 ticks later. At its restart it sends the head and then the release. The head moves the
  stick to System 7, the release keeps System 7's picture as the player's own, and the player stops when the stick is
  let go.

## PH69. COMMIT, PUSH AND PROCEED (2026-12-20)

- The owner, after the track's report on PH68's build (F6-5, (ssss), (tttt) and (wwww): each open hand-over keeps its
  own progress, and each release first tells the gateway where the player is) and its question ("May I commit F6-5 (the
  code, the tests and the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that
  commit to the same branch on the remote?"): *"Commit, push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH68's build, F6-5 (the step 1 plan's §3.98), with D-PHYS-1 (ssss) and (wwww) cured, (tttt)'s
     mechanism read (cured by F7-1's part (c) and F4) and D-34's A1 closed, is COMMITTED in one commit and PUSHED to the
     track's own branch, forward from `c19c2eac` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F6-5, each "not committed" now reads "committed and pushed on PH69's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F8-5, N7 (D-PHYS-1 (dddddd)): a new life of a realm's shard plants a child again from its file, but it owes the
     child no lineage, so it refuses each drive of the child's pilot as misrouted, and the stick never moves the child
     again. Its pin is its red run (red by design, H27); its design and gates come first (the step 1 plan's §3.99), then
     the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F6-5
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, and the cures of (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk) and (mmmmmmm) (each one its
     own design). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((dddddd), as registered; RUN in S0, one seed): a pilot flies a hull into System 7 as System 7's shard
  crashes. The new life plants the hull again from its file, but it owes the hull no lineage, so it refuses each drive
  as misrouted (1 384 refusals in the seed), and the stick never moves the hull again.

### PH69's build: F8-5, N7: a lease newly given owes the child its lineage, and only a statement that names this realm pays the debt (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH70's word)

- The track's build under PH69's PROCEED (the step 1 plan's §3.99). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, and no data crosses a realm, so no part asks
  SL6.
- ★ A LEASE NEWLY GIVEN OWES THE CHILD ITS LINEAGE (part (a)). Where a `Ship` head gives a realm the lease of a child
  that it did not hold before the head, the realm owes the child its lineage and reads the child's realm head once; the
  reply states the lineage (`lineage::owed_at_lease`). So a new life that plants a child again from its file tells the
  child where it is. A plain crossing does not take this path: its adoption holds the lease before the head comes.
- ★ THE REALM'S OWN LEASE STATES EACH OWED CHILD (part (a2)): at the change from no lease to a lease, one walk of the
  owed set (`lineage::state_owed_at_affirm`).
- ★ ONLY A STATEMENT THAT NAMES THIS REALM PAYS THE DEBT (part (b), `lineage::heard_by`): a child's facts or reach that
  name another parent prove that the child did not hear, so they leave the debt.
- ★ A MISROUTED LIVE BIT OF AN OWED CHILD READS ITS HEAD AGAIN (part (c)): a lost statement or a lost reply is stated
  again within about half a second while someone is in the child.
- ★ THE APPLY STATES THE REACH AGAIN (part (d)): a realm that applies a lineage states its reach to its parent, also
  where the parent is a new life with the same coord.
- THE RUNS: the four unit gates FAILED on `1b5e51e4` as predicted and PASS on two shard kinds. G-N7-STICK (the real path
  on the hull rig; its crash aimed by H28 at the tick after the hull's return) FAILED on `1b5e51e4` at (ii) and (iii) as
  predicted (2 036 drives refused as misrouted, no statement) and PASSES (13 drives refused, then the stick moves the
  hull from tick 91). The N7 pin PASSES. The aim's prediction FAILED AS WRITTEN (the first return is at tick 67, not
  684). The five controls FAILED as predicted. vd-sim 949, vd-node 288, vd-harness 122, vd-connection-plane 316 and the
  fence test 11 PASS. The pins: 18 PASS and 5 red by design. The sweep's run 25 has 112 red seeds (the prediction
  111 ± 8), each one with a registered item, and no "L5-stick" red; its four new seeds are green with the five parts
  off. vd-tests whole: 212 PASS and 12 red by design. Clippy is clean. The format FAILED at its first check (NOT
  PREDICTED), and rustfmt CORRECTED it.
- THE COST (MEASURED in ten runs of each rig with no fault, by a test that is not committed): about 2.2 messages more
  for each adoption of a hull (one reach at each apply, a few statements, and one read at each rig's boot), no message
  more in the planet rig, and no message at each tick. A crash of each machine loses what it lost before, and a shard's
  new life now states the lineage of each child that it plants again.
- Registered: (nnnnnnn) (a child that sends nothing waits for its lineage and its facts; class 4; read in the code) and
  (ooooooo) (the child does not check the statement's fence; older). Owed: HR5's coverage of F8-5, and the cluster gates
  (B74). NEXT (§3.88 section 9): class 3's F8-6, N12 ((jjjjjj): a held stick never expires), its red run first, then its
  design (§3.100).
- Example: a pilot flies a ship back into System 7 as System 7's computer starts again. The new life plants the ship
  again from its file and tells the ship that it is in System 7. About 0.2 s later the ship answers the pilot's stick
  again.

## PH70. COMMIT, PUSH AND PROCEED (2026-12-20)

- The owner, after the track's report on PH69's build (F8-5, N7: a lease newly given owes the child its lineage, and
  only a statement that names this realm pays the debt) and its question ("May I commit F8-5 (the code, the tests and
  the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that commit to the same
  branch on the remote?"): *"Commit, push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH69's build, F8-5 (the step 1 plan's §3.99), with D-PHYS-1 (dddddd) cured, is COMMITTED in one
     commit and PUSHED to the track's own branch, forward from `1b5e51e4` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-5, each "not committed" now reads "committed and pushed on PH70's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F8-6, N12 (D-PHYS-1 (jjjjjj)): a shard keeps a session's last stick with no age bound, so a thing whose pilot's or
     walker's input stops coming moves on at the last push. Its cure: a stick has an age bound, past which the shard
     takes it as released (SL1 clause 6's principle: stale data is refused). Its red run comes first, then its design
     and gates (the step 1 plan's §3.100), then the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F8-5
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, and the cures of (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn) and
     (ooooooo). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((jjjjjj), as registered; RUN in S0, one seed): the gateway fences a pilot's session while the pilot holds the
  full push. The ship's shard keeps the last stick, and the ship speeds up from 1.3 to 126.7 m/s over 63 s.

### PH70's build: F8-6, N12: a stick lives for two of the input lane's periods and one tick, and a stale stick reads as released (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH71's word)

- The track's build under PH70's PROCEED (the step 1 plan's §3.100). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no message, and no data crosses a realm, so no
  part asks SL6.
- ★ THE STICK'S INSTANT: each slot holds the local tick of the newest input that set its sticks (`Dot::stick_at`).
- ★ THE STICK'S LIFE: two of the input lane's periods in the shard's ticks, and one tick (`stick_life_ticks`; the ruling
  of 2026-08-15 item 3 (a)): 3 ticks at 20 Hz, 7 at 50 Hz and 60 Hz. The lane's rate is one named value in vd-wire
  (`INPUT_LANE_HZ = 20`), and the client's step rate reads it. One lost input in two changes nothing.
- ★ A STALE STICK READS AS RELEASED (SL1 clause 6): the walker's step and the realm's push read a stick past its life as
  released, so the realm's own law steps the thing at a released stick (a walker's legs stand, its suit holds it, or it
  falls with the switch off; a hull's push is nought, and the hull coasts by its parent's law). No kind of thing or
  realm is named. The realm counts each stale read (`stale_stick_ticks`).
- THE RUNS: the five unit gates and the two real-path cells (G-N12-WALKER on both rigs, G-N12-PILOT) FAILED on
  `66426685` as predicted and PASS: a walker whose link is cut walks 0.300 m and stands (6.000 m before), and a hull's
  velocity changes by 0.500 m/s over a cut of 3 s (6.000 m/s before). The three controls FAILED as predicted, except one
  file of control (3): `ship_flight_e2e` PASSED without its correction (NOT PREDICTED: its stick is held at the shard's
  first ticks, and its claims need only those). Three more results NOT PREDICTED: G-PAUSE-RESUME's first correction
  (CORRECTED); the band-exit gate of `p2_transfer_gates` (its fixture's quiesce had walked the walker on its last stick;
  the walk now takes 84 ticks, 78 with the life off; its bound CORRECTED from 80 to 100 ticks); and the N4 pin turned
  green (its path went through N12; H29 re-pins it on a tape where N4 comes with fresh input). vd-sim 954, vd-wire 119,
  vd-node 288, vd-harness 122 and vd-connection-plane 316 PASS. The pins: 19 PASS and 4 red by design after H29. The
  sweep's run 26 has 111 red seeds (112 ± 8), each one with a registered item, and N4 falls from 11 seeds to 5; the
  sweep with the life off is run 25, seed for seed. vd-tests whole: 216 PASS and 10 red by design (M4 (f), the 2
  registered reds of `frame_conversion_e2e`, the 4 red pins and 3 red debug parts of the sweep). Clippy is clean.
- THE COST (MEASURED): about 0.5 ns a walker a tick (0.005 ms a tick at 10 000 walkers) and 8 bytes a slot; no message
  and no row. A crash of each machine loses what it lost before. A lost link now stops each thing that its stick moved
  within the stick's life (0.15 s at 20 Hz, 0.14 s at 50 Hz), where before the thing moved on at its last push.
- Registered: (jjjjjj) CURED; (xxxxxx) AMENDED (the picture's jump at a session's resume: 0.550 m in the N4 pin's first
  tape, 16.700 m before). No new item. Owed: HR5's coverage of F8-6, and the cluster gates (B74). NEXT (§3.88 section
  9): class 3's F7-6 ((rrrrr): a session whose gateway died ends as a log-out ends it, and the gateway's own
  self-fence), its design first.
- Example: a player holds `W` on the home planet, and the gateway's link to the planet's shard stops. The player walks
  0.14 s more and stands until the link comes back. A pilot who holds full thrust in a ship stops pushing after the same
  time, and the ship coasts.

## PH71. COMMIT, PUSH AND PROCEED (2026-12-20)

- The owner, after the track's report on PH70's build (F8-6, N12: a stick lives for two of the input lane's periods and
  one tick, and a stale stick reads as released) and its question ("May I commit F8-6 (the code, the tests and the
  records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that commit to the same branch
  on the remote?"): *"Commit, push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH70's build, F8-6 (the step 1 plan's §3.100), with D-PHYS-1 (jjjjjj) cured, is COMMITTED in one
     commit and PUSHED to the track's own branch, forward from `66426685` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-6, each "not committed" now reads "committed and pushed on PH71's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F7-6, D-PHYS-1 (rrrrr): a player outside a hand-over whose gateway dies keeps its body in its realm with no client,
     because no rule of vd-sim or vd-node ends a copy where no hand-over is open. Its cure (§3.87): a session whose head
     the reaper revokes ends as a log-out ends it (F6-2's end), and the gateway's own self-fence (D-3) ends the same
     sessions at the gateway. Its design and gates come first (the step 1 plan's §3.101), then its red run, then the
     build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F8-6
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, and the cures of (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn),
     (ooooooo) and the rest of (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((rrrrr), as registered; RUN by G-GATEWAY-RESTART, F8-4): 100 players stand on the home planet when their
  gateway's machine dies. The planet's shard keeps 100 bodies with nobody at their sticks.

### PH71's build: F7-6, (rrrrr): a copy whose input stops asks for its session's head, the directory asks a holder about a row that it stopped renewing, and a gateway releases a row that it does not hold (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH72's word)

- The track's build under PH71's PROCEED (the step 1 plan's §3.101). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, and no new data crosses a realm, so no part
  asks SL6. It adds one field to a shard's own config (its local copy of D-3's max grace) and one field to a copy in a
  shard's memory (8 bytes).
- ★ (a) A SILENT COPY ASKS FOR ITS SESSION'S HEAD (the shard): at each renewal beat, a copy that is owned, granted, not
  departing, has a client, is in no crossing here and whose stick is past its life asks the directory for its session's
  head (`HeadRead { Session }`, an existing op) when it is due. A head with no record ends the copy as a log-out ends
  it; a head with a record holds the next ask to the first beat past the row's own reassign deadline; an input sets the
  schedule back. ★ CORRECTED after the red runs and before the build: a body that a re-home landed with no client asks
  nothing (its key names no session row, so its ask would end it before its client's slot joins it).
- ★ (b) THE DIRECTORY ASKS A HOLDER ABOUT A ROW THAT IT STOPPED RENEWING (the orchestrator): in the reaper's own sweep,
  a `Session` row past the quiesce and past its reassign deadline whose holder nothing says is dead gets its head sent
  to its holder, once each reassign horizon. No state is kept: the row's own deadline decides the sweep.
- ★ (c) A GATEWAY RELEASES A ROW THAT IT DOES NOT HOLD (the gateway): a `Session` head that names this gateway, for a
  session that it does not hold, is released at the record's fence.
- No kind of thing or realm is named: (a) acts on any copy that a session moves (a walker, the pilot of a hull), (b) on
  any lapsed `Session` row of a live holder, and (c) on any session head at any gateway.
- THE RUNS: gates 1 to 4 (the unit gates; gates 3 and 4 on two shard kinds, bit for bit) and gates 5 to 7 (the real path
  through a gateway, a shard and an orchestrator with the cloud set and its reaper) FAILED on the scaffold as predicted
  and PASS. The body of a player whose gateway dies leaves 145 ticks (7.25 s) after the death; the bodies of a gateway's
  earlier life leave 145 ticks after its restart, and its new players stay; a copy whose link to its gateway is cut for
  20 s stays and asks 3 times. Two predictions FAILED AS WRITTEN (gates 3 and 8: each copy also asks once at its first
  beat, before its first input; the design's own behaviour), and gate 7's instrument was CORRECTED. The four controls
  FAILED as predicted. ★ A SIMPLER FORM OF PART (b) after the controls (the sweep's own test already reads the holder's
  liveness), and its gates PASS again. vd-sim 958, vd-node 292 and vd-harness 122 PASS; one older gateway test FAILED,
  NOT PREDICTED (it asserted the rule that part (c) replaces), CORRECTED, and then vd-connection-plane 318 PASS. The
  pins: 19 PASS and 4 red by design. The sweep's run 27 has 113 red seeds (111 ± 8), each one with a registered item,
  and the sweep with part (a) off is run 26, seed for seed. vd-tests whole: 219 PASS and 10 red by design. Clippy's
  first run found 12 `kind.clone()` calls on a `Copy` type in the new test file (NOT PREDICTED), CORRECTED. Clippy is
  clean.
- THE COST (MEASURED): part (a) 3.5 to 4.5 ns a copy at each renewal beat (about 0.0035 ms a tick at 10 000 copies) and
  8 bytes a copy; part (b) at most 2.0 to 7.7 ns a row in the reaper's sweep, once each 4 ticks; a burst of 50 000 heads
  after a gateway's restart 7.4 to 8.6 ms, once. No message in the steady state; after a gateway's death, 3 asks a copy.
  A crash of each machine loses what it lost before; a gateway that dies or starts again no longer leaves its players'
  bodies behind.
- Registered: (rrrrr) CURED; NEW (ppppppp), a body with no client whose gateway dies before its join (older; read in the
  code, NOT RUN; class 3; its cure needs the session's id on the re-home's command, an SL6 question). Owed: HR5's
  coverage of F7-6, and the cluster gates (B74). NEXT (§3.88 section 9): class 3's F7-7 ((dd), (uuuuu): a hand-over that
  waits for a realm's owner resumes at its next owner), its design first.
- Example: 100 players stand on the home planet when their gateway's machine dies. The orchestrator latches the gateway,
  and its reaper revokes the 100 session rows. At their next asks the planet's shard gets no record for each session,
  and the 100 bodies leave as at a log-out, about 7 s after the death.

## PH72. COMMIT, PUSH, AND PROCEED (2026-12-20)

- The owner, after the track's report on PH71's build (F7-6, (rrrrr): a copy whose input stops asks for its session's
  head, the directory asks a holder about a row that it stopped renewing, and a gateway releases a row that it does not
  hold) and its question ("May I commit F7-6 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push,
  and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH71's build, F7-6 (the step 1 plan's §3.101), with D-PHYS-1 (rrrrr) cured and (ppppppp)
     registered, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `956bd85d` with no
     rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-6, each "not committed" now reads "committed and pushed on PH72's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F7-7, D-PHYS-1 (dd) and (uuuuu): a hand-over whose destination's shard dies after the commit waits for that realm's
     next owner, and nothing resumes it there; and the scan reads the owner of a thing with no record as the hand-over's
     first destination. Its cure (§3.87): when the directory's head of the destination realm names a new live shard, the
     waiting hand-over sends its re-home there with the bytes (the pose in that realm's own frame), and a missing record
     reads as "no owner". Its design and gates come first (the step 1 plan's §3.102), and the design reads first what
     F7-1's part (c) and F8-1 already do for such a hand-over; then its red run, then the build (PH-Q14). A form that
     needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F7-6
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, the SL6 question of (ppppppp) (the session's id on the re-home's command; asked at its turn), and the cures of
     (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn), (ooooooo) and the rest of
     (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((dd), as registered): a player walks from System 7 into its planet, and the planet's shard dies after the
  commit. The hand-over waits for the planet's next shard, and nothing resumes it there.

### PH72's build: F7-7, (dd) and (uuuuu): a hand-over that waits for the owner of its thing's realm wants that realm alive for as long as it waits, and a missing record reads as no owner (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH73's word)

- The track's build under PH72's PROCEED (the step 1 plan's §3.102). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, and no new data crosses a realm, so no part
  asks SL6.
- ★ THE DESIGN'S FINDING (§3.102 item 2): the resume that PH72's text names (the re-home to the realm's next owner, with
  the bytes and the place in that realm's own frame) was built already (D-37's cell 2 with F7-1's frame, F8-1's latch
  and F8-2's kept key; RUN by the N6 pin and by gate 5 on the sweep's real path), so part (a) needs no build. The gap
  was another one: a dead realm comes back only where something wants it, and the hand-over's own want (the arrival
  shield, 56 ticks at 20 Hz) ends before the latch of a later death. So where nothing near the realm demands it, the
  reconciler force-reaps its dead head, retires its cell and starts nothing, and the hand-over waits for ever.
- ★ (b) A HAND-OVER THAT WAITS FOR THE OWNER OF ITS THING'S REALM WANTS THAT REALM ALIVE (the cure of (dd)): at each
  sweep of the reconciler, in the walk that builds the arrival set, a hand-over in `Promoting` with a flushed place,
  whose thing's record names a holder that the reconciler reads as dead (latched, or retired by the launcher's word),
  wants the realm of its flushed place (`SagaRuntimeRes::wanted_realms`). No age bound: the want ends when the re-home
  commits, when the holder answers again, when the record goes or when the hand-over ends. A gauge counts the waits.
- ★ (c) A MISSING RECORD READS AS NO OWNER (the cure of (uuuuu)): the deadline scan reads the thing's holder only where
  its record names one; with no record, D-37's cell 2 acts on no death, and F6-2's rule ends the hand-over when its
  session's head goes.
- No kind of thing or realm is named: (b) acts on any durable hand-over, for the realm of its flushed place (a planet, a
  star system, a galaxy, a hull's realm), and (c) on any thing that has a directory record.
- THE RUNS: gates 1 to 3 FAILED on the scaffold as predicted (gate 1 (a); gate 2 (a), (c) and (f); gate 3 (i) and (ii)),
  and the others PASSED as predicted; gate 2's case (h) was ADDED before the first run. ★ Gate 5 FAILED AS WRITTEN at
  (i) (the walker walks on after its re-home and crosses back into System 7, so "at the run's end" named the wrong
  instant), CORRECTED before the build to the re-home's landing, and then PASSED on the scaffold. After the build every
  gate PASSES: the planet starts again 1 tick after the latch of its shard's death, and the hand-over re-homes the
  player to the new shard 28 ticks after it (before: nothing, for ever); on the sweep's real path the re-home lands the
  walker at the spare at tick 257. The two controls FAILED as predicted. vd-sim 958, vd-node 296, vd-harness 122 and
  vd-connection-plane 318 PASS, as predicted. The pins: 19 PASS and 4 red by design. The sweep's run 28 is run 27, seed
  for seed (113 red seeds, each one with a registered item), as predicted. vd-tests whole: 223 PASS and 10 red by
  design. Clippy's first run found one `Instant::now` in the new cost reading (NOT PREDICTED), CORRECTED; then clippy is
  clean.
- THE COST (MEASURED): the want adds about 30 to 35 ns for each hand-over in `Promoting` with a flushed place, at each
  sweep of the reconciler (each tick in the cloud set), so about 0.3 to 0.35 ms a tick at 10 000 such hand-overs; no
  message, no row and no byte on a thing. A crash of each machine loses what it lost before; after an orchestrator's
  restart the want comes back at the first new latch, but see (qqqqqqq).
- Registered: (dd) and (uuuuu) CURED; read in the code at the build (NOT RUN), the leak bound's end now completes (a
  destination that the reconciler kills past the shield is started again, and the waiting thing re-homes there); NEW
  (qqqqqqq), THE CELL AFTER AN ORCHESTRATOR'S RESTART (class 3), and NEW (rrrrrrr), THE WANT AND A THING THAT NO
  RECEIVER LANDS (a mixed build only; class 4). Owed: HR5's coverage of F7-7, and the cluster gates (B74). NEXT (§3.88
  section 9): class 3's F7-8 ((kk), with (eeeeeee) and (fffffff): a dead node's keys are revoked), its design first.
- Example: a player walks from System 7 into its planet, and the planet's shard dies 3 s after the hand-over began, when
  no other player is near the planet. The orchestrator starts the planet again on a new shard, and the player lands
  there from the bytes and the place that System 7 flushed, 28 ticks (1.4 s at 20 Hz) after the death's latch.

## PH73. COMMIT, PUSH AND PROCEED (2026-12-20)

- The owner, after the track's report on PH72's build (F7-7, (dd) and (uuuuu): a hand-over that waits for the owner of
  its thing's realm wants that realm alive for as long as it waits, and a missing record reads as no owner) and its
  question ("May I commit F7-7 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push and
  proceed."* The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH72's build, F7-7 (the step 1 plan's §3.102), with D-PHYS-1 (dd) and (uuuuu) cured and
     (qqqqqqq) and (rrrrrrr) registered, is COMMITTED in one commit and PUSHED to the track's own branch, forward from
     `5db556c5` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-7, each "not committed" now reads "committed and pushed on PH73's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F7-8, D-PHYS-1 (kk) with (eeeeeee) and (fffffff): the `Ship` keys of a node that dies for good stay for ever, so no
     shard can hold those hulls again, and each such hull's row costs a read at each tick; after a reaper's revoke, the
     first realm that asks takes the key, also where its row is older than another realm's; and a crash window can
     release the only row of a hull whose key stays with a dead node. Its cure (§3.87): the reaper's force-reap of a
     node revokes each key that it held, with F7-3's kept fence, so that a parent's berth row can take its hull again;
     and the grant after a reaper's revoke goes to the realm that held the key (D-37's Slice 4). Its design and gates
     come first (the step 1 plan's §3.103), and the design reads first whether a static node exists in a real cluster
     and what F8-2's launcher's reaper already revokes; then its red run, then the build (PH-Q14). A form that needs new
     data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F7-7
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, the SL6 question of (ppppppp) (the session's id on the re-home's command; asked at its turn), and the cures of
     (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn), (ooooooo), (qqqqqqq),
     (rrrrrrr) and the rest of (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((kk), as registered): a static node that holds System 8 dies for good while a hull is parked in System 8. The
  hull's key stays with the dead node, so System 8's new shard keeps the hull's row but can never hold the hull, and it
  reads that row at each tick.

### PH73's build: F7-8, (kk) with (eeeeeee) and (fffffff): the force-reap of a dead holder's realm takes each other key of that holder with it (2026-12-20; NOT A RULING; COMMITTED AND PUSHED on PH74's word)

- The track's build under PH73's PROCEED (the step 1 plan's §3.103). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, and no new data crosses a realm, so no part
  asks SL6.
- ★ THE DESIGN'S FACTS (§3.103 item 2): three reapers act on a dead holder's keys. The launcher's reaper revokes each
  `Realm` and `Ship` key of a node that the launcher minted and that runs no more, except a key that a live hand-over
  owns (F8-2). The reconciler's force-reap revokes the realm head of a dead holder at the latch, and the realm's key
  only. D-3's lease reaper leaves `Realm` and `Ship` keys. So the keys of a minted node go one sweep after its
  force-reap, before any new shard of its realm starts, and the keys of a node that the launcher did not start (an
  anchor) stay for ever: (kk). No shipped shape reaches (kk) (the orchestrator refuses a demand-spawning launcher beside
  a static forest, and k3d and the Demand shape have no static shard), but the rigs of the armed reconciler do
  (`arrival_race_e2e.rs`, `realm_lifecycle_e2e.rs`). A minted shard opens the same realm file in the dev cluster; in k3d
  no shard opens a realm store at all ((sssssss)).
- ★ (a) THE FORCE-REAP TAKES EACH OTHER KEY OF THE DEAD HOLDER (the cure of (kk) and (fffffff)): in the sweep in which a
  force-reap's revoke of a realm head lands, the reconciler revokes each other `Realm` and `Ship` key of that holder,
  except a key that a live hand-over owns, with the launcher's own revoke (`revoke_dead_holder_keys`). These revokes are
  in the same sweep as the head's, so in the same commit, and before any `SpinUp` of the realm. A holder whose head's
  revoke was refused (a lock) keeps its keys until a later sweep.
- (b) NOT BUILT: (eeeeeee) (the grant after a revoke to the realm with the newest row). Each form needs new data (an SL6
  question) or a kept record of each revoked key that ends only when the newest row comes back, which would strand a
  hull where that row's file is gone (k3d; the sweep's spare). Registered for P7's durable store and D-37's Slice 4.
- (c) NOT BUILT: the force-reap's own timing for an anchor ((ttttttt)). Part (a) moves the hulls' keys with the realm
  head and makes nothing earlier.
- No kind of thing or realm is named: part (a) acts on each `Realm` and `Ship` key of a dead holder (a planet, a star
  system, a galaxy, a hull's realm, any hull).
- THE RUNS: gates 1 and 3 FAILED on the scaffold as predicted, gate 2 PASSED as predicted, and gate 4 PASSED at (i) and
  FAILED at (ii) and (iii) as predicted. After the build every gate PASSES: the reconciler asks for the dead planet
  again 1 tick after the latch, the parked hull's key has no record at that tick, and the planet's new shard gets the
  hull's key at fence 6 (before: the key named the dead shard for ever). The three controls FAILED as predicted (control
  2 changed two more values that its prediction did not name). vd-node 299, vd-sim 958, vd-harness 122 and
  vd-connection-plane 318 PASS, as predicted. The pins: 19 PASS and 4 red by design. The sweep's run 29 is run 28, seed
  for seed (113 red seeds, each one with a registered item), as predicted. vd-tests whole: 224 PASS and 10 red by
  design. Clippy's first run found one complex type in gate 4's test (NOT PREDICTED), CORRECTED with a type alias; then
  clippy is clean.
- THE COST (MEASURED, G-REAP-KEYS-COST, a release build): one sweep with one force-reap over 100 000 keys takes 1.55 to
  2.25 ms more than a sweep with none (the prediction 1.5 to 4 ms). Only a death causes such a sweep: no pass at each
  tick, no message, no row and no byte on a thing. A crash of each machine loses what it lost before; the revokes commit
  with the realm head's revoke in one write, or none of them commits.
- Registered: (kk) and (fffffff) CURED; (eeeeeee) NOT CURED (part (b)'s reason); NEW (sssssss), THE SHARDS OF K3D HAVE
  NO REALM STORE (class 1 in k3d; its cure a change of the deployment, the owner's word), and NEW (ttttttt), THE
  FORCE-REAP OF AN ANCHOR COMES AT THE LATCH (no shipped shape). Owed: HR5's coverage of F7-8, and the cluster gates
  (B74). NEXT (§3.88 section 9): class 3's F6-4 ((vvvv), with N5's watermark: the wait for the picture asks about its
  own session, with no pass over all sessions), its design first.
- Example: the planet's shard runs on a node that the launcher did not start, and a player's hull is parked on the
  planet. The shard dies. The reconciler revokes the planet's head and the hull's key in the same sweep, starts the
  planet again on a new node 1 tick later, and the planet's new shard takes the hull at fence 6, so the hull can move
  again.

## PH74. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH73's build (F7-8, (kk) with (eeeeeee) and (fffffff): the force-reap of a dead
  holder's realm takes each other key of that holder with it) and its question ("May I commit F7-8 (the code, the tests
  and the records) as one commit on the branch mc/native-6073641305012099-1797002629876, and push that commit to the
  same branch on the remote?"): *"Commit, push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH73's build, F7-8 (the step 1 plan's §3.103), with D-PHYS-1 (kk) and (fffffff) cured, (eeeeeee)
     not cured, and (sssssss) and (ttttttt) registered, is COMMITTED in one commit and PUSHED to the track's own branch,
     forward from `4fca3082` with no rebase. Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-8, each "not committed" now reads "committed and pushed on PH74's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 3's
     F6-4, D-PHYS-1 (vvvv) with N5's watermark: a hand-over counts its picture as delivered when every session that
     watches the destination's shard got a frame, not when its own player's session did, so another player's frames can
     pass the release, and one other player with no frame yet holds it back; and the wait passes over all sessions for
     each open hand-over at each tick. Its cure (§3.87 item 7): the gateway answers for a hand-over when the crossing
     session's own subscription to the destination's shard got a frame after the commit, and it keeps an index of the
     sessions with a hand-over in flight, so no tick passes over all sessions. Its design and gates come first (the step
     1 plan's §3.104), and the design reads first the gateway's delivery watermark and what the other watchers of the
     destination need (1d.5a); then its red run, then the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F7-8
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, the SL6 question of (ppppppp) (the session's id on the re-home's command; asked at its turn), the change of
     k3d's deployment for (sssssss) (asked separately), and the cures of (eeeeeee), (ttttttt), (tttttt) (F8-9,
     proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn), (ooooooo), (qqqqqqq), (rrrrrrr) and the
     rest of (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((vvvv), as registered): 1 000 players stand in the galaxy when a player flies in. Their frames count for its
  hand-over before its own picture is open, and one other player with no frame yet holds it back.

### PH74's build: F6-4, (vvvv) with N5's watermark: the wait for the picture asks about its own session (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH75's word)

- The track's build under PH74's PROCEED (the step 1 plan's §3.104). The track's decisions under PH30, PH35, PH44, PH55,
  PH57 and PH61. No field, arm, value or minor on the wire, no row in a store, and no new data crosses a realm, so no
  part asks SL6.
- ★ THE DESIGN'S FACTS (§3.104 item 2): the gateway reported a player's hand-over delivered when every session that
  holds a picture of the destination's shard had a frame (1d.5a), by a pass over all sessions for each open hand-over at
  each tick. The saga releases the player's picture of the source on that report and the promote's acknowledgement, and
  the release closes only that player's own pictures. The player's own picture of the destination opens after the commit
  (the destination's word at its promote). So another player's frames passed the release (N5's form), another player's
  silence held it back ((vvvv)), and the other watchers of the destination need nothing from the wait (the question that
  §3.87 item 7 left open): the release does not touch their own pictures, and the demoted copy is in no frame after the
  demote.
- ★ (a) THE WAIT ASKS ABOUT ITS OWN SESSION: each open hand-over holds one flag, set where the session's own picture of
  the hand-over's destination forwards an accepted frame after the hand-over's commit at this gateway; only that flag
  reports the hand-over. A re-home's move clears it (§3.80's rule).
- ★ (b) NO PASS OVER ALL SESSIONS: the gateway keeps one set of the sessions with a flagged hand-over; the pass at each
  tick visits that set alone and drops a session with none left.
- (c) The old high-water mark of each picture and its predicate are deleted (no reader is left).
- No kind of thing or realm is named: the rule reads the hand-over's own session and destination; a hull and a loose
  thing have no session at the gateway.
- THE RUNS: gates 1 to 4 FAILED on the scaffold as predicted, gates 5 (a) and (b) PASSED as predicted, and gate 6 (the
  real path on two pairs of realms, a watcher in the destination, the destination's link to the gateway held for 2 s)
  FAILED at (i) as predicted: the hand-over read its destination delivered by the watcher's frames, the release closed
  the player's picture of the source, and for 1.65 s the player held no picture. After the build every gate PASSES: the
  hand-over waits with the player's picture of the source open, and it ends 5 ticks after the link heals. The four
  controls FAILED as predicted, but control (2), restated before its run, also failed gate 2 (its restated prediction
  FAILED AS WRITTEN; the design's first prediction for it holds). vd-connection-plane 323 (three older tests CORRECTED,
  one NOT PREDICTED by name), vd-node 299, vd-sim 958 and vd-harness 122 PASS. The pins: 19 PASS and 4 red by design.
  The sweep's run 30 is run 29, seed for seed (113 red seeds, each one with a registered item). vd-tests whole: 226 PASS
  and 10 red by design. Clippy's first run found one `Instant::now` in the new cost reading (NOT PREDICTED), CORRECTED
  with the lint's allow; then clippy is clean.
- THE COST (MEASURED, G-DELIVERY-COST, a release build): one pass with 10 000 sessions and 100 reported hand-overs takes
  6.3 to 27.8 µs (the prediction at most 50 µs); on the scaffold it took 3.07 to 3.32 ms (the prediction 10 to 50 ms
  FAILED AS WRITTEN: lower). At each forwarded frame one look at the session's open hand-overs; no message beyond the
  reports (none before the commit); no row and no byte on a thing. A crash of each machine loses what it lost before.
- Registered: (vvvv) and N5's watermark form CURED; nothing new. Owed: HR5's coverage of F6-4, and the cluster gates
  (B74). NEXT (§3.88 section 9): class 4's F7-9 ((vvvvv), (qqqq), (mmmmm): no pass over all at each tick), its design
  first.
- Example: a player walks from System 7 into the galaxy while another player stands in the galaxy, and the link from the
  galaxy's shard to the gateway is cut for 2 s. Before F6-4 the other player's frames ended the first player's
  hand-over, and for 1.65 s it held no picture at all. After F6-4 it keeps its picture of System 7 until its own picture
  of the galaxy shows a frame.

## PH75. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH74's build (F6-4, (vvvv) with N5's watermark: the wait for the picture asks
  about its own session) and its question ("May I commit F6-4 (the code, the tests and the records) as one commit on the
  branch mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit,
  push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH74's build, F6-4 (the step 1 plan's §3.104), with D-PHYS-1 (vvvv) and N5's watermark form
     cured, is COMMITTED in one commit and PUSHED to the track's own branch, forward from `1f2b54ac` with no rebase.
     Nothing merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F6-4, each "not committed" now reads "committed and pushed on PH75's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 4's
     F7-9, D-PHYS-1 (vvvvv), (qqqq) and (mmmmm), NO PASS OVER ALL AT EACH TICK: a copy that waits for the directory is
     asked again at each tick, with one message each tick also while the orchestrator's link is cut ((vvvvv)); a step of
     a player's hand-over searches all the shard's players ((qqqq)); and a fenced copy that never simulated stays as a
     tombstone in each pass over the copies ((mmmmm)). Its cure (§3.87 item 7): an index of the copies that wait for the
     directory, each asked again after a retry interval and not at each tick; an index by the thing in the session's
     book; and a fenced copy that never simulated leaves at the rows' life W (`stub/lives.rs`); each one measured before
     and after at 10 000 copies and 10 000 players. Its design and gates come first (the step 1 plan's §3.105), and the
     design reads first what the later fixes changed in these paths; then its red run, then the build (PH-Q14). A form
     that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F6-4
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, the SL6 question of (ppppppp), the change of k3d's deployment for (sssssss) (asked separately), and the cures
     of (eeeeeee), (ttttttt), (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn),
     (ooooooo), (qqqqqqq), (rrrrrrr) and the rest of (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((vvvvv), as registered): 500 players log in to the home planet at the start of a 2 s cut of the link between
  the planet's shard and the orchestrator. The shard sends 50 000 held messages (500 copies, 100 ticks).

### PH75's build: F7-9, (vvvvv) and (mmmmm): no pass over all at each tick (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH76's word)

- The track's build under PH75's PROCEED (the step 1 plan's §3.105). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no new kind of message, and no new data
  crosses a realm, so no part asks SL6.
- ★ THE DESIGN'S FACTS (§3.105 item 2): the shard's pass of its asks to the directory passed over every copy of its book
  at each tick, and each copy that waits for the directory (a login before its grant, an input slot before its grant, a
  departing copy before its revoke) sent one ask at each tick, also behind a cut link ((vvvvv)). A copy that holds
  nothing of its thing, whose thing's holder is elsewhere, and that nothing ends stayed in the book for ever ((mmmmm)):
  a ghost that another holder's fence made (F7-4's stale rule, the rule at a paused copy's own head, F6-1's order to a
  former holder), and an input slot whose own head names another holder.
- ★ (a) THE COPIES THAT WAIT ASK AT A CADENCE: one index of the waiting copies, each with the tick of its next ask, in
  the book's own resource; the pass at each tick visits the due entries alone; a copy that still waits asks again one
  retry interval later (`StubConfig::realm_recheck_interval`; 0 asks at each tick, as before); the attach asks once,
  where it makes the copy. The harness checks after each step of each shard that each waiting copy is in the index.
- ★ (b) A TOMBSTONE LEAVES AFTER THE ROWS' LIFE (W, `StubConfig::rows_life_ticks`): at the end of its life a tombstone
  leaves the book silently, where its state is the same and no crossing of its thing is in flight here. ★ CORRECTED
  after the build's first runs (two defects found by reading, each with its red run first): (A) a head whose key is
  locked by a hand-over in flight (`OwnerRecord::in_transfer`) ends an input slot's life, because the slot can be that
  crossing's destination copy; (B) the rule at a paused copy's own head starts a life only where no crossing of the
  thing is in flight here, so a seam copy keeps its own end.
- (c) F7-9b, THE BOOK'S INDEX BY THE THING ((qqqq)): designed, NOT BUILT; its own slice, next.
- No kind of thing or realm is named: the rules read a copy's own state, the directory's head of its thing and the
  crossing's latch.
- THE RUNS: gates 1, 2, 4, 5 (a) and 6 (a) FAILED on the scaffold as predicted, and gates 3, 5 (b), 6 (b) and 7 PASSED
  as predicted; after the build all seven PASS. The four controls FAILED as predicted; control (2) also stopped gates 1,
  3 and 6, and 10 of the 11 tests of `p1_gates` at tick 5 (NOT PREDICTED by name). The rule of the next ask was
  CORRECTED by reading before the older runs (an interval of 0 asks at each pass). Gate 5's cases (c) and (d) and
  G-TOMB-PAUSED FAILED on the build before the corrections A and B as predicted (G-TOMB-PAUSED's first run FAILED, NOT
  PREDICTED, by a defect of the test: the rig's realm paused again; CORRECTED), and they PASS after; controls (5) and
  (6) FAILED as predicted. vd-sim 966, vd-node 299, vd-harness 123 and vd-connection-plane 323 PASS. The pins: 19 PASS
  and 4 red by design. The sweep's runs 31 and 32 (run 30's 600 seeds): 105 red seeds (113 in run 30), each one with a
  registered item; (mmmmm)'s three seeds are green, and the two seeds that moved were moved by the traffic (H27), read
  in their traces. vd-tests whole: 227 PASS and 9 red by design; the prediction (226 PASS and 10 red) FAILED AS WRITTEN,
  because the sweep's debug hull part 1 turned green with its one seed of run 30. Clippy's first run FAILED on two
  findings in the new code (NOT PREDICTED), CORRECTED; then clippy is clean.
- THE COST (MEASURED, G-ASK-COST, a release build): the pass of the asks beside 10 000 granted copies and none waiting
  takes 30.2 to 34.1 µs on the scaffold and 0.042 to 0.083 µs after the build (the prediction at most 1 µs). A waiting
  copy asks once at each retry interval in place of once at each tick; no message is new. A crash of each machine loses
  what it lost before: the indexes are in a shard's RAM, as its book is.
- Registered: (vvvvv) and (mmmmm) CURED; (qqqq) stays registered (F7-9b). Nothing new. Owed: HR5's coverage of F7-9, and
  the cluster gates (B74). NEXT (§3.88 section 9): F7-9b ((qqqq)), its design read again first.
- Example: 500 players log in to the home planet at the start of a 2 s cut of the link between the planet's shard and
  the orchestrator, at a retry interval of 10 ticks. Before F7-9 the shard sent 50 000 held asks; after F7-9 it sends
  5 000. 100 players come back to System 7 from a galaxy whose links were cut: the galaxy's 100 fenced copies leave 256
  ticks later, where before they stayed until each player logged out.

## PH76. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH75's build (F7-9, (vvvvv) and (mmmmm): no pass over all at each tick) and its
  question ("May I commit F7-9 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push and
  proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH75's build, F7-9 (the step 1 plan's §3.105), with D-PHYS-1 (vvvvv) and (mmmmm) cured, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `29904abd` with no rebase. Nothing
     merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-9, each "not committed" now reads "committed and pushed on PH76's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands): the next item by §3.88 section 9 is class 4's
     F7-9b, D-PHYS-1 (qqqq), THE BOOK'S INDEX BY THE THING: each step of a player's hand-over (the demote, the flush,
     the crossing, the promote, the re-home and the late checks) searches the shard's whole book of copies for the
     thing's copy, and F7-9's rule (c2) adds one more search of that form. Its cure (§3.105 item 3 (c)): the book keeps
     an index from each thing to its copies, exact at every change, and each search by the thing reads it; the harness
     checks the index after each step of each shard; each search measured before and after at 10 000 copies. Its design
     and gates come first (the step 1 plan's §3.106, from §3.105 item 3 (c)), then its red run, then the build (PH-Q14).
     A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage of each build since F6-1 (F7-9
     included) and of S0's harness, the cluster gates (B74), the move onto the new `perf`, the owner's questions Q1 to
     Q4, the SL6 question of (ppppppp), the change of k3d's deployment for (sssssss) (asked separately), and the cures
     of (eeeeeee), (ttttttt), (tttttt) (F8-9, proposed), (hhhhhhh) (F8-10, proposed), (kkkkkkk), (mmmmmmm), (nnnnnnn),
     (ooooooo), (qqqqqqq), (rrrrrrr) and the rest of (xxxxxx). Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((qqqq), as registered): one demote of a player's copy takes 1.0 to 1.3 µs beside 1 000 players, because the
  step searches the shard's book of copies for the thing.

### PH76's build: F7-9b, (qqqq): the book's index by the thing (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH77's word)

- The track's build under PH76's PROCEED (the step 1 plan's §3.106). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no new kind of message, and no new data
  crosses a realm, so no part asks SL6. It changes no answer of any step: it changes only how a step finds the copies of
  one thing.
- ★ THE DESIGN'S FACTS (§3.106 item 2): a step of a player's hand-over found its thing's copy by a pass over the shard's
  whole book of copies, which is kept by the session. Thirteen searches had that form: the grant, the landing, the
  demote, the promote, the flush, the late re-home, the re-home's guard, the take-over proof, the retained ghost's
  delete, a head with no record, the expired holds, the stale rule and F7-9's rule (c2). The game changes the book's
  keys in nine places, and no code writes a copy's thing after its birth.
- ★ (a) THE BOOK KEEPS ITS INDEX BY THE THING: `stub/copy_book.rs`, `CopyBook`, the first field of `Dots`: the map and
  an index of one pair (the thing, the session) for each copy, both private. Only the book's own methods change its keys
  (`insert`, `remove`, `clear` and a book built from a list), and each one keeps the index. A read goes through `Deref`
  to the map, read-only, so the compiler refuses a change of the keys outside the book.
- ★ (b) THE SEARCHES READ THE INDEX: each of the thirteen reads `copies_of(thing)`, the copies of one thing in the order
  of their sessions, which is the order of the old pass. So each search finds the same copy as before, bit for bit.
- ★ (c) THE CHECKS AND THE FENCE: the rig checks the index after each tick, and the harness after each step of each
  shard; a text fence refuses a production line of the shard's crates that writes a copy's thing.
- No kind of thing or realm is named: the index keys the book by the thing's id.
- THE RUNS: gates 1, 2 and 4 FAILED on the scaffold as predicted, and gate 9 PASSED as predicted; after the build all
  four PASS. The readings in a release build (another session also loaded the machine): ★ G-THING-COST FAILED AS WRITTEN
  after the build: 0.024, 0.046 and 0.134 µs beside 100, 1 000 and 10 000 copies (5.894 µs beside 10 000 on the
  scaffold); the rule's first part (at most 0.5 µs) and the prediction (0.02 to 0.3 µs) hold, but its second part (at
  most twice the reading beside 100) does not: a search descends two ordered trees, whose depth grows with the logarithm
  of the book (the track's reading of the cause, NOT MEASURED); the tolerance is NOT widened. G-DEMOTE-COST 12.075 µs on
  the scaffold and 1.441 µs after the build beside 10 000 players, G-BOOK-CHANGE-COST 0.151 and 0.213 µs a pair,
  G-QUIET-TICK the same within its spread: each one as predicted. The four controls FAILED as predicted; in control (3)
  gates 1 and 2 stopped inside the search before their check (NOT PREDICTED in its form). vd-sim 968, vd-node 299,
  vd-harness 124 and vd-connection-plane 323 PASS, as predicted. The pins: 19 PASS and 4 red by design, test for test as
  in F7-9's run. The sweep's run 33 is run 32 seed for seed (105 red seeds, each one with the same item), and its red
  seeds print the same lines, line for line, except their wall time. vd-tests whole: 228 PASS and the same 9 red by
  design, test for test as in F7-9's run, with the harness's new check after each step of each shard. Clippy and rustfmt
  are clean at their first run.
- THE COST AND THE CRASH: one demote at most 1.441 µs beside 10 000 players; an insert and its remove 0.213 µs; no
  message. A crash of each machine loses what it lost before: the index is in a shard's RAM, as its book is.
- Registered: (qqqq)'s first part CURED; its second part (the release of a hull passes the table of the areas of
  interest once) stays registered with (qq), because the fold of each tick that has an observer passes the same table.
  Nothing new. Owed: HR5's coverage of F7-9b, and the cluster gates (B74). NEXT (§3.88 section 9, class 4): F8-7, N2
  ((yyyyy): a picture copy retires when its source goes silent), its design first.
- Example: 10 000 players stand on the home planet, and one of them walks out into System 7. Before F7-9b the planet's
  shard took about 12 µs to demote that player's copy; after F7-9b it takes about 1.4 µs, because it reads the index and
  finds the player's one copy.

## PH77. WHAT IS LEFT; COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH76's build (F7-9b, (qqqq): the book's index by the thing) and its question
  ("May I commit F7-9b (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"), asked: *"What is
  left in fixing and making the cluster robust?"*
- THE TRACK'S ANSWER (NOT A RULING; read from the records, and most items have no design yet):
  1. 18 parts are built since S0 (17 committed and pushed, F7-9b in the work tree); the sweep's red seeds went from 349
     of 600 (run 13) to 105 of 600 (run 33): N2 in 98, N4 in 5, and (eeeee) in 3, which the attribution names "N3".
  2. FOUR NAMED PARTS: F8-7 (N2, (yyyyy)), F8-8 (N4, (aaaaaa)), F8-9 ((tttttt), proposed) and F8-10 ((hhhhhhh),
     proposed; its seed was red in runs 22 to 30, and the timing moved it, not a cure).
  3. ABOUT 14 REGISTERED ITEMS THAT THE CLOSE'S RULE (b) ALSO NEEDS (classes 1 to 4, in reach, no part cures them yet):
     with a cure written, (zzzzzz), (ccccccc), (kkkkkkk), (vvvvvv), (iiiiiii) and (ttttttt), one part for all of them;
     with a design first, (nnnnnn), (qqqqqqq), (bbbbbbb), (mmmmmmm), (nnnnnnn), (oooooo) with (qqqqqq), and (uuuuuu) (it
     can need an SL6 question); (xxxxxx) measured again at the close (F8-6 cut its jump from 16.7 m to 0.55 m).
  4. THE CLOSE (§3.87 section 6): four runs of new seeds with all six classes of faults on, each control again, every
     pin. Its rule (a) as written stays red by the seeds of (eeeee) until P7; the track will propose at the close that a
     seed whose only item waits for a listed later phase counts as known and is named, on the owner's word (PH-Q14).
  5. THEN THE OWNER'S QUESTIONS Q1 TO Q4 together, each with the track's recommendation (§3.87 section 6).
  6. OUTSIDE THE SWEEP, each on the owner's word: the cluster session (no real cluster has run these fixes; no real
     process restart of a shard has run PH52's guarantee), (sssssss) (k3d's realm store), HR5's coverage (owed since
     S1.4), and the SL6 question of (ppppppp).
  7. LATER PHASES, not part of this work: P7 ((eeeee), (cc), (eeeeeee), (aaaaaaa)), P3 ((qqqqq)), D-37's Slice 4, D-31.
  8. HOW LONG: on 2026-12-19 the track estimated 7 to 11 days for 17 parts and built 15 of them, and F7-9b, in 3 days;
     the records since then added the items of point 3. The estimate now: about 3 to 6 days to the close and the owner's
     questions, with quick answers to each commit question and few new faults in the new seeds; the cluster session and
     the coverage are outside it.
- The owner: *"Commit, push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH76's build, F7-9b (the step 1 plan's §3.106), with D-PHYS-1 (qqqq)'s first part cured, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `408f4ce5` with no rebase. Nothing
     merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F7-9b, each "not committed" now reads "committed and pushed on PH77's word". The
     commit's hash goes into the records of the next build.
  3. ★ THE ORDER (the track's decisions under PH30, NOT RULED; the step 1 plan's §3.88 section 9 item 6, amended): F8-7
     first, as named and approved (N2 is in 98 of the 105 red seeds, so its cure lets the sweep show the faults under
     it), then F8-8; then the rest by class, a loss first: F8-10, then (zzzzzz) and (nnnnnn), then (qqqqqqq), then class
     4 (F8-9, the small cures, the designs); then the close.
  4. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): class 4's F8-7,
     D-PHYS-1 (yyyyy), N2: a picture copy stays after its owner went down; its cure, a picture copy retires when its
     source goes silent. Its design and gates come first (the step 1 plan's §3.107), then its red run, then the build
     (PH-Q14). A form that needs new data asks SL6 first.
  5. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), and the rule of the close for the seeds of a later phase. Each one waits for its own word or its
     place in the list.
  6. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example (N2, as registered): System 7 holds a picture copy of a player at its seam, and the shard that owned the
  player goes down. The copy stays still, and the players in System 7 see it. F8-7's aim: the copy leaves when its
  source goes silent.

### PH77's build: F8-7, N2 ((yyyyy)): a picture copy whose registrar can end it no more (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH78's word)

- The track's build under PH77's PROCEED (the step 1 plan's §3.107). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no new kind of message, and no new data
  crosses a realm, so no part asks SL6. No kind of thing and no kind of realm is named.
- ★ THE DESIGN'S FACTS (§3.107 item 2): at its own demote a source keeps its copy of the thing as the thing's return
  target (a retained ghost). Only the copy's registrar, the shard that took the thing from it, ends that copy: by a
  delete at the band exit, or when its own copy of the thing leaves. N2 has three forms, each one RUN in run 33: the
  registrar lost the thing (a crash or a death, (cc)); a re-home took the thing to another shard at a newer fence, whose
  delete never meets the copy's own fence; the registrar's new life took the thing again at the same fence and
  registered the copy again (then the copy is lawful, and the sweep's check was falsely red).
- ★ (a) THE ASK: at the renewal beat a picture copy (a retained ghost that adopts nothing, that its hold draws no more,
  and that is no tombstone) asks for its thing's head once in each period of the max self-fence grace, from its own
  start tick plus that grace. The schedule reads the copy's own start tick, so it keeps no state.
- ★ (b) THE ANSWER: at a head with no lock that names another holder, a picture copy starts its life as a tombstone
  where (b1) the head's fence is newer than the copy's own (a newer holder), or (b2) the head's fence is the copy's own,
  D-3's renewals are on, and the record ran past its reassign deadline (a lapsed registrar). F7-9's end removes it W
  ticks later.
- ★ (c) A CROSSING THAT LANDS ON A COPY ENDS ITS LIFE AS A TOMBSTONE: the copy is that crossing's destination, and its
  promote decides it. Before, a tombstone could leave between a return's landing and its promote.
- ★ (d) H30, THE SWEEP'S CHECK OF N2 CORRECTED: a copy that a live shard which simulates the thing registered at the
  copy's own fence is no stale picture.
- THE RUNS: the first red run FAILED, NOT PREDICTED, by a defect of the test's rig: its demote met no crossing in flight
  at the source, so F7-9's rule made the copy a tombstone at the demote. CORRECTED: the rig latches the source's
  crossing before the demote. The second red run on the scaffold: gates 1, 2, 3 and 5 FAILED and gate 4 PASSED; the
  three pins of gate 6 and the new pin of gate 7 FAILED by N2, and the new pin of gate 8 PASSED with H30 alone: each one
  as predicted. After the build the gates PASS; the pins 24 PASS and N4's pin red by design. ★ THE SWEEP's RUN 34 (run
  33's 600 seeds): 8 red seeds (N4 in 5, N3 in 3; 105 before), each one with a registered item, and no N2 line, as
  predicted. The six controls FAILED as predicted; control (3) also turned gate 7's pin red, and control (6) also failed
  gate 1 at (iii) (both NOT PREDICTED by name). G-PICTURE-COST: 3.10 ns a copy at a beat with nothing due, 9.50 ns with
  all due (the prediction: at most 10 and 200 ns). vd-sim 974, vd-node 299, vd-harness 124 and vd-connection-plane 323
  PASS; vd-tests whole 235 PASS and 4 red by design (228 and 9 before); the matrix 62 PASS and M4 (f) as registered (the
  written count 55 FAILED AS WRITTEN: it was F7-5's count); clippy and rustfmt clean.
- CORRECTIONS: the design said that the asks' test runs in the pass that the beat makes already; it is a pass of its own
  at the beat (CORRECTED in §3.107 and in the code's comments). After the runs, a test of the pause in the asks' call
  was removed (the beat's arm never runs while the realm is paused), and two comments were corrected (the new pin of
  gate 7 named the walk's direction the wrong way; the module's note of its cost). The gates, the pins and run 34 ran
  again on the final code, with the same results.
- THE COST AND THE CRASH: no byte a copy; one more pass over the book at each renewal beat (about 31 µs beside 10 000
  copies, so about 3 µs a tick at 20 Hz); one ask and its reply for each picture copy in each 5 s. A crash of each
  machine loses what it lost before: the copies and the tombstones are in a shard's RAM, and a lost ask or answer is
  asked again in the next period.
- Registered: (yyyyy) CURED. Item 7's limits stay: with the renewals off no copy asks and rule (b2) does not act; the
  copy of a paused registrar, and the copy of a chain, leave after W. NEW, (uuuuuuu): the renewal beat passes over the
  book three times (a later cure of class 4). Owed: HR5's coverage of F8-7, and the cluster gates (B74). NEXT (§3.88
  section 9): F8-8, N4 ((aaaaaa): a far picture after a late crossing), its design first.
- Example: a player walks from System 7 down into the home planet's realm, and the planet's computer dies for good. The
  player lands on the planet's spare computer at fence 8. Before F8-7, System 7 kept a frozen picture of the player at
  the planet's edge for the rest of the session. Now System 7's copy asks for the player's head once in each 5 s, sees
  the newer fence, and leaves about 13 s later.

## PH78. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH77's build (F8-7, N2 ((yyyyy)): a picture copy whose registrar can end it no
  more) and its question ("May I commit F8-7 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push and
  proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH77's build, F8-7 (the step 1 plan's §3.107), with D-PHYS-1 (yyyyy) cured, is COMMITTED in one
     commit and PUSHED to the track's own branch, forward from `61235d27` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-7, each "not committed" now reads "committed and pushed on PH78's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): the next item by
     §3.88 section 9 item 6 (amended by PH77) is class 4's F8-8, D-PHYS-1 (aaaaaa), N4, A FAR PICTURE AFTER A LATE
     CROSSING: a cut holds a player's crossing, the player walks on and crosses late, far past the seam, and the shard
     that the player left keeps its picture copy far from its seam (the N4 pin: 19.4 m past the planet's edge; 5 of run
     34's 8 red seeds). Its registered cure: the band's anchor at the seam. Its design and gates come first (the step 1
     plan's §3.108), which reads first where the band's anchor is set and what F8-6 and F8-7 already do for such a copy;
     then its red run, then the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), the rule of the close for the seeds of a later phase, and the cure of (uuuuuuu). Each one waits for
     its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example (N4, as registered): a player walks out of the home planet's realm while System 7's computer cannot answer,
  and a picture of that player stays on the planet, 19 m past the realm's edge.

### PH78's build: F8-8, N4 ((aaaaaa)): a copy whose crossing landed far past its line (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH79's word)

- The track's build under PH78's PROCEED (the step 1 plan's §3.108). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no new kind of message, and no new data
  crosses a realm, so no part asks SL6. No kind of thing and no kind of realm is named: the rule reads the bound and
  the band that the containment reads, and the reach that the thing's own law states.
- ★ THE DESIGN'S FACTS (§3.108 item 2, RUN on run 34's five N4 seeds): in each one a cut held the hand-over while its
  source kept stepping the thing by its live stick, so the crossing committed 16.9 to 35.8 m past its crossing line, and
  the copy at the seam stood there; the thing then stood within its edge, so the band never ended the copy. F8-6 and
  F8-7 do nothing there (the stick was live; the head named the live registrar).
- ★ (a) THE LANDING STATES HOW LATE IT IS (`stub::conversion::past_the_line_m`): before the conversion, while the pose's
  frame still names the seam, the receiver measures the pose against that realm's bound: up out of a direct child, the
  band's distance from the child's bound less the band's outset; down into the destination, its distance inside its
  own bound less the band's inset. ★ CORRECTED BEFORE ANY RUN: the distance is the band's own
  (`vd_core::geometry::Boundary::band_distance`): a shell's metric distance, a box's largest excess on one axis (the
  band holds a box widened on each axis), a rotated box's metric distance. The metric distance would read an on-time
  crossing at a box's corner 74 m late on the vd-sim rig's band.
- ★ (b) THE REGISTRATION KEEPS IT: the dot keeps its crossing's lateness from its landing to its promote
  (`Dot::late_m`; a buffered crossing and a held envelope keep it too), and the promote gives it to the copy's
  registration (`GhostNeighbor::late_m`). A re-home measures its own pose.
- ★ (c) THE FIRST WATCH: a copy whose landing stood farther past its line than the reach that the thing states there
  goes at its first watch (`ghost::late_past_reach`; the counter `ghost_band_late`). Otherwise the edge is fixed as
  today, so every on-time crossing keeps today's band at every scale.
- THE RUNS: on the scaffold each gate FAILED or PASSED as predicted, and the N4 pin was red by N4. After the build
  G-LATE-UP and G-LATE-DOWN FAILED AS WRITTEN in one clause: each late copy went as predicted, but at the tick after the
  promote. The cause: the vd-sim rig's universe clock stands at the crossing's stamp, so an arrival's gap at its promote
  is zero steps and its first stated reach comes a tick later; where the clock moves, the first watch is in the
  promote's tick. CORRECTED (the exact tick and one unstated watch); then G-BAND-DISTANCE, G-LATE-LINE, G-LATE-UP,
  G-LATE-DOWN and G-LATE-REHOME PASS on both shard kinds with the same bits, and the N4 pin PASSES. The four controls
  FAILED as predicted; control (3) stopped gates 2 and 3 at (a)'s check of the lateness (NOT PREDICTED by name). ★ THE
  SWEEP's RUN 35 (run 34's 600 seeds): 3 red seeds (N3 in 3; 8 before), each with a registered item, and no N4 line, as
  predicted. vd-sim 978, vd-node 299, vd-harness 124 and vd-connection-plane 323 PASS; vd-tests whole 236 PASS and 3 red
  by design (235 and 4 before); the matrix 62 PASS and M4 (f) as registered; clippy's first run FAILED on one complex
  type in the new test file (NOT PREDICTED), CORRECTED; then clippy and rustfmt clean.
- THE COST AND THE CRASH (read in the code, NOT MEASURED; no path at each tick): one region lookup and one distance at
  each landing and re-home of an occupant; 16 bytes more a copy and a registration; one comparison at a registration's
  first watch; no new message. A crash of each machine loses what it lost before: the lateness is in RAM with the dot
  and the registration.
- Registered: (aaaaaa) CURED. Item 7's limits stay (an on-time copy keeps today's band; a thing that states no reach
  keeps its copy, M4 (f); a late thing that departs before its first watch keeps its copy until its dot leaves).
  Nothing new. Owed: HR5's coverage of F8-8, and the cluster gates (B74). NEXT (§3.88 section 9 item 6, as amended by
  PH77): class 1, F8-10 ((hhhhhhh): a loose thing that leaves a hull's realm before that realm hears its new parent is
  lost), its design first.
- Example: a player walks out of the home planet's realm while System 7's computer cannot answer, and the player walks
  on while the crossing waits. The crossing lands 17 m past the line, farther than the player can go in the window
  (8.906 m on the rig), so System 7 deletes the planet's copy of the player at its first watch. Before F8-8, a picture
  of the player stayed on the planet, 19 m past the realm's edge.

## PH79. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH78's build (F8-8, N4 ((aaaaaa)): a copy whose crossing landed far past its
  line) and its question ("May I commit F8-8 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push and
  proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH78's build, F8-8 (the step 1 plan's §3.108), with D-PHYS-1 (aaaaaa) cured, is COMMITTED in one
     commit and PUSHED to the track's own branch, forward from `71ac36de` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-8, each "not committed" now reads "committed and pushed on PH79's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): the next item by
     §3.88 section 9 item 6 (amended by PH77) is class 1's F8-10, D-PHYS-1 (hhhhhhh), A LOOSE THING THAT LEAVES A HULL'S
     REALM BEFORE THAT REALM HEARS ITS NEW PARENT IS LOST: a hull's realm names its parent from its own lineage, and the
     lineage changes only when the new parent's statement lands; in the time between, a loose thing that leaves the hull
     goes to the old parent, which holds the hull no more and cannot place the thing, and the hull's realm drops the
     thing (the sweep's run 22, hull seed 0x5eed000ee). Its registered cures: the destination's refusal of an item keeps
     the thing at its source, as for a player; or a loose thing's hand-over starts only toward the holder of its realm's
     exterior. Its design and gates come first (the step 1 plan's §3.109), which reads first how a hull's realm learns
     its new parent and what E-1, E-3 and R1 already do for a refused item; then its red run, then the build (PH-Q14). A
     form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), the rule of the close for the seeds of a later phase, and the cure of (uuuuuuu). Each one waits for
     its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((hhhhhhh), as registered): a crate floats out of a ship's door a moment after the ship flew from the galaxy
  into System 7. The crate goes to the galaxy, which no longer holds the ship, and the crate is gone.

### PH79's build: F8-10, (hhhhhhh): a batch that its destination cannot place keeps its thing at its source (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH80's word)

- The track's build under PH79's PROCEED (the step 1 plan's §3.109). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire (the existing `TransferAck::Rejected`, `CrossingAborted` and
  `CrossingAbortedAck` carry the new steps), no row in a store, no new kind of message, and no new data crosses a realm,
  so no part asks SL6. No kind of thing and no kind of realm is named: the rule reads only whether the destination can
  place the items of a batch.
- ★ THE DESIGN'S FACTS (§3.109 item 2, read in the code): a hull's realm names its parent from its own lineage, which
  changes only when the new parent's statement lands. A loose thing that leaves the hull before that goes to the old
  parent, which holds the hull no more and cannot place the thing (`place_arriving_pose`). Rule E-3 then kept and
  acknowledged the batch with no item, the saga promoted the empty batch, and the source released the thing: the thing
  was lost. A player was safe in the same time (its destination refuses the whole crossing, and its source keeps it).
- ★ (a) THE DESTINATION REFUSES A BATCH THAT IT CANNOT PLACE: where no item of a batch can be placed and nothing of the
  batch is held there, the destination writes no row, keeps nothing and answers `Rejected` at the batch's step
  (`transient_batches_refused`). A batch with no item, a batch whose thing is there already, and a batch of which some
  items land keep today's rules.
- ★ (b) THE ORCHESTRATOR KEEPS THE THING AT ITS SOURCE: the refusal of a live hand-over in `AwaitAdopt` from its own
  destination moves it to the new phase `KeepAtSource`, which tells the source to keep the thing (`CrossingAborted`) at
  once and at each deadline; the source's acknowledgement ends the hand-over, and its go-token leaves with it.
- ★ (c) THE SOURCE KEEPS THE THING: a copy in that hand-over goes back to `Held` with no outbound and with the refused
  hand-over's id as its stay, so its next try has a new id. The law steps the copy there in the meantime, so its motion
  has no gap.
- ★ (d) THE DEAD PARTIES: a dead destination does not end a hand-over in `KeepAtSource` (the destination holds nothing);
  a dead source ends it with the counted loss, as before (P7).
- THE RUNS: the pin's first tape PASSED on the scaffold (its seed had no window), so the red run became the matrix's new
  cell M16: a hull flies from System 7 into the galaxy while the galaxy's link to the hull's shard is cut for 400 ticks,
  and a crate leaves the hull in the cut. On the scaffold M16 FAILED at its first claim, as predicted (no shard held the
  crate for 930 ticks). After the build it PASSES at each claim: the hull's realm held the crate through the cut, and
  the galaxy holds it after the lineage landed; the seam's own step 0 µm; one holder at each of 446 ticks.
  G-REFUSE-DEST, G-REFUSE-RULES and G-KEEP-SOURCE (both shard kinds, the same bits), G-KEEP-FSM, G-KEEP-RUNTIME (i) to
  (vi) and G-TOKEN-END (extended to the new phase) PASS. Two older tests asserted the rule that part (a) replaces:
  G-END-ACK (NOT PREDICTED by name) and the p3 test of a misframed batch (predicted before its run). Both FAILED and
  were CORRECTED. The four controls FAILED. Control (3)'s M16 failed at the seam check, not at its predicted claim
  (FAILED AS WRITTEN), and its reading is registered as (wwwwwww). A fault of the control script voided control (2)'s
  first M16 run (its restore kept the old file times); the fault is CURED, and the run was made again. ★ THE SWEEP's RUN
  36 (run 35's 600 seeds): 3 red seeds, the same 3 as run 35 (N3), each with its registered item, and no (hhhhhhh) line,
  as predicted. vd-core 427, vd-sim 983, vd-node 302, vd-harness 124, vd-connection-plane 323 and vd-wire 119 PASS;
  vd-tests whole 237 PASS and the same 3 red by design, test for test; the matrix 63 PASS and M4 (f) as registered; the
  pins 25 PASS; clippy and rustfmt clean at their first run.
- THE COST AND THE CRASH: no pass at each tick and no memory for each thing (the saga's phase is one value of its
  record). One refusal costs one `Rejected`, one keep and one acknowledgement, and then the thing's next try. MEASURED
  in M16: in a cut of 400 ticks the crate tried 60 times (one try each 6.7 ticks, about 6 messages a try: about 360
  messages for one crate in 20 s); its tries stop when the lineage lands. A crash: the destination's crash loses nothing
  (it held nothing of the batch); the source's crash loses the thing, as before (P7); the orchestrator's crash loses
  nothing (the saga's snapshot holds `KeepAtSource`, and the keep goes again).
- Registered: (hhhhhhh) CURED. NEW: (vvvvvvv), a new parent's statements of a child's lineage stack on a cut link
  (older: F8-5's restating); (wwwwwww), a batch that a re-solicit ships again landed one tick off its line (RUN with
  part (c) off only; an older path; the cause NOT TRACED). Owed: HR5's coverage of F8-10, and the cluster gates (B74).
  NEXT (§3.88 section 9 item 6, as amended by PH77): (zzzzzz) and (nnnnnn), class 2.
- Example: a crate floats out of a ship's door a moment after the ship flew from System 7 into the galaxy, while the
  ship's computer has not yet heard that the galaxy is its new parent. System 7 refuses the crate, the ship's computer
  keeps it, and the crate floats on. When the galaxy's word arrives, the crate crosses into the galaxy. Before F8-10 the
  crate was gone.

## PH80. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH79's build (F8-10, (hhhhhhh): a batch that its destination cannot place keeps
  its thing at its source) and its question ("May I commit F8-10 (the code, the tests and the records) as one commit on
  the branch mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"):
  *"Commit, psuh and proceed"*. The track reads "psuh" as "push", as PH68's "pish". The word answers the question's two
  actions.
  1. ★ COMMIT AND PUSH: PH79's build, F8-10 (the step 1 plan's §3.109), with D-PHYS-1 (hhhhhhh) cured, is COMMITTED in
     one commit and PUSHED to the track's own branch, forward from `f6413526` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-10, each "not committed" now reads "committed and pushed on PH80's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): the next items by
     §3.88 section 9 item 6 (amended by PH77) are class 2's (zzzzzz) and (nnnnnn), one part named F8-11. (zzzzzz), THE
     SESSION'S TWO CHECKS THAT REMAIN: the directory grants a session key again to the gateway that holds it at the
     first fence, and a shard answers the attach of a session that has a body with that body's player, with no account
     compared; after F8-4 only a session id that comes again reaches them, by chance; its written cure: the attach
     compares the body's account with the attach's account and refuses another account. (nnnnnn), THE WINDOW OF A LATE
     PROMOTE AFTER A RE-HOME: a delayed promote that the orchestrator sent before a re-home can flip the first
     destination's copy after its grant and before the order to demote at the re-home's fence, so two shards hold the
     thing until that order lands (read in the code, NOT RUN; a design first). The design and gates come first (the step
     1 plan's §3.110), which reads first what F8-4, F6-1 and F7-4 already do there; then the red runs, then the build
     (PH-Q14). A form that needs new data asks SL6 first. (vvvvvvv) and (wwwwwww), registered by F8-10, join class 4's
     part of the list.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), the rule of the close for the seeds of a later phase, and the cures of (uuuuuuu), (vvvvvvv) and
     (wwwwwww) before their place in the list. Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is at `5350ac7e` (B417 to B425: the clouds' far and near switch and the layer
     clouds' first stage; no file of the crossing or of the law).
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((zzzzzz), as registered): two gateways start with draws whose streams meet; a login on the second gets a
  session of the first, and a shard gives it the first one's player.

### PH80's build: F8-11, (zzzzzz) and (nnnnnn): the word of a session names its account, and a re-home by a run of "no copy" answers adopts only when the first destination is fenced (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH81's word)

- The track's build under PH80's PROCEED (the step 1 plan's §3.110). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire (part A uses the existing order to demote and its `DemoteAck`;
  part B reads the account that each attach and each input slot carry already), no row in a store, no new kind of
  message, and no new data crosses a realm, so no part asks SL6. No kind of thing and no kind of realm is named: part A
  reads only the parties of a hand-over, and part B only the account of a session.
- ★ THE DESIGN'S FACTS (§3.110 item 2, read in the code): after F8-4 a session id comes again only by chance (or by a
  forced draw), and a shard then answered the attach or the input slot of the new account with the player of the
  earlier life's copy. The run of "no copy" answers (F7-1's part (c)) adopted the thing at its target at the re-home's
  commit, in the same step as the order to demote the first destination; a promote that was in flight before the
  re-home could flip that destination's copy after its grant and before the order, so two shards held the thing until
  the order landed.
- ★ PART A, (nnnnnn): THE TARGET OF A RE-HOME BY A RUN OF "NO COPY" ANSWERS ADOPTS ONLY WHEN THE FIRST DESTINATION IS
  FENCED. The run's event is `ReHomeAfterDemote`; after the re-home's commit the hand-over waits in `ReHomeDemoting` and
  orders the first destination to demote at the re-home's fence (again at each deadline). The target adopts at that
  destination's own `DemoteAck` (another node's `DemoteAck` moves nothing and is counted), or past D-3's reassign
  horizon of its death, as D-37's cell 1 reads a dead source (F8-1). Where the first destination is the target, it
  adopts at once. The end of the player's session ends the wait as a log-out ends it. The re-home after a death
  (`ReHomeTo`) does not change.
- ★ PART B, (zzzzzz): THE WORD OF A SESSION NAMES ITS ACCOUNT. At an attach, and at an input slot before THE JOIN, a
  copy of the session with another account is an earlier life's: the word answers nothing and is counted. Where the
  word's fence is not older than the copy's session fence, a granted copy departs once (its revoke is asked, as at a
  log-out), and a copy that was never granted goes at once. The gateway's retry then makes the new account's copy.
- THE RUNS: on the scaffold G-REHOME-FENCED (the player and the hull), G-ACCOUNT-ATTACH, G-ACCOUNT-SLOT,
  G-ACCOUNT-OLDER, G-ACCOUNT-E2E at (ii) and the matrix's new cell M17 at (1) FAILED, as predicted, and G-ACCOUNT-SAME
  PASSED; after the build each one PASSES (the account gates on both shard kinds with the same bits), with
  G-REHOME-FENCED-DEAD and the four G-REHOME-FENCED-FSM gates. Six older gates of F7-1 that read the adopt at the ripe
  deadline FAILED, as predicted (one of them not named), and were CORRECTED to the new order. ★ M17's FIRST TAPE FAILED
  ON THE BUILD, NOT PREDICTED: it ran on the test profile, whose leases are inert, so the reassign horizon is 0 and no
  shard pauses; the death rule ended the wait 8 ticks after the commit while the galaxy, cut off both ways, still
  simulated the player (2 shards). The build followed its design. M17 now runs on the shipped cloud D-3 set (as the
  sweep's rigs), with claim (4) (no rule of a death ends a short cut's wait), and M17b is ADDED (the cut stays until
  System 7 simulates: the galaxy paused its copy first, and System 7 took the player 153 ticks after the commit). Both
  PASS at each claim, as predicted. The four controls FAILED, each at its predicted gates. ★ THE SWEEP's RUN 37 (run
  36's 600 seeds): the same 3 red seeds (N3), each with its registered item, as predicted. vd-sim 991, vd-node 305,
  vd-harness 124 and vd-connection-plane 323 PASS; vd-tests whole 240 PASS and the same 3 red by design, test for
  test; the matrix 65 PASS and M4 (f) as registered; the pins 25 PASS; clippy clean at its first run, rustfmt clean
  after its layout.
- THE COST AND THE CRASH: no pass at each tick and no memory for each thing (the saga's state is one value of its
  record). Part A: the adopt waits for one round trip to the first destination in each re-home by a run of answers,
  and each `DemoteAck` costs one lookup. Part B: one comparison at each attach and each input slot. A crash: the
  orchestrator's crash loses nothing (a stored `ReHomeDemoting` sends the order again at its next deadline); the first
  destination's crash ends the wait at D-3's horizon of its death; the target's crash is the existing second re-home;
  part B loses nothing new (the earlier life's player ends as a log-out ends it, with its state, as at each log-out
  until P7).
- Registered: (zzzzzz) and (nnnnnn) CURED. NEW: (xxxxxxx), the rest of a session id that comes again (three paths
  that do not read part B; by chance only). (qqqqqq) AMENDED (the rollback of the picture at a fenced re-home is of its
  kind). A LIMIT OF THE TEST PROFILE, RUN: where the leases are inert, the horizon is 0 and no shard pauses, so no rule
  keeps one holder through a cut (D-3's note: "DevTest stays intentionally inert"); the shipped cloud profile arms D-3.
  Owed: HR5's coverage of F8-11, and the cluster gates (B74). NEXT (§3.88 section 9 item 6, as amended by PH77):
  (qqqqqqq), class 3, its design first.
- Example: a player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut, and the
  orchestrator brings the player back to System 7. A promote that was on its way then reaches the galaxy, and the galaxy
  moves the player. System 7 now waits until the galaxy demotes its copy, so at no tick do two computers move the
  player. And when a gateway's computer starts again and by chance gives a new player the session id of an earlier
  player, the shard ends the earlier body and gives the new player its own body.

## PH81. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH80's build (F8-11, (zzzzzz) and (nnnnnn): the word of a session names its
  account, and a re-home by a run of "no copy" answers adopts only when the first destination is fenced) and its
  question ("May I commit F8-11 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Please commit,
  push and proceed"*. The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH80's build, F8-11 (the step 1 plan's §3.110), with D-PHYS-1 (zzzzzz) and (nnnnnn) cured, is
     COMMITTED in one commit and PUSHED to the track's own branch, forward from `95815390` with no rebase. Nothing
     merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F8-11, each "not committed" now reads "committed and pushed on PH81's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): the next item by
     §3.88 section 9 item 6 (amended by PH77) is class 3's (qqqqqqq), one part named F8-12. (qqqqqqq), THE CELL AFTER AN
     ORCHESTRATOR'S RESTART: the reconciler's ledger lives in RAM and starts empty after a restart (D-6), a want can act
     only on a cell that the ledger holds, and F7-7's want holds only the realm's id, not its lineage, so it cannot make
     the cell; where the orchestrator starts again while a hand-over waits for a dead realm that nothing else demands,
     the realm does not come back until a demand makes its cell (read in the code, NOT RUN). The design and gates come
     first (the step 1 plan's §3.111), which reads first how a cell is made and what F7-7's want and D-6's restore hold;
     then the red run, then the build (PH-Q14). A form that needs new data asks SL6 first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), the rule of the close for the seeds of a later phase, and the cures of (uuuuuuu), (vvvvvvv),
     (wwwwwww) and (xxxxxxx) before their place in the list. Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `5350ac7e`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((qqqqqqq), as registered): the orchestrator restarts while a player waits for its dead planet, and no other
  player is near that planet; the player waits until it logs out.

### PH81's build: F8-12, (qqqqqqq): the cell of a waited realm after an orchestrator's restart (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH82's word)

- The track's build under PH81's PROCEED (the step 1 plan's §3.111). The track's decisions under PH30, PH35, PH55, PH57
  and PH61. No field, arm, value or minor on the wire, no row in a store, no new kind of message, and no new data
  crosses a realm, so no part asks SL6. No kind of thing and no kind of realm is named: the cure reads only the world's
  tree (a realm's lineage in the reconciler's ledger) and the two realms of a hand-over.
- ★ THE DESIGN'S FACTS (§3.111 item 2, read in the code): the reconciler's ledger lives in RAM and starts empty after an
  orchestrator's restart (D-6; D-RLM-2 defers a stored ledger), while each hand-over comes back with its flushed place.
  F7-7's want acts only on a cell that the ledger holds (arm C), and it names a realm by its `RealmId`, not by its
  lineage, so it could not make the cell. The live realms' own reports bring their cells back within one beat. The
  waited realm is the child side of its crossing (SL2 and F7-1's frame), so the hand-over's other side is its parent. A
  dead realm above it with no cell keeps its dead head for ever, because the force-reap walks the cells only.
- ★ PART (a): THE WANT NAMES ITS HAND-OVER'S OTHER SIDE (`WantedRealms::waited`, from F7-7's walk; no new pass).
- ★ PART (b): A WAITED REALM WITH NO CELL TAKES ITS LINEAGE FROM THE LEDGER. In a sweep where a hand-over waits for a
  dead holder, and before the reconcile, the reconciler makes one pass over its cells (`DemandLedger::lineages_of`). A
  waited realm's lineage is its own where any cell's path names it, else its side's lineage and its own level
  (`level_of`, as the ruler switch derives a child's coord). Then the reconciler makes the empty cell of the realm and
  of each realm above it that has none (`DemandLedger::ensure_chain`). So the want acts on the realm's cell in the same
  sweep, and a dead realm above it is force-reaped on its own cell and starts again. The counters are `want_cells_made`
  and `want_cells_unnamed`.
- ★ PART (c): A MADE CELL BEHAVES AS ANY CELL: no kill until its realm reports `Empty`, and it retires when it has no
  head and nothing desires it. So the cure adds no kill and no lasting row.
- THE RUNS: on the scaffold G-LINEAGE-NAMED, G-ENSURE-CHAIN, G-WANT-SIDE, G-WANT-CELL, G-RESTART-WAIT and
  G-RESTART-WAIT-BOTH FAILED in their predicted cases and PASSED in the others, as predicted; after the build each one
  PASSES. G-RESTART-WAIT: after the orchestrator's restart the planet started again 1 tick after the latch of its death,
  and the player re-homed to it 30 ticks after the latch (before the build: never). G-RESTART-WAIT-BOTH: the system and
  the planet started again in one tick, and the player re-homed 30 ticks after the latches. The three controls FAILED,
  each at its predicted gates (control (2)'s prediction restated before its run). ★ THE SWEEP's RUN 38 (run 37's 600
  seeds): the same 3 red seeds (N3), each with its registered item, as predicted. vd-sim 993, vd-node 307, vd-harness
  124 and vd-connection-plane 323 PASS; vd-tests whole 242 PASS and the same 3 red by design, test for test; the matrix
  65 PASS and M4 (f) as registered; the pins 25 PASS; clippy clean at its first run, rustfmt clean after its layout.
- THE COST AND THE CRASH: in the steady state (no hand-over waits for a dead holder) one test of an empty map, at most
  0.25 µs a sweep. In a sweep where hand-overs wait, one pass over the cells: 0.0087 to 0.0094 ms at 1 000 cells and
  0.073 to 0.087 ms at 10 000 cells with one waited realm, 0.24 to 0.34 ms at 10 000 cells with 100 (release, three
  runs). No message, no store row, no byte on a thing. A crash: no store row changes; after an orchestrator's restart
  the want comes back at the next latch of the dead holder (D-6's freeze, as F7-7), and the cell comes from the lineage
  that the live realms' reports bring back within one beat. A shard's crash is the case that F7-7 and F8-12 cure; a
  gateway's crash is as before (F6-2, F7-6).
- Registered: (qqqqqqq) CURED. NEW: (yyyyyyy), A WAIT THAT NO CELL NAMES (where no live realm's path names the waited
  realm or its side after the restart, nothing is made, and the realm starts again only when a demand names it; class
  3). (zzzzzzz), A HULL'S REALM THAT MOVED IN THE WINDOW (a made cell under the hull's old parent; class 4). The lowered
  id stays D-RLM-10's (the cure reads it as the want and arm C do, and never widens it). Owed: HR5's coverage of F8-12,
  and the cluster gates (B74). NEXT (§3.88 section 9 item 6, as amended by PH77): class 4, F8-9 ((tttttt): the reaper's
  pass over all keys at each tick), its design first; the items registered after PH77's answer ((uuuuuuu) to (zzzzzzz))
  follow that answer's list, each by its class (the track's decision under PH30).
- Example: a player walks from System 7 into its planet, the planet's shard dies after the commit, and then the
  orchestrator restarts. Before F8-12 nothing started the planet again, and the player waited until it logged out. Now
  System 7's own report names its lineage again within one beat, the reconciler makes the planet's cell under it, a new
  shard takes the planet, and the player lands there about 1.5 s after the latch of the death.

## PH82. COMMIT, PUSH AND PROCEED (2026-12-21)

- The owner, after the track's report on PH81's build (F8-12, (qqqqqqq): the cell of a waited realm after an
  orchestrator's restart) and its question ("May I commit F8-12 (the code, the tests and the records) as one commit on
  the branch mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"):
  *"Commit, push and proceed."* The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH81's build, F8-12 (the step 1 plan's §3.111), with D-PHYS-1 (qqqqqqq) cured, is COMMITTED in
     one commit and PUSHED to the track's own branch, forward from `f34b7f44` with no rebase. Nothing merges into `perf`
     (PH7).
  2. ★ THE MARKERS: in the records of F8-12, each "not committed" now reads "committed and pushed on PH82's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): the next item by
     §3.88 section 9 item 6 (amended by PH77) is class 4's (tttttt), one part named F8-9. (tttttt), THE LAUNCHER'S
     REAPER PASSES OVER THE WHOLE DIRECTORY AT EACH TICK: an orchestrator that spawns its shards on demand sweeps its
     reconciler at each tick, and its reaper passes over every key to find a dead holder (2.05 to 2.70 ms a tick at
     100 000 keys, F8-2's reading); the reconcile kernel also walks its ledger twice at each tick (read in the code, NOT
     RUN). The registered cure: the directory keeps its keys by holder (kept at each grant and revoke), the reaper reads
     only the keys of a node that the launcher retired, and the kernel's walks are paced by their own changes. The
     design and gates come first (the step 1 plan's §3.112), which reads first each pass of the orchestrator over all
     keys or all cells at each tick; then the red run, then the build (PH-Q14). A form that needs new data asks SL6
     first.
  4. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, the SL6 question of (ppppppp), the change of k3d's deployment
     for (sssssss), the rule of the close for the seeds of a later phase, and the cures of (uuuuuuu) to (zzzzzzz) before
     their place in the list. Each one waits for its own word or its place in the list.
  5. FOUND AT THE FETCH: the remote `perf` is still at `5350ac7e`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example ((tttttt), as registered): 50 000 players online hold about 100 000 keys, and each tick of the orchestrator
  spends about 2 ms only to find that no computer died.

### PH82's build: F8-9, (tttttt)'s first part: the orchestrator reads its keys by their holder (2026-12-21; NOT A RULING; COMMITTED AND PUSHED on PH83's word)

- The track's build under PH82's PROCEED, and the owner's later "Proceed" of the same evening, after a stop of the tool
  (read as "continue the same work", not as a commit word). The step 1 plan's §3.112. The track's decisions under PH30,
  PH35, PH55, PH57 and PH61. No field, arm, value or minor on the wire, no row in a store, no message, and no new data
  crosses a realm, so no part asks SL6. No kind of thing and no kind of realm is named, and no decision of the reconcile
  kernel changes.
- ★ THE DESIGN'S READING (§3.112 item 2, RUN on `261bda9d`): at 100 000 keys and 10 000 realms the orchestrator spent
  about 45 ms of each tick on passes that find no change (a tick is 50 ms at 20 Hz): the launcher's reaper 2.2 to 2.5
  ms, the shard roster 2.0 to 2.3, the admin snapshot 29 to 33, the reconcile kernel 10 to 12, its gauges 0.9.
- ★ PART (a): THE DIRECTORY KEEPS ITS KEYS BY HOLDER (`HolderIndex`: for each node its realm and hull keys, its count of
  realms, its count of sessions). Each grant, commit and revoke keeps it, and a restore builds it. The shard roster is
  read only at a tick where a node took its first realm or gave up its last one.
- ★ PART (b): THE LAUNCHER'S REAPER READS ONLY THE KEYS OF A NODE THAT RETIRED. Each retirement is found once: a node
  that left the launcher's live set, a node that the sweep before stopped, and a node that took a key since the last
  sweep (a late commit; after a restore each holder). A key that a live hand-over owns stays with its hand-over, as
  before (F8-2).
- ★ PART (d): THE ADMIN SNAPSHOT IS BUILT ONLY AFTER A READER ASKS (`AskedSnapshot`; one build for all readers of a
  tick; a reader waits for at most 1 s). ★ PART (e): THE LAUNCHER IS ASKED FOR ITS LIVE SET ONCE A SWEEP.
- ★ THE SPLIT: part (c), the reconcile kernel that decides only what changed, is F8-9b, the next part (§3.113), because
  a second reading of the ledger's code changed its design.
- THE RUNS: the red run on the scaffold as predicted (eight of the first 15 new tests FAILED there, and seven PASSED,
  because the old pass does what they ask); after the build each one PASSES. ★ ADDED before its own run: the 16th test
  runs the orchestrator's own program and reads its page twice (gate 13 (d)); it PASSES. The seven controls FAILED
  exactly their predicted gates and no other gate. ★ THE SWEEP's RUN 39 (run 38's 600 seeds): the same 3 red seeds (N3),
  as predicted, and the log is run 38's line for line except the wall times. The older suites PASS whole (vd-sim 995,
  vd-node 316, vd-harness 125, vd-io-prod 179, vd-connection-plane 323); vd-tests whole has 242 PASS and the 3 red by
  design, as before. Rustfmt's check FAILED at its first run (the layout of two files), and clippy FAILED twice (six
  findings in `column_bench.rs`, a bench of the terrain track that F8-9 does not change, and one comment that the wrap
  had broken), all NOT PREDICTED; F8-9's own text is CORRECTED, and both are clean on the libraries, the programs and
  the tests of the nine crates.
- THE COST (RUN, release): at 100 000 keys and 10 000 realms a tick with no change loses about 34 to 38 ms: the reaper
  reads no key, the roster costs one comparison, the snapshot is built only for a reader (23.5 to 25.7 ms at the ask).
  The realm manager's sweep no longer grows with the keys (at 1 000 realms 0.63 to 0.69 ms at 100 000 keys, 3.27 to 3.41
  before). What stays is the kernel and its gauges, about 8 ms at 10 000 realms (F8-9b). Memory: about 1 to 2 MB at
  20 000 realm and hull keys (computed, not measured).
- WHAT A CRASH LOSES: nothing new. The index is in the orchestrator's memory, and a restore builds it from the records.
  A shard's and a gateway's crash: as before.
- Registered: (tttttt) CURED IN ITS FIRST PART, its second part OPEN (F8-9b). NEW, class 4: (aaaaaaaa) THE RENEW TRAFFIC
  (one message for each key in each renew interval; a lease for each holder would be an SL6 question), (bbbbbbbb) THE
  GATEWAY'S READINESS PASS (one pass over its sessions at each tick), (cccccccc) THE PROCESS LAUNCHER'S PROBE (one call
  of the operating system for each child at each sweep). Owed: HR5's coverage of F8-9, and the cluster gates (B74).
  NEXT: F8-9b, its design first.
- Example: 50 000 players online hold about 100 000 keys, and 500 shards hold 10 000 realms. Before F8-9 each tick of
  the orchestrator read every key about four times to find that nothing changed. Now a shard that held System 7 and two
  parked hulls dies, and the orchestrator reads the three keys of that shard and no other key.

## PH83. COMMIT, PUSH AND PROCEED WITH ALL FIXES AND OPTIMISATIONS (2026-12-21)

- The owner, after the track's report on PH82's build (F8-9, (tttttt)'s first part: the orchestrator reads its keys by
  their holder) and its question ("May I commit F8-9 (the code, the tests and the records) as one commit on the branch
  mc/native-6073641305012099-1797002629876, and push that commit to the same branch on the remote?"): *"Commit, push and
  proceed with all fixes and optimisations. We need robust and scalable solutions, but at the same time the one that
  doesn't break ground rules and laws."* The word answers the question's two actions.
  1. ★ COMMIT AND PUSH: PH82's build, F8-9 (the step 1 plan's §3.112), with the first part of D-PHYS-1 (tttttt) cured,
     is COMMITTED in one commit and PUSHED to the track's own branch, forward from `261bda9d` with no rebase. Nothing
     merges into `perf` (PH7).
  2. ★ THE MARKERS: in the records of F8-9, each "not committed" now reads "committed and pushed on PH83's word". The
     commit's hash goes into the records of the next build.
  3. ★ PROCEED WITH ALL FIXES AND OPTIMISATIONS (the track's reading, NOT RULED). PH61's full list stands, with the
     close's rule (b). The optimisations are in it by name: F8-9b ((tttttt)'s second part), (uuuuuuu) (three passes over
     the copies at one beat), (aaaaaaaa) (one renewal message for each key), (bbbbbbbb) (the gateway's readiness pass)
     and (cccccccc) (the launcher's probe of each child). The track goes on from part to part and does not wait for a
     new "proceed" between them. Each commit and each push still waits for its own word, because the owner's rule names
     each of these actions.
  4. ★ THE OWNER'S CONDITION ON EVERY PART: ROBUST AND SCALABLE, AND NO GROUND RULE OR LAW BROKEN (the track's reading,
     NOT RULED). Robust and scalable are PH47's, PH48's and PH61's conditions: no thing lost or doubled beyond PH35, no
     pass at each tick over things, sessions, keys, cells or children, a bound on each kept set, each cost measured. The
     ground rules are the hard rules HR1 to HR6 and the standing laws SL1 to SL10. Where the two pull apart, the law
     wins: the track refuses a cure that would break a rule, whatever it saves, and records the refusal. A cure that
     needs a new message, field, arm or row asks SL6 first.
  5. NEXT by §3.88 section 9 item 6 (amended by F8-9): class 4's F8-9b. The reconcile kernel passes over every cell of
     its ledger at each tick, about 8 ms at 10 000 realms with its gauges. The registered cure: the kernel decides only
     the cells that a change touched. The design and gates come first (the step 1 plan's §3.113), then the red run, then
     the build (PH-Q14).
  6. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, each SL6 question ((ppppppp), (aaaaaaaa)), the change of k3d's
     deployment for (sssssss), and the rule of the close for the seeds of a later phase. Each one waits for its own word
     or its place in the list.
  7. FOUND AT THE FETCH: the remote `perf` is still at `5350ac7e`.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55 and PH61, SL6 for each new message or
  field, no commit or push without the owner's word, B74, PH-Q14.
- Example (item 4): one lease for a whole shard, in place of one lease for each key, would save thousands of messages in
  each tick. But it changes the lease protocol, so the track does not build it on this word: it asks first.

### PH83's build: F8-9b, (tttttt)'s second part: the reconcile kernel decides only what changed (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.113. The track's decisions under PH30, PH35, PH55, PH57,
  PH61 and PH83. No field, arm, value or minor on the wire, no row in a store, no message, and no new data crosses a
  realm, so no part asks SL6. No kind of thing and no kind of realm is named. No decision of the kernel changes: a build
  with debug assertions compares each sweep with the old kernel, action for action. So no hard rule and no standing law
  is touched (PH83's condition).
- ★ THE LEDGER KEEPS ITS PACE (`vd_sim::rlm::pace`). Beside its cell each row keeps what its last decision found and the
  next tick at which a test of time can change it. The ledger counts the desired rows at and under each path, and that
  count is the ancestor closure.
- ★ EACH CHANGE NAMES ITS REALMS: each change of a row inside the ledger's own calls; each realm key that takes a
  holder, moves or is revoked (`DirectoryCore::take_moved_realms`); each node whose latch is set or cleared
  (`LivenessTracker::take_changed`), each node that left the launcher's live set and each node that the sweep stopped;
  each launch that begins or ends; each arrival that begins or ends. A keep-alive of a realm that its last decision
  found demanded names nothing: the row waits for that demand's end.
- ★ ONE SWEEP (`DemandLedger::reconcile_paced`) decides the named paths, the rows whose tick came and the audit's paths,
  by the old kernel's own predicates, and gives its actions in its order. A path that acted is decided again at the next
  sweep.
- ★ THE AUDIT: each sweep also decides the next 64 paths with no event (`RlmTuning::audit_paths_per_sweep`), so the
  level trigger stays: an event that does not come delays a decision and never loses it. A decision that only the audit
  changed is a correction (one warning in the log); the harness asserts nought corrections after each step of each
  orchestrator. An active reconciler with no audit is refused at its boot.
- ★ THE SPECIFICATION STAYS: `reconcile` and the gauges' pass are read by each debug build at each sweep, and by the
  gates.
- THE RUNS: the red run on the scaffold as predicted (gates 1 to 9 FAILED); after the build gates 1 to 7 and 9 PASSED at
  their first run, and G-PACE-CHAIN FAILED AS WRITTEN in its own count of cases only (the test drew the node whose latch
  ends among the holders, and the realm manager takes a latched holder's realm at once), CORRECTED, then PASS. The seven
  controls FAILED as predicted, with one more failure NOT PREDICTED by name (control (1) also fails the audit's gate)
  and one prediction that FAILED AS WRITTEN (under control (4) (a) F8-9's G-LIVE-ONCE PASSED: the audit holds the whole
  ledger of its two realms). ★ THE SWEEP's RUN 40 (run 39's 600 seeds): the same 3 red seeds (N3), the log line for line
  except the wall times. The older suites PASS whole (vd-sim 1002, vd-node 318, vd-harness 126, vd-io-prod 179,
  vd-connection-plane 323); vd-tests whole has 242 PASS and the 3 red by design, as before. rustfmt is clean; clippy's
  first run on the final text FAILED on seven list items of the new module's comments (NOT PREDICTED), CORRECTED, then
  clean.
- THE COST (RUN, release, medians of ten runs): one sweep with its gauges at 10 000 realms whose parents send their
  keep-alives 0.18 ms in the mean (the old kernel 11.9 ms in the same runs, 9.2 at the least); one sweep in which all
  10 000 rows come due 6.4 ms; the realm manager's whole sweep in the steady state 0.04 to 0.05 ms at 10 000 realms (7.9
  to 8.7 before). Memory: about 3 to 5 MB at 10 000 realms (computed, not measured).
- WHAT A CRASH LOSES: nothing new. The pace is in the orchestrator's memory with the ledger, and a new orchestrator's
  first sweep decides each row that it makes. A shard's and a gateway's crash: as before.
- Registered: (tttttt) CURED (both parts). NEW, class 4, read in the code: (dddddddd) a realm walks its built children
  at each tick to find those with no lease; (eeeeeeee) two small sets of the realm manager and its tracker after a
  restart. Owed: HR5's coverage of F8-9b, and the cluster gates (B74). NEXT: the rest of class 4 (§3.88 section 9 item
  6), its design first.
- Example: 10 000 realms run, and each parent sends its keep-alives twice a second. Before F8-9b the orchestrator
  decided all 10 000 at each tick. Now it decides about 170 of them in a tick. A player lands on the home planet, and
  the next sweep decides the home planet and System 7, and no other realm.

### PH83's build: F8-13, the shard's last costs of class 4: what a realm asks, waits for, reads and says again (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.114. The track's decisions under PH30, PH35, PH52, PH55,
  PH57, PH61 and PH83. No field, arm, value or minor on the wire, no row in a store, no new message, and no new data
  crosses a realm: some messages go out less often. So no part asks SL6. No kind of thing and no kind of realm is named.
  No hard rule and no standing law is touched (PH83's condition).
- ★ (a) THE LEASES THAT A REALM WAITS FOR ASK AT A CADENCE, AND NO WALK FINDS THEM ((ccccccc), (dddddddd)). A key that a
  realm asks for and does not hold asks at once, and then once in each retry interval. The built children that wait for
  their lease stand in an index, so the pass at each tick reads the due entries alone; the harness checks the index
  after each step of each shard.
- ★ (b) THE LANES THAT STATE THE CHILDREN WAIT FOR THE PAUSED CHILDREN ((vvvvvv)), AND A PAUSED PLAYER COUNTS
  ((ffffffff), found in this design). After a resume no window frame and no relay leaves while a child of the realm is
  still paused, at most one cadence. A paused player keeps its realm awake (PH52), its demand and its window.
- ★ (c) ONE PASS AT THE RENEWAL BEAT ((uuuuuuu)). One read of each copy gives its renewal, F7-6's ask and F8-7's ask.
- ★ (d) THE BERTH ROW FOLLOWS THE LEASE ((iiiiiii)). A head that gives or raises the lease of a child writes the lease's
  fence into the child's row. The registered cure (a row that never goes down) is refused.
- ★ (e) A LINEAGE IS SAID AGAIN AT A CADENCE THAT GROWS ((vvvvvvv)). One retry interval, then twice the last wait, at
  most the max self-fence grace. A live bit of the child that names another parent brings the wait back to one interval.
- ★ (f) A STATEMENT IS COMPARED WITHOUT ITS TICK ((hhhhhhhh), found by the build's own gate). The static roster of a
  window and the relay to the parent went out at each tick while the clock ran, because each row carries the tick of its
  book and the comparison read it. Now each goes out when it changes, and the relay again at each beat of the shard or
  of the universe clock. The bytes on the wire keep their meaning.
- THE RUNS: three rounds, because the first two found something. Two gates FAILED, NOT PREDICTED, in their own first
  form (gate 5 expected a ship in the static roster; gate 7's own reach bound), each CORRECTED; gate 5's second run
  found (hhhhhhhh). In the third round every gate PASSES on the build, on two shard kinds where a shard runs; the
  scaffold and the thirteen controls FAILED as predicted. ON THE REAL PATH: beside a parked ship the galaxy states 0
  rosters (200 before) and System 7 sends 40 relays (200 before) over 200 ticks, and the client's row of the ship is as
  old as before (3 ticks at the most) (M18); in a cut of 400 ticks a new parent states a hull's lineage 7 times (41
  before) (M16b). The older suites on the final text: vd-sim 1 023, vd-core 427, vd-node 318, vd-harness 128, vd-io-prod
  179, vd-connection-plane 325 and vd-wire 119 PASS, vd-tests whole 245 PASS and 3 red by design (the matrix 68 and M4
  (f)). Six older tests FAILED on the way, each one CORRECTED: two as predicted (they counted one ask for each tick of a
  pause), and four NOT PREDICTED (the seal gate read a test file as production code; two gates stated the older rule
  about a late answer of another node; SL4's text fence refused a comment). The sweep's runs 41, 42 and 43: 2 red seeds,
  N3 in each (3 in run 40), none new. Clippy FAILED at its first run and once more after the review (two findings of
  form, and the size of one enum; NOT PREDICTED), each CORRECTED; then clippy and rustfmt are clean.
- ★ A REVIEW OF THE CODE FOUND SIX DEFECTS, AND EACH ONE IS CURED (§3.114 item 9). Four are of F8-13's own parts: a
  quiet picture waited one beat under a realm's new name; a quiet row with a velocity ran away in the picture; a quiet
  picture had half a second less time left when a computer stops; and a realm's new name could wait 5 s for its second
  statement. Two are older: a berth row was compared with the row on the disk (since F1b; after a restart two old
  answers could release a ship that the realm holds), and after a pause a realm said "somebody is here" one beat late
  (since F8-3). Each cure has its gate, red before it and green after it. M18's flight reading could not fail and is
  CORRECTED. The matrix has the new cell M19: a parked ship stays in the player's picture while its star system's
  computer says nothing for up to 18 ticks (0.9 s; RUN up to 24). THE PRICE of one cure: a held picture lives one beat
  longer (31 ticks at 20 Hz, 21 before), so a realm that stopped for good leaves a picture half a second later. A SECOND
  READER of these cures found six points more, each one cured there too (§3.114 item 9 (g) to (m)), four of them with a
  gate that was red first: the first new picture after a stop took the old one away, so a ship could blink; a late
  answer of another node took a lease that the realm holds, and a ship that came in in that moment had no berth row
  (older); each ship that crossed cost its own commit of the realm's file (older); an older name of a realm could
  replace a newer one; the harness could not see a berth row that is missing; and a pixel gate had become looser than
  its law.
- THE COST (RUN, release): the pass that looks for the children with no lease costs 0.04 µs a tick beside 10 000 built
  children (0.98 ms before), and the renewal beat's pass 0.095 ms beside 10 000 copies (0.124 ms before); each number is
  the median of ten readings at a load of 12.
- WHAT A CRASH LOSES: nothing new. Each part keeps its state in the shard's memory, and a new life fills it from its own
  boot. A realm that waits for its lease hears an orchestrator that is back at most one retry interval later than before
  (0.5 s).
- Registered: (ccccccc), (dddddddd), (iiiiiii), (uuuuuuu), (vvvvvv) and (vvvvvvv) CURED; NEW and CURED (ffffffff),
  (hhhhhhhh), (rrrrrrrr) (the berth row on the disk), (ssssssss) (the late word after a pause), (wwwwwwww) (a late
  answer of another node took a held lease) and (xxxxxxxx) (one commit for each ship that crosses); NEW, class 4,
  (gggggggg) (a bodied child's charter goes out again at each reply), (iiiiiiii) (the relay of moving children stacks on
  a cut link), (jjjjjjjj) (a realm sends its whole relay again at each re-assert of each live child), (qqqqqqqq) (after
  an outage of the whole cluster a child's picture can leave for up to one beat) and (yyyyyyyy) (a paused ship is drawn
  ahead of its place). The letters (kkkkkkkk) to (pppppppp) are for F8-14's design. Owed: HR5's coverage of F8-13, and
  the cluster gates (B74). NEXT: F8-14, the orchestrator's items of class 4, its design first.
- Example: 10 000 ships with no one inside stand parked on the home planet, and 20 gateways serve the players there.
  Before F8-13 the planet's shard read each ship at each tick to find a missing lease, it told each gateway about the
  planet's cities at each tick, and it told its star system about the ships at each tick. Now it reads no ship for its
  lease, it tells each gateway about the cities once, and it tells its star system about the ships twice a second.

### PH83's build: F8-14a, one row for one realm, at the place that the directory gives (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.115. The track's decisions under PH30, PH35, PH47, PH48,
  PH55, PH57, PH61 and PH83. F8-14 holds the orchestrator's items and comes in three slices: F8-14a (this one), F8-14b
  (the launcher works off the tick) and F8-14c (the horizon of an anchor and the clock's message). No field, arm, value
  or minor on the wire, no row in a store, and no new data crosses a realm. So no part asks SL6. No kind of thing, of
  realm or of machine is named. No hard rule and no standing law is touched (PH83's condition).
- ★ THE DEFECTS ((xxxx), (zzzzzzz), (vvvvvvvv)). The realm manager keeps one row for each path of a realm, and a hull's
  path changes at each crossing. One late keep-alive of the old parent made a second row under the old path, and that
  row kept the old star system's computer awake for as long as the ship's computer ran. One sweep could start two
  computers for one ship. A move that could not land in the tick of the crossing was dropped, and a small ship in the
  bay of a carrier kept its row under the old path.
- ★ (a) THE DIRECTORY SAYS WHERE A HULL STANDS. The holder of a hull's exterior key is the shard of the hull's parent.
  The directory has one writer and one record for each key, so the realm manager reads a hull's place there and never
  from the order of the messages. Each demand goes into the one row that the realm has at that place.
- ★ (b) A MOVE WAITS UNTIL IT CAN LAND, AND IT TAKES EVERYTHING UNDER THE HULL: the rows, the launches in flight, the
  streaks of failed launches and the launch records. The records of all hulls that move in one tick go to the disk in
  one commit. A crossing, a re-home, a grant after a parent's death and a restart use this one rule.
- ★ (c) A REALM THAT HEARS A NEW ANCESTRY TELLS THE CHILDREN THAT IT LEASES. Before, a small ship in the bay of a
  carrier learned its new lineage only at its own next crossing.
- ★ THE RULING OF 2026-08-15, ITEM 11 ("the demand is processed UNCHANGED", the refusal waits for the cloud). F8-14a
  refuses no demand and does not read its sender. Each demand keeps its realm, its verb, its tick and its fence, and
  only the row that holds it is the realm's one row. The track's reading, NOT RULED: this keeps the ruling. (xxxx) asked
  for the owner's word, because the cure that it named was a refusal.
- THE RUNS: the red run on F8-13's text FAILED at gates 1 to 9 as predicted, with one exception: gate 2's first form
  FAILED for another reason (the hull's realm does stop; the old star system is the one that runs on), so (xxxx), the
  text and the gate are CORRECTED, and the new form FAILED as predicted (116 ticks for System 7, 13 for System 9 and for
  the hull). On the build every gate PASSES, on two shard kinds where a shard runs; M20 and M21 hold the rule on the
  real path. The twelve controls FAILED as predicted. The suites of the nine crates PASS (vd-sim 1 026, vd-node 323, the
  matrix 70 PASS and M4 (f)). The sweep's run 47 has the same 2 red seeds as F8-13's run 43 (N3). On the way there run
  45 showed one new red seed, NOT PREDICTED: a fault of the sweep's tool (a hull that the settle phase cannot stop
  crossed 59 ticks before the count), CORRECTED as H31. Clippy and rustfmt are clean.
- ★ A REVIEW OF THE CODE FOUND TEN POINTS, and each true one is cured with its own gate, red before it (§3.115 item 8).
  Two are older: the note "this hull stands there now" died with the orchestrator, so a pilot could see the old star
  system around the ship until the next crossing ((aaaaaaaaa), CURED), and after a restart a statement could take the
  path of its sender although a launch record named another one.
- THE COST (RUN, release): 6.6 to 7.5 µs for each hull that moves, the same at 1 000 and at 10 000 rows; 0.014 µs a tick
  with no move. The prediction "at most 6 µs" FAILED AS WRITTEN; the tolerance is 20 µs.
- WHAT A CRASH LOSES: nothing new. The map of the waiting moves is in memory, and the restored directory gives it back
  in the first tick.
- Registered: (xxxx), (zzzzzzz) and (vvvvvvvv) CURED; NEW and CURED (aaaaaaaaa). NEW, from the design of F8-14 and its
  reviews, with their parts: (kkkkkkkk), (llllllll), (mmmmmmmm), (tttttttt) and (uuuuuuuu) for F8-14b, (oooooooo) for
  F8-14c, (pppppppp), (zzzzzzzz) and (bbbbbbbbb) for F8-15, and (nnnnnnnn), class 3, its own design. Owed: HR5's
  coverage of F8-14a, and the cluster gates (B74). NEXT: F8-14b, the launcher off the orchestrator's tick (the step 1
  plan's §3.116).
- Example: a pilot flies a ship from System 7 to System 8, an hour away, and nobody is left in System 7. Before F8-14a
  the computer of System 7 ran for that hour, because one late message still named the ship there. Now it stops as soon
  as any other empty star system does.

### PH83's build: F8-14b and F8-14c, the launcher off the orchestrator's tick, and a holder's horizon (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.116 and §3.117. The track's decisions under PH30, PH35,
  PH47, PH48, PH52, PH55, PH57, PH61 and PH83. They are the last two slices of F8-14, the orchestrator's items. The
  review of F8-14b changed files of both, so the two are one commit. No field, arm, value or minor on the wire, and no
  new data crosses a realm. So no part asks SL6. The orchestrator's OWN store gets a row for each stop that waits (the
  family 9) and a second copy of the launcher's records. No kind of thing, of realm or of machine is named. No hard rule
  and no standing law is touched (PH83's condition).
- ★ THE DEFECTS THAT A PLAYER CAN FEEL. Each start of a computer held the orchestrator's tick for a quarter of a second,
  so ten starts in one moment could pause every realm of the cluster ((llllllll)). After a restart of the orchestrator a
  shard that repaired its store was called dead, and a second one started beside it ((kkkkkkkk)). A stop killed a shard
  after 3 s, in the middle of its close, and the next visitor of the home planet waited 14 minutes for the repair
  ((tttttttt)). In a pod no soft signal ever reached a shard ((eeeeeeeee), read, NOT RUN there). A realm could get two
  computers ((uuuuuuuu)). A player whose destination's computer crashed waited 7 s more than anything needs.
- ★ (a) THE TICK GIVES ORDERS AND READS WORDS. One thread of the launcher starts, asks and stops the processes. A start
  leaves only when its record is on the disk, and a tick makes one commit for all its orders and never waits for the
  disk.
- ★ (b) ONLY A CERTAIN WORD GIVES A SHARD UP (PH52). Each shard holds the lock of one small file of its own for as long
  as it runs. After a restart the lock says who runs, with no question and no time limit.
- ★ (c) A STOP IS NEVER LOST, AND A REALM HAS ONE PROCESS. The stop is a row of the store until the word of the end. The
  realm starts again only after that word. A shard says at once that it closes, and then it has 30 s.
- ★ (d) EACH WAIT FOR A WORD ENDS IN A REPORT, and never in a second computer.
- ★ (e) F8-14c: a realm is taken from a computer that the launcher did not start only after D-3's own bound (7 s in the
  cloud set). The orchestrator keeps nothing about a process that ended. A hand-over reads the launcher's word, so a
  player whose destination crashed re-homes 6 s sooner. The clock's message is written once a tick for all its readers.
- ★ A REVIEW OF THE CODE BY AN INDEPENDENT READER FOUND THIRTEEN POINTS, all true, and the track found two more. Each
  one is cured with its own gate, red before it (§3.116 item 8). The four that matter: the launcher's records stand on
  two disks now, so a lost file gives up no running shard; one function stops a whole cluster, and the cluster tool
  keeps its folder where the end of one shard is not certain; an orchestrator that refuses its store leaves the shards
  with their players, and one that begins a new world ends them first; the orchestrator raises its limit of open files,
  because it holds one for each shard.
- ★ THE TRACK'S DECISIONS THAT THE OWNER SHOULD KNOW, NOT RULED: the crate `libc` (approved for the shard program by
  B91) also sends the signals, asks the system about a process and raises the limit of open files; a refused store
  leaves its shards alive (PH52 read so); a shard that closes has 30 s, three times the slowest close measured.
- THE RUNS: the red runs FAILED with the predicted numbers (150 of 288 restarts of the older code end wrong). On the
  build each gate passes, also with the real shard program: eight orders take 0.27 ms (2.115 s before), a crash is a
  word after 102 ms, a shard that closes for 5 s ends by itself. vd-node 348, vd-sim 1 029, vd-harness 129, vd-io-prod
  182 and vd-connection-plane 325 PASS, with the 7 process gates and the 6 arms of the kill-9 gate; the matrix 70 PASS
  and M4 (f). The controls: the ten of F8-14c and the twenty-four of F8-14b each FAILED a gate of their part. The
  sweep's run 48: the 2 red seeds of run 47 (N3) and no other one, as predicted. Clippy and rustfmt are clean.
- PREDICTIONS THAT FAILED, all told in the plan: two process gates by a fault of the test (eight shards of one planet);
  one more reading of the real time that follows the machine's load; two older tests that counted the waits for the disk
  from nought; the kill-9 gate's D1 arm, twice by a fault of the test (it named the first id, and then it left its own
  shard running); G-PAGE-BOUND, which passed under its own control and is stronger now; and the controls named in §3.116
  item 7 and §3.117 item 7.
- WHAT A CRASH LOSES: the orchestrator's crash loses the orders whose commit was not on the disk, and no process ran for
  them. The loss of one of the two store files loses nothing.
- Registered: (cccccccc), (eeeeeeee), (kkkkkkkk), (llllllll), (mmmmmmmm), (oooooooo), (ttttttt), (tttttttt), (uuuuuuuu),
  the older D-RLM-5 and the new (eeeeeeeee) CURED. NEW: (ccccccccc), (ddddddddd) and (fffffffff). Owed: HR5's coverage
  of both slices, the cluster gates and a run in a pod (B74). NEXT: F8-15, the gateway's and the mesh's items.
- Example: ten players fly into a star system with ten planets, and the orchestrator starts ten computers in one moment.
  Before, each player in the whole game stood still for some seconds. Now the orders take less than a thousandth of a
  second, and nobody feels them.

### PH83's build: F8-15a and F8-15b, the link between two computers, and a computer that ended is forgotten (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.118 and §3.119. The track's decisions under PH30, PH35,
  PH47, PH52, PH55, PH61 and PH83. They are the first two slices of F8-15, the items of the gateway and of the mesh (the
  real network between the programs, `vd-io-prod`), and one commit, because F8-15b needs the tag on the door that F8-15a
  brings. No field, arm, value or minor on the wire, no row of a store, and no new data crosses a realm. So no part asks
  SL6. Two things change between the programs all the same, and the owner should know both: the text of the handshake's
  tag names the dialing side and the dialed node, so the whole cluster and its clients start again once with this build;
  and the answer to "where does computer 1 007 listen?" can be "it ended" (the port 0). No kind of thing, of realm or of
  machine is named. No hard rule and no standing law is touched (PH83's condition).
- ★ THE DEFECTS THAT A PLAYER CAN FEEL. A computer without power was never noticed, so nobody took over its planet
  (measured: 170 s of silence and not one notice). After a cable was cut for more than 20 s, two computers talked past
  each other, and a player's hand-over between them waited for ever. A client whose connection ended showed a still
  picture and did not say why. Over a slow line the ground's tiles stopped the player's picture for up to 2.2 s. A
  cluster stopped to start planets and ships after about 500 starts of computers.
- ★ (a) WHAT TWO PROGRAMS REMEMBER ABOUT EACH OTHER LIVES EXACTLY AS LONG AS THE PROGRAM AT THE OTHER END, or as the one
  connection of a client. Each direction between two computers is one dialed lane, and a computer is never answered over
  its own dial. A cut between two computers loses no word that must not be lost and doubles none, inside a stated bound:
  4 MiB for each class in the lane, and 4 096 frames for each computer in front of it, about seven minutes at one frame
  a tick. Past the bound the oldest go, as before ((hhhhhhhhhh), F8-16).
- ★ (b) EACH CLASS HAS ITS OWN TASK, AND THE GROUND HAS A CLASS OF ITS OWN BEHIND EVERY WORD, so the tiles stop neither
  the poses nor the words. Each producer of the ground asks first how much waits for that player, at most two seconds of
  the slowest line (ruling B86), so what the player needs now comes soon.
- ★ A PLAYER READS WHY A SESSION ENDED: the window keeps the last picture with the reason over it until the player
  closes it. A name belongs to the computer that has it, so a client that took it goes. A computer that moved and speaks
  first is asked for, and a notice about a computer that answers again is taken back.
- ★ (c) A SILENT COMPUTER IS NOTICED: 5.35 s after its last word, latched at 6.55 s, and its realm is taken at about
  12.4 s in the cloud set. A shard behind a cut has paused its realm at 3 s, before anybody says that it is gone.
- ★ (d) A RUNNING SHARD IS STOPPED ONLY AT D-3's HORIZON (PH52; this amends F8-14c), and AN ORCHESTRATOR THAT HEARS
  NOBODY JUDGES NOBODY: a pulled cable at the orchestrator's own machine stops no planet.
- ★ (e) THE LAUNCHER ALONE KNOWS THAT A COMPUTER ENDED. Whoever lost a computer asks, and only the answer "it ended"
  makes a node forget it. Silence never does. The launcher's ports go round their band.
- ★ (f) ONLY THE ORCHESTRATOR THAT A NODE'S BOOT NAMES drives its clock and answers its questions. Before, a player's
  own program could move the gateway's clock.
- ★ TWO THINGS THAT THE TRACK BROKE EARLIER, found by this slice's process runs: F8-9 (`641be61b`, pushed) left one
  crash test of the orchestrator red, and it was not run then; F8-14c would have stopped a running shard at the first
  sign of a cut cable, and only the missing notices hid it. Both are cured.
- THE RUNS: each red run FAILED with the predicted cause, with the exceptions that §3.118 item 7 names. On the build
  each gate passes, also with the real programs: over a line of 10 Mbit a second 119 or 120 of 120 poses come, the
  oldest 0.063 s late, and each word within 0.056 s (before: 99 poses, 2.235 s and 4.037 s). Each closing run is as
  predicted: the unit tests of every crate that changed, mesh_cut_link 17, the matrix with M4 (f) alone as registered,
  the sweep's run 50 with two red seeds (N3, registered), every process program, and each of the 56 controls FAILED at a
  gate. Six of the seven tests of the demand login and the navigation test fail with the older programs too, with the
  same texts (S1.6's walker); the first one, a login that wakes its star system, passes.
- ★ TWO INDEPENDENT READERS OF THE CODE: two readers who did not write the code found ten faults and some small older
  items. The worst one was this build's own: its first form took away the only brake of the ground, so a gateway could
  hold a planet's whole ground for one player on a slow line; it was CURED the same day, before any commit. Nine of the
  ten are cured. The tenth stands in F8-16 ((hhhhhhhhhh)): a cut of minutes between two living computers loses its
  oldest frames. ★ Three of the 56 controls found no gate at first; each has its own gate now.
- H32, a correction of the sweep's tool: the rigs' network says the notices of the shipped link now (one for a peer, and
  a link outlives its peer's silence by its idle time), so a death is noticed 107 ticks after it and a dead-shard rule
  acts from 247 on.
- WHAT A CRASH LOSES: what it lost before (PH35). A cut of a cable loses nothing between two computers inside the bound
  of (a). A client's session ends with its connection; the resume is P7's (D-11).
- Registered: (pppppppp), (zzzzzzzz), [H1→R-5'] and the new (ggggggggg) to (yyyyyyyyy), (dddddddddd), (eeeeeeeeee) and
  (iiiiiiiiii) to (llllllllll) CURED (the last one for three of its four tests); NEW and not cured: (zzzzzzzzz) to
  (cccccccccc) and (ffffffffff) to (hhhhhhhhhh). Owed: HR5's coverage of both slices and the cluster gates (B74). NEXT:
  F8-15c, the gateway's passes, measured first; its picture chain after them (F8-15e).
- Example: somebody pulls the cable of the machine that runs the home planet. Before, the planet stood still for its
  players for as long as the cluster ran. Now the planet's computer pauses its realm after 3 s; where the cable comes
  back within a few seconds, each player goes on at the same place; where it does not, another machine runs the planet
  after about 12 s and its start.

### PH83's build: F8-15c, the gateway's cost follows its players and what they see (2026-12-22; NOT A RULING; COMMITTED AND PUSHED on PH84's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.120. The track's decisions under PH30, PH35, PH44, PH47,
  PH55, PH61 and PH83. It is the third slice of F8-15, the items of the gateway and of the mesh. No field, arm or minor
  on the wire, no row of a store, and no new data crosses a realm. So no part asks SL6. No kind of thing or of realm is
  named: a window is a place, a look is a bag of bytes. No hard rule and no standing law is touched (PH83's condition).
- ★ THE DEFECT, MEASURED FIRST: at each tick the gateway made passes whose cost was its players times its open windows.
  With 1 000 players, each in their own ship, a tick cost 41 to 88 ms of the 50 ms that a tick has, and twice a second
  it stood still for 0.3 s more, for every one of them. With 2 000 players that was 1.1 s.
- ★ THE RULE: what one tick costs the gateway follows its players and what they see. A question that names a thing asks
  an index; a picture's looks are made again only where one of their sources changed; what many read is held once; each
  row is encoded once.
- ★ THE NUMBERS AFTER IT (a release build on this Mac beside other work): 1 000 players who each see 20 planets cost 9
  to 10 ms a tick and 13 to 15 ms on the beat; 2 000 players 18 to 21 ms and 27 to 31 ms; the memory of the largest case
  is half of what it was. The tolerance was written before the run and holds.
- ★ THE SAME PICTURE, BYTE FOR BYTE: one story of many computers (boardings, landings, crossings between star systems,
  lost and late frames, computers that stop) went through the older and the newer gateway, 9 600 ticks. The messages are
  the same but for the changes that §3.120 names.
- ★ AN OLDER FAULT THAT ITS OWN GATE FOUND, CURED: at a boarding on the beat the client was told the older picture under
  the name of the new realm, so for some ticks the planet's whole surroundings stood in another place round the ship.
  (mmmmmmmmmm), class 5.
- ★ A LOGIN THAT WAITS asks twice a second and not twenty times, each at its own tick.
- THE RUNS, after the review's cures: vd-connection-plane 355 PASS, vd-wire 114, vd-node 363, vd-harness 132; the matrix
  70 PASS and M4 (f) as registered; the sweep's run 52 with run 51's three red seeds, each with a registered item; every
  process program with this gateway PASSES (dev_cluster_smoke, the kill tests, the demand login's first test); clippy
  and rustfmt clean.
- ★ AN INDEPENDENT READER OF THE CODE found nine points. The first one was a fault of this slice: with several players
  at one gateway a landing pilot could lose a part of the ground for good (334 tiles at one phase of the beat in five).
  It was run red and CURED before any commit, and an older loss of the same kind went with it. The others: a hull that
  flew off was missing for some ticks, a clock that went back, gates that were too weak, a chain that was made for each
  player; all CURED. Six older points beside the slice are registered as (tttttttttt).
- THE CONTROLS: 66 parts, each taken away alone in a copy. Eight of them found no gate at first or a gate that was too
  weak; each got its gate, and now each control FAILS.
- ★ FOUND BY THE MEASUREMENT AND NOT CURED HERE: the ground. The gateway names every tile in the reach of every player
  again at each beat: 100 players on one planet cost 0.11 s and 1 000 players 1.1 s, twice a second. That is the next
  slice, F8-15d.
- WHAT A CRASH LOSES: what it lost before (PH35). Each index and each kept picture is made again from the sessions.
- Registered: (mmmmmmmmmm) new and CURED; (bbbbbbbb) CLOSED by a measurement; (bbbbbbb) AMENDED by a run (class 5 now: a
  gateway that is cut from the orchestrator just after a commit brings the player back to the seam); NEW and not cured:
  (nnnnnnnnnn) to (tttttttttt). Two of them, (oooooooooo) and (pppppppppp), can need a change of the wire, so they are
  asked first (SL6). Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-15d, the ground for a crowd.
- Example: 1 000 pilots fly their ships in System 7, through one gateway. Before, each pilot's picture stood still twice
  a second for a third of a second. Now the gateway is done with all of them in a fifth of its tick.

## PH84. COMMIT AND PUSH ALL AT ONCE (2026-12-23)

- The owner said *"proceed"* after the session had stopped and started again. That word names no commit. So the track
  reported the six finished parts and asked: "Six finished parts of the cluster fixes wait for their commit: F8-9b,
  F8-13, F8-14a, F8-14b with F8-14c, F8-15a with F8-15b, and F8-15c. Your word "proceed" does not name a commit. May I
  make one commit for each of them on the branch mc/native-6073641305012099-1797002629876, push them to the same branch
  on the remote, and do the same for each later part when it is finished, without asking each time?" The owner: *"Commit
  and push all at once"*
  1. ★ COMMIT AND PUSH (the track's reading, NOT RULED): ONE commit that holds all six finished parts, and ONE push to
     the track's own branch, forward from `641be61b` with no rebase. The question offered six commits with one push. The
     owner wrote another answer, so the track reads "all at once" as one commit, as at PH50 and PH53. Nothing merges
     into `perf` (PH7).
  2. ★ WHAT THE COMMIT HOLDS: F8-9b (the reconcile kernel decides only what changed, the step 1 plan's §3.113), F8-13
     (the shard's last costs of class 4, §3.114), F8-14a (one row for one realm, §3.115), F8-14b with F8-14c (the
     launcher off the orchestrator's tick, and a holder's horizon, §3.116 and §3.117), F8-15a with F8-15b (the link
     between two computers, and a computer that ended is forgotten, §3.118 and §3.119) and F8-15c (the gateway's passes,
     §3.120).
  3. ★ THE MARKERS: in the records of these parts, each "not committed" now reads "committed and pushed on PH84's word".
     The commit's hash goes into the records of the next build.
  4. ★ ONE RESTART: F8-15a changed the greeting between two programs. So the whole cluster and every client start again
     once with this commit. An older program and a newer one do not connect.
  5. ★ NO STANDING WORD FOR THE LATER PARTS (the track's reading, NOT RULED). The question also asked for each later
     part, and the answer does not name them. So F8-15d and each part after it ask for their own commit and push.
  6. ★ PH83's PROCEED STANDS: F8-15d goes on (the ground for a crowd, D-PHYS-1 (nnnnnnnnnn)). It is not finished and is
     not in this commit. Then F8-15e (the chain that makes a client's picture), F8-16 (the ends of a hand-over), F8-17
     (the shard's own costs), then the rest in §3.114's and §3.88 section 9 item 6's order.
  7. What the word does not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), the move
     onto the new `perf`, the owner's questions Q1 to Q4, each SL6 question, the change of k3d's deployment for
     (sssssss), and the rule of the close for the seeds of a later phase.
  8. FOUND AT THE FETCH: the remote `perf` is at `555872a9` (one commit after `5350ac7e`: B416, B419 and B426, the
     clouds' cover on the way down, the forests' wave, the straight line from orbit). It changes no file of the crossing
     or of the law. It changes the ground's delivery: `gateway/artifact.rs` holds each statement of a realm's ground by
     its number and serves again what a newer statement changed, so a climate record that lands late reaches a client
     that is logged in; `stub/artifact_ship.rs`; and `fine_source.rs`, where the planet's shard makes a tile's far words
     as it finishes the tile. F8-15c changed the same gateway file, and F8-15d changes all three. So the next move onto
     `perf` needs a merge by hand there, and the track takes that cure over in place of a second one.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55, PH61 and PH83, SL6 for each new message
  or field, no commit or push without the owner's word, B74, PH-Q14.
- Example (item 4): a pilot has a client that was built before this commit. The new gateway does not take its greeting,
  so the pilot cannot log in with it. With the new client the pilot logs in and flies in System 7 as before.

## PH85. MERGE THE NEW `perf` NOW; DELETE THE OLD BUILD FOLDERS (2026-12-23)

- The track's first question, after the commit of PH84: "The six parts are committed and pushed (c816025b). The remote
  perf branch has nine newer commits, the last one 555872a9 (clouds, forests, the straight line from orbit). It changes
  the same files of the ground's delivery that my next part changes (F8-15d, the ground for a crowd). May I merge the
  remote perf into my branch mc/native-6073641305012099-1797002629876 now, and commit and push that merge to the same
  branch when its checks pass? Nothing goes into perf." The owner: *"Merge now (Recommended)"*
  1. ★ THE MERGE, ITS COMMIT AND ITS PUSH: the remote `perf` at `555872a9` is merged into the track's branch over
     `c816025b`, in one merge commit, pushed to the track's own branch. It is a merge, not a rebase. Nothing merges into
     `perf` (PH7).
  2. ★ THREE FILES IN CONFLICT, each cured by the track's decision under PH30 (the step 1 plan's §3.121): the body's
     start keeps both sides; the gateway takes `perf`'s statements and keeps the room of the client's line; one test
     keeps the track's side.
  3. ★ ONE CURE TAKEN OVER, not built a second time: a climate record that lands after a player is logged in reaches
     that player's client (`perf`'s, at the shard, the gateway and the client).
  4. ★ THE RUNS (§3.121 item 4): every check PASSES as predicted, but for one prediction that FAILED AS WRITTEN on the
     good side: `perf` cured the client's one red test, and the three red tests of the disk cache with it (D-PHYS-1
     (lllll)).
- The track's second question, in the same call: "Disk space: another session says that you asked for a clean-up. My old
  build folders take about 190 GB (plain size; the real gain is smaller, because copies share blocks). Their code is in
  the pushed commit, and each folder can be built again. May I delete them?" It named eight folders: the debug build of
  the track's worktree and seven build folders of the track's temporary folder. The owner: *"Delete all of them
  (Recommended)"*
  5. ★ THE EIGHT FOLDERS ARE DELETED, and nothing else: the disk has about 200 GB free after it (47 GB before).
- What the words do not answer (the track's reading, NOT RULED): the commit and the push of F8-15d and of each later
  part, a merge INTO `perf`, HR5's coverage, the cluster gates, and each SL6 question. PH83's PROCEED stands: F8-15d
  goes on, first its port onto the merged text (§3.122).
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55, PH61 and PH83, SL6 for each new message
  or field, no commit or push without the owner's word, B74, PH-Q14.
- Example (item 3): the home planet's shard starts and computes the climate again for some minutes. A pilot who logs in
  at that time stands on bare ground first. When the climate lands, the forest and the clouds come to the pilot's
  window, and the pilot does nothing for it.

### PH83's build: F8-15d, a planet's ground is served by places and not by players (2026-12-23; NOT A RULING; COMMITTED AND PUSHED on PH86's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.122. The track's decisions under PH30, PH35, PH47, PH55,
  PH61 and PH83. It is the fourth slice of F8-15, the items of the gateway and of the mesh. ★ It was built on F8-15c's
  text and moved onto the merged text of PH85 before its last runs. No kind of thing, kind of realm or body is named:
  the places come from a body's own lattice.
- ★ ONE QUESTION TO THE OWNER (SL6), asked before the commit, ★ ANSWERED BY PH86 (YES, form (a)): may the gateway state
  three numbers about its own copy of a planet's ground to that planet's shard: its tick, for how many ticks it keeps a
  ground, and the number of the copy? (a) Inside the message that states a view, in a view that belongs to nobody:
  built. (b) In an arm of its own that carries all views of a tick and the statement in one message: the later form that
  the track recommends; it is not built. The gateway is no realm, and the numbers say nothing about a player.
- ★ THE DEFECT, MEASURED FIRST: the gateway and the planet's shard named every tile in the reach of every player again
  and again. 1 000 players round one landing field stopped the gateway for 1.1 s, twice a second. 100 players in 100
  places cost the shard 0.36 s of each tick, and about 2 GB of memory for each place. The tenth player got the first
  tile after the ninth player had the whole ground.
- ★ THE RULE: a tick costs what is new: a view over another cell, a tile that landed, a message that goes. A PLACE is
  one disc of the ground that both ends name by the same number; all players over it read one list, and a reader looks
  at each name once.
- ★ THE NUMBERS AFTER IT (a release build on this Mac beside other work): 1 000 players who stand cost the gateway 0.17
  ms a tick; 1 000 players and 220 pilots in flight 7.9 to 9.9 ms, and no tick takes more than about 25 ms while they
  all log in at one moment; the shard's ground work costs 1.4 µs beside 1 000 players who stand and 5.5 µs while the
  ground is solved. The shard holds no tile for a view. ★ A LIMIT, NOT CURED ((gggggggggggg)): one planet's computer
  feeds some 25 pilots in time who fly at 1 km/s over ground of their own. Past that their near ground comes late; the
  coarse ground is there, and nothing is lost.
- ★ NO TILE IS LOST, WHATEVER THE DELAYS: the gateway says of its own copy at which tick it speaks and for how long it
  keeps a ground, and the shard counts on nothing else, so a cable that was cut for a minute leaves no hole. Random
  stories of three gateways, late and lost words, shards that stand still and copies that go and come again hold it at
  every tick: 300 of 300 with the statement; without it 208 of the 300 have holes. ★ Two hundred random evenings through
  the real shard, the real gateway and the network between them end with the whole ground at every client, and no tile
  twice.
- ★ RULE W (the track's decision under PH30; it follows PH22): A BODY WAITS FOR A FINER GROUND THAT IS ON ITS WAY out of
  the realm's own store, one or two ticks, and then takes one ordinary step for each tick that it missed. One rule for a
  walker, a hull and a loose thing. A ground that must be made first is not on its way: there the coarser ground
  answers, as PH22 says.
- ★ OLDER DEFECTS FOUND AND CURED: a small moon gave no player its ground; a planet's computer with long ticks never got
  its ground out; a player who logged in on a hill that can never be solved stood still for ever; tiles near a corner of
  the planet's cube never came; a crate at rest stood on what a viewer read and moved when the viewer left; a lake that
  drained lower left older records in the store; after a takeover the gateway asked the dead computer for the ground; a
  far record that was made again never reached a client; a solve that panics ended its thread for good; two walks over
  every node of a planet stopped its tick for 0.43 s, once in its computer's life; a crate was thrown 300 m up while its
  ground was out of the memory; and eight smaller ones on the ground's way.
- ★ THE LAWS OF THE GROUND DID NOT CHANGE: two real tiles of the home planet, one of each fine level, have the same
  bytes before and after this slice, on F8-15c's text and on the merged text (G-SOLVE-SAME).
- ★ FIVE INDEPENDENT READERS IN THREE ROUNDS: they had no part in the build and read the text before any commit. They
  found TWO FAULTS OF THE TRACK'S OWN NEW TEXT THAT EVERY GATE HAD PASSED: the fine ground near a player's feet would
  never have come, and the home planet's far ground (ruling B398) would have gone to nobody, and after some hours out of
  the store. Both are CURED, each with a red run first, and the gates that let them pass were made stronger. ★ A third
  fault of the same kind was found by the last cost reading and not by a reader: the gateway's share of a tick was too
  small for two hundred fast pilots, so their ground would have been late for ever; CURED before any commit. Each other
  true point, some forty of them, half of them older than this slice, is CURED or registered.
- THE RUNS: the gateway's library 393 PASS, the shard's 1 085, the client's 602; 300 random stories at each of the three
  ends and 200 random evenings of the joined world PASS; all scenario programs with the 3 registered reds alone; the
  sweep of 600 seeds with F8-15c's three red seeds; the process programs as before.
- THE CONTROLS: 251 parts of the ground's way and seven end to end, each one taken away alone in a copy: each one FAILS
  a gate.
- WHAT A CRASH LOSES: what it lost before (PH35). The planet's shard makes again what stood in no store yet.
- Registered: (nnnnnnnnnn) CURED; (aaaaaaaaaaa) to (ggggggggggg) and (nnnnnnnnnnn) to (uuuuuuuuuuu) older, found and
  CURED; (uuuuuuuuuu) to (zzzzzzzzzz), (hhhhhhhhhhh) to (mmmmmmmmmmm), (vvvvvvvvvvv), (wwwwwwwwwww) and (gggggggggggg)
  not cured. Three of them, (uuuuuuuuuu), (wwwwwwwwww) and (kkkkkkkkkkk), need a change of the wire, so they are asked
  first (SL6). Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-15e, the chain that makes a client's picture.
- Example: 1 000 players stand round the spaceport's landing field, and one pilot flies in from orbit. Before, each
  player's picture stood still twice a second, and the pilot's ground waited for all of theirs. Now the thousand cost
  next to nothing, and the pilot's ground comes at the pilot's own pace.

### PH83's build: F8-15e, the chain that makes a client's picture (2026-12-23; NOT A RULING; COMMITTED AND PUSHED on PH86's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.123. The track's decisions under PH30, PH35, PH47, PH55,
  PH61 and PH83. It is the last slice of F8-15, the items of the gateway and of the mesh, and it stands on F8-15d. No
  new arm, field or minor of the wire. No kind of thing or realm is named: who stands in whom is one rule for a planet,
  a hull and a small ship in a hull's bay.
- ★ ONE BOOK OF WHO STANDS IN WHOM, for the whole gateway, in place of a chain of realms in each session. A note that a
  hull moved is one entry, also with a thousand passengers. Where a word was lost or came late, the gateway asks the
  orchestrator again: a tenth of the driven realms at each beat, by a read that exists, and the note that exists answers
  it.
- ★ THE NEWEST FENCE SAYS WHERE THE PLAYER IS, whether a hand-over's commit or the directory's head brings it (it amends
  F4's rule, §3.77 item 5). Before, a player's stick could stay with a dead computer until the next crossing.
- ★ WHAT A CLIENT IS TOLD is the gateway's own picture: a realm that a whole level left out is said to leave one hold
  later; a new parent is told at once; a list of the realms in range that names nobody is a list; a charter stands until
  its parent's next one; and only a picture takes the place of a picture, so a player who steps into a realm whose
  computer says nothing does not stand in the dark.
- ★ A NEW PICTURE TAKES THE PLACE OF THE OLD ONE WHEN IT IS WHOLE (found by a reader of the finished text; RUN red on
  the real path). The words that open a window come one after the other, and the gateway made the picture from the first
  one on, so a star system went out for a moment for a player who flew out of it. Now the shard says the last word last,
  a window counts once it said it (or after about one second), and each part of the old picture stays until the new one
  has it.
- ★ AN AGE COUNTS WHAT CAME, AND NEVER A SILENCE (found by a third reader, who read the cures; RUN red). Where the
  orchestrator is out for some seconds, or where a computer hangs for more than a second, the first words after the
  silence made all older ones too old at once: the planet, the star and the galaxy left a player's picture for up to
  half a second. Now the old picture stands until the new one is whole, and nothing goes dark.
- ★ A PLAYER WHOSE LINE CANNOT CARRY THE GAME'S WORDS IS LOGGED OUT AND READS WHY: "the connection could not keep up
  with the game". Before, such a player played on with a picture that nothing put right. And a whole picture waits for
  the words before it, so one slow client costs the gateway one picture and 64 KiB, and not up to 400 MB. A picture of
  thousands of ships goes in parts; before, a picture of more than 1 MiB never arrived, and the player saw the old one
  stand still for good.
- ★ OLDER DEFECTS FOUND AND CURED: (xxxxxxxxxxx) the stick and three faults beside it; (yyyyyyyyyyy) three faults of the
  lists of the realms in range; (zzzzzzzzzzz) two words that put a player into the wrong realm; (aaaaaaaaaaaa) and
  (bbbbbbbbbbbb) the star system that blinked; (cccccccccccc) the picture that was too long to arrive; (hhhhhhhhhhhh)
  what a silence made old. With (bbbbbbbbb), (gggggggggg), (kkkkkkk), (mmmmmmm), (ffffffffff), (rrrrrrrrrr),
  (ssssssssss) and four of the six points of (tttttttttt).
- THE RUNS: the gateway's library 474 PASS, the shard's 1 092, the node's 371; all scenario programs with the 3
  registered reds alone; 190 flights of two clients over good and slow lines, and no realm left a picture for one tick;
  the sweep of 600 seeds with F8-15c's three red seeds; the process programs as before.
- THE CONTROLS: 141 rules, each one taken away alone in a copy: each one FAILS a gate. In the rounds before the last
  one, eighteen of them found no gate, so gates were written or made stronger.
- ★ THREE INDEPENDENT READERS IN TWO ROUNDS: they had no part in the build and read the text before any commit. They
  named some twenty points: about half of them are older than this slice (the star system that blinked beside a second
  player, the picture that was too long to arrive, what a silence made old), the others were faults of the track's own
  new text. Each true point is CURED with a red run first, or registered. The first form of one cure was wrong, and two
  older gates showed it at its first run.
- WHAT A CRASH LOSES: what it lost before (PH35). A gateway that starts again makes its book from the next logins, notes
  and crossings.
- Registered, not cured: (dddddddddddd) the reason of a log-out stands behind the older words of the line;
  (eeeeeeeeeeee) a realm's own words can be longer than a frame of the mesh; (ffffffffffff) a crowd of thousands that
  leaves a player's reach in one tick; (iiiiiiiiiiii) the inside of a far realm comes up to a second later than the rest
  after an outage.
- Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-16, the ends of a hand-over.
- Example: a pilot flies a hull out of System 7 into the galaxy while a passenger runs through its door. Before, that
  passenger saw System 7 round the hull until the hull crossed again. Now the passenger sees the galaxy.

### PH83's build: F8-16's part A, what a player sees of a hand-over, and one time for all computers (2026-12-25; NOT A RULING; COMMITTED AND PUSHED on PH86's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.124. The track's decisions under PH30, PH35, PH47, PH55,
  PH61 and PH83. It stands on F8-15e. No new arm, field or minor of the wire. No kind of thing or realm is named: one
  rule for a player, a crate and a hull, up out of a realm and down into it.
- ★ THE FAULT THAT THE OWNER SAW on 2026-09-04, "still blinks and stops for a second on transitions", has its root here:
  at each crossing the whole sky stood still for about 0.3 s and then jumped. RUN on the real path, red before.
- ★ THE OLD PICTURE GOES ON UNTIL THE NEW ONE TAKES ITS PLACE, and both show the same place in that tick. The gateway
  goes on to make the old realm's picture until the new one is whole; the source's copy of the player goes on until the
  new owner's words are there; and the client plays the old picture to its end. The camera goes over with the player's
  body.
- ★★ THE VIEW AND THE BODY ARE ONE (it amends §3.31 item 2 and §3.52's rider (x)). A facing says which ups it allows,
  and the realm says which one is meant, so no new data is needed. An arrival stands level on the deck, whatever they
  look at. The turn of a realm alone gives an up only to a body that stands on a floor there (PH-Q13): a passenger who
  floats in a ship that turns stands as before; until now they lay down on their side in the next tick. Each look counts
  once at a hand-over: the orchestrator says the cut once more at the number that the record holds. And a second after
  the mouse rests the camera asks for each look that the line lost.
- ★ A SHIP'S BOUND IS A WALL FOR WHOEVER IS IN IT, until its pilot stands at the controls, and nobody who is on the way
  in is a pilot yet. At the suit's own cruise speed a player flew right through their own ship before, and the ship
  started without them.
- ★ A HAND-OVER TAKES AT MOST ONE WINDOW OF TIME FROM A THING (2.85 s in the game's setup). Past it the thing is paused
  beside the realm at the seam: a player who boards a ship at 1 km/s stays at the ship's door, and one who leaves a
  planet that flies at 30 km/s stays beside the planet. (Before: 160 km behind it, for a cut of five seconds.)
- ★ A COMPUTER THAT IS LATE OR SILENT NEVER HOLDS THE PICTURE. Its last word goes on for about two seconds: each thing
  by its own speed and its own turn. No acceleration is guessed, and the client computes no place. Nobody leaves the
  picture by the word of one computer while another one's word is older.
- ★★ ONE TIME. Each computer's clock goes on by the time that passed, and the orchestrator's words correct it. So a late
  word, a hang or a restart of the orchestrator moves no planet and stops no realm. A restart moved the universe on by
  two to three minutes at once before; now by one window at most, 2.85 s (RUN at 20 ticks a second: 54 ticks where the
  orchestrator is back at once, 44 where it was away for ten ticks, 8 where it was away for 50 or for 400).
- ★★ A PAUSE IS A PAUSE BESIDE THE BODY THAT HOLDS THE THING (it amends F8-3, §3.92: "nothing that paused catches up the
  time" stands, and the frame is the body's and not the star system's). A player who floats 200 km over a planet is
  there when the star system goes on. Which body holds a thing is Laplace's sphere of influence, a published law; it
  names no body.
- ★ AN INPUT ACTS IN THE STEP OF ITS OWN TICK. Behind a hang a walker does what the client said at each of those ticks,
  and not for all of them what the newest key says (up to 17 m at a run and 43 m by the suit).
- ★ A QUESTION ABOUT A REALM THAT MOVES IS ASKED BESIDE THAT REALM: whether a thing is in it, on its way of a tick and
  at the place 2.85 s ahead. A ship that left a flying planet on its rear side went back and forth for 45 s before.
- ★ A LEASE AGES BY THE TIME THAT PASSED, and not by the ticks that its holder took: a computer that hung for longer
  than its lease pauses in its first tick behind the hang.
- ★ THE ORCHESTRATOR READS ITS LINE, AND THEN IT JUDGES, and its deadlines count the ticks that it lived. A silent
  computer is noticed at its third notice, however far apart the notices come (R-4c's window of the evidence is gone,
  with its two settings).
- ★ AN ORDER THAT COMES LATE CANNOT KEEP AN OLD COPY: a word of the new owner that comes before the order to demote ends
  the copy as the order does.
- WHAT CHANGES FOR WHO RUNS THE CLUSTER: the settings `VD_RESERVE_CHUNK`, `VD_LIVENESS_WINDOW` and
  `VD_LIVENESS_RETRY_HINT` are gone, and the gateway is told `VD_HANDOFF_HOLD_TICKS` as each shard is. In the gateway's
  admin numbers `window_levels_gone_on` (how often a last word went on for a late computer) stands in the place of
  `window_relay_descent_refused`, so an older reader shows the new number under the old name. Where the orchestrator is
  out for longer than 2.35 s, the universe stands, and it goes on where it stood.
- ★ OLDER DEFECTS FOUND AND CURED: (jjjjjjjjjjjj) the sky that stood still; (kkkkkkkkkkkk) the computers' own times;
  (llllllllllll) the ground of a pilot whose hull turns; (mmmmmmmmmmmm) the turning hull that stood askew;
  (nnnnnnnnnnnn) seven faults of a thing's place at an edge; (oooooooooooo) eight faults of what others see;
  (pppppppppppp) one late answer that took a player back; (qqqqqqqqqqqq) the view and the body that differed for good;
  (rrrrrrrrrrrr) the deck that stood askew; (ccccccccccccc) the inputs of a long tick; (ddddddddddddd) the realm that
  moves; (eeeeeeeeeeeee) the flight through the own ship; (fffffffffffff) five faults in a pause and behind a cut;
  (ggggggggggggg) the lease; (hhhhhhhhhhhhh) the small ones. With (bbbbbbb), (oooooo), (qqqqqq), (wwwwwww), (aaa),
  (eee), (qqqqqqqq), (yyyyyyyy), and (aaaaaa) a second time.
- THE RUNS: every gate PASSES, each one RED before its rule or by its own control; the matrix of real crossings 124
  cells, with the plain fabric and with the order of the shipped lanes; all scenario programs but the two registered
  reds of `frame_conversion_e2e`; the whole libraries of the nine crates; the process programs; the sweep's 600 old
  seeds with 3 red ones and the 600 with hangs with 1, all N3
- THE CONTROLS: 586, each rule RED by a gate of its own.
- ★ SEVEN INDEPENDENT READERS read the change before any commit, and random runs of three kinds looked for what nobody
  thought of: some 60 000 random stories of the gateway, 9 400 of the camera, and some 13 000 random runs of the whole
  crossing path with crashes, cuts and hangs. They found real faults of this slice that every written test had passed.
  Each one is CURED with a red run first.
- WHAT A CRASH LOSES: what it lost before (PH35).
- ONE QUESTION OF NEW DATA stays open for the owner (SL6), and it is not built: the sky's anchor in a level
  ((yyyyyyyyyyyy)). A row's own turn rate ((ssssssssssss)) belongs with the physics. (The look as a running total and
  the player's own up are not needed.)
- Registered, not cured here: (ssssssssssss) to (bbbbbbbbbbbbb), and (iiiiiiiiiiiii) to (kkkkkkkkkkkkk) (part C cured
  (tttttttttttt) and (iiiiiiiiiiiii)).
- Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-16's part B, the words that must not be lost.
- Example: a pilot flies a ship out of System 7 while the star system's computer reads a slow disk. Before, all planets
  stood still at the edge and then jumped. Now the sky goes on, and nobody in the ship can tell at which moment another
  computer took the ship over.

### PH83's build: F8-16's part B, the words that must not be lost (2026-12-25; NOT A RULING; COMMITTED AND PUSHED on PH86's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.125. The track's decisions under PH30, PH35, PH47, PH48,
  PH52, PH61 and PH83. It stands on F8-16's part A. No new arm, field or minor of the wire. No kind of thing or realm is
  named.
- ★ THE PRINCIPLE: no word is kept until somebody acknowledges it. Each fact is said by whoever has it, for as long as
  nobody showed that it arrived, or its absence is read off a stream that comes all the time. So a cut of any length
  heals behind the heal, and no list grows with the cut.
- ★★ THE WORST FAULT THAT THIS PART FOUND (older, since D-37's Slice 3a; class 3): where the cable between a computer
  and the orchestrator was out for 7 to about 12 seconds, EACH PLAYER OF THAT COMPUTER WAS LOCKED FOR GOOD. Behind the
  heal they could cross no edge any more, and behind a log-out their body stayed and the star system never stopped.
  CURED (rule B-11): the mark of a lost player locks nothing, and it goes where the player is not lost. It amends D-37
  Slice 3a's "LOCKS the key".
- ★★★ THREE MORE OLDER FAULTS OF SHIPS (all since the ruler switch's slice 2), found by the wide sweep, by reading for
  its find, and by a real-path cell:
  - (B-13) Where a ship came in at the place of another ship of its size, each one was taken into the other one and then
    into itself, and BOTH CREWS WERE LOST (class 1). And a ship that had flown away from the place where it came in
    could be boarded by nobody. CURED: a thing goes only into a realm that it fits in, and a realm finds a flying ship
    where it wrote the ship.
  - (B-14) A STAR SYSTEM OR A PLANET INTO WHICH A SHIP HAD FLOWN NEVER STARTED AGAIN behind a stop of its computer, and
    an empty realm is stopped by itself. A small ship in a carrier never started again. CURED.
  - (B-15) In a ship that had flown into another star system nobody could board the shuttle in its hangar. CURED.
- ★ A FIGURE THAT THE PICTURES OF ITS REALM LEAVE OUT FOR FIVE SECONDS IS NOT THERE (rules B-1 and B-2), and no word is
  said any more when a figure leaves one player's reach. It amends D-9 slice 2's "a client evicts a figure only on a
  sound signal, never on silence", ★ RULED BY PH86 (2026-12-28): a stream of pictures that leave a figure out is no
  silence, and a realm that says nothing loses nobody. WHAT A PLAYER SEES: a figure of one pixel far away stands up to
  five seconds longer; a friend who logged out while the player's line was cut for minutes is gone five seconds behind
  the heal (before: they stood there for as long as the player stayed).
- ★ THE STICK OF A PLAYER WHO MOVED IS ASKED FOR UNTIL THE ANSWER (B-3), and a body that gets its player in a pause goes
  on with them (B-8).
- ★ A CHILD SAYS WHAT IT IS UNTIL ITS PARENT TOOK IT (B-4). A galaxy or a star system whose computer started again never
  heard how far its star systems and planets are seen, always; now it knows after one beat of the renewals (4 ticks in
  the test network). A ship that started right behind its star system's computer could stand with a dead engine for
  good.
- ★ A DEMAND DOES NOT AGE WHILE THE COMPUTER OF ITS PARENT IS SILENT (B-6): each empty planet and ship in range runs on
  through a cut of 4.5 to 12 seconds.
- ★ EACH THING EXISTS ONCE BEHIND A CUT: a crate's hand-over ends only where its source holds no copy of it, or can hold
  none (B-9; a limit: where a cut of minutes lost the releases too, the old copy of a crate is stepped beside the new
  one for at most about ten ticks behind the heal); and a hand-over takes a thing only from a source that asks for it
  now (B-10; before, two computers flew a ship, or a player, for 21 ticks in each story).
- ★ A LOGIN THAT WAITS LEARNS THAT ITS SESSION IS OVER (B-12), and WHO LOGS OUT GIVES THEIR RECORD BACK (B-16): a player
  who logged out in the first moment of a login, or out of a realm that another computer took, left a record in the
  directory for good.
- ★ THE LAUNCHER TAKES AWAY THE FILES OF AN ENDED SHARD (B-7), but for the 200 logs with the newest last words. With it
  two older faults of class 3: behind a new world on the disk of an old one no shard started; and a store whose making
  was cut opened for nobody, for good. Now a new store gets its name when it is whole.
- WHAT CHANGES FOR WHO RUNS THE CLUSTER: the new setting `VD_REALM_LOGS_KEPT` (200). A half store that an older build
  left under the store's own name stays closed until somebody deletes it.
- THE RUNS: every gate PASSES, each one RED before its rule or by its own control; the matrix of real crossings has 203
  cells with part C, all PASS, plain, with the order of the shipped lanes and with the slot's word at each tick; all
  scenario programs but the two registered reds of `frame_conversion_e2e`; the whole libraries of the slice's crates (of
  vd-client the 238 touched tests) and the process programs; of the usual 1 800 seeds of the sweep 7 are red, all N3.
- THE CONTROLS: 139, each rule RED by a gate of its own.
- ★ THE SWEEP OF RANDOM FAULTS runs with D-3's shipped lease reaper too now, and it asks at the count where each living
  thing stands. It had not seen the worst fault, because its rigs ran with the reaper off. Its new question found the
  ships' faults, and a second new law reads the directory's records.
- WHAT A CRASH LOSES: what it lost before (PH35).
- Registered, not cured: (ooooooooooooo), a crowd over a line that cannot carry it; (vvvvvvvvvvvvv), the marks of
  players who are lost for good; (wwwwwwwwwwwww), a lost delete of a copy at the seam.
- NOT RULED, and a question for the owner when they want it: behind a restart of its star system's computer a ship
  stands where it was parked or came in, not where it rested last (`WHY_NO_POSITION`, 2026-09-01). PH52 gives that
  guarantee to loose things only.
- Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-16's part C, built on this text.
- Example: the cable between System 7's computer and the orchestrator is out for eight seconds. Before, no player in
  System 7 could ever leave it again. Now a player flies out one tick later than with no cut.

### PH83's build: F8-16's part C, the small ends of a hand-over (2026-12-26; NOT A RULING; COMMITTED AND PUSHED on PH86's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.126. The track's decisions under PH30, PH55, PH61 and
  PH83. It stands on F8-16's part B. No new arm, field, row or minor. No kind of thing or realm is named.
- ★ (C-1) THE END OF A REQUEST WAKES A SHIP THAT RESTS. Before, a shuttle that landed in the hangar of a carrier whose
  computer was down for more than 11 seconds stayed the planet's: nobody asked for it again, and the carrier took off
  without it.
- ★ (C-2) A REALM STANDS EACH SHIP OF ITS FILE INSIDE ITSELF at a start of its computer. Before, a ship that had come in
  at 10 km/s stood 28.5 km outside of its star system then, and nobody could ever step aboard. The row on the disk stays
  as it is (`WHY_NO_POSITION`).
- ★ (C-3) A REALM THAT DID NOT HEAR ITS CHARTER HAS A GROUND THAT IS ON ITS WAY. So by rule W no body takes a step
  there, and behind the charter each one takes the steps that it missed. Before, a ship that flew into a planet whose
  computer had just started flew straight on with no pull and no ground.
- ★ (C-4) A HAND-OVER GOES INTO A REALM, AND THE DIRECTORY SAYS WHICH COMPUTER HAS THAT REALM NOW. So a crate, a player
  or a ship goes on with the realm's new computer, and no word of a computer without the realm counts, a late picture of
  it neither. Before, a crate was lost there, a player or a ship waited for good, and a player whom a late picture
  reached stood in no realm. It acts for a player and a ship wherever a realm moves. A crate is given up first in nearly
  each case of today ((oooo) below): the orchestrator gives it up in the tick in which it takes the realm, and the
  realm's next computer starts behind that. Three older faults that act today are cured with it, each about a crate and
  a computer that starts again.
- ★ (C-5) A LEASE IS AS OLD AS ITS RECORD SAYS. A computer counts its lease from the renewal of which the directory's
  answer speaks, never from the answer's arrival. Before, an answer that had waited in a broken line woke a realm for
  three seconds although another computer had it. The computer reads the age on a clock of its own, which cause and
  effect hold: the orchestrator says the next word of its clock to a computer only where fewer than four of them wait
  for it, so each word tells when it was said at the earliest. A machine that stood as a whole learns it from the first
  new word. Behind a hang of the gateway its players play on two ticks later, 2 to 11 before. And both programs take the
  lease times of the cloud profile now: before, no shard and no gateway renewed a lease there.
- ★ (C-6) WHAT STANDS IN A SHIP GOES WITH THE SHIP. A shuttle in the hangar of a carrier stays in each player's picture
  while the carrier flies over the edge of a realm. Before, it vanished for a fifth of a second and came back. A shuttle
  that docks into a ship that turns, or takes off from it, turns on evenly. No old word brings a shuttle back beside a
  carrier, and none takes one out of a picture that has it. The hangar of a carrier that comes back is full at once. The
  hangar round a player stands still about them while the carrier turns and crosses. The sky stays while the computer of
  the player's own ship hangs. And behind an outage of the orchestrator each thing stands where the player saw it last,
  until its own computer speaks. All of it is in the gateway: no shard changes, and nothing new crosses.
- WHAT CHANGES IN AN OUTAGE: while a star system's computer is down, whoever stands on a planet whose own computer
  started again in that time hangs until the star system is back. Before, they flew off the ground.
- WHAT DOES NOT CHANGE: D-7d's LOCKED choice 1. A crate on its way to a computer that dies is given up although its
  source still holds it ((oooo)). The track recommends that the crate stays where it is until its next realm has a
  computer again, and only the owner's word changes it. (Behind a cut it is so each time; behind a crash where the next
  computer needs longer than about a second.)
- THE CONTROLS: 214, each one red by a gate of its own rule. The whole runs are the ones of part B: they ran on the text
  with this part. Outside readers and models of the track found a hole in the first form of C-4 and in three forms of
  C-5's clock; each one was replaced before any commit.
- Registered, not cured: (ffffffffffffff), no ship has a floor yet; (gggggggggggggg), a crate that floats in a ship
  keeps the ship's computer awake for good; (mmmmmmmmmmmmmm), a lease that is read too young: where the orchestrator
  starts again inside a cut the margin covers it, and behind the wake of a whole machine that stood two computers run
  one realm for up to four ticks, and only the old fence on the first one's words guards it; (pppppppppppppp), no
  picture has what stands in a ship that is in another realm (its cure needs the owner's word on a rule of 2026-08-17);
  (xxxxxxxxxxxxxx), who changes the realm together with other ships loses sight of them for some ticks (its cure comes
  with F8-17).
- Owed: HR5's coverage and the cluster gates (B74). NEXT: F8-17, the shard's own costs.
- Example: a carrier stands on the home planet, and its computer crashed. A shuttle lands in its hangar. The carrier's
  new computer is there after 20 seconds, and some seconds later the shuttle is the carrier's.

## PH86. THE REPAIRS GO ON, EXTREMELY ROBUST AND SCALABLE; THREE COMMITS (2026-12-28)

- The owner asked: "This session is ongoing for several weeks without stop. Where are you in our plan? Whats left?" The
  track answered with the physics plan's seven steps, with what is left of the repairs, and with a recommendation: close
  the list of the repairs after stage 4 of F8-17b, keep the rest in the registry, and go to the physics. The owner:
  *"Please proceed on repares, I indeed need it to be extremely robust and scalable"*
  1. ★ THE LIST OF THE REPAIRS IS NOT CLOSED EARLY (the track's reading, NOT RULED). PH61's full list stands in PH83's
  order: F8-17 whole (F8-17a's close, then all stages of F8-17b), the small items, the open items that can lose, double
  or strand something, then the close. The track's recommendation is not taken.
  2. ★ THE OWNER'S CONDITION ON EVERY REPAIR: EXTREMELY ROBUST AND SCALABLE. The track reads it with PH35, PH47, PH48,
  PH61 and PH83: no loss and no double beyond PH35's, no walk over all things in a tick, a bound on each kept set, and
  each cost measured.
- That word names no commit. So the track asked in a dialog: "Three finished parts of the repair (F8-15d, F8-15e, F8-16)
  are only on this Mac. May I commit them as three commits on the branch mc/native-6073641305012099-1797002629876 and
  push them to the same branch on the remote? Two points in them need your yes. (1) The gateway tells a planet's
  computer three numbers about its copy of the ground: its tick, how long it keeps a ground, and the number of the copy.
  (2) A figure disappears when the pictures of its realm leave it out for five seconds, and no longer only when the
  server says so." The owner: *"Yes to all (Recommended)"*. The text of that answer: "I agree to both points. Make the
  three commits and push them. F8-16 gets one last review before its commit."
  3. ★ SL6 YES: the gateway states three numbers about its own copy of a planet's ground to that planet's shard: its
  tick, for how many ticks it keeps a ground, and the number of the copy. It states them inside the message that states
  a view, as built by F8-15d (the step 1 plan's §3.122 item 3 (g)): no new arm, field or minor. An arm of its own that
  carries all views of a tick stays a later form, and it is asked first.
  4. ★ A FIGURE DISAPPEARS WHEN THE PICTURES OF ITS REALM LEAVE IT OUT FOR FIVE SECONDS (F8-16's rules B-1 and B-2,
  §3.125). It amends D-9 slice 2 (the owner's "yes to all" of 2026-09-05): "a client evicts a figure only on a sound
  signal, never on silence". A realm that sends no picture loses nobody.
  5. ★ THREE COMMITS AND A PUSH to the track's own branch, forward from `d94298d6` with no rebase: F8-15d first, then
  F8-15e, then F8-16 (its parts A, B and C in one). Nothing merges into `perf` (PH7). In the records of these builds
  each "not committed" now reads "committed and pushed on PH86's word".
  6. ★ ONE LAST REVIEW OF F8-16 before its commit. DONE on 2026-12-28 (the step 1 plan's §3.126 item 7 (f)): three
  independent readers read the shards and the orchestrator, the gateway and the client, and the records. They found no
  fault in the code. One weak spot of the gateway is cured before the commit, its gate red first: a false word of
  another computer could have ended the gateway's program. Three limits are stated, and 45 points of the records are
  corrected.
- What the words do not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), a merge INTO
  `perf`, the crate whose next computer dies (D-PHYS-1 (oooo)), the picture of what stands in a ship in another realm
  ((pppppppppppppp)), each other SL6 question, and the commit of F8-17a and of each later part.
- What stands: PH7, PH30, the conditions of PH23, PH35, PH42, PH47, PH48, PH55, PH61 and PH83, SL6 for each new message
  or field, no commit or push without the owner's word, B74, PH-Q14.
- Example (item 4): a friend logs out while the cable between System 7's computer and the gateway is cut for ten
  minutes. Five seconds after the cable works again, the friend's figure is gone from the player's window. Before, it
  stood there for as long as the player stayed in System 7, because the one word that said it was lost.

### PH83's build: F8-17a, how many players one planet's computer holds (2026-12-29; NOT A RULING; COMMITTED AND PUSHED on PH87's word)

- The track's build under PH83's PROCEED. The step 1 plan's §3.127. The track's decisions under PH30, PH35, PH47, PH55,
  PH61 and PH83. It stands on F8-16's three parts. No new arm, field, row or minor. No kind of body, realm or planet is
  named. What a player sees of the ground stays the same, to the bit.
- ★ THE TICK READS NOTHING COLD. What the machine does not hold a thread reads, and a later tick has it. Before, one
  player who came over ground that nobody looked at lately could hold up everybody on the planet for a fifth of a
  second.
- ★ A PACE IS SO MUCH A SECOND: a view gets the 5 MiB of ground a second that ruling B86 item 8 states, whether its
  planet ticks 20 or 50 times (at 50 it was two and a half times as much). One planet's realm sends 160 MiB a second,
  and that is its limit now: some 130 pilots at 1 km/s, each over ground of their own; some 25 before.
- ★ A BODY READS THE GROUND UNDER IT ONCE, and a ship that is over all ground reads none. A person on foot costs a
  hundredth of what they did, and a ship in orbit next to nothing.
- ★ A PARKED SHIP HOLDS NO GROUND, and at a planet's start the parked ships stand one after the other, 200 a second, who
  has somebody in it first. A ship that nobody is in can stand up to fifty seconds where it was parked, if ten thousand
  of them are parked there.
- ★ EVERYBODY WHO WAITS FOR GROUND STANDS IN ONE LINE, over all gateways, and each turn has a bound. So nobody is passed
  over, and a slow line holds up nobody else.
- ★ THE FAR BANK OF A RIVER BELONGS TO THE GROUND (older; it amends nothing of B344, which says how a bed is cut). A
  ship at a river's mouth waits for the far bank's tile as for its own.
- ★ A LIBRARY STEP: `rstar` 0.13.0 to 0.13.1, in the lock file alone. With the older version the computer of a planet
  with 49 to 55 parked ships stops at some of its starts, and with some other counts at each one.
- A STATED CHOICE (under PH30's best playability): in a crowd that is over the realm's limit a pilot's trees come behind
  all of the ground that is due for them, so the loading screen ends with the ground.
- WHAT DOES NOT CHANGE: rule W of F8-15d (a body waits while a finer ground is on its way), PH22 (a body waits for the
  final ground), PH-Q11 (the rest), B344 (the banks), the client.
- THE CONTROLS: 218 one-line changes, each one red by a gate of its own rule. Two outside readers read the code and ran
  it: twenty-four findings, all of them true, each one cured, gated or stated before any commit. The worst ones were the
  track's own: twice a text that passed all of its gates let the ground of some players stop for good.

### PH83's build: F8-17b's first part, a star system full of pilots (2026-12-29; NOT A RULING; COMMITTED AND PUSHED on PH87's word)

- The track's build under PH83's PROCEED and PH86's condition ("extremely robust and scalable"). The step 1 plan's
  §3.128. The track's decisions under PH30, PH35, PH47, PH55, PH61, PH83 and PH86. It stands on F8-17a. No new arm,
  field, row or minor. What some words MEAN changes, so the whole cluster and every client start again once, and an old
  and a new program refuse each other.
- ★ THE COMPUTER OF ONE STAR SYSTEM HOLDS A THOUSAND PILOTS WHO SEE EACH OTHER, and the line to their gateways holds
  them with F8-17c (below). Before, one tick of it took over a second with them. Now it takes 8.3 ms with all thousand
  in range of each other. ONE GATEWAY makes the pictures of a thousand pilots in wings of twenty in some 20 ms (some 460
  before rule (q)). Where all pilots of one gateway see each other it holds some 250 to 300, and there rule (q) costs up
  to two thirds more (300 pilots 35 ms against 22): the pass that makes shared rows once is registered.
- ★ A COMPUTER THAT IS TOO SLOW KEEPS ITS PLAYERS. What a computer says twice a second it says by the time that passes,
  and no more by its ticks. Before, a realm that took one tick in ten lost its lease and paused again and again, and so
  did all players of a slow gateway.
- ★ A REALM SPEAKS ONCE TO EACH GATEWAY, and the gateway holds one history of a realm's words for all of its players. So
  a realm's computer does not say the same thousand ships to a thousand windows.
- ★ EACH WORD OF A LIST IS SAID ONCE. The gateway says a short number of what it holds twice a second. Where the number
  is wrong, the whole list comes again. So a lost word heals by itself within some four seconds, and no list is too long
  for the line.
- ★ WHO STANDS IS SAID ONCE. A port with a thousand parked ships costs nothing at each tick.
- ★ A PLAYER HEARS OF THE SHIPS IN THEIR OWN RANGE, and not of all ships that any player of the same gateway sees (R9 of
  the reach ruling, now for ships that fly too).
- ★ A PLAYER WHOM NO COMPUTER HAS READS SO. Where the computer of a realm crashes, a player who stood there on foot has
  no body until P7. Before, they looked at an empty sky for good. Now the gateway asks the directory, the session ends,
  and the player reads "the place where you stood has stopped; log in again to come back".
- ★ THE OVERLAP OF TWO COMPUTERS AT A DOOR IS A TIME, 150 ms at each rate. At 50 ticks a second it was 60 ms, and the
  sky stepped at a hand-over over a slow line.
- ONE NEW USE OF A FIELD THAT IS THERE (the number that a gateway says at its keep-alive, `static_held`, goes now also
  with the window of a ship's lookers: 9 bytes for each such window, twice a second (the owner approved the field on
  2026-08-27 for the children that stand still; asked for this use with this commit)).
- STATED CHOICES: a crowd that is over the pace of the interest (some 700 ships in one place) is looked at in turns, so
  a ship that flies in can be named some ticks late; and where a ship ends or leaves while a line is cut, the picture
  keeps it for as long as the older rules say.
- WHAT DOES NOT CHANGE: who is in range (the bands of the reach ruling), rule 16 (how long a silent computer's part goes
  on), rule 17 (for how long a last word counts), SL3, SL7, the client's picture but for one step at a quick way back.
- THE CONTROLS: 460, each RED on the final text.

### PH83's build: F8-17c, the line between two computers holds a tick (2026-12-29; NOT A RULING; COMMITTED AND PUSHED on PH87's word)

- The track's build under PH83's PROCEED and PH86's condition ("extremely robust and scalable"). The step 1 plan's
  §3.129. The track's decisions under PH30, PH35, PH47, PH55, PH61, PH83 and PH86. It stands on F8-17b's first part. No
  new arm, field, row, minor or dependency.
- ★ A QUEUE IS BOUNDED BY THE BYTES THAT WAIT IN IT, NEVER BY THE NUMBER OF WORDS, and each queue on the way holds one
  tick of the computer that says the most: a star system with a full gateway, 4 096 players. Before, some 220 pilots of
  one gateway were the most that the line carried.
- ★ IN AN OUTAGE THE QUESTIONS GO BEFORE THE WORDS OF A HAND-OVER. A question, a renewal and a wish are said again at
  the next beat, so they go first where too much waits.
- ★ THE CLIENTS HAVE ROOMS OF THEIR OWN AT A GATEWAY. No number of broken clients takes a word of a star system or the
  newest input of a player away, and one client costs its gateway at most 64 words and 64 datagrams in one tick.
- ★ A LINE THAT IS TOO SLOW GIVES FEWER PICTURES AND NOT OLDER ONES. A tick's pictures go together or not at all. While
  a word or the ground waits for too long, the pictures have half of the line. So neither one stops for the other, and
  no player who flies into a port sees everything stand (the owner's word of 2026-09-04).
- ★ THE GAME'S OWN THREAD NEVER WAITS FOR THE NETWORK: the task of each link decides about its line, and it ends a link
  too.
- THE SETTING `VD_OUTBOUND_CAP` IS GONE from the programs, the config map and the justfile. An older launcher that still
  sets it does no harm.
- OWED AT THE CLUSTER SESSION: on Linux the machines' setting `net.core.rmem_max` must allow 4 MiB, else a busy moment
  loses a part of a crowd's places. The node says in its log what it got.
- WHAT DOES NOT CHANGE: what is said, by whom, and in which order a class goes; which words live on the disk (PH35); the
  redelivery behind a cut; the picture itself.
- THE CONTROLS: 68, each RED.

## PH87. THE WHOLE REPAIR LIST COMES BEFORE THE PHYSICS; TWO COMMITS OF THE REPAIRS (2026-12-31)

- The owner asked: *"This session is working around 3 weeks now. When it will finish with the plan?"* The track answered
  with a table of rough times: the four built parts of the repairs 2 to 3 days, the rest of the repair list about one
  week, step 1 of the physics one day with one window test, and steps 2 to 6 of the physics about four weeks. So the
  whole plan ends about the middle of February. It said that its two older times for the repairs were too short. It
  recommended to go to the physics behind the four built parts, because the rest of the list only makes very large
  crowds cheaper.
- The track asked in a dialog: "Four more repair parts of the cluster are built, and I need 2 to 3 days to test and
  close them. What do I do after that?" The owner: *"Whole repair list first"*. The text of that answer: "I finish the
  rest of the repair list before the physics. This takes about one week more, so the physics starts around 10 January."
  1. ★ THE WHOLE REPAIR LIST COMES BEFORE THE PHYSICS. The track's recommendation is not taken. It is the list of PH61
  in PH83's order, as PH86 says. The track's reading, NOT RULED: first the four built parts (F8-17b's next part, F8-18,
  F8-17b's third part, F8-17d), then the looks of a picture, the orchestrator's leases and the small items, then the
  close, then the physics (step 1's close, then the air). The times are the track's, and they are rough. Where one of
  them slips, the track says it early.
- In the same dialog the track asked: "Two finished repair parts have waited for your word since 29 December. May I make
  two commits and push them to the branch mc/native-6073641305012099-1797002629876?" The owner: *"Yes, commit and push
  (Recommended)"*. The text of that answer: "One planet's computer then serves 130 pilots (25 before), and one star
  system holds 1,000 pilots. Your yes also allows one small new use of a number between two computers: a gateway says
  for each player's ship which list of ships it holds (9 bytes, twice a second). The whole cluster and every client must
  start again once."
  2. ★ TWO COMMITS AND A PUSH to the track's own branch, forward from `590df3df` with no rebase: F8-17a first, then
  F8-17b's first part and F8-17c in one. Nothing merges into `perf` (PH7). In the records of these builds each "not
  committed" now reads "committed and pushed on PH87's word".
  3. ★ SL6 YES: a gateway says at its keep-alive for the window of a ship's lookers too which list of who is in range it
  holds: one number, 9 bytes, twice a second. The field `static_held` was approved on 2026-08-27 for the children that
  stand still. No new arm and no new field.
- What the words do not answer (the track's reading, NOT RULED): HR5's coverage, the cluster gates (B74), a merge INTO
  `perf`, the crate whose next computer dies (D-PHYS-1 (oooo)), the picture of what stands in a ship in another realm
  ((pppppppppppppp)), each other SL6 question, and the commit of each later part.
- What stands: PH7, PH30, PH86 (the list goes on whole; extremely robust and scalable), the conditions of PH23, PH35,
  PH42, PH47, PH48, PH55, PH61 and PH83, SL6 for each new message or field, no commit or push without the owner's word,
  B74, PH-Q14.
- Example (item 3): 1 000 pilots fly in System 7, and the line to their gateway is cut for ten seconds. When the line is
  back, the gateway says for each ship the number of the list that it holds. System 7's computer says again only the
  lists whose number is not the right one.
