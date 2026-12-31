# The physics plan: the fixes and the remaining work (2026-12-14)

**The owner's request (2026-12-14):** *"Commit and proceed. Then please give me the plan on all the fixes and on
remaining physics work (this is what we started initially here)"*

**What this file is.** The physics track's plan. It is NOT A RULING. It follows PH6's order: the planet realm first.
Each choice below is the track's decision under PH30. Section 6 lists every place that needs the owner's word.

The binding texts stay as they are:
- the rulings: `docs/design/owner_decisions_2026-12-11_physics.md` (PH0–PH44, PH-Q1–PH-Q18);
- the design: `docs/investigation/2026-12-11/physics_design.md` (§13 the gates, §14 the order);
- step 1's plan: `docs/investigation/2026-12-12/physics_step1_plan.md` (§2 the slices, §3 the gates and the runs);
- the registry: `docs/design/DEFERRED.md`, D-PHYS-1 (each registered item by its letter).

---

## 1. Where the physics stands

| PH6 step | State |
|---|---|
| 0. The design and the spike | Closed: the eighteen answers (PH-Q1 to PH-Q18). |
| 1. Every body of the planet realm under one law | Built: S1.1–S1.6, S1.8 (★ ADDED by PH41's record), S1.9 parts 1 and 2, PH33, S1.9 part 3 (★ ADDED by PH43's record). Left: section 2. |
| 2. The air | Not started on this track. ★ ADDED by PH54's record: a part of it came with the merge of the new `perf` (B403: the realm's medium, and the drag of a driven child against the air's velocity), COMMITTED AND PUSHED on PH55's word. |
| 3. The true ground contact and the engine | Not started. |
| 4. Water | Not started. |
| 5. Air forces by attitude, and entry heat | Not started. |
| 6. The inside of a hull | Not started. |

The commits (★ UPDATED by PH41, PH43 and PH47: all of them are on the remote branch, based on the remote `perf`):
- up to `ae1cb2d8` (PH25–PH30), pushed on 2026-12-13;
- `70d877c3` (S1.9 part 1) and `20667c02` (S1.9 part 2 and PH33), pushed by PH41;
- `75e3368f`, committed on PH36's word: step 1's plan §3.35–§3.36 (the source keeps a thing whose kind has no row)
  and F1 (§3.37–§3.39), pushed by PH41;
- `ab4a81ae`, committed on PH38's word: F1b and its correction (§3.40–§3.44), pushed by PH41;
- `67edfaa1`, the commit of PH41: S1.8, loose things, with PH40's p3 correction (§3.45–§3.47), committed and pushed on
  PH41's word;
- `4afae407`, the commit of PH43: S1.9 part 3 (§3.48–§3.53), with the review's corrections, committed and pushed on
  PH43's word;
- PH44's build (§3.54–§3.55, one check of a coast for every crossing): committed on PH45's word, pushed by PH47.
- the commit of PH47 (`7e3a06e7`): (jjj)'s design and red runs (§3.56–§3.57) and slice 1 of its cure (§3.58), committed
  and pushed on PH47's word, with `db8fc1f3` (PH44's build) before it;
- ★ ADDED: `2890088d`, committed locally on PH49's word, pushed by PH50: slice 2's parts 2b and 2c with the review's
  cures (§3.59–§3.64);
- ★ ADDED: the commit of PH50: slice 2's parts 2d (§3.65–§3.70), 2e (§3.71–§3.72), 2f (§3.73–§3.74) and 2g
  (§3.75–§3.76), committed and pushed on PH50's word.
- ★ ADDED: that commit is `94af5bab`. The commit of PH51 holds F4 (§3.77–§3.80), committed and pushed on PH51's word.

What the law gives a player today:
- a walker walks, runs, jumps and slides on the solved ground, and the legs hold a slope;
- the suit's switch (`X`) engages the suit, and the engaged suit holds the walker's level;
- a hull falls by law and rests by law;
- a walker crosses between two realms with no jump past the gap's step (G-SEAM), and a fall through a crossing is
  bit for bit (G-SEAM-FALL).

Example: a player steps off a cliff at the home stand with the switch off and falls. The player presses `X` in the air.
The suit stops the fall within its rating and holds the player at the level where the fall stops (PH28).

---

## 2. What closes step 1

The order below is the track's recommendation. Each slice gets its gates and tolerances in step 1's plan before its
build and its run (PH-Q14).

1. **S1.8, loose things.** Today a held loose thing (debris, a dropped block, a projectile) moves straight with zero
   acceleration and never rests (`readvance_transients`; D-PHYS-1 (n), the S1.9 row's old citation
   `transient.rs:239–240`). The slice puts it under the one law:
   - the realm's pull, the floor contact, rest by law, and the wake;
   - its crossing steps the gap by the realm's own law, as a walker's and a hull's crossing do (S1.9 part 1);
   - the law's step lives in its own module, as the walker's and the hull's steps do: `transient.rs` is inside the
     law's fence, the kinds' fence and the SL1 fence (`tests/tests/crate_isolation.rs`), so it keeps only the crossing
     code.

   Contact between two loose things waits for the engine (step 3). Gates: G-FALL, G-REST, G-SEAM-GAP and G-IDENTICAL
   for a loose thing. PH21 item 5 asked to discuss S1.8 before its build; PH30 later asked the track to build by its
   own recommendations. This section is that explanation, and the track builds S1.8 under PH30 unless the owner stops
   it.
   - Example: a piece of debris that a hull sheds over the home planet falls to the ground. It rests there after 1 s
     under 0.977 mm/s, and no pass visits it after that.

   ★ BUILT AND RUN (PH39; the step 1 plan's §3.45–§3.47; the p3 correction KEPT BY PH40); COMMITTED AND PUSHED on
   PH41's word. Section 5, item 3, holds its state.
2. **S1.9 part 3, the band follows the thing's own motion** (D-PHYS-1 (m)). Today the shard's ghost band reads one
   speed for the whole server (`ghost.rs:193`, from `VD_SPEED`), and the gateway reads the same key for its interest
   bands (`gateway.rs:83`). The suit is the player's own item (PH32), so the band must follow each thing's own figure.
   - The band reads that figure through a row of the table of kinds, so the band's code names no kind and no thing's
     own state (`aoi.rs` is inside the kinds' fence; `ghost.rs` is not, but the same rule serves both).
   - The slice's design chooses the figure: the suit's rating, or the thing's own speed. A faller can pass its suit's
     rating, so the rating alone is not enough.
   - No data crosses for the shard's band: the shard holds the thing's records. If the gateway's band must follow
     too, that is new data to the gateway: an SL6 ask with its measured size, brought to the owner before any build.
   - Example: two players stand at a realm's edge. One flies in at its suit's boost, and the other stands still with
     no suit. The first gets the wide band, and the second gets the narrow band of its legs.

   ★ BUILT AND RUN (PH42; the step 1 plan's §3.48–§3.53; COMMITTED AND PUSHED on PH43's word): the copy's edge is the
   thing's own reach (the law's bound on its travel in the next window, `law::window_travel_m`); the interest pad
   follows each observer's own speed; the riders (t), (x) and PH30's (i) are built. **CORRECTED by §3.48:** the gateway
   reads `VD_SPEED` only at its boot, for the world's bands, and no gateway code reads a band at run time, so no data
   goes to the gateway and there is no SL6 ask. The matrix of real crossings (`tests/tests/crossing_matrix_e2e.rs`):
   9 cells PASS, and M4 (f) FAILED as predicted (the seam that left, D-PHYS-1 (aaa)).
3. **The crossing's process gates** (D-PHYS-1 (p) and (u)): an e2e G-SEAM across two fields, and a hull's hand-over
   G-IDENTICAL through the real flow on two shard kinds. They need a process cluster, so they need the owner's word
   (B74). The track recommends one cluster session for these two gates and for the re-home's gap (section 4, F2).
4. **The owed runs** (each on the owner's word, B74):
   - B142's owed gates (D-SPIN-1: the suites, the pins and HR5 of the star system's physics). The design's §14 runs them
     before step 1's own gates are judged.
   - HR5's coverage of step 1's lines (S1.1 to S1.9 and §3.35).
   - The cluster gates.
5. **One window session at step 1's end** (PH31 skipped the last one). It shows the jump, the switch, the slide, a
   fall through a crossing and, after item 1, the loose things. It also reads the camera's height over a walker
   (section 4, F3) before its cure.
6. **Step 1 closes** with the merge into `perf` on the owner's word (PH7).

**The grip by the ground's kind moves beside step 3** (PH20, agreed at PH21; D-PHYS-1 PH20's (a)). PH20 asks only
that it comes after the first window session. The shard does not hold the ground's kind yet: the wet ground
(`vd_client::wet`) and the gully snow (`vd_client::snow_deposit`) are the client's own code, and the shard's grip is
Byerlee's 0.85 everywhere (`crates/bins/src/ground.rs`, `grip`). So the slice first moves those laws into a crate that
both hosts link, as PH-Q17 part 1 moves the wind's profile. It then fits beside step 3's friction work (PH-Q9). Section
3 holds it as step 3's item 11.

**What stays parked with S1.7** (PH21: "Autopilot should be part of the ship, so we don't touch it for now at all"):
the autopilot, G-HOVER's closed loop, G-STAND, the kinematic tools' eye (`walk_to`, `VD_SPAWN_POSES`) and the render
stands' poses. Step 1 closes without them; they come back with the ship's own systems (P8). This is the track's
reading of PH21; the owner can say otherwise. Until then the terrain track's tools' eye keeps its kinematic form.

---

## 3. Steps 2 to 6 (PH6's order)

For each step: what it builds, what is already ruled, what is still owed before it starts, its gates (the design's
§13) and what the owner sees. Each step gets its own slice plan with its tolerances before its build, as PH11 did for
step 1.

### Step 2 — the air

- **What it builds:** one medium function for the air and the water (PH-Q18), the air column on the sea's datum
  (B25), drag on the speed through the air, and buoyancy in the air (the parent computes the volume from the shape that
  it holds; R-21).
- **Ruled:**
  - PH-Q7: under the sea level the physics' air follows the pressure law (the picture keeps B26).
  - PH-Q8: the physics reads the tropopause from the weather's own function (today `tropopause_skin_m`).
  - PH-Q18: one medium function. C4 (confirmed by PH-Q15): nothing about the medium crosses a realm boundary.
- **Still owed before it starts:**
  1. The wind's profile moves out of the client's render crate into a crate that both hosts link (PH-Q17 part 1):
     its own change, no change of behaviour, a byte gate on the client's pictures and pins, and a merge into `perf`
     on the owner's word.
  2. The body record gains its mass and drag area from a published human source (the design's §7). A hull states its
     mass, cross-section and drag coefficient on change (the movement contract's second lane).
  3. Step 2's slice plan with the gates' tolerances (PH-Q14).
  4. C5's figures, the owner's word: G-TERMINAL 50.0 m/s at the sea; G-ENTRY on the home planet's scale height.
- **Gates:** G-TERMINAL (90 kg, `C_d·A` 0.60 m², 1.186 kg/m³: 50.0 m/s at the sea), G-ENTRY part 1 (the drag law
  alone against Allen and Eggers' closed form: 7 000 m/s, 45°, `H` 6 023 m gives 1 058 m/s² at 4 246 m/s),
  G-IDENTICAL, G-STEP.
- **What the owner sees:** a walker who falls with the switch off reaches about 50 m/s at the sea and no more; in a dry
  basin 7 km under the sea level the walker falls slower, because the air there is 1.8 times as dense; the air brakes
  a hull that enters from orbit; the wind carries a light hull.

### Step 3 — the true ground contact and the engine

- **What it builds:** rapier3d-f64 0.36.1 (its determinism feature OFF) in the shard only, behind a wrapper crate that
  only `vd-bins` links; the ground's collider as tiles cut from the one mesh that the client draws; the near rule and
  an index of the bodies that move; the hand-over between our step and the engine; rest with the engine; the stand's
  change with no drop; tree trunks and rocks; friction; players collide; hulls land, slide and tip (PH4); the upright
  actuator.
- **Ruled:** PH-Q1 (the GO), PH-Q10 (tiles), PH-Q12 (the realm's own frame, f64), PH-Q13 (the upright actuator),
  PH-Q16 (no ghost collider: a body collides only with the things of the realm that contains it), PH4 in principle.
- **Still owed before it starts, in this order:**
  1. THE FIRST ACTION: the measurement inside the workspace (the features that each shared crate gains, the client's
     frame, the pins). A feature that changes a shared crate's arithmetic stops the step.
  2. The ground's field pick and the hollow seal move out of the client crate (PH-Q17 part 1): their own change, a
     byte gate, a merge into `perf` on the owner's word.
  3. The trunks and the rocks. The terrain track built the plants' laws under the generator's fence with every
     decision in integers, and the planet's shard computes each standing tree's facts (its height, stem and crown)
     and the rocks by the same code (B386–B390; `vd_terrain::plants`, on this branch from `perf`). B388 (2026-12-12)
     is later than PH-Q17 (2026-12-11), so for the plants it rules the form. So step 3's trunk and rock colliders read
     the shard's plants records, and G-COLLIDER compares them with the client's drawn trees and rocks. PH-Q17 part 2's
     rewrite then needs no separate work of this track. This is the track's reading; the owner can say otherwise.
  4. D-PHYS-1 (f): the client stands its trees and rocks on a straight four-cell blend (`drawn_between_m`), and the
     shard stands its bodies on the curve between the cells (`between_cells`). SL10's "collision on the same shape"
     needs one function on both hosts or a measured bound. The track measures the difference first, then cures it with
     one function.
  5. PH-Q9: the three contact options measured on the solved ground with a hull's shape, and the cause of the low
     friction read in the engine's source. Then the choice and the tolerance of 0.85 on a mesh go to the owner with
     pictures and numbers.
  6. The tile's size, by measurement on the solved ground.
  7. The upright actuator's rated torque from a published source on human balance (PH-Q13).
  8. A1: a hull's centre of mass and inertia for the built structure only, about 36–72 bytes on a rebuild. Its measured
     size goes to the owner for the final word (PH4, PH-Q15; SL6).
  9. The bounce's sources (no bounce until they are read).
  10. Step 3's slice plan with the gates' tolerances (PH-Q14).
  11. The grip by the ground's kind (PH20, PH21; section 2's last note): the wet ground and the gully snow move out
      of the client into a crate that both hosts link (their own change, a byte gate, a merge into `perf` on the
      owner's word); then a published friction for each kind (rock, soil, mud, snow), each with its named source,
      and the sole's grip as a fact of the body record; the rest rule's wet-season case with it.
      - Example: at the walker's stand in its wet season, the hollow 300 m under its divide is mud (B221's
        example). A walker who runs into it slides farther than on the dry spur beside it.
- **Gates:** G-COULOMB (0.85 holds a body up to 40.36°; 1.05 m/s² along the fall line at 45°), G-BOUNCE, G-HANDOVER,
  G-REBUILD, G-FRONTIER (dives at 250, 3 000 and 7 000 m/s into relief), G-COLLIDER (byte for byte on each target),
  G-SCALE, G-IDENTICAL.
- **What the owner sees:** a walker cannot stand on a 45° rock slope; uphill costs effort (today's registered interim,
  "uphill costs nothing", ends); a hull lands, slides and tips by law; a player runs into a trunk in the conifer forest
  at the home stand and stops, on the server and on every client alike.

### Step 4 — water

- **What it builds:** buoyancy, drag in the water and the river's current, by the one medium function. The parent
  splits a floating body's volume between the air and the water from the shape that it holds.
- **Still owed before it starts:** the sea's density by law; the terrain track's water
  volume on the shard (where the water's surface stands, B99 step 4); the river's current from the river list's facts
  (B338–B346); step 4's slice plan with its tolerances.
- **Gates:** G-ARCHIMEDES (the 200 t hull of the design's §4.6 sits at 0.325 m), G-IDENTICAL.
- **What the owner sees:** a hull floats on the home planet's sea at its draught; a river carries a floating hull
  downstream.

### Step 5 — air forces by attitude, and entry heat

- **What it builds:** the parent sums the air's force and torque over the hull's outer shape; stability; the law of
  entry heat.
- **Still owed before it starts:** step 5's own design (the published lift and stability cases, with their sources);
  the hull's shape: the interim box of its drawn size, or A3 (the true outer shape with a substance for each face, with
  the block system; SL6).
- **Gates:** the published cases; G-ENTRY part 2 (the whole law against the same step at 1/64 tick; with the pull the
  peak is 3.4 % to 6.8 % over the closed form at 45°); G-IDENTICAL.
- **What the owner sees:** a winged hull glides; a hull that enters steeply heats and brakes.

### Step 6 — the inside of a hull (PH3)

- **What it builds:** the crew feels what the hull feels. The parent states one acceleration down to the hull, on
  change past a quantum (`ChildFelt`), the acceleration without the pull. The hull's own turn and its cells act as
  ground.
- **Still owed before it starts:** C3 (the owner's word: on change, never each tick); the quantum; R-20's gate numbers
  (the crossing's bytes a tick and the tick's cost with 1, 100 and 600 hulls); A6's measured size (SL6).
- **Gates:** G-IDENTICAL on a planet and in a hull; R-20's cost gate.
- **What the owner sees:** the crew stands in a parked hull and floats in a hull in orbit.

### Later

Contact in the star system (docking, impacts; a local anchor), the galaxy's field, Areas, the asteroid's realm.

---

## 4. The fixes

Two columns decide the order: whether the defect can happen in today's game, and whether its fix needs the owner's
word. Each fix is built under PH30 with its gates written before its run.

### 4.1 Fixes the track recommends now

**F1. The hull's re-home (D-PHYS-1 (v), D-37). FIRST.**
- ★ BUILT AND RUN (2026-12-14, in PH35's order; the step 1 plan's §3.37–§3.39; NOT A RULING; COMMITTED LOCALLY on PH36's
  word, pushed by PH41). CORRECTED by the reading before the build: the source releases the hull at the demote, so after
  the death no shard holds it (not "a frozen ghost"), and the re-home must adopt the hull from its bytes. The cure has
  four parts, not three: (1) the orchestrator builds the hull's re-home from its `Ship` key; (2) the saga machine ends
  an exterior walk's re-home at the target's ack; (3) the target lands a `Ship` key as its child by the table of
  kinds; (4) the orchestrator starts no crossing toward a dead destination (else the old parent sends the hull out
  again, without end). G-HULL-REHOME PASS: the hull is back at System 7 in 34–36 steps, with 32–34 steps with no live
  holder; each part off fails the gate. It cures the UPWARD case while the destination stays dead past the confirmation
  and the abort budget (RUN). Read in the code, NOT RUN (the labels CORRECTED after the run): a downward crossing whose
  destination dies stays STUCK (not lost) until the dead realm has a live owner again (registered); a destination that
  comes back from its file after the re-home keeps a STALE COPY of the hull (F1b below).
- **Can it happen today?** YES by a reading of the code, NOT RUN (★ RUN RED in the stub rig: the step 1 plan's
  §3.38): one shard death is enough. Production code mints
  only player ids and hull ids, and a hull crosses whenever it leaves its parent's bound. If the destination shard
  dies after the directory's commit, the orchestrator re-homes the hull. Then:
  - the re-home's commit moves the hull's key to the target;
  - no adopt goes out (the orchestrator logs "ReHomeAdopt skipped");
  - only the source holds the hull, as a frozen ghost; no shard owns it, and the saga re-drives the adopt without
    end.
- **The first action:** a red test. In the stub rig the destination dies after a hull's commit; the test records
  the strand as FAILED, with its numbers, before any cure (PH-Q14).
- **The three parts of the cure (read in the code):**
  1. The orchestrator (`crates/node/src/saga_runtime/rehome.rs:41`): `build_rehome` stops on a hull's realm key at an
     unused gate (`let _entity = ctx.subject.transfer_subject_entity()?`). The wire needs no change: the re-home
     command already carries any directory key (`ReHomeCmd.subject`) and the thing's own bytes (`PoseAndState`,
     minor 50). So no SL6 ask and no ledger entry.
  2. The target (`crates/sim/src/stub/saga_arms.rs:511`): `re_home_apply` refuses a key that is not an entity
     (`re_home_no_entity`). It must find the thing by its key through the table of kinds: an occupant by its entity, a
     hull by its realm.
  3. The table (`crates/sim/src/stub/kinds.rs:109`): `restore` refuses a child. A child row restores a hull from its
     exterior bytes. The target is usually the source (the live owner of the pose's realm), and the source holds the
     hull's frozen exterior: it takes the bytes' state, as a holder does for an occupant (PH33 item 3).
- **Gates (written before the run):** the red test above turns green (the hull resumes at the source with its
  exterior bit for bit); G-IDENTICAL on two shard kinds; the crash matrix with a hull's
  row.
- **The smaller road (not recommended):** the orchestrator does not commit a re-home that it cannot adopt. The
  directory then stays true, but the hull stays frozen until the dead realm's shard comes back (no checkpoints before
  P7). So it is no cure.
- Example: a hull flies from the home planet's realm into the star system. The star system's shard dies after the
  directory's commit. The orchestrator re-homes the hull to the planet's shard, which still holds its frozen exterior,
  and the hull flies on from where the flush placed it.

**F1b. A realm that comes back from its file re-plants a hull that the directory names elsewhere (D-PHYS-1 (ii); found
after F1's run, the step 1 plan's §3.39 item 8).**
- **Can it happen today?** YES by a reading of the code, NOT RUN. Two ways in, both older than F1 (CORRECTED before the
  report: the first text called the second way F1's): a source shard confirmed dead between the directory's commit and
  its demote (D-37 cell 1's self-promote sends it nothing more; while it is not confirmed dead, the re-driven demote
  deletes its berth row), and a destination that adopted a hull, died and comes back from its file after the re-home's
  commit (that commit moved the key before F1 too, the step 1 plan's §3.38). When either shard comes back from its file,
  its boot re-plants the hull. The realm then keeps a STALE COPY for ever: a placement that it does not own and one
  lease request a tick. Nothing is lost. With F1 the copy duplicates a live hull; before F1 it was the hull's only
  trace.
- **The cure (the track's proposal):** at a `Ship` head that names another shard at a fence past the berth row's own
  fence, the realm releases the child whole (`release_exterior`), as at a demote. At the berth's own fence the head can
  name the realm's own old node after its own restart, so the realm keeps the child there (a release there would lose
  the hull). An absent head keeps today's rule.
- **Not covered by that cure (inferred from the code, NOT RUN):** a realm that is cut off past the confirmation but
  stays alive keeps the hull and its lease in RAM. Its renewals get no reply and it asks for no head, so it never reads
  the head that names System 7. With F1 System 7 holds the hull too. F1b's design reads whether D-3's self-fence
  releases it, and answers this case before the records call F1b the whole cure.
- **The first action:** a red test in the stub rig: a realm that holds a re-planted hull and its berth row, and a `Ship`
  head that names another shard at a later fence. The test records the stale copy as FAILED with its numbers before the
  cure. A real restart from a file is read in the cluster session (section 5, item 5).
- **Gates (written before the run):** the stale copy is released (no roster row, no berth row, no lease request after
  the head); a realm whose head names its own old node at the berth's fence keeps its hull; G-IDENTICAL on two shard
  kinds.
- Example: the galaxy's shard adopts a hull and dies. The re-home brings the hull back to System 7. Then the galaxy's
  shard comes back from its file and puts the hull on its roster again. With the cure it reads the hull's head, sees
  System 7 at a later fence, and deletes its row.
- ★ BUILT AND RUN (PH37; the step 1 plan's §3.40–§3.44; NOT A RULING; COMMITTED LOCALLY on PH38's word, pushed by PH41).
  The design CORRECTED this item's cure before the build: one test of the fence is not sufficient (§3.40), so the
  release also needs three checks in memory (the lease not held before the reply, the realm's own realm head held, no
  lock) and the floor `GENESIS.next()`, and the realm re-stamps its berth row at its own lease. G-STALE-HULL
  rows 1–15 PASS on two shard kinds; each control fails; G-BERTH-READ 5.5 µs a read at the median (the tolerance 20 µs).
  ★ CORRECTED BY §3.43–§3.44 after a review of the run: the re-stamp committed once a hull, and the production store's
  commit waits for the batch before it. Now the re-stamp runs only at a lease that the realm did not hold before the
  reply, writes nothing where both fences read the same, and stages its write, so one drain commits once.
  Rows 16–18 PASS, each control fails at its row, and G-RESTAMP-WRITE takes 1.33 ms for 100 re-stamps in one drain (the
  tolerance 5 ms; the old form 405 ms). The cut-off case is READ: D-3's self-fence does not release the hull, so F1b is
  not the whole cure (R3; F1c in section 4.2). The residues R1–R4 are D-PHYS-1 (jj)–(mm). A real restart from a file
  stays in the cluster session (section 5, item 5).

**F2. The re-home's gap past the ledger's window (D-PHYS-1 (y)).**
- **Can it happen today?** YES by a reading of the code, NOT MEASURED. A real forward re-home fires only after the
  death's confirmation (60 ticks) and the
  saga's abort budget (24 ticks), so a death after the flush gives a gap of at least 84 ticks. The ledger's window is
  52 ticks (77 under a demand orchestrator). Past the window the thing resumes from the flush's place and speed: a
  walk lands 1.5 m behind and a cruise 16.2 m behind at 55 ticks. That is a seam.
- **The cure:** the window follows the re-home's own budget (the confirmation, the abort budget and one margin), so the
  law steps every re-home's gap. The ledger's memory for that length is measured first.
- **Needs:** a measurement in a process cluster (NOT MEASURED today), on the owner's word (B74), in the same session
  as section 2's item 3.

**F3. The camera's height over a walker (found in the first window session, PH21; no cure is recorded).**
- **Can it happen today?** YES by a reading of the code, to confirm in the window. The shard stands a walker's
  position as its eye, 1.80 m over the floor (the walker rule; PH23 read 1.8000 m). The window's camera adds
  `EYE_HEIGHT_M` (1.6 m, `vd_terrain::artifact`) over that position as if it were the feet
  (`crates/client-harness/src/camera.rs`, `eye_offset`). So the eye stands about 3.4 m over the ground; the first
  session saw the walker "about 3 m over the drawn ground".
- **The cure:** one meaning of the walker's position on both hosts. The camera reads the eye from it and adds
  nothing on foot; `EYE_HEIGHT_M` stays the floor of the ladder's altitude, its other use. The window session of
  section 2's item 5 reads the height first.
- Example: a player stands on the plain at the home stand. Today the view stands about 3.4 m over the grass; after
  the cure it stands at the walker's 1.8 m eye.

**F4. ★ ADDED: the stick of a player that a re-home brought back (D-PHYS-1 (kkkk); D-36; proposed, NOT A RULING).**
- **Can it happen today?** YES, RUN (the step 1 plan's §3.70 item 7). The destination's shard dies during a player's
  hand-over, and the re-home brings the player back to the source. The gateway still sends the stick to the dead shard,
  so no key helps the player: it flies straight on at the speed of its return until it leaves the realm again, and a
  player that comes back at rest stays at rest (read, NOT RUN). The re-home's saga never ends. The fault is older than
  this track.
- **The cure (read in the code, NOT BUILT):** at the re-home's commit the orchestrator sends the gateway the directory's
  head of the player, a message that exists today. The gateway opens the input at the new shard, sends the stick there,
  and waits for that shard's picture. So the saga ends too. No new arm, no new data, no SL6 ask.
- **Gates (to be written before the build):** the pin `d36_the_stick_of_a_rehomed_player_still_goes_to_the_dead_shard`
  turns round (the suit stops the player after the return); no saga stays; a late head of an older hand-over moves no
  stick; the gateway at 100 % coverage (HR5).
- **★ BUILT AND RUN (2026-12-17, PH50; the step 1 plan's §3.77 to §3.80; NOT A RULING; COMMITTED AND PUSHED on
  PH51's word).** One rule for
  each thing that can cross: whoever a commit told where a thing went is told where its re-home took it. The player's
  stick answers after 3 ticks in System 7, as before it left, and its hand-over ends 38 ticks after the death. The red
  runs found four older faults. Three are cured with it: a late order to promote stopped the galaxy's shard with
  everyone in it; a body with no client asked for a crossing; a crossing request was said again after the thing came
  back inside. The fourth, a second lifecycle row of a hull, needs the owner's word (D-PHYS-1 (xxxx)).
  ★ ADDED: the cells of a review found a fifth one, and it is cured too: a shard that starts again under its own number
  showed a still picture for as long as its old process had run (§3.80).
- **When:** after slice 2 (the track's recommendation). It also serves PH35's later topic, a player's durability in the
  shard, but it does not wait for it.
- Example: a player flies from System 7 into the galaxy, and the galaxy's shard dies. System 7 gets the player back.
  With the cure the player lets the stick go, and the suit stops the player in one tick. Today the player flies on at 2
  m/s.

**F5. ★ ADDED: the things at rest cost a tick (D-PHYS-1 (pppp) and (qq); proposed, NOT A RULING).**
- **Can it happen today?** YES, RUN in a test (the step 1 plan's §3.76 item 6): 10 000 things at rest take 2.6 ms of
  each 20 ms tick of their shard, although none of them moves. In the game no producer makes a loose thing yet. The
  fault is older than slice 2.
- **The cure (read in the code, NOT BUILT, its design first):** the containment drops the state of a thing when the
  thing leaves, in place of a pass that looks for it; the fold of the areas of interest reads a thing at rest only when
  its candidates change. No new data.
- **When:** before a producer makes many loose things (a mined rock, the cargo of a wrecked hull). The track recommends
  it after F4.
- Example: 10 000 crates rest on the home planet. Today the planet's shard visits each one twice a tick. With the cure
  it visits none of them until something changes.
- - ★ PART A AND ITEM 4 BUILT AND RUN (2026-12-17, PH51; the step 1 plan's §3.81 and §3.82; NOT A RULING; COMMITTED AND
  PUSHED on PH53's word): the containment's scan reads no thing at rest (10 000 crates: 0.62 ms → 0.08 µs a tick), and
  the realm reads its occupancy from the book too. The fold's part waits for the owner's word on its form (§3.81 item
  5). Form 2, the track's recommendation, RAN as a trial in the work tree only: 10 000 crates beside 100 parked hulls
  133 ms → 23 µs a tick.
- - ★ PH52: FORM 2 BUILT AND RUN ON THE OWNER'S TWO CONDITIONS (2026-12-18; the step 1 plan's §3.83 and §3.84;
  NOT A RULING; COMMITTED AND PUSHED on PH53's word): a thing at rest stops looking after a dwell of 60 s (NOT RULED),
  and only when its row is on the disk of its realm's own store; a boot reads the rows back; a player keeps its realm
  awake. 10 000 dormant crates beside 100 parked hulls take 20.12 µs of a tick (133 ms after Part A). Two defects found
  by reading were cured before any commit.

**F6. ★ ADDED: the open ends of a hand-over in an outage (D-PHYS-1 (rrrr)–(wwww), (yyyy); proposed, NOT A RULING).**
- **Can it happen today?** YES, three of them RUN (the step 1 plan's §3.78 and §3.79). A player that logs out in an
  outage leaves its hand-over open without end, and its body flies on with nobody at its stick. A shard that was only
  cut off simulates a second copy of a player. A player that turns back in the tick after it asked still gets a
  hand-over for 32 ticks. The others are read in the code.
- **The cure (ideas, its design first; each seems to need no new data):** a hand-over whose player has no session ends
  by itself after the commit; the directory's head goes to the former destination too, so that it ends its copy; a newer
  fence of the player ends the older hand-over; the source answers a refused flush at once; the wait for the picture
  asks about this player's session only.
- **When:** before many players, after the merge of the new `perf` (the track's recommendation). It also serves PH35's
  later topic, a player's durability in the shard.
- Example: the galaxy's shard dies while a player flies into it, and the player logs out. With F6 the hand-over ends,
  and System 7 releases the body.
- ★ ADDED (2026-12-18, PH55): F6 starts, its design and gates first (the step 1 plan's §3.86). Under the owner's
  condition its cures act on every thing that crosses, a ship realm that falls into a planet's realm included.
- ★ F6-1 BUILT AND RUN (2026-12-18, PH55; the step 1 plan's §3.86 items 1 to 4; NOT A RULING;
  COMMITTED LOCALLY on PH56's word, pushed by PH57): (uuuu), THE LATE SECOND HOLDER. Each commit that moves a thing away
  from a shard orders that shard to demote; a re-home's commit also orders the first destination; a shard fences a copy
  that never simulated there; a hold only at the source. A player and a hull (a ship realm) run its gates, and each
  control FAILED as predicted. No new field and no new arm; nothing a tick. Its limits: D-PHYS-1 (mmmmm) to (ppppp).
  NEXT: F6-2, (rrrr) the log-out after the commit, its red run first.
- ★ F6-2 BUILT AND RUN (2026-12-18, PH56; the step 1 plan's §3.86 item 5; NOT A RULING;
  COMMITTED AND PUSHED on PH57's word): (rrrr), THE LOG-OUT AFTER THE COMMIT. A hand-over whose session has no head at a
  deadline ends as a log-out ends; the orchestrator revokes the record and sends the head with no record to each shard
  that the hand-over named; a head with no record removes each granted copy and each adopting slot of the thing. Four
  cells on two pairs of realms PASS, and each control FAILED as predicted. No new field and no new arm; nothing a tick.
  Its limits: D-PHYS-1 (qqqqq) to (vvvvv). NEXT: the owner's word on F6-2's commit; then F6-3, (yyyy) the quick turn,
  its red run first.
- ★ PH57's DESIGN (2026-12-18; the step 1 plan's §3.87; NOT A RULING; COMMITTED AND PUSHED on PH58's word): THE CROSSING
  CLOSED ONCE AND FOR ALL. Each open item of the crossing is classed by what it can do to a player (lose, double,
  strand, cost, seam or reach). The order: F6-3; S0, the sweep of random faults over the real crossing path (G-SWEEP),
  run first on the code after F6-3; the cures in reach by class (F7-1 to F7-9, F6-4, F6-5); the close (four runs of new
  seeds pass); the owner's questions Q1 to Q4 together; then the physics. Example: a seed that cuts System 7 off from
  the orchestrator while its hull flies out shows (ll)'s second holder; F7-2 cures it, and that seed stays as a test.
- ★ F6-3 BUILT AND RUN (2026-12-18, PH57; the step 1 plan's §3.86 item 6; NOT A RULING;
  COMMITTED AND PUSHED on PH58's word): (yyyy), THE QUICK TURN. A flush whose crossing is not true any more is answered
  at once; a hull's flush asks its led point; the orchestrator cancels the hand-over only on its source's refusal while
  no flush landed. The kept flush and its retry at each tick are gone. A player's quick turn: a hand-over open for 8
  ticks (32 before), and its stick stops the player 4 ticks after it is let go (28 before). No new field, arm or
  message; nothing a tick. Its limit: D-PHYS-1 (wwwww). NEXT: the owner's word on F6-3's commit; then S0, the sweep's
  tool, and its first run.
- ★ PH58 ("Please commit and push. What;s next?"): F6-3 and §3.87 COMMITTED in one commit and PUSHED, forward from
  `8cca8d20` with no rebase. THE ANSWER (the track's): S0, the sweep of random faults over the real crossing path
  (G-SWEEP), and its first run on the code after F6-3; then the cures in reach by class, each with its red run first
  (class 1 F7-1; class 2 F7-2 to F7-5; class 3 F6-5, F7-6, F7-7, F7-8 and F6-4; class 4 F7-9); the close (four runs of
  new seeds pass); the owner's questions Q1 to Q4 together; then the physics (step 1's close, then step 2, the air, with
  (iiiii) first). PH57's proceed stands, so S0 starts.
- ★ PH58's BUILD, S0 (the step 1 plan's §3.88; NOT A RULING; COMMITTED AND PUSHED on PH59's word): the sweep of random
  faults over the real crossing path, built and run 13 times (600 seeds of two rigs; test and harness code only). Run
  13: 349 red seeds, each with an item. Twelve new items, D-PHYS-1 (xxxxx) to (jjjjjj); four of them lose a thing (N3,
  N5, N6, N8). The finding: an orchestrator outage of about 2.5 s fences every realm and every session at once, and with
  N8 and N11 that is a loss. NEXT (the track's): N9's cure first (the dead-shard rules read the latch), then the classes
  in §3.88 section 9's order.
- ★ PH59 ("Proceed"): S0 COMMITTED and PUSHED (`a5cfb0f0`), the word read as the yes to the report's one question. ★
  PH59's BUILD, F8-1 (the step 1 plan's §3.89; NOT A RULING; COMMITTED AND PUSHED on PH60's word): N9 is cured for every
  thing in every pair of realms. The dead-shard rules of a hand-over read the latch of a death, past D-3's reassign
  horizon, as D-3's reaper does. Run 14: 313 red seeds against 349, none with N9, each with a registered item. No new
  field, arm or message; nothing a tick. ★ PH60 ("Yes, then proceed"): F8-1 COMMITTED and PUSHED; NEXT: F7-1 with N3 and
  N5, its design and gates first (the step 1 plan's §3.90).
- ★ PH60's BUILD, F7-1 (the step 1 plan's §3.90; NOT A RULING; COMMITTED AND PUSHED on PH61's word): a promote is
  acknowledged only by a shard that holds the thing, and a run of "no copy" answers lands the thing from its bytes at
  the owner of the realm of its flushed place (its source when it goes up, its destination when it goes down); an
  acknowledged hand-over that a later one overtook ends at its next deadline. N3, N5's acknowledgement forms and (ff)
  are cured for every thing, and (ssss)'s wait without end too. Run 16: 306 red seeds against 313 in run 14, each with a
  registered item. No new field, arm or message; nothing a tick. ★ PH61 ("Proceed with the fixes. We need to have a
  robust and scalable solution"; F7-1's commit asked and answered "Commit and push"): F7-1 COMMITTED and PUSHED; THE
  FULL LIST of the fixes; NEXT: N6's cure (F8-2), its design and gates first (the step 1 plan's §3.91), then the pause
  (F8-3), its design first.
- ★ PH61's BUILD, F8-2 (the step 1 plan's §3.91; NOT A RULING; COMMITTED AND PUSHED on PH62's word): N6 is cured for
  every thing that crosses. A reaper of a dead shard's keys leaves each key that a live hand-over names, and the
  launcher's word latches a retired party at the first deadline. Run 17: 305 red seeds against 306 in run 16, each with
  a registered item. A cost at each tick was found and cured in the build (the first form read the index for every key);
  the older pass itself is registered ((tttttt), F8-9 proposed). No new field, arm or message. NEXT: the pause (F8-3),
  its design first. ★ PH62 ("Yes, proceed with the fixes"): F8-2 COMMITTED and PUSHED; NEXT: the pause (F8-3), its
  design and gates first (the step 1 plan's §3.92).
- ★ PH62's BUILD, F8-3 (the step 1 plan's §3.92; NOT A RULING; COMMITTED LOCALLY on PH63's word, pushed by PH64): N8,
  N10 and N11 are cured for every thing that crosses. A realm or a session that cannot confirm its lease pauses and
  keeps its things, and the directory's word resumes it or releases it; each paused thing's own head resumes it or
  fences it, and the picture resumes with its copies. Run 18: 205 red seeds against 305 in run 17b, none with N8, N10 or
  N11, each with a registered item. Two faults were found and cured in the build (a late demote released a paused hull;
  every player of a resumed realm vanished for one round trip). No new field, arm or message. NEXT: class 2, F8-4 (N1),
  its design first. ★ PH63 ("Commit and proceed"): F8-3 COMMITTED LOCALLY; NEXT: F8-4 (N1), its design and gates first
  (the step 1 plan's §3.93).
- ★ PH63's BUILD, F8-4 (the step 1 plan's §3.93; NOT A RULING; COMMITTED AND PUSHED on PH64's word): N1 is cured for
  every process that mints: each mint of a life starts at the life's own draw from the operating system (a shard's
  player ids, a gateway's session ids). Run 19: 110 red seeds against 205 in run 18c, none with N1, each with a
  registered item. The new gate G-GATEWAY-RESTART ran an older takeover first (after a gateway's restart a new login
  took the player of another account). No new field, arm or message. NEXT: class 2, F7-2 ((ll)), its design first.
  ★ PH64 ("Commit, push and proceed"): F8-4 COMMITTED and PUSHED with F8-3 (`7dc4ecd0`); NEXT: class 2, F7-2 ((ll)), its
  design and gates first (the step 1 plan's §3.94).
- ★ PH64's BUILD, F7-2 (the step 1 plan's §3.94; NOT A RULING; COMMITTED AND PUSHED on PH65's word): (ll) is cured for
  every thing that a realm holds. F8-3's pause already stops each child whose lease the realm holds (F7-2's own example
  PASSES as a new pin), and F7-2 adds the release: where the realm's head names another holder, each paused copy and
  each paused hull reads its own head, and another holder at a newer fence ends it there. The sweep's run 20 matches run
  19 seed for seed (110 red seeds). No new field, arm or message. NEXT: class 2, F7-3 ((jj), (hhhh), (mm)), its design
  first. ★ PH65 ("Commit, push and proceed"): F7-2 COMMITTED and PUSHED; NEXT: class 2, F7-3 ((jj), (hhhh), (mm)), its
  design and gates first (the step 1 plan's §3.95).
- ★ PH65's BUILD, F7-3 (the step 1 plan's §3.95; NOT A RULING; COMMITTED AND PUSHED on PH66's word): a revoke keeps the
  key's fence. The directory keeps one value, the largest fence that a revoke took, writes it with the revoke and
  restores it at a restart, and the first grant of a key with no record starts past it; a session that waits for its
  mint takes the granted fence. So a key's fence never comes again, and each row and message of an earlier life reads as
  older: (jj) and (hhhh) are cured for every key. The sweep's run 21 matches run 20 seed for seed (110 red seeds). No
  new field, arm or message. NEXT: class 2, F7-4 ((ooooo)), its design first. ★ PH66 ("Commit, push, proceed"): F7-3
  COMMITTED and PUSHED; NEXT: class 2, F7-4 ((ooooo)), its design and gates first (the step 1 plan's §3.96).
- ★ PH66's BUILD, F7-4 (the step 1 plan's §3.96; NOT A RULING; COMMITTED AND PUSHED on PH67's word): a copy knows the
  hand-over that placed it, and a refused renewal gets the head (D-3's net). So an order that comes after its rows left
  opens no hold, and any holder that the directory moved on stops at its next renewal: (ooooo) and (sssss) are cured for
  every key, and (eeee) (an older head lowered a hull's lease) with them. The sweep's run 22 has 110 red seeds, as run
  21; its timing moved with the traffic, and one older loss came to light: (hhhhhhh), a loose thing that leaves a hull's
  realm before that realm hears its new parent (F8-10 proposed). No new field, arm or message. NEXT: class 2, F7-5
  ((ww)), its design first. ★ PH67 ("Commit, push, and proceed"): F7-4 COMMITTED and PUSHED; NEXT: class 2, F7-5 ((ww)),
  its design and gates first (the step 1 plan's §3.97).
- ★ PH67's BUILD, F7-5 (the step 1 plan's §3.97; NOT A RULING; COMMITTED AND PUSHED on PH68's word): one entry for each
  copy at the seam. The book of copies is keyed by the thing and the node that keeps the copy, so a return to a realm
  from another node keeps the entry of the older copy, and each entry ends its own copy: (ww) is cured for every thing
  that leaves a copy, and its class is corrected to 4 (the kept copy was not drawn; it cost its realm's passes at each
  tick). No new field, arm or message. NEXT: class 3, F6-5 ((ssss), (tttt) and (wwww)), the red runs first. ★ PH68
  ("Commit, pish and proceed"; the track reads "pish" as "push"): F7-5 COMMITTED and PUSHED; NEXT: class 3, F6-5, the
  red run of each item first, then its design (the step 1 plan's §3.98).
- ★ PH68's BUILD, F6-5 (the step 1 plan's §3.98; NOT A RULING; COMMITTED AND PUSHED on PH69's word): each open hand-over
  of a session keeps its own progress at the gateway and ends by its own release (the overtaken end is a release), an
  end keeps each picture that another open hand-over names, and the orchestrator sends the thing's head before each
  release, so a restored release first moves the stick to the holder. (ssss) and (wwww) cured, (tttt) cured by F7-1's
  part (c) and F4, D-34's A1 closed. No new field, arm or message kind. NEXT: class 3, F8-5 (N7). ★ PH69 ("Commit, push
  and proceed"): F6-5 COMMITTED and PUSHED; NEXT: class 3, F8-5 (N7, (dddddd)), its pin its red run, then its design
  (the step 1 plan's §3.99).
- ★ PH69's BUILD, F8-5 (the step 1 plan's §3.99; NOT A RULING; COMMITTED AND PUSHED on PH70's word): a lease newly given
  owes the child its lineage (a new life that plants a child again from its file tells the child where it is), only a
  statement that names this realm pays the debt, a misrouted live bit of an owed child reads its head again, and the
  apply states the reach again. (dddddd) cured; about 2.2 messages more for each adoption of a hull (MEASURED). No new
  field, arm or message kind. NEXT: class 3, F8-6 (N12). ★ PH70 ("Commit, push and proceed"): F8-5 COMMITTED and PUSHED;
  NEXT: class 3, F8-6 (N12, (jjjjjj)), its red run first, then its design (the step 1 plan's §3.100).
- ★ PH70's BUILD, F8-6 (the step 1 plan's §3.100; NOT A RULING; COMMITTED AND PUSHED on PH71's word): a stick lives for
  two of the input lane's periods and one tick (3 ticks at 20 Hz, 7 at 50 Hz), and a stale stick reads as released (a
  walker stands or its suit holds it; a hull's push is nought, and the hull coasts). (jjjjjj) cured; about 0.5 ns a
  walker a tick (MEASURED). No new field, arm or message kind. NEXT: class 3, F7-6 ((rrrrr)). ★ PH71 ("Commit, push and
  proceed"): F8-6 COMMITTED and PUSHED; NEXT: class 3, F7-6 ((rrrrr)), its design first (the step 1 plan's §3.101), then
  its red run.
- ★ PH71's BUILD, F7-6 (the step 1 plan's §3.101; NOT A RULING; COMMITTED AND PUSHED on PH72's word): a copy whose input
  stops asks for its session's head, and a head with no record ends it as a log-out ends it; the directory sends a
  lapsed session row's head to a live holder once each reassign horizon, and a gateway releases a row that it does not
  hold. (rrrrr) cured: a player's body leaves about 7 s after its gateway dies or starts again. No new field, arm or
  message kind. NEXT: class 3, F7-7 ((dd), (uuuuu)). ★ PH72 ("Commit, push, and proceed"): F7-6 COMMITTED and PUSHED;
  NEXT: class 3, F7-7 ((dd), (uuuuu)), its design first (the step 1 plan's §3.102), then its red run.
- ★ PH72's BUILD, F7-7 (the step 1 plan's §3.102; NOT A RULING; COMMITTED AND PUSHED on PH73's word): a hand-over that
  waits for the owner of its thing's realm wants that realm alive, so the orchestrator starts a dead realm again where
  nothing else wants it, and the waiting thing re-homes there; a missing record reads as no owner. (dd) and (uuuuu)
  cured: a player whose planet's shard dies after the commit lands on the planet's new shard about 1.4 s after the
  death's latch. No new field, arm or message kind. NEXT: class 3, F7-8 ((kk), with (eeeeeee) and (fffffff)). ★ PH73
  ("Commit, push and proceed."): F7-7 COMMITTED and PUSHED; NEXT: class 3, F7-8 ((kk), (eeeeeee), (fffffff)), its design
  first (the step 1 plan's §3.103), then its red run.
- ★ PH73's BUILD, F7-8 (the step 1 plan's §3.103; NOT A RULING; COMMITTED AND PUSHED on PH74's word): the force-reap of
  a dead holder's realm takes each other key of that holder with it, so a hull parked in a realm whose shard dies comes
  back with the realm's new shard. (kk) and (fffffff) cured; (eeeeeee) not cured (it needs new data or P7's store). No
  new field, arm or message kind. NEXT: class 3, F6-4 ((vvvv), with N5's watermark). ★ PH74 ("Commit, push and
  proceed"): F7-8 COMMITTED and PUSHED; NEXT: class 3, F6-4 ((vvvv), with N5's watermark), its design first (the step 1
  plan's §3.104), then its red run.
- ★ PH74's BUILD, F6-4 (the step 1 plan's §3.104; NOT A RULING; COMMITTED AND PUSHED on PH75's word): the wait for the
  picture asks about its own session: a player's hand-over waits for the player's own picture of the destination, never
  another player's, and the gateway's pass visits only the hand-overs whose own picture was seen. (vvvv) and N5's
  watermark form cured. No new field, arm or message kind. NEXT: class 4, F7-9 ((vvvvv), (qqqq), (mmmmm)). ★ PH75
  ("Commit, push and proceed"): F6-4 COMMITTED and PUSHED; NEXT: class 4, F7-9 ((vvvvv), (qqqq), (mmmmm)), its design
  first (the step 1 plan's §3.105), then its red run.
- ★ PH75's BUILD, F7-9 (the step 1 plan's §3.105; NOT A RULING; COMMITTED AND PUSHED on PH76's word): no pass over all
  at each tick: the copies that wait for the directory ask from one index at a retry interval, and a copy that holds
  nothing of its thing leaves after the rows' life. (vvvvv) and (mmmmm) cured. No new field, arm or message kind. NEXT:
  F7-9b ((qqqq), the book's index by the thing). ★ PH76 ("Commit, push and proceed"): F7-9 COMMITTED and PUSHED; NEXT:
  class 4, F7-9b ((qqqq), the book's index by the thing), its design first (the step 1 plan's §3.106), then its red run.
- ★ PH76's BUILD, F7-9b (the step 1 plan's §3.106; NOT A RULING; COMMITTED AND PUSHED on PH77's word): the book's index
  by the thing: the book of copies keeps an index from each thing to its copies, and each search of a step by the thing
  reads it. (qqqq)'s first part cured; its second part stays with (qq). No new field, arm or message kind. NEXT: class
  4, F8-7 (N2, (yyyyy)), its design first. ★ PH77 ("What is left in fixing and making the cluster robust?" → "Commit,
  push and proceed"): F7-9b COMMITTED and PUSHED; THE ANSWER (the track's, NOT A RULING; the rulings file's PH77 and the
  step 1 plan's §3.88 section 9 item 6): F8-7, F8-8, F8-9 and F8-10, about 14 registered items that the close's rule (b)
  also needs, the close, the owner's questions Q1 to Q4; NEXT: class 4, F8-7 (N2, (yyyyy)), its design first (the step 1
  plan's §3.107), then its red run.
- ★ PH77's BUILD, F8-7 (the step 1 plan's §3.107; NOT A RULING; COMMITTED AND PUSHED on PH78's word): a picture copy
  whose registrar can end it no more asks for its thing's head at the renewal beat, and a newer holder or a lapsed
  registrar makes it a tombstone, which leaves after W; a crossing that lands on a tombstone ends its life. N2 ((yyyyy))
  cured: the sweep's run 34 has no N2 line. No new field, arm or message kind. Registered (uuuuuuu). NEXT: F8-8 (N4,
  (aaaaaa)), its design first. ★ PH78 ("Commit, push and proceed"): F8-7 COMMITTED and PUSHED; NEXT: class 4, F8-8 (N4,
  (aaaaaa): a far picture after a late crossing), its design first (the step 1 plan's §3.108), then its red run.
- ★ PH78's BUILD, F8-8 (the step 1 plan's §3.108; NOT A RULING; COMMITTED AND PUSHED on PH79's word): the landing states
  how far past its crossing line it stands (the band's own distance, a box's largest excess on one axis), and a copy
  whose landing stood farther past the line than its thing's reach goes at its first watch. N4 ((aaaaaa)) cured: the
  sweep's run 35 has no N4 line (3 red seeds, N3). No new field, arm or message kind. NEXT: class 1, F8-10 ((hhhhhhh)),
  its design first. ★ PH79 ("Commit, push and proceed"): F8-8 COMMITTED and PUSHED; NEXT: class 1, F8-10 ((hhhhhhh): a
  loose thing that leaves a hull's realm before that realm hears its new parent is lost), its design first (the step 1
  plan's §3.109), then its red run.
- ★ PH79's BUILD, F8-10 (the step 1 plan's §3.109; NOT A RULING; COMMITTED AND PUSHED on PH80's word): a destination
  that can place no item of a batch refuses it whole, the orchestrator tells the source to keep the thing, and the
  source keeps it with a new stay. (hhhhhhh) cured: the matrix's new cell M16 RED on the scaffold and GREEN after the
  build. No new field, arm or message kind. NEXT: class 2, (zzzzzz) and (nnnnnn). ★ PH80 ("Commit, psuh and proceed"):
  F8-10 COMMITTED and PUSHED; NEXT: class 2, F8-11 ((zzzzzz): the attach of a session compares no account; (nnnnnn): a
  late promote after a re-home), its design first (the step 1 plan's §3.110), then its red runs.
- ★ PH80's BUILD, F8-11 (the step 1 plan's §3.110; NOT A RULING; COMMITTED AND PUSHED on PH81's word): the target of a
  re-home by a run of "no copy" answers adopts only when the first destination is fenced (its own answer to the order to
  demote, or its death past D-3's horizon), and the word of a session names its account (a copy of another account's
  session is an earlier life's, and the word ends it). (zzzzzz) and (nnnnnn) cured: G-ACCOUNT-E2E and the matrix's new
  cell M17 RED on the scaffold and GREEN after the build; M17's first tape, on the test profile, FAILED on the build
  (NOT PREDICTED: there no rule keeps one holder through a cut), so M17 runs on the shipped cloud D-3 set, with M17b for
  a cut past the horizon. No new field, arm or message kind. NEXT: class 3, (qqqqqqq), its design first. ★ PH81 ("Please
  commit, push and proceed"): F8-11 COMMITTED and PUSHED; NEXT: class 3, F8-12 ((qqqqqqq): after an orchestrator's
  restart a dead realm that a hand-over waits for does not start again), its design first (the step 1 plan's §3.111),
  then its red run.
- ★ PH81's BUILD, F8-12 (the step 1 plan's §3.111; NOT A RULING; COMMITTED AND PUSHED on PH82's word): a waited realm
  with no cell takes its lineage from the reconciler's ledger (its own, else its hand-over's other side's and its own
  level), and the reconciler makes the empty cell of the realm and of each realm above it that has none. (qqqqqqq)
  cured: G-RESTART-WAIT and G-RESTART-WAIT-BOTH (an orchestrator that restarts on its store, in `arrival_race_e2e.rs`)
  RED on the scaffold and GREEN after the build. No new field, arm or message kind. NEXT: class 4, F8-9 ((tttttt)), its
  design first. ★ PH82 ("Commit, push and proceed."): F8-12 COMMITTED and PUSHED; NEXT: class 4, F8-9 ((tttttt): the
  launcher's reaper passes over every key at each tick), its design first (the step 1 plan's §3.112), then its red run.
- ★ PH82's BUILD, F8-9 (the step 1 plan's §3.112; NOT A RULING; COMMITTED AND PUSHED on PH83's word): (tttttt)'s first
  part: the directory keeps its keys by holder, the launcher's reaper reads only the keys of a node that retired, the
  shard roster is read only where it can change, and the admin snapshot is built only after a reader asks. At 100 000
  keys and 10 000 realms a tick with no change loses about 34 to 38 ms of its 45 ms of passes. NEXT: F8-9b, the
  reconcile kernel decides only what changed (about 8 ms a tick today), its design first (§3.113). ★ PH83 ("Commit, push
  and proceed with all fixes and optimisations. We need robust and scalable solutions, but at the same time the one that
  doesn't break ground rules and laws."): F8-9 COMMITTED and PUSHED; the whole list goes on, the optimisations with it;
  NEXT: F8-9b, its design first (the step 1 plan's §3.113), then its red run.
- ★ PH83's BUILD, F8-9b (the step 1 plan's §3.113; NOT A RULING; COMMITTED AND PUSHED on PH84's word): (tttttt)'s second
  part, so (tttttt) is cured: the reconcile kernel decides only what changed. Each event names its realms, each row
  waits for the next tick at which a test of time can change it, and each sweep decides 64 more paths with no event (the
  audit). The old kernel stays as the specification, and each debug build compares the two at each sweep. At 10 000
  realms one sweep costs 0.18 ms in the mean (11.9 ms for the old kernel in the same runs). NEXT: the rest of class 4,
  its design first (§3.114).
- ★ PH83's BUILD, F8-13 (the step 1 plan's §3.114; NOT A RULING; COMMITTED AND PUSHED on PH84's word): the shard's last
  costs of class 4. (ccccccc) and (dddddddd): a realm asks for the leases that it does not hold at a cadence, from an
  index and not from a walk of its children. (vvvvvv) and (ffffffff): after a resume the lanes that state the ships wait
  for the paused ships' own heads, and a paused player counts as an observer. (uuuuuuu): one pass over the copies at the
  renewal beat. (iiiiiii): the berth row follows the lease. (vvvvvvv): a lineage is said again at a cadence that grows.
  (hhhhhhhh), found by the build's own gate: a statement that goes out on a change is compared without its tick, so a
  parked ship costs its parent 2 relays a beat and not one at each tick. NEXT: F8-14, the orchestrator's items, its
  design first (§3.115).
- ★ PH83's BUILD, F8-14a (the step 1 plan's §3.115; NOT A RULING; COMMITTED AND PUSHED on PH84's word): the first slice
  of the orchestrator's items. (xxxx), (zzzzzzz) and (vvvvvvvv): the realm manager reads a hull's place in the
  directory, so one realm has one row, a move waits until it can land, and it takes everything under the hull. A realm
  that hears a new ancestry tells the children that it leases. (aaaaaaaaa), found by the review: after a restart of the
  orchestrator each session gateway hears again where each running hull stands. NEXT: F8-14b, the launcher off the tick
  (§3.116), then F8-14c.
- ★ PH83's BUILD, F8-14b and F8-14c (the step 1 plan's §3.116–§3.117; NOT A RULING; COMMITTED AND PUSHED on PH84's word;
  one commit): the last two slices of the orchestrator's items. The launcher works off the tick, a shard is given up
  only on a certain word, a stop is never lost, a realm has one process, a shard may close its store; a realm is taken
  from a cut-off shard only past D-3's horizon, and a hand-over reads the launcher's word. A review found thirteen
  points, each cured (the launcher's records stand on two disks). NEXT: F8-15, the gateway's and the mesh's items.
- ★ PH83's BUILD, F8-15a and F8-15b (the step 1 plan's §3.118–§3.119; NOT A RULING; COMMITTED AND PUSHED on PH84's word;
  one commit): the link between two computers. A cut cable loses and doubles nothing inside a stated bound, a silent
  computer is noticed, the ground's tiles stop no pose and no word, a client that loses its connection says why, a
  running shard is stopped only at D-3's horizon, and an orchestrator that hears nobody judges nobody. A computer that
  ended is forgotten by everybody, and its ports come back. NEXT: F8-15c, the gateway's passes over all sessions and
  windows; its picture chain after them (F8-15e).
- ★ PH83's BUILD, F8-15c (the step 1 plan's §3.120; NOT A RULING; COMMITTED AND PUSHED on PH84's word): the gateway's
  cost follows its players and what they see, and no more its players times its open windows (1 000 players: 9 to 10 ms
  a tick, where a tick of the beat cost 0.3 s before). An older seam at a boarding is cured ((mmmmmmmmmm)). NEXT:
  F8-15d, the ground for a crowd, (nnnnnnnnnn). ★ PH84 (2026-12-23, "Commit and push all at once"): F8-9b, F8-13,
  F8-14a, F8-14b with F8-14c, F8-15a with F8-15b, and F8-15c COMMITTED in one commit and PUSHED; the whole list goes on
  (PH83); NEXT: F8-15d (the step 1 plan's §3.122). ★ PH85 (2026-12-23, "Merge now (Recommended)"): THE SECOND MOVE ONTO
  THE NEW `perf` (`555872a9`), one merge with three conflicts, COMMITTED AND PUSHED on PH85's word (§3.121); F8-15d
  ports onto it first.
- ★ PH83's BUILD, F8-15d (the step 1 plan's §3.122; NOT A RULING; COMMITTED AND PUSHED on PH86's word): a planet's
  ground is served by the places where players stand and no more by each player ((nnnnnnnnnn) CURED: 1 000 players round
  one landing field cost the gateway 0.17 ms a tick, where a tick of the beat cost 1.1 s before). Older defects of the
  ground are cured with it ((aaaaaaaaaaa) to (ggggggggggg), (nnnnnnnnnnn) to (uuuuuuuuuuu)), and RULE W: a body waits
  for its own ground while it is on its way out of the store. One question to the owner (SL6), ★ ANSWERED YES BY PH86:
  the gateway's statement of its own copy, in the message that states a view. NEXT: F8-15e, the picture's chain.
- ★ PH83's BUILD, F8-15e (the step 1 plan's §3.123; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the chain that
  makes a client's picture. One book says for the whole gateway who stands in whom, the newest fence says where a player
  is, a client is told what the gateway holds, a new picture takes the place of the old one when it is whole, and a
  player whose line lost a word is logged out and reads why ((bbbbbbbbb), (gggggggggg), (kkkkkkk), (mmmmmmm),
  (ffffffffff), (rrrrrrrrrr), (ssssssssss), four points of (tttttttttt), (xxxxxxxxxxx) to (zzzzzzzzzzz) and
  (aaaaaaaaaaaa) to (cccccccccccc) and (hhhhhhhhhhhh) CURED; (dddddddddddd) to (ffffffffffff) and (iiiiiiiiiiii)
  registered). F8-15 is whole with it. NEXT: F8-16, the ends of a hand-over.
- ★ PH83's BUILD, F8-16's PART A (the step 1 plan's §3.124; NOT A RULING; COMMITTED AND PUSHED on PH86's word): what a
  player sees of a hand-over, and one time for all computers. The old picture goes on until the new one takes its place,
  a hand-over takes at most one window of time from a thing, a late or silent computer never holds the picture, each
  clock goes on by the time that passed, a pause is a pause beside the body that holds the thing, and the view and the
  body are one ((bbbbbbb), (oooooo), (qqqqqq), (wwwwwww), (aaa), (eee), (qqqqqqqq), (yyyyyyyy), (aaaaaa) a second time,
  and the new (jjjjjjjjjjjj) to (rrrrrrrrrrrr) and (ccccccccccccc) to (hhhhhhhhhhhhh) CURED; (ssssssssssss) to
  (bbbbbbbbbbbbb) and (iiiiiiiiiiiii) to (kkkkkkkkkkkkk) registered, of which part C cured (tttttttttttt) and
  (iiiiiiiiiiiii)). NEXT: part B, the words that must not be lost.
- ★ PH83's BUILD, F8-16's PART B (the step 1 plan's §3.125; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the
  words that must not be lost. No word is kept until somebody acknowledges it; each fact is said by whoever has it until
  it arrived ((hhhhhhhhhh), (ffffffffffff), (aaaaaaaaaa), (ccccccccc), the first half of (nnnnnnn), (lllllllllllll) to
  (nnnnnnnnnnnnn), (ppppppppppppp) to (ttttttttttttt), (xxxxxxxxxxxxx) to (zzzzzzzzzzzzz) and (aaaaaaaaaaaaaa) to
  (eeeeeeeeeeeeee) CURED; (ddddddddd) and (bbbbbbbbbb) closed; (ooooooooooooo), (vvvvvvvvvvvvv) and (wwwwwwwwwwwww)
  registered). NEXT: part C.
- ★ PH83's BUILD, F8-16's PART C (the step 1 plan's §3.126; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the
  small ends of a hand-over ((uuuuuuuuuuuuu), (iiiiiiiiiii), the first half of (ss), (iiiiiiiiiiiii), (mmmmmm),
  (hhhhhhhhhhhhhh) to (llllllllllllll), (nnnnnnnnnnnnnn), (oooooooooooooo), (qqqqqqqqqqqqqq) to (wwwwwwwwwwwwww),
  (yyyyyyyyyyyyyy) and (zzzzzzzzzzzzzz) CURED; (nnnnnnn) and (xxxxxxx) closed; (ffffffffffffff), (gggggggggggggg),
  (mmmmmmmmmmmmmm), (pppppppppppppp) and (xxxxxxxxxxxxxx) registered). NEXT: F8-17, the shard's own costs.
- ★ PH83's BUILD, F8-17a (the step 1 plan's §3.127; NOT A RULING; COMMITTED AND PUSHED on PH87's word): how many players
  one planet's computer holds ((gggggggggggg), (xxxxxxxxxx), (mmmmmmmmmmm), (hhhhhhhhhhh), (yyyyyyyyyy) in its larger
  part, (aaaaaaaaaaaaaaa) to (ddddddddddddddd), (fffffffffffffff) and (ggggggggggggggg) CURED; (eeeeeeeeeeeeeee) and
  (hhhhhhhhhhhhhhh) registered). NEXT: F8-17b, a star system full of pilots.
- ★ PH83's BUILD, F8-17b's FIRST PART (the step 1 plan's §3.128; NOT A RULING; COMMITTED AND PUSHED on PH87's word): a
  star system full of pilots ((qqqqqqqqqq), (uuuuuuuuuuuu), (bbbbbbbbbbbbb), two of the three words of (eeeeeeeeeeee),
  (iiiiiiiiiiiiiii) to (ooooooooooooooo), (qqqqqqqqqqqqqqq) to (sssssssssssssss), (cccccccccccccccc) and
  (dddddddddddddddd) CURED; (ppppppppppppppp) and (ttttttttttttttt) to (wwwwwwwwwwwwwww) registered). NEXT: F8-17c, the
  line, then its next parts.
- ★ PH83's BUILD, F8-17c (the step 1 plan's §3.129; NOT A RULING; COMMITTED AND PUSHED on PH87's word): the line between
  two computers holds a tick ((ooooooooooooo) and (xxxxxxxxxxxxxxx) to (zzzzzzzzzzzzzzz) CURED; (aaaaaaaaaaaaaaaa) and
  (bbbbbbbbbbbbbbbb) registered). NEXT: F8-17b's next parts.
- ★ PH87 (2026-12-31, "Whole repair list first"; "Yes, commit and push (Recommended)"): THE WHOLE REPAIR LIST COMES
  BEFORE THE PHYSICS. The track's rough times, told on that day: the four built parts 2 to 3 days, the rest of the list
  about one week, step 1's close one day with one window test, steps 2 to 6 about four weeks. F8-17a, and F8-17b's first
  part with F8-17c, COMMITTED in two commits and PUSHED. SL6 YES for the number of the list that a gateway holds for a
  ship's lookers (`static_held`). NEXT: F8-17b's next parts, then the rest of the list, then the close, then the
  physics.
- ★ PH86 (2026-12-28, "Please proceed on repares, I indeed need it to be extremely robust and scalable"; then "Yes to
  all (Recommended)"): the list of the repairs goes on whole, and it is not closed after stage 4 of F8-17b (the track's
  reading, NOT RULED); the condition on every repair: extremely robust and scalable. SL6 YES for the gateway's statement
  of its own copy of a ground (F8-15d, as built). A figure disappears when the pictures of its realm leave it out for
  five seconds (F8-16's B-1 and B-2). F8-15d, F8-15e and F8-16 COMMITTED in three commits and PUSHED. NEXT: F8-17
  (F8-17a's close, then F8-17b's stages), then the close.

### 4.2 Fixes beside the steps (each built when its code is open)

| Item | Can it happen today? | When the track builds it |
|---|---|---|
| (s) `carry` gives no number for two opposite ups (the height where the pull and the centrifugal balance, 88 000 km from the home planet's centre) | Not on the home planet: that height lies outside its realm's bound (30 127 km). On a body whose realm reaches that height, yes | with S1.8 (the same step code). ★ BUILT AND RUN with S1.8 (the step 1 plan's §3.47 item 9; the form before gave no number for 73 of 106 opposite ups and no turn for 33); its residue D-PHYS-1 (rr) |
| (e) an arrival over a realm that holds no ground yet loses its gap (carried straight, no pull) | At a realm's boot only | with S1.8. ★ BUILT AND RUN with S1.8 (the step 1 plan's §3.47 item 9): in its catch-up an arrival over ground that answers nothing steps as in open space; its residue D-PHYS-1 (ss), the put-back of 5.35 m at the window's 52 ticks |
| PH22's (a): a body in flight over ground whose fine tiles are not held meets the rows; while the ground comes, it meets no floor | Yes, on a fast low flight | with step 3's frontier rule (G-FRONTIER) |
| (b) a hull's own push is nought over the gap: a hull that held itself drops by g × gap (0.78 m/s in 4 ticks) | Yes, on the ladder's hover | with the hull's own controls (P8); no hull software exists to hold it |
| (t) at the promote's tick a look that comes with the promote turns about the crossed facing's own up | Yes, one frame | with S1.9 part 3. ★ BUILT AND RUN (the step 1 plan's §3.52–§3.53; G-LOOK-PROMOTE): the take-up step turns the forward, and no window draws the facing before that step (read in the code), except D-PHYS-1 (fff) |
| (x) an input before the bytes sets the stick and the look only | Yes, one input | with S1.9 part 3. ★ BUILT AND RUN (§3.52–§3.53; G-INPUT-BEFORE-BYTES) |
| PH30's (i): a press of `X` before the suit's first step is dropped | Yes, at login | with S1.9 part 3. ★ BUILT AND RUN (§3.52–§3.53; G-SWITCH-EARLY) |
| PH30's (j): the one-step take-off (the apex 0.485 m at 0.02 s, 0.572 m at 0.05 s) | Yes | with step 3, or the characters' track |
| PH30's (k): a lost datagram with a switch change turns the switch one step late | Yes | stays (the lossy lane taken under PH30; D-39.1 the SL6 road) |
| (g) the source's ghost is frozen between the demote and the promote; (i) a stick between the adoption and the promote acts from the promote; (j) a walker is stepped once a local tick; (k) an arrival before the realm's first pass is not caught up | Yes, each for a few ticks | read in the cluster session (F2); cured where the session shows a seam |
| (h) the gap's length in the cluster | NOT MEASURED | the cluster session (F2) |
| PH20's (b) the floor's curve is not monotone (about 3 mm over a plain before a sharp fall); (c) at a cube face's edge the stencil reads the next face's cells at this face's places | Yes, small | with step 3's ground (the tiles read the same floor) |
| PH20's (d) the cost of the floor's read is derived, not measured (0.1–0.9 ms a walker step) | — | measured in the window session; the memo of the cells first if it is too high |
| The tangent-plane drift on a curved floor (the 1 µm place grid; S1.6) | Yes, small | measured on a long walk with S1.8's gates. ★ NOT MEASURED by S1.8: its gates read loose things only; see S1.8's (pp) for the grid's one-way drift |
| S1.8's (pp): the record's grids drift one way at a steady speed whose step is not a whole number of cells (6.375 µm in 31 steps; a hull alike) | Yes: 29 mm an hour at 8 m/s and 36 mm an hour at 15 m/s (an exact replay of the rounding); at most 90 mm an hour at any speed (PH40) | ★ the p3 correction KEPT BY PH40; a cure changes PH-Q4's form (the owner's word) |
| PH40's (vv): the record's grids at slow motion: a coast under 25 µm/s on an axis does not move on it, and a pull under 2.5 × 10⁻⁸ m/s² changes no speed | In open space only (over a floor rest by law starts at 0.977 mm/s); no player can see it | a reading in the game first; a cure changes PH-Q4's form (the owner's word) |
| S1.8's (qq): a thing at rest is an observer of the interest fold each tick (0.105 µs a thing at 2 400, no child realm; the n² walk cured; ★ ADDED: 0.14 to 0.16 µs a thing at 10 000) | Yes, in a realm that holds many loose things at rest | ★ F5 (section 4.1), with (pppp); a reading with child realms first; ★ form 2 built by PH52 (the step 1 plan's §3.84) |
| ★ ADDED: 2g's (qqqq): a step of a player's hand-over searches the players of the shard (their book is kept by the session) | Yes: 1.0 to 1.3 µs a step beside 1 000 players | before one shard holds thousands of players; an index by the thing in that book |
| SL9: each body that moves is stepped each tick; the writer's row walk 160.7 µs at 2 400 hulls | Not yet: no realm holds hundreds of movers | with step 3's index of the bodies that move |
| F1c (D-PHYS-1 (ll), R3): a realm cut off past the confirmation but alive keeps the hull that F1 brought back to its old parent (D-3's self-fence does not release it; read in the code). ★ CURED by F8-3's pause and F7-2 (the step 1 plan's §3.94; COMMITTED AND PUSHED on PH65's word) | By a reading of the code, NOT RUN: only under a network partition of a live shard | the track's proposal: a realm that loses its realm head drops its exterior leases, so that F1b's head rule decides; its red test in the rig first; built when the track next opens the realm's lease code, or staged in the cluster session (a partition) |

### 4.3 Fixes that wait for something outside the track

| Item | Why it waits |
|---|---|
| (z) a re-home that its target refuses strands the thing (re-driven without end) | Only a defect or an older build's saga reaches it. It needs a lawful end for a refused adopt (another target, or the source again), designed with D-37. |
| (r) and D-31's floor at PREPARE | Only a cluster of mixed builds reaches it. Each shard states its known kinds when it joins: new data, an SL6 ask. |
| (w) the login still makes a player (B145) | P7's saved player record restores a player at each login. |
| D-31's trait itself (`TransferableKind`) | The stub's table of kinds is its interim form; the trait lands with the transfer's own track. |
| D-TAXON-1: the home system's one body past the ladder's edge reads 4 kg/m³ | A taxonomy defect; the owner's word is owed. |
| PH22's (b): a solve that the run holds, one that ends with nothing, a charter that never comes, or a refused tile leaves a waiting body waiting for the whole run (a login walker there never moves) | A cost accepted by PH24 ("a held solve is ground that comes"). No fix is planned. |
| F1b's R1 (D-PHYS-1 (jj)): after a revoke the key's fence starts again at 1, so a stale row at a higher fence stays a copy (G-STALE-HULL row 6), and two realms with a row race for `GENESIS.next()` | The cure belongs to the directory: a fence that a revoke keeps. Its own item; not planned. ★ CURED by F7-3, the directory's water (the step 1 plan's §3.95; COMMITTED AND PUSHED on PH66's word); the race after a revoke stays: D-PHYS-1 (eeeeeee) |
| F1b's R2 (D-PHYS-1 (kk)): the `Ship` keys of a dead static node stay for ever, so its hulls stay stuck (F1b keeps their rows) | The lease reaper's own item (it skips `Ship` keys). |

### 4.4 Items of other tracks that this track saw

These are not the physics track's code. They are listed so that nothing is lost:
- the loader closes at frame 1, and the planet's start holds one tick of 47–71 s (G-FINAL 5's loading-screen clause
  FAILED; PH22's (d));
- vd-bins: `the_moons_artifact_as_a_source` and `the_control_is_the_games_own_solve` FAIL in terrain code (PH22's (e));
- vd-client: the water sheet's test fails on the calm river wind (B348–B349), and clippy stops in terrain files
  (PH30's (l));
- `frame_conversion_e2e`'s two reds, red before part 1 too (D-PHYS-1 (o));
- clippy in two old vd-bins bench examples and in two old tests (`int_plus_one`, `assertions_on_constants`).
- ★ ADDED (2026-12-18, PH54): vd-bins: three tests of the client's disk cache FAIL on the merged tree, `perf`'s own
  since B399 (D-PHYS-1 (lllll)).
- ★ ADDED (2026-12-18, PH54): `cargo fmt --check` finds 27 files of `perf` that need a change (13 examples of vd-bins,
  and files of the client, its render crate, the terrain and the surface import); `perf`'s own copies need the same
  change.

---

## 5. The recommended order

1. Commit §3.35's fix (on the owner's word; PH35's "proceed" is not a commit word, so it waits). ★ DONE: committed
   locally with F1 on PH36's word ("Commit please"), pushed by PH41.
2. F1, the hull's re-home: the red test first, then its three parts, with its gates. ★ BUILT AND RUN (four parts;
   the step 1 plan's §3.37–§3.39; committed locally on PH36's word).
2b. F1b, the stale copy (found after F1's run): the red test in the stub rig first, then the cure. The track's decision
    under PH30, by section 4's two columns: it can happen today, and it needs no word of the owner and no session, so it
    comes with the fixes that the track recommends now, before S1.8. Its code is the code that F1 opened (the exterior's
    head, the berth rows).
    ★ BUILT AND RUN (PH37; the step 1 plan's §3.40–§3.42; CORRECTED by §3.43–§3.44; committed locally on PH38's word,
    pushed by PH41).
3. S1.8, loose things, with (s) and (e). ★ BUILT AND RUN (PH39's "Proceed"; the step 1 plan's §3.45–§3.47; COMMITTED AND
   PUSHED on PH41's word): every gate passes except one clause: the p3 scenario test FAILED as written (6.375 µm
   against 1 µm: the record's grids), and its known answer on those grids is the track's PROPOSED CORRECTION, ★ KEPT BY
   PH40; the interest fold's n² walk cured.
4. S1.9 part 3, the band follows the thing's own motion, with (t), (x) and PH30's (i). ★ BUILT AND RUN (PH42; the step 1
   plan's §3.48–§3.53; COMMITTED AND PUSHED on PH43's word): every gate passes; the matrix of real crossings 9 PASS and
   1 FAILED as predicted (M4 (f), D-PHYS-1 (aaa)).
   ★ ADDED by PH44: M5's correction as ONE CHECK OF A COAST FOR EVERY CROSSING (PH40's grid bound in its general form).
   BUILT AND RUN (the step 1 plan's §3.54–§3.55; COMMITTED on PH45's word, pushed by PH47): M3a (e), M5 (e) and M10–M14:
   6 of 7 PASS, and M10 FAILED at T6 (one holder at each tick, ADDED after the third run): an older defect,
   D-PHYS-1 (jjj), a loose thing that leaves one realm a second time exists twice. The whole matrix 13 PASS, M10 at T6,
   and M4 (f) as registered.
   ★ NEXT, the track's recommendation (NOT A RULING): (jjj)'s cure, because it breaks HR2 in the game today (a short
   design first: each hand-over needs its own id; the options and their prices, an SL6 ask where one needs new data;
   M10 its red test); then the coast check in a turning frame ((ggg)). ★ STARTED BY PH45 ("Commit and proceed"): the
   design first, the step 1 plan's §3.56. ★ THE DESIGN WRITTEN AND THE RED CELLS RUN (§3.56–§3.57; NOT A RULING;
   COMMITTED AND PUSHED on PH47's word): the defect has three forms, all RUN (two things, M10; a thing that never
   crosses, R1; a lost thing, R2); R1 and R2 FAILED at leg 3 as predicted; the recommended cure (a), the stay's own id;
   THE OWNER'S SL6 WORD OWED on its one new field (the request's `stay`, wire minor 51) before the build. ★ PH46 ("Build
   it please"): the SL6 yes; the cure and the limit on the two ledgers in two slices. ★ SLICE 1 BUILT AND RUN (§3.58;
   NOT A RULING; COMMITTED AND PUSHED on PH47's word): the cure, and the end of a hand-over that moves no thing (E-1 to
   E-3; a red cell of the cure itself); M10, R1, R2 and C-6c PASS. NEXT slice 2: the limit, (lll)'s end and the re-grant
   echo, their design and gates first; one SL6 question owed for (ooo) (the thing's key and the saga's own destination
   on the re-solicit). ★ PH47 ("Please commit and push"): committed and pushed; the SL6 YES for (ooo)'s new arm
   (minor 52) on four conditions (robust, scalable, lawful, generic for everything that can cross); NEXT slice 2's
   design and gates (§3.59).
   ★ PH48 ("Ok, agree with the recommendation"): the limit on the rows (D3) with the adopt's own id (D10); the SL6 YES
   for D10's data (minor 53); the condition durable and scalable. ★ PARTS 2b AND 2c BUILT AND RUN (§3.59–§3.64;
   NOT A RULING; COMMITTED LOCALLY on PH49's word, pushed by PH50): each adopt of a batch has its own id, so a late
   promote never counts a copy that its own hand-over did not adopt.
   ★ PART 2d BUILT AND RUN (PH49; §3.65–§3.70; NOT A RULING; COMMITTED AND PUSHED on PH50's word): all rows of a
   hand-over leave a shard 256 ticks after the last new one, and the thing's own state answers a late copy. Found and
   cured with it: two second holders (a late envelope of a hull, a late re-home), a late request that started a finished
   crossing again, a late flush that took a hull's engine away, and a fault of its own guard (a hull at a lowered lease
   could not leave its parent). G-RETIRED PASSES: every step of ten real hand-overs comes a second time, and nothing
   changes, bit for bit. One limit can still double a thing: a late request and a late batch of one old hand-over of a
   loose thing, close together, after two restarts (D-PHYS-1 (cccc)).
   ★ PART 2e BUILT AND RUN (PH46, PH48; §3.71–§3.72; NOT A RULING; COMMITTED AND PUSHED on PH50's word): a go-token of
   the orchestrator lives exactly as long as its hand-over, in the RAM and in the store. G-COUNT PASSES as a whole for
   the first time: a crate's round trip leaves nothing at a shard or at the orchestrator.
   ★ PART 2f BUILT AND RUN (PH46 to PH48; §3.73–§3.74; NOT A RULING; COMMITTED AND PUSHED on PH50's word): one id, one
   destination, one batch. Two losses cured: a crate whose grant was lost (a hole that 2d opened in the work tree only),
   and, older, a crate that flew toward a dead shard.
   ★ PART 2g BUILT AND RUN, SLICE 2's BUILD COMPLETE (PH46 to PH48; §3.75–§3.76; NOT A RULING; COMMITTED AND PUSHED on
   PH50's word): no step of a loose thing's hand-over walks the things of its shard. The burst PASSES: 100 crates cross
   each way between System 7 and the galaxy in one tick, none is lost or doubled, and nothing is left about 5 seconds
   later. §3.76 item 7 reads the conditions of PH47 and PH48 against the evidence, with each limit. ★ PH50 ("Then
   continue with the plan"): NEXT F4 (section 4.1; its design: the step 1 plan's §3.77), then one move onto the new
   `perf` (section 6), as the track recommends.
   ★ F4 BUILT AND RUN (2026-12-17, PH50; the step 1 plan's §3.77 to §3.80; NOT A RULING; COMMITTED AND PUSHED on
   PH51's word): a player that a
   re-home brought back has its stick, and its hand-over ends. Found with it and cured: a late order to promote that
   stopped a shard, two faults of the crossing request, and a still picture after a shard's restart. NEXT, the track's
   recommendation: one move onto the new `perf`, then F5; F6 (section 4.1) before many players.
   ★ PH51 ("Agree, proceed"): F4 committed and pushed. The move onto the new `perf` waits for its own word, and F5
   starts now, because it needs no word and `perf` changes no file of it (its design first: the step 1 plan's §3.81).
   ★ F5's PART A AND ITEM 4 BUILT AND RUN (2026-12-17, PH51; the step 1 plan's §3.81 and §3.82; NOT A RULING; COMMITTED
   AND PUSHED on PH53's word): a crate at rest costs the containment nothing. The fold's part waits for the owner's word
   on its form, and the track recommends form 2, which a trial ran. NEXT: the owner's word on the form, and the move
   onto the new `perf` on its own word.
   ★ PH52 ("I think Form 2 would be good, but in that case the occupant (crate) should be absolutely stale for quite
   some time, and we should have the guarantee that it will be there when the shard is booted again"; "With players we
   should not kill shard, even if they are stale"): FORM 2 BUILT AND RUN on the owner's two conditions (the step 1
   plan's §3.83 and §3.84; NOT A RULING; COMMITTED AND PUSHED on PH53's word). NEXT: the owner's word on the commit and
   on the dwell's length (60 s); the move onto the new `perf` on its own word.
   ★ PH53 ("Commit and push please", and a question: can the world scale over many machines and keep its persistence?):
   F5 and PH52 committed and pushed. The answer (the track's, NOT A RULING; D-PHYS-1 (eeeee); the rulings' PH53 item 3):
   yes, by a store that every machine can reach, behind the one seam `Store`, with the fence checked at the store; its
   form is P7's. NEXT, the track's recommendation: the move onto the new `perf` (section 6) on its own word, then F6
   (section 4.1).
   ★ PH54 ("Agree, please roceed."): THE MOVE ONTO THE NEW `perf` is ONE MERGE in the work tree (the step 1 plan's
   §3.85; NOT A RULING; COMMITTED AND PUSHED on PH55's word): five conflicts cured, B403's air inside the track's exact
   step, the track's wire numbers 49 to 53 now 50 to 54 with the floor 50. NEXT: the owner's word on the commit and the
   push of the merge; then F6 (section 4.1), as the track recommends.
   ★ PH55 ("Yes, go. Then proceed according to the plan please. Remember, all only based on laws, extremely generic, so
   it can be applied on any planet to any object, including realms (like falling ship realm, landing, etc)"): the merge
   COMMITTED in one commit and PUSHED (forward from `63454aa3`, no rebase). THE OWNER'S CONDITION ON EVERY BUILD: only
   by law, extremely generic, on any planet for any object, a realm included (a ship realm that falls, a landing; the
   rulings' PH55 item 3 holds the track's reading). F6 STARTS (section 4.1), its design and gates first (the step 1
   plan's §3.86). (iiiii) stays step 2's first item.
   ★ PH55's BUILD, F6-1 (the step 1 plan's §3.86 items 1 to 4; NOT A RULING; COMMITTED LOCALLY on PH56's word,
   pushed by PH57): the late second holder ((uuuu)) is cured for a player and a hull by the hand-over's own order to
   demote (section 4.1). NEXT: the owner's word on F6-1's commit; then F6-2.
   ★ PH56 ("COmmit and proceed"): F6-1 COMMITTED LOCALLY in one commit and pushed by PH57 (the word names no push, as
   PH45 and PH49). F6-2 STARTS (section 4.1; the step 1 plan's §3.86 item 5): (rrrr), the log-out after the commit, its
   red run first.
   ★ PH56's BUILD, F6-2 (the step 1 plan's §3.86 item 5; NOT A RULING; COMMITTED AND PUSHED on PH57's word): the log-out
   after the commit ((rrrr)) is cured for every player in every pair of realms (section 4.1). NEXT: the owner's word on
   F6-2's commit; then F6-3.
   ★ PH57 ("Commit, push, proceed with the fixes. Please make it robust once and for all. We need to go to the physics,
   i do understand that it's all are prerequisits"): F6-2 COMMITTED in one commit and PUSHED with F6-1 (`c3a640a6`),
   forward from `c5b5556d` with no rebase. THE FIXES PROCEED, ROBUST ONCE AND FOR ALL: the list of the open ends of a
   hand-over, their order and a closing gate of random faults come first (the step 1 plan's §3.87), then the cures, each
   with its red run first. THEN THE PHYSICS: step 1's close, then step 2 with (iiiii) first.
   ★ PH58's BUILD, S0 (the step 1 plan's §3.88; NOT A RULING; COMMITTED AND PUSHED on PH59's word): the sweep built and
   run 13 times; twelve new items (D-PHYS-1 (xxxxx) to (jjjjjj)) join the list. The cures follow §3.88 section 9's
   order: N9's cure first, then class 1 (with the pause, a design first), class 2, class 3 and class 4; then the close
   and the physics.
   ★ PH59's BUILD, F8-1 (the step 1 plan's §3.89; NOT A RULING; COMMITTED AND PUSHED on PH60's word): N9 cured (the
   rules read the latch, past D-3's reassign horizon); the sweep's run 14 has no N9 line. NEXT: class 1, F7-1 with N3
   and N5.
   ★ PH60's BUILD, F7-1 (the step 1 plan's §3.90; NOT A RULING; COMMITTED AND PUSHED on PH61's word): N3 and N5's
   acknowledgement forms cured (a promote is acknowledged only by a shard that holds the thing, and a run of "no copy"
   answers brings the thing back from its bytes), with the overtaken end of (ssss); the sweep's run 16 has no loss at a
   promote and no N5 form. NEXT: class 1, N6's cure (F8-2), then the pause (F8-3).
   ★ PH61's BUILD, F8-2 (the step 1 plan's §3.91; NOT A RULING; COMMITTED AND PUSHED on PH62's word): N6 cured (a reaper
   leaves a key that a live hand-over owns, and the launcher's word is a death that the hand-over reads); the sweep's
   run 17 has no hull lost to a reaper. NEXT: class 1, the pause (F8-3), its design first. ★ PH62 ("Yes, proceed with
   the fixes"): F8-2 COMMITTED and PUSHED.
   ★ PH62's BUILD, F8-3 (the step 1 plan's §3.92; NOT A RULING; COMMITTED LOCALLY on PH63's word, pushed by PH64): N8,
   N10 and N11 cured (a realm or a session that cannot confirm its lease pauses and keeps its things, and the
   directory's word resumes it or releases it); the sweep's run 18 has no N8, N10 or N11 line. NEXT: class 2, F8-4 (N1).
   ★ PH63 ("Commit and proceed"): F8-3 COMMITTED LOCALLY.
   ★ PH63's BUILD, F8-4 (the step 1 plan's §3.93; NOT A RULING; COMMITTED AND PUSHED on PH64's word): N1 cured (each
   mint of a life starts at the life's own draw); the sweep's run 19 has no N1 line. NEXT: class 2, F7-2 ((ll)). ★ PH64
   ("Commit, push and proceed"): F8-4 COMMITTED and PUSHED.
   ★ PH64's BUILD, F7-2 (the step 1 plan's §3.94; NOT A RULING; COMMITTED AND PUSHED on PH65's word): (ll) cured (F8-3's
   pause stops each child that a realm holds, and at a release each paused thing reads its own head); the sweep's run 20
   is run 19's. NEXT: class 2, F7-3 ((jj), (hhhh), (mm)). ★ PH65 ("Commit, push and proceed"): F7-2 COMMITTED and
   PUSHED.
   ★ PH65's BUILD, F7-3 (the step 1 plan's §3.95; NOT A RULING; COMMITTED AND PUSHED on PH66's word): (jj) and (hhhh)
   cured (a revoke keeps the key's fence: the directory's water); the sweep's run 21 is run 20's. NEXT: class 2, F7-4
   ((ooooo)). ★ PH66 ("Commit, push, proceed"): F7-3 COMMITTED and PUSHED.
   ★ PH66's BUILD, F7-4 (the step 1 plan's §3.96; NOT A RULING; COMMITTED AND PUSHED on PH67's word): (ooooo), (sssss)
   and (eeee) cured (a copy knows the hand-over that placed it; a refused renewal gets the head); the sweep's run 22 has
   110 red seeds, its timing moved by the traffic; new (hhhhhhh) (F8-10 proposed). NEXT: class 2, F7-5 ((ww)). ★ PH67
   ("Commit, push, and proceed"): F7-4 COMMITTED and PUSHED.
   ★ PH67's BUILD, F7-5 (the step 1 plan's §3.97; NOT A RULING; COMMITTED AND PUSHED on PH68's word): (ww) cured (one
   entry for each copy at the seam) and its class corrected to 4. NEXT: class 3, F6-5. ★ PH68 ("Commit, pish and
   proceed"): F7-5 COMMITTED and PUSHED.
   ★ PH68's BUILD, F6-5 (the step 1 plan's §3.98; NOT A RULING; COMMITTED AND PUSHED on PH69's word): (ssss) and (wwww)
   cured (each open hand-over keeps its progress and ends by its own release; the head goes before each release), (tttt)
   cured by F7-1 (c) and F4. NEXT: class 3, F8-5 (N7). ★ PH69 ("Commit, push and proceed"): F6-5 COMMITTED and PUSHED.
   ★ PH69's BUILD, F8-5 (the step 1 plan's §3.99; NOT A RULING; COMMITTED AND PUSHED on PH70's word): (dddddd) cured (a
   lease newly given owes the child its lineage; only a statement that names this realm pays the debt). NEXT: class 3,
   F8-6 (N12). ★ PH70 ("Commit, push and proceed"): F8-5 COMMITTED and PUSHED.
   ★ PH70's BUILD, F8-6 (the step 1 plan's §3.100; NOT A RULING; COMMITTED AND PUSHED on PH71's word): (jjjjjj) cured (a
   stick has an age bound, and a stale stick reads as released). NEXT: class 3, F7-6. ★ PH71 ("Commit, push and
   proceed"): F8-6 COMMITTED and PUSHED.
   ★ PH71's BUILD, F7-6 (the step 1 plan's §3.101; NOT A RULING; COMMITTED AND PUSHED on PH72's word): (rrrrr) cured (a
   silent copy asks for its session's head; the directory asks a live holder about a lapsed row; a gateway releases a
   row that it does not hold). NEXT: class 3, F7-7. ★ PH72 ("Commit, push, and proceed"): F7-6 COMMITTED and PUSHED.
   ★ PH72's BUILD, F7-7 (the step 1 plan's §3.102; NOT A RULING; COMMITTED AND PUSHED on PH73's word): (dd) and (uuuuu)
   cured (a hand-over that waits for the owner of its thing's realm wants that realm alive; a missing record reads as no
   owner). NEXT: class 3, F7-8. ★ PH73 ("Commit, push and proceed."): F7-7 COMMITTED and PUSHED.
   ★ PH73's BUILD, F7-8 (the step 1 plan's §3.103; NOT A RULING; COMMITTED AND PUSHED on PH74's word): (kk) and
   (fffffff) cured (the force-reap of a dead holder's realm takes each other key of that holder with it). NEXT: class 3,
   F6-4. ★ PH74 ("Commit, push and proceed"): F7-8 COMMITTED and PUSHED.
   ★ PH74's BUILD, F6-4 (the step 1 plan's §3.104; NOT A RULING; COMMITTED AND PUSHED on PH75's word): (vvvv) cured (the
   wait for the picture asks about its own session). NEXT: class 4, F7-9. ★ PH75 ("Commit, push and proceed"): F6-4
   COMMITTED and PUSHED.
   ★ PH75's BUILD, F7-9 (the step 1 plan's §3.105; NOT A RULING; COMMITTED AND PUSHED on PH76's word): (vvvvv) and
   (mmmmm) cured (no pass over all at each tick). NEXT: F7-9b. ★ PH76 ("Commit, push and proceed"): F7-9 COMMITTED and
   PUSHED.
   ★ PH76's BUILD, F7-9b (the step 1 plan's §3.106; NOT A RULING; COMMITTED AND PUSHED on PH77's word): (qqqq)'s first
   part cured (the book's index by the thing). NEXT: class 4, F8-7. ★ PH77 ("Commit, push and proceed"): F7-9b COMMITTED
   and PUSHED.
   ★ PH77's BUILD, F8-7 (the step 1 plan's §3.107; NOT A RULING; COMMITTED AND PUSHED on PH78's word): N2 ((yyyyy))
   cured (a picture copy asks for its thing's head, and leaves after a newer holder or a lapsed registrar). NEXT: F8-8.
   ★ PH78 ("Commit, push and proceed"): F8-7 COMMITTED and PUSHED.
   ★ PH78's BUILD, F8-8 (the step 1 plan's §3.108; NOT A RULING; COMMITTED AND PUSHED on PH79's word): N4 ((aaaaaa))
   cured (a copy whose crossing landed farther past its line than its thing's reach goes at its first watch). NEXT:
   F8-10. ★ PH79 ("Commit, push and proceed"): F8-8 COMMITTED and PUSHED.
   ★ PH79's BUILD, F8-10 (the step 1 plan's §3.109; NOT A RULING; COMMITTED AND PUSHED on PH80's word): (hhhhhhh) cured
   (a batch that its destination cannot place keeps its thing at its source). NEXT: (zzzzzz) and (nnnnnn). ★ PH80
   ("Commit, psuh and proceed"): F8-10 COMMITTED and PUSHED.
   ★ PH80's BUILD, F8-11 (the step 1 plan's §3.110; NOT A RULING; COMMITTED AND PUSHED on PH81's word): (zzzzzz) and
   (nnnnnn) cured (the word of a session names its account; a re-home by a run of answers adopts only when the first
   destination is fenced). NEXT: (qqqqqqq). ★ PH81 ("Please commit, push and proceed"): F8-11 COMMITTED and PUSHED.
   ★ PH81's BUILD, F8-12 (the step 1 plan's §3.111; NOT A RULING; COMMITTED AND PUSHED on PH82's word): (qqqqqqq) cured
   (a waited realm with no cell takes its lineage from the reconciler's ledger, and the reconciler makes the cells of
   its chain). NEXT: F8-9 ((tttttt)). ★ PH82 ("Commit, push and proceed."): F8-12 COMMITTED and PUSHED.
   ★ PH82's BUILD, F8-9 (the step 1 plan's §3.112; NOT A RULING; COMMITTED AND PUSHED on PH83's word): (tttttt) cured in
   its first part (the orchestrator reads its keys by their holder). NEXT: F8-9b (the reconcile kernel). ★ PH83
   ("Commit, push and proceed with all fixes and optimisations."): F8-9 COMMITTED and PUSHED.
   ★ PH83's BUILD, F8-9b (the step 1 plan's §3.113; NOT A RULING; COMMITTED AND PUSHED on PH84's word): (tttttt) cured
   in its second part (the reconcile kernel decides only what changed). NEXT: the rest of class 4 (§3.88 section 9 item
   6).
   ★ PH83's BUILD, F8-13 (the step 1 plan's §3.114; NOT A RULING; COMMITTED AND PUSHED on PH84's word): the shard's
   items of class 4 cured ((ccccccc), (dddddddd), (iiiiiii), (uuuuuuu), (vvvvvv), (vvvvvvv), and the new (ffffffff) and
   (hhhhhhhh)). NEXT: F8-14, the orchestrator's (§3.88 section 9 item 6).
   ★ PH83's BUILD, F8-14a (the step 1 plan's §3.115; NOT A RULING; COMMITTED AND PUSHED on PH84's word): one row for one
   realm ((xxxx), (zzzzzzz), (vvvvvvvv), and the new (aaaaaaaaa)). NEXT: F8-14b, the launcher off the orchestrator's
   tick (§3.116).
   ★ PH83's BUILD, F8-14b and F8-14c (the step 1 plan's §3.116–§3.117; NOT A RULING; COMMITTED AND PUSHED on PH84's
   word): the launcher off the orchestrator's tick, and a holder's horizon ((cccccccc), (eeeeeeee), (kkkkkkkk) to
   (mmmmmmmm), (oooooooo), (ttttttt), (tttttttt), (uuuuuuuu), D-RLM-5, the new (eeeeeeeee)). F8-14 IS COMPLETE. NEXT:
   F8-15, the gateway's and the mesh's items.
   ★ PH83's BUILD, F8-15a and F8-15b (the step 1 plan's §3.118–§3.119; NOT A RULING; COMMITTED AND PUSHED on PH84's
   word): the link between two computers, and a computer that ended is forgotten ((pppppppp), (zzzzzzzz), [H1→R-5'], the
   new (ggggggggg) to (yyyyyyyyy), (dddddddddd), (eeeeeeeeee), (iiiiiiiiii) to (llllllllll)). NEXT: F8-15c.
   ★ PH83's BUILD, F8-15c (the step 1 plan's §3.120; NOT A RULING; COMMITTED AND PUSHED on PH84's word): the gateway's
   passes ((mmmmmmmmmm) and (bbbbbbbb); (bbbbbbb) amended; (nnnnnnnnnn) to (ssssssssss) registered). NEXT: F8-15d.
   ★ PH84 ("Commit and push all at once"): the six parts F8-9b to F8-15c COMMITTED and PUSHED.
   ★ PH85 ("Merge now (Recommended)"): the new `perf` merged into the track's branch, COMMITTED and PUSHED.
   ★ PH83's BUILD, F8-15d (the step 1 plan's §3.122; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the ground for
   a crowd ((nnnnnnnnnn), (aaaaaaaaaaa) to (ggggggggggg) and (nnnnnnnnnnn) to (uuuuuuuuuuu) cured; (uuuuuuuuuu) to
   (zzzzzzzzzz), (hhhhhhhhhhh) to (mmmmmmmmmmm), (vvvvvvvvvvv), (wwwwwwwwwww) and (gggggggggggg) registered). NEXT:
   F8-15e.
   ★ PH83's BUILD, F8-15e (the step 1 plan's §3.123; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the picture's
   chain, the last slice of F8-15 (cured: see 4.1). NEXT: F8-16.
   ★ PH83's BUILD, F8-16's PART A (the step 1 plan's §3.124; NOT A RULING; COMMITTED AND PUSHED on PH86's word): a
   hand-over's picture and one time (cured: see 4.1). NEXT: F8-16's part B.
   ★ PH83's BUILD, F8-16's PART B (the step 1 plan's §3.125; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the
   words that must not be lost (cured: see 4.1). NEXT: F8-16's part C.
   ★ PH83's BUILD, F8-16's PART C (the step 1 plan's §3.126; NOT A RULING; COMMITTED AND PUSHED on PH86's word): the
   small ends of a hand-over (cured: see 4.1). NEXT: F8-17.
   ★ PH83's BUILD, F8-17a (the step 1 plan's §3.127; NOT A RULING; COMMITTED AND PUSHED on PH87's word): how many
   players one planet's computer holds (cured: see 4.1). NEXT: F8-17b.
   ★ PH83's BUILD, F8-17b's FIRST PART (the step 1 plan's §3.128; NOT A RULING; COMMITTED AND PUSHED on PH87's word): a
   star system full of pilots (cured: see 4.1). NEXT: its next parts.
   ★ PH83's BUILD, F8-17c (the step 1 plan's §3.129; NOT A RULING; COMMITTED AND PUSHED on PH87's word): the line
   between two computers holds a tick (cured: see 4.1). NEXT: F8-17b's next parts.
   ★ PH87 ("Whole repair list first"; "Yes, commit and push (Recommended)"): F8-17a, and F8-17b's first part with
   F8-17c, COMMITTED in two commits and PUSHED.
   ★ PH86 ("Yes to all (Recommended)"): F8-15d, F8-15e and F8-16 COMMITTED in three commits and PUSHED; the repairs go
   on whole, extremely robust and scalable.
5. One cluster session (on the owner's word): F2's measurement and cure, the e2e G-SEAM, a hull's hand-over G-IDENTICAL,
   (g) to (k) read, and F1b's real restart of a shard from its file.
6. The owed runs (on the owner's word): B142's gates, HR5's coverage, the cluster gates.
7. One window session (F3's reading first, then its cure); step 1 closes; the merge into `perf` (on the owner's
   word).
8. Step 2: the wind's profile moves first (its byte gate and merge); then step 2's slice plan to the owner; then the
   build.
9. Step 3: the measurement inside the workspace first; the field pick's move; (f)'s one function; Q9's measurement;
   the wet ground's and the gully snow's move with the grip by the ground's kind; A1's size to the owner; then the
   build.
10. Steps 4, 5 and 6, each with its own slice plan first.

---

## 6. The owner's word, in one list

- **The one question now:** A0's size and minor 50 (section 7) — ★ ANSWERED BY PH35.
- **Data rows (SL6):** A1 before step 3; A3 with the block system; A6 at step 6; the gateway's band if part 3 needs it
  (★ NOT NEEDED: §3.48, the gateway reads no band at run time); D-31's floor when a cluster runs mixed builds.
- **Wire (SL6):** ★ ANSWERED: the request's `stay` (minor 51, PH46), the re-solicit's new arm (minor 52, PH47, on four
  conditions), and the adopt's own id on four new arms (minor 53, PH48). The bound on the destination's batch row came
  with D10's id (PH48) and needed no more data. An open limit that would need new data, not asked: the late pair of a
  loose thing (D-PHYS-1 (cccc)).
- **Corrections not yet confirmed:** C1 (no stored row of a body; `WHY_NO_POSITION` stands), C2 (the longer amend
  list), C3 (the felt acceleration on change, never each tick), C5 (G-TERMINAL's 50.0 m/s and G-ENTRY's figures).
- **D-TAXON-1.**
- **Commits and pushes:** the commit of each build. ★ DONE up to PH47: §3.35's fix and F1 are in `75e3368f`, F1b and
  its correction in `ab4a81ae`, S1.8 in `67edfaa1`; PH41 pushed them all with `70d877c3` and `20667c02`. S1.9 part 3 is
  in the commit of PH43 (`4afae407`), and PH43 pushed it. PH47 pushed `db8fc1f3` (PH44's build) and the commit of PH47.
  ★ ADDED: PH50 pushed `2890088d` (2b and 2c) with its own commit of parts 2d, 2e, 2f and 2g (`94af5bab`). PH51 pushed
  F4.
  ★ ADDED: PH53 pushed F5 and PH52 in one commit.
  ★ ADDED: PH55 pushed PH54's merge of the new `perf` in one commit.
  ★ ADDED: PH56 committed F6-1 locally in one commit; its push waits for the owner's word.
  ★ ADDED: PH57 pushed F6-1 with its own commit of F6-2.
- **Merges into `perf`** (PH7): step 1's close, each move of PH-Q17 part 1, and the move of the wet ground and the
  gully snow.
- **The move onto the new `perf`.** ★ ADDED (2026-12-17): the remote `perf` is four commits ahead (`c618ddb3`, rulings
  B396 to B402), and both lines use wire number 49 (D-PHYS-1 (llll)). The track recommends one move after slice 2,
  because no part left in slice 2 adds a wire number. The road: a merge of `perf` into the track's branch. The track's
  commits are pushed, so a rebase would need a forced push, which the track never does.
  ★ ADDED (2026-12-18, at PH53's fetch): the remote `perf` is at `e2e78889`, six commits past the merge base `0e30ec77`,
  and its wire stays at minor 49 ((llll) stands). Its ruling B403 builds a part of step 2, the air: a realm's medium
  (the air's density by the barometric law from the told charter, and the climate's wind) in the drag of a driven child
  (`vd_core::law::MediumFn`, `stub::drive::RealmMedium`). The move brings it to this track before step 2 starts.
  ★ ADDED (2026-12-18, PH54): the merge is done in the work tree, COMMITTED AND PUSHED on PH55's word (the step 1 plan's
  §3.85). The track's wire numbers moved by one: the `stay` is minor 52, the re-solicit 53, the adopt's id 54, the
  body's `G·M` 50, a thing's own bytes 51; the floor is 50. The texts above keep the numbers of their day.
- **Runs** (B74): B142's owed gates, HR5's coverage, the cluster gates, the cluster session of section 5's item 5, and
  the window session.
- **Tolerances:** each step's slice plan, before its gates run (PH-Q14).

---

## 7. The one question owed now

★ ANSWERED BY PH35 (2026-12-14, "Yes, let's keep what we have today"): the records by value at their measured
size, minor 50 for the shard links, the floor 49. The durability of a thing at rest is the owner's later topic
(D-PHYS-1 (cc)). The text below is the question as it was asked.

**A0's size and wire minor 50.** A player's records cross as the thing's own bytes: 104 bytes with a suit and 78
without, once at each crossing and once at each re-home (`ReHomeState::PoseAndState`, minor 50 for the shards only; the
floor stays 49). The track built it on its reading of PH32 item 1 and PH33 point 1 as the SL6 yes. PH-Q15 asks for the
owner's final word on the measured size. The track recommends YES: the bytes are what the player IS (the body, the
suit and its switch), and with no bytes a re-homed player who hovers with the switch on would fall.

Example: a player hovers over the home planet's sea with the switch on and flies into a hull's realm. The hull's shard
dies after the directory's commit. The planet's shard receives the player's 104 bytes and lands the player with the
switch on, and the player hovers on.

### 7.1 The owner's three questions on the records (2026-12-14)

The owner asked three things: is the crossing durable, can its messages be lost, and should a pointer cross in place
of the bytes. The answers below come from a reading of the code. No gate ran for them. They are not a ruling.

1. **A crossing keeps the records safe.**
   - The commit waits for the source's flush (`freezing_advance`, `crates/sim/src/saga.rs:1361`). Before the commit,
     a timeout undoes the transfer, and the source keeps the thing whole (`abort_with_thaw`, line 909).
   - The orchestrator always opens its disk store (redb, `crates/bins/src/bin/orchestrator.rs`). It writes the records
     with the transfer's state, in the same barrier as the directory's commit (`SagaSnapshot.flushed_state`,
     `crates/node/src/saga_runtime/store.rs`). After its own crash it reads them back and drives the step again.
   - After the commit, a timeout drives the step again and never aborts (for example `saga.rs:950`, `:1134`,
     `:1328`). A shard ignores a second copy of a step.
   - If the destination dies after the commit, the re-home lands the same bytes on a new shard (PH33).
   - A thing can hang (F1, item (z)), but the orchestrator keeps its bytes.
   - One older gate passes near this, not on the records: a player settles at the destination after an orchestrator
     kill after the commit (`tests/tests/p3_orch_kill.rs`). It did not run on this build, and it does not compare the
     bytes.
2. **Outside a crossing, the records are not safe.** They live only in the memory of the shard that holds the thing.
   If that shard dies, the thing is lost: the standing re-home parks with no pose and no bytes
   (`process_rehome_starts`, `crates/node/src/saga_runtime/rehome.rs`). The same is true when the source dies before
   its flush. The cure is P7's save (`player_ckpt` in the realm's own store, written each second:
   `docs/design/identity_persistence.md` §5.4). A smaller message or a pointer does not cure it.
3. **No record rides a lossy lane.** The transfer's class `Saga` is reliable (`MsgClass::reliability`,
   `crates/sim/src/io/mod.rs:134`): the transport sends a lost packet again and keeps the order. A transfer message
   waits for its acknowledgement in memory (`Durability::Ephemeral`); the disk copy is the orchestrator's. The lossy
   classes carry what the next tick replaces: the picture, the stick, a ghost's pose, the liveness beat
   (`SignalDelta`). In the physics, only the suit's switch key rides a lossy lane, as the parity of the presses (PH30's
   lane). A lost packet delays the switch by one packet, and it never turns the switch the wrong way.
4. **The track does not recommend a pointer for a thing's own small records.**
   - A pointer needs a store that both shards can read. HR1 seals each shard's store, and the design lets one shard
     write a realm's store (`identity_persistence.md` §5.1). No shared store exists for a pointer.
   - The destination needs the bytes before its first step. Through a pointer it reads them one round trip later: the
     thing hangs at the seam, or the law steps a thing with no state (PH33 forbids it). Two things can fail in place of
     one.
   - The design already sends the frozen state by value and saves it after the commit (§4.3). P7's save holds the same
     record (PH2), so the by-value form stays.
   - Big state already crosses as a pointer: a hull is its own realm. Its realm id, its placement and its exterior
     cross, and its blocks stay in its own store.
   - The size is not a risk: 104 bytes against the frame's limit of 1 MiB (`MAX_STREAM_FRAME_BYTES`,
     `crates/wire/src/framing.rs:17`). The design sizes a player with an inventory at 0.5–2 KB (§8). The cost of the
     size is the orchestrator's disk record of each transfer.
   - If a thing ever needs a split, a size bound or a row of the table of kinds decides it, never the kind in the
     crossing code (PH33).
5. **The risk inside minor 50.** A shard of an older build cannot read the records. Today every shard runs one build.
   D-31's floor at PREPARE stays owed for a mixed build.
6. **A gate the track offers.** An orchestrator kill in a player's crossing, and the records bit for bit at the
   destination (the switch on, the hover kept).

Example: a player hovers over the home planet's sea with the switch on and flies into a hull's realm. If the
orchestrator dies at the commit, it reads the 104 bytes back, and the player hovers on. If the planet's shard dies while
the player stands on a beach, the player is lost until P7's save.
