> **A review agent's report on Revision 2 of the physics design (2026-12-11), kept as evidence.**
> Lens: the ground laws and the owner's rulings. The report is the agent's own text. Nobody corrected it; where it is wrong, the design's
> Appendix A says so. The answers to each finding are in `../physics_design.md` (Revision 3, Appendix A).
> Paths are shortened: `<repo>` is the worktree's root, `<scratch>` was the session's temporary folder
> (it does not exist any more), `<cargo registry>` is the local crate cache.

# Laws review — `physics_design.md` revision 2

**Delivery note.** The file `<scratch>/review_laws/report.md` does NOT exist. The harness refused the write with these words: "Subagents should return findings as text, not write report files. Include this content in your final response instead." I did not route round the refusal. This message is the whole report. My working notes are at `<scratch>/review_laws/notes.md`. I changed no file in the worktree. I ran no test, no build and no git command.

Lens: does the design keep the binding laws and the owner's rulings? I did not review the numerics or the fit to the code. Where a point belongs to another reviewer, the text says so.

Root of every path: `<repo>/`

Short names for the citations:

| Short | File |
|---|---|
| DESIGN | `docs/investigation/2026-12-11/physics_design.md` |
| PH | `docs/design/owner_decisions_2026-12-11_physics.md` |
| MOVE | `docs/design/owner_decisions_2026-08-26_movement.md` |
| ANSW | `docs/design/owner_decisions_2026-08-27_movement_answers.md` |
| VOX | `docs/design/owner_decisions_2026-09-07_voxels.md` |
| WALK | `docs/investigation/2026-09-07/00a_walkthrough.md` (V4 accepted its step 11: VOX:136) |
| BEL | `docs/design/owner_decisions_2026-09-22_believability.md` |
| TERR | `docs/design/owner_decisions_2026-09-16_terrain.md` |
| WATER | `docs/design/owner_decisions_2026-09-21_water.md` |
| DEF | `docs/design/DEFERRED.md` |
| CLAUDE | `CLAUDE.md` (the worktree's) |
| WIRE | `crates/wire/src/intershard.rs` |
| SPIKE | `docs/design/spikes/physics-rapier/results_clustering_off.txt` |

Count: 2 BLOCKERS, 13 MAJORS, 17 MINORS.

---

## 1. Findings, most severe first

### B1 — BLOCKER — A store row holds the engine's form of a velocity (§5.3, §11)

- **Where.** DESIGN:346–348: "While a body is in the engine, its store row holds the engine's form of the velocity. One bit of the row says so (IN ENGINE). A restored shard reads the bit and puts the body back with no conversion." DESIGN:655–656: "The source's shard takes the body out of its engine before the crossing reads the record."
- **Ruling.** PH:94: "THE SAVE HOLDS OUR OWN NUMBERS. A store row and a crossing carry our record of a body, never the engine's data." The design's own words agree: DESIGN:113 "The engine's world is DERIVED from it", DESIGN:121 "the record IS the state at each tick's end". PH:94 alone carries this BLOCKER.
- **Why it is the engine's data.** The stored number is `v − Δv/(2n)`. Its meaning comes from the engine's integrator and from its substep count `n` = 4 (DESIGN:331–338). An upgrade of the pin, another `n` in the tuning struct, or another engine behind the seam (DESIGN:384) changes what a saved row means. That is the reason that PH2 gave (PH:79–80: "because rapier changes its save format between versions").
- **A second risk, smaller.** The crossing reads the record only after a physics action (the take-out). This is an order between physics and the crossing. A builder can turn it into a call from the crossing path into physics. SL4 forbids that call (CLAUDE:1694–1698: re-home "CONSUMES placements and may never ask HOW a thing moves").
- **Example.** The planet's shard stops while a hull falls past a ridge inside the engine. The row holds the hull's speed 0.0245 m/s under our form. The next build runs the engine with 8 substeps. The restored shard reads the bit and puts the hull back "with no conversion". The hull's speed is then wrong by 0.012 m/s, and no gate shows the cause.
- **Smallest cure.** The row always holds our form.
  1. At each tick's end the seam writes `engine velocity + Δv/(2n)` for a body in the engine that nothing touches.
  2. For a body that something touches it writes the engine's velocity with no conversion. DESIGN:658 already rules that case so.
  3. A restored shard derives "near" and "touched" again from the record and its colliders, as the destination of a crossing does (DESIGN:656–657), and converts on the way in.
  4. Delete the IN ENGINE bit. The crossing then needs no take-out.
  The price: at a restore a free body in the engine gets the hand-over's own error once. G-HANDOVER already bounds it.
- **Question (e).** The REGISTERED alternative (DESIGN:350–352, "no conversion and no bit") is lawful under PH:94: the row then holds one form. Its price is the path error (0.283 m against 0.87 mm after 10 s, DESIGN:779). The cure above keeps PH2 and the accuracy. The AT REST bit does not break PH2: "Our rule derives it" (DESIGN:461), so it is our datum. Its conditions are in M10.

### B2 — BLOCKER — The coarse ROOF stops a fast body in the air (§6.7)

- **Where.** DESIGN:536–538: "A body that is faster than the tile builds can follow collides with a coarse ROOF: the highest ground of each chunk column. The roof is never under the ground, so a fast body stops early and never late. At that speed nobody can see the metre of air that it clips."
- **The two rulings that carry the BLOCKER.**
  - VOX:43–45 (SL10 clause 5): "The server computes collision on the SAME shape. […] What the player sees is what the player stands on." The roof is a shape that no client draws.
  - VOX:136: "11 Physics | **Accepted.**" The accepted words, WALK:251–253: "The ceiling left the flight path, so a tick's swept segment can be longer than any shard can build. The answer is not a clamp. The shard asks the crate for the surface along the segment analytically, cell by cell, builds no chunk, and builds the one chunk a contact lands in." PH:36–37 lets a design replace an earlier road only "with its price and the ruling that it amends". The design names no amended ruling and no price. §16 and §17 do not hold the roof.
- **Two rulings by analogy. I am unsure whether they bind here.**
  - ANSW:111–112: "No clamp. No refusal. No stop. Not on arrival, not on a transfer, not near a body." This rules the speed ceiling, not a collision shape. The roof is a stop that only a fast body meets.
  - ANSW:206–207 (M-B's reason): "The player pays for a server's start-up cost. That is not acceptable." This rules a realm's start-up time. Here the body pays for the tile build's time.
- **The size is not "the metre of air".** The design's own measurement: "the relief inside one 62 m column is 37 to 131 m" (DESIGN:744–745).
- **Example.** A pilot dives a hull at 3 000 m/s into a canyon on the home planet. The canyon's floor lies 100 m under its rim. The hull hits the roof at the rim's height and stops in clear air. A second pilot flies through the same place at 200 m/s.
- **Same section, second gap.** DESIGN:510–511: "No body steps onto ground whose tile is not built." The design does not say what the body does then. A hold is a stop. The accepted answer is WALK:248–249: "A body is never stepped past the frontier of built chunks. If the frontier falls behind, that is a gate failure, never a silent tunnel."
- **Smallest cure.** Keep the column's highest ground only as the "cannot touch" test of §6.3 (DESIGN:430–432). Resolve a fast body's contact on the true surface: the accepted segment query, or the engine's own sweep on tiles along the segment (K7d passed with the tiles present, DESIGN:540–544). State that a late tile is a counted gate failure. If the roof stays, name V4 step 11 as amended, state the price with the measured relief, register it in §16, and ask the owner in §17.

### M1 — MAJOR — Two statements go down to each hull each tick (A6 in §9, A5 in §12)

- **Where.** DESIGN:615: "The parent states one vector down, each tick while it is not zero". DESIGN:676: A6 "each tick while not zero". DESIGN:675: A5 "each tick in a medium".
- **Two rulings disagree on A6's rate. I am unsure which binds.**
  - PH:140 (the facts put to the owner): "The parent realm tells the hull one acceleration each tick, and nothing else crosses." The ruling's own bullet states no rate: PH:146 "The parent states one acceleration down to the hull."
  - VOX:313: "S4-4 `ChildFelt`'s shape | **Yes:** on change, quantised in the drive's units, reliable like `ChildFacts`". The planted arm says the same, WIRE:623–625: "**ON CHANGE, QUANTISED**: stated when the integrated value moves by more than a quantum the producer states, never per tick". PH:158 keeps that arm.
- **The firm part: the design contradicts itself.** A hull at rest on the ground feels the ground's push. That vector is constant and is not zero. So "each tick while not zero" sends a row to each parked hull each tick. This breaks DESIGN:451 "No tick touches them", G-SCALE (DESIGN:701), WALK:255–256 "The per-tick cost grows with the moving children, never with the parked ones", and SL9 for children at rest (CLAUDE:1731–1732: "never a per-child row on a per-tick lane"). B137 Q3 rules the told row only (BEL:3319: "per tick to a running child only").
- **A5.** MOVE:112–113: "The realm holds its own medium; nothing about the medium crosses in either direction." A5 amends this sentence and does not name it. MOVE:60–63 refused the medium down for the child's own drag. A parked hull on a planet with air is "in a medium", so A5 is also a row for each parked hull each tick.
- **Example.** 600 hulls stand on a spaceport's field on the home planet with crews aboard. The planet's shard sends 600 felt rows and 600 medium rows each tick. Each row repeats the last one.
- **Smallest cure.** A6 and A5 go on change past a stated quantum, retained (the planted arm's shape). Put the rate conflict (PH:140 against VOX:313) to the owner in §17. A5 names MOVE:112–113 as the text that it amends, and it carries a fence: the child never computes a force on itself from the sample.

### M2 — MAJOR — SL9: the spike's cost grows with the count, and §1's claim overstates (§1, §6.3, §13, §15)

- **Where.** DESIGN:27: "No cost grows with a realm's child count. A body at rest costs no tick time." The pass rule that the design stated before the run, DESIGN:759: "the tick cost does not grow with the count of resting bodies". The verdict, DESIGN:781: "PASS".
- **The run shows growth.** SPIKE:123–126, for 1 / 100 / 600 / 2 400 crates at rest:
  - the engine's step: 0.12 / 0.75 / 0.75 / 0.79 µs;
  - "our scan" (the spike's own force pass, which walks each body in the engine, also a body that sleeps): 0.00 / 0.08 / 0.75 / 4.75 µs;
  - the engine's step "with one walker awake": 2.46 / 2.79 / 4.71 / 10.54 µs.
  DESIGN:781 quotes the engine's step and the last walker figure. It leaves out the scan and the growth, under a pass rule that says "does not grow". For the numerics reviewer: DESIGN:781's 0.83 µs is in neither results file (SPIKE:126 and SPIKE:130 read 0.79 and 0.92 µs).
- **The measured case is not the designed case.** The spike's crates sleep inside the engine. The design keeps a body at rest out of the engine (DESIGN:444). No number shows the designed tick.
- **Law.** CLAUDE:1731–1732: "never a fixed-width bitset over children, never a per-tick walk of all of them, never a per-child row on a per-tick lane". CLAUDE:1735–1736: "A cost that grows with the number of children is a defect, and it must be measured on a realm with many, not argued."
- **Example.** 2 400 hulls rest on a spaceport's field. A pass that visits each hull each tick costs 4.75 µs in the spike, and it doubles when the count doubles. The design does not forbid such a pass, and M10's missing wake events lead a builder to one.
- **Unsure: children that move.** DESIGN:435–436: "600 hulls orbit the home planet. […] their cost is one split step each a tick." WALK:255–256 (accepted) allows a cost that "grows with the moving children". The registry holds the same walk as a debt, DEF:13956–13958: "🟥 SL9: the system's placement writer evaluates every mover each tick […] to be measured on a system with many children and cured by interest before any system holds hundreds." I cannot say which text binds. The design must name the debt.
- **Smallest cure.** Correct DESIGN:27: a child at rest costs nothing, and the cost grows with the count of children that move. State that no pass visits a body at rest. Carry the debt of DEF:13956–13958 into §16 with its cure (a lone body with no push advances by a closed form, or at its next event). G-SCALE measures the whole tick of the designed case (our code, the near lookups, the wake events, the told rows) with 600 hulls and with many more, at rest and in orbit.

### M3 — MAJOR — Data crosses that §12 does not list; one ask ignores a standing NO

- **Law.** SL6, CLAUDE:1723–1726: "ASK BEFORE NEW DATA CROSSES A REALM BOUNDARY […] Default NO. Find the local formulation first; there usually is one. State what data, from which realm to which, why the receiver cannot compute it from what it legitimately holds, and what doing without costs."
- **(a) The hull's contact substance.** DESIGN:110 puts a "friction pair" in the record's facts. DESIGN:252: "The coefficient comes from the substances that touch." DESIGN:255: "Restitution (the bounce) per substance pair." For a hull the parent needs the substance of the hull's outer surface. That is a new datum, child → parent. §12 has no row. B144 ruled the rock friction with "no new data crosses" (BEL:3454–3455).
- **(b) A2, the volume.** VOX:231: "R-21 buoyancy volume up | **NO** until oceans". The design does not name R-21. Step 2 holds "buoyancy in air" (DESIGN:723), and A2 comes at step 4 (DESIGN:672). So step 2 needs the volume two steps before its ask. A local formulation exists: the parent holds the hull's bound (DESIGN:597: "the stated bound, which the parent holds today"), so the parent can compute the volume of that box, and later of the true shell (A3).
- **(c) The four answers.** No row of §12 states why the receiver cannot compute the datum, or what the game loses without it. A4 needs this most: the parent holds the outer shape (A3), so the parent can sum the air's force itself.
- **Example.** A steel hull lands on an ice field. The planet's shard needs "steel" to find the pair's friction. No ruled statement carries the substance of the hull's skin.
- **Smallest cure.** Add a row for the contact substance of the outer shape (child → parent, on change), or register one stated default until A3 carries a substance for each face. Name R-21 at A2. Compute the volume in the parent from the shape that it holds, or move "buoyancy in air" to the step where the volume is lawful. Add SL6's four answers to each row.

### M4 — MAJOR — The hull's centre of mass must not follow the crew (§8, A1)

- **Where.** DESIGN:587: "the hull states what it is, on change". DESIGN:594–595. The design does not say what the centre of mass, the inertia and the mass count.
- **Law.** SL2, CLAUDE:1674: "NO OCCUPANT POSE CROSSES A REALM BOUNDARY. Not up, not down, not for culling, warming, or rendering." MOVE:42: "ON CHANGE ONLY — when the hull is rebuilt, never per tick". PH:167 (the facts put to the owner): "Nothing about the rooms or the crew crosses."
- **Why.** A centre of mass that counts the crew moves when the crew walks. The statement then changes each tick, and it tells the parent where the crew's mass sits.
- **Example.** Ten players run from the bow to the stern of a 200 t hull that stands on the home planet. If the hull's shard counts them, the planet's shard sees the hull's centre of mass move aft tick by tick.
- **Smallest cure.** One sentence in §8: A1 counts the hull's built structure only, it never counts an occupant or a loose thing, and it changes only when the hull is rebuilt. Register the approximation (the crew's weight does not load the hull) in §16.

### M5 — MAJOR — The air's datum and the tropopause law are silent choices (§4.3, Q7)

- **The datum.** BEL:706–708 (B25 item 1): "The charter's surface words (its pressure is the air's weight, calibrated on Earth's at its sea level) hold at the SEA LEVEL on a body with a sea — the level the owning realm states in its charter — and at the ladder's datum on a dry body." The design does not cite B25.
  - DESIGN:213 uses `r₀` and never says which radius `r₀` is.
  - DESIGN:155 treats the ladder's radius as "the drawn sea level". B25 measured the sea 3 591 m over the ladder's datum at that time (BEL:696).
  - Q7 (DESIGN:848–849) recommends "the ground's datum" for the charter's gravity. If gravity is one of "the charter's surface words", B25 item 1 already answers Q7 for a body with a sea. I am unsure: B25's bracket names the pressure only.
  - The size (my estimate, not a run): the stated radius of §4.1 stands 29 km over the ladder's datum. If a builder puts the column's zero at the stated radius and carries the lapse rate down, the air at the ground is about 8 times too dense.
  - B26 (BEL:738–739: "under the sea level EVERY term of the air HOLDS its sea-level value") rules the drawn air. The design does not say whether the physical air grows under the sea level. PH0 says law based, so the pressure law. State it.
- **The tropopause.** DESIGN:210–211: "The tropopause: the weather's own law (`vd-weather-shard`). With the 0.1 bar rule the home column's tropopause stands at 16.3 km and 185 K."
  - The weather crate holds two laws: Robinson & Catling's 0.1 bar level (`crates/weather-shard/src/season.rs:153–157`) and the skin law (`season.rs:160–164`).
  - The weather uses the skin law today (`crates/bins/src/weather_source.rs:8–9`: "the tropopause by the skin law, the design's U-W3 — measured beside Robinson & Catling's").
  - The choice is the owner's and is open, DEF:14045: "U-W3 (the tropopause law: the skin law serves, Robinson & Catling measured beside — the owner's word owed)".
  - So the design takes the open candidate in silence. Its air then differs from the weather's air, against its own aim (DESIGN:203–204: "share one column").
- **Example.** A hull enters the home planet's air. The storms' tops stand at the skin law's tropopause. The hull's drag reads a column with another tropopause at 185 K. The two disagree in the upper air.
- **Smallest cure.** State `r₀` = the sea level that the realm states, and the ladder's datum on a dry body (B25 item 1). Cite B25 in Q7. Use the tropopause law that the weather uses today, or add U-W3 to §17.

### M6 — MAJOR — A fine tile that goes live under a body: B81 Q6 is not kept (§6.4, §6.6, §16 risk 2)

- **Ruling.** BEL:2063: "**Q6:** a tile live under a standing body moves the body with the ground over the 0.5 s ramp."
- **Where.** DESIGN:445–446: "When a patch changes, or the supporter moves, the body wakes." DESIGN:817–818: "A body collides with the finest ground that the shard holds." The design does not name B81 Q6.
- **Example.** A hull rests on the 128 m ground of a new place. The 16 m tile lands, and the ground under the hull rises, for example by 3 m. By the design the hull wakes inside the ground, and the engine throws it out. By B81 Q6 the hull rises with the ground over 0.5 s.
- **Smallest cure.** State the rule in §6.4 and §6.6: when the ground's level changes under a body, the realm moves the body with the ground over the ruled ramp, and the collider changes at the tick at which the drawn ground changes. Or ask the owner in §17 to amend B81 Q6.

### M7 — MAJOR — HR4: G-IDENTICAL is missing at steps 2 to 5 (§13, §14)

- **Law.** CLAUDE:1620–1621: "every feature ABOVE the seam passes the identical fixture on ≥2 shard kinds (G-IDENTICAL) or it doesn't land". Precedent, BEL:3192–3193: "WQ6 (the HR4 fixture with the air injected)".
- **Where.** DESIGN:702: "the planet and the star system at step 1; a hull at step 6". Steps 2, 3, 4 and 5 list no G-IDENTICAL (DESIGN:723–726).
- **Example.** The air's drag lands at step 2 and runs only in the planet's shard. A station with cabin air needs the same law later. No fixture proved the law on a second shard kind.
- **Smallest cure.** Add G-IDENTICAL to steps 2 to 5: one fixture with an injected medium (steps 2, 4, 5) and with an injected ground and the engine (step 3), on a second shard kind.

### M8 — MAJOR — Tree trunks: the server cannot place the client's trees today (§6.8)

- **Where.** DESIGN:548–549: "Tree trunks: the forest's placing law is in the generator crate (`vd_terrain::forest::trees_in`). The shard evaluates it for a chunk and adds a capsule for each trunk."
- **The code.** `crates/terrain/src/forest.rs:920–927`: `trees_in` takes `stands_at`, `local_at`, `edge` and `clump` from its caller. Its one caller is the client (`crates/client-render/src/try_trees.rs:1299`). The client builds `local_at` from `vd_client::ecotone::Field::canopy_at` (`crates/client/src/ecotone.rs:1224`; that file uses float `powf`, `ln` and `exp` at :506, :723, :841). It reads the switch `VD_TREE_CLUMP` (`try_trees.rs:1306–1307`). It then drops trees by `in_river` and `dry_at` (`try_trees.rs:1364–1367`).
- **Law.** SL10, CLAUDE:1742–1745: "ONE Rust generator crate is compiled into the server and into every client; a port is FORBIDDEN. […] The server computes collision on that same shape." VOX:40–42 allows no library curve in that crate.
- **Example.** A player sees a fir at a forest's edge and runs into it. The planet's shard evaluates `trees_in` with its own inputs and holds no trunk there. The player passes through the fir and hits clear air 4 m on.
- **Smallest cure.** Give the trees the rocks' line (DESIGN:550–552): the canopy share, the clump switch and the water filters move into the generator crate in a deterministic form first. OWED at step 3.

### M9 — MAJOR — The upright hold is an exemption, and it needs a "down" (§7)

- **Where.** DESIGN:572–573: "The body stays upright by an actuator of the body, not by an exemption from the law. PROPOSED for step 3: the engine holds the capsule's tilt."
- **Rulings.** BEL:3437 (B143): "no kinematic walker, no per-kind motion". VOX:142: "Nothing in the grid, the collider or the character controller may assume one 'down'."
- **Why.** An engine lock on the tilt gives any torque and takes no reaction. That is an exemption. The lock also needs a direction of "down". The second sentence undoes the first. §17 does not list the choice.
- **Example.** A hull's ramp hits a player at the shoulder. By law the player falls over. With the lock the player stays vertical and slides. On the inner wall of a station that spins, the lock's "down" points the wrong way.
- **Smallest cure.** The body record states an upright actuator with a rated torque (a fact, like the legs). "Up" is the reverse of the realm's effective pull at the place, from the injected field and frame terms. If step 3 needs the lock as an interim, register it in §16 with its end, and list it in §17.

### M10 — MAJOR — The rest rule is lawful only with four conditions (§6.4)

- **Where.** DESIGN:440–446, DESIGN:455–463.
- **Laws.** MOVE:88–89: "THE PARENT NEVER CHOOSES A SPEED. It sums what it is handed with its own ambient accelerations […] and integrates." ANSW:111: "No clamp. No refusal. No stop." (by analogy, as in B2). BEL:3433 (B143): "rests on it until its own push lifts it". PH:31–32: "A number that no law gives is a named calibration with its source".
- **The gaps.**
  1. The rule tests speed and time only, and then it writes zero speed. A slow body with a net force is not at rest. The law's own test is Coulomb's: the supports can hold the sum of the applied forces and torques.
  2. The wake list (DESIGN:444–446) lacks the body's own push or turn (B143), a change of the wind or the water at the body, and a change of the told turn rate. Each must be an event. A check for each resting body each tick breaks SL9 (M2).
  3. Only the product of the two numbers has a source. And 1 mm/s × 1 s = 1.0 mm is over the fine cell's 0.98 mm that DESIGN:458–459 names. The time has no source.
  4. The row holds one bit (DESIGN:461). It does not hold the names of the supports. A restore must find the support again and must clear the bit when it finds none. If not, a hull hangs in the air at rest. That is the PARKED defect that this rule removes (DESIGN:448–449).
- **Example.** A pilot fires the engines of a hull that rests on the field. No listed event wakes the hull. It stays on the ground.
- **Smallest cure.** Rest = supported, AND the supports hold the applied load by Coulomb's law, AND the speed stays under the tolerance for the time. Wake events: an own push or turn that is not zero, a contact, a change of a support, a change of a medium force past what the supports hold. Derive the speed limit as the fine cell ÷ the rest time. Take the time from K3's measured settle time. A restore checks the support again.

### M11 — MAJOR — The level term: the label "by a law", Q2's premise, and a rule by kind (§4.2, Q2)

- **Where.** DESIGN:183–185: "PROPOSED cure, by a law. […] Its mass's field has a quadrupole part that cancels the centrifugal's sideways part on its level surface. That part falls with the fourth power of the distance (MacCullagh's formula)." DESIGN:192: "At 400 km: 78 % of the fold stays." DESIGN:837: Q2 "so an orbit is Kepler's". DESIGN:196–197: "A planet states it. A station that spins states none".
- **Rulings.** BEL:1082–1083 (B38 item 3): "it must be the RIGHT law: published, applied as its source states it, with its own calibration body". BEL:3323–3324 (B137 Q5) calls the fold "a stated approximation". PH:54: "The rule names no kind of thing and no kind of realm." VOX:163: "PER-BODY DATA, never per realm kind".
- **Three points.**
  1. Q2 tells the owner that an orbit is Kepler's. The design's own number says that 78 % of the fold acts at 400 km. That is about 1.5 mm/s² at 45°, about 600 times the registered tide. The owner would rule on a wrong premise.
  2. For the numerics reviewer to confirm: the term has a sideways part only and falls with `(R/r)⁴`, so it is not the gradient of a potential. A real oblate body's quadrupole pulls toward the equator, as the centrifugal's sideways part does. If this reading holds, the text does not apply MacCullagh's formula "as its source states it".
  3. "A planet states it. A station […] states none" selects by kind.
- **Example.** A hull orbits the home planet at 400 km over 45° north. The level term pushes it toward the pole with 1.5 mm/s². G-ORBIT's "the energy holds over N turns" (DESIGN:690) can then fail.
- **Smallest cure.** Label the term a REGISTERED approximation that extends B137 Q5's. Or replace it with the exterior harmonic field that makes the sphere level under the told spin: that is a potential, and it has a radial part of up to `Ω²R` at the ground (for the numerics reviewer). Correct Q2: state the residual at 400 km, and state that an orbit precesses. Make the term a fact of the body that the parent's charter states (B140), not a fact of "a planet".

### M12 — MAJOR — G-COULOMB's tolerance changed after the run (§6.2, §13, §15)

- **Where.** The pass that the design stated before the run, DESIGN:755: "the sliding acceleration within 2 % of `g·(sin θ − μ·cos θ)`". The result, DESIGN:777: "the acceleration is 19 to 21 % high at 42°, 6 to 11 % at 45° […] The 2 % pass number fails there." The new gate, DESIGN:694: "on a mesh the effective `μ` is within 2.5 %". DESIGN:411 calls it REGISTERED.
- **Rulings.** BEL:1084 (B38 item 4): "no clamp, no tuning knob, no hand-made adjustment that makes a number match". BEL:3454 (B144): "μ 0.85". Precedent, BEL:1292 (B47): the owner stated the gate's tolerance ("2 points, 10 %").
- **Why.** The gate changed its quantity (acceleration → `μ`) and its number (2 % → 2.5 %) after the failure. Rock on rock then has `μ` 0.85 on a flat collider and 0.832 to 0.844 on a mesh. Q8 hides the trade inside "the settings of §6.2".
- **Example.** A crate lies on a 40.2° rock slope. By Byerlee's law it stays (the law holds to 40.4°). In the game it slides, because friction on the mesh gives way at 40.0° (DESIGN:407).
- **Smallest cure.** The tolerance is lawful only on the owner's word. Make it its own question in §17 with both prices: clustering on gives exact friction and a hull's face that shakes at 0.13 m/s; clustering off gives friction 0.7 to 2.1 % low and a hull that rests. Keep the first pass number in the record as failed.

### M13 — MAJOR — §17 does not hold every open choice (question g)

DESIGN:834 says of §17: "To be completed after the reviews." This finding is the list for that completion. PH:248–249: the unruled items "stay design questions, and each comes back with its numbers". PH:36–37: a new road names "its price and the ruling that it amends".

- PH9 item 4 (A4), item 5 (A5) and item 7 (R-20's gate) are in §12. §17 does not list them.
- Q6 says "with their measured sizes" (DESIGN:845). The sizes are ESTIMATED (DESIGN:592–597), and §12 says "size owed" (DESIGN:671). PH:173–174: "The assistant measures each statement's size and asks for the owner's final word before the build." Q6 also joins A2 to PH4's ask. A2 is not part of PH4 (PH:172), and R-21 stands against it (M3).
- §17 does not list these choices: the IN ENGINE form (B1), the roof (B2), the upright hold (M9), A6's rate (M1), the build lead of §6.3, G-COULOMB's tolerance (M12), the tolerances of G-STEP, G-HANDOVER and G-RESTORE that the design calls "stated", the tropopause law (M5), the hull's contact substance (M3), and the engine's f64 world in the realm's frame (PH:119–120: "Not ruled here. […] Whether the engine's world stands in the realm's own frame.").
- The eleven new crates (DESIGN:774) are not a question. Precedents: BEL:2340–2341 "`libc` […] is APPROVED for the shard program for this"; BEL:1685 "no new dependency"; BEL:2710 "THE NOTICES in `THIRD_PARTY_NOTICES.md`".
- Q3 does not name the text that it amends: WALK:243 "one collider per chunk per realm" (accepted, VOX:136).
- Q4 does not say that a child that is parked high will fall at step 1. Today it hovers (DEF:14008–14009).
- **Example.** The owner answers Q8 "yes". The answer then also accepts rock friction 2 % low, eleven new crates and the rest rule's two numbers, and the owner did not see them as questions.
- **Smallest cure.** Add each item to §17 as its own line with its number and the text that it amends.

### MINORS

- **m1 — Labels that overstate.** See the table in section 3. Cure: correct each label as the table says.
- **m2 — "A statement" carries the record (DESIGN:113).** The record holds place and velocity. MOVE:83: "VELOCITY NEVER CROSSES UPWARD." Cure: write that the told row carries the pose down and a child's statement carries facts up.
- **m3 — "Each realm states its facts" (DESIGN:72, DESIGN:196).** BEL:3378–3380 (B140): "the planet holds a TOLD charter and no longer states its own physical facts". Cure: write that the realm injects its facts, and that the charter's part is the parent's statement.
- **m4 — PH3's fallback is absent from §9.** PH:155–157: "if the crossing costs too much, the hull derives the felt acceleration from the forces that it states, and it accepts the error near a planet." Cure: restate the fallback in §9.
- **m5 — The planted arm's doc disagrees with §9.** WIRE:618–619: "the proper acceleration it integrated: the push plus the parent's own gravity and drag". DESIGN:615–617 leaves the pull out, and PH3's table agrees (PH:131: orbit, 0 g). Cure: step 6 amends the doc. For the code reviewer.
- **m6 — No stale rule for A5 and A6.** CLAUDE:1662–1663 (SL1 clause 6): "A STALE reading is REFUSED, never used. Every statement carries its instant; past its derived bound a consumer degrades and says so." I am unsure whether clause 6 binds a felt vector: its subject is a placement. The carrier is not perfect today: DEF:14011–14012 "~10 % of told rows refused as duplicates or reorders of the unreliable carrier". Cure: state what the inside of a hull does with a late or missing row (it holds the last value for a stated bound, then it says so).
- **m7 — PH7 is absent from §14.** PH:227: "EACH PHYSICS STEP MERGES INTO `perf` ON THE OWNER'S WORD." The order names no owner for the work that crosses tracks: the rocks' law and the trees' inputs (the terrain track's crates), and the tools' eye (each render stand and the frozen pictures). Cure: add the merge rule to §14, and name the track that does each of these changes.
- **m8 — No SL6 word is an entry condition of a step.** A1 before step 3 (PH:173–174), the volume before any buoyancy, A4 and A5 before step 5, R-20's gate at step 6. Cure: add an entry condition to each step's row in §14.
- **m9 — Interims and approximations that §16 and D-PHYS-1 do not hold.** The walker inside a hull stays a dot until step 6 (PH:217). Restitution has no value until its sources arrive (DESIGN:255). A body in the engine follows a first-order path (DESIGN:331). The sea level has no tide. The wind's profile needs a roughness length over bare ground and sea (DESIGN:230). The lapse rate's `c_p` assumes a diatomic gas on each body (DESIGN:208). No line of §16 states WHEN (CLAUDE:1605: "WHAT proper solution is missing, WHERE it lives, WHEN"). Cure: register each one in §16 and in D-PHYS-1 with its number and its step.
- **m10 — The build lead has no source (DESIGN:425).** ANSW:314–315: "must be derived, never guessed". That text rules a realm's wake-up radius, so I am unsure whether it binds here. Cure: derive the lead from the measured tile build time and state both.
- **m11 — The tick's physics budget (DESIGN:558).** The design does not say what happens over the budget. ANSW:167: "AT EXTREME SPEED, THE WORK IS BOUNDED — NOT STOPPED". Cure: state that a budget is a reading and never holds or slows a body.
- **m12 — The autopilot's place (DESIGN:580–581).** BEL:3456–3457: "an autopilot, no special path […] test exactly production". Cure: state that it presses the stick through the client's input lane (HR6).
- **m13 — The door seam (DESIGN:662–663).** Cure: name SL2 as its limit, so that "Step 6 measures it" cannot become a shared pose. Register the under-belly with A3: a true shell leaves space inside the hull's bound and outside its shell. A walker there is the hull's occupant, and the hull's shard does not hold the planet's ground (PH:167–168).
- **m14 — "The boot stands on the triangle that the player sees" (DESIGN:494–496).** For the code reviewer: the client thins flat ground (B127, CLAUDE:616) and moves the near relief in the shader by up to 0.5 m (B178 Q12, CLAUDE:835). Cure: state the largest distance between the drawn ground and the collider, and gate it.
- **m15 — HR5.** The design does not state the tier of the new engine crate and of the seam's trait (CLAUDE:1624). Cure: state each tier in §6.2.
- **m16 — B142's owed gates.** Step 1 builds on D-SPIN-1's step 5, whose gates did not run (DEF:14008: "B142's gates"). Cure: say when they run (on the owner's word, B74).
- **m17 — A5's local formulation.** The parent holds the density and the speed, so it can state the heat flux itself (one number). SL6 asks for that first. SL3 may also apply (CLAUDE:1691: "parent's per-child message carries a PLACEMENT and nothing else, and must shrink toward that, never grow"). I am unsure: that sentence can mean the parent's message about a child, not to a child. Cure: answer both points in A5's ask.

---

## 2. Question (d): each number and limit

| Item | Verdict | Condition or breach |
|---|---|---|
| The engine's speed clamp and spin clamp lifted (§6.2) | lawful as written | "Lifted" must mean no limit, not a larger number. |
| Forces as a force; the default friction model; the edge fix; recycling; 4 substeps (§6.2) | lawful with a condition | Numerical settings, not physical facts, so T9 does not bind them. Each one names its known-answer gate and its G-STEP run. `n` must not enter a stored row (B1). |
| Contact clustering OFF (§6.2) | lawful only on the owner's word | It changes rock friction by 0.7 to 2.1 % (M12). |
| The rest rule "1 mm/s for 1 s" (§6.4) | lawful only with conditions | M10: the Coulomb test, the wake events, a source for the time, a check at a restore. |
| The tolerance "2.5 % of μ on a mesh" (§6.2, §13) | a breach as written; lawful on the owner's word | The design set it after the run so that the result passes (B38 item 4, BEL:1084). M12. |
| The coarse ROOF (§6.7) | a breach | B2. |
| The "near" rule's reach (§6.3) | lawful with a condition | The form is M-B's (ANSW:203). The build lead needs a derivation and its measurement (m10). |
| The level term (§4.2) | lawful only with conditions | M11: a registered approximation or a true potential; the owner's word on a corrected Q2; a fact of the body, not of a kind. |
| §16-1 the star's tide | lawful as written | A number stands with it. B137 Q2 registered it (BEL:3316). Add WHEN. |
| §16-2 the moons' pull | lawful with a condition | It has no number. G-SEAM's bound (DESIGN:700) must count it. Add WHEN. |
| §16-3 the pull under the ground | lawful as written | A number stands with it (0.3 % at 10 km). |
| §16-4 one temperature above the tropopause | lawful with a condition | TERR:187–188: "A band that stands in for a missing law is a defect: the law is owed." Name the owed law and its step. It depends on M5. |
| §16-5 no sea current; waves are look only | lawful as written | WATER:38–40 keeps the current owed. BEL:2688 (B106). Add WHEN. |
| §16-6 inside a hull: no parent's turn, no tide | lawful as written | It follows from SL1 clause 4 and PH:146. |
| §16-7 a hull lands on its bound's box | lawful as written | An interim with its end and its measured price. |
| The "stated" tolerances of G-STEP, G-HANDOVER, G-RESTORE (§13) | lawful with a condition | No number stands yet. The owner stated the terrain gate's tolerance (BEL:1292). Derive each from the fine cell, or ask. |

---

## 3. Question (j): each label RULED

| Design | The label | The ruling's words | Verdict |
|---|---|---|---|
| DESIGN:74 (§3.1) | RULED: B143, B144, PH1 | BEL:3436–3437: "move by the same law (the realm's gravity field, the turning frame's terms from the told rate, the ground contact, the occupant's own push from what it IS)". BEL:3451: "its field, its turning, its ground, its medium". PH:51. | Sound. Lift and buoyancy are new terms inside it. |
| DESIGN:106 (§3.3) | RULED: PH2 | PH:94: "A store row and a crossing carry our record of a body, never the engine's data." | Sound for the record as the truth. It overstates for "a statement" (m2) and for the new facts in the list (volume, friction pair). §5.3 then breaks it (B1). |
| DESIGN:134 (§3.4) | RULED: PH1 | PH:51: "The realm that contains a thing calculates the thing's position, velocity and acceleration." | Sound. |
| DESIGN:253 (§4.7) | RULED, B144 | BEL:3454–3455: "Byerlee's rock-friction law (Byerlee 1978, μ 0.85 under 200 MPa) on the solved ground until the ground's substances state their own; no new data crosses". | Sound. The same sentence says "no new data crosses" (M3). |
| DESIGN:256 (§4.7) | RULED: PH2 | PH:92: "RAPIER DOES ALL THE COMPLEX PHYSICS FOR A BODY THAT IS NEAR SOMETHING." | Sound. |
| DESIGN:285 (§5.1) | RULED: our code moves it, PH2 | PH:93: "OUR CODE MOVES A BODY THAT IS ALONE." | Sound. |
| DESIGN:306 (§5.2) | RULED: PH2 | PH:92–93. PH:119: "Not ruled here. How our forces enter the engine." | Sound. The design labels the entry MEASURED. |
| DESIGN:362 (§6.1) | RULED: PH2 | PH:92 names rapier. PH:96–100 lists the options that the owner did not take. | Overstates. The f64 build, the exact pin and the seam are PROPOSED. |
| DESIGN:563 (§7) | RULED: PH5, B143–B145 | PH:190–191: "a capsule with mass, legs and a suit, under the same law as a hull". BEL:3469–3475. | Sound. The upright hold is PROPOSED and the text says so (M9). |
| DESIGN:585 (§8) | RULED in principle: PH4 | PH:171–174. | Sound. The table's volume row is not part of PH4 (PH:172). |
| DESIGN:613 (§9) | RULED: PH3 | PH:143–146. | The rule is sound. The rate "each tick while it is not zero" is not in the ruling's bullets (M1). |
| DESIGN:717 (§14) | RULED: PH6 | PH:206–215. | Sound for the order. "Buoyancy in air" at step 2 is an addition (M3). |
| DESIGN:97 (§3.2) | Area "(V4)" | VOX:168: "an Area realm has NO grid and NO physics function of its own. It borrows […] its parent's gravity function through its told berth". | Wrong number: the ruling is V5 (VOX:157). |
| DESIGN:553 (§6.8) | "Grass, shrubs and ground plants never collide (V4)" | VOX:134: "Grass and decoration stay client-derived and never collide (R12)". | Overstates for shrubs: the ruling names grass and decoration. |
| DESIGN:183 (§4.2) | "by a law" | BEL:1082–1083. | Overstates (M11). |
| DESIGN:845 (Q6) | "measured sizes" | PH:173–174. | Overstates: the sizes are ESTIMATED (M13). |
| DESIGN:170, 167, 161 | B137 Q5, Q1, Q2 | BEL:3322–3324, 3309–3312, 3313–3316. | Sound. |
| DESIGN:580 | B144, the tools' eye | BEL:3455–3457. | Sound. |
| DESIGN:733 | B74 | BEL:1896–1897: "no test run — a suite, a gate, coverage — starts without the owner's word". | Sound. |

---

## 4. Short answers to the questions

- **(a)** Unlisted crossing: the hull's contact substance (M3). A standing NO that the design does not name: R-21 (M3). Rate conflicts: A5 and A6 (M1). An occupant's pose can leak through A1 (M4). No row crosses more than one hop. The two bits do not cross. IN ENGINE breaks PH2 inside the store (B1). AT REST is lawful with M10's conditions.
- **(b)** No text lets a child compute, correct or state its own placement or velocity. One realm calculates each thing. Two places need a rule so that this stays true: the under-belly (m13) and a tile that goes live under a body (M6).
- **(c)** The crossing follows a physics take-out (B1). The level term selects by kind (M11). The upright hold is motion by kind (M9). G-IDENTICAL is missing at steps 2 to 5 (M7). The injection of facts in §3, §6.3, §6.4 and §10 is free of kinds.
- **(d)** Section 2.
- **(e)** B1.
- **(f)** Yes. As written the cost grows with the count of resting hulls that hold a crew (A5 and A6: M1). It grows with the count of children that move (one split step each a tick; unsure which text binds: M2). It grows with the count of running children (a told row each tick, which B137 Q3 ruled). The claim at DESIGN:27 overstates (M2).
- **(g)** Contradiction: PH2 (B1). Unsure: PH3's rate (M1). Silent choices: M5, M9, M12, M13. Each choice has a PROPOSED or REGISTERED label in its section, except A6's rate (it stands under a RULED label), the tropopause rule (the text calls it "the weather's own law") and the hull's contact substance (no label). §17 misses the list of M13.
- **(h)** No client prediction: kept. SL10: the roof (B2), the trees (M8), the rocks (the design flags them), and the near ground's drawn form (m14).
- **(i)** Acceleration and torque only upward: kept. Facts on change: kept, with M4's condition. Velocity never upward: kept, with m2's wording. M-A: kept in §11; I found no step in speed at a crossing. M-B: kept in §6.3. M-D: the engine's clamps are lifted; the roof is a stop (B2, by analogy); the rest rule needs M10's conditions.
- **(j)** Section 3.
- **(k)** B74: kept (DESIGN:733). B146 with PH5: kept; §7 holds the body only. PH6: the order is PH6's. PH7: the merge on the owner's word and the work across tracks are absent (m7). HR4's gate is missing at steps 2 to 5 (M7).

---

## 5. What I checked and found sound

- HR1: the engine's world stays inside one shard (DESIGN:22, DESIGN:113–114).
- SL1 and PH1: the lane `ChildDrive` does not change (DESIGN:53; PH:72–74). No row carries a velocity upward.
- SL1 clause 4: A6 states what the parent applied. It names no field and no place. A shuttle in a carrier's hangar gets the carrier's own applied vector, not a relay (DESIGN:624–625). The losses of §9 (DESIGN:627–631) follow from one hop.
- SL2: no row of §12 as listed carries an occupant's pose (with M4's sentence).
- The two bits do not cross (DESIGN:347–348, DESIGN:463, DESIGN:655).
- SL4: the seam and the crate isolation gate keep the engine and the law out of the crossing code (DESIGN:379–380), when B1's take-out goes.
- HR3: the composition root injects the facts; the sim names no kind of realm (DESIGN:99–100).
- M-D: the design found both of the engine's clamps and lifts them (DESIGN:391–392).
- M-A: the design found the acceleration step at the realm's bound itself (DESIGN:178–181) and gates it (G-SEAM).
- PH2: rapier for a body that is near something; our code for a body that is alone; a rebuild from our record.
- PH3: the felt vector leaves out the pull and the frame terms. It matches PH3's table.
- PH4: the parent calculates the landing. §12 states "agreed in principle; size owed" correctly.
- PH5 and B146: the body only. No model and no animation.
- PH6: §14's order equals PH6's table. PH8 and B74: no game code, no suite, no commit; the spike stands outside the workspace (DESIGN:739–740).
- PH10: the design corrects both figures (DESIGN:707–713).
- B144 and B145: Byerlee's 0.85, no walk mode and no fly mode, the record crosses unchanged, the figures match.
- T9 and B23 in the air: no top of the air (DESIGN:221–222); the column's numbers come from laws; the moist share is a named calibration; each flow regime names a published law (DESIGN:263–267).
- Rest is a derived state. M6's gate for declared states (MOVE:152–163) does not apply to it.
- SL5: G-ENTRY's injected air (DESIGN:710–711) is a fixture's injected function, as WQ6 allowed. It is not a second world.
- The design flags the rocks' law for SL10 (DESIGN:550–552) and puts Q7 to the owner with no code change.