//! ★ THE WORLD TAG's DECLARED HALF (ruling V6 Part D; ruling V9 S5-2: tolerance ZERO).
//!
//! `GENERATOR_VERSION` is bumped by hand on ANY edit that moves one byte of one chunk: a new octave,
//! a changed constant, a reordered sum. Bumping it opens a world epoch: every store labelled with the
//! old tag refuses to open under the new one, and every saved edit is rebuilt against the new recipe,
//! never laid over a surface that slid under it. Detail that must not open an epoch is added on the
//! client as style, which never moves the shape.
//!
//! The declared half rides the store stamp, the mesh handshake, the realm's surface tag and the
//! client's world hello. The MEASURED half (`golden_self_check`) rides the client's hello only.
//!
//! **Example.** An artist wants craggier cliffs after launch. Craggy textures and small rocks are
//! style: no bump. A steeper ridge curve moves bytes: the version bumps, a new epoch opens, and every
//! moon's tunnels are rebuilt against the new ridges before anybody lands.

use vd_seed::digest::{FNV_OFFSET, fnv1a_u64};

/// The recipe's version. 1 was the first recipe of the voxel foundation (2026-09-08), on fenced
/// 64-bit floats. 2 is THE INTEGER RECIPE (ruling F7, 2026-09-12): the same world, computed on
/// fixed-point integers, which moved every surface by up to 1.5 mm and a quarter of a millimetre on
/// average (MEASURED over the 3 936 256 columns of the spike's square). ★ 3 IS THE EXTENDED LADDER
/// (owner, 2026-09-15): the top rung became ONE CHUNK per face edge, so every body's cell count
/// snaps to a coarser unit and every body's radius moves by up to 1.6 % — the home planet by
/// 28 683 m. Every address moved with it, so every chunk of every body is a new byte.
/// ★ 4 IS THE LANDFORM ARC's FIRST TWO SLICES (owner, 2026-09-16..18; rulings T1–T9): 8a — the
/// slope spectrum on the fine octaves, the ridged middle band, the per-column roughness factor on
/// its placeholder, the cap-rock bench, the wavelength survival rule with its stated alias, and the
/// crossfade under the ridge — and 8b — the relief law read from the body's own charter (the home
/// planet's mountains halved to 8 276 m). The charter's other words (the spin, the tilt, the derived
/// pressure, the greenhouse, the crust, the water, the sea) are STATED and read by no kernel yet, so
/// they move no byte; the recipe's sea keeps its draw until 8c (ruling T8).
/// 7 (2026-09-20): the far view's level pick — a rung reads the finest pyramid level whose node is at
/// least its cell (`PyramidField::level_for`), so every chunk from rung 10 up moved; the recipe's own
/// relief did not (the chunk golden tables stand).
/// ★ 8 (2026-09-21): THE PER-COLUMN ROUGHNESS FACTOR READS THE SOLVED FIELD'S OWN SLOPE. The factor
/// is now the GREATER of the placeholder noise's reading and the macro field's own slope as a share
/// of the body's first fine octave's slope (`artifact::slope_share`), so a mountain belt the solve
/// raised keeps its fine octaves whole. Every chunk ON THE ARTIFACT PATH whose share stands over its
/// noise factor moved; the recipe's own relief — a body with no artifact — did not, so the chunk
/// golden tables stand and the identity's measured half moves.
/// ★ 9 (2026-09-21): EACH BED GETS ITS OWN HARDNESS (slice 8d step 1; ruling W1). The cap-rock
/// bench's body-wide strength became a CEILING: the pull toward a bed top is that top's own drawn
/// share of it, and half the tops draw soft and pull nothing. EVERY chunk a bed top crosses moved,
/// so the recipe's own relief moves too and the chunk golden tables move with it.
/// ★ 10 (2026-09-21): THE ROCK MAP AND THE SUBSTANCE AT A FIXED RADIUS (slice 8d step 2; ruling W4
/// item 4). Every node row carries a PROVINCE byte, so the artifact's version bumps to 5 and a
/// version-4 store re-solves. Inside the veneer a cell's substance is no longer the body's one
/// sediment by depth: it is the rock of the BED at the cell's own radius, drawn from the province's
/// own four. No surface moved — the shape's arithmetic is untouched — but the SUBSTANCE of every
/// cell of the veneer's deepest band moved, so every chunk's digest moved and the golden tables move
/// with it.
/// ★ 11 (2026-09-21): THE SEA DECIDES THE SHORE (ruling W6). After the bench a column's surface is
/// held on its GROUND's side of its water by a quarter of the ground's own height over or under it
/// (`vd_recipe::height::shore`), so the shoreline stands where the solved ground crosses the water
/// at every rung and a ring swap cannot move it. Every column near a coast whose fine octaves
/// crossed the water moved; a body with no sea is untouched, so the seed-only golden tables stand
/// and only the measured identity may move.
/// ★ 12 (2026-09-22): THE LAKES AND THE CONTINENTS (ruling W7, the owner's three steps). The
/// flood every pass; the sediment laid in the first hollow downstream (`MacroSolve::deposit`), the
/// rebound reading the net; the freeboard law (`land::freeboard_factor`: the continental thickness
/// solved so the sea stands at the crust's shelf quantile, Earth's 29 of 40); the running sea
/// re-solved at every climate step; the erodibility by the province's rocks' tensile strength;
/// the envelope a per-node clamp, never a global scale. The SOLVE moved, so the artifact and the
/// identity's measured half move; the seed-only recipe did not, so the chunk golden tables stand.
/// ★ 13 (2026-09-22): THE COAST MASK (ruling W10; the owner, from 1 400 km: "during flight the
/// shores changes again all the time"). The SIDE of the water a column stands on is the fine row's
/// own word at EVERY rung — one bit per macro node, stored with the artifact and shipped with it —
/// and no host derives a side from a pyramid level's mean any more (`vd_recipe::height::shore`
/// takes the side; `artifact::sample_side` reads it). Every column at a rung that reads a level
/// and whose level mean disagreed with its own row moved; a chunk with no artifact reads the
/// unknown word and is untouched, so the seed-only golden tables stand and only the measured
/// identity may move. `ARTIFACT_VERSION` 6 with it: a version-5 store re-solves.
/// ★ 14 (2026-09-22): THE ROUTING FILL IS NOT WATER (ruling W11; the report
/// `docs/investigation/2026-09-22/lakes_and_landscape_models.md` §6.1). The priority flood's
/// raised surface is a SCRATCH SURFACE: it decides the receivers, the flats, the order and the
/// sweep's base level, and nothing else. A hollow is a lake only where a finite amount of water
/// stands in it — the depression hierarchy of Fill–Spill–Merge (Barnes, Callaghan & Wickert 2021)
/// over the final field, and every hollow's own water balance (Langbein 1961) against the rain and
/// the potential evaporation the climate already computes. `MacroSolve::water_level` and
/// `MacroSolve::facies` read the budget's level, so the artifact's `water_m` row, its facies byte
/// and the pyramid's water words move on every hollow the rain cannot fill. The SHAPE did not move
/// — no sweep, no deposit, no ice and no envelope changed — so the seed-only chunk tables stand and
/// only the artifact's own words and the measured identity move.
/// ★ 15 (2026-09-22): THE SUMMER ICE LINE AND THE CRATER RECORD OF A WET SURFACE (ruling B2 step
/// 2; the report `docs/investigation/2026-09-22/lakes_and_landscape_models.md` §6.2 and §6.4).
/// Four laws moved, and every one of them moves the solved field, so the artifact and the
/// identity's measured half move with it; the seed-only recipe is untouched, so the chunk golden
/// tables stand.
/// * THE TEMPERATURE'S DATUM is the body's own MEAN SURFACE — the sea where there is one — and no
///   longer the LADDER RADIUS, a geometric datum the home planet's sea stands 3.4 km above. The
///   sea surface read −11 °C and the rain fell to a sixth of Earth's.
/// * THE AIR OVER WATER stands at the WATER's surface: the abyssal plain read 344 K, asked for
///   16 160 mm of evaporation a year and was given 6 708 mm of rain.
/// * THE EQUILIBRIUM LINE IS A SUMMER LINE. The season comes from the charter's own obliquity
///   through North's insolation expansion and a one-mode seasonal energy balance; the line stands
///   where the ablation-season temperature falls to the one Ohmura's 70 glaciers name for the
///   node's own rain. The ICE is Egholm's mass balance carried down the receiver tree, so no
///   extent is drawn anywhere; the ice and the talus now run INSIDE the pass loop, before every
///   sweep and every deposit, so the rivers answer what they cut.
/// * THE CRATER RECORD reads each province's own CRATER RETENTION AGE — the plate that carries the
///   ground and the rain that wears it — instead of the system's whole age. The home planet keeps
///   1 610 craters instead of 144 967; the airless moon's count does not move.
///
/// ★ 16 (2026-09-22): THE FLAT'S DISTANCE IS IN METRES, NOT IN HOPS (ruling B2 step 3; the report
/// `docs/investigation/2026-09-22/lakes_and_landscape_models.md` §3.4 and §6.3; Cordonnier, Bovy &
/// Braun 2019 §2.3.2). The priority flood turns every hollow into a FLAT, and the flat's receivers
/// were assigned by a breadth-first HOP COUNT, which charges the stencil's diagonal — √2 of a row —
/// the same one step as a row. So the cheapest way across every lake on the planet ran on one fixed
/// diagonal, and the receiver tree drew the scratches the owner flew over. The distance is now the
/// lattice's OWN CHORD IN WHOLE METRES summed along the path, and a flat node takes the neighbour
/// with the smallest `distance + chord`, ties to the smaller index. MEASURED on the home planet:
/// the valleys' long-axis flatness against the grid's four directions fell from 2.101 to 1.284 and
/// the 135° bin from 50 840 of 96 804 trunks to 23 953 of 96 893; on a filled disc the water's
/// detour out of the flat fell from 1.2406 to 1.0461 and its bearing error from 2.82° to 1.04°.
/// The receivers move, so the sweep, the deposit, the ice and the lakes move with them: the
/// artifact and the identity's measured half move. A field with NO flat routes byte for byte as
/// before (a test that could have failed), so the seed-only chunk tables stand.
/// ★ 17 (2026-09-22): THE DRAWN DRAINAGE (ruling B2 step 4; the owner, at 100–150 km: the plains
/// *"look like dunes"*). The fine relief under one macro node was a sum of noise octaves and
/// NOTHING DRAINED IT, so from the air it read as ripples. Now the solve's own river network —
/// the receiver slot and the discharge class the row has carried since 2026-09-19 and nothing read
/// back — is taken DOWN into the fine rungs (`crate::river`): every node's trunk line, four orders
/// of tributaries under it by Horton 1945's ratios, a channel from Leopold & Maddock 1953's width
/// law, a floodplain from Leopold & Wolman 1960's meander belt, and a valley half as wide as the
/// spacing between two streams of one order. A column inside a valley loses its fine octaves (the
/// roughness factor takes a CEILING, never a second factor) and gains the channel's trench; a
/// column on a divide keeps them whole. The relief is ARRANGED, never added.
///
/// EVERY chunk that reads an artifact and stands within a valley moved, so the artifact path's
/// chunks and the identity's measured half move. THE SOLVE DID NOT MOVE — not one pass, not one
/// row — so the artifact's own digest, the sea, the ocean share and the golden `Z` fields stand;
/// and a chunk with NO artifact reads a ceiling of one and a cut of zero, whose arithmetic is
/// exactly the one it ran before, so THE SEED-ONLY CHUNK TABLES STAND and the card's own column
/// pass is untouched (`just gpu-drift` compares like with like).
/// ★ 18 (2026-09-22): THE COAST MASK GETS A FOOTPRINT (ruling W15; the owner, from 41 000 km: the
/// globe *"shows squares of water on the land"*, and the same ground flips between water and land
/// as the rings sweep under a moving hull). Ruling W10 made the water's SIDE a BIT of the fine
/// row, read at every rung — and read it at the ONE fine node nearest the cell's centre. At rung 18
/// a cell is 262 km and covers about a thousand fine nodes, so one node in a thousand painted the
/// whole cell, and each rung sampled another centre node, so a cell flipped at every ring swap.
/// NOW a cell's side is the WET FRACTION of the fine nodes under its WHOLE FOOTPRINT — wet where
/// at least half of them are wet, on whole counts (`artifact::CoastCounts`, folded from the mask
/// by every host and shipped by none, so the artifact's own digest does not move). A parent's
/// count is the sum of its four children's, so a coarse cell shows the side most of its ground
/// stands on and the finer rung refines that edge instead of contradicting it. Every column at a
/// rung whose CELL IS WIDER THAN A MACRO NODE moved; the rungs under that read one node, as they
/// always did, so a pilot's own ground did not move. A chunk with no artifact reads the unknown
/// word and is untouched, so the seed-only golden tables stand and the card's bytes do not move.
/// ★ 19 (2026-09-23): ONE SHAPE AT EVERY DISTANCE (ruling W16; the owner, after flying: *"when I
/// fly over the water very close, it changes from water to surface and back … when I'm flying away
/// too far, it also changes … at some point water is not visible at all, just land"*). Three
/// changes to the shape, in one version:
///
/// 1. **STEP 4'S DRAWN RIVERS ARE RETIRED** (version 17's own note above). The stamped trunk and
///    tributary lines, the valley profile, the channel trench and the per-column river water word
///    are GONE, and the fine relief is the recipe's octaves under the roughness factor again.
///    MEASURED as the near flicker (ruling W15 §3): a stream's surface was written only where a
///    rung drew the valley at FULL strength, so one wet column in sixteen appeared or vanished at
///    ONE ring swap and the water's edge jumped up to 5.4 km. Every column that stood inside a
///    drawn valley moves back toward version 16's ground.
/// 2. **THE COAST MASK CARRIES A THREE-WAY SIDE** — land, sea or LAKE (`ARTIFACT_VERSION` 7).
///    MEASURED before it (`water_edge_step lake`): not ONE column of 300 000 stood under a lake's
///    own surface at any rung, because a lake node's bit was clear, the shore law read `SIDE_LAND`
///    and held every lake column at least a quarter of its ground's height ABOVE its own water.
///    Every column standing on a lake moves DOWN under its lake.
/// 3. The water SHEET is no longer a flat eight-cell block where its own chord would dive through
///    the ground — a DRAWING law, so it moves no column of the field, and it is named here only
///    because it ships in the same breath.
///
/// A chunk with NO artifact reads the unknown side and no drainage, so its arithmetic is the one
/// the card has always run: the SEED-ONLY golden tables stand and `gpu-drift` compares like with
/// like. The SOLVE did not move, so the sea, the ocean share and the rows stand; the artifact's own
/// DIGEST moves, because the mask's bytes double and carry the lake.
///
/// ★ VERSION 20 (2026-09-24, plan step 2 of the believability arc; ruling B7, the owner: *"I agree
/// with your 2 recommendations, if it will lead us to believable terrain"*). Five changes, one
/// version:
///
/// 1. **THE SEA IS THE CONNECTED OCEAN.** The largest connected water under the sea's level is the
///    ocean (`land::ocean_mask`); every other body under it is an inland POCKET, a closed basin.
///    The sea's level is solved over the ocean alone (`land::sea_level_connected`: the first land,
///    the freeboard, the running sea, the final sea and the lakes' fixed point); only the ocean
///    seeds the routing flood, loads the first land, carries the sea's facies and warms the
///    climate's air. A pocket is raised by the flood, skipped by the sweep and filled by the
///    deposit like any hollow, so THE WHOLE FIELD MOVES. MEASURED before it at generator 19: 148
///    pockets, 3.2 million km², drawn as sea at the sea's own level.
/// 2. **THE LAKE BUDGET FEEDS EVERY HOLLOW FROM ITS WATERSHED AND PASSES EVERY OVERFLOW ON**
///    (`lakes::budget`, `lakes::cascade`; Fill–Spill–Merge). MEASURED before it: a hollow's
///    watershed supplied a median 12 times what the budget gave it, and a full hollow's overflow
///    into a dry parent was lost.
/// 3. **THE DISCHARGE IS THE RUNOFF over the final receivers** (`MacroSolve::accumulate_runoff`).
///    MEASURED before it: the shipped row disagreed with its own tree at 1 304 002 nodes.
/// 4. **A SMALL LAKE KEEPS ITS LEVEL AT PYRAMID LEVEL 1** (`artifact::block_water`), and a dry column
///    never reads a lake's word. MEASURED before it: 345 of 506 lakes vanished at the rung 9 → 10
///    swap, and 3 753 dry columns stood as a lip over a lake level.
/// 5. **AN INLAND COLUMN** (land with no sea node in its own read stencil) holds no water, and the
///    shore law leaves its ground alone under the sea's level (`vd_recipe::height::SIDE_INLAND`).
///    ★ And A POCKET'S DRY FLOOR is its own side word (2026-09-25, review finding 1 of step 2: the
///    coast mask's word 2, `artifact::Side::Pocket`): it reads INLAND at every rung whatever its
///    stencil holds, so a floor behind a coastal ridge is never lifted into a mesa; and a floor
///    under the sea's level in the coast band is no beach (review finding 5).
///
/// A chunk with NO artifact reads the unknown side and the body's sea, so its arithmetic is the one
/// the card has always run: the SEED-ONLY golden tables stand and `gpu-drift` compares like with
/// like. `ARTIFACT_VERSION` moves to 8; `PROTO_MINOR` does not move.
///
/// ★ VERSION 21 (2026-09-25, plan step 2b of the believability arc; ruling B8 item 2: *"the shipped
/// receivers and the discharge row follow the budget's own water"*). The SOLVED GROUND DOES NOT MOVE
/// (the passes, the talus, the ice and the envelope are untouched: MEASURED 0 of 8 871 936 heights
/// differ, `artifact_diff`); the WATER does, because the budget now follows the ground's own water:
///
/// 1. **THE RECEIVERS AND THE ROW ARE THE WATER'S OWN** (`lakes::water_tree`,
///    `MacroSolve::follow_the_water`; `ARTIFACT_VERSION` 9). MEASURED before it: 3 430 trunk steps
///    rose inside hollows the routing filled, and the row carried to the sea 1 607 km³/yr the budget
///    held. No drawn reader reads these two bytes.
/// 2. **THE OVERFLOW TAKES THE SADDLE'S STEEPEST OPEN SIDE** (`lakes::open_side`; plan questions 1
///    and 2): toward the sea it runs down the ground into the lower hollow it reaches first, and at a
///    saddle of three sides into the steepest side that is not full — the way the saddle node's own
///    water runs. MEASURED before it: 3 181 pours booked to the sea while the ground led into a lower
///    hollow, 51 pours into a side that was not the steepest open one.
/// 3. **A FLAT IS SWEPT FROM ITS DRAINS** (`lakes::flats`; plan question 3; Barnes, Lehman & Mulla
///    2014): no leaf of zero depth, and a flat's water heads for its nearest drain by the flat step.
///    MEASURED before it: 8 795 leaves of zero depth held 462.7 km³/yr on flats that drain.
/// 4. **A NODE AT ITS DEPRESSION'S SPILL HEIGHT COSTS THAT DEPRESSION NOTHING** (the brim): it stands
///    at the full lake's edge, never under it.
///
/// The lakes move, so the water words, the facies, the coast mask, the pyramid's water words and
/// the lakes' sea fixed point move with them: the sea falls FOUR SIXTEENTHS (MEASURED: 57 453
/// sixteenths at version 20, 57 449 at version 21, from the same 57 462 before the lakes), a
/// quarter of a metre, so the sea's whole metre stays 3 591 m and the climate's classes move on
/// some thousands of nodes. A chunk with NO artifact reads none of these, so the SEED-ONLY golden
/// tables stand and `gpu-drift` compares like with like. `PROTO_MINOR` does not move.
///
/// ★ VERSION 22 (2026-09-28, ruling B22 step 1; the owner: *"We can comment out all current special
/// shores and sea models"*). THE SHORE LAW AND ITS INPUTS LEAVE THE COLUMN. A column is its plain
/// ground — the bench over the octave sum, on the solved `Z` where an artifact stands — and no
/// water word, no coast bit and no side word of the coast mask reaches it; the beach's sand goes
/// with them. The cell charter states NO SEA, so no cell is water and the dry sea floor shows until
/// the one-volume fill step. The card's plan charter loses its sea word (eleven words of its own,
/// not twelve), and the card and the CPU read the same shorter row.
///
/// What moved: every column ON THE ARTIFACT PATH whose ground stood near its water (the law held it
/// on its ground's side), every beach column's biome, and every cell under a water's level (water
/// to air) — so the identity's measured half moves. What stands: a body with no sea ran the law as
/// the identity and states no cell water, so the SEED-ONLY golden tables stand and `gpu-drift`
/// compares like with like; THE SOLVE DID NOT MOVE, so the artifact stays valid under its own key
/// (`ARTIFACT_KEY_GENERATION` 21) and no realm solves again. `ARTIFACT_VERSION` stays 9 and
/// `PROTO_MINOR` does not move: the shard ships no coast mask and no pyramid water words, which the
/// wire already allows.
///
/// ★ VERSION 23 (2026-10-04, phase 1 of the ground step; rulings B9 item 2, B37 item 3, B52 item 2).
/// THE SOLVE MOVES, so the artifact moves with it (`ARTIFACT_KEY_GENERATION` 23: every stored
/// artifact of the old solve is refused and solved again):
///
/// 1. **A DRY FLAT'S WATER STEPS DOWN BARNES' TWO FIELDS AS ONE POTENTIAL** (`lakes::flats`,
///    `downhill`, `step_along`; Barnes, Lehman & Mulla 2014): `Φ = 2·T + (A_max − A)`, `T` the
///    summed chord to the drain and `A` to the higher ground, so the water leaves the walls first
///    and gathers along the flat's middle instead of running along the lattice's rows to its one
///    nearest drain. MEASURED (generator 22 against this change alone): the flats' trunks 1.470 →
///    1.187 against ~1.006. A spilling lake keeps its straight walk to its spill (test T9): the same
///    potential across a lake MEASURED a walk error of 20.18° against T9's 12°, so it was refused.
/// 2. **THE REBOUND READS ITS COARSE FIELD SMOOTHLY** (`MacroSolve::rebound`, `smooth_read`,
///    `smooth_lifts`; the belts' design L10): each block hands its lift over the nodes around its
///    centre by bilinear weights, exact to the sixteenth, so no block lifts its 131 km square whole.
///    MEASURED (`relief_cause`): the step at a block's edge 74.4 m → 43.2 m against 44.2 m inside
///    (the edge over the inside 1.62 → 0.98; the uneroded control 0.96).
///
/// The column rule does not move: a chunk with NO artifact reads none of these, so the SEED-ONLY
/// golden tables stand and `gpu-drift` compares like with like. `ARTIFACT_VERSION` stays 9 and
/// `PROTO_MINOR` does not move.
///
/// ★ VERSION 24 (2026-10-04, PHASE 2's MACRO CHANGE of the ground step; the laws of rulings B37–B51,
/// built by rulings B52–B53). THE SOLVE MOVES, so the artifact moves with it
/// (`ARTIFACT_KEY_GENERATION` 24: every stored artifact of the old solve is refused and solved
/// again):
///
/// 1. **THE MIXED AXIS** (rulings B39, B47; `solve::mixed_times`): 214 passes from the system's start
///    to the present, the last half a million years, each pass before it a quarter longer until 25
///    million years; a routing every pass and two sweeps of the joint law on it, a rebound after each.
/// 2. **THE JOINT LAW** (ruling B43 item 2; Adams et al. 2020: `E = K_lp·Q·S^2.2`, solved implicitly by
///    Newton under the fence's own power) with THE CURED BASE (B43 item 1: a receiver is a lake only
///    where the routing found one) and THE LAKES' CURE (B46–B47: a lake's level follows its outlet
///    inside the sweep).
/// 3. **THE STEPPED ICE** with no cap (ruling B44), its cut booked for the rebound, and **THE EXACT
///    REBOUND** (ruling B45 item 1: no floors, each node's fraction carried).
/// 4. **THE LANDSCAPE'S TIME** (rulings B45–B46: each plate's ground erodes only since its last raise
///    under the reworking law) and **THE CRATERS AT THEIR OWN AGE** (ruling B37).
/// 5. **THE BELTS AS CRITICAL WEDGES** (rulings B49–B51, `belts`): each convergent margin's rock in a
///    taper wedge, the crust's partition at a collision (P2) and its slowing (S2), one level a pair's
///    plateau — at the plates' corrected mean speed, Earth's 50 mm/yr (ruling B40 item 2), which the
///    craters' plate clock reads too.
/// 6. **THE WATER'S OWN PATHS** (ruling B51 item 2): after every routing the erosion reads the budget's
///    water tree, its rain on the area that truly drains to each node, and a closed hollow keeps its
///    rock, filling from its floor to one level under its spill.
/// 7. **THE LIMITS AS LAW** (ruling B23; the belts' design L0): no envelope, no crater clip, no uplift
///    re-clamp — the peak law per node over the body's datum (the sea, or the ladder's datum on a dry
///    body, ruling B25 item 1) is the one limit, and it is a law.
///
/// The column rule does not move: a chunk with NO artifact reads none of these, so the SEED-ONLY
/// golden tables stand and `gpu-drift` compares like with like. `ARTIFACT_VERSION` stays 9 and
/// `PROTO_MINOR` does not move: the artifact's rows keep their form and only their values change.
///
/// ★ VERSION 25 (2026-10-05; rulings B54–B56, the convergence gate answered by measurement). THE
/// SOLVE MOVES, so the artifact moves with it (`ARTIFACT_KEY_GENERATION` 25):
///
/// 1. **THE ROCK IS KEPT EXACTLY** (`MacroSolve::deposit_basins`, `pass_on`): a closed hollow full of
///    rock passes the rest over its saddle by the water's own rule, through any hollow already full
///    of rock, into the sea or into a hollow with room, and the rest passes each hollow once, so the
///    cascade ends. MEASURED before: 17 % of all the rock the rivers cut vanished past the closed
///    hollows' spills, and a run of the bench spun 90 minutes round a full hollow.
/// 2. **THE MIXED AXIS TWICE AS FINE** (ruling B56): 414 passes, the last a quarter of a million
///    years, the longest 12.5 million, the climate every twenty passes — the axis the gate passes on
///    under B54's noise rule (the census's gate section item 14).
/// 3. **THE BAND FROM THE ARTIFACT'S HEAD** (ruling B55; wire minor 36): a solved body's ladder is
///    sized from the drawn ground's range the head states, so a solved body's chunks move with it.
///
/// The column rule for a chunk with NO artifact does not move, so the SEED-ONLY golden tables stand.
/// `ARTIFACT_VERSION` stays 9: the artifact's rows keep their form and only their values change.
///
/// ★ VERSION 26 (2026-10-07; rulings B58–B62, THE WORLD MOVES ONCE after the bench). THE SOLVE
/// MOVES, so the artifact moves with it (`ARTIFACT_KEY_GENERATION` 26):
///
/// 1. **RHO8 IN THE WATER'S DESCENT** (ruling B58; Fairfield & Leymarie 1991): on sloping ground the
///    water takes the lower neighbour the ground's own downhill bearing reaches by a seeded split.
///    MEASURED before: 32.7 % of the river axes within 5° of a lattice line (none 22.2 %).
/// 2. **THE FIRST LAND'S RELIEF AND MARGINS** (rulings B59–B60, `land`): each node its cell's mean;
///    the margins by kind; the sourced crust spread; the older landscape's relief by the continents'
///    spectrum, read by the freeboard law. MEASURED before: 87 % of the first land on an exact flat,
///    21.9 % of the boundary coastline stepped along the node rows.
/// 3. **THE BELTS READ THE CRUST SHARE** (ruling B61 item 1, `belts`): a node takes in its share of
///    the margin's rock, the room's profiles blend by the share, and the Andean wedge rises from the
///    coast. MEASURED before: a cliff about 3 km tall on the continent's half-share line.
/// 4. **EIGHT SWEEPS A PASS AND THE CAPTURE INSIDE THE SWEEP** (ruling B62, `solve`): a closed body's
///    water drains to its saddle as it stands now, so a basin a river opens passes its rock on in the
///    same sweep. MEASURED before: the gate missed two old plains by 10–12 %.
/// 5. **FOUR ROUTINGS A PASS** (ruling B65, `solve::ROUTINGS`): the water routed four times a pass, two
///    sweeps on each. MEASURED before: plate 13 followed the routing count alone (263 / 218–232 /
///    214–215 m at 414 / 828 / 1 656 routings over the age).
/// 6. **THE ROCK NAMES WHERE PLATES PUSH TOGETHER** (ruling B63 item 2, `land::province_of`): a sinking
///    forearc and the diving plate's lifted floor are deep sediment, never rift basalt.
/// 7. **THE CLIMATE AND THE RUNNING SEA EVERY PASS** (ruling B69 item 1, `solve`): the schedule
///    states no climate spacing any more. MEASURED before: one late re-solve of the sea raised it
///    53–60 m at another time on each axis, and plate 5's old plains moved 14.3 % between 414 and
///    828 passes (9.1 % with the cure, inside the gate).
///
/// The column rule for a chunk with NO artifact does not move, so the SEED-ONLY golden tables stand.
/// `ARTIFACT_VERSION` stays 9: the artifact's rows keep their form and only their values change.
///
/// ★ VERSION 27 (2026-10-16; rulings B99 step 1, B100–B102, THE RAIN AND THE SEASONAL WINDS). THE SOLVE
/// MOVES, so the artifact moves with it (`ARTIFACT_KEY_GENERATION` 28):
///
/// 1. **THE SEASONS' CLIMATE** (`seasons`; the design `docs/investigation/2026-10-15/rain_seasons_design.md`):
///    a body with air reads the daily sun by season, the seasonal moist energy balance with the ice–albedo
///    law, the cells' winds with the heated winds' departures by the gross moist stability (Neelin & Held
///    1987), the vapour with the storms' mixing and the land's own evaporation, and the mountains' rain on
///    the 8 km nodes. MEASURED before (generator 26): the land's rain under 250 mm on 37.7 % of the home
///    planet's land, wet in the hollows and dry on the crests; after: the belts' windward faces wet, no
///    desert (the desert laws postponed, B100).
/// 2. **THE CLIMATE EVERY 8th PASS, THE SEA EVERY PASS** (`solve::SEASONS_EVERY`, ruling B101): the climate is
///    one function of the ground, spun up before the first pass. An airless body keeps the temperature law.
/// 3. **THE SHIPPED ROWS READ THE SOLVE'S OWN CLIMATE** (`solve::solve_full_shipped_on`): the worker computed the
///    rows' temperature, rain and dryness again by the older law; now they are the solve's last reading over the
///    final ground. A dry body reads no sea: its sea's word taken as the datum shipped 173 K on every node of every
///    dry world with air (MEASURED on the desert world `Planet(17782101822166660494)`, a 350 K world).
///
/// The column rule for a chunk with NO artifact does not move, so the SEED-ONLY golden tables stand.
/// `ARTIFACT_VERSION` stays 9: the artifact's rows keep their form and only their values change.
///
/// ★ GENERATOR 28 (2026-10-19, ruling B121, with B113's queued Step 1):
/// 1. **THE LAKES' AGE AND DEPOSIT** (`solve::MacroSolve::mark_lakes`, `lake_records_at`; `artifact::LakeRecord`): the
///    solve keeps, for each node, when it joined its lake and the rock its basin fill laid in it since; the artifact keeps
///    the records of the nodes in a lake at the present — under its water, or filled by rock up to its level, a delta's
///    top (ARTIFACT_VERSION 10), for the 128 m level's deltas and shores.
/// 2. **THE WIND'S STEP 1** (ruling B113): the cells' closure by the convecting tropics' gross moist stability and the
///    equatorial deformation radius (`seasons::wind`), built 2026-10-18 and solved first here.
///
/// ★ GENERATOR 29 (2026-11-06, rulings B198–B203; THE CLIFFS CARVED BY LAW, built in slices before the world moves once):
/// 1. **THE MACRO SOLVE'S ERODIBILITY THE LAYERED STACK'S** (B203; `strata::Province::erodibility_q8`): the harmonic mean of the
///    province's rocks' erodibilities, `256 · T_shale² / mean(T²)` — 6–9 % slower than the inverse square of the mean strength.
/// 2. (to follow in this generator, B202, B198–B201) the fine solves' per-bed erodibility, the face decision and its word, the
///    column's carve in place of the cap-rock bench, the talus — `cliff_carve_design.md` §R.
///
/// ★ GENERATOR 30 (2026-11-21, ruling B266; THE WORLD MOVE, `docs/investigation/2026-11-11/world_move_outcrop_design.md`,
/// `docs/investigation/2026-11-21/s6_world_move_build.md`):
/// 1. **THE ACCOMMODATION LAWS** (S1, B258; `solve::Accommodation::GENERATOR_30` shipped): the thermal sag and the rifted
///    margin, the freeboard balanced after the sag, the foredeep, the rivers' deposit, law 4 on the sea floor (the graded
///    front, the storm waves, the sea floor's sink), and THE STRATIGRAPHIC COLUMN that records them.
/// 2. **THE PLATES' BOUNDARIES BY LAW** (B238's G1–G5, B264): drifts as rotations, the nearest real edge, the kind read
///    continuously, the ridge–transform staircases, the trench arcs.
/// 3. **THE ROCK RECORD IN THE WORLD** (S2, ARTIFACT_VERSION 11): every tile's coded column, stored and shipped with its rows.
/// 4. With it, beside the generator: the fine solves' per-point rock (S3, FINE_VERSION 17, L2_VERSION 11), the alluvial fill
///    from the record (B256), the cap-rock bench retired (B202, B248), the far shares' rock (S5, FAR_SHARES_VERSION 2).
pub const GENERATOR_VERSION: u32 = 30;

/// The declared world tag: the recipe's version folded with the universe seed.
#[must_use]
pub fn declared_world_tag(universe_seed: u64) -> u64 {
    fnv1a_u64(
        fnv1a_u64(FNV_OFFSET, u64::from(GENERATOR_VERSION)),
        universe_seed,
    )
}

/// ★ THE ARTIFACT'S OWN GENERATION (2026-09-28, ruling B22 step 1). A realm's stored artifact is the
/// SOLVE's output — the rows, the pyramid, the sea and the lakes — and nothing that a column rule
/// draws from it. So it is keyed by this generation, not by [`GENERATOR_VERSION`]: a change that
/// moves only how a column is drawn leaves every stored artifact valid, and no realm solves again at
/// its first boot (MEASURED 2026-09-27: 205 s for the home planet, 77–382 s for the far planets).
///
/// BUMP IT BY HAND whenever the home planet's artifact pin moves (`crates/bins/tests/
/// home_artifact_pin.rs` asserts this number beside its digest): a moved digest is a changed solve,
/// and an artifact stored by the old solve must then be refused and solved again. At 21 the key
/// equalled the declared tag of generator 21, so every artifact stored before the split still
/// opened; at 23 (phase 1 of the ground step), at 24 (phase 2's macro change), at 25 (the rock
/// kept and the finer axis, ruling B56), at 26 (the first land's relief and margins, Rho8, the
/// crust share and the capture, rulings B58–B62) and at 27 (generator 26 as pinned: a window preview
/// of 2026-10-07 stored artifacts of an earlier generator-26 solve under 26, and the solve moved after
/// it — the forearc's rock, four routings a pass, the climate and the sea every pass, rulings
/// B63–B69), at 28 (generator 27's seasons' climate, rulings B99–B102), at 29 (generator 28: the lakes' record and the
/// wind's Step 1, rulings B113 and B121), at 30 (generator 29: the layered stack's erodibility, ruling B203) and at 31
/// (generator 30, the world move: the accommodation laws, the plates' boundaries by law, the rock record; ruling B266) the
/// solve moved and every stored artifact solves again.
///
/// **Example.** Generator 22 removes the shore law. The home planet's shard boots, finds its
/// artifact stored under key generation 21, opens it and ships it at once; the client builds the
/// chunks again under the new column rule, and nobody waits 205 s for a solve that would change
/// nothing.
pub const ARTIFACT_KEY_GENERATION: u32 = 31;

/// The key a realm's stored artifact is written and read under: the artifact's own generation
/// ([`ARTIFACT_KEY_GENERATION`]) folded with the universe seed.
#[must_use]
pub fn artifact_world_tag(universe_seed: u64) -> u64 {
    fnv1a_u64(
        fnv1a_u64(FNV_OFFSET, u64::from(ARTIFACT_KEY_GENERATION)),
        universe_seed,
    )
}

/// ★ THE WORLD IDENTITY a process serves, the two numbers a client states at login (SL10 clause 3):
/// the DECLARED half, a constant, and the MEASURED half, the home body's eight golden chunks
/// evaluated by this binary on this chip. The gateway holds its own pair and refuses a client whose
/// pair differs, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorldIdentity {
    pub declared: u64,
    pub measured: u64,
}

impl WorldIdentity {
    /// This binary's identity for `universe_seed`, measured on `home`; `None` when the home body
    /// cannot be self-checked (a refusal, never a fold of zeros).
    #[must_use]
    pub fn of(
        universe_seed: u64,
        home: &crate::body::BodyDefinition,
        fields: Option<&crate::artifact::GoldenFields>,
    ) -> Option<WorldIdentity> {
        Some(WorldIdentity {
            declared: declared_world_tag(universe_seed),
            measured: crate::digest::golden_self_check(home, fields)?,
        })
    }
}

#[cfg(test)]
mod tests {
    //! ★ A TEST MAY DIVIDE (ruling F7's rule is about the SHIPPED path, not the measurement): a test
    //! states the exact quotient a reciprocal stands for, and a fixture picks its sample columns with a
    //! remainder. Neither runs in a kernel.
    #![allow(
        clippy::integer_division,
        clippy::modulo_arithmetic,
        reason = "a test states an exact quotient or picks a sample column; never a kernel's path"
    )]
    use super::*;

    #[test]
    fn the_declared_tag_folds_the_version_and_the_seed_and_nothing_else() {
        assert_eq!(declared_world_tag(2298), declared_world_tag(2298));
        assert_ne!(declared_world_tag(2298), declared_world_tag(2299));
        assert_ne!(declared_world_tag(2298), FNV_OFFSET);
        assert_eq!(
            GENERATOR_VERSION, 28,
            "bump by hand on any output-changing edit, and say so"
        );
        assert_eq!(
            declared_world_tag(2298),
            DECLARED_PIN,
            "the home world's declared tag"
        );
    }

    /// The artifact's key is its own generation: at 29 the solve moved (generator 28's lakes' record and the wind's Step 1),
    /// so every artifact stored under 28 is refused, and it folds the seed like the declared tag.
    #[test]
    fn the_artifact_key_is_its_own_generation_folded_with_the_seed() {
        assert_eq!(
            ARTIFACT_KEY_GENERATION, 29,
            "bump by hand when the home planet's artifact pin moves, and say so"
        );
        assert_eq!(artifact_world_tag(2298), ARTIFACT_KEY_PIN);
        assert_ne!(artifact_world_tag(2298), artifact_world_tag(2299));
    }

    #[test]
    fn the_world_identity_pairs_the_declared_tag_with_the_measured_self_check() {
        let home = crate::home::home_planet();
        let fields = crate::home::home_golden_fields();
        let id =
            WorldIdentity::of(2298, &home, Some(&fields)).expect("the home planet self-checks");
        assert_eq!(id.declared, DECLARED_PIN);
        assert_eq!(
            Some(id.measured),
            crate::digest::golden_self_check(&home, Some(&fields))
        );
        assert_eq!(
            Some(id),
            WorldIdentity::of(2298, &home, Some(&fields)),
            "the same binary, the same pair"
        );
        // ★ THE MEASURED HALF IS PINNED (slice 8c stage C4c): the eight chunks read through the
        // golden fields fold to this word on every host, or the world hello is refused by name.
        assert_eq!(id.measured, crate::home::HOME_IDENTITY_MEASURED);
        // Without the fields the eight chunks are the recipe's own relief: another word.
        let bare = WorldIdentity::of(2298, &home, None).expect("the recipe self-checks");
        assert_ne!(bare.measured, id.measured);
    }

    /// Generator 28's declared tag (the fold of 28 with the home seed — the same word generation 28's artifact key was).
    const DECLARED_PIN: u64 = 9_071_234_423_133_970_475;

    /// The key the home world's artifacts are stored under: generation 29's (the solve moved at 29, generator 28's lakes'
    /// record and the wind's Step 1, so no artifact of an older key opens).
    const ARTIFACT_KEY_PIN: u64 = 4_809_532_987_897_855_450;
}
