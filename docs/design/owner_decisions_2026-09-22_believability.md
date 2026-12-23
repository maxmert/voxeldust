# Owner decisions, 2026-09-22 — believability before 8e, and the gates that define it

Written after the owner flew the home planet at 100–150 km (three screenshots: lakes in every hollow,
scratches along the grid, plains that read as dunes) and asked whether to proceed with the whole of
slice 8 or to stop and reach believability first. Newest ruling file; it wins over every earlier design
document. It reads with `owner_decisions_2026-09-21_water.md` (W1–W11) and the research report
`docs/investigation/2026-09-22/lakes_and_landscape_models.md`.

## B1. STOP AND REACH BELIEVABILITY INSIDE 8d, BEFORE 8e STARTS (owner: *"Agreed, add the ruling and the gates"*)

The terrain arc does not march on to 8e, 8f and 8o while the solved field is not believable. Every later
slice reads this field: the biomes of 8e read the water, the slope and the soil the solve leaves; the ocean
of 8o reads the bathymetry it leaves; the block store of 9 stores edits against this ground; the freeze of
14 locks it. A fault in the field is repaired once now, and against every player's edits later. Paint hides
nothing: the faults the owner saw are the model's, not the look's.

## B2. THE ORDER OF WORK, ALL INSIDE 8d

1. The lakes from a water budget (recommendation 1 of the research; W11): the flood fill is a scratch
   surface; a lake is water that stands, from Fill-Spill-Merge over the depression hierarchy with a
   published closed-basin balance; a hollow the rain cannot fill is a dry basin.
2. The summer ice line with the ice run inside the passes (recommendation 2), and the crater retention
   age on a wet body (recommendation 4).
3. The flat receivers ranked by Euclidean distance (recommendation 3), then the scratch measurement on a
   cone and by rotation. If the grid still shows, the hexagonal mesh is discussed as a new world (SL5).
4. The river lines with the width law, the carve and the floodplain — at the coarse nodes first, then
   into the fine rungs. This is the cure for the dunes: the fine relief under 8 km is noise today, and
   noise reads as dunes from the air because nothing drains it; real ground at that scale is shaped by
   drainage — ridges and valleys that join.
5. The lake side word in the coast mask (recommendation 5), so the far view draws what the model has.

Each step ends with the census's numbers and ONE picture on each of the three stands: the belt, the
coast, and a plain. 8e starts when the owner says the three stands look like a planet.

## B3. THE GATES — BELIEVABILITY AS NUMBERS, WITH A CALIBRATION BODY EACH

Every gate is a line of `lake_census` (or a sibling instrument) and a red on any of them stops the arc.
The numbers are Earth's, from the research report's §1 and §6; a gate is never tuned to pass.

| gate | the number | the body and the source |
|---|---|---|
| G-LAKE-SHARE | lakes ≤ 4 % of the land; only where the budget fills a hollow | Earth: 3.7 % of the non-glaciated land (Verpoorter et al. 2014) |
| G-LAKE-COUNT | lakes wider than one node of order 10³, not 10⁴; sizes on a power law | HydroLAKES (Messager et al. 2016); Cael & Seekell 2017 |
| G-BASIN | every depression ends dry, partial or spilling by its water supply; the inventory balances (sea + lakes = the charter's water) | Barnes, Callaghan & Wickert 2021 |
| G-ICE | the ice covers about 10 % of the land on an Earth-like charter (about 30 % at a glacial maximum) | NSIDC; Egholm et al. 2009 |
| G-BUZZSAW | no peak stands more than about 1 500 m above its local snowline | Egholm et al. 2009 |
| G-CRATER | the crater count within an order of magnitude of 190 on an Earth-like charter; the airless moon unchanged | Earth Impact Database; Osinski et al. 2022 |
| G-GRID | the long-axis histogram of the lakes and valleys is flat against the grid's directions; Hyväluoma's rotation test scores near one at every angle | Hyväluoma 2017; Tarboton 1997 |
| G-HYPSO | the land's height distribution shows Earth's two humps and Earth's share above 1 000 m | Earth's hypsometric curve (the solve's own G-AGE integrals) |
| G-RIVER | every river reaches the sea or a dry basin; a valley's floor descends monotonically along its trunk | the receiver tree's own reading |
| G-LOOK | the owner's look on the three stands: the belt, the coast, a plain | the owner |

## B4. WHAT THIS DOES NOT CHANGE

The laws already ruled stand: T9 (no drawn physical number), the freeboard law (W8), the shore laws (W6,
W10), the rock map (W4/W5), the one generator on two hosts (SL10). The block store, the ocean and the
freeze keep their order after the arc. The coverage gate (HR5) is still owed for everything since the
last pass and runs when the owner's window is closed.

**Example.** After step 4 a pilot over the belt sees valleys that join into a river, the river reaching the
sea through a gorge, and hills between the valleys that are ridges, not ripples. After step 2 the snow lies
only on the range's top. After step 1 the plain has no lake, because the rain never filled its hollows; the
wet north has one lake per valley, up to its outlet.

## B5. THE HOME PLANET'S TILT STAYS; THE ICE GATE TESTS THE LAW, NOT THE WORLD (owner: *"Let's wait till 8e lands and then we can decide"*)

After B2 step 2 the ice covers 4.06 % of the home planet's land against Earth's ~10 %, and the cause is the
world's own tilt of 55°, a seed identity choice (T9): the polar summer is the planet's hottest place, so no
cap lasts the year. A hand-set tilt for the home planet would be a seam — one world edited by hand — and is
REFUSED. The world is what the seed made; only the laws are adjusted, for every world at once.

Therefore: (1) G-ICE moves to a unit test that hands the ice law an Earth-like charter (tilt 23.4°, Earth's
insolation) and demands about 10 % of the land under ice; the home planet's own share is a READING, not a
gate. (2) The decision whether to want caps on the home planet waits for 8e, whose two-column seasonal
balance (a continental interior with its own hotter summer and colder winter) may put winter ice on the
high interiors under a 55° tilt on its own. (3) If caps are wanted after 8e, the lawful road is the seed
search choosing another home by a tilt bound — a reset of every stand, berth and pin — never an edit.

**Example.** On this planet a pilot flying north from the belt meets long summers of melt and long dark
winters of frost, and never a year-round cap. On an Earth-tilted world the same flight meets the ice where
the summer stops melting it. Both are the one law reading two worlds.

## B6. THE PLAN OF 2026-09-24, THE REFERENCE AS THE VISUAL TARGET, AND THE LIVING STATUS FILE (owner: *"In general I agree with your proposals, but please make sure that visually we are moving towards this target picture"*)

Written after the owner flew the home planet again and named three faults: *"the land look like dunes everywhere"*,
*"shores are squared like teeth"*, *"water positions for lake and rivers is not believable"*. A read-only workflow
(`wf_1780e367-7e9`, nine agents, one skeptic per fault) traced all three to one root: the solve knows the ground only
on nodes 8 192 m apart, and under the node the ground is noise and the water is a whole node square. The findings,
with their lines of code, are in `docs/investigation/2026-09-24/terrain_believability_status.md`.

1. **THE PLAN, AGREED IN GENERAL.** Inside 8d, in this order: (1) measure first, with no change to the world, and
   add the census lines that can see the dunes and the teeth; (2) repair the lake budget — each hollow fed from its
   whole watershed, a full hollow's overflow passed on, the discharge re-accumulated after the final route, a small
   lake kept at pyramid level 1; (3) the survey's R2 — one eroded level at 1 024 m shipped in the artifact, with the
   height retargeting and the multi-scale breach, calibrated on Earth through Hack's law — and R4's second half, the
   noise only below the solved level; (4) one shoreline from one field on the R2 ground, the lake's edge under W6's
   law; (5) G-GRID again, and the D8 decision only if it is still red; (6) the lakes' outlets, the deltas, and R3;
   (7) G-LOOK. The numbers each step states (the level, the bytes, the version, the bake) are the recommendation the
   owner agreed to in general; a step that must depart from one asks first.
2. **THE REFERENCE PICTURE IS THE VISUAL TARGET.** Every step's report ends with: the three stands' pictures (the
   belt, the coast, a plain); one picture on a FOURTH stand framed like the reference (an eye ~400 m over its local
   ground near the belt's range, looking across valleys toward the range 30–60 km away, ~55° of view, a low sun
   across the view); the skyline numbers on that stand by the rule of `11_reference_trace.md`; and the reference
   checklist (§9 of the status file) brought up to date. A step that turns a gate green but moves that picture AWAY
   from the reference says so. The picture itself stays outside the repo (the repo is public and it is a photograph
   of a commercial game); `01_reference_target.md` §2 and `11_reference_trace.md` hold it as numbers.
3. **THE DRESSING IS REGISTERED, NOT FORGOTTEN** (owner: *"make sure that we don't forget about those"*). What the
   reference shows and this arc does not give — the snow on the tops, the ground's colour and the beach, the forest
   as a mass, the cliffs and mesas and bedded faces, the long far shadows, the water's look, the clouds — is entry
   D-TERRAIN-8 in `docs/design/DEFERRED.md`, each with the slice that owes it. They start after B1's word, as B1
   says; the far shadow's timing is still the owner's question (a depth cue that shows the shape, on the `perf`
   tree's side).
4. **THE LIVING STATUS FILE** (owner: *"Make sure that we update it with the changes we did, so next read will not
   mislead. We might also remove it after all is fixed and done"*). `docs/investigation/2026-09-24/
   terrain_believability_status.md` is updated IN THE SAME CHANGE as any work on its items: the state flipped, each
   moved number corrected, one line in its change log. When the code and the file disagree, the file is the defect.
   It is deleted when every step of item 1 is done and the owner gave G-LOOK; the rulings and DEFERRED keep the
   history.

**Example.** After step 3 a pilot on the reference stand looks across the belt and sees ranked ridges with valleys
that join, and the skyline count at 0.25° rises from zero toward the reference's 2.5–5.5 per 60°. The report shows
that picture beside the reference, the new numbers, and the checklist's rows that moved; the status file's plan row
3 turns ✅ with its commit.

### B6.5 THE OWNER'S TWO ANSWERS (2026-09-24)

1. **The bench is busy** (owner: *"No, it's testing at the moment"*). The `perf` tree measures now, so this tree
   runs no build, no test and no instrument until it is idle (one measuring bench). Step 1's instruments are
   WRITTEN meanwhile and built and run when the bench is free.
2. **The pictures are judged with long shadows** (owner: *"Ideally with long shadows"*). The far shadow moves out
   of the dressing's "after G-LOOK" into a PREREQUISITE of the judged pictures: the ground at 100–150 km casts its
   shadow kilometres long, because a shadow shows the shape and paints nothing over it. It is the `perf` tree's
   work (the drawing side). Until it lands, a picture is still taken at each step and is marked "no far shadow";
   the reference stand's picture is taken again when the shadow lands.

**Example.** At step 1 the reference stand's "before" picture shows the belt in soft light only, and its caption
says "no far shadow". When the far shadow lands, the same stand under the same low sun shows each ridge's shadow
across the next valley, and that picture becomes the "before" the owner judges.

**B6.5 AMENDED, the same day** (owner: *"We can go without long shadows for now"*). The far shadow is NOT a
prerequisite of the judged pictures. The owner judges the shape as it is drawn today, and each picture's caption still
says "no far shadow". The far shadow stays registered in D-TERRAIN-8 (the dressing), wanted, for the `perf` tree when it
has room; it is not dropped.

## B7. STEP 2'S TWO WORDS, AND TWO TRACKS (2026-09-24; owner: *"I agree with your 2 recommendations, if it will lead us to believable terrain. Agree with 2 tracks"*)

1. **An inland pocket is a closed basin, not the sea.** The census (step 1) found 148 pockets under the sea's level with
   no path to the ocean — 3.2 million km², the largest 1.35 million km² and 11.8 km deep — each drawn as sea at the
   sea's level. From step 2 on, each is a closed basin like any other: its water from its budget (a lake at its own
   level where the rain fills it, a partial lake or a dry basin where it does not), and the sea's level is solved over
   the CONNECTED ocean only. One law, no special case (T9).
2. **The discharge row carries the RUNOFF**, accumulated over the final receivers — the water that reaches a river,
   the budget's own water, and the row R2 seeds its rivers from. The rain would make a desert river as large as a wet
   valley's.
3. **Two tracks at once:** step 2 is built; R2's detailed design is written meanwhile (read-only work, no load on the
   bench), so step 3 starts from a reviewed design the day step 2 lands.

**Example.** A hollow at the foot of the belt's wet range, fed by the range's own receivers, fills to its sill and
spills a river toward the sea; a pocket 2 km under the sea's level in a dry interior stands as a salt pan with a small
lake at its bottom, at its own level, never as a square of ocean.

### B7 BUILT (2026-09-25; plan step 2; NOT committed — the owner's word owed)

`GENERATOR_VERSION` 20, `ARTIFACT_VERSION` 8 (`PROTO_MINOR` unchanged). The census lines are in
`docs/investigation/2026-09-24/step2_census_gen20.txt`; the living status file §2, §4, §6, §7 holds the detail.

1. **The inland pocket is a closed basin (item 1).** The ocean is the largest connected water under the sea's level
   (`land::ocean_mask`); the sea is solved over it alone at the first land, the freeboard, the running sea, the final sea
   and the lakes' fixed point (`land::sea_level_connected`); only the ocean seeds the flood, carries the sea's load and
   facies, and warms the climate's air. An inland dry column under the sea's level reads `SIDE_INLAND`, and the shore law
   leaves it alone. MEASURED: 0 pocket nodes carry the sea's bit (59 470 were drawn as sea); 236 pockets, 3.3 million
   km², by their budget DRY 181, PARTIAL 45, SPILLING 10; the sea 3 591 m (3 566 m).
2. **The discharge row carries the runoff (item 2)**, accumulated over the receivers of the last routing. MEASURED:
   W10-DISCHARGE-TREE 0 (1 304 002).
3. **The budget of W11 is Fill–Spill–Merge's** (B6 item 1 step 2): each hollow takes its whole watershed down the ground,
   and a full hollow's overflow runs on to the sibling, the parent's ring or the sea; nothing is lost (the books exact).
   MEASURED: lakes 3.51 % of the land (0.068 %), 3 883 patches (506), bodies DRY 9 599 / PARTIAL 1 549 / SPILLING 5 839
   (19 511 / 506 / 0). The small lake keeps its level at pyramid level 1: 0 lakes change at the rung 9 → 10 swap (427 of
   506), 0 lip columns (3 753).
4. **What it exposed, MEASURED, for the owner's word:** G-RIVER-DESCENT RED — 3 430 trunk steps rise inside filled
   hollows, because the shipped receivers follow the routing fill across a parent's dry ring while the budget pours the
   water into the sibling (proposal: receivers that follow the budget's water, before step 3); G-GRID worse, 1.484
   against 1.284 (1.306 outside the filled hollows: the new flats over the pockets lean on the grid); G-RUNG-HOLD RED,
   19 columns at 9 → 10 up to 6 090 m (plan risk R7, question 5); at the level swaps 14 → 15 and 15 → 16, 3 698 and 558
   lake columns fold away under the wet-majority rule of W15, one pixel each at the swap distance.
5. **The review of step 2 (2026-09-25; NOT committed):** a pocket's dry floor is its own coast-mask word (word 2), so no
   floor is lifted into a mesa at any rung — MEASURED G-POCKET-HELD 0 of 60 383 columns, G-RUNG-HOLD 5 columns at
   9 → 10 up to 731 m (was 19 up to 6 090 m); a far chunk waits for the coast mask; a floor under the sea's level is no
   beach. STILL FOR THE OWNER'S WORD: the discharge row carries to the sea the 1 607 km³/yr the budget holds
   (question 3 B), MEASURED by the census's new line ROW-OUT-OF-CLOSED-HOLLOWS.

**Example.** The hollow at the foot of the belt's wet range now fills from the range's own runoff and spills; the
largest pocket, 11.9 km under the sea's level, is a dry basin at its own depth by its budget, and from 450 km a one-node tarn
in a pass is still water at its own level.

## B8. AFTER STEP 2: THE EDGES BEFORE R2, THE RIVERS FOLLOW THE WATER, R2's BENCH FIRST (2026-09-25; the owner chose each recommended option)

Step 2's pictures (`docs/investigation/2026-09-24/pictures/*_step2.png`) show the lakes in the right amount, but each
small lake is a flat blue square one node (8 km) wide — the node-square edge (status file §6 T4) that step 2 made
visible by making the lakes exist. The owner's four answers:

1. **THE EDGES COME BEFORE R2** (amends B6's order, steps 3 and 4 change places): the next build step is ONE SHORELINE
   FROM ONE FIELD — the sea's shore and the lake's edge where the ground crosses the water's level, never a node square,
   the lake's level held by its dry neighbours (W6's owed law) — on today's ground. The law does not depend on which
   ground it reads; R2 later gives it the 1 km valleys, and the pictures are judged again then. Until R2 the edges
   follow the fine noise, so a shore may look dune-shaped: stated, accepted.
2. **THE RIVERS FOLLOW THE WATER** (plan question 3, choice B, and the receivers question; amends B7 item 2): the
   shipped receivers and the discharge row follow the budget's own water — a full hollow's river runs over its spill
   into the sibling (Fill–Spill–Merge's flow directions), and a closed body that never fills passes nothing on. BEFORE
   R2, because R2 seeds its rivers from them. Cures G-RIVER-DESCENT (3 430 rising steps at generator 20) and the 1 607
   km³/yr the row carries to the sea out of hollows the budget holds (ROW-OUT-OF-CLOSED-HOLLOWS).
3. **R2's SLICE 0 FIRST**: the measured bench (R1's loop as the control, one change at a time, every number read
   through the shipped kernel) and a HILLSHADE of the four stand tiles at the owner's 100–150 km view, for the owner's
   look, BEFORE any bake service. A planet's coarser ground stands until its bake is done; never a temporary ground
   (T3, `r2_design.md` §16).
4. **COMMIT STEP 2 NOW** as generator 20's checkpoint; the square lakes stay until the edge step.

**Example.** On the plain stand forty lakes stand as blue tiles on the dunes. After the edge step each one is the
water inside the ground's own hollow at the lake's level — a ragged outline that follows the ground — and the river
that leaves a full one crosses its lowest rim notch into the next hollow, never back across a dry floor. Then R2's
bench shows the owner the same ground eroded at 1 km, before anything bakes a planet.

### B8 item 2 BUILT (2026-09-25; plan step 2b; NOT committed — ★ STOPPED on the plan's own stop condition)

`GENERATOR_VERSION` 21, `ARTIFACT_VERSION` 9 (`PROTO_MINOR` unchanged). The census lines are in
`docs/investigation/2026-09-24/step2b_census.txt`; the living status file §2, §4, §7 W10 and W11, §11 item 10 hold the
detail.

1. **The shipped receivers follow the budget's water** (`lakes::water_tree`): the budget's descent on dry ground, the
   flat step across a spilling lake to its spill (Rho8's split, a named scatter, T9), the spill over its saddle into the
   side the budget pours into, and an END under a closed lake's water or at a dry hollow's pit. MEASURED:
   G-RIVER-DESCENT 0 (3 430).
2. **The row is the budget's own water** (`MacroSolve::follow_the_water`): the runoff over those receivers, less at
   each spill what its lake hands the air. MEASURED: the row into the sea equals the cascade's to the unit (3 851.69
   km³/yr); 0 of 2 571 closed hollows leak (4 544 of 5 322); every closed body's ends carry what it holds.
3. **To be exact the budget had to follow the ground** (the plan's questions 1 and 2, choice A): a full hollow's
   overflow takes the saddle's steepest open side and runs down the ground toward the sea into the lower hollow it
   reaches (Fill–Spill–Merge's own link). MEASURED: the tree over generator 20's own budget leaves the row 188.2 km³/yr
   short of the cascade's; with questions 1 and 2 alone (variant V3) the row is exact. Beside them, NOT for the row
   (corrected by the review, 2026-09-25): a flat is swept from its drains (question 3, choice A — for item 1's flat
   directions, and it closes 8 795 leaves of zero depth that held 462.7 km³/yr on flats that drain), and one law the
   plan did not name — a node at its hollow's spill height costs that hollow nothing.
4. **The solved ground did not move** (0 of 8 871 936 heights; the sea's metre, the ocean share and the identity's
   measured half unchanged); the water words, the facies and the coast mask moved.
5. ★ **THE STOP: G-LAKE-SHARE 4.828 %** against the 4 % ceiling (3.510 % at generator 20; the attribution 4.162 % →
   4.741 % → 4.828 % in status §7 W11). The owner's word is owed before the commit (status §11 item 10: A keep and rule
   on the ceiling, recommended; B the tree over generator 20's budget; C look for a missing law first; D questions 1
   and 2 without the flat sweep and the brim, 4.162 %, added by the review).
6. ★ **THE SECOND STOP, found by the review (2026-09-25): the plan's flat law is NOT met.** The directions over a filled
   flat and across a spilling lake lean on the lattice: G-GRID-VALLEYS-BY-CLASS the flats 1.470 and the spilling lakes
   1.553 against ~1.006, G-LAKE-WALK 14.07° against test T9's 12°, both RED (both were printed NO-BAND before the
   review). Like for like the flat sweep made G-GRID-VALLEYS worse (1.093 without it, 1.205 with it). The owner's word
   is owed with item 5 (status §11 item 11).

**Example.** The hollow at the foot of the belt's wet range fills and spills east: its river crosses the lake straight
to the notch, runs down into the dry sibling hollow and ends at that hollow's salt lake. The row at the notch is the
range's runoff less what the full lake hands the air, and nothing of it reaches the sea.

## B9. STEP 2b's TWO STOPS ANSWERED, AND THE COMMIT (2026-09-25; the owner chose each recommended option)

After step 2b's census, its review and its pictures (status §8b: the four stands as at step 2; two new stands show
faults hidden until step 2 — the second pocket's floor with regular bump rows and a straight wall, and the high lake
from 1 000 km drawn as stripes; the lake depths measured, the largest lake 75 m deep at its median):

1. **THE LAKE CEILING: KEEP STEP 2b AND JUDGE LATER** (status §11 item 10, choice A). All of step 2b stays; G-LAKE-SHARE
   stays RED at 4.828 % against ruling B3's 4 %. The owner judges whether 4.8 % reads too wet on the pictures AFTER the
   shoreline step (plan step 4), when the lakes are no longer node squares; the ceiling is read again then.
2. **THE FLAT DIRECTIONS: COMMIT NOW, CURE BEFORE R2** (status §11 item 11, a new choice between A and B). Step 2b is
   committed with G-GRID-VALLEYS-BY-CLASS (flats 1.470, spilling lakes 1.553) and G-LAKE-WALK (14.07°) RED. The cure
   (Barnes, Lehman & Mulla's two combined fields, or a target that does not collapse onto one nearest drain) lands
   BEFORE R2 carves any valley, so no R2 valley follows the lattice; it moves the budget, so G-LAKE-SHARE is read again
   with it.
3. **COMMIT STEP 2b** (generator 21, artifact 9) with its census, the lake depths, the seven pictures and the documents.

**Example.** A pilot 150 km over the plain sees the same square lakes as after step 2 — the shoreline step changes
that. Before R2 cuts the plain's valleys at 1 km, the water across a filled flat stops leaning on the lattice, so R2's
rivers leave a flat toward its real drain, never along a grid diagonal.

## B10. THE SHORELINE BENCH'S VERDICT, THE WASHBOARD, AND THE ORDER (2026-09-26; the owner chose each recommended option)

The shoreline bench (plan step 4 slice 0; status §8c; `docs/investigation/2026-09-25/shoreline_bench*`) measured the drawn
water of four rules on eight stands, with its self-checks green and no world change:
- today's rule walls 84–97 % of the shore pairs at rung 7, and draws 130 979 columns of the high lake as land (ties `s = l`);
- **O1** (the ground's own crossing, a coarser cell from the node-scale line) jumps 3–9 px at almost every swap — a W16 breach;
- **N1** (the node-scale side as one field) is steady from rung 0 to rung 9 (p99 ≤ 1.4 px), walls 0–2 % of the pairs and draws
  no false land — but at rung 3 it flattens the ground around every lake into a textureless disc with node-aligned edges, keeps a
  notched staircase on a steep coast, and, like every rule, jumps about 9 px at the far swaps 9 → 10 and 10 → 11;
- **THE WASHBOARD**: the lakes and valleys themselves follow the lattice's eight directions (chains of lakes on exact diagonals,
  parallel 45° ridges one node apart with bumps along their crests, the high lake's stripes) — D8's own bias on smooth ground
  (Fairfield & Leymarie 1991), which no shore rule cures and R2 would carve along.

The owner's four answers:
1. **ONE MORE BENCH ROUND FOR THE SHORE (N2)** before any kernel form: keep N1's steady line; keep the ground's walking-scale
   texture near the water (fade only what can carry a column across it, with a reach from the ground, never the node square);
   clamp the node words to a band around the water before the read (the steep coast's notches); solve the far swaps (the bench's
   slice 0b). No game code changes until the numbers and the pictures pass.
2. **MEASURE TWO CURES FOR THE WASHBOARD BEFORE R2**: (a) a seeded, repeatable spread of each node's drain direction between the
   two lattice neighbours that bracket its steepest descent (Rho8, Fairfield & Leymarie 1991 — a NAMED scatter under T9, one
   receiver a node; the earlier refusal "a random tie-break breaks SL10" does not hold for a seeded hash, which step 2b already
   uses on the flats), and (b) D∞ (Tarboton 1997 — a continuous direction split between two neighbours, no fitted number). Each is
   measured on the existing grid-bias instruments (Tarboton's cone, Hyväluoma's rotation, the fourfold amplitude, G-GRID) and on
   the bench's pictures before the owner chooses. The refused cures stay refused: MFD with a fitted weight (T9), a hexagonal
   mesh (a new world, SL5). Step 2c (the flats) is folded into this work.
3. **THE ORDER: THE WASHBOARD FIRST, THEN THE SHORE (N2)**, because the washboard's cure moves every lake and valley and the
   shore bench must judge the final ones; then both are built in the game, and ALL stands are flown and compared with BOTH
   reference frames (the owner, 2026-09-25: *"After those fixes please make sure that you've also checked all visuals"*).
4. **COMMIT THE BENCH** (an instrument; no world change).

**Example.** Over the plain a chain of ponds runs north-east, one node wide, straight as a ruler for two hundred kilometres. After
the washboard's cure the same water finds its own way down the plain, and the ponds lie where the ground's hollows are, not on
the lattice's diagonal; then N2 draws each pond's edge where its ground meets its water, with the ground's texture to the shore.

## B11. THE WASHBOARD IS THE DEPOSIT'S; A SLOPED BASIN FILL, MEASURED FIRST; D∞ WITH IT (2026-09-26; the owner chose each recommended option)

The washboard bench (status §8d; `docs/investigation/2026-09-26/washboard_bench/`), its copy of the solve proven exact, measured
B10's two routing cures and found the washboard's cause:
- seeded Rho8 helps nothing; **D∞ improves the valleys** (Tarboton's cone error four to six times smaller, G-GRID's valleys
  1.205 → 1.116); neither removes the 45° ridges;
- a stage trace of the second pocket's floor shows the ridges born in the FIRST erosion pass (the fine texture 25 m → 405 m)
  and growing to 1 004 m at exactly 45° by pass 40: **the DEPOSIT lays each pass's cut in one-node lines along the flat's
  straight receiver paths**, because it fills the first lake node the flux reaches up to its spill;
- a LEVEL basin fill (the hollow fills from its lowest nodes to one level) removes the ridges (21 m) but makes dead-flat plains
  that flood whole — one lake per basin, straight node-line edges, the largest lake 12 562 → 43 776 nodes, the share 5.0 %.

The owner's three answers:
1. **A SLOPED BASIN FILL, MEASURED FIRST**: the sediment builds out from where the rivers enter and the floor falls gently to the
   basin's lowest part, which alone keeps the water — its slope from a PUBLISHED law with a stated calibration (T9, no drawn
   number), built in the bench and shown on the same basin pictures before any world change. Ruling W7's "the cut is laid in the
   first hollow downstream" stands; only how the hollow takes it changes.
2. **D∞ IS ADOPTED FOR THE EROSION PASSES, IN THE SAME CHANGE AS THE DEPOSIT CURE** (the world moves once); the shipped river
   data keeps one receiver a node (the water's tree of step 2b).
3. **COMMIT THE WASHBOARD BENCH** (an instrument; no world change).

**Example.** From 150 km over the second pocket a pilot sees today rows of beaded ridges at 45°. After the cure its floor falls
gently from the streams at its rim to a lake in its lowest part, and the valleys above it run where the ground leads them, not
along the lattice's eight directions.

## B12. THE BASINS PARKED UNTIL AFTER R2; THE SHORE (N2) AND R2 NEXT (2026-09-26; the owner chose the recommended option)

The sloped fill (ruling B11) was measured (status §8d): Paola, Heller & Angevine 1992's fans with the skip bit keep the pocket
floor clean (13.6 m RMS, no 45° line), survive the next sweep (99.6 %) and halve the ground's grid facing (15.6 % → 7.8 %);
but the pictures barely change at rung 7, the lakes merge into giants (45 340 nodes; share 5.1–5.2 %), and two faults further
up show through: the sweep cuts with the RAIN's discharge while the fan law reads the RUNOFF (5 545 of 12 362 inlets brought
sediment and no water), and the solve makes closed pockets up to 11.9 km deep and 1.57 million km² that no Earth basin
resembles. The owner's two answers:

1. **PARK THE BASINS; DO THE SHORE (N2) AND R2 NEXT.** Today's deposit stays in the world for now; the washboard bench, the
   level fill and the fan law stay ready in `vd_bins::router_variants`. R2's design takes up WHICH WATER DRIVES THE CUT (plan
   question 4) and measures D∞ inside its own erosion (B11 item 2's adoption moves into R2's world change). The basins —
   the pocket depths, the fill, the lakes' extent — are taken up again after R2, on R2's field.
2. **COMMIT THE FAN MEASUREMENT** (an instrument; no world change).

**Example.** A pilot 150 km over the second pocket still sees today's 45° ridges until R2 lands; the next pictures she is shown
are the shore's (N2): the plain's lakes as round ponds with their ground's texture to the water, and the steep coast without
its notched staircase.

## B13. N2 IS THE SHORE; THE 30 m BAND KEPT; BUILD IT, THEN FLY (2026-09-26; the owner chose every recommended option)

The shore round N2 was run in the shoreline bench (status §8e; an instrument, no world change). N2 is N1's side and N1's
node-scale blend plus four measured changes: a FADE PER OCTAVE (each fine octave climbs from nought at the line over its own
reach, 15/8 × its RMS height over its RMS slope, measured over the sphere — 38 m for the 49 m wave, 20 km for the 25 km wave),
faded by EVERY nearby water through a distance that cannot jump; a 30 m BAND on the node words before the held read; and THE
SIDE HOLD (a side-dry column stands over the sea by W6's share of the sea's own field, relaxed by the sea's presence, and in full
where it carries the sea as its standing water). The bench found WHY N1 draws flat discs: the ridged fine octaves stand on a
positive mean of 571.8 m at share one, so the land by every water stands `m × 572` m over the ground the solve placed the water
against. MEASURED: the deciding number passes (1.40 px, p99 0.35 px, against N1's 8.9 px); the columns whose drawn water
disagrees with the side fall from N1's 768 to 7; no lake appears or flickers; no wall at rung 7 on the plain, the gentle coast and
the high lake; the ground keeps a slope of 0.017–0.080 within 1 km of the shore where N1 keeps 0.007–0.089 with flat discs.

The owner's four answers:
1. **KEEP THE 30 m BAND.** Its stated price: a steep coast's line sits midway between its wet and dry nodes, up to half a node
   seaward of where the node-scale ground meets the sea (drawn as land at the sea's level there), and a lake deeper than 30 m is
   drawn by its node's footprint (the plain at rung 9: 16 of N1's 20 lakes).
2. **ACCEPT THE FILLED TROUGHS UNTIL R2 AND R4.** Fading the long 12–25 km waves toward nought near the water also fills their
   troughs (p99 81–97 m over the raw ground at rung 7; a lowland 12 km from the gentle coast rises 190 m). R2's 1 km level
   resolves those waves, and R4 (the noise only under the solved level) removes the lift; then the fade shrinks by itself.
3. **BUILD N2, THEN FLY.** Step 4 is built: N2 as the integer shore law in the recipe, on the server and on the client (one
   generator, two hosts, no drift — SL10), re-measured by the bench against its f64 reference; then the flight of ALL stands
   against BOTH reference pictures. NARROW WATER at the far swaps (an inlet or a lake about one far column wide flickers under
   the majority fold) stays RED for slice 0b (the per-water fold with a crossing byte — new data, the SL6 question).
4. **COMMIT THE ROUND** (the bench's N2, the census, the 50 pictures, the status file, the deferred registry).

**Example.** A pilot lands on the gentle coast. Today she sees a blue square; under N1 a smooth grey plate 4 km wide on a
straight line; under N2 the ground's swells run down to a smooth beach, and the coast stays put as the hull climbs to 1 400 km.

## B14. THE BUILD'S FIRST FOUR QUESTIONS, ANSWERED ON MEASURED NUMBERS (2026-09-26)

Step 4's build design (`docs/investigation/2026-09-26/n2_build_design.md`, written and attacked by workflow
`wf_b476b3a6-7c8`; 29 review findings answered) found that the near rungs can draw N2 from the rows the client already
holds, and that from rung R₁ = 10 up the client holds no fine row. Its slice S0 measured the far data first (§10 of it).
The owner's four answers:

1. **SEND THE SHORE BAND (SL6: YES).** Once, with the planet's head: the height of every fine node within 30 m of a water
   it is read for, and every lake node's level. MEASURED: 202 431 band nodes, 0.588 MB as a delta-coded list, and 93 225
   lake nodes, 0.178 MB — about 0.77 MB in all (the coast mask that ships today is 2.2 MB). So every rung reads the same
   words, and the far swaps the owner saw measured are the swaps that ship.
2. **THE REACH IS A LAW, AND THE SPECTRUM'S CONFLICT IS REGISTERED.** Each fine octave's reach near water is
   `C_kind × its wavelength`, with two constants measured over unit octaves of the recipe's own noise: C_smooth =
   0.7723, C_ridged = 0.9107 (the law against the per-octave statistic: −3.1 % to +3.7 %; with the law every N2 verdict
   stands and the deciding number reads 1.459 px). THE CONFLICT: the spectrum states each fine octave as a sine at the
   angle of repose (`body.rs:50-66`: an RMS slope of 0.70), but the noise realizes 0.139 per axis at share one — about a
   fifth — so its reach is about three times the sine law's. The spectrum's own law bears on the dunes and goes to
   DEFERRED for R2 and 8e.
3. **SEND THE FAR FOLD'S COUNTS TOO** (not the recommended option; the owner prefers no empty far globe). MEASURED: 111 089
   mixed node cells on the home planet; deriving them would leave a far globe without coasts for about 3 s on two workers;
   shipping their counts costs 0.636 MB more with the head (three 2-byte counts a mixed cell, and the level word the one
   naming rule needs). W15.1 item 5 ("the counts are derived and never shipped") is AMENDED for the samples' counts.
4. **KEEP THE POCKET EXEMPTION AS A STATED RULE.** A POCKET-word column is exempt from the sea's side hold, and the
   standing water's floor applies where the sea governs. MEASURED: on the home planet it changes no line (no pocket lake
   stands within three nodes of the sea); the variant that relaxes the floor by the sea's presence is REFUTED (at rungs
   10–12 it put the sea over 84 / 20 / 1 dry columns on the steep coast). N2's pull on the second pocket's floor (up to
   3.3 km near its lakes) is the 30 m band's price, accepted in B13; the pictures show cleaner lake outlines than N1's.

**Example.** A pilot climbs out of the gentle coast to 1 400 km. Under this ruling her client holds, beside the coast mask,
0.77 MB of shore heights and lake levels and 0.64 MB of far-fold counts, all sent with the planet's head: at 704 km the
coast does not move, and the far globe shows its coasts the moment the head's parts land.

**CORRECTION OF TWO MEASURED SIZES (2026-09-26, after this ruling; S0 item 5; the owner's re-confirmation asked).** The
ruling's numbers were measured by S0's first instrument, and two of them were low. (1) The band's rule left out every node
wet for a water and one metre (or less) under its level: its word is `W − 1`, not the band's edge. The one definition
(`shore_rules::band_needs`) holds 217 742 band nodes, **0.631 MB** (was 202 431, 0.588 MB); with the lake levels about
**0.81 MB** (was 0.77). The bench proves the missing nodes mattered: under the first rule N2 draws another far column in
1 466–10 476 of 1 397 760 columns per window. (2) The far counts' shipped unit is the NODE SQUARE (a rung-13 column holds a
quarter of each of four node cells), not the node cell: 192 271 squares, **1.100 MB** (was 111 089 cells, 0.636 MB). With
the head the planet ships about 1.91 MB beside the 2.2 MB mask.

## B15. S0's LAST QUESTIONS, ANSWERED ON MEASURED NUMBERS (2026-09-26)

Slice S0 of step 4's build design measured items 4, 5 and 6 (`docs/investigation/2026-09-26/n2_build_design.md` §10): the
one naming rule, the far windows at rungs 13–18 under the sample count pyramid, and the cube's seam and corner. The owner's
four answers:

1. **CURE THE FAR LAKE FLICKER FIRST** (Q7; NOT the recommended option). MEASURED: the one naming rule changes nothing at
   rungs 8–13 (0 of 16 748 census lines; the two rules name the same water on all 10 524 872 folded columns), and at rungs
   13–18 it keeps the water's area steadier than today's rule — but a big lake's ragged edge flickers in one-column fragments
   (LAKE-FLICKER at rung 14: 260 of 693 bodies against today's 53 of 714). Before S1, the bench measures a fold that does not
   flicker on nested footprints; the one naming rule is not built until then.
2. **BOTH FAR CURES JOIN N2** (Q13, Q14). The WET TIE: a column whose side is wet stands at least one length unit under its
   water (from rung 14 a column's centre is its node cell's middle, where a straight coast reads exactly nought, and a sea
   column 1 067 m deep was drawn as dry land at the sea's level). The LONE HOLD: a column with no water in its own block
   whose side is dry stands over its standing water by `k × band`, the default rule's own slot. MEASURED with both: 0–1
   mismatched columns at every far rung, WATER-STEP 0, 2 of 16 804 near lines moved (one a cure).
3. **B14 ITEMS 1 AND 3 STAND AT THE CORRECTED SIZES**: the shore band with the lake levels about 0.81 MB, the far counts per
   NODE SQUARE 1.10 MB; about 1.91 MB with the planet's head, beside the 2.2 MB coast mask.
4. **THE SMALLER QUESTIONS ACCEPTED AS RECOMMENDED**: Q4 (the three re-worded ruling items: a side is the held field's
   sign; a far cell's side is its samples' wet share; rungs 8–13 fold samples), Q5 (k = ¼, K = 4), Q6 (F = R₁ − 3), Q8
   (no side data: the ground's own sign), Q9 (the beach: today's rule on N2's governing water), Q10 (one switch at every
   rung after the band ships), Q12 (the corner phantom rule until the corner blend; MEASURED: ONE cube corner of the home
   planet is coastal).

**Example.** A pilot climbs over the high lakes at 5 882 m. Under the one naming rule a piece of the lake's edge shows at
rung 14, hides at rung 15 and shows again at rung 16 (64 %, 40 % and 59 % of its columns wet). Under this ruling that edge
is cured on the bench first, and only a fold that holds the edge still across the far swaps goes into the build.

## B16. NO FLICKER AND NO SHAPE CHANGE BETWEEN RUNGS — AT ALL (2026-09-26)

Asked to choose among three measured cures of the far lake flicker (the box, the tent, no lone column; the build design
§10 "B15 ITEM 1"), the owner answered: *"We need seamless experience - no flicker at all please. We need to find the best
solution for it. No flicker or changing of the shapes between rungs at all"*.

1. **NONE OF THE THREE FOLDS IS TAKEN.** Each one decides a far column's water by a threshold on counts, and a threshold
   on nested footprints lets a small feature change at a swap: the box lets one-column fragments show, hide and show; the
   tent and the lone rule remove the fragments but make water vanish or appear at a swap where every finer column agreed.
2. **THE BAR IS W16 IN FULL:** at every swap no flicker and no change of the water's or the land's shape. Find THE BEST
   SOLUTION — the fold alone may not be the place — measure it on the bench against that bar, and bring it to the owner
   before S1.

**Example.** A pilot climbs over the high lakes from 7 500 km to 60 000 km. Under this ruling the lakes' edges do not
shimmer at any of the four swaps on the way, and no lake changes its outline when the ring behind it swaps.

## B17. THE SKIN'S SHADER CHOOSES ITS OWN LEVEL; THE RIM IS SIZED AT 86.4° AND JUDGED IN FLIGHT (2026-09-27)

Asked on slice K0's numbers (`docs/investigation/2026-09-26/far_water_seamless_design.md` §9; the censuses and panels
beside it), the owner answered four questions:

1. **Q9 — THE SHADER CHOOSES THE SKIN'S LEVEL ITSELF** (owner: "Shader's own level"). The skin's shader reads each probe at
   the level of P_max / η — the Vulkan specification's sketch, η the footprint's ratio capped at 16 — and takes its own
   probes (N = ⌈η⌉ trilinear reads at an explicit level), with the design's half-cell windows (a 22-texel margin, five
   levels). MEASURED: all 268 front lines and both climbs at 0.000 R8 steps; 17–79 MB of windows per stand over the
   client's own chunk set, plus an 11.3 MB far page; the same picture on every GPU. The GPU's own anisotropic filter is
   NOT used for the skin: its level rule is the vendor's, and under the GL extension's sketch the same windows pulse up to
   54 steps at the swaps (the quarter-cell cure costs 3.6 times the memory).
2. **Q8 — THE RIM IS SIZED FOR θ_rim = 86.4° NOW AND JUDGED IN THE FLIGHT** (owner: "86.4° now, judge in flight"). The
   margins stay the design's. Steps of up to 81 at a front can show in the last rows of a low pilot's skyline (88°–89°).
   Wider margins come only if the flight shows the rim (MEASURED prices at the high lake: 88° at twice the margin,
   122 MB; 89° at four times, 277 MB; nothing closes 90°).
3. **Q1–Q7 STAY OPEN** (owner: "Discuss some first"): the owner discusses some of them before answering.
4. **K0 IS COMMITTED** (owner: "Commit it").

**Example.** A pilot 150 km over the high lakes looks across the chain of small lakes. The skin's shader chooses each
probe's level itself, so a GPU from any vendor draws the same colours, and the lakes' windows cost about 79 MB. The pilot
drops to 20 km and looks at the skyline: in its last rows a faint line can show where the 9 → 10 ring meets the next ring;
the flight decides whether the margins grow.

## B18. THE LID AND ITS DRY WORD, THE NEAR SLIDES, THE HAND-OVER, SLICE 0b AND THE RAMP (2026-09-27)

The owner first asked for plain explanations (*"Q2 - I don't want anything, that will not be believable experience -
when we will have long shadows all flat will not cast anything. So I'd have heights at any rung"*; *"Q3 - don't
understand what that means"*; *"Q4 - … will it be more believable experience?"*; *"Q5 - no jumps or flicker between
rungs"*; *"Q6 - only if that will not hurt realistic experience"*; *"Q7 - why we have performance degradation?"*). The
answers were MEASURED where a number was owed (LID-RELIEF, the design §9.6), and the owner then ruled:

1. **Q2 — THE LID, YES.** From rung 14 a far column's height is the mean of what a pilot sees over it. It IS a height at
   every rung: MEASURED on the four stands, a dry column keeps its own ground (within 6 m at rungs 16–18; where rungs
   14–15 differ by up to 697 m it is today's rule that moves a dry column near a lake off its ground), and the relief —
   the mean height step between neighbouring columns, which the light and the far shadows read — is today's within
   1–3 % at every far rung. Only a column that is part water and part land stands between the two instead of jumping.
2. **Q3 — THE DRY WORD SHIPS (SL6 yes).** Each part-wet level-1 node's dry-node mean height, 25 053 numbers, 48.9 KB,
   with the planet's head in the band's arm: the lid stands on the land's own height at a coast (without it: 47 m
   typical, 1 750 m at the worst node).
3. **Q4 — R2 NOW; THE SLIDES JUDGED IN THE FLIGHT.** A near shore slides with its ground across each band (at most
   1.46 px for the sea, 3.29 and 4.79 px for lakes) instead of popping at the front; the exact nested line (design B)
   is designed only if the flight shows the slides.
4. **Q5 — THE HAND-OVER BY THE PIXEL'S SIZE, YES** (the owner's condition: no jump or flicker between rungs — met: no
   rung decides it; MEASURED a p99 change of 13–19 % over the whole 56–111 km band, gradual).
5. **Q6 — SLICE 0b RETIRES** (the owner's condition: no loss of realism — met: the skin draws narrow water by its share
   at every distance, AREA-NEST exactly 0 at every far swap); B13 item 3's crossing-byte question is withdrawn.
6. **Q7 — THE ARRIVAL RAMP IS 0.5 s.** A late chunk (streaming: at 150 km over the plain the client wants 3 846 chunks,
   a rung-9 chunk takes a median of 11 ms on one thread) enters on its stand-in's state and rises into place over half
   a second.
7. **Q1 — THE FAR LOOK, YES** (asked last, on the globes and the climb strip): past 111 km a coast is a soft edge about
   one pixel wide, and water thinner than a pixel is a pale tint that follows the pixel's size. Design D is ruled whole;
   NEXT: slice R1 (the renderer's own pops) on the owner's word.

**Example.** A pilot 20 000 km over the steep coast sees the far mountains at their heights, so their long shadows fall
as the ground's own steps say; the coast's columns blend the sea and the land at their true heights; and when the pilot
dives, each late chunk rises into place over half a second instead of jumping.

## B19. THE WALK ON THE SOLVED GROUND: THE ARTIFACT DELIVERY, THE STAND, THE BERTH'S FACING AND THE WINDOW FRAME'S PARTS (2026-09-27)

The owner's order was *"The walk's band gap first"*, then R2. The walk's gap was the world's first solves landing in the
moving-eye gate's legs (DEFERRED "THE WALK'S BAND GOES INCOMPLETE AGAIN"), and the cure found four more defects. Each
answer below is the owner's choice between measured options:

1. **THE GATEWAY'S ARTIFACT DELIVERY IS FIXED NOW** (owner: "Fix now"): one byte budget a beat per client, a re-drive after
   a shed send, and a session forgets a realm's artifact records when its scene delta removes the realm.
2. **THE GATE SOLVES THE HOME PLANET ITSELF** (owner: "Solve in the test") and seats every stand and the hull's clearance
   on the solved ground.
3. **THE STAND** (owner: "Near equator, star 35°", then *"Move the stand to a 15° star first"*): the walkable day-side
   land on the circle where the star stands 15° up.
4. **A BERTH STATES ITS FACING** (owner: "Berths get a facing"; the commit after the full gate passes): the attitude the
   parent parked its child in, an optional stored field.
5. **A TICK'S PICTURE IS BUILT ONLY FROM COMPLETE FRAMES** (owner: "Complete frames only"): the far planets blinked out of
   the picture because the gateway built a tick's picture from the first part of a two-part window frame.
6. **SL6 YES — THE WINDOW FRAME'S PARTS** (owner: "New trailing arm"): *"A new ShardToGateway arm at index 17: the same
   window frame plus its part number and part count; minor 35, the floor stays 34 (additive). The shard sends the new
   arm; the gateway still reads the old arm as a whole one-part frame. The gateway builds a tick's picture only from a
   stamp whose parts are all here."* Built as `ShardToGateway::WindowFramePart`; the window frame has its own header
   budget (MEASURED: the older frame's widest header was 187 bytes against the 184 it was cut under; the part's is 197).

**Example.** A walker on the home planet stands still and looks up. The star system ships its nine planets in two parts
each tick, and the three largest planets ride the second. When that part is late, the gateway keeps the last whole
tick's picture, so the three planets stay in the sky and the client never forgets their artifacts.

## B20. THE FIRST LOOK IN THE WINDOW: THE COAST FIRST, AND HALF THE CORES (2026-09-27)

The owner looked in the window at the 15° stand and said: *"The quality and speed is quite terrible at the moment"*, and
*"I just moved the observer — I haven't even fly in the ship fast"*. MEASURED against the solved ground at the positions of
the owner's two pictures: the observer stood 104 m over the sea near the coast, the camera 117–135 m over it (the observer
keeps the radius it started at; nothing holds it to the ground yet). From there the coast drew a hole between the water
and the land (the sky under the land), the skirts as dark walls with holes, and the land's undersides; a full press of W
moved the observer at up to about 200 m/s (124 m/s measured over 5 s); the window built its ground on 3 workers of 14
cores. No gate had looked at a coast from over the sea. The owner ruled:

1. **THE COAST FIRST** (owner: "The coast first"): first a gate that stands about 100 m over the sea and looks at the coast,
   and that FAILS on today's picture; then the hole and the walls are cured until it passes; then the owner looks again in
   the window. The observer's walk on the drawn ground comes after.
2. **THE TERRAIN'S SHARE IS HALF THE CORES** (owner: "Half: 7 of 14"; amends F6's quarter): `worker_share` takes half of
   the cores, never fewer than two — seven on the owner's Mac, four on an eight-core machine.

**Example.** A walker at the stand presses W and drifts out over the bay, 100 m over the water. Today the coast behind
the water shows the sky under the land and dark walls; the new gate stands exactly there and counts those pixels, and
the owner looks again only when it reads zero.

## B21. STOP THE PATCHES: DESIGN THE ONE-VOLUME MODEL FIRST (2026-09-27)

After the first look and the measured 208 m coast wall (B20), the owner said: *"I wonder how all that will work when we
will edit the terrain using different tools? Even today without any editing we have so many issues."* and *"I feel that
you don't build a generic solution, but some parts that you try to fit together."* The answer given: yes — the ground and
the water come from several separate sources today (the 8 km solve, the fine octaves per column, the per-distance copies
that are means, the sea and lake levels with a sea/land word per 8 km node), and each special rule (the quarter hold,
the side words, the band, the three sheet cuts, the far skin and lid) moves a disagreement instead of removing it; an
edit near water would have to satisfy every one of them. The owner asked: *"for the one-volume model - what exactly
that means? Can we generate terrain, but then 'fill' with water, or air, or other substances? And don't try to
connect"*, and ruled:

1. **STOP ADDING TERRAIN RULES; N2 IS NOT BUILT** (B13's build is parked, not retired, until the design below is decided).
2. **DESIGN THE ONE-VOLUME MODEL FIRST:** one volume of cells per body, each cell a material (rock kinds, sand, soil,
   water, air, vacuum, ice, lava, gas, later blocks) with a fill amount for smooth surfaces; generation in passes — the
   SOLID pass, then the FILL pass (the sea, each lake to its level, air or vacuum, other substances); edits change the
   same cells (the one-hop diff, SL10; live water, W2); every distance is a copy made from the same volume by one rule; a
   shore is where water cells touch ground cells. "Don't try to connect" is read as: do not fit the new model onto
   today's special shore and water rules; an existing part stays only if it fits unchanged.
3. **THE METHOD:** a multi-agent design with adversarial reviews (owner: "Multi-agent with reviews"; workflow
   `wf_a9730eb2-4b9`: three readers, three competing designs — procedural first, stored truth first, learned from shipped
   games — two adversarial reviewers, one final document, `docs/investigation/2026-09-27/one_volume_design.md`). The far
   coast question (exact agreement at every distance against a small smooth change) goes to the owner with a price on
   each side.

**Example.** A player digs a trench from the sea into the land. Today the land's 8 km node keeps its LAND word, the water
sheet is drawn from the generator's water, and the shore law lifts or sinks the dug ground — no water in the trench. In
the one-volume model the dug cells become empty, the fill rule runs again on them, the shard moves water in, and a pilot
50 km up sees a thin line of water because the far copy is made from the same cells.

## B22. THE ONE-VOLUME DESIGN'S ANSWERS AND THE NEW ORDER OF WORK (2026-09-28)

The design (`docs/investigation/2026-09-27/one_volume_design.md`, workflows `wf_a9730eb2-4b9` and `wf_3932de59-28b`)
went to the owner with its questions. The owner added four requirements while it ran — *"please make sure that we are
extremely performant!!!"*, *"We can comment out all current special shores and sea models"*, *"while performant we should
not build seams. Also there should not be jumps or flicker between rungs"*, *"we SHOULD NOT break ground laws and rules of
course"* — and then ruled, after a discussion of the design and the approach (*"my current machine is very performant,
and even today the game is slow ... we need to work on optimisations"*; *"should we disable the old water algos, work
on the terrain (with biomes), fully believable, optimised, and only then work on the filling, as in theory those 2 are
separate things now and hardly affect each other?"*):

1. **THE ORDER OF WORK** (owner: "Confirm the order"; supersedes B20 item 1's "the coast first"):
   1. switch off the old water and shore rules (the world changes once: the coast walls go, the dry sea floor shows);
   2. SPEED — the builder and the main thread, no world change; 60 frames a second at FULL SCREEN, no stall;
   3. THE GROUND with biomes: believable (the finer erosion level, the valleys, the dunes, the cliffs), fast, and with
      no flicker at any distance; judged in the window against the reference picture;
   4. THE WATER FILL: the one-volume water (design option (b)), no flicker at any distance;
   5. THE EDIT SYSTEM as its own step ("it's not only about the terrain edit").
   The planet's water CALCULATION (the solve's rivers, sea level and lakes, which shape the ground) stays in the ground
   work; only the DRAWING of water is off until step 4.
2. **WHILE THE WATER IS OFF, NO WATER IS DRAWN AT ALL** (owner: "No water at all"): the dry sea floor shows (the sea is
   78 % of the home planet); coasts are judged after step 4.
3. **THE FRAME TARGET: 60 FRAMES A SECOND AT FULL SCREEN** (3 456 × 2 234; owner: "60 at full screen"), not at today's
   window size.
4. **THE DESIGN'S QUESTIONS:** Q1 THE FAR COAST — option (b), exact from about 450 km out and smooth nearer; Q2 — MEASURE
   the smaller hand-over, with the goal *"no flickers at ANY distance"*; Q3 still water in hollows and caves — ACCEPTED;
   Q4 dug holes under W2 — ACCEPTED; Q5 the small hills' average — DECIDED IN THE GROUND STEP (the owner: *"We will need
   to work on the hills and terrain again, so it might change again"*; the zero-average law was recommended); Q6 the new
   data — ACCEPTED; Q7 — the trench waits for the edit system, which is its own step. Q8–Q23 stand at their
   recommendations as defaults, each asked again with its numbers when it is due.

**Example.** A pilot flies over the home planet after step 1: the belt's hills stand as before, the old coast walls are
gone, and where the sea was the dry sea floor falls away into deep basins; no water is drawn anywhere until step 4 fills
every open cell under its water's level.

## B23. NO CAPS, THE THIRD REFERENCE PICTURE, AND LAWS THAT HOLD ON EVERY BODY (2026-09-28)

After the plan for step 3 (the ground: the small hills' average, the flat directions, the finer eroded level R2, the
1–5 km valleys R3, the biomes, the cliffs, the owner's look) the owner said: *"Ideally we don't do any caps and see
what's happening, this is the reference [a picture] We need it very believable, but fully generated, not custom built,
as all those laws should be applied to other planets and moons"*. Read as:

1. **NO CAPS: THE LAWS DECIDE, AND WE LOOK.** Nothing limits what the laws produce in order to reach a look.
   - The gates' bands (B3: G-LAKE-SHARE's 4 %, G-ICE's ~10 %, G-CRATER's ~190, G-BUZZSAW's 1 500 m) become READINGS that
     every step prints. A reading outside its band is reported, and it never stops a step by itself.
   - Every clamp, ceiling and floor inside an operator (for example R2's carve ceiling and its clamped stream power, the
     placeholder roughness) is listed by the ground step's design. Each one goes, or the law it stood in for replaces it
     (T9: a band that stands in for a missing law is a defect).
   - A limit that IS a law stays, named with its law and its calibration body: the angle of repose, the height that a
     crust can hold under its gravity, the stability bound of a time step.
   - The polar and snow caps come only from the climate law (B5); nobody sets a cap by hand.
   - The judge is the owner's look (G-LOOK) on the pictures and in the window.
2. **THE THIRD REFERENCE PICTURE.** It is kept outside the public repo like the first two
   (`/Users/maxim/Downloads/Everything-we-Know-About-Crimson-Desert-Featured.webp`, a photograph of a commercial game) and
   described in words in the living status file §9.
3. **FULLY GENERATED, NOT CUSTOM BUILT.** Every landform comes from the generator's laws, from the seed and the body's
   charter. Nothing is placed by hand, and nothing is tuned for one planet. The same laws make every planet and moon, so
   each ground step is judged on the home planet AND on other real bodies of THE world (another planet, a moon), never on a
   test-only variant (SL5). The towns, castles and fields in the picture are not terrain: players build them.

**Example.** Nobody models the picture's red rock towers. A layered sandstone with a hard cap over soft beds erodes into
mesas, buttes and pillars by the same law that rounds a granite hill. On an airless moon the same code makes no towers,
because no water or wind cuts its rock, and its craters stay sharp.

## B24. BUILD THE TEMPORAL PATH (2026-09-29)

The full-screen frame on the GPU's own clock is 32.25 ms on foot, and it is paid per pixel (DEFERRED "THE SPEED STEP").
The owner asked whether one-pass MSAA suits a Star-Citizen-like game ("everything will be way more complex, with
constructions, clouds, weather, hundreds of players"), took the answer (no: temporal reconstruction is the foundation),
chose *"Design the temporal path"*, asked whether the CPU cores can help and whether weather, clouds, water and waves need
the path (answered: the CPU helps in its own lane — deciding what the GPU must not draw, building, simulating — and those
features enter through the design's contract, §4.6), and then ruled: *"Ok, let's build temporal pass now."* Read as:

1. **D1 YES: BUILD THE TEMPORAL PATH** by `docs/investigation/2026-09-28/temporal_path_design.md`. MSAA stays the default
   until the owner's edge look (D5); the retirement of MSAA is D14.
2. **D2, D3 AND D4 AS THE DESIGN RECOMMENDS** (the owner read them with their recommendations and gave the word to build;
   each stays open to the owner's change): the order T0 (measure, no pixel change) → T1 (the motion) → T2 (the first
   picture, at the sizes that ship) → T3 (the one geometry pass, only after D5 = yes); our own reconstruction on FSR 2.2's
   published structure (MIT), which runs on every GPU, with Apple's scaler only as a later challenger and only on D12
   (its new library); the ground in one pass that writes its surface, its depth and its motion, at T3.
3. **EVERY LOOK STAYS THE OWNER'S** (D5–D16), each judged on pictures at its slice; a window opens only with the owner's
   word at that moment.

**Example.** A pilot on foot sees no change after T0 and T1: T0 adds the clocks and the meters, T1 gives every drawn thing
its motion behind a switch. The first picture change comes at T2, where the owner compares the rebuilt horizon at full,
two-thirds and half size against today's MSAA edge before anything larger is built.

## B25. THE AIR RESTS ON THE SEA AND REACHES EVERY GROUND (2026-09-30)

The owner flew the hull low over the dry sea floor and saw the haze vanish (*"something is wrong with the athmosphere
level … Not sure if it's normal behaviour"*). MEASURED (2026-09-30, headless, `examples/air_ground_stand.rs`): the air
model's ground was one sphere at the ladder's datum; the solve's sea stands 3 591 m over it and the dry sea floor reaches
8 276 m under it (7.7 km under the sea only 20 km from the owner's stand). An eye under that sphere was lifted onto it,
and every ray under the eye's level ended there: at 2 135 m under the sphere the picture showed a hard line at the eye's
level, the ground over it hazed (RGB 71, 65, 68) and the ground under it bare (62, 50, 36); 2 002 m over the sphere on the
same line of sight the haze was even. The temporal path on and off gave the same numbers. Two more defects of the same law
were measured: the air's words held at the datum, so over the sea and the owner's coast the blue air was 61 % and the haze
3 % of the charter's words; and the haze's scattering and absorption were swapped (Bevy 0.18.1's own Earth medium swaps
them; Bevy 0.16.1's `Atmosphere::EARTH` and Bruneton's calibration scatter 3.996 parts in 4.440). The owner approved all
four laws and chose to build them before the rest of T2:

1. **THE AIR RESTS ON THE SEA.** The charter's surface words (its pressure is the air's weight, calibrated on Earth's at
   its sea level) hold at the SEA LEVEL on a body with a sea — the level the owning realm states in its charter — and at
   the ladder's datum on a dry body.
2. **THE AIR REACHES EVERY GROUND.** No eye and no drawn ground is ever under the air. The molecules grow denser lower
   down by the pressure law, with no cap; under the sea level the haze keeps its sea-level value (the haze is the ledgered
   placeholder, and its source law is 8c/8e/8o's).
3. **THE PLANET'S SHADOW IN THE AIR IS THE SEA'S HORIZON:** the air over the coast goes dark when the sun sets behind the
   sea (before, the sphere 3.6 km lower kept it lit until the sun stood 1.9° under the sea's horizon).
4. **THE HAZE SCATTERS** as the published calibration says: nine tenths of its extinction scatters, one tenth absorbs.

**BUILT AS (2026-09-30):** the law (`vd_client::sky`) puts the air's ground sphere at the charter's sea (laws 1 and 3 in
one number) and states the air under it; the vendored air (`vendor/bevy_pbr/PATCH.md`, the sixth change) marches each
pixel from the TRUE eye to its drawn ground, under the sphere where the ground stands there, with the molecules grown by
the pressure law and the haze held; a pixel's SKY ray also runs under the sphere and ends only where it leaves the air or
at the FLOOR (the datum less the body's relief bound: no ground stands lower). MEASURED on the way: a sky ray still ended
at the sea's sphere drew that sphere's plain ground between the sea's horizon and the far dry floor's (0.3° to 2.8° under
the eye's level at the owner's stand), a dark band from brightness 128 down to 99; with the sky ray through the air the
rows run 128.5 → 126.5 → 126.7 from the sky into the far floor, and the two drawing paths agree within 0.2 levels. Law 2's first wording moved the model's ground sphere down to the ladder's floor; it
was not built so. MEASURED: the home planet's ladder floor stands 262 144 m under the datum (one whole top-rung cell), where
the pressure law gives the air `e^37` times the sea level's density — no table holds it. A sphere at the LOWEST GROUND
instead (the finest node, 11 867 m under the sea) would put air inside the rock into the engine's light tables, with an
optical depth of 0.43 (green) and 1.04 (blue) between the sea level and that sphere, and that air would light the sky
from below. UNMEASURED: neither form was drawn.

**Example.** The hull hangs 2 km over the dry sea floor, 20 km off the owner's coast. Before: a hard line at the eye's
level, bare ground under it. After: the far floor and the rising coast take the haze of every metre of air between, and
the coast's air is the charter's own, so ridges 50 km off wear a pale veil.

## B26. NO TERM GROWS UNDER THE SEA'S LEVEL (2026-09-30)

The owner, from 7 800 km over the home planet with the water off (B22), the dry sea floors washed pale: *"That how it looks
from above - the athmosphere in low places might destroy the whole look. Can we not increse dencity below the sea
level?"* — this AMENDS B25 law 2: under the sea level EVERY term of the air HOLDS its sea-level value (the molecules no
longer grow by the pressure law; the haze held already). Laws 1, 3 and 4 and law 2's reach (no eye and no drawn ground is
under the air) stand.

**BUILT AS (2026-09-30):** the law's growing coefficient (`vd_client::sky::Below::scattering_per_m`) is nought; the
vendored march keeps its form (the sixth change states the coefficient the game gives).

**MEASURED (the same pose and light, 7 793 km over the ground, headless):** the basins moved 0–5 levels (one basin
(102, 112, 136) → (99, 107, 131), another unchanged), the land not at all — the basins STAY pale, because a dry basin 7 km
deep holds about as much air as the whole column over the sea level even at the sea level's density (the molecules'
optical depth about 0.09 under the sea against about 0.1 over it, the haze's about 0.03 against 0.005), so from orbit a
basin looks through about twice the air the land does. The planned cure is the water fill (B22 step 4): the basins hold
water, and the air ends on the sea's surface.

**Example.** The pilot hangs 7 800 km over the dry ocean east of the dunes: the basin's floor is a little less blue than
before, still paler than the tan land beside it, until the water fill puts the sea back.

## B27. THE EYE'S RULE IS THE SEAM LAW; THE WALK'S STEPS AND THE CRACK FIRST (2026-10-01)

The owner, on the eye's reading of the four-frame flight (DEFERRED, the T2 block): *"Yes, as it stands"* — and for what
comes next: *"1,2 first please, then rest of T2 gates"*.

1. **THE EYE'S RULE IS THE SEAM LAW of the flight gate, AS IT STANDS** (`vd_client_harness::eye`): the DISPLAY picture,
   read under the engine's screen dither; a pop is the JUMP between two still sides of a step (four frames a pair, the
   step the middle two); a compact pop counts beyond the eight-bit rounding as a PATCH, a faint wide pop as a WINDOW at
   least a degree wide; judged against Blackwell's thresholds as Crumey fitted them, at the natural seat (the picture
   fills the camera's 45° on the eye), on the reference display (white 200 cd/m², black 0.2 cd/m²), SEEN at level one.
   Every flight leg — the walk, 240 m/s, 528 m/s, the turn — must hold NO pop the eye sees; the landing (the login,
   which may hide behind a loading screen) is REPORTED. The level rule (one hundredth of a border's pixels plus one a
   pair past the floor) retires as a law; its numbers stay as readings.
2. **THE ORDER:** (1) the walk's stepping eye (at 1.4 m/s the drawn eye stands still for up to 5 ticks, then moves
   4–7 cm at once) and (2) the flickering crack (a single dark pixel on the ground for a frame or two) — each measured
   to its cause, then cured; THEN the rest of T2's gates.

**Example.** The hull flies at 240 m/s over the dunes and a rung-2 band under it steps two levels brighter and stays: a
patch of 0.15 square degrees at 3 % on a 40 cd/m² field, level ten — the gate goes red and names the rung. A lone
pixel one level darker for one frame stays under the rounding and is no pop.


## B28. THE TILE REACH CURED NOW; THE PICTURE GATE WAITS FOR THE SOLVE; FIND THE HISTORY'S AMPLIFIER (2026-10-01)

Three findings of the T2 gates' first run (DEFERRED, the T2 block: G-DETERMINISM and the seam stand), each answered with
the recommended option:

1. **THE TILE REACH IS CURED NOW, BEFORE THE REST OF T2** (owner: "Cure it now"). The shard and the gateway measured the
   pilot's height over the planet's RADIUS, the client's ladder over the SOLVED ground (since 2026-09-24); at the picture
   gate's seam stand the client waited for tiles the shard never sent, and a 3 km step with sky in it stood while the pilot
   stood there. One reach rule on both hosts (ruling W17), from the artifact each one holds; no new data crosses. (Built:
   the shard reads the ground its artifact states; the gateway, which relays tiles undecoded, serves the whole ring.)
2. **THE PICTURE GATE WAITS FOR THE SOLVE** (owner: "Wait for the solve"): every stand shows the solved ground, as the
   moving-eye gate does (ruling B19 items 2 and 3). The four exact references change; the new pictures come to the owner
   beside the old ones, and nothing is frozen before the owner accepts them.
3. **G-DETERMINISM: FIND THE AMPLIFIER** (owner: "Find the amplifier"): why a world a few ticks apart moves a converged
   pixel by up to 4 levels while the single frames agree within one; a still scene should not amplify so small a change.

**Example.** The pilot stands on a cube's edge, 3 283 m over the dry sea floor. The shard names the tiles out to the
ring the client asks from that floor, and the ground under the far chunks builds; the picture gate takes that picture
only once the planet's artifact is held, so the stand shows the solved world the players see.

## B29. THE SOLVED PICTURES ACCEPTED; THE AMPLIFIER'S MOST ROBUST CURE; THE WINDOW ASKED AGAIN (2026-10-01)

The owner's answers to the four questions of B28's report:

1. **THE SOLVED-GROUND PICTURES ARE ACCEPTED AND FROZEN** (owner: "Accept and freeze"). The picture gate on the solved
   ground, the default path (the temporal path off), froze every stand into the owner's folder
   (`docs/investigation/2026-09-07/pictures/exact/`, 2026-10-01 16:00–16:08), the far stand's reference with them.
   The recipe-ground references of 2026-09-24 are retired.
2. **THE AMPLIFIER'S CURE: "the most robust and production ready solution"** (owner's question). The answer, MEASURED
   by the shader's replay on the captured frames: FSR 2.2's own history rectification — the history CLAMPED axis by
   axis in YCoCg into the deviation box cut to the samples' own range (`RectifyHistory`), the 16-bit history kept (FSR
   2.2 ships it). It is the box's nearest point, so two colours never move apart; two inputs 1e-5 apart end within one
   level at every clock, and the picture at one jitter phase repeats exactly every cycle. The 32-bit history only
   removes one source (the rounding) and keeps the clip's 177-fold growth of any real input difference. BUILT, and
   MEASURED in two flights: every stand within one level (the hill 7 → 1). THE OWNER'S LOOK GIVEN (2026-10-01, the
   window at the hill stand: scale 1.0 "Good", then flying hull 10 and hull 11 at 0.67: "All good!").
3. **THE TERRAIN CRATE'S COVERAGE** (owner: "We will work on the terrain believability now, do you recommend to write
   those tests still?"): answered — not as a separate pass now; each believability change leaves the files it touches
   at 100 % in the same change, and what remains closes when the arc ends. The owner's word stands owed.
4. **THE WINDOW** (owner: "Ask me then"): the looks D5, D6 and D7 are asked again when the cure stands.

**Example.** The pilot stands on the hill at dusk. Before the cure, two flights a few ticks apart drew the dune's sunlit
slope up to 7 levels apart, because the history drifted along its colour box; with the clamp the history sits at the
box's nearest point in both flights, and the two pictures of the slope agree within one level.

## B30. ONE COMMIT NOW; THE TIMING WITH DOCKER STOPPED; G-GHOST AND THE VIEW SWITCH'S CROSSING MOVE TO T4 (2026-10-01)

The owner's answers to the three questions after the look of B29:

1. **ONE COMMIT NOW** (owner: "Commit now"): the work of B28 and B29 lands as one commit on the `game` branch, with no
   push. T2's last flights follow in a later commit.
2. **THE TIMING READINGS** (owner: "Docker stopped"): the window's own cost reading and G-NO-STALL are measured while
   Docker is stopped. The window opens only on the owner's word at that moment.
3. **THE CUT OF T2** (owner: "Yes, move them"): G-GHOST waits for T4 with D9, because its bound is D9's; the crossing
   reading of the view switch (V, the chase camera) moves to T4 too. The crossing readings of a boarding and of a
   departure stay in T2.

**Example.** The pilot walks into hull 11 on the hill and takes the hull's frame: T2 reads the frames before and after
that swap. The pilot then presses V and the camera moves back behind the hull: T4 reads that switch, at the frame rate
that ships.

## B31. THE BOARDING'S THREE CURES; THE SWAP'S TOLERANCE; THE SKY'S LIGHT JUDGED IN THE WINDOW (2026-10-02)

The owner's answers after the boarding's seams were measured (the owner first: "Cure both now"):

1. **THE THREE CURES, BUILT AND MEASURED:** the planet's window rows carry each child's attitude (the hull's box no
   longer turns at the swap: 20.1 → 0.06 levels); every drawn row reads the camera's own moment (the hull's box no
   longer vanishes for one frame); the vendored sky table's march starts at the eye's own place in the world's axes —
   on foot the ground had NO sky light (94.615 levels with it on and at nought), and now it takes it (the vendored
   eighth change). On the temporal path no pop the eye sees on the walk or the hull leg.
2. **THE SWAP'S TOLERANCE** (owner: "We need to have very seamless experience, believable, without any visual flickering
   or jumps. So if half-level provides that, then it's ok"): the swap pair's mean step may stand over the widest pair
   beside it by at most half a level (the eight-bit rounding of one display level), and its share of pixels past 3
   levels by at most one in ten thousand; the eye's rule (B27) still judges every leg for what the eye sees. Built as
   the moving-eye gate's verdict (G-CROSSING).
3. **THE SKY'S LIGHT ON FOOT IS JUDGED IN THE WINDOW** (owner: "Look in the window"): the ground's shade is bluer and
   brighter now; the solved references freeze again only on the owner's word after the look.
4. **THE COMMIT FOLLOWS THE LOOK** (owner: "After the look").

**Example.** The pilot stands on the ground stand, the sun 15° up: before the cure the red ruler ball's shaded side took
the haze alone and read dark grey (27, 23, 28); now the sky lights it a dark red, the ground's shade turns bluer, and at
the boarding the ground keeps that light through the swap instead of switching it on one frame later.

## B32. THE SKY'S LIGHT ON FOOT ACCEPTED; FROZEN AND COMMITTED (2026-10-02)

The owner looked in the window at the ground stand, the ground under the sky's light (B31 item 3): **"It looks great!!!
freeze and commit please!"**

1. **THE NEW LOOK IS ACCEPTED:** the ground on foot takes the sky's light (its shade bluer and brighter); the solved
   references (`docs/investigation/2026-09-07/pictures/exact/`) are frozen again on it, every stand, the default path.
2. **ONE COMMIT** of the boarding's three cures, the gates' changes and the new references, on `game`, with no push.

**Example.** The pilot stands on the ground stand and looks at a dune's lee side: its shade is the sky's cool light on the
sand, as the window showed the owner, and the picture gate now holds exactly that picture as its reference.

## B33. T2 CLOSES WITH ONE WINDOW SESSION; ITS READINGS MOVE TO T4; THEN THE TERRAIN (2026-10-02)

The owner asked: "When you're done, will we continue to making terrain believable?" — and chose, of three ways to close T2:
**"Readings to T4"**.

1. **TO T4:** the departure's crossing (its own trigger), the sky's lag on the descent and the climb, the T0 meters at two
   sizes, the still records' own grid, a tool's jump as a reset — readings with no look of the owner's in them.
2. **T2 CLOSES AFTER ONE WINDOW SESSION** with the owner, Docker stopped: D5 (the edge) at half size, still and turning;
   D6 (the stars' light: today's sprite, or the law's exact light); the window's frame cost at full screen; G-NO-STALL
   (the worst frame over a start, a full-screen switch and a boarding, and no pipeline compiled after the pre-roll).
3. **THEN THE TERRAIN STEP'S DISCUSSION**, its first item the waves the owner saw in flight.

**Example.** The owner sits in the window at the ground stand at half size and turns: the dune crests' edges are judged
there (D5); at dusk the stars are judged (D6); then the talk turns to the dunes rising ahead of a fast low hull.

## B34. T2 CLOSES: THE TWO LOOKS GIVEN, THE READINGS RED AND MOVED TO T4, THE WINDOW CRASH CURED (2026-10-02)

The window session of B33, flown by the owner at the ground stand and at the dusk stand (`VD_TEMPORAL=1
VD_RENDER_SCALE=0.5`, Docker's machine stopped):

1. **D5 GIVEN** (the edge at half size, still and turning; the owner: **"Looks amazing"**).
2. **D6 GIVEN FOR TODAY'S SPRITE** (the stars at dusk as the temporal path draws them: today's star sprite after the
   reconstruction, through the air table's transmittance, about 2–4 % dimmer than the default path's marched light, no
   star lost; the owner: **"Looks amazing!"**). The other choice, the law's exact light over each pixel, is not built and
   not needed. G-STARS's light line reads against this light from now on (the −2.1 % still and −3.7 % turning against
   the marched default are the accepted change).
3. **THE READINGS, MEASURED AND RED** (a poller read the client's own frame row five times a second):
   - the frame at full screen (3 456 × 2 168, the first attempt only; the owner: "I simply forgot" the switch later):
     23.1 ms at the median, about 43 frames a second, against B22's 60;
   - G-NO-STALL: a frame over 33 ms in 18–36 % of the seconds at the ground stand and in every second at the dusk
     stand; 146 ms at the
     dusk boarding, with one pipeline compiled in the same moment; 94 ms at the full-screen switch; three pipelines
     compiled after the loading at each of the two later stands (none in the first attempt);
   - three causes UNMEASURED: the AirPlay stream to a second display (the system's encoder runs all the time), the
     poller's own five state reads a second, and the cluster on the same machine.
4. **THE READINGS GO TO T4, A CLEAN READING FIRST** (owner: "To T4, clean reading first"): T4 starts with a reading with
   AirPlay off, a lighter meter and the cluster's load known; the cures follow (every pipeline warmed before play, the
   boarding's frame, 60 frames a second at full screen).
5. **THE WINDOW CRASH, FOUND IN THE SESSION AND CURED:** a window that shrank in one frame under the render picture of
   the frame before stopped the client (wgpu: a copy of 720 rows from a picture of 678 rows). The reconstruction's frame
   decision read the render size of the frame before, because it stood beside the render scale with no command sync
   point between them. Now it runs after the render scale; a test reads the engine's schedule and is red on the old
   order. The owner's check by hand reached 756 rows, where the old order could not fail either.
6. **ONE COMMIT AFTER A CHECK** (owner: "One commit after a check"): the session's record, the frame meter and the crash
   cure, on `game`, with no push.
7. **THE WAVES WAIT FOR THE PROPER TERRAIN** (owner: *"I'd prefer not to work on the waves cure before we actually build
   the proper terrain - as then we might apply different approaches"*).

**Example.** The pilot drags the window's bottom edge up in one quick move, from 1 440 rows to 678: before the cure the
client stopped; now the reconstruction copies the 678 rows that this frame drew.

## B35. THE GROUND STEP'S PLAN: THE PICTURE SETS THE QUALITY, THE WEATHER BEFORE THE FREEZE, A REALM CALCULATES AND DRAWS ITSELF (2026-10-02)

The owner showed the third reference picture again (*"we want to achieve this believability"*), asked for the plan in
detail, corrected its frame (*"Make sure that it's not only about the bioms or things we have in the picture, I gave it to
you so you understand the quality we're trying to achieve"*), asked where the clouds and the weather stand, and ruled:
**"Ok, agree with the plan then. Please get into the context the ground rules and laws before designing the plan.
Remember that realm calculate and draw itself"**. Read as:

1. **THE PICTURE SETS THE QUALITY, NOT A LIST OF THINGS.** Seven qualities hold everywhere, at every height (on foot, in
   low flight, high up and from orbit), on every body:
   - structure at every scale, from ranges of 100 km to stones underfoot, with no scale left as plain noise;
   - the land makes sense: rain on any point reaches a sea or a closed basin along valleys that join;
   - each form shows the process that made it;
   - the surface follows the shape (bare rock on steep ground, soil in hollows, the tree line, the snow line);
   - variety in one view, with natural borders between kinds of country;
   - the light and the air (shadows at every distance, light in crevices and under trees, rich materials, haze, clouds);
   - detail to the horizon with no flicker, at 60 frames a second at full screen.
2. **THE CATALOGUE: EVERY KIND OF COUNTRY THE BODY'S OWN FACTS CALL FOR**, each at that quality: rivers and erosion, ice,
   wind (real dunes), coasts, fire (volcanoes), rock control, crust movement, impacts, slopes; every biome the climate
   makes; other bodies (a dry world, an icy moon, an airless moon) from the same laws. T5's "until priced" stands: the
   design prices each family before any of them is built.
3. **THE CHECKS:** a stated rule chooses the stands (one for each mix of biome, relief and rock kind, plus random
   stands) on the home planet and on two more bodies; each quality has numbers that can go red; the owner's look judges
   against the three reference pictures' quality.
4. **THE ORDER:** phase 0, ONE DESIGN WITH REVIEWS (the laws with their calibration, every cap that goes (B23), the frame
   cost of each phase, the bodies, the checks, the quality bar and the catalogue) → 1 the shape's foundations (the small
   hills' average, the flat directions) → 2 R2 → 3 R3 and the slopes → 4 the processes → 5 the biomes and the ground's
   materials → 6 the cover (plants, stones, debris) → THE LIGHT AND THE SURFACE'S LOOK (the far shadows join the ground
   step; amends B6.5) → 7 the owner's look (G-LOOK) → the waves (B34 item 7) → the water fill (B22 step 4) → ONE WEATHER
   STEP → the edit system (B22 step 5).
5. **ONE WEATHER STEP, AFTER THE WATER FILL AND BEFORE THE EDIT SYSTEM:** the almanac, the weather list and its lane
   (T3), the clouds and their shadows, rain and snow on screen, the wind on hulls and trees, lying snow after a storm,
   wet ground after rain. The ground step's design keeps frame time free for the clouds from phase 0. **AMENDS T1 items
   10–11 and T4:** the clouds, the rain on screen and the forest come BEFORE the freeze.
6. **A REALM CALCULATES AND DRAWS ITSELF** (SL3, the owner's reminder): every product of the ground step and the weather
   belongs to the realm it describes. The planet's own shard calculates its solve, its finer levels and its weather
   (both hosts for the static shape, SL10), and the client draws them as that realm's own look. A parent positions its
   children and never calculates or draws them; a moon calculates and draws itself.
7. **THE LAWS FIRST:** the design starts after the binding rules and laws are read into the work's context.

**Example.** A pilot crosses the home planet: a desert of star dunes, then a canyon cut in red beds, then a glacier valley
under a snowy range, every one of them at the picture's quality and every one made by the same laws. Above them the
planet's own clouds move by its own weather list, and their shadows run over the ground. On an airless moon the same
code makes only craters and regolith under a black sky, calculated and drawn by the moon's own realm.

## B36. THE GROUND STEP'S DESIGN: THE FIRST FIVE ANSWERS (2026-10-02)

The phase 0 design of B35 is written (`docs/investigation/2026-10-02/ground_step_design.md`; workflow `wf_883767e3-3f5`:
four angles, one synthesis, three adversarial reviews with 70 findings, all answered; read-only). Of its 18 questions,
five were put to the owner as the ones that change a ruling or need the owner's number. The owner answered:

1. **Q3 — THE CIRCULATION THAT FOLLOWS THE SUN: ALLOWED** (owner: "allow"). Under the home planet's 55° tilt the law's
   circulation is the seasonal cell that crosses the equator and follows the summer sun (Lindzen & Hou 1988). **AMENDS T5**
   ("no monsoon"): a circulation the law produces is the law. No stand, biome class, dune type or rain-shadow stand rests on
   the climate until the corrected climate runs (the design's M0-9).
2. **Q7 — THE FIRST VISIT: ONLY BY LAW, NO MANUAL LAW CHANGES** (owner: "only by law, no manual law changes"). Read as: no
   registered exception to B16 for a planet nobody visited; the 1 km ground arrives by the laws already ruled (the bake as
   the realm's own warm-up along the paths it authors, the interest grown with the closing speed of 2026-08-27, never a
   cap on the speed), and if the measured bake (the design's M2-5) cannot win the race, the answer is another LAW (a faster
   bake, a different split of the work), brought to the owner with its numbers — never a stand-in and never a hand-made
   exception.
3. **Q10 — THE TARGET MACHINE IS THE OWNER'S CURRENT MAC** (owner: "current mac, i can't tell tbh"): an Apple M4 Pro, 14
   CPU cores (10 performance, 4 efficiency), 48 GB of memory, its 20-core GPU — until the owner names another machine.
   The terrain's share stays half of the cores (B20). Amends F6's "the Mac is the measuring instrument, not the target".
4. **Q14 — THE FOREST AND THE ART: DISCUSSED WHEN ITS TIME COMES** (owner: "we will need to discuss when time comes"). The
   design's forest bench with stand-in trees (M0-15) waits for that discussion too.
5. **Q17 — THE PLANET'S SUN: (a), THE ORBIT STATED ONCE** (owner, after a plain explanation: "q17-(a)"; earlier: *"we
   should not have any seams - only laws"*). The star system states the planet's orbit elements and spin law ONCE, on
   change, stamped (SL1 clause 2); the planet evaluates its own sun from the universe tick by Kepler's law (T3 class 1).
   **A NAMED EXCEPTION TO SL1 CLAUSE 3, fenced:** the planet uses the result only for its own sun (the weather, the melt,
   the light); the placement, containment and crossing machinery never reads it (SL1 clause 5); nothing states it on any
   lane. The other roads were refused: the sun's direction sent at every weather step is a per-child row SL9 forbids, and
   no sun is a missing law.

6. **Q1 — THE FAR VIEW'S TWO RULES AND THE SMALL HILLS' AVERAGE: YES, AS RECOMMENDED** (owner: "Yes, as recommended";
   answers B22 Q5). RULE M, THE AVERAGE: at every rung the drawn height, the material shares, the shade and the canopy
   cover equal the mean of the finer rung over the cell (a zero-mean detail may drop at a swap; any other term stays as
   its cell mean), with G-MEAN, G-CLOSURE, G-SHADE-NEST and G-FAR-EXACT. RULE S, THE OUTLINE: a compact form taller than it
   is wide (a pillar, a tower, a needle, a fin, a sea stack, a volcanic neck) is a placed form of the static shape — both
   hosts compute it from its law, the cells draw it while it is at least two cells wide, its own coarser meshes draw the
   same outline farther out, and under one display pixel it is a tint of its true share — with G-SILHOUETTE (at most one
   display pixel at the hand-over). THE ZERO-MEAN LAW IS A GATE FROM NOW ON, and today's ridged hills are NOT centred:
   phase 2 replaces them, so one world change and one re-freeze are saved.

7. **Q2 — EARTH, THE MOON AND MARS AS THE MEASURE: YES, IN PHASE 0** (owner: "Yes, in phase 0"). Public elevation data
   (SRTM and GMTED2010 for Earth, open lidar tiles for the small hollows, LOLA for the Moon, MOLA for Mars) and public
   maps of climate zones and rock kinds, read by OUR OWN instruments into the checks' reference numbers (the design's
   M0-4). The data stays OUTSIDE the repository and only numbers are recorded; each licence is checked first; no request
   carries the owner's name, e-mail or address; a source that needs an account waits for the owner's word.

8. **Q16 — THE STANDS AND THE BODIES: YES, AS RECOMMENDED** (owner: "Yes, as recommended"). A stated rule picks the
   stands ONCE in phase 0 and pins them (later phases add stands, never move one): class stands (climate zone × relief ×
   rock kind, at the middle of the class's largest area), family stands, line and border stands, random stands (24 on the
   home planet, 20 on land and 4 on the sea floor; 8 on the moon; 12 on the third body), and today's pinned stands. Four
   views (on foot, the reference view from a VALLEY stand toward the ranges — the old summit pose kept as a stand —, 150
   km up, orbit) and two suns on every reference view (12°–18° and about 40°–60° up). Three bodies in every phase's
   pictures: the home planet, the home moon, and a third body chosen by the charter rule. **AMENDS B5 item 1:** G-ICE
   tests the ice law on EARTH'S REAL heights and climate (Q2's data), never on an Earth-like test body (B23 item 3).

9. **THE THIRD BODY: THE DESERT WORLD** (owner: "The desert world"; phase 0, bench M0-5). The first census of the home
   system's 24 round bodies (9 planets, 15 moons) found the rule's pick to be a 25 407 km rocky world (5.3 g, 28.7 bar,
   456 K, no water) whose lattice reaches the edge ceiling: 25.2 million nodes of 19 456 m, against the home planet's
   8 192 m (MEASURED: the node at a face's centre, the target met exactly). THE RULE GAINS ONE CONDITION: the third
   body's node is the one the 8 192 m TARGET sets — its lattice's edge is the divisor rule's answer with no memory
   ceiling — as on the home planet, so every check reads it at the same scales. The rule then picks `Planet(17782101822166660494)`: 7 393 km, 12.65 m/s² (1.3 g),
   1.68 bar, 350 K (77 °C), no water, 11.9 million nodes of 8 192 m. Found on the way: an icy moon with thin air,
   `Planet(61143963952882988)` (1 368 km, 555 Pa, water ice, 55 K) — the real icy body the design's F46 asks for before
   any icy-moon law is built.

THE REMAINING QUESTIONS ARE ASKED WHEN THEIR ANSWER CHANGES THE WORK, one by one with a plain explanation (owner: "do
we need to answer all questions now? If yes, let's do one by one, with proper explanations"): Q1, Q2 and Q16 before
phases 0 and 1; Q4, Q5, Q6 and Q8 when phase 1 ends; Q9, Q11, Q12, Q13, Q15 and Q18 at their own phases, with their
measured numbers.

**Example.** On the home planet the summer sun stands over the north in one half of the year and over the south in the
other, and the rain belt follows it: a valley that is wet in its summer is dry in its winter, and nobody wrote that in by
hand. A pilot who comes to a planet nobody visited meets ground made only by its laws; if the 1 km ground could not be
ready in time, that is a defect to solve with a law, not a rule to switch off.

## B37. THE CAUSE OF THE LOW MOUNTAINS, AND WHERE ITS CURES GO (2026-10-02)

The owner asked whether the home planet is "not good enough" (*"No hills, no mountains, no divercity?"*), chose "Earth
first", and then "Find the cause". Phase 0 measured (`docs/investigation/2026-10-02/phase0_earth_relief.txt`,
`docs/investigation/2026-10-02/phase0_relief_cause.txt`; DEFERRED D-TERRAIN-10):
- at the 8.2 km grid Earth holds no hills either (the scale, not the world); away from its closed basins the home planet
  holds one fifth of Earth's mountains (0.47 % of the land against 2.39 %) and about half of Earth's relief;
- NO cap binds; THE BELTS BARELY RISE (the largest uplift over the age 769 m, because a belt's room is the relief less
  the planet's TALLEST platform: 2 323 m); THE EROSION TURNS THE BELTS INTO LOWLANDS (it removes 8.4 times their uplift
  over the system's whole age; they end 478 m over the sea with no mountains); the erosion's TIME is the lever, but a
  shorter time alone keeps crater rims and plate steps, not ranges;
- THE REBOUND LEAVES GRID STEPS (one lift per 131 km block: 74 m at a block's edge against 46 m inside; the control 0.96).

The owner ruled (*"Design now, build in phase 2"*; *"Commit now"*):
1. **THE BELTS' LAW AND THE LANDSCAPE'S TIME ARE DESIGNED NOW** (phase 0), with benches and Earth's measured numbers as
   the reference, for the owner's review: a belt rises from its plates' convergence over its own active time, limited at
   each node only by the crust's strength (the law-limit that stays); each landscape erodes for the time since its ground
   was last raised, not for the system's whole age.
2. **THEY ARE BUILT IN PHASE 2's MACRO CHANGE, BEFORE THE FIRST BAKE OF THE 1 km GROUND**, so the world changes once.
3. **THE REBOUND AS A SMOOTH FLEXURE GOES WITH THE FLAT DIRECTIONS IN PHASE 1** (a grid-direction defect).
4. **THE BELTS' ROOM IS A CAP** (B23) and goes with the belts' law; the design's caps list carries it as row 53.
5. One commit now, on `game`, no push.

**Example.** Today a pilot who follows a folded belt of the home planet flies over a lowland 478 m over the sea, with
flat plateaus a kilometre higher beside it. After phase 2 the same belt rises by the convergence of its two plates over
its own active time, and its rivers have worked on it only since it rose: the pilot sees a young range cut by valleys.

## B38. ONE BENCH; NEW LAWS ONLY WHERE THEY ADD REALISM; NO CAPS AND NO ARTIFICIAL CHANGES (2026-10-02)

Two adversarial reviews of the belts' design (`docs/investigation/2026-10-02/belts_and_time_design.md`, revision 2) found
the cure larger than B37's two laws: the limits the new belts would hit, the erosion law at the 8.2 km grid, the
platforms' height, the margins, dry bodies and the time axis. Asked how to continue, the owner ruled:
*"Ok to build one bench, but the main laws and rules should not be broken. Also we should not build the sim, physic laws
should decide, but they whould also be right ones."* — and, asked which reading is right: *"If you want to add a new
physic law, it's ok if it will add more realism, but we should not implement caps or artificaial changes."* Read as:

1. **ONE BENCH IS BUILT**: a copy of the macro solve in which each item of the design's §3 can be switched IN THE COPY
   only; its control reproduces the pinned artifact digest; nothing in the game changes.
2. **THE BINDING LAWS AND RULES STAY UNBROKEN** in the bench and in what it proposes (HR1–HR6, SL1–SL10, B16, B21, B23,
   T9; no test seam in the game).
3. **A NEW PHYSICAL LAW IS WELCOME WHERE IT ADDS REALISM**, and it must be the RIGHT law: published, applied as its source
   states it, with its own calibration body.
4. **NO CAPS AND NO ARTIFICIAL CHANGES**: no clamp, no tuning knob, no hand-made adjustment that makes a number match.
   Earth's numbers are READINGS to compare against (B23), never a target a constant is turned toward. A diagnostic run
   (such as the cause bench's erosion a tenth as strong) is a measurement, never a candidate.

**Example.** The bench may test whether a belt's relief follows the relief law measured on Earth at the 10 km scale,
because that law is published and calibrated on Earth's own ranges. It may not narrow the platforms' crust scatter until
the home planet's hypsometry matches Earth's: that would be a knob turned toward a reading.

## B39. THE WORLD CONVERGES IN TIME: A BINDING GATE (2026-10-03)

The belts' bench (ruling B38; `docs/investigation/2026-10-02/phase0_belts_bench.txt`, the design §10) found today's solve
NOT converged in time: the same laws on 40 / 80 / 160 even passes give mountains 0.47 / 0.11 / 0.02 % of the land away
from closed basins and land over 1 000 m 63 / 55 / 43 %; on the geometric axis 9.60 % at 40 passes and 6.12 % at 80. The
world's relief is partly a numerical error of 40 long passes, and accurate integration grades today's laws nearly flat.
The owner ruled (*"Yes, a binding gate"*; *"Commit now"*):

1. **THE WORLD'S LOOK MUST NOT DEPEND ON THE PASS COUNT.** A binding gate: the solve's readings at N and 2N passes agree
   within a stated tolerance, and the solve uses as many passes (or as fine a step rule) as the gate needs. The solve's
   own rule (03 §4.6, "the passes are a resolution, not a dial") becomes a measured gate.
2. **IT COMES WITH THE NEW LAWS** (phase 2's macro change, ruling B37 item 2), because converged today's laws grade the
   planet flat: the belts at Earth's rates, each landscape's own time, the erosion constant's calibration, then the gate.
3. **THE COST IS ACCEPTED**: a slower first solve (MEASURED: 160 passes took 311 s against 150 s for 40).
4. One commit now, on `game`, no push.

**Example.** Today a pilot sees a crater rim stand high on the home planet only because the solve's long first steps
under-eroded it. After phase 2 the solve takes as many steps as the gate needs, so the rim stands as high as its own age
and its rock allow, and a second solve with twice the steps shows the pilot the same rim.

## B40. THE BELT WIDENS UNDER A FORCE BALANCE; THE PLATES' MEAN SPEED IS 50 mm/yr (2026-10-03)

The belts' bench (`docs/investigation/2026-10-02/phase0_belts_bench.txt`) showed that a belt rising at Earth's rates takes
in more rock than today's erosion removes, and that a per-node collapse cannot carry the excess away; and that the world's
plate speed constant ("Earth's mean plate speed, 50 mm/yr", `craters.rs:133-138`) multiplies a uniform share whose mean is
½, so the mean is 25 mm/yr and the ridges open at 21 mm/yr against Earth's 53. The owner ruled:

1. **THE FORCE BALANCE, AND THE BELT WIDENS** (owner: *"Force balance, belt widens"*; the design's Q-B2 (b); AMENDS B37
   item 1's "limited at each node only by the crust's strength"): a belt's MEAN height stops where the plates' force can
   hold it (Molnar & Lyon-Caen 1988; England & Houseman 1986; Earth's numbers give about 5 km, Tibet's measured mean is
   5 023 m), and the extra rock WIDENS the belt into a plateau; the width grows only by the influx less the erosion's
   efflux; at the ceiling the profile is a plateau. Peaks keep the strength law (Everest). The force is a law with its
   own calibration body (stated in the build), never a knob.
2. **A PLATE'S MEAN SPEED IS EARTH'S 50 mm/yr** (owner: *"Mean plate speed = 50 mm/yr"*; the design's Q-B1): the
   constant is corrected to its own stated meaning, checked against Earth's mean ridge opening of 53.4 mm/yr, and the
   craters' clock and the belts read the ONE corrected speed. A world change in phase 2's macro change.

**Example.** A belt of the home planet that reaches about 5 km over its lowland stops rising in the mean; each million
years after that its plateau grows wider by the rock its plates push in less the rock its rivers carry away, and its
peaks stay under Everest's strength. Its plates close at a speed whose mean is Earth's, so its active time follows a
plates' turnover near Earth's own.

## B41. THE GATE'S CAUSE FIRST, THE ANDEAN LAW'S RESEARCH BESIDE IT; PROPER LAWS, NEVER EARTH (2026-10-03)

The belts' bench, runs 9 and 10 (`docs/investigation/2026-10-02/phase0_belts_bench.txt`; the design §10 and §12): the
crust's partition at a collision (P2: the crust above the decoupling level stays, Replumaz et al. 2010) and the
collision's slowing (S2: `e^(−t/45 Myr)`, Clark 2012) cut the collisions' rock to a fifth and the plateau land by almost
half; the Andean margins now raise 81 % of the belts' rock; THE GATE (B39) FAILS ON THE LAND'S HEIGHT — 214 → 414 passes
move the mountains by 0.3–1.0 point but the land over 1 000 m by 8–10 points under both erosion laws. The owner ruled
(*"Cause + Andean research"*; *"Commit now"*):

1. **THE GATE'S CAUSE FIRST**: measure where a finer step erodes more (by river size, height and rock), find the cause,
   cure it; the erosion-law decision (F49) waits for it. **BESIDE IT** a research agent reads the sources for the Andean
   margins' law (the rate from the plates' own motion, the height from the megathrust's force); it puts no load on the
   machine. Each result comes back with its numbers.
2. **THE TWO BELT LAWS** — the owner: *"It's ok, but from where do we have India in our home world? Are you trying to
   build Earth? Or we simply trying to get proper laws that we would apply to the home world."* THE ANSWER GIVEN: proper
   laws, never Earth. A law reads only the body's own facts (its plates, its crust, its speeds, its lithosphere); an
   Earth place only measures the one constant a law cannot compute yet — its CALIBRATION BODY (rulings T9, B38), as
   Everest fixes the strength law's constant and Tibet the force balance's. India–Asia is the only collision whose crust
   budget is measured, so it fixes the decoupling depth; Tibet fixes the slowing time. These two constants stay Earth's
   until the world states a heat law per body (the decoupling level is a depth set by the crust's temperature; the
   slowing time is the mantle lithosphere's viscosity), then become each body's own — an interim, registered
   (D-TERRAIN-10). **The owner's word on this answer is owed before the two laws are recorded as adopted.**
3. One commit now, on `game`, no push.

**Example.** The home planet holds no India. When two of its own continents meet, the belt keeps the crust above the
decoupling level — 20 km down in the home planet's own lithosphere — and the rest sinks into its mantle; the pilot sees
the home planet's own plateau, its width set by its own plates' speeds. India's only role is the one measured number
behind the 20 km.

## B42. THE ROUTING'S MECHANISM FIRST; THE THREE DEFECTS CURED IN THE COPY; THE ANDEAN MARGINS PARKED (2026-10-03)

The gate's cause, MEASURED (runs 11–13; `docs/investigation/2026-10-02/belts_and_time_design.md` §14): the pass ledger
shows the rivers' cut is the term that moves; the sweep's own step is not the cause (eight sweeps a pass on one routing
move the cut 5 %); THE NUMBER OF ROUTINGS IS (1 / 2 / 4 / 8 routings a pass: the cut 588 / 802 / 991 / 1 103 × 10¹⁵ m³,
the land over 1 000 m 35.7 / 21.0 / 8.4 / 0.9 %, the land's mean height 874 / 540 / 269 / 101 m — today's laws, routed
often, grade the planet flat, as B39 said); and the HISTORY does not settle even at one routing every 3 Myr, so each
routing seems to unlock about the same cut whatever the time between routings. The Andean research (§13): no published
rate law; the megathrust's force law fits Earth's margins but needs three facts the world lacks; no window law. The
owner ruled:

1. **FIND THE MECHANISM** (*"Find the mechanism"*): split each pass's cut by its source — the nodes whose drain changed,
   the lakes that drained, the flats that got a new outlet — so the measurement names which candidate unlocks the cut
   at each routing; then the cure is designed with its numbers and brought to the owner.
2. **THE THREE DEFECTS CURED IN THE COPY** (*"Cure them in the copy"*): the ice's cut stepped in time so a glacier
   shrinks as its bed falls, with no per-call thickness cap (ruling B23: a cap standing in for a law goes); the ice's cut
   booked for the rebound; the rebound run by time, not by pass count. Each cure measured against its control; the game
   changes only in phase 2.
3. **THE ANDEAN MARGINS PARKED** (*"Park, keep the share"*): today's shortening share (Norabuena et al. 1998) stays as a
   REGISTERED INTERIM (D-TERRAIN-10) until the gate converges, because the erosion decides how high these belts stand;
   the research (§13) is kept for the return.
4. One commit now, on `game`, no push. (B41 item 2's answer — proper laws, never Earth — still waits for the owner's
   word.)

**Example.** A pilot over the home planet's plains sees them stand 874 m over the sea on average when the solve looks
for the rivers' paths once a pass, and 101 m when it looks eight times. After the mechanism is found and cured, a
second solve with twice the looks shows the pilot the same plains.

## B43. THE BASE CURE AND THE JOINT LAW GO INTO PHASE 2; THE DEFECTS, THEN THE OLD PLAINS (2026-10-03)

The mechanism, FOUND (runs 14–15; `docs/investigation/2026-10-02/belts_and_time_design.md` §14): the game's sweep reads
a receiver as a lake wherever its flood level stands over its ground (`vd_terrain::solve::MacroSolve::routing_base`) —
true of every node the sweep has just cut — so the implicit sweep cuts toward the receivers' heights at the routing, and
a lowered node's news climbs one node per routing. Cured in the copy (a receiver is a lake only where the routing found
one), the routing converges at first order; today's laws then grade the planet flat; the full law set with the solve's
own erosion drowns the old plains (land 6.8 % of the globe), with the joint law it keeps them (land 17.5–19 %, the land
over 1 000 m 20–21 % against Earth's 20.8 %, the mountains about six times Earth's), and its gate nearly passes. The
owner ruled:

1. **THE BASE CURE GOES INTO THE GAME'S SOLVE IN PHASE 2** (*"Yes, in phase 2"*): the sweep reads a receiver as a lake
   only where the routing found one — a defect's cure with no knob; it lands with phase 2's new laws (ruling B39),
   never alone, because alone it grades the home planet flat.
2. **F49 RULED: THE JOINT LAW** (*"The joint law, F2"*): phase 2's erosion is Adams et al. 2020's joint calibration,
   `E = K_lp · Q · S^2.2` (`K_lp = 2.2 × 10⁻⁹ m⁻²`, `m = 1`, `n = 2.2`; calibration body: 142 basins of Bhutan and
   central-eastern Nepal), its rock shares read against the crystalline basement; its authors' caveat (n not universal)
   is stated with it.
3. **NEXT** (*"Defects, then old plains"*): the three defect cures (the ice with no per-call cap, the ice's cut in the
   rebound, the rebound by time) measured on the cured base with the joint law; then the research on how Earth's old
   continents keep their height over billions of years (ruling B37's landscape time), because with a correct sweep the
   old plains still sink to about 110 m.
4. One commit now, on `game`, no push.

**Example.** A pilot crossing the home planet's oldest plain sees, after phase 2, the height its rivers can really leave
it: the joint law cuts a steep valley fast and a gentle plain slowly, and the sweep sees each lowered valley floor at once,
so a second solve with twice the steps shows the pilot the same plain.

## B44. THE ICE CURE GOES INTO PHASE 2; THE OLD PLAINS RESEARCHED, THE REBOUND'S SPACING MEASURED BESIDE IT (2026-10-03)

The three defect cures, MEASURED (runs 16–17; the belts' design §14): the stepped ice first read every bed it had just cut
as water (the sweep's stale-flood rule again) and chopped every glacier — fixed in the copy (water only where the
routing found a lake); then the ice with no cap cuts more than the capped ice (4.8 against 3.5 × 10¹⁵ m³ on the land),
deepens the deepest valleys and keeps the gate's agreement; the ice's cut feeds the rebound only where a rebound follows
it; and THE REBOUND'S SPACING HAS NOT CONVERGED (the land over 1 000 m about 20 / 25.6 / 28.8 % with a rebound every
125 / 25 / 12.5 Myr). The owner ruled:

1. **THE ICE CURE GOES INTO PHASE 2'S SOLVE** (*"Yes, in phase 2"*): the ice stepped in time with no per-call thickness
   cap (ruling B23), a node water only where the routing found a lake, the ice's cut booked for the rebound — with phase
   2's laws, like the base cure.
2. **NEXT** (*"Old plains + rebound beside"*): the research on how Earth's old continents keep their height over billions
   of years (a read-only agent: the freeboard, the rock cycle, the supercontinent cycle, dynamic topography), and BESIDE
   it the measurement of where the rebound's spacing settles; both come back with their numbers.
3. One commit now, on `game`, no push.

**Example.** A glacier on a young range of the home planet now cuts its valley for the whole glacial epoch, step by step,
and stops when its catchment falls under the snow line — never at its own thickness each call; the crust under the cut
valley floats back as the rivers' cuts do.

## B45. THE EXACT REBOUND GOES INTO PHASE 2; THE LANDSCAPE'S TIME BENCHED NEXT (2026-10-03)

The rebound's spacing, MEASURED (run 19; the belts' design §14): the game's rebound floors four times (−0.125 m a node per
rebound); without the floors the land over 1 000 m settles from a spacing of 12.5 Myr (28.7–30.0 % down to 1.6 Myr) and
the gate passes with a matched rebound (29.09 / 29.06 %). The old plains, RESEARCHED (§15): Earth's old plains stand at a
mean of 485 m, the home planet's at 105–114 m before its belts rise; they do not erode too fast, they are low because
nothing raises them again for 4.8 Gyr (30 % of Earth's continental area was last raised under 0.35 Ga ago, Artemieva
2006). The owner ruled:

1. **THE EXACT REBOUND GOES INTO PHASE 2'S SOLVE** (*"Yes: exact, ≤ 12.5 Myr"*): the rebound without its floors, each
   node's fraction of a sixteenth carried, at a spacing of 12.5 Myr or finer — a resolution cure with no knob.
2. **BENCH THE LANDSCAPE'S TIME** (*"Bench the landscape's time"*; ruling B37 item 1): each plate's plains erode only since
   its ground was last raised; a reworking law gives each plate its raise time, with Earth's measured continental ages
   (Artemieva 2006) as the calibration body, replacing the plates' uniform age share (a lawful one-time draw of an
   unrecoverable history, ruling T9); read the old plains against Earth's 485 m.
3. One commit now, on `game`, no push.

**Example.** A plate of the home planet whose ground was last raised 300 Myr ago keeps young, high plains; a plate last
raised 2 Gyr ago has worn its plains low; a pilot crossing from one to the other sees the step in their ages, as on Earth
between a young platform and an old shield.

## B46. THE LANDSCAPE'S TIME GOES INTO PHASE 2 WITH THE LAKES' CURE; THE LAKES NEXT (2026-10-04)

The landscape's time, BENCHED (runs 20–21; the belts' design §15): each plate's ground erodes only since its raise under
the reworking law (`λ` = 1.019 per Gyr, Artemieva 2006); the old plains rise from 310 m (median 93 m) to 586–680 m (median
392–467 m) against Earth's 485 m (349 m); the mountains fall from 19.9 to 11.6 %; the land turns to tablelands (66–69 %
against Earth's 45.5 %); and the gate fails by the lakes (1 → 2 routings a pass move the land over 1 000 m 28.7 → 32.8 %,
all in the nodes held by a lake: a lake's level is set at a routing and fixed while the sweeps cut around it). The owner
ruled:

1. **THE LANDSCAPE'S TIME GOES INTO PHASE 2** (*"Yes, with the lakes' cure"*), together with the lakes' cure, because the
   gate must pass first.
2. **CURE THE LAKES** (*"Cure the lakes"*): a lake's level follows its outlet inside the sweep — when the sweep cuts the
   outlet, the lake's level falls with it — so the result stops depending on how often the solve routes; then the gate
   is measured again with the landscape's time.
3. One commit now, on `game`, no push.

**Example.** A river cuts the rim of an old crater lake on the home planet; in the same step the lake's surface falls
with its outlet, and the streams that feed the lake cut down to the new shore, instead of waiting for the next routing to
learn that the lake is lower.

## B47. THE LAKES' CURE GOES INTO PHASE 2; THE GATE'S TOLERANCE STATED; THE MOUNTAINS NEXT (2026-10-04)

The lakes' cure, MEASURED (run 22; the belts' design §15): a lake's level follows its outlet inside the sweep; the routing
dependence is gone (1 / 2 / 4 routings a pass: the land over 1 000 m 27.8 / 27.3 / 26.5 %, the old plains 564 / 554 / 553 m)
and the whole law set passes from 214 to 414 passes within about 2 points on every share and 5 % on the old plains'
height. The converged world: land over 1 000 m about 27–29 % (Earth 20.8 %), mountains about 11–13 % (Earth 2.39 %), the
old plains about 553–584 m (Earth 485 m), plains / tablelands about 21 / 67 % (Earth 52 / 45.5 %). The owner ruled:

1. **THE LAKES' CURE GOES INTO PHASE 2'S SOLVE** (*"Yes, in phase 2"*): a lake's level follows its outlet inside the
   sweep; the deposit fills each lake up to its level now — with the base cure, the ice cure, the exact rebound and the
   landscape's time.
2. **THE GATE'S TOLERANCE** (ruling B39 item 1, stated — *"2 points, 10 %"*): at N and 2N passes, and at twice the
   routings, every share (mountains, land over 1 000 m, plains, tablelands) agrees within 2 points and every height (the
   old plains' mean and median, the relief at 50 / 90 / 99 %) within 10 %. The current law set passes.
3. **NEXT: THE MOUNTAINS** (*"The mountains"*): measure which cause carries the 11–13 % (the belts, the edges of the
   widened plateaus, the craters), then research each one's law; the parked Andean margins are part of it.
4. One commit now, on `game`, no push.

**Example.** A second solve of the home planet with twice the steps and twice the routings shows a pilot the same old
plains within a tenth of their height and the same share of mountains within two points — so what the pilot sees is the
laws' answer, and the next work is to make that answer's mountains as rare as Earth's.

## B48. THE MOUNTAINS MEASURED; THE BELTS' SHAPE RESEARCHED NEXT (2026-10-04)

The mountains by cause, MEASURED (run 23 and the Earth instrument's run 4; the belts' design §16): the belts and their
plateaus carry 88 % of the home planet's mountains — they cover about Earth's share of the land (17.7 % against Earth's
orogens' and arcs' 16 %, CRUST 2.0) but are 49–68 % mountains against Earth's 8–12 %, and stand 1–1.8 km higher; the old
plains match Earth's (516 / 318 m against 485 / 349 m); the craters are minor (398 stamped, 1.2 % of the mountains — the
earlier "43 % of the land near a crater" counted craters a raise had erased, a readout flaw now fixed). The owner ruled:

1. **RESEARCH THE BELTS' SHAPE** (*"Research the belts' shape"*): why Earth's orogens at 8 km are only about 12 %
   mountains and 1.8 km high — the belt's cross-section (the critical-taper wedge, Davis, Suppe & Dahlen 1983), a
   plateau's low inner relief (Tibet), the forelands, and the Andean margins' height law (the parked A2) — compared with
   the bench's belt today (a smooth bump over two flexural parameters, a force-balance plateau with steep edges); then
   bench the laws found.
2. One commit now, on `game`, no push.

**Example.** On Earth a pilot crossing the Himalaya and Tibet flies over a steep front, then a high plateau whose inside
reads as tablelands at 8 km; on the home planet the same crossing reads mountains across half the belt. The research
asks which law makes a belt's inside a plateau or a foreland rather than a field of peaks.

## B49. THE BELT AS A CRITICAL WEDGE WITH A PLATEAU, BENCHED NEXT (2026-10-04)

The belts' shape, RESEARCHED and their slopes MEASURED (the belts' design §17; run 24): Earth's young belts read a median
steepest slope of 3.2 % at 8 km, their mountains in one narrow steep band a flank, their insides plateaus (Tibet's interior
96.5 % tablelands); the home belts read 7.7–10.8 %, about 3.4 times steeper in every height band; the joint law's steady
state explains the size (a node draining its own 67 km² under ~1 mm/yr of uplift stands near 10 %) — the ±240 km bump lifts
the whole belt at once, and the widened plateaus are cut by rivers that reach the sea. The owner ruled:

1. **BENCH THE WEDGE AND THE PLATEAU** (*"Wedge and plateau"*): replace the ±240 km bump with a belt that grows like a
   critical wedge (Roe et al. 2008) — the front moves out as the belt takes in rock, its surface slope set by the critical
   taper (Davis, Suppe & Dahlen 1983, calibrated on Taiwan), its crest rising to the force-balance ceiling, and a plateau
   beyond — so the uplift sits at the front, as on Earth; in the same run, read where the plateaus' rivers end (the sea or
   a closed basin).
2. One commit now, on `game`, no push.

**Example.** A collision on the home planet grows a ramp of about 2° toward the incoming plate and a steeper flank toward
the other; when its crest reaches the force balance's height, the extra rock widens a flat plateau behind it, and a pilot
crossing it climbs one front, flies over the plateau, and descends one flank.

## B50. THE CRITICAL WEDGE GOES INTO PHASE 2; A LEVEL PLATEAU NEXT (2026-10-04)

The belt as a critical wedge, BENCHED (run 25; the belts' design §17): each margin's cross-section a taper wedge sized by its
rock (Roe et al. 2008; Davis, Suppe & Dahlen 1983's taper calibrated on Taiwan), its crest to the force-balance height, a
plateau behind it — the mountains fall 11.7 → 5.4–6.2 % (Earth 2.39 %), the ramps near Earth's (the collision belts 20–30 %
mountains, the Andean 13–16 %), and the gate passes; the plateaus carry about 64 % of the mountains left, because each
plateau node stands at its old platform's height plus the force height, so the plateau copies the platform's tilt and
about 90 % of its land drains to the sea. The owner ruled:

1. **THE CRITICAL WEDGE GOES INTO PHASE 2'S BELTS' LAW** (*"Yes, in phase 2"*), replacing the ±240 km bump and the
   force balance's widening.
2. **NEXT: A LEVEL PLATEAU** (*"A level plateau"*): the plateau's surface stands at one level along its margin — the lower
   crust flows until the plateau is level (Clark & Royden 2000) — never copying each node's old platform; then read whether
   the dry plateaus' lakes close under the solve's own water budget, so inward drainage follows from the existing lake law
   with no new constant.
3. One commit now, on `game`, no push.

**Example.** The plateau behind a home-planet collision stands at one height from end to end, as Tibet does; where the air
over it is dry, its streams end in closed lakes instead of cutting to the sea, and a pilot flies over a flat high plain.

## B51. THE LEVEL PLATEAU AND THE WATER'S OWN PATHS GO INTO PHASE 2; THE ANDEAN MARGINS' LAW NEXT (2026-10-04)

A level plateau and the water's own paths, BENCHED (runs 26–30; the belts' design §17): one level a convergent pair takes
the mountains 6.20 → 5.45 % (5.24 % at 414 passes) and the gate passes; the joint law reads the RAIN (Adams et al. 2020:
`Q = A·R`, "the product of drainage area and mean upstream rainfall"), so the budget's runoff is not its water (the old
plains would stand at 1.1–1.2 km); the law's own rain on the water's own paths — a closed lake ends its rivers, the lakes
are the budget's standing water, a closed basin keeps its rock and fills from its floor — changes the mountains little
(5.80 %; 5.56 % at 414), raises the old plains (median 356 m against Earth's 349 m, mean 593 m against 485 m) and the land
over 1 000 m (25 → 32 %), widens the closed basins that reach under the sea (2.7 → 7–8 % of the land) and slows the solve
by about 30 %; inward drainage does not follow from the lake law on the wedge's smooth plateaus (Earth's closed plateau
basins are contractional: ranges rise across the rivers' paths in a dry climate, Sobel et al. 2003). FOUND: 87 % of the
plateau land stands on Andean margins (8.8 % of the land, about half the mountains left; the central Andes' plateau is about
0.44 % of Earth's land) — the registered Andean interim, whose return waited for the gate's convergence. The owner ruled:

1. **THE LEVEL PLATEAU GOES INTO PHASE 2'S BELTS' LAW** (*"Yes, in phase 2"*), with the wedge: each convergent pair's
   plateau stands at one level, the area-weighted mean of its wedge nodes' platform plus force height (Clark & Royden 2000).
2. **PHASE 2'S EROSION FOLLOWS THE WATER'S OWN PATHS** (*"Yes, in phase 2"*): after every routing the solve's lakes' budget
   and water tree give the receivers; the discharge is the joint law's own rain on the area that truly drains to each
   node (a closed lake ends its rivers); the lakes in the passes are the budget's standing water (the sweep skips only
   water and cuts a closed hollow's dry rim; the deposit fills a lake only up to its water); and the rock that reaches a
   closed hollow stays in it, filling it from its floor to one level, never over its spill. Ruling B8 (the rivers follow
   the water) now holds in the passes as at the solve's end.
3. **NEXT: THE ANDEAN MARGINS' LAW** (*"The Andean margins' law"*): research, then bench, a law for the Andean margins'
   rock and ceiling in place of the registered interim (Norabuena et al. 1998's share at every ocean-under-continent
   margin for its whole window, the collisions' force as its ceiling).
4. One commit now, on `game`, no push.

**Example.** A home-planet river that runs off a dry range into a closed salt lake no longer cuts the gorge below the
lake's rim as if its water went on; the rock it carries stays in the lake's basin and fills it. A pilot who flies inland
from a coast where an ocean plate dives under the continent will cross the plateau the margin's own law builds — on most
of Earth's such coasts, one range and no plateau.

## B52. THE BUILDING STARTS NOW; THE ANDEAN LAW IS RESEARCHED BESIDE IT (2026-10-04)

After runs 9–30 of phase 0's belts' bench, the owner asked: *"You are doing investigations for quite a lot, when the
implementation part will start?"* Every ruled law of phase 2 has no open question left except the Andean margins' law,
which has a registered interim. The owner ruled (*"Build now, Andean beside"*; amends B51 item 3's order):

1. **THE "BEFORE" RECORD FIRST**: today's numbers on the pinned stands, headless (no window), as the baseline every later
   phase's census compares with. The other phase-0 items (the climate bench M0-9, the rest of M0-4, the window session)
   move into the phases that use them.
2. **THEN PHASE 1** (the ground step design §5.1): the flat directions (Barnes, Lehman & Mulla 2014's two fields, one
   potential) and the smooth rebound (B37 item 3), with the G-MEAN gate.
3. **THEN PHASE 2'S MACRO CHANGE** with every ruled law (B39's convergence gate; B43 the cured base and the joint law; B44
   the ice cure; B45 the exact rebound; B46–B47 the landscape's time and the lakes' cure; B42/B41 the crust partition and
   the collision's slowing; B50 the critical wedge; B51 the level plateau and the water's own paths), each in the
   generator's own integer form under the float fence (SL10 clause 4: the copy's powers, exponentials, logarithms and
   tangents get integer forms), one change at a time with its census.
4. **THE ANDEAN MARGINS' LAW IS RESEARCHED BESIDE THE BUILD** by a read-only agent; its bench and its build join phase 2
   as one change. Until then the registered interim stands.

**Example.** The pilot's next landing on the home planet comes after phase 1 (the flats drain without the grid's lean);
after phase 2 the ranges are critical wedges, the plateaus level, and a dry range's rivers end in closed salt basins.

## B53. BUILD PHASE 2, THEN ONE LOOK AT THE END RESULT (2026-10-04)

Phase 1 was built and checked (generator 23: the flats' potential, the smooth rebound; the census
`docs/investigation/2026-10-04/phase1_census.txt`), and its pictures were offered for the owner's look. The owner:
*"It's very hard to judge at the moment - I didn't see the mountain region or anything else. If we still need to build
in the phase 2, let's do it and then look at the end result please."* So:

1. **PHASE 2 IS BUILT NEXT**, every ruled law in the generator's own form (B52 item 3), one change at a time with its
   census; phase 1 stays as built under it.
2. **THE OWNER'S LOOK COMES AT THE END RESULT**, with stands that hold a MOUNTAIN REGION and the other kinds of country
   in frame — never only the plains around today's five picture stands. The frozen picture references stay until that
   look; phase 1 and phase 2 are judged together.
3. No commit until the owner asks for one.

**Example.** The next pictures the owner sees stand over a collision belt's wedge, an Andean plateau, the old plains and
a coast of the solved home planet, each before and after, instead of five views of the same plain.

## B54. THE GATE'S SENSITIVITY: THE CURE FIRST, THEN A NOISE RULE; 214 PASSES UNTIL THE CURE (2026-10-05)

Phase 2's census and the gate's cause were measured (the census document's gate section; DEFERRED D-TERRAIN-10): a defect
was found and cured in the game's solve (17 % of all the rock the rivers cut vanished past the closed hollows' spills; now
a hollow full of rock passes the rest on and the rock is kept exactly); with the rock kept the land's heights agree from
414 to 814 passes but not from 214 to 414; and the plains' share carries its own noise of about 2.6 points at one
resolution (the chaos test: the axis's last pass 4 % longer), over B47's 2-point tolerance — the young plateaus'
drainage layout is sensitive. The owner chose:

1. **THE CURE FIRST**: find whether the sensitivity is numerical (the suspect: the routing rations how fast a valley
   captures flat plateau ground — the solve without the water's own paths converges), and cure it if it is.
2. **THEN A NOISE RULE**: each reading's own noise measured at one resolution; where it exceeds the tolerance, N and 2N
   passes agree within that noise.
3. **214 PASSES STAY** until the cure (a cure may make the heights converge on the solve's own axis).

**Example.** Plate 10's plateau, raised 223 Myr ago, is dissected by one valley system in one run and by a valley a node
away in another; the cure must make how fast the valleys capture the plateau a fact of the law, not of the routing's
spacing.

## B55. THE BAND FROM THE ARTIFACT'S HEAD (SL6 YES); THE LEVEL HANDOVER AND THE FAR CULL MEASURED NEXT (2026-10-05)

The skyline's walls, cracks and lids were measured on the pictures' probe: phase 2's summits rise over the band's top
(+9.3 km on the home planet; the solved field reaches +12.0 km), where a chunk's halo reads air and its core reads rock.
The client holds the artifact's head and its coarse levels whole but the fine heights only in the tiles near the eye, so
no host can scan the whole field but the shard. After plain explanations (the owner: *"If we go with 2, will it be the
same on all machines? … will it produce 'waves' while ship is flying?"*; *"What is the AAA MMO games approach?"*; *"Will
the quality significantly improve, if we will go with more detailed?"*), the owner: *"Agree, go"*:

1. **THE BAND'S TWO ENDS IN THE ARTIFACT'S HEAD (SL6 YES)**: the shard states the solved ground's lowest and highest
   point once; every host — the shard, the gateway, the client — reads them from the head and none computes its own, so
   the band is one value on every machine and never changes while a ship flies (it changes once, when the artifact
   lands, as the solved ground already does).
2. **THEN MEASURED, PLANET-WIDE, HEADLESS**: the level-of-detail handover's pops on steep ground (the slope law the solved
   ranges break by up to six times) and the far summits the culling drops.
3. **PER-TILE OR PER-POINT RANGES** (the AAA terrain pattern: bounds travel with the data) only where that measurement
   shows a defect, with their measured price.

**Example.** A summit of the belt 12 km over the home planet's radius is built whole — no wall at its chunk's edge, no
flat lid — and every machine builds the same chunks, because each reads the same two heights from the head.

## B56. THE SOLVE'S AXIS IS 414 PASSES (2026-10-05)

B54's cure was looked for and measured (the census's gate section items 12–14): a second defect in the rock's way was found
and CURED — a full hollow whose side's water ran back into it sent the rest round for ever (a bench run spun 90 minutes);
now the rest passes each hollow once and no rock is lost (six runs: no way refused). The sensitivity itself is NOT
NUMERICAL: the chaos twins' spread on the plains share is 1.4 / 1.6 / 5.0 points at 214 / 414 / 814 passes (plate 10's
young plateau carries it), so no finer axis cures it. Under the noise rule (B54 item 2: the tolerance the larger of B47's
and the reading's own twin spread; the axes compared by their pairs' means) the gate FAILS 214 → 414 on the heights beyond
their noise (land over 1 km −3.0 points, the old plains' mean −11 % and median −16.5 %, plate 5 −24 %) and PASSES 414 → 814
on every reading (every share within 0.4 points, every height within 4.5 %). Asked which axis, with the price (every first
solve about 1.6 times as long: the home planet about 22 → 35 minutes, the desert world about 35 → 57), the owner chose
*"414 steps (Recommended)"*:

1. **THE SOLVE'S OWN AXIS IS 414 PASSES** — the mixed axis twice as fine as today's (the last pass 0.25 Myr, the longest
   12.5 Myr, the climate's spacing in years kept); B54 item 3's 214 passes retire. B39's gate stands: 414 against 814.
2. **THEN THE WORLD MOVES ONCE**: the game's schedule, the generator's version and the artifact key's generation to 25,
   the pins re-recorded; then the census and the pictures on the three bodies, and the owner's one look (B53).

**Example.** A pilot who lands on the home planet's old plains finds them at the height the laws give, not 70 m higher
because the solve took long steps; and a second solve with twice the steps shows the same plains, while the rivers on
plate 10's young plateau may run a valley over, as real young rivers do.

## B57. PHASES 1 AND 2 LOOKED AT; R2 NEXT, ITS SLICE 0 FIRST (2026-10-06)

Generator 25 was built, checked (the release pin gate, the bench's control, a cluster's shard on the same digest) and shown
on the 32 pinned stands of the three bodies beside generator 22 (the owner's page; the census's generator-25 table). The
pictures showed the large forms moved — the ground under the fixed eyes rose by up to 12.5 km where the belts and plateaus
stand, a range now on the desert world's skyline — and the near ground still dominated by the dune-like noise under the
8 km grid (B6's root), the views from 150 km mostly haze, the moon unmoved. Asked for the look and the next step, with the
recommendation R2 (one eroded 1 km level sent to players), the owner: *"Yes, proceed"*:

1. **THE LOOK AT PHASES 1 AND 2 IS GIVEN** (B53's one look at the end result); the world stands at generator 25. This is not
   G-LOOK: the final look comes at the ground step's end (B35).
2. **R2 IS NEXT, IN THE GROUND STEP DESIGN'S ORDER** (`docs/investigation/2026-10-02/ground_step_design.md` §5.2): ITS
   SLICE 0 FIRST — the bench (M2-1: R1's loop as the control; the new operators without caps under B23; the bake's rate;
   the fine relief under G-MEAN) and a shaded relief at 100–150 km on the three bodies for the owner's look (B8 item 3),
   before any bake service, any world change or any data crossing a realm. The questions the design holds for R2 (Q5's
   parts, Q6 the far hand-over, Q8 the prebake, the SL6 asks A1 and A2) come to the owner with their measured numbers at
   the slice that needs them.
3. No commit until the owner asks for one (B53 item 3 stands).

**Example.** The next picture the owner sees is a shaded relief of a 524 km tile of the home planet's belt from the bench:
valleys a few kilometres apart that join toward the sea, where today's pictures show rounded dunes. Nothing in the game
changes until the owner rules on what that picture and its numbers show.

## B58. THE MACRO ROUTING'S GRID LEAN CURED FIRST, BEFORE R2's BAKE (2026-10-06)

R2's slice 0 measured on the erosion bench (the owner's page https://claude.ai/artifact/LnTGvq541tsrib68TvFGyd): the 1 km
joint law passes Hack's law on the belt tile (n 0.29 → 0.52); on a smooth cone with no grid in it, D8 runs the water down
the grid's rays (the valleys' lean 52 %, none 22 %), D∞ gathers its valleys into an eight-armed star (its dispersion), and
Rho8 cuts valleys at every angle (24 %); and the generator-25 macro ground carries the grid's mark on every pinned tile —
straight trunks with side valleys at 45°, coasts stepping along the node rows, regular bands on the belt tile — which any
1 km ground keeps, since the 1 km level holds each 8 km node's mean. Asked what comes first, the owner: *"I would take the
recommendation which will remove the strait or 45 percent angled rivers (or staicased), as it hurts believability"*:

1. **THE MACRO ROUTING'S GRID LEAN IS CURED FIRST.** Rho8 (Fairfield & Leymarie 1991: one receiver of the D∞ facet, chosen
   with the facet's angle as its chance by the node's own hash — the method phase 1 already uses on the flats) in the macro
   solve's water routing and in its erosion sweep; measured in the bench copy first (the macro ground's shaded relief and
   grid lean on the pinned tiles and on the cone, the census, the convergence gate at 414 against 814 passes), then built
   as generator 26 (a new solve, new pins, the gate again). AMENDS B11's D∞ for the macro passes: the cone shows D∞'s star.
2. **THE TARGET IS THE OWNER'S LOOK**: no straight rivers, no rivers at 45°, no staircased rivers or coasts. The readings
   (the valleys' grid lean, G-GRID by class) report it; the shaded relief shows it; a cause the routing does not remove
   (the stepped coasts may have their own) is measured and brought back with its numbers.
3. **THEN R2's 1 km BAKE** on the clean macro ground; slice 0 continues (the steady state, the duration).

**Example.** Today a river on the home planet's old plains runs 60 km due south in a straight line, with side rivers joining
it at exactly 45°. After the cure the same river meanders with the ground's own slope, and its side rivers join it at the
angles the land gives them; the 1 km valleys then cut into that river's own bends.

## B59. THE FIRST LAND'S RELIEF AND MARGINS BENCHED; THE WORLD MOVES ONCE (2026-10-06)

B58 item 2's causes were measured and brought back (the owner's page https://claude.ai/artifact/LnTGvq541tsrib68TvFGyd,
sections 5–6; the status file's 2026-10-06 entries): the descent's Rho8 takes the rivers on a lattice line 32.7 → 22.5 %
(none 22.2 %) and the straight runs of 82 km or more 10.5 → 2.5 %, and the two marks that remain have ONE ROOT — the first
land. 87 % of its nodes stand on an EXACT FLAT (deep in a continent the crust share is exactly one, so the Airy height is
one number for the whole plate), and it holds no relief between the 8 km node and the affinity noise's shortest wave
(375 km). The bench's history of the Andean tile shows the first rivers born straight on that smooth ground and kept by
their own valleys for 1.4 Gyr; a ±12 cm tie-breaking diagnostic does not move them. The stepped coasts are the plates'
steps one node wide (21.9 % of the boundary coastline stepped against 0.4 % inside a plate; each node's cell mean 8.4 %;
diagnostic margins of ±40 / ±80 km 3.2 / 1.4 %). A read-only research agent
(`docs/investigation/2026-10-06/platform_margin_research.md`) found NO published law for a platform's relief when its
erosion starts (the best-founded choice a named crust-thickness scatter, Earth's stable continents its calibration), the
margin laws by kind, and that the per-plate crust scatter [0.7, 1.4] names no source and is about 5.6 times Earth's
stable continents' spread. The owner chose every recommendation:

1. **BENCH THE FORMS OF THE FIRST RELIEF, THEN THE OWNER CHOOSES FROM THE PICTURES**: (a) a named crust-thickness scatter
   inside each plate through the model's Airy isostasy; (b) the same scatter through flexure (the body's own elastic
   thickness and gravity); (c) the older landscape's relief by Earth's measured topography spectrum. Each is read for the
   exact-flat share, the rivers' lean and straight runs, the Andean tile's picture, the old plains' relief against
   Earth's readings (a check, never a target) and the convergence gate.
2. **THE MARGINS BY KIND, BY THEIR PUBLISHED LAWS**: each node holds its cell's mean of the plate terms; a rifted margin's
   width by the necking instability (Fletcher & Hallet 1983, as Chenin et al. 2018 apply it); an Andean coast over the
   crossing of the plate interface and the upper plate's Moho (Ruff & Tichelaar 1996; the dip 23 ± 8°, Heuret et al.
   2011); a transform margin at Earth's measured necking of about 50 km (Mercier de Lépinay et al. 2016), a named
   calibration until a law exists.
3. **THE PER-PLATE CRUST SPREAD**: the bench also measures a SOURCED spread (Earth's stable continents') beside today's
   [0.7, 1.4], and shows the steps where two continental plates meet.
4. **THE WORLD MOVES ONCE**: generator 26 = the descent's Rho8 + the chosen relief + the margins, with new pins and the
   gate (B39, B56), then R2's 1 km bake on the clean ground (B58 item 3).

**Example.** Today the plate under the Andean tile starts as one flat at 3 489 m, and its first rivers run due west in
straight lines that its plateau keeps 1.4 Gyr later. With a first relief the same plate starts with low swells and hollows
a few hundred metres high; its first rivers wind between them, and the plateau rises over valleys that bend. Its coast no
longer steps one node at a time: the continent's crust thins toward the trench over the forearc's own width.

## B60. THE FIRST RELIEF IS THE OLDER LANDSCAPE'S, BY EARTH'S SPECTRUM (2026-10-06)

B59's bench round was measured (the owner's page, section 7; the status file's 2026-10-06 entry): every world solved over
5 Gyr with Rho8, the margins by kind, each node's cell mean and the sourced spread, and one of three first reliefs, each also
at twice the passes. The readings: rivers on a grid line (a) 19.2 %, (b) 23.3 %, (c) 19.4 % (none 22.2 %); straight runs of
82 km or more from 1.0 / 4.0 / 1.1 % of the river nodes (Rho8 alone 2.5 %); the old plains' relief at 110 / 1 200 km 190 /
425, 141 / 228, 175 / 269 m (Earth's stable continents 131 / 328 m, a check); the gate (414 → 828 passes) closest to passing
for (a), two readings over the tolerance for (c); on the Andean plateau (a) removes the bands and (c) keeps some. The
recommendation was (a); the owner chose **(c)**:

1. **THE FIRST RELIEF IS THE OLDER LANDSCAPE'S RELIEF** — a surface field with the continents' published spectrum
   (β = 2.09, Gagnon, Lovejoy & Schertzer 2006), its size set by Earth's stable continents' height difference of 131 m at
   110 km (a named scatter for an unrecoverable history, ruling T9), weighted by each node's crust share. It joins
   generator 26 with the descent's Rho8, the margins by kind (each node's cell mean; the Andean wedge rising from the law's
   coast, the trench's inner wall) and the sourced spread (B59 item 4).
2. **THE GATE FOR THIS WORLD** (B39, B56): the 414 and 828-pass solves with the full margins, each with its twin for B54's
   noise rule, before the world moves.
3. **THE SECOND CLIFF IS MEASURED NEXT** (B58 item 2): a coast 200–345 km inside a plate, smooth on the first land, ends after
   the solve in a cliff about 3.5 km tall; today's world has it too. Its cause and its numbers come back before generator 26.

**Example.** A pilot over the home planet's old plains sees low rises and shallow basins a few hundred metres apart in
height over a hundred kilometres — the older landscape the plate carried when its erosion began — and rivers that wind
between them toward the sea, where today the same plains start as one exact flat.

## B61. THE BELTS' LAW READS THE CRUST SHARE; THE GATE'S CAUSE FIRST (2026-10-06)

The owner asked whether world (c) floods the plains (*"Wait, in C - the plain will be covered by water?"*): measured, the
first (c) run kept only 18.4 % land because the bench added the older landscape's relief after the freeboard law had solved
the continents' thickness — a defect in the bench, corrected (the law's bisection now reads the relief; (c) solves to
24.6 % land, the plains and mountains stands dry land again). B60 item 3's cliff was found: the belts' law raised its wedge
only where a node's crust share is at least one half, so the Andean plateau stopped dead at the continent's own half-share
line in a cliff about 3 km tall (also in today's world). Benched with the law reading the share continuously, both coasts of
the Andean tile draw one smooth line, the coast slope's 99th percentile falls 19° → 10°, and the twin runs tighten; the gate
(414 → 828 passes under the noise rule) passes every share, the relief and the old plains, and misses two plate means
(plate 5 −10.2 %, plate 13 −12.3 %). The owner chose both recommendations:

1. **THE BELTS' LAW READS THE CRUST SHARE CONTINUOUSLY** in generator 26: a node of crust share `s` takes in `s` of the
   margin's rock, and the room's profiles blend the continental and the oceanic profile by `s` — the cell's mean of the
   law's own variable, in place of the yes-or-no test at one half.
2. **THE GATE'S CAUSE FIRST**: the bench measures why plates 5 and 13 — old, low plains — stand 21–34 m lower on the finer
   axis (which nodes, which process) and brings the cure or a stated finding back before the world moves.

**Example.** Plate 1's continent ends southward over a hundred kilometres where its crust thins. Today the Andean plateau
stands 4 km high to the line where the crust is half continental and drops 3 km in one node; with the law reading the share,
the plateau's edge falls over that same hundred kilometres as the continent thins, and the coast below it is one line.

## B62. EIGHT SWEEPS A PASS; THE CLOSED BASIN'S CAPTURE CURED INSIDE THE SWEEP (2026-10-07)

B61 item 2's cause was measured (the owner's page, section 10; the status file's 2026-10-07 entries). Two numerical causes
carry the gate's miss on the old, low plains of plates 5 and 13: (1) THE SWEEP'S STEP — the joint law's one implicit step
per sweep under-erodes decaying high ground; with 8 sweeps a pass the 414-pass world reaches the 828-pass value on plate 5
(185 against 188 m) for about 15 % more time; (2) THE CLOSED BASINS' CAPTURE WAITS FOR THE NEXT ROUTING — with the sweep
step equal, the bench's ledger by plate shows only the rivers' cut differing (2.2 % more on plate 5, 6.5 % on plate 13 on
the finer axis); the finer axis keeps less land in closed basins from 1.5 Gyr ago on, basins open 17 % more often and 2.2 %
more rock reaches the sea, because a basin can open only when the water is routed again, once a pass. The owner chose the
recommendation:

1. **EIGHT SWEEPS A PASS** (`SUB_SWEEPS` 2 → 8; a resolution under B39, B41 item 1, B45 — the rebound's spacing finer).
2. **THE CAPTURE CURED INSIDE THE SWEEP**: as B47 made a lake's level follow its outlet inside the sweep, a closed basin's
   state follows its rim inside the sweep — when a river cuts the basin's way out below what the basin holds, the basin
   passes its water's rock on at once, not at the next routing. Designed and benched first; then the gate again (414
   against 828 passes, with the twins).

**Example.** A river on plate 13 cuts back into the rim of a dry hollow the older landscape left. Today the hollow keeps
filling with its own rock until the next routing, up to 12.5 Myr later; after the cure the hollow's rock follows the river
out in the same sweep in which the rim falls below it, on either axis.

## B63. PLATE 13's CAUSE FIRST; A SINKING FOREARC IS DEEP SEDIMENT; THE WINDOW NOW AS A PREVIEW (2026-10-07)

B62's gate was measured (the status file's 2026-10-07 entries): with 8 sweeps a pass and the capture inside the sweep,
thirteen of fourteen readings pass under the noise rule — plate 5's mean among them (+4.2 %; it failed at −10.2 % before)
— and PLATE 13's MEAN FAILS: 261.5 → 230.5 m from 414 to 828 passes (−11.9 % against the 10 % tolerance; its twins 2.7 %
apart), against −12.3 % before the cure, its loss on its belts and plateaus. Generator 26 was built in the game (not
committed, the pins not moved): its first land equals the benched world's byte for byte. A finding came with it: the
Andean trench's inner wall makes the continent's outer margin sink, and the province rule named sinking continental crust
"rift basalt" — 12 609 nodes of the home planet (generator 25: none), so a forearc strip took basalt's hardness, and the
rock map's own test ("a rift with no rifting") went red. The owner chose every recommendation:

1. **PLATE 13's CAUSE FIRST**: the bench's ledger by plate measures which process differs on plate 13 between the two
   axes (as it did for plate 5), and the cure comes back with its numbers; the world's pins wait for the gate (B39, B60
   item 2).
2. **A SINKING FOREARC IS DEEP SEDIMENT**: continental crust that sinks where plates push together fills with sediment,
   like the trench beside it; rift basalt stays only where plates pull apart. A small world change in generator 26,
   measured in the next gate run.
3. **THE WINDOW NOW, AS A PREVIEW OF GENERATOR 26**: the generator-25 cluster stops, the release binaries are built with
   generator 26, the home planet's shard solves its new artifact (about 55 minutes), and then the owner is asked to open
   the window (the window is never opened without that word). Bench runs for plate 13 run beside it; no frame timing is
   read that day.

**Example.** On Chile's coast the land between the trench and the coastal hills is a slope of mud and sand that the rivers
carry down; under this ruling the home planet's Andean forearc wears like that sediment, and a pilot finds basalt only in
the rift valleys where its plates pull apart.

## B64. THE FIRST SOLVE ON MORE CORES, THE SAME BYTES (2026-10-07)

The owner asked whether every planet solves for about an hour when a player first reaches a new system (yes, today: once
per planet in the world's life, the planets of a system in parallel, one core each; the first visitor sees the seed's
own ground replaced when the artifact lands — a seam), and then: *"Can we give more cores for passes to build the realm
for the first time?"* The answer given: the passes stay one after another (each reads the ground the one before left),
but the work inside a pass can run on many cores — the first land, the climate, the rebound and the routing's receivers by
node, the sweeps by river basin, the priority flood and the lakes' hierarchy by published parallel methods (Barnes 2017)
— an ESTIMATE of 2.5× on 10 cores for the easy steps (55 → about 21 minutes for the home planet), 4–5× with the hard
ones. The owner chose:

1. **BUILD THE PARALLEL FIRST SOLVE NOW, MEASURE AFTER**: in the game's solve, beside plate 13's running bench runs;
   its speed measured once they end (one job at a time for timings).
2. **THE SAME BYTES ON ANY NUMBER OF CORES**: every thread writes only its own nodes and every sum keeps one order, so
   the artifact's digest does not move — a pure speed change, proven by the pin gate; no world change.
3. **RUST'S OWN THREADS**: the standard library's scoped threads, no new dependency; the generator keeps its rule (the
   recipe, the seed leaf, nothing else).

**Example.** A pilot warps toward an unvisited star. Its planets start their first solves on a share of the host's cores;
the home-planet-sized world that took 55 minutes on one core takes about 20 on ten, with exactly the same rivers and coasts.

## B65. FOUR ROUTINGS A PASS; THE GATE READS THE PLATES' OLD PLAINS (2026-10-07)

B63 item 1's cause was measured (the status file's 2026-10-07 entries): with the sweep's step equal, the rivers cut 7.1 %
more on plate 13 and 10.3 % more on plate 5 on the axis with twice the routings, every other process equal; and with the
routings counted apart from the passes (a bench switch, the water routed R times a pass), PLATE 13 FOLLOWS THE ROUTING COUNT
ALONE — at 1 656 routings over the age 414 and 828 passes give its mean 214 and 215 m, its cut 36.10 and 36.19 million
km³ — and converges (each doubling adds less: +7.7 %, then +3.5 %); plate 5's old plains converge more slowly (345 → about
317 → about 299 m). Each routing finds the basins and the water's ways afresh, so more routings let the rivers capture the
old plains' hollows sooner. And a plate's whole-land mean swings with the dry basins under the sea level (plate 5's reads
61 to 365 m under one law). The owner chose both recommendations:

1. **FOUR ROUTINGS A PASS**: the solve routes the water four times a pass, each routing (with its budget) followed by two
   of the pass's eight sweeps; the uplift, the talus, the ice and the peak law stay once a pass. A world change in
   generator 26; its cost about +64 minutes a home-planet first solve on one core, which the parallel solve (B64) cuts.
   Then the gate with twins: 414 against 828 passes, both routed four times.
2. **THE GATE READS EACH TRACKED PLATE'S OLD PLAINS' MEAN** (beside the shares and the relief), never its whole-land
   mean, whose dry basins under the sea level are the water fill's later lakes and read apart.

**Example.** A river on plate 13 works headward toward a hollow in the old plains. Routed once a pass, the solve learns
that the river has reached the hollow's rim only at the next pass, up to 12.5 million years later; routed four times, it
learns within a quarter of that, and the hollow's rock follows the river out, as it would on a real old plain.

## B66. PLATE 5's CAUSE FIRST (2026-10-08)

B65's gate was measured (414 against 828 passes, both routed four times, each with its twin; the plates read by their old
plains): every share, the old plains' mean and median, the relief and plates 1, 10 and 13 pass — PLATE 13 CURED (−3.2 %)
— and PLATE 5's OLD PLAINS FAIL: 300.5 → 257.5 m (−14.3 % against 10 %; its twins 1.7 / 4.3 % apart, so a numerical
effect, not noise). Its old plains by the routings over the age: 345 m (414), 305–329 (828), 294–303 (1 656), 252–263 (3 312)
— the last step the largest, so plate 5 does not converge as plate 13 did; the finer axis also halves the sweep's step and
the uplift's steps. The owner chose the recommendation:

1. **PLATE 5's CAUSE FIRST**: 414 passes routed eight times (the routing count alone against 828 × 4) and the ledger by
   plate on both axes routed four times (which process, where, when); then the cure with its numbers. The pins wait.

**Example.** Plate 5 is the home planet's oldest continent, its plains worn for 2.6 billion years. If its plains stand 40 m
lower only because the solve took finer steps, a pilot's view of them depends on the solve's resolution, not on the laws;
the cause decides whether finer routings, finer sweeps or a law's own form cures it.

## B67. THE WEATHER STEP DESIGNED NOW, BUILT IN ITS PLACE (2026-10-08)

The owner asked, while plate 5's solves ran: *"Is there any way how we can parallelize work? Maybe we can work on something
else in the other session? Clouds?"* Three facts were stated: B35 puts the clouds in the one weather step, after G-LOOK, the
waves and the water fill, so building them now changes a ruled order; today's terrain work is uncommitted with its pins not
final, so no clean base exists for a second worktree, and cloud code touches the sky and drawing files that change holds;
and the machine runs the solves, so a client build slows them and no timing reading holds while they run. The owner chose
both recommendations:

1. **THE WEATHER STEP IS DESIGNED NOW, AS DOCUMENTS ONLY** — the almanac, the weather list, clouds and their shadows, rain and
   snow on screen, wind and lying snow, as ONE design with reviews (B35's pattern: readers, one synthesis, adversarial
   reviews, then the owner's questions), joining the parts that exist (the climate design's §8, the ground step design's
   asks A9–A12 and questions Q17–Q18). No code, no world change; the BUILD keeps its B35 place.
2. **BY AGENTS FROM THIS SESSION**: read-only on the code, writing notes and the draft into the design folder; the session
   reviews each draft against the rulings and brings the owner's questions.

**Example.** While the solve works out why plate 5's old plains sink 40 m on the finer axis, the readers collect what the
rulings already say about a storm over the home planet's plains — who steps it (the planet's own shard), how it reaches a
pilot (the weather list on its own lane), and what it may never do (touch the land's shape) — so the day the water fill is
done, the weather step starts from a reviewed design.

## B68. PLATE 5's CAUSE FOUND; BOTH CURES BENCHED FIRST (2026-10-08)

B66's runs measured plate 5's cause (the bench's ledger by plate and pass, the field dumps with each node's cause and
where its water ends, and two splitting runs): the routing count alone carries about 11 m of the 40 m; only the rivers'
cut and the rebound differ between the axes; the plains sink on the same ground (not by a change of class), most in the
high plains beside the plate's dry basins. TWO NUMERICAL PARTS: (1) THE LONG HISTORY — at 50 Myr ago the calm plains read
323 m (414 passes × 4 routings), 287 m (828 passes, coarse sweeps), 276 m (414 passes, 16 sweeps and 8 routings a pass)
and 274 m (828 passes): the finer river step with the finer routing reaches the finer axis within 3 m; (2) THE END — the
sea and the climate are re-solved every 20 passes, so near the present the sea stood still for about 225 Myr while the
young belts rose (95 % of plate 5's uplift in the last 27 Myr); one re-solve then raised the sea 53–60 m (the land 30.2 →
24.2 % of the globe), 4.8 million km² of plate 5 left the connected ocean, and that re-solve fell 17 Myr ago on one axis
and 8.6 Myr ago on the other, so the plains' last recovery (+13 to +42 m) depended on the axis. The owner chose both
recommendations:

1. **BENCH BOTH CURES**: (a) THE RIVER'S STEP — 16 sweeps and 8 routings a pass, twice today's; (b) THE SEA AND THE CLIMATE
   RE-SOLVED AT EVERY PASS, so the land's change reaches the sea when it happens, on any axis. Then the gate: 414 against
   828 passes with both cures, each with its twin; beside it the sea's cure alone on both axes. Price: about twice the
   first solve (to be measured cleanly); the runs take hours.
2. **THE BENCHES FIRST**: the coverage gate stops and starts again by itself when they end.

**Example.** Plate 5's young range closes a strait, and an inland sea the size of the Mediterranean is cut off. Today the
solve notices it only at its next look at the sea, sometimes 9 Myr later, and the plains beside the new dry basin read
30 m higher or lower for that reason alone; re-solved every pass, the sea follows the range as it rises.

## B69. THE CHEAP CURE; GENERATOR 26 CLOSES BY A FIXED LIST (2026-10-09)

B68's two gates were measured (414 against 828 passes, each with its twin, under the noise rule): THE CHEAP CURE — the sea and
the climate re-solved at every pass, today's river step — PASSES on every reading (plate 5's old plains −9.1 %, inside even
the plain 10 %; the plains share +0.78 pt); BOTH CURES (plus 16 sweeps and 8 routings a pass) FAIL on the plains share
(+2.28 pt) and the tablelands (−2.86 pt), by about the size of the noise. The noise grew with the sea every pass: one twin of
a pair can end in another state (plate 5 269 / 304 m) through a late event — the young belts cut a large sea off plate 5 in
the last 5–10 Myr. The owner chose:

1. **THE CHEAP CURE** in generator 26: the climate and the running sea re-solved at every pass (`CLIMATE_EVERY` 20 → 1);
   the river step stays 8 sweeps and 4 routings a pass.
2. **THE NOISE RULE AS RULED** (B54, B56): each reading's tolerance is the larger of B47's and its own twin spread, one twin
   an axis; the late event's sensitivity is registered as a reading.
3. The owner asked: *"we are trying to solve this for couple of weeks now, we're not proceeding with the development of the
   game for a while now. Is there any guarantee that when we do this, we're done and we can proceed with other topics
   according to our plan?"* — answered: no blanket guarantee for the later steps, each of which has its own gate; for the
   macro solve the cause hunt is over, and GENERATOR 26 CLOSES BY A FIXED LIST — (1) the cure in the game's solve with its
   documents and tests; (2) a clean timing of a first solve, one job at a time; (3) the final pins (the game's own solve:
   the golden field, the digest, the sea, the identity) and the release pin gate; (4) the coverage gate green; (5) the
   census and the pictures on the three bodies for the owner's one look. Only a defect a gate finds, or the owner's look,
   reopens it; anything else that appears is REGISTERED and does not stop the move to R2's bake unless it breaks a hard rule
   or a ruling.

**Example.** A pilot over plate 5's old plains sees them at about 265 m whether the world was solved in 414 passes or in
828: the sea now follows the young range as it rises, pass by pass, instead of jumping 53 m at one late look.

## B70. AFTER GENERATOR 26: BEVY 0.20, EVERY BENEFIT, NOTHING BROKEN (2026-10-09)

The owner: *"When you're done and we ok to proceed, we need to migrate to bevy 0.20 and make sure that we are using all
benefits that bevy 0.20 is provide, while not breaking anything we have today."*

1. **THE ORDER**: when generator 26 closes by B69's list and the owner gives the word to proceed, the next work is the move
   from Bevy 0.18 to Bevy 0.20 (amends B35's order: it comes before R2's bake). It LIFTS the owner's upgrade gate of
   2026-08-27 ("no upgrade until a ship realm is flown in a window" — met: hulls 9, 10 and 11 flown in the window, B29 and
   B63) and sets the target at 0.20.
2. **THE SCOPE**: every crate that names Bevy — `bevy_ecs` is the ECS of every shard (sim, node, connection-plane, harness),
   the client and its renderer (`bevy`, `bevy_egui`), the vendored `bevy_pbr` with its eight atmosphere changes, and every
   crate the move pulls along (wgpu, naga, glam).
3. **EVERY BENEFIT**: each feature Bevy 0.19 and 0.20 offer that serves the game is listed with its price, and the owner
   chooses which to adopt (the owner's standing rule: no new library or feature adopted alone).
4. **NOTHING BROKEN**: the whole suite, the Tier-A coverage, the process gates, the pin gates, the frozen pictures (within
   their tolerance, or the owner's look) and a clean frame reading before and after.
5. **ITS DESIGN STARTS NOW, AS DOCUMENTS ONLY**, by read-only agents of this session (B67's pattern), while generator 26
   closes; the code changes only after the owner's word.

**Example.** A pilot flies hull 10 from the home planet's plains to orbit on Bevy 0.20 exactly as on 0.18: the same picture
within the frozen references' tolerance, the same crossings, the same frame cost or better — and the new version's features
the owner chose, such as a better shadow or a faster frame, on top.

## B71. THE FROZEN PICTURES FOLLOW QUALITY (2026-10-09)

The owner: *"If pictures quality improves in comparison to frozen ones, let's use new ones."*

1. **A CHANGE THAT IMPROVES THE PICTURES RE-FREEZES THEM**: each stand's new picture is shown beside its frozen reference;
   when it holds no new defect by the gates (no hole, no seam, no pop or flicker by the eye's rule, B27) and its quality is
   better, the new picture becomes the reference; the owner sees the pairs. This amends B28/B29/B32's "the references change
   only on the owner's acceptance" for an improvement; the owner's look still judges any picture the gates cannot.
2. **A WORSE PICTURE IS A DEFECT**, never a reason to re-freeze: its cause is found and cured, then the pair is compared
   again.
3. It applies first to generator 26's pictures (the world moved; the references are from generator 22) and to Bevy 0.20's
   quiet pixel changes (linear bloom, the white-furnace fixes, the sky table's mapping; B70).

**Example.** On Bevy 0.20 the dusk stand's sky gains its new table mapping: the horizon band is smoother and nothing pops on
the flight leg, so the new dusk picture replaces the frozen one, and the owner sees both side by side.

## B72. LESS WAITING: THE FASTER SOLVE AND A PARALLEL FEATURE TRACK (2026-10-09)

The owner: *"I want to improve the way we implement things. We are in testing mode for several weeks already without any
new features implementing and most of the time we are waiting. Any suggestions to improve that, while don't compromize on
quality?"* The causes were stated as measured: one home-planet solve 1.5–4 h on the bench and four of them a gate; about
three quarters of a solve on one core (the flood, the lakes' hierarchy, the deposit); the coverage gate 6–8 h, apart from
the solves; many steps waiting on an answer; T1 putting every other feature behind the whole terrain arc. Six changes were
offered; the owner chose two:

1. **THE FASTER SOLVE**: the flood, the lakes' hierarchy and the deposit on all cores (B64's owed items; the published
   parallel priority-flood), guarded by the same-bytes gate — a pure speed change, the world's bytes unchanged. It is built
   beside generator 26's close: the game's own solve records the pins while the code is written, and the release pin gate
   then runs on the faster solve and proves both the pins and the same bytes; the clean timing measures before and after.
2. **A PARALLEL FEATURE TRACK — AMENDS T1**: a feature that does not depend on the terrain's final look may move in its own
   worktree and session, with its own gates, beside the terrain work; the owner names the feature.
3. NOT ADOPTED: standing rules for routine decisions (each decision still comes to the owner), the bench's checkpoints and a
   nightly-only coverage gate, and (not now) a rented many-core machine.

**Example.** The release pin gate that seals generator 26 solves the home planet on all cores in a fraction of today's
hour, and gives the same digest as the one-core solve; meanwhile the block store's design moves in its own session.

## B73. THE FASTER SOLVE STOPS HERE; THE ROUTING'S UNREAD WORK IS SKIPPED FOR NOW (2026-10-09)

Generator 26's close (B69's list) measured: the pins recorded by the game's own solve on one core (the digest
[0x6f92_ab73_2b8f_e622, 0xab3a_2d52_064b_b265], the sea 3 660 m, the ocean 76.04 %), and the release pin gate GREEN on all 14
cores with the faster solve — the same bytes — in 2 179 s (one core: 11 383 s while the machine paged; not a clean timing).
On 14 cores half the wall time is still on one core (the budget's merge sweep about 15 %, the receiver order 6 %, the
routing's flat walk 5 %). FOUND: in a WET body the routing's flood, flat walk, order and discharge run four times a pass and
the budget's own water tree replaces all of them before anything reads them; only the routing's ocean label is read. The
owner chose:

1. **THE ROUTING'S UNREAD WORK IS SKIPPED, FOR NOW** (owner: "Skip it for now"): in a wet body's passes the routing does only
   what the rest of the pass reads — the ocean labelled at the sea's level, an ocean node's flood level its own ground — and
   the budget's tree does the rest; the bytes stay the same (the release pin gate proves it). The census keeps the routing's
   readings from the solve's final routing. "For now": the full per-pass routing may return if a later need reads it.
2. **THE FASTER SOLVE STOPS HERE** (owner: "Stop here"): generator 26 closes by B69's list — the coverage gate once, the clean
   timing, the census and the pictures; the steps still on one core are REGISTERED (the budget's sweep split by landmass
   with one renumbering pass, the receiver order, the flat walk, the tree deal, the water tree's spill walk).
3. **DOCKER STOPPED** (owner: "Yes, stop it") for the coverage gate and the clean timing (its VM held 16.7 GB and pushed the
   machine into heavy paging on 2026-10-09).

**Example.** The home planet's shard solves its world: each pass it labels the ocean, lets the budget's water find the lakes
and the rivers, and erodes — it no longer floods the whole planet four times a pass for a tree nobody reads, and the
artifact it stores is the same, byte for byte.

## B74. FEWER, FASTER TEST RUNS — ASK FIRST; THE VISUAL TESTS OFTEN (2026-10-10)

The owner, after a coverage gate of about 15 hours (most of it whole moon solves inside the tests, run under coverage
instrumentation): *"We indeed need to find a new strategy for this — we are waiting for tens of hours instead of building
the game."* Of five offered changes the owner chose:

1. **THE FASTER COVERAGE BUILD**: the instrumented tests with light optimisation — ADOPTED, after a proof on the terrain
   crate that it reports the same misses as today's build (optimisation can merge or drop counted regions).
2. **THE SHARED TEST SOLVES**: tests that need a solved moon share one solve per kind and test binary, on all cores (test
   code only) — ADOPTED.
3. **TESTS ONLY AFTER A SUBSTANTIAL CHANGE, AND ASK FIRST** (owner: *"run those tests only after substantial changes (like
   we finished a big implementation or improvement), and I prefer being asked before we are running any tests with
   information why you think we should run it"*): no test run — a suite, a gate, coverage — starts without the owner's
   word, and each ask states why it is needed now. This replaces the habit of running the suite after every edit.
4. **THE VISUAL TESTS MORE OFTEN** (owner: *"The only tests that I want to run a bit more often (but ideally in parallel if
   possible) is the tests to make sure that we don't break visuals (glitches, flickering, etc)"*): the picture and flight
   gates that catch a glitch, a crack or a flicker run more often, beside other work where the machine allows.
5. **NOT ADOPTED NOW**: the parallel feature track ("Not now"), per-crate coverage, a rented machine.

**Example.** After the faster coverage build lands, the agent asks: "the routing change is finished; may I run the terrain
suite (about 3 minutes) and the coverage gate (about 3 hours) to prove the same bytes and 100 % coverage?" — and runs them
only on the owner's yes; the flight gate that watches the coast for flicker runs beside the work after each change to the
drawing path.

## B75. LOOK FIRST: GENERATOR 26 CLOSES ON THE WINDOW LOOK; R2 AND THE SURFACE TOGETHER; BEVY 0.20 LATER (2026-10-10)

The owner looked in the window on generator 26's solved ground (the stand at 16.3° S, hull 12 berthed beside it), and
said: *"it looked good, but it still VERY far from believable terrain … Please don't run heavy tests. I'm interested in fast
proceeding with the game development, not waiting for several weeks till gates are fully passed."* The least believable parts,
in the owner's own choice: THE SHAPES (noise bumps, no valleys that join), THE SURFACE (one look everywhere: no rock on the
steep ground, no soil, sand or snow), and NO WATER AND NO COVER. Of three orders the owner chose "Look first":

1. **GENERATOR 26 CLOSES ON TODAY'S WINDOW LOOK.** B69's last item (the census and the pictures on three bodies) is
   REGISTERED as not done; the clean timing stays skipped (B69 item 6, the owner's "Skip the timing").
2. **THE MOVE TO BEVY 0.20 WAITS** (amends B70 item 1, "before R2"): its design (4.5–6.5 weeks, 90–160 machine hours of gates,
   no change to the ground) stays ready; it starts on the owner's later word.
3. **R2 STARTS NOW, BY ITS SMALL FIRST SLICE**: one region eroded at 1 km on the bench and a shaded picture of it for the
   owner's look, before any bake service, world change or data crossing.
4. **A FIRST SURFACE LOOK BY LAW, BESIDE R2** (amends B35's order, which put the materials after R3 and the processes): rock
   on the steep ground, soil in the hollows, snow where the climate law puts it — from the ground the client already holds and
   by laws the ground step's design names; nothing placed by hand, no new data across a realm boundary without the SL6 ask.
5. **CHECKS BY LOOK**: the owner's window look and headless pictures; the heavy gates only after a large change and on the
   owner's word (B74).
6. **THE PARALLEL FEATURE TRACK: NOT NOW** (B74 item 5 stands).

**Example.** Next the owner sees a shaded picture of a 150 km piece of the home planet's belt eroded at 1 km — valleys that
join and run to the sea in place of noise bumps — and, in the window, grey rock on a belt's steep flank, soil in the valley
under it, and snow on the crest where the climate law puts it.

## B76. THE PICTURES DECIDE FIRST, ALSO DURING THE BUILD (2026-10-10)

The owner, on R2's bench pictures after the hillslope law removed the grid's two-cell stripes at 256 m: *"There are still a
lot of strait lines. Not believable in my opinion. Are you sure we are using good algorithms?"* — then, on the proposed
order: *"Order is ok, we rely on the visuals first, even when we are building the game."*

1. **THE VISUALS DECIDE FIRST**: a ground step is judged by the owner's look at its pictures before its gates; a step that
   passes its numbers and does not look believable is not done. This holds on the bench AND during the build into the game.
2. **R2's ORDER**: the literature report on straight and grid-bound channels → the three suspected causes benched one at a
   time against today's pictures (the start from the game's own fine relief, not a smooth upsample of the 8 km field;
   routing that splits the water over many neighbours; the finer cell near the viewer) → the pictures side by side with the
   straight-line share as a number → R2's build into the game only on the owner's word that the pictures are believable.

**Example.** The belt's flank at 256 m shows no grid stripes but parallel straight gullies: that picture is not done. The
next picture starts from the flank's own fine relief and splits the water, and the owner compares the two before any bake
service is built.

## B77. LANDFORMS BY LAW BELOW 8 KM; THE MACRO WORLD'S WATER AND RISE MEASURED BESIDE (2026-10-11)

The owner, on the balance's readings (the land almost still — a present erosion rate of 0.00005 mm/yr at the median — and
dry — 1.5 % of the land over 1 000 mm of rain): *"Today's reading is enough, and it's not good enough. The terrain should be
very believable"*, with FOUR NEW REFERENCE PICTURES (kept outside the repository, `~/Downloads/voxeldust_references_2026-10-11/`:
a forested valley with a lake under a jagged massif with rock towers; a canyon with a stream between rock walls; a dry grass
plain with red layered mesas under a snowy range; an aerial view of snowy peaks, forested valleys, a red rock massif and
lakes in fog). Of the offered methods the owner chose:

1. **LANDFORMS BY LAW** (AMENDS B57/B58's R2 bake and the ground step design's R2/R3 as the way the forms under 8 km are
   made): the macro world still decides WHERE each kind of country is (the belts, the plains, the coasts, the climate, the
   large rivers); below 8 km THE ONE GENERATOR makes the forms directly, at each point, on both hosts and with no bake, from
   published laws — eroded mountains from the stream law's analytic solution on a drainage network built first, cliffs,
   mesas, buttes and towers from the rock beds' hardness and the cliff law, valley floors and river corridors from the
   discharge; the laws give the numbers (relief, valley spacing, cliff height); nothing is placed by hand (B23), the far
   view follows the rules of the average and the outline, and no form flickers (B16). The grid erosion benches stay as
   measuring tools.
2. **FIRST A DESIGN WITH REVIEWS** (the four references split into landform families, each with its law, its generator
   function and its checks), THEN ONE FAMILY ON THE BENCH with pictures beside the references, in days (B76: the pictures
   decide).
3. **THE MACRO WORLD MEASURED BESIDE** (the owner: "Measure it beside"): a read-only study of why the land gets so little
   rain and why the belts barely rise today, against the laws' sources; the owner then rules whether the cure is in the macro
   laws. The shape work does not wait for it.

**Example.** A pilot over the belt sees a sandstone plateau: the generator reads the beds' hardness at each height and the
cliff law, so the hard cap stands as mesas and red towers over soft slopes; where the climate law gives rain, the river cuts a
gorge with flat meadows on its floor — the same functions on the desert world and on the moon, with their own facts.

## B78. THE RAIN LAW'S CURE WAITS FOR THE LANDFORMS' FIRST PICTURES (2026-10-11)

The read-only study of B77 item 3 (`docs/investigation/2026-10-11/macro_rain_rise_study.md`) found the land's dryness NOT
the law's honest answer: a calibration defect (the rain belt's share never renormalised, so the law cannot give back its
own calibration body) and a missing law (the seasonal circulation of a 55° tilt, allowed by B36 Q3 and never built), plus a
wrong height law; and the stillness mainly the absence of uplift outside the belts and the scale effect of the joint law
read on 8 km node falls (its lawful cure is the law at its own scale, B77). Asked when to cure the rain (a world change:
generator 27, a new first solve, ~3.5–5.5 engineer-weeks by the design's estimate), the owner chose **"Later"**:

1. **THE LANDFORMS FIRST** (B77): today's rain and today's world stand while the landforms' design and their first bench
   family are made; the rain's cure is discussed again after their first pictures.
2. **REGISTERED, NOT FORGOTTEN**: the rain belt's unnormalised share, the missing seasonal circulation, the height law and
   the rain and lift clamps (B23) stay registered defects until that discussion.
3. The present uplift map (no world change) may be measured for the landforms when their design needs it.

**Example.** The belt's windward ramp still reads 96 mm of rain a year while the first landform family is benched; its
pictures show the forms the laws make on that dry ground, and the rain's cure comes back to the owner after that look.

## B79. THE LANDFORMS DESIGN'S FIRST FOUR ANSWERS; BENCH STEP 1 ON EARTH STARTS (2026-10-11)

The landforms design, revision 2 (`docs/investigation/2026-10-11/landforms_by_law_design.md`, three adversarial reviews
answered in its §7), asked ten questions. The four that gate bench step 1, answered as recommended:

1. **Q1 — EARTH'S GROUND AS A MEASURING STICK: YES.** A bench program runs the same generator code on Earth's own 8 km
   heights and rain (Taiwan, Oregon, a Colorado Plateau tile with its published rock layers) beside Earth's real ground;
   the data stays outside the repository; nothing in the game reads it; no constant is set from it (B36 Q2, B38 item 4).
2. **Q3 — THE LAW'S OWN WATER SHIPS (SL6 YES):** one byte per node of the joint law's water (rain × area over the solve's
   tree), 8.9 MB stored for the home planet, a tile +10 % (40 960 → 45 056 B), with one new first solve when it is built;
   the bench measures it against the shipped steepness and against today's runoff byte first. (The shipped discharge byte
   is the budget's runoff, not the law's `Q`.)
3. **Q10 — THE RIVER TREE IS A LAWFUL INPUT:** the ladder reads each row's receiver slot (its "no receiver" included) and
   never a sea or lake bit or a water level; the drainage network is the ground's own, so it is no water word in the solid
   pass (B21, one-volume §2.1).
4. **Q4 — NOTHING RETIRES BEFORE THE OWNER'S LOOK:** today's fine octaves, ridged band, roughness factor and cap-rock bench
   stay until a stand passes the owner's look; then they retire only on ground the ladder reaches; the moon, the desert
   world and the dry sea floor keep today's detail until their own families exist.

Q2 (the far view past rung 9), Q5 (the tall forms' outlines), Q6 (the steep-face hand-over), Q7 (the start ground), Q8
(the diagnostic under Earth's rain) and Q9 (the beds) come at their steps. **BENCH STEP 1 STARTS**: the method on Earth,
then the owner's look (B76).

**Example.** The bench builds Taiwan's Central Range from Earth's own 8 km means and rain with the same ladder the game will
run, and sets its shaded and painted pictures beside Taiwan's real 30 m ground with the straight-valley share of each.

## B80. THE STREAM LAW ON IRREGULAR POINTS: THE LOOK GIVEN AT MAP SCALE (2026-10-11)

After weeks of grid methods that kept straight valleys, 45° directions, stripes and combs (the owner: "Clearly you are
doing something wrong"; "We are on one step for several weeks now without ANY progress"), the owner named eleven open
sources to take from. Checked (code, licence, pictures): fastlem (T. Tada, MPL-2.0) runs the stream law's steady state on
IRREGULAR points; spacesim (MIT) holds a lawful seasonal climate for any tilt; the rest are ideas only or nothing (the
status file, 2026-10-11). The owner: "Please use whatever you can please, show me the pictures for judgement". The bench
linked fastlem unmodified for its point graph and ran the joint law's own steady state on it (`S = (U/(K_lp·Q))^(1/2.2)`,
the 35° threshold law, each node's uplift solved so the fine mean equals the node's own) on Taiwan, Oregon and the home
belt. THE OWNER ON THE PAIRS: **"I like it WAY BETTER! What's next?"**

1. **THE ROOT NAMED:** the regular grid under every erosion method below 8 km; the cure is the law on irregular points.
2. **THE DIRECTION BELOW 8 KM** is the joint law's steady state on an irregular point graph, driven by the macro world's
   node means (the macro says how high, the law makes the form); the earlier ladder and grid bakes stop.
3. **THE ORDER PROPOSED** (the owner's word on it owed; work starts on item 1): (1) the bench's visible defects (the 8 km
   squares, the tree that does not settle) and a view at eye height framed like the references; (2) finer ground — the
   same law inside each point down to 2–4 m; (3) a short design for the way into the game (where the solve runs, what
   crosses — SL6 —, how two regions meet, the integer form — SL10 —), the owner's answers; (4) the build on the belt
   stand, the owner's look in the window; (5) the rain (B78) from spacesim's seasonal structure, a world change.

**Example.** The belt's 8 km nodes stand 2.5–3.2 km over the sea; the law on 590 000 points 128 m apart cuts that plateau
into branching valleys at every angle, and each node's made ground keeps the node's own mean height.

## B81. THE FINE GROUND'S WAY INTO THE GAME: THE RECOMMENDATIONS ACCEPTED, NO SEAMS, GENERIC (2026-10-11)

The design `docs/investigation/2026-10-11/fine_ground_way_in_design.md` (revision 2: three adversarial reviews answered)
asked eight questions. The owner: **"Let's accept recommendations if they are not breaking ground rules and laws and if
we don't build seams — all our solutions should be generic and reusable."** Earlier in the step: "Current rungs and all
mechanic works quite good now (but not very performant). If we can simply change the terrain generation algos, that
would be good enough. If we can optimize without compromising quality, that would be even better."

1. **The recommendations ACCEPTED, as amendments named:**
   - **Q1:** below 8 km the ground is the TILE SOLVE — each tile solved once per world version and stored. This AMENDS
     B77's "no bake: forms per point". Under the finest level the ground is that level's smooth curve until a law level
     (2–4 m) exists; no noise is added there.
   - **Q2:** the planet's own shard solves, stores and ships its tiles (SL3, B35).
   - **Q3: SL6 YES** — the fine tiles cross from the planet's shard to its own clients through the gateway (one new bulk
     part variant; the client acknowledges held tiles).
   - **Q4:** while the realm is alive, its idle share solves L1 around its own arrival places. Idle work never keeps a
     realm alive.
   - **Q5:** on a never-solved place the coarser rung stands until the tiles are live.
   - **Q6:** a tile live under a standing body moves the body with the ground over the 0.5 s ramp.
   - **Q7:** the fine step bound and the band's bound are MEASURED first (P-SWITCH, P-BAND), then chosen.
   - **Q8:** F2 AMENDED for a new fine law — it may move unbuilt ground; built ground never moves (F1).
2. **NO BREAK OF A HARD RULE OR A STANDING LAW** (review A found none). The three amendments above are the owner's own
   rulings, named.
3. **NO SEAMS.** Every place where two pieces of ground meet gets ONE generic treatment, and G-SEAM is a BLOCKING gate on
   the bench: a seam seen means no build. Revision 3 removes three seam sources revision 2 still had:
   - the far levels' straight tile edge — the far levels are made from the stitched ground;
   - the edge of the rising region — the rise fades smoothly in the map, so the law fades the gullies;
   - the coast against the sea floor's ground — the solve's coast points take the sea floor's own drawn heights.
4. **GENERIC AND REUSABLE.** ONE tile machinery (levels in rung cells; solve, store, go live, ship, read, stitch) for
   every level, every body and every landform family; the fluvial law is its first family. Craters, dunes and the sea
   floor plug into the same machinery later.
5. **NEXT: B0, the bench only, no game change.** The decisive test first: two neighbour tiles solved apart and stitched,
   beside ONE solve of both together; then the speed under the fence, the point sets, the bytes, the bounds.

**Example.** Two L2 tiles on the home belt meet along a node's edge; the bench solves them apart and stitches them by the
cut, and solves the same 16 km square once whole; the owner sees the two pictures side by side, and the build waits
until no seam shows.

## B82 (2026-10-11) — the threshold by the level's scale; the straight valleys belong to the 8 km world

The owner, on B0 step 3's first readings (the 128 m tile 65 s → 5.2 s; the design's linear hold refuted; one threshold at
both levels gives 52 % of the 128 m ground over 45°; a 40 km straight valley on the belt stand from an 8 km river along a
node column): *"Agree, let's try"*.

1. **THE THRESHOLD SLOPE BY THE LEVEL'S SCALE.** At 128 m the threshold is tan 35° (0.70: Burbank et al. 1996 read the
   threshold hillslopes at ~32–35° on 90 m relief); at 16 m it is S_c = 1.25 (Roering et al. 1999, Oregon, read at the
   hillslope's own scale). A slope averaged over a 128 m link is gentler than over a 16 m one. AMENDS the design's A6
   ("one value at both levels"), refuted by measurement (52 % of the points over 45° at 1.25 against 0.18 % at 0.70).
2. **THE STRAIGHT VALLEYS ARE A DEFECT OF THE 8 km WORLD**, cured there beside the rain's cure (generator 27, B78): where
   an 8 km river runs along a node column, each node's own mean keeps the fine valley in that column. The seeded
   displacement of the macro reads stays OFF (it bends the line, it does not cure it).
3. **THE 128 m MEAN HOLD IS B80's ROUNDS** (the coarse start, three rounds, then the additive hold); the design's one
   linear solve (§3.3, B-B4) is refuted by measurement (6 min a tile, the worst node 1.25 km off, cliffs). AMENDS §3.3.
4. **NEXT, as stated:** why some tiles settle slowly, the cost under the fence (P-COST), then step 4.

**Example.** On the home belt a 128 m tile stands at most at 35° over each link, and its 16 m tiles reach 51° on their own
short links; the straight north–south valley the 8 km river draws along one node column stays until generator 27 cures the
river in the 8 km world.

## B83 (2026-10-11) — B0 step 4's choices; the 16 m level must refine the 128 m ground

The owner, on B0 steps 3–4's numbers (the 128 m tile 3.3–6.6 s on one core; the Rice coder within the size gate; no
added chunk at 128 m; the 16 m tiles stepping up to 974 m at the hand-over to the 128 m ground): *"Agree with the fix if
it's performant, seamless and will be equal on BE and client on all devices. Please continue with your plan"*.

1. **THE POINT SET IS THE HASHED POISSON-DISK** (Matérn's type II: four hashed candidates a cell, kept unless a higher
   hashed priority stands within cell/√π) — no lean, the straight share of B80's relaxed set, the same points in every
   tile.
2. **THE 128 m TILE SERVES RUNGS 7–12** from its own mean pyramid (amends the design's 7–9; every step from rung 7 to the
   node measured under the coarser cell's own one-pixel distance).
3. **THE BAND (B55) WIDENS BY THE LAW'S BOUND**: ±0.70 × the node's half-diagonal (±4.1 km on the home planet) over the
   rows — it holds before any tile is solved and never changes in flight.
4. **THE TILE CODER IS THE ADAPTIVE RICE CODE** (JPEG-LS's; measured within the size gate, every level decoded exactly).
5. **THE 16 m FIX, ON THREE CONDITIONS — PERFORMANT, SEAMLESS, AND EQUAL ON THE SERVER AND THE CLIENT ON EVERY DEVICE:** the
   16 m solve under the 128 m ground's own drainage and its mean held over each 128 m cell, benched with the rung-step
   reading (the hand-over step under a pixel at its switch), the seam test and the time, and built only under the fence
   (the same bytes on every host: P-SAME, G-NO-DRIFT). Before B3; B2 (the 128 m level) does not wait.
6. **NEXT: STEP 5** — the plain and the belt at 128 m for the owner's look; the 16 m fix benched beside.

**Example.** A walker on the home belt sees the 128 m valleys from 100 km away; as the walker comes nearer, the 16 m
gullies appear INSIDE those same valleys — the valley floor never jumps to another place when the finer ground arrives.

## B84 (2026-10-11) — the 128 m level is the law alone

The owner, on step 5's pictures and the recommendation to drop the exact mean hold at 128 m: *"Proceed"*.

1. **THE 128 m LEVEL IS THE LAW ALONE — NO ADDITIVE HOLD** (amends B82 item 3). MEASURED: the law leaves no pit; the
   additive hold dug hollows up to 678–1 245 m deep under their spill (4 % of the points over 1 m); four other hold forms
   failed (a fill-and-hold loop never converged, the slope hold steepened 10–22 % of the points over 45°, an inner-ring hold
   made it worse). Without the hold each node's mean differs from its row by at most 1 233 m — 0.15 of a pixel where the
   rows take over (7 510 km) — every rung step stays under its coarser cell's pixel distance, the band stays inside
   ±4.1 km, and the seam between tiles stays invisible.
2. **G-MEAN BECOMES "THE SWAP TO THE COARSER LEVEL UNDER A PIXEL AT ITS SWITCH"** (amends the design's "exactly zero"), the
   same rule at every level: W16's invisible rung boundary is the law, the exact mean was only one way to it.
3. **NEXT: THE 16 m FIX** (B83 item 5), judged by the same rule at its own hand-over (rung 6 → 7: under a pixel at 117 km),
   plus the seam test and the time, under the fence.

**Example.** A pilot 7 500 km over the home belt sees the 8 km rows; diving, the 128 m tile takes over and the massif's
mean may sit a kilometre off its row — 0.15 of a pixel at that distance, so nothing on the screen moves.

## B85 (2026-10-11) — the planet's shard ships the finished tile; the corner rule

The owner, after a plain explanation (tiles, the cut, the corner problem, who joins the tiles): *"Agree with your proposal
if we don't sacrifice quality"*.

1. **THE SHARD SHIPS THE FINISHED TILE** — the tile's square already joined to its neighbours by the cut, with its coarser
   copies (2 × 2 … 32 × 32) — in place of the raw tile with half its buffer and the cut paths (the design's §4.4 amended).
   The client only reads heights; every host draws one surface; a tile carries 36 % fewer samples. The price: a tile is
   finished only once its eight neighbours are solved (on never-visited ground the first fine ground ~16 s in place of
   ~7 s; the coarser rung stands meanwhile, B81 Q5). No rule is broken: SL3 (the planet draws itself, the joining too),
   SL10 (one generator; the client reads the heights it receives), SL6 (the fine tiles' message approved in B81 Q3, the
   same message), W16 and no seams (one join, done once), B64.
2. **THE CORNER RULE** (a repair, not a choice): each tile edge's cut runs in TWO HALVES — from each of the edge's corner
   points to the edge's MIDPOINT — each corner point a pure function of its four tiles (where the four agree best within
   the cut's band), each midpoint a pure function of the edge's two tiles; so every cell of a finished tile depends only on
   the tile and its eight neighbours, and every host and every tile computes the same cut.
3. **THE CONDITION — NO QUALITY LOST:** the finished tiles are judged against the bench's own stitch at a four-tile corner
   (the slope break across every cut against the inside, and the pictures) before the build takes them.

**Example.** Four 128 m tiles of the home belt meet at one corner; the point where their ground agrees best is chosen
from those four alone; the two cuts on each side run from that point to their edges' midpoints; the finished tile ships
with its corners already joined, and every client draws the same ridge there.

**THE CONDITION MET (measured 2026-10-11, `erosion_bench --fine-corner 3,23,69`):** sixteen generator-solved belt tiles
(10 s on the M4 Pro's cores), the middle four finished by the corner rule (`fine::stitch::tile_cuts` + `finished_tile`,
4 ms a tile) against the bench's two-step stitch of the same four raw tiles, the cut's band ±56 cells (a node less the
blend, so no blend reads past a raster):

| reading | the corner rule | the bench's stitch |
|---|---|---|
| a line's largest slope break across the cuts, median / 90th / 99th | 1.165 / 1.444 / 1.669 | 1.166 / 1.445 / 1.669 |
| the same inside a tile | 1.176 / 1.421 / 1.527 | 1.177 / 1.420 / 1.527 |
| at the four-tile corner, 99th (a tile's middle 1.278) | 1.304 | 1.307 |
| the step across the finished tiles' straight edges, median / 99th / largest | 9.17 / 52.42 / 78.58 m | 9.25 / 50.17 / 78.58 m on the same lines |

The two surfaces differ on 4.9 % of the cells (where the two choose another cut through ground the raw tiles disagree on);
the maps side by side show no line at the corner in either. The finished tile through the coder: 303 KB (1.16 bytes a
sample) against the raw tile's 463 KB; its five mean levels (rungs 8–12) 115 KB; every level decoded back exactly.

## B86 (2026-10-12) — the final ground from the first frame; the loading screen over the running game

The owner, on the flats of B2's first window look (the 8 km stand-ins at their own height over the solved valleys) and
on the plain answers (the three cures A/B/C, the client's own solve, a loading screen, the bandwidth a player needs):
*"Yes please, add those. I also agree with the loading screen, but please no teleport. We need to put player at the
starting position immediately, so whole loading machinery can kick in, but show the loading screen over the gameplay in
the meanwhile."*

**Why.** Every temporary ground (the 8 km rows, or a cheaper solve on the client) differs from the final ground, so its
swap is a jump — a seam. The client's own solve is refused for the speed: each player's machine would repeat 7–8 s of
work a tile on the cores that make the picture, against ~10 ms to decode the shard's tile.

1. **THE FINAL GROUND FROM THE FIRST FRAME.** A player sees only the final ground, at the detail its distance reads: a
   finished tile's mean levels far, its full square near; each finer level refines the coarser one under a pixel at its
   switch (B84 item 2). In the normal case no temporary ground is drawn.
2. **THE ADVANCE CALCULATION.** The planet's own shard solves every fine tile of its body once per world version (the
   input word) and stores it — the same worker, the same rows (SL3, HR3). The order: the tiles its occupants and occupied
   children name; then its arrival places (B81 Q4); then the rest of the body, on the solve's share of the cores (F6).
   ESTIMATED: ~138 000 L1 tiles on the home planet, ~14 h on 7 cores; 15–60 GB stored a planet (the sea tiles unmeasured).
   OPEN at its build: how a planet nobody visits completes its solve, while idle work never keeps a realm alive (SL7,
   B81 Q4).
3. **FAR COPIES FIRST.** A tile's levels ship apart: a far tile sends only the levels its distance reads, the full square
   goes only to the near ring, and an arriving finer level refines in place. ESTIMATED ~10–15 MB around a stand in place of
   ~128 MB.
4. **SENT AHEAD WITH THE SPEED.** An occupant's reach grows with its closing speed (the movement answers of 2026-08-27,
   item 2: grow the interest radius with the closing speed, never cap the speed); the order by the time to reach (the
   way-in design §4.1).
5. **THE PLAYER'S DISK CACHE.** The client keeps every finished level it received on its own disk, keyed by the world
   version's input word and the tile; a new world version reads none of the old. On arrival the client reads its disk
   first, and the shard never sends a piece the client holds: the client's acknowledgement (B81 Q3, approved — "the
   client acknowledges held tiles") names every tile it holds, from the wire or from its disk. The cache's size is the
   player's setting (an operational number in the client's config; its default asked at the build).
6. **THE LOADING SCREEN OVER THE RUNNING GAME, AT LOGIN ONLY. NO TELEPORT, NO SPECIAL LOGIN PATH** (the login builds no
   world): the player is placed at the starting position at once; every machine (the area of interest, the solve, the
   ship, the chunks) runs exactly as in play; the client draws a loading screen OVER the running game until the ground in
   its view is complete (every wanted chunk on its final ground, no stand-in), then the screen goes. The client decides
   "complete" from what it already holds (its tile book and its chunks) — no new data crosses. (The owner's word of
   2026-09-30 already allowed "the loading screen before all meshes are loaded" at login.)
7. **THE SAFETY NET (cure B).** Where a place is truly not solved yet (a new world version, an arrival that beat the
   queue), the 8 km ground fills ONLY the empty place and never covers final ground that has arrived. AMENDS the own-height
   stand-in of 2026-09-30 for the fine level: a coarse stand-in stands at its own height only where nothing finer has
   arrived. Its price — a step at the border between solved ground and the patch while a place loads (up to ~1 km on the
   belt) — is a defect that items 2 and 4 keep out of the flight (the seam law stays asserted on every flight leg).
8. **THE BANDWIDTH (ESTIMATES, measured when items 3–5 are built):** the login ~10–15 MB (about 4 s at 25 Mbit/s); travel
   ~34 KB a km of new ground (28 km/s low over new ground ≈ 8 Mbit/s); a player's link about 10 Mbit/s at the least,
   25 Mbit/s or more comfortable. The shard's pace (8 parts of 32 KiB a tick, ~5 MiB/s a session) stays a stated pace.
9. **THE BUILD ORDER** (tests on the owner's word, B74): (1) the face-edge cut — every tile finishes, at a face's edge and
   at the cube's corner (owed by B2); (2) the safety net; then the owner's look (the flats gone); (3) far copies first;
   (4) the send-ahead; (5) the loading screen; (6) the advance calculation; (7) the disk cache.

**Example.** A player logs in on the home belt. The player stands at the start position at once, and the loading screen
covers the running game for a few seconds while the planet's shard ships the near tiles whole and the far tiles as small
copies. The screen goes; the player boards a hull and flies off fast; the far ridges are already the real ridges, coarse,
and they sharpen as the hull comes near, with no flat lid and no jump. The next evening the same player logs in again:
the tiles come from the player's own disk, and the screen goes almost at once.

## B87 (2026-10-12) — the fine ground reaches every viewer by distance, whatever realm the viewer is in

The owner, after the finding that a pilot aboard a hull over the planet received no fine tile (the planet's shard shipped
them only to its own direct occupants): *"Detailed pieces for players in a hull or any other realm that sees the planet —
please. It should be based on the distance from the rung, not in which realm I'm. And it's true for ANY realm."*

1. **ONE RULE BY DISTANCE.** What fine ground a viewer receives depends only on its distance from the ground, by the
   rung's own reach (each fine level out to the edge the client's ladder asks that level's rung at, bounded by the ground
   the eye can see) — never on which realm the viewer stands in: on foot on the planet, aboard a hull over it, in a
   station in orbit, or passing by.
2. **ANY REALM.** The same rule for every realm that draws fine ground (every body where the level applies), and for
   every viewer of it.
3. **ONE RULE, ONE CALL** (`vd_terrain::artifact::fine_needs_of_head`, read off the artifact head's three numbers):
   - every viewer OUTSIDE the realm: the gateway, which composes each session's picture (SL2's clarification: it is not a
     realm), states the viewer's VIEW of the realm — a direction and a distance from its centre, never a pose entering
     its simulation — on the existing one tile path (`ArtifactWant { view }`); the realm's shard names the fine tiles
     that view reads, solves what is missing (the view is the realm's reason, SL3: a realm draws itself, whoever looks),
     and answers them one level a record, coarse first, to the gateway's cache for the realm; the gateway serves each
     session the levels its own distance reads;
   - the realm's OWN occupants: the realm's shard, which alone holds their poses (the gateway cannot see a pose inside a
     realm), serves them by the same call at their poses, one level a record, coarse first.
   No new data class crosses and no wire arm is added (the view, the realm audience and the fine part exist).

**Example.** A pilot aboard a hull 10 m over the home belt and a walker on the ground beside it receive the same fine
tiles, the near ones whole and the far ones as their coarse copies; a pilot in orbit 2 000 km up receives the far copies
of the tiles under her view, and their finer levels as she descends.

## B88 (2026-10-12) — one path for the ground's pieces, through the gateway, for every viewer in every realm

The owner, on the report of B87's two deliveries (the realm's own occupants served by the realm's shard, every other
viewer through the gateway): *"Two ways to deliver the same pieces: no, it should be one way only — through gateway!"*;
and: *"How then picture is drawn? I can be in the hull that stands on the planet. I need all being drawn using exactly
the same machinery, despite of which realm I currently belong."* AMENDS B87 item 3.

1. **ONE PATH.** Every tile a session draws — the artifact's tiles and the fine levels alike — comes from the gateway's
   cache for the realm, chosen by the one call from the session's view of the realm. No shard ships a tile to a session
   directly; the realm's own occupants are served like every other viewer.
2. **ONE EYE, THE PICTURE'S OWN INPUTS.** The picture is drawn from two inputs: each realm's centre and facing relative
   to the realm the player stands in (the rows the gateway composes), and the player's own position inside that realm
   (the realm's own snapshot). The view of every drawn realm comes from the same two, by one formula: the eye in the
   frame of the realm the player stands in, carried into the drawn realm by its row. That eye is the avatar's own
   position for the realm the player stands in — the gateway reads it off the snapshot that realm sends the player's
   client (SL2's clarification: the connection plane is not a realm; a shard handing its own occupants to it is no
   crossing), once a beat, and the view goes back to that same realm alone — and the centre of the player's realm for
   every other realm (SL7: an occupied realm stands in for whoever is inside it; SL2: no occupant pose enters another
   realm). The proxy's error is the player's realm's own size; the fine reach carries one fine tile (64 km on the home
   planet) past its edge.
3. **ONE RULE.** The occupant-only width of the tile rule (the interest side) is gone; every viewer is named by the reach
   rule alone. The gateway's record of tiles relayed straight to a session is gone with the second path; the
   named-session relay stays for what a realm owes named sessions (slice 9's rows).
   No new data class crosses and no wire arm is added.

**Example.** A pilot sits in a hull berthed on the home belt: her eye is the hull's centre carried into the planet's
frame by the hull's row. She walks out onto the belt: her eye is now her avatar's position, as the planet's snapshot to
her client states it. Both views go to the planet's shard the same way, the shard answers both into the gateway's cache
the same way, and the same call serves her the same pieces from the same spot — there is no seam at the hull's door.

## B89 (2026-10-12) — the speed step: all five items, judged in the window

The owner, after the window look on the one delivery path (*"It looks great now"*) and the measured cost (14 526 pieces
of ground, 48 million vertices, 2.6 GB of meshes, a frame every 46 ms in the headless picture): *"Ok, do all 5 from the
speed work please. When you do the changes, please check performance, but not run full gates or anything else — we can
judge visually in the window please. I don't want to spend week on this."*

1. **ALL FIVE ITEMS**, in the order the first measurement shows: the measurement (the frame split, the count of
   visible pieces); a frame cap at the screen's refresh and the accepted render scale; smaller vertices; one draw for
   many pieces; asking only for what can be seen (the planet's horizon and the nearer hills' horizon, around the eye
   in every direction); fewer vertices on flat ground (our own simplification — no new library).
2. **CHECKS BY PERFORMANCE AND BY LOOK** — headless readings of the cost, and the owner's look in the window (asked
   each time); no full gate, no suite, no coverage run in this step.
3. **SHORT** — days, not a week.

## B90 (2026-10-12) — the most optimized version stays: the new detail rule and the reconstruction at 0.67 by default

The owner, after four window sessions on the speed step (the new detail rule with the reconstruction on and off, flying
fast and low and then at 20 km/s): *"No, it's the same for all on and off. So if the off (on any tier) performing better,
we can keep it. Here what happens — I'm flying super fast now. I guess we will not be able to do anything with that at the
moment, as we have loading limits. So let's take the most optimized version please."*

1. **THE NEW DETAIL RULE STAYS** (B89 item: the fine ground's rungs hand over by their curve's step): the level
   differences the owner saw are the same with every setting; at 20 km/s they are the LOADING LIMIT — the fine tiles land
   after the eye, so a chunk stands on the rough ground first (B86's safety net) and its edge shows against the finished
   ground. The cure is B86 item 4 (sent ahead with the speed), not a ladder change.
2. **THE RECONSTRUCTION AT 0.67 IS THE WINDOW'S DEFAULT** (amends B24's "MSAA stays the default"): MEASURED a frame every
   16.8 ms (60 a second) against 32 ms at full size with 4× MSAA; `VD_TEMPORAL=0` turns it off for a run. The headless
   capture keeps its reference defaults (its pictures change only on the owner's word, B71).
3. **THE FREEZES STAY OPEN, MEASURED**: ~2 frames a second 50–150 ms late with every setting, the terrain's own work in
   them ~5 ms and the network thread on time — the drawing side's; found by a profiler next.

## B91 (2026-10-12) — the freezes' cure: the solves below the window and the tick; a started first solve lands

THE CAUSE, MEASURED (status file, 2026-10-12 later): the window's late frames (50–200 ms, about two a second while the
ground loads) are the cores taken by TWO FAR PLANETS' FIRST SOLVES (Planet 17313999383825979787 and the desert world,
7 threads each) that start at every login and never land — the shard stops minutes after the session, long before a
solve of tens of minutes ends. The headless A/B: 247 late frames → 2 with the solving shards in the background band, the
load 30 s in both. The owner: *"Decision 1. Agree with your pro proposal, especially if we will cache solved tiles on the
client in the future. Decision 2. Agree with (a), but it should not hurt the future (c)."*

1. **THE SOLVE THREADS RUN BELOW THE TICK AND THE WINDOW**: every thread of a first solve and of the fine tiles' solve
   lowers its own class (macOS "utility", Linux nice 10) — the free cores are the solve's, a frame or a tick that needs a
   core gets it first; the bytes are the same in any class. `libc` (until now a test-only dependency, already in the
   build) is APPROVED for the shard program for this. On macOS a thread's class is NOT inherited (MEASURED), so the
   generator's helper threads take a START STEP from the host (the generator itself calls no system).
2. **A STARTED FIRST SOLVE LANDS — AMENDS SL7's LIVENESS**: a realm stays alive while it holds occupants, OR a live
   direct child, OR A FIRST SOLVE THAT HAS NOT LANDED; it states it by not reporting itself empty, so no new data
   crosses. A solve that ends without an artifact (a failed or dead solve thread) ends the reason too — never a shard
   kept for ever.
3. **IT MUST NOT HURT THE ADVANCE CALCULATION (B86 item 6, option (c))**: the rule says only that a solve which STARTED
   is finished and stored; WHEN a solve starts, and how many at once, stay (c)'s to decide. The same "work in hand"
   reason is the one (c)'s own solves (an unvisited planet booted to solve ahead, its fine tiles) will state.

## B92 (2026-10-13) — the 128 m level's rounds on a fixed drainage network

THE CAUSE, MEASURED (status file, 2026-10-13 later): one 128 m tile took 3.2–8.7 s (mean 6.5 s), and ~70 % of it was the
fine level's three rounds, which ALL ended at their pass limit (60) without settling: rebuilt every pass, the drainage
kept CAPTURING (~1 % of the points changed their receiver in every pass, a few nodes sank 4–36 m a pass), so the fine
ground's heights depended on the pass limit. The bench (`examples/fine_settle_bench.rs`) compared four methods on one
tile and showed their shaded pictures side by side. The owner: *"Yes, agree with your recommendations. Please, let's
optimize it."* — then, on the pictures: *"I think they all look amazing, so take the most optimal one pelase"*.

1. **THE FINE LEVEL'S DRAINAGE IS BUILT ONCE** (ruling B77's words: "the stream law's analytic solution on a drainage
   network built first"): the tree and its flow come from the level's start surface; each round is ONE exact pass of the
   joint law's steady state on that tree and the clamp-free half step of the rises (B23). The coarse start (rung 9) keeps
   its rebuilt rounds.
2. **THE SETTLE LAW ENDS THE ROUNDS**: they stop when no held node's mean moves more than 5 m (the coarse rounds' own
   `SETTLE_M`); the bound (180 rounds = the old method's own pass budget for this level) only guarantees an end.
   MEASURED: three tiles beside the home berth settled at 57, 60 and 75 rounds; the node means nearer their rows than
   today (on the bench tile max 509 / mean 106 m against 1 261 / 319 m).
3. **THE SLOPES IN LOGARITHMS**: the flow is fixed with the network, so each point's ln(K·q) is taken once and a round
   costs one exponential a point (the same law, the same integers on every host). MEASURED: a tile 6.5 s → 3.2 s on one
   thread; the full step of the rises (n instead of n/2) gave no speed and was not taken.
4. **THE FINE TILES MOVE ONCE** (`FINE_VERSION` 2): every stored fine tile is solved again on its first want. A FAR COPY
   STILL NEVER STARTS A SOLVE WHILE A WHOLE TILE WAITS; when no whole tile waits, the nearest named far copies are made
   too, as many at once as the work has threads (B81 Q4's idle work), so a realm at rest fills its middle distance. One
   rule serves a tile and keeps its block's raw fields in memory (a far copy's fields were dropped before its finish
   could start, and read back from the store ~1 300 times in 5 s with nothing made).

## B93 (2026-10-13) — B92 amended: the drainage built again every second round; a proven method if this fails

THE DEFECT, MEASURED (status file, 2026-10-13 later): the owner's window look showed vertical ribbed walls and a spire
~4 km from the berth, on B92's fine ground. The bench's census (every link of the point graph, three tiles beside the
berth): built only once, the drainage let the two sides of a divide grow apart — 1.0–1.7 % of the links over 63° against
0.0003–0.012 % before B92, peaks of 11.5–24.4 km against 5.5–6.5 km, up to 12 000 walls across the drainage a tile. B92's
own check read only the node means, and its pictures looked from above, so they hid the walls. The owner chose option (1)
of three: *"Let's try (1) I don't want to go incircles for several weeks again please. We can try several things, but if
nothing works, can we adopt something from the list you reviewed before?"* (the list: spacesim, planet-gen, worldgen,
SideStep, minos, ymir, platec-rs, plate-tectonics-rust, TerraForge, fastlem, planetsfactory; tectonics and World Orogen
as reference only).

1. **THE DRAINAGE IS BUILT AGAIN AFTER EVERY SECOND ROUND** (`l1::REBUILD_ROUNDS` = 2, `l1::fine_rounds`; `FINE_VERSION`
   3): the settle law, the bound, the log slopes and the half step stay. MEASURED with the game's own rounds on the same
   three tiles: settled at 78 / 78 / 132 rounds; 0.02–0.05 % of the links over 63°, 138–330 across the drainage, spikes
   ≤ 144 m, peaks 4.7–5.6 km; a whole tile 4.1–5.9 s on one thread with other work on the machine (6.5 s before B92).
   Rebuilt after every round: settled on one tile of three; after every 5th or 10th: 0.14–0.25 % over 63°.
2. **EVERY GROUND CHANGE IS JUDGED FROM THE SIDE TOO**: the census's numbers (links over 63° and 79°, walls across the
   drainage, spikes, pits, the peak) beside the pictures, and the owner's look in the window — never a top-down picture
   or a mean alone.
3. **IF THIS FAILS THE OWNER'S LOOK, A PROVEN METHOD IS ADOPTED** from the reviewed list instead of more home-made rounds
   (B80's lesson): first fastlem's own solver as it runs in its own pictures (the method B80 liked), its licence
   (MPL-2.0) and its numbers' host-independence stated for the owner's word before it enters the game.

## B94 (2026-10-13) — the flat land's two scales: the fine level's base level first, then the 8 km world's valleys

THE MEASUREMENT (status file, 2026-10-13 later; `examples/relief_scales.rs`, `fine_settle_bench lower<D>|channels<D>`,
`erosion_bench --lem-own`): the home planet's plains are flatter than Earth's flattest (5 km relief 10–25 m against
Kansas's 45 m); a fine tile drains only through the 8 km rivers' exits on its rim, each at the lower node's MEAN, so with
every node's mean held to its row no valley can cut below the mean; lowering the exits 100 / 300 m gives Kansas-like /
Tennessee-like relief numbers; the 8 km links as channels draw straight grooves (refused, B58, B76); fastlem's own solver
on our ground is flatter, not better; every variant keeps one even texture of ~1 km ridges — the 10–50 km valleys must
come from the 8 km world. The owner: *"Ok, please proceed with your plan"*.

1. **STEP 1, THE FINE LEVEL'S BASE LEVEL**: a river leaves a tile at its BED, under the node mean — by a PUBLISHED LAW with
   its own calibration body, read from what the 8 km world holds (T9, B38); Earth's tiles MEASURE how deep a river lies
   under the 8 km means and check the law, and give it no constant (B79 Q1). Built into the tile solve (FINE_VERSION 4)
   with the relief numbers and side views beside Earth's before the owner's look.
2. **STEP 2, THE 8 km WORLD'S VALLEYS (generator 27)**: on the copy of the macro solve, whether the dry world's cure (B78)
   makes the 8 km rivers cut valleys into the plains (41 km relief toward Earth's 96–129 m); the world moves once, on the
   owner's word.

## B95 (2026-10-13) — hills as hills; the 16 m level now, on all land a player walks on

THE LOOK (status file, 2026-10-13 later): the owner flew aboard hull 17 over the home planet's day-side hills (the whole
land tile (NegY, 18, 4), picked by one rule — `planet_stand sunlit`: its nodes' median 25 km relief nearest Germany's
175 m among the tiles where the star stands 25–60° up — its 128 m tiles solved before the login): *"Actually it looked
very good! Hills as hills."* The bench round before it (`planet_stand forms`, `evolve`) found the 128 m ground Earth's in
its amount of relief, its branching and its hypsometry, two to three times rougher at 250–650 m; no embedding variant,
the forward method or the soil slope changed the look. Asked what a WALKER sees (today a smooth curve between samples
128 m apart, rungs 0–6 reading the 128 m raster by Catmull-Rom), the owner: *"What about really fine ground? Do we do
that? Because when players will walk around, the quality should be amazing on all levels"* — and to the two questions
(build the 16 m level now; on all land or only where the land rises): *"Yes, let's proceed please"*.

1. **THE 128 m LEVEL'S FORM IS ACCEPTED** where the 8 km world holds Earth-like relief; its roughness at 250–650 m stays a
   registered reading, not a stop. What looked flat near the old berth is the 8 km world's flat patches (B94 step 2).
2. **THE 16 m LEVEL IS BUILT NOW** (the way-in design's build step B3, revision 4: the steady form under the 128 m
   level's channels, held per 128 m cell by its slopes, its two owed cures — cells with no slope left to the law, the
   rung 4 → 5 worst point), through the ONE generic tile machinery (B81), seamless (G-SEAM), the same bytes on every host
   (SL10), the final ground from the first frame (B86); then the 2–4 m level (B5).
3. **THE 16 m LEVEL APPLIES ON ALL LAND A PLAYER WALKS ON** — AMENDS the design's §3.6 ("L2 only where the present rise is
   above zero"): a still plain and old hills get their 16 m gullies by the same law; its cost stays local (solved around
   occupants and their arrival places, B86/B87), never a body-wide bake.
4. **THE FIRST LOOK ON FOOT** at hull 17's hills, in the window on the owner's word, judged from the side (B93 item 2).

## B96 (2026-10-14) — the 16 m level is today's ground plus the law's finer detail; the pipeline built

THE BENCH (status file, 2026-10-14): the 16 m law held per 128 m cell fought today's 128 m ground — two laws at two
levels (the 128 m ground is the river law alone; the creep at its own rate wants far gentler ground) — and left walls
(9–12 % of the 16 m links over 35°). The owner: *"Can you adjust the formula and law, so we don't break what we already
have today?"* The adjusted form, benched on hull 17's hills (each 128 m cell's mean within 5.1 m of today's, 1.49 % of the
links over 35°, no needle or cliff, the joins 12 m at the 99th after the stitch, 3.7 s a tile), was shown with the
pipeline as the next step. The owner: *"Go"*.

1. **THE 16 m GROUND IS TODAY'S DRAWN 128 m GROUND PLUS THE LAW'S DETAIL FINER THAN 128 m** — AMENDS B95 item 2's hold:
   the 16 m law (rivers and creep under the 128 m channels, the steady form settled by B93's rule one level down) is solved
   ALONE, with no hold; its raster less its own 128 m version (the box means over each 128 m cell, read back by the same
   Catmull-Rom that draws today's ground) is added to today's curve. Today's ground is kept at every scale the 128 m level
   draws; the law adds only what is finer.
2. **THE PIPELINE IS BUILT END TO END** through the one tile machinery (B81 item 4): the generator, the shard's fine work,
   the gateway's needs, the client's books — then the first look on foot (B95 item 4), on the owner's word.

## B97 (2026-10-14) — the 16 m level runs the 128 m level's own law

THE DEFECT, MEASURED (status file, 2026-10-14 later; B5's first step): on the mountain tile at hull 19's valley the 16 m
ground stood as needles and walls — 7.09 % of its 16 m links over 63°, the steepest 89°, 589 of the 621 stored tiles over
100 m off today's ground. The cause: the rate the 16 m level reads back from today's ground is the dry world's (8.6 m per
million years on the mountain), and at that rate the creep at Oregon's `D` wants hillslopes far gentler than the 128 m
river-law ground, so the law's free ground sank hundreds of metres under today's while its channel points stayed pinned at
today's height. The one-day round (the owner: "Please go") benched each part alone and then the proven method (B93 item 3):
the 128 m level's own law on the 16 m points passes both stands against Earth's 1 m lidar read at 16 m (the San Gabriel
Mountains 17.6 / 2.80 / 0.069 % of the links over 35° / 45° / 63°, the mountain tile 18.4 / 1.61 / 0.046 %; the Oregon
Coast Range 6.6 / 0.065 / 0 %, the hills tile 5.47 / 0.096 / 0.0003 %), with no needle and no wall in the views. The owner,
on the six pictures: *"Yes, I accept the cure"*.

1. **THE 16 m LAW IS THE 128 m LAW** (B80's method, B93 item 3): the joint law's steady state on the 16 m points' flow
   tree, each point draining to its one steepest lower neighbour, the rates read back from today's ground (as before), the
   rim's exits and the sea the only outlets. AMENDS B96 item 1: the creep (Roering et al. 2007), the water shared over the
   lower neighbours (Freeman 1991) and the channel points pinned under the 128 m channels leave the 16 m law.
2. **THE THRESHOLD AT 16 m IS tan 35°** (Burbank et al. 1996, the angle threshold hillslopes stand at). AMENDS B82 item 1's
   1.25 at 16 m: 1.25 is the creep law's own limit, which a hillslope approaches and does not stand at; under the river law
   alone it gave 34–40 % of the 16 m links over 35° against Earth's 6.6–17.6 %.
3. **B96's FORM STAYS**: the 16 m ground is today's drawn 128 m ground plus the law's detail finer than 128 m.
4. **THE SOLVE STOPS BY CONVERGENCE** (B39): the passes stop when no 128 m cell's mean moves more than a metre, within the
   128 m level's own bound. MEASURED on the bench: 40 and 80 passes move the link shares by under 0.2 points.
5. **ONLY THE 16 m TILES MOVE** (the 16 m level's own version): every stored 16 m tile is solved again on its first want; the
   128 m tiles stay.

**Example.** A walker on the floor at hull 19 looks up the valley side: in place of thin rock walls along every creek line
and needles on the slope, the side stands at most at the threshold angle and carries small gullies that branch into the
valley, as on the San Gabriel Mountains' 16 m ground.

**THE LOOK GIVEN (2026-10-14, the window at hull 19's valley on the built B97 ground, hull 20 berthed 40 m away as a size
reference):** *"It looks amazing!"* MEASURED in the same session: the loading screen went after ~80 s with 9 680 pieces
wanted (the day before at the same valley under the 1.25 bound: 34 232 pieces, 3 min 45 s).

## B98 (2026-10-15) — the 4 m level waits; the ground's colours by law next; then the 4 m level again with colours

THE BENCH (status file, 2026-10-15): the 4 m level (B5) under B97's law matches Earth on the mountain beside hull 19 (the San
Gabriel Mountains at 4 m) and draws rough rock and gullies, but overshoots on hull 17's hills (a comb of teeth along their
crests where Oregon's hills are smooth under soil); the channel-head fallback made walls and needles; a 4 m tile costs
9–40 s and the ring around a viewer minutes. The owner: *"Agree with your recommendation. But after colors are done, I'd
like to test 4m with colors again, maybe it will be way better."*

1. **THE 4 m LEVEL WAITS.** Its code stays (the shared solve `fine::refine`, which the 16 m level runs through byte for
   byte, the bench level `fine::l3`, the bench `planet_stand l3`); no game path reads the 4 m level.
2. **THE GROUND'S COLOURS BY LAW ARE NEXT** — B35's "biomes and materials" on the first surface look of B75 (rock by the
   soil's critical slope, soil, snow over the summer's freezing line, a first three-colour paint table): research, a design
   with reviews, the owner's questions (the art's step, B36 Q14), then the bench and the window.
3. **THEN THE 4 m LEVEL IS TESTED AGAIN WITH COLOURS** — the same bench and the window, judged by the owner's look.

**Example.** On hull 17's hills the 4 m comb read as grey teeth on grey ground; once the hills carry their soil and grass
by law and the crests their rock, the owner looks again whether the 4 m detail reads as believable texture.

## B99 (2026-10-15) — THE TERRAIN BASE FIRST: the shape and the contract the game builds on; the look after

The owner stepped back from the colours: *"Let's stop and think holistically. TO proceed building the game itself, what
needs to be done in terrain work now? As colors is not something that will survive - we will need apply textures, build
vegetation, rocks, etc. But it's all later work. At the moment we need to have the terrain base that we (ideally) will not
change much in the future."* On the recommended order the owner answered: *"1. Agree with the order, let's implement
please. 2. Should be included into the base please 3. Yes"*.

1. **THE TERRAIN BASE = THE SHAPE + THE CONTRACT.** The shape is where the hills, the valleys and the coasts are; the
   contract is what the game asks the ground at a point, the same on the server and the client (the height, solid or
   empty, which substance, where the water is). Game features build on the contract; built ground never moves after a
   later law change (B81 Q8, F2 amended), which the frozen patch makes real.
2. **THE ORDER (amends B35's order and B98 item 2):**
   1. **THE RAIN AND THE SEASONAL WINDS — GENERATOR 27** (B78's registered defects: the rain belt's share never
      renormalised, the 55° tilt's seasonal circulation missing, the rain that falls with height; B36 item 1's corrected
      climate): the bench, the pictures on three bodies, the owner's look, the world moves once, the pins. Every 8 km
      height and every fine tile reads the rain (the river's water is rain × area), so this goes first.
   2. **THE 4 m LEVEL IS PART OF THE BASE** (amends B98 items 1 and 3): its defects (the comb on the hills' crests) cured
      by law WITHOUT waiting for colours, its open questions answered, built through the one tile machinery on generator
      27's world; HR5's tests for `fine::l3` before any game path reads it.
   3. **THE ONE-VOLUME DESIGN REVISED for today's ground** (written 2026-09-28 at generator 21, before the 128 m and 16 m
      tiles): documents with reviews, beside steps 1 and 2.
   4. **THE VOLUME BUILT:** the solid pass from the finest ground with the substance of each cell by law (the bed's rock,
      the soil and sediment, the ice), then the water fill (B22 item 4).
   5. **THE EDIT SYSTEM AND THE FROZEN PATCH** (B22 item 5, F1, slice 9): an edit is a one-hop diff from the owning realm
      (SL10); built ground never moves.
   6. **STANDING, COLLISION AND DELIVERY** beside steps 4 and 5 (D-TERRAIN-11, D-TERRAIN-12, D-TERRAIN-13): the walker
      stood, a landed hull stood again, the first statement on the fine ground, a parked hull that never follows a dropped
      tile, the advance calculation, the disk cache, the 16 m (and 4 m) tiles' acknowledgement (an SL6 ask), one solved
      library per machine.
   7. **THE BASE FREEZES**; the game builds on it.
3. **THE LOOK COMES AFTER THE BASE** and does not move it: colours, textures, vegetation, rock assets, clouds and weather,
   waves, far shadows, the reference's dressing (D-TERRAIN-8). The colours design
   (`docs/investigation/2026-10-15/ground_colours_design.md`, revision 2) is PARKED as a document; its SUBSTANCE half (which
   material stands at a point: rock by the bed the surface cuts, scree, regolith, soil, snow and ice) moves into step 4,
   where textures will read the same substances later; its paint half waits for the look.
4. **THE PARKED WORK COMMITTED** (the owner's "Yes"): the colours design, the census of today's rain
   (`examples/cover_census.rs`), the two defects registered (the client's dry summer, the rock law under tan 35°).

**Example.** A player who builds a landing pad beside the river under the belt's pass stands on ground that the rain's cure
already shaped; when the grass and the rock textures arrive later, the pad and the valley around it stay where they are.

## B100 (2026-10-16) — GENERATOR 27's CLIMATE IS TODAY'S CHAIN; THE DESERT LAWS POSTPONED; THE GAME FIRST

The owner looked at the three worlds (`~/Downloads/voxeldust_rain_worlds_2026-10-15/`: today's generator 26; the first
macro world with the older chain; the second with today's chain — the evaporation cure and the heated winds; the design
`docs/investigation/2026-10-15/rain_seasons_design.md` §11.5) and said: *"I really want to proceed with the game
development, so let's postpone the desert laws for now, it looks good enough."*

1. **THE SECOND WORLD'S CHAIN IS GENERATOR 27's CLIMATE** (the owner's look given for B99 step 1): the seasons' sun, the
   latitude–longitude grid, the seasonal moist energy balance with the ice–albedo law, the cells' winds with the heated
   winds' departures (Gill), the vapour with the evaporation cure, the mountains' rain on the 8 km nodes. Its readings on the
   home planet: the land's rain 423 mm/yr on the median, 2.2 % under 250 mm, the belts' windward faces wet.
2. **THE DESERT LAWS ARE POSTPONED** (registered, not dropped): the desert's radiative sink (Charney 1975), the land's
   surface energy split and the saturation law after it, the trades' momentum mixing, the storm belts' closure. MEASURED
   cost of the postponement: on Earth's charter the chain rains on the Sahara (718–1 025 mm in July against GPCP's ~23); on
   the home planet it reads 2.2 % desert against ExoPlaSim's 3–4 %; the desert world's dryness is not yet tested by law.
3. **THE GAME FIRST**: B99's order continues — generator 27 into the game's solve (the world moves once, the pins), then the
   4 m level, the volume, the edits and the frozen patch, standing and collision, the base's freeze.

**Example.** A pilot who lands beside the home planet's belt finds its sea-facing slopes wet and its rivers fed; on Earth's
charter the same chain would still put rain on the Sahara — that waits for the desert laws, after the game's first steps.

## B101 (2026-10-16) — GENERATOR 27's CLIMATE: THE MOIST FORM, EVERY 8th PASS; THE LOOK GIVEN

The owner asked for planets "solved in minutes", chose to find the climate's many states first ("Option 1"), asked to "try
every 8th pass please, we can increase if that will make sense", and on the comparison pictures
(`~/Downloads/voxeldust_rain_worlds_2026-10-15/COMPARE_*`: today's game, the second world, the moist-form world) said:
*"Looks ok. What's next?"* (the design `docs/investigation/2026-10-15/rain_seasons_design.md` §11.5 items 5–11).

1. **THE MOIST FORM IS GENERATOR 27's CLIMATE** (amends B100 item 1's chain): the heated winds carry no lagged latent term;
   their stability is the GROSS MOIST STABILITY `M = h_T − h` (Neelin & Held 1987), `h_T` 1.06 × the season's most energetic
   cell (convective quasi-equilibrium, Emanuel 1994; Siler, Roe & Armour's ratio). MEASURED: the lagged latent heating kept
   the climate in more than one state on one ground; in this form the climate settles in 12 calls on a fixed ground and is
   one function of the ground. The land is wetter than the second world's (the median ~559 mm against 423 mm; no desert —
   the desert laws stay postponed, B100 item 2).
2. **THE NUMERICS WITHOUT A LAW CHANGE**: Anderson's acceleration (Walker & Ni 2011) for the mountains' rain and the drag;
   the mountains' small loops solved exactly; each cell's exact drag balance per round (the drag's two-speed jump cured);
   the seasons taken in turn by the cores (the same bytes on any core count); the spin-up to a stated stop.
3. **THE CLIMATE EVERY 8th PASS, THE SEA EVERY PASS**: against every pass it passes B47's tolerance on every global reading
   and on the tracked plates 5 and 13; three untracked plates' old plains read 11–15 % lower (registered). A home-planet
   solve 63 min on 7 shared cores against 2 h 6 min; the lakes' budget (one core) is now its largest part.
4. **NEXT, B99 step 1's close**: the chain into the game's solve (generator 27; the coverage tests asked for before they
   run), then the world moves once (the home planet, a moon, the desert world; the pins; the window look).

**Example.** A pilot over the home planet's belt sees the same wet sea-facing slopes and dry lee whether the planet's server
re-solved its climate every pass or every eighth — and that server finishes the planet's first solve in about an hour
instead of five and a half.

## B102 (2026-10-16) — THE SEASONS' COVERAGE TESTS WAIT (HR5 owed)

On the plan for generator 27's build (the chain into the game's solve, the coverage tests, then the world's move), the owner:
*"Let's not do (The coverage tests (HR5)), I agree with the rest. If we will run all tests, it will take ages — I want to
avoid that."*

1. **THE SEASONS MODULES' COVERAGE TESTS WAIT** (`vd_terrain::seasons`: sun, grid, balance, wind, gill, vapour, orography,
   accel, chain; HR5's 100 % region and branch): not written now; the terrain crate's coverage gate will report their misses
   until they are (registered in DEFERRED, owed before the base freezes, B99 step 7, or on the owner's word).
2. **THE REST AS PLANNED**: one local commit now; the chain into the game's solve (generator 27); the world moves once.

**Example.** The coverage gate, when the owner next runs it, lists the seasons' untested branches (a drag that stops at its
bound, a spin-up that stops at its bound) as misses; the game's solve runs them meanwhile.

## B103 (2026-10-17) — GENERATOR 27'S LOOK GIVEN IN THE WINDOW

In the window (slot 22) on generator 27's home world — the seasons' climate in the game's solve, the shipped rows read from
the solve's own last climate — the owner: *"Looks ok."*

1. **THE LOOK GIVEN** on the world the pins record (digest [0x6ac9_f81d_0b21_0db3, 0xd3b9_c08d_8919_5424], the sea 3 666 m),
   which equals the bench world of B101 byte for byte in its heights, water, receivers, discharge and provinces.
2. **THE STAND** stood 4.4 km inland of the stand rule's own (`window_stand`): the rule reads the 8 km rows only, and its
   stand (76 m over the sea on the row) stood 240 m under the sea on the 16 m floor (registered). Hull 21 berthed 80 m away.
3. **OWED, unanswered**: the star-locked body's interim (it keeps the temperature law), the generator's and the bins crate's
   tests once, one local commit.

**Example.** A walker on the new ground 305 m over the sea sees the belt's sea-facing slopes cut by valleys that the
generator-26 world did not have.

## B104 (2026-10-17) — THE 4 m LEVEL PARKED; THE WATER NEXT

On the 4 m level's price (the owner: "4m level — does it cost much of compute?") and the recommendation to park it, the
owner: *"Ok, agreed."*

1. **THE 4 m LEVEL IS PARKED** (amends B99 item 2: it is not in the terrain base). MEASURED and ESTIMATED: a 4 m tile
   20–48 s on one core, the work of a 16 m tile for a sixteenth of its area; the ring around a new place 58–150 tiles —
   about 3–15 minutes of the shard's terrain cores and 17–45 MB to the client at each place a player first visits; a whole
   planet about 17 core-years and 8 TB, so never solved ahead. Its lawful gain on this planet: 0.07 m RMS on the hills and
   0.21 m on the mountain with the soil law; the comb with the river law alone.
2. **THE 16 m GROUND STAYS THE FINEST SHAPE.** Digging and building work on the volume's own cells. The fine look near the
   eye (small chutes, rock texture) comes from the surface look (textures, normal detail), which costs no solve and no
   download. The 4 m level returns only with a lawful rock form (ledges, talus, the rock-cover share) whose visible gain
   is worth its price. Its bench code (`fine::l3`, `fine::refine::SoilLaw`, `planet_stand l3`) stays bench-only.
3. **THE WATER NEXT** (B99 step 4: the solid pass, then the water fill), on the one-volume revision's answers.

**Example.** A walker on the hills at hull 17 sees today's 16 m ground; nobody's arrival makes the planet's shard spend
minutes on a 4 m ring that would add a few centimetres.

## B105 (2026-10-17) — THE ONE-VOLUME REVISION RULED; THE GAME'S PARALLEL TRACK OPENS

On the one-volume revision's questions (`docs/investigation/2026-10-15/one_volume_revision.md` §0.7), with G-OUTLETS
counted on generator 27 (155 closed lakes, 0.29 % of the land; 1 009 spilling, 0.62 %, 77 of them ten nodes or more and
100 m deep or more), the owner chose every recommendation:

1. **Q1 (b) — EVERY STANDING WATER'S POINTS UNDER ITS LEVEL ARE OUTLETS**, read from the water word and bounded by the
   smooth base's own contour, never by node squares: every lake, closed or spilling, keeps a floor and is filled. AMENDS
   B79 item 3 (the ground's solid pass reads a water level).
2. **Q2–Q10 AS RECOMMENDED**: Q2 the water map crosses with the tile (SL6 YES, about a tenth to a sixth more data a tile);
   Q3 rivers at every level by one law, before the base freezes (a basin dug beside a river fills to its lowest joint; a
   dig leaving a step over one cell is refused); Q4 the soil's depth by the published soil law; Q5 glacier ice above the
   climate's ice line by the ice law; Q6 a built area stores its own ground, its water the newest world's, its edge at
   the hillsides' own angle; Q7 a dig reaches every viewer by distance (amends B87/B88's session rows); Q8 caves solid
   until a dig breaks in, a cave under land dry until a groundwater law exists; Q9 the shore's slide judged by the ground's
   own line under a pixel, measured first; Q10 the far map from the 8 km water now, from the tiles' own average once a
   planet is whole.
3. **ONE LOCAL COMMIT** of generator 27 and the day's work once the copy's control passes; no push.
4. **THE GAME'S PARALLEL TRACK OPENS NOW** (B72 item 2; amends B74's and B75's "not now"): its own worktree and session
   from that commit, with copies of today's solved stores — the risk tests SPIKE-6a and SPIKE-10a first, then physics on
   the terrain's solid cells, then the block record and the dig/place path. B99 STEPS 5–6 MOVE THERE (the edit system,
   the frozen patch, standing, collision, delivery); this worktree keeps the terrain: step 4 (the volume and the water
   fill), then the clouds and the weather (B35's weather step), on one contract — height, solid or empty, substance, water.

**Example.** The 231 000 km² spilling lake on the home planet keeps its floor and stands filled at its level; in the
other worktree a walker first stands on that floor by collision, not by a height rule.

## B106 (2026-10-17) — THE WATER'S LOOK FROM PROVEN OPEN SOURCE, PORTED INTO OUR OWN DRAWING; THE SEA FIRST

The owner: *"can we take some open source, maybe bevy, shaders, that will draw realistic water right away? Of course
remember about our ground rules and laws"* → on the study's recommendation, *"Please proceed"*.

1. **THE METHODS, NOT A PLUGIN.** The look is ported from permissive sources into the game's own water drawing:
   bevy-aqua (MIT / Apache-2.0; WGSL; Bevy 0.19) and GodotOceanWaves (MIT; the TMA spectrum, FFT cascades, foam from the
   displacement's Jacobian, the Atlas GDC lighting with GGX). No plugin enters the game: one needs Bevy 0.19 (B75: the
   Bevy move waits), draws flat bodies with one level each, and promises no flicker-free picture.
2. **THE LAWS THAT HOLD.** WHERE water stands and at which level is the server's water map (B105 Q2; SL10's one-hop
   diff); the shader never decides it. The water stays drawn on the ground's own lattice (W18), one shape at every
   distance (W16), no flicker or shape change between rungs (B16, B22); the waves fade with distance to normals and then
   to roughness by ONE rule with no rung in it; the temporal reconstruction gets the waves' own motion. THE WAVES ARE
   LOOK ONLY: nothing in the game reads them (no buoyancy, no physics) until a law both hosts compute alike (W3, the
   ocean's step 8o; F4: the GPU's floats differ between machines).
3. **THE ORDER:** a short study of both codes against these laws (1–2 days) → the sea first in the window on today's
   ocean (3–6 days; the old water drawing B22 switched off is measured again where it comes back) → the lakes and rivers
   when slices W1–W2 deliver the water map; the basins' base level continues on the bench beside it.

**Example.** From the coast stand the sea shows moving swell near the eye, its glints and the sky's reflection farther
out, and a calm sheen at the horizon — and the coastline stays where the server's water map puts it as the walker flies
away.

## B107 (2026-10-17) — THE SEA'S LOOK: THE FOUR ANSWERS

On the sea's look design (`docs/investigation/2026-10-17/sea_look_design.md`):

1. **THE WIND FROM THE CLIMATE** (SL6 YES): the seasons' chain's surface wind for each climate cell ships with the
   artifact (about 0.1 MB on the home planet); the weather list modulates it later.
2. **THE WAVES' DOMAIN — the owner: "What will produce the best quality please, but we should not use any seams — only
   physics, only laws produced by the planet".** No chart: the waves are a sum of plane waves in the planet's own 3D space,
   each a 1D profile of `x · d` along a fixed 3D direction (Jeschke et al. 2018, *Water Surface Wavelets*), weighted at each
   place by the local wind's directional spectrum and the depth; unresolved bands become roughness (LEADR). No blend, no
   re-anchor, no seam.
3. **NEAR 3D WAVES LATER**, after the owner's look at the light and the wave normals.
4. **THE NOTICES** in `THIRD_PARTY_NOTICES.md`; no third-party texture ships.

**Example.** On a coast where the trade wind blows from the east the near swell runs west; two hundred kilometres north,
where the climate's wind turns, the swell turns with it — through no line on the sea.


## B108 (2026-10-18) — THE SEA'S FIRST LOOK GIVEN (SLICE S1)

The owner in the window, 100 m over the sea 8 km off the coast stand, on slice S1 (the sea on the ground's own lattice, one
plain colour): *"It looks good."* The look at S1 is given; S2 (the light) is next in the sea's order. Found on the way: the
login's loading screen did not go over the sea or high up — the pieces at a ring's outer edge wait for 128 m tiles the
shard names only at a coarser level (registered; the window ran with `VD_LOADING_SCREEN=0`).

**Example.** From 100 m over the sea the walker sees the coast rise out of a dark-blue sea along one line; the sea has no
waves, no depth colour and no glint of its own yet — those come with S2 and S3.

## B109 (2026-10-18) — THE SEA'S LIGHT (SLICE S2): THE TWO ANSWERS

On `docs/investigation/2026-10-18/sea_light_design.md`:

1. **THE FLOOR THROUGH THE WATER BY THE DEPTH LAW, OPAQUE** (Q1 (a)): the sheet's colour is the medium's own law over the
   depth each water point carries — the floor's paint lit through the water, Beer–Lambert down and up (Pope & Fry 1997),
   single scatter (Morel 1974); the deep floor cut only where less than one 8-bit level of it comes through (B27's eye
   rule). No screen-space transmission.
2. **THE WIND COMPUTED BY THE PLANET'S SHARD AT LOAD** (Q2 (a)): the shard runs the seasons chain once on its stored
   ground, keeps the cells' surface wind in its own store under the artifact's digest, and ships it as one bulk part
   (SL6 yes, B107 Q1). No world change. The sun's glint reads it by Cox & Munk (1954); S3's waves read the same wind.

**Example.** At the coast stand the bay's sand shows green-blue through 2 m of water and fades into deep blue 50 m out;
the glint's width on the open sea follows the trade wind the planet's own climate blows there.

## B110 (2026-10-18) — THE SEA'S LIGHT ACCEPTED; COMMIT; THE WAVES NEXT

The owner in the window at 3 km over the coast stand, on slice S2: *"Looks amazing (and we don't have clouds for now, so I
can't judge), let's commit and move to waves please."* The look at S2 is given (the sky's part waits for the clouds); one
local commit of S1, the loading screen's cure and S2, no push; slice S3 (the waves, by B107's plane waves) next. The owner
asked whether to buy art assets with textures (ground, mountains, rocks, water): the answer is in the session, and the
art's own step stays where B99 put it (after the base), its questions per B36 Q14.

**Example.** Over the coast stand the open sea is deep navy, the glint a narrow path under the 1.9 m/s wind, the sky's
sheen stronger toward the horizon; next, the same sea moves with the wind's waves.

## B111 (2026-10-18) — THE WIND FIRST, BY LAW; THE WAVES' METHOD RE-USED FROM OPEN SOURCE

The owner in the window, 30 m over the sea 8 km off the coast stand, on slice S3 (the waves as normals): *"Looks good, but
waves definitely not like on the sea (waves are not big enough), more like on windless lake"*. MEASURED the same day
(DEFERRED, the chain's surface wind): the climate's wind at the stand is 1.9 m/s (Pierson–Moskowitz: Hs 0.08 m, 3 m waves,
Beaufort 2), the sea's median 2.9 m/s, where ExoPlaSim's home run gives the same body's sea 6.2 m/s at its lowest level
(~140 m). Then the owner: *"Please make sure you have ground rules and laws in your context and that you never break it.
Then continue to work on the waves. Please look at the open sourced ocean and waves solutions, ideally we just re-use.
Ok, let's fix the wind first if we can"*.

1. **THE WIND FIRST, IF A LAW CAN FIX IT** (amends B100 item 2 for the wind's own laws: the trades' momentum mixing and the
   storm belts' closure come forward; the desert's radiative sink and the saturation law stay postponed). The cause first:
   the chain's seasonal sea wind read part by part (the cells' law, Gill's departures) against ExoPlaSim's home run and
   NCEP's Earth — READINGS, never targets (B38, B41); then the missing law, published and applied as stated with its
   named calibration; no cap, no knob (B23). The world moves once (a new generator, the home planet solved again) only
   on the owner's word with the numbers.
2. **THE WAVES' METHOD RE-USED FROM OPEN SOURCE** where the rules allow: B106 holds (the methods and permissive code PORTED
   into our own drawing, no plugin), B107 holds (plane waves in the planet's 3D space, no chart, no seam), W16/B16 hold
   (one shape at every distance, one fade rule with no rung in it), T3 holds (the time from the universe clock), the waves
   stay LOOK ONLY. A study of the open ocean codes (their spectra and inputs, displacement, foam, far field, and what wind
   their pictures show) comes before the next wave slice.
3. **THE SEASONAL WIND (SL6) STAYS OPEN** — asked with its measured gain when the wind's law is known.

**Example.** Off the coast stand the climate blows 1.9 m/s and the sea shows glassy wavelets; once the trades' law gives the
planet's sea the wind its own spin and sunlight drive, the same sea carries waves tens of metres long, and the far coast's
sea in its windy season rougher still — with no number set by hand.

## B112 (2026-10-18) — THE WIND'S STEP 2 BUILT; THE WAVES WAIT FOR THE WIND

On the cause (`docs/investigation/2026-10-18/sea_wind_and_waves_study.md`: on Earth the chain's sea wind equals NCEP's,
4.1 m/s; on the home planet it is a third of ExoPlaSim's, 2.0 against 6.0 m/s; the mean cell 15–35× too weak, chiefly
because the balance carries energy across the equator only by diffusion, ≤ 2 PW against 8) and on Step 1's bench reading
(the cells' law: Earth unchanged, the home planet 2.0 → 2.2 m/s), the owner chose:

1. **BUILD STEP 2** — the balance lets the mean cell carry the tropics' energy (the weak temperature gradient inside the
   cells; the storms keep their diffusion outside); designed and benched against ExoPlaSim (the home planet) and NCEP and
   GPCP (Earth stays right), as READINGS (B38, B41); then THE WORLD MOVES ONCE with Steps 1 and 2 together (a new
   generator, the home planet solved again, new pins) after the owner's look at the numbers and the maps.
2. **THE WAVES WAIT FOR THE WIND** — no wave slice (S4, S5, swell) until the wind's cure lands; S3's two cures of the same
   day (the energy at the peak, the pixel's own filter) stand.

**Example.** The pilot over the home planet's tropical sea finds glassy wavelets today; once the balance lets the planet's
own cell carry its summer half's heat across the equator, the trades blow several metres a second there, and only then
does the sea's next slice raise its crests.

## B113 (2026-10-18) — THE WIND'S RESEARCH BESIDE; STEP 1 KEPT AS LAW; LAKES AND RIVERS NEXT

On Step 2's research (`docs/investigation/2026-10-18/sea_wind_and_waves_study.md` §5: no closure passes the home planet
against ExoPlaSim, Earth against NCEP and a 50 m aquaplanet against GFDL together; the lever is the sea's surface exchange
by the cells' own wind, the land's exchange and the free troposphere's outgoing heat — a two-layer intermediate climate):

1. **THE WIND'S RESEARCH GOES ON BESIDE** — read-only, in the NumPy replica of the balance; each piece tested on the three
   references; nothing enters the game until one form passes all three (B38, B41, B112).
2. **STEP 1 STAYS — IT IS LAW, NOT A STAND-IN** (the owner: *"We don't need any sims. Will it be re-used as part of the law?
   If yes, keep it, if it's wrong or is a sim, remove"*): `h_T` over the convecting tropics (quasi-equilibrium and the weak
   temperature gradient over the equatorial deformation radius, `c = N·D/π` from the body's own lapse rate and the 0.1 bar
   tropopause), the local quasi-equilibrium (`g_ms ≥ 0.06·h`), the storm belts' sign rule (the steady angular momentum, as
   `seasons::gill`). The two-layer form reads the same band. It moves the world, so it joins THE NEXT GENERATOR CHANGE; until
   then no new first solve runs on this tree's binaries.
3. **LAKES AND RIVERS NEXT** (B105, B106: slices W1–W2 — the water map in each tile, each lake at its own level, then the
   rivers), while the waves wait for the wind (B112).

**Example.** The pilot over the home planet's tropical sea still sees glassy wavelets; meanwhile the lake in the belt's
valley stands at its own level behind its outlet, and the river below it runs to the sea — and when the climate's two-layer
exchange passes its three references, the trades rise and the sea's waves with them.

## B114 (2026-10-18) — RIVERS AND THE WATER MAP FIRST; THE BASINS STAY PARKED

The owner asked for the planet's waters from above (`climate_bench art-maps … <tag>_water.png`; 1 164 lakes at the 8 km
scale, 0.9 % of the land; 360 / 24 / 0 rivers reach the sea with ≥ 100 / 1 000 / 10 000 m³/s). Two features seen there are
the 8 km world's KNOWN basin defects (DEFERRED: the deposit's one-node lines inside a filled flat basin, the "washboard";
"THE SOLVE MAKES CLOSED POCKETS NO EARTH BASIN RESEMBLES"), parked by B12. The owner: *"Rivers and water map first"*.

1. **W1–W2 CONTINUE** (the river carve, the water map in each tile, lakes and rivers drawn in the window); the basin
   defects stay REGISTERED INTERIMS and show inside some lakes (one-node dry lines, branching lakes over deep pockets).
2. **THE BASINS' CURE FOLLOWS AS ITS OWN STEP** and joins the next generator change.

**Example.** The pilot over the east continent's big lake sees thin straight islands across its shallow water — the
basin's known interim — while the rivers the next slice carves run into it from the belt.

## B115 (2026-10-18) — A LAKE STANDS AT ITS 128 m SPILL; THE FULL COUNT FIRST

THE FINDING (status file, 2026-10-18 later; `docs/investigation/2026-10-18/lake_spill_design.md`): slice W1 item 5's bench
found a perched lake at −341 m spreading into the −2 002 m basin lake under it (G-DIVIDE, 53 136 cells), and the spill count
found 10 of 40 sampled spilling lakes whose 128 m ground cuts their rim under their 8 km level (the drop 4.0 / 28.8 / 502 /
773 m at p10 / p50 / p90 / most; a lower bound). The 8 km lake stands at its brim node's height; the 128 m level holds only
that node's mean, so its valleys cut the rim. The owner, on the three questions: *"(a), then (a′) if needed"*, *"Register
it"*, *"Count first"*.

1. **THE LAW IS W11's ON THE FINER GROUND**: a still water stands at most at its lowest outlet, so a lake's FINE LEVEL is the
   lower of its 8 km level and its lowest 128 m pass to lower ground. The planet's shard computes it once per world version
   over the finished 128 m squares of the lake's tiles, keeps it in its store and writes each tile's water map with it
   (form (a)); no new data crosses (the water map crosses already, B105 Q2), so no SL6 ask. The lake's tiles solve again
   at the fine level (form (a′)) ONLY IF the side views show the smooth "bathtub ring" between the two levels.
2. **THE FAR STEP IS REGISTERED**: from rung 13 up the far map reads the 8 km level, so a lake whose level drops steps at the
   rung 12 → 13 swap; G-SWAP reads it until the advance calculation holds a whole body and the pyramid becomes the exact
   fold of the tiles (the one-volume revision §3.6, Q10). No per-realm table to the client now.
3. **THE FULL COUNT FIRST**: every lake, closed and spilling, its whole rim (every tile of the lake), on the bench, before
   the build.

**Example.** Lake #16 stands at −163 m on the 8 km world, but one 128 m valley of its brim node runs down to −936 m. Under
this ruling the shard finds that pass, the lake's water maps hold it at −936 m inside its own hollow, and the basin under it
keeps its own water.

## B116 (2026-10-19) — THE WATER'S RUNG CHANGE IS SEAMLESS; THE FAR LAKES FROM THE 128 m TILES (amends B115 item 2)

THE LOOK (the owner in the window over the basin lake, FINE_VERSION 7): *"Far view do not represent real shape of the water
areas, that's why it changes a lot when I fly closer. The rung change should be seamless also for the water"*. The causes,
read in the code: from rung 13 up the far map reads the 8 km lakes (their 8 km level, the 8 km ground's outline — the basin
lake −2 002 m far against −2 721 m near; mountain lake #688 a lake far, a valley near); on rungs 7–12 a coarse copy draws a
place wet only where its MEAN GROUND stands under the water, so a shore cell (half floor, half land) draws dry. After the
proposal was explained (two parts, the data that crosses), the owner: *"Please build both parts right away"*.

1. **PART 1 — RUNGS 7–12 (no new data)**: each coarse copy of a fine tile holds the MEAN OF THE VISIBLE SURFACE (the water's
   surface where water stands, the ground elsewhere) in place of the mean ground, and its WET SHARE decides where the water
   stands — the one-volume revision §3.6's own rule; every coarser rung shows the average of the finest shore (a new fine
   version; the records keep their three values and their size).
2. **PART 2 — RUNG 13 AND UP (SL6 YES)**: the planet's shard solves every lake's 128 m tiles once per world version (the
   advance calculation's first part, B86 item 6), keeps the fold in its store, and sends ONE LIST per planet — each 8 km node
   under or beside a lake: its index, its wet share and its mean visible surface (MEASURED on the home planet: 18 662 nodes
   under a lake, 25 089 beside one, about 300 KB raw) — from the planet's shard through the gateway to the client, once per
   world version, beside the coast mask and the wind; the client folds the coarser far levels itself. Until it exists (a new
   world version's first solves) the far lakes keep the 8 km form.
3. **THE SEA'S FAR COAST** keeps the 8 km form (folding it needs every coast tile solved), registered.
4. **B115 item 2 is amended**: the far step is no longer an accepted interim for the lakes.

**Example.** A pilot flies from orbit toward the basin: from 20 000 km the lake stands at −2 721 m with the outline its 128 m
tiles give, and at each rung change below that its shore moves less than a pixel; mountain lake #688 is a valley at every
distance.

## B117 (2026-10-19) — THE SOLVES TAKE THE IDLE FAST CORES (amends B91 item 1)

MEASURED (the planet's shard warming FINE_VERSION 9 on the owner's M4 Pro, 10 fast and 4 efficiency cores): the seven solve
threads ran at 51–53 % of a core each, 3.6 cores together, while the ten fast cores stood idle — B91's macOS "utility" class
keeps a thread on the efficiency cores even on a quiet machine. A 128 m tile took 17–32 s in the shard against about 5.5 s
on one bench thread, and the far lake list (1 959 tiles) about 2–3 hours. A test of seven spinners: "utility" 0.26 of a core
each, the default class 0.92; the default class at its lowest relative priority 0.91 alone, and 0.35 beside ten busy
default threads while they got 0.68 each. Asked with these numbers, the owner chose *"Default, low priority"*.

1. **THE SOLVE THREADS RUN IN THE DEFAULT CLASS AT ITS LOWEST RELATIVE PRIORITY (−15) on macOS** (`vd_bins::thread_class`);
   Linux keeps nice 10. The solve's bytes do not depend on its class.
2. **B91's late frames are measured again** at the owner's next window look (the window's late frames a minute at a login
   while a solve runs).

**Example.** The home planet's shard solves the basin lake's tiles on the idle fast cores, about 5 s a tile; when the owner
opens the window and flies, the window's frame takes about two thirds of any core it shares with a solve.

## B118 (2026-10-19) — THE DROWNED BASIN IS THE GAME'S LAKE FLOOR

THE LOOK (the owner in the window, FINE_VERSION 10: *"All looks good. I couldn't find any walls"*; then "Lake floors"): the
pale films and the rounded or star-shaped shores remained — under B105 Q1 (b) a lake's floor is the smooth 8 km surface, and
a lake B115 lowered stands as a thin film on it. The bench (`docs/investigation/2026-10-19/lake_floor_design.md` §0.7) showed
the drowned basin beside today's rule at the two pale places, its flat plate cured by a drainage tree inside each lake. The
owner, on the sheets: *"Drowned basin, build it"*.

1. **THE DROWNED BASIN IS THE GAME'S RULE** (`fine_source::GAME_RULE = OutletRule::Drowned`; FINE_VERSION 11): every lake's
   basin is land that drains along the lake's own tree to its deepest node (a priority flood over the lake's nodes from the
   pit; a link that leaves a tile's domain is an exit at its bed, as a river's), and the water map floods that eroded
   ground at the lake's level — B115's spill law and the lakes together unchanged. Amends B105 Q1 (b) for the lakes (the
   sea keeps its rule).
2. **THE ROWS OF COVES** (evenly spaced gullies on the ridges between a lake's arms) are judged in the window, from the side.

**Example.** The basin lake keeps its 8 km level, −2 002 m, and fills the eroded valleys of its basin with branching arms,
islands and peninsulas; its far view is the same lake.

## B119 (2026-10-19) — A LAKE'S SHORE BY ITS LAWS FIRST

THE LOOK (the owner in the window on B118, three pictures): *"The shores and not deep places have those weird effects. Plus
underwater nothing is rendered, that prevents going underwater in the future. Also, are we sure that we correctly applied
the shores formation?"* The answer given: no — the drowned basin is a flooded river landscape (a young reservoir); a
long-lived natural lake's shore follows three laws not applied (the rivers graded to the lake's level; the floor filled by
sediment with deltas at the river mouths; the waves' shoreface, by the wind and the fetch). Asked what first, the owner
chose *"Shores by law first"*.

1. **THE SHORES BY LAW FIRST**: research of the published laws (with their formulas, calibration bodies and how each reads
   a body's gravity and fluids) and of how published landscape and terrain models form lake floors, deltas and shores;
   then a short design with its prices; then the bench and the owner's look; B118 stays in the game until then.
2. **UNDERWATER DRAWING** (the floor kept where the eye is under the water, the sheet's underside, the water's medium seen
   from inside) and the shallow water's colours come after it, client only.

**Example.** A river that reaches the basin lake ends at the lake's level, builds a delta into it, and the lake's floor
beyond is flat sediment; along an open shore the waves cut a shallow bench and fill the bays between the headlands.

## B120 (2026-10-19) — THE LAKE'S SHORE AND FLOOR BY LAW: PARTS 1–2 NOW

On the short design (`docs/investigation/2026-10-19/lake_shore_laws_design.md`) the owner took every recommendation:

1. **Q1 — PARTS 1–2 NOW, PART 3 LATER**: the rivers end at the lake (Powell's base level: the land over a lake's level solved
   again with the shoreline as its outlet at that level) and the floor by sediment focusing with the wave-built shoreface
   (`h = A·y^(2/3)` to Hallermeier's closure depth, the waves from the climate's yearly wind and the lake's fetch) — both
   equilibrium forms, no age; deltas and the plan's smoothing wait for a lake-age byte the 8 km solve records at the next
   generator change (with B113 / B114's queued changes).
2. **Q2 — THE GRAIN BY THE RIVER'S COMPETENCE**: the largest grain the river moves at its mouth by the Shields threshold
   (Shields 1936), its settling velocity by Ferguson & Church 2004, `A = 2.25·(w²/g)^(1/3)` (Kriebel, Kraus & Larson 1991) —
   the body's gravity and fluid by law; a lake with no river reads its nearest inflow's.
3. **Q3 — BOTH LEVELS**: Parts 1–2 at the 128 m level, the shoreface again at the 16 m level by the same law.
4. The order stays B119's: the bench and the owner's look from the side first, then the world move (FINE_VERSION 12).

**Example.** A river from the belt ends at the basin lake's level; under the water the floor beyond the shoreface is the
basin's own; along the downwind shore a 58 m shoreface of sand falls to 1.5 m, and a small pond keeps its graded bank.

## B121 (2026-10-19) — THE LAKE'S AGE NOW: THE NEXT GENERATOR CHANGE

THE BENCH (`docs/investigation/2026-10-19/lake_shore_laws_design.md` §4): Part 1 alone changes almost nothing over the water
(the drowned basin's rivers already end at its shoreline), and the floor filled without an age to the 8 km world's own
floor brings back the round contour with wide flat mud plains. A mature lake's plan is set by the supply and the waves over
the lake's AGE. Asked, the owner chose *"Lake age now"*.

1. **THE NEXT GENERATOR CHANGE NOW**: the 8 km solve records when each node's water last rose (its lake's age, server-side,
   no new data to the client), together with the wind's Step 1 queued by B113; every body's first solve again (the home
   planet about an hour).
2. **THEN PART 3 ON THE BENCH**: the deltas fill the arms from their heads by the supply over the age, the waves cut the
   headlands by their power over the age, and the shoreface — then the owner's look, then FINE_VERSION 12.

**Example.** The basin lake rose some time ago in the 8 km world's history; over that age its rivers' sediment fills the
heads of its arms as delta plains, and its downwind headlands are cut back, so its plan is that of a lake that has stood.

## B122 (2026-10-20) — THE DELTAS INTO THE GAME, THEN THE WINDOW

THE BENCH (`docs/investigation/2026-10-19/lake_shore_laws_design.md` §5): generator 28's lake record was cured (a node is
its lake's while it stands at or under its body's level — the deposit's filled nodes had forgotten their age and rock;
solved again, the rows the same byte for byte, 23 353 records), and Part 3 was benched as `l1::OutletRule::Deltas`: the
128 m tile solved on the bedrock (each record's laid rock taken off its row), the rock laid back as deltas — each river's
share by its water, the top at the lake's level, the front at the angle its grain rests at by the Shields competence.
On four places: smooth shores and delta plains in the old lake's arms, the deep lake's drowned valleys flat valley floors,
the basin lake at −955 m against B118's −1 516 m (its word −900 m); the rock laid equals the records'; the price, the rock
moves between 8 km nodes (the far lake list carries the 128 m truth). The waves' forms need far less than any lake's age:
the age decides the deltas only. Asked, the owner chose *"Build deltas, then window"* and *"At the commit"*.

1. **THE DELTAS ARE THE GAME'S LAKE FLOOR (FINE_VERSION 12; amends B118)**: the planet's shard keeps the bedrock view once
   per world version and solves every 128 m tile on it under `OutletRule::Deltas`; the lake levels, the lakes together and
   the far lake list read the same view.
2. **THE WINDOW NEXT**: the owner's look from the side over the old lake, the deep lake and the basin lake.
3. **THE PINS AT THE COMMIT**: generator 28's home artifact digest and golden rows are recorded again only when the owner
   asks for the commit (one test run, B74).

**Example.** The planet's shard loads generator 28's world, takes the laid rock off the lake nodes once, and solves the deep
lake's tiles on that bedrock: its arms come back as flat valley floors at −295 m that the window shows from a stand on the
water.

## B123 (2026-10-20) — THE SHORES' LOOK GIVEN; TWO DRAWING DEFECTS, THEN THE COMMIT

THE WINDOW (the old lake stand): the owner first saw squared shores and far artifacts (*"maybe we need to restart
server?"* — a restart changed nothing). MEASURED: the delta tops and the shoreface band stood exactly at the lake's level,
so a centimetre of rounding turned whole 128 m blocks of plain into sheets of water. CURED: the tops at their river's
bankfull stage over the level (FINE_VERSION 15), the 16 m hold at the coarser ground (16 m version 7), after the
shoreface band (FINE_VERSION 13), the lakes' grain from their mean grade (14) and the hold by the drawn ground (16 m 6).
Asked, the owner: *"Yes, now it's better. What's next?"* and chose *"Two defects, then commit"*.

1. **THE SHORES' LOOK GIVEN** on FINE_VERSION 15 / 16 m version 7 (the deltas and the shoreface by B122, B123's cures).
2. **TWO DRAWING DEFECTS NEXT**: the pale flat squares on the far water (no ground under them in the probe and none in the
   stored tiles; the suspect, the coarse copies' visible surface read as the floor by the depth law) and the loading
   screen that never closes (stand-ins wait on finer pieces never built).
3. **THEN THE COMMIT**: generator 28, the deltas and the cures; the pin tests run once, at the commit (B122 item 3).

**Example.** From the old lake stand the near shore runs as a natural curve along a plain 0.2 m over the water; the next
work makes the far water one colour of deep water to the horizon and lets the login's screen go once the ground is whole.

## B124 (2026-10-22) — THE GROUND'S SHADE MOVES INTO A DETAIL MAP; THE GEOMETRY ONE RUNG COARSER

THE SPEED WORK (parts one to four, `docs/investigation/2026-09-24/terrain_believability_status.md`): the ground's
vertices were the GPU's frame — 59 million a look at the walker's stand, the main pass's vertex stage 27 ms and the
window's depth prepass another ~14 ms on this M4 — and the builders' load at speed. Every coarser detail rule softened
the slopes' gullies and the sunlit crests (MEASURED: a reference pixel ×2, 17 % of the pixels by more than 8 levels),
because the ground's shading WAS its vertices; the registered cure was a normal map from the ground's own tiles (DEFERRED,
"THE GROUND'S VERTICES ARE THE FRAME"). Asked what next — more optimisation, Bevy 0.20 first, or the storage — the owner
took the recommendation: *"All right, let's do shading with normal maps. Give me comparison when done. Also measure
performance on high speed flight"*; and on downloaded textures, *"If would be better to work with textures right away,
please download them from free sources"* — answered: not for this step (the map must carry the ground's OWN shade so
the pictures compare like for like; free art adds new detail, the look's own step, B99).

1. **THE DETAIL MAP** (`vd_client::detail`, `vd_client_render::detail`): every drawn piece carries its footprint's map —
   the next finer rung's columns over the piece (two to a cell: the fine level) and the piece's own (the own level), each
   texel the surface's normal (its column's surface point and its four neighbours', `vd_terrain::chunk::column_patch`,
   the very column rule the chunks read) and the narrower river's share; the shader blends the two levels across the
   fade-out band as it blends the shape, so a handover moves no shade; the rock is the slope's law per pixel. Built by
   the client from what it holds: no new data crosses any boundary (SL6 not engaged), the shape is untouched (SL10).
2. **THE GEOMETRY ONE RUNG COARSER** (AMENDS T7 rule 3 for the drawn geometry): a rung hands over where its cell stands
   TWO reference pixels (`vd_client::detail::DETAIL_PIXELS`, `ladder_view::pixel_rad`); the map carries the shade at one
   texel a reference pixel, as the vertices did. The tiles the shard and the gateway send keep the reference pixel (the
   fine level reads the finer rung's ground wherever the piece is drawn).
3. **NOT DOWNLOADED TEXTURES NOW**: free (CC0) material textures for the near ground are the look's step, after this one,
   on the owner's word.
4. **THE OWNER'S COMPARISON**: the pictures beside today's on the stands, and the fast flights' numbers beside today's.
   DELIVERED 2026-10-23 (the comparison page; the numbers in the status file); the owner: *"Commit all please"* — one
   commit with part four, no push.

**Example.** At the walker's stand a look holds 3 315 pieces and 14 million vertices instead of 13 269 and 52 million;
a slope 9 km away is drawn by rung 4's 16 m cells and shaded by rung 3's 8 m columns from its map, as rung 3's vertices
shaded it before.

## B125 (2026-10-23) — THE FAR RUNGS AT THE REFERENCE PIXEL AGAIN (FROM 890 KM)
B124's orbit check (part five, the status file) found the coarser geometry losing small water from orbit: the water's edge
is the drawn rung's (a cell is wet or dry by its share, B116) and the map cannot carry the finer rung's water without
tinting the land at every near shore, so a 12 × 6 pixel bay on the long coast was gone and the fjords blunter (0.47 % of
the orbit's pixels past 8 levels against the client before B124). Asked, the owner: *"For 'put the far rungs back at full
resolution and use the coarser rule only near the viewer …' can you do the measurements? Ideally the far view has same
details as closed ones, but of course with way lower resolution"*. MEASURED (one batch; the window's path at the walker's
stand, 200 km up, the orbit stand; pieces and the GPU frame): the reference pixel from 890 km costs nothing at the ground
(3 960 → 3 931 pieces), 2 583 against 1 664 pieces at 200 km and 1 485 against 359 from orbit, the GPU frame within its
run noise at all three, and gives the orbit the coast before B124 (0.09 %) with more relief; from 222 km or 56 km it costs
19 % / 64 % more pieces and 14 s / 26 s more login at the ground for pictures there within two runs' noise (the ranges
over the horizon hold half the ground's pieces, and the map already carries their shade). The owner took the
recommendation: *"Yes, go with full resolution please. What's next?"*

1. **FROM RUNG 11 UP A CELL HANDS OVER AT ONE REFERENCE PIXEL** (`vd_client::detail::FULL_PIXEL_RUNG`,
   `ladder_view::pixel_rad_at`; AMENDS B124 item 2, which now holds under rung 11 only): rung 11's ring reaches from where
   rung 10 hands over at two pixels (445 km) to its own reference switch (1 780 km), so every distance past 890 km is drawn
   as before the detail map, and nearer as B124 draws it. One rule for every realm and viewer (the ladder's cells are every
   body's), the tier rule, the T7 floor and the crossfade's bands all reading the rung's own pixel.
2. **OPEN, FOUND BY THE MEASUREMENT**: rung 12 is the coarsest rung that reads the 128 m tiles, so from orbit the view now
   reads them over the whole visible disc; over ground no shard has solved, those pieces stand on the 8 km rows (rough) and
   the view never counts as complete — as before B124, and at 200 km already under B124. The cure is the advance
   calculation (B86 item 6, open) or a completeness rule for the far rows' pieces; the owner's word owed.

**Example.** From 2 000 km the long coast is drawn by rung 12's 4 km cells, a pixel each, as before B124, and the bay on
it is back; at the walker's stand nothing nearer than 890 km changes.

## B126 (2026-10-23) — THE AIR'S MARCH IN EIGHT STEPS
Part six of the speed work measured the window at a full Retina screen for the first time (3194 × 1791 display pixels,
the 0.67 render scale, `VD_CAPTURE_GRID`): the per-pixel passes, not the vertices, carry the frame there — the
reconstruction 11 ms (cured to 5.8 the same day, the picture unchanged), the main pass ~10, THE SKY 5.95 ms (the air's
march, 16 steps a pixel, the engine's default). Priced with the pictures side by side: 12 steps 4.33 ms (4 % of the pixels
2–4 levels darker), 8 steps 2.96 ms (the upper sky 5–7 levels darker, the hazed ground about one level). The owner: *"For
the sky - I don't see the difference, so keep most performant"*.

1. **THE AIR IS MARCHED IN EIGHT STEPS A PIXEL** (`vd_client_render::sky::SKY_MARCH_STEPS`; the sky pass and the air's
   once-a-pixel march alike). The frozen references' sky moves with it (B71: the owner's look given on the pictures; the
   references re-frozen at the next picture gate, on the owner's word for that run, B74).

**Example.** At the full screen the sky pass costs 2.96 ms instead of 5.95 on this M4; the deep blue overhead is a few
levels darker, which the owner did not see side by side.

## B127 (2026-10-23) — THE FLAT GROUND THINNED, AT THE BUILDERS' IDLE TIME
Part seven of the speed work priced the frame's last large share — the ground's vertices, paid twice (the depth prepass and
the main pass) — and found the far edge's discard beyond reach on Metal (no clip distance in `wgpu` 27's Metal backend; the
main pass's depth write no lever), the prepass's second morph ~0.2 ms, and the ground FLAT at the drawn cell's scale
(`chunk_bench --flat-census`: 68 % of the walker's stand's 13.9 M vertices within a sixteenth of a cell of their ring's plane,
84 % within an eighth). Asked to build ruling B89's "fewer vertices on flat ground" with its two risks stated (the build's
cost per piece in a fast flight, cracks and seams), the owner: *"Build it, let's test it"*; earlier, for all of this work:
*"make sure that there is no visual degradation, including on the speed fly"*.

1. **THE THINNING** (`vd_client::thin`): a half-edge collapse by the quadric error (Garland & Heckbert 1997) — every vertex
   carries the planes of the extracted triangles it absorbs, area-weighted; a vertex is folded into a neighbour only while the
   neighbour's mean distance over those planes stands within A SIXTEENTH OF A CELL (`THIN_TOLERANCE_CELLS`) and the folded
   vertex itself within that of the surface the fold leaves, in its place AND in its morph target; no fold turns a face over
   or leaves a sliver, or changes the mesh's topology. Locked (`chunks::thin_locks`): two cells of the piece's box on every
   axis (its seams and halo), every vertex the sea sheet stands on, both ends of a quarter line's edges; rung 0 (no detail
   map) is never thinned. Unused vertices leave the buffers.
2. **AT THE BUILDERS' IDLE TIME** (`ChunkLane`: `unthinned`, `thinning`, `THINNING_PRIORITY`, `THINNING_IN_FLIGHT`): a
   piece's first build is the plain one, byte for byte (the login, the fast flight's landings unchanged); a resident piece is
   built again thinned at a class past every other (urgent, revealed, margin), at most four at a time, and lands whole in
   its own place, ONLY WHILE THE BUILDERS ARE IDLE (a build for needed ground takes every waiting thinning back), so a
   fast flight's builders build what it needs alone. `VD_TERRAIN_THIN=0` keeps every piece unthinned (the control).

**Example.** At the walker's stand the login lands 16.8 M drawn vertices as before; in the half minute after it the
builders, idle, thin them to 10.3 M and the window's frame on this M4 drops from 20.4 to 16.5 ms; a flight at 10 km/s
queues no thinning at all.

## B128 (2026-10-24) — THE SEA'S DRAWING NOW: THE HEIGHT, THE CRESTS, THE WHITECAPS, THE LIGHT THROUGH THE CRESTS
The owner, on the waves: *"I'm not happy how waves look today in general. They doesn't look like realistic sea waves at all.
So if this shader do not allow to create realistically looking waves, we should use another one"*. MEASURED (the verdict
page, `water_bench windy`, headless pictures on the window's path): the planet's own wind over its open sea is 2.3 m/s at
the median, 4.9 at the 95th percentile, 8.2 at most (the sea stand 2.25 m/s; Earth's oceans about 7) — by the fully developed
sea's law waves about 0.1 m high, whitecaps on 0.007 % of the sea; at the windiest sea (7.9 m/s) the same shader draws a
believable glint on a flat sheet: no height, round crests, no whitecaps. The plane-wave law is the one the open oceans use
(their FFT evaluates the same sum on a flat repeating square, a chart B107 refused); their seas look like seas by a 10–42 m/s
wind set by hand and by the height, crests and foam ours lacks. Asked whether to lift B112's wait and build the missing parts
now, the owner: *"Ok, proceed"*.

1. **THE WAVES' DRAWING NOW** (amends B112 item 2): the height and the sharp crests near the eye (S5; the water's orbital
   motion by linear theory, no "chop" setting), the whitecaps by law (S4; the coverage of Monahan & O'Muircheartaigh 1980
   from the wind alone, placed where the surface converges, Dupuy & Bruneton 2012), the sun's light through thin crests by
   the water's own absorption and scattering; judged at the planet's own windy seas (6–8 m/s) from the side at 5, 30 and
   300 m.
2. **B107 STANDS** (plane waves in the planet's own space, no chart, no seam; one fade rule with no rung, W16, B16); the
   frame's cost measured at every step.
3. **THE WIND'S RESEARCH STAYS BESIDE** (B113): most of the planet's sea stays calm until the wind's law and the storms' swell
   (the weather step).

**Example.** Over the windiest sea the walker at 30 m sees white horses on the steepest crests and the near swell rising and
falling; at the sea stand under 2.25 m/s the sea stays glassy, as its wind makes it.

*Built note (2026-10-24, reported to the owner, not the owner's words):* the whitecaps' coverage is the measured law WITH ITS
ONSET — Callaghan, de Leeuw, Cohen & O'Dowd (2008): none up to 3.70 m/s, W = 3.18 × 10⁻⁵ (U − 3.70)³ to 10.18 m/s, then
4.82 × 10⁻⁶ (U + 1.98)³ — in place of Monahan & O'Muircheartaigh's (1980) pure power law, which their own 1986 work and
Callaghan's data show to overstate the share under 3–4 m/s; a sea sheet whose wind never passes the onset draws without the
whitecaps' sums (they cost the calm sea stand about 2 ms).

## B129 (2026-10-24) — THE HEIGHT WAITS FOR THE WATER'S VOLUME; THE WHITECAPS COMMITTED
On the whitecaps built (slice S4: the breaking waves' convergence under the measured coverage law, fresh foam on 0.4 of each
whitecap, a calm sheet drawing without them — the calm sea stand's cost unchanged) and on the height's question — the sea's
sheet stands on the floor's own lattice (W18), 4 m triangles over a 2 km sea and an estimated 8–16 m over the deep ocean, so
a near sea's height needs (a) a dense water grid near the eye (amending W18 there) or (b) the water's own volume — the owner
chose:

1. **THE HEIGHT WAITS FOR THE WATER'S OWN VOLUME** (B99 step 4, the one-volume water fill): the water's surface gets its own
   rungs by distance there, fine near the eye; no near grid, W18 stands. The light through the crests waits with it (it reads
   the crests' thickness).
2. **THE WHITECAPS COMMITTED** (one local commit, no push); the owner's look in the window still owed.

**Example.** Over the windy sea the walker at 30 m sees a few white flecks on the breaking crests of a flat sea; when the
water's volume lands, the same crests rise and fall near the eye.

## B130 (2026-10-25) — THE ONE GEOMETRY PASS IS THE WINDOW'S; THE ORDER KEPT: THE WATER'S VOLUME, THEN THE WEATHER
On the speed step's recommendations after part eleven (commit it; cure the starved stand-in's crack now instead of with the
send-ahead; build the one geometry pass, T3; a pass that draws only the stars a pixel shows), the owner: *"Do 1-4 please"*;
on part twelve's numbers (the crack gone from the 20 km/s flights; the walker's stand's vertex work 17.5 → 13.4 ms and the
sea stand's 12.8 → 9.1 ms on the window's path, the pictures within two runs of one build): *"Commit"*; on the next steps
(the window's look — the owner is remote: *"can't do 1 myself"* —, the moving-eye gate, the deferred stage's outputs, and
whether the clouds come now): *"Can you do 2-3"*, then, on the rulings' order (B35, B67, B99, B105, B129) and the weather
design's open questions: *"I agree with your recommendation about the order, please proceed"*.

1. **THE ONE GEOMETRY PASS IS THE WINDOW'S DEFAULT** under the reconstruction (amends B24 item 4's "MSAA stays the default
   until D5/D14" for the window's path only, which B90 had already moved to the reconstruction; `VD_DEFERRED=0` turns it off
   for a run; the capture keeps its reference defaults). The sea stays forward. The owner's look in the window stays owed.
2. **THE MOVING-EYE GATE ON THE ONE GEOMETRY PASS** (G-MOTION-TRUTH, G-MOTION-COVERAGE, G-NO-STALL's reading; the owner's
   word under B74) and **THE DEFERRED STAGE'S OUTPUTS CUT** (look-neutral: the same pictures, measured).
3. **THE ORDER KEPT** (B35, B67, B99 item 4, B105, B129): this worktree's next step is THE WATER'S OWN VOLUME (B99 step 4:
   the one-volume water fill, on the revision B105 ruled), which also carries the waves' height (B129). THE WEATHER STEP
   comes after it and begins with its open questions (`docs/investigation/2026-10-08/weather_step_design.md` WQ1–WQ24 and
   its SL6 asks WA1–WA3), not with code; the wind's research stays beside (B111, B113).

**Example.** The owner flies the window after the commit: the ground drawn once, the sea forward under it; the next session
opens the water's volume, and the clouds wait for it.

## B131 (2026-10-26) — CLOUDS FIRST, PORTED FROM OPEN SOURCE; THE DESIGN'S DEFAULTS; THE CLOUDS' COST BENCHED FIRST
On the water's own surface built (the top, behind `VD_WATER_TOP=1`; the waves' height on its vertices, behind its own
switch), the moving-eye gate that never flew (two far planets' first solves outlast its wait), and the owner's wish
(*"I really want to proceed with the game visuals and mechanics"*, then *"Ok, proceed please"*), the weather design's
questions were checked against the rulings since 2026-10-08 (generator 27–28's climate answers WQ2 in substance and changes
WQ1, WQ15, WQ17, WQ22, WA2; the design's wire numbers, frame and grid facts are stale). The owner chose:

1. **CLOUDS FIRST** (amends the design's order, §10, which put the turning planet, WQ5, before any cloud): the clouds and
   their shadows as LOOK, from the planet's own climate (generator 28's seasonal fields), drifting with the wind the shard
   already ships; the climate's cloud fields cross ONCE PER SOLVE by the artifact's digest as the wind does (WA2: SL6 YES,
   its bytes stated when built). Then the turning planet (WQ5, its own design with reviews), then the live storm list and its
   lane (WA1, WA3).
2. **THE CLOUDS PORTED FROM OPEN SOURCE** (WQ22; as B106 for the water): permissive (MIT/Apache) cloud renderers studied, the
   proven method ported into our own drawing with notices, no plugin.
3. **THE DESIGN'S RECOMMENDATIONS ACCEPTED** for WQ3 (snow drawn only, collision later), WQ6 (the HR4 fixture with the air
   injected), WQ7 (the weather a closed form of a secret epoch and the tick), WQ8 (an OS-entropy seam for the epoch), WQ9 (the
   named Earth constants list; Quaas 2012 for RH_c), WQ11 (a late list holds, then fades), WQ12 (clouds look only), WQ18
   (stratocumulus decks), WQ20 (no drops without a helmet), WQ24 (the 72.65 h day, the 402-day year).
4. **THE CLOUDS' COST BENCHED FIRST** (WQ17): a standalone bench measures the march before the build; the cheaper near
   representation if the near pass is over its line; the owner sees the numbers before the build.

**Example.** The walker on the coast at dusk sees a deck of stratocumulus drift in from the sea under the shipped wind, its
shadows crossing the hills; the sun still stands where it stands today until the planet turns.

## B132 (2026-10-26) — OUR OWN CLOUD ASSEMBLY STOPS; A COMPLETE PROVEN CLOUD RENDERER IS PORTED
On slice C0 (a shell of noise: *"clouds are not really believable, as it's not as formations, but as a single carpet"*) and
the first formations of C0b (cells of domes), the owner: *"Should we just take bevy [volumetric clouds] please? … What you
have is absolutely not believable. Or bevy ones do not match our criteria? Maybe something else then can be ported?"*

1. **NO MORE CLOUDS ASSEMBLED FROM PIECES**: the drawing is a COMPLETE, PROVEN volumetric cloud renderer ported whole
   (amends B131 item 2's "the proven method ported into our own drawing": the renderer itself, not its parts re-derived).
   Bevy 0.18 ships none (`VolumetricFog` is local fog volumes); the small Bevy cloud crates draw a sky box only (no
   fly-through, no orbit) and fail the criteria.
2. **THE CANDIDATE** (first recommended; SUPERSEDED the same day by item 4): mate-h's Bevy clouds,
   branch `volumetric-clouds-nubis` of `mate-h/bevy` (MIT/Apache-2.0; Nubis³, built on the same atmosphere this tree
   vendors, with its own path-traced reference), vendored beside the atmosphere and carried back from Bevy 0.20-dev to this
   tree's 0.18; changed only where the rules force it — the cloud map round in the planet's frame (its own is flat), the
   hand-over to the reconstruction, the orbit's look — with takram's globe mapping (MIT) as the reference for those.
3. C0's code (`VD_CLOUDS=1`) stays a bench until the port replaces it; its findings (the cost by absence, the carpet, the
   orbit's empty sky) are the port's checks.

**Example.** The walker on the coast sees the same cumulus towers the Bevy clouds' own examples draw, standing on the
planet's sphere instead of a flat map, and the same clouds from 6 km and from orbit.
4. **TAKRAM'S THREE-CLOUDS IS PORTED** (2026-10-26, after its own published render over Fuji — cumulus fields, ground
   shadows, cirrus over a true-scale globe — set beside mate-h's branch, which shows no picture of its result; the owner
   first chose to port both and compare, then: *"Let's go with takram clouds"*): `takram-design-engineering/three-geospatial`
   `packages/clouds` (MIT), its shaders carried into our own passes whole, its three.js glue replaced by Bevy's render graph,
   its atmosphere calls read from the vendored air's tables; changed only where the rules force (its view from space, which
   upstream marks as planned; our reconstruction; the planet's frame and climate as the weather's source in C1).

## B133 (2026-10-26) — THE CLIMATE'S COVER MEASURED FIRST; CLOUD SHADOWS AT EVERY HEIGHT; THE ORBIT PICTURE IS THE BAR

**Context.** Takram's clouds ported (K2–K5: the march, the temporal resolve, the Beer shadow map read by the ground's sun,
the view from orbit, the weather on the planet's planes). From orbit the cover read as a uniform speckle (takram's weather
repeats one pattern) and no cloud shadow reached past 200 km round the eye. C1's law could not be built as ruled: the
design's "Quaas 2012 law of RH_c against the box size" is a vertical profile in the source, and the climate holds the
column's saturation, not a layer's humidity. Three roads were offered: measure first (the column's humidity per climate
cell and the cover the law gives, as a map, no world change), a layer humidity added to the climate, or the storm list
first. The owner, with a reference render from orbit (cloud fields over a dark ocean and land, clear between them, lit and
shaded, their shadows on the ground, the limb's glow, the sun low): *"Agree with the proposal, proceed. Now uniformly
covered by clouds doesn't look believable. Also shadows should be present on all levels. We need this quality like on the
attached image or better"*.

1. **C1 MEASURED FIRST** (the recommended road): the home planet's column saturation per climate cell and the cover the
   Sundqvist law gives with the sources' RH_c, as a map, no world change; then C1 built on what the map shows (the cover
   from the climate, never a uniform field).
2. **CLOUD SHADOWS AT EVERY HEIGHT**: on foot, in flight and from orbit the clouds' shadows lie on the ground and the sea
   and the clouds shade one another; the map's reach and its texel follow the eye's height (no 200 km edge).
3. **THE BAR IS THE OWNER'S ORBIT PICTURE (kept outside the repo) OR BETTER**: cloud fields with clear ground between them,
   lit tops and shaded sides, shadows, the air's glow at the limb — the look judged against it.

**Example.** From 400 km the deserts read clear and the rain belts clouded, each cloud field's shadow lying beside it on
the plain, and the same fields from 6 km as the walker's sky.

## B134 (2026-10-27) — THE CLOUD LAYER'S HUMIDITY BY THE BULK LAW, MEASURED FIRST; TAKRAM'S COVER UNTIL THE CURE

**Context.** C1 built end to end on the ruled law (Sundqvist on the climate's column saturation, RH_c 0.654 named): the
world read nearly clear (18 % of the globe, the land 6 %); Earth's low cover at a column saturation near 0.55 would need
RH_c below nought — the column is far drier than the layer the clouds form in. Offered: the near-surface humidity from the
climate's own evaporation, wind and temperature by the bulk aerodynamic law (one named Earth constant, the moisture transfer
coefficient), measured first; the storm list first; or both. And which cover the bench shows meanwhile.

1. **THE BULK LAW, MEASURED FIRST** (the owner: "Bulk law, measured first (Recommended)"): the cloud layer's humidity from the
   climate's own fields by the bulk aerodynamic law, the cover law on it, a map and its numbers before the build.
2. **TAKRAM'S UNIFORM COVER UNTIL THE CURE** (the owner: "Takram's uniform cover (Recommended)"): `VD_CLOUDS=1` draws takram's
   one coverage; the climate's cover behind its own switch until the cure lands.

**Example.** The trade-wind sea, its air near the surface at about three quarters of saturation by the bulk law, holds a
broken field of small cumulus where the column's law held none.

## B135 (2026-10-27) — THE TURNING PLANET FIRST, IN B131'S ORDER

**Context.** B134's bulk law measured: read backward on the climate's evaporation (Priestley–Taylor's, energy-limited, not
tied to its winds) it gives the tropical seas no humidity — the sea's median 0.39, a third of the cell-seasons asking more
than the air can give, the cover inverted (the land 41 %, the sea 16 %); and the climate carries two humidities that
disagree (0.8 in its moist energy, ~0.55 of saturation in its vapour). Offered: the storm list next (amending B131's order),
the climate's humidity made one first (a world change), or the turning planet first as B131 ordered. The owner: *"Turning
planet first (B131 order)"*.

1. **THE TURNING PLANET NEXT** (the weather design §5.3, WQ5), then the live storm list; takram's uniform cover stays the
   interim (B134 item 2); the cloud layer's humidity stays open, registered.

**Example.** The sun crosses the home planet's sky in about 72.65 h and the clouds' light and shadows follow it, before any
storm moves.

## B136 (2026-10-27) — THE STAR SYSTEM AUTHORS EVERY CHILD'S PLACEMENT AND SPIN; ITS WHOLE PHYSICS GENERIC, NOT A SIM

**Context.** WQ5 (the weather design §5.3) offered (a) the planet's frame turns, its physics taking the spin rate and pole
from its own charter and counting its turning angle from its own origin, or (b) the frame inertial and the ground turning
inside it by the planet's own charter; and asked whether the planet counting its own turning angle falls under SL1 clause 3.
The owner: *"Read the ground laws before any implementation. Planet realm/shard doesn't know anything about its position.
Only star system realm sets the spin and position. So we don't do the steam, we should implement whole star system physics
now, generic, as we don't build sims"*; on SL1 clause 3: *"Forbidden"*.

1. **THE PLANET NEVER COUNTS ITS OWN SPIN OR ANGLE** (SL1 clause 3 read as forbidding it): WQ5's roads (a) and (b) as
   offered are refused — each had the planet derive its own turning from its charter.
2. **THE STAR SYSTEM REALM SETS ITS CHILDREN'S POSITION AND SPIN** (SL1 clause 1: the parent is the only writer): the
   spin is part of the placement the parent authors and may state (SL1 clause 2), as the position is.
3. **THE WHOLE STAR SYSTEM'S PHYSICS NOW, GENERIC** ("we don't build sims"): one machinery that authors every child's
   placement — position and turning — for any kind of child (a planet, a moon, a station, a ship), not a special spin for the
   home planet; designed after reading the ground laws, before any implementation.

**Example.** The star system realm turns the home planet once in 72.11 h (its sidereal day; the sun crosses its sky once in
72.65 h) about the pole it authors, as it moves the planet along its orbit; the planet's shard never names its own angle,
and the sun crosses the sky because the parent says where the planet faces.

## B137 (2026-10-27) — THE STAR SYSTEM'S PHYSICS: THE FOUR ANSWERS

**Context.** The design `docs/investigation/2026-10-27/star_system_physics_design.md` (revision 2, two adversarial reviews
answered: the ground laws, the code and the physics) asked four questions.

1. **Q1 — THE SPIN RATE** (the owner: *"It's ok to read it from the parent, but not generate or apply by itself"*): the
   planet's own physics may READ its spin rate FROM ITS PARENT — the angular velocity in the placement the parent authored
   and told it (SL1 clause 2) — for the turning frame's two terms; it never GENERATES the rate (never from its own charter or
   seed) and never APPLIES a spin to itself (its facing is the parent's, always).
2. **Q2 — THE MOONS** (*"Star system authors them (Recommended)"*): the star system authors every generated body, a moon's
   Kepler about its planet's closed-form position; the moon becomes the planet's realm sibling; a PRIMARY relation kept
   apart from the realm parent keeps every charter byte-identical (the home tilt 55° stays); the planet's realm shrinks
   inside its moons' orbits; the tides inside the planet wait for a later statement (registered).
3. **Q3 — THE WEATHER'S SEASON AND HOUR** (*"Read its told placement (Recommended)"*): the weather reads the placement its
   parent told it, through a NEW DOWN ARM — **SL6 YES**: the placement the parent authored (position, velocity, facing,
   spin, instant), parent → child, per tick to a running child only, built with D-SL1-2's three fences (a stale reading is
   refused and the weather holds, said aloud); used only by the weather, the melt, the light and (Q1) the turning frame's
   terms; never passed on (one hop).
4. **Q5 — THE CENTRIFUGAL ON A SPHERE** (*"Sphere as the level (Recommended)"*): the sphere stands for the equipotential —
   the effective gravity is normal to the ground, the centrifugal's sideways part folded away (a stated approximation,
   consistent with the spherical sea). ★ AMENDED by PH-Q2 (`owner_decisions_2026-12-11_physics.md`; built at step 1's
   slice S1.2, 2026-12-12): the aim stays (the sphere stands as the level; nothing slides on the sea), the mechanism
   changes — the centrifugal term is whole and the planet's field carries the one level part that makes its sea's
   sphere level; the fold is gone.

**Example.** A hull in a low orbit over the home planet keeps its orbit under the Coriolis and centrifugal terms its
planet's physics computes from the angular velocity the star system told the planet; the planet never names its own rate
or angle; the moon, now the star system's child, keeps its orbit about the planet and the planet keeps its 55° tilt.

## B138 (2026-10-27) — A MOON ORBITS OUTSIDE ITS PLANET

**Context.** Step (3) of the star system's physics (the moons as the star system's children, B137 Q2) measured THE world:
12 815 of 935 224 moons (1.4 %, on 12 697 of 478 841 moon-holding planets) had their periapsis UNDER their planet's surface
— the satellite ladder started at the fluid Roche radius in its mass form (the planet's radius cancels), which for a puffy
planet lies inside it; the deepest at 0.35 of the planet's radius (`worldgen::tests::diag_moons_inside_their_planet`).

**Ruling** (the owner: *"By law, now (Recommended)"*): THE SATELLITE DISC'S INNER EDGE IS THE LARGER OF THE ROCHE RADIUS AND
THE PLANET'S SURFACE — a moon cannot orbit inside its primary; the ladder keeps its one-step offset from that edge. The home planet
and its moon stay byte-identical. ★ CORRECTED THE SAME DAY (the owner: *"Keep the law as ruled (Recommended)"*): the first
statement "only those planets' moons move" was WRONG — the law moves the ladder of EVERY planet whose Roche radius lies
under its surface, MEASURED 141 130 of 2 098 980 planets (not the 12 697 that held a moon inside); their moons shift outward
or drop out where no rung fits (their orbits, masses, bounds; their planets' tilts through the tidal torque); THE world's
moons 935 224 → 910 358, on 462 304 planets; none inside its planet; a moon-holding planet's realm reaches at least 1.60 of
its radius (median 3.98). The narrower variant (skip only the rungs under the surface) was offered and not taken.

**Example.** Planet 17734…6003 of the home system (radius 37 922 km) held a moon at 34 415 km; its ladder now starts at its
surface, so its first moon orbits at the surface times the ladder's ratio.

## B139 (2026-10-27) — THE PARENT STATES THE SPIN; THE GATES AFTER STEP 4

**Context.** Step (3) of the star system's physics built (the moons the star system's children, B137 Q2, B138). Two questions
before step (4) turns the planet.

1. **THE SPIN RATE IS THE PARENT'S STATEMENT, NOT A CHARTER WORD** (the owner: *"Parent states it"*, over the recommended
   "charter word, one law"): the planet's charter loses its spin word (`day_s`); the star system states the rate to the
   planet, and the planet's static solve (the climate's Coriolis, the cells, the winds) and every client wait for that
   statement before they solve or draw the static shape. A new down statement (SL6, within B137 Q3's down arm); the static
   world stays byte-identical where the parent states the same integer the charter held.
2. **THE GATES AFTER STEP 4** (*"After step 4 (Recommended)"*): the render and cluster gates restated for the moon change run
   once after the planet turns, then the owner's look and the re-freeze.

3. **ALL MOTION AND ORBIT ARE THE PARENT'S STATEMENT** (the owner: *"All motion and orbit (Recommended)"*): everything about
   WHERE a body is and HOW it moves — its spin rate, its pole's tilt, its tidal lock, its year, its eccentricity and the
   insolation of its star at its distance — is its star system's statement; the charter keeps what the body IS (mass,
   radius, density, composition, air, water by its formation history); the laws that read the motion (the temperatures,
   the climate) read the stated words.

**Example.** The home planet's 259 597 s day: stated by its star system to the planet's shard and to the clients through
the composed picture; the climate solve reads that stated period; the charter carries no day of its own.

## B140 (2026-10-27) — THE STAR SYSTEM COMPUTES AND STATES ITS CHILD'S WHOLE CHARTER

**Context.** The adversarial review of the star system's physics design §11 (B139's motion statement) found that what a
body IS (its radius, class, air, albedo, water, scale height) is generated from where it formed — its mean distance and its
star — so the identity/motion split cannot be complete; that the temperatures come from the generator's unrounded numbers;
and that the client's shape reads only gravity and density, the motion words only its snow line. Three answers.

1. **THE PARENT COMPUTES IT ALL** (the owner: *"Parent computes it all"*, over the recommended "history, fenced"): the star
   system computes each child's WHOLE charter — what it is, how it moves — with the one generator's laws and STATES it; the
   planet holds a TOLD charter and no longer states its own physical facts (it still draws itself — its shape, its tiles,
   its look — from what it is told: SL3 amended for the physical facts); the client takes a body's charter from its
   parent's statement through the composed picture.
2. **THE TEMPERATURES ARE CHARTER WORDS** (*"Identity words (Recommended)"*): the equilibrium and surface temperatures and
   the greenhouse depth stay the charter's words, computed by the same law from the same unrounded numbers — now by the
   parent; the static world stays byte-identical.
3. **ONLY THE LOOK WAITS** (*"Only the look waits (Recommended)"*): a client draws a body's ground as soon as its charter and
   tiles arrive (as today, the charter's source now the parent); a look that reads motion words (the snow line) draws when
   they arrive and is recomputed if they change.

**Example.** The home planet's shard boots, solves nothing until its star system's shard has told it its charter (gravity
9 818 mm/s², day 259 597 s, tilt cos 586/1024, …), then solves its world from those words exactly as before; the client
draws the home planet's ground from the same charter, relayed from the star system.

## B141 (2026-10-27) — A STORED WORLD KNOWS THE WORDS IT WAS SOLVED FROM

**Context.** B140 made a body's charter its parent's statement; the stored solved world (the artifact) was keyed by the
generator's tag alone, so a planet told its charter could not tell whether its stored world was solved from those words —
and B138 had changed some far planets' tilts, so their stored worlds were stale. Step (4a) measured in the cluster: the home
planet told its charter, read its world from the store, drew as before.

**Ruling** (the owner: *"Re-solve them once (Recommended)"*): the store keeps, beside each solved world, the digest of the
FULL solve words it was solved from; a told charter whose words differ re-solves that body alone; a world stored before the
record existed has none and is treated as stale — every stored world solves once more on its next start (the home planet
about an hour on the idle cores, the far planets too), then carries its record.

**Example.** A planet whose moon moved under B138 is told a new tilt; its stored world's record names the old words, so it
solves again; the home planet, told the words its world was solved from, reads its store.

## B142 (2026-10-27) — THE GATES AND THE LOOK AFTER STEP 5

**Context.** Step (4b) built: the star system turns every planet and moon by the charter it states (the spin law, the
parent-side azimuth and phase); headless in the cluster the home planet read its store, the ground and the clouds stood
still on the planet, and the star the client drew matched the spin law's closed form to 1.3 × 10⁻⁶. B139 item 2 had put the
gates after step 4.

**Ruling** (the owner: *"After step 5 (Recommended)"*, twice): THE GATES (the suites, the pin gates, HR5 coverage of steps
4a, 4b and 5) RUN ONCE AFTER STEP 5 (amends B139 item 2), and THE OWNER'S WINDOW LOOK comes then too — one look at the
whole star system's physics (the turning sky, gravity as a field, the turning frame's flight), the stands re-derived by the
tick and the references re-frozen on the owner's word. Until then step 4 stands on its targeted tests and the headless
cluster.

**Example.** Step 5 lands; the suites, the pins and coverage run once over 4a–5; then the owner flies the turning world in
the window.

## B143 (2026-10-27) — ONE LAW FOR EVERY OCCUPANT OF EVERY REALM

**Context.** Step (5)'s map of the sim: gravity is a hard zero for everything; a driven hull has no ground contact (only a
parked hull is stood on the ground once); walkers on foot are kinematic with a free vertical axis and an "up" fixed at birth
(D-TERRAIN-4); loose things re-advance with no acceleration. Two questions were asked: the ground under a driven hull, and
whether walkers join step (5).

**Ruling.** (1) *"Contact on the ground now (Recommended)"*: an integrated occupant meets the realm's solved ground — the
same ground parked hulls stand on — and rests on it until its own push lifts it; one generic contact, replaced later by the
parallel track's solid-cell collision. (2) The owner, on walkers: *"Shouldn't it be all the generic law for all the occupants
of the realms? We should not build sims"* — THE ONE LAW HOLDS FOR EVERY OCCUPANT: a walker, a hull, a suit and a loose rock
move by the same law (the realm's gravity field, the turning frame's terms from the told rate, the ground contact, the
occupant's own push from what it IS); no kinematic walker, no per-kind motion. D-TERRAIN-4 lands in step (5).

**Example.** A player steps off a ramp: the field pulls them down, the ground holds them, their legs push them along it as a
hull's engine pushes a hull; a rock thrown from the same ramp falls by the same law and rests where it lands.

## B144 (2026-10-27) — THE OCCUPANT DOES NOT CHANGE; THE PHYSICS DOES

**Context.** B143 put every occupant under one law. Three questions followed: where a walker's legs' numbers come from (today's
walker cruises at 15 m/s and boosts to 500 m/s on foot and in space), the friction of the one contact, and how the tools'
eye stays up once it falls (the headless stands hang an eye 60 km up and in orbit).

**Ruling.** (1) The owner: *"If the same occupant is going from the star system eva, to the planet realm, occupant doesn't
change - physics does. So it's the same ground rules - only parent set the position of the occupant."* — ONE OCCUPANT IN
EVERY REALM: what it IS (its body, its legs, the suit it wears — each a record of facts) crosses with it unchanged; what
differs between realms is only the realm's physics (its field, its turning, its ground, its medium); the realm holding the
occupant is the only writer of its position (SL1). No walk mode and no fly mode: the legs push where the ground holds the
occupant, the suit pushes wherever it is worn, by the same law in every realm. (2) *"Rock's published law
(Recommended)"*: the one contact's friction is Coulomb's with Byerlee's rock-friction law (Byerlee 1978, μ 0.85 under
200 MPa) on the solved ground until the ground's substances state their own; no new data crosses. (3) *"A suit, held by
autopilot (Recommended)"*: the tools' eye wears a suit whose rating can hold it, and software presses the stick to hold
it (an autopilot, no special path) — every stand also proves G-HOVER; test exactly production.

**Example.** An occupant in a suit drifts from the star system into the home planet's realm: nothing about it changes at the
crossing; the planet's field starts to pull it, its suit holds it up, it lands, and its legs walk it on the ground.

## B145 (2026-10-27) — THE WALKER UNDER THE ONE LAW

**Context.** Steps A–D of the one law built and measured headless (every running child holds its parent's told row, no
lapse; the home planet reads its sidereal turn exactly; a hull falls, rests, lifts off and drifts east by the Coriolis
term). The walker was still the kinematic speed law (15 m/s cruise, 500 m/s boost, on foot and in space); the design's §15
proposed its law.

**Ruling** (three answers, each *"(Recommended)"*): (1) BUILD AS PROPOSED (§15) — one record per character crossing with it
unchanged: its BODY (legs: a rated push and pace, used only while the ground holds it; its figure; its mass and drag) and the
SUIT it wears (a rated push and cruise, usable anywhere); the walker's speed law, the client's geometric throttle ladder and
the dev tool's `walk_to` retire; the stick is a fraction of the rating, as a hull's. (2) THE LEGS ARE HUMAN FIGURES (walking
about 1.4 m/s, running about 6 m/s, a start of about 3 m/s²) as a character-kind data record. (3) THE LOGIN SUIT is ONE EVA
suit kind with today's figures (cruise about 15 m/s, boost to 500 m/s, a push of about 50 m/s², enough to hover on the home
planet) until suits are built from parts.

**Example.** A player logs in on the home planet's plain wearing the EVA suit: they walk at 1.4 m/s and run at 6 m/s on their
legs; they fire the suit and rise; they cross to the moon at the suit's boost; landing, their legs walk them again.

## B146 (2026-10-27) — THE CHARACTERS ARE THEIR OWN TRACK; NOW THE WEATHER'S FOUNDATION

**Context.** Step (5) of the star system's physics had grown into the walker (B143–B145: its body and suit records, the speed
law retired), after the told row, the turning terms, the field and the ground contact for driven hulls were built and
measured.

**Ruling** (the owner: *"We will build everything separately, including characters, animations, etc. at the moment we are
building the foundation of the weather, that's why we needed the spin, planets position changing"*): THE CHARACTERS, THEIR
MOVEMENT AND THEIR ANIMATIONS ARE BUILT SEPARATELY — the walker under the law (§15, B145's records and values) is PARKED for
that track, unbuilt; the parts already built and measured (the told row, the turning terms, the field, the hulls' contact)
stay. THE WORK NOW IS THE WEATHER'S FOUNDATION: the spin and the planets' moving positions exist for the weather — its
season and hour from the told row (step 6), then the weather design's own order.

**Example.** The home planet's weather reads where its star stands in its own sky this tick — from the row its star system
tells it — and the clouds and the storms follow the season and the day; how a player walks under them is the character
track's.

## B147 (2026-10-27) — THE WEATHER'S FOUNDATION: THE ALMANAC, THEN THE LIVE STORM LIST AND ITS LANE (WA1 YES)

**Context.** After B146 (the characters their own track) the owner named the work: *"Weather, clouds, storms, etc"*. The weather
design (`docs/investigation/2026-10-08/weather_step_design.md`) orders: the turning planet (WP1, now built: the spin, the told
row with its fences, the turning terms), the server's weather and its lane (WP2), the clouds from it (WP3), rain, snow and wind
(WP4), lying snow and wet ground (WP5), the owner's look (WP6). WA3 (the orbit and the spin, star system → planet) is answered
in substance by B137 Q3, B139 and B140: the star system tells the planet its charter and its live row; the planet holds no
orbit elements (B136).

**Ruling** (the owner: *"Yes, approve WA1 (Recommended)"*): WA1 — SL6 YES — the planet's shard states its live weather to the
gateway, which serves every client whose picture holds the planet: a header, one row per storm system (centre, size, pressure,
drift, life stage) and the changed snow and wetness cells (about 110–290 B every 10 s on the home planet, a few KB a step under
a snowing storm), with a WANT arm (gateway → shard) and a HELD arm (client → gateway); built in WP2 with its bytes measured.
THE ORDER: (1) the planet's ALMANAC from its told row (its season, its hour, its sub-solar point — a moon's alike, its star at
the same parent's origin), checked against the drawn sun; (2) the live storm list and its lane (WP2); (3) the clouds read the
storms (WP3; takram's uniform cover retires); then WP4–WP6.

**Example.** The home planet's shard reads, each tick, where its star stands in its own sky from the row its star system
told it; every ten seconds it states its storms to the gateway; the client draws the clouds those storms carry.

## B148 (2026-10-27) — THE STORMS' LAWS HOLD; THE HOME PLANET'S CLIMATE IS CHECKED FIRST

**Context.** WP2's first slice (`vd-weather-shard`: the storm zone by Stone's supercriticality and the Eady growth against the
Ekman spin-down, read across a storm's own deformation radius) gave, on Earth's own words through the same climate chain (an
aquaplanet), ~5 storms round each hemisphere — beside the published aquaplanet's ~5.4 (a reading). On the home planet's
stored world the chain's air is almost isothermal (286–292 K pole to pole in every season, ±2–4 K of seasonal swing), so
the laws give almost no storms (a few weak polar ones). The weather design §17.1 records the numbers.

**Ruling** (the owner: *"Check the climate first (Recommended)"*): THE CHAIN'S SEASONS ARE MEASURED AGAINST PUBLISHED
HIGH-OBLIQUITY CLIMATE RUNS FIRST (a reading, never a target, B38); if the chain damps the seasons wrongly, its cure is a
climate change (a generator change and a re-solve, on the owner's word); MEANWHILE the storm list's machinery and its lane
(WP2's W2.1–W2.3) are built, since they work whatever the count.

**Example.** The bench reads the home planet's land and sea seasons by latitude beside a published 54°-obliquity slab-ocean
run; if its high latitudes swing far more there, the chain's damping is the defect, cured before the storms are judged.

**CORRECTED and ANSWERED (2026-10-27, the same day).** The question put to the owner said the chain's air was "286–292 K from
pole to pole in every season, ±2–4 K of seasonal swing even at 80°" — A MISREADING: 286–292 K is the ANNUAL range, and the
±2–4 K were the Earth-words aquaplanet's. The home planet's seasons swing ±9–14 K at the poles. THE CHECK (the weather
design §17.4): the annual evenness, the sea's seasonal swing, the warm summer pole and the weak storms all AGREE with the
published high-obliquity runs (Ferreira et al. 2014: at 54° "synoptic activity weak in both hemispheres"); the land's swing
is about half the large-continent runs' (a reading, registered). The ruling's condition (a chain that damps the seasons
wrongly) is NOT MET: the home planet is calm by law, and the list's build continues.

## B149 (2026-10-27) — THE CLOUDS' FAR LOOK FIRST; THE CONVECTIVE LAW THE BASE COVER

**Context.** WP3 begun (the weather design §17.9): each low of the live list draws Field & Wood 2007's published cyclone
composite (MODIS, ~1 500 ocean cyclones; a named Earth calibration of a storm's cloud's shape, scaled by the storm's own
radius). A headless A/B (the clouds off, on, on with an edited low) showed EVERY cloud from 1 500 and 8 000 km as dark
speckle — the far look (slice C5, the design's CR2 mean-preserving filter) unbuilt, so nothing can be judged from above. The
cover's laws measured on the home planet: C1's column law 18 % (nearly clear); the convective law on the climate's rain
(Slingo 1987 as GFDL and PlaSim/ExoPlaSim state it) 28 %, even; with Wood & Bretherton's stratocumulus on EIS (the free
troposphere by the climate's quasi-equilibrium `h_T`) 48 %, but in latitude bands with hard edges where the climate's cells end.

**Ruling** (the owner: *"Far look first (Recommended)"*): (1) C5 — THE CLOUDS' FAR LOOK — NEXT: from altitude and orbit the
clouds read as bright cloud fields carrying the right mean cover, no speckle (B133's orbit picture the bar); (2) THE
CONVECTIVE LAW ON THE CLIMATE'S RAIN BECOMES THE BASE COVER (replacing C1's column law; the climate record's next version);
(3) THE STRATOCUMULUS WAITS until the cells' hard edges are cured in the climate (registered); the storms' composites stay.

**Example.** From the 1 500 km stand the sea under a 28 % cover shows a soft field of cloud with gaps, as bright as a sunlit
cumulus field, never a scatter of dark dots; an edited low's comma reads as a shield east of its centre.

## B150 (2026-10-28) — THE CLOUDS' LIGHT FITTED TO THE TWO-STREAM LAW (M-CLOUD-CAL)

**Context.** C5's far look built headless (`clouds_first_slices.md`, 2026-10-28): the march's first step held to the layer, the
gap crossed to its edge, the two-state mean, and the PARENT FIELD (Wood & Field 2011's cloud-size law on the sphere, the
climate's mean cover kept exactly) — cloud masses and gaps at every scale from orbit. MEASURED beside it: the clouds read as
bright as the sunlit land from above (display ~126 against ~103; Earth's clouds about three times the land) — takram's
multiple-scattering octaves (Wrenninge et al. 2013, constants 0.5/0.5/0.5) give a thick slab under a high sun 0.29, the
δ-Eddington two-stream law (Joseph, Wiscombe & Weinman 1976) 0.62 at τ = 20 and 0.90 at τ = 100. The owner on the pictures:
"On the right I don't see cloud in closer look" (the 60 km stand stood in a clear gap of the field, drawn as haze), then on the
question: **"Fit to the law (Recommended)"**.

**Ruling.** (1) TAKRAM'S LIGHT MODEL STAYS; ITS THREE MULTIPLE-SCATTERING CONSTANTS ARE FITTED TO THE TWO-STREAM LAW — the
plane-parallel reflection and diffuse transmission of cloud slabs (the droplets' g, a range of optical depths and sun
heights), computed from the march's own terms, energy kept (the octaves' contribution never above their attenuation); the
registered M-CLOUD-CAL; near and far change together (no seam). (2) THE LOOK FROM BELOW CHANGES WITH IT — before/after pairs
from the ground, at 60 km and from orbit for the owner. (3) BESIDE IT: a nearly clear place draws clear air, never haze; a
60 km stand under a cloud mass joins the stands.

**Example.** A cloud mass under a high sun reads from orbit about three times as bright as the land beside it; a nearly clear
gap of the field shows the ground sharp, with no veil.

## B151 (2026-10-28) — THE CLOUDS' DIFFUSE LIGHT FROM THE TWO-STREAM SOLUTION (AMENDS B150 ITEM 1)

**Context.** B150's fit was benched (`crates/bins/examples/cloud_light_fit.rs`): takram's octave model saturates past an
optical depth of ~3 whatever its constants — the best fit (a 0.61, b 0.97, c 0) leaves a misfit of 8.4 against takram's own
7.8 — and its own constants already break energy at a low sun (R + T = 1.37 at τ = 1, μ₀ = 0.2). The two-stream SOURCE
benched beside it — each sample's diffuse light from the law's own solution inside the cloud (the diffuse fluxes of the
conservative δ-Eddington slab, Meador & Weaver 1980, at the sample's depth toward the sun in a column of the shadow map's
depth) — gives R / T 0.51 / 0.51, 0.80 / 0.28, 0.97 / 0.10 at τ = 10, 30, 100 under an overhead sun (the law 0.42 / 0.58,
0.71 / 0.29, 0.90 / 0.10; takram 0.30 / 0.04, 0.30 / 0.01, 0.30 / 0.00); thin clouds (τ ≤ 3) pass less forward light than the
law (takram's phase is far less forward than the droplets'). The owner: **"Two-stream source (Recommended)"**.

**Ruling.** (1) TAKRAM'S OCTAVES PAST THE FIRST ARE REPLACED BY THE TWO-STREAM LAW'S DIFFUSE SOURCE at every sample of the
march (near and far alike, no seam); their single-scattered sunlight (the first octave, their phase) stays; the depth toward
the sun is the march's own, the column's the Beer shadow map's. (2) BEFORE/AFTER PAIRS from the ground, at 60 km and from
orbit before it is kept (B150 item 2 stands). (3) B150 item 3 stands (a clear place draws clear air).

**Example.** A thick cloud under a high sun reads from orbit about as bright as fresh snow; its base from the ground is grey
with the light it lets through, not black.

## B152 (2026-10-28) — COMMITTED ON THE PICTURES; THE WINDOW'S LOOK WHEN THE OWNER IS BACK

**Context.** B151's before/after pairs and the clouds' shadows from seven heights (330 m to 1 500 km, as drawn and with the
clouds hidden; `clouds_first_slices.md`) were sent; on the way a defect of C5 was found and cured (the shadow map's far texels
read their cover a sun's elevation of arc away, so from 1 500 km the shadows under a cloud mass vanished). The owner, away from
the machine: **"Im Remote, so can't test window. Please commit and recommend what's next"**.

**Ruling.** (1) ONE LOCAL COMMIT of the work since the last commit (rulings B136–B152: the star system's physics and the told
row, the weather's foundation, the storms' clouds, C5's far look, the two-stream light, the shadows' fix), no push. (2) B151
IS KEPT ON THE PICTURES; the window's look (B142's gates and the owner's look) stays owed for when the owner is at the machine.

**Example.** The commit carries the shadows' fix and the bench's view `VD_CLOUDS_DEBUG=10`; nothing has been judged in the
window yet.

## B153 (2026-10-28) — THE SHADOWS FROM THE GROUND, AND THE CLOUDS MOVE

**Context.** The shadows seen from seven heights (B152) left, from the ground, two faults: the shadows near the eye soft
(the nearest cascade's texel 116 m against a cumulus shadow's 10–20 m edge) and a shaded ground lit by the sky alone (dark
and blue, where the two-stream law passes a cloud's diffuse light to the ground); and the clouds stood still on the planet
(C5's parent field had no time). MEASURED on the way: the parent field, summed per sample, was 20 of the cloud march's
23.7 ms. The owner, away from the machine: **"Do 1 and 2"** (1: the shadows from the ground; 2: the clouds move).

**Ruling.** (1) THE NEAREST SHADOW TEXEL IS THE PENUMBRA — the star's disc (the sky's own, the eye's distance) over the
light's path from the shadowing layers' bottom, `θ·750 m / sin e` (9 m at 51°) — and at least half the eye's height; SIX
cascades of 512² in one ratio to the horizon over the clouds' tops; the reader takes the finest square holding the point's
own place across the sun (no margin for the layers, which had made the 116 m) with a band where the next takes over (no
ring); each cascade's weather level by its texel. (2) THE LIGHT A CLOUD PASSES: the ground and the sea under a cloud take
the slab's two-stream transmission less the Beer beam, as diffuse light from the sky's half over the surface — the same law
as the clouds' own light, one source in the vendored reader (`cloud_slab_reflectance`). (3) THE COVER MAP: the place's cover
(the climate's through the parent field, under the storms) and the climate's wind baked over the eye's visible cap (1024²,
0.6 km texels from the ground) and read in one fetch; baked again when the eye, a storm or the drift moves it on, read along
the wind between bakes. (4) THE DRIFT, BY LAW: every scale stands on the air, carried by the climate's lower-branch wind,
and renews itself over its eddy's turnover `T(l) = (L/U)·(l/L)^(2/3)` (the parent's own H = 1/3; the size law's break turning
over at the body's mean wind — named): two independent draws a scale, each carried since its birth, turned into each other
by `(cos θ, sin θ)` so the field's mean and spread hold at every instant; the parent's octaves in the bake, the weather tile,
the shape and the detail noise per sample; on the universe's clock every client shares. Each shadow cascade is marched
again when the fastest wind has carried the clouds an eighth of its own texel since its own march.

**Example.** From 8 km the cumulus field shifts and its small clouds re-form within ten minutes; an hour on the field has
thinned and turned; from the ground a thick cloud's shadow is sharp-edged and a thin one's pale.

## B154 (2026-10-28) — THE CLOUDS' WATER MEASURED FIRST; THE MOTION RECORDED; ONE COMMIT

**Context.** After B153 the shadows under some clouds read pale, and the clouds' water by the adiabatic law was recommended to
thicken them, with a recorded flight under the moving field and a commit. The owner: **"Agree, please proceed"**. MEASURED
first (the bench's view 13, the ground coloured by the clouds' optical depth along the beam over it, from 600 m and 3.4 km at
a stand under a cloud mass): the cloud bodies stand at τ 20–50 (37 % of the shadowed ground) with cores past 50, only their
margins thin (2–5); and the shadows follow the law class by class — shadowed over sunlit 0.32 past τ 50, 0.39 at 20–50, 0.52
at 10–20, 0.69–0.87 under the thin margins (the law's 0.36–0.45 at 20–50). The pale shadows of B153's first stand were thin
cloud; the clouds are as thick as Earth's cumulus.

**Ruling.** (1) THE CLOUDS' WATER BY THE ADIABATIC LAW IS NOT BUILT NOW — its premise (clouds too thin) measured false; it stays
OWED as the law in place of takram's density scale and linear profile (the liquid water rising with the height over the base
by the body's own air — its surface temperature, pressure and molecular weight are charter words — the extinction from the
water and the droplets' number; the coverage tables built per body), with the near-identical magnitude measured (0.16 m⁻¹ at a
650 m layer's top against takram's 0.2). (2) THE MOTION RECORDED headless: a time-lapse at the clouds' clock 60× from 3.4 km
and a real-time clip from 600 m (`VD_CLOUDS_TIME_RATE`, a bench's rate). (3) ONE LOCAL COMMIT of B153–B154, no push.

**Example.** Under a cumulus a hiker stands in a shadow two fifths as bright as the sunlit ground; under its ragged margin, in
a pale one.

## B155 (2026-10-28) — THE CLOUDS BY SEASON

**Context.** The moving clouds (B153) drew the climate record's year-mean cover; the record holds each of the chain's sixteen
seasons' cover per cell (season 0 starting at the north's spring equinox), and the year-mean wind only. The owner: **"Do 1"**
(the clouds by season).

**Ruling.** (1) THE CLOUDS' COVER IS THE SEASON'S: the climate texture's cover between the two seasons whose centres stand
round the season's angle `λ`, linearly, drawn again each 1/256 of a season (about two hours of the home planet's year;
the cover map baked and the shadows marched again on it). (2) THE SEASON IS READ OFF THE DRAWN SKY by the almanac's own law:
the sun's angle along the orbit from the node where it crosses the body's equator going north — the body's place from its
star system's origin and its pole in the system's axes, the orbit's normal off that place's motion over a second — the
same `λ` the planet's shard reads off its told row for its weather (MEASURED: −83.2757° on the client against the shard's
−83.2756°; the north's midwinter). (3) THE WIND STAYS THE YEAR'S MEAN: each season's wind per cell is computed by the
planet's shard but does not cross (an SL6 ask, the owner's word owed). (4) A bench's held season, `VD_CLOUDS_SEASON`.

**Example.** From orbit the home planet's convective cloud stands over the northern land at the north's midsummer, over the
southern sea at its autumn equinox, and is sparse at its midwinter, where it stands today.

## B156 (2026-10-28) — EACH SEASON'S WIND CROSSES TO THE CLIENT (SL6 YES); B155 COMMITTED

**Context.** The clouds by season (B155) drifted with the record's year-mean wind; each season's wind per cell is computed by
the planet's shard in the same run of the chain and was not shipped. The ask: each season's wind per cell, once per climate
solve, with the record that already crosses (stated as ~0.5 MB). The owner: **"Commit, agree to send it to the client"**.

**Ruling.** (1) B155 committed locally, no push. (2) SL6 YES: THE CLIMATE RECORD'S VERSION 4 carries each of the sixteen
seasons' wind per cell east and north, whole centimetres a second (the cells' law plus the heated winds' land–sea
departures, the season's own) — CORRECTED SIZE: 1.04 MB more (four bytes a cell a season; the ask's 0.5 MB counted one
byte a component), the whole record 1.39 MB in 43 parts of the existing `ArtifactWind` arm (no new arm); a version-3 record
recomputes through the planet's wind job. (3) THE CLOUDS DRIFT WITH THE SEASON'S WIND: the climate texture's wind between
the two seasons round the season's angle, as the cover; the drift's turnover and tolerances read that season's mean and
fastest wind. (4) CURED ON THE WAY: the planet's shard staged a recomputed wind and the season rows after the world's own
commit and never committed them, so a wind computed again over a stored world was lost at every stop; the landing commits its
rows (`artifact_boot::poll`). MEASURED headless: the home planet's record landed in 560 s, the next start read it from the
store, the client's season wind 2.9 m/s mean and 11.2 m/s fastest at the north's midwinter. One local commit, no push (the
owner: "Please commit").

**Example.** At the north's midwinter the clouds over the home planet's trades ride that season's wind, not the year's.

## B157 (2026-10-28) — THE CLOUDS' LEFTOVERS BY LAW; THEN THE WATER'S SURFACE AND THE WAVES' HEIGHT BY DEFAULT

**Context.** After B156 the clouds' register held: the light's residuals (thick cloud 6–8 % over the two-stream law, thin
cloud passing far less forward light — takram's phase), the clouds' water at takram's density scale (B154: owed for its own
sake), the sky's light under an overcast still the open sky's, the far field's octaves finer than a texel point-sampled, a
pinwheel at the climate texture's poles, the high layer at takram's one coverage, faint diagonal streaks on cloud tops, the
parent's break at Earth's 1 500 km, no shadow filter at a low sun; the low flat sheets (EIS) and the cloud layer's humidity
wait for the climate. The owner: **"Let's finish clouds leftovers. Then let's enable the water surface and height of waves
based on the winds and climate we implemented. After we can decide on what's next"**.

**Ruling.** (1) THE LEFTOVERS DONE BY LAW where the client holds the inputs:
- THE LIGHT BY THE DROPLETS: the single scattering by the droplets' own phase (Jendersie & d'Eon 2023: a Henyey–Greenstein
  forward peak blended with Draine's phase, fitted to Mie by the droplets' mean diameter), lit by the δ-scaled beam
  `e^(−(1−g²)τ)` (the light scattered into the forward peak still travels along the beam — the two-stream law's own δ
  scaling), the law's `g` the phase's own mean cosine (0.884 on the home planet). MEASURED on the slab bench
  (`cloud_light_fit droplets own-g`): reflection and transmission within 0.03 of the law under a high sun, 0.06 short at a low
  one (the law's own weak case); thin cloud's transmission 0.60 against the law's 0.60 (takram's 0.27). From above the
  clouds read about 5 % darker than takram's light (which made light).
- THE CLOUDS' WATER BY THE ADIABATIC LAW: `LWC = Γ_l·h` over each water layer's base, `Γ_l` from the body's own air (its
  charter's gravity, surface temperature and pressure and molar mass; the heat capacity an ideal diatomic gas's; the home
  planet 1.97 × 10⁻⁶ kg m⁻⁴, the textbook's 2 × 10⁻⁶ for Earth), `β = (3/2)·LWC/(ρ_w r_e)`, the weather's fullness the
  share of the adiabatic water kept (inhomogeneous mixing: the droplets keep their size); the droplets a NAMED Earth
  calibration (ACE-2's cleanest and most polluted stratocumulus, 55 and 244 cm⁻³, Pawlowska & Brenguier 2000; the spectrum's
  `k` 0.80 / 0.67, Martin et al. 1994) over the sea and over land by the land's share of each climate cell, which the client
  folds from its own coast counts (no byte crosses); the visible-cover and far-profile tables measured per body over both.
- THE POWDER NAMED: takram's powder stays as the stand-in for the diffuse light's thinning at a cloud's free surface (the
  Milne boundary layer) that the column law cannot see — on the diffuse light only, never the beam's single scattering.
  MEASURED: without it the tops read as one flat sheet (the A/B at 3 km); its law (the optical distance to the boundary)
  owed.
- THE CLOUDS IN THE SKY'S LIGHT: the air's sky-light cube takes the clouds over the air (a pass between the air's drawing and
  the engine's filtering), so the ground under an overcast and the water's reflection read the clouds (the vendored
  thirteenth change exports the probe's textures; the statement gains the droplets' `g`).
- THE FAR FIELD FOLDED: the parent field's octaves finer than the cover map's texel fade out and their variance joins the
  unresolved spread (the mean cover held).
- THE POLES: the climate texture gains a ghost row past each pole, so its read at the pole is the polar row's mean (the
  wind's mean as one vector).
- THE HIGH LAYER BY THE ANVILS: Slingo 1987's anvil cirrus `2·(C − 0.3)` over the climate's convective cover (the scheme
  whose convective law the cover already is), through the coverage table's third channel; the storms' composite kept off it
  (MEASURED: it drew its 4 000 km square as a veil from 8 000 km).
- THE STREAKS MEASURED GONE: the same stand from 3 km on the B156 build and now shows none; they went with B153's penumbra
  texel.
- THE LOW-SUN FILTER ANSWERED by B153's penumbra texel (the star's disc across the sun's line, stretched on the ground as
  the shadow is).
(2) THE OWNER'S WORD OWED: the parent's break by the body's own deformation radius (the climate's static stability is the
server's alone — one number per body would cross, an SL6 ask); the low flat sheets and the cloud layer's humidity (the
climate solved again: every planet's first solve once more).
(3) THE WATER'S SURFACE AND THE WAVES' HEIGHT ON BY DEFAULT after their flights (T7) and their cost; the waves read the
season's wind (the season read once a frame by the terrain, `vd_client::season`, for the clouds and the waves alike; a water
piece waits for its season as it waits for its wind).

**Example.** Over the sea at 600 m a cumulus base thins to a veil the ground shows through (its water grows from nought at
the base); over land the same cloud is a third thicker (more, smaller droplets); thin cloud before the sun shines at its rim.

## B158 (2026-10-29) — THE TOP'S FAR COAST FIRST, THEN THE DEFAULT; ONE MOTION SUM A VERTEX

**Context.** B157's leftovers landed (the orbit's veil cured: water pieces built before the season was read were never
asked again). The water's own surface passed its glides over the sunlit sea (no hole, no more frame-to-frame change than
the old sheet at ~300 and ~1 400 m/s) and its cost was measured (the window's path at a windy sea: the waves' height 22.3 →
32.0 ms at 10 m, 26.5 → 33.7 ms at 100 m, because the prepass and the picture's pass each sum the motion) — but switched on,
from 8 000 km its far rungs drew hundreds of kilometres of a coast's shallow sea as land, where both paths draw sea from
400 km and 60 km (W16). The recommendations: find that cause, cure it, look at the orbit again, then the default on; then
one motion sum a vertex for both passes. The owner: **"Please proceed with all recommendations"**.

**Ruling.** (1) THE TOP'S FAR COAST: the cause measured first, the cure by the one-shape law (W16, W18: a finer rung
refines a coarser one and never contradicts it), the orbit's picture and the nearer stands again; THEN the top and the
waves' height ON BY DEFAULT (B157 (3)). (2) ONE MOTION SUM A VERTEX: the waves' motion summed once a frame for each water
vertex and read by both vertex stages, priced first, the same picture. (3) The parent's break by the deformation radius
(an SL6 ask) and the low sheets / the cloud layer's humidity (a re-solve) stay owed the owner's word.

**Measured after the ruling (2026-10-29).** (1) THE FAR COAST'S CAUSE: the extractor's `wet_share` reads a column wet when its
ground code is under the level's (`t < s`); on a shelf shallower than one gap step (128 m at rung 14) the two codes TIE and
the column read dry — from 8 000 km the top drew 8.6 / 8.2 / 1.8 % less sea than the old sheet at rungs 14 / 15 / 13. THE
CURE (`vd_client::top`): each column's side is its own word (`column_under`, W18's rule: the box's ground when it stands
more than two gap steps from the level, the rung's field otherwise) and a wet column's tie reads wet (`share_box`); the sea
within 0.5 / 0.5 / 0.6 % of the old sheet's, past 8 levels against it 4.4 → 1.4 % of the orbit's picture, the windy sea
near the eye unchanged (0.004 %), the old sheet's rectangular islands gone from 400 km. THE TOP AND THE HEIGHT ON BY
DEFAULT (`VD_WATER_TOP=0`, `VD_WAVE_HEIGHT=0` switch them off). (2) ONE MOTION SUM A VERTEX REFUSED BY MEASUREMENT: the
prepass's vertex stage writing motion slots the picture's pass reads took the window's path at 10 m from 32.0 to 43.5 ms
(the prepass 7.0 → 18.7 ms; the 2 M slots all held by the far sheets, 1 191 sheets refused) — reverted; a compute pass
priced in DEFERRED (at most ~5 ms saved, more than 2 M slots), the owner's word owed.

## B159 (2026-10-29) — COMMIT; THE BREAK BY THE DEFORMATION RADIUS; THE LOW SHEETS AND THE LAYER'S HUMIDITY BY A RE-SOLVE; SPEED

**Context.** B158 landed (the top's far coast cured, the top and the waves' height on by default; one motion sum a vertex
refused by its price). Owed the owner's word: the parent's break by the body's own deformation radius (one number per body
crossing, SL6), the low flat sheets and the cloud layer's humidity (the climate solved again, every planet's first solve
once more), and the compute pass for the waves' motion. The owner: **"Commit. Agree with both, please proceed. Also
optimisations of the climate and clouds would be great"**.

**Ruling.** (1) ONE LOCAL COMMIT of B157–B158, no push (`17c7c3d`). (2) THE PARENT'S BREAK BY THE BODY'S SYNOPTIC SCALE —
SL6 YES: the climate record (version 5) carries one number per body, the deformation radius at 45° of its mean air under
its told spin by the chain's own column stability (`vd_terrain::seasons::wind::synoptic_radius_m`); the client breaks its
parent field at Earth's 1 500 km in that radius's share of Earth's (Wood & Field 2011 §3d: the Rossby radius sets the size
of the mid-latitude weather systems and so the cloud sizes' break; Earth the named calibration body), and its drift's
turnover reads the same break. The client cannot compute it: the spin is not stated to it, and a spin read off the drawn
turning differs between clients, while the cloud field must be one on every client. (3) THE LOW SHEETS AND THE CLOUD
LAYER'S HUMIDITY BY THE CLIMATE SOLVED AGAIN: the right published laws researched and measured first on the bench (one
humidity for the moist energy, the evaporation and the vapour; the stratocumulus on a free troposphere with no edge at the
cells'), then built as a generator change and every planet solved once more; the gates' runs asked when due (B74). (4) THE
CLIMATE'S AND THE CLOUDS' SPEED, NO QUALITY LOST: the climate the same bytes (B64's rule), the clouds the same picture
within the picture gates. The compute pass for the waves' motion was not part of "both" and stays owed.

**Example.** On the home planet, turning a third as fast as Earth, the largest cloud masses seen from orbit stand about three
times as wide as Earth's (MEASURED: the break 4 598 km instead of 1 500 km), and they turn over more slowly.

## B160 (2026-10-31) — THE CLOUDS BY DEFAULT; THE THREE DEFECTS UNDER THE BLACK GROUND CURED

**Context.** The black ground from the 1 500 km stand was traced to three defects. (a) At a login the realm's own look
reached the client a few frames before its parent's charter (the gateway splices the charter in once it holds it, ruling
B140), and the client's lane refused a surface without a charter FOR THE SESSION: MEASURED, the home planet was never drawn
in three logins of four. (b) The loading screen asked only of the bodies the client held, so it went on the first frame with
the planet not drawn. (c) The vendored air rebuilt the sky-view table's frame on the GPU from the camera's forward with no
fallback, so a camera looking STRAIGHT DOWN (the stand: 1e-6° off the nadir) normalised a zero vector; the sky-light cube
took not-a-number texels, the rough mips spread them, and every ground pixel lit by them drew black (MEASURED term by term:
the normal, the paint, the light, its shadow, the air's transmittance and the sun's share all finite; at the sea's roughness
the pixel clears; tilted 1°, no defect). The owner, asked whether it was only at 1 500 km: **"Enable clouds by default
please"**, then on the causes and cures: **"Agree, please proceed"**.

**Ruling.** (1) THE CLOUDS ARE ON BY DEFAULT with the climate's cover (C1, the parent field, the storms); `VD_CLOUDS=0`
draws none and `VD_CLOUDS_CLIMATE_COVER=0` draws takram's one uniform coverage, both bench controls only (B133: the uniform
cover is the look refused). (2) A SURFACE WAITS FOR ITS CHARTER (`vd_client::chunks::ChunkLane::state_surface`): no body is
built without one (slice 8b's rule kept), and none is refused for lacking one; the loading screen waits while the eye's own
realm waits for its charter. (3) EVERY READER OF THE AIR'S TABLES TAKES THE FRAME THEY WERE DRAWN IN (the vendored
`direction_world_to_atmosphere` reads `atmosphere_transforms`, the clouds' sky-light pass binds it), and that frame is
orthonormal at every view (the longer of the camera's two rejections; upstream's frame at every view within 45° of the
horizontal).

**Example.** A pilot hovering over the pole and looking straight down at the ground sees it lit; before, the whole ground
under the camera drew black while the sea beside it shone.

## B161 (2026-10-31) — THE CLOUDS' COST BY ITS PARTS; THE FLICKER'S CAUSE CURED; THE CLOUDS' BASE BY THE CONDENSATION LEVEL BENCHED

**Context.** In the window on the clouds by default the owner judged the shadows' edges better, then: **"Yes, it's better,
but movement is still very discrete"** and **"Also, are you sure that the height of the clouds is enough. Isusally it's
connecting the ground, but maybe I spawn in the mountain area"**. MEASURED: in the minutes the owner flew, frames of 70–97 ms
(10–14 fps); at the owner's last view, 1 021 m over the sea on ground about a kilometre high, inside takram's low layers
(750–2 200 m over the SEA), the GPU 57 ms with the clouds and 32 without at the capture's quarter of the window's pixels. With
the eye still, the shadows glide (no step past 1.2 levels, the same as marching every cascade every frame). On the plan —
the clouds' speed with no picture lost, the base by the lifting condensation level measured first and its data asked with
the numbers — the owner: **"Proceed"**.

**Ruling.** (1) THE CLOUDS' COST IS CUT ONLY WHERE THE PICTURE HOLDS (B159 item 4's rule): the march's parts timed alone by a
bench switch (`VD_CLOUDS_COST`; the 600 m stand: 15.3 ms, takram's march toward the ground 4.0, the second draws 4.2, the
short march toward the sun 3.1); THE CLOUD UNDER A SAMPLE IS ITS OWN COLUMN'S REST (the two-stream slab's `(column − depth)·μ₀`
in place of takram's three steps down; −22 % at the ground, within the repeats' spread, the cloud band 0.2–0.6 levels darker
as the whole cloud below counts); ONE READING OF A PLACE A SAMPLE (its cover and land's share). (2) THE WIND THAT CARRIES THE
FIELD IS ONE FUNCTION OF THE PLACE: read from the climate's own texture between the cells' centres in full precision, never
from a bake — the cover map's resampled half-float wind times draws hours old moved the cloud tops at every bake (MEASURED:
32-pixel blocks 32 levels at the median a frame under a still eye with the map's centre moved half a texel; after the cure
0.16), the small clouds' flicker in a fast flight. (3) THE CLOUDS' BASE BY THE LIFTING CONDENSATION LEVEL (Romps 2017) OVER
THE GROUND, BENCHED (`climate_bench chain-lcl`, the home planet's 16 seasons): under the energy balance's surface humidity
the sea 429 m, the land 1 600 m at the median (5–95 %: 967–2 781 m), the seasons' spread 38 / 250 m — Earth's pattern; under
the column's saturation the sea 1 494 m and fog in some seasons at the owner's stand — refused as the base's humidity. THE
BASE'S DATA CROSSING (each climate cell's base for each season, ~0.52 MB in the climate record) was asked with these numbers
— the owner: **"Yes, build it"** (SL6 YES; the window's look **"Later"**). (4) THE CLOUDS STAND ON THEIR FLOOR: the climate
record's version 6 carries each cell's base each season (`vd_terrain::seasons::condensation`, computed by the planet's shard
at load, no world change); the client folds its own ground (the pyramid's 32 km level over the sea's level, the sea's level
under the sea) onto a half-degree grid and adds the season's base between the cells' centres — the low and middle layers
stand on that floor, the high layer at its height over the sea; the clouds' shell and the shadow map's slab follow the
lowest and highest floor over the eye's cap.

**Example.** A pilot flying fast over a cloud deck sees the turrets hold their shapes; before, each 75 m of travel re-baked
the cover map and the turrets jumped.

## B162 (2026-11-01) — THE CLOUDS' SHADOWS OFF THE MAP'S GRID; EACH CLOUD ON ITS OWN BASE AND TOP BY THE BOUNDARY LAYER'S LAWS

**Asked.** After the window (2026-10-31): "shadow still patchy, not smooth … smoothen squares" (then: "I'm talking about …
shadows … for somebody who is walking on the surface"), "the bottom line is the flat surface, not believable" ("3. please
proceed with the fix"), and — once the parcel's own spread was measured at 10–30 m and the base laws researched — "Investigate
cloud height please — they all should not start from exactly same height by law"; on the bench's numbers **"Go"**, on the
tops **"Go"**, and on the data's crossing **"Agree to send"**.

**Ruling.** (1) THE SHADOWS' GRID CURED (`clouds_shadow.wgsl`): straight down on held clouds a map four times finer drew other
shadows — one line through a texel's centre sampled the shape noise's and the detail noise's own grids, so the grid decided the
shapes (the owner's near blotches were cloud shadows); now each texel is the MEAN LIGHT of four lines over its footprint (a
rotated grid), its depth that mean's from the least deep line (a floor of a millionth held every column at τ 13.8 and paled the
shadows — measured, cured), each line reading the noises at the level its spacing resolves (the noise volumes' mip chains); and a
cascade is MARCHED AGAIN BY ITS RESIDUAL DRIFT (the wind's departure from the eye's over its square and the clouds' reshaping by
the turnover law), not by the body's fastest wind (~11 marches a second of the nearest). Refused on the way, measured: the detail
left out of coarse texels (pale shadows: takram's detail step doubles the density) and the noises blurred to the texel (thin
clouds moved). The clouds' shadow on the air was built and measured (≤ 9 levels in the owner's view under a broken deck, ~1.5 ms
+ the sky light's share) and reverted — a priced option for an overcast. (2) THE CLOUDS' HEIGHTS BY THE BOUNDARY LAYER
(`vd_terrain::seasons::cloud_heights`; `docs/investigation/2026-11-01/cloud_heights_by_law.md`): per climate cell and season, from
the climate's own state — the sensible heat by the surface's balance, where the air sinks by the surface wind's divergence and
how fast by the radiative–subsidence balance, the capped layer's top by Lilly 1968 (the 0.2 entrainment ratio), the rising air's
tops by an entraining parcel (Neggers, Siebesma & Jonker 2002, τ_c 300 s an Earth LES number, η BOMEX's 0.9 over the sea and
SCMS's 1.2 over land), the bases' spread by Sorbjan 2005 at the mixed layer's top (the interfacial layer Deardorff, Willis &
Stockton 1980's measured 0.2–0.4 of the layer, its middle 0.3); MEASURED on the home planet: capped layers' bases spread σ 40–130 m
and their clouds a few hundred metres deep, the rising air's tops 0.5–6 km over the sea, a moister parcel rising higher. (3) SL6
YES: the climate record's VERSION 7 carries each season's BASES' SPREAD, DEPTH and TOPS' SPREAD per cell (three words a cell a
season, ~1.56 MB on the home planet; the planet's shard computes them at load as it does the base; no world change). (4) THE
CLIENT stands each place's cloud on its own parcel: a standard deviate as wide as the thermals (two octaves of the media's
gradient noise over the mixed layer's depth, carried with the clouds' shape draws; its spread 0.2138 and reach 4.6 measured), the
base `floor − spread·ξ`, the top `floor + depth + top spread·ξ`, takram's low and middle layers in their own shares of that
column; the far tables read at the column's height fraction, scaled by the adiabatic water's depth law; the shell and the shadow
slab cover every parcel's reach. (5) ONLY THE MOIST TAIL CONDENSES (version 8, the same day): the spread of all the air at the
layer's top hung 300 m clouds a kilometre in the owner's view (σ 240–280 m there); the record's spreads are the clouds' own, the
truncated Gaussian's past the season's cover's quantile (`√(1 + aλ − λ²)`; Weckwerth 1996, Berg & Stull 2004) — the home
planet's median 62 → 33 m. (6) THE PLAYER'S DISK CACHE KEEPS NO CLIMATE RECORD (`vd_bins::disk_cache`): keyed by the artifact's
digest, every version of the record sat in one directory and came back together, and the new reader refused the old bytes
(MEASURED: version 8 never reached the client); the wire brings it at every login. OWED: the visible cover with the thinner
columns (the cover tables were measured on takram's 1 450 m: thinner clouds draw less than the climate's cover); the day (the
land's afternoon heating), the ice's heat for the deep tops, the sea's named surface humidity 0.8, τ_c's own law; the owner's
look.

**Example.** Under a field of fair-weather cumulus a walker sees one cloud's flat base a hundred metres under its neighbour's,
and a moist thermal's tower climbing a kilometre past the rest.

## B163 — THE CLIMATE'S EVAPORATION BY THE WIND AND THE BOUNDARY LAYER: BENCH NOW, THE WORLD MOVES LATER (2026-11-01)

The owner in the window on the law's depths: **"It's way worse now - clouds became super dark and thin"** → **"Can we add those
inputs?"** → **"Yes please, fix it. Also I'd rather use existing crates for those calculations if there are any, then invent
ours. Of course and AS USUAL, we are building everything generic, not sims, so all laws should be applicable to any other
planets/moons"** → **"i'd rather try to find crates that does whole calculations of the weather, complexly"** → on the world
change: **"Bench now, move later (Recommended)"**.

(1) THE CLIENT'S INTERIM: takram's 1 450 m depth with the law's bases' spread until the law's depths stand on complete inputs.
(2) THE LAW'S TWO INPUTS ADDED (no world change): THE DAY'S HEIGHT over land (the noon's surplus of sunlight, the sun's
`cos(φ − δ)` over its day's mean, shared by the land's daily evaporative fraction, Crago 1996) and THE ICE (the condensate
freezes between nought and −40 °C, its fusion heat in the liquid–ice static energy, Romps 2017's ice branch). MEASURED: the
land's depth median 625 m, the sea's 375 m, against Earth's 1–3 km. (3) THE CRATES SEARCHED: no Rust crate runs a whole
atmosphere; the planet-generic models (SpeedyWeather.jl, ExoPlaSim, Isca) cost tens of minutes to hours a planet, give machine-
dependent bytes (B64) and draw clouds by humidity thresholds; the thermodynamics crates hard-code Earth's air — nothing to adopt,
the published forms ported with each body's constants (`docs/investigation/2026-11-01/cloud_heights_by_law.md` §5d).
(4) THE HUMIDITY SPLIT INSIDE THE CLOUDS' LAW REFUTED (the layer's budget with the climate's evaporation: 31 % of the area
saturated, the rest dry with 3–4 km bases): THE CAUSE IS THE CLIMATE'S EVAPORATION (Priestley–Taylor's, `α = 1.26`, reads the
surface's energy alone, never the wind or the air's dryness). (5) THE CURE BENCHED NOW: the climate's evaporation by the
surface layer's bulk law and the boundary layer's budget in series (Betts 1976; McNaughton & Spriggs 1986; Betts & Ridgway
1989), the layer's humidity from the same budget in place of the named 0.8, the free troposphere's from the column's own water —
on three bodies with Earth's readings and pictures; THE WORLD MOVES ONCE (a generator change, every first solve again, the ground
re-carved by the new rain) ON THE OWNER'S WORD, with the items already queued for the next generator change.

## B164 — THE CLIMATE'S BOUNDARY LAYER: DESIGN FIRST, THEN BUILD (2026-11-01)

On the bench of B163: the humidity split under the free troposphere put the clouds' bases at 3–4 km; the trade-wind layer
(Betts & Ridgway 1989) holds for a trade sea but runs away over land (its inversion at 40 km at noon) — a lawful layer needs
four pieces: THE RADIATIVE COOLING PER CELL, THE INVERSION BY THE CUMULUS' OWN TOPS (or the land's day-long growth), DEEP
CONVECTION'S VENTILATION, THE SURFACE WIND (registered B111–B113). The owner: **"Design first, then build"**. (1) ONE DESIGN of
the climate's boundary layer (the four pieces, their published laws, the readings against Earth and ExoPlaSim, the prices) with
reviews, for the owner's word before any more code. (2) THE INTERIM CLOUDS STAY (takram's 1 450 m depth, the law's bases' spread).
(3) THE BENCH CODE PARKED (`docs/investigation/2026-11-01/b163_bench/`; `vd_terrain::seasons::layer` bench-only, the vapour solve's
`Forcing::layer` its switch, `None` in the game); THE CLIMATE CHAIN ON TODAY'S LAW (Priestley–Taylor, the named 0.8) — the world
does not move. (4) The clouds' law keeps the day's height and the ice (B163 item 2; the record's version 9).

## B165 — THE CLIMATE'S BOUNDARY LAYER: THE DESIGN ACCEPTED, THE BENCH STARTS (2026-11-01)

The design (`docs/investigation/2026-11-01/climate_boundary_layer_design.md`, revision 2: two adversarial reviews of revision 1,
21 defects answered). The owner: **"I accept all that do not contradict main ground laws and rules, but accept the data transfer to
the client when necessary"**. (1) §9's ten recommendations ACCEPTED where they keep the ground laws: the bench now on three bodies
(the maps first, the cold/warm settle gate binding), the world moving ONCE WITH THE WIND'S CURE (B111/B113); the downdraughts by a
named precipitation efficiency, its loop's gain measured; α benched both ways; the column's radiation terms by Prata 1996 and Lacis
& Hansen 1974 (named), the water molecule's law for the shape; the land's evaporation kept (Turc–Pike), registered; the sea's skin
by its energy budget; the energy balance reads the layer's humidity only after its maps and the owner's word; the vapour's
residence time and the lapse's share NAMED Earth calibrations for this step, their laws registered as their own steps; built
ground on the home planet checked read-only before the world moves. (2) SL6 YES WHEN NECESSARY: data the client needs from the
layer may cross in the climate record, each crossing stated with its size when built.

## B166 — THE ATMOSPHERE'S ENERGY CLOSURE NEXT (2026-11-01)

Bench round 1 of B165 (the design §11): the cooling per cell (the aquaplanet 1.30 K/day, the home planet 0.76; subsidence 3.7–5.4
mm/s over the aquaplanet's sinking seas); the sea's layer coupled into the chain (the climate's temperature the sea's surface, the
air by the subcloud layer's heat budget) — the aquaplanet's air Earth-like (RH 0.71, base 692 m, inversion 2.1 km, the free
troposphere 0.22, air–sea 1.7 K) but its evaporation 55 % of Earth's; the home planet (wind median 1.9 m/s) dries to half today's
evaporation; on both the atmosphere's radiative loss is met only half by latent and sensible heat — the one-layer energy balance
never lets the evaporation's heat act on a temperature, so nothing bounds the evaporation by energy. The owner: **"Energy closure
next"**: the atmosphere's energy closure researched and benched (a column whose free troposphere has its own temperature by
radiative–convective / convective quasi-equilibrium, or the published closure the research finds), then deep convection, the land
and the settle gate; the wind's cure its own track; the world moves once with both.

## B167 — THE TWO-LAYER CLIMATE: BUILD IT (2026-11-01)

The design `docs/investigation/2026-11-01/two_layer_climate_design.md` revision 2 (§11; two adversarial reviews of revision 1,
14 joined defects answered). The owner: **"Let's fix it please after it's done. Please remember the main rules and laws and don't
break them. We also need to have a very performant solution. For all changes please check visuals to be believable"**. (1) THE
FIVE RECOMMENDATIONS ACCEPTED (§11.3 Q1–Q5): stage A′ as written; the transport's RH 0.8 a named calibration of Siler's
transport; one lapse this step; the radiation partition by Lacis & Hansen and the charter's own infrared optical depth with
water's increment; B114's basin cure joins the one world move. (2) THE BUILD STARTS ON THE BENCH behind its switch; the stages in
order (A′ → B′ → C′ → the moist adiabat …); the world moves once with the wind's cure, on the owner's word. (3) THE GROUND RULES
AND LAWS KEPT throughout (SL5 one world, B23/B38 no caps and named laws, B64 the same bytes, B101 one climate — the settle gate).
(4) PERFORMANCE IS A GATE: every stage timed (the year's step, the chain's call, the shard's cold spin-up at load) and kept fast.
(5) EVERY CHANGE CHECKED BY ITS VISUALS for believability (the clouds and the ground from the side, the census's pictures) before
it is called done.

## B168 — STEP THE WATER (2026-11-01)

On the two-layer bench (B167; the design `two_layer_climate_design.md` §11.4–11.7): the energy closes exactly and the converged
readings are Earth-like (latent ~85–95, sensible ~17–22 W/m², the surface RH ~0.7–0.8), but THE SETTLE GATE FAILS whatever the
layer's closure — the cause the evaporation–water loop (the bulk law's evaporation reads the column's water, the column's water is
made from it; the chain solves it a season per call, one enormous time step). The owner: **"Step the water"**: THE VAPOUR SOLVE
MOVES INTO THE YEAR'S STEPS (the column's water time-stepped beside the slab and the air; each step the sea layers, the water and
the temperatures solved in turn, the evaporation `A − B·W` implicit in the step's water), on the bench behind the switch; the
settle gate binding; the cost measured (performance a gate, B167); the game's path byte-identical until the owner's word.

## B169 — THE HEAT AT THE RAIN (2026-11-02)

On the two-layer bench with the water stepped (B168; `two_layer_climate_design.md` §11.8): the radiation in the step still rings;
WITH THE WINDS HELD the settle gate PASSES (the air 0.02 K, the slab 0.04 K, the rain 0.001 mm/day; latent 92.7 + sensible 19.1 =
111.9 W/m²) — the loop left is the wind's; Anderson's acceleration across calls does not settle it; THE WINDS STEPPED make every
year aperiodic (a ~26-day oscillation, the column's air swinging 4–7 K, the calms' sea to 309 K) — the air takes `L·E` as heat in
the step the water evaporates. The owner chose **"Heat at the rain"** (over "Speed first" and "Park the two-layer climate"): THE
AIR'S BUDGET TAKES THE LATENT HEAT WHEN THE VAPOUR LEAVES THE COLUMN (as rain or carried away) — `L·E` less the column's vapour
storage `L·ΔW/Δt`, the moist energy conserved, the calibrated moist transport kept (the split D′ only if the readings demand it);
on the bench, the season's winds first, the settle gate binding, the cost measured; the game's path byte-identical; the world does
not move.

## B170 — BOTH RISING BRANCHES (2026-11-02)

The heat at the rain (B169) leaves the call-to-call ringing unchanged (it vanishes in the season's mean). THE ROOT MEASURED
(`two_layer_climate_design.md` §11.9): under the two-layer law the aquaplanet's transport turns north TWICE in 75–100 % of most
seasons' steps — a double ITCZ (the evaporation now reads the wind: Numaguti 1993) — and the cells' law keeps ONE rising branch,
chosen all-or-nothing ("the upward crossing nearest the moist energy's maximum"), so the cells jump 4–20° season to season and the
winds ~11 m/s: the winds' law is discontinuous and nothing can settle it. The owner chose **"Both branches"** (over the equatorial
expansion and the moist energy's maximum): EVERY UPWARD CROSSING OF THE TRANSPORT IS A RISING BRANCH (the energy flux equators,
Bischoff & Schneider 2016), at the transport's zero itself; the cells' share about each WEIGHTED BY ITS OWN ASCENT (the net energy
input at it — the gross moist stability's closure, Neelin & Held 1987); one branch is today's law. On the bench behind its switch,
the settle gate binding, the cost measured; the game's path byte-identical; the world does not move.

## B171 — STAGE B: THE AIR ON THE LAYER'S MOIST ADIABAT (2026-11-02)

Both rising branches benched (B170): the flip gone, the calls still ring (the rain 6–24× its stop over calls 2–8 with the season's
winds); with the winds stepped no year is periodic (the year's change 3–23 K after 40 years) — the probe shows the equator's air
swinging 293–304 K over a 299–302 K sea, above it in 7 of 64 steps: each cell's air a free budget fed by its own latent heat, the
wind–evaporation loop with nothing to hold the air (design §11.10). The owner chose **"Build stage B"** (over parking the two-layer
climate and the held winds with Anderson's): CONVECTIVE QUASI-EQUILIBRIUM as the design's §5 states it — where the column
convects the air stands on the boundary layer's moist adiabat (`T_a` by `h*_+ = h_b`), the air's budget's residual is the
convective rain (O'Gorman et al. 2012 eq. 1), the vapour solve takes it as its sink there; the same law the one-layer chain uses
for `h_T` (B101, Neelin & Held 1987), generic for every body. On the bench behind its switch, the settle gate binding, the cost
measured, the visuals checked; the game's path byte-identical; the world does not move.

## B172 — THE FLAT TROPICAL AIR (2026-11-02)

Stage B per cell (B171) built and measured infeasible: the moist energy's diffusion couples neighbouring air at ~850 W/m²/K
(170× the column's capacity over a step), so holding one cell on its own adiabat against neighbours 0.1 K apart costs ~67 kg/m²
of condensation; 89 % of the cell-steps ran dry, every step met the 200-pass bound, the state went not-a-number (design §11.11).
The owner chose **"Flat tropical air"** (over parking the two-layer climate): THE WEAK TEMPERATURE GRADIENT — the tropical free
troposphere flat within the equatorial deformation radius (the body's own `√(c/β)`, Gill 1980, the winds' band), its
temperature the adiabat of the convecting regions' boundary-layer energy (Sobel & Bretherton 2000; Emanuel, Neelin & Bretherton
1994); each sea's boundary layer adjusts to it (the existing layer-side hold). On the bench behind its switch, the settle gate
binding, the cost measured, the visuals checked; the game's path byte-identical; the world does not move.

## B173 — THE TWO-LAYER CLIMATE PARKED (2026-11-02)

The flat tropical air (B172) benched: the band's air within 0.4 K over a year (the per-cell runs swung 11 K), but the settle gate
still fails — with the season's winds the calls ring and drift apart (rain 9–32× its stop), with the winds stepped the band swings
294–302 K and runs away; one loop under every variant since §11.6 (the winds solved a step or a call behind the evaporation they
drive), and a two-layer solve ~1 h against today's chain's 17 s (design §11.12). The owner: **"Park two-layer climate for now"**
(over the winds solved inside the step). THE GAME KEEPS TODAY'S CHAIN (the world does not move; the clouds' interim stays); the
two-layer code (stages A′, the stepped water and winds, the heat at the rain, both branches, stage B per cell, the flat air) stays
on the bench behind its switches with its findings in the design §11; the low sheets and the layer's humidity (B159 item 3) stay
open, registered.

## B174 — THE MOVE TO BEVY 0.20 NOW; THE SURFACE PHOTOREAL FROM THE START (2026-11-02)

After B173 the recommended next big thing was the ground's surface by law (B99 step 4's substance half; B75 named "no cover"
among the worst). The owner: "Should we work on this with textures right away instead of just with colours, so we don't waist
time on something to be thrown away?" — the answer: the laws of WHAT THE GROUND IS (the substance, the wetness, the cover's kind
and density) are built once and read by every drawing; only a colour-only DRAWING would be thrown away, so the drawing is
designed as the final textured one from the start (material layers with their maps, blended by their heights, projected from
three sides on steep ground, no visible repeat, wetness and snow from the climate; the far end the material's own mean, one
material at every distance — W16). The owner: "Please proceed. Yes Crimson Desert, hyper-realistic. I have bought some assets
for unity, not sure that it helps." — **B36 Q14 ANSWERED: THE ART DIRECTION IS PHOTOREAL** (hyper-realistic; the Crimson Desert
reference). Then: "Should we commit and move to bevy 0.20 first? I think we can get different quality and performance from this
update" — the answer: the move by itself changes little on screen or in the frame (the ground, the clouds, the sky patch and the
reconstruction are our own; the frame's cost is the clouds' march and the ground's vertices), but it is the base the textures,
the cover and the trees are built on (partial bindless on Metal, the texture compression tool, GPU-driven drawing of many
instances, mesh shaders as a forest road, contact shadows); since the migration design (2026-10-09) Bevy 0.20.1 (2026-10-28) and
a stable `bevy_egui` 0.43.1 (2026-10-10) were published, so road (b)'s two timing reasons are gone. The owner chose **"Commit,
straight to 0.20.1"** and **"Design beside the move"**:
1. ONE LOCAL COMMIT of everything since `17c7c3d` (B159–B174; the temporary bench names removed), no push.
2. THE MOVE TO BEVY 0.20.1 NOW, IN ONE STEP (amends B75's "Bevy 0.20 waits" and the migration design's road (b): no stop at
   0.19.1). The design's S0 first (the GPU recipe on naga 30, the GPU clock on wgpu 30), then the before record; the design's
   other recommendations as written; the checks by B74 (by look and targeted tests, heavy gates on the owner's word); a
   re-estimate after S0.
3. THE SURFACE DESIGN BESIDE THE MOVE — documents only, with reviews: textures from the start, photoreal; the substance and
   cover laws in the one generator (SL10); trees, grass and rocks art assets (V4); the open source to port named, the memory
   and frame budget measured; no code until the move closes and the design's rulings.
4. THE OWNER'S UNITY ASSETS: the only package on this machine is More Mountains' "Feel" (a C# effects kit, no use here);
   any other pack's textures and meshes are usable where its licence allows use outside Unity, checked per pack.

## B175 — THE MOVE CONTINUES; THE LEAN BEFORE RECORD (2026-11-02)

S0 measured green on wgpu 30.0.1 / naga 30.0.1 (the GPU recipe and the real self-check, the clock's own form, a cut module in
its scope; the migration design §12), and the move found larger than counted on 2026-10-09: Bevy 0.20 drops naga_oil, so our
18 shaders (265 directive lines) and the sky patch (+1 425 lines with the cloud shadows) go to WESL; the re-estimate about
23–35 working days. The owner chose **"Continue the move"** and **"Lean record now"**:
1. THE MOVE CONTINUES in one step (B174); the surface's design and, after its rulings, its generator laws (no Bevy in them)
   run beside it.
2. THE BEFORE RECORD IS LEAN: the pinned stands' pictures from the stored worlds, the digests and pins, a headless frame
   reading (about 2–3 machine hours); the full suite and coverage run at the move's end on the owner's word, with `ebe1e95`
   the "before" to compare against when something is red (amends the migration design's UP0 under B74).

## B176 — THE SURFACE DESIGN: THREE ANSWERS (2026-11-02)

On the surface design's revision 2 (`docs/investigation/2026-11-02/surface_design.md`; two adversarial reviews answered — the
shard computes the static substance at the finest level it solves and folds it by rule M; snow and wetness by season a
look-only layer; the laws with no published form out), the owner answered three of its fourteen questions:
1. **Q2 — "Earth plants as model"**: on every body with land plants, the published plant laws fitted to Earth's flora
   (BIOME1's bioclimatic limits, the tree line by Paulsen & Körner, the height by Klein et al., the woody ceiling by Sankaran,
   the Miami productivity) are the STATED MODEL, the leaf's hue by the star's photon spectrum (Kiang et al. 2007). AMENDS B41
   and B23 item 3 for plants only (their envelopes are Earth's, not one calibration constant each).
2. **Q11 — "Textures before freeze"**: the ground's substance laws and the textured material drawing go ahead BEFORE the base
   freezes, beside the move to Bevy 0.20; the shape does not move; grass, rocks and trees after the water fill; the rocks'
   and trees' collision on the game track (B105 item 4). AMENDS B99 item 3 ("the look comes after the base").
3. **Q13 — "Chart-free"**: the materials are projected in the body's own 3-D frame with the integer split per piece and a
   variance-preserving blend where projections meet — no chart, no edge, no corner (as the sea's waves, B107 item 2); about
   twice the fetches where two projections blend.
The other questions (Q1, Q3–Q10, Q12, Q14) wait for the owner's reading of the design; the move continues meanwhile.

## B177 — THE WINDOW ON BEVY 0.20 LOOKED AT; THE TESTS AT THE FREEZE; THE SURFACE QUESTIONS ONE BY ONE (2026-11-03)

The window ran on the committed Bevy 0.20 client (`ebfc1d0`) at the login stand, then over the sea at 9.9 km. The owner:
**"all good, but no clouds or water"**, then, on a cluster that held the home planet's climate record, **"see both now"**.
MEASURED: the record (the sea's wind and the clouds' cover) was absent from the store for the "before" servers' build
(`vd-shard-b0`), so each start recomputed it (372 s on the home planet) and every short capture or window ended before it
landed — the 0.18 "before" pictures carry no clouds either; once stored, a start reads it at once and the window received the
cover five seconds after the planet drew. Not the move. The owner then answered three questions:
1. **THE WINDOW LOOK ON BEVY 0.20 GIVEN** for the move (UP9's look). The readings still owed (the frame by the frame rule
   against the kept binaries, the client's order record, the capture's same-frame gate, the dither canary, the picture without
   the reconstruction at a render scale, the login's loading screen that closed before the planet drew) are registered in
   DEFERRED D-BEVY-020 and taken beside the next work.
2. **"Both at the base freeze"**: the full suite and the coverage run once, at the terrain base's freeze (B99 step 7, with the
   HR5 debt); until then the move stands on its targeted tests (the renderer's 42, the canaries, the WESL equivalence check
   over every define combination) and its pictures.
3. **"I'll rule them one by one"**: the surface design's open questions (Q1, Q3–Q10, Q12, Q14) are put to the owner one at a
   time; no substance-law code starts before its question is ruled.
THE ASSETS: the owner holds no Fab (Megascans) library; on Unity's store, NatureManufacture's "Mountain Trees – Dynamic
Nature" (8 scanned mountain firs in 63 prefabs; Unity-only wind and snow shaders). The measured CC0 catalogues (Poly Haven,
ambientCG, 2026-11-03) cover soils, mud, gravel, sand, snow, cliff faces and regolith; they hold no natural basalt/gabbro,
granite outcrop, andesite/quartzite, limestone, shale, salt crust or glacier ice surfaces — the gaps a bought pack fills when
the full material set is due (design §9). The fir pack's meshes and textures belong to the trees' step (C3), drawn by our own
laws (wind, snow), packed in the shipped build (the Asset Store EULA).

## B178 — THE SURFACE DESIGN'S QUESTIONS RULED ONE BY ONE (2026-11-03)

The owner ruled the surface design's open questions (`docs/investigation/2026-11-02/surface_design.md` §12) one at a time:
1. **Q1 — "Charter word, law + seed"**: a body's life is ONE CHARTER WORD (none / microbial crusts / land plants) the star
   system computes with the rest of the charter (B140): the published necessary conditions first, and where they hold a seed
   identity choice per body (T9). SL6 YES: one word from the star system to the planet, inside B141's solve-words digest (a
   change re-solves that body's surface post-pass, never its shape).
2. **Q3 — "Yes, send it"**: SL6 YES — THE SEASON RECORD (per climate cell and season the snow line, its edge width and the
   season's water, ~0.78 MB raw) as the climate record's version 10 on the existing `ArtifactWind` arm; the whole record gets
   the tiles' adaptive Rice coder; its gate widens to bodies with air and a day.
3. **Q4 — "Yes, after the bench's size"**: SL6 YES ON ITS MEASURED SIZE — THE SURFACE PLANE (per solved fine cell the soil
   depth and the substance and cover shares, a post-pass under its own `SURFACE_VERSION`, coded beside the heights; AMENDS
   B105 Q4); the bench's per-tile cost comes back to the owner before it is final.
4. **Q5 — "Yes, send it now"**: SL6 YES — THE FAR SHARES PER 8 KM NODE (a new bulk class and its arm; the fold of the solved
   tiles, the calibrated closure elsewhere, replaced under the arrival ramp); the bench measures its size and the closure's
   accuracy without gating it.
5. **Q6 — "Art clumps, placed procedurally"**: grass under V4 as written — art clumps and blades instanced at their own detail
   levels, placed by hash per piece; `bevy_grass`'s machinery ported (MIT).
6. **Q7 — the owner: "If we don't have CC0 of a very high quality or suitable for our needs … we will buy"**: CC0 where it is
   of very high quality and suits the need, BOUGHT otherwise, each licence checked (Fab Standard, the Unity Asset Store's
   EULA, CC0), shipped packed, listed in THIRD_PARTY_NOTICES (AMENDS B107 item 4 for the ground). THE BUY LIST (2026-11-03,
   measured against Poly Haven's and ambientCG's catalogues): natural basalt, granite outcrop, limestone, layered shale,
   salt crust, glacier ice, and a layered sandstone upgrade — scans of natural surfaces, seamless, 4K or more, the full PBR
   set. Unity assets usable (the raw meshes and textures through the import tool; Unity's shaders not).
7. **Q8 — "4K, but we should be able to configure that"**: THE MATERIALS AT 4K (1 GiB for sixteen), THE SIZE A CLIENT SETTING
   (2K for a smaller device; one source, the mips cut at load).
8. **Q9 — "Out until a law"**: sand seas, the ever-glaciated till, desert varnish and pavement, the soil's colour beyond the
   weathering degree, the groundwater depth, volcanic ash, the airless maturity clock, icy-moon gardening and the named
   hydrology ratios stay OUT, each named; none replaced by a stand-in.
9. **Q10 — "Bench first, replace if better"**: the bare-rock law (the measured exposure E/P₀ and the threshold slope)
   replaces today's `(S/1.25)²` only where its share maps beat it on three bodies, judged by the owner's look.
10. **Q12 — "Displacement, ≤ 0.5 m"**: within ~50 m of the eye a finer drawn grid displaced by the material heights (correct
    depth, motion, contact shadows and silhouettes), bounded to F2's half metre; no parallax.
11. **Q14 — the owner: "I thought that we built very generic mechanisms that can be applied to all planets … the granularity
    of the solve should be the same (believable) while physics and laws will give different results — like no atmosphere,
    rocks only"**: ONE MACHINERY, ONE GRANULARITY FOR EVERY BODY — the fine level (128 m and 16 m) solves on every planet and
    moon as the eye approaches, its laws giving each body its own result (no air: no rivers, no soil from rain; rock,
    regolith, craters). Today's gate on a sea (`fine/read.rs:105-112`) is a DEFECT to cure, not a scoped exception; how the
    fine laws read a body without water (the base level at closed basins, the processes that remain) is designed first,
    then built before the surface laws are judged on the desert world and a moon.

## B179 — THE FINE LEVEL ON EVERY BODY: SEVEN ANSWERS (2026-11-03)

On the design `docs/investigation/2026-11-03/fine_level_every_body_design.md` revision 2 (two adversarial reviews answered,
`fine_level_every_body_review_A_rules.md`, `…_review_B_technical.md`), its questions put one by one:

1. **Q1 — "River law over time"**: WHERE LITTLE OR NO WATER REACHES, THE JOINT LAW'S TRANSIENT BY THE LANDSCAPE'S TIME — one
   continuous law (the joint law's wave speed against the time since the ground was last raised, B37/B45/B46): with no water
   the start ground stands exactly, with little the ground stands between its start and its steady state; no switch at
   zero. The body's age stands in for each node's landscape time as a NAMED INTERIM until the next generator change stores
   it. Price measured on the bench (wet tiles ~15–30 % slower, ESTIMATE; home tiles move only on relict ground, counted).
2. **Q2 — "One law, bench first"**: ONE CRATER LAW AT BOTH LEVELS — production by the published size law, degradation by the
   impact flux, crater-on-crater erasure, Pike's shapes in each body's own transition units, NO CAP (the 5 % saturation, the
   Hartmann line and Apollo 15's equilibrium are READINGS, B23); benched first; the 8 km solve takes the same laws and stores
   its crater record at the next generator change (every first solve again; until then a registered step at 16 km).
3. **Q3 — "Only where ground is relict"**: craters enter the start ground on every body and the transient (item 1) decides
   where they last; none under standing water (a NAMED INTERIM until the water column's screening, burial and a new hollow's
   fill are laws).
4. **Q4 — the owner: "We have the rungs based on the distance and visibility. So 16m is not the finest for the walker for
   example. The laws should be the same despite of the planet/station/whatever we are talking about"; then "Start + law's
   change"**: THE 16 m SOLVED SHAPE = THE START GROUND PLUS THE LAW'S CHANGE FINER THAN 128 m, one formula for every body,
   station or realm that holds terrain (amends B96 item 1's wording: where the law changes nothing, nothing is added); the
   drawn rungs finer than 16 m read the solved shape smoothly (B81 Q1) and the surface gives the finer look (B178 Q12); the
   stored 16 m tiles move once (a tile version step), the on-foot references compared under B71.
5. **Q5 — "Same law everywhere"**: IMPACT DEGRADATION ON EVERY ROCK SURFACE, air or none — the flux is the body's own impact
   history; the air's screening of small impactors a sharp floor as a NAMED INTERIM until the gradual law; the screened share
   read on the bench. Wind erosion stays OUT (B178 Q9).
6. **Q6 — "Count first, cure before freeze"**: THE GEOMETRIC GATE (the fine tiles need a power-of-two cells a node, from about
   162 km radius) COUNTED NOW by a headless census of every round body in THE world (no solve) and registered in DEFERRED; its
   cure (tiles cut in the ladder's own cells) designed and built BEFORE THE TERRAIN BASE FREEZES; this step stays on the
   bodies that fit.
7. **Q7 — "Retire it everywhere"**: on a body whose fine levels apply, the noise octaves under the 8 km shape RETIRE AT ONCE
   from every rung and from the safety net, after the owner's look at the pictures (B79 Q4).

## B180 — THE GROUND'S NEXT STEPS: SUBSTANCES, LAW COLOURS, RELIEF (2026-11-03)

After the owner's window look at the first textured ground (*"I saw textures, it looks ok, but far from believable. Do we
have only 1 type of texture for now?"*) and the ask *"We also need to apply (don't know concrete name) maps, so textures looks
volumetric"*:

1. **"Substance laws + all picks"**: the substance laws (the surface design's L1) come next, all sixteen picks imported. The
   first slice's bench (`docs/investigation/2026-11-03/substance_bench_L1a.md`, `crates/bins/examples/substance_bench.rs`)
   and its eight recommendations ACCEPTED ("Accept all"): the bare-rock split benched against DiBiase/Heimsath 2012 before
   L2; the rise read in the macro solve's form (with the rock's erodibility) and the fine level's omission registered; four
   soil bins by the weathering degree's quarters with the degree a continuous tint; the airless regolith's depth waits for
   B179 Q2's crater law; THE MARINE ROCK PROVINCES ON A WATERLESS BODY a DEFECT, cured at the next generator change (the
   province law reads whether the body ever held water); the body's age stays the landscape time's interim (B179 Q1); the
   dry season with the season record (L3); one salt-crust material until a groundwater law.
2. **The law colours ("Adopt, show pairs")**: the sixteen materials' albedos from measured spectra folded under an
   equal-energy light (`docs/investigation/2026-11-03/ground_law_colours.md`) are the paints' colours NOW — the far picture
   changes (the rock face ~40 % darker and warmer, the snow brighter and neutral), shown in before/after pairs; the frozen
   references re-frozen only on the owner's judgement (B71). **Limestone ("The 25-sample mean")**: the mean of 25 measured
   limestones, dolostones and marbles, [0.401, 0.373, 0.330], over the single weathered sample.
3. **The near-eye relief (`docs/investigation/2026-11-03/near_eye_displacement_design.md` rev 1, every recommendation)**:
   Q1 THE RELIEF ON EACH PIECE (b2: a CDLOD grid on each near rung-0 piece's own lattice, its base the drawn mesh itself);
   Q2 THE TRUE METRES FITTED FROM EACH SCAN'S OWN NORMAL MAP (a scan whose swing passes F2's 0.5 m refused and flagged, never
   scaled down); Q3 THE REACH BY ONE RENDER PIXEL (an octave drawn while its swing covers a render pixel: ~49 m on rock, ~30 m
   on soil, ~10 m on snow, ESTIMATE); Q4 THE CONTACT SHADOWS switched on with the relief and priced on its bench. Stated to the
   owner: the scans' own relief is centimetres (the rock face ~18 mm RMS, ~0.1 m peak to peak, ESTIMATE) — the larger volume
   is the rocks' step (C2) and rougher scans, never a scaled height.

## B181 — THE SUBSTANCES DRAWN FROM THE NODE LAWS ON BOTH HOSTS (2026-11-04)

On the first build of "node laws on both hosts" (`docs/investigation/2026-11-03/substance_node_draw.md`: `vd_terrain::substance`
in the fenced float, the client's per-piece material grid blended between 8 km nodes, the remainder of each pixel drawn at its
law colours; 600 m +1.6 ms, the walker +0.8 ms):

1. **"Commit only"**: the step committed; the window look later.
2. **"Full contrast"**: on bare rock the strongest of the province's rocks is textured over the WHOLE rock part at its scan's
   full contrast, the colour still the share-weighted law colours' mean (the texture's deviations average out) — until the
   outcrop rule (C14) gives each place one rock.
3. **"Ship it at the next world change"**: the client rebuilds each node's law water from its discharge byte (median 0.94 of
   the exact sum, the same dominant material on 95 % of the land) until the exact water byte (B79 Q3) rides the next artifact
   change.

## B182 — THE SECOND SCALE KEPT, TO BE MADE CHEAPER (2026-11-04)

The surface design's second scale built (§6.3 item 10): each class's large-period aerial scan (rock 90 m, soil 25 m, snow
80 m) multiplies its class's colour by its LUMINANCE's ratio to its own mean (the mean exact, the law colour's hue kept —
MEASURED: a ratio by channel carried the rock scan's grass onto bare rock), hex-tiled like the near textures, its mips ending
it far away on their own. Priced by the blink: +3.0 ms at 600 m and +2.0 ms at the walker on the capture (colour alone +2.3 /
+1.6 ms). **The owner: "Keep, then make it cheaper"** — committed as built; next its reads cut to the pixel's dominant
class's scan, measured.

## B183 — THE HAZE'S CUT KEPT; THE SECOND SCALE FOR ROCK ONLY (2026-11-04)

The haze's cut built (B182's "make it cheaper", the owner's choice "Cut by the haze"): every ground texture is read only
while its measured contrast at the pixel's mip, times the air's luminance transmittance from the eye, still reaches a
display level — the sky's own terms and falloffs (`vd_client::sky::haze_words`), integrated in six steps over the part of
the view inside the air's shell (held within 0.02 of a fine integration, from orbit too); the shader's transmittance
verified against the law in a picture (≈ 1 near the eye). MEASURED at 600 m over the hills: no saving (+5.45 → +5.69 ms; its
own ~0.2 ms) — the second scale's reads there stand in clear air (75–98 % of the light passes); it cuts in long hazy views.
FOUND beside it: two identical logins of the textured ground differ by ~4 levels, a speckle of the reconstruction's jitter on
fine texture (the picture gates' run-to-run tolerance must account for it). **The owner: "Keep it; second scale for rock
only"** — the haze's cut committed; the soil's and the snow's second scales dropped (the soil's barely changed the soil plain,
snow is rare), the rock's kept.

## B184 — THE SECOND SCALE KEEPS ITS THREE SCANS; REOPENED WITH THE OTHER MATERIALS (2026-11-04)

Amends B183's last item. The rock's scan alone was built and measured (folded blink, the capture's size: the textured
ground +5.64 → +3.23 ms at 600 m, +2.68 → +2.05 ms at the walker; none +1.92 / +1.29 ms) — but B183's premise ("the soil's
scan barely changed the soil plain") was WRONG at these stands: at the walker 53 % of the pixels moved by over 8 levels
(two identical logins differ by ~4), and from 600 m the soil slopes went plain tan. The soil's scan read for its colour alone
saved almost nothing (+5.34 / +2.54 ms: its price is its colour reads). **The owner on the pairs: "Let's keep 3 scans -
better visually. But we should reopen the topic when we will add all other materials"** — the second scale stays as B182
committed it (the rock's, the soil's and the snow's scans); the haze's cut stays; THE SECOND SCALE'S COST IS REOPENED WHEN
THE OTHER MATERIALS ARE ADDED (the buy list, B178 Q7).

## B185 — THE NEAR-EYE RELIEF'S FIRST SLICE COMMITTED, CASTING (2026-11-04)

The owner, on R2a's report: **"Please commit, ideally we have it fixed - shadows should be casted please"** — the relief CASTS:
the shadow pass places a node's point exactly as the picture does (the relief's shader block word for word in both ground
shaders, one render pixel for both — the CPU's, never the sun's view). Committed with it: R0 (each octave's metres from its own
normal map, the confirmed height in the alpha; `built20/`), R1 (the census; the base is the drawn ground's outermost crossing
across the piece's neighbours), R2a (the base maps, the nodes, rung 0's sink) — the design's §12–§14 — and the sidecar's curves
read at last (B182's last-shown mip and B183's haze cut had run on no curve). FOUND beside it and registered: the walker's picture
differs from one login to the next (its materials; cause open), so pairs are taken inside one login; B184's evidence was
confounded by it (the owner's choice stands, the pairs may be redone inside one login).

## B186 — CONTACT SHADOWS ON BY DEFAULT (2026-11-04)

The relief's pairs inside one login at the walker (the relief ±1–2 cm within 17–26 m, +0.22 ms on the capture's render; the
sun high there, no stand with a low sun near the feet) and Bevy 0.20's screen-space contact shadows (+0.37 ms; 3.7 % of the
pixels darker by over 8 levels along ledges and steps). **The owner: "On by default"** — contact shadows ON with the relief
(`VD_CONTACT_SHADOWS=0` a run's control, `blink` the in-login pair), the engine's own march at its defaults an interim until a
law sizes it; with it the relief's eye height read over the ground the eye stands on (no node drawn before at two stands).


## B187 — THE GROUND'S SMALL SHADOWS FROM THE TEXTURES' OWN HEIGHT (2026-11-04)

The owner asked whether the relief's shadows were fixed. MEASURED (pairs inside one login, the same-phase noise beside): three
defects cured in the working tree — (1) since B183 (`d7a435f`) both ground shaders read each slot's lattice words two header
`vec4`s a layer too early (the curves and the relief had grown the header): every texture tap read other words — the walker's
materials changing between logins (15 levels → 0.13 now) and seams at the pieces' borders; every textured picture since then,
B184's pairs included, was drawn with the wrong words; (2) the relief's base maps were made once and never again, so the relief
stood on an older ground at one walker login in three; (3) the shadow pass never had rung 0's sink, so in the shadow map rung 0
stood over the relief's dips and darkened them in a speckle — most of what the relief seemed to do (4.24 → 1.01 levels at the
walker). With the cures the relief CASTS correctly but NOTHING SHOWS: 0.18 against 0.17 at the walker (the star 74° up), 0.08
against 0.05 on a sunlit plain with the star 12° up and to the side (relief ~2 cm) — its centimetres cast below the shadow map's
texel and the engine's contact march. CORRECTED: B186's "3.7 % of the pixels darker along ledges and steps" was one band beside
the capture's ruler ball (the march hits the ball; the ruler exists in captures only); elsewhere the march changes nothing.
**The owner: "Height-map self-shadows"** — each ground pixel marches its textures' own confirmed height (the BC7 alpha, R0's
metres) toward the star — the parallax self-shadow (Tatarchuk 2006) — inside the textured ground, no new data; built on the
relief design's next section, judged at the 12° stand and the walker with its price.

## B188 — ONE NEW LIBRARY: THE SCANS' TILT OFF, EACH MIP'S STEEPEST SLOPE RECORDED (2026-11-04)

B187's textures' own shadow MEASURED (geometric steps; pairs inside one login): small grain shadows where the star grazes the
ground under ~8° (a band at the 12° stand), nothing at the walker (74°); +2.39 ms on the ground pass at the 12° stand and +2.89
ms at the walker — the march runs wherever its longest possible shadow passes a pixel though the field never rises as steeply
as the star there. FOUND beside it: the HONEYCOMB at a low sun is the LIGHT — each scan's normal map keeps its camera's mean
tilt (R0's `lean`: `soil_weathered` 5.7°, `snow` 12.6°) and every hex tap turns it another way; under a 12° star a 5.7° lean
swings the direct light nearly threefold. **The owner: "New library: tilt off + slopes"** — the import takes each scan's mean
slope off its normals (a periodic height has none; the tilt is the camera's, the ground's mean is the drawn ground's normal) and
records each mip's steepest slope of the confirmed height (the share steeper than it under one display level), so the march runs
only where the field can rise over the star; then the price again and the pairs at the 12° stand and the walker.

## B189 — THE NEW LIBRARY AND THE TEXTURES' OWN SHADOW ON BY DEFAULT (2026-11-04)

B188's library BUILT (`built21/`): each scan's mean slope off its normals (R0's refit reads at most 0.016 left; `snow` 12.6° →
0.2°) and each mip's steepest slope recorded — THE HONEYCOMB GONE at the 12° stand (3.60 levels, the patches continuous soil),
0.45 levels at the walker. The textures' own shadow MEASURED on it: clusters of small grain shadows where the star grazes the
ground; +2.55 ms on the ground pass at the 12° stand and +3.46 ms at the walker, where nothing shows (the steepest-slope bound,
read at the pixel's own footprint, skips little: the walker stands among rock slopes the star climbs only 30–50° over).
**The owner: "On by default"** — the textures' own shadow stays ON as built (switch 32768 the in-login pair); **"Commit now"**
— one local commit of the three cures, the shadow, the import's tilt cure and the slope record; the window on `built21`.

## B190 — THE POINT LAWS AND THE OUTCROP RULE NEXT (2026-11-05)

The owner on the soil at six hours of the star (65° to 2°, `built21`, the committed client): "What are next? Adding more laws
and textures for the terrain?" — the surface design's order (§11) put before them: the point laws on the shard (L2: soil
depth, bare rock, alluvium, wetness, the cover — S1–S7 — at the finest level solved, the surface plane and the far shares
crossing as ruled in B178 Q4/Q5) with the outcrop rule (C14), then the snow law and the season record (L3), the volume
reading the words (L4), the bought scans and cliffs, then grass, rocks and trees. **The owner: "Point laws + outcrop rule"**
— L2 with C14 next, the bench and its maps on three bodies first, then the pictures. Registered beside it: the soil at a
65° star reads flat and milky (a look owed); the relief's R3 gates; a cheaper self-shadow.

## B191 — THE CLIFF LAW FIRST: ROCK STANDS STEEPER THAN SOIL (2026-11-06)

The point laws' sources read (`docs/investigation/2026-11-05/point_laws_sources.md`): no published law gives the bare-rock
share by the erosion rate; the one published form is DiBiase et al. 2023 Eq. 4 — the share a linear ramp in the hillslope's
MEAN ANGLE from 35° (the game's own threshold) to the rock's critical angle, 49–57° by its fracture density (Neely et al.
2019); on today's 16 m ground, held at tan 35° (B97), it is nought everywhere. L1a's node rule ("the patchy band ends at 2·P₀",
what draws the belts bare today) is contradicted by every dataset read. **The owner: "Cliff law first"** — the 16 m solve lets
ROCK stand up to its own critical angle by its fracture density while soil stays at the threshold, and the bare share follows
by DiBiase 2023's ramp; the fine solve changes (unbuilt ground moves, B81 Q8; a fine version); the bench and side views first.

## B192 — THE CLIFF LAW BENCHED WITH THE CALIBRATIONS THAT EXIST (2026-11-06)

The cliff law's sources read (`docs/investigation/2026-11-06/cliff_law_sources.md`): Culmann's critical height confirmed (g
explicit; interbedded beds read the weakest bed); no law turns intact strength into a rock mass's — its c and φ exist only as
Earth's landscapes back-calculated per class (sedimentary interbeds, young clastics, a weathered face, granitoid), none found for
basalt, limestone, marble, gneiss, quartzite or salt; with them rock stands steeper than 35° only under ~190–430 m of relief and
taller slopes lie under 35°. **The owner: "Bench with what exists"** — bench only, no world change: each published calibration
named with its source, the rocks without one at the sedimentary class's values and marked so; side views at the walker's belt
and a plain showing both sides of the law; a research round for the missing rocks beside it.

## B193 — CLIFFS BY THE LAYERED ROCK, WITH TALUS (2026-11-06)

The cliff law benched (B192; `surface_bench --cliff` at the walker's folded belt): Culmann's rock-mass law makes the slopes
steeper and sharper (links over 45° 1.2 % → 9.0 % at Santa Cruz rock, 24.6 % at Chuckanut) but no believable cliff — it is a
whole jointed mass failing as one slope, and the 16 m height field draws a wall as a steep ramp. **The owner: "Not sure if those
are visually believable cliffs" → "Layered-rock cliffs + talus"** — the cliff law of LAYERED ROCK: the soft bed undercut, the
hard bed broken in blocks along its joints standing as a near-vertical wall its own thickness tall, the talus apron below at
its angle of repose (Howard & Selby 1994; Ward, Anderson & Haff 2011; Glade, Anderson & Tucker 2017; Glade & Anderson 2018;
Kirkby & Statham 1975) on the beds the game already holds; the sources first, then a bench at a layered place with side views.
Culmann's bench stays (its tests, `solve_l2_cliff`) for the jointed massive rock's slopes.

## B194 — THE LAYERED CLIFFS BENCHED AT BOTH EXTREMES OF THE TALUS (2026-11-06)

The layered-rock cliff law's sources read (`docs/investigation/2026-11-06/layered_cliff_sources.md`): on horizontal beds both
beds retreat together (Perne et al. 2017); under the joint law a hard bed is a CLIFF where `(K_soft/K_hard)^(1/(n−1))·S_soft`
passes the slope it can hold (K ∝ T⁻² per bed, Sklar & Dietrich) — sandstone over shale at soft slopes over ~17°, quartzite
over ~3°; the face vertical along the joints, as tall as the bed (69 m on the home planet) less its talus; a block falls at
an undercut of `min(w/2, √(σ_t·h/(3ρg)))`; the talus at its repose, its reach by Fisher–Lehmann; the cliff bare only where the
debris is cleared as fast as it falls — the block breakdown rate has NO LAW (Earth measures only). TODAY'S SOLVE READS THE
ERODIBILITY PER PROVINCE, so no cliff can form: a per-bed erodibility is needed. **The owner: "Show both extremes"** — the bench
reads each point's erodibility from the bed at its own height, and shows the cliffs twice: the debris always cleared (bare
walls) and always kept (the aprons by Fisher–Lehmann at the repose angle), side views at the plateau edge beside today's ground.

## B195 — THE LAYERED CLIFFS DRAWN AS CONTOUR BANDS (2026-11-06)

The layered beds benched (B194; `surface_bench --beds` at the shelf plateau's edge): each 16 m point eroding as its own bed's
rock and Perne's undercut test find where faces belong without running away, but a face drawn point by point along the
drainage paths breaks into ROWS OF PINNACLES — a cliff is a line along the contour of the hard bed's base, which a per-path
solve cannot draw. **The owner: "Contour bands"** — after the solve, each hard bed Perne's test finds undercut becomes one
vertical step along its own contour (the ground inside its height range to its base below the line and its top above it: a
bench below and a bench above, the volume kept); bench and side views at the same plateau edge.

## B196 — THE CONTOUR BANDS NOT BELIEVABLE: RETHINK THE CLIFFS (2026-11-06)

The layered cliffs drawn as contour bands (B195; `surface_bench --beds`): continuous walls ~138 m tall along the contours, benches
above and below, the volume kept. **The owner: "Not believable, rethink."** Read: a cliff reads as a cliff by its 1–10 m form
(joint sets, buttresses, chutes, fallen blocks, alcoves, thin banding, talus cones), which a 16 m height field cannot hold — any
law there draws a cliff as one smooth step; the beds are one uniform thickness and dead horizontal; a height field stretches a
wall and holds no overhang. The laws can say WHERE a cliff stands, how tall and of what rock; its LOOK needs finer form — the
1 m volume carving faces by law (block release on joint sets) or law-placed rock-face assets dressing a volume carve within a
bound. The road the owner's to choose; the benches (`surface_bench --cliff`, `--beds`) and their bench-only code stay.

## B197 — THE CLIFFS CARVED BY LAW IN THE 1 m VOLUME (2026-11-06)

**The owner: "1 m volume carves by law"** — the cliffs wait for the volume (B99 step 4): the 16 m (and 128 m) solves decide
WHERE a cliff stands, how tall and of what rock (the layered beds, Perne's undercut test, Culmann for jointed massive rock),
and the 1 m volume CARVES the face by law — block release on joint sets, the joint spacing from the bed's thickness (Earth
ratios named, e.g. Bai & Pollard's 0.8–1.2), fallen blocks and talus — one shape for the picture, the collision and the dig.
Today's ground stands until then; the benches' bench-only code stays.

## B198 — THE 1 m CARVE BUILT PROPERLY; ANOTHER LAW OR EDITABLE ASSETS IF IT FAILS (2026-11-06)

The side comparison (`surface_bench --beds --carve`, the shelf plateau's edge; today's ground, the 16 m contour bands, a 1 m carve
prototype): the prototype — each hard bed cut at one face line, its thin layers set back block by block on joint sets spaced by
their own thickness, talus at the feet — reads as a banded wall of ledges and broken blocks, the nearest of the three to a
layered cliff, crude on the bench (axis joints, a height field, flat grey). **The owner: "Let's try it out. But if we will
figure that the proper build still doesn't look believable, we can switch it to another law, or use the assets, placed by law
(but the assets should be editable, so we will need to discuss the ways in this case)"** — THE 1 m CARVE BUILT PROPERLY (the
cell pass on both hosts, the 16 m solve's per-bed erodibility, the window's look); if it fails the look: another law, or rock
assets placed by law and EDITABLE (the ways discussed first).

## B199 — THE CLIFF CARVE PREVIEWED IN THE WINDOW FIRST (2026-11-06)

The carve's design reviewed (`cliff_carve_design.md` §9: the rules 7 blocking, the code 3 blocking) and its thin layers read
(platform beds exponential ~0.5 m, mechanical layers ~0.8 m, joints saturating ~1 m apart — most under the 1 m cell): the proper
build is ~5–8 weeks (the face decided in the 16 m solve and shipped per tile — an SL6 ask —, every fine tile re-solved, the
ladder's bounds reworked, walls needing the cell collider). **The owner: "Window preview first"** — a CLIENT-ONLY PREVIEW behind
a switch at one stand (the bench's carved ground drawn near the eye, artifacts accepted, NEVER SHIPPED, the drift gate not
claimed for it) to judge the carve's believability in the real renderer before the weeks; ~1 week.

## B200 — THE SIDE COMPARISONS ON THE PROPER BUILD (2026-11-06)

**The owner: "Do the side comparisons with proper build"** (amends B199): no throwaway preview — the carve is BUILT properly
(the design's revision 2 answering both reviews, the owner's rulings on its questions, then the slices) and the side
comparisons are made on it in the window, today's ground beside it by a run's switch.

## B201 — THE CARVE'S FIRST RULINGS (2026-11-06)

On the carve's design revision 2 (`cliff_carve_design.md` §R.8): **Q1 SL6 YES** ("Yes, it may cross") — each 16 m cell's face
word (the signed distance to the face line and the face bed, ~2 bytes before coding, most cells none) crosses with its tile
from the planet's shard to the client; **Q2 GLADE'S CALIBRATION NOW** ("Glade's calibration now") — the talus from the first
comparisons, its buried height by Glade et al. 2017's measured block breakdown, a named Earth calibration; **Q3 THE MIDDLE
CONTOUR** — the face line at the bed's middle contour (the volume balanced, rule M); **Q4–Q6 (the world change: the cap-rock
bench retired, every fine tile re-solved with a carve word in the frozen patch, the macro solve's per-province K an interim)
"Discuss first"**.

## B202 — THE WORLD CHANGE FOR THE CARVE (2026-11-06)

After the discussion (the frozen patch not yet built — its carve word joins the patch's design when it is): **the cap-rock
bench RETIRES EVERYWHERE** ("Retire it everywhere"; `GENERATOR_VERSION` 28 → 29; the seed-drawn bodies move slightly; the
goldens, the pins and the self-check re-recorded); **BOTH FINE LEVELS RE-SOLVED NOW** ("Both levels now") — each point's own
bed's erodibility in the 128 m and the 16 m solves before the side comparisons (`FINE_VERSION` and `L2_VERSION`); **the macro
solve's per-province erodibility "Discuss further"**.

## B203 — THE MACRO SOLVE'S ERODIBILITY BY THE LAYERED STACK'S OWN LAW, NOW (2026-11-06)

After the discussion: today each 8 km node erodes at `(T_shale / mean T)²` over its province's four rocks; a node cuts down
through many beds (138 m apart against kilometres of erosion), and a river cutting alternating layers spends longer in the hard
ones, so the stack's effective erodibility is the HARMONIC MEAN `1 / mean(1/K)` ∝ `1 / mean(T²)` (Forte et al. 2016; Perne et
al. 2017) — 6–9 % slower (the flat shelf 0.36 → 0.34, the crystalline basement 0.090 → 0.082); a per-bed K at 8 km by the
node's mean height refused (a node spans many beds; its K would jump as its mean crossed a bed, shaking B39's gate). **The
owner: "Harmonic mean now"** — with the carve's world change: the stored-world key moves, every 8 km world solved again once,
the pins re-recorded. THE ORDER: the bench code's tests (HR5) → R-0 the macro harmonic K → R-1 the fine solves' per-bed K, the
face decision and δ (bench) → R-2 the tile's face word → R-3 the kernel (`cliff::surface` at the five doors, the cell's
horizontal gap, the cap-rock bench retired, the talus by Glade's calibration) → R-4 the bounds → R-5 the crossing and THE SIDE
COMPARISONS in the window; the world moves once.

## B204 — THE CARVE'S BUILD CONTINUES WITH ITS SMOOTH WALLS (2026-11-06)

Told before the face decision's build: by the published laws the thin layers (~0.8 m) and the joints (~1 m) stand under the
volume's 1 m cell, so the lawful carve draws SMOOTH vertical walls along the contour (the 16 m bands' form resolved at 1 m, no
zigzag) with talus, the banding only the textures' and the relief's; the prototype's ledges came from placeholder sizes.
**The owner: "Continue the build"** — R-1 to R-5 and the side comparisons in the window.

## B205 — THE CLIFFS CURED ON THE BENCH FIRST (2026-11-07)

The bench drew the design's column (§R) at 1 m beside today on four stands (`cliff_carve_design.md` §R.9): stepped tablelands,
every wall the beds' one thickness (138 m), a ledge at each face's foot, faces ending sideways in 16 m sawtooth walls, thin towers
on narrow ridges, faces in basement and folded rock; by Glade's calibration the faces stand mostly bare on 94.6 % of the layered
land. **The owner: "Cure on the bench first"** — the defects cured by law on the bench (each hard bed at its own steady slope by
Perne's law under the rock mass's limit, Culmann; faces only in flat-lying beds; the beds' thickness; the ledge), then pairs
again, before any of R-1's port.

## B206 — THE HARD BEDS STAND AT THEIR OWN SLOPE IN THE 16 m SOLVE (2026-11-07)

B205's bench (`cliff_carve_design.md` §R.10): by Perne's law a hard bed stands at 46–60°, not vertical; redrawn at 1 m it made
teeth on ridges and lens-shaped talus; held in the 16 m solve the drainage carves rock escarpments with buttresses and gullies —
no sawtooth ends, towers or ledges, no new data to cross. By Culmann on Earth's sedimentary envelopes a face stands vertical
only under 17–35 m. **The owner: "16 m, Perne under Culmann"** — in the 16 m solve a point in a bed stronger than the one under
it, in a flat-lying stack, holds at Perne's `(K_under/K)^{1/(n−1)}·tan`, at most the rock mass's critical slope at its bed's
thickness (Chuckanut's envelope on the body's gravity, a MARKED Earth calibration); the 1 m wall design (the face word, the
kernel, the bounds, its SL6 crossing) RETIRED; the vertical face (under ~35 m), one bed thickness, dipping rock and the rock
mass's own law registered (D-TERRAIN-14).

## B207 — CLIFFS BY THE ROCK MASS'S STRENGTH AND BY THE GLACIERS (2026-11-07)

Shown eight mountain stands on the B206 ground, the owner: *"It looks almost the same as before, but just a bit better. We don't
have cliffs anywhere, right?"* — told: none (the hard bands ~49°, the rest at the soil's 35°; Culmann with Earth's one sedimentary
envelope leans every face over ~35 m; the mountains' cliffs on Earth come from strong massive rock and from glaciers, neither
modelled). **The owner: "Do 1 and 2 if it will not remove believability and will bring cliffs in"** — (1) A ROCK MASS STRENGTH BY
ROCK KIND (each rock's intact strength and fracture state to its rock mass's, by a published law calibrated on Earth's slopes, so
strong rock stands steeper than weak) and (2) GLACIAL EROSION AT THE FINE LEVELS (cirques and troughs where the climate's ice puts
glaciers, now or in the past) — researched, benched with pairs on the eight stands, built only where they bring cliffs and keep
believability.

## B208 — THE ROCK LAW AFTER ITS TEETH; THE GLACIERS' MISSING LAWS RESEARCHED (2026-11-07)

B207's bench (status file, 2026-11-07): (1) the rock families (Culmann on Earth's landscape envelopes by rock family, every slope
bounded from its foot) make the mountains rockier — cells past 55° from ≤ 0.5 % to 4–8 %, past 65° 0.5–1.2 %, none past 80°, no
big walls — with thin teeth 20–50 m tall on some crests (150–390 per 25 km square); (2) the glaciers on the macro's own laws make
no U-shaped trough at 16 m even at a glacial maximum (today's ice on 0.09 % of the land; most high ice cold-based by the conduction
rule; on hard rock the glacial slope barely gentler than the river's). **The owner: "Cure the teeth, then adopt"** (the rock law
into the 16 m solve after a bench cure and pairs) **and "Research those laws, bench"** (the temperate-ice bed law, the glacial
epoch's history, troughs at the 128 m level first; pairs before any build).

## B209 — THE ROCK LAW BY HYLANDS' LANDSLIDE PROCESS (2026-11-07)

The crest teeth were MEASURED a symptom: Culmann as a point-wise cap in the 16 m steady solve never converges (every tile at the
180-pass bound; the teeth the oscillation frozen); a stable variant lost the crags. **The owner: "Port HyLands' method"** — the
rock's strength as a landslide process on the slope (Campforts et al. 2020, GMD, HyLands 1.0; Culmann's criterion with the rock's
cohesion; Landlab's bedrock landslider), researched, adapted deterministically to the 16 m solve, benched on the eight stands with
pairs and a convergence check before any build.

## B210 — THE ROCK FAMILIES' CALIBRATION; THE GLACIAL EPOCH AS A NAMED EARTH HISTORY (2026-11-07)

**The owner: "Rock families"** — the rock law (HyLands' deterministic form, `hylands_port_sources.md`) reads the families' Earth
landscape envelopes (shale 60 kPa/20°, sedimentary 150/21°, crystalline 270/23°), not HyLands' own 15 kPa/38°. **"Yes, named Earth
history"** — the glacial bench reads five climate states over the 2.6 Myr epoch (0 / 1.18 / 2.35 / 3.53 / 4.70 K colder, shares
0.158 / 0.393 / 0.287 / 0.132 / 0.031: Lisiecki & Raymo 2005 binned, Porter 2001's 4.7 K), marked as Earth's; the 8 km solve reads
the same states at the next world change.

## B211 — THE ROCK LAW INTO THE 16 m SOLVE; THE GLACIAL EPOCH IN A BENCH COPY OF THE 8 km SOLVE (2026-11-07)

The rock law in HyLands' deterministic form (the rock families' envelope between any two points, the failure cycle's mean slope
over a link) benched on the eight stands: crags in the gullies, rock knobs on crests, cells past 55° from ≤ 0.5 % to 4–8 %, past
65° 0.5–1.1 %, single points over all neighbours by 20 m 110–290 a 25 km square (lawful: a crystalline face 40 m over 16 m), no big
walls; today's 16 m solve itself never settles in mountains (every tile at its 180-pass bound). The glacial epoch at 128 m failed
by its setup (the 8 km world carved without it; the fit lifted ridges by kilometres). **The owner: "Adopt in 16m, and then show
screens for the judge. Also explain what implement in 8m and 16m solve means and what is the difference? After that we discuss if
we pivot towards lawful placement of the assets or continue"** and **"8 km epoch on the bench"** — the five-state glacial epoch in a
bench copy of the 8 km solve (no world change), measured with its cost, then the 128 m troughs on it, pairs before any world move.


## B212 — THE ROCK LAW FINALIZED; THE WORLD MOVES; THE TEXTURED LOOK ON THE EIGHT STANDS (2026-11-07)

Shown the crags sheets and the two roads (the glacial epoch by law, weeks; or editable rock assets placed where the solve puts
the steep faces), **the owner: "lets finalize the law, then you render all with the textures and I judge the final look"** — the
rock law (B209–B211) closed in the 16 m solve, the world moved (B203's 8 km re-solve, generator 29 and artifact key 30), the
eight mountain stands drawn in the window's own textured drawing for the owner's judgement; the pivot or the glacial road decided
on that look. FINALIZED (MEASURED at stand 8791739): read every eight passes the envelope never settled — each sweep cut the
slopes the passes between had rebuilt over it (60–600 m at the 128 m cells' means, whatever the sweep's own rounds) — so the
envelope is read ONCE on the settled ground, in rounds with the rock families weakest first until a round lowers nothing (one
round is exact: a point a stronger family lowers never tightens a weaker one's bound); the passes then settle as today's ground
does, and a 16 m tile costs 18 s against today's 9 s (the every-eight form ~120 s).

## B213 — ONE TRY: THE OWNER'S MOUNTAIN ASSETS PLACED BY LAW, SIDE BY SIDE WITH TODAY'S LOOK (2026-11-08)

Shown B212's window frames (the bench's ground found not to be the game's; the eyes moved by the client's own reading), **the
owner: "I already like what I see. But can we do just one try and let's compare what we have at the moment with the lawful
placement of the mountain assets"**, with the owner's own purchased packs (NatureManufacture's *Winter Mountains and Stamps* and
*Mountain Trees*, kept outside git). Told the packs hold six sculpted background-mountain meshes (~4 000 triangles each), twenty
terrain stamps (sculpted eroded heightmaps, 4 096² floats) and eight firs, **the owner chose "Stamps into the ground" and
"Mountain meshes"** (not the firs). THE TRY: client-only, each behind its own switch (`VD_STAMPS`, `VD_MOUNTAIN_MESHES`), off by
default, on the stored generator-29 world (no re-solve, no world change, nothing crosses); the 8 km world says where, how big and
how high, a seed hash picks the stamp and its turn; frames at the same stands and eyes as B212's, today's beside each.

## B214 — THE MOUNTAIN ASSET BECOMES PART OF THE ONE GROUND, SHAPED BY OUR LAWS (2026-11-08)

Shown B213's sheets (today | meshes | stamps), **the owner: "If only the mountain assets are placed using our law, it looks good,
but obviously it should not float. Also of course it should not repeat too much … Can we somehow make sure that there are no gaps
with our own terrains (no matter where it placed)? … it should be editable like our own terrains … follow all laws … vegetation
and different assets on top … also should follow all laws"**; told the one way that gives all of it — the asset is no object over
the ground but a SHAPE SOURCE of the one ground: its height form (zero at its edges, so no gap anywhere) placed by law (the 8 km
world says where, how big, how high; a hash picks, turns, mirrors, stretches) and fed into the 128 m and 16 m solves as their
starting or uplift form, so the laws erode it (drainage, lakes, the rock law, soil) and every later system (edits, collision,
substances, snow, vegetation) reads it as ground; repetition measured; the costs named (both hosts' bytes, the licence, a world
move, a departure from B23's "fully generated" for the owner, the meshes' painted look not carried) — **the owner: "Yes, please
proceed"**: A BENCH TRY at one or two mountain stands (one mesh's height form into the 128 m and 16 m solves, side views beside
today's), then the window look if it reads well.

## B215 — THE MOUNTAINS LOOK AMAZING; THE ORDER OF WORK AFTER THEM (2026-11-08)

In the window at stand 5121968 (the owner's mountain forms as the start of the 128 m ground's transient erosion, a million
years, every default and the textured ground), **the owner: "Mountains looks amazing!"**; seen beside it: the far ring's strict
line over unsolved ground (B125's open item, wider under the try's own key) and almost no clouds (the climate's low cover, C1 and
B173, registered). Told what is left, **the owner: "Agree with the order, do 1-4 … Remember that we need visual comparisons for
each of the steps"** — THE ORDER: (1) THE EROSION'S TIME BY THE LANDSCAPE'S OWN TIME at each place (in place of the fixed
million years); (2) THE FAR VIEW NEVER SHOWS UNSOLVED GROUND (B125); (3) MORE FORMS PER FAMILY, repetition measured; (4) THE
TRANSIENT'S SPEED — each with its visual comparison; then, in place of the world move, **"we will need to continue to add more
and more textures and proper blending of them like in all AAA games (also with visuals), then we will work on adding detailed
assets, like trees, grass, vegetation, etc."**; then the world move with the assets, the bench's ground made the game's, the
water's own volume, the surface point laws, and the clouds' cover and weather, the waves' height, the 4 m level and the far
view's polish. The game's parallel track is not opened now. The cluster brought down.

## B216 — THE MOUNTAINS' EROSION TIME IS THE TIME SINCE THEIR LAST UPLIFT PULSE (2026-11-08)

B215 step 1 MEASURED: the landscape's own time (`solve::erosion_starts`) puts the home planet's belts 1.4–2.6 Gyr past their
raise (the belts' median 1 393 Myr, the youngest 10 Myr); at that age the erosion reaches its steady state, today's ground, and
the owner's mountain forms vanish almost everywhere (shown at 5121968: 1, 3, 10 Myr). **The owner chose "Last uplift pulse"**: A
NEW LAW — each massif's time since its last tectonic pulse, an unrecoverable history drawn per massif (T9's allowance), the
pulses frequent where a belt still converges and none where it is dead (there the landscape's own time stands), the pulse rate
a NAMED calibration from published orogens; researched and benched with visuals before the game.

CORRECTED the same day: the 1.4–2.6 Gyr was the PLATE's raise — `erosion_starts` takes the earlier of the plate's raise and the
belt's window (right for the 8 km solve's erosion, wrong as the mountains' age); the belts' own windows at the mountain stands are
10–89 Myr and still converging today. The ruling stands on the law as chosen: the research (Garzione et al. 2017's two pulses
~14 Myr apart at one place, Wang et al. 2012's ~15 Myr; a pulse lifts a region 200–400 km across) gives the NAMED calibration
of 15 Myr at a margin's opening influx, the rate falling with the influx (the bench's stated form: no published law ties the
rate to the shortening), one draw per region of 262 km; a belt with no pulse since its window opened dates from the opening.

## B217 — THE SOLVE'S SPEED LATER; THE AGREED ORDER CONTINUES (2026-11-08)

B215's steps measured and shown (the step sheets): step 1 the last-pulse law (bench), step 3 fourteen forms on irregular
massif centres (repetition halved; the grid's squares gone), step 4 the transient's own cost halved (the same ground), step 2
THE ADVANCE CALCULATION built (`fine_source`: every land and shallow 128 m tile, 47 682 on the home planet, nearest the first
view first, kept as far copies, `FineForm::Far`). MEASURED its price higher than estimated: a raw 128 m tile ~20 core-seconds
(not ~12), ~45–54 s each on the idle half-share while two far planets re-solved for the new build — the whole planet ~26 h on
every core, ~53 h on the idle share, once per world version. **The owner: "Ok. We would deal with the solving performance
later. Proceed with the agreed order."** — THE SOLVE'S SPEED IS ITS OWN LATER STEP (registered, D-TERRAIN-15); the advance runs
as built; NEXT B215's order: MORE TEXTURES AND AAA BLENDING (with visuals), then the detailed assets.

## B218 — TWO KINDS A CLASS, CHOSEN BY THE TEXTURES' OWN HEIGHTS (2026-11-08)

B217's textures, step two: each place shows its class's TWO kinds (rock and cover; the four texels around a fragment summed by
kind), each at its own law colour shifted so the class keeps its law-colour mean. Two ways were shown at 168007 (2 m, 120 m):
(a) the kind by the textures' own heights (their quantiles' difference: the kinds interleave at the scans' scale) and (b) the kind
in zones by the second-scale scan (25–90 m). I recommended against (a) (the rock faces mottled). **The owner: "The one in the
middle looks more believable"** — (a) IS THE DEFAULT; (b) stays behind the bench's switch 262144; the outcrop rule (C14, the bed
by height) stays the design's own later step with its ask.

## B219 — THE SECOND SCANS ACCEPTED (2026-11-08)

B217's textures, step three: twelve second CC0 scans (Poly Haven; one more for basalt, granite, sandstone, limestone, the weathered
face, the four soils, the gravel, the alluvium and the sand), each kind's second layer shown in zones by its class's second-scale
scan — `voxeldust-assets/built23` (31 layers, 1.94 GB). Shown at 168007 from 2, 120 and 600 m beside built22. **The owner: "Looks
good, what next textures?"** — BUILT23 AND THE SECOND SCANS ARE THE DEFAULT LIBRARY; the textures' frame price still owed a quiet
machine.

## B220 — THE COVER AND THE WETNESS FORWARD INTO THE TEXTURES (2026-11-08)

The owner: *"What about grass, meadows, water if needed, and all different kinds of textures"*. Grass, meadows, moss and forest
floor are placed only by the cover law (the surface design's S7: the share by Liebig's minimum of the water term against BIOME1's
limits, the tree line by the growing season, the soil-mantled share; the life form by BIOME1, Earth's plants the stated model,
B176 Q2); the ground beside water (wet sand, mud, wet rock) by the wetness law (S4) with the wet look (Lagarde 2013). **The owner:
"Go"** — S7 AND S4 COME FORWARD INTO B217's TEXTURE STEP (amends B215's order, which put the surface point laws after the assets
and the world move); THE ORDER: (1) the cover law with meadow, dry-grass, forest-floor and moss scans, (2) the wetness with wet
sand, mud and wet rock, (3) the rock beds by height, (4) the snow by its holding law; the bench and maps on three bodies first,
then pictures (B190); the surface plane's crossing as ruled (B178 Q4/Q5).

## B221 — THE WET GROUND BY THE STEADY-STATE LAW (2026-11-09)

B220 step two, benched (D-TERRAIN-17; sources `docs/investigation/2026-11-09/wetness_sources.md`). Each node's water by season
is Manabe's bucket (1969) on the chain's own seasons (each season's rain and potential evaporation per climate cell), its
capacity the node's soil depth × 0.15 (Palmer), its critical fill 0.75 (Alpatev) — named Earth calibrations. THE DESIGN'S RANK
RULE (S5: the topographic index's rank, the share by TOPMODEL's or the Arno curve) REFUTED on the bench: with no published
drainage law the surplus can only leave over saturated ground, and the walker's semi-arid stand read its whole ground saturated,
steep rock included, through four seasons of its monsoon. THE STEADY-STATE LAW (O'Loughlin 1986; Montgomery & Dietrich 1994): a
16 m cell's soil is saturated in a season where its upslope recharge (the plain bucket's overflow over the cell's area per unit
contour) passes what its soil carries down its slope, `a·q ≥ K_s·z·sin θ`, loam's conductivity 0.60 m/day (Clapp & Hornberger
1978) a named Earth calibration (no held fact names a texture); hollows and valley heads wet, spurs dry, the walker's ground 24–44 %
at its wet season's peak and none in its dry seasons; the moon and the desert world hold no water cycle. **The owner: "Go"** —
BUILD IT: the climate record's next version with each season's shares of its cell's rain and PET (0.52 MB; B178 Q3's season record,
"the wetness by season"); the client's wetness per 16 m cell from the tiles it holds against each node's season threshold, the
node's soil and recharge blended between node centres (no node edge); the wet look (Lagarde 2013) and the mud on the saturated
soil; pictures in a wet season; then the shores' and banks' wet bands.

## B222 — THE ROCK'S STRUCTURE BY LAW BEFORE THE WORLD MOVES (2026-11-10)

B220 step three (the rock beds by height, D-TERRAIN-18) drew every province's beds level at one spacing: right for a flat-lying
stack (the shelf, the deep sediment), wrong for a collision belt (its beds tilted and folded) and for the crystalline basement
(unlayered); the 16 m solve's erodibility reads the same level beds, so the belts' shapes are carved as if flat-lying. The owner
was offered (1) the beds on the flat-lying provinces only, (2) everywhere as built, (3) the structure first, (4) parked. **The
owner: "Let's do the recalculation if needed when the proper laws will be done, ideally tested on the bench with visuals, but make
sure that we have enough disk space"** — THE STRUCTURE BY ITS PUBLISHED LAWS FIRST (the ground design's K3 laws 5 and 7: the beds
tilted by the uplift since they were laid, the belts folded at the competent stack's buckling wavelength, the basement unlayered
under the cover's base, the outcrop rule; each law sourced, its calibrations named); BENCHED WITH PICTURES on the three bodies
before anything moves the world; THE RECALCULATION (a generator change, every first solve again) ONLY WHEN THE LAWS ARE DONE, with
the items already queued for the next generator change; THE DISK MEASURED AND ROOM MADE before it (the home planet's store 32 GB,
13 GB free on 2026-11-10). Step three's code stays uncommitted, behind its switch, until then.

## B223 — THE ACCOMMODATION LAWS ON THE BENCH, ONE AT A TIME (2026-11-10)

B222's first bench (the solve copy tracking each node's cover base, `substance_bench cover-solve`/`cover-map`, the close-ups
by `surface_bench --base`; page "Rock Structure Bench"): the laws work as written, but on today's world the basement shows on
87.5 % of the home planet's land with no starting cover and 64.8 % with 1 km (Earth's GLiM reading: ~20 % crystalline, 64 %
sediments); the belt stand 90 % granite, its folds (3.9–5.7 km apart, limbs 32–50°) only where cover survives; the plain and the
deep-sediment stand all basement; the moon fine (crater debris ~1 km). THE CAUSE: the solve only REMOVES rock — the
accommodation laws are missing (the cover doc §2.7): the thermal sag after the raise (McKenzie 1978 / Sleep 1971), the rifts' and
margins' subsidence, the foredeep under the belt's load (flexure), the to-sea rock laid on the shelves. **The owner: "Proceed"**
— the three recommendations: (Q1) THE FOUR ACCOMMODATION LAWS BENCHED ONE AT A TIME in the solve copy, each with its maps and
close-ups (the thermal sag first), Earth's ~20 % a reading, never a target; the world moves only when they are done (B222);
(Q2) THE STARTING COVER (`C_pre`, no law: zero or a named platform ~1 km) decided AFTER them, on their numbers; (Q3) THE FOLDS'
STRESS the Zagros' measured 40 MPa as a NAMED CALIBRATION in place of the wedge's own stress (which spaces folds ~1.7× Zagros'),
judged again when layers survive to fold. One planet solve at a time on this Mac (23 GB at its peak).

## B224 — THE SEA AND THE LAND FILL TOGETHER: LAW 4 WITH THE RIVERS' DEPOSIT (2026-11-10)

Laws 1–3 benched alone (the page "Rock Structure Bench"): law 1 drowned the continents (land 22.2 → 11.7 % of the globe); law 2's
margins sank under today's sea; law 3's first run bent the ocean plate beyond the trench (a bench defect, cured: a load bends only
the plate it stands on, the broken plate's gain) and is solved again. THE FINDING FOR ALL THREE: the land that sank stays bare
base rock (72.8–98.2 % of it), because the solve's rivers only cut — they lay rock only in closed hollows, so every grain crosses
a sinking plain to the sea. **The owner: "I agree with your recommendations, please proceed"** — every recommendation on the page:
- (Q2, as B223) THE STARTING COVER decided after the laws, on their numbers.
- (Q4 a) THE SEA FLOOR'S SPREADING COEFFICIENT by its own calibration, Kenyon & Turcotte 1985's delta-front fits; until read at
  first hand the ~10⁴ m²/yr quoted from them by Flemings & Jordan 1990, MARKED second-hand.
- (Q5) LAW 4 FIRST WITHOUT WAVES (the delta fronts alone); the waves asked again with pictures.
- (Q6) THE REBOUND UNDER WATER CURED WITH LAW 4: rock laid under water loads the plate by its own weight less the water's, a
  NAMED sediment density 2 400 kg/m³ (the middle of 2 300–2 500).
- (Q7) THE SEA'S RISE MEASURED FIRST (the runs print the rock reaching the sea), then accepted or a trench sink researched.
- (Q8 a) THE FREEBOARD LAW BALANCES THE CONTINENTS AFTER THEIR SAG (Earth's freeboard is measured on cooled continents), benched
  with law 4.
- (Q9 a) THE RIVERS' DEPOSIT BENCHED TOGETHER WITH LAW 4 (`docs/investigation/2026-11-10/river_deposit_sources.md`): Davy &
  Lague 2009's erosion–deposition in Hergarten 2020's rescaled form (a steadily uplifted range unchanged; rock laid where the
  uplift is uneven), Yuan et al. 2019's coupling on the river tree, the settling rate V a NAMED calibration from Guerit et al.
  2019's 68 catchment–fan pairs recomputed at the joint law's exponent; laid rock as hard as the region's own rock (a stated bench
  simplification, no law exists); single-flow deposition first, the stripe (B11) measured before any sideways spreading; the
  convergence gate's twins (B47) from the first bench.
All in the solve copy, one planet solve at a time; the world moves only when the laws are done (B222).

## B225 — COMMIT, THE SEA FLOOR'S SINK RESEARCHED, THE RENDERS (2026-11-11)

The first fill (the deposit, the shelf, laws 2–3) left base rock bare on 50.6 % of the home planet's land (87.6 % before) but
the sea rose 732 m over the history (782 m with every law): nothing takes the sea floor's rock away. With every law and the
freeboard after the sag the land holds (26.4 %), the sag's deepest parts close into inland basins the rivers fill, the platforms
between stay bare. **The owner: "Please commit all work. Please research the sea floor. I'll also prefer to have some final
renders that we have with the new terrain from different height, all textures we currently support, clouds, etc"** —
(1) ONE LOCAL COMMIT of all the work (B220 step 3, B222, B223, B224), no push; (2) Q10 (a): THE SEA FLOOR'S SINK RESEARCHED (the
ocean floor's laid rock carried down at the trenches as the plates renew it; read-only, sources first, then the bench);
(3) RENDERS in the game's own drawing from several heights, every texture the ground supports, the clouds — the world the game
holds (the bench's laws move the world only when they are done, B222).

## B226 — FIX EVERY DEFECT THE RENDERS SHOWED BEFORE CONTINUING (2026-11-11)

The renders from orbit to 2 m (page "Rock Structure Bench", section "The game today") showed: one colour a region from orbit
to ~10 km (each 8 km node's mean, one province's rock under a whole plate, the province's straight edge seen from orbit); the
grass–rock split in blotches like camouflage; the rock beds by height as identical horizontal stripes on steep walls (on the
crystalline basement too, which has no beds); a "forest" drawn as its floor alone; horizontal bands where the eye looks through
the cloud layer's base; two capture eyes under the drawn ground. **The owner: "That's bad, we need to fix it … All rungs should
show very realistic and believable view — in reality nothing like this will ever happen. Rock horizontal contours are also not
believable. Please fix all defects you've found before we continue"** — EVERY DEFECT FOUND IS CURED BEFORE ANY OTHER WORK, each
by law (no caps, no tuning, the binding laws kept), each judged by renders at the same stands and heights before and after:
(1) THE FAR VIEW REALISTIC AT EVERY RUNG — no region one colour, no straight province edge; (2) THE ROCK'S BEDS BELIEVABLE — no
uniform horizontal stripes, none on unlayered basement; (3) THE GRASS–ROCK SPLIT by the ground's own laws, never texture
blotches; (4) THE FOREST seen as a forest from above; (5) the cloud layer's bands; (6) the capture's eyes on the drawn ground.

## B227 — ONE VIEW AT EVERY RUNG; REAL TEXTURES WHERE THEY BELONG, BY LAW; NO MIMICRY (2026-11-11)

The ground-split design (`docs/investigation/2026-11-11/ground_split_design.md`: the steady-state soil depth per 16 m cell,
Heimsath's production against Roering's creep, rock where no soil stands) and its questions. **The owner:** (Q1) "Oregon Coast
Range" — the soil's four constants from one body (Roering 1999's κ and S_c, Heimsath 2001's P₀ 268 m/Myr, h₀ ≈ 0.37 m);
(Q3) "Look, all far and close rungs should show exactly the same view, but with less details, so the experience is seamless" —
EVERY RUNG THE SAME VIEW, ONLY COARSER: a coarser level's ground is the fold (the mean) of what the finer levels show, so
nothing changes when the eye moves in or out (W16 for the ground's materials); (Q7) "The forest itself - nothing. But we need to
use the ground textures, like soil, grass, flowers, whatever ground we have in the forests. Don't mimic, but we need to start
using the real textures in places where they belong using laws" — NO CANOPY IMITATION (the trees come with the assets); the
ground under every cover drawn with its REAL TEXTURES, each kind placed where it belongs BY LAW at the fine level; (the rest)
"Read my previous comment" — the two statements above are the rule: the canopy items (Q5, Q6) are refused; the plants' water
per cell (it places the wet kinds) kept. THE CLOUDS' CAUSE (read-only study): the forest's edge at the horizon is the march
dropping rays where a cloud base stands under the sea (`ray_near_far` reading the deeper sphere) — cured by the ground ending
the ray, and a condensation level never under its own ground (the law's own definition); the wet stand's bands are the rock
beds by height, not the clouds (B226 (2)).

## B228 — THE SOIL'S SPLIT: THE CHANNELS ARE THE RIVER'S, THEN THE COARSE LEVEL DECIDES (2026-11-11)

The soil law built (`crates/terrain/src/soil.rs`: Heimsath's production against Roering's nonlinear creep divergence per cell,
Oregon's constants) and benched on the stored ground (`soil_bench`): at 16 m 13–32 % of the eight stands bare, in a pattern that
follows the land (channel walls, crags past S_c, steep convex shoulders); at 128 m the same law ~0 %; the transfer from the 128 m
cell's potential and slope to the 16 m fold not monotone, 15 % of its variance. About half the 16 m bare cells are the banks of
the carved channels — the river's ground, outside the hillslope law's domain. **The owner: "Fix the domain, re-measure, then
coarse decides"** — (1) the channel cells and their banks are the RIVER's ground (alluvium, or bedrock only where the river's own
law cuts rock), never the hillslope soil law's; (2) the closure from the 128 m level to the 16 m fold MEASURED AGAIN on the
remaining rock (crags, shoulders), with the 128 m level's own fields; (3) if a far pixel's error stays within one display level,
THE 128 m LEVEL DECIDES each cell's amount and the 16 m level only places it (its mean kept): every coarser rung the fold of the
finer by construction (B227).

## B229 — CURE BOTH 16 m DEFECTS, THEN MEASURE THE CLOSURE AGAIN (2026-11-11)

B228 measured: the 128 m level cannot decide the rock's amount within one display level (the best closure 10 % of the variance;
57 % of 8 km nodes past one level). Two defects of the 16 m ground found beside it: (1) THE PROVINCE'S STRAIGHT-EDGED STEP — each
16 m point reads its rock (erodibility, the hard beds' hold, the rock family's envelope) from its own 8 km node's province
(`fine/l2.rs` `solve_l2_beds`; the 128 m solve the same for erodibility, `fine/l1.rs`), so where shelf meets basement the slopes,
the share past S_c and the rock step along the node's straight edge, in the heights themselves (168007|168008: past S_c 6.6–7.2 %
→ 17.8–18.8 %); (2) THE 16 m SOLVE DOES NOT CONVERGE — every tile at 168007 stopped at the 180-pass bound, two neighbours' solves of
the same overlap 5.5–25 m RMS apart (B97's "stops by convergence" does not hold). With the node offsets removed the closure still
fails (47 % of nodes past one level). **The owner: "Cure both 16 m defects, then re-measure"** — (1) THE OUTCROP RULE (C14, B222's
structure laws): each point's rock from the structure at its own place, the contacts following the ground, never the lattice — with
the world move that brings the accommodation laws into the game; (2) the 16 m solve's non-convergence found and cured by law; then
the closure measured again and the far view decided on its numbers.

## B230 — THE FOREST FLOOR BY ITS LAWS; THE LITTER SCANS; THE FLOWERS' LAW RESEARCHED (2026-11-11)

The ground-kinds study (`docs/investigation/2026-11-11/ground_kinds_by_law.md`): under trees the crowns' green share `f` is drawn
as a ground kind (a broad-leaved floor drawn with grass scans; the conifers' `forest_leaves_02` a mossy broad-leaved floor); the
litter is a closed law set on held fields (leaf area from `f` by Beer's law with Cai's k 0.5, input over the leaf's lifespan,
decay by Meentemeyer 1978 from the actual evapotranspiration, Olson 1963's steady mass, Gregory 1982's random-overlap cover);
moss and lichen, herbs, forbs/flowers have no closed share law on held fields yet. **The owner:** (1) "Accept" — the crowns' share
no longer a drawn kind; THE FLOOR BY ITS LAWS, the litter after a bench, moss and lichen researched beside the build; (2) "Accept"
— THE CC0 LITTER SCANS IMPORTED (Poly Haven `forest_leaves_03`, `leaves_forest_ground`, `dry_decay_leaves`; the needle litter
`forrest_ground_03`, `forrest_sand_01` already in the asset folder), the grass scans dropped from the broad-leaved floor and
`forest_leaves_02` from the conifers', the kinds with no scan anywhere (feather-moss carpet, lichen mat, tundra mat, flowering
meadow, crusts) on the buy list; (3) "Research a law now" — THE MEADOW'S FORBS AND FLOWERS: a placing law researched now.

## B231 — THE 16 m SOLVE: THE CONTACT RULE, AND THE BORDERS' CURE DESIGNED (2026-11-11)

The 16 m non-convergence read (`fine_converge` bench): a limit cycle where a softer bed lies over a harder one (each point's bed
read at its own last height has no fixed point; B202/B206) and a slow drift of B97's own form past the 180-pass bound. The
contact rule (each point's bed read at the height its own form gives it, walking up from its receiver's bed; a point whose bed's
form falls under the bed's base stands at the contact) ends the cycle; with a bound high enough for the settle law every tile
settles (53–144 s a tile, today 36–51 s at the bound) — but settled neighbours agree less where they overlap (15.3 → 19.5 m RMS):
each tile settles on its own drainage, picked by its rim. **The owner: "Contact rule + design the border cure"** — THE CONTACT
RULE adopted with a bound high enough for the settle law to end the passes (a guarantee of an end, never a law); A CURE SO
NEIGHBOURING TILES SHARE ONE DRAINAGE AT THEIR BORDERS designed before the build. The world move's nine questions: "Discuss first"
— one by one.

## B232 — THE WORLD MOVE'S NINE QUESTIONS; THE LITTER'S OWN COLOUR (2026-11-11)

The world-move design (`docs/investigation/2026-11-11/world_move_outcrop_design.md`), discussed one by one. **The owner:**
(Q1, after asking "Random you mean it will be different for different users? Then no" — told every option gives every player the
same ground, the difference being a law against a seeded pick per bed) "Full column, yes on measured size" — SL6 YES ON ITS
MEASURED SIZE: each 8 km node's STRATIGRAPHIC COLUMN (the cover's base, each preserved package's top, age, setting and sand share,
the fold bit) goes from the planet's shard to clients inside `ArtifactTile`, coded, no new arm, once slice S0 has measured it;
(Q2) "Zero" — no inherited cover; (Q3) BEDS BY THE PUBLISHED THICKNESS LAWS inside each package (the mean thicknesses named Earth
calibrations), their own look in S4; (Q4) the fold's strike DERIVED and its error measured in S0, the boundary distance shipped
only if the derivation draws stepped axes; (Q5) the macro erodibility from the exposed rock BENCHED IN S1, adopted only if the gate
passes; (Q6) CARBONATE PRODUCTION RESEARCHED beside S0, joining the move only if benched in time; (Q7) GRANITE for the continental
basement for now; (Q8) only laws benched and passing by S1 join, named in GENERATOR 30's entry; (Q9) THE CONVERGENCE GATE before the
move. THE LITTER (B230's import): "Measured litter colour, own kind" — LITTER ITS OWN GROUND KIND (broad-leaf and needle), its law
colour from measured litter/dry-leaf spectra folded as the other law colours; "Import it too" — the third broad-leaf litter scan
(`leaves_forest_ground`) imported as a layer as well.

## B233 — NO SEAMS, NO STRAIGHT LINES BETWEEN KINDS OF TERRAIN, AT EVERY RUNG (2026-11-11)

**The owner: "Remember, that we need very believable visuals, that means no seams, no strait lines between different kinds of the
terrain. On all rungs."** — BINDING ON EVERY CHANGE (it restates W16/B81/B227 for the ground's kinds): every boundary between
kinds of terrain (rock and soil, one rock and another, cover and cover, wet and dry, sand and grass, a province or a bed contact)
follows the ground's own fields, never a lattice, a tile, a node or a chunk edge; no seam where tiles, nodes or rungs meet; at
every rung from orbit to the walker's eye. Each change is judged by renders at several heights inspected for straight edges and
seams before it is offered; a straight line found is a defect, cured before the step closes.

## B234 — FLOWERS OUT UNTIL A LAW; THE BLOOM SEASON MAPPED; A FIRST-HAND READING (2026-11-11)

The meadow flowers' study (`docs/investigation/2026-11-11/meadow_flowers_sources.md`): a drawn petal share is the forb share of
the cover (no law on held fields) × the share in bloom that season (thermal time over a base temperature with B221's water
season — partly lawful, its bloom curve needing a named species pool's spread) × the petal cover of a blooming forb (measured site
by site, no general relation); no top-down flowering-meadow scan in any source. **The owner: "Accept"** — NO FLOWERS DRAWN NOW (no
mimicry); THE BLOOM SEASON BENCHED AS MAPS (it gives the grass's green and dormant seasons too); A FIRST-HAND READING STUDY of
whether the three factors close on the held fields; flowers later as PLANT MODELS with the vegetation step; no meadow scan bought.

## B235 — CARBONATE: THE FACTORY MAP FIRST (2026-11-11)

The carbonate study (`docs/investigation/2026-11-11/carbonate_production_sources.md`): only the tropical factory has a published
production law (Bosscher & Schlager 1992, light-limited, its constants second-hand), which at a pass's length becomes a keep-up
law (a shelf shallower than its keep-up depth fills to the sea's level); its window by Laugié et al. 2019's thresholds (yearly
minimum SST ≥ 18 °C); the home planet's coasts likely too cool (cool-water only, no production–depth law until law 4's waves);
no published law for the rivers' mud suppressing it; every factory biological (the life word). **The owner: "Accept"** — A FACTORY
MAP from the stored climate first (where the seas allow each factory); the reef keep-up law benched at both ends of its published
light constant only if warm seas exist (two home solves, one at a time); the cool-water factory waits for law 4's wave term;
carbonate joins GENERATOR 30 only if benched and through the gate by S1.

## B236 — GET EVERY LAW A BELIEVABLE, NEAR-REALISTIC VIEW NEEDS (2026-11-11)

Asked why the world must move again and whether every law is in hand, the owner was told: the world records one province a node, so
the rock steps on the lattice, the beds are uniform stripes and regions are one colour; the cure is each place's rock history
(the stratigraphic column), which only the 8 km solve can compute — a generator change, every world solved again; and the laws
are NOT all in hand (a sea level that changes over the ages — Earth's platforms covered in its high stands, the home planet's 69 %
bare basement; cool-water carbonate and law 4's waves; moss, lichen, herbs, flowers; the basement's variety; the far view's
rock amount). **The owner: "Please proceed with getting all you need to make a believable and close to realistic view"** —
EVERY GAP RESEARCHED NOW, beside S0, so the laws benched in time join the one world move (B232 Q8): the SEA LEVEL OVER THE AGES
(eustasy by law), the STORM WAVES law 4 and the cool-water carbonate need, MOSS AND LICHEN's share laws, THE BASEMENT'S VARIETY
(gneiss, plutons, foliation; its scans on the buy list); each by published laws with named calibrations, judged by renders, under
B233 (no seams, no straight lines between kinds, at every rung).

## B237 — THE STORM WAVES FOR LAW 4; THE WIND'S RESEARCH RESUMED (2026-11-11)

The storm-waves study (`docs/investigation/2026-11-11/storm_waves_sources.md`): the wave growth (CEM/JONSWAP fetch and duration,
the Pierson–Moskowitz limit) closes on held fields (the season wind per cell, a fetch walked over the solve's own ocean, g); law 4's
wave diffusivity is the time mean `Ri_c²<u_b³>/(c_d·s·g)` over the whole wave climate (no `f_w`, no design storm), set by the wind
distribution's tail, its spread from the 16 seasons' winds and the storm belts (Monahan 2005); the shelf break and the cool-water
carbonate's top come out of law 4; FOUND: `solve::coast_band` scales the storm height by the air's density, which changes the
growth, not the developed height (Lorenz & Hayes 2012). The home planet's stored winds are calm (median 2.3 m/s against ExoPlaSim's
~6.0): its waves reach ~45 m at most. **The owner: "Accept all eight"** — the wave term built on the bench as recommended (the
storm laws moved into the generator, shared by the solve and the weather; `coast_band` retired; swell, tides, tropical cyclones
registered); **"Resume the wind research"** — B111–B113's parked research (the trades' mixing, the storm belts' closure) RESUMED
beside the other work, read-only study and bench, so the waves, the shelves and the drawn sea can be believable.

## B238 — THE PLATES' BOUNDARIES BY LAW (2026-11-11)

The plate-boundary study (`docs/investigation/2026-11-11/plate_boundary_shape_sources.md`): every boundary is a site pair's
bisector (a great-circle arc) with one kind and one rate along its length; `boundary_of` measures to the second-nearest site's
bisector, not always the cell's nearest edge (the rectangular notch from each triple junction, seen from orbit); laws found: rigid
rotations about Euler poles (Morgan 1968), the ridge–transform orthogonality (Lachenbruch & Thompson 1972), Sandwell 1986's
transform spacing W/v ≈ 6.28 Myr, no transforms on ultraslow ridges (Dick et al. 2003), oblique rifting as the rule (Brune 2018);
no closed law for trench arcs; coasts fractal below ~50 km as the relief's contours (Kondev & Henley: D 1.23 on the game's own
spectrum). **The owner: "Accept"** — G1 each drift read as a rotation (ω = s × v) so a boundary changes kind along its length; G2 the
distance to the nearest real Voronoi edge (the notch cured in any case); G3 the kind read continuously (`TRANSFORM_SHARE`'s yes/no
retires); G4 the ridge–transform staircase at Sandwell's spacing (the rate read at source first), inherited by rifted coasts as
promontories and embayments; G5 the arcs a MARKED interim from Earth's measured radii after reading the full texts; NO NOISE WARP;
second-order rift segments not now; it joins GENERATOR 30 only if benched by S1.

## B239 — THE 16 m BORDERS BY BASINS; TIER 1 MOSS; THE BASEMENT BY FORMER DEPTH; THE SEA LEVEL'S LAWFUL PARTS (2026-11-11)

The border-cure bench (`docs/investigation/2026-11-11/fine_border_cure.md`): the straight-edged steps at 16 m tile borders are the
PROVINCE's (cured by the world move's per-point rock, S3); the drainage's seam lies along the stitch's cut (2.25–3.71 m RMS, a
wandering line), unmoved by four candidate cures — the basin decomposition (e) recommended. **The owner, four "Accept":** (1) THE
BASIN DECOMPOSITION benched after the world move's per-point rock (the 16 m tiles solved again once), a basin cut at the 3×3 block's
edge (B85 kept), the contact rule's slower settling accepted, a faster numerical path benched beside; (2) TIER 1 MOSS benched now
(feather moss under conifers where the litter leaves room and the floor's light passes the moss's compensation; Jean et al. 2019),
a wet-day law researched for lichens and the tundra's split, the moss/lichen scans on the buy list; (3) THE BASEMENT'S GRADE BY ITS
FORMER DEPTH `B − h` (S0's column base) with a named geotherm, the drawing first (each keeping its family's strength, the world not
moved for it), the colours measured when the spectral library allows, the scans bought after a foliation shader trial;
(4) THE SEA LEVEL: R1 the land's and the bare platforms' height over the running sea printed on S0's run; R2 the solve's own ice
taken out of the sea (glacio-eustasy, one home solve); R3 no ridge-volume history (no law from a body's facts); R4 law 1's
stretching of crust without widening the continents investigated (a possible +0.5 km sea).

## B240 — THE WIND'S STEP W-A (2026-11-11)

The resumed wind research (`docs/investigation/2026-11-11/wind_research_resumed.md`): the chain's wind law is right; the cells'
mass flux feeding it is 15–35× too weak at the home planet's solstices (the cross-equatorial energy F, the gross moist stability,
Siler's Gaussian share — Earth fits that break at 55°). **The owner: "Accept"** — W-A on the one-layer chain, no world change: the
eddies' transport by Lapeyre & Held (one named Earth calibration), the cells taking the rest `w = 1 − F_e/F` (Siler's Gaussian
retires), the storm belts shaped by the eddies' own transport, winds compared at 10 m, the readings (ExoPlaSim's home run,
NCEP/GPCP, the aquaplanet) rebuilt first; W-B (the magnitude: the two-layer winds inside the step) only after a performance bound;
THE WORLD MOVE DOES NOT WAIT FOR THE WIND — W-A joins it only if it passes in time.

## B241 — THE ECOTONES BY EACH CELL'S OWN CLIMATE AND WATER (2026-11-11)

The ecotone study (`docs/investigation/2026-11-11/ecotone_sources.md`): the floor's step is BIOME1's discrete gate; the mountains'
speckle is each 8 km node's class read at one height (one kelvin of the rows' byte ≈ 154 m); the rows' temperature is a closed
formula of latitude and height both hosts can evaluate at each 16 m cell; real models keep the limits hard (LPJ-GUESS: the 30-year
mean; their gradual edges are cover dynamics, a state no seed function holds); a width needs the climate's year-to-year spread
(not held). **The owner: "Accept"** — (1) THE CLIMATE AT EACH 16 m CELL'S OWN HEIGHT, BIOME1 and TREELIM per cell (the class change
follows the slope's contour; no new data); (2) EACH CELL'S SOIL WATER from its own bucket at its soil depth (BIOME1's own α; a
per-node table; the vegetation map moves planet-wide); (3) TWO EDGES BENCHED SIDE BY SIDE — as sharp as the law gives against a
width from the years' spread as named Earth calibrations (both read at source first); (4) the slope's aspect after (a sunlight
term in the evaporation law); Earth's forest–grass fits as checks only; the krummholz band registered.

## B242 — THE WIND'S ROBUST CLOSURE ON THE BENCH (2026-11-11)

W-A (Lapeyre & Held's eq. 15 on Stone's ξ) failed its gate: the chain's middle latitudes stand at ξ ≈ 1, where the thresholded
diffusivity jumps from nought to β⁻²-large (home's trade halves backwards, Earth 10.9 m/s against NCEP's 4.06, the home pole row
448 m/s, straight zonal calm lines). **The owner: "Bench the robust form"** — Lapeyre & Held's eq. 11 (`D ∝ β^{-4/5}·ε^{3/5}`)
with the eddies' energy production ε BY LAW (the heat engine's entropy budget, Barry, Craig & Thuburn 2002, or the form that
closes on the one-layer chain), one named Earth calibration, behind the bench switch, the game's climate byte-identical; the same
gate on home, Earth and the aquaplanet (wind study §4.1), the maps checked for straight lines (B233). If ε does not close lawfully
on the one-layer chain, the bench reports it rather than inventing a form.

## B243 — THE WIND: THE BELTS BY THE EDDIES' MOMENTUM FLUX, THE CELLS' INPUTS BY LAW (2026-11-11)

B242's robust form benched (`wind_research_resumed.md` §8): smooth (no runaway, no straight calm row in Earth's year map) but it
FAILS — the westerly stress placed by the eddies' heat flux lands in the winter trades and cancels them (the halves backwards on all
three bodies), Earth's median +22 %, the home planet's ψ ~10× under ExoPlaSim's, the home settle 14 calls. **The owner: "Two more
laws on bench"** — (1) eq. 11's diffusivity KEPT; the belts' surface stress by the eddies' MOMENTUM-flux convergence (Green 1970,
White 1977, Stone & Yao 1987; §4.1 item 3), gated first on Earth's and the aquaplanet's halves; (2) the cells' two Earth-fitted
inputs (§4.1 item 5: the 1.06 and the lower tenth) by their lawful forms, alone and together, for the home planet's weak cell;
bench only, the game's climate byte-identical, pictures with the numbers; the world move does not wait.

## B244 — THE WIND: W-B'S PERFORMANCE DESIGN (2026-11-11)

B243's two laws benched (`wind_research_resumed.md` §9): NEITHER CLOSES on the one-layer chain — the belts by the eddies' momentum
flux push mostly EASTERLY (the chain subcritical equatorward of ~50°: the aquaplanet loses every westerly, Earth's median 18.9 m/s
and 30 calls unconverged, home unchanged); the QE upper branch leaves ψ undefined on 34 of home's 90 rows (not built); the lower
branch as deep as the mixed layer moves the winds by hundredths and never ψ (home 0.23 × 10¹¹ kg/s against ExoPlaSim's 3.7–6.0).
Every lawful one-layer reading has stopped (W-A, §8, (1), (2a)): the belts' shape and the cells' strength are both set by the
VERTICAL structure. **The owner: "W-B speed design (Recommended)"** — W-B's PERFORMANCE DESIGN NOW, DOCUMENTS ONLY, NO CODE, beside
S0 (wind study Q6): the two-layer climate with the winds solved inside its step (§4.2; B167–B173's bench), its bound a two-layer
call within 4× today's; if no design meets it W-B stays parked and today's chain stands; THE WORLD MOVE DOES NOT WAIT (B240).

## B245 — W-B'S STEP 1, THE GO/NO-GO (2026-11-11)

W-B's performance design (`docs/investigation/2026-11-11/wind_wb_performance_design.md`): MEASURED on the parked bench — a
two-layer year ~4 s against ~0.3 s; the hour was the LOOP (the winds a call behind the evaporation, the year never periodic, calls
of 6–400 years to the 30-call bound; held winds settle in 5 calls); the route — the wind–evaporation–heating loop solved INSIDE the
step on the 90 rows (Newton on the row winds, the full 2-D step corrected once or twice, Brandt's two-grid), then numerics only
(parallel solvers with sums in row order, a coarse correction, two WTG solves for three, warm starts, Anderson on the year); the
estimate 34–75 s a cold aquaplanet chain against the 70 s bound; THE RISK a physical evaporation–wind mode (Neelin, Held & Cook
1987). **The owner: "Step 1 now, all recs (Recommended)"** — STEP 1 NOW on today's slow code (the aquaplanet and Earth's charter,
no home-planet solve while S0 runs): GO if the in-step solve averages ≤ 3 full 2-D solves, the year is periodic and the settle gate
passes; the design's seven recommendations ACCEPTED (the yardsticks each on a quiet machine; step 1 before any speed work; the
row-level two-grid with plain Anderson only as a first measurement; a physical mode → the damping law nature uses researched
first, NO GATE CHANGE without the owner's word; 64 → 32 steps only if both agree; parallel solvers the same bytes on any core
count; the later physics stages wait for go); bench only, the game's climate byte-identical, pictures with the numbers; NO-GO →
W-B parked, today's chain stands; the world move does not wait.

## B246 — JUDGED BY FINAL VIEWS; THE STRIPES AND THE FAR VIEW'S STRAIGHT DIVISIONS FIRST (2026-11-12)

The owner on the bench reports' maps: **"It's impossible for me to judge by graphics and maps. I need proper final views to
judge."** — every visual question comes as renders in the game's own textured drawing (several heights, the same pose and light,
today beside the change); maps and charts only as support. The ecotones carried into the client behind bench switches
(`crates/client/src/ecotone.rs`, `VD_BENCH_ECOTONE*`) and rendered: the per-cell soil and cover help the mountains, the plain
reads as a crest-by-crest ripple, nothing believable yet. **The owner: "Agree with not believable - stripes not good. Top view
has strait divisions between areas" → "Continue"** — THE ROCK BEDS' HORIZONTAL STRIPES and THE FAR VIEW'S STRAIGHT DIVISIONS
(the fine tiles' rectangles, the province's and the plates' straight edges) CURED FIRST, by law (B226 items 1–2, B233), each judged
by renders at the same stands before and after; the ecotones wait behind their switches.

## B247 — THE DRAWING'S CURE INTO THE GAME; THE GROUND'S CURE ON FAIR RENDERS; THE FAR SHARES BUILT (2026-11-12)

B246's renders (`docs/investigation/2026-11-12/stripes_and_far_divisions.md`; the owner's page, section "Rock stripes and
straight lines from orbit") showed four causes: the drawn 138 m beds at fixed radii on every province (S1), the ledges the fine
solves erode from the same beds (S2), the client's row-tile square with today's paint outside it (D2), the solved/unsolved far
pieces (D3), and the plates' great-circle edges (D4). Three answers, each the recommended one:
1. **"Into the game now"** — THE DRAWING HALF OF THE STRUCTURE INTERIM IS THE GAME'S DEFAULT: a basement province drawn as one
   massive rock (the shield granite, the rift basalt), a layered province without beds at fixed radii; the bench switch for the
   drawing retires; no new data, no frame cost; the fine solves (the ground half) unchanged.
2. **"Fair renders first"** — THE GROUND HALF (each basement point eroded as one rock, a layered province as its stack's harmonic
   mean) is NOT adopted yet: rendered again at the SAME absolute camera poses as today's (the capture holds the eye over the drawn
   ground, and the ground moved 117–123 m), and the faint evenly spaced horizontal lines on its planar faces traced to their cause
   (the rung handovers' rings or the rock envelope's straight-segment kinks) and cured by law; then the owner's look. Bench only, on
   a copy-on-write clone of the store.
3. **"Build it now"** — THE FAR SHARES (B178 Q5, SL6 already given) BUILT: the planet's shard folds every node into the far
   pyramid once per world version and ships it on an existing bulk arm; the client draws every far texel from it (no texel on
   today's paint, no row-tile square); before/after renders from orbit, 1 000, 300 and 50 km. D3 (the advance calculation's
   completion) and D4 (B238 with generator 30) stay in their places.

## B248 — TODAY'S GROUND STAYS; THE CAP-ROCK BENCH RETIRES WITH THE WORLD MOVE; THE REFERENCES AT THE NEXT PICTURE GATE (2026-11-12)

B247's results: the drawing half is the game's default (the basement drawn as one rock, no bed at a fixed radius; the rock law
`vd_terrain::substance::bare_rock` in the one generator; no pin moves); the far shares are built (the shard's fold on the coast
stream, `docs/investigation/2026-11-12/far_shares_build.md`); the ground half rendered at fixed absolute poses
(`stripes_and_far_divisions.md` §5) is PLAINER than today's ground at every mountain stand (long uniform faces at the threshold
slope, no crags, spurs or rock bands), and its faint horizontal lines are THE CAP-ROCK BENCH (`vd_recipe::terrace`, B202's
retirement never built; fixed on the ground, on the bed contacts, absent from the stored tiles, gone with
`VD_BENCH_CAP_ROCK_OFF=1`). Three answers, each the recommended one:
1. **"Keep today's ground"** — THE GROUND HALF STAYS ON THE BENCH (`VD_BENCH_STRUCTURE_GROUND`); the ledges' cure is the world
   move's stratigraphic column (a layered province eroded by its real units, the basement by its own strength).
2. **"With the world move"** — THE CAP-ROCK BENCH RETIRES WITH GENERATOR 30 (its golden tables — `golden_home.txt` 268 of 4 374
   lines, `golden_home_mesh.txt` 238 of 1 458 surface rows — re-recorded with that move; D-TERRAIN-14).
3. **"At the next picture check"** — the frozen references re-frozen on the drawing fix at the next picture gate (with the world
   move; B71), no gate run now.
The cell pass's veneer band (7–46 m deep, the four rocks by 138 m bed, the same bytes on both hosts, not drawn) stays until the
volume step (B99 step 4) replaces it (D-TERRAIN-18).

## B249 — S0's CURES ACCEPTED: THE FORMATIONS, THE SEA'S LEVEL BOUNDS THE MARINE FILL (2026-11-13)

S0's faults cured on the bench (`docs/investigation/2026-11-12/s0_column_faults.md`): the 570 km columns were two bookkeeping
defects in law 4 (a stale ledger the sink and the taking-back read; no bound at the sea's level — river mouths in blocks with few
wet neighbours raised sea nodes by up to 665 km, the peak law spreading them as one-node walls at the relief cap); the cures —
every law reads the cover that stands, and marine rock fills only the room under the sea's level, the rest moving on ring by ring
(Kenyon & Turcotte's delta top); the cover now 9.8 km at most, 0.70 formations a node, 72 MB raw / 22–30 MB coded planet-wide;
the land 29.3 % of the globe (S0 34.4 %), the highest land 4.5 km, the sea +75 m over the history. The owner: **"Accept all five
(Recommended)"**:
1. THE PACKAGE IS A FORMATION (one depositional system's conformable succession, split where the system changes, the fold bit
   differs, or an unconformity cut a whole formation away); the setting as FIELDS (sand share, evaporite share), 7 bytes a formation.
2. THE SL6 SIZE STANDS AS RULED (B232 Q1); the coder chosen in S2.
3. THE SYSTEMS INTERFINGER unit by unit (land, marine, talus), no line where they meet — benched first in S2/S4.
4. RENDER STANDS CHOSEN BY RULE THAT HOLD COVER (the thickest land cover, the most formations a node, an evaporite basin, a shelf
   coast) beside the eight mountain stands (bare by law).
5. LAW 4's CURES INTO S1 after the graded front is benched (the sea-level ring fill leaves 1.4 % of the globe as flat platforms
   within a metre of the sea: law 4's own diffusion grades the front under the sea, the rivers the delta top over it).
Found on the way: the solve copy's control (`the_control_is_the_games_own_solve`) FAILS ON THE ARTIFACT DIGEST AT THE COMMITTED
TREE TOO (`78714e5`: the climate part; ground, water, receivers, discharge, facies and report match) — not the uncommitted wind
bench code; its cause owed before the copy's readings stand for the world move.

## B250 — THE ROCK GOES WHERE ITS WATER GOES; THEN THE GRADED FRONT AGAIN; THEN LAW 4 WITH THE STORM WAVES (2026-11-13)

The graded front (B249 item 5) benched: its marine half holds (the sea's level as law 4's obstacle, ~1 000 blocks held a pass,
rock conserved); its topset half REFUSED — 23–39 % of the rock reaching the sea from pass 176 arrives at mouths with over a
hundredth of rock to water by volume (6–16 % over a tenth; Earth's mean ~2 × 10⁻⁴), whose graded slopes (0.2–0.6) stand fans
20–87 km tall. THE CAUSE is upstream in the game's walk (`MacroSolve::deposit_basins`, `pass_on`; B51/B54/B56): a full closed
body passes its rest over a saddle its evaporating water never crosses; S0's ring fill hid it (the 1.4 % of the globe within a
metre of the sea). The copy's control CURED (the copy kept no lakes' record, B121). Two answers, each the recommended one:
1. **"Fix the rock's path first"** — A CLOSED BODY'S ROCK GOES ONLY WHERE ITS WATER GOES: a body whose water evaporates keeps
   its rock (its fill rising over the saddle); benched in the copy (one home solve), the mouths' rock against their water read
   after it; then the graded front benched again (one home solve); law 4 joins S1 when the delta top stands. The ring fill stays
   the copy's default until then; the graded front behind `ACCOMMODATION_GRADED_FRONT`.
2. **"Add storm waves after"** — law 4 benched with the storm waves' diffusivity (B237's wave climate over the whole wind
   distribution) after item 1, so a shelf stands at its wave base.
Defaults taken: the wet cross-section coupling stays with the graded front; the cover stands' RULE is the pin (re-read on the
world move's run).

## B251 — BASIN INTEGRATION: A CLOSED BODY FILLED TO ITS SPILL PASSES ITS WATER WITH ITS ROCK (2026-11-13)

B250 item 1 benched and REFUSED (`substance_bench … keep`, `ACCOMMODATION_ROCK_WITH_WATER`): a full closed body keeping its rest
on its own nodes stacked it — from pass 176 the old interiors' erosion drained into small bodies at millions of km³ a pass,
nodes raised over a kilometre 114 282 times in passes 176–179, single nodes to 857 and 1 507 km, walls at the relief cap; the
mouths' high loads only thinned (over a hundredth of rock to water 9–21 %, against 22–39 %). B250 item 2 not run (its
condition unmet). The owner: **"Basin integration (Recommended)"** — a closed body whose hollow stands full of rock to its spill
holds no lake to hand its water to the air, so ITS WATER CROSSES THE SPILL WITH ITS ROCK (basin integration by overfilling): the
budget treats such a body as open, the river below carries its water with its load. Benched in the copy first (the game's walk
and budget untouched); a change to the water's routing, so it joins the world move (generator 30) if benched. Then the graded
front (B250 item 2) and law 4 with the storm waves (item 3, running) as ruled.

## B252 — THE PLAN STANDS (2026-11-14)

Asked whether the planet's laws are near their end (the owner: "You are working on the planet formation laws for several months
and we are still quite far from believable and beautiful results. Are we close to the finalisation of it? We haven't built the
game itself yet."), told plainly: no — the world move (generator 30) has its slices S1–S6 left, ~5–8 weeks by its own design's
ESTIMATE (`docs/investigation/2026-11-11/world_move_outcrop_design.md` §7), and B215's queue follows it; the game's own systems
(P5–P11) are not begun and the parallel game track (B105, deferred by B215) was never opened; the work's estimates have run long
and two rulings (B250, B251) answered a fault in the bench's own book. The recommendation was to park generator 30 after the
graded front's verdict and build the game's foundation (the one volume, the edit system, standing and collision) on today's
ground, the look a side track. The owner: **"Please continue with initial plan. I afraid the more deviations from it will hurt
more"** —
1. THE ORDER STANDS: the graded front's verdict → law 4 with the storm waves (B250 item 3) → the world move's S1–S6 (generator 30,
   B232's answers) → its window look → B215's order (the detailed assets, the bench's ground made the game's, the water's own
   volume, the surface point laws, the clouds' cover and weather, the waves' height, the 4 m level, the far view's polish).
2. No re-ordering is proposed again unless a measured cause breaks the plan; the parallel game track stays as B215 left it.

## B253 — COMMIT, FIX WHAT THE PLAYER'S VIEWS SHOWED, THEN THE PLAN; EVERY CALCULATION ON ALL CORES (2026-11-15)

After the graded front's close and walker views and the mountains as a player sees them today (the owner's page; the status
file's 2026-11-15 entries), the owner: **"Commit please. Fix the issues we found, then proceed with the agreed plan. For any
calculations use all cores / gpu resources please, so we speed up the work"** —
1. ONE COMMIT of the work so far (`0ebbb6b`), no push.
2. THE ISSUES THE VIEWS FOUND ARE FIXED BEFORE THE PLAN GOES ON (D-TERRAIN-20's "drawing defects seen in the player's views"
   and the low land drawn as hills), each judged by renders at the same poses before and after. The steps that ARE the plan
   (plants as models, rocks placed by law, the world move's rock column) stay in B252's order.
3. THEN B252's ORDER: law 4 with the storm waves and the graded front with the fan's cure on the home planet, S1–S6, the world
   move.
4. EVERY CALCULATION ON ALL CORES (and the GPU where the code can use it): measured first — the graded front's whole-planet run
   took 10.3 h at ~2 of 10 cores on average (17.6 GB at peak); the solve copy now sums each stage's wall time
   (`VD_BENCH_TIMES`) so the next run names the single-threaded steps to put on all cores. The terrain solves are CPU code; a
   GPU port is not proposed.

## B254 — THE FUTURE SPACEPORT'S SITE (2026-11-15)

The owner, on the basin stand's 10 km view: **"Can you please save the position of this place with two mountains? I'd like to
build the spaceport in the future there"** — the valley between the two mountains on the home planet, latitude −18.860°,
longitude −93.150° (8 km node NegY (565, 352)), recorded with its peaks, heights and camera in `docs/design/owner_places.md`.
Read again on the moved world (generator 30) before anything is placed: the valley runs along one node row and may change.

## B255 — EVERY TERRAIN FIX CURED BEFORE THE MOVE; THE CLOUDS' COST AFTER IT (2026-11-16)

Told where the B253 fixes stand (the river staircase cured; the alluvial fill's two faults — newland 1 hillier, cured on the bench
and rendering, and the filled plains' rivers following the 8 km lattice, not yet; the lake's walls one cause cured on test, the
near lake's open; the blotches' main cause the slope rule's own rock, the layout's options on the page; the horizon's tiny blocks
open; the clouds' cost measured at 22 of 47 ms, every cure trading picture), the owner: **"Ok, we need all to be cured, but
clouds - it's a separate topic, let's not do that together with terrain now. Maybe right after we move all to the world"** —
1. EVERY TERRAIN FIX IS CURED before the plan goes on: the fill's two faults (and the owner's look at the plains), the lake's
   walls, the blotches' layout, the horizon's blocks — each judged by renders at the same poses before and after (B253 item 2).
2. THE CLOUDS' COST IS ITS OWN TOPIC, NOT WORKED WITH THE TERRAIN: its measurement stands registered (DEFERRED's player-view
   defects); its cure is taken up right after the world move.

## B256 — THE CURES APPLIED ONCE ALL ARE CURED; THEN THE WORLD MOVE (2026-11-16)

Shown the fill cured (both faults; the owner's page 1794829040-ac4c) and option (a) for the slope rule's rock flecks rendered
(page 1794832655-bc85), with the lake's walls and the horizon's fine comb still open, the owner: **"I think we can apply it to
the world if all cured. What after that?"** —
1. WHEN EVERY CURE IS DONE (the lake's walls, the horizon's comb), THEY ARE APPLIED: the drawing's cures become the defaults
   (the river's share between its samples, option (a) — the slope's rock by the soil law, built through the far rungs —, the
   shore's morph and the lake's cure), their bench switches kept as controls; the alluvial fill (both faults cured) joins the
   world move, which brings the column it reads.
2. THEN B252's ORDER: the world move's S1–S6 (generator 30) and its window look; right after it the clouds' cost (B255); then
   B215's order.

## B257 — COMMIT; THEN THE PROPER BLENDING THAT REMOVES EVERY DEFECT AND ARTIFACT (2026-11-16)

Told the lake's striped walls are the rung 5/6 step on steep ground the morph leaves open at the pieces' boundary (the larger
horizon blocks the same family), the cure belonging to the morph's boundary rule after an exact measurement, the owner:
**"Please commit. Then do the proper blending to remove all defects and artifacts"** —
1. ONE COMMIT of the work so far (`7b160ae`, the `perf` branch), no push.
2. THE PROPER BLENDING: a rung's boundary closed exactly — the finer piece's surface onto the coarser piece's at their shared
   edge, whatever the ground's steepness — so no skirt shows (the lake's walls, the horizon's blocks) and no rung change is seen
   (W16, B16, B27's seam law); measured exactly first (both meshes along the shared edge at the eye's morph weights), cured,
   then renders before and after at the same poses.

## B258 — COMMIT AND PUSH EVERYTHING; THEN THE WORLD MOVE (2026-11-16)

Told B257's work is done — the lake's walls were a hole (the descent's skyline judged the valley under the summit hidden by the
coarsest column's wall, which reaches 100+ km; cured: a wall hides only what lies past it, `vd_client::skyline::Front`), the
horizon's comb was the reconstruction (its depth test dropped the history along the grazing sea; cured: the current depth read
at the same taps, `vd_client::reconstruction::current_depth`), option (a) the default (`VD_BENCH_ECOTONE=off` the control),
every B256 cure a default; owed: a moving-eye reading of the silhouettes' ghosting, the filled world's horizon on the moved
world — the owner: **"Commit and push everything! Then start the world move"** —
1. ONE COMMIT of everything since `7b160ae`, PUSHED to the `perf` branch's remote.
2. THE WORLD MOVE STARTS (B252's order: S1–S6 by `docs/investigation/2026-11-11/world_move_outcrop_design.md`, then the
   owner's window look; the clouds' cost right after the move, B255; then B215's order).

## B259 — THE WORLD MOVE'S FIRST WORLD: "LOOKS GOOD, PROCEED" (2026-11-18)

Shown the home planet solved once with every generator-30 law in the game's own solve (the sag and margins, the freeboard after
the sag, the foredeep, the rivers' deposit, law 4 with the storm waves and the sink, the column; exact against the bench but the
storm waves within its 32-bit rounding), rendered at the sixteen usual views beside the previous worlds, with the alluvial fill
reading THE LAND'S UNFOLDED FORMATIONS (the first rule took every system's package as fill and drew the range at m1038 as a sea
arm with needles; 55.8 % → 12.0 % of the nodes) — the owner: **"Looks good, proceed"** —
1. THE LOOK GIVEN on the generator-30 world and the fill's land rule (`lowland_fill::thickness_from_column`).
2. S2 NEXT (the design §7): ARTIFACT_VERSION 11 — the column in the shard's store and the digest, its coded block on the
   `ArtifactTile` rows (B232's SL6 YES), `vd_terrain::structure::rock_at` with §4.1's tests, the client's parse; the outcrop
   drawn from the rows at 300/150/50 km.
3. THE YOUNG PLATFORM'S "UNCUT" (a formation's top cut since laid: a young sea-floor platform's formations fill, a range's raised
   ones do not) stays REGISTERED (D-TERRAIN-21), not built; it joins the column's record if S2–S4 need it.

## B260 — B238'S PLATE BOUNDARIES BENCHED NOW, BESIDE S3 (2026-11-18)

Shown S2's maps (the record's 89.5 MB, the outcrop rule's four cures, the straight lines left: the belts' fronts and the basalt's
edges cut along the great circle where `land::boundary_of` switches its second-nearest site — B238 item G2 — and thin layers on
dead-flat coastal plains read at the 8 km ground) and asked whether B238 should be benched now so it joins the one world move —
the owner: **"bench B238's plate boundaries now please and proceed with the plan"** —
1. B238 (G1 the drifts as rotations, G2 the nearest real edge, G3 the kind read continuously, G4 the ridge–transform staircase at
   Sandwell's spacing, G5 the arcs a MARKED interim after the full texts; no noise warp) BENCHED NOW in the solve copy, with the
   study's readings (§6) and renders before and after (B233, B246). AMENDS B238's "only if benched by S1": it joins GENERATOR 30
   at S6 if it passes the bench and the owner's look; otherwise it is registered and generator 30 moves without it.
2. THE PLAN GOES ON beside it (B252): S3 (the fine solves' per-point rock) next, then S4–S6; one planet solve at a time.

## B261 — B238's FOUR DECISIONS: EVERY RECOMMENDATION (2026-11-18)

Shown B238's first-land bench (G1–G3 built behind the generator-30 word, today's world unmoved; the belts' wedges, kept on their
own edge's ground, about today's area, and let to spread past the medial axis, over whole continents; G4 and G5 built as a
candidate with 25 of 315 pieces' points outside their kites) and the four questions of
`docs/investigation/2026-11-18/edge_curves_design.md` — the owner: **"Agree with your recommendations, let's proceed"** —
1. THE BELTS STAY ON THEIR OWN EDGE'S GROUND (`PlateLaw::Edges`'s wedges) in generator 30; the plateau's width (the Andean
   margins' law, registered since B42) REGISTERED as the cause of the cuts left; `PlateLaw::EdgesSpread` stays a bench reading.
2. SANDWELL'S SPACING ON THE FULL RATE, MARKED until his data section is read.
3. THE TRENCH ARCS FROM JARRARD 1986's 37 MEASURED RADII by the convergence class, a MARKED interim until a law exists.
4. EVERY CONVERGENT EDGE ARCS; Mahadevan's old-floor rule waits for the sea floor's age as a law.
NEXT: the kites' 25 exits cured (a defect, never cut at the kite's side), then G1–G5 on the home planet and the desert world,
renders before/after; it joins generator 30 on the owner's look.

## B262 — THE PLAN ACCEPTED; THE CONTACT RULE LEAVES THE GAME'S SOLVE (2026-11-18)

Shown S3 at the seam stand (each point's own rock: the 16 m tiles settle 3 of 4, the steps between tiles a third of today's, no
walls on a lowland; the contact rule on the record's columns past sixteen CPU-hours for four tiles) and the next steps (the
renders, the desert world's G1–G5 solve, the plates' table's speed, S4, S5, S6 with the gate on the owner's word, the clouds'
cost, B215's order with the owner's Dynamic Nature packs) with the recommendation to take B231's contact rule out of the game's
solve — the owner: **"Perfect, so what's next?"** then **"Perfect, report when you're done"** —
1. THE CONTACT RULE LEAVES THE GAME'S SOLVE (amends B231; kept a bench option, `refine::SteadyBench::contact`); the formations the
   16 m solve cannot resolve read lawfully (each acting as one layer of its averaged erodibility, B203's rule) BENCHED before it
   is asked again. Read from "Perfect" after the explicit ask; the owner may correct it.
2. THE ORDER AS STATED; the owner reported to at the end.

## B263 — THE ROCK RECORD CROSSES IN PARTS (2026-11-19)

Shown that the world move's rock record (S2, its data approved by B232 at 89.5 MB planet-wide) does not fit the wire for a few
deep-basin tiles — the transport carries at most 1 MiB a message (`MAX_STREAM_FRAME_BYTES`), and the home planet's largest
tiles carry 1.84 / 1.65 / 1.26 MB (3.19 MB on the G1–G5 world): real data, a dry basin with 63 formations a node at the median,
0–3 % of them of nought metres — and that the same cap had kept the record world out of the render store (the store-put
panicked on the TLV field cap, so the S3 renders drew an older stored world); the store cured by parts (private, a round
trip byte for byte); three wire options (a record part arm for every tile, the same arm only past the cap, a larger frame
cap) — the owner: **"Record in parts (Recommended)"** —
1. A NEW BULK ARM `BulkMsg::ArtifactRecordPart { realm, face, tx, ty, part, parts, bytes }` (disc 11, at most 512 KiB a
   part); EVERY tile's record crosses this way (one part for 2 163 of the home planet's 2 166 tiles), the tile message carries
   its rows alone as before S2; `ArtifactHead` states `records`; the gateway serves a tile only with its record whole, the
   client holds it only with its record. PROTO_MINOR 45, the floor 45 (a field append to the head). No new data: the record's
   cut alone.
2. FOUND WITH IT: the render cluster's `vd-shard` (built 2026-11-17) predated S2's read path and S3, so B260/B261's "S3"
   renders ran neither the record world nor S3's code — they are VOID; the cluster binaries and the client are rebuilt
   before every render set from now on.

## B264 — B238 JOINS GENERATOR 30; THE S3 + S4a LOOK GIVEN (2026-11-20)

Shown the renders of the S2 world under S3 + S4a against B259 at every stand (the mountains crisper, the low land flatter,
newland3's crags grassy hills; the eyes on each world's own ground) and the G1–G5 world against today's rule over each world's
own highest ranges from 60 km and orbit, with the desert world's first-land maps (the junctions' straight-sided belt triangles,
B261's registered plateau-width cause) and the recommendation that G1–G5 join generator 30 — the owner: **"Looks good, please
commit. What's next?"** —
1. B238's G1–G5 JOIN GENERATOR 30 (`Accommodation::edges` and `shaped` on at S6); the junctions' triangles stay registered with
   the plateau-width law (B261). Read from "Looks good" on the page's two asks; the owner may correct it.
2. THE S3 + S4a LOOK GIVEN: each fine point's own rock and the rock drawn from the record stand as the drawing; S4b, S4c and S5
   follow in the plan's order.
3. ONE LOCAL COMMIT of B263–B264 (no push).

## B265 — S4b AND S4c PARKED; S5 THEN S6 (2026-11-21)

Shown S4b measured (no texel anywhere lets a pixel read past its stored contacts: 0 of 22 032 pairs at the deep basin, the plain
and the mountain; twelve times the builders' cost) and S4c's look prototype (the units at m1034's sandstone-over-shale formation,
500 m – 2 km: 0.9 % of the pixels past 8 levels, no stripe — the slopes' soil and weathered face hide the rock's own colour), with the
recommendation to park both — the owner: **"Agree with your recommendations"** —
1. S4b PARKED (registered, reopens with a thin-bedded cliff that shows it); S4c's prototype stays in the code behind
   `VD_UNITS_BINS`, OFF; the shard's per-pass unit table waits for bare cliffs (the 1 m volume).
2. NEXT S5 (the far view: the far shares' rock the outcrop fold, the coarse texels' footprint fold), then S6 (the world move,
   generator 30 with G1–G5).

## B266 — THE WORLD MOVES NOW; THE WINDOW LOOK ON THE MOVED WORLD; THE GATE AFTER (2026-11-21)

Told every generator-30 law is built (S1–S5, G1–G5 by B264), that three registered items are not in it (the last uplift pulse,
the glacial epoch, the "uncut" bit), and the convergence gate's risk (past gates failed their first run more often than not; a
failure moves the world a second time, ~2.5 h for the home planet), with the recommendation to move now, gate after the window
look and hold the advance calculation until the gate passes — the owner: **"Yes please, move the world now - I'd like to have the
window look after the world is moved."**
1. THE WORLD MOVES NOW (S6): `SHIPPED_ACCOMMODATION = GENERATOR_30` with G1–G5, GENERATOR_VERSION 30, ARTIFACT_KEY_GENERATION 31,
   ARTIFACT_VERSION 11, FINE_VERSION 17, L2_VERSION 11; the alluvial fill from the world's own record; the cap-rock bench retired;
   S5's far rock. The home planet's first solve on the cluster, one planet at a time.
2. THE OWNER'S WINDOW LOOK on the moved world, then THE CONVERGENCE GATE (414/828 passes with the chaos twins, ~9–10 h).
3. THE ADVANCE CALCULATION (B217) waits for the gate; the pins re-recorded after it, on the owner's word.
4. The S5 renders stop after the 10 km views; their 60 km and orbit comparisons are rendered on the moved world
   (`VD_FAR_ROCK=0` the control until S5c).

## B267 — LOOK SOON, THE ADVANCE DURING (2026-11-21)

Asked for every rung of the home world ready in the window ("including weather, clouds, water"), and told that the whole
planet's far copies (the advance calculation) take ~26–53 h while the near levels solve round the viewer in minutes (the 16 m
level never planet-wide, B87), with the gate still owed — the owner chose **"Look soon, advance during"**:
1. Both fine levels PRE-SOLVED round the spawn and the main stands (headless views name the tiles), the climate record, the far
   shares, the lakes' list and the live weather checked landed; then THE OWNER'S WINDOW LOOK.
2. THE ADVANCE CALCULATION RUNS DURING AND AFTER the look (it begins at the first view; amends B266 item 3); far views from
   altitude show the coarser ground where it has not reached.
3. Then the convergence gate (B266 item 2), then the advance's remainder; a failed gate moves the world again.

## B268 — THE WINDOW LOOK ON THE MOVED WORLD GIVEN; COMMIT; THE PLAN PROCEEDS (2026-11-22)

The owner flew the moved world in the window ("I looked great"; the high views' holes are the unsolved 128 m tiles, B125/B215 —
the advance calculation held), read the terrain plan (the page "Terrain: What's Left": Step 1 finish the world move, Step 2 the
clouds' cost, Step 3 the ground's look, Step 4 the rest of the terrain base, Step 5 the base freeze), and ruled: **"Sounds good.
Can we please commit and proceed with the plan"** —
1. ONE LOCAL COMMIT of S5a/S5b, S6 (generator 30 shipped), the boarding's diagnosis and today's tools; no push.
2. STEP 1 NOW: THE CONVERGENCE GATE (the cluster down, one solve at a time), THEN THE ADVANCE CALCULATION ON ALL CORES (background
   work takes every solve thread while no view wants tiles), then the fixes, the far planets' solves, the clean-ups and the
   tests on the owner's word.

## B269 — THE HOME PLANET FIRST; THE FAR PLANETS' SOLVES PARKED; THE FAR COPIES STAND (2026-11-24)

The convergence gate passed (35 of 35 readings, 2026-11-23), the stand's cure and the world solves' hold (`VD_WORLD_SOLVES`)
were proved at the cluster's start, and the advance calculation finished in 9.5 h (all 53 674 land and shallow 128 m tiles as
far copies). Told that a view within a few hundred kilometres of the ground still solves its WHOLE tiles on demand (8–14 min on
a first visit), that whole tiles planet-wide cost ~7–9 h and ~16–22 GB, and that the 16 m level planet-wide is not feasible, the
owner ruled: **"let's not solve other planets for now, let's build all we have for the home planet please"**, then **"Keep far
copies, go on"** —
1. THE FAR PLANETS' FIRST SOLVES PARKED (amends B268 item 2): every start holds them (`VD_WORLD_SOLVES=held`).
2. THE ADVANCE'S FAR COPIES STAND: no whole-tile pre-solve; a near view solves its tiles on demand as built.
3. THE HOME PLANET'S REMAINING WORK NEXT: the high views' pairs (S5, 10 km / 60 km / orbit), S5c, then Step 2 (the clouds'
   cost) on a quiet machine, then B268's plan.

## B270 — THE CLOUDS' SHORT MARCH TOWARD THE SUN OFF BY DEFAULT, BEHIND A SWITCH (2026-11-24)

Step 2 (the clouds' cost) on a quiet machine with the clouds held (m1032's 2 km pose): the first exact cut (no coverage, no
cloud: the weather's reads skipped where every layer's coverage is nought) halves a clear sky (~32 → ~16 ms) with the picture
unchanged; under a full cumulus deck (~50 ms) the march toward the sun costs ~13 ms, and dropping it moves the picture 1.2 levels
against 0.5 between two runs. Shown the crop pair, the owner chose "Show me milder trims first", then ruled: **"Actually on your
comparison above I don't see the difference, so maybe let's cut the cost right away, but please make is configurable, so we can
enable it later"** —
1. THE SUN'S SHORT MARCH OFF BY DEFAULT: the clouds toward the sun read from the sample itself in the Beer shadow map.
2. `VD_CLOUDS_SUN_MARCH=1` restores takram's march (the shader's `SUN_MARCH`).
3. The milder trims' pairs (one sample toward the sun, a coarser step) stay bench readings (`VD_CLOUDS_COST=sunone,step15`).

## B271 — COMMIT; STEP 2 FINISHED WITH THE CHECKERBOARD; THEN STEP 3 (2026-11-24)

Told the clouds' cost so far (a clear sky ~32 → ~16 ms by the exact cut, a full deck ~50 → ~40 ms by B270) and what a 2 × 2
checkerboard would and would not change (the same clouds at full resolution once a still view has its four frames; a moving
view's edges may smear and a still one grow grainier — judged on pairs and fast flights), the owner ruled: **"Commit. Then finish
the 2 step please and report to me. Then we will switch to 3d"** —
1. ONE LOCAL COMMIT of the work since f280086f, no push.
2. STEP 2 FINISHED: the checkerboard built behind a switch (a quarter of the cloud texels marched each frame, the rest from the
   clouds' own history), measured on the quiet machine with the clouds held, still pairs and fast-flight recordings, then the
   report.
3. THEN STEP 3 (the ground's look).

## B272 — THE CLOUDS' CHECKERBOARD ON BY DEFAULT; STEP 2 CLOSES (2026-11-24)

Step 2's report (the checkerboard, a quarter grid launched, the clouds under a full deck at the 2 km pose ~39 → ~12 ms, the frame
~55 → ~28.5 ms; the still picture 0.9 levels from the default with a little more grain, the cloud edges clean in 0.6 and 1.5 rad/s
turns; a clear sky ~32 → ~16 ms by the exact cut before it; B270's sun march off). Asked whether to make it the default with
`VD_CLOUDS_CHECKER=0` the off switch, the owner: **"Perfect. What do we have for step 3 now?"** —
1. THE CHECKERBOARD ON BY DEFAULT; `VD_CLOUDS_CHECKER=0` restores the full march.
2. STEP 2 CLOSES; the fast flight through the clouds judged in the window when the owner next flies.
3. STEP 3 NEXT (the ground's look).

## B273 — STEP 3 AT SPEED: THE TEXTURES FROM THE NATUREMANUFACTURE PACKS; NO FULL TEST SETS (2026-11-24)

Shown Step 3's state (the litter's import unfinished, the snow's holding law registered, moss tier 1 researched, the rock
textures on the buy list, no plant or rock models drawn yet, the stands to re-pick on the moved world), the owner ruled: **"You
can take all required textures from the NatureManufacture packs. If something else missing, you can let me know, we will buy.
Please proceed with the plan. I'm interested in super fast progression now, so please don't run full set of tests for now. The
quality and ground rules should not be broken though"** —
1. THE TEXTURES FROM THE OWNER'S NATUREMANUFACTURE PACKS (archive, outside git) wherever they hold the kind; a gap is named to
   the owner to buy (amends B178 Q7's buy list).
2. STEP 3 PROCEEDS IN THE PLAN'S ORDER, AT SPEED: no full test set, suite, gate or coverage run (B74 stands); targeted tests by
   name only.
3. THE QUALITY AND THE GROUND RULES UNBROKEN (renders judge; laws, no caps, no seams).

## B274 — THE FOREST FLOOR BY ITS LAWS, NEAR AND FAR; SL6 YES FOR ITS THREE FAR PLANES (2026-11-24)

The built30 pairs showed the packs' litters drawn nowhere: the floor's kinds took a share only under the ecotone bench's floor
switch (B230/B239/B241's `vd_terrain::substance::floor` — the litters by Olson's steady state on the canopy's leaf turnover and
Meentemeyer's decay, Gregory's random overlap; the moss under conifers by the floor's light). Asked how to proceed (the far
view's same look needs three more far-shares planes; forests read litter-brown from the air until 3b's trees), the owner chose
**"Yes: floor everywhere now (Recommended)"** —
1. THE FLOOR LAW THE DEFAULT under the broad-leaved and the conifer forests, on foot and at every rung: each forest node's
   broad-leaf litter, needle litter and moss in place of the form's leaf-green kind (B227: no canopy imitation).
2. SL6 YES: THE FAR SHARES CARRY THREE MORE PLANES PER CELL (the floor's broad-leaf litter, needle litter and moss; on the
   existing far-shares arm, ~+0.4 MB ESTIMATE, `FAR_SHARES_VERSION` 4).
3. `VD_FOREST_FLOOR=0` the control (today's leaf-green kinds, near and far); pairs on foot, at 60 km and from orbit.

## B275 — THE HILLTOPS' CREEP BENCHED (2026-11-25)

The cones seen from 350 m over a conifer stand (the B274 pairs) measured: the 128 m tile a dissected upland (relief p50 124 m in
1 km, slopes p90 26°), its crests V-shaped — the 128 m law (the joint law's steady state, `min(S, S_c)·L`) holds no creep regime,
so a point by a divide drains nothing and takes the steepest slope the cap allows — and grey because the soil rule reads those
crests bare (the node law says soil: U/P₀ 0.12). The owner chose **"Bench the creep law now (Recommended)"** — the hillslope's
nonlinear creep (Roering et al. 1999; the soil law's Oregon calibration) in a bench copy of the 128 m solve, side views and renders
at the conifer stand and a mountain stand before and after with the slopes' and the bare share's numbers; the fine ground moves
only on the owner's look.

## B276 — THE CREEP BELOW THE CHANNEL HEAD IN THE GAME'S 16 m SOLVE (2026-11-25)

B275's bench read the grey in the window (the kinds' paint): the crests are ROCK and the rock is the 16 m level's — at the
conifer stand's tile today's 16 m ground adds ~100 m of relief a km over the 128 m curve, 43.6 % of its links over 35°, 8.5 % over
63° (the knife-edges); the 128 m tile alone holds no bare cell. B253's hillslope bench (the erodibility counted once and Roering's
creep below the channel head, Oregon's κ) on the same block: 0.49 % over 35°, the steepest 52°, the 16 m ground the 128 m curve's
within 0.6 m a cell — ROUNDED HILLS; at the mountain stand the relief unchanged and the needles over 63° gone (1.40 → 0.03 %), a
tile 33 → 75 s. Shown the bench's side views and the game's pair at the same sun, the owner chose **"Adopt at 16 m
(Recommended)"** —
1. THE GAME'S 16 m SOLVE TAKES THE CREEP AND THE READ-BACK (`vd_terrain::fine::refine::HILLSLOPE_GAME`, `L2_VERSION` 12): each
   16 m point the gentler of the river law's slope and the creep's steady slope; only the 16 m tiles move (re-solved on demand
   near the players), the 128 m world and its advance stay. `VD_BENCH_HILLSLOPE=off` keeps the old solve as a bench's control.
2. THE 128 m CREEP (`fine::l1::Creep`, B275's bench) STAYS A BENCH — not in the game.

## B277 — THE WALLS CURED FIRST; THE SNOW HOLDS BY THE EXPONENTIAL READING; COMMIT (2026-11-25)

The look stands on the creep solve (`pairs_g30far/b276/sheet_*.png`) showed two walls older than B276, measured in the 128 m
ground itself (single-cell steps of 0.9–1.5 km, ~85°): at the mountain tile the plain 128 m solve never settles (every round at
its pass bound) and leaves km steps (a B93-type defect); at the second conifer stand the lakes' rounds in the final solve make a
898 m step the solve without them does not. The snow's sources (`docs/investigation/2026-11-25/snow_holding_sources.md`): no law
gives a share from the slope alone; SnowSlide's holding depth with Helbig 2015's cover share does, but the two published readings
of SnowSlide's curve differ tenfold at 60°. The owner chose —
1. **"Cure both now (Recommended)"**: each wall's cause found on the bench and cured by law, side views before and after, those
   tiles solved again, before Step 3b.
2. **"Bare steep faces"**: THE SNOW'S HOLDING DEPTH BY THE EXPONENTIAL READING (`120·e^(−0.12θ)` m, θ in degrees, the 5 cm SWE
   floor — the original constants as Kneib et al. 2025 state them), the share by Helbig et al. 2015 on the point's slope: 0.80 at
   45°, 0.39 at 60°, 0.24 at 75° (Blöschl & Kirnbauer 1992's mostly bare faces over 60°).
3. **"Commit now"**: one local commit of B275–B277, no push.

## B278 — THE WALLS' CURE BENCHED WIDER; THE SNOW WITH NO STRAIGHT LINE (2026-11-25)

The walls' mechanism measured (the 128 m solve holds a point at tan 35° over its own receiver only, its tree a round behind its
heights: two branches drift apart across a divide) and a prototype cure benched (each round's heights the least-height steady
state: links over 60° 0.000 % on both tiles, the largest step 1.6 km → 125 m, the relief kept; every 128 m tile moves, ~1.5× a
tile). The snow: the drawn line had stood on a sea share of nought since B22 (the pyramid's water words stopped) — cured with no
new data; with the holding law the high ranges white, the steep faces grey, a far range snow-capped, its lower edge one sharp height
(a straight band from afar). The owner chose —
1. **"Bench more first"**: the least-height cure on more tiles (mountains, plains, coasts, the wall stands) with side views before
   and after, before it enters the game.
2. **"Make sure that we don't have the strait line of snow - it should look very believable"**: the snow law and the line's cure
   stay; THE LINE'S EDGE BY LAW (B233: no straight line) — research first, then build, judged by renders.

## B279 — THE LEAST-HEIGHT SOLVE BUILT; THE SNOW'S EDGE BY THE SLOPE'S OWN SUN (2026-11-25)

The walls' cure benched on eight tiles (`scratchpad/wallsbench/sheet_*.png`): every wall gone (links over 60° to 0.000 %, the
largest step at most 141 m), the forms kept, a sunken coast at the grass stand brought toward its 8 km rows. The snow's edge
researched (`docs/investigation/2026-11-25/snow_edge_sources.md`). The owner chose —
1. **"Build it now (Recommended)"**: THE 128 m SOLVE'S ROUNDS ARE THE LEAST-HEIGHT STEADY STATE (each point the least of its
   neighbours' heights plus its own slope over that link; the round's pinned points at their base; FINE_VERSION 18), built
   without bench switches; in-game renders at the wall stands; the advance again on all cores. The rounds' pass limit and the
   rises' runaway stay registered beside it.
2. **"Direct beam, snow 0.7 (Recommended)"**, **"Melt-season mean (Recommended)"**, **"Leave out for now (Recommended)"**: THE SNOW
   LINE MOVES BY EACH SLOPE'S OWN SUNLIGHT — `z_line = z_freeze(φ) − (1−α)·τ_b·[S̄(slope) − S̄(flat)] / (c·Γ)` (Giesen &
   Oerlemans 2012: c 10 W m⁻² K⁻¹; the direct beam's share of τ; α 0.7), S̄ the melt season's mean top-of-atmosphere flux on the
   slope's plane, Γ the climate's own lapse rate; the partial band by Helbig 2015 as the paper states it; wind and gullies out
   until the weather step.

## B280 — THE GULLY SNOW BENCHED; COMMIT (2026-11-25)

In the game the walls are gone at both stands (a dissected range at the second conifer stand, a snow-covered massif at the second
mountain). The snow's edge with each slope's own sun and the partial band stays near-level on a far range: the facing moves a whole
face together, the band's patches fall under a pixel at 30 km, and that range still stands on the 8 km rows until the advance gives
it its 128 m ground. The owner chose —
1. **"Bench the gully snow (Recommended)"**: SNOWSLIDE'S OWN DOWN-SLOPE DEPOSIT (Bernhardt & Schulz 2010 — the snow a slope cannot
   hold laid down the drainage, so the line dips down the gullies) benched with renders, judged after the advance gives the far
   ranges their gullies (amends B279 item 2's "leave out for now" for the avalanche part; wind stays out).
2. **"Commit now"**: one local commit of B278–B280, no push.

## B281 — THE GULLY SNOW BUILT, JUDGED AFTER THE ADVANCE (2026-11-25)

B280's bench (`scratchpad/gully/above_sheet.png`): from above the snow follows its line's contour, which winds with the ground — side-on
from afar a contour is one height, a straight band; SnowSlide's down-slope deposit adds tongues below the line along the valley floors
under the big faces (0 → 3 038 and 0 → 4 946 snowy cells under the line on two mountain tiles). The owner chose **"Build it, judge
after advance (Recommended)"**: THE DEPOSIT COMPUTED PER TILE ON THE CLIENT (a routing pass over each tile it holds, at build time,
from what it holds — no new data crosses; a deposit word in the detail map), then the far ranges judged on their 128 m ground with the
facing, the band and the gully snow together.

## B282 — THE GULLY SNOW'S GRID LEAN CURED FIRST; COMMIT (2026-11-25)

The gully snow in the game (`pairs_g30far/gully_sheet.png`): tongues down the hollows under the line, most of the edge the ground's
own, but one deposit region ends straight — on an even slope its outline follows the 128 m grid (the routing to the grid's eight
neighbours). The owner chose **"Cure the grid lean first (Recommended)"** (the shed snow routed where the client holds the 16 m
ground, so the outline is the ground's own; the look again) and **"Commit now"** (one local commit of B281, no push).

## B283 — THE GULLY SNOW ACCEPTED AS IT STANDS; COMMIT (2026-11-25)

B282 built (Quinn's split, a lower cell's surface by the snow its slope holds, the 16 m routing round each 16 m tile, the
deposit the EXTRA over each place's own residual added to the pixel's own): in the game the deposit's edge no longer runs along
the 128 m grid (`pairs_g30far/gully3_sheet.png`); one field stays a sheet ~1 km wide (the 128 m pass's multiple-flow dispersion
down an even slope). The owner chose **"Accept as it stands"** (judged again on the far ranges after the advance; the narrower
routing not now) and **"Commit now"** (one local commit, no push).

## B284 — STEP 3a's LAST TEXTURES BOUGHT FIRST ON CGAxis; LICHEN RESEARCHED BESIDE 3b; THE CONIFERS FIRST (2026-11-25)

Step 3a done as far as it goes without the owner (the snow's law, edge and gully snow; the forest floor's litters and moss,
B274). Three answers:
1. **"There was a website where we had credits and we bought the dark sand texture. Let's buy first there. Just give me the
   list"** — CGAxis (the 9 November purchase already holds basalt, granite, layered sandstone, limestone, shale, glacier ice and
   the dark sand). THE LIST GIVEN: Snow 6633 (an old settled snow, the snow's second kind), Rough Rock 83 32 (grey rock with
   white and beige lichen), Dark Grey Rock With Moss 6109 (the bought shale's twin with moss and lichen). NOT ON CGAxis: a
   natural salt flat (the cracked-mud stand-in stays), a tundra lichen mat. The scans imported and compared once downloaded.
2. **"Research it beside 3b (Recommended)"** — the lichen's wet-day law researched read-only beside 3b, benched and shown
   before anything is drawn.
3. **"Conifer trees (Recommended)"** — STEP 3b BEGINS WITH THE CONIFERS from the owner's Dynamic Nature packs, one tree first,
   placed by the plant cover law.

## B285 — THE FOREST DESIGNED BY LAW; LICHEN'S WET SHARE BY P/PET; COMMIT (2026-11-25)

Step 3b's first try in the game (`pairs_g30far/trees_sheet.png`): the owner's `Fir_06_Forest` on the drawn ground where the
cover law names conifer forest — a forest on foot (trunks, crowns, their shadows on the floor), but a PLANTATION (one species,
one size, an even 8 m lattice), A HARD EDGE at 400 m (the ground's far canopy colour beyond), the frame ~2× (26 000 parts). The
owner chose:
1. **"Design the forest by law (Recommended)"** — ONE DESIGN WITH REVIEWS before more code: the stand's density and sizes by
   published laws, the species by the climate (the packs' firs and pines), THE FAR FORM AS THE TREES' OWN FOLD (no edge, B227),
   our own batched drawing with wind; then the build and the pictures again.
2. **"Rain over evaporation (Recommended)"** — the lichen's wet share `min(1, P/PET)` a season (an upper bound, no dew); LiBry's
   parameter tables (Porada 2013) read before anything is built.
3. **"Commit now"** — one local commit, no push.

## B286 — THE FOREST DESIGN'S RULINGS (2026-11-26)

The forest design revision 2 (`docs/investigation/2026-11-25/forest_by_law_design.md`, two reviews answered). The owner:
1. **Density: "What would be the most realistic please"** — THE MOST REALISTIC IS A NATURAL OLD-GROWTH STAND: the CANOPY trees'
   crowns tile the cover law's share (the crown cover from the share over the variant's own coverage; Boolean λ; the far view the
   exact fold), and SMALLER TREES OF EVERY SIZE stand beneath and in the gaps by the stand's size law; Reineke's maximum (spruce
   1 461/ha, Vacchiano 2013) a CEILING READING the stand is checked against, never a target. T0 reads the totals against measured
   natural stands before anything is drawn (the size law's growth term a named gap until read).
2. **"Our own batched pass (Recommended)"** — one GPU instance buffer a piece, our own pass into the G-buffer, motion and shadows.
3. **"Server from the start"** — R-15's far fold (occupancy, mean height, mean colour a coarse cell) computed by the planet's
   shard and sent from the first build (R-15 approved 2026-09-07; its size stated when built).
4. **"Accept all three (Recommended)"** — old growth everywhere for now (no fire law), snags now (`m·τ_s` ≈ 13.5 % of stems —
   CORRECTED by the source read for T0: ~6.8 % of live stems, only 42 % of the dead standing, Fraver 2008),
   the nearest pack size scaled to the law's height exactly; each judged in renders.
T0 NEXT: `terrain::forest` in the generator crate with the byte gate, maps on three bodies, the papers read at source, the try's
cost split into CPU and GPU.

## B287 — THE FOREST LAW'S LOOK GIVEN; BUILD THE DRAWING; COMMIT (2026-11-26)

T0 closed on the home planet (`vd_terrain::forest`'s stand: the canopy by Klein 2015, the crowns by Jucker 2017 S4, every crown
tiling the cover share, Fraver 2008's old-growth curve beneath, the snags ~6.8 %, the species by LPJ-GUESS 3.0's limits and the
cover law's own BIOME1 conifer type; basal area ~41 m²/ha and Reineke's reading ~0.5 inside natural old growth) and T1a's
placement built (the trees' Matérn level at 2 m, a tree's stand drawn among its four nodes, its size by that stand's curve; the
same trees on every host and tile, tested). In the game through the try (`pairs_g30far/trees_law_sheet.png`): the pack's five firs
at the law's heights — a dense old-growth interior on foot, a closed mixed canopy from 25 m; the interior very dark, the 400 m edge
and ~640 ms a frame the try's. The owner: **"Good, build the drawing (Recommended)"** — T1's drawing next (our own batched pass,
light through the canopy, the far forest folded into the ground, wind), pictures at each slice; **"Commit now"** — one local
commit, no push.

## B288 — DIFFERENT TYPES OF TREES (2026-11-26)

The owner, during T1's start: **"And make sure we have different types of trees"**. T1 brings the kinds by law: the pine stands
drawn with the packs' forest pines (Mountain Environment), the dwarf pines at and over the treeline (the shrub-pine limit), the
broad-leaved forests (the cover law's Broadleaf form) with the Forest pack's beeches, and A MIX WITHIN A STAND — every species
that establishes takes its share by LPJ-GUESS's establishment and shade-tolerance law (researched first, never one species a
node); each kind imported one asset at a time (the import policy).

## B289 — THE KINDS IN THE GAME; THE WARM FORESTS' TREES; COMMIT (2026-11-26)

The mix built by law (`vd_terrain::forest::mix`: every species that passes LPJ-GUESS's limits takes `π_j = R_j·τ_j / Σ`; beech
joined; broad-leaved nodes take stands) and drawn in the try by kind (`pairs_g30far/trees_kinds_sheet.png`: pure spruce in the cold
stands, a spruce–fir–beech 37/26/37 % mountain stand). The home planet's census: 40.8 % of the forested land keeps only the
warm-temperate and tropical broad-leaved types no pack held. The owner: **"I've bought Jungle - Tropical vegetation in unity assets
store"** (its trees for the TROPICAL forests, imported one at a time once downloaded), **"Dry oak there (Recommended)"** (the Coast
pack's dry oak draws the WARM-TEMPERATE broad-leaved forests, by an oak species' own laws), **"Commit now"** (one local commit).

## B290 — THE WARM FORESTS' OAK KEPT FOR NOW; COMMIT (2026-11-26)

Holm oak by law (`vd_terrain::forest::Species::HolmOak`, LPJ-GUESS 3.0's Que_ile; `forest_sources.md` §9.5) leads 38.4 % of the
home planet's stands; drawn with the Coast pack's dry oak it reads from 30 m as thin, nearly leafless poles over the bare soil the
floor law gives a low green share (`pairs_g30far/trees_low_sheet.jpg`, bottom row; the beech and pine stands above it). The owner:
**"Keep the dry oak for now"** (a better evergreen oak model is a later look, registered) and **"Commit now"** (one local commit).

## B291 — THE FOREST'S EDGE: PATCHES THICKEN INTO THE FOREST, NEVER A LINE (2026-11-26)

The owner asked: **"For trees laws, is the distribution is believable? So we don't have a strait line where forest or
vegetation starts? It should be very natural. We also will add more plants, rocks later"**. Measured: today each tree draws its
stand from the four 8 km nodes round it, so a forest is an even carpet thinning over ~8 km in the nodes' squares, the floor laid
by the same nodes. Built: the per-cell law's forest chance (B241, `vd_client::ecotone::FOREST_CHANCE`, `Field::forest_at`) and
`vd_terrain::forest::Edge::Cells` — the trees by the same field as the ground's plants. On the sheet
(`pairs_g30far/edge_sheet.jpg`, a treeline at 72° S from 150 m and two edges from 4 km) the cells give forest patches on the
hollows and slopes with meadow between, the litter under the trees. The owner: **"I like both, because it's simply a different
dencity. So some can be patchy, some don't. But the one that don't can't start immediately from the line. So patchy goes into a
very concentrated forest"** — BOTH densities are right in their places; a CLOSED forest never begins at a line: from the open
land the forest comes as patches that thicken into the concentrated forest. The per-cell law is checked for that (patches at the
margin, a closed forest inside), then made the default with the later plants and rocks on the same field.

## B292 — A CANOPY-COVER LAW RESEARCHED FIRST (2026-11-26)

Measured on B291's road (`pairs_g30far/core_sheet.jpg`): the per-cell law (B241) gives terrain-following patches on hills, but it
reads each place's own soil water (the bucket's α) and so thins the planet's forests to about a third (green 17.8 → 6.7 % of the
land at the nodes; `forest_t0/eco_planet/core_planet_forms_*.png`); near a margin it gives open woodland (the years' spread taken
as the ground's share never closes the canopy there); on flat land its mosaic shows the 16 m grid (straight bands, right angles —
a B233 defect); today's extent kept (`spread-today-alpha`) draws the carpet again. The owner: **"Research a canopy-cover law"** —
the published laws for how tree cover grows with rain and soil water, from open land through savanna and woodland to a closed
canopy, and how its edges are laid out, read at source first; then benched against these views; nothing default until then.

## B293 — TREES WHERE THE WATER ALLOWS (2026-11-26)

The canopy study (`docs/investigation/2026-11-26/canopy_cover_sources.md`, an agent, read at source): Earth's tree cover rises
continuously with water (Sankaran et al. 2005: from ~100 mm to closure at 650 ± 134 mm), its forest/savanna split is FIRE's
(Staver, Hirota, Scheffer, Abis), every edge a gradient-percolation hull (Gastner et al. 2009: dimension 7/4, width ∝
|∇p|^(−4/7)), crowns joining at φ_c ≈ 0.68. Bench step 1 (the trees' root zone by the climate, Wang-Erlandsson et al. 2016,
`vd_terrain::substance::ecotone::root_zone_mm`): the forest 6.7 → 9.7 % of the land (17.8 % today; `forest_t0/eco_root/
forms_three.jpg`). The owner: **"Trees where water allows (Recommended)"** — bench the study's whole combination: each place's
canopy share from its rain and the water it gathers (Cai's green share at the place's air), trees in grassland at that share
(a world without fire — a STATED choice until a fire law), the layout from the points re-tiled at each place's share; renders at
the edge, the core and a grassland, before and after.

## B294 — THE WATER SPLIT BETWEEN TREES AND GRASS (2026-11-26)

B293's bench (`pairs_g30far/canopy_sheet.jpg`, `forest_t0/eco_canopy/canopy_vs_today.jpg`; client-b293c): the canopy law as
built — a stand wherever the air lets a tree stand, each place's share Cai's green share at its own air under its rain and
run-on, times the years its air allows a tree — closes the canopy at 0.82–0.85 wherever water is ample (the treeline, the wet
grassland, the beech stand alike: the share at its light limit, the run-on changing nothing), and over the planet gives closed
forest on 51.3 % of the land, open woodland on 48.3 %, open land 0.43 % (mean canopy 0.634). Cause: Cai's share is the WHOLE
green cover, trees and grass together (an upper envelope); read as crowns it gives the trees the grasses' water. The owner:
**"Split water trees/grass (Recommended)"** — Walter's two-layer law researched at source and benched: the grasses drink the
topsoil, the trees the deeper root zone (Jackson's root profiles), each layer's cover from its own water — grasslands where
only the topsoil is wet, patches thickening into forest where the deep water holds.

## B295 — THE TREES CLUMP BY THEIR SEED SHADOWS (2026-11-26)

Walter's two layers benched (B294; `forest_t0/eco_walter/walter_vs_today.jpg`, `pairs_g30far/walter_sheet.jpg`): closed forest on
14.5 % of the land, open woodland 47.3 %, open 38.2 %, thinning from the wet coasts inland with no line; close up the density
follows each place's water, but on flat land it is EVEN (a savanna at 63° S: canopy 0.161 at every point). The owner: **"Add
seed-dispersal clumping (Recommended)"** — a published seed-dispersal law (a Thomas cluster process on each kind's seed shadow,
Clark et al. 1999) so the trees gather in clumps and groves at the same mean density; researched for its constants, benched as
a switch; renders on the savanna and a woodland before and after.

## B296 — THE YOUNG TREES GROW ROUND THEIR PARENTS (2026-11-26)

The seed shadows built (B295; `vd_terrain::forest::trees_in`'s clump, `pairs_g30far/clump_sheet.jpg`): Bullock et al. 2017's
kernels clump the wind-seeded pines and spruces only mildly (the savanna at 63° S, canopy 0.16: slightly more distinct groups and
gaps), beech and oak strongly, and leave the closed forests even (the core at 75° S). The owner: **"Young trees round parents
(Recommended)"** — the next lawful layer: the understorey and the saplings gathered round the drawn canopy trees by the
juveniles' own measured clustering (Wiegand et al. 2007, Barot et al. 1999), the stand's density kept; groves at margins and in
savannas; benched with renders.

## B297 — THE CANOPY BY THE WATER AND THE CLUMPS ADOPTED; COMMIT (2026-11-27)

The young trees round their parents built (B296; `vd_terrain::forest::trees_in`'s three passes — the hashed parents over two
margins, the drawn canopy trees over one, the trees beneath by the drawn canopy trees' shadows — `tree_layered` one uniform draw
for the canopy and the trees beneath). The close views (`pairs_g30far/clump_close_sheet.jpg`: the savanna from 40 m and on foot,
a woodland of canopy 0.49 from 132 m): groups of trees with glades between in place of the even scatter, the mean density kept.
The owner: **"Adopt and commit (Recommended)"** — Walter's two layers set the plants, the floor and the trees' share by default
(`vd_client::ecotone::canopy_on`, beside the rock's placing of B256; `VD_CANOPY=0` the run's control), the seed shadows and the
young trees round their parents by default (`VD_TREE_CLUMP=0` the control); one local commit; then the drawing (T1's shadow cost,
the LODs, the far forest look).

## B298 — T1 DONE; COMMIT; T2 NEXT (2026-11-27)

The settle cost of B297 profiled and cut (the run-on planes shared, each node's input kept, the caches' values at their buckets'
centres: the beech stand 216 → 132 s, the control 107 s). On the owner's question about levels of detail ("does it make sense …
more aggressive division … different LODs for objects and vegetation, but keep old rungs for terrain?") the answer given: the
terrain's rungs stay (they hand over by the pixel and cost a few ms), the objects take their own three bands — the packs' meshes
near by their own switch points, a density handover in the middle, the canopy term in the ground's rungs far — and the owner:
**"Roger that, please proceed"**. T1b–T1c built (the tiles on the workers, the cascades' slices, the packs' own switch points,
the try's entities retired) and a defect since T1a cured (the bark never drawn: Bevy 0.20 draws the opaque deferred phase only
round mesh items). The sheet `pairs_g30far/t1_sheet.jpg`; the owner: **"Commit, then T2 (Recommended)"** — one local commit;
THEN T2: the density handover (each tree dropped by its own hash across a measured band while the canopy term draws the rest of
the stand's cover) and the canopy term, with §4.5's near-only foliage shadows.

## B299 — THE FAR FOREST'S FIRST LOOK; THE CROWNS' PATTERN NEXT (2026-11-27)

T2a–T2d built (the canopy word, the crowns' bake from the packs' own meshes, the ground's canopy term, the density handover):
the forest runs on to the horizon, the trees' hard edge at 400 m gone, 7–8 ms of GPU saved at the stands; the far canopy an
even olive blanket from 132 m, darker than the near meshes (`pairs_g30far/t2_sheet.jpg`). The owner: **"Crown pattern next
(Recommended)"** — one local commit; THEN THE LAW'S OWN PLACED CROWNS SPLATTED into the ground past the trees (their crowns and
gaps out to 1–2 km, §4.3), THEN the near and far tones matched.

## B300 — THE LAW'S OWN CROWNS PAST THE MESHES; THE TREES INTO THE WINDOW (2026-11-27)

T2f built: each tile's crowns rasterised on its worker (shells, keep draw, species), a view march through them in the ground's
fragment (porous crowns by the bake's opacity, their spheres' light, the sun through them), the far forest one forest with the
near meshes to ~1.5 km, then the canopy's mean (`pairs_g30far/t2f_sheet.jpg`; +6.5 ms GPU at the woodland). The owner:
**"Commit; trees in window (Recommended)"** — one local commit; THEN THE TREES PART OF THE WINDOW'S DEFAULT VIEW (their folder
found as the ground's textures are), the owner's own flight through the forests; the cost and the near/far tone tuned from it.


## B301 — THE FOREST FROM ORBIT TO THE GROUND AS ONE VIEW; THE VERY TREES ONLY; CROWN IMPOSTORS; HOLM OAK BY BEECH (2026-11-27)

The owner on the descent (orbit → 150 m): "We should see canopies green from the orbit, and of course no circles when we are
descended"; then "Now just Color for far view is not good enough, as doesn't look believable". Measured layer by layer and cured
(the forest design §11, the status file): the canopy's plants on every rung, the layer's joint gap (Nilson; Kuusk's hot spot),
the meshes at the law's crown width, the pattern's crowns their opaque equivalents, the leaves at their law colours (`nm/trees/
glb3`), the seen floor's sky by the joint gap, the mean's crowns by their spheres. The owner's answers:
1. **"Fold the law's structure (Recommended)"** — the far forest carries the law's own structure at every distance.
2. **"Opacity by leaf-area law (Recommended)"** — a crown's opacity from above `1 − (1 − c)^{1/c}` (Cai's green share held in the
   crowns); the meshes' foliage thickened to it (an inner copy of their own foliage, turned by the golden angle), the pattern and
   the mean at the same opacity (+10 ms GPU at the core stand 150 m).
3. **The holm oak: "Can you check if we have it in our unity nature packs?"** — none of the owned packs holds an evergreen oak
   (NatureManufacture: beech, black cherry, poplar, the dry oak; the Jungle pack: tropical trees, palms) — then **"Beech meshes
   (Recommended)"**: the holm-oak stands drawn with the beeches until an evergreen oak is bought; the law still sizes each tree.
4. **"No, the very trees only"** — past the pattern's reach the far band draws the law's VERY trees, never their statistics: the
   placement made ~10 times faster first (0.68 s a 256 m tile today) and the real crowns extended farther; past them the smooth
   mean stays.
5. **"Bake crown impostors (Recommended)"** — each variant's crown seen from above (albedo, normals, opacity) baked from the
   packs' meshes and mapped onto every crown the pattern draws (the raster carrying each crown's centre).

## B302 — THE FOREST FROM ORBIT BY LAW; THE FAR RING SEAMLESS BY THE PIXEL; THE MEASURED LEAVES (2026-11-28)

Measured straight down from 400, 60 and 15 km (the status file): the land blue-grey; with the air off the forest olive-khaki
(linear R/G 1.0) — the sunlit litter in the law's 16 % of gaps (this stand's canopy share 0.84, warm-temperate beech and holm
oak) a third of its green and nearly half its red, the crowns at R/G 0.86; the tone curves change nothing; Earth's closed forests
read ~0.75 in Rec.709 (0.5–0.6 is MODIS's narrow bands). From 15 km the far ring stood as a 16 km speckled square. The owner:
1. **"Cure by law first (Recommended)"** — the forest's colour from orbit by its laws, never a look applied over them.
2. **The far ring from high up: "I want a believable view but yet performant. Believable means that when I look there it looks
   like real. But at the same time I don't want to have seams or build something only earth specific, as there will be a lot of
   planets"** — built as one rule for every body: the far tiles carry their levels, the very trees' clumps fade into the law's
   share as a pixel's short side grows from one far texel to three, and by ground distance at 7–8 km; no disc at normal contrast.
3. **"Adopt measured leaves (Recommended)"** — the broad-leaved forest's leaves by PROSPECT-5 at the ANGERS dataset's mean (Feret
   et al. 2008) and the conifers' by measured Norway spruce needles (Hovi et al. 2022, Lukeš & Homolová's data, CC BY 4.0), each
   with its transmittance BY BAND (amends B220's USGS splib07a means for these two life forms; the conifers' mean held glaucous
   blue spruce); the crowns, the leaf textures and the impostors baked again; renders before and after.

## B303 — THE FAR FOREST LIT BY ITS OWN LAW; THE SEAMS IT SHOWS CURED NEXT (2026-11-28)

The floor under the trunks (B302's next by law) found the light pass dropping the surface's own sunlit share whenever the sun's
shadow maps are off (the eye past the shadows' reach: 15 km, orbit) — the far forest drew fully sunlit, ~2.7× too bright, and
the canopy term's light popped in at the shadows' reach. Cured in the vendored light pass (the factor applies whether or not the
maps are on) with the term's colour by its parts' light; the near views unchanged, the far forest darker (Earth's canopies'
reflectance), the air's blue ruling it from high up. The owner: **"Keep it, cure seams next (Recommended)"** —
1. THE CURE STAYS (the law, and no pop at the shadows' reach).
2. NEXT THE TWO SEAMS IT SHOWS: the straight edge while the far ring fills (the very trees' cover under the law's share) and the
   pink 8 km blocks (the canopy word nought in node squares); then the remaining olive (the litter's brightness between the
   crowns, the bark in the crowns, the air's strength from high up).

## B304 — THE FOREST'S WIND NEXT (2026-11-28)

After B303's seams (the nadir line cured, the far ring's fold, a water node's land, the plants on the far copies; the pink 8 km
blocks measured as lawful bare high plateau whose outline is the 8 km world's level plateau, registered), the owner: **"Commit, then
forest wind (Recommended)"** — one local commit; NEXT the forest design's T3, THE WIND: each tree's first bending mode under the
climate record's wind (Moore & Maguire 2004, read at source first), the leaves by the packs' own weights; then T4 (species and
sizes, snags, saplings, snow on the crowns). The far forest's olive and the plateau margins stay registered.


## B305 — THE WIND IN THE TREES; THE CARDS MOVE WITH THEIR BRANCH (2026-11-28)

T3 built (client only, look only; the status file's B304 entry and the forest design §12): each tree's first bending mode by Moore
& Maguire 2004 (`f = 0.0766 + 3.1219·DBH/H²`, pines their own), its crown's drag on a tapered cantilever with the crown's
streamlining (Mayhead 1973), Davenport's response to the canopy's gusts, the season's climate wind taken to the crowns' tops by
Raupach 1994's profile, the air's density from the charter; the packs' wind weights NOT read (each pack its own convention) — one
rule for every tree. On the first clips (the crowns' wind held at 6 m/s at the sunlit 73° S edge, 25 m and 2 m; the law's own
1.5 m/s there leaves the trees nearly still) the owner: **"The motion of the whole tree is ok, but leaves are too fast and bad"**
— the foliage cards carried a single leaf's 6–8 Hz flutter (a card is a twig's cluster: the whole card shook) and the branches a
phase hashed by 1.5 m cells (cards tore at a cell's edge). THE CURE: THE CARDS MOVE WITH THEIR BRANCH — one smooth phase a branch
from its azimuth and height, at the stem's own frequency × 1.3 (Spatz et al. 2007's multiple resonance); a leaf's own flutter
waits for foliage with a pivot per leaf. On the new clips the owner: **"Good, commit (Recommended)"** — one local commit; NEXT T4
(species and sizes, snags, saplings, snow on the crowns). The cost: +1.0 ms at 2 m, +3.5 ms at 25 m; the near forest's own frame
(~95–105 ms GPU at those stands, the prepass ~90 ms) registered.

## B306 — THE TROPICAL FOREST DRAWN; NEXT THE FAR CROWNS' TONE (2026-11-28)

T4 begun with the forest the census drew as nothing (the tropical stands): LPJ-GUESS `global.ins`' TrBE and TrIBE read at source
(`forest_sources.md` §10) as the law's `TropicalEvergreen` and `TropicalPioneer` (the coldest season ≥ 15.5 °C their one gate; the
tolerant and intolerant shade groups; Jucker's tropical row; Bullock's vertebrate seed shadow; TrBR a named gap), drawn with the
owner's SeedMesh Jungle pack (thirteen broad-leaved trees at their Unity import scale, the leaves at the measured law colour, the
crowns' bake and impostors on the converted geometry — `nm/trees/glb5` the default library). On the way: the trees stand on the
dry share of the finest water held (as the plants), the sea's datum only where none is held — a dry tropical plain 4 m under the
datum had stood bare; the bark's base colour from its own texture family (the jungle trunks had drawn salmon-pink). The home
planet's tropics are cool (16–17 °C coldest season) and the trees' water small: an open woodland by law. On the pictures the owner:
**"Commit, then far crowns' tone (Recommended)"** — one local commit; NEXT the law's far crowns read as lit crowns like the meshes
(today faint, their shadows dark: B298/B299's registered near/far tone), then the rest of T4.

## B307 — THE TROPICS ARE SAVANNA BY THE CLIMATE; THE TROPICAL STEMS NEXT (2026-11-28)

The owner on the tropical woodland: **"Isn't the tropical forest way more concentrated, and it's way more of them?"** — MEASURED
(the canopy law's parts at the plain, `VD_DEBUG_CANOPY`): rain 527 mm a year against a demand of 901 mm, the green share 0.79 but
the trees' deep root zone dry (Walter's split: the topsoil takes it all), the trees' share 5–17 %; the wettest tropical stands in
the sun's window lack 336 mm a year (6–7 % canopy over their tiles; the denser patches where water gathers). A savanna by the
climate's own law; a rainforest needs ~1 800 mm and more — on a wetter body the same law closes the canopy. One law still
Earth-boreal: the trees beneath each canopy tree follow Fraver's boreal spruce (mortality 0.6 %/yr, growth 0.111 cm/yr). The owner:
**"Accept, tropical stems next (Recommended)"** — the savanna stands; NEXT the tropical stand structure researched at source and
benched (published tropical plot mortality and growth), then the far crowns' tone, then T4's rest.

## B308 — THE TROPICAL STEMS BY THE SAVANNA WOODLANDS' DEMOGRAPHY; NEXT THE FAR CROWNS' TONE (2026-11-28)

The tropical stand structure read at source (`forest_sources.md` §11): the law's steady curve `k = m/g` is the published
demographic equilibrium (Kohyama 2003, Muller-Landau et al. 2006 — the exponential best supported at open dry sites); the tropical
zone takes the savanna woodlands' mortality 2.0 %/yr (Salimo et al. 2025) over growth 0.17 cm/yr (Libanda 2021): k 0.118/cm
against Fraver's boreal 0.054 — at 70 % cover 190 stems/ha ≥ 10 cm and 8.8 m²/ha against miombo's 204 and 8.7; the renders 1 943
→ 2 812 and 4 427 → 6 136 trees at the two tropical views. The closed wet forest's Weibull, the pioneers' gap recruitment and a
tropical snag time named gaps. The owner: **"Adopt, commit, far crowns next (Recommended)"** — one local commit; NEXT the far
crowns' tone (faint crowns over dark shadows past the meshes), then T4's rest.

## B309 — THE FAR TREES AS THEMSELVES WHERE THEY STAND ALONE; THE FAR SHADOWS WALKED (2026-11-29)

The far crowns' shadows (the law's crown pattern past the meshes) were stamped copies: the march toward the star started at the
ground in 4 m steps, the crowns' heights sank at their filtered edges, and sampling stepped over a savanna's 1.5–2 m opaque crowns.
CURED: the march through the crown layer alone (the ring's lowest base to its tallest top), cell by cell (a 2-D walk; an empty cell
one read, a crowned cell sampled by the ray's crossing), each crown shading once (its cells' word), the heights premultiplied by
cover — nothing on a closed forest, ~+5–7 ms on the open savanna. On the pictures the owner: **"Far crowns still bad. The problem is
that if those are single trees, it's immediately visible that there is no trunk, and that there are no leaves. That approach works
only when the forest is very dense"** → **"Real trees farther only"** (no billboards). BUILT: in the Boolean crown field the cover
law tiles, a crown overlaps none with the probability `(1 − c)⁴` (a 7 % savanna 75 %, a 70 % canopy under 1 %) — those trees are
drawn as themselves to the pattern's reach (2.5 km, faded with the pattern over its last 15 %), the pattern keeping the merged
crowns; a tree under 3 px of the reference view the canopy term's; far trees batched by their tile; a lean tile keeps only its
standing-alone trees. The savanna view's GPU ~40 → 59 ms, a closed forest about unchanged. The owner: **"Adopt, 3 px cull, commit
(Recommended)"** — one local commit; NEXT the rest of T4 (snow on the crowns, saplings and dwarf pines, beech snags).

## B310 — T4's REST REGISTERED; STEP 3 MOVES TO GRASS AND VEGETATION (2026-11-29)

T4's remaining items each need something first: snow on the crowns needs the seasonal lying snow (the weather step's WP5; the
perennial snow line stands above the treeline by definition); the dwarf pines have their law (`europe.ins`' BES shrub, read in
`forest_sources.md` §8.3: Tc ≤ −1 °C, GDD5 ≥ 200, `k_allom2` 5, 3 m² crowns) but need a shrub layer above where trees stop; the
saplings under 5 cm need LPJ-GUESS's establishment and survival read at source; a dead beech for its snags is missing from the
owner's packs. The owner: **"Move on to grass and vegetation"** — the four registered (D-TERRAIN, the status file); STEP 3's last
part NEXT: grass and the other ground vegetation by law (B178 Q6 "grass as art clumps"; B234 flowers out until a law).

## B311 — THE GRASS: QUALITY FIRST, TAKE WHAT IS USEFUL; CARDS TOO; TO 3 PX (2026-11-29)

**Context.** The grass design (`docs/investigation/2026-11-29/grass_by_law_design.md`, revision 2 after a review of 7 blocking
findings) and a first try on the savanna (the law's ~12 clumps m⁻² of 0.6 m grass; a hard line at the reach, the near darker than
the far, the far bare). The study of `bevy_grass` 0.20.6's source: it draws only its own generated blades (no mesh clumps, no alpha
test), its far colour a measured ×0.5, its wind a 0–1 knob.

**Ruling.** (1) The owner: **"Only if it will be useful, we can take parts or full port if we need. We need to have a fully
believable view and experience. Also for the far view. In the close view it also should be very believable. In real nature
different types of grass and vegetation are blended, and there is no strict line from where it starts"** — THE MACHINERY BY
USEFULNESS (amends B178 Q6's "ported"): bevy_grass's useful pieces (the fixed rank, the per-clump level dither, the bend's previous
step) in our own pass, a full port only if needed; THE KINDS BLENDED (every grass kind the law allows mixed by each clump's own
draw, never one kind a place) and NO STRICT LINE (every grass edge the fields' own fade, near and far). (2) **"Cards too"**: the
packs' `_cross` and single-card grasses drawn with the 3-D clumps (V10 does not cover them). (3) **"To 3 px, as the trees"**: the
clumps to their 3 px distance (~145 m for 0.5 m grass), the grass term beyond. (4) The wind's calibration, herbs under the trees and
the tropical grass: **"Discuss one by one"**.
One by one: **the wind — "Alfalfa"** (Py et al. 2006 and Dupont et al. 2010 at source: f₀ 1.05 Hz at 0.69 m, modal mass 4.6 g,
stiffness 0.17 N/m, the honami's phase speed 1.4 U_h, 2.0 U_h at the lowest wind; one calibration body); **under the trees —
"Research a light law first"** (a published law of the understorey's grass and herb cover by the light the crowns pass, benched
with renders at a forest edge before anything is drawn under the crowns); **the tropical grass — "Find and buy one now"** (a
savanna or tall tussock grass searched in the stores, the options shown before the purchase).
The store search (no game asset names a savanna species; the candidates shown with their previews: Fab's €9 dry tussocks, a 2017
photogrammetry pack, an Unreal-only photogrammetry savanna at €174, Maxtree's 20 named species at $114–175, twelve of them C4
grasses), then the owner: **"It's too expensive. Can we start with something cheaper and then switch to that when we have the great
technological base?"** — THE TECHNICAL BASE FIRST WITH THE OWNED PACKS (Meadow, Mountain; their cards too), the named species bought
later onto the same base (Maxtree's C3/C4 species the candidate: the law would choose each species by climate).

## B312 — THE GRASS'S FOLD WORKS; CLUMPS TO 12 PX; THE BAKE NEXT (2026-11-29)

**Context.** The grass base after the review: each clump's keep and level tested on the GPU every frame against one curve, the
clumps cut per clump by their fixed rank on the CPU, the ground's sixth material word (the grass's share and the open green,
client-built, nothing crosses) and THE FOLD — the ground draws `q/g·(1 − (1 − g)^((1 − k)/μ))` of the sward, so the clumps hand
over to it with no line. The pictures at the savanna stand (walker's eye): the hard line gone. MEASURED (GPU, this M4; no grass
47.6 ms): clumps to 3 px +53 ms (2.95 M clumps to 316 m: the law gives 1.1 m grass at ~16 clumps m⁻² there), 6 px +31 ms (0.94 M),
12 px +14 ms (0.23 M). The clumps read darker than the ground's far grass (a tone step).

**Ruling** (the owner: **"12 px now, bake next (Recommended)"**): the clumps to their 12 px distance (amends B311's "to 3 px");
NEXT the grass term's bake — the far grass's colour and gap by view and sun from the clumps' own look, as the trees' crowns are
baked — so no tone step shows; the GPU compute culling only if a later reach needs it.

## B313 — THE GRASS'S TONE: TRANSLUCENT BLADES BY LAW, THEN THE BAKE IN OUR OWN ENGINE (2026-11-29)

**Context.** B312's bake built (`grass_bake.py`: the library's clumps as a sward at the law, Cycles direct light only, the seen
blades' colour and cover, their sky and direct light by view and sun, the seen soil's; the ground's grass term reads it as the trees'
canopy term reads the crowns' bake). The far grass turned olive but read ~10 % brighter and warmer than the clumps it continues —
Cycles lights the thin cards more than the engine draws them; the engine's shadow map is not the cause (grass shadows off: +2
levels).

**Ruling** (the owner: **"Both"**): (1) THE BLADES TRANSLUCENT BY LAW — the leaves' measured transmittance over their reflectance
by band (B302's PROSPECT-5 at ANGERS' mean, `vd_client::substance::LEAF_TRANSMITTANCE`) in the clumps' shading, the light through a
blade that real grass has and the clumps lack; then (2) THE BAKE IN OUR OWN ENGINE — the clumps' look measured as the game draws
them, so the far grass is exactly the near clumps' fold (B227).

## B314 — THE FAR GRASS MEASURED IN THE GAME (2026-11-29)

**Context.** B313 built: the blades pass the measured leaf's light (the grass a lively yellow-green under a low sun); the bake by
the engine's own shading rules (Lambert and the leaf's transmittance for the sun, the sky by the blade's normal and the art's
occlusion, Cycles for coverage and the sun's shadows); the term's sward spread over the whole cover at the clumps' own leaf area.
MEASURED: the far grass still ~25 % darker and browner than the clumps the engine draws (the bake reads the textures' dry blades and
seed heads at full detail, the engine shows the clumps greener at 10–80 m).

**Ruling** (the owner: **"Measure in the game (Recommended)"**): THE FAR GRASS IS THE CLUMPS' FOLD AS THE GAME DRAWS THEM — the ratio of
the clumps' drawn colour to the term's, read in the game where the clumps stand whole (the same pose rendered with them and with the
term alone), by view zenith and the sun's side and height, written into the term's table; a measurement of the drawn picture
(B227), never a knob.
MEASURED and BUILT (`grass_fold.txt` beside the bake, `measure_fold.py`): nine poses at the savanna stand (1.7 m to straight down,
the sun behind and facing), each with the clumps and with the term alone, the star 23–24° up — the clumps over the term 1.4–2.0 in
red and green with the sun behind, 0.3–0.5 facing it (the bake overstated the light through the blades against the sun); the term's
paint multiplied by the ratio at the view's zenith and the sun's side; the far rungs' texels (the far fold's shares, no open green)
fold their sward by its own share; the sward matte over its seen blades (the ground's sheen into the sun had stood at 116 levels
beside the clumps' 82–92; now 88). The far grass within a few levels of the clumps at every view; GPU +16 ms at the walker's view.
The owner: **"Commit, then season colours (Recommended)"** — one local commit; NEXT the green/straw season by law on both the clumps
and the far grass, then the wind's travelling gusts (alfalfa), then the flicker gate and more measured sun heights.

## B315 — THE GRASS'S SEASONS BY LAW; THE WIND NEXT (2026-11-29)

**Context.** B314 committed (`b1f748f9`). THE SEASON BUILT: `vd_terrain::substance::ecotone::grass_green_seasons` — LPJ-GUESS 3.0's
grass phenology read at source (`grass_sources.md` §4): a season is green once its warmth passes 100 degree-days over 5 °C since
the last colder season and while the topsoil's Manabe bucket meets the demand (`wscal = min(1, 5 mm d⁻¹·θ/PET_day) ≥ 0.35`), each
place at its own air (the finest ground's height, the nodes' lapse) — its bits in the ground's sixth word and on each clump; the
season read off the drawn sky (`try_trees::season_place`, the crowns' table and the trees' pass uniform); out of season the
blades' green texels (the law tool's soft weight) take THE MEASURED DRY GRASS — `straw_fold.py`: USGS splib07a's Grass_Golden_Dry
GDS480 and the meadow's dry grass NPV CA01-TACA-1 over Lawn_Grass GDS91, folded as the law colours (the fold reproduces the lawn's
0.060, 0.081, 0.028), the ratio 3.81 / 1.91 / 2.44 by band — the far grass's blades the same at the library's green texel share
(0.525). The savanna stand green in 15 of its 16 seasons; held at its dry season (`VD_GRASS_SEASON`, a bench's hold) the clumps and
the far ground turn golden together.

**Ruling** (the owner: **"Commit, then the wind (Recommended)"**): one local commit; NEXT the grass's wind — travelling gusts by
alfalfa's measured numbers (B311) — then the flicker gate (hashed alpha) and more measured sun heights for the fold.

## B316 — THE GRASS'S WIND: THE HONAMI (2026-11-29)

**Context.** B315 committed (`0dd06ea4`). THE HONAMI BUILT (the grass design §3.7, G2): ONE GUST FIELD for the grass, carried
downwind — a 3D value noise in the body's axes (no chart, no tile's edge), its DRIFT the integral of `c = 1.4 U_h` along the wind
under the eye (Dupont et al. 2010 [S]; f64, continuous through any change of the wind; the wind followed over three of the grass's
periods), read at two octave bands round the cell `λ/3.24` (`λ = c/f₀`; the noise's premultiplied spectrum MEASURED to peak at
3.24 cells, its RMS 0.400, `gust_noise_measure.py`), each tile's place in the field taken modulo the hash's period in f64; a place
sees the gusts pass at the grass's own frequency, THE ONE CALIBRATION BODY ALFALFA (B311: f₀ 1.05 Hz, Py et al. 2006 [S]; the
cereals' 1.37 Hz interim retired); the clump's lean `κ·u²·(u/U₀)^V·(1 + (2 + V)·I_u·G)` (Davenport's linear gust factor, the
trees' rule) with the field `G` at its foot; THE BEND TURNS THE BLADES (normal and tangent by the mode's slope `1.5·top·√(z/H)/H`:
the gusts seen as the leaves' light passing); THE GRASS'S OWN WIND (FAO-56 Box 4 [S, read 2026-11-29]: `d = ⅔h`, `z_om = 0.123h`,
neutral; `σ_u/U_h` = 1.8·κ/ln((h − d)/z_om) = 0.74), in place of the trees' canopy profile at a 2 m crown. Read at source: Dupont's
"0.1 m at about 10 m s⁻¹" is a strong gust's instantaneous wind at the stem top (U_h 3.9 m/s), Py's under ~9 m/s at the top — so
the lean law stands and the planet's calm savanna (~0.4 m/s at the grass tops) barely stirs, by the law. MEASURED: +3.6 ms GPU at
the savanna walker (+4.8, +2.5 over two pairs, ±1.6), all in the geometry pass. A bench's hold `VD_GRASS_WIND_MS` (the grass tops'
wind). The clips: walker and walker facing the sun (before | after), 20 m, the natural wind, at 4 m/s held (Dupont's Case 4).
REGISTERED: each client's own drift (two screens' gusts differ; look only); the noise's lattice axes are the body's; the
linearised gust (the quadratic's mean `1 + I_u²` and its sweeps' peaks left out, as the trees').

**Ruling** (the owner: **"Adopt, commit, flicker next (Recommended)"**): the honami the default; one local commit; NEXT the flicker
gate (hashed alpha on the blades, B27), then more measured sun heights for the far grass's fold.

## B317 — THE GRASS'S FLICKER MEASURED; TODAY'S CUT KEPT (2026-11-29)

**Context.** B316 committed (`95c4cb6c`). THE FLICKER GATE on the grass (B27; the review's B6): the savanna walker's still stand
(the eye still, the grass and trees' wind held at nought), 142 consecutive frames read a pixel's step a frame (`still_flicker.py`,
G-FLICKER's measure) and by the eye's rule with the identity mapping (`examples/still_eye.rs`, new). MEASURED (the near grass, rows
under half the picture): TODAY'S 0.5 CUT on the coverage-keeping mips 99.30 % of the steps within one level, 99.71 % within two,
p99.9 5 levels, 0.50 % of the pixels past two levels in a tenth of the frames (20 m up: 99.62 / 99.88 %; the trees' crowns in the same
frames 99.53 / 99.84 %); WYMAN & McGUIRE 2017's HASHED ALPHA (plain box-filtered alpha mips, `glb3`) WORSE, 98.98 / 99.58 % (20 m:
99.29 / 99.72 %) — the reconstruction's jitter carries a still pixel across the pixel-sized hash cells; THE SAME HASH TURNED EACH
FRAME far worse, 95.28 / 96.78 % (the rectification refuses the history); THE GRASS'S SHADOWS no part (99.33 / 99.72 % without
them); the pass reads its textures at the PLAIN MIP (the reconstruction's −1.58 bias never reaches it: bias nought reads the same);
ONE MIP COARSER steadies them, 99.57 / 99.82 %, 0.33 %, at the price of softer blades. The specks are isolated pixels on thin blades
and pale flower heads (80 % of the eye rule's seen patches under three pixels), the reconstruction's own on cut-out foliage. A 1:1
still clip of today's against the coarser mip shown.

**Ruling** (the owner: **"Keep today's, move on (Recommended)"**): TODAY'S CUT STAYS (the sharper blades); the residual specks
REGISTERED as the reconstruction's own on cut-out foliage; the hashed alpha and the bias benches removed (their patches archived);
`examples/still_eye.rs` kept as the still stand's eye tool; NEXT more measured sun heights for the far grass's fold.

## B318 — THE FAR GRASS'S FOLD HOLDS AT A LOW SUN; THE SHRUBS NEXT (2026-11-30)

**Context.** B314's fold (the clumps' drawn colour over the grass term's, by view zenith and the sun's side) was measured at one
stand under a 23–24° star. A SECOND SUN HEIGHT MEASURED: a savanna stand at 10–13° (node 5233974, lat 3.3°, lon −112.0°; found by
`sun_stand_search`, its ground read by a probe), B314's nine poses (`poses_grass4.txt`, 1762–1770), each captured with the clumps and
with the term alone (`measure_fold2.py`, clumps whole nearer than 30 m): with the 24° table applied the clumps over the term read
0.91–1.06 (behind the sun 0.91 straight down, 0.99–1.06 elsewhere; facing it 0.97–1.02) — THE TABLE HOLDS AT A LOW SUN; no sun-height
axis is warranted by it. The high-sun side (~36–40°) UNMEASURED: its candidate from the 18 November world file stood in the sea on
the moved world (the probe), and the current world is read only with the cluster down (registered).

**Ruling** (the owner: **"Commit, then the shrubs (Recommended)"**): one local commit (B317, `examples/still_eye.rs`, this reading);
NEXT the rest of Step 3's ground vegetation — the tundra and alpine shrubs and the dwarf pines at the treeline by law (CAVM, G3),
then the herbs under trees once the light law's constant is chosen.

## B319 — THE SHRUBS ABOVE THE TREELINE BY LAW (2026-11-30)

**Context.** B318's next: the shrub law researched at source (`docs/investigation/2026-11-30/shrub_sources.md`: CAVM's subzones,
Walker et al. 2005; BIOME4's tundra rule; LPJ-GUESS's arctic shrub types; Pinus mugo; Sturm's and Hadley & Smith's snow; NOT FOUND
a shrub-cover law, a krummholz height law, a fitted snow-height law, a placement pattern) and designed
(`shrubs_by_law_design.md`): WHERE by BIOME4's rule at each cell's own air (GDD0 ≥ 50, warmest month < 15 °C, snowpack ≥ 15 mm),
WHICH FORM by its GDD0 classes (prostrate < 200, dwarf 200–500, shrub ≥ 500) and LPJ-GUESS's tall/low split; the Mountain pack's
twelve dwarf pines imported (`nm/shrubs/glb1`, 0.85–2.6 m, the Asset Store EULA, the notices read). The home planet's tundra is
alpine (the look stands at 4 800 and 5 507 m on tropical mountains).

**Ruling** (four answers): Q1 THE CANOPY LAW CONTINUES (Walter's woody cover past the treeline, the woody plant a shrub: no line);
Q2 CAVM'S HEIGHTS + THE SNOW BOUND (a named interim); Q3 WILLOWS ON WET GROUND, DWARF PINES ON THE DRAINED; Q4 THE SHRUBS UNDER 40 cm
AS MESHES — "Find and buy small shrubs": searched and priced first, bought on the owner's word.

## B320 — THE SHRUB LAW BUILT; WHERE THE SNOW BOUND APPLIES RESEARCHED FIRST (2026-11-30)

**Context.** B319's law BUILT (uncommitted): `vd_terrain::substance::shrub` (BIOME4's tundra rule, its GDD0 forms; CAVM's heights by
the summer warmth index; the snowpack by the seasons; the snow bound), `vd_terrain::forest` (`Species::DwarfPine`, `Species::Willow`,
`Zone::Shrub`, `shrub_stand` — LPJ-GUESS's crown areas, the Boolean tiling; the shrubs' own 1 m point level), the client's ecotone
(the woody share past the years a tree stands; each node's alpine belt sought up its relief; each point's share, height and kind by
its own air and water) and the trees' tiles' shrub pass. MEASURED (`VD_DEBUG_SHRUB`): THE HOME PLANET DRAWS ALMOST NO SHRUB — its
tropical alpine plateau (~4 800 m, seasons +0.6 to +7 °C) holds no winter snowpack, so BIOME4 names the cushion-forb tundra (no
shrub, by its rule); where snow lies it is thin (58–102 mm of water) under mild winters (coldest season −0.5 to −1 °C), and the snow
bound caps every shrub at 0.10–0.17 m (the conifer look stands' belts: GDD0 2 260–2 470, SWI 74–81).

**Ruling** (the owner: **"Research where the bound applies (Recommended)"**): find at source when shoots above the snow die (winter
desiccation, frost below hardiness, wind; a climatic threshold) and bound only there; research the TROPICAL ALPINE (páramo) shrub belt
BIOME4 leaves out; bench, then renders.

## B321 — WHERE THE SNOW BOUND APPLIES; THE PÁRAMO'S SHRUBS; THE FAR BAND NEXT (2026-11-30)

**Context.** B320's research (`shrub_sources.md` §6): the bound's sites are long, cold, windy winters (frost drought, blowing ice;
Hadley & Smith 1986, Wooldridge et al. 1996, Scott et al. 1993, Delapierre et al. 2024), no temperature threshold published; the
snowpack's water 25–29 % of its depth (Scott); tropical treelines hold no snow season, gentle winds, the cold at the ground; BIOME4
has no tropical alpine class; the páramo's zonation by the mean annual air (Morales et al. 2007 via Hofstede et al. 2014).

**Rulings** (the owner: "Frozen-season test (Recommended)"; "Yes, the páramo zonation (Recommended)"): THE SNOW BOUND ONLY WHERE A
SEASON FREEZES (and BIOME4's snowpack lies), its depth at Scott's measured 27 % (`substance::shrub::SNOW_WATER_SHARE`); WHERE NONE
FREEZES THE PÁRAMO'S ZONATION (`PARAMO_TOPS`: 0.05 / 0.30 / 1.0 / 2.0 m at 0 / 3 / 6 / 9 °C of mean annual air, linear between, to
the treeline's 2 m with the trees' share; a NAMED Andean calibration), under BIOME4's warmest-month bound (`shrubs_of`). BUILT: the
home planet's 4 800 m plateau (4.6–4.9 °C) stands páramo willows 0.67–0.73 m (its run-on water passes its demand); the shrubs join
the ground's canopy share (no line where their meshes end). FOUND: from 300 m the crowns' pattern band draws the willows' see-through
crowns (opaque share 0.11–0.29) far thinner than their law cover — brown near, dark far; the frame on foot 43 → 74 ms.

**Ruling** (the owner: "Fix the far band, keep the law's cover (Recommended)"): the crowns' pattern and the far term carry the shrubs
at their law cover consistently (their crowns by their own opacity); the cover stays the canopy law's (B319 Q1); the cost measured;
renders again.

## B322 — THE SHRUBS' OWN BAND; ADOPTED (2026-11-30)

**Context.** B321's far band FIXED: THE SHRUBS' OWN BAND — each shrub's mesh thinned by its own draw from 0.4 of its three-pixel
distance to it (`try_trees::shrub_keep`), the ground's canopy term drawing the cover the dropped ones leave over the same band (a
shrub texel: the canopy word's code 5 and its shrubs' height in the trunk slot, `vd_client::ecotone::SHRUB_CODE`;
`ladder_fade.wesl`'s shrub band, a test holding the curve one), in THE SHRUBS' OWN CROWN KIND (`crowns.txt`'s seventh, `shrub`,
folded from the willows' bake: opaque share 0.19 from above to 0.40 at 80°); the shrubs out of the crowns' rasters, the far ring and
the far tiles (each job states whether its tile is within the meshes' reach). The willows' library: `nm/trees/glb6` = glb5 + the
Meadow pack's four grey willows (their leaves at the broad-leaf law colour; their FBX's stray scale animation removed; crowns,
impostors and switches baked). MEASURED (the 4 800 m plateau): from 300 m one even shrubland, no band, no discs; on foot no line; the
frame 37.5 ms on foot (74 before the band, 43 without shrubs), 31.5 ms from 300 m; the tiles' plants 7.5 M → 0.72 M.

**Ruling** (the owner: **"Adopt, commit, then the fold (Recommended)"**): glb6 the trees' default library, the shrubs on by default;
one local commit; NEXT the shrubs' measured fold (the meshes' tone matched into the ground, as the grass's B314) and their far
patchiness. REGISTERED: the small shrubs (< 0.4 m: the dwarf and prostrate forms) wait for the owner's Megascans download (Dwarf
Birch, Bilberry); the páramo cover is the canopy law's (B319 Q1) where its sources say scattered; the shrubs unclumped and unswayed
by their own law (the trees' sway applies).

## B323 — THE SHRUBS' FOLD MEASURED IN THE GAME; THE HERBS UNDER THE TREES NEXT (2026-11-30)

**Context.** B322 committed (`a63f3819`). THE SHRUBS' FOLD (as the grass's B314): the plateau's nine poses (`poses_grass5.txt`,
1772–1780, round the ground stand) captured with the shrubs' meshes and with the ground's term alone (`VD_SHRUB_TERM_ONLY=1`: the
crowns' head's z two, no shrub meshes, the term whole at every distance); `measure_fold2.py` (the shrubs whole nearer than 60 m): the
meshes over the term 1.93–2.41 straight down, 0.46–0.99 at grazing views (the term half as bright from above and too green at a
graze) — the ratio by the sun's side and view zenith in `glb6/shrub_fold.txt`, read into the crowns' table's tail
(`try_trees::SHRUB_FOLD_BASE`) and multiplying the shrub term (`ladder_fade.wesl`). A library without the shrubs' kind takes the
broad-leaf mean's rows (the trees' term never waits on it). The renders: on foot the green horizon band gone; from 300 m olive-brown.

**Ruling** (the owner: **"Commit, then herbs under trees (Recommended)"**): one local commit; NEXT the forest floor's herbs and grass by
the light the crowns pass (the researched compensation law, `grass_sources.md` §7; its constant chosen with the owner first).

## B324 — THE HERBS UNDER THE TREES: BOTH CONSTANTS BENCHED; GRASS CLUMPS AND THE FOREST PACK'S FERNS (2026-11-30)

**Context.** The researched form (`docs/investigation/2026-11-29/grass_sources.md` §7): the floor's herbs take what the crowns leave
of the place's light limit, `L_h = max(0, (L − f)/(1 − f))` (trees and herbs absorb at most `L` together, no line, a kink where the
crowns' transmittance reaches `T_c`), the drawn herb share `smoothmin_K(W_h, L_h)` with Walter's topsoil water. One constant open:
the light `T_c` where the herbs give out.

**Ruling** (the owner: **"Bench both at a forest edge (Recommended)"**; **"Grass clumps + Forest pack ferns (Recommended)"**):
(1) BOTH CONSTANTS RENDERED at a forest edge — Cai's own optimality (`T_c = 1 − L`, the place's own season) and LPJ-GUESS's daily
floor-light threshold (`parff_min` 1.0 MJ PAR m⁻² d⁻¹ over the day's PAR) — with Lieffers & Stadt's and Ellenberg's numbers as
readings; the owner chooses from the pictures. (2) The grass clumps continue under the crowns at the light law's share; the owner's
Forest pack's ferns (imported one by one, the licence read) for the forest herbs.

## B325 — LPJ-GUESS's FLOOR LIGHT FOR THE HERBS UNDER THE CROWNS; THE FERNS AS THE SHADE GUILD (2026-11-30)

**Context.** B324's bench (`docs/investigation/2026-11-29/grass_sources.md` §7, `docs/investigation/2026-11-30/herb_guilds.md`):
- THE LAW (`vd_terrain::substance::ecotone::herb_floor`): the herbs' share of the whole floor, under the crowns and between them,
  `smoothmin₁₀(W_h, max(0, 1 − T_c/T))` with `T = 1 − f` under the woody layer's green `f` (the trees', and past the treeline the
  shrubs' where their law stands them) and `W_h = (W − f)/(1 − f)` (Walter's split); the litter `c·(1 − h)`.
- THE TWO CONSTANTS: Cai's own `T_c = 1 − L` (0.15–0.19 at the edge's conifers, 0.32 in a short boreal season) and LPJ-GUESS 4.0's
  grass `parff_min` as photons, 4.6 mol m⁻² d⁻¹ — the threshold weighted by each season's own light (`lpj_floor_light`:
  `Σ min(PPFD_s, need) / Σ PPFD_s`; the first, unweighted mean let one dim season dominate and was corrected), 0.094–0.106 there.
- THE SHADE GUILD (no published grass/fern split; our own form on the compensation law, the research's Law A with its point 3,
  `grass_of_herbs`): the grass takes the floor's light first, to its own Ellenberg-L6 limit 20 % (*Avenella flexuosa*,
  *Calamagrostis arundinacea*; ForClim's `0.1·L − 0.4`, a NAMED Central-European calibration); the ferns the rest of the herb layer.
  The Forest pack's four ferns (0.27–0.50 m, the Asset Store EULA; the Unity Companion License covers only the pack's wind shaders)
  at the measured leaf colour (B302), `nm/grass/glb4` = glb2 + their rows tagged `fern`.
- THE RENDERS on foot (beech stand, conifer edge; today / Cai / LPJ-GUESS): today bare litter; Cai ferns in the shade, open litter
  between; LPJ-GUESS a fuller floor of ferns and grass. At the edge's 30–36 % light the herbs cover ~0.5 (Cai) and 0.68–0.74
  (LPJ-GUESS) of the floor; from 25–30 m over the crowns no change.

**Ruling** (the owner: **"The last one 3d column is way more believable, let's go for it"**): LPJ-GUESS's floor light THE DEFAULT
(`vd_client::ecotone::herb_light`; `VD_HERB_LIGHT=cai` the bench's other constant, `VD_HERB_LIGHT=off` today's control); the ferns
drawn as the herb layer's shade guild with the grass clumps (still the grass design's bench switch, `VD_GRASS`). REGISTERED: the ferns'
own heights (no fern height law), their water need (Ellenberg F 6–7: no published map to a soil-water share), ferns at a few per cent
in open wet land, the ferns in the far ground's grass term, the ferns on the grass's seasons; the cost re-measured.

## B326 — THE GRASS AND THE FERNS DRAWN BY DEFAULT; COMMIT; THE ROCKS BY LAW NEXT (2026-11-30)

**Context.** B325 built: LPJ-GUESS's floor light the default — the default's picture the bench column's (2.45 levels mean apart, two
runs of one setting 2.13), 12.5 levels from today's; THE COST at the conifer edge with the grass drawn, unpaced on the GPU clock,
two captures each: 126.3 ms against 114.9 ms (+11.4 ms; the depth prepass carries the edge's whole cost, ~114 ms). The grass clumps
(and so the ferns) were still the grass design's bench switch (`VD_GRASS`): the window's default view drew no grass meshes.

**Ruling** (the owner: **"Commit, then rocks by law (Recommended)"**; **"Default on (Recommended)"**): (1) THE GRASS AND THE FERNS
DRAWN BY DEFAULT (`try_grass::grass_dir`: `nm/grass/glb4` beside the ground library, as the trees' glb6; `VD_GRASS=off` a run's
control); (2) one local commit; (3) NEXT STEP 3's ROCKS — boulders, scree and talus placed by law on the ground (where the soil law
leaves rock, under cliffs, in channels): the sources researched first, then a bench with on-foot renders.

## B327 — THE ROCKS: WHERE ROCK IS, BENCHED NOW; THE BREAKDOWN LAW RESEARCHED BESIDE; VERDIAN'S SPACINGS (2026-11-30)

**Context.** B326 committed (`f8a22365`). The rocks' sources (`docs/investigation/2026-11-30/rock_sources.md`, design
`rocks_by_law_design.md`): THE SIZE by law (Verdian et al. 2021: Weibull at the joint spacing, the median b-axis 1.42 × the
spacing, the spread the spacing's; 15 California pairs), THE TALUS's runout (Jaboyedoff 2011: 34° ± 1.6° in tan; none past Evans &
Hungr's 27.5°), THE CHANNELS' lag (Lamb et al. 2008, `τ*_c = 0.15·S^0.25`), placement Boolean; THE AMOUNT has NO law (a supply–
breakdown balance; no Earth boulder breakdown rate found). The Mountain pack's 30 rocks imported (`nm/rocks/glb1`, 0.1–6 m).

**Ruling** (the owner: **"Bench both side by side"**; **"Verdian's, nearest kind (Recommended)"**): (1) THE ROCK-WHERE-ROCK-IS FORM
benched now — the bare-rock share's own joint blocks, the talus below the bare steep ground, the steep channels' boulders, none on
the soil mantle; (2) THE BREAKDOWN LAW researched beside and benched beside it when found, for the owner's look; (3) the joint
spacing per rock kind Verdian's measured readings (a NAMED California calibration), a kind without one at the nearest measured kind,
marked.

## B328 — THE ROCKS WHERE ROCK IS THE DEFAULT; THE SHRUBS' ROWS CURED; LAW COLOURS AND CHANNELS NEXT (2026-11-30)

**Context.** B327's first form benched (`docs/investigation/2026-11-30/rocks_by_law_design.md` §6): granite block fields on the soil
law's bare ground and talus below the steep rock, sized by Verdian's law, placed at random, to their 3 px; +19–28 ms on foot. The
second form's sources (`rock_breakdown_sources.md`): a supply–loss balance (Toy & Osterkamp 1999, one Colorado site), boulder wear
against soil (Lodes et al. 2023), the derived equilibrium `Λ* = φ_c/r` — the regolith's coarse share `φ_c` without a calibrated law.
THE OWNER'S QUESTION ("Is it me or the grass growing in rows?"): the rows were the B319 shrubs on the trees' Matérn points — CURED
(`forest::shrubs_in`: each cell's candidates kept on their own draws, a Poisson field; the shrubs' level its own byte).

**Ruling** (the owner: **"Keep this, colours + channels (Recommended)"**): THE ROCKS WHERE ROCK IS THE DEFAULT (`nm/rocks/glb1` beside
the ground library; `VD_ROCKS=off` the control); one local commit with the shrubs' cure; NEXT each kind's blocks at its law colour
and the channels' boulders by Lamb et al. 2008's competence; the supply–breakdown form REGISTERED until the coarse share's law.

## B329 — THE OBJECTS ON THE GROUND BETWEEN ITS CELLS (THE ROWS' REAL CAUSE); THE ROCKS' LAW COLOURS; THE CHANNELS NEXT (2026-12-01)

**Context.** The owner: *"But I still see the bushes are growing in rows on latest screenshots. Can we fix that after the rocks?"* B328's
shrub cure (a Poisson field) was right but not the cause: the drawn shrubs' places were random (logged and tested at every scale),
and projected through the camera they formed rows only WITH THEIR HEIGHTS — on a locally smoothed ground none. CAUSE: the game's
ground read (`vd_client::chunks::drawn_field_m`) answers one height a rung-0 cell (the fine level's curve AT the cell), a staircase the
drawn mesh does not have; on the gully's 42° slope a cell rises ~1 m, so every object floated or sank by up to half a metre against the
ground seen, and from a slant each row of cells gathered its objects into one band. Ruled out on the way by renders: the grass
meshes, the ground's scans, the relief, the levels of detail, the canopy term, the thinning band, the crowns' stretch, the
reconstruction. CURED: `vd_client::chunks::drawn_between_m` — the four cells round a place at their centres, blended by the place
between them as the mesh draws it — for the trees, the shrubs, the grass and the rocks (a test). THE ROCKS' LAW COLOURS: each
clast tinted by its kind's law colour over its mesh's own mean (`rocks.txt`'s means, the trees' pass's flat tint).

**Ruling** (the owner: **"Commit, then channels (Recommended)"**): one local commit; NEXT the channels' boulders by Lamb et al.
2008's competence (each channel cell's bankfull depth by Leopold & Maddock from its upslope water), benched with renders.

## B330 — THE CHANNELS' BOULDERS BUILT; THE ROCK STEP CLOSES; STEP 4 NEXT (2026-12-01)

**Context.** B329 committed (`deecb57c`). THE CHANNELS (`vd_client::rocks`): each 16 m cell's channel share (its river's ground, the soil
law's split) keeps only the clasts its flow cannot move — Lamb et al. 2008's `τ*_c = 0.15·S^0.25` on the bed's shear at Leopold &
Maddock 1953's depth `0.4·Q^0.4` m (the game's own hydraulic geometry, scaled by the body's gravity) at the cell's mean discharge (its
run-on times its node's runoff); past 22° a channel is colluvial (Prancevic et al. 2014) and keeps them all. MEASURED at the gully
stands: 1 150–1 370 cells a region hold some river (at most a third of a cell: narrow streams), 96–98 % of them colluvial; the rest
move clasts of 0.01–0.2 m (the mean flow's depth) — no visible change there; the lag shows on gentler valley floors. REGISTERED: the
channel's place inside its cell (the clasts of the channel share stand over the whole cell), bankfull against mean flow.

**Ruling** (the owner: **"Commit, then Step 4 (Recommended)"**): one local commit; STEP 3 CLOSES as far as it goes without the owner
(the small shrubs wait for the owner's Megascans download, the flowers for plant models, the rocks' far band and the supply–breakdown
form registered); NEXT THE PLAN'S STEP 4 — the rest of the terrain base, beginning with THE WATER'S OWN VOLUME (B99 step 4, with the
waves' height, B129).

## B331 — THE WATER'S OWN VOLUME: V1 → V2 → V3 → V4 (2026-12-01)

**Context.** B330 committed (`b4b106f5`); Step 4 begins with the water's own volume (`docs/investigation/2026-12-01/water_volume_slices.md`):
the fill's facts built (the water maps W1–W2, the lakes at their spill, the drowned basins and deltas, the far wet share), the sea
drawn on the ground's lattice (S1–S4); missing: the water's own surface (the waves cannot rise), its inside, the streams narrower
than a 16 m cell.

**Ruling** (the owner: **"V1 → V2 → V3 → V4 (Recommended)"**): V1 THE WATER'S OWN SURFACE NEAR THE EYE (a water grid at the water's
level from the water maps, finer than the ground's lattice, handing over to today's far sheet by one fade rule — W18 amended near the
eye only), V2 THE WAVES' HEIGHT on it (S5, B128), V3 BEING IN THE WATER (the depth law from an eye under the surface, Snell's window),
V4 THE RIVERS AT EVERY LEVEL BY ONE LAW (B105 Q3); V5 the water's cells on the game track. Renders before and after each slice.

*Correction (2026-12-01, the same day, not the owner's words):* the question's premise was wrong — V1 (the TOP, `vd_client::top`,
on since B158) and V2 (the waves' height, slice S5, on with the top since B158) were already built. By the ruled order the work
goes on with what remains: V3 being in the water, then the crest light (B128 item 1, V3's in-scatter through a thin crest), then V4's
narrower rivers (depth, floor and glint in their tint); the owner told.


## B332 — V3 BUILT; THE SEA'S PARTICLES BY LAW (2026-12-01)

**Context.** V3 built (`docs/investigation/2026-12-01/water_volume_slices.md` §6): V3a THE FLOOR UNDER THE WATER (rung 0's columns
over water ask the ground within the water's own visibility, ~393 m; a rung-0 piece with water builds its floor companion — the
box's ground, kept to its wet triangles; `digest::surface_column_top_floor`, `ChunkGeometry::floor`, `vd_client::under_water`);
V3b THE MEDIUM in the vendored sky pass (`AtmosphereSettings::water_depth_m`, `render_sky.wesl`'s `water_view`); V3c THE SURFACE
FROM BELOW in the water's forward fragment (Snell's window from the air's environment map, the sun by Walter et al. 2007's rough
transmission, the deep water's own light past the critical angle). RENDERS at a sea 27 m deep (`sc0`, 105 km from newland2):
the grey sunlit ceiling and the pale air gone; Snell's window with the refracted sun, its edge bent by the waves; looking level or
down a flat dark navy, the floor invisible — drawn (it shows with `VD_UNDER_WATER=0`), but pure water (B109) scatters too little:
the view across it is dim and a floor 40 m along the ray loses its red and green. FOUND: the capture's eye stands 1.6 m over the
pose (the avatar's eye height), so the "waterline" pose stood over the water (redone later).

**Ruling** (the owner: **"Sea particles by law (Recommended)"**): THE SEA'S PARTICLES BY THE CASE 1 OCEAN OPTICS (Morel & Maritorena
2001: absorption and scattering from chlorophyll), researched at source and benched; the chlorophyll a NAMED EARTH CALIBRATION
(the oceans' median) until a productivity law; ONE WATER FOR BOTH SIDES — the sea from above changes too (amends B109's pure
water), pairs from above and below shown before it is kept.

## B333 — CASE 1 KEPT; THE EYE'S ADAPTATION AND THE SEA FLOOR'S SEDIMENT BY LAW (2026-12-01)

**Context.** B332 built (`vd_client::ocean_optics`, the slice plan §7): Case 1 ocean water at the oceans' median chlorophyll (0.2 mg
m⁻³, Dierssen 2010) in both shaders and the Rust constants; the pairs (`c1_sheet`): under the surface blue-green, 26–32 m
visibility, the green twice as bright; from above a darker slate blue (blue reflectance 3.5 % against pure water's 6.5 %). Still
dark under the surface and the 27 m floor unseen: (1) the camera keeps its daylight exposure (a white face square to the sun
renders white), while the whole scene under the surface is ~10–20× darker and an eye adapts in seconds; (2) the sea floor is
painted with the land's soil (dark brown, ~8 % in blue), never marine sediment.

**Ruling** (the owner: **"Keep Case 1 (Recommended)"**, **"Both, by law (Recommended)"**): CASE 1 KEPT (amends B109's water for both
sides); THE EYE'S ADAPTATION BY A PUBLISHED LAW (the camera's exposure follows the light the eye sees; researched first) AND THE SEA
FLOOR'S SEDIMENT BY LAW (what the sea lays down where, its measured colour); renders before and after.

## B334 — THE EYE ADAPTS TO THE WHOLE VIEW; THE SEA FLOOR BY THE MUD LINE (2026-12-01)

**Context.** Two read-only studies (`docs/investigation/2026-12-01/eye_adaptation_sources.md`, `sea_floor_sources.md`,
`sea_floor_science_notes.md`): THE EYE — Ward 1994 / Ferwerda 1996 threshold mapping on the game's own eye law (`vd_client::eye_law`,
Crumey 2014's fit of Blackwell 1946, the B27 gates' and the stars' law), `d(L_a) = d₀·C∞(L_da)/C∞(L_a)`, d₀ the camera meter's
12.5·0.65/78 (today's fixed exposure is "sunny 16", so daylight moves ±0.3 stop), the time by Durand & Dorsey's light adaptation
(~0.1–0.4 s); Bevy's own AutoExposure cannot carry it (a post-exposure on a 16-bit picture loses night light, coarse bins, fixed
speeds) — our own pass, the camera's pre-exposure, the temporal histories rescaled. THE SEA FLOOR — George & Hill 2008's mud line (the
waves' bed stress at the 63 µm grain's threshold), Hallermeier's closure, carbonate by the 18 °C winter (Reijmer 2021) and the light
(Bosscher & Schlager), bare rock past repose; measured colours (in-water carbonate sand: Bahamas ooid + Maritorena 1994's coral sand;
shelf mud 5 %, Werdell & Roesler 2003); the home planet's shelves mud nearly to the shore by these laws.

**Ruling** (every recommendation): (1) THE EYE ADAPTS TO THE WHOLE VIEW (the log-average luminance of everything in view); (2) NIGHT BY
THE GAME'S ONE EYE LAW (Crumey/Blackwell: full moon 2.2, starlight 4.8 stops under the day picture); (3) THE MUD LINE BY GEORGE &
HILL READ AT SOURCE, else the wind exceeded 12 hours a year; (4) THE SUBMERGED SAND'S COLOUR RESEARCHED FIRST (Zhang & Voss 2006 and
others), carbonate and mud from their measured sources. By default (stated to the owner): the camera meter's calibration (d₀ 0.104,
today's daylight kept) and the rods' minutes-long dark adaptation later. ORDER: the eye's adaptation first, then the sea floor.

## B335 — THE EYE'S ADAPTATION ON BY DEFAULT, COMMITTED; THE SEA FLOOR NEXT (2026-12-01)

**Context.** B334 built (`vd_client::eye_adaptation`, `vd_client_render::eye_adaptation`, `eye_meter.wesl`; the slice plan §8): under
the water the view from near-black navy to clear blue (+1.5 to +2 stops on the sea stand), Snell's window unchanged; in daylight the
gully on foot +0.1 stop, the snowy gully from 25 m −0.15, 3 km up −0.05, the sea from 4.6 m +0.5 (`ea_water_sheet`, `ea_day_sheet`).
The sea floor's sources read (§9): George & Hill's mud line by THE AVERAGE significant wave height (their own statistic); Zhang & Voss
2006: submerged natural sand between its wet and dry albedo.

**Ruling** (the owner: **"Keep on, commit (Recommended)"**, **"Proceed (Recommended)"**): THE EYE'S ADAPTATION ON BY DEFAULT
(`VD_EYE_ADAPT=0` a run's control); one local commit of V3, the Case 1 water and the adaptation; the frozen references re-freeze at the
next picture gate on the owner's word (B71). THE SEA FLOOR'S SEDIMENT NOW: four kinds (terrigenous sand over the mud line, mud under
it, carbonate sand where the coldest season stays over 18 °C and light reaches the floor, bare rock past repose), on the floor seen
from below and in the water's colour from above; measured colours (shelf mud 5 %, the in-water carbonate sands; terrigenous sand
under water by the game's wet law, Zhang & Voss's lower bound, registered); renders before and after.

## B336 — THE SEA FLOOR KEPT; V4 NEXT (2026-12-01)

**Context.** The sea floor's sediment built (`vd_client::sea_floor`; the slice plan §10; `sf_sheet`, captured back to back): on the
home planet's calm seas George & Hill's mud line about 1 m down — mud nearly to the shore; from above the shallow water bluer and
darker over the mud than the teal over the land's soil; from 1.5 m under a little darker (the dark, low-contrast mud shows little
through 6–9 m of water). Cured on the way: a worker panic (an all-water texel overran the province rocks' array; 2 577 near pieces
never built) and a per-piece recomputation of the water's optics.

**Ruling** (the owner: **"Keep, commit, then V4 (Recommended)"**): the sea floor kept; one local commit; THE LIBRARY `built32` THE
WINDOW'S (`VD_GROUND_LIBRARY=<assets>/built32`: the six sea floor layers beside `built31`'s); NEXT V4 — the narrower rivers (their
depth, the floor through them and their glint in the tint they draw today).

## B337 — V4 KEPT AS THE FAR FORM; PROPER RIVERS DESIGNED NEXT (2026-12-01)

**Context.** V4 built (the slice plan §11): a river narrower than the 16 m cell draws its share as water by the sea's laws — its
depth by Leopold & Maddock, its bed wet through and seen through it, THE WATER'S COAT (the vendored deferred G-buffer's first
clearcoat) reflecting the sun and the sky; the savanna's 15.7 m river from the air a silver ribbon in the glint, the sky's silver at
a grazing view, its bed near the eye; still a soft band (the river's line inside its cell is the shard's). Found and cured on the
way, before V4: the client aborted on views that first load many plant and rock models (the engine's glTF loader nests one load
per queued model on its IO thread; `try_assets::io_pool`, 64 MiB stacks). The owner: *"Are rivers just Color now? We will need to
implement proper rivers - with the currents and streams, proper shaders, depth, shores, etc. not sure if we can reuse the unity
textures and shaders for rivers - we have a river in one of the scenes in our archive"*. Read: the archive's Coast pack holds
NatureManufacture's River Auto Material 3 textures (flow and cascade normal maps, foam masks, noise, caustics, waterfall maps);
the Forest, Mountain and Coast packs its "Water River Offset (Vertex Color Flow)" shaders (Unity code, flow along the river mesh's
UVs, cascades by the surface's angle, foam and colours by artist falloff knobs); the Forest pack an R.A.M trial river.

**Ruling** (the owner: **"Commit V4, then design rivers (Recommended)"**): ONE LOCAL COMMIT of V4 (it stays as the far, sub-pixel
form of a river) and the crash cure; THEN PROPER RIVERS DESIGNED with reviews before any build — the river network to the client
(an SL6 ask with its measured size), the river's own surface along its channel at its water level with THE CURRENT BY LAW,
R.A.M's textures as the look (imported one by one, B273), its shader's techniques ported into our drawing with laws in place of its
knobs (cascades, foam, shores by law), joined to the wide rivers' surface and the sea; the owner's rulings before the build.

## B338 — PROPER RIVERS: BENCH ALL, THEN THE WORLD MOVES ONCE (2026-12-01)

**Context.** The rivers' design (`docs/investigation/2026-12-01/rivers_design.md`, revision 2, answering two adversarial reviews;
`rivers_sources.md`): the fine levels' discharge is rain × area, not runoff (~7× in the dry tropics); the hydraulic geometry's
current is slope-blind; one resistance law is wrong on sand beds and debris channels; the water's level must be solved by gradually
varied flow against the drawn ground; the fix changes the carve, so both fine levels move once.

**Ruling** (the owner's four answers):
1. **"Bench all, then move once (Recommended)"** — R0 on the stored world (no world change): the runoff discharge, the resistance by
   the bed's state, the width by its dimensionless law, the water's surface by gradually varied flow, the mean flow's stage, water
   only where it flows all year, the rivers' own water, fresh water's foam — side views and renders at a savanna, a plain, a mountain
   and a gully for the owner's look; then BOTH fine levels move once, with the river list.
2. **"Yes, with R0's measured size (Recommended)"** — SL6 YES for THE RIVER LIST in the finished record (a new form, PROTO_MINOR moved),
   its size measured honestly in R0 and shown before the build.
3. **THE CHANNEL KERNEL** (the integer channel cut by one function on both hosts at every rung; amends B104 for channels) — and the
   owner: *"even the streams less then 2 meters should look like believable small water stream (it's not river of course, but it also
   should have its depth and be believable)"*: a stream narrower than the drawn cells is NOT left a tint near the eye — its channel and
   its water drawn with their depth (the near-eye relief reading the same kernel, B178 Q12's 0.5 m bound holding the law's depths of
   ~0.2–0.4 m), designed in R0.
4. **"Our ripples, R.A.M foam (Recommended)"** — the ripples by our own chart-free plane waves (B107's method, advected by the current);
   R.A.M 3's foam maps only, for whitewater and foam (OVERRIDES B107 item 4 for foam; the Unity Companion License files excluded).

## B339 — THE CHANNEL'S LAW: BANKFULL FROM THE SEASONS (2026-12-01)

**Context.** R0 read the channel laws at source (`rivers_sources.md` pass 2): Leopold & Maddock 1953 state no universal coefficients
(the game's `3.9√Q`, `0.4·Q^0.4` are unsourced); the gravity-lawful channel laws (Parker et al. 2007, Wilkerson & Parker 2011, Li et
al. 2015) are stated at the bankfull discharge, the world holds the mean annual flow, and no published law joins them; all need the
bed's grain, which the world has no law for.

**Ruling** (the owner: **"Bankfull from the seasons (Recommended)"**): the formative discharge is the climate record's WETTEST SEASON'S
RUNOFF (a stated rule, marked); the channel by LI et al. 2015's closure (sand to gravel in one law, gravity explicit); the mean flow's
stage and the current by the resistance law of the bed's state (Rickenmann & Recking's form on gravel, Engelund–Hansen on sand); A
GRAIN LAW IN THE GENERATOR (the rocks' clast sizes, Verdian 2021, moved from the client into the one generator; sand where the supply
is sand) — all on R0's bench first.

## B340 — THE CHANNEL'S LAW IS PARKER'S (2026-12-02; amends B339)

**Context.** R0's bench (`examples/river_list.rs --runoff --seasons`, the game's 16 m solve on the stored world, three stands): Li et
al. 2015's bankfull depth is the slope's alone and its data start at 0.34 m³/s; 93–100 % of the channel links carry less (the
formative flow's median 2–57 L/s), so it reads 4–13 m deep channels for 0.06 m³/s on the plain — REFUTED for this world's channels.
Parker et al. 2007's depth `H = 0.382·g^−1/5·Q^2/5` (grain-free) gives 2–12 cm, its width `B̂ = 4.63·Q̂^0.4667` 0.2–3.2 m at the
stands (under 2× between 2 mm and 64 mm). The formative discharge (B339: the wettest of 16 seasons) 7.5× the mean on the savanna,
2× in the mountain gully.

**Ruling** (the owner: **"Parker 2007, sand form by bed (Recommended)"**): THE CHANNEL BY PARKER et al. 2007 on gravel beds and by
Parker's own sand relations (Manual 110 chapter 3, read at source: `Ĥ = 3.01·Q̂^0.321`, `B̂ = 0.274·Q̂^0.565`) where the grain law
says sand; a channel under the data's bound (H < 0.25 m) marked extrapolated; the stage and current by the bed's resistance law (B339).

## B341 — RIVERS: BUILD TOWARD PICTURES (2026-12-02)

**Context.** R0 benched the rivers' laws as one chain (`rivers_design.md` §11–§12): the runoff and formative discharges, Parker's
channel with Lamb & Venditti's bed, the mean flow by the bed's resistance law, gradually varied flow, perennial water by Prancevic &
Kirchner with B221's transmissivity — sand-bed savanna creeks flowing in the wet seasons, silt-bed plain channels, perennial gravel
mountain streams. Nothing shows in the game before the world moves and the client draws the rivers.

**Ruling** (the owner: **"Build toward pictures (Recommended)"**): the solver fast enough for the shard and the channel head by the
solve's own law; then BOTH FINE LEVELS MOVE ONCE with the new hydraulics and the river list; then R1 (the list crosses), R2 (the channel
kernel on both hosts; the water's surface draws every river; small streams in the near-eye relief) with renders at the savanna, the
plain, the mountain and the gully; then R3 (the current and the ripples).

## B342 — THE RIVERS' FLAT REACHES, THE FINE BEDS, THE LIST'S SIZE (2026-12-02)

**Context.** B341 step 1 on the bench (`rivers_design.md` §13.1–§13.2): the 128 m level by law moved whole plains, its widest "rivers"
hundreds of metres to 4.6 km wide at slopes of ~10⁻⁵ — a slope floor of 10⁻⁵ found and removed (a clamp), then the cause measured: the
flat reaches were LAKE FLOORS (the drowned basin's tree runs on under the water) and, with those gone, DELTA TOPS AND A TRUNK'S BACKWATER
beside standing water, where Lamb & Venditti's bed and Parker's channel feed each other to a grain of nought. Earth's fine-bed rivers of
10–100 m³/s run no flatter than 1–1.8·10⁻⁴ outside backwater (the sources' pass 4). The river list measured honestly in the finished
square: 44.4 KB (+20.6 % of the savanna's 215 KB 16 m record) and 32.4 KB (+7.1 % of the gully's 453 KB), against revision 1's 1.3–1.8 %.

**Ruling** (the owner, four answers): **"Research, then bench (Recommended)"** — THE BACKWATER REACHES' CHANNEL by the published
backwater laws (Lamb et al. 2012, Nittrouer et al. 2012), read at source and benched on the savanna and the plain before the build goes
on; **"Threshold law, 8 Pa named (Recommended)"** — THE FINE BEDS BY DUNNE & JEROLMACK 2020's THRESHOLD-LIMITED CHANNEL (`τ_bf =
1.2·max(τc_bed, τc_bank)`, gravity explicit) where the bank is stronger than the bed, the bank's critical stress 8 Pa a NAMED Earth
calibration (their value for every fine river), benched on the same stands; **"Accept this size (Recommended)"** — THE RIVER LIST AS
MEASURED (about 30–45 KB a 16 m tile; B338 Q3's SL6 yes stands on it); **"Commit now (Recommended)"** — one local commit, no push.

## B343 — PARKER WITH THE BACKWATER HOLD; THE FILLED PLAINS AT THEIR TRANSPORT SLOPE (2026-12-02; amends B342 item 2)

**Context.** B342's bench (`rivers_design.md` §13.3): Dunne & Jerolmack's threshold channel at 8 Pa turned 7 640 of the savanna's 8 400
16 m links into slots narrower than three depths (depths to 34 m; its depth is the slope's alone, and most streams carry less than its
data's 0.2 m³/s); Parker's bed-limited channel with the BACKWATER HOLD (the research's pass 5: no law sets a backwater channel from its
local slope; every published model keeps the last normal-flow reach's channel) gives the savanna's widest 34 m and 1.5 m deep; the
mountain gully the same under every variant. The 128 m trunk (3 955 m³/s) stays 4.6 km wide: it crosses the 8 km world's DEAD-FLAT
FILLED PLAIN — three nodes of an old lake the deposit filled exactly to its spill and three dry nodes at the same height, 48 km level
(B114's registered "deposit's one-node lines in filled flats"); upstream the same river falls at 1–6·10⁻⁴.

**Ruling** (the owner, two answers): **"Drop it, Parker + hold (Recommended)"** — THE CHANNEL IS PARKER'S BED-LIMITED ONE everywhere
(beds finer than sand marked extrapolated) WITH THE BACKWATER HOLD; the threshold channel stays bench code until a bank's mud has a law;
**"Bench the transport slope (Recommended)"** — THE 8 km DEPOSIT LAID AT ITS RIVERS' TRANSPORT SLOPE (Paola, Heller & Angevine 1992;
Parker's graded alluvial slope), researched at source and benched in a copy of the 8 km solve with pictures; it joins the rivers' world
move as a generator change if it passes (every first solve again, then the advance).


## B344 — THE 8 km FLATS REGISTERED; R2's THREE DEFECTS CURED BEFORE THE WORLD MOVE (2026-12-02; closes B343 item 2)

**The facts put to the owner** (the rivers' design §13.4, §14.2): B343's transport-slope bench ran two candidates, each a home-planet
solve alone (~2 h 12 min): THE LAKE PASS (a lake's rest the dry chain's supply below it) — flat links on the large rivers 11 845 →
11 480 (−3 %), runs over 10 links 310 → 289; THE OVERFILL (an overfilled lake filled to its level, then graded by the law) — 12 804
(+8 %), 326. The level runs are the WALK's (`MacroSolve::deposit_basins_grouped` fills every lake from the chains' exits and the full
bodies' saddles to one level, and the next routing finds the next pass's thin room there again), not the sweep's; the law's own transport
slope with any supply is 4·10⁻⁴–9·10⁻⁴ for the savanna's trunk. R2's five stands rendered: the field's one-column water read dropped a
narrower river's answer (CURED: no creek had been drawn), the bench's law tiles re-keyed; three defects found — the grass and plants grow
in the creeks (the walker's creek hidden), a narrow stream draws as a flat grey band, the water tilts across a floor sloping across the
channel (~1 m across the gully's 4 m creek).

**Ruling** (the owner, two answers): **"Register, go on (Recommended)"** — TODAY'S 8 km WORLD STAYS; its dead-flat runs a registered
interim (B114), the walk's own fill (a full lake's surface graded by the law, the rest over a saddle the chain's supply) a later
generator item; neither candidate adopted (both stay bench switches, off). **"Fix all three first (Recommended)"** — R2's THREE DEFECTS
CURED BEFORE THE WORLD MOVE: the plants kept out of a river's water, the narrow water's look, the surface level across its section from
the line's own station; the same stands rendered again; then the world move.

## B345 — R3's CURRENT-DRIVEN SURFACE BEFORE THE WORLD MOVE (2026-12-02)

**The facts put to the owner** (the rivers' design §14.3): B344's cures rendered — the savanna walker's creek now shows (the grass out of
its water), the gully's creek level among its boulders; the narrow water's look unchanged from 42–71 m: those streams are the sheet's own
water, 0.2–0.4 m deep, so the wind's spectrum (its shallow-water factor) leaves them calm and grey, the bed showing through. A creek's
ripples are its current's (turbulence by the flow's speed and depth), R3's surface law.

**Ruling** (the owner): **"R3's current surface first (Recommended)"** — THE RIVER'S SURFACE BY ITS CURRENT, researched at source (the
free surface of shallow turbulent open-channel flow: its roughness and its waves by the flow's speed, depth and bed), built for the
sheet's river water from the river list's own facts (speed, depth, grain), the same stands rendered; THEN the world move.

## B346 — R3's STANDING WAVES BY LAW; THE CALM WATER'S REFLECTIONS PRICED (2026-12-02)

**The facts put to the owner** (`rivers_sources.md` pass 6): a river's surface pattern has a law with g explicit — over its surface
speed's c_min = (4gγ/ρ)^¼ (0.23 m/s on Earth) the STATIONARY WAVES dominate, fixed to the bed at k0 by Dolcetti et al. 2022 eq. 8
(`k0d = [m + (1/F²)(1+B)/B]·tanh(k0d)`, `B = ρg/(k²γ)`, `m = 2(1 − α)`), with radial waves of the same wavenumber about them
(Dolcetti & García Nava 2019); under it no current ripple forms — the savanna's creek (0.17 m/s) and the plain's channels are flat by
law. Their HEIGHT HAS NO LAW (Dolcetti 2016 verbatim) — the gravel flume's steepness k0σ = 0.0175 (Horoshenkov 2013; Nichols 2016) a
named calibration, the sphere flume's 0.043 an upper reading. Calm water mirrors its surroundings, and today reflects the sky alone.

**Ruling** (the owner): **"Waves now, reflections priced (Recommended)"** — THE STANDING WAVES BUILT for the river water (the wavelength
by eq. 8, the height by the named gravel steepness 0.0175, fixed to the bed, the directions about the current), the stands rendered;
THE BANKS' AND TREES' REFLECTION IN CALM WATER (screen-space reflections) PRICED — its cost and a pair before any decision.

## B347 — R3's WAVES KEPT; THE CALM WATER'S REFLECTIONS PRICED NEXT; ONE LOCAL COMMIT (2026-12-02)

**The facts put to the owner** (the rivers' design §15): R3's stationary waves built and running (Dolcetti 2022's eq. 8 from each river's
own facts, fixed to the bed through the waves' block, no seam); at the gully walker the picture unchanged — at the only calibration (the
gravel flume's steepness 0.0175) their slopes are ~1° over ~0.7 m, and no paper measures their height in space (the flumes' σ is each
probe's variance in time, a pattern standing still detrended out). The harness reaped the render round for memory at the savanna's stands.

**Ruling** (the owner, two answers): **"Keep waves, price reflections (Recommended)"** — THE WAVES STAY AS BUILT (lawful, faint; their
height a registered open question); NEXT B346's second half — THE BANKS' AND TREES' REFLECTION IN CALM WATER PRICED (the cost and pairs on the
savanna's stands, the cluster on six solve cores); **"Commit now (Recommended)"** — one local commit of the session's work, no push.

## B348 — SHELTERED WATER'S ROUGHNESS BY ITS LAWS, RIVERS FIRST (2026-12-03)

**The facts put to the owner** (`rivers_sources.md` pass 7; the rivers' design §15.1): the calm water's reflection prototype mirrors the banks
(a coherent ray by the level surface, the roughness a blur) but under the open sea's Cox & Munk at the climate's wind. Sheltered water's laws:
the WIND-WAVE ONSET (Donelan & Pierson 1987's growth against viscous decay, g, γ, ρ, ν of the liquid and the air explicit — fresh water on
Earth glassy under ~1.7–2.0 m/s at 10 m; Hayes et al. 2013; Paquier et al. 2016 the wrinkles under it ≲ 4·10⁻⁸); THE CALM LEE behind a
canopy edge or a bank (Markfort et al. 2012: no stress for ~2.6 canopy or 6.2 step heights, recovery by ~50 h); the wind under crowns
(Harman & Finnigan 2007); Cox & Munk's 0.003 a regression intercept, not calm water's.

**Ruling** (the owner): **"Build it, rivers first (Recommended)"** — THE NARROWER RIVERS' WIND ROUGHNESS BY THE ONSET GATE, THE CANOPY'S
WIND AND THE BANK'S LEE (the floor dropped there); the open sea and the lakes keep today's rule until their own look; then the creek's and the
plain's pairs and the reflection's frame cost.

## B349 — THE SHELTER LAW IN; ONE LOCAL COMMIT; THE REFLECTION REFINED NEXT (2026-12-03)

**The facts put to the owner** (the rivers' design §15.2): the sheltered water's law built (the onset per body, the bank's calm lee from its
nearest crown upwind, no Cox & Munk intercept on a river's own water) — the creek calm, the sky faintly mirrored; R3's river word now rides
the top's sheet (it had reached only the old sheet); the reflection (`VD_WATER_SSR=1`) mirrors the far bank's grass but blocky and patchy (the
rays through thin alpha-cut blades, no accumulation in a still); its frame cost unread (the captures' pace is not the work).

**Ruling** (the owner): **"Commit, refine reflection (Recommended)"** — ONE LOCAL COMMIT (the shelter law on, R3 on the top's sheet, the
reflection behind its switch, the vendored transmissive pass's rectangle); THEN THE REFLECTION REFINED — its hits through vegetation, the
reconstruction's accumulation — and its frame cost read in the window.

## B350 — THE CALM WATER'S REFLECTION ON BY DEFAULT; THE WORLD MOVE NEXT (2026-12-03)

**The facts put to the owner** (the rivers' design §15.2): the reflection's march and blur jittered by the pixel and the frame, so the
reconstruction averages them — the creek's mirrored grass a soft olive band; by the GPU's clock +1.5 ms at the creek walker in the capture's
frames (68.3 → 69.8 ms), nothing measurable on the plain from 42 m; a screen-space reflection reflects only what the picture holds.

**Ruling** (the owner): **"On by default, commit (Recommended)"** — THE REFLECTION ON FOR ALL WATER (`VD_WATER_SSR=0` a run's control);
one local commit; THEN THE WORLD MOVE with the river list.

## B351 — THE FAR RIVER BAND CURED FIRST; THE OLD TILES DROPPED AT THE PRECOMPUTE (2026-12-03)

**The facts put to the owner** (the rivers' design §16): the moved world's stands rendered with the advance held — the gully, the plain and
the savanna's walker as before (the walker's creek reads well); the savanna's trunk on its dead-flat plain (304.5 m) took another course
(its 16 m tiles hold as much water; the 102 m view's line crossed by none within ±300 m); at 123 m a narrow river drawn as water near the eye
turns into a wide ochre strip farther away — a rung boundary's change (W16), client-only. Committed and pushed on the owner's word.

**Ruling** (the owner): **"Cure it first (Recommended)"** — the far band's cause by A/B renders at the savanna's stands, cured by law (the far
river its water and banks folded, B227), pairs; THEN the precompute overnight. **"Yes, drop them (Recommended)"** — the old world's tiles
dropped by `store_prune` when the precompute starts (no backup fits; the old world a re-solve away).

## B352 — THE REFLECTION'S HIT A TRUE CROSSING; COMMIT; THE OLD TILES DROPPED AND THE PRECOMPUTE (2026-12-03)

**The facts put to the owner** (the rivers' design §16.1): the far river band MEASURED by A/B renders at the savanna's 123 m stand — neither the
narrower river's tint (`VD_BENCH_NARROW=off`, its share painted by the bench bit 33554432 lands on other streams only), nor the wet ground
(`VD_BENCH_WET=off`), nor the coat's roughness (bit 16777216); with `VD_WATER_SSR=0` the river one blue-grey water to the horizon, with no water
drawn the band gone: THE CALM WATER'S REFLECTION took every surface the rising ray passed BEHIND within 2 m + 2 % of the distance (52 m at
2.5 km) as its hit, so the far river mirrored the savanna seen from above. Cured: a hit only where the ray crosses a drawn surface between two
steps (its gap no more than its own advance over the step and half a metre) — the band gone, the creek walker's far-bank reflection kept, the
plain unchanged; far off the river mirrors some crowns (darker, broken against the reflection off).

**Ruling** (the owner): **"Accept, commit, precompute (Recommended)"** — the crossing test committed (with the bench-only switches); the old
world's tiles dropped (`store_prune`, B351) and the full precompute on all cores, alone, overnight; the owner's window look after.

## B353 — THE 128 m LAW'S SPEED FIRST, THEN THE PRECOMPUTE (2026-12-03)

**The facts put to the owner:** the world move's precompute (B352) MEASURED ~8× slower than the last one — a 128 m tile under the rivers'
laws ~48 s on a thread against ~6 s in November; ~850 tiles an hour on ten cores, 1 906 solved in 3.5 h (the far lakes first); the 53 674
land tiles and the lakes ~3 days.

**Ruling** (the owner): **"Profile and speed up first (Recommended)"** — the precompute stopped (its tiles kept: a speed change with the same
bytes keeps them valid); one tile's time measured by stage; the law's solve made faster with the same bytes (B341's fast solver); then the
precompute again.

## B354 — THE 128 m ROUNDS' CONVERGENCE CURED AND THE LAW'S NUMERICS FASTER, ONE FINE VERSION (2026-12-03)

**The facts put to the owner:** one 128 m tile profiled (macOS `sample`) at the savanna and the gully: the erosion rounds ~19 / ~14 s in both
the law's solve and today's — and they run to their 180-round bound on both tiles without settling (in October 78–132 rounds, 4–6 s a tile);
the law's own extra 20 / 12 s in bisections of fenced exp/ln/powf: Lamb & Venditti's bed (two 44-step bisections, up to 12 times a link) on
the flat, the mean flow's friction slope (a 24-step bisection over Rickenmann & Recking's three powers) on the mountain, and the carve's
cells. Hoisting `ln 10` and `3^−0.9` and keeping a gravel link's bed: the same bytes (digests equal on both tiles) and no measurable gain.

**Ruling** (the owner): **"Cure convergence + faster numerics (Recommended)"** — why the 128 m rounds no longer settle found and cured by
law; the law's bisections solved by faster numerics with the same physics; one fine-version bump; bench pairs on the stands; then the
precompute.

## B355 — FINE VERSION 21 ACCEPTED: COMMIT, THEN THE PRECOMPUTE; THE RED REFLECTION AFTER IT (2026-12-04)

**The facts put to the owner** (pairs v19 / v21 on every stand; the rivers' design §16.2): the rounds settle under the contact rule (the
savanna 6, the plain 14, the gully 162 rounds). The savanna's layered hills come DOWN (its tile's two hill nodes 917 / 888 m on the old
unsettled rounds, 729 / 768 m with the rock read frozen at round 60, 461 / 443 m by the contact rule — the walk itself, not the thin-bed
reading: every point at the lowest height its own rock agrees with) and the plain round them rises ~5 m by the node means' hold; the
savanna's creek and trunk take new courses, the plain's channel moved ~650 m off its stand's frame; the gully keeps its form (within a few
per cent of the frozen read at every percentile) with its valley floor ~100 m higher at the stands. On version 20 the shard's four solve
threads HUNG 2½ hours in the carve: a 2.08 km silt channel (the 8 km world's trunk, 46 700 km², in the backwater of the lake the risen
plain grew) made every cell walk the widest channel's ring; CURED by each channel's own reach (`carve::reaches`; the hung tiles 9 / 8 s,
149 tiles round the savanna solved with none hung) — FINE_VERSION 21 (20 never shipped). Open: the trunks reach the 16 m level 0.8–2.1 km
wide on fine sand to silt (Parker's sand relation past its data; registered); the creek walker's water reflects the trunks RED (client side,
the reflection; not version 21's).

**Ruling** (the owner): **"Accept, commit, precompute (Recommended)"** — one local commit of B354 with the carve's reach (FINE_VERSION 21, no
push), then the full precompute on all cores alone (~1 day), then the owner's window look; **"After the precompute (Recommended)"** — the red
reflection found and cured after the precompute, with before/after pairs.

## B356 — THE WORLD MOVES ONCE IN A WHILE; THE WORLD SOLVE'S SPEED THOUGHT THROUGH (2026-12-04)

**The facts put to the owner:** the precompute of version 21 MEASURED at ~2–2½ days, not the day estimated: the far lakes' 6 687 tiles first
(scattered, about five raw solves a finished tile, the lakes' rounds; ~20 h), then the 53 674 land tiles (~35 h); a 128 m tile ~25 s on
the full machine (4 fast and 6 efficiency cores) against 6–13 s on the bench, some near a minute. One 30 s sample of the running shard
(all ten solve threads busy, 99 % in the 128 m solve): THE ROUNDS ~59 % (each round's least-height walk 36 % — the contact rule's slope, a
fenced `exp` per layer, recomputed at every neighbour's reach, and its binary heap ~11 %; the drainage tree rebuilt each round ~10 %), THE
RIVERS' LAWS ~25 % (the friction slope 14 %, the channel and bed 7 %, the seasonal flows 4.5 %), the domain's setup 12 %. Two cuts keep the
bytes (the slope once a point a round; an exact faster queue; the friction slope's constant powers hoisted), guessed 25–35 %; the larger
lever (the mountains' 160+ rounds settled by the capture's law) moves the world.

**Ruling** (the owner): *"we continue to develop and check results on the bench, then move the world once in a while as it's super
expensive and long operation. But in my opinion we should think about optimising the world solve, as the game will not be really playable
when we need 2 days to solve one planet."* — THE PRECOMPUTE STOPPED (version 21's tiles done kept in the store: valid while the version
holds); DEVELOPMENT CONTINUES ON THE BENCH and on the stands' stored tiles; THE WORLD MOVES (a full precompute) ONLY ONCE IN A WHILE, at
points the owner names; THE WORLD SOLVE'S SPEED THOUGHT THROUGH — first the cuts that keep the bytes, benched; then the whole solve's
cost measured level by level (the 8 km solve, the 128 m tiles, the 16 m tiles), a playable target, and the options with their prices for
the owner's choice; then the red reflection, the clouds' cost (B255/B256) and B215's order.

## B357 — THE WORLD SOLVE'S SPEED: ALL FOUR CHANGES, ONE MOVE; THE RED REFLECTION FIRST (2026-12-04)

**The facts put to the owner** (`docs/investigation/2026-12-04/world_solve_speed.md`): one planet today — the 8 km solve 140 min, the
128 m precompute ~2½ days, a 16 m tile 5–6 s on demand. A typical land tile (150 drawn over the body, 52 land; ten threads): 19 s,
rounds median 14; the rounds 44 % (the coarse start's fixed 10 × 60 passes 7 %), the rivers' laws 39 % (the surface's friction slope
a root inside the stage's root, the bed's root), the domain 13 %; every point solved 2.25 times (each tile's 2-node buffer); the
rounds stop on the step while most held nodes stand 50 m+ off. The two cuts that keep the bytes (the contact slope once a round; an
exact-order radix heap) measured no gain (the walk is bound by its memory). Estimated: A + B + C + D ~3× per planet (~18 h on this Mac).

**Ruling** (the owner): **"All four, one move (Recommended)"** — (A) the hold solved properly (an accelerated iteration of the rises,
the drainage rebuilt by a capture rule, the stop by the hold's error), (B) the rivers' numerics (Newton from warm starts for the stage,
the friction slope and the bed), (C) the solve in 3×3-tile blocks cut into nine finished tiles, (D) the coarse start by the settle law —
benched with timings and pairs on the stands, ONE fine version, the world moved once; **"Reflection first"** — the red trunk reflection
cured first (before/after pairs), then the solve's speed, then the clouds' cost (B255/B256), then B215's order.

## B358 — B + D ARE THE MOVE'S SPEED; A VERY FAST WORLD SOLVE OWED (2026-12-04)

**The facts put to the owner** (`docs/investigation/2026-12-04/world_solve_speed.md` §6): B + D make a land tile 1.5× faster (19 → 12.7 s
on ten threads; the home planet's precompute ~1½–2 days); A reaches the hold but never settles (the drainage rebuilt every second round
sets the rounds' length) — a quality change; C gains 1.4× on flat land and loses on mountains (0.65–0.70×, ~3.5 GB a block). The red
trunk reflections cured (pairs).

**Ruling** (the owner): **"Agree with your recommendation, but please note that we will come back to that question, we will need to
have very fast solve of the world"** — B + D ARE THIS WORLD MOVE'S SPEED CHANGE (FINE_VERSION 22, pairs on the stands for the owner's
look, the precompute when the owner names it); then the clouds' cost (B255/B256), then B215's order. ★ A VERY FAST WORLD SOLVE IS OWED
AND WILL BE TAKEN UP AGAIN (registered: the study's remaining levers, the drainage's rebuild rule, production hardware, what is
precomputed).

## B359 — THE CANOPY'S ARTIFACTS CURED FIRST (2026-12-04)

**The facts put to the owner** (version 22's far views of the glacier range, 6 km out at 4 000 m; the layer-by-layer renders): every
dark beaded strip along the gullies, the yellow-green blotches and the pink-beige bands are the canopy law's one field (with the canopy
law off the range is bare; with the trees off their floor keeps the same beaded outline) — (1) the law read at a point between the 16 m
cells' centres (the run-on's logarithm blended bilinearly) draws a one-cell gully forest as beads on the 16 m lattice (B233); (2) a
far texel 250 m – 4 km wide read sixteen points, so a thin gully forest stood as blotches where the nearer rungs drew ribbons (B227);
(3) a tree reads only its own cell's water, so the forest stops at the gully's cell instead of thinning (B291) — a law missing; the
black wedge at the horizon is not the plants (cause open).

**Ruling** (the owner): **"We need to fix those artifacts please - it absolutely unbelievable"** — THE ARTIFACTS CURED BEFORE THE PLAN
GOES ON: the canopy plane (the law at every 16 m cell, the cubic B-spline near, the planes' means far; client-only, no new data) first;
the trees' water through their roots' lateral reach researched at source, then benched with renders; the black wedge found and cured;
renders before/after at the same poses. ("Push the fix to the remote branch": the plane pushed to `perf` before its renders were judged.)

## B360 — THE FAR TREES DRAWN AS THEMSELVES; THE TREES' LOD RULES OPEN (2026-12-05)

**The facts put to the owner** (the glacier's south far view, 4 000 m over the sea; rays from the shot's pixels onto the stored ground):
the dark gully lines are the conifer strips the canopy law stands where the gullies gather water, not rivers; the 3-D meshes end at
400 m (the nearest ground stood 1.6 km off), the crown spheres to 2.5 km (the strips 2.3–3.1 km off showed them), and past 2.5 km
(the strips 4.8–6.2 km off) only each 8 m texel's crown cover in one mean colour with no height, no shadow and no grain — while at
5 km a 25 m tree is still ~6 px tall and its shadow 3–10 px long.

**Ruling** (the owner): **"Ok, then let's work on the far distance trees and vegetation. We can use this stand to check
believability. We can change and rewrite the laws we have about LODs of the trees, as now even the spheres are not believable at
all."** — THE TREES' AND SHRUBS' LOD RULES ARE OPEN (V10's "no impostors" and B298's three bands may be rewritten for them): the far
trees and vegetation reworked now, judged on this stand by renders.

## B361 — THE ROCK FOREST'S LAW FIRST; THE FAR CANOPY TEXTURED AFTER IT (2026-12-06)

**The facts put to the owner** (the glacier's south view, the night of 2026-12-05; renders `far_s_ctl`, `far_s_oct25`, `far_s_oct27`,
`far_s_ctl27`): the far trees drawn on the GPU (octahedral impostors to 8 km, ~300 000 of 3.5 million kept by a compute cull with
last frame's depth pyramid) cover the range's slopes in a forest, while the ground's far term drew the same slopes bare — two
causes measured: (1) the canopy word was the forest floor's litter, which the herbs (B325) and mosses take under an open canopy
(cured: the word is the crowns' own cover); (2) THE TWO LAWS DISAGREE ON THE GROUND ITSELF — the soil law marks these mountains bare
rock (every node's exposure 1.00, the placed rock 0.975–1.0), the canopy law (rain and run-on water) stands a 20–80 % forest on them,
and today's trees never read the bare share (the rocks do). With the trees on the soil the forest goes but for stream-side strips;
kept on the rock, the far term now draws them too — but as a flat dark band with jagged edges and a bare gap before it. Past
~8–9 km a tree is under 3 px, so the far term must carry the forest to the horizon.

**Ruling** (the owner, two answers): **"Research first"** — THE FAR-VIEW WORK WAITS for a law of how much forest bare and thin-soiled
rock holds (the trees' water in weathered bedrock and its fractures), researched at source and benched with renders before any
build; today's trees stay on the rock meanwhile. **"Textured far canopy"** — THEN the ground's far term drawn as the trees' own fold
(the crown texture and relief from the impostors' look, its tone measured in the game against the impostors as the grass's B314,
no band and no gap), not trees to 1 px nor clustered impostors.

## B362 — THE 16 m SOIL LAW DECIDES THE BARE ROCK (2026-12-07)

**The facts put to the owner** (B361's research and its bench at the glacier's south view): the research's law (the trees' deep
layer the smaller of the climate's need and the ground's store below the grasses' roots, `docs/investigation/2026-12-06/
rock_forest_sources.md`) benched with the rock's store bracketed at 0, 150 and 1 000 mm changed nothing there — those trees grow in
Walter's WET regime (rain and run-on 1.5–2.7× what the grasses can use under their light: they need no stored water), and the 16 m
soil law the canopy law reads finds soil on their cells (the topsoil full). The ground is drawn as bare rock only because the 8 km
node law marks a node wholly bare past `E/P₀ = 2` (DiBiase 2012) at Tennessee Valley's `P₀` 77 m/Myr or past tan 35°, while the 16 m
soil law uses the Oregon Coast Range's 268 m/Myr: two soil laws disagree, not the trees and the rock.

**Ruling** (the owner): **"16 m soil law decides"** — WHEREVER THE 16 m LEVEL IS HELD, ITS STEADY-SOIL LAW DRAWS EACH CELL'S BARE
ROCK (no steady soil: the potential at or under nought, or past the creep's critical slope); the 8 km node's step stands only where no
fine level exists; the ground and the trees read one soil. Benched with renders.

## B363 — ONE SOIL KEPT; ITS TWO DRAWING DEFECTS CURED (2026-12-07)

**The facts put to the owner** (`one_soil_sheet.jpg`, the glacier's south view, the control `VD_BENCH_NODE_ROCK=1` beside one soil):
the forest is unchanged (the far tiles' median 5 344 trees against 5 352: its trees stood on soil by the 16 m law all along); the
near dry ridge turns from grey rock to flat brown bare soil with few plants, and the law's isolated bare cells (sharp crests, knobs)
draw as soft pale blotches — the look B226 rejected.

**Ruling** (the owner): **"Keep, cure both"** — ONE SOIL STAYS THE DEFAULT; THE OUTCROPS DRAWN AS THE LAW'S OWN COHERENT ROCK (no
blurred blotch) and THE BARE SOIL'S LOOK AND PLANT COVER read on the open ground (why the ridge carries so few plants under the wet
regime) — cured by law, renders before and after at the same poses.

## B364 — THE FAR RING OF THE VERY TREES TO 18 km (2026-12-07)

**The facts put to the owner** (`far_day_sheet.jpg`, the glacier's south view: where this work began, the first far pictures, today):
the forest stands to the horizon with no comb and no bare belt; the far relief march is off by default (its comb at the ring's edge,
the shrubs' belt bare under its trees-only raster); the term's layer counts the star's path on the ground's slope. What stays flat is
the forest past ~8 km: the far ring of the law's own trees (their 8 m clumps and gaps) ends there and the mean past it has no
texture; the sun 65° up behind the eye flattens a forest in reality too. The brown near ridge is lawful: the shrubs over the dormant
season's straw floor (the shrubs' own season registered: always leafed today).

**Ruling** (the owner): **"Ring to ~18 km (Recommended)"** — THE FAR RING OF THE VERY TREES REACHES 18 km (where a pixel's short side
passes three far texels and the clumps' texture is gone by the pixel), each far tile past the pictures' 8 km its raster alone (no
pictures); ~5× today's far placement (~9 min of filling after login on this Mac, ~140 MB of tile textures); renders before and after.

## B365 — THE FAR TREES' FLICKER: THE MEASURED SHADE, THEN NO SUB-PIXEL PICTURE (2026-12-07)

**The facts put to the owner** (the owner: "do we have a flicker effect when we move, come closer or distance? It should be very
seamless"; `flicker_maps.jpg`, `least6_zoom.png`): at a still eye the far pictures twinkle — 921 pixels step 4+ levels in 4 s at
the glacier's south view, nearly all in the forest at 2–6 km, in the reconstruction's 18-phase jitter cycle: at three pixels of the
reference rows a far conifer stands ~1 render pixel wide. Six pixels cut it to 58, but past ~3 km the pictures go and the ground's
term reads far darker, because past the near ring the pictures receive no shadow map (near the eye, shadowed, they read as the term).

**Ruling** (the owner): **"Measured shade (Recommended)"** — as the grass's fold (B314): THE NEAR PICTURES' DARKENING UNDER THEIR REAL
SHADOWS MEASURED IN THE GAME by the view's zenith and the sun's side, applied to the far pictures past the shadow maps' reach; THEN
NO PICTURE UNDER ~6 PIXELS (the term draws them); then the flights (approach, recede) judged.

## B366 — THE FAR TONE GAP'S CAUSE FIRST (2026-12-07)

**The facts put to the owner:** B365's premise refuted — the near pictures' shadows darken them at most ~3–4 % (the bench that clears
their receiver bit also brightens their blue facing the star: more than shadows changes); the facets' spread kept on the far pictures'
star light darkens them ~5 %; the eye's adaptation exposes each render by its own view (the pictures' render 0.928× the term's) — at
equal exposure the far pictures read the term's 1.2–1.4× at 2–8 km against ~1.0 near at the same zeniths: the gap grows with distance,
so no fold by zenith alone hands over seamlessly.

**Ruling** (the owner): **"Find the cause first (Recommended)"** — bench which side is wrong at 3–5 km (the pictures by their pixel
size: the far branch's one frame at a clamped level, the reconstruction's clamp on sub-pixel crowns; the floor seen between small
pictures; real meshes as the truth where affordable), cure the wrong side by law, then no picture under ~6 pixels; renders.

## B367 — THE CROWNS' OWN SHADE (2026-12-07)

**The facts put to the owner** (B366's bench, `oct_lambert.py`): at equal exposure the far pictures read the ground's term 1.5× on the
3–5 km slopes, with or without the reconstruction; the pack's foliage normals face up (+0.8), so a picture lit by its normals alone takes
2–4.5× the direct light the crowns' table's Cycles bake gives the same crown at the same view and star (fir at view 65°: 0.82–0.41
against 0.23–0.47; near one only at the hot spot) — the crowns' own shade, path-traced in the table, absent from the pictures and from
the meshes past the shadow maps' fine cascades (54 / 216 / 868 / 3 476 m bounds; 2.6 / 10 / 42 / 170 cm texels).

**Ruling** (the owner): **"Crowns' own shade (Recommended)"** — EACH TREE'S STAR LIGHT SCALED BY ITS OWN BAKE'S SHADE: its kind's Cycles
light over its variant's unshadowed light at the view and the star, the far pictures whole, the meshes and near pictures from where the
shadow maps stop resolving branches (~200–900 m); forests from afar darker and deeper as the term draws them; then no picture under ~6
pixels; renders before and after for the owner's look.


## B368 — THE PLANTS' FOLDS DROPPED, THE NEAR PLANTS BY THEIR BAKES' LIGHT; THE EYE'S RECOVERY RESEARCHED (2026-12-08)

**The facts put to the owner** (the flight toward the glacier range flown again at fixed exposure, with and without the folds, paired by
the eye's position; `terrain_believability_status.md` 2026-12-08): the end-of-flight light-up is the eye's adaptation — the snow ridge
fills half the view, the exposure halves and returns within ~0.3 s (τ 0.1 s both ways); at fixed exposure there is no jump. The
colour change on the approach is the grass's fold (B314) and the shrubs' fold (B323): on this flight the slopes are the far terms alone,
each times its fold by the view's zenith and the star's side (grass 0.3–2.0, shrubs 0.6–2.4) — the ground 1.08–1.43× brighter and
redder by where the eye stands — and both folds multiply the whole pixel (the snow, rock and soil with them: the shrub belt's snow
cream). The folds' swings are the near meshes and clumps lit without their own shade (B367's cause); the willows' baked normals light as
a billboard (0.6–0.75 of a plane's light with the star behind, ~0.01 facing it).

**Ruling** (the owner): **"Drop folds, fix near (Recommended)"** — THE FAR GRASS AND SHRUBS BY THEIR BAKES' OWN LIGHT (as the trees');
THE NEAR SHRUB MESHES AND GRASS CLUMPS TAKE THEIR OWN SHADE (B367 extended), the willows' normals rebuilt so their light can follow;
the on-foot handovers (shrubs ~200 m, grass ~80 m) measured; renders before and after. **"Research the recovery (Recommended)"** — THE
EYE'S PUBLISHED TIME COURSE WHEN THE LIGHT FALLS (the pupil's dilation, the eye's recovery) found and benched on this flight, pairs
before any change; B334's law stands until then.

## B369 — THE EYE'S SLOW LOOP RESEARCHED BEFORE ADOPTION; THE SHRUBS' TERM BENCHED FOR ITS CAUSE (2026-12-08)

**The facts put to the owner** (B368 built on the bench; the status file 2026-12-08): the folds dropped — the flights hold their tone,
the shrub belt's snow white again; the eye's two loops (Snippe, Poot & van Hateren 2000) flown at τ₂ 30 s halve the snow ridge's dip and
its light-up (−1.38 → −0.74 stop); τ₂ has no published value (bounds only: over 1.6 s), and the loops make a dive settle over seconds
(B335's approved look). On foot at the plateau the shrubs' own shade is right but the shrubs' term differs from their meshes: from above
the meshes 1.6–1.8× the term (sunlit soil between them, the term an even olive), at a graze facing the star 1.2–1.3× over the 60–220 m
handover (the willows' leaves glowing), the star behind 0.8–0.96.

**Ruling** (the owner): **"Research τ₂, then adopt (Recommended)"** — Reeves 1998's data and Hayhoe 1992's slow process read at source
for a measured τ₂; the two loops stay a bench switch until a measured value binds it, then pairs again (the ridge and a dive).
**"Bench the cause first (Recommended)"** — the shrubs' term (its floor, its seen gaps, its light through the leaves) benched against
the meshes at the plateau's poses; the wrong side cured by law; renders before and after.

## B370 — THE CROWNS' OPACITY BY THE LAW'S OWN SHAPE; THE EYE'S TWO LOOPS ADOPTED AT τ₂ 28 s (2026-12-08)

**The facts put to the owner** (B369's benches; the status file 2026-12-08): the shrubs' term against their meshes at the plateau —
the crowns' light matches, the placement holds its law (cover 0.79, 85 % of the law's crown area drawn); the cause is THE CROWNS' SHAPE:
the term reads each kind's opacity by angle off the pack's native crowns (about as tall as wide), the law draws the shrubs flat (0.7 m
tall, 2.26 m wide), so the term over-shades its floor along the star (~12 % sunlit against ~54 % under flat crowns at the plateau) and
over-covers at a graze. τ₂: no source measures it for a luminance step in daylight; the one fitted slow photopic exponential is Rinner &
Gegenfurtner 2000's 28 s (chromatic steps at equal luminance, 26 cd/m²; their fast phase half, as the two loops'); Baker 1949's
luminance onsets fit 12–57 s; a dive at 28 s stays ~1.3 stops dark after 30 s.

**Ruling** (the owner): **"Opacity by the law's shape (Recommended)"** — THE TERM'S CROWN OPACITY AT EACH VIEW AND STAR ANGLE FROM THE
LAW'S OWN CROWN (its height and width against the bake's crowns'), the bake's top-view opacity and crown light kept, for every crown
kind; the plateau's pairs again with renders. **"Adopt 28 s, marked (Recommended)"** — THE TWO LOOPS THE DEFAULT, τ₂ RINNER &
GEGENFURTNER 2000's 28 s, MARKED a chromatic calibration until a luminance measurement exists; pairs of the ridge and a dive after.

## B371 — THE FILMS' FINDINGS: THE CROWNS' KIND BY THE NODES' WEIGHTS KEPT; THE 128 m LEVEL'S OWN RUN-ON BUILT; THE FAR SNOW'S HEIGHT PLANE DESIGNED (2026-12-08)

**The facts put to the owner** (the descent and glide films, the owner: "film the descent from the orbit to the stand … just to see if
we have any flickering anywhere", then "Proceed with fixes"; the status file 2026-12-08): no flicker from orbit to 8 km nor in the still
hover at the stand; THE FOREST VANISHED while the eye went down through its last few hundred metres (every new tree batch missed its
first frame — prepared after the queue — so a regrouping tile went undrawn: CURED, the batches prepared before the queue, A/B 26 → 0
frames without trees under 400 m); at 3–5 km tile-shaped steps that are TRANSIENT (absent once the ground is whole: pieces drawn before
their 16 m tiles land — the 128 m law reads the forest 0.08 thinner, RMS 0.117 a 128 m cell; the 128 m tile's own run-on 0.051); the
crowns' kind took the FIRST node holding a stand (a step along the node grid wherever neighbouring nodes hold different kinds) — the
two heaviest kinds by weight × stems now blended (no visible edge removed at these poses, the forest's look changed: fewer orange sunlit
gaps, smoother grey-green); from 100–200 km the snow and rock edges straight facets (the snow line on the far mesh's flat triangles).

**Ruling** (the owner): **"Keep the blend (Recommended)"** — THE CROWNS' TWO KINDS BY THE NODES' WEIGHTS the default (`Field::stand_pair`,
the shader's `code_a`/`code_b`). **"Build it, then pairs (Recommended)"** — THE 128 m LEVEL'S CANOPY WITH ITS OWN RUN-ON, the fold
measured again and its cost, renders of the descent's 3–5 km stretch before and after. **"Design and price it (Recommended)"** — THE
FAR SNOW'S HEIGHT PLANE (the finer ground's height over the drawn triangle, the snow and rock lines on the ground's own height): a short
design with its memory and frame cost, the owner's word before building.

## B372 — THE GROUND'S COLOUR BY DISTANCE: ONE BARE-ROCK LAW AT EVERY LEVEL BY THE FOLD; THE CANOPY STANDS IN UNTIL THE TREES COME (2026-12-09)

**Asked** (the owner on the descent film with the fixes: "on the high orbit the colours of the ground are different, then on closer look,
and when we come closer it's even more different, as soil has different Color … we have to find the generic cure, that works for the
whole game"). **Measured** (the status file, 2026-12-09): one ground footprint on the descent's line, the ground whole, no air, fixed
exposure — one colour from 1.15 to 23 km, PALE GREY ROCK from 69 km out; in the film the jump at 6.3 km to pale grey is the LOADING
stand-in (+18 % at 2.1 km against the whole ground, the forest absent but for the built trees' tiles). ONE ROOT: the bare share is the
16 m steady-soil law only where the client holds the 16 m tile (B362); elsewhere — a place still loading, far pieces, the server's far
shares — the 8 km node's step, which reads these valleys as all rock; and inside ~7 km the ground draws no canopy term, so a trees' tile
not yet built leaves bare floor. The air's blue veil from orbit is the air's law (kept).

**Ruling** (the owner): **"Fold by law (Recommended)"** — EVERY LEVEL'S BARE SHARE (and the cover that follows it) IS THE 16 m SOIL LAW'S
FOLD: where the 16 m tile is not held, its expected bare share from the coarser ground's own fields — on the client's texels and in the
server's far shares — benched against held 16 m tiles first (the fold's error a reading), renders at the same distances before and after;
the node's step retires as the drawing's bare share. **"Canopy stands in (Recommended)"** — WHEREVER A PLACE'S TREES ARE NOT BUILT YET,
at any distance, the ground draws its canopy term whole until they come (client only), judged by a loading film before and after.

## B373 — THE ROCK BY THE EROSION RATE AT EVERY LEVEL; A FINER PIECE ONLY WHEN COMPLETE (2026-12-09)

**Measured** (B372's bench on six stands): the 16 m soil law finds almost no bare rock on today's ground — 0.00 % of the hillslope at
four mountain and belt stands, 0.25 % and 1.63 % at two more — because on a steady hillslope the soil's loss equals the place's
lowering rate and the crest curvature that carries it (`E/κ`, Hurst et al. 2012: ~0.17 1/m at 0.5 mm/yr) is under a 16 m cell; the
node's step uses that identity itself (`E/P₀ ≥ 2`) with Tennessee's P₀ against the soil law's Oregon (B227 Q1: one body, Oregon). A fold
of today's 16 m law would draw every mountain as soil at every distance. A third loading defect: a piece whose nodes have not come is
drawn with today's paint (flat brown, no canopy) and covers its complete parent until rebuilt (the 0:41/0:45 stair-steps).

**Ruling** (the owner): **"Erosion-rate law (Recommended)"** — ONE LAW AT EVERY LEVEL: bare where the place's lowering rate passes the
soil's production limit (rock lowering past Oregon's P₀ — the soil law's own line, `D ≥ (ρr/ρs)·P₀` in the soil's units; CORRECTED the
same day: the ask's "(ρr/ρs)·P₀" read the soil's units as the rock's) or its slope passes S_c, the rate read at the finest level held; the trees stand
only on its soil; rock maps and renders on the six stands first (amends B362's "the 16 m soil law decides": the law's crest loss by the
rate where the cell cannot resolve it). **"Only when complete (Recommended)"** — A FINER PIECE REPLACES ITS PARENT ONLY WHEN ITS WORDS
ARE COMPLETE (never today's paint or unheld nodes over a complete parent), on every body and rung; a loading film before and after.

## B374 — THE SOIL'S PRODUCTION BY THE PLACE'S CLIMATE (2026-12-09)

**Benched** (B373's rate law, `soil_bench`): with one Oregon P₀ the descent's forested glacier valley (its nodes' rock lowering
0.48–2.89 mm/yr) is bare rock (100 % of the hillslope; saving the hollows a 16 m salt-and-pepper, 53.5 %), the slow stands soil; fast
wet mountains on Earth (Taiwan, the Southern Alps) are soil- and forest-mantled because soil production rises with warmth and rain
(Larsen et al. 2014). **Ruling** (the owner): **"Production by climate (Recommended)"** — THE SOIL'S PRODUCTION RATE BY THE PUBLISHED LAW
OF ITS CLIMATE (temperature, rain) at each place in place of one Oregon constant, researched at source first, then the six stands
benched with maps and renders; the rock where the erosion outpaces that place's own soil formation (amends B373's line).

## B375 — THE BARE SHARE BY THE LANDSLIDES' FORM, A DERIVED LAW, MARKED (2026-12-09)

**Researched** (read at source by an agent): no paper publishes the bare-rock share as a function of `E/P₀`; the one fitted relation is
Neely et al. 2019's ramp in the catchment's mean slope (EPSL 522:186; 35° → 49° San Gabriels, ~28° → 56° San Jacintos by fracture
spacing), which gives no rock on ground the solves hold under tan 35°; DiBiase et al. 2012 (ESPL 37:855) and Neely 2019 give the rock's
share against the erosion rate as points (gradual, "considerable scatter"); Larsen et al. 2014 and Heimsath et al. 2012: soil persists
where erosion passes production, landslides carrying the excess. **Ruling** (the owner): **"Landslide form (Recommended)"** — THE BARE
SHARE `f = 1 − exp(−k·max(0, E/P₀ − 1))`, a DERIVED LAW (a place is bare when a landslide stripped it within the time its soil needs to
cover it again: landslides at `(E − P₀)/d`, the cover regrown in `(ρs/ρr)·h_c/P₀`, so `k = (ρs/ρr)·h_c/d`), MARKED as derived; its
constants named Earth calibrations (h_c ≈ 0.1 m the cover's depth, d ≈ 0.7 m the landslides' depth: k ≈ 0.07; the San Gabriels' REI
fit k = 0.068 ± 4.4 points; ~30× across Earth's ranges, stated); `P₀` by B374's climate law; one law at every level.

## B376 — THE LANDSLIDES' ROCK THE DEFAULT AT EVERY LEVEL (2026-12-09)

**Rendered** (B375's bench, `client-v22-b376`): from 2.1 km on the descent's line the forested glacier valley becomes a rocky
mountainside (rock on the ridges and convex ground, soil and scattered trees in the hollows); from 173 km nearly unchanged; the stand and
23 km stopped by the memory watchdog. **Ruling** (the owner): **"Yes, finish it (Recommended)"** — THE LANDSLIDES' BARE SHARE WITH THE
SOIL'S PRODUCTION BY CLIMATE IS THE DEFAULT AT EVERY LEVEL ON BOTH HOSTS (the node's law in the generator, the server's far shares
refolded), placed over the fine cells by the ground's own fields (B362's one-soil line retires as the drawing's bare share), the trees on
the soil it leaves; the memory cost cured; the blotchy patches smoothed by the ground's own fields; the stand and the descent rendered again.

## B377 — THE COARSE RUNGS' CANOPY FROM THE SERVER'S FOLD OF THE RUN-ON (2026-12-09)

**Measured** (the owner: *"Build fixes for descent loading problems"*; `client-v22-b380`–`b380e`): THE LANDING CURED (the eye's own column
first, the cover over a low eye sunk: the real ground from the first frame); THE HOLD (an incomplete piece never replaces a complete one)
built but never engaged on the descent. THE STAIR-STEPS' CAUSE: the canopy term off, they vanish; a piece's words never change on a
rebuild; the canopy cover depends on the data a piece read — over the stand's 6.6 km square rungs 6–8 read the 16 m plane and the 128 m
level's run-on (crowns 0.51–0.63), rungs 9–13 the 128 m FAR COPIES' heights alone (no run-on, no topsoil: 0.30–0.38) — so the coarse
pieces standing in during a descent draw half the forest (beige blocks), and past the 128 m tiles' ask edge the far rungs keep half the
forest for good (hidden within 18 km by the far trees' rasters). **Ruling** (the owner): **"Server folds the run-on"** (over the
recommended client law of the drainage areas' distribution and a hold) — THE PLANET'S SHARD FOLDS THE RUN-ON LAW'S INPUTS OF EVERY 128 m
CELL INTO THE FAR COPIES (SL6 YES: a new plane in the far copies), so a far texel reads the same law as the near ones; every land 128 m
tile solved again (the advance calculation) with a new fine version; renders of the descent before and after. **Built** (2026-12-10, `docs/investigation/2026-12-09/runon_fold_design.md`): the topsoil's capacity MEASURED to change no crowns (only
the run-on crosses: eight class counts by ⌊log₂ A⌋ a far-copy cell, levels 2–5); the fold MEASURED to reproduce the near law (ratio
0.999–1.003 at rungs 6–16); the records' new forms (finished 7, range 8) and `PROTO_MINOR`/floor 47; the halo the neighbours' finished
ground (as the client reads); THE SIZE MEASURED on 64 real tiles: a tile's far copies 28.7 → 94.3 KB, the whole record +17.9 %, the
planet's store +3.5 GB; NO NEW FINE VERSION (the heights do not move: the advance solves again the tiles whose record owes the fold,
the 16 m tiles and the disk caches stay).

## B378 — THE FOLD'S RE-SOLVE BY REGION FIRST (2026-12-10)

**Measured** (B377's re-solve, `front_renders/advance_b377.sh`, all ten cores): the first 20 minutes ~10 s a 128 m tile a thread, then
26–38 s as the front reached the mountains (the rivers' laws' full cost, B353) — about TWO DAYS for the planet's 53 674 land and shallow
tiles (not the 9.5 h first stated: that was B269's world, before the rivers' laws; the version-22 world was never precomputed), the
machine held meanwhile. **Ruling** (the owner): **"Region first (Recommended)"** — THE TILES ROUND THE DESCENT'S STAND RE-SOLVED FIRST
(the advance's region: `VD_ADVANCE_AT`, `VD_ADVANCE_RADIUS_KM`, a run's control) and the descent filmed with the fold for the owner's
look; the planet's other tiles later, ideally after the owed world-solve speed (D-SOLVE-SPEED, B358).

## B379 — THE CANOPY PLANES TABULATED AND BUILT AHEAD (2026-12-10)

**Measured** (the owner on the descent film: *"Patchy details loading is very bad at the moment. What can we do?"*; `client-v22-b382`,
macOS `sample` of the client for 20 s at 3.2 km on the descent): all five terrain workers 85–100 % in `material_map_at → Field::texel →
mean_parts → square → canopy_plane → parts_on → walter → deep_share` — the canopy plane (the forest law at each of a 16 m tile's 262 144
cells) built lazily inside a piece's build, seconds each; a piece 0.6–1.9 s below 15 km against 0.11–0.14 s after the landing (the planes
then held), ~4 500 pieces pending at the touchdown. THE STAIR-STEPS' CURE (the crown kinds blended across their texels) and THE LANDING's
open case reported beside. **Ruling** (the owner): **"Tabulate + ahead (Recommended)"** — THE LAW TABULATED ONCE PER NODE over the inputs
that vary within it (the water by its run-on, the temperature by its height, the topsoil, the dry share as a factor), each cell read by
interpolation, its error measured against the exact law first; AND THE PLANES BUILT AHEAD on their own threads as the tiles arrive, a
piece never waiting (the 128 m run-on reading until its plane lands); the same descent filmed again.

## B380 — SPEED-AWARE LOADING (2026-12-10)

**Measured** (B379 judged on the descent, `client-v22-b383`): a piece below 2 km 84–89 ms (from 0.5–1.4 s); pending at the touchdown
3 054 (from 4 789); the 600 m patches gone; coarse pieces still stand at 2 km; 500–1 100 builds a descent discarded (built for places the
eye had passed). **Ruling** (the owner): **"Speed aware loading please"** — THE GROUND ASKED FOR WHERE THE EYE WILL BE (B86 item 4's
send-ahead on the client's side, on F9's bounded ask): the pieces the eye will have left before they could land are not built, the ones on
its path are asked first; judged on the same descent (pending at the touchdown, discarded builds, the film).

## B381 — THE WORLD SOLVE'S SPEED TAKEN UP (2026-12-10)

**Context**: B368–B380 committed and pushed (`9f4ee315`); the plan's Step 4 holds the planet's precompute with the run-on fold (~1½–2
days on this Mac), the other bodies' fine levels and the freeze behind the owed fast solve (D-SOLVE-SPEED, B358). The owner asked what a
fast solve is: the same laws and, where possible, the same bytes, computed faster — the byte-keeping cuts (a tile's buffer solved once
for its neighbours ~10 %, the rivers' laws only on the links a tile reads ~10–15 %) and THE ROUNDS' CONVERGENCE (today's damped iteration
closes ~3 % a round and stops on the step with 79–95 of ~144 nodes > 50 m off their hold — a world change, the owner's look by side
views). **Ruling** (the owner): **"Yes, let's improve it"**, **"And then improve solve speed"** — THE WORLD SOLVE'S SPEED NOW: the
byte-keeping cuts first (bench `examples/l1_speed.rs`: digests and timing), then the rounds' convergence with side views for the owner's
look; the playable target of the study (§5: a first arrival's final ground in ~30 s, a planet's 128 m level in 1–2 h on a production
server, overnight here, the 8 km world under 30 min).

**Then** (2026-12-10, after the cuts were checked — every digest HEAD's at both fine levels, a 128 m land tile −16 % on ten threads,
one tile 2.3–2.5× on its own threads, the 16 m solve unchanged after the tree's early exit was restored; `world_solve_speed.md` §8):
**"Commit and push"** — B381's byte-keeping cuts committed and pushed. On the next lever the owner asked: *"What would result in the
best possible quality, while being performant? I don't want to compromise on quality"* — answered in the session (no lever that lowers
the quality; the levers that keep every finished byte first).

## B382 — THE RUNGS' BLENDING IN TIME: THE TWO CURES THE MEASUREMENT FOUND (2026-12-12)

**Context**: the owner after B381: *"Please continue with the terrain plan, don't compromise quality, make sure that we have seamless
experience. Maybe we should include rungs blending, so the change even more seamless?"* The materials' blending in time was built behind
`VD_WORDS_RAMP=1` and measured at two still stops after the glacier valley's descent (`docs/investigation/2026-12-11/rung_blend.md` §6;
the report "Rung Blending Results"): no strongest jump was a material switch. The seen pops at the 2 km stop were (1) a piece drawn on
the coarser ground in plain paint rebuilt on its final ground in one frame — a rebuild enters whole, its shape and paint at once — and (2)
trees along a ridge appearing with their batch. **Ruling** (the owner, on the proposal to keep the words' ramp off and build both cures):
**"Let's try"** — (1) A REBUILT PIECE RISES FROM ITS OLD BUILD'S DRAWN SURFACE over the arrival ramp, as an arrival rises from its
stand-in, its light and paint fading from the old build's; (2) THE OBJECTS (trees, shrubs, grass, rocks) FADE IN over the same half
second when their tile first draws, the ground's canopy term giving way to them; the words' ramp stays behind its switch, off; judged by
three runs a side at the 2 km stop (the jumps the eye's rule reads over level 30) with the descent's frame cost, before either becomes
the default.

## B383 — THE LOADING'S PLAIN PAINT AND ITS STEPS; TILES AHEAD (2026-12-12)

**Context**: the films of B382 (desc16on/desc16off: the same descent as desc15 on one build, the cures on and off, each from an EMPTY
tile cache — a first visit; desc15 had read every tile from the disk cache of earlier runs). The owner: *"Why we didn't have the adaptive
preloading? Do we have it turned off? During descent in both cases we didn't have any assets or details loaded till first vegetation
blended. Maybe we should blend it earlier? Also there are areas visually different and not blended into each other which look like
steps."* Answered: B380's speed-aware loading prunes the passed pieces and asks the path first; asking ahead is off (measured worse);
until a place's own tile lands its pieces stand on the coarser ground drawn in PLAIN law colours (no texture map, no vegetation term),
and a textured piece beside a plain one meets it at the piece's straight edge with another surface — steps (against B227 and B233).
**Ruling** (the owner): **"Agreed, but make all generic, so the cure works on every planet, not only on home"** — (1) NO PLAIN PAINT:
a piece without its own level's tile paints from the coarser words it holds — the same look, only coarser (B227); (2) THE TILES FETCHED
AHEAD along the eye's path (tiles, never extra pieces to build); (3) judged by two films, a first visit (empty cache) and a return
(warm cache). EVERY PART GENERIC: one rule for every body with ground — planet or moon, wet or dry — from the data every realm ships,
never a home-planet case.

## B384 — THE LOADING'S STEPS DIAGNOSED: THE STAND-IN MATCHES THE FINISHED LOOK (2026-12-12)

**Context**: B383's first-visit descent filmed with every piece tinted by its state (`VD_DEBUG_PIECE_STATE=1`): the flat, bare
areas and the square-edged steps were FINISHED pieces (their maps on the whole ground), drawing the vegetation's STAND-IN (B372: the
canopy term whole where a place's plant tiles are not built yet) — one flat mean of trees and floor, its tone not the finished
drawing's, so each tile's square edge shows; the plant tiles are built only within ~2.5 km of the eye, nearest first; high up, a bare
patch inside forest steps like a grid (the far levels' cover read from coarse cells). Of 12 759 pieces the descent built, 956 rough,
1 941 without a map — none of those in the frames. **Ruling** (the owner): **"Agree with the order. Again, should be generic and work
for any worlds and planets"** — (1) THE STAND-IN MATCHES THE FINISHED LOOK at every distance (its mean the finished trees' and floor's
as the game draws them, measured from the game's own drawing as B314 measured the far grass; its detail from the textures), (2) THE FAR
FOREST'S EDGE FROM THE GROUND'S OWN FIELDS, smoothly (B233), (3) THE PLANT TILES BUILT AHEAD along the eye's path and THE GATEWAY'S TILE
LEAD BY THE MEASURED DELIVERY TIME (not a fixed 4 s), (4) judged by a first-visit and a return film. EVERY PART GENERIC: the plants'
own assets and each body's own laws, any world and any body.

## B385 — NO PLANT TILE EVER SEEN LOADING: THE PLACEMENT LAW AS ONE STATELESS, READABLE FUNCTION (2026-12-12)

**Context**: B384's measurements — the vegetation stand-in's tone matches the finished look (1.01× at the 2 km stop) where its far
tile is held, but the client places every tree of every tile itself (~1 s a 256 m tile on half the cores), so on a first visit the
pattern arrives tile by tile and the far tiles come last; ordering them first was worse near the ground (reverted). The disk cache holds
the ground's tiles (B86), never the placed plants. **Ruling** (the owner): *"I need a fully seamless experience, so we don't see any
tiles loading at all. If we need to use cache - go for it, but it should not be a seam - all generic and reusable"*; then **"Write the
design. Also think that the placement law will be used by physics later, so this law should be readable and reusable"** — A DESIGN
(with reviews, before any code) of THE PLANTS' PLACEMENT AS ONE STATELESS FUNCTION of place and the ground's own data: every tree,
shrub, grass clump and rock answerable anywhere at once, the far pattern drawn from the same function on the GPU and the near meshes on
the CPU (the very same plants — B301's "the very trees only" kept), the disk cache only an invisible speed-up; the law READABLE AND
REUSABLE — one library the server's physics can read later (SL10: one generator, both hosts, no drift); the laws' measured outputs
(density, sizes, kinds, clumping, young trees round their parents) kept and shown against today's forest in renders.

## B386 — THE SHARD COMPUTES THE PLANTS; THE CLIENT DRAWS WHAT IT IS SENT (2026-12-12)

**Context**: the B385 design's revision 2 (`docs/investigation/2026-12-12/stateless_plants_design.md`, two reviews answered) asked
four questions. **Rulings** (the owner):
1. Q1 (the run-on, an SL6 ask): *"All should be computed by shard - we also will use those for interaction and collisions"* — THE
   PLANET'S SHARD COMPUTES the plants' law's fields (the run-on routed over its whole neighbourhood, the canopy planes) AND THE PLANTS
   THEMSELVES (trees, shrubs, rocks), stored with the solved ground; the same records serve interaction and collisions later. The
   crossing to the client is approved in principle; each part's size measured and stated before it is built (B342's form).
2. Q2 (where a plant's existence is decided): *"Optimise for server use if it will be transferred to client"* — the law runs on the
   shard's CPU, optimised for the server's use; its results cross to the client, which draws them (no client placement, no GPU copy of
   the law; SL10 untouched).
3. Q3: **"Yes, take it on"** — B86 item 6 joins this design: the shard solves the eye's predicted path's 16 m tiles (and their plants)
   ahead of it, on any body, by the measured delivery time.
4. Q4 (the law's inputs under the float fence, a small world change): **"Discuss first"**.

## B387 — GRASS AND LITTER CROSS AS THE SHARD'S FIELD; THE FENCE'S QUESTION ANSWERED BY THE RULES (2026-12-12)

**Context**: the B385 design's revision 3 (the shard computes the plants, B386). **Rulings** (the owner):
1. Q5: **"Field + client hash"** — grass and litter (~10⁷–10⁸ clumps a 16 m tile) cross as the shard's field (share, season, kinds per
   cell); the client draws the clumps from it by today's per-cell hash, as decoration (never collided; trampling, if it comes, is live
   state as a diff).
2. Q4 (the float fence): the owner asked *"We agreed on integers only, right? Or I misunderstood?"* — revision 3 had recommended
   keeping the plants' native floats because the shard stores its results; that was out of line with F7 (the recipe integer-only)
   and the generator's float fence (`crates/terrain/clippy.toml`), which every law inside `vd_terrain` obeys. Corrected (design §8):
   the plants' continuous laws under the fence (`Gf`), every decision in integers; the owner's word on that plan owed.

## B388 — THE PLANTS' LAWS UNDER THE GENERATOR'S FENCE, EVERY DECISION IN INTEGERS (2026-12-12)

**Ruling** (the owner, on B387 item 2's corrected plan: **"Agree"**): the plants' continuous laws (Walter's two layers, Cai's green, the
root zone, the run-on, the stands' allometry, the rocks' size law) move into `vd_terrain` under its float fence (`Gf`; no platform
transcendental, no `min`/`max`, no `mul_add`); every decision is an integer (the draws and candidates, the thresholds against shares
quantised once, the clumping's kernel sums, the positions and feet) — the same plants on every machine and core count, read from the
store or computed again; the forest's last bits move once (trees on decision boundaries), shown in before/after pairs; no per-process
switch changes stored content.

## B389 — THE ROCKS CROSS AS THE SHARD'S FIELD, COMPUTED BY THE SAME FENCED CODE ON BOTH HOSTS (2026-12-12)

**Ruling** (the owner, the design's revision 4 Q6: **"Field + shared code"**): the rocks (a Poisson count per 1 m cell from a hash,
sizes by the measured Weibull law) are not sent one by one — the shard's rock field (bare rock, talus, channel stones per cell) crosses,
and the client and the shard compute the same rocks from it by the same fenced generator code (B388), checked byte for byte (SL10);
the physics collides with exactly the rocks drawn. The design (`docs/investigation/2026-12-12/stateless_plants_design.md` rev 4) has
no question left; P0 (the bench) next.

## B390 — THE TREES' FACTS COMPUTED ON BOTH HOSTS; THE SHRUBS' WASTED PASS CURED NOW (2026-12-12)

**Context**: P0's first numbers (the design §7a): a forested 16 m tile holds 4.36 M trees, 17 MB as full records, 83 % of it each tree's
facts; today's placement spends 69 % of its time in the shrubs' pass over forest cells whose shrub share is nought. The owner asked
*"What if we will cut the trees later? Would it be better to compute only on the shard?"* — answered: a cut, a stump, a fallen log,
regrowth or a planted tree is always the shard's live state, sent as a diff by the tree's identity, in either option. **Rulings**:
1. Q7 **"Computed on both"** — the shard decides which candidates stand (the clumping) and only that crosses (~2.9 MB a forested tile);
   each standing tree's static facts (kind, height, stem, crown, dead, turn) are computed by the client and the shard from the tree's own
   candidate draws and the shipped field by the same fenced code (SL10's byte gate); every change is the shard's diff.
2. **"Yes, now"** — the shrubs' pass is cured in today's client now: skipped exactly where the field's shrub share is nought, the bench
   proving the same plants before and after; the same cure carries into the shard's law.

## B391 — THE PROPER IMPLEMENTATION: THE PLANTS' DESIGN BUILT WHOLE, THE STEPS BY ONE SOURCE (2026-12-12)

**Context**: the first-visit descent film with the shrubs' cure (desc19on): the trees' tiles 2.8× faster (median 936 → 339 ms) but the
far view still flat in places and stepped — the owner: *"In the far view part of the green was not loaded"*, then **"And again steps are
visible. But trees were ok loading. Let's do a proper implementation please"**. **Ruling**: BUILD THE DESIGN
(`docs/investigation/2026-12-12/stateless_plants_design.md`, B385–B390) PROPERLY, NOT INTERIM CURES — the shard computes the plants'
fields and the plants per finished 16 m tile under the fence with the exact sums (B388), stores them, sends them by distance ahead of the
eye (B86 item 6), the client draws; THE STEPS CURED BY ONE SOURCE AT EVERY RUNG — the canopy's fields and the very trees' pattern made
once by the shard and folded coarser from the finest (B227), never a piece's own mix of whatever sources it holds.

## B392 — STEP 4 NOW: THE CLIENT DRAWS THE TREES FROM THE SHARD'S RECORDS (2026-12-12)

**Context**: steps 1–3 of the plants' design built and proven end to end (154 pieces landed in a live session; a record's memory 7.7
→ 3.0 GB; the gateway's pieces paced); the shard's records 3–5 min a tile live. **Ruling** (the owner: **"Go"**): step 4 — the client's
trees, shrubs and their pictures from the tiles' standing lists, each plant's facts by the generator's one code (B390); today's
placement only where no record has come (the fallback until the lead, step 5).

## B393 — PROCEED TO THE LEAD; OLD FILMS MAY GO (2026-12-12)

**Context**: desc20 (the first-visit descent with the shard's records) looked as desc19 — the record tiles' trees 25 ms against 1.3 s,
the far squares still there (steps 5–6 owed); the film's last segment cut by the memory watcher (swap ~11 GB, disk 7 GB). **Ruling**
(the owner: **"Proceed. You can remove old films to clean the space"**): the build continues (the memory's cause, then step 5's lead,
then step 6's one source); old films and their frames may be deleted for room.

## B394 — THE DESCENT'S TREES FROM THE SHARD ACCEPTED; COMMIT AND PUSH (2026-12-13)

**Context**: desc23 showed the descent's low blocks unchanged by step 6's far-rung cure; desc24 traced them to the trees' supply (the
standing trees sent only where a view read a tile whole; the shard wanting records only there, in key order, one at a time on two
threads). Cured: the standing trees cross within 8 km of a view (`vd_terrain::artifact::trees_within_of_head`, one call on both hosts),
the shard wants its records by distance nearest first, a record 2.2× faster with the same digest (the field read once a point) on four
threads. desc26 against desc24 at the same heights: every near tree tile from a record; at 600 m trees fill the view where the stand-in
stood. **Ruling** (the owner: **"Commit all and push. Looks good!"**): THE LOOK GIVEN on desc26; everything committed and pushed.

## B395 — THE MOUNTAIN FORMS NOT NOW; FINISH THE PLANTS DESIGN FIRST (2026-12-13)

**Context**: asked what is next in the terrain plan ("Terrain: What's Left", Step 4), the list given: (1) finish the plants design
(step 5's lead, step 6's one source with grass and rocks from the shard's fields, the client's disk cache of the records, the record's
next speed), (2) the mountain forms in the game's ground (B214's try, today a shard switch only), (3) the weather step, (4) the rest of
Step 4, (5) the base freeze. **Ruling** (the owner: **"2. im not sure it's needed for now. It looks good now. Start with 1 please"**):
THE MOUNTAIN FORMS STAY A SWITCH (not in the game's ground for now; the ground as it is looks good); ITEM 1 NOW — the plants design
finished.

## B396 — THE NEAR GROUND'S GPU COST AT A LANDING FOUND FIRST (2026-12-13)

**Context**: the rocks by the shard's field and one shared code built (B389), their count read by intensity matching the old law
(~65 k clasts against ~60 k); every film with it (5 of 5) froze 3–7 s at the touchdown and the film's eye flew into the hill. The
profile (a symbol build, `sample`) shows the frame waiting on the GPU (the capture's readbacks in Metal's `Device::wait`); the
earlier good runs already drew 1–2 s frames under 300 m. **Ruling** (the owner: **"Find the GPU cost (Recommended)"**): MEASURE WHICH
DRAWING PASSES TAKE THE SECONDS AT A LANDING (trees, rocks, grass, ground) AND CUT THEM BY LAW WITHOUT LOSING THE LOOK — the freeze
is the game's, not the films'.

## B397 — FIX ALL: THE CLIENT'S MEMORY, THE EYE FROM ORBIT, THE CLOUDS IN THE FILMS; EVERY FIX GENERIC (2026-12-13)

**Context**: the landing film from 20 000 km (desc37's line) showed the planet blown white (the eye's meter averaging the whole view,
black space 83 % of it: +17 stops), no clouds (the capture scripts' `VD_CLOUDS=0`), the far rungs in blocks, and the client's footprint
at 22–26 GB with no record (the game's, not the capture's). **Ruling** (the owner: **"Fix all, Go"**, then **"Remember that all fixes
should be fully generic and be applicable and used by all planets"**): every defect cured, each generic for every body:
- THE CLIENT'S MEMORY: the packs' textures load for the GPU alone (−4.1 GB of CPU copies) and in BC7 (`surface-import`'s `pack_bc7`;
  `nm/trees/glb7`, `nm/grass/glb5`, `nm/rocks/glb2`: the GPU's images 9.4 → 6.3 GB; the pairs at the stand alike); the standing lists
  packed with fields as wide as each list needs (`StandingList`, every body); `VD_MEM_LOG=1` the reading.
- THE EYE ADAPTS WHERE A VIEWER LOOKS AND ONLY TO WHAT IS VISIBLE (`vd_client::eye_adaptation::fixation_adapting`, amends B334's meter):
  every 1° spot a fixation (Moon & Spencer 1945's adapting luminance, Ward Larson et al. 1997 eq. 8–9), weighted by Clarke & Tatler
  2014's fixations on a screen, a spot under Crumey's threshold of its glare no fixation; from 20 000 km +0.5 stops (was ~+17), at the
  stand a quarter stop darker; `VD_EYE_FIXATION=0` the control.
- THE FILMS WITH THE CLOUDS ON (`CAP_CLOUDS=on`).

## B398 — THE FAR RUNGS AS THE FOLD OF THE SOLVED GROUND; SL6 YES (2026-12-14)

**Context**: the design `docs/investigation/2026-12-13/far_rungs_fold_design.md`: every land and shallow 128 m tile is solved
(`examples/fine_census.rs`: 53 674 of 53 674), yet from ~3 000 km up every piece stands on the 8 km world (the piece tint all rough;
the tiles serve rungs 7–12 only); rung 12 beside rung 13 in two shadings and two tones of sea along the pieces' straight edges (W16,
B227, B233); over the deep sea rung 12 never builds. **Ruling** (the owner: **"Yes, build it (Recommended)"**): SL6 YES — THE PLANET'S
SHARD FOLDS ITS SOLVED GROUND ONCE PER WORLD VERSION into one record per 8 km node (the mean visible surface, the wet share, the
relief's shade, the materials from the fine level) and ONE BIT PER 128 m TILE (the advance's set), ~4–6 MB coded, kept in the player's
disk cache; the client reads it from rung 13 up, and rung 12 over a tile the advance never solves reads the rows; ONE MACHINERY FOR
EVERY PLANET AND MOON; the far lakes' list retires into it; stills at 20 000 km, 3 000 km and 400 km and the orbit film before and
after.

## B399 — THE FAR RUNGS' WORDS PER GEOMETRY CELL, COMPUTED BY THE SHARD; SL6 YES IN PLACE OF THE RUN-ON (2026-12-15)

**Context**: the owner on the 3 000 km still: "quite a lot of parts are blurred … The only thing that should blur the view is the
athmosphere" → "Yes, let's try that. Please remember, only generic solutions that works for any planets or objects". MEASURED (the far
design §12): the relief's shade at the pixel at every height, the colours and the crowns 4–14 pixels wide from 400 km up (the material
texel spans 3.875 geometry cells; the 8 km rows and the 32 km folds behind it), the rungs' seams 27–42/255 from rung 11. Asked who
computes the far words per geometry cell, the owner: **"B"** (the planet's shard, once per world version; the client only draws).
MEASURED for the ask (§13, all 55 358 stored 128 m tiles): the canopy law's seven parts, the bare rock placed by the soil law and the
rock by the outcrop rule at each far copy cell (512 m–4 km) cost 41.9 KB a tile; the copies' run-on classes (63.2 KB of their 91.7 KB)
have one reader on the client, the far canopy reading these words replace. **Ruling** (the owner: **"Yes, replace run-on
(Recommended)"**): SL6 YES — THE PLANET'S SHARD COMPUTES EACH 128 m TILE'S FAR WORDS at its far copy levels from the stored copies
(no tile solved again; 0.27 s a tile on one core) and keeps them in its store (+2.3 GB; the run-on stays there as their input); THEY
CROSS INSIDE THE TILE'S FAR DATA IN PLACE OF THE RUN-ON CLASSES (a tile −23 %; the sharp 3 000 km view 17.5 MB against today's blurred
19 MB); the client draws one word per geometry cell from rung 9 up, its own 128 m planes made ahead at rungs 7–8 (B379, no new data),
the 32 km folds only past a 4 km cell under the pixel; ONE MACHINERY FOR EVERY BODY; the rung 8/9 seam (p95 crowns 6, grass 10, bare
16 /255) and the stills before and after judged.

## B400 — THE COVER'S KINDS CHOSEN PER COLUMN AT THE FAR RUNGS (2026-12-15)

**Context**: B399's stills (`docs/investigation/2026-12-13/far_rungs_fold_design.md` §15; the report "Far ground per cell"): the
2 500 km island's pale squares stood before B399 and after it. MEASURED one still a login: the grass's season read at the far copies'
height (no change, kept), the clouds off (the same), the shard's far words' bare rock placed inside each node's square (a real defect,
cured by B376's four-node blend and every tile's words computed again — the island the same), the bench's kind paint: THE COVER'S
KIND (the grass beside the soils under the crowns) chosen per material texel (15.5 km at rung 12) while the crowns stand per 4 km
column — the drawing keeps each class's two heaviest kinds over the four texels round a pixel, so the pair switches along the texel
lattice. A shift of the plants' split per column inside the pair was tried and reverted (the squares unchanged, white specks).
**Ruling** (the owner: **"(B) Kinds per column (Recommended)"**): EACH COLUMN'S OPEN PLANTS', LITTER'S AND SOIL'S SHARES (from the
same sources as its crowns: the 16 m plane, the 128 m planes made ahead, the shard's far words) SCALE THE FOUR TEXELS' KIND WEIGHTS
BEFORE THE TWO HEAVIEST ARE CHOSEN, against the same bilinear field the texels draw (one small plane a piece); pairs at 2 500 km,
3 000 km and 63 km; if the squares stay, option (A) — the far texels' words at the columns' resolution — measured for its cost.
**Measured before the build** (the design §15): the grass term off and the canopy paint's channels showed the squares are the
CROWNS' KIND (broad-leaved beside conifers), a far column's kind code read at its nearest material texel — so B400 is built for the
crowns' kind: each far column's kind by its own nodes, as the 16 m path names it; the squares gone in the pair.

## B401 — A FINISHED TILE'S FAR WORDS FROM ITS OWN 128 m CELLS (2026-12-17)

**Context**: the descent film with every §16 cure (`descent_orbit100on_to_landing.mp4`); the owner: "1:39-1:45 - the rung change
still as wave. Can we blend it? In general, would the blend work better for all far rungs? The rest looks good for now". MEASURED
(`docs/investigation/2026-12-13/far_rungs_fold_design.md` §17): the blend over each rung's whole territory left the pictures 0.7
levels apart and the front the same; the rungs 7–8 words are the client's 128 m law, rung 9's the shard's 512 m law on the far copy
(`examples/far_words_fine.rs`, 40 finished tiles: crowns p95 19/255, grass p95 18/255 at 512 m).
**Ruling** (the owner: **"Shard folds 128 m (Recommended)"**): FOR EVERY FINISHED TILE THE SHARD COMPUTES THE FAR WORDS FROM ITS 128 m
CELLS — the law the near rungs draw, the run-on routed over its finished neighbours' cells as the client's planes route it — AND
FOLDS THEM by land to the far levels, so every rung shows one field, only coarser (B227); a tile with far copies alone keeps its
copy's 512 m law; no new data form. The stated price: a tile's far view changes once when it becomes finished.
**Built**: `tile_words` from any first level (`FirstLevel::level`, `FirstLevel::areas`), `examples/far_words.rs` (`--copies` the
before, `--finished-only`, `--compare`); the home planet's 6 007 finished tiles rewritten (250 MB, 20 min). The front unchanged (§17).

## B402 — COMMIT ALL; THE RUNG 8/9 WAVE DOCUMENTED FOR THE FUTURE FIX (2026-12-17)

**Context**: the wave's carrier not found after four measured changes (§17: the territory blend, B401's words, the detail map's
fine level never coarser than the piece's own, the mean levels asked farther).
**The owner, after the first commit** (which had reverted the last): **"Also push. Let latest fixes be there, don't revert"** → "Push"
— the mean levels' wider ask restored and kept (its bytes unmeasured, owed); the commits pushed.
**Ruling** (the owner: **"Commit all, document for the future fix. What is next in our plan?"**): ONE LOCAL COMMIT of the work since
`56158181` (B399–B401, the descent film's three cures with the clouds' anchor, wind epoch and fade, the far words' 128 m fold, the
detail map's own-level fallback, the territory blend as a bench switch, the diagnostics); THE RUNG 8/9 WAVE OPEN, written up in
§17 with its measurements, the tools and the next experiment.

## B403 — THE FELT AIR UNDER THE SEA'S LEVEL READS THE BAROMETRIC LAW (WQ13; 2026-12-17)

**Context.** The weather step's WP4 (the weather design §18): rain and snow on screen built (W4.1 the rain field from the record's
cover by the convective law's inverse, W4.2 the near drops and flakes, W4.3 the far rain's medium; renders at a raining sea stand,
films sent). W4.4 the wind on hulls needs the air in the planet's physics first — no realm states a medium today, every child flies
in a vacuum. WQ13 asked whether the drag under the sea's level reads the barometric law or holds the sea level's density (B26 holds
every drawn term at its sea-level value).
**Ruling** (the owner: **"Barometric law (Recommended)"**): (a) THE DRAG READS THE BAROMETRIC LAW all the way down (a hull 4 km down
in a dry basin feels about 1.6 times the sea's air); B26's hold stays a rule of the LOOK only. W4.4 builds the medium (the air's
density by height from the told charter) and the wind (the climate's season wind by place) in the planet's physics.

## B404 — THE WEATHER'S LOOK PORTED FROM PROVEN TECHNIQUES, THE BEST FOR EACH EFFECT (2026-12-17)

**Context.** The owner asked for films of the weather on foot. The first films of today's own drawing, at the law's own rain
(0.5–1 mm/h over the southern land) and snow (the northwest range), showed it falls short:
- the near rain draws no streak a viewer sees;
- the falling snow draws only a white veil, with no flake near the eye;
- the rain's scene reads greyer and flatter.

Two defects were cured on the way:
- every capture since WP5 ran with the clouds off (`CAP_CLOUDS`), so the "dry" wet pairs were void;
- the climate textures were read through the sampler's 8-bit weights, so the rain and wet fields ended at straight lines
  kilometres long (B233). Every climate read is now gathered and weighted in full precision.

The owner: *"Don't you want to use ready shaders which already proven a good quality for those effects?"* A survey (read-only;
notes in the session's scratch `weather_fx_survey_notes.md`) found no complete open-source weather renderer of AAA quality under
a licence the game can ship:
- Unity's sample is Unity-only;
- Unreal and CryEngine are under their EULAs;
- Veloren is GPL;
- Wicked Engine (MIT) is complete but demo-level.

**Ruling** (the owner: **"Best proven per effect (Recommended)"**): THE WEATHER'S LOOK IS PORTED, THE BEST PROVEN TECHNIQUE FOR EACH
EFFECT, into our own passes, with no plugin (as B106 and B132):
- **The wet surfaces, puddles, ripples and splashes**: Sébastien Lagarde's Remember Me rain (a shipped AAA game), rewritten from
  his published articles (his snippets carry no licence).
- **The rain's streaks**: NVIDIA's rain technique (Tariq 2007). Its code is reusable with a notice; NVIDIA's art is not. The
  streaks' look is baked by us from Garg & Nayar's published model; their database has no stated licence and is not shipped.
- **The precipitation's shelter**: Wicked Engine's rain blocker (MIT).
- **The snow's flakes**: on the same particle path.

THE LAWS STAY THE INPUTS: where it rains, how hard, rain or snow, the wind, and how long the ground stays wet. A ported knob is
bound to its published law where one exists (the drops' spectrum and fall, the ripples' dispersion, the splash threshold, the wet
albedo); every licence is recorded in THIRD_PARTY_NOTICES.md. The order is the survey's ranking, judged by on-foot films.

## B405 — THE WEATHER'S LOOK IS OVERCAST'S, PORTED WHOLE (2026-12-17; amends B404)

**Context.** After B404 the owner: *"I'm sure there are a lot of good open source solutions"*. A wider search found:
- Bevy: bevy_atmos (Bevy 0.19, MIT/Apache), bevy_elements (Bevy 0.20, MIT/Apache, AI-written by its README), bevy_weather (MIT);
- Godot: Overcast (alanfischer/overcast, MIT), TCA Weather System, NIMBLUX Lite;
- Unity: several MIT puddle and ripple shaders.

All are new and small; the proven engines' weather (Unity, Unreal, CryEngine) is under licences the game cannot ship. The owner saw
each project's own published pictures side by side.

**Ruling** (the owner: **"Port Overcast whole (Recommended)"**): THE WEATHER'S LOOK IS OVERCAST'S, ported whole into our own
passes and translated to WGSL, with no plugin (as B106 and B132):
- its rain (the streaks, the far rain's haze, the splashes);
- its snow (the flakes, the lying snow kept off under cover);
- its wet ground, puddles and ripples;
- its shelter (rain kept out from under roofs).

It is changed only where our rules force: our sky, clouds and air stay takram's and the vendored Bevy's; the laws stay the inputs
(where it rains, how hard, rain or snow, the wind, the drying). The MIT licence is recorded in THIRD_PARTY_NOTICES.md. B404's own
particle pass (slice R1) is the control until Overcast's rain replaces it.

## B406 — THE RAIN'S HAZE IS THE MEASURED LAW, NOT OVERCAST'S (2026-12-18; under B405)

**Context.** Overcast's rain hazes the rain-filled air by `0.04 m⁻¹ × storm²` (its storm 0.55 at the lightest rain, one at a
downpour), about 25× the measured rain extinction (Marshall & Palmer's second moment; Atlas 1953 measured visibility
`11.6·R^−0.63` km). In drizzle that would cut visibility to ~150 m; at 10 mm/h the air is grey within ~25 m. The owner saw the
same 10 mm/h downpour in the pine meadow both ways (the law's medium against Overcast's, the bench's `VD_RAIN_HAZE=overcast`).

**Ruling** (the owner: **"Measured law (Recommended)"**): THE HAZE IS THE LAW'S FAR MEDIUM (W4.3), unchanged. Heavy rain reads
by Overcast's streaks, far streaks, splashes, puddles and ripples; the distance stays as clear as measurements say.
`VD_RAIN_HAZE=overcast` stays a bench switch only.

## B407 — THE SNOW FIELD AND ITS DRIFTS, THEN LIGHTNING; THE VISIBLE GAPS COMMITTED (2026-12-18; under B405)

**Context.** The visible gaps' fixes (level puddles, only the liquid share wetting, Overcast's ice, the fresh snow settling while
it snows) were built. MEASURED: at today's law snowfall the fresh snow holds ≥ 3 mm of water only on the northwest range's crests,
under the ~30–40 % of Overcast's 30 mm layer its dusting needs to show. The owner, away from the machine, asked for the agenda.

**Ruling** (the owner: **"Snow drifts, then lightning (Recommended)"**, **"Commit and push"**): the visible gaps' work COMMITTED
AND PUSHED; NEXT OVERCAST'S SNOW FIELD (its per-cell depth held over time) AND ITS WIND DRIFTS, with the law's snowfall, melt and
wind as inputs; THEN LIGHTNING from the climate's convective clouds by a published flash-rate law (Price & Rind 1992, the cloud
top's height); the film set for WP6's look after both, sent to the owner's remote device. Dust last; sound and shelter wait
(no audio system; no roofs). The CGAxis scans are downloaded on the owner's remote machine and imported later.

## B408 — THE DRIFTS, LIGHTNING AND THE WEATHER'S SCANS COMMITTED AND PUSHED (2026-12-18; under B405, B407)

**Context.** Built since B407 (the weather design §19.3): Overcast's drift bake on the law's snow (paint where the law's snow is a
tenth of Overcast's layer; the ground raised where it is deeper), its lightning by Price & Rind's rate on Petersen & Rutledge's rain
yield with Krider's light (seen by day, MEASURED; Hill 1968's fine turns too fine to read at 2–3 km), and the CGAxis scans the owner
bought for the weather: the import tool reads CGAxis's older layout; the library `built33` (the wet muds, Ice 4, Snow 6633, the
patchy-snow stages); the ground's thin snow by Niu & Yang 2007's point share drawn through the photographed stages, its mean kept,
the light pass's double drawing of the season's pack removed (`VD_SNOW_STAGES=0` the before). The stages' before/after renders
were running; the relief-block test fails at HEAD since the rung band (B401–B402), unchanged here.

**Ruling** (the owner: **"Commit all and push all. What's next?"**): EVERYTHING COMMITTED AND PUSHED; the stages' pairs go to the
owner when they land.

## B409 — FINISH LIGHTNING (2026-12-18; under B405, B407)

**Context.** After B408's commit, the owner asked what was next; the patchy-snow stages' pairs were rendering.

**Ruling** (the owner: **"Finish lightning"**): Overcast's SKY FLASH (the storm cloud lit from within toward the strike) and the
DROPS' FLASH, by the stroke's own light (Krider's energy over the eye's time) — built as one full-screen pass while a flash lives
(the cloud a diffusing sphere of the storm's half depth, the rain's single scattering, the drops lit by the flash's illuminance);
the bolt's coarse joints MEASURED (31° on average, twice Hill's 16°) and left as Overcast's; a NIGHT STAND found by fitting the
sun's direction to the stands' recorded star elevations (the cluster starts at one tick each session); films by day and night
for the owner's look. Thunder waits for a sound system.

## B410 — WP6 NEXT: THE OWNER'S LOOK AT THE WEATHER (2026-12-18; under B407)

**Context.** Lightning finished (B409: the sky's and the drops' flash; the coarse joints measured and kept); the snow's stages
reworked on their first pairs (two scales, two laws: Helbig where the snow lies, Niu & Yang how much of the ground it hides
there; the frame back to 74 ms against 66 off, from 260–317). The owner asked what was next.

**Ruling** (the owner: **"WP6 weather films (Recommended)"**): AFTER the stages' pairs and the flash films land, WP6 — one on-foot
film set at the weather stands for the owner's look at the whole weather step (rain, the wet ground and puddles, ice, the snow's
stages and drifts, lightning by day and night), each beside its before; on the home planet only (the far planets' solves stay
parked, B269); the second sun a night where a stand allows; the window's flight legs on the owner's word.

## B411 — THE NIGHT FLASH MARCHED IN THE CLOUDS; THE LOCAL SNAPSHOTS DELETED (2026-12-19; under B409)

**Context.** The night stands found by the fitted sun (the star −26° and −69°) showed every strike whiting out the frame: the
flash lights the land like an overcast day (~265 lux at 3 km) for a night-adapted eye, and the sky's glow (a diffusing sphere of
the storm's half depth) was a smooth disc with none of the cloud's own structure, the rain's glow an isotropic upper bound. The
WP6 films stood under the 8 GB guard: 12 GB deleted (the unused `target/debug`, judged films) were held by a Time Machine local
snapshot.

**Ruling** (the owner: **"March it in the clouds (Recommended)"**, **"Delete local snapshots (Recommended)"**): THE FLASH LIT IN THE
CLOUDS' OWN MARCH — each lit sample takes the fluence a point source of the stroke's light makes in a scattering medium (ballistic
and Fick's diffusion past a transport length, the sample's own reduced extinction), seen as the isotropic radiance it scatters, so
the glow follows the cloud's density; the march stores the factor per unit light, the composite multiplies it by the frame's light
(the strokes' timing exact under the checkerboard); the rain's glow by the drops' forward phase (Henyey–Greenstein g 0.87, named);
the sphere retired. This Mac's local Time Machine snapshots deleted (the LaCie's backups untouched): 7.4 → 32 GB free.

## B412 — THE WEATHER STEP'S LOOK GIVEN; DUST NEXT (2026-12-19; under B407, B410)

**Context.** WP6's films (session 150: six on-foot stands, the weather off and on — the meadow in rain, the plain wet after
rain, the snow falling, the deep season, the ice, a high view at 1.3 km) showed three faults, cured by law and filmed again
(sessions 151–152): the eye's rain fell from a clear sky (it read the layer's mean top and the raining share, never the drawn
cloud — now `1 − e^(−τ)` of the drawn clouds along the line the drops fall from; at the high view an 8.5 m/s wind slants the
drops ~60°, so lighter rain from a cloud ~3 km upwind stays, lawful); the puddles and the ice reflected seven to eight times
water's and ice's Fresnel reflectance (Overcast's 1.0 and 0.9; now n 1.333 and 1.31); the ice's glaze was tinted blue and its
frost blue (now a clear glaze and the law's snow colour). The blue left on the glazed slope is the clear sky's mirror. The
snow's stages at season 125 and the night flash's films (B411) were sent with them.

**Ruling** (the owner: **"Accept, then dust (Recommended)"**, **"On by default (Recommended)"**, **"Keep no-clipping
(Recommended)"**, **"Commit and push all"**): THE WEATHER STEP'S LOOK GIVEN (rain, the wet ground and puddles, ice, the snow's
stages and drifts, lightning by day and night — the moonlit forest's flood under a strike is the stroke's own light, kept); THE
SNOW'S PATCHY STAGES ON BY DEFAULT (`VD_SNOW_STAGES=0` the bench's before; already the code's default); THE IMPORTER'S
NO-CLIPPING RULE KEPT (each scan's mean the law colour exactly, the bright scans' contrast what that leaves; the snow's relief
its normals'); ONE COMMIT, PUSHED; NEXT DUST, the weather design's last item (B407).

## B413 — DUST WAITS FOR A GRAIN LAW (2026-12-19; WQ16, under B412)

**Context.** The dust design (the weather design §20): Overcast's motes and wisps ported whole, the laws as their inputs —
Shao & Lu 2000's threshold on the ground's grain, White 1979's saltation flux, the Rouse profile, the open share, the wet
share and the rain holding it. MEASURED on the stored home planet (`examples/dust_census.rs`): the threshold at 10 m 9.4–9.8 m/s
for 75–250 µm on a bare bed; the land's season winds p99 9.5 m/s; on 85 % of the dry land (5.8 % of the land) a season is past
the threshold more than 1 % of its time. The terrain holds ground kinds, no grain law.

**Ruling** (the owner: **"Wait for a grain law"**, **"Law's flux, gale = full (Recommended)"**, **"After D1's look
(Recommended)"**): NO DUST UNTIL THE SOIL STEP GIVES THE GROUND'S GRAIN BY LAW (WQ16 (b); no named Earth grains per kind);
WHEN BUILT, the motes' amount is the law's flux as a share of its value at Overcast's own gale (16 m/s) on the same bed, and
the far dust haze (D2) follows the near dust's (D1) look.

## B414 — THE FAR CANOPY'S SUB-CELL LAW RESEARCHED FIRST (2026-12-19; the descent check)

**Context.** The owner asked to check the descent at every level, from far orbit to the stand on the soil, with no stand-ins.
The film's changes measured (the far design §18): the rung 8/9 wave and the plains' far colour are the 128 m canopy law
against the fold of the 16 m law (a plain 0.753 crowns against 0.445; the channel cells +0.35); Rodríguez-Iturbe's drainage
expectation halves the error (RMS 0.30 → 0.14) but flattens the far canopy and leaves the plain too dense.

**Ruling** (the owner: **"Research sub-cell law first (Recommended)"**): a lawful sub-cell distribution of the soil and the
flow inside a 128 m cell researched and benched first, then adopted with the drainage correction in ONE change and ONE pass
of the far words, with pairs at the wave.

## B415 — FLAT ROUTING IN THE RUN-ON; THE COAST'S RING SOLVED (2026-12-19; the descent check)

**Context.** The sub-cell study's first bench (B0): the plain's 16 m run-on stopped on flats (30–76 % of the cells, the
quarter-metre heights' ties), so the near law drew a plain gathering no water — the far rungs could not match it lawfully. The
straight coasts: 5 849 km of the home planet's coast on solved 128 m tiles' edges facing unsolved sea tiles drawn from the rows.

**Ruling** (the owner: **"Yes, bench then adopt (Recommended)"**, **"Solve the ring (Recommended)"**): FLAT ROUTING (Barnes,
Lehman & Mulla 2014 after Garbrecht & Martz 1997) in the one run-on code of both hosts, benched on the plain with renders,
then adopted with the 16 m plants computed again; THE ADVANCE SOLVES THE COAST'S RING (every tile beside a land or shallow
one), then the coast filmed again.

**Built and measured (the far design §18–§19).** The ring solved (0 km of coast on a tile's edge). Barnes' flat routing benched and
REFUSED (per window it drew 16 m tile squares and radial fans — B233); in its place the flats pass their water down the COARSER
SURFACE (each 8 × 8 block's mean read bilinearly, the same on every window; a level flat keeps its own rain), the 16 m halo 256, and
the 128 m level's SIDE ROWS (each cell's hillslope cells, Quinn/Ducharne — the drainage expectation measured worse once the flats
were routed); the plain 0.832 against the fold's 0.504 (RMS 0.347) → 0.781 against 0.732 (RMS 0.087). `PLANTS_VERSION` 4,
`FAR_WORDS_VERSION` 2 (every stored tile's words written again). The plants' records round the descent's stand made ahead by
`examples/plants_ahead.rs` (the shard's own bytes, verified 14 of 14).

## B416 — THE DESCENT'S WAVE STILL SEEN; THE CLOUDS' SWITCH NEXT; COMMIT AND PUSH (2026-12-19)

**Context.** The descent from 20 000 km to the soil on the cure (`film156/descent_orbit_to_stand_b415.mp4`): no colour step above
the landing by `colour_steps.py`, the far lowland's open/forest mosaic the near rungs' at every distance; found beside it the
clouds' far/near switch (the far decks over the sea fading 1 600 → 900 km) and, on starved frames only, a far planet's ladder
forgotten with one frame drawn without the star.

**Ruling** (the owner: **"1:51-1:54 still a wave change instead of blending through"**, **"Cloud switch (Recommended)"**, **"Commit
and push"**): THE CURE NOT YET APPROVED — the front at 106 → 81 km (rungs 8/9 over the dissected uplands) is still seen: §17's
carrier, the canopy law's channel lines drawn open over whole 128 m cells, which no far fold holds; its lawful cure (a channel opens
its own width's share of a cell, folded alike at every rung) is owed with the cure's approval; THE CLOUDS' FAR/NEAR SWITCH NEXT
(measured, then cured by law, films before and after); the day's work COMMITTED AND PUSHED.

## B417 — THE NEAR CLOUDS DRAW SHEETS BY THE COVER; THE EFFECTIVE THICKNESS KEPT (2026-12-20)

**Context** (`docs/investigation/2026-12-19/clouds_far_near_switch.md`). The descent's cloud switch measured at still hovers on
its line: the cover is the parent field's two states; where the clouds are sparse and resolved (400 km) the far field matches
the near march within a level; over overcast regions the far field draws closed bright decks 1.6–2 × brighter than the near
field's separate cumulus cells at the same place and height (1 100 and 1 600 km alike). Cahalan et al. 1994's effective
thickness from the near field's own columns (`χ` 0.64–0.76 at partial covers) closes 0.58 → 0.61; the weather's finest level
→ 0.65–0.70; the rest is the near field's form — it has no stratiform sheet (the low sheets parked with B149/B173).

**Ruling** (the owner: **"Near draws sheets (Recommended)"**, **"Keep it (Recommended)"**): THE NEAR CLOUDS' FORM BY A LAW OF
THE COVER — closed decks where the cover closes, open cumulus below — researched at source, then benched with pairs from orbit,
60 km and the ground, so a deck stays a deck at every height; CAHALAN'S `χ` STAYS in the far field (the share table's second
channel, `cover_chi`); the bench views 15/16 and the visible cover's log kept as bench switches.

★ **CORRECTION (2026-12-22, a measurement; no ruling changed).** This ruling's context was wrong in its last sentence. The separate
cumulus cells were not the near field's FORM but its COVER: since C5 (2026-10-28) the near march could not ask its weather texture
for more than some 37 % of the sea and 42 % of the land, whatever cover the climate gave, while the far field drew the whole of it.
With the coverage read from what the columns show, and each near sample lit by its own column, today's clouds draw a closed deck
where the climate asks for one, and the near field meets the far one: near ÷ far over the decks 0.56 → 1.14 from 1 100 km and 0.49 →
1.12 from 1 600 km, the two fields' difference there 22.8 and 24.9 → 7.9 and 6.6 grey levels
(`docs/investigation/2026-12-19/clouds_far_near_switch.md`, its last section). So the switch of ruling B416 is cured without a law
of the clouds' form. The thickness law stays a bench switch (`VD_CLOUDS_FORM=1`); whether it is still wanted, and with it
B418–B425's rest, was the owner's word: ruling B426.

## B418 — THE THICKNESS LAW COMPLETED ON THE BENCH; THE CUMULUS' STRAIGHT CRACKS CURED FIRST (2026-12-20)

**Context** (`docs/investigation/2026-12-19/clouds_far_near_switch.md`, its bench section). Candidate A of the cloud-form
sources (the Gaussian thickness law) built behind `VD_CLOUDS_FORM=1`: over the decks the near and far fields now agree (near /
far 0.95–1.00 at 1 100 and 1 600 km, today 0.50–0.58), but near it draws a featureless white sheet at 60 km and from the ground
a flat grey overcast with a straight edge at the horizon (full adiabatic water through the column: τ ≈ 90 against today's ≈ 8).
Beside it, today's default cumulus at 60 km over the sea hold thin straight dark cracks (B233).

**Ruling** (the owner: **"Complete the law (Recommended)"**, **"Now, before more (Recommended)"**): THE STRAIGHT CRACKS FIRST —
their carrier measured (a shadow cascade's edge, the cover map's) and cured; THEN THE THICKNESS LAW COMPLETED ON THE BENCH — the
water's entrainment dilution from the climate's own entraining parcel, the cells' scale (candidate B), the tops' and bases'
measured undulation, a proper weather histogram table — and the pairs from orbit, 60 km and the ground again.

## B419 — THE FAR CANOPY'S CURE APPROVED; THE RUNG 8/9 WAVE ITS OWN OPEN DEFECT (2026-12-20; amends B416 item 1)

**Context.** B416 recorded the cure "not yet approved" from the owner's answer on the descent film ("1:51-1:54 still a wave
change instead of blending through"). Asked again, with the difference stated: the cure fixed the far canopy's MEAN (a far
plain read 0.83 crowns against the near ground's 0.50 — now 0.78 against 0.73; no colour step above the landing, the lowland's
mosaic the same at every distance); the wave is a DETAIL front (§17: the tone moves 1.5 levels across it while the fine detail
doubles — the canopy law's open valley lines, hundreds of metres wide, which rung 8 resolves and rung 9's 512 m cells average
away).

**Ruling** (the owner: **"Approve, wave separate (Recommended)"**): THE FAR CANOPY'S CURE APPROVED (the flats routed by the
coarser surface, the 16 m halo 256, the side rows, `PLANTS_VERSION` 4, `FAR_WORDS_VERSION` 2); THE RUNG 8/9 WAVE (1:51–1:54)
STAYS OPEN as its own defect — its cure the valley lines at their true width's share at every level (§17 (i)–(ii)).

## B420 — SL6 YES: THE CLOUDS' ADIABATIC FRACTION ON THE CLIMATE RECORD (2026-12-20)

**Ruling** (the owner: **"Yes, send it (Recommended)"**): per climate cell and season, the share of the adiabatic water the
clouds keep — the climate's own entraining parcel (Neggers, Siebesma & Jonker 2002) against its undiluted twin over the clouds'
depth; a capped layer's well-mixed cloud adiabatic — computed by the planet's shard and carried by the climate record (one byte
a cell-season, ~0.26 MB, once per world on the wind's existing arm); the record's version up by one (the shard recomputes it
once at load). The near clouds' water by it (the thickness law's bench, B418).

## B421 — THE CLOUDS WHERE NO THERMALS RISE ARE LAYER CLOUDS BY LAW (2026-12-21)

**Context** (the thickness law's pictures from 1 600 km, 60 km and the ground, default | rb107 | rb110; B418): the clouds' own
parcels (the cover's tail) keep 0.2–0.6 of the adiabatic water where thermals rise, but about a fifth of the climate's
cell-seasons, mostly the far seas, have nearly no buoyancy flux — there the entraining parcel keeps under 1 % of its water and
the law draws almost no cloud where the climate's cover says there is one (the default's far-sea clouds missing from 1 600 km).

**Ruling** (the owner: **"Layer clouds by law (Recommended)"**): where the surface lifts no thermals, the clouds are the
large-scale ascent's LAYER clouds — their own law researched at source and benched (their water near the adiabatic, their depth
from the climate's own saturated column), pairs from the same stands before anything moves; the climate record's next version
(server side, no new data class). Not the capped layer's law as an interim, and not left clear.

## B422 — THE LAYER CLOUDS, STAGED: LILLY'S CAPPED LAYER WITH ITS TOP'S COOLING, THEN THE RAIN-MADE LAYERS (2026-12-21)

**Context** (B421's research, `docs/investigation/2026-12-19/layer_clouds_sources.md`, and its census,
`examples/layer_census.rs`): of the home planet's cloudy cell-seasons 15 % are lifted cells whose parcels keep no water (88 %
sea, mostly 24–70°). 40 % of those are a STABLE SURFACE UNDER SINKING AIR — warm air over a colder sea, Wood's advection
stratus, which Lilly 1968's capped layer explains once its cloud top's longwave cooling drives it (today's capped regime keeps
the surface's heating alone); the other ~60 % are RAIN-MADE frontal layers — the climate's mean ascent condenses a seventeenth of
their rain (median `P/(M·q)` 17; a finite top in 4.6 %), so their depth needs the passing systems' ascent; their water
measured adiabatic near the base and rained out above (Korolev et al. 2007). The 60 km deck reads τ ≥ 50 against Earth's
stratocumulus 5–20.

**Ruling** (the owner: **"Both, staged (Recommended)"**): (1) FIRST LILLY'S CAPPED LAYER COMPLETED with its cloud top's longwave
cooling, read at source, on inputs the cell has — the stable-surface stratus, and the capped decks' depth checked again; (2) THEN
a synoptic ascent law for the rain-made layers researched (the climate's own wind, the deformation radius already on the
record), their water by Korolev's measured rain-out profile; bench and pairs after each; one climate-record version for both.

## B423 — THE CAPPED LAYER'S INVERSION FROM THE FREE TROPOSPHERE'S OWN TEMPERATURE, BY LAW (2026-12-21)

**Context** (B422 stage 1's research, `docs/investigation/2026-12-19/capped_layer_top_cooling_sources.md`): Lilly's capped layer
driven by its cloud top's longwave cooling (the layer's heat balance `w_e·Δθ_vl = ΔF_R/(ρc_p) − F⁺`, the subsidence `w_e =
D·z_i`; Bretherton & Wyant 1997, read) stands the stable warm-advection decks, but its Earth check fails on the inversion's
strength: a cell's air above its layer is its own surface air continued at the body's lapse (~3 K at 1 km against Earth's
measured 10–20 K), so Earth's decks come out 2–3 km deep (measured tops ~1.2 km, thickness 200–500 m); today's capped law gives
Earth no subtropical deck at all.

**Ruling** (the owner: **"Free troposphere by law (Recommended)"**): the free troposphere's own temperature over the sinking
regions researched and benched — in the tropics and subtropics the convecting tropics' moist adiabat carried flat by the weak
temperature gradient (Sobel & Bretherton 2000; the footing of Wood & Bretherton's inversion strength) — computed by the planet's
shard from its own climate (no new crossing); Earth-checked against measured decks, then the home planet's pairs.

## B424 — BEYOND THE HADLEY EDGE, THE LATITUDE CIRCLE'S MEAN AIR (A MARKED INTERIM) (2026-12-21)

**Context** (B423's research, `docs/investigation/2026-12-19/free_troposphere_sources.md`): the free troposphere's temperature by
quasi-equilibrium — the rain-weighted convecting air's moist adiabat carried flat by the weak temperature gradient to the
Hadley cell's edge (a MARKED approximation past the equatorial deformation radius) — checks on Earth (a 14–15 K inversion at 1 km
over a 290 K sea against the measured 10–20 K; today's rule 3 K); beyond the edge no published law gives the temperature at a
point, yet 88 % of the census's dry-parcel cells lie poleward of 24°.

**Ruling** (the owner: **"Zonal mean, marked (Recommended)"**): beyond the edge the latitude circle's mean surface air continued
at the body's lapse, MARKED as an interim until a law is found, joined to the band over one deformation radius (no line along a
latitude); then both built on the bench, the Earth check, the home planet's pairs.

## B425 — THE TOP-COOLED CAPPED LAYER BUILT WITH MARKED FITS (2026-12-21)

**Context** (B422 stage 1's three research notes — `capped_layer_top_cooling_sources.md`, `free_troposphere_sources.md`,
`deck_radiation_sources.md`): the steady state is the layer's heat and mass balance under its top's longwave loss; the free
troposphere built (B423, B424). Three pieces have only Earth-measured constants — liquid water's longwave absorption (κ 130 m²/kg,
Stephens 1978 / Platt 1976), Nicholls & Turton 1986's entrainment efficiency (a₂ 60, later fits 15–120), the near-infrared the
vapour above a deck takes first — and a decoupled deck's raised base has no published law.

**Ruling** (the owner: **"Build, marked fits (Recommended)"**): the steady top-cooled layer — the deck's sunlight by Slingo 1989's
droplet bands on the body's own star spectrum, the vapour above by the climate's Lacis–Hansen absorption (the per-band filtering an
interim), κ 130 and a₂ 60 MARKED; a deck that decouples is no capped deck (its clouds by the parcel law; the raised base owed);
then the census, the record's version, pairs at three heights.

## B426 — TODAY'S CLOUDS, CURED, ARE THE CLOUDS' LOOK (2026-12-22; answers B416's cloud switch, amends B417–B418, parks B422's stage 2)

**Context** (three looks from seven stands and the descent filmed before and after, the owner's page; the clouds note
`docs/investigation/2026-12-19/clouds_far_near_switch.md`, its last section): the far/near switch was not the clouds' form but four
faults of our own drawing — the near march could show no more than 37 % of the sea's and 42 % of the land's columns as cloud, lit
each sample as if its column held the mean water, lost the detail's mean at one level of its reader, and counted a deep cloud's
shadow two to three times. With the four cures a closed deck stays closed from 1 600 km to the ground, no part of the descent's film
jumps by more than 1.6 of 255 levels, and a picture from 58 km takes the same time (29.1–29.5 ms against 28.6). The thickness law
takes some 1.7 times as long, draws an even grey sky from the ground and leaves the open sea nearly without clouds until its stage 2.

**Ruling** (the owner: **"today, cured"**): (1) THE DEFAULT CLOUDS ARE TODAY'S WITH THE FOUR CURES — what the client draws with no
switch set; the climate record's version 15 is judged with them. (2) THE THICKNESS LAW STAYS A BENCH SWITCH (`VD_CLOUDS_FORM=1`),
not worked on further: B417's and B418's near clouds' form is answered by the cures. (3) PARKED WITH IT: the rain-made layer clouds
(B421, B422's stage 2), the decoupled deck's raised base and the vapour above a deck per band (B425).
