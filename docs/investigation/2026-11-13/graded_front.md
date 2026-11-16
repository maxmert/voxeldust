# The graded front, the copy's control, the cover stands (2026-11-13)

Three bench items after ruling B249, in its order. **Bench only**: nothing the game reads changed. The game's own solve is the
control. Law 4 and the column live in the solve copy (`crates/bins/src/solve_copy.rs`), off in the game's solve.

1. **B249 item 5, the graded front.** S0's sea-level bound fills whole rings of 32.8 km blocks to exactly the sea's level. The
   cure to bench: law 4's own diffusion grades the delta's front under the sea, and the rivers grade the delta top over it.
2. **The copy's control.** `the_control_is_the_games_own_solve` failed on the artifact's digest.
3. **B249 item 4, the render stands that hold cover**, chosen by a stated rule.

Marks: [M] measured here; [C] read in this repository's code; [S] read at source; [2] second-hand; [A] arithmetic.

Support pictures (maps and close-ups only, not judging material; the column is not drawn by the client yet):
`~/Downloads/voxeldust_column_front_2026-11-13/`.

---

## 0. In brief

- **★ THE VERDICT (2026-11-15, §10) — KEEP THE GRADED FRONT, WITH THE FAN'S CURE.** One whole home solve on the cured book
  (37 119 s, all cores): within 1 m of the sea 0.352 % of the globe against the ring fill's 1.371 %, within 10 m 2.866 against
  3.627 %, the coast on a kernel line 6.1 against 10.0 % (chance ~5.1 %), coastal nodes over 1 km 0.213 against 0.570 %; new
  land where the ring fill holds the sea 2.0 % of the globe at a median 16 m; the mouths' rock to water over 10⁻³ 0.1 %. The
  thickest cover (12.5 km in six polar basins) is Airy's fill of a 6.3 km basin, lawful. ONE DEFECT found and cured in the
  copy: a mouth standing over the sea laid no fan (§10.4). Renders in the game's drawing at six stands by rule, three worlds
  (§10.5): the ring fill's platforms and node-square lakes gone; low land drawn as small hills in every world (a fine-level
  defect, registered).
- **★ CORRECTION (2026-11-13, evening) — "ROCK WITHOUT WATER AT THE MOUTHS" WAS THE BENCH'S OWN BOOK, NOT THE GAME (§9.3).**
  Set against the water each sweep's river actually carried, no rock reaches the sea over one part in a thousand of water
  (0.0 % over 10⁻², every pass 176–202). The bench's mouths' book set a whole pass's rock against the pass's LAST discharge
  after the mouths had moved, and released rock kept at mouths the coast left passes later. The graded front's walls (below)
  read the same book, so its refusal rested on the artefact; B250 item 1 and B251 aimed at a defect that is not there. The
  book is cured in the copy (each mouth's rock booked with its water; rock at a mouth the coast left moves down to the river's
  new mouth), and the graded front is running again on it (§9.4). The bullets below keep what was believed at the time.
- **The graded front (B249 item 5) — BENCHED AND REFUSED IN ITS TOPSET HALF.** Law 4's step now solves with the sea's level as
  its obstacle: held blocks at the sea, the front beyond them graded by the same diffusion, rock conserved, the blocks
  coupled by their wet cross-section. The rock past the sea is laid as the rivers' delta top, a fan at the river law's own
  graded slope. On the home planet from pass 176, a thousand blocks are held a pass and the rock past the sea is 2.5–3.7 ×
  10⁶ km³ a pass, most of the supply (no waves, so the shelves stand full). Most fans are gentle (median slope ~10⁻³), but
  23–39 % of the rock reaching the sea arrives at mouths whose water cannot carry it (rock to water over 10⁻² by volume,
  against Earth's ~2 × 10⁻⁴). There the graded slope is 0.2–0.6 and the fans stand 20–87 km tall; the peak law spreads
  them as walls. **The cause is upstream, in the game's own walk:** a closed body full of rock passes the rest over a saddle
  its evaporating water never crosses. S0's ring fill hid it by spreading that rock flat to the sea: the 1.4 % of the globe
  within a metre of it. The ring fill stays the default law-4 form in the copy (byte for byte on the wet moon), and the
  graded front sits behind its own switch. Recommended next: the walk keeps a closed body's rock where its water stays, then
  the graded front again, then law 4's storm waves (§4).
- **The copy's control — CAUSE FOUND AND CURED.** The failing words were the wet ones. The copy kept no lakes' record
  (B121's `mark_lakes`, `lake_records_at`), which the artifact's digest folds in: 261 records against none on the wet moon,
  every other part equal, the climate too. The copy now keeps it, and the game's solve is untouched. The test by name passes (6 h 10 min, release).
- **The cover stands (B249 item 4).** Four picked by a stated rule (`column_bench cover-stands`) and recorded beside the
  eight mountain stands: the thickest land cover (5 711 483, 9.3 km), the most formations (3 878 494, 22), an evaporite
  basin (3 148 064, 4.6 km) and a shelf coast (5 099 848, 3.8 km marine).
- **B250 (the owner's answers to Q1/Q2) — item 1 BENCHED AND REFUSED AS RULED; items 2 and 3 not run (§6–§8).** A closed
  body keeping its rock over its saddle on its own nodes builds columns hundreds of kilometres tall from pass 176 (one node
  1 507 km over the sea), and the mouths' loads thin but stay over a hundredth of rock to water for 9–21 % of the rock. The
  graded front was conditional on item 1 and was not run. The storm waves' term is built and tested, ready for one home
  solve. Two new questions (§4 Q5, Q6).
- **B251, basin integration — BENCHED: NOT THE CURE (§9), and the defect it aimed at was the book's (§9.3).** A closed body full of rock to its spill passes its water
  with its rock. On the home planet the mouths' loads are unchanged (29.5 % of the rock at over a hundredth of rock to water,
  against 28.4 % without it), and the ground within a metre of the sea grows (1.37 → 2.54 % of the globe), because the extra
  water cuts more land down to the sea. The high loads are steady over the whole solve (20–36 % in every 25-pass bin), not
  the pulse at pass 176 read before. Where they come from: §9.3.
- **Found on the way:** the evaporite's all-or-nothing share (a 4.6 km closed-basin fill read 100 % evaporite); the shelf
  coast stand on a plate's straight edge (fault 4); the wet moon drowns in every form of law 4, so it cannot judge the land.

---

## 1. The graded front (B249 item 5)

### 1.1 The defect [M]

S0's cure (b) bounded law 4's fill at the sea's level. Rock a block could not hold under the sea went to the nearest room ring
by ring, and each ring was filled to exactly the sea's level. On the cured run (`s0f/home_cured2`):

- 1.371 % of the globe stands within 1 m of the sea's level (sea floor 0.928 %, land 0.444 %), and 3.627 % within 10 m (sea
  floor 1.762 %, land 1.865 %). S0 had 0.03 % within 1 m.
- 86 % of the rock the rivers handed the sea went through the ring fill (5.39 × 10⁸ of 6.25 × 10⁸ km³), not through the
  diffusion.
- On those flat platforms the drawn coast is degenerate. A new reading, `column_bench coast` (the drawn ground's Catmull–Rom
  coast in 48 windows of 160 km at 333 m a pixel, every 1 907th coast node in index order), puts 10.0 % of the coast's pixel
  pairs on a line through the nodes (chance 5.0 %), 4.5 % on a node cell's edge (chance 5.0 %) and 1.2 % on a law-4 block's
  edge (chance 1.3 %). The ring fill's flat tops lean on the kernel's lines, not on the blocks.
- For scale, a reading and never a target: Earth's land within 10 m of the sea is about 2 % of the land, some 0.6 % of the
  globe (McGranahan, Balk & Anderson 2007 [2]); the home planet's land alone holds 1.9 % of the globe there.

### 1.2 The law [S][2]

Two published forms bound a delta, and the cure uses each where it applies:

- **Kenyon & Turcotte 1985** [2]: the delta front is diffusion, `∂z/∂t = D ∇²z`, with the delta top standing at the sea's
  level as its boundary. Law 4 is this law (D 10⁴ m²/yr, marked second-hand, B224 Q4).
- **Swenson, Voller, Paola, Parker & Marr 2000** [2: the abstract, `docs/investigation/2026-11-10/shelf_deposit_sources.md`
  §2.6]: sedimentation in a fluvio-deltaic basin "is analogous to heat transfer in a generalized Stefan problem, where the
  basin's shoreline represents the phase front": a moving boundary between two transport laws, the rivers' on the topset and
  the sea's on the foreset. The shoreline sits where the surface meets the sea, and its position follows from the rock balance.
  The delta top is not at the sea's level. It rises inland at the slope the rivers need to carry their load across it.

In a single implicit step, "no floor over the sea's level" is an **obstacle problem**: a variational inequality with the sea's
level as the upper obstacle. Blocks that would rise over it are held at it, and the step is solved again with them fixed. The
front beyond them is then graded by the same diffusion, and each held block's leftover balance is the rock the sea cannot take
within the law's reach. That rock belongs to the topset.

### 1.3 The cure, as built in the solve copy [C]

`crates/bins/src/solve_copy.rs`, `Shelf::pass`, `Shelf::topset`, `fan`, `fan_fill`. Bench only: the shelf law is off in the
game's solve.

0. **The coupling by the wet cross-section.** Two blocks exchange rock through the 8 km node links that cross their shared
   edge with water on both sides. Each such link carries `1/2^k` of a whole wet edge's `κ = D·Δt`: the diffusion's own
   finite-volume form on the wet domain. S0 weighted every edge by the narrower block's wet *share*. A coast block whose few
   wet nodes face the open sea then passed a tenth of what its wet edge carries, and a pocket joined only at a corner was
   coupled anyway. This is a correction to the discretisation, not a new law (§1.4 measures what it moved).
1. **The obstacle.** The implicit step `a·z + Σκ(z − z_j) = a·z₀ + s` is solved on the 32.8 km blocks as before (the covered
   set by rounds). In the same rounds, a free block whose solution stands over the sea is held at the sea's level, and a held
   block whose balance would take rock out of it, `λ = a·z₀ + s + Σκ·z_j < 0`, is let go. This is the primal–dual active set
   for the obstacle problem, and it ends when neither set changes.
2. **The front.** Free blocks lay their solved change on their 8 km nodes toward the bilinear floor between the blocks'
   centres, as in S0's cure, never over the sea. Next to a held block the floor rises toward the sea's level and does not
   reach it.
3. **The held block.** A held block lays what fills it to the sea's level *in the mean*. Its nodes follow the same bilinear
   surface, shifted by one level, with no cap at the sea. The landward nodes stand over the sea and the seaward ones under it.
   The shoreline is where the shifted surface crosses the sea. It runs inside the block along a smooth curve, not along the
   block's edge, and no block is filled flat to the sea.
4. **The delta top, graded by the rivers.** Each held block's λ > 0 is laid from the mouth of the block's main river (the
   most discharge) as a fan whose surface `A − S·d` falls from its apex `A` with the distance `d` from the mouth. Its slope
   is the graded slope of the block's rivers together:

       V·q_s = K_lp · r · Q · (Q + V·A_d) · Sⁿ  ⇒  S = (V·q_s / (K_lp·r·Q·(Q + V·A_d)))^(1/n)

   This is the slope at which the bench's river law, the sweep's own (the joint law `E = K_lp·Q·Sⁿ` with the deposit
   `V·q_s/Q`, Davy & Lague 2009 in Hergarten 2020's form), neither cuts nor lays the load it carries. `q_s` is the block's
   whole rock this pass over the pass's years, `Q` and `A_d` the summed discharge and drainage area of its mouths, `r` the
   main mouth's rock against the basement's, and `V`, `K_lp`, `n` the bench's named constants. A held block whose mouths
   carry no discharge (rock reached the sea through a tree the budget's water does not follow) has no river to grade a
   top: its λ waits in its mouth's book for a later pass, counted. The fan fills every node joined to the mouth
   through nodes standing under the fan's surface where that surface stands over the sea, land and sea alike. The sea inside
   the fan's shoreline fills from its floor (the shoreline advances round the mouth), and the river's lowest reach backfills.
   The apex is the one height that lays the volume (found by doubling, then 50 halvings). Where even the mouth's own node to
   the sea's level would hold more than the volume, the volume fills that node under the sea. The largest fans go first.
5. **Two systems.** The pass's rock under the sea is laid at once, loads the plate at the sediment's density less sea water's,
   and the column records it as marine. The rock over the sea is staged and laid by `Shelf::topset`, loads the plate in the
   air, and the column records it as land (the rivers' system, its sand share the channel belt's). The column's check (every
   node's packages sum to its ground; the shelf's base equals the column's) holds.

No cap, no clamp, no knob. The sea's level is the law's own boundary, the slope is the river law's own, and rock is conserved
exactly: each fan's whole-sixteenth rounding and any unlaid rest join the carry that the next pass's largest source takes; a
fan's last rest fills the next node its shoreline reaches, from its floor. A unit test holds the fan to that
(`the_delta_fan_lays_its_volume_round_its_mouth`: the volume to the sixteenth, the shoreline within 1.5 nodes of a circle round
the mouth, the surface falling at its slope).

**Where it lives.** The whole graded front sits behind one bench switch, `ACCOMMODATION_GRADED_FRONT` (`substance_bench
cover-solve … front`). Without it, law 4 is S0's cure as accepted (the wet-share coupling, the ring fill), and on the wet moon
it reproduces S0's world byte for byte (§1.4).

**Two forms were run.** The first gave each MOUTH its own fan at its own river's slope, with S0's wet-share coupling. It built
fans tens of kilometres tall at pass 176. The second (above: the wet cross-section, one fan per held block at its rivers'
combined slope) was built to rule out the coupling and the single mouth as the cause. It failed the same way (§1.4).

**What is not lawful yet, and is stated.** A fan's surface is a cone at one slope. The rivers' graded slope varies along the
river and between distributaries. Below the fan's shoreline, the fan stops. The steeper delta front there is the obstacle
solve's front for free blocks only; inside a held block the front is the bilinear surface. Both are named in §5.

### 1.4 The readings [M]

**The wet moon** (the column test's short axis, 17 passes; a smoke test: the copy's wet moon is a 3 × 10⁶ km³ sea that the
eroded rock fills, so the sea rises about 3 km and drowns the land in every form of law 4, S0's included):
- the graded front (first form) runs, conserves rock (the column sums to its ground; the shelf's base equals the column's at
  every node), builds no wall, and leaves nothing within 1 m of the sea (S0's ring fill: 0.67 % of the globe);
- 43 % of the rock handed the sea was past the sea's level in held blocks (S0's ring fill moved 34 % on); 335 fans, slopes
  5 × 10⁻⁵ to 7 × 10⁻² (2.8 × 10⁻² by rock);
- with the graded front off, the copy reproduces S0's ring-fill world exactly (the ground, the column and the sea's history
  byte for byte; the world file differs only by the lakes' record §2 adds).

**The home planet, two runs of the graded front, each stopped at pass 180** (they would have spent two hours building what the
first passes already showed):

| | First form (a fan a mouth, the wet-share coupling) | Second form (a fan a held block, the wet cross-section) |
|---|---|---|
| Held blocks a pass (176–180) | not read | 1 033–1 261 |
| λ, the rock past the sea's level, a pass | not read | 2.5–3.7 × 10⁶ km³ |
| Fans' slope, 50th / 90th percentile | not read | 0.8–1.2 × 10⁻³ / 4.4–11 × 10⁻³ |
| The steepest fan a pass | not read | 0.19–0.57 |
| The tallest fan's rock a pass | not read | 2.0 × 10⁵ – 1.4 × 10⁶ km³ |
| Its river: discharge / rock a year | not read | 0.8–2.6 × 10⁸ / 0.16–1.2 × 10⁸ m³ (rock to water 0.16–0.97 by volume) |
| The highest apex over the sea | 56.9 km (pass 176), 87.2 km (177) | 19.7, 65.1, 60.6, 28.9, 57.0 km (176–180) |
| Nodes the topset raised over 1 km a pass | 2 185, 3 914 | 1 763–4 084 |
| The peak law then (nodes to the relief cap) | 323, 2 310 | 87–2 163 |

**The mouths' rock against their water** (a reading added to the stage reading, `MOUTHS`, and to the solve's end): the rock
the rivers handed the sea each pass, and its share at mouths whose rock-to-water ratio by volume (the mouth's rock over the
pass's years, over its discharge) passes 10⁻³, 10⁻² and 10⁻¹. Earth's rivers carry about 2 × 10⁻⁴ on average [A: ~20 Gt/yr of
sediment at 2 650 kg/m³ in ~38 000 km³/yr of water].

| Pass | Handed the sea | Over 10⁻³ | Over 10⁻² | Over 10⁻¹ | λ (the graded front) | λ in fans steeper than 10⁻² / 10⁻¹ |
|---|---|---|---|---|---|---|
| 176 | 3.49 × 10⁶ km³ | 36.4 % | 24.4 % | 16.1 % | 2.84 × 10⁶ km³ | 29.3 / 11.4 % |
| 177 | 2.83 × 10⁶ km³ | 38.3 % | 29.5 % | 16.3 % | 3.70 × 10⁶ km³ | 54.2 / 42.1 % |
| 178 | 2.08 × 10⁶ km³ | 36.2 % | 22.7 % | 6.5 % | 2.50 × 10⁶ km³ | 42.7 / 33.5 % |
| 179 | 3.28 × 10⁶ km³ | 54.1 % | 39.2 % | 14.6 % | 3.10 × 10⁶ km³ | 46.4 / 27.0 % |
| 180 | 2.72 × 10⁶ km³ | 53.9 % | 34.5 % | 15.1 % | 2.76 × 10⁶ km³ | 50.8 / 41.2 % |

λ can pass the pass's own rock because it carries the rock earlier passes left waiting. On the wet moon, with S0's ring fill,
52 % of the rock reached the sea over 10⁻³ and 26 % over 10⁻², none over 10⁻¹.

What the numbers say:
1. **The marine half works.** The obstacle holds a thousand blocks a pass at the sea's level, grades the front beyond them,
   and conserves rock. But λ is most of the supply: 81–130 % of each pass's rock with the wet cross-section, where S0's ring
   fill with the wet share moved 86 % of the history's rock on. The coupling was not what kept the rock at the coast. The
   shelves near the mouths stand full, because law 4 has no waves and nothing keeps a shelf under the sea (B224 Q5).
2. **The topset half cannot be built from this rock.** Most fans are gentle: the median graded slope is about 10⁻³, eight
   metres a node, a delta plain. But 23–39 % of the rock reaching the sea arrives at mouths with more than a hundredth of rock
   to water by volume, and 6–16 % at more than a tenth, a hundred to a thousand times Earth's mean. 29–54 % of λ goes into
   fans steeper than 10⁻², and 11–42 % into fans steeper than 10⁻¹. One mouth at pass 177 took 1.4 × 10⁶ km³, 40 % of the
   pass's λ, through a river of 4 m³/s. The river law's graded slope for that load is 0.45, and no lawful topset stands at it without becoming a mountain.
3. **The cause is upstream, in the game's own walk** (`vd_terrain::solve::MacroSolve::deposit_basins`, `pass_on`; rulings
   B51, B54, B56): a closed body full of rock passes the rest "over the body's saddle the way its water would go if it
   spilled" — but a closed body's water does not spill; the budget's water evaporates there. So rock crosses saddles no water
   crosses and reaches mouths whose rivers are small. This is the S0 study's unread over-spill volume (§9 item 6:
   8.4 × 10¹⁰ km³ passed over saddles), now with a consequence: the rock reaching the sea is not a river load. (The mechanism
   is read in the code; which share of the high-ratio rock crossed a dry saddle is not yet measured mouth by mouth.)
4. **S0's ring fill hid it.** It spread every such load over rings filled flat to the sea, which is the 1.4 % of the globe
   within a metre of the sea.

So the graded front is benched and refused in this form. S0's ring fill stays the default law-4 form in the copy, and the
graded front sits behind its own bench switch (`ACCOMMODATION_GRADED_FRONT`, `substance_bench … front`) until the rock and
the water agree (§4).

---

## 2. The copy's control: why its artifact differed from the game's

### 2.1 The check [M]

`the_control_is_the_games_own_solve` compares the copy's solve with the game's on the home moon twice: once with the moon's own
words (dry, airless) and once with the home planet's air and a 3 × 10⁶ km³ sea (wet). It failed on the artifact's digest while
the ground, the water, the receivers, the discharge, the facies and the report all matched. Both earlier runs of the
test (today's tree and the committed `78714e5`, release, 85 min each) failed with the same two digests. A cheaper check
(`examples/control_parts.rs`, kept as a bench tool) solves both on the moon and compares the artifacts part by part: every row
field, the pyramids, the coast mask, the sea's level and the lakes' record, plus the state and climate fields behind them.

- **Dry words**: the two artifacts are equal, in release and in debug alike. Both read the digest
  `[14921769889789040892, 16475383583331684121]`, which is neither of the failing pair. So the test failed on the wet words.
- **Wet words, the column test's short axis** (17 passes of 500 Myr; the full axis takes hours, the seasons' chain on the moon):
  every row field, the pyramids, the coast mask, the sea's level (417 m), the climate (every field), the ground, the water, the
  receivers and the discharge are equal. The only difference is **the lakes' record**: the game's artifact carries 261 lake
  records, and the copy's carries none. Behind it, 258 nodes' lake times and 536 nodes' laid-rock records differ. The digests
  differ: game `[17050461219858893218, 13354790449431819335]`, copy `[13961932652085867308, 14048051072061444337]`.

### 2.2 The cause [C]

The game's full solve keeps **the lakes' age** (ruling B121, generator 28). After each pass's sweeps it calls
`MacroSolve::mark_lakes(t0)`, and at the end `lake_records_at(…)` writes `state.lake_records`. `Artifact::of` carries those
records, and `Artifact::digest` folds them in last. The copy never called either. On a dry body the record is empty in both,
so the digests agree. On a wet body the game's artifact carries a lake record for every node its final budget leaves in a
lake, and the copy's carries none. The control could not see this part-by-part: it compared `z`, `water_z`, `receiver`,
`discharge`, the facies and the report, and none of them holds the record. The climate was not the cause (the S0 study's
suspicion, §9 item 9).

### 2.3 The cure (the copy only) [C]

The copy now does what the game's pass does, at the same place: `state.mark_lakes(t0)` right after the pass's sweeps (before
the bench's shelf and the peak law, which do not read it), and `state.lake_records = state.lake_records_at(&lakes,
schedule.age_yr, times[passes] − times[passes − 1])` after the final lakes' budget on a wet body. The control test now also
compares the lakes' record directly, so a failure there names its part. The game's solve is unchanged. `mark_lakes` reads only
the budget's lake levels and writes only the lake times and the laid rock's record, so no height in any bench run moves.

### 2.4 Confirmation [M]

- **The short-axis wet check with the cure**: every part equal, the lakes' record 261 against 261, the digests equal
  (`[17050461219858893218, 13354790449431819335]` both).
- **The test by name** (release, under the shared lock): `solve_copy::tests::the_control_is_the_games_own_solve ... ok`,
  1 passed, 22 172 s (6 h 10 min, beside the storm-wave home run; peak memory 1.0 GB). Log: the scratchpad's
  `s0f/front/control_test.log`.

---

## 3. The render stands that hold cover (B249 item 4)

### 3.1 The rule [C]

`column_bench cover-stands PLANET DIR` reads a column run and picks four stands, in this order. Each pick is the best node at
least 200 km (chord) from the picks before it, so the four are different places. Ties go to the smaller index.

1. **The thickest land cover.** The land node with the most cover over its base (`top − B`). "Land" means the node stands over
   the sea and all eight of its neighbours do too. That keeps the eye over the cover and off a one-node coast.
2. **The most formations a node.** The land node, by the same test, with the most formations. Ties go to the thicker cover.
3. **An evaporite basin.** The land node, by the same test, whose top formation is a land formation holding the most
   evaporite: its thickness times its evaporite share.
4. **A shelf coast.** A land node with an eight-neighbour under the connected sea, where those sea neighbours' top formations
   hold the most marine rock. That is the shelf's prism right offshore.

The picks are recorded as `COVER_STANDS` in `crates/bins/examples/column_bench.rs`, beside the eight mountain `STANDS` (which
the benches `soil_bench`, `ecotone_bench` and `column_bench` share). The mode prints each pick beside the recorded one, so a
later run shows at once whether the rule moved.

### 3.2 The picks on the cured S0 run (`s0f/home_cured2`) [M]

| Rule | Node | Place (lat, lon) | Ground over the sea | Cover, formations | The column, top down |
|---|---|---|---|---|---|
| Thickest land cover | 5 711 483 | 26.10° N, 50.06° W | 67 m | 9 261 m, 3 | land 77 m; marine 3 208 m (sand 36 %); marine 5 976 m (mud) |
| Most formations | 3 878 494 | 4.54° N, 78.94° E | 3 m | 187 m, 22 | evaporite-bearing land 68 m, then 21 thin formations alternating land and marine (a cyclic coast) |
| Evaporite basin | 3 148 064 | 28.62° N, 123.39° E | 233 m | 4 566 m, 1 | one land formation, evaporite share 100 % |
| Shelf coast | 5 099 848 | 3.50° S, 49.10° W | 11 m | 3 785 m, 1 | marine 3 785 m (sand 25 %), passes 288–412 |

Unit directions (for camera poses in the later slices): 5 711 483 (0.576486, −0.688549, 0.439960); 3 878 494 (0.191179,
0.978359, 0.079149); 3 148 064 (−0.483138, 0.732859, 0.479056); 5 099 848 (0.653549, −0.754420, −0.061032).

What they show:
- The thickest land cover is an Andean belt node (belt kind 2) lifted 3.1 km with a 9.2 km marine prism laid in passes
  385–400 still on it. The rivers have not cut through yet. It is the column's best case: a raised passive margin.
- The most-formations node sits 3 m over the sea on a low coast that the sea crossed back and forth 21 times. In the cured S0
  world that coast lies on one of the flat platforms of §1.1, so the rule will move it once the platforms are cured.
- The evaporite basin is one 4.6 km formation read as wholly evaporite. That is the bench's rule taken literally: a closed body
  whose air's demand passes its rain lays evaporite, and the share is all-or-nothing per node. A real closed basin's fill is
  mostly fans and playa mud, with salt at its centre. Registered as a defect (§5 item 5).
- The shelf coast stands 11 m over the sea on rock laid as marine; the node rose out of the sea late in the history. Its coast
  runs dead straight past the stand along a plate's great-circle edge (fault 4, B238), seen in its close-up.

### 3.3 What the stands are for

No renders now: the client does not draw the column yet (S4). The stands are for S2's units bench and S4's renders, next to the
eight mountain stands, which are bare by law. They are picked by a rule, not by hand, so the world move (generator 30) re-reads
them with the same mode. A close-up of each (S0's `close`: the rock node by node, on the drawn kernel, and the point's fields) is
in the support folder.

---

## 4. Decisions for the owner (recommendation first)

Q1 and Q2 were ruled as recommended (B250); Q3 and Q4 stand at their defaults. Q5 and Q6 are new, after B250's item 1.

1. **Q1 — LAW 4 INTO S1 (B249 item 5). RULED B250:** the rock's way first, then the graded front again. The graded front is benched and refused in its topset half. The rock reaching the
   sea is not a river load at some mouths, and no lawful delta top stands on it.
   - **Recommended: cure the rock's way first, then bench the graded front again.** A closed body full of rock passes the rest
     on only where its water goes, so a body whose water evaporates keeps its rock and its fill rises over the saddle (a bench
     change to the copy's walk, then one home solve). Read the mouths' rock against their water after it, then run the
     graded front once more (one home solve). Law 4 joins S1 when the delta top stands.
   - Other choice: S0's ring fill into S1 now, with the 1.4 % of the globe within a metre of the sea registered as a defect
     of the platforms, cured later.
2. **Q2 — THE SHELF'S DEPTH. RULED B250:** law 4 with the storm waves after item 1. Without waves (B224 Q5) nothing keeps a shelf under the sea, so law 4 fills the shelves near the
   mouths to the sea in either form, and λ is most of the supply.
   - **Recommended: bench law 4 with the storm waves' diffusivity** (B237's wave climate, the time mean over the whole wind
     distribution) after Q1's cure, so the shelf stands at its wave base and the front carries the rock off it.
   - Other choice: keep law 4 without waves into S1, the shelves full to the sea a reading.
3. **Q3 — THE WET CROSS-SECTION COUPLING** (law 4's discretisation: blocks coupled through the node links wet on both sides,
   in place of the narrower block's wet share). It is in the graded front's switch now; it was not what kept the rock at the
   coast (§1.4).
   - **Recommended: keep it with the graded front** (it is the diffusion's own form on the wet domain, and a corner-joined
     pocket no longer couples).
   - Other choice: S0's wet-share weight.
4. **Q4 — THE COVER STANDS (B249 item 4).** Four stands picked by rule on the cured S0 run (§3).
   - **Recommended: the rule is the pin.** Re-read the four nodes by the same rule on the world move's run (generator 30),
     because the coasts there will differ. Today's four nodes are recorded beside the eight mountain stands for comparison.
   - Other choice: pin today's four nodes by direction now.

5. **Q5 — A FULL CLOSED BODY (B250 item 1 refused as ruled, §6). RULED B251: basin integration (§9).** Keeping the rock on the body's own nodes stacks it into
   columns. Two lawful forms:
   - **Recommended: a body full of rock is no longer a lake, so its water spills with its rock.** With no lake surface left
     to hand its water to the air, the budget's water crosses the saddle the way the game's walk already sends the rock
     (basin integration). The mouths then get the water that carries that rock. A bench change to the copy's water budget
     (a closed body full of rock counts as spilling), then one home solve and the MOUTHS reading.
   - Other choice: the overflowing fill spreads over its sill as one level surface into the connected low ground (the basin
     grows outward), the water still evaporating. It keeps rock off the sea but makes flat filled plains, the platforms'
     problem moved inland.
   - ~~Either way, part of the high loads (9–21 % of the rock over a hundredth) is the erosion's own pulse at pass 176~~
     CORRECTED (§9.2): the high loads are steady, 20–36 % of the rock in every 25-pass bin to the solve's end; no pulse.
6. **Q6 — RUN THE STORM WAVES NOW? Run (§8.3), on the default law 4.** The term is built and tested (§8) and acts under the sea, independently of the delta
   top. **Recommended: yes, one home solve on the copy's default law 4** (the game's walk, S0's ring fill), to read the
   shelf's depth and whether the platforms within a metre of the sea shrink. Other choice: wait until Q5's cure.

## 5. Remaining defects

1. ~~**ROCK WITHOUT WATER AT THE MOUTHS**~~ — **NOT A DEFECT OF THE GAME: THE BENCH'S BOOK (§9.3), cured in the copy.** As
   first written (the root of §1's refusal): the walk passes a full closed body's rock over the
   saddle its water never crosses. B250 item 1's cure (the body keeps it) is refused: it stacks columns (§6, Q5). On the
   home planet from pass 176, 23–39 % of the rock reaching the sea arrives at mouths
   with more than a hundredth of rock to water by volume, 6–16 % at more than a tenth. The S0 study's over-spill volume (§9
   item 6) is the same defect.
2. **THE SHELVES FULL TO THE SEA** (law 4 without waves; B224 Q5): under the obstacle λ is 2.5–3.7 × 10⁶ km³ a pass from
   pass 176, most of the supply; S0's ring fill moved 86 % of the history's rock on.
3. **THE PLATFORMS AT THE SEA** (S0's §9 item 1): unchanged in the default form (1.37 % of the globe within 1 m, 3.63 % within
   10 m; the drawn coast 10.0 % on a node line against 5.0 % by chance).
4. **THE GRADED FRONT'S OWN FORMS, IF IT RETURNS:** the fan is a cone at one slope from one mouth (a distributary network
   would grade it unevenly); the cone falls inland as well as seaward from the mouth; inside a held block the delta front is
   the bilinear surface, not the diffusion's own profile; a held block no river reaches keeps its λ in its book.
5. **THE EVAPORITE ALL OR NOTHING:** a closed body whose air's demand passes its rain lays all its rock as evaporite, so the
   evaporite stand holds a 4.6 km single formation read 100 % evaporite. A closed basin's fill is mostly fans and playa mud,
   with salt at its centre. To be cured with the units of the design's §4.2 (S2).
6. **THE SHELF COAST STAND LIES ON A STRAIGHT PLATE EDGE** (fault 4, B238): its coast runs straight along a plate's
   great-circle bisector.
7. **THE WET MOON AS A TEST BODY** drowns in every form (its small sea fills with rock and rises about 3 km). It cannot judge
   the land; a test body with the home planet's ratio of water to rock would.
8. The S0 study's §9 items 2–8 stand (the node's footprint, the rebound under water, no compaction, a formation spanning a
   pause, the bench's kernel at a face edge, the desert world and the units not done, HR5 of the bench code).

---

## 6. B250 item 1 — a closed body's rock goes only where its water goes

### 6.1 The change [C]

The budget's closed bodies (`vd_terrain::solve::Basins`) are hollows whose inflow stays under what their water hands the air:
their water never crosses their saddle. The game's walk (`MacroSolve::deposit_basins_grouped`) fills each from its floor to its
spill, and once a body stands full of rock it passes the rest on (`pass_on`) "over the body's saddle the way its water would go
if it spilled". The copy now holds a second walk (`solve_copy::deposit_keeping`, behind `ACCOMMODATION_ROCK_WITH_WATER`, 256;
`substance_bench … keep`): the same steps in the same order on the same cores, but a closed body full of rock at its spill
keeps the rest. Its level fill goes on over the saddle on its own nodes, and nothing passes over a saddle its water never
crosses. Rock is conserved (the same whole-sixteenth remainder rule as the game's). The next routing reads the raised floor:
a body filled over its saddle drains like any other ground. The game's walk is untouched.

Smoke test on the wet moon (short axis): the column sums to its ground; the moon's closed bodies kept only 1.4 × 10³ km³ over
their saddles. The moon's high rock-to-water ratios come from its first two 500 Myr passes eroding its highlands, not from
saddles, so the moon cannot judge this change.

### 6.2 The home planet [M]

One home solve with S0's laws, S0's ring fill and the keeping walk (`… sink,keep,column`), stopped at pass 180: from pass
176 it raised land into columns.

| Pass | Handed the sea | Rock to water over 10⁻³ | over 10⁻² | over 10⁻¹ | Without the keeping walk (the probe, §1.4): over 10⁻² / 10⁻¹ |
|---|---|---|---|---|---|
| 176 | 3.30 × 10⁶ km³ | 38.4 % | 25.8 % | 17.0 % | 24.4 / 16.1 % |
| 177 | 1.83 × 10⁶ km³ | 29.7 % | 21.4 % | 7.0 % | 29.5 / 16.3 % |
| 178 | 1.66 × 10⁶ km³ | 21.3 % | 12.2 % | 0.0 % | 22.7 / 6.5 % |
| 179 | 1.80 × 10⁶ km³ | 21.0 % | 8.7 % | 0.0 % | 39.2 / 14.6 % |
| 180 | 2.54 × 10⁶ km³ | 22.4 % | 14.0 % | 8.5 % | 34.5 / 15.1 % |

- **The rock the sea receives falls by about a quarter** (11.1 against 14.4 × 10⁶ km³ over passes 176–180), **and its worst
  loads thin**: over a tenth of rock to water by volume,
  0–8.5 % from pass 178 against 6.5–16 %. But 9–21 % still arrives at over a hundredth, fifty to a hundred times Earth's
  mean. ~~The rest of the high loads is the erosion's own pulse when the old plates' landscape time starts at pass 176~~
  CORRECTED (§9.2): over the whole solve the high loads are steady (20–36 % of the rock in every 25-pass bin), not a pulse.
- **The kept rock stands as columns.** In the sweeps of passes 176–179 the closed bodies raised nodes by over a kilometre
  114 282 times; single nodes stood 20 km over the sea at pass 176, 857 km at pass 177 and 1 507 km at pass 178. The peak
  law then cut them to the relief cap and spread them as walls (4 361 and 8 341 nodes at the cap at passes 177 and 178).
- **Why:** a body's own nodes (its lake and its dry rim) are a small area, and from pass 176 the old interiors' erosion
  drains into them at millions of km³ a pass. Filling over the saddle on those nodes alone stacks it. In nature a basin
  filled to its sill stops being a lake: its surface spreads over the sill as fans and plains, and with no lake left to
  hand its water to the air, its water crosses the sill too (basin integration).

**So B250 item 1, as ruled, is benched and refused**: it removes some rock without water at the mouths, but it builds
columns hundreds of kilometres tall. The keeping walk stays in the copy behind its switch (`ACCOMMODATION_ROCK_WITH_WATER`)
for the record. Two lawful forms remain, each for the owner (§4 Q5).

---

## 7. B250 item 2 — the graded front again

**Not run.** B250 made it conditional on item 1 bringing the mouths' loads to river loads. Item 1 did not (9–21 % of the
rock still arrives at over a hundredth of rock to water), and its own form builds columns. Running the graded front on it
would only measure fans on top of columns.

---

## 8. B250 item 3 — law 4 with the storm waves' diffusivity

### 8.1 What existed [C]

B237's wave climate was researched (`docs/investigation/2026-11-11/storm_waves_sources.md`) but not built: the status file
lists "law 4's storm-wave term (B237) on the bench" as queued after S0, and no code held it. It is built now, in the copy only.

### 8.2 The law, as built [C]

`solve_copy::wave_of`, `wave_d`, `wave_mean_d`, `Shelf::wave_climate`, behind `ACCOMMODATION_SHELF_WAVES` (512;
`substance_bench … waves`):

- **Law 4's diffusivity** is the delta front's plus the TIME MEAN of Friedrichs & Wright 2004's wave-supported gravity flow
  over the body's own wave climate: `D(h) = D_g + ⟨Ri_c²·u_b(h)³/(c_d·s·g)⟩`. `Ri_c` = 1/4 (the stratified flow's stability);
  `c_d` = 0.003 (Friedrichs 2009's slides, a NAMED Earth calibration); `s` the laid rock's submerged specific gravity in sea
  water (2 400 against 1 030 kg/m³); `g` the body's.
- **The bed's orbital velocity** by linear waves, `u_b = π·H/(T·sinh kh)` with `ω² = g·k·tanh kh` solved by Newton; the
  height broken at McCowan's `0.78·h` in the surf, so the diffusivity goes to nothing at the shore instead of to infinity.
- **Each season's sea** from that season's own surface wind at the block's climate cell (the cells' law plus the heated
  winds' departures, the chain's own): the CEM's fetch-limited growth (USACE 2002 eq. II-2-36; `u* = U₁₀·√C_D`,
  `C_D = 0.001·(1.1 + 0.035·U₁₀)`) up to Pierson & Moskowitz 1964's fully developed sea (the 10 m wind lifted to 19.5 m by the
  neutral log law on the same drag). A season fully develops its sea (the study's §2.1), so the sixteen seasons are the
  distribution; the storm list is not used (the home planet is calm by law, B148).
- **The fetch** is walked upwind along the great circle in the body's 3-D frame, block by block over the sea's 32.8 km
  blocks, to land or to where both the height and the period reach the fully developed sea: the law's own end, not a cap.
- **When and where.** The wave climate is read at each climate call (every eighth pass, with the seasons' chain). Each face
  between two blocks takes its depth at the pass's start (the diffusivity lagged a pass) and the mean of the two blocks'
  wave diffusivities there.
- **Not in it yet** (registered): the storm list's belts, swell, tides, shallow-water growth and bottom friction, the
  densities' effect on growth (Lorenz & Hayes 2012), and the supply-limited variant.

Unit test `the_storm_waves_follow_their_laws`: at 10 m/s over a long fetch, H 2.2–2.6 m and T 7.2–7.9 s (the study's
Pierson–Moskowitz row); a 20 km fetch grows under half that; the diffusivity falls with depth to nothing at 1 km.

Smoke test on the wet moon (short axis, the moon's low gravity): the wave base (where `⟨D_w⟩` falls to `D_g`) 40 / 123–456 /
238–794 m at the 10th / 50th / 90th percentile, seas to 36 m; the column holds; the solver converges (253 gradient steps a
round against 235). On the moon's 500 Myr passes `D_g`'s own reach already spans its small sea, so the waves change little
there.

### 8.3 The home planet [M]

One home solve on the copy's default law 4 (the game's walk, S0's ring fill) with the storm waves:
`… sag,margin,foredeep,deposit,shelf,freeboard,sink,waves,column` (the scratchpad's `s0f/front/home_waves/`, 3 h 56 min beside
the control test; peak 26.1 GB). Against S0's cured run (`s0f/home_cured2`, the same laws without `waves`):

| Reading | S0 cured (no waves) | With the storm waves |
|---|---|---|
| The wave base (where `⟨D_w⟩` falls to `D_g`), 10th / 50th / 90th / max | — | 1 / 10 / 49–51 / 118–119 m |
| The highest season's sea (significant height) | — | 6.0–6.2 m |
| Land, share of the globe | 29.3 % | 29.7 % |
| The highest land | 4 493 m | 4 543 m |
| Ground within 1 m of the sea (sea floor / land) | 1.37 % (0.93 / 0.44) | 1.52 % (1.05 / 0.47) |
| Ground within 10 m of the sea (sea floor / land) | 3.63 % (1.76 / 1.87) | 4.90 % (2.19 / 2.70) |
| Law 4 laid / taken back, km³ | 7.76 / 1.50 × 10⁸ | 7.70 / 1.48 × 10⁸ |
| The ring fill's rock over the sea moved on, km³ | 5.39 × 10⁸ | 5.35 × 10⁸ |
| The drawn coast on a kernel line (chance ~5 %) | 10.0 % | 7.6 % |
| The drawn coast on a node's edge (chance 5 %) | 4.5 % | 3.9 % |
| Rock to water at the mouths over 10⁻² (the whole solve) | — | 28.4 % |

- **The wave base is shallow, as the study expected for the calm winds** (median 10 m, 90 % of the sea blocks under 51 m;
  Earth's storm wave base is ~50–200 m). The term works as stated: the diffusivity is large only in the top tens of metres.
- **It does not cure the platforms.** The supply onto the shelves near the mouths (millions of km³ a pass from pass 176) is
  far larger than the room the waves open in the top 10–50 m, so the sea-level bound still moves nearly the same rock on
  (5.35 against 5.39 × 10⁸ km³). The waves now grade the top of each full shelf into a smooth platform a few metres under
  the sea: the ground within 10 m of the sea GREW (3.63 → 4.90 % of the globe), within 1 m barely (1.37 → 1.52 %).
- **The drawn coast leans less on the lattice** (on a kernel line 10.0 → 7.6 %, chance ~5 %): the waves smooth the front
  across the blocks.
- **The mouths' loads are unchanged in kind** (over 10⁻² 16–25 % a pass at passes 379–382; 28.4 % over the whole solve): the
  waves act under the sea and do not touch the rock's way on land. That is basin integration's question (§9).
- So the storm waves are a lawful part of law 4 and stay in the copy behind their switch, but on this calm planet they are
  not the cure of the platforms. What else holds a shelf under the sea: the sea's level over the ages (B236's research, the
  lowstands' shelf break), the front's gravity flows carrying the rock off the shelf to the slope (the delta front's own
  diffusivity `D_g`, a second-hand number, B224 Q4), and less rock reaching the sea (§9).

---

## 9. B251 — basin integration: a full closed body passes its water with its rock

### 9.1 The change [C]

`solve_copy::integrate_full_bodies`, behind `ACCOMMODATION_BASIN_INTEGRATION` (1024; `substance_bench … integrate`), after
each sweep's walk (the game's `deposit_basins_grouped`, untouched):

- **A full body** is a budget's closed body whose every node stands at or over its spill once the walk has laid the sweep's
  rock. It holds no lake to hand its water to the air, so its water crosses the saddle with its rock.
- **Its water** is the discharge at its own tree ends (the rain accumulated down the water's own tree, the passes'
  `Q = A·R`). A dry ring's water stands in its children, so it ends in them and the ring passes none of its own. (The second
  run took the most discharge over the body's nodes, which counted a ring's river into its child lake twice: corrected after
  that run, §9.2.) It is added along the way the walk sends the rock: the saddle's first side's gate, then down the
  receivers to the tree's end. Where that way ends in another full body it goes on from there, never through a body it has
  already crossed; where it ends in a body not full it joins it and stays.
- **Each sweep once.** The routing rebuilds the discharge only before each later share of the sweeps (B65: four routings,
  eight sweeps a pass), so a sweep the routing did not follow first takes the last sweep's added water back out (the
  discharge's fingerprint tells). The sweeps' erosion and the mouths' reading after the walk read the integrated discharge.
- **The next routing** reads a body filled to its spill as flat ground at its saddle's level: no hollow is left, so the
  routing and the budget pass its water on by themselves. The change matters between the walk that fills a body and the
  next routing.

**The first home run was wrong and was stopped at pass 183** (the scratchpad's `s0f/front/home_integrate/v1/`). Two full
bodies whose saddles faced each other passed the same water back and forth up to the walk's hop bound, and a sweep with no
routing before it added its water on top of the last sweep's. Full bodies then read up to 6.6 × 10⁶ km³/yr, about ten
times the rain on the whole planet (~6 × 10⁵ km³/yr over land and sea). Its mouths' readings overstated the water. Both are
cured above; the readings below are the second run's.

### 9.2 The home planet [M]

One home solve on the copy's default law 4 with basin integration and no waves:
`… sag,margin,foredeep,deposit,shelf,freeboard,sink,integrate,column` with `VD_BENCH_SPIKES=1` (the scratchpad's
`s0f/front/home_integrate/`, 2 h 8 min, peak 25.3 GB, digest [d37bd65dedc09ceb, 32108be4d4aa2f8e]). Against S0's cured run (the
same laws without `integrate`) and the storm-wave run (§8.3):

| Reading | S0 cured | Storm waves | Basin integration |
|---|---|---|---|
| Land, share of the globe | 29.3 % | 29.7 % | 28.6 % |
| The highest land | 4 493 m | 4 543 m | 4 351 m |
| Ground within 1 m of the sea (sea floor / land) | 1.37 % (0.93 / 0.44) | 1.52 % (1.05 / 0.47) | 2.54 % (1.78 / 0.76) |
| Ground within 10 m of the sea (sea floor / land) | 3.63 % (1.76 / 1.87) | 4.90 % (2.19 / 2.70) | 5.14 % (2.89 / 2.24) |
| Dry ground cut by the rivers, km³ | 7.78 × 10⁸ | 7.71 × 10⁸ | 8.04 × 10⁸ |
| Rock to the sea, km³ | 6.71 × 10⁸ | 6.64 × 10⁸ | 6.93 × 10⁸ |
| Law 4 laid / the ring fill moved on, km³ | 7.76 / 5.39 × 10⁸ | 7.70 / 5.35 × 10⁸ | 8.10 / 5.63 × 10⁸ |
| Coast nodes | 91 565 | 88 334 | 114 052 |
| The drawn coast on a kernel line / a node's edge (chance ~5 %) | 10.0 / 4.5 % | 7.6 / 3.9 % | 6.5 / 3.7 % |
| Rock to water at the mouths over 10⁻² / 10⁻¹ (the whole solve) | — | 28.4 / 8.9 % | 29.5 / 9.4 % |

The full bodies' water, summed over each sweep: 3–6.6 × 10⁴ km³/yr on average from pass 176 (by 50-pass bins), 1.4 × 10⁵
km³/yr at most (2 900–4 400 bodies a sweep late in the solve). The first run's back-and-forth is gone, but **this run still
overstated the water**: the land's own rain is 1.13–1.16 × 10⁵ km³/yr at passes 176–202 (measured in the run of §9.3), and 18
sweeps passed more than 10⁵. Water from separate closed bodies cannot sum past the land's rain. The cause, a defect in the
bench code: the copy's closed bodies include a nested hollow's DRY RING (its water stands in its child lakes), and its "most
discharge over its nodes" is a river already running into a child, so nested water was counted twice. Cured in the copy
(§9.1); this run was not repeated, because the readings below do not hang on the water's size (§9.3).

The mouths' loads, weighted by the rock, in bins of 25 passes (the share of the rock arriving at over 10⁻² of rock to water by
volume):

| Passes | 175– | 200– | 225– | 250– | 275– | 300– | 325– | 350– | 375– | 400–413 |
|---|---|---|---|---|---|---|---|---|---|---|
| Storm waves (no integration) | 29.8 | 30.0 | 23.3 | 24.9 | 32.5 | 20.3 | 23.7 | 30.6 | 30.0 | 31.4 |
| Basin integration | 30.0 | 27.3 | 27.3 | 24.7 | 32.5 | 22.4 | 25.0 | 29.9 | 35.6 | 28.9 |

(The integration run has no waves; the waves act under the sea and not on the rock's way on land, §8.3.)

- **Basin integration does not cure the mouths' loads.** Bin by bin it agrees with the run without it within a few points,
  and 29.5 % of the rock still reaches the sea at over a hundredth of rock to water (Earth's mean ~2 × 10⁻⁴). So the high
  loads do not sit below full closed bodies, or those bodies' water is far too small to change them.
- **The high loads are steady, not a pulse.** 20–36 % of the rock arrives at over a hundredth in every bin from pass 175 to
  the end, in both runs, and 4–16 % at over a tenth. §6.2's reading that "the rest is the erosion's pulse at pass 176" was
  wrong: it read five passes only.
- **It makes the platforms worse** (an upper bound: the water was overstated). The full bodies' water cuts the ground below them (+3.4 % cut, +3.3 % rock to the sea),
  more of the land is graded to the sea's level and drowned (land 29.3 → 28.6 %, 25 % more coast nodes), and the ground
  within a metre of the sea grows from 1.37 to 2.54 % of the globe. The support map (`home_integrate/integrate_bands.png`
  against `home_cured2/cured2_bands.png`) puts the new sea-level ground in the northern lowlands and along the old coasts.
- So basin integration is lawful and stays in the copy behind its switch (`ACCOMMODATION_BASIN_INTEGRATION`), but it is
  neither the mouths' cure nor the platforms'. The next question is where the high loads come from (§9.3).

### 9.3 Where the high loads come from [M]

A reading added to the copy (`MOUTHS-BY-CATCHMENT`, with `VD_BENCH_SPIKES=1`): each mouth's catchment (the area draining to it
down the water's tree, in nodes of the mean area, ~67 km² a node) and the rock split by it. One run with the integration run's
laws, byte for byte the same world to pass 200 (the scratchpad's `s0f/front/home_catch/`, stopped after pass 200):

| Passes 176–200 | Under 10 nodes | 10–100 | 100–1 000 | Over 1 000 |
|---|---|---|---|---|
| Share of all the rock to the sea | 26–55 % | 2–15 % | 7–28 % | 18–50 % |
| Share of the rock over 10⁻² of rock to water | **90–100 %** | 0–10 % | 0 % | 0 % |

- **The high loads come from small coastal catchments** — under ten nodes, under ~670 km² — in every pass. No mouth with a
  catchment over a hundred nodes reaches a hundredth.
- **It is their own erosion, not rock from elsewhere.** The copy books each mouth's rock by tracing every node's cut down its
  own tree to the sea (`book_mouths`). The rock the walk passes over a full body's saddle (~21 % of the rock to the sea, the
  part the trace cannot see) is spread over the traced mouths in proportion, so it cannot make a mouth's ratio high by
  itself. That is also why basin integration could not change these loads: the full bodies' water does not end at these
  small mouths. (A limit of the reading, registered: where the over-saddle rock truly lands is not read.)
- The mean over all the mouths is 1.5–5 × 10⁻⁵ of rock to water, ten times under Earth's ~2 × 10⁻⁴: the large rivers carry
  little rock, and the small coastal ones carry a lot.

**They do not.** A second reading (`SMALL-CATCHMENTS`, the default laws, the scratchpad's `s0f/front/home_small/`, passes
176–202) walked each small catchment's land upstream from its mouth:

| Rock-weighted medians, passes 176–202 | Mouths over 10⁻² | Other small mouths |
|---|---|---|
| Mouths a pass | 0–63 | 3 250–10 200 |
| "Erosion" (the mouth's rock over the pass's years over its land) | 9–76 mm/yr | 0.01–2.6 mm/yr |
| Rain on the land | 260–1 020 mm/yr | 410–660 mm/yr |
| The highest ground over the sea | 5–743 m (mostly 50–300) | 75–510 m |
| The steepest link to the receiver's base | 0.0004–0.04 | 0.005–0.035 |
| The rock on uplifting ground (the belts) | 0 % in most passes, 1–44 % in seven | 0–38 % |

At 10–75 mm/yr for a 12.5 Myr pass, one to three nodes 50–300 m high on gentle ground would lose 125–940 km of rock. No law
does that, and the belts' uplift is not under most of them. So the rock booked at those mouths did not come from the land
that drains to them at the pass's end.

**THE CAUSE IS THE READING ITSELF [M].** A third reading (`MOUTHS-BY-SWEEP`, the default laws, `s0f/front/home_sweep/`) set
each sweep's booked rock at each mouth against that mouth's discharge AT THAT SWEEP (over the sweep's share of the pass):

| Passes 176–202 | The pass's reading (`MOUTHS`: the pass's rock over the last discharge) | By each sweep's own water | By the mouth's water summed over its sweeps |
|---|---|---|---|
| Rock over 10⁻³ of rock to water | 20–58 % | **0.0–0.1 %** | — |
| Rock over 10⁻² | 10.5–46.7 % | **0.0 %** | **0.0 %** |
| Rock over 10⁻¹ | 0–21 % | 0.0 % | 0.0 % |

The bench's mouths' book read two things wrongly:

1. **The mouths move within a pass.** The book sums eight sweeps' rock at each mouth node, but the reading (and the graded
   front's fans) set it against the mouth's discharge from the pass's LAST routing. A river whose mouth moved between
   routings left rock at a node that, by the pass's end, drains a node or two. Pass 176 shows it alone: no rock kept from
   earlier passes, yet 24.4 % over 10⁻² by the pass's reading against 0.0 % by the sweeps'.
2. **Rock kept at a mouth the coast left** waited in the book at that node and was released passes later, against whatever
   water stood there then: 0.5–53 % of the rock booked from pass 177, from 3 500 kept mouths growing to 19 000.

Every sweep's river carried its rock with ample water: under one part in a thousand everywhere (Earth's mean ~2 × 10⁻⁴).
**So "rock without water at the mouths" was never the game's: it was the bench's book.** The game's solve has no such book;
law 4 and the graded front exist only in the copy.

**The cure, in the copy (`solve_copy.rs`, `book_mouths` and `Shelf::pass`):** the book keeps each mouth's water beside its
rock (each booking sweep's discharge at the mouth over the sweep's years), and every reader takes that water: the `MOUTHS`
readings, the solve's line of the mouths' rock against their water, and the graded front's fans (each block's `Q` and its
main river). A mouth the coast left within the pass hands its rock and water down today's receivers to where the river meets
the sea now (counted: "moved down from mouths the coast left"); only where that way meets no sea does the book keep them.
The three readings that found it (`MOUTHS-BY-CATCHMENT` stays; `SMALL-CATCHMENTS` and `MOUTHS-BY-SWEEP` were removed after
use; their runs' logs stay in the scratchpad).

### 9.4 What this changes [A]

- **The graded front's refusal (§1, B250) rested on the artefact.** Its fans took each block's rock over the end-of-pass
  water at the mouths that booked it, so the "graded slopes of 0.2–0.6" and the "fans 20–87 km tall" were the book's, not
  the law's. The graded front is run again now on the cured book (B250 item 2, B251's "then the front"): one whole home solve,
  `… sag,margin,foredeep,deposit,shelf,freeboard,sink,front,column`, the scratchpad's `s0f/front/home_front3/`.
- **B250 item 1 (the keeping walk) and B251 (basin integration) aimed at a defect that is not there.** Both stay in the copy
  behind their switches; neither is recommended. What stays true of the game's walk: a full closed body passes its rock on by
  the first side that is the sea's or a body not yet full, never into a spilling hollow, so its rock can take another side
  than its water would. That rock (about a fifth of the rock to the sea) is spread over the traced mouths in proportion, so
  where it lands is still unread (registered, small).
- **Basin integration's water was also overstated** (nested rings counted twice, §9.2); cured in the copy, not run again.
- **The ring fill (law 4's default) never read the mouths' water**, so S0's and the storm waves' readings (§8.3) stand; only
  the kept rock now reaches the sea where the river does, a small change in where the sources stand.

## 10. The graded front on the cured book — the verdict (B252's first step)

### 10.1 The run [M]

One whole home solve on the cured book (§9.3) with the graded front and the faster fan planning (each fan planned in one
sweep on every core; the same law): `sag,margin,foredeep,deposit,shelf,freeboard,sink,front,column`, the scratchpad's
`s0f/front/home_front8/`. Finished 2026-11-14 22:39: 37 119 s (10 h 19 min), max RSS 17.6 GB, peak footprint 27.1 GB (more
than the Mac's 24 GB; it swapped for part of the run). The world's digest `[9a9eb743e85135d5, 7d923dd050d69a04]`. The column's
checks pass (0 covered nodes more than a metre from the world's rows).

Over the whole solve (passes 176–414):
- **The mouths:** rock to water over 10⁻³ by volume 0.1 % of the rock to the sea, over 10⁻² and 10⁻¹ 0.0 %; at mouths with
  no discharge 0.0 %; moved down from mouths the coast left 35.5 %.
- **The shelf:** handed to the sea 6.720 × 10⁸ km³; laid 8.625 × 10⁸, taken back 1.905 × 10⁸; 59.2 % of the laid rock within
  200 m of the sea's level; carried at the end 4.636 × 10⁴ km³. Held blocks 472 149 over the passes (1 140.5 a pass).
- **The delta tops:** 8.104 × 10⁸ km³ laid by 469 398 fans; the graded slope by rock 3.24 × 10⁻⁴; the steepest fan of the run
  4.6 × 10⁻² (1 in 22), late passes at most 3.3 × 10⁻², 0.2 % of λ over 10⁻².
- **The sink** to the mantle 5.705 × 10⁸ km³; the laid rock standing at the end 5.21 × 10⁷ km³ on oceanic crust, 4.10 × 10⁷
  on continental.

### 10.2 The readings against the ring fill [M]

`readings.log`; the ring fill is S0 cured (`s0f/home_cured2`), the storm waves §8.3, basin integration §9.2.

| Reading | graded front | ring fill | storm waves | basin integration |
|---|---|---|---|---|
| Within 1 m of the sea (% of the globe) | **0.352** (floor 0.120, land 0.232) | 1.371 | 1.519 | 2.540 |
| Within 10 m of the sea (% of the globe) | **2.866** (land 2.224) | 3.627 | 4.895 | 5.136 |
| Land (% of the globe) | 30.5 | 29.3 | 29.7 | 28.6 |
| Highest land | 4 380 m | 4 493 m | 4 543 m | 4 351 m |
| The coast on a kernel line / a node's edge (chance ~5.1 %) | **6.1 / 4.8 %** | 10.0 / 4.5 % | 7.6 / 3.9 % | 6.5 / 3.7 % |
| On a law-4 block's edge | 1.2 % | 1.2 % | 0.9 % | 1.0 % |
| The sea's rise over the solve | +44 m (2 862 → 2 906) | +75 m | | |
| Bare land | 67.3 % | 68.0 % | | |

The land's height: median 210 m, mean 395 m; over 1 / 2 km 10.5 / 2.3 % of the land. Against the ring fill
(`raised_vs_cured2.log`): coastal nodes over 1 km 0.213 % against 0.570 % (highest 2 460 against 3 044 m); land where the ring
fill holds the sea 2.008 % of the globe, its height median 16 m, 99th 222 m, highest 1 916 m, 0.010 % of it over 1 km.

### 10.3 The thickest cover: polar basins filled to the sea [M][A]

Cover thickness 50th / 90th / 99th / 99.9th / max: 45 / 940 / 3 809 / 9 274 / 12 512 m (the ring fill: 99.9th 5 777, max
9 778 m). The 3 304 nodes over 10 km lie in 6 clusters in polar basins (−77° to −82°): marine rock laid in passes 397–405, up
to 5 km in one pass; the floors sank 3.3 km under it; the first ground −6.3 km, the ground now 42 m under the sea. By Airy's
balance a basin d deep under water filled to the sea holds d·(ρ_m − ρ_w)/(ρ_m − ρ_s) of rock: with d 6.3 km, the copy's
sediment 2 400 kg/m³, a mantle of 3 300 kg/m³ and water 1 000 kg/m³, 6.3 × 2 300 / 900 ≈ 16 km [A]. Earth's thickest such
basins hold 15–20 km. **Lawful; no change.** The late uplift spikes (sea nodes raised 4–7 km in one pass, passes 385–407)
appear identically in the ring fill, basin integration and the storm waves: older than the deltas, registered.

The coded column: 74.9 MB planet-wide (72.5 MB as formations); 8 918 nodes over 127 packages, at most 326 packages a node.

### 10.4 A defect in the fan's plan: a mouth that stands over the sea [C][M]

Each pass reported its highest delta apex 1.5–3.0 km over the sea (2 991 m at pass 402), yet no high coast stands (§10.2).
`fan_plan` (`solve_copy.rs`) starts its flood at the key `max(z_mouth, sea)`, and each neighbour's threshold inherits the
larger of the two. When the mouth node stands over the sea, the whole body under it joins at one key: the fan lays nothing,
reports the mouth's own height as its apex, and reads every node (the late passes' slowness). Its volume goes to the shelf's
carry, which the next pass's largest source takes: the rock is laid one pass late at another mouth. Measured by the probe test
`probe_a_fan_from_a_mouth_over_the_sea` on the home moon (27 744 nodes): 0 writes, 0 put, apex 2 000 m (the mouth), reach
0 m, 27 744 nodes read, for 2 × 10⁹ and 4 × 10¹⁰ m³.

**The cure, built in the copy (2026-11-15) [C][M]:** a mouth over the sea is the fan's source, never one of its filled
nodes — `fan_plan` starts its flood from the mouth's ring at their own thresholds (the least apex the sea's level) and counts
the mouth among the nodes it read; the halving reference (`fan_fill`, `fan_plan_by_bisection`) takes the same rule. The probe
became the test `a_fan_from_a_mouth_over_the_sea_lays_its_rock_in_front_of_it`: from a mouth 2 km over a flat floor 50 m
under the sea, fans of 2 × 10⁹, 4 × 10¹⁰ and 3 × 10¹¹ m³ lay their rock in the sea round the mouth (the mouth untouched, the
rest under a sixteenth a raised node), their apexes metres over the sea, the flood reading under a tenth of the moon's nodes,
and the flood and the halving give the same rises, reach and apex. `the_flood_lays_what_the_halving_lays`,
`the_delta_fan_lays_its_volume_round_its_mouth` and `the_fans_on_every_core_lay_the_same_bytes` pass unchanged. The solve
prints a new reading: the fans from a mouth over the sea, their rock and the highest such mouth. Where those mouths come from
is measured in the next run; the likely source is law 4's held blocks, which lay their ocean nodes to the block's bilinear
target with no bound at the sea (registered, unmeasured).

### 10.5 Renders in the game's drawing [M]

In the game's drawing (`client-front8`, `--features dev-control,render`; the window's path: the reconstruction at 0.67, the
one geometry pass, ground library `built29`, the relief, the contact shadows, the cover, the wet ground, the far shares;
clouds OFF so the ground is seen), headless at 1916 × 1075, on the scratch slot 9 (a copy-on-write clone of slot 8's stores;
the bench worlds put in by `planet_stand store-put` with their wind by `store-wind`; today's world the clone as it is).

**The stands, by rule** (`column_bench delta-stands`, the doc's own mode): regions of eight-connected nodes of two kinds —
NEWLAND, land in the graded front and under the sea in the ring fill; PLATFORM, the ring fill's land within 1 m of the sea —
each region's most central node (the most region nodes within two rings), the largest regions whose stand has the boot
clock's star at least 25° up. Newland 1–4: 420 000 / 180 000 / 121 000 / 97 000 km², medians 28 / 15 / 21 / 11 m in the
graded front; platform 1–2: 16 000 / 14 000 km². The ground at each stand (ring fill / graded front / today, over each world's
sea): newland 1 0 / 56 / −64 m; newland 2 −47 / 47 / −33; newland 3 −9 / 49 / +120; newland 4 −117 / 4 / −82; platform 1
1 / 143 / 1; platform 2 1 / 20 / −419. The eyes: 3 km up 12 km back and 30 km up 45 km back, looking at the stand (each over
its world's sea plus the stand's ground over it); the shot when the client's own counters say the fine ground is whole
(nothing pending, the rough pieces steady for two minutes) or at 12 min.

**Seen (36 shots, the owner's page, 2026-11-15) [M]:**
- THE RING FILL'S OWN DEFECTS are gone in the graded front at the same eyes: straight-edged sand platforms at the sea's level
  (newland 4), chains of rounded lakes the shape of 8 km node squares and stepped colour edges (newland 1, platform 2). The
  graded front draws curved coasts and dendritic valleys there.
- LOW LAND IS DRAWN AS DENSE SMALL HILLS IN ALL THREE WORLDS, today's game included (platform 1, newland 2, newland 3). A
  plain the rivers built should be flat with channels. Likely cause [A], unmeasured: the fine levels (128 m, 16 m) solve the
  joint law's EROSION steady state around each node's mean (B80, B84, B97) and hold no law for aggrading ground, so every
  land point becomes hills about its 8 km mean. A fine-level defect, not the graded front's.
- THE SAME RELIEF DROWNS VERY LOW LAND: where the graded front's land stands a few metres over the sea (newland 4, 4 m at the
  stand) the hills' valleys fall under the sea; the plain is drawn as shallow water with bars and drowned dendritic valleys.
- THE LINE WHERE THE HILLS END (graded front, ring fill) is the test's limit: a bench world's fine tiles are solved only
  around the eye (the advance calculation takes ~1–2 days a world version, B217); beyond, the drawing stands on the 8 km
  rows (B125). Today's world, whose stored tiles reach farther, shows no such line at newland 2–3.
- Today's game holds sea at four of the six stands.
- Smaller: thin dark spikes on the horizon (skirts) in a few views; bright glints on the ring fill's shallow water.

**Close and walker views (35 shots, the owner's page, 2026-11-15) [M].** The eyes: 200 m over the stand's 8 km ground,
2.5 km inland, looking at the sea's level 9 km seaward; the walker 2 m over the DRAWN ground under each 200 m eye (the 200 m
capture's own stamp, `eye_body_m` and `surface_m`; `ground_poses.py`), or 2 m over the sea where that ground is under it,
facing the same target 6° down. Every shot whole (nothing pending) except today's newland 4 at 200 m (12 pending), which
therefore has no walker view. The drawn ground under the walkers (ring fill / graded front / today, over each world's sea):
newland 1 −1.5 / +55.8 / −62.3 m; newland 2 −40.0 / +59.4 / −33.4; newland 3 −10.3 / +26.3 / +105.7; newland 4 −104.0 /
−7.7 / —; platform 1 −1.0 / +152.3 / −1.9; platform 2 −0.1 / +24.4 / −474.8.
- CLOSE UP THE GRADED FRONT'S LOW LAND IS STEEP ROCKY HILLS: from 200 m fields of sharp knolls (newland 1–3, platform 1); on
  foot steep grassy hillsides with bare rock faces and rock ridges behind (platform 1 at +152 m reads as mountain country).
  Only platform 2 (+24 m) reads as a gentle plain from 200 m, and as smooth rolling hills on foot. The same fine-level defect
  as above, seen where it is worst.
- THE RING FILL'S PLATFORMS are dead flat from 200 m and on foot (rippled sand, or soil with grass), drawn dry although their
  drawn ground stands 0.1–1.5 m under the sea's level.
- TODAY'S GAME: sea at four stands; platform 1 a sandy plain at a beach (200 m) and rolling grassy hills with stones (foot);
  newland 3 a green plain and a gentle green steppe, the set's most believable walker view.
- CAMOUFLAGE on foot at its worst (the mountains' failure 3): grey rock patches with hard blob edges over grass (graded front,
  newland 2 and 3). Stars in the lit sky in every shot (the mountains' failure 6).
- TWO DRAWING DEFECTS, both straight lines by B233: (a) ROWS OF SMALL RECTANGULAR BLOCKS ON THE HORIZON over flat ground
  (clearest on foot on the ring fill's platforms; the "thin dark spikes" above are the same); a guess [A], unchecked: single
  finished fine tiles standing over the 8 km rows of these partly solved bench worlds, or the pieces' skirts. (b) THE NEAR
  WATER CARRIES A STRAIGHT-EDGED FRAME along the picture's left, right and bottom edges (a screen-space pass's border, by its
  look) and shows the floor through the water as dark patches with sharp edges (ring fill newland 2 and 3, graded front
  newland 4's thin dark line).

### 10.5b Law 4 with the storm waves and the graded front with the fan's cure, on the home planet [M] (2026-11-15)

B252's next step, run after B253's fixes (`s0f/front/home_waves_front`; laws sag, margin, foredeep, deposit, shelf, freeboard,
sink, front, waves, column; all 10 cores; `VD_BENCH_TIMES`): **2 h 31 min** (9 045 s; the graded front's run alone took
10 h 19 min), 26 555 s of CPU — about 2.9 cores on average; 17.7 GB at the peak. THE STAGES' WALL TIMES (the new reading):
the shelf with the fans 3 179 s, the sweeps 2 497 s, the climate with the budget and the routing 2 253 s, the rebound 145 s —
the fans are the next step to spread over the cores (each pass plans them on every core and plans again on one the ~7 % an
earlier fan made stale).

| Whole planet, at the end | graded front (front8) | + storm waves + the fan's cure |
|---|---|---|
| Ground within 1 m of the sea | 0.352 % | 0.410 % |
| Ground within 10 m of the sea | 2.866 % | 2.735 % |
| Coast on a kernel line (chance 5.0–5.1 %) | 6.1 % | 6.5 % |
| Land | 30.5 % | 32.4 % |
| Highest land | 4 380 m | 4 531 m |
| The highest delta apex at the last pass | 2 115 m over the sea | 775 m |

The fan's cure works: no mouth over the sea lays its delta one step later at another mouth; the delta tops 1.5–3 km over the
sea are gone. The storm waves move the bands little (law 4 lays 62 % of its rock within 200 m of the sea's level). The
mouths' rock against their water over 10⁻³: 0.2 % of the rock handed the sea. The rivers' deposit lays 0.2 % of the dry
ground's cut. Renders of this world: with the next render session.

### 10.6 Recommendation [A]

Keep the graded front as law 4's form, with the fan's cure (§10.4). Next, by B252's order: law 4 with the storm waves and the
graded front together on the home planet, counting the mouths over the sea and the held blocks' heights over it; then S1–S6.

---

## 11. Files

Changed (bench only; the game's solve untouched):
- `crates/bins/src/solve_copy.rs` — the graded front behind `ACCOMMODATION_GRADED_FRONT` (128): the coupling by the wet
  cross-section, the obstacle in the covered set's rounds, the held block's lay at the sea in the mean, the delta fans
  (`fan`, `fan_fill`, `FanScratch`), the topset staged and laid apart (`Shelf::topset`, `Lay::Topset`, the column's land
  system); S0's ring fill kept as the default; the readings (`FANS`/`MOUTHS` with `VD_BENCH_SPIKES=1`; the mouths' rock against
  their water and the obstacle's line at the solve's end); THE CONTROL'S CURE (`state.mark_lakes(t0)` in the pass,
  `lake_records_at` at the end, the test's own check of the lakes' record); the unit test
  `the_delta_fan_lays_its_volume_round_its_mouth`.
- `crates/bins/examples/column_bench.rs` — modes `cover-stands` (the rule) with `COVER_STANDS` beside `STANDS`, `coast` (the
  drawn coast on the lattice, planet-wide), `bands` (the bands-at-the-sea map); `hyps` prints the 1 m and 10 m bands.
- `crates/bins/examples/substance_bench.rs` — the law name `front`.
- `crates/bins/examples/control_parts.rs` (new) — the game's solve and the copy's artifacts compared part by part (`dry`,
  `wet`, `wet-short`).
- `docs/investigation/2026-11-12/s0_column_faults.md` — §9 items 1 and 9 point here.
- B250 (§6–§8): `solve_copy.rs` — `ACCOMMODATION_ROCK_WITH_WATER` (256, `deposit_keeping`, `keep_step`, `keep_fill`, the
  readings `kept_over`, `bodies_over`) and `ACCOMMODATION_SHELF_WAVES` (512, `wave_of`, `wave_d`, `wave_mean_d`,
  `Shelf::wave_climate`, the face gain in law 4's step, the `WAVES` reading; the unit test `the_storm_waves_follow_their_laws`);
  the column test's `VD_COLUMN_EXTRA=keep,front,waves`; `substance_bench`'s `keep` and `waves`. Runs: `keep_solve.log` (item 1
  to pass 180), `moon_keep.log`, `moon_waves.log`.
- B251 and the book's cure (§9): `solve_copy.rs` — `ACCOMMODATION_BASIN_INTEGRATION` (1024, `integrate_full_bodies`,
  `discharge_print`, `INTEGRATED`; a body's water the discharge at its own tree ends); the `MOUTHS-BY-CATCHMENT` reading; THE
  MOUTHS' BOOK WITH ITS WATER (`book_mouths` books each sweep's discharge × years beside the rock; `Shelf::pass` moves a left
  mouth's rock and water down today's receivers; the readings and the fans read the booked water; `ShelfReadings::moved_down`);
  `substance_bench`'s `integrate`. Runs: `home_integrate/` (v1 stopped, v2 whole), `home_catch/`, `home_small/`,
  `home_sweep/` (each to pass ~201), `home_front3/` (the graded front on the cured book).

- §10 (2026-11-14/15): `solve_copy.rs` — THE FAN BY ITS FLOOD (`fan_plan`: each node joins at its threshold, a priority
  flood, one sweep a fan; `fan_plan_by_bisection` the tests' reference), THE PIPELINE (`lay_fans`: planners plan ahead on the
  ground as it stands, the main thread lays in order, `fan_stale` plans again), the mouth over the sea's cure (`fan_plan`,
  `fan_fill`, the bisection's low bound; `ShelfReadings::fans_over_sea`, `fan_over_sea_volume`, `fan_mouth_over_sea_max`);
  the tests `the_flood_lays_what_the_halving_lays`, `the_fans_on_every_core_lay_the_same_bytes`,
  `a_fan_from_a_mouth_over_the_sea_lays_its_rock_in_front_of_it`. `vd-terrain` — `MacroLattice::chord_between_directions`
  (its test `chords_between_neighbours_are_about_a_node`). `column_bench` — mode `delta-stands A B [C]` (`VD_STAND_SUN`,
  `VD_STAND_SUN_MIN_DEG`). Runs: `s0f/front/home_front8/` (world.art, readings.log, raised_vs_cured2.log); the renders'
  scripts and shots in the scratchpad's `front_renders/`.

Runs (outside the repo, the scratchpad's `s0f/front/`): `probe2_solve.log` (the second form to pass 180), `home_probe/solve.log`
(the same with the mouths' reading), `moon_wet_front.log` (the first form on the wet moon), `moon_ring_check.log` (the default
form against S0's wet moon), `control_wet*.log`, `control_dry_debug.log`, `control_test.log`, `cover_stands_cured2.log`,
`before_bands.log`. Support pictures: `~/Downloads/voxeldust_column_front_2026-11-13/`.
