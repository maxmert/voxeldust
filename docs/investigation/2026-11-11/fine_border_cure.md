# One drainage at the 16 m tiles' borders (ruling B231): a design study with bench numbers

Written 2026-11-11 under B231 (the owner: "Contact rule + design the border cure"). The bench is the game's own 16 m
solve (`fine::l2::solve_l2_traced`) on the home planet's stored 128 m tiles, run with bench switches
(`fine::refine::SteadyBench`); the game's default solve is unchanged and re-checked byte for byte against the stored
raw tiles (9 of 9 at stand 168007). Nothing here is built into the game. The bench: `crates/bins/examples/fine_converge.rs`.
MEASURED marks a bench number, EST an estimate, [M] a source from memory.

---

## 0. In one page

1. **The defect.** Two neighbouring 16 m tiles both solve a 2 km wide strip about their shared border (each raw raster
   reaches 1 km past its node). Today their heights there differ by MEASURED 15.3 m RMS (168007) and 13.7 m (5121968).
   SETTLED by the contact rule (B231) they differ MORE: 18.4–19.5 m and 17.6 m. The settled tiles each land on their own
   drainage, and the stitch's cut (Efros & Freeman, ±56 cells, an 8-cell smoothstep) has no line where the two agree.
2. **The cause.** The 16 m steady form is not unique: which 16 m channel a hillslope joins is decided by capture during
   the passes, and each tile's passes see a different domain — its own rim exits (the 128 m links crossing its rim, held
   at the drawn ground), its own rim inflows and its own buffer. A converged tile is a fixed point of its own domain.
3. **What a cure must keep** (§3): no seam and one generic stitch (W16, B81), a finished tile depends on its eight
   neighbours only and the same bytes on every host (B83, B85), the 16 m form is the start plus the law's change finer
   than 128 m (B96, B179 Q4), no pinned channels standing as walls (B97), no caps or knobs (B23, B38).
4. **Candidates** (§4): (a) the 16 m drainage REFINES the 128 m drainage — each 16 m point drains inside its own 128 m
   cell or into the cell its 128 m cell drains to, so both tiles route across their border by the one shared 128 m tree;
   (b) a shared border strip solved once; (c) Dirichlet rims from the 128 m ground; (d) a wider solve buffer; (e) the
   tile split into 128 m drainage basins, each solved once from its mouth — a solve whose result depends only on its own
   basin.
5. **Measured** (§5; B233's seams in the finished ground, 32-cell strips each side of every border of a 5 × 5):
   - The STRAIGHT-EDGED steps in slope, past `S_c` and bare share are the node PROVINCE's (each 16 m point reads its own
     node's province): 6–15 points of bare share where the province changes, no more than across a tile's own middle line
     (≈ 2 points) where it does not. No drainage cure touches them; the world move's per-point interpolated columns
     (`world_move_outcrop_design.md` §4.1, §5.1, slice S3) are their cure.
   - The DRAINAGE seam lies on the stitch's cut: the two solves still differ there by 2.3–3.7 m RMS today, 7–15 % of the
     cut's cells by more than 4 m — broken valleys along a meandering line, not a straight one. Settling (B231) raises it;
     (a), (d) and (h) do not remove it.
6. **Recommended** (§6): (e) the basin decomposition with (a) as its routing rule, benched next; the provinces' edges by
   the world move's S3. No straight edge remains after both IF (e) passes its bench; today two kinds remain: the province's
   (straight, at node borders) and the drainage's (meandering, on the cut).

---

## 1. How a 16 m tile is solved today (code-read)

- **The domain** (`fine/l2.rs`, `l2_domain`): the tile's node and a buffer of a quarter node each side (`BUFFER_SHIFT` 2:
  2 km on the home planet), about 580 000 hashed Poisson points (global: two tiles hold the same points where they meet).
- **The 128 m flow** (`l2.rs`, `flow`): the 128 m points over the node and three nodes each side, on the drawn (finished)
  128 m ground, their tree and water, each node's rate read back by the joint law (the median over its links under
  `tan 35°`), each point's rate by a Gaussian of the logarithms. The finished 128 m ground is shared, so two neighbouring
  tiles see the same 128 m tree over their common ground (away from their flow regions' far rims).
- **The rim** (`refine.rs`, `setup`): a 128 m link that leaves the 16 m domain makes the 16 m point nearest its crossing
  an OUTLET at the drawn ground along the link (a Dirichlet anchor); a link that enters hands its water to the point
  nearest its crossing. Each tile's rim lies 2 km inside its neighbour's node: the two tiles' anchors and inflows differ.
- **The steady form** (`refine.rs`, `steady`): each pass builds the 16 m drainage from the last heights, accumulates the
  water, stands each point over its receiver by the joint law's slope (the bed's erodibility and hold, the rock law's
  failure cycle; B202–B212), the half step from the second pass (B92); the settle law ends the passes (no 128 m cell's
  mean moves more than 1 m) within `STEADY_BOUND` (180). B229/B231: the contact rule and a bound high enough.
- **The raster** (`refine.rs`, `raster_carved`): the tile and half its buffer (1 km each side), B96's form: the drawn
  128 m ground plus the law's raster less its own 128 m box means read back by the same Catmull-Rom.
- **The finish** (`fine/stitch.rs`, `fine/finish.rs`): along each edge the cut is the row-by-row least-difference path
  within ±56 cells (`margin − BLEND`), in two halves from each corner point to the midpoint (B85), crossed by an 8-cell
  smoothstep (`BLEND`). The cut finds the line where the two rasters agree best; it cannot make them agree.

## 2. Why the two solves differ

The joint law's steady state on a drainage tree is unique FOR A GIVEN TREE, but the tree is itself chosen by the passes
(each pass's steepest descent on the last heights), and many trees are steady (B92/B93's capture between a divide's two
sides). Two tiles start from the same drawn ground and the same points, but their first heights are anchored at
different rim exits, so the slopes differ by a little everywhere; on the near-flat divides and in the hollows (92 % of the
16 m points stand at the threshold, B229) a little decides where a hillslope drains. MEASURED: before convergence the two
solves stay nearer their shared start; as they converge, each moves to its own drainage (§5, "today" against
"contact").

## 3. The rules a cure must keep

| Rule | What it asks of the border cure |
|---|---|
| W16, B81 (no seams; ONE generic stitch; G-SEAM blocking) | one surface across the border, by the one machinery at every level |
| B83, B85 (the corner rule; a finished tile depends on its eight neighbours only; the shard ships finished tiles) | no chain of dependence past the 3 × 3 block; the same bytes on any host and in any order |
| B92, B93 (the 128 m drainage, rebuilt every second round) | the drainage stays the law's own, built from the heights |
| B96, B179 Q4 (16 m = the start plus the law's change finer than 128 m) | the 128 m ground is not moved; only the change under 128 m is the 16 m level's |
| B97 (the 16 m law is the 128 m law; no pinned channels) | no 16 m point held at a coarser height inside the domain (walls) |
| B23, B38 (no caps, no knobs) | any size the cure needs is the machinery's own (a buffer, a band), never a tuned constant |
| B231 (the contact rule; the settle law ends the passes) | the cure must converge too |

## 4. The candidates

**(a) THE FINER DRAINAGE REFINES THE COARSER.** A 16 m point may drain only into a neighbour inside its own 128 m cell
(its nearest 128 m point's Voronoi cell, `Setup::cell_of`) or inside the cell its 128 m cell drains to (the 128 m tree's
receiver). Where no allowed neighbour stands lower, its steepest lower neighbour of any. The 128 m tree is the law's own
drainage on the shared finished ground, so both tiles route every hillslope across their border into the same 128 m
valley by construction; inside a 128 m cell the 16 m law is free. This is W16's rule for the drainage: the finer refines
the coarser and never contradicts it. It pins no height (B97 kept), moves nothing at 128 m (B96 kept), adds no constant.
Bench: `--refine-coarse`.

**(b) A SHARED BORDER STRIP SOLVED ONCE.** A window centred on each edge (and each corner), solved once, read by both
tiles. Its inputs lie in the 3 × 3 block, so B85 holds. But the tile's own solve and the strip's solve still meet inside
the tile, and there they differ as much as two tiles do today: the seam moves inward, it does not go. Refused on analysis.

**(c) DIRICHLET RIMS FROM THE 128 m GROUND.** Every rim point an outlet at the drawn ground (today only the 128 m links'
crossings are). The rims of two neighbours still lie in different places (each 2 km inside the other's node), so the
strip between them sees two different anchored rims; and every rim point an outlet drains hillslopes out of the domain
that the law would carry inward. Not measured: it changes the law near the rim and leaves the two rims apart.

**(d) A WIDER SOLVE BUFFER.** The buffer half a node (4 km) in place of a quarter (2 km); the raster and the finish
unchanged. The strip is then 3–5 km from either rim. It weakens the rims' reach but cannot make a non-unique steady state
unique. Bench: `--buffer-shift 1`. Its price: about 1.8 times the points.

**(e) THE BASIN DECOMPOSITION.** Cut the shared 128 m channel network into reaches by a rule of the network itself
(e.g. at each confluence where the upstream area doubles), and solve the 16 m law once per reach's basin: its rim on the
128 m divides (no 16 m water crosses a divide), its one outlet at the reach's mouth on the drawn ground, the water of the
basins above entering as the 128 m flow's own discharge. A basin's solve depends only on its own basin, so every tile
that draws a cell reads the same bytes: no strip of two answers at all. The basins meet on divides (a ridge, the natural
place for a break) and at reach mouths. Its risks: a step at each mouth where the 16 m channel profile parts from the
drawn 128 m one (B97's wall, smaller: one anchored point per reach), a basin longer than the 3 × 3 block (B85; cut a reach
where its basin would leave the block), and its own convergence. Not measured here (a new solve driver).

## 5. Measured at 168007 and 5121968

Two readings, both on the game's own solve and finish (the bench's "today" raws are the stored raws byte for byte):

- **The overlap**: the RMS height difference between two neighbours' raw rasters over the cells both hold (a strip about
  2 km wide), over the borders of a 3 × 3 (12 borders) or a 5 × 5 (40 borders).
- **The seams in the finished ground** (B233), over every border between two finished tiles of a 5 × 5 (12 borders):
  (i) the step across the border in 32-cell strips each side — the mean slope, the share past `S_c` and the soil law's
  bare share — against the same step across each finished tile's own middle lines (18 lines, no border there: the
  ground's own variation); (ii) the two rasters' difference ON the stitch's cut (what the 8-cell blend spreads across the
  seam), and the share of the cut's cells more than 4 m apart.

| Stand, form | Passes (s a tile) | Overlap RMS | On the cut | Border steps: slope / past S_c / bare (mean, points) | Middle lines (control) |
|---|---|---|---|---|---|
| 168007 today (bound 180) | 180, never settled (36–47) | 15.3 m (3×3); 13.6 m (5×5) | 2.25 m, 7.1 % > 4 m | 0.054 / 4.38 / 5.23 | 0.024 / 1.32 / 2.05 |
| 168007 contact | 648–1 254 (107–177) | 18.4 m | — | — | — |
| 168007 contact + (a) | 250–842 (53–107); 5×5: 148–1 369 (62–207) | 16.8 m; 15.8 m (5×5) | 2.82 m, 10.7 % > 4 m | 0.054 / 4.34 / 5.18 | 0.028 / 1.22 / 1.82 |
| 168007 contact + (d) | 1 042–2 000, 4 of 9 unsettled (345–563) | 18.0 m | — | — | — |
| 5121968 today | 180, never settled (43–51) | 13.7 m (3×3); 15.5 m (5×5) | 3.71 m, 14.9 % > 4 m | 0.022 / 1.00 / 2.18 | 0.019 / 1.51 / 2.20 |
| 5121968 contact + full step | 265–793 (83–144) | 17.6 m | — | — | — |
| 5121968 contact + (a) | 5×5: 521–2 000, one at the bound (241–626) | 16.8 m (5×5) | 3.63 m, 16.7 % > 4 m | 0.026 / 1.25 / 2.27 | 0.018 / 1.53 / 2.19 |
| 168007 (h) built once on the drawn ground | 1 (31–59) | 15.0 m (5×5) | 2.94 m, 9.3 % > 4 m | 0.087 / 5.99 / 6.86 | 0.022 / 1.02 / 1.70 |
| 5121968 (h) built once | 1 (28–51) | 18.6 m (5×5) | 4.25 m, 16.7 % > 4 m | 0.042 / 2.98 / 3.64 | 0.023 / 1.48 / 2.02 |

Seconds are a tile's wall time with nine solving at once on this Mac's fourteen cores. (h) is B92's "built once" form
(the drainage of the drawn ground, one full pass), tried as a local rule: its first tree is the same in both tiles, but
its heights still run to each tile's own exits, and it makes the steps worse (B93 refused it at 128 m for walls).

**What the numbers say.**

1. **The straight-edged steps in slope, past `S_c` and bare share are the PROVINCE's, not the drainage's.** At 168007 the
   six borders where the node's province changes (shelf ↔ basement ↔ folded belt) step 6–15 points in the bare share
   and 1.4–13 points past `S_c`; the six borders inside one province step 0.0–3.2 points, no more than across a tile's own
   middle line (2.05). At 5121968 (one province over the block's borders) every border steps no more than the middle lines.
   The cause is each point's province read from its own node (`fine/l2.rs:325-337`, `fine/l1.rs:805-813`); the cure is the
   world move's per-point interpolated columns (`world_move_outcrop_design.md` §4.1, §5.1, slice S3: the contacts where the
   ground cuts the interpolated surfaces, so they follow the ground, B233), measured there, not here.
2. **The drainage seam is real but sits on the cut.** Where the provinces agree, the two neighbours' solves differ by
   13.6–15.5 m RMS over their strip; the cut finds the line where they agree best and still meets 2.3–3.7 m RMS, 7–15 % of
   its cells more than 4 m apart, which the 8-cell blend turns into a crease: a valley that does not cross the cut, a
   ridge that ends at it. It does not show as a straight step in the 32-cell strips (the cut wanders ±56 cells), so the
   rendered shade shows broken valleys along a meandering line, not a straight one.
3. **Settling makes it worse; (a), (d) and (h) do not cure it.** Settled by the contact rule, neighbours disagree more
   (18.4 m; on the cut 2.82 m, 10.7 %, against today's 2.25 m, 7.1 %); (a) takes back a tenth of the overlap (16.8 m) and
   settles faster, but leaves the cut as it was at 5121968 (3.63 against 3.71 m); (d) gains nothing at three to four times
   the time; (h) is worse at both stands. A non-unique steady state solved on two domains gives two answers however the
   domains are dressed.
4. **The price of settling** (B231's contact rule with the bound raised): 62–207 s a tile at 168007 and 241–626 s at
   5121968 against today's 36–51 s at the bound (nine at once). At 5121968 one tile still reached 2 000 passes.

## 6. Recommendation

1. **The provinces' straight edges: the world move's per-point columns (S3), as designed** — no border cure is needed for
   them, and none can cure them.
2. **The drainage seam: (e), THE BASIN DECOMPOSITION, with (a) as its routing rule** — the only candidate whose answer for
   a cell does not depend on which tile asks, so two tiles hold the same bytes and the cut meets no difference. It is a new
   solve driver and must be benched before it is built:
   - **The partition**, a law of the shared 128 m network (the finished 128 m ground's own tree, the same on every host):
     a reach ends at a confluence where the upstream area at least doubles (Horton–Strahler's ordering read by area); its
     basin is every 16 m point whose 128 m cell drains to the reach before the next mouth (the (a) rule inside it).
   - **The rim**: the 128 m divides (no 16 m water crosses one). Across a divide the law already holds each side
     independently (each point stands over its own receiver), so two basins meeting there add no new kind of break; the
     rock envelope (B212) is read after the solves over the union, as today over a tile.
   - **The mouth**: the reach's lowest 16 m point on the drawn 128 m ground (the 128 m level's own channel height); the
     water of the basins above enters as the 128 m flow's discharge there.
   - **B85**: a basin larger than the 3 × 3 block breaks "a finished tile depends on its eight neighbours only"; a reach is
     cut where its basin would leave the block of the tile that holds its mouth (Q2).
   - **Its risk**: a step at each mouth where the 16 m channel profile parts from the drawn 128 m one (B97's wall, one
     anchored point a reach; measured first); its convergence (each basin small: EST far fewer passes).
3. **Until (e) is benched, keep the game's form** (the contact rule adopted by B231 changes the convergence, not the
   seam).

## 7. Questions for the owner

- **Q1. Bench (e) next?** Recommend YES: on the same two stands, with the cut's residual and the mouths' steps as its
  gates (target: the residual under the heights' quarter-metre step).
- **Q2. A basin larger than the 3 × 3 block?** (a) cut the reach at the block's edge (keeps B85; a mouth anchored where
  a river leaves the block — a lawful point, not a line); (b) let a finished tile wait for a larger block (amends B85).
  Recommend (a).
- **Q3. The order with the world move?** Recommend: the world move's S3 (the provinces' edges, B229's convergence) first,
  then (e) on its per-point columns, so the 16 m tiles are solved again once.
