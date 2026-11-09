# The cliffs carved by law in the volume — design (rulings B193–B200)

**REVISION 2, 2026-11-06** — answers both reviews (§9.1 the rules, §9.2 the code) and the thin layers' sources (§9.3); the
owner: "Do the side comparisons with proper build" (B200). Revision 2 is §R below; revision 1's §0–§8 stay for the record
where §R does not replace them. A design only: no code moves before the owner's word on §R.8.

## R. REVISION 2

> ★ RETIRED BY RULING B206 (2026-11-07): the 1 m wall design below (the face word, the kernel at the five doors, the bounds,
> the SL6 crossing) is not built. The hard beds stand at their own slope in the 16 m solve (§R.10, §R.11). §R.1 item 1 (each
> point as its own bed) stands; the cap-rock bench's retirement and the macro solve's harmonic K stand.

### R.0 For the owner

The cliff is decided ONCE where the laws have their inputs — the 16 m solve on the planet's shard — and crosses to the client
as one small word per 16 m cell with the tile it belongs to: THE SIGNED DISTANCE TO A FACE LINE and the face's bed. Every host
then draws the same face at every rung: the near rungs cut the step at its line, the far rungs draw each cell's share behind
it (rule M), so nothing pops and nothing slides. The 1 m volume carries the face, its plan shape (the solved contours and
gullies, smooth, no grid), and the talus; the thin layers and the joints (~1 m, under the cell, §9.3) are the textures' and
the relief's. ESTIMATE 4–6 weeks to the side comparisons in the window (§R.7); an SL6 ask (§R.8 Q1); every 16 m and 128 m tile
solved again once.

### R.1 The solve (the planet's shard; answers A1, A2, A5, B3, I2, I4, I5)

1. **Each point erodes as its own bed** (Sklar & Dietrich 2001, `K ∝ T⁻²`) in BOTH fine solves — the 128 m level and the 16 m
   level (B97: one law) — through the generator's own beds (`bed_of`, `bed_hardness`, `bed_pick`) on the point's node's
   province rocks; only the rock's tensile strength decides `K`, never the seed's hard/soft flag (A18). Versions: the 128 m
   level's `FINE_VERSION` and the 16 m level's `L2_VERSION` (I4); the macro solve untouched (its K stays per province — a
   registered interim).
2. **The face decision, per 16 m point, after the steady form** (faces buried at the threshold, the form B194 measured): a
   bed `b` over a bed `b − 1` is a FACE BED where the under bed is stream-power graded at the contact (its river slope
   `(U/(K_{b−1}·Q))^{1/n}` under the 35° hold — Perne's validity, A1) and `(K_{b−1}/K_b)^{1/(n−1)}` times that slope passes
   the hold; past the hold the under bed is in the threshold regime and the bed is a face where Culmann's critical angle at
   the hillslope's height (B191–B192, `CliffLaw`) stands steeper than the hold (A1). The test reads the solve's own rate and
   water: none on a waterless body, so no face there (A5) — by construction, no switch.
3. **The face line** is the bed's middle contour on the solved 16 m surface (§R.8 Q3: a stated choice, rule M's volume balance
   on a locally planar slope); the solve writes, for each 16 m cell, the SIGNED DISTANCE `δ` to that line (metres, in front
   negative) of the nearest face bed within one bed's horizontal reach, and the face bed's index — a distance transform on
   the tile and its buffer, the tile's corner rule (B85) joining neighbours, so the field is one across tile edges (A7's seam).
4. **The beds' offset (I5)**: the 16 m surface is the drawn 128 m ground plus the law's detail; the face line is read on THAT
   surface (the drawn one), so the line and the fixed-radius beds agree.

### R.2 What crosses (SL6; answers B3)

Per 16 m cell, with its finished tile: `δ` (one byte, signed, half metres; past its range the sign alone matters — an encoding,
not a physical cap) and the face bed's index (one byte, relative to the cell's own bed; nought for none), Rice-coded beside the
heights; most cells hold none (MEASURE: the shelf plateau's share). The tile's coarser copies (rungs 4–12) carry the carve's
MEANS (rule M) as their heights already do. A new `L2_VERSION`, the record's form, the protocol's minor. Without it the client
cannot draw the face: it holds no rate and no water (§9.2 I2).

### R.3 The column (both hosts; answers B1, B2, A3, I1, I3, A6, A13)

- **One function** `vd_recipe::cliff::surface(h, face, cell)` replaces `terrace(...)` at all five doors (B1: `plan.rs:221`,
  `:256`, `height.rs:66`, `:173`, `:233`) and the card's; `field_column` carves at the rung-0 cell's own site direction (B1).
- **The step at a rung** (A3, B3): for a column of a cell `c` metres wide at signed distance `δ` (bilinear between the 16 m
  cells' `δ` — continuous, its zero the face line, smooth across cell edges: A13), the share behind the line is
  `f = clamp(½ + δ/c, 0, 1)` and the surface is `base + f·(top − base)` — exact at rung 0 (`c` = 1 m: the step), each
  coarser rung the cell's mean (G-MEAN by construction), no pop and no slide; past rung 3 the tile's own mean levels.
- **No slope, no province in the kernel** (I1, I3): the face's existence and place come shipped; the kernel reads only `δ`,
  the face bed (its base and top from the beds) and the cell's width. `S_min` gone (A6). The cap-rock bench (`terrace`)
  retires everywhere (§R.8 Q4; `GENERATOR_VERSION`, the seed-only goldens and the self-check fold move: I4).
- **The bounds** (B2): a column with no face reads its own height (no pull at all — the terrace's bound goes); a face column
  moves at most its face bed's thickness — the per-column margin read from the tile's face flag per chunk footprint, never
  bodywide; the span, the sink and the hand-over step derived from it and MEASURED (the chunk count).

### R.4 The cell (both hosts; answers I7)

A cell whose radius lies inside its column's face bed reads its gap as the lesser of the vertical gap and the HORIZONTAL
distance to the face line (`|δ|` at the cell's place), so the extractor's crossing stands on the face itself — a vertical
wall along the line, no staircase along the chart axes.

### R.5 The talus (answers A7, I9, A11)

Column-local, from `δ` alone: in front of a face (`δ < 0`) the apron stands `max(0, H_t − |δ|·tan α)` over the face's base,
`α` the repose angle (35°, the hold), `H_t` the face's buried height — Fisher–Lehmann's geometry. ★ B201 Q2 (Glade's
calibration): the face retreats at its soft bed's erosion over its slope, `R = U / S_soft` (Perne's continuity), shedding blocks
of the joints' saturation spacing `w` (~1 m, Ji 2023) that break down at `ẇ` (Glade et al. 2017, ~1·10⁻⁵ m/yr — the named
Earth calibration); the apron's wedge at `α` holds the supply over a block's life, `R·h·w/ẇ = H_t²·cot α / 2`, so
`H_t = √(2·R·h·w / (ẇ·cot α))`, at most the face's height `h` (full burial, the geometry's own end). A shelf face (U 0.05 mm/yr,
S_soft 0.3, h 138 m): R 1.7·10⁻⁴ m/yr, H_t ≈ 57 m — about 40 % buried (ARITH).
The solve's faces are no longer "buried at the threshold" in the drawn surface (A11): the solve's form is the beds' ground,
the face and its talus are the column's, once.

### R.6 What is not in the volume

The thin mechanical layers (~0.8 m) and the joints (saturating ~1 m apart, Ji 2023) stand under the 1 m cell (§9.3): the
volume draws a face's plan and height, the textures (the rock-face scans) and the relief (≤ 0.5 m, B185) draw its banding and
blocks. Undercuts (C5) stay deferred (DEFERRED: "no overhang"). Contact: a walker at a face's foot stands by `floor_of`'s
highest footprint radius (I8) — lifted, not blocked — until the cell collider (B105's parallel track); the comparisons are
flown, not walked. The design assumes a sphere's beds (A21, registered).

### R.7 The order (the side comparisons at the end of R-5)

| Slice | What | Check | ESTIMATE |
|---|---|---|---|
| R-1 | The solve's per-bed K at both levels + the face decision + `δ` (bench first, `surface_bench`), tests (HR5; the registered defect cured) | the census, maps of `δ`, side views | 5–7 days |
| R-2 | The tile's record carries `δ` and the face bed (the coder, the coarser means), `L2_VERSION`, the shard's store | bytes round-trip, P-SIZE | 3–4 days |
| R-3 | The kernel: `cliff::surface` at the five doors, the cell's horizontal gap, the terrace retired; the drift test | G-SAME (CPU), G-MEAN, G-SEAM | 5–7 days |
| R-4 | The bounds: per-chunk margins, span, sink, hand-over; the chunk count | no hole, P-COST | 3–5 days |
| R-5 | The crossing to the client (SL6), the shard re-solves the stand's tiles; THE SIDE COMPARISONS in the window (today by a switch) | the owner's look | 3–4 days |
| R-6 | The talus by the owner's Q2, the card (when it reads fields), undercuts | pairs | later |

### R.8 Questions for the owner

- **Q1 — SL6**: the face word (δ and the face bed, ~2 bytes per 16 m cell before coding, most cells none) crosses with each
  16 m tile from the planet's shard to the client. RECOMMENDED yes (the client cannot compute it: no rate, no water).
- **Q2 — the talus' buried height** has no law: (a) none at first (bare walls), (b) Glade's breakdown rate as a named Earth
  calibration, (c) both extremes side by side. RECOMMENDED (a) for the first comparisons, then (b).
- **Q3 — the face line at the bed's middle contour** (volume balanced, rule M) or at its base contact. RECOMMENDED the middle.
- **Q4 — the cap-rock bench retires everywhere** (a seeded pull, not a law); `GENERATOR_VERSION` moves. RECOMMENDED yes.
- **Q5 — the world moves once**: every 128 m and 16 m tile solved again (both versions), built ground kept by its frozen patch —
  which now needs a CARVE word in the patch (A14: F1 freezes only the octave count). RECOMMENDED yes, the patch's word added.
- **Q6 — the macro solve's K stays per province** (a registered interim until the outcrop rule, C14). RECOMMENDED yes.

### R.9 The proper build's geometry on the bench (2026-11-07; `surface_bench WORLD node:N OUT --beds --faces`)

The bench draws §R's column exactly, on the beds' 16 m ground (faces buried, B202): the face decision per 16 m cell (Perne at the
under bed's slope, walked down to the contact), every 1 m column the step at its face bed's middle contour (`f = clamp(½ + δ/c)`,
δ on the 16 m ground's own slope, c = 1 m), each face's talus by Glade's calibration (§R.5) falling at the repose angle in every
direction from its line (a max-plus 16-neighbour chamfer: where two aprons meet the higher stands). Today's 16 m ground beside it,
the star behind the eye's shoulder.

- MEASURED, the layered land's lowering (150 723 land nodes, FlatShelf and DeepSediment): 94.6 % under 0.1 mm/yr, 3.0 % 0.1–0.3,
  1.3 % 0.3–0.7, 0.6 % 0.7–1.5, 0.5 % over 1.5. By Glade's calibration a face therefore stands MOSTLY BARE almost everywhere:
  at 0.03 / 0.06 / 0.10 mm/yr the talus 35 / 44 / 57 m and the bare wall 103 / 94 / 81 m (nodes 3297085, 168007, 31815); at the
  shelf plateau's edge (node 5103739, 2.26 mm/yr) the talus buries the face whole — today's threshold slope. 12–20 % of the
  16 m cells lie in a face bed.
- SEEN (the pairs): stepped tablelands. Every wall is the beds' one thickness (138 m), a smooth vertical curtain; a flat LEDGE at
  each face bed's base (rule M lowers the bed's front half to its base: `(T/2)/S` wide, less the talus); faces END SIDEWAYS in
  16 m SAWTOOTH walls (the decision is a 16 m cell's yes or no; where it stops, the step stands across the slope); thin TOWERS
  where a ridge narrower than the bed's footprint is a face on both sides; faces in crystalline-basement and folded-belt nodes
  (the beds' flat stack is read in every province).
- DEFECTS FOUND IN §R by the bench: (1) §R.5's talus from ONE δ per cell fails where two faces' reaches meet (the column chose
  one face of its four corners: walls where the choice changed) — a column must take every face within reach (the higher
  apron), so the word holds the faces over the column's bed, not one; (2) the face's sideways end has no law (the cell's
  yes/no draws it); (3) the beds' one thickness draws every wall at one height; (4) Perne's law is a flat-lying stack's — it is
  read in provinces whose rock is not one.
- Bench-only fixes on the way (no game code): the talus reached only the face bed's own columns (its toe a false wall); the
  renderer's ray overshot a 1 m wall (a bisection now); the window read the centre node's province for all four nodes.
- A LAWFUL CURE FOR (2) AND PART OF (3), not benched: the hard bed's own steady slope is Perne's
  `S_hard = (K_soft/K_hard)^{1/(n−1)}·S_soft`; drawn at THAT slope, a face is a wall only where `S_hard` passes the rock mass's
  own critical angle (Culmann at the face's height, `CliffLaw`) and tapers into a steep slope where the ratio falls — one
  continuous form, no yes/no edge, each bed's steepness its own.

### R.10 B205's bench: the hard bed at its own slope (2026-11-07)

- AT 1 m (the band redrawn about its middle contour, `z = clamp(m + q·(z₁₆ − m))`, `q = max(1, S_face/S₁₆)` bilinear): Perne's
  slope stands the faces at 46–60° (mean), not vertical — the law's ratio `(K_under/K)^{1/(n−1)}` is 2.3–3.2 for sandstone or
  limestone over shale, on soft slopes of 0.3–0.7. The redraw ADDS volume on narrow ridges (teeth along crests) and its talus
  draws lens-shaped cones: refused.
- IN THE 16 m SOLVE (`BedLaw::hard_hold`, bench only: a point in a bed harder than the one under it, in a flat-lying stack, holds
  at `ratio·tan` — at most Culmann's tangent at its bed's thickness when a rock mass law is given — in place of the soil's 35°):
  the drainage carves the bands itself — rock escarpments with buttresses and gullies, no sawtooth, no towers, no ledges, no
  word to cross, no kernel change. MEASURED cells past 35° / 45° / 55°: today 27.6–52.0 / 2.5–5.0 / 0.0–0.1 %; held at Perne
  30.0–53.5 / 4.8–18.9 / 0.4–8.8 %; held at Perne ∧ Culmann (Chuckanut, MARKED) 27.7–51.9 / 4.4–8.1 / 0.1–0.3 % (stands
  3297085, 168007, 5103739).
- What the law gives no wall to: by Culmann on Earth's sedimentary envelopes a free face stands vertical only under 17–35 m
  (Santa Cruz, Chuckanut); taller bands lean to 45–60°. Vertical walls of 100 m need a rock mass several times stronger —
  uncalibrated (no law turns intact strength into a rock mass's, `cliff_law_sources.md`).

### R.11 B206 built (2026-11-07)

`refine::BedLaw` carries the rock mass (`CliffLaw::of_rock_mass`, the body's gravity) and states each point's hold
(`BedLaw::hold`); `refine::steady`'s beds read it (the bare-face arm, the all-points cliff bound and `bed_at` gone with the 1 m
design); `l2::solve_l2_with` is the game's solve, `l2::solve_l2_beds` the bench's door; L2_VERSION 9. MEASURED on the bench's
stand 168007: the game's solve gives cells past 35° / 45° / 55° 27.7 / 4.9 / 0.3 % — the benched pick's — four tiles in 20 s
(22 s before). Tests: `a_hard_bed_holds_at_pernes_slope_under_the_rock_mass`, `the_rock_mass_is_chuckanuts_on_the_bodys_gravity`.

## 0. For the owner

**What it builds.** The side comparison (`surface_bench --beds --carve`) put a 1 m carve prototype nearest to a layered
cliff: each hard bed one face, its thin layers set back block by block along their joints, talus at the foot. This design
makes that the game's ground, on the server and every client, by law:

1. **The 16 m solve erodes each point as its own bed** (Sklar & Dietrich 2001, `K ∝ T⁻²`), so hard beds stand steeper and
   soft beds gentler — the benched `BedLaw` with its faces buried at the threshold (the solve stays a height field).
2. **The column's surface is carved where Perne's test finds a hard bed undercut**: one face per hard bed at its contact,
   its thin mechanical layers set back block by block on joint sets that cut the body in 3-D (chart-free), each set-back
   at most the toppling limit — in the recipe's integer kernel, the step that today pulls the surface toward bed tops
   (the cap-rock bench), which it replaces.
3. **The talus** lies at the foot at its angle of repose (Fisher–Lehmann); how much a face is buried has no law (§8 Q1).
4. **Undercuts** (an overhang where a soft layer has retreated under a hard one) come after, as the cell kernel's own
   hollows (§6, slice C5).

**What it changes.** The world's fine tiles move once (a fine version: the per-bed erodibility); the drawn surface moves
where the carve applies (the cap-rock bench retires); built ground keeps its frozen patch (F1). No new data crosses
(everything is the seed's, the charter's or the shipped tiles'). ESTIMATE 9–14 working days to the first window look
(§7), then talus and undercuts.

**What it cannot give yet.** Bed thicknesses vary on Earth from centimetres to tens of metres; ours are one spacing
(138 m on the home planet) — the thin layers inside a bed need a published thickness law (§8 Q2). The joints' spacing is
Bai & Pollard's Earth ratio (named). A face's 1–10 m texture comes from the textured ground and the relief (B185).

## 1. The rulings it stands on

- **SL10**: one generator, both hosts, the same bytes (the drift gate); collision on the same shape. The carve is a
  function of the seed, the address, the charter and the shipped tiles — never of time or state.
- **F7**: the recipe is integer-only; one source for the server's CPU, the client's CPU and the card.
- **B81 Q1** "no noise under the finest level": the carve is a LAW of the beds' geometry, not noise; its seeded parts are
  T9 identity draws (which joint set, which block's set-back share), each around a computed bound.
- **B23 / B38**: no cap, no tuning knob; every Earth number is a named calibration (§3).
- **B176 Q13**: chart-free — the joints are planes in the body's 3-D frame, never a face chart's axes (no seam at an edge
  or a corner).
- **B81 Q8 / F1–F2**: unbuilt ground may move with a new fine law; built ground keeps its frozen patch.
- **B97**: no needles — the benches' per-path faces made needles (B194), the contour form (B195) one smooth step; the
  carve stands one face per hard bed at its contact, a layer only on the one under it.
- **B191–B198**: the cliff law of layered rock; Culmann stays a bench for jointed massive rock.

## 2. The 16 m solve: each point as its own bed (slice C3)

`vd_terrain::fine::refine::BedLaw` (benched, B194) in the game's steady form with its faces buried at the threshold: each
point's erodibility `(T_shale / T_bed)²` by the bed at its last height (the generator's own `bed_of`, `bed_hardness`,
`bed_pick` on the province's four rocks); its slope the joint law's for that erodibility, at most `tan 35°`. MEASURED on
the shelf plateau's edge (B194): links over 35° 19.7 → 17.2 %, the relief within 1 %. The province of a point is its own
8 km node's (the bench read one province a domain — a defect to cure in the build). A fine version (`FINE_VERSION`) moves
the world's 16 m tiles once.

## 3. The laws of the carve (slices C1, C2)

At a column with surface radius `h` (after the fine height and the octaves), direction `d`, local slope `S` (the fine
field's gradient magnitude, §5), in the bed `b` at `h` with base `B` and top `T`:

1. **Undercut (Perne et al. 2017).** The bed under (`b − 1`) retreats at its own slope; `b` keeps pace by wearing only if
   `(K_{b−1} / K_b)^{1/(n − 1)} · min(S, tan 35°) ≤ tan 35°`. Otherwise `b` is a FACE BED. `n` the joint law's 2.2
   (Adams et al. 2020), `K` the beds' erodibilities (§2).
2. **The face line.** A face bed stands at its contact as one vertical step across its whole thickness; the column's place
   against the line is read by its smooth height: in front where `h` is under the bed's middle `(B + T)/2`, behind
   otherwise (B195: the volume kept between the bench under and the bench over — a stated choice; §8 Q3).
3. **The mechanical layers.** Inside a face bed, thin layers by a published bed-thickness distribution (OPEN, §8 Q2; the
   prototype's 2–20 m log-uniform is a knob and does not ship), each layer a T9 draw by the bed's and the layer's index.
4. **The joints.** Two sub-vertical joint sets perpendicular to the (horizontal) bedding, each a family of parallel planes
   in the body's 3-D frame: a set's normal is horizontal at the column (tangent to the sphere), its azimuth a T9 draw per
   bed and set, the second set at a drawn angle to the first; the spacing `w` of a layer's joints is its thickness times
   Bai & Pollard's ratio (0.8–1.2 on Earth's beds, an Earth calibration; one, named). A block is the cell of the two
   families' planes holding the column: `(⌊d·n₁·R/w + φ₁⌋, ⌊d·n₂·R/w + φ₂⌋)`.
5. **The set-back.** Each layer's face, block by block, stands back from the line by a T9 share of the toppling limit
   `min(w/2, L_c)`, `L_c = √(σ_t·t/(3ρg))` (the cantilever of a layer of thickness `t`, its rock's tensile strength
   `σ_t`, the body's gravity `g`; Tokashiki & Aydan 2010, Attree et al. 2018) — read as a height on the smooth slope
   (`set-back · max(S, S_min)`). A layer stands only on the layer under it (the height field holds no overhang): the
   column's surface is the top of the last layer standing from the bed's base.
6. **The bench over the face** is the face bed's top, flat as its bed is (horizontal beds); its own soil and gullies come
   from the point laws (B190), not from this carve.

## 4. The talus (slice C4)

At a face's foot the fallen layers' volume lies at its angle of repose (35°, the threshold) by Fisher–Lehmann's geometry;
how much of a face it buries depends on the rate the blocks break down, which has NO LAW (Earth measures only: Glade et al.
2017, ~1·10⁻⁵ m/yr; Shmilovitz 2024). A column-local kernel cannot see a face's foot from its neighbours' carve without
reading them: the talus is a second column pass over the carved surfaces of the chunk's sample box (the box already holds
its neighbours). §8 Q1.

## 5. Where it runs and what it reads

- **The kernel**: `vd_recipe::plan::column_height_at` (and `column_height_of_axes`), after the fine height and the
  octaves, in place of `terrace(...)` where the column stands in a face bed; integer throughout (§3's roots and powers as
  the recipe's own root and reciprocal words; the `(K ratio)^{1/(n−1)}` per pair of rocks a TABLE in the charter, computed
  once per body by the generator).
- **The slope `S`**: the fine field's gradient at the column — `FieldRead` carries `slope_share` today (the octaves' roughness
  weight); the field read must state the gradient magnitude as a word both hosts read from the same 16 m samples (B85's
  finished tiles). Verified in review (§9).
- **The province**: the column's own 8 km row's (the cell pass already reads it, `CellAt::province`); the column pass must
  read it too.
- **The charter**: the beds (datum, spacing, hardness seed — `Terrace`), the province rock rows (already in the cell
  charter), the K-ratio table and the joint-set seeds (new words in the plan charter, static per body; no lane, no SL6).
- **The card**: the same source compiled for the GPU (F7); the drift gate compares the cards' bytes with the CPU's.

## 6. Undercuts (slice C5)

Where a soft layer under a face layer has retreated past the face (its own set-back larger), the cells between are air: the
cell kernel's band hollows (`cavern_hollow_steps`, `tube_hollow_steps`) gain the undercut's hollow, bounded by the toppling
limit, so the face overhangs by at most `min(w/2, L_c)`. Collision reads the same cells.

## 7. The order and the estimates

| Slice | What | Its look | ESTIMATE |
|---|---|---|---|
| C1 | The carve's laws in f64 on the bench (3-D joints, the layers from the published law once read) | side views beside today's | 2–3 days |
| C2 | The integer kernel in `vd-recipe` (CPU), the charter's words, the field read's slope; unit tests and the drift test | the bench's bytes equal C1's within a cell | 3–4 days |
| C3 | The 16 m solve's per-bed erodibility (the province per point), `FINE_VERSION` | the census, side views | 2–3 days |
| C4 | The talus pass (per Q1) | side views | 2 days |
| — | THE WINDOW LOOK at the shelf plateau's edge and a walker | the owner's | — |
| C5 | Undercuts (the cell kernel's hollow) | pairs | 3–4 days |
| C6 | The card (rust-gpu) and its drift gate | bytes | with the card's own step |

## 8. Questions for the owner

- **Q1 — the talus.** (a) Glade's Earth calibration of the blocks' breakdown, named; (b) the two extremes side by side
  first; (c) no talus until a law. RECOMMENDED (a) after the first window look without talus.
- **Q2 — the thin layers' thickness.** RECOMMENDED: research a published bed-thickness distribution (sedimentary
  sequences' thickness statistics) before C1; until then the carve runs with one layer a bed (the 16 m contour form, now
  with joint set-backs) — no knob ships.
- **Q3 — the face line at the bed's middle contour** (the volume kept) or at its base contour (the face standing where the
  soft bed under it meets it). RECOMMENDED the middle (B195's measured volume balance).
- **Q4 — the cap-rock bench retires** where the carve applies (it is a seeded pull toward bed tops, not a law).
  RECOMMENDED yes, everywhere.
- **Q5 — the world change**: the fine version with C3 and the drawn surface with C2 move together, the frozen patches kept.

## 9. The reviews' findings and their answers

### 9.1 Review A — the rules (2026-11-06; answers in revision 2)

BLOCKING:
1. §3.1 Perne's test reads the column's own (hard, already steepened) slope — the contrast counted twice; Eq. 5 needs the SOFT
   bed's slope at the contact, and holds only where the soft bed is stream-power-graded (below the 35° hold); past it the
   regime is Culmann's (B191, B197) — compare against the rock's own limit; a §8 question.
2. §2 cuts B197's scope: the per-bed K must be in BOTH solves (16 m and 128 m — B97: the 16 m law IS the 128 m law; B179 Q4:
   the 16 m level keeps only the law's change finer than 128 m), Culmann kept for jointed massive rock — or the owner asked.
3. No behaviour per rung: the column kernel runs at every rung (the terrace fades by rung, `terrain/src/body.rs:1209`); joints
   point-sampled at coarse rungs alias, a 69 m wall pops at one rung (W16, B16, B27, B84 G-MEAN) — the form at each rung by
   rule M, the step inside a crossfade, gated by G-MEAN and the seam law.
4. §3.4 joints on a sphere: a fixed 3-D normal is horizontal on one great circle only; a normal horizontal at the column needs
   an azimuth reference with a singularity (hairy ball) — a chart artefact (B176 Q13, B81). Anchor each family to a region
   bounded by a rock discontinuity (province/plate), state the tilt bound (distance/R), the azimuth from the plate's stress.
5. Bodies without water: Perne is fluvial continuity; on a waterless body (B179 Q1's start ground) the carve would cut
   sedimentary ledges wherever start slopes pass 3–27° (the very provinces B180 registers as a defect) — scale by the
   transient's progress (no switch at zero), judge on three bodies (B178 Q14, B23 item 3).
6. §3.5 `max(S, S_min)` an unnamed floor (a clamp, B23/B38) — remove or name its law.
7. §4 the talus reaches ~h·cot α (99 m) past a 62-column chunk: neighbours disagree (G-SEAM blocking, SL10) — make it
   column-local (Fisher–Lehmann on the column's distance in front of the face line, `((B+T)/2 − h)/S`).
IMPORTANT:
8. §3.5 the toppling limit bounds an UNDERCUT (a layer's overhang over the recess beneath), not a block's set-back: a jointed
   block's face is a joint plane — it stands or has fallen; "a layer stands only on the layer under it" is the height field's
   limit (it inverts the ledge-and-recess form) — faces on the joint plane behind the line, the undercut for the soft recesses,
   "no overhang" registered in DEFERRED until C5.
9. T9: the set-back share is physical — lawful only as an unrecoverable history (a block's phase in its fall cycle, a uniform
   renewal phase), named; joint azimuths per bed unlawful (joint sets are regional through the stack); "a drawn angle" a knob —
   orthogonal cross-joints by a published rule, or a named scatter.
10. Q2's interim misapplies Bai & Pollard (formation units are not mechanical layers): 69 m blocks, 35 m set-backs ≈ B195's
    form the owner refused (B196) — answer Q2 before C1, or say so plainly.
11. C3's "faces buried at the threshold" picks Q1's debris-kept extreme silently; the carve then exposes them and C4 adds talus
    again (debris counted twice) — tie C3's form to Q1.
12. `L_c`'s σ_t unstated: with intact T, `L_c > w/2` on every Earth-gravity bed (the term dead); the rock-mass σ_t an Earth
    calibration with no bridging law; the shear branch `L_c = c/γ` omitted — a §8 question.
13. Grid marks: the province per 8 km node switches K and rocks along straight node edges (B58, B80); a gradient from bilinear
    16 m samples kinks at cell edges (B195's zigzag) — a lawful province border and a smooth interpolant on both hosts.
14. Built ground: F1 freezes only the octave count; the carve and the terrace's retirement are recipe changes it cannot freeze,
    F2's half metre cannot hide a 35 m step — a §8 question on a recipe/carve version word in the patch.
15. Missing gates: G-SEAM, G-MEAN, the side census (B93), P-COST at every rung (B89, F6), the pin gate for the fine version,
    B141's solve-words digest with the bed words, the address bound (vertical steps need a stated bound).
MINOR: 16 the K-ratio table is global, not a charter word — the comparison exact in integers (`(T_b/T_{b−1})^5·S^3 ≤
tan³35°`); 17 §5's "verified in review" premature; 18 read T only, never the seed's hard/soft flag; 19 bed dip unasked (B196);
20 where the client lacks the 16 m tile the drawn carve differs from collision — carve only on held finished tiles; 21 the
design assumes a sphere (register it).
JUDGEMENTS: the face line at the middle contour — a stated choice, defensible only as rule M on a locally planar slope with the
set-backs and talus balancing their volume (reframe Q3); "a layer stands only on the one under it" — not lawful, an interim;
other gravity — works; no water — fails (5).

### 9.2 Review B — the code (2026-11-06; answers in revision 2)

BLOCKING:
- B1 `column_height_at` is not the only door: `terrace` is called in five places plus the card — `plan.rs:221` (the
  fine-ground fast path `column_height_of_axes` → `column_patch`, the detail map), `plan.rs:256` (`column_height_at`: the
  chunk column pass, the digest's span), `terrain/height.rs:66` (`height`: the no-field path, the digest's `surface_column`),
  `height.rs:173` (`field_column` → `height_field_m`: the shard's stand ground `bins/src/ground.rs` → `sim/stub/stand.rs`
  `floor_of`, the client's eye ground and descent `drawn_surface_m`, the morph fallback `coarser_field_m`, the ruler,
  `fine_source.rs`), `height.rs:233` (`terrace_m`, the skyline), and the card (`recipe-gpu` lib.rs:137, no field). One
  recipe function in all; `field_column` must carve at the rung-0 cell's own site direction or the drawn and the standing
  ground disagree by a whole set-back.
- B2 every ladder and span bound assumes the terrace's bounded pull and Lipschitz constant `1 + (7/9)q` (`body.rs:1225-1270`,
  `:1606-1680`; `digest.rs:205-215`; the client's `sink_m`, `handover_step_m`): a step has no Lipschitz bound and pulls
  ~S/2 + its set-back (69 m+) — unchanged bounds miss span chunks (holes), sink short, break T7's step-under-a-cell; widened
  bodywide they add ~138 m of span to every column of every body — derive the carve's value and difference bounds, a margin
  only where a face is decided, the chunk count measured.
- B3 the face moves at every rung (W16, B16, T7): the face line is each rung's own `h`'s contour (rungs 0–3 the 16 m curve,
  4–6 its box means, 7–12 the 128 m means), the morph is radial only, and far tiles hold only coarse levels so Perne switches
  faces on and off between rungs — DECIDE THE FACE ONCE from one rung-free field (the 16 m solve, where the bed under's slope,
  the rate and Q exist), SHIP IT as a per-cell word with the tile's mean levels (an SL6 ask, `L2_VERSION`), the rungs that
  draw it stated with a solved fade.
IMPORTANT:
- I1 `S` does not exist on the fine ground (`slope_share` is the 8 km field's, ZERO on held fine tiles); a lawful source is
  Catmull–Rom derivative weights over the 16 samples already read (integer, both hosts), with the bend's metric per face;
  the card holds no field at all (`VD_TERRAIN_GPU` off) — C6 waits on the card reading fields.
- I2 Perne misapplied (the column's own bed's slope; the hardness counted twice after C3; the column has no rate or Q) — B3's cure.
- I3 the province in the column pass: nearest node (`sample_province`), only when `full`; a nearest-node province flips K along
  8 km node lines (B58/B76).
- I4 the levers: `FINE_VERSION` is the 128 m level's and re-solves every 128 m tile; C3 needs `L2_VERSION`; C2 and Q4 change the
  column rule: `GENERATOR_VERSION`, the seed-only goldens and the self-check fold move.
- I5 the 16 m form offsets the beds: the shipped ground is the drawn 128 m ground plus (law − law's own 128 m means), so the
  solve's faces land shifted by (cz − low) from the fixed-radius beds `bed_of` reads.
- I6 joints from a fixed normal are vertical cones (spacing w/sinθ, rings near ±n); "horizontal at the column" + "parallel"
  impossible on a sphere; `mul_shr` truncates toward zero (a double-width block at d·n = 0); a per-layer reciprocal needs
  `recip_pow2`'s loop (the root.rs shape that faulted on rust-gpu) — seeded spherical-Voronoi joint domains, floors by `>>` on an
  offset positive argument, a fixed table of thickness classes with stored reciprocals.
- I7 the extractor staircases a vertical face: the gap byte is the vertical distance (±1 cell); surface-nets crossings land on
  column midlines — a 2^L m staircase along the chart axes; the cell kernel needs the HORIZONTAL distance to the face.
- I8 the contact: `floor_of` takes the highest of 15 footprint radii — a body at a face's foot lifted ~138 m in a tick; true
  contact needs the cell collider (B105's parallel track).
- I9 the talus: the chunk halo is one column; an apron tens of metres wide depends on which chunk asks; single-column reads
  cannot run a second pass.
- I10 HR5: `BedLaw`, the `beds` arm of `steady`, `hillslope_bounds`, `solve_l2_cliff(Some)` are exercised only by the bench
  example — the working tree fails coverage-fast; joints need `d`, so the B124 fast path is lost.
MINOR: `S_min` a knob; C5's undercut hollows only inside the cave band and at the rungs caves carve; C3's cost and convergence
unmeasured (two hashes a point a pass, a discontinuous K under half steps may end at the pass limit); the K table a constant;
§5's "verified" unsupported.

### 9.3 The thin layers' sources (Q2; `docs/investigation/2026-11-06/bed_thickness_sources.md`)

NO UNIVERSAL LAW (Straub et al. 2012): reworked and platform deposits have EXPONENTIAL beds (random bed tops; Drummond &
Wilkinson 1996; Wilkinson 1999, mean 0.48 m); erosion-free turbidites a two-lognormal mixture (Talling 2001; Sylvester 2007);
power laws the exception (cutoffs measured). MECHANICAL LAYERS: each depositional boundary mechanical with probability p keeps
them exponential with mean h̄/p — p = 0.63 (Underwood 2003, an Earth calibration) gives the flat shelf ~0.77 m. JOINTS: Bai &
Pollard's ~1 holds only under ~0.5 m; thicker layers SATURATE (Ji 2023): `s = a·t/(b + t)`, the ceiling `a = 2πC²/(νρgE)`
reading the tensile strength and the body's g — a 69 m bed jointed ~1 m apart, not 55–83 m. No law for the mean thickness
from the body's facts, p, a fan's place, b and the elastic constants per rock (handbook calibrations), the strain a bed saw.
FLAG: ~73 % of the shelf's mechanical layers are under the carve's 1 m cell — the layering and jointing that make a face read
as layered stand at or under the volume's cell; the volume carries the faces, the ledges and the larger scars, the banding the
textures and the relief.
