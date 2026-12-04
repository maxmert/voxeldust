# Proper rivers — the design (revision 2, 2026-12-01; ruling B337)

The owner (B337): *"We will need to implement proper rivers - with the currents and streams, proper shaders, depth, shores, etc.
not sure if we can reuse the unity textures and shaders for rivers"* → "Commit V4, then design rivers". Documents only; nothing is
built before the owner's rulings on §10. Revision 2 answers two adversarial reviews (laws and rules; engineering) — §9 maps every
finding to its answer. The sources: `rivers_sources.md`.

**Binding:** W3 (the current is required: *a flow field a hull feels as a force … its source is the river's stored direction and
the width law's speed*), W2 (a dam never moves the seed's river; a dug hollow fills as live state), B105 Q3 (rivers at every level
by one law), W16/W18 (one shape at every distance; no rung seen), B106/B107 (the water's look in our own drawing; no chart; **item
4: no third-party texture ships**), B176 Q13 (chart-free materials), B227 (every rung the same view, only coarser), B233 (no
straight seam), B81 (one tile machinery; Q8 built ground never moves), B85 (the shard ships the finished tile), B104 (the 16 m
ground the finest shape), SL6, SL10 (one generator, two hosts; collision on the same shape), F7 (the integer recipe), B23/B38/B41
(published laws, named calibrations, no knobs), B51 (the erosion reads the rain), B74 (runs on the owner's word), HR5.

## 1. Today (read in the code)

- **The shard builds every river and throws it away.** Each fine tile's solve (16 m `fine::l2::solve_l2_traced`, 128 m
  `fine::l1`) builds a drainage tree on its Matérn points (~255 000 in a tile's own square), each point's water (RAIN × its area,
  `l1.rs` 771–782, `refine.rs` 289–306; the 8 km rim's inflow is the rows' Turc–Pike RUNOFF), and the carve's channels (the width
  law, the parabolic depth). A link at least a cell wide is carved into the raster; a narrower one is a SHARE of its cell. Then
  the tree, the water and the lines are discarded: only heights, the water's level and the wet share cross.
- **The client** draws a river at least a cell wide on the top (V1) at its bank, which steps per 16 m sample (the highest of four),
  under the sea's wind waves, with no current; a narrower river is V4's tint; no flow direction or discharge exists on the client at
  16 m or 128 m. The detail map, the chunk extractor and the shard's ground and contact read one integer fine field (`read.rs`).
- **The archive:** River Auto Material 3's textures (Coast pack: flow and cascade normals, foam masks, noise, caustics, waterfall
  maps) and its trial shaders (Unity code; flow along the river mesh's UVs; cascades, colours and foam by artist knobs; the Asset
  Store EULA, a few wind files under the Unity Companion License).
- **Three discharges for one river today** (the laws review): the fine levels' rain × area, the 8 km rows' runoff, and the client's
  boulders' (B330) runoff. In the home planet's tropics (527 mm rain against 901 demand, B307) the runoff is ~72 mm — the fine
  levels' discharge ~7× too large, their channels ~2.6× too wide.

## 2. The laws (the research and both reviews)

**THE DISCHARGE A CHANNEL CARRIES IS THE RUNOFF.** The hydraulics (width, depth, current, competence, V4's tint) read the runoff
— the rows' Turc–Pike law over the area that drains to each point, the 8 km world's own discharge refined — on both hosts; the
erosion keeps B51's rain (its own calibration). One value per point (Q1).

**THE CHANNEL'S SECTION AND CURRENT BY THE BED'S STATE** (Q2). The hydraulic geometry alone gives a slope-blind current
(`U = Q/(w·d) = 0.64·Q^0.1`); a resistance law closes it, chosen by the bed's own state, never one law everywhere:
- **Gravel and boulder beds:** Ferguson 2007's variable-power equation (`U/u* = a₁a₂(d/D84)/√(a₁² + a₂²(d/D84)^{5/3})`,
  a₁ 6.5, a₂ 2.5; Rickenmann & Recking 2011's 2 890 reaches), its D84 the bed's IMMOBILE supply clasts (B330's rock law), never the
  competence of the same flow (that circle makes `d/D84` a function of the slope alone).
- **Sand beds (live bed, the dune-ripple reaches):** a form-resistance law for dunes — Wright & Parker 2004 or Engelund–Hansen —
  read at source in R0.
- **The colluvial range** (B330: 96–98 % of the gully's channel cells past 22°, Prancevic 2014): a debris channel, drawn as rock
  and trickling water, not normal flow.
- **The width:** the Leopold & Maddock law's gravity factor (`w ∝ g`, `d ∝ 1/g`) is the project's own derivation, not published;
  Parker et al. 2007 (gravel) and Wilkerson & Parker 2011 (sand) state dimensionless relations (`B̂ ∝ Q̂^0.4`, roughly `w ∝ g^−0.2`
  at a fixed grain) — the lawful width on every body (Q2).
- **The surface's speed:** the log law's `α = (U/u*)/(U/u* + 1/κ)` where `d/D84 ≳ 4`; shallower (step-pool, cascade) no
  surface ratio is drawn — the flow is the jets' own (§2 whitewater).
- **Across the section:** each vertical's resistance law at its local depth, the depth solved so `∫U·h dy = Q` holds (the
  independent-verticals method); the current between links blended by the same lateral weights (no medial line).
- **One competence law on both hosts** (today Soulsby in `l1.rs`, Lamb in `rocks.rs`): chosen in R0.

**THE WATER'S SURFACE BY GRADUALLY VARIED FLOW** (Q2). A link's own slope is not usable: quarter-metre banks over ~16 m give 1.56 %
steps (on Montgomery & Buffington's 0.015 boundary); deltas, lakes and filled flats are flat (`d → ∞`); the drawn bank can rise
downstream. The surface is computed along each chain from its downstream control upward (the standard step: a lake's or the sea's
level, critical depth at a brink, Rouse's `0.715·y_c` over a fall), with the reach slope over a stated length; where the drawn bed
rises, the water ponds to its next spill (the pool rule). The level is taken against THE DRAWN GROUND the hosts read (the section's
low edge, kept monotone downstream), never the law's `h[p]` — the reviews found the drawn 16 m height is `cz + (lz − low)` and the
quarter-metre bank 0.125 m off it (a sheet of water ~12 m wide on a 1 % side slope).

**THE STAGE** (Q2): the solve's discharge is the mean annual flow; Leopold & Maddock's downstream fits are at the mean annual
discharge; the code calls the carve's depth "bankfull" (`l1.rs` 1854; B123's delta tops). One place states it: the drawn water at
the mean flow's stage, the channel's top at the bankfull stage over it (the effective discharge, Andrews 1980), the deltas' tops
read consistently — one law at both fine levels.

**WHERE WATER STANDS ALL YEAR** (Q5): drawing water in every link floods every semi-arid gully. A channel carries perennial water
where it meets the saturated zone (B221's steady-state law with the river as its water table's edge); elsewhere a dry bed. The
channel head by the solve's own law (`l1.rs` `CHANNEL_HEAD_AREA_M2`; the 16 m level's creep–river crossing, `refine.rs` 1235), not a
width cut.

**THE KIND OF WATER, BLENDED CONTINUOUSLY** (Q7): Montgomery & Buffington's classes are a classification (B38) — readings, never
switches (a switch draws lines along a river, B233). The drawn state blends on the flow's own numbers: the Froude number, the
relative submergence `d/D84`, the transport stage `τ*/τc`. The step-pool's steps (geometry, R4): height the immobile clasts,
wavelength from a published dataset's measured mean with its body named (no midpoint of a range), phase anchored on a point's hash.

**WHITEWATER BY PER-FEATURE LAWS** (no coverage knob): a jump where the flow passes critical depth (a step down: critical at the
brink; a boulder: the choke `Δz ≥ E − 1.5·y_c`), its roller `L_r/y₁ ≈ 8(Fr₁ − 1.5)` (Hager 1992) and air content (Chanson); a
plunging fall's plume (Ervine & Falvey 1987; aeration past ~0.9 m/s); an emergent grain where `h < D`. Ulseth 2019's dissipation
threshold is a gas-exchange reading, not visible white. Foam floats at the surface speed; its decay in FRESH water is faster than
the ocean's (salt inhibits coalescence: Scott 1975, Monahan & Zietlow 1969 — read at source in R0); no foam convergence until a
secondary-flow law exists.

**THE RIVERS' OWN WATER** (Q7): Case 1 excludes terrestrial water by definition; rivers are Case 2. The suspended load at steady
state from the solve's own fields (`C = ρ_r·E·A/Q`, the erosion rate over the area) with published mass-specific optics (Babin et
al. 2003) — R0's bench; the sea's Case 1 an interim until then.

**THE SURFACE'S DETAIL:** the wind's ripples on the river's fetch by the laws B120/B237 already read for lakes (the fetch-limited
growth), the wind relative to the current; the turbulence's own roughness has no published law in real rivers (flumes only;
Horoshenkov 2013) — none drawn until one is read.

**THE WET BAND:** capillary rise by the bank's grain, scaled `∝ 1/g` (Lane & Washburn in Lohman 1972 on Earth).

**WATERFALLS:** the nappe `z = −g·x²/(2u_b²)` from the brink where the bed falls faster; self-formed falls on bedrock past S ≈ 3 %
with supercritical flow (Groh & Scheingross 2021) — R5.

## 3. The river's facts reach the client — THE RIVER LIST (Q3, an SL6 ask)

**Built in the FINISH, never the raw solve.** The drawn ground near a tile's edge comes from the neighbour's solve (the cut band
~900 m at 16 m: `level.rs` 88–92, `finish.rs`, `stitch.rs`); two solves trace two trees. The finished tile's list takes each raw
solve's links on its own side of the cut (`CutLine`, as the ground's planes are picked) and joins each crossing by a connector
routed on the finished raster; the raw record carries its solve's links for that. G-RIVER-SEAM measures every crossing's sideways
offset and level step, face edges and the three-tile corners included. It depends on the borders' agreement (B239's basin
decomposition, unbuilt: neighbouring borders disagree 2.25–3.71 m RMS today).

**The list:** each chain's head (its cell in the face's chart and the candidate index k — `points::Level::candidate` is a pure hash,
so the client rebuilds the exact direction), then each step (the receiver's cell offset in the chart, its k), the class (runoff),
the drawn level (cm), the slope class or the section's U and d by §2 (the client cannot compute a slope from quarter metres), the
perennial word; the final step into an outlet, a lake, the sea or across the cut coded too.

**MEASURED, revision 1's bench (`examples/river_list.rs`; NOT yet honest):** 5–8 KB a tile down to 0.22 m, 1.3–1.8 % of a tile's
444 KB — on a savanna and a plain only, without k, the crossings, the drawn level or the face chart, on the law's heights. R0
measures again honestly: the finished raster, the solve's own channel head, the perennial share, the mountain stands.

**Where it rides:** a NEW record form with the list as a trailer carried only when the range starts at level 0 — the cutters
(`water_range_record`, `water_range_cut`) read three planes per level in order, so a list after level 0 would be read as level 1;
`range_label` must know the form or the gateway never completes the record (a stuck loading screen); `HeldLevels`, the shard's
ground book, the disk cache and the raw form learn it; PROTO_MINOR and its floor move. A 128 m list cannot reach the far view (the
advance keeps levels ≥ 2 only, `fine_source.rs` 95): far rivers stay V4's tint.

## 4. The river's shape — the channel in the ground (Q4)

A narrower river's channel is not in the ground today; its water at its level would lie on the drawn ground. Options:
- **(a) THE CHANNEL KERNEL (recommended):** an INTEGER kernel (F7) inside the fine read (`FineBook::z`, `z_block`) — every reader
  (the chunks, their morph targets, the detail map, `drawn_between_m`, the shard's ground and contact) reads one surface, G-RIVER-SAME
  byte for byte on the CPU and the GPU path. The section by §2 along A SMOOTH LINE through the listed points (one interpolant on
  both hosts; no 16 m chords, B76/B233), its banks graded to the drawn curve by the bank material's repose (no wall, no floating
  water); FOLDED ANALYTICALLY AT EVERY RUNG (a coarser column reads the section's mean — W16, B227), V4's tint from the same line.
  Surface nets need `w ≳ 2` cells: at rung 0 streams under ~2 m stay a tint even at the walker's feet (most of the measured length).
  Plants and rocks keep out of the channel. AMENDS B104 for river channels only. Cost: a per-tile index (16 m cell → links within
  ½w) built at receipt.
- (b) B104 item 2's own road: the sub-16 m look by the surface look (the channel drawn, the ground not cut).
- (c) wait for the one volume's solid pass (B99 step 4) and cut the channel there.

Edits beside rivers follow W2; a world change never moves built ground (B81 Q8: the frozen patch keeps its channel).

## 5. The river's surface and its current

**One surface:** the top (V1) reads the list per column for EVERY river (wide too, or the narrow→wide join steps): the level by §2
interpolated along the line at every rung (no highest-of-four staircase; the 3→4 swap no pop); one level per column, with rules at
confluences and mouths (a delta's front by the stage law). Links under standing water carry no current (the drowned basin's tree
runs under lakes).

**The current per vertex:** only pieces holding a listed river carry it (a `RIVER_FLOW` define, Float16x4: the direction in the
tangent plane, the surface speed, the state word) — the sea's vertices unchanged; the lateral blend (§2). The same field is W3's force
on a hull and a walker, from the list the shard made (the game track) — Q2 amends W3's "the width law's speed" to §2's closure.

**The far form:** V4's tint where the channel is under a pixel, from the same list's width and depth, the hand-over by the pixel's
size.

## 6. The look

- **The ripples, chart-free** (B107, B176 Q13): the textures' coordinates in the body frame (triplanar), eye-relative offsets in
  f64 reduced modulo the period on the CPU (B316's drift); or B107's own 1D profiles along 3D directions with the phase advected by
  the current. The flow-map period from the advection's distortion bound (Vlachos 2010: a texture's distortion stays believable to a
  third of its period, so the period follows from the surface speed and the texture's scale), the scale from the ripples' own law
  (the wind's fetch-limited spectrum) — no free number. The advected motion is not in the motion vectors: the reconstruction needs a
  reactive mask there.
- **The kind of water** blended continuously (§2); **whitewater** by per-feature laws; **foam** advected, fresh water's decay.
- **The light:** the depth law over the wet bed (V4), the rivers' own water (§2), the coat on the top's own normal, V3 below.
- **The textures (Q6):** B107 item 4 says no third-party texture ships in the water. R.A.M's maps (`T_Water_01/02/04_N`, foam masks,
  cascades, noise) need the owner's explicit override, the Unity Companion License files excluded; or the ripples by B107's own plane
  waves (no texture), R.A.M only for foam's look.

## 7. The slices

- **R0 (bench, no world change):** the runoff discharge, the bed states' resistance (Ferguson; the sand law at source), the width's
  dimensionless relations, gradually varied flow from the controls, the stage, the perennial water, the rivers' Case 2 water, fresh
  water's foam — on the stored world at a savanna, a plain, a mountain and a gully: side views and readings for the owner's look.
  The list built in the finish, its code and decoder (round trip), G-RIVER-SEAM on a 3 × 3 block, the size measured honestly.
- **THE WORLD MOVES ONCE** (both fine levels — the 128 m solve carves too and sets the deltas from the depth law — every 16 m tile
  solved again on its first visit (~18 s), the advance again (~9.5 h on this Mac), the old tiles pruned): the hydraulics, the stage,
  the list in the record.
- **R1:** the list crosses (SL6), the client and the shard hold it.
- **R2:** the channel kernel (integer, both hosts, every rung); the top draws every river from the list; renders.
- **R3:** the current; the chart-free ripples; renders and a clip.
- **R4:** the kinds of water; step-pool steps; whitewater and foam.
- **R5:** the wet band; waterfalls.
- **R6 (game track):** W3's force from the same field.

## 8. Gates

G-RIVER-SEAM, G-RIVER-SAME (both hosts, CPU and GPU), G-RIVER-RUNG (no pop at the hand-over, the seam law's flight legs), the list's
round trip, the size measured; HR5's 100 % region and branch on the codec, the kernel, the cutters, the gateway's label and the
readers (vd-terrain, vd-client, vd-connection-plane are Tier-A) — run on the owner's word (B74).

## 9. The reviews' findings, answered

| Finding | Answer |
|---|---|
| L1 the discharge is rain × area, not the mean flow | §2: the hydraulics read the runoff (Q1) |
| L2 Ferguson outside its domain; D84 circular | §2: by the bed's state; D84 the immobile supply |
| L3 normal flow per link ill-defined | §2: gradually varied flow from the controls; the drawn ground's level |
| L4 / E3 Q2 underpriced | §7: both fine levels move once, with the stage and the list |
| L5 the width's gravity factor not published | §2: Parker 2007 / Wilkerson & Parker 2011 (Q2) |
| L6 M&B a classification; a midpoint a knob | §2: continuous blend; a named dataset's mean; immobile clasts |
| L7 whitewater's amount | §2: per-feature laws; Ulseth a reading |
| L8 foam's ocean decay; Case 1 rivers | §2: fresh water's decay at source; Case 2 by the solve's sediment |
| L9 / E10 the eye's tangent plane swims | §6: body-frame f64 phase; B107's own profiles; a reactive mask |
| L10 nearest-link seams | §2: the lateral weights; no foam convergence |
| L11 / E7 the finer carve | §4a: integer kernel, smooth line, graded banks, every rung, both hosts |
| L12 / E1 the cut, coverage, seams | §2–§3: the solve's own channel head, the perennial law, the list from the finish |
| E2 the listed bank is not the drawn ground | §2: the level against the drawn ground, cm |
| E4 the bench's bits | §3: k, the crossings, the chart, the drawn level — R0 measures again |
| E5 the slope from quarter metres | §3: the slope class or U and d ship |
| E6 where the list rides | §3: a new form, a trailer at level 0; every cutter, the label, PROTO |
| E8 the top cannot draw narrow rivers | §5: the top reads the list at every rung |
| E9 the vertex budget | §5: `RIVER_FLOW` pieces only, Float16x4 |
| L notes (α at shallow depth, capillary ∝ 1/g, W2, B81 Q8, B107 item 4) | §2, §4, §6 |

## 10. The owner's questions (each with a recommendation)

- **Q1 — THE RIVERS' DISCHARGE IS THE RUNOFF.** The hydraulics read the rows' Turc–Pike runoff over the area that drains to a point
  (one value on both hosts); the erosion keeps B51's rain. Recommended: yes.
- **Q2 — THE RIVERS' HYDRAULICS BY LAW, ONE WORLD MOVE.** The width by the dimensionless relations (every body's gravity), the depth and
  the current by the bed's state (Ferguson on gravel with its immobile clasts; a dune law on sand; debris channels past repose), the
  water's surface by gradually varied flow against the drawn ground, the mean flow's stage drawn under the bankfull channel — benched in
  R0 with side views, then BOTH fine levels move once (the advance ~9.5 h, every 16 m tile on its first visit); amends W3's speed.
  Recommended: yes, benched first.
- **Q3 — THE RIVER LIST CROSSES (SL6).** Built in the finish, a new record form with a trailer at level 0, PROTO_MINOR moved; its
  size re-measured honestly in R0 (revision 1's bench: 5–8 KB a tile, 1.3–1.8 %). Recommended: yes, with R0's number.
- **Q4 — THE CHANNEL IN THE GROUND.** (a) the integer channel kernel on both hosts at every rung (amends B104 for channels; streams under
  ~2 m stay a tint); (b) the surface look only; (c) wait for the volume's solid pass. Recommended: (a).
- **Q5 — WATER WHERE IT FLOWS ALL YEAR.** Perennial water by the saturation law, dry beds elsewhere, the channel head by the solve's
  own law. Recommended: yes (the law read at source in R0).
- **Q6 — R.A.M's TEXTURES.** (a) the ripples by B107's own chart-free plane waves, R.A.M's foam maps only (overrides B107 item 4 for
  foam); (b) R.A.M's maps for the ripples, cascades and foam (overrides item 4); (c) none. Recommended: (a).
- **Q7 — THE READINGS WHERE NO LAW EXISTS YET** (each marked in DEFERRED): the step-pool's spacing from a named dataset's mean, fresh
  water's foam decay at source, the rivers' Case 2 water by the solve's own sediment (the sea's Case 1 meanwhile). Recommended: as
  stated.

## 11. R0's progress (2026-12-01)

- **THE RUNOFF DISCHARGE (Q1) BENCHED:** `fine::carve::RIVERS_RUNOFF` (a bench switch, nought the game's): both fine levels' domains
  carry each point's runoff (`substance::runoff_of_row` read as the rain is, the 8 km rivers entering at the rim), and the carve
  accumulates it in place of the rain; the erosion keeps the rain (B51). The switch off: the 16 m solve against the stored raw record
  BYTE FOR BYTE (`fine_converge`). MEASURED (`river_list --runoff`, the game's 16 m solve): the savanna's river 8–16 m wide on the
  rain, 4–8 m on the runoff; the plain's streams 1–2 m on the rain, under 1 m on the runoff; the channel length ≥ 0.22 m 114 → 42 km
  and 84 → 44 km in the savanna's two tiles, 92 → 80 and 110 → 63 km on the plain.
- **THE LIST'S SIZE ON A MOUNTAIN** (the gully, NegY 1075,121–122; still revision 1's code, no k nor crossings): 15–17.5 bits a point
  (the banks change faster), 14.5–15.4 KB a tile down to 0.22 m on the rain, 7.5–10 KB on the runoff (≤ 3.5 % of a tile's record);
  ≥ 1 m 1.3–3.5 KB. The spaceport's valley holds no whole 128 m tile in the store (the advance keeps far copies; no view has asked it
  since the world move) — measured when a view has.
- **THE LAWS READ AT SOURCE (pass 2, `rivers_sources.md`):** Leopold & Maddock 1953 state NO universal coefficients — the game's
  `3.9√Q`, `0.4·Q^0.4` are unsourced (a defect). The published, gravity-lawful channel laws (Parker et al. 2007 for gravel, Wilkerson &
  Parker 2011 for sand, Li et al. 2015 for both) are stated at the BANKFULL discharge; the world holds the MEAN ANNUAL flow, and no
  published law turns one into the other (the ratio is the flow's variability, a climate's flashiness). The bed's grain (gravel or
  sand, its D50) is the other input every one of them needs, and the world has no law of it yet (the rocks' clasts by Verdian 2021 live
  on the client). The perennial flow's law (Prancevic & Kirchner 2019, `Q > T·S`) has no law for T. Fresh water's foam: 2.54 s
  (Monahan & Zietlow 1969). The rivers' Case 2 water: per-mass optics read; the suspended load from the solve's own erosion.
- **THE FORMATIVE DISCHARGE BENCHED (B339):** each 8 km node's 16 seasons by B221's bucket on the climate record (its own soil; a
  node with no soil sheds each season's rain share), each season's runoff accumulated down the carve's tree. The wettest season's
  flow over the mean along the channels ≥ 1 m: the savanna 3.0–8.6 (median 7.5: one sharp wet season), the mountain gully 2.06–2.08,
  the plain no channel ≥ 1 m on the runoff.
- **LI et al. 2015 CANNOT CARRY THE SMALL CHANNELS:** its bankfull depth is the slope's alone (`H = 0.080·S^−0.47` m on Earth: 0.69 m
  at 1 %), from data with `Q_bf ≥ 0.34 m³/s`; a creek of 0.01 m³/s at 1 % would read a channel 0.7 m deep and millimetres wide.
  Most of the network's length is under that bound (the measured list). The bench compares Li 2015 with Parker et al. 2007 (its depth
  `H = 0.382·g^−1/5·Q^2/5`, grain-free, sensible as the flow shrinks) over the channels' whole range before a law is chosen; a channel
  under the data's bound is marked extrapolated.
- **LI 2015 REFUTED, PARKER 2007 RULED (B340):** on the three stands' links with a formative flow ≥ 1 L/s (13 000–32 000 a tile), 93–100 %
  under Li's data bound; Li's depths 0.9–3.7 m (savanna), 4.4–13 m (plain, slopes ~10⁻⁴), 0.11–0.29 m (gully, slopes 6–55 %); Parker's
  grain-free depths 2–12 cm, widths 0.2–3.2 m (2 mm) / 0.2–1.8 m (64 mm). NEXT in R0: the grain law (the bed's state, D50 and D84), the
  mean flow's stage and current by the bed's resistance law, the water's surface (gradually varied flow), the perennial water.
- **THE MEAN FLOW'S STAGE AND CURRENT BENCHED** (`fine::hydraulics`: Parker's bankfull channel, the mean flow in its parabola by
  Rickenmann & Recking on gravel and Engelund & Hansen on sand; tests pin both laws) on two PLACEHOLDER beds until the grain law:
  the savanna's thalwegs 4–18 cm (gravel) / 3–15 cm (sand), surface speeds 2–11 cm/s (gravel, Froude ~0.06) / 0.20–0.43 m/s (sand);
  the plain 3–7 cm/s (gravel) / 0.10–0.25 m/s (sand); the mountain gully 0.20–0.64 m/s on gravel (Froude 0.5–0.8) and ~3 m/s on sand
  (Froude 6 — a sand bed at 6–55 % slopes does not exist; the grain law decides). THE GRAIN DECIDES THE CURRENT: on gravel a
  shallow stream a grain or two deep barely moves; the grain law (the research running) is R0's next step.
- **THE WATER'S SURFACE BENCHED** (`fine::hydraulics::surface_up`: the standard step from each downstream control, the subcritical root or
  the reach's own normal stage; tests: a long reach settles to its normal stage from above and below, a flat reach ponds to the level
  behind it, a steep reach runs at its own). On the PLACEHOLDER gravel the mean flow stands OVER its bankfull channel's bank on most of
  the savanna's and the plain's points (slopes ~10⁻⁴: gravel there cannot be carried — such reaches are sand) — the grain law's to cure,
  not the surface's. Cost: ~150 s a tile (nested bisections) — a faster solver owed before the build.
- **THE GRAIN LAW CHOSEN FOR THE BENCH** (pass 3): Lamb & Venditti 2016's bed (D10 at the wash-load threshold, D90 at incipient motion,
  D50 their geometric mean) at the bankfull shear velocity — gravity explicit, the state by it (gravel or sand); D84 = 2.35·D50 (a named
  calibration); the supply's caps (Verdian's latent blocks on bare rock) and Sternberg's fining registered for after the bench.
- **THE WHOLE CHAIN ON THE BENCH** (`fine::hydraulics::channel_and_bed`: Parker's channel with Lamb & Venditti's bed iterated at the
  bankfull shear; the mean flow's stage by the bed's resistance law; the water's surface by gradually varied flow; tests pin each law,
  Lamb & Venditti's gravel–sand jump near u* 0.1 m/s reproduced): the SAVANNA 93 % sand beds (D50 0.04–0.4 mm), channels 0.16–2.2 m wide
  and 3–15 cm deep, the mean flow 0.13–0.29 m/s (Froude 0.2–0.46), 2 % of its points over their bank (90 % on the placeholder gravel);
  the PLAIN silt beds, channels 1.8–10 m wide and 3–11 cm deep, 4–15 cm/s; the MOUNTAIN GULLY gravel (D50 24–46 mm), channels
  0.24–2.1 m wide, 0.18–0.6 m/s (Froude 0.4–0.7), 21 % over their bank on its steepest links (slopes 6–55 %, past every law's data: B330's
  debris channels). OWED before the build: the cost (~60–150 s a tile in the bench's bisections; the shard's tile is ~18 s), the
  supply's caps (Verdian's blocks on bare rock) and Sternberg's fining, the mouths' controls (the sea's and the lakes' levels).
- **WHERE WATER FLOWS BENCHED** (Prancevic & Kirchner 2019's `Q > T·S`, T B221's loam K_s × the node's soil depth across the point's
  16 m contour): the savanna's channels 2 % perennial, 98 % flowing only in the wet seasons; the plain 12 % / 88 %; the mountain gully
  100 % perennial (thin soils, a wetter year). The channel length on the bench's own 1 L/s cut (595 km in the savanna's tile) — the
  solve's channel-head law replaces it in the build.

## 12. R0's conclusion (2026-12-02)

The laws stand on the bench as one chain, each with its calibration named: the runoff discharge (the rows' Turc–Pike), the formative
discharge (the wettest of 16 seasons by B221's bucket), the channel (Parker 2007 / Parker's sand relations), the bed (Lamb & Venditti
2016's gravel–sand state at the bankfull shear; D84 2.35 × D50 named), the mean flow's stage and current (Rickenmann & Recking on
gravel, Engelund & Hansen on sand), the water's surface (gradually varied flow from the controls), the perennial water (Prancevic &
Kirchner with B221's transmissivity). Owed before the build: the solver's cost, the channel head by the solve's law, the supply's caps
and Sternberg's fining, the mouths' controls, the rivers' Case 2 water and fresh water's foam (named readings ready), the list's honest
size in the finish. In-game pictures need the build (the world move, the list, the channel kernel, the top drawing every river).
- **THE CHANNEL HEAD (B341):** the 16 m solve's creep crossing (B276) marks nearly every point a "channel" (it sets only a few points; the
  rest are threshold hillslopes) — refuted as a head. THE HEAD IS THE 128 m LEVEL'S OWN: a drainage area of 10⁵ m² (Whipple & Tucker
  1999, the King Range and Taiwan's Central Range; `fine::l1::CHANNEL_HEAD_AREA_M2`). With it: the savanna's tile 316 km of channel
  (4.7 km/km²), its widest 13.5 m and 0.4 m deep, 3 % perennial; the plain 239 km, 11 % perennial; the gully 274 km, all perennial,
  gravel 24–45 mm at 0.2–0.7 m/s.
- **THE SOLVER'S COST CUT (B341):** the channel and its bed stop iterating once the grain settles (a gravel bed at once), the bisections
  trimmed to the precision the drawing needs (the slope to 10⁻⁶, the stage to micrometres) — the same readings (the backwater share
  1 211 against 1 212, over the bank 164 against 161): the savanna's tile's 15 904 channel links 0.96 s for the channels and the mean flow
  and 0.69 s for the surface on one core (from 2.55 s and 1.81 s), about a quarter of the tile's own solve.


## 13. The build (ruling B341) — the steps and where they land

1. **THE SOLVE'S HYDRAULICS (the world move's content), both fine levels, behind `fine::carve::RIVERS_BENCH` until the move:**
   the discharge the runoff (DONE: `Domain::runoff`, `Setup::runoff`, `RIVERS_RUNOFF`); the formative discharge from the seasons —
   the climate record into the fine solves (`bins/src/fine_source.rs` `Ctx` gains the record; the record computed before any tile
   solves; each node's seasonal factors by `substance::WetClimate::recharge`, each season's runoff accumulated on the carve's tree,
   as `examples/river_list.rs --seasons` does); the channel and its bed (`fine::hydraulics::channel_and_bed`) in place of
   `river::channel_width_mm`/`channel_depth_mm` in `fine::carve::channels` and in `l1::delta_fans` (the deltas' stage and front);
   the channel head `l1::CHANNEL_HEAD_AREA_M2`; the water's level by `hydraulics::surface_up` from the controls (the sea's and the
   lakes' levels, a rim exit at its normal stage) — the water map's bank becomes the mean flow's surface.
2. **THE RIVER LIST in the finished record** (B338 Q3 / SL6): the raw record carries its solve's links; the finish keeps each link on
   its own side of the cut and joins the crossings; a new record form with the list as a trailer at level 0 (`fine::tile` cutters,
   `range_label`, `read::HeldLevels`, the gateway's cache, the client's accept, the disk cache); PROTO_MINOR moved; its honest size
   measured; G-RIVER-SEAM.
3. **THE WORLD MOVES ONCE:** FINE_VERSION and L2_VERSION; the advance again (~9.5 h); every 16 m tile on its first visit; the old
   tiles pruned (`examples/store_prune.rs`).
4. **R1:** the client holds the list (`vd_client::artifact_book`), the shard's ground book too.
5. **R2:** the channel kernel (integer, `FineBook::z`/`z_block`, both hosts, every rung folded; G-RIVER-SAME); the top reads the list per
   column for every river; streams under the cells in the near-eye relief (`client-render/src/relief.rs`, the base map from the same
   kernel); V4's tint the far form from the same list; renders at the savanna, the plain, the mountain and the gully.
6. **R3:** the current per water vertex (`RIVER_FLOW`, Float16x4), the chart-free ripples advected (B107's plane waves), a reactive
   mask for the reconstruction; R.A.M's foam maps (B338 item 4).

### 13.1 Step 1's progress (2026-12-02)

- **THE GAME'S ENTRY:** `fine::l2::solve_l2_rivers` (today's `solve_l2_traced` delegates with none: byte for byte) takes the rivers'
  laws (`fine::hydraulics::RiverLaws`: the node seasons, the year); under `fine::carve::RIVERS_HYDRAULICS` the carve's channels are
  `carve::channels_by_law` (Parker's channel with Lamb & Venditti's bed at the seasons' formative flow, past the 10⁵ m² head, the cell's
  water at the mean flow's surface by gradually varied flow — `Channels::surface`, empty today). The seasons from the climate record:
  `fine::hydraulics::RecordSeasons` (B221's bucket on each node's own soil; a node with no soil its rain shares).
- **THE SHARD:** `VD_BENCH_RIVERS=runoff|law` (`bins::lowland_fill::rivers_bench`; the 16 m word salted, the 128 m level keeps today's —
  its word is never salted, so no switch may move it); the fine work holds the climate record and the solve words
  (`ArtifactBoot::solve_words`), building the seasons for each 16 m solve when the law is on.
- **MEASURED through the game's entry** (the savanna's tile): today 12 cells held whole and 128 904 cells tinted by a narrower river
  (mean 4/255: a rill's centimetres over half the tile); the law 1 979 cells held whole (the bankfull creek past 16 m) and 12 991 tinted
  (mean 21/255, ~1.3 m) — the rivers stand where the channel head puts them. The solve 6 → 7 s (the gully 23 → 25 s).
- **THE SLOPE IS MEASURED, NEVER FLOORED:** each link's slope the drop to the first lower point downstream over the path's length
  (`hydraulics::reach_slopes`; a reach into standing water its main upstream reach's) — a floor of 10⁻⁵ had stood there (a clamp,
  removed). **A RIVER ENDS AT STANDING WATER:** no channel under the sea's or a lake's level (the drowned basin's tree runs on under
  the water: the savanna's 128 m tile's reaches 268 273 → 143 026); **EACH MOUTH'S WATER FROM ITS CONTROL** (the sea's or a lake's
  level when over its normal stage — the backwater). **THE 128 m LEVEL BY LAW** on the bench (`l1::solve_l1_rivers`, `river_list --l1`):
  the gully's tile 9 cells moved (≤ 18 m), 12 carved; the savanna's 5 410 moved (−13.5 to +14.5 m), 2 261 carved against today's 506.

### 13.2 Step 1's findings (2026-12-02) — owed the owner's word

- **THE PLAINS' REACHES BELOW EVERY LAW'S DATA:** with the lake floors gone, the savanna's flat reaches lie on DELTA TOPS AND THE TRUNK'S
  BACKWATER beside standing water (on the fill 5 068 river points over 10⁻⁴, 271 between 2·10⁻⁵ and 10⁻⁴, 86 under; off the fill and
  the lakes one) — the trunk (3 955 m³/s) at a slope of ~0, Parker's sand relation 4.6 km wide; 85 m³/s at 10⁻⁵, 528 m. There Lamb &
  Venditti's bed and Parker's channel feed each other down to a grain of nought (a finer bed, a shallower channel, a finer bed). Earth's
  fine-bed rivers of 10–100 m³/s run no flatter than 1–1.8·10⁻⁴ outside backwater (Dunne & Jerolmack 2018's 710 reaches; the sources'
  pass 4): in backwater the channel is NOT set by its normal flow (it keeps its width and deepens toward the control).
- **THE FINE BEDS' LAW EXISTS:** the threshold-limited channel (Dunne & Jerolmack 2020; Phillips et al. 2022 Box 2) — one form for gravel,
  sand and mud, `τ_bf = 1.2·max(τc_bed, τc_bank)`, `H = 1.2τc/(ρgS)`, `W = gQS/(C_f(1.2τc/ρ)^{3/2})`, gravity explicit; it breaks the
  collapse (the bank sets the depth); its bank's strength a named calibration (8 Pa, Dunne & Jerolmack's for every fine river; measured
  2–22 Pa by silt and clay share, Julian & Torres 2006) — no law gives a bank's mud share in our world.
- **THE LIST'S HONEST SIZE (B338 Q3's SL6 yes was "with R0's measured size"):** the finished tile's own square, coded as chains (cells and
  candidate indices; the sizes in sixteenths of an octave, the thalweg in drops): the savanna's 16 m tile 8 400 links, 44.4 KB = +20.6 %
  of its 215 KB record; the gully's 6 996 links, 32.4 KB = +7.1 % of 453 KB (4.6–5.3 bytes a link; whole centimetres 47–54 KB) — against
  revision 1's 1.3–1.8 % (fewer channels and no facts). The coder's floor is a bit a sample on ten planes a link.
- **THE GAME'S DRAWING CANNOT SHOW THE LAW'S RIVERS YET:** in the window (the switch on the shard) the law's trunk, held as water a cell or
  two wide, draws nothing — neither V4's tint (it reads only the narrower shares) nor the sheet (it cannot show water one or two 16 m cells
  wide). R2's kernel and the top's reading of the list are the cure, as planned.

### 13.3 B342–B343's bench, and step 2 built (2026-12-02)

- **THE THRESHOLD CHANNEL BENCHED AND DROPPED (B343):** Dunne & Jerolmack's bank-limited channel at 8 Pa (`hydraulics::channel_and_bed_banks`,
  the bench's `carve::RIVERS_THRESHOLD`): the savanna's 16 m tile 7 640 of 8 400 links narrower than three depths (median width under a
  centimetre, depths to 34 m — its depth is the slope's alone, and most streams carry less than its data's 0.2 m³/s); the gully
  unchanged (gravel, bed-limited). THE LAW: Parker's bed-limited channel (`hydraulics::channel_and_bed`).
- **THE BACKWATER HOLD (B343; the sources' pass 5):** where a reach's normal-flow bed would lie under the standing water its river reaches
  (`carve::channels_by_law`: the water each point's tree reaches, a delta's top over a lake's old floor counted in that lake), the river
  keeps its last normal-flow reach's channel and bed — the largest donor's, or, where a river entering at the rim brings more, its own
  reach outside (the coarser level's link: `Domain::inflow_slope`, `Setup::inflow_slope`). The savanna's 16 m widest 51 → 34 m, 1.5 m deep.
- **THE 128 m TRUNK'S CAUSE MEASURED:** 3 955 m³/s, 4.6 km wide, on the 8 km world's DEAD-FLAT FILLED PLAIN (three nodes of a lake the
  deposit filled exactly to its spill, `water_m = z_m`, and three dry nodes at the same height: 48 km level; upstream the river falls at
  1–6·10⁻⁴; `river_list --profile`) — B114's registered defect; B343 benches the deposit at its rivers' transport slope.
- **STEP 2 BUILT:** each solve's list (`L1Tile::links`, `L2Tile::links`); THE RAW RECORD keeps it (`tile::RIVER_RAW_FORM`,
  `encode_raw_rivers`, `decode_raw_river_list`; the shard's `RawTile` carries it); THE FINISH JOINS THE NINE LISTS by each cell's raster
  (`finish::square_picks`, `river_list::finish`: a cell's links from the raster that draws it; where a river reaches a point the point's
  raster lists no channel from, its own raster's links on to where they meet one — MEASURED on the savanna's and the gully's 3 × 3 blocks:
  no river ends inside the square where a raster goes on; 45 and 32 KB); THE FINISHED RECORD (`tile::RIVER_TILE_FORM`) and a range from
  level 0 (`RIVER_RANGE_FORM`) carry it after their levels, the far copies never (`water_range_record`, `water_range_cut`, `range_label`,
  `decode_river_list`); a solve without a list keeps the older forms byte for byte; the client's accept knows the range form; PROTO_MINOR
  46, the floor 46. TWO NEIGHBOURS' SOLVES AGREE on 99.1 % of their shared channel links in the mountains, 73.8 % on the flat savanna
  (`river_list --tiles 2 --law`). OWED: G-RIVER-SEAM across finished tiles (5 × 5 raw solves), the client's and the shard's books hold the
  list (R1).

### 13.4 B343's transport-slope bench: the mechanism and the control (2026-12-02)

- **THE CAUSE IS THE SUPPLY, NOT A MISSING LAW** (a read-only trace of `solve.rs` and `accommodation/deposit.rs`): the rivers' deposit
  (Davy & Lague in Hergarten's form, B224) grades dry ground by the rock `W` reaching each node — but `W` is summed only along unbroken
  DRY chains: a lake node (any pit) ends the chain and the game's walk takes the rest, which fills lake room only and crosses the dry
  nodes below laying nothing; a full closed body passes its rest over its saddle the same way. So a dry reach past a lake or a full
  basin gets `W = 0`, and a level reach with no supply is an exact fixed point of the law (`x₀′ = x₀`): it never grades. The lake's level
  following its outlet (B47) and the walk filling to that level make the dead-flat runs.
- **THE CONTROL (the stored generator-30 world, `river_list --flats`):** of the 29 631 links on the land's largest 1 % of discharge,
  11 463 are DEAD FLAT (39 %): 8 663 dry, 2 050 a lake filled to its level, 750 under water; land 32.1 %, mean land height 405 m.
- **THE CANDIDATE (`Accommodation::lake_pass`, off in GENERATOR_30; `substance_bench game-solve PLANET OUT CORES shaped lakepass`):** in the
  deposit's sweep a lake node keeps what its room holds (its pit over its area — the walk's own room, handed to the walk at that node)
  and passes the rest on down its receivers; past the lake it is the dry chain's supply `W`, laid or carried by the same law. The rock is
  kept exactly (the same rule in the sweep's iterations and in its exits; a chain end's carried remainder goes into the lake with its
  rock). The full closed bodies' rest over their saddles (`pass_on`) is NOT yet passed this way (the trace's item 2, one sweep late) — the
  first bench measures the lakes' part alone.

- **THE LAKE PASS MEASURED — NEUTRAL (2026-12-02; `fp/lakepass`, 7 885 s on 10 cores, the column's mismatches 0 / 0):** land 32.1 →
  30.5 %, the sea 2 839 → 2 851 m (the passed rock reaches it), the mean land 405 → 416 m. The rows hold whole metres, so a one-link flat
  is mostly a gentle grade; `river_list --flats` now reads the RUNS down the large rivers (a run's length, what ends it). Control →
  lake pass: dead-flat links 11 845 → 11 480 (−3 %); runs over 10 links 310 → 289; ended at their base level (the sea or standing
  water: topsets) 515 → 524, by a graded fall (≤ 4 m over 4 links) 1 238 → 1 427, by a step over 20 m 40 → 38; reaches with no drop
  over 8 links 5 225 / 25 503 → 4 550 / 26 445 (20.5 → 17.2 %). The long runs sit mostly a few metres over the sea (deltas' and coastal
  plains' tops) or on filled lakes, ending in a graded fall — lawfully flat at 8 km; the stairs are few in both worlds. The savanna's
  trunk did grade (1 m every 8–11 km, no level run) but the planet's count barely moves: THE LAKES' SUPPLY IS NOT THE FLATS' CAUSE AT
  LARGE. The candidate is not adopted unless the owner rules otherwise; the full closed bodies' pass (item 2) unbenched.

- **WHERE THE LARGE FLATS ARE (`river_list --flats`, each flat run's LEVEL REGION — every land node joined to it at its own height):**
  control: 621 regions hold a FILLED LAKE's word (a lake the walk filled exactly to its spill) over 50 227 nodes (~81 a region), 1 259 are
  dry throughout over 8 213 nodes (~6.5: mostly a gentle grade under a metre a link); the lake pass: 679 over 36 122 and 1 428 over
  8 015. THE LARGE FLATS ARE OVERFILLED LAKES: each routing finds the thin room the sag, the foredeep and the rebound made, the sweep
  holds those nodes as lake (no cut, no law), and the walk fills them LEVEL to the spill — every pass. The law's own transport slope
  with any supply is far steeper: `K_lp·Q·Sⁿ·(1 + V/R) = V·Qs/Q` gives the savanna's trunk (4.4·10¹⁰ m³/yr) 4·10⁻⁴–9·10⁻⁴ for an
  old catchment's 0.01–0.05 mm/yr — so the flats are no answer of the law; they are the walk's level fill.
- **THE SECOND CANDIDATE (`Accommodation::lake_overfill`, read with `lake_pass`; `substance_bench game-solve … shaped overfill`):** a lake
  node more rock reaches than its room holds (its pit over its area, the inflow read at the sweep's last iteration) is FILLED TO ITS
  LEVEL in the sweep (laid under the lake's water: its load at `(ρs − ρw)/ρc`, its rock the lake's laid record) and is DRY GROUND for the
  deposit law with the rest as its supply — so it grades above the spill at its rivers' transport slope, the plain of an overfilled
  basin and a delta's top prograding into the lake's open water below; a lake with room keeps all its rock (a lake traps what reaches
  it). The rock kept by the dry chain's own arithmetic (the fill is the node's laid rock).

- **THE OVERFILL MEASURED — WORSE (2026-12-02; `fp/overfill`, 7 964 s on 10 cores, the column's mismatches 0 / 0):** land 32.3 %, the
  sea 2 851 m, the mean land 409 m. Control → lake pass → overfill: flat links 11 845 → 11 480 → 12 804; runs over 10 links 310 → 289 →
  326; steps over 20 m 40 → 38 → 35; the filled lakes' level regions 621 / 50 227 nodes → 679 / 36 122 → 664 / 45 875. The savanna's
  trunk runs level again and crosses pits (a 14 m hollow on its line). THE SWEEP'S OWN SUPPLY IS NOT WHAT FILLS THE LAKES LEVEL: the
  walk (`MacroSolve::deposit_basins_grouped`) fills every lake from the chains' exits AND from the full closed bodies' rest over their
  saddles (the trace's item 2) — always to one level, and the next routing finds the next pass's thin room there again. A lawful cure
  is the walk's own fill (a full lake's surface graded by the law, the rest over the saddle the chain's supply), a larger change to the
  game's walk than either candidate; neither candidate adopted.

## 14. R2's channel kernel — the build's design (2026-12-02; the design §4 (a), rulings B338, B341)

- **WHERE:** `vd_terrain::fine::channel` — one integer kernel (F7: the recipe's `Gi`, `isqrt`, `recip_pow2`; no float) read by
  `FineBook::z` and `FineBook::z_block` on both hosts, so every reader (the chunks and their morph targets, the detail map,
  `drawn_between_m`, the shard's ground and contact) reads one surface. A tile with no river list reads today's ground byte for byte.
- **THE LINE:** each list point resolved ONCE when the list is held (`FineBook::insert_rivers` with the body's points rule
  `points::Level`: the candidate's own sub-cell place, the exact direction both solves used) into fixed-point chart places in its tile's
  face chart; each link drawn as a centripetal-free uniform Catmull–Rom span through its donor (the widest), its two points and its
  receiver's receiver, cut into sub-spans; the link's facts linear along it. No 16 m chord (B76, B233). A link across a face's edge keeps
  its chord (registered).
- **THE CUT:** relative to the drawn surface — the channel lowers the ground by `L(x) = P·(1 − x²/h²)` across its half width `h`
  (`P` the parabola's peak, 1.5 × the bankfull mean depth, the solve's own section); its banks are the parabola's sides. Relative,
  so the channel follows the drawn ground and never floats over it or sinks a step where the finish's blend moved the ground.
- **THE FOLD AT EVERY RUNG (W16, B227):** a column drawn at rung `k` reads `L`'s mean across its cell `c = 2^k` m perpendicular to the
  line, in closed form (`(P/c)·[x − x³/(3h²)]` between the window's ends) — at the finest it is `L` itself, past the channel's width the
  section's area over the cell; a coarser rung is the finer ones' mean, so a rung's swap shows no step.
- **THE WATER:** at a place the line's water stands at the drawn ground less `P` plus the mean flow's stage — wet where that passes the
  cut ground, the wetted half width `h·√(stage/P)`; the top (V1) reads it per column for every river (R2's second half).
- **THE INDEX:** each held list's sub-spans by the level's cell (the square and a ring), built at holding; a column reads the spans of
  its cell only.

### 14.1 R2's first half built (2026-12-02)

- `fine::channel::ChannelTile` (the line, the cut and its fold, the water; tests: the cut 0.6 m on a 6 m creek's line, its 64 m fold the
  section's area over the cell, the water at the mean flow's stage). A channel at least the level's cell wide stays the raster's.
- `FineBook::set_points_seed` (both hosts state the body's seed: the shard's `fine_source`, the client's `artifact_book` from the realm),
  `FineBook::insert_rivers` builds the tile's channels; `FineBook::z` and `z_block` cut them (`CHANNEL_RING` 2 cells past a square:
  a column reads its own tile's channels and its neighbours'); a block reads what its columns read to the bit with channels held
  (`read::tests::the_channels_cut_every_read_alike`).
- THE WATER: `FineWater::River { level_steps }` — `FineBook::shore_water` and its block answer, where no whole water holds the column,
  a channel whose water is at least as wide as the column (`ChannelTile::water_for`): its exact level where its water reaches, a dry
  share on its bank (no tint: the sheet draws the river); a narrower river stays the share's tint (V4, the far form). The client's water
  reader (`chunks.rs`' `level_r_from`) and the coarser column's wet test read it.
- OWED: the rills under a metre in the near-eye relief (`vd_client::relief::base_map` reads the rung-0 mesh, which holds the kernel's 1 m
  fold; the finer cut owed there); renders at the four stands; the current (R3).

### 14.2 The first renders (2026-12-02; the owner: "Good, more stands next")

- The savanna's two stands (`sv_glint`, `sv_side`, ~100 m up) on the bench cluster (`VD_BENCH_RIVERS=law`: the 16 m tiles by law with
  their lists; the 128 m level today's): the river is WATER — ripples and glint, ~30 m wide between sand banks, the trees standing back —
  where today it is the share's grey-blue tint. NEXT: the plain, the mountain gully and a walker beside a creek (`r2_poses.py`'s stands:
  the savanna's 4 m creek and its 9 m stream, the plain's 10 m channel, the gully's 7 m stream from the bank and from 60 m).
- MEASURED for those stands (`river_list --pick`): the savanna's creek 4.1 m wide, 0.20 m deep, 0.17 m/s; the gully's stream 7.2 m,
  0.33 m, 1.07 m/s; the PLAIN's channels 3–10 m wide and 3–6 CENTIMETRES deep (a silt bed: Parker's sand form extrapolated past its data —
  the registered fine-bed interim, B343).
- THE SECOND ROUND STOPPED (2026-12-02): the harness reaped the capture for low memory (this Mac: 24 GB; the cluster's shard solving
  the plain's tiles beside the client) after two stands, both unusable — the walker 9.6 m UNDER the drawn ground, the stream's stand
  over closed forest. THE CAUSE IS THE POSES: they stood on the list's thalweg, the law's own solve's ground, while the drawn 16 m
  ground (B96's form) stands ~13 m over it at the savanna's creek. `examples/stand_ground.rs` reads the drawn ground (the stored tiles
  under the shard's own words, the channels cut) and `r2_stands.py` sets each stand on it; the gully's 16 m tiles are not yet solved
  in the store (its reading falls to the 128 m ground, 105 m over the thalweg), so its stands need one capture to solve them first.
- THE CREEKS' WATER NEVER REACHED THE CLIENT (found on the five stands' renders, 2026-12-02 — none showed its stream): the field's
  one-column water read (`FineField::fine_water`, the read the client's sheet and its share take per vertex) kept the 16 m book's
  answer only when it was a whole water's (`Held`), so a narrower river's `River` answer fell to the 128 m book's — which holds no
  river list — and read dry; the block read passed it. Only the savanna's 30 m river (the raster's whole water) was drawn. CURED: the
  read keeps a `River` answer too (`read::tests::a_field_passes_a_narrower_rivers_water`); the five stands again with it. The ground's
  cut was always read (`fine_z` keeps the 16 m `Held` height).
- MEASURED after the cure (`stand_ground` across each stand's line): the PLAIN's channel holds its water ~5 m wide on an 8 cm cut
  (drawn: a winding grey-blue channel through the trees), the GULLY's ~5 m; the SAVANNA's creek none — 2 of its 9 tiles carry a
  list: the bench's law tiles there were solved before the list joined the records and were read back under the same word (a bench's
  stale key; the world move's versions re-key the game's own). The rivers' bench salt re-keyed (`lowland_fill::salt`).
- A KERNEL FLAW FOUND (owed): the channel's water stands at EACH COLUMN's drawn ground less the peak plus the stage, so on a floor that
  slopes across the channel the surface tilts with it — the gully's creek ~1 m across its 4 m (1 481.96 → 1 483.02 m under a level
  answer of 189 718 → 189 831 steps). A river's surface is level across its section: the water (and the bed's datum) belongs to the
  line's own station — the drawn ground on the centreline, read once per sub-span at holding — with the bank cut into the slope.


### 14.3 B344's three cures (2026-12-02; the owner: "Fix all three first")

- **THE SECTION LEVEL ACROSS (the kernel, both hosts):** a section's datum is the LOWER of its two banks' drawn ground (`ChannelTile`'s
  `Near::datum`: the ground at `±h` along the line's normal from the column's foot, read by the host's `Ground` —
  `FineBook::ground_steps`, the finest column's uncut read); the bed the parabola under it, a column standing `δ` over it cut by
  `max(0, δ + P·(1 − x²/h²))` (folded in closed form over its width), the water level at `datum − P + S` across the whole section
  (`ChannelWater::Wet` now the level). A bank not held: the column's own ground (today's relative form). `FineBook::z` = the uncut
  read (`z_raw`) less the cut; the water's read looks at the channel index before reading the column's ground. Tests: the level within
  a step across a station on a floor rising 0.25, the bed level across, the uphill side cut deeper, the relative form where a bank is
  missing.
- **THE PLANTS OUT OF A RIVER'S WATER (the client):** `ecotone::in_river` — the finest book's `River` answer at the place's rung-0
  column; the grass and ferns, the trees and shrubs, and a hillslope's rocks never stand in it; a channel's boulders stay in its bed
  (Lamb's competence, B330).
- **THE NARROW WATER'S LOOK (the client):** the ladder head's second row carries the wind under the eye in render space
  (`substance::ladder_wind_row`, `LADDER_HEAD_ROWS` 2); over a narrower river's share the ground's coat takes `sea_waves`' normal and
  its unresolved variance (the eye's wind, the river's own depth, the pixel's footprint) — the waves and the glint the top draws on a
  wider river, so a river keeps one look as it narrows past the column; Cox & Munk's clean surface where no wave is drawn; no foam.
- RENDERED (2026-12-02, the seven stands; the gully again once its tiles were warm): the SAVANNA WALKER's creek now shows — a winding
  water channel between sand banks, the grass out of it; the GULLY WALKER's creek level among the boulders under the firs. The narrow
  water's look UNCHANGED from 42–71 m (the plain's channel, the savanna's 9 m stream: a flat grey band) — the pictures' diff nought: at
  those views the streams are the SHEET's own water (`FineWater::River`, wide enough for their columns), not the tint the wave normal
  went into; their water is 0.2–0.4 m deep, so the spectrum's shallow factor (TMA) leaves it calm, and its bed shows grey through it.
  A creek's surface is the current's (its turbulence's ripples by the flow's speed and depth), not the wind's — R3's law.

## 15. R3 — the river's surface by its current (ruling B346; `rivers_sources.md` pass 6)

- **THE LAW:** over its surface speed's `c_min = (4gγ/ρ)^¼` (0.23 m/s on Earth) a river's surface is dominated by STATIONARY WAVES fixed to
  its bed, at the wavenumber of Dolcetti et al. 2022's eq. 8 (`hydraulics::stationary_wavenumber`: `k0d = [m + (1/F²)(1 + B)/B]·tanh(k0d)`,
  `B = ρg/(k²γ)`, `F = U0/√(gd)`, `m = 2(1 − U/U0)`; none under c_min or at a supercritical surface), in the directions about upstream by
  Dolcetti & García Nava 2019's spread (`b` 1.4); their RMS height the gravel flume's steepness `k0σ = 0.0175` (`STATIONARY_STEEPNESS`,
  NAMED: no law exists). A slow creek is flat by law (the savanna's 0.17 m/s, the plain's channels).
- **ITS FACTS (the client, `chunks::river_word`):** the narrower river whose water holds a sheet point (`FineBook::river_link`: the kernel's
  sub-spans keep their link), its flow direction (its two points' places), its mean speed and stage (the section's mean depth 2/3 of the
  thalweg's), its surface speed by the log law over its reach's slope (its thalweg's drop to its receiver's) and the bed's D84
  (`hydraulics::surface_speed_m_s`), the body's gravity, water's surface tension (`WATER_SURFACE_TENSION_N_M`, named) → `k0`; the sheet's
  `river` word (flow east/north, k0, one), the mesh's `ATTRIBUTE_RIVER` (location 18, define `RIVER_CURRENT`).
- **FIXED TO THE BED, NO SEAM (the waves' block, `waves::RIVER_ROWS`):** 160 fixed 3D directions (a turned Fibonacci sphere, seeded phases);
  each frame hands over the 32 nearest the sea's plane at the eye with the eye's place along each modulo a 256 m period, in f64 — a wave is a
  harmonic `2πn/P` of that period, so one offset serves every harmonic; a pixel takes the two harmonics about its `k0` over the direction's
  part in its plane, their weights' squares summing to one (no step along a river, the variance kept).
- **THE DRAWING (`ladder_fade.wesl`'s `river_waves`):** the pattern's slopes by the pixel's footprint filter (the sea's), the rest in the
  glint's variance, joined to the wind's waves (`sea_waves`) on the river's own water; the bank's points carry nought, so the waves fade to
  the bank. OWED: the radial waves' motion (Ω = k0[U0G0cosθ + c0], they need the clock per pixel), the turbulence's advected patterns, the
  short waves' own variance (unmeasured in rivers: the wind's Cox & Munk stands in), each body's own liquid (γ, ρ).
- RENDERED (2026-12-02, the gully walker): NO VISIBLE CHANGE — at the named steepness the waves' slopes are ~1° over ~0.7 m. No paper
  measures the stationary waves' height in space (Dolcetti 2022 measures their wavelength; the flumes' σ is each probe's variance in time,
  a pattern standing still detrended out) — the height an open question, registered (B347: the waves kept as built). The calm water's
  grey look is its reflection of the sky alone (no banks, no trees): the reflection priced next.


### 15.1 The calm water's reflection — the pricing's first prototype (2026-12-02, B347; uncommitted, off by default)

- `VD_WATER_SSR=1` (`client-render`'s `water_ssr_on`): the water materials take a transmission of 1e-4 (the engine routes them through its
  transmissive phase, the opaque scene copied before them) and the `WATER_SSR` define; `ladder_fade.wesl`'s `water_reflection` marches the
  reflected ray in clip space against the depth prepass (48 steps, five refinements) and puts the copy's colour in the sky's place by Schlick's
  Fresnel, faded at the picture's edges and with roughness.
- MEASURED: first the water vanished (the transmission texture is declared only under `VIEW_TRANSMISSION_TEXTURE`; the water's pipelines
  compiled without it and failed); gated on that define the water draws again but NO reflection shows — the engine does not define it for
  these materials' pipelines. OWED to finish the price: the view key's transmission bit for the water's pipelines (and the view layout's
  bindings 24–25), or our own copy of the main texture before the water's phase; the frame cost then read in the window (the captures' frame
  numbers are the capture path's pace, not the work).
- THE PROTOTYPE RUNS (2026-12-02, after two cures): the engine's transmission copy is a camera's opt-in (`ScreenSpaceTransmission`, now on
  both cameras under the switch), and its stepped transmissive pass set the camera's whole viewport, not the render-scale rectangle (a vendored
  patch, `PATCH.md`'s transmissive pass's rectangle); the copy and the depth read by the pixel. RENDERED: at the walker's creek a speckled
  greenish band in the far stretch (each pixel's ray turned by its own wave normal under the open wind's Cox & Munk roughness, no blur, no
  accumulation in a still); from 100 m nothing (the rays leave upward into the sky). OWED for a believable mirror: the ray by the surface's
  smooth part (its resolved waves), a blur by the unresolved roughness (or the reconstruction's accumulation), and a sheltered creek's own
  roughness (the open sea's Cox & Munk at the climate's wind is far too rough for water between banks and trees); the frame cost read in the
  window (the captures' pace is not the work).

### 15.2 Sheltered water's wind (ruling B348; `rivers_sources.md` pass 7)

- **THE REFLECTION REWORKED:** the ray by the level surface (one coherent mirror ray a pixel), the roughness a nine-tap blur by GGX's lobe at
  the hit's distance — the creek mirrors its far bank's grass (pairs 2026-12-03).
- **THE WIND A RIVER FEELS (`vd_client::shelter`):** the WIND-WAVE ONSET solved per body (Donelan & Pierson 1987's growth against viscous
  decay; g explicit, water's and air's properties at 20 °C named — Earth's fresh water ~1.4–2.3 m/s at 10 m by the solve); the open wind at a
  metre over a grass bank (the log law over Wieringa's 0.03 m, named); THE CALM LEE (Markfort et al. 2012's 2.6 canopy heights) from the
  bank's nearest crown upwind — the place's canopy share and its stands' height and crown (`ecotone::Field`), the crowns as a Boolean field
  (`shelter::crown_upwind_m`, an interim for the forest law's clustered field). Each river point's sheet wind is that (nought when calm),
  carried as the open-water wind the sea's rule reads (`chunks::river_surface`, both the top's sheet and the old one: R3's river word now
  rides the top's sheet too — it had been built on the old sheet only); the shader drops Cox & Munk's intercept on a river's own water.
  OWED: the wind under the crowns (Harman & Finnigan 2007's profile, a sparse canopy's LAI), each body's own air and liquid, a fetch law
  past the onset, the slicks' share.
- THE REFLECTION REFINED (B349): the march's steps and the blur's turn jittered by a hash of the pixel and the frame's clock, so the
  reconstruction's accumulation averages the hits through thin blades — the creek's mirrored grass a soft olive band (no blocks). ITS COST BY
  THE GPU'S CLOCK (`VD_GPU_CLOCK=1`, the capture's own frames): the creek walker 68.3 → 69.8 ms (+1.5 ms), the plain from 42 m 88.1 → 87.1 ms
  (within the noise); the window's own frame owed its reading (its frames are lighter than the capture's).

## 16. The world move (ruling B350; the build's step 3)

- **THE CODE (2026-12-03, committed and pushed on the owner's word before the look):** the rivers' laws are the GAME's (`lowland_fill::RIVERS_GAME`: the runoff and
  the hydraulics; `VD_BENCH_RIVERS=today|runoff` a run's control, salted); the 128 m level solves by `l1::solve_l1_rivers` on the alluvial fill
  where the world holds one (the shard's `solve_game`), the 16 m level by `l2::solve_l2_rivers` (as on the bench); FINE_VERSION 19 and
  L2_VERSION 13 (every tile solved again under its new word, its river list with it).
- **THE ORDER:** the stands rendered on the moved world first (the tiles solved on their first visit); then — on the owner's word, since it
  drops the current world's 34 GB of tiles and the disk (19 GB free) cannot keep a backup — the store pruned (`examples/store_prune.rs`) and
  the advance on all cores (~9.5 h, alone).
- **THE FIRST TRY'S RENDERS VOID (2026-12-03):** with the advance on (4 solve cores) the stands' first visits drew the eye UNDER the ground
  (the savanna walker 171 m, the gully's 17 m) — MEASURED from the store: no 16 m tile of the new version solved at either stand and the
  savanna's 128 m tiles absent (the ground drawn was the rows' and the 128 m level's); the capture's "whole" read the shard's backlog as
  empty while the advance held the views' tiles. Offline on the same store the gully's 16 m tile solves (23 s) and the savanna's 128 m tile
  under the law takes 45 s against today's 26 s (its heights −13.5 to +14.5 m): THE ADVANCE UNDER THE LAW ~1.7× today's (~16 h on all
  cores). The renders again with the advance held (`VD_ADVANCE=0`, the views' own tiles only).
- **THE STANDS ON THE MOVED WORLD (2026-12-03, the advance held):** the gully's walker (3.0 m over its ground, the 16 m ground within a
  fraction of a metre; a fir now stands at the camera), the gully from 64 m (the ground ~3 m higher), the plain's channel from 42 m (almost
  identical) — their far ground on the rows until the advance. The savanna's tiles wait on its lake's rounds (every lake's level found again
  under the new version: 128 m solves of 45–130 s each); its near ground solved after ~2 h on six cores (the walker 3.3 m over the creek, as
  before); a capture stopped by the memory reaper, restarted on two solve cores (the owner's word). THE CAPTURE'S "WHOLE" FOOLED: `cap4.sh`
  skips the shard's backlog (`M29_SKIP_BACKLOG=1`), so a minute of unchanged rough ground counted as whole — a fresh version needs
  `M_ROUGH_MAX`.

### 16.1 The far river band (B351–B352)

- **MEASURED by A/B at the savanna's 123 m stand:** the narrower river's tint, the wet ground and the coat's roughness each changed nothing; with
  the reflection off the river one blue-grey water to the horizon, with no water the band gone. THE CAUSE: the calm water's reflection took
  every surface its rising ray passed behind within 2 m + 2 % of the distance (52 m at 2.5 km) as its hit — the far river mirrored the savanna
  seen from above. A listed river's water is held whole only at the 16 m level's own rung (the 51 m trunk: rung 4 whole, rung 5 a share of
  191/255, rung 6 96, from rung 7 none — the 128 m law's carve holds it as a narrower river), so the far river is the tint, as designed.
- **CURED (B352):** a hit only where the ray crosses a drawn surface between two steps; the bench-only switches kept (`VD_BENCH_WET=off`,
  `VD_BENCH_NARROW=off`, the surface bench bits 16777216 and 33554432) and the reader's probes (`stand_ground`: `VD_STAND_L1_ONLY`,
  `VD_STAND_COUNT`, `VD_STAND_LIST_PROBE`).


### 16.2 The 128 m solve's speed and convergence (B353–B354)

- **PROFILED** (macOS `sample` on `river_list --l1`, two tiles): the law's tile 46 s at the savanna, 35 s at the gully (today's 26 / 23 s);
  the erosion rounds ~19 / ~14 s in both; the law's own extra in bisections of fenced exp/ln/powf — Lamb & Venditti's bed (two 44-step
  bisections, up to 12 times a link) on the flat, the mean flow's friction slope (a 24-step bisection over three powers) on the mountain,
  the carve's cells. Hoisting the constants and keeping a gravel link's bed: the same bytes (digests equal), no gain.
- **THE ROUNDS NEVER SETTLED** (a trace of each round's largest node move, `l1::trace_rounds`): every tile at the 180-round bound — the
  gully's ~25 mountain nodes swinging 200–650 m a round, the savanna's node 52 260 ↔ 450 m, the plain unsettled. Diagnosed by bench
  switches (`l1::set_rounds_bench`): the drainage frozen keeps the cycle; a quarter step keeps it; the ROCK READ AT EACH POINT'S LAST
  HEIGHT frozen settles every tile (the gully at 170, the savanna at 76, a tile 26 → 12 s). Beds thinner than the level's vertical
  resolution averaged (B262/B203) do not settle them: the swings cross thick soft-over-hard contacts (no fixed point, B231).
- **THE CURE (B354, FINE_VERSION 20):** B231's CONTACT RULE inside the least-height walk on the column the level resolves — runs of
  stretches thinner than tan 35° × the cell (89.6 m at 128 m) one layer of their thickness-weighted harmonic mean
  (`rock::PointColumn::resolved_layers`), each point reached from a height walking its layers up to the first whose slope lands it inside
  it, at the contact where a softer layer's slope falls under its base (`l1::contact_height`). MEASURED: the savanna settles in 6 rounds
  (4 s), the plain in 14 (5 s), the gully in 162 (26 s; the rest its drainage still capturing). `VD_BENCH_ROUNDS=64` (bench) turns it off.
- **THE LAW'S NUMERICS (B354):** the bisections replaced by a bracketed root finder in logarithms (`hydraulics::rising_root`, the Illinois
  method): the friction slope within 4·10⁻⁶ of its bisection; D90 (`motion_bound`, rising: one crossing) and D10 (`wash_bound`) checked
  against dense scans of the law's words. D10's balance is NOT monotone (under Re 27.3 it rises as d^0.2 to a peak, falls as d^−1.3,
  then rises): the bisection took whichever crossing its path met — D10 is now the wash load's bound, the FIRST crossing from the fine
  end (the peak and the Re 27.3 grain in closed form), which keeps Lamb & Venditti's gravel-to-sand jump near 0.1 m/s on Earth (the
  last crossing did not: 2.4 mm at 0.06 m/s).
- **THE WATER'S SURFACE'S STAGE (B354):** `surface_up`'s 24-step bisection on the stage (each step a friction slope, itself a root:
  ~250 resistance readings a link) by the same root finder to a micrometre; the friction slope to 10⁻⁷ in its logarithm.
- **THE TILES AFTER BOTH CURES** (the law's 128 m tile, `river_list --l1`): the gully 35 → 29 s (its rounds 162, the drainage's captures),
  the savanna 46 → 9 s, the plain ~23 s and the law → 12 s; the precompute estimated ~1 day against ~3. A pre-existing test pin moved
  (`the_wet_moon_tile_with_the_most_land_solves_end_to_end`: the tile its rule picks from the moon's 8 km world, (NegX, 7, 2) → (NegX,
  6, 0) since generator 30; its 128 m rounds within their bound with the contact rule).
- **THE CONTACT RULE'S RELIEF (B354, measured on the stands' renders, 2026-12-04):** the savanna's layered hills come DOWN — the
  savanna's 128 m tile (NegZ 88, 99), each node's highest point: the old rule's unsettled rounds 917 / 888 m on its two hill nodes, the
  rock read frozen at round 60 (settled, 76 rounds) 729 / 768 m, the contact rule (settled, 6 rounds) 461 / 443 m; with every stretch its
  own layer (no thin-bed reading, bench 128) the same 461 / 443 m — the walk itself, not the averaging. Every point stands at the
  LOWEST height its own rock agrees with (a point the old rule or a frozen read kept on a hard bed's slope stood in the soft bed over
  it). The node means hold as well under all three (rms 13–18 m), so the plain round the hills rises ~5 m (the walker's eye 2.3 m
  under the new ground, the glint and side stands 5.0 m lower over it). In the gully the contact rule and the frozen read agree within
  a few per cent at every percentile (−26 / 1 775 / 3 493 / 4 692 / 5 564 m against −22 / 1 771 / 3 481 / 4 789 / 5 780 m): the
  mountains keep their form. The savanna's trunk takes another course (the lake grown by the risen plain, its outlet moved).
- **THE CARVE'S REACH (FINE_VERSION 21, 2026-12-04):** on version 20 the shard's four solve threads hung for 2½ hours in
  `carve::carve_cell` (sampled; the stack named by a symbol build at the same code) — every raster cell walked the WIDEST channel's ring
  from its triangle, and a list's scan made each walk quadratic: the savanna's lake grew over the plain's 5 m, the 8 km world's trunk
  (46 700 km², a formative 3 960 m³/s) entered its backwater on the coarser level's slope (3.75·10⁻⁶), its bed silt (6.9 µm; the old
  bisection reached the same floor there) and Parker's sand relation, extrapolated, made it 2.08 km wide — a ring of 67 steps,
  ~14 000 points a cell. Upstream the same trunk is 815–840 m wide on fine sand (0.063 mm, 1.6·10⁻⁵). CURED: each channel point reaches
  only its own half width in cells and two steps (`carve::reaches`, the old ring's rule per channel), a point's readers one list; the
  hung tiles 9 s and 8 s (each ~hours), a tile of narrow channels unchanged in its water (the walker's: 3 735 / 17 323 cells). Whether a
  2 km silt channel is believable is the owner's look (the lower Yellow River's braided channel is 1–3 km).
