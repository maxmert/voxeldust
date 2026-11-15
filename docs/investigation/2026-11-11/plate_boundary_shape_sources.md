# The plate boundaries' shape: why Earth's are not straight, and what the first land can take by law (B233, B236)

A read-only study, 2026-11-11. No code was edited, built or run. It answers why the stored ground shows long straight coasts
and straight province edges from orbit (`orbit5.png` in the session's render shots), what the literature says about the
shape of real plate boundaries and margins, which parts the static first land can apply by law on both hosts (SL10, T9,
B23, B38), what each one moves, and what it costs. It builds on `docs/investigation/2026-10-06/platform_margin_research.md`
§5 (the boundary-shape question, cited as "the 10-06 study") and does not repeat it.

**Marks.** [S] read at source (for a paper: its abstract read at a record page, so the claim is the abstract's); [2]
secondary (a search index, a citing paper, or another study's restatement, named); [M] from memory, not read this session;
[A] my arithmetic or code reading; ESTIMATE = not measured.

---

## 0. The answer in brief

1. **Three things make today's lines straight, and one of them is a defect** [A]. (a) Every boundary is the bisector plane
   of two sites, so it is a great-circle arc. (b) **A defect:** `boundary_of` measures to the bisector of the node's
   SECOND-NEAREST SITE, which is not always the nearest edge of its cell. The "other plate", the kind, the rate and the
   distance therefore switch along the great circle where two neighbour sites are equidistant. That switch line runs straight
   into the plate from each triple junction and makes the rectangular notches in the render. (c) The coast sits on the
   margin's ramp (~3.7°). There the older landscape's 131 m relief moves a contour only ~2 km sideways, so the coast copies
   the boundary.
2. **Earth's boundaries are curved or segmented by laws the game can read.** Plates move as rigid rotations (Euler; Morgan
   1968), so a boundary's kind and rate change along it. Ridges break into segments at right angles to the motion, offset by
   transforms on small circles. Their spacing grows with spreading rate, **W/v = 6.28 Myr** (Sandwell 1986 [S]). Trenches
   form arcs (Frank 1968, Schellart 2007, Mahadevan 2010), but no closed-form arc law was found. Rifts are oblique as a rule
   (Brune 2018 [2]), and rifted margins keep the rift's zigzag (Thomas 2006 [2]). Mature transforms are SMOOTH (Wesnousky
   1988 [2]).
3. **Coasts are fractal because a coast is a CONTOUR of the relief.** A Gaussian surface with Hurst exponent H has contours
   of dimension (3 − H)/2 (Kondev & Henley 1995 [2]). The game's own spectrum (β 2.09 → H 0.545) gives **1.23**. Earth's
   measured coasts lie at 1.02–1.25 (Mandelbrot 1967 [2]). The relief wiggles the coast only where the regional slope is
   small. On a 0.1° shelf it does so below ~50 km; on today's 3.7° ramp only below ~17 m [A]. Above ~50 km, Earth's coasts
   follow their margins' segments and arcs.
4. **Recommended, by law, no new draw beyond identity choices:** G1 rigid rotations read from the drifts already drawn;
   G2 the nearest real edge (cures the defect); G3 the kind read continuously along the boundary; G4 the ridge–transform
   staircase at Sandwell's spacing, which the rifted margins inherit; G6 the coast as the relief's contour, on the shelves
   that law 4 and the sag already build. **G5, the arcs, has no law in hand**: a named scatter of Earth's measured radii is
   the interim, or wait for the full texts. **REFUSED:** a noise warp of the boundary (Cortial 2019's practice): no source,
   and mature boundaries are smooth.
5. **Nothing new crosses a realm boundary** (no SL6 ask). Everything is a function of the seed and the charter, inside
   `vd-terrain` under the fence (`Gf::acos` exists). The client can even compute the boundary distance `d_b` from the
   ≤ 114-edge table, which helps B232 Q4.
6. **Price, ESTIMATE:** ~1.5–2.5 weeks (research 1–2 d, build in the land and its copy 3–5 d, two bench rounds on the home
   planet and the desert world). +20–40 s a body's first land. It joins GENERATOR 30 only if benched and passing by S1
   (B232 Q8). Otherwise it waits for the next world move.

## 1. What the first land draws today (code reading [A])

- `land.rs:375` `draw_plates`: per plate a site, a tangent drift at the site (speed share in [0, 1)), an affinity offset in
  ±0.5, an age share, a crust scatter. `land.rs:405–451` `boundary_of`: the nearest and second-nearest sites by a scan;
  `sine = |d·normalise(s₂ − s₁)|` (`:430`, `:444`), the distance to the **bisector plane of those two sites**. `v = drift₂ −
  drift₁` (`:431`) takes two tangent vectors at two DIFFERENT sites: not the relative velocity at the boundary, and one
  constant per pair, so a whole boundary has one kind and one rate. The kind is a yes/no test at `TRANSFORM_SHARE` (`:434`).
- `land.rs:1413–1433` (the `terms` closure). On the higher column's side, the crust share and scatter ramp from the other
  plate's values over `margin_width_m`. On the home planet that is rifted ~42 km, transform 50 km and Andean ~94 km [A, from
  the constants]. The plate offset jumps by up to 1.0 across the edge, so the continent–ocean step sits on the boundary.
- `land.rs:1505–1545` the uplift; `belts.rs:321–420` the wedge (`dist_m = radius·sine`, pro/retro side by the drifts, one
  level a pair); `belts.rs:331` Parsons' clock (the ridge nodes); `craters.rs:328` (`boundary_m`); `solve.rs:946`
  `erosion_starts` (by plate). Every one reads the same straight bisector and the same per-pair constants.
  `crates/bins/src/land_copy.rs:269–606` mirrors all of it.
- **The second-order seam, item 0.1(b).** Take a point in cell i. Its second-nearest site is j, but its nearest EDGE can be
  i–k. On the plane, the distance to bisector ij is `(d_j² − d_i²)/(2|s_i s_j|)`, so a far-away j can still win. The land
  then ignores the edge it actually stands beside and switches along the j–k bisector, a great circle. Even where the edge
  is right, the distance is measured to the plane's extension past the triple junction, not to the edge segment.
  **To measure in the bench:** the count of nodes whose nearest true edge is not the one `boundary_of` reports.
- **Why the coast copies the boundary.** A contour moves sideways by `δx(ℓ) ≈ σ(ℓ)/S`. Here σ(ℓ) = 131 m·(ℓ/110 km)^0.545
  (the older landscape) and S is the regional slope across the coast. On the margin ramp (S ≈ tan 3.7° = 0.065),
  δx(110 km) ≈ 2 km, and the contour turns fractal (σ = S·ℓ) only below ~17 m. On a mud shelf of 0.1° (Patruno et al.
  2015: 0.01–0.38° [S, via `shelf_deposit_sources.md`]), the crossover is ~50 km [A].
- **What the render shows.** A ~3 000 km straight east coast and straight grey/pink province edges with right-angle notches.
  A dotted line on a great circle in the left ocean is probably a ridge or arc crest breaking the sea; NOT CHECKED.

## 2. Why Earth's boundaries are not straight

**2.1 Rigid rotation.** Each plate turns about its own pole, so the relative velocity at a boundary point p is
`Δv(p) = (ω_j − ω_i) × p`. Its size grows with the angle from the relative pole, and its direction turns along the boundary.
Transforms lie on small circles about that pole (McKenzie & Parker 1967; Morgan 1968 [2, 10-06 study]). One boundary
therefore changes kind along its length: Pacific–North America runs as spreading, then transform, then subduction, then
transform again [M].

**2.2 Ridges.**
- **Orthogonality.** The near-orthogonal ridge–transform pattern is argued as minimum resistance to spreading (Lachenbruch
  & Thompson 1972, EPSL 15:116 [2]). It forms in freezing wax (Oldenburg & Brune 1972 [2]), but their 1975 wax tests
  contradict the minimum-energy hypothesis itself [2]. Transforms grow from a spreading instability (Gerya 2010 [2]).
  Exceptions exist: Charlie-Gibbs is 40° off orthogonal [2].
- **The spacing law.** Sandwell 1986 (JGR 91(B6):6405, doi:10.1029/JB091iB06p06405 [S]) mapped five ridges (MAR, EPR, Chile
  Rise, Pacific–Antarctic, SE Indian). Transform spacing grows linearly with spreading rate, **W/v = 6.28 Myr**, with an
  observed maximum of 10 Myr. A cooling strip with free edges explains it: a transform is a thermal-contraction crack. Past
  W/v ≈ 100 Myr the stresses would exceed the strength. **OPEN:** whether v is the full or the half rate (the abstract does
  not say): at 50 mm/yr, W = 314 km (full) or 157 km (half). Transform LENGTH is poorly tied to rate (Ren et al. 2022 [2]).
- **The hierarchy.** Macdonald, Scheirer & Carbotte 1991 (Science 253:986 [2]): long segments lengthen at their neighbours'
  expense. On the EPR at 8–18° N the mean segment lengths are 360 / 140 / 52 / 13 km for orders 1–4 [2, a Macdonald-group
  paper not identified].
- **Ultraslow ridges.** Below a full rate of ~12 mm/yr (traits up to ~20 mm/yr) there are no transforms. Magmatic and
  amagmatic segments link at any angle to the spreading direction (Dick, Lin & Schouten 2003, Nature 426:405 [2]).
- **Oblique ridges** stay continuous only under a high magmatic overpressure (Reykjanes; Abelson & Agnon 1997 [2]).
- **A correction to the brief.** Abercrombie & Ekström 2001 (Nature 410:74 [2]) is about earthquake slip on the Romanche and
  Chain transforms, not segmentation by spreading rate. The rate law is Sandwell's.

**2.3 Subduction arcs.**
- Frank 1968 predicts an angular radius of half the dip. Earth's data refute it (Tovish & Schubert 1978, 28 segments: slow
  convergence < 5 cm/yr gives radii < 10°, faster gives 10° to > 90°) [2, 10-06 study].
- Slab width W controls curvature and retreat (Schellart et al. 2007, Nature 446:308 [2]). Narrow slabs retreat fast and
  curve; ~2 000–3 000 km slabs are nearly straight; slabs ≥ 4 000 km stay fixed at the centre (10-06 study's reading). These
  are numerical results, with no closed form found.
- Mahadevan, Bendick & Liang 2010 (Tectonics 29, TC6002 [S]): free subduction makes arc-shaped dimpled segments by the
  edge-buckling of thin spherical shells (bending against stretching), and forced subduction makes straight segments. "The
  shape of the Earth itself" sets the length scales. **The formula was not found.** The shell's own bending length √(R·h)
  is a textbook guess [M], not their law.
- Island arcs bulge toward the subducting plate. An arc ends at a slab tear or a STEP fault (Govers & Wortel 2005 [M]).

**2.4 Rifted margins.**
- Rifting is oblique as a rule: since 230 Ma the mean obliquity is 34° ± 24°, and over 70 % of rift segments exceed 20°
  (Brune, Williams & Müller 2018, Solid Earth 9:1187 [2]).
- Border faults over 75 km long occur where T_e > 25 km: "the elastic lithosphere determines the length, width and style of
  faults" (Ebinger et al. 1999, Phil Trans A 357:741 [2]). This is a qualitative scaling, not a closed law.
- A margin keeps its rift's zigzag of segments and transforms. The Appalachian–Ouachita salients and recesses copy the
  Iapetan margin's promontories (Thomas 2006, GSA Today 16(2):4 [2, framing]; the sizes [M]).
- Transform margins have ~50 km necking (Mercier de Lépinay 2016, in the 10-06 study).

**2.5 Collision sutures.** A suture inherits both margins' shapes: promontories collide first and make the syntaxes and
oroclines [M]. An indenter bends the front into an arc; the Himalaya is a small circle of radius 1 696 ± 55 km (Bendick &
Bilham 2001 [2, 10-06 study]). There is one case and no law.

**2.6 Mature transforms are smooth.** The number of step-overs per km falls smoothly with cumulative offset (Wesnousky 1988,
Nature 335:340 [2]; Stirling, Wesnousky & Shimazaki 1996, GJI 124:833, global [2]). A plate boundary with hundreds of km of
slip is a smooth trace, so roughening the boundary itself would be wrong.

**2.7 Coasts.** Measured: D = 1.25 for the west coast of Britain, 1.02 for South Africa (Mandelbrot 1967, from Richardson's
data [2]; Australia 1.13 unverified). A contour of a Gaussian surface has D = (3 − H)/2 (Kondev & Henley 1995 [2, as
restated by later papers]). Wave erosion damped by the coast's own irregularity settles at D ≈ 4/3 (Sapoval, Baldassarri &
Gabrielli 2004 [2]), a process law for law 4's waves, later.

## 3. What the first land can apply by law

| Item | The law | What it reads | What it draws (T9) | Status |
|---|---|---|---|---|
| **G1** rigid rotations | Euler; McKenzie & Parker 1967; Morgan 1968 | the drift already drawn: `ω_i = s_i × v_i`, the least rotation that gives the drift at the site (a stated reading; a spin about the site would be a new identity draw) | nothing new | exact law |
| **G2** the nearest real edge | geometry: the spherical Voronoi vertices (circumcentres of site triples; ≤ 2n − 4 vertices, ≤ 3n − 6 edges, n ≤ 40) | the sites | nothing | **defect cure** |
| **G3** the kind continuous | the normal and shear shares of `Δv(p)` at each point; the profiles and `margin_width_m` blended by the normal share | G1 | nothing | the B61 pattern |
| **G4** ridge–transform staircase | Morgan's geometry plus Sandwell's spacing `W = 6.28 Myr · v_local`; no transforms below Dick et al.'s rate | G1, the drift speed (`PLATE_SPEED_PER_SHARE_MM_YR`) | where along the ridge each offset sits (an identity choice); W a named scatter around the computed mean, sized by Sandwell's observed spread | law + calibration |
| **G5** convergent arcs | a small circle through the convergent stretch's two ends, bulging toward the incoming plate | G1, the stretch length | the radius: **no law**; interim a named scatter of Earth's measured radii by convergence rate | **open** |
| **G6** coast as a contour | Kondev–Henley; the shelf prism | the older landscape (already lawful); law 4's delta fronts and laws 1–2 (B224, queued for GENERATOR 30) | nothing | measure |
| refused | a noise warp of the bisector (Cortial et al. 2019) | | an unsourced scatter | B38 item 4; contradicts 2.6 |

**How G2–G5 fit together.**
- **Pieces of an edge.** Each Voronoi edge (pair i–j, its two triple junctions fixed) becomes a curve of pieces: divergent
  stretches as ridge segments ⊥ Δv with transforms on small circles of the relative pole; convergent stretches as an arc;
  transform stretches as one small circle. The pieces meet where G3's normal share changes sign. Each piece's distance has a
  closed form: the great-circle distance to a segment, or `R·|acos(p·ê) − θ₀|` for a small circle.
- **The partition holds** because each curve keeps its junctions. If an arc's radius is under half its chord, no circle
  passes through both ends. Then the arc ends early at a slab edge and the rest becomes a transform (Govers & Wortel [M]).
  That is a geometric outcome, not a clamp.
- **No step along the medial axis.** Where two edges are equally near, each edge's profile is read with its own distance
  and the profiles are combined (the crust ramp as the least of the edges' ramps). There is then no step where the nearest
  edge changes; a crease remains, to be measured.
- **The rifted margins inherit G4.** A rifted continental margin is the fossil of its rift, so the continent's ramp follows
  the staircase: promontories at the segments, embayments at the transforms. At the game's speeds W is ~150–630 km, i.e.
  18–77 nodes, visible from orbit. The second order (border faults of 50–100 km, by T_e) waits: it barely resolves at
  8 km, and the fine levels hold no plate geometry.
- **Collisions** take G5's arc on the suture. With no prior ocean on a static first land, there is no inherited margin.
- **G6 is what makes the small scales fractal.** G1–G5 shape the coast above ~50–100 km. Below that, the coast is the
  relief's own contour once the shoreline stands on a low shelf or coastal plain. The rias of the left continent in the
  render show the solve already does this wherever the slope is low.

**The binding rules.** SL10: one function of seed and charter in `vd-terrain`, fenced `Gf` (`sqrt`, `acos`). SL6: nothing
new crosses. SL5: one world. T9: G1, G2, G3 and G6 draw nothing; G4 draws positions (identity) and a named scatter around a
law; G5's interim is a named scatter for an unrecoverable history (the slab's rollback), MARKED as B41 allows. B23/B38: no
caps; the arc that ends early is geometry. B233: every new line follows the plates' motion and the relief, never the lattice.

## 4. Knock-on effects

1. **The margins by kind** (`margin_width_m`, the `terms` ramp): read per point by G3. Andean, transform and rifted widths
   alternate along one boundary, as the equatorial Atlantic's margins do [M]. The `TRANSFORM_SHARE` yes/no test retires;
   with kinds varying along a boundary it would draw a step across it.
2. **The belts' wedge** (`belts.rs`): `dist_m` becomes the distance to the curved edge. `v_n` varies along strike, so the
   influx falls toward the relative pole and the belts taper. The pro/retro side comes from the local `Δv`, and the plateau
   level stays one a pair. The fold axes (`φ = d_b/λ`, the world-move design §4) then curve with the arc into oroclines,
   and G2 removes their stepped axes, which is B232 Q4's worry.
3. **Parsons' clock** (`belts.rs:331`) counts the ridge segments only, at the local opening rate. The plates' turnover and
   every belt window move.
4. **The freeboard factor, the sea level, the land share, the provinces**, the craters' clock (`boundary_m`) and
   `erosion_starts` are solved again with no structural change; the readings move. The S0 column reads the new land.
5. **Every first solve again.** Generator 30's pins, the convergence gate with twins (B39, B56) and the fine tiles (the
   advance calculation, 26–53 h) are all due. **No extra cost if it joins generator 30's move**; a full extra move if not.
6. **The bench mirror** (`land_copy.rs`) gets the same switch, and `coast_bench`/`plate_dump` get the readings in §6. The
   moon is a stagnant lid and is unaffected, so the second plate body is the desert world `Planet(17782101822166660494)`
   (B36 item 9).

## 5. Price (ESTIMATE)

| Step | Cost |
|---|---|
| Research to close G4's v and G5's law: Sandwell's full text (full or half rate, the spread); Mahadevan 2010 and Schellart 2007 full texts; Tovish & Schubert's 28 radii; Thomas 2006's promontory sizes | 1–2 days, read-only |
| Build in `land.rs` + `land_copy.rs`: the edge table (≤ 114 edges), G1–G4, the G5 interim, unit tests (HR5 owed) | 3–5 days |
| Runtime: the edge table is microseconds. Per sub-cell, a few more distances near the boundaries (≤ the widest profile, ~500 km). Today's land-and-belts evaluation is ~70 s (world-move design §2) | +20–40 s a body |
| Bench: two rounds × (home ~2.2 h, 25 GB, one solve at a time; then the desert world) with the readings and renders | 2–3 days of machine time |
| Total | **~1.5–2.5 weeks.** It fits GENERATOR 30 only if started beside S0 and passing by S1 |

## 6. Readings that can falsify it (the bench, before any look)

1. The share of the boundary coastline on exact great circles. Today ~100 % along the boundaries (10-06 study §5.2).
2. The longest straight coast run. Today ~3 000 km in the render.
3. The coasts' divider dimension (Richardson's method) at 16–1 000 km, read against Earth's 1.02–1.25 and the spectrum's
   1.23. These are readings, never targets (B23).
4. The angle between each boundary piece and `Δv`: ridges near 90°, transforms near 0°. Today the histogram is flat. On
   continental divergent stretches, the mean trace's obliquity against Brune's 34° ± 24°.
5. The count of nodes where the second-nearest site's bisector is not the nearest edge (G2's defect), and the number of
   steps of the margin ramp across the medial axes.
6. Renders from orbit, at 60 km and at 10 km at the same stands (B233): no straight coast, no straight kind edge, no notch.
7. The convergence gate (414/828 passes with twins), since the routing on the new ground may move the plates' means.

## 7. Open questions for the owner

1. **Q1 — Rigid rotations (G1) and the kind read continuously (G3)?** The drift already drawn is read as a rotation, so the
   kind and the rate change along each boundary, and the yes/no transform test retires. **Recommended: yes.** It is the exact
   law, the rest stands on it, and no new number is drawn.
2. **Q2 — Cure the second-order seam (G2) whatever else is chosen?** **Recommended: yes.** It is a geometry defect under
   B233 (the notches), cured with no new law. It also cures the fold axes' steps (B232 Q4).
3. **Q3 — Ridges and rifted margins by Morgan's staircase at Sandwell's spacing (G4)?** The offsets' positions would be the
   seed's identity choice, with W a named scatter around 6.28 Myr × v. **Recommended: yes, benched first.** Before that, read
   at source whether v is the full or the half rate.
4. **Q4 — Convergent arcs (G5)?** No closed-form law was found. (a) Read Mahadevan 2010 and Schellart 2007 in full first;
   (b) as the interim, a named scatter of Earth's measured arc radii by convergence rate (Tovish & Schubert's 28 segments),
   MARKED; (c) keep the arcs straight. **Recommended: (a) now (1–2 days), then (b) if no law is found.**
5. **Q5 — No noise warp on the boundary?** **Recommended: refuse it.** It has no source, and mature boundaries are smooth
   (Wesnousky; Stirling et al.). Below ~50–100 km the coast's wiggle comes from the relief's contour on the shelves that
   law 4 and the sag build; measure the coasts' dimension after laws 1–4 (§6.3) before adding anything.
6. **Q6 — Rift segments of the second order (border faults 50–100 km, by T_e; Ebinger 1999)?** **Recommended: not now.**
   It is a qualitative scaling with no closed law, and at 8 km it barely resolves.
7. **Q7 — The world move.** **Recommended: G1–G4 join GENERATOR 30 only if benched and passing by S1 (B232 Q8), with G5's
   interim only on the owner's word.** Otherwise they are registered for the next world move, and generator 30 is not
   delayed.

## 8. References

- **[S], abstract at a record page:** Sandwell 1986, JGR 91(B6) 6405–6417, doi:10.1029/JB091iB06p06405; Mahadevan, Bendick &
  Liang 2010, Tectonics 29 TC6002, doi:10.1029/2010TC002720; Patruno et al. 2015 (via `2026-11-10/shelf_deposit_sources.md`).
- **[2]:** Abelson & Agnon 1997, EPSL 148:405; Abercrombie & Ekström 2001, Nature 410:74, doi:10.1038/35065064; Brune,
  Williams & Müller 2018, Solid Earth 9:1187, doi:10.5194/se-9-1187-2018; Dick, Lin & Schouten 2003, Nature 426:405,
  doi:10.1038/nature02128; Ebinger, Jackson, Foster & Hayward 1999, Phil Trans A 357:741; Kondev & Henley 1995, PRL 74
  (formula as restated by later papers); Lachenbruch & Thompson 1972, EPSL 15:116; Macdonald, Scheirer & Carbotte 1991,
  Science 253:986; Mandelbrot 1967, Science 156:636; Oldenburg & Brune 1972, 1975; Ren et al. 2022; Sapoval, Baldassarri &
  Gabrielli 2004, PRL 93:098501; Schellart et al. 2007, Nature 446:308; Stirling, Wesnousky & Shimazaki 1996, GJI 124:833;
  Thomas 2006, GSA Today 16(2):4; Wesnousky 1988, Nature 335:340.
- **[M]:** Fitch 1972 / McCaffrey 1992 (slip partitioning); Govers & Wortel 2005 (STEP faults); Tapponnier et al. 1982
  (indentation).
- **In the 10-06 study (not repeated):** McKenzie & Parker 1967; Morgan 1968; Frank 1968; Tovish & Schubert 1978; Gerya 2010;
  Bendick & Bilham 2001; Mercier de Lépinay et al. 2016; Mallard et al. 2016; Bird 2003; Cortial et al. 2019; Gagnon et al. 2006.
