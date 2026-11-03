# The fine level on every body: one machinery, one granularity (ruling B178 item 11) — DRAFT, revision 1

Written 2026-11-03 on branch `perf` at `15024ca` for ruling B178 item 11 (`docs/design/owner_decisions_2026-09-22_believability.md`).
A design only: no code, no build, no test, no cluster, no store opened. Not yet reviewed.

**The owner's words.** *"I thought that we built very generic mechanisms that can be applied to all planets. So according to
the ground laws when someone approaches the planet or moon, it resolves based on the seed and laws, but the granularity of
the solve should be the same (believable) while physics and laws will give different results — like no atmosphere, rocks
only, etc."* Ruled: the 128 m and 16 m levels solve on every planet and moon as the eye approaches; the gate on a sea is a
DEFECT; how the fine laws read a body without water is designed first, then built before the surface laws are judged on
the desert world and a moon.

**Labels.** `path:line` = read in the code on 2026-11-03. STATED = a source or a ruling states it. MEASURED = a run of this
project measured it (the ruling or status line named). ARITH = arithmetic on stated numbers. ESTIMATE = this design's guess,
with its reason. UNMEASURED = nobody printed it; §5 names the bench that does. UNVERIFIED = a source not opened in this session.

---

## 0. The recommendation in one page

1. **What the gate tests.** `fine::read::applies(sea_m)` is `sea_m != DRY_M` (`crates/terrain/src/fine/read.rs:110-112`):
   whether the artifact's head states a sea level. The head states `DRY_M` exactly when the charter's water inventory is
   nought (`artifact.rs:266-269`), so the gate is the charter's water word in disguise, though its comment calls it "a law
   and never a flag" (`read.rs:105-108`). Eight readers apply it (§2.1). A SECOND gate stands behind it: the levels exist
   only where a macro node is a power of two of cells (`fine/level.rs`, `LevelGeom::of`; `fine/l1.rs:87-95`).
2. **What zero water does to today's law.** It does not diverge and it does not stay flat. The tree's water is nought, the
   code floors it at the smallest positive number (`l1.rs:434`, `:442`; `refine.rs:80-85` returns `f64::MAX`), so every
   slope is infinite and is cut to tan 35°: the ground becomes 35° cones rising from the outlets along the drainage tree,
   tens of kilometres high over a 96 km domain (ARITH: 0.70 × a 48 km path is 33.6 km), whatever the rise. The rise no
   longer moves any slope, so B80's solve for each node's rise has no solution and each node's mean cannot meet its row.
   The code takes the singular limit `Q → 0⁺` at a fixed rise. That is a different problem from `Q = 0`, which is the law's
   own case (§2.3).
3. **The cure is a generic law, not a branch.** At `Q = 0` the joint law erodes nothing, so its only steady state has no rise
   to balance and every surface is stationary. A point that no water reaches keeps its start ground, held under the
   threshold slope (§3.2). A wet body's points read rain (a zero-rain point there is UNMEASURED, §2.3), so the wet bodies do not move (§3.7; gate G-WET-SAME, §5).
4. **What remains on a dry body** by published laws already in the generator, continued below the 8 km floor:
   - impacts: the same Neukum production, the −2 slope, the saturation, the air's screening, the retention and Pike's shapes
     with the 1/g transition;
   - their degradation by diffusion where impacts garden the ground;
   - the threshold slope.

   Aeolian forms, volcanism and faults below 8 km stay OUT, as B178 Q9 ruled (§3.6).
5. **No SL6 ask.** Only finished tiles cross, as B81 Q3 approved (B85: the client never solves). The datum, the band and the
   level's geometry are computed on both hosts from words they already hold (§4.2).
6. **Versions.** FINE_VERSION 15 → 16 and L2_VERSION 7 → 8 (`fine/tile.rs:57`, `:68`). Unbuilt ground may move; built
   ground never moves (B81 Q8, F1).
7. **The bench** runs on three bodies: the home planet as the wet control, the home moon, and the desert world. It makes
   pictures from the side (B93) and measures against Moon, Mars and Earth data as readings only (B79 Q1). The owner's eight
   questions are in §6.

---

## 1. The binding rulings and laws, and how this design keeps each

| Rule or ruling | What it binds here | How the design keeps it |
|---|---|---|
| **B178 item 11** one machinery, one granularity | Every body gets the 128 m and 16 m levels | The gate and the datum's conflation go (§4.1); the same tile pipeline, levels, stitch, coder and reach rule serve every body |
| **B81 items 3–4** no seams; one tile machinery; "craters, dunes and the sea floor plug into the same machinery later" | The crater family | The crater family is a term of the same tile solve. Placement is a pure function of (seed, address); G-SEAM blocks the build |
| **HR4 / B23 item 3** fully generated, no branch on a body kind | The laws | Every term reads the body's own facts and vanishes by its own law: water nought means no river work, air means screening, rain means retention. No `if moon` |
| **T9 / B23 / B38** published laws, no caps, no knobs | Every constant | Each law is named with its calibration body (§3). The saturation cap and the threshold slope are limits that ARE laws (B23 item 1) |
| **B41** a place fixes only a constant the law cannot compute | κ (§3.5) | The Moon fixes the airless diffusivity only if no law computes it (Q3) |
| **B79 Q1** Earth as a measuring stick, never a target | The bench | Moon, Mars and Earth data stay outside the repo and are read beside the pictures. No constant is turned toward them |
| **B80 / B84 / B97** the joint law's steady state; the law alone; tan 35° at both levels | The wet bodies' form | Unchanged on every point that carries water. B97's removal of the creep from the 16 m law stands (the creep is not brought back) |
| **B84 item 2** G-MEAN at the switch | Rung hand-over | Measured per body (§5), including the craters' net volume (§3.4) |
| **B85 / B86 / B87 / B88** the shard ships finished tiles; final ground from the first frame; by distance; one path | Delivery | Unchanged; the moon's and the desert world's shards solve, store and ship as the home planet's does (SL3) |
| **B81 Q8 / F1** unbuilt ground may move; built ground never | Versioning | One bump (§4.3). The frozen patch is still owed by B99 step 5 and is registered |
| **SL3** a realm draws itself | Who solves | Each body's own shard |
| **SL5** one world | Bodies benched | THE world's home moon and desert world, never a variant |
| **SL6** ask before new data crosses | Crossings | None new (§4.2) |
| **SL10** one generator, two hosts, no drift | Bytes | One `vd-terrain` crate. The tiles cross finished. The same bytes on any core count (B64), with G-NO-DRIFT on the decoded tile |
| **B16 / W16 / B27** no flicker | Hand-over | The crater family sits inside the raster and its mean pyramid (rule M), so the far copies are its box means |
| **B93** judged from the side | Pictures | Side views on every stand (§5) |
| **B178 Q9** OUT until a law | Aeolian, volcanic ash, maturity clock, icy-moon gardening | Kept OUT and named; nothing stands in (§3.6) |
| **HR5 / B74 / B177** coverage at the base freeze, gates on the owner's word | New Tier-A code | 100 % at the freeze. No suite or gate runs without the owner's word |

---

## 2. What exists today (code-verified 2026-11-03)

### 2.1 The gate and its readers

- **The test.** `applies(sea_m) = sea_m != DRY_M` (`fine/read.rs:110-112`), with `DRY_M = i16::MIN` (`artifact.rs:163`). The
  head's sea is "`DRY_M` on a body with no water" (`artifact.rs:266-269`): it is set when the charter's `water_km3 > 0`
  (`solve.rs:3276`, `has_water`). The gate therefore reads the charter's water word.
- **Its readers (8):**
  - the shard's provider: `FineWork::new` returns `None` (`bins/src/fine_source.rs:471-473`);
  - the gateway's and the shard's needs: `fine_needs_of_head` (`artifact.rs:1504-1511`) and `fine_reach_least_of_head`
    (`artifact.rs:1407-1409`);
  - the band: `fine_law` is nought on a dry body (`body.rs:1460-1478`);
  - the client's book: `artifact_book.rs:208`, `:276`, `:454`;
  - the ladder's pace: `client-render/src/terrain.rs:3793`.
- **The second gate, geometry.** `FineWork::new` and `FineBook::new` need `LevelGeom::of` (`fine_source.rs:466-470`), and
  that needs a node of 2^k cells (`l1.rs:87-95`).
  - ARITH from the ladder snap (`seed/src/ladder.rs:70-76`: `N = q·2^(T−1)`) and the divisor rule (`macro_lattice.rs:74-110`):
    the node is exactly 8 192 = 2¹³ cells for radii from about 323 km (`T ≥ 14`) to about 10 346 km (`N = 62·2¹⁸`).
  - Outside that range it depends on `N`'s factors. Two examples: a 200 km body (`N` = 315 392 = 77·2¹²) gets a 7 168-cell node, 56 rung-7 cells, which do not nest (ARITH); B36 item 9's
    first pick had 19 456 m nodes.
  - The three bench bodies all nest: the moon at 354.6 km, the desert world at 7 393 km, the home planet at 6 342 km.
- **Today's ground below 8 km on a dry body** is the macro curve plus the placeholder noise octaves (ten octaves from 25 km
  down to 49 m, and the ridged band) times the roughness factor (the landforms design, its "What the code is today";
  `artifact.rs:2376-2400`). These are the "dunes" of B6. B79 Q4 keeps them until the owner's look.

### 2.2 Every sea and rain assumption in the fine solve

1. **The datum and the sea are one word.**
   - Every fine height is stored "over the sea": `FineBook.sea` (`read.rs:137`, `:919`), `metres_over_sea` (`l1.rs:129-132`),
     `domain_nodes` (`l1.rs:197-201`), `Waters` (`l1.rs:838-876`), `base_level(s)` (`l1.rs:1500`, `:1542`), `drowned_exits`
     (`l1.rs:1580`), the 16 m flow and domain (`l2.rs:113`, `:199`) and the far list (`far.rs`, 5 reads). That is 34 reads of
     `sea_m` in `fine/*.rs`.
   - On a dry body the datum would be −32 768 m. The macro solve already split the two (`MacroSolve::datum_z`,
     `solve.rs:2922-2930`: "the sea's level on a body with a sea, the ladder's datum on a dry body").
   - The generator-27 worker cure fixed the same conflation in the climate (status file 2026-10-17: 173 K on every node of a
     dry world with air).
2. **The sea's test reads the datum.** `outlet = base ≤ 0` (`l1.rs:300`), `held = z > 0` (`l1.rs:201`) and the first rise of
   land or sea (`l1.rs:279-282`) treat "under the datum" as "under the sea". The game rule's outlets drop the first
   (`standing_water_outlets`, `l1.rs:1436-1438`: `d.outlet[p] && d.base[p] > 0`), and `base_levels` rewrites the other two
   (`l1.rs:1540-1560`). Once the datum is split from the sea, the sea's test must read `Artifact::sea()`, an Option
   (`artifact.rs:2083-2086`).
3. **The rain term.** `Q = A·R`: each point's water is the Gaussian of its read nodes' rain class times its area
   (`l1.rs:287-299`), plus the 8 km rivers that enter at the rim (`l1.rs:343-352`).
   - The rain class 0 decodes to 0 mm (`decode_class`, `l1.rs:79-84`).
   - On a dry or airless body every row's rain is 0 (`climate.rs:57`, `:739`, `rains: has_air && water_km3 > 0`;
     `seasons/chain.rs:1326`), and the discharge rows are 0 (the dry tree, `lakes.rs:1739`).
4. **The base level.** It is already generic. Along the 8 km receiver chain the first standing water gives its level, and a
   chain that ends dry gives its pit's floor (`base_level`, `l1.rs:1493-1535`; dry ends as outlets in
   `standing_water_outlets`, `l1.rs:1468-1477`). So the sea where one stands and the closed basins' floors otherwise
   (Powell 1875, B94) are already in place.
5. **The rise solve.** The half step multiplies each held node's rise by `((row−b)/(mean−b))^(n/2)` and floors it at the
   smallest positive number (`l1.rs:495-506`). The settle law stops the rounds when no mean moves 5 m (`l1.rs:561-580`).
6. **The 16 m rate read-back.** It samples only links with `q > 0` (`l2.rs:135`). With none it falls back to the constant
   `U0_LAND` (`l2.rs:139-140`). The 16 m steady form cuts `river_slope` at tan 35° (`refine.rs:409-480`, `:80-86`).
7. **The water planes, lakes and far lakes.** These are empty on a body with no lake record. `bedrock_view` is the identity
   there (`l1.rs:1010-1049`).

### 2.3 What the joint law's steady state does at zero water

- **The law.** `E = K_lp·Q·S^n` with `K_lp = 2.2·10⁻⁹ m⁻²` and `n = 2.2` (Adams et al. 2020; `solve.rs:107-115`). The steady
  state is `E = U`, so `S = (U/(K_lp·Q))^(1/n)`, never steeper than tan 35° (`l1.rs:431-447`).
- **The code at Q = 0.** With `Q = 0` and the floor `tiny = 2.2·10⁻³⁰⁸`, the slope is at least about 8 500 in the logarithm
  form (`l1.rs:462`: `exp((ln U − ln(K·tiny))/n)`, ARITH with `ln U ≥ −708` and `ln(K·tiny) ≈ −728`), and it is always cut to 0.70. Each point then
  stands at its receiver plus 0.70 times its link (`l1.rs:469-480`). The drainage built from those heights is stable, so the
  settle law ends the rounds after one or two.
- **What the owner would see.** The heights are 0.70 times the flow-path length to the domain's exits, its dry ends, or the
  rim's lowest point (`l1.rs:355-371`). That is a field of 35° cones and ridges kilometres high, with node means far over
  their rows. The 16 m level adds the same saw-teeth below 128 m, up to about 45 m high (ARITH: 0.70 × 64 m), through B96's
  form.
- **Why the rise cannot fix it.** `U` no longer enters any slope, so the half step drives every rise to its floor without
  effect. B80's condition "each node's mean equals its row" then has no solution.
- **Well-posed or not.** Nothing diverges numerically: the floors keep every word finite. The answer is undefined in the
  law's own sense.
- **The two limits differ.** The code computes `lim_{Q→0⁺}` at a fixed `U > 0`: a body rising with no water, which only a
  threshold landscape can carry. The law at `Q = 0` says `E = 0` for every `S`, so `∂h/∂t = U` is stationary only at `U = 0`.
  With `U = 0` every surface is a steady state, and the threshold law (B23 item 1: the angle of repose is a law that stays)
  admits those under tan 35°.
- **The unique choice.** The one steady state that needs no information beyond the start is the start ground itself, the
  rows' Catmull-Rom curve (`l1.rs:216-224`, `sample_z`). The 8 km curve stands far under 35° (INFERENCE; the bench reads the
  steepest link), so the clip never touches it.
- **A latent case on wet bodies.** The same singular case exists on any point of a wet body whose read rain is nought.
  Whether the seasons' chain leaves such nodes is UNMEASURED (`seasons/chain.rs:1438` counts the wet ones).

### 2.4 What the 8 km solve already gives a dry or airless body

- **The home moon (airless, dry, a stagnant lid)**, from its full-solve test (`solve.rs:4481-4520`):
  - craters stamped, each in its own pass;
  - no rain, so no cut and no deposit;
  - no ice and no coast band;
  - one plate, so no belt and no reworking;
  - every routing drained from the six lowest nodes (`OUTLETS_WITHOUT_SEA`, `solve.rs:64`);
  - the peak law settled, and the talus run 8 times at the dry repose 0.70 (`solve.rs:147`);
  - no sea, coast or ice facies.
- **The craters**:
  - the production function (Neukum, Ivanov & Hartmann 2001), the slope −2 and the empirical saturation (5 % of Gault 1970's
    geometric, Hartmann 1984): `craters.rs:77-92`, `:166-186`;
  - the air's screening (`craters.rs:188-199`), retention by the plate clock and by denudation (`craters.rs:300-375`), and the
    formation age (`craters.rs:376-397`);
  - Pike 1977's shapes with the 1/g transition (`craters.rs:107-131`, `:226-306`);
  - an additive stamp in list order (`craters.rs:484-523`);
  - the floor is two nodes, 16 384 m (`craters.rs:104`, `:201-208`).
- **The desert world** `Planet(17782101822166660494)` (`bins/src/stands.rs:55`): 7 393 km, 12.65 m/s², 1.68 bar, 350 K, no
  water (B36 item 9). Its air runs the seasons' chain (temperature, wind) with no rain. "A dry world's ground does not read
  the climate" (status file 2026-10-17). Its plate count is UNVERIFIED (the elastic thickness law, `land.rs:314`).
- **The surface's regolith word** (Shoemaker & Morris 1970) is the surface design's N6, a substance and not a shape.

### 2.5 The three bench bodies

| Body | Radius, g | Air, water | Node | 128 m tiles | 16 m tiles | Screening floor | D_t (Pike, 1/g) |
|---|---|---|---|---|---|---|---|
| Home planet `Planet(4030111653607004909)` | 6 342 km, 9.818 m/s² | 101 409 Pa, 2.7·10⁹ km³ | 8 192 m, edge 1 216 | 138 624 | 8.87 M | 250 m | 2.47 km |
| Home moon | 354.6 km, 0.330 m/s² | none, none | 8 192 m, edge 68 | 486 | 27 744 | 0 | 73.6 km |
| Desert world | 7 393 km, 12.65 m/s² | 1.68 bar, none | 8 192 m, edge ≈ 1 408 | ≈ 185 856 | ≈ 11.9 M | 330 m | 1.92 km |

Sources: `home.rs:74`, `:89`, `:102-105`, `:121`; `craters.rs:188-199`, `:226-231`; B36 item 9. The tile counts are ARITH
(`⌈edge/8⌉²·6`, `edge²·6`). The desert world's edge is ARITH from its 11.9 M nodes.

---

## 3. The laws for any body at the fine level

### 3.1 The composition: one tile solve, terms that vanish by law

A tile of either level is solved in one fixed order, the same code on every body:

1. **F — the fluvial form.** The joint law's steady state as today (B80/B84/B97) on every point its tree brings water to.
   §3.2 gives the point that carries none.
2. **I — the impacts.** The crater family is stamped into the law's raster before the water map and the carve are made, so
   rivers and lakes read the cratered ground (§3.4).
3. **D — degradation.** Each crater's own profile is degraded by its age and relaxed to the threshold before it is stamped
   (§3.5).
4. **The finish as today:** the stitch (B85's corner rule), the mean pyramid (rule M) and the coder.

The 16 m level keeps B96's form: the drawn 128 m ground plus the finer-than-128 m part of its own F + I raster (the raster
less its 128 m box means, read back by the same Catmull-Rom). The big craters' 128 m part cancels in that operator, and their
crisp rims and the small craters remain. No family adds a term outside its own law. A body where a term's driver is nought
gets nothing from it: no water means F is the start ground, no impactor through the air means I is empty, no gardening
means D is the identity.

### 3.2 F at zero water: the start ground under the threshold (Q1)

**Rule.** A point whose tree water is nought does no fluvial work. It stands at its start ground (its `base`, the macro
curve), held under the threshold over its receiver: `h = min(base, h_receiver + tan 35° · link)`.

**Where it goes in the code.** `steady_pass`, `integrate` and `round_slopes` (`l1.rs:431-480`), and `refine::steady` with
`river_slope` (`refine.rs:80-86`, `:409-480`). The half step leaves such a node's rise unread. The rounds settle at round one,
since no mean moves.

**Why it is well-defined (§2.3).**
- `E = K·Q·S^n` vanishes at `Q = 0`, so the steady state needs `U = 0`, and then every surface is stationary.
- The threshold law selects those under `S_c`.
- The start ground is the member that needs no other information, and it is unique.
- No iteration is needed and no constant enters.

**Why not the creep instead.** The nonlinear creep (Roering, Kirchner & Dietrich 1999, WRR 35(3):853-870) would give a
finite, rise-dependent slope at zero water (`refine.rs:58-77`, the bench's `SoilLaw`). B97 removed it from the 16 m law after
it sank the ground into walls at a slow rate (MEASURED: 7.09 % of links over 63°). Its diffusivity is an Oregon constant with
no law for a lifeless body, and a steady creep landscape at an inverted rise draws tree-shaped domes that no dry body shows
(INFERENCE). It stays out.

**Example.** On the desert world's basin floor no point has water, so the 128 m ground is the rows' curve, and the crater
family alone gives it its form. On the home planet every point has rain, so nothing changes.

### 3.3 Base levels at the body's own sinks

These are already built (§2.2 item 4): the sea where one stands, a lake at its level, and otherwise the dry end's pit floor
(Powell 1875; B94, B115). On a dry body no point carries water, so no base level is read. The rule stays for a body with
water and dry basins.

### 3.4 I — the impacts below the macro floor

**The law** is the macro's own, continued below the macro floor, with each part unchanged:
- the production `N(>1 km) = a(e^{bT} − 1) + cT` (Neukum, Ivanov & Hartmann 2001, Space Sci. Rev. 96; the lunar samples);
- the slope −2 and the saturation at 5 % of geometric (Gault 1970; Hartmann 1984; a limit that is a law);
- the screening `250 m·(p/101 325 Pa)^0.55` (Earth, checked on Venus);
- the retention: the lesser of the age, the plate clock, and the time the denudation needs to take the crater's depth
  (Portenga & Bierman 2011, UNVERIFIED as noted in the code, `craters.rs:139-145`);
- Pike 1977's simple and complex shapes and the transition `15 km·(1.62/g)`;
- McGetchin et al. 1973's ejecta.

**The range.** From the larger of the screening floor and four cells of the level (512 m at 128 m, 64 m at 16 m, so a bowl
has samples across) up to the macro floor of 16 384 m.

**Placement by hash.** This is SL10, and it has no seam.
- Per size octave, a lattice of chart cells about the octave's diameter wide.
- Each cell's expected count is the density law at the retention of the node under it, times the cell's area. The count
  comes from `count_of` (the floor plus one unit draw), as the macro does it (`craters.rs:208-214`).
- Each crater's centre, size along the slope, and formation age (`formation_age_yr`) come from a hash of
  (seed, a new crater salt, octave, cell).
- A tile gathers every cell whose craters can reach its domain (centre within two radii). The stamp is a function of the 3-D
  chord, as `apply_craters` (`craters.rs:484-523`) does it, so it crosses face edges and cube corners with no chart rule.
- Two tiles agree on every shared crater by construction.

**The inputs on the shard.**
- The rows give each node's rain and province, which is enough for the denudation.
- The plate clock needs the land's crust, its boundary distance and the plates' drift, which the rows do not hold. The shard
  rebuilds that land once per world version from the seed and the solve words (the macro solve's own first step,
  `solve.rs:3274-3301`), at a cost that is UNMEASURED (Q5).
- Small craters are young on wet ground, so the fine family reads the final rows' rain (today's climate) and not the macro
  record's pre-climate. This is a stated choice.
- Nothing crosses.

**The macro craters' finer part (Q5).** A 16-60 km crater is two to seven nodes wide. The rows draw it as a smooth dimple.
- At the fine level each recorded macro crater adds its exact profile less its node-sampled curve, which is B96's
  "finer detail" applied to the macro's own stamp.
- On a body where the solve eroded it, the part is scaled by the share of the stamped depth its centre node still holds (the
  solve's erosion read back, as the 16 m rate is read back, `l2.rs:122-145`). On the moon that share is about one.
- The crater record is not stored. It is either recomputed on the shard (`crater_population`, `craters.rs:420-482`) or stored
  at the next generator change.

**Counts.**
- On the moon, saturated at 5 Gyr (`N(>D) = 0.077·D_km⁻²`, the module's test): about 1 260 craters at or over the range's
  lower bound in each tile at each level (4 295 km² at ≥ 512 m; 67 km² at ≥ 64 m). ARITH.
- They stamp about 0.18 of the area per octave, so 0.6 M profile evaluations a tile a level. ARITH.
- On the home planet's land the ground step design counted about 1 500 craters ≥ 1 km (DOC,
  `2026-10-02/ground_step_design.md` K9). That is a G-CRATER reading (B23).

**The mean.** Pike's bowl plus McGetchin's skirt is not volume-neutral: `πR²D(0.036 − 0.082)` per crater (ARITH from
`craters.rs:271-306`). On a saturated moon that lowers node means by about 90 m (ARITH, 64 m-16.4 km). That is far under a
pixel at the rows' switch (B84: 1 233 m is 0.15 px). G-MEAN reads it.

### 3.5 D — degradation and the threshold, per crater

**The law.** Topographic diffusion `∂h/∂t = κ∇²h`:
- Soderblom 1970 (JGR 75, UNVERIFIED);
- Fassett & Thomson 2014 (JGR Planets 119:2255-2271, doi:10.1002/2014JE004698): κ ≈ 5-5.5 m²/Myr for lunar mare craters of
  0.8-5 km over about 3 Gyr. The value is UNVERIFIED against the paper's table; the author's own slides give about 5 m²/Myr,
  and the ground step design's K9 used 5.5.

**Well-posed.**
- Linear diffusion is well-posed for every `κt ≥ 0`, with one solution and no new extremum.
- The axisymmetric form on a fixed radial grid is stepped under the explicit stability bound `Δt ≤ Δr²/(2κ)`, a limit that is
  a law (B23 item 1).
- A simple crater's profile is self-similar (`d/D` 0.2, `h/D` 0.036), so one table over `τ = κt/R²` (for example 64 rows ×
  256 radii, computed once in `Gf`) serves every simple crater on every body.
- Complex craters have small `τ` (R = 5 km: τ ≈ 10⁻³ at 5 Gyr, ARITH) and are stepped directly in a few steps.

**The threshold.** Then each profile is relaxed to tan 35° by the macro talus rule (half the excess down, `solve.rs:138-142`)
on the 1-D profile, conserving volume. Pike's fresh bowl stands at 43° at its rim (ARITH: `2(d+h)/R` = 0.944), and the
threshold is the law that trims it.

**κ by body.** An airless body is gardened by impacts. A body with air screens the small impactors that do the gardening.
Two laws are candidates (Q3, Q4):
- (i) Fassett & Thomson's measured κ, the Moon its calibration body;
- (ii) Minton et al. 2019 (Icarus 326:63-87): each crater degrades its surroundings by a degradation function `K_d ∝ r^ψ`
  calibrated so the Moon's equilibrium size distribution comes out (Apollo 15). This would read the body's own production
  and screening. Its equations are UNVERIFIED; the paper must be read before the bench.

**Reach.** On the moon, `√(2κt)` is 235 m over 5 Gyr (ARITH). A 64 m crater is gone in well under a Gyr (τ = 27 at the full
age); a 1 km crater reaches τ = 0.11 and a 2 km one τ = 0.028, mostly fresh. This is the lunar equilibrium's shape of the record, not a stand-in.

### 3.6 OUT, each named (B178 Q9 and the landforms design)

- Aeolian forms (sand seas, yardangs, deflation): the wind's distribution, the supply law and the integration time are all
  missing, and B148 found the means under the Shao & Lu threshold.
- Volcanic forms and ash: no vents.
- Faults, folds and scarps below 8 km: no law in the generator.
- Rays and optical maturity: look, not shape; B178 Q9 keeps "the airless maturity clock" out.
- Icy-moon gardening and its regolith (F46).
- Degradation under air until a law (Q4).

The desert world's fine ground is therefore its curve plus fresh craters of 330 m and up, held at the threshold. That is the
honest answer of the laws in hand, and the owner's look judges whether it is enough for now.

### 3.7 What each body gets

| | F (fluvial) | I (impacts) | D (degradation) | Change against today's drawn ground |
|---|---|---|---|---|
| Home planet | Today's law, every point wet | ≥ 250 m, kept only where the rain's denudation allows | κ under air (Q4) | Only where a kept crater stands (UNMEASURED count, §5) |
| Home moon | The start ground (no water) | ≥ 64 m, kept for 5 Gyr (one plate) | κ airless (Q3) | Noise octaves → curve + degraded craters at rungs 0-12 |
| Desert world | The start ground (no water) | ≥ 330 m, kept for the age (no rain; plate clock UNVERIFIED) | Q4 | Noise octaves → curve + fresh craters |

---

## 4. The cure of the gate

### 4.1 What changes (`vd-terrain` unless named)

1. **Delete `fine::read::applies`.** Its eight readers (§2.1) read the level's geometry only (`LevelGeom::of`). A body with a
   lattice whose node nests has both levels.
2. **The datum apart from the sea.**
   - Add one `Artifact::datum_m()`: the sea where one stands, else the ladder's datum 0, as `MacroSolve::datum_z`.
   - Every fine height is stored and read over it. That covers the 34 reads in `fine/*.rs`, `FineBook`'s, and the shard's
     band word (`fine_source.rs:475`, `:1441`).
   - The sea's tests (`l1.rs:201`, `:279-282`, `:300`; `Waters`) read `Artifact::sea()`.
   - On a wet body the datum is the sea, so the bytes are the same (G-WET-SAME, §5).
3. **The zero-water rule** (§3.2) in the 128 m and 16 m forms. The l2 rate fallback (`l2.rs:139-140`) is never read by a dry
   point.
4. **The crater family.** A new `fine/craters.rs` reuses `craters.rs`'s laws, adds the hashed placement, the gather, the 1-D
   degraded-and-relaxed table and the stamp, and feeds B96's 16 m form. The shard rebuilds the land for the plate clock
   (Q5).
5. **The band.** `fine_law` (`body.rs:1460-1478`) on every body. The crater family must stay inside it: the deepest fine crater
   on the moon is about 3.3 km under its curve (simple, D just under 16.4 km, ARITH), against ±4.1 km. Nested craters are measured
   (P-BAND). If they exceed it, the band takes the crater law's own bound, computed from the charter's gravity on both hosts.
6. **Versions.** FINE_VERSION 16 and L2_VERSION 8 (`tile.rs:57`, `:68`), stated in their histories.
7. **The client.** Only items 1-2 apply. It reads finished tiles (B85). The ladder's `for_fine_ground` (`terrain.rs:3793`) then
   serves every body.
8. **The geometric gate.** It is not cured in this step unless Q6 says so (§2.1).

### 4.2 What crosses

Nothing new.
- The finished tiles already cross from each body's shard through the gateway (B81 Q3, B88). The moon's and the desert world's
  shards do what the home planet's does.
- The datum, the band and the geometry are computed by both hosts from the head words and the charter they hold (SL10 widened,
  V13 L12).
- The far-lakes list (B116) is empty on a dry body.
- The season record's gate (`sea_wind.rs:106-110`) is a separate matter that B178 Q3 widens.

**No SL6 ask.**

### 4.3 Versioning and what moves

- The input word folds FINE_VERSION (`tile.rs:73-95`), so every stored tile on every body is solved again on its first want.
- Unbuilt ground may move (B81 Q8).
- No ground is built in the frozen-patch sense yet: F1 is owed by B99 step 5 on the game track. Once it exists, a built patch
  keeps its version.
- On the home planet only the tiles with a kept crater (or a zero-water point) change bytes. The rest re-solve to the same
  bytes, which is G-WET-SAME's proof.

### 4.4 Cost

| Item | Number | Status |
|---|---|---|
| A wet 128 m tile | 3.2 s (B92); 4-6 s (B93); 5.5 s bench, 17-32 s on efficiency cores before B117 | MEASURED |
| A wet 16 m tile | 3.7 s (B96) | MEASURED |
| A dry 128 m or 16 m tile | 1-3 s: the points, the Delaunay graph and the weights stay; the rounds end at one | ESTIMATE (setup share UNMEASURED) |
| The crater family per tile per level | ≤ 0.6 M profile evaluations plus the gather; < 0.1 s | ARITH / ESTIMATE |
| The 1-D degradation table | 64 × 256 radii once per process; under a second | ESTIMATE |
| The land rebuilt for the plate clock | once per world version per body | UNMEASURED (Q5) |
| The whole moon's 128 m level | 486 tiles × 1-3 s = 8-25 core-minutes | ARITH on ESTIMATE |
| The ring around a moon arrival (16 m) | B97's 9 680 pieces in ~80 s on the home planet | MEASURED (home), UNMEASURED (moon) |
| A finished tile's bytes | 303 KB, a belt tile (B85) | MEASURED; dry tiles UNMEASURED |
| Orbit over an unsolved body | the rung-12 ring reads 128 m tiles over the whole disc and never completes (B125's open item) | STATED; the moon completes in minutes (ESTIMATE); the desert world as the home planet |

---

## 5. The bench

**Steps.** Each step is bench-only, and no game change happens before the owner's word.

1. **G-WET-SAME.** Items 1-3 alone, on the home planet's stored tiles at the pinned stands (hull 17's hills, hull 19's valley,
   the belt): byte for byte. Print how many home points have zero water.
2. **The dry tiles.** Items 1-3 on the moon's and the desert world's pinned stands (`stands.rs:122-140`: basin floor,
   tablelands, mountains, borders, random land). Print the steepest link, the node means against the rows, and the time.
3. **The crater family.** Read Minton et al. 2019 and Fassett & Thomson 2014 first, then:
   - the moon's crater size distribution at 64 m-16 km against the equilibrium (STATED: 2.2 % of geometric at Apollo 15, 10-50 m
     radii) and the generator's 5 %;
   - d/D against age;
   - the home planet's kept-crater count against G-CRATER's ~190 (a reading);
   - the desert world's count.
4. **The macro craters' finer part** (Q5), on the moon's largest bowls.

**The pictures.** These are from the side (B93) at three eye heights (on foot at 2 m, 2 km, 60 km). Each stand gets three
pictures, today's noise octaves, the curve alone, and the curve with the craters, every caption "no far shadow". There is also
one flight leg per body through rungs 4-13 under the eye's rule (B27).

**Gates.**
- G-SEAM (blocking, B81): two tiles apart against one solve, at a face edge and a cube corner on the moon.
- G-MEAN at the switch (B84).
- P-BAND (§4.1 item 5).
- The same bytes on 1 and 14 cores (B64).
- G-NO-DRIFT: the shard's tile and the client's decoded tile.
- B39's convergence: the radial step halved changes the profile within a stated tolerance.

**Measuring sticks** (outside the repo, readings only, B79 Q1):
- the Moon: LOLA/SLDEM2015 slopes at 64-512 m baselines on mare and highland;
- Mars: HiRISE/CTX DTMs, an imperfect dry-with-air stick, since Mars had water;
- Earth: Meteor Crater, a fresh simple crater under air.

Their availability and licences are UNVERIFIED.

---

## 6. The owner's questions

- **Q1 — The zero-water point.** RECOMMENDED: a point that no water reaches keeps its start ground under the threshold (§3.2),
  which is the law's own `Q = 0` case. Alternative: the nonlinear creep in the steady form at zero water. That brings back
  what B97 removed, with an Oregon constant.
- **Q2 — Craters at the fine scale on every body, the home planet included.** RECOMMENDED: yes, with retention deciding. The
  home planet keeps about 1 500 craters ≥ 1 km on its land (a reading) and its touched tiles move. Alternative: none where the
  fluvial law works ("a steady landscape keeps no transient"). That is lawful in the steady state's own terms, but it is two
  rules where one would do.
- **Q3 — Degradation on an airless body.** RECOMMENDED: bench Minton et al. 2019's degradation function (it reads the body's
  production and screening) against Fassett & Thomson's measured κ on the moon. Build it if it reproduces the Moon's numbers;
  else use κ ≈ 5 m²/Myr, the Moon its calibration body (B41). Alternative: no degradation, so every crater stays fresh and the
  small ones are too many and too sharp.
- **Q4 — Degradation under air.** RECOMMENDED: OUT until a law. The air screens the gardening impactors (Q3's law may give
  the screened share), and the wind's forms are out by B178 Q9. The desert world's craters stand fresh at the threshold.
  Alternative: the Moon's κ on every body, which would ignore the air.
- **Q5 — The macro craters' crisp rims.** RECOMMENDED: add each ≥ 16 km crater's finer part (§3.4), its record recomputed on
  the shard once per world version if the measured cost is minutes. Otherwise store the record at the next generator change,
  joined to the queued items (B121's way). Alternative: leave them as the curve's dimples.
- **Q6 — The geometric gate.** RECOMMENDED: a headless census of every round body's node in THE world first (no solve), then
  a design of the tile in rung cells if any body fails. Alternative: register it in DEFERRED and cure it when such a body is
  visited.
- **Q7 — The noise octaves on dry bodies.** RECOMMENDED: retire them where the fine tiles are held, after your look at the
  pictures (B79 Q4). Alternative: keep them under the fine ground. That adds noise below the finest level, which B81 Q1
  refused.
- **Q8 — One version bump.** RECOMMENDED: FINE_VERSION 16 and L2_VERSION 8 carry the whole change once. The home planet's
  stored tiles re-solve on first want; most return the same bytes. Alternative: two bumps, the cure first and the craters
  after, which costs one more re-solve of every stored tile.
