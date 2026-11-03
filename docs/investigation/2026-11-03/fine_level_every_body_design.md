# The fine level on every body: one machinery, one granularity (ruling B178 item 11) — DRAFT, revision 2

Revision 2, written 2026-11-03 on branch `perf` at `45fc3ec` for ruling B178 item 11
(`docs/design/owner_decisions_2026-09-22_believability.md`). It answers two adversarial reviews of revision 1:
`fine_level_every_body_review_A_rules.md` (1 BLOCKING, 7 MAJOR, 9 MINOR) and `fine_level_every_body_review_B_technical.md`
(1 BLOCKING, 10 MAJOR, 16 MINOR); every finding is answered in §7. A design only: no code, no build, no test, no cluster,
no store opened. DEFERRED is not edited by this revision; §8 lists the entries it owes.

**The owner's words.** *"I thought that we built very generic mechanisms that can be applied to all planets. So according to
the ground laws when someone approaches the planet or moon, it resolves based on the seed and laws, but the granularity of
the solve should be the same (believable) while physics and laws will give different results — like no atmosphere, rocks
only, etc."* Ruled: the 128 m and 16 m levels solve on every planet and moon as the eye approaches; the gate on a sea is a
DEFECT; how the fine laws read a body without water is designed first, then built before the surface laws are judged on
the desert world and a moon.

**Labels.** `path:line` = read in the code on 2026-11-03. STATED = a source or a ruling states it. SOURCE = a review read the
source's full text this session (review B: Minton et al. 2019, arXiv:1902.07746; Fassett et al. 2021, LPSC). MEASURED = a run
of this project measured it. ARITH = arithmetic on stated numbers. ESTIMATE = this design's guess, with its reason.
UNMEASURED = nobody printed it; §5 names the bench that does. UNVERIFIED = a source not opened this session.

---

## 0. The recommendation in one page

1. **The gate.** `fine::read::applies(sea_m)` is `sea_m != DRY_M` (`fine/read.rs:105-112`): the charter's water word in
   disguise, though its comment calls it "a law and never a flag". Eight readers apply it (§2.1). ★ The cure deletes it and
   keeps `DRY_M` as a dry body's datum word (the minimal form, review B m3): every sea test then answers "no sea" by its own
   numbers, and a wet body reads exactly what it reads today. That part alone moves no byte on a wet body (provable: the
   deleted test was true there).
2. **What zero water does today.** Every slope is cut to tan 35°, so the ground is 35° cones from the outlets, tens of
   kilometres high (§2.3); B80's rise then has no solution. A dry body never met it only because the gate stopped every solve.
3. ★ **The fluvial form by the landscape's time (Q1).** The joint law carries a change of slope upstream at its own speed
   `c = n·(K·Q)^(1/n)·U^((n−1)/n)`. A link the wave has reached since the ground was last raised (B37, B45, B46) carries the
   steady slope, as today; a link it has not reached keeps its start ground's slope. Heights integrate from the outlets as
   today, so the ground is continuous; at `Q = 0` the speed is nought and the start ground stands exactly — the law's own
   limit, not a branch (§3.2). Until each node's landscape time is stored, the body's age stands in (a NAMED INTERIM).
4. ★ **The crater field by law, with no cap (Q2).** Production by the chronology times the published size distribution
   (Neukum, Ivanov & Hartmann 2001's own shape, steep below 1 km); degradation scaled by the impact flux with the measured
   size law `κ_eff = 5.5 m²/Myr·(D/1 km)^0.9`; each crater kept while its degraded form stands above the height word; a
   younger, larger crater erases the ones whose centres it covers. The equilibrium EMERGES; the 5 % saturation, Hartmann's
   line and Apollo 15's 2.2 % are READINGS (§3.4). Pike's shapes in units of the body's own transition diameter (§3.5).
   Every crater enters each level as its box mean over the level's cells (rule M), so the 16 m level refines the 128 m one.
   The macro takes the same laws at the next generator change; until then its cap is a NAMED INTERIM.
5. **Wet ground (Q3).** Craters enter the START ground on every body, before the fluvial form, as the macro stamps before its
   rivers. Where the law's wave has arrived the steady state keeps no transient; relict ground keeps its craters. None stand
   under standing water until the water column's screening law exists (a NAMED INTERIM).
6. **The 16 m form (Q4).** The 16 m ground is its start plus the part of the law's CHANGE from its start that is finer than
   128 m, so ground the law leaves adds nothing (review B finding 6). It moves every stored 16 m tile by the drawn ground's own
   sub-cell curvature (ARITH up to about 2.5 m in a 512 m bowl).
7. **Under air (Q5).** The same impact degradation on every rock surface; wind and rain stay their own laws (OUT by B178 Q9,
   and the transient). The air's screening floor is a two-point fit and stays a NAMED INTERIM until a published entry law.
8. **OUT, each named** (§3.9): aeolian forms, volcanic forms, faults, the fine form of a dry raised range, icy-surface
   gardening, the water column's screening, rays and maturity.
9. **No SL6 ask in this step.** Only finished tiles cross (B81 Q3, B85, B88). One ask is owed at the next generator change
   (the solve-words digest in the artifact, §4.3).
10. **Versions.** A bump only where the bench shows stored bytes move (§4.3). No dry body holds a stored tile today.
11. **The geometric gate stays a defect** (Q6). B178 item 11 is met only for bodies whose node nests in rung-7 cells by a
    power of two: every body from about 161.7 km up to about 10.7 Mm, and some outside (§2.1). It is registered now.
12. **The bench** runs on the home planet (wet control), the home moon and the desert world, judged from the side (B93) with
    Moon, Mars and Earth data as readings only (B79 Q1). Seven owner questions, one by one (§6).

---

## 1. The binding rulings and laws, and how this design keeps each

| Rule or ruling | What it binds here | How the design keeps it |
|---|---|---|
| **B178 item 11** one machinery, one granularity | Every body gets both levels | The sea gate goes (§4.1). Met for every body whose node nests; the geometric gate is a registered defect until cured (Q6, §8) |
| **B81 items 3–4** no seams; one tile machinery | The crater family | A term of the same tile solve; placement a pure function of (seed, salt, octave, cell); G-SEAM blocking |
| **B23 item 3** fully generated, the same laws on every body | Every term | Each term reads the body's own facts and vanishes by its own law: no water, no wave; no air, no screening. No `if moon`, and no switch at `Q = 0` (§3.2) |
| **T9 / B23 item 1 / B38** no caps, no knobs, the right law | Every constant | The 5 % saturation becomes a READING (§3.4). The repose (calibration: scree, `solve.rs:147`) and a time step's stability bound are the limits that ARE laws. Every stand-in is a NAMED INTERIM in §8 |
| **B41** a place fixes only a constant the law cannot compute | κ, the chronology | κ's size and flux scaling are laws; the Moon is the calibration body of `κ_1km`. The lunar chronology on every body is registered (§8) |
| **B37 / B45 / B46** the landscape's time | The fluvial form | Read at the fine level as the time the wave has had (§3.2) |
| **B79 Q1** Earth as a measuring stick | The bench | Moon, Mars and Earth data outside the repo, readings only; no constant turned toward them |
| **B80 / B84 / B97** the joint law's steady state, the law alone, tan 35° at both levels | The wet form | Unchanged on every link the wave has reached; the creep is not brought back (B97) |
| **B84 item 2** G-MEAN under a pixel at the switch | Hand-over | Read PER NODE (review B m5) |
| **B16 / W16 / B116** a finer level refines a coarser one | Crater stamps, 16 m form | Box means at both levels, nested exactly (§3.4); the 16 m form (§3.7) |
| **B85–B88** finished tiles, final ground first, by distance, one path | Delivery | Unchanged; each body's shard solves, stores and ships (SL3, HR3) |
| **B81 Q8 / F1** unbuilt ground may move | Versions | No frozen patch exists yet (DEFERRED item 22); §4.3 |
| **B71** frozen pictures follow quality | Home references | Every stand whose ground moves is shown beside its reference (§4.3) |
| **SL5** one world | Bodies benched | THE world's moon and desert world |
| **SL6** ask before new data crosses | Crossings | None now; one ask owed at the generator change (§4.3) |
| **SL10 / B64** one generator, the same bytes | Bytes | One `vd-terrain`; a fixed stamp order and one power (§3.4); 1 and 14 cores |
| **B93** judged from the side | Pictures | Side views and the census on every stand (§5) |
| **B178 Q9** OUT until a law | Aeolian, ash, maturity, icy gardening | Kept OUT; nothing stands in (§3.9) |
| **HR5 / B74 / B177** coverage at the base freeze; gates on the owner's word | New Tier-A code | 100 % at the freeze; no run without the owner's word |

---

## 2. What exists today (code-verified 2026-11-03)

### 2.1 The gate, its readers, and the geometric gate

- **The test.** `applies(sea_m) = sea_m != DRY_M` (`fine/read.rs:110-112`), `DRY_M = i16::MIN` (`artifact.rs:163`), set when the
  charter's `water_km3` is nought (`solve.rs:3276`, `artifact.rs:266-269`).
- **Its eight readers** (review B confirmed by grep): `bins/src/fine_source.rs:471`, `body.rs:1466` (the band, `fine_law`),
  `artifact.rs:1409`, `:1508` (the needs), `client/src/artifact_book.rs:208`, `:276`, `:454`, `client-render/src/terrain.rs:3793`.
- **The geometric gate.** `FineWork::new` and `FineBook::new` need `LevelGeom::of` (`fine_source.rs:466-470`,
  `fine/level.rs:112-132`), which needs `cells_per_node_shift` to find a power of two (`fine/l1.rs:87-95`).
  - CORRECTED (review B m2, from `seed/src/ladder.rs:60-76` and `macro_lattice.rs:74-112`): the node is exactly 2¹³ cells for
    every top rung ≥ 13, that is `N ≥ 31·2¹³`, a radius from about **161.7 km**. A 200 km body (`N = 38·2¹³`) nests.
  - At top ≤ 12 an odd `q` mostly fails (31·2¹² picks a 7 936-cell node). The 16 m band needs a node of at least 2¹¹ cells
    (`level.rs:108-130`). Above about 10.7 Mm the node is 2¹⁴ cells or not, by `q`.
  - THE world holds 910 358 moons (B138); bodies under 161.7 km that fail are near certain. They keep today's noise octaves:
    a scoped exception by size, so B178 item 11 is NOT met for them until the cure (Q6).
- **Today's ground below 8 km on a dry body** is the macro curve plus the placeholder noise octaves and the ridged band times
  the roughness factor (`artifact.rs:2376-2400`), in the server's rough field and the client's safety net
  (`artifact_book.rs:195-300`). B79 Q4 keeps them until the owner's look.

### 2.2 Every sea and rain assumption in the fine solve

1. **The datum and the sea are one word.** Every fine height is stored over `sea_m` (35 lines in `fine/*.rs`, 29 outside tests).
   On a dry body that word is −32 768 m. Review B checked that this is safe: heights over it fit the quarters' `i32`, and
   `far.rs` writes absolute `i16` heights. `MacroSolve::datum_z` (`solve.rs:2922-2930`) is the macro's split.
2. **The sea's tests read the datum**: `outlet = base ≤ 0` (`l1.rs:300`; the 16 m `refine.rs:221`), `held = z > 0`
   (`l1.rs:201`), the first rise (`l1.rs:279-282`), the far list (`fine_source.rs:200-207`). Over −32 768 m each says "no sea,
   every node held": the right answer on a dry body.
3. **The rain.** `Q = A·R`: each point's water is the Gaussian (σ 0.7 nodes, reach 2.45 nodes, `l1.rs:62-63`) of its read
   nodes' rain class times its area (`l1.rs:286-299`), plus the 8 km rivers entering at the rim (`l1.rs:343-352`). Every class
   whose value rounds under 1 mm decodes to 0 (`decode_class`, `l1.rs:78-84`).
   - The macro climate floors the rain at `P_MIN_MM_YR = 1` (`climate.rs:834`, `solve.rs:57-59`), but THE GAME'S CHAIN does
     not: `seasons/chain.rs:1326-1331` writes 0 where the column holds no water, and its own test asks only that 90 % of the
     land rains (`:1438-1442`). So zero-rain land rows are possible on a wet body (UNMEASURED count).
   - A dry or airless body's rain is 0 everywhere (`climate.rs:739`, `rains: has_air && water_km3 > 0`).
   - An airless body holds no water at all: `water_inventory_m3` returns 0 unless the air is retained
     (`physics/src/worldgen/charter.rs:406-418`). Ice worlds WITH air hold water and may not rain (review B m13).
4. **The base level** is already generic: the first standing water down the 8 km chain, else the dry end's pit floor
   (`base_level`, `l1.rs:1498`; `standing_water_outlets`, `l1.rs:1429-1477`; Powell 1875, B94).
5. **The rise solve.** The half step multiplies a held node's rise by `((row−b)/(mean−b))^(n/2)` floored at `MIN_POSITIVE`
   (`l1.rs:495-506`); its comment records nodes that sink to that floor on the basin lake's tiles (2026-10-18).
6. **The 16 m level** samples rates only on links with `q > 0`, else `U0_LAND` (`l2.rs:126-141`); `river_slope` is `f64::MAX`
   at `q ≤ 0` (`refine.rs:80-86`). Its output is `drawn + law − CR(boxmean₁₂₈(law))` (`refine.rs:565-625`).

### 2.3 What zero water does today (numbers CORRECTED, review B m1)

- **The law.** `E = K_lp·Q·S^n`, `K_lp = 2.2·10⁻⁹ m⁻²`, `n = 2.2` (Adams et al. 2020; `solve.rs:107-115`); steady `S = (U/(K·Q))^(1/n)`.
- **The code at `Q = 0`.** `steady_pass` (`l1.rs:431-447`) divides by `K·tiny`, which overflows to +∞. `round_slopes`
  (`l1.rs:452-466`) takes `ln_fine` of `K·tiny = 4.9·10⁻³¹⁷`, a SUBNORMAL that `ln_fine` misreads as −709.09
  (`gf.rs:304-322`), so the least slope is about 1.37, not revision 1's 8 500. Either way every slope is cut to 0.70.
- **The result.** Each point stands at its receiver plus 0.70 times its link: 35° cones and ridges rising from the exits, the
  dry ends or the rim's lowest point (`l1.rs:355-371`), 33.6 km over a 48 km path (ARITH). The rise enters no slope, so B80's
  condition "each node's mean equals its row" has no solution.
- **Revision 1's rule was a switch.** It gave the start ground at exactly `Q = 0`. Review A finding 2 showed the form B80's
  rounds solve does not depend on how much it rains (scale every rain by `c` and the solved rise scales by `c`; every slope is
  the same), so the switch would separate fully cut ground at 1 mm/yr from smooth ground at 0. §3.2 replaces it.

### 2.4 The craters as coded, and what the reviews found in them

- **Production** (Neukum, Ivanov & Hartmann 2001's chronology, `craters.rs:77-84`, `:169-174`); **slope −2** (`SFD_SLOPE`,
  `craters.rs:84-86`): the project's own number ("02 §4.7"), not Neukum's. Minton et al. 2019 fit the Neukum production below
  r = 500 m as `n = 4.3 r^−3.2` (SOURCE).
- **The saturation** `0.05 × 1.54·D⁻²` caps the density (`density_per_km2`, `craters.rs:178-187`). On the moon at 5 Gyr the
  production is about 61 per km² over 1 km against the cap's 0.077: the cap binds about 790-fold (ARITH; the module's own test
  says "the cap binds", `craters.rs:539-552`). The moon's count is the cap's, not the laws'.
- **The ages** come from the uncapped chronology over the retention (`formation_age_yr`, `craters.rs:382-397`): on the moon
  the median is 4.90 Gyr and 1 in 24 000 is under 3 Gyr old (ARITH, review B).
- **The screening** `250 m·(p/101 325 Pa)^0.55` (`craters.rs:93-102`, `:190-199`): its exponent is "fitted through Earth and
  Venus", so Venus is not a check. Its premise ("the smallest fresh craters on Earth … a few hundred metres") meets Kamil
  (45 m) and Wabar, Kaali, Henbury, Odessa (110–180 m) (general knowledge, UNVERIFIED).
- **Pike's shapes** (`shape_of`, `craters.rs:244-268`): the complex depth `1.044·D^0.301` km is the Moon's own law, continuous
  with the bowl only at the Moon's 15 km. On the home planet (`D_t` 2.48 km) a complex crater just over `D_t` is 2.8 times as
  deep as the bowl just under it; on the desert world 3.3 times (review B finding 5).
- **The profile** puts 0.2 D under the surface plus a 0.036 D rim: 0.236 D rim to floor. If Pike 1977's `0.196 D` is rim to
  floor, every bowl is 18 % too deep (review B m6, UNVERIFIED).
- **The stamp** is additive, in list order, point-sampled at node centres (`apply_craters`, `craters.rs:488-523`), BEFORE the
  rivers run (`craters.rs:5-9`; `solve.rs:3320-3333`), and never on ground older than its last raise (`solve.rs:3328`).
- **The retention** reads the PRE-climate rain (`solve.rs:3288-3301`), the plate clock (`plate_clock_yr`, `craters.rs:313-335`)
  and the denudation (`craters.rs:337-375`).

### 2.5 The landscape's time

Each node's erosion start is its plate's last raise under the reworking law, or its belt's window where that opened later
(`raise_times`, `erosion_starts`, `solve.rs:890-957`; B45, B46). A stagnant lid (no reworking) keeps the whole age
(`solve.rs:893-899`). It lives only inside the macro solve: the artifact does not store it. The shard can rebuild it from the
seed and the solve words (`solve.rs:3279-3286`: the land, the belts, the raise times) at a cost that is UNMEASURED.

### 2.6 The three bench bodies

| Body | Ladder radius, g | Air, water | Node | 128 m / 16 m tiles | Screening floor | `D_t` |
|---|---|---|---|---|---|---|
| Home planet | 6 342 km, 9.818 m/s² | 101 409 Pa, 2.7·10⁹ km³ | 8 192 m, edge 1 216 | 138 624 / 8.87 M | 250 m | 2.47 km |
| Home moon | 354.6 km, 0.330 m/s² | none, none; one plate | 8 192 m, edge 68 = 8·8 + 4 | 486 / 27 744 | 0 | 73.6 km |
| Desert world | ≈ 7 343 km (look radius 7 393 km), 12.65 m/s² | 1.68 bar, none | 8 192 m, edge 1 408 | 185 856 / 11.9 M | 330 m | 1.92 km |

ARITH-confirmed by review B. The moon's 128 m tiles are PARTIAL at every face edge, the first production body where they are
(`finish.rs:48-53` supports them; only tests exercised them). The desert world has plates, folded belts and rift basalt
(its pinned stands, `bins/src/stands.rs:136-147`), so its plate clock binds on its oceanic crust and its belts rose.

---

## 3. The laws for any body at the fine level

### 3.1 The composition: one tile solve, terms that vanish by law

A tile of either level is solved in one fixed order, the same code on every body:

1. **The start ground S.** At 128 m: the rows' Catmull-Rom curve (`sample_z`) plus the crater field C (§3.4) as each point's
   cell's box mean, plus the macro craters' finer part (§3.6). At 16 m: the drawn 128 m ground plus the part of C finer than
   128 m.
2. **The threshold (§3.5).** One volume-conserving talus on S where it stands over tan 35°.
3. **F, the fluvial form (§3.2).** The joint law on the tree from the outlets: the steady slope where the wave has arrived,
   S's own slope where it has not.
4. **The finish as today:** the stitch (B85's corner rule), the mean pyramid (rule M), the coder. At 16 m the output is §3.7's.

A body where a term's driver is nought gets nothing from it: no water, no wave, and F returns S exactly; no impactor through
the air below the floor, no crater there; no impacts, no degradation.

### 3.2 F: the joint law's transient by the landscape's time (Q1)

**The law.** `∂h/∂t = U − K·Q·S^n` carries a change of slope upstream at `c = n·K·Q·S^(n−1)` (ARITH from the law: differentiate
in the upstream distance). At the steady slope `c = n·(K·Q)^(1/n)·U^((n−1)/n)`. The time the wave needs to reach a point from
its outlet is `τ(p) = Σ link/c` along the tree. This is the stream law's response time (Whipple & Tucker 1999, JGR 104;
Whipple 2001, Am. J. Sci. 301, for `n ≠ 1`) and its slope patches (Royden & Perron 2013, JGR Earth Surface 118) — all three
UNVERIFIED, read before the build.

**★ The rule.** A link with `τ ≤ t_L` carries the steady slope, exactly today's (clipped at tan 35°). A link with `τ > t_L`
carries its start slope `(S(p) − S(r))/link`. Heights integrate from the outlets as today (`integrate`, `l1.rs:469-480`), so:
- the ground is continuous by construction; the front between the two is a knickpoint, a real landform;
- along a path that is relict all the way the sum telescopes, so the point stands at its start ground exactly;
- at `Q = 0`, `c = 0` and `τ = ∞`: every link is relict and F returns S. That is the law's limit, continuous in `Q`. As the
  rain rises from nothing the front moves continuously downstream to upstream; nothing switches at a rounding.

**`t_L`, the landscape's time.** The time since the node's ground was last raised (§2.5). ★ NAMED INTERIM: until each node's
erosion start is stored server-side at the next generator change, `t_L` is the body's age — the macro's own answer for a
stagnant lid, exact on the moon, and moot on any body where `Q = 0`. Alternative inside Q1: the shard rebuilds the land once
per world version (cost measured in §5 step 5).

**Numbers.** The ground stays an integration from the outlets, so the base levels of §2.2 item 4 stay. The test `q = 0` comes
before any logarithm (`τ = +∞`), so no subnormal or infinite word reaches `ln_fine` (review B m1). A node none of whose points
carries a steady link keeps its rise (the half step reads it but does not move it) and stays out of its neighbours' Gaussian
read of the rise (review B finding 7). Cost: one exponential and one division more a point a round (ESTIMATE +15–30 % of a
128 m tile). Convergence of the settle law with a moving front is UNMEASURED: B39's halved reading in §5.

**What it moves on a wet body.** Only links with `τ > t_L`. ARITH: a 128 m head link at one cell's area, 423 mm/yr and a rise
of 0.1 mm/yr is crossed in about 1.4 Myr, at 1 m/Myr in about 17 Myr; a whole 48 km path is tens of Myr. Against `t_L` = 5 Gyr
only zero-rain neighbourhoods and nodes whose rise sank to its floor go relict (UNMEASURED count, §5 step 1). Once `t_L` is
per node, old plains with a small solved rise may go partly relict too (UNMEASURED).

**The 16 m level** runs the same rule on its own tree from its own outlets (the rim's exits and the sea, B97), with the same
node word `t_L`.

**Why not the creep** (unchanged from revision 1): B97 removed it after it sank the ground into walls (MEASURED 7.09 % of links
over 63°); its constant is Oregon's with no law for a lifeless body.

### 3.3 Base levels at the body's own sinks

Already built (§2.2 item 4): the sea where one stands, a lake at its level, else the dry end's pit floor (Powell 1875; B94,
B115). On a fully dry body every link is relict, so no base level is read.

### 3.4 C: the crater field below the macro floor

★ **One law, every size, no cap.** The visible population is production over the time each size's form lasts, less what
younger craters erase. Each part:

1. **Production.** `N(>D, T) = N_chrono(T)·S(D)`: the chronology as coded, times the Neukum production function's own shape `S`
   (Neukum, Ivanov & Hartmann 2001, Table 1, its polynomial in `log D` from 10 m to 300 km, normalised to `S(1 km) = 1`;
   UNVERIFIED, the table is opened before the build). Check: Minton et al.'s `η = 3.2` below r = 500 m (SOURCE). It replaces
   the project's −2 at the fine level. ARITH: on a production-limited surface −2 gives 27 times too few 64 m craters against
   1 km.
2. **Screening by the air.** The sharp floor `250 m·(p/p⊕)^0.55` stays as a ★ NAMED INTERIM: it decides every air-covered
   body's smallest crater (250 m home, 330 m desert world). Owed: a published entry law reading the body's own air, for example
   the breakup model of Collins, Melosh & Marcus 2005 (MAPS 40:817-840, UNVERIFIED), calibrated on Earth's record.
3. **Degradation by the flux.** Each crater's degradation state is `K = κ_eff(D)·t₃·N_chrono(age)/N_chrono(t₃)`, with
   `κ_eff(D) = 5.5 m²/Myr·(D/1 km)^0.9` and `t₃` = 3 Gyr:
   - `κ_1km` 5.5 m²/Myr from lunar mare craters 0.8–5 km over the last ~3 Gyr (Fassett & Thomson 2014, JGR Planets 119;
     UNVERIFIED-PRIMARY, two secondary sources agree);
   - the size law `D^0.9` (Fassett et al. 2018; Minton et al. 2019; stated in Fassett et al. 2021 eq. 2, SOURCE); 0.46 m²/Myr
     at 64 m, 68 at 16.4 km (ARITH); O'Brien & Byrne 2021's ~0.1 at 8 m as a check;
   - the flux, not time (Soderblom 1970; Minton et al. 2019 §1.3, SOURCE): degradation follows the craters produced.
   The Moon is the calibration body of `κ_1km` (B41). Its calibration is 8 m–5 km on the maria over 3 Gyr: the 16 km end and the
   bombardment era are extrapolations the bench reads.
4. **The window.** A crater is kept while its degraded relief stands above the height word (1/16 m): an exact zero below, as the
   ejecta's past its reach (`craters.rs:277-283`) — a numerical tolerance, not a cap (review A). By Minton's closed form
   `d/D = a²/(τ+b)²` (a 0.07, b 0.15; eq. 8, SOURCE) the end is `τ_max ≈ 0.28·√(D/1 m) − 0.15` (ARITH); the table's own relief
   decides in the build. ARITH on the moon: the window reaches about 3.4 Gyr back at 64 m and 4.25 Gyr at 1 km.
5. **Retention.** The window is cut by the surface: the plate clock and the denudation as the macro reads them
   (`retention_age_yr`, `craters.rs:362-375`), and `t_L` (the macro stamps nothing older than its ground's last raise,
   `solve.rs:3328`).
6. **Erasure (cookie-cutting).** A crater whose centre lies inside the rim of a younger, larger crater is not stamped (Minton et
   al. 2019 model it). The covering crater is always among the tile's gathered ones (ARITH: its centre lies within
   `R_big + 2r ≤ 2R_big` of the domain), so the rule is a pure function of the gather and two tiles agree.
7. **Readings, never targets.** The equilibrium emerges from items 3–6. Printed beside it: the 5 % share (Hartmann 1984),
   Hartmann's size line `n = 0.0064 r^−1.83` (3.0 % at 64 m, 7.6 % at 16 km), and Apollo 15's 2.2 % for the VISIBLE count
   (`K < K_v = 0.17 r²`, Minton eq. 7–10, SOURCE). ARITH on the stated forms, before cookie-cutting: about 7 % of geometric at
   64 m and 22 % at 1 km; the visible share about 0.5–1 % at 64 m and 0.4 % at 1 km. The bombardment-era extrapolation is the
   suspect if the visible 1 km count falls far under the highlands' few percent: then the owner's look decides, and the cap
   returns only as a NAMED INTERIM registered with its price.

**The range.** From two cells of the finest level (32 m, Nyquist) on an airless body, or the screening floor with air, up to
the macro floor 16 384 m. A crater narrower than two cells of a level enters that level as its box mean only (a dimple); its
form lives at the finer level (review B m9). On foot the moon shows nothing under 32 m: no 4 m level (B104), no noise (B81 Q1);
the surface look's displacement (B178 Q12) may carry finer forms later.

**Placement by hash (SL10).** Per octave (a doubling of D), cells a quarter of the octave's diameter across on each face, so a
cell's expected count stays far under one at any density under the geometric limit (ARITH: 1.54/16 = 0.096) and the count is
`count_of`'s one draw (`craters.rs:211-215`): a Poisson process in the limit, no lattice (G-GRID reads the centres). Each crater's
centre, size inside the octave by `S`, and age inside its window by the chronology (`formation_age_yr`'s fixed bisections) come
from a hash of (seed, a new crater salt, octave, cell). Candidates are drawn over the window of the octave's top size and
thinned by the ratio of windows (at most about half wasted).

**The stamp.** Each point takes C as the box mean of the field over its own cell (rule M), so a level's raster holds box means
and the mean pyramid continues them. The 128 m box mean is the mean of the 64 16 m box means, computed in the same order, so the
two levels nest exactly. Every crater is gathered when its degraded reach touches the domain; the stamp is a function of the
3-D chord, as `apply_craters` is, so face edges and cube corners need no chart rule. The order is fixed (octave, cell, index);
one power (`powf_fine`) serves the whole family (review B m10).

**The inputs on the shard.** The rows give rain and province. The plate clock and `t_L` need the land (crust, boundary
distance, drift, belts), which the rows do not hold: rebuilt by the shard once per world version, or stored at the next
generator change (Q2's price). The retention reads the final rows' rain while the macro read the pre-climate: a step at
16 384 m, registered and measured (review A 15, review B m7), gone when the generator change stores the retention words.
Nothing crosses.

**Counts and cost (ESTIMATE, §4.4).** On the moon about 0.3 M craters a 128 m tile and about 7 000 a 16 m tile, each touching a
few cells at 128 m and up to a few hundred at 16 m: a few million profile evaluations, under half a second a tile.

**The mean.** Pike's bowl plus McGetchin's skirt is not volume-neutral (`πR²D(0.036 − 0.082)`, ARITH). Under a fresh 16 km fine
bowl a node's mean drops about 1.3 km, about 0.16 px at the switch by B84's ratio (review B m5). G-MEAN reads it per node.

### 3.5 D: the degraded profile, Pike in the body's units, and the threshold

**The shapes.**
- Simple: Pike 1977's bowl as coded (`d/D` 0.2, `h/D` 0.036), after reading Pike's depth definition (review B m6; registered).
- ★ Complex, in units of the body's own transition diameter `D_t = 15 km·(1.62/g)` (Pike 1980's gravity scaling,
  UNVERIFIED): `d = 0.157·D_t·(D/D_t)^0.301`, `h = 0.0464·D_t·(D/D_t)^0.399`. On the Moon this is Pike's law exactly (ARITH:
  `1.044·15^0.301/15 = 0.157`; `0.236·15^0.399/15 = 0.0464`). Every body then carries the Moon's own step at the transition:
  the complex crater 21 % shallower and its rim 29 % higher than the bowl at `D_t`, the direction observed. ARITH: on the home
  planet a 16.4 km crater is 0.69 km deep against today's 2.42 km.
- Review B's continuous join `d = 0.2·D_t·(D/D_t)^0.301` is not taken: it changes the Moon's own complex law by 27 % (B38 item 3:
  applied as its source states it).

**The table.** Linear diffusion `∂h/∂K = ∇²h` (Minton et al. 2019 eq. 4–6, SOURCE) of the relaxed fresh profile, in
`x = r/R` and `τ = K/R²`. Diffusion is linear, so each profile is depth times one basis shape plus rim times another: two
tables serve every simple crater on every body; complex craters take a row per `D/D_t` (the relax depends on it). Each table is
computed once per process in `Gf`, a pure function, by an implicit radial step (backward Euler), so no stability bound
applies. The grid reaches `2R + 4√(2τ_max)·R` with no flux at its edge. B39's reading: the step halved moves the profile under a
stated tolerance (B47's form). The table's `d/D(τ)` is checked against Minton's eq. 8 (a reading: 0.218 fresh, 0.050 at `K_v`).
If an explicit step is ever used, the axis needs `Δτ ≤ Δx²/4` (`4κ` at `r = 0`; review A 9, review B 11).

**★ The threshold (the repose, calibration body scree, `TAN_REPOSE_DRY`, `solve.rs:147`).**
1. At formation each fresh profile is relaxed to tan 35° on its radial grid, each step's volume weighted by its annulus
   (`r·dr`), so volume is conserved. Pike's fresh bowl stands at 43° at its rim (ARITH `2(d+h)/R = 0.944`); collapse comes
   before degradation.
2. After the stamp, one conserving talus runs on S's point graph (the macro's rule, `solve.rs:138-142`, by point area), only
   where overlapping walls stand over tan 35°, until no link exceeds it by more than the height word, inside the raster margin
   so the cut still finds agreement. Nothing is deleted by a `min` (review A 10). The census reads how often it binds.

### 3.6 The macro craters' finer part

A 16–60 km macro crater is two to seven nodes wide; the rows hold it as the macro's point samples after its own processes. At
the fine level each macro crater adds its DEGRADED profile (the same table, at its own age and `κ_eff`) less the macro's own
stamp operator applied to that same degraded profile and read back by the rows' Catmull-Rom: the finer-than-8 km part, as B96
makes the 16 m detail. No depth share (review A 8, review B m8, m16). What the rows' processes did at node scale stays in the
rows; the degradation's own reach at 8 km is under a node (ARITH: `√(2κt)` 0.8 km at 16 km and 1.9 km at 100 km over 5 Gyr).
The record is recomputed on the shard (`crater_population`, needing the rebuilt land) or stored at the next generator change.

### 3.7 The 16 m output (Q4)

★ The 16 m ground is its start plus the part of the law's CHANGE from its start that is finer than 128 m:
`out = S₁₆ + (L₁₆ − S₁₆) − CR(boxmean₁₂₈(L₁₆ − S₁₆))`, with `S₁₆` the drawn 128 m ground plus C's part finer than 128 m.
- Where the law leaves the ground (relict, or a dry body) `L₁₆ = S₁₆` and nothing is added: the unsharp mask today's form would
  draw there (ARITH ≈ `h²/24·∇²z`, about 2.5 m in a 512 m bowl) is gone (review B finding 6).
- The craters' sub-128 m part enters exactly once, and its 128 m box means are the 128 m tile's own (§3.4): a finer level
  refines the coarser one (W16, B116).
- On wet ground the new form differs from B96's by the drawn ground's own sub-cell curvature term (ARITH up to ~2.5 m near
  512 m features; UNMEASURED on the home stands). It amends B96 item 1's wording, hence Q4.

### 3.8 Wet ground and standing water (Q3)

- Craters enter S on every body, before F, as the macro stamps before its rivers (`craters.rs:5-9`).
- Where the wave has arrived the steady state carries no memory of S, so no crater remains and no pit forms (B84: the law leaves
  no pit). The drainage is first built on S, so a rim may steer an early capture; the census reads any trace.
- On relict ground the crater stands with its own degradation; its bowl is a dry closed hollow, the law's answer where the
  water is too small for the wave in `t_L`; its water waits for the budget's lakes in the water fill (B99 step 4, registered).
- ★ NAMED INTERIM: no fine crater where standing water stands (sea or lake). The water column's screening and the sea floor's
  burial are owed; the sea floor is its own family (B81 item 4).

### 3.9 OUT, each named (B178 Q9 and the landforms design)

- Aeolian forms: the wind's distribution, the supply and the time are missing (B148: the means under the Shao & Lu threshold).
- Volcanic forms and ash; faults, folds and scarps below 8 km.
- ★ The fine form of a DRY RAISED RANGE (fault scarps, landslides, a threshold landscape with no channel network): no law in
  hand. Such a range stands as its 8 km curve plus its craters (review B finding 8).
- Icy-surface gardening (F46, B178 Q9). The generator holds no icy-surface word for an airless body (it holds no water, §2.2),
  so every airless body is read as rock: a registered limit.
- Rays and optical maturity: look, not shape.
- The water column's screening and the sea floor's burial (§3.8).

### 3.10 What each body gets

| | F | C | Degradation | Change against today |
|---|---|---|---|---|
| Home planet | Today's on links the wave reached (`t_L` = age, interim) | ≥ 250 m (interim), relict ground only, none under water | Flux-scaled, the same law | Relict links only (UNMEASURED); every 16 m tile by Q4 |
| Home moon | S everywhere (no water) | ≥ 32 m, window by the tolerance, no cap | Flux-scaled, calibrated here | Octaves → curve + degraded craters + macro craters' rims |
| Desert world | S everywhere (no water) | ≥ 330 m (interim), plate clock on its basalt | Flux-scaled (Q5) | Octaves → curve + degraded craters; its ranges smooth (OUT) |

---

## 4. The cure of the gate

### 4.1 What changes (`vd-terrain` unless named)

1. **Delete `fine::read::applies`**; its eight readers read the level's geometry only.
2. **The datum (minimal form, recommended).** `DRY_M` stays a dry body's datum word; every test of §2.2 item 2 answers "no sea"
   by its numbers. The split (an `Artifact::datum_m()` on the artifact AND on the client's `ArtifactHead`,
   `artifact_book.rs:48`, `:1287`; ~30 sites) stays registered hygiene. The bench proves no word overflows on the dry stands.
3. **The transient** (§3.2) in `round_slopes`/`integrate` (`l1.rs:452-480`) and `refine::steady` (`refine.rs:409-480`).
4. **The crater family**: a new `fine/craters.rs` beside `craters.rs`'s laws (§3.4–§3.6); the land rebuild on the shard.
5. **The 16 m output** (§3.7) in the detail (`refine.rs:565-625`).
6. **The band.** `fine_law` (`body.rs:1460-1478`, ±4 055 m) on every body. It must hold before any tile is solved (B83 item 3).
   P-BAND measures the stamped field's extremes on the dry stands. Additive stamps have no single-crater bound, so if the
   extremes pass the band the owner chooses between B55's per-tile range "where that shows a defect" and a bound by
   construction (the deepest bowl of each octave once: `Σ 0.236·D_k ≈ 0.47·D_max`, about 7.7 km on the moon, ARITH). Asked
   only if P-BAND fails.
7. **The client**: items 1 and 2 only; it reads finished tiles (B85).
8. **The geometric gate**: not cured here unless Q6 says so; registered now (§8).

### 4.2 What crosses

Nothing new. The finished tiles already cross from each body's shard through the gateway (B81 Q3, B88). The datum, the band
and the geometry come from words both hosts hold. The far lakes list is empty on a dry body: an untested path (review B m12),
tested in §5. The crater inputs (the rebuilt land, later the stored words) stay on the shard.

### 4.3 Versioning and what moves

- **A bump only where stored bytes move** (review A 12). No dry body holds a stored tile (the gate stopped every solve), so its
  first tiles need none. The 16 m input word already folds `FINE_VERSION` (`tile.rs:68-85`), so a 128 m bump needs no
  `L2_VERSION` bump (review B m11).
- **What moves on the home planet, item by item** (no "byte-identical" claim except item 1):

| Item | What moves | Status |
|---|---|---|
| 1 The gate cure, minimal datum | Nothing | Provable |
| 2 The transient, `t_L` = age | Tiles with relict links (zero-rain rows, floored rises), their lakes' spill (B115) and the far lakes list where such ground meets a lake | UNMEASURED; `FINE_VERSION` 16 only if any |
| 3 The transient, `t_L` per node (generator change) | Old plains with a small solved rise may go partly relict | UNMEASURED |
| 4 Craters (Q3 recommended) | Relict, cratered ground only | UNMEASURED |
| 5 The 16 m form (Q4) | Every stored 16 m tile by up to ~2.5 m; the on-foot stands (hull 17, hull 19, berth hull 20) by that much | `L2_VERSION` 8; the 16 m tiles are local (B95 item 3), few |
| 6 One crater law in the macro (Q2) | The home artifact (complex craters 3.5 times shallower, the NPF): every stored tile, the lakes, the far list, the stands and berths (B81 Q6), the references | One first solve each body (home ~1 h, B121) |
| 7 Craters stamped on wet ground too (Q3 alternative) | ~half the home land tiles (0.63 kept craters a tile, review B ARITH), lakes on rims, deltas (B122), the far list, the stands, the references | Weeks of research first |

- **B71**: every pinned stand whose ground moves is shown beside its frozen reference; better re-freezes, worse is a defect.
- **The input word** folds the artifact digest and the version only (`tile.rs:73-98`). The fine family reads solve words
  (gravity, pressure, age, the land's). The shard cannot fold B141's words digest alone: the client recomputes the artifact
  digest (`artifact.rs:2150-2176`, which covers no words) and keys its disk cache by the same input word
  (`bins/src/disk_cache.rs:495-505`). At the next generator change the artifact folds the words digest (16 bytes in the
  artifact: an SL6 ask then). Until then registered: a word change that moves the fine family but no row is UNMEASURED.

### 4.4 Cost

| Item | Number | Status |
|---|---|---|
| A wet 128 m tile; a wet 16 m tile | 3.2–6 s (B92, B93), 5.5 s bench; 3.7 s (B96) | MEASURED |
| The transient | +15–30 % of a wet 128 m tile | ESTIMATE |
| A dry tile | 1–3 s: the setup stays, the rounds end at one | ESTIMATE (setup share UNMEASURED) |
| The crater field | a few million profile evaluations, < 0.5 s a tile; the tables once per process, seconds | ESTIMATE |
| The land rebuild on the shard | once per world version per body | UNMEASURED (§5 step 5) |
| The whole moon | 128 m: 486 × 1–3 s = 8–24 core-min; 16 m: 27 744 × 1–3 s = 7.7–23 core-hours (never planet-wide, B95 item 3) | ARITH on ESTIMATE |
| The desert world | 128 m: 52–155 core-hours (the advance calculation, B86 item 6, on F6's share); 16 m whole: 3 300–9 900 core-hours, so never | ARITH on ESTIMATE |
| A `FINE_VERSION` bump | every stored home 128 m tile × 3–6 s on first want (count read from the store at the build) | ARITH |
| The generator change (Q2) | every body's first solve, then every fine tile | home ~1 h (B121) |
| A dry tile's bytes | — | UNMEASURED |
| Several bodies' shards solving on one machine | the solve's share of the cores (F6); the window's late frames re-measured (B117 item 2) | registered |
| Orbit over an unsolved body; the login screen | the rung-12 ring never completes (B125's open item; B123 item 2) — now on every body a player reaches | registered |

---

## 5. The bench

Bench only; no game change and no gate before the owner's word (B74, B177).

1. **The home census.** On the pinned stands (hull 17's hills, hull 19's valley, the belt) and over all stored tiles: zero-rain
   land rows (`seasons/chain.rs:1326-1331`), points with `Q = 0`, rises at their floor, links with `τ > 5 Gyr`; the diff of
   item 1 (must be nothing), of the transient (tiles, links, lakes' spill), of the 16 m form (largest and RMS change). An ice
   world with air if THE world holds one near (review B m13). A hyper-arid edge, if any, shown from the side.
2. **The dry tiles.** The moon's and the desert world's pinned stands (`stands.rs:122-147`), with a partial tile at a moon face
   edge: relict tiles equal S; the steepest link; node means against rows PER NODE; time; no word overflows.
3. **The crater family.** First read: Neukum et al. 2001 Table 1, Fassett & Thomson 2014, Fassett et al. 2018, Pike 1977's depth
   definition, Pike 1980, Collins et al. 2005, Whipple 2001, Royden & Perron 2013. Then on the moon:
   - `N(>D)` from 32 m to 16 km against the readings of §3.4 item 7, with and without the cookie-cutting;
   - the visible count (`K < K_v`) against Apollo 15's 2.2 %, and at 1 km against Hartmann's line;
   - `d/D` against Minton's eq. 8; the step at 16 384 m against the macro record;
   - the desert world's count; the share of Minton's degradation sum carried by craters under the screening floor (Q5);
   - the census (links over 35°, 45°, 63°, 79°; pits; spikes; how often the talus binds), P-BAND's extremes.
4. **The macro craters' finer part** on the moon's largest bowls.
5. **The land rebuild's cost** on the shard (decides the interim inputs of Q1 and Q2).

**Pictures** from the side (B93) at 2 m, 2 km and 60 km eye heights; each stand: today's octaves, the curve alone, the curve with
the craters; every caption "no far shadow"; the safety net's border on the dry stands (review A 13); one flight leg per body
through rungs 4–13 under the eye's rule (B27).

**Gates** (on the owner's word): G-SEAM blocking — a moon face edge, a cube corner, a partial tile, and a mixed stand (steady and
relict links) if step 1 finds one (review B finding 7); G-MEAN per node at each switch; P-BAND; the same bytes on 1 and 14 cores
(B64); G-NO-DRIFT on the decoded tile (the shard alone solves, so the server pin gate on two machines); B39's halved readings (the
table's step, the transient's rounds); G-GRID on the crater centres; the empty far-list path.

**Measuring sticks** (outside the repo, readings only, B79 Q1): LOLA/SLDEM2015 slopes at 64–512 m on mare and highland; the
Apollo 15 size distribution (Minton et al. Fig. 2); HiRISE/CTX DTMs (Mars, an imperfect dry-with-air stick); Meteor Crater.
Their availability and licences are UNVERIFIED.

---

## 6. The owner's questions

★ RULED 2026-11-03 as B179: every recommendation below (Q4 after the owner's clarification: one formula for every realm with
terrain; the drawn rungs finer than 16 m read the solved shape, the surface gives the finer look).

One by one; each answer changes the work.

- **Q1 — The fluvial form where little or no water reaches.** RECOMMENDED: the joint law's transient by the landscape's time
  (§3.2): continuous in the water, the start ground exactly at none, `t_L` = the body's age as a NAMED INTERIM until each node's
  time is stored at the next generator change. Price: +15–30 % a wet tile (ESTIMATE); home tiles move only at relict links
  (counted in step 1); the settle law's convergence with a front is benched. Alternative: the exact-zero rule of revision 1 as a
  NAMED INTERIM: cheaper and the same on the moon and the desert world, but a registered landform seam on hyper-arid patches and
  between mixed tiles.
- **Q2 — One crater law at both levels.** RECOMMENDED: the fine family by §3.4–§3.6 (production by the published shape, flux
  degradation, the tolerance window, cookie-cutting, no cap, Pike in units of `D_t`), benched first; the macro takes the same
  laws and stores its crater record and the per-node words at the next generator change. Price: every body's first solve again
  (home ~1 h) and every fine tile; the home macro craters 3.5 times shallower; until then a registered step at 16 384 m in
  `N(>D)` and in the complex shapes, and the shard rebuilds the land. Alternative A: the fine family keeps the macro's laws (−2,
  the 5 % cap, Pike's lunar complex law): no world move, but the cap decides the moon (a NAMED INTERIM), complex craters stand
  2.8–3.3 times deeper than the bowls just under `D_t`, and young ground gets 27 times too few 64 m craters. Alternative B: no
  fine craters until the generator change: the dry bodies' fine ground is the curve alone, smoother than today's octaves.
- **Q3 — Craters on ground that water shapes.** RECOMMENDED: craters enter the start ground on every body and the transient
  decides where they last (relict ground only); none under standing water (a NAMED INTERIM). Price: home tiles move only on
  relict cratered ground (UNMEASURED). Alternative: craters stamped on wet ground too, after researching the three missing laws
  (the water column's screening, burial, a new hollow's fill by W11 or the water fill): weeks, and about half the home land tiles,
  lakes, deltas, the far list, the stands and the references move.
- **Q4 — The 16 m form (amends B96 item 1's wording).** RECOMMENDED: the start plus the law's change finer than 128 m (§3.7).
  Price: every stored 16 m tile moves by up to ~2.5 m (`L2_VERSION` 8); the on-foot references re-compared (B71). Alternative:
  B96's form, under which relict ground carries an unsharp mask of its 128 m ground, a form no law makes; or a per-point weight
  by the steady share, which keeps the wet bytes and leaves a sub-metre step at every front.
- **Q5 — Impact degradation under air.** RECOMMENDED: the same impact degradation on every rock surface (the flux is the body's
  chronology; the screened impactors' share is read in step 3); the screening floor a NAMED INTERIM. Price: the desert world's
  craters degrade like the moon's above 330 m. Alternative: no degradation under air until a law (revision 1): with no form
  decaying, the window has no end, so the desert world draws a field of fresh bowls bounded only by cookie-cutting.
- **Q6 — The geometric gate.** RECOMMENDED: a headless census of every round body's node in THE world now (no solve), then the
  cure (tiles in rung cells) designed and built before the base freezes; registered now. Alternative: cure it inside this step
  (a change to the generic tile machinery; the step grows by the cure's design and review).
- **Q7 — The noise octaves on a body whose levels apply.** RECOMMENDED: after your look at the pictures (B79 Q4), retire them at
  once from every rung and from the rough field (the safety net) of such a body. Alternative: retire them only where tiles are
  held: a kilometre-scale step at the edge of solved ground while a place loads (B86 item 7's defect) and octaves wider than a
  node at the rung 12 → 13 hand-over.

---

## 7. Answers to the reviews

**Review A (rules).**

| Id | Answer | Where |
|---|---|---|
| A1 BLOCKING saturation is a cap; D empties the moon | ACCEPTED. No cap at the fine level; the window by the degradation law with a numerical tolerance; cookie-cutting; 5 %, Hartmann's line, Apollo 15 READINGS; NAMED INTERIM if the bench fails; revision 1's "the lunar equilibrium's shape" sentence withdrawn | §3.4, Q2 |
| A2 the zero-water rule is a switch | ACCEPTED. The continuous form by the landscape's time; revision 1's rule offered only as a registered interim | §3.2, Q1 |
| A3 "wet tiles do not move" contradicted | ACCEPTED. The only byte-identical claim left is the gate cure's; what moves, item by item, with lakes, far list, stands and B71 | §4.3 |
| A4 pits, sea floor, pristine bowls on wet ground | ACCEPTED in substance: option (a) made continuous by the transient (no switch at `q > 0`); under standing water a NAMED INTERIM; option (b) is Q3's alternative | §3.8, Q3 |
| A5 the geometric gate | ACCEPTED. §1 corrected; registered now; the census sizes a cure the ruling demands | §1, §2.1, Q6, §8 |
| A6 the Moon's κ everywhere | ACCEPTED. κ scaled by size and by the flux; the Moon the calibration body of `κ_1km`; the 0.8–5 km range stated | §3.4 item 3 |
| A7 the screening is a two-point fit | ACCEPTED. "Fitted through Earth and Venus"; a NAMED INTERIM; a published entry law owed | §2.4, §3.4 item 2, §8 |
| A8 Q5's depth share; the fresh stamp | ACCEPTED. The degraded profile at the record's age, less the macro's own stamp of that profile | §3.6 |
| A9 the axisymmetric bound; annulus weights | ACCEPTED. Implicit step; `Δτ ≤ Δx²/4` if explicit; annulus-weighted relax; B47-form tolerance | §3.5 |
| A10 the repose as a `min`; overlaps | ACCEPTED. Scree its calibration body; conserving talus on the summed field | §3.5 |
| A11 the band | ACCEPTED. P-BAND first; B55's per-tile range or a bound by construction, asked only if it fails | §4.1 item 6 |
| A12 versions; the input word | 1 ACCEPTED (a bump only where bytes move). 2 PARTLY: the client recomputes the artifact digest and keys its disk cache by the input word, so the shard cannot fold B141's digest alone; registered, an SL6 ask at the generator change | §4.3 |
| A13 the octaves at the safety net and far rungs | ACCEPTED | Q7, §5 pictures |
| A14 icy airless moons; airless bodies with water | First PARTLY: degradation's domain is rock, icy gardening OUT and registered, but the generator holds no icy-surface word. Second REFUSED as stated: an airless body holds no water (`charter.rs:406-418`); the ice world WITH air is the live case (review B m13), in step 1 | §3.9, §5 |
| A15 one retention, two rains | ACCEPTED. Registered and measured; gone when the generator change stores the retention words | §3.4 |
| A16 the lunar chronology everywhere | ACCEPTED. Registered (a per-system flux law, the Moon its calibration body) | §8 |
| A17 smaller inaccuracies | ACCEPTED. B23 item 3 not HR4; the 16 m start is the drawn 128 m ground; F6, B91/B117 and "never completes" registered | §1, §3.1, §4.4 |

**Review B (technical).**

| Id | Answer | Where |
|---|---|---|
| B1 BLOCKING the ages erase the moon's craters | ACCEPTED. Degradation by the flux from each crater's own age, the window by the tolerance. PARTLY on the fix: no regime split and no uniform τ draw (an inference, and a split on a cap that no longer exists): one law | §3.4 items 3–4 |
| B2 one κ at every size | ACCEPTED. `κ_eff(D) = 5.5·(D/1 km)^0.9`, flux-weighted, the calibration range stated | §3.4 item 3 |
| B3 Minton's per-crater function is not a tile law | ACCEPTED. Closed forms only (visibility, `d/D`, the equilibrium as readings) | §3.4, §3.5 |
| B4 the size distribution below 1 km | ACCEPTED. The NPF's own shape; Hartmann's line and Apollo 15 as readings | §3.4 items 1, 7 |
| B5 Pike's complex law jumps at `D_t` | ACCEPTED; PARTLY on the fix: the law in units of `D_t` (exact on the Moon) instead of the join (changes the Moon's law by 27 %); the macro moves at the generator change | §3.5, Q2 |
| B6 the 16 m operator | ACCEPTED: the start plus the law's change; box means nest exactly | §3.4, §3.7, Q4 |
| B7 mixed wet/dry | ACCEPTED: the transient is continuous; a node with no steady link keeps its rise and leaves the Gaussian; G-SEAM on a mixed stand; rows counted. PARTLY on "membership by the node's own row": that is a switch, not taken | §3.2, §5 |
| B8 `U = 0` holds on the moon only | ACCEPTED. The `U = 0` argument withdrawn (at `Q = 0` the rise does not enter); the dry raised range OUT by name; the plate clock row corrected | §3.2, §3.9, §3.10 |
| B9 craters on a drainage that never saw them | ACCEPTED. Craters in the start ground before F, as the macro; changed tiles stated per option | §3.8, §4.3 |
| B10 the threshold per profile | ACCEPTED. Relax at formation (annulus weights), then one conserving 2-D talus inside the margin | §3.5 |
| B11 the stability bound | ACCEPTED in substance (implicit step; `Δx²/4` if explicit). PARTLY REFUSED on "not a limit that is a law": B23 item 1 names "the stability bound of a time step" | §3.5 |
| m1 §2.3's ARITH | ACCEPTED; corrected; `q = 0` tested before any logarithm | §2.3, §3.2 |
| m2 the radius range | ACCEPTED; 161.7 km; the 200 km body nests; the 2¹¹ need | §2.1 |
| m3 the sea-test list; the minimal datum | ACCEPTED; the minimal form recommended, the split registered | §2.2, §4.1 |
| m4 partial tiles | ACCEPTED; in G-SEAM | §2.6, §5 |
| m5 G-MEAN statistic | ACCEPTED; per node | §3.4, §5 |
| m6 Pike's depth definition | ACCEPTED; read before the build; registered | §3.5, §8 |
| m7 the step at 16 384 m | ACCEPTED (as A15) | §3.4 |
| m8 Q5's scale | ACCEPTED (as A8) | §3.6 |
| m9 lower bounds | ACCEPTED; two cells (32 m); box means below; on foot stated | §3.4 |
| m10 determinism | ACCEPTED; fixed order, one power, pure tables, a Poisson process by small cells, G-GRID | §3.4, §5 |
| m11 costs | ACCEPTED; the 16 m whole-body rows; the bump; the redundant `L2_VERSION` | §4.3, §4.4 |
| m12 the empty far list | ACCEPTED; tested | §4.2, §5 |
| m13 ice worlds with air | ACCEPTED; in step 1 | §5 |
| m14 the desert world's plate clock | ACCEPTED | §2.6, §3.10 |
| m15 the desert world's radius | ACCEPTED; ladder ≈ 7 343 km | §2.6 |
| m16 macro-crater degradation | ACCEPTED (as A8) | §3.6 |

---

## 8. Registrations owed (DEFERRED, written at the build or on the owner's word)

1. **The geometric gate** — WHAT: tiles in rung cells, not node powers of two; WHERE: `fine/l1.rs:87-95`, `fine/level.rs:112-132`;
   WHEN: before the base freezes.
2. **The screening floor** (NAMED INTERIM) — WHAT: a published entry law reading the body's air; WHERE: `craters.rs:93-102`,
   `:190-199`; WHEN: before the surface laws are judged on the desert world.
3. **`t_L` = the body's age** (NAMED INTERIM) — WHAT: each node's erosion start stored server-side; WHERE: `solve.rs:890-957`,
   the artifact store; WHEN: the next generator change.
4. **The macro's crater laws** (the 5 % cap, the −2 slope, Pike's lunar complex law, point stamps) — NAMED INTERIMS until the
   generator change takes §3.4–§3.5 (Q2).
5. **The lunar chronology on every body** — a per-system flux law owed, the Moon its calibration body.
6. **No fine crater under standing water** — the water column's screening and the sea floor's burial (the sea floor's family).
7. **Icy-surface degradation and the dry raised range's fine form** — OUT (B178 Q9 and §3.9).
8. **Pike's depth convention** — checked before the build; the macro moves with it if it changes.
9. **The one-rain step at 16 384 m** — until the retention words are stored.
10. **The input word against B141's words digest** — an SL6 ask at the generator change.
11. **"Never completes" on every body; several bodies' solves on one machine** (B125, B123 item 2, F6, B117).
12. **The datum split** — hygiene, after the minimal form.
13. **HR5** — the new Tier-A code at 100 % by the base freeze (B177).
