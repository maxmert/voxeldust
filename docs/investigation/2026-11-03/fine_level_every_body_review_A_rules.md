# Review A (rules and rulings) of "The fine level on every body" — revision 1

Reviewer A, 2026-11-03, branch `perf` at `15024ca`. A review of documents only: no code was written, nothing was built or run,
no store was opened. The draft reviewed is `docs/investigation/2026-11-03/fine_level_every_body_design.md` (revision 1).

**Read for this review.** CLAUDE.md (HR1–HR6, SL1–SL10). `owner_decisions_2026-09-22_believability.md`: B16, B21–B23, B38,
B41, B77–B99, B104, B118–B123, B140, B141, B176–B178. `owner_decisions_2026-09-16_terrain.md` T9.
`owner_decisions_2026-09-12_frozen_patches.md` F1, F2, F7. The ground step design's caps list
(`2026-10-02/ground_step_design.md` §6) and its K9. The surface design's OUT list (§3.5). DEFERRED item 22 (the frozen patch).

**Code read to check the draft's citations.** `fine/read.rs:95-145`; `fine/l1.rs:1-640`, `:1425-1925`, `:1960-2055`;
`fine/refine.rs:50-95`, `:400-485`; `fine/l2.rs:100-210`; `fine/tile.rs:20-100`; `artifact.rs:155-170`, `:255-275`,
`:1395-1520`, `:2075-2200`, `:2340-2420`; `body.rs:1440-1520`; `craters.rs:60-550`; `solve.rs:55-150`, `:2915-2935`,
`:3268-3335`; `climate.rs:45-70`, `:725-845`; `seasons/chain.rs:1295-1340`, `:1430-1442`; `gf.rs:1-330`;
`bins/src/fine_source.rs:455-480`, `:1435-1446`; `client/src/artifact_book.rs:195-300`, `:440-470`;
`client-render/src/terrain.rs:3785-3800`; `seed/src/ladder.rs:60-80`; `macro_lattice.rs:70-112`; `fine/level.rs:112-132`;
`bins/src/stands.rs:45-145`. The citations the findings rely on are listed at the end. Almost all of them hold.

---

## Findings

### 1. BLOCKING — The 5 % saturation is a ceiling, not a law, and adding degradation on top of it empties the moon's small craters

**Draft:** §1 (row T9/B23/B38: "The saturation cap and the threshold slope are limits that ARE laws (B23 item 1)"); §3.4 ("the
saturation at 5 % of geometric … a limit that is a law"); §3.5 ("This is the lunar equilibrium's shape of the record, not a
stand-in"); Q3.

**Rules:**
- B23 item 1: *"Every clamp, ceiling and floor inside an operator … Each one goes, or the law it stood in for replaces it … A
  limit that IS a law stays, named with its law and its calibration body."*
- T9: *"A band that stands in for a missing law is a defect: the law is owed."*
- B38 item 3: *"it must be the RIGHT law: published, applied as its source states it."*

**What is wrong.**
1. `density_per_km2` (`craters.rs:176-186`) takes `produced.lesser(saturated)`. The 5 % share is the Moon's highlands'
   MEASURED equilibrium (Hartmann 1984; `EMPIRICAL_SATURATION_SHARE`). That observed equilibrium comes from production minus
   erasure. Gault's geometric limit is geometry. The 5 % is a reading of the Moon, used as a ceiling on every body.
2. On the moon the ceiling decides the whole result. The home system's age is 5 Gyr (`home.rs:96`). ARITH:
   `N(>1 km) = 5.44·10⁻¹⁴·(e^{34.65} − 1) + 8.38·10⁻⁴·5 ≈ 61` per km² against the cap's 0.077, so the cap binds about 790-fold.
   The code's own test says so (`craters.rs:533-546`: "the cap binds"). Both terms share the −2 slope, so it binds at every
   fine size. The moon's fine crater count is the cap's number, not the laws'.
3. The draft adds D, the degradation law (Fassett & Thomson's κ, or Minton et al. 2019). The equilibrium comes out of exactly
   that law, together with crater-on-crater erasure; Minton et al. 2019 is a model of it. By B23 item 1 the cap must go once
   its law arrives, or be shown not to bind. The draft keeps both.
4. Keeping both is inconsistent, and it reverses §3.5's claim. The count is capped. But each crater's age comes from
   `formation_age_yr` over the UNCAPPED production, which the late bombardment's tail dominates. ARITH:
   `N(3 Gyr)/N(5 Gyr) ≈ 0.0026/61 ≈ 4·10⁻⁵`, so almost every stamped crater is older than 4.5 Gyr. At κ = 5.5 m²/Myr over 4.5 Gyr,
   `τ = κt/R²` is at least 1 for every crater under about 1 km (R ≈ 500 m), so D flattens them. The visible craters from 64 m to
   about 1 km would number almost none: about 10⁻⁶ of the stamped count is younger than 100 Myr. Apollo 15's equilibrium,
   which §5 step 3 itself quotes, is 2.2 % of geometric at 10-50 m radii. The composition as written would draw a moon that is
   smooth below about a kilometre, not "the lunar equilibrium's shape".

**Precedent, stated fairly.** The ground step design's caps list (§6 row 18) marked the saturation "STAYS (Hartmann 1984)".
That list was written before a degradation law was in the design, and no ruling took that row on its own. B23 item 1 takes
precedence over it.

**Fix.**
- At the fine level, take the density from the production law alone. The equilibrium then comes from the degradation and
  erasure law (Minton et al. 2019's whole model, with its "cookie-cutting"). Keep the 5 % as a reading, as G-CRATER is.
- To keep the per-tile cost bounded without a cap, stamp only the craters the degradation law leaves a form to. Their count is
  the production over the window the law gives each size. Fold the net volume of the older ones into the mean. A numerical
  tolerance for a form fully diffused away is not a cap, just as the ejecta's exact zero past its reach is not.
- If Minton et al. fails the bench, register the cap as a NAMED INTERIM in DEFERRED, give the owner its price (it decides the
  moon's whole result), and stop calling it "a limit that is a law".
- Correct §3.5's sentence, and add a reading to §5 step 3: the visible count of 64 m-1 km craters against Apollo 15's
  equilibrium, with and without the cap.

---

### 2. MAJOR — The zero-water rule is a switch at exactly Q = 0: in effect the per-body exception the owner rejected

**Draft:** §0 items 2-3; §2.3 ("the unique choice"); §3.2; Q1.

**Rules:**
- B178 item 11: *"Today's gate on a sea … is a DEFECT to cure, not a scoped exception"*.
- B23 item 3: *"The same laws make every planet and moon"*.
- B38 item 3 (as in finding 1).

**What is wrong.**
1. The form B80's rounds solve does not depend on how much it rains.
   - In the code each point stands at `S = (U/(K·Q))^(1/n)` (`l1.rs:452-466`), with `Q = A·R`, and the rounds solve each node's
     `U` so that its mean meets its row (`l1.rs:495-506`).
   - Scale every node's rain by c and the solved `U` scales by c. Every slope, and so every height, is the same.
   - The form therefore depends only on how the rain is spread and on the drainage area, at 1 mm/yr as at 1 000 mm/yr. The only
     limit is the floor `f64::MIN_POSITIVE`, far below any real rain.
2. The draft's rule (§3.2) gives the smooth start ground only where `Q` is exactly 0. So the landform switches from fully cut
   valleys to no fluvial work between "the rain rounds to 1 mm/yr" and "the rain rounds to 0". The rounding is real: the chain
   rounds the rain to whole millimetres, `(node_rain + 0.5).floor()` (`seasons/chain.rs:1325-1330`), and class 0 decodes to
   0 mm (`l1.rs:79-84`).
3. That is not a law continuous in its driver. It fires on every point of a body where `rains` is false, and on almost no point
   of any other body. It is the charter's water and air words in disguise, the very charge the draft rightly makes against
   `applies` (§0 item 1).
4. It is not hypothetical on wet bodies. The game's climate (generator 27, the seasons chain) has NO rain floor. It clamps at
   0, not at `P_MIN_MM_YR` (`seasons/chain.rs:1325-1330`), and its test asks only that more than 90 % of land nodes rain
   (`:1438-1442`). A hyper-arid patch about five nodes or more across with no inflow (the Gaussian read reaches 2.45 nodes,
   `l1.rs:63-64`) would stand as the smooth curve inside a fully dissected landscape. That is a landform seam made by a
   threshold. B81 item 3 says no seams, and B21 warned against exactly this kind of special rule.
5. The real cause sits deeper. The fine level assumes the steady state whatever the rate; it never asks whether the landscape
   had the time to reach it. The macro solve already has the law that asks: "the landscape's time" (B37, B45, B46).

**Fix.**
- Make the fine level's fluvial form continuous in `Q` by the law that decides whether the steady state is reached: the joint
  law's response time for the link against the time since the ground was last raised, which the macro solve already holds
  (B46). The start ground then stands where the response time exceeds it, and Q = 0 is that law's limit, not a branch.
- If that is out of this step's scope, state the discontinuity in the draft and measure it: count the zero-q points on the home
  planet (already in §5 step 1), and show the edge of a hyper-arid patch from the side. Put it to the owner as a registered
  interim beside Q1.

---

### 3. MAJOR — "Wet tiles stay byte-identical" is contradicted inside the draft, and the change reaches further than it says

**Draft:** §0 item 3 ("so the wet bodies do not move"); §3.7; §4.3 ("only the tiles with a kept crater (or a zero-water point)
change bytes … which is G-WET-SAME's proof"); §5 step 1; Q2; Q8.

**Rules:**
- B71: *"a change that improves them re-freezes them (side by side … the owner sees the pairs); a worse picture is a defect"*.
- B81 Q6: *"a tile live under a standing body moves the body with the ground over the 0.5 s ramp"*.
- B19: the gate *"stands on solved land"*.

**What is wrong.**
1. Q2 recommends craters on the home planet, which moves its tiles (§3.7, §4.3). §0 item 3 says the wet bodies do not move.
   G-WET-SAME (§5 step 1) covers items 1-3 only; §4.3 cites it as proof for the whole change.
2. Items 1-3 are byte-identical only where no home point has `Q = 0`. As finding 2 shows, the game's chain allows zero-rain land
   nodes. The draft marks this UNMEASURED but still states the conclusion in §0.
3. A crater on the home planet changes more than its own tile:
   - B115's lake spill reads the 128 m raster (`spill::raster_passes`), and the lakes' fine levels are solved together (B115,
     FINE_VERSION 10). A crater on a lake's rim moves that lake's spill, so its level, every tile of the lake and B116's far
     lakes list (an SL6-approved crossing) all change.
   - B122's deltas lay the lake records' rock onto the cratered floor.
   - The pinned stands and the berths (hull 17, hull 19, hull 20, the login stand) and the frozen references (B32, B71) may
     move.
   §4.3's scope ("only the tiles with a kept crater") is too narrow.

**Fix.**
- State G-WET-SAME as the gate for items 1-3 only, its premise UNMEASURED.
- Make §0 item 3 conditional on Q2's answer.
- Add to §4.3: the lake-spill and far-list path, the stands and berths (B81 Q6), and the re-freeze of the home references under
  B71 if Q2 is yes.

---

### 4. MAJOR — Craters on wet ground make closed hollows the water laws do not fill, the sea floor gets craters only air screens, and kept craters stand pristine

**Draft:** §3.1 ("so rivers and lakes read the cratered ground"); §3.4 (the retention reads rain); §3.7 (home planet); Q2; Q4.

**Rules:**
- B21 item 2 (the FILL pass: *"each lake to its level"*).
- B22 Q3 (still water in hollows: accepted).
- W2 (*"a dug hollow BELOW a connected water's level FILLS"*).
- W11 (one lake mechanism, by the budget).
- B84 (*"THE 128 m LEVEL IS THE LAW ALONE"*; MEASURED *"the law leaves no pit"*).
- T9 (a stand-in for a missing law is a defect).
- B23 item 3.

**What is wrong.**
1. **Pits.** Today the 128 m law leaves no pit on a wet body (B84). A crater stamped after F is a closed hollow under rain. The
   water map (`water::raster_water`) and the lakes (`Waters`, B115) read only the 8 km world's standing waters and the carved
   rivers, so no lake forms in a new 128 m hollow. "Rivers and lakes read the cratered ground" is true of the rivers' routing
   and not of the lakes. The result is a dry pit under rain: a new defect class on the home planet.
2. **The sea floor.** 78 % of the home planet is sea floor. The screening reads only the air's pressure. No law screens by the
   water column, though small impacts into deep water do not crater the floor. The denudation that sets retention reads the
   RAIN (`craters.rs:337-350`), which is a subaerial law. Under the sea the governing process is burial by sediment. Both laws
   would be applied outside their domain.
3. **Pristine bowls.** With Q4 OUT (no degradation under air) a kept crater on the home planet stands as Pike's fresh bowl
   until its retention time ends, then vanishes. The keep-or-drop of the retention clock stands in for a degradation law (T9).
   On the steady fluvial ground (B80) such a crater is a transient overlaid on a form that by its own law keeps none. The
   draft calls Q2's alternative "two rules where one would do", but under the ruled method the alternative is the ONE rule;
   the recommendation adds a second rule (the overlay).

**Fix.** Do not recommend Q2 "yes" as written. Either:
- (a) recommend the alternative (the steady state keeps no transient) for the fine families on ground the fluvial law shapes,
  with the reason stated; or
- (b) keep Q2 but name the three missing laws, each with a source and a bench reading: the water column's screening, burial
  under water, and the fill of a new closed hollow by the budget (W11) or its wait for the water fill (B99 step 4).

Under either, the airless and dry bodies (the step's purpose) are untouched.

---

### 5. MAJOR — The geometric gate stays, so "every planet and moon" is not met, while §1 claims it is

**Draft:** §0 item 1; §1 row B178 ("Every body gets the 128 m and 16 m levels"); §2.1 (the second gate, its 200 km example);
§4.1 item 8 ("not cured in this step unless Q6 says so"); Q6.

**Rule:** B178 item 11: *"ONE MACHINERY, ONE GRANULARITY FOR EVERY BODY — the fine level (128 m and 16 m) solves on every
planet and moon"*, and the gate is *"a DEFECT to cure, not a scoped exception"*.

**What is wrong.**
- `FineWork::new` and `FineBook::new` still return `None` where `cells_per_node_shift` finds no power of two (`l1.rs:87-95`;
  `fine_source.rs:466-470`). The draft's own ARITH shows a 200 km body fails (a 7 168-cell node, 56 rung-7 cells).
- The ladder snap guarantees 2¹³ only from about 323 km up. THE world holds 910 358 moons (B138), so bodies under 323 km whose
  `N` lacks the factor are almost certain to exist.
- Those bodies would keep today's noise octaves: a scoped exception by size, the same shape as the sea gate. §1's compliance
  row is false while §4.1 item 8 stands.

**Fix.**
- Correct §1: B178 item 11 is met only for bodies whose node nests, until Q6 is cured.
- Register the gate in DEFERRED now, with WHAT (tiles in rung cells, not node powers of two), WHERE (`level.rs`,
  `cells_per_node_shift`) and WHEN.
- Keep Q6's census, but frame it as sizing a cure the ruling already demands, not as deciding whether a cure is needed.

---

### 6. MAJOR — The Moon's κ as a fact of every airless body, outside the size range it was measured on

**Draft:** §1 row B41 ("The Moon fixes the airless diffusivity only if no law computes it"); §3.5 (option (i)); Q3's fallback
("else use κ ≈ 5 m²/Myr, the Moon its calibration body (B41)").

**Rules:**
- B41 item 2: *"A law reads only the body's own facts … an Earth place only measures the one constant a law cannot compute
  yet — its CALIBRATION BODY."*
- B38 item 3 (applied as its source states it).
- T9.

**What is wrong.**
1. κ is not a constant of a law. It is an OUTCOME at one body: the Moon's impact flux, its gravity and its regolith, averaged
   over about 3 Gyr. Using 5 m²/Myr on an airless moon of another star system with another flux is the Moon's number used as
   that body's fact. B41 forbids exactly that.
2. Fassett & Thomson measured it on craters 0.8-5 km across. The draft applies it from 64 m to 16 km. The ground step design's
   K9 already called that use "an extrapolation", and the measured diffusivity depends on scale; Minton et al. 2019 explain why.

**Fix.**
- Keep Q3's bench of Minton et al., whose law reads the body's own production and screening.
- If it fails, either scale κ by the body's own production against the Moon's (the Moon then a calibration body of a law), or
  keep D OUT and registered on airless bodies too, as Q4 does under air.
- Never the bare Moon value everywhere.
- State the 0.8-5 km range as the source's.

---

### 7. MAJOR — The screening law becomes decisive at the fine level, yet it is a two-point fit whose premise Earth's record contradicts

**Draft:** §3.4 ("the screening `250 m·(p/101 325 Pa)^0.55` (Earth, checked on Venus)"); §2.5 (the screening floor column);
§3.6 (the desert world's craters "of 330 m and up"); §3.7.

**Rules:**
- T9 (*"COMPUTED … by a published law with a stated calibration body"*).
- B38 item 3.
- B23 item 1 (a floor inside an operator goes or its law replaces it).

**What is wrong.**
1. In the code the exponent is *"fitted through Earth and Venus"* (`craters.rs:100-101`). "Checked on Venus" is therefore
   circular: Venus is one of the two points of the fit. It is not a published law.
2. At the macro level it never bound: its floor stays under the 16 384 m crater floor up to about 2 000 bar (ARITH: `250·p^0.55 = 16 384` at p ≈ 2 000 atm).
   Here it sets the lower bound of the whole crater family on every body with air: 250 m on the home planet, 330 m on the
   desert world.
3. Its premise, *"the smallest fresh craters on Earth … a few hundred metres"* (`craters.rs:93-96`), does not fit Earth's
   record. Fresh iron-impactor craters exist at 45 m (Kamil), about 110-180 m (Wabar, Kaali, Henbury, Odessa). These numbers
   are general knowledge, UNVERIFIED in this session.
4. A sharp floor is itself a floor in B23's sense. Real atmospheric screening is a gradual deficit that depends on the
   impactor's strength and speed.

**Fix.**
- Before the fine family reads it, research a published screening law (atmospheric breakup and filtering of the impactor
  population) with its calibration body, and bench it.
- Until then name the screening as an interim in DEFERRED, with its price: it decides every air-covered body's fine craters.
- Correct "checked on Venus" to "fitted through Earth and Venus".

---

### 8. MAJOR — Q5's finer part is scaled by a hand-made share, and is measured against a curve the solve no longer holds

**Draft:** §3.4 ("The macro craters' finer part"); Q5.

**Rules:**
- B38 item 4: *"no clamp, no tuning knob, no hand-made adjustment that makes a number match."*
- W16: *"a finer rung REFINES a coarser one and never CONTRADICTS it."*

**What is wrong.**
1. "Scaled by the share of the stamped depth its centre node still holds" is a constructed proportional rule, not a published
   law: an artificial change in B38's sense.
2. The draft already has a degradation law (D). A second rule for the same process (the depth share for macro craters, D for
   fine ones) is two rules for one process.
3. "Its exact profile less its node-sampled curve" uses the FRESH profile. The macro solve stamped each crater in its pass, then
   ran the talus (eight times on the moon at 0.70), the peak law and the rebound (`solve.rs:3323-3334` stamps in the pass). Subtracting the fresh
   stamp's own node curve adds a fresh rim the coarser level no longer holds. The finer level would contradict the coarser one.

**Fix.**
- Degrade each macro crater's finer part by D's law at the record's own `age_yr` (the record carries it, `craters.rs:477`).
- Take it against the rows' own curve at the crater, not the fresh stamp's node curve.
- On wet ground, follow finding 4's answer.

---

### 9. MINOR — The "stability bound" is a law-limit, but the one stated is the 1-D bound; and the 1-D talus does not conserve volume in axisymmetry

**Draft:** §3.5 (`Δt ≤ Δr²/(2κ)`, "a limit that is a law (B23 item 1)"; "relaxed … on the 1-D profile, conserving volume").

**Rule:** B23 item 1 lists *"the stability bound of a time step"* as a lawful limit. That classification is right.

**What is wrong.**
- On the axisymmetric form `κ(h_rr + h_r/r)`, the axis node updates by `4κ(h₁ − h₀)/Δr²`, so the explicit bound there is
  `Δr²/(4κ)`. The stated bound is the planar one, and the scheme would be unstable at the centre.
- "Half the excess down" on a radial profile conserves volume only with each step weighted by its annulus area (∝ r).

**Fix.** State the axisymmetric bound, or use an implicit or Hankel-transform solution. Weight the talus by annulus area.
B39's halved-step check needs its tolerance stated (B47's form).

### 10. MINOR — The threshold slope: lawful, but applied as a `min` that destroys rock, and checked before the stamps are summed

**Draft:** §3.2 (`h = min(base, h_receiver + tan 35° · link)`); §3.5 (each profile relaxed alone, then stamped additively).

**Rule:** B23 item 1 (*"the angle of repose"* stays). The ground step design's caps list row 16 scopes the 35° repose to
DEBRIS (scree, talus).

**What is wrong.**
- The angle of repose is lawful here. Name its calibration body as scree (`TAN_REPOSE_DRY`, `solve.rs:147`) for crater walls,
  not Burbank's fluvial threshold hillslopes.
- At Q = 0 with U = 0 nothing carries rock away, so a `min` that lowers a point deletes rock. The repose law moves it downslope
  (the macro talus conserves).
- Summing per-crater relaxed profiles can exceed 35° where walls overlap. B93's census (links over 35°/45°/63°) would show it.

**Fix.** Apply the conserving talus once to the summed field (as the macro does after each pass), or show by the census that
the clip never binds.

### 11. MINOR — The band must be a true bound before any tile is solved

**Draft:** §4.1 item 5 ("If they exceed it, the band takes the crater law's own bound").

**Rule:** B83 item 3: the band *"holds before any tile is solved and never changes in flight"*. B55: per-tile ranges *"only where
that shows a defect"*.

**What is wrong.** Additive stamps have no single-crater bound: nested and overlapping bowls sum, and so does Q5's finer part.
"The crater law's own bound" exists only if the summed field is provably bounded (finding 1's erasure law would supply one).

**Fix.** Derive the bound from the stamp model, or take B55's per-tile range, stated as such.

### 12. MINOR — Versioning: items 1-3 need no bump, one bump has a price, and the input word reads no solve words

**Draft:** §0 item 6; §4.1 item 6; §4.3; Q8.

**Rules:**
- F1/F2 as amended by B81 Q8 (*"it may move unbuilt ground; built ground never moves"*). This is kept: no frozen patch exists
  (DEFERRED item 22 is open; no game-track worktree exists, `git worktree list`).
- B86 items 2 and 5.
- B141.

**What is wrong.**
1. Today no dry body holds a stored fine tile (the gate prevented every solve), and wet tiles are claimed byte-identical. So
   items 1-3 alone move no stored tile. A FINE_VERSION bump for them re-solves every home tile on first want (about 138 624
   tiles; B86 estimated about 14 h on 7 cores for the advance calculation) and invalidates every player's disk cache (B86
   item 5), for identical bytes.
2. The input word folds only the artifact digest and FINE_VERSION (`tile.rs:88-98`). The new family reads charter words
   (pressure, gravity, age) and the land rebuilt from the solve words. These almost always move the artifact too, but not
   provably.

**Fix.**
- Tie the bump to the change that moves stored bytes (the craters, Q2), and say so in Q8.
- Fold B141's words digest into the fine input word, or state why every word the family reads moves the artifact digest.

### 13. MINOR — The noise octaves: Q7 must reach the safety net and the far rungs too

**Draft:** §2.1; §3.7 ("Noise octaves → curve + degraded craters at rungs 0-12"); Q7.

**Rules:** B16 / W16 (no shape change between rungs); B86 item 7 (the safety net's step is a defect kept out of the flight);
B79 Q4.

**What is wrong.**
- On a dry body the client's "rough" field, the safety net (`artifact_book.rs:195-300`), carries today's noise octaves. So
  does any rung the 128 m tile does not serve.
- Retiring the octaves only "where the fine tiles are held" leaves a full-amplitude step at the edge of solved ground. The
  octaves' bound is kilometre-scale, against the home planet's metres. It would also leave a 12 → 13 hand-over where the
  coarser rungs still carry octaves wider than a node.

**Fix.** Q7 should retire the octaves from the rough field and from every rung on a body where the levels apply, at once,
after the owner's look. Add the safety-net border to the dry stands' pictures.

### 14. MINOR — Two body classes the draft does not name: icy airless moons, and airless bodies with water

**Draft:** §3.5 ("An airless body is gardened by impacts"); §3.6 ("Icy-moon gardening and its regolith (F46)" OUT).

**Rule:** B178 Q9: *"icy-moon gardening … stay OUT, each named; none replaced by a stand-in."*

**What is wrong.**
- D with the Moon's rock-calibrated κ on an icy airless moon is a stand-in for the gardening Q9 keeps out.
- A body with `water_km3 > 0` and no air has a sea (so today's gate passes) but `rains` is false (`climate.rs:739`). Under
  today's code it already draws 35° cones (§2.3's mechanism). That case should be named; the cure fixes it.

**Fix.** State D's domain: rock airless bodies; icy bodies OUT under Q9. Name the airless-with-water case and give it a stand
in §5 if THE world holds one.

### 15. MINOR — One retention law reading two rains makes a step in the size distribution at 16 384 m

**Draft:** §3.4 ("the fine family reads the final rows' rain … not the macro record's pre-climate. This is a stated choice").

**Rule:** B23 item 3 (the same laws); B81 item 3 (one generic treatment).

**What is wrong.** The macro population reads `pre_climate.rain_mm_yr` (`solve.rs:3292-3301`). The fine family would read the
final rows' rain. Where the two differ, N(>D) steps at the macro floor.

**Fix.** Read one rain for both, or register the step and measure it in §5 step 3.

### 16. MINOR — The lunar chronology stands as every body's impact flux

**Draft:** §3.4 (the production law, "the lunar samples").

**Rules:** T9; B41.

**What is wrong.** Neukum's function is the Moon's own history. Applied unchanged to the desert world in another star system,
it is the Moon's flux as that body's fact. This was inert at the macro floor on wet bodies; the fine family makes it decisive.

**Fix.** Register a per-system flux law as owed (DEFERRED), with the Moon as its calibration body. This draft need not cure it.

### 17. MINOR — Smaller inaccuracies

- §1 cites HR4 for "no branch on a body kind". HR4 binds shard kinds and the `GridMapping` seam (G-IDENTICAL); the body-kind
  rule is B23 item 3.
- §3.2 calls the start ground "the macro curve" at both levels. At 16 m it is the drawn 128 m ground (`refine::steady`
  starts from `s.base`, "the drawn coarser ground", `refine.rs:400-440`).
- §4.4 omits the price of fine solves on every body's shard together on one machine. F6 says *"a SHARE of the cores, never
  all"*; B91 and B117 measured what far bodies' solves do to the frame. It also omits that B123 item 2's and B125's "never
  completes" (the login screen, the orbit ring) now applies to every body a player arrives at. Register both.

---

## Citations checked (the ones the findings rely on)

All of these hold. The line numbers are within a few lines of the draft's:
- `read.rs:105-112` (the gate and its comment).
- `artifact.rs:163` (`DRY_M`), `:266-269`, `:1407-1409`, `:1504-1511`, `:2083-2086`.
- `solve.rs:64`, `:107-115`, `:138-147`, `:2922-2930`, `:3276`.
- `l1.rs:79-95`, `:129-132`, `:196-201`, `:277-300`, `:343-371`, `:431-480`, `:495-506`, `:561-580`, `:1436-1477`, `:1498-1560`.
- `refine.rs:80-86`, `:409-480`.
- `l2.rs:113`, `:122-145`.
- `tile.rs:57`, `:68`, `:73-95`.
- `fine_source.rs:466-475`.
- `body.rs:1460-1478`.
- `artifact_book.rs:208`, `:276`, `:454`.
- `client-render/src/terrain.rs:3793`.
- `climate.rs:57`, `:739`.
- `craters.rs` laws (77-131), retention (300-397), population (406-470), stamp (484-523).

The eight readers of `applies` are confirmed by grep.

What the code shows that the draft does not use:
- The seasons chain has no rain floor (`seasons/chain.rs:1325-1330`; findings 2-3).
- The screening exponent is fitted (`craters.rs:100-101`; finding 7).
- The cap binds on the moon by the code's own test (`craters.rs:533-546`; finding 1).
- The macro no longer clips craters (`solve.rs:3224`: "no clip of the craters").
- `Gf`'s transcendental functions are built from IEEE-exact operations (`gf.rs:177-330`), so the proposed `Gf` table and
  stamps raise no drift question.

---

## What the draft gets right

- **The gate's diagnosis.** `applies` is the charter's water word in disguise, and its comment ("a law, never a flag") is
  wrong. The datum and the sea are one word in the fine solve, and `MacroSolve::datum_z` is the precedent for splitting them.
  All of this is verified.
- **The present code at Q = 0.** It is traced correctly: `q.greater(tiny)` gives slopes of at least e⁹, cut to tan 35°, so the
  ground becomes cones and B80's rise has no solution. The distinction between the `Q → 0⁺` limit and the `Q = 0` case is
  correct (finding 2 asks only that it be made continuous).
- **No new crossing (SL6).** The fine tiles' crossing is approved for every realm where the level applies (B81 Q3, generalised
  by B87 item 2 "ANY REALM" and B88's one path). The datum, the band and the geometry come from words both hosts hold (head,
  told charter, B140). Q5's record stays in the shard's store.
- **SL3 and HR3.** Each body's own shard solves, stores and ships its tiles through the one tile machinery; there is no second
  pipeline and no shard-kind match.
- **SL10 and B64.** Placement by hash of (seed, salt, octave, cell) with the stamp a function of the 3-D chord means two tiles
  agree on every crater by construction. G-SEAM is blocking; the gates include the same bytes on 1 and 14 cores and
  G-NO-DRIFT on the decoded tile.
- **T9.** Crater placement, size and age are draws of an impact history, which T9 allows by name.
- **SL5 and B79 Q1.** The benches use THE world's moon and desert world, never a variant. Moon, Mars and Earth data stay outside
  the repo as readings.
- **B178 Q9.** The OUT list is honoured (aeolian forms, ash, faults, maturity), and the desert world's thin result is stated
  plainly for the owner's look.
- **B97.** The creep is not brought back, and the reason is given.
- **Process.** Judged from the side (B93); "no far shadow" captions; flight legs under B27; tests and gates only on the owner's
  word (B74, B177); honest labels (UNMEASURED, UNVERIFIED) throughout.
- **F1/F2 as B81 Q8 amended them.** Built ground never moves: no frozen patch exists yet (DEFERRED item 22, slice 9), so a
  version bump moves only unbuilt ground. The draft says so correctly.
- **The law-limits.** The threshold slope and a time-step stability bound are correctly placed among B23 item 1's lawful
  limits, with the caveats of findings 9-10. The saturation is the exception (finding 1).
