# Low land drawn as small hills: the mechanism, and the law that should make it a plain (D-TERRAIN-20)

Research for ruling B253 ("Fix the issues we found"), read-only: the code read, the arithmetic done apart
(`scratchpad/lowland_law/est.py`), the sources read or their abstracts. Marks: [C] read in the code; [A] arithmetic;
[S] a source read, or its publisher's abstract; [2] a secondary restatement; [M] from memory, to check; [R] seen in the
renders (`docs/investigation/2026-11-13/graded_front.md` §10.5).

## 0. In brief

- The fine levels draw every land point as the joint law's EROSION steady state about its 8 km node's height: valleys and
  river exits under the row, ridges above it, the node's uplift scaled until the mean equals the row. The relief is about
  `(row − outlet) / HI′`, with `HI′` ≈ 0.19 by the code's own channel profile (2–5 for a basin). A low plain's outlets are
  its 8 km rivers' exits, set under the row by B94's depth `D = HI·Rf`, and `Rf` grows with the river's steepness index —
  largest exactly where the biggest rivers cross a plain. A 10⁴ km² river on a 10⁻³ slope gives hills of 127–186 m at
  1–2 km spacing; at 16 m the slopes reach the 35° threshold and the rock law bares faces (the walker's view) [A][R].
- Nothing at the fine levels builds dry ground up: the only fine deposition is a lake's (`bedrock_view`, `delta_fans`).
- A depositional plain is flat by MASS BALANCE and lateral spreading, not by stream power: the fine levels should draw it
  as a smooth graded fill with bankfull channels inset; the 8 km solve says where and how much (B77).
- RECOMMENDED: THE ALLUVIAL FILL — the steady form solved on the bedrock under the node's active fill `T` (the youngest
  uncut river, lake and basin packages of the world move's column), the fill laid back as the smooth 8 km surface with each
  node's level found so the fill's volume is `T × area` (the mean equals the row by construction), the ground the higher of
  the two, channels carved by the existing width law with banks at the fill's top. `T` comes from generator 30's column
  (B232, SL6 already YES); the fine tiles are solved on the shard and ship finished, so nothing new reaches the client.
  Today's world holds no lawful `T`: the cure belongs with the world move; it can be benched now on the bench worlds that
  carry a column (the graded front's `home_front8`).

## 1. The mechanism [C]

| Piece | Where | What it does |
|---|---|---|
| Steady form | `fine/l1.rs` `steady_pass` (~878), `round_slopes` (~903), `integrate` (~928) | each point = its receiver + `min((U/(K·k·Q))^(1/n), tan 35°)·link`; outlets held at their base; every height at or over its outlet, nothing laid |
| The mean held | `half_step` (~954) | `U ← U·((row−b)/(mean−b))^(n/2)` until no node's mean moves 5 m (`SETTLE_M`) |
| `U`'s read | `point_rises` (~863), `READ_SIGMA` 0.7, reach 2.45 nodes | each point's `U` the Gaussian of nearby nodes' `ln U`: a range's rise reaches ~20 km (a basin beside a range inherits it: m1034) |
| Base level | ~2047 | the first standing water down the 8 km receivers: the sea (0 m) for an inland plain |
| River exits | `exits_at_bed` (~2201), `bed_depth_m` (~2165) | a river leaves at `max(lower row − D, base)`, `D = HI·Rf`, `Rf = ks·ka^−θ(L^(1−p) − xc^(1−p))/(1−p)`, `ks = S·A^θ`, HI 0.194 (B94) |
| Sea outlets | ~732, ~1978 | where the smooth 8 km surface is at or under 0 the point is sea |
| Erodibility | `refine::BedLaw` | scales with `U`; the half step cancels it in the mean (it moves where relief sits, not how much) |
| 16 m level | `l2.rs` ~122–143, `refine::steady`, B96's zero-mean detail | the same law at 16 m: point areas 64× smaller, slopes to the cap, faces bared by the rock law |
| Game rule | `bins/src/fine_source.rs` (`Deltas`) | the steady solve; the transient only behind B214's switch |

**The estimate [A]** (A = 10⁴ km², 423 mm/yr so Q = 134 m³/s, L = 8 km, n = 2.2, Hack ka 6.69 and h 1.67, xc = 316 m;
point areas 1.4·10⁴ m² at 128 m, 220 m² at 16 m):

| River slope S | ks | Rf | D | relief from a divide to 1 / 2 / 8 km | 128 m divide slope | 16 m divide slope |
|---|---|---|---|---|---|---|
| 1e-4 | 3.5 | 29 m | 5.6 m | 13 / 19 / 34 m | 2.6° | 16.8° |
| 3e-4 | 10.5 | 87 m | 16.9 m | 38 / 56 / 101 m | 7.8° | 35° (threshold) |
| 1e-3 | 35 | 290 m | 56 m (the sea bounds it at 50) | 127 / 186 / 338 m | 24.6° | 35° (threshold) |

It reproduces the code's own Kansas example (300 km², 1 m over 8 km, D = 1.4 m). [R]: platform 1 (+152 m, ~240 km from the
sea, slope ~6·10⁻⁴, big rivers) reads as mountain country; newland 2–3 knoll fields; platform 2 (+24 m, small D) the one
flat stand; m1034's basin egg-crate hills (its rows slope off the ranges and the ranges' `U` is read in).

**The drowning at +4 m [A].** The outlets are the sea and the smooth surface's dips under 0; the steady form builds hills
up so the mean is +4 m, leaving the valley floors at or under 0; the carve and the 16 m detail cut further and the water
map floods it.

**Deposition at the fine levels [C]:** lakes only — `bedrock_view` (~1537) takes each lake record's laid rock off its row,
`delta_fans` (~1640) lays it back (tops at bankfull, fronts at the grain's angle, `competence_m` ~1599). A macro basin
filled to its spill keeps no record (`lake_records_at`, `solve.rs` ~1964, writes only nodes still under a lake).

## 2. Candidate laws (the test plain: 50 km wide, 50 m over the sea, a 10⁴ km² catchment, 134 m³/s)

| Law | Prediction | Calibration |
|---|---|---|
| Today | hills 38–186 m at 1–2 km spacing, 16 m slopes at 35°, valleys 17–50 m under the mean | — |
| Wolman & Leopold 1957, USGS PP 282-C [S] | a flat floodplain at the bankfull stage, overtopped about yearly, built mostly by lateral accretion | none (where the surface stands) |
| Leopold & Maddock 1953 (`river.rs`); Parker et al. 2007, JGR 112 F04005 [S]; Wilkerson & Parker 2011 [2] | w 45 m, mean depth 2.8 m (4.3 m mid-channel); Parker's form scales with g^(1/5), its coefficients [M] | the existing named Earth law; Parker needs D50 |
| Mohrig et al. 2000, GSA Bull. 112:1787 [S] | levees and the channel ridge at most 0.6–1.1 × the depth (1.7–3.1 m): the plain's relief bound | a reading |
| Paola, Heller & Angevine 1992 [2]; Flemings & Jordan 1989 [2] | alluvial diffusion ν ≈ 1.0·10⁴ (braided) – 6.8·10⁴ m²/yr (single-thread): e-folding at 1 km in 0.4–2.5 yr, 8 km 24–158 yr, 50 km 0.9–6 kyr — smooth at every fine scale | ν an order of magnitude only |
| Shields-graded slope (Parker 1978; Parker et al. 1998 [M]; `competence_m`) | sand 1.5–2.9·10⁻⁴, gravel 5.7·10⁻⁴, fans steeper | θ_bf, D50 |
| Davy & Lague 2009 in Hergarten 2020's form at the fine levels | the same as today under a uniform rise; with U = 0 and an inflow it flattens interfluves to their receivers, but needs the incoming flux and lays single-flow lines — the 8 km solve's law (where and how much), not the fine drawing's | V (Guerit 2019, apparent) |
| Nardi, Vivoni & Grimaldi 2006, WRR 42 [S] (height above drainage) | flat valley floors by discharge in eroding country; nothing for 40–190 m hills | its flood-depth law (unread) |
| D lowered to the bankfull depth | ~20 m hills, still the erosional texture — not a cure | — |

## 3. Recommendation: the alluvial fill (in `solve_l1_inner`)

1. **The bedrock view:** each node's row less its active fill `T`; today's rounds run on it unchanged (a tile with `T` = 0
   byte-identical).
2. **The fill's top:** the smooth 8 km surface (the diffusion steady state at these scales: no shape constant), each node's
   offset blended by the same read and found by bisection so the fill's volume is `T × area` — mass balance, the lake
   level's rule on a slope; the mean equals the row by construction. (Not B84's refused additive hold: the offset is the
   laid volume — to be stated when asked.)
3. **The ground** = the higher of the bedrock and the fill's top: a thick fill buries the old relief, a thin one leaves
   inselbergs; the fill's edge follows the bedrock's own contours (B233).
4. **The channels:** the drainage built again on the filled ground and carved by the width law (`carve.rs`) with banks at
   the fill's top (Wolman & Leopold); their volume counted in step 2.
5. **The 16 m level:** the rate on the fill is ~10⁵ times smaller than on hills, so it adds about nothing; soft rock, no
   bared faces — probably no code change.

Later parts, each with its own bench: the planform (sinuosity = valley slope ÷ graded slope on Langbein & Leopold's
sine-generated curve, wavelength ~11 widths [M], the phase an identity draw) if the straight-line count shows straight
parallel channels; dry fans at range fronts (the dry analogue of `delta_fans`; Parker et al. 1998 [M]); old fills since cut
(the transient over the time since the top package was laid, B216's `TransientForm`); levees.

**Data.** `T`, each package's age and grain: generator 30's column (`world_move_outcrop_design.md` §2.2, §3.1; B232 SL6
YES); fallback a server-side record like the lake records (B121), never shipped. The fine solve runs on the shard and its
tiles ship finished: nothing new reaches the client, no new arm. Today's world has no lawful `T`; reading "depositional"
off flat rows would be a heuristic that also catches B94's dissected uplands.

**Rules.** No caps or knobs (mass balance and the existing width law; ν and the avulsion ratio readings only); one formula
for every body (it reads the column and gravity; an airless body with no river packages is unchanged); B227 (rungs 7–12
are the tile's means); SL10 (one host solves, deterministic `Gf`).

## 4. Bench and cost

**Step 0, the measurement DEFERRED owes:** platform 1–2 and newland 1–4 (`home_front8`), m1034 (today's world); erosional
controls that must not move (hull 17, hull 19, the belt, a Kansas-like plain); per node the row, base level, the exits' D,
ks, the 128 m and 16 m relief (P5–P95 of h − row), the share of 16 m links over 5°, 15°, 35°, the share under the sea; two
switch runs (D = 0; the read's σ halved). Prediction: relief ≈ 2–5 × D.

**Step 1, the fill behind a switch** (`T` from `home_front8`'s column; `home_cured2` has one too): relief and slope
histograms, channel size against the law, the floodplain share, mean − row under a pixel (B84), the fill's edge on kernel
lines or node edges (chance ~5 %), the straight-channel count, newland 4's wet share, the tile time, the controls
byte-identical; renders at the §10.5 eyes (200 m, 3 km, 30 km, walker) before and after, m1034 at 120 m and 2 km, the
controls — in the textured game drawing. Earth only as a measuring stick (30 m DEMs of the Indo-Gangetic, Po and
Mississippi plains, Basin & Range bolsons [M]).

**Cost.** FINE_VERSION 16 → 17, L2_VERSION 10 → 11: every tile solved again, 26–53 h a world version on this Mac (B217) —
free inside the world move, which re-solves every tile anyway (+5–15 % a 128 m tile [A]; 16 m tiles on a fill settle
faster). It cannot be built lawfully before the move; its place in B252's order is the owner's word.

## 5. Uncertainties

The relief/D factor (2–5, unmeasured); the Gaussian read's share near ranges; overshoot of the fill's top near range fronts
(Catmull-Rom; harmonic interpolation is the exact alternative); straight channels until a sinuosity law; a fill partly cut,
partly kept needs the transient or the ground snaps between forms; Parker's and Wilkerson & Parker's coefficients and the
meander laws [M]; Guerit's V gives macro transport slopes steeper than Earth's sand plains (a macro reading to register).

## 6. Sources

- Wolman & Leopold 1957, USGS PP 282-C — https://pubs.usgs.gov/publication/pp282C
- Parker et al. 2007, JGR 112 F04005, doi:10.1029/2006JF000549 (abstract) — https://digitalcommons.usu.edu/wats_facpub/627
- Wilkerson & Parker 2011 (title only) — https://ascelibrary.com/doi/10.1061/%28ASCE%29HY.1943-7900.0000352
- Mohrig et al. 2000, GSA Bull. 112:1787 — https://www.searchanddiscovery.com/abstracts/html/1998/gia/abstracts/2164b.htm
- Nardi, Vivoni & Grimaldi 2006, WRR 42 — https://earthref.org/ERR/96150/
- Davy & Lague 2009, Hergarten 2020, Yuan et al. 2019, Guerit et al. 2019, Shobe et al. 2017, Paola et al. 1992, Flemings &
  Jordan 1989: via `docs/investigation/2026-11-10/river_deposit_sources.md`.
- From memory [M], to check: Leopold, Wolman & Miller 1964; Leopold & Wolman 1960; Langbein & Leopold 1966; Parker 1978;
  Parker et al. 1998; Jerolmack & Mohrig 2007.
