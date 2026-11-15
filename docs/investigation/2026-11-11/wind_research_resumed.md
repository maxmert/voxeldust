# The sea's wind, resumed — a study (ruling B237: "Resume the wind research")

> READ-ONLY study (2026-11-11): the rulings B100–B101, B111–B113, B148, B163–B173, B237; the status file's entries; the
> studies `docs/investigation/2026-10-18/sea_wind_and_waves_study.md`, `2026-11-01/two_layer_climate_design.md` §11,
> `2026-11-01/climate_boundary_layer_design.md` §11, `2026-10-08/weather_step_design.md` §17, `2026-11-11/storm_waves_sources.md`;
> the code `crates/terrain/src/seasons/{wind,gill,balance,chain}.rs`, `sea_wind.rs`. No code changed, nothing built or run.
> Marks: **[M]** measured in the repo's record (bench or replica; the place given); **[S]** stated by a source read for this
> study (its abstract or page, link in §6) or by the repo's own text; **[2]** second-hand (from memory or a citing source, not
> re-read now — check before it binds anything); **[A]** this study's own arithmetic.
> FOUND MISSING on this machine (searched `/tmp`, `~/Downloads`, Spotlight): the October NumPy replica (`/tmp/vd-wind-laws/`,
> `/tmp/vd-waves-check/compare_winds.py`), ExoPlaSim's home run, the NCEP/GPCP downloads and `/tmp/vd-g27/bench/earth_z.bin`.
> Only their numbers in the record remain. A resumption rebuilds the readings first (price in §4.3).

## 0. The answer in brief

1. The chain's surface-wind law is right when the cell is right: fed ExoPlaSim's own mass flux it gives ExoPlaSim's sea wind
   (5.70 against 5.68 m/s, correlation u 0.84, v 0.93) [M, wind study §1]. THE DEFECT IS THE CELL'S MASS FLUX `ψ = w·F/g_ms`,
   15–35× too weak at the home planet's solstices, through three factors: the energy across the equator `F` (≤ 2 PW against
   7.8–8.6), the gross moist stability (now 20–30 against 13–16 kJ/kg) and the cells' share `w` (0.4 against ~0.9) [M].
2. B148's "calm by law" covers the STORMS and the SEASONS (both agree with published 54° runs). It does not cover the trades:
   published runs make the mean cell STRONGER and WIDER at slower spin and higher tilt [S: Kaspi & Showman 2015; Guendelman &
   Kaspi 2019], while the chain's home cell (0.1–0.4 × 10¹¹ kg/s) is weaker than Earth's. The calm trades are a closure defect.
3. Two of the three factors are Earth fits the home planet breaks (Siler's Gaussian share, the 1.06 ratio). The third (`F`) is
   the one-layer balance's: diffusion cannot carry a cell's energy over the flat tropical moist energy, and `A + B·T` makes the
   summer half radiate MORE where nature radiates less [M]. Every two-layer cure then stalled on one loop — the winds solved
   outside the step they drive — at ~1 h a call against 17 s [M, two-layer design §11.12].
4. NEXT (§4): bench W-A on the ONE-LAYER chain, no world change — the cells' share by an eddy-diffusivity law in place of
   Siler's Gaussian, the storm belts shaped by the eddies' own transport, the full heated-winds law beside it — gated FIRST on
   the band's halves (the October blocker), with Earth unchanged. The magnitude (`F`) waits for W-B (two layers, the winds inside
   the step), which needs a performance design before any code.

## 1. What was tried, what failed, and why (the record)

| # | Attempt (date, ruling) | Home (ExoPlaSim) | Earth's charter (NCEP / atmosphere) | 50 m aquaplanet (GFDL) | Verdict and cause |
|---|---|---|---|---|---|
| 0 | Generator 27's chain: cells' law + Gill's departures (B100–B101) | sea median 2.0 (6.0) m/s; 20° S–20° N 1.2–1.6 (6.4–6.5); ψ 0.1–0.4 (5.7–6.2) × 10¹¹ kg/s; summer westerlies 2.7 (8.0) at 20–40° N; departures rms 0.5–1.6 (2.3–3.5) | median 4.1 (4.1); trades −3.6 (−4.8) at 0–20° S | wind median 4.3 m/s (trades ~7) [BL design §11] | Fails home only: the closure fitted where Earth's three factors sit [M] |
| 1 | ψ fed from ExoPlaSim (diagnostic) | 5.70 (5.68); corr. u 0.84, v 0.93 | — | — | THE WIND LAW IS RIGHT WHEN THE CELL IS RIGHT [M] |
| 2 | Step 1: `h_T` over the deformation band, local QE `g_ms ≥ 0.06·h`, the belts' sign rule (B111; in the game since gen. 28, B121) | 2.0 → 2.2; g_ms 20–30 (13–16); ψ 0–0.28 (3.7–6.0) × 10¹¹; polar band 5.4 → 2.7 (3.1); −12 m/s polar easterlies gone | 4.1 unchanged | — | KEPT AS LAW (B113); small: `F` and `w` still hold the cell [M]. Stored world today: 1.0 / 2.3 / 4.9 / 8.2 m/s at 5 % / median / 95 % / most [M, storm-waves study] |
| 3 | Held & Hou / Lindzen & Hou AMC cell as the closure | upper wind over the equator ≈ −115 m/s (rising branch 60–70°) | — | — | REFUSED [A in the record; = −Ωa·sin²φ_r with Ωa 154 m/s] |
| 4 | Replica: `D ∝ Ω⁻²` (Williams & Kasting 1997) | 12 PW, wrong phase | — | — | REFUSED [M] |
| 5 | Replica: one layer, an even OLR | F ~1 PW (the storage takes it) | — | — | REFUSED [M] |
| 6 | Replica: two layers over the whole cell | 10–21 PW | — | — | Overshoot [M] |
| 7 | Replica: two layers over the band, sunlight to the air | 8.3 / −8.4 PW (8.55 / −7.83) | 3.9 / −3.5 (2.1 / −2.3) | 3.2 (0.5) | Compensating errors (storage 69 % against 86 %) [M] |
| 8 | Replica: the surface keeps its sunlight (f 0–0.33) | 8.9–9.2 / −9.0–−9.3; equinoxes 1.6–3.2 (≤ 0.9) | 4.0 / −3.9 | 3.3 | Fails 2 of 3 [M] |
| 9 | + the surface exchange by a READ wind | 7.3 / −7.2 | 2.7 / −2.9 | 1.7 | Fails 2 of 3 [M] |
| 10 | + the land's exchange + the free troposphere's intercept, wind read | 8.0 / −8.0; equinoxes 1.6 / −2.0; storage 70 %; peak a month late | 2.85; band surface 4.6 K hot | 1.75 | Fails 2 of 3 [M] |
| 11 | THE BLOCKER: the bulk-law exchange on today's cells' wind (B113) | band halves BACKWARDS: summer 10–20° S 7.2–9.7 (3.6–5.9), winter 3.1–3.8 (9.7–10.0) | 10° S January 5.3 (NCEP 1.5) | swings sign | The balance ↔ wind loop does not settle (Earth dF 3.8–4.3 PW a pass). Cause: `w` centred on the summer rising branch, where `g_ms` is least [M] |
| 12 | Two-layer stage A′ (B167): energy closed by construction | — | — | latent + sensible = loss (95.5 W/m²); evaporation 55 % of Earth's; slab 5–6 K over air | The inversion's ventilation alone caps evaporation [M] |
| 13 | + downdraughts (ε_p 0.35), then QE layer, then the layer in the step (B167) | — | — | Earth-like means (latent 84–95, sensible 17–22 W/m²) | SETTLE GATE FAILS: the rain rings 3–15× its stop [M] |
| 14 | The water stepped (B168) | — | — | winds HELD: gate PASSES (air 0.02 K, rain 0.001 mm/d); winds stepped: aperiodic, ~26-day mode, calms' sea to 309 K | The loop left is the wind–evaporation loop [M] |
| 15 | The heat at the rain (B169); both rising branches (B170) | — | — | the double ITCZ found (75–100 % of steps; Numaguti 1993); the flip gone, the calls still ring (rain 6–24×) | The one-branch rule was discontinuous; cured on the bench, not enough [M] |
| 16 | Stage B per cell (B171) | — | — | 89 % of cell-steps dry; not-a-number | INFEASIBLE: the diffusion ties neighbours at ~850 W/m²/K (~67 kg/m² of rain per 0.1 K held) [M] |
| 17 | The flat tropical air, WTG (B172) | — | — | band air within 0.4 K a year; then rings (rain 9–32×), winds stepped run away (126 K) | PARKED (B173): the winds solved a step or a call behind the evaporation they drive; ~1 h a call against 17 s [M] |

**Why, in two sentences.** (i) In one layer the cell's energy cannot come from diffusion: the tropics' moist energy is flat,
and `A + B·T` makes the warm summer half radiate more, while ExoPlaSim's convecting, humid summer half radiates less (a 6.4 PW
swing) and its transport follows the sun, not the sea's lagged temperature (April −0.70 against +1.47 PW; OLR against the local
surface temperature R² 0.00–0.23 inside the cell) [M, wind study §5.2]. (ii) Every two-layer form needs the surface exchange to
read the wind, so it needs a wind law that is right in the band's two halves AND solved inside the step; the chain has neither.

## 2. The physics: why the chain's sea is calm

### 2.1 The surface momentum budget

Zonal mean, steady, vertically integrated: the surface stress equals the convergence of the vertically integrated angular-
momentum flux, mean and eddy, `τ_s = −(1/(a cos²φ))·∂_φ[cos²φ·∫(v̄·ū + u'v')dp/g]`; the Coriolis term `∫f·v̄ dp` vanishes by
mass balance [2: Peixoto & Oort 1992; Vallis 2017 ch. 14–15; Held 2000]. The chain uses the LOWER BRANCH's form, `f·v·δ =
C_D·|U|·u` (`seasons::wind` item 3) — the same budget when the upper branch is angular-momentum conserving (it then needs no
torque, so all of `f·v̄` acts in the boundary layer) [A]. Which term SETS ψ depends on the upper branch's local Rossby number Ro:
- **Eddy-driven (Ro small):** ψ ≈ the eddy momentum flux divergence aloft over `f`; Earth's cells sit at Ro ≈ 0.2 (summer) to
  ≈ 0.5 (winter, cross-equatorial) [S: Walker & Schneider 2006, simulations at Ro 0.1–0.8, via citing text].
- **Energy-driven (Ro → 1):** ψ = (the cell's energy transport)/(gross moist stability) — Neelin & Held 1987, the chain's
  closure. Monsoon cells move toward it [2: Bordoni & Schneider 2008]; slow spin and long seasons push the solsticial cell to
  it — the seasonal ITCZ reaches the summer pole at Ω_E/8 and slower, and baroclinic instability barely limits it [S: Faulk,
  Mitchell & Bordoni 2017]; the ascending branch is bounded mainly by the rotation rate [S: Guendelman & Kaspi 2018].
At a third of Earth's spin and 55° tilt the home planet's solstice cell is on the energy-driven side, so the chain's TYPE of
closure is right; its INPUTS are not (§2.3).

### 2.2 The trades: the slow spin needs a stronger cell, and published runs have one

The Ekman form makes the zonal stress `∝ f·ψ` (u·|U| = f·v·δ/C_D with `v·δ = −ψ/(2πa·cos φ·ρ)`: independent of the lower
branch's depth) [A from the code]. At 15° with Earth-like air (δ ≈ 850 m) [A]: a lower branch of 0.4 m/s gives u ≈ 3.1 m/s on
Earth but 1.8 m/s at the home planet's Ω = 2.42 × 10⁻⁵ s⁻¹ (a 72 h day); 5 m/s gives 7.4 m/s. So a body at a third of Earth's
spin needs a cell ~3× Earth's for Earth's trades. Published GCMs give exactly that direction: "faster rotation rates are
characterized by smaller and weaker Hadley cells" [S: Kaspi & Showman 2015 §IV]; the cell grows "wider and stronger" with more
obliquity, a longer year and a slower spin [S: Guendelman & Kaspi 2019]. ExoPlaSim's 5.7–6.2 × 10¹¹ kg/s [M] against Earth's
winter cell ~2 × 10¹¹ [2] fits; the chain's 0.1–0.4 × 10¹¹ does not.

### 2.3 The three defects inside `ψ = w·F/g_ms`

1. **`F`, the energy across the equator: ≤ 2.0 PW against 7.8–8.6** [M]. `F` at a latitude is the net heating of the cap
   south of it (`f_edge` in `winds()`), so it is pure energetics: absorbed sunlight less OLR less storage. The balance's OLR
   `A + B·T` follows the surface temperature; a convecting humid summer column radiates less, a dry subsiding winter one more
   (Pierrehumbert 1995's "radiator fins" [2]). Its transport is MSE diffusion with Siler's Earth-fitted `D` = 1.16 × 10⁶ m²/s;
   Vladilo et al. 2015 state diffusion "is inappropriate inside the Hadley cells" [S in the wind study].
2. **`w`, the cells' share: 0.4 against ~0.9** [M]. Siler, Roe & Armour's Gaussian (an Earth fit, width 0.3 in sin φ scaled to
   the cell) is centred on the rising branch. In a cross-equatorial cell the lower branch is strongest between the equator and
   the WINTER subtropics and dies toward the summer convergence (the doldrums); the Gaussian puts the mass flux at the summer
   convergence instead — the backwards halves of row 11, seen on Earth too (10° S in January: 5.3 against NCEP's 1.5) [M].
3. **`g_ms`: 20–30 against 13–16 kJ/kg** [M]. `h_T = 1.06 ×` the band's maximum. On Earth the 1.06 makes `g_ms` ~2× too large
   and the "lower tenth" makes `v` ~2× too large for its ψ; the two Earth fits cancel there and not elsewhere [M, wind study §1].

### 2.4 The storm belts

The chain returns the cells' easterly torque in the eddy belts (global angular momentum: exact as a sum), shaped by `|F|` beyond
the cells' edges (`winds()`, after the rows). Physically a belt's stress is the eddies' momentum flux convergence, and Green
showed "the Equatorward flux of potential vorticity ... determine[s] the horizontal flux of momentum" [S: Green 1970 abstract].
On the home planet the eddies are weak by law (Stone's criticality holds almost nowhere; storms ~22 days to e-fold against 15 of
friction) [M, weather design §17.1, §17.4], so WEAK BELTS ARE LAWFUL there. The belts' error is that their size is the CELLS'
torque: a wrong cell makes wrong belts, and on an eddy-rich body the eddies' own law would set them.

### 2.5 What B148 covers

B148 compared the chain's seasons and storms with published high-obliquity runs and found agreement [M, weather design §17.4]: an
even annual temperature, the seasonal swings, the warm summer pole, weak storms ("synoptic activity weak in both hemispheres",
Ferreira et al. 2014). It made no wind reading. Ferreira's and Linsenmeier's runs are readings for the STORMS; the mean cell's
surface wind is not "calm by law" — published physics points the other way (§2.2).

### 2.6 Two reading corrections (before any gate)

1. **The height.** ExoPlaSim's lowest level is ~140 m [M, record], NCEP's is 10 m. The neutral log law over the sea (Charnock
   `z₀ ≈ 3.6 × 10⁻⁵ m` at 5 m/s) gives `U₁₀/U₁₄₀ ≈ 12.5/15.2 = 0.83` [A]: ExoPlaSim's 6.0 m/s is ~5.0 m/s at 10 m (nearer 6 in
   the unstable trade-wind layer). The gap is ~2.2×, not 2.6×. Use ExoPlaSim's own near-surface diagnostic if it has one [2].
2. **The wind of the moment.** The stored wind is the mean of 16 season-mean vectors' speeds. ExoPlaSim's 4.2-day records give
   rms 7.3 against 6.2 m/s for the months' vectors [M]. The waves and the shelves read the speed's distribution (Monahan 2005 [S
   in the storm-waves study]); B237 already ruled its width from the 16 seasons and the storm belts. A cured mean still matters
   most: `<D_w>`'s reach is 12 m at 2.3 m/s and 114 m at 6.0 (Weibull k 2) [A, storm-waves study §3.1].

## 3. The published closures and their fit to the chain (16 seasons, the cells, one or two layers)

| Closure | What it gives | Fit to the chain | Verdict |
|---|---|---|---|
| Neelin & Held 1987 (ψ = F/GMS) | the energy-driven cell's mass flux | today's `seasons::wind` | KEEP the form; cure its inputs (§2.3) |
| Held & Hou 1980; Lindzen & Hou 1988 (AMC) | cells' extent, upper winds; surface wind only through a friction coefficient | rows, seasons | REFUSED as the ψ closure (row 3); its extent a reading only [2] |
| Emanuel 1995 (QE-AMC); Singh 2019; Hill, Bordoni & Mitchell 2019/2020 | the solsticial cell's ascending edge at slow spin from the subcloud MSE | the rising branch per season | A READING beside the energy-flux equator (B170) [2] |
| Faulk et al. 2017; Guendelman & Kaspi 2018 | the ITCZ's reach set by rotation and TOA energetics + boundary-layer dynamics | readings | CHECKS for the home rising branch [S] |
| Guendelman & Kaspi 2019's power laws | Hadley width and strength vs tilt, year, spin | — | REFUSED as law: fitted to GCM runs ("We don't need any sims", B113); readings [S] |
| Walker & Schneider 2006; Schneider 2006 | the regime by Ro; eddy-driven ψ ≈ (eddy momentum flux divergence)/f | needs the eddy momentum flux | The bridge between the two regimes; needs the next row [S/2] |
| Held & Larichev 1996 | eddy PV diffusivity on a β-plane: `D ∝ ξ²·U·λ`, `ξ = U/(β·λ²)` (two layers); continuous form `D ∝ 1/(β²T³)` | rows: f, β, N, thermal wind U from ∂T/∂y, λ — all in the chain or the weather laws | CANDIDATE for the eddies' share; simulations show stronger sensitivity to ξ than the scaling [S] |
| Lapeyre & Held 2003 | D from the kinetic-energy dissipation and β (inverse cascade); → Held–Larichev at large ξ | as above | CANDIDATE; the cascade constraint robust, the full shear law less so [S] |
| Stone 1972/1978; Branscome 1983; Schneider & Walker 2006; O'Gorman & Schneider 2008 | baroclinic adjustment / mixing-length coefficients; the critical state; EKE ∝ MAPE | the weather shard already reads Stone's ξ and the Eady growth on the season rows [M] | Alternatives to the row above; the two-layer forms are dry — moist eddies a registered gap [2] |
| Green 1970; White 1977; Stone & Yao 1987 | the vertically integrated eddy MOMENTUM flux from the PV and heat fluxes by mixing length → the belts' surface stress | 2-D zonal SDM = the chain's rows; needs a two-level structure | White: "a satisfactory representation of this large-scale momentum flux, as indicated by the surface zonal flow"; Stone & Yao: the meridional eddy flux substantial, the vertical negligible; condensation included [S] |
| Stevens et al. 2002; Back & Bretherton 2009 | the trade layer's momentum by entrainment (an anisotropic Rayleigh friction) | the BL balance + the BL laws' entrainment (subsidence 3.7–5.4 mm/s measured, B166) | Needs the free troposphere's wind (thermal wind on the balance); W-B's [S/2] |
| Lindzen & Nigam 1987 | the BL wind from the surface-temperature gradient | used for the departures (`gill.rs`) | Already in; its zonal part = the heated-winds law (L3′) [M] |
| Kaspi & Showman 2015 | jets at other spins: slow spin → AMC subtropical jets at high latitude; eddy-driven jets only at fast spin | reading for the belts' place | Supports §2.2 and §2.4 [S] |

## 4. The next bench step

### 4.1 W-A — the cells' share and the belts by an eddy law, on the one-layer chain (no world change)

All behind switches in a bench copy of `seasons::wind`, read by `climate_bench chain-winds`; the game's path byte-identical.
1. **THE EDDIES' TRANSPORT BY LAW.** Per row and step: `F_e = −2πa·cos φ·(p_s/g)·D_e·∂h/∂y`, `D_e` by Lapeyre & Held 2003
   (its Held & Larichev limit at large ξ) on the row's own `f`, `β`, `N` (the chain's lapse, `column_stability`), the thermal
   wind from the row's `∂T/∂y`, and the deformation radius (the f-plane `N·D/|f|` or the equatorial `√(N·D/β)`, as
   `synoptic_radius_m` already chooses). ONE named Earth calibration: the scaling's O(1) constant on Earth's measured eddy
   transport (a reanalysis reading, named) — the law then reads each body's spin, size and air. The laws move into the
   generator (as B237 moved the storm laws); the weather shard reads them from there.
2. **THE CELLS TAKE THE REST.** `w = 1 − F_e/F` inside the cells; Siler's Gaussian retires. In the subcritical tropics `F_e` is
   small, so the winter cell carries its own transport and ψ peaks between the equator and the winter subtropics.
3. **THE BELTS SHAPED BY THE EDDIES' OWN TRANSPORT** (`|F_e|` in place of `eddy_weight·|F|`); the torque return kept (global
   angular momentum exact). The Green/White/Stone–Yao momentum law measured beside as a reading (it needs a two-level eddy
   structure the one layer lacks — White's β-plane form first).
4. **THE FULL HEATED WINDS** (`gill::heated_winds` with `departures_only = false`, its heating `Q = N − ∇·F_e` on item 1's
   `F_e`) — the October replica's own next piece (wind study §5.7) — read beside today's cells' law.
5. **THE EARTH PAIR MEASURED, NOT CHANGED**: the 1.06 and the lower tenth each switched to its lawful candidate (the QE upper
   branch at the convecting band's subcloud MSE; the lower branch's depth from the chain's own mixed-layer top,
   `cloud_heights`), alone and together; adopted only together, only if all three references pass (they cancel on Earth).

**Acceptance readings** (READINGS, never targets, B38/B41; "pass" = the stated tolerance, as B113 asked for all three):
| Reading | Home (ExoPlaSim, at 10 m, §2.6) | Earth's charter (NCEP R1 10 m) | Aquaplanet, Earth's words, 50 m |
|---|---|---|---|
| THE SHAPE GATE FIRST: the band's halves at 10–20° | winter > summer (9.7–10.0 vs 3.6–5.9 at 140 m) | the doldrums: 10° S Jan ~1.5, trades ~5 | trades strongest in the winter subtropics |
| The sea median | ~5.0 m/s (6.0 at 140 m) | 4.1 m/s, unchanged within 10 % | zonal profile beside published aquaplanets [2] |
| ψ at the equator, solstices | 3.7–6.0 × 10¹¹ kg/s | the winter cell ~2 × 10¹¹ [2] | — |
| The polar band; the belts | 3.1 m/s; weak belts (B148) | the westerlies at 40–60° S | westerlies at 40–50° [2] |
| The settle (B101) and the cost | ≤ 12 calls; ≤ +10 % of a 17 s / 216 s call | same | same |

**Price** [A]: 2–3 days of bench code; a run minutes (Earth's chain ~17 s, the stored home planet 216 s on 12 threads [M]);
BEFORE it the readings rebuilt (§4.3). **Expected** [A, an estimate only]: the halves right on all three; the home median ~3–4 m/s
(the share ×2, the shape moved to the winter trades); `F` still caps it — W-A cures the SHAPE, not the size.

### 4.2 W-B — the magnitude (two layers; only after W-A's shape gate passes)

The two-layer design's resumption point (§11.13): the winds solved INSIDE the step with the water and the air (one fixed point a
step, Anderson-accelerated), the flat tropical air (WTG band) kept, the surface exchange by the bulk law on W-A's wind. FIRST a
performance design: a call is ~1 h against 17 s, and the macro solve calls the climate every 8th pass (~52 calls over 414 passes ≈
52 h of climate alone) [A] — refused by B167 item 4 as it stands. Readings: W-A's table plus the transports (home 8.55 / −7.83 PW,
equinoxes ≤ 0.9; Earth 2.1 / −2.3; aquaplanet 0.5), the storage share (86 %), the settle gate (B167). Price: weeks, unknown until
the performance design; the evaporation by the wind (B163–B166) and the low sheets (B159 item 3) ride on it.

### 4.3 The readings rebuilt (both steps)

ExoPlaSim's home run (re-installed outside the repo, T21; its months put on the chain's seasons by the year's angle — hours of
run time); NCEP R1's 10 m monthly winds and GPCP (public downloads); Earth's relief bin (`climate_bench earth-data`); the
aquaplanet references (published tables). The replica is not needed: W-A runs in the Rust bench copy.

### 4.4 What a passing wind changes

- **The waves** (client, look only): Pierson–Moskowitz `Hs = 0.21·U²/g` — 0.11 m at 2.3 m/s, ~0.5 m at 5 m/s [A]; S5's height
  and S4's whitecaps (none under 3.70 m/s, B128) start to show over most of the sea.
- **The shelves (law 4, B237):** the waves' reach 12 m → 85–114 m (4.9–6.0 m/s, Weibull k 2) [A, storm-waves study]; it goes
  as about the sixth power of the wind — the largest single change to the coasts.
- **The clouds' drift and heights:** the record's season winds (v4) and the subsidence from the wind's divergence
  (`cloud_heights`); no new crossing, a record version.
- **The rain:** in the one-layer game the evaporation is Priestley–Taylor's (energy only), so the wind moves the rain through the
  vapour's advection, the mountains' depletion along the wind (`orography`) and the eddies' vapour share `(1 − w)·D` — the
  windward and monsoon rain. Through the evaporation itself only in W-B (the bulk law).
- **The world moves** (the chain runs inside the macro solve): a generator change, every first solve again, the pins — on the
  owner's word, with the queued generator items (B232, B236).

## 5. Open questions for the owner (each with a recommendation)

- **Q1 The order.** W-A (shape, one layer, no world change) first; W-B (magnitude, two layers) only after W-A's shape gate.
  *Recommended: yes* — row 11 shows a two-layer climate cannot settle on a wind law that is backwards in the band's halves.
- **Q2 The reading's height.** Compare at 10 m (ExoPlaSim's 140 m wind by the log law, or its own near-surface output).
  *Recommended: yes* — it is a reading correction (6.0 → ~5.0 m/s), never a target change.
- **Q3 The eddies' law and its one named Earth calibration.** Lapeyre & Held 2003 (Held & Larichev at large ξ) for the eddies'
  share, its O(1) constant on Earth's measured eddy transport; Siler's Gaussian (an Earth fit that breaks at 55°) retires.
  *Recommended: yes* — a law that reads each body's f, β, N and shear, as B23/B38 ask; the constant named, never tuned.
- **Q4 The coming world move.** Hold it for the wind, or not. *Recommended: do not hold it* — W-A joins only if it passes all
  three references before the move's other items are benched; otherwise registered, and the shelves stay as calm as the
  wind (B237's stated price) until the next generator change.
- **Q5 The Earth pair (1.06, the lower tenth).** *Recommended: measure both in W-A, change them only together and only if all
  three pass* — they cancel on Earth today, so one alone would break NCEP's 4.1 m/s.
- **Q6 W-B's performance target before any code.** *Recommended: a stated bound (e.g. a two-layer call within 4× today's) in a
  short design first; if no design meets it, W-B stays parked and the one-layer chain with W-A stands.*

## 6. Sources

Read for this study [S]: Held & Larichev 1996, JAS 53, 946–963 (arXiv ao-sci/9503001v2:
https://arxiv.org/pdf/ao-sci/9503001); Lapeyre & Held 2003, JAS 60 (https://www.lmd.ens.fr/glapeyre/papers/glimh2003.pdf);
Stone & Yao 1987, JAS 44, 3769–3786 (https://ntrs.nasa.gov/citations/19870052108); White 1977, QJRMS (doi:10.1002/qj.49710343506;
the volume differs between records — check); Green 1970, QJRMS 96, 157–185 (doi:10.1002/qj.49709640802);
Guendelman & Kaspi 2018, GRL 45, 13213 (https://arxiv.org/pdf/1903.11656); Guendelman & Kaspi 2019, ApJ 881, 67
(https://arxiv.org/abs/1906.05748); Kaspi & Showman 2015, ApJ 804, 60 (https://ar5iv.labs.arxiv.org/html/1407.6349); Faulk,
Mitchell & Bordoni 2017, JAS 74, 665–678 (doi:10.1175/JAS-D-16-0014.1); Stevens, Duan, McWilliams, Münnich & Neelin 2002,
J. Climate 15, 30 (https://pure.mpg.de/pubman/item/item_1587503_2/component/file_1653162/JClim-15.2002-30.pdf); Walker &
Schneider 2006, JAS 63, 3333 (https://authors.library.caltech.edu/6974; its Ro values via a citing review).
Second-hand [2]: Held & Hou 1980; Lindzen & Hou 1988; Emanuel 1995; Singh 2019; Hill, Bordoni & Mitchell 2019, 2020; Bordoni &
Schneider 2008; Schneider 2006 (Annu. Rev.); Schneider & Walker 2006; O'Gorman & Schneider 2008; Stone 1972, 1978; Branscome
1983; Back & Bretherton 2009; Pierrehumbert 1995; Peixoto & Oort 1992; Vallis 2017; Held 2000; Earth's winter Hadley cell ~2 × 10¹¹
kg/s; the aquaplanets' zonal surface winds. In the repo's record [S/M]: Neelin & Held 1987; Siler, Roe & Armour 2018; Lindzen &
Nigam 1987; Gill 1980; Bischoff & Schneider 2014/2016; Numaguti 1993; Vladilo et al. 2015; Ferreira et al. 2014; Monahan 2005;
ExoPlaSim's home run and NCEP R1 / GFDL AM2.1 as readings.

## 7. W-A benched (ruling B240, 2026-11-11) — it fails its gate

Built behind `VD_BENCH_EDDY_LAW=1|share|belts` (`seasons::wind::eddy_rows`; the game's climate byte-identical by `climate-digest`).
Lapeyre & Held's eq. 15 on Stone's ξ, `C` 0.448 on Earth's 45° (the 30° edge is subcritical in the chain's Earth: no `C` fixes it).
Readings rebuilt: ETOPO/GPCP/NCEP (`~/voxeldust_earth/climate/`, NCEP's sea median 4.06 m/s); ExoPlaSim not re-run (no Fortran here).

| Sea, m/s (median; 10–20° summer : winter, SH-summer and NH-summer seasons) | Today | W-A | Share only | Reading |
|---|---|---|---|---|
| Home | 2.3; 2.6:3.0, 2.0:1.2 | 3.5; 4.6:3.4, 3.1:2.9; pole row 448 | 3.6; 4.6:3.4, 3.1:2.9 | ExoPlaSim at 10 m ~5.0; 3.0–4.9 : 8.0–8.3 |
| Earth | 4.1; 5.6:3.8, 4.4:4.2 | 10.9; 6.9:8.0, 6.3:8.0 | 7.9; 7.0:8.0, 6.2:8.0 | NCEP 4.06; 4.5:6.6, 5.4:7.0 |
| Aquaplanet | 4.3; 5.1:4.9, 5.4:4.7 | 11.7; 7.1:8.5, 7.1:8.5 | — | trades strongest in the winter subtropics [2] |

[M] The cause: the chain's middle latitudes stand at Stone's ξ ≈ 1 (the eddies' critical state, Schneider & Walker 2006), where a
diffusivity thresholded on ξ is nought just equatorward and β⁻²-large just poleward: the direct cells run at full share to ~45°
(trades −11.8 m/s at 29° on Earth against NCEP's −4.9 at 17°), the belts' stress piles poleward (42 m/s at 63°; the pole row on
home), and straight zonal calm lines stand where `D_e = D` (B233). Lapeyre & Held themselves found eq. 15 the fragile half and
their eq. 11 (`D ∝ β^{-4/5}·ε^{3/5}`, ε the eddies' energy production) the robust one — the next candidate needs ε by law
(their §3b: the heat engine's entropy budget, Barry, Craig & Thuburn 2002), not ξ. Today's law is backwards on Earth's halves too.

## 8. The robust form benched (the owner's ruling 2026-11-11, "Bench the robust form") — it fails its gate

Built behind `VD_BENCH_EDDY_LAW=robust|robust-share|robust-belts` (`seasons::wind::eddy_rows_robust`,
`StepFields::eddy_robust`, read by `climate_bench chain-winds`; the zonal temperature by row is a new bench reading, `row_t`).
The game's climate byte-identical with the switch off: `climate-digest` on `home29.art` — record `4e27d0c5aca7e00f`, season rows
`a696ea11de92934e` [M]; the bench's switch-off winds byte-identical to §7's `today` runs (home, aquaplanet). Same three bodies and readings as §7 (home from the stored ground, Earth's charter on ETOPO, the
aquaplanet); `today`, `W-A` and `W-A share` are §7's runs read again.

**The law [S].** Lapeyre & Held 2003 **eq. 11**, `D_e = c·β^{-4/5}·ε^{3/5}` (the inverse cascade halted by `β`: Rhines 1975,
Vallis & Maltrud 1993's `k_β`; the half they found robust), with `ε` the eddies' energy production by the heat engine's entropy
budget of **Barry, Craig & Thuburn 2002** (Nature 415, 774) as Lapeyre & Held state it in their **eqs. 18–19** (`ε/T₀ = η·[Q/T]`,
`ε ∝ Q₀·δT/T₀`; the same as Singh & O'Neill 2022, Rev. Mod. Phys. 94, eq. 66: `⟨D_LS⟩ ∝ (ΔT/T₀)·⟨F_H⟩`). Read at each
latitude, as Lapeyre & Held's §3b allow where the eddies are made and spent at about the same latitude [A: the global form
is its integral, an integration by parts as their eq. 22]: the transport `F` the balance carries across a row edge does the
Carnot work `F·(−∂T/∂y)/T` per metre of latitude, spent over that metre's ring of air `m = 2π·a·cos φ·p_s/g`:
`ε = η·F·(−∂T/∂y)/(T·m)` (W/kg; `T₀` the latitude's own air). It CLOSES on what the one-layer chain holds — the step's `F`
(`f_edge`), the zonal `T`, `β = 2Ω·cos φ/a`, the column's mass — with no `ξ` and no threshold; a transport running up the
gradient does no work, so it makes no eddies (the law's own condition). The cells take the rest, `w = max(0, 1 − D_e/D)`, the
belts are spread by `|F_e| = (D_e/D)·|F|` (W-A's structure unchanged; only the law for `D_e` changes).

**The named constant.** `EDDY_ROBUST_CONSTANT` = `c·η^{3/5}` = **0.333**, by W-A's rule: the year's mean `D_e` at Earth's two 45°
rows equals Siler, Roe & Armour 2018's `D` (ERA-Interim; the eddies carry nearly all of Earth's transport there, Trenberth &
Stepaniak 2003 [2]) — measured `D_e/D` = 3.003 at a constant of 1 [M]; at 0.333 it reads 1.04 (the call-to-call feedback). A
reading on it [A, 2]: with Lapeyre & Held's `c` 1–1.44 (their Fig. 3) it means `η` = 0.09–0.16 of the transport's Carnot work,
which the chain's Earth puts at 1.95 W/m² (year; [M] from the rows) — 0.18–0.31 W/m² of eddy dissipation against Earth's
~2 W/m² of large-scale dissipation (the Lorenz cycle [2]). At `η` ≈ 1 the law would put `D_e` at 3–4× Siler's `D` at 45°: the
constant absorbs a factor 3–4 (Lapeyre & Held's `c` is a two-layer lower-layer PV diffusivity; Siler's `D` the column's moist one).

| Sea, m/s (median; 10–20° summer : winter at the S-summer and N-summer seasons) | Today | W-A | Robust | Robust, share only | Reading |
|---|---|---|---|---|---|
| Home | 2.3; 2.6:3.0, 2.0:1.2 | 3.5; 4.6:3.4, 3.1:2.9 | **2.8; 3.2:3.1, 2.6:2.1** | 3.0; 3.2:3.1, 2.6:2.0 | ExoPlaSim at 10 m ~5.0; 3.0–4.9 : 8.0–8.3 |
| Earth | 4.1; 5.6:3.8, 4.4:4.2 | 10.9; 6.9:8.0, 6.3:8.0 | **5.0; 6.6:2.8, 5.6:3.3** | 7.1; 6.9:6.6, 5.9:7.0 | NCEP 4.06; 4.5:6.6, 5.4:7.0 |
| Aquaplanet | 4.3; 5.1:4.9, 5.4:4.7 | 11.7; 7.1:8.5, 7.1:8.5 | **3.6; 4.4:3.1, 4.4:3.1** | 7.6; 6.5:7.2, 6.5:7.2 | trades strongest in the winter subtropics; ~7 [2] |

| The other readings [M] | Today | W-A | Robust | Robust, share only | Reading |
|---|---|---|---|---|---|
| Home ψ at the equator, S/N summer, 10¹¹ kg/s | 0.23 / 0.23 | 0.45 / 0.58 | 0.34 / 0.38 | 0.34 / 0.38 | ExoPlaSim 3.7–6.0 |
| Earth ψ at the equator | 0.65 / 0.44 | 0.77 / 0.44 | 0.64 / 0.45 | 0.66 / 0.42 | the winter cell ~2 [2] |
| Home polar band 60–90°; the belts' peak u | 3.8; 3.0 at 55° S | 6.2; 3.0 at 51° S | 4.0; 3.7 at 55° S | 4.6; 3.9 at 63° S | 3.1; weak belts (B148) |
| Earth polar band; westerlies; trades | 5.0; 6.4 at 51°; −5.1 at 15° S | 17.8; 42 at 63°; −11.8 at 29° S | 7.2; 10.0 at 53°; −6.6 at 21° | 9.4; 12.9 at 55°; −8.9 at 27° S | 2.4; 7.0 at 53° S; −4.9 at 17° S |
| The pole rows' u (S, N); the sea's fastest (home / Earth) | 0.3, 0.0; 8.3 / 7.9 | 53.4, 0.6; 448 / 47.6 | −2.4, 0.6; 8.8 / 11.1 | −0.3, 0.6; 8.7 / 14.1 | — |
| Settle, calls (home / Earth / aquaplanet; ≤ 12) | 12 / 9 / 2 | 10 / 7 / 2 | **14** / 10 / 2 | 11 / 7 / 2 | ≤ 12 |
| B233 sharp zonal calm rows on Earth (year; S-, N-summer) | −33, −31; −31; none | none; none; −55, −53, 49 | none; −7, 23; 7, 45 | −39, −37; −37, 31; ±39–41 | NCEP: none; −35 (Jan); −29 (Jul) |

(B233 reading [M]: a row whose sea speed is under half the rows three away on both sides with ≥ 60 % of its sea under half the
field's median. Home's southern-summer row at 41–43° stands in every variant, today's included — not the eddy law's. The
aquaplanet is zonal by construction: every variant draws its calm belts as rows.) **Cost** [M]: the law is 89 edges × two
logarithms and one exponential a step; the aquaplanet's whole run 32.67 / 33.35 s today against 33.05 / 33.26 s robust
(alternated, 4 threads): +0.5 %, inside the noise — PASS per call; but home settles in 14 calls against today's 12
(re-run for this step), so a home climate solve costs ~17 % more.

**Verdict.** FAILS: the shape gate on all three bodies (backwards everywhere, worse than today on Earth and the aquaplanet);
the sea median (Earth +22 %, home 2.8 against ~5.0); ψ (home 10× under); the settle on home (14 calls). PASSES: no runaway pole
row (W-A's 448 m/s gone), the eddies' share smooth in latitude (no `ξ` cliff), Earth's year map without a straight calm row, the
cost. **The cause** [M]:
1. **The belts by the eddies' HEAT flux carry westerly stress into the winter trades.** The eddies' share reaches 0.2–0.3 at
   the winter 15° (Earth; `F` 3–4 PW there), so `|F_e|` spreads the westerly torque return into the trades and cancels them:
   at Earth's winter 15° the cell is the stronger (ψ 0.85–0.96 against the summer cell's 0.59–0.61 × 10¹¹, `w` 0.74–0.79),
   yet the speed is 2.8–3.3 m/s against 6.6–7.0 with today's belts (share only). The surface's westerly stress is where the eddies'
   MOMENTUM flux converges, poleward of the jet, with divergence over the subtropics [2: Peixoto & Oort 1992; Held 2000] — a
   different shape from the heat flux's.
2. **Share only, the handover is too gentle.** `β^{-4/5}·ε^{3/5}` with `ε ∝ F·|∂T/∂y|/cos φ` gives Earth `D_e/D` 0.6–0.7 at
   30–35° and 1 only near 47°: the cells carry the transport to ~40°, the trades −8.9 m/s at 27°, the median 7.1. Only the
   aquaplanet's halves come right (6.5:7.2).
3. **On home the eddy share cannot reach the shape or the size.** Every variant leaves the summer half's cell as strong as the
   winter's (`g_ms` 22 against 32 kJ/kg at 15°, the rising branch's season mean hopping between hemispheres, sin φ −1.0 to +1.0)
   and ψ 10× under ExoPlaSim's: §2.3's `F` and `g_ms`, as §4.1 expected ("W-A cures the shape, not the size") — here not even the
   shape. In the southern summer the law pushes the right way (the summer 15° eddy share 0.54–0.58 against the winter's
   0.19–0.21, the cells' share 0.43 against 0.81), too weakly; in the northern summer not at all (0.27–0.29 against 0.31–0.37).
4. **The settle**: the share now reads each step's `F` and `∂T/∂y`, a new path for the call-to-call loop (through the vapour's
   eddy share and the land's water): home 14 calls against today's 12; Earth 10 against 9 (14 at a constant of 1).

**Next candidate.** (a) Keep eq. 11's `D_e` (the robust half held: smooth, no cliff, no pole runaway) and bench **the belts by the
eddies' momentum flux convergence** (Green 1970; White 1977; Stone & Yao 1987 — §4.1 item 3, the reading W-A deferred) on the
one layer's rows, gated first on Earth's and the aquaplanet's halves (cause 1). (b) The halves' remaining part and home's size are
the cells' inputs, not the eddy share: §4.1 item 5 (the Earth pair, measured together) and W-B for `F`. (c) A reading, not a law:
Eusebi, Schneider & Thompson 2026 (arXiv 2609.06787, read for this step) find GCM atmospheres "marginally critical" with no
substantial inverse cascade (eq. 11's premise; Schneider & Walker 2006) and the Rhines scale too long at slow spin; their
near-surface `D ∝ c·U^0.9·(fa)^0.6·β^{-0.5}/(1 + α²·U^0.8·(fa)^{-0.8})` holds a GCM-fitted power (`χ^{-0.4}`) and two fitted
numbers (`α` 0.1, `τ_Q` 6 days) — refused as law by B113's rule unless the owner rules otherwise.

Pictures (owner-ready, `~/Downloads/voxeldust_wind_robust_2026-11-11/`): `shape_gate_halves.png` (the gate on three bodies),
`earth_maps_today_wa_robust.png` (with NCEP's January / July / year), `home_maps_today_wa_robust.png`,
`aquaplanet_maps_today_wa_robust.png` (speed on one scale, arrows), `<body>_zonal_u.png` (the year's zonal east wind; NCEP on
Earth; ExoPlaSim's recorded readings on home), `<body>_psi_solstices.png`, `<body>_eddy_share.png` (W-A's cliff against the
robust form's smooth share).

Sources read for this step [S]: Lapeyre & Held 2003 (eqs. 1, 11, 14–15, 18–19, 22; §3b); Singh & O'Neill 2022, Rev. Mod. Phys.
94, 015001 (§VI.2.2, eq. 66, on Barry et al. 2002 — whose own text is paywalled; its form is taken from these two); Chang &
Held 2021, JAS 78, 97 (the passive-tracer and two-layer scalings, eqs. 3, 5, 7); Eusebi, Schneider & Thompson 2026, arXiv
2609.06787. Second-hand [2]: Earth's Lorenz-cycle dissipation; Trenberth & Stepaniak 2003; the eddy momentum flux's shape.

## 9. B243's two laws benched ("Two more laws on bench") — neither closes on the one-layer chain

Built behind `VD_BENCH_BELTS=momentum` (`seasons::wind::eddy_momentum_rows`, `StepFields::eddy_momentum`; the robust law's
`D_e` kept, `robust_edges`) and `VD_BENCH_LOWER=mixed` (`StepFields::lower_mixed`), beside §8's `VD_BENCH_EDDY_LAW`. The
game's climate byte-identical with every switch off: `climate-digest` on `home29.art` — record `4e27d0c5aca7e00f`, season rows `a696ea11de92934e` [M]. The same three bodies and readings as §7–§8; `today` is §7's run,
`robust (§8)` was run again (the same numbers as §8).

**(1) The belts by the eddies' momentum-flux convergence.** The law [S/A]: the quasi-geostrophic Taylor identity
`v'q' = −∂_y(u'v') + ∂_z(f·v'b'/N²)` (Edmon, Hoskins & McIntyre 1980), integrated over the column, makes the surface's drag
the column's eddy PV flux with the surface's heat flux, `C_D·|U|·u_s = −∂_y∫u'v'dz = ∫v'q'dz + f·(v'b'/N²)_s`; under Green
1970's down-gradient closure (`v'q' = −K·∂_y q̄`, `v'b' = −K·∂_y b̄`), ONE `K` through the troposphere (the tropopause's PV jump
not mixed), on a β-plane with the thermal wind's shear constant in height, it is `drag = K·(f²Λ/N² − β·H) = K·β·H·(ξ − 1)` —
westerly only where Stone's `ξ` passes one, easterly (the momentum flux diverging) where it does not. `K` = eq. 11's `D_e`, `N`
and `H` the column's. White 1977's and Stone & Yao 1987's own texts were not readable here (paywalled; AMS blocked the fetch):
the form is derived from the identity and Green's closure, and Wu & White 1986 (abstract) found on the sphere that the
surface flow needs "detailed specification" of the transfer coefficient's variation. The torque return is kept: the law's
signed stress is the belts' shape, scaled to return the cells' easterly torque — which needs the law's own net torque to be
westerly.

MEASURED — the law's own torque over the cells' easterly torque, by season: aquaplanet −0.89 to −0.99; Earth −1.13 to +0.31
(westerly only around the northern summer, seasons 2–7); home −2.3 to −21 (nought where the cells' torque was not easterly).
The chain's climate is subcritical equatorward of ~50° (aquaplanet `ξ` 0.06 / 0.34–0.40 / 0.68–0.78 / 1.9 at 15° / 35° /
45° / 60°; Earth 0.01–0.02 / 0.44–0.53 / 0.78–0.86 / 1.8–2.3), and the torque weighs the low latitudes, so the law's net
stress is EASTERLY: where it is, nothing returns the cells' torque (the aquaplanet loses every westerly — the polar band 0.04
m/s, calm rows at every latitude past 49°, angular momentum no longer closed); where it is barely westerly (Earth's northern
summer, +0.06 to +0.31) the return multiplies a small residual 3–16× — Earth's westerlies 33 m/s at 69°, the trades −19 m/s,
the sea's median 18.9 m/s, the fastest 81.5 m/s, and the chain does not settle (30 calls, unconverged). The two lawful
alternatives close no better: the same identity with the tropopause mixed (the two-layer model with equal diffusivities) is
`−K·β·H` everywhere (easterly); Green's `K` decaying over the eddies' own depth `h` gives `K₀·(f²Λ/N² − β·h)`, which Held
1978's eddy depth (Charney's `h = f²Λ/(β·N²)`) makes nought identically, and any other `h` is a knob. → STOP for (1): the
surface stress is the small residual of two large terms whose balance is the PV mixing's VERTICAL structure, which the one
layer does not hold (Wu & White 1986's finding, measured here).

**(2a) The QE upper branch** (`h_T` the convecting band's subcloud moist energy: the ratio 1 in place of Siler's 1.06) — read
first on today's season rows [M, offline]: the gross moist stability at the equator becomes 0.8–1.5 kJ/kg on Earth (today
21–22: ψ ×14–27), 0.5 on the aquaplanet (×42), 6.8–8.4 on home's (today 26–28, ExoPlaSim 13–16: ×3–4, home's ψ there
~0.8–0.9 × 10¹¹, still 4–7× under ExoPlaSim's) — and on home it is NOUGHT OR BELOW on 34 of 90 rows at both solstices (the summer hemisphere outside the band, where the surface's moist energy
passes the band's, |F| up to 2.0 PW there): ψ is undefined, and no lawful floor exists in one layer (the 1.06 stands for the
outflow's moist energy over the inflow layer's, a vertical structure). → STOP for (2a); not built.

**(2b) The lower branch as deep as the mixed layer** (the row's condensation level, Romps 2017 by the chain's own
`condensation_level_m` — `cloud_heights`'s lifted layer; its capped trade layer `z_i` needs the surface fluxes the step does not
hold, so the trades' layer is under-read). By construction it moves `v` only, never ψ: the balance reads `v·δ =
ψ/(2πa·cos φ·ρ)` [A, the code] — it cannot touch home's weak cell. MEASURED: the winds within a few hundredths of today's
(home ψ the same, 0.23 × 10¹¹; Earth 4.13 against 4.12; the aquaplanet 4.45 against 4.35), the halves as today's.

| Sea, m/s (median; 10–20° summer : winter at the S-summer and N-summer seasons) | Today | Robust (§8) | Momentum belts (eq. 11's share and `D_e`) | Mixed-layer lower branch | Reading |
|---|---|---|---|---|---|
| Home | 2.3; 2.6:3.0, 2.0:1.2 | 2.8; 3.2:3.1, 2.6:2.1 | 3.0; 3.3:3.1, 2.6:2.0 | 2.3; 2.6:3.1, 2.1:1.2 | ExoPlaSim at 10 m ~5.0; 3.0–4.9 : 8.0–8.3 |
| Earth | 4.1; 5.6:3.8, 4.4:4.2 | 5.0; 6.6:2.8, 5.6:3.3 | **18.9**; 6.9:6.3, 6.2:**25.0** | 4.1; 5.7:3.8, 4.3:4.2 | NCEP 4.06; 4.5:6.6, 5.4:7.0 |
| Aquaplanet | 4.3; 5.1:4.9, 5.4:4.7 | 3.6; 4.4:3.1, 4.4:3.1 | 4.8; 6.5:7.2, 6.5:7.2 (no westerlies) | 4.5; 5.2:5.1, 5.5:4.8 | trades strongest in the winter subtropics [2] |

| The other readings [M] | Today | Robust (§8) | Momentum belts | Mixed-layer lower branch | Reading |
|---|---|---|---|---|---|
| The law's own torque over the cells' easterly torque, by season | — | — | aquaplanet −0.99…−0.89; Earth −1.13…+0.31; home −21…−2.3 (nought where the cells' torque is not easterly) | — | one closes the budget |
| Home ψ at the equator, S/N summer, 10¹¹ kg/s | 0.23 / 0.23 | 0.34 / 0.38 | 0.34 / 0.38 | 0.23 / 0.23 | ExoPlaSim 3.7–6.0 |
| Earth ψ at the equator | 0.65 / 0.44 | 0.64 / 0.45 | 0.71 / 0.41 | 0.64 / 0.44 | the winter cell ~2 [2] |
| Polar band 60–90° (home / Earth / aquaplanet) | 3.8 / 5.0 / 4.9 | 4.0 / 7.2 / 7.3 | 4.0 / **35.9** / **0.04** | 3.9 / 5.0 / 4.9 | 3.1 / 2.4 / — |
| Westerlies' peak u (Earth; aquaplanet) | 6.4 at 51°; 6.8 at 57° | 10.0 at 53°; 10.0 at 59° S | **32.8 at 69°**; **none** | 6.4 at 51°; 6.8 at 57° | 7.0 at 53° S; 40–50° [2] |
| Earth's trades; the sea's fastest | −5.1 at 15° S; 7.9 | −6.6 at 21°; 11.1 | −19.1 at 27° S; **81.5** | −5.1 at 17° S; 7.9 | −4.9 at 17° S; 9.2 |
| Settle, calls (home / Earth / aquaplanet; ≤ 12) | 12 / 9 / 2 | 14 / 10 / 2 | 14 / **30, unconverged** / 2 | 12 / 9 / 2 | ≤ 12 |

**Verdict.** (1) fails — the law's net torque is easterly or a small residual; with the return kept the westerlies vanish
(aquaplanet), blow up (Earth: 18.9 m/s median, 30 calls unsettled) or never form (home); the shape gate's one "pass" (aquaplanet
6.5:7.2) is the cells unopposed. (2a) cannot be built (ψ undefined on 34 of home's 90 rows, ×14–27 at Earth's equator). (2b) reads but cannot move ψ and
moves the winds by hundredths (Earth's halves stay backwards: fails the shape gate as today does). The pair is adopted only together and only if all three pass: NOT ADOPTED. Nothing passes, so nothing is
combined. The game's chain unchanged.

**What the bench shows.** Both remaining levers of the one-layer chain — the belts' shape (where the eddies' momentum
converges) and the cells' mass flux (the gross moist stability) — are set by the atmosphere's VERTICAL structure (the depth over
which the eddies mix PV; the moist energy of the outflow over the inflow layer), which one layer does not hold. Every lawful
one-layer reading of them has now stopped (W-A, §8, (1), (2a)). **Next**: W-B (§4.2: two layers, the winds inside the step) is
the road that holds both — after its performance design (Q6); until then today's chain stands (B240: the world move does not
wait), the shelves as calm as the wind.

Pictures (`~/Downloads/voxeldust_wind_belts_2026-11-11/`): `shape_gate_halves.png`, `<body>_maps.png` (today / robust (§8) /
momentum belts, NCEP's on Earth; one colour scale, arrows), `<body>_zonal_u.png` (with the mixed-layer variant; NCEP on Earth;
ExoPlaSim's recorded readings on home), `<body>_psi_solstices.png`, `<body>_eddy_share.png`.
