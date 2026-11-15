# The storm waves at each coast, by law, for law 4 and the cool-water carbonate: sources (ruling B236)

A read-only study, 2026-11-11, beside slice S0. Nothing built or run in the repository; the arithmetic ran in a scratch
script (CEM growth, linear waves, Weibull and Rice winds). The question: how the solve copy gets each coast's storm-wave
climate over a pass, so law 4's wave term `D(h) = D_g + f_w·Ri_c²·u_b(h)³/(c_d·s·g)` (shelf study §2.4) and the cool-water
factory's top (carbonate study §3, B235) run on the game's own fields, on any body. B224 Q5 put law 4 in WITHOUT waves.

**Marks.** [S] read at source this session; [2] an abstract, snippet, wiki or restatement (named); [M] from memory; [A] my
arithmetic. Earth numbers are READINGS or NAMED calibrations (B38). **Unreachable** (TLS, 403, copy walls): the CEM PDF,
Young 1997, Friedrichs & Wright 2004, Peters & Loss 2012, Lorenz & Hayes 2012, Monahan 2006 (his 2005 ECMWF paper read).

## 0. The answer in brief

1. **The growth law closes on held fields.** Wind-sea height and period follow from the 10 m wind, the fetch and the
   duration (the CEM's JONSWAP-based laws; Pierson–Moskowitz's fully developed limit). The fetch is a walk over the solve's
   own `ocean` nodes along the wind on the sphere. The climate chain holds each season's wind per 2° cell. No new data.
2. **The mean wind cannot give the storm waves. Only the distribution can** [A, §3.1]. `u_b³` at depth is set by the
   wind distribution's tail. With the Earth storm track's mean wind (9 m/s, Weibull k 2), `<D_w>` at 50 m is 1.5 × 10⁷
   m²/yr; the mean wind alone gives 4 × 10⁴. At 120 m the two differ by a factor of 10⁶.
3. **`f_w` disappears.** The time mean of `D_w` is `Ri_c²·<u_b(h)³>/(c_d·s·g)` over the whole wave climate [A]: no share,
   no "design storm" (a storm with a share is two knobs, and no pair fits every depth).
4. **The distribution's width is the open part.** The speed pdf follows from the vector wind's mean and fluctuation
   (Monahan 2005 [S]). The chain holds the mean; the fluctuation has two lawful held parts: the 16 seasons' winds and the
   storm list's belts (`vd_weather_shard::list::belt_reading`, B147–B148). Trade surges, easterly waves and tropical
   cyclones have **no law in the game**.
5. **The home planet's answer depends on the parked wind** (B111–B113, B173). Its stored year sea wind is 1.0 / 2.3 / 4.9 /
   8.2 m/s at 5 % / median / 95 % / most (status file [S, repo]); ExoPlaSim gives 6.0 m/s. The waves' reach `h_w` (where
   `<D_w>` falls to `D_g` = 10⁴ m²/yr) is **12 m at 2.3 m/s, 85 m at 4.9, 114 m at 6.0** (Weibull k 2) [A]. The windiest
   sea's year wind (8.2 m/s) gives a base of ~45 m. The wave term inherits the wind's defect at about the sixth power.
6. **The shelf and the carbonate's top are law 4's output, not new laws.** The rollover sits near `h_w`. A cool-water
   factory producing over its depth class has its grains stripped above `h_w` by the same diffusion: the "shaved shelf" of
   southern Australia (bare above ~70 m, accumulating below the swell base ~130 m [2]) appears without a "top" law.
7. **A defect found:** `solve::coast_band` scales the storm wave's HEIGHT by the air's density; the densities change how
   FAST waves grow, not their fully developed height (Lorenz & Hayes 2012 [2]). A 28.7-bar body with Earth-like air
   would read ~25–30 × Earth's band [A]. The cure is the computed wave climate (it also replaces `CLOSURE_DEPTH_EARTH_M`).
8. **Cost** [A, ESTIMATE]: the fetch rose and the per-node moment table cost seconds per climate call (every 8th pass),
   minutes per home solve. The numerics are the risk: `D` spans 10⁴–10⁹ m²/yr over tens of metres (§7).

## 1. What the solve holds

| Need | Where | State |
|---|---|---|
| Season wind per cell | `seasons::chain::SeasonAir::speed_m_s`, `SeasonWinds` (cells' law + Gill's departures, east/north) | [S, repo]; 16 seasons × 90 rows × 180; the copy holds it in `CopyClimate.seasons`, run every 8th pass |
| Storm belts | `vd_weather_shard::laws` (Eady, Stone's supercriticality, Ekman spin-down), `list::belt_reading` (birth rate, rows, lives), `WIND_SHARE` 1.12, `GROWTH_EFOLDS` 1.76, `DECAY_SHARE` 0.165 | [S, repo]; f64, server only, reads the chain's season rows; the copy (bins) may call it, the game's solve may not (terrain is below it) |
| Sea geometry | `ocean` nodes, `sea_z`, lattice chords; the running sea every pass | [S, repo] |
| Today's wave | `coast_band`: Earth's 10 m × ρ_air/1.225 × 9.81/g; no period, no wind | [S, repo]; §2.3 |
| Gravity, fluid, sediment | body facts; sediment 2 400 kg/m³ named (B224 Q6) | [S, repo] |

## 2. (1) Wave growth from wind, fetch and duration

### 2.1 The laws
- **CEM fetch-limited growth** (USACE 2002, Part II-2, eq. II-2-36; quoted in `2026-10-19/lake_shore_laws_design.md` [2]):
  `g·H_m0/u*² = 4.13 × 10⁻²·(g·X/u*²)^½`, `g·T_p/u* = 0.651·(g·X/u*²)^⅓`. The CEM builds these from "the JONSWAP growth
  law for peak frequency, an equation for the fully developed frequency, plus a group-velocity assumption" [2: CEM page
  snippet]. **Fully developed** (II-2-37): `g·H_m0/u*² = 2.115 × 10²`, `g·T_p/u* = 2.398 × 10²` [2: the same snippet; its
  exponent sign OCR-garbled]. `u* = U₁₀·√C_D`, `C_D = 0.001·(1.1 + 0.035·U₁₀)` [M; credited to Resio et al. 2002 by a UW thesis
  [2]]. **Duration-limited:** the equivalent fetch from `g·t/u* = 77.23·(g·X/u*²)^0.67` [M].
- **Pierson & Moskowitz 1964** (fully developed): `H_s ≈ 0.21·U₁₉.₅²/g`, `ω_p ≈ 0.877·g/U₁₉.₅` [M]. **JONSWAP** (Hasselmann
  et al. 1973): the fetch laws behind the CEM's [M]. The client's sea already draws Pierson–Moskowitz energy (B107–B111).
- [A] The two fully developed limits part as the wind rises (Earth's g):

  | U₁₀ m/s | 2.3 | 4.9 | 8.2 | 10 | 15 | 20 |
  |---|---|---|---|---|---|---|
  | CEM H / T_p | 0.13 m / 1.9 s | 0.66 / 4.3 | 2.0 / 7.5 | 3.1 / 9.3 | 7.9 / 14.8 | 15.5 / 20.7 |
  | P–M H / T_p | 0.12 / 1.7 | 0.54 / 3.7 | 1.5 / 6.1 | 2.3 / 7.5 | 5.1 / 11.2 | 9.0 / 15.0 |
  | CEM fetch / hours to full development | 17 km / 16 h | 82 / 36 | 249 / 62 | 388 / 78 | 977 / 124 | 1 925 / 173 |
  | CEM wave base `gT²/4π` | 3 m | 14 | 44 | 68 | 171 | 336 |

  A season (~25 days on the home planet) fully develops every seasonal sea. A storm (Earth's median life 2–4.5 d, design
  §17.1) does not, from ~15 m/s up: the storm's sea is duration-limited by its own life from the list's laws.

### 2.2 The fetch over the game's own sea
- At each shelf node and direction: the great-circle distance upwind over `ocean` nodes to land. It is walked in the
  body's 3-D frame (no chart, B107), at 8 km near the coast and on the copy's coarse shelf blocks beyond. The walk ends
  where the growth law saturates (the CEM's `g·X/u*² ≈ 2.6 × 10⁷` [A]), which is the law's own end, not a cap.
- The seasonal sea uses the season's wind direction. A storm's wind turns through the rose as it passes, so its sea uses
  the rose's mean. Recomputed every climate call: the coast moves as the sea rises.
- [A] The fetch moves `h_w` strongly (Weibull mean 7 m/s, k 2): **8 / 25 / 56 / 131 / 259 m at 20 / 100 / 300 / 1 000 /
  3 000 km.** Narrow seas and bays get shallow shelves by law, as Loss & Peters found for fetch (§5).
- Shallow-water growth (Young & Verhagen 1996's depth-limited forms [M]) and the shelf's bottom friction are left out at
  first. Both shorten waves over wide shelves. Registered.

### 2.3 Any body
- **Densities:** "liquid and air densities affect how fast waves grow, but not their fully-developed height" (Lorenz &
  Hayes 2012, Icarus 219 [2: abstract via search]). The growth rate is `β/ω = f_M·(ρ_a/ρ_f)·(u*/c)²·cos²` (Miles 1957), or
  Donelan & Pierson 1987's `0.194·(ρ_a/ρ_f)·[(U_{π/k}/c)·cos − 1]²` (both as Hayes et al. 2013 state them [S]).
- [A] **A proposal:** keep the height limit in `U²/g`, and stretch the CEM's nondimensional fetch and duration by Earth's
  `ρ_a/ρ_f` over the body's. Thin air grows waves slowly: a storm's life then cuts them short.
- **Onset:** about 1.5–2 m/s at 10 m on Earth's sea water (Plant 1982; Donelan & Pierson 1987); 0.4–0.7 m/s on Titan's
  hydrocarbons, "varying primarily with liquid viscosity" (Hayes et al. 2013 [S]). The home planet's median sea wind
  (2.3 m/s) sits near its onset.
- **`coast_band` is therefore not the law** (`solve.rs:3090` [S, repo]): its `ρ_air/1.225` multiplies the height itself.
  A defect, registered; the computed climate replaces it. No air: no waves, `D_w = 0`. No sea: no domain.

## 3. (2) The storm statistics from the climate the game holds

### 3.1 Why the mean wind cannot do [A]
CEM waves at 1 000 km fetch, linear `u_b = πH/(T·sinh kh)`, `D_w = Ri_c²·u_b³/(c_d·s·g)` (Earth s, g), m²/yr:

| Wind (mean, Weibull shape) | `<D_w>` 20 / 50 / 80 / 120 m | `D_w` at the mean wind, 50 m | `h_w` (`<D_w>` = 10⁴) | H_12h / T | its `gT²/4π` |
|---|---|---|---|---|---|
| Earth storm track 9 m/s, k 2 | 1.7e8 / 1.5e7 / 2.1e6 / 1.8e5 | 4.0e4 | 176 m | 15.4 m / 15.0 s | 175 m |
| Earth trades 7 m/s, k 3.5 | 6.2e6 / 2.2e5 / 1.1e4 / 2.3e2 | 27 | 85 m | 6.0 / 11.5 | 103 m |
| Home, a place at the median 2.3 m/s, k 2 | 7.0e2 / 0.3 / ~0 / ~0 | ~0 | 12 m | 1.3 / 5.9 | 28 m |
| Home, a place at the 95 % 4.9 m/s, k 2 | 3.6e6 / 1.7e5 / 1.2e4 / 3.8e2 | ~0 | 85 m | 6.9 / 11.8 | 108 m |
| Home at ExoPlaSim's 6.0 m/s, k 2 | 1.6e7 / 1.0e6 / 9.3e4 / 4.1e3 | ~0 | 114 m | 9.5 / 12.7 | 126 m |

The tail decides: at Weibull mean 7 m/s, `h_w` is **161 / 131 / 110 / 82 / 59 m for k 1.6 / 2 / 2.5 / 3.5 / 5**. Its
dependence on `D_g` is mild (199 / 166 / 131 / 98 m at `D_g` 10² / 10³ / 10⁴ / 10⁵). The CEM's large fully developed limit
inflates the storm-track row; the Pierson–Moskowitz limit would make it shallower.

### 3.2 The speed distribution from the vector wind (Monahan)
- Monahan 2005 (ECMWF workshop, the precursor of *J. Climate* 19, 497–534, 2006) [S]: "the pdf [of] sea surface wind speeds
  is well-approximated by the Weibull distribution", though not perfectly. "The standard deviation of w is largest in the
  midlatitude extratropics (in the storm tracks), and generally decreases towards the equator, but with a local maximum
  along the [ITCZ]". The conclusion: "the moments of the scalar sea surface wind speed can be quite accurately predicted
  given a knowledge of the moments of the vector wind". A Gaussian vector wind (the Cakmur–Miller–Torres form, i.e.
  Rice) misses the tropics' negative skewness. The empirical cure adds the along-mean skewness and kurtosis,
  "parameterised in terms of the lower moments".
- **So the pdf needs only the mean vector wind (held) and the fluctuation's standard deviation σ (not held).** [A] With
  Rice at the home planet's 2.3 m/s mean vector: `h_w` **7 / 25 / 71 / 127 m at σ 1 / 2 / 3 / 5 m/s**; at 6.0 m/s:
  34 / 67 / 98 / 143 m. Without σ the shelf law has no answer.

### 3.3 σ by law: what the game can supply
1. **The seasons (held, closes).** Each node's 16 season winds are a distribution; a season fully develops its sea. On
   the home planet the year's windiest sea (8.2 m/s) gives a base of ~45 m (§2.1); a windier season is unmeasured.
2. **The storm list's belts (closes, laws judged).** `belt_reading(body, λ)` gives each season's birth rate, latitudes and
   lives; the radius is a quarter of the Eady wave, the peak wind 1.12 × the shear velocity (design §17.2). Each node's
   share of time under a storm, its wind and duration follow in closed form. The laws held on the Earth-words aquaplanet
   (~5 storms a hemisphere against ~5.4 published); the home planet is **calm by law** (B148; Ferreira et al. 2014 at 54°).
   Gaps: the 1.12 is an 850 hPa wind (Cornér et al. 2025), its surface share a further calibration (or WL28's drag law,
   design §3.3); a moving storm's "trapped fetch" [M], registered.
3. **The EKE scaling (a cross-check).** "The eddy kinetic energy scales approximately linearly with the dry mean
   available potential energy averaged over the baroclinic zones". "Near-surface EKE scales approximately linearly with
   total EKE". The approximate MAPE "scales like the vertically integrated Eady growth rate squared times the baroclinic
   zone width squared" (O'Gorman & Schneider 2008 [S]). This is a lawful σ² once its ratio is fixed from their runs (a
   named calibration, unread). It reads the same gradients as item 2.
4. **What no held law gives.** The trades' synoptic surges and easterly waves, monsoon bursts, and tropical cyclones (Earth's
   tropical shelves' storm waves; their genesis needs warm seas [M], absent on the home planet's 13–19 °C air, B148).
   Swell from remote belts would need the wave-action balance (ecWAM, Apache-2.0; the waves study's plan [S, repo]).
   Importing Earth's σ (Monahan's SeaWinds fields) as a named calibration would carry Earth's storminess onto a body
   that is calm by its own laws. **Not recommended** (B41: "proper laws, never Earth").

### 3.4 One distribution, every statistic derived from it
- **Hallermeier's closure** `h_in = 2.28·H₁₂ₕ − 68.5·H₁₂ₕ²/(g·T₁₂ₕ²)`. Here `H₁₂ₕ` is "the significant wave height exceeded
  for a total of approximately 12 hours in an average year, … about 0.137% of the time"; Birkemeier 1985's 1.75 / 57.9;
  Hallermeier 1983's outer limit `h_out = 0.018·H_s·T_s·√(g/(d₅₀(s − 1)))`. Houston 1995's `h_in ≈ 6.75·H̄_s` encodes
  Earth's wave statistics (Coastal Wiki [S], quoting each). The study's distribution gives `H₁₂ₕ` directly (table §3.1).
- **No two wave populations.** Loss & Peters 2010 (32 buoys, 1996–2008): "time averaged wave spectral densities
  consistently exhibit unimodal distributions" [S, GSA abstract]; the chance of reaching the bed rises continuously with
  shoaling and "varies with wave fetch"; modal wavelengths ~75 m (Gulf, Caribbean), ~110 m (open Atlantic); Peters & Loss
  2012 [2: press]. A fair-weather and a storm base are readings of one distribution, never two laws.

## 4. (3) The share of time `f_w`
- [A] Law 4 is a capacity diffusion of rock already laid: its flux is `D(t)·∇z`. Over a pass the slope barely moves (the
  shelf equilibrates within a pass, shelf study §3.3), so the mean flux is `<D>·∇z` and `f_w·u_b³` becomes `<u_b³>`.
  Whether floods and storms coincide does not enter; the equilibrium slope is `<q>/<D>`.
- That holds while the bed's mud is free to move. Friedrichs' slides run the gravity flows only while the river supplies
  fluid mud (the Pila mouth: 30 days a year [S, shelf study]); in that SUPPLY-LIMITED form the flood–storm coincidence is a
  named Earth calibration (Eel, Po). Registered as the alternative. The capacity form fits law 4's structure.
- Tidal currents add to `U_max` in Friedrichs' closure (the Pila's "tides alone h* 40 m"). The game's tides come from the
  almanac (T2). Registered.

## 5. (4) The shelf's profile, the wave base and the cool-water carbonate's top
- **The rollover from the moment.** With `<D>(h)`, law 4's equilibrium slope `α = q/<D>(h)` is flat while `<D_w>` dominates
  and steepens near `h_w` (Friedrichs & Wright 2003: "deeper and broader with decreasing sediment supply, … increasing wave
  height and/or increasing wave period" [2]). `h_w` (§3.1) is the bench's first prediction of the break.
  Readings: subaqueous-delta rollovers 6–59 m; New Jersey's Miocene shelf edges 60–130 m; Earth's mean break ~140 m,
  which carries its lowstands (shelf study §2.7). The game's sea does not fall until eustasy is ruled (B236).
- **The grain's own wave base (a reading).** The depth where the 12-hour wave's bed velocity reaches the grain's threshold of
  motion under waves (Soulsby & Whitehouse 1997's critical Shields number, already in `l1::delta_fans`; the wave friction
  factor [M]); Hallermeier's `h_out` the published form of the same idea. It reads g, s, d₅₀ and the climate.
- **The cool-water factory's top.** Cool-water carbonate "is flushed and bypassed offshore" like siliciclastics (Reijmer
  2021 [S, carbonate study]). West Eucla's "shaved shelf": the floor "shallower than 70 m water depth, the base of wave
  abrasion, is bare" (James et al. 1994). Otway: abrasion −70 m, swell base −130 m, storm base below −250 m; accumulation
  "patchy (3-5 cm/ky) to nonexistent" above the abrasion depth, "2-50 cm/ky" at the shelf edge (Boreen & James). Lacepede:
  swells move sediment to 140 m, production to 350 m (James et al. 1992) [2: snippets of the three abstracts].
  **Recommended:** production a source over the factory's depth class (Laugié's 0–200 m), its grains moved by law 4's
  `<D>`; the shaved shelf and the accumulation below `h_w` are outputs. The C factory's rate stays open.

## 6. Which parts close on held fields, which wait

| Part | Closes now? | Waits for |
|---|---|---|
| Growth (fetch, duration, fully developed) | yes: chain wind, ocean nodes, g; CEM/P–M named | — |
| Fetch rose per shelf node | yes: geometry walk | — |
| Any body (densities, onset) | yes [A, proposal] | Lorenz & Hayes 2012 read first-hand |
| The seasons' variance | yes (16 seasons) | — |
| The storms' variance | yes, from the belt laws (the copy reads `vd-weather-shard`; for the game the pure laws move into `vd-terrain`, one source) | the 850 hPa → 10 m share (named) |
| The mean wind's size on the home planet | NO: a third of ExoPlaSim's | the parked wind research (B111–B113, B173) |
| Trades' surges, tropical cyclones, swell | NO | laws not in the game; swell = a wave-action solve (registered) |
| `f_w` | absorbed (§4) | supply-limited variant registered |

## 7. Into the solve copy, and its price [A, ESTIMATE]
- **The hook:** `ACCOMMODATION_SHELF_WAVES`, the next free bit. Per climate call (every 8th pass, as the chain), for every
  sea node shallower than the deepest `h_w` the call can give: the fetch rose (16 directions); the season winds and the
  belts' storm share and peak wind per cell; and the table `<D_w>(h)` on a log grid of depths (~48, 1–1 000 m), read by
  law 4 each pass at the node's own `h`. Both runs on all cores in fixed order (B64). ~0.6–1.5 M shelf nodes × 48
  floats ≈ 0.1–0.3 GB; seconds a call; ~2–10 min a home solve.
- **The numerics are the risk.** `D` rises from `D_g` 10⁴ to 10⁸–10⁹ m²/yr within tens of metres; the bench's CG on the
  level resolving `√(D·Δt)` by eight blocks cannot pick one level for that range. Bench beside it the O(N) walk to the
  equilibrium surface `α = q/<D>(h)` (shelf study §4.3): the topset equilibrates within a pass, only the foreset needs time.
- **SL6:** nothing crosses. The result is the rows' height; the climate record does not change.
- **Bench order** (maps each; one planet solve at a time): (1) the wave-climate map (`H₁₂ₕ`, `h_w`, fetch) from the stored
  climate, no solve: the home planet, the Earth-words aquaplanet, the desert world (no sea); (2) one home solve with the
  waves, side views at a shelf beside law 4 without them; (3) the convergence gate's twins (B47).

## 8. Questions for the owner (recommendation first)

1. **The statistic: the time mean `<u_b³>` over the whole wave climate** (no `f_w`, no design storm). **Recommended.** Price:
   nothing beyond §7. Refused by me: one named storm with a share (two knobs; no pair fits every depth, §3.1).
2. **The width of the wind's distribution:** (a) **recommended** — the 16 seasons plus the storm list's belts, the same
   laws as the live weather; the home planet then reads calm (shallow shelves, `h_w` ≲ 45 m). (b) Monahan's SeaWinds σ as
   a named Earth calibration: fills the tropics, but imports Earth's storminess, against B148. (c) Wait for the wind's
   research. Price of (a): the home planet's shelves are as calm as its wind, until the wind is cured (a world change then).
3. **One growth law for the lakes, the shelf and the drawn sea:** the JONSWAP/CEM fetch law with **the Pierson–Moskowitz
   limit** (the client's sea, B107–B111; the lakes' fetch-limited waves unchanged). **Recommended.** Or the CEM's own limit,
   which reads 1.4–1.7× higher from 10 m/s up [A].
4. **The densities:** the height limit `U²/g`, fetch and duration stretched by the density ratio (Miles); `coast_band`
   and `CLOSURE_DEPTH_EARTH_M` retired into the computed climate at the world move. **Recommended**; Lorenz & Hayes read
   first-hand before the build.
5. **The fetch:** walked on the solve's own sea every climate call, in 3-D, ending where the law saturates.
   **Recommended.** Price: ~1 day of copy code.
6. **The cool-water top as law 4's output** (production over its depth class, grains moved by `<D>`). **Recommended**
   (B235's wait ends with this). Its rate law stays open.
7. **Swell, tides, tropical cyclones, shallow-water growth:** registered, not in the first bench. **Recommended.**
8. **The storm laws' home:** the pure laws (`laws.rs`, the belts' closed form) moved into `vd-terrain` so the 8 km solve and
   the weather shard read ONE source (no port), at the world move. **Recommended.** Price: ~1–2 days, a coverage pass.
   Total, bench: ~3–4 days of code, then two home solves (~2.2 h each, one at a time).

## 9. Sources

**[S] read this session.** Hayes, A.G. et al. (2013), *Icarus* 225, 403–412, doi:10.1016/j.icarus.2013.04.004 (abstract,
eqs. 2.2–2.6). O'Gorman, P.A. & Schneider, T. (2008), *J. Climate* 21, 5797–5806, doi:10.1175/2008JCLI2099.1. Monahan, A.H.
(2005), "Stochastic dynamics of sea surface winds", ECMWF workshop (§2–§5). Loss, D.P. & Peters, S.E. (2010), GSA Abstr.
42(5), 649. Coastal Wiki, "Closure depth" (Hallermeier 1981, 1983; Birkemeier 1985; Houston 1995 as quoted). The repository:
`solve.rs` (`coast_band`), `seasons/chain.rs`, `sea_wind.rs`, `solve_copy.rs` (`Shelf`, `CopyClimate`,
`CLOSURE_DEPTH_EARTH_M`), `weather-shard/src/{laws,list}.rs`; the weather design §3, §17; the sea wind, lake shore, shelf
and carbonate studies; the status file; rulings B105–B148, B224, B232–B236.

**[2] abstract or secondary.** USACE (2002) *Coastal Engineering Manual* EM 1110-2-1100, Part II-2 (eqs. II-2-36/37 via the
lake design and a page snippet). Lorenz, R.D. & Hayes, A.G. (2012), *Icarus* 219, 468–475 (abstract via search). Peters,
S.E. & Loss, D.P. (2012), *Geology* 40, 511–514 (press). Friedrichs & Wright (2003) GSA abstract; (2004) *Coastal Eng.* 51,
795–811 (through Friedrichs & Scully 2007). James, N.P. et al. (1994), West Eucla "shaved shelf"; Boreen, T. & James, N.P.,
Otway margin; James, N.P. et al. (1992), Lacepede shelf (search snippets). Monahan (2006) Parts I–II (catalogue
abstracts). Resio et al. (2002) via a University of Washington thesis.

**[M] to verify.** Pierson & Moskowitz 1964; Hasselmann et al. 1973 (JONSWAP); the CEM's duration law (77.23) and `C_D`;
Young & Verhagen 1996; Soulsby 1997's wave friction factor; Miles 1957; Plant 1982; tropical cyclone genesis by SST;
trapped fetch (Bowyer & MacAfee 2005); Weibull shapes ~2 in storm tracks and higher in the trades.
