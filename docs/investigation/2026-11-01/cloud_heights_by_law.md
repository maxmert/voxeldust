# The clouds' heights by law — research (2026-11-01)

The owner: *"Investigate cloud height please — they all should not start from exactly same height by law."*

Today every boundary-layer cloud stands on ONE base per half-degree climate cell (the lifting condensation level of the cell's
mean surface air, Romps 2017; ruling B161) and has ONE thickness (takram's layers: 650 m low, 1.2 km middle). Both are wrong by
law. A research agent read the literature; the findings below are its report checked against what the climate holds.

## 1. Where a cloud's base comes from

- **Not from the surface air.** Thermals carry the surface layer's excess (Wyngaard, Coté & Izumi 1971), but with the climate's
  seasonal fluxes that spreads their condensation levels by only 10–30 m. The surface air's LCL is also biased LOW against the
  observed bases: 270 m mean absolute error over ~400 ceilometer cases; the LCL of the lowest 100 hPa's mean air is within 46 m
  (Craven, Jewell & Brooks 2002, Wea. Forecasting 17, 885).
- **From the top of the mixed layer.** The humidity variance rises sharply into the entrainment zone, where the dry air above
  mixes down: σ_q from 0.26 to 1.9 g/kg (Wulfmeyer et al. 2010, BLM 136, 253); convective rolls carry 1.5–2.5 g/kg across the
  layer and the observed bases match the moistest updrafts (Weckwerth et al. 1996, MWR 124, 769); the variance at z_i follows
  the humidity gradient across the interfacial layer, barely the surface flux (Turner et al. 2014, JGR 119, 11151). The
  surface air's LCL itself varies 15–30 % of its mean over 25 km (Wilde, Stull & Eloranta 1985, JCAM 24, 640) — readings only.
- **The law of the spread.** A parcel condenses where its deficit `q_s − q_t` reaches nought; along a dry adiabat
  `−d ln q_s/dz = (g/T)·(L/(c_p R_v T) − 1/R_d)`, so `σ_zb = σ_q / [q_s (g/T)(L/(c_p R_v T) − 1/R_d)]` — about 190 m per g/kg at
  10 g/kg (Earth's air; the body's own constants in the formula). With the measured σ_q, BASES SPREAD BY ABOUT 50–400 m. The
  statistical cloud schemes say the same thing in another form: cloud fraction rises over the base as
  `C(z) = ½[1 + erf((z − z̄_b)/(√2 σ_zb))]` (Sommeria & Deardorff 1977; Mellor 1977).
- **Which parcels make cloud.** Mixtures along the line between the surface air and the air from the entrainment zone; the
  moist end condenses first. Berg & Stull 2004 (JAS 61, 813) parameterise that joint distribution; their cumulus model (CuP,
  JAS 62, 1976, 2005) gives "a range of cloud-base heights, cloud-top heights, and cloud thicknesses … within any one cloud
  field, as observed". THE SAME MOISTURE THAT PLACES A CLOUD LOWERS ITS BASE: in our field that is the parent field (Wood &
  Field 2011, the air's water column), which already decides where clouds stand.
- **The σ_q law at z_i** (Sorbjan 2005, BLM 116, 467, free convection: `σ_q² = 0.175·(g_i w*/N_i)²`, `g_i` the humidity gradient
  and `N_i` the buoyancy frequency in the interfacial layer; with shear, Sorbjan 2006, BLM 119, 57) needs THE INVERSION: its
  humidity and temperature jumps and its thickness. The thickness's own law is unsettled (δ/z_i ∝ Ri*⁻¹ in Stull, Zeman &
  Tennekes, Mahrt; `3.3 Ri_E^−1/3 + 0.2` in Gryning & Batchvarova; DNS find a two-layer structure that bends the exponent).
- **Terrain.** At fixed humidity the base over the sea's level follows the ground by `1 − (Γ_s − Γ_dew)/(Γ_d − Γ_dew)` (0.41 at a
  6.5 K/km surface lapse); the convective layer's top lies between terrain-following and level (De Wekker & Kossmann 2015).

## 2. Where a cloud's top comes from

- **The layer's top is the inversion**: the mixed layer's mass budget `dz_i/dt = w_e − D·z_i`, steady at `z_i = w_e/D` with the
  subsidence's divergence D (Lilly 1968, QJRMS 94, 292); the entrainment `w_e ≈ 0.2·B₀/Δb`. Trade cumulus deepen with warmer seas
  and stronger wind (Betts & Ridgway 1989); stable layers cap the tops at the trade inversion, the freezing level (congestus) and
  the tropopause (Johnson et al. 1999 — the levels portable, Earth's 2/5/16 km readings only). Stratocumulus fills the top few
  hundred metres of the boundary layer (Wood 2012).
- **Each cloud's own top**: an entraining parcel, `dw/dz = B/w − εw`, `ε = η/(τ_c w)` (Neggers et al. 2002; τ_c ≈ 300 s is an
  Earth LES number); wider clouds grow taller (Dawe & Austin 2012; Griewank et al. 2022); thicknesses roughly lognormal (Lopez
  1977); higher boundary-layer humidity gives both a lower base and a deeper cloud (Zhang & Klein 2013).

## 3. What our climate holds, and what it lacks

HOLDS, per cell and season: the surface temperature, the energy balance's surface humidity, the evaporation, the wind, the rain,
the column's water and its saturation, the ground's height; inside its evaporation law the surface's available energy, so the
sensible heat flux follows (`H = R_n − G − L·E`) and with it the convective velocity `w*`.

LACKS: THE BOUNDARY LAYER'S STRUCTURE — its depth z_i, the inversion's jumps Δθ and Δq, the subsidence. The climate is a column
energy balance with ONE lapse rate for the whole body (6.29 K/km on the home planet); it has no inversion anywhere. Every law of
the base spread and of the layer's top reads the inversion, so NO HONEST NUMBER of the spread can be computed on today's climate.

## 4. The way (owner's word owed)

1. **A bulk mixed-layer model per cell and season** (Lilly 1968; the entrainment ratio; the subsidence from the climate's own
   overturning cells; the free troposphere's temperature from the lapse and its humidity from the column less the mixed
   layer's), computed by the planet's shard from the climate state at load as the base is (B161), no world change. Benched first
   on the home planet, Earth's readings beside (BOMEX, DYCOMS-II, ARM SGP, Craven's 46 m) as readings only.
2. From it, per cell and season: **the bases' spread** σ_zb (Sorbjan's σ_q at z_i; the entrainment zone's thickness by the law
   the bench supports) and **the layer's top** (z_i plus the cumulus layer by the entraining parcel). SL6: the climate record
   carries them (an ask with its size — two words a cell a season, about 1 MB on the home planet).
3. **The client**: each place's parcel anomaly is the parent field's own standardised value ξ — the same moisture that places the
   cloud — so its base `z̄_b − σ_zb·ξ` and its top by the parcel; the far field's tables measured again over the distribution.

## 5. The bench (2026-11-01, the owner: "Go") — `climate_bench chain-bl`, the home planet's 16 seasons

A bulk mixed layer per cell and season on the climate's own state, every term a published law (the bench's doc states them):
the sensible heat `H = R_n − G − L·E` (the surface's available energy, now a bench reading of the chain, `SeasonAir::
available_w_m2`, no world change); WHERE the air sinks by the sign of the climate's surface-wind divergence (converging air rises:
deep convection, no capped layer); HOW FAST by the radiative–subsidence balance (the free troposphere cooled at the rate the
surface's turbulent fluxes heat it on the body's mean — 72.8 W/m², 0.59 K/day, 2.15 mm/s; the climate's own divergence is about
a tenth of Earth's subtropical highs and, MEASURED, Lilly's divergence closure put the tops at 2–9 km); the top by Lilly's steady
budget with the 0.2 entrainment ratio, `z_i = 0.2·F_θv/Q_r`; the humidity jump from the column less the mixed layer; the bases'
spread by Sorbjan 2005 at the entrainment zone's measured 0.2–0.4 of the layer, through the dry adiabat's saturation rate.

| | sea | land |
|---|---|---|
| rising / stable / clear (top under the LCL) / cloud-topped | 42 / 10 / 27 / 21 % | 43 / 14 / 38 / 5 % |
| the capped layer's top z_i, median (5–95 %) | 407 m (92–1 051) | 781 m (110–1 858) |
| the cloud layer's depth z_i − z_LCL where cloud-topped | 214 m (10–758) | 246 m (19–1 136) |
| THE BASES' SPREAD σ where cloud-topped (δ 0.4 … 0.2 z_i) | 41 … 58 m (to 93 … 132) | 92 … 130 m (to 120 … 170) |

READ: where a layer is capped, the law spreads the bases by σ ≈ 40–130 m — neighbouring clouds' bases some 150–500 m apart
(±2σ), visible from the ground (100 m is 2° at 3 km) — and makes the cloud-topped layers THIN (a few hundred metres, the
stratocumulus' and the shallow cumulus' scale), against takram's fixed 650 m and 1.2 km. ABOUT 42 % OF ALL SEASONS' CELLS RISE:
there the clouds are convective and their tops come from an entraining parcel (owed next). FLAGS: the seasonal means carry no
day (a land's afternoon heating is ~π times its day's mean — the fair-weather cumulus' own hour); the sea's surface humidity is
the balance's named 0.8 (every sea cell's LCL ~430 m); where the column holds more water than the mixed layer (the jump
negative) the law reads the jump's size, and a 58 m layer under it gives σ ~600–850 m (one of the owner's view's seasons) — a
regime the bulk model does not describe.

### 5b. The rising air's cloud tops (the same bench, the owner: "Go")

An entraining parcel from the condensation level (Neggers, Siebesma & Jonker 2002: `dw/dz = B/w − εw`, `ε = η/(τ_c·w)`;
τ_c = 300 s an Earth LES number, η 0.9 BOMEX … 1.2 SCMS, both ends), its moist static energy and its water mixed toward the
environment's, saturated over the level, its buoyancy with its vapour and its liquid's weight (no ice's heat yet). The
environment: the mixed layer up to the mean parcel's level (dry adiabatic — a lapse from the ground itself left every parcel
~5 K colder than its air and stopped them all in the first step, MEASURED and cured), the climate's lapse over it with the
column's water less the mixed layer's. The top where the parcel's rise ends; beside it a parcel a gram a kilogram moister.

| the rising air | sea | land |
|---|---|---|
| the cloud's top over the ground, median (η 0.9 / 1.2) | 892 / 751 m | 2 139 / 2 090 m |
| 75 % / 95 % (η 0.9) | 2.9 / 5.9 km | 2.8 / 3.8 km |
| the cloud's depth, median (95 %) | 425 m (5.5 km) | 450 m (900 m) |
| a gram a kilogram moister rises higher, median | 899 m | 98 m |

READ: THE TOPS ARE NOT ONE HEIGHT EITHER — from a few hundred metres to 5–6 km over the sea (shallow cumulus to congestus), and
a moister parcel rises markedly higher, so each cloud's own humidity sets its own top; the owner's view's rising seasons give
clouds 125–500 m deep, a gram a kilogram moister ~100–150 m deeper. No parcel passes 15 km: the climate's environment is dry
over its mixed layer and the ice's heat is not yet counted (the deep convection's tops owed with it).

### 6. What would cross, and what is still owed

To draw each cloud on its own base and top the client needs, per cell and season, three numbers from this law (the planet's
shard computing them at load from the climate state, as it computes the base): THE BASES' SPREAD σ_zb, THE LAYER'S TOP (the
capped layer's z_i; the rising air's parcel top) and THE TOPS' SPREAD (the top's change per the parcels' humidity spread) — about
1.6 MB on the home planet (three words a cell a season), an SL6 ask with the climate record's version 7. The client reads the
place's parcel from the parent field (the same moisture that places a cloud): its base `z̄_b − σ_zb·ξ`, its top by the same ξ.
OWED with it: the rising air's bases' spread (the subcloud layer's transition at the base: Sorbjan's form needs its jump, the
bulk model has none there), the day (the land's afternoon heating ~π times its mean), the ice's heat for the deep tops, the sea's
named surface humidity 0.8, τ_c's own law (it should scale with the layer's turnover).

### 5c. The law in the game, the owner's look, and two inputs added (2026-11-01, evening)

THE LOOK (the window, the law's own depths): **"It's way worse now - clouds became super dark and thin"** — the depths a few
hundred metres (median 467 m), so little water, low optical depth and the powder's dark diffuse light. THE CLIENT'S INTERIM:
takram's 1 450 m column with the law's bases' spread (the record still carries the law's depths). The owner: **"Can we add those
inputs?"** — ADDED to the law (no world change, no new data): (1) THE DAY'S HEIGHT — over land the noon's surplus of sunlight,
the sun's `cos(φ − δ)` over the day's mean of its elevation's sine, shared by the land's daily evaporative fraction (Crago 1996);
the sea's into its store; (2) THE ICE — the condensate freezes between nought and −40 °C, its fusion heat in the liquid–ice
static energy, saturation over the mixed phase (Romps 2017's ice branch). MEASURED (cloudy seasons, the cover over a tenth):

| | sea | land |
|---|---|---|
| the depth, median (25–75 %) | 375 m (175–625) | 625 m (350–1 797) |
| the depth, 95 % | 4.4 km | 4.6 km |
| the bases' spread, median | 74 m | 43 m |

Against Earth's readings (trade cumulus 1–2 km deep, continental 1–3 km): the land's middle half reaches them, the median and the
sea do not. THE OWNER'S VIEW: the capped seasons now 1.2–2.9 km deep, the rising seasons still 250–525 m. WHAT HOLDS THE RISING
PARCELS DOWN: the free troposphere's humidity over the mixed layer — inferred as the column's water less the mixed layer's, and
the climate's two humidities disagree (B135), so the air over the clouds is too dry and the entraining parcel dies within a few
hundred metres; the same dry jump inflates the bases' spread (the owner's deck sagged where it is largest). THE THIRD INPUT IS
THE CLIMATE'S OWN HUMIDITY (B159's "the low sheets and the layer's humidity by the climate solved again"); the client keeps the
interim until the depths stand on it.

### 5d. The humidity split by the layer's budget, MEASURED inside the clouds' law (2026-11-01, the owner: "Yes please, fix it")

THE SEARCH (the owner: "I'd rather use existing crates … whole calculations of the weather"): no Rust crate runs a whole
atmosphere (stubs, a shallow-water core without moisture, energy-balance toys); the planet-generic models (SpeedyWeather.jl EUPL,
ExoPlaSim GPL, Isca GPL) need decades of model years per planet (tens of minutes to hours against the chain's ~3 min), give
different bytes on different machines (B64), and draw their clouds by humidity thresholds; the thermodynamics crates (`metfor`,
`sounding-analysis`) hard-code Earth's air. Nothing to adopt; the published forms are ported with each body's constants.

THE LAW TRIED (Lilly 1968; Betts & Ridgway 1989; Stevens 2006 eqs. 11–13; Romps 2014's uniform free-troposphere humidity; Grant
2001's cumulus mass flux `M_b = 0.03·w*`): the mixed layer's humidity the free troposphere's over it plus the evaporation over the
air entering through its top, the free troposphere at one relative humidity holding the column's own water. MEASURED (the cloudy
seasons): the surface's relative humidity median 0.46 over the sea, 0.38 over land; 31 % of every season's area SATURATED at the
surface; the rest very dry with bases at 3–4 km. REFUTED as a clouds-only cure. THE CAUSE: the climate's evaporation is
Priestley–Taylor's (`α = 1.26`, Earth's), a function of the surface's energy alone — it never reads the wind or the air's dryness,
so where the air sinks slowly no lawful layer can carry it away (saturation), and the column's water the vapour transport gives
does not agree with it (B134/B135's finding from the other side: the bulk law read backward gave the tropical seas no humidity).

THE CURE IS THE CLIMATE'S: the evaporation by the surface layer's bulk law and the boundary layer's budget as two resistances in
series, `E = ρ·(q*_s − q_+)/(1/(C_E·U) + 1/w_e)` (Betts 1976; McNaughton & Spriggs 1986; Betts & Ridgway 1989), the layer's
humidity from the same budget (replacing the named 0.8 in the moist energy), the free troposphere's from the column. A WORLD
CHANGE: the climate's rain feeds the solve's erosion, so the ground moves on the next first solve.

### 5e. The climate's boundary layer on the bench (2026-11-01, B163) — the scope MEASURED larger than one law

BUILT (uncommitted, bench only; nothing deployed): `vd_terrain::seasons::layer` — the sea's evaporation by the bulk law (neutral
log law, Charnock 1955/Smith 1988 roughness with the body's own gravity, Brutsaert 1982's vapour roughness, Beljaars 1995's gusts;
`C_E` 1.1·10⁻³ at 7 m/s against COARE's 1.1–1.3·10⁻³) and the layer's budget in series, as `A − B·W` on the vapour solve's
diagonal (its M-matrix kept); the climate chain reads it and hands the layer's humidity to the energy balance; the clouds' law
reads the same layer at the day's height with the free troposphere held (the free troposphere barely turns with the day).

REFUTED ON THE BENCH, one after another:
1. THE SUBCLOUD LAYER UNDER THE FREE TROPOSPHERE (the air entering at the condensation level at the free troposphere's humidity):
   the condensation level climbs until the saturation there matches the entering air's (`q*(T_lcl)·(1 − RH_free) = E/(ρ·M)`) —
   bases at 3–4 km, the surface air 10–17 % humid over land, 40–60 % over the sea. The air at a cumulus base is nearly saturated
   (the cumulus layer between, Betts 1985's mixing line); the uniform humidity holds only over the inversion.
2. THE TRADE-WIND LAYER (Betts & Ridgway 1989; the cumulus layer on the mixing line, the inversion by the layer's moist static
   energy, `h_T − z_lcl = 2·H/(ρ·c_p·Q_r)`): right for a trade sea (Earth's numbers 1.8 km), but a steady state — over land at
   noon 40 km and not-a-number; over deserts on the day's mean ~9 km.

WHAT A LAWFUL LAYER NEEDS (each its own research and bench): (a) THE RADIATIVE COOLING PER CELL (the climate holds one for the
body, 0.59 K/day from its mean, where clear subtropical air cools ~2 K/day — it sets the sinking that dries the trades); (b) THE
INVERSION BY THE CUMULUS' OWN TOPS (the entraining parcel, as observed) or the land's day-long growth (the encroachment law,
Tennekes 1973) where the layer never reaches a steady state; (c) DEEP CONVECTION's ventilation (downdrafts, boundary-layer
quasi-equilibrium, Raymond 1995) where the air rises; (d) THE SURFACE WIND (registered: B111–B113, the trades too weak). The
paper built for exactly this (Shakespeare & Roderick 2024, the ocean's surface humidity from wind, the air–sea difference, the
wetness and the convergence, RMSE < 3 %) is behind the publisher's wall (403); its equations unread.
