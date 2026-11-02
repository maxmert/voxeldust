# The two-layer climate — design (rulings B164–B166), revision 1

The owner, 2026-11-01: "Energy closure next" → on the review's refutation of the one-unknown closure, "Review the design first".
DOCUMENTS ONLY: no code from this before reviews and the owner's word. It follows `climate_boundary_layer_design.md` (the boundary
layer, its bench rounds §11, the refuted energy closure §12–12.6) and the research notes `bl_research_radiation.md`,
`bl_research_closures.md`, `bl_research_energy.md` (this folder).

## 0. Why

Bench round 1 (B165–B166): the boundary layer coupled into the chain gives an Earth-words aquaplanet Earth-like air (surface RH
0.71, cloud base 692 m, inversion 2.1 km, free troposphere 0.22, air–sea 1.7 K) but 55 % of Earth's evaporation; the home planet
(wind 1.9 m/s) dries to half today's rain; on both the atmosphere's radiative loss is met only half by latent and sensible heat.
The bulk law is a flux law; its size comes from two energy budgets the one-temperature climate lacks — THE SURFACE'S (the slab
pays its latent and sensible heat) and THE AIR'S (its radiative loss against the heat the surface and the rain give it). One
temperature cannot hold both: the latent heat is internal to its one column, so nothing bounds the evaporation (Priestley–Taylor
did, by a coefficient). THE CURE: two temperatures per cell — the slab's and the air's — each by its own budget, the top's
longwave reading the air.

## 1. The ground rules it stands on

- ONE WORLD, GENERIC (SL5, B23, B38): every term a published law on the body's own facts; constants physics or named
  calibrations (§9); no cap, no knob, no Earth target. A body without air has one layer (the slab: no air to warm); a body without
  water has no evaporation and no latent heat — the same equations with those terms nought.
- THE SAME BYTES (B64): the year's implicit steps keep today's form — a symmetric positive operator solved by the Jacobi-
  preconditioned conjugate gradient in a fixed order — now on two coupled fields (§4); every per-cell root bracketed with a fixed
  step count.
- ONE CLIMATE (B101): no lagged heating where it can be solved in the step (§5); THE SETTLE GATE (a cold and a warm start on one
  ground reach one state within the noise rule) binding before the world moves.
- ONE TRANSPORT PER QUANTITY: the air's dry static energy by its diffusion and the cells' circulation, the water by the vapour
  solve — never the moist energy's diffusion beside the vapour's own transport for the same water (§4).
- THE WORLD MOVES ONCE (B165/B166), with the wind's cure; every first solve again; the frozen pictures re-judged (B71).
- NO NEW DATA CROSSES (SL6) in this step: the climate record's fields stay; values change.

## 2. The state

Per climate cell: THE SLAB `T_s` (today's temperature: the sea's 50 m mixed layer, the land's thin skin — today's capacities) and
THE AIR `T_a` — the troposphere's temperature at a reference pressure `p_ref` (a fixed share of the body's surface pressure, the
middle troposphere where the outgoing longwave is emitted; §10 Q1), its profile a MOIST ADIABAT through it by the body's own
thermodynamics (`Γ_m = g(1 + L·r_s/(R_d·T))/(c_p + L²·r_s/(R_v·T²))`, ε = R_d/R_v; the 0.666 lapse share retires). The air's heat
capacity `C_a = c_p·(p_s − p_trop)/g` (the troposphere's mass; the tropopause by B113's law). The surface air (the boundary
layer's) between them by the layer's laws (§3).

## 3. The fluxes between them

- THE SUNLIGHT, ONE PARTITION PER CELL: the cell keeps `K = Q·(1 − α)` (today's albedo law, the ice and the Bond closure);
  the air absorbs `S_a` (the water's by Lacis & Hansen 1974 on the column's water — the clouds' absorption §10 Q2), the surface
  `S_s = K − S_a` (Earth's 161/240 share retires).
- THE LONGWAVE: the surface emits `σT_s⁴` and receives `F↓ = ε(W, cover)·σT_low⁴` (Prata 1996 on the column's own water; the
  clouds' by Crawford & Duchon 1999; `T_low` the air's profile at its lowest level) — the surface's net `LW_net,s`; THE TOP'S
  LONGWAVE `OLR = A + B·T_e`, `T_e` the surface temperature of the moist adiabat through `T_a` at `p_ref` (Koll & Cronin 2018: the
  top's longwave linear in the surface temperature along a fixed-humidity moist adiabat — so where the air stands on its surface's
  moist adiabat, `T_e = T_s` and today's law returns exactly; an inversion's warm air emits more). `A` solved as today (the
  charter's mean temperature), `B` today's.
- THE TURBULENT HEAT: the sea's latent and sensible heat by the boundary layer (§11's variant B: the bulk law, the whole layer's
  moisture closed at the inversion, the air over the sea by the subcloud layer's heat budget) — its free troposphere now the air's
  own profile (`q*_+`, the subsidence `Q_r/(Γ_d − Γ_+)` from the air's lapse at the inversion), no longer the 0.666 line from the
  ground; the land's latent heat by its water's law (Turc–Pike on its rain; the land's layer B165 Q5), its sensible heat by its
  surface energy (the land's skin pays).
- THE RAIN'S HEAT `L·P` into the air where it rains.

## 4. The two budgets and the year's step

    C_s·dT_s/dt = S_s − LW_net,s − L·E − H                                           (the slab pays)
    C_a·dT_a/dt = S_a + LW_net,s + L·P + H − OLR(T_a) + ∇·(C_a·D·∇T_a) + the cells' circulation's export   (the air)

Summed they are the column's: `C_s·dT_s/dt + C_a·dT_a/dt = K − OLR + transport` (today's, with the air's storage beside the slab's
and the transport moved into the air, where it is). THE STEP: implicit in both fields — the fluxes linearised at the step's start
(`∂E/∂T_s = ρ·C_E·U·q*'(T_s)`, `∂H/∂T_s`, `∂LW/∂T`, `∂OLR/∂T_a = B·∂T_e/∂T_a`), a 2×2 block per cell coupled by the air's diffusion:
one symmetric positive operator (the blocks' off-diagonals equal by the linearisation's symmetry where the exchange is one
conductance; §10 Q3 if not) solved by the conjugate gradient in a fixed order. The air's transport: THE DRY STATIC ENERGY's
diffusion with today's diffusivity `D` (Siler et al. 2018's, fitted on the moist energy — registered: §10 Q4) and the cells'
circulation (wind.rs's partition); THE WATER by the vapour solve alone.

## 5. The rain and its heat (two stages)

- STAGE A — the rain stays `W/τ` (the vapour solve's, per season) and its heat enters the air's budget the call after (lagged) —
  the B101 risk MEASURED by the settle gate on the bench before anything else.
- STAGE B — CONVECTIVE QUASI-EQUILIBRIUM: where the boundary layer's moist static energy `h_b` reaches the air's saturated moist
  static energy over it (`h_b ≥ h*_+`, the column unstable), the air stands on the layer's moist adiabat (`T_a` by `h*_+ = h_b`,
  not by its budget) and the air's budget's residual IS the convective heating `L·P_c` — the rain by energy (O'Gorman et al. 2012
  eq. 1); the vapour solve takes `P_c` as its sink there (one rain), the residence time an output where the air does not convect.
  The column's water budget's solvability (`ΣE = ΣP`) holds by the energy's own closure (the research's step 3; its proof owed on
  the bench). Stage B retires the residence time where it rains convectively.

## 6. What reads it

- THE WINDS: the cells' law (wind.rs) reads the AIR's temperature gradient (the Hadley cell's thermal wind is the troposphere's);
  Gill's heated winds read the AIR's diabatic heating (`S_a + LW_net,s + L·P + H − OLR`), today the column's net — the same
  quantity, now its own field.
- THE VAPOUR: `W_sat` on the air's profile (no longer the 0.666 line from the slab); the evaporation `A − B·W` from the layer.
- THE CLOUDS (the record): the bases, depths and humidities from the same layer and profile; their cover's radiation in §3.
- THE SURFACE HUMIDITY: the layer's (one humidity; the named 0.8 retires; B135's two humidities and B163's thin clouds cured at
  the root).
- THE GROUND'S CLIMATE (the solve's erosion, the frost line, the aridity): the slab's temperature and the rain, as today.

## 7. Readings and gates (the bench, behind the chain's switch)

ON THE EARTH-WORDS AQUAPLANET AND THE HOME PLANET (and the desert world once exported): the atmosphere's energy per cell
(`S_a + LW_net,s + L·P + H − OLR − transport = C_a·dT_a/dt`, its year's mean nought within a W/m²); the sea's latent heat 94–104
W/m², sensible 11–15 (OAFlux, HOAPS); the global latent 80–88, sensible 17–24, the air's radiative loss 98–112 (Trenberth 2009,
Stephens 2012); the surface RH ~0.8, the cloud base 500–700 m, the inversion 0.5–2 km, the air–sea difference 1–2 K; the free
troposphere's lapse by latitude against the moist adiabat; a +4 K body's rain 2–3 %/K (Held & Soden 2006) in stage B; THE SETTLE
GATE; B39's convergence gate; the same bytes on 1, 5 and 16 cores. Readings never set a constant.

## 8. Prices

- CODE: `seasons::balance` from one field to two (the step, the conjugate gradient's operator, the periodic year's closure of the
  ice-free albedo), the winds' inputs, the vapour's saturated column, the layer's profile; ~1 500–2 500 lines with tests (HR5).
- TIME: the year's step's operator doubles (two fields; the CG's iterations measured); the layer per cell per call (under a
  second); the chain's spin-up calls measured.
- THE WORLD: everything the climate feeds moves (the temperatures, the rain, the winds, the clouds, the erosion's rain → the
  ground); every first solve again; the pins; the frozen pictures (B71).
- THE BENCH: stage A (the partition, the slab paying, the air's temperature, the lagged rain) → its gates → stage B (convective
  quasi-equilibrium, the rain by energy) → its gates → the land's layer, deep convection's downdraughts (B165) → the world's move
  with the wind's cure.

## 9. The constants

As `climate_boundary_layer_design.md` §7, plus: `B` and the Bond albedo (today's, Earth's); the reference pressure's share (§10
Q1); the moist adiabat's (water's own); `D` (Siler et al. 2018, on the moist energy — registered for the dry part).

## 10. Questions for the owner (each with a recommendation)

- Q1 THE AIR'S REFERENCE PRESSURE — the middle troposphere (half the surface pressure) where the outgoing longwave's emission
  sits? RECOMMEND: yes (a share of the body's own pressure, named; its sensitivity read).
- Q2 THE CLOUDS' SUNLIGHT per cell (their reflection and absorption by their cover, the clear sky's albedo re-solved so the Bond
  albedo holds) in this step, or the global albedo kept and the clouds' sunlight registered? RECOMMEND: in this step — the review
  showed the clouds' longwave alone has the wrong sign over the sea.
- Q3 THE STEP'S COUPLING — one implicit 2×2 block per cell in the conjugate gradient (symmetric where the exchange is one
  conductance), or the two fields stepped in turn within the step (simpler, a stability measured)? RECOMMEND: the implicit block.
- Q4 THE DRY STATIC ENERGY'S DIFFUSIVITY — today's `D` (fitted on the moist energy) for the dry part now, its own law registered?
  RECOMMEND: yes, its effect on the poles' temperature read.
- Q5 STAGE A's lagged rain heat — accepted on the bench only to be measured by the settle gate, stage B before the world moves?
  RECOMMEND: yes.

## 11. Revision 2 — the reviews of revision 1 and the staging they call for

Two adversarial reviews (physics; ground rules and engineering) of §0–10 (2026-11-01). THE DEFECTS, joined: (1) GILL ON THE AIR'S
HEATING brings back B101's lagged latent heating — the air's heating is the column's net plus `L·(P − E)`, the very term
`gill.rs:5–12` records as never settling; the winds keep the column's same-step net; (2) THE RADIATION PARTITION SETS THE WATER
CYCLE'S SIZE and was incomplete — Lacis & Hansen on water alone (~52 of Earth's 78 W/m²), Prata's dry limit (Earth's CO₂ and
continuum on every body; a dry dense body loses kilowatts, a dry thin air gets Earth's greenhouse), `S_s = K − S_a` negative on
bright cells, the air absorbing all of `σT_s⁴` (Kirchhoff broken on a dry body); (3) THE MAPPING `T_e` AT HALF THE PRESSURE —
the charter's mean drifts several kelvin, the extratropics' air ~30 K too cold aloft (the cells' law fed a doubled contrast);
(4) THE 2×2 BLOCK NOT SYMMETRIC (the longwave asymmetric, the latent heat one-way, H no conductance; and today's solver is the
rows' exact three-band solve, not Jacobi) — the conjugate gradient invalid; (5) THE TRANSPORT SPLIT at today's D loses ~35–40 %
of the poleward energy at 40° (Siler's D fits the moist energy over the column's mass); "the cells' export" undefined; (6) THE
LAND: its capacity already holds the air column (counted twice), its skin has no equation (a desert's skin ~50 K over its air),
its potential evaporation reads the retired share; (7) THE CLOUDS on the surface's longwave only (the deep cloud's heating of the
air missing; their sunlight alone cools the ITCZ's top 50–100 W/m²) — both or neither; (8) STAGE B unsolvable as written (a rain
sink independent of the column breaks the vapour solve's positivity; the local energy residual circular with the circulation; an
obstacle problem inside the diffusion; convection spreading through the tropics); (9) TWO EVAPORATIONS leak energy (the slab's
per step against the vapour's season source); (10) MANY READERS FORGOTTEN — the lapse share's (the node temperature, the frost
line and the glaciers' mass balance, the mountains' rain scale height, the tropics' band and the synoptic radius, the clouds'
bases and columns, the storms' rows), the shares' (the potential evaporation, Turc–Pike, the aridity, the clouds' energy), the
named 0.8's (the winds' moist energy and gross moist stability); (11) B113's wind gate missing; (12) the thin air (`C_a ≤ 0` past
the tropopause) and the star-locked bodies' old law; (13) the cost (a moist-adiabat inversion per cell per step) and the shard's
cold spin-up at every load unpriced; (14) the world change's reach (GENERATOR 28 → 29, ARTIFACT_KEY_GENERATION 29 → 30 by hand —
B141's digest folds the solve words only; every fine tile; the lakes' list; the shores; the storms' rows' meaning; the built-ground
check; B114's basin cure). REVISION 1 SUPERSEDED.

### 11.1 Stage A′ — one step, no lag, no refit (the reviews' minimal staging)

- THE AIR'S TEMPERATURE IS THE SURFACE AIR'S `T_a` — the variable the outgoing longwave's law (`A + B·T_a`, Budyko), Siler's
  moist diffusion (D at RH 0.8, 2 m) and Koll & Cronin were fitted on; `A` closes the charter on its mean as today; a surface
  inversion is simply `T_s < T_a`. The air's heat capacity its whole column's, `c_p·p_s/g` (no tropopause in it: thin air holds).
- THE AIR'S BUDGET: `C_a·dT_a/dt = S_a + LW_net,s + L·E + H − (A + B·T_a) + ∇·((p_s/g)·D·∇h(T_a))` — today's moist transport,
  D unchanged (Siler's form, its RH 0.8 a named calibration OF THE TRANSPORT); the rain's heat NEVER enters an energy budget (the
  column's moist energy holds `L·E + H` only, Neelin & Held 1987) — B101's loop cannot form.
- THE SLAB PAYS: `C_s·dT_s/dt = S_s − LW_net,s − L·E − H`; the land's slab is its ROCK SKIN alone (the air column moved to `C_a`);
  `T_s` ELIMINATED EXACTLY PER CELL (it has no lateral coupling — the Schur complement), leaving the air's symmetric diffusion plus
  a diagonal: TODAY'S SOLVER UNCHANGED (its rows' exact three-band solve, its order — the same bytes); the cells where the diagonal
  would lose positivity COUNTED (a reading).
- ONE RADIATION PARTITION PER CELL: the air's sunlight by Lacis & Hansen 1974's own two passes (the beam down, the surface's
  reflected beam up — `S_s ≥ 0` by construction), the missing absorbers (ozone, CO₂/O₂, aerosol, the clouds') registered; the
  air's longwave absorptivity from THE CHARTER'S OWN infrared optical depth (the greenhouse that sets its temperature) with water's
  increment by Prata — the window `(1 − ε)·σT_s⁴` to space (Kirchhoff kept on every body). Earth's 161/240 and 63/240 retire;
  the potential evaporation reads the cell's own `S_s − LW_net,s`.
- THE TURBULENT HEAT: the sea's by the boundary layer (§11 variant B of the boundary layer's design); the land's sensible heat by
  the bulk law with free convection's velocity (B165 round 1c's calm-sea law), its latent by Turc–Pike on the cell's own demand.
- ONE EVAPORATION PER STEP: the slab pays it and the vapour solve takes its season's mean as its source (the lag in the column's
  water, never in a heating; the gate reads the leak `L·Σ(E_slab − E_vap)` before the closure).
- THE WINDS READ THE COLUMN'S SAME-STEP NET (`K − OLR − C_s·dT_s/dt − C_a·dT_a/dt`), as today with the air's storage added.
- ONE LAPSE THIS STEP: the 0.666 share stays named for every reader (the frost line, the glaciers, the mountains' rain, the band,
  the clouds) — the moist adiabat its own step (B165 Q9), so no second lapse appears; Ohmura's glacier law now reads the AIR's
  summer temperature (as calibrated).
- THE STAR-LOCKED BODIES under the same law (the old law's branch retires there).
GATES: `Σ(L·E + H)` equals the air's radiative loss exactly (the year's mean); the readings of `S_a`, `F↓`, the sea's and the
global latent and sensible heat against Trenberth 2009 / Stephens 2012 / OAFlux; the surface RH, the cloud base, the inversion, the
air–sea difference; THE SETTLE GATE; B39's gate; the same bytes on 1, 5 and 16 cores; B113's three wind references (the home
planet against ExoPlaSim, Earth against NCEP, the aquaplanet against GFDL) before the world moves.

### 11.2 The stages after

- B′ THE RAIN BY THE COLUMN'S SATURATION on the air's own saturated column (`RainLaw::Saturation`, Bretherton, Peters & Back 2004 —
  positive and convex, the vapour solve's positivity kept; the residence time an output); the energy bound on rain emerges (ΣP =
  ΣE, E bounded by the surface's energy); the +4 K response against 2–3 %/K a reading.
- C′ THE CLOUDS' SUNLIGHT AND LONGWAVE TOGETHER (both or neither): their reflection and absorption per cell with the clear sky's
  albedo re-solved for the Bond albedo, and `ΔOLR = −c·(OLR_clear − σT_top⁴)` from the record's tops (B162), `A` re-closed.
- D′ THE DRY AND LATENT TRANSPORTS SPLIT under a weak temperature gradient with a split-form diffusivity — only if the readings
  demand it.
- THEN the lapse by the moist adiabat (B165 Q9), the land's layer, deep convection's downdraughts; THE WORLD MOVES ONCE with the
  wind's cure (and B114's basin cure, §11.3 Q5), the built ground checked read-only first (B81 Q8).

### 11.3 Questions for the owner (each with a recommendation)

- Q1 STAGE A′ as written (the surface air's temperature as the air's; the rain's heat outside the energy budgets; the slab
  eliminated per cell; the winds on the column's net)? RECOMMEND: yes.
- Q2 THE TRANSPORT keeps Siler's moist diffusion with its RH 0.8 as a named calibration of the transport (the layer's humidity
  everywhere else), the split form (D′) only if the readings demand? RECOMMEND: yes.
- Q3 ONE LAPSE THIS STEP (the 0.666 share named for every reader), the moist adiabat its own step? RECOMMEND: yes.
- Q4 THE RADIATION PARTITION by Lacis & Hansen's two passes and the charter's own infrared optical depth with water's increment
  (the missing absorbers registered)? RECOMMEND: yes.
- Q5 B114's BASIN CURE joins the one world move? RECOMMEND: yes (one move for every queued generator item).
- THE RUNS the build will ask for (B74, each with its reason): coverage (the new code, B102's and B165's debt); the same bytes on
  1, 5 and 16 cores; the settle gate on three bodies; B39/B47 with twins; B113's three references; the pins; every first solve; the
  fine tiles planet-wide; the frozen pictures (B71). PRICE: ~1 500–2 500 lines; the solver's iterations 2–3× (measured); the
  shard's cold spin-up at every load re-timed.

### 11.4 Stage A′ built on the bench (2026-11-01, B167) — the readings

BUILT behind the chain's switch (`SeasonState::layer_law`; the game's path byte-identical — `climate_bench chain-bl` reproduces
its readings exactly; the seasons' 42 tests pass): `seasons::balance::{TwoLayer, balance_year_two, periodic_year_two}` (the slab
eliminated per cell, today's solver unchanged), `seasons::layer::{air_emissivity, sunlight_share, land_conductance}` (the charter's
greenhouse with water's own, Lacis & Hansen's share, the land's log law), the chain's two-layer inputs from the last call, the
storage of both layers, the vapour reading the slab's own evaporation, the next call's layers with both temperatures given.

THE EARTH-WORDS AQUAPLANET (11 spin-up calls, met):
| | stage A′ | Earth |
|---|---|---|
| the year's latent + sensible against the air's radiative loss | 95.5 = 95.5 W/m² (THE ENERGY GATE: exact) | ~100 W/m² |
| latent / sensible heat (all sea) | 70.0 / 25.5 W/m² | the ocean ~97 / ~12 |
| the slab over the air, the sea's median | 5.6 K (5–95 %: −6.7 to 12.4) | 1–2 K |
| the surface air's RH, the sea's median | 0.99 | ~0.80 |
| the cloud base, median | 18 m | 500–700 m |
| the free troposphere's RH, median | 0 | ~0.25 |
| the air's / the slab's mean | 288.00 / 293.41 K | ~288 / ~289 |

READING: THE ENERGY CLOSES (by construction, and the code holds it), but the layer's ventilation by the inversion's subsidence
alone (~2.6 mm/s) caps the sea's evaporation near 2.4 mm/day even under a bone-dry free troposphere — the slab sheds the rest as
sensible heat, standing 5–6 K over the air, and the air saturates. Earth's oceans evaporate most under convection (deep and
synoptic), whose updraughts and downdraughts ventilate the layer an order faster: THE NEXT PIECE is the convective ventilation
(the boundary layer design §3.4's downdraughts by moist static energy, a named precipitation efficiency, its loop's gain
measured), then the readings again.

### 11.5 The clouds' downdraughts and the carried layers' relaxation (2026-11-01, B167)

THE DOWNDRAUGHTS (the boundary layer design §3.4; `seasons::layer::PRECIPITATION_EFFICIENCY` = 0.35 — Langhans, Yeo & Romps
2015's LES of cumulus congestus measured 0.3–0.4, its middle; cloud-resolving equilibrium 0.2–0.5, Lutsko & Cronin 2018's review,
read in its open copy): wherever it rains, `M_u = P/(ρ·ε_p·q_m)` lifts the layer's air and `(1 − ε_p)·M_u` comes down, its air
arriving saturated at the moist static energy of the free troposphere's least (the inversion to the middle troposphere) — the
storm tracks' rain ventilates the layer by the same law as the tropics'. MEASURED the lagged loop (the rain of one call sets the
next call's ventilation) DID NOT SETTLE: 30 calls, the rain's largest change falling to 3–7× its stop and climbing again to ~10×,
deterministic (two runs identical). THE CARRIED LAYERS' RELAXATION (`chain::LAYER_RELAX` = ½; numerics of B101's class — the fixed
point unchanged): the next call reads half the last layers and half the new — SETTLED in 10 calls.

| the Earth-words aquaplanet | stage A′ + the downdraughts | Earth |
|---|---|---|
| the energy gate (latent + sensible = the air's radiative loss) | 106.4 = 106.4 W/m² | 98–112 |
| latent / sensible heat | 84.2 / 22.2 W/m² | 80–88 / 17–24 (global) |
| the surface air's RH, the sea's median | 0.79 | ~0.80 |
| the cloud base, median | 486 m | 500–700 m |
| the free troposphere's RH, median | 0.13 | ~0.25 |
| the slab over the air, the sea's median | 4.3 K | 1–2 K |
| the inversion, median | 3.7 km | 0.5–2 km |
| the chain | 257 s, 10 calls (today's 17 s, 2 calls) | — |

READING: the air's energy and humidity Earth-like; the surface keeps too much energy (its sensible heat 22 W/m² where an ocean
world carries ~12) — the slab 4 K over the air, the inversion high, the free troposphere dry. The stages that act on it: C′ (the
clouds' sunlight shading the sea), the air's missing absorbers, the wind's cure (the exchange's conductance). PERFORMANCE: the
chain's call 3× today's (the sea layer per cell's passes and bisections, more spin-up calls) — to be cut before the world moves.

### 11.6 THE SETTLE GATE FAILS (2026-11-01, B167) — the coupled layer rings

THE GATE (`climate_bench chain-cool aquaplanet`, `VD_BENCH_COUPLE=1 VD_BENCH_SETTLE=1`: the converged state perturbed — the slab's
start 5 K warmer, the sea layers 30 % drier — and spun again; `chain::seasonal_climate_spun`, the spin-up's stop now reading the
slab's year-start (`SLAB_TOL_K` 0.1 K) and the layers' humidity (1 %) beside the rain — the stop read the rain alone, and a warm
state ran ONE call, never a spin-up): NEITHER START SETTLES in 30 calls; the two climates differ across the tropics and subtropics
(30–78 % of each band's seasons' slab past 0.5 K between 45° S and 45° N; none past 50°: not the ice), the rain by up to 2.5–7.7
mm/day.
- THE RAIN-DRIVEN DOWNDRAUGHTS (gain ~(1 − ε_p)/ε_p ≈ 1.9) suspected and REPLACED by CONVECTIVE QUASI-EQUILIBRIUM (the layer's
  moist static energy held at the free troposphere's saturated one over the inversion where it would pass it): the readings stay
  Earth-like (latent 95.4, sensible 19.0 W/m², the energy gate 114.3 = 114.3; RH 0.69, base 749 m) BUT THE RINGING REMAINS
  (the rain's change 3–4× its stop in thousands of cells after 30 calls) — the loop is not the rain's.
- THE FREEZING SWITCH (a sea under its freezing point exchanged nothing — a hard switch) removed (the ice's surface by the same
  bulk law); the polar bands agree since.
THE CAUSE (reading): THE LAGGED LAYER — the boundary layer is solved once a call from the last call's column and carried into the
next year's slab; that lag does not contract even under the carried layers' relaxation (½). THE CURE IS STRUCTURAL: the layer
solved INSIDE the year's step from the step's own slab and air (only the column's water lagged, as the vapour already is) — the
step rebuilt again (the sea layer's law per cell per step: its cost measured first, the performance gate). OPEN for the owner.

### 11.7 The layer solved in the step (2026-11-01, B167, the owner: "Solve layer in the step") — the loop is the water's

BUILT on the bench: `seasons::layer::sea_pass` (one pass of the sea layer's law; `sea_layer` its repetition), the year's step
running one pass per sea cell from the step before on the step's own slab and air (`crate::par::map` over the cells: the same
bytes on any number of cores), the land's conductance from its own thermals of the step before; only the slow inputs (the
column's water, the wind, the column's cooling) a season's, lagged as the vapour already is; the carried layers' relaxation
retired (nothing lagged to relax). THE GATE: NEITHER START SETTLES — the rain's change 10–15× its stop through all 30 calls, the
perturbed start up to 18 mm/day of rain away; the readings at the 30th call still Earth-like on the mean (latent 95.4, sensible
17.4 W/m², the energy gate exact) but meaningless while the state rings.
THE CAUSE: THE EVAPORATION–WATER LOOP. Under the bulk law and the layer's budget the sea's evaporation reads the column's water
(the free troposphere's humidity over the inversion), and the column's water is the vapour solve's from that evaporation — a loop
today's climate never had (Priestley–Taylor's evaporation ignores the water). The chain solves it call by call, a season's
vapour each call: one enormous time step — it rings whatever the layer's closure (the carried layer with or without relaxation,
the rain's downdraughts, convective quasi-equilibrium, the layer in the step: every variant rang).
WHAT WOULD SETTLE IT: the year, the layer and the water solved JOINTLY inside each call (a fixed point iterated within the call,
damped, its cost measured), or the water stepped through the year beside the temperatures (the vapour solve per step: the
climate's moisture time-stepped). Each is another rebuild of the climate's solve. OPEN for the owner.

### 11.8 The water stepped (2026-11-01/02, B168, the owner: "Step the water") — the loop left is the wind's

BUILT on the bench: the vapour solve inside the year's step (`balance_year_two` → `vapour::season_water` with `step: (dt, w)`:
one implicit step of the column's water from the step before, the sea's evaporation by the layers' column law `A − B·W` solved
with it; the residence rain law linear in the step); the season's water the steps' mean; the column's water carried from year to
year and call to call. THE COST: the vapour solve meets its stop every step in ≤ 53–62 sweeps (~3 100 a year) — not the main
cost; a two-layer call 30–120 s (4–25 years, ~3.7 s a year), against today's whole chain 17 s.
THE GATE, the aquaplanet, one variant at a time (each a bench switch):
- THE WATER STEPPED ALONE: the rain's worst change rings 7–25× its stop through 21 calls — the evaporation–water loop is gone,
  another remains.
- + THE RADIATION IN THE STEP (`VD_BENCH_RAD_STEP=1`: the convective cover, the air's emissivity, its sunlight share and the
  column's cooling read each step from the step's own air, water and rain): still rings (5–14×) — not the radiation's lag.
- + THE WINDS HELD from call 3 (`VD_BENCH_HOLD_WINDS=3`, a diagnostic): SETTLES at call 5; THE SETTLE GATE PASSES — the
  perturbed start back in 2 calls (170 s), the largest change of a cell's season the air 0.020 K, the slab 0.037 K, the rain
  0.001 mm/day; every band 0 %. Its readings: latent 92.7 + sensible 19.1 = the air's radiative loss 111.9 W/m² (exact); the air
  288.00 K, the slab 292.34 K (the slab over the air [−1.7, 2.9, 3.8, 5.9, 11.1] K); the layers' RH [0.55, 0.61, 0.68, 0.91, 1.0],
  base [0, 173, 751, 1 017, 1 230] m, inversion [303, 3 167, 3 663, 4 057, 5 047] m.
- + THE WINDS ACCELERATED across the calls (`VD_BENCH_WIND_ACCEL=1`, Anderson's on the flattened winds): the first start's rain
  inside its stop from call 9 but the winds still moving ~1 m/s, the spin-up at its 30-call bound unsettled; the perturbed start
  never settles (calls of 400 years, the winds swinging 7–10 m/s, the slab 4.2 K and the rain 3.5 mm/day apart after 5.4 hours).
THE CAUSE: THE WIND–EVAPORATION LOOP. The sea's evaporation reads the wind's speed (the bulk law); the evaporation heats the air;
the heating sets the cells' winds — and the winds are solved once a call, after the year, from the year's temperatures: the same
one-call lag the water had. Accelerating that lag across calls does not cure it (the map is not contractive there).
NEXT (bench): THE WINDS STEPPED (`VD_BENCH_WIND_STEP=1`, `TwoLayer::step_winds`): each step reads the cells' winds of the step
before (as it reads its rain), solved by the same law (`wind::winds`, cheap per row) from that step's air, sunlight and storage;
the land–sea departures (Gill's, iterated to their drag) stay each season's of the last call (≈ 0 on the aquaplanet).
A DEFECT REGISTERED: the free troposphere's RH passes saturation in a quarter of the cells (to 2.2× at the 95th percentile) — the
residence rain law lets the column hold more than it can; its law (rain-out at saturation) owed.
THE WINDS STEPPED, MEASURED (2026-11-02): WORSE — no year becomes periodic (every call 400 years, ~24 min; the year's change 1.3–3.5
K), the rain's worst change 4–43× its stop. THE PROBE (`VD_BENCH_STEP_PROBE=1`, the final year's steps by row) shows the mode: an
oscillation of ~4–5 steps (~26 days), the wind 1–8 m/s, the column's air swinging 4–7 K, the evaporation 1–11 mm/day; the calms
overheat their sea (the equator's slab 307–309 K, 31° N 301–306 K, the air 7–13 K under it). THE CAUSE (reading): the air's budget
takes `L·E` as heat THE STEP the water evaporates (stage A′: the rain's heat outside the budgets) — the whole column's capacity
(`c_p·p_s/g`) swings with the evaporation, and the cells' law (a steady closure) answers within a step. The vapour now stepped, the
lawful accounting is open: the air's dry budget takes `L·P` (the step's rain) and the vapour holds `L·E` until it rains (the moist
energy kept; the column water's residence time the loop's own inertia) — stage B′'s ground. The stepped winds switched off.

### 11.9 The heat at the rain (2026-11-02, B169) — and the root found: the double rising branch

BUILT on the bench (`VD_BENCH_RAIN_HEAT=1`, `TwoLayer::heat_at_rain`): the air's budget takes `L·E − L·ΔW/Δt` (the latent heat as
the vapour leaves the column; the moist energy conserved, the moist transport kept). With the season's winds it changes the call
to call ringing not at all (calls 2–5: the rain 24.6 / 8.0 / 16.1 / 17.3× its stop, the winds 7.0 / 8.6 / 11.4 / 11.5 m/s apart)
— as it must: the term vanishes in the season's mean.
THE PROBE (`VD_BENCH_STEP_PROBE=1`: each season's rising branch, the share of its steps with more than one upward crossing of the
transport, where the winds changed most) FOUND THE ROOT. Under today's one-layer law the rising branch marches smoothly with the
sun (−6.4° to +6.5°, never two crossings). Under the two-layer law the transport crosses north TWICE in 75–100 % of most seasons'
steps — A DOUBLE ITCZ (the aquaplanet's known answer once the evaporation reads the wind: Numaguti 1993) — and the cells' law keeps
ONE rising branch, "the upward crossing nearest the moist energy's maximum": a discrete choice that flips season to season and
call to call (the rising branch −7.5° … +14.4° in adjacent seasons; the cells' centre and edges jumping 4–10°, the winds at 9–13°
by ~11 m/s). THE WINDS' LAW IS DISCONTINUOUS IN THE TEMPERATURES there: no iteration (calls, Anderson's, stepping) can settle a map
that jumps — every variant's failure since §11.6 fits it. The crossing interpolated to the transport's zero itself
(`VD_BENCH_EXACT_CROSSING=1`, numerics: it removes the 2° row snap) keeps the one-layer march smooth but cannot stop the flip.
THE CURE NEEDS THE LAW TO HOLD TWO RISING BRANCHES (the owner's word): each upward crossing of the transport a rising branch (the
energy flux equators, Bischoff & Schneider 2016's double-ITCZ regime), the cells' share about each weighted by its own ascent (the
net energy input at it, the gross moist stability's closure, Neelin & Held 1987) — continuous by construction (a new branch is born
at a tangent crossing with no weight).

### 11.10 Both rising branches (2026-11-02, B170) — the map continuous, the air's own swing left

BUILT on the bench (`VD_BENCH_BOTH_BRANCHES=1`, `wind::StepFields::both_branches`): every upward crossing of the transport a
rising branch at its interpolated zero, weighted by the transport's slope there (its ascent), the cells' share and eddies per
branch with their own edges; one crossing takes the old path byte for byte (call 1 identical).
WITH THE SEASON'S WINDS (`two_b`): the march inside a call is smooth (call 2: −3.9° … +4.8°, the double crossing in 75–100 % of the
steps of half the seasons, no jump) — the flip is gone — but the calls still ring and then wander: the rain's worst 24.1 / 6.7 /
12.0 / 17.5 / 7.9 / 5.7 / 19.4× its stop over calls 2–8, the winds' change 6.9–13.4 m/s, the rising branch by call 8 between
−13.5° and +16.1° in adjacent seasons. NOT SETTLED.
WITH THE WINDS STEPPED AND THE HEAT AT THE RAIN (`two_bc`, the calls bounded at 40 years by `VD_BENCH_YEAR_BOUND=40`, a probe;
the unbounded run passed 3 h 55 min in call 2 and was stopped): NO YEAR PERIODIC — the year's change 3–23 K after 40 years in
every call, the rain's worst 10–1 654× its stop, the winds' change 12–70 m/s; the rising branch between −35° and +31° from one
season to the next. THE PROBE (call 11, the final year's 64 steps): at the equator the wind 0.5–28 m/s, THE AIR 293.2–304.0 K
against a slab of 299.4–301.9 K, the evaporation 0.0–22.4 mm/day; the air stands ABOVE its sea in 7 steps of 64 at the equator
and 13 at 11° N (by up to 3.3 K); at 21° N the air 287.0–301.1 K. The cost: 4.1 s a year (the water's sweeps 80–173 a step).
THE CAUSE (reading): with the map now continuous, what is left is the AIR'S OWN FAST SWING. Each cell's air is a free budget fed
by its own latent heat; a local heating makes a local warm air, the cells' winds answer its gradient, the bulk law answers the
wind with evaporation — the wind–evaporation loop closed inside a step with nothing to hold the air. Nature holds it twice: in a
convecting column the troposphere stands on the moist adiabat of the boundary layer below (convective quasi-equilibrium: the
latent heat goes into ascent, not into the air's temperature), and inside the deformation radius of the equator the free
troposphere's temperature is nearly flat (the weak temperature gradient: Sobel & Bretherton 2000; Sobel, Nilsson & Polvani
2001), so a local heating cannot make a local warm air. The surface air over a tropical sea sits ~1 K under the sea and swings
~1 K — the bench's 11 K swings and the air over its sea are the missing constraint, not the forcing.
THE NEXT LAW (the owner's word owed): STAGE B as §5 states it — the air on the layer's moist adiabat where the column convects
(`T_a` by `h*_+ = h_b`), the air's budget's residual the convective rain (O'Gorman et al. 2012 eq. 1), the vapour solve taking it
as its sink there — NOT the layer-side closure tried in §11.6 (the layer held at the air's saturated energy; it rang). It removes
the air's prognostic swing where it convects and makes the latent heat the rain's. It is the same law the one-layer chain
already uses for `h_T` (B101, Neelin & Held 1987) and is generic (a body's own charter: its air, its spin's deformation radius).

### 11.11 Stage B per cell built and MEASURED INFEASIBLE (2026-11-02, B171)

BUILT on the bench (`VD_BENCH_QE_AIR=1`, `TwoLayer::qe_air`, §5 as written): the layer keeps its budget's humidity and states
the air on its moist adiabat (`SeaLayer::t_qe`: `c_p·T + L·q_m = c_p·T_+ + g·h_T + L·q*(T_+, p_+)` on the climate's lapse); a
cell whose air is colder convects — its air held at `T_qe`, the moist energy its free row lacks there taken from its column's
water (`vapour::Forcing::held`, the rain the water budget's residual), a column the energy would empty run dry; a convecting
column whose rain falls under the rain law's free again (locally the join and leave rules are exact complements); the air and
the water solved again in turn until no column changes its state (`QE_TOL` 1e-5, `QE_BOUND` 200 passes).
THE READINGS (aquaplanet, the calls bounded at one year): the adiabat's air on the first step 2.3 K UNDER the slab within 20° (a
believable surface air), BUT every step meets the 200-pass bound, 89 % of the cell-steps run dry (917 254 of 1 036 800), the
adiabat falls to 11 K under the sea one step later (a dried free troposphere dries the layer through its ventilation), the
year's change 50 K, the state not-a-number by the next call. The column's start from the last call's water changed nothing.
THE CAUSE (measured on the step's own matrix): the moist energy's diffusion couples a cell's air to each neighbour at
`k0·c·∂h/∂T / area` ≈ 850 W/m²/K — about 170 times the air column's own capacity over a 5.7-day step (the air diffusively
flat over ~750 km within one step). Holding ONE cell on ITS adiabat against neighbours 0.1 K apart costs ~67 kg/m² of
condensation a step (`4 × 850 W/m²/K × Δt / L`), more than a tropical column holds. A per-cell quasi-equilibrium is
ill-posed under the transport the energy balance already has: the cells' adiabats are bumpy (each its own sea and humidity),
the transport is flat.
WHAT NATURE DOES (the reading for the owner's word): the tropical free troposphere's temperature is FLAT across the equatorial
deformation radius (the weak temperature gradient: Sobel & Bretherton 2000; Sobel, Nilsson & Polvani 2001) and set by the
CONVECTING REGIONS' boundary-layer moist static energy (convective quasi-equilibrium on the region, Emanuel, Neelin &
Bretherton 1994; the warmest convecting columns, Zhang & Fueglistaler 2020); each column's boundary layer then adjusts to
that troposphere (the layer-side closure of §11.6). The cell-by-cell form of §5 is refuted on the bench; the stage-B code stays
bench-only behind its switch.

### 11.12 The flat tropical air (2026-11-02, B172) — the local swing gone, the wind loop left

BUILT on the bench (`VD_BENCH_WTG=1`, `TwoLayer::wtg_omega`): the air of the cells within the equatorial deformation radius (the
winds' band, `wind::tropics_band_sin`, Gill 1980, at the year's start air on the equator: ±13.8° on the aquaplanet) one
temperature a step, by the band's whole energy budget — the band's rows summed into one (the heat its cells exchange carried
whole inside it: Lindzen & Farrell 1977's homogenised tropics, the weak temperature gradient of Sobel & Bretherton 2000), solved
exactly (the rest's solution affine in the band's level: two solves and the root, a third for the field); the sea layers' hold
beneath keeps each convecting layer on the band air's adiabat.
WITH THE SEASON'S WINDS (`wtg_s`): call 2 — THE BAND'S AIR 297.07–297.49 K OVER THE YEAR (0.4 K; the per-cell runs swung 11 K),
the rising branch marching smoothly −11.7° … +11.0°, the year periodic in 25 years. But the calls still ring and then diverge:
the rain's worst 23.4 / 9.6 / 15.3 / 12.0 / 18.3 / 32.2× its stop over calls 2–7, the winds' change 8.9 → 20.6 m/s, the band's
air widening to 294.8–300.5 K by call 7, the rising branch jumping between seasons again. Stopped.
WITH THE WINDS STEPPED (`wtg_5`, five years a call): the band's air 294.0–302.4 K from step to step, the year's change 8–19 K,
then 126 K in call 3; the air's solve 162–170 iterations a step against 18 under the one layer. Stopped.
THE READING: the flat air removes the LOCAL swing (a cell's own heat making its own warm air) — the band moves as one. What is
left is the same loop in every variant since §11.6: THE CELLS' WINDS ARE SOLVED OUTSIDE THE STEP THEY DRIVE (a call behind with
the season's winds, a step behind when stepped: the winds read the step before's storage, `g = C_s·ΔT_s/Δt + C_a·ΔT_a/Δt`, and
the bulk law reads the winds at once) — an explicit coupling of a stiff loop (wind → evaporation → the band's heating and
storage → the winds), which a lag turns into a growing oscillation. The held winds (§11.8) settle because they cut it.

### 11.13 Parked (2026-11-02, B173)

The owner: "Park two-layer climate for now". The game keeps today's chain; every switch above stays on the bench. What a resumption
starts from: the winds solved INSIDE the step with the water and the air (one fixed point a step, accelerated), the flat tropical
air kept (§11.12), the performance gate (a two-layer solve ~1 h against the chain's 17 s) measured first.
