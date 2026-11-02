# The climate's boundary layer — design (ruling B164), revision 2

The owner, 2026-11-01: "It's way worse now - clouds became super dark and thin" → "Can we add those inputs?" → "Yes please, fix
it. Also I'd rather use existing crates … we are building everything generic, not sims, so all laws should be applicable to any
other planets/moons" → "Bench now, move later" → "Design first, then build". DOCUMENTS ONLY: no code is built from this before the
owner's word. Research: `bl_research_radiation.md`, `bl_research_closures.md`; the bench's refuted structures:
`cloud_heights_by_law.md` §5d–5e; the parked bench code: `b163_bench/`, `vd_terrain::seasons::layer` (bench-only).

REVISION 2 answers two adversarial reviews of revision 1 (a physics review, eleven defects; a ground-rules and engineering review,
ten): §10 lists each defect and where it is answered. What changed: the cooling's size by each cell's own column budget (the
water molecule's law only for its shape); the sea's skin temperature by the surface's energy budget; ONE CONTINUOUS FORM for every
regime (no hard switches) with the layer's top by its own entrainment equation; the land's day in two lawful branches by the
body's own solar day; the cumulus layer's top corrected; the stratocumulus on one consistent closure; the free troposphere's
humidity without clamps; every Earth calibration named, the two that dominate (the vapour's residence time and the lapse's share)
flagged; the settle gate; the world change's full list; the runs the build will ask for; THE WORLD MOVES ONLY WITH THE WIND'S CURE.

## 0. Why

The clouds' depths come out a few hundred metres (375 m sea, 625 m land median, against Earth's 1–3 km) because the air over them
is too dry: the climate holds two humidities that disagree (B135) — the energy balance's named 0.8 × the land's wetness and the
column's water from its vapour transport — and its sea's evaporation is Priestley–Taylor's (`α = 1.26`), the surface's energy
alone, never the wind or the air's dryness. No crate runs a whole atmosphere fit for every body (B163 item 3). Two structures were
refuted on the bench (the subcloud layer under the free troposphere: bases 3–4 km; Betts & Ridgway's steady layer everywhere: 40
km over land at noon).

THE CURE: a boundary layer per climate cell and season, one continuous law for every regime, from which the sea's evaporation, its
skin temperature, the surface humidity and the air over the layer follow — the two humidities become one.

## 1. The ground rules it stands on

- ONE WORLD, GENERIC (SL5, B23, B38): every law reads the body's own facts; a constant is physics or a NAMED calibration with its
  body (§7); no cap, no knob, no Earth target. A DOMAIN BOUND of a law stays and is named with its physical reason (a humidity is
  never below nought; a vapour pressure never past the air's — the water boils). A body without water evaporates nothing; a body
  without air has no layer.
- THE SAME BYTES (B64): each cell's layer is its own, solved inside its season's thread by closed forms and BRACKETED roots with a
  FIXED step count; the year's means reduced in the seasons' join loop (`chain.rs`'s ordered join), never inside a parallel
  closure. The fenced float throughout; a new fenced transcendental (the arctangent the cloud core's share reads) with its
  compile-fail control and coverage.
- ONE CLIMATE (B101's lesson: a lagged latent heating gave more than one climate on one ground): NO HARD SWITCH (§3.4: one
  continuous form); the layer's stiff unknowns solved INSIDE the call; the chain's stop extended to the layer's state; THE SETTLE
  GATE — a cold start and a warm start on one ground reach the same state within the noise rule (B54/B56) — binding before the
  world moves. (Between calls the chain is plain repetition; Anderson's acceleration runs only inside Gill's drag and the
  mountains' rain — the stop and the gate carry the settling, not the acceleration.)
- A WORLD CHANGE (§8): the climate's rain feeds the solve's erosion; the world moves ONCE, on the owner's word, WITH THE WIND'S CURE
  (B111/B113: nothing of the wind enters the game until it passes its three references — the evaporation now reads the wind, so the
  base, B99, is not carved with a wind registered as wrong).
- NO NEW DATA CROSSES (SL6, confirmed by the review): the clouds' record keeps its fields; only its version and values change.

## 2. The one law

Emanuel, Neelin & Bretherton 1994 (eqs. 20–21): the subcloud layer settles in about half a day to the weighted mean of what feeds
it. In moisture:

    q_m = (C_E·U·q*(T_s) + V·q_in + M_d·q_d) / (C_E·U + V + M_d),     E = ρ·C_E·U·(q*(T_s) − q_m)

with its heat beside it (§3.1). Every regime chooses only `V`, `q_in`, `M_d`, `q_d` and the layer's top — by ONE continuous form
(§3.4). With `M_d = 0` it is B163's series law (Betts 1976). Priestley–Taylor's `α` and the named 0.8 retire for the sea: the
energy bound they carried comes back by the surface's own energy budget (§3.1), not by a coefficient. The surface's relative
humidity is `q_m/q*(T_a)`.

## 3. The pieces

### 3.1 The sea's surface: its exchange and its skin

THE CONDUCTANCES: `C_E`, `C_H` by the neutral log law at the wind's 10 m, `κ²/(ln(z/z_0m)·ln(z/z_0q|h))`, the sea's roughness by
Charnock's law with the BODY'S OWN GRAVITY `z_0m = α_ch·u*²/g + 0.11·ν/u*` (Smith 1988), the scalars' roughness by Brutsaert
1982 `z_0q = z_0m·exp(2 − 2.46·Re*^¼)` where its rough flow holds and by the smooth flow's law under it (Re* < 2: the viscous
sublayer's `z_0q ≈ 0.62·ν/u*`, Brutsaert 1982 — the review: Brutsaert's rough form was applied at Re* ≈ 0.1), the wind with the
thermals' gusts `U = √(u² + (1.2·w*)²)` (Beljaars 1995). The air's viscosity by Sutherland's law with ITS GAS's constants (N₂–O₂
air's named, a body with other air registered). Benched: `C_E` 1.1·10⁻³ at 7 m/s (COARE 1.1–1.3·10⁻³). Neutral stability stated.

THE SKIN (Penman's elimination, the review's fix): the sea's skin temperature `T_s` solved from its own energy budget,
`A = L·E(T_s) + H(T_s)`, `E = ρ·C_E·U·(q*(T_s) − q_m)`, `H = ρ·c_p·C_H·U·(T_s − T_a)` (A the climate's available energy: the net
radiation less the sea's store) — monotone in `T_s`, one bracketed root per cell. This bounds the evaporation by the energy (the
role Priestley–Taylor's 1.26 played), makes the sensible heat a FLUX (not a residual of two large numbers), and answers revision
1's Q8 by law. A frozen sea (its skin under its freezing point) evaporates by the same law over ice (Romps 2017's ice branch).

### 3.2 The radiative cooling per cell

THE SIZE by the cell's own column budget (Stephens et al. 1994 eqs. 9–10): `ΔF = OLR − (σT_s⁴ − F↓) − S_a`, the cooling
`ΔF·g/(c_p·(p_s − p_trop))` over the troposphere's mass (the tropopause by B113's law), each term per cell:
- OLR — the climate's own `A + B·T` (its all-sky law; registered: humidity-blind);
- F↓ — the downward longwave by Prata 1996 with the climate's OWN vapour column in place of Earth's fixed scale height,
  `ε = 1 − (1+w)·exp(−√(1.2 + 3w))`, `w` the column's water in g/cm² — the 1.2 and 3 named (Earth's radiative transfer); the
  clouds by Crawford & Duchon 1999 `ε = c + (1−c)·ε_clear` (the climate's cover);
- S_a — the air's absorbed sunlight by the water path, Lacis & Hansen 1974's absorption law (named), the clouds' by their cover.
THE SHAPE with height by the water molecule's cooling-to-space law (Jeevanjee & Fueglistaler 2020; Fildier et al. 2023 eq. 12;
its constants the molecule's, CKDMIP): the free troposphere nearly uniform over the inversion — the column's rate stands for the
rate over the layer's top. Its domain stated: optically thin water (`κ_b·W_i < 1`) cools as `κ_b·W_i` (no τ = 1 wavenumber); the
bands' emitting wavenumbers meet past ~4.8 t/m² (one band then); `W_i` from the free troposphere's own humidity (§3.3), not the
column's whole water; pressure broadening and the continuum registered (the shape only).
A CELL WHOSE COLUMN WARMS (`ΔF ≤ 0`): no clear-air subsidence by law (the air does not sink) — the layer is ventilated by its
clouds alone (§3.4), never a cliff to saturation.
READINGS: Earth's column 0.9 K/day over the oceans, 0.65 over land (Trenberth 2009); clear moist air ~2 K/day, convection halving
it (Stephens 1994). Never a target.

### 3.3 The free troposphere's humidity

One relative humidity over the layer's top (Romps 2014's solution under one lapse), holding the column's own water: the column =
the subcloud layer's water + the cloud layer's (its mixing line) + the free troposphere's. THE COLUMN SETS THE CLOUD LAYER WHEN IT
CANNOT HOLD IT (the review's fix): where the column's water is less than the layer and a mixing-line cloud layer hold at `RH_free =
0`, the cloud layer is shallower — its top lowered until the column holds it; `RH_free` stays in its domain by the column, never by
a clamp (the linear `A − B·W` form kept). Past one (converging air) the excess is condensate — the rain law's.

### 3.4 One continuous form for every regime

The review's fix (Emanuel, Neelin & Bretherton's own finding: the clear air's subsidence is set by the radiation everywhere; the
ascent appears as the clouds' mass flux): EVERY CELL, EVERY SEASON —

    V = w(h) + M_cu,     q_in = q_m − α·(q_m − q_FT),     M_d = (1 − ε_p)·M_u,     M_u = P/(ρ·ε_p·q_m)

- `w(h)` the clear air's subsidence AT THE SUBCLOUD LAYER'S TOP (Q_r/γ at the inversion, linear in height under constant
  divergence — the review: at the inversion it over-ventilated 3×);
- `M_cu = a_c·w*` the cumulus' mass flux, `a_c = 0.5 + 0.36·arctan(1.55·(q_m − q_sat(h))/σ_q)` (Cuijpers & Bechtold 1995;
  Neggers, Stevens & Neelin 2006), its domain [0, 1] stated;
- THE LAYER'S TOP BY ITS OWN ENTRAINMENT (the review: with `h = z_lcl(q_m)` the share is identically ½ — degenerate):
  `V·Δθ_v = 0.2·(w'θ_v')_s` (Bretherton's lecture 12 eq. 12.6), the jump `Δθ_v` the free troposphere's lapse line against the layer's
  adiabat at `h` (the air above on the climate's lapse from the ground); `(h, q_m)` solved together by bracketing, a fixed step
  count, INSIDE the call (never carried from the last call — it flips);
- `α` the cumulus layer's stand-in: one where the layer is capped by its own cloud (a stratocumulus: the air over it truly the free
  troposphere's), less than one under cumulus — by its law `α = δ/(h_T − h)` (δ the transition layer's depth) or Neggers' constant
  (§9 Q3), continuous through the transition: the deck's decoupling (Bretherton & Wyant 1997 eq. 22) sets how much of a cumulus
  layer lies between;
- THE STRATOCUMULUS on one closure (the review: revision 1's Q1 and Q2 contradicted each other): the energy-balance entrainment
  `w_e = ΔF_R/(ρ·Δs_vl)` (Bretherton & Wyant 1997 eqs. 17, 21), `ΔF_R ≈ σT_top⁴ − F↓_FT` (the cloud top's opaque emission against
  the free troposphere's downwelling, 40–70 W/m² on Earth — not the clear sky's cooling peak), the same ΔF_R in eq. 22;
- THE DOWNDRAUGHTS' AIR by moist static energy, not by humidity (the review: sinking air takes up the evaporating rain):
  `q_d` from the lower–middle troposphere's least moist static energy at the arrival temperature; `ε_p` named (§7) and its loop's
  gain (E → P → M_d → E, ≈ 0.25 at 0.5, ≈ 1 at 0.2) measured on the bench before it is trusted;
- THE CUMULUS LAYER'S TOP: the corrected steady budget (the review: with uniform subsidence H ≡ 0; with subsidence linear in height
  `H/(ρ·c_p·Q_r) = (h_T − z_lcl)²/(2·h_T)` — about 2.3 km for a trade sea at Earth's numbers), H now the skin's flux (§3.1); Stevens
  2007's growth equal to the subsidence its check; the column may lower it (§3.3).
- A cell part sea: ONE layer, the surface's fluxes by area (the sea's by §3.1, the land's by §3.5).

### 3.5 The land and its day

THE BODY'S OWN SOLAR DAY τ (told by its parent, B139; the home planet's ~3 Earth days). TWO LAWFUL BRANCHES (the review: revision
1's fixed point counted the residual layer's cooling twice and grew with the day's length): while the subsidence over a day leaves
the residual layer standing (`|w|·τ < h`), the residual layer's energy closure `h ≈ H̄/(ρ·c_p·Q_r) + |w|·τ/2`; otherwise a FRESH START
each day `h² = 2(1+2β)·∫_day H dt/(ρ·c_p·γ_θ)` (Tennekes 1973; Carson 1973), the morning's layer reset by its own night; a
star-locked body (no day) has the steady branch. The tropopause bounds every layer BY LAW (B113's 0.1 bar). The land's humidity by
its own branch: the residual layer `q_m = q_FT + Ē/(ρ·|w|)`, the fresh start by the column's conservation; the DAY'S MEAN for the
energy balance, the AFTERNOON for the clouds (§3.6). The land's evaporation keeps its water's law (Turc–Pike on the rain and the
demand) — §9 Q5.

### 3.6 The day and its mean

The climate reads the day's mean; the clouds the afternoon (the land's day by §3.5; B163's noon surplus). The sea's layer barely
turns with the day.

## 4. What the climate does with it

- THE VAPOUR SOLVE: the sea's evaporation linear in the column's water given the cell's layer (`A − B·W` on the diagonal, its
  M-matrix kept — built on the bench, B163). The layer's unknowns solved inside the call from the call's own season fields; only
  the column's water and the cloud layer's top come from the last call (and the stop and the gate see them).
- THE ENERGY BALANCE: its moist energy reads the layer's day-mean surface humidity per cell — §9 Q7 (the review: Siler's
  diffusivity was fitted with 0.8 everywhere; a per-cell humidity puts moist-energy steps of ~15 K at coasts — measured before
  adopted).
- THE COOLING per cell (§3.2) for the subsidence; the body's mean stays the energy balance's.

## 5. What the clouds read

The bases at the condensation level of the layer's air (the afternoon's over land); the stratocumulus' depth to its top; the
cumulus' tops by the entraining parcel through the subcloud layer, the cloud layer on its mixing line, the free troposphere at
`RH_free` (the B163 bench's environment); the bases' spread by σ_q at the subcloud layer's top. The record's version moves, its
shape stays. The client's interim (takram's 1 450 m depth) retires only on the owner's look.

## 6. Readings — the bench

`climate_bench`: the chain with the layer on THE STORED HOME PLANET, THE DESERT WORLD `Planet(17782101822166660494)` and AN
EARTH-WORDS AQUAPLANET (B148's), each beside today's; ExoPlaSim and NCEP as readings (B111). Earth's table
(`bl_research_closures.md` §6). THE MAPS FIRST: each cell's cooling, subsidence, skin difference, evaporation, surface humidity,
layer top, cloud layer top, `RH_free`, and the share of each regime's weight — before any world step. THE SETTLE GATE (cold vs
warm start), B39's convergence gate and the noise rule. Readings never set a constant.

## 7. The constants (named, with their calibration) — ALL OF THEM

| constant | value | calibration |
|---|---|---|
| von Kármán κ | 0.4 | physics |
| Charnock α_ch, the smooth share | 0.011, 0.11 | Smith 1988, the open sea |
| Brutsaert's scalar roughness | 2, 2.46; 0.62 | Brutsaert 1982 |
| gusts | 1.2 | Beljaars 1995 |
| Sutherland's law | 1.458·10⁻⁶, 110.4 K | N₂–O₂ air (another air registered) |
| the water's two bands | κ, ν, l | CKDMIP's H₂O lines (Fildier et al. 2023 App. A) |
| Prata's emissivity | 1.2, 3 | Earth's radiative transfer (Prata 1996) |
| Lacis & Hansen's absorption | their law | Lacis & Hansen 1974 |
| the entrainment ratio | 0.2 | LES and the field (Lilly 1968; Tennekes 1973) |
| the cloud core's share | 0.5, 0.36, 1.55 | Cuijpers & Bechtold 1995, LES |
| σ_q's similarity | 0.175 | Sorbjan 2005, LES |
| the entrainment zone's share | 0.3 | Deardorff, Willis & Stockton 1980 |
| α (or δ's law) | — | Neggers et al. 2006, LES (§9 Q3) |
| decoupling A, η | 2, 0.9 | Bretherton & Wyant 1997 |
| precipitation efficiency ε_p | — | a bulk convective number (§9 Q2) |
| the parcel's τ_c, η | 300 s; 0.9 / 1.2 | Neggers, Siebesma & Jonker 2002 (BOMEX, SCMS) |
| ★ THE VAPOUR'S RESIDENCE TIME | 8.9 days | van der Ent & Tuinenburg 2017 — the rain law today (`RainLaw::Residence`); with `E = A − B·W` and `P = W/τ` the evaporation becomes `A/(1 + B·τ)`: IT CALIBRATES THE EVAPORATION — §9 Q8 |
| ★ THE LAPSE'S SHARE | 0.666 of g/c_p | Earth's 6.5/9.76 (`LAPSE_MOIST_SHARE`), on every body — sets the subsidence, α, γ_θ and q_FT; a dry world's lapse should near the dry adiabat — §9 Q9 |
| c_p = 3.5·R/μ | 3.5 | a diatomic gas (another air registered) |
| Priestley–Taylor's 1.26, the named 0.8 | — | kept over land only until §9 Q5 / Q7 |

## 8. The world change and the runs it asks for

THE WORLD: `GENERATOR_VERSION` and `ARTIFACT_KEY_GENERATION` (`tag.rs`, by hand — B141's digest folds the solve words, not a law)
moved; the climate record's version; every first solve again (the home planet ~1 h); every fine tile re-solved (their input word);
the lakes' list (B116); the stores pruned (`store_prune`); the pins re-recorded; the frozen pictures re-judged (B71). ★ CHECKED
BEFORE: whether the game's parallel track holds built ground on the home planet (B81 Q8: built ground never moves) — §9 Q10.
THE RUNS (each asked with its reason, B74): the same-bytes test on 1, 5 and 16 cores; the settle gate (cold vs warm); B39/B47's
gate with twins (hours); the pins; HR5's coverage of the layer, the clouds' law and the condensation module (B102's debt joins).
THE CODE: the layer module grown from the bench's (~800–1 200 lines with tests), the fenced arctangent, the skin's root.
THE TIME: the per-cell arithmetic under a second a call on one core (the review's estimate) against ~12.6 s a call on 7 cores; the
risk is more spin-up calls — measured.

## 9. Questions for the owner (each with a recommendation)

- Q1 THE ORDER — the layer benched now (its maps on three bodies, the settle gate), the world moving only WITH THE WIND'S CURE
  (one move)? RECOMMEND: yes.
- Q2 DEEP CONVECTION'S DOWNDRAUGHTS — by a bulk precipitation efficiency (an Earth number, its loop's gain measured) or strict
  quasi-equilibrium (a reference level is a choice)? RECOMMEND: the downdraughts, ε_p named with its source, the gain measured.
- Q3 α — Neggers' constant or the transition layer's law? RECOMMEND: bench both, each a reading; the law if it closes without a
  constant turned toward Earth.
- Q4 THE COLUMN'S RADIATION TERMS — Prata's emissivity and Lacis & Hansen's absorption (Earth radiative-transfer fits, named) now,
  the water molecule's law for the shape? RECOMMEND: yes; a body's own spectral law registered.
- Q5 THE LAND'S EVAPORATION — Turc–Pike on the rain with Priestley–Taylor's demand (kept), or the land's surface by law (0) with
  its wetness? RECOMMEND: kept now, registered; the land's layer reads its evaporation.
- Q6 THE SKIN — the sea's skin temperature by its energy budget (a law; it bounds the evaporation and makes the sensible heat a
  flux)? RECOMMEND: yes.
- Q7 THE ENERGY BALANCE READS THE LAYER'S HUMIDITY (one humidity, B135; the temperatures move; the coasts' steps measured first)?
  RECOMMEND: measured on the bench first, then the owner's word with the maps.
- Q8 THE VAPOUR'S RESIDENCE TIME calibrates the evaporation through the column — accept it named for this step, or research the
  rain-out law first (BPB04's saturation law is the other Earth fit)? RECOMMEND: named now, its sensitivity mapped; its law its
  own step.
- Q9 THE LAPSE'S SHARE (Earth's 0.666 on every body) sets the subsidence and the inversion — accept it named for this step, or a
  moist adiabat by the body's own thermodynamics first? RECOMMEND: named now, its law registered as the next climate step (it
  changes every body's air).
- Q10 BUILT GROUND — the parallel track's stores checked for built ground on the home planet before the world moves (B81 Q8)?
  RECOMMEND: yes, a read-only check.

## 10. The reviews of revision 1 and where each is answered

PHYSICS: (1) the net cooling near zero → §3.2 by the column budget; (2) the cumulus regime degenerate (h = LCL) → §3.4 the top's
own entrainment, solved in the call; (3) the land's fixed point double-counted and grew with the day → §3.5 two branches by the
body's day; (4) Betts & Ridgway's form underivable → §3.4 corrected, Stevens 2007 the check; (5) the sea's evaporation lost its
energy bound → §3.1 the skin; (6) stratocumulus Q1/Q2 contradictory → §3.4 one closure; (7) switches and lagged state → §1, §3.4
one continuous form, the gate; (8) the downdraughts' air → §3.4 by moist static energy, ε_p's gain; (9) RH_free out of its domain
→ §3.3 the column lowers the cloud layer; (10) the cooling law's domain → §3.2; (11) w at h, Sutherland/c_p, the lapse's share →
§3.4, §7, Q9; the subcloud air's own advection (Neggers' eqs. 3–4) registered (the column's transport carries the water).
ENGINEERING: (1) the cooling weaker than the defect → §3.2; (2) the land's runaway → §3.5 + the tropopause by law; (3) more than
one climate → §1 the gate, the stop; (4) hidden Earth calibrations → §7 all named, Q8, Q9; (5) land's two humidities, part-sea cells
→ §3.4 one layer by area, §3.5 the day-mean land humidity; (6) the wind registered wrong → §1 the world moves with the wind's cure;
(7) stratocumulus mixed closures → §3.4; (8) the arctangent, ln's domain, the parked clamps → §1 domain bounds named, §3.2–3.3;
(9) the world change's list → §8; (10) HR5 and B74 unpriced → §8 the runs.

## 11. Bench round 1 (2026-11-01, B165) — the readings

`climate_bench chain-cool` (the chain on its stored world, then the layer's laws per cell; the layer reads TODAY'S column — a
one-way reading, not yet coupled).

THE COOLING PER CELL (§3.2), by the cells' own columns against today's one number: the Earth-words aquaplanet 1.30 K/day (today's
0.80), the sinking seas' subsidence 3.7–5.4 mm/s (Earth's trades 3–6); the home planet 0.76 K/day (today's 0.59; 0.75 of Earth's
sunlight), the sinking seas' subsidence 0.8–4.2 mm/s (median 2.3). No sea cell's cooling negative.

THE SEA'S LAYER (§3.1, §3.4, the aquaplanet), two structures:
- THE CUMULUS' MASS FLUX venting the subcloud layer through the transition layer's jump (Neggers, Stevens & Neelin; α by the
  mixing line and Deardorff's zone) — DID NOT SETTLE (the last pass's change 3.6 g/kg at the median; mass fluxes to 1 m/s): the
  transition's venting (~0.4 mm/s) is far too weak, the share swings to compensate. REFUTED as the moisture's closure.
- THE WHOLE LAYER'S MOISTURE CLOSED AT THE INVERSION (Betts & Ridgway: the clear air's subsidence there, the mixing line's `1 − φ`)
  — settles exactly (no change on the last pass); the cumulus' share drops out of the moisture (it stays a diagnostic):
  | the sea's seasons, median | A: the skin by its energy | B: the sea given, the air by the heat budget | Earth |
  |---|---|---|---|
  | the surface air's RH | 0.93 (a quarter saturated) | 0.84 | ~0.80 |
  | the air–sea difference | 5.6 K | 0.9 K | 1–2 K |
  | the condensation level | 144 m | 324 m | 500–700 m |
  | the inversion | 3.2 km | 1.2 km | 0.5–2 km |
  | the sea's mean evaporation | 2.93 mm/day | 1.15 mm/day | ~3.3 mm/day |
  The wind tripled (a sensitivity reading) moistens A further (RH 0.96): the skin, not the wind, drives A's saturation. THE
  CLIMATE'S TEMPERATURE IS THE SEA'S SURFACE (the slab the outgoing longwave reads): variant B is the consistent reading of it.
  B's evaporation is a third of Earth's and of the atmosphere's radiative cooling (~155 W/m² against ~38 W/m² of latent and
  sensible heat): the layer reads TODAY'S column, moist from Priestley–Taylor's climate (the free troposphere's RH median 0.69;
  Earth's trades ~0.25 over the inversion) — the coupled solve's feedback (less evaporation → a drier column → more evaporation)
  decides; ROUND 1c COUPLES the layer into the chain (the vapour solve's diagonal, `E = A − B·W` by variant B) and reads the
  coupled steady state and the atmosphere's energy closure.

### 11.1 Round 1c — the layer coupled into the chain (the bench's switch `SeasonState::layer_law`; the sea only, variant B)

The sea's evaporation `A − B·W` on the vapour solve's diagonal from each cell's layer (the climate's temperature the sea's surface,
the air by the subcloud layer's heat budget). A CALM SEA'S DEFECT CURED on the way: with no thermals on the first pass the
conductance was ~10⁻⁸ m/s and the air's temperature diverged (not-a-number); the heat budget fixes the sensible heat itself
(`H/(ρc_p) = Q_r·h/1.2`), whose buoyancy drives free convection and its gusts — a calm sea exchanges by free convection.

| the sea's seasons, median | aquaplanet (Earth's words) | home planet | Earth |
|---|---|---|---|
| the spin-up | 5 calls (met) | 12 calls (met) | — |
| the surface air's RH | 0.71 | 0.65 | ~0.80 |
| the condensation level | 692 m | 793 m | 500–700 m |
| the inversion | 2.1 km | 1.5 km | 0.5–2 km |
| the free troposphere's RH | 0.22 | 0 (most cells) | ~0.2–0.3 over the trades |
| the air–sea difference | 1.7 K | 2.1 K | 1–2 K |
| the sea's mean evaporation | 1.83 mm/day (today 2.87) | 0.98 mm/day (today 2.10) | ~3.3 mm/day |
| the column's radiative loss / latent + sensible heat | 131 / 62 W/m² | 69 / 34 W/m² | ~105 / ~100 W/m² |
| the surface wind, median | 4.3 m/s | 1.9 m/s | trades ~7 m/s |

READINGS: the aquaplanet's layer is Earth-like in everything but the evaporation (55 %); the home planet's weak wind (B111–B113)
sends the coupled climate into a dry state (half today's evaporation, the free troposphere bone-dry). BOTH SHOW THE MISSING
CLOSURE: the atmosphere's energy — its radiative loss is met by only half in latent and sensible heat. The one-layer energy
balance's temperature never sees the evaporation (the latent heat is internal to its one column), so nothing bounds the
evaporation by the atmosphere's energy: Priestley–Taylor did (by the surface's), the bulk law does not. OWED before more pieces:
the atmosphere's energy closure (a two-layer column — the free troposphere's temperature by radiative–convective equilibrium — or
another published closure, researched), and the wind's cure (B111–B113), on which the evaporation now depends.

## 12. The atmosphere's energy closure (ruling B166) — design, revision 1

Research: `bl_research_energy.md` (Siler et al. 2019; O'Gorman et al. 2012; Held & Soden 2006; Emanuel, Neelin & Bretherton 1994;
Sobel & Bretherton 2000; Dommenget & Flöter 2011's GREB; Jeevanjee & Romps 2018; Trenberth 2009, Stephens 2012).

### 12.1 What the bench showed and what closes it

The bulk law is a FLUX law: its size comes from two energy budgets the one-layer climate lacks — THE SURFACE'S (the slab pays its
latent and sensible heat) and THE ATMOSPHERE'S (rain's latent heat and the sensible heat balance its radiative cooling and its
export of dry static energy). Closed, the global latent + sensible heat equals the atmosphere's cooling by construction; the wind
and the humidity set only the split (Siler et al. 2019 eq. 10: energy-bounded, a 3.7× weaker wind costs ~16 % of the evaporation,
the open bulk law ~73 % — the home planet's drying).

### 12.2 The one new unknown

The climate's energy balance steps one temperature per cell (the slab's: its storage, the outgoing longwave `A + B·T` at the top,
the moist energy's transport). With the atmosphere QUASI-STEADY (its adjustment ~2 days against a season) and the top's longwave
reading the slab (linear along a fixed-humidity moist adiabat, Koll & Cronin 2018), the surface's and the atmosphere's budgets are
ONE statement per cell given the column's own: `L·E + H = S_s − LW_net,s − G` — the surface's available energy by its OWN
longwave (the column law §3.2) and the slab's storage. THE SLAB'S EQUATION STAYS AS IT IS (the world's temperatures do not move by
this step alone).

What makes the bulk law deliver exactly that energy is the FREE TROPOSPHERE'S TEMPERATURE over the inversion, `T_+` — today pinned
to the climate's one lapse from the ground. A cooler free troposphere weakens the inversion and raises the stratification's
subsidence (`w_s = Q_r/(Γ_d − Γ_+)`), ventilating the layer harder (more evaporation); a warmer one the reverse — MONOTONE, so
ONE BRACKETED ROOT PER CELL (a fixed step count, inside the call: no lagged heating — B101's lesson) solves `T_+` such that:
- the surface's energy closes (`L·E + H = A_s`),
- the layer's heat closes (the subcloud budget gives `H`, §11 variant B),
- the layer's moisture closes (law (0), the whole layer closed at the inversion, §11),
- the free troposphere holds the column's water at its humidity (§3.3).
CONVECTIVE ADJUSTMENT (a law, not a clamp; Manabe & Wetherald 1967; the research's §3): the free troposphere cannot stand colder
than the moist adiabat of the layer's own moist static energy (the body's own thermodynamics: `Γ_m = g(1 + L·r/(R_d·T))/(c_p +
L²·r/(R_v·T²))` — 3.7 K/km at 300 K near the ground, 6.9 at 260 K aloft on Earth); where the root wants colder, the column
CONVECTS: the free troposphere stands on the moist adiabat and the residual energy is the convective rain's (`L·P = A_s − L·E − H`
locally — deep convection's own closure; its downdraughts, §3.4, the next piece).

### 12.3 What changes and what reads it

- THE SEA'S EVAPORATION: the bulk law with the root's `T_+` (§11 variant B's layer) — energy-bounded by the surface's own energy.
- THE LAPSE: per cell over the inversion, an output (the root's `T_+` against the ground) — the Earth share 0.666 retires for the
  layer (the energy balance's own lapse keeps it until its own step, B165 item 1 / Q9).
- THE RAIN: today's `P = W/τ` (τ 8.9 days) stays this step; where a column convects, the energy's residual is a READING against it
  (the research's step 3 — the residence time retires by the energy — is the next step after the deep branch).
- THE CLOUDS: the bases, depths and the free troposphere's humidity from the same layer (§5).

### 12.4 Readings and gates (the bench)

On the Earth-words aquaplanet: the sea's latent heat 94–104 W/m² and sensible 11–15 (OAFlux, HOAPS, Trenberth 2009's oceans);
`Σ(L·E + H) = Σ A_s` within 1 W/m² (by construction — a check of the code); the surface RH ~0.8, the condensation level 500–700 m,
the inversion 0.5–2 km, the air–sea difference 1–2 K; the share of convecting cells and where they stand (the rising branch).
On the home planet: the evaporation against today's (energy-bounded, the weak wind costing a share, not half); the free
troposphere no longer bone-dry. The settle gate (cold vs warm start). Readings never set a constant.

### 12.5 Questions for the owner

- E1 THE ROOT'S UNKNOWN — the free troposphere's temperature over the inversion (one per cell), the slab's equation unchanged?
  RECOMMEND: yes (the smallest closure that closes both budgets; a full two-layer energy balance is the larger step if the bench
  shows the slab must also respond).
- E2 CONVECTIVE ADJUSTMENT by the body's own moist adiabat (the lapse share retiring for the layer)? RECOMMEND: yes.
- E3 THE RAIN — keep the residence time this step, the energy's residual a reading; retire it with the deep branch? RECOMMEND: yes.

### 12.6 Revision 2 — the review of revision 1 and the closure it calls for

An adversarial review of §12.1–12.5 (ranked): (1) THE CELL HOLDS TWO RADIATION PARTITIONS — the surface's sunlight by Earth's
161/240 share (which folds ozone, aerosol and cloud absorption) beside the column's water-only Lacis–Hansen absorption; the
surface's available energy then misses the column's cooling by ~30 W/m² and the gate `Σ(L·E + H) = ΣA_s` is a tautology; the
clouds add to the surface's energy (downward longwave) but shade it only in the global albedo — the wrong sign over the sea;
(2) THE FREE TROPOSPHERE'S TEMPERATURE IS THE WRONG UNKNOWN — given the slab the layer is already closed; forcing the surface's
budget onto it breaks the linear longwave's premise (the troposphere off the surface's moist adiabat), loses the monotonicity
(the cooler air deepens the cloud layer and lowers the subcloud venting), contradicts the winds' weak temperature gradient, and
with the subcloud budget fixing H makes the evaporation the energy's residual — the wind setting nothing; (3) the moist adiabat
bounds the venting at 0.55–0.9× today's: warm seas have no root; (4) "the residual is the convective rain's" is energy with no
water behind it (the vapour solve holds ΣP = ΣE); the convective closure is the dry static energy's budget; (5) cells with no root
(polar night, frozen seas, a star-locked night side) and an unstated bracket; (6) a lagged positive loop (water → emissivity and
cover → the surface's energy → evaporation → water) with kinks; (7) consistent globally, not per cell (the moist energy's diffusion
and the vapour's own transport are two transports; a part-sea cell's store); (8) the quasi-steady atmosphere unproven (the free
troposphere relaxes radiatively in ~60 days against a ~23-day season). REVISION 1 REFUTED.

THE CLOSURE (the review's minimal correct one = the research's steps 1–2 as written): A TWO-LAYER ENERGY BALANCE —
- ONE RADIATION PARTITION PER CELL: the surface's sunlight `S_s = K − S_a` with the air's absorption per cell (water, and the
  clouds' reflection and absorption per cell — the Bond closure re-solved over them); Earth's 161/240 and 63/240 shares retire;
- THE SLAB PAYS: `C·dT_s/dt = S_s − LW_net,s − L·E − H` (stepped through the year as today's slab is);
- THE AIR'S OWN TEMPERATURE `T_a` per cell from its own budget, `C_a·dT_a/dt = S_a + LW_net,s + L·P + H − OLR(T_s, T_a) − ∇·F`
  (stepped beside the slab — the review: not quasi-steady over a season), the top's longwave reading the air (the uniqueness
  restored: the air's emission rises with its temperature);
- THE FREE TROPOSPHERE ON THE MOIST ADIABAT of the layer's moist static energy where the column convects (convective quasi-
  equilibrium: `h*_+ = h_b`, the body's own `Γ_m`), warmer (an inversion) where it does not;
- THE EVAPORATION by the bulk law with the layer (§11 variant B), the column's `A − B·W`; ONE TRANSPORT for heat and water (the
  moist energy's diffusion split into its dry part and the vapour solve's own water, never two transports for one quantity);
- THE RAIN `W/τ` this step; its energy law (`L·P` by the dry static energy's budget, the residence time an output) the next.
This rewrites the climate's core (`seasons::balance`: one temperature → two; the winds read the air's heating; the outgoing
longwave's law split into the slab's and the air's), on the bench behind its switch first. Revision 1's E1–E3 withdrawn.
