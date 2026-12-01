# The sea floor's sediment by law — research (B333 item 2), 2026-12-01

Read-only. Part A reads the code of the `perf` worktree (paths relative to
`/Users/maxim/Projects/my/voxeldust/.claude/worktrees/perf`). Part B is the literature and data. Part C is the recommendation.
Marks: **[S]** read at source, **[2]** second-hand (abstract, a later paper, a reliable summary), **[R]** read off a plot,
**[UNVERIFIED]** not confirmed. Prior research in the repo that already covers part of this is cited, not repeated.

---

## Part A — the code today

### A1. What paints the sea floor now (the defect the owner saw)

There are TWO paints of the sea floor, and both are the land's:

1. **From under the water (V3a, the floor companion, rung 0 only).** `crates/client/src/chunks.rs:2139` builds a FLOOR COMPANION
   for a rung-0 piece with water (`ChunkGeometry::floor`), "drawn with the ground's own material" (`terrain.rs:4815`), i.e. the
   DETAIL MAP path (`ladder_fade.wesl` `detail_shade`) reading the piece's MATERIAL WORDS (`crates/client/src/substance.rs`
   `material_map_at`, ~l.1031–1420).
   - Each texel's words come from its four 8 km nodes' `NodeDraw`. A node in the sea or a lake is `Ground::Water`
     (`crates/terrain/src/substance.rs:559` `node()`: "standing water, whose floor the laws here do not name", l.318) →
     `NodeDraw::Water`, which "takes no part (its weight goes to the others)" (`texel_words`, l.626).
   - A texel whose four nodes are all water has no land composition → **`TODAY`** (`substance.rs:525`): cover = the moderate
     soil's law colour `LAW_COLOUR[Soil]` = **[0.225, 0.138, 0.075]** (ICRAF-ISRIC Cambisols, air-dry; blue 7.5 % — the "dark brown,
     ~8 % in blue" of B333), rock = the weathered rock face **[0.198, 0.171, 0.142]** with exposure nought; under the default
     option (a) (B256, `ecotone::placing` + `soil_rock`) the shader draws no rock by the pixel's own slope (`slope_rock_off`), so a
     texel wholly over the sea draws the moderate soil whole. (The fine soil law itself already leaves standing water out of its
     domain: `vd_terrain::soil::ground_plane` gives a cell whose wet mark is whole no potential.)
   - A texel near a coast with mixed land/water nodes draws THE LAND NODES' words under the water too: their soils (e.g. the
     developed or red soils), their province's bare rock. The plants are kept off by the 16 m wet marks (`ecotone::dry_share`), the
     beach bands stop at the waterline (`wet.rs:536` `WetField::beach`: "a point under it is the water's, drawn by the water").
     So the shallow floor reads sand above the waterline and brown soil just below it.
   - Far texels (≥ 3 nodes) read the shard's far shares (`crates/client/src/far_fold.rs`); the sea's nodes are not land there
     (`far_shares::LAND`), so they carry no sea-floor kind either.
2. **From above, through the water (B109's law; the WATER_SURFACE vertex colour, every rung).** `ladder_fade.wesl` ~l.3790–3858:
   the water's colour is Maritorena, Morel & Gentili 1994, `R = R∞(1 − e^{−2KH}) + A·e^{−2KH}`, `K = (a + b_b)/μ`, passed up by
   Austin's factor; the floor albedo `A` is the VERTEX PAINT `ROCK_ALBEDO·rock + SNOW_ALBEDO·snow + SOIL_ALBEDO·(rest)`
   (`ladder_fade.wesl:2504–2506`: rock [0.198, 0.171, 0.142], soil [0.225, 0.138, 0.075], snow [0.949, 0.979, 0.981]); `rock` is
   the slope's share at the floor vertex (`vd_terrain::surface::rock_share`), `snow` the snow line (which the sea floor can
   cross only where the line stands under the sea). The water pipeline has `GROUND_SURFACE`, not `DETAIL_MAP` (`lib.rs:902–931`).
   - With Case 1 water at 0.2 mg m⁻³ (`ladder_fade.wesl:2489`): `a + b_b` = 0.269 / 0.0625 / 0.0320 m⁻¹ (612 / 549 / 464 nm). At the
     sun overhead the floor's term `e^{−2KH}` in blue is 0.15 at 30 m, 0.02 at 60 m, 0.002 at 100 m; in green 0.024 at 30 m. **The
     floor's albedo matters from above only on the shelf's first ~30–60 m.**
   - So ONE law must give the floor's albedo to BOTH paths (the vertex paint for `A` and the detail map's words), or the floor seen
     from above and from below disagree (B332's "one water both sides").

The eye under the water sees the floor only within the water's visibility (`under_water::visibility_m`: `ln 255 / min c` ≈ 122 m,
`under_water.rs` test), and the floor companion exists only at rung 0. **The kinds that matter for a first slice are the shelf's
(0 to ~150 m); the deep sea (ooze, red clay) is seen only by an eye that dives kilometres.**

### A2. What the client already holds that says what the sea lays down

| Field | Where it lives on the client | Resolution | Says |
|---|---|---|---|
| Ground height under the sea → water depth `h` | the fine tiles (`vd_terrain::fine::read::FineBook::sample_at`, "quarter metres over the sea"); the 8 km rows' `z_m` and the head's `sea_m` | **16 m** (L2) near the eye; **128 m** (L1) — the advance keeps every 128 m tile over the sea or under it by < 200 m (`crates/bins/src/fine_source.rs:107` `AHEAD_SHALLOW_M = 200`); 8 km rows in the tile square | depth for the wave base, the light (carbonate), the mud line |
| Standing water's share of a cell | `FineBook::wet0` (the water map) | 16 m, 128 m | which cells are sea/lake floor |
| The sea's / lake's / ice's facies, water level | the row's `receiver_facies` (`FACIES_SEA`, `FACIES_LAKE`, `FACIES_ICE`), `water_m`; the coast mask (2 bits a node, W16) | 8 km | sea vs lake vs ice shelf |
| Distance to the sea / the shore | `crate::wet::sea_distance` (a bounded walk, the beach's reach); nothing longer | 16 m cells, reach = the beach width | only the swash zone today; a longer shore distance is not computed |
| Each season's wind (16 seasons) and the year's | the climate record `vd_terrain::sea_wind::SeaWind` (`season_east_cms`, `season_north_cms`, `speed_cms`), read by `chunks::sea_wind_reader` | **2° cells** (90 rows × 180, `seasons::chain::CLIMATE_ROWS`), bilinear (`ClimateGrid::reading`) | the waves |
| The waves | `crate::wet::sea_waves(g, U)` → `H_s = 4σ` (Pierson & Moskowitz's closed integral, `waves::sea_sigma_m`), `T_p = 2πU/(0.855 g)`; `wet::Shore` holds the season's and the WINDIEST season's | from the 2° wind | FULLY DEVELOPED only (no fetch, no duration, no storm statistic at the client); the solve's law 4 (`terrain/src/accommodation/shelf.rs`) has the CEM fetch-limited growth and Friedrichs & Wright's `u_b(h)`, but none of it ships |
| The sea's surface temperature (proxy) | `SeaWind::season_t_k` (surface AIR at the sea's level, K over 173); `wet::coldest_season_c` | 2° cells, 16 seasons | the carbonate factory's window (`wet::CARBONATE_FACTORY_MIN_C` = 18 °C, Laugié et al. 2019 / Kleypas 1999), already used for the BEACH's sand (`warm`) |
| Sunlight at the surface | `SeaWind::season_sun_w_m2` | 2°, 16 seasons | the light-limited carbonate factory (Bosscher & Schlager) |
| Rain, PET, humidity | `SeaWind::season_rain_share`, `season_pet_share`, `rh`; the rows' `rain`, `aridity` | 2°; 8 km | river supply proxies; arid coasts (evaporites) |
| River water | the row's `discharge_log` (`4·log₂(Q+1)`, the budget's runoff) and `receiver` (where the water goes; RECEIVER_NONE ends) | 8 km | which coastal nodes are river mouths and how big — **a water flux, not a sediment flux** (the solve's `MouthsBook` of rock handed to the sea is solve state, not shipped) |
| THE ROCK RECORD's marine formations | `vd_terrain::structure` (decoded by `crate::outcrop::RecordBook`; read anywhere by the outcrop rule's 16-node B-spline, `structure::rock_at` / `Contacts`) | per 8 km node, read as a smooth field at any point (no node edge, B233) | **the one held word of what the sea laid**: a formation's setting (`SETTING_SHELF`; `SETTING_DEEP_SEA` exists but the game's solve never lays it — only the bench examples name it), its thickness, its last and first pass, and its COARSE SHARE = the shoreface's sand share `min(1, d_c/depth)` at the depth it was laid, `d_c` = **Earth's 8 m** closure depth scaled by Earth's gravity over the body's (`accommodation/column.rs:69` `CLOSURE_DEPTH_EARTH_M`, MARKED: "the body's own wind … is OWED here"); `drawn_rocks` draws it as sandstone/shale by that share (`structure/outcrop.rs:211`). The last pass of the top formation says whether the floor still receives rock (a modern depocentre) or is relict |
| The basement under no cover | `PointRock::Basement { basalt }` | as above | on oceanic crust the sea floor's sink thins every package (`shelf.rs`, Parsons' steady rate), so the deep floor often reads bare basalt — no pelagic rain is laid by any law in the solve |

**Missing on the client (nothing held):** a sediment SUPPLY per mouth (only water), the shore distance past the beach's reach, a
storm statistic (the 12 h/yr wave), tides, sea-floor productivity (the chlorophyll is one named Earth number, `ocean_optics::
CHL_EARTH_MEDIAN`), the sea's chemistry (no CCD), a sea-surface temperature distinct from the air's, sea ice.

### A3. How a new ground kind is added (the path the shore's kinds took)

1. **A `GroundKind` variant and its law colour** — `crates/client/src/substance.rs` (`GroundKind`, l.~147; its `id()` and
   `law_colour()`; a `*_LAW_COLOUR` constant with its source, e.g. `SAND_DARK_LAW_COLOUR`). Today's shore kinds: `Sand` (material,
   [0.235, 0.198, 0.137], splib07a Louisiana sands), `SandWet` ([0.161, 0.135, 0.094], Lagarde at sand's porosity), `SandCarbonate`
   (**= limestone's law colour [0.401, 0.373, 0.330]**, the measured carbonate sand OWED, `shore_kinds_sources.md` §1b), `SandDark`
   ([0.040, 0.038, 0.038], SSHADE Vík sand), `Shingle` (= the weathered face), `Mud` ([0.144, 0.088, 0.048] = the moderate soil
   darkened by Lagarde's porosity rule — a SOIL mud, not a marine one).
2. **A kind id and its word** — `crates/client/src/ground_lattice.rs`: `EXTRA_WORDS` (l.~190) and a `*_KIND` constant after
   `MUD_KIND`; `KINDS` grows by itself, and the shader's tables (`MATERIAL_KIND_VEC4S` = `KINDS.div_ceil(4)`,
   `crates/client-render/src/detail.rs:68`) follow. The texel's kind bytes are whole bytes (`substance::pack`), so room is ample
   (32 kinds today).
3. **The import manifest entry** — `crates/surface-import/ground_materials.json` (58 entries): `{kind, source, id, real_size_m,
   target_albedo}`; `target_albedo` must equal the law colour (a test holds them equal). A second entry of the same kind is its
   second scan (`variant_layers`, B217). The tool (`vd-surface-import`, Tier-B) normalises each scan's mean to the law colour and
   writes the KTX2 arrays + sidecar into a new `voxeldust-assets/builtNN/` (today `built31`; `VD_GROUND_LIBRARY` names it;
   `crates/client-render/src/ground_materials.rs`).
4. **The placing law** — in `texel_words_plants` (`substance.rs` ~l.658–870) the kind's share is set in `comp` (as the beach's
   `dry`/`swash`/`shingle` are), and the class's second-scale scan (`ground_lattice::macro_class`: rock / soil / snow) applies.
5. **The vertex paint for `A` from above** (`ladder_fade.wesl` `ROCK_ALBEDO`/`SOIL_ALBEDO`) would need the same law, per vertex
   (the water vertex already carries the depth and the wind: `ATTRIBUTE_WATER`, `ATTRIBUTE_WIND`).

CC0 scans already owned (`voxeldust-assets/cc0/`): ambientCG `Ground055S/L`, `Ground056` (wet shell strandline), `Ground059`
(tidal-flat ripples), `Ground060` (white shell sand), `Ground061` (wet ripples), `Gravel041`; Poly Haven `coast_sand_01/03/05`,
`damp_beach_sand`, `damp_beach_sand_02`, `aerial_beach_01`, `brown_mud_02/03`, `mud_forest`, `ganges_river_pebbles`, `gray_rocks`.
`docs/investigation/2026-11-09/sand_candidates.md` already surveyed Poly Haven's and ambientCG's sands (rippled, wet, shell, coral).

### A4. Prior research in the repo this builds on

- `docs/investigation/2026-11-09/shore_kinds_sources.md` — §1b: **no measured natural carbonate sand spectrum** was found
  (splib07a, ECOSTRESS, EcoSIS, SSHADE; RELAB unreachable); the inferred candidate [0.600, 0.575, 0.530] (splib07a aragonite
  GDS1073 scaled to Zhang & Voss 2006's Bahamas ooid sand 0.58–0.62 at 657 nm); §2: Laugié 2019's factory thresholds; §7b–c:
  Lekner & Dorf computed table and Zhang & Voss 2006's measured dry→wet sands (ooid 0.58→0.52, Crandon beach 0.28→0.14).
- `docs/investigation/2026-11-11/storm_waves_sources.md` — §3.4: Hallermeier's `d_l = 2.28 H₁₂ₕ − 68.5 H₁₂ₕ²/(g T₁₂ₕ²)`, Birkemeier's
  1.75 / 57.9, Hallermeier 1983's outer limit `h_out = 0.018 H_s T_s √(g/(d₅₀(s−1)))`; §5: the grain's own wave base by Soulsby &
  Whitehouse; the "shaved shelf" readings (West Eucla bare above 70 m, Otway abrasion −70 m).
- `docs/investigation/2026-11-11/carbonate_production_sources.md` — Bosscher & Schlager 1992, the factories, **"the home planet is
  probably C-only, so no reefs"** (annual air 13–19 °C); pelagic carbonate and the CCD registered (no sea chemistry).
- `docs/investigation/2026-11-10/shelf_deposit_sources.md`, `docs/investigation/2026-11-11/sea_floor_sink_sources.md` — law 4.
- The code's own Shields competence: `crates/terrain/src/fine/l1.rs:1694` `competence_m` (Soulsby & Whitehouse 1997's `θ_cr`,
  quartz `s − 1` = 1.65, ν = 10⁻⁶, the sand–silt limit 63 µm `MUD_LIMIT_M`) — the river's; the same `θ_cr` serves the waves.

---

## Part B — the science

The full source notes (every law, URL, table and CC0 asset, with tags [T] tabulated / [P] read off a plot / [C] computed /
[S] secondary / [U] unverified) are in the companion file
`/private/tmp/claude-501/-Users-maxim-Projects-my-voxeldust/71a9bcde-3db1-4ec9-ad52-99e13678e9e1/scratchpad/research_sea_floor_science.md`.
The downloaded data are in the same scratchpad (`dl_opt/` HydroLight bottoms, `dl_eco/` ECOSTRESS, `dl_pang/`, `dl_odp/`,
`dl_wr/` Werdell & Roesler 2003). What follows is the part the recommendation rests on, **re-checked here** (marked ✔).

### B1. The laws: what lies where

| Setting | Law | Form | Status |
|---|---|---|---|
| Shoreface sand (the littoral zone) | Hallermeier 1981, Coastal Eng. 4:253 | `d_l = 2.28 H_e − 68.5 H_e²/(g T_e²)`, `H_e` the wave height exceeded 12 h a year; Birkemeier 1985: 1.75 / 57.9 | [T via Coastal Wiki, https://www.coastalwiki.org/wiki/Closure_depth]; the same as `storm_waves_sources.md` §3.4 |
| The shoal zone's outer limit | Hallermeier 1983 | `h_out = 0.018 H_s T_s √(g/(d₅₀(s−1)))` | [T via Coastal Wiki]; sand mobility only, says nothing of mud |
| Wave orbital velocity at the bed | linear theory | `u_b = πH/(T sinh kh)`, `ω² = gk tanh kh`; Wiberg & Sherwood 2008 (Comput. Geosci. 34:1243) give the spectral form | [T abstract] |
| Threshold of motion under waves | Komar & Miller 1973/1974 | `ρu_m²/((ρ_s−ρ)gD) = 0.21 (d₀/D)^½` (D < 0.5 mm), `0.46π (d₀/D)^¼` (coarser) | [T, their abstract, https://icce-ojs-tamu.tdl.org/icce/article/download/2939/2604/12618] |
| The same by Shields | Soulsby & Whitehouse 1997 | `θ_cr = 0.30/(1+1.2D*) + 0.055(1−e^{−0.020 D*})`, `D* = D((s−1)g/ν²)^⅓`; bed stress `τ_w = ½ρ f_w u_b²`, `f_w = 1.39 (A/z₀)^−0.52`, `z₀ = D/12`, `A = u_b T/2π` | θ_cr [T secondary, Salim et al. 2017 ESurf 5:399]; **already in the game** (`fine::l1::competence_m`); f_w Soulsby's [M, from memory — check at source] |
| **THE MUD LINE (sand–mud transition)** | **George & Hill 2008**, Mar. Geol. 254:121–128 | the depth where the wave bed shear stress equals the critical erosion stress of the largest mud grains (63 µm); SMT defined as the geometric mean grain crossing 63 µm (or 25 % mud); 14 sites (6 high-, 5 moderate-, 3 low-energy); it correlates with wave height and **not** with the rivers' sediment load | ✔ the USGS publication page (https://www.usgs.gov/publications/wave-climate-sediment-supply-and-depth-sand-mud-transition-global-survey); **the wave statistic they used is not stated there [U]** — read the paper before fixing it |
| Relict shelf sand | Emery 1968, AAPG Bull. 52:445 | ~70 % of the world's shelves carry relict sediment | [S]; needs the sea level's history (registered, B236) |
| River mud on shelves | Walsh & Nittrouer 2009, Mar. Geol. 263:34 | five dispersal types predicted from sediment load, wave height, tidal range, shelf width | [T abstract]; thresholds [U]; needs a sediment load (not held) |
| Tropical carbonate (T factory) | Bosscher & Schlager 1992; Reijmer 2021 (Sedimentology 68:1729) | `G(z) = G_m tanh(I₀e^{−kz}/I_k)`, `k` the light's diffuse attenuation (the game's Case 1 `K_d` supplies it); T factory within 30° or the 18 °C winter isotherm, mean water > 23 °C; euphotic depth 20–150 m | [T, Reijmer read at source by the agent]; the game's beach already uses Laugié 2019's 18 °C (`wet::CARBONATE_FACTORY_MIN_C`) |
| Cool-water carbonate (C factory) | Reijmer 2021 Tables 2, 4; James 1997 | beyond 30°, mean 10–18 °C; productivity-controlled; NZ shelf "often relict", 50–100 % carbonate | needs productivity/nutrients (not held) |
| Pelagic: ooze vs clay | Dutkiewicz et al. 2015, Geology 43:795; Diesing 2020, ESSD 12:3367 | ooze = > 30 % biogenic; calcareous ooze IQR 2 818–4 286 m under SST 13.2–26.9 °C; diatom ooze 3 300–4 791 m under SST 0.9–5.7 °C, high silicate; clay 3 431–5 198 m; below 500 m: calcareous 36.8 %, clay 31.0 %, radiolarian 14.2 %, lithogenous 9.5 %, diatom 8.5 %; top predictors surface salinity, depth, bottom temperature | [T, open access] |
| The CCD | Pälike et al. 2012, Nature 488:609 | equatorial Pacific CCD **4.6 km** today; Atlantic ~5 km | 4.6 [T abstract]; Atlantic [S]; no closed-form "CaCO₃ % vs depth" law found — a mass balance (Archer 1996) needing the sea's chemistry |

**Computed here (the game's own wave law, `calc/wavebase.py`):** Pierson–Moskowitz `H_s`, `T_p` (as `waves.rs` codes them, the
19.5 m wind, g = 9.81), the Soulsby threshold for 63 µm quartz (τ_cr ≈ 0.107 Pa) and Hallermeier's two limits:

| Wind (m/s) | H_s (m) | T_p (s) | Hallermeier `d_l` | `h_out` (0.2 mm) | **mud line** (63 µm moves above it) |
|---:|---:|---:|---:|---:|---:|
| 2.3 (the home planet's mean, B237) | 0.12 | 1.7 | 0.2 m | 0.6 m | **0.9 m** |
| 4 | 0.36 | 3.0 | 0.7 | 3.3 | 3.5 |
| 6 (Earth-like mean) | 0.81 | 4.5 | 1.6 | 11.3 | 9.2 |
| 10 | 2.24 | 7.5 | 4.5 | 52 | 31 |
| 15 | 5.05 | 11.2 | 10.1 | 176 | 78 |

With the 12-hour-a-year wind of a Rayleigh (Weibull k = 2) distribution about the mean (`u₁₂ₕ = 2.90 Ū`; the statistic
Hallermeier's `H_e` asks for, `storm_waves_sources.md` §3.2's form): Ū 2.3 → u₁₂ₕ 6.7 m/s, H 1.0 m, **mud line ≈ 12 m**; Ū 6 →
17.4 m/s, H 6.8 m, mud line ≈ 108 m (fully developed: an upper bound where fetch or duration limit the sea). **Which wave
statistic decides the line moves it by ×10 on the home planet** — the season mean (the client's `Shore::storm` today) gives a mud
floor almost to the waterline.

### B2. Measured colours — folded by the game's own method

Every row below is folded exactly as `docs/investigation/2026-11-03/ground_law_colours.md` §1 (CIE 1931 2°, illuminant E, the
IEC matrix to linear Rec.709 normalised to E; `calc/fold.py`, which reproduces a flat reflector exactly), and also read at the
water's three wavelengths 612 / 549 / 464 nm. ✔ = recomputed here from the downloaded file.

| Kind | Source (sample) | State | Law colour [R, G, B] lin. Rec.709 | Y | R(612, 549, 464) |
|---|---|---|---|---:|---|
| **Ooid sand** (tropical carbonate) | HydroLight HE5 bottom library `avg_ooid_sand.txt` — in situ, Lee Stocking Island, Bahamas, CoBOP (Mazel & Lesser), 400–750 nm | **in water** (A itself) ✔ | **[0.660, 0.589, 0.443]** | 0.598 | 0.646, 0.592, 0.484 |
| **Coral sand** (lagoon) | HydroLight `coral_sand.txt` = **Maritorena, Morel & Gentili 1994 Fig. 6** "sand", 390–800 nm | **in water** ✔ | **[0.557, 0.448, 0.323]** | 0.468 | 0.530, 0.455, 0.356 |
| (their mean — the set rule of the law colours) | | | **[0.609, 0.519, 0.383]** | 0.533 | |
| Carbonate hardpan (pavement) | HydroLight `avg_hardpan.txt`, CoBOP | in water ✔ | [0.441, 0.374, 0.242] | 0.383 | 0.426, 0.381, 0.273 |
| Carbonate sediment with microbial mat | HydroLight `avg_dark_sediment.txt`, CoBOP | in water ✔ | [0.357, 0.280, 0.173] | 0.293 | 0.343, 0.287, 0.196 |
| **Temperate terrigenous sand** | **Werdell & Roesler 2003**, L&O 48:557, Long Island Sound (Main Beach; quartz, feldspar, mica; 84 % > 250 µm) | Cary 3E + integrating sphere; **wet/dry not stated** ✔ (text read, p. 561–562) | **[0.093, 0.079, 0.063]** | 0.082 | 0.089, 0.080, 0.067 |
| **Temperate terrigenous mud** (clay/silt) | Werdell & Roesler 2003, Poquonock River mouth (70 % < 70 µm) | as above ✔ | **[0.053, 0.050, 0.047]** | 0.050 | 0.052, 0.050, 0.047 |
| (tropical carbonate sand, same paper — a check) | Werdell & Roesler 2003, Exuma | as above ✔ | [0.485, 0.394, 0.288] | 0.410 | 0.462, 0.399, 0.314 |
| Nannofossil ooze | ODP Leg 175, 1085A (Vidal et al.), Fig. 2 | wet core in air | ~[0.23, 0.23, 0.19] at 612/549/464 | — | [P] |
| Pelagic brown clay | IODP 329-U1365C (PANGAEA.825725), 0–1.5 m | wet core in air | Y ≈ 0.086, reddish (a* 7, b* 15) | 0.086 | [C by the agent] |
| Equatorial biogenic ooze | IODP 321-U1338A (PANGAEA.824677), 0–1.5 m | wet core in air | Y ≈ 0.23 | 0.23 | [C by the agent] |
| Dry quartz grains (end member) | ECOSTRESS `ts-1a` | dry powder | [0.835, 0.835, 0.825] | 0.834 | ✔ |
| Iron-coated quartz sand (Maryland coastal plain) | ECOSTRESS `87P706` | dry | [0.202, 0.134, 0.045] | 0.146 | ✔ |

Werdell & Roesler's own words (✔): *"The average brightness and red to blue ratio (A700 : A400) of the albedo increased from the
temperate clay/silt (5% and 1.2) to the temperate sand (8% and 1.8) to the tropical sand (40% and 2.2)"*; the temperate sediments
are dark and flat "likely due to absorption by bacterial and other organic coating"; combusted at 550 °C both rose to "the
brightest temperate sand samples". Their rows above are **our fold of a linear spectrum through the stated mean and ratio** (the
sand's shape "linearly increasing toward the red", the clay "spectrally flat" — their text); the 2 nm spectra are in their Fig. 4
(not digitised).

**Against today's paint:** the moderate soil [0.225, 0.138, 0.075] the floor draws now is 3× brighter and far redder than measured
shelf mud, and the measured carbonate sands are 2.5–4× brighter. Through 5 m of the game's Case 1 water, sun overhead
(`calc/above.py`, the shader's constants): the reflectance leaving the sea reads [0.009, 0.043, 0.035] over today's soil,
[0.003, 0.017, 0.024] over mud (≈ the deep sea's [0.001, 0.006, 0.019] — a dark floor), [0.023, 0.153, 0.155] over carbonate sand
(the Bahamas' turquoise); the floor stops mattering past ~20 m (green) and ~40 m (blue).

**The submerged question.** Maritorena's `A` is the bottom's in-water irradiance reflectance. Only the HydroLight bottoms are
measured in water; Werdell & Roesler's state is unstated; the cores are wet in air; the game's land colours are dry. **No published
law turns a dry albedo into a submerged one** (the agent found none; Lekner & Dorf 1988 is the air-film case and its authors send
sand to Twomey, Bohren & Mergenthaler 1986). Our derivation (`calc/wet.py`, Lekner & Dorf's facet term alone, no film top) gives the
land quartz sand [0.220, 0.185, 0.127] submerged — but that ignores the pore water's forward scattering (Twomey) and the organic
coatings Werdell & Roesler measured, and it is not proposed. Zhang & Voss 2006 (Appl. Opt. 45:8753) did measure SUBMERGED sands at
657 nm (the prior study read only their dry and wet numbers) — **the one source to read next** for a clean submerged quartz sand.

### B3. CC0 textures (names only; nothing downloaded)

Owned already (`voxeldust-assets/cc0/`): ambientCG `Ground059`, `Ground061` (wet ripples), `Ground060`, `Ground056` (shell sand),
`Gravel041`; Poly Haven `brown_mud_02`, `brown_mud_03`, `coast_sand_03`, `damp_beach_sand_02`. New candidates from the sites' APIs
(the companion file §3 has the full list with sizes):
- wave-rippled wet sand: ambientCG **Ground095A/B/C** ("waves, wavy, wet, muddy sand", 8K) — https://ambientcg.com/a/Ground095A ;
  Ground096A/B/C (dry, wavy); Ground097, Ground098;
- smooth seabed mud: ambientCG **Ground026** (flat smooth clay mud, 8K), Ground025 (wet clay mud), Ground100 (wet riverbed mud),
  Ground051 (dark mud, 2 m) — https://ambientcg.com/a/Ground026 ;
- coral / shell seabed: Poly Haven **`coral_ground_02`** (tagged "reef, exposed seabed, sand", 8K, 2 m) —
  https://polyhaven.com/a/coral_ground_02 ; `coral_gravel` (8K, 2 m); ambientCG `Shells001`;
- pebbly seabed: ambientCG `Gravel042` (16K), `Gravel014` (pebbles in sand, 16K); Poly Haven `river_small_rocks` (16K, 2.9 m),
  `sandy_gravel_02`, `gravelly_sand`.
No true underwater seabed scan exists on either site; no ooid sand; no pelagic clay (drawn at its law colour only). The ripple scans
are directional (`sand_candidates.md`): wave ripples' crests run across the waves' direction, which the season's wind gives.

---

## Part C — recommendation

### C1. The first slice: four kinds under the sea, one law per boundary

| Kind | Where (the law) | Law colour (the floor's `A`) | Texture |
|---|---|---|---|
| **Terrigenous sand** (the shoreface) | under the sea and shallower than the **mud line** — George & Hill 2008: the depth where the waves' bed stress `½ρ f_w u_b²` equals Soulsby's `τ_cr` of 63 µm quartz — continuing the beach's sand below the waterline; its grains by the beach's SOURCE rule (`texel_words_shore`: basalt coasts → `SandDark`, limestone → carbonate, the rest pale) | Werdell & Roesler 2003 temperate sand **[0.093, 0.079, 0.063]** (a named Earth calibration: one estuary, organic-coated, state unstated) — or the land's `Sand` once a submerged reading (Zhang & Voss 2006) says otherwise; the basalt sand's Vík fold [0.040, 0.038, 0.038] | owned `Ground061`/`Ground059` (wet ripples) or new `Ground095A` |
| **Terrigenous mud** | under the sea and deeper than the mud line | Werdell & Roesler 2003 clay/silt **[0.053, 0.050, 0.047]** (named; cross-checked by ODP 175's Congo-fan clay 8–12 % flat and the IODP brown clay Y ≈ 0.09, both wet cores) | owned `brown_mud_02/03`, or new ambientCG `Ground026` (smooth) |
| **Carbonate sand** (T factory) | where the year's coldest sea is ≥ 18 °C (and its summer ≥ 24 °C, Laugié 2019 / Reijmer 2021) **and** the light law reaches the floor — Bosscher & Schlager's `tanh(I₀e^{−K_d z}/I_k)` with `K_d` the game's own Case 1 optics and `I₀` the climate record's `season_sun_w_m2` (PAR ≈ 0.45 × 4.57 µmol/J [M]); its share against the clastic sand by the beach's interim (whole carbonate where warm; no published dilution law, `carbonate_production_sources.md` §4) | the in-water measured mean of ooid sand and Maritorena's coral sand **[0.609, 0.519, 0.383]**, Y 0.53 (the first MEASURED natural carbonate sand the game holds — it also answers `shore_kinds_sources.md` §1b for the sea; the dry beach's stays owed) | owned `Ground060` / `coast_sand_03`; new Poly Haven `coral_ground_02` |
| **Bare rock** | where no sediment rests: the floor steeper than loose sediment's angle of repose (the game's `TAN_REPOSE`, 35°; the soil law's domain already excludes standing water, so it is the repose law, not the hillslope law, that decides here) and the record's basement/formation there (`structure::rock_at`, as on land) | the rocks' own law colours (as on land; no submerged measurement) | the rock layers as on land |

**What decides each boundary — every one a contour of a smooth field (B233):**
- *Under the sea:* the 16 m / 128 m water map (`FineBook::wet0`) and the depth `h = level − ground` from the fine heights.
- *The mud line:* `τ_w(H, T, h) − τ_cr(63 µm)` on the 16 m depth field and the 2° wind field (bilinear) — so the sand–mud edge
  follows the bathymetry's own contour, never a cell. Its WIDTH by law: the sixteen seasons' mud lines (each season's waves give one);
  a point between the shallowest and deepest reads the share of seasons whose waves leave mud resting there — a STATED RULE, not a
  published law (register it). The wave statistic is the owner's choice (C3 Q1).
- *Carbonate:* the coldest-season test is already `wet::coldest_season_c` (2° cells, bilinear); the light law reads the depth.
- *Provenance:* the beach's rule over the coastal nodes (bilinear).

**One law, two paths (B332):** the same kind shares must feed (1) the floor companion's material words (rung 0, the eye under the
water — `texel_words_plants` with the water nodes no longer `TODAY`) and (2) the vertex paint `A` the water reads from above at every
rung (`ladder_fade.wesl`'s `SOIL_ALBEDO`/`ROCK_ALBEDO` path, which the water vertex already feeds with its depth and wind). Nothing new
crosses a realm boundary: depth, wind, temperature, sunlight, provenance and the water map are all held by the client (no SL6 ask).

**The home planet, by these laws:** calm winds (2.3 m/s mean, B237) and a probably C-only sea (`carbonate_production_sources.md`
item 5) — so its shelves read **mud almost to the shore with a thin sand fringe** (mud line ~1 m with the season-mean waves, ~12 m
with the 12 h/yr waves), and **no carbonate sand** except where a coast's coldest season passes 18 °C. A warm, windy world shows the
turquoise carbonate banks. That is the law's answer, not a defect — but the pictures will show it, so the owner should see it stated.

### C2. Later slices (registered, not the first)

- **Deep sea** (seen only by an eye that dives within ~122 m of it): calcareous ooze above a CCD, brown clay below — the CCD a NAMED
  EARTH CALIBRATION (Pälike 2012's 4.6 km) until the sea's chemistry exists; diatom ooze by Dutkiewicz's cold-surface band needs
  silicate (not held). Colours only from wet cores in air (ODP 175, IODP) until an in-water reading.
- **Mud belts at river mouths** (Walsh & Nittrouer 2009): need each mouth's sediment load (the solve's `MouthsBook` is not shipped —
  an SL6 ask) and the tides.
- **Relict sand** (Emery's 70 %): needs the sea level's history (B236); the rock record's shelf formations (their sand share and last
  pass) could mark modern vs relict ground once that exists.
- **Cool-water carbonate, organic coatings, siliceous ooze:** need productivity / nutrients (the chlorophyll is one Earth number).
- **Lakes:** the same machinery with their own (fetch-limited) waves; the client has no fetch (the solve's law 4 does).
- **Ripples:** oriented across the waves' direction from the season's wind (an orbital-ripple law, e.g. wavelength ∝ `d₀`) — later.

### C3. Questions the owner must answer (with the price of each)

1. **The wave statistic for the mud line.** (a) The windiest season's mean (what the beach uses today: one rule, but the home
   planet's floor turns to mud at ~1 m); (b) the 12-hour-a-year wave from the wind's speed distribution (Hallermeier's own
   statistic; mud line ~12 m at home, a Rayleigh shape a named assumption, or Monahan's from the vector wind); (c) read George &
   Hill 2008 first for the statistic they fitted. Recommended: (c) then (b).
2. **The terrigenous sand's colour.** Werdell & Roesler's measured but estuarine, organic-coated 8 % (Y 0.08), against the clean land
   sand (Y 0.20 dry, no lawful submerged conversion). Recommended: read Zhang & Voss 2006's submerged numbers (and retry Nolet et al.
   2014's Sand Motor series) before choosing; Werdell & Roesler stands as the named interim.
3. **The carbonate law colour from in-water spectra** (ooid + coral mean, Y 0.53): accept for the sea floor? (The dry beach's
   carbonate sand stays owed — the in-water spectra are not its state.)

### C4. What is missing (plainly)

- A measured SUBMERGED clean quartz-sand spectrum; any USGS splib07 entry (every route blocked by a challenge, 2026-12-01); Hochberg
  et al. 2003's and Lee et al. 1998/99's sand tables (unreached); George & Hill's wave statistic; Soulsby's own `f_w` (from memory).
- A published law for dry/wet → submerged reflectance; a cohesive-mud erosion threshold (Shields does not hold under ~30 µm); a
  published carbonate-vs-clastic dilution law; a CaCO₃-vs-depth closed form.
- In the game: a storm statistic at the client, tides, the mouths' sediment load, the sea level's history, productivity, the sea's
  chemistry, a sea-surface temperature distinct from the air's (`season_t_k` is the air's), sea ice.
