# The sea level over the ages (eustasy): which laws a static-plate world can hold, sources (ruling B236)

A read-only literature study, 2026-11-11. Scope (B236, "the SEA LEVEL OVER THE AGES (eustasy by law)"): which laws give a
planet's sea level over Gyr, which of them read facts the game holds on its STATIC plate map, how each would enter the solve
copy (`crates/bins/src/solve_copy.rs`), and what a highstand does to the bare platforms (69.2 % of the home planet's land is base
rock with every law and the sink; the status file, 2026-11-11). Not repeated: the sink (`sea_floor_sink_sources.md`), the shelf,
cover and belts studies (`2026-11-10/shelf_deposit_sources.md`, `cover_and_basement_sources.md`, `2026-10-02/belts_and_time_design.md`,
whose row "the sea from the ocean basins' volume … 0 with fixed plates" this study takes in depth).

**Marks.** [S] = I read the full text (PDF text extracted and searched) or the quoted passage. [2] = an abstract, a record, a
search snippet, or another paper's restatement (named). [A] = my arithmetic, with its inputs. [M] = from memory, not checked
this session. ESTIMATE = a number the bench has not measured. Every Earth number is a **reading** or a **named calibration**,
never a target (B38).

**Read at source:** Miller et al. 2005 and 2011 (full text); van der Meer et al. 2017 (full text); Korenaga, Planavsky & Evans
2017 (the body text; its equations are images); Gurnis 1990 (the abstract). **Behind walls or unreadable, used only at [2]:**
Müller et al. 2008 (HTTP 403), Conrad 2013, Pitman 1978, Pitman & Golovchenko 1983, Kominz 1984, Parsons & Sclater 1977, Stein &
Stein 1992, Ronov 1994, Bond 1979, Worsley et al. 1984, Haq's curves, Kasting & Holm 1992, Schubert & Reymer 1985.

---

## 0. The answer in brief

1. **Eustasy is a budget of two volumes**, `Δh = (ΔV_water − ΔV_basins)/A_o · (1 − ρ_w/ρ_m)` (§2). Earth's terms over 140 Myr
   (Conrad 2013 via van der Meer 2017 [S]): ridges ~250 m, plumes ~140, dynamic topography ~70, climate ~60, sediment ~60, ocean
   area ~10. The Late Cretaceous highstand readings disagree five-fold (~50–320 m); the Exxon/Haq amplitudes are "at least 2.5
   times too high" (Miller 2005 [S]).
2. **On a static map the ridges' term is a CONSTANT.** The law (depth by age × Parsons' area–age triangle) reads `C₀` and `A_oc`,
   which the game holds. On Earth it varies through plate MOTION. **I found no published law giving the supercontinent cycle's
   period, phase or amplitude from a body's facts: only a named Earth history exists.** A thermal-history law would give a Gyr
   trend of disputed sign (Korenaga 2017 [S]) and needs B41's registered heat law.
3. **Glacio-eustasy is lawful today and only lowers the sea.** The solve grows ice but keeps its water in the sea (ESTIMATE 5–11 m);
   B210's states give the epoch's lowstands. It never covers a platform. **Sediment and the sink are in** (+109 m).
4. **The continents' area is a lawful term the game can compute, one-sided today**: the belts take in crust without shrinking a
   plate (a fall, ~140–190 m ESTIMATE); the sag and margins stretch crust by β without widening it (a rise, ~0.5–0.6 km
   ESTIMATE); Earth's area term is ~10 m. Measure both. **Mantle water** is inferred FROM constant freeboard, not a forward law.
5. **A highstand only opens room.** Earth's freeboard was "close to zero at least during the Phanerozoic" (Korenaga [S]); its
   platform cover is a transgressive sand sheet, carbonate made in place and mud (the waves' term and the factory are owed).
6. **Recommended**: R1 measure the land's height over the running sea through the history first (S0's run, no extra solve); R2
   glacio-eustasy by the solve's own ice; R3 the area pair as readings; R4 no ridge history now, and if R1 shows a highstand
   would reach the bare platforms, Earth's mean-seafloor-age history in the body's own units through its own depth–age law.
   Never a named sea-level curve.

---

## 1. What the game holds (grounding only)

| Quantity | Where | Home planet |
|---|---|---|
| The water inventory, fixed | `land::LandWords::water_km3`; `home::HOME_PLANET_WATER_KM3` | 2.736 × 10⁹ km³ (Earth 1.386 × 10⁹) |
| The running sea, every pass | `land::sea_level_connected_on`; the copy passes `with_load = false`, so a changed water column does NOT load the floor | 2 862 → 2 971 m over the history with the sink |
| The ocean's area and mean depth | the ocean mask; inventory ÷ area [A] | 3.37–3.90 × 10⁸ km² (land 33.2 % bench, 22.7 % stored); 7.0–8.1 km |
| Turnover and ridge opening | `belts::belts` → `BeltReport::t_m_yr` | `t_m` 225 Myr, `C₀` 2.70 km²/yr, static |
| The ocean floor's shape | a kinematic ridge bump (`land::RIDGE_SHARE` 0.25 of the belt amplitude), no depth–age law | — |
| The belts' windows | a seeded share of `t_m` ending at the present (`belts.rs:404-412`) | 10 / 37 / 133 Myr (10th/50th/90th) |
| The stretch | the copy's law 1 (β uniform on [1, 1.5] at each plate's last raise), law 2 (β from the thinned margin) | the sag sinks 99.7 % of the land, median 1.69 km |
| The freeboard | Wise's law, balanced after the sag (B224 Q8 a) | factor 1.398 → 1.808 (two rounds, unsettled) |
| The ice | `MacroSolve::ice_flow` (thickness per node); cuts over `GLACIAL_EPOCH_YR` 2.6 Myr; its water stays in the inventory | 3.12 % of the land, thickest 3 748 m |
| The time axis | the mixed axis, 0.25 Myr a pass at the present up to 12.5 Myr (`solve.rs:74-76`) | 414 passes |
| The regime | `land::plate_count`: one plate gives `C₀ = 0` | home 14 plates; its moon 1 |

---

## 2. The budget and Earth's readings

**The law.** The sea moves against the continents only when the water's volume or the basins' volume changes:
`Δh = (ΔV_w − ΔV_b)/A_o · (ρ_m − ρ_w)/ρ_m` [A; the factor checked against Miller 2005 note 26, 54/80 = 0.675 [S]].

**Rates** (Miller et al. 2011 [S], after Pitman & Golovchenko 1983): long-term changes "are slow (< 10 m Myr⁻¹) and have been
related to changes in oceanic crust production"; ice "up to 200 m and > 40 m kyr⁻¹"; sedimentation "60 m … 10 m Myr⁻¹"; crustal
shortening "tens of meters, 10 m Myr⁻¹" of fall; LIPs ~15 m Myr⁻¹ after isostasy; the mantle's water "steady state" on 100 Myr.

**Readings** (never targets):

| Reading | Value | Source |
|---|---|---|
| Late Cretaceous peak, spreading reconstructions | ~250–320 m | Pitman & Golovchenko 1983 [S via Miller 2005] |
| the same, an error analysis | 45–365 m, best 230 m | Kominz 1984 [S via Miller 2005] |
| the same, ocean-basin reconstructions | 170 (85–270) m | Müller et al. 2008 [2]; Miller 2011 [S] quotes 175 m |
| the same, backstripped New Jersey | 100 ± 50 m (2005); 150 ± 50 m (2011) | Miller et al. [S] |
| the same, continental flooding by hypsometry | 140 ± 60 m; 150 m | Bond 1979; Harrison 1990 [S via Miller 2011] |
| since the Jurassic, basin volume alone | ~200 m; sediment 75–165 m; LIPs ~45 m | Wright et al. 2020 [2] |
| mean seafloor age since Pangea broke up | 56–62 Myr; a 90–110 m rise culminating 120–50 Ma, "~70 %" of first-order change | Cogné, Humler & Courtillot 2006 [2] |
| mean seafloor age over 837 Myr (Sr-based) | ~30–75 Myr; a ~250 Myr first-order cycle | van der Meer et al. 2017 [S] |
| the Phanerozoic range | "~400 m above … to ~50 m below"; "most … within ±100 m" | Snedden & Liu 2010 [via vdM, S] |
| the Archean | 500–1 800 m higher | Flament et al. 2013 [via vdM, S] |
| ice today; the Last Glacial Maximum | 25 × 10⁶ km³ = 64 m; 127–130 m below today | Lythe 2001; Peltier & Fairbanks 2005; Yokoyama 2001 [S via Miller 2011] |

---

## 3. Item 1: the ridges' volume

### 3.1 The law, and what it gives on a static map
- **Depth by age.** Half-space cooling `d(t) = d_r + b·√t`; Korenaga 2017 [S] uses `b(0)` = 323 m Ma^−½ with a zero-age depth of
  2 654 m (2 600 m for the plate model). Parsons & Sclater 1977: 2 500 + 350√t, and the plate model `6 400 − 3 200·e^(−t/62.8)`
  [2: the Wikipedia restatement]. The floor flattens past ~60–80 Myr, so the plate model or GDH1 [M] holds the mean better.
- **The mean depth on Parsons' triangle** [A]: `∫₀^{t_m} √τ(1 − τ/t_m)dτ ÷ (t_m/2) = (8/15)√t_m`, so `d̄ = d_r + (8/15)·b·√t_m`
  with `t_m = 2A_oc/C₀`, the game's own. The sensitivity is `∂d̄/∂t_m = (4/15)·b/√t_m`, 5.7 m per Myr at the home planet's 225 Myr.
- **The home planet** [A]: a floor 20 % younger (`t_m` 225 → 180) is 273 m shallower on the mean, which is a sea **146–169 m
  higher** (× `A_oc/A_o` 0.78–0.90 × 0.688): the size of Earth's Cretaceous highstand. The check against Earth, not a fit:
  Cogné's 56 → 62 Myr gives 70 m on this triangle, against their 90–110 m.
- **On the game's map `C₀`, `A_oc` and `t_m` never change, so the term is a constant.** The freeboard law already absorbs it (it
  balances whatever basins the first land has). Replacing the kinematic ridge with this law changes no history.

### 3.2 What makes it change on Earth
1. **The production rate**: "more buoyant ridges displacing seawater onto low-lying parts of continents" (Hays & Pitman 1973 [S
   via Miller 2005]); against it, "no changes in sea-floor spreading rates over the past 180 My" (Rowley 2002, ibid.); production
   once twice today's (Coltice et al. 2012 [2, the sink study]).
2. **The age distribution at constant production**: the mean age moved 56–62 Myr as the Atlantic and Indian oceans opened at
   Panthalassa's expense (Cogné et al. 2006 [2]).
3. **The supercontinent cycle**: the shelf break "closely matched first-order Phanerozoic sea level change for a supercontinent
   cycle of ~440 Ma duration" (Worsley et al. 1984 [2: Nance's GSA 2012 abstract]); "Sea-level changes on very long time scales
   (250 My) are related to the assembly and break-up of supercontinents", Pannotia and Pangea with low flooding, through orogenic
   thickening "resulting in increased oceanic area" and/or trapped heat (Miller 2005 [S]; Anderson 1982; Gurnis 1988 [M]).
4. **Dynamic topography**: under 150 m at large scale, else a continent floods by more than 30 %, North America's Phanerozoic
   maximum (Gurnis 1990 [S, abstract]).

### 3.3 Does any law make it a function of the game's facts?
- **The turnover, the number of plates, the arrangement.** Each enters only through `C₀` and `A_oc`, which are constant on a
  static map. None of the papers derives a period or phase from them; ~440 and ~250 Myr are readings of Earth's record. **No.**
- **The mantle's cooling.** The basins "deepen as the heat flow from the mantle decreases with time" (Schubert & Reymer 1985 [2]).
  "Past oceanic lithosphere made from a hotter mantle must have been more buoyant", against slower past tectonics that "adds to its
  negative thermal buoyancy" (Korenaga 2017 [S]). This is a forward law only with a thermal history per body (B41's heat law).
  It gives a Gyr trend, not the 10⁷–10⁸ yr highstands that cover platforms, and its sign rests on the disputed fast/slow choice.
- **So the variation exists only as a named Earth history**, of the B210 kind. One difference: B210's states pass through the
  body's own climate law, while a ridge history can pass through nothing in a static world but the depth–age law (form b, §3.4).

### 3.4 How it would enter the solve copy
**Never as an offset on the level alone** (the water would not be conserved). Enter it **as the basins' volume**: per pass
`ΔV_b(t) = −Δd̄(t)·A_oc`, put into the running sea's inventory target as `W − ΔV_b·(ρ_m − ρ_w)/ρ_m`. The factor is needed because
the copy's per-pass sea uses `with_load = false` and never loads the floor by a changed water column. Equivalently, raise each
node's floor by `Δd̄·φ_oc,k` (the sink's oceanic share). A one-plate body has `C₀ = 0`, so no term and no switch, as the sink.
- **Form (a), a named sea-level curve** (Haq & Al-Qahtani 2005; Haq & Schutter 2008) applied as `Δh(t)`: **not recommended** — its
  amplitudes are disputed by ≥ 2–2.5× (Miller 2005, 2011 [S]); it mixes ice, ridges and regional subsidence ("a strong tectonic
  overprint", Haq & Al-Qahtani [2]); its 172 events of "a few tens of meters up to 125 m" (Haq & Schutter [2]) are finer than a
  pass; and it would make Earth's sea every plated body's sea, Earth as the target.
- **Form (b), Earth's mean seafloor age as a ratio to its present.** Sources: van der Meer 2017's ~30–75 Myr over 837 Myr, or
  Müller 2008 and Cogné 2006 for 0–180 Ma. It sets `t_m(t) = t_m · ā_E(t)/ā_E(0)`, then runs the body's own depth–age law,
  `A_oc/A_o` and isostasy. It applies only over the span the record covers, at the present (where B210 places the epoch), and is
  zero before it. The shape is Earth's; the amplitude is the body's. Its data are figures, not tables, in what I read; Müller's
  grids are on EarthByte [2].

---

## 4. Item 2: glacio-eustasy

- **The law (mass conservation)**: `ΔV_w = −(ρ_i/ρ_w)·V_ice` (`ρ_i` 917 kg/m³); in the copy `W_eff = W − 0.89·V_ice·(ρ_m − ρ_w)/ρ_m`
  into the same bisection, `V_ice = Σ thick_k·a_k` from `ice_flow`. It reads the game's own facts; the one Earth item is B210's
  named epoch (five states 0–4.70 K colder, shares 0.158 / 0.393 / 0.287 / 0.132 / 0.031), queued for the 8 km solve already.
- **Today** [A, ESTIMATE]: 3.5 × 10⁶ km² of ice at a mean 1–2 km is 3.5–7 × 10⁶ km³, so **~5–11 m** that the game's sea stands too
  high now (Earth's present ice: 64 m [S via Miller 2011]). The bench reads `Σ thick·a`.
- **The epoch**: each state's ice gives its own level, taken as time shares inside the epoch's 0.25-Myr passes, as the ice's cut
  is. Earth's Last Glacial Maximum stood 127–130 m low, and earlier glacials "typically < 60 m" (Miller 2011 [S]); the home
  planet's lowstand is unknown until its five ice volumes are read.
- **Its reach is the last 2.6 Myr only**, and it LOWERS the sea (shelves exposed, valleys cut to the lowstand): **no glacial history
  covers a platform.** Earth's older icehouses would be further named history (not recommended); Earth was "largely ice-free back
  to 260 million years ago" before the Oligocene (Miller 2011 [S]). Seawater's expansion over 4.7 K ≈ 7 m [A]: register.

## 5. Item 3: the sediment's displacement and the sink

**Already in**: laid rock lifts the running sea (the bisection reads `z` with the rock in it), and the sink takes oceanic-crust rock
to the mantle at `3/t_m`. Measured +782 m without the sink, +109 m with it, 2.18 × 10⁸ km³ still on drowned continental crust (the
status file). Earth: ~60 m over 140 Myr (Conrad via vdM [S]); 75–165 m since the Jurassic (Wright 2020 [2]). It is the game's one
lawful time-varying eustatic term today, and it is monotone: a slow transgression toward the present, the past sea lower.

## 6. Item 4: the continents' area and the water's volume

### 6.1 The freeboard through time
Korenaga 2017 [S]: the freeboard "must have been close to zero at least during the Phanerozoic", sea level "less than 200 m during
the Phanerozoic", "roughly within a kilometre of modern values going back to the mid-Archean"; Wise 1974 [2]: near-constant since
the Archean; Schubert & Reymer 1985 [2]: constancy needs crustal growth ("a decrease in freeboard by 200 m … necessitates a crustal
growth of 40 %"). The game balances the first land so the PRESENT platform stands at the shelf quantile (after the sag); over the
history the sag lowers each plate after its last raise, erosion lowers it, and the sea rises 109 m. Earth's platforms stay
floodable by 100–200 m because they sit at the sea. **Whether the game's platforms ever stand within that reach, and when, is not
measured** (R1).

### 6.2 The continents' area: one law, two signs
- **Shortening, a fall** (Pitman & Golovchenko [S via Miller 2005/2011]). The belts' influx is the incoming continent's crust above
  the decoupling level (`INDIA_STORED_CRUST_M` 19 km, carried by `T_e`) or the Andean share of the upper plate's crust;
  conservation shrinks that plate by `rock/thickness`, the ocean grows, and the sea falls over the windows (higher before them).
  ESTIMATE [A]: law 3's measured load 7.30 × 10⁷ km³ as the wedges' surface section gives rock ≈ 7.30 × 10⁷/0.152 ≈ 4.8 × 10⁸
  km³; at 19 % collision (20 km) and 81 % Andean (~56 km, B41's share) ΔA ≈ 1.15 × 10⁷ km²; at the ocean's 7.0–8.1 km mean depth
  **a fall of ~140–190 m**.
- **Stretching, a rise.** Law 1 is McKenzie's stretching and law 2 thins margins by β; conservation widens the crust by β.
  ESTIMATE [A]: β uniform on [1, 1.5] over 2.02 × 10⁸ km² of continental crust (`E[1/β]` = 0.811) adds 3.8 × 10⁷ km² at the raise
  times: **a rise of ~0.5–0.6 km** spread over the history (the past sea lower).
- **Earth's ocean area moved ~10 m in 140 Myr** (Conrad via vdM [S]): shortening and extension roughly cancel, and arcs add crust.
  **The game has both one-sided, of opposite sign, and the stretch side is large.** That points at law 1 itself (a whole continent
  at β 1.25 is a 25 % stretch; the cover doc [S] names cratonic-sag drivers that change no area: dynamic topography, phase
  changes, in-plane buckling). **Measure both; adopt neither alone.** Entry: `ΔV_b = −ΔA(t)·d̄_o`, as in §3.4.

### 6.3 The water's volume and the mantle
- **Kasting & Holm 1992 [2]**: the ocean's volume set by crust–mantle exchange (ridges near seawater's critical pressure),
  "self-stabilizing as long as the depth of the oceans does not exceed its present value"; Holm's later note: it "does not,
  however, preclude a much deeper ocean". **Korenaga 2017 [S]**: a net influx of 3–4.5 × 10¹⁴ g/yr, the ocean at 2.5 Ga larger
  "approximately by 50 % and 70 %", inferred FROM constant freeboard with continental growth and mantle cooling. Alone, 0.3 km³/yr
  over 541 Myr is ~450 m of sea before isostasy [A]. **Plainly: a forward water law needs the heat law**; its Phanerozoic share is
  "steady state" (Miller 2011 [S]). Register it with B41's heat law.

## 7. Item 5: what a highstand does to the platforms, and the shelf law there

- **Readings.** North America "experienced five major Phanerozoic floodings", attributed to "subsidence and uplift of the craton"
  (Sloss 1963 via Miller 2005 [S]), peaking above 30 % (Gurnis 1990 [S]); shallow-marine rock is ~75 % of the continents'
  sedimentary rock and follows continental flooding (Peters & Husson 2017 [S, the sink study]); a platform took "ca. 1 km …
  between Cambrian and Permian, at a rate of 3–4 m/Myr" (the cover doc [S]).
- **A raised level floods with no new code.** Nodes under it join the connected ocean (`ocean_mask`), and law 4 diffuses the
  mouths' rock over every covered block under the sea.
- **The rock is the limit.** Law 4 reaches `√(D·Δt)` ≈ 350 km in a 12.5-Myr pass and ~1 000 km over 100 Myr (D 10⁴ m²/yr) [A].
  A sea 1 000+ km wide gets deltas near its mouths and little in its middle. Earth fills such seas with the transgression's
  shoreface sand sheet (law 4's owed wave term, B224 Q5 and B236), carbonate made in place (B235's factory, its map first), and
  mud. Without them a highstand leaves thin cover far from rivers.
- **Preservation needs subsidence after the flood**, which the sag gives. The next lowstand's rivers cut what stands over the sea,
  a surface step down in the column (`world_move_outcrop_design.md` §2.2). The column's shelf packages then record the sea's
  history, which §2.2 registered as missing ("no sea-level history").

## 8. The candidates

| Term | Formula | Calibration (body) | Reads the game's facts? | Entry | Size, home [A] |
|---|---|---|---|---|---|
| Ridges, static | `d̄ = d_r + (8/15)·b·√t_m` | `b`, `d_r`: Earth's floor (Korenaga [S]; GDH1 [M]) | yes, a constant | none (the freeboard law absorbs it) | 0 change |
| Ridges, history (b) | the same with `t_m·ā_E(t)/ā_E(0)` | Earth's mean-age history (vdM 2017 / Müller 2008), NAMED | amplitude yes, shape no | the basins' volume | ~150 m per 20 % of age |
| Sea curve (a) | `Δh(t)` imposed | Haq & Al-Qahtani 2005, NAMED | no | the level | 100–400 m, disputed ≥ 2× |
| Ice | `ΔV_w = −0.89·V_ice` | ice density | yes (the climate's ice; B210's states) | the inventory | −5 to −11 m now; the epoch's lowstands |
| Sediment and the sink | in the bisection | law 4, the sink | yes | in | +109 m (measured) |
| Area: shortening | `ΔA = rock/h_in` | the belts' law | yes | the basins' volume | ~−140 to −190 m (ESTIMATE) |
| Area: stretching | `ΔA = A_c(1 − 1/β)` | laws 1–2's β (a named scatter) | yes | the basins' volume | ~+0.5–0.6 km (ESTIMATE) |
| Mantle water, thermal trend | needs `T_p(t)`, `v(t)` | none forward | needs the heat law | the inventory | a Gyr trend, sign disputed |
| Dynamic topography | needs a mantle flow | — | no | — | < 150 m (Gurnis 1990); refused |

## 9. Recommendation (the minimal lawful set)

1. **R1, measure first; no law moves the sea.** On S0's planned home run, print per pass the land's hypsometry over the running sea
   (shares within +50 / 100 / 200 / 400 m) and the platforms' median height over the sea where they end bare; read the stored
   world's present hypsometry from the rows (minutes). If the bare platforms stood km over the sea for most of the history,
   eustasy is not the cure; the freeboard's time is (B224 Q8, asked again).
2. **R2, glacio-eustasy by the solve's own ice** (B210's states in the epoch): small, but it closes the water's books and gives
   the epoch's lowstand shelves; into generator 30 only if benched by S1 (B232 Q8).
3. **R3, the area pair as readings only** (printed, not applied); a stretch side as large as estimated is a finding about law 1.
4. **R4, the ridges: no history now.** Form (b) only on the owner's word, if R1 shows a 100–200 m highstand would reach the bare
   platforms for long enough, and only with the waves' term and the factory benched.
5. **The owner's rule, plainly.** A law that reads only facts the game holds (the ice, the sediment, the area) is lawful. The
   ridges' variation has no such law on a static map; its only source is Earth's history, so using it is a NAMED EARTH HISTORY
   (T9's unrecoverable history, B210's precedent) on a world whose plates never moved. Form (b) keeps Earth to the shape and lets
   the body's own laws give the amplitude; form (a) would make Earth's curve the target.

## Open questions for the owner

1. **R1, the readings on S0's run** (no extra solve)? *Recommended: yes.*
2. **Glacio-eustasy** (the inventory less the ice's water each pass; B210's five states in the epoch)? *Recommended: yes, benched
   with S0/S1; into generator 30 only through the gate by S1.*
3. **The continents' area** (the belts' shortening; the sag's and margins' stretch)? *Recommended: readings only now; adopt only as
   one law with both signs; the stretch side's size goes back to law 1.*
4. **The ridges' history**: (a) a named sea-level curve; (b) Earth's mean-seafloor-age history in the body's units, through its own
   depth–age law; (c) none. *Recommended: (c) now; (b) only if R1 shows the highstand would reach the bare platforms.*
5. **A depth–age law for the first land's ocean floor** in place of the ridge bump? *Recommended: register; it changes only a
   constant that the freeboard law absorbs.*
6. **The mantle's water, the thermal trend; dynamic topography?** *Recommended: register the first two with B41's heat law; refuse
   the third (no mantle model, a drawn field is not lawful, Gurnis bounds it under 150 m).*
7. **Judge the flooded platforms' cover only after the waves' term and the factory map** (B235, B236)? *Recommended: yes.*
   **SL6:** nothing new crosses (server-side solve state; the column's packages already cross by B232 Q1).

## Price (ESTIMATE)

| Item | Code | Solves | Notes |
|---|---|---|---|
| R1 readings | ~60–100 lines (the copy's per-pass report, `substance_bench`) | 0 extra (rides S0's home run, ~2.2 h, 25 GB) | the stored-world hypsometry in minutes |
| R2 ice | ~40–80 lines (`Σ thick·a`, the inventory term, the epoch's states as time shares) | 1 home (~2.2 h) | B210's 8 km states already queued; the gate if adopted |
| R3 area readings | ~100–150 lines (influx by `window_step` ÷ thickness; β at each raise) | 0 extra (printed, not applied) | applying: +1 home solve |
| R4 form (b) | ~80–120 lines and a digitized mean-age table (data first) | 1–2 home, then B39/B47's gate (414/828 + twins, ~4 solves ≈ 9 h), the desert (~2.5 h, 28 GB), the moon; one at a time | only on the owner's word |

---

## Sources

**Read at source [S]**
- Gurnis, M. (1990). *Nature* 344, 754–756. doi:10.1038/344754a0 (the abstract, Caltech repository).
- Korenaga, J., Planavsky, N.J. & Evans, D.A.D. (2017). Global water cycle and the coevolution of the Earth's interior and
  surface environment. *Phil. Trans. R. Soc. A* 375, 20150393. doi:10.1098/rsta.2015.0393 (PMC5394256, the body text).
- Miller, K.G. et al. (2005). The Phanerozoic record of global sea-level change. *Science* 310, 1293–1298.
- Miller, K.G., Mountain, G.S., Wright, J.D. & Browning, J.V. (2011). *Oceanography* 24(2), 40–53. doi:10.5670/oceanog.2011.26.
- van der Meer, D.G. et al. (2017). *Gondwana Res.* 44, 22–34. doi:10.1016/j.gr.2016.11.002 (author copy).
- The game: `crates/terrain/src/land.rs`, `belts.rs`, `solve.rs`, `home.rs`; `crates/bins/src/solve_copy.rs`; the status file
  (2026-11-10/11); `2026-10-04/phase2_census.txt` (G-ICE).

**Abstract, record or restatement [2]**
- Through Miller et al. 2005/2011: Anderson 1982 (*Nature* 297); Bond 1979 (*Tectonophysics* 61); Harrison 1990 (*Sea-Level
  Change*, NAS); Hays & Pitman 1973 (*Nature* 246); Kominz 1984 (*AAPG Mem.* 36); Pitman & Golovchenko 1983 (*SEPM Spec. Publ.* 33);
  Rowley 2002 (*GSA Bull.* 114); Sloss 1963 (*GSA Bull.* 74); Haq, Hardenbol & Vail 1987 (*Science* 235); Lythe 2001; Peltier &
  Fairbanks 2005; Yokoyama 2001. Through van der Meer 2017: Conrad 2013 (*GSA Bull.* 125, doi:10.1130/B30764.1); Flament 2013;
  Snedden & Liu 2010.
- Abstracts or records: Cogné, Humler & Courtillot 2006 (*EPSL* 245, doi:10.1016/j.epsl.2006.03.020); Haq & Al-Qahtani 2005
  (*GeoArabia* 10(2)); Haq & Schutter 2008 (*Science* 322); Kasting & Holm 1992 (*EPSL* 109); Müller, Sdrolias, Gaina, Steinberger
  & Heine 2008 (*Science* 319, doi:10.1126/science.1151540); Pitman 1978 (*GSA Bull.* 89); Schubert & Reymer 1985 (*Nature* 316);
  Worsley, Nance & Moody 1984 (*Mar. Geol.* 58, via Nance's GSA 2012 abstract); Wright, Seton, Williams, Whittaker & Müller 2020
  (*Earth-Sci. Rev.* 103293, the EarthByte page); Wise 1974 (via Schubert & Reymer and Korenaga); Parsons & Sclater 1977 (*JGR* 82,
  via the Wikipedia page "Seafloor depth versus age").

**From memory [M], to verify before use**
- Stein, C.A. & Stein, S. (1992), *Nature* 359, 123–129: GDH1, `d = 2 600 + 365√t` for t < 20 Ma, then `5 651 − 2 473·e^(−0.0278t)`.
- Gurnis, M. (1988), *Nature* 332, 695–699 (supercontinents and mantle convection).
