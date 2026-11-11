# The sea floor's sink: what takes the ocean floor's rock away, sources (ruling B224 Q7, the status file's Q10)

A read-only literature study. Scope (the status file, 2026-11-11 "THE FIRST FILL MEASURED", Q10 (a)): what happens to the
rock laid on the ocean floor over 10⁷–10⁹ yr, which law can remove it on the game's STATIC plate map, what it changes on
the home planet, and where it stops (bodies without plates). The shelf law itself (law 4) is in
`2026-11-10/shelf_deposit_sources.md` (its §3.5 is the start of this study); the accommodation laws are in
`2026-11-10/cover_and_basement_sources.md`. Neither is repeated.

**Marks.** [S] = I read the full text, or the passage quoted (PDF text extracted and searched, noted where so). [2] = an
abstract, a catalogue record, a search snippet of an abstract, or another paper's restatement (named). [A] = my arithmetic,
with its inputs. [M] = from memory, not checked this session. Every Earth number below is a **reading** or a **named
calibration**, never a target (B38).

**Behind walls or unreadable this session:** Parsons 1982 (Wiley 403), Becker et al. 2009 (preprint server refused; their
2009 workshop slides read instead), Coltice et al. 2012 (HAL bot wall), Rowley 2002, Cogné & Humler 2004 and Veizer & Jansen
1985 (no open copy or 403; snippets), Hay, Sloan & Wold 1988 (abstract an image, no numbers), Scholl & von Huene 2007/2009,
Clift et al. 2009, Plank & Langmuir 1998 / Plank 2014 flux tables, Conrad 2013, Wise 1974 and Schubert & Reymer 1985 (through
restatements). **Nothing the recommended law needs is behind them:** it adds no constant; Clift & Vannucchi's accreted
share (read [S]) is the only Earth number an owner's answer may add.

---

## 0. The answer in brief

1. **Earth's ocean-floor sediment is a standing stock.** It rides its plate to a trench: of the ~1.9 km³/yr (solid) that
   reaches the trenches a median 17 % is accreted and ~1.6 km³/yr subducted (Clift & Vannucchi 2004 [S]; [A] from their
   tables, which reproduce Clift 2007's "1.65 AU" [S]). The floor lives ~60–65 Myr on average (Seton et al. 2020: 64.2 Myr
   [2]); the deep-sea record decays exponentially, half-life 30 m.y. (Peters & Husson 2017 [S]; Veizer & Jansen ~40 Ma [2]).
2. **Rock on continental crust is not consumed.** Shallow-marine rock is ~75 % of all surviving sedimentary rock and does not
   decay with age (Peters & Husson [S]). Earth's margins hold 42 % of the ocean's sediment (GlobSed [S]); it returns to land
   only when an ocean closes (the Wilson cycle, which the game lacks).
3. **The law for a static map: Parsons' steady state read as a rate.** Under the triangular area–age law every age is
   consumed alike (Parsons 1982, through Becker 2009 [S, slides]); floor chosen by area then has a mean remaining life of
   `t_m/3` [A], and the laid rock on oceanic crust leaves at **`k = 3/t_m = 3·C₀/(2·A_oc)`** (Little's law). The game
   already computes `t_m` (225 Myr on the home planet). **No new constant** (the plate speed is B40's).
4. **It checks against Earth unfitted [A]:** at `t_m` 180 Myr, mean floor age 60 Myr (measured 64.2), half-area crust age
   53 (Veizer & Jansen ~55), half-mass sediment age 37 (~40); Earth's stock over its trench flux: ~50–70 Myr.
5. **The home planet [A]:** τ = 75 Myr; at the bench's mean supply (5.4–7.3 × 10⁸ km³ over 4.7 Gyr) the standing stock is
   **0.9–1.2 × 10⁷ km³** and its sea rise **9–13 m** (582–803 m with no sink) — **if all the laid rock lies on oceanic
   crust**. Rock on continental crust stays; the bench must read that share first (§5).
6. **No plates, no sink** (`C₀ = 0` ⇒ `k = 0`, no switch) — physically right: Mars' lowlands keep ≥100 m of fill (§4).
7. **The main risk:** if most laid rock sits on drowned continental margins (Earth: 42 %), hundreds of metres of rise remain;
   Earth holds that part with the Wilson cycle and arc growth, which the game has neither of.

---

## 1. What the game holds (grounding only)

| Quantity the sink needs | Where it is | Value on the home planet |
|---|---|---|
| The ridges' production `C₀` and the oceanic crust's area `A_oc` | `belts::belts` (the ridges' opening × `PLATE_SPEED_PER_SHARE_MM_YR`; nodes with crust share < 128) | `C₀` 2.70 km²/yr (Earth 2.7 ± 0.2, Cogné & Humler 2006, read in the belts design), `A_oc` ≈ 3.03 × 10⁸ km² [A: 60 % of 5.05 × 10⁸] |
| Parsons' turnover `t_m = 2·A_oc/C₀` | `BeltReport::t_m_yr`; the bench holds it (`solve_copy.rs` ~2429) | **225 Myr** (`2026-10-04/phase2_census.txt`) |
| The plates' mean speed | `craters::EARTH_MEAN_PLATE_SPEED_MM_YR` = 50 (B40, named Earth calibration) | — |
| Each node's crust share (oceanic ↔ continental) | `Land::crust` (0–255, a cell mean; B61 reads it continuously) | 40 % of the globe continental |
| The boundary kind and distance; a kinematic clock | `Land::kind`, `boundary_m` (trenches: convergent, oceanic side); `craters::plate_clock_yr` (the NEAREST boundary of any kind ÷ the plate's speed) | — |
| The rock law 4 laid, per 8 km node | `Shelf::sed` (sixteenths), bench only | laid net 5.43 / 7.29 × 10⁸ km³ (first fill / every law) |
| The load of laid rock under water | the bench: `(2 400 − 1 030)/2 800` into `pending`, then the rebound | — |
| The running sea | `sea_level_connected_on`, every pass | rose 732 / 782 m (first fill / every law) |
| The tectonic regime | `land::plate_count(R, T_e)`: one plate ⇒ `Kind::None`, no ridge ⇒ `C₀ = 0`, `t_m` stays 0 | home: 14 plates; its moon one |

**The plates do not move.** The first land is drawn once with its boundaries; belts rise over windows; ages are not
tracked. So any sink must be a rate on this map.

---

## 2. Q1: What the literature says happens to ocean-floor sediment

### 2.1 The ocean floor's age and area

- **Parsons' triangle.** The present ocean floor's area per unit age is fitted by `a(τ) ≈ C₀(1 − τ/τ_m)`, `C₀` ~3 km²/yr,
  `τ_m` ~180 Myr (Becker et al. 2009, quoting Parsons 1982 [2]). Becker's slides [S]: "Triangular age distribution may
  indicate – Uniform subduction rate, unlike thermal convection (Parsons, 1982) – Constant seafloor production since 180 Ma
  (Rowley, 2002)". The total area is `C₀·τ_m/2`, hence `t_m = 2A/C₀`, the game's formula.
- **Constant production.** Rowley 2002 inverted the area–age data: production "has not varied significantly since 180 Ma
  from a mean rate of 3.4 km²/yr" [2]. Cogné & Humler 2004: `C₀` 2.85 km²/yr, `t_m` 180.2 Ma [2: a search snippet].
- **Or a snapshot of a changing system.** Becker et al. 2009 [2]: slab-pull subduction (∝ √age) with varying production
  fits "as well as, or better than" the steady triangle (slides [S]: misfit 3 against 4.8). Coltice et al. 2012 [2]:
  convection *with continents* gives Earth's distribution, which varies in time; production once peaked at twice today's.
- **Mean age.** "The mean age of oceanic crust is 64.2 Myr" (Seton et al. 2020 [2]). [A] Earth's oceanic crust ≈ 3.16 ×
  10⁸ km² (GlobSed's ocean less its continental margins, §2.3); with `C₀` 3.4 / 3.0 / 2.7 km²/yr, `t_m` = 186 / 211 /
  234 Myr and the triangle's mean age `t_m/3` = 62 / 70 / 78 Myr.
- **What the triangle implies for a piece of floor** [A]. If every age is consumed alike (`C₀/t_m` of area per unit age
  per year), a parcel born at a ridge survives to age `t` with probability `1 − t/t_m`, so its lifetime is uniform on
  `[0, t_m]` and the hazard at age `t` is `1/(t_m − t)` (the oldest floor goes first). A parcel chosen **by area** today has
  a remaining life `R` with `P(R > r) = (1 − r/t_m)²`, mean `t_m/3`. Half the area is younger than `0.293·t_m`, and under a
  steady rain half the standing sediment is younger than `0.206·t_m`. For `t_m` 180 Myr: 53 Myr and 37 Myr, against
  Veizer & Jansen's "oceanic crust ~55 Ma" and "oceanic sediments ~40 Ma" half-mass ages (1985 [2]). These are checks,
  not fits.

### 2.2 The fate at the trench: subduction against accretion

Clift & Vannucchi 2004 [S, full text; Tables 1–2 extracted]:
- Erosion is "favored … where convergence rates exceed 6 ± 0.1 cm yr⁻¹ and where the sedimentary cover is <1 km";
  accretion at slow convergence and/or trench sediment >1 km; "57% of the global active margins seem to be of the erosive
  type."
- "Only 7–37% of the sediment reaching the trenches appears to be added to the accretionary complexes, with the bulk
  subducted to depth … Globally, the median proportion … accreted from the subducting plate is only 17%, with the remainder
  being subducted at least 50 km below the forearc wedge." "Even at the accretionary margins, typically 83% of the
  incoming sedimentary pile is subducted."
- After von Huene & Scholl 1991 [2, as Clift & Vannucchi restate it]: "even in accretionary active margins 70% of the
  sediment column is likely subducted to great depths below the forearc"; nonaccretionary margins span 19 000 km.
- The delivered rate is `v_⊥ · h_s · (1 − φ)` per km of trench (South Chile: 20 km/Myr × 3.2 km × 0.67 = 43 km³/Myr/km,
  as tabulated) [A]. **Summed over their 32 margins [A]:** accretionary 17 300 km deliver 1.46 km³/yr and accrete 0.28
  (19 %); erosive 22 925 km (57 % of the length) deliver 0.45; in all **1.90 km³/yr delivered, 1.62 subducted, 15 %
  accreted**. Clift 2007 [S, Goldschmidt abstract]: "around 3.0 Armstrong Units (1 AU = 1 km³/yr), of which 1.65 AU
  comprises subducted sediments, with 1.33 AU of eroded forearc crust".
- **Where it goes:** "isotopic evidence from oceanic arc systems typically shows that much of the arc volcanic output is
  derived by melting of the upper mantle wedge … continental materials entering the subduction zone are prone to deeper
  subduction, with possible recycling into mantle plumes or mid-ocean ridges" (Clift & Vannucchi [S]).
- Plank & Langmuir 1998's global subducting sediment (GLOSS) flux was not reached [2].

### 2.3 The standing stock today (Straume et al. 2019, GlobSed [S, accepted manuscript §2.5 and Table 3])

| Domain | Volume (bulk) | Area | Mean thickness |
|---|---|---|---|
| All oceans | ~3.37 × 10⁸ km³ | ~3.63 × 10⁸ km² | 927 m |
| Continental margins (landward of the COB) | ~1.43 × 10⁸ km³ | ~4.69 × 10⁷ km² | 3 044 m |
| Oceanic crust within 200 km of the COB | ~7.6 × 10⁷ km³ (22.5 %) | — | — |
| Deep ocean (oceanic crust > 200 km from the COB) | ~1.13 × 10⁸ km³ | ~2.79 × 10⁸ km² | 404 m |

- "the continental shelves and the adjacent oceanic crust (here within 200 km from the COB), contains ~66.5 % of the ocean
  sediments while only representing ~23.1 % of the oceanic area" [S].
- [A] On oceanic crust: 1.89 × 10⁸ km³ bulk, 56 % of the ocean's sediment. With a column porosity of 30–50 % [M] that is
  0.95–1.32 × 10⁸ km³ of solid rock; over the 1.90 km³/yr reaching the trenches, a **residence of 50–70 Myr**, against the
  floor's mean age 64.2 Myr. Little's law holds on Earth within the porosity's uncertainty — a reading.

### 2.4 The sedimentary record's decay by setting

- Peters & Husson 2017 [S, full text]: "Exponential decrease in surviving quantity with increasing age is a basic
  prediction of any model in which sediments, once deposited, are subjected to a continuous random probability of
  destruction" (after Gregor 1968, Garrels & Mackenzie 1969 [2, as restated]). Deep-sea sediment on oceanic crust: "an
  exponential fit provides a good description of the data (y = 0.84e^–0.023t; R² = 0.86 …) and suggests a half-life of 30
  m.y." It declines "because ~3.4 km² of seafloor of all ages is consumed at subduction zones per year and an equivalent
  amount is formed at mid-ocean ridges (Rowley, 2002)". Non-marine: half-life 99 m.y. **Shallow marine on continental
  crust: "no exponential decrease"; it is "~75% of the total volume of sedimentary rock on the continents"**, and its
  quantity follows the supercontinent cycle and continental flooding, not destruction.
- Veizer & Jansen 1985 [2: the abstract through a search snippet]: "Each tectonic realm is characterized by a specific
  lifespan, which is an inverse function of its recycling rate"; half-area or half-mass ages: active-margin basins ~30 Ma,
  oceanic sediments ~40 Ma, oceanic crust ~55 Ma, passive-margin basins ~80 Ma, immature orogenic belts ~100 Ma, mature
  belts and platforms ~380 Ma.
- Hay, Sloan & Wold 1988 [2]: sediment subduction from the floor's mass/age distribution; numbers not reached.

### 2.5 Is Earth's sea level in steady state because of this?

In part: the freeboard balances four budgets, and sediment subduction is one term of one of them.
- **The continents' volume.** "because of the generally constant degree of continental freeboard … the continental crust
  must … be growing slowly"; the basins deepen as the heat flow falls, so the crust grows ~0.9 km³/yr to keep pace
  (Schubert & Reymer 1985, as Clift & Vannucchi restate it [S]; Wise 1974 [2]). Arcs must make ≥ 90 km³/Myr per km of
  margin "just to maintain the current crustal volume" (Clift & Vannucchi [S]); additions 2.7 AU against recycling
  ~2.5–3.2 AU (Scholl & von Huene 2009 [2]).
- **The water's volume.** "present-day ingassing is probably at least sufficient to balance the outgassing rate", which may
  explain a freeboard "approximately constant since the Archean" (Kasting & Holm 1992 [2]).
- **The basins' volume:** the mean seafloor age and the sediment fill; the freeboard has stayed within ~200 m through the
  Phanerozoic (Korenaga et al. 2017, read in `2026-10-02/belts_and_time_design.md`).
- **The sediment term is bounded only by subduction.** [A] At 1.9 km³/yr, 4 Gyr without a sink would lay 7.6 × 10⁹ km³,
  ~24 km over the oceanic crust; the standing ~10⁸ km³ exists because the floor is renewed every ~10⁸ yr.

---

## 3. Q2: Which law on a static map

### 3.1 The candidates

| | Law | Formula | Reads | Calibration | On a static map |
|---|---|---|---|---|---|
| (a) | **Parsons' steady consumption, as a rate** | `∂s/∂t = q − k·φ_oc·s`, `k = 3/t_m = 3C₀/(2A_oc)` | `t_m` (`C₀`, `A_oc`), the crust share `φ_oc` | none new (the plate speed, B40) | **works**: a stationary statistical answer for a stationary map |
| (a′) | the same with the exact cohort kernel | each pass's laid rock survives `(1 − r/t_m)²` | as (a) | none | exact for the triangle; needs per-cohort memory |
| (b) | the trench flux | `F = h_s·(1 − φ)·v_⊥·L·(1 − f_acc)` | trench nodes, `v_n`, the laid rock there | `f_acc` 17 % (Clift & Vannucchi, named Earth) | removes only what diffuses into a trench; the abyssal plain's rock stays — **the stock grows with the supply** |
| (c) | the conveyor (laid rock advected with the plate, out at the trench) | `∂s/∂t + ∇·(s·v_plate) = q`, outflow × `(1 − f_acc)` | the plates' drift per node | `f_acc` | moves the oceanic part while the continents on the same plate stand still: a passive margin's rock would be pulled off its own continent. Inconsistent with the game's frame |
| (d) | the per-node clock | `k_node = v_plate / d_boundary` (`plate_clock_yr`) | `boundary_m`, drift | none new | the game's own kinematic construction, not a published law; it reads the nearest boundary of ANY kind (a ridge too) |

### 3.2 Why (a)

- **It is the published law at the scale the map holds.** Parsons' relation states the steady state's statistics, not where
  any plate is; the game's map is a stationary picture. On Earth the triangle checks out on all four readings of §2 [A].
- **Its rate is the mean residence.** [A] A uniform rain `r` on the triangle holds `∫ r·τ·a(τ)dτ = r·C₀·t_m²/6`; the
  consumption takes `∫ (C₀/t_m)·r·τ dτ = r·C₀·t_m/2` a year, so the stock leaves at `3/t_m`. The consumed floor is older
  (`t_m/2`) than the mean floor (`t_m/3`), so `k` is not the area-renewal rate `C₀/A = 2/t_m`.
- **The exponential has a record behind it** (Peters & Husson [S]; Veizer & Jansen [2]). It has (a′)'s mean, hence the same
  steady stock; only the transient differs (half-lives 42 against 53 Myr at Earth's `t_m` [A]).
- **It reads the body's own facts** (the ridges' length and opening, the oceanic area, each node's crust share) **and needs
  no switch**: `C₀ = 0` gives `k = 0`; `φ_oc = 0` keeps the rock, as the shallow-marine record says.
- **Non-uniform delivery.** Rock landing on floor of mean age `ā` stays `(t_m − ā)/2` [A]. The static map knows no ages, so
  the area mean is its only lawful reading; it averages over the passive margins' old floor (Earth: 40 % of the oceanic
  crust's sediment lies within 200 km of a continent, GlobSed [S]).

### 3.3 The subducted and the accreted share

- Earth: a median 17 % (7–37 %) of the sediment reaching a trench is accreted (Clift & Vannucchi [S]); 15 % of all the
  sediment delivered [A]. Accreted rock joins the overriding plate as continental rock (forearc wedges, later belts).
- (a) removes rock over the whole floor, not at a trench, so the accreted share has no place without a floor-to-trench
  mapping, and left in place it accumulates without bound ([A] 17 % of 7.29 × 10⁸ km³ under the sea is ~135 m of sea).
  The first bench removes all of it (`f_acc = 0`); the share is an owner's question (Q2).

### 3.4 Where the removed rock goes

To the mantle: it leaves the surface's rock budget on its own ledger line and unloads the plate it loaded. Arc output is
mostly the mantle wedge's own melt (Clift & Vannucchi [S]); the game's arcs and Andean wedges are kinematic profiles
(`land::uplift_m`, `belts.rs`) fed by no mass, so nothing double counts. A future arc-growth law would read the sink's flux.

---

## 4. Q3: Bodies without plate tectonics

- **The law's own answer: no sink.** A one-plate body (`plate_count` = 1, `Kind::None`) has no ridge: `C₀ = 0` (`t_m_yr`
  stays 0) and `k = 3C₀/(2A_oc)` = 0, with no switch. A sea over continental crust only (`φ_oc = 0`) also keeps its rock.
- **Physical? Yes.** Without subduction nothing carries surface rock down: a stagnant lid buries and heats its rock inside
  the lid (Foley & Smye 2018 [2: press]); a heat-pipe body buries its surface under lava (Moore & Webb 2013 [M]). Mars'
  northern lowlands keep their fill since the Hesperian [M]: the Vastitas Borealis Formation, "at least 100 m" of sediment
  over ridged plains (Kreslavsky & Head 2002 [2]), ~4 × 10⁶ km³ (Boyce et al. 2005 [2]).
- **So a wet stagnant-lid body fills its basins and levels toward a water world** while erosion runs and nothing renews its
  relief. The drowned wet moon (3 × 10⁶ km³ of water against 6.8 × 10⁶ km³ of rock to its seas) does so by law if it has one
  plate. It lacks relief renewal (volcanism) and a water sink (ingassing needs subduction, Kasting & Holm [2]), not a rock
  sink (Q5). The regime is read, not declared: the plate law decides the plates, the sink reads `C₀`.

---

## 5. Q4: What it would change on the home planet

**Inputs.** The laid rock over the history: 5.43 × 10⁸ km³ (first fill) and 7.29 × 10⁸ km³ (every law). Mean supply over
4.7 Gyr: 0.116 and 0.155 km³/yr. `t_m` 225 Myr. Ocean 3.6–3.7 × 10⁸ km². A thickness `d` laid under water sinks the floor by
`d·(ρs − ρw)/(ρm − ρw)` = 0.6035·d (2 400 / 1 030 / 3 300), so the floor, and with it the sea, rises by **0.3965·d** (the water
column keeps its depth). The no-sink check [A]: 7.29 × 10⁸ km³ gives 781–803 m, against the 782 m measured.

**Standing stock `V ≈ S̄·τ` and the sea rise that remains [A], if all of it lies on oceanic crust (φ_oc = 1):**

| τ | reading of `t_m` | Stock (5.43 / 7.29 × 10⁸ supplied) | Share of supply | Rock over the ocean | Sea rise |
|---|---|---|---|---|---|
| **75 Myr** | **`t_m/3`, the mean residence (recommended)** | 0.87 / 1.16 × 10⁷ km³ | 1.6 % | 23–32 m | **9–13 m** |
| 112.5 Myr | `t_m/2`, the area's renewal time | 1.30 / 1.74 × 10⁷ km³ | 2.4 % | 35–49 m | 14–19 m |
| 225 Myr | `t_m`, the oldest floor | 2.60 / 3.49 × 10⁷ km³ | 4.8 % | 70–97 m | 28–38 m |
| none | today's bench | 5.43 / 7.29 × 10⁸ km³ | 100 % | 1.47–2.03 km | 582–803 m (measured 732 / 782) |

**Three corrections the bench must read, not assume:**
1. **The oceanic share of the laid rock (`φ_oc`).** Rock on continental crust stays. ~14–18 % of the globe is drowned
   continental crust [A: 40 % continental less 22–26 % land]; 31.6–34.8 % of the laid rock lies within 200 m of the sea's
   level (the status file); Earth's reading is 56 % on oceanic crust (GlobSed [S]). **The remaining rise is roughly
   `(1 − φ_oc)·582–803 m + φ_oc·9–13 m`** — ~260–360 m at Earth's share. The continental part is bounded by the room over
   the drowned continents (once filled, the rest bypasses to the oceanic floor); the bench prints `Σ (sea − z)·a` there.
2. **The supply's history.** `V ≈ S̄·τ` holds for a steady supply. The stock follows the supply of the last ~3τ (~225 Myr):
   it scales with `S_recent/S̄`. The belts' windows end at the present (`start_yr = age − window`), so the late supply may
   be above the mean. The bench should print the rock to the sea per pass.
3. **The accreted share** (§3.3): if kept, up to ~135 m more.

**Against Earth's readings [A] (never targets).** The home planet's mean supply (0.12–0.16 km³/yr) is ~1/12–1/16 of
Earth's trench delivery (1.9 km³/yr) and ~1/50–1/65 of Earth's pre-dam rivers (~7.5 km³/yr solid, the shelf study §3.1);
its stock (~10⁷ km³) ~1/10 of Earth's solid stock on oceanic crust (~1.0–1.3 × 10⁸ km³). The residence is the same order
(75 Myr against ~50–70): the gap is the supply, not the sink.

---

## 6. Q5: Risks

1. **The freeboard law (double counting).** Wise's law balances the FIRST land at Earth's land share, which already holds
   Earth's own sediment; the sink acts only on rock laid during the solve, so they do not overlap today. They would if
   Q10 (c), "the freeboard at the present", were built for the same rock. The sink is the oceanic part's law; the freeboard
   at the present, if ever, the continental part's only.
2. **The continental part is the bigger unknown** (§5 item 1). Earth returns it to land when an ocean closes (passive-margin
   basins ~80 Ma, Veizer & Jansen [2]) and holds the continents' volume with arcs (§2.5). The game's belts take in crust,
   not laid rock, and no arc is made from a mass. The sink must not be stretched to it.
3. **The shelf solve.** Only laid rock moves; the covered set is found by rounds (27 a pass, 83 passes at the bound). The
   sink lowers `sed` over the whole floor and changes that set. Book the removal on its own ledger line (B54/B56), and never
   let a block "borrow" rock the sink took.
4. **The convergence gate.** A pass is up to 25 Myr against τ 75 Myr: an explicit step would be 33 % off, so use the exact
   factor `exp(−k·φ_oc·Δt)`. The split with the shelf's diffusion has an O(Δt/τ) error for B39/B47's gate (414/828 and
   twins); if it fails, the removal becomes a reaction term inside the shelf's implicit solve.
5. **The load.** Removed rock unloads the plate exactly as it loaded it (`(ρs − ρw)/ρc` into `pending`, reversed).
6. **The trench fill.** Under (a) rock that diffuses into a trench stays ~τ (on Earth it goes down in ~0.2 Myr: 8.2 km at
   50 mm/yr [A]); (b)'s fast removal there would double count the trenches' share of Parsons' consumption. Read it first.
7. **The calibration chain.** τ ∝ 1/C₀ ∝ 1/(B40's plate speed), a constant already named and checked (the belts design).

---

## Recommended law for the bench

**THE SEA FLOOR'S LAID ROCK ON OCEANIC CRUST IS CONSUMED WITH ITS FLOOR, AT PARSONS' STEADY RATE** (Parsons 1982; the
destruction uniform over ages, Becker et al. 2009 [S, slides]; the exponential record of deep-sea sediment, Peters & Husson
2017 [S]; the realm's lifespan as its recycling rate, Veizer & Jansen 1985 [2]):

`s_k ← s_k · exp(−k · φ_oc,k · Δt)`, once a pass, after law 4 lays and spreads, with
`k = 3·C₀ / (2·A_oc) = 3 / t_m`, `φ_oc,k = (255 − crust_k)/255`.

- `s_k`: the rock law 4 laid on node `k` (`Shelf::sed`), never the first land's basement.
- `C₀`, `A_oc`, `t_m`: the belts' law's own (`BeltReport::t_m_yr`). On the home planet `t_m` 225 Myr, τ 75 Myr.
- The removed rock goes to the mantle: booked as "rock to the mantle", unloading the plate at `(ρs − ρw)/ρc`, the remainder
  under a sixteenth carried as the deposit carries it. **No new constant**; `f_acc = 0` first (Q2); no switch.

**On the bench, home planet first (one planet solve at a time), with the "every law" set.** Read: the stock on oceanic
and continental crust (`φ_oc`), the room over the drowned continents, the rock to the sea per pass, the sea's rise, the
trench fill, the land share and base-rock maps, the ledger closed, B39/B47's gate with twins; then the wet moon (no change
if one plate) and a dry body (nothing). Earth checks (readings): `t_m/3` against 64.2 Myr, `0.206·t_m` against ~40 Ma.

---

## Open questions for the owner

1. **Build law (a) on the bench?** Recommendation: yes, as above; it reads only what the world holds and answers Q10 (a).
2. **The accreted share.** (a) remove all (recommended first: on a static map it has no lawful place without a
   floor-to-trench mapping); (b) remove 83 % and lay 17 % on the consuming trench's inner wall (Clift & Vannucchi's median,
   a named Earth calibration; needs the mapping); (c) keep 17 % in place (refused: it accumulates without bound).
3. **A fast sink at the trench nodes ((b) as a boundary)?** Recommendation: no (double counts); read the trench fill first.
4. **The rock on drowned continental crust** (likely most of what remains). (a) measure `φ_oc` and the room first
   (recommended); then (b) accept the rise as this world's answer without a Wilson cycle; (c) research a law feeding a
   margin's laid rock into the belts' influx when its plate collides; (d) the freeboard at the present for that part only.
5. **Wet stagnant-lid bodies.** Recommendation: accept that they fill and level by law (Mars' fill is the reading); what
   they lack is relief renewal (volcanism), a separate law, not a sink.
6. **The kernel.** The exponential at the mean residence (recommended: one multiply a node a pass, the same steady stock),
   or the triangle's exact survival `(1 − r/t_m)²` (per-pass cohorts per node) only if a transient reading needs it.
7. **The removed rock's return as arc crust.** Register, not now: Earth's arcs add about what subduction and erosion take
   (Clift & Vannucchi [S]; Scholl & von Huene [2]). A future arc-growth law would read the sink's flux; building it now
   with the sink would be a second change at once.
8. **SL6.** Nothing new crosses: the result is the rows' heights. Server-side solve state only.

---

## Sources

**Read at source [S]**
- Becker, T.W. et al. (2009). *Seafloor age and the evolution of plate tectonic heat transport* (slides, 11th International
  Workshop on Modeling of Mantle Convection and Lithospheric Dynamics, 30 June 2009).
- Clift, P.D. (2007). Tectonic subduction erosion, arc magmatism and the maintenance of the continental crust. Goldschmidt
  Conference Abstracts 2007, A179.
- Clift, P. & Vannucchi, P. (2004). Controls on tectonic accretion versus erosion in subduction zones: implications for
  the origin and recycling of the continental crust. *Rev. Geophys.* 42, RG2001. doi:10.1029/2003RG000127 (full text).
- Peters, S.E. & Husson, J.M. (2017). Sediment cycling on continental and oceanic crust. *Geology* 45(4).
  doi:10.1130/G38861.1 (author reprint).
- Straume, E.O., Gaina, C., Medvedev, S. et al. (2019). GlobSed: updated total sediment thickness in the world's oceans.
  *G³* 20, 1756–1772. doi:10.1029/2018GC008115 (accepted manuscript, §2.5 and Table 3).
- The game: `crates/terrain/src/belts.rs`, `land.rs`, `craters.rs`, `crates/bins/src/solve_copy.rs`;
  `docs/investigation/2026-10-04/phase2_census.txt`; `2026-10-02/belts_and_time_design.md`; the status file (2026-11-11).

**Abstract, record or restatement [2]**
- Becker, T.W., Conrad, C.P., Buffett, B. & Müller, R.D. (2009). *EPSL* 278, 233–242 (abstract; quoting Parsons 1982).
- Boyce, J.M. et al. (2005), *JGR* 110 (search summary); Kreslavsky, M.A. & Head, J.W. (2002), *JGR* 107 (abstract).
- Cogné, J.-P. & Humler, E. (2004), *EPSL* 227 (search snippet); (2006), *G³* 7 (read in the belts design).
- Coltice, N., Rolf, T., Tackley, P.J. & Labrosse, S. (2012). *Science* 336, 335–338. doi:10.1126/science.1219120.
- Foley, B.J. & Smye, A.J. (2018). *Astrobiology* 18(7). doi:10.1089/ast.2017.1695 (press coverage).
- Gregor (1968, 1970); Garrels & Mackenzie (1969, 1971) (as restated by Peters & Husson 2017).
- Hay, W.W., Sloan, J.L. II & Wold, C.N. (1988). *JGR* 93(B12), 14933–14940. doi:10.1029/JB093iB12p14933 (record).
- Kasting, J.F. & Holm, N.G. (1992). *EPSL* 109, 507–515 (Penn State record).
- Korenaga, J., Planavsky, N.J. & Evans, D.A.D. (2017). *Phil. Trans. R. Soc. A* 375 (read in the belts design).
- Parsons, B. (1982). *JGR* 87(B1), 289–302. doi:10.1029/JB087iB01p00289 (through Becker et al. 2009).
- Plank, T. & Langmuir, C.H. (1998). *Chem. Geol.* 145, 325–394; Plank, T. (2014), *Treatise on Geochemistry* 4.17 (records).
- Rowley, D.B. (2002). *GSA Bull.* 114(8), 927–933 (abstract).
- Scholl, D.W. & von Huene, R. (2007), GSA Memoir 200; (2009), *Geol. Soc. Spec. Publ.* 318 (USGS record; belts design).
- Schubert, G. & Reymer, A.P.S. (1985). *Nature* 316, 336–339 (as restated by Clift & Vannucchi 2004).
- Seton, M., Müller, R.D., Zahirovic, S. et al. (2020). *G³* 21 (abstract).
- Veizer, J. & Jansen, S.L. (1985). *J. Geol.* 93(6), 625–643. doi:10.1086/628992 (abstract through a search snippet).
- von Huene, R. & Scholl, D.W. (1991). *Rev. Geophys.* 29, 279–316 (as restated by Clift & Vannucchi 2004).
- Wise, D.U. (1974). In Burk & Drake (eds), *The Geology of Continental Margins*, 45–58 (through Schubert & Reymer).

**From memory [M], to verify before use**
- Moore, W.B. & Webb, A.A.G. (2013). Heat-pipe Earth. *Nature* 501, 501–505.
- The ocean sediment column's mean porosity, 30–50 % (used only in the residence check, §2.3).
