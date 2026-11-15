# Carbonate production on the sea floor: the published laws, sources (ruling B232 Q6)

A read-only study, 2026-11-11, beside slice S0 of the world move (`world_move_outcrop_design.md` §2.2: "no carbonate
production" is a named interim). Nothing was built or run. The question: which published law can lay limestone per 8 km sea
node per pass in the solve copy (`crates/bins/src/solve_copy.rs`), beside law 4's clastic rock, on any body.

**Marks.** [S] read at source this session (full text, or the passage named); [2] an abstract, a catalogue record, a course
handout or another source's restatement (named); [M] from memory, not checked; [A] my arithmetic; ESTIMATE not measured.
Every Earth number is a READING or a NAMED calibration, never a target (B38).

## 0. The answer in brief

1. **The law exists for the tropical factory only:** Bosscher & Schlager 1992 (BS92), `G(z) = G_m·tanh(I₀·e^(−kz)/I_k)` for
   `z ≥ 0` and nought above the sea [2: the ranges as CarboKitten's docs quote BS92; S: the form in Hidding et al. 2026].
   G_m 10–15 mm/yr; k 0.04–0.16 m⁻¹; I₀ 2 000–2 250 µE/m²/s (tropical midday); I_k 50–450 µE/m²/s. BS92 fitted it to Alacran
   Reef, two Great Barrier Reef reefs and St Croix [2: abstract]. **The per-reef fits are unread** (Wiley paywall).
2. **At the solve's pass length the law is a KEEP-UP law.** A pass is 0.25–12.5 Myr. G_m·Δt (2.5–190 km) far exceeds any room
   the solve makes, so a node shallower than its keep-up depth fills to the sea's level within the pass. Deeper, it gets
   `∫G dt`. The keep-up depth is **48–250 m** across the quoted constants (83 m mid-range) [A, §2.2]. **The constants decide
   how much of a shelf becomes a platform.**
3. **The rate cannot be an export flux.** Rates measured over 10³ yr overstate the 10⁷ yr record about 100-fold (Schlager
   1999 [2]). Using that scaling as a rate makes the deposit grow as √Δt: halving the step adds 41 %, which fails B39/B47 by
   construction [A, §2.3]. Laying only the room (item 2) avoids it.
4. **The temperature window is a published threshold set** (Laugié et al. 2019 [S]). The tropical (T) factory needs a yearly
   minimum SST of at least 18 °C and a summer SST of 24–30.5 °C. The cool-water (C) factory runs at 0–28 °C, at 20–30 % of T's
   growth potential (Schlager 2003 [2]). C and the microbial M factory have **no production–depth law**.
5. **The home planet is probably C-only, so no reefs.** Its annual air is 286–292 K (13–19 °C) from pole to pole (B148
   [S, repo]). Its coasts at the lit stand reach 16.6 °C at the warmest (status file, 2026-11-09). This is UNMEASURED
   globally; S0 can map it from the stored climate in minutes (Q1).
6. **No published law suppresses carbonate by the rivers' mud.** Laugié's terrigenous mask is hand-mapped from imagery, with
   no threshold [S]. Kaufman et al. 1991 halved production by hand [S]. A lawful chain (turbidity → the light law's own `k`)
   has its constants unread (§4).
7. **Life.** The factories are biological. Abiotic and microbial carbonate need the sea's saturation state, which the game
   does not hold. The life word (B178 Q1) is ruled but not built (§5).
8. **Into the copy:** a hook after law 4; a parallel laid-rock array the sink also takes; the column's spare 8th setting
   value `carbonate`, its share the carbonate fraction. No new bytes. ESTIMATE ~10 s on a 130-min solve (§7).

## 1. What the solve holds

| Need | Where | State |
|---|---|---|
| Sea temperature by season | `seasons::chain::SeasonState::last_season_air[s].t_k`: 16 seasons (`SEASONS_SHIFT` 4) per climate cell (`CLIMATE_ROWS` 90). The copy holds it in `CopyClimate.seasons`; it runs every 8th pass (`SEASONS_EVERY`) | [S, repo]. One temperature a cell (North, Short & Mengel's land–sea structure), so a coastal cell mixes land and sea; the two-layer split is parked (B173) |
| Surface light by season | `SeasonAir::sunlit_w_m2` (absorbed shortwave, the season's mean, not midday) | [S, repo] |
| Water depth | `sea_z − z` on `ocean` nodes; the running sea every pass | [S, repo]. The 8 km node's MEAN depth hides the shallow part where `G` concentrates (G is nonlinear in z) |
| Clastic rock laid; room made | law 4's `Shelf::sed`, the mouths' book; sag, margins, foredeep, rebound, the sea's rise | bench |
| Life | ruled (B178 Q1: none / microbial crusts / land plants), no code. The cover's interim gives no life to the desert world (no sea) or the moon (no air) (status, 2026-11-08) | not built |
| Ocean chemistry (Ω, alkalinity) | none | — |

## 2. (1) The light-limited production: BS92

### 2.1 The law and its constants
- **Form and domain.** `G(z) = G_m·tanh(I₀·e^(−kz)/I_k)`. CarboKitten states the domain as `P(w) = 0 for w < 0` [S]: no marine
  production above the sea. That is the law's domain, not a clamp.
- **The constants, as BS92 quotes them** [2: CarboKitten docs]: G_m 10–15 mm/yr (Macintyre 1977, Adey 1978, Davies 1983);
  k 0.04–0.16 m⁻¹ for oceanic waters (Jerlov 1976); I₀ 2 000–2 250 µE/m²/s; I_k 50–450 µE/m²/s (Chalker 1981; Wyman et
  al. 1987). CarboKitten's own defaults (I₀ 400 W/m² ≈ 2 000 µE; g_m 5 mm/yr) name no body [S].
- **The light window, a reading:** ~45 m at the Great Barrier Reef, the Bahamas and Barbados; nearly 100 m at Belize and
  Jamaica; 140 m at Pacific atolls (Schlager 2005 p. 16, via Reijmer 2021 [S]). Laugié assigns 0–100 m to photozoan
  platforms [S].
- **Another body** [A, a proposal]. I₀ scales by the node's own sunlit shortwave against Earth's tropics, read from the SAME
  chain on Earth's words (the Earth-words aquaplanet bench): Earth as the measuring stick of a ratio. The PAR share by the
  star's spectrum follows Kiang et al. 2007 (the leaf's law). `k` belongs to the water and its particles (§4).

### 2.2 At the pass scale: keep-up and its depth [A]
- **The keep-up depth.** The floor follows `dz/dt = s − G(z)` (s the subsidence); it keeps up where `G(z) > s`, so
  `z_k = (1/k)·ln[(I₀/I_k)/atanh(s/G_m)]`. With G_m 10 mm/yr and a sag of 20 m/Myr (s/G_m = 0.002):
  clear water (I₀/I_k 45, k 0.04) **250 m**; mid-range (8, 0.10) **83 m**; turbid (4.4, 0.16) **48 m**.
- **The fill time.** At 50 m (mid-range) G = 0.54 mm/yr, so the room fills in under 0.1 Myr, inside the shortest pass.
- **Per node per pass:** fill to `sea_z` where the time to aggrade, `∫dz/G(z)`, fits in Δt; otherwise rise by the depth the
  integral reaches. That is a ~32-step quadrature in fixed-order `Gf` (`1/tanh(a·e^(−kz))` has no closed integral).
- **Two feedbacks, both laws, both readings.** The rebound under the laid rock (B224 Q6's 2 400 kg/m³) sinks the floor
  again (Airy alone: 1/(1 − 0.60) = 2.5 × the first room). The fixed water volume raises the sea by the shelf share per
  metre filled (Earth's shelves 8.9 % of the ocean, shelf study §5).

### 2.3 Why the rate is not a flux at this scale
- **The scaling.** Schlager 1999 (*Geology* 27, 183 [2: abstract via a reference database]): "In the time range of
  10⁻¹–10⁸ yr, sedimentation rates change roughly proportionally to the inverse of the square root of time … a growth of
  10⁴ µm/yr sustained over 10³ yr … translates into 10² µm/yr sustained over 10⁷ yr".
- **The growth potentials:** 200–300 m/Myr over 1 Myr and 75–150 over 10 Myr (Schlager & Simo 2000, AAPG abstract [2]);
  a maximum of ~200 m/Myr in Phanerozoic platforms (Bosscher & Schlager 1993, *J. Geol.* 101, 345 [2: catalogue abstract]).
  At the solve's pass lengths that is 632 m/Myr at 250 kyr and 89 m/Myr at 12.5 Myr [A].
- **As a per-pass rate it fails the gate.** It lays `R(Δt)·Δt ∝ √Δt` a pass, so splitting a span into N passes lays √N
  times more: +41 % when the step halves, against B47's 10 % [A]. Under BS92's instantaneous rate with only the room laid,
  the result does not depend on Δt where the fill completes; the gate measures the deep fringe.
- **What it costs:** EXPORT (highstand shedding: Droxler & Schlager 1985; Schlager et al. 1994, via Reijmer [S]) has no
  pass-scale law here (§6).

## 3. (2) The temperature window: the factories

- **Schlager 2003** (*Int. J. Earth Sci.* 92, 445 [2: abstract snippets; the course handout after Schlager 2005]). T is
  "biotically controlled precipitation by autotrophs", C "by heterotrophs", M "biotically induced". Growth potential: M
  80–90 % and C 20–30 % of T's.
- **The factories' shapes** (Reijmer 2021, *Sedimentology* 68, 1729 [S]). T's production "declines sharply with depth
  (Bosscher & Schlager, 1992)", restricted to 30° N–30° S "or the 18°C winter isotherm". C is "independent of light, lower than
  for the T-factory but over a wider depth range", leans on nutrients, and its sediment behaves like siliciclastics ("flushed
  and bypassed offshore"). M is "nutrient-dependent and to some extent temperature and light-independent". **No equation for C
  or M.** Table 2: tropical mean SST > 23 °C, 10–1 000+ cm/kyr, rims < 0.5 m/km; New Zealand's cool shelves 13–19 °C,
  1–15 cm/kyr "often relict", ramps 0.25–2 m/km. T and M lithify early and build relief; C cannot (course handout [2]).
- **The thresholds** (Laugié et al. 2019, *Sci. Rep.* 9, 16432 [S: PMC; `2026-11-09/shore_kinds_sources.md` §2a]):
  photozoan-T a yearly minimum SST ≥ 18 °C, a summer SST ≥ 24 °C, at most 30.5 °C, SSS 30–40 psu; heterozoan-C 0–28 °C ("no
  specific SST values could be determined"); depth classes 0–100 m (T) and 0–200 m (heterozoan); productivity as phytoplankton
  absorption at 443 nm (not held). Kleypas et al. 1999 [2]: 16.0–34.4 °C, Ω_arag ≥ 3.28. Carannante et al. 1988 [2: handout]:
  terrigenous or fresh-water input switches T to C.
- **A continuous temperature law exists only for one coral.** Lough & Barnes 2000 [2: through McNeil et al. 2004] give
  Porites calcification `= 0.33·SST − 7.07` g/cm²/yr (554 colonies on 44 reefs, R² ≈ 0.8). It is a colony's law, not a
  reef's accumulation, and its zero (21.4 °C) lies outside its data. Not recommended as the gate.
- **What the climate gives:** each node's cell's 16-season minimum and maximum `t_k` over its sea share, read against Laugié's
  words. That is Earth's biota as the STATED model on every body whose life allows it, as B176 Q2 did for plants.
- **Other bodies.** A hot world has no T over 30.5 °C and no observed C over 28 °C; both are Earth's envelope, not proven
  limits. A cold world has C down to 0 °C ("prolific at ice-fronts", James 1997 [2]). The solve has no sea-ice law (the
  balance's ice term is an albedo law).

## 4. (3) The clastic supply's suppression

- **Laugié 2019 [S]:** "High terrigenous" masks every factory and "Low terrigenous" every factory but heterozoan-C. The mask
  was mapped from Google Earth imagery and river and basin maps, and "could not be quantified". **Not a law.**
- **Kaufman et al. 1991 [S: KGS HTML].** Production is a depth STEP function after Gildner & Cisne 1989: 20 / 75 / 50 /
  20 cm/kyr over 0–5 / 5–10 / 10–25 / 25–50 m. It is "suppressed" by hand in the mixed run (halved over x = 20–59 km), enters
  the depth-dependent diffusion as a source, and its `C₀` is lowered "arbitrarily" to mimic cementation. The coupling is a
  precedent for §7; the numbers are knobs.
- **Qualitative only.** Reijmer [S] (Perry 2003, 2005; Safaga Bay): turbidity and a mobile sandy substrate restrict the reefs.
  CarboCAT's mixed rule (Masiero et al.; Antonatos 2019 thesis) is unread: the files refused the fetch.
- **The lawful chain, to research (not ready):** the mouth's mean concentration `C₀ = Q_s/Q_w` (the solve holds both) → the
  plume's offshore decay `C(x) = C₀·e^(−λx/u)` (Syvitski et al. 1988 [M]) → Beer–Lambert's `k = k_w + ε·C` (Devlin et al.
  2008's linear Kd–SPM fit [2: abstract; coefficients unread]) → BS92 with that `k`. One law family, the light's own; three
  constants unread; Myr-mean concentrations against flood pulses open.
- **Interim** (Q5): dilution only. The package's carbonate share is carbonate ÷ (carbonate + the clastic law 4 laid that
  pass). In the pass order the clastic rock takes the room first, so a delta top already at the sea gets none.

## 5. (4) Life

- **Every factory is biological** (Schlager 2003 [2]). Reijmer [S]: abiotic precipitates occur only within T and M. The
  handout [2]: "abiotic precipitation is extremely uncommon today".
- **The history.** Precambrian platforms, microbial and abiotic, stand from ~2.6 Ga (Grotzinger & James 2000 [M]). Skeletal T
  and C begin near 540 Ma; planktic calcifiers in the Late Triassic or Jurassic (Reijmer [S]).
- **An abiotic law needs the sea's saturation.** The kinetic laws `R = k(Ω − 1)^n` (Zhong & Mucci 1989; Burton & Walter 1987
  [M]) need Ω. The long-term budget is the carbonate–silicate cycle (Walker, Hays & Kasting 1981 [M]): burial balances the
  cations weathering supplies, life or not. The game holds neither the dissolved load nor the sea's chemistry. **No law runs on
  held fields.**
- **Proposed mapping (Q6):** land plants → T and C (Earth's skeletal biota the stated model; on Earth they preceded land
  plants); microbial crusts → none until an M-factory law exists; none → no marine carbonate (the closed basins' evaporite,
  design §2.2, stays a separate setting). The present word holds over the whole history (Earth's factory history registered).

## 6. (5) Accumulation against production: export and dissolution

- **Production far exceeds accumulation.** Milliman 1993 (*GBC* 7, 927 [2: abstract]): ~5 Gt/yr made, ~3 Gt kept, "the
  other 40 % is dissolved", mostly in the deep sea. Carbonate burial removes about twice the calcium that rivers and vents
  bring (1.6 Gt), "a nonsteady state".
- **Shelves are supersaturated** (Reijmer Table 2 [S]: tropical "highly supersaturated"; cool "mildly supersaturated to
  locally under-saturated", a "destructive" diagenetic regime). No shelf dissolution law was found, so the first bench has
  none.
- **Export.** T peaks at highstands (highstand shedding); M sheds steadily; C is re-sedimented by the sea-level swings
  (Reijmer [S]). There is **no pass-scale export law** (§2.3), and the game's sea never falls, so the cause of the shedding is
  absent. The slope's periplatform apron is NOT made. Registered.
- **The lysocline and CCD** (~4–5 km on Earth [M]) govern PELAGIC carbonate (the planktic P factory). Their law, the depth
  where Ω = 1 under Ksp's pressure dependence (Millero 1995 [M]), needs the sea's chemistry. The shelf factories (0–200 m)
  never reach it. **Pelagic carbonate is registered, not in this move;** law 4's deep-sea packages stay clastic mud.

## 7. (6) Into the solve copy and the column

- **The hook.** `ACCOMMODATION_CARBONATE` (the next free bit), after `Shelf::pass` in the pass loop, so the clastic rock takes
  its room first; then `cover.surface`. Per `ocean` node with life allowing it:
  1. **The factory** from the node's climate cell: T where its 16 seasons pass Laugié's T words; C where its sea is liquid
     inside 0–28 °C; else none.
  2. **T:** §2.2's per-pass keep-up, laid in place (early cementation), never diffused.
  3. **C:** its top is the storm wave base. Unconsolidated rock is graded by the waves, so C needs law 4's wave term (B224 Q5,
     deferred); the interim option is in Q4.
  4. **The rock** goes to a parallel array `carb[i]` (sixteenths). `state.z` rises; `state.pending` takes the load at
     `(SEDIMENT − WATER)/CRUST`, as law 4 does; the sink takes `carb` with `sed` on oceanic crust (an atoll goes down with its
     plate); the deposit report books it; the running sea rises over it at the next pass.
- **The column** (design §2.2, §3.1): the setting's spare 8th value is **carbonate**, its share byte the carbonate fraction
  (§4's dilution). Unit `k` is LIMESTONE where `hash(age, k) < share`, else that pass's clastic member (shale): limestone–shale
  interbeds where they mix, massive limestone where T is alone. No new byte; P̄ may grow (S0 measures it). Erodibility reads
  limestone's own `T` (B202). Karst stays unbuilt, registered.
- **Cost** [A, ESTIMATE]: a quadrature of ≤ 32 steps on nodes inside 0–200 m (Earth's shelves ~9 % of the ocean). About
  0.6 M nodes × 414 passes × 32 ≈ 8 × 10⁹ operations, ~10 s a solve, +70 MB. In the game, `Gf` in fixed order (the same bytes
  on any core count, B64).
- **The bench, in order** (maps each; one planet solve at a time; on the owner's word): (1) the FACTORY MAP from the stored
  climate (home planet, desert world, moon, and the Earth-words aquaplanet — does T stand where Earth's reefs do? a reading),
  no solve, minutes; (2) the KEEP-UP DEPTH map at both ends of `k` (B194's "show both extremes"); (3) one home solve with T
  (and C if Q4 allows), side and top views at a shelf; (4) the convergence gate's twins (B47), because of the deep fringe.

## 8. Readings for the bench (Earth; never targets)

| Reading | Value | Source |
|---|---|---|
| Carbonate in the land's rock | a third of the 64 % sedimentary | GLiM via `cover_and_basement_sources.md` [S there] |
| Platform growth potential | 200–300 m/Myr (1 Myr), 75–150 (10 Myr); maximum ~200 m/Myr | Schlager & Simo 2000 [2]; Bosscher & Schlager 1993 [2] |
| Bahamas since the Late Cretaceous | ~4 km, ~40 m/Myr | SEPM Strata page [2] |
| T belt; light depth | 30° N–30° S or the 18 °C winter isotherm; 45–140 m | Reijmer 2021 [S] |
| Holocene rates; slopes | tropical 10–1 000+ cm/kyr, rims < 0.5 m/km; NZ cool 1–15 cm/kyr, ramps 0.25–2 m/km | Reijmer 2021 Table 2 [S] |
| Global CaCO₃ | 5 Gt/yr made, 3 Gt kept, 40 % dissolved | Milliman 1993 [2] |

The game's plates never move through latitudes and its sea never falls. A gap to these readings is explained, never tuned.

## 9. What is not yet good enough (plainly)

1. **BS92 is unread at first hand.** The quoted ranges move the keep-up depth from 48 to 250 m. Until one body's fit is
   chosen, the platforms' extent is the constants' choice, not a named calibration.
2. **The mud's suppression has no law.** Dilution alone may lay limestone near river mouths that Earth keeps clastic.
3. **Export has no pass-scale law:** no periplatform aprons and no highstand shedding (the sea never falls).
4. **C has no production–depth law,** and its top needs law 4's wave term. The home planet is probably C-only, so a first bench
   with T alone may lay no limestone there at all.
5. **Life:** the word is not built; M and abiotic carbonate have no law on held fields; today's biota stands for all 5 Gyr.
6. **The climate:** a coastal cell mixes land and sea (its summer runs warmer than its sea), and the 8 km node's mean depth
   smears the photic band.
7. **Pelagic carbonate and the CCD:** no sea chemistry, so registered.

## 10. Questions for the owner (recommendation first)

1. **The factory map first,** from the stored climate: no solve, no world change. **Recommended: yes.** Price: ~½ day of bench
   code and minutes of running. It answers whether the home planet holds any T factory before anything is built.
2. **The T law as keep-up** (BS92, room-limited, nought above the sea), benched at both ends of `k`. BS92 read at first hand
   for one reef's fit (the named calibration) if reachable; otherwise its ranges, MARKED second-hand. **Recommended: yes.**
   Price: ~1–2 days in the copy, then two home solves (~2.2 h and 25 GB each, one at a time).
3. **The temperature gate:** Laugié's words on the chain's 16 seasons, Earth's biota the stated model on every living body (as
   B176 Q2). **Recommended: yes.** Price: nothing extra.
4. **C's top.** (a) Wait for law 4's wave term (B224 Q5) and bench C with it — **recommended**, since a lawful top is the
   waves'. (b) An interim to the Airy wave base of today's `coast_band` storm wave, with a fully developed period [M], MARKED.
   Price of (a): the home planet may carry no limestone in generator 30.
5. **The mud's suppression:** dilution in the first bench; the turbidity chain (§4) researched beside it. **Recommended:
   yes.** Price: possible limestone near mouths, judged on the maps.
6. **Life's mapping** (§5): land plants → T and C; microbial → none until an M law; none → none; the present word over the
   whole history. **Recommended: yes**, registered. It needs the life word built (B178 Q1), or it reads the cover's interim
   gate (a sea and air).
7. **Joining the move** (B232 Q6/Q8). **Recommended:** the T keep-up law and its gate join GENERATOR 30 only if benched and
   passing the convergence gate by S1. C, export and pelagic carbonate stay registered. SL6: nothing new beyond Q1's column
   (one setting value).

## 11. Sources

**[S] read this session.** Reijmer, J.J.G. (2021), *Sedimentology* 68, 1729–1796, doi:10.1111/sed.12878 (full text, a
Stanford course copy). Hidding, J. et al. (2026), CarboKitten.jl, *GMD* 19, 6207–6229 (HTML via the fetch tool; Table 1 an
image, unread). Kaufman, Grotzinger & McCormick (1991), *KGS Bull.* 233, 489–508 (KGS HTML). Laugié, M. et al. (2019), *Sci.
Rep.* 9, 16432, doi:10.1038/s41598-019-52821-2 (PMC6848134). The repository: `seasons/chain.rs` (`SeasonState`,
`SeasonAir`), `seasons/balance.rs`, `solve.rs` (`SEASONS_EVERY`, `mixed_times`), `solve_copy.rs` (`Shelf`, `CoverBases`,
`CopyClimate`, the pass loop); B148, B178, B222–B232; the status file (2026-11-08/09); the shelf, shore and world-move studies.

**[2] abstract or secondary.** Bosscher & Schlager (1992), *Sedimentology* 39, 503–512, doi:10.1111/j.1365-3091.1992.tb02130.x
(abstract; constants via CarboKitten's docs); (1993), *J. Geol.* 101, 345–355, doi:10.1086/648228. Schlager (1999), *Geology*
27, 183 (abstract); (2000), GSL SP 178, 217–227 (VU record); Schlager & Simo (2000), AAPG #90914; Schlager (2003), *Int. J.
Earth Sci.* 92, 445–464 (snippets); Schlager (2005) and Carannante et al. (1988) via a Trieste course handout. Kleypas et al.
(1999), James (1997) via the shore study. Lough & Barnes (2000), *JEMBE* 245, 225, via McNeil et al. (2004). Milliman (1993),
*GBC* 7, 927, doi:10.1029/93GB02524. Devlin et al. (2008), *ECSS* 79, 429. SEPM Strata, "Carbonate Growth Potential".

**[M] to verify.** Grotzinger & James 2000; Walker, Hays & Kasting 1981; Zhong & Mucci 1989; Burton & Walter 1987; Millero
1995; Syvitski et al. 1988; Jerlov 1976; Earth's CCD ~4–5 km. Droxler & Schlager 1985, Hallock & Schlager 1986 only via Reijmer.
