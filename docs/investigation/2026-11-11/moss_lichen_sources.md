# Moss and lichen on the ground: the share laws (B236): a sources study

Read-only study, 2026-11-11. No code was changed, built or run. It answers B236's "MOSS AND LICHEN's share laws" and the
ground-kinds study's open items G8/G9, R5 and Q4 (`docs/investigation/2026-11-11/ground_kinds_by_law.md`). It was written against
rulings B176–B236, `crates/terrain/src/soil.rs` (the soil per 16 m cell), `crates/client/src/wet.rs` (B221's wet share per 16 m
cell), `crates/terrain/src/substance.rs` (`LifeForm`, `PLANT_TYPES`, `fapar_max`, `CAI_K`) and `crates/surface-import/
ground_materials.json`.

**Marks.** [S] read at source here (full text, a data file, an asset record). [2] second-hand (an abstract, a later paper, a
summary). [M] from memory, to be read before anything is built. ARITH a sum done here. EST an estimate.

---

## 0. In one page

1. **No published closed share law for moss or lichen runs on the fields the game holds.** Four candidates were read:
   - **LiBry** (Porada et al. 2013 [S]) is the only global model. It is a PROCESS model, not a share law. It runs hourly
     forcing for 2 000 years and needs 7 days on 48 processors at T42 with 3 000 strategies. Its code is "available on request"
     (Fortran 95).
   - **Bonan & Korzukhin 1989** is a moss carbon-balance equation coupled to a forest gap model. Its moss term was read only
     through Korzukhin & Antonovski 1989 [S text; the equations are images].
   - **CAVM** (Walker et al. 2005 [S]) is a classification of the tundra by summer warmth, not a law.
   - **Lichenometry and Jettestuen et al. 2010** [2] are growth models with site constants.
2. **The factors themselves are published and measured.** Each can read a held field:
   - the floor's light (Beer with Cai's `k`, built);
   - the litter's smothering. Measured by Jean et al. 2019 [S]: moss cover 94 % under spruce against 12.5 % under birch, where
     broadleaf litter covers 95.5 % of the ground. Leaf-litter cover, not canopy cover, explained the moss growth;
   - the active season (snow-free and above 0 °C, from the season record);
   - the water (B221's bucket and wet law, BIOME1's α);
   - the available area (LiBry's own rule).
3. **Tier 1, closable now (an inference from published parts; the owner's word needed).**
   - On dry soil under the conifer form, a feather-moss carpet fills the ground the litter stack leaves. This holds where the
     moss persists: the floor's light over its active season passes the moss's light compensation.
   - BIOME1 already confines the conifers to α ≥ 0.65–0.75 (`PLANT_TYPES`), so the water term is met by construction there.
   - Checked against Jean's two stands (§3). It cures the ground-kinds study's risk R5: the boreal floor reads moss, not 89 %
     needles.
4. **Tier 2, not closed: the dry end.** Lichen against moss, rock lichens, deserts' crusts and the tundra's split all turn on
   the HYDRATED TIME of a poikilohydric surface. That needs rain-event frequency, which the season record does not hold
   (amounts only). The routes are LiBry itself on the shard (a weather-generator question under T9), or a named wet-day law (§5).
5. **Lichen woodland (*Cladonia* under open pine) stays OUT until a fire law.** It is a successional state after fire
   (canopy closure lets feather moss take over [2]), and the published readings disagree (§1). This is the same ruling shape
   as G11's thatch.
6. **Textures.** None of Poly Haven, ambientCG or CGAxis holds a feather-moss carpet, a *Sphagnum* lawn or a reindeer-lichen
   mat (searched again here [S]): these go on the BUY list.
   - Rock lichen has a usable form: CGAxis sells PAIRED scans of one rock with and without moss or lichen. *Dark Grey Rock*
     6108 is already the library's shale layer, and *With Moss* 6109 is the same rock carrying lichen and moss.
   - The CC0 `lichen_rock` and `mossy_rock` scans have no clean twin.
7. **Price.** Tier 1: no data crosses, no world move, the floor word's `m` channel already priced (+~8 MB card), and +2–4
   texture layers (~63 MB each at 4K). Tier 2 (LiBry): ~4–8 weeks EST plus ~20 core-hours per body (ARITH, §8).

## 1. What sets the share on Earth: the factors and their sources

| Factor | What the source gives | Mark | Usable on held fields? |
|---|---|---|---|
| Available ground | LiBry eq. B6: `A_ground,max = min(A_baresoil, 1 − LAI/LAI_max)`. A thallus covers `min(x_A·biomass, A_ground,max)` (B8). "Under dense canopies … a constantly renewed litter layer impedes the growth" | [S] Porada 2013 App. B2.2 | The LAI/LAI_max term is crude. The game's litter law (Λ, `c_ℓ`) replaces it |
| Litter smothering | Broadleaf litter excludes moss. Spruce: canopy 62.3 %, moss 94.3 %, broadleaf litter 50 % ("often with mosses below"). Birch: canopy 80.9 %, litter 95.5 %, moss 12.5 %. Litter addition cut moss biomass 40 %. Litter cover explained moss growth (partial R² 0.43); canopy cover did not (P = 0.19) | [S] Jean, Melvin, Mack & Johnstone 2019 | Yes: the stacking order (ground kinds §4) |
| Leachates | Aspen extracts killed nearly all *Ptilium* shoots; pine extracts did nothing. Aspen leached ~20× the phenolics of pine | [2] Startsev, Lieffers & Landhäusser 2008 | Sets the ORDER only (Jean 2019 found no leachate effect in one year) |
| Floor light | The moss gain is light-limited in a self-shading layer. The moss persists only where its gain beats its losses. Moss grows less under OPEN canopies (drying) | [S text] Korzukhin & Antonovski 1989 §5.1 on Bonan & Korzukhin 1989; [2] abstract | Yes: `T = 1 − f` (Cai's k = 0.5) times the season's sunlight |
| Moisture / poikilohydry | Activity only while hydrated. The water comes from rain, dew and fog. A thallus dries by the surface energy balance (LiBry's resistance model) | [S] Porada 2013 §2.1.2 | Season amounts yes; event frequency NO |
| Temperature / snow | Activity needs above 0 °C and no snow over a set depth (LiBry's "max snow depth for activity") | [S] Porada 2013 Table 2 | Yes: the season record's snow line (B178 Q3) and each season's air |
| Disturbance | Biomass reset each interval τ_veg. Stems and ground: tropical rainforest 100 yr, tropical dry forest 32, temperate broadleaf 100, boreal 100, savanna 5, grassland/desert/tundra 15, Mediterranean 50 | [S] Porada 2013 Table B3 (medians of fire, treefall and herbivory reports) | No fire or grazing law in the game; τ only as a NAMED calibration |
| Tundra warmth | Five subzones by mean July air (A < 3 °C, B 3–5, C 5–7, D 7–9, E 9–12) and the summer warmth index. A: "sparse (2–40 %) horizontal plant cover" of cryptogams and crusts; snowflush streaks are bryophytes. Cover per subzone is in Table 1, an image not in the text layer | [S] Walker et al. 2005; per-subzone cover [M] | GDD₀ held (`PlantClimate`) |
| Lichens against vascular plants | Macrolichen abundance regresses NEGATIVELY on vascular biomass in sub- and mid-arctic sites, with no relation in the coldest high arctic | [2] Cornelissen et al. 2001 | Yes, as a stacking rule (vascular `f` first) |
| Snowbeds | Very late snowbeds are "almost completely dominated by bryophytes" | [2] Björk & Molau 2007 | Needs snow DRIFT, which is not held (§5) |
| Lichen woodland | As stands age, canopy closure lets feather moss take over. A Swedish model found lichen biomass rising with canopy cover; a thesis found it falling | [2] Rangifer review; two Swedish studies | No: contradictory and fire-driven. OUT |
| Rock lichen cover in time | Nucleation plus radial growth. "The uncovered area retracts super-exponentially in time". A rock ~60 yr exposed in an open pine forest at 700 m in Norway was partly covered | [2] Jettestuen et al. 2010 (equations are images) | Form [M]: Avrami's `1 − exp(−πJv²t³/3)`. J and v have no climate law |
| Regional regressions | CBM-CFS3's MOSS-C: ground cover `c·openness + d`, set to 100 above 70 % openness (Bona et al., Canadian black spruce) | [S] module documentation | REFUSED: a regional fit with a ceiling (B23) |

**LiBry's readings (never targets) [S, §3]:** cover in forests 40–65 % (canopy too), deserts "10 % or lower", (sub)polar ~30 %.

## 2. The fields held (both hosts unless marked)

| Field | Scale | Where | Use |
|---|---|---|---|
| Life form and the kept BIOME1 types (α limits per type) | node | `substance.rs` `life_form`, `PLANT_TYPES` | where a forest floor is; the conifers' α ≥ 0.65/0.75 |
| Green share `f` and `T = 1 − f` | node | `fapar_max` (Cai 2025) | the floor's light |
| Season air, sunlight, humidity, rain and PET shares | climate cell × 16 seasons | climate record v11+ | the active season and its light |
| Snow line and its edge per season | climate cell × season | season record (record v10, B178 Q3) | the snow-free season at a node's height |
| Litter cover `c_ℓ` (Λ), by form | node | ground kinds G1–G5 (to build) | the stacking |
| Soil depth, bare-rock share, river ground | 16 m cell | `soil.rs` | the classes (rock lichens on `s_ρ`) |
| Saturated share by season | 16 m cell | `wet.rs` (client look) | *Sphagnum*: built (`plant_wet`) |
| Erosion rate | node | `substance::Node` (the rise, B180) | a rock surface's age `L/E` (§4) |
| Each slope's sunlight | pixel | detail-map normal plus almanac | aspect, later |
| Rain-event frequency, dew, fog | none | NOT HELD | Tier 2's hydrated time |

## 3. Tier 1: the floor's moss under the conifers (assembled; the owner's word needed)

The ground-kinds stacking (§4 there) gives the conifer floor's dry-soil composition: herbs `h` (0 until ruled), then moss
`(1 − h)·m`, then needle litter `(1 − h)(1 − m)·c_ℓ`, then soil. Broadleaf: litter `(1 − h)·c_ℓ` first, then moss on what
is left. This study supplies `m`:

- **M1. Persistence.** This is Bonan & Korzukhin's existence condition for the self-limiting layer (gain over losses at
  `p → 0`), read per season.
  - The moss is active in a season with air above 0 °C and the ground snow-free.
  - The season's floor PAR = `T × PPFD_s` (the record's sunlight, `PPFD_MOL_J` already in `substance.rs`).
  - The moss persists if some active season's floor PAR passes the moss's light compensation, `I_c`.
  - `I_c` is a NAMED Earth physiology for feather mosses, read from LiBry's parameter ranges (Tables B7–B13) or a measured
    *Pleurozium*/*Hylocomium* light curve. Earth's plant laws are the stated model (B176 Q2).
- **M2. Fill.** Where it persists, `m = 1`: the self-limited layer closes over its available area, the steady state of the
  moss equation without disturbance. With disturbance the cycle mean is below one. That needs the growth rate and a fire law,
  so it is OUT and registered (as G11).
- **M3. Water.** BIOME1 already demands α ≥ 0.65 (cool-temperate) or 0.75 (boreal) of the conifers: no separate term.

**Checks (ARITH, readings).**
- Jean's spruce (canopy 0.62, so T ≈ 0.38): a boreal summer's mean surface sunlight of ~200 W/m² [M] gives ~410 µmol/m²/s
  PAR over the day, and ~155 on the floor. That is far over any moss compensation [M: tens], so M1 passes, `m = 1` and
  needles lie in the moss. Jean measured moss 0.94.
- Jean's birch (litter cover 0.955): the broadleaf stack gives moss ≤ 0.045. Jean measured 0.125, the rest on hummocks,
  logs and stem bases (unmodelled micro-sites).
- The game's temperate summergreen floor (Λ 9.1, `c_ℓ` ≈ 1) gives moss ≈ 0, matching "uncommon in broadleaf stands" [S].

**What it does to the view.** Boreal and cool-temperate conifer floors turn from needle litter (89 % today, ground kinds §4)
to feather moss. Needle litter shows only where M1 fails (deep shade, `T` small) or the season is too short.

## 4. Rock lichens, the tundra, and Tier 2

**Rock lichens (on the bare-rock class `s_ρ`).**
- A lichen-covered surface is a STATE of the rock, not a ground kind. Its share is drawn as the paired scan of the same rock
  (§7), interleaved by the scans' own heights (B218). So the rock's identity and its contacts never change.
- **Surface age.** A rock skin lasts about `L/E`, with `L` a block (joint spacing ~1 m, named [M]) and `E` the node's
  erosion rate. ARITH: an old shield at E = 0.05 mm/yr gives ~20 kyr; an active belt at 1 mm/yr gives ~1 kyr. Both pass a
  lichen fill time of 10²–10³ yr [M; Jettestuen's 60-yr rock partly covered]. So the surface's age bites only on the
  steepest active faces (rockfall). The bench measures `L/(E·t_fill)`.
- **Climate is the binding term.** Lichens need hydrated, lit and warm time. That is Tier 2: in a desert the share falls
  toward LiBry's ≤ 10 %, and in humid climates rock is mostly lichen-covered [M].

**The tundra.**
- Vascular `f` comes first (Cornelissen [2]: lichens yield to vascular biomass). The cryptogams take `1 − f` of the dry
  soil, and saturated cells keep *Sphagnum* (built).
- The split between moss and lichen on the dry ground follows the surface's moisture regime: lichens on wind-blown, early-
  melting, dry ground; mosses in moist hollows and late snowbeds (Björk & Molau [2]).
- Two pieces are missing. One is snow DRIFT: snowbeds are wind redistribution, as in SnowTran-3D (Liston & Sturm 1998 [M]).
  The other is the hydrated time. Until then the honest kind is ONE tundra mat (moss, lichen and dwarf shrub) on the
  unsaturated soil, as the ground-kinds study's Q8 offered.

**Tier 2, the hydrated time (registered, two routes):**
- **(a) LiBry on the planet's shard, once per body and climate.**
  - It is lawful as a process model, but it needs hourly forcing. The diurnal cycle is the almanac's.
  - Rain EVENTS would need a weather generator: a seeded draw. Under T9 that is a "named scatter", or it is refused.
  - Its code is on request (a licence question).
- **(b) A named wet-day law from monthly rain** (the WGEN-type relations, Geng, Penning de Vries & Supit 1986 [M]). It
  gives an active-time fraction per season and feeds M1 for lichens, rock lichens and deserts. Earth's calibration is named.

## 5. What does not close, and why

- **Rain-event frequency, dew and fog.** The record holds season totals only. This blocks the dry end (Tier 2).
- **Snow drift.** There is no wind-redistribution law. This blocks snowbed mosses and lichen ridges.
- **Fire and grazing.** These block the disturbance-interval cover, the lichen woodland and grassland cryptogams (G11).
- **Biological soil crusts** (deserts) stay OUT: Rodriguez-Caballero et al. 2018 is a distribution fit (G13). **The life word
  (B178 Q1):** mosses are land plants and lichens need eukaryotes, so a "microbial crusts" body gets neither (Q8).

## 6. Law colours (measured spectra, the law colours' fold §1)

| Kind | Spectra | Fold (linear Rec.709) | Status |
|---|---|---|---|
| *Sphagnum* (wet moss) | Salko et al. 2023, nine species, fresh | [0.053, 0.045, 0.009], Y 0.045 | held (`plant_wet`) |
| Rock lichens (crustose and foliose) | splib07a `Lichen_Acarospora-1`, `Licedea-1/-2`, `Xanthoparmelia-1/-2`, `Xanthoria-1` (ASDFRb) | **[0.218, 0.179, 0.072], Y 0.18** (ARITH here; the CIE table MD5 17cca777…) | held as `plant_tundra`'s colour. Per sample: Acarospora Y 0.32, Lecidea 0.07–0.16, Xanthoria (orange) [0.259, 0.075, −0.007] |
| Feather moss (*Pleurozium*, *Hylocomium*) | none read. Candidate: Nelson's Alaska ground library, 98 species (ORNL DAAC doi:10.3334/ORNLDAAC/1980) [2], species list unverified | — | OWED |
| Reindeer lichen (*Cladonia*) | none in splib07a (its six are rock lichens). Same candidate library | — | OWED. Fruticose *Cladonia* is far paler than the rock lichens [M] |

The tundra's colour today is the ROCK lichens' mean (reproduced to the thousandth here), not a tundra mat's or a *Cladonia*
mat's: a reading for the owner.

## 7. Textures (CC0 first, bought otherwise; B178 Q7). Searched this session [S]

| Kind | Poly Haven / ambientCG (CC0) | CGAxis (bought) | Verdict |
|---|---|---|---|
| Feather-moss carpet | none. aCG `Moss001` (0.45 m), `Moss002` generic; built29 holds `Moss003/004` as `plant_wet` | none ("moss carpet" returns grass mixes) | **BUY**, ≥ 1.5 m, one kind a frame |
| *Sphagnum* lawn | none labelled. `Moss003/004` stand in (whether *Sphagnum* is unverified) | none | **BUY** when the bog look is judged |
| Reindeer-lichen mat | none (aCG "lichen": 0 results) | none ("lichen": no match) | **BUY** (only if Tier 2 or a tundra split lands) |
| Rock with lichen or moss, PAIRED | PH `lichen_rock` (pale-green lichen on rock, 2.0 m, 8K, CC0), `mossy_rock` (3.0 m): no clean twin | **6109 *Dark Grey Rock With Moss*** (tags "Lichen Growth", 2 m, 8K) pairs **6108**, the library's shale layer `dark_grey_rock_61_08`; **6833/6832** *Black Rock Cliff* with/without moss | **Use the pairs**: one rock, two states, so no double-counted kind |
| Tundra mat | PH `rock_ground_02` (fellfield, mixed) | none | **BUY** (ground kinds Q8) |

## 8. Prices (EST unless marked)

- **Tier 1:** ~10 flops a node beside the litter law, in `vd_terrain::substance` (Gf), on both hosts. It uses the floor word's
  `m` channel (RGBA8 at 18², ~8 MB card, already priced in the ground kinds §7). No SL6, no world move, no fine version.
- **Rock state:** one paired layer per rock (6109 for shale; others bought as found), ~63 MB each at 4K (ARITH from built29).
  The shader keeps B218's two kinds a class: the pair is the rock kind's second kind where lichens persist.
- **Bench:** `floor_bench`'s moss map (M1 per node, three bodies) plus the eight stands' renders at B226's heights. ~2 days
  for Tier 1.
- **Tier 2 (a), LiBry:** port and wire ~4–8 weeks. ARITH: 7 days × 48 cores ≈ 8 064 core-h for 3 000 strategies × 2 000 yr at
  T42; at 30 strategies × 500 yr that is ~20 core-h a body, on the shard once per world version.
- **Tier 2 (b):** ~3–5 days of research and bench.

## 9. Questions for the owner (each with a recommendation)

- **Q1. Tier 1 (M1–M3).** The feather moss fills the conifer floor's available ground where its light compensation is met,
  with the stacking from Jean's measurements. **Recommend adopt, bench first** (it is an assembly of published parts, stated).
- **Q2. `I_c` and the active season.** Use a named Earth moss physiology (LiBry's ranges or a measured light curve) under
  B176 Q2. **Recommend yes**, read at source before the build.
- **Q3. The disturbance interval.** **Recommend not used** until a fire law exists: the closed layer is the steady state.
  LiBry's τ table stays a reading.
- **Q4. The lichen woodland.** **Recommend OUT until a fire law** (contradictory readings, successional).
- **Q5. Tier 2's route.** (a) LiBry on the shard (a T9 question for the rain events, the code by request); (b) a named
  wet-day law. **Recommend (b) researched first**: smaller, and it closes the rock lichens, the tundra split and the deserts
  on held amounts.
- **Q6. Rock lichens as the rock's surface state, drawn with paired scans.** **Recommend yes.** Buy 6109 now (it pairs the
  library's own shale scan). The share waits for Tier 2; until then none.
- **Q7. The tundra.** **Recommend one tundra-mat kind** on unsaturated soil until snow drift and the hydrated time are laws.
  Register both.
- **Q8. The life word.** **Recommend mosses and lichens only where the word is "land plants".**
- **Q9. Buy list.** Add a feather-moss carpet, a *Sphagnum* lawn, a reindeer-lichen mat and a tundra mat. Also read
  feather-moss and *Cladonia* spectra (Nelson's library) for their law colours.

## Sources

**[S] read at source.** Porada, P., Weber, B., Elbert, W., Pöschl, U. & Kleidon, A. (2013), *Biogeosciences* 10, 6989–7033 (§2,
§3, App. B2.2–B2.3, Tables 2, B3). Jean, M., Melvin, A. M., Mack, M. C. & Johnstone, J. F. (2019), *Ecosystems*,
doi:10.1007/s10021-019-00384-8. Korzukhin, M. D. & Antonovski, M. Ya. (1989), IIASA WP-89-74 §5 (text; equations not
legible). Walker, D. A. et al. (2005), *J. Veg. Sci.* 16, 267–282 (text; Table 1 is an image). splib07a lichen spectra
(Kokaly et al. 2017, the public mirror) and the CIE 1931 table. The moja.canada MossGrowthModule documentation. Poly Haven and
ambientCG APIs, and CGAxis records 2863822, 2880850, 3137028, 3658800.
**[2].** Bonan, G. B. & Korzukhin, M. D. (1989), *Vegetatio* 84, 31–44 (abstract). Startsev, N., Lieffers, V. J. &
Landhäusser, S. M. (2008), *J. Veg. Sci.* 19, 253–260 (summary). Cornelissen, J. H. C. et al. (2001), *J. Ecol.* 89, 984–994.
Björk, R. G. & Molau, U. (2007), *Arct. Antarct. Alp. Res.* 39, 34–43. Jettestuen, E. et al. (2010), *PLoS ONE* 5, e12820
(text; equations are images). Rodriguez-Caballero, E. et al. (2018), *Nat. Geosci.* 11, 185. Nelson, P. R., the ORNL DAAC
ground spectral library (record). Zesati, S. V. et al. (2019), ORNL DAAC doi:10.3334/ORNLDAAC/1685 (guide).
**[M].** Avrami (1939–41) and the KJMA form; Liston & Sturm (1998) SnowTran-3D; Geng, Penning de Vries & Supit (1986); feather
moss light curves; joint spacing ~1 m.
