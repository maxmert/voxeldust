# The ground's kinds under each cover, by law (B226 (4), B227 Q7): a design study

Read-only study, 2026-11-11. No code was changed, built or run. It answers B227's *"Don't mimic, but we need to start using the
real textures in places where they belong using laws"* together with *"all far and close rungs should show exactly the same view,
but with less details"*. It was written against rulings B176–B228, the surface design (`docs/investigation/2026-11-02/
surface_design.md` S4/S7), the ground-split design (`docs/investigation/2026-11-11/ground_split_design.md`), `crates/terrain/src/
soil.rs`, the cover laws in `crates/terrain/src/substance.rs` (`LifeForm`, `PLANT_TYPES`, `fapar_max`, `CoverClimate`), the
client's wetness (`crates/client/src/wet.rs`) and kinds (`crates/client/src/substance.rs`), and the library `voxeldust-assets/
built29` (53 layers).

**Marks.** [S] read at source here (code, asset records). [2] second-hand (an abstract, a later paper or a model's code quoting it).
[M] from memory, to be read before it is built. ARITH a sum done here. EST an estimate. Nothing here has been measured on a body.

---

## 0. In one page

1. **What is wrong today.** Each tree form's green share `f` (Cai et al. 2025, the share of the ground the CROWNS hide) is drawn as
   a GROUND kind on `f` of the soil (`texel_words_shore`, `client/src/substance.rs:652-673`). Under a broad-leaved forest that is
   the grass scans `Grass002`/`Grass001` on 84 % of the floor, and under the conifers `Ground037` (damp moss and grass) and
   `forest_leaves_02`. That last one is Poly Haven's *mossy floor with fallen broad leaves* [S], not needle litter. The crowns are
   refused (B227), so `f` must stop being a drawn kind for the tree forms. The floor needs its own kinds by law.
2. **The model: classes × composition.**
   - The fine level gives each pixel its GROUND CLASSES: the river's ground (`soil::river_share`), bare rock (`soil.rs`'s
     potential), saturated soil (B221's wet law) and dry soil. Each is a share that follows the land, carried at the reference pixel.
   - The node laws give each class's COMPOSITION: on dry soil under a forest, the litter's cover by its mass balance, then what
     the litter leaves (moss, herbs, bare soil). On saturated soil, the wet mosses and mud (built). On rock, the rock.
   - The drawn share of a kind is `Σ_class composition(node) × class share(pixel)`. That is LINEAR in the carried class shares, so a
     coarser rung's fold of the shares gives the same view (B227) up to a covariance term at the node scale, which is measured.
3. **The one law set ready to build: the LITTER.**
   - The canopy's leaf turnover is the input: `LAI = −ln(1 − f)/k` with Cai's own `k = 0.5`, over the leaf lifespan `LL`.
   - Its decay is Meentemeyer 1978's AET law, `k_d`.
   - Olson 1963's steady state gives the mass.
   - Gregory 1982's random-overlap law gives the cover.
   - The leaf's mass per area cancels, leaving one dimensionless index: **`Λ = LAI/(LL·k_d)`, cover `c_ℓ = 1 − e^(−Λ)`.**
   - It gives a closed temperate floor (Λ ≈ 9), a patchy tropical one (Λ ≈ 1.9, 15 % soil) and a boreal one (Λ ≈ 2.2) (ARITH, §4).
4. **Not ready: moss off the saturated soil, lichen, herbs, forbs/flowers.**
   - No closed published share law from the held fields was found. The candidates are a process model (LiBry, Porada et al. 2013)
     for moss and lichen, and overstory–understory relations for herbs.
   - Recommend: research them read-only beside the litter's build. Forbs/flowers stay OUT until a law exists (as B178 Q9).
   - Broad-leaf litter SMOTHERS moss and needle litter does not (Startsev et al. 2008 [2]), so the stacking order differs by form (§4).
5. **Blotches.**
   - The class edges are drawn as the ground-split design draws rock/soil: exactly 0 or 1 outside a band one 16 m cell wide.
   - Inside a class the kinds interleave by the scans' own heights (B218, the coverage kept). The order follows the micro-relief:
     litter in the micro-hollows, moss and herbs on the micro-highs [M].
   - Most climates give one dominant kind per class, so mixed floors are rare. The pure-kind fraction is measured on the bench.
6. **The fold inherits two open items and adds none.** Bare rock's far closure (B228: "the coarse level cannot decide") and the wet
   share's (held only on 16 m tiles, no far fold today). The litter's composition is a node fact and folds exactly.
7. **The textures.**
   - CC0 broad-leaf litter: Poly Haven `forest_leaves_03`, `leaves_forest_ground`, `dry_decay_leaves`.
   - CC0 needle litter: `forrest_ground_03`, `forrest_sand_01`, both already on disk.
   - Bought: CGAxis *Dry Leaves Ground 83 19*.
   - NO candidate was found in Poly Haven, ambientCG or CGAxis for a lichen mat, a feather-moss carpet, a tundra mat, a flowering
     meadow or a biological crust: the buy list (§6).
8. **The price.**
   - Nothing crosses a realm boundary, and the world does not move. The kinds are a look (surface design R12), computed in
     `vd-terrain` so both hosts agree.
   - About +8 MB of node words on the card, and the wet share's reference-pixel carriage (+123 MB EST) that B226 (3) needs anyway.
   - Each new 4K layer is ~63 MB: built29 measures 3.35 GB for 53 layers (ARITH from the files).

## 1. What lies on Earth's ground under each life form (the kinds seen from above, crowns not drawn)

| `LifeForm` | Earth's floor (seen from above) | What sets the shares on Earth | Drawn today (built29) |
|---|---|---|---|
| Bare | rock, regolith, frost-sorted debris | no life | the substances |
| Desert | bare soil or gravel (pavement OUT, B178 Q9); shrubs 5–30 % with litter islands under them; dark biological crusts in the gaps | the rain, the shrubs' spacing, the crusts' climate; termites and photodegradation for the litter [M] | `grass_ground` (a grass scan) |
| Tundra | mosses, lichens, sedges, dwarf shrubs; bare frost boils | summer warmth by subzone (CAVM, Walker et al. 2005 [2]); the moisture/snow gradient from ridge to snow-bed (Billings 1973 [M]) | `sparse_grass` (grass tufts) |
| Grass | living grass `f`; standing dead and thatch; forbs (seasonal flowers); bare soil | rain, season, fire and grazing; C3 sod vs C4 bunchgrass by summer heat (Collatz et al. 1998 [M]) | `Grass004`, `Grass001` |
| Scrub | shrubs (sclerophyll); their leaf litter under them; bare soil and rock between; annual grasses in the wet season | summer drought, fire [M] | `Grass003` (a grass scan) |
| Broadleaf | leaf litter, often whole; herbs and ferns where light reaches (spring, gaps); moss on stones and logs, little on the litter; bare soil where decay is fast (tropics, earthworm-mull floors by late summer) | the litter's input and decay; the floor's light; broad-leaf litter burying moss [2] | `Grass002`, `Grass001` (grass) |
| Conifer | boreal: feather-moss carpet (*Pleurozium*, *Hylocomium*) with needles in it; dry open stands: reindeer lichen (*Cladonia*); needle litter (pine, dry); *Sphagnum* in wet ground; dwarf shrubs | moisture and canopy openness; needle litter not burying moss [2]; slow decay | `Ground037`, `forest_leaves_02` |
| (any) saturated soil | wet mosses, mud | B221's steady-state wet law (built) | `Moss004`/`Moss003` (`plant_wet`), mud |

## 2. The laws (each kind's share from the fields held)

| # | Kind / quantity | Law and form | Calibration (body) | Mark | Status |
|---|---|---|---|---|---|
| G1 | Canopy leaf area | Beer: `f = 1 − e^(−k·LAI)`, so `LAI = −ln(1 − f)/k` | `k = 0.5`, Cai's own (`CAI_K`, the spherical leaf) | [S] code | build |
| G2 | Leaf litter input | Steady canopy turnover: `L = LAI·LMA/LL` | `LL` per kept plant type (deciduous 1 yr; evergreen broad-leaf ~1.5–2; evergreen conifer ~3–8). Leaf economics (Wright et al. 2004, GLOPNET) | [2] paper, values [M] | build after the values are read |
| G3 | Litter decay | Meentemeyer 1978: annual loss `Y % = −1.31369 + 0.05350·AET + 0.18472·AET/lignin`, `k_d = −ln(1 − Y/100)`. AET = P − Q from the row (Turc–Pike, `runoff_of_row`) | lignin % per plant type (Earth's litter chemistry, LIDET/Parton et al. 2007 [M]) | [2] coefficients quoted by later papers | build. Fails in deserts (termites, sunlight: Whitford et al. 1981 [2]) |
| G4 | Litter mass | Olson 1963: `dM/dt = L − k_d·M`, `M = L/k_d`. Seasonal pulse `M(t) = L·e^(−k_d·t′)/(1 − e^(−k_d))` | — | [M] | build (annual); season later |
| G5 | Litter cover | Gregory 1982, random overlap: `c = 1 − e^(−A_m·M)`, with `A_m` the litter's area per mass ≈ `1/LMA`. Hence **`Λ = LAI/(LL·k_d)`, `c_ℓ = 1 − e^(−Λ)`** (LMA cancels) | the litter's area per mass taken as the leaf's (resorption shifts it; stated) | form [2] (WEPP's `covcal`, McCool) | build |
| G6 | Floor light | Beer at the floor: `T = 1 − f` (nadir; diffuse alike at `k = 0.5`) | Cai's `k` | [S] code | build (an input) |
| G7 | Moss buried | Broad-leaf litter smothers feather mosses (leachates and burial). Pine needles do not (Startsev, Lieffers & Landhäusser 2008) | — | [2] abstract | sets the ORDER only (§4) |
| G8 | Moss and lichen potential off saturated soil | LiBry: the cryptogams' water, light and carbon balance by climate (Porada et al. 2013, Biogeosciences 10, 6989). Bonan & Korzukhin 1989: moss growth by the floor's light | LiBry's parameter ranges | [2] abstracts | RESEARCH |
| G9 | Tundra: vascular vs cryptogam | CAVM subzones by the summer warmth index (SWI ≈ GDD₀/30.4: A < 6, B 6–9, C 9–12, D 12–20, E 20–35 °C·month) | Walker et al. 2005's table of cover by subzone (not read) | [2] | RESEARCH |
| G10 | Herbs on the floor | Overstory–understory relations (Jameson 1967; Mitchell & Bartling 1991, ponderosa pine) are regional fits. Alternatively Cai's light limit on the light the crowns pass, `1 − z/(k·A₀·T)`, which is an INFERENCE (one layer's law applied to two) | — | [2] | RESEARCH; ask (Q5) |
| G11 | Grass thatch, scrub litter | G1–G5 with the grass's own LL and lignin | — | — | OUT until fire and grazing laws (without them the steppe's gaps read ~98 % litter, §4) |
| G12 | Forbs and flowers | No published share law from climate, soil or wetness was found (meadow classes by soil moisture, e.g. Weixelman et al. 1999 [M], are site keys). Flowering TIME is a GDD law (phenology) | — | — | OUT (Q6) |
| G13 | Biological crusts | Rodriguez-Caballero et al. 2018 (Nat. Geosci. 11, 185): 18 variables including land use; a distribution fit, not a law on held facts | — | [2] | OUT; a reading |
| G14 | Saturated soil's kinds | B221 (O'Loughlin 1986; Montgomery & Dietrich 1994): wet mosses on the plants' share, mud on the soils' | built | [S] code | built |
| G15 | Bare rock / river ground | `soil.rs` (Heimsath / Roering; Leopold & Wolman's belt) | Oregon (B227 Q1) | [S] code | being built (B228) |

**Why G2–G5 are one law set, not a join.** G4 is the mass balance whose input is G2 and whose loss is G3. G5 is the geometric
probability that random leaves leave a point uncovered, which is the same Poisson gap law the game already uses for the crowns
(Cai's `k`, Nilson). No constant is fitted to a picture. `LL` and lignin are measured leaf traits by plant type, named Earth
calibrations under B176 Q2 ("Earth's plant laws the stated model").

## 3. The fields: held now, or to build

| Field | Scale | Where it is today | Needed for |
|---|---|---|---|
| Life form and the KEPT plant types (evergreen vs summergreen) | node | `life_form` keeps them internally and returns only the form (`substance.rs:734-776`) | `LL` and lignin per type: **build** (return the kept types, or a weighted `LL`/lignin) |
| `f` (green share), seasons' air, sun, humidity | node / climate cell | `CoverClimate` (record v11/v12), both hosts | G1, G6 |
| AET = P − Q | node | `rain_mm_yr`, `runoff_of_row` from the row, both hosts | G3 |
| GDD₀ (SWI), Tc, Tw | node | `PlantClimate` | G9 |
| River ground, bare-rock potential, depth | 16 m cell | `soil.rs` (both hosts; client planes planned) | the classes |
| Saturated share by season | 16 m cell | `wet.rs` (client, 16 m tiles only; carried in the 18² words today) | the classes. Its carriage at the reference pixel is owed anyway (ground split §3.5.3) |
| Each slope's sunlight | pixel | derivable from the detail map's normal (already per reference pixel) and the almanac | moss/lichen by aspect, later (ground split §5.2) |
| Litter index Λ, cover `c_ℓ`, floor light `T` | node | **build** (one function in `vd_terrain::substance`, Gf) | the composition |

## 4. The composition by form, and examples (ARITH)

**Classes per pixel** (shares summing to one):
- `s_r`: river ground (alluvium/gravel, built).
- `s_ρ`: bare rock (rock kinds).
- `s_w`: saturated soil (wet mosses where plants live, mud where not; built).
- `s_d`: dry soil, the rest.

**Dry soil's composition per node** (the visible layers from the top down, each over what the layers above leave, the random-overlap rule):
- **Broadleaf:** herbs `h` (G10, 0 until ruled) → litter `(1−h)·c_ℓ` → moss `(1−h)(1−c_ℓ)·m` (G8, 0 until ruled) → the soil kind `(1−h)(1−c_ℓ)(1−m)`.
- **Conifer:** herbs `h` → moss `(1−h)·m`, since the moss grows through the needles → needle litter `(1−h)(1−m)·c_ℓ` → the soil kind, the rest.
- **Grass, Tundra:** the living cover `f` as today (the grass kind; the tundra kind) → the soil kind on `1 − f` (thatch OUT, G11).
- **Scrub, Desert:** the shrubs are crowns, so ASSETS like trees (Q2) → the floor's soil kind. Their litter islands come with the
  shrub assets' placement (G1–G5 under each crown), later.
- **Bare:** the substances.

**Examples** (Meentemeyer on AET; `LL` and lignin the [M] values of §2):

| Stand | f | LAI | AET mm | lignin | Y % | k_d /yr | LL yr | Λ | `c_ℓ` | soil shown (h = m = 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| Temperate summergreen | 0.84 | 3.67 | 550 | 20 | 33.2 | 0.40 | 1 | 9.1 | 0.9999 | 0 % |
| Tropical evergreen | 0.90 | 4.61 | 1 300 | 20 | 80.2 | 1.62 | 1.5 | 1.9 | 0.85 | 15 % |
| Boreal evergreen conifer | 0.70 | 2.41 | 350 | 25 | 20.0 | 0.22 | 5 | 2.2 | 0.89 | 11 % |
| Steppe grass (OUT, G11) | 0.46 | 1.23 | 380 | 8 | 27.8 | 0.33 | 1 | 3.8 | 0.98 of the gaps | 1 % (Earth: 20–50 %) |

**Checks.**
- With `LMA` ≈ 70 g/m² (temperate, [M]) the temperate floor holds `M = 3.67·70/0.40` ≈ 640 g/m². That is inside the 500–1 000 g/m²
  of temperate forest floors' fresh litter (Vogt et al. 1986 [M]). It is a reading, never a target.
- The boreal row shows why moss matters. Without G8 its floor reads 89 % needle litter, where Earth's closed spruce stands read
  feather moss. That is risk R5.

## 5. Drawing without blotches, and one view at every rung

1. **The class edges by law, sharp.**
   - The four class shares are fields at the 16 m cell, carried at ONE TEXEL PER REFERENCE PIXEL with mean pyramids, as the
     ground-split design carries `ρ`: R8 arrays beside the detail map.
   - `s_ρ` comes from that design. `s_w` moves from the 18² material words to the same carriage, which B226 (3) needs anyway.
   - Outside a one-cell band each is exactly 0 or 1, so rock, wet hollows and channels follow the land and the textures only
     break their edges.
2. **The composition from the node, smooth.**
   - `c_ℓ`, `h`, `m`, `f` and the form are node facts, blended between node centres in the material words (`MATERIAL_STEP`), so
     no node edge is drawn.
   - One more RGBA8 word at 18² carries them: 1.3 KB a slot, ~8 MB for the atlas. That is the budget the refused canopy word
     (ground split §4) had.
3. **Inside a class.**
   - The kinds take their coverage-kept shares by the scans' own heights (B218's height blend, `kinds_blend`). The stacking order
     of §4 decides which kind takes the high quantiles: herbs and moss the highs, litter the lows. Litter gathers in micro-hollows
     and is blown off micro-highs (Orndorff & Lang 1981 [M]).
   - B218 keeps at most two kinds a class with the rest at its law colour (the surface design's remainder, §6.3 item 5), so the
     reads per pixel do not grow.
   - **One scan, one kind, its whole frame covered.** A scan that already mixes leaves and soil (Poly Haven `forest_floor`,
     ambientCG `ScatteredLeaves008/009`) would double-count the law's soil share, so pure mats are picked (§6).
4. **The fold (B227).**
   - A pixel's kind `k` has the share `Σ_c a_{k,c}(node)·s_c(pixel)`. A coarser texel's mean is `Σ_c ā_{k,c}·s̄_c + Σ_c cov(a, s)`.
   - The first term is what the coarser rung draws from its own folded `s̄_c` and node words, so the views agree. The covariance
     is the node-scale variation of the composition against the class shares inside one footprint. It is second order below 8 km
     and is MEASURED on the bench in display levels (W16's one level).
   - From the rows up (rung ≥ 13) the node's word must hold the products `Σ_c a_{k,c}·s̄_c` folded by the planet's shard: the far
     shares B178 Q5 already approved, with no new ask.
5. **What the fold cannot fix here.**
   - Past the 16 m reach, `s_ρ` and `s_w` have no fold. B228 measured `ρ`'s closure from the 128 m fields failing (median 1.16
     levels, 57 % of nodes past one). The wet share has no 128 m or far value at all.
   - The kinds inherit both items and add none. A wet-share closure candidate is the index's own scale law (Wolock & Price 1994
     [M]: the mean of `ln(a/tan β)` shifts with the cell size), to be measured like `ρ`'s.

## 6. The textures: what exists, what to fetch, what to buy (CC0 first, bought otherwise; B178 Q7)

Needed for each new kind: a photo-scanned PBR set (colour, height for B218's blend, normal, roughness, AO), seamless, 4K or more,
its real size stated (1–3 m typical), ONE kind covering the frame. Its law colour comes from a measured spectrum, folded as the law
colours are: litter from splib07a's dry and litter spectra (used by the first library, D-TERRAIN-16), lichens from splib07a's six
(already the tundra's), feather moss from a measured moss spectrum such as Salko et al. 2023's set, if it holds feather mosses [M].

| Kind | In built29 | CC0 candidates (Poly Haven / ambientCG, record read [S]) | Bought candidates (CGAxis, record read [S]) | Gap |
|---|---|---|---|---|
| Broad-leaf litter (new kind) | none (grass scans stand in) | PH `forest_leaves_03` (dense dry leaf litter, 2.30 m, 8K); `leaves_forest_ground` (dense autumn litter, 1.26 m); `dry_decay_leaves` (decayed litter, 2.00 m, 16K); `forest_leaves_04` (leaves and sticks, 1.50 m); aCG `Ground070` (leaves and roots, 2.6 m) | *Dry Leaves Ground 83 19* (id 3755350, 2 m, 8K, 2026, height map); 83 17 (3755336); 8085; 8089 | none. Pick two by the look; check that the autumn hues normalise to the litter's law colour |
| Needle litter (new kind) | none (`forest_leaves_02` is a mossy broad-leaf floor) | PH `forrest_ground_03` (pine needles and twigs, 2.00 m, ON DISK); `forrest_sand_01` (needles on sand, 2.00 m, ON DISK); aCG `Ground077` (pine, cones; size not stated) | *Dirt with Pine Needles* (210423; 2019, 4K, five maps, no roughness; an older generation) | none |
| Feather-moss carpet (new kind, after G8) | `Moss004`/`Moss003` (1.0 m, `plant_wet`'s *Sphagnum* role) | aCG `Moss001` (0.45 m), `Moss002` (size not stated): generic; whether pleurocarpous is unverified | none found ("feather moss", "moss carpet") | **BUY**: a boreal feather-moss carpet scan, ≥ 1.5 m |
| Reindeer-lichen mat (new kind, after G8/G9) | none | none (aCG "lichen": 0 results; PH `lichen_rock` is lichen on ROCK, 2.0 m, for the rock look later) | none found | **BUY**: a *Cladonia* lichen ground scan |
| Tundra mat (moss, lichen, sedge, dwarf shrub) | `sparse_grass` (grass tufts) | PH `rock_ground_02` (rocky ground with mossy patches, 3 m: a fellfield, mixed) | none found | **BUY** (or split into moss and lichen and let G9 mix them) |
| Herbs/ferns (after G10) | none | none (low herbs: aCG `Grass007` "lawn, moss, weeds") | *Plant Leaves Field* (1782624/1782643), *Lawn with Plants* (1782567): unchecked | Ferns and tall herbs are 3-D plants: the vegetation assets (B178 Q6). Only a low-herb mat is a texture |
| Flowering meadow (OUT, G12) | none | none (PH `flower_scattered_dirt` is jacaranda petals on dirt) | none found | if a law comes: **BUY** |
| Grass thatch / dormant grass (OUT, G11; season look) | none | PH `withered_grass` (dead grass, 2.0 m), `winter_leaves` (2.0 m, mixed) | — | — |
| Biological crust (OUT, G13) | none | none found | none found | if a law comes: **BUY** |

Search words for the buys: "reindeer lichen ground", "Cladonia moss ground scan", "feather moss forest floor", "tundra ground moss
lichen", "biological soil crust". Each licence is checked, packed and listed in THIRD_PARTY_NOTICES (B178 Q7). Fab/Megascans is not
held (B177).

## 7. Prices (EST unless marked)

| Item | Cost |
|---|---|
| Node law (G1–G6) | ~60 flops a node in `Gf`, beside `CoverClimate::cover`; nothing crosses; no generator or fine version |
| Node word (RGBA8 at 18²) | 1.3 KB a slot, ~8 MB on the card |
| `s_w` at the reference pixel | +123 MB (the ground split's R8 pair at its price); owed by B226 (3) anyway |
| Shader | the two kinds a class unchanged; the classes' sums ~10 ALU; −reads where a pixel is one class whole (ground split §3.4) |
| Textures | +2 layers for litter and +2 for needles now = ~+0.25 GB at 4K (63 MB a layer, ARITH: built29 3.35 GB / 53 layers); +4 later for moss and lichen |
| Purchases | the buy list's scans (CGAxis subscription first) |
| Work | bench + maps ~2 days; build + import ~3 days; renders ~1 day (EST) |

## 8. Risks

- **R1.** Meentemeyer's coefficients are second-hand. The law was fitted on forests and fails in deserts. Read the paper first.
- **R2.** `LL` and lignin are named Earth traits per plant type, read from GLOPNET/TRY and LIDET before the build. The game's form
  hides evergreen vs summergreen today (§3).
- **R3.** Taking the litter's area per mass as the leaf's ignores resorption, about 10–20 % [M]. It shifts `Λ` and matters only
  where `Λ < 3` (the tropics, the boreal).
- **R4.** Grass, scrub and savanna litter are overstated without fire and grazing laws, so they are OUT (G11).
- **R5.** No moss off saturated soil until G8. The boreal floors read needle litter, wrong for closed spruce stands. This is the
  largest believability risk of building the litter alone.
- **R6.** A mixed class (e.g. moss 0.5 / litter 0.5) can still read as camouflage at the scans' scale. The bench prints the share
  of dry-soil pixels where no kind passes 0.8. If it is large, a land field places the kinds instead (Q7 (b)).
- **R7.** The fold's covariance term and the inherited far closures (`ρ`, `s_w`) are measured, not argued (W16).
- **R8.** Seasons. A summergreen floor is mull-bare by late summer in parts of Earth, and the herbs come before leaf-out. The
  annual mean misses both, which belongs to the season look (G4's pulse) later.
- **R9.** Card memory grows (+123 MB `s_w`, +0.25–0.5 GB of layers at 4K). The 2K setting (B178 Q8) is the fallback.

## 9. Bench and renders before any build

1. `floor_bench` (a bench example beside `soil_bench`): maps of `f`, LAI, AET, `k_d`, Λ and `c_ℓ` per land node on the three bodies
   (the moon: none; the desert world: the life word). Readings against Earth's forest-floor masses (Vogt 1986) and floor covers, never
   targets.
2. On the eight stands, the class shares and the composition per pixel. Measure: the pure-kind fraction (R6), and the fold's
   covariance in display levels at each rung swap (B227).
3. Renders at B226's stands and heights, before and after (`forest_30m`, `forest_1km`, `forest_10km`, `grass_30m`, `wet_2m`, 50 and
   300 km), and the ground pass's price at the walker and at 600 m.

## 10. Questions for the owner (each with a recommendation)

- **Q1. Under trees, is Cai's `f` no longer a drawn kind?**
  - It stays the crowns' fact: it feeds the litter (G1) and the floor's light (G6), and later the trees' assets.
  - **Recommend yes** (B227: no canopy imitation).
- **Q2. Are scrub's and desert shrubs' crowns assets, as trees are?**
  - **Recommend yes**, with their floor drawn. Grass and the tundra's mat stay ground kinds.
- **Q3. The litter law set** (G1–G5, Meentemeyer's AET, `LL` and lignin by plant type as named Earth traits).
  - **Recommend adopt, bench first**, the papers read at source before the build.
- **Q4. Moss and lichen off saturated soil.**
  - (a) A read-only study of LiBry and of the moss–light–litter models, then bench.
  - (b) None until then.
  - **Recommend (a) beside the litter's build.** If the litter must be drawn first, say so for the boreal floors (R5).
- **Q5. Herbs.**
  - (a) Cai's light limit on the floor's light (an inference, needs your word).
  - (b) Research published understory–light relations first.
  - (c) Out until the vegetation assets.
  - **Recommend (b), then (a) only if nothing general exists.** Ferns and tall herbs belong to the assets either way.
- **Q6. Forbs and flowers.**
  - **Recommend OUT until a share law exists** (as B178 Q9). Flowering as a season look when phenology is built.
- **Q7. Placement inside a class.**
  - (a) The scans' heights in the stacking order (B218, the coverage kept).
  - (b) A rank of a 16 m field (curvature or wetness index) keeping the node's amount, as B228 item 3 does.
  - **Recommend (a), with R6 measured.**
- **Q8. Textures.**
  - **Recommend importing now:** two broad-leaf litter scans (`forest_leaves_03`, plus `dry_decay_leaves` or CGAxis 83 19) and two
    needle-litter scans (`forrest_ground_03`, `forrest_sand_01`, on disk).
  - **Retire** `Grass002`/`Grass001` from `plant_broadleaf` and `forest_leaves_02` from `plant_conifer`.
  - **Add to the buy list:** a feather-moss carpet, a reindeer-lichen mat and a tundra mat.
- **Q9. The season (deciduous litter's pulse, the herbs' spring, the grass's dormancy).**
  - **Recommend with the season look**, after this step.

**Sources consulted here.**
- Poly Haven's API records [S]: `forest_leaves_02/03/04`, `forest_floor`, `forrest_ground_01/03`, `leaves_forest_ground`,
  `dry_decay_leaves`, `forest_ground_04/05/06`, `lichen_rock`, the terrain, natural and collection lists.
- ambientCG's API [S] (queries "leaves", "moss", "forest", "lichen", "needles", "flowers"; ids `ScatteredLeaves008/009`, `Ground070`,
  `Ground077`, `Moss001/002`).
- CGAxis records [S] (3755350, 210423 and the searches).
- Abstracts and quoting sources [2]: Meentemeyer 1978 (Ecology 59, 465); Gregory 1982 (Trans. ASAE 25, 1333) via WEPP's `covcal` and
  McCool; Startsev et al. 2008 (J. Veg. Sci.); Porada et al. 2013; Bonan & Korzukhin 1989 (Vegetatio 84, 31); Walker et al. 2005
  (J. Veg. Sci. 16, 267); Jameson 1967 (J. Range Manage. 20, 247); Rodriguez-Caballero et al. 2018; Wright et al. 2004 (Nature 428, 821).
