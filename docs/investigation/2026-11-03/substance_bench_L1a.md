# The substance laws at node scale — step L1's first slice (bench only)

> **What this is.** The first slice of step L1 of the surface design (`docs/investigation/2026-11-02/surface_design.md`
> §3.1–§3.2, §11; rulings B176–B179): the node-scale substance laws as SHARE MAPS on three stored worlds of THE world, read
> by a new read-only bench, `crates/bins/examples/substance_bench.rs`. No game change, no world change, nothing crosses.
> The worlds were exported with the cluster down by the sanctioned tool (`planet_stand store-get`, key `0x42bee4c53f2cbdda`,
> generator 28): the home planet `Planet(4030111653607004909)` (digest `[0xddad33b972ca7ebb, 0xfcb3cec06fe711ba]`), the
> desert world `Planet(17782101822166660494)` (`[0x10d5008d63b7a94d, 0x7fe89836ed8dd6a8]`) and the home moon
> `Planet(2918819812335288845)` (`[0xcf14c6a7e4fed8fc, 0xe4a4521426c98f19]`). The exports were deleted after the runs
> (each takes about a second to make again).
>
> **Marks.** [V] read at its source in this session; [B] the record second-hand; [M] memory; UNVERIFIED; MEASURED (this
> bench's output); ARITH.

## 1. How to run it, and where the outputs are

```
VD_REALM_STORE=$TMPDIR/vd-devcluster/realms/slot-8/realm-planet-<ID>.redb \
  cargo run --release -p vd-bins --example planet_stand -- store-get <ID> <ID>.art
cargo run --release -p vd-bins --example substance_bench -- body <ID> <ID>.art OUT_DIR TAG
```

The censuses and maps of this run sit in the session's scratchpad (outside the repo):
`…/scratchpad/substance/{home,desert,moon}.txt` and `…/scratchpad/substance/maps/<tag>_{material,soil,rock,weathering,
alpha,rise}.png` (even longitude–latitude, 1 440 × 720, about 3 MB in all). A run costs 1–4 s per body.

**The material palette** (the design §6.1's sixteen, `ground_material_picks.md`): 0 basalt/gabbro, 1 granite/andesite/
quartzite, 2 sandstone, 3 limestone/marble, 4 shale/slate, 5 weathered rock face (the PATCHY term), 6–9 the four soils
(young-stony, moderate, developed, strongly weathered), 10 gravel/scree, 11 alluvium/mud, 12 sand, 13 salt crust (playa),
14 regolith, 15 glacier ice; the colours are printed by running the bench with no arguments. The other maps: `soil` 1 cm …
10 m on a log ramp (near-black: no soil); `rock` green soil-mantled, orange patchy, light grey rock-dominated, magenta playa,
cyan ice; `weathering` and `alpha` 0 … 1; `rise` U 10⁻⁵ … 10 mm/yr on a log ramp (white the threshold, dark red flats, red
sinks); water blue-grey.

## 2. The laws as built, their constants and sources

| # | Law as applied | Constants (source, mark) |
|---|---|---|
| U | The joint law read backwards, as `fine/l2.rs` `flow` reads it: `U = K·Q·S^n` over the node's link to its receiver; `Q` = the rows' rain × `area_m2` accumulated over the rows' receivers (the LAW'S water, `Q = A·R`, B51); `S` = drop to the receiver's BASE (the sea's or lake's level where the receiver is water, B94's base level) over `chord_m`; read only where `0 < S < tan 35°` and `Q > 0` | `JOINT_K_LP` 2.2·10⁻⁹ m⁻², `JOINT_N` 2.2 (Adams et al. 2020, Bhutan/Nepal; the generator's own); `TAN_REPOSE` 0.70 (Burbank 1996, the generator's) |
| N2 | Manabe 1969's bucket on the annual means: in its steady year `AET = min(P, PET)`, so `α = min(1, P/PET)` — the field capacity drops out at the annual scale | PET: the chain's own Priestley–Taylor, READ BACK from the row's aridity byte (`PET/P` on the UNEP axis 0.5 … 20, `climate::ARIDITY_*`); runoff by the generator's Turc–Pike form |
| N3 | West, Galy & Bickle 2005: `W = min(χ·ε, W_k)`, `W_k = K·(ε/ε₀)^a·(q/q₀)^b·exp(−E_a/R·(1/T − 1/T₀))` (their Eq. 2 and Eq. 7, the C = 0 fit); the degree `W/(χ·ε)`; `ε = U·ρ` | χ 0.08 ± 0.02; K 2.82 ± 0.39 t km⁻² yr⁻¹; a 0.37 ± 0.09; b 0.73 ± 0.20; E_a 63 ± 14 kJ/mol; ε₀ 412 t km⁻² yr⁻¹, q₀ 1 506 mm/yr, T₀ 11.1 °C (the data set's log means) — all **[V]** (the paper's text, Table 4); ρ 2 800 kg/m³ (the generator's `CONTINENTAL_CRUST_DENSITY_KGM3`) |
| S1/N4 | Heimsath et al. 1997's transient `h = h₀·ln[P₀/E + (1 − P₀/E)·e^(−E·t/h₀)]`, `h₀·ln(1 + P₀t/h₀)` as `E → 0`, never below nought; `E = U`; `t` = the body's age (B179 Q1's NAMED INTERIM), 5.00 Gyr on all three bodies | P₀ 77 m/Myr, h₀ = 1/0.023 cm⁻¹ = 0.43 m (Tennessee Valley) **[B]** — the record (0.08 mm/yr, k 2–4 m⁻¹) agrees; the primary table UNVERIFIED. (The design's example used 0.05 mm/yr and 0.5 m — the Bega Valley's numbers, Heimsath 2000 [M].) |
| S2 | Node part only: soil-mantled under `E/P₀ = 1` (Heimsath's steady soil exists), PATCHY for `1 ≤ E/P₀ < 2`, rock-dominated past 2 (DiBiase, Heimsath & Whipple 2012; Heimsath, DiBiase & Whipple 2012); the threshold links (`S ≥ tan 35°`) rock | The "~2·P₀" is the design's [V] reading; the patchy band's SPLIT is not computed — both primaries were behind access walls in this session (UNVERIFIED) |
| N5 | A CLOSED basin = the rows' own drainage ends at a land or lake sink, not the sea (the receivers follow the budget's water, B8/B9); water reaches it (Q at the sink > 0); its FLOOR = its sink and its flats (`S ≤ 0`), dry → playa | Salt versus clay needs the groundwater depth: OUT (§3.5); one material, "salt crust (playa)" |
| N6 | Shoemaker & Morris 1970's overturn with the generator's production (`craters.rs`: Neukum's chronology, `N(>D) ∝ D⁻²`, the 5 % saturation it keeps) | [M] for the overturn construction (the primary not opened); the generator's constants as coded |
| Ice | The row's ICE facies bit (`FACIES_ICE`) | — |
| S6 | One term each; the rock kind from the province byte as the expectation of the generator's bed draw (`cell.rs` `bed_rock`: a bed hashed hard or soft, half each — W5's assumed half — and an even pick in each pair, so each of the province's four rocks a quarter); the soil kind by the quarter of West's degree | The quarters are a DRAWING binning (the design: a continuous law tint within each soil material), not a law |

## 3. The census per body (MEASURED; Earth's numbers beside are READINGS, never targets)

### 3.1 The home planet (land 22.5 % of the globe, 113.9 M km²; lakes 0.19 %)

- **U** read on 96.04 % of the land; UNDEFINED at sinks 0.05 %, at flats 3.91 %; no threshold link at 8 km. U where read
  (mm/yr): p10 9.65·10⁻⁵, p50 1.02·10⁻³, p90 4.60·10⁻², p99 0.388 (P₀ = 0.077). `E/P₀`: < 0.01 on 41.35 % of the land,
  0.01–0.1 on 33.47 %, 0.1–1 on 15.15 %, 1–2 (patchy) 2.83 %, ≥ 2 (rock) 3.23 %. With the macro sweep's erodibility share
  the median moves 6 % (1.08·10⁻³). Check of units and tree: the budget's water (the row's discharge) over the law's rain ×
  area is 0.04 / 0.13 / 0.21 (p10/p50/p90) — always under one, as it must be.
- **N2** α: p10 0.30, p50 0.59, p90 0.79; α < 0.65 on **64.5 %** of the land (Earth's drylands, P/PET < 0.65: ≈ 41 %, MEA
  2005 [B]); the axis' wet end (α = 1 exact) 0.2 %, its dry end 0 %. The interiors of both large continents are the dry
  core (`home_alpha.png`), the south polar land the wettest (the 55° tilt's warm summer pole, B148).
- **N3** degree: p10 0.03, p50 0.29, p90 1.00; at the transport limit 17.7 % (of which 1.6 % the flats' `ε → 0` limit);
  kinetic (< 0.25) 44.3 %. The dry interiors are kinetic because their runoff is small (`W_k ∝ q^0.73`), the wet coasts and
  islands leached. Under 0 °C annual mean: 1.1 % of the land (an extrapolation of West's fit there).
- **S1** soil (t = 5 Gyr): p10 0.24, p25 1.16, **p50 1.90**, p75 2.33, p90 3.05, p99 5.95 m; none 6.0 %, < 0.1 m 1.3 %,
  0.1–0.5 6.6 %, 0.5–1 7.2 %, 1–2 33.4 %, 2–5 40.4 %, ≥ 5 m 2.7 %. The `E → 0` limit on flats and sinks: 5.95 m at 5 Gyr
  (2.25 / 3.25 / 4.25 / 5.25 m at 1 / 10 / 100 / 1 000 Myr — the interim t_L moves it by under a factor of two, ARITH). Earth:
  upland hillslope soils mostly 0–2 m, lowland sediment tens of metres (Pelletier et al. 2016) [M] UNVERIFIED.
- **S2** bare rock **3.20 %** (patchy as soil) … **6.01 %** (patchy as rock) of the land; today's `(S/1.25)²` read on the 8 km
  slope gives 0.018 % — the pixel rule says nothing at node scale, so Q10's comparison needs the fine tiles (L2). Earth: bare
  and sparse land (rock, sand, salt) ≈ 15 % of the ice-free land (GLC2000) [M] UNVERIFIED.
- **S6** the shares (mean | dominant): granite group 1.49 | 2.98 %, sandstone 0.05 | 0, limestone/marble 0.46 | 0.21, shale/
  slate 1.19 | 0, weathered rock face 2.81 | 2.81, soil young 38.24, moderate 17.57, developed 10.88, strongly weathered
  24.86, salt (playa) 2.35, ice **0.09 %** (Earth ≈ 10 % [M]); the sum is 1.000000. The provinces under the land: basement
  82.7 %, folded belt 6.9 %, shelf 8.4 %, rift basalt 1.1 %, deep sediment 0.9 %. Earth's soil orders [M] UNVERIFIED: young
  (Entisols + Inceptisols) ≈ 26 %, strongly weathered (Ultisols + Oxisols) ≈ 16 % of the ice-free land.
- **N5** 1 106 land sinks; 17.2 % of the land drains to a closed basin (Earth's endorheic land ≈ 18–20 % [M]); the playa
  floor 2.35 %.

### 3.2 The desert world (no water, 168 kPa of air; land 100 %, 677.6 M km²)

- **U** never read: flats **47.48 %** of the land, sinks 0.40 %, slopes with no water 52.12 %. By B179 Q1 the start ground
  stands where no water reaches, so `E = 0` by law — the read is undefined, the lowering is not.
- **N2** α = 0 everywhere (no rain; the aridity byte 255). N3, S1: no water, no soil and no weathering.
- **S6** bare rock 100 %: granite group 20.81 | 39.41 %, sandstone 28.09 | 56.19 %, limestone/marble 23.28 | 0, shale/slate
  24.52 | 0, basalt 3.30 | 4.41 %. Provinces: basement 36.9 %, folded belt 2.5 %, rift basalt 4.4 %, **deep sediment 56.2 %**.
- **N5** 46 960 sinks, every node in a closed basin, no playa (no water). Every law that would cover this body — sand seas,
  wind erosion, varnish, pavement — is OUT (B178 Q9, B179 Q5); the screened impacts' regolith is N6's undefined depth.

### 3.3 The home moon (airless, no water; radius 355 km, 27 744 nodes)

- **U** never read (no water 89.0 %, flats 8.55 %, sinks 1.88 %, threshold 0.56 %). Today's `(S/1.25)²` on its 8 km slopes:
  3.13 % (its crater walls).
- **S6** regolith 100 % (no air screens any impactor: the presence is the law's). Provinces: basement 40 %, deep sediment 60 %.
- **N6 UNDEFINED.** The generator produces `N(>1 km)` = 60.8 km⁻² at 5 Gyr and keeps its saturation 0.077. With `N ∝ D⁻²` the
  craters of every decade of size cover the same share of the surface — 0.279 at the kept density (219.9 produced) — so the
  overturn diameter is set only by the largest crater counted: D_ov = 91 m with D_max the radius, 4.2 m with D_max the
  lattice's floor (16 384 m), 0.26 m with D_max 1 km (ARITH). The law needs the small craters' steeper branch, which is B179
  Q2's size law (Neukum's polynomial, owed). Earth's Moon: maria ≈ 4–5 m, highlands ≈ 10–15 m [M]; Surveyor sites 2–15 cm
  to > 10 m (Shoemaker & Morris 1970's abstract) [B].

## 4. Where the design could not be followed, and why

1. **N2's season.** The rows hold annual means; the dry season and the field capacity's role (N4 → N2) need each season's
   water — the season record (B178 Q3, the climate record v10, L3). Until then the annual bucket, where the capacity drops out.
2. **PET is not stored.** It is read back from the aridity byte and the rain class; exact to the byte's step (≈ 1.5 % in the
   ratio) between the axis' ends, a bound at them (0.2 % of the home land at the wet end, where α = 1 exactly anyway).
3. **U's form.** The fine level's read omits the macro sweep's erodibility share (`solve.rs` `JointStep`); the substance needs
   the true lowering, which carries it (Q2 below). The 8 km slope is quantised at 1 m a link (1.2·10⁻⁴), so the gentlest
   plains read a rise at the word's floor; such nodes are the `E/P₀ < 0.01` class.
4. **U undefined** on flats and sinks (3.96 % of the home land): the soil there is the law's own `E → 0` limit and the degree
   its transport limit — stated, and these are the solve's DEPOSIT flats, the node-scale stand of S4's alluvium, which is a
   per-point law (the water map's belts, L2) and is NOT assigned here.
5. **S2's patchy split** is not computed (§2): its own term with bounds. Today's rule cannot be benched at node scale.
6. **S3** (scree) OUT — no cliff law; **S4, S5, S7, N1** are not in this slice (per point, or the cover's).
7. **N5's evaporative floor** is the terminality of the budget's own drainage; the lake record holds no evaporation word.
8. **N6** undefined (§3.3); the moon's depth map is empty by law, not by a stand-in.
9. **The rock kind** is the province's NEAREST NODE (`sample_province`): 8 km squares of rock until the outcrop rule C14.

## 5. Defects found in the stored data

1. **Marine sediments on dry bodies.** The desert world (water 0 km³) names 56.2 % of its land DEEP SEDIMENT (shale,
   sandstone, limestone — rocks laid in water) and the moon 60 %; with the basement's marble, limestone/marble is 23.3 % of the
   desert world's surface. The province law reads the crust share and never the body's water.
2. **The desert world's flats.** 47.5 % of its land links are exact flats at the 1 m word: B59's first-land flats stand where
   no water ever reworked them. The fine level on dry bodies (B178 Q14, B179) inherits them.
3. **The home planet's ice**: the ICE facies on 0.09 % of the land (G-ICE's reading; registered, not judged here).
4. **The playa speckle**: single-node playas through the east continent's closed basins are the deposit's one-node lines in
   filled flats (B114's registered interim), visible in `home_rock.png`.
5. **The inputs the post-pass needs are not stored**: U (read back here), t_L (B179 Q1: the next generator change), the PET
   (the chain at load, B109). L2's post-pass must take each from the shard's own state.

## 6. Questions for the owner (each with a recommendation)

- **Q1 — The patchy band's split.** (a) RECOMMENDED: the published exposure relation of DiBiase 2012 / Heimsath 2012 opened
  at its source and benched before L2; (b) keep the band its own "weathered rock face" term with the bounds (3.2–6.0 % on the
  home planet).
- **Q2 — The rise the substance reads.** (a) RECOMMENDED: the macro sweep's own form, with the rock's erodibility share (the
  lowering the rows were solved with; +6 % at the median); (b) the fine level's form without it. Either way the fine level's
  omission is registered for its own review.
- **Q3 — The four soil materials.** (a) RECOMMENDED: the quarters of West's degree as the drawing's binning, the degree itself a
  continuous tint inside each (the design §6.1); (b) another binning the owner names.
- **Q4 — The airless regolith's depth.** (a) RECOMMENDED: no depth until B179 Q2's crater size law lands (the share is regolith
  meanwhile); (b) a named interim depth — a stand-in, refused by B178 Q9 unless the owner rules it.
- **Q5 — Marine provinces on dry bodies.** (a) RECOMMENDED: register it and cure it at the next generator change (the
  province law reads whether the body ever held water); (b) keep it as a seed identity choice.
- **Q6 — The landscape's time.** (a) RECOMMENDED: the body's age stays B179 Q1's interim (the flats' soil moves under a factor
  of two between 10 Myr and 5 Gyr); (b) none.
- **Q7 — N2's dry season** with the season record (L3): RECOMMENDED yes, in the same step as the snow line.
- **Q8 — Salt versus clay** in the playa: RECOMMENDED one "salt crust (playa)" material until the groundwater law.
