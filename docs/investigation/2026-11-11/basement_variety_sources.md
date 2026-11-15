# The basement's variety by law: gneiss, schist, migmatite, plutons, greenstones (B236): a sources study

Read-only study, 2026-11-11. No code was changed, built or run. It answers B236's "THE BASEMENT'S VARIETY (gneiss, plutons,
foliation; its scans on the buy list)". It builds on the cover doc's §4 (`docs/investigation/2026-11-10/
cover_and_basement_sources.md`), the fold doc's §5 (`folded_belt_structure_sources.md`) and the world-move design
(`docs/investigation/2026-11-11/world_move_outcrop_design.md`: S0's column, `rock_at`, Q7 "granite for now"). It was written
against B176–B236, `crates/terrain/src/strata.rs` (`Stratum`, `Province`), `crates/terrain/src/substance.rs` (`Material`),
`crates/bins/src/solve_copy.rs` (`CoverBases`: `risen`, `uplifted`) and `crates/surface-import/ground_materials.json`.

**Marks.** [S] read at source here or in the named earlier study. [2] second-hand. [M] from memory, to be read before anything
is built. ARITH a sum done here. EST an estimate. Earth's numbers are readings or named calibrations, never targets (B38).

---

## 0. In one page

1. **What the basement shows on Earth (readings).**
   - About a third massive plutons and two thirds foliated metamorphic rock (GLiM 7 % plutonic against 13 % metamorphic;
     Dürr 32 %) [2, cover doc §4.1].
   - The metamorphic part is gneiss, schist, migmatite and amphibolite, depending on how deep the rock once was.
   - Archean shields are granite–greenstone domes and keels: 70–90 % granite-gneiss, with a 120 km wavelength in the Pilbara
     [2].
   - Arcs leave batholith belts.
2. **The key law closes on S0's column with NO new data: a basement point's PALEODEPTH is `d_p = B(d) − h`.** ARITH, from the
   marker's own definition (`solve_copy.rs` `CoverBases`):
   - `B` starts at the first ground (C_pre = 0, B232 Q2) and rides every rock step, as a point in the rock does.
   - So the rock now at height `h` stood `B − h` under the starting surface.
   - Its temperature then follows the geotherm, and its pressure is `ρ g d_p` on the body's own g. The metamorphic grade, and
     with it slate → schist → gneiss → migmatite, or greenstone → amphibolite, is a function of `d_p`.
   - The isograds are the level sets of `B − h`, smooth as the drawn ground (Catmull–Rom, world-move §4.1). They need no
     lattice (B233).
3. **What the solve cannot know is the history BEFORE its first land.** Old shields exposed their deep levels in orogenies
   the solve does not run. The game's old plains erode only since their raise (B45/B46) and lose a few hundred metres, so they
   would read unmetamorphosed granite. That is today's B232 Q7 interim. The cure is a named reading of the shields' exposure
   depth (Galer & Mezger 1998 [2]), with a T9 scatter for the unrecoverable history (Q3).
4. **Plutons have two lawful placements.**
   - **Arc batholiths.** An arc stands where the slab reaches 65–130 km depth (England et al. 2004 [2]). At the game's 23°
     interface (B59) that is 153–306 km from the trench (ARITH). They are emplaced 5–15 km down [M] and exposed where `d_p`
     reaches the roof.
   - **Old shields.** A seeded 3-D pluton field (T9 identity), at Rickard's 65–90 km spacing [2] with Cruden & McCaffrey's
     thickness law [2], cut by the same `d_p` plane.
5. **Greenstone belts need a fact the game does not ship.** They are Archean-only: the hot mantle's komatiites [M]. They need
   the plate's raise age (the reworking law, solve state) and a named Archean end until a mantle-temperature law exists.
   That is an SL6 ask: 1 B a node, or per plate (Q6).
6. **Foliation strike.**
   - In belts it comes from S0's `d_b` gradient (the world-move Q4: S0 measures the derived strike's error).
   - In shields it is a per-region T9 draw (the cover doc's Q6, still unruled).
   - Around domes it wraps the dome.
   - The dip is steep (60–90°, fold doc §7.2). It is never horizontal: B226 (2) is kept.
7. **Textures and colours.**
   - No CC0 or CGAxis scan is LABELLED gneiss, schist, migmatite or amphibolite (searched [S]). CGAxis tags are machine-
     written. AI-generated "gneiss" textures exist and are REFUSED, since they are not scans (B227).
   - A gneiss candidate by look only is Poly Haven `tiger_rock`. Note that the library's BASALT layer is Poly Haven
     `dark_rock`, which Poly Haven tags "metamorphic" (a reading to check).
   - The law colours of gneiss, schist and amphibolite are OWED: the ECOSTRESS host refused this session (HTTP 403).

## 1. What Earth's basement exposes (readings)

| Terrane | What a hillside shows | Numbers | Source |
|---|---|---|---|
| Shield gneiss | grey banded orthogneiss and paragneiss, steep foliation, sheet joints on domes | 2/3 of crystalline outcrop | GLiM, Dürr [2, cover doc §4.1]; Martel [2] |
| Plutons | massive granite, granodiorite, tonalite; inselbergs and domes | ~1/3; Archean arrays 65–90 km apart; `T = 0.6·L^0.6` km | Rickard [2]; Cruden & McCaffrey 2001 [2] |
| Granite–greenstone (Archean) | gneiss domes with dark greenstone keels (metabasalt, komatiite, banded iron) | granite-gneiss 70–90 %; dome wavelength 120 km, amplitude ≥ 15 km | Thurston 2015 [2]; Van Kranendonk et al. 2004 [2] |
| Orogen interiors | slate → phyllite → schist → gneiss → migmatite with depth | at ~30 °C/km: slate 5–10 km, phyllite 10–15, schist 15–20, gneiss 20–25 | Earle 2019 [2, fold doc §5.2] |
| Arc batholiths | continuous plutonic belts beside the old arc | the slab under arcs 65–130 km deep | England, Engdahl & Thatcher 2004 [2] |
| Mafic basement | greenschist (chlorite-actinolite) → amphibolite (hornblende-plagioclase) | the same depths as above, on a basalt protolith | [M] Spear 1993; Bucher & Grapes 2011 |

## 2. The laws and their inputs

| # | Quantity | Law / form | Calibration | Mark |
|---|---|---|---|---|
| L1 | Paleodepth of a basement point | `d_p = B(d) − h + E_pre` (B the column's base, Catmull–Rom; `E_pre` the exposure before the first land) | `E_pre`: Q3 | ARITH from the marker's definition [S code] |
| L2 | Temperature at `d_p` | (a) a regional gradient `T_s + G·d_p`; (b) conductive with radiogenic heat `T = T_s + q_m z/k + (A₀h_r²/k)(1 − e^{−z/h_r})`; (c) thermal relaxation of a thickened crust (England & Thompson 1984) on the belt's own thickening | (a) G 25–30 °C/km (Earle); (b) q_m, A₀, h_r, k named Earth; (c) the law itself | (a) [2]; (b) Turcotte & Schubert [M]; (c) [M] |
| L3 | Pressure | `P = ρ_c·g·d_p` | g the charter's; ρ_c 2 800 named | law |
| L4 | Grade → rock | facies by (T, P): greenschist ~300–500 °C, amphibolite ~500–700 °C, wet granite solidus ~650–700 °C (migmatite), granulite > ~750 °C | the published P–T grid (mineral thermodynamics, not Earth's history) | [M] Spear 1993; Yardley 1989 |
| L5 | Protolith | felsic continental against mafic oceanic: the interpolated oceanic indicator (world-move §4.1 step 4). Pelitic or psammitic paragneiss share of OLD basement: history | para share: named reading or T9 | [S] design; para share [M] |
| L6 | Arc position | the arc over the slab at depth H: `x_arc = H / tan δ` | H 65–130 km (England 2004); δ the game's 23° interface (B59) | [2]; ARITH 153–306 km |
| L7 | Pluton body | tabular, `T = 0.6·L^0.6` km; roof at the emplacement depth | z_e 5–15 km [M]; the plan size distribution named | [2]; [M] |
| L8 | Shield pluton field | hashed 3-D point process (B83's Poisson-disk machinery, the body's frame, chart-free) | spacing 65–90 km (Archean, Rickard); share ~1/3 (GLiM) | [2] |
| L9 | Greenstone keels | dome-and-keel cells (a hashed cellular field), keels along cell margins at the keel share | wavelength ~120 km; keels 10–30 %; Archean = raise age older than a named end | [2]; Archean end [M] |
| L10 | Foliation | strike from the belt's boundary-distance gradient, or a per-region T9 draw; dip 60–90°; band spacing ∝ h(1 − e) in belts | fold doc §7.2 | [S] fold doc |

**Why L1 is exact under the column's rules.** A rock step moves the ground and `B` alike (`CoverBases::rock`). A surface step
moves the ground alone. So `B − z` at a node grows exactly by what erosion took off the basement since the first land. A point
at height `h` rode the same rock steps, so its depth under the start surface is `B − h`.
- Caveat 1: a RE-BASING (rock laid on bare basement) resets `B` to that ground. Later re-exposure then counts only from there,
  an underestimate the bench must measure, or the column keeps the first base too (+2 B where re-based).
- Caveat 2: the fold lift does not move `B` (the décollement does not fold, world-move §4.1).

## 3. Each rock at a point (both hosts, inside `rock_at`)

For a point with `h < H_B` (basement, world-move §4.1 step 4):
1. Compute `d_p` (L1) and the grade class from ≤ 5 isograd depths. The depths are computed once per body from L2/L3 and stored
   in the head (a few bytes): no per-point transcendental.
2. Protolith:
   - mafic where the oceanic indicator passes 0.5, or inside a greenstone keel (L9);
   - else felsic, inside a pluton body (L7/L8) or the arc band (L6);
   - else the shield's gneiss (para share by Q5).
3. Rock by protolith × grade:
   - felsic: granite, then orthogneiss at amphibolite grade, then migmatite past the solidus;
   - mafic: basalt or gabbro, then greenstone, then amphibolite;
   - pelitic: slate, phyllite, schist, paragneiss, migmatite;
   - granulite OUT (rare, no scan).
4. Every contact (isograd, pluton margin, keel, the oceanic line) is the level set of a smooth 3-D field: Catmull–Rom `B`, or
   hashed 3-D bodies. So no node, tile or rung edge is drawn (B233). The fold lift F and the cover's units are unchanged.

**What the home planet would show (EST, to be measured in S0).**
- Old plains: `d_p` = `E_pre` plus a few hundred metres, so they are shields at the exposure Q3 sets.
- Young belts (windows 10–89 Myr, B216): `d_p` is the belt's own exhumation, perhaps several km at the crests. Whether any
  node reaches the schist field (≥ 15 km at 30 °C/km) is S0's reading.
- Andean margins: batholith roofs where the arc band crosses deep valleys.

## 4. What closes on what

| Item | On today's held fields (rows, province, charter, seed) | On S0's column (B232 Q1, SL6 yes on its measured size) | New fact or missing law |
|---|---|---|---|
| Paleodepth `d_p`, grade, isograds | no | **yes** (`B`) | `E_pre` (history: Q3); re-basing caveat |
| Temperature at depth | — | — | a BODY heat-flow law is missing; G named meanwhile |
| Pressure | **yes** (g) | — | — |
| Felsic / mafic protolith | **yes** (province) | the smooth oceanic indicator | — |
| Belt strike, internal zones | no | **yes** (`d_b`, `U_tec`, belt nodes) | — |
| Arc batholith band | no | `d_b` plus the belt flag | **+1 bit a belt node: the margin's kind (Andean/collision)**, or derived from the province |
| Shield plutons, domes | **yes** (seed, position) | their exposure by `d_p` | named spacing and size (cover doc Q6) |
| Shield strike | **yes** (seed draw) | — | T9 ruling owed |
| Greenstone (Archean only) | no | no | **the plate's raise age**: 1 B a node (8.87 MB raw; large uniform regions, coded EST ≪ 1 MB), or per plate in the head plus a plate byte; a mantle-temperature law missing |
| Old arcs on margins now inland | no | no | history: a T9 draw, or OUT |
| Deep metasediments of the column's own cover | no | no: the base does not fold, so young cover never goes deep | the max burial per package (new field) if ever needed |

## 5. Law colours (measured spectra, the law colours' fold)

| Rock | Spectra | Status |
|---|---|---|
| Granite / granodiorite (an orthogneiss's minerals) | ECOSTRESS granitoids, n = 11, [0.235, 0.219, 0.193] (law colours §3 note 2) [S] | held (the granite ROW also folds andesite and quartzite: [0.225, 0.202, 0.178]) |
| Banded gneiss, mica schist, amphibolite, migmatite | ECOSTRESS JHU whole-rock metamorphics: present [M] (the earlier fold used its slates `ward91/92`, phyllite `ward85`, quartzites `ward93/94`) | **OWED**: `speclib.jpl.nasa.gov/ecospeclibdata/` answered 403 this session. Read through the library's download form |
| Greenstone (chlorite-actinolite) | splib07 `Chlorite_Phyllite CU91-238A` (already in the shale row) [S]; splib07a minerals: Actinolite HS116/HS22/HS315, Chlorite HS179, Epidote [S, file list] | partial |
| Marble | the limestone row (25 limestones, dolostones and marbles) | held |
| Fallback | a mineral-mode areal mix of splib07a minerals (quartz, albite/andesine, adularia, biotite HS28/WS660, hornblende HS16, almandine) | weaker: a rock face is not a powder mix (grain size, Hapke). Use only if ECOSTRESS fails |
| Weathered against fresh | the libraries' rock chips are mostly fresh; weathered faces are darker (basalt: Y 0.094 fresh against 0.130–0.159 weathered) | the same caveat as the law colours' §5 |

## 6. Textures, and drawing the foliation

| Kind | CC0 (Poly Haven / ambientCG, records read [S]) | Bought | Verdict |
|---|---|---|---|
| Banded gneiss | PH `tiger_rock` (striped weathered rock, tagged "granite", 2.55 m, 16K): by look only | none labelled at CGAxis (its tags are machine-written: "basalt columns" on unrelated scans) | **BUY**; trial `tiger_rock` |
| Mica schist | none (PH `rock_06`, `rock_face_04` "striated": unverified) | none | **BUY** |
| Migmatite | none | none | **BUY** |
| Amphibolite / greenstone | none labelled (aCG `Rock031`, `Rock035` "black cliff": unverified) | CGAxis 6832 *Black Rock Cliff* (tagged basalt, unverified) | **BUY** |
| Granite outcrop | in use: CGAxis `grey_rock_78_84`, PH `rock_boulder_dry` | B178 Q7's buy list | as ruled |
| Marble (metamorphic) | in use: PH `marble_cliff_05` (limestone layer), others `marble_cliff_01–06` | — | held |
| "Gneiss" from aitextured.com | AI-generated, "free commercial" | — | **REFUSED** (not a scan, B227) |

ambientCG returns 0 results for "gneiss", "schist" and "lichen". Its granites are countertops. Poliigon and Textures.com were
NOT checked (venues for the buy). Fab/Megascans is not held (B177).

**The foliation in the drawing.**
- A banded scan must turn with the strike. The import records each scan's band direction (the height's structure tensor,
  beside B188's slope record).
- The chart-free projection (B176 Q13) turns its frame per pixel to the interpolated strike, so the bands run along strike on
  every slope. On a cliff they dip steeply.
- Price: one interpolated direction word a texel (the detail map's carriage) and a rotation per fetch (EST).
- A fixed-orientation projection would draw bands in one world direction everywhere: a straight-line defect (B233).

## 7. Prices (EST unless marked)

| Item | Cost |
|---|---|
| Recipe | `rock_at` +~10 integer ops for the grade (isograd depths per body in the head); the pluton and dome fields are hashed 3-D lookups (B83's machinery, ~27 cells a point); +5–10 % on a 16 m tile on top of the world-move's +5–15 % |
| Substances | +5 strata (gneiss, schist, migmatite, amphibolite, greenstone; codes 21–25, appended) and +5 materials (17 → 22). The SOLVES' erodibility unchanged if each takes its family's strength (granite's, basalt's): no world move from the look. Distinct strengths (gneiss and schist are anisotropic [M]) move the 16 m tiles |
| Data | none beyond S0's for grade, isograds, belts and shield plutons; +1 bit a belt node for arcs; +1 B a node (or per plate) for greenstones (Q6) |
| Textures | 5 kinds × 2 scans = 10 layers × ~63 MB ≈ 0.63 GB at 4K (ARITH from built29's 3.35 GB / 53 layers); the 2K setting a quarter |
| Bench | after S0: maps of `d_p`, grade, plutons and domes on three bodies; renders of a shield, a belt's crest and an arc margin from 2 m to orbit, inspected for straight edges. ~4–6 days |
| Build | ~1–2 weeks inside S2–S4, joining GENERATOR 30 only if benched by S1 (B232 Q8); otherwise drawing-only first (Q7) |

## 8. Questions for the owner (each with a recommendation)

- **Q1. The grade law (L1–L4).** Paleodepth from S0's base, the body's g, the facies grid. **Recommend adopt, bench in S0/S1.**
- **Q2. The geotherm.** (a) a named regional gradient, 25–30 °C/km (Earle); (b) the conductive radiogenic form with named
  constants; (c) England & Thompson's relaxation on each belt's own thickening (a law, research owed). **Recommend (a) now,
  (c) researched beside**, as the step toward a per-body heat law.
- **Q3. The exposure before the first land (`E_pre`).** (a) a named reading (the Archean shields' metamorphic pressures, Galer &
  Mezger 1998, read at source first); (b) a T9 history scatter per region around it; (c) zero (granite wherever the solve did not
  exhume: today's interim). **Recommend (b) on (a)'s value.**
- **Q4. Arc batholiths by slab geometry (L6/L7), +1 bit a belt node for the margin's kind.** **Recommend bench; the bit as an SL6
  ask on S0's measured size.**
- **Q5. Shield plutons, domes and the para-gneiss share as T9 identity draws with named spacing, size and shares** (the cover
  doc's Q6). **Recommend yes.**
- **Q6. Greenstones.** The plate's raise age crosses (SL6, 1 B a node or per plate), plus a named Archean end until a mantle-
  temperature law. **Recommend asking after S0 measures the coded size; OUT until then.**
- **Q7. New substances.** **Recommend drawing-only first**: each takes its family's strength, so no world move. Measured
  tensile strengths are read at source before they enter the solves.
- **Q8. Buy list (B178 Q7).** Banded gneiss, mica schist, migmatite and amphibolite/greenstone, natural faces ≥ 4K, the full
  PBR set. **Recommend buy; trial `tiger_rock`.** Check whether the basalt layer's `dark_rock` (tagged metamorphic) is basalt.
- **Q9. The foliation's turned projection (§6).** **Recommend a shader trial on the bench** before the scans are bought.

## Sources

**[S] read here or in the named study.** The cover doc §4 and §8, the fold doc §5 and §7, the world-move design §2–§4, the law
colours' §2–§3 (this repo). `solve_copy.rs` `CoverBases` (code). splib07a's ChapterM/ChapterS/ChapterV file lists (the public
mirror). Poly Haven records (`dark_rock`, `tiger_rock`, `lichen_rock`, `mossy_rock`) and its texture list; ambientCG queries;
CGAxis records 2880850, 3658800, 3137028.
**[2].** England, P., Engdahl, R. & Thatcher, W. (2004), *Geophys. J. Int.* 156, 377–408. Syracuse, E. M. & Abers, G. A. (2006),
*G³* 7, Q05017. Galer, S. J. G. & Mezger, K. (1998), *Precambrian Res.* 92, 389–412 (abstract). Cruden & McCaffrey (2001); Rickard
(abstract); Thurston (2015); Van Kranendonk et al. (2004); Hartmann & Moosdorf (2012); Dürr et al. (2005); Earle (2019) (all via
the cover and fold docs).
**[M].** Spear, F. S. (1993), *Metamorphic Phase Equilibria and P–T–t Paths*; Yardley (1989); Bucher & Grapes (2011);
Turcotte & Schubert, *Geodynamics*, ch. 4 (the radiogenic geotherm); England, P. C. & Thompson, A. B. (1984), *J. Petrol.* 25,
894–928; Herzberg et al. (2010) (komatiites and mantle temperature); emplacement depths of batholiths; the Archean end at 2.5 Ga.
