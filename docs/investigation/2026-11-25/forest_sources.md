# The forest by law: stand density, sizes, pattern, species and the far look — sources (2026-11-25)

Read-only research for ruling B285 item 1, against what the game holds: `terrain/src/substance.rs` (BIOME1, TREELIM, Cai's
`fapar_max`, `CoverClimate`), `substance/floor.rs` (Beer's LAI, `floor_transmittance`), `client/src/ecotone.rs` (per 16 m
cell), `terrain/src/fine/points.rs` (hashed Matérn II points) and the first try `client-render/src/try_trees.rs`. Marks: [S]
read in the source (full text, a model's code or documentation), [2] second-hand (an abstract, a record, a later paper), [M]
from memory, to read before any build, [A] an inference or arithmetic here.

**Finding.** (1) A stand's density is closed by geometry: Reineke's `N ∝ D^−1.605` is the crowns tiling the ground
(LPJ-GUESS derives its crown law `CA = k₁·D^1.6` from it), so the density can come from the cover law's own share and the crown
size, and Reineke's line becomes a reading. (2) Size follows water, not the asset: Klein's canopy height rises with `P − PET`.
Jucker's global `D = 0.557·(H·CD)^0.809` with LPJ-GUESS's `H = 40·D^(2/3)` gives the pack's 20 m fir an 8.5 m crown.
(3) The size spread follows mortality over growth: an exponential (de Liocourt) curve in a steady stand, a Weibull peak after a
fire, the landscape's mix by Van Wagner's fire cycle. (4) Mature conifers stand regular at short range only where
density-dependent thinning acts (young stands), random to clustered in old growth. The game already holds the generative
model, Matérn's hard-core process. (5) No published climate limit separates fir/spruce from pine: LPJ-GUESS's global BNE and
BINE share one envelope and differ only in shade tolerance. Pine wins by drought tolerance and by fire. (6) The far look closes:
Li & Strahler's four components over a Boolean crown field, from the same λ, crown and sun the near trees use. (7) Snags close
as mortality × standing time (~10–15 % of stems). Saplings close by LPJ-GUESS's forest-floor establishment.

## 1. Stand density and how it follows mean size

- **Reineke 1933** [S, as Vacchiano et al. 2013 eq. 1 states it]: `SDI = N·(QMD/25.4 cm)^1.605`; the maximum line is
  `N_max = SDI_max·(QMD/25.4)^−1.605`.
- **Norway spruce, montane central-southern Europe** (Vacchiano et al. 2013) [S]:
  - Fit and result: 28 regions, 1 609 even-aged pure plots (98th percentile of `SDI_sum`), 82–2 230 m; `SDI_max = 1461`
    trees/ha, slope −1.497 (CI −1.671 to −1.324, which includes −1.605); regions 755–2 653 (CV 26 %).
  - Earlier estimates they cite: Germany 1 609 (Pretzsch 2005), Austria 1 571 and 1 547, NE Italy 1 380.
  - Long 1985's lines: 25 % of `SDI_max` is crown closure, 35 % the onset of competition, 60 % severe competition.
  - The mature-stand boundary is convex at large sizes: `QMD = (a·N_max + b)^c` (a 3330.1, b 185.16, c −0.0656).
  - Site quality sets only how FAST a stand moves along the line, not the line itself (Jack & Long 1996).
- **The slope differs by species** (Pretzsch & Biber 2005, 28 fully stocked plots) [2]: beech −1.789, spruce −1.664,
  Scots pine −1.593, oak −1.424. Only pine matches −1.605.
- **What sets the line.** Aridity (De Martonne's index) moves both intercept and slope in Scots pine and beech (Condés et al.
  2017, 9 911 plots) [2]. `SDI_max` falls as the stand's mean wood specific gravity rises (Woodall et al. 2005) [2]; the
  fitted form is unread.
- **Yoda 1963's −3/2** in mean mass against density [M] is the same law in other units [A]: with `M ∝ D^2.4`, `N ∝ D^−1.605`
  gives `N ∝ M^−0.67`. Westoby 1984 [M] urged the biomass form; Enquist et al. 1998 [M] give `N ∝ D^−2`.
- **LPJ-GUESS's crowding constraint** [S, `guess.pdf` §3]: `CA = k_allom1·D^1.6` is derived from Reineke's rule with the
  canopy shared equally (`CA = 1/N`).
  - Constants: `k_allom1` 150 for needle-leaved, 250 for broad-leaved; `H = k_allom2·D^(2/3)`, `k_allom2` 40 (`europe.ins`) [S].
  - Self-thinning: the trees' projective cover is held at Σ FPC ≤ 0.95 by "shading mortality" [S]. `crownarea_max` 40 m² is a
    CAP, which B23 refuses as a law.

**Recommended form [A].**
- Take the density from the cover law, not from `SDI_max`: a conifer node's crown cover `c` is its share, its trees' mean
  crown area is `A_c(H)` (§2), and the hard-core density is `λ = c/A_c`. The coarser rung then folds to the same share (B227),
  and Reineke's line is a READING for each stand.
- Worked example for the pack's fir (H 20 m, crown 8 m, `A_c` 50 m², D 35.6 cm by LPJ-GUESS): full closure gives 199 trees/ha
  (a 7.1 m square spacing), Long's crown-closure line (25 % of 1461) 212/ha, Reineke's `N_max` 850/ha. So the asset is a stand
  at crown closure, not at maximum density.
- The three published "closed" crowns disagree four-fold at D = 25.4 cm: Long's closure gives 27.4 m², LPJ-GUESS 16.7 m², and
  `SDI_max` tiling 6.8 m².

## 2. Tree size by climate and site; crown width from height

- **Klein, Randin & Körner 2015** (canopy height and `P − PET`, both at 1 km) [2, abstract]:
  - The mean `H_mean ≈ 19.3 + 0.077·(P − PET)`; the maximum rises ~5 → ~50 m and saturates near 45 m once `P − PET` passes
    ~500 mm. Boreal and disturbed forests fall short of their potential.
  - [A] If `P − PET` is in mm, the mean line passes 45 m at 334 mm: its unit and its fitted range must be read first.
- **Tao et al. 2016** (lidar heights and inventories) [2]: `P − PET` again the best predictor, but HUMP-shaped, peaking near
  680 mm. **Moles et al. 2009** (species' heights) [2]: the wettest month's rain the best single predictor (R² 0.256); the
  harsh-season variables predict poorly. **Simard et al. 2011** [2]: GLAS heights with seven climatic and remote-sensing
  covariates by random forest — a map, not a law.
- **Tallo** (Jucker et al. 2022, global database of 498 838 trees) [S], log–log fits by biome and lineage:
  - Gymnosperm exponents `H ∝ D^0.637`, `CR ∝ D^0.648`, `CR ∝ H^0.676` (angiosperms 0.537 / 0.597 / 0.708).
  - The `H–D` exponent falls with aridity (ρ 0.56): a 30 cm tree is 9.7 m (42 %) shorter at aridity index 0.5 than at 2.
  - The potential maximum height `log H ~ log D + log AI + P_season + T_mean + T_max + log AI:T_mean`; its coefficients are
    not in the text.
- **Jucker et al. 2017** (108 753 trees with D, H and crown diameter all measured) [S]: `D = 0.557·(H·CD)^0.809·e^(0.056²/2)`,
  D in cm, H and CD in m (eq. 6; RMSE 9.7 cm, bias −1.2 %); the group-specific coefficients are in Appendix S4 (unread).
  Height asymptotes in large trees while crowns keep widening.

**Recommended form [A].**
- The stand's top height: `H_max` from Klein's curve on the node's `P − PET` (both are in the climate record) — a reading where
  the fit's range ends, never a cap (B23). BIOME1/TREELIM already decides where trees stand; no published law shortens trees
  toward the treeline on the held fields.
- Each tree: D from `H = 40·D^(2/3)` (LPJ-GUESS), then `CD` from Jucker's eq. 6 inverted, `CD = (D/0.557)^(1/0.809)/H`. At
  H 20 m this gives D 35.6 cm and CD 8.5 m (the pack's 8 m); LPJ-GUESS's own crown law gives 6.1 m; Tallo's slope
  (`CD ∝ H^0.68`) has no intercept in the text.
- The packs' size classes are chosen by the drawn H; a model may be scaled within its own allometry.

## 3. The size spread in a stand; disturbance

- **Even-aged stands: the Weibull** [M] (Bailey & Dell 1973), `f(D) = (c/b)((D−a)/b)^(c−1)·e^(−((D−a)/b)^c)`; `c ≈ 3.6`
  is near-normal, `c < 1` a reverse J. **Uneven-aged stands: de Liocourt's geometric classes** `N_{i+1} = N_i/q` [2]; the
  constant `q` is Meyer's, wrongly credited (Gove 2016) [2].
- **The steady state that closes it** [A]: in McKendrick–von Foerster form, with constant growth `g` and mortality `m`,
  `n(D) ∝ e^(−m·D/g)`, so `q = e^(m·w/g)` for classes `w` wide (the demographic-equilibrium argument [2]: Coomes et al. 2003,
  Muller-Landau et al. 2006). Mortality: old-growth *Abies amabilis* 0.60 %/yr, young stands 4.42 %/yr (Larson et al. 2015)
  [S]; background mortality ~0.5–2 %/yr [2]. With `g` ~0.15 cm/yr [M], 5 cm classes give q ≈ 1.22.
- **The landscape's ages** (Van Wagner 1978) [2]: under a constant burning chance, `P(age > t) = e^(−t/FC)`, the mean age the
  fire cycle `FC = 1/p`; a 100-year cycle leaves 18 % of the land at 0–20 years.
- **The fire law LPJ-GUESS uses** (Thonicke et al. 2001; `guess.pdf` §4.7) [S; the PDF's digits came out reversed in
  extraction, to read again]: each day `p = e^(−π·(W/m_e)²)` (`W` the top soil's water share, `m_e` the litter's moisture of
  extinction); the season `s = Σp/365`; the burnt share `A = s·e^((s−1)/(0.45(s−1)³ + 2.83(s−1)² + 2.96(s−1) + 1.04))`, so
  `FC = 1/A`. Post-fire black spruce stays clustered 80–120 years (Silva Fennica 2013) [2].

**Recommended form [A].** Each stand draws its age from Van Wagner's law; where no fire law is built, the stand is old growth.
An old stand's sizes are the steady exponential `e^(−mD/g)`; a young stand's a Weibull peak about the mean size its age allows
on Reineke's line. Every input except `g` and the fire's `W` is a held field or a named calibration.

## 4. Spatial pattern and its generative model

- **Self-thinning makes the survivors regular in young stands only** (Larson et al. 2015) [S]:
  - Young *Abies amabilis*: mortality aggregated and density-dependent (crowded within 1 m), live patterns more uniform (P 0.001).
  - Old growth: mortality aggregated but density-independent, the live pattern unchanged (P 0.806).
  - Uniform survivors are reported for very shade-intolerant *Pinus banksiana*, and are "uncommon in many natural forests".
- **Old red pine:** mortality spatially random at every scale (Aakala et al.) [S, abstract]. **Dry mixed conifer** [2]:
  ponderosa pine random at every scale, Douglas-fir aggregated under 6 m.
- **Models:** Matérn's hard-core and cluster processes are forestry's standard (Stoyan & Penttinen 2000) [2]. Strauss:
  `f(x) ∝ β^n·γ^s(x)`, with `s` the pairs closer than `r` and `γ = 0` the hard core [M]. A mark-dependent radius: Goulard
  et al. 1996's influence radius is 5 × the stem diameter [2, spatstat `spruces`].

**Recommended form [A].** The mature trees: `fine::points`' hashed Matérn II with a MARK-dependent inhibition — a pair refused
closer than `κ·(CR_i + CR_j)`; seamless, the same bytes on both hosts, no new machinery. `κ` is the crowns' allowed overlap, a
named calibration owed (no measured `g(r)` read). Gaps and regeneration come from a Thomas cluster seeded in the gaps (§7), so
the pattern is regular at the crowns' scale and clustered beyond, as observed.

## 5. Choosing among the conifers (the packs: fir, forest/dwarf/beach pine; beech)

- **LPJ-GUESS's global PFTs** (`global.ins`) [S]: BNE ("boreal needleleaved evergreen", shade-tolerant: *Picea*, *Abies*) and
  BINE (shade-intolerant: *Pinus*) share ONE envelope (`tcmin_surv` −31, `tcmax_est` −1, `twmin_est` 5, `gdd5min_est` 500,
  fire resistance 0.3) and differ only in establishment and shading. TeNE (temperate needle-leaved, shade-intolerant like
  Aleppo pine): Tc −2…10 °C, GDD5 ≥ 2 000.
- **The European species** (Hickler et al. 2012 as coded in `europe.ins`; Sykes et al. 1996 noted in comments) [S code]:

  | Species (pack) | Shade | Tc min surv / est max (°C) | GDD5 min | Drought tol. | Fire res. |
  |---|---|---|---|---|---|
  | *Abies alba* (fir) | tolerant | −2 (Sykes −4.5) / 2 | 1 600 (Sykes 1 450) | 0.35 | 0.1 |
  | *Picea abies* | tolerant | −30 / −1.5 | 600 | 0.43 | 0.1 |
  | *Pinus sylvestris* (forest pine) | intermediate | −30 / −1.0 | 500 | 0.25 | 0.2 |
  | *Pinus halepensis* | intolerant | 3 / 9 (Tw ≥ 21) | 3 000 | 0.05 | 0.2 |
  | *Fagus sylvatica* (beech) | tolerant | −3.5 / 6 | 1 500 (Sykes 990) | 0.30 | 0.1 |
  | BES, boreal evergreen shrub | intolerant | — / −1.0 | 200 | 0.25 | 0.1 |

  The drought word is the soil water share under which establishment fails; lower means more tolerant [M, to read]. The shade
  groups' establishment: `est_max` 0.05 / 0.15 / 0.2 saplings m⁻² yr⁻¹, `α_r` 3 / 7 / 10, `parff_min` 0.35 / 2.0 /
  2.5 MJ m⁻² d⁻¹ [S].

**Recommended form [A].**
- BIOME1 (held) says CONIFER; within it, each species is kept by its `europe.ins` limits on the node's Tc and GDD5 (held) and on
  the growing season's bucket water (held, B221).
- Where spruce/fir and pine both pass, pine holds the share of stands younger than the shade-tolerant's takeover time `T_s`,
  `1 − e^(−T_s/FC)` (§3); pine alone holds the soils too dry for spruce's 0.43.
- The dwarf pine stands where TREELIM refuses trees but BES's GDD5 ≥ 200 passes. The beach pine has no law (the sandy coast is
  a guess, refused until one is found). The packs hold no spruce, so the fir plays BNE's shade-tolerant role (the owner's
  choice, below).

## 6. The far look of a forest: the trees' own fold (critical)

- **Gap probability** [M; Nilson 1971, Chen & Black 1992]: `P(θ) = e^(−G(θ)·Ω·L/cos θ)`, with `Ω < 1` for clumped foliage;
  Nilson's positive binomial (regular) and negative binomial (clumped) bracket the Poisson [M]. The game's Cai law is the
  unclumped `f = 1 − e^(−0.5·LAI)` [S code].
- **The Li–Strahler kernel** (MODIS ATBD; Li & Strahler 1992) [S form; symbols lost in extraction, the structure as the ATBD
  states it]: randomly placed spheroids with crown centre height `h` and vertical/horizontal radii `b`/`r`, viewed through
  `θ' = arctan((b/r)·tan θ)`. The overlap of a crown's sun and view shadows is
  `O = (1/π)(t − sin t·cos t)(sec θ_i' + sec θ_v')`, `cos t = (h/b)·√(D² + (tan θ_i' tan θ_v' sin φ)²)/(sec θ_i' + sec θ_v')`
  (clamped to [−1, 1]), `D² = tan²θ_i' + tan²θ_v' − 2 tan θ_i' tan θ_v' cos φ`.
- **The four components** [M; Li & Strahler 1985/1992, Chen & Leblanc 1997]: the sunlit visible ground
  `K_g = e^(−λπr²[sec θ_i' + sec θ_v' − O])`; the visible ground `P_v = e^(−λ·A(θ_v))`, the shaded ground `K_z = P_v − K_g`;
  the crowns' `1 − P_v` split sunlit/shaded (for a sphere by the phase angle); `R = K_c·R_c + K_t·R_t + K_g·R_g + K_z·R_z`.
  Li & Strahler 1985 treat conifers as cones [2].

**Recommended form [A], per far pixel, from the same λ, crowns and sun as the near trees.**
- A cone of base radius `r` and crown length `ℓ`, projected along zenith θ, covers `A(θ) = πr²` if `d = ℓ·tan θ ≤ r`, else
  `A(θ) = r²(π − arccos(r/d)) + r·√(d² − r²)` (the hull of the base and the apex's shadow).
- The visible ground `P_v = e^(−λ·A(θ_v)·(1 − τ̄))` (`τ̄` the crown's own gap, Beer with Ω); the sunlit visible ground
  `K_g = e^(−λ[A(θ_v) + A(θ_s) − O])`, with O from the kernel (or the cones' exact overlap); the canopy's share split by the
  sun's phase; the four radiances are the near drawing's own lit materials.
- Matérn II is not Poisson. Its second-order correction by inclusion–exclusion is
  `P_gap = 1 − λA + (λ²/2)∫g(s)·A∩(s)ds` (`A∩(s)` the overlap of two projections `s` apart), exact while no point lies under
  three crowns. Better: the nadir share is FOLDED EXACTLY from the placed trees (B227), and the angle law only tilts it,
  `P_v(θ) = P_v(0)^(A(θ)/A(0))`. Under `P_v(0) = 1 − c`, the forest seen from above reads the cover law's own share, and the
  rung switch carries no change.

## 7. Dead trees and the under-storey

- **Snags** (Nilsson et al. 2002, old-growth temperate and boreal forests) [2, abstract]: about 10 % of standing trunks are
  dead, more among the largest; about 30 % (20–40 %) of dead basal area stands; 10–20 living trees/ha over 70 cm (boreal ≥ 20
  over 40 cm).
- **Standing time** (Storaunet & Rolstad 2004, south-central Norway old growth) [2]: Norway spruce snags stand ~26 years
  expected, ~16 median, ~20 % over 48. **Fall rate** (Aakala et al. 2024, Fennoscandian inventories) [2]: persistence rises
  with size and climatic wetness and falls with the temperature sum.
- **Saplings** (LPJ-GUESS) [S]: establishment from `est_max`, `k`, `α_r` and the floor's share of potential NPP `F` (Fulton
  1991's form; symbols garbled in extraction, to read), limited by `parff_min` and the drought word (§5).

**Recommended form [A].** The steady snag share (Little's law) `N_snag/N_live = m·τ_s`: old growth's `m` 0.6 %/yr and `τ_s`
26 yr give 0.156, i.e. 13.5 % of the stems (Nilsson's ~10 %). The packs' Dead variants stand at that share, larger trees first.
Saplings: the floor's light `T = 1 − f` (held, `floor_transmittance`) against `parff_min`, their clusters in the Matérn gaps.

## What is missing

The diameter growth `g` from the game's productivity (no law read); `SDI_max` for *Abies*, *Pinus mugo*, *P. contorta*
(spruce's only [S]); Klein's unit and range, Jucker 2017's Appendix S4, Tallo's intercepts; a measured `g(r)` for `κ`; the
needle-leaved Ω (He et al. 2012 read only as a product guide); Li & Strahler's cone formulas at source; a takeover time `T_s`;
the top soil's daily water for Thonicke (the bucket is seasonal) and lightning; a beach-pine law; the snag papers' full texts.

## Choices the owner must make

1. **Density:** (a) the cover share over the crown (fold-consistent, B227; recommended), (b) Reineke's `SDI_max` (dense, narrow
   crowns, unlike the pack), or (c) Long's crown closure.
2. **Who plays spruce:** the packs' firs as BNE (recommended), or *Abies alba*'s own temperate envelope only.
3. **Disturbance:** Thonicke's fire on the bucket as a new law, or every stand old growth for now.
4. **Asset sizes** by allometry (choose the variant, or scale within it). 5. **Snags** drawn now (`m·τ_s`), or later.

## Sources

**[S].** Vacchiano, DeRose, Shaw, Svoboda & Motta 2013, Eur. J. For. Res. 132, 535,
https://research.fs.usda.gov/download/treesearch/44536.pdf. Smith et al., LPJ-GUESS documentation,
https://web.nateko.lu.se/lpj-guess/guess.pdf. `europe.ins` and `global.ins` (EC-Earth3's copy),
https://gogs.elic.ucl.ac.be/pbarriat/ecearth3/raw/master/sources/lpjg/data/ins/europe.ins. Jucker et al. 2017, GCB 23, 177
(Europe PMC PMC6849852). Jucker et al. 2022, GCB 28, 5254 (Tallo; PMC9542605). Larson et al. 2015, Ecology 96, 2855,
https://andrewsforest.oregonstate.edu/pubs/pdf/pub4944.pdf. Strahler et al. 1999, MODIS BRDF/Albedo ATBD v5.0,
https://lpdaac.usgs.gov/documents/97/MCD43_ATBD.pdf. Aakala, Fraver, Palik & D'Amato, CJFR (old red pine),
https://research.fs.usda.gov/download/treesearch/54979.pdf. The crates named above.

**[2].** Klein, Randin & Körner 2015, Ecol. Lett. 18, 1311 (https://edoc.unibas.ch/40002). Tao et al. 2016, Ecology 97, 3265
(https://www.pubmed.gov/27912007/). Moles et al. 2009, J. Ecol. 97, 923. Simard et al. 2011, JGR 116, G04021. Pretzsch &
Biber 2005, For. Sci. 51, 304 (https://agris.fao.org/search/en/records/65df68844c5aef494fe27e52). Condés et al. 2017, FEM
385, 34. Woodall, Miles & Vissage 2005, FEM 216, 367. Nilsson et al. 2002, FEM 161, 189 (https://lup.lub.lu.se/record/145587).
Storaunet & Rolstad 2004, CJFR 34, 376. Aakala et al. 2024 (https://jyx.jyu.fi/jyx/Record/jyx_123456789_61867). Van Wagner
1978, CJFR 8, 220. Thonicke et al. 2001, GEB 10, 661. Sykes, Prentice & Cramer 1996, J. Biogeogr. 23, 203. Hickler et al.
2012, GEB 21, 50. Gove 2016 (https://www.fs.usda.gov/nrs/pubs/jrnl/2016/nrs-2016_gove_001.pdf). Stoyan & Penttinen 2000,
Stat. Sci. 15, 61. Goulard et al. 1996 (spatstat `spruces`). Coomes et al. 2003, Nature 424, 7; Muller-Landau et al. 2006.

**[M].** Reineke 1933; Yoda et al. 1963; Westoby 1984; Enquist et al. 1998. Bailey & Dell 1973. Nilson 1971, Agric. Meteorol.
8, 25; Chen & Black 1992, AFM 60, 249. Li & Strahler 1985, IEEE TGRS 23, 705; 1992, IEEE TGRS 30, 276; Chen & Leblanc 1997,
IEEE TGRS 35, 1316.

## 8. Read at source for T0 (2026-11-26)

For B286's build; [S] = read in this pass (text, table, rendered figure or code); signed numbers read off the rendered pages.

### 8.1 Klein, Randin & Körner 2015 (Ecol. Lett. 18, 1311) — canopy height against `P − PET` [S, full text]
- Data: Simard et al. 2011's 1 km GLAS canopy-height map (2005; RMSE 6.1 m, r² 0.5 against 66 Fluxnet sites), forest pixels
  only (GlobCover 2009), H > 2 m. **`P − PET` is the year's sum of monthly `P − PET` in mm/yr**: P WorldClim, PET by
  **Hargreaves** (CGIAR-CSI), 1950–2000. Mean and maximum H per 1 mm bin; **fitted range −2 000 … +2 000 mm/yr** (Fig. 1a).
- Table 2, x = `P − PET` (mm/yr), H in m: eqn 5 maximum `−3.3e−14x⁴ + 6.3e−10x³ − 3.9e−6x² + 6.3e−3x + 44.4` (adj. R² 0.89;
  eqn 6, the max smoothed over 250 mm, `−5.4e−14, 9.4e−10, −4.9e−6, 4.2e−3, 58.1`, 0.80); eqn 7 mean `5.8e−14x⁴ + 7.2e−10x³
  [operator missing in print] 1.3e−6x² + 6.5e−3x + 20.1` (0.92) — a MINUS fits the plotted mean (11.6 m at −1 000, 26.1 at
  +1 000; a plus gives 45 m at +2 000 against ~30) [A]. Michaelis–Menten on the maximum: `H = 69·x′/(852 + x′)`, `x′ = x + 2 000`
  (69 m the observed maximum, 852 mm the half-height point; the caption omits the `x′` factor) [S text].
- **The abstract's `H_mean = 19.3 + 0.077·(P − PET)` cannot be per mm** (73 m at 700 mm where the paper's mean saturates at
  30 m): `19.3 + 0.0077·x` with x in mm/yr matches eqn 7 within 1 m over −1 000 … +1 000 [A] — 0.077 is per cm.
- Mean vs maximum: the MEAN is over every forest pixel at that x (disturbed and boreal included); a human footprint < 5 % raises
  it 3–4 m above 700 mm (Fig. 1c, no equation). The MAXIMUM rises 6 m (−2 000) → 40 m (−1 000) and holds ~45 m above +500.
  Boreal forests reach < 40 % of the water's maximum (temperature, not water); the mean's dip at −400 … −200 mm is boreal.
- For T0 [A]: top height = eqn 7 (or `19.3 + 0.0077·x`) on the node's `P − PET`, a reading past ±2 000; name the PET's form
  (Hargreaves overstates FAO Penman–Monteith by ≤ 101 mm/yr below 942 mm PET, understates above — Xu & Singh 2002 as cited).

### 8.2 Jucker et al. 2017 (GCB 23, 177) — stem from height × crown, by biome and lineage [S, text, Appendix S4, its R code]
- D cm, H m, CD m; trees D ≥ 1 cm, H ≥ 1.3 m, no plantations; least squares on 50 log-D bins; `D = α·(H·CD)^β·e^(σ²/2)`.
  Global eq. 6: α 0.557, β 0.809, σ 0.056 (RMSE 9.7 cm, σ_v 0.45); by lineage RMSE 8.1 cm, σ_v 0.35.
- Table S4 gymnosperms (α, β, CV %): Palearctic boreal 1.430, 0.649, 23.4; Palearctic temperate coniferous 0.974, 0.748, 25.2;
  Palearctic temperate mixed 1.004, 0.730, 25.3; Palearctic woodland 1.373, 0.717, 26.0; Nearctic boreal 0.815, 0.771, 49.4;
  Nearctic temperate coniferous 0.589, 0.817, 37.9. Beech's row (angiosperm, Palearctic temperate mixed) 0.694, 0.730. α is the
  MULTIPLIER (as an ln-intercept the rows would give a 20 m tree a 1.2–1.6 m stem) [A]; the rows' `e^(σ²/2)` is not given.
- No H–CD equation; CD by inversion `CD = (D/α)^(1/β)/H` [A]. At H 20 m, D 35.6 cm: CD 6.1 (Pal. temp. conif.), 7.1 (Pal.
  boreal), 6.6 (Pal. temp. mixed), 8.5 m (global). At H 20, CD 8 (the pack's fir): D 43.4 / 38.5 / 40.8 / 33.8 cm.

### 8.3 LPJ-GUESS `europe.ins` (Hickler et al. 2012's species) [S, code]
Hickler 2012 itself NOT reached (Wiley; HAL holds no file); its differing values are the file's `THdiff` notes. EC-Earth3's 3.0:
- Groups: `tree` `crownarea_max 40`, `k_allom2 40`, `k_allom3 0.67`, `k_rp 1.6`; `needle_leaved` `k_allom1 150`; `broad_leaved`
  250; `shrub` `crownarea_max 10`, `k_allom1 100`, `k_allom2 5`. Shade groups (`est_max` saplings m⁻² yr⁻¹, `parff_min`
  J m⁻² d⁻¹, `alphar`, `greff_min`): tolerant 0.05, 350000 (THdiff 1250000), 3.0, 0.04; intermediate 0.15, 2000000, 7.0, 0.06;
  intolerant 0.2, 2500000, 10.0, 0.08. `growth.cpp`: `height = k_allom2·diam^k_allom3` (m), `crownarea = min(k_allom1·diam^k_rp,
  crownarea_max)`.

  | `pft` (shade, zone) | tcmin_surv | tcmin_est | tcmax_est | twmin_est | gdd5min_est | drought_tol. | fireresist | longevity |
  |---|---|---|---|---|---|---|---|---|
  | `Abi_alb` (tolerant, temperate) | −2 (THdiff −4.5; Sykes96 −4.5) | −2 (THdiff −3.5) | 2 (THdiff "-2") | 6 (not implemented) | 1 600 (Sykes96 1 450) | 0.35 | 0.1 | 350 |
  | `Pic_abi` (tolerant, boreal) | −30 | −30 | −1.5 | 5 | 600 | 0.43 | 0.1 | 500 |
  | `Pin_syl` (intermediate, boreal) | −30 | −30 | −1.0 | 5 | 500 | 0.25 | 0.2 | 350 |
  | `Fag_syl` (tolerant, temperate) | −3.5 | −3.5 | 6 | 5 | 1 500 (Sykes96 990) | 0.30 | 0.1 | 500 |
  | `BES` shrub (intolerant, boreal) | −1000 | −1000 | −1.0 | −1000 | 200 (THdiff 300) | 0.25 | 0.1 | 50 |

  `BES` also `crownarea_max 3`, `k_allom1 20`, `k_allom2 5`. **No `Pinus mugo`**: `BES` is the file's dwarf conifer.
- **The drought word's direction [S]:** `parameters.cpp` "Drought tolerance level (0 = very -> 1 = not at all)"; `vegdynam.cpp`
  `establish()`: `if (pft.drought_tolerance > patch.soil.awcont[0]) return false;`, `awcont` "the average wcont over the growing
  season", `wcont` the layer's water "as fraction of available water holding capacity" (`guess.h`). LOWER = MORE TOLERANT: it
  establishes only where the growing season's mean upper-layer water share reaches its word (spruce 0.43, fir 0.35, beech 0.30,
  pine 0.25); the same function refuses `mtemp_min20` outside [`tcmin_est`, `tcmax_est`], `mtemp_max < twmin_est`, `agdd5 <
  gdd5min_est`; `tcmin_surv` bounds survival (20-year coldest-month mean).
- **LPJ-GUESS 4.0 differs** (Oberpriller et al. 2022, GMD 15, 6495, Table 1 [S]): `k_allom2` 60 (pine 30; a 20 m tree 19.4 cm,
  not 35.5); `drought_tolerance` "drought-limited establishment plus water uptake, 0 (total) to 1 (not at all)": spruce 0.48,
  pine 0.25, beech 0.39; spruce `tcmax_est` 3, `gdd5min_est` 350; pine `fireresist` 0.4. Version-dependent: T0 names ONE version.

### 8.4 The old-growth size structure [S unless marked]
- **The law** (Gove 2017, Forestry 90, 18, eq. 9): at steady state `n(d) = (R/g(d))·exp(−∫ m(d′)/g(d′) dd′)`; constant m, g give
  the exponential, `q = e^(m·w/g)` per class w.
- **Fraver et al. 2008** (JVS 19, 789; boreal Sweden 65°26′N, 550 m, 3 × 50 × 50 m, 18 yr; "trees generally do not form
  closed-canopy stands"): live ≥ 10 cm 609/ha (552–664), BA 30.3 m²/ha, 193 m³/ha; snags 51/ha; mortality 0.60 %/yr (≥ 10 cm),
  U-shaped (Fig. 1a, 5 cm classes 2.5 … 32.5, > 35: 0.77, 0.57, 0.34, 0.49, 0.09, 0.57, 1.28, 1.37 %); median BA growth (Fig. 1b,
  12.5 … > 35; none below 10 cm) 2.15, 3.5, 3.6, 5.4, 4.6, 4.0 cm²/yr → `g = 2·ΔBA/(πD)` 0.109, 0.127, 0.102, 0.125, 0.090, 0.064
  cm/yr [A]; *P. abies* stems per class on 0.75 ha (Fig. 1c, read off) 143, 99, 79, 65, 77, 66, 49, 52 — rotated sigmoid, q 1.20
  over 2.5 → 32.5 [A]; deaths 42 % standing, 44 % deadfalls, 14 % windthrow; snags added 1.9/ha/yr; oldest recruit 379 yr.
- **Zadná Poľana** (W Carpathian subalpine spruce; Saniga et al. 2013, Beskydy 6, 127; 3 × 0.5 ha, ≥ 8 cm): 288 / 210 / 254
  stems/ha, BA 40.7 / 56.3 / 52.8 m²/ha; UPPER LAYER 118 / 168 / 180 stems/ha = 41 / 80 / 71 % of stems, mean d 57–61 cm;
  unimodal–bimodal (browsing stops ingrowth); Clark–Evans 1.00–1.03 (random).
- **Kucbel et al. 2025** (Cent. Eur. For. J. 71, 181; 10 × 0.5 ha, > 8 cm): 49–710 stems/ha; Central/SE European old-growth
  spruce 35–55 m²/ha (their review); d10% ~75 cm at Zadná Poľana; largest spruce 90–100 cm; boreal stands rarely past 70 cm.
- **Călimani timberline** (Radu et al. 2013, 1 ha, 1 550 m): 1 605 stems/ha ≥ 2.1 cm, BA 45.2, D max 83.2 (spruce 71.1);
  Meyer fits `N = 1193·e^(−0.1647d)` (spruce), `1141·e^(−0.1522d)` (all) → q ≈ 2.3 / 2.1 per 5 cm [A, d in cm].
- Reineke's SDI (QMD form) [A]: Fraver 600 = 41 % of spruce's 1 461; Zadná Poľana 656 / 800 / 788 = 45 / 55 / 54 %; Călimani
  1 002 = 69 % (the QMD form overstates a reverse J; the summation form is lower).
- **Recommended calibration [A].** (1) The canopy count `N_c` from the tiling (§3.2; Boolean λ with an 8 m crown at `c_k` 0.6 /
  0.7 / 0.8 / 0.9: 182 / 240 / 320 / 458 per ha). (2) The canopy tree: `H_top` by §8.1, `D_top` by the stand's Jucker row (§8.2)
  on `H_top` and the variant's CD. (3) The upper layer `H ≥ ⅔·H_top` (IUFRO's height thirds [M], to read) through §8.5's curve →
  `D_c`. (4) Beneath: `n(D) = N_c·k·e^(k(D_c − D))`, `k = m/g` from Fraver's stand means (0.60 %/yr, 0.111 cm/yr) = 0.054/cm,
  **q₅ = 1.31**, a NAMED calibration (boreal old-growth *P. abies*, Sweden); the class-wise rates reproduce his mid sizes (12.5 →
  32.5 predicted 0.50 of the stems, observed 0.62). (5) No `D_max` cap: the canopy trees' own sizes; his large-class rates fall
  e-fold every 5–7 cm past 30 cm, a reading. Worked (H_top 20 m, CD 8 m, D_top 43.4 cm, D ≥ 5 cm, both §8.5 constant sets):
  `N_c` 200 → 316–415 stems, BA 30–32 m²/ha, SDI_sum 34–37 %; `N_c` 320 → 506–665, BA 49–51, 54–59 % — inside Long's 35–60 %
  and Kucbel's 35–55 m² but for the sparse corner, beside Fraver's 609 / 30.3 / 41 %. (6) Snags: Fraver's numbers give `m ×
  (standing share 0.42) × τ (51/1.9 = 27 yr)` = 6.8 % of live stems (observed 8.4 %); §3.7's 13.5 % counts every death as a
  snag and is corrected by the standing share.

### 8.5 Height–diameter for the smaller trees [S unless marked]
- Näslund 1936 `H = 1.3 + D^k/(b₀ + b₁D)^k`: k = 3 for shade-tolerant spruce and beech, 2 for light-demanding species (Lee et
  al. 2021, Silva Fenn. 55(5) 10612, citing Vestjordet 1972, Siipilehto 1999, Nord-Larsen 2006); spruce's b₀, b₁ not reached.
- Korf (Lappi 1997; Mehtätalo 2005, Silva Fenn. 39, 55, eq. 1): `ln H = A − B·(D + λ)^(−C)`; A the log of "the maximum tree
  height of the stand", λ the ground-to-breast-height diameter offset. Norway spruce: λ 7, C 1.564 (Mehtätalo 2004, Finnish NFI —
  [2], as Schmidt et al. 2018 quote it); λ 20, C 2.5 (Schmidt et al. 2018, Forest Ecosyst. 5:9, Norwegian NFI, 5 613 plots — at
  their search grid's edge) [S]. A and B are per stand.
- Closure [A]: A and B by two anchors, H = 1.3 m at D = 0 and the canopy tree: `B = ln(H_top/1.3)/(λ^(−C) − (D_top + λ)^(−C))`,
  `A = ln 1.3 + B·λ^(−C)`. At H_top 20 m, D_top 43.4 cm, H(2, 5, 10, 20, 30 cm) = 2.4, 4.5, 8.2, 14.1, 17.5 m (Norway's set;
  asymptote 23.5 m) or 3.3, 6.6, 11.2, 16.1, 18.4 m (Finland's; 22.8 m); `D_c` 18.4 / 13.4 cm. Recommended: Norway's set
  (Finland's draws a 5 cm stem 6.6 m tall); each tree the pack variant nearest its H(D), scaled exactly (Q4). Cross-checks:
  Tallo's gymnosperm `H ∝ D^0.637`, LPJ-GUESS's 0.67.

### 8.6 Still missing after this pass
A temperature term for Klein's boreal shortfall (Tallo's coefficients); Hickler 2012 at source; where LPJ-GUESS accumulates
`awcont` (not in the EC-Earth copy); Mehtätalo 2004 and Siipilehto & Kangas 2015 (Finnish) at source; growth below 10 cm; a fir
or Dinaric stand table — Keren et al. 2014, Motta et al. 2011 (Lom), Bernadzki et al. 1998, Kuuluvainen et al. 1998 sat behind
paywalls or bot walls (Westphal 2006 is beech); the ⅔-height layer rule at source; canopy cover against stem count.

**Sources (§8).** Klein 2015: weizmann.ac.il/plants/klein (author PDF). Jucker 2017 + Appendices S4/S5: Europe PMC
PMC6849852 supplementary files. LPJ-GUESS 3.0 `europe.ins`, `parameters.cpp`, `vegdynam.cpp`, `growth.cpp`, `guess.h`:
https://gogs.elic.ucl.ac.be/pbarriat/ecearth3/src/master/sources/lpjg. Oberpriller 2022: gmd.copernicus.org/articles/15/6495/2022
(Table 1 xlsx). Gove 2017: fs.usda.gov/nrs/pubs/jrnl/2016/nrs-2016_gove_001.pdf. Fraver 2008: research.fs.usda.gov/download/
treesearch/34645.pdf. Saniga 2013: beskydy.mendelu.cz (beskyd_2013006020127.pdf). Kucbel 2025: doi 10.2478/forj-2025-0002.
Radu 2013: protmed.uoradea.ro (Anale 2013A silv/09). Lee 2021: silvafennica.fi/pdf/10612. Mehtätalo 2005: silvafennica.fi/pdf/395.
Schmidt 2018: doi 10.1186/s40663-017-0125-8 (nw-fva.de PDF).

## 9. The mix and the kinds (B288, 2026-11-26)

For B288 ("make sure we have different types of trees"): how a stand's kinds share it, the beech, the pine, the dwarf pine. [S] read
in this pass unless marked; [A] this pass's arithmetic (a Python copy of `forest::stand`, scratch only).

### 9.1 How the models set the mix
- **LPJ-GUESS 3.0** (`vegdynam.cpp`, `canexch.cpp`, `europe.ins`, `global.ins`, EC-Earth3's copy) [S]:
  - A kind establishes only inside its limits (§8.3) AND where the growing season's mean floor PAR passes `parff_min`
    (`par_grass_mean`: `fpar_grass·PAR` over leaf-on days ≥ 11 h). Saplings a year `est = est_max·patcharea·μ(F)·(kest_repr·
    cmass_repr + kest_bg)·3/n_woody`, `μ(F) = e^(α_r(1 − 1/F))` (Fulton 1991), `F = anetps_ff/anetps_ff_max`; unstressed, the
    floor's assimilation is the full-light rate × `fpar_grass`, so **F is the floor's light share** — the held `T = 1 − c` [A].
  - Shade groups (`est_max` m⁻² yr⁻¹ / `parff_min` MJ m⁻² d⁻¹ / `α_r` / `greff_min` kgC m⁻² leaf yr⁻¹): tolerant 0.05 / 0.35 / 3 /
    0.04 (spruce, fir, beech, BNE, TeBS, TeBE); intermediate 0.15 / 2.0 / 7 / 0.06 (Scots pine); intolerant 0.2 / 2.5 / 10 / 0.08
    (birches, BINE, BNS, IBS, TeNE, BES).
  - Mortality: background `3·ln 1000/L·(a/L)²` (0.1 % reach the longevity L; survival `1000^(−(a/L)³)`, mean life **0.469·L** [A]);
    growth suppression `0.3/(1 + (greff/greff_min)⁵)`; crowding past Σ crown area 1. L: spruce, beech 500; fir, pine 350; birch 200;
    BES 50 (`europe.ins`); BNE, BINE 500, TeBS 400, IBS, BNS 300 (`global.ins`).
  - Disturbance: a generic patch-destroying one, `distinterval` 100 yr in both files — a calibration standing in for fire, wind
    and insects, not a law on held fields.
- **ForClim** (Bugmann 1994/1996, as Käber, Hartig & Bugmann 2024, GMD 17, 2727 restate it) [S]: a kind recruits where the floor
  light `gAL0` passes `kLy = 0.025(L−1)` (L < 5) or `0.1L − 0.4` (L Ellenberg's light value of the young, 1–9); its complex
  variant's flags are RAMPS (0.5 of light, 256 °C d of degree-days; eqs 3, 5) and each kind takes `EFc_s/ΣEFc` of the recruits
  (eq B10). Ellenberg L beech 3, fir 3, spruce 5, Scots pine 7, larch 8 [M] → floor light 5 / 5 / 10 / 30 / 40 %; LPJ-GUESS's
  `parff_min` over ~8.6 MJ m⁻² d⁻¹ of summer PAR gives 4 / 23 / 29 % [A]: the two models agree.
- **A closed steady state** [A], on Horn 1975's replacement chain [M]: neither model has one (the mix emerges from growth,
  suppression and patches), but Horn's chain closes it. A dead canopy tree is replaced by the advance regeneration under it, kind
  j with chance `R_j/ΣR`, `R_j = est_max_j·e^(α_r,j(1 − 1/T))·[T·PAR ≥ parff_min_j]·[limits]`; the floor light is the stand's,
  so every row of the chain is the same and the steady canopy share (semi-Markov, tenure τ = 0.469·L) is
  **`π_j = R_j·τ_j / Σ_k R_k·τ_k`**. Left out: the gap's growth race and suppression — checked against the readings, never tuned.
  - Tolerant kinds share `est_max` and `α_r`: only longevity differs — spruce/fir/beech 37/26/37 %, fir/beech 41/59, spruce/fir 59/41.
  - Pine against spruce by T: 0 % at T ≤ 0.3, 0.5 % at 0.4, 4 % at 0.5, 13 % at 0.6, 27 % at 0.7, 44 % at 0.8, 68 % open; birch
    (L 200) 0 / 0 / 0.1 / 1.5 / 7 / 22 / 62 %. The T0 census's share 0.8 (T 0.2) leaves pine only where spruce/fir FAIL (drought word,
    Tc, GDD5) — as Fraver's unburnt old growth: spruce 94 %, birch 6 % of BA, no pine.
  - With LPJ-GUESS's 100-yr patches the first cohort keeps `w_j·∫e^(−x)·1000^(−(100x/L)³)dx` (`w` its full-light `est_max` share):
    pine 0.75 × 0.77 = 58 %, birch 0.8 × 0.59 = 47 % — burnt landscapes' pine; refused under B286's old growth until a fire law.
- **Readings (natural old growth)** [S]:
  - Dinaric (Motta et al. 2024, Front. For. Glob. Change 7, 1371144; Lom, Janj, Perućica, Biogradska; 1 210–1 520 m, 1 120–1 321 mm):
    fir 47–60 % of BA, beech 20–38 %, others (spruce, maple) 3–30 %; 412–516 stems/ha > 7.5 cm; BA 45–67 m²/ha; the five tallest
    47–56 m; snags > 50 cm 18–27/ha.
  - Dobroč (W Carpathians, 720–1 000 m, 4.7 °C, 900–960 mm; Kucbel et al. 2025, 49.9 ha, > 8 cm): fir:beech:spruce by stems
    38:33:26 (1978) → 20:65:12 (2015); Badín (5.5 °C) fir falling, beech rising — NOT steady (fir's decline, no ingrowth): a band.
  - Uholka (January −2.7 °C): beech 97.3 % of BA, fir 0.5 % — `europe.ins`'s fir needs Tc ≥ −2: the limit agrees.
  - Boreal pine (Lilja & Kuuluvainen 2005, Silva Fenn. 39, 407; 62–65°N, +1…+3 °C, 650 mm): near-natural pine 44–77 % of the volume,
    spruce 10–46 %, deciduous 1–13 %; spruce rich under 25 cm (succession); 55–108 fire-scarred trees/ha — pine's lead is fire's.
  - Closed form against them [A]: fir/beech 41/59 of the canopy places against Dinaric 47–60 / 20–38 % by BA (fir's bigger
    stems weigh BA) and Dobroč's 38:33 by stems in 1978 — the right kinds, the shares inside the bands' spread; read on the maps.

### 9.2 The broad-leaved old-growth stand (beech)
- Height: Klein 2015 for every forest (§8.1). Old growth stands taller: the Dinaric five tallest 47–56 m, Uholka's tallest 43 m,
  against Klein's mean 23.7 m and maximum 46.9 m at +600 mm [A] — the interim reads the mean (disturbed forests included).
- Crown: Jucker 2017 Table S4 [S, the supplement's docx]: Palearctic temperate mixed ANGIOSPERM α 0.694, β 0.730, CV 23.4 % (boreal
  angiosperm 0.467 / 0.839; the region's lineage-free row 0.708 / 0.753). At H 20 / 24 / 35 m (D 35.5 / 46.7 / 81.9 cm by
  `H = 40·D^0.67`) the beech crown is 11.0 / 13.3 / 19.7 m against the conifers' 6.1–7.1 / 7.3–9.0 / 10.7–14.6; LPJ-GUESS's own
  broad-leaved `CA = 250·D^1.6` gives 7.8 / 9.7 / 15.2 m [A]. Stem: `k_allom2` 40 (3.0; 60 in `global.ins` and 4.0), `k_allom3`
  0.67; Näslund's k = 3 for beech (§8.5); no beech Korf set read (spruce's Norway set the stand-in).
- Structure [S]:
  - Uholka-Shyrokyi Luh (Commarmot et al. 2013, WSL inventory, 314 plots, ≥ 6 cm; 7.7 °C, July 17.9, 1 134 mm): 435 ± 12 live
    stems/ha, BA 36.6 ± 0.8 m²/ha, 582 m³/ha; a rotated sigmoid in 4 cm classes; 10/ha ≥ 80 cm, the largest beech 140 cm; a dense
    canopy with small gaps; 34 600 saplings/ha.
  - Apennines (Alessandrini et al. 2011, FEM 262, 1950; ≥ 2.5 cm): Valle Cervara 818 stems/ha, BA 38, 545 m³, snags 27/ha, oldest
    560 yr; Coppo del Principe 296, BA 44, 715 m³, snags 28/ha; the rotated sigmoid from ≥ 0.6–0.8 ha; "an average q-value …
    could not be computed". Westphal et al. 2006 (FEM 223, 75) [2]: nine SE European virgin beech stands, the reverse J not universal.
  - Reineke (QMD form) [A]: Uholka 653 (45 % of spruce's 1 461), Apennines 702–763, Dinaric mixed 787–1 094. Beech's own `SDI_max`
    unread (Pretzsch & Biber 2005's slope −1.789 [2]; the TUM and Springer copies refused the fetch): a named gap.
- Snags [S]: Uholka 29.6 standing dead/ha = 6.8 % of the live stems (Fraver's 6.8 %, §8.4, AGREES); 70 % broken (at 5.25 m on
  mean), 18 % with whole crowns; 6 % of the stems dead to 60 cm, 12 % above; deadwood 163 m³/ha, 84 % lying.
- The stand law with the beech crown [A]: at the broad-leaved form's census share 0.84 and a 26.1 m top: 98 canopy trees, 232
  stems ≥ 5 cm, BA 23 m²/ha — 0.5–0.6 of Uholka; at a crown cover 0.95: 161 / 378 / 38 m²/ha, Uholka's band. The difference is the
  crowns' own coverage `n_v` (design §3.2, today 1): `c_k = c/n_v` baked from the pack's beech before the beech's T1 renders.

### 9.3 Pine stands and the dwarf pine
- Natural Scots pine [S]: Vienansalo (Kuuluvainen et al. 2002, Silva Fenn. 36, 169; 65°N, +1 °C, 650 mm; 8 × 0.2 ha): 173 m³/ha
  (120–218), 1 470 trunks/ha over 1.3 m (pine 315, spruce 664, deciduous 490); pine 60 % of the wood, mean DBH 17 cm, largest 59;
  fires not stand-replacing (oldest pine 525 yr). Lilja & Kuuluvainen 2005: 151–333 m³/ha, 16–59 trees/ha > 40 cm. Against old
  beech, fir and spruce (582–1 200 m³/ha): a third of the wood, a sparse layer of big pines over spruce and birch. Pine stands' BA
  and canopy cover: not read (gap) — the law's openness is the node's own lower green share and the drought word.
- The dwarf pine: `europe.ins`'s BES [S] — intolerant, `gdd5min_est` 200 (Hickler 300), `tcmax_est` −1, drought 0.25, longevity
  50, `k_allom1` 20, `k_allom2` 5 (H = 5·D^0.67), `crownarea_max` 3 (a cap, refused). Its height [2]: EUNIS's subalpine *P. mugo*
  scrub 0.5–3 m "depending on the wind exposure … and the height of winter snow cover"; the Tatras 0.3–2.5 m (Solár & Janiga 2013);
  the mechanism Hadley & Smith 1986 (Ecology 67, 12): needles above the snow die (≥ 75 % unprotected), those under it live. No
  height–growing-season or cover–elevation law found.
- Recommended [A]: the dwarf pine's height = the winter's peak snowpack — the frozen seasons' precipitation the bucket holds until
  the thaw (held, `substance`'s bucket) over a NAMED bulk density of seasonal snow (Sturm et al. 2010's classes, ~0.25–0.35 [M]):
  300 mm of snow water ≈ 1 m; its cover the cover law's share; nought snowpack, prostrate mats (a reading).

### 9.4 Recommended: the minimal lawful mix [A]
1. **Candidates.** Every kind passing its LPJ-GUESS 3.0 limits on the node's Tc, Tw, GDD5 and water share (`europe.ins`: Pic_abi,
   Abi_alb, Pin_syl, Fag_syl, BES); where none passes, the `global.ins` PFTs of the kept BIOME1 types (BNE/BINE on the boreal
   evergreen's envelope, TeBS/IBS the temperate summergreen's, BNS, TeNE, TeBE) — every body the same pairs, one rule (replaces
   T0's one-type fallback). Drawn: firs = Pic_abi/Abi_alb/BNE; forest pine = Pin_syl/BINE/TeNE; beech = Fag_syl/TeBS; dwarf pine =
   BES. No pack: birch (IBS), larch (BNS), the evergreen broad-leaved (TeBE, tropical) — drawn as none until one (owner's choice).
2. **Shares** `π_j = R_j(T)·τ_j / Σ R_k·τ_k` per node (§9.1): T the held floor light, the season's PAR from the climate record's
   sunlight (PAR ≈ half the shortwave [M]); the four nodes' blend makes an edge a mixing (B233); ForClim's ramps if a band shows.
3. **Each tree** draws its kind on π by its own hash (one more draw index), then its size on that kind's curve (its lineage's
   Jucker row, LPJ-GUESS's stem, the snags 6.8 %: Uholka's and Fraver's).
4. **The home planet then shows** (closed canopy, T 0.2): Tc ≤ −1.5, GDD5 ≥ 600, w ≥ 0.43 → spruce (firs drawn); w 0.25–0.43 or
   GDD5 500–600 → open pine-only stands; Tc −2…−1.5, GDD5 ≥ 1 600 → spruce/fir/beech 37/26/37; Tc −1.5…2, GDD5 ≥ 1 600, w ≥ 0.35 →
   fir/beech 41/59; Tc −3.5…6, GDD5 ≥ 1 500, w ≥ 0.30 alone → pure beech; over TREELIM's line, GDD5 ≥ 200, Tc ≤ −1 → the dwarf-pine
   belt; T ≥ 0.5 (open dry or cold stands) adds pine to any conifer stand (4–68 %). The broad-leaved form holds 34–46 % of the land,
   the conifer form 1.1 % — the beech and its mixes are most of the change; their kept-kind census is T1's first map.
5. **Gaps.** Beech's `SDI_max` and m/g (Hülsmann 2016, Stillhard 2019 unread; Fraver's q the stand-in); the pine stand's BA and
   cover; a krummholz height law; a disturbance law (the burnt share of pine and birch); Horn 1975, Ellenberg's L and Sturm 2010 at
   source; LPJ-GUESS's `mtemp_min20` is the coldest MONTH's 20-yr mean, ours the record's coldest season (a named difference).

### 9.5 The warm-temperate broad-leaved forest: holm oak (B289) [S unless marked]
LPJ-GUESS 3.0 `europe.ins` (the same file as §9.4) carries three oaks under `intermediate_shade_tolerant` (`est_max` 0.15,
`parff_min` 2.0 MJ m⁻² d⁻¹, `alphar` 7.0, `greff_min` 0.06), `temperate_tree`, `broad_leaved`:

| | Que_ile (holm oak) | Que_pub (downy oak) | Que_rob (pedunculate oak) |
|---|---|---|---|
| phenology | evergreen | summergreen | summergreen |
| tcmin_surv / tcmin_est | 3 / 3 °C | −6 / −5 | −10 / −9 |
| tcmax_est | 7 °C | 6 | 6 |
| twmin_est | 5 °C | (none: −1 000) | 5 |
| gdd5min_est | 1 800 | 1 900 | 1 100 |
| drought_tolerance | 0.10 | 0.20 | 0.25 |
| longevity | 350 yr | 500 | 500 |

The game takes **holm oak** for BIOME1's warm-temperate evergreen tree (the cover law's `kept_types` bit 2) — the evergreen
sclerophyll oak of the Mediterranean forests, the drawing the Coast pack's dry oak (owner's choice "Dry oak there"). Its crown
the broad-leaved lineage's Jucker row (§7b; Mediterranean oaks' own row not read — a NAMED interim). Downy and pedunculate oak
wait for a second oak model (no pack draws a summergreen oak). In the mix (§9.4 item 2) holm oak's drought word 0.10 lets it hold
the dry warm ground where beech (0.30) cannot; under a closed canopy on wet ground beech's shade group outlives it (tested).
**THE HOME PLANET** (`forest_t0/oak_census.txt`): the stands on 83.0 % of the forested land (51.1 % before: the warm-temperate type
now drawn); holm oak leads 38.4 % of them (26.1 % of all trees), beech 32.0 %, spruce 29.2 %; of the 17.0 % without a stand,
8.9 % keep no drawn type (the tropical types: the jungle pack's) and 8.1 % fail for a reason the census does not yet split.

**Sources (§9).** LPJ-GUESS 3.0 `vegdynam.cpp`, `canexch.cpp`, `parameters.cpp`, `global.ins`, `europe.ins`: gogs.elic.ucl.ac.be/
pbarriat/ecearth3 (sources/lpjg). Käber, Hartig & Bugmann 2024: doi 10.5194/gmd-17-2727-2024. Motta et al. 2024: doi
10.3389/ffgc.2024.1371144. Kucbel et al. 2025: doi 10.11118/978-80-7701-049-8-0124. Commarmot et al. 2013 (WSL): slf.ch …/hobi/
Inventory_Report_2013.pdf. Alessandrini et al. 2011: parcoforestecasentinesi.it (2011_Alessandrini&al_ForEcoManage.pdf). Jucker 2017
S4: Europe PMC PMC6849852 supplementary (GCB-23-177-s001.docx). Fraver 2008 (§8). Lilja & Kuuluvainen 2005: doi 10.14214/sf.377.
Kuuluvainen et al. 2002: doi 10.14214/sf.556. [2]: Westphal et al. 2006 (doi 10.1016/j.foreco.2005.10.057); Hadley & Smith 1986;
Solár & Janiga 2013 (MRD 33, 51); EUNIS F2.4 (as a search quotes it); Pretzsch & Biber 2005. [M]: Horn 1975 (Cody & Diamond eds,
Ecology and Evolution of Communities, 196); Ellenberg's L (Leuschner & Ellenberg 2017); Sturm et al. 2010 (J. Hydromet. 11, 1380).

## 10. The tropical trees (T4, B305, 2026-11-28)

Read at source by a read-only study (the tags: [S] in the file itself, [A] arithmetic on [S], [2nd] through another source).

**The file.** LPJ-GUESS's `global.ins` from the EC-Earth branch (the same copy §8.3 read `europe.ins` from; its header "3.0", the
tree's readme "4.0", svn branches/EC-Earth r9652, 2021-05-21) [S], with `growth.cpp`, `vegdynam.cpp`, `canexch.cpp`,
`parameters.cpp`, `guess.h` read beside it [S]; every tropical value equal to Smith et al. 2014 (Biogeosciences 11:2027) Tables
B1–B2 [S]. The official 4.1.1 release (MPL-2.0, a source archive) was NOT read — 4.1 retuned some groups; whether the tropical
ones moved is unverified.

**The tropical tree types** (`tree` → `broadleaved` → shade group → `evergreen` → `tropical`, then each block) [S]:

| | TrBE | TrIBE | TrBR |
|---|---|---|---|
| shade group | tolerant | intolerant | intolerant |
| phenology | evergreen | evergreen | raingreen |
| tcmin_est / tcmin_surv, °C | 15.5 / 15.5 | 15.5 / 15.5 | 15.5 / 15.5 |
| tcmax_est, twmin_est, gdd5min_est | none | none | none |
| est_max m⁻² yr⁻¹, alphar, parff_min MJ m⁻² d⁻¹ | 0.05, 3, 0.35 | 0.2, 10, 2.5 | 0.2, 10, 2.5 |
| longevity, yr | 500 | 200 | 400 |
| leaflong, yr | 2 | 2 | 0.5 |
| k_allom1/2/3, k_rp, k_latosa, crownarea_max | 250/60/0.67, 1.6, 6000, 50 m² | same | same |

`drought_tolerance` 0.0001 and `ifdroughtlimitedestab 0`: the global file gates no establishment by drought; the raingreen tree's
drought is its phenology (`phen = 0` while `wscal < wscal_min` 0.35, `growth.cpp`) [S].

**Taken into the game** (`vd_terrain::forest`): TrBE as `Species::TropicalEvergreen`, TrIBE as `Species::TropicalPioneer` — the
coldest season ≥ 15.5 °C their one gate, their shade groups and longevities as read; their crowns Jucker et al. 2017's Table S4
Indo-Malaya tropical-forest angiosperm row (α 0.486, β 0.802 [S], a NAMED calibration: a body has no Earth realm); their seed
shadow Bullock et al. 2017's vertebrate-dispersed trees (40.01 m, §8 of `clumping_sources.md`). NOT taken: TrBR (a NAMED GAP —
the mix reads no water criterion, and with TrIBE's shade group and 400 years it would take every intolerant share); `global.ins`'
allometry (`k_allom2` 60: at 35 m a 45 cm stem against Feldpausch et al. 2012's pantropical Weibull `H = 50.874(1 −
e^(−0.0420·D^0.784))` [S], 70 cm; the game's `europe.ins` 40 gives 82 cm, the nearer — every kind keeps it).

**Readings for later** [S]: Feldpausch et al. 2011's `ln H = 1.2229 + 0.5320 ln D` and its climate form; Feldpausch 2012's regional
Weibulls; Chave et al. 2014's eq. 6a [2nd, through the BIOMASS package]; Jucker S4's other tropical rows (Afrotropic 0.428/0.821,
Neotropic 0.591/0.781, Palearctic tropical 0.540/0.791).

## 11. The tropical stems beneath the canopy (B307, 2026-11-28)

Read at source by a read-only study (tags as §8; its text extractions in the session scratchpad's `papers/`). Three of the brief's
citations were corrected on the way: Coomes et al. 2003 is Ecol. Lett. 6:980; the Muller-Landau et al. 2006 size-distribution paper
is Ecol. Lett. 9:589 (its companion 9:575 holds growth and mortality by size); Lewis et al. 2004 PTB 359:421 is the 50 South
American plots (the census-interval paper J. Ecol. 92:929).

**The law's form is published for the tropics.** The steady old-growth curve (§8.4, Gove) is Muller-Landau et al. 2006b eq. 1 after
Kohyama et al. 2003 — `p(D) = 1/(K·g(D))·exp(−∫ m/g dD)` [S]; constant g and m give the negative exponential with `k = m/g` [S]
(also Coomes 2003); `g = r·D^c` with constant m gives a Weibull (shape 1 − c) [S]. Tested on 14 plots (473 ha, > 2 million trees):
in closed forests the Weibull was "the most reliable predictor"; the predicted exponential was best only at Mudumalai, an open dry
site; growth rises with D "in all closed canopy forests … but not in the two relatively open canopy sites" [S].

**Readings** (the full tables in the study's report): wet Amazon mortality 1.5–2.0 %/yr ≥ 10 cm (Lewis 2004 [S], Phillips 2004
[S]), 581 stems/ha ≥ 10 cm, 28 m²/ha; CTFS plots 4 900–9 000 stems/ha ≥ 1 cm (Lutz et al. 2018 [S]); dry forest BA 17–40 m²/ha
(Murphy & Lugo 1986 [S]), Chamela 1 385 stems/ha ≥ 5 cm, 15.9 m²/ha [S-abs]; miombo 204 stems/ha ≥ 10 cm (Godlee [S]), SEOSAW BA
8.7 m²/ha (Libanda 2021 [S]).

**Taken into the game** (`vd_terrain::forest::Zone::demography`): the tropical zone's steady curve the savanna woodlands' — mortality
2.0 %/yr (Salimo et al. 2025, Niassa miombo, medium–high fire frequency, ≥ 5 cm [S]) over diameter growth 0.17 cm/yr (Libanda 2021,
38 276 stems, 223 southern African woodland plots [S]): k 0.118/cm (Fraver's boreal 0.054). CHECKED: a dry tropical stand at cover
0.7 gives 190 stems/ha ≥ 10 cm and 8.8 m²/ha against miombo's 204 and SEOSAW's 8.7. NAMED GAPS: the closed wet forest's Weibull
(`g = r·D^c`, c 0.67–0.78 at BCI [S]) — this body holds no wet tropical stand; the pioneers' small-stem shortfall (recruitment in
gaps, Wright et al. 2003 [S-abs]; no published constant for it); a tropical snag's standing time (none found: the snags keep
Fraver's dead share of the live stems).
