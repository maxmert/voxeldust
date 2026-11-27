# The trees clump by their seed shadows: the dispersal kernel, the cluster process, and a per-place field — sources (2026-11-26)

Read-only study for ruling B295. No code was changed, built or run. The illustrations in §3.8 and the kernel statistics in §2.2
are arithmetic in scratch scripts outside the repository (Bullock's fitted parameters, the stand law's allometry re-typed). Read
against `crates/terrain/src/forest.rs` (`stand`, `tree_at`, `trees_in`, `TREE_RUNG`, `draw`), `crates/terrain/src/fine/points.rs`
(the hashed Matérn II level), and the two earlier studies of today, cited and not repeated: `canopy_cover_sources.md` (**CC**;
its §4 D item 5 names this question) and `two_layer_sources.md` (**TL**); and `docs/investigation/2026-11-25/forest_sources.md`
(**FS**; §4 the spatial pattern, the mark-dependent Matérn [A]).

**Marks.** [S] read at source here (the paper's own text or table, a package's own documentation). [2] second-hand (an abstract,
a citing paper, an index page; "unread" where only a citation stands behind it — to be read before anything is built). [M] our
modelling: an inference, a composition of laws, or arithmetic done here.

**Finding in one paragraph.** (1) A tree's seed shadow is fat-tailed. Of eleven kernel forms fitted to 168 measured dispersal
datasets, the exponential power and log-sech fit best (Bullock et al. 2017, read at source). Their fitted trees' kernels give
median dispersal distances of **5.4 m (rodent-cached), 17 m (winged, wind) and 40 m (vertebrate)**. (2) For wind-dispersed trees
the distance is **linear in the tree's height**: Bullock's two height classes give a median of 0.67 × the height in both (5–15 m
and 30–46 m tall). This matches the ballistic law `D = h·u/V_t`, read at source, and Thomson et al. 2011's exponent of 0.95,
second-hand. (3) The cluster model forest ecology fits is the Thomas process. Its pair correlation is `g(r) = 1 +
e^(−r²/4σ²)/(4πκσ²)` (spatstat, read at source). Its clustering strength `1/(4πκσ²)` is the reciprocal of Wright's
neighbourhood size. So with the mature trees as parents **the clumps fade by law as the stand thickens** (closed spruce: the
field's spread 13 %; a savanna holm oak: 89 %). (4) Earth's measured adult clusters are larger and hold more trees than one
generation's shadow (Seidler & Plotkin 2006: σ 28–147 m by dispersal mode), because they add generations and habitat. Savannas'
adults clump only weakly at 1–10 m, and their juveniles more strongly (Dohn 2017, Moustakas 2008, read at source; Caylor 2003,
Barot 1999, Couteron & Kokou 1997, second-hand). Competition makes dense stands regular only at a few metres, and only sometimes
(Kenkel 1988; Getzin 2006, read at source). (5) The game can draw it as a shot-noise field, with the mean kept EXACTLY by
Campbell's theorem: `K(x) = Σ_p k_σp(x − p)/κ(p)`. The parents are hashed points kept at the canopy trees' own density, each
shadow weighted by the inverse of that density at its own place. The field multiplies today's chance. No new data, the same on
both hosts, seamless by the tile margin. (6) A reading to expect: at the B295 savanna's canopy 0.161, wind-dispersed pines clump
only mildly (the field's spread ±32–40 %). Heavy-seeded beech and oak clump strongly (±80–89 %). If the pines read too even, the
lawful next step is the juveniles gathered round the DRAWN canopy trees (§3.6 b), not a stronger constant.

---

## 1. The question and what the game holds

**The ruling (B295).** Walter's two layers (B294) give a believable density field, but on flat land it is EVEN (the savanna at 63° S
reads canopy 0.161 at every point). The owner: **"Add seed-dispersal clumping (Recommended)"** — a Thomas cluster process on each
kind's seed shadow, at the SAME mean density the canopy law sets; researched for its constants, benched as a switch, renders on the
savanna and a woodland before and after.

**What the game holds, per tree** [S code, `forest.rs`]:
- **The points**: the hashed Matérn II level at the 2 m rung (`TREE_RUNG` 1, level byte `0x81`, four candidates a cell, hard core
  `cell/√π` ≈ 1.13 m); a kept point stands for `π·r²/(1 − e⁻⁴)` ≈ 4 m² (`trees_in`).
- **The chance**: `stems_ha/10⁴ × cell_m2 × local` (`tree_at`; `local` the per-cell share, B291/B293, may pass one where the
  canopy is re-tiled denser than the node's stand); draws 0–6 on the candidate's own priority (keep, which stand, canopy or beneath,
  the stem, snag, turn, kind).
- **The stand** (`Stand`): the canopy's height `top_m` (Klein's `P − PET` law), its stem and crown (LPJ-GUESS, Jucker), the canopy
  trees a hectare `canopy_ha` (every crown tiling the cover share, `N_c = −ln(1 − c)/(A_c + Σ s_i·A_i)`), the stems ≥ 5 cm
  `stems_ha`, the mix (`mix`: spruce, fir, pine, beech, holm oak by LPJ-GUESS's establishment) and each kind's zone.
- **Not held**: any dispersal word (mode, seed mass, kernel scale) for the kinds; the trees' pattern is Poisson thinned from a
  near-regular 2 m lattice — no clustering and no inhibition beyond 1.13 m.

The game's kinds by dispersal mode [2, standard silvics; to be cited at the build]: *Picea abies*, *Abies alba*, *Pinus sylvestris*
— winged seeds, WIND; *Fagus sylvatica* (nut ~0.2–0.3 g) and *Quercus ilex* (acorn ~2–5 g) — GRAVITY under the crown, then
scatter-hoarding by rodents (short) and jays (long).

---

## 2. The laws

### 2.1 The kernel's form

- **Clark et al. 1999** [2; the copies found are scans, only page 1 has text — the abstract read at source]: the 2Dt, a bivariate
  Student's t that "follows from an assumption that the distance parameter in a Gaussian model varies randomly"; fitted inversely to
  seed-rain traps in temperate broadleaf, mixed-conifer and tropical floodplain forests; for most species it beats the classical
  (Gaussian, exponential) kernels by a convex shape near the source and a fat tail; "less seed travels beyond the immediate crown
  influence (< 5 m) than is predicted under a Gaussian model, but … more seed travels longer distances (> 30 m)". The form
  `f(r) = p/(π·u·(1 + r²/u)^(p+1))` (u m², p dimensionless) [2]; the fitted u, p per species unread (Table, scanned).
- **Bullock et al. 2017** [S, the accepted manuscript at NORA]: 107 papers, 168 kernels, 144 species; seed DENSITY (m⁻²) against
  distance from a point source (seedling data excluded — "the outcome of spatial variation in recruitment and survival as well as
  dispersal"); eleven forms from Nathan et al. 2012 fitted by maximum likelihood (Poisson errors). Best-fit group (ΔAICc ≤ 4):
  log-sech 119, exponential power 111, power law 101, logistic 100, **2Dt 98**, gamma 98, WALD 88, Weibull 77, exponential 68,
  lognormal 55, Gaussian 30. "No function was among the best-fitting for all datasets"; the Gaussian "performed very poorly".
  - **Exponential power (ExP)**, the location kernel `k(r) = b/(2π·a²·Γ(2/b))·exp(−(r/a)^b)`, `a` the scale (m), `b` the shape;
    the distance's CDF `P(2/b, (r/a)^b)` (the regularised lower gamma); mean `a·Γ(3/b)/Γ(2/b)`. [The table's formula glyphs did not
    extract; the form is VERIFIED here [M]: it reproduces Bullock's printed medians and 95th percentiles to three digits.]
  - **Log-sech (LogS)**, `k(r) = 1/(π²·b·r²) · 1/((r/a)^(1/b) + (r/a)^(−1/b))`; its median is `a` (as Bullock's table prints).
- **WALD — Katul et al. 2005** [S, restated in Nathan et al. 2011, Theor. Ecol., read at source]: from a Lagrangian stochastic model
  of the vertical turbulent velocity, the distance density is inverse Gaussian, `p(x) = √(λ/(2πx³))·exp(−λ(x − μ)²/(2μ²x))`, with
  **`μ = h_r·U_eff/V_t`** (its mean) and `λ = (h_r/σ)²`, `σ² = 2κ_t·h_c·σ_w/U_eff` (κ_t 0.3–1.0, "elusive"); a power-law tail
  `x^(−3/2)` cut exponentially by gravity. Its zeroth-order form is the **ballistic law `D = h_r·ū/V_t`** (Schmidt 1918), the seed
  falling at its terminal velocity while the mean wind carries it. LEDA's terminal velocities: 0.07–6.19 m/s, median 2.27 m/s over
  1 327 species [S, Nathan 2011].
- **Determinism.** Every form is a closed function of distance; deterministic.

### 2.2 The kernel's scale by dispersal mode and by height

**Bullock et al. 2017, Table 3 — the trees' generalised kernels** [S; the mean and the Gaussian σ's computed here, M]:

| Trees, mode (subgroup) | n | ExP a (m) | ExP b | r² | median (m) | 95th (m) | mean (m) [M] | σ by median [M] |
|---|---|---|---|---|---|---|---|---|
| wind + appendage (all) | 21 | 0.5602 | 0.4289 | 0.720 | 17.11 | 86.57 | 27.3 | 14.5 |
| — plants 5–15 m tall | 14 | 2.7825 | 0.8346 | 0.580 | 6.663 | 20.87 | 8.3 | 5.7 |
| — plants 30–46 m tall | 7 | 1.3437 | 0.4654 | 0.364 | 25.98 | 122.7 | 39.8 | 22.1 |
| rodent (all) | 11 | 0.1507 | 0.4171 | 0.703 | 5.449 | 20.29 | 8.8 | 4.6 |
| — seeds 195–950 mg (beech's class) | 5 | 2.0615 | 0.6538 | 0.809 | 9.594 | 35.12 | 12.8 | 8.15 |
| — seeds 2 420–18 800 mg (an acorn's) | 6 | 0.3212 | 0.5035 | 0.811 | 4.190 | 18.58 | 6.2 | 3.56 |
| vertebrate excl. rodents (all) | 39 | 1·10⁻⁸ (bound) | 0.1246 | 0.690 | 40.01 | 897.1 | 219 | 34 |

LogS for the same groups: wind all a 19.709 (its median), b 0.5853, r² 0.317; 5–15 m a 3.458, b 0.3988; 30–46 m a 29.60, b 0.9953;
rodent all a 8.450, b 0.7566; vertebrate all a 50.00, b 1.3989 [S]. Their text: trees' ExP medians average 20.9 m (shrubs 3.05 m,
herbs and graminoids 0.38 m); among trees **vertebrate > wind (with appendage) > rodent**; "Taller Herbs, Graminoids or Trees had
greater median and 95th percentile distances … these differences were substantial"; seed mass's effect on animal dispersal
"inconsistent". Vertebrate datasets from seed-retention × movement projections are much longer (median of means 3 106 m, n 17)
than direct ones [S]. (The vertebrate ExP sits at its parameter bound: read its LogS median, 50 m.)

- **THE HEIGHT LAW FOR WIND** [M on S]: the median over the height-class midpoint is **0.666 (5–15 m) and 0.684 (30–46 m)** — one
  ratio, `d₅₀ ≈ 0.67·H`, over a fourfold range of height. The ballistic law makes `D ∝ h_r` at a fixed `ū/V_t` [S]; Thomson et al.
  2011 [2, abstract]: "a 5-fold increase in height was associated with a 4.6-fold increase in mean dispersal distance" (R² 0.54,
  n 211) — an exponent `ln 4.6/ln 5 = 0.95` [M]; seed mass alone 100-fold → 4.5-fold (R² 0.16, n 210), and only 2 % more R² once
  height is in; within syndromes taller species disperse further. Their intercept is unread (the paper is paywalled).
- **Readings** [2]: Flores-Moreno et al. 2013 (PLoS ONE; all growth forms): mean distance animal 33.4 m, wind/water 3.1 m,
  unassisted 0.7 m; height explains ~6× the variance syndrome does. Tamme et al. 2014 (Ecology 95: 505): the maximum distance from
  syndrome + growth form + terminal velocity (R² 0.60; syndrome + growth form alone 0.53); their data step
  `log₁₀ max = 0.795 + 0.984·log₁₀ mean`.
- **Domain.** Earth's measured kernels, mostly temperate; the wind sets' own wind speeds are not stated, so the planet's wind
  (B237: calm, ~2.3 m/s against ~6) cannot rescale them without a stated reference (§4 gap 3).

### 2.3 The Thomas (Neyman–Scott) process [S, spatstat's documentation]

- **Definition** (`rThomas`): parents "a uniform Poisson point process … with intensity `kappa`"; each replaced by a Poisson(μ)
  number of offspring at "isotropic Gaussian displacements from the cluster parent", `scale` = σ "standard deviation of random
  displacement (along each coordinate axis)"; intensity `κ·μ`.
- **Pair correlation** (`thomas.estpcf`): **`g(r) = 1 + exp(−r²/(4σ²))/(4πκσ²)`**.
- **As a field** [M; Møller 2003's shot-noise Cox process, 2]: a Poisson process thinned by the intensity
  `λ(x) = λ̄·K(x)`, `K(x) = Σ_p k_σ(x − p)/κ`, `k_σ` the 2-D Gaussian `e^(−r²/2σ²)/(2πσ²)`, has exactly the Thomas `g(r)`; by
  Campbell's theorem `E[K(x)] = κ·∫k_σ/κ = 1`, `Var K = 1/(4πκσ²)`.
- **Wright's neighbourhood** [M; Wright 1946, 2]: `N_b = 4πσ²κ` is the parents within the shadow's reach. **The clustering strength
  `g(0) − 1 = 1/N_b`, the field's spread `CV_K = 1/√N_b`**: clumps where parents are few and shadows short, an even carpet where
  shadows overlap.
- **Converting a seed kernel to σ** [M]: the 2-D Gaussian's distance is Rayleigh — median `1.1774σ`, mean `1.2533σ`; matching the
  median keeps the shadow's scale (the table's last column); matching `∫k²` keeps `g(0)` (wind all 11.7 m, acorn class 3.05 m).

### 2.4 Measured clustering of trees in forests

- **Seidler & Plotkin 2006** (PLoS Biol. 4, e344) [S, PMC text]: a Poisson cluster process (Gaussian clusters, "2σ² is the mean
  squared distance of a tree from its cluster center") fitted by Ripley's K to 561 species of the Pasoh 50 ha plot (≥ 1 cm, the 1995
  census; ≥ 20 trees a species) and 209 of BCI. **Cluster size σ by dispersal mode**: ballistic smallest, then gravity, gyration,
  wind, animal (fruit < 2 cm < 2–5 cm < > 5 cm); BCI means **ballistic 49.0 m, wind 65.2 m, mammal 112.6 m, bird/bat 146.8 m**;
  Pasoh examples *Croton argyratus* (ballistic) 27.9 m, *Shorea leprosula* (gyration) 33.1 m, *Neobalanocarpus heimii* (gravity)
  86.7 m, *Baccaurea racemosa* (animal) 146.5 m; typical ~100 m; nearly random species set to 500 m. The same order for mature
  trees alone (425 species; Kruskal–Wallis p < 10⁻⁶) and after phylogenetic contrasts. ρ (the cluster density) not reported.
- **Condit et al. 2000** (Science 288: 1414) [2, abstract]: 1 768 species in six tropical plots; nearly every species aggregated
  (≥ 1 cm), most still at ≥ 10 cm; **rare species more aggregated than common ones**; the six forests alike.
- **Wiegand et al. 2007** (Ecology 88: 3088) [2, abstract]: *Shorea congestiflora*, Sinharaja 25 ha — every size class clustered at
  a **~25 m radius**; inside it **~8 m clusters for recruits and saplings, weak for intermediates, absent for adults**; ~12 % of trees
  a random component; for ~70 % (95 %) of juveniles the nearest adult within 26 m (53 m).
- **Getzin et al. 2006** (Ecography 29: 671) [S]: a Douglas-fir chronosequence (Vancouver Island) — Douglas-fir aggregated at
  ≤ 2–2.5 m in old growth (site heterogeneity), random mortality in the immature and mature plots; only surviving hemlock more
  regular than before mortality. "Competition during the long time span of succession does not necessarily need to result in
  small-scale regularity"; thinning of large trees opens gaps "in which clustered offspring regenerate".
- **FS §4** (Larson et al. 2015, read at source then): self-thinning makes survivors regular in young stands only; uniform survivors
  "uncommon in many natural forests".
- **Domain.** Tropical and temperate species in mixed forests; the fitted σ's are a whole population's (≥ 1 cm, all sizes) and hold
  generations and habitat, not one shadow.

### 2.5 Measured clustering in savannas and open woodlands

- **Dohn et al. 2017** (Ecology 98: 478) [S]: Mpala, Kenya, 514 mm (493 mm 1999–2009), *Acacia*-dominated bushland, **no fire and no
  large herbivores** (70 × 70 m exclosures, 50 × 50 m mapped, > 0.5 m): pair correlation `g(r) > 1` at short distances at all three
  sites, "strongly clumped spatial distributions at scales of 1–5 m"; **cluster size grew from ~4–5 m (1999, 2002) to ~8 m and ~11 m
  (2009) as density rose**, "new recruitment occurs within or at the edges of existing patches"; aggregated in every size class
  (0.5–1.5, 1.5–2.5, > 2.5 m); competition within 2.5–5.0 m (community 3.0 m) — "aggregated in clumps despite significantly decreased
  growth rates", so dispersal and establishment, not density-dependent mortality, set the pattern; "aggregated spatial patterns are
  not induced by fire alone".
- **Moustakas et al. 2008** (Acta Oecol. 33: 355) [S]: *Acacia erioloba*, southern Kalahari (411 mm), 149 and 197 ha, 1940–2001 from
  aerial images (crowns ≥ 2 m), canopy cover ≤ 3 %, 230–1 078 trees per plot (~1.5–5.5 a hectare): **clumped only at 2 m**, then
  random, then regular at small scales (2–6 m), and regular at 12–32 m in some years — "a cyclical transition from clumped … to
  random and sequentially to regular"; dead trees mostly 4–6 m from their four nearest neighbours, the living ~18–25 m. Quoted there:
  Skarpe 1991 found mature *A. erioloba* random up to 50 m, its seedlings germinating in patches; Kenkel 1988 an area of influence of
  3.5 m radius in a dense stand.
- **Caylor et al. 2003** (J. Arid Environ. 54: 281) [2, abstract]: ten Kalahari-transect sites across the rain gradient — aggregation
  among all individuals at most sites, none at the most southern arid site (its largest quarter random); regular spacing only for
  canopy dominants at one site; understory density beneath large trees patterned at six of ten.
- **Couteron & Kokou 1997** (Plant Ecol. 132: 211) [2]: Burkina Faso, 10.24 ha — most species clumped, the dominant random, no regular
  pattern even among tall individuals. **Barot et al. 1999** (Ecology 80: 1987) [2]: the palm *Borassus aethiopum* (Lamto) —
  juveniles and seedlings aggregated and associated with female adults (heavy fruit, short dispersal), adults random or less
  aggregated.
- **Pawlikowski et al. 2019** (For. Ecol. Manage. 434: 289) [S]: frequent-fire ponderosa pine–black oak (Beaver Creek Pinery, six
  1 ha plots; 226 trees/ha): at a 6 m inter-tree distance (the mature crown radius) **~15 % single trees, a mean group of 5.5–6 trees
  (2–38) in 2000 and 9.2 (2–240) in 2016, 18–22 groups a hectare**; the ICO classes (Churchill et al. 2017): single, 2–4, 5–9, 10–15,
  ≥ 16 trees. A FIRE-made pattern; a reading only.

### 2.6 Density, competition and regularity

- **Kenkel 1988** (Ecology 69: 1017) [2]: an even-aged 65-year jack pine stand, 0.25 ha, 1 375 stems (live + dead) — the initial
  pattern locally random, the live trees **locally highly regular**, the dead clumped; competition at 1–2 m (a 1997 follow-up).
- **The direction** [M from S/2]: clustering weakens as density rises (Condit's rare-vs-common; the Thomas law's `1/N_b`), and the
  closest neighbours are thinned only where competition kills (Kenkel; Getzin's hemlock; FS's young stands) — a regularity at a few
  metres, under the crown's scale, never the stand's.
- **Equilibrium theory** [2, abstracts]: Bolker & Pacala 1997 (Theor. Popul. Biol. 52: 179) and 1999 (Am. Nat. 153: 575) — spatial
  moment equations of a birth–death process with a dispersal kernel and a competition kernel; short dispersal makes clusters,
  short-range competition regularity; the equilibrium pair correlation follows from both kernels and the rates under a moment closure.
  Unread; the lawful route to the multi-generation pattern (§4 gap 1).

---

## 3. Recommendation — a deterministic per-place cluster field

### 3.1 The field [S law + M composition]

A kept tree point's chance becomes today's chance times **`K(x)`**:

```
K(x) = Σ_{parents p, |x−p| < R_p}  k_σp(x − p) / (κ(p) · m_R)        k_σ(r) = e^(−r²/2σ²)/(2πσ²),  R_p = 3σ_p,  m_R = 1 − e^(−4.5)
chance(x) = stems/10⁴ × cell_m2 × local(x) × K(x)
```

`m_R` = 0.98889, the Gaussian's mass inside `3σ`, so the truncated shadow still integrates to one (a stated truncation).

### 3.2 The parents: the canopy trees, hashed [M]

- **Who.** Every mature tree is a parent (a first-generation Neyman–Scott). Their density is **the canopy trees a hectare at the
  parent's own place**: `κ(p) = canopy_ha(p) × local(p)/10⁴` m⁻². This is the stand's own `N_c`, re-tiled at the place's share as
  the stems are (B293/B294). Earth's measured cluster densities are not used as constants. They are species' or fire's fits with
  no law behind them (Seidler & Plotkin report none; Pawlikowski's 18–22 groups/ha at 226 trees/ha is fire's), and they stay
  READINGS for the bench.
- **Where.** The same hashed Matérn II level as the trees (2 m, `0x81`). Each kept candidate is a parent with chance
  `κ(p)·A(p)` on its own draw index (the next free, 7). `A(p)` ≈ 4 m² is the area a kept point stands for, so the chance stays
  ≤ 1 up to 2 500 canopy trees a hectare. A cheaper form draws parents at the node blend's density first and keeps each with
  `local(p)` (Lewis–Shedler thinning), so the per-cell law is read only at drawn parents. It needs the bound `local ≤ 1`, or the
  re-tiling's own maximum ratio where B293 lets `local` pass one.
- **What a parent carries.** Its kind, drawn on its place's mix (`draw(priority, 8)` on `Stand::mix`, as `tree_at` draws a kind),
  and its height, the stand's `top_m` at its place.

### 3.3 The kernel per kind [S calibrations + M]

| Kind | Mode | Kernel scale (the shadow's median `d₅₀`) | σ = d₅₀/1.1774 |
|---|---|---|---|
| spruce, fir, pine | wind (winged) | **`d₅₀ = 0.67·H`**, H the parent's height (Bullock 2017's two height classes; ballistic `∝ h`; Thomson 0.95) | `0.569·H` |
| beech | gravity + rodent | **9.59 m** (Bullock's rodent class 195–950 mg, n 5) | 8.15 m |
| holm oak | gravity + rodent | **4.19 m** (Bullock's rodent class 2 420–18 800 mg, n 6) | 3.56 m |
| (owed: tropical kinds, the jungle pack) | vertebrate | 40 m ExP, 50 m LogS (Bullock's vertebrate trees, n 39) | 34 m |

The Gaussian is the cluster model the pattern studies fit (Seidler & Plotkin, Wiegand). The fat tail beyond `3σ` is the seed
that lands far from any clump. Dropping it leaves the mean exact (the truncation is renormalised) and only removes a near-uniform
background from the spread. The ExP itself is the switch for a bench reading: its cusp makes 1–2 m knots at the parent, and it
needs a longer reach.

### 3.4 The mean is kept exactly [M, Campbell's theorem]

`E[K(x)] = ∫ κ(p)·k_σp(x − p)/κ(p) dp = ∫ k_σp(x − p) dp = 1` wherever every place within the shadows' reach can hold parents
(`κ > 0`), for ANY variation of κ and σ over space. The weight `1/κ(p)` is read at the parent's own place, not at `x`. So the stand
law's stems are kept on average point by point, as B295 asks.

- **The edge.** Within ~2σ of ground that holds no tree (water, bare rock, the river's ground, the cold side of the treeline),
  `E[K]` falls toward ½ at the boundary, because no seed comes from where no tree stands. This is the shadow's own lawful edge, and
  a **stated choice**. Normalising by `M(x) = Σ_q A_q·k(x − q)·1{κ(q) > 0}` over the parent candidates keeps the mean exact there
  too, at the price of reading the share at every candidate within reach. This is the second switch.
- **Saturation.** Where `chance > 1` the point saturates and the mean is lost (§3.8: the largest chance in the illustrations is
  ~0.5). Its share of points is a bench reading.

### 3.5 The kinds segregate into their own clumps [M]

Split the sum by the parents' kinds, `K_s(x) = Σ_{p ∈ s} k_σp(x − p)/κ(p)`, with `K = Σ_s K_s`. A kept tree takes its kind by the
weights `K_s(x)/K(x)` (in place of `tree_at`'s draw 6 on the stand's mix). Each kind's mean share stays its mix share
(`E[K_s] = π_s` where the mix varies slowly). Conspecific clumps follow, the aggregation Condit et al. 2000 found in nearly every
species. The canopy/beneath split (draw 2) and the sizes stay as today.

### 3.6 How the clumps fade in dense stands, and competition [S law + M]

- **(a) By the law itself**: `g(0) − 1 = 1/N_b`, `N_b = 4πσ²κ`. As the canopy thickens κ rises and the shadows overlap, so K → 1
  with no switch and no threshold. In closed spruce `N_b` ≈ 58 and the field varies ±13 %. A savanna oak gives `N_b` ≈ 1.3 and ±89 %
  (§3.8). Condit's rare-vs-common result has the same shape.
- **(b) If flat savannas still read too even: the juveniles round the drawn canopy trees** [M on Barot 1999, Wiegand 2007, Caylor
  2003, Dohn 2017]. The canopy trees take K from the hashed parents as in (a). The trees BENEATH (the steady curve's classes) take
  `K_b(x) = Σ_{drawn canopy trees c} k_σc(x − c)/κ(c)`. Earth's juveniles are the aggregated layer: Wiegand's ~8 m clusters exist
  for recruits and are absent for adults. The mean is still exact (`E[K_b] = (k * E[K]) = 1`). Groves then read as an old tree
  with young ones round it. It costs a two-pass tile (the canopy trees of the tile plus a `3σ` margin first, then the beneath),
  still seamless.
- **(c) Competition's regularity** is a separate law and stays the registered FS §4 [A]: a mark-dependent Matérn II whose pair is
  refused closer than a share of the crowns' radii, unbuilt. With K it gives Earth's "clumped at 4–10 m, spaced at 1–3 m" (Dohn's
  competition within 3–5 m; Kenkel's 3.5 m area of influence). Without it the clumps' crowns may stack; the hard core is only
  1.13 m today.

### 3.7 The cover under clumping [M, the Boolean model's Laplace functional]

The stand law tiles crowns as a Poisson Boolean union. On the cluster field the same stems cover slightly LESS ground, because
crowns overlap inside the clumps. For Gaussian shadows the vacancy is
`exp(−(N_b/2)·Ein(2·N_c·A_c/N_b))`, with `Ein(β) = Σ_{k≥1} (−1)^(k+1)·β^k/(k·k!)`. This tends to Poisson's `e^(−N_c·A_c)` as
`N_b → ∞` (the crown treated as small against σ; canopy crowns only). The loss is 0.1–1 point of cover for the wind kinds and
0.8–2 points for the heavy-seeded kinds (§3.8). **Default: keep the stems** (B295's "same mean density") and read the cover drop.
The alternative re-solves `N_c` from that vacancy (a 1-D monotone root), which keeps the canopy law's cover instead.

### 3.8 What it gives — illustrations [M arithmetic; canopy crowns only, the trees beneath ignored]

| Stand | σ (m) | parents/ha | `N_b` | `g(0) − 1` | field spread `CV_K` | cover, Poisson → clustered |
|---|---|---|---|---|---|---|
| closed spruce, 25 m, c 0.80 | 14.2 | 230 | 58.5 | 0.02 | 0.13 | 0.800 → 0.796 |
| savanna pine, 12 m, c 0.161 | 6.8 | 169 | 9.9 | 0.10 | 0.32 | 0.161 → 0.160 |
| savanna pine, 25 m, c 0.161 | 14.2 | 25 | 6.4 | 0.16 | 0.40 | 0.161 → 0.159 |
| savanna holm oak, 10 m, c 0.161 | 3.56 | 79 | 1.26 | 0.80 | 0.89 | 0.161 → 0.151 |
| savanna beech, 20 m, c 0.161 | 8.15 | 19 | 1.55 | 0.65 | 0.80 | 0.161 → 0.153 |
| closed beech, 20 m, c 0.80 | 8.15 | 170 | 14.2 | 0.07 | 0.27 | 0.800 → 0.782 |
| open oak woodland, 10 m, c 0.40 | 3.56 | 230 | 3.7 | 0.27 | 0.52 | 0.400 → 0.380 |

Readings:
- **Under (a), the wind conifers clump only mildly at the B295 savanna's share.** Their short trees are many (small crowns, 169
  a hectare) and their shadows reach far. The broad-leaved, heavy-seeded kinds make real clumps.
- **The closed forests stay even.**
- **Earth's savanna adults agree in kind.** They are weakly clumped or random beyond ~2–10 m, and the juveniles are strongly
  clumped (§2.5). If the renders of the conifer savanna read too even, (b) is the lawful step, never a larger σ or a smaller κ.
- **Saturation.** The largest chance in these stands is ~0.5 (closed spruce: a ≈ 860 stems/ha × 4.07 m² ≈ 0.35, times `K` ≤ ~1.4).
  The savannas stay under ~0.25 (a ≈ 0.04–0.085, peak `K` ≈ 2–6). It saturates only where dense stems meet tight shadows.

### 3.9 Hosts, seams, cost

- **Determinism (SL10).** The parents are the trees' own hashed candidates on a further draw. The kernel and the weights are `Gf`
  arithmetic on held fields (the stand's `canopy_ha`, `top_m`, mix; the per-cell share). Both hosts compute the same `K`. No data
  crosses, there is no wire arm, and there is nothing to ask under SL6.
- **Seams.** A tile reads the parents of its own cells plus a `3σ_max` margin, as `trees_in` already reads neighbour cells for the
  Matérn rule. Every tile sees the same parents, so the field is the same across tiles and faces (the seam's one stepping rule).
  `K` is smooth at σ ≥ 3.5 m, so no lattice edge appears (B233).
- **Cost.** There are `≈ 2.25·N_b` parents within `3σ` of a point. That is ~130 in closed spruce, where `K` ≈ 1, and 3–20 in the
  savannas. Per tile, bin the parents once and sum per point: for a 128 m tile, ~4 000 candidate points × ≤ 130 Gaussian terms.
  Option (b) adds one pass.
- **The far fold (B227).** `K` averages to one over any pixel wider than ~3σ, so the far rungs' fold of the density is unchanged.
  The clumps fade with distance as a texture, not as a change of mean.

### 3.10 The bench (readings, never targets — B38)

The switch is `VD_BENCH_CLUMP=off|thomas|thomas+juveniles|exp` (a name to settle at the build). Readings:
- the estimated `g(r)` of the drawn trees at the savanna and woodland stands against the Thomas `g(r)` predicted from (σ, κ);
- `N_b` and the field's spread over the land;
- the stems kept (the mean density within ±1 %, and the edge dip within 2σ of treeless ground);
- the cover drop;
- the saturated share;
- beside Earth's readings: Dohn's 1–5 → 8–11 m clusters, Pawlikowski's group sizes at a 6 m inter-tree distance (computed on the
  drawn trees by the same rule), Wiegand's ~8 m juvenile clusters.

Renders (B246): the savanna at 63° S and a woodland edge at 30 m, 150 m and 1 km, before and after, plus B233 (no straight runs).

### 3.11 What stays a stated choice

1. **One generation: the mature trees are the parents, at their own density.** Earth's adult clusters hold more generations and
   habitat (§2.4).
2. **The Gaussian shape** with σ by the shadow's median, truncated at `3σ` and renormalised.
3. **The wind law `d₅₀ = 0.67·H`.** Bullock's two height classes are 14 and 7 datasets, and the tall class's fit has r² 0.364. The
   ratio is the named calibration; the ballistic law gives its form.
4. **The rodent classes for beech and holm oak** (n 5 and 6). The jays' long carry is left in the dropped tail.
5. **Default: no normalisation at treeless edges** (§3.4).
6. **Default: keep the stems, not the cover** (§3.7).
7. **No regularity law yet** (FS §4 [A], registered).

---

## 4. Open gaps

1. **The multi-generation pattern.** The adults' pattern is the steady state of dispersal, establishment, competition and
   mortality over generations. Bolker & Pacala 1997/1999 give it under a moment closure; Young, Roberts & Stuhne 2001 (Nature 412:
   328, the "Brownian bug") show reproduction alone clusters organisms. Read at source, the moment equations could give a lawful
   equilibrium `g(r)` per place from the kernels, Fraver's 0.6 %/yr mortality and the stand's density. That would be a stronger,
   lawful clumping than one generation. Not read here.
2. **Directed dispersal.** Birds deposit seed under perches, whatever the species (Dohn's *Rhus*, *Grewia*), and establishment is
   facilitated under crowns (nurse trees). Both put recruits at existing trees. Option (b) covers the second only for its own
   kind's parents.
3. **The planet's wind.** WALD and the ballistic law make the wind kinds' distance ∝ the wind under the canopy. The Earth sets'
   winds are unstated, so the planet's calm winds (B237) cannot shorten the shadows without a stated reference. The terminal
   velocities of the kinds' seeds (LEDA) and the canopy wind (WALD's `U_eff`) would close it.
4. **Janzen–Connell.** Recruits are fewer right under a conspecific parent. In a closed stand the light gate already acts (B288's
   mix), but the clump's centre is not hollowed.
5. **Fire.** Earth's open-pine clumps (Pawlikowski; Larson & Churchill 2012) and savanna patchiness (Skarpe) are partly fire's, a
   law the game does not hold (CC gap 1).
6. **Unread at source**: Clark et al. 1999's tables (scans), Thomson et al. 2011 (intercept), Condit et al. 2000, Wiegand et al. 2007,
   Caylor et al. 2003, Skarpe 1991, Couteron & Kokou 1997, Barot et al. 1999, Kenkel 1988, Tamme et al. 2014, Flores-Moreno et al.
   2013 (beyond the PMC summary), Bolker & Pacala 1997/1999, Møller 2003, Wright 1946, Plotkin et al. 2000 (J. Theor. Biol.; the
   PNAS paper of that year holds no cluster model — read at source), Larson & Churchill 2012, Nathan & Muller-Landau 2000.

---

## Sources

- Bullock, J. M., Mallada González, L., Tamme, R., Götzenberger, L., White, S. M., Pärtel, M. & Hooftman, D. A. P. 2017, *A synthesis
  of empirical plant dispersal kernels*, J. Ecol. 105, 6–19, doi:10.1111/1365-2745.12666 [S, accepted manuscript
  https://nora.nerc.ac.uk/id/eprint/515569/; data doi:10.5061/dryad.mq2ff].
- Clark, J. S., Silman, M., Kern, R., Macklin, E. & HilleRisLambers, J. 1999, *Seed dispersal near and far: patterns across temperate
  and tropical forests*, Ecology 80, 1475–1494, doi:10.1890/0012-9658(1999)080[1475:SDNAFP]2.0.CO;2 [S abstract, 2 tables;
  https://research.fs.usda.gov/treesearch/2094].
- Nathan, R., Katul, G. G., Bohrer, G., Kuparinen, A., Soons, M. B., Thompson, S. E., Trakhtenbrot, A. & Horn, H. S. 2011, *Mechanistic
  models of seed dispersal by wind*, Theor. Ecol. 4, 113–132, doi:10.1007/s12080-011-0115-3 [S]. Katul, G. G. et al. 2005, Am. Nat.
  166, 368–381, doi:10.1086/432589 [S via Nathan 2011]. Nathan, R. et al. 2012, *Dispersal kernels: review*, in Clobert et al.
  (eds), Dispersal Ecology and Evolution, OUP [2].
- Thomson, F. J., Moles, A. T., Auld, T. D. & Kingsford, R. T. 2011, *Seed dispersal distance is more strongly correlated with plant
  height than with seed mass*, J. Ecol. 99, 1299–1307, doi:10.1111/j.1365-2745.2011.01867.x [2, abstract].
- Tamme, R. et al. 2014, Ecology 95, 505–513, doi:10.1890/13-1000.1 [2]. Flores-Moreno, H. et al. 2013, PLoS ONE 8, e68541,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC3688602 [2].
- spatstat: `rThomas` (https://rdrr.io/cran/spatstat.random/man/rThomas.html) and `thomas.estpcf`
  (https://rdrr.io/cran/spatstat.model/man/thomas.estpcf.html) [S]. Møller, J. 2003, Adv. Appl. Probab. 35, 614–640 [2].
  Wright, S. 1946, Genetics 31, 39–59 [2].
- Seidler, T. G. & Plotkin, J. B. 2006, *Seed dispersal and spatial pattern in tropical trees*, PLoS Biol. 4, e344,
  doi:10.1371/journal.pbio.0040344 [S, https://pmc.ncbi.nlm.nih.gov/articles/PMC1609130].
- Condit, R. et al. 2000, *Spatial patterns in the distribution of tropical tree species*, Science 288, 1414–1418,
  doi:10.1126/science.288.5470.1414 [2]. Plotkin, J. B. et al. 2000, PNAS 97, 10850–10854 [S; no cluster model]; Plotkin, J. B. et
  al. 2000, J. Theor. Biol. 207, 81–99, doi:10.1006/jtbi.2000.2158 [2].
- Wiegand, T., Gunatilleke, S., Gunatilleke, N. & Okuda, T. 2007, Ecology 88, 3088–3102, doi:10.1890/06-1350.1 [2].
- Getzin, S., Dean, C., He, F., Trofymow, J. A., Wiegand, K. & Wiegand, T. 2006, *Spatial patterns and competition of tree species in a
  Douglas-fir chronosequence on Vancouver Island*, Ecography 29, 671–682, doi:10.1111/j.2006.0906-7590.04675.x [S, Göttingen copy].
- Dohn, J., Augustine, D. J., Hanan, N. P., Ratnam, J. & Sankaran, M. 2017, *Spatial vegetation patterns and neighborhood competition
  among woody plants in an East African savanna*, Ecology 98, 478–488, doi:10.1002/ecy.1659 [S,
  https://www.ars.usda.gov/ARSUserFiles/40259/56.%20Dohn_et_al-2017-Ecology.pdf].
- Moustakas, A., Wiegand, K., Getzin, S., Ward, D., Meyer, K. M., Guenther, M. & Mueller, K.-H. 2008, *Spacing patterns of an Acacia
  tree in the Kalahari over a 61-year period: how clumped becomes regular and vice versa*, Acta Oecol. 33, 355–364,
  doi:10.1016/j.actao.2008.01.008 [S, Göttingen copy].
- Caylor, K. K., Shugart, H. H., Dowty, P. R. & Smith, T. M. 2003, J. Arid Environ. 54, 281–296, doi:10.1006/jare.2002.1090 [2].
  Skarpe, C. 1991, J. Veg. Sci. 2, 565–572 [2, via Moustakas]. Couteron, P. & Kokou, K. 1997, Plant Ecol. 132, 211–227 [2]. Barot,
  S., Gignoux, J. & Menaut, J.-C. 1999, Ecology 80, 1987–2005 [2].
- Pawlikowski, N. C. et al. 2019, For. Ecol. Manage. 434, 289–302 [S, https://research.fs.usda.gov/treesearch/57579]. Larson, A. J.
  & Churchill, D. J. 2012, For. Ecol. Manage. 267, 74–92 [2]. Churchill, D. J. et al. 2017, USDA Gen. Tech. Rep. [2, via Pawlikowski].
- Kenkel, N. C. 1988, *Pattern of self-thinning in jack pine: testing the random mortality hypothesis*, Ecology 69, 1017–1024,
  doi:10.2307/1941257 [2].
- Bolker, B. & Pacala, S. W. 1997, Theor. Popul. Biol. 52, 179–197, doi:10.1006/tpbi.1997.1331 [2]; 1999, Am. Nat. 153, 575–602 [2].
  Young, W. R., Roberts, A. J. & Stuhne, G. 2001, Nature 412, 328–331 [2, unread].
- Larson, A. J. et al. 2015 and the forestry pattern models — as cited in `docs/investigation/2026-11-25/forest_sources.md` §4.
