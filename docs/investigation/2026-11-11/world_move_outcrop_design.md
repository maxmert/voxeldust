# The world move: the accommodation laws, the stratigraphic column and the outcrop rule (B222–B229)

A read-only design study, 2026-11-11. Nothing was built or run. It covers ruling B229 (1): each point's rock comes from the
structure at its own place, together with the world move that brings the accommodation laws into the game. It answers B226's
defects (1) and (2), and the province seam B229 found. It does not repeat
`docs/investigation/2026-11-10/cover_and_basement_sources.md` (the cover doc), `folded_belt_structure_sources.md` (the fold
doc) or `docs/investigation/2026-11-06/bed_thickness_sources.md` (the bed doc). It cites them by section.

**Marks.** [S] read at source; [2] secondary (an abstract, a search index, or another study's restatement, named);
[M] from memory, not read this session; [A] my arithmetic; ESTIMATE is a number not yet measured.

---

## 0. The answer in brief

1. **The macro solve.** The bench's seven forms (sag with the freeboard after it iterated to its fixed point, margins,
   foredeep, the rivers' deposit, the shelf, the sink, laid rock at 2 400 kg/m³) move into `crates/terrain/src/solve.rs` as
   one module, `accommodation.rs`, in fenced `Gf` (GENERATOR_VERSION 29 → 30). The copy then calls the game's functions, so
   its control holds by construction (§2).
2. **The column replaces the marker.** `CoverBases` becomes **the stratigraphic column**: per node the cover's base and the
   preserved packages (the rock one law laid in one pass: its top's present height, its age, its setting — river, lake,
   closed basin, shelf, deep sea, ejecta, talus — its sand share by the setting's own law when laid, and a fold bit). Every
   rock step moves the whole column, so tilt and the basin's saucer come free. **Package thicknesses are the laws' own**:
   accommodation × time, less later erosion — Kolmogorov's preserved-increment filter [2, via Straub et al. 2012 [S]],
   computed by the solve itself.
3. **The client cannot derive it. Plainly: no.** The base and the column integrate the solve's whole history, which it
   throws away; recomputing them is the client's own first solve (refused, B86). **THE SL6 ASK (Q1):** the structure record
   per 8 km node inside the existing `ArtifactTile` (no new arm; ARTIFACT_VERSION 11). ESTIMATE [A]: ~55–140 MB raw for the
   home planet, ~19–90 MB coded; 25–64 KB raw a 64 × 64 tile against the rows' 40 KB. S0 measures it before the ask is final.
4. **`rock_at(point, h)`, one generator function on both hosts (SL10, §4).** The contacts are interpolated by the rows' own
   Catmull–Rom (`vd_recipe::macro_field::catmull_rom_16`), as smooth as the drawn ground. Superposition picks the youngest
   package whose base lies under the point. Folded packages are lifted by the fold law (phase from the plate boundary's
   distance, Biot's wavelength on the Zagros 40 MPa, B223 Q3). Basement lies under the base (granite or basalt by a smooth
   contour, no straight edge). Inside a package, units have Poisson boundaries in its own time coordinate (exponential on
   the shelf and in rivers, two-lognormal in deep water), each unit's rock drawn against the local share: interfingering.
5. **The readers (§5).** The 16 m and 128 m solves read `rock_at` per point in place of the node's province, which cures
   the seam (`fine/l2.rs:325-337`, `fine/l1.rs:805-813`). The client's CPU writes per detail texel the rock, the two
   bracketing contacts and the package; the shader picks by the pixel's height. `bed_slot` and the 138 m datum beds retire.
   The far rungs are the fold of the same (B227), through the approved far shares (B178 Q5) and the 128 m coarse copies.
6. **Prices, ESTIMATE (§6).** About 6–9 weeks in seven slices (S0–S6), each ending in renders; a home solve 130 min on the
   bench today (~80–90 min with the parallel shelf); the advance calculation 26–53 h a world version (B217); +5–15 % a 16 m
   tile; the convergence gate with twins ~9–10 h (on the owner's word, B74).

---

## 1. What exists, and the defect it leaves

| What | Where | State |
|---|---|---|
| The marker (the base rides rock steps, re-based on bare basement) | `crates/bins/src/solve_copy.rs:31-118` (`COVER_BASES_M`, `CoverBases`) | bench |
| Law 1, the sag; the freeboard after the sag | `solve_copy.rs:126-335`, `:352-359` (`PRESENT_SAG_M`); `crates/bins/src/land_copy.rs:431-452` | bench, f64 (`sin`, `exp`) |
| Law 2, the margins | `solve_copy.rs:137-300` (`ACCOMMODATION_MARGIN`) | bench |
| Law 3, the foredeep (plate-bound `kei`) | `solve_copy.rs:338-676`, `kei` `:367` (Kelvin's series) | bench, f64 |
| The rivers' deposit (Davy & Lague in Hergarten's form; Yuan's Gauss–Seidel) | `solve_copy.rs:676-1195` (`sweep_depositing`) | bench |
| The mouths' book, law 4 (implicit diffusion at 32.8 km), the sink (Parsons) | `solve_copy.rs:1195-1650` (`Shelf`, CG in f64) | bench; the late passes about 20 s each on one core |
| The pass order with the hooks | `solve_copy.rs:2654-2950` (the rock and surface hooks `:2821-2830`, `:2880-2930`, `:2947`) | bench |
| The outcrop and fold bench | `crates/bins/examples/surface_bench.rs:3056-3366` (`OutcropFields`, `outcrop`, `Folds`, `fold_law`) | bench; bilinear base, plane-wave folds over a 2 × 2 block |
| The game's macro solve | `crates/terrain/src/solve.rs:3277-3425` (`solve_full_shipped_on`; uplift `:3394`, sweeps and rebound `:3405-3417`, `mark_lakes` `:3420`, peak law `:3422`) | removes rock only |
| The beds | `fine/refine.rs:598-790` (`BedLaw`: `slot` `:695`, `bed_at` `:715`, `rock_at` `:726`, `layer` `:745`, `hold` `:777`); `vd_recipe::terrace::bed_of` / `bed_hardness` / `bed_pick` (`terrace.rs:152-188`); the spacing `2 × sediment_m` (`body.rs:1138` draws 20–80 m, `:1199`) | horizontal, one per body, one fixed radius |
| The 16 m and 128 m rock | `fine/l2.rs:325-337` (`provinces`); `fine/l1.rs:805-813` (`node_province`, read at `:316`, `:892`, `:919`, `:1077`) | the node's province: the straight seam (B229: past S_c 6.6–7.2 % → 17.8–18.8 % across 168007/168008) |
| The drawing | `crates/client/src/substance.rs:125-195` (`BedTable`, `province_rock_word`), `:323` (`NodeDraw::Land::province`), `:892` (`material_map_at`, bilinear `texel_nodes` `:828`); `crates/client-render/src/ladder_fade.wesl:570-590` (`province_rocks`, `bed_rock`, `bed_slot`), `:702-800` (`material_words*`), calls `:1005`, `:2094` | one of four rocks by `floor(h/138 m)`, also on basement (B226) |
| The node composition (far view) | `crates/terrain/src/substance.rs:189` (`province_rocks`: quarters), `:537` (`node`) | one colour per province per node |

The bench numbers this design builds on (the status file, 2026-11-11): every law plus the sink gives land on 33.22 % of the
globe and the sea +109 m. Base rock is bare under no layered cover on 69.2 % of the land at C_pre 0 m, and on 62.4 % at 1 km.
The stock left at the end is 0.84 × 10⁸ km³ on oceanic crust and 2.18 × 10⁸ km³ on continental crust. A run takes 7 863 s and
peaks at 25.0 GB. The 69 % is a READING (B223: Earth's ~20 % is never a target). The bare platforms are Earth's high stands of
the sea, which the game has no law for (registered).

---

## 2. The macro solve

### 2.1 The laws that move, and their form

The rule: each law becomes a function of `vd_terrain::accommodation` in `Gf`. The bench copy then CALLS it, as it already
calls the belts and the sweep. The copy's control (`the_control_is_the_games_own_solve`) then proves "copy with the law on =
the game" by construction. The f64 forms are retired with the switch.

| Law | Game form (fenced) | Fence work |
|---|---|---|
| Sag (McKenzie 1978 / Sleep 1971 [S, cover doc §2.2]) at each plate's raise; β a NAMED scatter in gradient noise | `Sag::of`, `Sag::step` on the solve's own `raise_times` | `sin(π/β)`: with x = π − π/β ∈ [0, π/3] for β ∈ [1, 1.5], a short Taylor series in basic `Gf` ops (≤ 10 terms to 1e-15) [A]; `exp` = `Gf::exp_fine` |
| Freeboard after the sag (B224 Q8 a) | `land::initial_land_on` reads the present sag and **iterates the factor to its fixed point** (the bench stopped after two rounds: 1.398 → 1.721 → 1.808) with a stated stop (a factor change under one sixteenth's worth of sea) | none; it costs one belts-and-land evaluation per round, about 70 s each |
| Margins (law 2), β read off the thinned column | `Margin` beside the sag | as the sag |
| Foredeep (law 3): plate-bound point loads, `kei` to 12α (Brotchie & Silvester 1969 [2, the bench]) | `Foredeep::of`, `step` | Kelvin's ascending series (A&S 9.9.12) uses `ln`, `+`, `×`, `÷`: `Gf::ln_fine` and a named γ |
| Rivers' deposit (Davy & Lague 2009, Hergarten 2020, Yuan et al. 2019 [S, `river_deposit_sources.md`]); V NAMED (Guerit et al. 2019) | inside `sweep_grouped` as one more input to `joint_root_from` | integer fixed point already; the fraction carry stays |
| Shelf (law 4: `∂z/∂t = ∇·(D∇z) + q/A` on the 32.8 km level; `D` 10⁴ m²/yr MARKED second-hand, B224 Q4) | `Shelf::pass` | CG in `Gf` with **fixed-order block reductions**, the same bytes on any core count (B64); this is the cure for its single-core 20 s passes |
| Sink (Parsons 1982 [S, `sea_floor_sink_sources.md`]): `s·exp(−3φ_oc Δt / t_m)` | inside `Shelf::pass` | `Gf::exp_fine` |
| Laid rock at 2 400 kg/m³ (2 400/2 800 on land, (2 400 − 1 030)/2 800 under the sea) | the rebound's load (`solve.rs:2525`) | none |

**Macro erodibility.** Today it is the province's harmonic mean (B203). With the column it could read the exposed package's
rock or the basement's (B202's rule at 8 km): the soft cover strips off and the hard basement holds. That is lawful, but it
couples the erosion to the column and risks the gate. The recommendation is to bench it in the copy in S1, and to keep B203
unless the gate passes (Q5).

### 2.2 The column (replaces `CoverBases`)

Per node: the base `B` (the inherited cover's base, starting at `z₀ − C_pre`) and a stack of packages from oldest to
youngest, each `{top_m, age_pass, setting, share, folded}`. The rules:
- **Rock step** (the belts' uplift, the sag, margins, foredeep, rebound): `B` and every `top` move with the node, as the
  bench's `CoverBases::rock` does (`solve_copy.rs:96-117`).
- **Surface step down** (the sweep's cut, the ice, the peak law): the stack is cut from the top, an emptied package popped;
  below the last package the cut is basement.
- **Surface step up:** a package is laid, or the top package grows if the same setting and share byte in the same pass. Its
  setting is the law that laid it:
  - **river** (the deposit's fluvial lay): the share is the channel belt's, by the width law and the meander belt of 2.7
    widths (`soil::river_share`'s laws: Leopold & Maddock; Leopold & Wolman 1960 [2]);
  - **lake / closed basin** (`deposit_basins`): a closed basin whose budget hands nothing on is EVAPORITE where its aridity's
    evaporation passes the inflow, mud otherwise;
  - **shelf** (law 4): the shoreface's sand, 1 above Hallermeier's closure depth (the game's B120 law on the climate's wind)
    and falling off below it; **deep sea** (law 4 past the shelf break): share ≈ 0, pelagic mud;
  - **ejecta** (crater rims and blankets, the moon's cover) and **talus** (the scree law's lay).
- **Re-basing:** rock laid on bare basement sets `B` to that ground (a new unconformity), as the bench. **Folded bit:** set
  at the node's belt window (`belts.start_yr`, `belts.rs:146`) on every package laid before it.

This is the cover doc §5.1 isochron bookkeeping done exactly: each contact was level when laid and rode every rock step since,
so older beds dip more steeply into a sagging basin (Allen & Armitage 2012 [S, cover doc §5.1]) and the rebound and the belts
tilt the flanks. INTERIMS, named: **no carbonate production** (the shelf lays clastic rock; Q6) and **no sea-level history**
(registered; packages change only where a law's setting changes). Memory: a flat arena of ~8 B a package, +0.3–0.6 GB on the
25 GB peak at 2–4 packages a covered node; time +1–3 % (one O(n) pass a hook) [A, ESTIMATE].

### 2.3 One pass, in order (the bench's order made the game's)

Craters (ejecta packages) → the running sea → the climate every 8th pass → route and budget → talus and ice (surface steps)
→ **the belts' uplift, the sag and margins, the foredeep (each a rock step)** → per sub-sweep: [route, budget] → **the sweep
with the deposit and the mouths' book (a surface step)** → the rebound (a rock step) → `mark_lakes` → **the shelf and the
sink (a surface step)** → the peak law (a surface step). Before the passes: the land balanced after its sag (the fixed
point), the belts, the raise times, `B = z₀ − C_pre`. After them the column is frozen into the artifact (§3).

### 2.4 Versions, gate, cost

- GENERATOR_VERSION 29 → 30 (`crates/terrain/src/tag.rs:382`); ARTIFACT_KEY_GENERATION 30 → 31 (`tag.rs:416`);
  ARTIFACT_VERSION 10 → 11 (`artifact.rs:98`); FINE_VERSION 16 → 17, L2_VERSION 10 → 11 (`fine/tile.rs:59`, `:77`). Every
  first solve again, one planet at a time (desert world 27.7 GB, home 25 GB), then `store_prune`, then the advance calculation.
- THE CONVERGENCE GATE (B39/B47, B56's noise rule) at 414 and 828 passes with the chaos twins — needed because the deposit
  and the shelf are new numerics (the covered set at its 64-round bound in 56 passes; the freeboard's fixed point new); ~4
  home solves, ~9–10 h one at a time [A]; on the owner's word (B74), after S1 and before S6. The pins at S6, on his word.

---

## 3. What crosses: the structure record (THE SL6 ASK)

### 3.1 The fields per node (ARTIFACT_VERSION 11, the shard's store and the row tile)

| Field | Form | Why the receiver cannot compute it |
|---|---|---|
| `B`, the cover's base | i16 whole metres over the ladder radius (as `z_m`); kept where the cover is gone (base over the ground) so contacts slope correctly toward a cover edge | the integral of every rock step since the first land |
| package count, plus the belt flag | u8 | solve history |
| per package: thickness (u16 m), age (9-bit pass) + setting (3 bits) + folded (1 bit), share (u8) | 5 B | solve history |
| belt nodes only: tectonic uplift `U_tec` (i16 m, the bench's `rock_uplifted`) and plate-boundary distance `d_b` (u16 at 128 m steps, to 8 389 km) | 4 B, about 5 % of nodes | `d_b` comes from the seed's first land, so it could in principle be recomputed, but that costs the planet's land and belts (about 70 s, GBs) per client; `U_tec` is solve history |

Sizes for the home planet: 8 871 936 nodes, 2 166 tiles of 4 096 [A]. P̄ is the mean packages per node over the globe, which
is UNMEASURED. About 62 % of nodes hold any (the laid stock on both crusts) [ESTIMATE].

| P̄ | Raw, whole planet | Raw per tile (rows today 40 KB) | Coded (Rice on neighbour deltas, 35–65 % of raw) |
|---|---|---|---|
| 0.6 | 55 MB | 25 KB | 19–36 MB; 9–16 KB a tile |
| 1.5 | 95 MB | 44 KB | 33–62 MB; 15–29 KB a tile |
| 2.5 | 139 MB | 64 KB | 49–90 MB; 22–42 KB a tile |

[A]: fixed part 17.7 (B) + 8.9 (count) + 1.8 (belts) = 28.4 MB, plus 5 B × P̄ × N. The coded share is from the fine tiles'
coder (463 → 303 KB, B85). That share is an ESTIMATE until S0.

### 3.2 How it rides, and the alternatives

The whole record sits in the shard's store, folded into the digest. Per tile it rides the existing `BulkMsg::ArtifactTile`
(`crates/wire/src/channels.rs:475`), whose `rows: Vec<u8>` is "the generator's own form": the form grows a coded structure
block after the rows at the version's flag day — **no new arm**. Only near the eye (the rows' own tile ring); orbit reads the
far shares (§5.4). One path through the gateway (B88), relayed undecoded; the realm's statement about itself (SL3).

- **(a) THE COLUMN (recommended):** all of B226 (2) and B229 (1), and exactly what B99 step 4's solid pass needs — the
  substance at any depth.
- **(b) SLIM** — `B`, one setting byte, the belt words (~3.2 B a node, 28 MB raw): no succession (a marine package under a
  fluvial one), no isochron tilt, no interfingering; the beds inside fall back to a per-bed draw, which the owner refused.
- **(c) NOTHING NEW** — the shard's surface-plane rock (B178 Q4) and the far shares (Q5) only: right at the surface but
  texel-quantised on walls, no substance at depth for digging or the volume, and the client cannot evaluate the rule.

---

## 4. THE OUTCROP RULE: `vd_terrain::structure::rock_at(dir, h) -> PointRock`

One function in the one generator. The shard's fine solves and the client's CPU call it with the same integers (SL10). It is
built from `Gi`, `Gf` basic operations and `vd_recipe` kernels only, with no transcendental and no trig (the fold uses a
triangle profile). `PointRock` = `{stratum, package (age), unit, folded, basement}`.

### 4.1 The algorithm

1. **The stencil.** Take the 16 nodes the rows' Catmull–Rom read takes at `dir` (`artifact.rs:2279-2299`, with its corner
   fallback). Every surface below is interpolated with the SAME weights as the drawn ground, so a contact is as smooth as the
   ground. There is no bilinear crease and no node step: this is the "lawful smooth field" of B229.
2. **Isochrons.** For each age `t` in the union of the 16 columns (typically 2–12 ages), node `i`'s isochron height `h_i(t)`
   is the top of its youngest package laid at or before `t`, or `B_i` if there is none. A package absent at a node (never
   laid, or eroded) has zero thickness there, so it **pinches out** between nodes. `H(t) = Σ wᵢ hᵢ(t)`, and the same for
   `H_B`.
   ★ **AMENDED IN S2 (2026-11-18, observed failing first):** as written, a contact ERODED at a node collapses to that
   node's eroded top, so the interpolated contact is dragged down to the ground wherever a valley cut it: the rule of V's
   pointed UP-dip (the valley's contact 3 quarter-nodes up-dip of the plateau's) and a valley floor's inlier read the younger
   rock. Built instead (`vd_terrain::structure::outcrop::isochron_m`): a node's contact at `t` is EXACT where rock laid
   after `t` buries it; where nothing younger lies on the node (eroded or never laid) it stands at least at the node's own
   top, at the mean of its own eight neighbours' buried contacts — so a dipping contact runs on into the air over a valley
   and the ground cuts it, and a formation never laid still pinches out (its contact falls to the node's top). The
   neighbours are the node's own (the lattice's ring), so each node's isochron is the same in every stencil: no seam at a
   node line.
   ★ **AMENDED AGAIN (2026-11-18, the home planet's outcrop maps, B233):** the first maps at 300/150/50 km drew node squares,
   steps and a checkerboard on the flat coastal plains, four causes measured: (1) a contact the ground meets at a node TIED
   with the ground there, so a younger formation's edge ran through the node centres along the lattice's lines — the eroded
   contact now stands at least the SIGNED PINCH-OUT over the node's top (the buried neighbours' younger cover, weighed four
   an edge and one a corner as the B-spline weighs them at the node, over six: a straight edge's zero midway between its
   rows, a lone node keeping its sign); (2) the Catmull–Rom's negative lobes rang such margins into slivers — each contact is
   now the drawn ground `Z` (the rows' Catmull–Rom) plus its DEPARTURE `hᵢ(t) − zᵢ` read by the cubic B-spline (positive,
   variation-diminishing), and the base the same; (3) a layer's system came from one dominant node and switched along the
   lines between nodes — now the system with the most rock under the quintic B-spline's weights over the 6 × 6 block; (4)
   the ages came from the 16 nodes while their isochrons read the nodes' own neighbours, so an age held one node further out
   appeared or vanished where the stencil moved — the ages now come from the block; and a bare column's top is its ground
   (the record keeps its cover's base in the air, up to 1 km over a plain at the sea, which lifted every contact round it in
   a square), its base an eroded contact like any other. A buried contact then follows the ground between nodes by the two
   kernels' difference (tens of metres under rugged 8 km ground).
3. **Fold lift (folded ages only).** `F(p) = A(p)·tri(φ(p))`.
   - φ = d_b(p)/λ(p) + a hashed phase per belt. The axes therefore run along the boundary's strike, as Alavi 2007 and Vernant
     et al. 2004 [S/2, fold doc §3.1] put them.
   - λ is Biot's gravity law, `2π√(σH/(2ρg))`. σ is the Zagros 40 MPa (NAMED, B223 Q3), ρ 2 500 kg/m³ (NAMED), and H is the
     folded packages' interpolated thickness. At 1 km that gives 5.67 km [A], which matches the bench's 5.7 km.
   - A = (λ/4)·tan θ, with tan θ = √(1 − c²)/c and c = 1 − e_fold. e_fold comes from `U_tec` by Airy thickening, less 20 %
     layer-parallel shortening (Sak et al. 2012, NAMED) (fold doc §2). θ locks at 60° (Ramsay 1974 [2]), which is a law of
     the process and not a cap.
   - Periclines come from an along-strike envelope with a named aspect ratio of 5–16 (Sattarzadeh 2000; Sak 2012; Alavi 2007
     [S/2, fold doc §3.2]). It is a hashed seamless field in the body's 3-D frame (chart-free, B176 Q13).
   - The base is a détachement and does not fold. A folded contact pushed under `B` reads basement.
4. **Superposition.** The point stands in the youngest age `t` with `H_base(t) + F ≤ h < H(t) + F` (`H_base(t)` the next
   older age's `H`): the youngest package whose base lies under it. Catmull–Rom's overshoot (≤ 9/32 of the stencil's range) can cross two contacts. When it does,
   the younger wins, which is the geological reading (the younger cut the older). If `h < H_B`, the point is **basement**:
   granite where the interpolated oceanic indicator (province code, 0/1) is under 0.5, basalt over it, so no straight edge.
   Gneiss and foliation are Q7.
5. **Unit (inside the package).**
   - Let `f = (h − base)/(top − base)` be the package's own time coordinate (the isochron rule of the cover doc §5.1). Units
     thicken into the basin with the package and stay laterally continuous, as beds do.
   - Unit boundaries are a binned Bernoulli process in `f`, the discrete Poisson process with geometric gaps. It is keyed
     `(seed, age, bin)` (a T9 identity draw) and computed with a 32-bit recipe hash that the shader computes identically (F4:
     integers agree on the GPU).
   - The bins' rate gives the setting's mean unit at the age's median preserved thickness (one u16 per pass in the head,
     about 0.8 KB). See §4.2.
   - Unit `k`'s rock is the setting's coarse member (sandstone, or evaporite in a closed arid basin) where `hash(age, k) <`
     the interpolated share, and its fine member (shale) otherwise. Where the share falls offshore, each unit turns from sand
     to mud at its own place: **interfingering** (Walther's law [M]), not a node edge.
6. **Its readings.** The solves read each PACKAGE's erodibility (its units are under their cell, so the units' harmonic
   mean by the share, B203's own rule; each rock's `(T_shale/T)²` and family as today, `refine.rs:630-690`); "the bed under
   it" of the hold is the package under the point, Perne's form where its fold bit is clear (B206's flat-lying rule, now per
   package, not per province). The drawing and the dig read the unit.

**Cost [A].** Per point: about 16 × (ages ≤ 12) multiply-adds, plus one search. Per 16 m tile, precompute each point's
interpolated contact list once (its `x, y` do not change), and keep only the per-pass search by height. That is +5–15 % on an
18 s tile (ESTIMATE).

**Tests (named, each observed failing first):**
- a planar contact crossed by a valley traces a V pointing down-dip (the rule of V's [2, cover doc §3.1]);
- an outlier on a hill, and an inlier in a valley floor;
- a pinch-out between two nodes;
- superposition when Catmull–Rom crosses;
- the fold's wavelength against Biot, and its lock;
- the same `PointRock` on the shard's path and the client's (no drift, SL10);
- no unit on basement;
- the moon: ejecta over basement, no units.

### 4.2 Unit thickness by setting: the published forms

| Setting | Form (law) | Mean (calibration) |
|---|---|---|
| Shelf, platform, river (reworked records) | exponential: Poisson unit tops (Kolmogorov 1951 [2]; Drummond & Wilkinson 1996, *J. Geol.* 104, 1–18 [2: index abstract]; Wilkinson et al. 1999, *J. Sed. Res.* 69, 338–350 [2]; Straub et al. 2012, *JGR* 117 F02003 [S, bed doc]) | platform unit 0.48 m (Wilkinson 1999, NAMED); river channel bodies about the bankfull depth (Bridge & Tye 2000 [M]), which the game's width law computes per node |
| Deep sea (event beds) | two-lognormal mixture (Talling 2001 [2]; Sylvester 2007 [S, bed doc]) | the Marnoso-Arenacea basin plain, NAMED |
| Lake, closed basin | exponential (reworked) | no lake calibration read; the platform's, MARKED |
| Ejecta, talus | none (massive breccia, scree) | — |

The form is a law; the mean has no law from the body's facts (bed doc, Verdict). Two caveats are stated:
- Not every Earth section is exponential: 16 of 56 matched in Burgess 2011 [2: AAPG abstract].
- Stratigraphic "orders" are cuts of a scale-free continuum (Schlager 2004, *Geology* 32, 185–188 [2: abstract]). So the
  package level is the solve's own time resolution, and the unit level is the named finest scale. There is nothing between
  them, and no 138 m stripe.

These metre-scale units sit under the 16 m geometry. Near the eye they draw as layered rock; farther off they fold to their
mix. The FORMATION-scale contacts that make escarpments and the stripes seen from afar are the packages: tens to hundreds of
metres, by the laws' own rates.

**THE BED SPACING DRAW RETIRES.** `sediment_m` is drawn at 20–80 m (`body.rs:1138`), which is a T9 defect (a physical number
drawn). With it go the `terrace` datum and `BedTable`.

---

## 5. The readers

### 5.1 The 128 m and 16 m solves (the shard)

- **`l2.rs:325-337`:** the `provinces` vector becomes `columns: Vec<PointColumn>`, each point's interpolated contact list
  (§4.1 cost). `BedLaw::{erodibility_at, hold, family_at, cycle_hold}` take `&PointColumn` instead of `Province`, so the
  hard-bed hold (B206) and the rock law (B211) read the point's own package (§4.1 step 6).
- **`l1.rs:805-813`:** `node_province[pnode]` becomes the same per-point column. Erodibility at `:316`, `:892`, `:919` and
  `:1077` reads it.
- **B229 (2), the 16 m solve that never settles,** is cured in the same slice (S3), before B229's closure is measured again.
  The per-point erodibility changes what it converges to, so the two are measured together.

### 5.2 The client's CPU (`vd_client::substance`)

The client holds the row tile's structure block and calls the same `rock_at`.
- **Per drawn piece's detail texel** (two per 16 m cell, as the detail atlas, B124) it writes the **structure words:**
  - the rock at the texel's ground and its package id;
  - the contact heights just above and below the ground, as f16 metres over the texel's ground;
  - the rocks beyond each.

  That is about 6 B a texel, built by the builders like `soil::tile_ground` (`soil.rs:352`).
- `NodeDraw::Land::province` and `TexelWords::bed_provinces` retire. The node's composition (`substance.rs:189`, `:537`)
  becomes the outcrop fold (§5.4).

### 5.3 The shader (`ladder_fade.wesl`)

- `province_rocks`, `bed_rock` and `bed_slot` (`:570-590`) retire, along with the band table's bed block.
- `material_words` / `material_words_near` (`:702-800`) read the structure words. The pixel's height (the eye-relative form
  `bed_slot` already uses: no planet-scale f32) picks below, at or above. The bracketing contacts interpolate between texels,
  so a contact crosses a wall as a smooth line at sub-texel position.
- Inside the package, the unit by the 32-bit recipe hash at the pixel's `f`.
- The relief, contact shadows and the two scales stay as built.
- **The gate G-OUTCROP-AGREE:** on captured frames, the share of pixels whose drawn rock differs from the CPU's `rock_at` at
  the pixel's ground point. ESTIMATE under 0.1 %, at contacts only.

### 5.4 The far rungs: the fold of the same (B227)

- **Rungs 7–12** (the 128 m tile's coarse copies, B83): each cell's rock shares are the area fold of `rock_at` over its
  finer cells. This is the surface plane's coarse copies (B178 Q4, approved on measured size).
- **8 km and up:** the FAR SHARES per node (B178 Q5, approved: about 3 B a node, about 27 MB raw for the planet; plus a
  pyramid of the same fold, ×4/3, shipped by level like the pyramid's parts). Orbit needs about 0.1 MB at 128 km nodes [A].
  - They are folded by the shard from its 128 m tiles; the advance calculation solves all land and shallow tiles (B217).
  - Where no tile is solved yet, the CLOSURE is `rock_at` sampled 16 × 16 over the node's own Catmull–Rom ground. The client
    can compute this itself from the rows and the structure it holds. It is replaced under the 0.5 s arrival ramp when a
    tile lands.
- **What shows from afar:** fold stripes at λ 4–16 km resolve wherever cells are under λ/2 (rungs ≤ 11). The basins' cover
  against the bare shields shows as contacts that follow the ground (V's, inliers), never the plates' bisectors or node
  squares.
- **S0 measures the closure** from 16 m to 128 m for the rock, as B228 did for the soil. A structure-scale contact should
  close far better than the soil, but that is UNMEASURED.

---

## 6. Prices and risks

| Item | Price (ESTIMATE unless stated) | Risk and its cure |
|---|---|---|
| Porting to `Gf` (sine series, Kelvin's series, CG) | 4–6 days | drift from the bench: the copy calls the game's functions, and the home digest of the copy-with-laws = the game |
| A home first solve | 130 min measured on the bench; 80–90 min with the parallel shelf | the desert world's 27.7 GB peak; one planet at a time |
| The convergence gate with twins | about 9–10 h (4 solves) | the shelf's covered set at its bound (56 passes); the freeboard's fixed point. Fail → the cause first (B54/B62's pattern) |
| The advance calculation, per world version | 26–53 h (B217) | the disk: home store 32 GB with about 13 GB free; `store_prune` first; a cluster run needs about 11 GB of room |
| The structure record | §3.1 (19–90 MB coded planet-wide; 9–42 KB a tile) | P̄ unknown → S0 measures it before the ask is final |
| The fine tiles | +5–15 % a tile | the 16 m solve's non-convergence (B229 (2)) compounds; cured in S3 |
| The client | about 6 B a detail texel; `rock_at` on the builders' idle queue | builder latency at login (B86); measured in S4 |
| The bare platforms (69 % basement) and the sea +109 m | readings | the owner may judge the far view too shield-heavy; the cure is a sea-level-history law (registered, not this move) |
| No limestone in new cover | — | the far view loses Earth's carbonate platforms; Q6 |

---

## 7. The build: slices, each ending in renders

| Slice | Work | Ends with |
|---|---|---|
| **S0** bench, no world change (4–6 d) | the column in `solve_copy` (setting, share, fold bit) on the home planet with every law and the sink (one solve, about 2.2 h, 25 GB), then the desert world, then the moon; P̄, raw and coded sizes; the units by §4.2 in `surface_bench --column`; the strike from the province outline against `d_b` (fold doc §3.4); the 16 → 128 m closure for the rock; the carbonate law researched beside (read-only) | maps (cover, settings, base, P̄) on three bodies; side views and top views at the eight stands, a basin rim, 168007/168008 and a belt; THE SL6 SIZE for Q1 |
| **S1** the macro laws in the game (1–2 wk) | `accommodation.rs` law by law, the copy calling it, the control green after each; the freeboard's fixed point; the parallel shelf; the column in the solve; Q5's coupling benched; GENERATOR 30 | the macro maps on three bodies, the timing; the gate asked |
| **S2** the artifact and `rock_at` (1 wk) | ARTIFACT_VERSION 11 (the coded block, the store, the digest), `structure::rock_at` and §4.1's tests, the client's parse | the 8 km closure's outcrop drawn from the rows at 300/150/50 km (CPU top views) |
| **S3** the fine solves (1 wk) | l1 and l2 per point; FINE 17, L2 11; B229 (2)'s cure | side views at the eight stands; the seam stand's past-S_c step across the node edge (B229's number) before and after |
| **S4** the drawing (1–2 wk) | structure words, the shader's pick and units; `bed_slot`, `BedTable` and `sediment_m` retired | renders at B225's stands and heights (2 m – 10 km) before and after; G-OUTCROP-AGREE |
| **S5** the far view (1 wk) | the surface plane's coarse rock fold and the far shares (B178 Q4/Q5) with their pyramid | orbit, 6 000 / 300 / 150 / 50 / 10 km renders before and after (B226 (1)) |
| **S6** the move | first solves one at a time, `store_prune`, the advance calculation, pins and gates on the owner's word | the window look |

---

## 8. Questions for the owner (recommendation first)

1. **SL6: the structure record per 8 km node, planet shard → client, in the row tile.** It is about 55–140 MB raw and 19–90
   MB coded planet-wide, and 9–42 KB coded a tile, against the rows' 40 KB raw. **Recommended: YES ON ITS MEASURED SIZE**
   (S0), coded, in `ArtifactTile`, no new arm: option (a). The slim form (b) refuses the owner's "kinds by setting, not a
   draw per bed". Option (c) gives no substance at depth.
2. **The inherited cover C_pre.** Zero, or a named platform of about 1 km (Sloss [S via Allen & Armitage])? It moves the bare
   share 69.2 → 62.4 %. **Recommended: zero.** Nothing is invented; the platforms' bareness stays registered with the
   sea-level history.
3. **The units below the package** (§4.2), with named Earth means (MARKED). **Recommended: yes**, in S4 as their own look
   (the other choice: packages only, the texture's own lamination inside).
4. **The fold's phase from `d_b`** (the belt words, about 1.8 MB raw planet-wide, inside Q1's record), or the strike derived
   from the province outline (no data). **Recommended: S0 measures the derived strike's error, then decide.** Ship `d_b` if
   the derivation draws stepped axes.
5. **The macro erodibility from the exposed rock** (the column) in place of B203's province harmonic mean. **Recommended:**
   bench it in the copy in S1, and adopt it only if the gate passes.
6. **Carbonate.** The new cover is clastic only: no limestone unless a production law joins (Bosscher & Schlager 1992 [M]).
   **Recommended:** research it beside S0 (read-only); it joins the move only if benched in time, otherwise registered.
7. **The basement.** Granite as the interim for all continental basement. Gneiss, the seeded plutons and the foliation (cover
   doc §4) come later with the buy list. **Recommended: yes.**
8. **The items queued for the move.** **Recommended:** only those benched and passing by S1, each named in GENERATOR 30's
   entry — the last pulse's per-node time (B216), the glacial epoch's five states (B210) if its 8 km copy has passed; B180's
   marine provinces on a waterless body are cured by the column itself; the rest stays registered.
9. **The gate run** (about 9–10 h, B74): **recommended before S6**, because the deposit's and the shelf's numerics are new.

---

## 9. Sources (beyond the three studies named at the top)

- Kolmogorov, A.N. (1951) [2: via Straub et al. 2012]: preserved beds as truncated increments.
- Drummond, C.N. & Wilkinson, B.H. (1996), *J. Geol.* 104(1), 1–18 [2: index abstract]: unit-thickness frequencies are
  exponential, and "nth-order cycles" are arbitrary cuts of a continuum.
- Wilkinson, B.H. et al. (1999), *J. Sed. Res.* 69(2), 338–350 [2: bed doc]: Poisson unit tops on platforms; 0.48 m.
- Straub, K.M., Ganti, V., Paola, C. & Foufoula-Georgiou, E. (2012), *JGR* 117, F02003 [S: bed doc].
- Sylvester, Z. (2007), *Sedimentology* 54, 847–870 [S: bed doc]; Talling, P.J. (2001) [2: via Sylvester].
- Burgess, P. (2011), AAPG annual meeting abstract (Search and Discovery) [2]: 16 of 56 sections exponential.
- Schlager, W. (2004), *Geology* 32, 185–188 [2: abstract and the VU repository record].
- Allen & Armitage 2012; McKenzie 1978; Sleep 1971; Green et al. 2013 [S: cover doc]. Parsons 1982 [S: sink doc].
  Davy & Lague 2009; Hergarten 2020; Yuan et al. 2019; Guerit et al. 2019 [S: deposit doc]. Kenyon & Turcotte 1985
  [2, MARKED].
- Biot 1961; Ramsay 1974; Sak et al. 2012; Alavi 2007; Sattarzadeh et al. 2000 [S/2: fold doc].
- Bridge, J.S. & Tye, R.S. (2000), *AAPG Bull.* 84 [M]: channel-body thickness against bankfull depth.
- Bosscher, H. & Schlager, W. (1992), *Geology* 20 [M]: light-limited carbonate production.
- Hallermeier, R.J. (1981) [M; the game's B120 law]. Walther's law; Steno's superposition [M].
