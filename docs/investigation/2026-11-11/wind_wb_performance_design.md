# W-B, the two-layer climate with the winds inside the step — the performance design (ruling B244)

> DOCUMENTS ONLY (the owner: "W-B speed design (Recommended)"): no code changed, no planet solve run. It follows the wind study
> `wind_research_resumed.md` (§4.2, Q6; §8–§9: every lawful one-layer reading of the belts' shape and the cells' mass flux has
> stopped) and the parked two-layer bench (`docs/investigation/2026-11-01/two_layer_climate_design.md` §11–§11.13, rulings
> B164–B173; the code behind its switches in `seasons::{balance, layer, vapour, chain}`).
> Marks: **[M]** measured for this design (2026-11-11: the parked bench's `chain-cool aquaplanet` on a relinked copy that keeps
> its symbols, profiled by macOS `sample` at 1 ms; the machine shared with another agent's work, so the times are ~2× the quiet
> record's); **[R]** the repo's record (the two-layer design's §11); **[S]** read at source for this design; **[2]** second-hand;
> **[A]** this design's arithmetic — an estimate until a bench step measures it.
> Picture: `~/Downloads/voxeldust_wind_wb_2026-11-11/where_the_time_goes.png`.

## 0. The answer in brief

1. **The hour was the loop, not the step.** A parked two-layer YEAR costs ~4 s (quiet) against today's ~0.3 s, but the chain cost
   ~1 h because no variant ever settled: the year never became periodic (calls ran 6 → 400 years) and the spin-up ran to its 30-call
   bound. The one run whose loop was cut (the winds HELD, §11.8 of the two-layer design) settled in 5 calls and passed the settle
   gate in 2 more calls (170 s) [R]. **Speed follows convergence.**
2. **The bound is reachable on paper.** Cutting the year's cost 5–7× costs nothing in physics, keeps the same answer and gives the
   same bytes on any number of cores (§3: the three serial solvers parallel by rows; a zonal-mean coarse correction for the
   conjugate gradient; the flat air's two solves where it does three; the sea layer's condensation level warm-started). Then the
   winds solved inside the step can cost ×1.5–2 on the year. That puts the cold aquaplanet chain at **34–75 s against the
   ≤ 70 s bound**, the home chain at ~1.2–1.4× today's, and the macro solve at about +2 min per first solve [A]. All of this holds
   only IF the in-step fixed point contracts.
3. **The decisive unknown is whether that fixed point contracts at all.** Published two-layer tropical models carry a physical
   evaporation–wind instability (Neelin, Held & Cook 1987 [S]: unstable low-frequency modes, 30–50 days). The bench's ~26-day mode
   (§11.8) may be partly that instability rather than numerics. **Step 1 is therefore a GO/NO-GO** measured on today's slow code in
   ~3 days, before any speed work: does the step's own fixed point (the winds, the air, the water and the layer together) contract,
   does the year become periodic, and does the settle gate pass?
4. **RECOMMENDED**: the row-level implicit coupling. The cells' law reads only zonal means, so the wind ↔ evaporation ↔ heating loop
   closes on the 90 rows. It is solved by a two-grid scheme: Newton on the rows, the 2-D step once or twice a step with a
   full-approximation correction (Brandt 1977 [2]). The speed set comes after GO, and then the three bodies' gate. **Price: 8–9
   days if GO, 3 days if NO-GO.** If NO-GO, W-B stays parked, today's chain stands, and the owner decides whether to research the
   damping law (Q4).

## 1. Where the hour goes (measured)

### 1.1 Today's one-layer chain (the aquaplanet, 6 threads) [M]

The cold chain took 35 s (the record's quiet machine: 17 s): call 1 took 27 s (the cold periodic year, 30 years) and call 2 took 8 s
(1 year). By share of the busy CPU (all threads):

| Component | Share |
|---|---|
| mountain rain on the nodes (once a call, parallel) | 43 % |
| the year's air solve (conjugate gradient, 18 iterations a step) | 24 % |
| Gill's heated winds (once a call) | 16 % |
| memory traffic | 7 % |
| the chain's glue | 5 % |
| the vapour solve | 3 % |

Per quiet call: ~3.5 s for the season's work, plus ~0.3 s for each year the balance steps.

### 1.2 The parked two-layer year (the aquaplanet; WTG band, both branches, season winds; 6 years a call) [M]

Call 2 took 61 s for 6 years, about 8.8 s a year here (the record's quiet machine: 3.7–4.1 s [R]). By share of the busy CPU:

| Component | Share |
|---|---|
| the sea layer per cell per step (its condensation level by Lambert's W, `powf`) | 30 % |
| the air solve (133 iterations a step: three conjugate gradients under the flat air, ~45 each against the one layer's 18) | 25 % |
| mountain rain | 23 % |
| Gill | 7 % |
| the stepped water | 5 % |

Only ~1.4 of the 6 threads were busy on average. The main thread's wall time, which is the year's critical path, splits as follows:

| Main thread | Share of wall |
|---|---|
| the air solve, SERIAL | 40 % |
| the stepped water's sweeps, SERIAL | 29 % |
| waiting for the parallel sea-layer pass and the season's workers | 29 % |
| the step's setup | 2 % |

The air's conditioning explains the extra iterations [A]. The air column's heat capacity `c_p·p_s/g` (~10⁷ J/m²/K) is a twentieth of
the 50 m sea slab's that sets the one-layer diagonal. The diffusion's coupling therefore dominates each row, and the row
preconditioner leaves the meridional (zonal-mean) modes to the iterations.

### 1.3 The hour's arithmetic [R/A]

A chain costs calls × (season work + years × cost of a year). The parked variants:

| Variant | Calls | Years a call | Cost | Settled? |
|---|---|---|---|---|
| season winds | up to the 30-call bound | 6–25 | 30–120 s a call | never |
| winds stepped | up to the 30-call bound | 400, never periodic | ~24 min a call (one unbounded call ran 3 h 55 min) | never |
| winds held (§11.8, a diagnostic) | 5 | few | perturbed start back in 2 calls, 170 s | **yes** |

At 4 s a year, 10 calls × 60 years ≈ 40 min, which is the "~1 h". The held-winds run shows the cost of a SETTLING two-layer chain:
a few calls of a few years each.

### 1.4 What the bound means

The coordinator states it as "≤ 4× today's call, 17 s → ~70 s". This design reads it on three yardsticks, all on a quiet machine
(Docker stopped, B30):
- **the cold aquaplanet chain**: 17 s → ≤ 70 s;
- **the cold home chain**: today 216 s on 12 threads → ≤ ~14 min;
- **the macro solve's warm call** (every 8th pass, ~52 calls over 414 passes, B101): ≤ 4× today's (~20 s a home call [A]).

The home planet's bound is the easy one. Its call is dominated by the node-level work (mountain rain over the macro lattice's millions of nodes),
which W-B does not touch: the climate grid is the same 16 200 cells on every body.

## 2. What has to be solved

§11.12 of the two-layer design left one loop: THE CELLS' WINDS SOLVED OUTSIDE THE STEP THEY DRIVE. The loop runs wind → bulk
evaporation and sensible heat → the band's heating and storage → the cells' winds. It is stiff, and an explicit lag (a call, or a
step) turns it into a growing oscillation. The held winds settle because they cut it.

What W-B needs is ONE FIXED POINT A STEP: the step's winds read the step's own temperatures, storage and water, so the step is
`X^{n+1} = Step(X^n, U(X^{n+1}))`.

The structural fact that makes this cheap: **the cells' law reads only zonal means** — the rows' net heating, their moist energy and
their temperature (`wind::winds`: the transport at the row edges, the rising branches, ψ, the Ekman balance). The loop therefore
closes on 90 rows, not on 16 200 cells. Gill's land–sea departures stay each season's, as in the parked bench (≈ 0 on the
aquaplanet; a registered lag on Earth and home, its effect read in step 3).

## 3. The candidate routes

| # | Route | What it does | Cost on the year [A] | Settle risk | Verdict |
|---|---|---|---|---|---|
| 1 | **Anderson on the whole step** (the winds as the fixed point's variable, the full 2-D step a round) | iterate the step k times, accelerated (Walker & Ni 2011; the repo's `seasons::accel`) | ×k, k ≈ 3–10 | measures the contraction directly; diverges if the loop is physically unstable | **the first MEASUREMENT** (step 1), not the build: too costly at k > 3 |
| 2 | **The row-level implicit coupling** (two-grid: Newton on the 90 rows' winds against a zonal-mean model of the step, the 2-D step solved once or twice with the full-approximation correction, Brandt 1977 [2]) | the loop solved where it lives (the rows); the 2-D fields refine it | ×1.5–2 (warm-started second solves) | converges where route 1 does, in fewer 2-D solves; the same physics | **RECOMMENDED** |
| 3 | **Fewer, longer steps** with the coupled implicit step (64 → 32 a year) | halves the steps | ÷2 | backward Euler damps a fast physical mode and could hide it; the seasonal cycle's accuracy is read at N and 2N (B39) | **only as numerics**, after GO, adopted if N/2N agree within B47's tolerance |
| 4 | **The winds diagnosed from the step's own balance** | the cells' law is already diagnostic; what is missing is reading the step's OWN storage | part of route 2 | — | folded into route 2 |
| 5 | **A zonal-mean air + stationary waves** (the MIT/GISS 2-D model's form: one well-mixed air a latitude belt over each kind of surface, Sokolov & Stone 1998 [S]) | the air solve becomes 90 rows (nearly free) | ÷3–5 | **loses the continents' winter air** (one air over Siberia and the North Pacific): land seasons too mild — the land's swing is already ~half the large-continent runs' (B148) | **refused as the air's form**; its row level kept as route 2's coarse grid |
| 6 | **Warm starts and Anderson on the periodic year** (the year-start's slab, air and water carried from the last call; the macro solve's calls every 8th pass) | fewer years a call: 25+ → 2–4 | years a call ÷5–10 | none if the year map contracts; it is the year's own fixed point | **YES** (numerics) |
| 7 | **Coarser rows for the 2-D air** (a 4° air over the 2° surface) | ~÷8 on the air solve | ÷1.5–2 on the year | a second grid and its interpolation; seams or straight lines (B233) at its cells | **not needed** if routes 8–10 deliver |
| 8 | **The solvers parallel by rows** (the conjugate gradient's preconditioner and matrix product per row; the dots as per-row partial sums added in row order — the same bytes on any number of cores, B64) | the 40 % + 29 % serial path on 14 cores | ÷2.5–4 on those parts | none | **YES** |
| 9 | **A zonal-mean coarse correction for the conjugate gradient** (a two-level preconditioner: the rows' own blocks + one tridiagonal solve for the zonal means — deflation, Nicolaides 1987 [2]) | the meridional modes the row blocks leave to the iterations, solved exactly | the air's iterations ÷2–4 | none (the same answer to the solver's stop) | **YES** |
| 10 | **The flat air's two solves where it does three** (the field is affine in the band's level: the third solve is the first two's combination); **the sea layer's condensation level warm-started** from its last step (Halley's iteration from a near root: 2–3 steps against up to 64) | numerics | ÷1.3 on the air; ÷2–3 on the layer | none | **YES** |

## 4. The published two-layer forms to reuse

| Source | What it is | Fit to the chain | Verdict |
|---|---|---|---|
| Held & Suarez 1978, a two-level primitive-equation model for climate sensitivity [2: cited by North et al. 1981's review, not read] | time-stepped 3-D dynamics on two levels | a GCM: its climate is its run's statistics | refused as a law (B113, "we don't need any sims") |
| QTCM1 — Neelin & Zeng 2000 (JAS 57, 1741), Zeng, Neelin & Chou 2000 (JAS 57, 1767) [S: the abstract and §2 of the latter] | ONE vertical temperature mode on the quasi-equilibrium profile of deep convection (a Galerkin basis from QE's analytic solutions) + a land model; prognostic dynamics on an Arakawa-C grid with a ~20 min step (CFL), "less than 5 min CPU time per year of simulation" on a 1998 workstation | its QE vertical structure is the flat band's law (§11.12, Sobel & Bretherton 2000); its dynamics are a time-stepped circulation (a sim, and minutes per periodic year) | **reuse the QE structure (kept); refuse the dynamics** |
| The MIT/GISS 2-D statistical-dynamical model — Yao & Stone 1987, Stone & Yao 1987/1990, Sokolov & Stone 1998 (Clim. Dyn. 14, 291) [S: §1–2 of the 1997 report version] | zonally averaged primitive equations, 24 latitudes × 9 levels, parameterized eddies; "up to four kinds of surface in the same grid cell … while the atmosphere above is assumed to be well mixed horizontally"; "about 20 times faster than the GISS GCM" | the row-level coupling is its idea; its one air a belt loses the continents | **reuse the row level (route 2's coarse grid); refuse the zonal air** (route 5) |
| Lapeyre & Held 2003 (two-layer QG) [S, §8] | the eddies' diffusivity | not a climate model | in (eq. 11, §8–§9) |
| Neelin & Held 1987 (GMS); Bischoff & Schneider 2014/2016; Sobel & Bretherton 2000 (WTG) [repo] | closures | in the chain and the parked bench | kept |
| Neelin, Held & Cook 1987 (JAS 44, 2341) [S: abstract] | "feedback between zonal wind perturbations and evaporation can create unstable, low-frequency modes in a simple two-layer model of the tropical troposphere" (30–50 days) | the settle risk (§5) | a READING for step 1 |
| Numerics: Walker & Ni 2011 (Anderson) [repo]; Brandt 1977 (FAS multigrid) [2]; Nicolaides 1987 (deflated CG) [2] | solvers | the same answers to their stops | used |
| Rust crates | none runs an atmosphere fit for every body (B163, searched); sparse or linear-algebra crates work in f64 outside the `Gf` fence and cannot promise the same bytes on any core count | — | none |

## 5. The recommended route

**THE ROW-LEVEL IMPLICIT COUPLING (route 2), behind the speed set (routes 6, 8–10), gated by step 1's GO.** In each of the year's
steps:
1. **The coarse problem (the 90 rows).** The step's zonal-mean budgets — the air, the sea slab and the water per row, coupled in
   latitude by their transports (tridiagonal) — with the cells' winds read from the step's OWN row transport (net heating less the
   step's storage). Solved by Newton on the 180 row winds. The Jacobian comes from the bulk law's per-cell sensitivities summed per
   row (explicit) through the rows' tridiagonal response (`O(rows²)`, microseconds). The 2-D fluxes' zonal means less the row
   model's own fluxes enter as the full-approximation correction, frozen during the Newton.
2. **The fine problem (16 200 cells).** One 2-D step with the coarse winds: the air (the flat band's two solves, the parallel
   two-level conjugate gradient), the water, the sea layer per cell.
3. **The correction updated; the rows solved again.** A second 2-D step only where the winds still move more than the stop. The stop
   is numerics: the winds' change under a stated tolerance, its rounds counted and reported, never a cap on the physics.

After each year comes **the year's own fixed point**: Anderson on the year-start slab, air and water (route 6) in place of plain
repeated years, warm from the last call. **The step count** (64 → 32) is read at N/2N after GO, adopted only if it passes.

THE BUDGET [A], quiet machine (the season's work per call ~3.5–4 s, unchanged):

| | The year | Years a call | Calls | Cold aquaplanet chain |
|---|---|---|---|---|
| today, one layer | 0.3 s | 30 cold, 1 warm | 2 | 17 s |
| parked two-layer (never settles) | 4 s | 6–400 | 30 | ~1 h |
| the speed set alone (routes 8–10) | 0.6–0.8 s | — | — | — |
| + the in-step coupling (route 2, ×1.5–2) | 0.9–1.6 s | 2–4 (route 6) | 4–6 | **34–75 s** (13 s one-layer cold call + the two-layer calls) |
| + 32 steps a year (route 3, if N/2N pass) | 0.45–0.8 s | 2–4 | 4–6 | 30–56 s |

The other two yardsticks:
- **home**: today's 216 s plus ~12 calls × 3 years × ~1.2 s ≈ 260–300 s (1.2–1.4× today; the bound 4×);
- **the macro solve**: 52 warm calls × ~2 s ≈ +2 min per home first solve.

**The settle gate is binding (B167).** A cold start and a 5 K-warm, 30 %-drier start must reach one state within the noise rule, on
three bodies, before anything else is read. B39's convergence gate with twins follows, then the same bytes on 1, 5 and 16 cores.

## 6. The risk, plainly

Every parked variant failed on convergence, and the last diagnosis (§11.12) is an explicit coupling of a stiff loop: a NUMERICAL
cause, which route 2 removes.

But the evaporation–wind feedback is also a published PHYSICAL instability of two-layer tropical models (Neelin, Held & Cook 1987),
and the bench's ~26-day mode lies near its band. If the coupled step's fixed point contracts and the year still does not become
periodic, the climate holds a real internal mode. Then:
- no solver settles it;
- the law needs the damping nature has. Candidates: the cells' momentum adjustment (the boundary layer's spin-down `δ/(C_D·|U|)`),
  the eddies' momentum flux, the free troposphere's own WTG damping. Each is its own research and ruling.
- or the owner rules that the climate is the time mean over the mode (the settle gate on means).

Step 1 measures which case holds before any money goes into speed.

## 7. The bench plan (every step with pictures, memory `bench-visuals`; maps checked for straight calm rows, B233)

| Step | Days | What | Gate |
|---|---|---|---|
| 1 GO/NO-GO | 3 | the in-step fixed point on today's slow code, the aquaplanet first: route 1's Anderson on the step's row winds (the contraction factor per step, its rounds), then route 2's two-grid; the year's periodicity; the settle gate (cold and perturbed starts) | **GO** if the in-step rounds average ≤ 3 full 2-D solves, the year periodic within its tolerance, the settle gate passes. **NO-GO** → W-B stays parked, report with numbers |
| 2 the speed set | 2–3 | routes 8–10 + 6 (parallel rows with ordered sums, the zonal coarse correction, the flat air's two solves, the warm condensation level, Anderson on the year); then route 3's N/2N reading | the same bytes on 1, 5 and 16 cores; the cold aquaplanet chain ≤ 70 s on a quiet machine |
| 3 three bodies | 2 | home (stored ground), Earth's charter, the aquaplanet: §4.1's readings (the shape gate first, the medians, ψ at the solstices, the polar band and belts, the settle ≤ 12 calls) and the energy gate (latent + sensible = the air's radiative loss); home's chain ≤ 4× today's | the settle gate on all three; the readings against ExoPlaSim, NCEP and the aquaplanets as readings (B38) |
| 4 the owner's look | 1 | maps today / two-layer against NCEP (Earth) and ExoPlaSim's readings (home), the zonal wind, ψ at the solstices, the shape gate, the cost chart | the owner's word |

**Price**: 8–9 days if GO; 3 days and a report if NO-GO.

After it, still unbuilt and not priced here, the physics stages that W-B's readings will ask for: B′ the rain by the column's
saturation; C′ the clouds' radiation; the free troposphere's RH past saturation (§11.8's registered defect). Then the one world move
with the queued generator items (B165).

## 8. The ground rules it keeps

- **B23/B38**: no cap, no knob. The new stops are numerics tolerances with their rounds reported; the step count is a resolution
  read at N/2N. Earth and ExoPlaSim are readings only.
- **B64**: the same bytes on any core count.
- **B233**: the winds' rows are zonal as today; every map is checked for straight calm rows, as §8–§9's reading does.
- **SL6**: NOTHING NEW CROSSES — the climate record's fields stay; their values change at the world move.
- **B74**: no suite, gate or coverage run without the owner's word (step 2's same-bytes check asks for it when due).
- **B99/B105**: the bench code stays behind its switches until the owner's word.

## 9. Questions for the owner (each with a recommendation)

- **Q1 THE BOUND'S YARDSTICKS** — the cold aquaplanet chain (≤ 70 s), the cold home chain (≤ 4× 216 s) and the macro solve's warm
  call (≤ 4×), each on a quiet machine? RECOMMEND: yes, all three.
- **Q2 THE ORDER** — step 1's GO/NO-GO on today's slow code before any speed work? RECOMMEND: yes; the hour was the loop, and speed
  spent on a loop that does not close is waste.
- **Q3 THE COUPLING'S FORM** — the row-level two-grid (route 2), with plain Anderson on the step only as step 1's first
  measurement? RECOMMEND: yes.
- **Q4 IF THE YEAR KEEPS A MODE** (the in-step fixed point contracts but the year is not periodic: a physical evaporation–wind mode)
  — research the damping law nature has, or rule the climate a mean over the mode? RECOMMEND: the research first, as its own step
  and ruling; no change to the gate's definition without the owner's word.
- **Q5 THE STEP COUNT** (64 → 32) as numerics, adopted only if N and 2N agree within B47's tolerance? RECOMMEND: yes, measured after
  GO.
- **Q6 THE PARALLEL SOLVERS** (by rows, the sums in row order: the same bytes on any number of cores)? RECOMMEND: yes.
- **Q7 THE PHYSICS STAGES** (B′, C′, the free troposphere's humidity) wait for GO? RECOMMEND: yes.

## 10. Sources

Read for this design [S]:
- Zeng, Neelin & Chou 2000, "A Quasi-Equilibrium Tropical Circulation Model — Implementation and Simulation", J. Atmos. Sci. 57,
  1767 (the abstract; §2's numerics and cost, `www2.atmos.umd.edu/~zeng/papers/ZNC.pdf`);
- Neelin & Zeng 2000, J. Atmos. Sci. 57, 1741 (the abstract, via its index records);
- Sokolov & Stone, "A flexible climate model for use in integrated assessments" (Clim. Dyn. 14, 291, 1998; the MIT Joint Program
  report version's §1–2);
- Neelin, Held & Cook 1987, J. Atmos. Sci. 44, 2341 (the abstract).

From the repo's record [R]: the two-layer design §11–§11.13 (B164–B173); the wind study §4, §8, §9; `seasons::accel` (Walker & Ni
2011).

Second-hand [2]: Held & Suarez 1978 (J. Atmos. Sci. 35); Brandt 1977 (the full-approximation multigrid); Nicolaides 1987
(deflated conjugate gradients); Emanuel 1987 (the evaporation–wind feedback).

## 11. Step 1 run (ruling B245, "Step 1 now, all recs") — NO-GO

**Built** (bench only; the game's climate byte-identical with every switch off — `climate-digest` on `home29.art`: record
`4e27d0c5aca7e00f`, season rows `a696ea11de92934e` [M]):
- **The in-step fixed point** (`seasons::balance::StepFixed`, `TwoLayer::step_fixed`; `VD_BENCH_STEP_FIXED=anderson|picard`,
  `VD_BENCH_FIXED_TOL` (0.01 m/s), `VD_BENCH_FIXED_BOUND` (12)). Each of the year's steps keeps its start, reads the cells' winds
  of its own state (`wind::winds` on the step's air, sunlight and storage), and is solved again from its start until the rows'
  winds agree within the stop. The fixed point's variable is the 90 rows' east and north winds (the cells' law reads only zonal
  means, §2). The solves are combined by Anderson's acceleration (depth 4, the repo's `seasons::accel`) or read as they came
  (Picard).
- **Probes:**
  - `VD_BENCH_FIXED_PROBE=<step>`: the map's Jacobian by finite differences (180 full solves, 0.1 m/s each), then Newton on it
    frozen. With it the base is solved twice, a determinism check.
  - `VD_BENCH_FIXED_LINE=1`: the map along the Newton step against its own linear prediction.
  - `VD_BENCH_SPIN_BOUND`: the spin-up's call bound.
- **Readings:** `Year::fixed_{solves, trace, rms, at, jacobian, repeat, line}`.
- **`chain-cool earth`**: Earth's charter on Earth's relief.
- **Each start's winds** written as `chain-winds` writes them (`<tag>_cold_*`, `<tag>_warm_*`).

The base is §11.12's parked chain (the water stepped, the radiation in the step, the flat tropical air, both rising branches)
with the winds solved inside the step.

### 11.1 The readings [M]

| Reading | Aquaplanet | Earth's charter |
|---|---|---|
| **(1) the in-step solves**: Picard, 12 solves on all 64 steps of a year | never met 0.01 m/s; the largest row change's median 7–10 m/s at every solve, the root mean square 1.1–1.8 m/s | — |
| Anderson (depth 4), 12 solves | never met; median 4–8 m/s, RMS 0.8–1.5 m/s; the worst rows at ±5°–19° (the trades, the cross-equatorial lower branch, the flat band's edge ±13.8°) | at ≤ 3 solves: never met (every call) |
| The map's determinism (the base solved twice) | identical (0.0 m/s) | — |
| The step's Jacobian (step 21, the northern summer; 180 columns) | spectral radius **0.85 → 1.42 → 1.55 → 3.17** over calls 2–5; the dominant pair complex (oscillatory); its mode on the southern trades (u at 5°–11° S) and the lower branch (v at 7° S–1° N); one row's 1 m/s moves the other rows' winds by up to 12 m/s in sum | — |
| Newton on that Jacobian (frozen) | 8.9 → 2.9 m/s in 11 steps, not met | — |
| The line probe (along the Newton step) | the map within 0.02 m/s of its linear prediction for a move of 0.7 m/s, 0.13 at 1.4, 0.48 at 2.4, 1.2 at 3.5, 4.7 at 5.2. The step's own fixed point lies **~7 m/s from the last step's winds**; the residual is least (2.6 m/s) at 0.75 of the step | — |
| **(2) the year**, at the go budget (≤ 3 solves a step, 4 years a call) | the year's change 0.9–3.2 K a call (calls 2–8), never under 0.01 K | 0.12–4.7 K (calls 2–8) |
| The winds call to call | 7.7–11.1 m/s | **13 → 17 → 22 → 22 → 27 → 29 → 30 m/s (growing)** |
| The rain's worst change over its stop | 20–86× | 37–650× |
| **(3) the settle gate** (5 K warmer slab, 30 % drier layers) | **FAIL** — neither start settled in 8 calls; the two ends differ by 3.98 K in a cell's slab season, 2.91 K in the air, 6.3 mm/day in the rain (the largest rain 11.9); the slab past 0.5 K in 25–73 % of the seasons at 35° S–15° N; the perturbed start's winds 7.0–14.0 m/s call to call, its year 1.4–4.8 K | **FAIL** — neither start settled in 8 calls; the slab 7.62 K, the air 3.81 K, the rain 68.7 mm/day (the largest 50.7); the slab past 0.5 K in 36–74 % of the seasons from 45° S to 35° N; the perturbed start's winds 30.6–36.6 m/s call to call, its year 0.07–2.1 K |
| Cost per call measured (6 threads, shared machine) | ~150 s at ≤ 3 solves and 4 years (~37 s a year, ×4.2 the parked year); ~150–170 s at 12 solves and 1 year; today's warm call ~8 s here | ~190 s at ≤ 3 solves and 4 years |

**THE GO CRITERIA**:
1. ≤ 3 solves a step on average — **FAIL** (no step met the stop in 3, nor in 12, nor by Newton on its own Jacobian).
2. The year periodic — **FAIL**.
3. The settle gate — **FAIL** on both bodies (the two starts end several K apart, neither settled).

**NO-GO.** W-B stays parked, and today's chain stands, as the design's Q2 ruled. No speed work was done.

A reading only, from states that have not settled (the eighth call's season means): the shape gate's halves (10–20°, summer :
winter) came out the right way round on both bodies.

| Body | W-B step 1 | Today | NCEP |
|---|---|---|---|
| Aquaplanet | 1.5 : 3.8 and 2.7 : 5.4 m/s | 5.1 : 4.9 and 5.4 : 4.7 | — |
| Earth | 3.6 : 5.8 and 5.0 : 5.9 | 5.6 : 3.8 and 4.4 : 4.2 | 4.5 : 6.6 and 5.4 : 7.0 |

Earth's sea median was 5.1 m/s (NCEP 4.06) and its ψ at the equator 0.85 / 0.99 × 10¹¹ kg/s (today 0.65 / 0.44). The zonal winds
are near today's, and no straight calm row stands on Earth's maps (today's year map has two). The two-layer coupling points the
right way; it just has no state to stand in. Pictures: `<body>_zonal_u.png`, `<body>_psi_solstices.png`, `<body>_maps.png`.

### 11.2 The mode, plainly

What remains is not a numerical lag; route 2 removed that.
- **It is deterministic.**
- **It is smooth near the step's start.** The map holds its linear prediction to 0.02 m/s over a 0.7 m/s move.
- **It is oscillatory and amplifying.** The step's own loop has a complex dominant pair whose modulus passes 1 and grows from call
  to call (0.85 → 3.17).
- **Every step wants winds several m/s from the last step's.** The fixed point lies ~7 m/s away, deep in the map's nonlinear range.
- **Its structure:** the trades and the cross-equatorial lower branch at ±5–15°.
- **Its period in time:** the parked bench's own probe (§11.8 of the two-layer design) found ~4–5 steps (~26 days).
- **Its growth:** the gain above, and Earth's winds swinging more each call.

This is the EVAPORATION–WIND FEEDBACK of the published two-layer tropical models:
- Neelin, Held & Cook 1987 [S]: "unstable, low-frequency modes in a simple two-layer model of the tropical troposphere".
- Emanuel 1993, as Boos & Emanuel 2008 report it [S]: "purely baroclinic zonally symmetric circulations [are] unstable to WISHE".

### 11.3 The damping law nature uses — researched (read at source)

Boos & Emanuel 2008, "Wind–evaporation feedback and abrupt seasonal transitions of weak, axisymmetric Hadley circulations",
J. Atmos. Sci. 65, 2194–2214 [S: the abstract, §§3a–b, Table 1]:
- "The wind–evaporation feedback is found to be inhibited in models with linear dynamics because THE BAROTROPIC COMPONENT OF THE
  HADLEY CIRCULATION, WHICH IS COUPLED TO THE BAROCLINIC CIRCULATION VIA SURFACE DRAG, KEEPS SURFACE WINDS SMALL compared to
  upper-level winds".
- "the Hadley circulation cannot be represented in terms of a purely baroclinic mode; a barotropic mode must be added to obtain
  zonal winds that are simultaneously strong at upper levels and weak at the surface" (citing Burns, Sobel & Polvani 2006).
- **Their two-mode model:**
  - eq. 16: the wind `v = v₀ + T′·v₁`;
  - eq. 22: the baroclinic momentum, its drag on the SURFACE wind `C_D/H·|V|·(u₀ + u₁)`;
  - eq. 23: the barotropic vorticity, the same drag against the advective momentum flux convergence;
  - eq. 31: the linear meridional flow `v ≈ [1/(r² + f²)]·(N²(T − T̄)/χ)·∂E/∂y`, which follows the surface entropy flux's gradient
    — WISHE's coupling.
- **The feedback's release:** nonlinear momentum advection creates barotropic westerlies at the ascending branch, which removes the
  inhibition and gives ABRUPT transitions. So a weak cell and a strong cell can both exist, which also bears on the settle gate's
  premise of one state.

**The chain's surface wind is the purely baroclinic form.** The cells' lower branch carries ψ, and the Ekman balance
`f·v·δ = C_D·|U|·u` puts its whole Coriolis torque into the surface stress — the angular-momentum-conserving upper branch the wind
study §2.1 assumed. That is exactly the form Emanuel 1993 found unstable.

**The candidate law** is the barotropic mode coupled through the surface drag: the column's zonal momentum budget, in which the
surface stress equals the vertically integrated momentum-flux convergence (the mean flow's advection and the eddies'). It keeps the
surface winds weak where nothing converges momentum.
- On the one layer it needs that convergence, which §9 of the wind study found not closable there.
- In a two-mode dynamics it is native.

NOT BUILT: it is a law change (the owner's word), and the gate is not changed (B245).

### 11.4 Questions for the owner (each with a recommendation)

- **Q1 NO-GO accepted** — W-B stays parked, today's chain stands, the bench code stays behind its switches? RECOMMEND: yes.
- **Q2 THE DAMPING LAW** — register the two-mode surface wind (the barotropic mode by the column's momentum budget; Boos & Emanuel
  2008, Burns, Sobel & Polvani 2006) as W-B's prerequisite, researched and benched as its own step before any W-B resumes?
  RECOMMEND: register it now and do not start it now. It needs the momentum-flux convergence that one layer cannot close (§9), so
  it belongs to a two-level dynamics, which is a larger design.
- **Q3 THE GATE'S PREMISE** — the published axisymmetric WISHE gives abrupt transitions (more than one state). Should a resumed W-B
  report each start's state rather than assume one? RECOMMEND: no change now; bring it back with Q2's bench.

Pictures (`~/Downloads/voxeldust_wind_wb_step1_2026-11-11/`):
- `in_step_residual.png`: Picard, Anderson and Newton per solve, the line probe, the loop's gain by call;
- `periodicity_and_settle.png`: the year's change, the rain and the winds per call, both starts, both bodies;
- `<body>_zonal_u.png` and `<body>_psi_solstices.png` against today's (NCEP on Earth);
- `<body>_maps.png` (one colour scale, arrows).
