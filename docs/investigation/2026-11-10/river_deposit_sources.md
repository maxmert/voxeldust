# Rivers that also lay rock: erosion–deposition laws for the macro solve, sources (ruling B223, Q9)

A read-only literature study. Scope (B223's finding on laws 1–3: sunken land stays bare base rock on 72.8–98.2 % of it,
because the solve's rivers only cut and every grain crosses a sinking plain to the sea): which published law makes rivers
drop the load they cannot carry, at an 8 km node over Gyr, and how it would sit in `crates/terrain/src/solve.rs`. The shelf
and slope (law 4) are in `shelf_deposit_sources.md`; the accommodation laws in `cover_and_basement_sources.md` §2.

**Marks.** [S] = I read the full text or the quoted passage (PDF text extracted and searched). [2] = an abstract, a catalogue
record, a course handout or another paper's restatement (named). [A] = my arithmetic or derivation, inputs given. [M] = from
memory, unchecked this session. Every Earth number is a **reading** or a **named calibration**, never a target (B38).

**Read at first hand:** Davy & Lague 2009, Yuan et al. 2019, Guerit et al. 2019 (HAL author copies through the Wayback
Machine; HAL answers scripts with a bot wall), Shobe et al. 2017, Hergarten 2020 (open), Garcia-Castellanos 2002 (author's
copy, its table garbled), Heller & Paola 1992. **Not at first hand:** Flemings & Jordan 1989 (abstract); Paola et al. 1992
(through Heller & Paola and Whipple's MIT handout); Kooi & Beaumont 1994; Guerit et al.'s Data Repository (Table DR2, not
found); Carretier 2016; Braun & Willett 2013; Adams et al. 2020 (not re-read; the game's `JOINT_K_LP` comment is my source).
**Numbers to read before the bench uses them:** Guerit et al.'s Table DR2 (to recompute G and V at the joint law's n = 2.2).

---

## 0. The answer in brief

1. **The law is Davy & Lague's (2009) erosion–deposition ("ξ–q") model:** the bed loses rock by the erosion law and gains it
   by a deposition flux equal to the load's concentration times an effective settling velocity, `D = V·Qs/Q` (V = d*·v_s;
   Shobe et al. 2017 eq. 11; Yuan et al. 2019 eq. 8–11 write it `G·Qs/(p̃A)`, `G = d*·v_s/p₀`). It is detachment-limited
   when `V/R < 1` and transport-limited when `V/R > 1` (R the effective rain), with no switch between them. The alluvial
   diffusion of Flemings & Jordan 1989 and Paola et al. 1992 is the transport-limited end of the same family in 1-D.
2. **Its implicit O(N) form on the river tree is Yuan et al.'s (2019):** the game's own outlets-first implicit sweep, with the
   deposition term coupling each node to the net erosion upstream, solved by Gauss–Seidel iterations; for n ≠ 1 "combining
   the Gauss–Seidel iterations with a local Newton scheme" (one sentence; no proof). The game's `joint_root` is that Newton.
3. **Keep the joint law's calibration: use Hergarten's (2020) rescaled form** `E = (1 + G)·K·A^m·S^n − G·Qs/A` (his eq. 34).
   Adams et al.'s K_lp was fitted on catchment-mean erosion, the fingerprint of uniform erosion with its transport inside;
   the unrescaled form would make every steady slope `(1 + G)^(1/n)` steeper and move B43–B56's balances. Rescaled, a
   steadily uplifted range is unchanged and rock is laid only where the ground's uplift is not uniform: sags, forelands,
   old plains below belts.
4. **The deposit on the node's outflow** (Shobe et al. 2017 eq. 30–31, the cell's balance implicit in space) can never lay
   more rock than arrives. It folds into today's root as `x − x₀′ + c′·(x/L)^n = 0` [A, §3.2]: no new solver, no cap.
5. **One named calibration:** V (m/yr) = 1/ζ. Guerit et al. 2019 measured it from the slope break between 68 natural
   catchments and their fans: G from ~0 to 3.1 (n = 2), two thirds over 0.4, ζ median 17 yr/m (V ≈ 0.059 m/yr) [S].
   Hergarten reads a median G = 1.6 at n = 1 in their data repository [2]. Readings, wide; the bench recomputes them at n = 2.2.
6. **Main risks:** convergence — Yuan's forelands never settle (autogenic aggradation and incision, tens of metres), which
   meets B39/B47's gate and B56's noise rule; deposits along one-node single-flow lines between routings (B11's washboard
   again); the erodibility of laid rock (Yuan: at 4× the bedrock's, almost no foreland rock is kept), which no source gives
   by law; the iteration cost at large V/R (dry ground).

---

## 1. What the game holds (grounding; read, not changed)

| Piece | Where (`crates/terrain/src/solve.rs`) | What it does today |
|---|---|---|
| The joint law | `JOINT_K_LP` 2.2e-9 m⁻², `JOINT_N` 2.2 (~l.107–121) | `E = K_lp·Q·S^n`, Q the discharge m³/yr; calibration body 142 Bhutan/Nepal ¹⁰Be basins |
| The implicit cut | `sweep_group` (~l.1735) | per node outlets first: `x − x₀ + c·(x/L)^n = 0`, `c = Δt·active·K_lp·rock·Q`; skips lake nodes (`pit > 0`) and nodes at or under their receiver's base; books `cut`, `removed`, `pending` |
| The root | `joint_root`, `joint_root_from` (~l.860) | Newton from above, ≤ 60 steps, 1 µm tolerance |
| One sweep | `sweep_grouped` (~l.1840) | trees dealt to cores (B64), cells gathered back, then the deposit; same bytes on any core count |
| The rock's walk | `deposit_basins_grouped` (~l.2199), `deposit_group` (~l.2362), `walk_step` (~l.2380) | leaves first, each node's `cut_now·area` plus its donors' rest; fills only a node's lake room (`room_dz`); at a tree's end books to the closed body, to the sea (`to_sea`) or `dropped` |
| Full bodies | `pass_on` (~l.2279), `fill_room`, `fill_body`, `level_fill` | a body at its spill passes the rest down the water's way, filling lake rooms, into the sea or the next body; `to_sea += volume` |
| Load | `rebound` (~l.2523) | answers the signed `pending` (cuts add, fills subtract) |
| The pass | `solve_full_shipped_on` (~l.3393–3415) | uplift, then `SUB_SWEEPS` 8 sweeps on `ROUTINGS` 4 routings, a rebound after each; passes 0.25–12.5 Myr (`MIXED_T_*`), so a sweep is up to 1.56 Myr |
| Bench copy | `crates/bins/src/solve_copy.rs` | B223's laws behind `ACCOMMODATION` bits; it calls the game's `sweep_grouped`, so a deposition bench needs the sweep and walk copied behind a bit |

The rivers deposit nowhere but in lake rooms and closed bodies: `walk_step` raises a node only by its `pit`. Rock crossing
a dry plain, sunk or not, reaches `to_sea` (81–83 % of all rock cut on generator 25, `shelf_deposit_sources.md` §1).

---

## 2. The sources

### 2.1 Davy & Lague 2009, *JGR Earth Surface* 114, F03007 [S]

- Two systems, the bed and the stream, exchange two fluxes: "the exchange fluxes are erosion and deposition, defined as the
  flux of matter taken from basement to stream (erosion), and conversely (deposition)" (§2). Bed balance eq. 3
  `∂h/∂t = −(ė − ḋ)/(1 − φ) + T`; stream balance eq. 4 `D(c_S h)/Dt = ė − ḋ`.
- Erosion eq. 5 `ė = K·q^m·s^n − ė_c` ("There is nothing new in this paragraph"). Deposition eq. 6–8:
  `ḋ = c*_S·v_S = d*·c_S·v_S = q_s/ξ(q)`, `ξ(q) = q/(d*·v_S)`, "the equivalent of a travel, or saltation, length …
  the average travel distance of sediment grains within flow from the moment they are eroded until they redeposit".
  d* = near-bed over mean concentration; v_S "the net settling velocity after turbulent upward momentum is accounted for".
- Steady stream eq. 9 `dq_s/dx = ė − q_s/ξ`: "a first-order kinetic equation with ξ the distance to reach the equilibrium.
  Here q_s^eq = ξ·ė is the long-term equilibrium state of q_s equivalent to the stream capacity." Kooi & Beaumont's is the
  same "except that ξ is assumed constant".
- Limits: large ξ gives eq. 10, "typical for the so-called detachment-limited (DL) equation"; small ξ gives eq. 11,
  `∂h/∂t = −div(ξ·ė·u)/(1 − φ) + T`, "a typical expression for the so-called transport-limited (TL) equation".
- The mode number (a Greek capital, lost in the text layer; Yuan calls it Θ) eq. 16–17: `Θ = q/(r·ξ) = d*·v_S/r`, "TL
  (Θ > 1) and DL modes (Θ < 1)"; with ξ ∝ q "Θ is constant along the stream in contrast with the undercapacity model where
  Θ systematically increases downstream". Steady slope–area (eq. 15) keeps the stream power law's single scaling;
  all three models "end up with the same form of slope-area relationships".
- Values (§3.5): "v_S … between 10⁻⁶ and 10⁻¹ m s⁻¹"; r's annual mean "about 10⁻⁷ m s⁻¹ (corresponding to a rainy climate of
  3 m per year)", 10⁻⁵ m s⁻¹ during erosive events; "the erosion mode number Θ is generally larger than 1, which is
  consistent with a transport-limited mode". d* is 1–3 for Rouse numbers under 0.1 and rises fast from 0.1 to 2 (Fig. 4).
- Bedrock under cover (§3.5 [41]): a time share α of bedrock erosion and 1 − α of cover erosion; "whether Θ′ is smaller or
  larger than 1 … the issue DL versus TL is still open". Transients (§3.6): ξ–q gives knickpoints without being strictly DL.

### 2.2 Yuan, Braun, Guerit, Rouby & Cordonnier 2019, *JGR Earth Surface* 124, 1346–1365 [S]

- Eq. 8: `∂h/∂t = U − K′·q_w^m′·S^n′ + d*·v_s·q_s/q_w`; eq. 9: `L_f = q_w/(d*·v_s) = p̃A/(W·G)`, "with G = d*·v_s/p₀", "a
  dimensionless deposition coefficient". "G/p̃ is identical to Θ as defined in Davy and Lague (2009)." The form used, eq. 11:
  `∂h/∂t = U − K_f·p̃^m·A^m·S^n + (G/(p̃A))·∫_A (U − ∂h/∂t) dA` — G/(p̃A), the rain ratio in the denominator.
- Implicit discretization eq. 13 (backward Euler, receiver at t + Δt, the sum over each node's upstream nodes; `Ã_i = N_i`
  cells). For n = 1 a Gauss–Seidel iteration "processed in the FastScape stack order" (eq. 20); it converges if B is strictly
  diagonally dominant, "thus G/p̃ < N_i/(N_i − 1) … the iterative method is proven to converge unconditionally at least when
  G/p̃ ≤ 1, but we show experimentally … that this method can also converge even if this condition is not satisfied."
  Iterations depend on G, not on the grid (Fig. 2: 961 to 10⁶ nodes, G 0 to 2, at most ~12 on its axis).
- "When the value of n is not equal to 1 … This non-linear equation can be solved by combining the Gauss-Seidel iterations
  with a local Newton scheme" (eq. 23). Nothing more: no proof and no test at n ≠ 1 (every run has n = 1, Table 1).
- Bedrock and sediment: `h_base = min(h, h_base + UΔt)` (eq. 22) picks K_fb or K_fs.
- Steady state (eq. 24–31): slope, height along the river and response time all × `(1 + G/p̃)^(1/n)`; "the effect of
  sediment deposition … can be included in the SPL erosion coefficient K_f by simply redefining … K′_f = K_f/(1 + G/p̃)."
  "G = 1 corresponds to the transition from detachment-limited to transported-limited behavior."
- Runs: 1 km cells, Δt 1 000 yr, 10 Myr, U 0.2–1 mm/yr, p 0.5–2 m/yr, K_f 2 × 10⁻⁵ m^0.2/yr, m 0.4, n 1, G 0/0.1/1/10
  ("parameters from Davy and Lague (2009)": model choices, not fits). G = 1 foreland: fans coalesce, prograde to the base
  level; mean foreland slope ~0.0032; up to ~120 m at the fan apex (600 m at U = 1 mm/yr). Wetter: "the transit of sediments
  in the foreland is faster (i.e., bypass is more efficient)". K_fs = 4–8 × K_fb: "Almost no sediments are preserved".
- §5.2: "The SPL erosion and deposition terms are never equal to each other in the foreland, and a dynamic steady state
  develops characterized by autocyclic and alternating phases of aggradation and incision." §5.3: no flexure; "a first-order
  approximation would be to impose a negative uplift in the foreland basin". FastScape is GPL-3.0: method from the paper only.

### 2.3 Guerit, Yuan, Carretier, Bonnet, Rohais, Braun & Rouby 2019, *Geology* 47, 853–856 [S, author copy]

- `D = q_s/(q_w·ζ)` (eq. 3), `G = 1/(P·ζ)` (eq. 4). At a steady catchment–fan junction, `(1 + G)·U = K_f(AP)^m·S_R^n` and
  `G·U = K_f(AP)^m·S_F^n`, so **`G = S_F^n/(S_R^n − S_F^n)`** (eq. 8): G read from the slope break alone, K_f, U, P cancel.
- 29 experiments: G 0.4–1.2, median 0.7 (n = 1.7 ± 0.2). 68 natural systems worldwide (ASTER 30 m, debris-flow fans to
  megafans, fan deltas), n = 2 ± 0.5: three continuous (G → ∞); the rest "∼0 to 3.1"; "About 1/3 … lower than 0.4 … close
  to a pure DL mode"; "2/3 … from 0.4 to ∞". ζ: experiments median 1.7 × 10⁻³ yr/m; natural "median of 17 yr/m".
- Their warning: natural ζ values "lead to unrealistic low settling velocities of maximum 10⁻⁸ m/s"; the apparent ζ is
  overestimated, "related to an underestimation of the morphogenic P … or to the intermittency of natural rainfall". So V is
  an **effective** long-term velocity, not a grain's settling velocity: it cannot be scaled to another body by Stokes' law.

### 2.4 Hergarten 2020, *Earth Surface Dynamics* 8, 841–854 [S]

- On Yuan's scheme: "the convergence slows down strongly for faster deposition, i.e., when approaching the transport-limited
  end-member"; best case two iterations "for small values of G in the order of magnitude of 0.01 at n = 1"; "a median value
  of G = 1.6 for n = 1" in Guerit's data repository, "about eight iterations at this value" (112 % against 534 % of a
  detachment-limited step for his direct scheme).
- **The rescaled form** (§6): deposition "effectively reduces the erosion rate by a factor of 1+G under uniform equilibrium
  conditions … can be compensated by rescaling the erodibility K by a factor of 1+G, which modifies the model … to
  E = (1+G)·K·A^m·S^n − G·Q/A" (eq. 34); then K "is interpreted as the fingerprint of spatially uniform erosion including
  sediment transport", and G → ∞ gives the transport-limited law `Q = K·A^(m+1)·S^n` (eq. 35, his eq. 11).
- A direct implicit solver (two sweeps, no iteration) for n = 1 only. On n ≠ 1: "nonlinearity can only be included in the
  approach proposed here either by treating the nonlinear terms in an explicit manner or to employ an iteration". Lakes:
  "local depressions result in a sediment flux opposite to the flow direction"; multiple flow "destroys the tree-like
  topology" (both schemes).

### 2.5 Shobe, Tucker & Barnhart 2017, SPACE 1.0, *Geosci. Model Dev.* 10, 4577–4604 [S]

- Eq. 11: `D_s = c_s·V = (Q_s/Q)·V`; "V is not the still-water particle settling velocity but is the net effective settling
  velocity … V also incorporates … (d* in Davy and Lague, 2009)". Separate sediment and bedrock erosion with a cover
  `e^(−H/H*)` (eq. 9–10). Steady slope eq. 19 `S = [V/(K_s r) + 1/K_r]^(1/n)·U^(1/n)·A^(−m/n)`; "V/r > 1 gives
  transport-limited behavior and V/r < 1 results in detachment-limited behavior".
- **The cell's balance** (eq. 30–31): the deposition reads the outflow, `Q_s^out = Q_s^in + E·dx² − (V·Q_s/(rA))·dx²`, so
  `Q_s^out = (Q_s^in + E·dx²)/(1 + V·dx²/(rA))`, "This approach prevents severe overestimation of sediment entrainment".
  Its time stepping is forward and upstream to downstream (§5), not implicit.

### 2.6 Flemings & Jordan 1989, *JGR* 94(B4), 3851–3866, doi:10.1029/88JB03561 [2: abstract, EarthRef]

- Non-marine foreland model: steady shortening, "diffusive erosion and deposition", elastic flexure. "The processes of
  erosion and deposition must be included in foreland basin models." Fast thrusting gives narrow underfilled basins, slow
  thrusting wide overfilled ones. Sub-Andean foreland fit: "an erosional transport coefficient of 3000 m2/yr and a
  depositional transport coefficient of 20,000 m2/yr". Heller & Paola 1992 [S] quote the same fit as 0.02 km²/yr for 5–0 Ma
  and call it "consistent with modern rainfall rates and catchment size".

### 2.7 Paola, Heller & Angevine 1992, *Basin Research* 4, 73–90 [2: through Heller & Paola 1992 and Whipple 2004]

- Heller & Paola 1992 [S]: Part 1 derives the diffusion equation "from first principles rather than assuming it a priori";
  "the diffusivity is mainly controlled by the average rate of water supply and the type of streams"; `T_eq = L²/ν`; inputs:
  q the long-term water supply per basin width (rain × catchment length), A 0.15 braided / 1.0 single-thread, C_f 0.01, C₀ 0.6,
  s 2.67. The formula itself is an image lost in the text layer.
- Whipple's handout [2] derives it from Meyer-Peter–Müller bedload, momentum and a channel-width closure:
  `q_s = −K_f·∂z/∂x`, `K_f = 8·c_w·q_v·√C_f/(s − 1)` per unit channel width (c_w the width closure's factor). [A] Heller &
  Paola's inputs fit `ν = 8·A·q·√C_f/(C₀·(s − 1))`, A in c_w's place: Himalayan foreland, q = 1 m/yr × 200 km, A = 0.15,
  ν ≈ 2.4 × 10⁴ m²/yr, the sub-Andean fit's size (2 × 10⁴). A reconstruction, not Part 1's printed equation.
- [A] It is the transport-limited end at n = 1 (capacity ∝ q·S). The joint law's own TL limit is not linear: with D&L,
  `Qs_eq = (Q/V)·K_lp·Q·S^2.2`. The diffusivities are readings for the bench's foreland slopes, not a second law.

### 2.8 Kooi & Beaumont 1994 and Garcia-Castellanos 2002 (TISC) [S for TISC; 2 for Kooi & Beaumont]

- The undercapacity law (through Yuan eq. 2 and G-C eq. 1–2): `q_eq = K_f·S·Q_w`, `dq/dl = (q_eq − q)/l_f`, a constant
  length. Garcia-Castellanos 2002 couples it to 2-D flexure at 10 × 10 km cells (the game's scale): K_f "60 kg/m³ … within
  the range of values used by other authors"; separate l_f for bedrock, for sediments and for sedimentation (Table 1: 120,
  60, 25, read as km; garbled layout); lakes fill by "distributing the sediment in all directions from the river mouth …
  assuming null transport capacity", "a deposition rate decreasing exponentially with the distance".
- D&L's objection [S]: with constant ξ the mode drifts from DL near divides to TL downstream; with ξ ∝ q it is the same
  everywhere and steady profiles keep Hack's scaling. For a solve calibrated on the joint law, D&L's form is the one that
  does not move the steady mountains.

---

## 3. How it would sit in the solve

### 3.1 The law in the game's own variables [A]

On a dry node (not ocean, no pit), with Q the node's discharge (m³/yr), A its upstream area, Q_s^out the rock it passes on:

`Δz = Δt·[−(1 + V·A/Q)·K_lp·rock·active·Q·S^n + V·Q_s^out/Q]` — Hergarten's eq. 34 with D&L's `D = V·Qs/Q`.

- The factor `1 + V·A/Q = 1 + V/R̄` (R̄ the mean upstream rain) is G/p̃ with the body's own rain, so a uniform-uplift steady
  state is exactly today's joint law (my extension of eq. 34 to a non-uniform rain).
- V is a velocity: one constant on every body; G is not — it falls where the rain is heavy. This is Yuan's finding (wetter,
  more bypass) and D&L's eq. 17.
- A dry body has no rivers: no domain, no source, no switch.

### 3.2 Into the implicit sweep [A]

With the receiver's new base known (outlets first), `x` the node's height over it, `W` the rock reaching it from donors over
the sweep (m³), `a` its own area, `β = V·A/Q`, `γ = V·a/Q`, and the outflow `W − (x − x₀)·a` in the deposition:

`(1 + γ)(x − x₀) + (1 + β)·c·(x/L)^n = V·W/Q`, i.e. **`x − x₀′ + c′·(x/L)^n = 0`**,
`x₀′ = x₀ + V·W/(Q·(1 + γ))`, `c′ = c·(1 + β)/(1 + γ)`.

- **The same root.** Convex and rising in x, so `joint_root_from` still falls to it from `x₀′`. A node at or under its base
  (`x₀ ≤ 0`, skipped today) can now aggrade, by `x₀′` where it does not cut.
- **Never more rock out than in:** `(x − x₀)·a ≤ γ·W/(1 + γ) < W`. Shobe's cell balance gives this, not a cap.
- **The coupling:** W depends on the donors' new heights, which the outlets-first order has not reached. That is Yuan's
  Gauss–Seidel: sweep with the last iterate's W, walk leaves first to renew W (the shape of `deposit_group`), repeat. Each
  tree iterates alone (W never crosses a tree), so the B64 deal and the same bytes on any core count hold.
- **Convergence:** the upstream weights in a node's row sum to `(β − γ)/(1 + γ)`. The cut's own derivative only adds to
  the diagonal. So Yuan's dominance condition becomes about `V/R̄ ≤ 1`, and it does not depend on Δt (the Δt in the
  deposition term cancels). Past it, convergence is "experimental" (Yuan), slow (Hergarten), and unproven at n = 2.2.
- **A stopping rule from the integers:** the heights are sixteenths. "No node's step changed since the last iteration" is
  exact and deterministic; a cycle between two integer states must be measured, not capped.
- **The ledger:** each node passes `W_out = W + (z_before − z_after)·a` in sixteenths·m², exactly. The net change replaces
  `cut` in `pending` (a net deposit subtracts, as `fill_room` does today: W8's drowning lesson). `removed` grows only by the
  net cut. The cover's thickness needs Yuan's eq. 22 basement, `z_base = min(z, z_base + uplift)`, a bench field.

### 3.3 Beside the closed bodies and `to_sea`

- **Lakes, closed bodies and the sea stay as they are.** Lake nodes are skipped; `walk_step` and `fill_body` receive the net
  rock that arrives, at trap efficiency one. The sea's share (`to_sea`) is law 4's source. No double count, as long as the
  walk passes the net and not today's gross `cut_now·area`.
- **`pass_on`'s rest** (over a full body's spill, down the water's way) crosses dry nodes with no deposition law. To stay
  consistent it should enter the next sweep's W at its gate (one sweep late), or the law should run on its path.
- **`active` (the landscape's time):** whether V is scaled like c is a choice to bench. Rock laid on ground before its last
  raise is reworked by that raise anyway.

### 3.4 Cost [A, from the algorithm; no runs]

Today, per sweep: one Newton sweep (≤ 60 steps a node, fence `powf`), one integer walk, the gathers, a rebound. With the law,
per sweep: k × (a warm-started Newton sweep plus a walk that renews W), plus one more leaves-first sum for A. Yuan and
Hergarten at n = 1: k = 2 at G 0.01, about 8 at G 1.6, up to ~12 on Fig. 2's axis at G 2, slow beyond. On the home planet
(land rain 423 mm/yr, B100), V = 0.059 m/yr gives G ≈ 0.14 and V = 1.6 m/yr gives G ≈ 3.8; dry nodes far more (P_MIN is
1 mm/yr). With f the share of a pass spent in the sweep and walk (unmeasured), the solve costs about
`1 + f·(k − 1)` times today's. Hergarten's direct solver (112 %) is for n = 1 only: at n = 2.2 it needs an outer iteration of
its own. Memory: W and A per node, as the walk already holds per group.

---

## 4. The constants

| Constant | Published values | Fitted on | Status |
|---|---|---|---|
| **V = d*·v_s = 1/ζ** (m/yr) | natural ζ median 17 yr/m → V ≈ 0.059 m/yr; lab 1.7 × 10⁻³ yr/m → ~590 m/yr (lab only) | Guerit 2019: 68 catchment–fan systems worldwide, ASTER 30 m, n = 2 | **the one named calibration**; recompute per site at n = 2.2 from Table DR2 (unread) |
| G = V/R (dimensionless) | natural ~0–3.1 (2/3 > 0.4), three → ∞; lab 0.4–1.2, median 0.7; median 1.6 at n = 1 (Hergarten, from the repository [2]) | same | a reading per place, not a constant (rain varies) |
| Θ = d*·v_s/r | "generally larger than 1" (v_s 10⁻⁶–10⁻¹ m/s, r ≤ 10⁻⁷ m/s) | D&L's back of the envelope | reading |
| Alluvial diffusivity | sub-Andean 2 × 10⁴ m²/yr (deposition), 3 × 10³ (erosion); Himalayan ~2.4 × 10⁴ [A] | Flemings & Jordan 1989 [2]; Heller & Paola 1992 | readings for foreland slopes |
| K for laid rock | Yuan: K_fs = 1–8 × K_fb as sensitivity; SPACE: K_s, K_r, H* | none by law | **open (owner Q2)** |

The joint law's K_lp and n stay as they are; Hergarten's rescaling is what keeps them.

---

## 5. What it would change in the solve's known balances [A, to be measured]

- **The mountains (B43, B48–B51):** rescaled, a steady belt is unchanged. Transients turn TL-like: knickpoints spread
  (D&L Fig. 3) and a belt still rising may read differently at the present. Unrescaled, relief rises ×(1 + G)^(1/2.2): 1.06
  at G 0.14, 1.37 at 1, 2.04 at 3.8 — B43–B56's readings would all move. That is the reason for the rescaled form.
- **The old plains (B45–B51: 516 / 356 m against Earth's 485 / 349):** plains below a belt aggrade instead of passing the belt's
  rock on. Their heights rise, and the readings move.
- **The land share and the sea:** coastal plains aggrade over the sea level, `to_sea` falls, and the running sea displaces
  less: likely more land. Sunken platforms under the sea stay law 4's.
- **The sunken land's cover (B223):** the purpose. Rock now stays on the 72.8–98.2 % that reads bare. How much stays is an
  output: Yuan's forelands fill until their slope carries the supply, then bypass.
- **The convergence gate (B39, B47: every share within 2 points and every height within 10 % at N and 2N passes and twice
  the routings):** three new numerics. (i) The Gauss–Seidel tolerance. (ii) Deposits change the routing between routings
  (B42–B47: the routing count set the cut). (iii) Yuan's foreland never settles, which is chaos for B56's noise rule. Run
  the gate with twins from the first bench.

---

## 6. Risks

1. **Burying everything.** Not under the rescaled form on rising ground: steady states are unchanged. On dry ground V/R is
   large, everything goes TL and dry basins fill — Earth-like (bolsons), but it must be seen. Unrescaled, see §5.
2. **Double counting with the closed-body fill:** only if the walk keeps passing the gross cut, or `pass_on`'s path skips
   the law (§3.3).
3. **n = 2.2:** Yuan's Gauss–Seidel plus Newton is the only published implicit route, stated in one sentence and untested.
   Dominance needs about V/R̄ ≤ 1. Hergarten's direct scheme is n = 1 only. The bench measures the iteration counts and
   their cycles.
4. **One-node lines.** Single-flow trees lay rock along their paths for a routing's life (up to ~3 Myr). B11 found the deposit's
   washboard on exactly such paths. On Earth, channels sweep and avulse across the plain far faster; a diffusive alluvial
   surface (Paola et al. 1992, 1-D) is the published averaging of that spreading; multiple flow breaks both implicit
   schemes. Measure with G-GRID first.
5. **Laid rock's erodibility.** Re-cut at the province's basement K, deposits are kept too easily. At Sklar–Dietrich's
   near-zero tensile strength, they are never kept (Yuan: 4× → almost none). No source gives a law.
6. **Calibration spread.** Natural G spans 0 to ∞, and V spans at least an order of magnitude; the authors call ζ an
   apparent value. V is an Earth calibration with no law to move it to another body (intermittency is inside it).

---

## Recommended law for the bench

**Rivers erode and deposit by Davy & Lague 2009 in Hergarten's 2020 rescaled form, solved implicitly on the tree as Yuan et
al. 2019, the deposition on each node's outflow (Shobe et al. 2017 eq. 30–31):**

`Δz = Δt·[−(1 + V·A/Q)·K_lp·rock·active·Q·S^2.2 + V·Q_s^out/Q]` on dry nodes. In the sweep it becomes
`x − x₀′ + c′·(x/L)^n = 0` (§3.2), iterated Gauss–Seidel per tree until no node's integer step changes. Lakes, closed bodies,
the sea and `to_sea` stay as they are and receive the net rock.

- **V** (m/yr): the one named calibration, Guerit et al. 2019's 68 natural systems (median ζ 17 yr/m → 0.059 m/yr at n = 2),
  recomputed at n = 2.2 from their Table DR2 before use.
- In the bench copy, behind its own `ACCOMMODATION` bit, the sweep and walk copied there.

**Bench in two steps, with maps and side views of the three bodies:**

1. The law alone. Readings: the iteration counts and any cycles, the solve's time, the land share, the old plains, the
   mountains, `to_sea`, G-GRID on the deposits, and B47's gate with twins.
2. With laws 1–3. Readings: the bare share on land that sank over 100 m (B223's measure), and the forelands' slopes
   against Yuan's ~0.0032 and the alluvial diffusivities.

If the iterations are too costly at large V/R, bench an outer Newton around Hergarten's direct scheme beside it.

---

## Open questions for the owner

1. **The rescaled form (Hergarten eq. 34) or the original (Yuan eq. 11)?** Recommended: rescaled. It keeps the joint law's
   calibration meaning and every steady balance; the original raises the whole relief by (1 + G)^(1/2.2).
2. **The erodibility of laid rock:** the province's (today's, simplest), a named alluvium share, or SPACE's two-K bed with a
   cover depth H* (two more constants)? No source gives a law.
3. **V's calibration:** Guerit et al.'s natural median (recomputed at n = 2.2), with its authors' caveat that it is
   apparent? Or wait for a second calibration?
4. **Lateral spreading:** accept single-flow deposition and measure the lines, or bench a 2-D form of Paola's alluvial diffusion
   on the laid rock beside it (it breaks the tree's O(N) implicit form)?
5. **Does deposition read the landscape's time (`active`) as the cut does?**
6. **`pass_on`'s rest:** a lagged entry into the next sweep, or the law on its path?
7. **SL6:** nothing new crosses. The result is the rows' height; the cover thickness only if the cover record is ruled.

---

## Sources

**Read at source [S]**
- Davy, P. & Lague, D. (2009). *JGR Earth Surf.* 114, F03007. doi:10.1029/2008JF001146 (HAL insu-00424874, Wayback).
- Yuan, X.P., Braun, J., Guerit, L., Rouby, D. & Cordonnier, G. (2019). *JGR Earth Surf.* 124, 1346–1365.
  doi:10.1029/2018JF004867 (HAL hal-02136641, Wayback).
- Guerit, L., Yuan, X.P., Carretier, S., Bonnet, S., Rohais, S., Braun, J. & Rouby, D. (2019). *Geology* 47, 853–856.
  doi:10.1130/G46356.1 (HAL hal-02397925, Wayback).
- Hergarten, S. (2020). *Earth Surf. Dynam.* 8, 841–854. doi:10.5194/esurf-8-841-2020.
- Shobe, C.M., Tucker, G.E. & Barnhart, K.R. (2017). SPACE 1.0. *Geosci. Model Dev.* 10, 4577–4604. doi:10.5194/gmd-10-4577-2017.
- Garcia-Castellanos, D. (2002). *Basin Res.* 14, 89–104. doi:10.1046/j.1365-2117.2002.00174.x (author's copy; Table 1 garbled).
- Heller, P.L. & Paola, C. (1992). Grain-size variation in alluvial basins, 2. *Basin Res.* 4, 91–102 (course copy).
- The game: `crates/terrain/src/solve.rs` (`sweep_group`, `sweep_grouped`, `joint_root_from`, `deposit_basins_grouped`,
  `deposit_group`, `walk_step`, `pass_on`, `fill_room`, `fill_body`, `rebound`, the pass loop), `crates/bins/src/solve_copy.rs`,
  the status file's B223 entries.

**Secondary or abstract [2]**
- Flemings, P.B. & Jordan, T.E. (1989). *JGR* 94(B4), 3851–3866. doi:10.1029/88JB03561 (EarthRef abstract).
- Paola, C., Heller, P.L. & Angevine, C.L. (1992). *Basin Res.* 4, 73–90. doi:10.1111/j.1365-2117.1992.tb00145.x (through
  Heller & Paola 1992 and Whipple, K. (2004), MIT OCW 12.163 "Alluvial river profiles").
- Kooi, H. & Beaumont, C. (1994). *JGR* 99(B6), 12191–12209; Beaumont, Fullsack & Hamilton (1992) (through Yuan; G-C 2002).
- Guerit et al. (2019) GSA Data Repository (median G = 1.6 at n = 1, through Hergarten 2020).
- Carretier et al. (2016) *ESurf* 4, 237–251; Mouchené et al. (2017) *ESurf* 5, 125–143 (uses of the form, through Yuan).

**From memory [M], to verify before use**
- Braun, J. & Willett, S.D. (2013). *Geomorphology* 180–181, 170–179 (the stack order the game's sweep follows).
- Adams, B.A. et al. (2020). *Sci. Adv.* 6, eaaz3166: K_lp fitted on basin-mean ¹⁰Be erosion rates, which is what makes
  Hergarten's rescaling the consistent reading.
