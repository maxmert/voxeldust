# The boundary layer's closures in every regime — research note (B164's design, 2026-11-01)

Read-only research for the climate's boundary layer design (ruling B164). [V] read in the source; [A] the abstract or a snippet;
[R] recalled, unverified. Shakespeare & Roderick 2024's full text could not be obtained (Wiley, ResearchGate, NSF-PAR and the ANU
portal refused): only its abstract is confirmed.

## 0. One law under every regime

Emanuel, Neelin & Bretherton 1994 (QJRMS 120, 1111–1143, eqs. 20–21 [V, the prose]): `H_b·ds_b/dt = w0(s_s − s_b) + w_e(s_+ −
s_b) + M_d(s_d − s_b) + H_b·Q_d`, `w0 ∝ C_D|V|` — at equilibrium the subcloud layer's entropy is the weighted mean of the sea
surface's, the air entering over its top and the downdraughts', pulled down by the radiative cooling; it settles in
`H_b/max(w0, w_e, M_d)` ≈ half a day [V] — a seasonal model may use the steady state. In moisture:

**(0)** `q_m = (C_E·U·q*_s + V·q_in + M_d·q_d)/(C_E·U + V + M_d)`, `E = ρ·C_E·U·(q*_s − q_m)` —

with `M_d = 0` exactly B163's series law `E = ρ(q*_s − q_in)/(1/(C_E·U) + 1/V)` (sound; kept). Each regime chooses only `V`,
`q_in`, `M_d`, `q_d` and the layer's top.

WHY B163's FIRST STRUCTURE FAILED (Neggers, Stevens & Neelin 2004 §3 [V]): the air the cumulus' mass flux removes does not change
the mixed layer's humidity — only the air entrained from above does, and that air is the CLOUD LAYER's: they write the top's flux
`V·α·(q_m − q_FT)`, `α < 1` the cumulus layer's stand-in. B163 used `α = 1` at the free troposphere's humidity
(`q*(T_lcl)·(1 − RH_free)`) — which drove the condensation level to 3–4 km.

## 1. Shallow cumulus over the sea

Neggers, Stevens & Neelin 2006 (TCFD 20, 305–322, doi:10.1007/s00162-006-0030-1; its 2004 precursor [V]): the mass `V = M − w(h)`
(eq. 2); the top's fluxes `V·α·(q_m − q_FT)` (eqs. 3–4); THE MASS FLUX `M = a_c·w*` with the cloud core's share
`a_c = 0.5 + 0.36·arctan(1.55·(q_m − q_sat(h))/σ_q)` (eqs. 6–8; Cuijpers & Bechtold 1995, JAS 52, 2486), `σ_q` by the mixed
layer's similarity (eq. 9) — "vital for a realistic equilibrium" against Grant 2001's constant `M = c·w*`: it holds `q_m` within
about `σ_q` of saturation at the top, `h ≈` the condensation level (Betts 1976's sharp limit, the top the cloud base [R]); `h`
held fixed there — to let it move, `V·Δθ_v = A·(w'θ_v')_s`, `A ≈ 0.2` (Bretherton's lecture 12, eq. 12.6 [V]).

THE CLOUD LAYER'S TOP: Betts & Ridgway 1989 over the sea; Bellon & Stevens 2012 (JAS 69 [A]) — the mixing line's bulk model
matches the LES's response to the sea's and the free troposphere's temperature, NOT to the free troposphere's humidity; Bellon &
Stevens 2013 (JAS 70, 1071 [A]) — the layer's depth the slowest mode, the near-surface temperature within hours; Stevens 2007
(JAS 64, 2916 [A]) — the cloud layer grows linearly in time, `dz/dt ∝ M_cb/Γ̃ ∝ w*·B/Γ̃` (B the Bowen ratio), its steady top where
that growth equals the subsidence.

"THE INVERSION AT THE ENTRAINING PLUME'S TOP" is a parameterisation's diagnostic (Neggers, Siebesma & Jonker 2002; the EDMF scheme,
Siebesma et al. 2007 [R]), not a steady-state law; a column with one lapse has no inversion to stop on — not defensible here.
`α` AS A LAW (the agent's proposal, untested): `α ≈ δ/(h_T − h)`, δ the transition layer's depth (EUREC4A: Albright et al. 2022,
JAS 79, 2363 [A]).

## 2. Stratocumulus

Lilly 1968's steady state `z_i = w_e/D`; the energy-balance ("minimum") entrainment `w_e = ΔF_R/(ρ·Δs_vl)` (Bretherton & Wyant
1997 eqs. 17, 21 [V]), `q_in = q_FT` (the air over it truly the free troposphere's); within 25 % of every closure tested while the
layer stays well mixed [V]. DECOUPLING (Bretherton & Wyant 1997, JAS 54, 148, eq. 22 [V]): `ΔF_R/F_L(0) < A·η·δz_c/z_i`, η ≈ 0.9,
A ≈ 2 — about 0.45 at a quarter of the layer clouded; a rule of thumb, the latent flux past ~100 W/m². OBSERVED (Jones, Bretherton
& Leon 2011, ACP 11, 7143 [V]): decoupled when `z_i − z_LCL > 500 m` — the cheapest switch: Lilly's top over 500 m past the
condensation level → the cumulus regime. LTS/EIS need the inversion's jump from a free troposphere of weak temperature gradient —
with the local surface temperature and one lapse they carry nothing.

## 3. Land

THE DAY'S GROWTH (Bretherton's lecture 12 eqs. 12.10, 12.14 [V]; Carson 1973, Tennekes 1973 [R]):
`h² = h0² + 2(1+2β)·∫H dt/(ρ·c_p·γ_θ)`, β ≈ 0.2, `γ_θ ≈ (θ/T)(Γ_d − Γ)`; Batchvarova & Gryning 1991 (BLM 56, 261 [A]) add the
mechanical growth. ITS HUMIDITY by the column's conservation (the agent's derivation): `q_m·h = ∫₀ʰ q_FT dz + ∫E dt/ρ` — the
afternoon's condensation level; where `h` reaches it cumulus form and the cumulus regime caps the top. A SEASONAL-MEAN MODEL: the
fluxes and the humidity of the day's mean, the clouds' base and convective cover of the afternoon; bounds — a fresh start each day
`h_day = √(2(1+2β)·∫_day H dt/(ρ c_p γ_θ))` (~2.5 km for a daily-mean H 100 W/m², γ_θ 3.5 K/km); the residual layer kept
`h_eq = H̄/(ρ c_p Q_r)` (~5 km at 1.5 K/day); with subsidence the day's cycle's fixed point (the agent's derivation, τ one day)
`h² = (h − |w|τ)² + 2(1+2β)[∫H dt/(ρ c_p) − Q_r·τ·(h − |w|τ)]/γ_θ`. WHY THE TRADE LAYER RAN AWAY OVER LAND: the noon's flux in a
steady state that takes days; ~9 km for a desert is the residual-layer bound at 0.7 K/day. EARTH (Gamo 1996, BLM 79, 265 [A]):
4–6 km over African and Asian deserts (the day's layer joining a near-neutral layer above), ~1 km over the central Sahara under
strong subsidence. Priestley–Taylor's 1.26 is itself an outcome of the coupled daytime layer (McNaughton & Spriggs 1986; Raupach
2001 [R]) — it retires with this law.

## 4. Deep convection

STRICT QUASI-EQUILIBRIUM (Emanuel, Neelin & Bretherton 1994 [V, the prose]): the subcloud layer tied to the free troposphere,
`h_m = h*_FT(z_ref)` → `q_m = (h*_FT − c_p·T_m − g·z_m)/L` once the free troposphere's temperature is set (the weak temperature
gradient). THE BUDGET FORM: (0) with `V = w_e`, `M_d = (1 − ε_p)·M_u` (ε_p the bulk precipitation efficiency; Emanuel's model
notes; ENB eq. 23 `N_eff² = (1 − ε_p)N²` [V]), the updraft mass flux "proportional to the surface enthalpy flux and the
large-scale ascent" [V]; `q_d` the air at the lower–middle troposphere's lowest moist static energy; a cheap estimate
`M_u ≈ P/(ρ·ε_p·q_m)` (the agent's mass budget). Raymond 1995 (JAS 52, 3945) the flux-driven version (equations not seen).

## 5. Closed-form surface humidity

Shakespeare & Roderick 2024 (JAMES 16, doi:10.1029/2023MS004168 [A only]): from a moisture balance over a uniform ocean, RH by the
near-surface wind, the air–sea temperature difference, the wetness and the large-scale convergence; RMSE < 3 %; RH ≈ 0.8 nearly
invariant; the 2025 QJ follow-up (doi:10.1002/qj.4901 [A]) R₀ ≈ 0.8 with an up/down-motion balance. THE FORMULA NOT OBTAINED (a
browser's download). Held's blog #47 [V]: `E = ρCV[q_s(T_o) − RH·q_s(T_a)] ≈ ρCV[q_s'·ΔT + (1 − RH)·q_s]` — the energy budget pins
`1 − RH`. Inside (0): `RH_s = q_m/q*(T_a)`; the air–sea difference by the subcloud layer's heat budget
`(1+A)·C_H·U·(θ_s − θ_m) ≈ h·Q_r,sub` (the agent's derivation; 1–1.5 K with Earth's numbers).

## 6. Earth's readings for the bench

| Reading | Earth | Source |
|---|---|---|
| the ocean's surface RH | ≈ 0.80 (~0.75 subtropical highs, ~0.85 ITCZ) | Shakespeare & Roderick [A]; Dai 2006 [R] |
| the global ocean's evaporation | 103 → 114 cm/yr (1977–2005) | Yu 2007, J Clim 20, 5376 [A] |
| the trades' evaporation | 5–6 mm/day | [R] |
| the tropical sea's T_s − T_a | 1–2 K | Held #47 [V] |
| the trades' cloud base | 500–700 m (EUREC4A ~700 m) | [R]; Albright, Stevens & Wirth, egusphere-2025-6092 [A] |
| the trade inversion | ~0.5–1 km near eastern coasts → ~2 km at Hawaii | Cao & Giambelluca 2007, J Clim 20, 1145 [citation A] |
| stratocumulus decoupling | z_i − z_LCL > 500 m; the latent flux ≳ 100 W/m² | Jones 2011; Bretherton & Wyant 1997 [V] |
| a midday continental layer | ~1–2 km (mid-latitude summer) | McGrath-Spangler & Denning 2013 [R] |
| a desert's layer | 4–6 km | Gamo 1996 [A] |

## 7. The recommendation

Law (0) everywhere, `E` from it (Priestley–Taylor and the named 0.8 retire); the regime by the large-scale motion's sign and the
top against the condensation level: SINKING, TOP UNDER THE LCL + 500 m → stratocumulus (Lilly + the energy-balance entrainment,
`q_in = q_FT`); SINKING, TOP PAST IT → shallow cumulus (Neggers–Stevens–Neelin: `h ≈ LCL` through `a_c`,
`q_in = q_m − α(q_m − q_FT)`; the cloud's top by Betts & Ridgway); RISING → strict quasi-equilibrium or (0) with downdraughts;
LAND → the day's fixed point for the afternoon's top, its humidity by the column's conservation. Constants (Earth calibrations, to
be named): C_E, C_H; A = 0.2; Cuijpers–Bechtold's 0.5/0.36/1.55; σ_q's similarity constant; α (or δ as its law); Bretherton &
Wyant's A ≈ 2, η ≈ 0.9; 500 m (VOCALS-REx); ε_p. The bench's order: (1) law (0) with the cumulus regime on the trade seas
(RH 0.8, LCL 500–700 m, OAFlux); (2) Betts & Ridgway's tops against the coast-to-Hawaii rise; (3) stratocumulus and the 500 m
switch; (4) the land's fixed point (1–2 km mid-latitudes, 4–6 km deserts); (5) the deep branch; (6) α as a law and Shakespeare &
Roderick's formula as cross-checks.
