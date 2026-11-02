# The atmosphere's energy closure — research note (B166, 2026-11-01)

Read-only research for the climate's boundary layer design (rulings B164–B166). The agent's report, kept as written; [V]/[A]/[R] as its own marks (verified in the source / abstract / recall).

**Bottom line.** In a GCM the bulk law is a flux law. Its inputs (near-surface RH r, air–sea ΔT, partly U) are set by two energy budgets your model lacks:
- the SURFACE budget: the slab must pay LE + H;
- the ATMOSPHERE budget: LP + H = radiative cooling + the export of dry static energy (DSE).

Close both and global LE + H equals the column's cooling by construction. The bulk constants then set only the split (r, ΔT), not the size. A third leak: P = W/τ with a fixed τ makes rain scale with W (~7 %/K), while energy allows ~2 %/K.

**1. How full models satisfy it**
- *Atmosphere:* LδP = δR_TOA − δR_SFC − δSH (O'Gorman et al. 2012, eq. 1). Their free-atmosphere form LδP ≈ δR_TOA − δR_LCL (eq. 2, after Takahashi 2009) fits an idealized GCM better (2.6 vs 2.5 %/K for P). To first order the cooling follows "invariant relative humidity and a moist adiabatic lapse rate in the free troposphere".
- *Circulation:* Held & Soden (2006): P rises ~2 %/K (median 1.7 in AR4). Since P = M·q_b, the boundary-layer–free-troposphere mass exchange M falls and water's residence time rises with T. τ is an output, not a constant.
- *Surface:* E = ρC_H u[q*(T_s) − r q*(T_a)] (2), H = c_pρC_H u(T_s − T_a) (3), LE + H = R_s − G (4). Together: LE ≈ η(R_s − G + κ) (10), with η = 1/(1+β₀), β₀ = c_p/(αLq*(T_a)), κ = (1−r)c_pρC_H u/α, α = L/(R_vT_a²) (Siler et al. 2019). In their words, "T_s − T_a must adjust to conserve energy." Priestley–Taylor is the special case κ = 0.26(R_s − G).
- *Takahashi (2009):* latent heat is set by the net longwave divergence above the LCL plus the atmosphere's SW absorption; near-surface moisture acts only weakly.
- *Richter & Xie (2008):* the muting comes from a small rise in surface RH, a smaller ΔT and slightly weaker wind.
- *Time scales:* the subcloud layer settles in ~½ day; clear air subsides through the troposphere in ~30 days (Emanuel, Neelin & Bretherton 1994). P has a "fast" response before the SST moves and a "slow" one over the ocean's years (O'Gorman 2012).

*My number from eq. 10* (T_a 288 K; R_s − G = 110 W/m², Trenberth's ocean; r 0.8; C_H 1.2e-3):
- η = 0.63.
- U = 7 m/s: κ = 31 W/m², LE ≈ 89 W/m².
- U = 1.9 m/s: κ = 8 W/m², LE ≈ 75 W/m².

So energy-bounded, a wind 3.7× weaker costs 16 % of the evaporation; the open bulk law loses 73 %. That is your weak-wind body's drying.

**2. Minimal models that close the budget**
- **(a) GREB** (Dommenget & Flöter 2011):
  - Surface: c_s dT_s/dt = F_solar − σT_s⁴ + εσT_a,rad⁴ + F_latent(bulk) + F_sense (eqs. 1, 3, 7).
  - Atmosphere: c_a dT_a/dt = −F_sense + εσT_s⁴ − 2εσT_a,rad⁴ + L·P + transport (14–15).
  - P = q_air/10 days; F_sense = 22.5 W m⁻²K⁻¹ (T_a − T_s).
  - It closes all three budgets for tens of flops a cell. Not generic as published: ε is a log-fit to Earth, T_a,rad = T_a − 0.16 T_s,ctrl − 5 K, and it uses flux corrections.
- **(b) RCE with convective adjustment** (Manabe & Wetherald 1967; Pierrehumbert 2010; climlab): it closes, but a full column is too costly at 16 200×16. Its 6.5 K/km must become the moist adiabat.
- **(c) Strict quasi-equilibrium** (ENB 1994): the free troposphere's temperature is tied to the subcloud entropy s_b (eq. 19).
  - The equilibrium s_b is a weighted mean of the sea-surface, above-BL and downdraft entropies, pulled down by BL radiative cooling (20–21).
  - In clear air w·∂θ/∂z ≈ radiative heating — your subsidence law.
  - Generic moist adiabat: Γ_m = g(1 + Lr/(R_dT))/(c_p + L²r/(R_vT²)). I compute 3.7 K/km at 300 K/1000 hPa and 6.9 K/km at 260 K/500 hPa (0.38–0.70 g/c_p). Your 0.666 is mid-troposphere only.
- **(d) WTG** (Sobel & Bretherton 2000): the free-tropospheric T is imposed, ω·S = Q_c + Q_R + Q_diff (eq. 3) gives ω, and P becomes prognostic. Eq. 4 ties P − E to Q̂_R + E + H through M_q/M ≈ 3, your Neelin–Held gross moist stability.
- **(e) Closed form** (Jeevanjee & Romps 2018): LP ≈ ∫_{T_tp}^{T_LCL}(−∂_TF)dT; dQ/dT_s ≈ 3 W m⁻²K⁻¹; Q = 104 W/m² at 300 K; T_tp ≈ 185 K. Valid only between ~280 and 310 K.

*Stability (my analysis):* your multiple climates came from latent heating applied one iterate late. Solve T_a and P inside one per-cell root instead. The residual f(T_a) = S_a + LW_abs − LW_emit(T_a) + LP + H(T_a) − ∇·F_dse strictly decreases in T_a, so the root is unique. Only lawful multiplicity remains: ice–albedo, and the runaway, where the linear OLR fails (Koll & Cronin 2018).

**3. Does a free T_a make E energy-consistent?** Yes, if:
1. the slab pays −LE − H − (σT_s⁴ − LW↓);
2. one water: the P that heats T_a removes W;
3. R_TOA = R_atm + R_s.

The BL then reads T_a for θ₊, q*₊ and w. A cooler T_a weakens the inversion, deepens entrainment drying and widens ΔT — the GCM's lever.

*Seasonal steady state:*
- Keep the slab's storage.
- Make T_a quasi-steady: GREB's numbers give ~2-day adjustment, much shorter than a season.
- Per cell, T_a = max(T_a with no convective rain, T_QE(h_b) on the moist adiabat). Where T_QE binds, P is the energy residual; elsewhere T_a floats warm as an inversion. This is convective adjustment — a law, not a clamp.
- Transport c_pT_a with your diffusivity and Hadley share; WTG emerges.

*OLR split:* keep A + B·T at the top of the atmosphere, read in T_s; it is linear along a fixed-RH moist adiabat (Koll & Cronin). Add only the surface's net longwave, σT_s⁴ − ε(W)σT_low⁴. Then Q_r = OLR − S_atm − R_LW,s. The one new constant per gas, κ, is calibrated on Earth's back radiation (333–345 W/m²).

**4. Earth readings**
- Trenberth et al. 2009, global: LE 80, H 17, LW↓ 333, atmosphere's SW absorption 78.2; radiative loss ≈ 97.
- Same, ocean: LE 97.1, H 12. OAFlux 93.8/10.8; HOAPS 103.6/14.6.
- Stephens et al. 2012: LE 88±10, H 24±7, radiative loss 112±15.

**5. Recommendation and bench order**
1. **The slab pays the bulk LE + H**, with r and ΔT from your Betts–Ridgway layer. Gate: ocean LE 94–104; eq. 10 holds per cell.
2. **Free T_a**: per-cell root, the body's moist adiabat replacing 0.666, convective adjustment. Gate: Σ(LE + H) = ΣQ_r within 1 W/m²; LE 80–88, H 17–24, Q_r 98–112.
3. **Retire τ**: LP = Q_r − H + ∇·F_dse in convecting cells; W from T_a and the free troposphere's RH; τ = W/P a reading. Gate: +4 K gives 2–3 %/K.
4. Then the aquaplanet, the dry body and +4 K.

Constants per body: C_H, the absorbers' κ, and the thermodynamic constants. Earth's values are readings, never tuning targets.

**Verified vs recall**
- *Verified in the source text:* Siler 2019 eqs. 1–13 (doi:10.1007/s00382-018-4359-0); O'Gorman 2012 eqs. 1–2 (doi:10.1007/s10712-011-9159-6); Held & Soden 2006 §3–4; Trenberth 2009 Table 2b (doi:10.1175/2008BAMS2634.1); Stephens 2012 (doi:10.1038/ngeo1580); GREB eqs. 1–15 (Clim Dyn 37:2143); ENB 1994 §3–4; Sobel & Bretherton 2000 eqs. 1–4; Jeevanjee & Romps arXiv:1711.03516.
- *Abstract or bibliography only:* Takahashi 2009 (doi:10.1175/2008JAS2797.1); Koll & Cronin 2018 (doi:10.1073/pnas.1809868115); Richter & Xie 2008 (doi:10.1029/2008JD010561; magnitudes recalled); Pendergrass & Hartmann 2014; Allen & Ingram 2002.
- *Recall:* Manabe & Wetherald 1967, Held 1982, Emanuel 2007, Pierrehumbert 2010, climlab internals. The ~2-day adjustment and the uniqueness argument are my derivations.
