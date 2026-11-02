# The free troposphere's radiative cooling per cell — research note (B164's design, 2026-11-01)

Read-only research for the climate's boundary layer design (ruling B164). [V] read in the full text; [V-abs] the abstract or a
secondary source; [R] recalled, unverified.

## The candidates

- **COOLING TO SPACE BY THE WATER MOLECULE'S SPECTRUM** (Jeevanjee & Fueglistaler 2020b, JAS 77, 479–497,
  doi:10.1175/JAS-D-18-0347.1, erratum JAS-D-20-0089.1 [V-abs]; extended to a humidity that varies with height by Fildier,
  Muller, Pincus & Fueglistaler 2023, AGU Advances 4, e2023AV000880, doi:10.1029/2023AV000880 [V]):
  - eq. 6 `H(p) = −(g/c_p)(β/p)∫πB_ν(T)·φ_ν dν`, `φ = τ·e^(−τ)`, `β = d ln W/d ln p` (eq. 5);
  - eq. 9 `q* ∝ p^α`; eq. 12, under the humidity's drop `H(p) ≈ −(g/c_p)((1+α)/p)·πB̃·l_rot / (1 − (Δφ/φ_s)(p†/p)^(α+1))`,
    above it the bracket is one — THE FREE TROPOSPHERE COOLS NEARLY UNIFORMLY WITH HEIGHT, to leading order whatever its
    humidity; eq. 13 the peak at the drop `H† ≈ −(g/c_p)(α/p†)(φ_s/φ_t)·πB̃·l_rot`;
  - the constants are the water molecule's (Appendix A, fitted to CKDMIP's H₂O spectra at 290 K, 800 hPa):
    `κ(ν) = κ_b·exp(−|ν − ν_b|/l_b)`, the rotational band κ 131 m²/kg at 200 cm⁻¹, l 59.2 cm⁻¹; the vibration–rotation band
    κ 4.6 m²/kg at 1 450 cm⁻¹, l 46 cm⁻¹; `πB̃` 0.56 W m⁻² (cm⁻¹)⁻¹ at 290 K; α 1.6 in the free troposphere, 2.3 in the layer;
    the emitting wavenumber where `κ(ν†)·W = 1`;
  - against EUREC4A's soundings: the peak r 0.56, the layer's integral r 0.83; not valid under φ_t ≈ 4–5 %.
- "COOLING FIXED BY TEMPERATURE" (Jeevanjee & Romps 2018, PNAS 115, 11465 [V-abs]): profiles invariant in temperature
  coordinates in the middle and upper troposphere; fails in the lower troposphere.
- GRAY RADIATION (Frierson, Held & Zurita-Gotor 2006, JAS 63, 2548 [V]): `τ₀ = τ₀e + (τ₀p − τ₀e)·sin²φ`, Earth's tuning
  (τ₀e 6, τ₀p 1.5, f_l 0.1), humidity-blind — REJECTED.
- SEMIGRAY RADIATIVE–CONVECTIVE EQUILIBRIUM (Takahashi 2009, JAS 66, 77 [V-abs]): the column's radiative cooling set mainly by
  the longwave divergence over the condensation level plus the shortwave absorbed.
- SIMPSON'S LAW AND THE LINEAR OLR (Ingram 2010, QJRMS 136, 30; Koll & Cronin 2018, PNAS 115, 10293 [V-abs]): the water bands'
  emission fixed as climate warms; the OLR's slope from the window — `A + B·T` carries no per-cell humidity.

## The column's own budget (Stephens et al. 1994, JGR 99, 18585, doi:10.1029/94JD01151 [V])

eq. 9 `ΔF = OLR − (σT_s⁴ − F↓)`, eq. 10 `dT/dt = −(g/(c_p·p_s))·ΔF`; eq. 7b `F↓/OLR_clear = 0.937 + 0.0102·w` (Earth's fit,
w > 20 kg/m²), ±0.2 K/day. Caveats: the linear OLR is all-sky and humidity-blind; clouds act in both terms (the convective
columns HEAT by up to 0.9 K/day — cover in the downward longwave alone gets them backwards; the black cloud's
`ΔF↓ ≈ c(σT_base⁴ − F↓_clear)`, `ΔOLR ≈ −c(OLR_clear − σT_top⁴)` [R]); the troposphere's mass, not the column's. Downward
longwave laws (Earth calibrations of H₂O + CO₂): Brutsaert 1975 `ε = 1.24·(e/T)^(1/7)`; Prata 1996 `ε = 1 − (1+w)·exp(−√(1.2 + 3w))`,
`w = 46.5·e/T` cm (the 46.5 a vapour scale height ~2.1 km — the climate's own `W/10` in its place); clouds: Crawford & Duchon
1999 `ε = c + (1−c)·ε_clear`, Brutsaert 1982 `ε_clear·(1 + 0.22N²)`, Unsworth & Monteith 1975.

## The height

With a smooth humidity the free troposphere cools quasi-uniformly; under a dry free troposphere the humidity's drop at 1–3 km
peaks past 5–10 K/day (its size by φ_s/φ_t); the temperature's inversion itself 1–2 orders smaller. The troposphere's mean is a
fair stand-in for the rate OVER the inversion (what drives the subsidence), not for the rate AT it (Lilly's radiative jump in the
layer's top budget).

## Earth's readings

Trenberth, Fasullo & Kiehl 2009 Table 2 [V], the column's net radiative loss: global ≈ 97 W/m² (≈ 0.83 K/day), the oceans ≈ 105
(≈ 0.9), the land ≈ 75 (≈ 0.65). Stephens 1994 [V]: clear-sky column cooling over ice-free seas 0.8–2.2 K/day rising with the
water and the sea's temperature (~2 K/day where moist); convection halves it to ~1 K/day over the western Pacific; the low-cloud
eastern Pacific cools more all-sky than clear. Fildier (EUREC4A): peaks 5–10 K/day, ~2 K/day climatological.

## The recommendation

The rate just over the layer by eq. 12 over the humidity's drop (β = 1 + α):
`Q_LW = (g/c_p)·((1+α)/p_i)·Σ_b πB(ν†_b, T_i)·l_b`, `α = L·Γ·R_d/(R_v·T_i·g) − 1` (the closed form of eq. 9's assumptions,
reproducing 1.6 and 2.3), `ν†_rot = ν_rot + l_rot·ln(κ_rot·W_i)`, `ν†_vr = ν_vr − l_vr·ln(κ_vr·W_i)` (554 and 1 329 cm⁻¹),
`W_i = W·(p_i/p_s)^(1+α)`, `T_i = T_s − Γ·z_i`; the net `Q_r = Q_LW −` the vapour's shortwave heating (its own law owed);
the subsidence `w = Q_r/(Γ_d − Γ)`. Constants: the molecule's spectroscopy (CKDMIP) and the body's g, c_p, R_d, Γ — nothing
tuned to Earth. A CHECK (arithmetic): ~1.0 K/day at 850 hPa / 285 K, ~1.5 K/day at 500 hPa / 265 K — under the observed ~2 K/day
(the cooling-to-space form leaves out the continuum, CO₂ and the layers' exchange): a READING, no constant turned toward it. A
body whose greenhouse is not water refits `κ(ν)` from its absorber's lines (the same law); a body that states only A and B falls
back to the column's budget over the troposphere's mass.
