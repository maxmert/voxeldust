# The free troposphere's own temperature over sinking regions, by law (WTG + QE): research (2026-12-21)

This is read-only research for the capped regime's inversion jump (`Δθ_vl` at `z_i`) in `seasons/cloud_heights.rs`.
Status marks:
- **READ**: full text, or the named sections, read now.
- **ABSTRACT**: only the abstract was read.
- **SECOND-HAND**: taken from a source that restates the work.
- **DERIVED**: this note's own algebra or numerics.
- **NOT READ**.

Scripts (DERIVED numerics) are in `tools_ft/` beside this file:
- `wtg_earth.py`: the moist adiabat, the jumps, the DYCOMS check and EIS.
- `wtg_mse.py`: the h* = h_b form compared with the Γ_m integration.

PDF text was taken with PDFKit (`tools_ft/pdftext`). Equations were checked on rendered pages (`tools_ft/pdfpng`) where the
text was garbled.

## 0. The recommended law

**Inputs.** Body constants: `g`, `R_d`, `c_p`, `p_s`, `Ω`, `a`. The condensable's `L`, its `R_v`, and its saturation law,
which must be the same one the climate uses for its RH. From the climate, per season and per cell: the surface air `T_a`, the
RH, the ground height `z_g`, the rain `P`, the surface wind, and `L_d(45°)`.

**(1) The convecting regions' boundary-layer moist static energy.** Take the rain-weighted mean over the cells of the band
(defined in (3)):

```
h_b = Σ_i P_i·A_i·(c_p·T_a,i + g·z_g,i + L·q_a,i)  /  Σ_i P_i·A_i
q_a,i = RH_i · q*(T_a,i, p(z_g,i))
```

Here `A_i` is the cell area. The weighting is the precipitation-weighted form of Fueglistaler et al. 2015 (SECOND-HAND, via
Held's blog: `<P·T>/<P>` over 20°S–20°N oceans), applied to `h_b` instead of SST (DERIVED). It has no threshold. Sobel, Held &
Bretherton 2002's rainy-region mean uses an Earth threshold of `P0` = 6 mm/day; they found it "not sensitive to modest
changes in P0".

**(2) The profile, by quasi-equilibrium.** The free troposphere has saturated MSE equal to `h_b` at every height above the
convecting parcel's LCL `z_c` (Romps 2017 on the mean convecting air, or found by lifting). Below `z_c` it is dry-adiabatic:

```
c_p·T(z) + g·z + L·q*(T(z), p(z)) = h_b        z ≥ z_c
c_p·T(z) + g·z                    = h_b − L·q_b z < z_c
d ln p/dz = −g/(R_d·T),   p(0) = p_s
θ_ft(z) = T(z)·(p_ref/p(z))^(R_d/c_p)
```

The equivalent lapse form, used in the EIS literature (Wang et al. 2023 eq. 5, READ), is:

```
Γ_m = (g/c_p)·(1 + L·q*/(R_d·T)) / (1 + L²·q*·ε/(c_p·R_d·T²)),   ε = R_d/R_v
dθ/dz = (θ/T)·(g/c_p − Γ_m)
```

With Earth's constants the two forms agree within 0.05 K below 3 km (DERIVED, `wtg_mse.py`).

**(3) The band.**
- **Strict WTG.** WTG strictly holds within the equatorial deformation radius `L_eq = (c/β)^(1/2)`, where `β = 2Ω/a`
  (Matsuno 1966 eq. 2, READ). Here `c` is the first baroclinic gravity-wave speed. From the climate's `L_d = N·H/f`:
  - `N·H = L_d(45°)·2Ω·sin 45°`;
  - `c = N·H/π` for the rigid-lid first mode (textbook; Gill 1982, NOT READ).
  - Whether the climate's `H` already absorbs the `π` must be checked.
- **Recommended: carry it flat to the climate's own Hadley-cell edge.** That is where the climate's overturning cell ends, or
  else the poleward limit of the surface easterlies. Earth's Sc decks (15–35°) lie past `L_eq` (Earth: 11–19° for
  c = 32–100 m/s, DERIVED). The extension is supported by these sources:
  - Polvani & Sobel 2002 (READ): WTG solutions of the Hadley cell "agree well with numerical solutions", though it is
    "difficult to formally justify".
  - Sobel, Held & Bretherton 2002 (READ): "the entire tropical atmosphere, including dry regions, should lie on a single moist
    adiabat determined by the SST in the regions in which it is highest", averaged over 30°S–30°N.
  - Koshiro & Shiotani 2014 (READ): over Earth's warm-SST (Sc) regime "free tropospheric temperature has little spatial and
    temporal variations on a seasonal time scale. As a result, EIS is approximately a function of SST only".

  **MARKED: the extension beyond `L_eq` is an approximation.** Earth's error is measured in §8 (+0.7 to +3.7 K at DYCOMS-II).
- **Edge fallback.** If no cell edge is held, use Held 2000's edge (via Vallis's lecture, READ, "modulo constant factors"):
  `sin⁴φ_H/cos²φ_H = (N·H)²/(Ω²·a²)`. This is Earth ≈ 26° for N·H = 100 m/s (DERIVED).
- **Slow rotators.** If `L_eq ≥ a·π/2`, the whole body is one WTG band.

**(4) Beyond the band.**
- **NO published pointwise law was found (§5).**
- **Interim (DERIVED, MARKED).** Use the latitude circle's mean of the climate's surface air, continued at the body's `Γ`.
  This is the free troposphere homogenised by the zonal flow.
- **The join.** Hand over smoothly across one deformation radius `L_R(φ_edge) = c/|f(φ_edge)|`, the scale under which WTG
  flattens temperature (Sobel, Nilsson & Polvani 2001, READ: WTG needs `Bu = (L/L_R)² ≪ 1`). A step at the edge would draw a
  straight cloud line along a latitude (B233).

**(5) The jump at `z_i`.** This follows the bulk mixed-layer models' form. The models prescribe `θ_+(z)` and take
`Δ = θ_+(z_i) − θ_M`:
- Bretherton & Wyant 1997 Table 1 and §6 (READ);
- the DYCOMS-II RF01 specification (READ);
- Salazar & Tziperman 2023 §2 (READ).

```
θ_l,ml = θ(T_a, p_s)                    (the cell's surface air, well mixed)
Δθ_l   = θ_ft(z_i) − θ_l,ml
Δθ_vl ≈ Δθ_l + (R_v/R_d − 1)·θ̄·Δq_t,   Δq_t = q_ft − q_t,ml
```

The linearisation is DERIVED and standard. WTG sets temperature only. `q_ft` needs its own law; SB00 keeps moisture
prognostic. `θ_ft` rises with `z_i` at the moist adiabat's θ gradient: Earth 5.9 K/km at 1.0–1.6 km (DERIVED). The deeper the
layer, the stronger its lid, which helps the steady solve converge.

**(6) No-rain fallback.** If the band holds no rain (`Σ P = 0`), `h_b` is undefined. Fallback (DERIVED, MARKED): use the band's
warmest surface air, on the dry adiabat, which is the dry form of the same quasi-equilibrium.

**Earth sanity (DERIVED, §8).** For convecting air at 300 K and RH 0.8, `θ_ft(1 km)` = 302.06 K. Over an SST of 290 K this
gives `Δθ(1 km)` = 14.2–15.2 K, against 10–20 K measured. Today's rule gives 2.96 K.

## 1. The weak temperature gradient

- **Sobel & Bretherton 2000**, J. Climate 13, 4378–4392, doi:10.1175/1520-0442(2000)013<4378:MTPIAS>2.0.CO;2 (READ: abstract,
  §1–2, §3a, §4 set-up, §6).
  - "Only a single column is explicitly modeled, but its free tropospheric temperature, rather than its mean vertical velocity,
    is prescribed."
  - With the QTCM, "Tropospheric temperature between 15°S and 15°N is fixed at a uniform value equal to the area and time mean
    from that region in the control run."
  - With the Renno model, the profile is the column's own radiative-convective equilibrium at SST 27.5 °C. It is fixed above
    850 hPa; "the boundary layer taken to extend up to 850 hPa", with the temperature interactive below. P = E at 27.5 °C,
    i.e. the reference profile's own SST gives zero mean ascent.
  - The PBL is left interactive because "the dynamical adjustment process that homogenizes temperature in the free troposphere
    is counteracted in the PBL by strong vertical mixing".
  - "Strictly, it is horizontal gradients of atmospheric density, rather than temperature, to which the arguments below apply
    most directly"; they keep temperature "for economy and simplicity". The same choice is kept here. Density (T_v) would make
    the dry subsiding air ~2 K warmer at 1 km than humid convecting air at equal T_v (DERIVED). That would enlarge the jump.
- **Sobel, Nilsson & Polvani 2001**, JAS 58, 3650–3665, doi:10.1175/1520-0469(2001)058<3650:TWTGAA>2.0.CO;2 (READ: §1–2).
  - The scaling uses `Ro = U/(fL)`, `L_R = (gH)^(1/2)/f` and `Bu = (L/L_R)²`.
  - The mass source sets the divergence "if max(1/(fT), Ro)·Bu ≪ 1". In the linear limit, "the WTG approximation is now valid if
    Bu ≪ 1".
  - "Charney (1963) showed by a scaling analysis that synoptic-scale tropical adiabatic motions should obey barotropic vorticity
    dynamics. The derivation of WTG can be considered an extension of Charney's analysis to the diabatic regime."
- **Charney 1963**, JAS 20, 607 (NOT READ; SECOND-HAND via SNP01 and SB00).
- **Polvani & Sobel 2002**, JAS 59, 1744–1752 (READ: §1–4).
  - "the fundamental WTG balance relation—that free tropospheric temperature is horizontally uniform at leading order".
  - The WTG Hadley solutions converge to the angular-momentum-conserving (AMC) solution as friction tends to zero.
  - The neglect of `θ1` "is not formally justifiable… our solution for the Hadley cell width will be of the order of the Rossby
    radius".
- **Sobel, Held & Bretherton 2002**, J. Climate 15, 2702–2706 (READ: abstract, §1–2, eq. 1 checked on the rendered page).
  - Eq. (1): `SST_P = Σ_i H(P_i − P0)·SST_i / Σ_i H(P_i − P0)`. This is a plain mean over rainy points; the figure captions say
    "precipitation-weighted".
  - It is taken over ocean points between 30°S and 30°N, with `P0` = 6 mm/day.
  - Precipitation is "mostly low values of P for SST < 27°C … and a rapid increase of P at higher SST".
  - The global adjustment timescale is "roughly the timescale for a fast equatorial Kelvin wave to circumnavigate the equator, or
    less than 1 month".
- **Held, I. M., blog post of 2014-12-19** on Fueglistaler et al. 2015 (READ):
  - `T_P ≡ <P·T>/<P>`, "an average over the oceans from 20S to 20N".
  - Fueglistaler et al. 2015 itself is SECOND-HAND.
- **Matsuno 1966**, JMSJ 44, 25–43 (READ: §2): "[T] = (1/(cβ))^(1/2), [L] = (c/β)^(1/2)", with c the internal gravity-wave
  speed for internal modes. Note that Gill 1980 (ABSTRACT only) is usually cited with `(c/2β)^(1/2)`. Not checked; the
  conventions differ by √2.

## 2. Quasi-equilibrium: the profile

- **Emanuel, Neelin & Bretherton 1994**, QJRMS 120, 1111–1143, doi:10.1002/qj.49712051902 (ABSTRACT): "the vertical temperature
  profile itself, rather than the heating, is controlled by the convection, which ties the temperature directly to the
  subcloud-layer entropy".
- **Arakawa & Schubert 1974**, JAS 31, 674 (ABSTRACT): the cloud work function in quasi-equilibrium.
- **SHB02** (READ) describes "the simplest possible physical model, in which convective adjustment renders the tropical
  tropospheric temperature profile moist adiabatic (Stone and Carlson 1979), the surface air temperature is close to the SST, and
  the surface relative humidity has some approximately fixed value."
- **Form of the profile.** `h*(z) = h_b`, undiluted. Entraining-plume corrections aloft were NOT checked; they matter little
  at 1–2 km.
  - The MSE form and the Γ_m (pseudo-adiabat) form agree within 0.05 K up to 3 km (DERIVED, below).
  - Earth, T_c = 300 K, RH 0.8: θ(1 km) is 302.07 / 302.06 K and θ(3.15 km) is 314.80 / 314.75 K.

## 3. Choosing "the convecting regions"

| Choice | Source | Generic? |
|---|---|---|
| Mean over rainy points, `P > P0` | SHB02 eq. 1 (READ) | No: P0 = 6 mm/day is an Earth number |
| Precipitation-weighted `<P·x>/<P>` | Fueglistaler et al. 2015 (SECOND-HAND via Held's blog, READ) | Yes |
| "The SST in the regions in which it is highest" | SHB02, citing Wallace 1992 (NOT READ) | Needs a rule for "highest" |
| Area-mean T of the band (SB00's QTCM experiment) | SB00 (READ) | Yes, but it includes the dry regions; SHB02 argue against it |

**Recommended.** The rain-weighted mean of `h_b` (not of T) over all cells of the band, land included (DERIVED).
- The sources average ocean SST only. Including land is a choice: land convection also sets the free troposphere. A paper on
  that, Zhang & Fueglistaler 2020, was NOT READ.
- Averaging `h_b` rather than T keeps QE's own variable and folds the RH and ground height in.
- Per season.

## 4. The latitude range

- **Equatorial deformation radius.** `L_eq = (c/β)^(1/2)` (Matsuno 1966, READ).
  - Earth, c = 32 / 50 / 100 m/s: 1 182 / 1 478 / 2 090 km = 10.6° / 13.3° / 18.8° (DERIVED).
  - With the body's held `L_d(45°)` and `c = L_d·f₄₅`: `L_eq = (L_d·a·sin 45°)^(1/2)` (DERIVED).
- **Held & Hou 1980** (ABSTRACT; equations SECOND-HAND via Vallis, WHOI GFD lecture 10a, READ).
  - `∂θ̄/∂ϑ = −(2Ω²a²θ₀/(gH))·sin³ϑ/cosϑ`, i.e. small-angle `θ̄ = θ̄(0) − θ₀Ω²y⁴/(2gHa²)`. This is without the metric term.
    With the u²tanϑ/a term: `θ̄(0) − θ₀(Ω²a²/(2gH))·sin⁴ϑ/cos²ϑ` (DERIVED, consistent).
  - `Y_H = (5Δθ·g·H/(3Ω²θ₀))^(1/2)`, `R = gHΔθ/(θ₀Ω²a²)`, `Y_H = a(5R/3)^(1/2)` and `θ(0) = θ_E0 − (5/18)·R·Δθ`.
  - `Δθ` (radiative equilibrium) is not held by the climate.
  - **The AMC drop is not usable for the subtropics.** At 25° / 31.5° it gives 8.5 / 22.6 K (H 15 km) and 12.8 / 33.8 K
    (H 10 km) (DERIVED). These are larger than the whole jump, and AMC applies only inside its own φ_H ≈ 20°.
- **Held 2000 edge** (via Vallis, READ): `sin⁴φ_c/cos²φ_c = N²H²/(Ω²a²)` "modulo constant factors". Earth (N·H = 100 m/s):
  26.1° (DERIVED).
- **Waugh et al. 2018**, J. Climate 31, 7565 (ABSTRACT): "the latitudes of the edge of the Hadley cell, the midlatitude
  eddy-driven jet, the edge of the subtropical dry zones, and the Southern Hemisphere subtropical high covary interannually".
  The individual metrics' definitions were NOT READ. The climate holds the surface wind and the rain, so it can read its own
  cell edge.
- **Observational support for flatness over Earth's Sc** (READ):
  - Koshiro & Shiotani 2014 §3, as quoted in §0.
  - In the cold-SST regime, "free tropospheric temperature rapidly decreases poleward and has large seasonal variations".
  - Near California, "EIS around this region is more controlled by free tropospheric temperature than SST".

**Recommended.** Flat to the climate's own Hadley-cell edge, with a smooth handover over `L_R(φ_edge)`.
- B172 (the parked two-layer climate) used `L_eq`. That would leave Earth's Sc outside the band.

## 5. Beyond the tropics: no published pointwise law found

- **Juckes 2000** (NOT READ; SECOND-HAND via Frierson & Davis 2011, GRL, READ).
  - The midlatitude moist stability scales as the surface `∂θ_e/∂y` × a length.
  - Frierson & Davis fit that length: "the best‐fit length scale is 3300 km" (SH). **A fitted Earth knob: refused as a law.**
  - The bulk 30–60° stability it predicts is not the temperature at 1 km over a given sea.
- **Frierson & Davis 2011** (READ §3): "any kind of zonal or midlatitude average will not be completely representative … in the
  NH, where differences of 3 K/km between adjacent areas are typical."
- **Klein & Hartmann 1993** (ABSTRACT): "The amount of fog appears to be related to warm advection across sharp gradients of
  SST." That is advection, not a closed form.
- **Bulk models prescribe the free troposphere** (READ):
  - BW97 Table 1: `s_+/c_p = 298 K (3.36 K km⁻¹)`, `q_t+ = 3.5 g/kg`, at 30°N.
  - BW97 §6: "climatological July 850-mb temperature from the ECMWF … A constant lapse rate of 6 K km⁻¹ is assumed between the
    inversion and 850 mb."
  - DYCOMS spec: `θ_l = 299.0 + (z − z_i)^(1/3)` K above `z_i`.
  - Salazar & Tziperman 2023 eq. 9: `T_i = T_io + 3·log2(CO2/280) − Γ_i(z_i − z_io)`, `T_io` 290 K, Γ_i "assumed to follow a
    moist adiabat". The motivation is that "the warm air in the inversion layer originates from updrafts in the tropics", which
    is WTG's motivation without its law.
- **Interim (DERIVED, MARKED).** The latitude circle's mean surface air, continued at Γ.
  - It reproduces the published seasonality qualitatively: warm continents aloft in summer give midlatitude marine stratus (KH93's
    summer maxima); cold winter air gives a weak lid.
  - A deformation-radius disc mean was considered and rejected. A whole cold basin wider than L_R would get no lid, contrary to
    the North Pacific's summer stratus.

## 6. LTS and EIS (Wood & Bretherton 2006)

- **WB06**, J. Climate 19, 6425–6432, doi:10.1175/JCLI3988.1 (ABSTRACT only; the AMS PDF and the AOML mirror answered 403).
  - "The EIS accounts for the general observation that the free-tropospheric temperature profile is often close to a moist
    adiabat and its lapse rate is strongly temperature dependent."
  - "a single linear relationship between CF and EIS explains 83% of the regional/seasonal variance in stratus cloud amount".
- **The formula** (SECOND-HAND: Koshiro & Shiotani 2014 §2.2 READ; Wang et al. 2023 §2.5 READ):
  - `LTS = θ_700 − θ_0` and `EIS = LTS − Γ_m^850·(z_700 − z_LCL)`.
  - `Γ_m^850 = (1000/p)^(R/c_p)·(g/c_p)·[1 − (1 + L q_s/(R T))/(1 + L² q_s/(c_p R_v T²))]`, at `T = (T_0 + T_700)/2`,
    p = 850 hPa.
  - `z_700` comes from "a single scale height". `z_LCL` uses the surface RH "fixed at 0.8 following the assumption of WB06":
    Bolton 1980 in KS14, Romps 2017 in Wang et al.
- **Readings for checking only:**
  - KH93 abstract: "a 6% increase in stratus fractional area coverage is associated with each 1°C increase in static
    stability". **KH93's regional LTS table was NOT obtained.**
  - KS14: 4.7 % per K of EIS (r = 0.87). The St and fog maxima are at EIS ≈ 10 and 12 K, and the coastal EIS maxima near KH93's
    subtropical regions are > 10 K.
  - Van Loon & Rugenstein 2025 (arXiv 2510.27575, READ in part): SE Pacific EIS −0.81 K per K local and +0.94 K per K remote
    warming (statistical).

## 7. From the free troposphere to the jump

The equations are in §0 (5). Notes:
- `θ_l` above the lid is `θ` (no liquid). The mixed layer's `θ_l` is the surface air's θ.
- DYCOMS's SST is 2.1 K above its surface air (spec, READ).
- The moisture part of the virtual jump needs `q_ft`. DYCOMS has `Δq_t` = −7.5 g/kg, which gives −1.35 K (DERIVED).
- Zhang et al. 2009 and Bretherton, Blossey & Jones 2013 were NOT READ.

## 8. Earth sanity numbers (DERIVED, `wtg_earth.py`)

Constants: g 9.80665, R_d 287.04, c_p 1004.7, L 2.501e6, R_v 461.5. p_s 1013.25 hPa unless stated. θ is referenced to 1000 hPa.

| Case | Law | Measured |
|---|---|---|
| θ_ft(1 km), T_c 300 K, RH 0.8 | 302.06 K (LCL 458 m). T_c ±1 K → ±1.0 K; RH ±0.05 → ±0.76 K | — |
| NE Pacific, SST 290, T_a 289 (θ_ml 287.9): Δθ at 0.84 / 1.0 / 1.2 / 1.6 km | 13.2 / 14.2 / 15.3 / 17.7 K. With T_a = SST − 2.1: 15.2 K at 1 km | "10–20 K" (Wood 2012 preprint, READ) |
| DYCOMS-II RF01 (p_s 1017.8 hPa, θ_l,ml 289.0, z_i 840 m) | Δθ_l = 10.7 / 11.7 / 12.7 / 13.8 K for T_c 299 / 300 / 301 / 302 | 10 K (spec, READ). Site ≈ 31°N (SECOND-HAND) |
| VOCALS 20°S, z_i 1–1.6 km | SST 290–294: 10.2–17.7 K | "strong (10–12 K)" (Bretherton et al. 2010, ACP, ABSTRACT). Local SST not read |
| EIS (WB06 form) on the law's θ_700, SST 290 / 292 / 294 / 300 | 12.0 / 9.75 / 7.5 / 0.9 K | Sc coastal maxima > 10 K (KS14) |
| ∂EIS/∂SST_local, ∂EIS/∂T_c | −1.12 K/K, +1.09 K/K | −0.81 / +0.94 K/K (statistical) |
| Today's rule (surface air on Γ = 6.5 K/km) at 1 km | 2.96 K | — |

**Reading the comparison.**
- The law moves the jump from ≈ 3 K into the measured 10–20 K band.
- At the poleward edge it overshoots by ~1–4 K: DYCOMS at 31°N, and the deep offshore VOCALS decks. That matches WTG weakening
  toward the cell edge (PS02's `θ1`; KS14's Californian remark).
- No law was found that removes the overshoot without an Earth fit.

## 9. Open points

- The climate's `L_d` convention (NH or NH/π) decides `c`.
- `q_ft` (the moisture jump) needs its own law. WTG does not flatten humidity.
- Tropical profiles colder than the undiluted adiabat aloft (entrainment) were not checked. They matter little at ≤ 2 km.
- Temperature versus density temperature as the flattened quantity (SB00 keeps temperature).
- The handover kernel beyond the band is DERIVED. It needs the owner's word and renders (B233).
