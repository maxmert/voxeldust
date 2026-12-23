# Lilly's capped layer completed with its cloud top's longwave cooling — research (2026-12-21)

Read-only research for `crates/terrain/src/seasons/cloud_heights.rs` (the capped regime `z_i = 0.2·F/Q_r`). Status marks:
**READ** (full text or the named sections read now), **ABSTRACT**, **SECOND-HAND**, **DERIVED** (this note's own algebra or
numerics), **NOT READ**.

## 0. Verdict in one paragraph

Lilly 1968's layer is driven by its cloud top's longwave cooling, not by the surface: "CTBLs are well mixed by turbulence that
is usually driven by radiative cooling at cloud top (Lilly 1968)" (Bretherton & Wyant 1997, READ). Its steady state, as written
by everyone after Lilly (Schubert et al. 1979; Bretherton & Wyant 1997; Wood 2012), has three parts. (i) **Entrainment is set by
the cloud layer's energy balance**. This is Lilly's *minimum entrainment*, and Bretherton & Wyant show it is "a good
approximation to the entrainment rate for almost any entrainment closure", within 25 %. (ii) **The mass balance uses the
subsidence `D·z_i`**. (iii) **The radiative jump `ΔF_R` is ≈ 50–90 W m⁻² at night on Earth**. All three can be built from the
cell's own inputs (§4).

**The Earth check fails on one input the cell lacks: the inversion's own strength.** The cell's free troposphere is the surface
air continued at the body's lapse, so the jump is only `Δθ = γ·z_i`. That is ≈ 3 K per km on Earth, against the 10 K that
DYCOMS-II measured at 840 m. With the cell's inputs alone, the completed law gives Earth's subtropical decks `z_i` ≈ 2.3–2.7 km
and depths ≈ 1.9–2.3 km (τ ≫ 50). With a DYCOMS-like inversion added it gives `z_i` ≈ 1.7 km and `w_e` ≈ 5 mm s⁻¹, which is
Earth-like (§5). Bretherton & Wyant's decoupling test, with Nicholls & Turton's efficiency taken on the cell's own mixing line,
flags those weak-inversion decks as decoupled or buoyancy-reversing (§3.3).

Today's law (`0.2·F/Q_r`) gives Earth ≈ 280 m, which is under the condensation level: **no subtropical stratocumulus on Earth**
(DERIVED, §5).

## 1. Lilly 1968 and what can be confirmed of it

- **Lilly, D. K., 1968**: Models of cloud-topped mixed layers under a strong inversion. QJRMS 94, 292–309,
  doi:10.1002/qj.49709440106. **NOT READ.** The publisher's PDF answered 403, and fetching it by script was refused as
  paywalled. Its abstract, as indexed: a theoretical model of "a radiatively active turbulent cloud layer over the sea and under
  a strong subsidence inversion" (ABSTRACT, via scilit). Everything below about Lilly is from the readers who restate him.
- **The budget (Lilly's model as restated by Bretherton, AS547 lecture 16, READ, eqs. 16.8–16.19, 16.36–16.39).**
  - The state is two moist-conserved variables (`h_M`, `q_tM`) that are uniform from 0 to `z_i`.
  - Mass: `dz_i/dt = w_e + w(z_i)`, with `w(z) = −D·z` (16.9, 16.11).
  - Energy and water: the fluxes are linear in height between the surface and `z_i` (16.16).
  - At the top: `E(z_i) = −ρ w_e Δh + F_R(z_i)`; `W(z_i) = −ρ w_e Δq_t` (16.18).
  - **Lilly's idealisation**: all the radiative cooling lies just under cloud top, `F_R(z_i) = F_R(0) + ΔF_R` (16.19).
  - **The steady state (Lilly 1968; Schubert et al. 1979)**:
    - `z_i,eq = w_e/D` (16.38a); `q_t,eq = ψ q_t+ + (1−ψ) q_t0`, `ψ = w_e/(w_e + C_T V)`.
    - Dominant balances: "Mass: entrainment w_e = subsidence D z_i; Moisture: entrainment drying ρ w_e Δq_t = surface
      evaporation; Heat: entrainment warming ρ w_e Δs_l ≈ radiative cooling ΔF_R >> sensible heat flux".
    - Hence **`z_i ≈ ΔF_R/(ρ D Δs_l)` (16.39)**.
- **The entrainment bounds.**
  - **Minimum entrainment**: Bretherton & Wyant 1997 (READ, §3–4) call it "the 'minimum entrainment' closure by Lilly (1968)":
    the **energy-balance** rate with zero buoyancy flux at cloud base. It is equivalent to Schubert's flux-partitioning closure
    with `k = 0`. Their eq. 21 (minimal steady model, cooling at cloud top, no drizzle) is
    **`w_e ≥ w_e^E = ΔF_R/(ρ_ref Δs_vli)`**.
  - **Maximum entrainment**: NOT CONFIRMED in this pass; no source reached defines it. Stevens 2002's abstract (ABSTRACT) says
    only that Lilly made one assumption about when cloudy steady states are possible and a second about the entrainment rate.
- **When the surface flux is zero or negative**: Lilly's driving is the cloud top's cooling. In Bretherton & Wyant's minimal
  model, which "except for the entrainment closure … is the same as was analyzed by Lilly (1968)" (READ), the only diabatic
  forcing is `ΔF_R` at cloud top. **A cloud-topped mixed layer needs no positive surface flux.** Its `z_i` is still
  `w_e/D`, with `w_e` from the cloud layer's balance.

## 2. Entrainment closures (constants and their calibration)

| Source | Status | Law | Constants, calibration |
|---|---|---|---|
| Deardorff 1976 / Tennekes 1973 dry `w*` closure, as restated by Bretherton & Wyant 1997 eqs. 10–12 | READ (BW97) | `w_e/w* = A/Ri`, `w*³ = 2.5∫₀^{z_i}⟨w'b'⟩dz`, `Ri = g z_i Δs_vi/(s_v0 w*²)`; equivalently `w_e Δs_vi = 2.5·A·⟨w's_v'⟩` (the layer mean) | `A = 0.2` "consistent with a dry mixed layer heated from below" |
| Nicholls & Turton 1986 (in Turton & Nicholls 1987 = TN87) | SECOND-HAND (BW97 eq. 13, READ) | `A = a1[1 + a2(1 − Δs_vm/Δs_vi)]`, where `Δs_vm` is twice the mean of `s_v − s_v,cld` over all cloud–free-troposphere mixtures | `a1 = 0.2`, `a2 = 60` (aircraft fit plus McEwan & Paltridge 1976's lab point); "typically A ≈ 1–3" in subtropical Sc. Bretherton lect. 16 (READ): "a2 is in the range 15–60" (NT86; Stevens et al. 2003; Caldwell et al. 2005). **Earth calibration, MARK.** |
| Bretherton & Wyant 1997 §3 | READ | Energy-balance entrainment `w_e^E` (eq. 17; minimal model eq. 21 above) | No constant. "within 25% or better for all of the entrainment closures tested". "The crucial impact of the entrainment closure is on predicting when … the mixed-layer assumption will break down due to decoupling." |
| Wood 2012 §4d | READ (preprint) | `w_e = A·W/Δb + w_dir`; `w_e/w* = A w*²/(hΔb) = A/Ri` | Dry `A ≈ 0.2`; Sc "much greater than 0.2, with values greater than unity implied from observations"; direct radiative cooling of the inversion "perhaps as much as 30–60 %" of entrainment (LES). |
| Lock et al. 2000 (MWR 128, 3187) | SECOND-HAND (code listings found by search) | Radiative velocity scale `V_r³ = g·ΔF·z_ml/(ρ c_p T)`; `w_e,rad = β_rad V_r³/z_ml / (Δb + V_r²/z_ml)` | `β_rad = 0.23`. NOT READ at source. |
| Stevens 2002 (QJRMS 128, 2663, doi:10.1256/qj.01.202); Moeng 2000 (JAS 57, 3627); Lilly 2002 (JAS 59, 3353); Stevens et al. 2003 (QJRMS 129, 3469) | ABSTRACT / NOT READ | — | The MPG repository is behind a bot challenge; it was not bypassed. |

### 2.1 The dry closure with the cloud top's cooling (DERIVED)

Start from BW97 eq. 12 and Bretherton's eq. 16.18–16.19 (turbulent flux linear from `F` at the surface to `ΔR − w_eΔθ` just
under the cooling, with `ΔR ≡ ΔF_R/(ρ c_p)`), ignoring the in-cloud latent enhancement. This gives

`w_e·Δθ = [1.25A/(1 + 1.25A)]·(F + ΔR)`.

At `A = 0.2` this is exactly **`w_e Δθ = 0.2·(F + ΔR)`**: today's ratio 0.2, applied to the surface **plus** the radiative
driving. With the in-cloud buoyancy jump `σ L w'q_t'(z_b)` (BW97 eq. 9) the mean flux grows further.

Benched on Earth numbers (`tools/capped2.py`), together with `w_e = D z_i`: multiple equilibria and strong sensitivity to `A`.
At `A = 0.2` a real inversion gives no deck; at `A = 1` decks are 0.16–2 km deep. **The closure form is not robust. The energy
balance is (BW97).**

## 3. The cloud top's radiative jump from the cell's inputs

### 3.1 Earth readings (READ)

- **Stevens & Moeng 2003, GCSS DYCOMS-II RF01 case specification** (atmos.washington.edu/~breth/GCSS/DYCOMS_RF01.pdf; READ).
  - The net longwave flux: `F(z) = F0·exp(−Q(z,∞)) + F1·exp(−Q(0,z)) + ρ_i c_p D α[…]` (eq. 3), with `Q(a,b) = κ∫_a^b ρ r_l dz`
    (eq. 4).
  - Table 3: `F0 = 70 W m⁻²`, `F1 = 22 W m⁻²`, `κ = 85` (printed "m² g⁻¹"; Stevens et al. 2005 is usually cited as 85 m² kg⁻¹ —
    check), `D = 3.75×10⁻⁶ s⁻¹`. The values were "adjusted by eye" to a δ-four-stream calculation.
  - "During RF01, the former [cloud-top cooling] was approximately 70 W m⁻² while the latter [cloud-base warming] was roughly
    20 W m⁻²". The "net forcing of the PBL" was 48 W m⁻². A thick cloud gives `(F0 − F1)(1 − e^{−κLWP})` → 48 W m⁻²
    (DERIVED).
  - Table 1: `Δθ_l = 10 K`, `Δr_t = 7.5 g kg⁻¹`, `z_i = 840 m`, `z_b = 600 m`, `q_l(z_i⁻) = 0.475 g kg⁻¹`. Profiles: θ_l 289 K
    below, `299 + (z − z_i)^{1/3}` above; q_t 9.0 g kg⁻¹ below.
  - SST 292.5 K, 2.1 K warmer than the surface air.
- **Wood 2012** (MWR 140, 2373, doi:10.1175/MWR-D-11-00121.1; READ, author's revised preprint §4a).
  - The downwelling flux just above cloud top is "several tens to >100 W m⁻²" less than the upwelling.
  - "The flux divergence across this layer is typically 50–90 W m⁻²".
  - The longwave mass absorption coefficient is "in the range 100–160 m² kg⁻¹". The cooling sits in the top few metres, and
    the base's warming is spread over ~100 m.
  - Wood's ATMS 535 notes (READ): "~100 W m⁻² of net LW flux at top of cloud layer" under a dry free troposphere.
- **Bretherton & Wyant 1997** (READ): the diurnal-mean net LW + SW divergence across the layer was 33–42 W m⁻² in the control
  run (the free troposphere's water above 3 km was 4 kg m⁻²).

### 3.2 The jump from the cell's inputs (DERIVED; reuses `air_emissivity`, Prata 1996 + Crawford & Duchon, already in `layer.rs`)

- **Top**: `F0(z_i) = σT_top⁴ − ε_a·σT_+⁴`, with `ε_a = air_emissivity(τ_IR·p_i/p_s, W_a(z_i), 0)`.
  - `T_top` is the layer's top along the moist adiabat from `z_LCL`.
  - `T_+ = T − Γ z_i` is the free troposphere at `z_i` in today's environment.
  - `W_a = column − ρ q z_i`, as the code's `above()` already holds it.
  - The dry greenhouse above `z_i` is scaled by its absorber's share `p_i/p_s`, a well-mixed absorber without pressure
    broadening. `(p_i/p_s)²` would apply with broadening (Robinson & Catling's `n`, NOT READ here). Registered; at `z_i ≲ 2 km`
    the two differ by < 10 % in τ.
- **Base**: the net LW out of the surface under an opaque deck is
  `F_sfc = σT_s⁴ − [ε_s σT̄_sub⁴ + (1−ε_s) σT_b⁴]`, with `ε_s` the subcloud slice's `air_emissivity`. It plays the part of
  DYCOMS's F1.
- **Whole-layer jump**: `ΔF_R = (F0 − F_sfc)·(1 − e^{−κ·LWP}) − S_abs`.
  - `LWP` is the adiabatic water from `z_LCL` to `z_i`.
  - `κ` is liquid water's longwave mass absorption (85 m² kg⁻¹ in the DYCOMS fit; 100–160 in Wood 2012). It is a property of
    liquid water measured on Earth: **MARK**.
  - `S_abs`, the deck's diurnal-mean absorbed sunlight, is **OWED** (no law read here). BW97's diurnal mean is 33–42 W m⁻²
    against DYCOMS's nocturnal 48.
- **Earth (T 290 K, RH 0.8, column saturation 0.5)**: F0 ≈ 96–113 W m⁻², F_sfc ≈ 21 W m⁻², ΔF_R ≈ 75–90 W m⁻² (nocturnal,
  opaque). This sits inside Wood 2012's 50–90 W m⁻² (DERIVED, `tools/capped3.py`).
- **Behaviour on other bodies**: on a body with an opaque greenhouse (`ε_a → 1`, `T_+ > T_top`), `ΔF_R ≤ 0`, so there is no
  top-driven deck. That is the right behaviour for every body (DERIVED).

### 3.3 Decoupling (BW97 §4, READ)

- **Eq. 22**: the layer turns negatively buoyant under cloud (it decouples) when
  `ΔF_R/F_L(0) < Q ≡ A·η·(δz_c/z_i)`, with `η = 2.5σ ≈ 0.9`.
  - `σ = βμ − ε ≈ 0.35`, `μ = 1 − δε ≈ 0.93`, `ε = c_p T/L ≈ 0.1`, `β ≈ 0.5`.
  - All of these are thermodynamic and can be computed per body; `η` is 0.80 at 290 K (DERIVED).
- Worked example in BW97: A = 2 and a cloud filling 25 % gives Q = 0.45, i.e. decoupling when the latent heat flux exceeds
  90 W m⁻² for ΔF_R = 40 W m⁻²; the rule of thumb is that a CTBL decouples at a latent heat flux ≥ 100 W m⁻².
- **The NT86 efficiency on a mixing line** (DERIVED, `tools/nt86.py`):
  - DYCOMS-II (Δθ_l 10 K, Δq_t −7.5 g kg⁻¹, q_l 0.475 g kg⁻¹): `E = 0.11` → `A` = 1.55 (a2 = 60) or 0.54 (a2 = 15).
  - A weak, code-like jump (Δθ_l 3 K, Δq_t −5 g kg⁻¹): `E = 0.69`, `A` = 8.4 or 2.3, and the mixtures fall 0.6 K below the
    cloud's θ_v (buoyancy reversal).
  - So in today's environment the deep decks are decoupled.
- **Earth readings**:
  - Wood & Bretherton 2004 (READ): MBLs shallower than 500–700 m are generally well mixed, and decoupling grows with
    `z_i − z_ML` (Park, Leovy & Rozendal 2004's parameterisation; its formula was not reached).
  - BW97: decoupling everywhere except coastal zones under 750 m.
  - Wood's notes: most well-mixed STBLs are under 1 km, a few up to 1.5 km.

## 4. Subsidence: `D·z_i` or `Q_r/γ`?

- The literature's steady state uses `w_s(z_i) = D·z_i`:
  - Lilly / Schubert, via Bretherton lect. 16.9.
  - Wood 2012 (READ): "Over the oceans, D(z) is approximately independent of height in the lower troposphere … the equilibrium
    boundary layer depth is z_i^eq = w_e/D".
  - Wood & Bretherton 2004 (READ): `ω_s(z_i) = ω_s(850 hPa)·z_i/z_850`.
- The physical cause is the radiative–subsidence balance above the layer. WB04 conclude: "the balance in most areas is between
  the entrainment and the radiatively driven subsidence above the MBL".
- **Recommendation:** use `D·z_i` with the cell's own `D`, because `Q_r` is a body mean and cannot say where the air sinks.
  Read `Q_r/γ` against `D·z_i` as a consistency reading only (DERIVED).

## 5. Earth readings to check against, and the sanity numbers

### 5.1 Readings (READ unless marked)

- **Wood & Bretherton 2004 Table 1**:

  | Region | `w_e` (mm s⁻¹) | `w_s` (mm s⁻¹) | `z_i` (m) |
  |---|---|---|---|
  | NE Pacific Sc | 4.8 ± 1.2 | 4.1 ± 0.8 | 1200 ± 100 |
  | SE Pacific Sc | 2.7 ± 1.2 | 2.6 ± 0.9 | 1140 ± 100 |
  | Trade-Cu regions | 3.2–5.3 | 2.1–3.4 | 1560–1730 |

  Entrainment rates are 2–6 mm s⁻¹, exceeding subsidence by 0–30 %.
- **Wood 2012**:
  - D ≈ 2–4×10⁻⁶ s⁻¹; subsidence at the inversion 2–4 mm s⁻¹.
  - Inversions "10–20 K in just a few vertical meters".
  - Sc thickness "majority … 200–500 m, a median value of 320 m … (median 420 m) in mid and high latitudes"; MODIS adiabatic
    thickness 200–300 m over the cold subtropical oceans and ≥ 400 m over the midlatitudes.
  - τ from < 1 to > 20, locally ≥ 50.
- **Bretherton lect. 16**: D 3–6×10⁻⁶ s⁻¹; an adiabatic 300 m Sc holds ≈ 100 g m⁻².
- **Warm-advection stratus**:
  - Wood's chapter (READ in the 2026-12-19 note): "most common over the storm track regions … 20–30 % of the time".
  - Wood 2012 formation (READ): T_v′ < 0 parcels stay at the surface (stable layers, fog). A saturated layer thicker than a few
    tens of metres becomes radiatively active and its cooling mixes it into Sc.
  - Shupe et al. 2013 (ACP 13, 9379; ABSTRACT): Arctic cloud-driven mixed layers were "decoupled from the surface" 75 % of the
    time.
  - **No measured depth of warm-advection stratus over cold seas was reached.**

### 5.2 Sanity numbers (DERIVED, `tools/capped3.py`)

Inputs: T 290 K, RH 0.8 (z_LCL 434 m), SH 10, LH 90 W m⁻² (F = 13.5 mK m s⁻¹), D 3×10⁻⁶, Γ 6.5 K km⁻¹, column saturation 0.5.
Steady law of §6:

| Case | `z_i` | Depth | `w_e` | `Δθ_vl` | ΔF_R | τ |
|---|---|---|---|---|---|---|
| Cell inputs only | 2740 m | 2310 m | 8.2 mm s⁻¹ | 7.3 K | 89 W m⁻² | ≈ 730 |
| + 25 W m⁻² sunlight absorbed | 2330 m | 1900 m | — | — | — | — |
| + 6 K free-troposphere offset (DYCOMS-like jump) | 1660 m | 1230 m | 5.0 mm s⁻¹ | 9.7 K | 75 W m⁻² | — |
| + the offset and 25 W m⁻² sunlight | no deck | — | — | — | — | — |
| Warm advection (F −7.5 mK m s⁻¹, RH 0.95, T 285 K) | 3040 m | — | — | — | — | — |

The warm-advection deck stands under the law, but at the same excess depth.

**Today's law** on Earth: `Q_r` = 100 W m⁻² × g/(c_p p_s) = 0.83 K day⁻¹, so `z_i = 0.2·0.0135/9.6·10⁻⁶ ≈ 280 m`. That is under
the 434 m condensation level: no deck.

## 6. Recommended law (on the cell's inputs)

Definitions:
- `F⁺ = max(F, 0)`; `ΔR = ΔF_R/(ρ c_p)`.
- `Δθ_vl(z) = γ z + 0.61·T·(q_+(z) − q)`. This is the jump of `s_vl = h − μLq_t` over `c_p`, using BW97's definitions; the
  code's `F` is exactly the surface `s_vl` flux over `ρc_p`, since `SH + δεL·E` → `0.61·T·E/ρ`.
- `ΔF_R(z)` as in §3.2.

The three equations:

1. **Entrainment = the layer's energy balance** (Lilly's minimum entrainment; BW97 eqs. 16–21; Bretherton 16.36c/16.39):
   `w_e·Δθ_vl = ΔR − F⁺`.
   - A stable surface (`F ≤ 0`) feeds nothing through cloud base: BW97's residual is 0, and the switch at `F = 0` is DERIVED.
2. **Mass**: `w_e = D·z_i`, which gives `D·z_i·Δθ_vl(z_i) = ΔR(z_i) − F⁺`. Take its largest root above `z_LCL`; there are
   multiple equilibria (Bretherton, Uchida & Blossey 2010, NOT READ).
   - With `Δθ_vl ≈ γ z_i`: **`z_i ≈ √((ΔF_R/(ρc_p) − F⁺)/(γ·D))`**.
3. **Regime**: a capped, top-driven deck exists iff all of the following hold:
   - `D > 0`;
   - `ΔR > F⁺`;
   - the root satisfies `z_i > z_LCL` (Randall & Suarez 1984, via Wood 2012);
   - `Δθ_vl > 0`;
   - for `F > 0`, BW97's coupling `ΔF_R/(L·E) ≥ A·η·(z_i − z_LCL)/z_i`, with `A` from NT86 on the cell's mixing line
     (a1 0.2, a2 60, **MARKED**).

   Otherwise the cell is lifted. **`F ≤ 0` under sinking air is allowed** (top-driven stratus); that is the census's 40 %.
   - Base `z_LCL`, top `z_i`, adiabatic water.

**Owed before this matches Earth.**
- (a) **The inversion's own strength**: the free troposphere's temperature at `z_i`, independent of the local surface air.
  Earth's Sc lie under a 10 K jump where the cell has ≈ 3 K. It needs a body-level reading such as the convecting tropics' air
  under the weak temperature gradient (Sobel & Bretherton 2000, NOT READ), as `Q_r` already is. Registered; it is outside "the
  cell's inputs".
- (b) **The deck's absorbed sunlight `S_abs`**.
- (c) **The decoupled deck's raised base** (WB04 / PLR 2004; formula not reached).

Without (a) the law over-deepens. With BW97's test most weak-inversion decks are decoupled, i.e. **no** well-mixed deck, rather
than a thinner one.

## References

- Bretherton, C. S., AS547 Lecture 16, "Mixed-layer modeling of stratocumulus-capped boundary layers" (READ, all 9 pages).
- Bretherton, C. S., and M. C. Wyant, 1997: JAS 54, 148–167 (READ: abstract, §2 eqs. 8–13, §3 eqs. 16–17, §4 eqs. 18–22,
  Table 1).
- Stevens, B., and C.-H. Moeng, 2003: GCSS VII DYCOMS RF01 case specification (READ: §2, Tables 1–3, eqs. 1–4).
- Wood, R., 2012: Stratocumulus clouds. MWR 140, 2373–2423 (READ: author's revised preprint, §2a, §4a1, §4d, §6c1–2, §6d).
- Wood, R., ATMS 535 notes "Cloud-topped mixed layer" (READ).
- Wood, R., and C. S. Bretherton, 2004: J. Climate 17, 3576–3588 (READ: abstract, §2b–c, §3, Table 1, conclusions).
- Shupe, M. D., et al., 2013: ACP 13, 9379 (ABSTRACT).
- Lilly 1968 (NOT READ, abstract index only); Stevens 2002, Moeng 2000, Lilly 2002, Stevens et al. 2003/2005, Nicholls & Turton
  1986, Turton & Nicholls 1987, Lock et al. 2000, Schubert et al. 1979, Park, Leovy & Rozendal 2004 (NOT READ; SECOND-HAND where
  quoted).
- Scripts (DERIVED numerics, scratch): `tools/capped3.py` (energy balance), `tools/capped2.py` (w* closure), `tools/nt86.py`
  (NT86 efficiency), all in this folder.
