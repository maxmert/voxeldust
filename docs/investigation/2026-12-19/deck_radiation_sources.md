# The deck's radiation and coupling: four owed items, researched (2026-12-21)

Read-only research for the capped regime (`seasons/cloud_heights.rs`), continuing
`docs/investigation/2026-12-19/capped_layer_top_cooling_sources.md` (its §6 "owed" list) and `free_troposphere_sources.md`.

Status marks:
- **READ**: full text, or the named sections, read now.
- **ABSTRACT**: only the abstract was read.
- **SECOND-HAND**: taken from a source that restates the work. Two model codes that transcribe the same table count as one
  SECOND-HAND source.
- **DERIVED**: this note's own algebra or numerics.
- **NOT READ**: the source could not be reached. AMS answered 403. GISS could not be reached. Scilit and the UW thesis server
  answered with bot or permission challenges, and none was bypassed.

**Scripts** (DERIVED numerics, in `clouds157/deckrad/tools/`):
- `sabs.py`: the δ-Eddington deck on Slingo's four bands, a Planck star, and the Lacis–Hansen vapour terms.
- `fouquart.py`: the two-interval in-situ optics, the RRTMG fit, and the daily insolation.
- `emix.py`: the closed form of NT86's E, checked against the exact mixing-line integral.
- `decoupled_base.py`: the PLR-structure base, Jones's eq. 7, and BW97's test.

**Downloaded texts** are in `clouds157/deckrad/dl_*`.

## 0. Verdict

| Item | Published law found? | Recommended form | Calibration (MARK) |
|---|---|---|---|
| 1. `S_abs` | **Yes for the droplets.** The δ-Eddington layer (Joseph, Wiscombe & Weinman 1976) on Slingo 1989's band optics, r_e-dependent. **No** per-band law was reached for the vapour above the deck that filters the near-IR first. | Daily mean: `S_abs = A(LWP, r_e, μ_w)·S_top + vapour terms` | Liquid water's Mie optics; the Sun's in-band spectrum; Lacis–Hansen 1974 for the vapour (already in `layer.rs`) |
| 2. `κ` | Yes: readings and a theoretical range | `ε = 1 − exp(−κ·LWP)`, κ = 130 m²/kg (range 100–160) | Liquid water's LW absorption (Stephens 1978; Platt 1976). Size-independent while r_e < λ |
| 3. Decoupled base | **No physical law.** There is a published heuristic structure, PLR04, whose α(z_i − z_ML) curve was NOT READ, and a READ thermodynamic identity (Jones et al. 2011 eq. 7) | `z_b = LCL(θ_l,top, q_t,top)` on PLR's mixing line | α is an Earth fit; the readings are α_q 0.13–0.33 |
| 4. NT86 `A` | Yes | `A = 0.2·[1 + a₂·E]`, with E in closed form (DERIVED, equal to Grenier & Bretherton 2001's form) | a₂ = 60 (NT86; 15–60, 30–120 in later fits) |

## 1. `S_abs`: the deck's absorbed sunlight

### 1.1 Readings (Earth)

- **Wood 2012, §4a2** (READ, author's preprint):
  - The fraction of incident sunlight a Sc layer absorbs "is of the order of a few percent up to around 15% (Stephens 1978a;
    Slingo and Schrecker 1982; Slingo 1989; Taylor et al. 1996)". It "can reach 15% or more in clouds with τ > 100".
  - For lower τ it "increases approximately logarithmically with cloud liquid water path (Stephens 1978b; Stephens et al.
    1984)". It has a "weak dependence upon droplet effective radius".
  - "Close to half of the absorption of solar radiation in the cloud layer is by water vapor (Stephens 1978a; Twomey and
    Bohren 1980)". "A doubling of the water vapor path in the cloud layer increases the fractional absorption by roughly 0.01."
  - Practically all of it is in the near-IR, 1.2–4 µm.
- **Bretherton & Wyant 1997 (BW97) §4b** (READ):
  - For shallow coastal Sc, "the net boundary layer radiative flux divergence ΔF_R can be 60 W m⁻² at night and zero during
    the day, when in-cloud solar absorption approximately cancels cloud-top longwave cooling (Nicholls 1984)".
  - Control run (diurnally averaged insolation, 23 June, 30°N): the net LW + SW divergence across the layer was **33–42
    W m⁻²**.
  - Their minimal model's effective cooling concentrated at the top is **15 W m⁻²**.
- **C. R. Jones 2013, PhD thesis** (UW, READ: §4.3, §4.4.1, §5.6). This is a fit to RRTMG at CGILS S12 (≈35°N, July), with
  diurnally averaged sunlight:
  - `F_SW(z) = −(15·e^{−39·Q_c(z)} + 162 + 0.007·z)` W m⁻², where `Q_c(z) = ∫_z^∞ ρ q_l dz′` in kg m⁻² (eq. 5.37). "Uniform
    absorption below the cloud, and exponentially decaying absorption within the cloud layer".
  - So the cloud absorbs ≈ **12.6 W m⁻²** at LWP 47 g m⁻² (14.3 at 80 g m⁻²), plus **0.007 W m⁻² per metre** of layer
    (vapour). That is against a TOA daily mean of ≈ 470 W m⁻² (DERIVED). It is ≈ 2.7–3.0 % of TOA in cloud, ≈ 4.5–4.8 % for
    a 1.2 km layer.
  - The same fit has LW `F_D(F0 = 78, F1 = 15.4, κ = 105 m² kg⁻¹)` (eq. 5.36).
- **King et al. 1990, FIRE** (SECOND-HAND, via a search snippet): measured absorption in clean marine Sc is "close to, but
  persistently larger than" theory.

### 1.2 How bulk mixed-layer models take the sunlight in a steady state (READ)

- **BW97 §6**: "Diurnally averaged insolation at the instantaneous trajectory latitude is used to remove the effects of
  diurnal decoupling."
- **Jones 2013 §4.4.1** (CGILS protocol, RRTMG in both the mixed-layer model and the LES):
  - The diurnal-cycle run and the diurnal-mean run give "nearly identical mean cloud-top height and liquid water path"
    (MLM 46.8 against 45.3 g m⁻²). "We conclude that diurnally-averaged insolation is a plausible simplification."
  - The cosine should be **insolation-weighted** rather than the daytime mean. At S12 this is ≈ 40° against 50°, and 20 W m⁻²
    of the SWCRE difference came from that choice alone.
  - DERIVED: the insolation-weighted μ is 0.76 at 35°N in July and 0.78 at 30°N on 23 June.
  - The repository already holds this cosine (`ColumnCell::mu`, `sunlit_cosine`).
- **Bretherton, lecture 16** (READ): by day solar absorption "cancels much of the cloudtop longwave cooling, often leading to
  decoupling". The mixed-layer model is valid at night more than by day (Turton & Nicholls 1987).
- **NOT READ**: Caldwell & Bretherton 2009 (J. Climate 22, 20) and Zhang, Stevens, Medeiros & Ghil 2009 (J. Climate 22,
  4827).

**⇒ Recommendation.** Use the season's daily-mean sunlight with the insolation-weighted cosine μ_w. A thick deck's
absorptance barely depends on μ: 0.030 against 0.031 for μ = 0.64 against 0.77 (DERIVED). Linearising it is therefore safe.

### 1.3 The law for the droplets

**Optics** (Slingo 1989, JAS 46, 1419). SECOND-HAND: two independent code transcriptions agree (GFDL `cloud_rad.F90` and
CAM5 `slingo.F90`). Valid for r_e 4.2–16.6 µm; an ecRad comment warns that it is "known not to be very accurate", citing
Nielsen et al. 2014.

`τ_b = LWP[g m⁻²]·(a_b + b_b/r_e[µm])`, `1 − ω_b = c_b + d_b·r_e`, `g_b = e_b + f_b·r_e`:

| Band (µm) | a | b | c | d | e | f | Solar weight (GFDL) |
|---|---|---|---|---|---|---|---|
| 0.25–0.69 | 2.817e-2 | 1.305 | −5.62e-8 | 1.63e-7 | 0.829 | 2.482e-3 | 0.4598 |
| 0.69–1.19 | 2.682e-2 | 1.346 | −6.94e-6 | 2.35e-5 | 0.794 | 4.226e-3 | 0.3262 |
| 1.19–2.38 | 2.264e-2 | 1.454 | 4.64e-4 | 1.24e-3 | 0.754 | 6.560e-3 | 0.1806 |
| 2.38–4.00 | 1.281e-2 | 1.641 | 0.201 | 7.56e-3 | 0.826 | 4.353e-3 | 0.0335 |

**The layer** (δ-Eddington, Joseph et al. 1976). The form below is GFDL's `CLOUD_RAD_k_diag` (READ, code); the project already
uses this scaling and Meador & Weaver's Eddington solution.

- **δ-scaling**: `f = g²`, `τ′ = (1 − ωf)τ`, `ω′ = ω(1 − f)/(1 − ωf)`, `g′ = g/(1 + g)`.
- **Two-stream terms**:
  - `λ = √(3(1 − ω′)(1 − ω′g′))`, `U = 1.5(1 − ω′g′)/λ`, `T₁ = e^{−λτ′}`, `N = (U + 1)² − (U − 1)²T₁²`.
  - Diffuse: `t_d = 4UT₁/N`, `r_d = (U² − 1)(1 − T₁²)/N`.
  - `α = 0.75ω′μ(1 + g′(1 − ω′))/(1 − λ²μ²)`, `γ = 0.5ω′(3g′(1 − ω′)μ² + 1)/(1 − λ²μ²)`.
- **Direct beam**:
  - `R = (α − γ)e^{−τ′/μ}t_d + (α + γ)r_d − (α − γ)`.
  - `T = (α + γ)t_d + e^{−τ′/μ}((α − γ)r_d − (α + γ) + 1)`.
  - `A_b = 1 − R − T`.
- **GFDL's guard** `ω′ ≥ 1/(4 − 3g′)` binds only in band 4.

**The deck**: `S_abs,drops = S_top·Σ_b w_b·A_b`. The band weights `w_b` must be the **star's** share at the deck's top:
- For another star, the Planck shares at T_eff are a DERIVED stand-in. For the Sun this gives 0.478 / 0.329 / 0.164 / 0.030,
  against GFDL's 0.460 / 0.326 / 0.181 / 0.033.
- The answer depends strongly on the star (DERIVED, LWP 80, N 100, μ 0.64): the deck absorbs **7.2 % / 12 % / 22 %** for
  5778 / 4500 / 3200 K.

**r_e from the model's inputs** (DERIVED):
- An adiabatic deck has `h = √(2·LWP/Γ_l)`, the top's water `Γ_l·h`, and `r_v,top = (3·q_l ρ/(4πρ_w N))^{1/3}`.
- `r_e,top = r_v,top·k^{−1/3}`. Here k is Martin et al. 1994's 0.8 for marine air (an Earth calibration; SECOND-HAND, via
  GFDL's comments).
- **One radius serves the whole deck: `r_e,opt = (5/6)·r_e,top`.** Both the τ-equivalent and the τ-weighted radius of an
  adiabatic column come out at 5/6 of the top's, so `τ = (9/5)·LWP/(ρ_w r_e,top)`.

### 1.4 The vapour, and the item that stays open

- **Vapour in the layer.** The Lacis & Hansen 1974 increment (the law `layer.rs` already uses; Earth–Sun spectrum, MARK):
  - In cloud: `S_TOA·[A_LH(y_above + y_cloud) − A_LH(y_above)]`.
  - Below the cloud: the same increment, times the deck's transmission.
- **Vapour above, filtering the near-IR before the deck: no per-band law was reached.** Lacis & Hansen 1974's eight-term
  k-distribution (their Table 1 and their own cloud treatment, which would let droplets and vapour compete term by term) was
  NOT READ: GISS could not be reached and AMS answered 403.
  - Without it, Slingo's TOA-weighted bands **overstate** the droplets. Band 4 alone gives 0.031 of the 0.08.
  - The RRTMG reading (Jones 2013) sides with ≈ 3 % in cloud.
- **Interim that matches the reading.** Fouquart 1987's in-situ two-interval optics (ECMWF IFS Cy23r4 Part IV eq. 2.56,
  READ). "fitted to in situ measurements of stratocumulus clouds (Bonnel et al. 1983)", an Earth calibration (MARK):
  - `τ = 3·LWP/(2ρ_w r_e)`;
  - visible (0.25–0.68 µm): `ω₁ = 0.9999 − 5×10⁻⁴·e^{−0.5τ}`, `g₁ = 0.865`;
  - near-IR (0.68–4 µm): `ω₂ = 0.9988 − 2.5×10⁻³·e^{−0.05τ}`, `g₂ = 0.910`.
- **Twomey & Bohren 1980** (SECOND-HAND: search snippet, and Wood 2012): a thick cloud's absorption scales as √r_e. The
  Eddington semi-infinite limit `A∞ ≈ (4/√3)·√((1 − ω)/(1 − g))` reproduces this (DERIVED).
- **Stephens 1978b's broadband fits** (the logarithmic LWP law): NOT READ (AMS 403).

## 2. `κ`: liquid water's longwave mass absorption

- **Stephens' AT622 notes, Table 16.1** (READ). Flux coefficient βk_c, in m² g⁻¹, for boundary-layer cloud:

  | Source | βk_c (m² g⁻¹) | Method |
  |---|---|---|
  | Stephens 1978 | **0.13–0.16** | Theoretical |
  | Platt 1976 | 0.13 | 10–12 µm radiance |
  | Schmetz et al. 1981 | 0.11–0.15 | Radiance |
  | Bonnel et al. 1980 | 0.13 | Radiance |
  | Stephens et al. 1978 | 0.08 | Broadband hemispheric |

  - The emissivity is `ε = 1 − exp(−βk·W)`, with β ≈ 1.66 already folded into the tabled values.
- **Wood 2012** (READ):
  - "virtually independent of cloud droplet size for … r_e smaller than the wavelength (Stephens 1978a; Chylek et al. 1992)".
  - It depends on r_e when much mass is in drops larger than λ (Garrett et al. 2002, NOT READ), "with κ decreasing with
    increasing r_e".
  - Single whole-spectrum values are **100–160 m² kg⁻¹** (Larson et al. 2007).
- **Other fits**:
  - GCSS DYCOMS-II: 85 m² kg⁻¹ (READ in the earlier note).
  - Jones 2013's RRTMG fit: 105 (READ).
  - GFDL code: `k_liq = 140` (SECOND-HAND).
- **Recommendation.** Use κ = 130 m² kg⁻¹ (MARK: liquid water's own absorption, Stephens' theoretical low end). The choice
  matters only for LWP ≲ 35 g m⁻²: ε = 0.95 is reached at LWP = 3/κ, i.e. 19–35 g m⁻². At LWP 60–100 g m⁻², ε ≥ 0.994 for
  every value above.
- **No closed r_e law was reached.**

## 3. The decoupled deck's raised base

- **Correction to the citation.** The paper is Park, Leovy & Rozendaal 2004, **J. Atmos. Sci. 61(24), 3002–3024** (reference
  list in Peng et al. 2023, arXiv 2303.17064, READ), not J. Climate 17, 3433. **NOT READ**: AMS answered 403, and Park's 2002
  UW thesis needs a copy request.
- **PLR's structure, restated by Wood & Bretherton 2004 (WB04) eqs. 4–5 and Fig. 1** (READ):
  - A surface mixed layer to its LCL `z_ML`; a stratified layer up to the mean cloud base; an adiabatic cloud of thickness h
    under `z_i`.
  - `θ_L(z_i⁻) = θ₀ + α_θ[θ_L(z_i⁺) − θ₀]`, `q_T(z_i⁻) = q_T0 + α_q[q_T(z_i⁺) − q_T0]`, `α_θ = (1 − 0.2·CF)·α_q` (PLR's
    heuristic; CF the cloud fraction).
  - "for an adiabatic cloud layer q_T(z_i⁻) = q_sat(T_CB, p_CB)". **⇒ the deck's base is the condensation level of the air
    (θ_L(z_i⁻), q_T(z_i⁻))** (DERIVED from the structure).
  - α "is well parameterized as a function of z_i − z_ML". PLR's curve "agrees with the data to within the estimated
    uncertainty". **The curve's formula was not reached.**
- **Readings.**
  - WB04 Table 2 medians, α_q: SE Pacific Sc 0.13, NE Pacific Sc 0.18, trade-Cu 0.27–0.32, equatorial 0.33.
  - WB04: shallow layers (z_i < 500–700 m) are generally well mixed.
  - Albrecht et al. 1995 (SECOND-HAND, via Peng et al. 2023): decoupled when α_q > ~0.3.
- **Jones, Bretherton & Leon 2011** (ACP 11, 7143, READ §2–3):
  - Well mixed means Δq < 0.5 g kg⁻¹ and Δθ_l < 0.5 K (top quarter against bottom quarter), or `z_b − z_LCL < 150 m`.
  - **Eq. 7**: `z_b − z_LCL ≈ [Δq + (∂q*/∂T)_LCL·Δθ_l] / (−dq*/dz)_da`.
  - The best correlate of decoupling is `z_M = z_i − z_LCL`; layers decouple once z_M > ~500 m.
  - "the stratiform cloud thickness remains relatively unchanged" as decoupling grows.
  - Caldwell et al. 2005 inferred A ≈ 1.1.
- **No physical law for α was found.** A DERIVED, MARKED fallback is the marginal coupled thickness `z_c* = z_i·F_diab/(A·η·F_L)`
  from BW97 eq. 22, giving `z_b = z_i − z_c*`. It fits Jones's "thickness unchanged" but is not published as a law.

## 4. NT86's efficiency and BW97's test

- **BW97 eq. 13** (READ): `A = a₁[1 + a₂(1 − Δs_vm/Δs_vi)]`, with **a₁ = 0.2** (Deardorff's dry layer) and **a₂ = 60**.
  - NT86's "linear fit to aircraft measurements in stratocumulus and a laboratory experiment of McEwan and Paltridge (1976)".
  - `Δs_vm` is "twice the average of s_v − s_v,cld over all possible mixtures"; "typically A ≈ 1–3".
- **Other values of a₂**:
  - 15–60 (Bretherton lecture 16, READ: NT86, Stevens et al. 2003, Caldwell et al. 2005).
  - 30–120 spans the CGILS LESs' LWP; 60 matches SAMA (Jones 2013, READ).
  - CAM5 uses `1 + a₂a₃Lq_l/Δs_l` with a₂ = 30, a₃ = 0.8 (Jones 2013 eq. 3.1, SECOND-HAND).
- **Thermodynamic coefficients** (Bretherton lect. 16 eqs. 16.24–16.30, READ):
  - `ε = c_pT/L`, `δ = R_v/R_d − 1`, `μ = 1 − δε`, `γ = (L/c_p)∂q*/∂T`, `β = (1 + γε(1 + δ))/(1 + γ)`.
  - Buoyancy: `s_v′ = h′ − μLq_t′` (unsaturated) and `s_v′ = βh′ − εLq_t′` (saturated).
- **E in closed form** (DERIVED; algebraically identical to Grenier & Bretherton 2001's `χ_s(1 − Δb_s/Δb)`, SECOND-HAND via
  Jones 2013 eqs. 2.24–2.26):
  - `Δs_vl = Δh − μLΔq_t`, `Δs_v,sat = βΔh − εLΔq_t`.
  - `a = (1 − (1 + δ)ε)·L·q_l,top`, `Δs_vi = Δs_vl − a`.
  - `χ* = q_l,top / (γΔh/((1 + γ)L) − Δq_t)`, clamped to [0, 1].
  - **`E = a·(1 − χ*)/Δs_vi`**. Here `Δh = c_pΠΔθ_l + LΔq_t`.
  - Checked against the exact saturation-adjusted integral: 0.113 against 0.112 (DYCOMS), 0.685 against 0.685 (weak jump),
    0.071 against 0.069.
- **The test.** It is BW97 **eq. 22**, not eqs. 25–30. Eq. 25 is the TN87 tie. There is no eq. 26–30 in BW97.
  - Negative subcloud buoyancy flux when `ΔF_R/F_L(0) < Q = A·η·(z_c/z_i)`, with `η = 2.5σ`, `σ = βμ − ε` (BW97's ≈ 0.35,
    η ≈ 0.9).
  - DERIVED values: η = 0.93 at 284 K, 0.77 at 290 K, 0.56 at 300 K.
  - The general form is eqs. 23–24 with appendix B: `F_diab = ΔF_R − S`.
  - Full decoupling is BIR > 0.15 (eq. 14; TN87 used 0.4).

## 5. Sanity numbers for an Earth subtropical deck

Inputs: z_i 1.2 km, base 0.6 km, LWP 60–100, N 100 cm⁻³, 250 W m⁻² at the top, μ_w 0.77. All DERIVED.

| Quantity | Value |
|---|---|
| h, r_e,top, r_e,opt, τ_vis at LWP 80 | 283 m, 11.9 µm, 9.9 µm, 12.8 |
| Droplets, Fouquart interim | 2.4–3.6 % → **6–9 W m⁻²** |
| Droplets, Slingo with TOA weights (upper bound) | 7.1–9.1 % → 18–23 W m⁻² |
| Layer vapour (Lacis–Hansen) | ≈ 5–7 W m⁻² |
| **S_abs total (interim)** | **≈ 11–16 W m⁻²** |
| RRTMG reading scaled to 250 W m⁻² at TOA | ≈ 12 W m⁻² |
| ε at κ 130 | ≥ 0.9996 |
| NT86 E (DYCOMS-like jump) | 0.113 → A = 1.56 / 0.88 / 0.54 at a₂ 60 / 30 / 15 |
| NT86 E (weak 3 K jump) | 0.685 → A up to 8.4 |
| BW97 Q at z_c/z_i 0.5, η 0.80 | 0.62 / 0.35 / 0.22 |
| Coupling with ΔF_R 50, LHF 100 (ratio 0.5) | Coupled, except at a₂ = 60 |
| Decoupled base, α_q 0.13 / 0.18 | 750 / 874 m (Jones eq. 7: 313 / 433 m rises over the 432 m surface LCL); deck 450 / 326 m |

## 6. What remains without a published law

1. The vapour above the deck filtering the near-IR, per band: Lacis–Hansen's k-distribution is owed. Until then the droplets'
   share uses Fouquart's in-situ fit (Earth, MARK).
2. κ's dependence on r_e (Garrett et al. 2002, NOT READ).
3. **The decoupling parameter α(z_i − z_ML)**, and with it the decoupled base. PLR04's curve was NOT READ. No physical closure
   was found.
4. a₂ is an Earth fit with a 4–8× spread: 15–120.

## References

- Bretherton, C. S., and M. C. Wyant, 1997: JAS 54, 148–167 (READ: §2–4, 5, 6, appendices A–B).
- Bretherton, C. S., AS547 lecture 16 (READ).
- Wood, R., 2012: MWR 140, 2373 (READ: preprint §4a1–2).
- Wood, R., and C. S. Bretherton, 2004: J. Climate 17, 3576 (READ: §2b, §3, Table 2, Fig. 5 caption).
- Jones, C. R., C. S. Bretherton, and D. Leon, 2011: ACP 11, 7143 (READ: §2–3).
- Jones, C. R., 2013: PhD thesis, Univ. of Washington (READ: §2.1.4–2.1.5, §4.3–4.4.1, §5.6, eq. 3.1).
- ECMWF IFS Documentation Cy23r4, Part IV, §2.2.4 and §2.3.4 (READ).
- G. L. Stephens, AT622 notes, §16 (READ: text and Table 16.1; its equations are images).
- GFDL `cloud_rad.F90` and CAM5 `slingo.F90` (READ as code; SECOND-HAND for Slingo 1989).
- Peng et al. 2023, arXiv 2303.17064 (READ: §3 passage and references).
- NOT READ: Slingo 1989; Stephens 1978a/b; Twomey & Bohren 1980; Lacis & Hansen 1974; Park, Leovy & Rozendal 2004; Nicholls
  & Turton 1986; Caldwell & Bretherton 2009; Zhang et al. 2009; Garrett et al. 2002; Joseph et al. 1976 (its formulas read as
  GFDL code).
