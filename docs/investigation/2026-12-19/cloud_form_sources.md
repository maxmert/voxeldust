# The near clouds' form by a law of the cover: sources (2026-12-20)

For the cure (a) of `clouds_far_near_switch.md`: the owner ruled "the near clouds' form by a law of the cover — closed decks
where the cover closes, open cumulus below", researched at source first. Read-only research; no code changed. "Read" means the
full text was read; anything else is marked.

## 1. The observed relations

**1.1 Wood & Hartmann 2006 (read).** MODIS Terra, 1 km pixels, ~20 000 warm-cloud-only ocean scenes of 256 × 256 km, NE and SE
Pacific, Sep–Oct 2000; cloud = LWP ≥ 5 g m⁻² (≈ τ 1); `LWP = (5/9)ρ_w·τ·r_e` (adiabatic, constant N); `z_i` from SST minus
cloud-top temperature (±200–300 m).
- **The Gaussian cloud-thickness law (Considine et al. 1997, "Gaussian–C97").** The top is the inversion `z_i`, flat; the
  base is the local LCL, Gaussian; the column's thickness `h = z_i − LCL ~ N(h̄, σ_h)`, cloud where `h > 0`, the LWP adiabatic
  (`½Γ_l h²`). The cover is `CF = ½[1 + erf(h̄/(√2 σ_h))]` (eq. 4 of the authors' 2004 draft, which states the model in full),
  so the in-cloud homogeneity `γ_LWP = (mean/σ)²` is ONE function of CF. Observed: γ rises with CF, skewness and kurtosis fall
  as γ rises; the Gaussian curve is the lower edge of the data, and close to its median once the model is thresholded at
  5 g m⁻² as the data are.
- **Four reference scenes (Table 2)**: CF 0.99 no MCC (γ 5.02, skewness 0.51, z_i 610 m); 0.88 closed (λ₁ 10.9 km, γ 3.13,
  S 1.45, 760 m); 0.86 closed, "large Sc cells with breaks" (λ₁ 38.5 km, γ 1.35, 1 100 m); 0.32 open (λ₁ 35.7 km, cloud size
  λ₂ 10.1 km, γ 1.24, S 1.72, 1 020 m).
- **The cell scale**: LWP variance sits at 10–50 km; above the cell the spectrum falls as k^−(1.4–2.0). The cell diameter
  over the boundary layer's depth, **λ₁ : z_i = 30:1 to 40:1, "quite insensitive to whether the MCC type is open or closed"**
  (35:1–40:1 after the estimator's bias). Closed cells: λ₂ ≈ λ₁ (narrow gaps); open: λ₂ ≪ λ₁ (cloud rings round clear cells).
- **The regime by depth (Fig. 16)**: homogeneous (no MCC) dominates z_i < 800 m; closed MCC peaks at z_i ≈ 900 m; open at
  1 000–1 500 m; cellular-disorganized past 1 500 m. Of scenes with CF > 0.3, 60 % are MCC; CF > 0.6, 75 %.
- **Open vs closed is NOT set by the large-scale state**: in MCC-rich boxes open cells have 0.4 K lower LTS but 0.3 lower
  CF; no difference in w₈₅₀ or advection. Box-mean CF rises 0.07 per K of LTS.

**1.2 Considine, Curry & Wielicki 1997**, JGR 102, 13 517 (NOT read at source; the model as stated by 1.1 and its draft).

**1.3 Muhlbauer, McCoy & Wood 2014 (read).** MODIS Aqua 2008 with CloudSat/CALIPSO, the same classifier, near-global ocean.
Mean CF: **closed 90 %** (median ≈ 100 %), **open 51 %**, **disorganized 40 %** (frequency 28 / 15 / 58 %); regionally closed
84–93 %, open 42–63 %, disorganized 34–55 %; CF PDFs heavily skewed; closed fields reach higher τ "because open and disorganized
fields have larger contributions from clear-sky pixels or optically thin clouds".

**1.4 McCoy, Wood & Fletcher 2017 (read).** The cold-air-outbreak index `M = θ_SST − θ₈₀₀` predicts the type best: sigmoidal,
open frequency rising with M (r 0.91–0.94 on binned data), closed falling (r −0.81 to −0.83); in the tropics/subtropics closed
frequency follows EIS (r 0.88). At equal CF 0.5–0.8 (26 % of closed, 34 % of open scenes) closed fields are brighter by 0.05
albedo: "prediction of open and closed MCC based on cloud fraction alone will be insufficient". The sigmoids' coefficients
are in the figures, not the text (not read).

**1.5 Wood & Bretherton 2006 (read).** `EIS = LTS − Γ_m⁸⁵⁰(z₇₀₀ − LCL)`; **stratiform low cloud amount `CF = 0.14 + 0.060 K⁻¹ ·
EIS`** (±0.06, ±0.010 at 95 %), r = 0.92: seasonal means at the Klein–Hartmann regions, tropics to midlatitudes, LTS > 10 K,
ship-observed St/Sc/fog (cumulus excluded).

**1.6 In-cloud inhomogeneity by regime.** Barker 1996b (J. Atmos. Sci. 53, 2304; NOT read — via Zhang et al. 2019): the gamma
ν = (τ̄/σ_τ)² is 7.9 overcast Sc, 1.2 broken Sc, 0.7 scattered Cu (Landsat, 100–200 km scenes). Zhang et al. 2019 (read):
`ν(f) = 2.38 − 4.95f + 8.74f² − 0.49f³` (MODIS level 3, 1° boxes, tropical oceans). Oreopoulos & Cahalan 2005 (abstract
only): χ 0.65–0.8 in hemispheric means, inhomogeneity weaker near overcast. Boutle et al. 2014 (abstract only): the variance
grows with scale and falls with cloud fraction; its formula not read. Cahalan et al. 1994's χ ≈ 0.7 (the project's own use).

**1.7 The deck's flat top.** Brooks (AMS preprint 10.6, ≥ 2002; read): airborne lidar over a stable marine layer, z_i 507–983 m:
cloud-top σ **6–14 m**, entrainment zone (5–95 %) 19–48 m, skewness negative — "flattened tops with narrower regions of clear
air penetrating down … as expected for cloud capped by a strong inversion". It quotes Boers, Spinhirne & Hart 1988 (J. Appl.
Meteor. 27, 797; NOT read): a convective marine Sc deck's top σ **30–40 m**, a spectral break at the layer's depth (~900 m), a
peak near 4.5 km. Over land, convective entrainment zones reach several hundred metres (Davis et al. 1997, via Brooks).

**1.8 The thin share (Leahy et al. 2012; abstract and introduction read).** CALIOP: clouds that do not fully attenuate (τ ≲ 3)
are almost half the marine low clouds; their share falls with the low cover — over 0.8 in the trades, **under 0.3 in the
persistent Sc decks**; per cloud ~1 under 2 km, < 0.3 over 30 km. MODIS: τ < 3 is ~30 % of marine low clouds.

**1.9 Geometry against extinction (Várnai & Davies 1999, J. Atmos. Sci. 56, 4206; abstract only).** The same τ variation has
"much stronger heterogeneity effects" when it comes from geometric thickness than from extinction — bumpy tops cost light.

**1.10 Topology of a thresholded Gaussian field (standard results; NOT re-read in this pass).** The excursion set above level
u of a planar Gaussian field has Euler characteristic density ∝ u·e^(−u²/2) (Adler 1981): isolated islands for u > 0, a
connected set with holes for u < 0; for positively correlated planar fields the percolation threshold is u = 0 (Beffara & Gayet
2017; Rivera & Vanneuville 2019). A cloud drawn where a Gaussian deviate passes its cover's quantile therefore percolates — one
sheet with holes — exactly when C > ½, and breaks into islands below.

## 2. What makes a deck look closed (Q2), and what the near field lacks

Readings for a closed deck: visible cover ≈ 1 (closed MCC median), thin share < 0.3, γ_LWP 3–5, skewness ≲ 0.5–1.5, gaps narrow at
cell walls 30–40 z_i apart, the top flat to 1–5 % of z_i. The C97 law with the game's own visibility rule (cloud where τ ≥ 1;
`τ = τ_D(h/D)^(5/3)`, D the in-cloud mean depth, τ_D the optical depth at D) gives (this note's computation: the Gaussian
truncated at the visible depth, integrated numerically; cover and in-cloud mean depth held):

| visible C | σ_h/D (τ_D 10 / 20) | in-cloud CV_h | γ_LWP | χ_τ = e^⟨ln τ⟩/⟨τ⟩ |
|---|---|---|---|---|
| 0.30 | 1.18 / 1.32 | 0.61 / 0.68 | 0.63 / 0.53 | 0.62 / 0.54 |
| 0.72 | 0.71 / 0.79 | 0.51 / 0.57 | 1.00 / 0.84 | 0.70 / 0.63 |
| 0.90 | 0.51 / 0.57 | 0.43 / 0.48 | 1.48 / 1.24 | 0.77 / 0.71 |
| 0.99 | 0.32 / 0.36 | 0.31 / 0.34 | 2.91 / 2.41 | 0.87 / 0.84 |

The near field already measures χ 0.64–0.76 at covers 0.3–0.8 and 0.86–0.99 at full coverage — **the law's one-point statistics
are already met**; what is missing is the GEOMETRY. Today's form is cumulus at every cover: `shape_altering`'s semicircle with
bias 0.35 is widest at 14 % of the layer's height and domed above (flat-ish base, round top), and the Perlin–Worley shape (period
3.3 km, amount 1) carves isolated 3 km cells — Nubis 2017's own remark: Perlin-Worley footprints give "isolated island like
shapes", Perlin ones "connected cloud formations". A deck varies at its BASE under a flat top, with cells 30–40 z_i wide.

Note for (b): by 1.1 and 1.3 a cover of 0.70–0.74 is not a closed deck in nature (between open 0.51 and closed 0.90; W&H's
0.86 scene still shows breaks). If the far field spreads the cloudy share's extinction over the whole area, its slab is brighter
than `C·R(τ)` by the cloud-fraction albedo bias — worth checking before (b) is weighed.

## 3. How production renderers express type (Q3; for the HOW only)

- **Schneider & Vos 2015** (HZD, read): weather map R coverage, G precipitation, B type; three height–density presets for the
  low types blended at the sample; coverage multiplies the base shape; "the areas that are more red [coverage] have less of the
  blue signal, making them stratus clouds" — an authored high-coverage → stratus tie.
- **Schneider 2017** (Nubis, read): type 0 stratus / 0.5 Sc / 1 Cu moves the in/out points of the height remap
  (`stratus = remap(h,0,0.1,0,1)·remap(h,0.2,0.3,1,0)`); coverage as erosion `remap(noise, coverage, 1, 0, 1)`; the footprint
  noise chosen for connectivity (Perlin connected, Perlin-Worley islands).
- **Hillaire 2016** (Frostbite, read): weather R density, G type index into a type texture (x type, y height) holding the
  density profile and an EROSION AMOUNT, "0 maps to smooth, 1 to fully eroded … the amount of turbulence of the cloud surface".

So the three levers are the vertical profile, the erosion amount and the footprint's connectivity — each authored there, each a
law's output below.

## 4. Candidate laws for the near field

**A. The Gaussian thickness law (C97 / Wood & Hartmann 2006) — the cover's quantile sets the form.** Each column's cloud
thickness `h(x) = h̄ + σ_h·g(x)`, `g` a standard deviate built from the medium's own fields (the weather's parent, then the shape
as a perturbation, not an eraser). With the climate's visible cover C, the column's in-cloud depth D (B162's record) and the
adiabatic `h₁` where τ reaches 1 (`adiabatic_water`): `a = Φ⁻¹(1 − C)`, `λ = φ(a)/C`, `σ_h = (D − h₁)/(λ − a)`, `h̄ = h₁ − σ_h·a`
— both the cover and the depth kept exactly. The vertical form by the regime B162 already names: CAPPED (Lilly) — cloud from
`z_top − h` to a flat top `z_top`, its undulation the measured σ_top (Brooks / Boers: 0.01–0.05 z_i, MARKED Earth readings);
LIFTED — flat base at the LCL (the bases' spread as today), top at `base + h`. Shape erosion → thickness perturbation;
`shape_altering`'s dome → the regime's one-sided profile; the coverage table re-derived (or analytic), the far tables
re-measured. Result: C → 1 gives σ_h → 0, one flat sheet of the adiabatic τ(D) — a deck; C ≈ 0.72 a connected sheet with holes
(C > ½, §1.10); C ≈ 0.3 isolated islands from the Gaussian tail, thin-skewed. Inputs: C, D, z_top, the regime — all held.
No new constant but σ_top.

**B. The cell scale by the layer's depth (Wood & Hartmann 2006) with the parent's spectrum.** The shape noise's cell is the
mesoscale cell: period `λ₁ = (35–40)·z_i` (MARKED Earth calibration, dimensionless, NE/SE Pacific MODIS; z_i from the column —
the inversion for capped air, the LCL for lifted) in place of takram's fixed 3.3 km; under 800 m no cell (homogeneous stratus,
W&H Fig. 16). Its share of the thickness variance by the parent's own law (H = 1/3, already the parent field's): `s² =
(L/λ₁)^(2H)` for a band of scale L, `g = √(1 − s²)·g_parent + s·g_shape`. The Perlin-Worley's billows (dense at the cell
centres, thin at the walls) are the closed-cell form once sized to λ₁ and read as thickness, not erosion. B carries no form of
its own; it sizes A.

**C. The stratiform share by inversion strength (Wood & Bretherton 2006), the cell polarity by M (McCoy et al. 2017).** A
lawful "type channel": `C_st = min(C, 0.14 + 0.060·EIS)` drawn in A's capped form, `C − C_st` in the lifted form; open vs
closed cells by M. Needs EIS (T₇₀₀, Γ_m⁸⁵⁰, LCL — the climate's parked EIS bench, B149) and θ₈₀₀; the EIS line is an Earth
seasonal-mean fit (MARKED) and M's sigmoids are unread. It answers what A cannot: open and closed cells at the same cover.

## 5. Recommendation

**A with B as one change, then the bench.** They need nothing new from the climate (cover, depth, inversion/LCL, regime), keep the
visible cover and depth exactly, add only two marked Earth readings (λ₁/z_i 35–40; σ_top/z_i), and make the cover's two ends the
ruled forms by construction: a flat-topped deck as C → 1, islands below ½. Bench pairs from orbit, 60 km and the ground at the
1 000 km switch; readings: the visible cover (unchanged), χ and γ against §2's table and W&H's Table 2, the thin share against
Leahy (< 0.3 in decks), the far/near excess (today 1.6–2×). C only if the owner wants open and closed cells at equal cover.

## References

- Wood, R., and D. L. Hartmann, 2006: Spatial variability of liquid water path in marine low cloud: The importance of mesoscale
  cellular convection. *J. Climate*, 19, 1748–1764, doi:10.1175/JCLI3702.1 (read; atmos.washington.edu/~robwood). Their 2004
  draft "… Part I. Probability distributions and mesoscale cellular scales" (atmos.washington.edu/~robwood/papers/asymm/) for
  the Gaussian–C97 equations.
- Considine, G., J. A. Curry, and B. Wielicki, 1997: Modeling cloud fraction and horizontal variability in marine boundary layer
  clouds. *J. Geophys. Res.*, 102, 13 517–13 525, doi:10.1029/97JD00261 (not read).
- Muhlbauer, A., I. L. McCoy, and R. Wood, 2014: Climatology of stratocumulus cloud morphologies: microphysical properties and
  radiative effects. *Atmos. Chem. Phys.*, 14, 6695–6716, doi:10.5194/acp-14-6695-2014 (read).
- McCoy, I. L., R. Wood, and J. K. Fletcher, 2017: Identifying meteorological controls on open and closed mesoscale cellular
  convection associated with marine cold air outbreaks. *J. Geophys. Res. Atmos.*, 122, 11 678–11 702, doi:10.1002/2017JD027031
  (read).
- Wood, R., and C. S. Bretherton, 2006: On the relationship between stratiform low cloud cover and lower-tropospheric stability.
  *J. Climate*, 19, 6425–6432, doi:10.1175/JCLI3988.1 (read).
- Agee, E. M., T. S. Chen, and K. E. Dowell, 1973: A review of mesoscale cellular convection. *Bull. Amer. Meteor. Soc.*, 54,
  1004–1012; Atkinson, B. W., and J. W. Zhang, 1996: Mesoscale shallow convection in the atmosphere. *Rev. Geophys.*, 34,
  403–431 (both via Wood & Hartmann: aspect ratios 3–40 in field studies; closed cells over cold currents, open over warm).
- Barker, H. W., 1996: … Part II: Validation using satellite data. *J. Atmos. Sci.*, 53, 2304–2316 (via Zhang et al. 2019).
- Zhang, Z., et al., 2019: Subgrid variations of the cloud water and droplet number concentration over the tropical ocean.
  *Atmos. Chem. Phys.*, 19, 1077–1096, doi:10.5194/acp-19-1077-2019 (read).
- Oreopoulos, L., and R. F. Cahalan, 2005: Cloud inhomogeneity from MODIS. *J. Climate*, 18, 5110–5124 (abstract).
- Cahalan, R. F., et al., 1994: The albedo of fractal stratocumulus clouds. *J. Atmos. Sci.*, 51, 2434–2455 (not re-read).
- Boutle, I. A., S. J. Abel, P. G. Hill, and C. J. Morcrette, 2014: Spatial variability of liquid cloud and rain: observations
  and microphysical effects. *Q. J. R. Meteorol. Soc.*, 140, 583–594, doi:10.1002/qj.2140 (abstract).
- Brooks, I. M.: Lidar observations of entrainment zone structure at the top of the stable marine atmospheric boundary layer.
  AMS conference preprint 10.6 (ams.confex.com, pdfpapers/43394; read). Boers, R., J. D. Spinhirne, and W. D. Hart, 1988:
  Lidar observations of the fine-scale variability of marine stratocumulus clouds. *J. Appl. Meteor.*, 27, 797–810 (via Brooks).
- Leahy, L. V., et al., 2012: On the nature and extent of optically thin marine low clouds. *J. Geophys. Res.*, 117, D22201,
  doi:10.1029/2012JD017929 (abstract and introduction of the accepted manuscript).
- Várnai, T., and R. Davies, 1999: Effects of cloud heterogeneities on shortwave radiation: Comparison of cloud-top variability
  and internal heterogeneity. *J. Atmos. Sci.*, 56, 4206–4224 (abstract).
- Adler, R. J., 1981: *The Geometry of Random Fields*. Wiley. Beffara, V., and D. Gayet, 2017: Percolation of random nodal
  lines. *Publ. Math. IHÉS*, 126, 131–176. Rivera, A., and H. Vanneuville, 2019: The critical threshold for Bargmann–Fock
  percolation. *Ann. Henri Lebesgue*, 3, 169–215 (none re-read).
- Schneider, A., and N. Vos, 2015: The real-time volumetric cloudscapes of Horizon Zero Dawn. SIGGRAPH Advances in Real-Time
  Rendering; Schneider, A., 2017: Nubis: Authoring real-time volumetric cloudscapes with the Decima Engine. SIGGRAPH Advances;
  Hillaire, S., 2016: Physically based sky, atmosphere and cloud rendering in Frostbite. SIGGRAPH Physically Based Shading course
  notes, §5.3 (all three read).
