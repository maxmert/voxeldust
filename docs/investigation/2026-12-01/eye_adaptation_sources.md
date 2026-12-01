# The eye's adaptation as the camera's exposure: research (2026-12-01)

This is read-only research. No repository file was changed and nothing was built or run against the cluster. The
numbers in the tables come from a small Python script that evaluates the published formulas
(`scratchpad/eye_scripts/laws.py`). Each item is marked with how it was checked:

- **[src]**: read in the primary source, or in the Bevy or repository source code.
- **[restated]**: taken from a reliable restatement by the same or a later author, not the original.
- **[unverified]**: from memory, or a secondary transcription.

---

## 0. Summary

1. **Today's exposure is the "sunny 16" exposure.** The fixed camera exposure, with the sun at `π / exposure`, is
   equivalent to EV100 = log2(E_true / (1.2π)), which is **EV100 15.1 for a Sun-like star at 1 AU**. A reflected-light
   meter (ISO 2720, K = 12.5) would choose exactly this exposure for a view whose log-average luminance is
   **≈ 4 440 cd/m²**, which is a typical sunlit landscape. So a metering law can keep today's approved daylight look
   almost unchanged. [src code + arithmetic]
2. **The eye's incomplete adaptation at low light** follows from the threshold-versus-intensity (TVI) law.
   - Weber's law holds in daylight, so adaptation is complete there.
   - At mesopic and scotopic levels the Weber fraction rises, so the adapted picture stays dark at night.
   - This is Ward's (1994) and Ferwerda et al.'s (1996) **threshold mapping**. The repository already holds THE eye
     threshold law, Crumey 2014's fit to Blackwell 1946 (`crates/client/src/eye_law.rs`, used by the B27 gates and the
     B253 star law). Its Weber term C∞(F) gives the ratio directly.
   - Krawczyk 2005's key function also darkens night (by 4.5 stops at most), but **its author states it is empirical**
     ("there is no scientifically based experimental data … the proper choice is a matter of experience"). It does not
     meet the owner's rule.
3. **Bevy 0.20.1's `AutoExposure` cannot carry the law everywhere** (details in §4):
   - It is a *post*-exposure, applied in the tonemapping pass to an **Rgba16Float** picture that was pre-exposed at the
     fixed camera exposure. Today every true luminance below **2.6 cd/m²** is stored as an f16 subnormal, and everything
     below **0.0025 cd/m²** is stored as zero. A moonlit or starlit scene is flushed before the meter can see it.
   - It meters on a 64-bin histogram, which is 0.73 stop per bin over the ~46 stops needed.
   - It has one constant speed per direction, stepped with explicit Euler.
   - Its exposure stays on the GPU.

   Under water (≈ 330 cd/m²) it would work. At night it cannot.
4. **Recommended law** (§5):

   `d(L_a) = d₀ · C∞(L_da) / C∞(L_a)`

   - d(L_a) is the scene-linear display value of the adapting luminance.
   - d₀ = K·q/78 = **0.104** (ISO 2720 K = 12.5, ISO 12232 saturation-based speed 78, lens transmission q = 0.65; the
     Frostbite chain, which is Bevy's own `Exposure` formula).
   - L_da = d₀ · 200 cd/m² (the B27 display seat) = **20.8 cd/m²**.
   - C∞ is Crumey 2014's Weber contrast (eqs 39–40) on Blackwell 1946.
   - L_a is the log-average true luminance of the view (Reinhard 2002 eq. 1), floored by Falchi's natural night sky
     1.74 × 10⁻⁴ cd/m² (already a named constant).
   - Time: an exact first-order filter on L_a, with τ = σ·0.4 s + (1 − σ)·0.1 s and σ = 0.04/(0.04 + L_a) (Durand &
     Dorsey 2000; Krawczyk 2005; Hunt 1995). The rods' minutes-long dark adaptation (Pattanaik 2000's pigment kinetics,
     τ 400 s) is registered as a second step.
   - Applied as a **pre-exposure** (the camera's `Exposure` follows the adapted state; the sun keeps its reference lux).
     The reconstruction's and the clouds' histories are rescaled by the exposure ratio.
5. **What the law does to the pictures**, for a Sun-like star at 1 AU (estimated; the true log-averages of the frozen
   stands are not yet measured):

   | View | Change vs today |
   |---|---|
   | Sunlit landscape, L_a ≈ 5 000 cd/m² | +0.2 stop |
   | Partly shaded view, ≈ 2 000 cd/m² | +1.5 stops |
   | Sunlit snow field, ≈ 20 000 cd/m² | −1.8 stops (luminance metering greys high-key scenes) |
   | Under water, 15× darker (≈ 330 cd/m²) | +4.0 stops; −0.1 stop vs the sunlit view |
   | Full moon (0.02 cd/m²) | 2.2 stops under the day picture |
   | Starlight (10⁻⁴ cd/m²) | 4.8 stops under the day picture (Ferwerda's rod TVI would give 7.9) |

---

## 1. Today's pipeline (verified in code)

- **The sun's illuminance.** `crates/client-render/src/terrain.rs:136` `sun_lux(exposure) = π / exposure.exposure()`.
  It is set once, when the sun is spawned (`terrain.rs:5321–5324`, the `None` branch). Changing the camera's
  `Exposure` later does not move the sun. [src]
- **Bevy's exposure formula.** `bevy_camera-0.20.1/src/camera.rs:275`: `exposure() = 2^(−ev100) / 1.2`, with default
  `EV100_BLENDER = 9.7`. This is the Filament/Frostbite saturation-based form (§2.7). [src]
- **Where the exposure is applied.** The PBR shading multiplies all light by `view.exposure`
  (`bevy_pbr/render/pbr_functions.wesl:854`). So do the vendored sky (`vendor/bevy_pbr/src/atmosphere/render_sky.wesl:175`,
  and line 103 for the water in-scatter), the clouds (`clouds_march.wesl:860`), the sun disc (`points.wesl` "AIR"
  branch) and the ground (`ladder_fade.wesl:4078`). **The star sprites do not take the exposure** (`points.wesl:110`:
  "today's star material writes its light as it is"). [src]
- **The HDR target is Rgba16Float.** `bevy_render-0.20.1/src/view/mod.rs:990`: "For HDR, it's `Rgba16Float`". [src]
- **The tone curve.** TonyMcMapface by default (`client-render/src/lib.rs:4750`, `VD_TONEMAP`). Exposure from
  `ColorGrading` is applied before the curve as `color *= 2^exposure` (`bevy_core_pipeline-0.20.1/src/tonemapping.wesl:369/399`). [src]
- **True units are already available.** `lib.rs:1015–1019` and `2770–2774`, `sky_cd_m2_per_value = star_lux(luma, d) / π`:
  a picture value `v` stands for `v · E_true/π` cd/m². With E_true = 133 800 lx (`LUMINOUS_SOLAR_CONSTANT_LUX`, Darula
  et al. 2005) one picture unit is **42 590 cd/m²** for a Sun-like star at 1 AU. [src]
- **The f16 consequence.** The smallest normal f16 (6.10 × 10⁻⁵) is **2.6 cd/m²** of true light. The smallest
  subnormal (5.96 × 10⁻⁸) is **0.0025 cd/m²**. A full-moon landscape (~0.02 cd/m²) is held in about 8 levels. Starlight
  (10⁻⁴ cd/m²) is stored as zero. [arithmetic]
- **Today's equivalent EV100.** π/E_true = 2^(−EV)/1.2 gives **EV100 = log2(E_true/(1.2π)) = 15.1** at 1 AU, the
  photographer's "sunny 16". [arithmetic]

---

## 2. Published models usable to set a rendering exposure

### 2.1 Reinhard, Stark, Shirley & Ferwerda 2002, "Photographic tone reproduction for digital images" (SIGGRAPH 2002) [src, tech-report version]

- **Eq. 1, the log-average luminance:** `L̄_w = exp( (1/N) Σ log(δ + L_w(x,y)) )`. N is the pixel count and δ is "a
  small value to avoid the singularity" for black pixels. The tech report typesets the 1/N outside the exp, which is a
  known typo; the text defines it as the log-average.
- **The statistic and field.** The whole image, unweighted, all pixels. The paper says: "view the log-average luminance
  as a useful approximation to the key of the scene".
- **Eq. 2:** `L(x,y) = a / L̄_w · L_w(x,y)`, with **a = 0.18** ("middle-grey … 0.18 on a scale from zero to one", the Zone
  System's zone V). For low-key or high-key images the user varies a: 0.045, 0.09, 0.18, 0.36, 0.72.
- **Eq. 3:** `L_d = L/(1+L)`. **Eq. 4:** `L_d = L(1 + L/L_white²)/(1+L)`.
- **Assessment.** The key a is a photographer's convention, not a law of the eye. It adapts completely at every level,
  so night would look like day.
- URL: https://www.cs.utah.edu/docs/techreports/2002/pdf/UUCS-02-001.pdf

### 2.2 Ward 1994, "A contrast-based scalefactor for luminance display" (Graphics Gems IV, pp. 415–421) [unverified constants, second-hand transcription]

- **Threshold mapping.** A just-visible contrast in the world is shown as just visible on the display. The scale factor
  is `m = ΔL(L_da)/ΔL(L_wa)` with Blackwell's (CIE 1981) photopic threshold `ΔL(L) = 0.0594(1.219 + L^0.4)^2.5`, which
  gives `m = [(1.219 + L_da^0.4)/(1.219 + L_wa^0.4)]^2.5`.
- **Display adaptation:** `L_da = L_dmax/2`.
- **Behaviour.**
  - Photopic: `m·L_wa → (1.219 + L_da^0.4)^2.5` ≈ 155 cd/m², so the log-average shows at ~0.7 of display max.
  - Its threshold is photopic only (absolute threshold ≈ 0.1 cd/m²), so night goes to black far too fast (starlight
    4.5 × 10⁻⁵ of white).
- URLs: transcription at https://c0de517e.com/EXTERNAL/ompf2/9490ae53700b3ddec092022bf21f5c4dc46bad7ed53906ecbfadd0c981268492.htm ;
  bibliographic record https://eta-publications.lbl.gov/bibcite/export/bibtex/bibcite_reference/23248

### 2.3 Ferwerda, Pattanaik, Shirley & Greenberg 1996, "A model of visual adaptation for realistic image synthesis" (SIGGRAPH 96, 249–258) [restated by Durand & Dorsey 2000 §3.1; the original PDF host refused connection]

Ward's mapping extended with rods. With all logs base 10 and luminance in cd/m²:

- **Rods (eq. 1):**
  - log ε_R = −2.86 if log L ≤ −3.94
  - log ε_R = log L − 0.395 if log L ≥ −1.44
  - log ε_R = (0.405 log L + 1.6)^2.18 − 2.86 otherwise
- **Cones (eq. 2):**
  - log ε_C = −0.72 if log L ≤ −2.6
  - log ε_C = log L − 1.255 if log L ≥ 1.9
  - log ε_C = (0.249 log L + 0.65)^2.7 − 0.72 otherwise
- **Scale factors.** `m_C = ε_C(L_da)/ε_C(L_wa)` and `m_R = ε_C(L_da)/ε_R(L_wa)`. The display observer is photopic.
- **Combination.** `r_d = m_C r_w + k m_R s_w` (and the same for g and b). The mesopic factor is
  `k = (1 − (L_wa/2 − 0.01)/(10 − 0.01))²`, clamped to [0, 1]. Durand & Dorsey note that formula "has no perceptual
  basis" and replace it with Walraven & Valeton's `k = (σ − 0.25 L)/(σ + L)`, σ = 100 cd/m², clamped to ≥ 0.
- **L_da = L_dmax/2** as in Ward. [unverified for Ferwerda's paper itself]
- **Assessment.** These are published psychophysical TVIs. The adapted picture stays dark at night: starlight shows
  7.9 stops under day. Rods and cones are separate curves, which is not the repository's eye law.
- URLs: https://en-cg-web.coecis.cornell.edu/pubs/1996/FPSG96.pdf (connection refused at the time of writing);
  restatement https://people.csail.mit.edu/fredo/PUBLI/EGWR2000/durandInteractiveTM.pdf

### 2.4 Durand & Dorsey 2000, "Interactive tone mapping" (EGWR 2000) [src]

- Ferwerda's operator plus a blue shift: rod contribution × (1.05, 0.97, 1.27), from Hunt's x = y = 0.3.
- Chromatic adaptation is von Kries on the illuminant's chromaticity, τ_chroma = 5 s.
- **Light adaptation:** exponential filters on m: `dm/dt = (m_steady − m)/τ`. **τ_R = 0.4 s (rods), τ_C = 0.1 s (cones)**,
  from Adelson 1982 and Hayhoe, Benimoff & Hood 1987. Dark adaptation is not modelled ("up to tens of minutes").
- **The adapting level.** One global L_wa per frame, from the log of the colours rendered at 64×64 or 128×128. It can be
  an unweighted mean, a histogram, a **centre-weighted average** (they cite Nikon: 75 % of the weight in the central
  12 mm of a 24×36 frame; "the solution that we generally use") or a Gaussian spot. Chromatic adaptation is driven by
  the illuminant, not the surfaces.

### 2.5 Pattanaik, Tumblin, Yee & Greenberg 2000, "Time-dependent visual adaptation for fast realistic image display" (SIGGRAPH 2000, 47–53) [src; equations rebuilt from a garbled PDF text layer and checked against Hood & Finkelstein's kinetics]

- **Response (eq. 2), after Hunt 1995 and Naka–Rushton:** `R = B · Lⁿ/(Lⁿ + σⁿ)`, n = 0.73, computed for rods and for
  cones.
- **Half-saturation (eqs 4–5, Hunt):**
  - `σ_rod = 2.5874·A / (19000 j² A + 0.2615 (1 − j²)⁴ A^(1/6))`, with j = 1/(5 × 10⁵ A + 1).
  - `σ_cone = 12.9223·A / (k⁴ A + 0.171 (1 − k⁴)² A^(1/3))`, with k = 1/(5A + 1).
  - These are Hunt's F_L forms, the same family as CIECAM02's F_L.
  - For large A, σ_cone ∝ A^(2/3): bright scenes respond more strongly (incomplete adaptation upward too).
  - For A ≲ 0.1 cd/m², σ_cone → 12.9 cd/m²: the cones stop adapting.
- **Pigment (eq. 6):** `B_cone = 2×10⁶/(2×10⁶ + A)` and `B_rod = 0.04/(0.04 + A)`, in cd/m².
- **Adaptation goal G.**
  - For the title sequence, G was "one-fifth of the paper-white reflectance patch". This is Hunt's convention: reference
    white is five times the adaptation luminance.
  - For the tunnel film, G came from **1° foveal weighting** (Ward Larson et al. 1997), aimed at the road.
- **Neural (fast, symmetric) filters.** `F = 1 − e^(−T/t₀)`, with **t₀,rod = 150 ms and t₀,cone = 80 ms**, fitted to
  Crawford 1937. The authors note these agree with non-bleaching data (Adelson; Hayhoe; Graham & Hood), which "suggest
  these neural processes are complete in about 200 ms".
- **Pigment kinetics (asymmetric; eq. 7, after Hood & Finkelstein 1986).**
  - Equation: `dB/dt = (1 − B)/τ − L·B/(I₀·τ)`.
  - Rods: J = T·L·B/16, i.e. I₀·τ = 0.04 × 400.
  - Cones: J = T·L·B/2.2 × 10⁸, i.e. 2 × 10⁶ × 110.
  - Regeneration **τ_cone = 110 s, τ_rod = 400 s** ("a published consensus" [14]).
- **Display (inverse model).**
  - Steady display observer: A = 25 cd/m², REF_wht = 125, REF_blk = 4 cd/m².
  - Reference white = 5 × adaptation; reference black = 1/32 of white.
- **Assessment.** This is the most physiological model: it is built on Hunt, uses the eye's own kinetics and is
  asymmetric. It is also the most complex, and its output is a full appearance mapping rather than one exposure.
- URL: https://www.cs.ucf.edu/~sumant/publications/sig00.pdf

### 2.6 Krawczyk, Myszkowski & Seidel 2005, "Perceptual effects in real-time tone mapping" (SCCG 2005) [restated in Krawczyk's 2007 PhD thesis, §4.2–4.3, pp. 42–48; the SCCG PDF returned 403]

- Reinhard's operator. **Eq. 4.1** `Y_r = α·Y/Ȳ`, where Ȳ is "the logarithmic average of the luminance in the scene,
  which is an approximation of the adapting luminance". **Eq. 4.2** `L = Y_r/(1 + Y_r)`. Input is calibrated in cd/m².
- **Key (eq. 4.11):** `α(Ȳ) = 1.03 − 2/(2 + log10(Ȳ + 1))`.
  - Range: 0.03 at night, ~0.68 at 5 000 cd/m².
  - **The thesis says, verbatim: "there is no scientifically based experimental data which would provide an appropriate
    relation between the key value and the luminance, so the proper choice is a matter of experience. We therefore
    empirically specify key values …"** It is not a law.
- **Temporal (eq. 4.5):** `Ȳ_a,new = Ȳ_a + (Ȳ − Ȳ_a)(1 − e^(−T/τ))`, after Durand & Dorsey.
  - **Eq. 4.6:** τ_rods = 0.4 s, τ_cones = 0.1 s, for light adaptation.
  - Dark adaptation "is not simulated because the full process takes up to tens of minutes"; adaptation is symmetric.
  - **Eq. 4.12:** `τ(Ȳ) = σ(Ȳ)τ_rod + (1 − σ(Ȳ))τ_cone`.
  - **Eq. 4.7** (rod sensitivity, after Hunt 1995): `σ(Y) = 0.04/(0.04 + Y)`. Cones "start to lose their sensitivity at
    about 3.4 cd/m² and become completely insensitive at 0.03 cd/m²".
- **Related effects** (for completeness, not asked):
  - **Acuity (eq. 4.8):** `RF(Y) = 17.25·arctan(1.4 log10 Y + 0.35) + 25.72` cycles/deg (Ward et al. 1997, Shaler 1937).
  - **Glare:** Deeley et al. 1991's OTF, with pupil `d(Ȳ) = 4.9 − 3 tanh(0.4 log10 Ȳ + 1)` mm.
- URLs: https://people.mpi-inf.mpg.de/alumni/d4/2014/krawczyk/phd/krawczyk07phd_final.pdf ;
  https://resources.mpi-inf.mpg.de/hdr/peffects/krawczyk05sccg.pdf

### 2.7 Camera metering: ISO 2720, ISO 12232, and Lagarde & de Rousiers 2014 (Frostbite PBR course notes v3.2, §4.3 and §5.1) [restated by Frostbite and Wikipedia; the ISO texts were not read]

- **Reflected-light meter:**
  - Exposure equation: `N²/t = L·S/K`, so `EV = log2(L_avg·S/K)`.
  - ISO 2720:1974 recommends K from 10.6 to 13.4. **K = 12.5** (Canon, Nikon, Sekonic) or 14 (Minolta, Kenko, Pentax).
  - With S = 100: `EV100 = log2(L_avg·8)`, i.e. `L = 2^(EV−3)` (Frostbite eq. 12).
- **Incident-light meter:** `N²/t = E·S/C`. ISO 2720 gives C = 240–400 for a flat receptor (250 common) and 320–540 for
  a hemispherical one (320 Minolta, 340 Sekonic).
- **Saturation-based speed** (ISO 12232, via Frostbite eqs 72–75):
  - `H_sbs = 78/S`, giving `L_max = 78·N²/(S·q·t)`, with lens/vignetting **q = 0.65**.
  - So `L_max = 1.2·2^EV100` and `exposure = 1/L_max` (Frostbite Listing 28). This is Bevy's `Exposure::exposure()`.
- **Consequence.** A metered average lands at `K·q/78 = 12.5·0.65/78 = **0.104** of saturation`. Frostbite states the
  intent as "18 %/√2 = 12.7 %", with half a stop of headroom. Wikipedia's worked examples put K = 12.5 at ~15.7 %
  reflectance with C = 250.
- **Frostbite's notes.**
  - Games take "the average log luminance of all the image pixels", smoothed over time or with a histogram that removes
    extremes. Frostbite uses the histogram.
  - The caveat: exposing on luminance × albedo makes "a scene fully 10 % grey or fully 90 % grey … the same colour".
  - The alternative of exposing on light before albedo ([Koj+13]) costs a lighting buffer.
- URLs: https://seblagarde.files.wordpress.com/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf ;
  https://en.wikipedia.org/wiki/Light_meter

### 2.8 The eye's threshold law already in the repository: Crumey 2014 (MNRAS 442, 2600) on Blackwell 1946 (JOSA 36, 624) [src code, `crates/client/src/eye_law.rs`]

- **Weber contrast (eqs 39–40).** With s = F^(−1/4):
  `C∞(F) = √(b1 s² + b2 s + b3) + b4 s + b5`, where
  (b1…b5) = (9.606e-6, −4.112e-5, 5.019e-5, 4.837e-3, −4.884e-3).
- **Riccò R(F)** (eqs 25 and 28) and **the joining exponent q** (eqs 42–44) complete the patch threshold.
- **Where it is used.** It is "the one copy of the law that the look gates (B27) and the drawing (B253 stars) read".
  `NATURAL_NIGHT_SKY_CD_M2 = 1.74e-4` (Falchi et al. 2016) is the background the eye always has.
- **Evaluated values:**

  | F (cd/m²) | C∞(F) |
  |---|---|
  | 10⁻⁴ | 0.068 |
  | 10⁻³ | 0.033 |
  | 0.02 | 0.011 |
  | 1 | 0.0043 |
  | 3 | 0.0037 |
  | 20.8 | 0.0031 |
  | 330 | 0.0027 |
  | 5 000 | 0.0024 |
  | 20 000 | 0.0024 |

  C∞ is nearly flat above ~100 cd/m², which is Weber's regime. Blackwell's brightest field was about 343 cd/m² (100 fL),
  so values above that are an extrapolation of the fit. [range unverified]

### Which adaptation luminance, over which field: the literature in one table

| Source | Statistic | Field |
|---|---|---|
| Reinhard 2002; Krawczyk 2005 | log-average (geometric mean), δ guard | whole image, unweighted |
| Ward 1994; Ferwerda 1996 | world adaptation L_wa (log-average in common use) [unverified for originals] | whole image |
| Durand & Dorsey 2000 | log-mean, histogram, or centre-weighted (Nikon 75 % in central 12 mm), or Gaussian spot | low-res frame (64² or 128²) |
| Pattanaik 2000 | G = 1/5 of a white patch's luminance, OR 1° foveal weighting | illumination-based or fovea |
| Frostbite 2014 | histogram of log luminance, extremes removed | whole image |
| Bevy 0.20 AE | trimmed log-mean (10–90 %), optional mask | whole image |
| repo B27 gates (local) | mean luminance over 0.5° around a patch | local; not usable for one global exposure |

---

## 3. Incomplete adaptation at low light (night must not look like day)

Laws that adapt completely at every level make night look like day. These are Reinhard's fixed key a = 0.18 and the
camera meter (ISO 2720), unless a real camera's limits are added, and those limits are device-specific.

The published laws that keep night dark:

1. **TVI threshold mapping** (Ward 1994; Ferwerda 1996; and the same principle on Crumey/Blackwell).
   - The display value of the adapting luminance is `L_d = m·L_a = L_da·ε(L_da)/ε(L_a)·(L_a/L_da)`. With
     ε = C∞·L this reduces to `L_d = L_da·C∞(L_da)/C∞(L_a)`.
   - In Weber's regime C∞ is constant, so adaptation is complete.
   - At night C∞ grows (Blackwell: the Weber fraction at 10⁻⁴ cd/m² is ~22× its daylight value), so the picture darkens
     by that ratio.
2. **Hunt's response model** (Pattanaik 2000; the CIECAM02 F_L family). σ_cone stops adapting below ~0.1 cd/m²,
   B_rod saturates the rods in daylight, and reference white's response falls at night.
3. **Krawczyk's key α(Ȳ).** It darkens night by up to 4.5 stops relative to day, but it is empirical by its author's
   own statement.

Display value of the adapting luminance, relative to display white and before the tone curve. The script evaluates
L_da = 20.8 cd/m² for the recommendation and Ward/Ferwerda's own L_dmax/2 = 100 cd/m²:

| View (L_a, cd/m²) | today | camera meter | **recommended** (Crumey ratio) | Ferwerda (cones + rods, W–V k) | Krawczyk α |
|---|---|---|---|---|---|
| snow field (20 000) | 0.47 | 0.104 | 0.138 | 0.50 | 0.713 |
| sunlit landscape (5 000) | 0.117 | 0.104 | **0.134** | 0.50 | 0.679 |
| half shade (2 000) | 0.047 | 0.104 | 0.131 | 0.50 | 0.653 |
| under water, 15× darker (330) | 0.0078 | 0.104 | **0.123** | 0.50 | 0.588 |
| 50 m under water / civil dusk (3) | 7 × 10⁻⁵ | 0.104 | 0.087 (−0.6 st vs day) | 0.21 (−1.3) | 0.26 (−1.4) |
| cave mouth (1) | 2 × 10⁻⁵ | 0.104 | 0.076 (−0.8) | 0.14 (−1.8) | 0.16 (−2.1) |
| full moon (0.02) | 5 × 10⁻⁷ | 0.104 | 0.030 (−2.2) | 0.064 (−3.0) | 0.034 (−4.3) |
| moonless / deep cave (10⁻³) | 2 × 10⁻⁸ | 0.104 | 0.0098 (−3.8) | 0.015 (−5.0) | 0.030 (−4.5) |
| starlight (10⁻⁴) | 2 × 10⁻⁹ (f16 zero) | 0.104 | 0.0048 (−4.8) | 0.0020 (−7.9) | 0.030 (−4.5) |

Notes on the table:

- "today" is `L_a·π/E_true` for a Sun-like star at 1 AU.
- Krawczyk's α feeds `L/(1+L)`, not TonyMcMapface, so its column is not directly comparable.
- **The main uncertainty for night darkness is the dataset.** Blackwell/Crumey's large-field Weber fraction gives
  −4.8 stops at starlight; Ferwerda's rod TVI gives −7.9. The one-law rule favours Crumey, since it is already the
  gates' and the stars' law.
- **Colour at night** (scotopic desaturation and blue shift: Krawczyk eq. 4.7; Durand & Dorsey eq. 5) is a separate law.
  It is not part of the exposure.

---

## 4. Time course

| Source | Light adaptation (brighter) | Dark adaptation (darker) | Form |
|---|---|---|---|
| Durand & Dorsey 2000 | τ_cone 0.1 s, τ_rod 0.4 s (Adelson 1982; Hayhoe et al. 1987) | not modelled | `dm/dt = (m_ss − m)/τ` on the scale factor |
| Krawczyk 2005 | τ = σ·0.4 + (1−σ)·0.1 s, σ = 0.04/(0.04+Ȳ) | same (symmetric) | `Ȳ_a += (Ȳ − Ȳ_a)(1 − e^(−T/τ))` on linear luminance |
| Pattanaik 2000 | neural t₀,cone 80 ms, t₀,rod 150 ms (Crawford 1937) | pigment regeneration τ_cone 110 s, τ_rod 400 s (Hood & Finkelstein 1986) | neural exponential on σ; pigment kinetics `dB/dt = (1−B)/τ − L·B/(I₀τ)` on the amplitude |
| Physiology summary (Krawczyk thesis §3.1.5) | neural "mostly accomplished after several seconds"; full light adaptation ≈ 5 min | sunlight to darkness up to 30 min | none |
| Bevy AE defaults | 3 stops/s | 1 stop/s | linear in stops; exponential within 1.5 stops (τ = 0.5 s / 1.5 s) |

Observations:

- **A linear-luminance filter is already asymmetric in stops** (Krawczyk eq. 4.5 filters Ȳ, not log Ȳ). Over a
  4-stop step, going brighter covers 85 % of the stops in one τ; going darker covers only 33 % in one τ.
- **Pigment matters only for the rods.** In natural light B_cone ≥ 0.997, even at 5 000 cd/m². B_rod after daylight is
  ~8 × 10⁻⁶ and recovers with τ = 400 s. This is the minutes-long "theatre" darkness, and it matters only when L_a
  falls below ~3 cd/m², at night or in caves.
- **Under water is photopic and adapts in about half a second.** At 330 cd/m², σ_rod ≈ 10⁻⁴ and τ ≈ 0.10 s. Diving from
  5 000 to 330 cd/m², the linear filter is within 10 % of the target after ~0.25 s and settled after ~0.5 s. Surfacing
  takes ~0.2 s.

---

## 5. Bevy 0.20.1 `AutoExposure`: exactly what it computes [src: `bevy_post_process-0.20.1/src/auto_exposure/{settings.rs, auto_exposure.wesl, mod.rs, buffers.rs, compensation_curve.rs}`]

**Setup**

- `AutoExposurePlugin` is **not in DefaultPlugins**; the Bevy example adds it by hand.
- The component `#[require(Hdr)]`. It needs compute shaders (not WebGL2).

**Pass order**

- The system `auto_exposure` runs in `Core3d`, `.before(tonemapping).in_set(Core3dSystems::PostProcess)`.
- Our reconstruction (`reconstruction.rs:142`) and the clouds (`clouds.rs:931`) run in `EarlyPostProcess`, which is
  chained before `PostProcess`. So the meter sees the **reconstructed, full-size HDR picture** with clouds, sky and
  water in it.
- **Bloom is also only `.before(tonemapping)` in PostProcess** (`bloom/mod.rs:79`). Whether AE meters before or after
  bloom's glow is not constrained (ambiguous order; which one the scheduler picks is unverified).

**Input**

- `view_target.main_texture_view()`: the Rgba16Float picture, *already multiplied by the camera's `Exposure`* in the
  PBR, sky and cloud shaders.

**Histogram** (`compute_histogram`, 16×16 workgroups, shared atomics)

- Luminance is `dot(rgb, (0.2125, 0.7154, 0.0721))`.
- Values below `2^min_log_lum` go to **bin 0**. Others go to bin `u32(saturate((log2 L − min)/range)·62 + 1)`, i.e.
  bins 1..63.
- Each pixel adds `u32(mask.r·16)`, so the metering mask is quantised to 16 levels.

**Average** (`compute_average`)

- A cumulative histogram is built. Ranks below `low_percent·N` and above `high_percent·N` are clipped out.
- The mean of the bin indices 1..63 of the remainder becomes `avg = Σ i·n / (63·count)·range + min` (log2).
- This is a **trimmed log-average** (defaults 10 %–90 %).
- Bin 0 counts in the ranks but never in the mean. If everything is below range, `avg = min_log_lum`.
- Mapping bins back with `i/63`, against the binning's `(i−1)/62`, biases the ends by up to about half a bin.

**Target**

- `target = comp(avg) − avg` (stops). `comp` is a 256-entry **u8** LUT built from a `CubicGenerator<Vec2>` curve over
  `avg`.
- The docs call the x-axis "EV-100", but in the shader it is the log2 of the **pre-exposed** picture value, i.e.
  relative to the camera's fixed exposure.
- With the default flat curve, comp = 0, so **the log-average is mapped to 1.0 scene-linear, not 0.18**. The doc
  comment "average … will be middle gray" holds only after a −2.47-stop compensation.

**Time**

- The state is one f32 in a GPU storage buffer, initialised to 0 (clamped into range).
- If `target > state` (the scene got darker and the picture must brighten), it uses `speed_darken`; otherwise
  `speed_brighten`.
- Step: `±min(speed·dt, |Δ|·speed·dt/dist)`. That is linear beyond `exponential_transition_distance` stops, and an
  explicit-Euler first-order filter with τ = dist/speed inside it.
- Euler overshoots when dt > τ and is unstable when dt > 2τ. With τ = 0.1 s that happens at frame stalls of 100–200 ms,
  and B34 measured stalls of 94–146 ms.

**Output**

- `view.color_grading.exposure += state`, written into the view uniform. Tonemapping applies `color·2^exposure` before
  the tone curve.
- The CPU never sees the value (no readback).

**Can a published law be expressed through its settings?** Partly.

What fits:

- The steady law `d(L_a)` becomes the compensation curve: `comp(x) = log2 d(2^x·E_true/π)`, using the existing
  `sky_cd_m2_per_value`.
- The curve asset is rebuilt when the sun changes (another star or distance). `prepare_asset` re-uploads it.
- `filter: 0.0..=1.0` gives the plain log-average.
- The u8 LUT is fine: about 5 stops of compensation over 255 steps is ~0.02 stop.

What blocks it:

1. **f16 flush at night (the decisive blocker).** As a post-exposure it adapts a picture that was already pre-exposed
   at the fixed exposure. Below 2.6 cd/m² the light is subnormal; below 0.0025 cd/m² it is zero. Moonlight and
   starlight are lost before metering, and the sun disc already needs `view.exposure` to stay under f16's 65 504
   (`points.wesl:107–110`).
2. **Range and bins.** Day (the sun disc ~+15 stops) to starlight (−28.7) needs ~46 stops, which is 0.73 stop per bin.
   A uniform or slowly changing scene's target moves in 0.73-stop steps. B27's eye rule would flag those as pops,
   because τ = 0.1 s follows them within frames.
3. **Time law.** It has one constant speed per direction, in stops. It cannot express Krawczyk's luminance-dependent τ
   or Pattanaik's pigment kinetics, and it uses Euler rather than `1 − e^(−dt/τ)`.
4. **No CPU value.** The star sprites (which do not take the exposure) and the B253 star law
   (`sky_cd_m2_per_value`) need the live exposure.
5. **Determinism of the captures.** The state starts at 0 and ramps; it cannot be set to the adapted steady state for a
   still capture.

**Does it work with HDR and our reconstruction?** Yes. It runs after the reconstruction, on HDR, and a post-exposure
leaves the reconstruction's and the clouds' histories untouched. It is only unusable for the "everywhere" part.

---

## 6. Recommendation

### 6.1 The law

The display value of the adapting luminance, scene-linear relative to the display's white, before the tone curve:

```
d(L_a) = d₀ · C∞(L_da) / C∞(L_a)
d₀     = K·q / 78 = 12.5 · 0.65 / 78 = 0.104
L_da   = d₀ · L_white = 0.104 · 200 cd/m² = 20.8 cd/m²
C∞(F)  = Crumey 2014 eqs 39–40, on Blackwell 1946
L_a    = exp( mean over the view of ln( L_true + L_n ) )
L_n    = 1.74 × 10⁻⁴ cd/m² (Falchi et al. 2016, the natural night sky)
gain on today's picture  g = d(L_a) / (L_a · π / E_true)     (stops: EC = log2 g)
```

What each constant is:

- **d₀** (ISO 2720 reflected-light K; ISO 12232 saturation-based 78; lens q = 0.65): the camera's metering, which is the
  same chain as Bevy's `Exposure`.
- **L_white = 200 cd/m²** is the B27 reference display seat.
- **L_true** comes from the picture value: `v · E_true/π / (current pre-exposure gain)`.
- **L_n** replaces Reinhard's δ with a named physical floor. It is the light "the drawn sky leaves out", the same
  constant as B253.
- **The structure** is Ward 1994's and Ferwerda 1996's threshold mapping, `m = ε(L_da)/ε(L_a)` with ε = C∞·L, carried
  on the repository's own eye law. It is one law, not a new one beside the gates.

### 6.2 Time

- **Neural (now):** `L_a,adapted += (L_a − L_a,adapted)·(1 − e^(−Δt/τ))`, on linear luminance, exact discrete form.
  τ = σ(L_a)·0.4 s + (1 − σ(L_a))·0.1 s, with σ(L) = 0.04/(0.04 + L) (Durand & Dorsey 2000; Krawczyk 2005 eqs 4.5, 4.7,
  4.12; Hunt 1995).
- **Pigment (registered second step):** the rods' recovery after bright light, B_rod with τ = 400 s and I₀ = 0.04 cd/m²
  (Pattanaik 2000 eqs 6–7; Hood & Finkelstein 1986). It matters only below ~3 cd/m², at night after day or in caves.
  How a bleached rod fraction enters Crumey's combined C∞ is not published, so it needs its own research before it is
  built.

### 6.3 How it applies everywhere, with one statistic and no special case

- **Day.** Weber regime, so the result is ≈ the camera meter, slightly brighter as C∞ keeps falling: a sunlit landscape
  at 0.134 against today's 0.117 (+0.2 stop).
- **Dusk.** At L_a ≈ 3 cd/m² the picture is 0.6 stop under the day picture, adapted within ~0.1 s.
- **Night.** Full moon is 2.2 stops under day; starlight 4.8 under, floored by the natural sky. Scotopic colour loss is
  a separate law.
- **Under water.** The 10–20× darker view (L_a 250–500) shows at 0.12, which is 0.1–0.2 stop under the sunlit view and
  **+3.7 to +4.3 stops brighter than today's near-black navy**. It adapts in about half a second going down and
  ~0.2 s coming up. Deeper water darkens by the law: about −0.6 stop at 3 cd/m², −3.8 stops at 10⁻³ cd/m².
- **Inside a cave.** The cave mouth (1 cd/m²) is −0.8 stop; a deep cave (10⁻³) is −3.8 stops; with no light it is black
  because nothing is lit. The minutes-long dark adaptation comes with the pigment step.
- **Known price of luminance metering.** High-key views come out darker (a snow field 1.8 stops under today) and low-key
  views brighter. Frostbite names this ("10 % grey or 90 % grey … the same colour").
  - The alternative is the **incident** form: adapt to the light the eye stands in, L_A = 0.2·E/π, as in
    Hunt/Pattanaik's G = white/5 or an incident meter with C = 250. It keeps snow white.
  - But it needs the illuminance at the eye in every medium: the sun through the air, the water's attenuation at the
    eye's depth, and a cave's occlusion. That means per-medium code, or an albedo-divided G-buffer meter from the
    deferred pass.
  - **Owner's choice.** The literal words "the light it stands in" fit the incident form; "one law, no special cases"
    fits the image log-average.

### 6.4 Implementation shape (not built; for the design)

1. **Our own small pass, not Bevy's AE.** A compute reduction of `ln(L_true + L_n)` over the reconstructed HDR picture.
   It gives an exact mean with no bins, at the frame size or a mip; Durand & Dorsey used 64² or 128².
   - The steady law in the shader: C∞ is a few flops, and the coefficients come from `eye_law.rs`, as `star_law.wesl`
     already does for R.
   - The exact filter is kept in one storage float. A one-frame-late readback gives the CPU the live gain for the stars
     and `sky_cd_m2_per_value`.
2. **A pre-exposure, not only a post-exposure.**
   - The camera's `Exposure.ev100 = 9.7 − EC(t − 1 frame)` keeps the Rgba16Float picture in range at night. The sun
     keeps `sun_lux` from the reference exposure; it is already set only at spawn.
   - **The reconstruction's history and the clouds' temporal accumulation must be rescaled** by
     `gain_now / gain_prev`. FSR 2.2's "pre-exposure" input does this [unverified from memory]; our reconstruction has
     no such term today (grep: none).
   - A finer post part in `color_grading.exposure` is optional.
3. **The star sprites must be judged again.** They were "measured under the default exposure" and do not take the
   exposure. Two options:
   - keep them out of the gain (today's absolute look), or
   - move them to true illuminance. At night a star's pixel is ~8 × 10⁻³ cd/m² for a 1 × 10⁻⁸ lx star at a 3.75′
     pixel, which shows at ~0.4 under the night adaptation.

   Exclude them from the meter either way.
4. **Gates and captures.**
   - Still captures start at the steady state: initialise the filter to the target at the first frame and on a
     teleport or `ToolReset`.
   - The frozen references change by scene (−2 to +1.5 stops in daylight) and re-freeze only on the owner's look (B71).
   - B27's flight legs will see adaptation ramps as global brightness changes. The rule needs to read adapted pairs or
     exempt the exposure ramp.
5. **Measure first.** Read the log-average L_a of each frozen stand's HDR picture, headless, to confirm the "+0.2 stop
   in daylight" estimate before building. Every daylight number above assumes L_a ≈ 2 000–20 000 cd/m² and a Sun-like
   star at 1 AU. For another star, E_true comes from `star_lux`.

### 6.5 Open questions for the owner

1. **Statistic:** the image log-average (one law; high-key views darken), or the incident light at the eye (snow stays
   white; per-medium illuminance)?
2. **Night darkness:** Crumey/Blackwell (the repository's law; starlight −4.8 stops), or Ferwerda's rod TVI (−7.9)?
3. **The rods' minutes-long dark adaptation (pigment):** now, or a registered second step?
4. **The display constant:** d₀ = 0.104 (ISO meter, keeps today's daylight within ~±0.3 stop), or Ward/Ferwerda's
   L_da = L_dmax/2 (the log-average at ~0.5 of white, ~+2 stops brighter than today in daylight)?

---

## 7. Sources

| Source | URL | Status |
|---|---|---|
| Reinhard, Stark, Shirley, Ferwerda 2002 (tech report UUCS-02-001; SIGGRAPH 2002) | https://www.cs.utah.edu/docs/techreports/2002/pdf/UUCS-02-001.pdf | [src] |
| Pattanaik, Tumblin, Yee, Greenberg 2000, SIGGRAPH 2000 pp. 47–53 | https://www.cs.ucf.edu/~sumant/publications/sig00.pdf | [src]; equations rebuilt from a garbled text layer |
| Durand & Dorsey 2000, "Interactive tone mapping", EGWR 2000 | https://people.csail.mit.edu/fredo/PUBLI/EGWR2000/durandInteractiveTM.pdf | [src] |
| Krawczyk 2007 PhD thesis "Perception-inspired tone mapping" (restates Krawczyk, Myszkowski, Seidel 2005, SCCG) | https://people.mpi-inf.mpg.de/alumni/d4/2014/krawczyk/phd/krawczyk07phd_final.pdf | [src, thesis] |
| Krawczyk, Myszkowski, Seidel 2005, SCCG paper | https://resources.mpi-inf.mpg.de/hdr/peffects/krawczyk05sccg.pdf | HTTP 403, not read |
| Ferwerda, Pattanaik, Shirley, Greenberg 1996, SIGGRAPH 96 pp. 249–258 | https://en-cg-web.coecis.cornell.edu/pubs/1996/FPSG96.pdf | connection refused; [restated] via Durand & Dorsey 2000 |
| Ward 1994, Graphics Gems IV pp. 415–421 | transcription: https://c0de517e.com/EXTERNAL/ompf2/9490ae53700b3ddec092022bf21f5c4dc46bad7ed53906ecbfadd0c981268492.htm | [unverified constants] |
| Lagarde & de Rousiers 2014, "Moving Frostbite to PBR" v3.2 | https://seblagarde.files.wordpress.com/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf | [src] |
| ISO 2720:1974 and ISO 12232 constants (Wikipedia "Light meter", "Film speed") | https://en.wikipedia.org/wiki/Light_meter | [restated] |
| Crumey 2014 (MNRAS 442, 2600), Blackwell 1946 (JOSA 36, 624), Falchi et al. 2016 | via the repository: `crates/client/src/eye_law.rs`, `crates/client-harness/src/eye.rs` | [src code] |
| Bevy 0.20.1 auto exposure | `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/bevy_post_process-0.20.1/src/auto_exposure/` | [src] |
| Bevy 0.20.1 exposure, tone mapping and HDR format | `bevy_camera-0.20.1/src/camera.rs:220–285`; `bevy_core_pipeline-0.20.1/src/tonemapping.wesl:369,399`; `bevy_render-0.20.1/src/view/mod.rs:990` | [src] |

Not read at source:

- Hunt 1995 (*The Reproduction of Colour*): σ(Y) is via Krawczyk eq. 4.7; F_L is via Pattanaik eqs 4–5.
- Hood & Finkelstein 1986 (via Pattanaik).
- Adelson 1982 and Hayhoe et al. 1987 (via Durand & Dorsey).
- CIECAM02's L_A = 20 % of white convention [unverified].
- FSR 2.2's pre-exposure input [unverified].
