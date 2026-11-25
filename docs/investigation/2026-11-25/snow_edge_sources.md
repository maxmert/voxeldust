# The snow line's edge — sources (ruling B278 item 2, ruled by B279; 2026-11-25)

The drawn snow line was one height a latitude (the summer's freezing line), so a range showed a level, straight lower edge from
afar; the owner: "Make sure that we don't have the strait line of snow - it should look very believable". Read-only research.
Marks: [S] read in the source, [2] second-hand, [A] an inference or arithmetic.

## 1. The slope's own sunlight moves its line (adopted, B279)

- Giesen & Oerlemans 2012, The Cryosphere 6, 1463 [S]: the melt energy `Q = (1−α)·τ·S_in,TOA + ψ`, `ψ = ψ_min + c·T_a` (T_a ≥
  T_tip); "set1" τ 0.50, c 10.0 W m⁻² K⁻¹ ("generally gave good results for the AWS locations"; mid-latitude sites 8.4–12, "set2"
  c = 30), ψ_min −25 W m⁻², T_tip +1 °C; Table 1 Γ 0.0065 K/m, fresh snow albedo 0.69–0.90, firn 0.55.
- The shift [A, exact]: at Q = 0 an absorbed ΔS moves the zero-melt temperature by `(1−α)τΔS/c`, so the line by
  `Δz = (1−α)·τ·ΔS/(c·Γ)`.
- Cross-check, Oerlemans & Hoogendoorn 1989, J. Glaciol. 35(121) [S]: "a 1 K temperature change leads to a change in equilibrium-line
  altitude of 130 m"; albedo +0.1 → −228 m (~10 m per W m⁻² absorbed, within 1.5× of the form above); on 20° slopes "the balance
  gradient is much larger on the southerly slope… twice the value obtained for a northerly slope".
- Hock 1999, J. Glaciol. 45(149) [S]: the summer's potential direct radiation at Storglaciären "< 50 W m⁻² on a north-exposed slope
  to > 250 W m⁻² on a south-exposed slope" (clear-sky transmissivity 0.75, solar constant 1368 W m⁻²).
- Readings, Evans & Cox 2005, J. Glaciol. 51(174), 66 084 glaciers [S]: "Local altitude differences between north- and south-facing
  glaciers are commonly 70–320 m" (the Alps ~206 m; Tien Shan–Pamir 122 m under 10° of slope, 282 m at 10–30°, 408 m over 30°);
  the asymmetry peaks near 36° of latitude and grows in sunnier climates; east–west mostly under ±50 m.
- Predicted [A, the April–September mean top-of-atmosphere flux on the slope's plane]: at 45° of latitude a 20° slope's north face
  130–330 m under its south face, a 45° slope's 280–710 m (the low end: α 0.7 and only the direct ~60 % of τ facing-dependent —
  THE OWNER'S CHOICE, B279; the high end: α 0.55 and all of τ).

**The law as ruled (B279):** `z_line(x) = z_freeze(φ) − (1−α)·τ_b·[S̄(n̂, φ) − S̄(flat, φ)] / (c·Γ)`, α 0.7, c 10 W m⁻² K⁻¹, τ_b the
direct beam's share of τ 0.5, S̄ the melt season's mean daily top-of-atmosphere flux on the facet (closed form from the sun's
declination over the season, Garnier & Ohmura 1968 / Swift 1976 [2]), Γ the climate's own lapse rate. Flat ground keeps the climate's
line exactly.

## 2. The partial band (Helbig et al. 2015, HESS 19, 1339) [S]

Eq. 2 `σ_HS = HS^0.549 · μ^0.309 · exp[−(ξ/L)²]` (ξ the terrain's correlation length, L the domain's size; fitted on L 50 m – 3 km);
eq. 7 `fSCA = tanh(1.30·HS/σ_HS0)` — σ_HS0 the depth's spread at THE WINTER'S PEAK (uniform melt assumed). Liston 2004's CVs [2]:
mid-latitude treeless mountains 0.85, mountain forest 0.60. The depth over the local line grows at about 0.35 m of snow a 100 m
[A: 90 melt days, 430 kg m⁻³]: a far pixel half covered ~130 m over its line, 90 % ~360 m; a near pixel (L under ξ) nearly all or
nothing — its raggedness from each facet's own line.

## 3. Wind and curvature (left out, B279)

Liston & Elder 2006 (after Liston & Sturm 1998) [S]: `W_w = 1 + γ_s·Ω_s + γ_c·Ω_c` (γ 0.5 each), its Ω terms scaled to ±0.5 over
the simulation domain (a per-domain scaling) and a wind weighting, not snow; Winstral 2002's Sx [2] a ray search with a site
regression; Grünewald et al. 2013 [S]: depth on elevation, slope, northing and Sx — coefficients varied between catchments, one
global model explained 23 %. No per-point law with portable constants; SnowSlide's own down-slope deposit is the lawful road (a
bench), with the weather step.

## Sources

Evans & Cox 2005 https://www.cambridge.org/core/product/5D2ED8339D5855F73DA9AF15CA7F653C/core-reader · Hock 1999
https://www.cambridge.org/core/product/2013F2D6B911401D67EA84728AF93629/core-reader · Giesen & Oerlemans 2012
https://tc.copernicus.org/articles/6/1463/2012/tc-6-1463-2012.pdf · Oerlemans & Hoogendoorn 1989
https://www.cambridge.org/core/services/aop-cambridge-core/content/view/DF13AB77EE8B1410718BEEADE51F868E/S0022143000009333a.pdf ·
Helbig et al. 2015 https://hess.copernicus.org/articles/19/1339/2015/hess-19-1339-2015.pdf · Liston & Elder 2006
https://research.fs.usda.gov/download/treesearch/26813.pdf · Sexstone et al. 2016
https://tc.copernicus.org/preprints/tc-2016-188/tc-2016-188.pdf · Grünewald et al. 2013 https://hess.copernicus.org/articles/17/3005/2013/
