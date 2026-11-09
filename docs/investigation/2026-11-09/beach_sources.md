# The beach line's sources: where a wave-built beach forms, how high and wide, and its grain

Read-only literature pass, 2026-11-09, for the beach line beside the wet bands (`wetness_sources.md` in this folder). Each
item gives the published form, its constants and units, the data it was fitted on, the citation, how it was read, and a
verdict on whether it reads only what the game holds: per 8 km node the rain, temperature, rock province, soil depth, sea
level and the climate record's 10 m wind per season; per 16 m cell near a coast the heights, slope, sea cells, river channels
with their discharge, and lakes. The client draws the sea's waves as Pierson & Moskowitz's fully developed sea under the
season's wind (`crates/client/src/waves.rs`: α = 0.0081, ω_p = 0.855·g/U₁₀). The swash wet band (Stockdon et al. 2006) and
the capillary band (Lane & Washburn 1946) are `wetness_sources.md` §5a–5b and are cited, not repeated. "Read at source"
means the primary text was read; "secondary" means a later paper quoting it. Results marked **(our derivation)**, **(our
reading)** or **(computed)** were worked out here; they are not published laws. Worked numbers use g = 9.81 m/s², quartz
grains (ρ_s/ρ = 2.65) and water of ν = 1.0·10⁻⁶ m²/s.

---

## 1. The berm's height and position over the still water

### 1a. Takeda & Sunamura 1982

**Citation.** Takeda, I. & Sunamura, T. (1982). Formation and height of berms. *Trans. Japanese Geomorphological Union*
3(2), 145–157 (Japanese, English abstract; no DOI). **Read.** Not read; no online copy found. Secondary: Okazaki & Sunamura
1994 (item 1b) §I and §V.2.

**The form, as quoted:** **B_h = 0.125·(g·T²)^(3/8)·H_b^(5/8)**, with B_h (m) the crest's height above the still water level,
H_b (m) the initial breaker height and T (s) the period. The asked form is confirmed.
- Okazaki & Sunamura note three limits: the height was found independent of the grain (against Bagnold 1940); the field test
  used significant waves, which they call "unsuitable" (the runup's ratio to H_s falls on gentle slopes); the tide was ignored.
- (gT²)^(3/8)·H_b^(5/8) is the scale they later show to be a HORIZONTAL length (runup ÷ tanβ, their eq. 6b).
- Computed: H_b = 1 m, T = 8 s gives 1.40 m.

**Verdict: reads waves and g only; superseded by 1b, which adds the grain and the tide reference.**

### 1b. Okazaki & Sunamura 1994: the berm's position and height

**Citation.** Okazaki, S. & Sunamura, T. (1994). Quantitative predictions for the position and height of berms. *Geogr.
Rev. Japan Ser. B* 67(2), 101–116. doi:10.4157/grj1984b.67.101. **Read.** At source (the J-STAGE PDF, every page).

**The roughness and permeability factor** (eqs. 2–4): D\* = [g·(ρ_s/ρ − 1)/ν²]^(1/3)·D (D in m); **φ = exp(−0.04·D\*^0.55)**,
fitted to Savage 1959's runup on permeable 1/30–1/4 slopes of 0.2–10 mm grains. Computed: D = 0.3 / 2 / 10 mm gives
φ = 0.885 / 0.707 / 0.432.

**The runup it starts from** (Hunt 1959, *J. Waterways Harbors Div.* 85, 123–152, doi:10.1061/JWHEAU.0000129; not read):
R = 1.016·(H₀L₀)^½·φ·tanβ (eq. 1). With Komar & Gaughan's breaker (item 3c) and L₀ = gT²/2π this is
R = 0.731·(gT²)^(3/8)·H_b^(5/8)·φ·tanβ (eq. 6a), so R/tanβ is a horizontal length free of the slope (eq. 6b).

**The berm's position X** (shoreline to crest, horizontal).
- Laboratory: X = 0.605·(gT²)^(3/8)·H_b^(5/8)·φ for collapsing-related berms (eq. 7), 0.305 for surging-related ones (eq. 8).
- Field: **X_L = 1.14·(gT²)^(3/8)·H_b^(5/8)·φ**, from the high-water shoreline (eq. 13).

**The berm's height.** Sunamura's face slope (item 2a) in Hunt's runup gives R_L = 0.0877·(gT²)^(5/8)·H_b^(1/8)·D^(1/4)·φ
(eq. 10); the height is taken as proportional to it.
- Laboratory: B_h = 0.117·(gT²)^(5/8)·H_b^(1/8)·D^(1/4)·φ for collapsing berms (eq. 11), 0.067 for surging ones (eq. 12).
- **Field: B_h′ = 0.134·(gT²)^(5/8)·H_b^(1/8)·D^(1/4)·φ above the high water** (eq. 14), 1.53 times R_L.
- Lengths in m, T in s; dimensionally consistent (m^(5/8+1/8+1/4) = m).

**Data.**
- *Laboratory:* a 12 m × 0.2 m × 0.4 m flume, 1/10 initial slope; D = 0.22, 0.69, 1.3, 2.4, 5.2 mm; T = 1.8–2.8 s;
  H_b = 5.2–9.9 cm, monochromatic; plus Takeda & Sunamura's and Yokotsuka's (1985) berms.
- *Prototype:* the CERC tank, 1956–57 and 1962 (D = 0.40 mm, T = 11.3 and 16 s, H_b = 1.77–3.05 m), and Kajima et al. 1982
  (D = 0.47 mm, T = 9 s, H₀ = 0.95 m): no scale effect for collapsing berms.
- *Field:* Ajiga-ura Beach, Ibaraki, on the Pacific: D = 0.34 mm (φ = 0.88), eleven berms in 1976–1989, each grown over
  about three weeks. The waves are the **MEAN wave** (H̄, T̄) averaged over the growth, with H_b from Komar & Gaughan; the
  reference level is the mean high water of spring tides. "Considerable scatter": the field X is 1.9 times the laboratory's,
  the height only 1.15 times ("approximately controlled by mean waves").

**A check (our derivation).** In the field, B_h′/X_L = 0.1175·(gT²)^(1/4)·D^(1/4)/H_b^(1/2): Sunamura's field face slope within
2 %. The crest sits on the beach face's own line.

**Worked (computed).** Mean waves from the client's sea (item 3a), sand of 0.3 mm:

| U₁₀ | H̄ / T̄ | H_b | B_h′ over high water | X_L inland of the high-water line |
|---:|---:|---:|---:|---:|
| 7 m/s | 0.69 m / 3.7 s | 0.77 m | 0.33 m | 5.4 m |
| 10 m/s | 1.41 m / 5.3 s | 1.58 m | 0.56 m | 11.1 m |
| Ajiga-ura-like: H_b 1 m, T 8 s | — | 1 m | 0.88 m | 11.3 m |

**16 m cell.** The berm is 0.3–1 m high and its crest 5–30 m inland of the high water: the face is a sub-cell to two-cell band,
drawn from the still level to the crest's height, its width that height over the GROUND's slope.
**Verdict: reads the waves, the grain, g, the grain's and the fluid's density and the viscosity.** Named Earth calibrations: φ
(Savage 1959), 0.134 and 1.14 (the Ajiga-ura berms). Gravel berms rest on laboratory data to 5.2 mm.

### 1c. Older forms (quoted by Okazaki & Sunamura §I; not read)

Bagnold 1940 (*J. ICE* 15, 27–52, doi:10.1680/ijoti.1940.14279): B_h = α·H_L, α by the grain. Bascom 1953: B_h = 1.3·K_r·H₀
(K_r the refraction coefficient). Rector 1954: B_h = 0.18·(H₀L₀)^½. Sunamura 1975: B_h = 0.09·H₀^(3/10)·L₀^(7/10).
Larson 1988 (prototype tanks): B_h = 1.47·H₀·(tanβ/(H₀/L₀)^½)^0.79. **Verdict: wave-only; superseded by 1b.**

### 1d. The berm as the runup, and the beach's landward end

1b builds the berm as a multiple of the runup. Stockdon's R₂ (`wetness_sources.md` §5a, H_s, T_p, β_f) at U₁₀ = 7 m/s on
0.3 mm sand is 0.44 m against the mean waves' B_h′ = 0.33 m (computed): the 2 % swash overtops the crest, where the building
swash ends most of the time. The beach's landward end is the reach of storm water: Ruggiero, Komar, McDougal, Marra & Beach 2001
(*J. Coastal Res.* 17(2), 407–419; abstract and later citations only) compare tide + runup with the measured toe of the
foredunes or sea cliffs behind Oregon beaches.

---

## 2. The beach face's slope by grain and waves

### 2a. Sunamura 1984

**Citation.** Sunamura, T. (1984). Quantitative predictions of beach-face slopes. *GSA Bull.* 95(2), 242–245.
doi:10.1130/0016-7606(1984)95<242:QPOBS>2.0.CO;2.

**Read.** Not read (closed). Secondary: Okazaki & Sunamura 1994 eq. 9 and Fig. 4 (the same author), and Komar & McDougal 1994
(*J. Coastal Res.* 10(1), 59–69, at source) eq. 15, "based on a compilation of measurements from many field studies". Not read:
the laboratory form, the data's range of D and H_b, and whether the compilation's H_b is significant or mean.

**The field form.** **tanβ_f = 0.12·(H_b/(g^½·D^½·T))^(−½) = 0.12·(gT²)^(1/4)·D^(1/4)/H_b^(1/2)**, the face's slope at the
still water line. The asked form is confirmed. Okazaki & Sunamura's laboratory berm faces follow its trend.

**Against the Earth-wide data** (computed; Bujan's columns are item 2c):

| D | H_b 1 m, T 8 s | H_b 2 m, T 10 s | Bujan p50 / p90 (that D class) |
|---:|---:|---:|---:|
| 0.2 mm | 0.071 | 0.056 | 0.035 / 0.083 |
| 0.4 mm | 0.085 | 0.067 | 0.074 / 0.139 |
| 0.75 mm | 0.099 | 0.079 | 0.115 / 0.166 |
| 3 mm | 0.141 | 0.111 | 0.116 / 0.177 |
| 20 mm | 0.226 | 0.179 | 0.160 / 0.230 |
| 100 mm | 0.338 | 0.267 | 0.187 / 0.340 |

**Verdict: reads H_b, T, D and g, plus one Earth calibration (0.12, a field compilation).** For gravel it reaches the top of
Earth's spread, and it is extrapolated for cobbles.

### 2b. Bascom 1951

Bascom, W. N. (1951). The relationship between sand size and beach-face slope. *Trans. AGU* 32(6), 866–874.
doi:10.1029/TR032i006p00866. **Not read.** Secondary (Woodruff et al. 2021 §1), its five tenets for sandy beaches: fine sand
faces are flatter than coarse; the material is well sorted; sorted by position (coarsest at the plunge point, then the berm,
the intertidal zone, the dune, finest offshore); gentle waves build and steepen the face, steep waves cut it back and flatten
it; exposure sorts the material along the coast. **Verdict: qualitative.**

### 2c. Bujan, Cox & Masselink 2019: the Earth-wide compilation

**Citation.** Bujan, N., Cox, R. & Masselink, G. (2019). From fine sand to boulders: examining the relationship between
beach-face slope and sediment size. *Marine Geology* 417, 106012. doi:10.1016/j.margeo.2019.106012. Dataset:
doi:10.5281/zenodo.3241984 (CC BY 4.0).

**Read.** The paper not read (closed). The dataset read: 2 144 pairs of median clast size and beach-face slope from 78
publications, typed beach or boulder ridge. The paper's findings, secondary, via Woodruff et al. 2021 (*Marine Geology* 438,
106527, doi:10.1016/j.margeo.2021.106527, at source): the slope rises with bulk D50 below 1 mm, with an upper limit of about
0.2; above about 1 mm the correlation is poor, with a plateau of 0.1–0.2 (mixed sand-and-gravel beaches follow their SAND mode
once sand is over about 25 % of the mix); pure gravel steepens.

**(our reading)** Slope tanβ by D class, beaches only:

| D (mm) | n | p10 | p50 | p90 |
|---|---:|---:|---:|---:|
| 0.0625–0.125 | 14 | 0.012 | 0.023 | 0.061 |
| 0.125–0.25 | 393 | 0.015 | 0.035 | 0.083 |
| 0.25–0.5 | 815 | 0.026 | 0.074 | 0.139 |
| 0.5–1 | 354 | 0.070 | 0.115 | 0.166 |
| 1–2 | 117 | 0.075 | 0.107 | 0.151 |
| 2–8 | 141 | 0.08 | 0.12–0.14 | 0.18–0.22 |
| 8–64 | 170 | 0.09–0.14 | 0.14–0.19 | 0.22–0.30 |
| 64–512 | 58 | 0.14 | 0.16–0.19 | 0.23–0.34 |

**(our fit)** For sand of 0.0625–1 mm, tanβ = 0.058·ln(D/1 mm) + 0.140 (n = 1 576); not used as a law. **No beach finer than
very fine sand** appears: 14 pairs under 0.125 mm, none under 0.0625 mm.
**Verdict: the data hold no waves, so they are a reading to check item 2a against, not a law.**

**16 m cell (items 2a–2c).** The face is 1–20 m wide, below the cell. What the 16 m ground can test is its own slope s across
the band against tanβ_f(D, H_b, T). Where s ≤ tanβ_f, the waves can build the beach on the ground as it stands. Where
s > tanβ_f, the beach must be built out as a wedge whose volume grows with the square of the depth it fills: that needs a
sediment budget the game does not hold **(our derivation)**.

---

## 3. The deep-water waves from the wind, and the breaker

### 3a. Pierson & Moskowitz 1964: the fully developed sea

**Citation.** Pierson, W. J. & Moskowitz, L. (1964). A proposed spectral form for fully developed wind seas based on the
similarity theory of S. A. Kitaigorodskii. *JGR* 69(24), 5181–5190. doi:10.1029/JZ069i024p05181. **Read.** Secondary:
Stewart, *Introduction to Physical Oceanography* §16.4 (LibreTexts), and the game's `waves.rs`.

**The form.** S(ω) = α·g²·ω⁻⁵·exp[−β·(ω₀/ω)⁴], α = 8.1·10⁻³, β = 0.74, ω₀ = g/U₁₉.₅. The peak ω_p = 0.877·g/U₁₉.₅; the height
H_1/3 = 0.21·U₁₉.₅²/g ≈ 0.22·U₁₀²/g, with U₁₉.₅ ≈ 1.026·U₁₀ (C_D = 1.3·10⁻³). Full development takes about 10⁴ wave periods
and about 5 000 wavelengths of fetch (Stewart).

**The client (our check of `sea_sigma_m`).** ω_p = 0.855·g/U₁₀ (= 0.877/1.026), α = 0.0081: **H_s = 0.220·U₁₀²/g,
T_p = 7.35·U₁₀/g**. Computed: U₁₀ = 4 / 7 / 10 / 15 m/s gives H_s = 0.36 / 1.10 / 2.24 / 5.05 m and T_p = 3.0 / 5.2 / 7.5 /
11.2 s. **Mean waves (our derivation from the PM spectrum and the Rayleigh law):** H̄ = 0.627·H_s, T_m01 = 0.772·T_p,
T_m02 = 0.711·T_p.

### 3b. Fetch-limited growth: JONSWAP, Kahma & Calkoen, Young & Verhagen

**Citations.** Hasselmann, K. et al. (1973), JONSWAP, *Dtsch. Hydrogr. Z.* Suppl. A 8(12) (not read). Kahma, K. K. & Calkoen,
C. J. (1992), Reconciling discrepancies in the observed growth of wind-generated waves, *J. Phys. Oceanogr.* 22, 1389–1405,
doi:10.1175/1520-0485(1992)022<1389:RDITOG>2.0.CO;2 (not read). Young, I. R. & Verhagen, L. A. (1996), Fetch limited spectral
evolution in finite depth water, *Coastal Engineering 1996* (Proc. 25th ICCE) ch. 41, 516–526, doi:10.1061/9780784402429.041
(at source).

**The variables.** ε = g²E/U₁₀⁴, ν = f_p·U₁₀/g, χ = gX/U₁₀², δ = gd/U₁₀² (E the variance, X the fetch, d the depth,
H_s = 4√E, U₁₀ the wind at 10 m).

**The forms.**
- **JONSWAP** (Stewart; Young & Verhagen): ε = 1.6·10⁻⁷·χ; ω_p = 22·(g²/(U₁₀F))^(1/3); α = 0.076·(U₁₀²/(Fg))^0.22,
  γ = 3.3, σ = 0.07 / 0.09. So g·H_s/U₁₀² = 1.6·10⁻³·χ^½ and g·T_p/U₁₀ = 0.286·χ^(1/3).
- **Kahma & Calkoen**, as Young & Verhagen quote it: ν = 2.18·χ^(−0.27).
- **Young & Verhagen** (Lake George, 20 × 10 km, about 2 m deep, anemometers at 10 m):
  ε = 3.64·10⁻³·[tanh A₁·tanh(B₁/tanh A₁)]^1.74, A₁ = 0.493·δ^0.75, B₁ = 3.13·10⁻³·χ^0.57;
  ν = 0.133·[tanh A₂·tanh(B₂/tanh A₂)]^(−0.37), A₂ = 0.331·δ^1.01, B₂ = 5.215·10⁻⁴·χ^0.73.

**Young & Verhagen's deep-water limit (δ → ∞).** At small χ it returns JONSWAP's ε and Kahma & Calkoen's ν exactly (our check).
At large χ it reaches full development, H_s = 0.241·U₁₀²/g and T_p = 7.52·U₁₀/g, within 10 % of the client's sea. Computed:
U₁₀ = 7 m/s over X = 1 / 10 / 100 / 1 000 km gives H_s = 0.11 / 0.34 / 0.89 / 1.20 m and T_p = 1.4 / 2.6 / 4.5 / 5.4 s.

The lakes (B120) already use the CEM's u\*-forms (`../2026-10-19/lake_shore_laws_design.md` item 5).
**Verdict: every form reads U₁₀, g, and the fetch along the wind (a reading of the coast mask); the finite-depth form also reads
the depth.**

### 3c. The breaker height: Komar & Gaughan 1972

**Citation.** Komar, P. D. & Gaughan, M. K. (1972). Airy wave theory and breaker height prediction. *Proc. 13th ICCE*,
ch. 20, 405–418. doi:10.9753/icce.v13.20. **Read.** At source.

**The law.** Energy-flux conservation with Airy theory from deep water to breaking, with the breaking ratio γ_b = H_b/h_b,
gives H_b = γ_b^(1/5)·(4π)^(−2/5)·g^(1/5)·(T·H₀²)^(2/5) (eq. 6; the rearrangement is ours).
- The fit: **H_b = 0.39·g^(1/5)·(T·H₀²)^(2/5)** (eq. 7), equivalently H_b/H₀ = 0.56·(H₀/L₀)^(−1/5) (eq. 9; Okazaki &
  Sunamura write 0.563).
- 0.39 corresponds to γ_b = 1.42, against a measured 0.7–1.1: the fit corrects Airy theory's underestimate near breaking.
- H₀ is the unrefracted deep-water height of a monochromatic wave.

**Data.** Komar & Simmons's 1968 flume (2–6° slopes, no systematic slope dependence), Iversen 1951, Galvin 1969 and Munk's 1949
field data (Leica). The regression over all of them gives H_b = 0.383·g^(1/5)·(TH₀²)^(2/5) + 0.73 cm, r = 0.98.

**Verdict: reads H₀, T and g.** Okazaki & Sunamura feed it mean waves.

**16 m cell (item 3).** The waves at a coast cell come from its node's season wind through the client's own PM sea, so the
drawn beach and the drawn sea agree; where the upwind water is short (lakes, straits; the fetch from the coast mask), the
fetch-limited form. **Swell is absent:** a coast open to a large ocean receives long-period swell from distant storms (Earth's
8–14 s), while the local wind sea gives 3–7 s, so its berms and runup are low. A swell law is registered, not in the game.

---

## 4. Where beaches occur, and their grain

### 4a. Luijendijk et al. 2018: the share of sandy coast

**Citation.** Luijendijk, A., Hagenaars, G., Ranasinghe, R., Baart, F., Donchyts, G. & Aarninkhof, S. (2018). The state of the
world's beaches. *Sci. Rep.* 8, 6641. doi:10.1038/s41598-018-24630-6. **Read.** At source.

- **31 % of the 1.11 million km of ice-free shoreline is sandy** (OpenStreetMap 2016, 500 m transects). "Sandy" includes
  gravel, which the imagery cannot tell apart. Accuracy 96 % at 50+ validation sites; 5.2 % of transects undetermined.
- By latitude: most common at 20–40°, with maxima near 30° S and 25° N; under 20 % in the humid tropics, where mud and
  mangroves dominate "as a result of high temperatures and rainfall"; fewer beyond 50°; no relation with longitude. This
  matches Hayes 1967's inner-shelf sediments by climate (*Marine Geology* 5, 111–132, doi:10.1016/0025-3227(67)90074-6; not
  read).
- Africa 66 %, Europe 22 %; earlier estimates spread from 10 to 75 %.

**Verdict: a reading of Earth to bench against, not a law.**

### 4b. Hulskamp et al. 2023: mud, and what separates the coasts

**Citation.** Hulskamp, R., Luijendijk, A., van Maren, B., Moreno-Rodenas, A., Calkoen, F., Kras, E., Lhermitte, S. &
Aarninkhof, S. (2023). Global distribution and dynamics of muddy coasts. *Nat. Commun.* 14, 8259.
doi:10.1038/s41467-023-43819-6. **Read.** At source.

- **14 % of the ice-free coast is muddy** (91 400 km), 60 % of it between 25° N and 25° S; Asia receives about 70 % of the
  global suspended load.
- The correlates in its classifier's features: high, variable backshore relief means a rocky coast; low relief means a delta and
  its supply; mud where it is hot and wet; tidal flats "where the tidal range is large relative to the typical wave height".
- In 1 868 labelled 1.5 km transects the maximum elevation peaks at 5 m on muddy coasts and at 10 m on sandy ones, and spreads
  widest on rocky and vegetated ones; muddy coasts have the widest intertidal zones.

**Verdict: readings, not laws.**

### 4c. Cliffs and tides as readings

- **Cliffs:** Young, A. P. & Carilli, J. E. (2019). Global distribution of coastal cliffs. *ESPL* 44(6), 1309–1316.
  doi:10.1002/esp.4574. Abstract only: cliffs "likely exist" on about 52 % of the global shoreline, mapped from SRTM backshore
  elevations trained on Europe's mapped cliffs. The threshold was not read.
- **Tides:** Masselink, G. & Short, A. D. (1993), *J. Coastal Res.* 9(3), 785–800; secondary, via Bosboom & Stive, *Coastal
  Dynamics* §4.4.2. The relative tide range RTR = MSR/H_b (mean spring range over breaker height): below 3, wave-dominated
  beaches; above 15, close to a tidal flat. It applies only once tides are drawn.

### 4d. The grain from its source

- **River-fed.** The river's competence is already in the game: `vd_terrain::fine::l1::competence_m` (Shields 1936, θ_cr by
  Soulsby & Whitehouse 1997, as for the lake deltas, B122). A 2 m deep river at 1/1 000 carries 2.7 cm gravel; at 1/100 000,
  0.16 mm sand.
- **Source geology** (Woodruff et al. 2021, at source). On 18 New England beaches the grain "corresponds to adjacent surficial
  geology": glacio-fluvial deposits give sandy beaches, till gives gravel-dominated ones; bimodal (0.25–1 mm sand, 10–64 mm
  gravel), with few grains of 1–10 mm.
- **Cliff-fed grain by rock kind:** no published law found.
- **The fine end:** item 2c holds no wave-built beach under 0.0625 mm (silt leaves in suspension; mud coasts are 4b's). A reading.

**Verdict: the river's grain is a law the game holds; the cliff's grain is not.**

---

## 5. The tide's range as a term in the wet band

**Read.** Derived here **(our derivation)** from Newton's degree-2 tide-generating potential, the textbook form (e.g. Pugh &
Woodworth 2014, *Sea-Level Science*, ch. 3; not read). The contrast with real tides is secondary (Wikipedia, "Theory of tides";
the UW OCEAN 420 notes).

**The equilibrium tide.** ζ_eq = Φ₂/g = (m/M)·(a⁴/d³)·(3·cos²ψ − 1)/2, with m the moon's mass, M the planet's, a the planet's
radius, d the moon's distance, ψ the angle from the sub-moon point, and g = GM/a².
- **The range, sub-moon high to the low 90° away: (3/2)·(m/M)·(a⁴/d³).**
- The semidiurnal amplitude at latitude φ, with the moon in the equator's plane: (3/4)·(m/M)·(a⁴/d³)·cos²φ.
- Earth, computed: the Moon gives 0.357 m, a range of 0.54 m and 0.27 m semidiurnal at the equator; the Sun 0.164 m, a range
  of 0.25 m (0.46 of the Moon's); the spring range 0.78 m. The solid body's own tide lowers the ocean's range against the ground
  by 1 + k₂ − h₂, Earth's Love numbers (not read here).

**Real coasts differ.** The equilibrium theory gives "less than half a meter" while the dynamic theory "explains why tides are up
to 15 meters": friction, resonance, the basins' natural periods and the continents (Laplace's dynamic theory, with amphidromic
points of near-zero range). A coast's range is the ocean's dynamic response, a solve of Laplace's tidal equations over the
body's ocean, not the equilibrium value. Okazaki & Sunamura measure the berm above the mean high water of spring tides (1b);
Ruggiero et al. 2001 add the tide to the runup (1d).

**16 m cell.** The wet band's base swings by ±ζ and the beach's top rises by the high water. The equilibrium ζ is a closed form
from the tick and the told orbit (T3); for a body with Earth's ratios it is 0.27 m semidiurnal.
**Verdict: the equilibrium tide reads only told words (the masses, the radius, the distance); a coast's real range is not
computable without a dynamic tide solve.**

---

## Recommendation: the lawful chain from the coast's wind and slope to the beach cells

For each coast cell, sea or lake, and each season:

1. **Waves.** U = the node's 10 m wind for the season. Open sea: the client's PM, H_s = 0.220·U²/g and T_p = 7.35·U/g, so the
   drawn beach agrees with the drawn sea. Short upwind water (lakes, straits; the fetch from the coast mask along the wind):
   Young & Verhagen's deep-water curves or the lakes' CEM forms, chosen once. Mean waves: H̄ = 0.627·H_s, T̄ = 0.711·T_p.
2. **Breaker.** H_b = 0.39·g^(1/5)·(T·H₀²)^(2/5) (Komar & Gaughan): mean waves for the berm, significant waves for the runup and
   the face slope, as each law's data were measured.
3. **Grain D.** Where a river mouth reaches the cell, the river's competence grain (`competence_m`, as the deltas); elsewhere the
   cell's loose material where the point laws (S1–S7) say soil or alluvium. Bare rock gives no grain, so no beach.
   D < 0.0625 mm gives no wave-built beach (mud, registered). **The drawn grain: sand where D < 2 mm, gravel or shingle where
   D ≥ 2 mm** (Wentworth's classes).
4. **The face slope.** tanβ_f = 0.12·(gT_p²)^(1/4)·D^(1/4)/H_b^(1/2) (Sunamura 1984), under the season of the strongest wind:
   storm waves cut the face back and flatten it (Bascom's tenet 4), so the test reads the year's flattest face.
5. **Where.** A beach stands where the cell has grain (step 3) AND the 16 m ground's slope from the still level up to the
   beach's top (step 7) is ≤ tanβ_f. A steeper coast keeps rock or soil to the water.
6. **Wet swash sand.** From the still level (minus the tide's low water, once drawn) up to the current season's R₂ (Stockdon,
   with H_s, T_p, β_f); its width is R₂ over the ground's slope. At U₁₀ = 7 m/s, R₂ = 0.44 m gives 44 m (about three cells) on
   ground of 0.01 and 9 m (a detail-map band) at 0.05.
7. **Dry sand.** From the current season's R₂ up to the beach's top: the strongest season's R₂ plus the tide's high water once
   drawn, the reach of storm water (1d). Inside that band Okazaki & Sunamura's field berm marks the face's top for the shape and
   cross-checks the band: B_h′ = 0.134·(gT̄²)^(5/8)·H_b^(1/8)·D^(1/4)·φ over the high water, X_L = 1.14·(gT̄²)^(3/8)·H_b^(5/8)·φ
   inland of the high-water line, φ = exp(−0.04·D\*^0.55).
8. **Above the beach's top** the cell keeps the point laws' soil or rock.
9. **The bench.** The share of coast drawn as beach on the home planet and two other bodies against Earth's 31 % sand and gravel
   and 14 % mud (readings, never targets); side views at a plain coast, a mountain coast and a river mouth.

**The named Earth calibrations:**

| Constant | Value | Source |
|---|---|---|
| Face slope | 0.12 | Sunamura 1984, field compilation |
| Berm height / position | 0.134 / 1.14 | Okazaki & Sunamura 1994, Ajiga-ura (0.34 mm, mean waves) |
| Permeability factor φ | 0.04, 0.55 | Savage 1959's permeable runup, via Okazaki & Sunamura |
| Breaker | 0.39 | Komar & Gaughan 1972, flumes + Munk 1949 |
| Runup | Stockdon 2006's five | `wetness_sources.md` §5a |
| Sea spectrum | α 0.0081, ω_p 0.855·g/U₁₀ | Pierson & Moskowitz 1964, the North Atlantic (in the client already) |
| Fetch growth | Young & Verhagen 1996 | Lake George; JONSWAP North Sea; Kahma & Calkoen |
| Beach grain floor | 0.0625 mm | a reading of Bujan et al. 2019's data |

H̄/H_s = 0.627 and T̄/T_p = 0.711 follow from the Rayleigh law and the PM spectrum; they are not calibrations.

**Registered, not in the chain:** Takeda & Sunamura 1982 (no grain, significant waves, no tide); Bujan's p90 as a slope bound
(a reading only); swell (only the local wind sea is drawn, so open-ocean berms are low); storms (the climate's seasonal means
understate the backshore; the live storm list, B147, is its law-bearing source); pocket beaches (wedges against steep rock need
a supply budget, with cliff retreat by wave power, Huppert et al. 2020, cited by the lake design); mud coasts and tidal flats (a
mud supply and the dynamic tide); the cliff-fed grain by rock kind.

---

## What could not be read at source

Via Okazaki & Sunamura 1994: Takeda & Sunamura 1982, Bagnold 1940, Bascom 1953, Rector 1954, Sunamura 1975, Larson 1988, Hunt
1959, and Sunamura 1984 (with Komar & McDougal 1994 eq. 15). Via the Zenodo dataset and Woodruff et al. 2021: Bujan et al. 2019
and Bascom 1951. Via Stewart §16.4, `waves.rs` and Young & Verhagen 1996: Pierson & Moskowitz 1964, Hasselmann et al. 1973,
Kahma & Calkoen 1992. Abstracts only: Young & Carilli 2019, Ruggiero et al. 2001. Masselink & Short 1993 via Bosboom & Stive
§4.4.2; Hayes 1967 via Luijendijk 2018 and Hulskamp 2023. The equilibrium tide: derived here, the real ranges secondary.
