# Grass by law — sources (2026-11-29; for `grass_by_law_design.md`)

Tags: [S] read in the source itself (a local text extraction or the code); [S-f] read on the source's own page through a fetch
summary; [2] quoted by another source; [N] memory; [A] arithmetic on [S] values. Text extractions in the session's scratch
`papers/grass/` (py2006, dupont2010, jolly2005, sala1988, clark2011_jules, winslow2003, everson2021, qld_rj16126, correll2003,
embrapa_stargrass, `ctsm_CNVegStructUpdateMod.F90.txt`, `surfex_veg_height.txt`, `lpjml_pft_master.cjson.txt`,
`lpjml_phenology_gsi.c.txt`, `lpjguess_grass_extract.txt`, `collatz1998_abstract.txt`). No third-party code was run.

## 1. Grass height
- **CTSM/CLM** `CNVegStructUpdateMod.F90` (master, 2026-09) [S]: prognostic grass `htop = max(0.25, 0.25·LAI)` m, `hbot =
  max(0, min(0.05, htop − 0.20))` ("height for grasses depends only on LAI"); snow burial of short vegetation `fb = 1 −
  min(snow, max(0.05, 0.8·htop))/max(0.05, 0.8·htop)` (Lombardozzi 2018's 20 % bending).
- **JULES/TRIFFID** (Clark et al. 2011, GMD 4:701, eqs 58 and 61, Table 7) [S]: `h = (a_wl/(a_ws·η_sl))·L_b^(b_wl − 1)`; grass
  a_wl 0.005, a_ws 1, η_sl 0.01, b_wl 1.667 (Enquist's allometry), the same for C3 and C4, L_b 1–4 → `h = 0.5·L^0.667` m [A].
- **SURFEX/ISBA** `veg_height_from_lai.F90` (Masson & Boone 1999) [S code]: natural, boreal and tropical grassland `h = LAI/6` m.
- At the game's green share `f` (`L = −2·ln(1 − f)`, Cai's `k` 0.5 = LPJmL's grass `lightextcoeff` 0.5 [S]), CLM / JULES /
  SURFEX: f 0.2 → 0.25 / 0.29 / 0.07 m; 0.4 → 0.26 / 0.51 / 0.17; 0.6 → 0.46 / 0.75 / 0.31; 0.8 → 0.80 / 1.09 / 0.54; 0.9 →
  1.15 / 1.38 / 0.77 [A].
- Sala et al. 1988 (Ecology 69:40) [S]: `ANPP = −34 + 0.6·APPT` (g m⁻² yr⁻¹, mm yr⁻¹), r² 0.90, central US, ANPP 100–700; PET
  and temperature added nothing; site form `32 + 0.45·P − 352·WHC + 0.95·WHC·P`.
- Lane, Coffin & Lauenroth 2000 (JVS 11:359) [S-f abstract]: over 7 sites LAI rose 12× while ANPP rose 5.5× (a disproportionate
  rise in height; no heights given).
- Bulk density: 199–256 kg DM ha⁻¹ cm⁻¹ (Correll et al. 2003 [S]); stargrass `HM = −212.94 + 50.59·SSH` (r² 0.88) [S] — the
  ANPP → height route spans 4–5×: NOT used.
- NOT FOUND: a global grass height dataset or an empirical height–climate law; LPJ-GUESS 3.0's and LPJmL 6.1.9's grasses carry
  no height [S code].

## 2. Tussock (bunch) or sod
- Qian et al. 2017 (Ann. Bot. 120:755) [S-f]: rhizome buds only where MAP > 150 mm, their share higher where aridity
  (1 − MAP/PET) < 0.75; tussocks and bulbs dominate the arid end (21 sites, MAP 93–420 mm, MAT −1.5–6.9 °C, one cold-steppe
  transect).
- Briske & Derner 1998 [S-f summary]: caespitose graminoids on every continent, high Arctic to sub-Antarctic, over a wide range
  of rain. Everson et al. 2021 [S]: "nearly all Drakensberg grasses are tufted" (mesic, 1 890 m). Grazing sets the form too
  (Mack & Thompson 1982; Hempson et al. 2015 [N]).
- NOT FOUND: a climate law or threshold for bunch against sod.

## 3. C3 or C4
- Collatz, Berry & Clark 1998 (Oecologia 114:441) [S abstract]: the crossover ≈ a warmest-month mean of 22 °C at 35 Pa CO₂;
  C4 also needs ≥ 25 mm a month in the warm season; C4 expands at ~20 Pa (LGM), shrinks at doubled CO₂.
- Winslow et al. 2003 (Ecol. Model. 163:153, Table 1) [S]: Collatz's map rule (months ≥ 25 mm only; all < 22 °C → C3, all > 22
  °C → C4, else mixed); earlier crossovers 25–30 (1977), 18–23 (1984), 21 °C (1997) [2]; the SAW algorithm's windows (C3 from
  30-day Tmax ≥ 10 °C and Tmin ≥ −1 °C; C4 from 21 °C; C3 ends at 24 °C; C4 ends at max(1.745·T_annual + 11.143, 27) °C).
- Paruelo & Lauenroth 1996 [2]: `C3G = 1.1905 − 0.02909·MAT − 0.2383·Biome`. Zhou et al. 2018 (PNAS 115:12057) [S-f]: 23 °C at
  380 ppm, lower with water and light limits.
- LPJ-GUESS 3.0 `global.ins`, `canexch.cpp` [S]: C4G `tcmin_surv` = `tcmin_est` 15.5 °C, C3G unlimited; `pstemp` C3 −5/10/30/45,
  C4 6/20/45/55 °C; competition decides. LPJmL 6.1.9 `pft.cjson` [S]: C4 needs a coldest month ≥ 7.0 °C; green-leaf albedo C4
  0.21, C3 0.23.
- The quantum-yield crossover against CO₂ (λ 0.7) [A on α_C3 0.08, α_C4 0.053, pO₂ 20.9 kPa — those three [N], read before use]:
  20 Pa → 12.9 °C, 28 → 18.9, 35 → 22.8, 56 → 31.2, 70 → 35.2 °C.
- Still et al. 2003 (GBC 17:1006) [N, paywalled]: the C4 share = the growing season's share of C4 months.

## 4. Green or dormant
- Jolly, Nemani & Running 2005 (GCB 11:619) [S]: GSI = iTmin × iVPD × iPhoto (ramps Tmin −2 → 5 °C, VPD 900 → 4 100 Pa falling,
  daylength 10 → 11 h), a 21-day mean, green while GSI > 0.5; NDVI correlation Mongolia 0.903, Sahel 0.896, Kalahari 0.742,
  Mitchell grass 0.571; soil water could replace VPD.
- LPJ-GUESS 3.0 [S]: grass phenology "any" = summergreen `phen = min(1, GDD5/100)` (reset under 5 °C) and raingreen `phen = 0`
  when `wscal < 0.35` (`wscal = min(1, supply/demand)`, supply `emax·wr`, emax 5 mm/d).
- LPJmL `phenology_gsi.c` [S]: logistic tmin, tmax, light and water factors relaxed daily (C4 / temperate C3 / polar C3 tables
  in the extraction; Forkel et al. 2014's calibration [N]).
- The game's own: B234's bench (FAO's `P ≥ ½·PET` with B221's bucket; thermal time over 4 °C) — already benched.
- Straw spectra: USGS splib07a `Grass_Golden_Dry GDS480`, ECOSTRESS non-photosynthetic vegetation — exist, values NOT read yet.

## 5. Tufts
- Everson et al. 2021 [S]: *Themeda triandra* 300 / 125 / 276 / 224 tufts in nine 0.25 m² quadrats (133 / 56 / 123 / 100 m⁻²
  [A]), bare ground 67–91 %; one tuft fragmenting into seven in two years; one large tuft 1 052 mm². Gordijn et al. 2018 [2]:
  the nearest tuft 100 mm (annual burning) to 240 mm (five-yearly).
- Hall et al. 2016 (central Queensland, 573–639 mm) [S]: *D. sericeum* 1.8–5.0, *B. decipiens* 3–9, *H. contortus* 5–25,
  *B. ewartiana* 4–8 plants m⁻²; crown cover 2–6 % (3.9 % low grazing, 2.9 % high).
- NOT FOUND: a law of tuft density or basal-to-canopy size from climate.

## 6. Grass in the wind
- Py, de Langre & Moulia 2006 (JFM 568:425) [S, the Wayback copy of HAL]: alfalfa f₀ 1.05 Hz (0.8–1.5), h 0.69 m, modal mass
  4.6 g, stiffness 0.17 N/m; wheat f₀ 2.50 Hz (2.0–3.0), h 0.68 m, 1.5 g, 0.41 N/m, stems 0.05 m apart; the honami at f ≈ f₀ at
  any wind; λ/h 1–4 rising with U_r = U/(f₀h); phase speed ≈ U; wheat λ 1.4 m, f 2.2 Hz, c 3.1 m/s.
- Dupont et al. 2010 (JFM 652:5) [S]: LES of alfalfa at U_h 1.0–3.9 m/s — f_p ≈ 1.05 Hz at every wind; λ_p 2.0 h at 1 m/s, 4.4 h
  and 8.7 h at 3.8 m/s; phase speed ≈ 1.4 U_h (2.0 at the lowest wind); eddy convection 1.55 U_h; no lock-in.
- Finnigan 1979; Shaw 1995; Kaimal & Finnigan 1994 [2 via Dupont]: phase speed 1.6 U_h over wheat, eddy convection 1.8 U_h,
  eddy spacing ~3.5–4 h.
- Susko et al. 2019 (Plant Methods 15:55) [S-f]: cereals mean 1.37 Hz (wheat 1.07–1.64, barley 1.08–1.54, oats 1.03–1.62).
- NOT FOUND: a wild grass's f₀; f₀ ∝ 1/h is an inference, not a law.

Not reached: Still 2003, Ehleringer 1997, de Langre 2008, Finnigan 1979, Lane 2000's full text, Paruelo & Lauenroth 1996.

## 7. Grass and herbs under the trees, by the light the crowns pass (B311: "Research a light law first")
Extractions in the session's scratch `papers/understorey/`; the `T_c` arithmetic `understorey_calc/tc.py`.
- NO PUBLISHED LAW gives understorey cover by transmitted light with a calibration that carries to other bodies; every
  overstory–understory regression is a regional fit in site units, and falls faster than light alone (roots, litter inside):
  Pase 1958 [S] `log₁₀Y = 3.33545 − 0.02466·X` (lb/acre herbage, X pine crown cover %; 2 165 lb at 0 %, 225 at 40 %, 40 at 70 %);
  Jameson 1967 [S] Grosenbaugh's `Y = H − (H−A)(1 − e^(−B·X))^(M+1)` (pine basal area `672 − 628(1−e^(−0.048X))^(5/4)`, pine
  canopy % `682 − 643(1−e^(−0.076X))^(3/4)`, pinyon–juniper `597 − 527(1−e^(−0.036X))^(1/2)`); Uresk & Severson 1989 [S-f];
  Mitchell & Bartling 1991, McPherson 1992 [2]; Reich et al. 2001 [2].
- THE LIGHT-COMPENSATION FORM (Monsi & Saeki 1953 [N]: leaves are added until the lowest reaches compensation), in two published
  codes: LPJ-GUESS 4.0 cohort mode [S, `canexch.cpp`]: `fpar_grass = e^(−k·LAI_trees)`, grass `fpar = max(0, fpar_grass·flai −
  max(fpar_ff·flai, fpar_min))`, `fpar_min = min(parff_min/PAR_day, 1)`, grass `parff_min` 1.0e6 J PAR m⁻² d⁻¹ [S, `global.ins`
  v4.0; 2.5e6 in guess2008 per the comment], no calibration body stated; and Cai et al. 2025's own optimality applied at the
  floor [S text: "Optimization of LAI is assumed to be independent of LMA, as co-existing plant species typically vary
  substantially in LMA, yet those with higher LMA do not display lower LAI"]. Lieffers et al. 1999 [S]: "understory leaf area is
  inversely proportional to overstory leaf area (Cannell and Grace 1993)" [2].
- THE RECOMMENDED FORM [A]: `T = 1 − f` (G6), `T_c = z/(k·A₀) = 1 − L` (Cai's light limit `L` for open land at the place,
  already inside `fapar_parts`), the herbs' light limit at the floor `L_h = max(0, 1 − T_c/T) = max(0, (L − f)/(1 − f))`, the
  drawn herb share `smoothmin_K(W_h, L_h)` (Walter's topsoil water limit, Cai's K 10): trees and herbs absorb at most `L`,
  `f + (1 − f)·L_h = L`; a canopy at its light limit leaves no herbs; no line, only a kink where `T` reaches `T_c`.
  [A] with the game's constants: tropical (365 d) `T_c` 0.11 (herbs 0.64 at T 0.3); temperate (210 d) 0.17 (0.45); boreal
  (120 d) 0.32 (none); temperate at half the light 0.33 (none).
- READINGS: Lieffers & Stadt 1994 [S-f] — *Calamagrostis* and *Epilobium* "greatly reduced" at 40 % light, "virtually
  eliminated" below 10 %; hardwoods pass 14–40 %, spruce 5–11 %; Lieffers et al. 1999 [2 numbers] the light under the shrubs and
  herbs 2–7 %; coconut pastures (Smith & Whiteman 1983 via FAO) [2] 100/56/49/33/20 % of open yield at 100/70/50/40/20 % light;
  *Urtica* in beech [2] < 5 % cover below 3.5 % light, > 50 % above 7 %; Ellenberg's light classes [S, Hill et al. 1999] L3
  mostly < 5 % relative light, L5 > 10 %, L8 rarely < 40 %; Moustakas et al. 2013 [S] in Kruger more grass beneath crowns at MAP ≤
  550 mm, none different at 737 mm (the light law gives the wet savanna's suppression, not the dry savanna's facilitation).
- OPEN: the constant `T_c` (Cai's z gives 0.32 in a short boreal season against Lieffers & Stadt's ~0.10; LPJ-GUESS's daily
  threshold ~0.10 with no body named) — the owner's choice or a bench at a forest edge; roots and litter (steeper under conifers);
  the dry savanna's facilitation (no water-saving or nutrient field held); the crowns' interception; one `T_c` for every herb;
  the light per point under a crown against a gap.
