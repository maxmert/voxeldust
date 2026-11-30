# Shrubs of cold places by law — sources (2026-11-30; for `shrubs_by_law_design.md`, ruling B318: G3)

Tags: [S] read in the source itself; [S-f] read on the source's own page through a fetch summary; [2] quoted by another source;
[N] memory (none used). Gathered by a read-only research agent of this session; downloads in the session's scratch.

## 1. CAVM's bioclimate subzones (Walker et al. 2005, J. Veg. Sci. 16:267–282, Table 1 p. 270) [S]
SWI = the sum of the monthly mean air temperatures above 0 °C (after Young 1971).

| Subzone | July mean (°C) | SWI (°C·month) | Structure | Vascular cover | Plant types |
|---|---|---|---|---|---|
| A | 1–3 | < 6 | mostly barren; moss/lichen < 2 cm | < 5 % (cryptogams to 40 %) | — |
| B | 4–5 | 6–9 | moss 1–3 cm; herbs 5–10 cm; PROSTRATE dwarf shrubs < 5 cm | 5–25 % | prostrate shrubs |
| C | 6–7 | 9–12 | herbs 5–10 cm; prostrate and HEMIPROSTRATE dwarf shrubs < 15 cm | 5–50 %, open patchy | + hemiprostrate |
| D | 8–9 | 12–20 | herb and dwarf-shrub layer 10–40 cm (ERECT dwarf shrubs < 40 cm) | 50–80 %, interrupted closed | erect dwarf shrubs |
| E | 10–12 | 20–35 | 2–3 layers; herbs and dwarf shrubs 20–50 cm, a LOW-SHRUB layer to 80 cm | 80–100 %, closed | low shrubs |

- The map sheets: woody plants absent under a 3 °C July mean; "at treeline, where the mean July temperatures are between 10 and 12
  °C, woody shrubs up to 2 m tall are abundant"; low shrubs 40–200 cm in E [S].
- MOUNTAINS (the map sheet, Fig. 2; JVS p. 271) [S]: one subzone a 333 m step (~2 °C of July mean at 6 °C/km); a subzone-E mountain
  stacks e (low shrub, S2), d (erect dwarf shrub, S1), c (prostrate, P1), b (graminoid), a (barren), then nival.
- Map units [S]: P1 prostrate dwarf-shrub tundra (cover 20–80 %, plants 5–10 cm); P2 hemiprostrate (Cassiope; 40–100 %, 10–20 cm,
  deeper winter snow); S1 erect dwarf-shrub tundra (shrubs < 40 cm; cover 80–100 % zonal, 5–50 % on dry ridges); S2 low-shrub tundra
  (> 40 cm). Areas (Table 4): S1 16 % of D, 23 % of E; S2 4 % of D, 30 % of E.
- Measured canopy (Walker et al. 2011, Appl. Veg. Sci. 14:440, p. 452) [S]: 1 cm at SWI 3 (A) to 21 cm at SWI 29.5 (E).
- NOT FOUND: shrub cover as a share of the ground per subzone (CAVM states total vascular cover).

## 2. Continuous fits (satellite surface temperature, ~2 °C warmer than air in summer — readings, not the game's law)
- Raynolds et al. 2008 (RSE 112:1884, p. 1887) [S]: NDVI = 0.0137·SWI_LST − 0.0204 (R² 0.58).
- Raynolds et al. 2012 (RSL 3:403) [S]: phytomass (kg/m²) = 0.383·ln(NDVI) + 0.994.
- Epstein et al. 2021 (ERL 16:014008, Fig. 6, read from the figure) [S]: shrub biomass against SWI_LST by soil (loamy/sandy).

## 3. The treeline, the alpine belts, BIOME4, LPJ-GUESS
- Treeline: a season of daily mean > 0.9 °C, ≥ 94 days, averaging 6.4 °C (Paulsen & Körner 2014) [S-f]; Körner 2012: 6.4 ± 0.7 °C;
  3 m the convention between a tree and a shrub [S-f].
- Alpine belts (Körner, Paulsen & Spehn 2011, Alpine Botany 121:73, Table 2) [S]: lower alpine season mean < 6.4 °C, < 94 days; upper
  alpine < 3.5 °C, 10–54 days; nival < 10 days (by temperature alone).
- ★ BIOME4 (Kaplan; `biome4.f`, github.com/jedokaplan/BIOME4) [S]: the tundra shrub type allowed where GDD0 ≥ 50, the warmest month
  < 15 °C and the maximum snowpack ≥ 15 mm water equivalent; GDD0 < 200 PROSTRATE shrub tundra, 200–500 DWARF-SHRUB tundra, ≥ 500
  SHRUB tundra (arctic and alpine alike).
- ★ LPJ-GUESS's arctic plant types (Zhang et al. 2013, ERL 8:034023, Tables S2a/b; from Wolf et al. 2008, Miller & Smith 2012) [S]:
  tall evergreen shrub GDD5 ≥ 300 to establish, GDD0 ≥ 600, crown ≤ 4 m²; tall summergreen GDD5 ≥ 200, GDD0 ≥ 600, ≤ 4 m²; low
  evergreen / summergreen GDD5 ≥ 100, GDD0 ≥ 300, ≤ 1 m²; prostrate dwarf shrub GDD5 ≥ 100, GDD0 150–500, snow ≥ 50 mm; graminoid-forb
  GDD0 150–1000; cushion-lichen-moss GDD0 50–150. Establishment light on the floor: 2 000 J/m²/day tall shrubs, 1 000 low (spruce 350)
  — the forest's shade sets the shrub belt's lower edge. Shrub dominance agreed "fair" (kappa 0.275).
- Pinus mugo (European Atlas of Forest Tree Species 2016, p. 124) [S]: a shrub to 5 m, decumbent branches to 10 m; pure scrub over the
  tree limit (with Rhododendron hirsutum), 1 600–2 200 m in the Eastern Alps. Adult canopy ~0.3–2.5 m in one Alpine area (Dullinger
  et al. 2004, J. Ecol. 92:241) [2].
- NOT FOUND: krummholz height or cover against elevation or temperature; the heath's upper limit.

## 4. Snow
- Sturm et al. 2001 (J. Climate 14:336, Tables 1–2) [S]: canopy mean/max 0.10/0.38 m → snow 0.51 m (tussock), 0.13/0.50 → 0.69
  (shrubby tussock), 0.50/1.40 → 0.72 m (riparian shrub); the deepest snow ~10 m downwind of the tallest shrubs.
- Liston & Hiemstra 2011 (J. Climate 24:2061, Eq. 8, after Sturm et al. 2005) [2]: the protruding ratio λ = z_snow/(f·z_veg), f 0.1–1
  (supple shrubs bend and bury; stiff ones stay exposed).
- Hadley & Smith 1986 (Ecology 67:12) [S-f]: in the upper krummholz, needles above the snow ≥ 75 % mortality, snow-covered ones low.
- NOT FOUND: a fitted law shrub height = snow depth (the mechanism at source, the equation not).

## 5. Placement
- Frost et al. 2013 (ERL 8:015035) [S-f]: alder recruits almost only on bare frost circles (1–3 m, ~35 % of the ground).
- Naito & Cairns 2011 (ERL 6:045506) [S-f]: shrubs expand into high topographic wetness (floodplains, valley slopes).
- NOT FOUND: a pair-correlation or patch-size law for tundra shrubs or P. mugo.

## 6. Where the snow bound applies; the tropical alpine shrub belt (B320's research, 2026-11-30)
- The bound's sites are LONG, COLD, WINDY winters: Hadley & Smith 1986 (Wyoming; ≥ 75 % mortality of needles above the snow
  "regardless of wind exposure"; death at ≤ −4.5 MPa) [S-f]; Wooldridge et al. 1996 (J. Appl. Ecol. 33:100; GLEES 3 400 m, snow
  late November to early June, wind 7.4 m/s; the deformation height = the long-term MINIMUM of each year's maximum snowpack, 70 %
  of the mean) [S]; Scott, Hansell & Erickson 1993 (Arctic 46:316; the abrasion zone 80 cm over the snow; SWE 25–29 % of the depth)
  [S]; Brodersen et al. 2019 (timberlines without krummholz where blowing crystalline snow is absent) [S]. The mechanism: frost
  drought (Delapierre et al. 2024, Table 1: soil at 5 cm < 0 °C; a frozen stem with VT > 0.3) and ice abrasion [S]. NO single
  temperature threshold published; frost hardiness exceeds the winters (Neuner 2014: P. mugo needles to −90 °C LT0) [S-f].
- Tropical treelines: no snow accumulation, gentle winds (Bader 2007) [S]; the cold at the ground on clear nights (La Aguada
  −10.6 °C at 15 cm against −1.5 °C at 150 cm) [S]; the tree/shrub break 2 m "in the absence of snow accumulation" (Holtmeier
  2009 via Jacob et al. 2014) [2].
- Páramo zonation by mean annual air (Morales et al. 2007 via Hofstede et al. 2014, UICN, pp. 28–29) [2]: shrub-dominated subpáramo
  between ~6 and 8–9 °C (treelets to 8 m; Kinabalu's shrub belt 3–5 m), grass páramo with scattered shrubs 3–6 °C (tussocks
  1–1.5 m), superpáramo with dwarf and prostrate shrubs < 3 °C; Kilimanjaro's Erica to ~4 °C, Helichrysum to ~1 °C [D].
- BIOME4 (`biome4.f` v4.2b2) [S]: snow on days under −1 °C, melt 0.7 mm/°C/day over it; no tropical alpine class — its snow test
  alone removes shrubs from a snowless cold plateau, against the páramo, Afroalpine and Kinabalu observations.
