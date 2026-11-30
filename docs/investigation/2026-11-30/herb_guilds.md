# Herb guilds under the crowns: the grass/fern split by floor light (research, 2026-11-30)

(B324's sources: read by a read-only research agent of this session; downloads in the session's scratch `papers/understorey/dl/herb_guilds/`.)
Tags: [S] read in the source itself · [S-f] read through a fetch/abstract of the source · [2] quoted by another source ·
[A] our own derivation, no source. Downloads: `papers/understorey/dl/herb_guilds/` (PDF + text, xlsx dumps).

## 0. The scale the whole answer stands on (Ellenberg's L as relative light)
- Ellenberg & Leuschner 2010's L definitions, as printed in Chytrý et al. 2018 (Preslia 90: 83–103) Appendix [S]: L1 "< 1 % of the
  diffuse radiation in an open area, rarely > 30 %"; L3 "usually < 5 %, but also at sunnier sites"; L5 "usually > 10 %"; L6
  "rarely < 20 %"; L7 "mostly full light, but also in shade to about 30 %"; L8 "only exceptionally < 40 %"; L9 "not < 50 %".
  Hill et al. 1999 [S, already held]: L3 "mostly < 5 %, seldom more than 30 % when trees are in full leaf".
  So for L ≥ 5 the number is a LOWER bound; for L ≤ 3 it is the typical range (no lower bound stated).
- Zellweger et al. 2019 (Ecol Evol 9: 9149) [S]: indicator scales are logarithmic in light — "log-transformed light availability is
  expected to be linearly related to Landolt indicator values (1–5), increasing approximately 2- to 3-fold in light at each step".

## 1. Community-mean L (mL) against measured floor light — no usable coefficients found
- Chytrý et al. 2018 [S]: Czech forest plots (100–400 m², shrub cover < 10 %), unweighted mL linearly regressed on the tree layer's
  cover (%): r² 0.276, RMSEP 0.824 with Ellenberg's values; r² 0.258, RMSEP 0.898 with the Czech values. Slope/intercept only in the
  figure (not read). Canopy cover, not light.
- Zellweger et al. 2019 [S]: 43 Swiss surveys, abundance-weighted Landolt L (1–5) vs log ALS diffuse light: R² 0.31 (direct light
  0.23, canopy closure 0.22, cover 0.22). Standardised axes; no coefficients in the text.
- Depauw et al. 2021 (Appl Veg Sci 24: e12532) [S-f abstract]: 192 plots, 19 European regions; canopy cover the best predictor of
  EIV-light, "easy-to-measure structural canopy characteristics were poor predictors". Coefficients NOT READ.
- Tinya et al. 2009 (Plant Ecol 204: 69–81) [S-f abstract]: Őrség (W Hungary), 34 stands, LAI-2000 relative diffuse light; light
  explains 13.0 % of herb composition; species' light correlations agree with their L values.
- Dzwonko 2001 (J Appl Ecol 38: 942) and Diekmann 1995 (Ecography 18: 178) [S-f abstracts]: mL a "relatively good predictor" of
  measured light in ancient woods (Dzwonko: log light), poor in recent woods. Coefficients NOT READ (paywalled).
- VERDICT: the mL–light relation is weak (R² ≈ 0.2–0.5), site-bound and published without readable coefficients. NOT FOUND as a law.

## 2. Ellenberg L and F of the two guilds [S]
Sources: DE = Ellenberg & Leuschner 2010 and EU = Tichý et al. 2023 harmonised European mean (JVS 34: e13168), both read from the
Zenodo dataset 7427088 v2 (`tichy2023_EIV.xlsx`); GB = Hill et al. 1999 final values (`hill1999_ellenberg.txt`; its blank = "x").
EU "x" = indifferent: for the woodland ferns it is caused by one outlier dataset (Cantabrian range, L 7–8); every other region
gives L 3–5.

| Species | L DE | L GB | L EU | F DE | F GB | F EU |
|---|---|---|---|---|---|---|
| *Dryopteris filix-mas* | 3 | 5 | x | 5 | 6 | x |
| *Athyrium filix-femina* | 3 | 5 | x | 7 | 7 | x |
| *D. carthusiana* aggr. (+ *dilatata*, *expansa*) | 4.33 (4–5) | 6 / 5 / 7 | x | 6 | 8 / 6 / 6 | x |
| *Gymnocarpium dryopteris* | 3 | 4 | 3.1 | 6 | 5 | x |
| *Oreopteris limbosperma* (orig. Ellenberg via Hill LO/FO) | 4 | 6 | — | 6 | 6 | — |
| *Polystichum aculeatum* / *Blechnum spicant* | 3 / 3 | 5 / 5 | 3.6 / x | 6 / 6 | 5 / 6 | 6 / 6.5 |
| *Pteridium aquilinum* (contrast) | 6 | 6 | 6.4 | 5 | 5 | 5.2 |
| *Avenella (Deschampsia) flexuosa* | 6 | 6 | 6.2 | x | 5 | 5.3 |
| *Deschampsia cespitosa* aggr. | 7.33 (6–8) | 6 | 6.8 | 8.67 | 6 | x |
| *Calamagrostis arundinacea* / *villosa* | 6 / 6 | — | 5.7 / 5.9 | 5 / 7 | — | 5.2 / 6.6 |
| *Calamagrostis epigejos* | 7 | 7 | 7.1 | x | 7 | 5.9 |
| *Molinia caerulea* aggr. | 7 | 7 | 6.9 | 7 | 8 | x |
| *Poa nemoralis* | 5 | 4 | x | 5 | 5 | 5.4 |
| *Milium effusum* | 4 | 4 | 4.2 | 5 | 5 | x |
| *Brachypodium sylvaticum* | 3 | 6 | x | 5 | 5 | 5.4 |
| *Melica uniflora* | 3 | 4 | 3.8 | 5 | 5 | 5.3 |

Reading [A]: the forest-floor GRASSES are two groups — light-demanding clearing grasses (L 6–7: *Avenella*, *Calamagrostis*,
*D. cespitosa*, *Molinia*) and shade forest grasses (L 3–5: *Melica*, *Milium*, *Poa nemoralis*, *Brachypodium*) that sit WITH
the ferns (L 3–4.3). The game's light-demanding grass clumps are the first group; the split is L≈6–7 against L≈3. Moisture
separates weakly: *Athyrium* F 7 and *D. carthusiana* F 6–8 are wetter than the clearing grasses (F ≈ 5–6), *D. filix-mas* (F 5) is not.

## 3. Ferns and grasses against floor light (measurements)
- Tinya & Ódor 2009 ECCB poster (same Őrség data) [S]: Spearman r of species cover with relative diffuse light — SHADE-TOLERANT
  (n.s. or negative): *D. filix-mas* −0.313, *Pteridium* 0.148, *Athyrium* 0.186, *D. carthusiana* 0.200; GAP species:
  *Brachypodium sylvaticum* 0.404*; OPEN-FOREST species: *Calamagrostis epigejos* 0.646**, *D. cespitosa* 0.450**,
  *Agrostis stolonifera* 0.474**, *Danthonia decumbens* 0.376*. Total herb cover r 0.249 (n.s.).
- Kelemen et al. 2012 (Silva Fennica 46: 53–65) [S]: beech gaps, densiometer canopy openness zones Z1 0–20 %, Z2 20–40 %, Z3 > 40 %;
  *Calamagrostis epigejos* indicates Z3 (large-gap centres) every year 2002–2008 (IndVal 0.65–0.94*); *Athyrium filix-femina*
  Z3 early (0.80*, 0.63*) then Z2 (small gaps) by 2008 (0.41, n.s.) — "a shade-tolerant and water demanding species … occurs in small gaps,
  where soil moisture levels are higher".
- Bartemucci et al. 2006 (Can J For Res 36: 2065) [S]: boreal Quebec; in aspen stands high overstory transmission favoured
  graminoids AND ferns (*Dryopteris spinulosa* +), forbs at low light. Ferns are not uniformly shade-favoured there. No equations.
- Sessa & Givnish 2014 (Funct Ecol) data, Zenodo 4984443 [S]: 11 eastern N-American *Dryopteris*; mean canopy transmittance at the
  plants 12.5 % (*D. goldiana*) to 35.6 % (*D. clintoniana*), single plants 7.6–41.7 %; *D. carthusiana* 20.5 % (11.5–29.0),
  *D. intermedia* 21.2 %, *D. expansa* 17.4 %. Light compensation 1.7–25.8 µmol m⁻² s⁻¹ (species means; *D. carthusiana* 4.9),
  A_max 2.5–7.1 µmol m⁻² s⁻¹. The authors find no adaptive cross-over and point to water balance over light.
- Gaudio et al. 2011 (For Ecol Manage 261: 489) [S-f abstract only; HAL blocked]: nursery at 6, 11, 22, 36, 48, 100 % light;
  *Calluna* and *Molinia* "grew well from light levels above 20 %"; bracken's numbers NOT READ.
- George & Bazzaz 1999 (Ecology) [2]: a fern layer cuts floor light 3.4 % → 1.1 % of full sun (fern as filter, not a split law).
- *Deschampsia flexuosa* compensation ≈ 2 klx vs 300–500 lx for other floor species [2, source unidentified — NOT used].

## 4. Models that give a kind its own floor-light threshold
- ForClim (Bugmann 1994/1996; restated by Käber, Hartig & Bugmann 2024, GMD 17: 2727, eq. 1) [S-f]: a kind establishes where the
  floor light gAL0 ≥ kL_y = 0.025·(L − 1) for L < 5, 0.1·L − 0.4 for L ≥ 5, L its Ellenberg value (Leuschner & Ellenberg 2017).
  (The fetch garbled the first branch as "0.025·L − 1"; continuity at L = 5 (both 0.10) fixes it as 0.025(L − 1).) It is Ellenberg's
  scale read as lower bounds (L5 10 %, L6 20 %, L7 30 %, L8 40 %, L9 50 %), linearly interpolated below L5 (L3 → 5 %). Calibration
  body: Ellenberg's Central-European summer relative illumination. Built for tree juveniles; the scale is the same for herbs.
- LPJ-GUESS 4.0 `global.ins` [S, via repo notes `docs/investigation/2026-11-25/forest_sources.md`, `2026-11-29/grass_sources.md`]:
  grass `parff_min` 1.0 MJ PAR m⁻² d⁻¹; tree shade groups 0.35 (tolerant) / 2.0 (intermediate) / 2.5 (intolerant). Over ~8.6 MJ
  m⁻² d⁻¹ of summer PAR: grass ≈ 12 %, tolerant ≈ 4 % [A].
- A FERN or "shade-tolerant herb" PFT with its own threshold in LPJ-GUESS, ORCHIDEE, LANDIS-II, PnET-Succession or SORTIE: NOT FOUND
  (searched, not exhaustive).

## 5. Candidate laws for the split
**Law A — two guilds on the compensation form (RECOMMENDED) [A on S constants].** Extend the settled form to two guilds, each
with its own compensation light from its Ellenberg L by ForClim's published mapping: the light-demanding guild can use the floor
light from T down to T_c,g; the shade guild uses what it leaves down to T_c,f (Monsi–Saeki: leaves added until the lowest reach
compensation, the guild that cannot live in the other's shade taking the light first):
  g(T) = max(0, 1 − T_c,g/T) (grass share of the floor)
  φ(T) = max(0, 1 − T_c,f/T) − g(T) (fern share; = (T_c,g − T_c,f)/T once T > T_c,g)
  herbs h = g + φ = max(0, 1 − T_c,f/T), then smooth-min'd with the water limit as settled; the drawn split is g/h : φ/h.
Constants: T_c,f = kL(3) = 0.05 (D. filix-mas, Athyrium, Gymnocarpium all L3, DE); T_c,g = kL(6) = 0.20 (Avenella flexuosa,
C. arundinacea; L6) or kL(7) = 0.30 (C. epigejos, Molinia, D. cespitosa ≈ 7). Shares (L3 ferns / L6 grass):
| T | 0.05 | 0.10 | 0.20 | 0.30 | 0.50 | 1.0 |
|---|---|---|---|---|---|---|
| grass g | 0 | 0 | 0 | 0.33 | 0.60 | 0.80 |
| fern φ | 0 | 0.50 | 0.75 | 0.50 | 0.30 | 0.15 |
With L7 grass: g = 0 / 0.40 / 0.70 and φ = 0.83 / 0.50 / 0.25 at T = 0.3 / 0.5 / 1.0. Fern share peaks at T = T_c,g.
Checks [A]: Lieffers & Stadt (grass "greatly reduced at 40 %, virtually eliminated < 10 %") — g(0.4) = 0.50 (L6) / 0.25 (L7),
g(0.1) = 0 ✓; Kelemen (C. epigejos only in > 40 % openness, Athyrium in 20–40 %) ✓ in order; Tinya (ferns flat or falling, clearing
grasses rising with light) ✓; Ellenberg L3 "seldom > 30 %" — ferns fall as 1/T past T_c,g ✓ (but keep 15–25 % of the floor in full
light: see open 1). Alternative constants (one model, no Ellenberg): T_c,g = grass `parff_min` 1.0 MJ/PAR_day, T_c,f = the tolerant
group's 0.35 MJ/PAR_day — a TREE group's constant reused for ferns, MARKED; ratio 2.9 against ForClim's 4 (L6) or 6 (L7).
Reconciling the settled total [A]: the herb total's T_c becomes the fern's (0.05). If the settled T_c (Cai 1 − L, or 1.0 MJ/PAR_day
≈ 12 %) is kept as the herb limit instead, put T_c,f := settled T_c and take only T_c,g from L — then a fern band exists only if
T_c,g > settled T_c (true for 0.20/0.30 against ≈ 0.12).

**Law B — mixing on a community-mean L (NOT ADOPTABLE).** w_g = (mL(T) − L_f)/(L_g − L_f) needs a published mL(T) with
coefficients: none read (§1). Inverting ForClim's kL gives the HIGHEST L a light admits, not the community mean. Parked.

## 6. Open
1. Ferns in full light: Law A leaves 15–25 % ferns at T = 1. Ellenberg's "seldom > 30 %" for L3 is an upper bound from competition and
   drought that no law here carries; the water side (topsoil water / F) is the likely place. No published map from Ellenberg F to a
   soil-water share was found — the fern guild's own water limit is OPEN (direction: *Athyrium* F7, *D. carthusiana* F6–8 wetter than
   clearing grasses F5–6; Kelemen's small-gap Athyrium; Sessa & Givnish's hydraulics).
2. kL for L < 5 is ForClim's interpolation, not Ellenberg's statement (L3 "usually < 5 %" is a typical range, not a floor). A herb
   floor below 5 % (e.g. LPJ-GUESS tolerant 0.35 MJ ≈ 4 %) is equally lawful; bench both.
3. Which grass L (6 or 7) the drawn clump stands for — the owner's pack species decide it (Avenella-like 6, Calamagrostis-like 7).
4. Diekmann 1995 / Dzwonko 2001 coefficients and Gaudio 2011's bracken curve unread (paywall / bot wall).
