# Loose rocks by law — design (2026-11-30; ruling B326 "Commit, then rocks by law"; sources `rock_sources.md`)

Binding: HR1–HR6, SL1–SL10; B23/B38 (no caps, no knobs; Earth's numbers calibrate a law, never a target), B227 (every rung the
same view, only coarser), B233 (no straight line between kinds), B298 (the objects' bands), V4 (art blended by law), B198 (rock
assets placed by law and editable), the surface design §8 (boulders on hashed points against the ground's shares; collision the
game track's).

## 1. What the ground already holds (client, each 16 m cell)
The bare-rock share (the soil law's exposure and the slope law), each point's rock kind (the outcrop rule), the slope against each
rock family's envelope (HyLands, B212), the drainage and the bankfull stage (the Shields competence, B120), the soil depth, the
climate. NOT held: a joint spacing, a single bed's thickness, a talus or landslide deposit (the 16 m solve keeps no debris).

## 2. The laws found (at source)
1. **SIZE** — Verdian et al. 2021: the clasts a cliff sheds are Weibull-distributed at the bedrock's fracture spacing; the median
   b-axis 1.42 × the median spacing, the spread the spacing's (15 California cliff–talus pairs). Readings per rock: granodiorite
   200–390 mm, andesite 80–155, basalt 60–77, metasediment 120, chert/pillow basalt 10–24. On soil, weathering shrinks them
   (Sklar et al. 2017, `D_c = D_min^W·D0^(1−W)`), its erosion thresholds uncalibrated ("for illustration only").
2. **TALUS** — blocks stop at energy-line angles Gaussian in tan, 34° ± 1.6° (Jaboyedoff 2011), none past the 27.5° shadow line
   (Evans & Hungr 1993); the apron at 32–38°, coarser to the toe (Statham 1976).
3. **CHANNELS** — a clast stays as lag where `D > τ_b/((ρ_s − ρ)·g·τ*_c)`, `τ*_c = 0.15·S^0.25` (Lamb et al. 2008); past ~22° the
   channel is colluvial (Prancevic et al. 2014).
4. **PLACEMENT** — a Boolean (Poisson) field at each cell's density, cover `1 − e^(−ΣA)` (Shobe et al. 2018); no Earth hillslope
   clustering measured.
5. **AMOUNT — NOT FOUND**: no law gives the loose-rock cover of a place (it needs a supply–breakdown balance; no Earth boulder
   breakdown rate was found; Glade et al. 2017's block weathering not read at source; Putkonen 2014 not read). Readings only:
   Walnut Gulch's cover against slope, Neely 2019's 21–48 % bare rock over 35°, Mars sites 2–20 % (Golombek).

## 3. The drawing (any answer)
The Mountain pack's rocks (`nm/rocks/glb1`: 12 stones 0.1–0.6 m, 5 small 0.4–0.5 m, 5 at ~1 m, 8 big 3–6 m; the Asset Store
EULA), each scaled to its drawn size within an octave as the grass's variants are, through the trees' pass with no wind; their colour
the point's rock kind's law colour (B180); meshes to their 3 px distance, the ground's rock beyond (B227); placed on hashed points
from the ground's own fields (B233: no lattice line).

## 4. Questions (the owner's)
- Q1 the amount (§2 item 5). Q2 the joint spacing per rock kind (§2 item 1: Verdian's readings cover granite, basalt, andesite,
  metasediment, chert; the game's sandstone, limestone, shale, gneiss and the rest have no reading).

## 5. The owner's rulings (B327, 2026-11-30)
- Q1 "Bench both side by side": THE ROCK-WHERE-ROCK-IS FORM BENCHED NOW (the bare-rock share's own joint blocks; the talus below
  the bare steep ground by the runout law; boulders in steep channels by the competence law; none on the soil mantle), and THE
  BREAKDOWN LAW researched beside (Glade 2017's block weathering, Putkonen 2014, frost cracking), benched beside it when found.
- Q2 "Verdian's, nearest kind": Verdian's measured spacings a NAMED California calibration; a kind without a reading takes the
  nearest measured kind, marked, until a source is found.

## 6. The bench and the owner's ruling (B328, 2026-11-30)
- BUILT: `vd_client::rocks` (Verdian's clasts per kind, Jaboyedoff's stop, the region's Boolean intensity from the bare cells and the
  traced talus; each cell's kind its province's bare rock), `vd_client_render::try_rocks` (tiles round the eye, the surface's top
  layer `c/E[A]` a square metre, the trees' pass with the `ROCKS` keep test to 3 px). Found on the way: every rock defaulted to
  shale (a node with no exposure has no rock share) — CURED by the province's kind; a deep deposit's clasts uncounted — CURED by the
  top layer.
- RENDERS (the gully near the treeline, granite): block fields on the bare ground, talus below; +19 ms on foot at the gully, +28 ms
  at the forest stand.
- Ruling (the owner: "Keep this, colours + channels (Recommended)"): THE ROCKS WHERE ROCK IS THE DEFAULT (`VD_ROCKS=off` the control);
  NEXT the blocks at each kind's law colour and the channels' boulders by Lamb's competence; THE SECOND FORM (supply against breakdown,
  `rock_breakdown_sources.md`) REGISTERED until the regolith's coarse share has a calibrated law.

## 7. The channels and the close (B329–B330)
- B329: every object on the ground between its cells (`drawn_between_m`); the rocks at their kinds' law colours.
- B330: the channels' boulders (Lamb's competence on each cell's channel share); the rock step closes; Step 4 next.

