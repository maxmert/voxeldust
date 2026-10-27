# The clouds' first slices (ruling B131) — the plan

> **What this is.** The build plan for the clouds' first slices under ruling B131 (clouds first, as look, from the planet's
> own climate; ported from permissive open source into our own drawing; the cost benched before the build, the owner sees
> the numbers). The design it follows is `docs/investigation/2026-10-08/weather_step_design.md` §6 (one shell, one march;
> the seam rules CR1–CR9) with B131's amendment of its order. **Date** 2026-10-26. **Tree** `perf`, uncommitted.

## 0. In one page

**Where the clouds come from.** The planet's shard already runs the seasons' chain once at load for the sea's wind
(`vd_terrain::sea_wind`, 216 s on 12 threads) and ships its record by the artifact's digest (`BulkMsg::ArtifactWind`, three
parts of 32 KiB, 97 212 B on the chain's 2° latitude–longitude grid, 16 200 cells). The same run computes, and today drops,
what a cloud field needs: the column's vapour against saturation (`vapour.rs`), the rain per cell and season, the surface
temperature and humidity (the cloud base by the lifting condensation level), Gill's `M = h_T − h` (the stability), and the
seasons' winds (their convergence). THE DATA PATH (WA2, SL6 yes by B131 item 1): the wind's record grows to version 2 with
these columns, the year's means first (about 6 B a cell, ~97 KB more, three more parts) — no new arm, no new key: the stored
version-1 records recompute through the existing wind job. The seasons wait for the turning planet (WQ5).

**What is ported** (each with its notice in `THIRD_PARTY_NOTICES.md`, read license files, 2026-10-26):

| Source | License | What we take |
|---|---|---|
| Wicked Engine, `shaders/volumetricCloud_*.hlsl` (turanszkij/WickedEngine) | MIT | the shell's ray setup around a planet's centre, the march with Frostbite's step integration and two Wrenninge octaves, the Beer shadow map, the reprojection and the depth-aware upsample |
| mate-h/bevy `volumetric-clouds-nubis` (a Bevy fork) | MIT / Apache-2.0 | the coupling to Bevy's atmosphere tables (transmittance for the sun's light, sky-view for the ambient), the render-graph shape, the continuous distance mip |
| huwb/volsample (Structured Volume Sampling) | MIT | CR5: samples on fixed planes in the planet's frame |
| sebh/TileableVolumeNoise | MIT | the Perlin–Worley base and the Worley detail noise |

NOT taken: Wicked's noise and weather generator (derived from an unlicensed repository); Skybolt's code (MPL-2.0; its
mean-preserving coverage idea is re-derived, not copied); anything "ported from HDRP" (the Unity Companion License); the
GPL renderers. No permissive renderer shows a verified view from orbit or a seamless distance rule: those stay ours (CR2,
CR3, CR5).

**The slices.**

| Slice | What | Check |
|---|---|---|
| C0 — THE BENCH | One shell (the home planet's, base and top from the type's profile), the base noise only, the march (Wicked's, with a continuous footprint mip; no distance cut, CR3), the sun from the vendored transmittance table, the ambient from the sky-view table, the air in front of the cloud at its transmittance-weighted depth; drawn at a quarter of the display, complete every frame, composited after the reconstruction, the scene's depth stopping each ray. The cover a SYNTHETIC field (the bench's own: a smooth function on the sphere, never shipped as look). Behind `VD_CLOUDS=1` | the GPU time of the cloud pass at four stands (the walker's, a deck 3 km up, inside a cloud, 400 km up), the frame's line (2.0 ms), the pictures; THE OWNER SEES THE NUMBERS before C1 |
| C1 — THE CLIMATE'S COVER | The wind record's version 2 (the cloud columns), the cover and the kind by published laws (the cover from the column's saturation against a critical humidity, Quaas 2012 (WQ9 (a)); the base from the condensation level; the stratocumulus decks by the stability, WQ18 (a)); the cover C¹ over the grid with a stated rule at the poles (CR8) | the cover's map against the rain and the deserts; pictures at the stands |
| C2 — SHADOWS | The Beer shadow map in the clouds' drift frame, world texels snapped (CR6) | the ground under a deck from the side; flights |
| C3 — THE LATTICE | Structured Volume Sampling (CR5): still samples for a still eye | the eye's rule on a slow pan and a level ray inside a cloud |
| C4 — THE FAR PASS | The checkerboard with the wind's own reprojection for the far pass only; the near pass complete every frame (CR4) | the cost at speed; the moving-eye flights |
| C5 — THE DETAIL AND THE ORBIT | The detail octave, the mean-preserving filter (CR2), the look from orbit, G-CLOUD-NEST | the climb from the ground to orbit with no step |

**The order of C0's work.** The noise (generated once on the CPU at start: 128³ base, 32³ detail, RGBA8, 8.5 MB) → the
pass and its composite (a render-graph node after the reconstruction, as the points pass is) → the march → the light →
timing at the four stands → the owner's look at the numbers.

## 1. What stays as ruled

B16 and W16 (no pop, no flicker at any distance), B27 (the eye's rule), CR1–CR9 (the design's seam rules; C0 does not claim
CR2, CR5 or CR6 yet and says so in every picture's caption), SL3 (the planet draws its own clouds), SL6 (only the record's
new columns cross, by B131's yes), B23 (no caps: the shell's base and top from the type's profile and the laws, not a
clamp), T3 class 3 (the weather never changes the land), B35's "the light" (the clouds' light by the vendored air's tables).

## 2. Risks, stated

- **The cost.** The frame has no measured room (the window's path 16.5 ms against 16.7). C0 measures; if the march is over
  its line, the cheaper near representation (the design's A1, a froxel volume near the eye) is benched before any more is
  built (B131 item 4).
- **The far look.** C0's march with no detail octave and no filter will be too even from far away; the orbit's look is C5.
- **The composite after the reconstruction** draws the clouds at the display's size with no history of their own in C0; a
  moving eye sees their own noise until C4.

## 3. Progress

- **2026-10-26, C0 BUILT** (`VD_CLOUDS=1`; `client-render/src/clouds.rs`, `clouds_march.wgsl`, `clouds_noise.wgsl`,
  `clouds_composite.wgsl`; the debug view `VD_CLOUDS_DEBUG=1`). FOUND AND CURED ON THE WAY: the shader's uniform kept two
  fields the Rust side had dropped (the pipeline refused it: 224 against 208 bytes); the bench's cover from nought left the
  sea stand's view clear, from 0.3 to 0.9 every ray from the ground met cloud (an overcast) — now 0.1 to 0.5; with Wicked's
  two octaves of multiple scattering every cloud base stood black (the optical depth toward the sun ~40 within the light's
  cone, the second octave's exp(−20)) — now eight octaves. THE PICTURES (1284 × 720, the march 321 × 180): from the sea
  stand a broken deck with lit edges and blue gaps; from 6 km a deck seen from above with holes onto the sea; from the
  default spawn (2.2 km, beside a hull) a flat fog bank with a stepped edge against the sky (the quarter-size upsample);
  FROM 400 km NO CLOUD AT ALL — the noise read at its coarsest level is its mean, and the cover's threshold cuts the mean to
  nothing (the design's CR2, slice C5: the seam the design names). THE COST, by absence (the GPU frame with and without,
  one run each; the per-node clock cannot see the march, which writes no picture and overlaps the nodes before it): the
  walker's spawn +1.0 ms, the sea stand +0.1 and +0.5 ms (two pairs), the windy sea +0.3 ms, 6 km up +0.6 ms, orbit within
  the runs' own spread (±2 ms). At the window's full size (four times the pixels) about 1.5–4 ms by scale, with the bench's
  synthetic cover (two gradient noises a sample) a part of it. OWED BEFORE C1: the march's own timestamps (the precise
  reading at the window's size).
- **2026-10-26, C0b and then THE PORT (rulings B132).** C0b (cells of domes with the size law) read as mushrooms; the owner:
  "absolutely not believable … Maybe something else then can be ported?", then chose takram's three-clouds. STEP K2 BUILT
  behind `VD_CLOUDS=1`: their four textures generated on the card, their march with their defaults (three layers at 750–1 400,
  1 000–2 200 and 7 500–8 000 m, coverage 0.3), the weather on the cube-sphere's relaxed coordinates in the planet's frame,
  the light from the vendored air's tables (the sun through the transmittance table per sample; the sky's scalar and level
  irradiance from the sky-view table at the eye), the air in front from the transmittance and sky-view tables, their
  premultiplied composite; the march at half the display, every texel each frame. PICTURES: a cumulus field from the sea
  stand; the field below from 6 km with the thin high layer above; distant cumulus and cirrus over the mountains. DEFECTS
  SEEN: GRAIN (their design averages the per-texel jitter in its temporal resolve: K4); NO CLOUD FROM 400 km (their "views
  from space" are planned upstream: K5). COST by absence at 1284 × 720 (the march 642 × 360): the sea stand +1.2 ms, the
  spawn +4.4 ms, 6 km up +0.9 ms, orbit within the runs' spread. FOUND ON THE WAY: two orphaned shards of an earlier run held
  the realm stores, so the next runs' view never placed its planet (the runs hung); killed, and the runs went through.
  NEXT: K4 their temporal resolve, K3 the Beer shadow cascades and the ground's cloud shadows, K5 the seams and the orbit.
- **2026-10-26, K4 BUILT: takram's temporal resolve** (`clouds_resolve.wgsl`; their `temporalAntialiasing` mode, not their 4 × 4
  upscale, whose sixteen frames of latency would ghost at a flight's speed): every texel marched each frame with a jitter
  moved each frame; the march writes each texel's front depth and its motion (the point along its ray carried into last
  frame's render space by THE PLANET'S STEP — the sky body's last drawn placement after the inverse of this one, in f64 —
  and projected by last frame's unjittered camera); the resolve takes the closest front's motion in the 3 × 3, samples the
  history, clips it into the nine texels' mean ± deviation (Salvi 2016; Playdead's clip) and blends a tenth of this frame;
  two history textures alternate by the frame's parity. PICTURES: the grain gone — soft, billowed cumulus from the sea stand
  and from 6 km. NEXT: K3 the shadow cascades (the clouds' own shade and their shadows on the ground), K5 the faces' seams
  and the view from orbit, C1 the planet's climate.
- **2026-10-26, K4's price** (by absence, the medians of each run's per-second GPU frame, 1284 × 720): within the runs'
  spread (±2 ms) at the sea stand, the spawn and 6 km.
- **2026-10-26, K3 BUILT: takram's Beer shadow map** (`clouds_shadow.wgsl`, the shared weather and medium in
  `clouds_media.wgsl`; the read `bevy_pbr::atmosphere::cloud_shadow`, the vendored twelfth change): three cascades of 512²,
  each texel marching the low and middle layers along the line toward the sun with their structured sampling and storing
  the front, the mean extinction, the optical depth and its tail; read by the clouds' march past its short march toward the
  sun (their dark bases) and by the sun's light on the ground and the sea (`directional_light` × e^−τ for the light the
  map was marched for). WHAT DIFFERS from theirs, and why: (1) THE SQUARES ARE CONCENTRIC ROUND THE EYE, chosen by the
  point's distance, on a lattice that stands on the planet (theirs fit each square to a slice of the view's frustum, so
  every turn of the head moves it; a square round the eye holds every point within its split for any turn and is no wider
  than their fit — the nearest cascade's texel 104 m against their ~125 m); (2) A CASCADE IS MARCHED AGAIN ONLY WHEN ITS
  SQUARE OR THE SUN MOVED (the sun held while a shadow at the layers' top would move under an eighth of the nearest texel);
  (3) no temporal jitter and no shadow resolve (their structured sampling stands still by itself); (4) the front stored in
  kilometres (a half float's 65 504 m would drop a low sun's fronts); (5) the splits from a fixed metre (ours is a derived
  near plane that would move every square). PICTURES: from 6 km over the delta's plain every cloud casts its soft shadow
  offset away from the sun (the field without them reads flat and foggy); from 2 km the shadows of the clouds at the eye's
  level lie across the plain; the sea stand's cumulus with darker bases; over the open sea the shadows barely show (the sea
  is lit mostly by the sky it mirrors). PRICE (medians of the per-second GPU frame, 1284 × 720): marched every frame +3 to
  +8 ms (the sea stand 20.7 → ~27 ms); cached +0 to +1 ms on the still stands (the sea stand 20.7 → 21.6; the plain from 6 km
  and the spawn within the spread). In flight the nearest cascade is marched again each time the eye crosses its 104 m
  texel (a third of the whole map's cost on those frames). FOUND ON THE WAY: an orphaned shard of one stand's teardown held
  the realm stores and hung the next stands; the batch now sweeps orphans between stands. INTERIMS: DEFERRED's THE CLOUDS.
  SEEN FOR THE OWNER'S EYE: the clouds grey-beige, about as bright as the sunlit ground (real cumulus seen from above are
  clearly brighter) — left as ported until the owner looks. NEXT: K5 the faces' seams and the view from orbit.
- **2026-10-26, K5's first half BUILT: the view from orbit** (`clouds_sky.wgsl`, the march). FOUND: from 400 km the clouds
  stood as sparse DARK-BROWN SPECKS along the limb — two causes. (1) The air in front of a cloud read the eye's tables (the
  transmittance table's segment and the sky-view table), which hold only for an eye inside the air; it is now the vendored
  air's own march to the cloud's front (`raymarch_atmosphere`, the sky pass's march, from the eye or from where the ray
  enters the air) — Bruneton's sky radiance to a point, which takram reads. (2) takram's perspective step (a hundredth of
  the distance) is 4 km from orbit and jumps the 1.5 km low band; a step inside a band is now held to an eighth of the ray's
  crossing of it (`layer_step`; from the ground their own step is the shorter, so the near look is unchanged). AND THE
  SKY'S LIGHT AT EVERY CLOUD: the march read the sky's light integrated at the EYE (wrong for a cloud 200 km off under
  another sun's elevation, and black from orbit); it now reads a table of the sky's light by height and the sun's
  elevation (`clouds_sky.wgsl`: 128 sun elevations × 9 heights to 8 km, each the hemisphere marched by the air's own march
  in 32 directions, the scalar and the level irradiance), at each sample and at the ground under it — takram's per-sample
  sun and sky light (their `accurateSunSkyLight`), the table standing in for Bruneton's irradiance texture. PICTURES: from
  400 km looking down a field of cumulus over the sea (bright, the low sun's colour); from 60 km a cumulus field with its
  shadows on the plain; the sea stand and the plain from 6 km as before. PRICE (medians): the ground stands unchanged within
  the spread (the sea stand 20.7 → 20.7 ms; the plain from 6 km 18.7 → 19.6); from orbit looking down 18.3 ms. SEEN: from
  orbit the cover is a UNIFORM SPECKLE — takram's weather tiles one pattern a hundred times a face, so nothing large-scale
  (no clear deserts, no cloud belts or storms): THE PLANET'S CLIMATE AS THE WEATHER (C1) is its cure; from orbit no cloud
  shadow (the map reaches 200 km round the eye); the cube faces' seams not yet looked for. NEXT: C1.
- **2026-10-26, C1's law READ before the build (B38 item 2: the right law, applied as stated).** The weather design's WM4
  (WL1) takes the cover by Sundqvist, Berge & Kristjánsson 1989, `C = 1 − √((1 − RH)/(1 − RH_c))`, and WQ9 (a), accepted in
  B131, names "Quaas 2012's law of RH_c against the box size". READ (Quaas's ECMWF workshop paper of 2012, the same
  method; Wang et al. 2022, JAMES 14, e2022MS003213, which quotes and refits it): Quaas 2012 fits RH_c as a VERTICAL
  PROFILE (by pressure, the global mean of CALIPSO/ERA-Interim and AIRS) in the Sundqvist form, not as a law of the box
  size; its constants are behind the journal's wall and were not read; Van Weverberg et al. 2016 found RH_c insensitive to
  the horizontal spacing over 30–120 km; Wang et al. 2022 refit it by pressure and by four latitude zones (Earth's
  circulation's zones). AND THE CLIMATE HOLDS NO LAYER'S HUMIDITY: the seasons' vapour model (`seasons/vapour.rs`) solves
  the COLUMN's water `W` against its saturated column `W_sat` (Bretherton, Peters & Back 2004's variable, `r = W/W_sat`);
  the Sundqvist law reads a layer's relative humidity. Under the model's own assumption (the vapour's scale height the
  saturated column's) every layer's humidity is `r`, but the observed column humidity runs well below the low clouds'
  layer humidity, so RH_c read at a layer would leave almost no cloud. THE OWNER'S WORD OWED before C1 is built (the
  options and their prices in the report of 2026-10-26).
- **2026-10-26, K5's second half BUILT: the weather on the planet's planes** (`clouds_media.wgsl` `globe`, `on_globe`).
  FOUND over a cube edge (a daylit edge near the delta, from 60 and 20 km): the clouds stood in STREAKS across the edge —
  MEASURED, takram's relaxed cube-sphere coordinates change 0.53 against 0.85 per metre across and along an edge (a stretch of
  1.6; 0.71 both ways at a face's centre); the seam itself did not show at that edge (its two faces' tiles happen to meet).
  NOW: the weather and the turbulence are read on the planet's two planes most square to the point (Quilez's biplanar
  mapping: the major and the median axis, the minor's weight nought, the weights continuous), each tiled at takram's own
  scale, the two blended by Heitz & Neyret 2018's histogram-preserving operator (the departures from the texture's own mean,
  its coarsest level, over the weights' length), so the blend keeps the noise's spread. PICTURES: the edge's streaks gone
  (round fields from 60 and 20 km, no line where the planes meet); the sea stand and the delta from 60 km natural (the field
  itself new: the same statistics on other planes). PRICE: within the spread at four stands (19.4 → 19.4, 20.2 → 19.0, 18.3
  → 18.7, 20.7 → 21.2 ms). OWED of K5: the cloud shadows from orbit (the map reaches 200 km round the eye).
- **2026-10-27, B133 BUILT AND MEASURED.** (1) C1 MEASURED (`climate_bench chain-cover`, the generator-28 world, no world
  change): the year's column saturation's median 0.55 over the sea and 0.35 over the land, a seasons' swing of 0.88 (the 55°
  tilt), r over 1 at the south pole; Sundqvist's cover at RH_c 0.556 / 0.654 / 0.816 averages 20 / 18 / 15 % of the globe
  (the sea 24 / 22 / 18 %, the land 7 / 6 / 5 %); the map: cloudier high latitudes over the sea, clear subtropics, bright
  windward coasts, the land nearly clear. (2) C1 BUILT END TO END: the climate record's version 2 carries each season's
  cover per cell (`seasons::cover`, RH_C 0.654 named; 356 KB; the shard computed and stored it in 6.4 min on first load);
  the client lays the year's cover as a texture and turns it into takram's coverage by the weather texture's own quantiles
  at every level (`clouds_cover.wgsl`: the drawn cover is the climate's at every distance). PICTURES ON THE LAW: the sea
  stand clear under the high thin layer, the plain from 6 km and 60 km clear, from orbit the sea clear but for the thin
  layer's specks — THE COLUMN'S SATURATION CANNOT GIVE EARTH'S CLOUDINESS: Earth's low cover (~40 %) at a column saturation
  near 0.55 would need Sundqvist's RH_c below nought; the layer under the clouds is far wetter than the column. (3) THE
  SHADOWS AT EVERY HEIGHT: the cascades round the eye's FOOT, their splits widened by the eye's height (the nearest to half
  the height, the next to twice it, the last to the horizon over the clouds' tops), rounded up to a quarter octave; the
  readers choose by the distance from the foot along the ground. PICTURES (the bench's `VD_CLOUDS_TAKRAM_COVER=1`, takram's
  one coverage, to judge the shadows apart from the cover): from 60 km every cloud's shadow on the plain; from orbit the
  clouds shaded by the map, their shadows on the dark sea under a pixel. (4) A PORT DEVIATION CURED: takram's sky term is
  Bruneton's level irradiance times 2π (their `GetSunAndSkyScalarIrradiance`); ours integrated the true scalar irradiance, π
  times less — the clouds' shaded parts now as bright as theirs. FOUND ON THE WAY: a vendored local name clashed with a
  parameter (the deferred light and the march failed to build for one batch; the batch now checks its first stand's log).
- **2026-10-27, B134's BULK LAW MEASURED** (`climate_bench chain-cover`, the same world): the near-surface humidity from each
  season's evaporation, wind and temperature by `E = ρ·C_E·U·(q_s − q)` (C_E 1.15 × 10⁻³, Large & Pond 1982) — the sea's median
  0.39 (quantiles 0.02 / 0.25 / 0.39 / 0.46 / 0.55), the land's 0.81; 85 105 of 259 200 cell-seasons ask more evaporation
  than the air can give (the deep tropics read 0.12–0.16); the cover at RH_c 0.654 averages 21 % (the sea 16 %, the LAND
  41 %) — INVERTED against Earth (the tropical seas clear, the land clouded). THE CAUSE: the climate's sea evaporation is
  Priestley–Taylor's (energy-limited, α 1.26), not tied to its winds, so the bulk law read backward gives no humidity where
  the warm seas evaporate under light winds. ALSO FOUND: the climate holds TWO humidities that disagree — its moist energy
  reads the named 0.8 over the sea (`seasons::chain::SEA_RH`, Siler, Roe & Armour 2018) and 0.8 × the land's wetness, while
  its vapour (the residence law) holds a column at 0.55 of its saturation, which under the vapour's own scale-height
  assumption IS the surface humidity. No law in today's climate gives the cloud layer's humidity consistently; the owner's
  word owed on the road.
