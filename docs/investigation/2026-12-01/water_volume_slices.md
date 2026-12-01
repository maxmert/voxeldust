# Step 4's first item: the water's own volume — what is built, what remains, the slices (2026-12-01; ruling B330)

Binding: the one-volume revision (`docs/investigation/2026-10-15/one_volume_revision.md`, ruled B105), W16 (one shape at every
distance; no rung boundary seen), W18 (the far sheet on the ground's own lattice), B106/B107 (the water's look ported into our own
drawing; plane waves in the planet's own space, no chart), B128/B129 (the waves' height waits for the water's own volume), B233 (no
straight line between kinds), SL6/SL10.

## 1. Built since B105
- THE FILL'S FACTS: the water maps cross with the tile (W1–W2: the outlets, the base level, the river carve, each sample's water);
  the lakes at their 128 m spill (B115), the drowned basins (B118) and the deltas (B122); the far levels' wet share and the far lake
  list (B116).
- THE SEA DRAWN: S1 on the ground's own lattice (W18), S2 its light by the depth law, S3 the waves as surface detail (normals),
  S4 the whitecaps by Callaghan's law.

## 2. What remains (the plan page's "the sea, lakes and rivers become water cells from one fill rule, which you can be in")
The water is a sheet drawn on the ground's lattice (4 m triangles near the eye at best): it cannot carry the waves' height, it has no
inside, and a river narrower than a 16 m cell has no water at all.

## 3. The slices (recommended order)
- **V1 — THE WATER'S OWN SURFACE NEAR THE EYE.** A water grid at the water's level from the water maps (sea and lakes; rivers with
  V4), finer than the ground's lattice near the eye, handing over to today's far sheet by the one fade rule (no rung seen, W16); the
  shore where the water's depth over the drawn ground falls to nought (no line of the grid's own). Amends W18 near the eye only.
- **V2 — THE WAVES' HEIGHT (S5) on V1's surface**: the plane waves' height and sharp crests by linear theory's orbital motion, the
  light through thin crests (B128 item 1); the cost measured at the windy seas from 5, 30 and 300 m.
- **V3 — BEING IN THE WATER**: an eye under the surface sees through the water by the depth law (Beer–Lambert and single scatter
  from the eye), the surface from below (Snell's window, total internal reflection), the waterline when half under.
- **V4 — RIVERS AT EVERY LEVEL BY ONE LAW** (B105 Q3): a river wider than a cell a channel filled to its stage, a narrower one a tint
  of its cell, from the water map's river and Leopold & Maddock's width.
- **V5 — THE WATER'S CELLS FOR THE GAME TRACK**: the fill's substance per cell (water, air, nothing) for buoyancy, swimming and the
  digs' bounded flood (W2) — on the game's own track (B105).

Each slice ends with renders at the same stands before and after, from the side (B93 item 2), and the frame measured.

## 4. The owner's ruling (B331, 2026-12-01)
"V1 → V2 → V3 → V4 (Recommended)": the water's own surface near the eye first, then the waves' height on it, then being in the
water, then the rivers at every level; V5 on the game track. Renders before/after at each slice.

## 5. ★ CORRECTION (2026-12-01, after B331; read the code and DEFERRED before building)
§2 and the question to the owner were WRONG: V1 and V2 ARE ALREADY BUILT AND ON BY DEFAULT.
- **V1 — the water's own surface: BUILT** — the TOP (`vd_client::top`; B130 item 3, on by default since B158): each box column
  states its water's radius, the extractor draws one surface (the ground where dry, the water's level where wet, one vertex on the
  waterline), the water vertices 1 m apart at rung 0 — the water's own rung. `VD_WATER_TOP=0` draws the old sheet.
- **V2 — the waves' height: BUILT** — slice S5 on the top's own vertices (`vd_client::waves`' motion rows, `top::height_on`, on with
  the top since B158; `VD_WAVE_HEIGHT=0` off). OWED from it: the light through thin crests (B128 item 1), the one-sum-a-vertex cost
  cure (a compute pass, the owner's word owed), the owner's look at the top and the height in the window, the old sheet's retirement
  after that look.
- **V4 — partly built**: rivers at least a cell wide are on the water map (the carve at its bank, slice W2) and so on the top; a
  narrower river paints its cell's share as deep water's colour (no depth, no floor through it, no glint: W2 interim (2)).
- **V3 — being in the water: NOT BUILT** (nothing draws an eye under the surface). NEXT, by the owner's order.

The crest light is V3's own law seen through a thin crest (the sun's light refracted into the water and scattered toward the eye
along the path inside it), so it follows V3 and reads V3's in-scatter.


## 6. V3 — being in the water: the design (2026-12-01)

**The "before" (sea stand `sc0`, 105 km from newland2, the sea 27.5 m deep there; eye 3 m under):** the surface's underside
draws as a grey, sunlit opaque ceiling (the water's material is double-sided and lit as if from above), and below it pale air
(the air's march under its ground sphere, B25) — NO FLOOR: under the top the extractor draws one surface (the ground where dry,
the water's level where wet), so no sea-floor geometry exists, and the ladder asks only the chunks around the top surface
(`top_span`).

**V3a — THE FLOOR UNDER THE WATER.** The water's own visibility `t_vis = ln(255)/min(c)` (the distance at which the clearest
channel's beam falls under one display level; pure water, `c = a + b` by Pope & Fry and Morel: ≈ 396 m) lies inside rung 0's
territory (`ladder_view::rung_for_distance`), so: (1) a rung-0 column over water asks its floor's chunks too — its span the
union of the top's and the ground's, the ground only where it stands within `t_vis` under its water
(`digest::surface_column_top_floor`); (2) a rung-0 piece with water builds a FLOOR COMPANION — the piece's own ground box
extracted as the ground (no top), all the ground's per-vertex words, kept to the triangles with a vertex under the water —
drawn with the ground's own material; from above it stands under the opaque top and draws nothing.

**V3b — THE MEDIUM (the vendored sky pass, a new `VOXELDUST PATCH`).** The CPU states the eye's depth under the water over its
column (`WaterReader::level_r` at rung 0, f64), never a radius in f32 (0.5 m steps at a planet's radius). A pixel whose ray
starts under the water (its near point's depth, planar) takes the water in place of the air over its in-water segment `[0, t]`
(`t` the depth buffer's hit, or the surface along the ray, `z0/v_up`): the beam transmittance `e^{−ct}`; the single scattering
of the sun's refracted beam (Fresnel's transmittance, its cross-section `μ_s/μ_w`, Morel's pure-water phase
`3(1 + 0.835 cos²θ)/(4π·3.835)`) and of the sky's diffuse light (the sky table integrated over the upper hemisphere, the
refracted cone's mean cosine `μ̄ = ⅔(1 − cos³θ_c)/(1 − cos²θ_c)` = 0.842, isotropic) — each in closed form, the source's depth
linear along the ray, `∫ e^{−k s} ds` with `k = c(1 − v_up/μ)`; and the light reaching the hit point dimmed by its own depth
(`e^{−c z/μ_w}` for the sun's share, `e^{−c z/μ̄}` for the sky's). (Single scattering of pure water reproduces B109's Morel &
Prieur `R∞ = 0.33 b_b/a` looking down to within ~10 %: the same water from both sides.)

**V3c — THE SURFACE FROM BELOW (the water's forward fragment).** A fragment seen from under its surface draws the light passing
down through it: inside Snell's window the sky's radiance along the refracted ray (the air's environment map), times Fresnel's
transmittance and n² (the radiance's compression into the cone); the sun through the window by Walter et al. 2007's rough
dielectric transmission at the waves' slope variance; the reflected share (total past 48.6°) the deep water's own radiance along
the reflected ray (V3b's single scattering to infinite depth). Unlit by the engine's light (it is light passing through).

**V3d — THE WATERLINE.** The same per-pixel test reads the ray's start on the near plane: a camera straddling the surface
splits along it.

**REGISTERED (not V3):** refraction of above-water objects through the window (the shore, a hull) — the underside draws the sky
only; caustics; the shadows of the waves; turbid water (pure water's optics everywhere, as B109); a lake's own optics.

## 7. The sea's own water: Case 1 ocean optics (ruling B332, amends B109's pure water)

**Why.** V3's renders with pure water (B109): Snell's window right, but every level or downward view a flat dark navy — pure water
scatters `b ≈ 0.002–0.004 m⁻¹`, so the view across it is dim and a floor 40 m along the ray loses its red and green. Real open
ocean scatters thirty to sixty times more, by its particles.

**The law** (`vd_client::ocean_optics`; sources read 2026-12-01): Case 1 water by one number, the chlorophyll —
- pure water: Pope & Fry 1997's absorption, Morel 1974's scattering (as B109);
- the particles' absorption `a_p = A(λ)·Chl^E(λ)`, Bricaud et al. 1998 (the Ocean Optics Web Book's `AEmidUVabs.txt`: A, E =
  0.0086, 0.8303 at 612 nm; 0.0120, 0.8372 at 549; 0.0433, 0.6121 at 464; 0.0520, 0.6350 at 440);
- the yellow substance `a_y = 0.2·a_p(440)·e^{−0.014(λ−440)}` (Morel & Maritorena 2001, as the Web Book's new Case 1 model);
- the particles' attenuation `c_p = 0.407 Chl^0.795 (λ/660)^ν`, `ν = 0.5(log₁₀ Chl − 0.3)` (Loisel & Morel 1998; Morel et al.
  2002), `b_p = c_p − a_p`;
- the backscatter fraction by Morel et al.'s (2002) small (0.014) and large (0.0019) particles, `α_s = 0.855(0.5 − 0.25 log₁₀ Chl)`;
- the particles' phase: Fournier & Forand's (Fournier & Jonasz 1999) at that fraction, `(n, μ)` on Mobley et al.'s (2002) line
  `n = 1.01 + 0.1542(μ − 3)` — verified: it integrates to one and gives the Web Book's table (B 0.01 at n 1.08, μ 3.483);
- the forward peak by δ-Eddington scaling (Joseph, Wiscombe & Weinman 1976; as the clouds, B151): `b' = b(1 − g²)`, `g' = g/(1+g)`;
  the diffuse light under the surface falls by Gordon's (1989) `K = 1.0395 (a + b_b)/μ`.

**The named Earth calibration:** chlorophyll 0.2 mg m⁻³, the global ocean's median (Dierssen 2010, PNAS: the SeaWiFS 1997–2009
composite), until a law of the sea's productivity states it per place.

**At 0.2 mg m⁻³** (612 / 549 / 464 nm): `a` 0.267 / 0.0604 / 0.0289; `b` 0.117 / 0.123 / 0.123; `b_b` 0.00163 / 0.00204 / 0.00304;
`g` 0.952 / 0.947 / 0.931 (the particles' FF 0.962); black-target visibility `4.8/c` 12.5 / 26 / 32 m (the clear ocean's); deep
reflectance `R∞ = 0.33 b_b/a` 0.0020 / 0.011 / 0.035 against pure water's 0.0008 / 0.0056 / 0.065 — from above the sea turns from
pure water's deep blue toward the open ocean's teal (blue/green 11.6 → 3.1). The floor's visibility (the δ-scaled clearest beam to
one display level) 122 m, still inside rung 0.

**One water both sides:** the B109 law from above (Maritorena's floor through the water, Morel & Prieur's `R∞`) reads the same
`a` and `b_b`; under the surface the sky pass and the surface from below read the δ-scaled `b'`, `g'` and Gordon's `K`. Tests hold
the Rust constants (`vd_client::chunks::WATER_*`) equal to the law and both shaders' equal to the Rust.

**REGISTERED:** the forward peak's blur is not drawn (the floor stands sharper at range than the contrast law's 26 m); the diffuse
light's source isotropic; one chlorophyll everywhere (no coastal or upwelling water; a lake the sea's water too); turbid (Case 2)
water by its sediment, with the rivers.

## 8. The eye's adaptation (rulings B333–B334; `eye_adaptation_sources.md`)

**The law** (`vd_client::eye_adaptation`): the eye adapts to the log-average true luminance of the whole view (Reinhard et al.
2002), floored by the natural night sky (Falchi et al. 2016); that adapting luminance is drawn at `d(L_a) = d₀·C∞(L_da)/C∞(L_a)` of
the display's white (Ward 1994; Ferwerda et al. 1996) on the game's one eye law (Crumey 2014 on Blackwell 1946), `d₀ = 12.5·0.65/78`
(the camera meter: ISO 2720, ISO 12232), `L_da = d₀·200 cd/m²` (B27's seat); the eye's light adaptation `τ = σ·0.4 + (1 − σ)·0.1 s`
(Durand & Dorsey 2000). Night by the same law (Crumey's `C∞` grows: full moon 2.2 and starlight 4.8 stops under the day picture).

**The build** (`vd_client_render::eye_adaptation`): a one-workgroup meter pass (`eye_meter.wesl`) reads a 256 × 256 grid of the
reconstructed picture before the star sprites (`ln(Y·cd_per_value + L_n)`, summed); Bevy's `gpu_readback` hands the sum back; the
main world adapts toward it and sets the picture camera's exposure to the reference exposure times the law's gain — a pre-exposure,
so the 16-bit picture keeps its range at night; the star's illuminance always the reference exposure's (`terrain::sun_lux`); the
reconstruction's and the clouds' histories carried across each exposure step (`exposure_step`, through the reversible tone weight).
`VD_EYE_ADAPT=0` keeps the reference exposure. Bevy's own `AutoExposure` was not used (a post-exposure on the 16-bit picture loses
night light; coarse bins; fixed speeds; no CPU value).

**Measured** (the sea stand `sc0`, 1.4 m under, the picture's mean sRGB): level (15, 42, 64) → (50, 101, 143); 35° down (4, 25, 46)
→ (38, 98, 156) — a clear blue view, the surface's waves overhead.

**REGISTERED:** the rods' minutes-long dark adaptation (Pattanaik et al. 2000; its combination with Crumey's curve unpublished);
the star sprites keep their absolute look (no exposure, outside the meter); B27's flight legs read adaptation ramps as brightness
changes; the frozen references re-freeze only on the owner's look (B71).

## 9. The sea floor's sediment (B334 items 3–4): what the sources say

- **The mud line**: George & Hill 2008 (Marine Geology 254:121) — the sand–mud transition at the depth where the waves' bed stress
  equals the erosion threshold of 63 µm grains; their wave climate is THE AVERAGE SIGNIFICANT WAVE HEIGHT and the dominant period
  (read at source: "the wave climate was characterized simply with average significant wave height and dominant wave period"), so by
  B334 item 3 the mean waves set it (the home planet's calm seas: about a metre — mud nearly to the shore).
- **Submerged sand**: Zhang & Voss 2006 (Applied Optics 45:8753, read at source): most natural sands submerged lie between their wet
  and dry albedo; carbonate ooid sand is 16 % brighter submerged than dry; neither Lekner & Dorf nor Twomey et al. alone predicts
  it.

## 10. The sea floor's sediment: the build (ruling B335)

**The law** (`vd_client::sea_floor`): the mud line by George & Hill 2008 at the seasons' average waves (`average_waves` over the
climate record's seasons at the piece's centre, `crate::wet::sea_waves`), the bed stress by linear theory and van Rijn's friction, the
63 µm grain's threshold by Soulsby & Whitehouse; carbonate where the coldest season reaches 18 °C and the floor lies in the photic
zone (1 % of the light, Gordon's K on the Case 1 optics, ~100 m; a STATED RULE in place of Bosscher & Schlager's, whose `I_k` is read
only as a range); bare rock past repose (`TAN_REPOSE`).

**Both paths, one law:** (1) FROM ABOVE every water vertex's floor word holds its mud and carbonate shares in the narrower river's
two bytes (`chunks::geometry_on`), the water's shader draws the floor's albedo from them (`SEA_*_ALBEDO`, the depth law's `A`);
(2) FROM BELOW each texel samples its points under the water (`WetField::sea_floor`) and the composition takes their share as the sea
floor's kinds (`GroundKind::SeaSand`, `SeaMud`, `SeaCarbonate`; `substance::texel_words_plants`) — an all-water texel no longer
today's soil. THE LIBRARY `built32`: the six new layers (sea sand on `damp_beach_sand_02` and `Ground059`, sea mud on
`brown_mud_02`/`brown_mud_03`, sea carbonate on `Ground060`/`coast_sand_03`), each normalised to its law colour.

**The home planet:** the coast 105 km from newland2 shoals ~2 m a kilometre (16.8 m at 5 km, 11 m at 8 km, 8 m at 10 km from
`sc0`); the seasons' average waves (2–3 m/s) put the mud line at about a metre — the floor is mud nearly to the waterline.

## 11. V4 — the narrower rivers: the build (ruling B336, 2026-12-01)

**Where V4 stood:** a river at least a cell wide is the water map's (the carve at its bank, slice W2) and so the top's (V1, V2). A
narrower one is a SHARE of the ground — its width over the cell (`vd_terrain::fine::carve`, the detail map's fourth byte) — and drew
as deep water's own colour by that share: no depth, no bed through it, no glint (W2 interim (2)). The river's place inside its cell
is the shard's (the carve's links), so on the client a narrower river stays a soft band of its share (B233: no cell edge drawn).

**The law** (`vd_client::narrow_river`; `ladder_fade.wesl`'s `river_paint`, `river_coat_roughness`):
- **Its depth** — Leopold & Maddock 1953, the very law the solve cuts its channels by: `w = 3.9·√Q·(g/g⊕)`, mean depth
  `d = 0.4·Q^0.4·(g⊕/g)`, so the width a share states (`s` × the 16 m cell) states its depth, `d = H₁·s^0.8` (`H₁` 1.24 m on the
  home planet; the eye's row carries it).
- **Its bed through it** — the sea's own law (B109, Maritorena, Morel & Gentili 1994) on the ground's paint under it, WET THROUGH
  by Lekner & Dorf's law (the sea sand's interim: Zhang & Voss 2006's lower bound): the share draws
  `WATER_UP · (R∞ (1 − e^(−2KH)) + A_wet e^(−2KH))` along the sun's refracted ray — a 4 m stream (0.41 m) keeps ~80 % of its
  bed's red, so the gravel shows, darker and faintly cyan; Case 1's water (the sea's, B332). MEASURED on the dry bed first (the
  savanna's 15.7 m river from the side): the river all but vanished into its banks — the wet bed is the law that was missing.
- **Its surface — THE WATER'S COAT**: over the river's share the water reflects the sun and the sky, through the engine's clearcoat
  lobe. The one geometry pass (T3) had no clearcoat in its G-buffer; the vendored patch (`vendor/bevy_pbr` PATCH.md "THE WATER'S
  COAT") carries it: a flag bit, the coat's own normal (the water's level surface, the radial; oct24) and strength (8 bits) in the
  emissive word, its perceptual roughness in the metallic byte (the ground has no metal and no emission); every clearcoat's normal
  reflectance is water's, 0.0204 (Filament's 0.04 is a lacquer's). The coat's roughness is Cox & Munk's clean surface at the wind
  under the eye (`σ² = 0.003 + 5.12·10⁻³ U`, GGX's `α = √σ²`), as the waves' spread reads it there; the ground's own reflection
  keeps the rest of the pixel (its normal reflectance × `1 − s`). The light pass's sun term is shadowed as the ground's (the
  terrain's maps, the clouds' shadow); the sky's reflection is the environment map's.

**The cost:** the deferred light pass compiled its clearcoat layer for every pixel already (upstream's define, always on there);
the fragment adds one power and one exponential where a river's share stands.

**The renders** (the savanna's river, 15.7 m wide and 1.2 m deep by the law, the star 56° up; `examples/water_probe.rs` found it,
`VD_PROBE_RIVERS`): today's tint drew a dark purple band from every side; with V4 the river is the sun's silver glint from the
air, the sky's silver at a grazing view, and its bed through the water near the eye. A narrower stream in a closed forest (the
gully's 6 m one) stays under the crowns. FOUND ON THE WAY: the client's IO threads overflowed their stack on views that first load
many plant and rock models (the engine's glTF loader nests one load per queued model) — cured before V4 by 64 MiB stacks
(`try_assets::io_pool`).

**The interims** (DEFERRED D-TERRAIN-24): the share read as a share of the 16 m cell everywhere (the 128 m level's and a coarser
rung's mean shares give a shallower river); the coat's roughness the eye's wind (one value over the view; no bank shelter or flow
roughness); the coat's normal level (no downstream slope); a piece with no detail map draws the tint without the coat.
