# Rain, snow and wet ground up close: open-source and published techniques (survey notes, 2026-12-17)

Read-only research for the on-foot weather look. Nothing in the repository was changed.
Licences marked VERIFIED were read on the repo (GitHub API `license` field and/or the LICENSE file) or on the page itself.

## 0. Why the current near rain reads as faint grey specks (diagnosis from the physics)

Numbers computed in this session (Marshall–Palmer N0 = 8000 m^-3 mm^-1, Λ = 4.1 R^-0.21 mm^-1; Atlas et al. 1973
v = 9.65 − 10.3·exp(−0.6 D) m/s, D in mm; σ = 0.0728 N/m):

| D (mm) | v (m/s) | streak pixel share D/(v·T) at T = 1/60 s | We | K = We·Oh^-0.4 (Cossali 1997) | K = We^½Re^¼ (Mundo 1995) | drop n=2 oscillation (Rayleigh) |
|---|---|---|---|---|---|---|
| 0.5 | 2.0 | 1.5 % | 28 | 229 | 30 | 970 Hz |
| 1 | 4.0 | 1.5 % | 219 | 2 060 | 118 | 344 Hz |
| 2 | 6.55 | 1.8 % | 1 178 | 12 700 | 367 | 122 Hz |
| 3 | 7.95 | 2.3 % | 2 603 | 30 400 | 634 | 66 Hz |

Impacts per m² per s (MP integrated with Atlas): 1 mm/h ≈ 1 500 (≈ 430 above Mundo's dry splash threshold 57.7),
5 mm/h ≈ 3 300 (≈ 1 500 splashing), 25 mm/h ≈ 6 600 (≈ 4 000 splashing). Rain extinction (Q_ext = 2):
β ≈ 0.36 / 1.0 / 2.8 ×10⁻³ m⁻¹ → visibility ≈ 11 / 3.9 / 1.4 km.

So a streak contributes only 1.5–2.3 % of (L_drop − L_background) to its pixel. Three consequences:

1. **The temporal reconstruction erases rain.** Garg & Nayar (2007, "Vision and Rain") and Tatarchuk (2006, §3.6.1:
   "one cannot easily recognize rainfall from a single static frame; however, rain is easily noticeable in a dynamic
   simulation or a video") both state that rain is seen through its frame-to-frame change. A history buffer at 0.67
   scale averages hashed, uncorrelated, sub-pixel streaks over ~8–16 frames into a faint static haze with speckle where
   the clamp lets a few through. AAA practice: composite rain AFTER the temporal upscaler at display resolution, or mark
   its pixels reactive (FSR 2's reactive / transparency-and-composition masks exist for exactly this; the game's
   reconstruction is "our own on FSR 2.2's structure", B24).
2. **Drop radiance must not be grey/ambient.** Garg & Nayar's photometric drop model (2004 CVPR; 2007 IJCV): a drop
   refracts the environment over a ~165° cone behind it (inverted image), plus Fresnel reflection and internal
   reflections; its mean radiance is nearly independent of the background and is usually much brighter than it (the sky
   above dominates). Contrast = share × (L_drop − L_bg): visible against dark backgrounds (forest, under canopy) and when
   back/side-lit (sun, lamps), nearly invisible against overcast sky — which is what real rain does.
3. **Sub-pixel width at 0.67 scale.** A 2 mm drop is ~1 display pixel at ~3 m (≈ 0.64 mrad/px at 1920 px over 70°) and
   much less in render pixels. Draw at least one display pixel wide with intensity × (true width / drawn width): the
   pixel integral (Garg–Nayar's coverage) is kept, the speckle goes. Near drops (0.3–1 m) are several pixels wide and
   long (v·T ≈ 11 cm), and defocused (§5).

Oscillation: a 2 mm drop oscillates at ~120 Hz, i.e. ~2 cycles per 1/60 s exposure — the bright/dark beads along a lit
streak that the Garg–Nayar database encodes.

## 1. Rain streak appearance

| Candidate | Source | Licence | Adds | Port effort | Law |
|---|---|---|---|---|---|
| Garg & Nayar rain streak database (3 150 streaks, 16-bit PNG, 32×1050 max; point-light set: light elev −90..90°, azim 10..170° step 20°; view elev 0..80°; 10 oscillations; D = 1.6 mm; 1/60 s) | https://www.cs.columbia.edu/CAVE/databases/rain_streak_db/rain_streak.php (Garg & Nayar, SIGGRAPH 2006) | **NO licence stated** (page VERIFIED). Columbia CAVE datasets are usually research-only (e.g. their WILD db requires written consent for commercial use). NOT commercial-safe without written permission. | Lit streaks with oscillation beads; response to sun/lamp angle | 3–5 d if allowed (texture array + angle lookup as NVIDIA did) | Drop shape oscillation (Rayleigh modes), Fresnel, refraction; the table itself is physics |
| Own streak table generated offline | Re-run Garg & Nayar's published model: oscillating drop (modes 2,0 and 3,1 at Rayleigh frequencies, amplitude from their paper) ray-traced with Snell + Fresnel, motion-integrated over T | Ours | Same as above, owned | 1.5–2 weeks (Rust offline tool + texture array) | Same; bind D to MP, v to Atlas, T to frame time |
| NVIDIA SDK 10 "Rain" (Tariq 2007): GS-expanded GPU particles, Garg–Nayar textures in a Texture2DArray indexed by θ_light, φ_light (θ_view dropped), 4-tap lerp; Sun et al. 2005 analytic fog for glows | https://developer.nvidia.com/w/SDK/10.5/direct3d/samples.html (whitepaper RainSDKWhitePaper.pdf) | NVIDIA general licence (VERIFIED): source derivatives allowed with the notice "This software contains source code provided by NVIDIA Corporation"; art assets not redistributable; terminable. Not on the allowed list → reference only | Lookup scheme for the table | Re-implement, trivial | — |
| Tatarchuk 2006 ToyShop course notes | https://advances.realtimerendering.com/s2006/Chapter3-Artist-Directable_Real-Time_Rain_Rendering_in_City_Environments.pdf | Paper (technique only) | Already ported (cylinder layers). Extra pieces: rain blurred for "mistiness" (post blur), glow alpha, drops refract/reflect with Fresnel, brightness tied to lightning | — | — |
| Wicked Engine rain: GPU emitted particles, SOFT_LIGHTING with subsurface-scattering (back-light), motion-blur stretch, distortion pass on when raining, rain-blocker shadow map | https://github.com/turanszkij/WickedEngine (`wiScene.cpp` ~l.5752, `emittedparticle_simulateCS.hlsl`, `shadowHF.hlsli`) | MIT (VERIFIED) | Back-lit drops; background refraction (distortion) | 3–5 d for refraction + backlight in our pass | Refraction by Snell (drop as ball lens) |
| Rousseau, Jolivet, Ghazanfarpour 2006, "Realistic real-time rain rendering" (C&G 30(4)) | paper | Technique | Per-drop refraction via precomputed mask (for a sphere the map is analytic) + retinal persistence | 3–5 d | Snell + Fresnel on a sphere; persistence = frame time |
| astra-vision/rain-rendering (Halder et al. ICCV 2019; Tremblay et al. IJCV 2020): physics-based streak compositing on images | https://github.com/astra-vision/rain-rendering | Code Apache-2.0 (LICENSE VERIFIED); its data zoo CC BY-NC-SA 3.0; depends on Garg–Nayar DB | Reference for the photometric compositing (drop radiance from env over 165° FOV, streak blending, attenuation) | Read only (Python, offline) | MP + Garg–Nayar |

Recommended form (own code): keep the cylinder sheets; per drop compute L_drop = mean of a low mip of the environment
(sky tables / probe) over the inverted ~165° cone behind the drop + F(θ)·L_reflected + Σ lights (clustered) × a
drop phase factor (strong forward refraction, rainbow at 138°/129°); integrate along the streak with the oscillation;
composite after the reconstruction at display resolution with energy-conserving minimum width.

## 2. Splashes

| Candidate | Source | Licence | Adds | Effort | Law |
|---|---|---|---|---|---|
| Rain-blocker / occlusion depth map from the precipitation direction; particles colliding with it spawn a splash sprite at the blocker height | Wicked Engine `emittedparticle_simulateCS.hlsl` l.64–83; Lagarde 2b | MIT (VERIFIED) / technique | Splashes on the real surface, none under roofs/trees | 2–3 d for the map | — |
| three.js `webgpu_compute_particles_rain.html`: top-down collision height RT, compute update, on hit respawn + ripple quad (3 crossed quads) | https://github.com/mrdoob/three.js/blob/dev/examples/webgpu_compute_particles_rain.html | MIT (VERIFIED) | Minimal compute-particle architecture | 1–2 d as a skeleton; look is toy | — |
| The Forge 39_ParticleSystem: GPU particle system with a RAIN type and depth-buffer collision | https://github.com/ConfettiFX/The-Forge (`Examples_3/Unit_Tests/src/39_ParticleSystem`) | Apache-2.0 (VERIFIED) | Production-grade GPU-driven particles, depth-buffer collisions | Reference for a compute pass | — |
| bevy_hanabi | https://github.com/djeedai/bevy_hanabi | MIT OR Apache-2.0 (Cargo.toml VERIFIED) | Bevy-native GPU particle techniques (spawn/update/render in compute) | Read only (no plugin dependency) | — |
| Tatarchuk 2006 splashes: one filmed milk-drop sequence, randomised size/alpha/flip; backlighting when a light is behind; "overhead lightmap" | course notes above | Technique (film not available) | Backlit splashes under lamps | — | — |
| **Stateless procedural splash (recommended own code)**: hashed impact per surface cell read from the G-buffer depth/normal near the eye (like the ripples, no state); a crown (thin sheet cylinder, rim fingers) + ballistic secondary droplets | own | Ours | Believable crowns, no flipbook | 5–8 d | Rate: ∫N(D)v(D)dD (MP × Atlas). Splash on dry/rough ground when K = We^½Re^¼ > 57.7 (Mundo et al. 1995); on a film when We·Oh^-0.4 > 2100 + 5880 δ^1.44, δ = h/D (Cossali, Coghe & Marengo 1997) — i.e. drops ≳1 mm splash, drizzle does not. Finger count N ~ (We^½Re^¼)^{3/4} (Marmanis & Thoroddsen 1996; constant read at source); fingers by Rayleigh–Plateau (Deegan, Brunet & Eggers 2008). Secondary droplets ballistic under the body's g |
| Splash flipbooks generated offline (Blender FLIP/Mantaflow, our own output) | own | Ours | Photo-like crowns | 1–2 weeks | Sim with water's σ, μ, the drop's We |

## 3. Ripples on puddles and water

| Candidate | Source | Licence | Adds | Effort | Law |
|---|---|---|---|---|---|
| Lagarde, "Water drop 2b – Dynamic rain and its effects" (Remember Me): ripple data texture (R inverted distance, GB direction, A random time offset), 4 layers, `Weights = saturate((RainIntensity − float4(0,.25,.5,.75))·4)`, sine over the drop's life, `N = lerp(N, WaterNormal, AccumulatedWater·mask)`; rain depth map for wet/dry | https://seblagarde.wordpress.com/2013/01/03/water-drop-2b-dynamic-rain-and-its-effects/ | No licence on snippets (VERIFIED) → re-implement from the description; the ripple texture we generate ourselves | Dense, cheap ripples | 2–3 d | Layer count/weights from the impact rate (MP × Atlas) instead of the intensity ramp |
| Godot "Rain Puddles V3" (GloriousGlider8): Lagarde's 4-layer data texture, puddle mask (noise × heightmap × N.y > 0.95), wind normal scroll, SSR, Schlick F0 0.02 | https://godotshaders.com/shader/rain-puddles-v1/ | MIT (page VERIFIED; attribution required). Its ripple texture's origin is not stated — generate our own | A compact, complete GLSL reference | 2–3 d | as above |
| chaxus/cordon `src/engine/gpu/wgsl/water/apron.wgsl` `ripples()`: stateless, one impact per 0.3 m cell, Gaussian packet, λ 1.8 cm, front 0.23 m/s, decay 0.35 s; wet pavement by porosity; puddle = water level − pavement height; top-down rain shelter mask | https://github.com/chaxus/cordon | MIT (VERIFIED); small, young repo (7 stars) | WGSL already, physically flavoured constants | 1–2 d | Replace constants by the law below |
| s4njee/watertemple `src/wgsl/ripples.wgsl`: stateless hashed-cell rings, 4 cells a pixel, analytic height+slope, `ripple_lod_fade(footprint)` | https://github.com/s4njee/watertemple | MIT (VERIFIED); 0 stars, research gallery | Clean WGSL ring + LOD fade (no shimmer) | 1–2 d | as below |
| Godot "Rain puddles with ripples and reflections" (shadecore_dev) | https://godotshaders.com/shader/rain-puddles-with-ripples-and-reflection/ | Declared CC0, BUT its ripple credits Zavie's Shadertoy "Rainier mood" (ldfyzl), which states no licence → Shadertoy default CC BY-NC-SA 3.0. Tainted: do not copy | — | — | — |
| Tatarchuk 2006 §3.7: GPU height-field wave sim seeded by drops (256² lattice, Sobel normals) | course notes | Technique | Interacting ripples (players' feet too) | 3–5 d | 2-D wave equation with capillary-gravity speed |

**The law for the rings (own code).** Dispersion ω² = (g k + (σ/ρ) k³)·tanh(k h). Computed here for water (σ 0.0728,
g 9.81): phase speed minimum c_min = 0.231 m/s at λ = 1.71 cm; group speed minimum c_g,min = 0.178 m/s at λ = 4.35 cm.
For an impulsive point source (Cauchy–Poisson; Lamb §270ff) a calm disc grows at c_g,min, capillary rings run ahead
(λ 4 mm → c_g 0.50 m/s; 8 mm → 0.35 m/s), gravity rings lag. Viscous damping τ = 1/(2νk²): 0.2 s at 4 mm, 0.8 s at
8 mm, 3.7 s at 17 mm; geometric spreading ∝ 1/√r on top. Use the body's g and the liquid's σ, ρ, ν. Spawn rate per
area from MP × Atlas restricted to drops that make visible rings (≳0.5–1 mm). On the open sea: rain-generated ring-wave
spectra (Bliven, Sobieski & Craeye 1997) and rain's damping of short gravity waves (Tsimplis & Thorpe 1989) — read at source.
LOD: fade the rings by footprint vs λ (both MIT WGSL files do this) — no shimmer, W16-style.

## 4. Puddles in hollows, wet ground, drips, wet foliage

| Candidate | Source | Licence | Adds | Effort | Law |
|---|---|---|---|---|---|
| Lagarde, "Water drop 3b – Physically based wet surfaces": porosity (or `saturate(−2.5·Gloss + 1.25)`), `factor = lerp(1, 0.2, (1−metal)·porosity)`, diffuse ×lerp(1, factor, wet), gloss toward 1; Nakamae's 4 regions (dry, wet, drenched film, puddle); puddle = flat normal, water F0 0.02; height-blend transition with margin 0.4 | https://seblagarde.wordpress.com/2013/04/14/water-drop-3b-physically-based-wet-surfaces/ | No licence (VERIFIED) → technique | The film/puddle regions on top of the game's Lekner & Dorf darkening | 3–5 d | Replace the 0.2 factor by Lekner & Dorf (already in); the film as a clear-coat layer with water's n = 1.33 |
| Wicked Engine `wetmap_updateCS.hlsl`: per-vertex wet value, wets under open sky (rain-blocker shadow test, 3×3 PCF), dries at a slope-dependent rate, shoreline from the ocean; `surfaceHF.hlsli` wet → albedo, roughness, f0, normal to face normal | https://github.com/turanszkij/WickedEngine | MIT (VERIFIED) | Wetting/drying over time, shelter | 2–3 d | Drying by evaporation (the climate's PET) instead of 0.02/s |
| Bevy's clearcoat (StandardMaterial, port of Filament's clear-coat lobe) | vendored bevy_pbr; https://github.com/google/filament | Bevy MIT OR Apache-2.0; Filament Apache-2.0 (VERIFIED) | Water film as a second specular lobe | 1–2 d (check the deferred G-buffer carries it) | Film F0 from n = 1.33 (0.02) |
| Unity Shader Graph "Production Ready Weather" (RainRipples ×4, puddles on up-facing surfaces, PuddleWindRipples, Rain_Drops top-projected, Rain_Drips on vertical faces by permeability, Wet, Snow with sparkles) | https://docs.unity3d.com/Packages/com.unity.shadergraph@17.0/manual/Shader-Graph-Sample-Production-Ready-Weather.html | Unity Companion License (Graphics repo VERIFIED) — Unity-only → unusable; ideas only | — | — | — |
| brugr9/Wetness (UE plugin, Uncharted 4 four-region model) | https://github.com/brugr9/Wetness | CC BY-SA 4.0 → share-alike, avoid | — | — | — |

**Laws for puddles (own code).** Water budget per place: ponding when rain rate R exceeds the soil's infiltration
capacity (Horton/Green–Ampt; the game already uses loam's K_s in B221's saturation law) or where the ground is
saturated (Dunne). The water that ponds fills the micro-relief: maximum depression storage from random roughness RR and
slope (Onstad 1984; Kamphorst et al. 2000, MDS = a·RR + b·RR² + c·RR·S — coefficients and units to read at source).
RR comes from each scan's own height map (the game already has the textures' confirmed heights, B187/B218) → the puddle
covers exactly the texels whose height lies under the filled level; the 16 m ground's saturation (B221) says where.
Drying by the climate's evaporation. No hand-set "puddle amount".

**Drips and wet foliage.** No permissive code found. Laws: canopy storage S filled before drip starts (Rutter 1971;
Gash 1979); drips from leaf tips sized by Tate's law m·g = 2π r σ f → D ≈ 3.5–4.5 mm for a 1 mm tip (computed),
larger and rarer than the rain above them (throughfall drop measurements, e.g. Nanko et al. 2006); fall speed from
the release height (they may not reach terminal). Wet leaves: non-porous, so a film/droplet specular gain, not
Lekner & Dorf darkening.

## 5. Falling snow up close and snow on objects

| Candidate | Source | Licence | Adds | Effort | Law |
|---|---|---|---|---|---|
| three.js `webgpu_compute_particles_snow.html`: 100k flakes, top-down collision RT, sine sway, flakes stop and accumulate as static instances | https://github.com/mrdoob/three.js | MIT (VERIFIED) | Skeleton only (toy look) | 1 d | — |
| Wicked Engine rain blocker reused as a snow exposure map | as above | MIT | Snow only where the sky reaches | 1 d once the map exists | — |
| Ohlsson & Seipel 2004, "Real-time rendering of accumulated snow" (SIGRAD) — snow = f_inc(N·up) × exposure from an occlusion depth map + noise | paper | Technique | Snow on rocks, logs, branches by normal and exposure | 3–5 d | Replace f_inc by the game's Snowslide holding law `120·e^(−0.12θ)` (B277) per pixel normal, so meshes and terrain obey one law; the snow over the scans' heights fills hollows first |
| Snow on trees | — | — | — | 3–5 d | Interception load I_max = S·LAI·(0.27 + 46/ρ_s) (Schmidt & Gluns 1991; Hedstrom & Pomeroy 1998; S ≈ 6.6 kg/m² spruce, 5.9 pine — read at source), unloading by temperature/wind |

**Near flakes (own code).** Size spectrum: Gunn & Marshall 1958 N(D) = N0 exp(−ΛD) with N0 = 3.8×10³ R^−0.87,
Λ = 2.55 R^−0.48 (mm, m⁻³ mm⁻¹, R mm/h water equivalent) — read at source. Fall speed V = a·D^b by habit (Locatelli &
Hobbs 1974; aggregates of dendrites ~1 m/s, weakly size dependent; dendrites ~0.5 m/s) — coefficients read at source.
Habit by temperature (Nakaya/Libbrecht morphology diagram); near 0 °C large wet aggregates. Motion: carried by the
near-surface turbulent wind with the Stokes response time τ = V/g (≈0.1 s), plus own meander at lower frequency than a
disk's vortex shedding (Li, Guala & Hong 2024, 3-D PTV of >1 M snow trajectories; falling-disk flutter Strouhal ~0.1,
Field et al. 1997, an upper bound). Shape: procedural crystal (Reiter 2005 cellular automaton) clustered into
aggregates — no texture licence issue. Depth of field near the eye: angular blur diameter β = A·|1/d − 1/d_focus|
(A = pupil diameter, from Watson & Yellott 2012's unified pupil formula on the luminance the game's eye-adaptation
law already computes) — a flake 0.3 m away with focus at 10 m and a 4 mm pupil blurs to ~0.74° (~20 display px).
The same blur applies to the nearest rain streaks.

## 6. Mist near the ground; rain against lights

* **Rain as a medium** (the game has a far rain medium): β_ext = (π/2)∫D²N(D)dD (Q_ext = 2) — see the visibility
  numbers in §0. Phase function of a water sphere ≫ λ: diffraction peak + refraction + rainbow at 138° (primary) and
  129° (secondary) — the lamps and the low sun then draw rainbows/glare lawfully.
* **Lights in the rain**: Bevy's own volumetric fog lights the medium from point and spot lights (since Bevy 0.15;
  vendored bevy_pbr, MIT OR Apache-2.0) — feed it the rain's β and phase → lamp cones in rain, 2–4 d. Halos: Sun,
  Ramamoorthi, Narasimhan & Nayar 2005 "A practical analytic single scattering model" (used by NVIDIA's Rain sample);
  the eye's own glare (CIE 146:2002 general disability glare equation, Vos) for the halo around a lamp. The streaks
  near a lamp must take the lamp's light per drop (clustered lights at the drop's position) — that is what makes rain
  visible at night.
* **Splash mist**: no law found that gives the near-ground aerosol of secondary droplets on land; Tatarchuk blurs the rain
  layer and adds a glow alpha. Interim proposal: a near-ground extinction layer ∝ the splashing impact flux (§0) ×
  secondary-droplet volume per splash — a registered gap until a measured source is read.

## 7. Other repositories checked

* O3DE (o3de/o3de): no rain, wetness or snow shading found by code search (licence NOASSERTION on GitHub; Apache-2.0 OR MIT by project statement).
* Filament: no weather; its clear coat (Apache-2.0) is the useful piece (Bevy already ported it).
* GPUOpen/AMD: no rain sample found; FSR 2's reactive and transparency-and-composition masks are the relevant guidance.
* Bevy ecosystem: no maintained rain/snow crate found; bevy_hanabi (MIT OR Apache-2.0) for GPU particle technique only.
* Godot asset "Weather FX Free" (heyheythere): 2-D only, CC BY 4.0 — not relevant.
* Shadertoy (BigWings "Heartfelt", Zavie "Rainier mood", etc.): default CC BY-NC-SA 3.0 → unusable.

## 8. Ranking (on-foot look gained per unit of effort)

1. Near rain composited after the reconstruction at display resolution + Garg–Nayar drop radiance (environment cone +
   Fresnel + sun/lamps per drop) + energy-conserving minimum width (3–5 d; own code, ideas from Tatarchuk/Wicked/NVIDIA).
2. Stateless ripples on puddles and water bound to capillary-gravity dispersion, rate by MP × Atlas
   (2–3 d; start from the MIT WGSL in chaxus/cordon or s4njee/watertemple, Lagarde's 4 layers).
3. Precipitation occlusion map (Wicked's rain blocker / Lagarde's rain depth map) — dry under canopies and
   overhangs, needed by 2, 4, 5 and snow (2–3 d).
4. Puddles in hollows by the water budget over each scan's own height map (Lagarde 3b regions, film as clear coat,
   the existing water reflection) (4–7 d).
5. Stateless splashes from the G-buffer with the Mundo/Cossali thresholds + backlight (5–8 d).
6. Snow: procedural flakes with pupil depth of field and turbulent carry; then snow on meshes by normal + exposure +
   the Snowslide holding law, trees by Hedstrom–Pomeroy (4–6 d + 5–8 d).
Later: own Garg–Nayar streak table (1.5–2 weeks) or ask Columbia CAVE for written permission; lamp cones through
Bevy's volumetric fog (2–4 d); drips under canopies (3–5 d).
