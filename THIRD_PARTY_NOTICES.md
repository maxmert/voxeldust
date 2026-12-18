# Third-party notices

Voxeldust's water drawing (ruling B106) and its clouds (ruling B131) port methods, and may port code, from the projects
below. Their licences ask that these notices travel with the code. No texture, sound or other asset from them is shipped.

## bevy-aqua
- Source: https://github.com/sayhisam1/bevy-aqua
- Licence: MIT OR Apache-2.0 (the licence files `LICENSE-MIT` and `LICENSE-APACHE` of that repository).
- Used for: the water's lighting (the Atlas BSDF with GGX), absorption and scattering by depth, LEADR roughness from the
  slope variance, foam methods, the motion of moving water.

## Crest (via bevy-aqua's ATTRIBUTION.md)
- Source: https://github.com/wave-harmonic/crest
- Copyright (c) 2019 Wave Harmonic and contributors. Licence: MIT.
- Used for: the analytic wave methods bevy-aqua credits to it. Its textures (WaveNormals.png, Foam2.png) are not shipped.

## GodotOceanWaves
- Source: https://github.com/2Retr0/GodotOceanWaves
- Copyright (c) 2024 Ethan Truong. Licence: MIT.
- Used for: the TMA wave spectrum with Hasselmann's directional spread and the finite-depth dispersion.

## Overcast (the weather's look, ruling B405)
- Source: https://github.com/alanfischer/overcast (commit fbaa5bf3, 2026-12-12)
- Copyright (c) 2026 Alan Fischer. Licence: MIT (the licence text below).
- Used for: the rain's drops and the snow's flakes in a box round the eye, their splashes, the far rain's streak columns, the
  wet ground's roughness, its puddles and the rain's ripples on them (`crates/client-render/src/rain_particles.wesl`,
  `vendor/bevy_pbr/src/render/pbr_functions.wesl`), translated from its Godot shaders (`falling.gdshaderinc`, `rain.gdshader`,
  `snow.gdshader`, `splash.gdshader`, `rain_haze.gdshader`, `wet.gdshaderinc`) and its weather node's constants. Its sounds,
  textures and star catalogue are not shipped.

## takram three-geospatial: three-clouds (the clouds, ruling B132)
- Source: https://github.com/takram-design-engineering/three-geospatial (`packages/clouds`, commit b012ad0 of 2026-05-27)
- Copyright (c) 2024 Shota Matsuda. Licence: MIT (the repository's and the package's `LICENSE`).
- Used for: the clouds' drawing whole — the four procedural textures (`clouds_noise.wgsl`), the primary march, the weather,
  the media, the secondary marches, the multiple-scattering octaves, the powder, the sky and ground light, the default
  layers and quality settings (`clouds_march.wgsl`, `clouds_media.wgsl`), the temporal resolve (`clouds_resolve.wgsl`), the
  Beer shadow map with its structured sampling (`clouds_shadow.wgsl`) and its read (`vendor/bevy_pbr/src/atmosphere/
  cloud_shadow.wgsl`), the cascades' fit (`clouds.rs`) and the composite (`clouds_composite.wgsl`). Its own notices travel
  with it: GLM's periodic Perlin noise (MIT, Copyright (c) 2005 G-Truc Creation), three-csm (below) and TileableVolumeNoise
  (below).

## three-csm (the clouds' shadow cascades)
- Source: https://github.com/StrandedKitty/three-csm, as takram's `packages/clouds/src/CascadedShadowMaps.ts` carries it
- Copyright (c) 2019 vtHawk. Licence: MIT (the header of takram's file).
- Used for: the cascades' fit over the camera's frustum (`crates/client-render/src/clouds.rs`, `shadow_cascades`).

## Wicked Engine (the clouds' first bench, retired)
- Source: https://github.com/turanszkij/WickedEngine (`WickedEngine/shaders/volumetricCloud_*.hlsl`,
  `volumetricCloudsHF.hlsli`)
- Copyright (c) 2026 Turánszki János. Licence: MIT.
- Used for: the clouds' first bench (slice C0, 2026-10-26), replaced the same day by takram's clouds; no code of it remains.
  Its noise and weather generator (derived from a repository with no licence) was never used.

## TileableVolumeNoise (the clouds' noise)
- Source: https://github.com/sebh/TileableVolumeNoise
- Copyright (c) 2017 Sébastien Hillaire. Licence: MIT (the repository's `LICENSE.md`).
- Used for: the tileable Worley noise, as takram's clouds carry it (`crates/client-render/src/clouds_noise.wgsl`).

## Published methods (no code)
- Quilez (2017), *Biplanar mapping* (iquilezles.org/articles/biplanar): the clouds' weather read on the planet's two planes
  most square to a point (`crates/client-render/src/clouds_media.wgsl`).
- Heitz and Neyret (2018), *High-Performance By-Example Noise using a Histogram-Preserving Blending Operator*, Proceedings of
  the ACM on Computer Graphics and Interactive Techniques 1(2): the two planes' blend keeping the noise's mean and spread.
- Jeschke, Skřivan, Müller-Fischer, Chentanez, Macklin and Wojtan (2018), *Water Surface Wavelets*, ACM Transactions on
  Graphics 37(4): the profile buffers — the waves as 1D profiles along fixed directions.
- Schneider (2015), *The Real-time Volumetric Cloudscapes of Horizon Zero Dawn*, SIGGRAPH Advances in Real-Time Rendering:
  the clouds' density (the Perlin–Worley base, its erosion, the height profile, the cover's remap).
- Hillaire (2016), *Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite*, SIGGRAPH Physically Based Shading:
  the energy-conserving step and the aerial perspective on the clouds.
- Wrenninge, Kulla and Lundqvist (2013), *Oz: The Great and Volumetric*, SIGGRAPH Talks: the octaves of multiple scattering.
- Jendersie and d'Eon (2023), *An Approximate Mie Scattering Function for Fog and Cloud Rendering*, SIGGRAPH Talks: the
  droplets' phase function.
- Tariq (2007), *Rain*, NVIDIA Direct3D 10 SDK sample and white paper: the rain as GPU particles round the eye, each expanded
  to a streak quad along its motion and lit per drop (`crates/client-render/src/rain_particles.wesl`, ruling B404). Written
  from the white paper; no SDK code or art is copied.
- Garg and Nayar (2003), *Photometric Model of a Rain Drop*, Columbia University technical report, and (2007), *Vision and
  Rain*, International Journal of Computer Vision 75(1): a drop's radiance from its field of view and a streak's share of a
  pixel. Their rain-streak database is not shipped.

## The MIT licence text
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Norway spruce needle optical properties (the conifers' leaf colour, ruling B302)
- Source: Lukeš, P. & Homolová, L., "Optical properties of Norway spruce needles", Mendeley Data, DOI 10.17632/vycrxc4vpz.1;
  described in Hovi, A. et al. (2022), Silva Fennica 56(2):10683.
- Licence: CC BY 4.0.
- Used for: the conifers' law colour and their transmittance by band (`vd_client::substance::PLANT_LAW_COLOUR`,
  `LEAF_TRANSMITTANCE`): the mean of 344 measured reflectance and transmittance spectra folded to linear Rec.709. No data file
  is shipped; three numbers each are derived from it.
