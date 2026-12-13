//! ★ THE GRASS BY LAW — G0's BENCH (the grass design, `docs/investigation/2026-11-29/grass_by_law_design.md`; ruling B310):
//! the owner's Meadow and Mountain grasses placed round the eye by the open ground's own law and drawn by the trees' batched
//! pass (one pipeline, the same light, shadows and wind). ★ Drawn by default from `nm/grass/glb4` beside the ground library (B326);
//! `VD_GRASS=<library folder>` another library, `VD_GRASS=off` a run's control.
//! ★ The herb layer's shade guild (B324–B325): the library's `fern` rows (`nm/grass/glb4`: the Forest pack's ferns) drawn on the
//! ferns' share of the sward (`vd_terrain::substance::ecotone::grass_of_herbs`), at their own heights.
//!
//! - WHERE and HOW MUCH (§3.1–3.2): each 16 m tile's open ground read from the ecotone field at a 4 m lattice
//!   ([`vd_client::ecotone::Field::open_at`]: the trees' canopy `c`, the open ground's green `g`, the open forms' shares); the
//!   grass's sward covers `(1 − c)·share` of the ground with Cai's green `g`, so its leaf area a square metre of ground is
//!   `(1 − c)·share·L`, `L = −2·ln(1 − g)` (Cai's own `k` = ½). Each 1 m cell's clumps are a Poisson count with that leaf area's
//!   mean over the eligible variants' own leaf areas (each variant's one-sided leaf area baked from its mesh and cut-out,
//!   `grass.txt`), at uniform hashed places: the Boolean law the forest's crowns follow, no grid.
//! - HOW TALL (§3.3): JULES's grass allometry `h = 0.5·L^(2/3)` m (Clark et al. 2011, GMD 4:701, Table 7: a NAMED Earth model
//!   calibration); each clump a variant whose own height lies within one octave round `h` (√2 either side; the nearest where
//!   none — a NAMED INTERIM, the variety rule the owner judges), scaled to `h` exactly (B286).
//! - THE WIND: the trees' law with a grass's numbers — the crops' measured first mode (Susko et al. 2019's cereals, 1.37 Hz: a
//!   NAMED INTERIM, Q3) and Dupont et al. 2010's measured lean (a 0.69 m alfalfa canopy's top 0.1 m over at ~10 m/s).
//! - DRAWN to the bench's reach (`VD_GRASS_REACH_M`, 40 m by default), thinned over its last quarter by each clump's own hash.
//!   G0 does not yet hand the ground's grass texture over (design rule 4): the clumps stand over today's ground.

use bevy::prelude::{
    AssetServer, Assets, Commands, Entity, Local, Mesh, Query, Res, ResMut, StandardMaterial, Vec3,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_core::pose::RealmId;
use vd_terrain::forest;
use vd_terrain::substance::LifeForm;

use crate::try_trees::{Variant, load, make_parts, tile_sig};

/// The switch: the grass library's folder (glTFs, their KTX2 textures and `grass.txt`).
const GRASS_ENV: &str = "VD_GRASS";

/// The grass library's folder, `None` with the switch off (or no ground library to stand beside).
pub(crate) fn grass_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> = std::sync::LazyLock::new(|| {
        match std::env::var(GRASS_ENV).ok().as_deref().map(str::trim) {
            Some("off" | "") => None,
            Some(dir) => Some(dir.to_owned()),
            // ★ THE GRASS AND THE FERNS DRAWN BY DEFAULT (B326, the owner: "Default on"): glb4 beside the ground library, as the
            // trees' glb6 (`try_trees::trees_dir`); `VD_GRASS=off` a run's control.
            None => std::env::var("VD_GROUND_LIBRARY").ok().and_then(|lib| {
                let dir = std::path::Path::new(&lib).parent()?.join("nm/grass/glb4");
                dir.join("grass.txt")
                    .is_file()
                    .then(|| dir.to_string_lossy().into_owned())
            }),
        }
    });
    DIR.as_deref()
}

/// The bench's reach, metres (`VD_GRASS_REACH_M`; 40 m otherwise): the price and the seam law are measured on it first.
fn reach_m() -> f64 {
    static R: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VD_GRASS_REACH_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|r: &f64| r.is_finite() && *r > 1.0)
            .unwrap_or(40.0)
    })
}

/// A grass tile's side in rung-0 cells (32 m on a body whose rung-0 cell is a metre: a quarter of the batches 16 m made).
const TILE_CELLS: i32 = 32;
/// The open ground's lattice inside a tile, cells (5 × 5 reads a tile; the field itself is a 16 m law).
const LATTICE_CELLS: i32 = 4;
/// ★ THE BAND (the same numbers as `tree_pass.wesl`'s `GRASS_*`): pixels per `h/d` at the reference view (720 rows, 45°), the
/// last pixel size drawn (B312: "12 px now, bake next" — MEASURED at the savanna: 3 px +53 ms GPU, 6 px +31, 12 px +14), the
/// band's start over its end (a NAMED INTERIM, measured under B27).
const PX_PER_H_OVER_D: f64 = 869.1;
const LAST_PX: f64 = 12.0;
const BAND_FROM: f64 = 0.5;
/// The eye's travel a tile's stored clumps allow before their rank cut is made again on the workers, metres (the cut keeps every
/// clump whose keep could pass its rank within this much nearer).
const RANK_MARGIN_M: f64 = 64.0;
/// ★ THE BATCHES' CUT: the eye's travel a tile's batches allow before they are cut again from its stored clumps, metres — each
/// clump batched only where its keep could pass its rank, and only in the levels its distance could draw, within this much.
const BATCH_MARGIN_M: f64 = 6.0;
/// The level switch's pixels and its dither's width (the shader's `GRASS_LEVEL_PX`, a fifth either way).
const LEVEL_PX: f64 = 12.0;

/// ★ A CLUMP'S KEEP at distance `d` for its height `h` (the shader's `grass_drawn`): one to the band's start, `1 −
/// smoothstep` to its 3 px distance, nought past it.
pub(crate) fn grass_keep(d: f64, h: f64) -> f64 {
    let d1 = PX_PER_H_OVER_D * h / LAST_PX;
    let d0 = BAND_FROM * d1;
    let t = ((d - d0) / (d1 - d0).max(1.0e-6)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// ★ JULES's GRASS ALLOMETRY (Clark et al. 2011, GMD 4:701, eqs 58 and 61, Table 7 [S]: a_wl 0.005, a_ws 1, η_sl 0.01,
/// b_wl 5/3 — `h = (a_wl/(a_ws·η_sl))·L^(b_wl − 1)`), metres for a leaf area index `lai`.
pub(crate) fn jules_height_m(lai: f64) -> f64 {
    0.5 * lai.max(0.0).powf(2.0 / 3.0)
}

/// The leaf area index Cai's green share `g` stands for (`g = 1 − e^(−L/2)`, the law's own `k` = ½).
pub(crate) fn lai_of(green: f64) -> f64 {
    -2.0 * (1.0 - green.clamp(0.0, 0.999)).ln()
}

/// ★ A GRASS'S FIRST MODE, Hz — THE WIND'S ONE CALIBRATION BODY, ALFALFA (the owner, B311: "Alfalfa"; the grass design §3.7, Q3):
/// Py, de Langre & Moulia 2006 (JFM 568:425 [S]: f₀ 1.05 Hz, 0.8–1.5, at h 0.69 m) and Dupont et al. 2010 (JFM 652:5 [S]: the
/// canopy's waving at 1.05 Hz at every wind, no lock-in). No wild grass is measured (Susko et al. 2019's cereals 1.37 Hz beside).
const GRASS_F0_HZ: f64 = 1.05;
/// ★ THE HONAMI'S PHASE SPEED over the canopy top's wind (Dupont et al. 2010 [S]: 1.4 U_h over alfalfa at U_h 1.0–3.9 m/s; 2.0 at
/// the lowest wind) — the gusts' pattern carried downwind at it, its wavelength `λ = c/f₀` (Py 2006's honami at f ≈ f₀).
const HONAMI_C_OVER_UH: f64 = 1.4;
/// ★ THE GRASS'S OWN WIND PROFILE (the grass design §3.7; FAO-56, Allen et al. 1998, Box 4 [S, read 2026-11-29]: "for a wide range
/// of crops" the zero plane displacement `d = 2/3 h` and the momentum roughness `z_om = 0.123 h`, neutral air): the blending height's
/// wind taken down the log law to the grass's top, `U_h = U_bl·ln((h − d)/z_om)/ln((z_bl − d)/z_om)` — about a fifth of the 10 m
/// wind over half-metre grass.
const FAO_D_OVER_H: f64 = 2.0 / 3.0;
const FAO_Z0_OVER_H: f64 = 0.123;
/// The canopy top's `σ_u/u*` (the trees' rule, `try_trees`'s `CANOPY_TURBULENCE` = 1.8 × 0.3; Raupach et al. 1996): the grass's
/// turbulence intensity `σ_u/U_h` = 1.8·κ/ln((h − d)/z_om) by its own profile (0.74).
const SIGMA_U_OVER_USTAR: f64 = 1.8;
/// ★ THE GUST FIELD'S NOISE (MEASURED, `gust_noise_measure.py`): 3D value noise (lattice values uniform in [−1, 1], quintic
/// interpolation) read along random lines — its RMS 0.400, and its premultiplied spectrum `f·S(f)` (the octave carrying the most
/// motion) peaks at a wavelength of 3.24 cells: a band's cell is the honami's wavelength over it.
const GUST_RMS: f64 = 0.400;
const GUST_PEAK_CELLS: f64 = 3.241;
/// The finest band's cell (m) and the field's period in cells (the hash's, 2¹⁶: 4 km at the finest band, unseen past the grass).
const GUST_FINEST_M: f64 = 1.0 / 16.0;
const GUST_PERIOD_CELLS: f64 = 65_536.0;
/// The gust field follows the wind under the eye over three of the grass's own periods (a numerical follow: a season's step or a
/// walk into another wind never jumps the pattern).
const GUST_FOLLOW_PERIODS: f64 = 3.0;
/// ★ A GRASS CANOPY'S MEASURED LEAN: Dupont et al. 2010 (JFM 652:5): a 0.69 m alfalfa canopy's top deflected ~0.1 m at ~10 m/s —
/// the lean over height at that wind.
const GRASS_LEAN_OVER_H_AT_10: f64 = 0.1 / 0.69;
/// The trees' shader's streamlining (`tree_pass.wesl`'s `STREAM_U0`, `STREAM_V`): the lean's law reads it.
const STREAM_U0: f64 = 4.0;
const STREAM_V: f64 = -0.72;

/// ★ THE GRASS'S WIND at its top (the profile above) at `at` for grass `h` metres tall, in the body's axes, with its turbulence
/// intensity in `w` (the trees' pass's wind word). A bench's hold, `VD_GRASS_WIND_MS` (never a default): the grass tops' wind
/// at that speed along the climate's direction (east round the spin axis where it has none).
fn grass_wind(
    cache: &vd_client::artifact_book::ArtifactCache,
    season: Option<i64>,
    at: DVec3,
    h: f64,
) -> bevy::math::Vec4 {
    let (down, i_u) = grass_profile(h);
    let mut v = crate::try_trees::blending_wind(cache, season, at) * down;
    if let Some(held) = grass_wind_held() {
        let east = DVec3::Z.cross(at.normalize()).normalize_or_zero();
        v = v.try_normalize().unwrap_or(east) * held;
    }
    bevy::math::Vec4::new(v.x as f32, v.y as f32, v.z as f32, i_u as f32)
}

/// The grass profile's two numbers for grass `h` metres tall: its top's wind over the blending height's, and its turbulence
/// intensity `σ_u/U_h`.
fn grass_profile(h: f64) -> (f64, f64) {
    let h = h.max(0.05);
    let (d, z0) = (FAO_D_OVER_H * h, FAO_Z0_OVER_H * h);
    let top = ((h - d) / z0).ln();
    (
        top / ((crate::try_trees::BLENDING_M - d) / z0).ln(),
        SIGMA_U_OVER_USTAR * crate::try_trees::KARMAN / top,
    )
}

/// The bench's hold of the grass tops' wind (`VD_GRASS_WIND_MS`, m/s), read once.
fn grass_wind_held() -> Option<f64> {
    static HELD: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *HELD.get_or_init(|| {
        std::env::var("VD_GRASS_WIND_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|v: &f64| v.is_finite() && *v >= 0.0)
    })
}

/// ★ THE HONAMI'S FIELD THIS FRAME (G2): the gusts carried downwind at `c = 1.4 U_h` by their DRIFT (the speed's integral, f64 —
/// continuous through any change of the wind), read at two octave bands round the cell `λ/3.24` (`λ = c/f₀`) and mixed by the
/// upper one's weight. `(drift, speed)` in the body's axes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Gust {
    drift: DVec3,
    speed: DVec3,
    band: u32,
    upper: f64,
}

impl Gust {
    /// The bands' cells (m) for the wavelength `lambda_m`: the lower band's index and the upper one's weight.
    fn bands(lambda_m: f64) -> (u32, f64) {
        let x = (lambda_m / GUST_PEAK_CELLS / GUST_FINEST_M).max(1.0).log2();
        (x.floor() as u32, x.fract())
    }

    /// A band's cell, metres.
    fn cell_m(band: u32) -> f64 {
        GUST_FINEST_M * f64::from(1u32 << band.min(24))
    }

    /// A tile's words for the trees' pass (`TreeBatch::gust`): each band's place for the tile's `anchor` (its cells modulo the
    /// period, the f64 part done here) with its cells per metre; the speed with the upper weight; the band and the scale.
    fn words(&self, anchor: DVec3) -> [bevy::math::Vec4; 4] {
        use bevy::math::Vec4;
        let place = |band: u32| {
            let l = Self::cell_m(band);
            let a = (anchor - self.drift) / l;
            Vec4::new(
                a.x.rem_euclid(GUST_PERIOD_CELLS) as f32,
                a.y.rem_euclid(GUST_PERIOD_CELLS) as f32,
                a.z.rem_euclid(GUST_PERIOD_CELLS) as f32,
                (1.0 / l) as f32,
            )
        };
        [
            place(self.band),
            place(self.band + 1),
            Vec4::new(
                self.speed.x as f32,
                self.speed.y as f32,
                self.speed.z as f32,
                self.upper as f32,
            ),
            Vec4::new(self.band as f32, (1.0 / GUST_RMS) as f32, 0.0, 0.0),
        ]
    }
}

/// A clump's sway words for the trees' shader (`[f₀, κ, h, phase]`): its lean `κ·u²·(u/U₀)^V` meets Dupont's at 10 m/s.
fn grass_sway(h: f64, phase: f64) -> [f32; 4] {
    let kappa = GRASS_LEAN_OVER_H_AT_10 * h / (100.0 * (10.0 / STREAM_U0).powf(STREAM_V));
    [GRASS_F0_HZ as f32, kappa as f32, h as f32, phase as f32]
}

/// ★ THE GRASS TERM'S BAKE (the grass design §2.4, B312; `grass_bake.py` beside the library: its clumps as a sward at the law,
/// Cycles direct light only, orthographic): the green shares baked, the view and sun zeniths, and the table's size.
pub(crate) const BAKE_GREENS: [f32; 4] = [0.2, 0.4, 0.6, 0.8];
const BAKE_ZENITHS: [u32; 5] = [0, 30, 50, 65, 80];
/// The table's `vec4`s: a head (one where held), the greens, each green and view zenith's seven (see [`grass_words`]). (★ B368:
/// B314's fold measured in the game dropped — the far grass is its bake's own light.)
pub(crate) const GRASS_VEC4S: usize = 2 + BAKE_GREENS.len() * BAKE_ZENITHS.len() * 7;

/// A green and view's `k`th word of the term's table (the order [`grass_words`] names).
fn bake_word(w: &[bevy::prelude::Vec4; GRASS_VEC4S], g: usize, v: usize, k: usize) -> f32 {
    w[2 + (g * BAKE_ZENITHS.len() + v) * 7 + k / 4][k % 4]
}

/// ★ A SWARD'S BAKED GREEN for a clump (B368): its place's green `g` between the bake's two nearest greens, the upper with the
/// chance of its share (`u` the clump's own draw) — over the clumps, the term's own interpolation across the greens.
fn green_bin(g: f64, u: f64) -> u8 {
    let step = f64::from(BAKE_GREENS[1] - BAKE_GREENS[0]);
    let x = ((g - f64::from(BAKE_GREENS[0])) / step).clamp(0.0, (BAKE_GREENS.len() - 1) as f64);
    let k = x.floor();
    (k as u8 + u8::from(u < x - k)).min((BAKE_GREENS.len() - 1) as u8)
}

/// The luminance the blades pass from behind over what they reflect at a baked green (its seen blades' mean colour at the
/// view's 50°, B302's measured broad leaf: `try_trees::passed_share`).
fn passed_at(g: usize) -> f64 {
    let w = grass_words();
    let v = 2;
    crate::try_trees::passed_share([
        bake_word(&w, g, v, 0),
        bake_word(&w, g, v, 1),
        bake_word(&w, g, v, 2),
        1.0,
    ])
}

/// ★ A CLUMP'S LIGHT WITHOUT ITS OWN SHADE, AS THE GAME DRAWS IT (B368): over its finest level's triangles, each weighted by the
/// area it shows the eye (`|n·f|`), its normal turned to the eye (the two-sided blade's back face), `max(n·l, 0)` plus the light
/// the blade passes from behind `τ·max(−n·l, 0)` (`tree_pass.wesl`'s blades) — for a view at each of the bake's zeniths (its
/// azimuth round the clump averaged over twelve: the clumps stand turned at random) and a star at each zenith behind the eye and
/// facing it, against a flat plane under an overhead star (the bake's own measure): `[side · 25 + view · 5 + star]`. `None`
/// where a part holds no positions or normals.
fn clump_light(parts: &[&Mesh], tau: f64) -> Option<[f32; 50]> {
    use bevy::mesh::VertexAttributeValues::Float32x3;
    let mut tris: Vec<(f64, [f64; 3])> = Vec::new();
    for m in parts {
        let (Some(Float32x3(p)), Some(Float32x3(n))) = (
            m.attribute(Mesh::ATTRIBUTE_POSITION),
            m.attribute(Mesh::ATTRIBUTE_NORMAL),
        ) else {
            return None;
        };
        let idx: Vec<usize> = m
            .indices()
            .map_or_else(|| (0..p.len()).collect(), |i| i.iter().collect());
        for t in idx.chunks_exact(3) {
            let at = |k: usize| p.get(t[k]).map(|v| v.map(f64::from));
            let (Some(a), Some(b), Some(c)) = (at(0), at(1), at(2)) else {
                continue;
            };
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let g = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area = 0.5 * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let mut s = [0.0f64; 3];
            for &k in t {
                if let Some(v) = n.get(k) {
                    for (o, x) in s.iter_mut().zip(v) {
                        *o += f64::from(*x);
                    }
                }
            }
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            if area > 0.0 && len > 1.0e-9 {
                tris.push((area, s.map(|x| x / len)));
            }
        }
    }
    if tris.is_empty() {
        return None;
    }
    let mut out = [0.0f32; 50];
    for (vi, &zv) in BAKE_ZENITHS.iter().enumerate() {
        let (sv, cv) = f64::from(zv).to_radians().sin_cos();
        for (si, &zs) in BAKE_ZENITHS.iter().enumerate() {
            let (ss, cs) = f64::from(zs).to_radians().sin_cos();
            for (side, sgn) in [(0usize, 1.0f64), (1, -1.0)] {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for k in 0..12 {
                    let (sp, cp) = (f64::from(k) * std::f64::consts::TAU / 12.0).sin_cos();
                    let f = [sv * cp, cv, sv * sp];
                    let l = [sgn * ss * cp, cs, sgn * ss * sp];
                    for (area, n) in &tris {
                        let nf = n[0] * f[0] + n[1] * f[1] + n[2] * f[2];
                        let w = area * nf.abs();
                        let t = if nf >= 0.0 { 1.0 } else { -1.0 };
                        let nl = t * (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]);
                        num += w * (nl.max(0.0) + tau * (-nl).max(0.0));
                        den += w;
                    }
                }
                if den > 0.0 {
                    out[side * 25 + vi * 5 + si] = (num / den) as f32;
                }
            }
        }
    }
    Some(out)
}

/// ★ THE CLUMPS' OWN SHADE (B368, the owner: "Drop folds, fix near"): a clump lit by its pack's up-facing blades alone takes
/// its plane's light with the star behind the eye and none of the light its sward passes with the star facing it, where the
/// term's bake (the engine's rules, Cycles' exact visibility) gives its blades their own shade and the light through them
/// (B314 MEASURED the clumps 1.4–2.0× the term behind, 0.3–0.5 facing) — its star light scaled by the bake's blades' light at
/// its sward's green over its own ([`clump_light`]), `[side · 25 + view · 5 + star]`, as the trees' (`try_trees::own_shade_table`),
/// whole from the eye (the nearest cascade does not resolve a blade); ones where either is not held.
fn grass_own_shade(bin: usize, light: &[f32; 50]) -> [f32; crate::try_trees::OWN_SHADE_WORDS] {
    let mut t = [1.0f32; crate::try_trees::OWN_SHADE_WORDS];
    let w = grass_words();
    if w[0].x < 0.5 || bin >= BAKE_GREENS.len() {
        return t;
    }
    for view in 0..BAKE_ZENITHS.len() {
        for star in 0..BAKE_ZENITHS.len() {
            for side in 0..2 {
                let e = bake_word(&w, bin, view, 6 + star + 5 * side);
                let k = side * 25 + view * 5 + star;
                let l = light[k];
                if l > 1.0e-3 && e > 0.0 {
                    t[k] = e / l;
                }
            }
        }
    }
    t[crate::try_trees::OWN_SHADE_RAMP] = 0.0;
    t[crate::try_trees::OWN_SHADE_RAMP + 1] = 0.0;
    t
}

/// ★ THE GRASS TERM'S TABLE for the ground (`grass_bake.txt` in the library): (0) one where a whole table is held and the
/// clumps are drawn; (1) the greens baked; then for each green and view zenith (0, 30, 50, 65, 80°): (r, g, b, cover) the seen
/// blades' mean base colour (linear) and their share of the view; (sky, soil_sky, E(0°), E(30°)); (E(50°), E(65°), E(80°),
/// E′(0°)); (E′(30°), E′(50°), E′(65°), E′(80°)); (S(0°) … S(65°)); (S(80°), S′(0°), S′(30°), S′(50°)); (S′(65°), S′(80°), 0, 0)
/// — the blades' sky light over an open plane's, the soil's seen sky light, E the blades' mean direct light under a sun of that
/// zenith behind the eye (E′ facing it) and S the seen, sunlit soil's, each against a flat plane's under an overhead sun.
pub(crate) fn grass_words() -> [bevy::prelude::Vec4; GRASS_VEC4S] {
    use bevy::prelude::Vec4;
    static WORDS: std::sync::OnceLock<[Vec4; GRASS_VEC4S]> = std::sync::OnceLock::new();
    *WORDS.get_or_init(|| {
        let mut w = [Vec4::ZERO; GRASS_VEC4S];
        let Some(dir) = grass_dir() else {
            return w;
        };
        let Ok(text) = std::fs::read_to_string(format!("{dir}/grass_bake.txt")) else {
            return w;
        };
        let zi = |t: &str| {
            t.parse::<u32>()
                .ok()
                .and_then(|t| BAKE_ZENITHS.iter().position(|&z| z == t))
        };
        let num = |t: &str| t.parse::<f32>().unwrap_or(0.0);
        let mut gi = None;
        let mut held = 0;
        // (Each green's and view's seven, as named in the head comment.)
        let cell = |w: &mut [Vec4; GRASS_VEC4S], g: usize, v: usize, k: usize, x: f32| {
            let base = 2 + (g * BAKE_ZENITHS.len() + v) * 7;
            w[base + k / 4][k % 4] = x;
        };
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.first().copied() {
                Some("g") if f.len() >= 2 => {
                    let g = num(f[1]);
                    gi = BAKE_GREENS.iter().position(|&x| (x - g).abs() < 1e-3);
                }
                Some("view") if f.len() >= 12 => {
                    let (Some(g), Some(v)) = (gi, zi(f[1])) else {
                        continue;
                    };
                    for (k, x) in [
                        num(f[5]),
                        num(f[6]),
                        num(f[7]),
                        num(f[3]),
                        num(f[9]),
                        num(f[11]),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        cell(&mut w, g, v, k, x);
                    }
                    held += 1;
                }
                Some("sun") if f.len() >= 8 => {
                    let (Some(g), Some(v), Some(s)) = (gi, zi(f[1]), zi(f[2])) else {
                        continue;
                    };
                    let facing = f[3] == "180";
                    let e = 6 + s + if facing { 5 } else { 0 };
                    let soil = 16 + s + if facing { 5 } else { 0 };
                    cell(&mut w, g, v, e, num(f[5]));
                    cell(&mut w, g, v, soil, num(f[7]));
                }
                _ => {}
            }
        }
        // (A soil reading of nought beside a lit one at the same sun's zenith is a lost frame — MEASURED: Cycles on Metal returned
        // ~5 % black frames, some again on every retry: the sun's other side stands in for it.)
        for g in 0..BAKE_GREENS.len() {
            for v in 0..BAKE_ZENITHS.len() {
                let base = 2 + (g * BAKE_ZENITHS.len() + v) * 7;
                for s in 0..BAKE_ZENITHS.len() {
                    let (kb, kf) = (16 + s, 21 + s);
                    let (b, f) = (w[base + kb / 4][kb % 4], w[base + kf / 4][kf % 4]);
                    if b == 0.0 && f > 0.0 {
                        w[base + kb / 4][kb % 4] = f;
                    } else if f == 0.0 && b > 0.0 {
                        w[base + kf / 4][kf % 4] = b;
                    }
                }
            }
        }
        if held == BAKE_GREENS.len() * BAKE_ZENITHS.len() {
            // (y: one under the bench's `VD_GRASS_TERM_ONLY=1` — no clumps, the term drawn whole at every distance: the near
            // tone of the bake against the clumps' own, a measurement.)
            w[0] = Vec4::new(1.0, f32::from(u8::from(term_only())), 0.0, 0.0);
            w[1] = Vec4::from_array(BAKE_GREENS);
        }
        tracing::info!(held, "B312: the grass term's bake");
        w
    })
}

/// The bench's term-only switch (`VD_GRASS_TERM_ONLY=1`): no clumps drawn, the grass term whole at every distance.
fn term_only() -> bool {
    std::env::var("VD_GRASS_TERM_ONLY").is_ok_and(|v| v.trim() == "1")
}

/// One variant of the library: its own height, its one-sided leaf area (`grass.txt`) and its foot's reach, metres — ★ and
/// whether it is a SHADE HERB (a fern, B324: the table's sixth word `fern`), drawn only for the herb layer's shade guild.
#[derive(Clone, Copy, Debug)]
struct Info {
    height_m: f64,
    leaf_m2: f64,
    reach_m: f64,
    fern: bool,
}

/// The library's table (`grass.txt`: a line a variant — name, height m, nadir cover m², reach m, leaf area m², and `fern` for a
/// shade herb).
fn table(dir: &str) -> std::collections::BTreeMap<String, Info> {
    std::fs::read_to_string(format!("{dir}/grass.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let num = |i: usize| w.get(i).and_then(|v| v.parse::<f64>().ok());
            let info = Info {
                height_m: num(1)?,
                reach_m: num(3)?,
                leaf_m2: num(4)?,
                fern: w.get(5) == Some(&"fern"),
            };
            let name = (*w.first()?).to_owned();
            (info.height_m > 0.0 && info.leaf_m2 > 0.0).then_some((name, info))
        })
        .collect()
}

/// The grass variants eligible for a law height `h`: own heights within one octave round it (√2 either side), else the nearest
/// (the shade herbs never).
fn eligible(infos: &[Info], h: f64) -> Vec<usize> {
    let rowed = || (0..infos.len()).filter(|&k| infos[k].leaf_m2.is_finite() && !infos[k].fern);
    let near: Vec<usize> = rowed()
        .filter(|&k| (infos[k].height_m / h).ln().abs() <= std::f64::consts::LN_2 / 2.0)
        .collect();
    if !near.is_empty() {
        return near;
    }
    rowed()
        .min_by(|&a, &b| {
            (infos[a].height_m / h)
                .ln()
                .abs()
                .total_cmp(&(infos[b].height_m / h).ln().abs())
        })
        .into_iter()
        .collect()
}

/// A 64-bit mix (splitmix64's finaliser) of a cell's words and a draw's index.
fn mix(words: [u64; 4]) -> u64 {
    let mut h = 0x243F_6A88_85A3_08D3u64;
    for w in words {
        h ^= w
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    }
    h
}

/// A uniform draw in [0, 1) from a hash.
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// A Poisson count of mean `mean` from the uniform `u` (the inverse of its distribution; the means here are a few).
fn poisson(mean: f64, u: f64) -> u32 {
    if mean <= 0.0 {
        return 0;
    }
    let (mut k, mut p) = (0u32, (-mean).exp());
    let mut cdf = p;
    while u > cdf && k < 1_000 {
        k += 1;
        p *= mean / f64::from(k);
        cdf += p;
    }
    k
}

/// A placed clump: its foot (the body's frame), its turn, its variant, its scale, its handover draw and its height.
#[derive(Clone, Copy, Debug)]
struct Clump {
    pos: DVec3,
    turn: DQuat,
    variant: u16,
    scale: f32,
    keep: f32,
    height_m: f32,
    /// Its level switch's dither (0–1).
    dither: f32,
    /// ★ Its green seasons (B315: bit `s` the record's season `s`, the law at its nearest lattice point).
    seasons: u16,
    /// ★ Its sward's baked green (B368, [`green_bin`]): the term's bake its own shade reads.
    bin: u8,
}

/// A tile: its face and its index along the face's two axes, in [`TILE_CELLS`] cells.
type TileId = (u8, i32, i32);

/// ★ ONE TILE'S CLUMPS BY THE LAW (the module's head): `None` while an input is not here (the field, the ground).
fn tile_clumps(
    realm: RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    (face, ti, tj): TileId,
    infos: &[Info],
    eye: DVec3,
) -> Option<(Vec<Clump>, bool)> {
    let face_id = vd_seed::bend::Face::from_index(face)?;
    let lattice = body.macro_lattice()?;
    let mut field = vd_client::ecotone::Field::new(body, cache, realm, &lattice, words)?;
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let cells_rung0 = body.ladder().cells_per_edge(0);
    let radius = body.radius_m();
    let sea = radius + f64::from(cache.head.sea_m);
    let (i0, j0) = (ti * TILE_CELLS, tj * TILE_CELLS);
    let dir_at = |cu: f64, cv: f64| {
        DVec3::from_array(vd_seed::bend::direction(
            face_id,
            cu / n0 * 2.0 - 1.0,
            cv / n0 * 2.0 - 1.0,
        ))
    };
    // The open ground on the tile's lattice: the sward's cover share and its green.
    let m = (TILE_CELLS / LATTICE_CELLS + 1) as usize;
    let mut sward = vec![(0.0f64, 0.0f64, 0.0f64); m * m];
    let mut green = vec![u16::MAX; m * m];
    for b in 0..m {
        for a in 0..m {
            let (cu, cv) = (
                f64::from(i0 + a as i32 * LATTICE_CELLS),
                f64::from(j0 + b as i32 * LATTICE_CELLS),
            );
            let nodes: Vec<(f64, u32)> =
                forest::nodes_around(&lattice, face_id, 0, (cu.floor() as i32, cv.floor() as i32))
                    .iter()
                    .map(|&(n, w)| (w.to_f64(), n))
                    .collect();
            let (c, g, shares, ferns) = field.open_at(face_id, (cu, cv), &nodes)?;
            green[b * m + a] = field
                .grass_seasons(face_id, (cu, cv), &nodes)
                .map_or(u16::MAX, |x| x as u16);
            sward[b * m + a] = (
                ((1.0 - c) * shares[LifeForm::Grass as usize]).clamp(0.0, 1.0),
                g.clamp(0.0, 0.999),
                ferns,
            );
        }
    }
    let read = |x: f64, y: f64| {
        let (fx, fy) = (x / f64::from(LATTICE_CELLS), y / f64::from(LATTICE_CELLS));
        let (ax, ay) = (
            (fx.floor() as usize).min(m - 2),
            (fy.floor() as usize).min(m - 2),
        );
        let (tx, ty) = (fx - ax as f64, fy - ay as f64);
        let at = |a: usize, b: usize| sward[b * m + a];
        let lerp = |p: (f64, f64, f64), q: (f64, f64, f64), t: f64| {
            (
                p.0 + (q.0 - p.0) * t,
                p.1 + (q.1 - p.1) * t,
                p.2 + (q.2 - p.2) * t,
            )
        };
        lerp(
            lerp(at(ax, ay), at(ax + 1, ay), tx),
            lerp(at(ax, ay + 1), at(ax + 1, ay + 1), tx),
            ty,
        )
    };
    // ★ The shade herbs' variants (B324: the table's `fern` rows).
    let shade_herbs: Vec<usize> = (0..infos.len())
        .filter(|&k| infos[k].fern && infos[k].leaf_m2.is_finite())
        .collect();
    let mut out = Vec::new();
    let mut complete = true;
    let eye_r = eye.length();
    for j in 0..TILE_CELLS {
        for i in 0..TILE_CELLS {
            let (share, g, ferns) = read(f64::from(i) + 0.5, f64::from(j) + 0.5);
            if share <= 1.0e-3 || g <= 1.0e-3 {
                continue;
            }
            let lai = lai_of(g);
            let h = jules_height_m(lai);
            let (cu, cv) = (f64::from(i0 + i), f64::from(j0 + j));
            let corners = [dir_at(cu, cv), dir_at(cu + 1.0, cv), dir_at(cu, cv + 1.0)];
            let area = ((corners[1] - corners[0]) * radius)
                .cross((corners[2] - corners[0]) * radius)
                .length();
            let words = [
                u64::from(face),
                (i0 + i) as u32 as u64,
                (j0 + j) as u32 as u64,
            ];
            // ★ THE HERB LAYER'S TWO GUILDS (B324's split): the grass at the law's height on its share of the sward, the shade
            // herbs (the ferns) at their own heights (a NAMED interim: no fern height law) on the rest — each its own draws (the
            // grass's exactly today's where no fern stands).
            for fern in [false, true] {
                let (kind_share, pick) = if fern {
                    (share * ferns, shade_herbs.clone())
                } else {
                    (share * (1.0 - ferns), eligible(infos, h))
                };
                if kind_share <= 1.0e-4 || pick.is_empty() {
                    continue;
                }
                let size = |v: usize| if fern { infos[v].height_m } else { h };
                let mean_leaf = pick
                    .iter()
                    .map(|&k| infos[k].leaf_m2 * (size(k) / infos[k].height_m).powi(2))
                    .sum::<f64>()
                    / pick.len() as f64;
                let salt = u64::from(fern) << 40;
                let n = poisson(
                    area * kind_share * lai / mean_leaf.max(1.0e-6),
                    unit(mix([words[0], words[1], words[2], salt])),
                );
                for k in 1..=n {
                    let r = |s: u64| {
                        unit(mix([
                            words[0],
                            words[1],
                            words[2],
                            salt + u64::from(k) * 8 + s,
                        ]))
                    };
                    let up = dir_at(cu + r(1), cv + r(2));
                    let v = pick[((r(3) * pick.len() as f64) as usize).min(pick.len() - 1)];
                    let hv = size(v);
                    // ★ THE RANK CUT: a clump whose keep cannot pass its rank within the margin's travel is not stored.
                    let rank = r(5);
                    if rank
                        >= grass_keep(((up * eye_r - eye).length() - RANK_MARGIN_M).max(0.0), hv)
                    {
                        complete = false;
                        continue;
                    }
                    let Some(ground) =
                        vd_client::chunks::drawn_between_m(body, Some(cache), up.to_array())
                    else {
                        continue;
                    };
                    // ★ B344: never in a river's own water (a narrower river is only a share of its cell's wet mark).
                    if vd_client::ecotone::in_river(cache, up.to_array(), cells_rung0) {
                        continue;
                    }
                    match vd_client::ecotone::dry_at(cache, up.to_array(), cells_rung0) {
                        Some(dry) if dry < 0.5 => continue,
                        Some(_) => {}
                        None if ground <= sea => continue,
                        None => {}
                    }
                    let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
                    let north = up.cross(east);
                    let angle = r(4) * std::f64::consts::TAU;
                    let x = east * angle.cos() + north * angle.sin();
                    out.push(Clump {
                        pos: up * ground,
                        turn: DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up))),
                        variant: v as u16,
                        scale: (hv / infos[v].height_m) as f32,
                        keep: rank as f32,
                        height_m: hv as f32,
                        dither: r(6) as f32,
                        bin: green_bin(g, r(7)),
                        seasons: {
                            let near = |x: f64| {
                                ((x / f64::from(LATTICE_CELLS)).round() as usize).min(m - 1)
                            };
                            green[near(f64::from(j) + r(2)) * m + near(f64::from(i) + r(1))]
                        },
                    });
                }
            }
        }
    }
    Some((out, complete))
}

/// A tile's clumps asked of the worker.
struct Job {
    generation: u64,
    realm: RealmId,
    body: std::sync::Arc<vd_terrain::BodyDefinition>,
    cache: std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
    words: vd_terrain::substance::SubstanceWords,
    tile: TileId,
    sig: u64,
    infos: std::sync::Arc<Vec<Info>>,
    eye: DVec3,
}

/// A tile's clumps made: the job's generation, the tile, its fingerprint, the eye it was cut for, its clumps and whether none
/// was cut (`None`: an input not here yet).
type Made = (u64, TileId, u64, DVec3, Option<(Vec<Clump>, bool)>);

/// The grass's worker: the asked tiles and the made ones.
struct Worker {
    jobs: std::sync::Mutex<std::collections::VecDeque<Job>>,
    wake: std::sync::Condvar,
    made: std::sync::Mutex<Vec<Made>>,
}

/// The grass's worker threads (the trees' workers hold their own share of the cores).
const GRASS_WORKERS: usize = 3;

/// The workers, started at the first ask.
fn worker() -> &'static Worker {
    static W: std::sync::OnceLock<&'static Worker> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let w: &'static Worker = Box::leak(Box::new(Worker {
            jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
            wake: std::sync::Condvar::new(),
            made: std::sync::Mutex::new(Vec::new()),
        }));
        for k in 0..GRASS_WORKERS {
            let spawned = std::thread::Builder::new()
                .name(format!("vd-grass-{k}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let mut q = w
                                .jobs
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                if let Some(j) = q.pop_front() {
                                    break j;
                                }
                                q = w
                                    .wake
                                    .wait(q)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        };
                        let started = std::time::Instant::now();
                        let clumps = tile_clumps(
                            job.realm,
                            (&job.body, &job.cache, job.words),
                            job.tile,
                            &job.infos,
                            job.eye,
                        );
                        tracing::debug!(
                            tile = ?job.tile,
                            clumps = clumps.as_ref().map_or(0, |c| c.0.len()),
                            ms = started.elapsed().as_millis() as u64,
                            "G0: a tile's grass made"
                        );
                        w.made
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push((job.generation, job.tile, job.sig, job.eye, clumps));
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "G0: the grass's worker did not start");
            }
        }
        w
    })
}

/// One tile held: its clumps, its fingerprint, the eye its rank cut was made for and whether it cut none, its anchor and
/// frame, its batches (made once: every clump's keep and level are tested on the GPU each frame).
struct TileState {
    clumps: Vec<Clump>,
    sig: u64,
    eye: DVec3,
    complete: bool,
    anchor: DVec3,
    frame: u64,
    /// Where its batches were last cut (`None`: not yet).
    grouped: Option<DVec3>,
    batches: Vec<Entity>,
    /// The instances its batches hold (a reading).
    batched: usize,
    wind: Option<(Option<i64>, bevy::math::Vec4)>,
    /// Its clumps' mean height (m; its grass wind's).
    h_mean: f64,
    /// ★ The ramp's clock when it was first made (2026-12-12, `try_trees::tile_fade`): its clumps fade in from it; a tile made
    /// again keeps its first.
    shown_at: Option<u32>,
}

/// The grass's state: its variants, their table, its tiles.
#[derive(Default)]
pub(crate) struct GrassState {
    variants: Vec<Variant>,
    infos: Option<std::sync::Arc<Vec<Info>>>,
    realm: Option<RealmId>,
    generation: u64,
    tiles: std::collections::BTreeMap<TileId, TileState>,
    asked: std::collections::BTreeMap<TileId, u64>,
    reach: std::collections::BTreeMap<bevy::asset::AssetId<Mesh>, f32>,
    /// ★ Each variant's own shade at each baked green (B368, [`grass_own_shade`]), made once its finest level's meshes are here.
    own: std::collections::BTreeMap<
        (usize, u8),
        std::sync::Arc<[f32; crate::try_trees::OWN_SHADE_WORDS]>,
    >,
    frames: u64,
    /// The tallest grass's 3 px distance among the tiles made (the wanted ring's radius follows it).
    far_m: f64,
    /// ★ The honami's field (G2): its drift and speed, and the clock it was last stepped at.
    gust: Option<(Gust, f64)>,
    /// The wind the field follows (the grass tops' under the eye, followed over [`GUST_FOLLOW_PERIODS`]).
    followed: Option<DVec3>,
}

/// The tile holding the direction `d` and the tiles' count along a face's edge.
fn tile_of(body: &vd_terrain::BodyDefinition, d: DVec3) -> (TileId, i32) {
    let n0 = body.ladder().cells_per_edge(0);
    let d = d.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let at = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(n0)).floor() as i32;
    let n_tiles = (n0 as i32).div_euclid(TILE_CELLS);
    (
        (
            face.index(),
            at(t).div_euclid(TILE_CELLS).clamp(0, n_tiles - 1),
            at(s).div_euclid(TILE_CELLS).clamp(0, n_tiles - 1),
        ),
        n_tiles,
    )
}

/// A tile's centre direction.
fn tile_centre(body: &vd_terrain::BodyDefinition, (face, ti, tj): TileId) -> Option<DVec3> {
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let f = vd_seed::bend::Face::from_index(face)?;
    let c = |t: i32| (f64::from(t * TILE_CELLS) + f64::from(TILE_CELLS) / 2.0) / n0 * 2.0 - 1.0;
    Some(DVec3::from_array(vd_seed::bend::direction(f, c(ti), c(tj))))
}

/// ★ THE GRASS: load the variants, ask the worker for the tiles round the eye, batch each tile's clumps in its own frame.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_grass(
    terrain: Res<crate::terrain::Terrain>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    gltf_meshes: Res<Assets<bevy::gltf::GltfMesh>>,
    gltf_materials: Res<Assets<bevy::gltf::GltfMaterial>>,
    meshes: Res<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut state: Local<GrassState>,
    mut commands: Commands,
    mut batches: Query<&mut crate::tree_pass::TreeBatch>,
    time: Res<bevy::time::Time>,
) {
    let Some(dir) = grass_dir() else {
        return;
    };
    if term_only() {
        return;
    }
    if state.variants.is_empty() {
        load(dir, &asset_server, &mut state.variants);
    }
    make_parts(
        (&gltfs, &gltf_meshes, &gltf_materials, &meshes),
        &mut materials,
        &mut state.variants,
    );
    if state.variants.is_empty()
        || state
            .variants
            .iter()
            .any(|v| v.height_m.is_none() || v.parts.iter().any(Option::is_none))
    {
        return;
    }
    // The table's rows in the variants' order (a variant with no row is never drawn).
    if state.infos.is_none() {
        let t = table(dir);
        let infos: Vec<Info> = state
            .variants
            .iter()
            .map(|v| {
                t.get(&v.name).copied().unwrap_or(Info {
                    height_m: v.height_m.unwrap_or(1.0),
                    leaf_m2: f64::INFINITY,
                    reach_m: 1.0,
                    fern: false,
                })
            })
            .collect();
        tracing::info!(
            variants = infos.len(),
            rows = t.len(),
            "G0: the grass library"
        );
        state.infos = Some(std::sync::Arc::new(infos));
    }
    let Some(infos) = state.infos.clone() else {
        return;
    };
    let Some((realm, centre, facing)) =
        terrain.drawn_placements().find(|(realm, centre, facing)| {
            terrain.lane.body(*realm).is_some_and(|b| {
                (facing.inverse() * -*centre).length() - b.radius_m()
                    < crate::try_trees::EYE_OVER_RADIUS_M
            })
        })
    else {
        return;
    };
    let eye = facing.inverse() * -centre;
    let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm)) else {
        return;
    };
    let Some(words) = terrain.lane.parents().details().nodes().words(realm) else {
        return;
    };
    let season = terrain.lane.season_step(realm);
    // ★ The season the grass reads (B315): its place among the record's seasons and their count.
    let season_now = crate::try_trees::season_place(cache, season)
        .map_or(bevy::math::Vec2::ZERO, |(p, n)| bevy::math::Vec2::new(p, n));
    let state = &mut *state;
    if state.realm != Some(realm) {
        for t in state.tiles.values() {
            for &e in &t.batches {
                commands.entity(e).despawn();
            }
        }
        state.tiles.clear();
        state.asked.clear();
        state.realm = Some(realm);
        state.generation += 1;
    }
    state.frames += 1;
    // ★ THE WANTED RING: the tallest grass made so far to its 3 px distance (the bench's `VD_GRASS_REACH_M` the first ring's
    // radius before any tile reports), nearest first.
    let reach = if state.far_m > 0.0 {
        state.far_m.max(reach_m())
    } else {
        reach_m()
    };
    // The eye's height over the ground: past the reach no tile is wanted.
    let ground = vd_client::chunks::drawn_field_m(body, Some(cache), eye.normalize().to_array(), 0)
        .unwrap_or(body.radius_m());
    let over = (eye.length() - ground).max(0.0);
    let mut wanted = std::collections::BTreeSet::new();
    let mut order: Vec<(f64, TileId)> = Vec::new();
    if over < reach {
        let (home, n_tiles) = tile_of(body, eye);
        let span = (reach / f64::from(TILE_CELLS)).ceil() as i32 + 1;
        for dj in -span..=span {
            for di in -span..=span {
                let t = (home.0, home.1 + di, home.2 + dj);
                if t.1 < 0 || t.2 < 0 || t.1 >= n_tiles || t.2 >= n_tiles {
                    continue;
                }
                if let Some(c) = tile_centre(body, t) {
                    let half = f64::from(TILE_CELLS) * 0.75;
                    let d = (c * ground - eye).length();
                    if d < reach + half {
                        wanted.insert(t);
                        order.push((d, t));
                    }
                }
            }
        }
    }
    // Ask the worker for the wanted tiles not held or held on stale inputs.
    {
        let w = worker();
        let mut q = w
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.retain(|j| j.generation == state.generation && wanted.contains(&j.tile));
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, t) in &order {
            let Some(c) = tile_centre(body, t) else {
                continue;
            };
            let sig = tile_sig(cache, c);
            // (A tile whose rank cut dropped clumps is cut again once the eye has used half its margin.)
            let held = state.tiles.get(&t).is_some_and(|s| {
                s.sig == sig && (s.complete || s.eye.distance(eye) < RANK_MARGIN_M / 2.0)
            });
            if held || state.asked.get(&t) == Some(&sig) {
                continue;
            }
            state.asked.insert(t, sig);
            q.push_back(Job {
                generation: state.generation,
                realm,
                body: std::sync::Arc::clone(body),
                cache: std::sync::Arc::clone(cache),
                words,
                tile: t,
                sig,
                infos: std::sync::Arc::clone(&infos),
                eye,
            });
        }
        w.wake.notify_all();
    }
    // Take the made tiles.
    let made: Vec<Made> = std::mem::take(
        &mut *worker()
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (generation, tile, sig, cut_eye, clumps) in made {
        if generation != state.generation {
            continue;
        }
        state.asked.remove(&tile);
        let Some((clumps, complete)) = clumps else {
            continue;
        };
        if let Some(top) = clumps
            .iter()
            .map(|c| f64::from(c.height_m))
            .reduce(f64::max)
        {
            state.far_m = state.far_m.max(PX_PER_H_OVER_D * top / LAST_PX);
        }
        let anchor = tile_centre(body, tile).unwrap_or(DVec3::Z) * ground;
        let h_mean = if clumps.is_empty() {
            0.5
        } else {
            clumps.iter().map(|c| f64::from(c.height_m)).sum::<f64>() / clumps.len() as f64
        };
        let shown_at = state
            .tiles
            .get(&tile)
            .map_or(Some(terrain.frame_ticks), |old| old.shown_at);
        let frame = (1u64 << 63)
            ^ (state.generation << 48)
            ^ (u64::from(tile.0) << 40)
            ^ ((tile.1 as u32 as u64) << 20)
            ^ (tile.2 as u32 as u64 & 0xF_FFFF);
        if let Some(old) = state.tiles.insert(
            tile,
            TileState {
                clumps,
                sig,
                eye: cut_eye,
                complete,
                anchor,
                frame,
                grouped: None,
                batches: Vec::new(),
                batched: 0,
                wind: None,
                h_mean,
                shown_at,
            },
        ) {
            for e in old.batches {
                commands.entity(e).despawn();
            }
        }
    }
    // Let go of the tiles no longer wanted.
    let gone: Vec<TileId> = state
        .tiles
        .keys()
        .filter(|t| !wanted.contains(t))
        .copied()
        .collect();
    for t in gone {
        if let Some(s) = state.tiles.remove(&t) {
            for e in s.batches {
                commands.entity(e).despawn();
            }
        }
    }
    // ★ THE HONAMI'S FIELD STEPPED (G2): the grass tops' wind under the eye (the nearest tile's grass), followed over three of
    // its periods; the drift advanced by `c = 1.4 U_h` along it over the clock's step (the trees' sway clock); the bands round
    // `λ = c/f₀`.
    let t_now = time.elapsed_secs_f64() * crate::tree_pass::sway_time_rate();
    let gust = state
        .tiles
        .values()
        .min_by(|a, b| {
            (a.anchor - eye)
                .length()
                .total_cmp(&(b.anchor - eye).length())
        })
        .map(|near| {
            let w = grass_wind(cache, season, eye, near.h_mean);
            DVec3::new(f64::from(w.x), f64::from(w.y), f64::from(w.z))
        })
        .map(|target| {
            let (mut g, last) = state.gust.unwrap_or((
                Gust {
                    drift: DVec3::ZERO,
                    speed: DVec3::ZERO,
                    band: 0,
                    upper: 0.0,
                },
                t_now,
            ));
            let dt = (t_now - last).max(0.0);
            let followed = match state.followed {
                Some(f) => {
                    f + (target - f) * (1.0 - (-dt * GRASS_F0_HZ / GUST_FOLLOW_PERIODS).exp())
                }
                None => target,
            };
            state.followed = Some(followed);
            g.drift += g.speed * dt;
            g.speed = followed * HONAMI_C_OVER_UH;
            (g.band, g.upper) = Gust::bands(g.speed.length() / GRASS_F0_HZ);
            state.gust = Some((g, t_now));
            g
        });
    // ★ Each made tile's batches, ONCE: every clump in each of its variant's levels, its keep and its level tested on the GPU
    // each frame (`tree_pass.wesl`'s `grass_drawn`) — no regroup as the eye moves, so no ring and no step.
    let variants = &state.variants;
    let state_own = &mut state.own;
    for tile in state.tiles.values_mut() {
        if tile
            .grouped
            .is_some_and(|g| g.distance(eye) < BATCH_MARGIN_M / 2.0)
        {
            continue;
        }
        tile.grouped = Some(eye);
        for e in tile.batches.drain(..) {
            commands.entity(e).despawn();
        }
        let mut groups: std::collections::BTreeMap<
            (usize, usize, usize, u8),
            Vec<crate::tree_pass::TreeInstance>,
        > = std::collections::BTreeMap::new();
        for c in &tile.clumps {
            let h = f64::from(c.height_m);
            let d = (c.pos - eye).length();
            if f64::from(c.keep) >= grass_keep((d - BATCH_MARGIN_M).max(0.0), h) {
                continue;
            }
            let v = usize::from(c.variant);
            let levels = variants[v].parts.len().min(2);
            let foot = (c.pos - tile.anchor).as_vec3();
            let turn = c.turn.as_quat();
            let info = infos[v];
            // The levels its distance could draw within the margin (its switch dithered a fifth either way).
            let switch_d = PX_PER_H_OVER_D * h / LEVEL_PX;
            let near = d - BATCH_MARGIN_M < 1.1 * switch_d;
            let far = d + BATCH_MARGIN_M > 0.9 * switch_d;
            for lod in 0..levels {
                if levels == 2 && ((lod == 0 && !near) || (lod == 1 && !far)) {
                    continue;
                }
                // (The rank in the fraction, the level in twos: a single level drawn at every distance.)
                let word = c.keep.min(0.9999) + 2.0 * if levels == 1 { 2.0 } else { lod as f32 };
                for i in 0..variants[v].parts[lod].as_ref().map_or(0, Vec::len) {
                    groups.entry((v, lod, i, c.bin)).or_default().push(
                        crate::tree_pass::TreeInstance {
                            foot_scale: [foot.x, foot.y, foot.z, c.scale],
                            turn: [turn.x, turn.y, turn.z, turn.w],
                            // (y: the green seasons' bits in the whole part, the level's dither in the fraction — a float
                            // holds 16 bits whole and 1/256 of a fraction.)
                            stretch: [
                                1.0,
                                f32::from(c.seasons) + c.dither.min(0.996),
                                (info.reach_m * f64::from(c.scale)) as f32,
                                word,
                            ],
                            sway: grass_sway(f64::from(c.height_m), f64::from(c.keep)),
                        },
                    );
                }
            }
        }
        tile.batched = groups.values().map(Vec::len).sum();
        for ((v, lod, i, bin), instances) in groups {
            // ★ THE CLUMPS' OWN SHADE (B368): the variant's at its sward's baked green, made once its finest level is here.
            let own = match state_own.get(&(v, bin)) {
                Some(t) => Some(std::sync::Arc::clone(t)),
                None => variants[v]
                    .parts
                    .first()
                    .and_then(Option::as_ref)
                    .and_then(|parts| {
                        let ms: Option<Vec<&Mesh>> =
                            parts.iter().map(|(m, _)| meshes.get(m)).collect();
                        clump_light(&ms?, passed_at(usize::from(bin)))
                    })
                    .map(|light| {
                        let t = std::sync::Arc::new(grass_own_shade(usize::from(bin), &light));
                        state_own.insert((v, bin), std::sync::Arc::clone(&t));
                        t
                    }),
            };
            let Some((mesh, material)) = variants[v].parts[lod]
                .as_ref()
                .and_then(|p| p.get(i))
                .cloned()
            else {
                continue;
            };
            let Some(m) = materials.get(&material) else {
                continue;
            };
            let Some(base) = m.base_color_texture.clone() else {
                continue;
            };
            let look = crate::tree_pass::TreeLook {
                base,
                normal: m.normal_map_texture.clone(),
                orm: m.metallic_roughness_texture.clone(),
                cutout: true,
                double_sided: true,
                grass: true,
                rock: false,
                passes_light: false,
                impostor: false,
                far: false,
                gpu: None,
            };
            let r = *state.reach.entry(mesh.id()).or_insert_with(|| {
                match meshes
                    .get(&mesh)
                    .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
                {
                    Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p
                        .iter()
                        .map(|v| Vec3::from(*v).length())
                        .fold(0.0, f32::max),
                    _ => 2.0,
                }
            });
            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for t in &instances {
                let f = Vec3::new(t.foot_scale[0], t.foot_scale[1], t.foot_scale[2]);
                let reach = r * t.foot_scale[3];
                lo = lo.min(f - Vec3::splat(reach));
                hi = hi.max(f + Vec3::splat(reach));
            }
            let o = centre + facing * tile.anchor;
            let wind = match tile.wind {
                Some((at, w)) if at == season => w,
                _ => {
                    let w = grass_wind(cache, season, tile.anchor, tile.h_mean);
                    tile.wind = Some((season, w));
                    w
                }
            };
            let e = commands
                .spawn(crate::tree_pass::TreeBatch {
                    mesh,
                    look,
                    instances: instances.into(),
                    origin: Vec3::new(o.x as f32, o.y as f32, o.z as f32),
                    facing: facing.as_quat(),
                    frame: tile.frame,
                    bounds: (lo, hi),
                    up: (facing * tile.anchor.normalize()).as_vec3(),
                    wind,
                    season: season_now,
                    gust: gust.map_or([bevy::math::Vec4::ZERO; 4], |g| g.words(tile.anchor)),
                    reach_m: 0.0,
                    size_max_m: 0.0,
                    own,
                    fade: crate::try_trees::tile_fade(tile.shown_at, terrain.frame_ticks),
                })
                .id();
            tile.batches.push(e);
        }
    }
    // Every tile's frame against the eye this frame (and the season the grass reads, and its gusts' place).
    for tile in state.tiles.values() {
        let gust_words = gust.map_or([bevy::math::Vec4::ZERO; 4], |g| g.words(tile.anchor));
        let o = centre + facing * tile.anchor;
        let origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
        let up = (facing * tile.anchor.normalize()).as_vec3();
        let fade = crate::try_trees::tile_fade(tile.shown_at, terrain.frame_ticks);
        for &e in &tile.batches {
            if let Ok(mut b) = batches.get_mut(e) {
                b.origin = origin;
                b.facing = facing.as_quat();
                b.up = up;
                b.season = season_now;
                b.gust = gust_words;
                b.fade = fade;
            }
        }
    }
    if state.frames.is_multiple_of(240) {
        tracing::info!(
            tiles = state.tiles.len(),
            wanted = wanted.len(),
            asked = state.asked.len(),
            clumps = state.tiles.values().map(|t| t.clumps.len()).sum::<usize>(),
            batches = state.tiles.values().map(|t| t.batches.len()).sum::<usize>(),
            instances = state.tiles.values().map(|t| t.batched).sum::<usize>(),
            // ★ B315: the nearest clump's green seasons and the season read.
            seasons_mask = state
                .tiles
                .values()
                .flat_map(|t| t.clumps.iter())
                .min_by(|a, b| (a.pos - eye).length().total_cmp(&(b.pos - eye).length()))
                .map_or(0, |c| c.seasons),
            season = season_now.x,
            over_m = over,
            "G0: the grass's tiles"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ JULES's height on Cai's green: a sward of green share 0.4 stands ~0.51 m, 0.8 ~1.09 m (the design §3.3's numbers).
    #[test]
    fn the_grass_stands_at_jules_height() {
        assert!((jules_height_m(lai_of(0.4)) - 0.506).abs() < 0.005);
        assert!((jules_height_m(lai_of(0.8)) - 1.088).abs() < 0.005);
        assert_eq!(jules_height_m(0.0), 0.0);
    }

    /// ★ THE BAND IS ONE CURVE: the clumps' keep (`tree_pass.wesl`), the ground's fold (`ladder_fade.wesl`) and the workers'
    /// rank cut read the same numbers.
    #[test]
    fn the_grass_wind_follows_its_profile() {
        // Half-metre grass: its top's wind 0.145 of the blending height's, its turbulence intensity 0.74.
        let (down, i_u) = grass_profile(0.5);
        assert!((down - 0.997 / ((60.0 - 1.0 / 3.0) / 0.0615f64).ln()).abs() < 1e-3);
        assert!((i_u - 0.740).abs() < 1e-3);
        // Taller grass stands higher in the wind.
        assert!(grass_profile(1.0).0 > down);
    }

    #[test]
    fn the_honami_is_one_field() {
        // The bands round the wavelength's cell: λ 2 m → a cell of 0.617 m, 9.87 finest cells — band 3, upper weight 0.30.
        let (band, upper) = Gust::bands(2.0);
        assert_eq!(band, 3);
        assert!((upper - 0.303).abs() < 0.01);
        // At an octave's edge the upper band of the one side is the lower band of the other, at full weight.
        let edge = GUST_PEAK_CELLS * GUST_FINEST_M * 8.0;
        let (below, w_below) = Gust::bands(edge * (1.0 - 1e-9));
        let (at, w_at) = Gust::bands(edge);
        assert_eq!((below + 1, at), (3, 3));
        assert!(w_below > 0.999 && w_at < 1e-6);
        assert_eq!(Gust::bands(0.0), (0, 0.0));
        // A point read from two tiles' anchors a planet's radius out lands on the same cell of the field (no tile's edge).
        let g = Gust {
            drift: DVec3::new(1234.567, -89.25, 4021.5),
            speed: DVec3::new(1.0, 0.5, 0.0),
            band: 2,
            upper: 0.4,
        };
        let a = DVec3::new(6.37e6, 1.2e5, -3.3e5);
        let b = a + DVec3::new(-3.0, 31.0, 7.5);
        let p = DVec3::new(0.4, 12.0, 3.3);
        let (wa, wb) = (g.words(a), g.words(b));
        for band in 0..2 {
            let at = |w: &[bevy::math::Vec4; 4], foot: DVec3| {
                let v = w[band];
                [
                    f64::from(v.x) + foot.x * f64::from(v.w),
                    f64::from(v.y) + foot.y * f64::from(v.w),
                    f64::from(v.z) + foot.z * f64::from(v.w),
                ]
            };
            let (qa, qb) = (at(&wa, p), at(&wb, a + p - b));
            for k in 0..3 {
                let d = (qa[k] - qb[k]).rem_euclid(GUST_PERIOD_CELLS);
                assert!(
                    d.min(GUST_PERIOD_CELLS - d) < 0.02,
                    "band {band} axis {k}: {d}"
                );
            }
        }
        assert_eq!(wa[3].x, 2.0);
        assert!((f64::from(wa[3].y) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn the_band_is_one_curve() {
        let read = |src: &str, name: &str| -> f64 {
            let line = src
                .lines()
                .find(|l| l.starts_with(&format!("const {name}: f32 = ")))
                .unwrap_or_else(|| panic!("{name}"));
            line.trim_end_matches(';')
                .rsplit(' ')
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(f64::NAN)
        };
        for src in [
            include_str!("tree_pass.wesl"),
            include_str!("ladder_fade.wesl"),
        ] {
            assert_eq!(read(src, "GRASS_PX_PER_H_OVER_D"), PX_PER_H_OVER_D);
            assert_eq!(read(src, "GRASS_LAST_PX"), LAST_PX);
            assert_eq!(read(src, "GRASS_BAND_FROM"), BAND_FROM);
        }
        assert_eq!(
            read(include_str!("tree_pass.wesl"), "GRASS_LEVEL_PX"),
            LEVEL_PX
        );
        assert_eq!(grass_keep(0.0, 0.5), 1.0);
        assert_eq!(grass_keep(PX_PER_H_OVER_D * 0.5 / LAST_PX, 0.5), 0.0);
        // (The term's table: its size, as the ground's shader reads it.)
        let ground = include_str!("ladder_fade.wesl");
        let read_u = |name: &str| -> usize {
            ground
                .lines()
                .find(|l| l.starts_with(&format!("const {name}: u32 = ")))
                .and_then(|l| l.trim_end_matches("u;").rsplit(' ').next()?.parse().ok())
                .unwrap_or(0)
        };
        assert_eq!(read_u("GRASS_VEC4S"), GRASS_VEC4S);
        // (The straw's ratio is one number in both shaders.)
        let ratio = |src: &str| {
            src.lines()
                .find(|l| l.starts_with("const GRASS_DRY_OVER_GREEN"))
                .map(str::to_owned)
                .unwrap_or_default()
        };
        assert_eq!(ratio(include_str!("tree_pass.wesl")), ratio(ground));
        assert!(!ratio(ground).is_empty());
    }

    /// ★ THE BLADES' LIGHT THROUGH THEM is the measured broad leaf's (B313: `tree_pass.wesl`'s constant against the table).
    #[test]
    fn the_blades_pass_the_measured_leafs_light() {
        let src = include_str!("tree_pass.wesl");
        let line = src
            .lines()
            .find(|l| l.starts_with("const LEAF_TRANSMITTANCE"))
            .expect("the constant");
        let inner = line
            .split("vec3<f32>(")
            .nth(1)
            .expect("its value")
            .trim_end_matches(");");
        let v: Vec<f64> = inner
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        assert_eq!(v, vd_client::substance::LEAF_TRANSMITTANCE[0].to_vec());
    }

    /// ★ THE CLUMPS' OWN SHADE (B368): a sward's green picks the bake's two nearest greens by its share; a level clump of
    /// upward blades takes the star's cosine at every view, either side, and none of the light from behind; no table: ones.
    #[test]
    fn the_clumps_own_shade_reads_the_bake() {
        assert_eq!(green_bin(0.1, 0.5), 0);
        assert_eq!(green_bin(0.95, 0.0), 3);
        assert_eq!(green_bin(0.3, 0.49), 1);
        assert_eq!(green_bin(0.3, 0.51), 0);
        assert_eq!(green_bin(0.8, 0.99), 3);
        let mut quad = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        quad.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0f32, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        );
        quad.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0f32, 1.0, 0.0]; 3]);
        let l = clump_light(&[&quad], 1.0).expect("a light");
        for (si, z) in BAKE_ZENITHS.iter().enumerate() {
            let c = f64::from(*z).to_radians().cos() as f32;
            for side in 0..2 {
                for v in 0..BAKE_ZENITHS.len() {
                    assert!((l[side * 25 + v * 5 + si] - c).abs() < 1.0e-5);
                }
            }
        }
        let bare = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        assert_eq!(clump_light(&[&bare], 1.0), None);
        let t = grass_own_shade(0, &l);
        assert!(
            t[..50].iter().all(|x| *x == 1.0) || t[crate::try_trees::OWN_SHADE_RAMP + 1] == 0.0
        );
    }

    /// The Poisson draw keeps its mean, and the octave rule falls back to the nearest variant.
    #[test]
    fn the_draws_keep_their_laws() {
        let n = 20_000u64;
        let sum: u64 = (0..n)
            .map(|k| u64::from(poisson(2.5, unit(mix([k, 1, 2, 3])))))
            .sum();
        assert!((sum as f64 / n as f64 - 2.5).abs() < 0.05);
        let infos = [
            Info {
                height_m: 0.3,
                leaf_m2: 0.1,
                reach_m: 0.3,
                fern: false,
            },
            Info {
                height_m: 1.5,
                leaf_m2: 0.3,
                reach_m: 0.5,
                fern: false,
            },
            // ★ A shade herb of the grass's own height is never the grass's pick (B324).
            Info {
                height_m: 0.35,
                leaf_m2: 0.2,
                reach_m: 0.4,
                fern: true,
            },
        ];
        assert_eq!(eligible(&infos, 0.35), vec![0]);
        assert_eq!(eligible(&infos, 0.8), vec![1]);
    }
}
