//! ★ STEP 3b's TREES — THE OWNER'S TREES PLACED BY THE FOREST LAW (rulings B284–B297; client-only, behind `VD_TREES`, off by
//! default; nothing crosses, no host reads it), drawn by the trees' own batched pass (`crate::tree_pass`; T1, the design
//! `docs/investigation/2026-11-25/forest_by_law_design.md` §9).
//!
//! `VD_TREES=<folder>`: the owner's NatureManufacture trees (outside git) converted to glTF by Blender (`<variant>_lod<k>.gltf`,
//! each the bark and leaf or needle primitives; `lods.txt` each prefab's level switches). THE TILES (T1b): the trees' level's
//! cells in squares of [`TREE_TILE_CELLS`], each tile's trees made ONCE on the trees' workers by `vd_terrain::forest::trees_in`
//! — the hashed Matérn points at the 2 m rung, each kept with its stand's chance and its place's canopy share, clumped round
//! its canopy parents, its size by the stand's old-growth curve, dead by the snags' share — each on the drawn ground
//! (`vd_client::chunks::drawn_field_m` at rung 0: within the reach the ground is drawn at rungs 0–1 of the same 16 m field,
//! so no foot morph is owed there), upright along the radial, turned by its own draw; drawn as the pack's variant nearest its
//! height scaled to it exactly (B286 item 4; the dead as the dead fir or pine), its level of detail by the pack's own switch
//! points ([`lod_of`]).
//!
//! Owed (T2–T4): the far handover to the canopy term past [`REACH_M`], the wind, the leaves' transmission.

use bevy::image::Image;
use bevy::prelude::{
    AlphaMode, AssetServer, Assets, Commands, Entity, Handle, Local, Mesh, Query, Res, ResMut,
    StandardMaterial, Vec3,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_core::pose::RealmId;
use vd_terrain::forest::{self, Stand};
use vd_terrain::gf::Gf;

/// The switch: the trees' folder.
const TREES_ENV: &str = "VD_TREES";

/// ★ THE TREES' FOLDER (B300, "trees in window"): the one `VD_TREES` names; else, by default, the asset library's own beside
/// the ground's textures (`VD_GROUND_LIBRARY`'s folder's sibling `nm/trees/glb5`, where it holds the meshes: glb4's (the measured
/// leaves of B302 item 3, their crowns and impostors baked on them) and ★ the Jungle pack's thirteen tropical trees (T4, B305);
/// glb3 the law leaves before, glb2 the packs' own) — the trees found
/// as the ground's textures are; `VD_TREES=off` none.
pub(crate) fn trees_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> = std::sync::LazyLock::new(|| {
        match std::env::var(TREES_ENV).ok().as_deref().map(str::trim) {
            Some("off") => None,
            Some(dir) => Some(dir.to_owned()),
            None => std::env::var("VD_GROUND_LIBRARY").ok().and_then(|lib| {
                // (★ B322: glb6 — glb5 with the grey willows and the crowns' table's shrub kind.)
                // (★ 2026-12-13: glb7 — glb6 with its textures in BC7, `surface-import`'s `pack_bc7`: a quarter of the GPU's bytes;
                // glb6 itself by `VD_TREES=<its folder>`. The grass's glb5 and the rocks' glb2 the same.)
                let dir = std::path::Path::new(&lib).parent()?.join("nm/trees/glb7");
                dir.join("lods.txt")
                    .is_file()
                    .then(|| dir.to_string_lossy().into_owned())
            }),
        }
    });
    DIR.as_deref()
}

/// How far from the eye trees stand, metres.
const REACH_M: f64 = 400.0;
/// Each level of detail's outer distance, metres, for a variant whose pack gives no switch points (the last reaches
/// [`REACH_M`]).
const LOD_TO_M: [f64; 3] = [60.0, 150.0, 300.0];
/// The eye's height over the body's radius under which trees are placed, metres.
pub(crate) const EYE_OVER_RADIUS_M: f64 = 30_000.0;
/// ★ T1a: the batched pass's tile by the trees' level (metres in the batch's frame): a batch per tile so each view and each
/// shadow cascade culls it — the near, finest trees in the smallest tiles (MEASURED at the mixed beech stand: 128 m tiles at
/// every level cast 45 ms of shadows against the entities' ~20, each cascade drawing every tree of every tile it touched).
const TILE_M: [f32; 4] = [16.0, 32.0, 64.0, 128.0];
/// Past this distance from the eye a tree joins its tile's one batch (metres).
const FAR_BATCH_M: f64 = 600.0;

/// The try's cost bench: `VD_TREES_LOD=<k>` draws every tree at level `k`; `VD_TREES_REACH=<m>` the reach.
fn forced_lod() -> Option<usize> {
    std::env::var("VD_TREES_LOD")
        .ok()
        .and_then(|v| v.parse().ok())
}

/// The capture's clearing (`VD_TREES_CLEAR_M=<m>`): no tree within that distance of the eye's foot — for the camera, never the
/// law (a still capture's eye that stands inside a young tree shows only its needles).
fn clear_m() -> f64 {
    std::env::var("VD_TREES_CLEAR_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

/// ★ THE CROWNS' TABLE's size in `vec4`s (T2b–T2f, the forest design §10): a header, then each kind — broad-leaf, needle-leaf
/// (the term's mean), then the species groups fir, pine, beech, oak (the law's own crowns, [`crown_group`]) — and view zenith
/// ([`CROWN_ZENITHS`]) four. (★ B368: no fold measured in the game follows — B323's shrubs' and B363's trees' folds dropped: the far
/// crowns are their bake's own light, the near meshes brought to it by their own shade, [`own_shade_table`].)
pub(crate) const CROWN_VEC4S: usize = 1 + CROWN_KINDS.len() * 5 * 4;
/// ★ THE KINDS A VARIANT'S BAKE WAS FOLDED INTO (the crowns' table's `crown_fold6.py`): the beeches the broad-leaf mean, the beech
/// and the oak (the holm oak drawn by the beeches); the firs and the forest pines the needle-leaf mean and their own; the dwarf
/// pines the needle-leaf mean; the grey willows the shrubs; the dead, the dry oaks and the rest none.
fn bake_kinds(name: &str) -> &'static [&'static str] {
    if name.contains("dead") || name == "forest_pine_10" {
        &[]
    } else if name.starts_with("beech_") {
        &["broad", "beech", "oak"]
    } else if name.starts_with("fir_") {
        &["needle", "fir"]
    } else if name.starts_with("forest_pine_") {
        &["needle", "pine"]
    } else if name.starts_with("dwarf_pine_") {
        &["needle"]
    } else if name.starts_with("grey_willow_") {
        &["shrub"]
    } else {
        &[]
    }
}

/// ★ EACH KIND'S PACK CROWN (B370): the mean crown width over height of the variants its bake folded ([`bake_kinds`]), by the
/// table's kinds; nought where none is held.
fn pack_aspects(table: &[VariantInfo]) -> [f64; CROWN_KINDS.len()] {
    let mut out = [0.0; CROWN_KINDS.len()];
    for (k, kind) in CROWN_KINDS.iter().enumerate() {
        let ratios: Vec<f64> = table
            .iter()
            .filter(|v| bake_kinds(&v.name).contains(kind))
            .filter_map(|v| v.crown_over_height)
            .collect();
        if !ratios.is_empty() {
            out[k] = ratios.iter().sum::<f64>() / ratios.len() as f64;
        }
    }
    out
}

/// The crowns' table's kinds, in its order.
const CROWN_KINDS: [&str; 7] = ["broad", "needle", "fir", "pine", "beech", "oak", "shrub"];
/// The bake's view and sun zeniths, degrees (`crown_bake.py`).
const CROWN_ZENITHS: [u32; 5] = [0, 30, 50, 65, 80];
/// ★ THE DENSITY HANDOVER'S BAND (T2d, the forest design §4.3): the trees thin from this share of their reach to the reach,
/// each kept while its own hash stands under [`keep_weight`], and the ground's canopy term draws the cover the dropped ones
/// leave (`1 − (1 − c)^{1 − w}`), so the expected cover and colour run on through the band. A share named for the first
/// look (a 25 m tree ~150 px tall at its start, ~60 px at its end at the reference view); the band MEASURED under B27 owed.
const HANDOVER_FROM: f64 = 0.4;

/// The share of the trees kept at `d` metres from the eye: one inside the band, nought past the reach, smoothly between (the
/// shader's `1 − smoothstep(x, y, d)` of the crowns' header, the same curve).
fn keep_weight(d: f64) -> f64 {
    let (d0, d1) = (HANDOVER_FROM * reach_m(), reach_m());
    let t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// ★ THE CROWNS THAT STAND ALONE (B309, the owner on the far crowns: "if those are single trees, it's immediately visible that
/// there is no trunk, and that there are no leaves. That approach works only when the forest is very dense"): in the Boolean
/// field of crowns the cover law tiles (each crown overlapping another `4λπr²` times on average), a crown overlaps none with
/// the probability `(1 − c)⁴`, `c` its stand's canopy share — those trees are drawn as themselves out to the pattern's reach
/// (the owner: "Real trees farther only"), the pattern keeping the crowns that merge (a 7 % savanna 75 % alone, a 70 % canopy
/// under 1 %). A point the law gave no share counts as open.
fn isolated_share(canopy: f64) -> f64 {
    let c = if canopy.is_finite() {
        canopy.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (1.0 - c).powi(4)
}

/// Whether a tree is drawn as itself out to the pattern's reach: its own draw under its stand's share standing alone.
/// The bench's `VD_SHRUB_TERM_ONLY=1` (B322): the shrubs by the ground's term alone (no meshes), read once.
/// ★ B388's ruled sums for the trees, THE DEFAULT (B392: the tiles the shard's records name use them, so the tiles the client still
/// places itself use them too — one answer at every tile's edge); `VD_BENCH_TREES_EXACT=0` today's sums, a run's control.
pub(crate) fn trees_exact_bench() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_BENCH_TREES_EXACT").is_ok_and(|v| v.trim() == "0"))
}

pub(crate) fn shrub_term_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_SHRUB_TERM_ONLY").is_ok_and(|v| v.trim() == "1"))
}

/// The bench's `VD_TREE_TERM_ONLY=1` (B363, the far canopy's tone): the trees by the ground's term alone — no tree drawn, the term
/// whole at every distance — so its tone is measured against the trees' pictures (as the shrubs' B322 and the grass's B314), read once.
pub(crate) fn tree_term_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_TREE_TERM_ONLY").is_ok_and(|v| v.trim() == "1"))
}

/// ★ Whether a kind is a shrub (B319): its own band, no pattern's crown.
pub(crate) fn is_shrub(species: forest::Species) -> bool {
    matches!(
        species,
        forest::Species::DwarfPine | forest::Species::Willow
    )
}

/// ★ THE SHRUBS' BAND (B321): a shrub `h` metres tall is drawn whole to [`HANDOVER_FROM`] of its three-pixel distance and
/// thinned by its own draw to nought there — the ground's term drawing the cover the dropped ones leave over the same band
/// (`ladder_fade.wesl`'s `shrub_band`, the same curve, read from the canopy word's shrub height).
pub(crate) fn shrub_keep(d: f64, h: f64) -> f64 {
    let d1 = SHRUB_PX_PER_H_OVER_D * h / LEAST_TREE_PX;
    let d0 = HANDOVER_FROM * d1;
    let t = ((d - d0) / (d1 - d0).max(1.0e-6)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// The reference view's pixels a metre of height spans at a metre's distance (its rows over twice the half field's tangent).
pub(crate) const SHRUB_PX_PER_H_OVER_D: f64 = 869.1;

fn stands_alone(t: &Spot) -> bool {
    (f64::from(keep_draw(t.pos)) + 0.5) / 64.0 < isolated_share(t.canopy)
}

/// The pattern's own fade to the canopy term's mean over its reach's last 15 % (the shader's `near`), the standing-alone
/// trees' too.
fn pattern_fade(d: f64) -> f64 {
    let (d0, d1) = (0.85 * PATTERN_REACH_M, PATTERN_REACH_M);
    let t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// The least tree drawn as a mesh, pixels of the reference view's rows (B309, the owner: "Adopt, 3 px cull").
const LEAST_TREE_PX: f64 = 3.0;

/// ★ THE LEAST FAR PICTURE, pixels of the reference view's rows (B360: [`LEAST_TREE_PX`]'s three) — a bench while the far
/// pictures' still flicker is measured (2026-12-07: at three a far conifer stands ~1 render pixel wide at the window's 0.67 scale,
/// caught by some of the reconstruction's 18 jitter phases only). The shaders' `OCT_LEAST_PX` the same (a test).
const OCT_LEAST_PX: f64 = 6.0;

/// A tree's own draw in `[0, 1)` from its foot (stable: the same tree, the same draw, every tile and frame).
fn tree_hash(pos: DVec3) -> f64 {
    let q = |x: f64| (x * 8.0).round() as i64 as u64;
    let mut h = q(pos.x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
        ^ q(pos.y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ q(pos.z).wrapping_mul(0x1656_67B1_9E37_79F9).rotate_left(41);
    h ^= h >> 31;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// ★ THE CROWNS' TABLE for the ground's canopy term (`crowns.txt` beside the meshes, `crown_fold.py` of `crown_bake.py`'s
/// readings): (0) the term's band in metres from the eye — it begins at x, is whole at y — and one in z where a table is
/// held; then each kind and view zenith: (r, g, b, k_o) the crowns' mean albedo (linear) and their visible opaque area over the
/// crown's hull from straight above, (sky, E(0°), E(30°), E(50°)), (E(65°), E(80°), E′(0°), E′(30°)), (E′(50°), E′(65°),
/// E′(80°), 0) — E the visible crowns' mean direct light under a sun of that zenith behind the eye, E′ facing it, against a
/// flat plane's under an overhead sun. All nought where no trees' folder or no table is named: no term.
pub(crate) fn crown_words() -> [bevy::prelude::Vec4; CROWN_VEC4S] {
    static WORDS: std::sync::OnceLock<[bevy::prelude::Vec4; CROWN_VEC4S]> =
        std::sync::OnceLock::new();
    *WORDS.get_or_init(|| {
        let mut w = [bevy::prelude::Vec4::ZERO; CROWN_VEC4S];
        let Some(dir) = trees_dir() else {
            return w;
        };
        let Ok(text) = std::fs::read_to_string(format!("{dir}/crowns.txt")) else {
            return w;
        };
        let mut held = 0;
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 17 {
                continue;
            }
            let Some(kind) = CROWN_KINDS.iter().position(|k| *k == f[0]) else {
                continue;
            };
            let Some(view) = f[1]
                .parse::<u32>()
                .ok()
                .and_then(|t| CROWN_ZENITHS.iter().position(|&z| z == t))
            else {
                continue;
            };
            let v: Vec<f32> = f[2..].iter().filter_map(|x| x.parse().ok()).collect();
            if v.len() != 15 {
                continue;
            }
            let base = 1 + (kind * CROWN_ZENITHS.len() + view) * 4;
            w[base] = bevy::prelude::Vec4::new(v[0], v[1], v[2], v[3]);
            w[base + 1] = bevy::prelude::Vec4::new(v[4], v[5], v[6], v[7]);
            w[base + 2] = bevy::prelude::Vec4::new(v[8], v[9], v[10], v[11]);
            w[base + 3] = bevy::prelude::Vec4::new(v[12], v[13], v[14], 0.0);
            held += 1;
        }
        // (A library without the shrubs' kind, B322: their rows the broad-leaf mean's — the trees' term never waits on it.)
        let shrub = CROWN_KINDS.len() - 1;
        let shrub_rows = (0..CROWN_ZENITHS.len())
            .all(|v| w[1 + (shrub * CROWN_ZENITHS.len() + v) * 4] != bevy::prelude::Vec4::ZERO);
        if !shrub_rows {
            for v in 0..CROWN_ZENITHS.len() {
                for r in 0..4 {
                    w[1 + (shrub * CROWN_ZENITHS.len() + v) * 4 + r] = w[1 + v * 4 + r];
                }
            }
        }
        // ★ EACH KIND'S PACK CROWN (B370): the mean crown width over height of the variants its bake folded ([`bake_kinds`]), in
        // each view row's fourth slot's w — the term sets the law's crown against it (`ladder_fade.wesl` `law_stretch`).
        for (kind, aspect) in pack_aspects(variant_table()).iter().enumerate() {
            for v in 0..CROWN_ZENITHS.len() {
                w[1 + (kind * CROWN_ZENITHS.len() + v) * 4 + 3].w = *aspect as f32;
            }
        }
        let held = held + if shrub_rows { 0 } else { CROWN_ZENITHS.len() };
        // (`VD_CANOPY_TERM=0`: no term, a run's control.)
        let off = std::env::var("VD_CANOPY_TERM").is_ok_and(|v| v.trim() == "0");
        if held == CROWN_KINDS.len() * CROWN_ZENITHS.len() && !off {
            let reach = reach_m();
            // (w: one where the law's own crowns are not read, `VD_CROWN_PATTERN=0`, the term's mean alone; ★ two with the far
            // pictures — no crown spheres, the far ring's very trees' cover for the share the pictures' band drops.)
            let mean_only = std::env::var("VD_CROWN_PATTERN").is_ok_and(|v| v.trim() == "0");
            let (from, reach) = if tree_term_only() {
                (0.0, 1.0)
            } else if oct_far() {
                (OCT_FAR_FADE_FROM * OCT_FAR_M, OCT_FAR_M)
            } else if oct_on() {
                (OCT_FADE_FROM * oct_reach_m(), oct_reach_m())
            } else {
                (HANDOVER_FROM * reach, reach)
            };
            // (z: one, the term on; ★ two under the bench's `VD_SHRUB_TERM_ONLY=1` — no shrub meshes, the shrubs drawn by the
            // term whole at every distance: its tone against the meshes', a measurement, B322.)
            w[0] = bevy::prelude::Vec4::new(
                from as f32,
                reach as f32,
                if shrub_term_only() { 2.0 } else { 1.0 },
                if oct_on() {
                    2.0
                } else {
                    f32::from(u8::from(mean_only))
                },
            );
        }
        tracing::info!(held, header = ?w[0], "T2c: the crowns' table");
        w
    })
}

/// A species group's crowns' opaque share of their hull seen from above (the crowns' table, [`crown_words`]; one where the
/// table is not held).
fn opaque_share(group: u8) -> f64 {
    let w = crown_words();
    if w[0].z < 0.5 {
        return 1.0;
    }
    let kind = 2 + usize::from(group);
    f64::from(w[1 + kind * CROWN_ZENITHS.len() * 4].w).clamp(0.05, 1.0)
}

/// ★ THE CROWNS' OPACITY BY THE LEAF-AREA LAW (the owner, 2026-11-27: "Opacity by leaf-area law"; forests read grey from
/// orbit, the packs' crowns ~30 % see-through): the canopy's share `c` is Cai et al.'s green share with Beer's `k = 0.5` held
/// in the fit — the leaves cover `c` of the ground seen from above, so the stand's leaf area is `L = −ln(1 − c)/k`; held in its
/// crowns (which cover `c`), a crown's own leaf area is `L/c`, and Beer's law gives its opacity seen from above
/// `1 − e^{−k·L/c} = 1 − (1 − c)^{1/c}` (0.88 at c 0.83, 0.69 at c 0.3, `1 − 1/e` as c → 0).
fn law_opacity(c: f64) -> f64 {
    let c = c.clamp(1.0e-4, 0.999);
    1.0 - (1.0 - c).powf(1.0 / c)
}

/// The crown opacity a tree's drawing reaches: the law's, within what its foliage holds — at least its own `k` (a pack's crown
/// is never thinned) and at most its foliage twice (`1 − (1 − k)²`, [`inner_scale`]'s inner copy at full size).
fn drawn_opacity(k: f64, c: f64) -> f64 {
    if !c.is_finite() {
        return k;
    }
    law_opacity(c).clamp(k, 1.0 - (1.0 - k) * (1.0 - k))
}

/// ★ THE FOLIAGE THICKENED TO THE LAW (the owner: "the near meshes' foliage thickened to match"): a crown of opacity `k` takes
/// a second copy of its own foliage inside it, turned by the golden angle about its stem and drawn at `s` of its width — the
/// copy fills the outer leaves' holes over the inner `s²` of the hull, `k + (1 − k)·k·s² = k_drawn` — nought where the law
/// asks no more than the pack's crown holds.
fn inner_scale(k: f64, c: f64) -> f64 {
    let target = drawn_opacity(k, c);
    if target <= k + 1.0e-3 {
        return 0.0;
    }
    ((target - k) / ((1.0 - k) * k)).clamp(0.0, 1.0).sqrt()
}

/// The reach drawn, metres.
fn reach_m() -> f64 {
    std::env::var("VD_TREES_REACH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(REACH_M)
}

/// One drawn part of a variant's level: its mesh and its material.
pub(crate) type Part = (Handle<Mesh>, Handle<StandardMaterial>);

/// One of the pack's variants as the meshes draw it: its name, its levels' glTFs and parts, its own height (metres) — its kinds,
/// life and crown in [`variant_table`], the workers' and the meshes' one choice.
pub(crate) struct Variant {
    pub(crate) name: String,
    levels: Vec<Handle<bevy::gltf::Gltf>>,
    pub(crate) parts: Vec<Option<Vec<Part>>>,
    pub(crate) height_m: Option<f64>,
    /// ★ THE PACK'S OWN SWITCH POINTS (T1b; the design §4.3): its prefab's LODGroup bound (metres at the mesh's own scale) and
    /// each level's screen-relative height (`lods.txt` beside the meshes); `None`: the try's distances ([`LOD_TO_M`]).
    switch: Option<(f64, Vec<f64>)>,
    /// ★ ITS FAR PICTURE (2026-12-05, [`oct_parts`]): the index of its octahedral impostor's level in `parts` (after the mesh
    /// levels) and its frames a side; `None` until made or where none was baked.
    pub(crate) oct: Option<(usize, u32)>,
    /// ★ Its picture's sphere (centre in its mesh's frame, radius) and its two images (the far trees' draws).
    pub(crate) oct_sphere: Option<[f32; 4]>,
    pub(crate) oct_look: Option<(Handle<Image>, Handle<Image>)>,
    /// ★ Its crown's half width (from the stem's axis through the sphere's centre) and half height, from its finest mesh.
    pub(crate) oct_extent: Option<[f32; 2]>,
    /// ★ Its crowns' own shade ([`own_shade_table`], B367), with its picture; `None` until made.
    pub(crate) own_shade: Option<std::sync::Arc<[f32; OWN_SHADE_WORDS]>>,
}

/// ★ THE FAR TREES' PICTURES (2026-12-05; the owner on the far view: "even the spheres are not believable at all … we can
/// change and rewrite the laws we have about LODs of the trees"; AMENDS V10's "no impostors" and B298's bands for trees and
/// shrubs): past the meshes each tree is drawn as ITSELF from its variant's own mesh baked from FRAMES × FRAMES directions over
/// the upper hemisphere (`oct/` beside the meshes, `oct_bake.py`: the base colours with their coverage, the normals with each
/// texel's depth before its frame's plane) — the three frames round the view blended, each stepped along the view by its depth,
/// the surface's own depth written, lit by the ground's deferred light and casting into the cascades — out to where it falls
/// under the far band ([`oct_keep`]); the ground's canopy term draws only what that band drops. `VD_TREE_OCT=0`: today's
/// meshes, crown spheres and term (the control).
pub(crate) fn oct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VD_TREE_OCT").is_ok_and(|v| v.trim() == "0")
            && trees_dir()
                .is_some_and(|d| std::path::Path::new(&format!("{d}/oct/oct.txt")).is_file())
    })
}

/// ★ THE NEAR RING'S PICTURES' REACH (metres): the near tiles draw their trees as pictures (by the CPU's level choice) out to it,
/// thinning by each tree's own draw from [`OCT_FADE_FROM`] of it — MEASURED at the glacier's south far view (2026-12-05): ~185 000
/// trees drawn as themselves, the late frames' mean 67 ms against the crown spheres' 79.
fn oct_reach_m() -> f64 {
    OCT_NEAR_M
}

/// The near ring's pictures' reach (the shader's `OCT_NEAR_TO`, a test holds them equal).
const OCT_NEAR_M: f64 = PATTERN_REACH_M;

/// ★ THE FAR TILES' VERY TREES ON THE GPU (B360, the owner: "beautiful and cheap enough"; `VD_TREE_OCT_FAR=0` off): each far tile's
/// trees standing over the least pixels past the near ring's band are uploaded ONCE as its variants' picture batches, and the
/// vertex stage decides each tree every frame — drawn where the near ring's band drops it (the same draw against the same curve:
/// never both, never neither), thinned into the ground's term from [`OCT_FAR_FADE_FROM`] of [`FAR_REACH_M`], and under three
/// pixels not at all. MEASURED before (the CPU choosing them each regroup, 7 km): ~3 million drawn of 5.3 million held, ~110 ms.
fn oct_far() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| oct_on() && !std::env::var("VD_TREE_OCT_FAR").is_ok_and(|v| v.trim() == "0"))
}

/// The far pictures' thinning into the term and the canopy's relief, from this share of their reach (the shader's
/// `OCT_FAR_FROM`, the ground's `OCT_RELIEF_FROM_M`).
const OCT_FAR_FADE_FROM: f64 = 0.875;

/// ★ The far pictures' reach (metres; the shader's `OCT_FAR_TO`, the ground's `OCT_RELIEF_TO_M`): past it the canopy's relief in the
/// ground's term draws the far forest (the 8 m crowns raised toward the eye, lit by their slope, shading the ground) — MEASURED
/// at the glacier (2026-12-05): every tree over 3 px to 8 km (3.6 million uploaded) starved the ground's building on this Mac (its
/// card budget reads the card's time from the wall clock). (Since B364 the far ring reaches farther than the pictures: past them a
/// far tile keeps its raster alone.)
const OCT_FAR_M: f64 = 8_000.0;

/// The near ring's pictures' thinning band's start, a share of their reach (the shader's `OCT_NEAR_FROM`).
const OCT_FADE_FROM: f64 = 0.7;

/// The share of the trees still drawn as their pictures at `d` metres (the shader's `dropped` its complement, the crowns'
/// header's x and y).
fn oct_keep(d: f64) -> f64 {
    let (d0, d1) = (OCT_FADE_FROM * oct_reach_m(), oct_reach_m());
    let t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// ★ A SHRUB'S MESH BAND (with the far pictures): its mesh while it stands over this many pixels of the reference view, its
/// picture past it (thinned over half that distance by its own draw). A NAMED INTERIM, judged on the pictures.
const SHRUB_MESH_PX: f64 = 32.0;

/// The tallest shrub the far pictures reach for (metres): the shrubs are made in every tile out to its three pixels.
const SHRUB_TALLEST_M: f64 = 4.0;

/// The share of shrubs `h` metres tall still drawn as meshes at `d` metres.
fn shrub_mesh_keep(d: f64, h: f64) -> f64 {
    let d1 = SHRUB_PX_PER_H_OVER_D * h / SHRUB_MESH_PX;
    let d0 = 0.5 * d1;
    let t = ((d - d0) / (d1 - d0).max(1.0e-6)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// The frames' side drawn, texels (`VD_TREE_OCT_RES`, a power of two at most the bake's): 64 holds a 25 m tree at the meshes'
/// 400 m (~54 px at the reference view).
fn oct_res() -> u32 {
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VD_TREE_OCT_RES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|r| r.is_power_of_two() && *r >= 8)
            .unwrap_or(64)
    })
}

/// A variant's impostor as baked (`oct/oct.txt`): its frames a side, the bake's frame side, its bounding sphere's centre in
/// the mesh's own frame (y up) and radius, metres at the mesh's own size.
#[derive(Clone, Copy, Debug)]
struct OctMeta {
    frames: u32,
    res: u32,
    centre: [f32; 3],
    radius: f32,
}

/// The baked impostors' table, by variant.
fn oct_table(dir: &str) -> std::collections::BTreeMap<String, OctMeta> {
    std::fs::read_to_string(format!("{dir}/oct/oct.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let num = |k: usize| w.get(k).and_then(|t| t.parse::<f32>().ok());
            if w.get(1) != Some(&"frames")
                || w.get(3) != Some(&"res")
                || w.get(5) != Some(&"centre")
            {
                return None;
            }
            Some((
                (*w.first()?).to_owned(),
                OctMeta {
                    frames: w.get(2)?.parse().ok()?,
                    res: w.get(4)?.parse().ok()?,
                    centre: [num(6)?, num(7)?, num(8)?],
                    radius: num(10)?,
                },
            ))
        })
        .collect()
}

/// ★ A VARIANT'S TWO PICTURES as images: each frame mipped on its own (a frame's texels never mix with its neighbour's), the
/// colours averaged premultiplied in linear light, the normals and depths by coverage, and the coverage's scale at each level
/// held so the share of texels over the cut stays the finest level's (Castaño 2010: a thin crown keeps its body far off).
/// Frames down to `res` texels; levels to one texel a frame.
fn oct_images(
    dir: &str,
    name: &str,
    meta: OctMeta,
    res: u32,
    leaf: LeafLight,
) -> Option<(Image, Image, [f32; 50])> {
    let read = |kind: &str| {
        image::open(format!("{dir}/oct/{name}_oct_{kind}.png"))
            .ok()
            .map(|i| i.to_rgba8())
    };
    let (a, n) = (read("albedo")?, read("nd")?);
    let side = (meta.frames * meta.res) as usize;
    if a.width() as usize != side || n.width() as usize != side || !meta.res.is_power_of_two() {
        return None;
    }
    let to_lin = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let to_srgb = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    // Level 0: premultiplied linear colour with coverage; the normal and depth with coverage.
    let mut ca: Vec<[f32; 4]> = a
        .pixels()
        .map(|p| {
            let v = p.0.map(|c| f32::from(c) / 255.0);
            [
                to_lin(v[0]) * v[3],
                to_lin(v[1]) * v[3],
                to_lin(v[2]) * v[3],
                v[3],
            ]
        })
        .collect();
    let mut cn: Vec<[f32; 4]> = n
        .pixels()
        .map(|p| p.0.map(|c| f32::from(c) / 255.0))
        .collect();
    let unshadowed = unshadowed_light(meta.frames as usize, meta.res as usize, &ca, &cn, leaf);
    let mut s = side;
    let mut frame = meta.res as usize;
    let cut_share = |c: &[[f32; 4]], scale: f32| {
        c.iter().filter(|p| p[3] * scale >= 0.5).count() as f32 / c.len().max(1) as f32
    };
    let target = cut_share(&ca, 1.0);
    let (mut albedo, mut nd) = (Vec::new(), Vec::new());
    let mut levels = 0u32;
    while frame >= 1 {
        if frame <= res as usize {
            // The coverage's scale at this level: the least whose share over the cut reaches the finest level's.
            let (mut lo, mut hi) = (1.0f32, 16.0f32);
            if cut_share(&ca, 1.0) < target {
                for _ in 0..20 {
                    let mid = 0.5 * (lo + hi);
                    if cut_share(&ca, mid) < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                hi = 1.0;
            }
            for (p, q) in ca.iter().zip(&cn) {
                let cov = p[3];
                let rgb = if cov > 1.0e-4 {
                    [p[0] / cov, p[1] / cov, p[2] / cov]
                } else {
                    [0.0; 3]
                };
                albedo.extend(
                    [
                        to_srgb(rgb[0]),
                        to_srgb(rgb[1]),
                        to_srgb(rgb[2]),
                        (cov * hi).min(1.0),
                    ]
                    .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
                );
                nd.extend(q.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
            }
            levels += 1;
        }
        if frame == 1 {
            break;
        }
        // The next level: a 2 × 2 box inside each frame (the frames' side a power of two, so the boxes never straddle two).
        let h = s / 2;
        let mut na = vec![[0.0f32; 4]; h * h];
        let mut nn = vec![[0.0f32; 4]; h * h];
        for y in 0..h {
            for x in 0..h {
                let mut q = [0.0f32; 4];
                let mut m = [0.0f32; 4];
                let mut w = 0.0f32;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = (2 * y + dy) * s + 2 * x + dx;
                    let (pa, pn) = (ca[i], cn[i]);
                    for c in 0..4 {
                        q[c] += pa[c] / 4.0;
                    }
                    // (Empty texels carry their dilated neighbours' normals and depths: weighted by a floor so a frame's
                    // empty corners keep them.)
                    let wt = pa[3] + 1.0e-3;
                    for c in 0..4 {
                        m[c] += pn[c] * wt;
                    }
                    w += wt;
                }
                na[y * h + x] = q;
                nn[y * h + x] = m.map(|c| c / w);
            }
        }
        ca = na;
        cn = nn;
        s = h;
        frame /= 2;
    }
    let out_side = meta.frames * res.min(meta.res);
    let make = |data: Vec<u8>, format| {
        let mut img = Image::new_uninit(
            bevy::render::render_resource::Extent3d {
                width: out_side,
                height: out_side,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            format,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        img.data = Some(data);
        img.texture_descriptor.mip_level_count = levels;
        img
    };
    Some((
        make(
            albedo,
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        ),
        make(nd, bevy::render::render_resource::TextureFormat::Rgba8Unorm),
        unshadowed,
    ))
}

/// ★ HOW A VARIANT'S LEAVES TAKE THE STAR'S LIGHT as its drawing lights them (B368): `turned` — each texel's normal turned to the eye
/// where it faces away, as the mesh shader turns a two-sided leaf's back face (the shrubs, drawn by their meshes alone; the trees'
/// far pictures light the bake's normals as stored); `passes` — the leaf passes the star's light through it from behind, the
/// measured broad leaf's transmittance over its reflectance ([`vd_client::substance::LEAF_TRANSMITTANCE`], the grass blades' and the
/// willows' drawing, `tree_pass.wesl` `PASSES_LIGHT`), as the crowns' bake renders every leaf.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeafLight {
    pub(crate) turned: bool,
    pub(crate) passes: bool,
}

/// A variant's leaves' rule ([`LeafLight`]): the shrubs' meshes turn their leaves to the eye, ★ the grey willows' broad leaves pass
/// the light (their pack's leaves carry their faces' own normals, so lit by the normal alone a willow facing the star reads black —
/// MEASURED 2026-12-08: ~0.01 of a plane's light, against its Cycles bake's 0.2–0.4).
pub(crate) fn leaf_light_of(variant: &str) -> LeafLight {
    let shrub = matches!(
        kinds_of(variant).first(),
        Some(forest::Species::DwarfPine | forest::Species::Willow)
    );
    LeafLight {
        turned: shrub,
        passes: variant.starts_with("grey_willow_"),
    }
}

/// ★ A BAKED PICTURE'S LIGHT WITHOUT ITS OWN SHADE (B367): over each frame's covered texels (every second a side) the mean
/// `max(n·l, 0)` for a star at each of the crowns' table's zeniths behind the eye (in the frame's own azimuth) and facing it, the
/// frames pooled by their nearest view zenith of the table — the crowns' table's own measure (against a flat plane under an
/// overhead sun), `[side · 25 + view · 5 + star]`, nought where a view holds no frame. ★ By the leaves' rule ([`LeafLight`]): the
/// normal turned to the frame's eye, and the light passed from behind `τ·max(−n·l, 0)` (τ the texel's colour's luminance through
/// the leaf over its own).
fn unshadowed_light(
    frames: usize,
    res: usize,
    cover: &[[f32; 4]],
    nd: &[[f32; 4]],
    leaf: LeafLight,
) -> [f32; 50] {
    let side = frames * res;
    let mut sum = [0.0f64; 50];
    let mut count = [0u64; 5];
    let suns: Vec<(f64, f64)> = CROWN_ZENITHS
        .iter()
        .map(|&z| f64::from(z).to_radians().sin_cos())
        .collect();
    for j in 0..frames {
        for i in 0..frames {
            let f = oct_frame_dir(i, j, frames);
            let zen = f[1].clamp(-1.0, 1.0).acos().to_degrees();
            let view = CROWN_ZENITHS
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (f64::from(*a.1) - zen)
                        .abs()
                        .total_cmp(&(f64::from(*b.1) - zen).abs())
                })
                .map_or(0, |(k, _)| k);
            let h = f[0].hypot(f[2]);
            let az = if h > 1.0e-6 {
                (f[0] / h, f[2] / h)
            } else {
                (1.0, 0.0)
            };
            for y in (j * res..(j + 1) * res).step_by(2) {
                for x in (i * res..(i + 1) * res).step_by(2) {
                    let k = y * side + x;
                    if cover.get(k).is_none_or(|c| c[3] < 0.5) {
                        continue;
                    }
                    let q = nd[k];
                    let mut n = [
                        f64::from(q[0]) * 2.0 - 1.0,
                        f64::from(q[1]) * 2.0 - 1.0,
                        f64::from(q[2]) * 2.0 - 1.0,
                    ];
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if len < 1.0e-6 {
                        continue;
                    }
                    if leaf.turned && n[0] * f[0] + n[1] * f[1] + n[2] * f[2] < 0.0 {
                        n = n.map(|c| -c);
                    }
                    let tau = if leaf.passes {
                        passed_share(cover.get(k).copied().unwrap_or_default())
                    } else {
                        0.0
                    };
                    count[view] += 1;
                    for (facing, sgn) in [(0usize, 1.0f64), (1, -1.0)] {
                        for (sj, (sin, cos)) in suns.iter().enumerate() {
                            let l = [sgn * az.0 * sin, *cos, sgn * az.1 * sin];
                            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]) / len;
                            sum[facing * 25 + view * 5 + sj] += nl.max(0.0) + tau * (-nl).max(0.0);
                        }
                    }
                }
            }
        }
    }
    let mut out = [0.0f32; 50];
    for (k, o) in out.iter_mut().enumerate() {
        let c = count[(k % 25) / 5];
        if c > 0 {
            *o = (sum[k] / c as f64) as f32;
        }
    }
    out
}

/// The luminance a leaf passes from behind over the luminance it reflects, for a texel's premultiplied linear colour and cover:
/// `L(c·T)/L(c)` by the broad leaf's measured transmittance ([`vd_client::substance::LEAF_TRANSMITTANCE`]; the shader's
/// `LEAF_TRANSMITTANCE`, the passed light at the leaf's own luminance).
pub(crate) fn passed_share(c: [f32; 4]) -> f64 {
    const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];
    let t = vd_client::substance::LEAF_TRANSMITTANCE[0];
    let own: f64 = (0..3).map(|i| LUMA[i] * f64::from(c[i])).sum();
    let passed: f64 = (0..3).map(|i| LUMA[i] * f64::from(c[i]) * t[i]).sum();
    if own > 1.0e-9 { passed / own } else { 0.0 }
}

/// A bake's frame's direction in the mesh's frame (y up; the shader's `oct_dir`, the bake's z up turned).
fn oct_frame_dir(i: usize, j: usize, frames: usize) -> [f64; 3] {
    let u = (i as f64 + 0.5) / frames as f64 * 2.0 - 1.0;
    let v = (j as f64 + 0.5) / frames as f64 * 2.0 - 1.0;
    let (x, y) = ((u + v) * 0.5, (u - v) * 0.5);
    let z = 1.0 - x.abs() - y.abs();
    let n = (x * x + y * y + z * z).sqrt();
    [x / n, z / n, -y / n]
}

/// ★ THE CROWNS' OWN SHADE (B367, the owner: "Crowns' own shade"): the pack's foliage normals face up, so a tree lit by its normals
/// alone takes 2–4.5× the direct light the crowns' table's Cycles bake gives the same crown (its needles shading its needles) — each
/// variant's star light is scaled by its kind's Cycles light over its own picture's unshadowed light ([`unshadowed_light`]), by the
/// view's and the star's zeniths and the star's side: `[side · 25 + view · 5 + star]` in sixteen `vec4` (the look's uniform), one
/// where either side is not held. Its ramp in words 50 and 51 ([`own_shade_ramp`]): the trees' past the shadow maps' fine
/// cascades, ★ the shrubs' whole from the eye (B368).
pub(crate) fn own_shade_table(
    kind: Option<usize>,
    unshadowed: &[f32; 50],
) -> [f32; OWN_SHADE_WORDS] {
    let mut t = [1.0f32; OWN_SHADE_WORDS];
    let w = crown_words();
    let Some(kind) = kind.filter(|_| w[0].z > 0.5) else {
        return t;
    };
    let (from, to) = own_shade_ramp(kind);
    t[OWN_SHADE_RAMP] = from;
    t[OWN_SHADE_RAMP + 1] = to;
    for view in 0..CROWN_ZENITHS.len() {
        let base = 1 + (kind * CROWN_ZENITHS.len() + view) * 4;
        let (a, b, c) = (w[base + 1], w[base + 2], w[base + 3]);
        let behind = [a.y, a.z, a.w, b.x, b.y];
        let facing = [b.z, b.w, c.x, c.y, c.z];
        for star in 0..CROWN_ZENITHS.len() {
            for (side, e) in [(0usize, behind[star]), (1, facing[star])] {
                let k = side * 25 + view * 5 + star;
                let l = unshadowed[k];
                if l > 1.0e-3 && e > 0.0 {
                    t[k] = e / l;
                }
            }
        }
    }
    t
}

/// The own shade's words (sixteen `vec4`: the look's uniform, 256 bytes).
pub(crate) const OWN_SHADE_WORDS: usize = 64;

/// ★ A tree's own shade ramps in from the shadow maps' second cascade's bound to its third's (metres; `terrain`'s cascades at their
/// defaults: 54 / 216 / 868 / 3 476 m, texels 2.6 / 10 / 42 / 170 cm — nearer, the maps resolve the branches' own shade).
const OWN_SHADE_FROM_M: f32 = 216.0;
const OWN_SHADE_TO_M: f32 = 868.0;
/// Where the own shade's table holds its ramp (two words past its fifty slots; the shader's `OWN_SHADE_RAMP`, a test).
pub(crate) const OWN_SHADE_RAMP: usize = 50;

/// ★ A kind's own shade's ramp, metres (from, to; the shader whole where `to ≤ from`): the trees' past the fine cascades; ★ THE
/// SHRUBS' WHOLE FROM THE EYE (B368: B323 MEASURED their meshes inside the first cascade 1.9–2.4× their Cycles term from above —
/// the maps do not resolve a shrub's leaves' shade on each other).
fn own_shade_ramp(kind: usize) -> (f32, f32) {
    if kind == CROWN_KINDS.len() - 1 {
        (0.0, 0.0)
    } else {
        (OWN_SHADE_FROM_M, OWN_SHADE_TO_M)
    }
}

/// A tree variant's crown kind in the crowns' table (`CROWN_KINDS`): its first species' group past the broad and needle means;
/// ★ THE SHRUBS THE TABLE'S SHRUB KIND (B368, "Drop folds, fix near": the term their meshes hand over to — the grey willows'
/// Cycles bake; their meshes' light by [`leaf_light_of`]).
fn crown_kind_of(variant: &str) -> Option<usize> {
    let species = *kinds_of(variant).first()?;
    match species {
        forest::Species::DwarfPine | forest::Species::Willow => Some(CROWN_KINDS.len() - 1),
        _ => Some(2 + usize::from(vd_client::ecotone::species_group(species))),
    }
}

/// ★ EACH VARIANT'S FAR PICTURE AS A LEVEL (once its meshes are made): its quad — the corners round the sphere's centre in the
/// mesh's frame (the bounds' reach), the centre itself in the normal's place, the corner in the uv's — and its two pictures as
/// a cut-out, two-sided material; appended after the mesh levels.
pub(crate) fn oct_parts(
    dir: &str,
    variants: &mut [Variant],
    meshes: &mut Assets<Mesh>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
) {
    if !oct_on() {
        return;
    }
    let table = oct_table(dir);
    let res = oct_res();
    let mut made = 0usize;
    for v in variants.iter_mut() {
        if v.oct.is_some() || v.parts.iter().take(v.levels.len()).any(Option::is_none) {
            continue;
        }
        let Some(meta) = table.get(&v.name).copied() else {
            continue;
        };
        let Some((albedo, nd, unshadowed)) =
            oct_images(dir, &v.name, meta, res, leaf_light_of(&v.name))
        else {
            tracing::warn!(variant = %v.name, "the far picture's images did not read");
            continue;
        };
        v.own_shade = Some(std::sync::Arc::new(own_shade_table(
            crown_kind_of(&v.name),
            &unshadowed,
        )));
        tracing::info!(variant = %v.name, kind = ?crown_kind_of(&v.name), unshadowed = ?&unshadowed[15..20],
                       own = ?&v.own_shade.as_ref().map(|t| t[15..20].to_vec()),
                       facing = ?&v.own_shade.as_ref().map(|t| t[40..45].to_vec()), "B367: a variant's own shade (view 65°, behind; facing)");
        let (c, r) = (meta.centre, meta.radius);
        let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let mut mesh = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            corners
                .map(|[u, w]| [c[0] + u * r, c[1] + w * r, c[2]])
                .to_vec(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![c; 4]);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, corners.to_vec());
        mesh.insert_indices(bevy::mesh::Indices::U16(vec![0, 1, 2, 0, 2, 3]));
        let (albedo_h, nd_h) = (images.add(albedo), images.add(nd));
        v.oct_sphere = Some([c[0], c[1], c[2], r]);
        // The crown's extent from the finest mesh's vertices about the sphere's centre (a margin of a twentieth for the bake's
        // antialiased edge).
        let (mut rh, mut lo, mut hi) = (0.0f32, f32::INFINITY, f32::NEG_INFINITY);
        for (m, _) in v
            .parts
            .first()
            .and_then(Option::as_ref)
            .into_iter()
            .flatten()
        {
            if let Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) = meshes
                .get(m)
                .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
            {
                for q in p {
                    rh = rh.max((q[0] - c[0]).hypot(q[2] - c[2]));
                    lo = lo.min(q[1]);
                    hi = hi.max(q[1]);
                }
            }
        }
        if rh > 0.0 && hi > lo {
            let half_h = (hi - c[1]).max(c[1] - lo);
            v.oct_extent = Some([(rh * 1.05).min(r), (half_h * 1.05).min(r)]);
        }
        v.oct_look = Some((albedo_h.clone(), nd_h.clone()));
        let m = materials.add(StandardMaterial {
            base_color_texture: Some(albedo_h),
            normal_map_texture: Some(nd_h),
            alpha_mode: AlphaMode::Mask(0.5),
            double_sided: true,
            cull_mode: None,
            ..Default::default()
        });
        v.parts.push(Some(vec![(meshes.add(mesh), m)]));
        v.oct = Some((v.parts.len() - 1, meta.frames));
        made += 1;
    }
    if made > 0 {
        tracing::info!(made, res, reach = oct_reach_m(), "the far trees' pictures");
    }
}

/// ★ UNITY'S LOD BIAS on the pack's screen heights (`VD_TREE_LOD_BIAS`, a look's comparison; one as the pack authored them).
fn lod_bias() -> f64 {
    static B: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("VD_TREE_LOD_BIAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|b: &f64| *b > 0.0)
            .unwrap_or(1.0)
    })
}

/// The folder's switch points (`lods.txt`: a line a variant — its name, its LODGroup bound in metres, its levels' screen
/// heights, largest first).
fn switches(dir: &str) -> std::collections::BTreeMap<String, (f64, Vec<f64>)> {
    std::fs::read_to_string(format!("{dir}/lods.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            let name = w.next()?.to_owned();
            let size: f64 = w.next()?.parse().ok()?;
            let heights: Vec<f64> = w.filter_map(|h| h.parse().ok()).collect();
            (!heights.is_empty()).then_some((name, (size, heights)))
        })
        .collect()
}

/// ★ THE VARIANTS AS THE WORKERS KNOW THEM (B301 item 5: a crown's impostor is the mesh it becomes): each variant's name, its
/// law's kinds, whether it stands dead, its height and crown at its own size (`crown_shapes.txt`) and its impostor
/// (`impostors/impostors.txt`: its layer in the impostors' arrays and its half width at its own size) — from the folder's
/// tables alone, so a worker chooses each tree's variant exactly as the meshes draw it.
#[derive(Clone, Debug)]
pub(crate) struct VariantInfo {
    pub(crate) name: String,
    dead: bool,
    kinds: Vec<forest::Species>,
    height_m: f64,
    crown_over_height: Option<f64>,
    crown_opacity: Option<f64>,
    impostor: Option<(u32, f64)>,
}

/// The trees' folder's variant table ([`VariantInfo`]), read once; empty without the tables.
pub(crate) fn variant_table() -> &'static [VariantInfo] {
    static TABLE: std::sync::OnceLock<Vec<VariantInfo>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let Some(dir) = trees_dir() else {
            return Vec::new();
        };
        let impostors = impostor_list(dir);
        let mut out: Vec<VariantInfo> = std::fs::read_to_string(format!("{dir}/crown_shapes.txt"))
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                let (h, d) = (
                    w.get(1)?.parse::<f64>().ok()?,
                    w.get(2)?.parse::<f64>().ok()?,
                );
                let name = (*w.first()?).to_owned();
                (h > 0.0 && d > 0.0).then(|| VariantInfo {
                    dead: name.contains("dead") || name == "forest_pine_10",
                    kinds: kinds_of(&name),
                    height_m: h,
                    crown_over_height: Some(d / h),
                    crown_opacity: w.get(3).and_then(|k| k.parse().ok()),
                    impostor: impostors
                        .iter()
                        .position(|(n, _)| *n == name)
                        .map(|i| (i as u32, impostors[i].1)),
                    name,
                })
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    })
}

/// The folder's impostors (`impostors/impostors.txt`: a line a variant — its name, its half width and height, metres at its
/// own size), those whose two pictures are there, in the arrays' order.
pub(crate) fn impostor_list(dir: &str) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> =
        std::fs::read_to_string(format!("{dir}/impostors/impostors.txt"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                let name = (*w.first()?).to_owned();
                let half: f64 = w.get(1)?.parse().ok()?;
                let both = ["albedo", "normal"].iter().all(|k| {
                    std::path::Path::new(&format!("{dir}/impostors/{name}_{k}.png")).exists()
                });
                (both && half > 0.0).then_some((name, half))
            })
            .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out.dedup_by(|a, b| a.0 == b.0);
    out
}

/// ★ A TREE'S VARIANT (the workers' and the meshes' one choice, [`variant_table`]): the variant of its kind that bends its
/// pack's shape least — the sum of its height's and crown width's scales' logarithms' sizes (the law's crown diameter drawn as
/// the hull's circle's) — with its crown's width over its height's scale and its foliage's inner copy ([`inner_scale`]);
/// a dead tree (no crown) by its height alone.
fn choose(
    table: &[VariantInfo],
    (height, crown, canopy): (f64, f64, f64),
    dead: bool,
    species: forest::Species,
) -> Option<(u16, f32, f32)> {
    let stretch = |k: usize| match table[k].crown_over_height {
        Some(r) if !dead && crown > 0.0 && height > 0.0 => (crown / height) / r,
        _ => 1.0,
    };
    let bend = |k: usize| (height / table[k].height_m).ln().abs() + stretch(k).ln().abs();
    let k = (0..table.len())
        .filter(|&k| table[k].dead == dead && table[k].kinds.contains(&species))
        .min_by(|&a, &b| bend(a).total_cmp(&bend(b)))?;
    let inner = match table[k].crown_opacity {
        Some(o) if !dead => inner_scale(o, canopy),
        _ => 0.0,
    };
    Some((k as u16, stretch(k) as f32, inner as f32))
}

/// The trees.
#[derive(Default)]
pub(crate) struct TreeState {
    variants: Vec<Variant>,
    /// ★ T1b: the trees' tiles, made on the workers and batched in their own frames.
    tiled: Tiled,
}

/// ★ THE TREES: load the variants, make their materials, ask the workers for the law's trees of the tiles round the eye, and
/// batch and place each tile's trees in its own frame against the eye each frame.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_trees(
    terrain: Res<crate::terrain::Terrain>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    gltf_meshes: Res<Assets<bevy::gltf::GltfMesh>>,
    gltf_materials: Res<Assets<bevy::gltf::GltfMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut state: Local<TreeState>,
    mut commands: Commands,
    mut batches: Query<&mut crate::tree_pass::TreeBatch>,
    mut uploads: bevy::prelude::ResMut<CrownUploads>,
    mut far: bevy::prelude::ResMut<crate::far_trees::FarUploads>,
) {
    let Some(dir) = trees_dir() else {
        return;
    };
    if state.variants.is_empty() {
        load(dir, &asset_server, &mut state.variants);
    }
    make_parts(
        (&gltfs, &gltf_meshes, &gltf_materials, &meshes),
        &mut materials,
        &mut state.variants,
    );
    oct_parts(
        dir,
        &mut state.variants,
        &mut meshes,
        &mut images,
        &mut materials,
    );
    if state.variants.is_empty()
        || state
            .variants
            .iter()
            .any(|v| v.height_m.is_none() || v.parts.iter().any(Option::is_none))
    {
        return;
    }
    let Some((realm, centre, facing)) =
        terrain.drawn_placements().find(|(realm, centre, facing)| {
            terrain.lane.body(*realm).is_some_and(|b| {
                (facing.inverse() * -*centre).length() - b.radius_m() < EYE_OVER_RADIUS_M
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
    let rho = air_density(terrain.lane.charter(realm), body);
    tiled_trees(
        (
            realm,
            body,
            cache,
            words,
            (rho, terrain.lane.season_step(realm)),
        ),
        (centre, facing, eye),
        (&meshes, &materials),
        &mut state,
        &mut commands,
        &mut batches,
        (&mut uploads, &mut far),
        terrain.frame_ticks,
    );
}

/// ★ THE KINDS A PACK'S VARIANT DRAWS (B288; `forest_sources.md` §9 item 10): the Mountain Trees pack's firs draw spruce and fir
/// (the shade-tolerant conifers), the Mountain Environment pack's forest pines draw pine (its `forest_pine_10` the dead pine),
/// the Forest pack's beeches draw beech and, until an evergreen oak is bought, the holm oak of the warm-temperate forests (B301;
/// the Coast pack's dry oak, B289, no longer drawn); ★ the shrubs above the treeline (B319): the Mountain pack's dwarf pines and
/// the Meadow pack's grey willows.
fn kinds_of(variant: &str) -> Vec<forest::Species> {
    if variant.starts_with("fir_") {
        vec![forest::Species::Spruce, forest::Species::Fir]
    } else if variant.starts_with("forest_pine_") {
        vec![forest::Species::Pine]
    } else if variant.starts_with("dwarf_pine_") {
        // ★ B319: the shrubs above the treeline — the dwarf pines the drained ground's, the grey willows the wet's.
        vec![forest::Species::DwarfPine]
    } else if variant.starts_with("grey_willow_") {
        vec![forest::Species::Willow]
    } else if variant.starts_with("jungle_tree_") || variant.starts_with("tall_tree_") {
        // ★ T4 (B305): the Jungle pack's canopy trees draw the shade-tolerant tropical evergreen, its medium trees both
        // tropical kinds, its small trees the pioneers.
        vec![forest::Species::TropicalEvergreen]
    } else if variant.starts_with("medium_tree_") {
        vec![
            forest::Species::TropicalEvergreen,
            forest::Species::TropicalPioneer,
        ]
    } else if variant.starts_with("stree_") {
        vec![forest::Species::TropicalPioneer]
    } else if variant.starts_with("beech_") {
        // ★ THE HOLM OAK BY THE BEECHES (B301 item 3: no owned pack holds an evergreen oak; the Coast pack's dry oak, its crown
        // 80 % see-through, no longer drawn) until an evergreen oak is bought — the law still sizes each tree.
        vec![forest::Species::Beech, forest::Species::HolmOak]
    } else {
        Vec::new()
    }
}

/// The folder's variants: `<variant>_lod<k>.gltf` grouped by variant, its levels in order.
pub(crate) fn load(dir: &str, asset_server: &AssetServer, variants: &mut Vec<Variant>) {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|e| {
            e.filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| n.ends_with(".gltf"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let table = switches(dir);
    for name in names {
        let Some((variant, _)) = name.trim_end_matches(".gltf").rsplit_once("_lod") else {
            continue;
        };
        let path = format!("{dir}/{name}");
        // ★ THE PACKS' TEXTURES ON THE GPU ALONE (2026-12-13, the orbit film's 17 GB client: 107 pack textures kept a CPU copy
        // beside the GPU's, 4.1 GB; nothing on the CPU reads their pixels — the far pictures' bakes read their own files):
        // the glTF's images load for the render world only. Its meshes keep both (their bounds and reach are read here).
        let handle = asset_server
            .load_builder()
            .with_settings(|s: &mut bevy::gltf::GltfLoaderSettings| {
                s.load_materials = bevy::asset::RenderAssetUsages::RENDER_WORLD;
            })
            .override_unapproved()
            .load(path);
        match variants.iter_mut().find(|v| v.name == variant) {
            Some(v) => {
                v.levels.push(handle);
                v.parts.push(None);
            }
            None => variants.push(Variant {
                name: variant.to_owned(),
                levels: vec![handle],
                parts: vec![None],
                height_m: None,
                switch: table.get(variant).cloned(),
                oct: None,
                oct_sphere: None,
                oct_look: None,
                oct_extent: None,
                own_shade: None,
            }),
        }
    }
    tracing::info!(
        %dir,
        variants = variants.len(),
        switched = variants.iter().filter(|v| v.switch.is_some()).count(),
        "STEP 3b's TRY: the owner's plants placed by their laws"
    );
}

/// Each level's parts once its glTF, mesh and materials are here; each variant's height from its first level's meshes.
pub(crate) fn make_parts(
    (gltfs, gltf_meshes, gltf_materials, meshes): (
        &Assets<bevy::gltf::Gltf>,
        &Assets<bevy::gltf::GltfMesh>,
        &Assets<bevy::gltf::GltfMaterial>,
        &Assets<Mesh>,
    ),
    materials: &mut Assets<StandardMaterial>,
    variants: &mut [Variant],
) {
    for v in variants.iter_mut() {
        for k in 0..v.levels.len() {
            if v.parts[k].is_some() {
                continue;
            }
            let Some(mesh) = gltfs
                .get(&v.levels[k])
                .and_then(|g| g.meshes.first())
                .and_then(|m| gltf_meshes.get(m))
            else {
                continue;
            };
            let mut parts = Vec::new();
            for primitive in &mesh.primitives {
                let Some(g) = primitive
                    .material
                    .as_ref()
                    .and_then(|m| gltf_materials.get(m))
                else {
                    parts.clear();
                    break;
                };
                let leaves = g.alpha_mode != AlphaMode::Opaque;
                let m = materials.add(StandardMaterial {
                    base_color: g.base_color,
                    base_color_texture: g.base_color_texture.clone(),
                    normal_map_texture: g.normal_map_texture.clone(),
                    occlusion_texture: g.occlusion_texture.clone(),
                    metallic_roughness_texture: g.metallic_roughness_texture.clone(),
                    perceptual_roughness: g.perceptual_roughness,
                    metallic: g.metallic,
                    alpha_mode: if leaves {
                        AlphaMode::Mask(0.5)
                    } else {
                        AlphaMode::Opaque
                    },
                    double_sided: leaves,
                    cull_mode: if leaves {
                        None
                    } else {
                        Some(bevy::render::render_resource::Face::Back)
                    },
                    ..Default::default()
                });
                parts.push((primitive.mesh.clone(), m));
            }
            if !parts.is_empty() {
                v.parts[k] = Some(parts);
            }
        }
        if v.height_m.is_none()
            && let Some(Some(parts)) = v.parts.first()
        {
            let top = parts
                .iter()
                .filter_map(|(m, _)| meshes.get(m)?.attribute(Mesh::ATTRIBUTE_POSITION).cloned())
                .filter_map(|a| match a {
                    bevy::mesh::VertexAttributeValues::Float32x3(p) => p
                        .iter()
                        .map(|q| q[1])
                        .fold(None, |a: Option<f32>, y| Some(a.map_or(y, |a| a.max(y)))),
                    _ => None,
                })
                .fold(None, |a: Option<f32>, y| Some(a.map_or(y, |a| a.max(y))));
            v.height_m = top.map(f64::from);
        }
    }
}

/// A placed tree: its foot (the body's frame), its turn, its height (m), whether it stands dead and its kind.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spot {
    pub(crate) pos: DVec3,
    pub(crate) turn: DQuat,
    pub(crate) height_m: f64,
    pub(crate) dead: bool,
    pub(crate) species: forest::Species,
    /// The crown's diameter, m (Jucker's, the law's own).
    pub(crate) crown_m: f64,
    /// ★ Its stem at breast height, cm (the law's; its sway's frequency and stiffness read it, [`sway_of`]).
    pub(crate) stem_cm: f64,
    /// ★ The canopy's share at its point (the canopy law's `c`; `NaN` where the law did not read one).
    pub(crate) canopy: f64,
    /// ★ Its variant in [`variant_table`] with its crown's width over its height's scale and its foliage's inner copy
    /// ([`choose`]).
    pub(crate) choice: Option<(u16, f32, f32)>,
}

/// The trees' level's cell `(face, i, j)` under the direction `d` and the level's cells along a face's edge.
fn tree_cell(body: &vd_terrain::BodyDefinition, d: DVec3) -> (vd_seed::bend::Face, i32, i32, u32) {
    let n_l = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let d = d.normalize();
    let face = vd_seed::bend::face_of(d.to_array());
    let (t, s) = vd_seed::bend::face_coords(face, d.to_array());
    let cell = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(n_l)).floor() as i32;
    (face, cell(t), cell(s), n_l)
}

/// A trees' level cell's side, metres (a face's edge is a quarter circle: R·(π/2)/n; the search square was twice too small
/// before).
fn tree_cell_m(body: &vd_terrain::BodyDefinition) -> f64 {
    body.radius_m() * std::f64::consts::FRAC_PI_2
        / f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG))
}

thread_local! {
    /// (A reading: whether the last tile's trees came from the shard's record, B392.)
    static FROM_RECORD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The last rectangle's mean canopy share over its points (the crowns' raster's reading against it).
    static LAST_MEAN_C: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::NAN) };
    /// (A reading: the last rectangle's time in the points' own shares and in the stands, nanoseconds, and the shares' calls.)
    static LAST_SPLIT: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// (A reading: the last rectangle's stages, nanoseconds — its setup, the law's placement, the trees' ground and turn.)
    static LAST_STAGES: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// ★ THE LAW'S TREES OF A RECTANGLE of the trees' level (`face`, cells `i0..i1` × `j0..j1`; [`forest::trees_in`]), each on
/// the drawn ground over the sea; `None` while the climate record or the canopy's field is not here yet (a tile asks again).
pub(crate) fn rect_trees(
    realm: vd_core::pose::RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    stands: &mut std::collections::BTreeMap<u32, Option<Stand>>,
    (log, with_shrubs): (bool, bool),
) -> Option<Vec<Spot>> {
    let set_up = std::time::Instant::now();
    let lattice = body.macro_lattice()?;
    let plants = cache
        .wind()
        .and_then(|w| vd_terrain::substance::CoverClimate::new(w, &words, cache.head.sea_m))?;
    let radius = body.radius_m();
    let n_l = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let level = vd_terrain::fine::points::Level::new(body.seed(), forest::TREE_LEVEL_ID, n_l)?;
    let tiles = cache.tiles();
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: cache.head.sea_m,
        words,
    };
    // ★ THE EDGE (B291): with the ground's plants by the cells' own law (`VD_BENCH_ECOTONE=sharp|spread`), each tree stands
    // by the same field's forest chance at its own point — the floor's and the trees' one edge; else by the nodes, as the
    // ground today. ★ THE CANOPY (B293, `VD_BENCH_ECOTONE=canopy`): each node's stand by the water (on grass-dominated land
    // too), each point's share the stand's stems RE-TILED at the point's own canopy share, `ln(1 − c(x)) / ln(1 − c̄)`.
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let canopy = vd_client::ecotone::draws_canopy();
    let field = std::cell::RefCell::new(
        vd_client::ecotone::draws_cells()
            .then(|| vd_client::ecotone::Field::new(body, cache, realm, &lattice, words))
            .flatten(),
    );
    if vd_client::ecotone::draws_cells() && field.borrow().is_none() {
        return None;
    }
    let edge = if field.borrow().is_some() {
        forest::Edge::Cells
    } else {
        forest::Edge::Nodes
    };
    // The canopy's reading: nodes with a stand / without, and the points' shares.
    let tally = std::cell::RefCell::new((0usize, 0usize, Vec::<f64>::new()));
    // Each point's canopy share by its direction (its tree's crown opacity reads it, [`law_opacity`]).
    let shares: std::cell::RefCell<std::collections::BTreeMap<[i64; 3], f64>> = Default::default();
    let split = std::cell::Cell::new((0u64, 0u64, 0u64));
    let mut stands_at = |c: vd_terrain::fine::points::CellId| {
        let started = std::time::Instant::now();
        let face = vd_seed::bend::Face::from_index(c.face).unwrap_or(face);
        let out =
            forest::nodes_around(&lattice, face, forest::TREE_RUNG, (c.i, c.j)).map(|(n, w)| {
                let stand = if canopy {
                    let s = field.borrow_mut().as_mut().and_then(|f| f.water_stand(n));
                    let mut t = tally.borrow_mut();
                    if s.is_some() {
                        t.0 += 1;
                    } else {
                        t.1 += 1;
                    }
                    s
                } else {
                    *stands
                        .entry(n)
                        .or_insert_with(|| forest::node_stand(&ctx, &plants, n))
                };
                (stand, w)
            });
        let (a, b, n) = split.get();
        split.set((a, b + started.elapsed().as_nanos() as u64, n));
        out
    };
    let local_share = |d: [Gf; 3]| {
        let mut held = field.borrow_mut();
        let Some(f) = held.as_mut() else {
            return Gf::ONE;
        };
        let dir = d.map(Gf::to_f64);
        let face = vd_seed::bend::face_of(dir);
        let (t, s) = vd_seed::bend::face_coords(face, dir);
        let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
        let (cu, cv) = (at(t), at(s));
        let nodes = forest::nodes_around(&lattice, face, 0, (cu.floor() as i32, cv.floor() as i32))
            .map(|(n, w)| (w.to_f64(), n));
        if !canopy {
            return Gf::from_f64(f.forest_at(face, (cu, cv), &nodes).unwrap_or(0.0));
        }
        // The stands' own cover round the point (their stems tile it) and the point's canopy share.
        let (mut cover, mut weight) = (0.0, 0.0);
        for &(w, n) in &nodes {
            if let Some(st) = f.water_stand(n) {
                cover += w * st.cover.to_f64();
                weight += w;
            }
        }
        let Some(c) = f.canopy_at(face, (cu, cv), &nodes) else {
            return Gf::ZERO;
        };
        shares.borrow_mut().insert(dir_key(dir), c);
        {
            let mut t = tally.borrow_mut();
            if t.2.len() < 100_000 {
                t.2.push(c);
            }
        }
        if weight <= 0.0 {
            return Gf::ZERO;
        }
        let c_bar = (cover / weight).clamp(1.0e-3, 0.999);
        Gf::from_f64((1.0 - c.min(0.999)).ln() / (1.0 - c_bar).ln())
    };
    let mut local_at = |d: [Gf; 3]| {
        let started = std::time::Instant::now();
        let r = local_share(d);
        let (a, b, n) = split.get();
        split.set((a + started.elapsed().as_nanos() as u64, b, n + 1));
        r
    };
    let placed = std::time::Instant::now();
    let setup_ns = placed.duration_since(set_up).as_nanos() as u64;
    // ★ B388's RULED SUMS (`VD_BENCH_TREES_EXACT=1`, a bench's switch until the owner's pairs): the margin the widest shadow
    // any stand casts, the shadows across the face edges, each kernel term an integer (`forest::trees_in_exact`).
    let place = if trees_exact_bench() {
        forest::trees_in_exact
    } else {
        forest::trees_in
    };
    let mut trees = place(
        (&level, Gf::from_f64(radius)),
        face,
        (i0, i1, j0, j1),
        &mut stands_at,
        (&mut local_at, edge),
        // ★ THE SEED SHADOWS AND THE YOUNG TREES ROUND THEIR PARENTS (B295–B296, the default with the canopy law;
        // `VD_TREE_CLUMP=0` a run's control): the trees gathered round their canopy parents, the mean kept.
        canopy && !std::env::var("VD_TREE_CLUMP").is_ok_and(|v| v.trim() == "0"),
    );
    LAST_SPLIT.with(|m| m.set(split.get()));
    // ★ THE SHRUBS ABOVE THE TREELINE (ruling B319): the canopy law's woody share past the years a tree stands, where BIOME4's
    // shrub tundra stands — on the shrubs' own points (one candidate a metre), each node's alpine-belt stand re-tiled at the
    // point's own shrub share; each placed shrub's height the shrub law's at its own air and its kind its own ground's (the
    // willows on the wet). Unclumped (no placing law for shrubs found at source).
    if with_shrubs && !shrub_term_only() && canopy && field.borrow().is_some() {
        trees.extend(rect_shrubs(
            (body, &lattice, radius, n0),
            &field,
            face,
            (i0, i1, j0, j1),
            edge,
        ));
    }
    let spotted = std::time::Instant::now();
    let place_ns = spotted.duration_since(placed).as_nanos() as u64;
    if canopy {
        let t = tally.borrow();
        if !t.2.is_empty() {
            LAST_MEAN_C.with(|m| m.set(t.2.iter().sum::<f64>() / t.2.len() as f64));
        }
    }
    if canopy && log {
        let t = tally.borrow();
        let mut c = t.2.clone();
        c.sort_by(f64::total_cmp);
        let q = |p: f64| {
            c.get(((c.len().max(1) - 1) as f64 * p) as usize)
                .copied()
                .unwrap_or(f64::NAN)
        };
        tracing::info!(
            stands = t.0,
            none = t.1,
            points = c.len(),
            c10 = q(0.1),
            c50 = q(0.5),
            c90 = q(0.9),
            trees = trees.len(),
            "B293: the canopy's stands and the points' shares"
        );
    }
    let spots = spots_of((body, cache), &trees, &|d| {
        shares
            .borrow()
            .get(&dir_key(d))
            .copied()
            .unwrap_or(f64::NAN)
    });
    LAST_STAGES.with(|m| m.set((setup_ns, place_ns, spotted.elapsed().as_nanos() as u64)));
    Some(spots)
}

/// ★ THE TREES FROM THE SHARD'S RECORD (rulings B386–B392; the plants' design §9a step 4): where the 16 m tile under the rectangle
/// `(i0, i1, j0, j1)` of the trees' level on `face` has its standing plants here (`ArtifactCache::plants`), its trees and — when
/// asked — its shrubs in the rectangle, each named again from its candidate and layer by the generator's one code
/// (`vd_terrain::plants::facts`, B390) on the planes the shard sent, then drawn as [`rect_trees`]' are ([`spots_of`]); the law's
/// mean canopy share over the rectangle beside them ([`LAST_MEAN_C`], the far raster's). `None` where no record is here (the
/// client places them itself meanwhile).
pub(crate) fn record_trees(
    realm: vd_core::pose::RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    with_shrubs: bool,
) -> Option<Vec<Spot>> {
    use vd_terrain::fine::l1::TileKey;
    use vd_terrain::plants::{facts, field::LawField};
    let book = cache.finer()?;
    let n_tree = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let per = (i64::from(n_tree) / i64::from(book.edge_cells())) as i32 * book.side() as i32;
    let (tx, ty) = (i0.div_euclid(per), j0.div_euclid(per));
    let plants = cache.plants()?;
    let lists = plants.get(&TileKey { face, tx, ty })?.standing.clone()?;
    let lattice = body.macro_lattice()?;
    let field = vd_client::ecotone::Field::new(body, cache, realm, &lattice, words)?;
    let mut law = LawField::new(
        field.field_laws(),
        (&lattice, &**cache.tiles()),
        words,
        cache.head.sea_m,
    );
    // The planes the shard sent for the tile and its neighbours, held as the field's own (no law run again here).
    let side = book.side();
    for dy in -1..=1 {
        for dx in -1..=1 {
            let key = TileKey {
                face,
                tx: tx + dx,
                ty: ty + dy,
            };
            if let Some(plane) = plants
                .get(&key)
                .and_then(|t| t.whole.clone())
                .filter(|p| p.side() == side)
            {
                law.hold_plane(face, key.tx, key.ty, plane);
            }
        }
    }
    let level = vd_terrain::fine::points::Level::new(body.seed(), forest::TREE_LEVEL_ID, n_tree)?;
    let base = (tx * per, ty * per);
    let mut trees: Vec<forest::Tree> = lists
        .0
        .iter()
        .filter(|s| {
            let (i, j) = (base.0 + s.x as i32, base.1 + s.y as i32);
            (i0..i1).contains(&i) && (j0..j1).contains(&j)
        })
        .filter_map(|s| facts::tree(&mut law, &level, face, base, &s))
        .collect();
    if with_shrubs && !shrub_term_only() {
        let k = 1i32 << (forest::TREE_RUNG - forest::SHRUB_RUNG);
        let shrub_level = vd_terrain::fine::points::Level::new(
            body.seed(),
            forest::SHRUB_LEVEL_ID,
            body.ladder().cells_per_edge(forest::SHRUB_RUNG),
        )?;
        let sbase = (base.0 * k, base.1 * k);
        let radius = Gf::from_f64(body.radius_m());
        trees.extend(
            lists
                .1
                .iter()
                .filter(|s| {
                    let (i, j) = (sbase.0 + s.x as i32, sbase.1 + s.y as i32);
                    (i0 * k..i1 * k).contains(&i) && (j0 * k..j1 * k).contains(&j)
                })
                .filter_map(|s| {
                    facts::shrub(&mut law, (book, radius), &shrub_level, face, sbase, &s)
                }),
        );
    }
    // The law's mean canopy share over the rectangle's 16 m cells (each 16 m cell `per/side` trees' cells a side).
    let cells16 = per / side as i32;
    let (mut sum, mut n) = (0.0, 0.0);
    if let Some(plane) = law.plane_of(book, face, tx, ty) {
        let (x0, x1) = (
            (i0 - base.0) / cells16,
            (i1 - base.0 + cells16 - 1) / cells16,
        );
        let (y0, y1) = (
            (j0 - base.1) / cells16,
            (j1 - base.1 + cells16 - 1) / cells16,
        );
        for y in y0.max(0)..y1.min(side as i32) {
            for x in x0.max(0)..x1.min(side as i32) {
                let (p, h) = plane.at(0, x as usize, y as usize);
                if h > 0.0 {
                    sum += p[0];
                    n += 1.0;
                }
            }
        }
    }
    if n > 0.0 {
        LAST_MEAN_C.with(|m| m.set(sum / n));
    }
    FROM_RECORD.with(|m| m.set(true));
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let law = std::cell::RefCell::new(law);
    Some(spots_of((body, cache), &trees, &|d| {
        let f = vd_seed::bend::face_of(d);
        let (t, u) = vd_seed::bend::face_coords(f, d);
        let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
        law.borrow_mut()
            .smooth_parts(book, f, (at(t), at(u)))
            .map_or(f64::NAN, |(p, _)| p[0])
    }))
}

/// ★ THE LAW'S TREES AS DRAWN SPOTS: each on the drawn ground over the sea, out of a river's water and off mostly wet ground, turned
/// by its draw, its variant chosen by its height, crown and canopy share (`canopy_of` its point's) — one rule for the trees the client
/// places ([`rect_trees`]) and those the shard's records name ([`record_trees`], B392).
fn spots_of(
    (body, cache): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
    ),
    trees: &[forest::Tree],
    canopy_of: &dyn Fn([f64; 3]) -> f64,
) -> Vec<Spot> {
    let radius = body.radius_m();
    let sea = radius + f64::from(cache.head.sea_m);
    let cells_rung0 = body.ladder().cells_per_edge(0);
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let table = variant_table();
    trees
        .iter()
        .filter_map(|t| {
            let up = DVec3::from_array(t.dir.map(|x| x.raw() as f64 / unit)).normalize();
            let ground = vd_client::chunks::drawn_between_m(body, Some(cache), up.to_array())?;
            // ★ ON DRY GROUND BY THE WATER THE GAME DRAWS (T4, B305): where the finest water word is held, a tree stands on the
            // place's dry share as the plants do (a dry lowland under the sea's datum keeps its trees — MEASURED: a tropical
            // coast plain 4 m under the datum, no water drawn, stood treeless); where none is held, the sea's datum.
            // ★ B344: never in a river's own water (a narrower river is only a share of its cell's wet mark).
            if vd_client::ecotone::in_river(cache, up.to_array(), cells_rung0) {
                return None;
            }
            match vd_client::ecotone::dry_at(cache, up.to_array(), cells_rung0) {
                Some(dry) if dry < 0.5 => return None,
                Some(_) => {}
                None if ground <= sea => return None,
                None => {}
            }
            let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
            let north = up.cross(east);
            let angle = t.turn.to_f64() * std::f64::consts::TAU;
            let x = east * angle.cos() + north * angle.sin();
            let rot = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up)));
            Some(Spot {
                pos: up * ground,
                turn: rot,
                height_m: t.height_m.to_f64(),
                dead: t.dead,
                species: t.species,
                crown_m: t.crown_m.to_f64(),
                stem_cm: t.stem_cm.to_f64(),
                canopy: canopy_of(up.to_array()),
                choice: None,
            })
            .map(|mut s| {
                s.choice = choose(table, (s.height_m, s.crown_m, s.canopy), s.dead, s.species);
                s
            })
        })
        .collect()
}

/// ★ P0's BENCH DOOR (rulings B385–B389, `docs/investigation/2026-12-12/stateless_plants_design.md` §9): today's placement of a
/// rectangle ([`rect_trees`], the game's own path), each plant named by its candidate — its level's cell and index, found as the
/// candidate whose direction its foot stands on — with the facts a record would carry. A reading only: nothing drawn or kept.
pub(crate) fn bench_plants(
    realm: vd_core::pose::RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    face: vd_seed::bend::Face,
    rect: (i32, i32, i32, i32),
    with_shrubs: bool,
) -> Option<Vec<crate::plants_bench::BenchPlant>> {
    let mut stands = std::collections::BTreeMap::new();
    let spots = rect_trees(
        realm,
        (body, cache, words),
        face,
        rect,
        &mut stands,
        (false, with_shrubs),
    )?;
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let level_of = |rung: u8, id: u8| {
        let n = body.ladder().cells_per_edge(rung);
        vd_terrain::fine::points::Level::new(body.seed(), id, n).map(|l| (l, n))
    };
    let trees = level_of(forest::TREE_RUNG, forest::TREE_LEVEL_ID)?;
    let shrubs = level_of(forest::SHRUB_RUNG, forest::SHRUB_LEVEL_ID)?;
    Some(
        spots
            .iter()
            .filter_map(|s| {
                let shrub = is_shrub(s.species);
                let (level, n) = if shrub { &shrubs } else { &trees };
                let d = s.pos.normalize();
                let f = vd_seed::bend::face_of(d.to_array());
                let (t, u) = vd_seed::bend::face_coords(f, d.to_array());
                let cell = |c: f64| {
                    ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(*n)).floor() as i32
                };
                let id = vd_terrain::fine::points::CellId {
                    face: f.index(),
                    i: cell(t),
                    j: cell(u),
                };
                let k = (0..4u8)
                    .map(|k| {
                        let c = level.candidate(id, k);
                        let e =
                            DVec3::from_array(c.dir.map(|x| x.raw() as f64 / unit)).normalize() - d;
                        (e.length_squared(), k)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))?;
                Some(crate::plants_bench::BenchPlant {
                    shrub,
                    face: f.index(),
                    i: id.i,
                    j: id.j,
                    k: k.1,
                    miss: k.0.sqrt() * body.radius_m(),
                    species: s.species as u8,
                    height_m: s.height_m,
                    stem_cm: s.stem_cm,
                    crown_m: s.crown_m,
                    dead: s.dead,
                    canopy: s.canopy,
                    variant: s.choice.map(|c| c.0),
                })
            })
            .collect(),
    )
}

/// (P0's reading: the last rectangle's stages — its setup, the law's placement, the trees' ground and turn — nanoseconds.)
pub(crate) fn bench_last_stages() -> (u64, u64, u64) {
    LAST_STAGES.with(std::cell::Cell::get)
}

/// (P0's reading: the last rectangle's time in the points' own canopy shares and in the stands, nanoseconds, and the shares'
/// calls.)
pub(crate) fn bench_last_split() -> (u64, u64, u64) {
    LAST_SPLIT.with(std::cell::Cell::get)
}

/// ★ THE SHRUBS OF A RECTANGLE of the trees' level (ruling B319; [`rect_trees`]'s shrub pass): the shrubs' points over the same
/// ground, [`forest::trees_in`] with each node's shrub stand ([`vd_client::ecotone::Field::shrub_stand`]) and each point's own
/// shrub share ([`vd_client::ecotone::Field::shrub_at`]), then each shrub's height and kind its own point's.
fn rect_shrubs(
    (body, lattice, radius, n0): (
        &vd_terrain::BodyDefinition,
        &vd_terrain::macro_lattice::MacroLattice,
        f64,
        f64,
    ),
    field: &std::cell::RefCell<Option<vd_client::ecotone::Field<'_>>>,
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    edge: forest::Edge,
) -> Vec<forest::Tree> {
    let Some(level) = vd_terrain::fine::points::Level::new(
        body.seed(),
        forest::SHRUB_LEVEL_ID,
        body.ladder().cells_per_edge(forest::SHRUB_RUNG),
    ) else {
        return Vec::new();
    };
    let k = 1i32 << (forest::TREE_RUNG - forest::SHRUB_RUNG);
    // ★ NONE WHERE THE FIELD HOLDS NONE (ruling B390): where every square the shrubs' smooth reading can take over the
    // rectangle (a cell's margin round it, the points' own places) is held with a share of nought, no shrub is kept — the pass
    // is skipped, the same shrubs (none). Only well inside a face (a point's face is then the rectangle's).
    let (a0, a1, b0, b1) = (i0 * k, i1 * k, j0 * k, j1 * k);
    let inside = |a: i32, b: i32| a >= 1 && f64::from(b) <= n0 - 1.0;
    if inside(a0, a1)
        && inside(b0, b1)
        && field.borrow_mut().as_mut().is_some_and(|f| {
            f.shrubs_nought_in(
                face,
                (f64::from(a0) - 1.0, f64::from(a1) + 1.0),
                (f64::from(b0) - 1.0, f64::from(b1) + 1.0),
            )
        })
    {
        return Vec::new();
    }
    // Each cell's own reading (its wet ground and its shrubs' height), by the cell.
    let own: std::cell::RefCell<ShrubCells> = Default::default();
    let seen_covers: std::cell::RefCell<Vec<(f64, f64)>> = Default::default();
    let mut stands_at = |c: vd_terrain::fine::points::CellId| {
        let face = vd_seed::bend::Face::from_index(c.face).unwrap_or(face);
        forest::nodes_around(lattice, face, forest::SHRUB_RUNG, (c.i, c.j)).map(|(n, w)| {
            (
                field.borrow_mut().as_mut().and_then(|f| f.shrub_stand(n)),
                w,
            )
        })
    };
    let mut local_at = |cell: vd_terrain::fine::points::CellId, d: [Gf; 3]| {
        let mut held = field.borrow_mut();
        let Some(f) = held.as_mut() else {
            return Gf::ZERO;
        };
        let dir = d.map(Gf::to_f64);
        let face = vd_seed::bend::face_of(dir);
        let (t, s) = vd_seed::bend::face_coords(face, dir);
        let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
        let (cu, cv) = (at(t), at(s));
        let nodes = forest::nodes_around(lattice, face, 0, (cu.floor() as i32, cv.floor() as i32))
            .map(|(n, w)| (w.to_f64(), n));
        let (mut cover, mut weight) = (0.0, 0.0);
        for &(w, n) in &nodes {
            if let Some(st) = f.shrub_stand(n) {
                cover += w * st.cover.to_f64();
                weight += w;
            }
        }
        let Some((c, wet, h)) = f.shrub_at(face, (cu, cv), &nodes) else {
            return Gf::ZERO;
        };
        own.borrow_mut()
            .insert((cell.face, cell.i, cell.j), (wet, h));
        if weight <= 0.0 || c <= 0.0 {
            return Gf::ZERO;
        }
        let c_bar = (cover / weight).clamp(1.0e-3, 0.999);
        // (B369's bench reading: each cell's own cover beside its stand's.)
        if shrub_stats_on() {
            seen_covers.borrow_mut().push((c, c_bar));
        }
        Gf::from_f64((1.0 - c.min(0.999)).ln() / (1.0 - c_bar).ln())
    };
    let mut shrubs = forest::shrubs_in(
        (&level, Gf::from_f64(radius)),
        face,
        (i0 * k, i1 * k, j0 * k, j1 * k),
        &mut stands_at,
        (&mut local_at, edge),
    );
    let own = own.borrow();
    shrubs.retain_mut(|t| {
        let Some(&(wet, h)) = own.get(&(t.cell.face, t.cell.i, t.cell.j)) else {
            return false;
        };
        t.species = if wet {
            forest::Species::Willow
        } else {
            forest::Species::DwarfPine
        };
        t.height_m = Gf::from_f64(h);
        h > 0.0
    });
    // ★ (B369's bench, `VD_BENCH_SHRUB_STATS=1`: the rectangle's shrubs against their law — each one's crown disc summed over the
    // rectangle's cells (a metre square each), and the cells' own covers beside their stands'.)
    if shrub_stats_on() {
        let covers = seen_covers.borrow();
        if !covers.is_empty() {
            let cells = f64::from((i1 - i0) * k) * f64::from((j1 - j0) * k);
            let discs: f64 = shrubs
                .iter()
                .map(|t| std::f64::consts::PI * (t.crown_m.to_f64() / 2.0).powi(2))
                .sum();
            let n = covers.len() as f64;
            let (c_sum, cbar_sum) = covers
                .iter()
                .fold((0.0, 0.0), |(a, b), (c, cb)| (a + c, b + cb));
            let law: f64 = covers
                .iter()
                .map(|(c, _)| -(1.0 - c.min(0.999)).ln())
                .sum::<f64>()
                / n;
            tracing::info!(
                shrubs = shrubs.len(),
                cells,
                discs_over_ground = discs / cells,
                law_discs_over_ground = law,
                cell_cover = c_sum / n,
                stand_cover = cbar_sum / n,
                crown_m = shrubs.first().map_or(0.0, |t| t.crown_m.to_f64()),
                "B369: a rectangle's shrubs against their law"
            );
        }
    }
    shrubs
}

/// The bench's shrub reading (`VD_BENCH_SHRUB_STATS=1`, B369), read once.
fn shrub_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_BENCH_SHRUB_STATS").is_ok_and(|v| v.trim() == "1"))
}

/// Each shrub cell's own reading (its wet ground and its shrubs' height), by the cell's face and place.
type ShrubCells = std::collections::BTreeMap<(u8, i32, i32), (bool, f64)>;

/// A point's direction as a map key (its components to a billionth: the law's point and its tree's agree far finer).
fn dir_key(d: [f64; 3]) -> [i64; 3] {
    d.map(|x| (x * 1.0e9).round() as i64)
}

// ★ T1b — THE TREES' TILES (`docs/investigation/2026-11-25/forest_by_law_design.md` §9: "the trees placed per tile by
// `forest::trees_in` on the builders' threads, never round the eye alone"). A tile is a square of the trees' level's cells;
// its trees are made ONCE on the trees' workers (the law over the tile with its seed shadows' margins — every tile its
// neighbours' trees, `forest::trees_in`), kept while the fine ground under it stays the same, and batched in the tile's own
// frame (a tree's foot against the tile's anchor), so the eye's move writes one placement a tile a frame and regroups only
// a near tile whose trees change their level of detail.

/// A tile's side in the trees' level's cells (~256 m at 2 m cells: the seed shadows' margins read about twice its area).
const TREE_TILE_CELLS: i32 = 128;
/// How far past the meshes' reach a tile keeps its trees, metres (a tile's side: the eye's move re-asks it before it is near).
const LEAN_MARGIN_M: f64 = 256.0;

/// ★ THE CROWNS' PATTERN'S REACH (T2f, B299 "Crown pattern next": the law's own crowns past the meshes out to 1–2 km), metres:
/// the tiles out to it are made (MEASURED 2026-11-27: a 256 m tile 250–450 ms for ~1 500 trees on one worker — ~140 tiles,
/// ~20 s on two) and their crowns rasterised; past it the term's mean alone (an 8 m crown ~5 px at the reference view).
// ★ 2.5 km (the owner, 2026-11-27: "just Color instead of canopy trees … is not good enough"): the law's own crowns drawn
// farther, the far ring's cover past them (a 24-tile ring holds the ~22 tiles a side it asks).
const PATTERN_REACH_M: f64 = 2_500.0;
/// A crown tile's side in texels: one a trees' cell.
pub(crate) const CROWN_TILE_TEXELS: u32 = TREE_TILE_CELLS as u32;
/// The crown tiles' ring round the eye, tiles a side (24 × 256 m: the pattern's reach both ways with room), and its slots.
const CROWN_RING: i32 = 24;
pub(crate) const CROWN_SLOTS: u32 = (CROWN_RING * CROWN_RING) as u32;
/// The crowns' table's bytes: four `vec4` of head, then a `vec4<i32>` a slot.
pub(crate) const CROWN_TABLE_BYTES: u64 = 16 * (4 + CROWN_SLOTS as u64 + 2 + FAR_SLOTS as u64);

/// ★ THE FAR TILES (B301 item 4, "the very trees only": the far forest the law's own trees, never their statistics): a far
/// tile is `FAR_TILE_CELLS` of the trees' level a side (1 km on the home planet), its trees placed by the same law over the same
/// points as the near tiles' (`forest::trees_in`; the seed shadows' margins cost ~1.3 times its area against a near tile's
/// ~2.5), kept only as its crowns' raster at `FAR_TEXELS` a side (8 m): each texel the share its trees' crowns cover (their
/// law discs at the trees' 2 m cells) and their mean top — the canopy's mean reads that local cover past the crowns' pattern,
/// so the clumps and gaps the very trees make show to `FAR_REACH_M`.
/// ★ B364 (the owner: "Ring to ~18 km"): THE RING REACHES 18 km — where a pixel's short side passes three far texels (the shader's
/// `FAR_TEXTURE_TEXELS`, ~24 m: the clumps' texture gone by the pixel) at the window's ~934 pixels a radian; past the pictures'
/// own reach ([`OCT_FAR_M`]) a far tile keeps its raster alone (no pictures, no trees held). The ring's side holds every tile a
/// reach can want at the trees' 2 m cells (`2·⌈reach / tile⌉ + 1`, a test), so no two wanted tiles share a slot.
const FAR_TILE_CELLS: i32 = 512;
pub(crate) const FAR_TEXELS: u32 = 128;
const FAR_RING: i32 = 40;
pub(crate) const FAR_SLOTS: u32 = (FAR_RING * FAR_RING) as u32;
const FAR_REACH_M: f64 = 18_000.0;
/// ★ THE FAR RASTER'S TWO HEIGHT CLASSES, m (B363): the cover of the crowns of trees under each — the knots of the cumulative
/// cover the term reads at a pixel's distance (the least pixels' height there, `3·d/869.1`: 10 m at 2.9 km, 20 m at 5.8 km).
pub(crate) const FAR_CLASS_M: [f64; 2] = [10.0, 20.0];
/// A far tile's mark on its face byte.
const FAR_FLAG: u8 = 0x80;

/// ★ B360's probe: at nine places of the far tile `(ti, tj)` on `face`, the canopy law's share as the trees read it
/// (`Field::canopy_at`) and as the ground's texel reads it (`Field::texel`'s crowns, a 32-cell and a 128-cell span), logged.
fn probe_far_canopy(job: &Job, face: u8, (ti, tj): (i32, i32), cells: i32) {
    let Some(f) = vd_seed::bend::Face::from_index(face) else {
        return;
    };
    let Some(lattice) = job.body.macro_lattice() else {
        return;
    };
    let Some(mut field) =
        vd_client::ecotone::Field::new(&job.body, &job.cache, job.realm, &lattice, job.words)
    else {
        tracing::info!("B360 probe: no field");
        return;
    };
    let cell0 = f64::from(1u32 << forest::TREE_RUNG);
    let side = f64::from(cells) * cell0;
    let mut rows = Vec::new();
    for b in 1..=3 {
        for a in 1..=3 {
            let cu = (f64::from(ti * cells)) * cell0 + side * f64::from(a) / 4.0;
            let cv = (f64::from(tj * cells)) * cell0 + side * f64::from(b) / 4.0;
            let nodes: Vec<(f64, u32)> =
                forest::nodes_around(&lattice, f, 0, (cu.floor() as i32, cv.floor() as i32))
                    .map(|(n, w)| (w.to_f64(), n))
                    .to_vec();
            let soils: Vec<(f64, u32, f64)> = nodes.iter().map(|&(w, n)| (w, n, 1.0)).collect();
            let point = field.canopy_at(f, (cu, cv), &nodes);
            let texel = |field: &mut vd_client::ecotone::Field<'_>, span: f64| {
                field
                    .texel(f, 0, (cu, cv), span, &soils)
                    .and_then(|(p, _)| p)
                    .map(|p| p[vd_client::ecotone::CROWN_COVER])
            };
            let near = texel(&mut field, 32.0);
            let wide = texel(&mut field, 128.0);
            let open = field
                .open_at(f, (cu, cv), &nodes)
                .map(|(c, g, _, _)| (c, g));
            let forms = field
                .texel(f, 0, (cu, cv), 32.0, &soils)
                .and_then(|(p, _)| p)
                .map(|p| {
                    let sward: f64 = p[..vd_terrain::substance::LIFE_FORMS].iter().sum();
                    let litter = p[vd_terrain::substance::LIFE_FORMS]
                        + p[vd_terrain::substance::LIFE_FORMS + 1];
                    (sward, litter)
                });
            let bare = field.placed(f, 0, (cu, cv), 32.0, &soils);
            rows.push(format!(
                "c {point:.2?} crowns {near:.2?}/{wide:.2?} open(c,g) {open:.2?} sward,litter {forms:.2?} bare {bare:.2?}"
            ));
        }
    }
    tracing::info!(tile = ?(face, ti, tj), rows = ?rows, "B360 probe: point / texel 32 / texel 128");
}

/// A tile's nearest distance from the eye as the frame measured it (a log's reading; negative where none).
fn job_near_m(distance: &std::collections::BTreeMap<TileId, f64>, tile: TileId) -> f64 {
    distance.get(&tile).copied().unwrap_or(-1.0)
}

/// Whether a tile is a far one.
fn is_far(t: TileId) -> bool {
    t.0 & FAR_FLAG != 0
}

/// A tile's side in the trees' cells.
fn tile_cells(t: TileId) -> i32 {
    if is_far(t) {
        FAR_TILE_CELLS
    } else {
        TREE_TILE_CELLS
    }
}

/// A far tile's slot in the far ring.
fn far_slot((_, ti, tj): TileId) -> u32 {
    (ti.rem_euclid(FAR_RING) * FAR_RING + tj.rem_euclid(FAR_RING)) as u32
}

/// ★ A FAR TILE'S CROWNS (B301 item 4): each `FAR_TEXELS` texel of the far tile `(face, ti, tj)` — (R) the share its trees'
/// law crowns cover (each crown a disc of its law diameter at the trees' cells, the union, averaged over the texel), (G) their
/// mean top over the ground (`CROWN_TOP_M` the byte's whole), (B) nought, (A) one where held. Dead trees bear no crown.
fn far_raster(
    trees: &[Spot],
    (face, ti, tj): (vd_seed::bend::Face, i32, i32),
    body: &vd_terrain::BodyDefinition,
) -> Vec<[u8; 4]> {
    let side = FAR_TILE_CELLS as usize;
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let cell_m = tree_cell_m(body);
    let (u0, v0) = (
        f64::from(ti * FAR_TILE_CELLS),
        f64::from(tj * FAR_TILE_CELLS),
    );
    let mut cover = vec![0.0f32; side * side];
    let mut top = vec![0.0f32; side * side];
    // ★ THE COVER OF THE SHORTER CROWNS (B363, the far canopy's first slice): each cell's cover by the crowns of trees under
    // [`FAR_CLASS_M`]'s two heights — the term draws, at each pixel's distance, the cover of the trees under that distance's least
    // pixels (no impostor draws them), so no ground between the trees' pictures and the term stands bare.
    let mut short = [vec![0.0f32; side * side], vec![0.0f32; side * side]];
    for t in trees.iter().filter(|t| !t.dead) {
        let d = t.pos.normalize().to_array();
        if vd_seed::bend::face_of(d) != face {
            continue;
        }
        let (a, b) = vd_seed::bend::face_coords(face, d);
        let u = (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l - u0;
        let v = (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l - v0;
        let r_c = (t.crown_m / 2.0).max(0.5) / cell_m;
        let (x0, x1) = (
            (u - r_c - 1.0).floor() as i64,
            (u + r_c + 1.0).ceil() as i64,
        );
        let (y0, y1) = (
            (v - r_c - 1.0).floor() as i64,
            (v + r_c + 1.0).ceil() as i64,
        );
        for y in y0.max(0)..y1.min(side as i64) {
            for x in x0.max(0)..x1.min(side as i64) {
                let rho = ((x as f64 + 0.5 - u).powi(2) + (y as f64 + 0.5 - v).powi(2)).sqrt();
                let c = (r_c + 0.5 - rho).clamp(0.0, 1.0) as f32;
                if c <= 0.0 {
                    continue;
                }
                let k = y as usize * side + x as usize;
                cover[k] = cover[k].max(c);
                top[k] = top[k].max(t.height_m as f32);
                for (class, h) in short.iter_mut().zip(FAR_CLASS_M) {
                    if t.height_m < h {
                        class[k] = class[k].max(c);
                    }
                }
            }
        }
    }
    let per = side / FAR_TEXELS as usize;
    let texels = FAR_TEXELS as usize;
    // Each texel's cover and its crowns' cover-weighted top, then each coarser level's from its four (the cover's mean, the top
    // weighted by cover): the shader reads the level whose texel is the pixel's footprint (from 15 km a texel of 8 m is under a
    // pixel — MEASURED 2026-11-28: read at the finest level alone the ring stood as a speckled square).
    let mut level: Vec<(f32, f32, [f32; 2])> = (0..texels * texels)
        .map(|k| {
            let (fx, fy) = (k % texels, k / texels);
            let (mut c, mut h, mut sh) = (0.0f32, 0.0f32, [0.0f32; 2]);
            for y in fy * per..(fy + 1) * per {
                for x in fx * per..(fx + 1) * per {
                    c += cover[y * side + x];
                    h += top[y * side + x] * cover[y * side + x];
                    for (o, class) in sh.iter_mut().zip(&short) {
                        *o += class[y * side + x];
                    }
                }
            }
            let n = (per * per) as f32;
            (c / n, h / n, sh.map(|v| v / n))
        })
        .collect();
    let mut out = Vec::with_capacity(texels * texels * 4 / 3 + 1);
    let mut n = texels;
    loop {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        out.extend(level.iter().map(|&(share, weighted, sh)| {
            let mean_top = if share > 0.0 { weighted / share } else { 0.0 };
            // (The crowns' cover, their cover-weighted top, and the cover of the crowns under each of [`FAR_CLASS_M`]'s heights,
            // the taller class's in blue and the shorter's in alpha.)
            [
                byte(share),
                ((f64::from(mean_top) / CROWN_TOP_M).clamp(0.0, 1.0) * 255.0).round() as u8,
                byte(sh[1]),
                byte(sh[0]),
            ]
        }));
        if n == 1 {
            return out;
        }
        let half = n / 2;
        level = (0..half * half)
            .map(|k| {
                let (x, y) = (2 * (k % half), 2 * (k / half));
                let four = [
                    y * n + x,
                    y * n + x + 1,
                    (y + 1) * n + x,
                    (y + 1) * n + x + 1,
                ];
                let (c, h, sh) = four.iter().fold((0.0, 0.0, [0.0f32; 2]), |(c, h, sh), &i| {
                    (
                        c + level[i].0,
                        h + level[i].1,
                        [sh[0] + level[i].2[0], sh[1] + level[i].2[1]],
                    )
                });
                (c / 4.0, h / 4.0, sh.map(|v| v / 4.0))
            })
            .collect();
        n = half;
    }
}

/// ★ THE SWAY'S LAWS (T3, B304; a read-only study of the sources, 2026-11-28 — `scratchpad/txt/`): a tree's first mode's
/// frequency `f = 0.0766 + 3.1219·DBH/H²` Hz, DBH in cm and H in m (Moore & Maguire 2004, 602 trees of eight conifers — read
/// through Shin et al. 2016's quotation; pines `0.0948 + 2.6552·DBH/H²`; checked by a cantilever's `≈ 417·d/H²` and Jonsson et
/// al. 2007's spruce; broad-leaved trees the same form until their own law, Jackson et al. 2021's `f ∝ H^−½`, is read); its
/// crown top's mean deflection under a wind `U` at its top `δ = ½ρ·C_d·A·U² · a²(3H − a)/(6·E·I) · T` — the crown's drag at its
/// centre's height `a` on a cantilever stem `E·πD⁴/64`, `T` a paraboloid stem's taper over a uniform one (1.7, computed by the
/// study), C_d 0.5 on the still crown (Rudnicki et al. 2004: 0.22–0.47 at 20 m/s), green wood's E 8 GPa — so `κ = δ/U²`, the
/// crown's streamlining applied in the drawing (`tree_pass.wesl`, Mayhead 1973's `V = −0.72`).
const SWAY_FREQ: (f64, f64) = (0.0766, 3.1219);
const SWAY_FREQ_PINE: (f64, f64) = (0.0948, 2.6552);
const GREEN_WOOD_E_PA: f64 = 8.0e9;
const CROWN_DRAG: f64 = 0.5;
const CROWN_FRONTAL: f64 = 0.6;
const STEM_TAPER: f64 = 1.7;

/// ★ A TREE'S SWAY (T3): its first mode's frequency (Hz), its top's deflection per square of the wind at its top (m per
/// (m/s)²) in the body's air of density `rho` (kg/m³), its height (m), its phase (its own draw). A dead tree bears no crown.
fn sway_of(t: &Spot, rho: f64) -> [f32; 4] {
    let h = t.height_m.max(1.0);
    let d = (t.stem_cm / 100.0).max(0.02);
    let (f0, fa) = if t.species == forest::Species::Pine {
        SWAY_FREQ_PINE
    } else {
        SWAY_FREQ
    };
    let f = f0 + fa * t.stem_cm.max(2.0) / (h * h);
    let ei = GREEN_WOOD_E_PA * std::f64::consts::PI * d.powi(4) / 64.0;
    let crown = if t.dead { 0.0 } else { t.crown_m };
    let area = CROWN_FRONTAL * std::f64::consts::FRAC_PI_4 * crown * crown;
    let a = (h - crown / 2.0).max(0.5 * h);
    let kappa = 0.5 * rho * CROWN_DRAG * area * a * a * (3.0 * h - a) / (6.0 * ei) * STEM_TAPER;
    let phase = (t.pos.x * 0.731 + t.pos.y * 0.317 + t.pos.z * 0.519).rem_euclid(1.0);
    [f as f32, kappa as f32, h as f32, phase as f32]
}

/// ★ THE WIND AT THE CROWNS' TOPS (T3): the climate's wind at the tile's place (`vd_client::chunks::sea_wind_reader`, the year's
/// mean; the sea's 10 m wind) taken up to a blending height over the sea's roughness and down to a canopy of height `h` by
/// Raupach 1994's profile (displacement 0.75h, roughness 0.08h, `u*/U_h` 0.3 at λ one — read through Floors et al. 2021): about
/// 0.48 of the 10 m wind over a 20 m forest; in the body's axes (the batch frame's), the canopy top's turbulence intensity
/// (`σ_u/U_h` ≈ 1.8·0.3) in `w`.
const SEA_Z0_M: f64 = 0.0002;
pub(crate) const BLENDING_M: f64 = 60.0;
pub(crate) const KARMAN: f64 = 0.41;
const CANOPY_USTAR_RATIO: f64 = 0.3;
const CANOPY_TURBULENCE: f64 = 0.55;
pub(crate) fn crown_wind(
    cache: &vd_client::artifact_book::ArtifactCache,
    season: Option<i64>,
    at: DVec3,
    h: f64,
) -> bevy::math::Vec4 {
    let h = h.clamp(2.0, 0.8 * BLENDING_M);
    let down_to = KARMAN / ((BLENDING_M - 0.75 * h) / (0.08 * h)).ln() / CANOPY_USTAR_RATIO;
    let mut v = blending_wind(cache, season, at) * down_to;
    // A bench's hold (`VD_TREE_WIND_MS`, never a default): the crowns' wind at that speed along the climate's direction (east
    // round the spin axis where the climate has none) — the law shown at a windy place on a calm body.
    if let Some(held) = tree_wind_held() {
        let d = at.normalize();
        let east = DVec3::Z.cross(d).normalize_or_zero();
        v = v.try_normalize().unwrap_or(east) * held;
    }
    bevy::math::Vec4::new(v.x as f32, v.y as f32, v.z as f32, CANOPY_TURBULENCE as f32)
}

/// The climate's wind at `at` (the sea's 10 m wind, the year's mean or the season's) taken up to the blending height over the
/// sea's roughness, in the body's axes — where every canopy's own profile starts.
pub(crate) fn blending_wind(
    cache: &vd_client::artifact_book::ArtifactCache,
    season: Option<i64>,
    at: DVec3,
) -> DVec3 {
    let read = vd_client::chunks::sea_wind_reader(cache.wind().map(|w| &**w), season);
    let (_, v) = read(at.normalize());
    v * ((BLENDING_M / SEA_Z0_M).ln() / (10.0 / SEA_Z0_M).ln())
}

/// The bench's hold of the crowns' wind (`VD_TREE_WIND_MS`, m/s), read once.
fn tree_wind_held() -> Option<f64> {
    static HELD: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *HELD.get_or_init(|| {
        std::env::var("VD_TREE_WIND_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &f64| v.is_finite() && *v >= 0.0)
    })
}

/// A tile's wind at its crowns' tops at the season's step, read once a step.
fn tile_wind(
    tile: &mut TileState,
    cache: &vd_client::artifact_book::ArtifactCache,
    season: Option<i64>,
) -> bevy::math::Vec4 {
    match tile.wind {
        Some((at, w)) if at == season => w,
        _ => {
            let w = crown_wind(cache, season, tile.anchor, tile.top_m);
            tile.wind = Some((season, w));
            w
        }
    }
}

/// ★ THE BODY'S AIR AT ITS SURFACE (T3): its density `p/(g·H)` (the isothermal column's weight over its scale height — the
/// charter's own words, Earth's 1.23 kg/m³), nought for a body with no air.
pub(crate) fn air_density(
    charter: Option<&vd_core::look::BodyCharter>,
    body: &vd_terrain::BodyDefinition,
) -> f64 {
    let Some(c) = charter else { return 0.0 };
    match (c.p_surf_pa, c.scale_height_m) {
        (Some(p), Some(h)) if h > 0 => {
            f64::from(p) / (f64::from(body.facts().gravity_mm_s2) / 1000.0 * f64::from(h))
        }
        _ => 0.0,
    }
}

/// ★ THE TERM'S FOLD OF THE VERY TREES (B303, the far ring's fill edge: MEASURED 2026-11-28 — the very trees' crowns, clumped
/// round their parents, cover ~5 % less of the ground than the law's share, which reads the crowns at random; with the far
/// forest lit by its own law a tile still filling stood as a straight edge): the held far tiles' mean cover over the law's mean
/// share on their points — the term multiplies the law's share by it wherever no far texel is held (a tile still coming, past the
/// ring, under the near crowns), so the law's smooth share is the very trees' own mean (B227) and a tile landing changes only the
/// texture. One where none is held.
fn far_fold(held: &std::collections::BTreeMap<TileId, (f64, f64)>) -> f64 {
    let (cover, law) = held
        .values()
        .filter(|(_, l)| *l > 0.05)
        .fold((0.0, 0.0), |(c, l), (tc, tl)| (c + tc, l + tl));
    if law > 0.0 {
        (cover / law).clamp(0.5, 1.5)
    } else {
        1.0
    }
}

/// The far tiles' mip levels (`FAR_TEXELS` down to one texel).
pub(crate) const FAR_MIPS: u32 = FAR_TEXELS.trailing_zeros() + 1;
/// The crown surface's height range the raster holds, metres (a byte: a quarter metre).
const CROWN_TOP_M: f64 = 64.0;

/// ★ A TILE'S CROWNS (T2f): each 2 m cell of the tile `(face, ti, tj)` — (R) the crowns' cover (each crown a disc of its law
/// diameter, its edge spread over a cell), (G) the highest crown's top surface over the ground there, (A) that crown's centre
/// over the ground (each crown a sphere of its own radius under its top; its shell between `2·A − G` and `G`; `CROWN_TOP_M`
/// the bytes' whole), (B) that tree's own keep draw in 64ths over its species group in the low two bits ([`crown_group`];
/// read at the nearest texel). Dead trees bear no crown. ★ BESIDE IT, THE CROWNS' IMPOSTORS (B301 item 5): each cell's top
/// crown's place in its variant's impostor — the impostor's coordinates at the cell's centre (R, G; linear within a crown, so
/// the card's filter is exact inside it), its layer in the impostors' arrays (B), one where held (A) — half floats.
fn crown_raster(
    trees: &[Spot],
    (face, ti, tj): (vd_seed::bend::Face, i32, i32),
    body: &vd_terrain::BodyDefinition,
) -> (Vec<[u8; 4]>, Vec<[u16; 4]>) {
    let side = CROWN_TILE_TEXELS as usize;
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let cell_m = tree_cell_m(body);
    let (u0, v0) = (
        f64::from(ti * TREE_TILE_CELLS),
        f64::from(tj * TREE_TILE_CELLS),
    );
    let mut out = vec![[0u8; 4]; side * side];
    let mut imp = vec![[0u16; 4]; side * side];
    let mut top = vec![-1.0f64; side * side];
    let mut mid = vec![0.0f64; side * side];
    let table = variant_table();
    // A drawn-world point's chart cells within the tile.
    let chart = |p: DVec3| {
        let (a, b) = vd_seed::bend::face_coords(face, p.normalize().to_array());
        (
            (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l - u0,
            (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l - v0,
        )
    };
    for t in trees.iter().filter(|t| !t.dead) {
        let d = t.pos.normalize().to_array();
        if vd_seed::bend::face_of(d) != face {
            continue;
        }
        let (a, b) = vd_seed::bend::face_coords(face, d);
        let u = (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l - u0;
        let v = (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l - v0;
        // ★ THE CROWN AS ITS OPAQUE EQUIVALENT (the owner's descent, 2026-11-27: the raster holds each cell's highest crown
        // alone, so a ray through a porous crown met no lower one and the pattern showed ~30 % floor where the meshes and the
        // law show 5–15 %): a field of porous crowns of cover c and opacity k leaves the floor Li & Strahler's gap
        // `(1 − c)^{k/μ}`; a field of OPAQUE spheres of radius `r·√k` (cover `1 − (1 − c)^k`) leaves exactly that at every view
        // `μ` (a Boolean field of spheres: `exp(−λπr'²/μ)`) — so the pattern's crowns are those, solid, their tops the trees'.
        // (A tree standing alone is drawn as itself to the pattern's reach: never one of the pattern's crowns.)
        if stands_alone(t) {
            continue;
        }
        let r_m = opaque_radius_m(t);
        let r_c = r_m / cell_m;
        let word = (keep_draw(t.pos) << 2) | crown_group(t.species);
        let centre = (t.height_m - r_m).max(r_m * 0.5);
        // Its impostor: the layer, and the map from a cell's offset to the impostor's coordinates — its mesh's own X and Z
        // axes (its turn) in chart cells a metre, inverted, over the drawn half width (its own times its height's scale and
        // its crown's stretch).
        let impostor = t.choice.and_then(|(i, stretch, _)| {
            let info = table.get(usize::from(i))?;
            let (layer, half_own) = info.impostor?;
            let half = half_own * (t.height_m / info.height_m) * f64::from(stretch);
            let (xa, xb) = chart(t.pos + t.turn * DVec3::X);
            let (za, zb) = chart(t.pos + t.turn * DVec3::Z);
            let (m00, m10, m01, m11) = (xa - u, xb - v, za - u, zb - v);
            let det = m00 * m11 - m01 * m10;
            (det.abs() > 1.0e-12 && half > 0.0).then_some((
                layer,
                half,
                [m11 / det, -m01 / det, -m10 / det, m00 / det],
            ))
        });
        let (x0, x1) = (
            (u - r_c - 1.0).floor() as i64,
            (u + r_c + 1.0).ceil() as i64,
        );
        let (y0, y1) = (
            (v - r_c - 1.0).floor() as i64,
            (v + r_c + 1.0).ceil() as i64,
        );
        for y in y0.max(0)..y1.min(side as i64) {
            for x in x0.max(0)..x1.min(side as i64) {
                let rho = ((x as f64 + 0.5 - u).powi(2) + (y as f64 + 0.5 - v).powi(2)).sqrt();
                let cover = (r_c + 0.5 - rho).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let k = y as usize * side + x as usize;
                let rho_m = (rho * cell_m).min(r_m);
                let h = (t.height_m - r_m + (r_m * r_m - rho_m * rho_m).sqrt()).max(0.0);
                out[k][0] = out[k][0].max((cover * 255.0).round() as u8);
                if h > top[k] {
                    top[k] = h;
                    mid[k] = centre;
                    out[k][2] = word;
                    imp[k] = impostor.map_or([0; 4], |(layer, half, inv)| {
                        let (du, dv) = (x as f64 + 0.5 - u, y as f64 + 0.5 - v);
                        let (mx, mz) = (inv[0] * du + inv[1] * dv, inv[2] * du + inv[3] * dv);
                        let at = |q: f64| f16_bits((0.5 + q / (2.0 * half)).clamp(0.0, 1.0) as f32);
                        [at(mx), at(mz), f16_bits(layer as f32), f16_bits(1.0)]
                    });
                }
            }
        }
    }
    // ★ THE HEIGHTS PREMULTIPLIED BY THE CELL'S COVER (B308): the shader filters the cells and divides by the filtered cover, so a
    // crown's edge keeps its own heights — filtered raw against the empty cells' zeros an edge cell's column sank to half its
    // height, and the pattern's crowns drew as stacked slabs and their shadows as combs.
    for (k, cell) in out.iter_mut().enumerate() {
        if top[k] >= 0.0 {
            let c = f64::from(cell[0]) / 255.0;
            cell[1] = ((top[k] / CROWN_TOP_M).clamp(0.0, 1.0) * c * 255.0).round() as u8;
            cell[3] = ((mid[k] / CROWN_TOP_M).clamp(0.0, 1.0) * c * 255.0).round() as u8;
        }
    }
    (out, imp)
}

/// A crown's opaque equivalent's radius, m ([`crown_raster`]): its crown's radius times the square root of its drawn opacity.
fn opaque_radius_m(t: &Spot) -> f64 {
    (t.crown_m / 2.0).max(0.5)
        * drawn_opacity(opaque_share(crown_group(t.species)), t.canopy).sqrt()
}

/// A half float's bits of `x` (round to nearest; zero, normal numbers and their overflow to infinity — the impostors' raster's
/// coordinates in [0, 1] and small layer numbers).
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mant = b & 0x7f_ffff;
    let mut h = (u32::from(sign) | ((exp as u32) << 10) | (mant >> 13)) as u16;
    if mant & 0x1000 != 0 {
        h += 1;
    }
    h
}

/// ★ THE CROWNS' IMPOSTOR PICTURES (B301 item 5; `impostors/` beside the meshes, baked from above by `crown_impostor.py`): one
/// layer a variant in [`impostor_list`]'s order, with its mips — the base colours PREMULTIPLIED by their coverage in linear
/// light (sRGB-stored; the card's filter then keeps a crown's colour at every mip: colour = rgb / a) and the coverage; the
/// normals turned to the eye likewise premultiplied (`0.5 + 0.5·n·a`), their fourth word the leaf's up-facing over its crown's
/// mean (halved, premultiplied: the direct light's share a texel takes, mean one over the crown). `None` without them.
pub(crate) fn impostor_images() -> Option<(bevy::image::Image, bevy::image::Image)> {
    let dir = trees_dir()?;
    let list = impostor_list(dir);
    if list.is_empty() {
        return None;
    }
    let side = IMPOSTOR_SIDE as usize;
    let levels = IMPOSTOR_SIDE.ilog2() as usize + 1;
    let to_lin = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let to_srgb = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    let (mut albedo, mut normal) = (Vec::new(), Vec::new());
    for (name, _) in &list {
        let read = |kind: &str| -> Option<Vec<[f32; 4]>> {
            let img = image::open(format!("{dir}/impostors/{name}_{kind}.png"))
                .ok()?
                .to_rgba8();
            let img = image::imageops::resize(
                &img,
                side as u32,
                side as u32,
                image::imageops::FilterType::Triangle,
            );
            Some(
                img.pixels()
                    .map(|p| p.0.map(|v| f32::from(v) / 255.0))
                    .collect(),
            )
        };
        let (a, n) = (read("albedo")?, read("normal")?);
        // The crown's mean up-facing (coverage-weighted).
        let (mut up, mut w) = (0.0f32, 0.0f32);
        for (pa, pn) in a.iter().zip(&n) {
            up += pa[3] * (pn[2] * 2.0 - 1.0).max(0.0);
            w += pa[3];
        }
        let mean_up = (up / w.max(1.0e-6)).max(1.0e-3);
        // Level 0, premultiplied, in linear light.
        let mut la: Vec<[f32; 4]> = a
            .iter()
            .map(|p| {
                [
                    to_lin(p[0]) * p[3],
                    to_lin(p[1]) * p[3],
                    to_lin(p[2]) * p[3],
                    p[3],
                ]
            })
            .collect();
        let mut ln: Vec<[f32; 4]> = a
            .iter()
            .zip(&n)
            .map(|(pa, pn)| {
                let v = |c: f32| (c * 2.0 - 1.0) * pa[3];
                let f = ((pn[2] * 2.0 - 1.0).max(0.0) / mean_up / 2.0).min(1.0) * pa[3];
                [v(pn[0]), v(pn[1]), v(pn[2]), f]
            })
            .collect();
        let mut s = side;
        for level in 0..levels {
            for p in &la {
                albedo.extend(
                    [to_srgb(p[0]), to_srgb(p[1]), to_srgb(p[2]), p[3]]
                        .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
                );
            }
            for p in &ln {
                normal.extend(
                    [0.5 + 0.5 * p[0], 0.5 + 0.5 * p[1], 0.5 + 0.5 * p[2], p[3]]
                        .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
                );
            }
            if level + 1 < levels {
                let h = s / 2;
                let down = |src: &[[f32; 4]]| -> Vec<[f32; 4]> {
                    (0..h * h)
                        .map(|k| {
                            let (x, y) = (k % h, k / h);
                            let mut q = [0.0f32; 4];
                            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                                let p = src[(2 * y + dy) * s + 2 * x + dx];
                                for c in 0..4 {
                                    q[c] += p[c] / 4.0;
                                }
                            }
                            q
                        })
                        .collect()
                };
                la = down(&la);
                ln = down(&ln);
                s = h;
            }
        }
    }
    let make = |data: Vec<u8>, format| {
        let mut img = bevy::image::Image::new_uninit(
            bevy::render::render_resource::Extent3d {
                width: IMPOSTOR_SIDE,
                height: IMPOSTOR_SIDE,
                depth_or_array_layers: list.len() as u32,
            },
            bevy::render::render_resource::TextureDimension::D2,
            format,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        img.data = Some(data);
        img.texture_descriptor.mip_level_count = levels as u32;
        img.texture_view_descriptor = Some(bevy::render::render_resource::TextureViewDescriptor {
            dimension: Some(bevy::render::render_resource::TextureViewDimension::D2Array),
            ..Default::default()
        });
        img
    };
    Some((
        make(
            albedo,
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        ),
        make(
            normal,
            bevy::render::render_resource::TextureFormat::Rgba8Unorm,
        ),
    ))
}

/// The impostors' side, texels.
pub(crate) const IMPOSTOR_SIDE: u32 = 128;

/// A tree's keep draw in 64ths (the handover's, [`tree_hash`]): the raster's and [`lod_of`]'s one number.
fn keep_draw(pos: DVec3) -> u8 {
    (tree_hash(pos) * 64.0).floor().min(63.0) as u8
}

/// A species' group in the crowns' table (the pattern's): fir and spruce 0, pine 1, beech 2, the broad-leaved evergreens 3 (holm
/// oak and, T4, the tropical trees — the raster word holds two bits).
fn crown_group(species: forest::Species) -> u8 {
    vd_client::ecotone::species_group(species)
}

/// ★ THE CROWNS' UPLOADS (T2f): the frame's new tiles' rasters by slot, and the crowns' table (the eye's chart frame and each
/// slot's tile, [`crown_table_bytes`]) — extracted each frame and written by the render world.
#[derive(bevy::prelude::Resource, Default)]
pub(crate) struct CrownUploads {
    pending: Vec<(u32, Rasters)>,
    far_pending: Vec<(u32, Rasters)>,
    table: Vec<u8>,
}

/// The render world's crown uploads: the rasters wait while the crown tiles' array is not prepared yet.
#[derive(bevy::prelude::Resource, Default)]
pub(crate) struct RenderCrownUploads {
    pending: Vec<(u32, Rasters)>,
    far_pending: Vec<(u32, Rasters)>,
    table: Vec<u8>,
}

/// Extract this frame's crown uploads.
pub(crate) fn extract_crown_uploads(
    mut render: bevy::prelude::ResMut<RenderCrownUploads>,
    main: bevy::render::Extract<Option<bevy::prelude::Res<CrownUploads>>>,
) {
    if let Some(m) = main.as_ref() {
        render.pending.extend(m.pending.iter().cloned());
        render.far_pending.extend(m.far_pending.iter().cloned());
        if !m.table.is_empty() {
            render.table.clone_from(&m.table);
        }
    }
}

/// Write the crown uploads: each raster into its slot's layer, the table into its buffer.
pub(crate) fn write_crown_uploads(
    mut uploads: bevy::prelude::ResMut<RenderCrownUploads>,
    images: bevy::prelude::Res<
        bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>,
    >,
    device: bevy::prelude::Res<bevy::render::renderer::RenderDevice>,
    queue: bevy::prelude::Res<bevy::render::renderer::RenderQueue>,
) {
    if !uploads.table.is_empty() {
        queue.write_buffer(&crate::detail::crown_buffer(&device), 0, &uploads.table);
    }
    // ★ The far tiles' rasters into their far ring's slots (B301 item 4).
    if let Some(far) = images.get(crate::detail::FAR_TILES.id()) {
        for (slot, raster) in uploads.far_pending.drain(..) {
            // (Each level after the one before it: `far_raster`'s chain.)
            let mut at = 0usize;
            for mip in 0..FAR_MIPS {
                let n = FAR_TEXELS >> mip;
                let len = (n * n) as usize;
                let Some(texels) = raster.0.get(at..at + len) else {
                    break;
                };
                at += len;
                queue.write_texture(
                    bevy::render::render_resource::TexelCopyTextureInfo {
                        texture: &far.texture,
                        mip_level: mip,
                        origin: bevy::render::render_resource::Origin3d {
                            x: 0,
                            y: 0,
                            z: slot,
                        },
                        aspect: bevy::render::render_resource::TextureAspect::All,
                    },
                    texels.as_flattened(),
                    bevy::render::render_resource::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * n),
                        rows_per_image: Some(n),
                    },
                    bevy::render::render_resource::Extent3d {
                        width: n,
                        height: n,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }
    let Some(image) = images.get(crate::detail::CROWN_TILES.id()) else {
        return;
    };
    let side = CROWN_TILE_TEXELS;
    for (slot, raster) in uploads.pending.drain(..) {
        queue.write_texture(
            bevy::render::render_resource::TexelCopyTextureInfo {
                texture: &image.texture,
                mip_level: 0,
                origin: bevy::render::render_resource::Origin3d {
                    x: 0,
                    y: 0,
                    z: slot,
                },
                aspect: bevy::render::render_resource::TextureAspect::All,
            },
            raster.0.as_flattened(),
            bevy::render::render_resource::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * side),
                rows_per_image: Some(side),
            },
            bevy::render::render_resource::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        // ★ Its impostors' raster beside it (B301 item 5).
        if let Some(imp) = images.get(crate::detail::CROWN_IMPOSTOR.id())
            && raster.1.len() == raster.0.len()
        {
            let bytes: Vec<u8> = raster
                .1
                .iter()
                .flat_map(|t| t.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            queue.write_texture(
                bevy::render::render_resource::TexelCopyTextureInfo {
                    texture: &imp.texture,
                    mip_level: 0,
                    origin: bevy::render::render_resource::Origin3d {
                        x: 0,
                        y: 0,
                        z: slot,
                    },
                    aspect: bevy::render::render_resource::TextureAspect::All,
                },
                &bytes,
                bevy::render::render_resource::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8 * side),
                    rows_per_image: Some(side),
                },
                bevy::render::render_resource::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

/// A trees' tile's slot in the crowns' ring.
fn crown_slot((_, ti, tj): TileId) -> u32 {
    (ti.rem_euclid(CROWN_RING) * CROWN_RING + tj.rem_euclid(CROWN_RING)) as u32
}

/// ★ THE CROWNS' TABLE (T2f): (0) the eye's place on its face's chart in trees' cells from its own tile's corner, the
/// pattern's reach, the cell's metres; (1, 2) the chart's cells a metre of the drawn world's three axes (the chart's local
/// linear map round the eye: over 2 km under half a metre off on this body); (3) the face, the eye's tile, one; then each
/// slot's tile (ti, tj, face, one where written).
/// ★ The steps of a slot's fade remainder in its mark (2026-12-12; `ladder_fade.wesl`'s `near_tile_fade`).
const SLOT_FADE_STEPS: f32 = 1023.0;

fn crown_table_bytes(
    body: &vd_terrain::BodyDefinition,
    (eye, facing): (DVec3, DQuat),
    (tiles, far_held): (
        &std::collections::BTreeMap<TileId, TileState>,
        &mut dyn Iterator<Item = &TileId>,
    ),
    fold: f64,
    season_word: f32,
    now: u32,
) -> Vec<u8> {
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let face = vd_seed::bend::face_of(eye.normalize().to_array());
    let chart = |p: DVec3| {
        let (a, b) = vd_seed::bend::face_coords(face, p.normalize().to_array());
        (
            (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l,
            (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l,
        )
    };
    let (u, v) = chart(eye);
    let (ti, tj) = (
        (u.floor() as i32).div_euclid(TREE_TILE_CELLS),
        (v.floor() as i32).div_euclid(TREE_TILE_CELLS),
    );
    let h = 50.0;
    let mut ju = [0.0f32; 4];
    let mut jv = [0.0f32; 4];
    for (k, axis) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
        let b = facing.inverse() * axis;
        let (up, vp) = chart(eye + b * h);
        let (um, vm) = chart(eye - b * h);
        ju[k] = ((up - um) / (2.0 * h)) as f32;
        jv[k] = ((vp - vm) / (2.0 * h)) as f32;
    }
    let mut words: Vec<u8> = Vec::with_capacity(CROWN_TABLE_BYTES as usize);
    let f = |w: &mut Vec<u8>, x: [f32; 4]| x.iter().for_each(|v| w.extend(v.to_le_bytes()));
    let i = |w: &mut Vec<u8>, x: [i32; 4]| x.iter().for_each(|v| w.extend(v.to_le_bytes()));
    f(
        &mut words,
        [
            (u - f64::from(ti * TREE_TILE_CELLS)) as f32,
            (v - f64::from(tj * TREE_TILE_CELLS)) as f32,
            PATTERN_REACH_M as f32,
            tree_cell_m(body) as f32,
        ],
    );
    // (The chart's map's fourth words: the held rasters' tallest top (m), where the march toward the star may stop.)
    ju[3] = tiles
        .values()
        .filter(|t| t.raster.is_some())
        .map(|t| t.top_m)
        .fold(0.0, f64::max)
        .min(CROWN_TOP_M) as f32;
    f(&mut words, ju);
    // ★ (The fourth word of the other: the held rasters' lowest crown base (m), where the march toward the star starts.)
    jv[3] = tiles
        .values()
        .filter(|t| t.raster.is_some())
        .map(|t| t.base_m)
        .fold(f64::INFINITY, f64::min)
        .clamp(0.0, CROWN_TOP_M) as f32;
    f(&mut words, jv);
    i(&mut words, [i32::from(face.index()), ti, tj, 1]);
    let mut slots = vec![[0i32; 4]; CROWN_SLOTS as usize];
    // ★ (B372, "Canopy stands in": every near tile whose trees are made marks its slot — one where its crowns' raster is held, two
    // where none is (with the far pictures no near tile keeps one) — so the ground knows where the trees draw a place and draws the
    // canopy term whole where they do not yet; only the tiles within the ring's span round the eye's, so no two share a slot.
    // ★ 2026-12-12: and four times its fade's remainder over [`SLOT_FADE_STEPS`] on top ([`tile_fade`]): the term gives way to its
    // trees over the ramp they come in over; a settled tile's mark is today's.)
    let span = CROWN_RING / 2 - 1;
    for (id, t) in tiles {
        if id.0 == face.index() && (id.1 - ti).abs() <= span && (id.2 - tj).abs() <= span {
            let unfaded = ((1.0 - tile_fade(t.shown_at, now)) * SLOT_FADE_STEPS).round() as i32;
            slots[crown_slot(*id) as usize] = [
                id.1,
                id.2,
                i32::from(id.0),
                if t.raster.is_some() { 1 } else { 2 } + 4 * unfaded,
            ];
        }
    }
    for s in slots {
        i(&mut words, s);
    }
    // ★ THE FAR RING (B301 item 4): the eye's far tile, the near tile's corner within it (trees' cells), each far slot's tile.
    let (fti, ftj) = (
        ti.div_euclid(FAR_TILE_CELLS / TREE_TILE_CELLS),
        tj.div_euclid(FAR_TILE_CELLS / TREE_TILE_CELLS),
    );
    i(&mut words, [i32::from(face.index()), fti, ftj, 1]);
    f(
        &mut words,
        [
            (ti * TREE_TILE_CELLS - fti * FAR_TILE_CELLS) as f32,
            (tj * TREE_TILE_CELLS - ftj * FAR_TILE_CELLS) as f32,
            fold as f32,
            // ★ (B315: the season the ground's grass reads — its record's seasons × 1000 plus the place among them.)
            season_word,
        ],
    );
    let mut far = vec![[0i32; 4]; FAR_SLOTS as usize];
    for id in far_held {
        if id.0 & !FAR_FLAG == face.index() {
            far[far_slot(*id) as usize] = [id.1, id.2, i32::from(id.0 & !FAR_FLAG), 1];
        }
    }
    for s in far {
        i(&mut words, s);
    }
    words
}
/// ★ THE OBJECTS' FADE IN's switch (the rungs' blending in time, 2026-12-12; the owner on the measured pops: "Let's try";
/// `VD_OBJECT_FADE=1`): a tile's trees, shrubs, grass and rocks come in over the arrival ramp from the frame they first draw,
/// and the ground's canopy term gives way to its trees over the same ramp; off, they appear with their batches as today. A bench
/// switch until the loading records and the owner's look judge it.
pub(crate) fn object_fade_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_OBJECT_FADE").is_ok_and(|v| v.trim() == "1"))
}

/// ★ A TILE'S FADE IN at the ramp's clock `now` (`crate::terrain::Terrain::frame_ticks`, the ground's arrival ramp's): its age over
/// the arrival ramp since its objects first drew (`shown_at`, that clock's ticks) — nought in that frame, one half a second later —
/// and one where none is recorded or the switch is off.
pub(crate) fn tile_fade(shown_at: Option<u32>, now: u32) -> f32 {
    match shown_at.filter(|_| object_fade_on()) {
        Some(at) => vd_client::arrival::ramp_age(now, at, vd_client::arrival::ramp_ticks()) as f32,
        None => 1.0,
    }
}

/// ★ The trees' worker threads (the owner: every calculation on all cores): half the machine's cores, at least two — the
/// terrain's builders keep their own share (5 on this M4's 10, 7 on the owner's M4 Pro's 14).
fn tree_workers() -> usize {
    std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(2))
}
/// The tiles asked of the workers at once (the nearest first): two a worker.
fn tiles_in_flight() -> usize {
    2 * tree_workers()
}
/// The frames between two readings of the held tiles' inputs (a finer ground's arrival places a tile's trees again).
const TILE_CHECK_FRAMES: u64 = 60;
/// The frames before a tile whose inputs were not here is asked again.
const TILE_RETRY_FRAMES: u64 = 120;
/// The eye's move, metres, after which a tile's levels of detail are read again.
const REGROUP_M: f64 = 4.0;

/// A tile: its face and its index along the face's two axes.
type TileId = (u8, i32, i32);

/// A tile's trees asked of the workers.
struct Job {
    generation: u64,
    realm: RealmId,
    body: std::sync::Arc<vd_terrain::BodyDefinition>,
    cache: std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
    words: vd_terrain::substance::SubstanceWords,
    tile: TileId,
    sig: u64,
    /// ★ Whether the tile places its shrubs (B321: a near tile within the meshes' reach — the shrubs' crowns are no pattern's).
    shrubs: bool,
    /// ★ The tile's nearest distance from the eye when asked (metres) and the eye then: a far tile keeps each tree the far
    /// pictures can draw from within [`FAR_EYE_SLACK_M`] of that eye.
    near_m: f64,
    eye: DVec3,
}

/// ★ THE FAR TILES' EYE SLACK (metres): a far tile keeps a tree past the near ring's band's start and over the least pixels from
/// any eye within this of the eye it was asked at, and is asked again once the eye has moved farther (MEASURED at the glacier,
/// 2026-12-05: kept by the tile's nearest distance, the far tiles within 4 km held 2.0 million trees, most of them the near
/// ring's or under their pixels — the frame 96 ms against the control's 68).
const FAR_EYE_SLACK_M: f64 = 500.0;

/// A tile's trees made: the job's generation, the tile, the inputs' fingerprint it was made on, its trees (`None`: an input
/// not here yet).
type Made = (u64, TileId, u64, Option<(Vec<Spot>, Rasters)>);

/// A tile's crown rasters ([`crown_raster`]): its crowns and its crowns' impostors.
type Rasters = std::sync::Arc<(Vec<[u8; 4]>, Vec<[u16; 4]>)>;

/// The trees' workers: the asked tiles and the made ones.
struct Workers {
    jobs: std::sync::Mutex<std::collections::VecDeque<Job>>,
    wake: std::sync::Condvar,
    made: std::sync::Mutex<Vec<Made>>,
}

/// The workers, started at the first ask.
fn workers() -> &'static Workers {
    static W: std::sync::OnceLock<&'static Workers> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let w: &'static Workers = Box::leak(Box::new(Workers {
            jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
            wake: std::sync::Condvar::new(),
            made: std::sync::Mutex::new(Vec::new()),
        }));
        for k in 0..tree_workers() {
            let spawned = std::thread::Builder::new()
                .name(format!("vd-trees-{k}"))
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
                        let (face, ti, tj) = job.tile;
                        let far = is_far(job.tile);
                        let face = face & !FAR_FLAG;
                        let side = tile_cells(job.tile);
                        let started = std::time::Instant::now();
                        FROM_RECORD.with(|m| m.set(false));
                        let trees = vd_seed::bend::Face::from_index(face).and_then(|f| {
                            let (i0, j0) = (ti * side, tj * side);
                            // ★ THE SHARD'S RECORD FIRST (rulings B386–B392): where the tile's standing plants came, they are
                            // drawn; the client places them itself only where none has come.
                            record_trees(
                                job.realm,
                                (&job.body, &job.cache, job.words),
                                f,
                                (i0, i0 + side, j0, j0 + side),
                                job.shrubs,
                            )
                            .or_else(|| {
                                rect_trees(
                                    job.realm,
                                    (&job.body, &job.cache, job.words),
                                    f,
                                    (i0, i0 + side, j0, j0 + side),
                                    &mut std::collections::BTreeMap::new(),
                                    (false, job.shrubs),
                                )
                            })
                        });
                        // (A far tile keeps its crowns' raster alone, [`far_raster`].)
                        // ★ B360's probe (`VD_DEBUG_FAR_CANOPY=1`): a far tile's canopy read both ways at the same places
                        // with one field — the trees' point read and the ground's texel (near and far spans).
                        if std::env::var("VD_DEBUG_FAR_CANOPY").is_ok_and(|v| v.trim() == "1") {
                            probe_far_canopy(&job, face, (ti, tj), side);
                        }
                        let made = trees.map(|t| {
                            let rasters = vd_seed::bend::Face::from_index(face).map_or_else(
                                || (Vec::new(), Vec::new()),
                                |f| {
                                    if far {
                                        // (The law's own mean share over the tile's points rides the blue byte: the
                                        // very trees' cover against it is the term's fold, [`far_fold`].)
                                        let law =
                                            (LAST_MEAN_C.with(std::cell::Cell::get).clamp(0.0, 1.0)
                                                * 255.0)
                                                .round()
                                                as u8;
                                        // (★ B363: beside the raster, its bytes all the crowns' own.)
                                        let r = far_raster(&t, (f, ti, tj), &job.body);
                                        (r, vec![[u16::from(law), 0, 0, 0]])
                                    } else if oct_on() {
                                        // (★ With the far pictures no crown sphere is drawn: no near raster.)
                                        (Vec::new(), Vec::new())
                                    } else {
                                        // (★ B321: the shrubs are no pattern's crowns — the ground's term carries them.)
                                        let crowns: Vec<Spot> = t
                                            .iter()
                                            .filter(|s| !is_shrub(s.species))
                                            .cloned()
                                            .collect();
                                        crown_raster(&crowns, (f, ti, tj), &job.body)
                                    }
                                },
                            );
                            // ★ (A far tile's trees with the far pictures: those standing over their least pixels from the tile's
                            // nearest distance, the shrubs none.)
                            let kept = if !far {
                                t
                            } else if oct_far() && job.near_m <= OCT_FAR_M {
                                // (Each tree by its own distance from the asking eye, with the slack either way: past the near
                                // ring's band's start, within the far pictures' reach, over the least pixels from nearer.)
                                let open = vd_seed::bend::Face::from_index(face)
                                    .map(|f| crowns_seen(&t, (f, ti, tj), &job.body))
                                    .unwrap_or_default();
                                t.into_iter()
                                    .zip(open)
                                    .filter(|(_, seen)| *seen)
                                    .map(|(s, _)| s)
                                    .filter(|s| {
                                        let d = (s.pos - job.eye).length();
                                        !is_shrub(s.species)
                                            && d + FAR_EYE_SLACK_M >= OCT_FADE_FROM * OCT_NEAR_M
                                            && d - FAR_EYE_SLACK_M <= OCT_FAR_M
                                            && s.height_m * SHRUB_PX_PER_H_OVER_D
                                                / (d - FAR_EYE_SLACK_M).max(1.0)
                                                >= OCT_LEAST_PX
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            (kept, std::sync::Arc::new(rasters))
                        });
                        // (A reading: the raster's crown cover against the law's mean canopy share over the tile's points.)
                        let cover = made.as_ref().map_or(f64::NAN, |m| {
                            m.1.0.iter().filter(|t| t[0] >= 128).count() as f64
                                / m.1.0.len().max(1) as f64
                        });
                        tracing::info!(
                            tile = ?job.tile,
                            trees = made.as_ref().map_or(0, |m| m.0.len()),
                            ms = started.elapsed().as_millis() as u64,
                            record = FROM_RECORD.with(std::cell::Cell::get),
                            raster_cover = cover,
                            law_c = LAST_MEAN_C.with(std::cell::Cell::get),
                            setup_ms = LAST_STAGES.with(std::cell::Cell::get).0 / 1_000_000,
                            place_ms = LAST_STAGES.with(std::cell::Cell::get).1 / 1_000_000,
                            spots_ms = LAST_STAGES.with(std::cell::Cell::get).2 / 1_000_000,
                            shares_ms = LAST_SPLIT.with(std::cell::Cell::get).0 / 1_000_000,
                            stands_ms = LAST_SPLIT.with(std::cell::Cell::get).1 / 1_000_000,
                            share_calls = LAST_SPLIT.with(std::cell::Cell::get).2,
                            "T1b: a tile's trees made"
                        );
                        w.made
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push((job.generation, job.tile, job.sig, made));
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "T1b: a trees' worker did not start");
            }
        }
        w
    })
}

/// ★ A TILE'S INPUTS' FINGERPRINT: the ground's digest, whether the climate record is here and how many late ones landed, and
/// which 16 m and 128 m tiles are held round the tile's centre `d` (the 3 × 3 the run-on's halo and the drawn ground read) — a
/// finer tile's arrival there changes it, and the tile's trees are made again.
pub(crate) fn tile_sig(cache: &vd_client::artifact_book::ArtifactCache, d: DVec3) -> u64 {
    let mut h =
        cache.head.digest[0] ^ u64::from(cache.wind().is_some()) ^ (u64::from(cache.late) << 32);
    let d = d.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    for (k, book) in [cache.finer(), cache.fine()].into_iter().enumerate() {
        let Some(book) = book else {
            continue;
        };
        let n = i64::from(book.edge_cells());
        let side = book.side() as i64;
        let at = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * n as f64).floor() as i64;
        let (tx, ty) = (at(t).div_euclid(side), at(s).div_euclid(side));
        let mut b = 0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = ((tx + dx) * side + side / 2, (ty + dy) * side + side / 2);
                if x >= 0 && y >= 0 && x < n && y < n && book.sample0(face, x, y).is_some() {
                    h ^= 1 << (1 + b + 9 * k);
                }
                b += 1;
            }
        }
    }
    h
}

/// One tile held: its trees, each one's drawn variant and scale, its anchor and frame, its trees' levels and its batches.
struct TileState {
    trees: Vec<Spot>,
    /// Each tree's variant, its height's scale, its crown's width over that and its foliage's inner copy ([`variant_of`]).
    drawn: Vec<Option<(usize, f32, f32, f32)>>,
    sig: u64,
    anchor: DVec3,
    frame: u64,
    /// Each tree's level of detail as last grouped (`u8::MAX`: not drawn).
    lods: Vec<u8>,
    grouped_at: Option<DVec3>,
    batches: Vec<Entity>,
    /// ★ Its crowns' raster (T2f), uploaded to its ring slot when made.
    raster: Option<Rasters>,
    /// Its tallest living tree's top (m): the pattern's march toward the star climbs past the ring's tallest.
    top_m: f64,
    /// ★ Its lowest living crown's base (m: its opaque equivalent's, [`crown_raster`]'s sphere): the march starts there.
    base_m: f64,
    /// ★ Whether its trees were let go (made past the meshes' reach: its crowns' rasters alone kept — a tile's trees are
    /// ~300 KB, a 24-tile ring's ~170 MB); asked again when the meshes' reach comes near it.
    lean: bool,
    /// ★ The wind at its crowns' tops and the season's step it was read at ([`crown_wind`]; T3).
    wind: Option<(Option<i64>, bevy::math::Vec4)>,
    /// ★ The eye it was asked at: a far tile keeps the trees its pictures can draw from near there, and is asked again once the
    /// eye has moved [`FAR_EYE_SLACK_M`].
    asked_eye: DVec3,
    /// ★ A far tile's chunks in the far store and its trees by variant ([`FarStore`]).
    far_chunks: Vec<u32>,
    far_counts: Vec<(usize, u32)>,
    /// ★ THE RAMP'S CLOCK WHEN IT WAS FIRST MADE (2026-12-12, [`tile_fade`]): its trees and its place in the ground's crown table
    /// fade in from it; a tile made again keeps its first.
    shown_at: Option<u32>,
}

/// The trees' tiles of one realm.
#[derive(Default)]
pub(crate) struct Tiled {
    realm: Option<RealmId>,
    generation: u64,
    tiles: std::collections::BTreeMap<TileId, TileState>,
    /// The tiles asked and the fingerprint asked on.
    asked: std::collections::BTreeMap<TileId, u64>,
    /// The tiles whose inputs were not here, and the frame to ask again.
    retry: std::collections::BTreeMap<TileId, u64>,
    /// Each mesh's reach from its origin (the batches' bounds).
    reach: std::collections::BTreeMap<bevy::asset::AssetId<Mesh>, f32>,
    frames: u64,
    /// ★ The far tiles held and the fingerprint each was made on (their rasters in the far ring, [`far_raster`]).
    far: std::collections::BTreeMap<TileId, u64>,
    /// ★ Each held far tile's very trees' mean cover and the law's mean share over its points ([`far_fold`]).
    far_fold: std::collections::BTreeMap<TileId, (f64, f64)>,
    /// ★ The far trees on the GPU ([`FarStore`]).
    far_store: FarStore,
}

/// ★ THE FAR TREES' STORE ON THE GPU (B360, `crate::far_trees`): the far frame's anchor (the body's frame, the eye when the first
/// far tile came), the chunks free and the next new one, each variant's trees held and its draw (one batch a variant, drawn by
/// the cull's count).
#[derive(Default)]
pub(crate) struct FarStore {
    anchor: Option<DVec3>,
    free: Vec<u32>,
    next: u32,
    counts: Vec<u32>,
    draws: Vec<Option<Entity>>,
}

impl FarStore {
    /// A far tile's trees written into new chunks (each its foot from the anchor, its variant's picture's facts): the chunks
    /// and the trees by variant.
    fn put(
        &mut self,
        trees: &[Spot],
        anchor: DVec3,
        variants: &[Variant],
        uploads: &mut crate::far_trees::FarUploads,
    ) -> (Vec<u32>, Vec<(usize, u32)>) {
        let mut words: Vec<u32> = Vec::with_capacity(trees.len() * crate::far_trees::TREE_WORDS);
        let mut counts: std::collections::BTreeMap<usize, u32> = std::collections::BTreeMap::new();
        for t in trees {
            let Some((k, scale, stretch, _)) = variant_of(variants, t) else {
                continue;
            };
            if variants[k].oct.is_none() || k >= crate::far_trees::MAX_VARIANTS {
                continue;
            }
            words.extend(crate::far_trees::tree_words(
                (t.pos - anchor).as_vec3(),
                scale,
                t.turn.as_quat(),
                (stretch, t.height_m as f32),
                (k as u16, keep_draw(t.pos)),
            ));
            *counts.entry(k).or_default() += 1;
        }
        let per = crate::far_trees::CHUNK_TREES as usize * crate::far_trees::TREE_WORDS;
        let mut chunks = Vec::new();
        for part in words.chunks(per) {
            let chunk = self.free.pop().unwrap_or_else(|| {
                self.next += 1;
                self.next - 1
            });
            if chunk >= crate::far_trees::MAX_CHUNKS {
                tracing::warn!("the far trees' store is full");
                break;
            }
            // (A chunk's tail past its trees is cleared: a reused chunk's old trees there would draw.)
            let mut data = part.to_vec();
            data.resize(per, 0);
            uploads.writes.push((chunk, data.into()));
            chunks.push(chunk);
        }
        if self.counts.len() < variants.len() {
            self.counts.resize(variants.len(), 0);
        }
        for (&k, &n) in &counts {
            self.counts[k] += n;
        }
        (chunks, counts.into_iter().collect())
    }

    /// A far tile's chunks given back (cleared on the GPU) and its trees off its variants' counts.
    fn free(
        &mut self,
        chunks: &[u32],
        counts: &[(usize, u32)],
        uploads: &mut crate::far_trees::FarUploads,
    ) {
        for &c in chunks {
            uploads.clears.push(c);
            self.free.push(c);
        }
        for &(k, n) in counts {
            if let Some(c) = self.counts.get_mut(k) {
                *c = c.saturating_sub(n);
            }
        }
    }

    /// The frame's far state: the far frame against the eye, each variant's list (its start aligned, its room its trees held)
    /// and its picture's facts, and one draw a variant holding trees (spawned once, its frame placed every frame).
    fn frame(
        &mut self,
        variants: &[Variant],
        (centre, facing): (DVec3, DQuat),
        uploads: &mut crate::far_trees::FarUploads,
        commands: &mut Commands,
    ) {
        let Some(anchor) = self.anchor else {
            return;
        };
        let o = centre + facing * anchor;
        let origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
        uploads.frame = Some((origin, facing.as_quat()));
        uploads.chunks = self.next;
        uploads.variants.clear();
        let mut base = 0u32;
        if self.draws.len() < variants.len() {
            self.draws.resize(variants.len(), None);
        }
        for (k, v) in variants
            .iter()
            .enumerate()
            .take(crate::far_trees::MAX_VARIANTS)
        {
            let cap = self.counts.get(k).copied().unwrap_or(0);
            let part = v
                .oct
                .and_then(|(o, _)| v.parts.get(o).and_then(Option::as_ref)?.first().cloned());
            uploads.variants.push(crate::far_trees::FarVariant {
                centre: v.oct_sphere.map_or([0.0; 3], |s| [s[0], s[1], s[2]]),
                radius: v.oct_sphere.map_or(0.0, |s| s[3]),
                frames: v.oct.map_or(0.0, |(_, f)| f as f32),
                base,
                cap,
                mesh: part.as_ref().map(|(m, _)| m.id()),
                extent: v.oct_extent.unwrap_or([0.0; 2]),
            });
            base += cap.div_ceil(crate::far_trees::LIST_ALIGN) * crate::far_trees::LIST_ALIGN;
            // The variant's one draw while it holds trees.
            match (cap > 0 && !tree_term_only(), self.draws[k], &part) {
                (true, None, Some((mesh, material))) => {
                    let look = v.oct_look.clone();
                    if let Some((albedo, nd)) = look {
                        let e = commands
                            .spawn(crate::tree_pass::TreeBatch {
                                mesh: mesh.clone(),
                                look: crate::tree_pass::TreeLook {
                                    base: albedo,
                                    normal: Some(nd),
                                    orm: None,
                                    cutout: true,
                                    double_sided: true,
                                    grass: false,
                                    rock: false,
                                    passes_light: false,
                                    impostor: true,
                                    far: true,
                                    gpu: Some(k as u32),
                                },
                                instances: Vec::new().into(),
                                origin,
                                facing: facing.as_quat(),
                                frame: FAR_GPU_FRAME,
                                bounds: (Vec3::splat(-1.0e7), Vec3::splat(1.0e7)),
                                up: Vec3::Y,
                                wind: bevy::prelude::Vec4::ZERO,
                                season: bevy::math::Vec2::ZERO,
                                gust: [bevy::prelude::Vec4::ZERO; 4],
                                reach_m: 0.0,
                                size_max_m: 0.0,
                                own: v.own_shade.clone(),
                                // (The far trees on the GPU: one draw for every far tile, no tile's fade.)
                                fade: 1.0,
                            })
                            .id();
                        self.draws[k] = Some(e);
                    }
                    let _ = material;
                }
                (false, Some(e), _) => {
                    commands.entity(e).despawn();
                    self.draws[k] = None;
                }
                _ => {}
            }
        }
    }
}

/// The far trees' draws' frame (one far frame for every far tree).
const FAR_GPU_FRAME: u64 = u64::MAX - 7;

/// ★ The far cull's bands (`crate::far_trees`): the near band's start and end, the far fade's start and end (metres), the
/// pixels per height over distance and the least pixels.
pub(crate) fn far_bands() -> (f32, f32, f32, f32, f32, f32) {
    (
        (OCT_FADE_FROM * OCT_NEAR_M) as f32,
        OCT_NEAR_M as f32,
        (OCT_FAR_FADE_FROM * OCT_FAR_M) as f32,
        OCT_FAR_M as f32,
        SHRUB_PX_PER_H_OVER_D as f32,
        OCT_LEAST_PX as f32,
    )
}

/// ★ A TREE'S MESH: its variant as the workers chose it ([`choose`], [`Spot::choice`]) found among the loaded variants by name,
/// its height's scale against that variant's own mesh, its crown's stretch and its foliage's inner copy (`None`: a kind the
/// packs lack — a named gap — or a variant not loaded).
fn variant_of(variants: &[Variant], t: &Spot) -> Option<(usize, f32, f32, f32)> {
    let (i, stretch, inner) = t.choice?;
    let name = &variant_table().get(usize::from(i))?.name;
    let k = variants.iter().position(|v| v.name == *name)?;
    let scale = (t.height_m / variants[k].height_m.unwrap_or(t.height_m)) as f32;
    Some((k, scale, stretch, inner))
}

/// A tree's level of detail by its distance from the eye (`u8::MAX`: past the reach, or in the capture's clearing): by its
/// variant's own switch points where the pack gives them — the first level whose screen height the tree's still meets,
/// `size · scale · bias / (2·d·tan(fov/2))` at the reference view's field — the last mesh level past them (the pack's
/// crossed card refused, V10: the far handover is T2's); else by the try's distances.
fn lod_of(
    pos: DVec3,
    eye: DVec3,
    variant: &Variant,
    (scale, canopy): (f32, f64),
    shrub_h: Option<f64>,
) -> u8 {
    let levels = variant.levels.len();
    let distance = (pos - eye).length();
    if (pos - eye.normalize() * pos.length()).length() < clear_m() {
        return u8::MAX;
    }
    let tan = (vd_core::geometry::REFERENCE_VIEW_FOV_Y_RAD * 0.5).tan();
    // ★ WITH THE FAR PICTURES (2026-12-05, [`oct_on`]): a tree is its mesh while its own draw stands under the meshes' band's
    // weight, its picture past it, and nothing past the far band (the ground's term draws what that band drops); a shrub its mesh
    // to its [`SHRUB_MESH_PX`], its picture to its three pixels. Without the term, every tree to the far reach.
    if let Some((oct, _)) = variant.oct.filter(|_| oct_on()) {
        let draw = (f64::from(keep_draw(pos)) + 0.5) / 64.0;
        let term = crown_words()[0].z > 0.5;
        let (far, mesh) = match shrub_h {
            Some(h) => (shrub_keep(distance, h), shrub_mesh_keep(distance, h)),
            None => (oct_keep(distance), keep_weight(distance)),
        };
        if (term && draw >= far) || (!term && far <= 0.0) {
            return u8::MAX;
        }
        if let Some((size, _)) = &variant.switch
            && size * f64::from(scale) / (2.0 * distance.max(0.1) * tan)
                < LEAST_TREE_PX / vd_core::geometry::REFERENCE_VIEW_ROWS_PX
        {
            return u8::MAX;
        }
        if draw >= mesh {
            return oct as u8;
        }
    } else {
        let alone = isolated_share(canopy) * pattern_fade(distance);
        if shrub_h.is_none() && distance > reach_m() && alone <= 0.0 {
            return u8::MAX;
        }
        if let Some(lod) = handed_over(pos, distance, variant, (scale, canopy), shrub_h, tan) {
            return lod;
        }
    }
    let lod = forced_lod().unwrap_or_else(|| match &variant.switch {
        Some((size, heights)) => {
            let h = size * f64::from(scale) * lod_bias() / (2.0 * distance.max(0.1) * tan);
            heights
                .iter()
                .position(|&t| h >= t)
                .unwrap_or(heights.len())
        }
        None => LOD_TO_M
            .iter()
            .position(|&to| distance < to)
            .unwrap_or(LOD_TO_M.len()),
    });
    lod.min(levels.saturating_sub(1)) as u8
}

/// The meshes' handover without the far pictures (`VD_TREE_OCT=0`, today's): `Some(u8::MAX)` where the tree is not drawn.
fn handed_over(
    pos: DVec3,
    distance: f64,
    variant: &Variant,
    (scale, canopy): (f32, f64),
    shrub_h: Option<f64>,
    tan: f64,
) -> Option<u8> {
    let alone = isolated_share(canopy) * pattern_fade(distance);
    // ★ THE HANDOVER (T2d; B309): past the band's start a tree is drawn while its own draw stands under the share kept there —
    // the near band's, or ★ its stand's share of crowns STANDING ALONE out to the pattern's reach ([`stands_alone`]); the
    // ground's canopy term and the law's crown pattern draw the rest (only with the crowns' table held; without it every tree
    // to the reach).
    let draw = (f64::from(keep_draw(pos)) + 0.5) / 64.0;
    if let Some(h) = shrub_h {
        // ★ B321: a shrub by its own band (no tree's reach, no standing alone).
        if crown_words()[0].z > 0.5 && draw >= shrub_keep(distance, h) {
            return Some(u8::MAX);
        }
    } else if crown_words()[0].z > 0.5 && draw >= keep_weight(distance).max(alone) {
        return Some(u8::MAX);
    }
    // ★ A TREE UNDER THREE PIXELS of the reference view is the canopy term's (B309: a standing-alone tree drawn to the pattern's
    // reach, its mesh past its last few pixels is cost alone — MEASURED: 3 px against 1.5 px the same picture, 4 ms less).
    if let Some((size, _)) = &variant.switch
        && size * f64::from(scale) / (2.0 * distance.max(0.1) * tan)
            < LEAST_TREE_PX / vd_core::geometry::REFERENCE_VIEW_ROWS_PX
    {
        return Some(u8::MAX);
    }
    None
}

/// ★ THE CROWNS SEEN FROM AFAR (B360's far tiles): a tree whose stem stands under a taller crown — the tallest top over its own
/// 2 m cell more than a tenth over its own — is hidden from every far view (the far band's eye looks down at under ~30°); the
/// rest are kept. One flag a tree, in order.
fn crowns_seen(
    trees: &[Spot],
    (face, ti, tj): (vd_seed::bend::Face, i32, i32),
    body: &vd_terrain::BodyDefinition,
) -> Vec<bool> {
    let side = FAR_TILE_CELLS as usize;
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let cell_m = tree_cell_m(body);
    let (u0, v0) = (
        f64::from(ti * FAR_TILE_CELLS),
        f64::from(tj * FAR_TILE_CELLS),
    );
    let place = |t: &Spot| {
        let d = t.pos.normalize().to_array();
        (vd_seed::bend::face_of(d) == face).then(|| {
            let (a, b) = vd_seed::bend::face_coords(face, d);
            (
                (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l - u0,
                (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l - v0,
            )
        })
    };
    let mut top = vec![0.0f32; side * side];
    for t in trees.iter().filter(|t| !t.dead) {
        let Some((u, v)) = place(t) else { continue };
        let r_c = (t.crown_m / 2.0).max(0.5) / cell_m;
        for y in ((v - r_c).floor() as i64).max(0)..((v + r_c).ceil() as i64).min(side as i64) {
            for x in ((u - r_c).floor() as i64).max(0)..((u + r_c).ceil() as i64).min(side as i64) {
                if (x as f64 + 0.5 - u).hypot(y as f64 + 0.5 - v) <= r_c {
                    let k = y as usize * side + x as usize;
                    top[k] = top[k].max(t.height_m as f32);
                }
            }
        }
    }
    trees
        .iter()
        .map(|t| {
            place(t).is_none_or(|(u, v)| {
                let (x, y) = (u.floor() as i64, v.floor() as i64);
                x < 0
                    || y < 0
                    || x >= side as i64
                    || y >= side as i64
                    || f64::from(top[y as usize * side + x as usize]) <= 1.1 * t.height_m
            })
        })
        .collect()
}

/// ★ THE SEASON AS THE GRASS READS IT (B315): the record's seasons `n` and the place among their centres (`season_step`'s steps
/// over [`vd_client::season::SEASON_STEPS`], wrapped into `[0, n)`), as `(place, n)`; `None` before a record or a step.
pub(crate) fn season_place(
    cache: &vd_client::artifact_book::ArtifactCache,
    step: Option<i64>,
) -> Option<(f32, f32)> {
    let n = cache.wind()?.seasons;
    // (A bench's hold, `VD_GRASS_SEASON=<place among the seasons>`: the grass at that season whatever the sky's — two pictures
    // of one place in two seasons; never a default.)
    static HELD: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let held = *HELD.get_or_init(|| {
        std::env::var("VD_GRASS_SEASON")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|v: &f64| v.is_finite())
    });
    let step = match held {
        Some(p) => Some((p * vd_client::season::SEASON_STEPS) as i64),
        None => step,
    }?;
    (n > 0).then(|| {
        let place = (step as f64 / vd_client::season::SEASON_STEPS).rem_euclid(f64::from(n));
        (place as f32, f32::from(n as u16))
    })
}

/// The season's word in the crowns' table (its seasons × 1000 plus the place; nought: no season).
fn season_word(cache: &vd_client::artifact_book::ArtifactCache, step: Option<i64>) -> f32 {
    season_place(cache, step).map_or(0.0, |(p, n)| n * 1000.0 + p)
}

/// The body's air at its surface for the sway: its density (kg/m³) and the season's step its wind is read at.
type TheAir = (f64, Option<i64>);

/// ★ THE TILED TREES (T1b): ask the workers for the tiles round the eye, take what they made, regroup the tiles whose trees
/// changed their level, place every tile's frame against the eye.
#[allow(clippy::too_many_arguments)] // the frame's inputs, each a different store of the client
fn tiled_trees(
    (realm, body, cache, words, (rho, season)): (
        RealmId,
        &std::sync::Arc<vd_terrain::BodyDefinition>,
        &std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
        vd_terrain::substance::SubstanceWords,
        TheAir,
    ),
    (centre, facing, eye): (DVec3, DQuat, DVec3),
    (meshes, materials): (&Assets<Mesh>, &Assets<StandardMaterial>),
    state: &mut TreeState,
    commands: &mut Commands,
    batches: &mut Query<&mut crate::tree_pass::TreeBatch>,
    (uploads, far): (&mut CrownUploads, &mut crate::far_trees::FarUploads),
    now: u32,
) {
    let w = workers();
    // (Last frame's rasters and far chunks were extracted at its end.)
    uploads.pending.clear();
    uploads.far_pending.clear();
    far.writes.clear();
    far.clears.clear();
    let TreeState {
        variants, tiled, ..
    } = state;
    if tiled.realm != Some(realm) {
        for (_, t) in std::mem::take(&mut tiled.tiles) {
            for e in t.batches {
                commands.entity(e).despawn();
            }
        }
        tiled.asked.clear();
        tiled.retry.clear();
        tiled.realm = Some(realm);
        tiled.generation += 1;
        w.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
    tiled.frames += 1;
    let generation = tiled.generation;
    // The tiles round the eye within the reach, nearest first.
    let (face, ci, cj, n_l) = tree_cell(body, eye);
    let cell_m = tree_cell_m(body);
    // (The tiles out to the crowns' pattern's reach: the meshes' own within the trees' reach, the crowns' rasters past it.)
    let pattern = PATTERN_REACH_M.max(reach_m());
    let r = (pattern / cell_m).ceil() as i32;
    let fi = face.index();
    let mut wanted: Vec<(f64, TileId)> = Vec::new();
    // (Each wanted tile's nearest distance from the eye, metres.)
    let mut near_of: std::collections::BTreeMap<TileId, f64> = std::collections::BTreeMap::new();
    for tj in (cj - r).div_euclid(TREE_TILE_CELLS)..=(cj + r).div_euclid(TREE_TILE_CELLS) {
        for ti in (ci - r).div_euclid(TREE_TILE_CELLS)..=(ci + r).div_euclid(TREE_TILE_CELLS) {
            let (i0, j0) = (ti * TREE_TILE_CELLS, tj * TREE_TILE_CELLS);
            let dx = (i0 - ci).max(ci - (i0 + TREE_TILE_CELLS)).max(0);
            let dy = (j0 - cj).max(cj - (j0 + TREE_TILE_CELLS)).max(0);
            let near = f64::from(dx).hypot(f64::from(dy)) * cell_m;
            if near <= pattern {
                wanted.push((near, (fi, ti, tj)));
                near_of.insert((fi, ti, tj), near);
            }
        }
    }
    // ★ The far tiles past most of the pattern, to the far reach (B301 item 4), after every near one.
    let (fci, fcj) = (ci.div_euclid(FAR_TILE_CELLS), cj.div_euclid(FAR_TILE_CELLS));
    let fr = (FAR_REACH_M / cell_m / f64::from(FAR_TILE_CELLS)).ceil() as i32;
    if crown_words()[0].z > 0.5 {
        for tj in fcj - fr..=fcj + fr {
            for ti in fci - fr..=fci + fr {
                let (i0, j0) = (ti * FAR_TILE_CELLS, tj * FAR_TILE_CELLS);
                let dx = (i0 - ci).max(ci - (i0 + FAR_TILE_CELLS)).max(0);
                let dy = (j0 - cj).max(cj - (j0 + FAR_TILE_CELLS)).max(0);
                let near = f64::from(dx).hypot(f64::from(dy)) * cell_m;
                // (Every far tile within the reach, the eye's own too: the band where the pattern fades into the mean reads the
                // very trees' cover — MEASURED 2026-11-27 from 1 km: without the near far tiles a dark ring stood there.)
                if near <= FAR_REACH_M {
                    wanted.push((pattern + near, (fi | FAR_FLAG, ti, tj)));
                    near_of.insert((fi | FAR_FLAG, ti, tj), near);
                }
            }
        }
    }
    wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let keep: std::collections::BTreeSet<TileId> = wanted.iter().map(|w| w.1).collect();
    // Each near tile's nearest distance from the eye (its trees kept only within the meshes' reach, [`TileState::lean`]).
    let distance: std::collections::BTreeMap<TileId, f64> = wanted
        .iter()
        .filter(|w| !is_far(w.1))
        .map(|w| (w.1, w.0))
        .collect();
    // A tile's centre direction (its fingerprint's place).
    let centre_dir = |tile: TileId| {
        let (_, ti, tj) = tile;
        let side = tile_cells(tile);
        let at =
            |k: i32| (f64::from(k * side) + f64::from(side) / 2.0) / f64::from(n_l) * 2.0 - 1.0;
        DVec3::from_array(vd_seed::bend::direction(face, at(ti), at(tj)))
    };
    // What the workers made.
    let made: Vec<Made> = std::mem::take(
        &mut *w
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (g, tile, sig, trees) in made {
        if g != generation || tiled.asked.get(&tile) != Some(&sig) {
            continue;
        }
        tiled.asked.remove(&tile);
        let Some((trees, raster)) = trees else {
            tiled.retry.insert(tile, tiled.frames + TILE_RETRY_FRAMES);
            continue;
        };
        if is_far(tile) {
            if keep.contains(&tile) && !raster.0.is_empty() {
                uploads
                    .far_pending
                    .push((far_slot(tile), std::sync::Arc::clone(&raster)));
                tiled.far.insert(tile, sig);
                let level0 = &raster.0[..raster.0.len().min((FAR_TEXELS * FAR_TEXELS) as usize)];
                let n = level0.len().max(1) as f64;
                let cover = level0.iter().map(|t| f64::from(t[0])).sum::<f64>() / (255.0 * n);
                let law = raster.1.first().map_or(0.0, |t| f64::from(t[0]) / 255.0);
                tiled.far_fold.insert(tile, (cover, law));
            }
            // ★ (With the far tiles' pictures a far tile's visible trees are drawn as themselves: kept as a tile below.)
            if !(oct_far() && keep.contains(&tile)) {
                continue;
            }
        } else {
            if !raster.0.is_empty() {
                uploads
                    .pending
                    .push((crown_slot(tile), std::sync::Arc::clone(&raster)));
            }
            if !keep.contains(&tile) {
                continue;
            }
        }
        if is_far(tile) {
            // ★ (A far tile's trees into the far store's chunks on the GPU, its trees not kept — the cull chooses them.)
            let store = &mut tiled.far_store;
            let anchor = *store.anchor.get_or_insert(eye);
            let (chunks, counts) = store.put(&trees, anchor, variants, far);
            let (cover, law) = tiled.far_fold.get(&tile).copied().unwrap_or((-1.0, -1.0));
            tracing::info!(
                tile = ?tile,
                trees = trees.len(),
                chunks = chunks.len(),
                near_m = job_near_m(&distance, tile),
                cover,
                law,
                "B360: a far tile's pictures"
            );
            let old = tiled.tiles.insert(
                tile,
                TileState {
                    lods: Vec::new(),
                    trees: Vec::new(),
                    drawn: Vec::new(),
                    sig,
                    anchor,
                    frame: 0,
                    grouped_at: Some(eye),
                    batches: Vec::new(),
                    raster: None,
                    top_m: 0.0,
                    base_m: 0.0,
                    lean: true,
                    wind: None,
                    asked_eye: eye,
                    far_chunks: chunks,
                    far_counts: counts,
                    shown_at: None,
                },
            );
            if let Some(old) = old {
                tiled.far_store.free(&old.far_chunks, &old.far_counts, far);
            }
            continue;
        }
        let anchor = trees.first().map_or(DVec3::ZERO, |t| t.pos);
        let top_m = trees
            .iter()
            .filter(|t| !t.dead)
            .map(|t| t.height_m)
            .fold(0.0, f64::max);
        let base_m = trees
            .iter()
            .filter(|t| !t.dead)
            .map(|t| t.height_m - 2.0 * opaque_radius_m(t))
            .fold(f64::INFINITY, f64::min)
            .max(0.0);
        let lean = distance
            .get(&tile)
            .is_some_and(|&d| d > reach_m() + LEAN_MARGIN_M);
        // ★ (A lean tile keeps its standing-alone trees: drawn as themselves to the pattern's reach, a closed forest's few — B309:
        // keeping every tree to the pattern's reach held 1.96 million at the conifer edge.)
        let trees = if lean && oct_on() {
            // ★ (With the far pictures every tree within their reach is drawn: a lean tile keeps them all.)
            if distance
                .get(&tile)
                .is_some_and(|&d| d <= oct_reach_m() + LEAN_MARGIN_M)
            {
                trees
            } else {
                Vec::new()
            }
        } else if lean {
            if distance
                .get(&tile)
                .is_some_and(|&d| d <= PATTERN_REACH_M + LEAN_MARGIN_M)
            {
                trees
                    .into_iter()
                    .filter(|t| stands_alone(t) && !is_shrub(t.species))
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            trees
        };
        let drawn = trees.iter().map(|t| variant_of(variants, t)).collect();
        // ★ A far tile's trees each by the near tile holding its place (drawn by the far tile only where no near tile is).
        let asked_eye = eye;
        let frame = (generation << 48)
            ^ (u64::from(tile.0) << 40)
            ^ ((tile.1 as u32 as u64) << 20)
            ^ (tile.2 as u32 as u64 & 0xF_FFFF);
        let shown_at = tiled.tiles.get(&tile).map_or(Some(now), |old| old.shown_at);
        let old = tiled.tiles.insert(
            tile,
            TileState {
                lods: Vec::new(),
                trees,
                drawn,
                sig,
                anchor,
                frame,
                grouped_at: None,
                batches: Vec::new(),
                raster: (!raster.0.is_empty()).then_some(raster),
                top_m,
                base_m,
                lean,
                wind: None,
                asked_eye,
                far_chunks: Vec::new(),
                far_counts: Vec::new(),
                shown_at,
            },
        );
        // The old batches stay until the new ones are made below (no frame without the tile's trees).
        if let (Some(old), Some(new)) = (old, tiled.tiles.get_mut(&tile)) {
            new.batches = old.batches;
        }
    }
    // Ask for the missing tiles, and again for a held tile whose inputs changed (read every [`TILE_CHECK_FRAMES`]).
    let check = tiled.frames.is_multiple_of(TILE_CHECK_FRAMES);
    let mut in_flight = tiled.asked.len();
    for &(_, tile) in &wanted {
        if in_flight >= tiles_in_flight() {
            break;
        }
        if tiled.asked.contains_key(&tile)
            || tiled.retry.get(&tile).is_some_and(|&at| at > tiled.frames)
        {
            continue;
        }
        // (A lean tile the meshes' reach comes near is asked again for its trees; ★ a far tile whose visible trees were chosen
        // from much farther away too.)
        let held = if is_far(tile) {
            let moved = oct_far()
                && near_of
                    .get(&tile)
                    .is_some_and(|&d| d <= OCT_FAR_M + FAR_EYE_SLACK_M)
                && tiled
                    .tiles
                    .get(&tile)
                    .is_some_and(|t| (t.asked_eye - eye).length() > FAR_EYE_SLACK_M);
            tiled.far.get(&tile).copied().filter(|_| !moved)
        } else {
            tiled
                .tiles
                .get(&tile)
                .filter(|t| {
                    !(t.lean
                        && distance
                            .get(&tile)
                            .is_some_and(|&d| d <= reach_m() + LEAN_MARGIN_M / 2.0))
                })
                .map(|t| t.sig)
        };
        let check = check || (!is_far(tile) && held.is_none() && tiled.tiles.contains_key(&tile));
        if held.is_some() && !check {
            continue;
        }
        let sig = tile_sig(cache, centre_dir(tile));
        if held == Some(sig) {
            continue;
        }
        tiled.retry.remove(&tile);
        tiled.asked.insert(tile, sig);
        in_flight += 1;
        w.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Job {
                generation,
                realm,
                body: std::sync::Arc::clone(body),
                cache: std::sync::Arc::clone(cache),
                words,
                tile,
                sig,
                near_m: near_of.get(&tile).copied().unwrap_or(0.0),
                eye,
                // ★ (With the far pictures the shrubs reach their three pixels: a 4 m shrub's ~1.2 km.)
                shrubs: !is_far(tile)
                    && distance.get(&tile).is_some_and(|&d| {
                        d <= if oct_on() {
                            (SHRUB_PX_PER_H_OVER_D * SHRUB_TALLEST_M / LEAST_TREE_PX).max(reach_m())
                        } else {
                            reach_m()
                        } + LEAN_MARGIN_M
                    }),
            });
        w.wake.notify_one();
    }
    // Tiles past the reach leave.
    tiled.far.retain(|t, _| keep.contains(t));
    tiled.far_fold.retain(|t, _| keep.contains(t));
    let gone: Vec<TileId> = tiled
        .tiles
        .keys()
        .filter(|t| !keep.contains(t))
        .copied()
        .collect();
    for t in gone {
        if let Some(t) = tiled.tiles.remove(&t) {
            for e in t.batches {
                commands.entity(e).despawn();
            }
            tiled.far_store.free(&t.far_chunks, &t.far_counts, far);
        }
    }
    // ★ The far store's frame, variants and draws this frame (each draw's frame the far frame).
    tiled
        .far_store
        .frame(variants, (centre, facing), far, commands);
    if let Some((origin, q)) = far.frame {
        for e in tiled.far_store.draws.iter().flatten() {
            if let Ok(mut b) = batches.get_mut(*e) {
                b.origin = origin;
                b.facing = q;
            }
        }
    }
    // Regroup a tile made anew, or one whose trees changed their level since the eye's last read of it.
    let Tiled { tiles, reach, .. } = tiled;
    for (id, tile) in tiles.iter_mut() {
        // ★ (A far tile's batches stand as made: the vertex stage chooses its trees.)
        if is_far(*id)
            || tile
                .grouped_at
                .is_some_and(|at| (at - eye).length() < REGROUP_M)
        {
            continue;
        }
        let lods: Vec<u8> = tile
            .trees
            .iter()
            .zip(&tile.drawn)
            .map(|(t, d)| match d {
                Some((k, scale, _, _)) => lod_of(
                    t.pos,
                    eye,
                    &variants[*k],
                    (*scale, t.canopy),
                    is_shrub(t.species).then_some(t.height_m),
                ),
                None => u8::MAX,
            })
            .collect();
        let fresh = tile.grouped_at.is_none();
        tile.grouped_at = Some(eye);
        if !fresh && lods == tile.lods {
            continue;
        }
        tile.lods = lods;
        for e in tile.batches.drain(..) {
            commands.entity(e).despawn();
        }
        // (sub-tile, variant, level, part) → its trees, the feet against the tile's anchor.
        let mut groups: std::collections::BTreeMap<
            ([i32; 3], usize, usize, usize),
            Vec<crate::tree_pass::TreeInstance>,
        > = std::collections::BTreeMap::new();
        for ((t, d), &lod) in tile.trees.iter().zip(&tile.drawn).zip(&tile.lods) {
            let (Some((k, scale, stretch, inner)), true) = (d, lod != u8::MAX) else {
                continue;
            };
            let lod = usize::from(lod);
            let foot = (t.pos - tile.anchor).as_vec3();
            let turn = t.turn.as_quat();
            // ★ A FAR TREE IN ITS TILE'S ONE BATCH (B309: the standing-alone trees to the pattern's reach made 33 442 batches for
            // 28 770 trees, the CPU's frame 234 ms): past `FAR_BATCH_M` the views' culling gains nothing from the sub-tiles.
            let sub = if (t.pos - eye).length() > FAR_BATCH_M {
                [i32::MAX; 3]
            } else {
                (foot / TILE_M[lod.min(TILE_M.len() - 1)])
                    .floor()
                    .as_ivec3()
                    .to_array()
            };
            for i in 0..variants[*k].parts[lod].as_ref().map_or(0, Vec::len) {
                groups
                    .entry((sub, *k, lod, i))
                    .or_default()
                    .push(crate::tree_pass::TreeInstance {
                        foot_scale: [foot.x, foot.y, foot.z, *scale],
                        turn: [turn.x, turn.y, turn.z, turn.w],
                        // (A far picture's frames a side in `stretch.w`.)
                        stretch: [
                            *stretch,
                            *inner,
                            (t.crown_m / 2.0) as f32,
                            variants[*k]
                                .oct
                                .filter(|(o, _)| *o == lod)
                                .map_or(0.0, |(_, f)| f as f32),
                        ],
                        sway: sway_of(t, rho),
                    });
            }
        }
        for ((_, k, lod, i), instances) in groups {
            // (The bench's `VD_TREE_TERM_ONLY=1`: no tree drawn near either — the measurement's band lies past the shrubs' meshes.)
            if tree_term_only() {
                continue;
            }
            let Some((mesh, material)) = variants[k].parts[lod]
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
            let impostor = variants[k].oct.is_some_and(|(o, _)| o == lod);
            let cutout = matches!(m.alpha_mode, AlphaMode::Mask(_));
            let look = crate::tree_pass::TreeLook {
                base,
                normal: m.normal_map_texture.clone(),
                orm: m.metallic_roughness_texture.clone(),
                cutout,
                double_sided: m.double_sided,
                grass: false,
                rock: false,
                // ★ (B368: a willow's leaves pass the light, its meshes' leaves only.)
                passes_light: cutout && !impostor && leaf_light_of(&variants[k].name).passes,
                impostor,
                far: false,
                gpu: None,
            };
            // ★ THE FOLIAGE'S INNER COPY ([`inner_scale`]): each tree whose crown the law asks denser draws its leaves or
            // needles a second time inside, turned by the golden angle about its stem, at its inner width. (Not a far picture's:
            // its bake is the mesh's own crown.)
            let mut instances = instances;
            if look.cutout && !impostor {
                let golden =
                    bevy::math::Quat::from_rotation_y(std::f32::consts::PI * (3.0 - 5.0f32.sqrt()));
                let copies: Vec<_> = instances
                    .iter()
                    .filter(|t| t.stretch[1] > 0.05)
                    .map(|t| {
                        let q = bevy::math::Quat::from_array(t.turn) * golden;
                        crate::tree_pass::TreeInstance {
                            foot_scale: t.foot_scale,
                            turn: q.to_array(),
                            stretch: [
                                t.stretch[0] * t.stretch[1],
                                0.0,
                                t.stretch[2] * t.stretch[1],
                                0.0,
                            ],
                            // (The inner copy is the same tree's foliage: it sways with it.)
                            sway: t.sway,
                        }
                    })
                    .collect();
                instances.extend(copies);
            }
            // The bound: every foot ± the mesh's reach from its origin at the tree's scale.
            let r = *reach.entry(mesh.id()).or_insert_with(|| {
                match meshes
                    .get(&mesh)
                    .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
                {
                    Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p
                        .iter()
                        .map(|v| Vec3::from(*v).length())
                        .fold(0.0, f32::max),
                    _ => 40.0,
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
                    wind: tile_wind(tile, cache, season),
                    season: bevy::math::Vec2::ZERO,
                    gust: [bevy::prelude::Vec4::ZERO; 4],
                    reach_m: 0.0,
                    size_max_m: 0.0,
                    own: variants[k].own_shade.clone(),
                    fade: tile_fade(tile.shown_at, now),
                })
                .id();
            tile.batches.push(e);
        }
    }
    // Every tile's frame against the eye this frame (and its wind, read again when the season's step moves).
    for tile in tiles.values_mut() {
        let o = centre + facing * tile.anchor;
        let origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
        let up = (facing * tile.anchor.normalize()).as_vec3();
        let wind = tile_wind(tile, cache, season);
        let fade = tile_fade(tile.shown_at, now);
        for &e in &tile.batches {
            if let Ok(mut b) = batches.get_mut(e) {
                b.origin = origin;
                b.facing = facing.as_quat();
                b.up = up;
                b.wind = wind;
                b.fade = fade;
            }
        }
    }
    uploads.table = crown_table_bytes(
        body,
        (eye, facing),
        (&tiled.tiles, &mut tiled.far.keys()),
        far_fold(&tiled.far_fold),
        season_word(cache, season),
        now,
    );
    if tiled.frames.is_multiple_of(240) {
        tracing::info!(
            tiles = tiled.tiles.len(),
            wanted = wanted.len(),
            asked = tiled.asked.len(),
            trees = tiled.tiles.values().map(|t| t.trees.len()).sum::<usize>(),
            drawn = tiled
                .tiles
                .values()
                .map(|t| t.lods.iter().filter(|&&l| l != u8::MAX).count())
                .sum::<usize>(),
            batches = tiled.tiles.values().map(|t| t.batches.len()).sum::<usize>(),
            // ★ T4: the tiles' trees by kind (spruce, fir, pine, beech, holm oak, tropical evergreen, tropical pioneer).
            kinds = ?forest::SPECIES.map(|(k, _)| tiled
                .tiles
                .values()
                .map(|t| t.trees.iter().filter(|x| x.species == k).count())
                .sum::<usize>()),
            // ★ T3: the crowns' wind at the eye's nearest tile (m/s).
            wind_ms = tiled
                .tiles
                .values()
                .filter_map(|t| t.wind.map(|(_, w)| (t.anchor.distance(eye), w)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(f32::NAN, |(_, w)| w.truncate().length()),
            "T1b: the trees' tiles"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ The far pictures' bands are one curve on both sides (B360): the CPU's near band and the vertex stage's choice.
    #[test]
    fn the_far_pictures_bands_are_one_curve() {
        let pass = include_str!("tree_pass.wesl");
        let read = |name: &str| -> f64 {
            pass.lines()
                .find(|l| l.starts_with(&format!("const {name}: ")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').parse().ok())
                .unwrap_or(f64::NAN)
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1.0e-6;
        assert!(close(read("OCT_NEAR_FROM"), OCT_FADE_FROM * OCT_NEAR_M));
        assert!(close(read("OCT_NEAR_TO"), OCT_NEAR_M));
        assert!(close(read("OCT_FAR_FROM"), OCT_FAR_FADE_FROM * OCT_FAR_M));
        assert!(close(read("OCT_FAR_TO"), OCT_FAR_M));
        assert!(close(read("OCT_PX_PER_H_OVER_D"), SHRUB_PX_PER_H_OVER_D));
        assert!(close(read("OCT_LEAST_PX"), OCT_LEAST_PX));
        // (The ground's far crowns' shadow starts where the near ring's band does.)
        let ground = include_str!("ladder_fade.wesl");
        let read_g = |name: &str| -> f64 {
            ground
                .lines()
                .find(|l| l.starts_with(&format!("const {name}: ")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').parse().ok())
                .unwrap_or(f64::NAN)
        };
        assert!(close(read_g("OCT_NEAR_FROM_M"), OCT_FADE_FROM * OCT_NEAR_M));
        assert!(close(read_g("OCT_NEAR_TO_M"), OCT_NEAR_M));
        assert!(close(
            read_g("OCT_RELIEF_FROM_M"),
            OCT_FAR_FADE_FROM * OCT_FAR_M
        ));
        assert!(close(read_g("OCT_RELIEF_TO_M"), OCT_FAR_M));
        // (B363: the term's cover the pictures leave reads the trees' own least pixels and the raster's own height classes.)
        assert!(close(read_g("OCT_PX_PER_H_OVER_D"), SHRUB_PX_PER_H_OVER_D));
        assert!(close(read_g("OCT_LEAST_PX"), OCT_LEAST_PX));
        assert_eq!(FAR_CLASS_M, [10.0, 20.0]);
        assert!(ground.contains("if h < 10.0 {") && ground.contains("} else if h < 20.0 {"));
        // The near band whole to its start, nought at its reach.
        assert_eq!(oct_keep(0.5 * OCT_FADE_FROM * OCT_NEAR_M), 1.0);
        assert_eq!(oct_keep(OCT_NEAR_M), 0.0);
    }

    /// ★ THE CROWNS' OWN SHADE (B367): the shader's ramp the same; a kind's Cycles light over a picture's unshadowed light in its
    /// side's, view's and star's slot, one where either is not held; the bake's frames pooled by their nearest view zenith.
    #[test]
    fn the_crowns_own_shade_reads_its_slots() {
        let pass = include_str!("tree_pass.wesl");
        let ramp_word = pass
            .lines()
            .find(|l| l.starts_with("const OWN_SHADE_RAMP: u32 = "))
            .and_then(|l| {
                l.trim_end_matches("u;")
                    .rsplit(' ')
                    .next()?
                    .parse::<usize>()
                    .ok()
            });
        assert_eq!(ramp_word, Some(OWN_SHADE_RAMP));
        // (No kind or no table: ones.)
        assert_eq!(own_shade_table(None, &[0.5; 50]), [1.0; OWN_SHADE_WORDS]);
        // The ramps: the trees' past the fine cascades, the shrubs' whole (B368).
        assert_eq!(own_shade_ramp(2), (OWN_SHADE_FROM_M, OWN_SHADE_TO_M));
        assert_eq!(own_shade_ramp(CROWN_KINDS.len() - 1), (0.0, 0.0));
        assert_eq!(crown_kind_of("grey_willow_01"), Some(CROWN_KINDS.len() - 1));
        assert_eq!(
            crown_kind_of("dwarf_pine_small_01"),
            Some(CROWN_KINDS.len() - 1)
        );
        assert_eq!(
            leaf_light_of("grey_willow_01"),
            LeafLight {
                turned: true,
                passes: true
            }
        );
        assert_eq!(
            leaf_light_of("dwarf_pine_small_01"),
            LeafLight {
                turned: true,
                passes: false
            }
        );
        assert_eq!(leaf_light_of("fir_02_small"), LeafLight::default());
        // The frames' directions: the first frame's from the bake's corner, every one a unit vector, the hemisphere's.
        for (i, j) in [(0, 0), (5, 1), (11, 11), (6, 6)] {
            let f = oct_frame_dir(i, j, 12);
            assert!((f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0).abs() < 1.0e-9);
            assert!(f[1] >= 0.0);
        }
        // A frame of upward normals, all covered: the light without shade is the star's cosine at every view, either side.
        let (frames, res) = (2usize, 4usize);
        let side = frames * res;
        let cover = vec![[1.0f32, 1.0, 1.0, 1.0]; side * side];
        let up = vec![[0.5f32, 1.0, 0.5, 1.0]; side * side];
        let l = unshadowed_light(frames, res, &cover, &up, LeafLight::default());
        for (k, z) in CROWN_ZENITHS.iter().enumerate() {
            let c = (f64::from(*z).to_radians().cos()) as f32;
            for b in [0usize, 25] {
                for v in 0..5 {
                    let x = l[b + v * 5 + k];
                    assert!(x == 0.0 || (x - c).abs() < 1.0e-5, "{x} {c}");
                }
            }
        }
        // No covered texel: nought everywhere.
        let bare = vec![[0.0f32; 4]; side * side];
        assert_eq!(
            unshadowed_light(frames, res, &bare, &up, LeafLight::default()),
            [0.0; 50]
        );
        // ★ A leaf facing away from every frame's eye, turned (B368): its normal down, the frames' eyes above — turned up, the
        // star's cosine again; not turned, nought.
        let down = vec![[0.5f32, 0.0, 0.5, 1.0]; side * side];
        let turned = LeafLight {
            turned: true,
            passes: false,
        };
        let lt = unshadowed_light(frames, res, &cover, &down, turned);
        let ls = unshadowed_light(frames, res, &cover, &down, LeafLight::default());
        for k in 0..50 {
            assert!(
                lt[k] == 0.0 || (lt[k] - l[k]).abs() < 1.0e-5,
                "{k} {} {}",
                lt[k],
                l[k]
            );
            assert_eq!(ls[k], 0.0);
        }
        // ★ The light a leaf passes: a grey texel passes the broad leaf's luminance-weighted transmittance; a black one none.
        let t = vd_client::substance::LEAF_TRANSMITTANCE[0];
        let grey = passed_share([0.3, 0.3, 0.3, 1.0]);
        assert!((grey - (0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2])).abs() < 1.0e-9);
        assert_eq!(passed_share([0.0; 4]), 0.0);
    }

    /// ★ THE FAR RING (B364): the ground's ring the same as the trees' (side, slots, the fade at the reach on 2 m cells), and every
    /// tile a reach can want in a slot of its own.
    #[test]
    fn the_far_ring_holds_its_reach() {
        let ground = include_str!("ladder_fade.wesl");
        let line = |start: &str| {
            ground
                .lines()
                .find(|l| l.trim_start().starts_with(start))
                .unwrap_or_default()
                .to_owned()
        };
        assert_eq!(
            line("const FAR_RING_SIDE: "),
            format!("const FAR_RING_SIDE: i32 = {FAR_RING};")
        );
        assert_eq!(
            line("far_slots: "),
            format!("    far_slots: array<vec4<i32>, {FAR_SLOTS}>,")
        );
        let cell_m = 2.0;
        assert_eq!(
            line("const FAR_FADE_CELLS: "),
            format!(
                "const FAR_FADE_CELLS: vec2<f32> = vec2<f32>({:.1}, {:.1});",
                (FAR_REACH_M - 1_000.0) / cell_m,
                FAR_REACH_M / cell_m
            )
        );
        let reach_tiles = (FAR_REACH_M / cell_m / f64::from(FAR_TILE_CELLS)).ceil() as i32;
        assert!(2 * reach_tiles < FAR_RING);
        const { assert!(OCT_FAR_M <= FAR_REACH_M) };
    }

    #[test]
    fn the_shrubs_band_is_one_curve() {
        let ground = include_str!("ladder_fade.wesl");
        let read = |name: &str| -> f64 {
            ground
                .lines()
                .find(|l| l.starts_with(&format!("const {name}: ")))
                .and_then(|l| l.split('=').nth(1))
                .map(|v| {
                    v.trim()
                        .trim_end_matches(';')
                        .trim_end_matches('u')
                        .parse()
                        .unwrap_or(f64::NAN)
                })
                .unwrap_or(f64::NAN)
        };
        assert_eq!(read("SHRUB_PX_PER_H_OVER_D"), SHRUB_PX_PER_H_OVER_D);
        assert_eq!(read("SHRUB_LAST_PX"), LEAST_TREE_PX);
        assert_eq!(read("SHRUB_HANDOVER_FROM"), HANDOVER_FROM);
        assert_eq!(read("CROWN_VEC4S") as usize, CROWN_VEC4S);
        // The shrub kind sits where the canopy word's shrub code names it (the shader reads kind `1 + code`, ★ B370: the tall
        // shrubs' code the same kind, the shader's `coded_kind` clamped to the table's kinds).
        assert_eq!(
            CROWN_KINDS.iter().position(|k| *k == "shrub"),
            Some(1 + vd_client::ecotone::SHRUB_CODE as usize)
        );
        assert_eq!(read("CROWN_KINDS") as usize, CROWN_KINDS.len());
        assert_eq!(
            1 + vd_client::ecotone::TALL_SHRUB_CODE as usize,
            CROWN_KINDS.len()
        );
        // ★ The law's shrub crowns the forest law's (B370).
        assert_eq!(read("LOW_SHRUB_CROWN_M2"), forest::LOW_SHRUB_CROWN_M2);
        assert_eq!(read("TALL_SHRUB_CROWN_M2"), forest::TALL_SHRUB_CROWN_M2);
        // ★ Each kind's pack crown the mean of the variants its bake folded; none, nought.
        let info = |name: &str, r: f64| VariantInfo {
            name: name.to_owned(),
            dead: false,
            kinds: kinds_of(name),
            height_m: 10.0,
            crown_over_height: Some(r),
            crown_opacity: None,
            impostor: None,
        };
        let a = pack_aspects(&[
            info("grey_willow_01", 0.6),
            info("grey_willow_02", 1.2),
            info("fir_01_plant", 0.4),
        ]);
        let at = |k: &str| a[CROWN_KINDS.iter().position(|x| *x == k).expect("a kind")];
        assert!((at("shrub") - 0.9).abs() < 1e-12);
        assert!((at("fir") - 0.4).abs() < 1e-12);
        assert!((at("needle") - 0.4).abs() < 1e-12);
        assert_eq!(at("beech"), 0.0);
        assert!(bake_kinds("fir_08_dead_forest").is_empty());
        // Whole to the band's start, nought at its three pixels, smooth between.
        let d1 = SHRUB_PX_PER_H_OVER_D * 0.7 / LEAST_TREE_PX;
        assert_eq!(shrub_keep(0.3 * d1, 0.7), 1.0);
        assert_eq!(shrub_keep(d1, 0.7), 0.0);
        assert!((shrub_keep(0.7 * d1, 0.7) - 0.5).abs() < 1e-9);
        assert!(
            is_shrub(forest::Species::Willow)
                && is_shrub(forest::Species::DwarfPine)
                && !is_shrub(forest::Species::Pine)
        );
    }

    fn spot(
        height_m: f64,
        stem_cm: f64,
        crown_m: f64,
        dead: bool,
        species: forest::Species,
    ) -> Spot {
        Spot {
            pos: DVec3::new(1.0, 2.0, 3.0),
            turn: DQuat::IDENTITY,
            height_m,
            dead,
            species,
            crown_m,
            stem_cm,
            canopy: f64::NAN,
            choice: None,
        }
    }

    /// ★ T3: a 20 m tree with a 40 cm stem sways at Moore & Maguire's 0.39 Hz (a pine at 0.36 Hz), its top deflects a
    /// decimetre or so per 36 (m/s)² in Earth's air, and a dead tree's bare stem catches no wind.
    #[test]
    fn the_sway_follows_the_laws() {
        let [f, kappa, h, phase] = sway_of(
            &spot(20.0, 40.0, 4.0, false, forest::Species::Spruce),
            1.225,
        );
        assert!((f - 0.389).abs() < 0.002, "{f}");
        assert_eq!(h, 20.0);
        assert!((0.0..1.0).contains(&phase));
        assert!((0.02..0.3).contains(&(kappa * 36.0)), "{kappa}");
        let [f_pine, ..] = sway_of(&spot(20.0, 40.0, 4.0, false, forest::Species::Pine), 1.225);
        assert!((f_pine - 0.360).abs() < 0.002, "{f_pine}");
        let [_, k_dead, ..] = sway_of(&spot(20.0, 40.0, 4.0, true, forest::Species::Spruce), 1.225);
        assert_eq!(k_dead, 0.0);
        let [_, k_vacuum, ..] =
            sway_of(&spot(20.0, 40.0, 4.0, false, forest::Species::Spruce), 0.0);
        assert_eq!(k_vacuum, 0.0);
    }
}
