//! ★ THE GROUND MATERIALS' LATTICE SPLIT (the surface design `docs/investigation/2026-11-02/surface_design.md` §6.3
//! item 1, its review B-5; ruling B178 Q13: chart-free). The textured ground draws each material on the hex lattice of
//! Mikkelsen's practical hex-tiling (JCGT 2022, MIT) laid on the BODY'S OWN planes — across x the (y, z) plane, across y
//! the (x, z) plane, across z the (x, y) plane — at the material's real period. A point of a planet stands millions of
//! periods from the body's centre, so no float may hold its lattice coordinate. Per drawn piece the CPU splits the
//! piece's origin, in f64, into the lattice's INTEGER skewed base and the small skewed fraction left over ([`split`]);
//! the shader adds the piece's own local offset (small, f32) to the fraction, forms the hex ids as its floor plus the
//! base, and hashes the GLOBAL ids — the same integers whichever piece, rung or face draws the point, so the lattice
//! has no seam and no float ever holds a planet-scale number.
//!
//! The skew is Mikkelsen's, with his scale `2√3` folded in: a plane point `(u, v)` metres at the period `P` stands at
//! `((2√3·u − 2·v) / P, 4·v / P)` on the skewed triangle grid ([`skew`]), whose unit cells pair into the hexagons.
//!
//! **Example.** A walker on the home planet stands near `(4 016 970, −2 658 755, −4 137 323)` m. Its piece's origin on
//! the across-z plane at the rock face's 2.7 m period skews to about `(2 553 600.4, −3 939 007.0)`: the base
//! `(2 553 600, −3 939 008)`, the fraction about `(0.4, 0.97)`. A pixel 1.5 m east of the origin adds `(1.92, 0)` to the
//! fraction in f32 — its hex ids are the base plus `floor(2.32, 0.97)`, exact.

/// `√3`.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// The planes' axes: across x the (y, z) plane, across y (x, z), across z (x, y).
pub const PLANE_AXES: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];

/// One plane's split of a piece's origin: the integer skewed base and the skewed fraction in `[0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneSplit {
    pub base: [i32; 2],
    pub frac: [f32; 2],
}

impl PlaneSplit {
    /// The four 32-bit words the shader reads: the base's two integers, then the fraction's two floats (their bits).
    #[must_use]
    pub fn words(&self) -> [u32; 4] {
        [
            self.base[0] as u32,
            self.base[1] as u32,
            self.frac[0].to_bits(),
            self.frac[1].to_bits(),
        ]
    }
}

/// A plane point `(u, v)` metres on the skewed triangle grid of the period `period_m`.
#[must_use]
pub fn skew(u: f64, v: f64, period_m: f64) -> [f64; 2] {
    [(2.0 * SQRT_3 * u - 2.0 * v) / period_m, 4.0 * v / period_m]
}

/// The point `p` on the plane across the axis `across` (0 x, 1 y, 2 z).
#[must_use]
pub fn plane(p: [f64; 3], across: usize) -> (f64, f64) {
    let [a, b] = PLANE_AXES[across];
    (p[a], p[b])
}

/// ★ THE SPLIT of a piece's origin (metres, the body's own frame) on the three planes at the period `period_m`. The
/// base is the floor of the skewed coordinate; a body's radius over the smallest period stays far inside `i32` (a body of
/// 70 000 km at a 0.5 m period skews to 5.6 × 10⁸).
#[must_use]
pub fn split(origin_m: [f64; 3], period_m: f64) -> [PlaneSplit; 3] {
    [0, 1, 2].map(|across| {
        let (u, v) = plane(origin_m, across);
        let s = skew(u, v, period_m);
        let base = [s[0].floor(), s[1].floor()];
        PlaneSplit {
            base: [base[0] as i32, base[1] as i32],
            frac: [(s[0] - base[0]) as f32, (s[1] - base[1]) as f32],
        }
    })
}

/// ★ ONE MATERIAL LAYER as the import tool's sidecar states it (`vd-surface-import`'s `ground_materials.json`, one entry a
/// layer in the arrays' order): its substance's kind word, its real period and its colour (linear albedo, the mean every
/// mip of its colour keeps), and the import's measurements of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub kind: String,
    pub real_size_m: f64,
    pub target_albedo: [f64; 3],
    /// Each mip's colour contrast in display levels and its normals' slope spread, mip 0 first (the import report's
    /// measurements; none in an older sidecar).
    pub colour_mip_levels: Vec<f64>,
    pub normal_mip_slope: Vec<f64>,
    /// ★ ITS RELIEF (the near-eye relief's R0, `vd_surface_import::relief`): the confirmed height's metres and octaves; none
    /// in an older sidecar (the layer draws no relief).
    pub relief: Option<crate::relief::LayerRelief>,
    /// ★ ITS HEIGHTS' DISTRIBUTION at every mip (ruling B217, `vd_surface_import::height`): the share of its texels at or under
    /// each of [`HEIGHT_CDF_POINTS`] even heights, mip 0 first; none in an older sidecar (its height reads as its quantile).
    pub height_cdf: Vec<Vec<f32>>,
    /// ★ A SNOW-OVER SCAN'S OWN SNOW SHARE (the weather's scans, 2026-12-18; `vd_surface_import::manifest::Material::snow_share`):
    /// the stage of a thin snow it photographs; nought on every other layer.
    pub snow_share: f64,
}

/// The even heights a layer's distribution is stated at (`vd_surface_import::height::CDF_POINTS`).
pub const HEIGHT_CDF_POINTS: usize = 65;

/// ★ ONE DISPLAY LEVEL OF LIGHT (the eye's rule, B27: a change under the 8-bit rounding is not seen): the normals' slope
/// spread that changes even a white surface's light by one level — sRGB's encoding moves `1.055 / 2.4` of a level's span
/// per unit of the light's relative change at white, so the spread is `2.4 / (255 · 1.055)`.
pub const SLOPE_ONE_LEVEL: f64 = 2.4 / (255.0 * 1.055);
/// One display level of colour contrast.
pub const COLOUR_ONE_LEVEL: f64 = 1.0;

/// ★ THE LAST MIP A LAYER SHOWS by a measured contrast: the fractional mip where the contrast first falls under `floor`
/// (linear between the two mips around the crossing); nought where even the finest falls under it, the last mip where none
/// does. With no measurement, the last mip of `mips`.
#[must_use]
pub fn last_visible_mip(contrast: &[f64], floor: f64, mips: usize) -> f64 {
    let last = mips.saturating_sub(1) as f64;
    match contrast.iter().position(|&c| c < floor) {
        None if contrast.is_empty() => last,
        None => (contrast.len() - 1) as f64,
        Some(0) => 0.0,
        Some(k) => {
            let (above, below) = (contrast[k - 1], contrast[k]);
            (k - 1) as f64 + (above - floor) / (above - below)
        }
    }
}

/// The sidecar's material: what the manifest named.
#[derive(serde::Deserialize)]
struct SidecarMaterial {
    kind: String,
    real_size_m: f64,
    target_albedo: [f64; 3],
    #[serde(default)]
    snow_share: Option<f64>,
}

/// The sidecar's entry: the layer's material and, BESIDE it at the entry's own level, the import's measurements (its
/// other readings are unread here). ★ MEASURED 2026-11-04: the measurements were read from inside the material, where the
/// tool never writes them — every layer read as unmeasured, so B182's last-shown mip and B183's haze cut had no curve.
#[derive(serde::Deserialize)]
struct SidecarEntry {
    material: SidecarMaterial,
    #[serde(default)]
    colour_mip_levels: Vec<f64>,
    #[serde(default)]
    normal_mip_slope: Vec<f64>,
    #[serde(default)]
    relief: Option<crate::relief::LayerRelief>,
    #[serde(default)]
    height_cdf: Vec<Vec<f32>>,
}

/// The layers of a sidecar, in its order.
///
/// # Errors
/// The sidecar's text when it does not read as the import tool's list.
pub fn sidecar_layers(json: &str) -> Result<Vec<Layer>, String> {
    serde_json::from_str::<Vec<SidecarEntry>>(json)
        .map(|entries| {
            entries
                .into_iter()
                .map(|e| Layer {
                    kind: e.material.kind,
                    real_size_m: e.material.real_size_m,
                    target_albedo: e.material.target_albedo,
                    colour_mip_levels: e.colour_mip_levels,
                    normal_mip_slope: e.normal_mip_slope,
                    relief: e.relief,
                    height_cdf: e.height_cdf,
                    snow_share: e.material.snow_share.unwrap_or(0.0),
                })
                .collect()
        })
        .map_err(|e| e.to_string())
}

/// ★ TODAY'S PAINT'S THREE KINDS (B75's first surface look: rock on steep ground, snow by the climate, soil the rest)
/// named by the layers' kind words — where no node's words are held (`crate::substance::TODAY`), and the snow's always.
pub const PAINT_KINDS: [&str; 3] = ["weathered_rock_face", "soil", "snow"];

/// The layer of a kind word, or none when the arrays hold no layer of that kind.
fn layer_of(layers: &[Layer], kind: &str) -> Option<u32> {
    layers.iter().position(|l| l.kind == kind).map(|i| i as u32)
}

/// Each paint kind's layer (rock, soil, snow), or none when the arrays hold no layer of that kind.
#[must_use]
pub fn paint_layers(layers: &[Layer]) -> [Option<u32>; 3] {
    PAINT_KINDS.map(|kind| layer_of(layers, kind))
}

/// ★ THE GROUND'S KINDS (ruling B220): the seventeen materials in `Material::ALL`'s order, then the plants' seven life
/// forms in `LifeForm::ALL`'s (the ground under each form's plants), then the kinds the wet ground and the shores add
/// ([`EXTRA_WORDS`]) — a texel's kind byte names one, the shader finds its layer by it.
pub const KINDS: usize = MUD_KIND + EXTRA_WORDS.len();

/// ★ THE KINDS AFTER THE PLANTS, in their order (rulings B220 step two, B221; the beach lines; the sand's kinds): the mud
/// (the soil a season's water table stands in), the wet swash sand, the wet ground's plants (the mosses a saturated soil
/// holds), the carbonate sand (shell and limestone grains), the dark sand (basalt's grains), the shingle (a beach of
/// pebbles), and (ruling B232) the forest floor's two litters, the broad leaves' and the needles' — each its layers' kind
/// word; then the sea floor's three; then (the weather's scans, 2026-12-18) the four stages of a thin snow over the ground
/// ([`SNOW_GRASS_THIN_KIND`] …), which no texel names: the shader reaches them by the kind they lie on.
pub const EXTRA_WORDS: [&str; 15] = [
    MUD_WORD,
    SAND_WET_WORD,
    "plant_wet",
    "sand_carbonate",
    "sand_dark",
    "shingle",
    "litter_broadleaf",
    "litter_needle",
    "sea_sand",
    "sea_mud",
    "sea_carbonate",
    "snow_grass_thin",
    "snow_grass_deep",
    "snow_litter",
    "snow_rock",
];

/// ★ THE MUD'S KIND (ruling B221): the soil a season's water table stands in, after the plants.
pub const MUD_KIND: usize = vd_terrain::substance::MATERIALS + vd_terrain::substance::LIFE_FORMS;

/// The mud's kind word (the sidecar's `kind`).
pub const MUD_WORD: &str = "mud";

/// ★ THE WET SWASH SAND'S KIND (the beach lines): the beach the waves' runup wets, after the mud.
pub const SAND_WET_KIND: usize = MUD_KIND + 1;

/// The wet swash sand's kind word.
pub const SAND_WET_WORD: &str = "sand_wet";

/// ★ THE WET GROUND'S PLANTS' KIND: the mosses on a saturated soil, where its plants stand.
pub const PLANT_WET_KIND: usize = MUD_KIND + 2;
/// ★ THE CARBONATE SAND'S KIND: a beach of shell and limestone grains.
pub const SAND_CARBONATE_KIND: usize = MUD_KIND + 3;
/// ★ THE DARK SAND'S KIND: a beach of basalt's grains.
pub const SAND_DARK_KIND: usize = MUD_KIND + 4;
/// ★ THE SHINGLE'S KIND: a beach of pebbles.
pub const SHINGLE_KIND: usize = MUD_KIND + 5;
/// ★ THE BROAD-LEAF LITTER'S KIND (ruling B232): the fallen broad leaves of a forest floor. No law places it yet (the
/// floor's litter law, B230, is benched first); its layers wait in the arrays.
pub const LITTER_BROADLEAF_KIND: usize = MUD_KIND + 6;
/// ★ THE NEEDLE LITTER'S KIND (ruling B232): the fallen needles of a conifers' floor; placed by no law yet, as the
/// broad-leaf litter.
pub const LITTER_NEEDLE_KIND: usize = MUD_KIND + 7;
/// ★ THE SEA FLOOR'S KINDS (rulings B333–B335, `crate::sea_floor`): the terrigenous sand over the mud line, the mud under it, a
/// warm sea's carbonate sand.
pub const SEA_SAND_KIND: usize = MUD_KIND + 8;
pub const SEA_MUD_KIND: usize = MUD_KIND + 9;
pub const SEA_CARBONATE_KIND: usize = MUD_KIND + 10;
/// ★ THE SNOW'S PATCHY STAGES (the weather's CGAxis scans, 2026-12-18; the weather design §19.3): grass with a little snow,
/// snow over grass and dirt, snow over a forest's litter, a dark rock's own snowy twin — each a layer's photograph of a thin
/// snow, its own snow share in the sidecar, drawn between the kind it lies on and the snow whole.
pub const SNOW_GRASS_THIN_KIND: usize = MUD_KIND + 11;
pub const SNOW_GRASS_DEEP_KIND: usize = MUD_KIND + 12;
pub const SNOW_LITTER_KIND: usize = MUD_KIND + 13;
pub const SNOW_ROCK_KIND: usize = MUD_KIND + 14;

/// The kind id of a life form's plants (after the materials).
#[must_use]
pub const fn plant_kind(form: vd_terrain::substance::LifeForm) -> usize {
    vd_terrain::substance::MATERIALS + form as usize
}

/// A kind's word (the sidecar's `kind`): a material's, a life form's, else its [`EXTRA_WORDS`]' (the last past them).
#[must_use]
pub fn kind_word(kind: usize) -> &'static str {
    use vd_terrain::substance::{LifeForm, MATERIALS, Material};
    if kind >= MUD_KIND {
        return EXTRA_WORDS[(kind - MUD_KIND).min(EXTRA_WORDS.len() - 1)];
    }
    Material::ALL.get(kind).map_or_else(
        || LifeForm::ALL[kind - MATERIALS].kind_word(),
        |m| m.kind_word(),
    )
}

/// ★ EACH KIND'S LAYER by its kind word (the sidecar's `kind`): the texel's kind ids name a material or a life form's
/// plants, the shader finds its layer here; none where the arrays hold no layer of it (it draws at its law colour).
#[must_use]
pub fn kind_layers(layers: &[Layer]) -> [Option<u32>; KINDS] {
    std::array::from_fn(|k| layer_of(layers, kind_word(k)))
}

/// ★ EACH KIND'S SECOND SCAN (ruling B217, more textures): the second layer of its kind word, or none where the arrays
/// hold one (the shader shows the two in zones by the class's second-scale scan).
#[must_use]
pub fn variant_layers(layers: &[Layer]) -> [Option<u32>; KINDS] {
    std::array::from_fn(|k| {
        layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.kind == kind_word(k))
            .nth(1)
            .map(|(i, _)| i as u32)
    })
}

/// ★ THE SECOND SCALE (the surface design §6.3 item 10): each class's large-period aerial scan, imported as a variation
/// whose mean is its own (`ground_materials.json`'s `macro_*` kinds) — the rock's (the rocks, the weathered face, the
/// gravel), the soil's (the soils, the alluvium, the sand, the salt, the regolith) and the snow's (the snow, the glacier
/// ice). The shader multiplies each class's colour by its scan's ratio to its own mean, so the mean stays the law colour;
/// where the scan's mips end, the ratio is one.
pub const MACRO_KINDS: [&str; 3] = ["macro_rock", "macro_soil", "macro_snow"];

/// A material's second-scale class: 0 the rock's, 1 the soil's, 2 the snow's ([`MACRO_KINDS`]).
#[must_use]
pub fn macro_class(m: vd_terrain::substance::Material) -> usize {
    use vd_terrain::substance::Material as M;
    match m {
        M::Basalt
        | M::Granite
        | M::Sandstone
        | M::Limestone
        | M::Shale
        | M::WeatheredRockFace
        | M::Gravel => 0,
        M::Snow | M::GlacierIce => 2,
        _ => 1,
    }
}

/// Each kind's second-scale layer (its class's scan; the plants' and the mud's the soil's), or none when the arrays hold
/// none of that class.
#[must_use]
pub fn macro_layers(layers: &[Layer]) -> [Option<u32>; KINDS] {
    let classes = MACRO_KINDS.map(|kind| layer_of(layers, kind));
    std::array::from_fn(|k| {
        classes[vd_terrain::substance::Material::ALL
            .get(k)
            .map_or(1, |m| macro_class(*m))]
    })
}

/// The 32-bit words one plane's split takes.
pub const PLANE_WORDS: usize = 4;
/// The 32-bit words a piece's lattice takes for one material: its three planes.
pub const LAYER_WORDS: usize = 3 * PLANE_WORDS;

/// ★ A PIECE'S WORDS: for each material's period in turn, its three planes' splits ([`PlaneSplit::words`]) — the block
/// the shader reads at the piece's detail slot.
#[must_use]
pub fn slot_words(origin_m: [f64; 3], periods_m: &[f64]) -> Vec<u32> {
    periods_m
        .iter()
        .flat_map(|&period| split(origin_m, period).map(|sp| sp.words()))
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's step in f32: the fraction plus the local offset's skew, its floor added to the base.
    fn shader_cell(sp: &PlaneSplit, local: (f32, f32), period_m: f32) -> [i64; 2] {
        let k = 2.0 * (3.0f32).sqrt();
        let s = [
            sp.frac[0] + (k * local.0 - 2.0 * local.1) / period_m,
            sp.frac[1] + 4.0 * local.1 / period_m,
        ];
        [
            i64::from(sp.base[0]) + s[0].floor() as i64,
            i64::from(sp.base[1]) + s[1].floor() as i64,
        ]
    }

    #[test]
    fn each_material_reads_its_classs_second_scale() {
        use vd_terrain::substance::Material as M;
        let layer = |kind: &str| Layer {
            kind: kind.into(),
            real_size_m: 90.0,
            target_albedo: [0.5; 3],
            colour_mip_levels: Vec::new(),
            normal_mip_slope: Vec::new(),
            relief: None,
            height_cdf: Vec::new(),
            snow_share: 0.0,
        };
        let layers = [layer("granite"), layer("macro_soil"), layer("macro_rock")];
        let macros = macro_layers(&layers);
        assert_eq!(macros[M::Granite as usize], Some(2));
        assert_eq!(macros[M::Gravel as usize], Some(2));
        assert_eq!(macros[M::Soil as usize], Some(1));
        assert_eq!(macros[M::Regolith as usize], Some(1));
        assert_eq!(macros[M::Snow as usize], None, "no snow scan held");
        assert_eq!(macro_class(M::GlacierIce), 2);
        assert_eq!(macro_class(M::WeatheredRockFace), 0);
        assert_eq!(macro_class(M::Salt), 1);
        // ★ The plants' kinds read the soil's (ruling B220).
        let grass = plant_kind(vd_terrain::substance::LifeForm::Grass);
        assert_eq!(macros[grass], Some(1));
    }

    /// ★ THE PLANTS' KINDS after the materials (ruling B220): each names its life form's word, finds its first layer and its
    /// second; the mud and the wet sand after them (ruling B221, the beach lines), and a kind past them reads the wet sand's
    /// word.
    #[test]
    fn the_plants_kinds_follow_the_materials() {
        use vd_terrain::substance::{LifeForm, MATERIALS, Material};
        let layer = |kind: &str| Layer {
            kind: kind.into(),
            real_size_m: 2.0,
            target_albedo: [0.1; 3],
            colour_mip_levels: Vec::new(),
            normal_mip_slope: Vec::new(),
            relief: None,
            height_cdf: Vec::new(),
            snow_share: 0.0,
        };
        assert_eq!(plant_kind(LifeForm::Bare), MATERIALS);
        assert_eq!(kind_word(Material::Sand as usize), "sand");
        assert_eq!(kind_word(plant_kind(LifeForm::Conifer)), "plant_conifer");
        assert_eq!(kind_word(MUD_KIND), "mud");
        assert_eq!(kind_word(SAND_WET_KIND), "sand_wet");
        assert_eq!(kind_word(PLANT_WET_KIND), "plant_wet");
        assert_eq!(kind_word(SAND_CARBONATE_KIND), "sand_carbonate");
        assert_eq!(kind_word(SAND_DARK_KIND), "sand_dark");
        assert_eq!(kind_word(SHINGLE_KIND), "shingle");
        assert_eq!(kind_word(LITTER_BROADLEAF_KIND), "litter_broadleaf");
        assert_eq!(kind_word(LITTER_NEEDLE_KIND), "litter_needle");
        assert_eq!(kind_word(SEA_SAND_KIND), "sea_sand");
        assert_eq!(kind_word(SEA_MUD_KIND), "sea_mud");
        assert_eq!(kind_word(SEA_CARBONATE_KIND), "sea_carbonate");
        assert_eq!(kind_word(SNOW_GRASS_THIN_KIND), "snow_grass_thin");
        assert_eq!(kind_word(SNOW_GRASS_DEEP_KIND), "snow_grass_deep");
        assert_eq!(kind_word(SNOW_LITTER_KIND), "snow_litter");
        assert_eq!(kind_word(SNOW_ROCK_KIND), "snow_rock");
        // Past the last kind, the last's word.
        assert_eq!(kind_word(KINDS + 3), "snow_rock");
        assert_eq!(KINDS, 39);
        assert_eq!(macro_layers(&[layer("macro_soil")])[MUD_KIND], Some(0));
        let layers = [
            layer("plant_grass"),
            layer("soil"),
            layer("plant_grass"),
            layer("plant_conifer"),
        ];
        let kinds = kind_layers(&layers);
        let variants = variant_layers(&layers);
        let grass = plant_kind(LifeForm::Grass);
        assert_eq!((kinds[grass], variants[grass]), (Some(0), Some(2)));
        let conifer = plant_kind(LifeForm::Conifer);
        assert_eq!((kinds[conifer], variants[conifer]), (Some(3), None));
        assert_eq!(kinds[Material::Soil as usize], Some(1));
        assert_eq!(kinds[plant_kind(LifeForm::Tundra)], None);
    }

    #[test]
    fn the_planes_take_the_two_other_axes() {
        let p = [1.0, 2.0, 3.0];
        assert_eq!(plane(p, 0), (2.0, 3.0));
        assert_eq!(plane(p, 1), (1.0, 3.0));
        assert_eq!(plane(p, 2), (1.0, 2.0));
    }

    #[test]
    fn the_skew_is_mikkelsens_grid_at_his_scale() {
        // His grid: st × 2√3, then (x − y/√3, 2y/√3).
        let (u, v, period) = (0.7, 0.3, 1.0);
        let (x, y) = (u * 2.0 * SQRT_3, v * 2.0 * SQRT_3);
        let theirs = [x - y / SQRT_3, 2.0 * y / SQRT_3];
        let ours = skew(u, v, period);
        assert!((ours[0] - theirs[0]).abs() < 1e-12 && (ours[1] - theirs[1]).abs() < 1e-12);
    }

    #[test]
    fn the_split_keeps_the_origin_exactly_and_the_fraction_in_one_cell() {
        let origin = [
            4_016_969.720_116_595,
            -2_658_754.686_390_734,
            -4_137_323.174_758_534,
        ];
        for period in [2.0, 2.7, 20.0] {
            for (across, sp) in split(origin, period).iter().enumerate() {
                let (u, v) = plane(origin, across);
                let s = skew(u, v, period);
                for ((base, frac), exact) in sp.base.iter().zip(sp.frac).zip(s) {
                    assert!((0.0..1.0).contains(&frac), "{sp:?}");
                    let back = f64::from(*base) + f64::from(frac);
                    assert!((back - exact).abs() < 1e-6, "{back} against {exact}");
                }
            }
        }
    }

    /// ★ NO SEAM: two pieces that hold one point — their origins kilometres apart, the point's offset from each in f32 as
    /// the shader holds it — name the same global cell as the point's own f64 skew, at a planet's radius.
    #[test]
    fn two_pieces_name_the_same_cell_for_one_point() {
        let p = [
            4_016_969.720_116_595,
            -2_658_754.686_390_734,
            -4_137_323.174_758_534,
        ];
        let origins = [
            [p[0] - 31.25, p[1] + 12.5, p[2] - 3.0],
            [p[0] + 950.0, p[1] - 1_430.0, p[2] + 610.0],
        ];
        for period in [2.0f64, 2.7, 20.0] {
            for across in 0..3 {
                let (u, v) = plane(p, across);
                let exact = skew(u, v, period).map(|s| s.floor() as i64);
                for o in origins {
                    let sp = split(o, period)[across];
                    let (ou, ov) = plane(o, across);
                    let local = ((u - ou) as f32, (v - ov) as f32);
                    assert_eq!(
                        shader_cell(&sp, local, period as f32),
                        exact,
                        "period {period} across {across}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_sidecar_names_each_layers_kind_period_and_colour() {
        let json = r#"[{"layer":0,"material":{"kind":"weathered_rock_face","source":"polyhaven","id":"rock_face_03",
            "real_size_m":2.7,"target_albedo":[0.3,0.29,0.27]},"side":4096},
            {"layer":1,"material":{"kind":"snow","source":"polyhaven","id":"snow_02","real_size_m":2.0,
            "target_albedo":[0.85,0.87,0.9]}}]"#;
        let layers = sidecar_layers(json).expect("the import tool's list");
        assert!(
            layers[0].colour_mip_levels.is_empty(),
            "an older sidecar measures nothing"
        );
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].real_size_m, 2.7);
        assert_eq!(layers[1].target_albedo, [0.85, 0.87, 0.9]);
        assert_eq!(paint_layers(&layers), [Some(0), None, Some(1)]);
        let kinds = kind_layers(&layers);
        assert_eq!(
            kinds[vd_terrain::substance::Material::WeatheredRockFace.index()],
            Some(0)
        );
        assert_eq!(
            kinds[vd_terrain::substance::Material::Snow.index()],
            Some(1)
        );
        assert_eq!(kinds.iter().flatten().count(), 2);
        assert!(sidecar_layers("{").is_err());
        assert_eq!(layers[0].relief, None);
        // ★ A MEASURED ENTRY: its curves and its relief stand at the entry's own level, beside the material.
        let json = r#"[{"layer":0,"material":{"kind":"granite","source":"polyhaven","id":"rock_boulder_dry",
            "real_size_m":1.8,"target_albedo":[0.4,0.38,0.36]},"colour_mip_levels":[4.0,3.0],"normal_mip_slope":[0.12,0.1],
            "relief":{"amplitude_m":0.038,"height_mean":0.5,"octave_spread":[0.01,0.02],"swing_m":0.019,"refused":false,
            "fits":{"amplitude_mips_m":[0.03]}}}]"#;
        let measured = sidecar_layers(json).expect("a measured list");
        assert_eq!(measured[0].colour_mip_levels, vec![4.0, 3.0]);
        assert_eq!(measured[0].normal_mip_slope, vec![0.12, 0.1]);
        let relief = measured[0].relief.as_ref().expect("its relief");
        assert_eq!(relief.amplitude_m, 0.038);
        assert_eq!(relief.octave_spread, vec![0.01, 0.02]);
    }

    #[test]
    fn the_last_visible_mip_is_where_the_contrast_crosses_one_level() {
        // The soil's measured slope spread (the import report, 2026-11-03): under one level between mips 8 and 9.
        let soil = [
            0.156, 0.133, 0.117, 0.099, 0.075, 0.052, 0.034, 0.021, 0.011, 0.007, 0.004, 0.001, 0.0,
        ];
        let m = last_visible_mip(&soil, SLOPE_ONE_LEVEL, 13);
        assert!(m > 8.0 && m < 9.0, "{m}");
        assert_eq!(last_visible_mip(&[0.5, 0.2], 1.0, 13), 0.0);
        assert_eq!(last_visible_mip(&[3.0, 2.0], 1.0, 13), 1.0);
        assert_eq!(last_visible_mip(&[], 1.0, 13), 12.0);
        assert!((SLOPE_ONE_LEVEL - 0.008_921).abs() < 1e-5);
    }

    #[test]
    fn a_pieces_words_are_each_periods_three_planes_in_turn() {
        let origin = [1_000.5, -2_000.25, 3_000.0];
        let words = slot_words(origin, &[2.7, 20.0]);
        assert_eq!(words.len(), 2 * LAYER_WORDS);
        let second = split(origin, 20.0);
        assert_eq!(
            words[LAYER_WORDS + PLANE_WORDS..LAYER_WORDS + 2 * PLANE_WORDS],
            second[1].words()
        );
    }

    #[test]
    fn the_words_carry_the_base_and_the_fraction_bits() {
        let sp = PlaneSplit {
            base: [-3, 7],
            frac: [0.25, 0.5],
        };
        assert_eq!(
            sp.words(),
            [(-3i32) as u32, 7, 0.25f32.to_bits(), 0.5f32.to_bits()]
        );
    }
}
