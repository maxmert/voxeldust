//! ★ THE GROUND'S MATERIALS FROM THE NODE LAWS (the owner's choice after ruling B180: *"Node laws on both hosts first"*;
//! the surface design `docs/investigation/2026-11-02/surface_design.md` §4.2's stated fallback and §6.3 item 5). Each 8 km
//! node's shares come from the generator's one function (`vd_terrain::substance::node`) on the rows the client already
//! holds — the same bytes the planet's shard computes, nothing crossing — and each drawn piece carries MATERIAL WORDS on a
//! small grid beside its detail map ([`material_map`]), the nodes' shares interpolated between the nodes so no border
//! follows the 8 km lattice.
//!
//! **THE COMPOSITION** (what the shader draws from a texel's words, `ladder_fade.wesl` `detail_shade`):
//! - the node's bare-rock EXPOSURE `e` (its rock kinds' share) joins the slope's own rock per pixel:
//!   `1 − (1 − slope_rock)·(1 − e)` — the slope's law (`vd_terrain::surface::rock_share`) where the node is
//!   soil-mantled, the node's rock wherever its lowering passes the production; the snow lies where the slope holds it, as
//!   before (`snow = (1 − slope_rock)·word`), on the node's gentle bare rock too, so the rock seen is
//!   `slope_rock + (1 − slope_rock)·e·(1 − word)` — with `e` nought, today's paint exactly;
//! - THE ROCK is the node's PROVINCE's rocks (the bed draw's expectation, until the outcrop rule C14): their mean law
//!   colour, and the strongest of them textured over THE WHOLE ROCK PART at its scan's full contrast (ruling B181 item 2;
//!   its deviations average out, so the mean stays the province's) — `rock_share` is kept in the words, unread by the
//!   shader since;
//! - THE COVER is everything else the laws put there (the weathered face, a soil by its weathering, the playa's salt, the
//!   regolith, the ice): its mean law colour, and the strongest textured over its share of the cover;
//! - every kind not textured draws at its law colour, so the pixel's mean is the share-weighted law colours exactly and the
//!   far view, where the textures' mips end, is that mean.
//!
//! A texel whose nodes the client does not hold (no tile under them yet) or that stands wholly under water carries TODAY'S
//! PAINT ([`TODAY`]): the weathered rock face by the slope and the moderate soil — the look before this step, byte for byte.
//! ★ Since ruling B247 item 3 a far texel (3 nodes or more under it) and a texel over nodes not held read THE FAR SHARES
//! (`crate::far_fold`, the shard's fold of every node's ground) once they land, so today's paint stands only before them.
//!
//! **Example.** A piece on the home planet's basement at 600 m: its nodes are soil-mantled, two of them under the young
//! soil and one under the strongly weathered; the texels between them carry a cover colour sliding from the young soil's
//! grey-yellow to the weathered soil's red, the stronger of the two textured; its steep gully walls draw the basement's
//! granite texture over a rock colour that is half granite, a quarter slate and a quarter marble.

use std::collections::BTreeMap;
use std::sync::Mutex;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::node_at;
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::{
    Context, Ground, LIFE_FORMS, LifeForm, MATERIALS, Material, ROCK_MATERIALS, SHARE_ONE,
    SubstanceWords, bare_rock,
};

use crate::artifact_book::ArtifactCache;

/// ★ THE LAW COLOURS (ruling B180 item 2, `docs/investigation/2026-11-03/ground_law_colours.md` §3; limestone the 25-sample
/// mean): each material's albedo in linear Rec.709 under an equal-energy light, in [`Material::ALL`]'s order — the import
/// manifest's `target_albedo` (a test holds them equal; glacier ice's layer the bought CGAxis scan, B178 Q7).
pub const LAW_COLOUR: [[f64; 3]; MATERIALS] = [
    [0.160, 0.141, 0.112],
    [0.225, 0.202, 0.178],
    [0.257, 0.210, 0.165],
    [0.401, 0.373, 0.330],
    [0.133, 0.115, 0.104],
    [0.198, 0.171, 0.142],
    [0.218, 0.153, 0.095],
    [0.225, 0.138, 0.075],
    [0.237, 0.147, 0.080],
    [0.167, 0.094, 0.052],
    [0.198, 0.171, 0.142],
    [0.249, 0.185, 0.118],
    [0.235, 0.198, 0.137],
    [0.827, 0.785, 0.709],
    [0.949, 0.979, 0.981],
    [0.154, 0.135, 0.109],
    [0.430, 0.452, 0.441],
];

/// ★ THE PLANTS' LAW COLOURS (ruling B220): the LIVING cover of each life form (Cai et al.'s green share is the share of the
/// light living leaves take), folded as the materials' (an equal-energy light, CIE 1931 2°, linear Rec.709;
/// `docs/investigation/2026-11-03/ground_law_colours.md` §1) from USGS splib07a spectra — the grass a green lawn (Lawn_Grass
/// GDS91), the scrub the mean of evergreen shrub leaves (blackbrush, juniper, piñon needles), the broad-leaved forest the mean of
/// fresh leaves (an oak's, two aspens'), the conifers the mean of needles (blue and Engelmann spruce, lodgepole and piñon pine),
/// the tundra the mean of six lichens (splib07a holds no moss), the desert's shrubs the mean of sagebrush, blackbrush and
/// rabbitbrush — in `LifeForm::ALL`'s order, the manifest's targets (a test holds them equal); the bare form carries none.
/// ★ THE MEASURED LEAVES (ruling B302 item 3, amends B220 for two forms): the broad-leaved forest's leaf by PROSPECT-5 (Feret et
/// al. 2008) at the ANGERS dataset's mean (Cab 33.4, Car 8.7, Cw 0.0116, Cm 0.0052, N 1.5), the conifers' by 344 measured Norway
/// spruce needles (Hovi et al. 2022; Lukeš & Homolová's data, CC BY 4.0) — the same fold (`leaf_fold.py`); their transmittance by
/// band is [`LEAF_TRANSMITTANCE`].
pub const PLANT_LAW_COLOUR: [[f64; 3]; LIFE_FORMS] = [
    [0.0, 0.0, 0.0],
    [0.156, 0.159, 0.090],
    [0.218, 0.179, 0.072],
    [0.060, 0.081, 0.028],
    [0.090, 0.100, 0.047],
    [0.0752, 0.1101, 0.0371],
    [0.0956, 0.1347, 0.0582],
];

/// ★ THE LEAVES' TRANSMITTANCE OVER THEIR REFLECTANCE BY BAND (ruling B302 item 3; linear Rec.709 folds of the same spectra as
/// [`PLANT_LAW_COLOUR`]): the broad leaf's PROSPECT-5 at ANGERS' mean (1.10, 1.09; its blue fold negative under the signed matching
/// functions, nought), the measured spruce needles' (0.32, 0.35, 0.086) — the crowns' bake and the light a crown passes read them.
pub const LEAF_TRANSMITTANCE: [[f64; 3]; 2] = [[1.10, 1.09, 0.0], [0.32, 0.35, 0.086]];

/// ★ THE PLANTS' RUN CONTROL (ruling B220): `VD_PLANTS=0` draws the ground with no plants — a bench's control for the
/// pictures' "before" (never the product's).
const PLANTS_ENV: &str = "VD_PLANTS";

/// Whether the plants are drawn (the default), else none ([`PLANTS_ENV`]).
#[must_use]
pub fn plants_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var(PLANTS_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE FOREST FLOOR'S SWITCH (ruling B274): the floor by its laws under the forests, near and far, by default;
/// `VD_FOREST_FLOOR=0` draws the forms' leaf-green kinds as before (a run's control).
const FOREST_FLOOR_ENV: &str = "VD_FOREST_FLOOR";

/// Whether the forests' ground is their floor by its laws (the default), else their leaf-green kinds ([`FOREST_FLOOR_ENV`]).
#[must_use]
pub fn forest_floor_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var(FOREST_FLOOR_ENV).is_ok_and(|v| v.trim() == "0"))
}

// ★ NO BED AT A FIXED RADIUS IS DRAWN (ruling B247 item 1; the structure interim's drawing half, the game's default — its
// bench switch `VD_BENCH_STRUCTURE` and the beds' run control `VD_ROCK_BEDS` retired): each node's rock is the generator's
// bare rock of its province (`vd_terrain::substance::bare_rock`, the node law both hosts read) — a basement province its one
// massive rock (the shield's granite, the rift's basalt) at every rung, a layered province its stack's two strongest kinds
// in their split over its mean law colour — and no texel names its provinces for the shader's per-pixel beds (`pack`).
// Where the world holds its rock record (S2, generator 30) the record draws each pixel's own rock (S4a); the bed table and
// the shader's bed path, unreached since B247, are retired (S4d, 2026-11-23).

/// ★ THE LADDER HEAD's rows in a realm's band table (`vd_client_render`'s, after the wave block): the eye's row
/// ([`ladder_head_row`]) and the wind under the eye ([`ladder_wind_row`], ruling B344).
pub const LADDER_HEAD_ROWS: usize = 2;

/// ★ THE LADDER HEAD (S4a; S4d kept it when the bed table it rode in retired) — THE EYE'S ROW: the band table's row the shader
/// reads each pixel's height over the LADDER RADIUS from (`ladder_fade.wesl`'s `pixel_over_ladder`: the rock record's contacts
/// stand over it) — the eye's height over that radius, exact on the CPU (the shader adds the pixel's own height over the eye's,
/// so no planet-scale number crosses into `f32`) — then (slice V4, `crate::narrow_river`) the wind's speed under the eye (m/s:
/// the narrower rivers' coat's roughness) and a narrower river's depth at a full share (metres), and a one that says the row
/// is written.
///
/// **Example.** The eye 6 347 900 m from the home planet's centre, its ladder radius 6 347 000 m: the row reads 900 m, and a
/// pixel 30 m under the eye stands 870 m over the ladder radius.
#[must_use]
pub fn ladder_head_row(
    eye_r_m: f64,
    ladder_r_m: f64,
    wind_m_s: f64,
    river_depth_m: f64,
) -> [f32; 4] {
    [
        (eye_r_m - ladder_r_m) as f32,
        wind_m_s as f32,
        river_depth_m as f32,
        1.0,
    ]
}

/// ★ THE WIND UNDER THE EYE (ruling B344; the ladder head's second row): its vector in this frame's render space (m/s, along the
/// sea's plane: `crate::chunks::sea_wind_at`'s), and a one that says the row is written — the narrower rivers' surface reads
/// the waves the sea's spectrum draws under it (`ladder_fade.wesl`'s `sea_waves`), as the top draws a wider river's.
#[must_use]
pub fn ladder_wind_row(wind_render: [f64; 3]) -> [f32; 4] {
    [
        wind_render[0] as f32,
        wind_render[1] as f32,
        wind_render[2] as f32,
        1.0,
    ]
}

/// ★ A GROUND KIND (ruling B220): a material, or the ground under a life form's plants, or (ruling B221) the mud — its byte
/// the kind id the shader's tables read (`crate::ground_lattice::KINDS`: the materials, then the forms, then the mud).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundKind {
    Material(Material),
    Plants(LifeForm),
    Mud,
    SandWet,
    /// The mosses a saturated soil holds where its plants stand.
    PlantWet,
    /// A beach of shell and limestone grains.
    SandCarbonate,
    /// A beach of basalt's grains.
    SandDark,
    /// A beach of pebbles.
    Shingle,
    /// The fallen broad leaves of a forest floor (ruling B232; placed by no law yet).
    LitterBroadleaf,
    /// The fallen needles of a conifers' floor (ruling B232; placed by no law yet).
    LitterNeedle,
    /// ★ THE SEA FLOOR'S SEDIMENTS (rulings B333–B335, `crate::sea_floor`): the terrigenous sand over the mud line, the mud
    /// under it, the carbonate sand of a warm sea's photic floor.
    SeaSand,
    SeaMud,
    SeaCarbonate,
}

impl GroundKind {
    /// The kind's id (`crate::ground_lattice::plant_kind` for the plants).
    #[must_use]
    pub const fn id(self) -> u8 {
        match self {
            GroundKind::Material(m) => m as u8,
            GroundKind::Plants(f) => crate::ground_lattice::plant_kind(f) as u8,
            GroundKind::Mud => crate::ground_lattice::MUD_KIND as u8,
            GroundKind::SandWet => crate::ground_lattice::SAND_WET_KIND as u8,
            GroundKind::PlantWet => crate::ground_lattice::PLANT_WET_KIND as u8,
            GroundKind::SandCarbonate => crate::ground_lattice::SAND_CARBONATE_KIND as u8,
            GroundKind::SandDark => crate::ground_lattice::SAND_DARK_KIND as u8,
            GroundKind::Shingle => crate::ground_lattice::SHINGLE_KIND as u8,
            GroundKind::LitterBroadleaf => crate::ground_lattice::LITTER_BROADLEAF_KIND as u8,
            GroundKind::LitterNeedle => crate::ground_lattice::LITTER_NEEDLE_KIND as u8,
            GroundKind::SeaSand => crate::ground_lattice::SEA_SAND_KIND as u8,
            GroundKind::SeaMud => crate::ground_lattice::SEA_MUD_KIND as u8,
            GroundKind::SeaCarbonate => crate::ground_lattice::SEA_CARBONATE_KIND as u8,
        }
    }

    /// The kind's law colour.
    #[must_use]
    pub const fn law_colour(self) -> [f64; 3] {
        match self {
            GroundKind::Material(m) => LAW_COLOUR[m as usize],
            GroundKind::Plants(f) => PLANT_LAW_COLOUR[f as usize],
            GroundKind::Mud => MUD_LAW_COLOUR,
            GroundKind::SandWet => SAND_WET_LAW_COLOUR,
            GroundKind::PlantWet => PLANT_WET_LAW_COLOUR,
            GroundKind::SandCarbonate => SAND_CARBONATE_LAW_COLOUR,
            GroundKind::SandDark => SAND_DARK_LAW_COLOUR,
            GroundKind::Shingle => SHINGLE_LAW_COLOUR,
            GroundKind::LitterBroadleaf => LITTER_BROADLEAF_LAW_COLOUR,
            GroundKind::LitterNeedle => LITTER_NEEDLE_LAW_COLOUR,
            GroundKind::SeaSand => SEA_SAND_LAW_COLOUR,
            GroundKind::SeaMud => crate::sea_floor::SEA_MUD_LAW_COLOUR,
            GroundKind::SeaCarbonate => crate::sea_floor::SEA_CARBONATE_LAW_COLOUR,
        }
    }
}

/// ★ LOAM'S POROSITY (Clapp & Hornberger 1978, Water Resour. Res. 14(4), Table 2: the loam class's 0.451), the soil the
/// wet ground's law reads every soil as (ruling B221, `vd_terrain::substance::SOIL_K_SAT_M_DAY`'s class) — a NAMED Earth
/// calibration.
pub const LOAM_POROSITY: f64 = 0.451;

/// ★ A WET SOIL'S DARKENING (ruling B221; Lagarde 2013, "Water drop 3b", the surface design §6.3 item 9): its diffuse
/// albedo times `lerp(1, 0.2, porosity)` when wet through.
pub const WET_DARKENING: f64 = 1.0 - 0.8 * LOAM_POROSITY;

/// ★ THE MUD'S LAW COLOUR (ruling B221): the moderate soil's wet through ([`WET_DARKENING`]), in the law colours'
/// thousandths — the import manifest's target (a test holds them equal, and to the darkening).
pub const MUD_LAW_COLOUR: [f64; 3] = [0.144, 0.088, 0.048];

/// ★ SAND'S POROSITY (Clapp & Hornberger 1978, Table 2: the sand class's 0.395) — a NAMED Earth calibration.
pub const SAND_POROSITY: f64 = 0.395;

/// ★ THE WET SWASH SAND'S LAW COLOUR (the beach lines): the sand's wet through (Lagarde 2013's `lerp(1, 0.2, porosity)` at
/// [`SAND_POROSITY`]), in the law colours' thousandths — the import manifest's target (a test holds them equal, and to the
/// darkening).
pub const SAND_WET_LAW_COLOUR: [f64; 3] = [0.161, 0.135, 0.094];

/// ★ THE WET GROUND'S MOSSES' LAW COLOUR: bog moss (*Sphagnum*) fresh and wet as it grows — Salko et al. 2023 (Mendeley
/// doi:10.17632/wm5fcxdmzd.3), nine species of ten samples each at 87–99 % water, each species weighed alike, folded as
/// the law colours are (`docs/investigation/2026-11-09/shore_kinds_sources.md` §1a). A NAMED Earth calibration.
pub const PLANT_WET_LAW_COLOUR: [f64; 3] = [0.053, 0.045, 0.009];

/// ★ THE CARBONATE SAND'S LAW COLOUR: its grains are the limestone's (a beach's sand keeps its source rocks' signal,
/// `shore_kinds_sources.md` §3), so limestone's law colour; a warm sea's shell and coral sand has no measured spectrum
/// (§1b: the inferred candidate [0.600, 0.575, 0.530] awaits a spectrum or the owner's word) and draws at it until then.
pub const SAND_CARBONATE_LAW_COLOUR: [f64; 3] = LAW_COLOUR[Material::Limestone as usize];

/// ★ THE DARK SAND'S LAW COLOUR: basaltic black sand — one sample, SSHADE `SPECTRUM_LM_20220422_LM17` (Mandon & Beck 2018,
/// the Vík beach, dry), folded as the law colours are (§1c). A NAMED Earth calibration; a finer basalt sand reads brighter.
pub const SAND_DARK_LAW_COLOUR: [f64; 3] = [0.040, 0.038, 0.038];

/// ★ THE SEA SAND'S LAW COLOUR (rulings B333–B335): the land's sand under Lekner & Dorf's wet law (`crate::sea_floor::
/// sea_sand_colour`, a test holds them equal) — Zhang & Voss 2006's lower bound for a natural sand under the water.
pub const SEA_SAND_LAW_COLOUR: [f64; 3] = [0.146982, 0.124751, 0.090114];

/// ★ THE SHINGLE'S LAW COLOUR: a pebble is its source rock (no shingle spectrum exists, §1d), so the mixed rocks' — the
/// weathered rock face's law colour; each place's own rock owed.
pub const SHINGLE_LAW_COLOUR: [f64; 3] = LAW_COLOUR[Material::WeatheredRockFace as usize];

/// ★ THE BROAD-LEAF LITTER'S LAW COLOUR (ruling B232): fallen broad leaves as measured on the floor — ECOSTRESS 1.0 (UCSB,
/// ASD, bidirectional) `Misc Leaf Litter` LL-1-87y and LL-2-89z (Harvard Forest, Massachusetts) and `Quercus sp. litter`
/// VH318–VH320 (Sierra Nevada), each spectrum weighed alike, folded as the law colours are (`docs/investigation/2026-11-03/
/// ground_law_colours.md` §7). splib07a holds no leaf litter (its "dried" leaves are oven-dried green ones). A NAMED Earth
/// calibration.
pub const LITTER_BROADLEAF_LAW_COLOUR: [f64; 3] = [0.291, 0.211, 0.124];

/// ★ THE NEEDLE LITTER'S LAW COLOUR (ruling B232): dead dry conifer needles — ECOSTRESS 1.0 (UCSB, ASD) `dry needles` of
/// *Abies concolor* VH325–VH327, *Pinus lambertiana* VH328–VH330, *P. ponderosa* VH322–VH324 and *P. coulteri* VH339–VH341
/// (the last from dead trees), each spectrum weighed alike, folded as the law colours are (`ground_law_colours.md` §7). splib07a
/// holds no dead needles; the records do not say the needles lay on the floor — the nearest measured litter, MARKED. A NAMED
/// Earth calibration.
pub const LITTER_NEEDLE_LAW_COLOUR: [f64; 3] = [0.225, 0.136, 0.076];

/// ★ THE GROUND A WATER TABLE TURNS TO MUD (ruling B221): the fine-grained cover — the four soils and the alluvium; the
/// sand, the gravel, the salt, the snow, the ice and the regolith keep their kind.
pub const MUD_FROM: [Material; 5] = [
    Material::SoilYoung,
    Material::Soil,
    Material::SoilDeveloped,
    Material::SoilWeathered,
    Material::Alluvium,
];

/// The material grid's texels a side over a piece: sixteen over its own columns' extent `[−½, CHUNK_EDGE − ½]`, and a
/// margin texel each side for the filter's reach.
pub const MATERIAL_TEXELS: usize = 18;
/// The piece's own columns a material texel spans: its edge over sixteen (3.875). Texel `t` stands at the own column
/// `MATERIAL_STEP·(t − ½) − ½`.
pub const MATERIAL_STEP: f64 = CHUNK_EDGE as f64 / (MATERIAL_TEXELS - 2) as f64;

/// ★ ONE NODE AS THE DRAWING READS IT: land with its exposure, its rock composition (summing to one: its province's bare
/// rock, or the record's outcrop over its own ground, or a far cell's mean) and its cover's shares (the non-rock kinds,
/// summing to `1 − exposure`), or water.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "a node's draw is kept by value in the book's map and copied round a texel; a box would allocate per node"
)]
pub enum NodeDraw {
    Land {
        exposure: f64,
        rock: [f64; ROCK_MATERIALS],
        cover: [f64; MATERIALS],
        /// ★ THE PLANTS (S7, ruling B220): their share of the ground and their life form (`vd_terrain::substance::LifeForm`'s
        /// byte); nought and bare where the body carries no life or the record has not come.
        plant: f64,
        form: u8,
        /// ★ THE WET GROUND (ruling B221): the node's soil depth, m (nought with none), and its season's recharge, m a day
        /// (nought where none passes or no season is read).
        soil_m: f64,
        recharge: f64,
        /// ★ THE FOREST FLOOR (ruling B274): the broad-leaf litter's, the needle litter's and the moss's shares of the ground by
        /// their laws (`vd_terrain::substance::CoverClimate::floor`), drawn in place of a forest's leaf-green kind; nought off
        /// the forests and under `VD_FOREST_FLOOR=0`.
        floor: [f64; 3],
    },
    Water,
}

/// ★ THE FAR CANOPY'S RUN CONTROL (ruling B398 step 4): `VD_FAR_CANOPY=0` draws the far texels' plants as before it (the far shares'
/// cover law past the row square) — a bench's control for the pictures' "before", never the product's.
#[must_use]
pub fn far_canopy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_CANOPY").is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE LANDSLIDES' ROCK PLACED OVER THE FINE CELLS (rulings B375–B376, the owner: "Yes, finish it"): the node law's bare share
/// (`vd_terrain::substance::landslide_bare_share` over the climate's production) placed over the 16 m cells by the soil's potential,
/// the crowns on what it leaves — THE DEFAULT; `VD_BENCH_ROCK_LANDSLIDE=0` the control (B362's one soil: the 16 m law's own line).
#[must_use]
pub fn landslide_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_BENCH_ROCK_LANDSLIDE").is_ok_and(|v| v.trim() == "0"))
}

/// ★ A NODE'S BARE SHARE (rulings B375–B376): the node law's own rock shares (`vd_terrain::substance::node` — the landslides' share
/// over the climate's production, the threshold slope whole; ice, salt and regolith their own). `None` for water or a row not held.
#[must_use]
pub fn landslide_bare(ctx: &Context<'_>, node: u32) -> Option<f64> {
    let Ground::Land(n) = vd_terrain::substance::node(ctx, node, None)? else {
        return None;
    };
    Some(
        n.shares[..ROCK_MATERIALS]
            .iter()
            .map(|&x| f64::from(x))
            .sum::<f64>()
            / f64::from(SHARE_ONE),
    )
}

/// The drawing's summary of the generator's answer for a node (no plants).
#[must_use]
pub fn node_draw(ground: Ground) -> NodeDraw {
    node_draw_with(ground, None)
}

/// The drawing's summary of a node with its plants' cover (S7, ruling B220).
#[must_use]
pub fn node_draw_with(ground: Ground, plants: Option<vd_terrain::substance::Cover>) -> NodeDraw {
    node_draw_wet(ground, plants, 0.0)
}

/// The drawing's summary of a node with its plants' cover and its season's recharge, m a day (ruling B221).
#[must_use]
pub fn node_draw_wet(
    ground: Ground,
    plants: Option<vd_terrain::substance::Cover>,
    recharge: f64,
) -> NodeDraw {
    let Ground::Land(node) = ground else {
        return NodeDraw::Water;
    };
    let one = f64::from(SHARE_ONE);
    let share = node.shares.map(|s| f64::from(s) / one);
    let province = bare_rock(node.province);
    let mut rock = [0.0; ROCK_MATERIALS];
    for (r, p) in rock.iter_mut().zip(province) {
        *r = f64::from(p) / one;
    }
    let mut cover = share;
    cover[..ROCK_MATERIALS].fill(0.0);
    NodeDraw::Land {
        exposure: share[..ROCK_MATERIALS].iter().sum(),
        rock,
        cover,
        plant: plants.map_or(0.0, |c| c.share.to_f64()),
        form: plants.map_or(0, |c| c.form as u8),
        soil_m: node.soil_m.map_or(0.0, vd_terrain::Gf::to_f64),
        recharge,
        floor: [0.0; 3],
    }
}

/// ★ THE NODES A REALM'S PIECES HAVE READ, per artifact digest, and the body words each realm's laws read — shared by the
/// builders; a node is computed once per digest (its rows never change), and `None` (a row not held) is never kept.
#[derive(Debug, Default)]
pub struct NodeBook {
    store: Mutex<NodeStore>,
    /// ★ AND THE WET GROUND'S INDEX PLANES (ruling B221, [`crate::wet::WetPlanes`]), per realm, ground and 16 m tile.
    wet: crate::wet::WetPlanes,
    /// ★ AND THE GULLY SNOW'S DEPOSIT PLANES (ruling B281, [`crate::snow_deposit::SnowPlanes`]), per realm, ground, 128 m tile
    /// and line.
    snow: crate::snow_deposit::SnowPlanes,
    /// ★ AND THE ROCK RECORD'S DECODED TILES (S4a, [`crate::outcrop::RecordBook`]).
    pub records: crate::outcrop::RecordBook,
}

#[derive(Debug, Default)]
struct NodeStore {
    words: BTreeMap<RealmId, SubstanceWords>,
    /// ★ Each realm's snow line (its three words over the ladder radius) and the band's gain (ruling B281's deposit).
    snow: BTreeMap<RealmId, [f64; 4]>,
    nodes: BTreeMap<RealmId, ([u64; 2], BTreeMap<u32, NodeDraw>)>,
}

impl NodeBook {
    /// State a realm's words (its charter's air, the landscape's time).
    pub fn set_words(&self, realm: RealmId, words: SubstanceWords) {
        self.lock().words.insert(realm, words);
    }

    /// A realm's words, if stated.
    #[must_use]
    pub fn words(&self, realm: RealmId) -> Option<SubstanceWords> {
        self.lock().words.get(&realm).copied()
    }

    /// ★ State a realm's snow line and the band's gain (ruling B281): `[base, per sin², per |sin|, gain]`, the line's heights
    /// over the ladder radius; `None` forgets it (no line drawn).
    pub fn set_snow(&self, realm: RealmId, snow: Option<[f64; 4]>) {
        let mut store = self.lock();
        match snow {
            Some(s) => store.snow.insert(realm, s),
            None => store.snow.remove(&realm),
        };
    }

    /// A realm's snow line and gain, if stated.
    #[must_use]
    pub fn snow(&self, realm: RealmId) -> Option<[f64; 4]> {
        self.lock().snow.get(&realm).copied()
    }

    /// Forget a realm's nodes and words.
    pub fn forget(&self, realm: RealmId) {
        let mut store = self.lock();
        store.words.remove(&realm);
        store.snow.remove(&realm);
        store.nodes.remove(&realm);
    }

    /// How many of `nodes` the realm's book does not hold for the artifact `digest` (a piece's work still to do).
    fn missing(&self, realm: RealmId, digest: [u64; 2], nodes: &[u32]) -> usize {
        let store = self.lock();
        let held = store.nodes.get(&realm).filter(|(d, _)| *d == digest);
        nodes
            .iter()
            .filter(|n| held.is_none_or(|(_, m)| !m.contains_key(n)))
            .count()
    }

    /// How many nodes a realm holds (a reading).
    #[must_use]
    pub fn held(&self, realm: RealmId) -> usize {
        self.lock().nodes.get(&realm).map_or(0, |(_, m)| m.len())
    }

    /// The draws of `nodes` on the artifact `digest` of `realm`: those kept, the rest computed by `compute` (outside the
    /// lock) and kept where it answers with its word `true` (a draw answered `false` is used this once: it waits on data
    /// still coming, S5b's record tiles round the node).
    fn draws(
        &self,
        realm: RealmId,
        digest: [u64; 2],
        nodes: &[u32],
        compute: &dyn Fn(u32) -> Option<(NodeDraw, bool)>,
    ) -> BTreeMap<u32, NodeDraw> {
        let mut out = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let store = self.lock();
            let held = store.nodes.get(&realm).filter(|(d, _)| *d == digest);
            for &n in nodes {
                match held.and_then(|(_, m)| m.get(&n)) {
                    Some(d) => {
                        out.insert(n, *d);
                    }
                    None => missing.push(n),
                }
            }
        }
        let mut fresh: Vec<(u32, NodeDraw)> = Vec::with_capacity(missing.len());
        for n in missing {
            match compute(n) {
                Some((d, true)) => fresh.push((n, d)),
                Some((d, false)) => {
                    out.insert(n, d);
                }
                None => {}
            }
        }
        if !fresh.is_empty() {
            let mut store = self.lock();
            let entry = store
                .nodes
                .entry(realm)
                .or_insert_with(|| (digest, BTreeMap::new()));
            if entry.0 != digest {
                *entry = (digest, BTreeMap::new());
            }
            for (n, d) in fresh {
                entry.1.insert(n, d);
                out.insert(n, d);
            }
        }
        out
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, NodeStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// ★ ONE TEXEL'S WORDS before they are packed: the cover's and the rock's mean law colours (linear), the exposure, the
/// textured kinds and their shares within their group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TexelWords {
    pub cover: [f64; 3],
    pub exposure: f64,
    pub rock: [f64; 3],
    pub rock_share: f64,
    pub cover_share: f64,
    pub rock_kind: Material,
    pub cover_kind: GroundKind,
    /// ★ EACH CLASS'S SECOND KIND (ruling B217, textures' step two) and the strongest's share of the two (one, the second the
    /// first, where the class holds one kind): the shader shows the two, each by its texture's height, in that split.
    pub rock_kind2: Material,
    pub rock_split: f64,
    pub cover_kind2: GroundKind,
    pub cover_split: f64,
    /// ★ THE PLANTS (ruling B220): their share of the ground (the nodes' mean) and their dominant life form.
    pub plant: f64,
    pub form: u8,
    /// ★ THE WET SHARE (ruling B221): the share of the texel's ground whose soil a season's water table stands in.
    pub wet: f64,
    /// ★ THE WET ROCK (B220 step two): the share of the texel's ground that is rock the swash wets — the shader darkens the
    /// rock there by Lekner & Dorf's law and smooths it by the water's gloss (`crate::wet::LEKNER_DORF`).
    pub rock_wet: f64,
    /// ★ THE CANOPY (T2a, the forest design §10): the trees' crowns' cover of the texel's ground — under the canopy law (B297)
    /// the law's own crowns' share ([`crate::ecotone::CROWN_COVER`], B360: the floor's litter under them is the herbs' and the
    /// mosses' too since B325), else the forest floor's shares — and the broad-leaf share of it; the ground's shader draws the
    /// far forest's canopy term from them.
    pub canopy: f64,
    pub broad: f64,
    /// The crowns' species group, one more than `crate::ecotone::species_group` (nought: none named; the broad-leaf share
    /// stands).
    pub group: u8,
    /// ★ The stand's trunk space over its crowns' depth (B302, `crate::ecotone::trunk_space`; nought where none is named).
    pub trunk: f64,
    /// ★ THE GRASS'S WORD (the grass design §5, B311): the grass's share of the texel's cover as the ground draws it (the
    /// living grass kind's composite: soil-limited, the wet share's mosses and the beach out) and the open ground's own green
    /// (`crate::ecotone::OPEN_GREEN`: Cai's share between the crowns, the clumps' height and density) — the ground hands the
    /// grass to the clumps near the eye and folds them back by the view's gap far.
    pub grass: f64,
    pub grass_green: f64,
    /// ★ The grass's green seasons (B315, `crate::ecotone::GRASS_SEASONS`: bit `s` the record's season `s`); every season where
    /// the texel's plants carry none (the far fold's shares: a NAMED INTERIM, green all year until they carry the seasons).
    pub grass_seasons: u16,
}

/// The canopy word's trunk byte's whole ([`TexelWords::trunk`]): a 40 m tree with an 8 m crown.
pub const TRUNK_SPACE_MAX: f64 = 4.0;

/// ★ TODAY'S PAINT as words: no node exposure, the weathered rock face by the slope and the moderate soil, each whole.
pub const TODAY: TexelWords = TexelWords {
    cover: LAW_COLOUR[Material::Soil as usize],
    exposure: 0.0,
    rock: LAW_COLOUR[Material::WeatheredRockFace as usize],
    rock_share: 1.0,
    cover_share: 1.0,
    rock_kind: Material::WeatheredRockFace,
    cover_kind: GroundKind::Material(Material::Soil),
    rock_kind2: Material::WeatheredRockFace,
    rock_split: 1.0,
    cover_kind2: GroundKind::Material(Material::Soil),
    cover_split: 1.0,
    plant: 0.0,
    form: 0,
    wet: 0.0,
    rock_wet: 0.0,
    canopy: 0.0,
    broad: 0.0,
    group: 0,
    trunk: 0.0,
    grass: 0.0,
    grass_green: 0.0,
    grass_seasons: 0,
};

/// The rock kind a land texel draws where its outcrop holds no bedrock ([`texel_words_plants`]): the weathered face (today's).
const NO_BEDROCK: usize = Material::WeatheredRockFace as usize;

/// The mean law colour of a composition (each kind `k`'s colour `colour(k)`) and its strongest kind (ties to the lower)
/// with its share of the composition's whole; `None` for an empty composition.
fn mean_and_strongest(
    comp: &[f64],
    colour: impl Fn(usize) -> [f64; 3],
) -> Option<([f64; 3], usize, f64)> {
    let total: f64 = comp.iter().sum();
    if total <= 1e-9 {
        return None;
    }
    let mut mean = [0.0; 3];
    let mut best = 0;
    for (k, &w) in comp.iter().enumerate() {
        for (c, l) in mean.iter_mut().zip(colour(k)) {
            *c += w * l / total;
        }
        if w > comp[best] {
            best = k;
        }
    }
    Some((mean, best, comp[best] / total))
}

/// A composition's second-strongest kind (ties to the lower) and the strongest's share of the two; the strongest itself and
/// one where it holds one kind.
fn second(comp: &[f64], best: usize) -> (usize, f64) {
    let mut next: Option<usize> = None;
    for (k, &w) in comp.iter().enumerate() {
        if k != best && w > 1e-9 && next.is_none_or(|n| w > comp[n]) {
            next = Some(k);
        }
    }
    match next {
        Some(n) => {
            let (a, b) = (comp[best], comp[n]);
            (n, a / (a + b))
        }
        None => (best, 1.0),
    }
}

/// The kinds after the plants in their order (`crate::ground_lattice::EXTRA_WORDS`'): the mud, the wet swash sand, the
/// wet ground's plants, the carbonate, the dark sand, the shingle and the two litters.
const EXTRA_KINDS: [GroundKind; 11] = [
    GroundKind::Mud,
    GroundKind::SandWet,
    GroundKind::PlantWet,
    GroundKind::SandCarbonate,
    GroundKind::SandDark,
    GroundKind::Shingle,
    GroundKind::LitterBroadleaf,
    GroundKind::LitterNeedle,
    GroundKind::SeaSand,
    GroundKind::SeaMud,
    GroundKind::SeaCarbonate,
];

/// The cover's kinds in their order: the soils (the materials past the rocks), then each life form's plants, then the
/// [`EXTRA_KINDS`].
const COVER_KINDS: usize = MATERIALS - ROCK_MATERIALS + LIFE_FORMS + EXTRA_KINDS.len();

/// The cover's kind `k` ([`COVER_KINDS`]' order).
fn cover_kind(k: usize) -> GroundKind {
    let plants_end = MATERIALS - ROCK_MATERIALS + LIFE_FORMS;
    if k >= plants_end {
        return EXTRA_KINDS[(k - plants_end).min(EXTRA_KINDS.len() - 1)];
    }
    Material::ALL.get(ROCK_MATERIALS + k).map_or_else(
        || GroundKind::Plants(LifeForm::ALL[k + ROCK_MATERIALS - MATERIALS]),
        |m| GroundKind::Material(*m),
    )
}

/// The place of a kind after the plants in the cover's order ([`cover_kind`]'s inverse for them).
fn extra_index(kind: GroundKind) -> usize {
    let plants_end = MATERIALS - ROCK_MATERIALS + LIFE_FORMS;
    plants_end + EXTRA_KINDS.iter().position(|k| *k == kind).unwrap_or(0)
}

/// ★ A TEXEL'S WORDS from the nodes around it, each with its bilinear weight: water and unheld nodes take no part (their
/// weight goes to the others); with no land node, [`TODAY`]. No wet ground ([`texel_words_wet`]).
#[must_use]
pub fn texel_words(around: &[(f64, Option<NodeDraw>)]) -> TexelWords {
    texel_words_wet(around, 0.0)
}

/// ★ [`texel_words`] WITH THE TEXEL'S WET SHARE (ruling B221): the share `wet` of the soils the plants leave turns to mud.
#[must_use]
pub fn texel_words_wet(around: &[(f64, Option<NodeDraw>)], wet: f64) -> TexelWords {
    texel_words_shore(around, wet, crate::wet::Beach::default(), false)
}

/// ★ [`texel_words_wet`] WITH THE TEXEL'S SHORE (the beach lines, `crate::wet::Shore`): the shares of its ground the beach
/// takes, out of its whole cover in its own proportions — THE SAND BY ITS SOURCE (`docs/investigation/2026-11-09/
/// shore_kinds_sources.md` §2–§3): a beach's sand keeps its source rocks' signal, so the basalt's share of the coast's rocks
/// is dark sand, the limestone's carbonate and the rest the pale quartz sand (the dry and its wet swash); on a `warm` sea
/// (the carbonate factory's, `crate::wet::CARBONATE_FACTORY_MIN_C`) the whole sand is carbonate; the shingle on its
/// steeper face; and the rock the swash wets ([`TexelWords::rock_wet`]).
#[must_use]
pub fn texel_words_shore(
    around: &[(f64, Option<NodeDraw>)],
    wet: f64,
    shore: crate::wet::Beach,
    warm: bool,
) -> TexelWords {
    texel_words_plants(
        around,
        wet,
        (shore, crate::wet::SeaTexel::default()),
        warm,
        None,
        None,
    )
}

/// ★ [`texel_words_shore`] WITH THE TEXEL'S OWN PLANTS (the ecotone bench's switch, `crate::ecotone`): each life form's
/// plants' share of the texel's ground in place of its nodes' blend; `None` draws the nodes' (today's).
#[must_use]
pub fn texel_words_plants(
    around: &[(f64, Option<NodeDraw>)],
    wet: f64,
    (shore, sea): (crate::wet::Beach, crate::wet::SeaTexel),
    warm: bool,
    plants: Option<crate::ecotone::Forms>,
    bare: Option<f64>,
) -> TexelWords {
    let crate::wet::Beach {
        dry,
        swash,
        shingle,
        rock_wet,
    } = shore;
    let mut weight = 0.0;
    let mut exposure = 0.0;
    let mut rock = [0.0; ROCK_MATERIALS];
    let mut cover = [0.0; MATERIALS];
    let (mut plant, mut forms) = (0.0, [0.0f64; 7]);
    // The forest floor's kinds (ruling B274; the ecotone bench's own below): the broad-leaf litter, the needle litter and the
    // moss, shares of the ground as the plants'.
    let mut floor = [0.0f64; 3];
    for (w, d) in around {
        if let Some(NodeDraw::Land {
            exposure: e,
            rock: r,
            cover: c,
            plant: p,
            form: f,
            floor: fl,
            ..
        }) = d
        {
            for (acc, v) in floor.iter_mut().zip(fl) {
                *acc += w * v;
            }
            plant += w * fl.iter().sum::<f64>();
            weight += w;
            exposure += w * e;
            plant += w * p;
            forms[usize::from(*f).min(6)] += w * p;
            for (acc, v) in rock.iter_mut().zip(r) {
                *acc += w * v;
            }
            for (acc, v) in cover.iter_mut().zip(c) {
                *acc += w * v;
            }
        }
    }
    // (The ecotone bench's floor switch: its own forms and floor in place of the nodes'.) ★ B360: and the crowns' own cover
    // and broad-leaf share where the canopy law ran ([`crate::ecotone::CROWN_COVER`]) — the floor under them is no measure of them.
    let crowns = plants.map(|own| {
        (
            own[crate::ecotone::CROWN_COVER],
            own[crate::ecotone::CROWN_BROAD],
        )
    });
    if let Some(own) = plants {
        for (f, o) in forms.iter_mut().zip(&own) {
            *f = o * weight;
        }
        for (f, o) in floor.iter_mut().zip(&own[LIFE_FORMS..]) {
            *f = o * weight;
        }
        plant = forms.iter().sum::<f64>() + floor.iter().sum::<f64>();
    }
    // (The bench's soil switch, `crate::ecotone::soil_on`: the texel's own bare share; its soils keep their proportions over
    // the rest, the moderate soil where its nodes hold none.)
    if let Some(b) = bare {
        let held: f64 = cover[ROCK_MATERIALS..].iter().sum();
        let want = (1.0 - b).clamp(0.0, 1.0) * weight;
        if held > 1e-9 {
            for c in &mut cover[ROCK_MATERIALS..] {
                *c *= want / held;
            }
        } else {
            cover[Material::Soil.index()] = want;
        }
        exposure = b.clamp(0.0, 1.0) * weight;
    }
    // ★ A TEXEL WHOLLY OVER THE SEA FLOOR (rulings B333–B335): no land node, its ground the sea's own — today's words (the
    // weathered face its rock: no province names it) with the floor's sediment as its cover and its bare rock as its exposure.
    // (MEASURED before: the weathered face written into the province rocks' array overran it, and every all-water texel's
    // worker panicked — 2 577 pieces never built.)
    if weight <= 0.0 && sea.share > 0.0 {
        let f = sea.floor;
        let mut comp = [0.0; COVER_KINDS];
        comp[extra_index(GroundKind::SeaSand)] = f.sand;
        comp[extra_index(GroundKind::SeaMud)] = f.mud;
        comp[extra_index(GroundKind::SeaCarbonate)] = f.carbonate;
        let Some((cover, best, cover_share)) =
            mean_and_strongest(&comp, |k| cover_kind(k).law_colour())
        else {
            return TexelWords {
                exposure: f.rock,
                ..TODAY
            };
        };
        let (next, cover_split) = second(&comp, best);
        return TexelWords {
            cover,
            exposure: f.rock,
            cover_share,
            cover_kind: cover_kind(best),
            cover_kind2: cover_kind(next),
            cover_split,
            ..TODAY
        };
    }
    // No land node: today's words (the sea's own ground is drawn above).
    if weight <= 0.0 {
        return TODAY;
    }
    // ★ A LAND WHOSE OUTCROP HOLDS NO BEDROCK (2026-12-14, the 3 000 km view's plain stair-steps; B227, B233): the record's outcrop
    // rule names a till's or a talus' gravel, an ejecta's regolith or an evaporite's salt where no bedrock reaches the ground, and
    // the bedrock composition is then empty — MEASURED: the far shares' rock planes nought over land and plants at every far cell
    // of the home planet's till plains, and their near nodes alike, so the whole texel (its cover, plants and canopy) was drawn as
    // today's paint (`TODAY`), a block of soil with no forest at every rung past the on-foot one. Its land is drawn as land: only
    // the bare share's kind is unnamed here, the weathered face its stand-in — a NAMED INTERIM until the outcrop's gravel, salt and
    // regolith join the rock composition the nodes and the far shares carry (the on-foot drawing reads the record's own bands).
    let (rock_colour, rock_kind, rock_share) = mean_and_strongest(&rock, |k| LAW_COLOUR[k])
        .unwrap_or((TODAY.rock, NO_BEDROCK, 1.0));
    // ★ THE PLANTS ARE COVER KINDS (ruling B220): they take their share of the ground out of the soil-mantled cover (its
    // whole at most), each form by its own plants; the soils keep the rest in their own proportions.
    let soil: f64 = cover[ROCK_MATERIALS..].iter().sum();
    let t = if soil > 1e-9 {
        (plant / soil).min(1.0)
    } else {
        0.0
    };
    let to_plants = if plant > 1e-9 { t * soil / plant } else { 0.0 };
    // ★ THE MUD (ruling B221): the wet share of the fine-grained soils the plants leave. ★ THE WET GROUND'S PLANTS (B220
    // step two's close; Earth's plant laws, ruling B176 Q2): on the saturated share every form's plants give way to the
    // mosses a waterlogged soil holds.
    let wet = wet.clamp(0.0, 1.0);
    let mut comp = [0.0; COVER_KINDS];
    for (k, c) in comp.iter_mut().enumerate() {
        *c = match cover_kind(k) {
            GroundKind::Material(m) if MUD_FROM.contains(&m) => {
                cover[m.index()] * (1.0 - t) * (1.0 - wet)
            }
            GroundKind::Material(m) => cover[m.index()] * (1.0 - t),
            GroundKind::Plants(f) => forms[f as usize] * to_plants * (1.0 - wet),
            GroundKind::PlantWet => plant * to_plants * wet + floor[2] * to_plants * (1.0 - wet),
            GroundKind::LitterBroadleaf => floor[0] * to_plants * (1.0 - wet),
            GroundKind::LitterNeedle => floor[1] * to_plants * (1.0 - wet),
            GroundKind::Mud => {
                MUD_FROM.iter().map(|m| cover[m.index()]).sum::<f64>() * (1.0 - t) * wet
            }
            // ★ THE LITTERS (ruling B232): no law places them yet (the floor's litter law, B230, is benched first).
            GroundKind::SandWet
            | GroundKind::SandCarbonate
            | GroundKind::SandDark
            | GroundKind::Shingle
            | GroundKind::SeaSand
            | GroundKind::SeaMud
            | GroundKind::SeaCarbonate => 0.0,
        };
    }
    // ★ THE BEACH (the beach lines): its sand (dry and wet swash) and its shingle out of the whole cover, the sand by its
    // source rocks (the coast's basalt dark, its limestone carbonate, the rest pale; a warm sea's all carbonate).
    let beach = dry + swash + shingle;
    if beach > 0.0 {
        let total: f64 = comp.iter().sum();
        let keep = (1.0 - beach).max(0.0);
        let scale = beach.min(1.0) / beach;
        for c in comp.iter_mut() {
            *c *= keep;
        }
        let of = |m: Material| rock[m.index()] / weight;
        let (carbonate, dark) = if warm {
            (1.0, 0.0)
        } else {
            (of(Material::Limestone), of(Material::Basalt))
        };
        let pale = (1.0 - carbonate - dark).max(0.0);
        let sand = (dry + swash) * scale * total;
        comp[Material::Sand.index() - ROCK_MATERIALS] += dry * scale * total * pale;
        comp[extra_index(GroundKind::SandWet)] += swash * scale * total * pale;
        comp[extra_index(GroundKind::SandCarbonate)] += sand * carbonate;
        comp[extra_index(GroundKind::SandDark)] += sand * dark;
        comp[extra_index(GroundKind::Shingle)] += shingle * scale * total;
    }
    // ★ THE SEA FLOOR (rulings B333–B335, `crate::sea_floor`): the texel's ground under the water is the sea's sediment — its
    // share of the texel out of the whole, the rest (the land's and the beach's, over the water) keeping its proportions; the
    // floor's bare rock joins the texel's exposure.
    if sea.share > 0.0 {
        let held: f64 = comp.iter().sum();
        let total = if held > 1e-12 { held } else { weight };
        let keep = (1.0 - sea.share).max(0.0);
        for c in comp.iter_mut() {
            *c *= keep;
        }
        let f = sea.floor;
        let sediment = sea.share * total;
        comp[extra_index(GroundKind::SeaSand)] += sediment * f.sand;
        comp[extra_index(GroundKind::SeaMud)] += sediment * f.mud;
        comp[extra_index(GroundKind::SeaCarbonate)] += sediment * f.carbonate;
        exposure = exposure * keep + sea.share * f.rock * weight;
    }
    let (cover_colour, cover_best, cover_share) =
        mean_and_strongest(&comp, |k| cover_kind(k).law_colour()).unwrap_or((
            TODAY.cover,
            Material::Soil as usize - ROCK_MATERIALS,
            1.0,
        ));
    let (rock_kind2, rock_split) = if rock_kind == NO_BEDROCK {
        (NO_BEDROCK, 1.0)
    } else {
        second(&rock, rock_kind)
    };
    let (cover_next, cover_split) = second(&comp, cover_best);
    TexelWords {
        cover: cover_colour,
        exposure: exposure / weight,
        rock: rock_colour,
        rock_share,
        cover_share,
        rock_kind: Material::ALL[rock_kind],
        cover_kind: cover_kind(cover_best),
        rock_kind2: Material::ALL[rock_kind2],
        rock_split,
        cover_kind2: cover_kind(cover_next),
        cover_split,
        plant: plant / weight,
        // The form most of the texel's plants take (ties to the lower; bare where none grows).
        form: (0..7).fold(0usize, |b, k| if forms[k] > forms[b] { k } else { b }) as u8,
        wet,
        rock_wet: rock_wet.clamp(0.0, 1.0),
        // The crowns' cover: the floor the texel draws (out of its soil-mantled ground, as the plants), whatever the wet
        // ground's mosses take of the floor beneath; the broad-leaf litter's share of it.
        // (B360: the crowns' own share — the trees stand by the canopy law's water, on the rock too — the far term what they draw.)
        canopy: crowns
            .map_or(floor.iter().sum::<f64>() * to_plants / weight, |(c, _)| c)
            .clamp(0.0, 1.0),
        broad: crowns.map_or_else(
            || {
                let f: f64 = floor.iter().sum();
                if f > 1e-12 { floor[0] / f } else { 0.0 }
            },
            |(_, b)| b,
        ),
        // (★ Two kinds' codes, `vd_client::ecotone::StandPair::code`: the heavier's in the low three bits, the second's in the next
        // three.)
        group: plants.map_or(0, |p| {
            p[crate::ecotone::FOREST_CHANCE]
                .round()
                .clamp(0.0, crate::ecotone::TWO_KINDS_MAX) as u8
        }),
        trunk: plants.map_or(0.0, |p| p[crate::ecotone::TRUNK_SPACE].max(0.0)),
        grass: {
            let total: f64 = comp.iter().sum();
            let k = MATERIALS - ROCK_MATERIALS + LifeForm::Grass as usize;
            if total > 1e-12 {
                (comp[k] / total).clamp(0.0, 1.0)
            } else {
                0.0
            }
        },
        // (A far texel's plants are the far fold's shares, which hold no open green: there the sward's own share stands for it — the
        // term's sward then `1 − (1 − q)^1 = q`, within a few hundredths of the near rule's `1 − (1 − g)^(q/g)` — a NAMED INTERIM
        // until the far shares carry the open green, so the grass folds at every rung, B227.)
        grass_seasons: match plants {
            Some(p) if p[crate::ecotone::OPEN_GREEN] > 0.0 => {
                p[crate::ecotone::GRASS_SEASONS] as u16
            }
            _ => u16::MAX,
        },
        grass_green: {
            let open = plants.map_or(0.0, |p| p[crate::ecotone::OPEN_GREEN].clamp(0.0, 1.0));
            if open > 0.0 {
                open
            } else {
                let total: f64 = comp.iter().sum();
                let k = MATERIALS - ROCK_MATERIALS + LifeForm::Grass as usize;
                if total > 1e-12 {
                    (comp[k] / total).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
        },
    }
}

/// sRGB's transfer of a linear value in `[0, 1]`, as a byte (the colour arrays are `Rgba8UnormSrgb`: the card decodes them
/// to linear before it filters).
#[must_use]
pub fn srgb_byte(linear: f64) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

/// A share in `[0, 1]` as a linear byte.
fn unorm(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// ★ A TEXEL'S FOUR PACKED WORDS: `a` the cover's colour (sRGB) and the exposure, `b` the rock's colour (sRGB) and the
/// rock kind's share, `c` the cover kind's share, the rock kind, the cover kind (their [`Material`] indices) and one, `d` the
/// rock's second kind and the split (ruling B217) — never the provinces of the per-pixel beds under the top bit (B220 step
/// three's, retired by ruling B247: no bed at a fixed radius is drawn) — then the cover's second kind and the split.
#[must_use]
pub fn pack(w: &TexelWords) -> [[u8; 4]; 6] {
    let [cr, cg, cb] = w.cover.map(srgb_byte);
    let [rr, rg, rb] = w.rock.map(srgb_byte);
    [
        [cr, cg, cb, unorm(w.exposure)],
        // ★ The rock kind's share is unread since B181: its byte carries the wet rock's share (B220 step two; the plants'
        // share before it, then the soil's wet share), filtered between the texels as the colours are.
        [rr, rg, rb, unorm(w.rock_wet)],
        [
            unorm(w.cover_share),
            w.rock_kind as u8,
            w.cover_kind.id(),
            // One where written (over a half), and the plants' life form in its low bits (ruling B220).
            128 + w.form.min(127),
        ],
        [
            w.rock_kind2 as u8,
            unorm(w.rock_split),
            w.cover_kind2.id(),
            unorm(w.cover_split),
        ],
        // ★ THE FIFTH (T2a): the crowns' cover and its broad-leaf share (filtered between the texels as the colours are).
        [
            unorm(w.canopy),
            unorm(w.broad),
            w.group,
            unorm(w.trunk / TRUNK_SPACE_MAX),
        ],
        // ★ THE SIXTH (the grass design §5): the grass's share of the cover and the open ground's green (filtered between the
        // texels as the colours are); one where written.
        // (★ B315: the green seasons' bits in the two last bytes, read at the nearest texel.)
        [
            unorm(w.grass),
            unorm(w.grass_green),
            (w.grass_seasons & 0xFF) as u8,
            (w.grass_seasons >> 8) as u8,
        ],
    ]
}

/// ★ A PIECE'S MATERIAL WORDS: four levels of `MATERIAL_TEXELS²` texels in rows, as [`pack`] packs them.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialMap {
    pub a: Vec<[u8; 4]>,
    pub b: Vec<[u8; 4]>,
    pub c: Vec<[u8; 4]>,
    pub d: Vec<[u8; 4]>,
    /// ★ The fifth (T2a): the canopy's cover and its broad-leaf share.
    pub e: Vec<[u8; 4]>,
    /// ★ The sixth (the grass design §5): the grass's share of the cover and the open ground's green.
    pub f: Vec<[u8; 4]>,
    /// ★ THE FINE PLANTS WORD (B359, [`crate::ecotone::Field::fine_word`]): one texel a piece column
    /// (`crate::detail::OWN_TEXELS²`, the own level's grid) — the crowns' cover of the ground and the bare rock's share at the
    /// geometry's own resolution, where the material texels' 3.875 columns drew a gully's forest as lobes of a texel's size;
    /// empty where the piece holds none (the shader reads the material words then).
    pub g: Vec<[u8; 4]>,
    /// ★ BUILT BEFORE THE CLIMATE RECORD LANDED on a body that carries life (ruling B220): no plants yet; the piece is built
    /// again once the record is here (`crate::chunks::ChunkGeometry::dry`'s wait).
    pub awaits_climate: bool,
    /// ★ THE CANOPY PLANES THE BUILD WAITS FOR (ruling B379, `crate::canopy_ahead`): the 16 m tiles whose planes it found missing
    /// (read by the 128 m level's law) or made before a neighbour landed; the piece is built again once they are made
    /// (`crate::chunks::ChunkGeometry::canopy_wait`). Empty for a build that read every plane it needed.
    pub canopy_wait: Vec<crate::canopy_ahead::PlaneKey>,
    /// ★ BUILT BEFORE THE FAR RECORD LANDED with a texel that reads the far fold (ruling B398 step 4): its canopy words are the far
    /// canopy's once the record is here, so the piece is built again then (`crate::chunks::ChunkGeometry::far`'s wait).
    pub awaits_far: bool,
}

impl MaterialMap {
    /// Every texel today's paint (a piece with no nodes to read).
    #[must_use]
    pub fn today() -> MaterialMap {
        let [a, b, c, d, e, f] = pack(&TODAY);
        let n = MATERIAL_TEXELS * MATERIAL_TEXELS;
        MaterialMap {
            a: vec![a; n],
            b: vec![b; n],
            c: vec![c; n],
            d: vec![d; n],
            e: vec![e; n],
            f: vec![f; n],
            g: Vec::new(),
            awaits_climate: false,
            canopy_wait: Vec::new(),
            awaits_far: false,
        }
    }
}

/// The four nodes around a texel of the piece `(face, rung, x, y)` — texel `(tx, ty)` stands at the piece's own column
/// `MATERIAL_STEP·(t − ½) − ½` — each with its bilinear weight.
#[must_use]
pub fn texel_nodes(
    lattice: &MacroLattice,
    (face, rung, x, y): (Face, u8, i32, i32),
    (tx, ty): (usize, usize),
) -> [(f64, u32); 4] {
    let edge = CHUNK_EDGE as f64;
    let scale = f64::from(1u32 << rung) / f64::from(lattice.cells_per_node);
    let at = |c: i32, t: usize| -> (i64, f64) {
        // The texel's centre in rung-0 cells, `(column + ½)·2^rung`, in nodes from the first node's centre.
        let column_half = edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5);
        let n = column_half * scale - 0.5;
        (n.floor() as i64, n - n.floor())
    };
    let ((ni, fi), (nj, fj)) = (at(x, tx), at(y, ty));
    [
        ((1.0 - fi) * (1.0 - fj), node_at(lattice, face, ni, nj)),
        (fi * (1.0 - fj), node_at(lattice, face, ni + 1, nj)),
        ((1.0 - fi) * fj, node_at(lattice, face, ni, nj + 1)),
        (fi * fj, node_at(lattice, face, ni + 1, nj + 1)),
    ]
}

/// ★ A PIECE COLUMN'S FAR WORD (ruling B399): the column `(ci, cj)` of `face` at the level `k` of the 128 m book whose cell the
/// column is — its far words' crowns (the trees and the shrubs) and bare rock, as the fine plants word carries them, with the crowns'
/// kind `code(trees, shrubs)` from the column's shares; for a column coarser than the book's coarsest level, the mean of the land
/// cells under it whose words are held. `None` under the far words' first level or where no cell under it holds words.
fn far_word(
    book: &vd_terrain::fine::read::FineBook,
    (face, k): (Face, u8),
    (ci, cj): (i32, i32),
    code: impl FnOnce(f64, f64) -> u8,
) -> Option<[u8; 4]> {
    use vd_terrain::plants::far_words::{BARE, SHRUBS, TREES, WORDS_LO};
    let k = u32::from(k);
    let top = book.level().mean_levels();
    if k < WORDS_LO {
        return None;
    }
    let (level, span) = if k <= top { (k, 1i64) } else { (top, 1i64 << (k - top)) };
    // ★ THE COLUMN'S HELD LAND (2026-12-15, the 2 500 km island's pale squares — MEASURED by the canopy paint: the crest's and the
    // coast's columns unwritten, the material texels' 15 km crowns drawn there): a coarser column's mean over the cells under it
    // that hold words — a sea or lake cell holds none, nor a tile with no words — where one such cell left the whole column
    // unwritten. (`VD_FAR_WORD_PARTIAL=0`, a bench's control: every cell needed, as before.)
    let (mut crowns, mut bare, mut held) = (0.0, 0.0, 0usize);
    let (mut trees, mut shrubs) = (0.0, 0.0);
    for y in 0..span {
        for x in 0..span {
            let Some(w) = book.word_at(face, level, i64::from(ci) * span + x, i64::from(cj) * span + y) else {
                if far_word_partial() {
                    continue;
                }
                return None;
            };
            crowns += (f64::from(w[TREES]) + f64::from(w[SHRUBS])).min(254.0);
            bare += f64::from(w[BARE]);
            trees += f64::from(w[TREES]);
            shrubs += f64::from(w[SHRUBS]);
            held += 1;
        }
    }
    if held == 0 {
        return None;
    }
    let n = held as f64;
    let code = code(trees / n / 255.0, shrubs / n / 255.0) & (crate::ecotone::FINE_LINE_FLAG - 1);
    Some([(crowns / n).round() as u8, (bare / n).round() as u8, code, 255])
}

/// The far columns' own crowns' kind ([`far_word`]'s code by the column's nodes); `VD_FAR_COLUMN_KIND=0` a bench's control (the
/// material texel's code, as before).
fn far_column_kind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_COLUMN_KIND").is_ok_and(|v| v.trim() == "0"))
}

/// The far word's held-land reading ([`far_word`]); `VD_FAR_WORD_PARTIAL=0` a bench's control (every cell under a column needed).
fn far_word_partial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_WORD_PARTIAL").is_ok_and(|v| v.trim() == "0"))
}

/// A bench's reading's switch (`VD_DEBUG_TEXEL_PATH`), read once.
fn debug_texel_path() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_DEBUG_TEXEL_PATH").is_ok())
}

/// A bench's reading's switch (`VD_DEBUG_PLANTS_NONE`), read once.
fn debug_plants_none() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_DEBUG_PLANTS_NONE").is_ok())
}

/// ★ THE MATERIAL WORDS OF A PIECE'S FOOTPRINT `(face, rung, x, y)`: each texel's nodes' draws (the book's, else the
/// generator's function on the rows the artifact's tiles hold) interpolated by [`texel_words`]; today's paint where the
/// realm has no artifact, no lattice or no words yet. No season read: no wet ground ([`material_map_at`]).
#[must_use]
pub fn material_map(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    book: &NodeBook,
    footprint: (Face, u8, i32, i32),
) -> MaterialMap {
    material_map_at(body, artifact, realm, book, footprint, None)
}

/// ★ THE WET GROUND'S SEASON HOLD (ruling B221): `VD_WET_SEASON=k` draws the wet ground of the record's season `k` whatever
/// the sky's season — a bench's hold for the pictures (never the product's).
const WET_SEASON_ENV: &str = "VD_WET_SEASON";

/// The season the wet ground is drawn at: the hold's ([`WET_SEASON_ENV`]), else the record's season whose centre stands
/// nearest the sky's step (`crate::season::season_pair`); `None` with neither.
#[must_use]
pub fn wet_season(step: Option<i64>, seasons: usize) -> Option<usize> {
    static HOLD: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let hold = *HOLD.get_or_init(|| {
        std::env::var(WET_SEASON_ENV)
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    if seasons == 0 {
        return None;
    }
    hold.map(|k| k % seasons).or_else(|| {
        step.map(|s| {
            let (a, b, f) = crate::season::season_pair(s, seasons);
            if f < 0.5 { a } else { b }
        })
    })
}

/// [`material_map`] at the sky's season's step `season` (ruling B221): each land node's season's recharge on its draw, and
/// each texel's wet share over the 16 m index the realm's ground holds ([`crate::wet`]).
#[must_use]
pub fn material_map_at(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    book: &NodeBook,
    footprint: (Face, u8, i32, i32),
    season: Option<i64>,
) -> MaterialMap {
    let (Some(a), Some(lattice), Some(words)) = (artifact, body.macro_lattice(), book.words(realm))
    else {
        return MaterialMap::today();
    };
    let around: Vec<[(f64, u32); 4]> = (0..MATERIAL_TEXELS)
        .flat_map(|ty| (0..MATERIAL_TEXELS).map(move |tx| (tx, ty)))
        .map(|t| texel_nodes(&lattice, footprint, t))
        .collect();
    let mut nodes: Vec<u32> = around.iter().flatten().map(|&(_, n)| n).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let tiles = a.tiles();
    let ctx = Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: a.head.sea_m,
        words,
    };
    // ★ THE PLANTS (S7, ruling B220): each land node's cover from the climate record the client holds, on a body with air and
    // a sea (the life word, B178 Q1, owed — a NAMED INTERIM); the draws are kept apart until the record has come.
    let life = words.has_air && a.head.sea_m != vd_terrain::artifact::DRY_M && plants_on();
    let climate = a
        .wind()
        .filter(|_| life)
        .and_then(|w| vd_terrain::substance::CoverClimate::new(w, &words, a.head.sea_m));
    // ★ THE WET GROUND (ruling B221): each land node's recharge at the season drawn, where the record carries the seasons'
    // shares (its version 12) and a season is read.
    let wet_climate = a
        .wind()
        .and_then(|w| vd_terrain::substance::WetClimate::new(w, &words));
    let wet_at = wet_climate
        .as_ref()
        .and_then(|w| wet_season(season, w.seasons()).map(|s| (w, s)));
    let key = [
        a.head.digest[0],
        a.head.digest[1]
            ^ u64::from(climate.is_some())
            ^ wet_at.map_or(0, |(_, s)| (s as u64 + 1) << 8),
    ];
    // ★ EACH NODE'S ROCK BY THE RECORD (the world move's S5b): where the world holds the rock record, a land node's rock is
    // the outcrop rule's over its own ground (`structure::outcrop::node_rock_shares`, the very fold the planet's shard ships
    // in the far shares), so a texel that draws no record bands — a coarse piece over the pyramid's ground, the unwritten
    // texels — shows the rock its ground stands in, and the far texels continue it as its area mean; the province's rocks only
    // without the record. A node whose record round it is not held yet draws its province's rocks this once, never kept.
    let laws = vd_terrain::structure::OutcropLaws::of(body);
    let by_record = a.head.records;
    // The piece's record once, round every node it still has to draw (each node's own where that fails: the record ring's
    // edge), and the stencil blocks kept between its nodes (MEASURED 438 µs a node alone).
    let tile = |f: u8, tx: u32, ty: u32| book.records.tile(realm, a, (f, tx, ty));
    let piece_field = (by_record && book.missing(realm, key, &nodes) > 0)
        .then(|| {
            vd_terrain::structure::NodesField::gather(
                &lattice,
                &nodes.iter().copied().collect(),
                &tile,
            )
        })
        .flatten();
    let blocks = std::cell::RefCell::new(vd_terrain::structure::outcrop::NodeBlocks::default());
    let node_rock = |n: u32| -> Option<[f64; ROCK_MATERIALS]> {
        let side = vd_terrain::structure::outcrop::NODE_ROCK_SIDE;
        let shares = match &piece_field {
            Some(field) => vd_terrain::structure::outcrop::node_rock_shares_in(
                &lattice,
                field,
                &laws,
                n,
                side,
                &mut blocks.borrow_mut(),
            )?,
            None => {
                let own = vd_terrain::structure::NodesField::gather(
                    &lattice,
                    &std::collections::BTreeSet::from([n]),
                    &tile,
                )?;
                vd_terrain::structure::outcrop::node_rock_shares(&lattice, &own, &laws, n, side)?
            }
        };
        let one = f64::from(SHARE_ONE);
        let mut rock = [0.0; ROCK_MATERIALS];
        for (r, v) in rock.iter_mut().zip(&shares) {
            *r = f64::from(*v) / one;
        }
        Some(rock)
    };
    let draws = book.draws(realm, key, &nodes, &|n| {
        vd_terrain::substance::node(&ctx, n, None).map(|g| {
            let d = lattice.direction(n);
            let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let dir = v.map(|x| vd_terrain::gf::Gf::from_f64(x / len));
            let plants = match (&g, &climate, ctx.rows.row(n)) {
                (Ground::Land(node), Some(c), Some(row)) => c.cover(dir, row, node),
                _ => None,
            };
            let recharge = match (&g, wet_at, ctx.rows.row(n)) {
                (Ground::Land(node), Some((w, s)), Some(row)) => node
                    .soil_m
                    .map_or(0.0, |z| w.recharge(dir, row, z)[s].to_f64()),
                _ => 0.0,
            };
            // ★ THE FOREST FLOOR (ruling B274): a forest node's litters and moss by their laws, in place of its leaf-green kind.
            let forest_floor = match (&g, &climate, ctx.rows.row(n)) {
                (Ground::Land(node), Some(c), Some(row)) if forest_floor_on() => {
                    c.floor(dir, row, node)
                }
                _ => None,
            };
            let land = matches!(g, Ground::Land(_));
            let mut draw = node_draw_wet(g, plants, recharge);
            if let (Some(f), NodeDraw::Land { plant, floor, .. }) = (forest_floor, &mut draw) {
                *plant = 0.0;
                *floor = [f.broadleaf_litter, f.needle_litter, f.moss].map(vd_terrain::Gf::to_f64);
            }
            let mut keep = true;
            if by_record && land {
                match node_rock(n) {
                    Some(r) => {
                        if let NodeDraw::Land { rock, .. } = &mut draw {
                            *rock = r;
                        }
                    }
                    None => keep = false,
                }
            }
            (draw, keep)
        })
    });
    // ★ THE 16 m INDEX the texels' wet shares read, where the 16 m level serves the piece's rung and the season is read.
    let (face, rung, x, y) = footprint;
    let l2 = vd_terrain::fine::level::FineLevel::L2;
    let finer = a
        .finer()
        .filter(|_| wet_at.is_some() && rung <= l2.top_rung());
    let mut ecotone =
        crate::ecotone::Field::new(body, a, realm, &lattice, words).filter(|_| climate.is_some());
    // ★ THE PLANES READ AHEAD (ruling B379): while the builder ahead runs, the piece's build never makes a canopy plane nor waits
    // for one; it names those it waits for ([`MaterialMap::canopy_wait`]).
    if let Some(f) = ecotone.as_mut() {
        f.read_planes_ahead();
    }
    let mut wet_field = finer.map(|f| {
        crate::wet::WetField::new(
            f,
            &book.wet,
            (a.head.digest, realm),
            face,
            f64::from(vd_seed::ladder::cell_m(l2.rung())),
        )
    });
    // ★ THE GULLY SNOW (ruling B281, `crate::snow_deposit`): the 128 m book's deposit planes under the realm's line, where the
    // 128 m level serves the piece's rung.
    let l1 = vd_terrain::fine::level::FineLevel::L1;
    let snow_words = book.snow(realm);
    let sea_m = f64::from(a.head.sea_m);
    let node_line = |i: i32, j: i32| -> f64 {
        let Some([base, per2, per1, _]) = snow_words else {
            return f64::INFINITY;
        };
        let edge_n = lattice.edge as i32;
        let (i, j) = (i.clamp(0, edge_n - 1), j.clamp(0, edge_n - 1));
        let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let d = lattice
            .direction(lattice.index(face, i, j))
            .map(|g| g.raw() as f64 / unit);
        let s =
            d[vd_terrain::surface::POLE_AXIS] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        base + per2 * s * s + per1 * s.abs() - sea_m
    };
    // ★ AND THE 16 m GROUND WHERE THE PIECE'S RUNG READS IT (ruling B282): the 128 m deposit routed down its own hollows.
    let mut snow_field = match (a.fine(), snow_words) {
        (Some(f), Some(w)) if rung <= l1.top_rung() && w[3] > 0.0 => {
            Some(crate::snow_deposit::SnowField::new(
                (f, a.finer().map(|b| &**b).filter(|_| rung <= l2.top_rung())),
                &book.snow,
                (a.head.digest, realm),
                face,
                (&node_line, w[3]),
            ))
        }
        _ => None,
    };
    let to_snow_cells = f64::from(1u32 << rung) / f64::from(1u32 << l1.rung());
    let to_cells = f64::from(1u32 << rung) / f64::from(1u32 << l2.rung());
    let bank_rise = crate::wet::bank_rise_m(f64::from(body.facts().gravity_mm_s2) / 1_000.0);
    let edge = CHUNK_EDGE as f64;
    // ★ THE SHORE (the beach lines, `crate::wet::Shore`): the drawn sea's waves under the climate record's wind at the piece's
    // centre, the season drawn's and the windiest season's, on the body's gravity — where the piece reads the wet ground.
    let shore = match (&wet_field, wet_at) {
        (Some(_), Some((w, s))) => {
            let n0 = f64::from(body.ladder().cells_per_edge(0));
            let at = |c: i32| {
                (edge * f64::from(c) + edge / 2.0) * f64::from(1u32 << rung) / n0 * 2.0 - 1.0
            };
            let d = vd_seed::bend::direction(face, at(x), at(y));
            let dir = vd_core::glam::DVec3::new(d[0], d[1], d[2]).normalize();
            let speed = |season: usize| {
                crate::chunks::sea_wind_reader(a.wind().map(|w| &**w), Some(season as i64 * 256))(
                    dir,
                )
                .0
            };
            let storm = (0..w.seasons()).map(speed).fold(0.0, f64::max);
            let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
            // ★ THE CARBONATE FACTORY'S SEA (`crate::wet::CARBONATE_FACTORY_MIN_C`): the year's coldest season at the piece.
            let warm = a
                .wind()
                .and_then(|r| crate::wet::coldest_season_c(r, dir.to_array()))
                .is_some_and(|c| c >= crate::wet::CARBONATE_FACTORY_MIN_C);
            crate::wet::Shore::new(g, speed(s), storm).map(|sh| (sh, warm))
        }
        _ => None,
    };
    // ★ THE SEA FLOOR'S LAWS over the piece (rulings B333–B335, `crate::sea_floor::law_at`): its seasons' average waves, its
    // coldest season, the photic depth.
    let sea_law = match (&wet_field, a.wind()) {
        (Some(_), Some(record)) => {
            let n0 = f64::from(body.ladder().cells_per_edge(0));
            let at = |c: i32| {
                (edge * f64::from(c) + edge / 2.0) * f64::from(1u32 << rung) / n0 * 2.0 - 1.0
            };
            let d = vd_seed::bend::direction(face, at(x), at(y));
            let dir = vd_core::glam::DVec3::new(d[0], d[1], d[2]).normalize();
            crate::sea_floor::law_at(
                record,
                dir.to_array(),
                f64::from(body.facts().gravity_mm_s2) / 1_000.0,
            )
        }
        _ => None,
    };
    let mut map = MaterialMap {
        a: Vec::with_capacity(around.len()),
        b: Vec::with_capacity(around.len()),
        c: Vec::with_capacity(around.len()),
        d: Vec::with_capacity(around.len()),
        e: Vec::with_capacity(around.len()),
        f: Vec::with_capacity(around.len()),
        g: Vec::new(),
        // The sea's own test (`ArtifactCache::wind_held`): a head that announces no record has none to wait for, so a piece
        // is never built again for a record that will not come.
        awaits_climate: life && !a.wind_held(),
        canopy_wait: Vec::new(),
        awaits_far: false,
    };
    // (Whether any texel read the far fold: such a piece built before the far record waits for it.)
    let mut any_far = false;
    // ★ THE FAR SHARES (ruling B247 item 3, `crate::far_fold`): a far texel's ground the fold of the nodes under it, inside
    // the row square or outside it; `None` before the shard's fold lands (or under `VD_FAR_SHARES=0`): its nodes.
    let fold = crate::far_fold::of(a);
    let mut plants_none = (0u32, 0u32, 0u32);
    // (The bench's reading, B373: the texels whose four nodes are not drawn and no far fold stands in — today's paint.)
    let mut texels_today = 0u32;
    for (k, four) in around.iter().enumerate() {
        let unheld = four.iter().all(|(_, n)| !draws.contains_key(n));
        let folded_here = debug_plants_none()
            && fold.is_some_and(|f| {
                f.texel(
                    &lattice,
                    footprint,
                    (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS),
                    unheld,
                )
                .is_some()
            });
        if debug_plants_none() && unheld && !folded_here {
            texels_today += 1;
        }
        let folded = fold.and_then(|f| {
            f.texel(
                &lattice,
                footprint,
                (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS),
                unheld,
            )
        });
        let far_texel = folded.is_some();
        any_far |= far_texel;
        let near: Vec<(f64, Option<NodeDraw>)> = match folded {
            Some(folded) => folded,
            None => four
                .iter()
                .map(|&(w, n)| (w, draws.get(&n).copied()))
                .collect(),
        };
        // ★ THE FAR CANOPY (ruling B398 step 4; B227): a texel that reads the far shares' fold reads the canopy law's fold over the
        // solved ground too — past the row square, where no node's row is held for the law, and at the far rungs alike — the words a
        // texel there draws (`crate::ecotone::far_canopy_forms`). MEASURED before (3 000 km): every texel past the 25 row tiles
        // held drew no canopy word, the row square's straight edges standing across the land.
        let far_plants = (far_texel
            && crate::ecotone::canopy_on()
            && far_canopy_on()
            && ecotone.is_some())
            .then(|| a.far_canopy())
            .flatten()
            .and_then(|fc| {
                let scale = f64::from(1u32 << rung) / f64::from(lattice.cells_per_node);
                let (tx, ty) = (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS);
                let at = |c: i32, t: usize| {
                    (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * scale
                };
                fc.texel(
                    &lattice,
                    face,
                    (at(x, tx), at(y, ty)),
                    MATERIAL_STEP * scale,
                )
            })
            .map(|c| crate::ecotone::far_canopy_forms(&c));
        // The texel's threshold from its land nodes' soil and recharge, blended; its wet share over the 16 m index.
        let (mut weight, mut z, mut q) = (0.0, 0.0, 0.0);
        for (w, d) in &near {
            if let Some(NodeDraw::Land {
                soil_m, recharge, ..
            }) = d
            {
                weight += w;
                z += w * soil_m;
                q += w * recharge;
            }
        }
        let threshold = (weight > 0.0)
            .then(|| {
                vd_terrain::substance::wet_threshold(
                    vd_terrain::Gf::from_f64(q / weight),
                    vd_terrain::Gf::from_f64(z / weight),
                )
            })
            .flatten();
        let wet = match &mut wet_field {
            Some(f) => {
                let (tx, ty) = (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS);
                let centre = |c: i32, t: usize| {
                    (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * to_cells
                };
                let at = (centre(x, tx), centre(y, ty));
                let span = MATERIAL_STEP * to_cells;
                // ★ THE BANKS' WET BAND (`crate::wet::bank_rise_m`): the soil within the capillary rise over a lake's or
                // a river's level is wet through in every season, beside the season's own water table.
                threshold
                    .map_or(0.0, |t| f.share(at, span, t.to_f64()))
                    .max(f.bank(at, span, bank_rise))
            }
            None => 0.0,
        };
        // The texel's beach where any of its nodes is the sea or stands low over it.
        let low = four.iter().any(|&(_, n)| {
            ctx.rows.row(n).is_none_or(|r| {
                vd_terrain::substance::is_sea(r) || i32::from(r.z_m) - i32::from(a.head.sea_m) < 60
            })
        });
        let (beach, warm, sea) = match (&mut wet_field, &shore) {
            (Some(f), Some((sh, warm))) if low => {
                let (tx, ty) = (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS);
                let centre = |c: i32, t: usize| {
                    (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * to_cells
                };
                let at = (centre(x, tx), centre(y, ty));
                let b = f.beach(at, MATERIAL_STEP * to_cells, sh);
                // ★ ITS SEA FLOOR (rulings B333–B335): the share under the water and its sediment by the floor's laws.
                let sea = sea_law
                    .as_ref()
                    .map_or_else(crate::wet::SeaTexel::default, |law| {
                        f.sea_floor(at, MATERIAL_STEP * to_cells, law)
                    });
                (b, *warm, sea)
            }
            _ => (
                crate::wet::Beach::default(),
                false,
                crate::wet::SeaTexel::default(),
            ),
        };
        // ★ THE ECOTONE BENCH'S SWITCH (`crate::ecotone`; off: `None`, today's words): the texel's own plants — the far canopy's
        // where the texel reads it.
        let own_plants = if let Some(forms) = far_plants {
            Some((Some(forms), None))
        } else {
            ecotone.as_mut().and_then(|f| {
                let (tx, ty) = (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS);
                let scale = f64::from(1u32 << rung);
                let centre = |c: i32, t: usize| {
                    (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * scale
                };
                // ★ THE BLOTCHES' BENCH (`crate::ecotone::placing`): today's plants, each node's exposure placed on its cells.
                if crate::ecotone::placing() {
                    let land: Vec<(f64, u32, f64)> = four
                        .iter()
                        .filter_map(|&(w, n)| match draws.get(&n) {
                            Some(NodeDraw::Land { exposure, .. }) => Some((w, n, *exposure)),
                            _ => None,
                        })
                        .collect();
                    let bare = f.placed(
                        face,
                        rung,
                        (centre(x, tx), centre(y, ty)),
                        MATERIAL_STEP * scale,
                        &land,
                    );
                    // ★ THE CANOPY BY THE WATER (B296, the default): the plants and the floor by Walter's two layers beside the
                    // rock's placing.
                    let plants = crate::ecotone::canopy_on()
                        .then(|| {
                            // Every one of the four nodes (the law reads each one's row from the artifact and refuses the sea's):
                            // a far texel's nodes are often not the piece's held ones, and the canopy must not stop where the
                            // held square does.
                            let soils: Vec<(f64, u32, f64)> = four
                                .iter()
                                .map(|&(w, n)| match draws.get(&n) {
                                    Some(NodeDraw::Land { soil_m, .. }) => (w, n, *soil_m),
                                    _ => (w, n, 0.0),
                                })
                                .collect();
                            f.texel(
                                face,
                                rung,
                                (centre(x, tx), centre(y, ty)),
                                MATERIAL_STEP * scale,
                                &soils,
                            )
                            .and_then(|(p, _)| p)
                        })
                        .flatten();
                    // (The canopy's plants stand on every rung: the rock's placing reads the 16 m level alone and names nothing
                    // above its top rung — FOUND 2026-11-27 on the owner's descent: the canopy's plants were dropped there with
                    // it, and from 15 km the forest went beige.)
                    return match (plants, bare) {
                        (None, None) => None,
                        (plants, bare) => Some((plants, bare)),
                    };
                }
                let land: Vec<(f64, u32, f64)> = four
                    .iter()
                    .filter_map(|&(w, n)| match draws.get(&n) {
                        Some(NodeDraw::Land { soil_m, .. }) => Some((w, n, *soil_m)),
                        _ => None,
                    })
                    .collect();
                f.texel(
                    face,
                    rung,
                    (centre(x, tx), centre(y, ty)),
                    MATERIAL_STEP * scale,
                    &land,
                )
            })
        };
        let (own_plants, own_bare) = own_plants.unwrap_or((None, None));
        // (A bench's reading, `VD_DEBUG_PLANTS_NONE`: the texels the canopy law named no plants for, by reason.)
        if debug_plants_none() {
            if ecotone.is_none() {
                plants_none.0 += 1;
            } else if own_plants.is_none() {
                plants_none.1 += 1;
            } else {
                plants_none.2 += 1;
            }
        }
        let mut words_k = texel_words_plants(&near, wet, (beach, sea), warm, own_plants, own_bare);
        // ★ THE TEXELS' PATHS PAINTED (a bench's reading, `VD_DEBUG_TEXEL_PATH`, 2026-12-14: the 3 000 km view's plain stair-steps):
        // green a far texel with the far canopy, blue a far texel without it, grey a near texel with its law's plants, red a near
        // texel without them, yellow a texel no land node answered.
        if debug_texel_path() {
            let mark = if words_k == TODAY {
                [0.6, 0.6, 0.0]
            } else {
                match (far_texel, far_plants.is_some(), own_plants.is_some()) {
                    (true, true, _) => [0.0, 0.5, 0.0],
                    (true, false, _) => [0.0, 0.0, 0.6],
                    (false, _, true) => [0.3, 0.3, 0.3],
                    (false, _, false) => [0.6, 0.0, 0.0],
                }
            };
            words_k.cover = mark;
            words_k.rock = mark;
            words_k.exposure = 0.0;
        }
        let [pa, pb, mut pc, pd, pe, pf] = pack(&words_k);
        // ★ THE GULLY SNOW'S DEPTH (ruling B281) in the written byte's free bits over the life form: sixteen steps
        // (`crate::snow_deposit::depth_level`); the drawing keeps it where it passes the melt at the pixel's own height.
        if let Some(f) = &mut snow_field {
            let (tx, ty) = (k % MATERIAL_TEXELS, k / MATERIAL_TEXELS);
            let centre = |c: i32, t: usize| {
                (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * to_snow_cells
            };
            let depth = f.depth(
                (centre(x, tx), centre(y, ty)),
                MATERIAL_STEP * to_snow_cells,
            );
            let level = crate::snow_deposit::depth_level(depth);
            if pc[3] >= 128 {
                pc[3] = 128 | (level << 3) | (pc[3] & 7);
            }
        }
        map.a.push(pa);
        map.b.push(pb);
        map.c.push(pc);
        map.d.push(pd);
        map.e.push(pe);
        map.f.push(pf);
    }
    if debug_plants_none()
        && let Some(f) = ecotone.as_mut()
    {
        let (n, c, alt) = (f.src_n, f.src_c, f.src_alt);
        let (fold, fold_n) = (f.src_fold, f.src_fold_n);
        f.src_n = [0; crate::ecotone::SOURCES];
        f.src_c = [0.0; crate::ecotone::SOURCES];
        f.src_alt = [0.0; 3];
        f.src_fold = [0.0; 2];
        f.src_fold_n = 0;
        let mean = |k: usize| c[k] / f64::from(n[k].max(1));
        let one = f64::from(n[1].max(1));
        let folded = f64::from(fold_n.max(1));
        // (Ruling B377 §6.2: `fold` the far copies' run-on fold's crowns, `law` the run-on law's over the same samples; the sixth
        // source, `farfold`, the far copies' shipped fold.)
        eprintln!(
            "CANOPY_SRC {face:?} rung {rung} x {x} y {y} n {n:?} c {:.3} {:.3} {:.3} {:.3} {:.3} farfold {:.3} runon_whole {:.3} nocap {:.3} neither {:.3} fold_n {fold_n} fold {:.3} law {:.3}",
            mean(0),
            mean(1),
            mean(2),
            mean(3),
            mean(4),
            mean(5),
            alt[0] / one,
            alt[1] / one,
            alt[2] / one,
            fold[0] / folded,
            fold[1] / folded
        );
    }
    if debug_plants_none() {
        eprintln!(
            "PLANTS_NONE {face:?} rung {rung} x {x} y {y} no_field {} none {} some {} today {} awaits_climate {} coarse {} rough {}",
            plants_none.0,
            plants_none.1,
            plants_none.2,
            texels_today,
            life && !a.wind_held(),
            a.is_coarse_view(),
            a.fine().is_none()
        );
    }
    // ★ THE FINE PLANTS WORD (B359): the crowns' cover and the bare rock at each piece column (the own level's grid), from the
    // canopy plane and the soil law's placed rock — the gullies' forests and the rock's edge at the geometry's resolution.
    if let Some(f) = ecotone
        .as_mut()
        .filter(|_| crate::ecotone::placing() && crate::ecotone::canopy_on())
    {
        let scale = f64::from(1u32 << rung);
        let own = crate::detail::OWN_TEXELS;
        let first = crate::detail::OWN_FIRST;
        let chunk = CHUNK_EDGE as i32;
        let mut g = Vec::with_capacity(own * own);
        let mut any = false;
        // ★ THE FAR WORDS AT THE PIECE'S COLUMNS (ruling B399): past the 16 m level's reach, each column the planet's shard's own
        // word at the 128 m level's cell the column IS (rung `7 + k` is level `k`), coarser rungs the exact mean of the cells
        // under the column — one word a geometry cell where the material texels' 3.875 columns drew the far view 4–14 pixels wide.
        let far_words = a
            .fine()
            .filter(|_| crate::ecotone::far_words_on() && crate::ecotone::far_word_cells_on())
            .map(|book| (book, l1.rung()));
        for b in 0..own as i32 {
            for a in 0..own as i32 {
                let (ci, cj) = (x * chunk + a + first, y * chunk + b + first);
                let at = ((f64::from(ci) + 0.5) * scale, (f64::from(cj) + 0.5) * scale);
                let nodes: Vec<(f64, u32, f64)> =
                    vd_terrain::forest::nodes_around(&lattice, face, rung, (ci, cj))
                        .iter()
                        .map(|&(n, w)| {
                            let e = match draws.get(&n) {
                                Some(NodeDraw::Land { exposure, .. }) => *exposure,
                                _ => 0.0,
                            };
                            (w.to_f64(), n, e)
                        })
                        .collect();
                // The crowns' kind at the column where no finer plane names it: the material texel's own code (the shader's
                // nearest texel).
                let texel_code = || {
                    let t = |c: i32| {
                        ((f64::from(c) + 0.5) / MATERIAL_STEP + 1.0)
                            .floor()
                            .clamp(0.0, (MATERIAL_TEXELS - 1) as f64) as usize
                    };
                    map.e
                        .get(t(b + first) * MATERIAL_TEXELS + t(a + first))
                        .map_or(0, |e| e[2])
                };
                // ★ The crowns' kind at the column by its own nodes (`Field::column_code`), ONE RULE AT RUNG 7 AND EVERY RUNG OVER IT,
                // the material texel's code only where no node names a stand (`VD_FAR_COLUMN_KIND=0`, a bench's control: the
                // texel's code everywhere). (2026-12-22: rungs 7–8 still read it at the nearest texel, 3.875 columns wide, so the
                // shrubs' zone over the treeline stood in blocks of a kilometre between two rungs that draw its own outline.)
                let kind = |f: &mut crate::ecotone::Field, trees: f64, shrubs: f64| {
                    far_column_kind()
                        .then(|| f.column_code(&nodes, trees, shrubs))
                        .flatten()
                        .map_or_else(texel_code, |c| {
                            c.round().clamp(0.0, f64::from(crate::ecotone::FINE_LINE_FLAG - 1)) as u8
                        })
                };
                let word = f
                    .fine_word(face, rung, at, scale, &nodes)
                    // ★ RUNGS 7–8 (ruling B399): the 128 m level's own plane at the column, made ahead from the finished tile.
                    .or_else(|| {
                        let k = rung.checked_sub(l1.rung())?;
                        let [trees, shrubs, bare] =
                            f.l1_column(face, u32::from(k), (i64::from(ci), i64::from(cj)))?;
                        let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        let code = kind(f, trees, shrubs) & (crate::ecotone::FINE_LINE_FLAG - 1);
                        Some([byte((trees + shrubs).min(0.999)), byte(bare), code, 255])
                    })
                    .or_else(|| {
                        let (book, base) = far_words.as_ref()?;
                        far_word(book, (face, rung.checked_sub(*base)?), (ci, cj), |trees, shrubs| {
                            kind(f, trees, shrubs)
                        })
                    });
                any |= word.is_some();
                g.push(word.unwrap_or([0; 4]));
            }
        }
        // (A bench's reading, `VD_DEBUG_PLANTS_NONE`, B373's stair-steps: the piece's columns the fine word wrote, their crowns'
        // mean and the material texels' own, and whether the 16 m level was held at all.)
        if debug_plants_none() {
            let written: Vec<f64> = g
                .iter()
                .filter(|w| w[3] >= 128)
                .map(|w| f64::from(w[0]) / 255.0)
                .collect();
            let c_fine = written.iter().sum::<f64>() / (written.len().max(1) as f64);
            let c_tex = map.e.iter().map(|w| f64::from(w[0]) / 255.0).sum::<f64>()
                / (map.e.len().max(1) as f64);
            eprintln!(
                "FINE_WORD {face:?} rung {rung} x {x} y {y} written {} of {} c_fine {c_fine:.3} c_tex {c_tex:.3} finer {}",
                written.len(),
                g.len(),
                a.finer().is_some()
            );
        }
        if any {
            map.g = g;
        }
    }
    // ★ (B398 step 4: a piece whose far texels drew before the far record waits for it, where the canopy law draws and a far record
    // comes — a body with a fine level.)
    map.awaits_far = any_far
        && ecotone.is_some()
        && crate::ecotone::canopy_on()
        && !a.far_applied()
        && vd_terrain::fine::read::applies(a.head.sea_m);
    map.canopy_wait = ecotone.map(|f| f.canopy_wait()).unwrap_or_default();
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_terrain::Gf;
    use vd_terrain::strata::Province;
    use vd_terrain::substance::{Node, Rise, whole};

    fn land(province: Province, shares: [u16; MATERIALS]) -> Ground {
        Ground::Land(Node {
            rise: Rise::Read,
            u_m_yr: Gf::ZERO,
            alpha: None,
            degree: None,
            soil_m: None,
            province,
            shares,
        })
    }

    /// The plain data's derives (read by a log or a failed assertion).
    #[test]
    fn the_words_and_the_draws_are_plain_data() {
        let draw = node_draw(Ground::Water);
        assert!(format!("{draw:?}").contains("Water"));
        assert!(format!("{TODAY:?}").contains("WeatheredRockFace"));
        let map = MaterialMap::today();
        assert_eq!(map.clone(), map);
        assert!(format!("{map:?}").contains("MaterialMap"));
        let book = NodeBook::default();
        assert!(format!("{book:?}").contains("NodeBook"));
        assert_ne!(
            TODAY,
            TexelWords {
                exposure: 1.0,
                ..TODAY
            }
        );
    }

    /// ★ THE DRAWING PAINTS NO BED AT A FIXED RADIUS (ruling B247 item 1): a basement node's rock is its one massive rock
    /// whole (the shield's granite, the rift's basalt), a layered node's its stack (the province's four rocks a quarter
    /// each), and no texel's last word names provinces for the shader's per-pixel beds — its top bit is never set, whatever
    /// the mix; the word carries the rock's second kind and the split.
    #[test]
    fn the_drawing_paints_no_bed_at_a_fixed_radius() {
        let rock_of = |p: Province| {
            let NodeDraw::Land { rock, .. } = node_draw(land(p, whole(Material::Soil))) else {
                panic!("land");
            };
            rock
        };
        assert_eq!(
            rock_of(Province::CrystallineBasement),
            [0.0, 1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(rock_of(Province::RiftBasalt), [1.0, 0.0, 0.0, 0.0, 0.0]);
        for p in [
            Province::FoldedBelt,
            Province::FlatShelf,
            Province::DeepSediment,
        ] {
            let quarters = vd_terrain::substance::province_rocks(p)
                .map(|x| f64::from(x) / f64::from(SHARE_ONE));
            assert_eq!(rock_of(p)[..], quarters[..ROCK_MATERIALS], "{p:?}");
        }
        let draw = |p: Province| node_draw(land(p, whole(Material::Soil)));
        for (a, b) in [
            (Province::FoldedBelt, Province::FlatShelf),
            (Province::CrystallineBasement, Province::FoldedBelt),
            (Province::RiftBasalt, Province::DeepSediment),
            (Province::CrystallineBasement, Province::CrystallineBasement),
        ] {
            let w = texel_words(&[(0.75, Some(draw(a))), (0.25, Some(draw(b)))]);
            let d = pack(&w)[3];
            assert_eq!(d[0] & 0x80, 0, "{a:?} beside {b:?}");
            assert_eq!([d[0], d[1]], [w.rock_kind2 as u8, unorm(w.rock_split)]);
        }
        // The shield's texel: granite, whole.
        let w = texel_words(&[(1.0, Some(draw(Province::CrystallineBasement)))]);
        assert_eq!((w.rock_kind, w.rock_share), (Material::Granite, 1.0));
        assert_eq!(pack(&TODAY)[3][0], Material::WeatheredRockFace as u8);
    }

    /// ★ THE LADDER HEAD (S4a, S4d): the eye's height over the ladder radius, the wind under it and a narrower river's depth at a
    /// full share (slice V4), and the one that says the row is written.
    #[test]
    fn the_ladder_head_states_the_eye_over_the_ladder_radius() {
        assert_eq!(
            ladder_head_row(6_347_900.0, 6_347_000.0, 4.5, 1.25),
            [900.0, 4.5, 1.25, 1.0]
        );
        assert_eq!(LADDER_HEAD_ROWS, 2);
        assert_eq!(ladder_wind_row([3.0, -4.0, 0.5]), [3.0, -4.0, 0.5, 1.0]);
    }

    /// ★ THE SECOND KIND (ruling B217): the next strongest and the strongest's share of the two; one kind answers itself and
    /// one; a tie goes to the lower.
    #[test]
    fn a_class_names_its_second_kind_and_the_split() {
        assert_eq!(second(&[0.6, 0.0, 0.3, 0.1], 0), (2, 0.6 / (0.6 + 0.3)));
        assert_eq!(second(&[0.0, 1.0, 0.0], 1), (1, 1.0));
        assert_eq!(second(&[0.4, 0.4, 0.2], 0), (1, 0.5));
    }

    #[test]
    fn the_law_colours_are_the_manifests_targets() {
        let json = include_str!("../../surface-import/ground_materials.json");
        let manifest: serde_json::Value = serde_json::from_str(json).expect("the manifest");
        let materials = manifest["materials"].as_array().expect("its materials");
        // Every material has a layer (some a second scan, ruling B219; the ice the bought scan, B178 Q7); the second
        // scale's layers are no material's.
        for m in Material::ALL {
            let layers = materials
                .iter()
                .filter(|e| e["kind"].as_str() == Some(m.kind_word()))
                .count();
            assert!(layers >= 1, "{m:?}");
        }
        // ★ Every life form but the bare one has a layer (ruling B220).
        for f in LifeForm::ALL {
            let layers = materials
                .iter()
                .filter(|e| e["kind"].as_str() == Some(f.kind_word()))
                .count();
            assert_eq!(layers >= 1, f != LifeForm::Bare, "{f:?}");
        }
        for entry in materials {
            let kind = entry["kind"].as_str().expect("a kind");
            if kind.starts_with("macro_") {
                continue;
            }
            // The snow's photographed stages (ruling B408) hold snow over another ground: their colour is the photograph's own at its
            // measured share of snow, no kind's law colour.
            if let Some(share) = entry["snow_share"].as_f64() {
                assert!((0.01..1.0).contains(&share), "{kind}");
                continue;
            }
            let law = Material::of_kind_word(kind).map_or_else(
                || {
                    if let Some(i) = crate::ground_lattice::EXTRA_WORDS
                        .iter()
                        .position(|w| *w == kind)
                    {
                        return EXTRA_KINDS[i].law_colour();
                    }
                    let f = LifeForm::ALL
                        .into_iter()
                        .find(|f| f.kind_word() == kind)
                        .expect("a material's, a life form's or a kind after the plants");
                    GroundKind::Plants(f).law_colour()
                },
                |m| GroundKind::Material(m).law_colour(),
            );
            let target: Vec<f64> = entry["target_albedo"]
                .as_array()
                .expect("a target")
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            assert_eq!(target, law.to_vec(), "{kind}");
        }
        // ★ The mud has a layer, its colour the moderate soil's wet through (B221).
        assert!(
            materials
                .iter()
                .any(|e| e["kind"].as_str() == Some(crate::ground_lattice::MUD_WORD))
        );
        for (m, s) in MUD_LAW_COLOUR
            .iter()
            .zip(LAW_COLOUR[Material::Soil as usize])
        {
            assert!((m - s * WET_DARKENING).abs() < 5e-4, "{m} against {s}");
        }
        // ★ The wet sand too, its colour the sand's wet through (the beach lines).
        assert!(
            materials
                .iter()
                .any(|e| e["kind"].as_str() == Some(crate::ground_lattice::SAND_WET_WORD))
        );
        for (w, s) in SAND_WET_LAW_COLOUR
            .iter()
            .zip(LAW_COLOUR[Material::Sand as usize])
        {
            assert!(
                (w - s * (1.0 - 0.8 * SAND_POROSITY)).abs() < 5e-4,
                "{w} against {s}"
            );
        }
        // ★ The litters, each its own kind with its own scans (ruling B232: the three broad-leaf litter scans, the two
        // needle-litter scans), their targets the measured litter colours (checked above).
        for (word, scans) in [("litter_broadleaf", 3), ("litter_needle", 2)] {
            assert_eq!(
                materials
                    .iter()
                    .filter(|e| e["kind"].as_str() == Some(word))
                    .count(),
                scans,
                "{word}"
            );
        }
        // Today's paint is the law colours of the weathered rock face and the moderate soil.
        assert_eq!(TODAY.rock, [0.198, 0.171, 0.142]);
        assert_eq!(TODAY.cover, [0.225, 0.138, 0.075]);
    }

    #[test]
    fn a_nodes_draw_splits_its_rock_from_its_cover() {
        assert_eq!(node_draw(Ground::Water), NodeDraw::Water);
        let NodeDraw::Land {
            exposure,
            rock,
            cover,
            plant,
            form,
            ..
        } = node_draw(land(Province::CrystallineBasement, whole(Material::Soil)))
        else {
            panic!("land");
        };
        assert_eq!((exposure, plant, form), (0.0, 0.0, 0));
        // The basement's rock: its one massive rock, the shield's granite (ruling B247).
        assert_eq!(rock, [0.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(cover[Material::Soil.index()], 1.0);
        let NodeDraw::Land {
            exposure, cover, ..
        } = node_draw(land(Province::FlatShelf, bare_rock(Province::FlatShelf)))
        else {
            panic!("land");
        };
        assert_eq!(exposure, 1.0);
        assert!(cover.iter().all(|&c| c == 0.0));
    }

    #[test]
    fn a_texel_interpolates_its_land_nodes_and_keeps_the_mean() {
        let soil = node_draw(land(
            Province::CrystallineBasement,
            whole(Material::SoilYoung),
        ));
        let red = node_draw(land(
            Province::CrystallineBasement,
            whole(Material::SoilWeathered),
        ));
        let rock = node_draw(land(
            Province::CrystallineBasement,
            bare_rock(Province::CrystallineBasement),
        ));
        // Halfway between a young and a weathered soil: the cover colour their mean, the young one textured (ties low).
        let w = texel_words(&[(0.5, Some(soil)), (0.5, Some(red))]);
        let young = LAW_COLOUR[Material::SoilYoung.index()];
        let weathered = LAW_COLOUR[Material::SoilWeathered.index()];
        for k in 0..3 {
            assert!((w.cover[k] - 0.5 * (young[k] + weathered[k])).abs() < 1e-12);
        }
        assert_eq!(
            (w.cover_kind, w.cover_share),
            (GroundKind::Material(Material::SoilYoung), 0.5)
        );
        assert_eq!(w.exposure, 0.0);
        // The rock: the basement's one rock, granite textured whole (ruling B247).
        assert_eq!((w.rock_kind, w.rock_share), (Material::Granite, 1.0));
        // Water and an unheld node take no part: a quarter of rock beside water reads the rock node whole.
        let w = texel_words(&[
            (0.25, Some(rock)),
            (0.5, Some(NodeDraw::Water)),
            (0.25, None),
        ]);
        assert_eq!(w.exposure, 1.0);
        assert_eq!(
            (w.cover_kind, w.cover_share),
            (GroundKind::Material(Material::Soil), 1.0),
            "no cover: today's soil"
        );
        // Three quarters of the weight on the rock node, a quarter on the soil: the exposure three quarters.
        let w = texel_words(&[(0.75, Some(rock)), (0.25, Some(red))]);
        assert!((w.exposure - 0.75).abs() < 1e-12);
        assert_eq!(w.cover_kind, GroundKind::Material(Material::SoilWeathered));
        // ★ THE PLANTS (ruling B220): a grassland node whose plants cover 0.6 of its soil-mantled ground beside a bare
        // soil node — the grass a cover kind beside the young soil, the cover's colour the mix of their law colours.
        let grown = NodeDraw::Land {
            exposure: 0.0,
            rock: [0.0, 0.5, 0.0, 0.25, 0.25],
            cover: {
                let mut c = [0.0; MATERIALS];
                c[Material::SoilYoung.index()] = 1.0;
                c
            },
            plant: 0.6,
            form: LifeForm::Grass as u8,
            soil_m: 0.0,
            recharge: 0.0,
            floor: [0.0; 3],
        };
        let w = texel_words(&[(0.5, Some(grown)), (0.5, Some(soil))]);
        let grass = PLANT_LAW_COLOUR[LifeForm::Grass as usize];
        assert_eq!(w.cover_kind, GroundKind::Material(Material::SoilYoung));
        assert_eq!(w.cover_kind2, GroundKind::Plants(LifeForm::Grass));
        assert!(
            (w.cover_split - 0.7 / 1.0).abs() < 1e-12,
            "{}",
            w.cover_split
        );
        for k in 0..3 {
            assert!((w.cover[k] - (0.7 * young[k] + 0.3 * grass[k])).abs() < 1e-12);
        }
        assert_eq!(
            GroundKind::Plants(LifeForm::Grass).id(),
            crate::ground_lattice::plant_kind(LifeForm::Grass) as u8
        );
        // Plants over more than the soil (a node of rock and plants): they take the soil whole, no more.
        let rocky = NodeDraw::Land {
            exposure: 0.8,
            rock: [0.0, 0.5, 0.0, 0.25, 0.25],
            cover: {
                let mut c = [0.0; MATERIALS];
                c[Material::Soil.index()] = 0.2;
                c
            },
            plant: 0.5,
            form: LifeForm::Conifer as u8,
            soil_m: 0.0,
            recharge: 0.0,
            floor: [0.0; 3],
        };
        let w = texel_words(&[(1.0, Some(rocky))]);
        assert_eq!(
            (w.cover_kind, w.cover_split),
            (GroundKind::Plants(LifeForm::Conifer), 1.0)
        );
        for (c, l) in w
            .cover
            .iter()
            .zip(PLANT_LAW_COLOUR[LifeForm::Conifer as usize])
        {
            assert!((c - l).abs() < 1e-12);
        }
        // ★ A LAND WHOSE OUTCROP HOLDS NO BEDROCK (2026-12-14): a till plain's grassland node, its bedrock composition empty — land
        // words (its soil and its grass), never today's; the bare share's kind the weathered face (the named interim).
        let till = NodeDraw::Land {
            exposure: 0.1,
            rock: [0.0; ROCK_MATERIALS],
            cover: {
                let mut c = [0.0; MATERIALS];
                c[Material::SoilYoung.index()] = 0.9;
                c
            },
            plant: 0.6,
            form: LifeForm::Grass as u8,
            soil_m: 0.0,
            recharge: 0.0,
            floor: [0.0; 3],
        };
        let w = texel_words(&[(1.0, Some(till))]);
        assert_ne!(w, TODAY);
        assert_eq!(
            (w.cover_kind, w.cover_kind2),
            (
                GroundKind::Plants(LifeForm::Grass),
                GroundKind::Material(Material::SoilYoung)
            )
        );
        assert!((w.exposure - 0.1).abs() < 1e-12);
        assert_eq!(
            (w.rock_kind, w.rock_kind2, w.rock_split, w.rock),
            (
                Material::WeatheredRockFace,
                Material::WeatheredRockFace,
                1.0,
                TODAY.rock
            )
        );
        // ★ THE SEA FLOOR (rulings B333–B335): a texel wholly over the sea floor takes the floor's sediment as its cover and its
        // bare rock as its exposure (today's rock words); half under the water beside a rocky node, the floor's mud takes half
        // the cover and the floor's rock half its share of the exposure.
        let all_mud = crate::wet::SeaTexel {
            share: 1.0,
            floor: crate::sea_floor::FloorShares {
                rock: 0.25,
                mud: 0.75,
                ..Default::default()
            },
        };
        let w = texel_words_plants(
            &[(1.0, Some(NodeDraw::Water))],
            0.0,
            (crate::wet::Beach::default(), all_mud),
            false,
            None,
            None,
        );
        assert_eq!((w.cover_kind, w.cover_split), (GroundKind::SeaMud, 1.0));
        for (c, l) in w.cover.iter().zip(crate::sea_floor::SEA_MUD_LAW_COLOUR) {
            assert!((c - l).abs() < 1e-12);
        }
        assert_eq!((w.exposure, w.rock_kind), (0.25, TODAY.rock_kind));
        let rocky_only = crate::wet::SeaTexel {
            share: 1.0,
            floor: crate::sea_floor::FloorShares {
                rock: 1.0,
                ..Default::default()
            },
        };
        let w = texel_words_plants(
            &[],
            0.0,
            (crate::wet::Beach::default(), rocky_only),
            false,
            None,
            None,
        );
        assert_eq!((w.cover, w.exposure), (TODAY.cover, 1.0));
        let half = crate::wet::SeaTexel {
            share: 0.5,
            ..all_mud
        };
        let w = texel_words_plants(
            &[(1.0, Some(rocky))],
            0.0,
            (crate::wet::Beach::default(), half),
            false,
            None,
            None,
        );
        assert!(
            (w.exposure - (0.8 * 0.5 + 0.5 * 0.25)).abs() < 1e-12,
            "{}",
            w.exposure
        );
        assert!(
            w.cover_kind == GroundKind::SeaMud || w.cover_kind2 == GroundKind::SeaMud,
            "{w:?}"
        );
        // ★ THE MUD (ruling B221) AND THE WET GROUND'S MOSSES: a texel a quarter wet over a young soil beside the grassland
        // node — the quarter of the soil the plants leave is mud, a quarter of the plants the mosses, the mean colour the four
        // law colours' by their shares.
        let w = texel_words_wet(&[(0.5, Some(grown)), (0.5, Some(soil))], 0.25);
        assert_eq!(w.wet, 0.25);
        let (mud, moss) = (MUD_LAW_COLOUR, PLANT_WET_LAW_COLOUR);
        for k in 0..3 {
            let want = 0.7 * 0.75 * young[k]
                + 0.7 * 0.25 * mud[k]
                + 0.3 * 0.75 * grass[k]
                + 0.3 * 0.25 * moss[k];
            assert!((w.cover[k] - want).abs() < 1e-12, "{k}");
        }
        assert_eq!(w.cover_kind, GroundKind::Material(Material::SoilYoung));
        assert_eq!(w.cover_kind2, GroundKind::Plants(LifeForm::Grass));
        // The soil's wet share is the cover's (the mud, the mosses); the rock's byte carries the wet rock alone.
        assert_eq!(pack(&w)[1][3], 0);
        assert_eq!(GroundKind::Mud.id(), crate::ground_lattice::MUD_KIND as u8);
        // A wet sand keeps its kind: no mud.
        let sand = node_draw(land(Province::CrystallineBasement, whole(Material::Sand)));
        let w = texel_words_wet(&[(1.0, Some(sand))], 1.0);
        assert_eq!(
            (w.cover_kind, w.cover_split),
            (GroundKind::Material(Material::Sand), 1.0)
        );
        // ★ THE SAND BY ITS SOURCE: a coast half basalt and a quarter limestone, half its ground the dry beach and a quarter
        // shingle — the sand half dark, a quarter carbonate, a quarter pale; a warm sea's sand all carbonate; the wet rock
        // packed for the shader.
        let coast = NodeDraw::Land {
            exposure: 0.0,
            rock: [0.5, 0.0, 0.0, 0.25, 0.25],
            cover: {
                let mut c = [0.0; MATERIALS];
                c[Material::Soil.index()] = 1.0;
                c
            },
            plant: 0.0,
            form: 0,
            soil_m: 0.0,
            recharge: 0.0,
            floor: [0.0; 3],
        };
        let shore = crate::wet::Beach {
            dry: 0.5,
            swash: 0.0,
            shingle: 0.25,
            rock_wet: 0.1,
        };
        let w = texel_words_shore(&[(1.0, Some(coast))], 0.0, shore, false);
        let law = |k: GroundKind| k.law_colour();
        let soil_c = LAW_COLOUR[Material::Soil as usize];
        for (k, c) in w.cover.iter().enumerate() {
            let want = 0.25 * soil_c[k]
                + 0.25 * law(GroundKind::SandDark)[k]
                + 0.125 * law(GroundKind::SandCarbonate)[k]
                + 0.125 * LAW_COLOUR[Material::Sand as usize][k]
                + 0.25 * law(GroundKind::Shingle)[k];
            assert!((c - want).abs() < 1e-12, "{k}");
        }
        assert_eq!(pack(&w)[1][3], 26);
        let w = texel_words_shore(&[(1.0, Some(coast))], 0.0, shore, true);
        for (k, c) in w.cover.iter().enumerate() {
            let want = 0.25 * soil_c[k]
                + 0.5 * law(GroundKind::SandCarbonate)[k]
                + 0.25 * law(GroundKind::Shingle)[k];
            assert!((c - want).abs() < 1e-12, "{k}");
        }
        // No land at all: today's paint.
        assert_eq!(texel_words(&[(1.0, Some(NodeDraw::Water))]), TODAY);
        assert_eq!(texel_words(&[]), TODAY);
    }

    #[test]
    fn the_words_pack_into_three_texels() {
        assert_eq!(srgb_byte(0.0), 0);
        assert_eq!(srgb_byte(1.0), 255);
        assert_eq!(srgb_byte(0.002), 7);
        assert_eq!(
            srgb_byte(0.198),
            123,
            "the law doc's sRGB byte for the rock face"
        );
        let [a, b, c, d, _, _] = pack(&TODAY);
        assert_eq!(
            d,
            [
                Material::WeatheredRockFace as u8,
                255,
                Material::Soil as u8,
                255
            ]
        );
        assert_eq!(a, [130, 104, 77, 0]);
        // No plants on today's paint; the written flag over a half with the bare form.
        assert_eq!(b, [123, 115, 105, 0]);
        assert_eq!(
            c,
            [
                255,
                Material::WeatheredRockFace as u8,
                Material::Soil as u8,
                128
            ]
        );
        let grown = TexelWords {
            plant: 0.5,
            form: 5,
            wet: 0.5,
            rock_wet: 0.5,
            ..TODAY
        };
        let [_, gb, gc, _, _, _] = pack(&grown);
        assert_eq!((gb[3], gc[3]), (128, 133));
        let today = MaterialMap::today();
        assert_eq!(today.a.len(), MATERIAL_TEXELS * MATERIAL_TEXELS);
        assert!(today.c.iter().all(|t| *t == c));
    }

    #[test]
    fn a_pieces_texels_name_the_nodes_around_their_centres() {
        let body = vd_terrain::home::home_moon();
        let lattice = body.macro_lattice().expect("a lattice");
        let cpn = f64::from(lattice.cells_per_node);
        // A rung where a piece spans several nodes.
        let rung = (0..20u8)
            .find(|&r| f64::from((CHUNK_EDGE as u32) << r) >= 4.0 * cpn)
            .expect("a rung");
        let footprint = (Face::PosZ, rung, 1, 1);
        for t in [(0, 0), (5, 9), (17, 17)] {
            let four = texel_nodes(&lattice, footprint, t);
            let sum: f64 = four.iter().map(|(w, _)| w).sum();
            assert!((sum - 1.0).abs() < 1e-12);
            assert!(four.iter().all(|(w, _)| *w >= 0.0));
        }
        // The texel's nodes and weights by its centre: own column 3.875·4.5 − ½ of the piece one along.
        let (nx, frac) = {
            let half = CHUNK_EDGE as f64 + MATERIAL_STEP * 4.5;
            let n = half * f64::from(1u32 << rung) / cpn - 0.5;
            (n.floor(), n - n.floor())
        };
        assert_eq!(MATERIAL_STEP, 3.875);
        let four = texel_nodes(&lattice, footprint, (5, 5));
        assert_eq!(four[0].1, lattice.index(Face::PosZ, nx as i32, nx as i32));
        assert!((four[1].0 - frac * (1.0 - frac)).abs() < 1e-12);
    }

    /// The home moon's cache holding the tiles of its first face, every row of an artifact whose rows are `row`.
    fn moon_cache(realm: RealmId, row: vd_terrain::artifact::Row) -> ArtifactCache {
        moon_cache_at(realm, row, vd_terrain::artifact::DRY_M, 0)
    }

    /// [`moon_cache`] with its sea at `sea_m` and a climate record of `wind_parts` parts announced (none landed).
    fn moon_cache_at(
        realm: RealmId,
        row: vd_terrain::artifact::Row,
        sea_m: i16,
        wind_parts: u32,
    ) -> ArtifactCache {
        use vd_terrain::artifact::{ARTIFACT_VERSION, Artifact};
        use vd_wire::channels::BulkMsg;
        let artifact = Artifact {
            edge: 68,
            version: ARTIFACT_VERSION,
            sea_m,
            rows: vec![row; 6 * 68 * 68],
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
            structure: Vec::new(),
        };
        let mut rx = crate::artifact_book::ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 1,
            version: ARTIFACT_VERSION,
            edge: 68,
            digest: [5, 6],
            tiles_per_edge: 2,
            levels: 0,
            sea_m,
            coast_parts: 0,
            low_m: -100,
            high_m: 100,
            wind_parts,
            records: false,
        });
        for (tx, ty) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            rx.accept(BulkMsg::ArtifactTile {
                realm,
                face: Face::PosX.index(),
                tx,
                ty,
                rows: artifact.tile(Face::PosX, tx, ty).to_bytes(),
            });
        }
        rx.book().get(realm).cloned().expect("a cache")
    }

    /// ★ THE WHOLE PATH: the tiles of one face held, the words stated — every texel of a piece inside the face reads its
    /// nodes' laws (a dry body with air: its province's bare rock; an airless one: the regolith), a piece at the face's
    /// edge leans on the held side, and the book keeps the nodes it computed.
    #[test]
    fn a_piece_on_held_tiles_draws_its_nodes_laws() {
        let body = vd_terrain::home::home_moon();
        let realm = RealmId::Planet(6);
        let book = NodeBook::default();
        let dry = vd_terrain::artifact::Row {
            z_m: 100,
            water_m: vd_terrain::artifact::DRY_M,
            receiver_facies: vd_terrain::artifact::RECEIVER_NONE,
            discharge_log: 0,
            temperature: 100,
            rain: 0,
            aridity: 255,
            province: Province::RiftBasalt.code(),
        };
        let cache = moon_cache(realm, dry);
        // Without words: today's paint.
        let footprint = (Face::PosX, 9, 1, 1);
        assert_eq!(
            material_map(&body, Some(&cache), realm, &book, footprint),
            MaterialMap::today()
        );
        book.set_words(
            realm,
            SubstanceWords {
                has_air: true,
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                year_s: 31_557_600,
                p_sea_pa: Some(101_325),
                scale_height_m: Some(8_500),
            },
        );
        let map = material_map(&body, Some(&cache), realm, &book, footprint);
        assert!(
            !map.awaits_climate,
            "a dry body carries no life to wait for"
        );
        // ★ A body with air and a sea whose climate record is still on its way (ruling B220): its pieces wait for it.
        let wet = RealmId::Planet(7);
        let wet_book = NodeBook::default();
        wet_book.set_words(
            wet,
            SubstanceWords {
                has_air: true,
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                year_s: 31_557_600,
                p_sea_pa: Some(101_325),
                scale_height_m: Some(8_500),
            },
        );
        let waiting = material_map(
            &body,
            Some(&moon_cache_at(wet, dry, 0, 1)),
            wet,
            &wet_book,
            footprint,
        );
        assert!(waiting.awaits_climate);
        // A head that announces no record: nothing to wait for (never built again for a record that will not come).
        let none = material_map(
            &body,
            Some(&moon_cache_at(wet, dry, 0, 0)),
            wet,
            &wet_book,
            footprint,
        );
        assert!(!none.awaits_climate);
        let rift = texel_words(&[(
            1.0,
            Some(node_draw(land(
                Province::RiftBasalt,
                bare_rock(Province::RiftBasalt),
            ))),
        )]);
        assert_eq!(rift.rock_kind, Material::Basalt);
        assert!(
            (rift.rock_share - 1.0).abs() < 1e-12,
            "the rift's one massive rock, basalt (ruling B247)"
        );
        assert!(map.a.iter().all(|t| *t == pack(&rift)[0]));
        assert!(map.c.iter().all(|t| *t == pack(&rift)[2]));
        assert!(book.held(realm) > 0);
        // A piece at the face's corner: the unheld faces take no part, the held side's rock stands.
        let edge = material_map(&body, Some(&cache), realm, &book, (Face::PosX, 9, 0, 0));
        assert_eq!(edge.b[0], pack(&rift)[1]);
        // Airless: the regolith covers it.
        let airless = NodeBook::default();
        airless.set_words(
            realm,
            SubstanceWords {
                has_air: false,
                age_yr: 1,
                year_s: 31_557_600,
                p_sea_pa: None,
                scale_height_m: None,
            },
        );
        let moon = material_map(&body, Some(&cache), realm, &airless, footprint);
        assert_eq!(moon.c[0][2], Material::Regolith as u8);
        assert_eq!(moon.a[0][3], 0, "no bare rock at node scale");
    }

    #[test]
    fn a_piece_without_an_artifact_or_words_draws_todays_paint_and_the_book_keeps_its_nodes() {
        let body = vd_terrain::home::home_moon();
        let realm = RealmId::Planet(5);
        let book = NodeBook::default();
        let footprint = (Face::PosX, 3, 0, 0);
        assert_eq!(
            material_map(&body, None, realm, &book, footprint),
            MaterialMap::today()
        );
        let words = SubstanceWords {
            has_air: false,
            age_yr: 1,
            year_s: 31_557_600,
            p_sea_pa: None,
            scale_height_m: None,
        };
        book.set_words(realm, words);
        assert_eq!(book.words(realm), Some(words));
        // The book computes a node once per digest, keeps what answers and drops the rest.
        let seen = std::cell::Cell::new(0);
        let compute = |n: u32| {
            seen.set(seen.get() + 1);
            (n != 2).then_some((NodeDraw::Water, n != 3))
        };
        let first = book.draws(realm, [1, 1], &[1, 2, 3], &compute);
        assert_eq!(first.len(), 2);
        assert_eq!(seen.get(), 3);
        let again = book.draws(realm, [1, 1], &[1, 2, 3], &compute);
        assert_eq!(again, first);
        assert_eq!(
            seen.get(),
            5,
            "the unanswered node and the one used once, again"
        );
        assert_eq!(book.held(realm), 1);
        // A new digest starts the realm's nodes anew.
        let _ = book.draws(realm, [2, 2], &[7], &compute);
        assert_eq!(book.held(realm), 1);
        let _ = book.draws(realm, [2, 2], &[2], &compute);
        assert_eq!(book.held(realm), 1);
        let _ = book.draws(realm, [3, 3], &[3], &compute);
        assert_eq!(book.held(realm), 1, "a draw used once is not kept");
        book.forget(realm);
        assert_eq!((book.words(realm), book.held(realm)), (None, 0));
    }

    /// ★ THE CANOPY WORD IS THE CROWNS' OWN COVER (B360): where the canopy law ran, the herbs that take the floor under an open
    /// canopy (B325) leave the crowns' share whole — without the law's forms, the floor's litter stands for it as before.
    #[test]
    fn the_canopy_word_is_the_crowns_cover_under_the_herbs() {
        let land = NodeDraw::Land {
            exposure: 0.0,
            rock: [0.0, 0.5, 0.0, 0.25, 0.25],
            cover: {
                let mut c = [0.0; MATERIALS];
                c[Material::Soil.index()] = 1.0;
                c
            },
            plant: 0.0,
            form: LifeForm::Grass as u8,
            soil_m: 1.0,
            recharge: 0.0,
            floor: [0.0; 3],
        };
        let mut own = [0.0; crate::ecotone::KINDS];
        own[LifeForm::Grass as usize] = 0.6;
        own[crate::ecotone::CROWN_COVER] = 0.4;
        own[crate::ecotone::CROWN_BROAD] = 1.0;
        let shore = (
            crate::wet::Beach::default(),
            crate::wet::SeaTexel::default(),
        );
        let w = texel_words_plants(&[(1.0, Some(land))], 0.0, shore, false, Some(own), None);
        assert_eq!((w.canopy, w.broad), (0.4, 1.0));
        let w = texel_words_plants(&[(1.0, Some(land))], 0.0, shore, false, None, None);
        assert_eq!((w.canopy, w.broad), (0.0, 0.0));
    }
}
