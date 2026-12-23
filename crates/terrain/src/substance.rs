//! ★ THE SUBSTANCE LAWS AT NODE SCALE — ONE FUNCTION, BOTH HOSTS (the surface design
//! `docs/investigation/2026-11-02/surface_design.md` §3.1–§3.2 and §4.2's stated fallback; rulings B178–B180; the owner's
//! choice after B180: *"Node laws on both hosts first"*). What lies on the ground of a macro node — bare rock of its
//! province, the weathered rock face, a soil by its weathering, a playa's salt, the airless regolith, the ice — from the
//! artifact's own rows and the body's words, nothing else: the planet's shard and every client compute the same shares
//! from the same rows, under the float fence ([`Gf`]), and no byte crosses for it.
//!
//! **THE LAWS** (the bench's, `crates/bins/examples/substance_bench.rs`, `docs/investigation/2026-11-03/substance_bench_L1a.md`;
//! each constant below with its source and its mark: [V] read at its source, [B] the record second-hand, [M] memory):
//! - **U, the rise** — the joint law read backwards in the MACRO SOLVE'S FORM (ruling B180 item 1): `U = K·(k/k_b)·Q·S^n`
//!   over the node's link to its receiver — `K`, `n` the generator's (Adams et al. 2020), `k/k_b` the rock's erodibility
//!   over the basement's (`strata::Province::erodibility_q8`, the sweep's `JointStep`), `S` the drop to the receiver's BASE
//!   (a sea's or a lake's level where the receiver is under water) over the chord, read only for `0 < S < tan 35°`;
//!   `Q` the LAW'S WATER (the rain over the area that drains through the node, B51).
//! - **N2** — Manabe 1969's bucket on the annual means: `α = min(1, P/PET)`, PET read back from the aridity byte.
//! - **N3** — West, Galy & Bickle 2005's weathering degree `W/(χ·ε)` (their Eq. 2 and Eq. 7).
//! - **S1** — Heimsath et al. 1997's soil production law, its own transient solution at the landscape's time (the body's
//!   age, ruling B179 Q1's NAMED INTERIM).
//! - **S2** — bare rock by the exposure `E/P₀` (soil-mantled under one, the patchy weathered face to two, rock past it;
//!   DiBiase, Heimsath & Whipple 2012) and the threshold slope `tan 35°`.
//! - **N5** — the playa: the FLOOR of a closed basin — the land pit where the rows' own water ends, and the flats that
//!   drain to such an end across flats only (see [`node`]).
//! - **The regolith** where no air screens the impacts; **the ice** by the row's ICE facies bit.
//!
//! ★ **THE LAW'S WATER ON BOTH HOSTS.** `Q` sums the rain over every node upstream — rows a client does not hold (a client
//! holds the tiles under its eye). The one node-local word that carries the upstream water is the row's DISCHARGE byte, the
//! budget's own water (the Turc–Pike runoff over the same receivers, less what a spilling lake hands the air). So by default
//! `Q` is RECOVERED from it by the node's own ratio of rain to runoff ([`law_water_of_row`]): exact on a headwater node and
//! wherever the climate upstream is the node's own; it overstates the water of a dry lowland fed by a wet range (the
//! MEASURED spread is in `docs/investigation/2026-11-03/substance_node_draw.md`). The exact sum over every row,
//! [`law_water`], is the shard's and the bench's; [`node`] takes it in place of the recovery when a caller holds it.
//!
//! **Example.** A client holds the tile under a walker on the home planet's belt. A node there rises at 0.02 mm a year by
//! the law read backwards — a quarter of Heimsath's production — under a temperate wet climate: [`node`] answers a
//! moderate soil 2.3 m deep, the share whole on [`Material::Soil`]; its neighbour up the range rises at 0.3 mm a year,
//! four times the production, and reads its province's bare rock, a quarter each of slate, marble, granite and quartzite.

use crate::artifact::{
    Artifact, DRY_M, FACIES_SHIFT, RECEIVER_NONE, RECEIVER_SLOT_MASK, Row, TileCache,
};
use crate::body::TAN_REPOSE;
use crate::climate::{ARIDITY_HYPER_RATIO, ARIDITY_WET_RATIO, runoff_mm_yr};
use crate::fine::l1::decode_class;
use crate::gf::Gf;
use crate::land::CONTINENTAL_CRUST_DENSITY_KGM3;
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::solve::{FACIES_ICE, FACIES_LAKE, FACIES_SEA, JOINT_K_LP, JOINT_N, SolveWords};
use crate::strata::{DEFAULT_PROVINCE, Province, Stratum};

pub mod ecotone;
pub mod floor;
pub mod shrub;

// ---- THE LAWS' CONSTANTS ----------------------------------------------------------------------------------------------

/// Heimsath, Dietrich, Nishiizumi & Finkel 1997 (Nature 388, 358–361), Tennessee Valley, California: the soil production
/// rate on bare bedrock, 77 m/Myr, in m/yr. [B] (the record gives 0.08 mm/yr under this citation); the primary table
/// UNVERIFIED.
pub const P0_M_YR: f64 = 77.0e-6;
/// The same law's depth scale, `1/α` with `α` = 0.023 cm⁻¹, in metres. [B] (the record: `k` 2–4 m⁻¹).
pub const H0_M: f64 = 1.0 / 2.3;
/// DiBiase, Heimsath & Whipple 2012 / Heimsath, DiBiase & Whipple 2012: the soil stays patchy to about twice the production
/// maximum, `E/P₀ ≈ 2` (the surface design §3.2 S2); the patchy band's split is its own term (B180 item 1: benched before L2).
pub const PATCHY_END: f64 = 2.0;

// ---- THE SOIL'S PRODUCTION BY CLIMATE AND THE LANDSLIDES' BARE SHARE (rulings B374–B376) ------------------------------------

/// ★ THE REFERENCE BODY'S WATER A YEAR, mm, and its mean air, K: the Oregon Coast Range (B227 Q1's one calibration body; Anderson
/// et al. 2002, GSA Bull. 114, CB1: 1.6–1.8 m/yr, ~9 °C) — where the soil's production is `crate::soil::SOIL_P0_M_YR` (268 m/Myr).
pub const PRODUCTION_W_REF_MM_YR: f64 = 1_700.0;
pub const PRODUCTION_T_REF_K: f64 = 282.15;
/// ★ THE WEATHERING'S ACTIVATION ENERGY over the gas constant, K: 77 kJ/mol (Norton, Molnar & Schlunegger 2014, Geomorphology
/// 204:510, eq. 7, from Velbel 1993 and White & Blum 1995) over 8.314 J/(mol·K).
pub const PRODUCTION_EA_OVER_R_K: f64 = 77_000.0 / 8.314;
/// ★ THE COVER'S DEPTH AND THE LANDSLIDES' DEPTH, m (ruling B375's DERIVED law, MARKED: a place is bare when a landslide stripped it
/// within the time its soil needs to cover it again, `k = (ρs/ρr)·h_c/d`; Earth's named calibrations, h_c ≈ 0.1 m, d ≈ 0.7 m: k ≈ 0.071,
/// the San Gabriels' rock exposure (DiBiase et al. 2012) fitting 0.068 ± 4.4 points; ~30× across Earth's ranges, stated).
pub const LANDSLIDE_COVER_M: f64 = 0.1;
pub const LANDSLIDE_DEPTH_M: f64 = 0.7;

/// ★ THE SOIL'S PRODUCTION ON BARE ROCK BY THE PLACE'S CLIMATE, m/yr of rock (ruling B374): Norton et al. 2014's eq. 7 —
/// `P₀ = P₀,ref·(W/W_ref)·exp(−Ea/R·(1/T − 1/T_ref))` — at the Oregon Coast Range, `W` the place's rain (mm/yr), `T` its air (K).
/// Example: Oregon's own 1 700 mm at 282.15 K gives 268 m/Myr; half the rain 134; ten kelvin colder ~0.34 of it.
#[must_use]
pub fn soil_production_m_yr(rain_mm_yr: Gf, t_k: Gf) -> Gf {
    if t_k <= Gf::ZERO {
        return Gf::ZERO;
    }
    let warmth = (-(Gf::from_f64(PRODUCTION_EA_OVER_R_K)
        * (Gf::ONE / t_k - Gf::from_f64(1.0 / PRODUCTION_T_REF_K))))
    .exp();
    Gf::from_f64(crate::soil::SOIL_P0_M_YR)
        * (rain_mm_yr / Gf::from_f64(PRODUCTION_W_REF_MM_YR))
        * warmth
}

/// ★ THE LANDSLIDES' BARE SHARE (ruling B375, a DERIVED law, MARKED): `1 − exp(−k·max(0, E/P₀ − 1))`, `E` the rock's lowering and `P₀`
/// the soil's production (both m/yr), `k = (ρs/ρr)·h_c/d`. Nought where the production keeps up; whole where there is none.
/// Example: `E/P₀` 2 → 7 %, 5 → 25 %, 10 → 47 %, 60 → 98 %.
#[must_use]
pub fn landslide_bare_share(e_m_yr: Gf, p0_m_yr: Gf) -> Gf {
    if p0_m_yr <= Gf::ZERO {
        return Gf::ONE;
    }
    let k = Gf::from_f64(LANDSLIDE_COVER_M / (crate::soil::ROCK_OVER_SOIL * LANDSLIDE_DEPTH_M));
    let excess = (e_m_yr / p0_m_yr - Gf::ONE).greater(Gf::ZERO);
    Gf::ONE - (-(k * excess)).exp()
}

/// The province's bare rock over the share `f` of the ground and the soil `soil` over the rest, in whole shares (the soil the
/// remainder, so they sum to one).
fn rock_over_soil(rock: Shares, soil: Material, f: Gf) -> Shares {
    let mut out = [0u16; MATERIALS];
    let mut sum = 0u32;
    for (o, &r) in out.iter_mut().zip(rock.iter()).take(ROCK_MATERIALS) {
        let v = (Gf::from_i64(i64::from(r)) * f + Gf::from_f64(0.5))
            .to_i64_floor()
            .clamp(0, i64::from(SHARE_ONE));
        *o = v as u16;
        sum += v as u32;
    }
    out[soil.index()] = (u32::from(SHARE_ONE).saturating_sub(sum)) as u16;
    out
}
/// West, Galy & Bickle 2005 (EPSL 235, 211–228) Eq. 2 [V]: the weight fraction of soluble cations, 0.08 ± 0.02.
pub const WEST_CHI: f64 = 0.08;
/// West et al. 2005 Eq. 7 and Table 4 [V] (the C = 0 fit): K 2.82 ± 0.39 t km⁻² yr⁻¹, a 0.37 ± 0.09, b 0.73 ± 0.20,
/// E_a 63 ± 14 kJ/mol; the data set's log means ε₀ 412 t km⁻² yr⁻¹, q₀ 1 506 mm/yr, T₀ 11.1 °C; R 8.3144 J mol⁻¹ K⁻¹.
pub const WEST_K: f64 = 2.82;
pub const WEST_A: f64 = 0.37;
pub const WEST_B: f64 = 0.73;
pub const WEST_EA_J_MOL: f64 = 63_000.0;
pub const WEST_E0_T_KM2_YR: f64 = 412.0;
pub const WEST_Q0_MM_YR: f64 = 1_506.0;
pub const WEST_T0_K: f64 = 284.25;
pub const WEST_GAS_R: f64 = 8.3144;

/// The shares' whole: a node's shares sum to it exactly. Every law here gives whole kinds or a province's quarters, so the
/// shares are exact in it.
pub const SHARE_ONE: u16 = 4_096;
/// A province's rock: a quarter of the whole (the bed draw's expectation: half hard, half soft, an even pick in each pair —
/// `cell.rs` `bed_rock`, W5's assumed half).
const QUARTER: u16 = SHARE_ONE >> 2;

// ---- THE MATERIALS ----------------------------------------------------------------------------------------------------

/// How many materials: the surface design §6.1's sixteen (the import manifest's `kind` words, `ground_materials.json`) and
/// glacier ice (no layer yet: drawn at its law colour).
pub const MATERIALS: usize = 17;
/// The rock materials come first: `0..ROCK_MATERIALS`.
pub const ROCK_MATERIALS: usize = 5;

/// ★ THE DRAWN MATERIALS, in the import manifest's layer order; [`Material::kind_word`] is the manifest's `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Material {
    Basalt = 0,
    Granite = 1,
    Sandstone = 2,
    Limestone = 3,
    Shale = 4,
    WeatheredRockFace = 5,
    SoilYoung = 6,
    Soil = 7,
    SoilDeveloped = 8,
    SoilWeathered = 9,
    Gravel = 10,
    Alluvium = 11,
    Sand = 12,
    Salt = 13,
    Snow = 14,
    Regolith = 15,
    GlacierIce = 16,
}

impl Material {
    pub const ALL: [Material; MATERIALS] = [
        Material::Basalt,
        Material::Granite,
        Material::Sandstone,
        Material::Limestone,
        Material::Shale,
        Material::WeatheredRockFace,
        Material::SoilYoung,
        Material::Soil,
        Material::SoilDeveloped,
        Material::SoilWeathered,
        Material::Gravel,
        Material::Alluvium,
        Material::Sand,
        Material::Salt,
        Material::Snow,
        Material::Regolith,
        Material::GlacierIce,
    ];

    /// The import manifest's `kind` word (`crates/surface-import/ground_materials.json`).
    #[must_use]
    pub const fn kind_word(self) -> &'static str {
        match self {
            Material::Basalt => "basalt",
            Material::Granite => "granite",
            Material::Sandstone => "sandstone",
            Material::Limestone => "limestone",
            Material::Shale => "shale",
            Material::WeatheredRockFace => "weathered_rock_face",
            Material::SoilYoung => "soil_young",
            Material::Soil => "soil",
            Material::SoilDeveloped => "soil_developed",
            Material::SoilWeathered => "soil_weathered",
            Material::Gravel => "gravel",
            Material::Alluvium => "alluvium",
            Material::Sand => "sand",
            Material::Salt => "salt",
            Material::Snow => "snow",
            Material::Regolith => "regolith",
            Material::GlacierIce => "glacier_ice",
        }
    }

    /// The material of a kind word; `None` for a word no material owns.
    #[must_use]
    pub fn of_kind_word(word: &str) -> Option<Material> {
        Material::ALL.into_iter().find(|m| m.kind_word() == word)
    }

    /// Its place in [`Material::ALL`] and in a [`Shares`] array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// The material group of a stratum of the bed map (the surface design §6.1's six rock groups; the weathered face is a law's,
/// not a stratum's).
#[must_use]
pub const fn rock_material(s: Stratum) -> Material {
    match s {
        Stratum::Basalt | Stratum::Gabbro => Material::Basalt,
        Stratum::Granite | Stratum::Andesite | Stratum::Quartzite => Material::Granite,
        Stratum::Sandstone => Material::Sandstone,
        Stratum::Limestone | Stratum::Marble => Material::Limestone,
        _ => Material::Shale,
    }
}

/// A node's shares by material, in [`SHARE_ONE`]: a land node's sum to it exactly.
pub type Shares = [u16; MATERIALS];

/// ★ A PROVINCE'S FOUR ROCKS: each a quarter, by its material group — the expectation of the generator's bed draw (the
/// fine solves' beds and the cell pass's veneer band). The ground SHOWS [`bare_rock`].
#[must_use]
pub fn province_rocks(p: Province) -> Shares {
    let mut out = [0u16; MATERIALS];
    for s in p.rocks() {
        out[rock_material(s).index()] += QUARTER;
    }
    out
}

/// ★ A PROVINCE'S BARE ROCK AS THE GROUND SHOWS IT (ruling B247 item 1; B226 item 2: no bed on unlayered basement): no bed
/// at a fixed radius — a BASEMENT province is its one massive rock whole ([`Province::massive_rock`]: the shield's granite,
/// the rift's and the new floor's basalt), and a LAYERED province (the folded belt, the shelf, the deep sediment) its
/// stack's composition, each of its four rocks a quarter ([`province_rocks`]), its units under the 16 m cell
/// (`docs/investigation/2026-11-11/world_move_outcrop_design.md` §4.2). Nothing here reads a height, so no rock changes along
/// a contour. The rock kind under every cover until the world move's column (the outcrop rule, C14) says which package
/// stands at the surface; the node law ([`node`]) reads it on both hosts.
///
/// **Example.** The treeline stand's mountainside on the crystalline shield shows granite from its foot to its crest; a
/// folded belt beside it shows its sandstone, limestone, slate and quartzite blended as the stack, at every height alike.
#[must_use]
pub fn bare_rock(p: Province) -> Shares {
    match p.massive_rock() {
        Some(rock) => whole(rock_material(rock)),
        None => province_rocks(p),
    }
}

/// The whole share on one material.
#[must_use]
pub fn whole(m: Material) -> Shares {
    let mut out = [0u16; MATERIALS];
    out[m.index()] = SHARE_ONE;
    out
}

// ---- THE INPUTS ---------------------------------------------------------------------------------------------------------

/// ★ THE BODY'S WORDS the laws read: whether air screens the impacts and carries rain, and the landscape's time (the
/// body's age, ruling B179 Q1's NAMED INTERIM until the solve stores each node's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubstanceWords {
    pub has_air: bool,
    pub age_yr: u64,
    /// ★ The body's year, seconds (the told orbit's; ruling B220: the plants' degree-days count its days).
    pub year_s: u64,
    /// ★ The air's pressure at the sea's level, whole pascals, and its scale height, whole metres (the charter's; ruling
    /// B220: the plants' carbon dioxide and their leaves' chemistry read the air's pressure at each node's height); `None` on
    /// an airless body.
    pub p_sea_pa: Option<u32>,
    pub scale_height_m: Option<u32>,
}

impl SubstanceWords {
    /// The words of a body's solve words.
    #[must_use]
    pub fn of(words: &SolveWords) -> SubstanceWords {
        SubstanceWords {
            has_air: words.has_air(),
            age_yr: words.age_yr,
            year_s: words.year_s,
            p_sea_pa: words.p_surf_pa,
            scale_height_m: words.scale_height_m,
        }
    }
}

/// ★ WHERE THE ROWS COME FROM: the whole artifact (the shard, the bench) or the tiles a client holds — `None` for a row the
/// host does not hold, and then the law that needs it answers nothing rather than a guess.
pub trait Rows {
    fn row(&self, node: u32) -> Option<Row>;
}

impl Rows for Artifact {
    fn row(&self, node: u32) -> Option<Row> {
        self.rows.get(node as usize).copied()
    }
}

impl Rows for TileCache {
    fn row(&self, node: u32) -> Option<Row> {
        TileCache::row(self, node)
    }
}

/// ★ WHAT ONE EVALUATION READS: the body's lattice, the rows, the body's sea ([`DRY_M`] for none) and its words.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub lattice: &'a MacroLattice,
    pub rows: &'a dyn Rows,
    pub sea_m: i16,
    pub words: SubstanceWords,
}

// ---- THE ANSWER ---------------------------------------------------------------------------------------------------------

/// Why a land node's rise has the reading it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rise {
    /// Read: `0 < S < tan 35°` and water.
    Read,
    /// No receiver: the water ends here.
    Sink,
    /// `S ≤ 0` to the receiver's base.
    Flat,
    /// `S ≥ tan 35°`: the threshold regime (rock).
    Steep,
    /// No water reaches the link.
    Dry,
}

/// ★ ONE LAND NODE'S LAWS: its rise and the readings the census prints, its province, and its shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub rise: Rise,
    /// U in m/yr (nought where unread).
    pub u_m_yr: Gf,
    /// α; `None` on an airless body.
    pub alpha: Option<Gf>,
    /// The weathering degree; `None` where the law does not run.
    pub degree: Option<Gf>,
    /// The soil depth in metres; `None` where the soil law does not run (a rock, playa, ice or regolith node).
    pub soil_m: Option<Gf>,
    pub province: Province,
    pub shares: Shares,
}

/// ★ A NODE'S GROUND: land with its laws, or standing water (the sea or a lake, whose floor the laws here do not name).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ground {
    Land(Node),
    Water,
}

// ---- THE ROWS' WORDS ----------------------------------------------------------------------------------------------------

fn facies(row: Row) -> u8 {
    row.receiver_facies >> FACIES_SHIFT
}

/// Whether the row stands in the sea.
#[must_use]
pub fn is_sea(row: Row) -> bool {
    facies(row) & FACIES_SEA != 0
}

/// Whether the row stands in a lake (and not in the sea).
#[must_use]
pub fn is_lake(row: Row) -> bool {
    (facies(row) & FACIES_LAKE != 0) & !is_sea(row)
}

/// The node's receiver by its row's slot, or [`NO_NODE`] where the water ends.
#[must_use]
pub fn receiver(lattice: &MacroLattice, node: u32, row: Row) -> u32 {
    if row.receiver_facies & RECEIVER_NONE != 0 {
        NO_NODE
    } else {
        lattice.neighbours(node)[usize::from(row.receiver_facies & RECEIVER_SLOT_MASK)]
    }
}

/// The receiver's BASE in metres: a sea's level where it stands in the sea, a lake's where in a lake, never under its
/// ground (B94's base level).
fn base_m(row: Row, sea_m: i16) -> Gf {
    let z = Gf::from_i32(i32::from(row.z_m));
    let level = if is_sea(row) {
        sea_m
    } else if is_lake(row) {
        row.water_m
    } else {
        DRY_M
    };
    if level == DRY_M {
        z
    } else {
        z.greater(Gf::from_i32(i32::from(level)))
    }
}

/// The middle of a logarithm class's step (`artifact::log2_class(v, frac)`), by the generator's own inverse.
fn class_mid(class: u8, frac: u32) -> Gf {
    let lo = Gf::from_i64(decode_class(class, frac) as i64);
    let hi = Gf::from_i64(decode_class(class.saturating_add(1), frac) as i64);
    Gf::HALF * (lo + hi)
}

/// The row's rain, mm/yr.
#[must_use]
pub fn rain_mm_yr(row: Row) -> Gf {
    class_mid(row.rain, 4)
}

/// The row's annual mean temperature, K (the class's middle).
#[must_use]
pub fn temperature_k(row: Row) -> Gf {
    Gf::from_i32(i32::from(row.temperature)) + Gf::from_f64(173.5)
}

/// ★ `PET/P` read back from the aridity byte on the UNEP axis (`climate::aridity_q8`'s inverse; a bound at its two ends);
/// `None` where no rain falls.
#[must_use]
pub fn pet_ratio(row: Row) -> Option<Gf> {
    if rain_mm_yr(row) <= Gf::ZERO {
        return None;
    }
    let lo = Gf::from_f64(ARIDITY_WET_RATIO).ln();
    let hi = Gf::from_f64(ARIDITY_HYPER_RATIO).ln();
    let s = Gf::from_i32(i32::from(row.aridity)) / Gf::from_i64(255);
    Some((lo + s * (hi - lo)).exp())
}

/// The row's runoff by the generator's Turc–Pike form on `P` and `PET = ratio·P`, mm/yr; nought with no rain.
#[must_use]
pub fn runoff_of_row(row: Row) -> Gf {
    let p = rain_mm_yr(row);
    pet_ratio(row).map_or(Gf::ZERO, |x| runoff_mm_yr(p, x * p))
}

/// ★ THE LAW'S WATER RECOVERED FROM THE ROW, m³/yr: the row's discharge (the budget's own water, mm·m²/yr) times the node's
/// own rain over its runoff. Exact on a headwater node (its discharge is its own runoff on its own area) and wherever the
/// climate upstream is the node's own; nought with no runoff.
#[must_use]
pub fn law_water_of_row(row: Row) -> Gf {
    let runoff = runoff_of_row(row);
    if runoff <= Gf::ZERO {
        return Gf::ZERO;
    }
    let d = Gf::from_i64(decode_class(row.discharge_log, 2) as i64) / Gf::from_i64(1_000);
    d * rain_mm_yr(row) / runoff
}

/// ★ THE LAW'S WATER OVER EVERY ROW, m³/yr (B51's `Q = A·R`): each node's rain on its area summed down the rows' receivers in
/// Kahn's order — the shard's and the bench's (it reads every row) — and how many nodes stand in a receiver cycle (none
/// receive water from it).
#[must_use]
pub fn law_water(lattice: &MacroLattice, rows: &[Row]) -> (Vec<Gf>, usize) {
    let n = rows.len();
    let recv: Vec<u32> = (0..n as u32)
        .map(|i| receiver(lattice, i, rows[i as usize]))
        .collect();
    let mut indeg = vec![0u32; n];
    for &r in &recv {
        if r != NO_NODE {
            indeg[r as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
    let mut q = vec![Gf::ZERO; n];
    let mut k = 0;
    while k < order.len() {
        let i = order[k] as usize;
        q[i] += rain_mm_yr(rows[i]) / Gf::from_i64(1_000)
            * Gf::from_i64(lattice.area_m2(i as u32) as i64);
        let r = recv[i];
        if r != NO_NODE {
            let r = r as usize;
            let add = q[i];
            q[r] += add;
            indeg[r] -= 1;
            if indeg[r] == 0 {
                order.push(r as u32);
            }
        }
        k += 1;
    }
    (q, n - order.len())
}

// ---- THE LAWS -----------------------------------------------------------------------------------------------------------

/// ★ N3: West et al. 2005's degree `W/(χ·ε)` for a lowering (m/yr), a runoff (mm/yr) and a temperature (K): nought with no
/// runoff, one (the transport limit) with no lowering.
#[must_use]
pub fn weathering_degree(e_m_yr: Gf, q_mm_yr: Gf, t_k: Gf) -> Gf {
    if q_mm_yr <= Gf::ZERO {
        return Gf::ZERO;
    }
    if e_m_yr <= Gf::ZERO {
        return Gf::ONE;
    }
    // t km⁻² yr⁻¹.
    let eps = e_m_yr * Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3) * Gf::from_i64(1_000);
    let arrhenius = (-(Gf::from_f64(WEST_EA_J_MOL) / Gf::from_f64(WEST_GAS_R))
        * (Gf::ONE / t_k - Gf::ONE / Gf::from_f64(WEST_T0_K)))
    .exp();
    let wk = Gf::from_f64(WEST_K)
        * (eps / Gf::from_f64(WEST_E0_T_KM2_YR)).powf(Gf::from_f64(WEST_A))
        * (q_mm_yr / Gf::from_f64(WEST_Q0_MM_YR)).powf(Gf::from_f64(WEST_B))
        * arrhenius;
    (wk / (Gf::from_f64(WEST_CHI) * eps)).lesser(Gf::ONE)
}

/// ★ S1: the soil depth by Heimsath's transient solution, metres, never under nought; `h₀·ln(1 + P₀t/h₀)` with no lowering.
#[must_use]
pub fn soil_depth_m(e_m_yr: Gf, t_yr: Gf) -> Gf {
    let (p0, h0) = (Gf::from_f64(P0_M_YR), Gf::from_f64(H0_M));
    if e_m_yr <= Gf::ZERO {
        return h0 * (Gf::ONE + p0 * t_yr / h0).ln();
    }
    let r = p0 / e_m_yr;
    let arg = r + (Gf::ONE - r) * (-(e_m_yr * t_yr / h0)).exp();
    (h0 * arg.ln()).greater(Gf::ZERO)
}

/// The rise's class and U (m/yr) over the slope `s` (`None`: no receiver), the law's water `q` (m³/yr) and the province.
fn rise_of(s: Option<Gf>, q: Gf, province: Province) -> (Rise, Gf) {
    let Some(s) = s else {
        return (Rise::Sink, Gf::ZERO);
    };
    if s <= Gf::ZERO {
        return (Rise::Flat, Gf::ZERO);
    }
    if s >= Gf::from_f64(TAN_REPOSE) {
        return (Rise::Steep, Gf::ZERO);
    }
    if q <= Gf::ZERO {
        return (Rise::Dry, Gf::ZERO);
    }
    let rock = Gf::from_i64(i64::from(province.erodibility_q8()))
        / Gf::from_i64(i64::from(Province::CrystallineBasement.erodibility_q8()));
    let u = Gf::from_f64(JOINT_K_LP) * rock * q * s.powf(Gf::from_f64(JOINT_N));
    (Rise::Read, u)
}

/// The slope from `node` (its row `row`) to its receiver `r`: the drop to the receiver's base over the chord; `None` where
/// the receiver's row is not held.
fn slope(ctx: &Context<'_>, node: u32, row: Row, r: u32) -> Option<Gf> {
    let rr = ctx.rows.row(r)?;
    let chord = Gf::from_i64(i64::from(ctx.lattice.chord_m(node, r).max(1)));
    Some((Gf::from_i32(i32::from(row.z_m)) - base_m(rr, ctx.sea_m)) / chord)
}

/// ★ N5's FLOOR: whether the water of a flat node, through its receiver `r`, ends in a closed basin ACROSS FLATS ONLY — the
/// chain of receivers goes on through lake nodes and land flats (`S ≤ 0`) and answers one where it ends (no receiver: a
/// land pit or a closed lake), nought where it reaches the sea or a land node whose water goes on downhill (`S > 0`: the
/// flat is not the basin's floor). `None` where a row on the chain is not held. A receiver cycle (none MEASURED in THE
/// world) answers nought once it has walked every node.
fn closed_floor(ctx: &Context<'_>, mut at: u32) -> Option<bool> {
    let mut steps = 0usize;
    loop {
        let row = ctx.rows.row(at)?;
        if is_sea(row) {
            return Some(false);
        }
        let next = receiver(ctx.lattice, at, row);
        if next == NO_NODE {
            return Some(true);
        }
        if !is_lake(row) && slope(ctx, at, row, next)? > Gf::ZERO {
            return Some(false);
        }
        steps += 1;
        if steps > ctx.lattice.node_count() {
            return Some(false);
        }
        at = next;
    }
}

/// ★ THE NODE'S LAWS from the rows (see the module's head): `None` where a row the laws read is not held; [`Ground::Water`]
/// for a node in the sea or a lake. `law_water`: the law's water in m³/yr where the caller holds it ([`law_water`]), else
/// the recovery from the row ([`law_water_of_row`]) — what every host reads in the game.
///
/// The order of the laws, the first that holds deciding: the ICE facies → glacier ice; no air → regolith; no rain → the
/// province's bare rock; the closed basin's floor → salt; the threshold slope → bare rock; else by `E/P₀` (`E = U`): past
/// [`PATCHY_END`] bare rock, past one the weathered face, else a soil by the quarter of the weathering degree.
#[must_use]
pub fn node(ctx: &Context<'_>, node: u32, law_water: Option<Gf>) -> Option<Ground> {
    let row = ctx.rows.row(node)?;
    if is_sea(row) | is_lake(row) {
        return Some(Ground::Water);
    }
    let province = Province::from_code(row.province).unwrap_or(DEFAULT_PROVINCE);
    let r = receiver(ctx.lattice, node, row);
    let s = if r == NO_NODE {
        None
    } else {
        Some(slope(ctx, node, row, r)?)
    };
    let p = rain_mm_yr(row);
    let runoff = runoff_of_row(row);
    let has_air = ctx.words.has_air;
    let alpha = has_air.then(|| pet_ratio(row).map_or(Gf::ZERO, |x| (Gf::ONE / x).lesser(Gf::ONE)));
    let q = law_water.unwrap_or_else(|| law_water_of_row(row));
    let (rise, u) = rise_of(s, q, province);
    let wet = has_air & (p > Gf::ZERO);
    // The closed basin's floor: a land pit (the water ends on land), or a flat whose water ends in one across flats.
    let playa = if wet {
        match rise {
            Rise::Sink => true,
            Rise::Flat => closed_floor(ctx, r)?,
            _ => false,
        }
    } else {
        false
    };
    let mut out = Node {
        rise,
        u_m_yr: u,
        alpha,
        degree: None,
        soil_m: None,
        province,
        shares: bare_rock(province),
    };
    if facies(row) & FACIES_ICE != 0 {
        out.shares = whole(Material::GlacierIce);
    } else if !has_air {
        out.shares = whole(Material::Regolith);
    } else if playa {
        out.shares = whole(Material::Salt);
    } else if wet & (rise != Rise::Steep) {
        let degree = weathering_degree(u, runoff, temperature_k(row));
        out.degree = Some(degree);
        // ★ THE LANDSLIDES' ROCK OVER THE CLIMATE'S SOIL (rulings B374–B376, in place of the step at `PATCHY_END` Tennessee Valley P₀s):
        // the bare share by the rock's lowering over the soil's production at the node's own rain and air; the soil its weathering
        // names on the rest, its depth the transient soil's at the body's age.
        let p0 = soil_production_m_yr(p, temperature_k(row));
        let f = landslide_bare_share(u, p0);
        let quarter = (degree * Gf::from_i64(4)).to_i64_floor().clamp(0, 3) as usize;
        let soil = Material::ALL[Material::SoilYoung.index() + quarter];
        out.soil_m = Some(soil_depth_m(u, Gf::from_i64(ctx.words.age_yr as i64)));
        out.shares = rock_over_soil(bare_rock(province), soil, f);
    }
    Some(Ground::Land(out))
}

// ---- THE COVER (S7) ---------------------------------------------------------------------------------------------------

/// ★ THE COVER'S LIFE FORM (the surface design §3.2 S7, ruling B220): what a node's dominant plants are, by BIOME1's
/// dominance (Prentice et al. 1992) — the ground textures and, later, the grass and the trees read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LifeForm {
    /// No plant type lives (polar desert, or no life).
    Bare = 0,
    /// Desert shrubs, hot or cold: sparse.
    Desert = 1,
    /// Cold grass and shrub (the tundra's mosses, lichens and dwarf shrubs).
    Tundra = 2,
    /// Grass and shrub, warm or cool: the steppe, the meadow, the savanna's grass.
    Grass = 3,
    /// Sclerophyll and succulent woods and scrub.
    Scrub = 4,
    /// Broad-leaved forest: tropical, warm-temperate evergreen, temperate summergreen.
    Broadleaf = 5,
    /// Conifer forest: cool-temperate and boreal.
    Conifer = 6,
}

/// The life forms' count.
pub const LIFE_FORMS: usize = 7;

impl LifeForm {
    /// Every life form in its byte's order.
    pub const ALL: [LifeForm; LIFE_FORMS] = [
        LifeForm::Bare,
        LifeForm::Desert,
        LifeForm::Tundra,
        LifeForm::Grass,
        LifeForm::Scrub,
        LifeForm::Broadleaf,
        LifeForm::Conifer,
    ];

    /// ★ The import manifest's `kind` word of the ground under the form's plants (ruling B220; the bare form's is no layer's).
    #[must_use]
    pub const fn kind_word(self) -> &'static str {
        match self {
            LifeForm::Bare => "plant_bare",
            LifeForm::Desert => "plant_desert",
            LifeForm::Tundra => "plant_tundra",
            LifeForm::Grass => "plant_grass",
            LifeForm::Scrub => "plant_scrub",
            LifeForm::Broadleaf => "plant_broadleaf",
            LifeForm::Conifer => "plant_conifer",
        }
    }
}

/// ★ BIOME1's PLANT TYPES (Prentice et al. 1992, Table 1; the limits read from macroBiome 0.4.0's encoding of it, the
/// sources' §6, [B]): `(dominance class, Tc min, Tc max, GDD5 min, GDD0 min, Tw min, α min, α max, is a tree, form)`;
/// `f64::NAN` where Table 1 sets no limit.
type PlantType = (u8, f64, f64, f64, f64, f64, f64, f64, bool, LifeForm);
/// BIOME1's plant types' count ([`kept_types`]' mask has one bit a type, in this order: tropical evergreen, tropical
/// raingreen, warm-temperate evergreen, temperate summergreen, cool-temperate conifer, boreal evergreen conifer, boreal
/// summergreen, sclerophyll, warm grass, cool grass, cold grass, hot desert shrub, cold desert shrub, polar desert).
pub const PLANT_TYPE_COUNT: usize = 14;
const PLANT_TYPES: [PlantType; PLANT_TYPE_COUNT] = {
    const N: f64 = f64::NAN;
    use LifeForm::{Bare, Broadleaf, Conifer, Desert, Grass, Scrub, Tundra};
    [
        (1, 15.5, N, N, N, N, 0.80, N, true, Broadleaf), // tropical evergreen tree
        (1, 15.5, N, N, N, N, 0.45, 0.95, true, Broadleaf), // tropical raingreen tree
        (2, 5.0, N, N, N, N, 0.65, N, true, Broadleaf),  // warm-temperate evergreen tree
        (3, -15.0, 15.5, 1_200.0, N, N, 0.65, N, true, Broadleaf), // temperate summergreen tree
        (3, -19.0, 5.0, 900.0, N, N, 0.65, N, true, Conifer), // cool-temperate conifer
        (3, -35.0, -2.0, 350.0, N, N, 0.75, N, true, Conifer), // boreal evergreen conifer
        (3, N, 5.0, 350.0, N, N, 0.65, N, true, Conifer), // boreal summergreen tree
        (4, 5.0, N, N, N, N, 0.28, N, false, Scrub),     // sclerophyll / succulent
        (5, N, N, N, N, 22.0, 0.18, N, false, Grass),    // warm grass / shrub
        (6, N, N, 500.0, N, N, 0.33, N, false, Grass),   // cool grass / shrub
        (6, N, N, N, 100.0, N, 0.33, N, false, Tundra),  // cold grass / shrub
        (7, N, N, N, N, 22.0, N, N, false, Desert),      // hot desert shrub
        (8, N, N, N, 100.0, N, N, N, false, Desert),     // cold desert shrub
        (9, N, N, N, N, N, N, N, false, Bare),           // polar desert
    ]
};

/// ★ PAULSEN & KÖRNER 2014's TREELINE (TREELIM): a growing season of every day whose mean passes this, °C ...
pub const TREELINE_DAY_C: f64 = 0.9;
/// ... at least this many days long ...
pub const TREELINE_DAYS: f64 = 94.0;
/// ... at this mean, °C, at least.
pub const TREELINE_MEAN_C: f64 = 6.4;

/// ★ A NODE'S PLANTS' CLIMATE (S7's inputs, N1): its coldest and warmest season, its degree-days over nought and five, and
/// whether trees grow by the treeline's season — each season the node's own annual mean plus its climate cell's seasonal
/// anomaly (the record's seasons, ruling B220), a season `year_days / seasons` days long.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantClimate {
    pub tc_c: Gf,
    pub tw_c: Gf,
    pub gdd0: Gf,
    pub gdd5: Gf,
    pub trees: bool,
}

/// The plants' climate of a node of annual mean `t_mean_k` under its cell's seasonal anomalies (kelvin about the cell's own
/// mean, the year's seasons in order) in a year of `year_days` days; `None` for no season.
#[must_use]
pub fn plant_climate(t_mean_k: Gf, anomalies_k: &[Gf], year_days: Gf) -> Option<PlantClimate> {
    if anomalies_k.is_empty() {
        return None;
    }
    let days = year_days / Gf::from_i64(anomalies_k.len() as i64);
    let zero_c = Gf::from_f64(273.15);
    let (mut tc, mut tw) = (Gf::from_f64(1.0e9), Gf::from_f64(-1.0e9));
    let (mut gdd0, mut gdd5) = (Gf::ZERO, Gf::ZERO);
    let (mut season_days, mut season_sum) = (Gf::ZERO, Gf::ZERO);
    for &a in anomalies_k {
        let t = t_mean_k + a - zero_c;
        tc = tc.lesser(t);
        tw = tw.greater(t);
        gdd0 += days * t.greater(Gf::ZERO);
        gdd5 += days * (t - Gf::from_i64(5)).greater(Gf::ZERO);
        if t > Gf::from_f64(TREELINE_DAY_C) {
            season_days += days;
            season_sum += days * t;
        }
    }
    let trees = season_days >= Gf::from_f64(TREELINE_DAYS)
        && season_sum >= Gf::from_f64(TREELINE_MEAN_C) * season_days;
    Some(PlantClimate {
        tc_c: tc,
        tw_c: tw,
        gdd0,
        gdd5,
        trees,
    })
}

/// ★ BIOME1's DOMINANT LIFE FORM (Prentice et al. 1992, Tables 1 and 5): every plant type whose limits pass under the
/// climate and α (a tree only within the treeline's season), the lowest dominance class kept; its form — a class of trees
/// the conifers' alone where no broad-leaved type is kept, the cold grass alone the tundra's.
#[must_use]
pub fn life_form(c: &PlantClimate, alpha: Gf) -> LifeForm {
    kept_types(c, alpha).0
}

/// ★ A PLANT TYPE'S LIFE FORM AND WHETHER IT IS A TREE (BIOME1's Table 1, in [`PLANT_TYPE_COUNT`]'s order); `None` past the
/// last type.
#[must_use]
pub fn plant_type(index: usize) -> Option<(LifeForm, bool)> {
    PLANT_TYPES.get(index).map(|t| (t.9, t.8))
}

/// ★ BIOME1's DOMINANT LIFE FORM AND THE TYPES IT KEEPS (the floor's laws read the kept types' leaves, ruling B230): every
/// plant type of the lowest dominance class whose limits pass, one bit a type in [`PLANT_TYPE_COUNT`]'s order; the form as
/// [`life_form`] states it (the broad-leaved form wherever a broad-leaved type is kept, then the grass, then the first
/// kept type's).
#[must_use]
pub fn kept_types(c: &PlantClimate, alpha: Gf) -> (LifeForm, u16) {
    let a = alpha.to_f64();
    let pass = |lo: f64, x: f64| lo.is_nan() || x >= lo;
    let under = |hi: f64, x: f64| hi.is_nan() || x < hi;
    let (tc, tw, gdd0, gdd5) = (
        c.tc_c.to_f64(),
        c.tw_c.to_f64(),
        c.gdd0.to_f64(),
        c.gdd5.to_f64(),
    );
    let mut best: Option<u8> = None;
    let mut kept: u16 = 0;
    for (i, &(class, tc_min, tc_max, g5, g0, tw_min, a_min, a_max, tree, _)) in
        PLANT_TYPES.iter().enumerate()
    {
        let present = pass(tc_min, tc)
            && under(tc_max, tc)
            && pass(g5, gdd5)
            && pass(g0, gdd0)
            && pass(tw_min, tw)
            && pass(a_min, a)
            && under(a_max, a)
            && (!tree || c.trees);
        if !present {
            continue;
        }
        match best {
            Some(b) if class > b => {}
            Some(b) if class == b => kept |= 1 << i,
            _ => {
                best = Some(class);
                kept = 1 << i;
            }
        }
    }
    let forms = || {
        PLANT_TYPES
            .iter()
            .enumerate()
            .filter(move |(i, _)| kept & (1 << i) != 0)
            .map(|(_, t)| t.9)
    };
    let form = if forms().any(|f| f == LifeForm::Broadleaf) {
        LifeForm::Broadleaf
    } else if forms().any(|f| f == LifeForm::Grass) {
        LifeForm::Grass
    } else {
        forms().next().unwrap_or(LifeForm::Bare)
    };
    (form, kept)
}

/// ★ THE COVER OF A NODE (S7, ruling B220): its life form, and its share of the ground — Liebig's minimum of the plants'
/// green share ([`fapar_max`]) and the soil-mantled share (no plant cover on bare rock, salt or ice); `None` where the body
/// carries no life.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    pub form: LifeForm,
    pub share: Gf,
}

/// ★ CAI et al. 2025's GREENNESS LAW (Cai, Zhu, Harrison, Ryu, Wang, Zhou & Prentice, Commun. Earth Environ. 6:19, Methods
/// and Table S2; fitted to the 95th percentile of MODIS's yearly greatest fAPAR, 2000–2017, R² 0.95): the plants hold the
/// leaves the year's water and light pay for — the water's limit `f0·P·cₐ(1−χ)/(1.6·D·A₀)` and the light's `1 − z/(k·A₀)`.
pub const CAI_F0: f64 = 0.62;
/// ... the leaves' yearly cost, mol C m⁻² a⁻¹ (a Julian year) ...
pub const CAI_Z_MOL_M2_YR: f64 = 13.86;
/// ... Beer's extinction of the canopy (held in the fit) ...
pub const CAI_K: f64 = 0.5;
/// ... and the smooth minimum's sharpness `K` of `−(1/K)·ln(e^(−K·a) + e^(−K·b))`.
pub const CAI_SMOOTH: f64 = 10.0;
/// ★ THE P MODEL (Wang et al. 2017, Stocker et al. 2020; rpmodel's constants, which Cai et al. cite): the quantum yield's
/// scale and its temperature curve `0.352 + 0.022·T − 3.4·10⁻⁴·T²` (Bernacchi et al. 2003), °C ...
pub const PMODEL_KPHIO: f64 = 0.081_785;
const PMODEL_PHI: [f64; 3] = [0.352, 0.022, -3.4e-4];
/// ... the electron transport's limit `c*` (`m·√(1 − (c*/m)^(2/3))`) ...
pub const PMODEL_C_STAR: f64 = 0.41;
/// ... the cost ratio β of carboxylation to transpiration (rpmodel's 146: Cai et al. read the root zone's water through
/// Lavergne et al. 2020's `ln β = 1.81·θ + 4.4`, a soil-moisture field the body does not hold — the stated choice) ...
pub const PMODEL_BETA: f64 = 146.0;
/// ... the CO₂ compensation point at 25 °C under Earth's sea-level air, Pa, and its activation energy, J/mol ...
pub const PMODEL_GAMMA25_PA: f64 = 4.332;
pub const PMODEL_GAMMA_HA: f64 = 37_830.0;
/// ... Rubisco's Michaelis–Menten constants at 25 °C for CO₂ and O₂, Pa, and their activation energies, J/mol ...
pub const PMODEL_KC25_PA: f64 = 39.97;
pub const PMODEL_KC_HA: f64 = 79_430.0;
pub const PMODEL_KO25_PA: f64 = 27_480.0;
pub const PMODEL_KO_HA: f64 = 36_380.0;
/// ... the gas constant (rpmodel's) and the reference air of the constants above.
pub const PMODEL_GAS_R: f64 = 8.3145;
pub const PMODEL_REF_PA: f64 = 101_325.0;
/// ★ THE AIR'S OXYGEN AND CARBON DIOXIDE, mole fractions — Earth's, a NAMED INTERIM until the charter states its air's gases
/// (registered, D-TERRAIN-15): O₂ 0.209476 (rpmodel's) and CO₂ 386 ppm (NOAA's global mean over Cai et al.'s fit years
/// 2000–2017, the air the constants above were fitted under).
pub const AIR_O2_SHARE: f64 = 0.209_476;
pub const AIR_CO2_SHARE: f64 = 386.0e-6;
/// ★ THE WATER'S VISCOSITY RELATIVE TO 25 °C by Vogel's law `μ ∝ 10^(B/(T − C))` (B 247.8 K, C 140 K: within 2 % of IAPWS
/// over 0–40 °C), the P model's `η*`.
pub const VOGEL_B_K: f64 = 247.8;
pub const VOGEL_C_K: f64 = 140.0;
/// ★ THE SUNLIGHT'S PHOTONS, mol per joule of shortwave (Meek et al. 1984, Zhu et al. 2023's factor), and the water's moles
/// a kilogram (a millimetre on a square metre).
pub const PPFD_MOL_J: f64 = 2.04e-6;
pub const WATER_MOL_KG: f64 = 55.51;

/// ★ THE P MODEL'S LIGHT USE of a growing season of mean `t_k`, mean vapour pressure deficit `d_pa` under air of `p_pa`:
/// the carbon a mole of the season's photons fixes at full cover, `φ₀·m·√(1 − (c*/m)^(2/3))`, and the leaves' `χ = cᵢ/cₐ`
/// (`χ = Γ*/cₐ + (1 − Γ*/cₐ)·ξ/(ξ + √D)`, `ξ = √(β(K + Γ*)/(1.6·η*))`), and `cₐ`, Pa.
#[must_use]
pub fn light_use(t_k: Gf, d_pa: Gf, p_pa: Gf) -> (Gf, Gf, Gf) {
    let t25 = Gf::from_f64(298.15);
    let arrhenius =
        |ha: f64| (Gf::from_f64(ha) * (t_k - t25) / (t25 * Gf::from_f64(PMODEL_GAS_R) * t_k)).exp();
    let gamma = Gf::from_f64(PMODEL_GAMMA25_PA) * p_pa / Gf::from_f64(PMODEL_REF_PA)
        * arrhenius(PMODEL_GAMMA_HA);
    let kc = Gf::from_f64(PMODEL_KC25_PA) * arrhenius(PMODEL_KC_HA);
    let ko = Gf::from_f64(PMODEL_KO25_PA) * arrhenius(PMODEL_KO_HA);
    let k_mm = kc * (Gf::ONE + Gf::from_f64(AIR_O2_SHARE) * p_pa / ko);
    let c = Gf::from_f64(VOGEL_C_K);
    let eta = (Gf::from_f64(VOGEL_B_K * std::f64::consts::LN_10)
        * (Gf::ONE / (t_k - c) - Gf::ONE / (t25 - c)))
        .exp();
    let ca = Gf::from_f64(AIR_CO2_SHARE) * p_pa;
    let xi = (Gf::from_f64(PMODEL_BETA) * (k_mm + gamma) / (Gf::from_f64(1.6) * eta)).sqrt();
    let g = gamma / ca;
    let chi = g + (Gf::ONE - g) * xi / (xi + d_pa.greater(Gf::ZERO).sqrt());
    let ci = chi * ca;
    let m = (ci - gamma) / (ci + Gf::TWO * gamma);
    let t_c = t_k - Gf::from_f64(273.15);
    let phi0 = Gf::from_f64(PMODEL_KPHIO)
        * (Gf::from_f64(PMODEL_PHI[0])
            + Gf::from_f64(PMODEL_PHI[1]) * t_c
            + Gf::from_f64(PMODEL_PHI[2]) * t_c * t_c)
            .greater(Gf::ZERO);
    let c_star = Gf::from_f64(PMODEL_C_STAR);
    let jmax = if m > c_star {
        m * (Gf::ONE - (c_star / m).powf(Gf::TWO / Gf::from_i64(3))).sqrt()
    } else {
        Gf::ZERO
    };
    (phi0 * jmax, chi, ca)
}

/// ★ THE YEAR'S GREATEST GREEN SHARE (Cai et al. 2025) of a node whose growing season (its seasons over 0 °C, Zhu et al.
/// 2023) has mean `t_k` and mean vapour pressure deficit `d_pa` and takes `ppfd_mol_m2` of photons, under `rain_mol_m2` of
/// the year's rain and air of `p_pa`, in a year `year_julian` Julian years long: `A₀` the season's carbon at full cover, the
/// water's limit and the light's, their smooth minimum. With `k = 0.5` Beer's gap seen from above is `1 − fAPAR`, so the
/// share of the ground the leaves cover is fAPAR itself. Nought with no light.
#[must_use]
pub fn fapar_max(
    t_k: Gf,
    d_pa: Gf,
    ppfd_mol_m2: Gf,
    rain_mol_m2: Gf,
    p_pa: Gf,
    year_julian: Gf,
) -> Gf {
    fapar_parts(t_k, d_pa, ppfd_mol_m2, rain_mol_m2, p_pa, year_julian).0
}

/// ★ [`fapar_max`]'s green share with its two limits beside it — `(G, W, L)`: the water's limit `W` and the light's `L`
/// (B294: Walter's split reads which of them binds). `W` is infinite (a huge word) with no vapour deficit; all three nought
/// with no light.
#[must_use]
pub fn fapar_parts(
    t_k: Gf,
    d_pa: Gf,
    ppfd_mol_m2: Gf,
    rain_mol_m2: Gf,
    p_pa: Gf,
    year_julian: Gf,
) -> (Gf, Gf, Gf) {
    let (lue, chi, ca) = light_use(t_k, d_pa, p_pa);
    let a0 = lue * ppfd_mol_m2;
    if a0 <= Gf::ZERO {
        return (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    }
    let light = Gf::ONE - Gf::from_f64(CAI_Z_MOL_M2_YR) * year_julian / (Gf::from_f64(CAI_K) * a0);
    if d_pa <= Gf::ZERO {
        return (light.greater(Gf::ZERO), Gf::from_i64(1_000_000), light);
    }
    let water =
        Gf::from_f64(CAI_F0) * rain_mol_m2 * ca * (Gf::ONE - chi) / (Gf::from_f64(1.6) * d_pa * a0);
    let (lo, hi) = if water < light {
        (water, light)
    } else {
        (light, water)
    };
    let k = Gf::from_f64(CAI_SMOOTH);
    (
        (lo - (Gf::ONE + (k * (lo - hi)).exp()).ln() / k).greater(Gf::ZERO),
        water,
        light,
    )
}

/// The cover of a node of plants' climate `c`, α `alpha`, green share `green` ([`fapar_max`]), its soil-mantled share
/// `soil` (one less its rock, salt and ice).
#[must_use]
pub fn cover(c: &PlantClimate, alpha: Gf, green: Gf, soil: Gf) -> Cover {
    let form = life_form(c, alpha);
    let share = if form == LifeForm::Bare {
        Gf::ZERO
    } else {
        green
            .lesser(Gf::ONE)
            .greater(Gf::ZERO)
            .lesser(soil.greater(Gf::ZERO))
    };
    Cover { form, share }
}

/// ★ THE SOIL-MANTLED SHARE of a node's shares (S7's Liebig term): one less its bare rock, the weathered rock face, the salt,
/// the ice and the regolith.
#[must_use]
pub fn soil_mantled(shares: &Shares) -> Gf {
    let one = Gf::from_i64(i64::from(SHARE_ONE));
    let bare: i64 = Material::ALL
        .iter()
        .filter(|m| {
            m.index() < ROCK_MATERIALS
                || matches!(
                    m,
                    Material::WeatheredRockFace
                        | Material::Salt
                        | Material::GlacierIce
                        | Material::Regolith
                )
        })
        .map(|m| i64::from(shares[m.index()]))
        .sum();
    (one - Gf::from_i64(bare)).greater(Gf::ZERO) / one
}

/// ★ THE PLANTS' CLIMATE FROM THE CLIMATE RECORD (S7 on both hosts, ruling B220): each cell's seasonal anomaly (its seasons'
/// surface air less their mean), its seasons' sunlight at the surface and its humidity, read at a direction over the four
/// cells round it (`ClimateGrid::reading`, no cell edge drawn), added to a node's own annual mean; the year; the air's
/// pressure at the sea and its scale height. The planet's shard and every client hold the same record.
#[derive(Clone, Debug)]
pub struct CoverClimate {
    seasons: usize,
    cells: usize,
    anomaly: Vec<Gf>,
    sun: Vec<Gf>,
    rh: Vec<Gf>,
    grid: crate::seasons::grid::ClimateGrid,
    year_s: Gf,
    year_days: Gf,
    p_sea_pa: Gf,
    scale_height_m: Gf,
    sea_m: Gf,
}

impl CoverClimate {
    /// The record's plants' climate on a body of words `words` whose sea stands at `sea_m`; `None` for a record with no
    /// season's air or light (before version 11), no year, or no air.
    #[must_use]
    pub fn new(
        record: &crate::sea_wind::SeaWind,
        words: &SubstanceWords,
        sea_m: i16,
    ) -> Option<CoverClimate> {
        let seasons = record.seasons as usize;
        let cells = record.east_cms.len();
        let (Some(p_sea), Some(h)) = (words.p_sea_pa, words.scale_height_m) else {
            return None;
        };
        if seasons == 0
            || cells == 0
            || record.season_t_k.len() != seasons * cells
            || record.season_sun_w_m2.len() != seasons * cells
            || record.rh.len() != cells
            || words.year_s == 0
            || h == 0
        {
            return None;
        }
        let mut anomaly = vec![Gf::ZERO; seasons * cells];
        for c in 0..cells {
            let mean = (0..seasons)
                .map(|s| Gf::from_i64(i64::from(record.season_t_k[s * cells + c])))
                .fold(Gf::ZERO, |a, b| a + b)
                / Gf::from_i64(seasons as i64);
            for s in 0..seasons {
                anomaly[s * cells + c] =
                    Gf::from_i64(i64::from(record.season_t_k[s * cells + c])) - mean;
            }
        }
        Some(CoverClimate {
            seasons,
            cells,
            anomaly,
            sun: record
                .season_sun_w_m2
                .iter()
                .map(|&w| Gf::from_i64(i64::from(w)))
                .collect(),
            rh: record
                .rh
                .iter()
                .map(|&r| Gf::from_i64(i64::from(r)) / Gf::from_i64(255))
                .collect(),
            grid: crate::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize),
            year_s: Gf::from_i64(words.year_s as i64),
            year_days: Gf::from_i64(words.year_s as i64) / Gf::from_i64(86_400),
            p_sea_pa: Gf::from_i64(i64::from(p_sea)),
            scale_height_m: Gf::from_i64(i64::from(h)),
            sea_m: Gf::from_i64(i64::from(sea_m)),
        })
    }

    /// The seasons' anomalies and sunlight at `dir`, and its humidity, over the four cells round it.
    fn read(&self, dir: [Gf; 3]) -> (Vec<Gf>, Vec<Gf>, Gf) {
        let mut anomaly = vec![Gf::ZERO; self.seasons];
        let mut sun = vec![Gf::ZERO; self.seasons];
        let mut rh = Gf::ZERO;
        for (cell, weight) in self.grid.reading(dir) {
            for s in 0..self.seasons {
                anomaly[s] += weight * self.anomaly[s * self.cells + cell];
                sun[s] += weight * self.sun[s * self.cells + cell];
            }
            rh += weight * self.rh[cell];
        }
        (anomaly, sun, rh)
    }

    /// ★ EACH SEASON'S AIR AND SUNLIGHT AT A NODE (the floor's light, ruling B239 item 2): the season's air, K (the node's
    /// annual mean plus its cell's anomaly, as [`plant_climate`] reads it), and the sunlight reaching the surface, W/m² (the
    /// day's mean), over the four cells round the unit direction `dir`, in the record's seasons' order.
    #[must_use]
    pub fn seasons_at(&self, dir: [Gf; 3], row: Row) -> (Vec<Gf>, Vec<Gf>) {
        let (anomaly, sun, _) = self.read(dir);
        let t = temperature_k(row);
        (anomaly.into_iter().map(|a| t + a).collect(), sun)
    }

    /// The plants' climate of a node at the unit direction `dir` whose row is `row`.
    #[must_use]
    pub fn climate(&self, dir: [Gf; 3], row: Row) -> Option<PlantClimate> {
        plant_climate(temperature_k(row), &self.read(dir).0, self.year_days)
    }

    /// ★ A NODE'S GREEN SHARE ([`fapar_max`]) at the unit direction `dir` whose row is `row`: its growing season the seasons
    /// whose air (its annual mean plus the cell's anomaly) passes 0 °C — their mean air, their mean deficit
    /// `e_s(T)·(1 − rh)` (Tetens), their photons — its year's rain, the air's pressure at its height (`p·e^(−h/H)` over the
    /// sea's level).
    #[must_use]
    pub fn green(&self, dir: [Gf; 3], row: Row) -> Gf {
        let (anomaly, sun, rh) = self.read(dir);
        let season_s = self.year_s / Gf::from_i64(self.seasons as i64);
        let zero_c = Gf::from_f64(273.15);
        let (mut n, mut t_sum, mut d_sum, mut ppfd) = (0i64, Gf::ZERO, Gf::ZERO, Gf::ZERO);
        for (a, w) in anomaly.iter().zip(&sun) {
            let t = temperature_k(row) + *a;
            if t > zero_c {
                n += 1;
                t_sum += t;
                d_sum += crate::climate::saturation_vapour_pa(t) * (Gf::ONE - rh).greater(Gf::ZERO);
                ppfd += season_s * Gf::from_f64(PPFD_MOL_J) * *w;
            }
        }
        if n == 0 {
            return Gf::ZERO;
        }
        let height = Gf::from_i64(i64::from(row.z_m)) - self.sea_m;
        let p = self.p_sea_pa * (-(height / self.scale_height_m)).exp();
        fapar_max(
            t_sum / Gf::from_i64(n),
            d_sum / Gf::from_i64(n),
            ppfd,
            rain_mm_yr(row) * Gf::from_f64(WATER_MOL_KG),
            p,
            self.year_s / Gf::from_f64(crate::belts::SECONDS_PER_YEAR),
        )
    }

    /// ★ A FOREST NODE'S FLOOR (ruling B274; the floor's laws, [`floor::floor`]): the broad-leaf litter, the needle litter
    /// and the moss on its ground by its kept trees, its green share, its actual evaporation (the row's rain less its runoff,
    /// Turc–Pike) and the moss's light through the crowns over its thawed seasons — `None` where the node is no forest or holds
    /// no α.
    #[must_use]
    pub fn floor(&self, dir: [Gf; 3], row: Row, node: &Node) -> Option<floor::Floor> {
        let alpha = node.alpha?;
        let climate = self.climate(dir, row)?;
        let (form, kept) = kept_types(&climate, alpha);
        if !matches!(form, LifeForm::Broadleaf | LifeForm::Conifer) {
            return None;
        }
        let green = self.green(dir, row).lesser(Gf::ONE).greater(Gf::ZERO);
        let aet = (rain_mm_yr(row) - runoff_of_row(row)).greater(Gf::ZERO);
        let (air, sun) = self.seasons_at(dir, row);
        let light = floor::moss_persists(
            floor::floor_transmittance(green),
            &floor::active_sun(&air, &sun),
        );
        Some(floor::floor(form, kept, green, aet, light))
    }

    /// ★ A LAND NODE'S COVER: its plants' climate, its α, its green share, its soil-mantled share.
    #[must_use]
    pub fn cover(&self, dir: [Gf; 3], row: Row, node: &Node) -> Option<Cover> {
        let alpha = node.alpha?;
        Some(cover(
            &self.climate(dir, row)?,
            alpha,
            self.green(dir, row),
            soil_mantled(&node.shares),
        ))
    }
}

/// ★ THE WET GROUND'S CLIMATE (ruling B221): a climate record's seasons — each season's share of its cell's year of rain and
/// of potential evaporation (the record's version 12) and each season's air — on a body's words; a node spreads its own
/// row's year by its cell's shares (the four cells round it) for its bucket ([`bucket_flows`]).
#[derive(Clone, Debug)]
pub struct WetClimate {
    seasons: usize,
    cells: usize,
    rain: Vec<Gf>,
    pet: Vec<Gf>,
    anomaly: Vec<Gf>,
    grid: crate::seasons::grid::ClimateGrid,
    season_days: Gf,
}

impl WetClimate {
    /// The record's wet climate on a body of words `words`; `None` for a record with no seasons' shares (before version
    /// 12) or air, or a body with no year.
    #[must_use]
    pub fn new(record: &crate::sea_wind::SeaWind, words: &SubstanceWords) -> Option<WetClimate> {
        let seasons = record.seasons as usize;
        let cells = record.east_cms.len();
        let m = seasons * cells;
        if seasons == 0
            || cells == 0
            || words.year_s == 0
            || record.season_rain_share.len() != m
            || record.season_pet_share.len() != m
            || record.season_t_k.len() != m
        {
            return None;
        }
        // Each cell's seasons' shares of the bytes' own sum (none where the cell holds none).
        let shares = |bytes: &[u8]| -> Vec<Gf> {
            let mut out = vec![Gf::ZERO; m];
            for c in 0..cells {
                let sum: i64 = (0..seasons).map(|s| i64::from(bytes[s * cells + c])).sum();
                if sum > 0 {
                    for s in 0..seasons {
                        out[s * cells + c] =
                            Gf::from_i64(i64::from(bytes[s * cells + c])) / Gf::from_i64(sum);
                    }
                }
            }
            out
        };
        let mut anomaly = vec![Gf::ZERO; m];
        for c in 0..cells {
            let mean = (0..seasons)
                .map(|s| Gf::from_i64(i64::from(record.season_t_k[s * cells + c])))
                .fold(Gf::ZERO, |a, b| a + b)
                / Gf::from_i64(seasons as i64);
            for s in 0..seasons {
                anomaly[s * cells + c] =
                    Gf::from_i64(i64::from(record.season_t_k[s * cells + c])) - mean;
            }
        }
        Some(WetClimate {
            seasons,
            cells,
            rain: shares(&record.season_rain_share),
            pet: shares(&record.season_pet_share),
            anomaly,
            grid: crate::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize),
            season_days: Gf::from_i64(words.year_s as i64)
                / Gf::from_i64(86_400)
                / Gf::from_i64(seasons as i64),
        })
    }

    /// The seasons the record holds.
    #[must_use]
    pub fn seasons(&self) -> usize {
        self.seasons
    }

    /// ★ A NODE'S RECHARGE BY SEASON (ruling B221), metres a day: the water its plain bucket passes on each season
    /// ([`bucket_flows`] with no runoff until full: the bucket its soil's `soil_m` × [`BUCKET_WATER_PER_M`]; its row's year of
    /// rain and potential evaporation spread by its cell's seasons' shares; a season frozen where its row's air plus the
    /// cell's anomaly is at or under 0 °C), over the season's days. Nought every season with no soil.
    #[must_use]
    pub fn recharge(&self, dir: [Gf; 3], row: Row, soil_m: Gf) -> Vec<Gf> {
        let n = self.seasons;
        let (mut rs, mut ps, mut an) = (vec![Gf::ZERO; n], vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
        for (cell, weight) in self.grid.reading(dir) {
            for s in 0..n {
                rs[s] += weight * self.rain[s * self.cells + cell];
                ps[s] += weight * self.pet[s * self.cells + cell];
                an[s] += weight * self.anomaly[s * self.cells + cell];
            }
        }
        let p = rain_mm_yr(row);
        let pet = pet_ratio(row).map_or(Gf::ZERO, |r| r * p);
        let t = temperature_k(row);
        let freezing = Gf::from_f64(273.15);
        let flows = bucket_flows(
            &rs.iter().map(|r| *r * p).collect::<Vec<_>>(),
            &ps.iter().map(|r| *r * pet).collect::<Vec<_>>(),
            &an.iter().map(|a| t + *a <= freezing).collect::<Vec<_>>(),
            soil_m * Gf::from_f64(BUCKET_WATER_PER_M * 1000.0),
            &SaturationCurve::Arno(Gf::ZERO),
        );
        flows
            .iter()
            .map(|(_, passed)| (*passed / Gf::from_i64(1000) / self.season_days).greater(Gf::ZERO))
            .collect()
    }
}

/// ★ A NODE'S WET THRESHOLD AT A SEASON (ruling B221): `ln(K_s·z/q)` — a 16 m cell whose `ln(a/sin θ)` reaches it stands
/// saturated ([`soil_wetness`] at one or more); `None` with no recharge or no soil.
#[must_use]
pub fn wet_threshold(q_m_day: Gf, z_m: Gf) -> Option<Gf> {
    (q_m_day > Gf::ZERO && z_m > Gf::ZERO)
        .then(|| (Gf::from_f64(SOIL_K_SAT_M_DAY) * z_m / q_m_day).ln())
}

/// ★ MANABE'S CRITICAL FILL (ruling B220 step two; Manabe 1969 eq. 20, after Alpatev 1954): the ground evaporates at its
/// potential while its water stands at or over this share of the field capacity, in proportion under it. A NAMED Earth
/// calibration (crop fields; JSBACH 3.2 keeps it as `moist_crit_fract`).
pub const BUCKET_CRITICAL_FILL: f64 = 0.75;
/// ★ THE AVAILABLE WATER A METRE OF SOIL HOLDS (Manabe 1969 after Palmer 1966: 15 cm in the top metre). A NAMED Earth
/// calibration; the bucket's capacity is the node's soil depth times it.
pub const BUCKET_WATER_PER_M: f64 = 0.15;
/// The backward-Euler steps a season's bucket takes (the fill's equation is one-dimensional and monotone: each step's root
/// is bracketed in `[0, 1]`).
const BUCKET_STEPS: usize = 8;
/// The bisections a step's root takes (its bracket `[0, 1]` halved to under `2⁻⁴⁰`).
const BUCKET_BISECTIONS: usize = 40;
/// The years the bucket is stepped at most before its year repeats, and the fill's change over a year that counts as a
/// repeat (a numerical stop, not a law: the year is periodic).
const BUCKET_YEARS: usize = 64;
const BUCKET_REPEAT: f64 = 1.0e-6;
/// The quantiles a node's TOPMODEL curve keeps of its capacities (each the mean of its equal-count bin, so the mean holds).
pub const CURVE_QUANTILES: usize = 256;

/// ★ THE SOIL'S SATURATED HYDRAULIC CONDUCTIVITY, metres a day (Clapp & Hornberger 1978, Water Resour. Res. 14(4), Table 2:
/// the loam class's 6.95·10⁻⁴ cm/s over 1 446 US soils). A NAMED Earth calibration: no held fact names a soil's texture, so
/// every soil reads as loam (an interim, registered).
pub const SOIL_K_SAT_M_DAY: f64 = 6.95e-4 * 864.0;

/// ★ A CELL'S STEADY-STATE WETNESS (ruling B220 step two; O'Loughlin 1986, Water Resour. Res. 22(5); Montgomery & Dietrich
/// 1994, Water Resour. Res. 30(4), eq. 2): the share of its soil column under the water table, `h/z = q·a/(b·T·sin θ)`, the
/// recharge `q` (`r_m_day`) over the cell's upslope area per unit contour `a/b` (`a_m`) against the column's transmissivity
/// `T = K_s·z` ([`SOIL_K_SAT_M_DAY`], the soil's depth `z_m`) down its slope `sin θ` (from `tan_b`). One or more: the
/// column is saturated to its top and the water comes out on the ground. No soil or no slope: `None` (the caller states
/// its flats' and its rock's rule).
///
/// **Example.** A hollow 200 m below its divide (`a` 200 m) at 15° (`tan β` 0.27) under half a metre of loam carries 0.30 m²
/// a day × 0.26 = 0.078 m² a day down: a season's recharge of 1 mm a day brings it 0.2 m² a day — 2.6 times what it
/// passes on: saturated. The spur beside it, 20 m from its divide, holds a quarter of its column wet.
#[must_use]
pub fn soil_wetness(a_m: Gf, tan_b: Gf, r_m_day: Gf, z_m: Gf) -> Option<Gf> {
    if z_m <= Gf::ZERO || tan_b <= Gf::ZERO {
        return None;
    }
    let sin = tan_b / (Gf::ONE + tan_b * tan_b).sqrt();
    Some(a_m * r_m_day / (Gf::from_f64(SOIL_K_SAT_M_DAY) * z_m * sin))
}

/// ★ A SATURATION CURVE (ruling B220 step two, `docs/investigation/2026-11-09/wetness_sources.md` §1 and §4c): the share
/// `F` of a node's ground saturated at the node's relative fill `θ = W/W_max`, both in `[0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub enum SaturationCurve {
    /// The Xinanjiang/Arno curve, `F = 1 − (1 − θ)^(b/(1+b))` (Zhao et al. 1980; Dümenil & Todini 1992; Liang et al. 1994):
    /// the capacities spread as `1 − (1 − w/w_max)^b` over the node.
    Arno(Gf),
    /// TOPMODEL's own curve (Beven & Kirkby 1979; read as a variable bucket, Sivapalan, Woods & Kalma 1997): every local
    /// deficit moves with the mean, `D_i = D̄ + m·(λ̄ − λ_i)`, so the local capacities are `m·(λ_ref − λ_i)` and `m` cancels
    /// from `F(θ)` — the curve is the node's own λ distribution. Its capacities `λ_ref − λ_i` in [`CURVE_QUANTILES`]
    /// equal-count means, ascending (nought for the water and the channels, always saturated).
    Topmodel(Vec<Gf>),
}

impl SaturationCurve {
    /// ★ A NODE'S TOPMODEL CURVE from its land cells' topographic indices `lambda` (`None` for a cell its water or a channel
    /// holds, and for a flat: `ln(a/tan β)` unbounded) and `λ_ref`, the index at which the first hillslope cell saturates.
    /// `None` with no cell.
    #[must_use]
    pub fn topmodel(lambda: &[Option<Gf>], lambda_ref: Gf) -> Option<SaturationCurve> {
        if lambda.is_empty() {
            return None;
        }
        let mut c: Vec<Gf> = lambda
            .iter()
            .map(|l| l.map_or(Gf::ZERO, |l| (lambda_ref - l).greater(Gf::ZERO)))
            .collect();
        c.sort_by(|a, b| a.to_f64().total_cmp(&b.to_f64()));
        let n = c.len();
        let q = CURVE_QUANTILES.min(n);
        Some(SaturationCurve::Topmodel(
            (0..q)
                .map(|k| {
                    let bin = &c[(k * n).div_euclid(q)..((k + 1) * n).div_euclid(q)];
                    bin.iter().fold(Gf::ZERO, |a, v| a + *v) / Gf::from_i64(bin.len() as i64)
                })
                .collect(),
        ))
    }

    /// The saturated share at the relative fill `theta`.
    #[must_use]
    pub fn share(&self, theta: Gf) -> Gf {
        if theta >= Gf::ONE {
            return Gf::ONE;
        }
        let theta = theta.greater(Gf::ZERO);
        match self {
            SaturationCurve::Arno(b) => Gf::ONE - (Gf::ONE - theta).powf(*b / (Gf::ONE + *b)),
            SaturationCurve::Topmodel(c) => {
                // The level `s` where the bins' mean of `min(c, s)` is `θ·mean(c)`: under the first bin whose own capacity
                // the level passes, the bins below are full and the rest hold `s` each.
                let n = c.len();
                let total = c.iter().fold(Gf::ZERO, |a, v| a + *v);
                if total <= Gf::ZERO {
                    return Gf::ONE;
                }
                let want = theta * total;
                let mut below = Gf::ZERO;
                let mut level = c[n - 1];
                for (k, ck) in c.iter().enumerate() {
                    if below + Gf::from_i64((n - k) as i64) * *ck >= want {
                        level = (want - below) / Gf::from_i64((n - k) as i64);
                        break;
                    }
                    below += *ck;
                }
                // The bins at or under the level are saturated; the next one by the level's share of the way to it.
                let full = c.iter().take_while(|ck| **ck <= level).count();
                if full == n {
                    return Gf::ONE;
                }
                let lo = if full == 0 { Gf::ZERO } else { c[full - 1] };
                let part = ((level - lo) / (c[full] - lo)).clamp(Gf::ZERO, Gf::ONE);
                (Gf::from_i64(full as i64) + part) / Gf::from_i64(n as i64)
            }
        }
    }
}

/// ★ MANABE'S BUCKET THROUGH THE YEAR (ruling B220 step two; Manabe 1969 eqs. 18–21, the runoff split by the saturation
/// curve as in the Arno scheme): each season's mean relative fill `θ = W/W_max` of a node whose seasons bring `rain_mm` of
/// precipitation and `pet_mm` of potential evaporation, millimetres each season, over a bucket of `w_max_mm`.
///
/// `dW/dt = P·(1 − F(θ)) − PET·min(1, θ/θ_K)`, `θ_K` [`BUCKET_CRITICAL_FILL`]; no drainage (no published law gives one: a
/// humid node's share is so an upper bound). A `frozen` season holds its precipitation as snow, released into the first
/// thawed season, and neither takes in nor gives off soil water. Stepped by backward Euler in [`BUCKET_STEPS`] a season from
/// `θ_K` until the year repeats. A node with no bucket (`w_max_mm` nought) holds none: every season nought.
///
/// **Example.** Seasons of 100 mm of rain against 60 mm of potential evaporation over a 150 mm bucket settle where the rain
/// on the unsaturated share is the evaporation: on the Arno curve (`b` 0.25) the fill passes the critical and `F = 1 −
/// 60/100 = 0.4`; on a curve that saturates its hollows sooner the fill stays under it and `F = 1 − 0.6·θ/0.75` is larger.
#[must_use]
pub fn bucket_year(
    rain_mm: &[Gf],
    pet_mm: &[Gf],
    frozen: &[bool],
    w_max_mm: Gf,
    curve: &SaturationCurve,
) -> Vec<Gf> {
    bucket_flows(rain_mm, pet_mm, frozen, w_max_mm, curve)
        .into_iter()
        .map(|(fill, _)| fill)
        .collect()
}

/// ★ THE BUCKET'S SEASONS WITH THE WATER THEY PASS ON (ruling B220 step two): [`bucket_year`]'s mean fill of each season
/// and the water that leaves the bucket in it, millimetres — its input less its evaporation and its store's change (the
/// runoff off the saturated share and, on a full bucket, everything over the capacity: the recharge a hillslope carries
/// down). A node with no bucket (no soil) holds and passes nothing here: its rock sheds the rain as it falls.
#[must_use]
pub fn bucket_flows(
    rain_mm: &[Gf],
    pet_mm: &[Gf],
    frozen: &[bool],
    w_max_mm: Gf,
    curve: &SaturationCurve,
) -> Vec<(Gf, Gf)> {
    let seasons = rain_mm.len();
    if w_max_mm <= Gf::ZERO || seasons == 0 {
        return vec![(Gf::ZERO, Gf::ZERO); seasons];
    }
    let crit = Gf::from_f64(BUCKET_CRITICAL_FILL);
    let steps = Gf::from_i64(BUCKET_STEPS as i64);
    let mut theta = crit;
    let mut snow = Gf::ZERO;
    let mut out = vec![(Gf::ZERO, Gf::ZERO); seasons];
    for _ in 0..BUCKET_YEARS {
        let start = theta;
        for s in 0..seasons {
            let (input, pet) = if frozen[s] {
                snow += rain_mm[s];
                (Gf::ZERO, Gf::ZERO)
            } else {
                let i = rain_mm[s] + snow;
                snow = Gf::ZERO;
                (i, pet_mm[s])
            };
            let (p, e) = (input / steps / w_max_mm, pet / steps / w_max_mm);
            let (mut mean, mut passed) = (Gf::ZERO, Gf::ZERO);
            for _ in 0..BUCKET_STEPS {
                // The step's root of `θ' − θ − p·(1 − F(θ')) + e·min(1, θ'/θ_K)`, increasing in θ' and bracketed in [0, 1].
                let (mut lo, mut hi) = (Gf::ZERO, Gf::ONE);
                for _ in 0..BUCKET_BISECTIONS {
                    let mid = (lo + hi) * Gf::HALF;
                    let g = mid - theta - p * (Gf::ONE - curve.share(mid))
                        + e * (mid / crit).lesser(Gf::ONE);
                    if g > Gf::ZERO {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let next = (lo + hi) * Gf::HALF;
                // What the step passes on, by its balance: the input less the evaporation and the store's rise.
                passed += p - e * (next / crit).lesser(Gf::ONE) - (next - theta);
                theta = next;
                mean += theta;
            }
            out[s] = (mean / steps, passed * w_max_mm);
        }
        if (theta - start).abs() < Gf::from_f64(BUCKET_REPEAT) {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {

    /// ★ THE BUCKET (ruling B220 step two): a humid node's surplus leaves on saturated ground, `F = 1 − PET/P` whatever the
    /// curve; a dry node's fill balances its rain on the unsaturated share against the evaporation under the critical fill;
    /// a frozen season holds its water and its snow comes in at the thaw; no bucket, no fill.
    #[test]
    fn the_bucket_saturates_the_share_the_surplus_needs() {
        let g = Gf::from_f64;
        let seasons = |v: f64| vec![g(v); 16];
        let lambda: Vec<Option<Gf>> = (0..1000)
            .map(|i| (i >= 100).then(|| g(4.0 + 8.0 * f64::from(i) / 1000.0)))
            .collect();
        let topmodel = SaturationCurve::topmodel(&lambda, g(12.0)).expect("cells");
        // The year's steady balance on both curves, humid and dry: the rain on the unsaturated share is the evaporation.
        for curve in [SaturationCurve::Arno(g(0.25)), topmodel.clone()] {
            for (rain, pet) in [(100.0, 60.0), (20.0, 100.0)] {
                let year = bucket_year(
                    &seasons(rain),
                    &seasons(pet),
                    &[false; 16],
                    g(150.0),
                    &curve,
                );
                let (theta, f) = (year[15], curve.share(year[15]).to_f64());
                let rain_in = rain * (1.0 - f);
                let out = pet
                    * (theta / Gf::from_f64(BUCKET_CRITICAL_FILL))
                        .lesser(Gf::ONE)
                        .to_f64();
                assert!(
                    (rain_in - out).abs() < 0.2,
                    "{curve:?}: {rain_in} against {out}"
                );
                // A humid node's share is at least the surplus's, and equal to it once the fill reaches the critical.
                if rain > pet {
                    assert!(f > 0.4 - 2e-3, "{f}");
                    if theta.to_f64() >= BUCKET_CRITICAL_FILL {
                        assert!((f - 0.4).abs() < 2e-3, "{f}");
                    }
                } else {
                    // A dry node: little past the water's and the channels' own share.
                    assert!(f < curve.share(Gf::ZERO).to_f64() + 0.1, "{f}");
                }
            }
        }
        // The Arno curve's humid node reaches the critical fill: the share is the surplus's exactly.
        let arno = bucket_year(
            &seasons(100.0),
            &seasons(60.0),
            &[false; 16],
            g(150.0),
            &SaturationCurve::Arno(g(0.25)),
        );
        assert!(arno[15].to_f64() >= BUCKET_CRITICAL_FILL, "{:?}", arno[15]);
        // Eight frozen seasons: the fill stands still under the snow, and the thaw takes the winter's snow in.
        let frozen: Vec<bool> = (0..16).map(|s| s < 8).collect();
        let year = bucket_year(&seasons(50.0), &seasons(30.0), &frozen, g(150.0), &topmodel);
        for s in 1..8 {
            assert_eq!(year[s], year[0]);
        }
        assert!(
            year[8] > year[15],
            "the thaw's fill {:?} over the autumn's {:?}",
            year[8],
            year[15]
        );
        assert_eq!(
            bucket_year(
                &seasons(50.0),
                &seasons(30.0),
                &[false; 16],
                Gf::ZERO,
                &topmodel
            ),
            vec![Gf::ZERO; 16]
        );
        // The plain bucket (the Arno curve at `b` nought: no runoff until full) passes on the year's surplus, 400 mm of
        // 1 600, once its fill repeats; a dry year passes nothing.
        let plain = SaturationCurve::Arno(Gf::ZERO);
        let flows = bucket_flows(
            &seasons(100.0),
            &seasons(75.0),
            &[false; 16],
            g(150.0),
            &plain,
        );
        let passed: f64 = flows.iter().map(|f| f.1.to_f64()).sum();
        assert!((passed - 400.0).abs() < 1.0, "{passed}");
        let dry = bucket_flows(
            &seasons(20.0),
            &seasons(100.0),
            &[false; 16],
            g(150.0),
            &plain,
        );
        assert!(dry.iter().all(|f| f.1.to_f64().abs() < 1e-6), "{dry:?}");
    }

    /// ★ THE WET CLIMATE (ruling B221): a record of two cells and four seasons whose rain all falls in the first season and
    /// whose PET spreads evenly — a wet node's first season passes water on, its others none; a frozen node passes its
    /// winter's water on at the thaw; no soil, no recharge; the threshold is the wetness law's one; an older record has no
    /// wet climate.
    #[test]
    fn a_nodes_recharge_follows_its_seasons() {
        use crate::sea_wind::SeaWind;
        let mut record = SeaWind {
            rows: 90,
            east_cms: vec![0; 16_200],
            north_cms: vec![0; 16_200],
            speed_cms: vec![0; 16_200],
            seasons: 4,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: [100u8, 120, 140, 120]
                .iter()
                .flat_map(|&v| vec![v; 16_200])
                .collect(),
            season_sun_w_m2: Vec::new(),
            rh: Vec::new(),
            season_rain_share: [255u8, 0, 0, 0]
                .iter()
                .flat_map(|&v| vec![v; 16_200])
                .collect(),
            season_pet_share: vec![64; 4 * 16_200],
            season_adiabatic: Vec::new(),
        };
        let words = SubstanceWords {
            has_air: true,
            age_yr: 0,
            year_s: 365 * 86_400,
            p_sea_pa: Some(101_325),
            scale_height_m: Some(8_000),
        };
        let wet = WetClimate::new(&record, &words).expect("a version-12 record");
        assert_eq!(wet.seasons(), 4);
        let dir = [Gf::ONE, Gf::ZERO, Gf::ZERO];
        // 1 200 mm in the first season, the seasons' air 20 K under the year's, at it, 20 K over it, at it.
        let row = |temperature: u8| Row {
            rain: crate::artifact::log2_class(1_200, 4),
            aridity: 0,
            temperature,
            ..Row::default()
        };
        // A warm node (313.5 K): its surplus passes on in the rainy season, nothing after.
        let q = wet.recharge(dir, row(140), Gf::ONE);
        assert!(q[0] > Gf::ZERO, "{q:?}");
        // (the dry seasons' residue is the step's bisection, under a picometre a day)
        assert!(q[1..].iter().all(|v| v.to_f64() < 1e-12), "{q:?}");
        // A temperate node (288.5 K): its rainy season frozen, its snow passes on at the thaw.
        let thaw = wet.recharge(dir, row(115), Gf::ONE);
        assert!(thaw[0].to_f64() < 1e-12, "{thaw:?}");
        assert!(thaw[1] > Gf::ZERO, "{thaw:?}");
        assert!(
            wet.recharge(dir, row(140), Gf::ZERO)
                .iter()
                .all(|v| *v == Gf::ZERO)
        );
        // The threshold is the wetness law's: a cell at it reads one.
        let threshold = wet_threshold(q[0], Gf::ONE).expect("a threshold");
        let tan = Gf::from_f64(0.1);
        let sin = tan / (Gf::ONE + tan * tan).sqrt();
        let at = soil_wetness(threshold.exp() * sin, tan, q[0], Gf::ONE).expect("a reading");
        assert!((at.to_f64() - 1.0).abs() < 1e-9, "{at:?}");
        assert_eq!(wet_threshold(Gf::ZERO, Gf::ONE), None);
        record.season_rain_share.pop();
        assert!(WetClimate::new(&record, &words).is_none());
    }

    /// ★ THE STEADY-STATE WETNESS (ruling B220 step two): the example's hollow saturated 2.6 times over, its spur a quarter
    /// wet; no soil or no slope, no reading.
    #[test]
    fn a_hollow_saturates_where_its_soil_cannot_carry_its_recharge() {
        let g = Gf::from_f64;
        // tan 15°.
        let tan = g(0.267_949_192_431_122_7);
        let hollow = soil_wetness(g(200.0), tan, g(0.001), g(0.5)).expect("a reading");
        assert!((hollow.to_f64() - 2.573).abs() < 0.01, "{hollow:?}");
        let spur = soil_wetness(g(20.0), tan, g(0.001), g(0.5)).expect("a reading");
        assert!((spur.to_f64() - 0.257).abs() < 0.01, "{spur:?}");
        assert_eq!(soil_wetness(g(20.0), tan, g(0.001), Gf::ZERO), None);
        assert_eq!(soil_wetness(g(20.0), Gf::ZERO, g(0.001), g(0.5)), None);
    }

    /// ★ THE TOPMODEL CURVE (ruling B220 step two): it starts at the water's and the channels' share, rises with the fill,
    /// saturates the whole node full; a node all water is saturated at any fill; no cell, no curve. The Arno curve's ends.
    #[test]
    fn the_topmodel_curve_starts_at_the_water_and_rises_to_the_whole() {
        let g = Gf::from_f64;
        assert_eq!(SaturationCurve::topmodel(&[], g(1.0)), None);
        let lambda: Vec<Option<Gf>> = (0..4096)
            .map(|i: i32| {
                (i.rem_euclid(10) != 0).then(|| g(3.0 + f64::from(i.rem_euclid(97)) / 10.0))
            })
            .collect();
        let curve = SaturationCurve::topmodel(&lambda, g(12.7)).expect("cells");
        assert!(
            (curve.share(Gf::ZERO).to_f64() - 0.1).abs() < 0.01,
            "{:?}",
            curve.share(Gf::ZERO)
        );
        let mut last = Gf::ZERO;
        for k in 0..=100 {
            let f = curve.share(g(f64::from(k) / 100.0));
            assert!(f >= last, "{k}");
            last = f;
        }
        assert_eq!(curve.share(Gf::ONE), Gf::ONE);
        let water = SaturationCurve::topmodel(&[None, None], g(5.0)).expect("cells");
        assert_eq!(water.share(Gf::ZERO), Gf::ONE);
        let arno = SaturationCurve::Arno(g(0.25));
        assert_eq!(arno.share(Gf::ZERO), Gf::ZERO);
        assert_eq!(arno.share(Gf::ONE), Gf::ONE);
        // 1 − 0.5^0.2.
        assert!((arno.share(g(0.5)).to_f64() - 0.129_449_436_703_875_9).abs() < 1e-9);
    }

    /// A plants' climate of an annual mean `mean_c` °C swinging `swing_c` either side over sixteen seasons of a 365-day
    /// year (a triangle through the year: its warmest season the eighth).
    fn climate_of(mean_c: f64, swing_c: f64) -> PlantClimate {
        let anomalies: Vec<Gf> = (0..16)
            .map(|k| Gf::from_f64(swing_c * (1.0 - 4.0 * (f64::from(k) / 16.0 - 0.5).abs())))
            .collect();
        plant_climate(Gf::from_f64(273.15 + mean_c), &anomalies, Gf::from_i64(365))
            .expect("seasons")
    }

    /// ★ THE COVER'S CLIMATE AND FORM (S7, ruling B220): a temperate wet place grows broad-leaved forest (BIOME1's temperate
    /// summergreen kept with the cool conifer and the boreal summergreen), a cold one tundra (no tree inside the treeline's
    /// season), a hot dry one desert shrubs, a polar one nothing; a dry steppe's grass needs α over a third; no season, no
    /// climate; bare ground and rock carry no cover.
    #[test]
    fn the_cover_follows_biome1_and_the_treeline() {
        for (i, f) in LifeForm::ALL.iter().enumerate() {
            assert_eq!(*f as usize, i);
            assert!(f.kind_word().starts_with("plant_"), "{f:?}");
        }
        assert_eq!(LifeForm::Conifer.kind_word(), "plant_conifer");
        let temperate = climate_of(10.0, 10.0);
        assert!(temperate.trees);
        assert!((temperate.tc_c.to_f64() - 0.0).abs() < 1e-9);
        assert_eq!(
            life_form(&temperate, Gf::from_f64(0.8)),
            LifeForm::Broadleaf
        );
        let cold = climate_of(-6.0, 10.0);
        assert!(!cold.trees);
        assert_eq!(life_form(&cold, Gf::from_f64(0.8)), LifeForm::Tundra);
        assert_eq!(
            life_form(&climate_of(25.0, 5.0), Gf::from_f64(0.1)),
            LifeForm::Desert
        );
        assert_eq!(
            life_form(&climate_of(-25.0, 5.0), Gf::from_f64(0.5)),
            LifeForm::Bare
        );
        let steppe = climate_of(8.0, 12.0);
        assert_eq!(life_form(&steppe, Gf::from_f64(0.3)), LifeForm::Desert);
        assert_eq!(life_form(&steppe, Gf::from_f64(0.4)), LifeForm::Grass);
        assert_eq!(plant_climate(Gf::ZERO, &[], Gf::ONE), None);
        let polar = cover(
            &climate_of(-25.0, 5.0),
            Gf::from_f64(0.5),
            Gf::from_f64(0.9),
            Gf::ONE,
        );
        assert_eq!((polar.form, polar.share), (LifeForm::Bare, Gf::ZERO));
        let forest = Gf::from_f64(0.85);
        assert_eq!(
            cover(&temperate, Gf::from_f64(0.8), forest, Gf::ZERO).share,
            Gf::ZERO
        );
        let wood = cover(&temperate, Gf::from_f64(0.8), forest, Gf::ONE);
        assert_eq!((wood.form, wood.share), (LifeForm::Broadleaf, forest));
        assert_eq!(
            cover(&temperate, Gf::from_f64(0.8), forest, Gf::from_f64(0.4)).share,
            Gf::from_f64(0.4)
        );
    }

    /// ★ CAI et al. 2025's GREEN SHARE (ruling B220) by the P model's light use: a temperate wet growing season (15 °C,
    /// 800 Pa, 200 W/m² for 240 days, 800 mm) is held by the light near 0.85 (the paper's broad-leaved forests 0.8–0.9); a
    /// dry one (20 °C, 1 500 Pa, 250 mm) by its water near a quarter; no rain, no leaves; no light, no leaves; saturated air
    /// leaves the light's limit alone; a thinner air (a mountain's) fixes less carbon for the same light.
    #[test]
    fn the_green_share_is_the_lesser_of_the_water_and_the_light() {
        let photons = |w: f64, days: f64| Gf::from_f64(w * PPFD_MOL_J * 86_400.0 * days);
        let rain = |mm: f64| Gf::from_f64(mm * WATER_MOL_KG);
        let sea = Gf::from_f64(101_325.0);
        let one = Gf::ONE;
        let forest = fapar_max(
            Gf::from_f64(288.15),
            Gf::from_f64(800.0),
            photons(200.0, 240.0),
            rain(800.0),
            sea,
            one,
        )
        .to_f64();
        assert!((forest - 0.847).abs() < 0.01, "{forest}");
        let steppe = fapar_max(
            Gf::from_f64(293.15),
            Gf::from_f64(1_500.0),
            photons(220.0, 300.0),
            rain(250.0),
            sea,
            one,
        )
        .to_f64();
        assert!((0.15..0.35).contains(&steppe), "{steppe}");
        let dry = fapar_max(
            Gf::from_f64(293.15),
            Gf::from_f64(1_500.0),
            photons(220.0, 300.0),
            Gf::ZERO,
            sea,
            one,
        );
        assert!(dry.to_f64() < 0.01, "{}", dry.to_f64());
        let dark = fapar_max(
            Gf::from_f64(288.15),
            Gf::from_f64(800.0),
            Gf::ZERO,
            rain(800.0),
            sea,
            one,
        );
        assert_eq!(dark, Gf::ZERO);
        let wet = fapar_max(
            Gf::from_f64(288.15),
            Gf::ZERO,
            photons(200.0, 240.0),
            rain(800.0),
            sea,
            one,
        )
        .to_f64();
        assert!(wet > forest, "{wet} {forest}");
        let (high, _, _) = light_use(Gf::from_f64(288.15), Gf::from_f64(800.0), sea / Gf::TWO);
        let (low, _, _) = light_use(Gf::from_f64(288.15), Gf::from_f64(800.0), sea);
        assert!(high < low);
        let (cold, _, _) = light_use(Gf::from_f64(250.0), Gf::from_f64(100.0), sea);
        assert_eq!(cold, Gf::ZERO, "no quantum yield far under freezing");
    }
    use super::*;
    use std::collections::BTreeMap;

    /// The rows of a test: a few nodes of a lattice, the rest not held.
    struct Held(BTreeMap<u32, Row>);

    impl Rows for Held {
        fn row(&self, node: u32) -> Option<Row> {
            self.0.get(&node).copied()
        }
    }

    /// `x^y` under the fence (a test reads the laws' forms through the same word).
    fn pow(x: f64, y: f64) -> f64 {
        Gf::from_f64(x).powf(Gf::from_f64(y)).to_f64()
    }

    fn lattice() -> MacroLattice {
        crate::home::home_moon().macro_lattice().expect("a lattice")
    }

    /// The receiver byte toward `to` from `from` (one of its stencil's slots), with facies bits.
    fn toward(lattice: &MacroLattice, from: u32, to: u32, facies_bits: u8) -> u8 {
        let slot = lattice
            .neighbours(from)
            .iter()
            .position(|&n| n == to)
            .expect("a neighbour") as u8;
        slot | (facies_bits << FACIES_SHIFT)
    }

    /// A temperate wet row at `z_m`: 1 200 mm of rain, 288 K, the aridity at P = PET, a good discharge.
    fn wet(z_m: i16, receiver_facies: u8) -> Row {
        Row {
            z_m,
            water_m: DRY_M,
            receiver_facies,
            discharge_log: 120,
            temperature: 115,
            rain: crate::artifact::log2_class(1_200, 4),
            aridity: 49,
            province: 0,
        }
    }

    fn words(has_air: bool) -> SubstanceWords {
        SubstanceWords {
            has_air,
            age_yr: 5_000_000_000,
            year_s: 31_557_600,
            p_sea_pa: has_air.then_some(101_325),
            scale_height_m: has_air.then_some(8_500),
        }
    }

    fn land(g: Option<Ground>) -> Node {
        match g {
            Some(Ground::Land(n)) => n,
            other => panic!("not land: {other:?}"),
        }
    }

    /// The plain data's derives (read by a log, a sort or a failed assertion).
    #[test]
    fn the_answers_are_plain_data() {
        let m = Material::Granite;
        assert!(Material::Basalt < m && m.cmp(&Material::Shale).is_lt());
        assert!(format!("{m:?}").contains("Granite"));
        let w = SubstanceWords {
            has_air: true,
            age_yr: 1,
            year_s: 1,
            p_sea_pa: None,
            scale_height_m: None,
        };
        assert!(format!("{w:?}").contains("has_air"));
        assert_ne!(
            w,
            SubstanceWords {
                has_air: false,
                ..w
            }
        );
        assert!(format!("{:?}", Rise::Flat).contains("Flat"));
        assert_ne!(Rise::Read, Rise::Dry);
        let n = Node {
            rise: Rise::Read,
            u_m_yr: Gf::ZERO,
            alpha: None,
            degree: None,
            soil_m: None,
            province: DEFAULT_PROVINCE,
            shares: whole(Material::Soil),
        };
        let g = Ground::Land(n);
        assert!(format!("{g:?}").contains("Land"));
        assert_ne!(g, Ground::Water);
        assert_ne!(
            n,
            Node {
                rise: Rise::Flat,
                ..n
            }
        );
        let l = lattice();
        let held = Held(BTreeMap::new());
        let ctx = Context {
            lattice: &l,
            rows: &held,
            sea_m: 0,
            words: w,
        };
        assert_eq!(ctx.sea_m, 0);
    }

    #[test]
    fn the_materials_name_the_manifests_kinds_in_its_order() {
        let words: Vec<&str> = Material::ALL.iter().map(|m| m.kind_word()).collect();
        assert_eq!(
            words,
            [
                "basalt",
                "granite",
                "sandstone",
                "limestone",
                "shale",
                "weathered_rock_face",
                "soil_young",
                "soil",
                "soil_developed",
                "soil_weathered",
                "gravel",
                "alluvium",
                "sand",
                "salt",
                "snow",
                "regolith",
                "glacier_ice"
            ]
        );
        for (k, m) in Material::ALL.into_iter().enumerate() {
            assert_eq!(m.index(), k);
            assert_eq!(Material::of_kind_word(m.kind_word()), Some(m));
        }
        assert_eq!(Material::of_kind_word("lava"), None);
    }

    #[test]
    fn each_stratum_has_its_rock_group_and_a_province_its_quarters() {
        let want = [
            (Stratum::Basalt, Material::Basalt),
            (Stratum::Gabbro, Material::Basalt),
            (Stratum::Granite, Material::Granite),
            (Stratum::Andesite, Material::Granite),
            (Stratum::Quartzite, Material::Granite),
            (Stratum::Sandstone, Material::Sandstone),
            (Stratum::Limestone, Material::Limestone),
            (Stratum::Marble, Material::Limestone),
            (Stratum::Shale, Material::Shale),
            (Stratum::Slate, Material::Shale),
        ];
        for (s, m) in want {
            assert_eq!(rock_material(s), m, "{s:?}");
        }
        for p in Province::ALL {
            let r = province_rocks(p);
            assert_eq!(
                r.iter().map(|&x| u32::from(x)).sum::<u32>(),
                u32::from(SHARE_ONE)
            );
            assert!(r[ROCK_MATERIALS..].iter().all(|&x| x == 0), "{p:?}");
        }
        let basement = province_rocks(Province::CrystallineBasement);
        assert_eq!(basement[Material::Granite.index()], 2 * QUARTER);
        assert_eq!(basement[Material::Shale.index()], QUARTER);
        assert_eq!(basement[Material::Limestone.index()], QUARTER);
        assert_eq!(whole(Material::Salt)[Material::Salt.index()], SHARE_ONE);
    }

    /// ★ THE GROUND'S BARE ROCK HAS NO BED AT A FIXED RADIUS (ruling B247 item 1): a basement province shows its one massive
    /// rock whole — the shield granite, the rift basalt — and a layered province its stack, its four rocks a quarter each; the
    /// node law's bare and threshold nodes read it. No height enters it.
    #[test]
    fn the_bare_rock_is_a_basements_one_rock_and_a_layered_provinces_stack() {
        assert_eq!(
            bare_rock(Province::CrystallineBasement),
            whole(Material::Granite)
        );
        assert_eq!(bare_rock(Province::RiftBasalt), whole(Material::Basalt));
        for p in [
            Province::FoldedBelt,
            Province::FlatShelf,
            Province::DeepSediment,
        ] {
            assert_eq!(p.massive_rock(), None, "{p:?} is layered");
            assert_eq!(bare_rock(p), province_rocks(p), "{p:?}");
        }
        for p in Province::ALL {
            let r = bare_rock(p);
            assert_eq!(
                r.iter().map(|&x| u32::from(x)).sum::<u32>(),
                u32::from(SHARE_ONE),
                "{p:?}"
            );
            assert!(r[ROCK_MATERIALS..].iter().all(|&x| x == 0), "{p:?}");
        }
    }

    #[test]
    fn the_words_come_off_the_solve_words() {
        let mut w = crate::home::home_moon_solve_words();
        w.flags = 0;
        assert!(!SubstanceWords::of(&w).has_air);
        assert_eq!(SubstanceWords::of(&w).age_yr, w.age_yr);
        w.flags = crate::solve::WORD_FLAG_HAS_AIR;
        assert!(SubstanceWords::of(&w).has_air);
    }

    #[test]
    fn the_artifact_and_the_tiles_answer_their_rows() {
        let row = wet(10, RECEIVER_NONE);
        let a = Artifact {
            edge: 1,
            version: crate::artifact::ARTIFACT_VERSION,
            sea_m: DRY_M,
            rows: vec![row; 6],
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
            structure: Vec::new(),
        };
        assert_eq!(Rows::row(&a, 5), Some(row));
        assert_eq!(Rows::row(&a, 6), None);
        let tiles = TileCache::new(1);
        assert_eq!(Rows::row(&tiles, 0), None);
    }

    #[test]
    fn the_base_is_the_waters_level_never_under_the_ground() {
        let sea_row = |z: i16| Row {
            receiver_facies: FACIES_SEA << FACIES_SHIFT,
            ..wet(z, 0)
        };
        let lake_row = |z: i16, w: i16| Row {
            receiver_facies: FACIES_LAKE << FACIES_SHIFT,
            water_m: w,
            ..wet(z, 0)
        };
        assert_eq!(base_m(sea_row(-200), 0).to_i64_floor(), 0);
        assert_eq!(base_m(sea_row(-200), DRY_M).to_i64_floor(), -200);
        assert_eq!(base_m(sea_row(30), 0).to_i64_floor(), 30);
        assert_eq!(base_m(lake_row(100, 140), 0).to_i64_floor(), 140);
        assert_eq!(base_m(lake_row(100, DRY_M), 0).to_i64_floor(), 100);
        assert_eq!(base_m(wet(7, 0), 0).to_i64_floor(), 7);
        // A row in the sea and a lake both is the sea's.
        let both = Row {
            receiver_facies: (FACIES_SEA | FACIES_LAKE) << FACIES_SHIFT,
            ..wet(-5, 0)
        };
        assert!(is_sea(both) && !is_lake(both));
    }

    #[test]
    fn the_rows_climate_reads_back_as_the_chain_wrote_it() {
        // The aridity byte of the chain's own law at 288 K and 1 200 mm reads back the same PET within a byte's step.
        let row = wet(0, 0);
        let pet = crate::climate::pet_mm_yr(Gf::from_f64(288.0));
        let byte = crate::climate::aridity_q8(Gf::from_f64(288.0), 1_200);
        let back = pet_ratio(Row {
            aridity: byte,
            ..row
        })
        .expect("rain")
            * Gf::from_i64(1_200);
        assert!((back.to_f64() / pet.to_f64() - 1.0).abs() < 0.02);
        assert!((temperature_k(row).to_f64() - 288.5).abs() < 1e-9);
        assert!((rain_mm_yr(row).to_f64() / 1_200.0 - 1.0).abs() < 0.05);
        // No rain: no ratio, no runoff, no water.
        let dry = Row { rain: 0, ..row };
        assert_eq!(pet_ratio(dry), None);
        assert_eq!(runoff_of_row(dry), Gf::ZERO);
        assert_eq!(law_water_of_row(dry), Gf::ZERO);
        // A headwater node: its discharge is its own runoff, so the recovery is its own rain on the same area.
        let q = law_water_of_row(row);
        let d = decode_class(row.discharge_log, 2) as f64 / 1_000.0;
        let ratio = rain_mm_yr(row).to_f64() / runoff_of_row(row).to_f64();
        assert!((q.to_f64() / (d * ratio) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_laws_answer_their_published_forms() {
        let t = Gf::from_f64(284.25);
        // The degree: nought with no runoff, one with no lowering, under one for a fast lowering, one at the limit.
        assert_eq!(weathering_degree(Gf::from_f64(1e-4), Gf::ZERO, t), Gf::ZERO);
        assert_eq!(weathering_degree(Gf::ZERO, Gf::from_f64(500.0), t), Gf::ONE);
        let fast = weathering_degree(Gf::from_f64(1e-3), Gf::from_f64(500.0), t).to_f64();
        assert!(fast > 0.0 && fast < 0.05, "{fast}");
        assert_eq!(
            weathering_degree(Gf::from_f64(1e-9), Gf::from_f64(3_000.0), t),
            Gf::ONE
        );
        // At the data set's own means W_k = K, so the degree is K / (χ·ε₀).
        let e0 = WEST_E0_T_KM2_YR / (CONTINENTAL_CRUST_DENSITY_KGM3 * 1_000.0);
        let mean = weathering_degree(Gf::from_f64(e0), Gf::from_f64(WEST_Q0_MM_YR), t).to_f64();
        assert!((mean - WEST_K / (WEST_CHI * WEST_E0_T_KM2_YR)).abs() < 1e-9);
        // The soil: the E → 0 limit, the steady soil h₀·ln(P₀/E) at a long time, none past the production.
        let age = Gf::from_f64(5.0e9);
        let limit = soil_depth_m(Gf::ZERO, age).to_f64();
        assert!(
            (limit - H0_M * Gf::from_f64(1.0 + P0_M_YR * 5.0e9 / H0_M).ln().to_f64()).abs() < 1e-9
        );
        let steady = soil_depth_m(Gf::from_f64(P0_M_YR / 4.0), age).to_f64();
        assert!((steady - H0_M * Gf::from_i64(4).ln().to_f64()).abs() < 1e-9);
        assert_eq!(soil_depth_m(Gf::from_f64(4.0 * P0_M_YR), age), Gf::ZERO);
    }

    #[test]
    fn the_soil_production_by_climate_and_the_landslides_share() {
        // Oregon's own climate gives Oregon's production; half the rain half of it; colder less.
        let at = |w: f64, t: f64| soil_production_m_yr(Gf::from_f64(w), Gf::from_f64(t)).to_f64();
        assert!(
            (at(PRODUCTION_W_REF_MM_YR, PRODUCTION_T_REF_K) - crate::soil::SOIL_P0_M_YR).abs()
                < 1.0e-9
        );
        assert!(
            (at(PRODUCTION_W_REF_MM_YR / 2.0, PRODUCTION_T_REF_K)
                - crate::soil::SOIL_P0_M_YR / 2.0)
                .abs()
                < 1.0e-9
        );
        assert!(
            at(PRODUCTION_W_REF_MM_YR, PRODUCTION_T_REF_K - 10.0) < 0.4 * crate::soil::SOIL_P0_M_YR
        );
        assert_eq!(soil_production_m_yr(Gf::ONE, Gf::ZERO), Gf::ZERO);
        // The landslides' share: nought where the production keeps up, ~7 % at twice it, ~47 % at ten times, whole with none.
        let share =
            |x: f64| landslide_bare_share(Gf::from_f64(x * 1.0e-4), Gf::from_f64(1.0e-4)).to_f64();
        assert_eq!(share(0.5), 0.0);
        assert_eq!(share(1.0), 0.0);
        assert!((share(2.0) - 0.069).abs() < 0.002);
        assert!((share(10.0) - 0.474).abs() < 0.005);
        assert_eq!(landslide_bare_share(Gf::ONE, Gf::ZERO), Gf::ONE);
        // The rock over the soil sums to one share.
        let mix = rock_over_soil(
            bare_rock(DEFAULT_PROVINCE),
            Material::SoilYoung,
            Gf::from_f64(0.3),
        );
        assert_eq!(
            mix.iter().map(|&x| u32::from(x)).sum::<u32>(),
            u32::from(SHARE_ONE)
        );
        let rock: u32 = mix[..ROCK_MATERIALS].iter().map(|&x| u32::from(x)).sum();
        assert!((f64::from(rock) / f64::from(SHARE_ONE) - 0.3).abs() < 2.0e-3);
    }

    #[test]
    fn the_rise_reads_the_joint_law_with_the_rocks_erodibility() {
        let q = Gf::from_f64(1.0e9);
        assert_eq!(rise_of(None, q, DEFAULT_PROVINCE).0, Rise::Sink);
        assert_eq!(rise_of(Some(Gf::ZERO), q, DEFAULT_PROVINCE).0, Rise::Flat);
        assert_eq!(
            rise_of(Some(Gf::from_f64(0.8)), q, DEFAULT_PROVINCE).0,
            Rise::Steep
        );
        assert_eq!(
            rise_of(Some(Gf::from_f64(0.01)), Gf::ZERO, DEFAULT_PROVINCE).0,
            Rise::Dry
        );
        let s = 0.01f64;
        let (rise, u) = rise_of(Some(Gf::from_f64(s)), q, DEFAULT_PROVINCE);
        assert_eq!(rise, Rise::Read);
        assert!((u.to_f64() / (JOINT_K_LP * 1.0e9 * pow(s, JOINT_N)) - 1.0).abs() < 1e-9);
        // The shelf's softer rocks lower faster at the same water and slope, by their erodibility over the basement's.
        let (_, shelf) = rise_of(Some(Gf::from_f64(s)), q, Province::FlatShelf);
        let k = f64::from(Province::FlatShelf.erodibility_q8())
            / f64::from(Province::CrystallineBasement.erodibility_q8());
        assert!((shelf.to_f64() / u.to_f64() - k).abs() < 1e-9);
        assert!(k > 1.0);
    }

    #[test]
    fn the_law_water_sums_the_rain_down_the_receivers_and_counts_a_cycle() {
        let l = lattice();
        let n = l.node_count();
        let (a, b, c) = (1_000u32, 1_001u32, 1_002u32);
        let mut rows = vec![
            Row {
                rain: 0,
                ..wet(0, RECEIVER_NONE)
            };
            n
        ];
        rows[a as usize] = wet(30, toward(&l, a, b, 0));
        rows[b as usize] = wet(20, toward(&l, b, c, 0));
        rows[c as usize] = wet(10, RECEIVER_NONE);
        let (q, cycled) = law_water(&l, &rows);
        assert_eq!(cycled, 0);
        let own = |i: u32| rain_mm_yr(rows[i as usize]).to_f64() / 1_000.0 * l.area_m2(i) as f64;
        assert!((q[c as usize].to_f64() - (own(a) + own(b) + own(c))).abs() < 1e-3);
        assert!((q[a as usize].to_f64() - own(a)).abs() < 1e-6);
        // Two nodes each other's receiver: neither is ordered.
        rows[a as usize] = wet(30, toward(&l, a, b, 0));
        rows[b as usize] = wet(30, toward(&l, b, a, 0));
        assert_eq!(law_water(&l, &rows).1, 2);
    }

    /// Rows held for a chain of nodes along a face row: `heights` from `start`, each draining to the next, the last as
    /// `last` says.
    fn chain(l: &MacroLattice, start: u32, heights: &[i16], last: u8) -> Held {
        let mut held = BTreeMap::new();
        for (k, &z) in heights.iter().enumerate() {
            let i = start + k as u32;
            let rf = if k + 1 == heights.len() {
                last
            } else {
                toward(l, i, i + 1, 0)
            };
            held.insert(i, wet(z, rf));
        }
        Held(held)
    }

    #[test]
    fn a_node_reads_water_none_and_each_cover_by_its_law() {
        let l = lattice();
        let start = 2_000u32;
        // A steep head, a gentle slope, a flat, then a land pit.
        let held = chain(
            &l,
            start,
            &[9_000, 2_000, 1_000, 1_000, 1_000],
            RECEIVER_NONE,
        );
        let ctx = Context {
            lattice: &l,
            rows: &held,
            sea_m: 0,
            words: words(true),
        };
        // Not held: nothing.
        assert_eq!(node(&ctx, start + 50, None), None);
        // The steep head: the province's rock (the threshold).
        let head = land(node(&ctx, start, None));
        assert_eq!(head.rise, Rise::Steep);
        assert_eq!(head.shares, bare_rock(DEFAULT_PROVINCE));
        assert_eq!(head.degree, None);
        // The pit: a closed basin's floor, salt; the flats beside it drain to it across flats: salt too.
        let pit = land(node(&ctx, start + 4, None));
        assert_eq!(pit.rise, Rise::Sink);
        assert_eq!(pit.shares, whole(Material::Salt));
        let flat = land(node(&ctx, start + 3, None));
        assert_eq!(flat.rise, Rise::Flat);
        assert_eq!(flat.shares, whole(Material::Salt));
        // The slope above them: read; with water given whole it reads that water.
        let slope_node = land(node(&ctx, start + 1, Some(Gf::from_f64(1.0e6))));
        assert_eq!(slope_node.rise, Rise::Read);
        assert!(slope_node.u_m_yr > Gf::ZERO);
        assert!(
            slope_node
                .alpha
                .is_some_and(|a| a > Gf::ZERO && a <= Gf::ONE)
        );
        // Little water on a gentle slope: soil-mantled, a soil kind and a depth.
        let soil = land(node(&ctx, start + 1, Some(Gf::from_f64(1.0))));
        assert!(soil.soil_m.is_some_and(|h| h > Gf::ZERO));
        let soils = [
            Material::SoilYoung,
            Material::Soil,
            Material::SoilDeveloped,
            Material::SoilWeathered,
        ];
        assert!(soils.iter().any(|&m| soil.shares == whole(m)));
        // Much water: the lowering far past the soil's production — the landslides' share whole: the province's rock.
        let rock = land(node(&ctx, start + 1, Some(Gf::from_f64(1.0e12))));
        assert_eq!(rock.shares, bare_rock(DEFAULT_PROVINCE));
        assert_eq!(rock.soil_m, Some(Gf::ZERO));
        // ★ B376: a lowering of 1.5 Tennessee P₀ (its water at the slope, 1 000 m over the chord) is bare by the landslides' share of
        // the node's own climate's production, the weathering's soil on the rest (no weathered face).
        let s = 1_000.0 / f64::from(l.chord_m(start + 1, start + 2).max(1));
        let q15 = 1.5 * P0_M_YR / (JOINT_K_LP * pow(s, JOINT_N));
        let patchy = land(node(&ctx, start + 1, Some(Gf::from_f64(q15))));
        let row = ctx.rows.row(start + 1).expect("the row");
        let f = landslide_bare_share(
            patchy.u_m_yr,
            soil_production_m_yr(rain_mm_yr(row), temperature_k(row)),
        );
        let rock_sum: u32 = patchy.shares[..ROCK_MATERIALS]
            .iter()
            .map(|&x| u32::from(x))
            .sum();
        let all: u32 = patchy.shares.iter().map(|&x| u32::from(x)).sum();
        assert_eq!(all, u32::from(SHARE_ONE));
        assert!((f64::from(rock_sum) / f64::from(SHARE_ONE) - f.to_f64()).abs() < 2.0e-3);
        assert_eq!(patchy.shares[Material::WeatheredRockFace.index()], 0);
        // No water at all on the slope: dry, and the degree's transport limit makes the most weathered soil.
        let dry = land(node(&ctx, start + 1, Some(Gf::ZERO)));
        assert_eq!(dry.rise, Rise::Dry);
        assert_eq!(dry.shares, whole(Material::SoilWeathered));
        // The sea and a lake: water.
        let mut sea = held.0.clone();
        sea.insert(
            start + 9,
            Row {
                receiver_facies: RECEIVER_NONE | (FACIES_SEA << FACIES_SHIFT),
                ..wet(-10, 0)
            },
        );
        sea.insert(
            start + 10,
            Row {
                receiver_facies: RECEIVER_NONE | (FACIES_LAKE << FACIES_SHIFT),
                water_m: 50,
                ..wet(10, 0)
            },
        );
        let sea = Held(sea);
        let ctx_sea = Context { rows: &sea, ..ctx };
        assert_eq!(node(&ctx_sea, start + 9, None), Some(Ground::Water));
        assert_eq!(node(&ctx_sea, start + 10, None), Some(Ground::Water));
    }

    #[test]
    fn the_body_and_the_facies_come_before_the_slope() {
        let l = lattice();
        let start = 3_000u32;
        let held = chain(&l, start, &[3_000, 10], RECEIVER_NONE);
        let airless = Context {
            lattice: &l,
            rows: &held,
            sea_m: DRY_M,
            words: words(false),
        };
        let moon = land(node(&airless, start, None));
        assert_eq!(moon.shares, whole(Material::Regolith));
        assert_eq!(moon.alpha, None);
        // An airless pit is no playa: regolith.
        assert_eq!(
            land(node(&airless, start + 1, None)).shares,
            whole(Material::Regolith)
        );
        // With air and no rain: the province's rock, on the slope and in the pit.
        let mut dry = held.0.clone();
        for r in dry.values_mut() {
            r.rain = 0;
        }
        let dry = Held(dry);
        let desert = Context {
            rows: &dry,
            words: words(true),
            ..airless
        };
        let d = land(node(&desert, start + 1, None));
        assert_eq!(d.shares, bare_rock(DEFAULT_PROVINCE));
        assert_eq!(d.alpha, Some(Gf::ZERO));
        // The ICE facies: glacier ice, before the air.
        let mut iced = held.0.clone();
        if let Some(r) = iced.get_mut(&start) {
            r.receiver_facies |= FACIES_ICE << FACIES_SHIFT;
        }
        let iced = Held(iced);
        let ice = Context {
            rows: &iced,
            ..airless
        };
        assert_eq!(
            land(node(&ice, start, None)).shares,
            whole(Material::GlacierIce)
        );
        // A row whose province byte no province owns reads the default.
        let mut odd = held.0.clone();
        if let Some(r) = odd.get_mut(&start) {
            r.province = 99;
        }
        let odd = Held(odd);
        let ctx_odd = Context {
            rows: &odd,
            words: words(true),
            ..airless
        };
        assert_eq!(land(node(&ctx_odd, start, None)).province, DEFAULT_PROVINCE);
        // The receiver's row not held: nothing.
        let mut half = held.0.clone();
        half.remove(&(start + 1));
        let half = Held(half);
        let ctx_half = Context {
            rows: &half,
            words: words(true),
            ..airless
        };
        assert_eq!(node(&ctx_half, start, None), None);
    }

    #[test]
    fn a_flats_floor_follows_its_chain_to_where_its_water_ends() {
        let l = lattice();
        let s = 4_000u32;
        let ctx_of = |held: &Held| -> Option<bool> {
            let ctx = Context {
                lattice: &l,
                rows: held,
                sea_m: 0,
                words: words(true),
            };
            closed_floor(&ctx, s)
        };
        // Across flats to a land pit: closed.
        assert_eq!(
            ctx_of(&chain(&l, s, &[100, 100, 100], RECEIVER_NONE)),
            Some(true)
        );
        // Across a flat into a closed lake: closed (the lake's node ends the water).
        let mut lake = chain(&l, s, &[100, 100], 0).0;
        lake.insert(
            s + 1,
            Row {
                receiver_facies: RECEIVER_NONE | (FACIES_LAKE << FACIES_SHIFT),
                water_m: 120,
                ..wet(90, 0)
            },
        );
        assert_eq!(ctx_of(&Held(lake)), Some(true));
        // Through a spilling lake's node onward to a pit: closed.
        let mut spill = chain(&l, s, &[100, 100, 100], RECEIVER_NONE).0;
        if let Some(r) = spill.get_mut(&s) {
            r.receiver_facies |= FACIES_LAKE << FACIES_SHIFT;
        }
        assert_eq!(ctx_of(&Held(spill)), Some(true));
        // The water goes on downhill: not the floor.
        assert_eq!(
            ctx_of(&chain(&l, s, &[100, 50, 0], RECEIVER_NONE)),
            Some(false)
        );
        // It reaches the sea across a flat under the sea's level: not closed.
        let mut sea = chain(&l, s, &[-20, -20], 0).0;
        sea.insert(
            s + 1,
            Row {
                receiver_facies: RECEIVER_NONE | (FACIES_SEA << FACIES_SHIFT),
                ..wet(-10, 0)
            },
        );
        assert_eq!(ctx_of(&Held(sea)), Some(false));
        // A row on the chain not held: nothing — the first, or one past it.
        assert_eq!(ctx_of(&Held(BTreeMap::new())), None);
        let mut gap = chain(&l, s, &[100, 100, 100], RECEIVER_NONE).0;
        gap.remove(&(s + 2));
        assert_eq!(ctx_of(&Held(gap)), None);
        // Two flats each other's receiver: the walk ends after every node, not closed.
        let mut ring = BTreeMap::new();
        ring.insert(s, wet(100, toward(&l, s, s + 1, 0)));
        ring.insert(s + 1, wet(100, toward(&l, s + 1, s, 0)));
        assert_eq!(ctx_of(&Held(ring)), Some(false));
        // A flat whose receiver's chain is not held reads nothing at the node.
        let mut cut = chain(&l, s, &[100, 100, 100], RECEIVER_NONE).0;
        cut.remove(&(s + 2));
        let cut = Held(cut);
        let ctx = Context {
            lattice: &l,
            rows: &cut,
            sea_m: 0,
            words: words(true),
        };
        assert_eq!(node(&ctx, s, None), None);
    }
}
