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

/// ★ A PROVINCE'S BARE ROCK: each of its four rocks a quarter, by its material group — the expectation of the generator's
/// bed draw, and the rock kind under every cover until the outcrop rule (C14) says which bed stands at the surface.
#[must_use]
pub fn province_rocks(p: Province) -> Shares {
    let mut out = [0u16; MATERIALS];
    for s in p.rocks() {
        out[rock_material(s).index()] += QUARTER;
    }
    out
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
}

impl SubstanceWords {
    /// The words of a body's solve words.
    #[must_use]
    pub fn of(words: &SolveWords) -> SubstanceWords {
        SubstanceWords {
            has_air: words.has_air(),
            age_yr: words.age_yr,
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
        shares: province_rocks(province),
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
        let ratio = u / Gf::from_f64(P0_M_YR);
        if ratio >= Gf::from_f64(PATCHY_END) {
            out.soil_m = Some(Gf::ZERO);
        } else if ratio >= Gf::ONE {
            out.soil_m = Some(Gf::ZERO);
            out.shares = whole(Material::WeatheredRockFace);
        } else {
            out.soil_m = Some(soil_depth_m(u, Gf::from_i64(ctx.words.age_yr as i64)));
            let quarter = (degree * Gf::from_i64(4)).to_i64_floor().clamp(0, 3) as usize;
            out.shares = whole(Material::ALL[Material::SoilYoung.index() + quarter]);
        }
    }
    Some(Ground::Land(out))
}

#[cfg(test)]
mod tests {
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
        assert_eq!(head.shares, province_rocks(DEFAULT_PROVINCE));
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
        // Much water: the lowering passes the production twice — rock; between once and twice — the weathered face.
        let rock = land(node(&ctx, start + 1, Some(Gf::from_f64(1.0e12))));
        assert_eq!(rock.shares, province_rocks(DEFAULT_PROVINCE));
        assert_eq!(rock.soil_m, Some(Gf::ZERO));
        // Solve U = 1.5·P₀ for its water at the slope (1 000 m over the chord).
        let s = 1_000.0 / f64::from(l.chord_m(start + 1, start + 2).max(1));
        let q15 = 1.5 * P0_M_YR / (JOINT_K_LP * pow(s, JOINT_N));
        let patchy = land(node(&ctx, start + 1, Some(Gf::from_f64(q15))));
        assert_eq!(patchy.shares, whole(Material::WeatheredRockFace));
        assert_eq!(patchy.soil_m, Some(Gf::ZERO));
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
        assert_eq!(d.shares, province_rocks(DEFAULT_PROVINCE));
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
