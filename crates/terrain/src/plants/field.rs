//! ★ THE PLANTS' FIELDS (rulings B385–B391; the design `docs/investigation/2026-12-12/stateless_plants_design.md` §4 and §9a step 1):
//! the canopy law's parts of each 16 m cell of a finished tile — Walter's two layers (the trees' canopy, the open green), the herbs
//! and the grass under them by the floor's light (LPJ-GUESS), the shrubs past the treeline, the wet marks and the bare rock by the
//! landslides' law — as a function of the stored world alone: the body's rows, its climate record, its charter's words and the
//! finished 16 m tiles round it. ONE CODE for the planet's shard (which computes and stores them, B386) and the client (until it
//! draws only what it is sent), under the generator's float fence (B388): every transcendental `Gf`'s own, no platform `min`/`max`.
//!
//! The law is the client's `vd_client::ecotone` plane, moved here whole with the game's defaults (the canopy law on, the floor's
//! light LPJ-GUESS's, the landslides' rock, the soil's own rock); its bench switches stay with the client. Two cures the move
//! makes (the plants' design §4): a node's placing threshold reads its OWN tile on its own face (a node across a face edge was
//! refused), and the caller hands the finished tiles a plane reads (the tile and its eight neighbours).

use std::collections::BTreeMap;
use std::sync::Arc;

use vd_seed::bend::Face;

use crate::fine::l1::TileKey;
use crate::fine::read::FineBook;
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::plants::placing::{Placing, on_soil, support_r};
use crate::plants::sub_areas::CoarseGround;
use crate::soil::RIVER_WHOLE;
use crate::solve::SolveWords;
use crate::substance::ecotone::{self as eco, CellAir, Place};
use crate::substance::{
    CoverClimate, PlantClimate, Rows, SubstanceWords, WetClimate, kept_types, plant_climate,
};

/// The parts a plane cell holds: the trees' canopy, the open green, the herbs, the grass, the shrubs, the shrubs' height times
/// their share, the wet mark, the shrubs' wet mark, the bare rock.
pub const PLANE_PARTS: usize = 9;

/// The law's values a table entry keeps (Walter's split, the share of the years, Cai's water and light limits).
const LAW_VALUES: usize = 6;

/// A node's alpine belt: the shrub law read up its relief in these steps (m) to this reach over its row.
pub const SHRUB_BELT_STEP_M: f64 = 100.0;
/// See [`SHRUB_BELT_STEP_M`].
pub const SHRUB_BELT_REACH_M: f64 = 3_000.0;

/// A tile's raster of one value a cell (the run-on, the topsoil's capacity), `None` where the tile is not held.
type Raster = Option<Arc<Vec<f32>>>;
/// A cascade's key: the node, the topsoil's and the water's buckets, the frozen seasons' mask with its air, the store below.
type PhiKey = (u32, i64, i64, (u64, i64), i64);
/// A cell's ground: its height (m), its run-on cells, its topsoil's capacity (mm; `None` where its soil's window is not whole)
/// and its dry share.
type CellGround = (f64, f64, Option<f64>, f64);
/// A cell's canopy parts (trees, open, herbs, grass) and its shrubs (share, wet, height).
type CellParts = ((f64, f64, f64, f64), (f64, bool, f64));

/// THE FENCE'S FLOAT HELPERS (B388): `min` and `max` as two comparisons (the standard library's are not fixed on `±0`), and the
/// transcendentals through `Gf`'s own.
trait Fenced: Sized {
    fn fmin(self, other: Self) -> Self;
    fn fmax(self, other: Self) -> Self;
    fn ln_g(self) -> Self;
    fn exp_g(self) -> Self;
}

impl Fenced for f64 {
    fn fmin(self, other: f64) -> f64 {
        if self.is_nan() || other < self {
            other
        } else {
            self
        }
    }
    fn fmax(self, other: f64) -> f64 {
        if self.is_nan() || other > self {
            other
        } else {
            self
        }
    }
    fn ln_g(self) -> f64 {
        Gf::from_f64(self).ln().to_f64()
    }
    fn exp_g(self) -> f64 {
        Gf::from_f64(self).exp().to_f64()
    }
}

/// ★ HOW A COARSE CELL'S 16 m SUB-CELLS ARE READ (rulings B414–B415; `docs/investigation/2026-12-19/subcell_canopy_sources.md`
/// §2, §4 B2; the far design §19–20): the canopy law at each row's upslope area (16 m cells) and topsoil capacity, weighted. THE
/// GAME'S IS [`SubCell::Measured`] (ruling B419); the others a bench's ([`LawField::set_subcell`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubCell {
    /// ★ The 16 m areas measured under a 128 m cell on our own solved ground, by the cell's upslope area and its ground's slope
    /// ([`super::sub_areas::areas_under`]).
    Measured,
    /// Every point at its cell's outlet's whole area (×64 at 128 m), at the cell's own capacity — variant (a).
    Outlet,
    /// The network's area law `P(A ≥ a) ∝ a^(−β)` (Rodríguez-Iturbe et al. 1992) truncated at one cell and the outlet — (b).
    Network(f64),
    /// The side-ratio rows (unchannelled flow keeps its area per unit contour: Quinn et al. 1991, Ducharne 2009):
    /// `A₁₆ = s·(A_c − 1) + k`, k = 1..s, s the side ratio — (c), the game's until ruling B419: every row carries the outlet's
    /// inflow, so a valley's cell stood wet over its whole width.
    Rows,
    /// The rows on the steady hillslope soil `h = h₀·max(0, ln(P₀/e))` (Heimsath's production at steady state) — (d).
    RowsSoil,
    /// The two-regime set: the channel head `A_ch` where the creep's slope meets the joint law's (Perron et al. 2009), the
    /// rows on the steady soil below it, a valley share `1/(2·A_ch + 1)` (Horton's hillslope length) over the network law of
    /// exponent β on `[A_ch, A_out]` at the gathered soil above it — (e).
    TwoRegime(f64),
}

/// A coarse cell's sub-cell inputs ([`crate::fine::l2::subcell_inputs`]): the joint law's rate read back (m a body year), the
/// bed's erodibility and the rain (m a body year).
pub type SubCellIn = [f64; 3];

/// ★ THE SIDE-RATIO ROWS (Quinn et al. 1991; Ducharne 2009: unchannelled flow keeps its area per unit of contour at every
/// resolution): a coarse cell whose upslope area is `outlet` 16 m cells (its own [`crate::fine::runon::COARSE_BLOCK`]² among
/// them) holds rows of 16 m cells with the areas `s·(A_c − 1) + k`, k = 1..s, s the side ratio and `A_c = outlet/s²` its area in
/// its own cells — each row a share `1/s`. MEASURED (`examples/canopy_levels.rs`, 2026-12-19): under the 128 m cells draining
/// only themselves the 16 m areas stand 12 / 37 / 41 / 9 % in the octaves 1, 2–3, 4–7, 8 (the rows' 12.5 / 25 / 50 / 12.5 %) on
/// the plain and 16 / 34 / 36 / 12 % on the mountain; the plain's 128 m crowns against the 16 m fold 0.781 / 0.730, RMS 0.088,
/// correlation +0.81 (the outlet's whole area at every point read 0.832, RMS 0.155, +0.58; the network law 0.572, RMS 0.190).
#[must_use]
pub fn side_rows(outlet: f64) -> [(f64, f64); crate::fine::runon::COARSE_BLOCK] {
    let s = crate::fine::runon::COARSE_BLOCK as f64;
    let a_c = (outlet / (s * s)).fmax(1.0);
    let mut out = [(1.0 / s, 1.0); crate::fine::runon::COARSE_BLOCK];
    for (k, row) in out.iter_mut().enumerate() {
        row.1 = s * (a_c - 1.0) + (k + 1) as f64;
    }
    out
}

/// Quantiles of the network's area law of exponent `beta` truncated to `[lo, hi]` (16 m cells): `count` midpoints, each
/// `(lo^(−β) − u·(lo^(−β) − hi^(−β)))^(−1/β)` at its share `u`.
fn network_quantiles(beta: f64, (lo, hi): (f64, f64), count: usize) -> Vec<f64> {
    if hi <= lo {
        return vec![lo; count];
    }
    let (tl, th) = ((-beta * lo.ln_g()).exp_g(), (-beta * hi.ln_g()).exp_g());
    (0..count)
        .map(|k| {
            let u = (k as f64 + 0.5) / count as f64;
            let s = tl - u * (tl - th);
            (-s.ln_g() / beta).exp_g().fmax(lo).fmin(hi)
        })
        .collect()
}

/// ★ THE CHANNEL HEAD of a coarse cell's 16 m sub-cells (the research note §1.1, the 16 m solve's own crossing): the area (16 m
/// cells) where the creep's steady slope for the rate over the basement's erodibility, at the area per unit contour `16·A` m,
/// meets the joint law's slope for the rate over the bed's erodibility at the water `A·256 m²·rain` — the gentler sets a point,
/// so below it the creep holds. Bisected on `ln A` in `[1, 2^24]`; the ends where the two do not cross.
#[must_use]
pub fn channel_head(rate: f64, k_bed: f64, rain_m_yr: f64) -> f64 {
    let basement = f64::from(crate::strata::Province::CrystallineBasement.erodibility_q8()) / 256.0;
    let (kh, ror, sc) = (
        crate::soil::CREEP_KAPPA_M2_YR,
        crate::soil::ROCK_OVER_SOIL,
        crate::soil::CREEP_CRITICAL_SLOPE,
    );
    let e = rate / basement;
    let u = rate / k_bed.fmax(1.0e-12);
    let creep = |a: f64| {
        let q = ror * e * 16.0 * a;
        2.0 * q / (kh + (kh * kh + 4.0 * q * q / (sc * sc)).sqrt())
    };
    let river = |a: f64| {
        let q = a * 256.0 * rain_m_yr;
        if q <= 0.0 || u <= 0.0 {
            return f64::MAX;
        }
        ((u / (crate::solve::JOINT_K_LP * q)).ln_g() / crate::solve::JOINT_N).exp_g()
    };
    let (mut lo, mut hi) = (0.0f64, 24.0 * core::f64::consts::LN_2);
    if creep(1.0) >= river(1.0) {
        return 1.0;
    }
    if creep(hi.exp_g()) < river(hi.exp_g()) {
        return hi.exp_g();
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let a = mid.exp_g();
        if creep(a) < river(a) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp_g()
}

/// ★ A COARSE CELL'S SUB-CELL ROWS by `law` ([`SubCell`]): `(weight, area in 16 m cells, capacity mm)`. `outlet` the cell's
/// whole upslope area in 16 m cells, `ratio` the side ratio (8 at 128 m), `ground` the ground it is read on, `cap` the cell's own
/// capacity, `hill_cap` its capacity on the steady hillslope soil, `gathered` the gathered soil's, `inputs` the cell's
/// ([`SubCellIn`]).
#[must_use]
pub fn subcell_rows(
    law: SubCell,
    (outlet, ratio): (f64, f64),
    ground: CoarseGround,
    (cap, hill_cap, gathered): (Option<f64>, Option<f64>, f64),
    inputs: Option<SubCellIn>,
) -> Vec<(f64, f64, Option<f64>)> {
    let rows = |top: f64, cap: Option<f64>| -> Vec<(f64, f64, Option<f64>)> {
        if ratio == crate::fine::runon::COARSE_BLOCK as f64 {
            return side_rows(outlet).iter().map(|&(w, a)| (w, a.fmin(top), cap)).collect();
        }
        let n = ratio.round() as usize;
        let a_c = (outlet / (ratio * ratio)).fmax(1.0);
        (1..=n)
            .map(|k| (1.0 / n as f64, (ratio * (a_c - 1.0) + k as f64).fmin(top), cap))
            .collect()
    };
    match law {
        SubCell::Measured => super::sub_areas::shares_under(ground, outlet)
            .iter()
            .map(|&(w, a)| (w, a, cap))
            .collect(),
        SubCell::Outlet => vec![(1.0, outlet, cap)],
        SubCell::Network(beta) => network_quantiles(beta, (1.0, outlet.fmax(1.0)), 8)
            .into_iter()
            .map(|a| (1.0 / 8.0, a, cap))
            .collect(),
        SubCell::Rows => rows(f64::MAX, cap),
        SubCell::RowsSoil => rows(f64::MAX, hill_cap.or(cap)),
        SubCell::TwoRegime(beta) => {
            let Some([rate, k, rain]) = inputs else {
                return rows(f64::MAX, hill_cap.or(cap));
            };
            let a_ch = channel_head(rate, k, rain);
            let hill = hill_cap.or(cap);
            if outlet <= a_ch {
                return rows(a_ch, hill);
            }
            let f_v = 1.0 / (2.0 * a_ch + 1.0);
            let mut out: Vec<(f64, f64, Option<f64>)> = (0..4)
                .map(|j| ((1.0 - f_v) / 4.0, 1.0 + (a_ch - 1.0) * (j as f64 + 0.5) / 4.0, hill))
                .collect();
            out.extend(
                network_quantiles(beta, (a_ch, outlet), 4)
                    .into_iter()
                    .map(|a| (f_v / 4.0, a, Some(gathered))),
            );
            out
        }
    }
}

/// THE LAW'S FIELD OF ONE REALM'S GROUND: its laws, its rows and the nodes and tiles it has read (kept for its life).
pub struct LawField<'a> {
    laws: Arc<FieldLaws>,
    lattice: &'a MacroLattice,
    rows: &'a (dyn Rows + Sync),
    sea_m: i16,
    words: SubstanceWords,
    nodes_in: BTreeMap<u32, Option<Arc<NodeIn>>>,
    inputs: BTreeMap<u32, Option<(f64, f64)>>,
    stands: BTreeMap<u32, Option<crate::forest::Stand>>,
    shrub_stands: BTreeMap<u32, Option<crate::forest::Stand>>,
    shrub_laws: BTreeMap<(u32, i64), Option<(PlantClimate, Gf)>>,
    colds: BTreeMap<(u32, i64), f64>,
    roots: BTreeMap<u32, f64>,
    greens: BTreeMap<(u32, i64, i64), (Gf, Gf, Gf)>,
    phis: BTreeMap<PhiKey, f64>,
    slide_e: BTreeMap<u32, f64>,
    placings: BTreeMap<u32, Placing>,
    runon: BTreeMap<(u8, Face, i32, i32), Raster>,
    planes: BTreeMap<(u8, Face, i32, i32), Raster>,
    ranks: BTreeMap<(Face, i32, i32), Option<Arc<Rank>>>,
    lights: BTreeMap<u32, Vec<(u64, Gf)>>,
    canopy: BTreeMap<(Face, i32, i32), Option<Arc<Plane>>>,
    /// ★ The coarse cells' sub-cell law ([`SubCell::Measured`] the game's) and a bench's tile's cells' inputs
    /// ([`LawField::set_subcell`]).
    subcell: (SubCell, Option<Arc<Vec<Option<SubCellIn>>>>),
}

impl FieldLaws {
    /// The laws of a body's ground, read once: its climate record, its charter's solve and substance words and its sea's datum
    /// (m); `None` where the record does not read.
    #[must_use]
    pub fn new(
        body: &crate::BodyDefinition,
        record: &crate::sea_wind::SeaWind,
        (solve, words): (&SolveWords, &SubstanceWords),
        sea_m: i16,
    ) -> Option<FieldLaws> {
        let lapse = crate::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, solve.mu_q8);
        Some(FieldLaws {
            air: CellAir::new(record, lapse, Gf::ZERO)?,
            cover: CoverClimate::new(record, words, sea_m)?,
            wet: WetClimate::new(record, words)?,
            year_days: Gf::from_i64(words.year_s as i64) / Gf::from_i64(86_400),
            age: Gf::from_i64(words.age_yr as i64),
            sea_m: f64::from(sea_m),
        })
    }
}

impl<'a> LawField<'a> {
    /// The field of a body's ground on its laws ([`FieldLaws`]), its lattice and rows, its substance words and its sea's datum (m).
    #[must_use]
    pub fn new(
        laws: Arc<FieldLaws>,
        (lattice, rows): (&'a MacroLattice, &'a (dyn Rows + Sync)),
        words: SubstanceWords,
        sea_m: i16,
    ) -> LawField<'a> {
        LawField {
            laws,
            lattice,
            rows,
            sea_m,
            words,
            nodes_in: BTreeMap::new(),
            inputs: BTreeMap::new(),
            stands: BTreeMap::new(),
            shrub_stands: BTreeMap::new(),
            shrub_laws: BTreeMap::new(),
            colds: BTreeMap::new(),
            roots: BTreeMap::new(),
            greens: BTreeMap::new(),
            phis: BTreeMap::new(),
            slide_e: BTreeMap::new(),
            placings: BTreeMap::new(),
            runon: BTreeMap::new(),
            planes: BTreeMap::new(),
            ranks: BTreeMap::new(),
            lights: BTreeMap::new(),
            canopy: BTreeMap::new(),
            subcell: (SubCell::Measured, None),
        }
    }

    /// ★ (A bench's, ruling B414) read a COARSE level's cells by the sub-cell `law` ([`SubCell`]; [`SubCell::Measured`] the game's),
    /// `inputs` the next tile's cells' ([`crate::fine::l2::subcell_inputs`], row by row; empty for none).
    pub fn set_subcell(&mut self, law: SubCell, inputs: Vec<Option<SubCellIn>>) {
        self.subcell = (law, (!inputs.is_empty()).then(|| Arc::new(inputs)));
    }

    /// ★ THE CANOPY PLANE OF A FINISHED 16 m TILE (the plants' design §4): each cell's parts ([`PLANE_PARTS`]), `None` for a cell
    /// with no ground or no node answering — the law tabulated per node as the client's `PlaneLaw::Table` (B379).
    pub fn tile_plane(
        &mut self,
        book: &FineBook,
        face: Face,
        (tx, ty): (i32, i32),
    ) -> Vec<Option<[f64; PLANE_PARTS]>> {
        self.plane_cells(book, face, (tx, ty))
    }

    /// The body's lattice this field reads.
    #[must_use]
    pub fn lattice(&self) -> &'a MacroLattice {
        self.lattice
    }

    /// The body's sea, whole metres from the ladder radius (the rows' own unit).
    #[must_use]
    pub fn sea_m(&self) -> i16 {
        self.sea_m
    }

    /// ★ A NODE'S LANDSLIDES' BARE SHARE (rulings B375–B376: the node law's own rock shares; nought for water or a row not held) —
    /// what the far words place over a tile's cells (ruling B399).
    pub fn landslide_share(&mut self, node: u32) -> f64 {
        self.landslide_e(node)
    }

    /// ★ A SIBLING FIELD (B392: a record's blocks on several threads): the same laws, lattice, rows and words, the planes this
    /// field holds shared, its own nodes read afresh.
    #[must_use]
    pub fn sibling(&self) -> LawField<'a> {
        let mut s = LawField::new(
            Arc::clone(&self.laws),
            (self.lattice, self.rows),
            self.words,
            self.sea_m,
        );
        s.canopy = self.canopy.clone();
        s
    }

    /// ★ A 16 m CELL'S CHANNEL SHARE AND ITS RUN-ON (the rocks' channels, B329; [`crate::plants::rocks`]): the share of the cell
    /// that is its river's ground (the steady soil law's split, `crate::soil::tile_ground`) and its upslope area in cells (the
    /// run-on plane, at least the cell itself); `None` where its tile is not held.
    pub fn river_cell(
        &mut self,
        book: &FineBook,
        face: Face,
        (x, y): (i64, i64),
    ) -> Option<(f64, f64)> {
        let n = i64::from(book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let (tx, ty) = ((x >> s) as i32, (y >> s) as i32);
        let c = (((y & mask) << s) | (x & mask)) as usize;
        let rank = self.rank(book, face, tx, ty)?;
        let river = (1.0 - f64::from(*rank.hill.get(c)?)).clamp(0.0, 1.0);
        let runon = self.runon_plane(book, face, tx, ty)?;
        Some((river, f64::from(*runon.get(c)?).fmax(1.0)))
    }

    /// ★ A NODE'S RUNOFF, mm a year (the game's Turc–Pike law on its rain and demand; the rocks' channels).
    pub fn node_runoff_mm(&mut self, node: u32) -> Option<f64> {
        self.node_input(node).map(|(input, _)| input.runoff)
    }

    /// ★ A 16 m CELL'S BARE ROCK SHARE as its tile's plane holds it ([`P_BARE`]; the rocks' sources): `None` where the plane or the
    /// cell is not held.
    pub fn bare_cell(&mut self, book: &FineBook, face: Face, (x, y): (i64, i64)) -> Option<f64> {
        let n = i64::from(book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let plane = self.plane_of(book, face, (x >> s) as i32, (y >> s) as i32)?;
        let (p, h) = plane.at(0, (x & mask) as usize, (y & mask) as usize);
        (h > 0.0).then_some(p[P_BARE])
    }

    /// The node law's context on this field's ground (`crate::substance::node`).
    #[must_use]
    pub fn substance_context(&self) -> crate::substance::Context<'a> {
        crate::substance::Context {
            lattice: self.lattice,
            rows: self.rows,
            sea_m: self.sea_m,
            words: self.words,
        }
    }

    /// ★ A TILE'S PLANE AS SENT (rulings B386–B392): the planet's shard's plane of the tile held as this field's own, so a reading
    /// takes it and the law is never run again for it on this host.
    pub fn hold_plane(&mut self, face: Face, tx: i32, ty: i32, plane: Arc<Plane>) {
        self.canopy.insert((face, tx, ty), Some(plane));
    }

    /// ★ A TILE'S PLANE ([`Plane`]), made once ([`LawField::tile_plane`]); `None` where the 16 m book does not hold the tile.
    pub fn plane_of(
        &mut self,
        book: &FineBook,
        face: Face,
        tx: i32,
        ty: i32,
    ) -> Option<Arc<Plane>> {
        if let Some(p) = self.canopy.get(&(face, tx, ty)) {
            return p.clone();
        }
        let side = book.side();
        let n = i64::from(book.edge_cells());
        let (cx, cy) = (i64::from(tx) * side as i64, i64::from(ty) * side as i64);
        let held = tx >= 0 && ty >= 0 && cx < n && cy < n && book.sample0(face, cx, cy).is_some();
        let plane =
            held.then(|| Arc::new(Plane::new(side, &self.tile_plane(book, face, (tx, ty)))));
        self.canopy.insert((face, tx, ty), plane.clone());
        plane
    }

    /// ★ THE CANOPY'S PARTS AT A POINT `(cu, cv)` (rung-0 cells) of `face`: the 16 m cells round it by the cubic B-spline, their
    /// held weights renormalised; with the weight held. `None` where under half the weight is held.
    pub fn smooth_parts(
        &mut self,
        book: &FineBook,
        face: Face,
        (cu, cv): (f64, f64),
    ) -> Option<([f64; PLANE_PARTS], f64)> {
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v) = (cu / cell - 0.5, cv / cell - 0.5);
        let (i0, j0) = (u.floor(), v.floor());
        let (wu, wv) = (bspline(u - i0), bspline(v - j0));
        let s = book.side_shift();
        let n = i64::from(book.edge_cells());
        let m = (1i64 << s) - 1;
        let (mut sum, mut held) = ([0.0; PLANE_PARTS], 0.0);
        // ★ (The speed for the server, B386 — MEASURED, the forest tile's record: this read and its plane lookups half the work):
        // the 4 × 4 squares fall in at most 2 × 2 tiles, so each tile's plane is read once a point, never once a square — the
        // same squares, weights and sums in the same order, so the same bits.
        let (x0, y0) = (i0 as i64 - 1, j0 as i64 - 1);
        let (tx0, ty0) = (x0 >> s, y0 >> s);
        let mut planes: [[Option<Arc<Plane>>; 2]; 2] = Default::default();
        let mut asked = [[false; 2]; 2];
        for (b, wb) in wv.iter().enumerate() {
            for (a, wa) in wu.iter().enumerate() {
                let (x, y) = (x0 + a as i64, y0 + b as i64);
                if x < 0 || y < 0 || x >= n || y >= n {
                    continue;
                }
                let (dx, dy) = (((x >> s) - tx0) as usize, ((y >> s) - ty0) as usize);
                if !asked[dy][dx] {
                    planes[dy][dx] = self.plane_of(book, face, (x >> s) as i32, (y >> s) as i32);
                    asked[dy][dx] = true;
                }
                let Some(plane) = planes[dy][dx].as_deref() else {
                    continue;
                };
                let (p, h) = plane.at(0, (x & m) as usize, (y & m) as usize);
                let w = wa * wb * h;
                for (o, q) in sum.iter_mut().zip(p) {
                    *o += w * q;
                }
                held += w;
            }
        }
        (held >= 0.5).then(|| (sum.map(|q| q / held), held))
    }

    fn dir(&self, node: u32) -> [Gf; 3] {
        crate::seasons::grid::unit(self.lattice.direction(node))
    }

    /// A node's datum air (K) and its row's height over the sea (m).
    fn node_air(&mut self, node: u32) -> Option<(f64, f64)> {
        if let Some(v) = self.inputs.get(&node) {
            return *v;
        }
        let v = self.rows.row(node).map(|row| {
            (
                self.laws.air.sea_air_k(self.dir(node)).to_f64(),
                f64::from(row.z_m) - self.laws.sea_m,
            )
        });
        self.inputs.insert(node, v);
        v
    }

    /// The run-on plane of the tile `(tx, ty)` of `book` on `face`: each cell's multiple-flow upslope cells
    /// ([`crate::fine::runon::inner_areas`], the one implementation the shard's fold reads: B377) over the tile and a halo of
    /// [`crate::fine::runon::HALO`] cells from the tiles beside it.
    fn runon_plane(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Raster {
        let level = book.level().id();
        if let Some(p) = self.runon.get(&(level, face, tx, ty)) {
            return p.clone();
        }
        let halo = crate::fine::runon::halo_of(book.level()) as i64;
        let side = book.side() as i64;
        let n = i64::from(book.edge_cells());
        let w = side + 2 * halo;
        let (x0, y0) = (i64::from(tx) * side - halo, i64::from(ty) * side - halo);
        let mut h = Vec::with_capacity((w * w) as usize);
        let mut held = 0usize;
        for y in 0..w {
            for x in 0..w {
                let (cx, cy) = (x0 + x, y0 + y);
                let z = if cx < 0 || cy < 0 || cx >= n || cy >= n {
                    None
                } else {
                    book.sample0(face, cx, cy)
                };
                if z.is_some()
                    && (halo..halo + side).contains(&x)
                    && (halo..halo + side).contains(&y)
                {
                    held += 1;
                }
                h.push(z.map_or(f64::NAN, |q| f64::from(q) / 4.0));
            }
        }
        let plane = (held > 0)
            .then(|| crate::fine::runon::inner_areas(&h, side as usize, halo as usize))
            .flatten()
            .map(|area| Arc::new(area.iter().map(|&a| a as f32).collect()));
        self.runon.insert((level, face, tx, ty), plane.clone());
        plane
    }

    /// The topsoil's capacity plane of a tile (mm a cell; `NaN` where its soil's window is not whole): the steady soil's depth
    /// on the hillslope, the gathered depth on the river's ground (`crate::soil::tile_ground`).
    fn plane(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Raster {
        let level = book.level().id();
        if let Some(p) = self.planes.get(&(level, face, tx, ty)) {
            return p.clone();
        }
        let gathered = eco::capacity_mm(eco::gathered_depth_m(self.laws.age)).to_f64();
        let age = self.laws.age;
        let made = crate::soil::tile_ground(book, TileKey { face, tx, ty }).map(|ground| {
            Arc::new(
                ground
                    .iter()
                    .map(|g| match g {
                        None => f32::NAN,
                        Some(g) => {
                            let hill = f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                            let own = g.soil.map_or(gathered, |s| {
                                eco::capacity_mm(eco::cell_depth_m(&s, age)).to_f64()
                            });
                            (hill * own + (1.0 - hill) * gathered) as f32
                        }
                    })
                    .collect::<Vec<f32>>(),
            )
        });
        self.planes.insert((level, face, tx, ty), made.clone());
        made
    }

    /// A tile's cells as the placing reads them ([`Rank`]).
    fn rank(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Option<Arc<Rank>> {
        if let Some(r) = self.ranks.get(&(face, tx, ty)) {
            return r.clone();
        }
        let rank = (|| {
            let ground = crate::soil::tile_ground(book, TileKey { face, tx, ty })?;
            let sc2 = crate::surface::SOIL_CRITICAL_SLOPE * crate::surface::SOIL_CRITICAL_SLOPE;
            let n = ground.len();
            let mut r = Rank {
                potential: Vec::with_capacity(n),
                hill: Vec::with_capacity(n),
                off_slope: Vec::with_capacity(n),
            };
            for g in &ground {
                let (p, h, a) = match g {
                    None => (f32::NAN, 0.0, 0.0),
                    Some(g) => {
                        let hill = f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                        match g.soil {
                            Some(c) => {
                                let s = c.slope.to_f64();
                                let off = 1.0 - (s * s / sc2).fmin(1.0);
                                (c.potential.to_f64() as f32, hill as f32, off as f32)
                            }
                            None => (f32::NAN, 0.0, 1.0),
                        }
                    }
                };
                r.potential.push(p);
                r.hill.push(h);
                r.off_slope.push(a);
            }
            Some(Arc::new(r))
        })();
        self.ranks.insert((face, tx, ty), rank.clone());
        rank
    }

    /// A node's landslides' bare share (rulings B375–B376: the node law's own rock shares, `crate::substance::node`).
    fn landslide_e(&mut self, node: u32) -> f64 {
        if let Some(&e) = self.slide_e.get(&node) {
            return e;
        }
        let ctx = crate::substance::Context {
            lattice: self.lattice,
            rows: self.rows,
            sea_m: self.sea_m,
            words: self.words,
        };
        let e = match crate::substance::node(&ctx, node, None) {
            Some(crate::substance::Ground::Land(n)) => Some(
                n.shares[..crate::substance::ROCK_MATERIALS]
                    .iter()
                    .map(|&x| f64::from(x))
                    .sum::<f64>()
                    / f64::from(crate::substance::SHARE_ONE),
            ),
            _ => None,
        };
        if let Some(e) = e {
            self.slide_e.insert(node, e);
        }
        e.unwrap_or(0.0)
    }

    /// ★ A NODE'S ROCK AT A CELL (B376, [`Placing`]): the bare share of the hillslope of a cell at the soil potential `p`, the node's
    /// landslides' share `e` laid over its own tile's cells (on its own face: a node across a face edge reads its tile there, the
    /// plants' design §4) by the level's rule; `None` while that tile is not held.
    fn node_rock(&mut self, book: &FineBook, node: u32, e: f64, p: f32) -> Option<f64> {
        if let Some(t) = self.placings.get(&node) {
            return Some(t.share(p));
        }
        let (face, i, j) = self.lattice.split(node);
        // ★ The node's own cells in its tile (ruling B399: a 128 m tile holds 8 × 8 nodes; a 16 m tile is one node), the tile's
        // outermost ring left out as before.
        let shift = book.level().tile_nodes_shift();
        let side = book.side();
        let per = side >> shift;
        let rank = self.rank(book, face, i >> shift, j >> shift)?;
        let inner = (1i32 << shift) - 1;
        let (x0, y0) = (((i & inner) as usize) * per, ((j & inner) as usize) * per);
        let (mut cells, mut all) = (Vec::with_capacity(per * per), 0.0);
        for y in y0.max(1)..(y0 + per).min(side - 1) {
            for x in x0.max(1)..(x0 + per).min(side - 1) {
                let c = y * side + x;
                all += 1.0;
                let p = rank.potential[c];
                if !p.is_nan() {
                    cells.push((p, rank.hill[c]));
                }
            }
        }
        let r = support_r(vd_seed::ladder::cell_m(book.level().rung()).into());
        let t = Placing::of(cells, e.clamp(0.0, 1.0) * all, r);
        let share = t.share(p);
        self.placings.insert(node, t);
        Some(share)
    }

    /// ★ THE HERBS' SHARE OF THE FLOOR at a node's place (B324–B325, [`eco::herb_floor`]): under its woody layer's green `shade`,
    /// at the air `t_k` under `water`, by the light LPJ-GUESS's floor passes (the game's law).
    fn herb(&mut self, node: u32, input: &NodeIn, t_k: f64, water: f64, shade: f64) -> f64 {
        let (_, wl, _) = self.green_parts(node, input, t_k, water);
        let kept = self.lights.entry(node).or_default();
        let t_c = lpj_light(&input.place, Gf::from_f64(t_k), Some(kept));
        eco::herb_floor(wl, Gf::from_f64(shade.clamp(0.0, 0.999)), t_c).to_f64()
    }
}

/// A plane square's bytes: the [`PLANE_PARTS`] parts, then the held share.
pub const PLANE_BYTES: usize = PLANE_PARTS + 1;
/// The shrubs' height × share part (its whole [`SHRUB_H_SCALE_M`]).
pub const P_SHRUB_H: usize = 5;
/// The bare rock's share part (the soil law's placed rock, B373–B376).
pub const P_BARE: usize = 8;
/// The held share's byte in a square.
pub const P_HELD: usize = PLANE_PARTS;
/// The shrubs' height × share part's whole, m (the shrub law's heights stand under it).
pub const SHRUB_H_SCALE_M: f64 = 32.0;

/// A part's byte (the ground's words are bytes).
fn part_word(v: f64, whole: f64) -> u8 {
    ((v / whole).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// A part's value of its byte.
fn part_value(w: u8, whole: f64) -> f64 {
    f64::from(w) / 255.0 * whole
}

/// A part's whole (the shrubs' height word's metres, else one).
fn part_whole(k: usize) -> f64 {
    if k == P_SHRUB_H { SHRUB_H_SCALE_M } else { 1.0 }
}

/// ★ A TILE'S CANOPY PLANE WITH ITS MEANS (ruling B379; the plants' design §5 item 1 and step 6): level 0 its cells' parts as
/// bytes, each coarser level its four squares' held means — the field every rung reads, a coarser one the fold of the finer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    /// Level `k`: `(side >> k)²` squares, each its cells' parts (the held cells' means, the held share last).
    pub levels: Vec<Vec<[u8; PLANE_BYTES]>>,
    /// The level-0 side in cells (kept: every square's read takes it).
    side: usize,
}

impl Plane {
    /// The plane of a tile's cells (`side²`, row by row; `None` a cell not held) with its means.
    #[must_use]
    pub fn new(side: usize, cells: &[Option<[f64; PLANE_PARTS]>]) -> Plane {
        let mut level0 = Vec::with_capacity(side * side);
        for c in cells {
            let mut w = [0u8; PLANE_BYTES];
            if let Some(p) = c {
                for (k, v) in p.iter().enumerate() {
                    w[k] = part_word(*v, part_whole(k));
                }
                w[P_HELD] = u8::MAX;
            }
            level0.push(w);
        }
        Plane::from_level0(side, level0)
    }

    /// The plane of its level 0's squares (`side²` cells' bytes, row by row) with its means: each coarser square the held mean
    /// of its four (the one fold every host makes of a record's level 0).
    #[must_use]
    pub fn from_level0(side: usize, level0: Vec<[u8; PLANE_BYTES]>) -> Plane {
        Plane::from_level(side, 0, level0)
    }

    /// ★ THE PLANE FROM ITS LEVEL `k` (the plants' design §9a step 6, one source at every rung): `level`'s `(side >> k)²` squares
    /// and their means by the same fold, the finer levels not held (empty) — a far tile's coarser levels, sent before (or without)
    /// its finer ones, are the very folds of the finest the planet's shard made, so every rung reads the same field, only coarser.
    ///
    /// **Example.** A 256-cell tile's level 3 (32² squares) gives levels 3–8 held and 0–2 empty: [`Plane::finest`] 3.
    #[must_use]
    pub fn from_level(side: usize, k: usize, level: Vec<[u8; PLANE_BYTES]>) -> Plane {
        let mut levels = vec![Vec::new(); k];
        levels.push(level);
        let full = side;
        let mut s = side >> k;
        while s > 1 {
            let prev = levels.last().expect("a level");
            let h = s >> 1;
            let mut next = Vec::with_capacity(h * h);
            for y in 0..h {
                for x in 0..h {
                    let kids = [
                        prev[2 * y * s + 2 * x],
                        prev[2 * y * s + 2 * x + 1],
                        prev[(2 * y + 1) * s + 2 * x],
                        prev[(2 * y + 1) * s + 2 * x + 1],
                    ];
                    let held: f64 = kids.iter().map(|k| f64::from(k[P_HELD])).sum();
                    let mut w = [0u8; PLANE_BYTES];
                    if held > 0.0 {
                        for k in 0..P_HELD {
                            let v: f64 = kids
                                .iter()
                                .map(|c| f64::from(c[k]) * f64::from(c[P_HELD]))
                                .sum();
                            w[k] = (v / held).round() as u8;
                        }
                        w[P_HELD] = (held / 4.0).round() as u8;
                    }
                    next.push(w);
                }
            }
            levels.push(next);
            s = h;
        }
        Plane { levels, side: full }
    }

    /// The level-0 side in cells.
    #[must_use]
    pub fn side(&self) -> usize {
        self.side
    }

    /// The finest level held ([`Plane::from_level`]; 0 for a whole plane).
    #[must_use]
    pub fn finest(&self) -> usize {
        self.levels
            .iter()
            .position(|l| !l.is_empty())
            .unwrap_or(self.levels.len())
    }

    /// The square `(x, y)` of level `k`: its parts and its held share.
    #[must_use]
    pub fn at(&self, k: usize, x: usize, y: usize) -> ([f64; PLANE_PARTS], f64) {
        let side = self.side >> k;
        let w = self.levels[k][y * side + x];
        let mut p = [0.0; PLANE_PARTS];
        for (i, v) in p.iter_mut().enumerate() {
            *v = part_value(w[i], part_whole(i));
        }
        (p, f64::from(w[P_HELD]) / 255.0)
    }
}

/// The cubic B-spline's four weights at the fraction `t` past the second cell's centre (Σ = 1, C²).
#[must_use]
pub fn bspline(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    let u = 1.0 - t;
    [
        u * u * u / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ]
}

/// LPJ-GUESS's floor light at a place's air `t_k`, kept by the thawed seasons' mask (it reads the air only through them).
fn lpj_light(place: &Place, t_k: Gf, kept: Option<&mut Vec<(u64, Gf)>>) -> Gf {
    let zero_c = Gf::from_f64(273.15);
    let Some(kept) = kept.filter(|_| place.anomaly_k.len() <= 64) else {
        return eco::lpj_floor_light(place, t_k);
    };
    let mask = place
        .anomaly_k
        .iter()
        .enumerate()
        .fold(0u64, |m, (s, a)| m | (u64::from(t_k + *a > zero_c) << s));
    if let Some(&(_, l)) = kept.iter().find(|(m, _)| *m == mask) {
        return l;
    }
    let l = eco::lpj_floor_light(place, t_k);
    kept.push((mask, l));
    l
}

/// ★ What the plants' laws read on one realm's ground, made once from its climate record ([`FieldLaws::new`]).
pub struct FieldLaws {
    air: CellAir,
    cover: CoverClimate,
    wet: WetClimate,
    year_days: Gf,
    age: Gf,
    sea_m: f64,
}

/// One node's inputs.
struct NodeIn {
    place: Place,
    rain: f64,
    pet: f64,
    /// ★ Its runoff, mm a year (the game's Turc–Pike law on its rain and demand), read once a node (ruling B379: every cell's water
    /// read it — [`point_water`]).
    runoff: f64,
}

const L_TREES: usize = 0;

const L_OPEN: usize = 1;

const L_WOODY: usize = 2;

const L_COLD: usize = 3;

const L_WATER: usize = 4;

/// ★ ONE NODE'S CANOPY LAW TABULATED OVER A PLANE (ruling B379): the law's values ([`Field::walter_bucket`], Cai's limits) at the
/// law's own buckets of the air (0.25 K) and the water (5 % of its logarithm) — the very points the law blends between, read in
/// its order and weights, so a cell reads the law's own blend — and at the very topsoil bucket (2 mm) each cell reads (the law
/// takes its nearest; never read between: MEASURED, the capacity read linearly between every 2nd to 8th bucket missed the law
/// by 0.07–0.13 of the crowns at single cells of thin soil on the steep tiles, `examples/canopy_table_bench.rs`). The air's rows
/// each hold the water's buckets their cells reach, each slot the topsoil buckets read there. Filled lazily: an entry is the
/// law's once a cell reads it. What the law reads after its blend (the herbs' floor, the shrubs' woody share past the trees'
/// years) is read at the cell, as the law reads it; the shrubs' law by the air's nearest bucket (as the law reads it), kept a
/// row, and the herbs' floor light by the seasons the air thaws, kept by them.
struct LawTable {
    /// The first row's air bucket (`tq`, the air `tq/4` K).
    tq0: i64,
    /// Each row's water buckets `lo..=hi` and its first slot.
    rows: Vec<(i64, i64, usize)>,
    /// Each (air, water) slot's entries: the topsoil bucket and the law's values there.
    slots: Vec<Vec<(i64, [f64; LAW_VALUES])>>,
    /// Each row's shrub law: `None` until read, then the shrubs' height (m) where the shrub tundra stands.
    shrub: Vec<Option<Option<f64>>>,
    /// The herbs' floor light by the thawed seasons' mask (LPJ-GUESS's: [`eco::lpj_floor_light`] reads the air only through them).
    light: Vec<(u64, Gf)>,
}

/// One node's reach over a plane, gathered before its table is made: each air row's water buckets.
#[derive(Default)]
struct LawReach {
    rows: BTreeMap<i64, (i64, i64)>,
}

impl LawReach {
    /// A cell's reading at the air `tq` bucket and the water `wq` (and the next of each: the law blends the two).
    fn add(&mut self, tq: i64, wq: i64) {
        for t in [tq, tq + 1] {
            let r = self.rows.entry(t).or_insert((wq, wq + 1));
            r.0 = r.0.min(wq);
            r.1 = r.1.max(wq + 1);
        }
    }
}

/// ★ WHAT A TILE'S CELLS READ OF EACH NODE (ruling B379), gathered cell by cell ([`LawField::reach_cell`],
/// [`LawField::reach_parts`]) before the tables are made.
#[derive(Default)]
pub struct CellReach(BTreeMap<u32, LawReach>);

/// ★ THE NODES' TABLES OVER A TILE'S CELLS (ruling B379): each node's canopy law over the airs and the waters gathered for it — the
/// law's own values, so a reader has the same bits with them as without ([`LawTables::default`]: the law at every cell).
///
/// **Example.** A forested 128 m tile has 262 144 cells, each the law at eight areas under four nodes: some thirty million readings of a
/// few thousand values.
#[derive(Default)]
pub struct LawTables(BTreeMap<u32, Option<LawTable>>);

impl CellReach {
    /// The tables over what was gathered.
    #[must_use]
    pub fn tables(&self) -> LawTables {
        LawTables(
            self.0
                .iter()
                .map(|(node, r)| (*node, LawTable::new(r)))
                .collect(),
        )
    }
}

impl LawTable {
    /// The table over a node's reach; `None` for a reach of no cell.
    fn new(reach: &LawReach) -> Option<LawTable> {
        let (&tq0, _) = reach.rows.first_key_value()?;
        let (&tq1, _) = reach.rows.last_key_value()?;
        let mut rows = Vec::with_capacity((tq1 - tq0 + 1) as usize);
        let mut at = 0usize;
        for tq in tq0..=tq1 {
            let (lo, hi) = reach.rows.get(&tq).copied().unwrap_or((0, -1));
            rows.push((lo, hi, at));
            at += (hi - lo + 1).max(0) as usize;
        }
        Some(LawTable {
            tq0,
            shrub: vec![None; rows.len()],
            rows,
            slots: vec![Vec::new(); at],
            light: Vec::new(),
        })
    }

    /// The slot of the air bucket `tq` and the water bucket `wq`; `None` off the table.
    fn index(&self, tq: i64, wq: i64) -> Option<usize> {
        let (lo, hi, at) = *self.rows.get(usize::try_from(tq - self.tq0).ok()?)?;
        (lo..=hi).contains(&wq).then(|| at + (wq - lo) as usize)
    }
}

/// ★ ONE 16 m TILE'S CELLS AS THE PLACING READS THEM (the steady soil law, `crate::soil::tile_ground`): each cell's soil
/// potential (`NaN` where its soil's window is not whole or the cell is all river), its hillslope's share (the river's ground
/// is never the hillslope's rock) and its ground off the slope's own rock, `1 − (S/S_c)²` held to `[0, 1]` (the shader's
/// `slope_rock`, which the placed rock joins as the node's exposure does: `slope + (1 − slope)·placed`).
struct Rank {
    potential: Vec<f32>,
    hill: Vec<f32>,
    off_slope: Vec<f32>,
}

/// The law's blend of one place on a node's table: the four slots round its air `x_t = 4t` and its water `x_w = 20·ln w`, in
/// the law's own order and weights ([`buckets`]), each at the topsoil bucket `q` — its entry made by `fill(tq, wq, q)` the first
/// time it is read; `None` off the table.
fn table_read(
    table: &mut LawTable,
    (x_t, x_w): (f64, f64),
    q: i64,
    fill: &mut dyn FnMut(i64, i64, i64) -> [f64; LAW_VALUES],
) -> Option<[f64; LAW_VALUES]> {
    let (t0, w0) = (x_t.floor(), x_w.floor());
    let (a, b) = (x_t - t0, x_w - w0);
    let (t0, w0) = (t0 as i64, w0 as i64);
    let mut out = [0.0; LAW_VALUES];
    for ((tq, wq), w) in [
        ((t0, w0), (1.0 - a) * (1.0 - b)),
        ((t0 + 1, w0), a * (1.0 - b)),
        ((t0, w0 + 1), (1.0 - a) * b),
        ((t0 + 1, w0 + 1), a * b),
    ] {
        // (A slot of no weight is never filled: the law at a bucket the place does not read.)
        if w == 0.0 {
            continue;
        }
        let i = table.index(tq, wq)?;
        let slot = &mut table.slots[i];
        let v = match slot.iter().find(|(c, _)| *c == q) {
            Some((_, v)) => *v,
            None => {
                let v = fill(tq, wq, q);
                // (Most slots hold one topsoil: held at one entry until a second comes.)
                slot.reserve_exact(1);
                slot.push((q, v));
                v
            }
        };
        for (o, x) in out.iter_mut().zip(v) {
            *o += w * x;
        }
    }
    Some(out)
}

/// ★ A 16 m CELL'S BARE ROCK BY ITS OWN STEADY-SOIL LAW ([`one_soil`], B362): its hillslope's share where the soil potential
/// stands at or under nought (no steady soil: sharply convex, or past the creep's critical slope); none where the potential is not
/// known or the cell is all river — the rule [`Field::bare_cell`] reads when one soil decides.
fn fine_bare(rank: &Rank, c: usize) -> f64 {
    let p = rank.potential[c];
    if p.is_nan() || p >= f32::MIN_POSITIVE {
        0.0
    } else {
        f64::from(rank.hill[c]).clamp(0.0, 1.0)
    }
}

/// ★ THE FOUR BUCKETS ROUND A PLACE'S AIR AND WATER (B359): the air in 0.25 K buckets, the water in 5 % of its logarithm, each
/// bucket's law at its centre; the place blends the four centres round it bilinearly (the law continuous; one bucket's value
/// alone stepped the plants by height and water).
fn buckets(t_k: f64, water: f64) -> [((i64, i64), f64); 4] {
    let (ft, fw) = (t_k * 4.0, water.fmax(1.0).ln_g() * 20.0);
    let (t0, w0) = (ft.floor(), fw.floor());
    let (a, b) = (ft - t0, fw - w0);
    let (t0, w0) = (t0 as i64, w0 as i64);
    [
        ((t0, w0), (1.0 - a) * (1.0 - b)),
        ((t0 + 1, w0), a * (1.0 - b)),
        ((t0, w0 + 1), (1.0 - a) * b),
        ((t0 + 1, w0 + 1), a * b),
    ]
}

/// The grasses' whole root depth's capacity, mm ([`eco::GRASS_ROOT_M`]).
fn grass_cap_mm() -> f64 {
    eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64()
}

/// ★ A PLACE'S TOPSOIL BUCKET (ruling B379; [`Field::walter_bucket`]'s, 2 mm): its capacity — the grasses' whole root depth where
/// none is held — held to that depth.
fn cap_bucket(cap: Option<f64>) -> i64 {
    let grass = grass_cap_mm();
    (cap.unwrap_or(grass).clamp(0.0, grass) / 2.0).round() as i64
}

/// A 16 m cell's ground ([`Field::cell_ground`]'s) on its tile's run-on and capacity planes read once (`at` its index in them):
/// its height (m), its run-on cells, its topsoil's capacity (mm; `None` where its soil's window is not whole) and its dry share.
fn tile_cell_ground(
    book: &FineBook,
    face: Face,
    (gx, gy): (i64, i64),
    at: usize,
    (runon, capacity): (&[f32], Option<&[f32]>),
) -> Option<(f64, f64, Option<f64>, f64)> {
    let z = f64::from(book.sample0(face, gx, gy)?) / 4.0;
    let upslope = f64::from(*runon.get(at)?).fmax(1.0);
    let cap = capacity
        .and_then(|p| p.get(at))
        .and_then(|c| c.is_finite().then(|| f64::from(*c)));
    let full = f64::from(crate::fine::tile::WET_FULL);
    let dry = 1.0
        - book
            .wet0(face, gx, gy)
            .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0));
    Some((z, upslope, cap, dry))
}

/// A place's water a year, mm: its node's rain and the run-on of its upslope area `upslope` (in its own cells; each upslope
/// cell's runoff by the game's Turc–Pike law).
fn point_water(input: &NodeIn, upslope: f64) -> f64 {
    input.rain + input.runoff * (upslope - 1.0).fmax(0.0)
}

/// ★ THE CASCADE'S AIR KEY (ruling B379): the frozen seasons as a mask (season `s` the bit `s`), the air's bucket `tq` aside —
/// or, past 64 seasons, the bucket itself (a mask cannot hold them; the key then as fine as the air's).
fn frozen_key(frozen: &[bool], tq: i64) -> (u64, i64) {
    if frozen.len() > 64 {
        return (u64::MAX, tq);
    }
    let mask = frozen
        .iter()
        .enumerate()
        .fold(0u64, |m, (s, f)| m | (u64::from(*f) << s));
    (mask, i64::MIN)
}

impl LawField<'_> {
    /// A node's land inputs (`None` for a row not held, or a water node with no land beside it). ★ A WATER NODE'S LAND (B303, the
    /// pink 8 km blocks from orbit: a lake or sea node's row refused every plant, yet the finer levels draw most of such a node as
    /// land — its shore — so whole node squares stood as bare soil): its land neighbours' mean rain and demand, the air its own
    /// place's; where the finer levels draw water, the water covers the plants.
    fn node_in(&self, node: u32) -> Option<NodeIn> {
        let tiles = self.rows;
        let row = crate::substance::Rows::row(tiles, node)?;
        let land = |r: crate::artifact::Row| {
            !(crate::substance::is_sea(r) || crate::substance::is_lake(r))
        };
        let water = |r: crate::artifact::Row| {
            let rain = crate::substance::rain_mm_yr(r).to_f64();
            (
                rain,
                crate::substance::pet_ratio(r).map_or(0.0, |x| x.to_f64() * rain),
            )
        };
        let (rain, pet) = if land(row) {
            water(row)
        } else {
            let (mut rain, mut pet, mut n) = (0.0, 0.0, 0.0);
            for m in self.lattice.neighbours(node) {
                if let Some(r) = crate::substance::Rows::row(tiles, m).filter(|r| land(*r)) {
                    let (a, b) = water(r);
                    rain += a;
                    pet += b;
                    n += 1.0;
                }
            }
            if n == 0.0 {
                return None;
            }
            (rain / n, pet / n)
        };
        let place = Place::at(
            &self.laws.cover,
            &self.laws.wet,
            &self.laws.air,
            self.dir(node),
        )?;
        let runoff = crate::climate::runoff_mm_yr(Gf::from_f64(rain), Gf::from_f64(pet)).to_f64();
        Some(NodeIn {
            place,
            rain,
            pet,
            runoff,
        })
    }

    /// A node's input (kept) and its datum air, K.
    fn node_input(&mut self, n: u32) -> Option<(Arc<NodeIn>, f64)> {
        let input = match self.nodes_in.get(&n) {
            Some(v) => v.clone(),
            None => {
                let v = self.node_in(n).map(Arc::new);
                self.nodes_in.insert(n, v.clone());
                v
            }
        }?;
        let (sea_air, _) = self.node_air(n)?;
        Some((input, sea_air))
    }

    /// The share of the years whose air at `t_k` lets a tree stand at node `node`'s place (any of BIOME1's tree types passing
    /// its temperature limits — its water aside — over the years' spread of the air, Huybers & Curry's σ, nine strata).
    fn cold_share(&mut self, node: u32, place: &Place, t_k: f64) -> f64 {
        // (The air in 0.25 K buckets, the law at the bucket's centre: B297's cost, one value a place.)
        let tq = (t_k * 4.0).round() as i64;
        let t_k = tq as f64 / 4.0;
        let key = (node, tq);
        if let Some(v) = self.colds.get(&key) {
            return *v;
        }
        let sigma = eco::annual_sigma_k(place.a1_k).to_f64();
        let year_days = self.laws.year_days;
        let passes = |z: f64| {
            plant_climate(Gf::from_f64(t_k + sigma * z), &place.anomaly_k, year_days).is_some_and(
                |c| {
                    let kept = kept_types(&c, Gf::ONE).1;
                    (0..eco::ROOT_RETURN_BY_TYPE.len())
                        .any(|k| kept & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k].is_some())
                },
            )
        };
        // ★ THE YEARS' SHARE EXACT (B359): the nine strata bracket where the air's spread crosses the trees' limits, each
        // crossing found by halving, and the normal law's mass on the passing side summed — the share continuous in the air (the
        // strata's count stepped it by ninths: the treeline drawn in terraces, the gullies' lobes).
        let strata = 9;
        let zs: Vec<f64> = (0..strata)
            .map(|j| eco::normal_quantile(Gf::from_f64((j as f64 + 0.5) / strata as f64)).to_f64())
            .collect();
        let states: Vec<bool> = zs.iter().map(|&z| passes(z)).collect();
        let cdf = |z: f64| eco::normal_cdf(Gf::from_f64(z)).to_f64();
        let (mut v, mut from, mut state) = (0.0, 0.0, states[0]);
        for j in 0..strata - 1 {
            if states[j] == states[j + 1] {
                continue;
            }
            let (mut lo, mut hi) = (zs[j], zs[j + 1]);
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if passes(mid) == states[j] {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let at = cdf(0.5 * (lo + hi));
            if state {
                v += at - from;
            }
            from = at;
            state = states[j + 1];
        }
        if state {
            v += 1.0 - from;
        }
        self.colds.insert(key, v);
        v
    }

    /// The node's deepest root zone of the tree kinds its air at `t_k` allows, mm (B294; [`eco::root_zone_mm`] at each kind's
    /// return period), kept by node.
    fn root_zone(&mut self, node: u32, input: &NodeIn, t_k: f64) -> f64 {
        if let Some(r) = self.roots.get(&node) {
            return *r;
        }
        let g = Gf::from_f64;
        let kept = plant_climate(g(t_k), &input.place.anomaly_k, self.laws.year_days)
            .map_or(0, |c| kept_types(&c, Gf::ONE).1);
        let mut s_r = 0.0f64;
        for k in 0..eco::ROOT_RETURN_BY_TYPE.len() {
            if let Some(l) = eco::ROOT_RETURN_BY_TYPE[k].filter(|_| kept & (1 << k) != 0) {
                s_r = s_r.fmax(
                    eco::root_zone_mm(
                        g(input.rain),
                        g(input.pet),
                        (&input.place.rain_share, &input.place.pet_share),
                        g(l),
                    )
                    .to_f64(),
                );
            }
        }
        self.roots.insert(node, s_r);
        s_r
    }

    /// ★ WALTER'S SPLIT AT A PLACE (B294; the two-layer study §3): node `node`'s climate at the place's air `t_k`, its topsoil
    /// `w1` mm and its water `water` mm a year (rain and run-on) — Cai's green and its limits under that water, the cascade's
    /// deep share over the node's root zone, the trees' share — returns the trees' canopy (times the years its air allows a
    /// tree), the open ground's green between the crowns, ★ the woody share before the years' (B319: past the treeline the
    /// shrubs' — the canopy law continues) and the share of the years the air lets a tree stand.
    /// Cai's green with its two limits at a node's place, at the air `t_k` under `water` mm a year (`(G, W, L)`,
    /// [`eco::green_parts_at`]) — kept by the bucket (0.25 K, 5 % of the water in its logarithm), the law at its centre.
    fn green_parts(&mut self, node: u32, input: &NodeIn, t_k: f64, water: f64) -> (Gf, Gf, Gf) {
        // ★ BETWEEN THE BUCKETS (B359): the four buckets' centres round the air and the water, blended — the law continuous in
        // height and water (a bucket's value alone stepped the forest every 0.25 K, ~38 m of height: the gullies' lobes).
        let mut out = [0.0; 3];
        for ((tq, wq), w) in buckets(t_k, water) {
            let v = self.green_bucket(node, input, tq, wq);
            for (o, x) in out.iter_mut().zip([v.0, v.1, v.2]) {
                *o += w * x.to_f64();
            }
        }
        (
            Gf::from_f64(out[0]),
            Gf::from_f64(out[1]),
            Gf::from_f64(out[2]),
        )
    }

    /// Cai's green and its limits at the bucket `(tq, wq)`'s centre (the air `tq/4` K, the water `e^(wq/20)` mm), kept.
    fn green_bucket(&mut self, node: u32, input: &NodeIn, tq: i64, wq: i64) -> (Gf, Gf, Gf) {
        let (t_k, water) = (tq as f64 / 4.0, (wq as f64 / 20.0).exp_g());
        if let Some(v) = self.greens.get(&(node, tq, wq)) {
            return *v;
        }
        let g = Gf::from_f64;
        let height = self.laws.air.height_of_k(input.place.sea_air_k, g(t_k));
        let v = eco::green_parts_at(&self.laws.cover, &input.place, g(t_k), g(water), height);
        self.greens.insert((node, tq, wq), v);
        v
    }

    fn walter(
        &mut self,
        node: u32,
        input: &NodeIn,
        t_k: f64,
        (w1, water): (f64, f64),
        below: Option<f64>,
    ) -> (f64, f64, f64, f64) {
        // ★ BETWEEN THE BUCKETS (B359): the four buckets' centres round the air and the water, blended (see `green_parts`).
        let mut out = [0.0; 4];
        for ((tq, wq), w) in buckets(t_k, water) {
            let v = self.walter_bucket(node, input, (tq, wq), w1, below);
            for (o, x) in out.iter_mut().zip(v) {
                *o += w * x;
            }
        }
        (out[0], out[1], out[2], out[3])
    }

    /// Walter's split at the bucket `(tq, wq)`'s centre (the air `tq/4` K, the water `e^(wq/20)` mm), the topsoil `w1` mm.
    fn walter_bucket(
        &mut self,
        node: u32,
        input: &NodeIn,
        (tq, wq): (i64, i64),
        w1: f64,
        below: Option<f64>,
    ) -> [f64; 4] {
        let g = Gf::from_f64;
        // Each cache's key a bucket, its value the law AT THE BUCKET'S CENTRE (the air 0.25 K, the water 5 % in its
        // logarithm, the topsoil 2 mm).
        let (green, wl, ll) = self.green_bucket(node, input, tq, wq);
        let (t_k, water) = (tq as f64 / 4.0, (wq as f64 / 20.0).exp_g());
        let w1q = (w1 / 2.0).round() as i64;
        let w1 = w1q as f64 * 2.0;
        let cold = self.cold_share(node, &input.place, t_k);
        let s_r = self.root_zone(node, input, t_k);
        // (The bench's store below the grasses' roots, 2 mm buckets as the topsoil's; −1 none.)
        let bq = below.map_or(-1, |b| (b / 2.0).round() as i64);
        let deep = (s_r - w1)
            .fmax(0.0)
            .fmin(below.map_or(f64::INFINITY, |_| bq as f64 * 2.0));
        // ★ THE CASCADE KEYED BY ITS FROZEN SEASONS (ruling B379's exact half): the deep share reads the air only through which
        // seasons stand frozen, so the seasons' mask keys it in place of the air's bucket — the same value, the law run once a
        // mask (MEASURED: the plane's cost was the cascade run again at every 0.25 K of a mountain tile's air).
        let frozen: Vec<bool> = input
            .place
            .anomaly_k
            .iter()
            .map(|a| g(t_k) + *a <= g(273.15))
            .collect();
        let key = (node, w1q, wq, frozen_key(&frozen, tq), bq);
        let phi = match self.phis.get(&key) {
            Some(v) => *v,
            None => {
                let rain: Vec<Gf> = input
                    .place
                    .rain_share
                    .iter()
                    .map(|r| *r * g(water))
                    .collect();
                let demand: Vec<Gf> = input
                    .place
                    .pet_share
                    .iter()
                    .map(|r| *r * g(input.pet))
                    .collect();
                let v = eco::deep_share(&rain, &demand, &frozen, (g(w1), g(deep))).to_f64();
                self.phis.insert(key, v);
                v
            }
        };
        let gr = green.to_f64().clamp(0.0, 1.0);
        let woody = (eco::tree_share(green, (wl, ll), g(phi)).to_f64() * gr).clamp(0.0, 0.999);
        let c_t = (woody * cold).clamp(0.0, 0.999);
        let g_open = ((gr - c_t) / (1.0 - c_t)).clamp(0.0, 1.0);
        [c_t, g_open, woody, cold]
    }

    /// The canopy law's parts on a place's ground `(z, upslope, cap, dry)` ([`Field::point_ground`]) under its nodes.
    pub fn parts_on(
        &mut self,
        (z, upslope, cap, dry): (f64, f64, Option<f64>, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, f64, f64, f64)> {
        let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
        let w1 = cap.unwrap_or(grass_cap).clamp(0.0, grass_cap);
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let (mut trees, mut open, mut herbs, mut grass, mut weight) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            let (c_t, g_open, woody, _) = self.walter(n, &input, t, (w1, water), None);
            trees += w * c_t;
            open += w * g_open;
            // ★ The herbs' floor (B324): under the woody layer — the trees, and past the treeline the shrubs where their law
            // stands them (the woody share whole) — by the light it passes; without the bench's law the open green between the
            // crowns (today's: no herb under them).
            // ★ …and the grass's part of them by its own floor light (B324's split): the shade herbs (the ferns) the rest.
            let shade = if self.shrub_law(n, &input, t).is_some() {
                woody
            } else {
                c_t
            };
            let h = self.herb(n, &input, t, water, shade);
            let gr = eco::grass_of_herbs(Gf::from_f64(h), Gf::from_f64(shade)).to_f64();
            herbs += w * h;
            grass += w * gr;
            weight += w;
        }
        (weight > 0.0).then(|| {
            (
                dry * trees / weight,
                dry * open / weight,
                dry * herbs / weight,
                dry * grass / weight,
            )
        })
    }

    /// The shrubs' share, the wet mark and the shrubs' height on a place's ground `(z, upslope, cap, dry)` under its nodes.
    pub fn shrub_on(
        &mut self,
        (z, upslope, cap, dry): (f64, f64, Option<f64>, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, bool, f64)> {
        let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
        let w1 = cap.unwrap_or(grass_cap).clamp(0.0, grass_cap);
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let (mut shrubs, mut wet, mut weight, mut height, mut held) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            if let Some((_, h)) = self.shrub_law(n, &input, t) {
                let (_, _, woody, cold) = self.walter(n, &input, t, (w1, water), None);
                shrubs += w * woody * (1.0 - cold);
                height += w * h.to_f64();
                held += w;
            }
            if water >= input.pet {
                wet += w;
            }
            weight += w;
        }
        (weight > 0.0).then(|| {
            (
                dry * shrubs / weight,
                wet >= 0.5 * weight,
                if held > 0.0 { height / held } else { 0.0 },
            )
        })
    }

    /// The shrub law at a node's climate at the air `t_k` (kept by node and 0.25 K): BIOME4's shrub tundra and the shrubs'
    /// height (CAVM's under the snow; [`crate::substance::shrub`]), with the plants' climate; `None` where no shrub
    /// tundra stands.
    fn shrub_law(&mut self, node: u32, input: &NodeIn, t_k: f64) -> Option<(PlantClimate, Gf)> {
        use crate::substance::shrub;
        let key = (node, (t_k * 4.0).round() as i64);
        if let Some(v) = self.shrub_laws.get(&key) {
            return *v;
        }
        let t = Gf::from_f64(key.1 as f64 / 4.0);
        let v = (|| {
            let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
            let cold = self.cold_share(node, &input.place, t.to_f64());
            let got = shrub::shrubs_of(
                &climate,
                (t, &input.place.anomaly_k),
                (Gf::from_f64(input.rain), &input.place.rain_share),
                self.laws.year_days,
                Gf::from_f64(cold),
            );
            // (A bench's reading, `VD_DEBUG_SHRUB`: the first reads' parts.)
            if std::env::var("VD_DEBUG_SHRUB").is_ok() {
                static SEEN: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                    eprintln!(
                        "SHRUB node {node} t_c {:.1} gdd0 {:.0} gdd5 {:.0} tw {:.1} tc {:.1} freezes {} snow_mm {:.0} cold {cold:.2} got {:?}",
                        t.to_f64() - 273.15,
                        climate.gdd0.to_f64(),
                        climate.gdd5.to_f64(),
                        climate.tw_c.to_f64(),
                        climate.tc_c.to_f64(),
                        shrub::freezes(t, &input.place.anomaly_k),
                        shrub::snowpack_mm(
                            t,
                            &input.place.anomaly_k,
                            (Gf::from_f64(input.rain), &input.place.rain_share)
                        )
                        .to_f64(),
                        got.map(|(f, h)| (f, h.to_f64()))
                    );
                }
            }
            // (The meshes stand the low and tall shrubs; the dwarf and prostrate forms wait for their own.)
            let (form, height) = got?;
            (form == shrub::ShrubForm::Shrub).then_some((climate, height))
        })();
        self.shrub_laws.insert(key, v);
        v
    }

    /// ★ A NODE'S SHRUB STAND (B319; [`crate::forest::shrub_stand`]): its ALPINE BELT — the law read up the node's relief
    /// from its row's air, in [`SHRUB_BELT_STEP_M`] steps to [`SHRUB_BELT_REACH_M`] over it, at the first air where BIOME4's rule
    /// names the shrub tundra and the woody share past the years a tree stands is held (a forest node's summits keep their
    /// shrubs) — its cover that share, its shrubs' height the shrub law's, the evergreen kind; each placed shrub's own point then
    /// sets its share, height and kind ([`Field::shrub_at`]). Kept by node.
    pub fn shrub_stand(&mut self, node: u32) -> Option<crate::forest::Stand> {
        if let Some(s) = self.shrub_stands.get(&node) {
            return *s;
        }
        let made = (|| {
            let (input, sea_air) = self.node_input(node)?;
            let (_, z) = self.node_air(node)?;
            let lapse = self.laws.air.lapse_k_m.to_f64();
            let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
            (0..=(SHRUB_BELT_REACH_M / SHRUB_BELT_STEP_M) as i64).find_map(|k| {
                let t = sea_air - lapse * (z + k as f64 * SHRUB_BELT_STEP_M);
                let (climate, height) = self.shrub_law(node, &input, t)?;
                let (_, _, woody, cold) =
                    self.walter(node, &input, t, (grass_cap, input.rain), None);
                crate::forest::shrub_stand(
                    Gf::from_f64(woody * (1.0 - cold)),
                    height,
                    &climate,
                    Gf::ZERO,
                )
            })
        })();
        self.shrub_stands.insert(node, made);
        made
    }

    /// ★ A NODE'S STAND BY THE WATER (B293): every tree kind whose TEMPERATURE limits the node's own air passes (BIOME1 decides
    /// the ground's form and the kinds, never whether a tree stands — the canopy study §4 B: in a grass-dominated biome the
    /// trees stand at the cover the water allows), the stand law ([`crate::forest::stand`]) on the node's green share,
    /// those kinds, the largest α their own root zones give ([`eco::root_zone_mm`] at their return periods: the mix's drought
    /// rank) and its year's `P − PET`; `None` where the air lets no tree stand. MEASURED before: the root zone's α as a gate
    /// left 94 % of the nodes round a treeline with no stand and the forest ended along the node grid.
    pub fn water_stand(&mut self, node: u32) -> Option<crate::forest::Stand> {
        if let Some(s) = self.stands.get(&node) {
            return *s;
        }
        let made = (|| {
            let input = self.node_in(node)?;
            let row = crate::substance::Rows::row(self.rows, node)?;
            let (sea_air, z) = self.node_air(node)?;
            let t = Gf::from_f64(sea_air - self.laws.air.lapse_k_m.to_f64() * z);
            let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
            let g = Gf::from_f64;
            let rain: Vec<Gf> = input
                .place
                .rain_share
                .iter()
                .map(|r| *r * g(input.rain))
                .collect();
            let demand: Vec<Gf> = input
                .place
                .pet_share
                .iter()
                .map(|r| *r * g(input.pet))
                .collect();
            let frozen: Vec<bool> = input
                .place
                .anomaly_k
                .iter()
                .map(|a| t + *a <= g(273.15))
                .collect();
            // The kinds the air allows (BIOME1 at no want of water), the trees among them.
            let air_kept = kept_types(&climate, Gf::ONE).1;
            let trees: u16 = (0..eco::ROOT_RETURN_BY_TYPE.len())
                .filter(|&k| air_kept & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k].is_some())
                .fold(0, |b, k| b | (1 << k));
            if trees == 0 {
                return None;
            }
            let mut alpha = Gf::ZERO;
            for l in [
                eco::ROOT_RETURN_SUMMERGREEN_YR,
                eco::ROOT_RETURN_NEEDLELEAF_YR,
                eco::ROOT_RETURN_EVERGREEN_BROADLEAF_YR,
            ] {
                let cap = eco::root_zone_mm(
                    g(input.rain),
                    g(input.pet),
                    (&input.place.rain_share, &input.place.pet_share),
                    g(l),
                );
                let a = eco::bucket_alpha(&rain, &demand, &frozen, cap);
                if (0..eco::ROOT_RETURN_BY_TYPE.len())
                    .any(|k| trees & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k] == Some(l))
                {
                    alpha = alpha.greater(a);
                }
            }
            // The stand's cover: the node's own tree canopy by Walter's split (its row's air, rain and the grass's full root
            // depth); the points re-tile it at their own share.
            let grass_cap = eco::capacity_mm(g(eco::GRASS_ROOT_M)).to_f64();
            let (c_t, _, _, _) =
                self.walter(node, &input, t.to_f64(), (grass_cap, input.rain), None);
            let dir = self.dir(node);
            crate::forest::stand(
                g(c_t.fmax(1.0e-3)),
                (&climate, trees),
                alpha,
                (
                    crate::forest::p_minus_pet_mm(row)?,
                    crate::forest::growing_par_mj(&self.laws.cover, dir, row),
                ),
            )
        })();
        self.stands.insert(node, made);
        made
    }

    /// ★ THE CANOPY PLANE'S CELLS (ruling B379): each 16 m cell of the tile `(tx, ty)` on `face` — its ground, its four nodes and
    /// the canopy law's parts on them by `law` (the law at the cell, or each node's [`LawTable`]), the shrubs, the wet marks and
    /// the bare rock as [`CanopyPlane`] holds them — and, into `fold` (8 × 8 blocks, when it holds them), each block's trees'
    /// canopy before the rock.
    fn plane_cells(
        &mut self,
        book: &FineBook,
        face: Face,
        (tx, ty): (i32, i32),
    ) -> Vec<Option<[f64; PLANE_PARTS]>>{
        let side = book.side();
        let n = i64::from(book.edge_cells());
        let rung = book.level().rung();
        let to_16 = f64::from(1u32 << (2 * u32::from(rung.saturating_sub(crate::fine::level::FineLevel::L2.rung()))));
        // ★ ONE SOIL (B362): the tile's cells' bare rock by its own steady-soil law ([`Rank`]), the crowns on what it leaves.
        let slide = true;
        let soil_rank = if false || slide {
            self.rank(book, face, tx, ty)
        } else {
            None
        };
        // (The tile's own run-on and capacity planes, read once: every cell is the tile's own.)
        let runon = self.runon_plane(book, face, tx, ty);
        let capacity = self.plane(book, face, tx, ty);
        let lattice = self.lattice;
        let at_cell = |x: i64, y: i64| -> Option<(CellGround, [(f64, u32); 4])> {
            let (gx, gy) = (
                i64::from(tx) * side as i64 + x,
                i64::from(ty) * side as i64 + y,
            );
            if gx >= n || gy >= n {
                return None;
            }
            let (z, upslope, cap, dry) = tile_cell_ground(
                book,
                face,
                (gx, gy),
                (y as usize) * side + x as usize,
                (
                    runon.as_deref().map(Vec::as_slice)?,
                    capacity.as_deref().map(Vec::as_slice),
                ),
            )?;
            // ★ The upslope area in 16 m cells, the law's own (ruling B371: a 128 m cell holds 64; ruling B399's 128 m planes).
            let ground = (z, upslope * to_16, cap, dry);
            let nodes = crate::forest::nodes_around(lattice, face, rung, (gx as i32, gy as i32))
                .map(|(nd, w)| (w.to_f64(), nd));
            Some((ground, nodes))
        };
        // ★ (A bench's, ruling B414) a coarse level's sub-cell law: each cell's rows ([`subcell_rows`]) on its capacity, its steady
        // hillslope soil's (the rate over the basement's erodibility, the river's share at the gathered depth) and the gathered.
        let sub = (to_16 > 1.0).then(|| self.subcell.clone());
        let gathered_m = eco::gathered_depth_m(self.laws.age);
        let gathered_cap = eco::capacity_mm(gathered_m).to_f64();
        let hill_share: Option<Vec<f64>> = sub.as_ref().and_then(|_| {
            crate::soil::tile_ground(book, TileKey { face, tx, ty }).map(|g| {
                g.iter()
                    .map(|g| g.map_or(1.0, |g| f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE)))
                    .collect()
            })
        });
        let basement = f64::from(crate::strata::Province::CrystallineBasement.erodibility_q8()) / 256.0;
        // ★ Each cell's ground's slope (ruling B419: with its area it says how the 16 m cells under it share its water).
        let ground_m = i64::from(vd_seed::ladder::cell_m(rung));
        let slopes: Vec<f32> = if sub.is_some() {
            let (x0, y0) = (i64::from(tx) * side as i64, i64::from(ty) * side as i64);
            (0..side as i64)
                .flat_map(|y| (0..side as i64).map(move |x| (x0 + x, y0 + y)))
                .map(|at| super::sub_areas::ground_at(book, face, 0, at).slope as f32)
                .collect()
        } else {
            Vec::new()
        };
        let rows_of =
            |c_ix: usize, (_, outlet, cap, _): CellGround| -> Vec<(f64, f64, Option<f64>)> {
            let Some((law, inputs)) = sub.as_ref() else {
                return vec![(1.0, outlet, cap)];
            };
            let input = inputs.as_ref().and_then(|i| i.get(c_ix).copied().flatten());
            let hill_cap = input.map(|[rate, _, _]| {
                let e = rate / basement;
                let depth = if e > 0.0 {
                    (crate::soil::SOIL_H0_M * (crate::soil::SOIL_P0_M_YR / e).ln_g()).fmax(0.0)
                } else {
                    gathered_m.to_f64()
                }
                .fmin(gathered_m.to_f64());
                let own = eco::capacity_mm(Gf::from_f64(depth)).to_f64();
                let hill = hill_share.as_ref().and_then(|h| h.get(c_ix).copied()).unwrap_or(1.0);
                hill * own + (1.0 - hill) * gathered_cap
            });
                let slope = f64::from(slopes[c_ix]);
                subcell_rows(
                    *law,
                    (outlet, to_16.sqrt()),
                    CoarseGround::own(slope, ground_m),
                    (cap, hill_cap, gathered_cap),
                    input,
                )
        };
        // ★ THE LAW TABULATED (ruling B379): each node's reach over the tile's cells first, then its table.
        let mut reach = CellReach::default();
        for y in 0..side as i64 {
            for x in 0..side as i64 {
                let Some((ground, nodes)) = at_cell(x, y) else {
                    continue;
                };
                let (z, upslope, _, _) = ground;
                // (A coarse cell's sub-cell rows each read their own water: every row's in the reach.)
                if sub.is_some() {
                    let rows = rows_of((y as usize) * side + x as usize, ground);
                    self.reach_cell(&mut reach, z, rows.iter().map(|r| r.1), &nodes);
                } else {
                    self.reach_cell(&mut reach, z, core::iter::once(upslope), &nodes);
                }
            }
        }
        let mut tables = reach.tables();
        let mut cells = Vec::with_capacity(side * side);
        for y in 0..side as i64 {
            for x in 0..side as i64 {
                let Some((ground, nodes)) = at_cell(x, y) else {
                    cells.push(None);
                    continue;
                };
                let got = if sub.is_some() {
                    let rows = rows_of((y as usize) * side + x as usize, ground);
                    self.rows_parts(&mut tables, ground, &rows, &nodes)
                } else {
                    self.table_parts(&mut tables, ground, &nodes)
                };
                let Some(((c, o, h, g), (sh, wet, sh_h))) = got else {
                    cells.push(None);
                    continue;
                };
                let wet = if wet { 1.0 } else { 0.0 };
                let c_ix = (y as usize) * side + x as usize;
                let bare = match soil_rank.as_deref() {
                    // ★ (B375's bench: the nodes' landslides' shares placed over the cells by the soil's potential — each node's
                    // threshold its share's, blended by the nodes' weights as `bare_cell` does; the crowns on what it leaves.)
                    Some(r) if slide => {
                        let (pot, hill) = (r.potential[c_ix], f64::from(r.hill[c_ix]));
                        if pot.is_nan() {
                            0.0
                        } else {
                            let (mut sum, mut tot) = (0.0, 0.0);
                            for &(w, nd) in &nodes {
                                let e = self.landslide_e(nd);
                                sum += w * self.node_rock(book, nd, e, pot).map_or(e, |s| s * hill);
                                tot += w;
                            }
                            (sum / tot.fmax(1.0e-12)).clamp(0.0, 1.0)
                        }
                    }
                    Some(r) => fine_bare(r, c_ix),
                    None => 0.0,
                };
                // (The crowns on the soil the rock leaves — at the finest level a cell's own soil's share, the product.)
                let left = if to_16 > 1.0 { on_soil(c + sh, bare) } else { 1.0 - bare };
                let (c, sh) = (c * left, sh * left);
                cells.push(Some([
                    c,
                    o,
                    h,
                    g,
                    sh,
                    sh * sh_h,
                    wet,
                    // ★ The shrubs' wet mark only where a shrub share is drawn (its byte one or more, B388: a decision on the
                    // drawn integer, never on a float's last bits at nought).
                    if (sh * 255.0).round() >= 1.0 {
                        wet
                    } else {
                        0.0
                    },
                    bare,
                ]));
            }
        }
        cells
    }

    /// ★ WHAT ONE CELL READS OF ITS NODES (ruling B379), added to `reach`: the cell `z` m over the sea, its upslope `areas` (16 m
    /// cells) and its `nodes`.
    fn reach_cell(
        &mut self,
        reach: &mut CellReach,
        z: f64,
        areas: impl Iterator<Item = f64> + Clone,
        nodes: &[(f64, u32)],
    ) {
        let lapse = self.laws.air.lapse_k_m.to_f64();
        for &(w, nd) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(nd) else {
                continue;
            };
            let t = sea_air - lapse * z;
            if !reach.0.contains_key(&nd) {
                // (The node's root zone is the law's at the first air it reads — its first cell's lower bucket, as the law at the
                // cells reads it first: the same values either way.)
                let _ = self.root_zone(nd, &input, (t * 4.0).floor() / 4.0);
            }
            let node = reach.0.entry(nd).or_default();
            for a in areas.clone() {
                let water = point_water(&input, a);
                node.add(
                    (t * 4.0).floor() as i64,
                    (water.fmax(1.0).ln_g() * 20.0).floor() as i64,
                );
            }
        }
    }

    /// ★ (A bench's, ruling B414) A COARSE CELL'S PARTS OVER ITS SUB-CELL ROWS ([`subcell_rows`]): [`LawField::table_parts`] at
    /// each row's area and capacity, weighted — the willows' wet mark where the rows' weighted share of it is half or more, the
    /// shrubs' height their share's weighted mean; `None` where no row answers.
    fn rows_parts(
        &mut self,
        tables: &mut LawTables,
        (z, _, _, dry): CellGround,
        rows: &[(f64, f64, Option<f64>)],
        nodes: &[(f64, u32)],
    ) -> Option<CellParts> {
        let (mut p, mut s, mut tot) = ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0);
        for &(w, a, cap) in rows {
            let Some(((c, o, h, g), (sh, wet, sh_h))) = self.table_parts(tables, (z, a, cap, dry), nodes) else {
                continue;
            };
            p = (p.0 + w * c, p.1 + w * o, p.2 + w * h, p.3 + w * g);
            s = (s.0 + w * sh, s.1 + w * f64::from(u8::from(wet)), s.2 + w * sh * sh_h);
            tot += w;
        }
        (tot > 0.0).then(|| {
            (
                (p.0 / tot, p.1 / tot, p.2 / tot, p.3 / tot),
                (
                    s.0 / tot,
                    s.1 / tot >= 0.5,
                    if s.0 > 0.0 { s.2 / s.0 } else { 0.0 },
                ),
            )
        })
    }

    /// ★ A CELL'S PARTS FROM ITS NODES' TABLES (ruling B379): [`Field::parts_on`]'s and [`Field::shrub_on`]'s blends of the nodes,
    /// each node's law read from its [`LawTable`] (the law at the cell where a node has none), the shrubs' law by the air's
    /// nearest bucket as the law reads it, the wet mark the cell's own; `None` where no node answers.
    fn table_parts(
        &mut self,
        tables: &mut LawTables,
        (z, upslope, cap, dry): CellGround,
        nodes: &[(f64, u32)],
    ) -> Option<CellParts> {
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let q = cap_bucket(cap);
        let (mut trees, mut open, mut herbs, mut grass, mut weight) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut shrubs, mut wet, mut height, mut held) = (0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            let reading = (t * 4.0, water.fmax(1.0).ln_g() * 20.0);
            let (v, shrub, light) = match tables.0.get_mut(&n).and_then(Option::as_mut) {
                Some(table) => {
                    let v = table_read(table, reading, q, &mut |tq, wq, cq| {
                        self.law_point(n, &input, (tq, wq), cq)
                    });
                    let row = usize::try_from((t * 4.0).round() as i64 - table.tq0).ok();
                    let shrub = match row.and_then(|r| table.shrub.get(r).copied().flatten()) {
                        Some(s) => s,
                        None => {
                            let s = self.shrub_law(n, &input, t).map(|(_, h)| h.to_f64());
                            if let Some(slot) = row.and_then(|r| table.shrub.get_mut(r)) {
                                *slot = Some(s);
                            }
                            s
                        }
                    };
                    (v, shrub, Some(&mut table.light))
                }
                None => (
                    None,
                    self.shrub_law(n, &input, t).map(|(_, h)| h.to_f64()),
                    None,
                ),
            };
            // (Off the table — never, by its reach — the law at the cell.)
            let v = match v {
                Some(v) => v,
                None => self.node_law(n, &input, (t, water), cap),
            };
            trees += w * v[L_TREES];
            open += w * v[L_OPEN];
            // ★ The herbs' floor under the woody layer's blended shade, as [`Field::parts_on`] reads it (B324).
            let shade = if shrub.is_some() {
                v[L_WOODY]
            } else {
                v[L_TREES]
            };
            let t_c = lpj_light(&input.place, Gf::from_f64(t), light);
            let h = eco::herb_floor(
                Gf::from_f64(v[L_WATER]),
                Gf::from_f64(shade.clamp(0.0, 0.999)),
                t_c,
            )
            .to_f64();
            let gr = eco::grass_of_herbs(Gf::from_f64(h), Gf::from_f64(shade)).to_f64();
            herbs += w * h;
            grass += w * gr;
            weight += w;
            if let Some(hgt) = shrub {
                shrubs += w * v[L_WOODY] * (1.0 - v[L_COLD]);
                height += w * hgt;
                held += w;
            }
            if water >= input.pet {
                wet += w;
            }
        }
        (weight > 0.0).then(|| {
            (
                (
                    dry * trees / weight,
                    dry * open / weight,
                    dry * herbs / weight,
                    dry * grass / weight,
                ),
                (
                    dry * shrubs / weight,
                    wet >= 0.5 * weight,
                    if held > 0.0 { height / held } else { 0.0 },
                ),
            )
        })
    }

    /// ★ ONE TABLE ENTRY (ruling B379): node `node`'s law at the air bucket `tq` (`tq/4` K), the water bucket `wq` (`e^(wq/20)`
    /// mm) and the topsoil's bucket `cq` (`2·cq` mm) — Walter's split there ([`Field::walter_bucket`]) and Cai's water and light
    /// limits ([`Field::green_bucket`]).
    fn law_point(
        &mut self,
        node: u32,
        input: &NodeIn,
        (tq, wq): (i64, i64),
        cq: i64,
    ) -> [f64; LAW_VALUES] {
        let [c_t, g_open, woody, cold] =
            self.walter_bucket(node, input, (tq, wq), cq as f64 * 2.0, None);
        let (_, wl, ll) = self.green_bucket(node, input, tq, wq);
        [c_t, g_open, woody, cold, wl.to_f64(), ll.to_f64()]
    }

    /// The table's values for one node at a place read by the law itself (`t` K, `water` mm a year, the topsoil `cap`): the
    /// fallback off a table, never reached by its reach.
    fn node_law(
        &mut self,
        node: u32,
        input: &NodeIn,
        (t, water): (f64, f64),
        cap: Option<f64>,
    ) -> [f64; LAW_VALUES] {
        let w1 = cap.unwrap_or(grass_cap_mm()).clamp(0.0, grass_cap_mm());
        let (c_t, g_open, woody, cold) = self.walter(node, input, t, (w1, water), None);
        let (_, wl, ll) = self.green_parts(node, input, t, water);
        [c_t, g_open, woody, cold, wl.to_f64(), ll.to_f64()]
    }
}

/// ★ A SPECIES' GROUP IN THE CROWNS' TABLE (moved from the client's `ecotone` for the far canopy's fold, B398 step 4: one code):
/// fir and spruce 0, pine 1, beech 2, the broad-leaved evergreens 3 (holm oak and the tropical trees); the shrubs (B319) with their
/// own leaves' group.
#[must_use]
pub fn species_group(species: crate::forest::Species) -> u8 {
    use crate::forest::Species;
    match species {
        Species::Spruce | Species::Fir => 0,
        // (★ B319: the dwarf pines with the pines, the summergreen willows with the beeches.)
        Species::Pine | Species::DwarfPine => 1,
        Species::Beech | Species::Willow => 2,
        Species::HolmOak | Species::TropicalEvergreen | Species::TropicalPioneer => 3,
    }
}

/// ★ A STAND'S TRUNK SPACE OVER ITS CROWNS' DEPTH (B302; moved from the client, B398 step 4): its top over its crown's diameter, less
/// one — the floor stands that many crown depths under the crowns. E.g. a 25 m beech with a 9 m crown: 1.8.
#[must_use]
pub fn trunk_space(stand: &crate::forest::Stand) -> f64 {
    (stand.top_m.to_f64() / stand.crown_m.to_f64().fmax(0.5) - 1.0).fmax(0.0)
}

/// ★ The canopy word's code of a shrub texel (B321): past the trees' four groups' codes (1–4) — the crowns' table's shrub kind.
pub const SHRUB_CODE: f64 = 5.0;
/// ★ The canopy word's code of a TALL shrubs' texel (B370): LPJ-GUESS's tall shrubs' 4 m² crowns.
pub const TALL_SHRUB_CODE: f64 = 6.0;

/// The canopy code of a shrub stand (moved from the client, B398 step 4): the tall shrubs' where its crowns are LPJ-GUESS's tall
/// ones, else the low shrubs'.
#[must_use]
pub fn shrub_code(stand: &crate::forest::Stand) -> f64 {
    shrub_code_of(stand.crown_m.to_f64())
}

/// The canopy code of shrubs whose crowns are `crown_m` across ([`shrub_code`]).
#[must_use]
pub fn shrub_code_of(crown_m: f64) -> f64 {
    let area = std::f64::consts::PI * (crown_m / 2.0) * (crown_m / 2.0);
    let mid = 0.5 * (crate::forest::LOW_SHRUB_CROWN_M2 + crate::forest::TALL_SHRUB_CROWN_M2);
    if area > mid {
        TALL_SHRUB_CODE
    } else {
        SHRUB_CODE
    }
}

/// ★ THE CANOPY LAW'S PARTS OVER A PLACE'S RUN-ON CLASSES (B398 step 4; the client's `Field::canopy_parts` and `shrub_of` on its
/// `Ground::Classes`, B377): the trees' canopy, the open green, the herbs, the grass, the shrubs (all before the bare rock), whether
/// the wet classes weigh half or more, and the shrubs' height — each class's law at its representative area, weighted by its share.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClassParts {
    pub trees: f64,
    pub open: f64,
    pub herbs: f64,
    pub grass: f64,
    pub shrubs: f64,
    pub wet: bool,
    pub shrub_h: f64,
}

/// ★ A NODE'S FACTS THE CANOPY'S WORDS READ (B398 step 4; the client's `Field::texel` reads them by node): its tree stand by the
/// water (the group's code — one more than [`species_group`] —, its stems a hectare, broad-leaved or not, its trunk space), its
/// shrubs' code where a shrub stand holds it, its open ground's life form and the grass's green seasons at its own air.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NodeCanopy {
    pub stand: Option<(u8, f64, bool, f64)>,
    pub shrub_code: Option<f64>,
    pub open_form: Option<usize>,
    pub seasons: Option<u32>,
}

impl LawField<'_> {
    /// The areas a place's classes are read at, by the sub-cell law ([`SubCell::Measured`]): each class a coarse cell's whole upslope
    /// area, `(share, area in 16 m cells)`, read over the areas of its 16 m cells, as the 128 m plane reads its cells.
    fn class_rows(&self, ground: CoarseGround, classes: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let law = self.subcell.0;
        classes
            .iter()
            .filter(|(w, _)| *w > 0.0)
            .flat_map(|&(w, a)| {
                subcell_rows(law, (a, crate::fine::runon::COARSE_BLOCK as f64), ground, (None, None, 0.0), None)
                    .into_iter()
                    .map(move |(q, aq, _)| (w * q, aq))
            })
            .filter(|(w, _)| *w > 0.0)
            .collect()
    }

    /// What [`LawField::law_parts`] reads of its nodes at a place, added to `reach`.
    pub fn reach_parts(
        &mut self,
        reach: &mut CellReach,
        z: f64,
        (ground, classes): (CoarseGround, &[(f64, f64)]),
        nodes: &[(f64, u32)],
    ) {
        let rows = self.class_rows(ground, classes);
        self.reach_cell(reach, z, rows.iter().map(|r| r.1), nodes);
    }

    /// ★ THE LAW OVER A PLACE'S RUN-ON CLASSES (B398 step 4): `classes` each `(share, area in 16 m cells)`, the place's height
    /// over the sea `z`, its dry share and the ground its areas are read on, under its nodes — [`ClassParts`]; `None` where a class's
    /// law does not answer (as the client's `parts_of` and `shrub_of`). The canopy law's own cover, before the bare rock: the reader lays
    /// each cell's rock itself (`crate::plants::far_words::tile_words`). `tables` the nodes' over the reader's places
    /// ([`LawField::reach_parts`]), or none: the same values.
    pub fn law_parts(
        &mut self,
        tables: &mut LawTables,
        (z, dry): (f64, f64),
        (ground, classes): (CoarseGround, &[(f64, f64)]),
        nodes: &[(f64, u32)],
    ) -> Option<ClassParts> {
        let mut p = ClassParts::default();
        let mut wet = 0.0;
        for (w, a) in self.class_rows(ground, classes) {
            let ((t, o, h, g), (s, is_wet, height)) =
                self.table_parts(tables, (z, a, None, dry), nodes)?;
            p.trees += w * t;
            p.open += w * o;
            p.herbs += w * h;
            p.grass += w * g;
            p.shrubs += w * s;
            wet += w * f64::from(u8::from(is_wet));
            p.shrub_h = height;
        }
        p.wet = wet >= 0.5;
        Some(p)
    }

    /// ★ A NODE'S OPEN GROUND'S FORM (B297; moved from the client's `Field::open_form`): BIOME1 at its row's air and today's α
    /// (`min(1, P/PET)`), a forest form's open ground read as grass; `None` for water or bare ground.
    pub fn open_form(&mut self, node: u32) -> Option<usize> {
        use crate::substance::LifeForm;
        let input = self.node_in(node)?;
        let (sea_air, z) = self.node_air(node)?;
        let t = Gf::from_f64(sea_air - self.laws.air.lapse_k_m.to_f64() * z);
        let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
        let alpha = if input.pet > 0.0 {
            (input.rain / input.pet).fmin(1.0)
        } else {
            1.0
        };
        match kept_types(&climate, Gf::from_f64(alpha)).0 {
            LifeForm::Bare => None,
            LifeForm::Broadleaf | LifeForm::Conifer => Some(LifeForm::Grass as usize),
            f => Some(f as usize),
        }
    }

    /// ★ THE GRASS'S GREEN SEASONS AT A NODE'S OWN AIR (B315; the client's `Field::grass_seasons` for one node at its row's
    /// height): bit `s` the record's season `s`.
    pub fn grass_mask(&mut self, node: u32) -> Option<u32> {
        let (input, sea_air) = self.node_input(node)?;
        let (_, z) = self.node_air(node)?;
        let t = sea_air - self.laws.air.lapse_k_m.to_f64() * z;
        let seasons = input.place.anomaly_k.len().max(1);
        Some(eco::grass_green_seasons(
            &input.place,
            Gf::from_f64((t * 4.0).round() / 4.0),
            (Gf::from_f64(input.rain), Gf::from_f64(input.pet)),
            eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)),
            self.laws.year_days / Gf::from_i64(seasons as i64),
        ))
    }

    /// ★ A NODE'S CANOPY FACTS ([`NodeCanopy`]).
    pub fn node_canopy(&mut self, node: u32) -> NodeCanopy {
        let stand = self.water_stand(node).map(|st| {
            (
                species_group(st.species) + 1,
                st.stems_ha.to_f64().fmax(1.0e-9),
                st.zone.broad_leaved(),
                trunk_space(&st),
            )
        });
        NodeCanopy {
            stand,
            shrub_code: self.shrub_stand(node).map(|s| shrub_code(&s)),
            open_form: self.open_form(node),
            seasons: self.grass_mask(node),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ The side rows: a cell draining only itself holds the rows 1..8 (the 16 m areas of a planar hillslope eight cells long);
    /// two cells' area moves every row by a side (9..16); the shares sum to one.
    #[test]
    fn a_coarse_cells_rows_are_its_hillslope_cells() {
        let own = side_rows(64.0);
        assert_eq!(own.map(|r| r.1), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(side_rows(128.0).map(|r| r.1), [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
        assert!((own.iter().map(|r| r.0).sum::<f64>() - 1.0).abs() < 1e-12);
        // Under one cell's own area (a partial cell) the rows stand as the own cell's.
        assert_eq!(side_rows(10.0), own);
    }

    /// Every variant's rows sum to one share, each within the cell's areas; the outlet reads one row; the network law's
    /// quantiles rise from one cell toward the outlet; a cell with no inputs reads the two-regime law as the rows.
    #[test]
    fn every_sub_cell_law_reads_shares_that_sum_to_one() {
        let caps = (Some(100.0), Some(80.0), 300.0);
        let (input, flat) = (Some([1.0e-6, 0.5, 0.4]), CoarseGround::own(0.0, 128));
        for law in [
            SubCell::Measured,
            SubCell::Outlet,
            SubCell::Network(0.43),
            SubCell::Rows,
            SubCell::RowsSoil,
            SubCell::TwoRegime(0.43),
        ] {
            for outlet in [1.0, 64.0, 640.0, 64_000.0] {
                let rows = subcell_rows(law, (outlet, 8.0), CoarseGround::own(0.1, 128), caps, input);
                let total: f64 = rows.iter().map(|r| r.0).sum();
                assert!((total - 1.0).abs() < 1e-9, "{law:?} {outlet}");
                assert!(rows.iter().all(|r| r.1 >= 1.0), "{law:?} {outlet}");
            }
        }
        assert_eq!(
            subcell_rows(SubCell::Outlet, (640.0, 8.0), flat, caps, None),
            vec![(1.0, 640.0, Some(100.0))]
        );
        assert!(
            subcell_rows(SubCell::RowsSoil, (64.0, 8.0), flat, caps, None)
                .iter()
                .all(|r| r.2 == Some(80.0))
        );
        assert_eq!(
            subcell_rows(SubCell::TwoRegime(0.5), (64.0, 8.0), flat, caps, None),
            subcell_rows(SubCell::RowsSoil, (64.0, 8.0), flat, caps, None)
        );
        // Another side ratio reads its own rows.
        assert_eq!(
            subcell_rows(SubCell::Rows, (16.0, 4.0), flat, caps, None).len(),
            4
        );
        let q = network_quantiles(0.43, (1.0, 1_000.0), 8);
        assert!(q.windows(2).all(|p| p[0] < p[1]) && q[0] >= 1.0 && q[7] <= 1_000.0);
        assert_eq!(network_quantiles(0.43, (5.0, 5.0), 3), vec![5.0; 3]);
    }

    /// ★ The channel head: where the creep at its critical slope already stands steeper than a very wet river, one cell; a dry
    /// place (no water) never within the bound; between, the crossing — nearer the divide the more water the river carries.
    #[test]
    fn the_channel_head_is_where_the_creep_meets_the_river() {
        assert_eq!(channel_head(1.0e-3, 1.0, 1.0e4), 1.0);
        assert!(channel_head(1.0e-6, 1.0, 0.0) >= 1.6e7);
        let a = channel_head(5.0e-5, 1.0, 0.1);
        assert!(a > 1.0 && a < 1.6e7, "{a}");
        assert!(channel_head(5.0e-5, 1.0, 1.0) < a);
    }
}
