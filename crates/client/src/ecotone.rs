//! ★ THE ECOTONES IN THE CLIENT'S DRAWING — A BENCH SWITCH (ruling B241's look; the study `docs/investigation/2026-11-11/
//! ecotone_sources.md` §10–§11). `VD_BENCH_ECOTONE=sharp|spread|spread-today-alpha` replaces each material texel's plants
//! (their share of the ground by life form, `crate::substance::texel_words_shore`) by the per-cell ecotone law's
//! (`vd_terrain::substance::ecotone`), read through THE CHEAP PATH: a table of expected shares per 8 km node over the air
//! and the soil's bucket, four nodes blended, read at samples of the finest ground the client holds. Client-only: no wire,
//! no store, no world change.
//!
//! ★ **THE DEFAULT IS OPTION (a)** (ruling B256, 2026-11-16: the cures the defaults once all are cured): unset, the mode is
//! [`Mode::Placed`] with [`soil_rock`] — each node's exposure placed on its 16 m cells by the steady soil law's rank, the soil
//! law's own bare cells with it, and no rock by the pixel's own slope (the blotch note's option (a); renders `chain21.sh`,
//! `chain23.sh`; at 10 and 30 km no pixel of the far views moved, `chain49.sh`). `VD_BENCH_ECOTONE=off` is the control (the
//! node's flat exposure and the shader's slope rock: the picture before, byte for byte), `VD_BENCH_SOIL_ROCK=0` the placed
//! exposure with the slope's rock.
//!
//! **THE THREE VARIANTS.** `sharp` — the law at each sample, no spread (the control (a)); `spread` — the years' spread
//! (Huybers & Curry's σ_T, Conrad's rain) with BIOME1's own α from the bucket at the sample's soil; `spread-today-alpha` —
//! the same spread with today's α (`min(1, P/PET)` of the node's row, the year's rain factor on `P`), so the forests keep
//! today's extent and only their edges move to the cells.
//!
//! **THE SAMPLES, BY RUNG** (each texel a square of `MATERIAL_STEP · 2^rung` metres; B227's fold is the samples' mean):
//! rungs 0–6 read the 16 m tiles (heights and the steady soil, `vd_terrain::soil::tile_ground`), 4–8 points a side; rungs
//! up to [`TABLE_TOP_RUNG`] read the 128 m tiles where the 16 m are not held or do not serve; past it, or with no fine tile
//! held, each node is read ONCE at its own row's height and soil (no fold: STATED, the bench's report names the heights).
//! A river's ground and a hollow take the gathered depth; a cell's capacity is its hillslope's and its river's by their
//! shares of it (one bucket a cell: a simplification of the bench's two).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::Gf;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::read::FineBook;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::soil::RIVER_WHOLE;
use vd_terrain::solve::SolveWords;
use vd_terrain::substance::ecotone::{self as eco, CellAir, PetLaw, Place};
use vd_terrain::substance::{
    CoverClimate, LIFE_FORMS, LifeForm, SubstanceWords, WetClimate, kept_types, plant_climate,
};

use crate::artifact_book::ArtifactCache;

/// The switch's variable.
const ECOTONE_ENV: &str = "VD_BENCH_ECOTONE";
/// The coarsest rung whose texels read the nodes' tables at samples of the fine ground (a texel of 1 km).
pub const TABLE_TOP_RUNG: u8 = 8;
/// The year's rain's strata (equal shares of probability).
const RAIN_STRATA: usize = 9;
/// The tables' capacity columns: nought, then a third of an octave from 1 mm.
const W_COLS: usize = 33;
/// The planes kept.
const KEPT_PLANES: usize = 64;

/// The variant drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Sharp,
    Spread,
    SpreadTodayAlpha,
    /// Today's plants (the nodes'), the bare rock by the fine cells' soil law alone: the soil switch's own control.
    SoilOnly,
    /// Today's classes — BIOME1 at each node's own row (its byte's height, today's α), no spread — read through this module
    /// so the floor switch can draw their forest floors: the per-node control of the floor's look.
    Node,
    /// ★ THE BLOTCHES' LAYOUT (DEFERRED's player-view defects (f), ruling B253; THE DEFAULT since B256): today's plants
    /// and each node's own bare-rock amount (its exposure, the node laws'), PLACED on its 16 m cells by the steady soil law's
    /// rank ([`Field::placed`]) in place of one flat share over the node.
    Placed,
}

/// The run's variant ([`ECOTONE_ENV`]).
#[must_use]
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var(ECOTONE_ENV).as_deref().map(str::trim) {
            Ok("sharp") => Mode::Sharp,
            Ok("spread") => Mode::Spread,
            Ok("spread-today-alpha") => Mode::SpreadTodayAlpha,
            Ok("soil") => Mode::SoilOnly,
            Ok("node") => Mode::Node,
            Ok("off") => Mode::Off,
            _ => Mode::Placed,
        },
    )
}

/// ★ THE SOIL'S OWN SWITCH (`VD_BENCH_ECOTONE_SOIL=1`, with a variant on): each texel's bare rock share is its fine cells'
/// by the steady soil law (`vd_terrain::soil`, B228's split) in place of its nodes' exposure, and its plants stand on the
/// soil-mantled cells alone — so a mountain node the node laws draw as whole rock shows the cover its soil cells carry.
#[must_use]
pub fn soil_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == Mode::SoilOnly
            || std::env::var("VD_BENCH_ECOTONE_SOIL").is_ok_and(|v| v.trim() == "1")
    })
}

/// ★ THE BLOTCHES' BENCH ([`Mode::Placed`]): the texel's bare rock is its nodes' amount placed by the soil law's rank.
#[must_use]
pub fn placing() -> bool {
    mode() == Mode::Placed
}

/// ★ THE SLOPE'S ROCK BY THE SOIL LAW (with [`Mode::Placed`]; the blotch note's option (a), THE DEFAULT since B256 —
/// `VD_BENCH_SOIL_ROCK=0` the control): the shader draws no rock by the pixel's own slope ([`slope_rock_off`]), and each
/// node's bare cells are the soil law's own (no steady soil: past the creep's critical slope, or sharply convex) together with
/// its exposure placed by the potential's rank — one threshold a node, the higher of the two.
#[must_use]
pub fn soil_rock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_BENCH_SOIL_ROCK").is_ok_and(|v| v.trim() == "0"))
}

/// ★ WHETHER THE SHADER DRAWS NO ROCK BY THE PIXEL'S OWN SLOPE: exactly while the soil law places the rock ([`placing`] and
/// [`soil_rock`]) — one setting for the client's texels and the shader's pixels, so the two never draw the slope's rock twice
/// or not at all.
#[must_use]
pub fn slope_rock_off() -> bool {
    placing() & soil_rock()
}

/// ★ THE FOREST FLOOR'S SWITCH (`VD_BENCH_ECOTONE_FLOOR=1`, with a variant on): where the outcome is a forest, its ground is
/// the floor's by its laws (`vd_terrain::substance::floor`: the broad-leaf litter, the needle litter, the moss — drawn with
/// the litter kinds and, for the moss, the wet ground's moss kind — and bare soil the rest) in place of the form's leaf-green
/// plants; the open forms keep their living plants. Without it a forest and a grassland differ by a few display levels.
#[must_use]
pub fn floor_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_BENCH_ECOTONE_FLOOR").is_ok_and(|v| v.trim() == "1"))
}

/// A node's life-form shares of its plants (each form's expected green share of the ground).
pub type Forms = [f64; KINDS];
/// The shares a texel carries: each life form's living plants, then the forest floor's broad-leaf litter, needle litter and
/// moss ([`floor_on`]; nought with the floor switch off).
pub const KINDS: usize = LIFE_FORMS + 3;

/// What the laws read on one ground of one realm.
struct Laws {
    air: CellAir,
    law: PetLaw,
    cover: CoverClimate,
    wet: WetClimate,
    year_days: Gf,
    age: Gf,
    sea_m: f64,
}

/// A node's table: the forms' shares over the air (rows from `t0`, `step` apart) and the capacity ([`W_COLS`]).
struct NodeShares {
    t0: f64,
    step: f64,
    nt: usize,
    data: Vec<u8>,
}

impl NodeShares {
    fn read(&self, t: f64, w_mm: f64) -> Forms {
        let u = ((t - self.t0) / self.step).clamp(0.0, (self.nt - 1) as f64);
        let it = (u.floor() as usize).min(self.nt.saturating_sub(2));
        let ft = u - it as f64;
        let (iw, fw) = w_axis(w_mm);
        let mut out = [0.0; KINDS];
        for (a, wa) in [(it, 1.0 - ft), ((it + 1).min(self.nt - 1), ft)] {
            for (b, wb) in [(iw, 1.0 - fw), ((iw + 1).min(W_COLS - 1), fw)] {
                let at = (a * W_COLS + b) * KINDS;
                for (o, v) in out.iter_mut().zip(&self.data[at..at + KINDS]) {
                    *o += wa * wb * f64::from(*v) / 255.0;
                }
            }
        }
        out
    }
}

/// The capacity column of `w_mm` and the weight of the next.
fn w_axis(w_mm: f64) -> (usize, f64) {
    if w_mm <= 0.0 {
        (0, 0.0)
    } else if w_mm < 1.0 {
        (0, w_mm)
    } else {
        let v = (w_mm.log2() * 3.0).min((W_COLS - 2) as f64);
        let i = (v.floor() as usize).min(W_COLS - 3);
        (i + 1, v - i as f64)
    }
}

/// The capacity of column `k`, mm.
fn w_col(k: usize) -> f64 {
    if k == 0 {
        0.0
    } else {
        2f64.powf((k - 1) as f64 / 3.0)
    }
}

#[derive(Default)]
struct Store {
    id: Option<(RealmId, [u64; 2])>,
    laws: Option<Arc<Laws>>,
    tables: BTreeMap<u32, Arc<NodeShares>>,
    points: BTreeMap<u32, Forms>,
    planes: BTreeMap<(u8, TileKey), Option<Arc<Vec<f32>>>>,
    order: VecDeque<(u8, TileKey)>,
    /// The 16 m tiles' ranks ([`Rank`]) and their order, held to [`KEPT_RANKS`]; each node's placing threshold.
    ranks: BTreeMap<TileKey, Arc<Rank>>,
    rank_order: VecDeque<TileKey>,
    thresholds: BTreeMap<TileKey, f32>,
}

/// The 16 m tiles' ranks kept (about 3 MB each).
const KEPT_RANKS: usize = 32;

/// ★ ONE 16 m TILE'S CELLS AS THE PLACING READS THEM (the steady soil law, `vd_terrain::soil::tile_ground`): each cell's soil
/// potential (`NaN` where its soil's window is not whole or the cell is all river), its hillslope's share (the river's ground
/// is never the hillslope's rock) and its ground off the slope's own rock, `1 − (S/S_c)²` held to `[0, 1]` (the shader's
/// `slope_rock`, which the placed rock joins as the node's exposure does: `slope + (1 − slope)·placed`).
struct Rank {
    potential: Vec<f32>,
    hill: Vec<f32>,
    off_slope: Vec<f32>,
}

/// ★ A NODE'S PLACING THRESHOLD: the potential under which its cells' weights `(potential, weight)` reach `want` — the cells
/// taken lowest potential first (the steep spurs and the sharp crests the law strips first, the hollows last). Bare where
/// the potential stands under the threshold; minus infinity places nothing, plus infinity every cell.
///
/// **Example.** Potentials 3, 1, 2, 4 of weight one each and `want` 2: the cells at 1 and 2 bare, the threshold 3.
fn threshold(mut cells: Vec<(f32, f32)>, want: f64) -> f32 {
    if want <= 0.0 {
        return f32::NEG_INFINITY;
    }
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    for (p, w) in &cells {
        if acc >= want {
            return *p;
        }
        acc += f64::from(*w);
    }
    f32::INFINITY
}

fn store() -> std::sync::MutexGuard<'static, Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn charters() -> std::sync::MutexGuard<'static, BTreeMap<RealmId, SolveWords>> {
    static CHARTERS: OnceLock<Mutex<BTreeMap<RealmId, SolveWords>>> = OnceLock::new();
    CHARTERS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// State a realm's charter words (the lapse's and the demand's; only kept while the switch is on).
pub fn set_charter(realm: RealmId, words: SolveWords) {
    if mode() != Mode::Off {
        charters().insert(realm, words);
    }
}

/// A tile's capacity plane (mm; NaN where no ground), `None` where the tile is not held.
type Plane = Option<Arc<Vec<f32>>>;

/// One node's inputs.
struct NodeIn {
    place: Place,
    rain: f64,
    pet: f64,
}

/// ★ THE FORMS' SHARES at the air rows `t_rows` (K) and the capacities `w_cols` (mm) of a node: the law at each point
/// (`sharp`), or its mean over the years' air and rain.
fn shares(laws: &Laws, mode: Mode, node: &NodeIn, t_rows: &[f64], w_cols: &[f64]) -> Vec<Forms> {
    let g = Gf::from_f64;
    let spread = !matches!(mode, Mode::Sharp | Mode::Node);
    let sigma = if spread {
        eco::annual_sigma_k(node.place.a1_k).to_f64()
    } else {
        0.0
    };
    let s_p = if spread {
        eco::lognormal_sigma_of_mad(eco::conrad_relative_variability(g(node.rain))).to_f64()
    } else {
        0.0
    };
    let lnqs: Vec<f64> = if spread {
        (0..RAIN_STRATA)
            .map(|j| {
                let z = eco::normal_quantile(g((j as f64 + 0.5) / RAIN_STRATA as f64)).to_f64();
                -s_p * s_p / 2.0 + s_p * z
            })
            .collect()
    } else {
        vec![0.0]
    };
    // The law's rows: the output's own with no spread, else a quarter of a kelvin apart over the output's range and four
    // deviations past its ends.
    let (lo, hi) = t_rows
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| {
            (a.min(*t), b.max(*t))
        });
    let inner: Vec<f64> = if sigma > 0.0 {
        let dt = 0.25f64.min(sigma / 3.0);
        let n = ((hi - lo + 8.0 * sigma) / dt).ceil() as usize + 1;
        (0..n).map(|k| lo - 4.0 * sigma + dt * k as f64).collect()
    } else {
        t_rows.to_vec()
    };
    let freezing = g(273.15);
    let mut law_rows: Vec<Forms> = Vec::with_capacity(inner.len() * w_cols.len());
    for &t in &inner {
        let tk = g(t);
        let h = laws.air.height_of_k(node.place.sea_air_k, tk);
        let climate = plant_climate(tk, &node.place.anomaly_k, laws.year_days);
        let demand = laws.law.seasons(&node.place, tk, h, g(node.pet));
        let frozen: Vec<bool> = node
            .place
            .anomaly_k
            .iter()
            .map(|a| tk + *a <= freezing)
            .collect();
        let air: Vec<Gf> = node.place.anomaly_k.iter().map(|a| tk + *a).collect();
        let active = vd_terrain::substance::floor::active_sun(&air, &node.place.sun_w_m2);
        let moss_light = |green: f64| {
            vd_terrain::substance::floor::moss_persists(
                vd_terrain::substance::floor::floor_transmittance(g(green)),
                &active,
            )
        };
        let per_q: Vec<(Vec<Gf>, f64, f64)> = lnqs
            .iter()
            .map(|lnq| {
                let rain = node.rain * lnq.exp();
                let wet: Vec<Gf> = node.place.rain_share.iter().map(|r| *r * g(rain)).collect();
                let green = eco::green_at(&laws.cover, &node.place, tk, g(rain), h)
                    .to_f64()
                    .clamp(0.0, 1.0);
                (wet, green, rain)
            })
            .collect();
        for &w in w_cols {
            let mut out = [0.0; KINDS];
            if let Some(c) = &climate {
                for (wet, green, rain) in &per_q {
                    let alpha = if matches!(mode, Mode::SpreadTodayAlpha | Mode::Node) {
                        if node.pet > 0.0 {
                            g((rain / node.pet).min(1.0))
                        } else {
                            Gf::ZERO
                        }
                    } else {
                        eco::bucket_alpha(wet, &demand, &frozen, g(w))
                    };
                    let (form, kept) = kept_types(c, alpha);
                    let share = 1.0 / lnqs.len() as f64;
                    if floor_on() && matches!(form, LifeForm::Broadleaf | LifeForm::Conifer) {
                        let year: f64 = demand.iter().map(|d| d.to_f64()).sum();
                        let aet =
                            rain - vd_terrain::climate::runoff_mm_yr(g(*rain), g(year)).to_f64();
                        let f = vd_terrain::substance::floor::floor(
                            form,
                            kept,
                            g(*green),
                            g(aet),
                            moss_light(*green),
                        );
                        out[LIFE_FORMS] += share * f.broadleaf_litter.to_f64();
                        out[LIFE_FORMS + 1] += share * f.needle_litter.to_f64();
                        out[LIFE_FORMS + 2] += share * f.moss.to_f64();
                    } else if form != LifeForm::Bare {
                        out[form as usize] += share * green;
                    }
                }
            }
            law_rows.push(out);
        }
    }
    if sigma <= 0.0 {
        return law_rows;
    }
    let nw = w_cols.len();
    let mut result = Vec::with_capacity(t_rows.len() * nw);
    for &t in t_rows {
        let weights: Vec<f64> = inner
            .iter()
            .map(|x| (-(x - t) * (x - t) / (2.0 * sigma * sigma)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        for iw in 0..nw {
            let mut out = [0.0; KINDS];
            for (k, wt) in weights.iter().enumerate() {
                if *wt > 1.0e-6 {
                    for (o, v) in out.iter_mut().zip(law_rows[k * nw + iw]) {
                        *o += wt / total * v;
                    }
                }
            }
            result.push(out);
        }
    }
    result
}

/// ★ A PIECE'S ECOTONE FIELD: the laws of its realm's ground, the fine books it may sample and the nodes it has read.
pub struct Field<'a> {
    mode: Mode,
    laws: Arc<Laws>,
    lattice: &'a MacroLattice,
    artifact: &'a ArtifactCache,
    tables: BTreeMap<u32, Option<Arc<NodeShares>>>,
    points: BTreeMap<u32, Option<Forms>>,
    planes: BTreeMap<(u8, i32, i32), Plane>,
    inputs: BTreeMap<u32, Option<(f64, f64)>>,
    /// The 16 m tiles' ranks this piece has read ([`Mode::Placed`]).
    ranks: BTreeMap<(i32, i32), Option<Arc<Rank>>>,
}

impl<'a> Field<'a> {
    /// The field of `realm`'s ground `artifact`; `None` with the switch off, or before the charter and the climate record
    /// are here.
    #[must_use]
    pub fn new(
        body: &BodyDefinition,
        artifact: &'a ArtifactCache,
        realm: RealmId,
        lattice: &'a MacroLattice,
        words: SubstanceWords,
    ) -> Option<Field<'a>> {
        let mode = mode();
        if mode == Mode::Off {
            return None;
        }
        let id = (realm, artifact.head.digest);
        let held = {
            let s = store();
            (s.id == Some(id)).then(|| s.laws.clone()).flatten()
        };
        let laws = match held {
            Some(l) => l,
            None => {
                let solve = *charters().get(&realm)?;
                let record = artifact.wind()?;
                let lapse =
                    vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, solve.mu_q8);
                let laws = Arc::new(Laws {
                    air: CellAir::new(record, lapse, Gf::ZERO)?,
                    law: PetLaw {
                        words: vd_terrain::seasons::balance::balance_words(body, &solve),
                        scale_height_m: Gf::from_i64(i64::from(solve.scale_height_m.unwrap_or(0))),
                    },
                    cover: CoverClimate::new(record, &words, artifact.head.sea_m)?,
                    wet: WetClimate::new(record, &words)?,
                    year_days: Gf::from_i64(words.year_s as i64) / Gf::from_i64(86_400),
                    age: Gf::from_i64(words.age_yr as i64),
                    sea_m: f64::from(artifact.head.sea_m),
                });
                let mut s = store();
                if s.id != Some(id) {
                    *s = Store {
                        id: Some(id),
                        ..Store::default()
                    };
                }
                s.laws = Some(Arc::clone(&laws));
                laws
            }
        };
        Some(Field {
            mode,
            laws,
            lattice,
            artifact,
            tables: BTreeMap::new(),
            points: BTreeMap::new(),
            planes: BTreeMap::new(),
            inputs: BTreeMap::new(),
            ranks: BTreeMap::new(),
        })
    }

    fn dir(&self, node: u32) -> [Gf; 3] {
        vd_terrain::seasons::grid::unit(self.lattice.direction(node))
    }

    /// A land node's inputs (`None` for water or a row not held).
    fn node_in(&self, node: u32) -> Option<NodeIn> {
        let row = vd_terrain::substance::Rows::row(&**self.artifact.tiles(), node)?;
        if vd_terrain::substance::is_sea(row) || vd_terrain::substance::is_lake(row) {
            return None;
        }
        let rain = vd_terrain::substance::rain_mm_yr(row).to_f64();
        let pet = vd_terrain::substance::pet_ratio(row).map_or(0.0, |x| x.to_f64() * rain);
        let place = Place::at(
            &self.laws.cover,
            &self.laws.wet,
            &self.laws.air,
            self.dir(node),
        )?;
        Some(NodeIn { place, rain, pet })
    }

    /// A node's datum air (K) and its row's height over the sea (m).
    fn node_air(&mut self, node: u32) -> Option<(f64, f64)> {
        if let Some(v) = self.inputs.get(&node) {
            return *v;
        }
        let v = vd_terrain::substance::Rows::row(&**self.artifact.tiles(), node).map(|row| {
            (
                self.laws.air.sea_air_k(self.dir(node)).to_f64(),
                f64::from(row.z_m) - self.laws.sea_m,
            )
        });
        self.inputs.insert(node, v);
        v
    }

    /// A node's table (kept), `None` for a node with no land row.
    fn table(&mut self, node: u32) -> Option<Arc<NodeShares>> {
        if let Some(t) = self.tables.get(&node) {
            return t.clone();
        }
        let kept = store().tables.get(&node).cloned();
        let table = match kept {
            Some(t) => Some(t),
            None => self.build_table(node).inspect(|t| {
                store().tables.insert(node, Arc::clone(t));
            }),
        };
        self.tables.insert(node, table.clone());
        table
    }

    fn build_table(&mut self, node: u32) -> Option<Arc<NodeShares>> {
        let input = self.node_in(node)?;
        // The air's range: the node's and its neighbours' rows, a kilometre and a half past each end.
        let (sea_air, z) = self.node_air(node)?;
        let (mut lo, mut hi) = (z, z);
        for n in self.lattice.neighbours(node) {
            if let Some((_, zn)) = self.node_air(n) {
                lo = lo.min(zn);
                hi = hi.max(zn);
            }
        }
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let t_lo = sea_air - lapse * (hi + 1_500.0);
        let t_hi = sea_air - lapse * (lo - 1_500.0).max(-200.0);
        let step = if self.mode == Mode::Sharp { 0.05 } else { 0.25 };
        let nt = ((t_hi - t_lo) / step).ceil() as usize + 2;
        let rows: Vec<f64> = (0..nt).map(|k| t_lo + step * k as f64).collect();
        let cols: Vec<f64> = (0..W_COLS).map(w_col).collect();
        let data = shares(&self.laws, self.mode, &input, &rows, &cols)
            .into_iter()
            .flat_map(|f| f.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect();
        Some(Arc::new(NodeShares {
            t0: t_lo,
            step,
            nt,
            data,
        }))
    }

    /// A node read once at its own row's height and soil `soil_m` (kept).
    fn point(&mut self, node: u32, soil_m: f64) -> Option<Forms> {
        if let Some(p) = self.points.get(&node) {
            return *p;
        }
        let kept = store().points.get(&node).copied();
        let p = match kept {
            Some(p) => Some(p),
            None => {
                let v = self
                    .node_in(node)
                    .zip(self.node_air(node))
                    .map(|(input, (sea_air, z))| {
                        let t = sea_air - self.laws.air.lapse_k_m.to_f64() * z;
                        let w = eco::capacity_mm(Gf::from_f64(soil_m)).to_f64();
                        shares(&self.laws, self.mode, &input, &[t], &[w])[0]
                    });
                if let Some(v) = v {
                    store().points.insert(node, v);
                }
                v
            }
        };
        self.points.insert(node, p);
        p
    }

    /// The capacity plane (mm; NaN where no ground) of the tile `(tx, ty)` of `book` on `face`.
    fn plane(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Option<Arc<Vec<f32>>> {
        let level = book.level().id();
        if let Some(p) = self.planes.get(&(level, tx, ty)) {
            return p.clone();
        }
        let key = TileKey { face, tx, ty };
        let kept = store().planes.get(&(level, key)).cloned();
        let plane = match kept {
            Some(p) => p,
            None => {
                let gathered = eco::capacity_mm(eco::gathered_depth_m(self.laws.age)).to_f64();
                let made = vd_terrain::soil::tile_ground(book, key).map(|ground| {
                    Arc::new(
                        ground
                            .iter()
                            .map(|g| match g {
                                None => f32::NAN,
                                Some(g) => {
                                    let hill =
                                        f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                                    let own = g.soil.map_or(gathered, |s| {
                                        eco::capacity_mm(eco::cell_depth_m(&s, self.laws.age))
                                            .to_f64()
                                    });
                                    (hill * own + (1.0 - hill) * gathered) as f32
                                }
                            })
                            .collect::<Vec<f32>>(),
                    )
                });
                let mut s = store();
                if s.planes.insert((level, key), made.clone()).is_none() {
                    s.order.push_back((level, key));
                }
                while s.order.len() > KEPT_PLANES {
                    if let Some(old) = s.order.pop_front() {
                        s.planes.remove(&old);
                    }
                }
                made
            }
        };
        self.planes.insert((level, tx, ty), plane.clone());
        plane
    }

    /// The height over the sea (m) and the capacity (mm) at the point `(u, v)` of `face` in `book`'s cells, bilinear between
    /// the four cells' centres; `None` where any is not held.
    fn sample(&mut self, book: &FineBook, face: Face, u: f64, v: f64) -> Option<(f64, f64, f64)> {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let (mut z, mut w, mut held, mut bare) = (0.0, 0.0, 0.0, 0.0);
        for (dx, dy, wt) in [
            (0, 0, (1.0 - ax) * (1.0 - ay)),
            (1, 0, ax * (1.0 - ay)),
            (0, 1, (1.0 - ax) * ay),
            (1, 1, ax * ay),
        ] {
            let (cx, cy) = (x + dx, y + dy);
            if cx < 0 || cy < 0 || cx >= n || cy >= n {
                return None;
            }
            let q = book.sample0(face, cx, cy)?;
            let plane = self.plane(book, face, (cx >> s) as i32, (cy >> s) as i32)?;
            let cap = plane[(((cy & mask) << s) | (cx & mask)) as usize];
            z += wt * f64::from(q) / 4.0;
            // A cell with no ground (its soil's window not whole) leaves its weight to the others.
            if cap.is_finite() {
                w += wt * f64::from(cap);
                held += wt;
                if cap <= 0.0 {
                    bare += wt;
                }
            }
        }
        (held > 0.0).then(|| (z, w / held, bare / held))
    }

    /// The 16 m tile `(tx, ty)` of `face` as the placing reads it; `None` while the tile is not held at its finest level (not
    /// kept: it is read again when it lands).
    fn rank(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Option<Arc<Rank>> {
        if let Some(r) = self.ranks.get(&(tx, ty)) {
            return r.clone();
        }
        let key = TileKey { face, tx, ty };
        let kept = store().ranks.get(&key).cloned();
        let rank = kept.or_else(|| {
            let ground = vd_terrain::soil::tile_ground(book, key)?;
            let sc2 =
                vd_terrain::surface::SOIL_CRITICAL_SLOPE * vd_terrain::surface::SOIL_CRITICAL_SLOPE;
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
                                let off = 1.0 - (s * s / sc2).min(1.0);
                                (c.potential.to_f64() as f32, hill as f32, off as f32)
                            }
                            // All river: no hillslope, its ground off the slope's rock.
                            None => (f32::NAN, 0.0, 1.0),
                        }
                    }
                };
                r.potential.push(p);
                r.hill.push(h);
                r.off_slope.push(a);
            }
            let r = Arc::new(r);
            let mut s = store();
            if s.ranks.insert(key, Arc::clone(&r)).is_none() {
                s.rank_order.push_back(key);
            }
            while s.rank_order.len() > KEPT_RANKS {
                if let Some(old) = s.rank_order.pop_front() {
                    s.ranks.remove(&old);
                }
            }
            Some(r)
        });
        self.ranks.insert((tx, ty), rank.clone());
        rank
    }

    /// ★ NODE `node`'s PLACING THRESHOLD for its exposure `e`, from its own 16 m tile (one tile is one node), its edge ring
    /// left out so the threshold never waits on a neighbour: the potential under which its hillslope's cells, weighted by
    /// their ground off the slope's own rock, hold `e` of all its cells' ground off that rock — so the node's rock beyond
    /// the slope's is its exposure's, as the flat share drew it (the river's ground takes none; where the hillslope cannot
    /// hold the amount, all of it is bare). `None` where the node lies on another face or its tile is not held.
    fn node_threshold(&mut self, book: &FineBook, face: Face, node: u32, e: f64) -> Option<f32> {
        let (f, i, j) = self.lattice.split(node);
        if f != face {
            return None;
        }
        let key = TileKey { face, tx: i, ty: j };
        if let Some(&t) = store().thresholds.get(&key) {
            return Some(t);
        }
        let rank = self.rank(book, face, i, j)?;
        let side = book.side();
        let (mut cells, mut all) = (Vec::with_capacity(side * side), 0.0);
        // Under the soil's own rock no slope's rock is drawn, so the exposure is placed over the whole ground.
        let soil = soil_rock();
        for y in 1..side - 1 {
            for x in 1..side - 1 {
                let c = y * side + x;
                let a = if soil {
                    1.0
                } else {
                    f64::from(rank.off_slope[c])
                };
                all += a;
                let p = rank.potential[c];
                if !p.is_nan() {
                    cells.push((p, rank.hill[c] * a as f32));
                }
            }
        }
        let t = threshold(cells, e.clamp(0.0, 1.0) * all);
        // The soil law's own bare cells (a potential at or under nought) are bare whatever the exposure.
        let t = if soil { t.max(f32::MIN_POSITIVE) } else { t };
        store().thresholds.insert(key, t);
        Some(t)
    }

    /// ★ A TEXEL'S PLACED BARE ROCK ([`Mode::Placed`]): the texel centred on `(cu, cv)` of `face` in rung-0 cells, `span`
    /// wide, at `rung`, its land nodes `nodes` (each with its blend's weight and its exposure). The texel's 16 m cells are
    /// sampled as the soil switch samples them (4–8 points a side, each the four cells about it, bilinear); under each
    /// node's threshold a sample's cells are bare by their hillslope's share; the texel's share is the nodes' blended by
    /// their weights (so no border follows the 8 km lattice), a node whose threshold is not known taking its own exposure.
    /// `None` past the 16 m level's rungs or where half the samples find no held cell: today's flat share.
    pub fn placed(
        &mut self,
        face: Face,
        rung: u8,
        (cu, cv): (f64, f64),
        span: f64,
        nodes: &[(f64, u32, f64)],
    ) -> Option<f64> {
        let l2 = vd_terrain::fine::level::FineLevel::L2;
        let total: f64 = nodes.iter().map(|n| n.0).sum();
        if rung > l2.top_rung() || total <= 0.0 {
            return None;
        }
        let artifact = self.artifact;
        let book: &FineBook = artifact.finer()?;
        let limits: Vec<Option<f32>> = nodes
            .iter()
            .map(|&(_, n, e)| self.node_threshold(book, face, n, e))
            .collect();
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v, sp) = (cu / cell, cv / cell, span / cell);
        let points = (sp.ceil() as usize).clamp(4, 8);
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let mut under = vec![0.0; nodes.len()];
        let mut held = 0usize;
        for b in 0..points {
            'sample: for a in 0..points {
                let pu = u + sp * ((a as f64 + 0.5) / points as f64 - 0.5) - 0.5;
                let pv = v + sp * ((b as f64 + 0.5) / points as f64 - 0.5) - 0.5;
                let (x, y) = (pu.floor() as i64, pv.floor() as i64);
                let (ax, ay) = (pu - pu.floor(), pv - pv.floor());
                let mut four = [(0.0f64, f32::NAN, 0.0f32); 4];
                let mut weight = 0.0;
                for (k, (dx, dy, wt)) in [
                    (0, 0, (1.0 - ax) * (1.0 - ay)),
                    (1, 0, ax * (1.0 - ay)),
                    (0, 1, (1.0 - ax) * ay),
                    (1, 1, ax * ay),
                ]
                .into_iter()
                .enumerate()
                {
                    let (cx, cy) = (x + dx, y + dy);
                    if cx < 0 || cy < 0 || cx >= n || cy >= n {
                        continue 'sample;
                    }
                    let Some(r) = self.rank(book, face, (cx >> s) as i32, (cy >> s) as i32) else {
                        continue 'sample;
                    };
                    let c = (((cy & mask) << s) | (cx & mask)) as usize;
                    // A cell with no soil word (its window not whole) leaves its weight to the others; an all-river cell
                    // counts, never bare.
                    if r.potential[c].is_nan() && r.hill[c] > 0.0 {
                        continue;
                    }
                    four[k] = (wt, r.potential[c], r.hill[c]);
                    weight += wt;
                }
                if weight <= 0.0 {
                    continue;
                }
                held += 1;
                for (u, limit) in under.iter_mut().zip(&limits) {
                    if let Some(t) = limit {
                        *u += four
                            .iter()
                            .filter(|(_, p, _)| *p < *t)
                            .map(|(wt, _, h)| wt * f64::from(*h))
                            .sum::<f64>()
                            / weight;
                    }
                }
            }
        }
        if held * 2 < points * points {
            return None;
        }
        let mut share = 0.0;
        for ((&(w, _, e), limit), u) in nodes.iter().zip(&limits).zip(&under) {
            share += w * limit.map_or(e, |_| u / held as f64);
        }
        Some((share / total).clamp(0.0, 1.0))
    }

    /// ★ A TEXEL'S PLANTS BY LIFE FORM: the texel centred on `(cu, cv)` of `face` in rung-0 cells, `span` wide, at `rung`,
    /// its land nodes `nodes` (each with its blend's weight and its soil, m); `None` where no node answers.
    pub fn texel(
        &mut self,
        face: Face,
        rung: u8,
        (cu, cv): (f64, f64),
        span: f64,
        nodes: &[(f64, u32, f64)],
    ) -> Option<(Option<Forms>, Option<f64>)> {
        let soil = soil_on();
        let total: f64 = nodes.iter().map(|n| n.0).sum();
        if total <= 0.0 {
            return None;
        }
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let artifact = self.artifact;
        let l2 = vd_terrain::fine::level::FineLevel::L2;
        let books: [Option<&FineBook>; 2] = [
            artifact
                .finer()
                .filter(|_| rung <= l2.top_rung())
                .map(|b| &**b),
            artifact
                .fine()
                .filter(|_| rung <= TABLE_TOP_RUNG)
                .map(|b| &**b),
        ];
        let mut bare_alone: Option<f64> = None;
        if rung <= TABLE_TOP_RUNG && (self.mode != Mode::Node || soil) {
            // The nodes' tables and their datum air, blended.
            let mut tabled: Vec<(f64, Arc<NodeShares>)> = Vec::with_capacity(4);
            let mut sea_air = 0.0;
            let mut weight = 0.0;
            let bare_only = matches!(self.mode, Mode::SoilOnly | Mode::Node);
            if bare_only {
                weight = 1.0;
            }
            for &(w, n, _) in nodes {
                if bare_only {
                    break;
                }
                if let (Some(t), Some((air, _))) = (self.table(n), self.node_air(n)) {
                    sea_air += w * air;
                    weight += w;
                    tabled.push((w, t));
                }
            }
            if weight > 0.0 {
                sea_air /= weight;
                for book in books.into_iter().flatten() {
                    let cell = f64::from(1u32 << book.level().rung());
                    let (u, v, sp) = (cu / cell, cv / cell, span / cell);
                    let points = (sp.ceil() as usize).clamp(4, 8);
                    let mut out = [0.0; KINDS];
                    let mut held = 0usize;
                    let mut bare_sum = 0.0;
                    for b in 0..points {
                        for a in 0..points {
                            let pu = u + sp * ((a as f64 + 0.5) / points as f64 - 0.5);
                            let pv = v + sp * ((b as f64 + 0.5) / points as f64 - 0.5);
                            let Some((z, cap, bare)) = self.sample(book, face, pu, pv) else {
                                continue;
                            };
                            held += 1;
                            bare_sum += bare;
                            let on_soil = if soil { 1.0 - bare } else { 1.0 };
                            let t = sea_air - lapse * z;
                            for (w, table) in &tabled {
                                for (o, f) in out.iter_mut().zip(table.read(t, cap)) {
                                    *o += w / weight * f * on_soil;
                                }
                            }
                        }
                    }
                    if held * 2 >= points * points {
                        if bare_only {
                            bare_alone = Some(bare_sum / held as f64);
                            break;
                        }
                        return Some((
                            Some(out.map(|v| v / held as f64)),
                            soil.then(|| bare_sum / held as f64),
                        ));
                    }
                }
            }
        }
        if self.mode == Mode::SoilOnly {
            return bare_alone.map(|b| (None, Some(b)));
        }
        // No fine ground under the texel, or a far rung: each node once at its own row.
        let mut out = [0.0; KINDS];
        let mut weight = 0.0;
        for &(w, n, soil) in nodes {
            if let Some(p) = self.point(n, soil) {
                weight += w;
                for (o, f) in out.iter_mut().zip(p) {
                    *o += w * f;
                }
            }
        }
        // (The node control under the soil switch: its plants on the soil-mantled share of the texel.)
        let on_soil = bare_alone.map_or(1.0, |b| 1.0 - b);
        (weight > 0.0).then(|| (Some(out.map(|v| v / weight * on_soil)), bare_alone))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nodes_placing_threshold_bares_its_lowest_potentials_to_its_amount() {
        let cells = vec![(3.0, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0)];
        // Half the ground: the two lowest potentials bare, the threshold the third.
        assert_eq!(threshold(cells.clone(), 2.0), 3.0);
        // No amount places nothing; more than the hillslope holds places it all.
        assert_eq!(threshold(cells.clone(), 0.0), f32::NEG_INFINITY);
        assert_eq!(threshold(cells.clone(), 4.5), f32::INFINITY);
        // A cell of no weight (all slope rock) is passed over without spending the amount.
        let steep = vec![(-32.0, 0.0), (1.0, 1.0), (2.0, 1.0)];
        assert_eq!(threshold(steep, 1.0), 2.0);
        // Over many cells the bare weight under the threshold is the amount, to one cell.
        let many: Vec<(f32, f32)> = (0..1000)
            .map(|k| (((k * 7919) % 1000) as f32, 1.0))
            .collect();
        let t = threshold(many.clone(), 300.0);
        let bare: f32 = many.iter().filter(|(p, _)| *p < t).map(|(_, w)| w).sum();
        assert_eq!(bare, 300.0);
    }

    #[test]
    fn the_capacity_axis_inverts_its_columns() {
        for k in 0..W_COLS {
            let (i, f) = w_axis(w_col(k));
            assert!(
                (i as f64 + f - k as f64).abs() < 1e-9,
                "column {k}: {i} + {f}"
            );
        }
        assert_eq!(w_axis(0.5), (0, 0.5));
        assert_eq!(w_axis(-1.0), (0, 0.0));
        // Past the last column: held at it.
        let (i, f) = w_axis(1.0e6);
        assert!((i as f64 + f - (W_COLS - 1) as f64).abs() < 1e-9);
    }

    #[test]
    fn a_table_reads_its_own_entries() {
        let mut data = vec![0u8; 3 * W_COLS * KINDS];
        data[(W_COLS + 4) * KINDS + 5] = 255;
        let t = NodeShares {
            t0: 280.0,
            step: 0.5,
            nt: 3,
            data,
        };
        assert!((t.read(280.5, w_col(4))[5] - 1.0).abs() < 1e-9);
        assert!((t.read(280.25, w_col(4))[5] - 0.5).abs() < 1e-9);
        assert_eq!(t.read(100.0, 0.0)[5], 0.0);
        assert_eq!(mode(), Mode::Placed);
        assert!(soil_rock());
        assert!(slope_rock_off());
    }
}
