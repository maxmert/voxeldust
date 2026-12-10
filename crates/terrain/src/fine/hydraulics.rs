//! ★ THE RIVERS' HYDRAULICS BY LAW (rulings B338–B340; the rivers' design `docs/investigation/2026-12-01/rivers_design.md`, its
//! sources `rivers_sources.md`). R0's bench only until the world moves: nothing in the game's solve calls this module yet.
//!
//! - **THE BANKFULL CHANNEL** by the formative discharge (B339: the wettest season's flow) and the bed's grain, gravity explicit:
//!   on gravel Parker, Wilcock, Paola, Dietrich & Pitlick 2007 (JGR 112 F04005), `Ĥ = 0.382·Q̂^0.400`, `B̂ = 4.63·Q̂^0.4667`; on sand
//!   Parker's own relations (ASCE Manual 110 ch. 3, read at source), `Ĥ = 3.01·Q̂^0.321`, `B̂ = 0.274·Q̂^0.565`; `Q̂ = Q/(√(g·D50)·D50²)`,
//!   `Ĥ = H/D50`, `B̂ = B/D50`. Under the gravel data's least depth ([`PARKER_LEAST_DEPTH_M`]) the channel is marked extrapolated.
//! - **THE MEAN FLOW'S STAGE AND CURRENT** in that channel's own section (the carve's parabola, its greatest depth
//!   [`super::carve`]'s 1.5 × the mean): on gravel Rickenmann & Recking 2011's discharge form of Ferguson 2007's variable-power
//!   equation (`U** = 1.443·q**^0.6·[1 + (q**/43.78)^0.8214]^−0.2435`, `U** = U/√(g·S·D84)`, `q** = q/√(g·S·D84³)`); on sand
//!   Engelund & Hansen 1967's dune closure (`θ′ = 0.06 + 0.4·θ²` in the lower regime, `θ′ = θ` past it; the skin `U/√(g·h′·S) =
//!   6 + 2.5·ln(h′/(2.5·D50))`), solved for the depth that carries the discharge.
//! - **THE SURFACE'S SPEED** by the log law's depth average, `u_s = U + u*/κ`, where the water stands at least
//!   [`LOG_LAW_LEAST_SUBMERGENCE`] grains deep; shallower the surface is the jets' own and `u_s = U` (stated).
//!
//! **Example.** A gravel creek (D50 30 mm, D84 60 mm) whose wettest season carries 1 m³/s on Earth: a bankfull channel 4.9 m wide
//! and 0.24 m deep; its mean flow of 0.2 m³/s at a 1 % slope stands ~0.13 m deep at the thalweg and runs ~0.5 m/s.

use crate::gf::Gf;

/// The submerged density of quartz over water (`s − 1`), the bankfull laws' and the Shields stress's own.
pub const SUBMERGED_DENSITY: f64 = 1.65;
/// Von Kármán's constant.
pub const VON_KARMAN: f64 = 0.41;
/// ★ The least water depth over the bed's D84 where the log law's surface speed holds (the research's reading: the log profile
/// fails under ~4 grains of submergence, step-pool and cascade reaches).
pub const LOG_LAW_LEAST_SUBMERGENCE: f64 = 4.0;
/// ★ The least bankfull depth in Parker et al. 2007's gravel data (0.25 m): a channel shallower is the law extrapolated.
pub const PARKER_LEAST_DEPTH_M: f64 = 0.25;
/// The sand bed's grain ceiling (2 mm, the sand–gravel boundary of the Wentworth scale; Parker's sand relations' range ends at
/// 0.5 mm, the gravel's starts at 25 mm — between them the nearer form, stated).
pub const SAND_GRAIN_CEILING_M: f64 = 0.002;
/// The carve's parabola: its greatest depth over its mean depth.
pub const PARABOLA_PEAK: f64 = 1.5;

/// A river bed's grain: its surface median and 84th percentile (metres), and whether it is a sand bed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bed {
    pub d50_m: f64,
    pub d84_m: f64,
}

impl Bed {
    /// Whether the bed is sand (its median under [`SAND_GRAIN_CEILING_M`]).
    #[must_use]
    pub fn sand(&self) -> bool {
        self.d50_m < SAND_GRAIN_CEILING_M
    }
}

/// A bankfull channel: its width and mean depth (metres), and whether its law is extrapolated past its data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bankfull {
    pub width_m: f64,
    pub depth_m: f64,
    pub extrapolated: bool,
}

/// The mean flow in a channel: the thalweg's depth, the wetted width, the mean and the surface speed (m, m, m/s, m/s), and the
/// Froude number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    pub thalweg_m: f64,
    pub wetted_m: f64,
    pub mean_m_s: f64,
    pub surface_m_s: f64,
    pub froude: f64,
}

fn g(x: f64) -> Gf {
    Gf::from_f64(x)
}

fn pow(x: f64, y: f64) -> f64 {
    g(x).powf_fine(g(y)).to_f64()
}

/// ★ THE BANKFULL CHANNEL of the formative discharge `q_m3_s` on `bed` under gravity `g_m_s2` (Parker 2007 on gravel, Parker's sand
/// relations on sand); nought for no flow.
#[must_use]
pub fn bankfull(q_m3_s: f64, bed: Bed, g_m_s2: f64) -> Bankfull {
    if !(q_m3_s > 0.0 && g_m_s2 > 0.0 && bed.d50_m > 0.0) {
        return Bankfull {
            width_m: 0.0,
            depth_m: 0.0,
            extrapolated: true,
        };
    }
    let d = bed.d50_m;
    let q_hat = q_m3_s / ((g(g_m_s2 * d).sqrt().to_f64()) * d * d);
    let (h_hat, b_hat) = if bed.sand() {
        (3.01 * pow(q_hat, 0.321), 0.274 * pow(q_hat, 0.565))
    } else {
        (0.382 * pow(q_hat, 0.400), 4.63 * pow(q_hat, 0.4667))
    };
    let depth_m = h_hat * d;
    Bankfull {
        width_m: b_hat * d,
        depth_m,
        extrapolated: depth_m < PARKER_LEAST_DEPTH_M,
    }
}

/// The mean speed by the bed's resistance law at a unit discharge `q` (m²/s), hydraulic depth `h` (m) and slope `s`.
fn resistance_speed(q: f64, h: f64, s: f64, bed: Bed, g_m_s2: f64) -> f64 {
    if bed.sand() {
        // Engelund & Hansen 1967: the skin's depth by the dune closure, the skin's log law.
        let theta = h * s / (SUBMERGED_DENSITY * bed.d50_m);
        let skin = lesser(0.06 + 0.4 * theta * theta, theta);
        let h_skin = skin * SUBMERGED_DENSITY * bed.d50_m / s;
        let k = 2.5 * bed.d50_m;
        let ratio = greater(h_skin / k, 1.0e-6);
        g(g_m_s2 * h_skin * s).sqrt().to_f64()
            * greater(6.0 + 2.5 * g(ratio).ln_fine().to_f64(), 0.0)
    } else {
        // Rickenmann & Recking 2011 (Ferguson 2007's two asymptotes).
        let unit = g(g_m_s2 * s * bed.d84_m).sqrt().to_f64();
        let q_star = q / (unit * bed.d84_m);
        unit * 1.443 * pow(q_star, 0.6) * pow(1.0 + pow(q_star / 43.78, 0.8214), -0.2435)
    }
}

/// The most evaluations [`rising_root`] takes (a guarantee of an end; the Illinois method takes ~6–15 on the law's functions).
const ROOT_STEPS: usize = 80;

/// ★ THE ROOT OF A RISING FUNCTION ON A BRACKET (ruling B354: the law's numerics faster, the same physics and the same brackets as the
/// bisections they replace): the `x` in `[lo, hi]` where `f` (rising) crosses nought, by the Illinois method (Dowell & Jarratt 1971:
/// regula falsi, the end kept twice running has its value halved), to `tol` in `x`. Where `f` keeps one sign over the bracket, the end
/// the bisection reached: `hi` where it stays at or under nought, `lo` where it starts over it.
fn rising_root(lo: f64, hi: f64, f: impl Fn(f64) -> f64, tol: f64) -> f64 {
    rising_root_from((lo, f(lo)), (hi, f(hi)), f, tol)
}

/// [`rising_root`] with the function's values at the bracket's ends given (`(lo, f(lo))`, `(hi, f(hi))`: ruling B381, the solve's
/// speed — an end the caller has read, or one no point's input moves, is not read again; the same steps, so the same root).
fn rising_root_from(
    (lo, f_lo): (f64, f64),
    (hi, f_hi): (f64, f64),
    f: impl Fn(f64) -> f64,
    tol: f64,
) -> f64 {
    let (mut a, mut b) = (lo, hi);
    let (mut fa, mut fb) = (f_lo, f_hi);
    if fb <= 0.0 {
        return b;
    }
    if fa > 0.0 {
        return a;
    }
    // Which end the last step replaced: −1 the lower, +1 the upper.
    let mut last = 0i8;
    for _ in 0..ROOT_STEPS {
        if b - a <= tol {
            break;
        }
        let guess = b - fb * (b - a) / (fb - fa);
        let x = if guess > a && guess < b {
            guess
        } else {
            0.5 * (a + b)
        };
        let fx = f(x);
        if fx <= 0.0 {
            a = x;
            fa = fx;
            if last == -1 {
                fb *= 0.5;
            }
            last = -1;
        } else {
            b = x;
            fb = fx;
            if last == 1 {
                fa *= 0.5;
            }
            last = 1;
        }
    }
    0.5 * (a + b)
}

/// A logarithm that stays finite at nought (the least normal number's).
fn ln_or_floor(x: f64) -> f64 {
    g(greater(x, f64::MIN_POSITIVE)).ln_fine().to_f64()
}

/// The lesser of two values by comparison (the fence bans `f64::min`).
fn lesser(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// The greater of two values by comparison (the fence bans `f64::max`).
fn greater(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// ★ THE MEAN FLOW'S STAGE: the discharge `q_m3_s` at slope `slope` in the bankfull channel `channel` (the carve's parabola, its
/// greatest depth [`PARABOLA_PEAK`] × the mean) on `bed` — the thalweg's depth that carries it by the bed's resistance law
/// (bisection), the wetted width, the mean and the surface speed and the Froude number. `None` for no flow, no slope or no channel.
#[must_use]
pub fn mean_stage(
    q_m3_s: f64,
    slope: f64,
    channel: Bankfull,
    bed: Bed,
    g_m_s2: f64,
) -> Option<Stage> {
    if !(q_m3_s > 0.0 && slope > 0.0 && channel.width_m > 0.0 && channel.depth_m > 0.0) {
        return None;
    }
    let peak = PARABOLA_PEAK * channel.depth_m;
    // At a stage `y` over the thalweg the parabola's wetted width is `B·√(y/peak)` and its area two thirds of width × stage; past
    // the bank the section widens no further (the flow over the floodplain is not drawn).
    let carried = |y: f64| -> (f64, f64, f64) {
        let wetted = channel.width_m * g(lesser(y / peak, 1.0)).sqrt().to_f64();
        let area = 2.0 / 3.0 * wetted * y;
        let h = area / greater(wetted, 1.0e-9);
        let u = resistance_speed(q_m3_s / greater(wetted, 1.0e-9), h, slope, bed, g_m_s2);
        (u * area, wetted, u)
    };
    let (mut lo, mut hi) = (0.0f64, 4.0 * peak);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if carried(mid).0 < q_m3_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let y = 0.5 * (lo + hi);
    let (_, wetted, u) = carried(y);
    let h = 2.0 / 3.0 * y;
    let u_star = g(g_m_s2 * h * slope).sqrt().to_f64();
    let surface = if h >= LOG_LAW_LEAST_SUBMERGENCE * bed.d84_m {
        u + u_star / VON_KARMAN
    } else {
        u
    };
    Some(Stage {
        thalweg_m: y,
        wetted_m: wetted,
        mean_m_s: u,
        surface_m_s: surface,
        froude: u / greater(g(g_m_s2 * h).sqrt().to_f64(), 1.0e-9),
    })
}

/// ★ A NODE'S SEASONS (B339): each 8 km node's factors on its year's runoff, one a season, their mean one — the shard's from the
/// climate record (B221's bucket on the node's own soil, `crate::substance::WetClimate::recharge`; a node with no soil sheds each
/// season's rain share). `None` where the node has none (the mean flow stands for every season).
pub trait NodeSeasons: Sync {
    fn factors(&self, node: u32) -> Option<Vec<f64>>;
    /// The node's soil depth (metres; nought on bare rock): the subsurface's capacity under a channel (Prancevic & Kirchner 2019).
    fn soil_m(&self, _node: u32) -> f64 {
        0.0
    }
}

/// ★ THE FLOWS THROUGH EACH POINT (m³/s; B339): the wettest season's (the formative discharge), the seasons' mean, the driest
/// season's, and the soil depth under each point (its node's, metres).
#[derive(Clone, Debug, Default)]
pub struct Flows {
    pub peak: Vec<f64>,
    pub mean: Vec<f64>,
    pub least: Vec<f64>,
    pub soil_m: Vec<f64>,
}

/// ★ WHERE WATER FLOWS ALL YEAR (B338 R0; Prancevic & Kirchner 2019's `Q > T·S`): the subsurface's capacity under a channel point
/// is the soil's transmissivity (B221's loam `K_s` × the soil's depth) across the point's contour (`contour_m`, the level's cell)
/// times its slope; the channel holds water all year where the driest season's flow passes it, in some seasons where the wettest's
/// does, never where none does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowState {
    Perennial = 0,
    Intermittent = 1,
    Dry = 2,
}

/// The flow state of a channel point ([`FlowState`]).
#[must_use]
pub fn flow_state(peak: f64, least: f64, soil_m: f64, contour_m: f64, slope: f64) -> FlowState {
    let capacity = crate::substance::SOIL_K_SAT_M_DAY / 86_400.0 * soil_m * contour_m * slope;
    if least > capacity {
        FlowState::Perennial
    } else if peak > capacity {
        FlowState::Intermittent
    } else {
        FlowState::Dry
    }
}

/// ★ THE RIVERS' LAWS A FINE SOLVE READS (rulings B338–B341): the body's nodes' seasons and the length of its year (seconds).
pub struct RiverLaws<'a> {
    pub seasons: &'a dyn NodeSeasons,
    pub year_s: f64,
}

/// ★ THE SEASONS FROM THE CLIMATE RECORD (B339; the shard's and the bench's [`NodeSeasons`]): each land node's water passed on each
/// season by B221's bucket on its own soil (`substance::WetClimate::recharge`, its soil by the node law `substance::node`); a node
/// with no soil (bare rock) sheds each season's rain share (the record's, read at its cell); normalised to a mean of one.
pub struct RecordSeasons<'a> {
    pub wet: &'a crate::substance::WetClimate,
    pub record: &'a crate::sea_wind::SeaWind,
    pub artifact: &'a crate::artifact::Artifact,
    pub lattice: &'a crate::macro_lattice::MacroLattice,
    pub words: crate::substance::SubstanceWords,
}

impl NodeSeasons for RecordSeasons<'_> {
    fn factors(&self, node: u32) -> Option<Vec<f64>> {
        let n = self.wet.seasons();
        let row = *self.artifact.rows.get(node as usize)?;
        let d = self.lattice.direction(node);
        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let v = [
            d[0].raw() as f64 / one,
            d[1].raw() as f64 / one,
            d[2].raw() as f64 / one,
        ];
        let len = g(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().to_f64();
        let dir = v.map(|x| Gf::from_f64(x / len));
        let ctx = crate::substance::Context {
            lattice: self.lattice,
            rows: self.artifact,
            sea_m: self.artifact.sea_m,
            words: self.words,
        };
        let soil = match crate::substance::node(&ctx, node, None) {
            Some(crate::substance::Ground::Land(gr)) => gr.soil_m,
            _ => None,
        };
        let mut f: Vec<f64> = soil
            .map(|z| {
                self.wet
                    .recharge(dir, row, z)
                    .iter()
                    .map(|q| q.to_f64())
                    .collect()
            })
            .unwrap_or_default();
        if f.iter().sum::<f64>() <= 0.0 {
            let grid = crate::seasons::grid::ClimateGrid::new(Gf::ONE, self.record.rows as usize);
            let cells = self.record.east_cms.len();
            f = (0..n)
                .map(|s| {
                    grid.reading(dir)
                        .iter()
                        .map(|(c, w)| {
                            w.to_f64()
                                * f64::from(
                                    self.record
                                        .season_rain_share
                                        .get(s * cells + c)
                                        .copied()
                                        .unwrap_or(0),
                                )
                        })
                        .sum()
                })
                .collect();
        }
        let mean = f.iter().sum::<f64>() / n.max(1) as f64;
        (mean > 0.0).then(|| f.iter().map(|x| x / mean).collect())
    }

    fn soil_m(&self, node: u32) -> f64 {
        let ctx = crate::substance::Context {
            lattice: self.lattice,
            rows: self.artifact,
            sea_m: self.artifact.sea_m,
            words: self.words,
        };
        match crate::substance::node(&ctx, node, None) {
            Some(crate::substance::Ground::Land(gr)) => gr.soil_m.map_or(0.0, Gf::to_f64),
            _ => 0.0,
        }
    }
}

/// ★ EACH POINT'S REACH SLOPE (the river's own measurement, no floor): the drop from the point to the first point downstream lower
/// than it, over the path's length — a link on a flat run reads the run's exit; a reach that ends in a root with no drop (a flat
/// into standing water) takes the slope of its largest upstream donor's reach (`q` each point's flow); nought where neither is
/// known (no channel stands there).
#[must_use]
pub fn reach_slopes(tree: &super::tree::Tree, h: &[Gf], q: &[f64]) -> Vec<f64> {
    use super::delaunay::NONE;
    let n = h.len();
    let (mut dist, mut drop) = (vec![0.0f64; n], vec![0.0f64; n]);
    for &p in &tree.order {
        let p = p as usize;
        let r = tree.recv[p];
        if r == NONE {
            continue;
        }
        let r = r as usize;
        let link = tree.link[p].to_f64();
        let dz = (h[p] - h[r]).to_f64();
        if dz > 0.0 {
            (dist[p], drop[p]) = (link, dz);
        } else {
            // Not lower: on through the receiver to the first point under this one.
            (dist[p], drop[p]) = (link + dist[r], drop[r] + dz);
        }
    }
    let mut slope: Vec<f64> = (0..n)
        .map(|p| {
            if dist[p] > 0.0 && drop[p] > 0.0 {
                drop[p] / dist[p]
            } else {
                0.0
            }
        })
        .collect();
    // A reach into standing water reads its main upstream reach (upstream first: every donor before its receiver).
    let mut main = vec![NONE; n];
    for &c in tree.order.iter().rev() {
        let c = c as usize;
        if slope[c] <= 0.0 && main[c] != NONE {
            slope[c] = slope[main[c] as usize];
        }
        let r = tree.recv[c];
        if r != NONE && (main[r as usize] == NONE || q[c] > q[main[r as usize] as usize]) {
            main[r as usize] = c as u32;
        }
    }
    slope
}

/// ★ EACH POINT'S DRAINAGE AREA (m²) for the channel head: its own points' areas accumulated down the tree, or — where a coarser
/// river enters at the domain's rim with its area outside — its accumulated water's equivalent area under the point's own rain
/// (`water` rain × area, the rim's inflows in it; `rain` metres a body year), whichever is larger.
#[must_use]
pub fn drainage_area(tree: &super::tree::Tree, area: &[Gf], water: &[Gf], rain: &[Gf]) -> Vec<f64> {
    let qw = super::tree::accumulate(tree, water);
    super::tree::accumulate(tree, area)
        .iter()
        .enumerate()
        .map(|(p, a)| {
            let by_water = if rain[p] > Gf::ZERO {
                (qw[p] / rain[p]).to_f64()
            } else {
                0.0
            };
            greater(a.to_f64(), by_water)
        })
        .collect()
}

/// ★ THE FLOWS THROUGH EACH POINT (B339, [`Flows`]), m³/s: each point's own water (m³ a body year) shaped by its node's seasons
/// (`node_of` each point's node), each season accumulated down the tree (its order downstream first); the wettest season's flow, the
/// seasons' mean and the driest season's, with each point's node's soil.
#[must_use]
pub fn seasonal_flows(
    tree: &super::tree::Tree,
    own_m3_yr: &[Gf],
    node_of: &dyn Fn(usize) -> Option<u32>,
    laws: &RiverLaws<'_>,
) -> Flows {
    let n = own_m3_yr.len();
    // ★ (B381, the solve's speed) Each node's seasons and soil read once and kept in one table, each point its row's index (before: a
    // copy of its node's seasons a point); the seasons' flows side by side a point, each season summed down the tree in the
    // same order, so the same words.
    let mut index: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    let mut table: Vec<(Option<Vec<f64>>, f64)> = Vec::new();
    let mut soil_m = vec![0.0f64; n];
    let row: Vec<Option<usize>> = (0..n)
        .map(|p| {
            let node = node_of(p)?;
            let k = *index.entry(node).or_insert_with(|| {
                table.push((laws.seasons.factors(node), laws.seasons.soil_m(node)));
                table.len() - 1
            });
            soil_m[p] = table[k].1;
            Some(k)
        })
        .collect();
    let seasons = table
        .iter()
        .filter_map(|(f, _)| f.as_ref().map(Vec::len))
        .max()
        .unwrap_or(1);
    let factor = |p: usize, s: usize| -> f64 {
        row[p]
            .and_then(|k| table[k].0.as_ref())
            .and_then(|f| f.get(s).copied())
            .unwrap_or(1.0)
    };
    let mut q = vec![0.0f64; n * seasons];
    for p in 0..n {
        let own = own_m3_yr[p].to_f64();
        for s in 0..seasons {
            q[p * seasons + s] = own * factor(p, s);
        }
    }
    for &c in tree.order.iter().rev() {
        let r = tree.recv[c as usize];
        if r != super::delaunay::NONE {
            let (c, r) = (c as usize * seasons, r as usize * seasons);
            for s in 0..seasons {
                let add = q[c + s];
                q[r + s] += add;
            }
        }
    }
    let year = if laws.year_s > 0.0 { laws.year_s } else { 1.0 };
    let mut peak = vec![0.0f64; n];
    let mut mean = vec![0.0f64; n];
    let mut least = vec![f64::INFINITY; n];
    for p in 0..n {
        for &v in &q[p * seasons..(p + 1) * seasons] {
            peak[p] = greater(peak[p], v);
            least[p] = lesser(least[p], v);
            mean[p] += v;
        }
        peak[p] /= year;
        least[p] /= year;
        mean[p] /= seasons as f64 * year;
    }
    Flows {
        peak,
        mean,
        least,
        soil_m,
    }
}

/// ★ (B381, the solve's speed) A SOLVE'S NODE SEASONS READ ONCE: each of `nodes`' seasons and soil from `inner`, kept for every
/// reading the solve makes (the deltas' flows and the channels' read the same nodes); a node it does not hold is read from `inner`.
pub struct KeptSeasons<'a> {
    inner: &'a dyn NodeSeasons,
    kept: std::collections::BTreeMap<u32, (Option<Vec<f64>>, f64)>,
}

impl<'a> KeptSeasons<'a> {
    /// `inner`'s seasons and soil at each of `nodes`, read on `workers` threads (each node's its own; one: the caller's thread).
    #[must_use]
    pub fn of(inner: &'a dyn NodeSeasons, nodes: &[u32], workers: usize) -> KeptSeasons<'a> {
        let read = |i: usize| (nodes[i], (inner.factors(nodes[i]), inner.soil_m(nodes[i])));
        KeptSeasons {
            inner,
            kept: crate::par::map_shared(nodes.len(), workers, read)
                .into_iter()
                .collect(),
        }
    }
}

impl NodeSeasons for KeptSeasons<'_> {
    fn factors(&self, node: u32) -> Option<Vec<f64>> {
        match self.kept.get(&node) {
            Some((f, _)) => f.clone(),
            None => self.inner.factors(node),
        }
    }

    fn soil_m(&self, node: u32) -> f64 {
        self.kept
            .get(&node)
            .map_or_else(|| self.inner.soil_m(node), |&(_, z)| z)
    }
}

/// Water's kinematic viscosity, m²/s (Lamb & Venditti 2016's).
pub const KINEMATIC_VISCOSITY: f64 = 1.0e-6;
/// ★ D84 over D50 on a river bed: 2.35, Lamb & Venditti 2016's D90/D50 = 3 read on a lognormal bed (a NAMED calibration; Attal et al.
/// 2015's surface samples' median 2.28). No process law gives it short of Parker 1990's surface transport.
pub const D84_OVER_D50: f64 = 2.35;

/// ★ A GRAIN'S SETTLING VELOCITY (Ferguson & Church 2004, sieve sizes: `w_s = RgD²/(C1·ν + √(0.75·C2·RgD³))`, C1 18, C2 1).
fn settling_m_s(d: f64, g_m_s2: f64) -> f64 {
    let rg = SUBMERGED_DENSITY * g_m_s2;
    rg * d * d / (18.0 * KINEMATIC_VISCOSITY + g(0.75 * rg * d * d * d).sqrt().to_f64())
}

/// A grain's particle Reynolds number `√(RgD)·D/ν`.
fn particle_reynolds(d: f64, g_m_s2: f64) -> f64 {
    g(SUBMERGED_DENSITY * g_m_s2 * d).sqrt().to_f64() * d / KINEMATIC_VISCOSITY
}

/// ★ THE CRITICAL SHIELDS NUMBER of a bed's median (Brownlie's curve as Parker 2003 states it: `0.5·(0.22·Re_p^−0.6 +
/// 0.06·10^(−7.7·Re_p^−0.6))`).
fn critical_shields(d: f64, g_m_s2: f64) -> f64 {
    critical_shields_ln10(d, g_m_s2, g(10.0).ln_fine().to_f64())
}

/// [`critical_shields`] with `ln 10` given (the bisections read it once a call, ruling B353: the same value, so the same bytes).
fn critical_shields_ln10(d: f64, g_m_s2: f64, ln10: f64) -> f64 {
    let x = pow(particle_reynolds(d, g_m_s2), -0.6);
    0.5 * (0.22 * x + 0.06 * g(-7.7 * x * ln10).exp_fine().to_f64())
}

/// ★ THE BED'S GRAIN BY ITS BANKFULL SHEAR VELOCITY (Lamb & Venditti 2016, GRL 43:3777): D90 the largest grain the bankfull flow
/// moves (`u*² = f·R·g·D90·τ*_c50·(D90/D50)^−γ`, f 1.5, γ 0.9, D90/D50 3), D10 the largest the flow carries as wash load (three
/// times Niño 2003's onset of suspension, `u*/w_s = 21.2·Re_p^−1.2` under Re_p 27.3, 0.4 over), the median their geometric mean;
/// D84 [`D84_OVER_D50`] × it. Gravity enters through every term: the same flow keeps coarser grains on a weaker body. `None` for
/// no shear.
#[must_use]
pub fn bed_of_shear(u_star_m_s: f64, g_m_s2: f64) -> Option<Bed> {
    if !(u_star_m_s > 0.0 && g_m_s2 > 0.0) {
        return None;
    }
    bed_of_shear_by(u_star_m_s, &ShearLaw::of(g_m_s2))
}

/// ★ (B381, the solve's speed) THE BED LAW'S WORDS ON ONE BODY ([`bed_of_shear`]): every word the bed reads that no shear moves —
/// the brackets' logarithms, the motion's balance's constant, the wash load's two crossings' grains, and each balance's part
/// without the shear at the brackets' ends — taken once a body (once a solve's channels) where they were taken at every channel
/// point. The same words in the same order, so the same bed. Before: ten fenced functions a bed for the constants, and up to six of
/// a bed's ~22 readings of the two balances at ends no shear moves (a sand bed reads its bed ~6 times a channel point, MEASURED on
/// the savanna tile 5:87:98: 1.06 million beds for 163 000 channels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShearLaw {
    g_m_s2: f64,
    ln_lo: f64,
    ln_hi: f64,
    ln10: f64,
    /// The motion's constant `ln(1.5·Rg·3^−0.9)`, and its balance less the shear's at the bracket's ends.
    ln_moved: f64,
    motion_lo: f64,
    motion_hi: f64,
    /// The wash load's crossings' grains (logarithms): Reynolds number 27.3 and its balance's peak.
    ln_d27: f64,
    ln_peak: f64,
    /// The wash load's balance less the shear's at the bracket's ends and at the two grains.
    wash_lo: f64,
    wash_hi: f64,
    wash_d27: f64,
    wash_peak: f64,
}

impl ShearLaw {
    /// The bed law's words under gravity `g_m_s2`.
    #[must_use]
    pub fn of(g_m_s2: f64) -> ShearLaw {
        let ln_lo = g(1.0e-6).ln_fine().to_f64();
        let ln_hi = g(10.0).ln_fine().to_f64();
        let ln10 = g(10.0).ln_fine().to_f64();
        let rg = SUBMERGED_DENSITY * g_m_s2;
        let ln_moved = ln_or_floor(1.5 * rg * pow(3.0, -0.9));
        let ln_d27 = 2.0 / 3.0 * ln_or_floor(27.3 * KINEMATIC_VISCOSITY / g(rg).sqrt().to_f64());
        let ln_peak = 2.0 / 3.0
            * ln_or_floor(3.6 * KINEMATIC_VISCOSITY / (1.3 * g(0.75 * rg).sqrt().to_f64()));
        let mut law = ShearLaw {
            g_m_s2,
            ln_lo,
            ln_hi,
            ln10,
            ln_moved,
            motion_lo: 0.0,
            motion_hi: 0.0,
            ln_d27,
            ln_peak,
            wash_lo: 0.0,
            wash_hi: 0.0,
            wash_d27: 0.0,
            wash_peak: 0.0,
        };
        (law.motion_lo, law.motion_hi) = (law.motion(ln_lo), law.motion(ln_hi));
        (law.wash_lo, law.wash_hi) = (law.wash(ln_lo), law.wash(ln_hi));
        (law.wash_d27, law.wash_peak) = (law.wash(ln_d27), law.wash(ln_peak));
        law
    }

    /// The motion's balance at the grain `exp(x)` less the shear's (`ln(1.5·Rg·D90·τ*_c50·3^−0.9)`, [`motion_bound`]).
    fn motion(&self, x: f64) -> f64 {
        let d = g(x).exp_fine().to_f64();
        self.ln_moved + x + ln_or_floor(critical_shields_ln10(d / 3.0, self.g_m_s2, self.ln10))
    }

    /// The wash load's balance at the grain `exp(x)` less the shear's (`ln(3·onset·w_s)`, [`wash_bound`]).
    fn wash(&self, x: f64) -> f64 {
        let d = g(x).exp_fine().to_f64();
        let re = particle_reynolds(d, self.g_m_s2);
        let onset = if re < 27.3 { 21.2 * pow(re, -1.2) } else { 0.4 };
        ln_or_floor(3.0 * onset * settling_m_s(d, self.g_m_s2))
    }
}

/// [`bed_of_shear`] by the body's [`ShearLaw`].
#[must_use]
pub fn bed_of_shear_by(u_star_m_s: f64, law: &ShearLaw) -> Option<Bed> {
    if !(u_star_m_s > 0.0 && law.g_m_s2 > 0.0) {
        return None;
    }
    // ★ THE BOUNDS BY THE ROOT FINDER (ruling B354), in logarithms (each balance near a power of the grain): D90 where the motion's
    // balance meets the bankfull shear ([`motion_bound`]), D10 the wash load's bound ([`wash_bound`]); the same balances and brackets
    // as the forty-four-step bisections they replace, each checked against a dense scan of the law's words.
    let d90 = motion_bound(u_star_m_s, law);
    let d10 = lesser(wash_bound(u_star_m_s, law), d90);
    let d50 = g(d10 * d90).sqrt().to_f64();
    Some(Bed {
        d50_m: d50,
        d84_m: D84_OVER_D50 * d50,
    })
}

/// ★ D90, THE LARGEST GRAIN THE BANKFULL FLOW MOVES (ruling B354; Lamb & Venditti 2016): where the motion's balance
/// `1.5·Rg·D90·τ*_c50·3^−0.9` (its median a third of it, Brownlie's τ*_c) meets the shear's `u*²` — rising in the grain (the grain's
/// weight outgrows the hiding: the balance's logarithmic slope 1 + that of τ*_c, at least 0.1), so one crossing, found in logarithms.
fn motion_bound(u_star_m_s: f64, law: &ShearLaw) -> f64 {
    let ln_u2 = 2.0 * ln_or_floor(u_star_m_s);
    g(rising_root_from(
        (law.ln_lo, law.motion_lo - ln_u2),
        (law.ln_hi, law.motion_hi - ln_u2),
        |x| law.motion(x) - ln_u2,
        ROOT_TOL_LN,
    ))
    .exp_fine()
    .to_f64()
}

/// ★ D10, THE BOUND OF THE WASH LOAD (ruling B354; Lamb & Venditti 2016 as B339 states it): every grain finer than D10 the flow keeps
/// in suspension. The wash load's balance `3·onset·w_s` (Niño 2003's onset, Ferguson & Church's settling) is not monotone in the
/// grain: under the onset's Reynolds number 27.3 it rises as `d^0.2` to a peak and falls as `d^−1.3`, over it it rises — so the flow
/// may carry the fine grains, drop a middle band and carry coarser ones again; the bisection it replaces took whichever crossing its
/// halving path met. D10 is the FIRST crossing from the fine end: under the peak where the peak passes the flow, else over the grain
/// of Reynolds number 27.3. Both grains in closed form: the peak where the balance's logarithmic slope is nought,
/// `d^1.5 = 3.6ν / (1.3·√(0.75·Rg))`, and `√(Rg)·d^1.5/ν = 27.3`. MEASURED: the bisection's choice met Lamb & Venditti's jump from
/// gravel to sand near 0.1 m/s on Earth (the test below); the last crossing did not (a 2.4 mm median at 0.06 m/s).
fn wash_bound(u_star_m_s: f64, law: &ShearLaw) -> f64 {
    let exp = |x: f64| g(x).exp_fine().to_f64();
    let ln_u = ln_or_floor(u_star_m_s);
    let balance = |x: f64| law.wash(x) - ln_u;
    let (ln_lo, ln_hi, ln_d27, ln_peak) = (law.ln_lo, law.ln_hi, law.ln_d27, law.ln_peak);
    if law.wash_lo - ln_u > 0.0 {
        // Nothing carried at the fine end: the bracket's low end.
        return exp(ln_lo);
    }
    let inside = |x: f64| x > ln_lo && x < ln_hi;
    let x = if ln_peak < ln_d27 && inside(ln_peak) && law.wash_peak - ln_u > 0.0 {
        // The peak passes the flow: the first crossing on the rising branch under it.
        rising_root_from(
            (ln_lo, law.wash_lo - ln_u),
            (ln_peak, law.wash_peak - ln_u),
            balance,
            ROOT_TOL_LN,
        )
    } else if ln_peak < ln_d27 && inside(ln_d27) {
        // Under the peak nothing is dropped: the first crossing over the grain of Reynolds number 27.3.
        rising_root_from(
            (ln_d27, law.wash_d27 - ln_u),
            (ln_hi, law.wash_hi - ln_u),
            balance,
            ROOT_TOL_LN,
        )
    } else {
        rising_root_from(
            (ln_lo, law.wash_lo - ln_u),
            (ln_hi, law.wash_hi - ln_u),
            balance,
            ROOT_TOL_LN,
        )
    };
    exp(x)
}

/// The stage's tolerance in the water's surface (a micrometre; the bisection's last bracket was ~10⁻⁷ of its range).
const STAGE_TOL_M: f64 = 1.0e-6;
/// The friction slope's tolerance on its logarithm (10⁻⁷: finer than the bisection's 1.4 · 10⁻⁶).
const SLOPE_TOL_LN: f64 = 1.0e-7;

/// The root finder's tolerance on a logarithm (10⁻⁹: the bisections' last bracket was 10⁻¹² for the grain, 1.4 · 10⁻⁶ for the slope).
const ROOT_TOL_LN: f64 = 1.0e-9;

/// ★ THE BANK'S CRITICAL STRESS (Pa; ruling B342): Dunne & Jerolmack 2020's one value for every fine-grained river's cohesive bank
/// (their laboratory's sand–kaolinite mixtures 6–9 Pa; the field's 3–10 Pa; the Mullica's measured bank toe 4.5 Pa) — a NAMED Earth
/// calibration (no law gives a bank's mud share in this world yet); a material stress, so the same on every body.
pub const BANK_CRITICAL_STRESS_PA: f64 = 8.0;
/// The threshold channel's excess over its lining's critical stress (Parker 1978's `1 + ε`, ε 0.2; Dunne & Jerolmack 2020).
pub const THRESHOLD_EXCESS: f64 = 1.2;
/// The fine-grained rivers' dimensionless Chézy `U/u*` (Dunne & Jerolmack 2020's mean over their fine rivers, D50 < 1 cm), named.
pub const FINE_CHEZY: f64 = 11.12;
/// Water's density (kg/m³).
pub const WATER_DENSITY: f64 = 1_000.0;

/// The critical stress (Pa) of a bed of median `d` (Shields: `τ*c·(ρs − ρ)·g·d`, Brownlie's `τ*c`).
#[must_use]
pub fn bed_critical_stress_pa(d: f64, g_m_s2: f64) -> f64 {
    critical_shields(d, g_m_s2) * SUBMERGED_DENSITY * WATER_DENSITY * g_m_s2 * d
}

/// ★ THE THRESHOLD-LIMITED CHANNEL (Dunne & Jerolmack 2020, Sci. Adv. 6:eabc1505; Phillips et al. 2022 Box 2; ruling B342): a channel
/// lined by a material of critical stress `tau_c` (Pa) holds its bankfull shear at [`THRESHOLD_EXCESS`] × it — the depth
/// `H = 1.2τc/(ρgS)`, the mean speed `U = C·√(1.2τc/ρ)` ([`FINE_CHEZY`]), the width `W = Q/(UH)`. Gravity explicit.
#[must_use]
pub fn threshold_channel(q_bf_m3_s: f64, slope: f64, g_m_s2: f64, tau_c: f64) -> Bankfull {
    let tau = THRESHOLD_EXCESS * tau_c;
    let depth = tau / (WATER_DENSITY * g_m_s2 * slope);
    let speed = FINE_CHEZY * g(tau / WATER_DENSITY).sqrt().to_f64();
    Bankfull {
        width_m: q_bf_m3_s / (speed * depth),
        depth_m: depth,
        extrapolated: false,
    }
}

/// ★ THE BANK-LIMITED VARIANT (B342's bench; DROPPED by B343 — 91 % of the savanna's links slots narrower than three depths): the
/// bed-limited channel ([`channel_and_bed`]); where that bed is weaker than a cohesive bank ([`BANK_CRITICAL_STRESS_PA`] over its
/// Shields stress) the threshold channel at the bank's stress ([`threshold_channel`]), its bed Lamb & Venditti's at that shear (Dunne &
/// Jerolmack 2020). `None` for no flow or no slope.
#[must_use]
pub fn channel_and_bed_banks(q_bf_m3_s: f64, slope: f64, g_m_s2: f64) -> Option<(Bankfull, Bed)> {
    let (channel, bed) = channel_and_bed(q_bf_m3_s, slope, g_m_s2)?;
    if bed_critical_stress_pa(bed.d50_m, g_m_s2) >= BANK_CRITICAL_STRESS_PA {
        return Some((channel, bed));
    }
    let u_star = g(THRESHOLD_EXCESS * BANK_CRITICAL_STRESS_PA / WATER_DENSITY)
        .sqrt()
        .to_f64();
    Some((
        threshold_channel(q_bf_m3_s, slope, g_m_s2, BANK_CRITICAL_STRESS_PA),
        bed_of_shear(u_star, g_m_s2)?,
    ))
}

/// ★ THE CHANNEL AND ITS BED (rulings B339–B343): the bed-limited bankfull channel of the formative discharge at the reach's slope with
/// the bed its bankfull shear gives ([`bed_of_shear`]), iterated to agree (the gravel form's depth needs no grain; the sand form's
/// does). `None` for no flow or no slope.
#[must_use]
pub fn channel_and_bed(q_bf_m3_s: f64, slope: f64, g_m_s2: f64) -> Option<(Bankfull, Bed)> {
    if !(q_bf_m3_s > 0.0 && slope > 0.0) {
        return None;
    }
    channel_and_bed_by(q_bf_m3_s, slope, &ShearLaw::of(g_m_s2))
}

/// [`channel_and_bed`] by the body's [`ShearLaw`] (ruling B381: its words taken once a solve's channels).
#[must_use]
pub fn channel_and_bed_by(q_bf_m3_s: f64, slope: f64, law: &ShearLaw) -> Option<(Bankfull, Bed)> {
    if !(q_bf_m3_s > 0.0 && slope > 0.0) {
        return None;
    }
    let g_m_s2 = law.g_m_s2;
    let mut bed = Bed {
        d50_m: 0.03,
        d84_m: D84_OVER_D50 * 0.03,
    };
    let mut channel = bankfull(q_bf_m3_s, bed, g_m_s2);
    // ★ THE LAST SHEAR'S BED KEPT (ruling B353, the law's speed): a gravel channel's depth needs no grain, so its second round reads
    // the very same shear (bit for bit) and [`bed_of_shear`], a pure function of it, the very same bed — read, not solved again.
    let mut last: Option<(u64, Bed)> = None;
    for _ in 0..12 {
        let u_star = g(g_m_s2 * channel.depth_m * slope).sqrt().to_f64();
        let next = match last {
            Some((bits, kept)) if bits == u_star.to_bits() => kept,
            _ => bed_of_shear_by(u_star, law)?,
        };
        last = Some((u_star.to_bits(), next));
        let settled = (next.d50_m - bed.d50_m).abs() <= 1.0e-6 * bed.d50_m;
        bed = next;
        channel = bankfull(q_bf_m3_s, bed, g_m_s2);
        // The gravel form's depth needs no grain, so a gravel bed agrees at once; a sand bed within a few rounds.
        if settled {
            break;
        }
    }
    Some((channel, bed))
}

/// The parabolic section at a stage `y` over its thalweg: its wetted width and area (past the bank the width holds).
pub(crate) fn section(channel: Bankfull, y: f64) -> (f64, f64) {
    let peak = PARABOLA_PEAK * channel.depth_m;
    let wetted = channel.width_m * g(lesser(y / greater(peak, 1.0e-9), 1.0)).sqrt().to_f64();
    (wetted, 2.0 / 3.0 * wetted * y)
}

/// ★ THE FRICTION SLOPE: the slope at which the bed's resistance law carries `q_m3_s` at the stage `y` (bisection on the
/// logarithm of the slope, 10⁻⁹ to 10).
fn friction_slope(q_m3_s: f64, y: f64, channel: Bankfull, bed: Bed, g_m_s2: f64) -> f64 {
    let (wetted, area) = section(channel, y);
    if !(area > 0.0 && wetted > 0.0) {
        return 10.0;
    }
    let (h, unit) = (area / wetted, q_m3_s / wetted);
    // ★ ON GRAVEL BY THE LAW'S OWN ONE-NUMBER FORM (ruling B357 (B)): [`gravel_friction_slope`].
    if !bed.sand() {
        return gravel_friction_slope(unit, q_m3_s / area, bed.d84_m, g_m_s2);
    }
    // ★ ON SAND BY ITS REGIMES (ruling B357 (B)): Engelund & Hansen's skin carries the whole stress on a plane bed (θ under 0.0644 or
    // over 2.436, where `0.06 + 0.4θ²` passes `θ`), so there the law is `U = C0·√(g·h·S)`, `C0` the skin's log law at the whole
    // depth — the slope in closed form; between them the dunes, the root finder (B354's) on that narrower bracket. The law dips where
    // the dunes form (their form drag), so a discharge can be carried at up to three slopes: THE LEAST is taken (the first crossing
    // from the gentle end, as D10's wash bound), where the root finder over the whole bracket took whichever its path met.
    let need = q_m3_s / area;
    let (lo, hi) = (1.0e-9, 10.0);
    let speed = |s: f64| resistance_speed(unit, h, s, bed, g_m_s2);
    let a = h / (SUBMERGED_DENSITY * bed.d50_m);
    let disc = g(1.0 - 4.0 * 0.4 * 0.06).sqrt().to_f64();
    let s1 = lesser(greater((1.0 - disc) / 0.8 / a, lo), hi);
    let s2 = lesser(greater((1.0 + disc) / 0.8 / a, lo), hi);
    let c0 = greater(
        6.0 + 2.5 * ln_or_floor(greater(h / (2.5 * bed.d50_m), 1.0e-6)),
        0.0,
    );
    let plane = |s_lo: f64, s_hi: f64| {
        let s = if c0 > 0.0 {
            let v = need / c0;
            v * v / (g_m_s2 * h)
        } else {
            s_hi
        };
        lesser(greater(s, s_lo), s_hi)
    };
    if need <= speed(s1) {
        return plane(lo, s1);
    }
    if need >= speed(s2) {
        return plane(s2, hi);
    }
    let ln_need = ln_or_floor(need);
    let x = rising_root(
        g(s1).ln_fine().to_f64(),
        g(s2).ln_fine().to_f64(),
        |x| {
            ln_or_floor(resistance_speed(
                unit,
                h,
                g(x).exp_fine().to_f64(),
                bed,
                g_m_s2,
            )) - ln_need
        },
        SLOPE_TOL_LN,
    );
    g(x).exp_fine().to_f64()
}

/// ★ (B381, the solve's speed) Rickenmann & Recking's two constants' logarithms, `ln 1.443` and `ln 43.78`, taken once (the same
/// words [`gravel_friction_slope`] took at every reading).
static GRAVEL_LN: std::sync::LazyLock<(f64, f64)> =
    std::sync::LazyLock::new(|| (g(1.443).ln_fine().to_f64(), g(43.78).ln_fine().to_f64()));

/// ★ THE GRAVEL BED'S FRICTION SLOPE IN ONE DIMENSIONLESS NUMBER (ruling B357 (B), the rivers' numerics; the same law as
/// [`resistance_speed`]): Rickenmann & Recking's `U = w·F(x)`, `w = √(g·S·D84)`, `x = q/(w·D84)`, `F(x) = 1.443·x^0.6·[1 + (x/43.78)^0.8214]^−0.2435`
/// gives `F(x)/x = U·D84/q` — one strictly falling function of `x` alone (its logarithmic slope from −0.4 to −0.6), with the
/// unit discharge `unit_q` (m²/s) and the mean speed `need` (m/s) the stage asks. Newton's method on its logarithm from the shallow
/// asymptote `x^−0.4` (the function concave in `ln x`, so every step lands on the root's far side and never overshoots), then
/// `S = (q/(x·D84))²/(g·D84)`, held to the root finder's bracket (10⁻⁹ to 10). MEASURED before: the root finder's 6–15 readings of
/// the law, each three fenced powers, inside every reading of the stage's own root — a fifth of a land tile's solve.
fn gravel_friction_slope(unit_q: f64, need: f64, d84: f64, g_m_s2: f64) -> f64 {
    let (lo, hi) = (1.0e-9, 10.0);
    let t = need * d84 / unit_q;
    if !(t > 0.0 && t.is_finite()) {
        return lo;
    }
    let ln = |x: f64| g(x).ln_fine().to_f64();
    let exp = |x: f64| g(x).exp_fine().to_f64();
    let (ln_a, ln_c) = *GRAVEL_LN;
    let (n, m, b) = (0.4, 0.8214, 0.2435);
    let ln_t = ln(t);
    let mut y = (ln_a - ln_t) / n;
    for _ in 0..60 {
        let z = m * (y - ln_c);
        let e = exp(z);
        let f = ln_a - n * y - b * ln(1.0 + e) - ln_t;
        let df = -n - b * m * e / (1.0 + e);
        let step = f / df;
        y -= step;
        if step.abs() <= 1.0e-12 {
            break;
        }
    }
    let w = unit_q / (exp(y) * d84);
    lesser(greater(w * w / (g_m_s2 * d84), lo), hi)
}

/// ★ [`friction_slope`] BY THE TWENTY-FOUR-STEP BISECTION it replaced (ruling B354): the reference its tests compare against.
#[cfg(test)]
fn friction_slope_bisected(q_m3_s: f64, y: f64, channel: Bankfull, bed: Bed, g_m_s2: f64) -> f64 {
    let (wetted, area) = section(channel, y);
    if !(area > 0.0 && wetted > 0.0) {
        return 10.0;
    }
    let (h, unit) = (area / wetted, q_m3_s / wetted);
    let need = q_m3_s / area;
    let (mut lo, mut hi) = (g(1.0e-9).ln_fine().to_f64(), g(10.0).ln_fine().to_f64());
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if resistance_speed(unit, h, g(mid).exp_fine().to_f64(), bed, g_m_s2) < need {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    g(0.5 * (lo + hi)).exp_fine().to_f64()
}

/// ★ THE CRITICAL STAGE: the stage at which the flow's Froude number is one (`Q² · w = g · A³`), by bisection.
fn critical_stage(q_m3_s: f64, channel: Bankfull, g_m_s2: f64) -> f64 {
    let (mut lo, mut hi) = (
        0.0f64,
        8.0 * PARABOLA_PEAK * greater(channel.depth_m, 1.0e-3),
    );
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let (w, a) = section(channel, mid);
        if q_m3_s * q_m3_s * w > g_m_s2 * a * a * a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// One reach of a river for the water's surface: its thalweg's height (m), its discharge, its channel, its bed, and the length to
/// the reach downstream of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    pub thalweg_m: f64,
    pub q_m3_s: f64,
    pub channel: Bankfull,
    pub bed: Bed,
    pub link_m: f64,
}

/// ★ THE WATER'S SURFACE ONE STEP UP (gradually varied flow, the standard step: Chow 1959): the surface height at `up` (m) whose
/// specific energy over its thalweg equals the downstream surface `down_surface_m`'s at the reach `down` plus the friction loss
/// over the link at the two stages' mean friction slope — the subcritical root (the stage over the critical); where no subcritical
/// stage balances (a steep reach, its own control), the reach's normal stage at its own slope `slope` (its thalweg's fall over the
/// link). The surface never stands under the thalweg; where the bed rises downstream the water ponds by the same balance.
#[must_use]
pub fn surface_up(down_surface_m: f64, down: Reach, up: Reach, slope: f64, g_m_s2: f64) -> f64 {
    let energy = |r: &Reach, y: f64| {
        let (_, a) = section(r.channel, y);
        let u = r.q_m3_s / greater(a, 1.0e-9);
        r.thalweg_m + y + u * u / (2.0 * g_m_s2)
    };
    let y_down = greater(down_surface_m - down.thalweg_m, 1.0e-6);
    let sf_down = friction_slope(down.q_m3_s, y_down, down.channel, down.bed, g_m_s2);
    let target = energy(&down, y_down);
    let y_c = critical_stage(up.q_m3_s, up.channel, g_m_s2);
    // The balance `E(y) + ½(S_f(y) + S_f,down)·L − target`, decreasing in `y` on the subcritical branch's far side is not assured:
    // walk the subcritical stages from the critical upward for the first root.
    let balance = |y: f64| {
        energy(&up, y)
            - 0.5 * (friction_slope(up.q_m3_s, y, up.channel, up.bed, g_m_s2) + sf_down) * up.link_m
            - target
    };
    let top =
        greater(down_surface_m - up.thalweg_m, y_c) + 4.0 * PARABOLA_PEAK * up.channel.depth_m;
    // ★ (B381, the solve's speed) The balance at the bracket's ends read once: the root finder starts from the readings that chose
    // it (before: both read twice, each a friction slope, itself a root).
    let at_critical = balance(y_c);
    if at_critical < 0.0 {
        let at_top = balance(top);
        if at_top > 0.0 {
            // ★ BY THE ROOT FINDER (ruling B354): the same balance and bracket as the 24-step bisection it replaces, to a micrometre
            // of stage (each step reads the friction slope, itself a root: ~250 resistance readings a link before).
            return up.thalweg_m
                + rising_root_from((y_c, at_critical), (top, at_top), balance, STAGE_TOL_M);
        }
    }
    // No subcritical balance: the reach runs at its own normal stage.
    let normal = mean_stage(
        up.q_m3_s,
        greater(slope, 1.0e-6),
        up.channel,
        up.bed,
        g_m_s2,
    )
    .map_or(y_c, |s| s.thalweg_m);
    up.thalweg_m + normal
}

/// ★ WATER'S SURFACE TENSION, N/m (20 °C; a material's constant, NAMED): the stationary waves' capillary term (B346).
pub const WATER_SURFACE_TENSION_N_M: f64 = 0.0728;
/// ★ THE STATIONARY WAVES' STEEPNESS `k0·σ` (ruling B346; `rivers_sources.md` pass 6): their height has NO law (Dolcetti et al.
/// 2016: "A clear empirical relationship that describes the dependence of σ from the flow characteristics could not be found") —
/// the gravel flume's 0.0175 (Horoshenkov et al. 2013's 16 runs, D50 4.4 mm, read with Nichols et al. 2016; ×/÷ 1.19), a NAMED
/// calibration; the sphere flume's 0.043 (Dolcetti & García Nava 2019) an upper reading.
pub const STATIONARY_STEEPNESS: f64 = 0.0175;

/// ★ THE SURFACE'S SPEED of a mean flow (the log law's depth average, as [`section`] reads it): `U + u*/κ`, `u* = √(g·h·S)` over the
/// section's mean depth `h`, where the water stands at least [`LOG_LAW_LEAST_SUBMERGENCE`] D84 deep; shallower, `U` (stated).
#[must_use]
pub fn surface_speed_m_s(
    mean_m_s: f64,
    mean_depth_m: f64,
    slope: f64,
    d84_m: f64,
    g_m_s2: f64,
) -> f64 {
    if mean_depth_m >= LOG_LAW_LEAST_SUBMERGENCE * d84_m && slope > 0.0 {
        mean_m_s + g(g_m_s2 * mean_depth_m * slope).sqrt().to_f64() / VON_KARMAN
    } else {
        mean_m_s
    }
}

/// `tanh(x)` for `x ≥ 0` under the fence (`(1 − e^{−2x})/(1 + e^{−2x})`, the recipe's exponential).
fn tanh_fenced(x: f64) -> f64 {
    let e = g(-2.0 * x).exp_fine().to_f64();
    (1.0 - e) / (1.0 + e)
}

/// ★ THE STATIONARY WAVES' WAVENUMBER (ruling B346; Dolcetti, Hortobágyi, Perks, Tait & Dervilis 2022, WRR 58, eq. 8, read at
/// source): the gravity–capillary wave that stands still on a sheared current over a bed, `k0·d = [m + (1/F²)(1 + B)/B]·tanh(k0·d)`,
/// `B = ρg/(k²γ)`, `F = U0/√(g·d)`, the shear `m = 2(1 − α)` (`α` the mean speed over the surface's), `U0` the surface speed, `d`
/// the depth — the smallest root (the gravity branch). `None` where none stands: under `c_min = (4gγ/ρ)^¼` (0.23 m/s on Earth: the
/// surface's patterns are then only the turbulence's, about a depth across, Dolcetti 2016) or at a supercritical surface (`F ≥ 1`:
/// no wave with its crest across the flow, Muraro et al. 2021 eq. 4).
///
/// **Example.** The mountain gully's stream, 0.33 m deep at its thalweg (0.22 m the section's mean) at 1.07 m/s over gravel, its
/// surface ~1.4 m/s: a stationary wave ~1 m long (the research's 0.90–1.12 m).
#[must_use]
pub fn stationary_wavenumber(
    depth_m: f64,
    surface_m_s: f64,
    shear: f64,
    g_m_s2: f64,
    gamma_n_m: f64,
) -> Option<f64> {
    if (depth_m <= 0.0) | (surface_m_s <= 0.0) | (g_m_s2 <= 0.0) {
        return None;
    }
    let u2 = surface_m_s * surface_m_s;
    if u2 >= g_m_s2 * depth_m {
        return None;
    }
    // f(k) = k·d − [m + g·d/U0² + d·k²·γ/(ρ·U0²)]·tanh(k·d): negative near nought (subcritical), and positive somewhere only
    // past c_min. The first sign change on a geometric scan, then bisection.
    let f = |k: f64| {
        k * depth_m
            - (shear + g_m_s2 * depth_m / u2 + depth_m * k * k * gamma_n_m / (WATER_DENSITY * u2))
                * tanh_fenced(k * depth_m)
    };
    let (mut lo, mut k) = (1.0e-3 / depth_m, 1.0e-3 / depth_m);
    let mut hi = None;
    for _ in 0..400 {
        k *= 1.05;
        if f(k) > 0.0 {
            hi = Some(k);
            break;
        }
        lo = k;
        if k > 1.0e5 {
            break;
        }
    }
    let mut hi = hi?;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

#[cfg(test)]
mod tests {
    /// ★ THE ROOT FINDER AGREES WITH THE BISECTIONS IT REPLACED (ruling B354): the bed's grain over four decades of bankfull shear
    /// on three gravities, and the friction slope over sand and gravel beds, flows and stages, within the bisections' own last bracket.
    #[test]
    fn the_root_finder_agrees_with_the_bisections() {
        for &gm in &[9.81, 3.71, 1.35] {
            let (ln_lo, ln_hi) = (ln_or_floor(1.0e-6), ln_or_floor(10.0));
            for i in 0..=40 {
                let u = 1.0e-4 * pow(10.0, f64::from(i) / 10.0);
                // D10 against a dense scan of the law's words: the bound of the wash load.
                let carried = |d: f64| {
                    let re = particle_reynolds(d, gm);
                    let onset = if re < 27.3 { 21.2 * pow(re, -1.2) } else { 0.4 };
                    u >= 3.0 * onset * settling_m_s(d, gm)
                };
                // The first grain from the fine end the flow no longer carries.
                let scan = (0..=200_000)
                    .map(|k| {
                        g(ln_lo + (ln_hi - ln_lo) * f64::from(k) / 200_000.0)
                            .exp_fine()
                            .to_f64()
                    })
                    .find(|&d| !carried(d))
                    .unwrap_or(10.0);
                let d10 = wash_bound(u, &ShearLaw::of(gm));
                // D90 against a dense scan: the first grain the flow no longer moves.
                let moved = |d: f64| {
                    1.5 * SUBMERGED_DENSITY
                        * gm
                        * d
                        * critical_shields(d / 3.0, gm)
                        * pow(3.0, -0.9)
                        <= u * u
                };
                let scan90 = (0..=200_000)
                    .map(|k| {
                        g(ln_lo + (ln_hi - ln_lo) * f64::from(k) / 200_000.0)
                            .exp_fine()
                            .to_f64()
                    })
                    .find(|&d| !moved(d))
                    .unwrap_or(10.0);
                let d90 = motion_bound(u, &ShearLaw::of(gm));
                assert!(
                    (d90 / scan90 - 1.0).abs() < 2.0e-4,
                    "D90 u* {u} g {gm}: {d90} vs the scan's {scan90}"
                );
                assert!(
                    (d10 / scan - 1.0).abs() < 2.0e-4,
                    "D10 u* {u} g {gm}: {d10} vs the scan's {scan}"
                );
            }
        }
        for &d50 in &[2.0e-4, 1.0e-3, 0.02, 0.08] {
            let bed = Bed {
                d50_m: d50,
                d84_m: D84_OVER_D50 * d50,
            };
            for &q in &[0.05, 2.0, 80.0, 3000.0] {
                let channel = bankfull(q, bed, 9.81);
                for k in 1..=6 {
                    let y = channel.depth_m * PARABOLA_PEAK * f64::from(k) / 4.0;
                    let (a, b) = (
                        friction_slope(q, y, channel, bed, 9.81),
                        friction_slope_bisected(q, y, channel, bed, 9.81),
                    );
                    assert!(
                        (a / b - 1.0).abs() < 4.0e-6,
                        "d50 {d50} q {q} y {y}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// ★ B346: the stationary waves by Dolcetti 2022 eq. 8 — the gully's stream (gravel, fast) carries ~1 m waves; the savanna's slow
    /// creek and a supercritical sheet none; the deep limit within a part in a hundred of Teixeira's `λ0 = 2πd·F²/(1 + mF²)`.
    #[test]
    fn a_fast_stream_carries_stationary_waves_and_a_slow_creek_none() {
        let g = 9.81;
        let d = 2.0 / 3.0 * 0.33;
        // (0.22 m over a D84 of 94 mm is under four grains: the log law does not hold, the surface the mean; over finer gravel
        // it runs faster.)
        let u0 = surface_speed_m_s(1.07, d, 0.02, 2.35 * 0.04, g);
        assert!((u0 - 1.07).abs() < 1.0e-12);
        assert!(surface_speed_m_s(1.07, d, 0.02, 2.35 * 0.015, g) > 1.2);
        let m = 2.0 * (1.0 - 1.07 / u0);
        let k = stationary_wavenumber(d, u0, m, g, WATER_SURFACE_TENSION_N_M).expect("waves");
        let lambda = std::f64::consts::TAU / k;
        assert!(
            (0.6..=1.4).contains(&lambda),
            "the gully's wavelength {lambda} m"
        );
        // The savanna's creek: 0.2 m/s under c_min (0.23 m/s).
        assert_eq!(
            stationary_wavenumber(0.13, 0.2, 0.0, g, WATER_SURFACE_TENSION_N_M),
            None
        );
        // Supercritical: none.
        assert_eq!(
            stationary_wavenumber(0.05, 1.0, 0.0, g, WATER_SURFACE_TENSION_N_M),
            None
        );
        // Deep and gravity-led (no capillarity): λ0 = 2πd·F²/(1 + mF²), Teixeira 2019 (the paper's eq. 9).
        let (dd, uu, mm) = (2.0, 2.0, 0.34);
        let kk = stationary_wavenumber(dd, uu, mm, g, 0.0).expect("deep waves");
        let f2 = uu * uu / (g * dd);
        let want = std::f64::consts::TAU * dd * f2 / (1.0 + mm * f2);
        assert!(
            (std::f64::consts::TAU / kk / want - 1.0).abs() < 0.01,
            "{} against {want}",
            std::f64::consts::TAU / kk
        );
    }

    use super::*;

    const EARTH: f64 = 9.807;

    /// Two nodes' seasons: node 10 wet then dry on half a metre of soil, node 11 one season on bare rock.
    struct TwoNodes;

    impl NodeSeasons for TwoNodes {
        fn factors(&self, node: u32) -> Option<Vec<f64>> {
            match node {
                10 => Some(vec![2.0, 0.0]),
                11 => Some(vec![1.0]),
                _ => None,
            }
        }

        fn soil_m(&self, node: u32) -> f64 {
            if node == 10 { 0.5 } else { 0.0 }
        }
    }

    /// ★ (B381) THE SEASONS' FLOWS: each point's own water by its node's seasons (a point with no node, a node with no seasons or a
    /// season it does not state: one), each season summed down the tree; the wettest, the mean and the driest over the year. The
    /// nodes' seasons kept once read the same flows, on any number of threads, and a node not kept is read from its source.
    #[test]
    fn the_seasons_flows_sum_each_season_down_the_tree() {
        let tree = super::super::tree::Tree {
            order: vec![0, 1, 2, 3],
            recv: vec![super::super::delaunay::NONE, 0, 1, 1],
            link: vec![Gf::ZERO, Gf::ONE, Gf::ONE, Gf::ONE],
            flooded: false,
        };
        let own: Vec<Gf> = [1.0, 2.0, 3.0, 4.0].iter().map(|&x| g(x)).collect();
        let node_of = |p: usize| [None, Some(10), Some(11), Some(10)][p];
        let laws = RiverLaws {
            seasons: &TwoNodes,
            year_s: 2.0,
        };
        let f = seasonal_flows(&tree, &own, &node_of, &laws);
        assert_eq!(f.peak, vec![8.0, 7.5, 1.5, 4.0]);
        assert_eq!(f.least, vec![2.0, 1.5, 1.5, 0.0]);
        assert_eq!(f.mean, vec![5.0, 4.5, 1.5, 2.0]);
        assert_eq!(f.soil_m, vec![0.0, 0.5, 0.0, 0.5]);
        // A year of no length reads as one.
        let unit = seasonal_flows(
            &tree,
            &own,
            &node_of,
            &RiverLaws {
                seasons: &TwoNodes,
                year_s: 0.0,
            },
        );
        assert_eq!(unit.peak, vec![16.0, 15.0, 3.0, 8.0]);
        for workers in [1, 3] {
            let kept = KeptSeasons::of(&TwoNodes, &[10], workers);
            assert_eq!(kept.factors(10), Some(vec![2.0, 0.0]));
            assert_eq!((kept.factors(11), kept.soil_m(11)), (Some(vec![1.0]), 0.0));
            assert_eq!(kept.soil_m(10), 0.5);
            let by_kept = seasonal_flows(
                &tree,
                &own,
                &node_of,
                &RiverLaws {
                    seasons: &kept,
                    year_s: 2.0,
                },
            );
            assert_eq!(
                (by_kept.peak, by_kept.mean, by_kept.least, by_kept.soil_m),
                (
                    f.peak.clone(),
                    f.mean.clone(),
                    f.least.clone(),
                    f.soil_m.clone()
                )
            );
        }
    }

    /// ★ (B381) The bed law's words taken once a body give the bed and the channel the law gives at every point.
    #[test]
    fn the_bed_laws_words_once_a_body_give_the_same_beds() {
        for &gm in &[EARTH, 3.71] {
            let law = ShearLaw::of(gm);
            for &u in &[0.004, 0.03, 0.1, 0.3, 2.0] {
                assert_eq!(bed_of_shear_by(u, &law), bed_of_shear(u, gm));
            }
            assert_eq!(bed_of_shear_by(0.0, &law), None);
            assert_eq!(
                channel_and_bed_by(3.0, 0.002, &law),
                channel_and_bed(3.0, 0.002, gm)
            );
            assert_eq!(channel_and_bed_by(0.0, 0.002, &law), None);
        }
        assert_eq!(bed_of_shear_by(0.1, &ShearLaw::of(0.0)), None);
    }

    /// ★ LAMB & VENDITTI'S BED: on Earth the median jumps from gravel to sand near a bankfull shear velocity of 0.1 m/s (their
    /// 0.08–0.12 band: ≥ 4 mm at 0.14, ≤ 2 mm at 0.06); a stronger flow keeps a coarser bed; a weaker gravity a coarser bed at the
    /// same shear; D84 2.35 × D50.
    #[test]
    fn the_bed_jumps_from_gravel_to_sand_near_a_tenth_of_a_metre_a_second() {
        let strong = bed_of_shear(0.14, EARTH).expect("a bed");
        let weak = bed_of_shear(0.06, EARTH).expect("a bed");
        assert!(strong.d50_m >= 0.004, "{strong:?}");
        assert!(weak.d50_m <= 0.002, "{weak:?}");
        assert!(bed_of_shear(0.3, EARTH).expect("a bed").d50_m > strong.d50_m);
        assert!(bed_of_shear(0.14, 3.71).expect("a bed").d50_m > strong.d50_m);
        assert!((strong.d84_m / strong.d50_m - D84_OVER_D50).abs() < 1.0e-12);
        assert!(bed_of_shear(0.0, EARTH).is_none());
        let (channel, bed) = channel_and_bed(1.0, 0.01, EARTH).expect("a channel");
        assert!(channel.width_m > 0.0 && bed.d50_m > 0.0);
    }

    /// ★ THE WATER'S SURFACE: a long uniform gravel reach settles to its normal stage from either a deep or a shallow downstream
    /// level; a flat reach behind a level ponds to it (the friction loss nearly nil); a steep reach runs at its own normal stage.
    #[test]
    fn the_surface_walks_up_to_the_normal_stage_and_ponds_on_the_flat() {
        let bed = Bed {
            d50_m: 0.030,
            d84_m: 0.060,
        };
        let channel = bankfull(1.0, bed, EARTH);
        let slope = 0.001;
        let normal = mean_stage(0.5, slope, channel, bed, EARTH)
            .expect("a stage")
            .thalweg_m;
        for start in [normal + 0.5, normal * 0.98] {
            let (mut z, mut ws) = (0.0f64, start);
            for _ in 0..400 {
                let down = Reach {
                    thalweg_m: z,
                    q_m3_s: 0.5,
                    channel,
                    bed,
                    link_m: 16.0,
                };
                let up = Reach {
                    thalweg_m: z + slope * 16.0,
                    ..down
                };
                ws = surface_up(ws, down, up, slope, EARTH);
                z = up.thalweg_m;
            }
            assert!(
                (ws - z - normal).abs() < 0.02 * normal + 1.0e-3,
                "{start}: {} against {normal}",
                ws - z
            );
        }
        // A flat bed behind a lake 2 m over it: the surface stands at the lake's level.
        let flat = Reach {
            thalweg_m: 0.0,
            q_m3_s: 0.5,
            channel,
            bed,
            link_m: 16.0,
        };
        let ws = surface_up(2.0, flat, flat, 0.0, EARTH);
        assert!((ws - 2.0).abs() < 0.01, "{ws}");
        // A steep reach (20 %) with the water low downstream: its own normal stage.
        let steep = Reach {
            thalweg_m: 3.2,
            ..flat
        };
        let ws = surface_up(0.05, flat, steep, 0.2, EARTH);
        let n = mean_stage(0.5, 0.2, channel, bed, EARTH)
            .expect("a stage")
            .thalweg_m;
        assert!((ws - 3.2 - n).abs() < 1.0e-6, "{ws}");
    }

    /// ★ PARKER 2007's GRAVEL CHANNEL at the research's own check (D50 30 mm, 1 m³/s: H 0.242 m, B 4.88 m); the sand form at
    /// 0.5 mm; a lower gravity widens and deepens it as the dimensionless law states; nought for no flow.
    #[test]
    fn the_bankfull_channel_is_parkers() {
        let gravel = Bed {
            d50_m: 0.030,
            d84_m: 0.060,
        };
        let b = bankfull(1.0, gravel, 9.81);
        assert!((b.depth_m - 0.242).abs() < 0.003, "{b:?}");
        assert!((b.width_m - 4.88).abs() < 0.05, "{b:?}");
        assert!(b.extrapolated);
        let sand = Bed {
            d50_m: 0.0005,
            d84_m: 0.001,
        };
        let s = bankfull(1.0, sand, 9.81);
        // Q̂ = 5.71·10⁷: Ĥ = 3.01·Q̂^0.321 = 930, B̂ = 0.274·Q̂^0.565 = 6 610.
        assert!(
            sand.sand() && (s.depth_m - 0.465).abs() < 0.003 && (s.width_m - 3.31).abs() < 0.02,
            "{s:?}"
        );
        let moon = bankfull(1.0, gravel, 1.62);
        assert!(moon.width_m > b.width_m && moon.depth_m > b.depth_m);
        assert_eq!(bankfull(0.0, gravel, EARTH).width_m, 0.0);
    }

    /// ★ THE MEAN FLOW'S STAGE carries its discharge by the bed's law (the stage's own area × speed returns it), runs slower
    /// than bankfull, and on a sand bed reads the dune closure.
    #[test]
    fn the_mean_stage_carries_its_discharge() {
        let gravel = Bed {
            d50_m: 0.030,
            d84_m: 0.060,
        };
        let channel = bankfull(1.0, gravel, EARTH);
        let st = mean_stage(0.2, 0.01, channel, gravel, EARTH).expect("a stage");
        let area = 2.0 / 3.0 * st.wetted_m * st.thalweg_m;
        assert!((area * st.mean_m_s - 0.2).abs() < 0.002, "{st:?}");
        assert!(st.thalweg_m < PARABOLA_PEAK * channel.depth_m && st.wetted_m < channel.width_m);
        assert!(st.mean_m_s > 0.1 && st.mean_m_s < 2.0, "{st:?}");
        let sand = Bed {
            d50_m: 0.0005,
            d84_m: 0.001,
        };
        let sc = bankfull(1.0, sand, EARTH);
        let ss = mean_stage(0.2, 0.001, sc, sand, EARTH).expect("a sand stage");
        let a = 2.0 / 3.0 * ss.wetted_m * ss.thalweg_m;
        assert!((a * ss.mean_m_s - 0.2).abs() < 0.002, "{ss:?}");
        assert!(mean_stage(0.2, 0.0, channel, gravel, EARTH).is_none());
    }

    #[test]
    fn the_threshold_channel_reads_the_mullica() {
        // Dunne & Jerolmack 2020's Mullica River: Q_bf 4.5 m³/s, S 0.0008, the bank toe's measured 4.5 Pa; observed W ≈ 5 m, H ≈ 1.2 m.
        let c = threshold_channel(4.5, 0.0008, 9.81, 4.5);
        assert!((c.depth_m - 0.688).abs() < 0.01, "{c:?}");
        assert!((c.width_m - 8.0).abs() < 0.2, "{c:?}");
        // A weaker body: the same flow on the same slope cuts deeper and narrower in proportion to gravity's fall.
        let low = threshold_channel(4.5, 0.0008, 1.62, 4.5);
        assert!(
            low.depth_m > c.depth_m && low.width_m < c.width_m,
            "{low:?}"
        );
    }
}
