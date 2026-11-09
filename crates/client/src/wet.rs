//! ★ THE WET GROUND (ruling B221, the owner: "Go"; B220 step two; `docs/design/DEFERRED.md` D-TERRAIN-17).
//!
//! A 16 m cell's soil stands saturated in a season where its upslope recharge passes what its soil carries down its slope
//! (O'Loughlin 1986; Montgomery & Dietrich 1994; `vd_terrain::substance::soil_wetness`): its index `ln(a/sin θ)` — `a` its
//! upslope area over its width, by steepest descent over its 16 m heights — reaches its node's season threshold
//! `ln(K_s·z/q)` (`vd_terrain::substance::wet_threshold`: the node's soil depth `z` and its season's recharge `q`, both
//! blended between the node centres round a texel, so no node edge is drawn). The index is the client's own look — no host
//! reads it and nothing crosses: each held 16 m tile's plane is computed once from its heights and a halo of [`HALO`] cells
//! from the tiles round it (a slope at the tile's edge is the true one, a hollow near it sees most of its inflow), and kept.
//!
//! A material texel's WET SHARE is the share of its footprint whose index, read bilinearly between the cells' centres,
//! reaches the threshold — sampled on a grid fine enough to see each cell, so the edge of a wet hollow follows the field's
//! own contour and never a cell's square; the shader draws it as a share of the cover, as every kind's.
//!
//! **Example.** The walker's stand in its wet season: the node's recharge 2.4 mm a day over 0.31 m of loam gives the
//! threshold `ln(0.60 · 0.31 / 0.0024)` = 4.35; a hollow 300 m under its divide at 12° reads `ln(300/0.21)` = 7.3 and is
//! mud; the spur beside it, 30 m under the divide at 25°, reads `ln(30/0.42)` = 4.26 and stays dry.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::read::FineBook;

/// ★ THE HALO a tile's index reads round it, in its cells (1 km on the 16 m level): the slope of an edge cell is its true
/// one, and a hollow's upslope area reaches this far past the tile's edge.
pub const HALO: i64 = 64;
/// The index's byte: `(ln(a/sin θ) − INDEX_LO)·INDEX_STEPS` (a tenth of a unit of the log: 10 % of the area), over every
/// value a cell can hold (`a` one cell's width at the steepest slope, 2.77, to a face's whole drainage on a flat, 27).
pub const INDEX_LO: f64 = 2.0;
pub const INDEX_STEPS: f64 = 10.0;
/// ★ THE FLAT'S SLOPE: half the heights' quarter-metre step over a 16 m cell (`1/128`) — a cell with no lower neighbour
/// stands on a slope the 16 m heights cannot resolve (a stated resolution rule, not a law).
pub const FLAT_TAN: f64 = 1.0 / 128.0;
/// The index planes a client keeps (a plane is a 16 m tile's 262 144 bytes): the oldest let go past this many.
const KEPT_PLANES: usize = 96;

/// ★ A RASTER'S INDEX: each cell's `ln(a/sin θ)` over heights `h` (metres, `NaN` where none is held) on a grid of `w` cells a
/// side, `cell_m` apart — `a` the area its steepest descent gathers over the cell's width, `θ` that descent's slope (a flat's
/// [`FLAT_TAN`]); `NaN` for a missing cell.
#[must_use]
pub fn index_raster(h: &[f64], w: usize, cell_m: f64) -> Vec<f64> {
    let n = h.len();
    let mut receiver = vec![usize::MAX; n];
    let mut tan = vec![0.0f64; n];
    for i in 0..n {
        if h[i].is_nan() {
            continue;
        }
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dx, dy) in [
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as i64 || ny * w as i64 + nx >= n as i64 {
                continue;
            }
            let j = (ny * w as i64 + nx) as usize;
            if h[j].is_nan() {
                continue;
            }
            let s = (h[i] - h[j]) / (cell_m * ((dx * dx + dy * dy) as f64).sqrt());
            if s > tan[i] {
                tan[i] = s;
                receiver[i] = j;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| !h[i].is_nan()).collect();
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]));
    let mut area = vec![cell_m * cell_m; n];
    for &i in &order {
        if receiver[i] != usize::MAX {
            area[receiver[i]] += area[i];
        }
    }
    (0..n)
        .map(|i| {
            if h[i].is_nan() {
                return f64::NAN;
            }
            let t = if tan[i] > 0.0 { tan[i] } else { FLAT_TAN };
            let sin = t / (1.0 + t * t).sqrt();
            (area[i] / cell_m / sin).ln()
        })
        .collect()
}

/// An index as its byte.
#[must_use]
pub fn index_byte(index: f64) -> u8 {
    ((index - INDEX_LO) * INDEX_STEPS).round().clamp(0.0, 255.0) as u8
}

/// A byte's index.
#[must_use]
pub fn byte_index(byte: u8) -> f64 {
    INDEX_LO + f64::from(byte) / INDEX_STEPS
}

/// ★ ONE TILE'S INDEX PLANE from the 16 m book (`side` its cells a side, `cell_m` their size): its cells' heights and the
/// halo's from the tiles round it (none where a tile is not held: the raster ends there), the index over the whole, the
/// tile's own square kept as bytes in rows. `None` where the tile itself is not held.
#[must_use]
pub fn tile_plane(book: &FineBook, key: TileKey, side: usize, cell_m: f64) -> Option<Vec<u8>> {
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s - HALO, i64::from(key.ty) * s - HALO);
    book.sample0(key.face, x0 + HALO, y0 + HALO)?;
    let w = side + 2 * HALO as usize;
    let h: Vec<f64> = (0..w * w)
        .map(|k| {
            let (x, y) = (x0 + (k % w) as i64, y0 + (k / w) as i64);
            book.sample0(key.face, x, y)
                .map_or(f64::NAN, |q| f64::from(q) / 4.0)
        })
        .collect();
    let index = index_raster(&h, w, cell_m);
    let halo = HALO as usize;
    Some(
        (0..side * side)
            .map(|k| index[(k / side + halo) * w + k % side + halo])
            .map(|v| if v.is_nan() { 0 } else { index_byte(v) })
            .collect(),
    )
}

/// ★ THE INDEX PLANES A CLIENT HOLDS, per realm and ground: a plane is computed once, the oldest let go past
/// [`KEPT_PLANES`].
#[derive(Debug, Default)]
pub struct WetPlanes {
    store: Mutex<PlaneStore>,
}

/// A plane's id: its realm's ground (the artifact's digest), the realm and its tile.
type PlaneId = ([u64; 2], RealmId, TileKey);
/// The planes kept by id, and their ids oldest first.
type PlaneStore = (BTreeMap<PlaneId, Arc<Vec<u8>>>, VecDeque<PlaneId>);

impl WetPlanes {
    /// The plane of `key` on the ground `ground` of `realm`, kept or computed now.
    pub fn plane(
        &self,
        ground: [u64; 2],
        realm: RealmId,
        book: &FineBook,
        key: TileKey,
        cell_m: f64,
    ) -> Option<Arc<Vec<u8>>> {
        let id = (ground, realm, key);
        if let Some(p) = self.lock().0.get(&id) {
            return Some(Arc::clone(p));
        }
        let plane = Arc::new(tile_plane(book, key, book.side(), cell_m)?);
        let mut store = self.lock();
        if store.0.insert(id, Arc::clone(&plane)).is_none() {
            store.1.push_back(id);
        }
        while store.1.len() > KEPT_PLANES {
            if let Some(old) = store.1.pop_front() {
                store.0.remove(&old);
            }
        }
        Some(plane)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PlaneStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// ★ A PIECE'S WET FIELD: the 16 m index over one face of one realm's ground, its planes fetched once a tile.
pub struct WetField<'a> {
    pub book: &'a FineBook,
    pub planes: &'a WetPlanes,
    pub ground: [u64; 2],
    pub realm: RealmId,
    pub face: Face,
    pub cell_m: f64,
    held: BTreeMap<(i32, i32), Option<Arc<Vec<u8>>>>,
    sea: BTreeMap<(i64, i64), bool>,
}

impl<'a> WetField<'a> {
    /// A field over `face` of the 16 m book `book`.
    #[must_use]
    pub fn new(
        book: &'a FineBook,
        planes: &'a WetPlanes,
        (ground, realm): ([u64; 2], RealmId),
        face: Face,
        cell_m: f64,
    ) -> WetField<'a> {
        WetField {
            book,
            planes,
            ground,
            realm,
            face,
            cell_m,
            held: BTreeMap::new(),
            sea: BTreeMap::new(),
        }
    }

    /// The index of the 16 m cell `(x, y)` of the face; `None` off the face or where its tile is not held.
    pub fn index(&mut self, x: i64, y: i64) -> Option<f64> {
        let n = i64::from(self.book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = self.book.side_shift();
        let tile = ((x >> s) as i32, (y >> s) as i32);
        let (book, planes, ground, realm, face, cell_m) = (
            self.book,
            self.planes,
            self.ground,
            self.realm,
            self.face,
            self.cell_m,
        );
        let plane = self.held.entry(tile).or_insert_with(|| {
            planes.plane(
                ground,
                realm,
                book,
                TileKey {
                    face,
                    tx: tile.0,
                    ty: tile.1,
                },
                cell_m,
            )
        });
        let mask = (1i64 << s) - 1;
        plane
            .as_ref()
            .map(|p| byte_index(p[(((y & mask) << s) | (x & mask)) as usize]))
    }

    /// The index at the point `(u, v)` of the face in its 16 m cells (a cell `i` spans `[i, i + 1)`), bilinear between the
    /// four cells' centres round it; `None` where any of them is not held.
    pub fn at(&mut self, u: f64, v: f64) -> Option<f64> {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
        let a = self.index(x, y)?;
        let b = self.index(x + 1, y)?;
        let c = self.index(x, y + 1)?;
        let d = self.index(x + 1, y + 1)?;
        Some((a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty)
    }

    /// ★ A TEXEL'S WET SHARE: the share of the square centred on `(u, v)` (16 m cells) with side `span` whose index reaches
    /// `threshold`, on a grid of at least four points a side and at least one a cell; nought where none of it is held.
    pub fn share(&mut self, (u, v): (f64, f64), span: f64, threshold: f64) -> f64 {
        let points = (span.ceil() as usize).clamp(4, 16);
        let (mut wet, mut held) = (0usize, 0usize);
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                if let Some(i) = self.at(pu, pv) {
                    held += 1;
                    if i >= threshold {
                        wet += 1;
                    }
                }
            }
        }
        if held == 0 {
            0.0
        } else {
            wet as f64 / held as f64
        }
    }

    /// The height of the 16 m cell `(x, y)` of the face over the body's sea, metres; `None` where its tile is not held.
    pub fn height(&self, x: i64, y: i64) -> Option<f64> {
        self.book
            .sample0(self.face, x, y)
            .map(|q| f64::from(q) / 4.0)
    }

    /// The height over the sea at the point `(u, v)` of the face (16 m cells), bilinear between the cells' centres, and the
    /// ground's slope there (the bilinear surface's gradient, metres a metre); `None` where any cell is not held.
    pub fn height_at(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
        let a = self.height(x, y)?;
        let b = self.height(x + 1, y)?;
        let c = self.height(x, y + 1)?;
        let d = self.height(x + 1, y + 1)?;
        let h = (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty;
        let gu = ((b - a) * (1.0 - ty) + (d - c) * ty) / self.cell_m;
        let gv = ((c - a) * (1.0 - tx) + (d - b) * tx) / self.cell_m;
        Some((h, (gu * gu + gv * gv).sqrt()))
    }

    /// Whether the 16 m cell `(x, y)` of the face is the sea's: whole water at the sea's own level (a lake or a river
    /// stands at its own level; a cell whose tile holds no water is none).
    fn sea(&mut self, x: i64, y: i64) -> bool {
        let (book, face) = (self.book, self.face);
        *self
            .sea
            .entry((x, y))
            .or_insert_with(|| book.water0(face, x, y) == Some(0))
    }

    /// ★ A TEXEL'S BEACH (the shore's laws, [`Shore`]): the shares of the square centred on `(u, v)` (16 m cells) with side
    /// `span` over the water that stand as the dry beach and as the wet swash, on [`Self::share`]'s grid — a point only where the sea
    /// reaches it ([`sea_distance`]: a sea cell within the beach's width, [`Shore::width_m`], and the shore's one cell that
    /// holds the waterline), so a low flat inland is never sand; the ground's slope there THE BEACH PROFILE'S, its height over
    /// its run from the sea's whole cell — the 16 m surface's own slope in the shore's cell runs down to the sea floor under
    /// the water (MEASURED 2026-11-09: a green strip of plants at every gentle waterline, the face passed at the water alone);
    /// noughts where none of it is held.
    pub fn beach(&mut self, (u, v): (f64, f64), span: f64, shore: &Shore) -> (f64, f64) {
        let points = (span.ceil() as usize).clamp(4, 16);
        let reach = shore.width_m() / self.cell_m + 1.0;
        let (mut dry, mut wet, mut held) = (0usize, 0usize, 0usize);
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                // ★ The share is of the ground over the water: a point under it is the water's, drawn by the water (MEASURED
                // 2026-11-09: counted, a texel across the waterline held half its share and drew its plants there).
                let Some((h, _)) = self.height_at(pu, pv).filter(|(h, _)| *h >= 0.0) else {
                    continue;
                };
                held += 1;
                let Some(d) = sea_distance((pu, pv), reach, &mut |x, y| self.sea(x, y)) else {
                    continue;
                };
                let run = d * self.cell_m;
                let tan = if h == 0.0 {
                    0.0
                } else if run > 0.0 {
                    h / run
                } else {
                    f64::INFINITY
                };
                match shore.band(h, tan) {
                    Band::Wet => wet += 1,
                    Band::Dry => dry += 1,
                    Band::None => {}
                }
            }
        }
        if held == 0 {
            (0.0, 0.0)
        } else {
            (dry as f64 / held as f64, wet as f64 / held as f64)
        }
    }
}

/// ★ THE SEA'S DISTANCE FROM A POINT, in cells: the nearest square of a cell `is_sea` holds within `reach` cells of the
/// point `(u, v)` (a cell `i` spans `[i, i + 1)`); `None` with none in reach.
pub fn sea_distance(
    (u, v): (f64, f64),
    reach: f64,
    is_sea: &mut dyn FnMut(i64, i64) -> bool,
) -> Option<f64> {
    let r = reach.ceil() as i64;
    let (cx, cy) = (u.floor() as i64, v.floor() as i64);
    let gap = |p: f64, i: i64| (i as f64 - p).max(p - (i + 1) as f64).max(0.0);
    let mut best: Option<f64> = None;
    for y in cy - r..=cy + r {
        for x in cx - r..=cx + r {
            let d = gap(u, x).hypot(gap(v, y));
            if d <= reach && best.is_none_or(|b| d < b) && is_sea(x, y) {
                best = Some(d);
            }
        }
    }
    best
}

// ★★ THE SHORE'S LAWS (the owner, 2026-11-09: "also the beach lines"; ruling B221's shores' bands;
// `docs/investigation/2026-11-09/beach_sources.md`). A wave-built beach stands where the ground at the water is no steeper than
// the face its waves build of its grain (Sunamura 1984); on it the swash wets the ground up to the season's runup (Stockdon et
// al. 2006) and the dry beach reaches up to the windiest season's; a steeper coast keeps its own ground to the water. The waves
// are the drawn sea's (Pierson & Moskowitz's, `crate::waves`), from the climate record's wind at the piece, on the body's
// gravity.

/// ★ THE BEACH'S GRAIN, metres: Okazaki & Sunamura 1994's calibration beach (Ajiga-ura, 0.34 mm), inside the class Bujan et
/// al. 2019's 2 144 beaches hold most (0.25–0.5 mm) — a NAMED Earth calibration and an INTERIM: no held fact says where
/// sediment lies, so every gentle coast reads as this sand (the river's competence grain at a mouth, registered).
pub const BEACH_GRAIN_M: f64 = 0.34e-3;
/// ★ SUNAMURA 1984'S FACE SLOPE: `tan β = 0.12·(g·T²)^¼·D^¼ / H_b^½` (his field compilation) — a NAMED Earth calibration.
pub const SUNAMURA_FACE: f64 = 0.12;
/// ★ KOMAR & GAUGHAN 1972'S BREAKER: `H_b = 0.39·g^⅕·(T·H₀²)^⅖` (flumes and Munk's 1949 data) — a NAMED Earth calibration.
pub const KOMAR_BREAKER: f64 = 0.39;
/// ★ STOCKDON ET AL. 2006'S RUNUP: `R₂ = 1.1·(0.35·β·(H₀L₀)^½ + (H₀L₀·(0.563·β² + 0.004))^½ / 2)`, `L₀ = g·T²/2π` (US and
/// Dutch beaches) — NAMED Earth calibrations.
pub const STOCKDON: [f64; 4] = [1.1, 0.35, 0.563, 0.004];

/// A sea's waves: their significant height, m, and their peak period, s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waves {
    pub h0_m: f64,
    pub t_s: f64,
}

/// ★ THE DRAWN SEA'S WAVES under a wind of `speed_m_s` on a body of gravity `g` (Pierson & Moskowitz: `H_s = 4σ`
/// (`crate::waves::sea_sigma_m`), `T_p = 2π·U/(0.855·g)`).
#[must_use]
pub fn sea_waves(g: f64, speed_m_s: f64) -> Waves {
    Waves {
        h0_m: 4.0 * crate::waves::sea_sigma_m(g, speed_m_s),
        t_s: std::f64::consts::TAU * speed_m_s / (crate::waves::WAVE_PEAK * g),
    }
}

/// The waves' breaker height, m ([`KOMAR_BREAKER`]).
#[must_use]
pub fn breaker_m(w: Waves, g: f64) -> f64 {
    KOMAR_BREAKER * g.powf(0.2) * (w.t_s * w.h0_m * w.h0_m).powf(0.4)
}

/// The beach face the waves build of a grain `d_m` ([`SUNAMURA_FACE`]); none (nought) with no waves.
#[must_use]
pub fn face_slope(w: Waves, g: f64, d_m: f64) -> f64 {
    let hb = breaker_m(w, g);
    if hb <= 0.0 {
        return 0.0;
    }
    SUNAMURA_FACE * (g * w.t_s * w.t_s).powf(0.25) * d_m.powf(0.25) / hb.sqrt()
}

/// The waves' runup over the still water on a beach of slope `beta`, m ([`STOCKDON`]).
#[must_use]
pub fn runup_m(w: Waves, g: f64, beta: f64) -> f64 {
    let hl = w.h0_m * g * w.t_s * w.t_s / std::f64::consts::TAU;
    let [a, b, c, d] = STOCKDON;
    a * (b * beta * hl.sqrt() + (hl * (c * beta * beta + d)).sqrt() / 2.0)
}

/// Which band of a shore a point stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    None,
    Dry,
    Wet,
}

/// ★ A SHORE'S WAVES: the season's and the windiest season's, the face the windiest builds of [`BEACH_GRAIN_M`] (the year's
/// flattest), on the body's gravity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shore {
    pub g: f64,
    pub now: Waves,
    pub storm: Waves,
    pub face: f64,
}

impl Shore {
    /// The shore under the season's wind `now_m_s` and the windiest season's `storm_m_s` on a body of gravity `g`; `None`
    /// with no wind.
    #[must_use]
    pub fn new(g: f64, now_m_s: f64, storm_m_s: f64) -> Option<Shore> {
        let storm_m_s = storm_m_s.max(now_m_s);
        let storm = sea_waves(g, storm_m_s);
        (storm.h0_m > 0.0).then(|| Shore {
            g,
            now: sea_waves(g, now_m_s),
            storm,
            face: face_slope(storm, g, BEACH_GRAIN_M),
        })
    }

    /// ★ THE BEACH'S WIDTH, metres: the face the windiest season's waves build, from the waterline up to their runup on it
    /// (`R₂/tan β` on [`Self::face`]); nought with no face.
    #[must_use]
    pub fn width_m(&self) -> f64 {
        if self.face <= 0.0 {
            return 0.0;
        }
        runup_m(self.storm, self.g, self.face) / self.face
    }

    /// The band of a point `h` metres over the still water on ground of slope `tan`: none under the water, on ground steeper
    /// than the face, or over the windiest season's runup; the wet swash to the season's runup; the dry beach above it.
    #[must_use]
    pub fn band(&self, h: f64, tan: f64) -> Band {
        if h < 0.0 || tan > self.face {
            return Band::None;
        }
        if h <= runup_m(self.now, self.g, tan) {
            Band::Wet
        } else if h <= runup_m(self.storm, self.g, tan) {
            Band::Dry
        } else {
            Band::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE BEACH BEGINS AT THE SEA (the beach lines): a point is reached where a sea cell's square lies within the beach's
    /// width of it, never by a low flat inland.
    #[test]
    fn the_sea_reaches_a_point_only_within_the_beachs_width() {
        // The sea's cells west of x = 0: a point 0.3 cells from them is reached at half a cell, one two cells inland only
        // past two cells; a sea on no side reaches nothing.
        let mut west = |x: i64, _: i64| x < 0;
        assert_eq!(sea_distance((0.3, 5.5), 0.5, &mut west), Some(0.3));
        assert_eq!(sea_distance((2.0, 5.5), 1.5, &mut west), None);
        assert_eq!(sea_distance((2.0, 5.5), 2.5, &mut west), Some(2.0));
        assert_eq!(sea_distance((2.0, 5.5), 2.5, &mut |_, _| false), None);
        // A corner is reached by its distance, not by its square's box.
        let mut corner = |x: i64, y: i64| x < 0 && y < 0;
        assert_eq!(sea_distance((1.0, 1.0), 1.2, &mut corner), None);
        assert_eq!(
            sea_distance((1.0, 1.0), 1.5, &mut corner),
            Some(2f64.sqrt())
        );
    }

    /// ★ THE SHORE'S LAWS (the beach lines): at a 7 m/s wind on Earth's gravity the drawn sea's waves are 1.1 m at 5.3 s,
    /// they break at 1.3 m and build a face of about 0.058 of the calibration sand; their runup on a 0.05 slope is about
    /// 0.4 m; a point at the water's edge is swash, one over the windiest season's runup and one on a steep coast none, one
    /// between the two runups the dry beach; no wind, no shore.
    #[test]
    fn a_gentle_coast_holds_a_beach_and_a_steep_one_none() {
        let g = 9.81;
        let w = sea_waves(g, 7.0);
        assert!((w.h0_m - 1.1).abs() < 0.06, "{w:?}");
        assert!((w.t_s - 5.24).abs() < 0.05, "{w:?}");
        assert!((breaker_m(w, g) - 1.3).abs() < 0.08, "{}", breaker_m(w, g));
        let face = face_slope(w, g, BEACH_GRAIN_M);
        assert!((face - 0.058).abs() < 0.005, "{face}");
        let r = runup_m(w, g, 0.05);
        assert!((r - 0.42).abs() < 0.05, "{r}");
        let shore = Shore::new(g, 7.0, 10.0).expect("a wind");
        assert_eq!(shore.band(0.1, 0.03), Band::Wet);
        assert_eq!(shore.band(-0.1, 0.03), Band::None);
        assert_eq!(shore.band(0.1, 0.2), Band::None);
        let between = (runup_m(shore.now, g, 0.03) + runup_m(shore.storm, g, 0.03)) / 2.0;
        assert_eq!(shore.band(between, 0.03), Band::Dry);
        assert_eq!(shore.band(5.0, 0.03), Band::None);
        // The beach's width: the storm's runup on the face it builds, over that face.
        let width = shore.width_m();
        assert_eq!(width, runup_m(shore.storm, g, shore.face) / shore.face);
        assert!((5.0..60.0).contains(&width), "{width}");
        assert_eq!(Shore { face: 0.0, ..shore }.width_m(), 0.0);
        assert_eq!(Shore::new(g, 0.0, 0.0), None);
        assert_eq!(face_slope(sea_waves(g, 0.0), g, BEACH_GRAIN_M), 0.0);
    }

    /// ★ THE INDEX (ruling B221): a valley's floor gathers its sides' area and reads wetter than its ridge; a flat reads
    /// at its resolution's slope; a missing cell is none; the byte keeps a tenth of the log.
    #[test]
    fn a_valley_floor_reads_wetter_than_its_ridge() {
        // A V-shaped valley along y, its floor at x = 4, falling 1 m a cell down the valley.
        let w = 9;
        let h: Vec<f64> = (0..w * w)
            .map(|k| {
                let (x, y) = ((k % w) as f64, (k / w) as f64);
                10.0 * (x - 4.0).abs() + 100.0 - y
            })
            .collect();
        let index = index_raster(&h, w, 16.0);
        let floor = index[8 * w + 4];
        let ridge = index[8 * w];
        assert!(floor > ridge + 2.0, "{floor} against {ridge}");
        let flat = index_raster(&[5.0; 4], 2, 16.0);
        let want = (16.0f64 / (FLAT_TAN / (1.0 + FLAT_TAN * FLAT_TAN).sqrt())).ln();
        assert!((flat[0] - want).abs() < 1e-9, "{flat:?}");
        assert!(index_raster(&[f64::NAN, 1.0], 2, 16.0)[0].is_nan());
        assert_eq!(index_byte(INDEX_LO), 0);
        assert!((byte_index(index_byte(7.34)) - 7.3).abs() < 1e-12);
        assert_eq!(index_byte(99.0), 255);
    }
}
