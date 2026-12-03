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

/// ★ A BENCH'S CONTROL (the far river band's A/B, ruling B351): `VD_BENCH_WET=off` builds no wet or bank plane — the ground dry.
fn bench_wet_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("VD_BENCH_WET").is_ok_and(|v| v.trim() == "off"))
}

/// ★ ONE TILE'S INDEX PLANE from the 16 m book (`side` its cells a side, `cell_m` their size): its cells' heights and the
/// halo's from the tiles round it (none where a tile is not held: the raster ends there), the index over the whole, the
/// tile's own square kept as bytes in rows. `None` where the tile itself is not held.
#[must_use]
pub fn tile_plane(book: &FineBook, key: TileKey, side: usize, cell_m: f64) -> Option<Vec<u8>> {
    if bench_wet_off() {
        return None;
    }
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

/// ★ THE CAPILLARY RISE AT A RIVER'S OR A LAKE'S BANK on Earth's gravity, metres: the visibly wet height over a water table
/// in silt (D10 0.006 mm, the grain a floodplain lays) — Lane & Washburn 1946's measured rises read through Jurin's law
/// `h = 2σ·cos θ / (ρ·g·r)` (`docs/investigation/2026-11-09/shore_kinds_sources.md` §5) — a NAMED Earth calibration; on a
/// body it scales as `1/g` ([`bank_rise_m`]).
pub const BANK_RISE_EARTH_M: f64 = 1.80;
/// Earth's standard gravity, m/s² (the calibration's own).
pub const EARTH_G: f64 = 9.80665;

/// ★ THE BANKS' WET BAND'S HEIGHT on a body of gravity `g`: [`BANK_RISE_EARTH_M`] by Jurin's `1/g`.
#[must_use]
pub fn bank_rise_m(g: f64) -> f64 {
    BANK_RISE_EARTH_M * EARTH_G / g
}

/// ★ THE BANKS' REACH in cells of `cell_m`: the run over which the flattest ground the heights resolve ([`FLAT_TAN`]) rises
/// the band's height — no bank stands farther from its water.
#[must_use]
pub fn bank_reach(rise_m: f64, cell_m: f64) -> usize {
    (rise_m / (FLAT_TAN * cell_m)).ceil() as usize
}

/// ★ A RASTER'S BANKS: each cell's height over the level of the nearest standing water that is not the sea's (`water`, its
/// level in metres; `None` dry or the sea) within `reach` steps along the rows and columns, metres — `NaN` where none is
/// in reach, at the water itself, or under that level; heights `h` (metres, `NaN` where none is held) on `w` a side.
#[must_use]
pub fn bank_raster(h: &[f64], water: &[Option<f64>], w: usize, reach: usize) -> Vec<f64> {
    let n = h.len();
    let mut level = vec![f64::NAN; n];
    let mut steps = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    for (i, l) in water.iter().enumerate() {
        if let Some(l) = l {
            level[i] = *l;
            steps[i] = 0;
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        if steps[i] >= reach {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let near = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then_some(i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < n / w).then_some(i + w),
        ];
        for j in near.into_iter().flatten() {
            if steps[j] == usize::MAX {
                steps[j] = steps[i] + 1;
                level[j] = level[i];
                queue.push_back(j);
            }
        }
    }
    (0..n)
        .map(|i| {
            let over = h[i] - level[i];
            if steps[i] == 0 || over.is_nan() || over < 0.0 {
                f64::NAN
            } else {
                over
            }
        })
        .collect()
}

/// The banks' byte: a height over the water in decimetres to 25.4 m; 255 none (or higher).
const BANK_NONE: u8 = 255;

/// ★ A HELD 16 m TILE'S BANKS' PLANE ([`bank_raster`] over the tile and a halo of [`HALO`] cells, `reach` cells), a byte a
/// cell in its rows; `None` where the tile's own first sample or its water is not held.
#[must_use]
pub fn tile_bank_plane(
    book: &FineBook,
    key: TileKey,
    side: usize,
    reach: usize,
) -> Option<Vec<u8>> {
    if bench_wet_off() {
        return None;
    }
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s - HALO, i64::from(key.ty) * s - HALO);
    book.water0(key.face, x0 + HALO, y0 + HALO)?;
    let w = side + 2 * HALO as usize;
    let at = |k: usize| (x0 + (k % w) as i64, y0 + (k / w) as i64);
    let h: Vec<f64> = (0..w * w)
        .map(|k| {
            let (x, y) = at(k);
            book.sample0(key.face, x, y)
                .map_or(f64::NAN, |q| f64::from(q) / 4.0)
        })
        .collect();
    let water: Vec<Option<f64>> = (0..w * w)
        .map(|k| {
            let (x, y) = at(k);
            book.water0(key.face, x, y)
                .filter(|l| *l != 0 && *l != vd_terrain::fine::stitch::MISSING)
                .map(|l| f64::from(l) / 4.0)
        })
        .collect();
    let over = bank_raster(&h, &water, w, reach);
    let halo = HALO as usize;
    Some(
        (0..side * side)
            .map(|k| over[(k / side + halo) * w + k % side + halo])
            .map(|v| {
                if v.is_nan() {
                    BANK_NONE
                } else {
                    (v * 10.0).round().min(f64::from(BANK_NONE - 1)) as u8
                }
            })
            .collect(),
    )
}

/// ★ THE INDEX PLANES A CLIENT HOLDS, per realm and ground: a plane is computed once, the oldest let go past
/// [`KEPT_PLANES`].
#[derive(Debug, Default)]
pub struct WetPlanes {
    store: Mutex<PlaneStore>,
    /// ★ The banks' planes ([`tile_bank_plane`]), kept as the index's are.
    banks: Mutex<PlaneStore>,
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
        kept(&self.store, (ground, realm, key), || {
            tile_plane(book, key, book.side(), cell_m)
        })
    }

    /// The banks' plane of `key` on the ground `ground` of `realm` ([`tile_bank_plane`], `reach` cells), kept or computed now.
    pub fn bank_plane(
        &self,
        (ground, realm): ([u64; 2], RealmId),
        book: &FineBook,
        key: TileKey,
        reach: usize,
    ) -> Option<Arc<Vec<u8>>> {
        kept(&self.banks, (ground, realm, key), || {
            tile_bank_plane(book, key, book.side(), reach)
        })
    }
}

/// A plane kept in `store` by its id, or made now and kept (the oldest let go past [`KEPT_PLANES`]).
fn kept(
    store: &Mutex<PlaneStore>,
    id: PlaneId,
    make: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<Arc<Vec<u8>>> {
    let lock = || {
        store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    if let Some(p) = lock().0.get(&id) {
        return Some(Arc::clone(p));
    }
    let plane = Arc::new(make()?);
    let mut store = lock();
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
    banks: BTreeMap<(i32, i32), Option<Arc<Vec<u8>>>>,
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
            banks: BTreeMap::new(),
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

    /// The height of the 16 m cell `(x, y)` of the face over its banks' water ([`tile_bank_plane`], `reach` cells), metres;
    /// `None` off the face, where its tile is not held, or with no lake or river in reach.
    fn bank_over(&mut self, x: i64, y: i64, reach: usize) -> Option<f64> {
        let n = i64::from(self.book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = self.book.side_shift();
        let tile = ((x >> s) as i32, (y >> s) as i32);
        let (book, planes, ground, realm, face) =
            (self.book, self.planes, self.ground, self.realm, self.face);
        let plane = self.banks.entry(tile).or_insert_with(|| {
            planes.bank_plane(
                (ground, realm),
                book,
                TileKey {
                    face,
                    tx: tile.0,
                    ty: tile.1,
                },
                reach,
            )
        });
        let mask = (1i64 << s) - 1;
        plane
            .as_ref()
            .map(|p| p[(((y & mask) << s) | (x & mask)) as usize])
            .filter(|b| *b != BANK_NONE)
            .map(|b| f64::from(b) / 10.0)
    }

    /// ★ A TEXEL'S BANK SHARE (the banks' wet band): the share of the square centred on `(u, v)` (16 m cells) with side
    /// `span` whose height over its nearest lake's or river's level (bilinear between the cells' centres; none where a cell
    /// has none in reach) is within the capillary rise `rise_m` ([`bank_rise_m`]), on [`Self::share`]'s grid.
    pub fn bank(&mut self, (u, v): (f64, f64), span: f64, rise_m: f64) -> f64 {
        let reach = bank_reach(rise_m, self.cell_m);
        let points = (span.ceil() as usize).clamp(4, 16);
        let (mut wet, mut held) = (0usize, 0usize);
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                let (fx, fy) = (pu - 0.5, pv - 0.5);
                let (x, y) = (fx.floor() as i64, fy.floor() as i64);
                let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
                held += 1;
                let four = [
                    self.bank_over(x, y, reach),
                    self.bank_over(x + 1, y, reach),
                    self.bank_over(x, y + 1, reach),
                    self.bank_over(x + 1, y + 1, reach),
                ];
                if let [Some(p), Some(q), Some(r), Some(t)] = four {
                    let over =
                        (p * (1.0 - tx) + q * tx) * (1.0 - ty) + (r * (1.0 - tx) + t * tx) * ty;
                    wet += usize::from(over <= rise_m);
                }
            }
        }
        if held == 0 {
            0.0
        } else {
            wet as f64 / held as f64
        }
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
    pub fn beach(&mut self, (u, v): (f64, f64), span: f64, shore: &Shore) -> Beach {
        let points = (span.ceil() as usize).clamp(4, 16);
        let reach = shore.width_m() / self.cell_m + 1.0;
        let (mut dry, mut wet, mut shingle, mut rock, mut held) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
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
                    Band::ShingleDry | Band::ShingleWet => shingle += 1,
                    Band::RockWet => rock += 1,
                    Band::None => {}
                }
            }
        }
        let share = |n: usize| {
            if held == 0 {
                0.0
            } else {
                n as f64 / held as f64
            }
        };
        Beach {
            dry: share(dry),
            swash: share(wet),
            shingle: share(shingle),
            rock_wet: share(rock),
        }
    }
}

impl WetField<'_> {
    /// ★ A TEXEL'S SEA FLOOR (rulings B333–B335, `crate::sea_floor`): the share of the square centred on `(u, v)` (16 m cells)
    /// with side `span` whose ground stands under the water, and that share's sediment by the floor's laws `law` at each point's
    /// own depth and slope, on the beach's grid; a texel with no point under the water has none.
    pub fn sea_floor(
        &mut self,
        (u, v): (f64, f64),
        span: f64,
        law: &crate::sea_floor::SeaFloorLaw,
    ) -> SeaTexel {
        let points = (span.ceil() as usize).clamp(4, 16);
        let (mut held, mut under) = (0usize, 0usize);
        let mut floor = crate::sea_floor::FloorShares::default();
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                let Some((h, tan)) = self.height_at(pu, pv) else {
                    continue;
                };
                held += 1;
                if h >= 0.0 {
                    continue;
                }
                under += 1;
                let s = law.at(-h, tan);
                floor.rock += s.rock;
                floor.carbonate += s.carbonate;
                floor.sand += s.sand;
                floor.mud += s.mud;
            }
        }
        if under == 0 {
            return SeaTexel::default();
        }
        let n = under as f64;
        SeaTexel {
            share: under as f64 / held as f64,
            floor: crate::sea_floor::FloorShares {
                rock: floor.rock / n,
                carbonate: floor.carbonate / n,
                sand: floor.sand / n,
                mud: floor.mud / n,
            },
        }
    }
}

/// ★ A TEXEL'S SEA FLOOR ([`WetField::sea_floor`]): the share of its ground under the water and that ground's sediment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeaTexel {
    pub share: f64,
    pub floor: crate::sea_floor::FloorShares,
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

/// Which band of a shore a point stands in: the sand's dry beach and wet swash, the shingle's, or the rock the swash wets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    None,
    Dry,
    Wet,
    ShingleDry,
    ShingleWet,
    RockWet,
}

/// ★ THE STEEPEST FACE A GRAVEL BEACH HOLDS: pure-gravel beach faces stand 0.08–0.24 (Jennings & Shulmeister 2002) — a NAMED
/// Earth calibration. No published law decides gravel against sand (`docs/investigation/2026-11-09/shore_kinds_sources.md`
/// §4: the supply decides, and Sunamura 1984 is not shown for gravel), so a shore steeper than the sand's face and no steeper
/// than this is shingle; a steeper one keeps its rock, which the swash wets.
pub const GRAVEL_FACE_MAX: f64 = 0.24;

/// ★ A TEXEL'S SHORE: the shares of its ground over the water that stand as the dry sand beach, the wet swash sand, the
/// shingle (dry and wet) and the rock the season's swash wets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Beach {
    pub dry: f64,
    pub swash: f64,
    pub shingle: f64,
    pub rock_wet: f64,
}

/// ★ THE CARBONATE FACTORY'S COLD LIMIT: the reef carbonate factory persists only where the year's coldest sea is at least
/// 18 °C (Laugié et al. 2019, Sci. Rep. 9:16432, after Kleypas, McManus & Meñez 1999) — a NAMED Earth calibration; the
/// climate record's surface air at the sea's level stands for the sea's surface (an interim). Where it holds, a beach's sand
/// is the factory's carbonate (Laugié's terrigenous mask is on/off; no law gives the share).
pub const CARBONATE_FACTORY_MIN_C: f64 = 18.0;

/// The year's coldest season's surface air at the sea's level over the direction `dir` (unit, the body's frame), °C, from
/// the climate record's seasons; `None` for a record with none.
#[must_use]
pub fn coldest_season_c(record: &vd_terrain::sea_wind::SeaWind, dir: [f64; 3]) -> Option<f64> {
    use vd_terrain::Gf;
    let (cells, seasons) = (record.east_cms.len(), record.seasons as usize);
    if seasons == 0 || cells == 0 || record.season_t_k.len() != seasons * cells {
        return None;
    }
    let grid = vd_terrain::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize);
    let reading = grid.reading(dir.map(Gf::from_f64));
    (0..seasons)
        .map(|s| {
            reading
                .iter()
                .map(|(c, w)| w.to_f64() * f64::from(record.season_t_k[s * cells + c]))
                .sum::<f64>()
        })
        .reduce(f64::min)
        .map(|k| k + vd_terrain::sea_wind::SEASON_T_BASE_K as f64 - 273.15)
}

/// ★ LEKNER & DORF 1988'S WET ALBEDO (Appl. Opt. 27(7), 1278–1280, "Why some things are darker when wet";
/// `shore_kinds_sources.md` §7b): a rough surface under a thin water film absorbs `A = (1 − R_l)·a_w / (1 − p·(1 − a_w))`,
/// `a_w = a_d·((1 − a_d)·K + a_d)`, `a_d` the share the dry surface absorbs — for water (n 1.333) over a mineral of index 2:
/// `[R_l, p, K]`, `R_l` water's reflectance at normal light, `p = 1 − (1 − R̄(n_l))/n_l²` the share of the film's
/// Lambertian light its top sends back down, `K = (1 − R̄(n_r/n_l))/(1 − R̄(n_r))`, `R̄` the reflectance over isotropic
/// light. The darkening is strongest at middling albedos (×0.63), and a surface darker than 0.039 brightens.
pub const LEKNER_DORF: [f64; 3] = [0.02037, 0.47459, 1.08192];

/// A surface's albedo wet through ([`LEKNER_DORF`]), from its dry albedo.
#[must_use]
pub fn wet_albedo(dry: f64) -> f64 {
    let [r_l, p, k] = LEKNER_DORF;
    let a_d = 1.0 - dry;
    let a_w = a_d * ((1.0 - a_d) * k + a_d);
    1.0 - (1.0 - r_l) * a_w / (1.0 - p * (1.0 - a_w))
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

    /// The band of a point `h` metres over the still water on ground of slope `tan`: none under the water or over the
    /// windiest season's runup; the wet swash to the season's runup and the dry beach above it — sand no steeper than the
    /// face, shingle to [`GRAVEL_FACE_MAX`], and past it the rock, wet to the season's runup and itself above.
    #[must_use]
    pub fn band(&self, h: f64, tan: f64) -> Band {
        if h < 0.0 {
            return Band::None;
        }
        let wet = h <= runup_m(self.now, self.g, tan);
        let dry = h <= runup_m(self.storm, self.g, tan);
        if tan > GRAVEL_FACE_MAX {
            return if wet { Band::RockWet } else { Band::None };
        }
        match (wet, dry, tan > self.face) {
            (true, _, false) => Band::Wet,
            (true, _, true) => Band::ShingleWet,
            (false, true, false) => Band::Dry,
            (false, true, true) => Band::ShingleDry,
            (false, false, _) => Band::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE BANKS: each cell's height over the nearest lake's or river's level within the reach, none at the water, under it
    /// or out of reach; the band's height Jurin's `1/g` of Earth's, its reach that height over the flattest slope.
    #[test]
    fn a_bank_reads_its_height_over_the_nearest_waters_level() {
        // A row of six: a river at 2 m in the first cell, the ground rising 0.5 m a cell from 2.5 m; a reach of three.
        let h = [2.0, 2.5, 3.0, 3.5, 4.0, 1.0];
        let water = [Some(2.0), None, None, None, None, None];
        let over = bank_raster(&h, &water, 6, 3);
        assert!(over[0].is_nan());
        assert_eq!(&over[1..4], &[0.5, 1.0, 1.5]);
        assert!(over[4].is_nan() && over[5].is_nan());
        assert!((bank_rise_m(EARTH_G) - BANK_RISE_EARTH_M).abs() < 1e-12);
        assert!((bank_rise_m(EARTH_G / 2.0) - 2.0 * BANK_RISE_EARTH_M).abs() < 1e-12);
        assert_eq!(bank_reach(1.0, 16.0), 8);
    }

    /// ★ LEKNER & DORF'S CONSTANTS FROM THEIR DEFINITIONS (water n 1.333 over a mineral of index 2; `R̄` the unpolarised
    /// Fresnel reflectance averaged over `x = sin²θ`), and their table: 0.235 wet is 0.147 (×0.63), 0.039 holds, darker
    /// brightens.
    #[test]
    fn a_wet_surface_darkens_by_lekner_and_dorf() {
        let fresnel = |cos_i: f64, n: f64| -> f64 {
            let sin_t2 = (1.0 - cos_i * cos_i) / (n * n);
            if sin_t2 >= 1.0 {
                return 1.0;
            }
            let cos_t = (1.0 - sin_t2).sqrt();
            let rs = (cos_i - n * cos_t) / (cos_i + n * cos_t);
            let rp = (n * cos_i - cos_t) / (n * cos_i + cos_t);
            0.5 * (rs * rs + rp * rp)
        };
        let steps = 100_000;
        let mean = |n: f64| -> f64 {
            (0..steps)
                .map(|k| fresnel((1.0 - (k as f64 + 0.5) / steps as f64).sqrt(), n))
                .sum::<f64>()
                / steps as f64
        };
        let (n_l, n_r): (f64, f64) = (1.333, 2.0);
        let [r_l, p, k] = LEKNER_DORF;
        assert!((r_l - ((n_l - 1.0) / (n_l + 1.0)).powi(2)).abs() < 1e-5);
        assert!((p - (1.0 - (1.0 - mean(n_l)) / (n_l * n_l))).abs() < 1e-5);
        assert!((k - (1.0 - mean(n_r / n_l)) / (1.0 - mean(n_r))).abs() < 1e-5);
        assert!((wet_albedo(0.235) - 0.147).abs() < 5e-4);
        assert!((wet_albedo(0.039) - 0.039).abs() < 5e-4);
        assert!(wet_albedo(0.028) > 0.028);
    }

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
        // A steeper shore is shingle to the gravel's steepest face, then rock the swash wets and no higher.
        assert_eq!(shore.band(0.1, 0.2), Band::ShingleWet);
        assert_eq!(shore.band(0.1, 0.5), Band::RockWet);
        assert_eq!(shore.band(50.0, 0.5), Band::None);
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
