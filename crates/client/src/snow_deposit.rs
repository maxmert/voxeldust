//! ★ THE GULLY SNOW (ruling B281; B280's bench, `planet_stand snow-gully`; `docs/investigation/2026-11-25/snow_holding_sources.md`,
//! `snow_edge_sources.md`).
//!
//! SnowSlide's own down-slope deposit (Bernhardt & Schulz 2010, GRL 37 L11502): the snow a steep slope cannot hold goes down to
//! its lower neighbours, so the gullies under big faces keep snow below the line. On each held 128 m tile, from its heights and a
//! halo of [`HALO`] cells from the tiles round it:
//! - over the snow line (the climate law's at the tile's middle latitude, `vd_terrain::surface::SnowLine`) each cell holds one
//!   year's residual `G·(z − line)` (ruling B279's band gain, `crate::surface::snow_edge_row`'s last word);
//! - from the highest cell down, a cell steeper than SnowSlide's 25° keeps at most its hold (`120·e^(−0.12θ)` m, the 5 cm
//!   floor: the exponential reading, ruling B277) and passes the surplus to its lower neighbours by their drop on the snow's
//!   own surface (the paper's routing, mass kept);
//! - the split to the lower neighbours by Quinn et al. 1991's `tan β·L`, so a stream runs down its own fall line at any angle to
//!   the grid (ruling B282);
//! - ★ where the client holds the 16 m ground (the rungs it serves), the 128 m routed snow is routed again down the 16 m ground
//!   round each 16 m tile ([`fine_plane`]): the 128 m level says how much comes down, the 16 m ground's own hollows where it
//!   lies, so the deposit's outline is the ground's, never the 128 m grid's (ruling B282);
//! - each cell's EXTRA over its own year's residual ([`extra_m`]) is the deposit; the drawing adds it to the pixel's own
//!   residual on its own line, `HS = G·(z − line) + extra` (a deposit under the line stays where it passes the summer's melt
//!   there, `G·(line − z)`, [`lasting_m`]), its share Helbig et al. 2015's `tanh(1.30·HS/σ)`, `σ = HS^0.549·μ^0.309`,
//!   `μ = tan θ/√2` under the slope's hold — the line's own law the case of no extra.
//!
//! The plane is the client's own look — nothing crosses, no host reads it; a tile's plane is computed once and kept. A material
//! texel carries the mean extra over its footprint ([`SnowField::depth`], read bilinearly — no cell's square), and the drawing
//! lays the snow at each pixel by THE PIXEL'S OWN HEIGHT and line, so the deposit's edge follows the ground's own contours
//! down the gully, never a texel's grid (B233).
//! The facet's own sun moves the drawn line per pixel (ruling B279); the deposit reads the line by latitude.
//!
//! **Example.** Under a 2 km face over the line, a gully 300 m below the line receives the surplus the face's steep cells could
//! not hold — metres of snow, against a summer melt there of `G·300 ≈ 1.6 m` — and stays white, a tongue down its floor.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::read::FineBook;

/// ★ THE HALO a tile's plane reads round it, in its cells (4 km on the 128 m level): the faces that feed a gully near the
/// tile's edge stand inside it.
pub const HALO: i64 = 32;
/// SnowSlide's least slope a cell sheds at, degrees (Bernhardt & Schulz 2010: "Sm was set to 25°").
pub const SHED_SLOPE_DEG: f64 = 25.0;
/// The planes kept at once (a tile's plane is 256 KB).
const KEPT_PLANES: usize = 256;

/// The hold of a slope of `deg` degrees, metres of snow (SnowSlide's exponential reading; no shedding under 25°).
#[must_use]
pub fn hold_m(deg: f64) -> f64 {
    if deg < SHED_SLOPE_DEG {
        f64::INFINITY
    } else {
        (120.0 * (-0.12 * deg).exp()).max(0.05)
    }
}

/// Helbig et al. 2015's share of a cell `hs` metres of snow cover at a slope of `deg` degrees.
#[must_use]
pub fn helbig_share(hs: f64, deg: f64) -> f64 {
    if hs <= 0.0 {
        return 0.0;
    }
    let mu = deg.to_radians().tan() / std::f64::consts::SQRT_2;
    if mu < 1e-4 {
        return 1.0;
    }
    let sigma = hs.powf(0.549) * mu.powf(0.309);
    (1.30 * hs / sigma).min(20.0).tanh()
}

/// ★ THE SNOW ROUTED DOWN THE SLOPE over a raster of heights `h` (metres, `NAN` where none) `w` a side of `cell_m` cells,
/// `depth` its snow in place (metres): from the highest cell down, a cell steeper than [`SHED_SLOPE_DEG`] keeps at most its
/// hold ([`hold_m`]) and passes the surplus to its neighbours lower on the snow's own surface (their ground and the snow their
/// slope holds of what they have), each by Quinn et al. 1991's
/// multiple-flow weight `tan β·L` (the slope to it over its distance, times the contour length it crosses: half a cell to a side
/// neighbour, `√2/4` of one to a corner) — the split that carries a plane's flow down its own fall line at any angle to the
/// grid (ruling B282; a split by the drop alone sends twice a side's share down the corners, the 45° fans). Mass is kept but
/// for what leaves the raster's edge.
pub fn route(h: &[f64], w: usize, cell_m: f64, depth: &mut [f64]) {
    let n = h.len();
    let rows = n / w.max(1);
    let neighbours = |i: usize| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        (-1i64..=1)
            .flat_map(move |dy| (-1i64..=1).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| dx != 0 || dy != 0)
            .filter_map(move |(dx, dy)| {
                let (xx, yy) = (x + dx, y + dy);
                let corner = dx != 0 && dy != 0;
                ((xx >= 0) & (yy >= 0) & (xx < w as i64) & (yy < rows as i64)).then(|| {
                    (
                        (yy as usize) * w + xx as usize,
                        if corner {
                            cell_m * std::f64::consts::SQRT_2
                        } else {
                            cell_m
                        },
                        if corner {
                            std::f64::consts::SQRT_2 / 4.0
                        } else {
                            0.5
                        },
                    )
                })
            })
    };
    let held = |i: usize| h[i].is_finite();
    // Each cell's steepest descent on the ground, degrees.
    let theta: Vec<f64> = (0..n)
        .map(|i| {
            if !held(i) {
                return 0.0;
            }
            neighbours(i)
                .filter(|&(j, _, _)| held(j))
                .map(|(j, l, _)| ((h[i] - h[j]) / l).atan().to_degrees())
                .fold(0.0, f64::max)
        })
        .collect();
    let hold: Vec<f64> = theta.iter().map(|&t| hold_m(t)).collect();
    // A cell's snow surface: its ground and the snow that stands there (what its slope holds of what it has received; the
    // surplus still to pass on is not standing).
    let surface = |j: usize, depth: &[f64]| h[j] + depth[j].min(hold[j]);
    let mut order: Vec<usize> = (0..n).filter(|&i| held(i)).collect();
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]).then(a.cmp(&b)));
    let mut lower: Vec<(usize, f64)> = Vec::with_capacity(8);
    for &i in &order {
        if depth[i] <= hold[i] {
            continue;
        }
        let surplus = depth[i] - hold[i];
        depth[i] = hold[i];
        let top = h[i] + depth[i];
        lower.clear();
        lower.extend(
            neighbours(i)
                .filter(|&(j, _, _)| held(j) && surface(j, depth) < top)
                .map(|(j, l, c)| (j, (top - surface(j, depth)) / l * c)),
        );
        let total: f64 = lower.iter().map(|&(_, f)| f).sum();
        if total > 0.0 {
            for &(j, f) in &lower {
                depth[j] += surplus * f / total;
            }
        }
    }
}

/// ★ THE DEPOSIT'S DEPTHS over a raster of heights `h` (metres over the sea, `NAN` where none) `w` a side of `cell_m` cells:
/// each cell over the line `line_m` (metres over the sea) starts with one year's residual `gain·(z − line)` ([`route`]s it
/// down); each cell's routed snow, metres — over the line the snow its slope holds there, under it the depth that reaches it
/// before the summer. The drawing keeps it where it passes the melt at the pixel's own height, `G·(line − z)` ([`lasting_m`]).
#[must_use]
pub fn deposit_depths(h: &[f64], w: usize, cell_m: f64, line_m: f64, gain: f64) -> Vec<f64> {
    let mut depth: Vec<f64> = h
        .iter()
        .map(|&z| {
            if z.is_finite() {
                (gain * (z - line_m)).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    route(h, w, cell_m, &mut depth);
    depth
}

/// The snow lasting at a point `below_m` under the line with `depth_m` routed to it (the band's gain `gain`): the depth less the
/// summer's extra melt there, `G·(line − z)`; nought where the melt wins.
#[must_use]
pub fn lasting_m(depth_m: f64, below_m: f64, gain: f64) -> f64 {
    (depth_m - gain * below_m.max(0.0)).max(0.0)
}

/// ★ A DEPTH'S BYTE: sixteen steps, nought none, then `DEPTH_FLOOR_M·2^((k − 1)/2)` (5 cm to 6.4 m, √2 apart); the drawing
/// decodes it as [`byte_depth_m`].
#[must_use]
pub fn depth_level(depth_m: f64) -> u8 {
    if depth_m < DEPTH_FLOOR_M {
        return 0;
    }
    ((2.0 * (depth_m / DEPTH_FLOOR_M).log2()).round() as i64 + 1).clamp(1, 15) as u8
}

/// A [`depth_level`]'s depth, metres.
#[must_use]
pub fn byte_depth_m(level: u8) -> f64 {
    if level == 0 {
        0.0
    } else {
        DEPTH_FLOOR_M * 2f64.powf((f64::from(level) - 1.0) / 2.0)
    }
}

/// The least depth a texel carries, metres (SnowSlide's 5 cm floor).
pub const DEPTH_FLOOR_M: f64 = 0.05;

/// ★ ONE TILE'S DEPOSIT PLANE from the 128 m book (`side` its cells a side, `cell_m` their size): its cells' heights and the
/// halo's from the tiles round it (none where a tile is not held: the raster ends there), the routed depths over the whole,
/// the tile's own square kept as bytes ([`depth_byte`]) in rows. `None` where the tile itself is not held.
#[must_use]
pub fn tile_plane(
    book: &FineBook,
    key: TileKey,
    (side, cell_m): (usize, f64),
    (line_m, gain): (f64, f64),
) -> Option<Vec<u8>> {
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
    let depths = deposit_depths(&h, w, cell_m, line_m, gain);
    let halo = HALO as usize;
    Some(
        (0..side * side)
            .map(|k| depths[(k / side + halo) * w + k % side + halo])
            .map(depth_byte)
            .collect(),
    )
}

/// A plane's byte of a depth: decimetres, to 25.5 m (deeper snow stands only where no slope sheds it).
#[must_use]
pub fn depth_byte(depth_m: f64) -> u8 {
    (depth_m.clamp(0.0, 25.5) * 10.0).round() as u8
}

/// ★ THE HALO a 16 m tile's plane routes round it, in its cells (1 km): the 16 m pass moves the 128 m deposit into the ground's
/// own hollows, a local move, so a path into the tile starts inside it.
pub const FINE_HALO: i64 = 64;

/// ★ ONE 16 m TILE'S DEPOSIT PLANE (ruling B282): the 16 m heights of the tile and [`FINE_HALO`] round it (`h`, metres over
/// the sea, `NAN` where no 16 m tile is held), each cell's snow `input` the 128 m routed depth read at its centre, routed down
/// the 16 m ground ([`route`]) — the 128 m level says how much snow comes down, the 16 m ground where it lies; the tile's own
/// square kept as bytes ([`depth_byte`]) of each cell's EXTRA over its own year's residual under the line `line_m` and the gain
/// ([`extra_m`]).
#[must_use]
pub fn fine_plane(
    h: &[f64],
    mut input: Vec<f64>,
    (side, cell_m): (usize, f64),
    (line_m, gain): (f64, f64),
) -> Vec<u8> {
    let w = side + 2 * FINE_HALO as usize;
    route(h, w, cell_m, &mut input);
    let halo = FINE_HALO as usize;
    (0..side * side)
        .map(|k| (k / side + halo) * w + k % side + halo)
        .map(|i| depth_byte(extra_m(input[i], h[i], (line_m, gain))))
        .collect()
}

/// ★ THE DEPOSIT'S EXTRA, metres: a cell's routed depth `routed_m` over its own year's residual at its height `z_m` under the
/// line `line_m` (`gain·(z − line)` over it, nought under it); nought where it holds less (a face that shed). The drawing adds it
/// to the pixel's own residual, `gain·(z − line)` on the pixel's own line, so the line's law is the case of no extra.
#[must_use]
pub fn extra_m(routed_m: f64, z_m: f64, (line_m, gain): (f64, f64)) -> f64 {
    if !z_m.is_finite() {
        return 0.0;
    }
    (routed_m - (gain * (z_m - line_m)).max(0.0)).max(0.0)
}

/// A plane's id: its realm's ground (the artifact's digest), the realm, its level's cell (metres, as bits), its tile and the
/// line's words (the line over the sea and the gain, as bits).
type PlaneId = ([u64; 2], RealmId, u64, TileKey, (u64, u64));
/// The planes kept by id, and their ids oldest first.
type PlaneStore = (BTreeMap<PlaneId, Arc<Vec<u8>>>, VecDeque<PlaneId>);

/// ★ THE DEPOSIT PLANES KEPT, per ground, realm, level, tile and line.
#[derive(Debug, Default)]
pub struct SnowPlanes {
    store: Mutex<PlaneStore>,
}

impl SnowPlanes {
    fn lock(&self) -> std::sync::MutexGuard<'_, PlaneStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The plane kept under `id`, if any.
    fn get(&self, id: &PlaneId) -> Option<Arc<Vec<u8>>> {
        self.lock().0.get(id).map(Arc::clone)
    }

    /// Keeps `plane` under `id` (the oldest dropped past [`KEPT_PLANES`]).
    fn put(&self, id: PlaneId, plane: Vec<u8>) -> Arc<Vec<u8>> {
        let plane = Arc::new(plane);
        let mut store = self.lock();
        if store.0.insert(id, Arc::clone(&plane)).is_none() {
            store.1.push_back(id);
        }
        while store.1.len() > KEPT_PLANES {
            if let Some(old) = store.1.pop_front() {
                store.0.remove(&old);
            }
        }
        plane
    }
}

/// ★ A PIECE'S DEPOSIT FIELD: the routed depths over one face of one realm's ground — the 128 m book's planes, and the 16 m
/// book's where it is given and holds the tile (ruling B282) — each plane fetched once a tile; the line at each tile's middle
/// node ([`SnowField::line_m`]).
pub struct SnowField<'a> {
    pub book: &'a FineBook,
    /// The 16 m book, where the piece's rung reads it.
    pub finer: Option<&'a FineBook>,
    pub planes: &'a SnowPlanes,
    pub ground: [u64; 2],
    pub realm: RealmId,
    pub face: Face,
    /// The line over the sea at a node `(i, j)` of the face's macro lattice, and the gain.
    pub line_m: &'a dyn Fn(i32, i32) -> f64,
    pub gain: f64,
    held: BTreeMap<(i32, i32), Option<Arc<Vec<u8>>>>,
    held_fine: BTreeMap<(i32, i32), Option<Arc<Vec<u8>>>>,
}

impl<'a> SnowField<'a> {
    /// A field over `face` of the 128 m book `book` (and the 16 m book `finer`, where given).
    #[must_use]
    pub fn new(
        (book, finer): (&'a FineBook, Option<&'a FineBook>),
        planes: &'a SnowPlanes,
        (ground, realm): ([u64; 2], RealmId),
        face: Face,
        (line_m, gain): (&'a dyn Fn(i32, i32) -> f64, f64),
    ) -> SnowField<'a> {
        SnowField {
            book,
            finer,
            planes,
            ground,
            realm,
            face,
            line_m,
            gain,
            held: BTreeMap::new(),
            held_fine: BTreeMap::new(),
        }
    }

    /// A level's cell, metres.
    fn cell_m(book: &FineBook) -> f64 {
        f64::from(vd_seed::ladder::cell_m(book.level().rung()))
    }

    /// The line at the middle node of `book`'s tile `(tx, ty)`.
    fn tile_line(&self, book: &FineBook, (tx, ty): (i32, i32)) -> f64 {
        let shift = book.level().tile_nodes_shift();
        let mid = (1i32 << shift) >> 1;
        (self.line_m)((tx << shift) + mid, (ty << shift) + mid)
    }

    /// The id of `book`'s tile `tile`'s plane.
    fn id(&self, book: &FineBook, tile: (i32, i32)) -> PlaneId {
        let line = self.tile_line(book, tile);
        (
            self.ground,
            self.realm,
            Self::cell_m(book).to_bits(),
            TileKey {
                face: self.face,
                tx: tile.0,
                ty: tile.1,
            },
            (line.to_bits(), self.gain.to_bits()),
        )
    }

    /// A plane's depth at its cell `(x, y)` of the face, metres.
    fn read(plane: &[u8], shift: u32, (x, y): (i64, i64)) -> f64 {
        let mask = (1i64 << shift) - 1;
        f64::from(plane[(((y & mask) << shift) | (x & mask)) as usize]) / 10.0
    }

    /// The routed depth of the 128 m cell `(x, y)` of the face, metres; `None` off the face or where its tile is not held.
    pub fn cell(&mut self, x: i64, y: i64) -> Option<f64> {
        let n = i64::from(self.book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = self.book.side_shift();
        let tile = ((x >> s) as i32, (y >> s) as i32);
        if !self.held.contains_key(&tile) {
            let book = self.book;
            let id = self.id(book, tile);
            let plane = self.planes.get(&id).or_else(|| {
                let line = self.tile_line(book, tile);
                let key = id.3;
                tile_plane(
                    book,
                    key,
                    (book.side(), Self::cell_m(book)),
                    (line, self.gain),
                )
                .map(|p| self.planes.put(id, p))
            });
            self.held.insert(tile, plane);
        }
        self.held[&tile]
            .as_deref()
            .map(|p| Self::read(p, s, (x, y)))
    }

    /// The extra ([`extra_m`]) of the 128 m cell `(x, y)` of the face over its own residual, metres; nought where not held.
    fn extra_cell(&mut self, x: i64, y: i64) -> f64 {
        let Some(routed) = self.cell(x, y) else {
            return 0.0;
        };
        let book = self.book;
        let s = book.side_shift();
        let line = self.tile_line(book, ((x >> s) as i32, (y >> s) as i32));
        let z = book
            .sample0(self.face, x, y)
            .map_or(f64::NAN, |q| f64::from(q) / 4.0);
        extra_m(routed, z, (line, self.gain))
    }

    /// The bilinear read at the point `(u, v)` (cells; a cell `i` spans `[i, i + 1)`) of the cells' values `f`.
    fn bilinear(u: f64, v: f64, mut f: impl FnMut(i64, i64) -> f64) -> f64 {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
        let (a, b, c, e) = (f(x, y), f(x + 1, y), f(x, y + 1), f(x + 1, y + 1));
        (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + e * tx) * ty
    }

    /// The routed depth at the point `(u, v)` of the face in its 128 m cells, bilinear between the four cells' centres round it
    /// (nought for a cell not held), so the field has no cell's square.
    pub fn at(&mut self, u: f64, v: f64) -> f64 {
        Self::bilinear(u, v, |x, y| self.cell(x, y).unwrap_or(0.0))
    }

    /// The extra at the point `(u, v)` of the face in its 128 m cells, bilinear as [`SnowField::at`].
    pub fn extra_at(&mut self, u: f64, v: f64) -> f64 {
        Self::bilinear(u, v, |x, y| self.extra_cell(x, y))
    }

    /// The 16 m cells to a 128 m cell.
    fn fine_ratio(&self) -> Option<f64> {
        self.finer
            .map(|f| f64::from(f.edge_cells()) / f64::from(self.book.edge_cells()))
    }

    /// ★ The extra of the 16 m cell `(x, y)` of the face, metres ([`fine_plane`] on its tile); `None` without the 16 m book,
    /// off the face, or where its tile is not held.
    pub fn fine_cell(&mut self, x: i64, y: i64) -> Option<f64> {
        let fine = self.finer?;
        let r = self.fine_ratio()?;
        let n = i64::from(fine.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = fine.side_shift();
        let tile = ((x >> s) as i32, (y >> s) as i32);
        if !self.held_fine.contains_key(&tile) {
            let id = self.id(fine, tile);
            let plane = match self.planes.get(&id) {
                Some(p) => Some(p),
                None => {
                    let side = fine.side();
                    let (x0, y0) = (
                        i64::from(tile.0) * side as i64 - FINE_HALO,
                        i64::from(tile.1) * side as i64 - FINE_HALO,
                    );
                    if fine
                        .sample0(self.face, x0 + FINE_HALO, y0 + FINE_HALO)
                        .is_none()
                    {
                        None
                    } else {
                        let w = side + 2 * FINE_HALO as usize;
                        let mut h = Vec::with_capacity(w * w);
                        let mut input = Vec::with_capacity(w * w);
                        for k in 0..w * w {
                            let (fx, fy) = (x0 + (k % w) as i64, y0 + (k / w) as i64);
                            let z = fine
                                .sample0(self.face, fx, fy)
                                .map_or(f64::NAN, |q| f64::from(q) / 4.0);
                            h.push(z);
                            input.push(if z.is_finite() {
                                self.at((fx as f64 + 0.5) / r, (fy as f64 + 0.5) / r)
                            } else {
                                0.0
                            });
                        }
                        let line = self.tile_line(fine, tile);
                        let plane =
                            fine_plane(&h, input, (side, Self::cell_m(fine)), (line, self.gain));
                        Some(self.planes.put(id, plane))
                    }
                }
            };
            self.held_fine.insert(tile, plane);
        }
        self.held_fine[&tile]
            .as_deref()
            .map(|p| Self::read(p, s, (x, y)))
    }

    /// The extra at the point `(u, v)` of the face in its 128 m cells: bilinear between the four 16 m cells' centres round it
    /// where the 16 m book is given (a 16 m cell not held reads the 128 m field at its centre), else [`SnowField::extra_at`].
    pub fn point(&mut self, u: f64, v: f64) -> f64 {
        let Some(r) = self.fine_ratio() else {
            return self.extra_at(u, v);
        };
        Self::bilinear(u * r, v * r, |a, b| match self.fine_cell(a, b) {
            Some(v) => v,
            None => self.extra_at((a as f64 + 0.5) / r, (b as f64 + 0.5) / r),
        })
    }

    /// ★ A TEXEL'S DEPOSIT: the mean extra ([`extra_m`]) over the square centred on `(u, v)` (128 m cells) with side `span`, on
    /// a grid of at least four points a side and at least one a cell of the finest level given, each point read bilinearly
    /// ([`SnowField::point`]).
    pub fn depth(&mut self, (u, v): (f64, f64), span: f64) -> f64 {
        let cells = span * self.fine_ratio().unwrap_or(1.0);
        let points = (cells.ceil() as usize).clamp(4, 16);
        let mut sum = 0.0;
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                sum += self.point(pu, pv);
            }
        }
        sum / (points * points) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_face_over_the_line_feeds_its_gully_below_it() {
        // A 2 km face falling north at 45° into a gully floor 300 m under the line, then a gentle plain.
        let (w, cell) = (40usize, 128.0);
        let line = 3_000.0;
        let h: Vec<f64> = (0..w * w)
            .map(|k| {
                let y = (k / w) as f64;
                (3_000.0 + 2_000.0 - 128.0 * y).max(2_700.0 - 5.0 * y)
            })
            .collect();
        let gain = 0.0055;
        let depths = deposit_depths(&h, w, cell, line, gain);
        let below: Vec<usize> = (0..w * w).filter(|&k| h[k] < line).collect();
        assert!(!below.is_empty());
        assert!(
            below
                .iter()
                .any(|&k| lasting_m(depths[k], line - h[k], gain) > 0.5),
            "the gully under the face keeps snow"
        );
        // Over the line a steep cell keeps at most its hold.
        assert!(
            (0..w * w)
                .filter(|&k| h[k] >= line + 200.0)
                .all(|k| depths[k] <= hold_m(45.0) + 1e-9)
        );
        // With no gain (no snow over any line) nothing reaches under it.
        assert!(
            deposit_depths(&h, w, cell, line, 0.0)
                .iter()
                .all(|&s| s == 0.0)
        );
    }

    #[test]
    fn a_plane_carries_its_flow_down_its_own_fall_line() {
        // A plane falling at 60° toward 30° off the grid's column; snow put along one short row at the top. The split carries
        // the deposit's outline down the fall line.
        let (w, cell) = (121usize, 16.0);
        let (a, dir) = (60f64.to_radians().tan(), 30f64.to_radians());
        let h: Vec<f64> = (0..w * w)
            .map(|k| {
                let (x, y) = ((k % w) as f64, (k / w) as f64);
                10_000.0 - a * cell * (x * dir.sin() + y * dir.cos())
            })
            .collect();
        let mut depth = vec![0.0; w * w];
        for x in 8..12 {
            depth[2 * w + x] = 500.0;
        }
        route(&h, w, cell, &mut depth);
        // The wetted outline (the cells that keep their hold) at a row far down: its middle on the fall line.
        let row = 100usize;
        let hold = hold_m(60.0);
        let wet: Vec<usize> = (0..w)
            .filter(|&x| depth[row * w + x] >= hold * 0.999)
            .collect();
        let (lo, hi) = (wet[0] as f64, wet[wet.len() - 1] as f64);
        let along = ((lo + hi) / 2.0 - 9.5) / (row - 2) as f64;
        assert!(
            (along - dir.tan()).abs() < 0.05,
            "the outline's lean {along:.3} against the fall line's {:.3}",
            dir.tan()
        );
    }

    #[test]
    fn a_depth_byte_steps_by_the_root_of_two() {
        assert_eq!(depth_level(0.01), 0);
        assert_eq!(depth_level(DEPTH_FLOOR_M), 1);
        assert_eq!(byte_depth_m(0), 0.0);
        assert!((byte_depth_m(3) - 2.0 * DEPTH_FLOOR_M).abs() < 1e-12);
        assert_eq!(depth_level(100.0), 15);
        for k in 1..=15u8 {
            assert_eq!(depth_level(byte_depth_m(k)), k);
        }
        assert_eq!(lasting_m(2.0, 100.0, 0.005), 1.5);
        assert_eq!(lasting_m(0.2, 100.0, 0.005), 0.0);
    }

    #[test]
    fn the_hold_and_the_share_follow_their_laws() {
        assert!(hold_m(20.0).is_infinite());
        assert!((hold_m(45.0) - 120.0 * (-5.4f64).exp()).abs() < 1e-12);
        assert_eq!(hold_m(85.0), 0.05);
        assert_eq!(helbig_share(0.0, 30.0), 0.0);
        assert_eq!(helbig_share(1.0, 0.0), 1.0);
        assert!((helbig_share(0.542, 45.0) - 0.80).abs() < 0.01);
    }
}
