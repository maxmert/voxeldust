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
//! - under the line a deposit stays where it is deeper than the summer's extra melt there, `G·(line − z)` ([`lasting_m`]);
//! - its share of the ground Helbig et al. 2015's `tanh(1.30·HS/σ)`, `σ = HS^0.549·μ^0.309`, `μ = tan θ/√2` (the drawing's).
//!
//! The plane is the client's own look — nothing crosses, no host reads it; a tile's plane is computed once and kept. A material
//! texel carries the mean routed depth over its footprint ([`SnowField::depth`], read bilinearly — no cell's square), and the
//! drawing keeps the snow at each pixel where that depth passes the melt at THE PIXEL'S OWN HEIGHT, `G·(line − z)`, so the
//! deposit's edge follows the ground's own contours down the gully, never a texel's grid (B233).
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

/// ★ THE DEPOSIT'S DEPTHS over a raster of heights `h` (metres over the sea, `NAN` where none) `w` a side of `cell_m` cells:
/// each cell's routed snow UNDER the line `line_m` (metres over the sea; the band's gain `gain`, metres of snow a metre over
/// the line) — the depth that reaches it before the summer; nought over the line (the line's own snow is the drawing's) and
/// where no height. The drawing keeps it where it passes the melt at the pixel's own height, `G·(line − z)` ([`lasting_m`]).
#[must_use]
pub fn deposit_depths(h: &[f64], w: usize, cell_m: f64, line_m: f64, gain: f64) -> Vec<f64> {
    let n = h.len();
    let rows = n / w.max(1);
    let neighbours = |i: usize| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        (-1i64..=1)
            .flat_map(move |dy| (-1i64..=1).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| dx != 0 || dy != 0)
            .filter_map(move |(dx, dy)| {
                let (xx, yy) = (x + dx, y + dy);
                ((xx >= 0) & (yy >= 0) & (xx < w as i64) & (yy < rows as i64)).then(|| {
                    (
                        (yy as usize) * w + xx as usize,
                        cell_m * ((dx * dx + dy * dy) as f64).sqrt(),
                    )
                })
            })
    };
    let held = |i: usize| h[i].is_finite();
    // Each cell's steepest descent, degrees.
    let theta: Vec<f64> = (0..n)
        .map(|i| {
            if !held(i) {
                return 0.0;
            }
            neighbours(i)
                .filter(|&(j, _)| held(j))
                .map(|(j, l)| ((h[i] - h[j]) / l).atan().to_degrees())
                .fold(0.0, f64::max)
        })
        .collect();
    let mut depth: Vec<f64> = (0..n)
        .map(|i| {
            if held(i) {
                (gain * (h[i] - line_m)).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..n).filter(|&i| held(i)).collect();
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]).then(a.cmp(&b)));
    for &i in &order {
        let hold = hold_m(theta[i]);
        if depth[i] <= hold {
            continue;
        }
        let surplus = depth[i] - hold;
        depth[i] = hold;
        let top = h[i] + depth[i];
        let lower: Vec<(usize, f64)> = neighbours(i)
            .filter(|&(j, _)| held(j) && h[j] + depth[j] < top)
            .map(|(j, _)| (j, top - (h[j] + depth[j])))
            .collect();
        let total: f64 = lower.iter().map(|&(_, dz)| dz).sum();
        if total > 0.0 {
            for (j, dz) in lower {
                depth[j] += surplus * dz / total;
            }
        }
    }
    (0..n)
        .map(|i| {
            if !held(i) || h[i] >= line_m {
                return 0.0;
            }
            depth[i]
        })
        .collect()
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
/// halo's from the tiles round it (none where a tile is not held: the raster ends there), the depths over the whole, the
/// tile's own square kept as bytes (decimetres, to 25.5 m) in rows. `None` where the tile itself is not held.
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
            .map(|v| (v.clamp(0.0, 25.5) * 10.0).round() as u8)
            .collect(),
    )
}

/// A plane's id: its realm's ground (the artifact's digest), the realm, its tile and the line's words (the line over the sea
/// and the gain, as bits).
type PlaneId = ([u64; 2], RealmId, TileKey, (u64, u64));
/// The planes kept by id, and their ids oldest first.
type PlaneStore = (BTreeMap<PlaneId, Arc<Vec<u8>>>, VecDeque<PlaneId>);

/// ★ THE DEPOSIT PLANES KEPT, per ground, realm, tile and line.
#[derive(Debug, Default)]
pub struct SnowPlanes {
    store: Mutex<PlaneStore>,
}

impl SnowPlanes {
    /// The plane of `key` on the ground `ground` of `realm` under the line `line` (`(line_m, gain)`), kept or computed now.
    pub fn plane(
        &self,
        (ground, realm): ([u64; 2], RealmId),
        book: &FineBook,
        key: TileKey,
        cell_m: f64,
        line: (f64, f64),
    ) -> Option<Arc<Vec<u8>>> {
        let id = (ground, realm, key, (line.0.to_bits(), line.1.to_bits()));
        let lock = || {
            self.store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if let Some(p) = lock().0.get(&id) {
            return Some(Arc::clone(p));
        }
        let plane = Arc::new(tile_plane(book, key, (book.side(), cell_m), line)?);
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
}

/// ★ A PIECE'S DEPOSIT FIELD: the shares over one face of one realm's 128 m ground, its planes fetched once a tile; the line at
/// each tile's middle latitude ([`SnowField::line_m`]).
pub struct SnowField<'a> {
    pub book: &'a FineBook,
    pub planes: &'a SnowPlanes,
    pub ground: [u64; 2],
    pub realm: RealmId,
    pub face: Face,
    pub cell_m: f64,
    /// The line over the sea at a tile `(tx, ty)` of the face, and the gain.
    pub line_m: &'a dyn Fn(i32, i32) -> f64,
    pub gain: f64,
    held: BTreeMap<(i32, i32), Option<Arc<Vec<u8>>>>,
}

impl<'a> SnowField<'a> {
    /// A field over `face` of the 128 m book `book`.
    #[must_use]
    pub fn new(
        book: &'a FineBook,
        planes: &'a SnowPlanes,
        (ground, realm): ([u64; 2], RealmId),
        (face, cell_m): (Face, f64),
        (line_m, gain): (&'a dyn Fn(i32, i32) -> f64, f64),
    ) -> SnowField<'a> {
        SnowField {
            book,
            planes,
            ground,
            realm,
            face,
            cell_m,
            line_m,
            gain,
            held: BTreeMap::new(),
        }
    }

    /// The routed depth of the 128 m cell `(x, y)` of the face, metres; `None` off the face or where its tile is not held.
    pub fn cell(&mut self, x: i64, y: i64) -> Option<f64> {
        let n = i64::from(self.book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = self.book.side_shift();
        let tile = ((x >> s) as i32, (y >> s) as i32);
        let (book, planes, ground, realm, face, cell_m, gain) = (
            self.book,
            self.planes,
            self.ground,
            self.realm,
            self.face,
            self.cell_m,
            self.gain,
        );
        let line = (self.line_m)(tile.0, tile.1);
        let plane = self.held.entry(tile).or_insert_with(|| {
            planes.plane(
                (ground, realm),
                book,
                TileKey {
                    face,
                    tx: tile.0,
                    ty: tile.1,
                },
                cell_m,
                (line, gain),
            )
        });
        let mask = (1i64 << s) - 1;
        plane
            .as_ref()
            .map(|p| f64::from(p[(((y & mask) << s) | (x & mask)) as usize]) / 10.0)
    }

    /// The depth at the point `(u, v)` of the face in its 128 m cells (a cell `i` spans `[i, i + 1)`), bilinear between the
    /// four cells' centres round it (nought for a cell not held), so the field has no cell's square.
    pub fn at(&mut self, u: f64, v: f64) -> f64 {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
        let mut d = |a: i64, b: i64| self.cell(a, b).unwrap_or(0.0);
        let (a, b, c, e) = (d(x, y), d(x + 1, y), d(x, y + 1), d(x + 1, y + 1));
        (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + e * tx) * ty
    }

    /// ★ A TEXEL'S DEPOSIT DEPTH: the mean routed depth over the square centred on `(u, v)` (128 m cells) with side `span`, on
    /// a grid of at least four points a side and at least one a cell, each point read bilinearly.
    pub fn depth(&mut self, (u, v): (f64, f64), span: f64) -> f64 {
        let points = (span.ceil() as usize).clamp(4, 16);
        let mut sum = 0.0;
        for b in 0..points {
            for a in 0..points {
                let pu = u + span * ((a as f64 + 0.5) / points as f64 - 0.5);
                let pv = v + span * ((b as f64 + 0.5) / points as f64 - 0.5);
                sum += self.at(pu, pv);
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
        // Over the line nothing is carried (the line's own snow is the drawing's).
        assert!(
            (0..w * w)
                .filter(|&k| h[k] >= line)
                .all(|k| depths[k] == 0.0)
        );
        // With no gain (no snow over any line) nothing reaches under it.
        assert!(
            deposit_depths(&h, w, cell, line, 0.0)
                .iter()
                .all(|&s| s == 0.0)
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
