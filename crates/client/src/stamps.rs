//! ★ B213's TRY — THE OWNER'S TERRAIN STAMPS BLENDED INTO THE DRAWN GROUND (client-only, behind `VD_STAMPS`; off by default).
//!
//! The owner's NatureManufacture stamps (sculpted eroded hills and mountains, kept outside git) placed by the 8 km world:
//! one stamp per macro node, over a window two nodes wide with a `cos²` weight in each axis (the four windows over any
//! point sum to one, so neighbouring stamps blend without a seam); the stamp picked, turned and mirrored by a hash of the
//! node; its height the RANGE of the macro rows over the node's 3 × 3 neighbourhood; laid on the macro field's own smooth
//! surface ([`vd_terrain::artifact::sample_z`]). Where the land is mountainous the stamped surface takes the place of the
//! fine ground's own relief: the share is the node's range over [`MOUNTAIN_FROM_M`]–[`MOUNTAIN_FULL_M`] (the try's named
//! numbers, not a law). The water stays where the fine ground's own law put it. The renderer loads the stamps
//! ([`install`]); [`crate::artifact_book::ArtifactCache::field_at_rung`] wraps its field when they are here. A TRY: no
//! tests yet; HR5's coverage is owed if the owner keeps it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use vd_recipe::Gi;
use vd_seed::bend::Face;
use vd_terrain::artifact::{Side, ZField};
use vd_terrain::fine::read::{FineWater, FineZ};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::units::{LENGTH_BITS, STEPS_PER_M};

/// The macro range under which a node keeps its own fine ground whole, in metres (the try's number).
pub const MOUNTAIN_FROM_M: f64 = 300.0;
/// The macro range from which a node's ground is the stamped surface whole, in metres (the try's number).
pub const MOUNTAIN_FULL_M: f64 = 900.0;

/// One stamp: a square of heights in `[0, 1]` and its mean.
pub struct Stamp {
    pub side: usize,
    pub heights: Vec<u16>,
    pub mean: f64,
}

impl Stamp {
    /// The stamp at `(s, t)` in `[0, 1]²`, bilinear, held at the border.
    fn at(&self, s: f64, t: f64) -> f64 {
        let n = self.side;
        let x = (s.clamp(0.0, 1.0) * (n - 1) as f64).min((n - 1) as f64 - 1e-9);
        let y = (t.clamp(0.0, 1.0) * (n - 1) as f64).min((n - 1) as f64 - 1e-9);
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let h = |a: usize, b: usize| f64::from(self.heights[b * n + a]) / 65_535.0;
        let top = h(x0, y0) * (1.0 - fx) + h(x0 + 1, y0) * fx;
        let bottom = h(x0, y0 + 1) * (1.0 - fx) + h(x0 + 1, y0 + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

static STAMPS: OnceLock<Arc<Vec<Stamp>>> = OnceLock::new();

/// The try's own counts: cells stamped on the held rows, on the coarser level where a row was missing, and left on the
/// law's ground (no row at either).
pub static STAMPED: AtomicU64 = AtomicU64::new(0);
pub static STAMPED_COARSE: AtomicU64 = AtomicU64::new(0);
pub static UNSTAMPED: AtomicU64 = AtomicU64::new(0);

/// The renderer's one hand-in of the loaded stamps; a second call is ignored.
pub fn install(stamps: Vec<Stamp>) {
    let _ = STAMPS.set(Arc::new(stamps));
}

/// The stamps, when the renderer loaded them.
#[must_use]
pub fn installed() -> Option<Arc<Vec<Stamp>>> {
    STAMPS.get().filter(|s| !s.is_empty()).cloned()
}

/// A node's draw: `(stamp, turn in radians, mirrored)`, from SplitMix64 of the node and the world's salt.
fn draw(node: u32, salt: u64, count: usize) -> (usize, f64, bool) {
    let mut x = u64::from(node) ^ salt;
    let mut next = || {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let k = (next() % count as u64) as usize;
    let turn = (next() >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
    (k, turn, next() & 1 == 1)
}

/// ★ THE FIELD WITH THE STAMPS: every macro word and the water from `inner`; a held fine height blended toward the
/// stamped surface by the node's mountain share.
pub struct StampedField {
    pub inner: Arc<dyn ZField + Send + Sync>,
    pub lattice: MacroLattice,
    /// The whole level one coarser and its lattice: read where the held rows lack a node the stamp reads.
    pub coarse: Option<(Arc<dyn ZField + Send + Sync>, MacroLattice)>,
    pub stamps: Arc<Vec<Stamp>>,
    pub salt: u64,
}

impl StampedField {
    /// The range of the macro rows over the node `(face, ni, nj)` and its eight neighbours, in metres: on the held rows,
    /// else on the coarser level about the node's parent; and whether the coarser level answered.
    fn range_m(&self, face: Face, ni: i32, nj: i32) -> Option<(f64, bool)> {
        let range = |field: &dyn ZField, lattice: &MacroLattice, node: u32| -> Option<f64> {
            let mut lo = i32::from(field.z_m(node)?);
            let mut hi = lo;
            for n in lattice.neighbours(node) {
                let z = i32::from(field.z_m(n)?);
                lo = lo.min(z);
                hi = hi.max(z);
            }
            Some(f64::from(hi - lo))
        };
        if let Some(r) = range(
            &*self.inner,
            &self.lattice,
            self.lattice.index(face, ni, nj),
        ) {
            return Some((r, false));
        }
        let (field, lattice) = self.coarse.as_ref()?;
        range(&**field, lattice, lattice.index(face, ni >> 1, nj >> 1)).map(|r| (r, true))
    }

    /// The cell's height `z` (the height's unit) blended toward the stamped surface; `z` where the cell's windows leave
    /// the face or a row is missing.
    fn blend(&self, face: Face, cell_rung: u8, i: i32, j: i32, z: Gi) -> Gi {
        match self.stamped(face, cell_rung, i, j, z) {
            Some((stamped, coarse)) => {
                if coarse { &STAMPED_COARSE } else { &STAMPED }.fetch_add(1, Ordering::Relaxed);
                stamped
            }
            None => {
                UNSTAMPED.fetch_add(1, Ordering::Relaxed);
                z
            }
        }
    }

    fn stamped(&self, face: Face, cell_rung: u8, i: i32, j: i32, z: Gi) -> Option<(Gi, bool)> {
        let per_node = f64::from(self.lattice.cells_per_node);
        let scale = f64::from(1u32 << cell_rung);
        let u = (f64::from(i) + 0.5) * scale / per_node - 0.5;
        let v = (f64::from(j) + 0.5) * scale / per_node - 0.5;
        let (iu, iv) = (u.floor(), v.floor());
        let edge = f64::from(self.lattice.edge);
        if iu < 0.0 || iv < 0.0 || iu + 1.0 >= edge || iv + 1.0 >= edge {
            return None;
        }
        let mut coarse = false;
        let rows = match vd_terrain::artifact::sample_z(&self.lattice, self, face, cell_rung, i, j)
        {
            Some(rows) => rows,
            None => {
                let (field, lattice) = self.coarse.as_ref()?;
                coarse = true;
                vd_terrain::artifact::sample_z(lattice, &**field, face, cell_rung, i, j)?
            }
        };
        let (mut relief_m, mut share) = (0.0, 0.0);
        for (du, dv) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let (nu, nv) = (iu + du, iv + dv);
            let (x, y) = (u - nu, v - nv);
            let w = (std::f64::consts::FRAC_PI_2 * x).cos().powi(2)
                * (std::f64::consts::FRAC_PI_2 * y).cos().powi(2);
            let node = self.lattice.index(face, nu as i32, nv as i32);
            let (range, from_coarse) = self.range_m(face, nu as i32, nv as i32)?;
            coarse |= from_coarse;
            let (k, turn, mirrored) = draw(node, self.salt, self.stamps.len());
            let (c, s) = (turn.cos(), turn.sin());
            let (p, q) = (c * x - s * y, s * x + c * y);
            let p = if mirrored { -p } else { p };
            let stamp = &self.stamps[k];
            relief_m += w * range * (stamp.at((p + 1.0) / 2.0, (q + 1.0) / 2.0) - stamp.mean);
            share += w
                * ((range - MOUNTAIN_FROM_M) / (MOUNTAIN_FULL_M - MOUNTAIN_FROM_M)).clamp(0.0, 1.0);
        }
        let unit = (STEPS_PER_M as f64) * f64::from(1u32 << LENGTH_BITS);
        let target = rows.raw() as f64 + relief_m * unit;
        let blended = (1.0 - share) * z.raw() as f64 + share * target;
        Some((Gi::new(blended.round() as i64), coarse))
    }
}

impl ZField for StampedField {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.inner.z_m(node)
    }
    fn level(&self) -> u32 {
        self.inner.level()
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.inner.water_facies(node)
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.inner.province(node)
    }
    fn water_side(&self, node: u32) -> Option<Side> {
        self.inner.water_side(node)
    }
    fn fine_z(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineZ {
        match self.inner.fine_z(face, draw_rung, cell_rung, i, j) {
            FineZ::Held(z) => FineZ::Held(self.blend(face, cell_rung, i, j, z)),
            other => other,
        }
    }
    fn fine_z_block(
        &self,
        face: Face,
        rung: u8,
        first: (i32, i32),
        size: (usize, usize),
    ) -> Option<Vec<Gi>> {
        let block = self.inner.fine_z_block(face, rung, first, size)?;
        Some(
            block
                .into_iter()
                .enumerate()
                .map(|(k, z)| {
                    let (a, b) = ((k % size.0) as i32, (k / size.0) as i32);
                    self.blend(face, rung, first.0 + a, first.1 + b, z)
                })
                .collect(),
        )
    }
    fn fine_water_block(
        &self,
        face: Face,
        rung: u8,
        first: (i32, i32),
        size: (usize, usize),
    ) -> Option<Vec<FineWater>> {
        self.inner.fine_water_block(face, rung, first, size)
    }
    fn fine_water(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineWater {
        self.inner.fine_water(face, draw_rung, cell_rung, i, j)
    }
}
