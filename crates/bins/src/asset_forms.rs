//! ★ B214's TRY IN THE GAME (option 1, behind the shard's `VD_TRY_FORMS`; off by default): the owner's mountain assets
//! (`*.f32` square height forms in `0..1`, the try's import from the NatureManufacture meshes, kept outside git) as the start
//! of a transient erosion of the 128 m solve (`vd_terrain::fine::l1::TransientForm`), placed by the 8 km world.
//!
//! The placement (the bench's `surface_bench --form`, the same law): a form per macro node over a window two nodes wide
//! (`cos²` each axis, so the four windows over a point sum to one and every edge fades to nought), picked, turned and
//! mirrored by a hash of the node and the world's digest, weighted by the node's mountain share (its 3 × 3 rows' range over
//! [`MOUNTAIN_FROM_M`]–[`MOUNTAIN_FULL_M`], the try's numbers). The erosion's time `VD_TRY_FORMS_YEARS` (a million years by
//! default; the landscape's own time is owed). The stored tiles take their own input word ([`salt`]), so today's tiles and the
//! try's never mix; the window's client reads a fresh disk cache.

use std::sync::LazyLock;
use vd_terrain::artifact::Artifact;
use vd_terrain::fine::delaunay::Dir;
use vd_terrain::macro_lattice::MacroLattice;

/// The macro range under which a node keeps the law's own ground, in metres (the try's number).
pub const MOUNTAIN_FROM_M: f64 = 300.0;
/// The macro range from which a node's start is the asset whole, in metres (the try's number).
pub const MOUNTAIN_FULL_M: f64 = 900.0;
/// The erosion's time when `VD_TRY_FORMS_YEARS` names none.
pub const DEFAULT_YEARS: f64 = 1.0e6;
/// A massif's radius, in macro nodes, drawn between these (the try's numbers: the square window's half width was one node).
pub const MASSIF_SCALE_FROM: f64 = 1.0;
pub const MASSIF_SCALE_TO: f64 = 1.5;
/// The norm the massifs over a point combine by (the try's number: high enough that the highest leads, low enough that a
/// saddle is soft).
pub const MASSIF_NORM: i32 = 4;
/// The transient's step when `VD_TRY_FORMS_STEP` names none (the implicit step is stable at any length; 50 kyr keeps a
/// million years to twenty steps a tile).
pub const STEP_YEARS: f64 = 5.0e4;

/// One form: its square heights in `0..1`, its side, its mean.
pub struct Form {
    pub heights: Vec<f32>,
    pub side: usize,
    pub mean: f64,
}

impl Form {
    /// The form at `(p, r)` in `[−1, 1]²`, bilinear, held at the border.
    #[must_use]
    pub fn at(&self, p: f64, r: f64) -> f64 {
        let last = (self.side - 1) as f64;
        let (fx, fy) = (
            ((p + 1.0) / 2.0 * last).clamp(0.0, last - 1e-9),
            ((r + 1.0) / 2.0 * last).clamp(0.0, last - 1e-9),
        );
        let (x0, y0) = (fx as usize, fy as usize);
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        let h = |a: usize, b: usize| f64::from(self.heights[b * self.side + a]);
        (h(x0, y0) * (1.0 - ax) + h(x0 + 1, y0) * ax) * (1.0 - ay)
            + (h(x0, y0 + 1) * (1.0 - ax) + h(x0 + 1, y0 + 1) * ax) * ay
    }
}

/// The try's forms and years, when `VD_TRY_FORMS` names a folder holding any.
pub struct TryForms {
    pub forms: Vec<Form>,
    pub years: f64,
    pub step_years: f64,
    /// ★ B215 step 3: THE MASSIFS ON IRREGULAR CENTRES (`VD_TRY_FORMS_IRREGULAR=1`, the bench's `--irregular`) in place of
    /// one form per node over a square window. MEASURED on the square windows: their weighted mean averages four massifs into
    /// a low blur, and their highest shows the 8 km grid's squares. Here each mountain node's massif stands at a seeded
    /// offset within half a node, [`MASSIF_SCALE_FROM`]–[`MASSIF_SCALE_TO`] nodes in radius, inside a round `cos²` window,
    /// and the massifs over a point combine by their [`MASSIF_NORM`]-norm (a soft highest: each keeps its own shape, two
    /// meet in a saddle).
    pub irregular: bool,
}

/// Every `*.f32` square form in `dir` (heights in `0..1`), by name.
#[must_use]
pub fn load_forms(dir: &str) -> Vec<Form> {
    let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map(|r| r.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    names.retain(|p| p.extension().is_some_and(|x| x == "f32"));
    names.sort();
    names
        .iter()
        .filter_map(|p| {
            let bytes = std::fs::read(p).ok()?;
            let heights: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let side = (heights.len() as f64).sqrt() as usize;
            (side * side == heights.len() && side > 1).then(|| {
                let mean =
                    heights.iter().map(|&h| f64::from(h)).sum::<f64>() / heights.len() as f64;
                Form {
                    heights,
                    side,
                    mean,
                }
            })
        })
        .collect()
}

static TRY: LazyLock<Option<TryForms>> = LazyLock::new(|| {
    let dir = std::env::var("VD_TRY_FORMS").ok()?;
    let forms = load_forms(&dir);
    let years = std::env::var("VD_TRY_FORMS_YEARS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_YEARS);
    let step_years = std::env::var("VD_TRY_FORMS_STEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(STEP_YEARS);
    let irregular = std::env::var("VD_TRY_FORMS_IRREGULAR").is_ok_and(|v| v == "1");
    tracing::info!(%dir, forms = forms.len(), years, step_years, irregular, "B214's TRY: the owner's mountains start the 128 m ground's erosion");
    (!forms.is_empty()).then_some(TryForms {
        forms,
        years,
        step_years,
        irregular,
    })
});

/// The try, when the shard's switch names forms.
#[must_use]
pub fn try_forms() -> Option<&'static TryForms> {
    TRY.as_ref()
}

/// ★ THE STRUCTURE INTERIM'S GROUND SWITCH (rulings B246, B247 item 2; `VD_BENCH_STRUCTURE_GROUND=1`, never the
/// product's — the drawing half is the game's since B247 item 1): the fine solves read no bed at a fixed radius — a
/// basement massive, a layered stack eroding as its stack (`vd_terrain::fine::refine::BedLaw`'s `structure`). Read once;
/// it sets the generator's switch before any solve and salts the tiles' words ([`salt`]).
static STRUCTURE: LazyLock<bool> = LazyLock::new(|| {
    let on = std::env::var("VD_BENCH_STRUCTURE_GROUND").is_ok_and(|v| v.trim() == "1");
    vd_terrain::fine::refine::set_structure_bench(on);
    // ★ The cap-rock bench's retirement (B247 item 2's bench) set beside it, before any solve.
    read_cap_rock_bench();
    if on {
        tracing::info!(
            "B247's bench: the fine solves read the structure interim's ground half (no beds at a fixed radius)"
        );
    }
    on
});

/// ★ THE CAP-ROCK BENCH'S RETIREMENT ON THE BENCH (ruling B247 item 2; `VD_BENCH_CAP_ROCK_OFF=1`, never the product's): the
/// column rule's terrace pulls no tread toward a hard bed's top (`vd_terrain::body::set_cap_rock_retired_bench`). Read by
/// every host that builds chunks — the client at its start, the shard with the fine solves' switches. No tile is keyed by
/// it: the fine solves never read the terrace.
pub fn read_cap_rock_bench() {
    if std::env::var("VD_BENCH_CAP_ROCK_OFF").is_ok_and(|v| v.trim() == "1") {
        vd_terrain::body::set_cap_rock_retired_bench(true);
        tracing::info!(
            "B247's bench: the cap-rock bench is retired (no terrace over the fine ground)"
        );
    }
}

/// Whether the structure interim's bench switch is on ([`STRUCTURE`]); the first call sets the generator's.
#[must_use]
pub fn structure_bench() -> bool {
    *STRUCTURE
}

/// The try's own word folded into a stored tile's input word, so its tiles never meet today's — and the structure
/// interim's ground half (ruling B247 item 2), so its tiles never meet today's either.
#[must_use]
pub fn salt(word: u64) -> u64 {
    let word = if structure_bench() {
        vd_seed::digest::fnv1a_u64(word, 0x000B_2465_7C7E_0001_u64)
    } else {
        word
    };
    match try_forms() {
        Some(t) => vd_seed::digest::fnv1a_u64(
            vd_seed::digest::fnv1a_u64(word, 0x000B_214F_0E4A_55E7_u64),
            t.years.to_bits()
                ^ t.step_years.to_bits().rotate_left(17)
                ^ t.forms.len() as u64
                ^ u64::from(t.irregular) << 63,
        ),
        None => word,
    }
}

/// A node's massif: its form, turn (radians), mirror, centre's offset from the node (nodes, each within a half) and radius
/// (nodes).
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub form: usize,
    pub turn: f64,
    pub mirrored: bool,
    pub offset: (f64, f64),
    pub scale: f64,
}

/// A node's draw, SplitMix64 of the node and the world's salt (the bench's own draw; the offset and the radius after the
/// first three words, so the square windows' draw is unchanged).
#[must_use]
pub fn draw(node: u32, salt: u64, count: usize) -> Draw {
    let mut q = u64::from(node) ^ salt;
    let mut next = || {
        q = q.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut r = q;
        r = (r ^ (r >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        r = (r ^ (r >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        r ^ (r >> 31)
    };
    let unit = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64;
    let form = (next() % count as u64) as usize;
    let turn = unit(next()) * std::f64::consts::TAU;
    let mirrored = next() & 1 == 1;
    let offset = (unit(next()) - 0.5, unit(next()) - 0.5);
    let scale = MASSIF_SCALE_FROM + unit(next()) * (MASSIF_SCALE_TO - MASSIF_SCALE_FROM);
    Draw {
        form,
        turn,
        mirrored,
        offset,
        scale,
    }
}

/// A node's mountain share: its 3 × 3 rows' range over [`MOUNTAIN_FROM_M`]–[`MOUNTAIN_FULL_M`].
#[must_use]
pub fn mountain_share(lattice: &MacroLattice, artifact: &Artifact, node: u32) -> f64 {
    let z = |n: u32| f64::from(artifact.rows[n as usize].z_m);
    let (mut lo, mut hi) = (z(node), z(node));
    for n in lattice.neighbours(node) {
        if n != vd_terrain::macro_lattice::NO_NODE {
            lo = lo.min(z(n));
            hi = hi.max(z(n));
        }
    }
    ((hi - lo - MOUNTAIN_FROM_M) / (MOUNTAIN_FULL_M - MOUNTAIN_FROM_M)).clamp(0.0, 1.0)
}

/// Every node's mountain share ([`mountain_share`]), read once per world (B215 step 4: the placement reads each node's share
/// many times a point).
#[must_use]
pub fn shares(lattice: &MacroLattice, artifact: &Artifact) -> Vec<f32> {
    (0..lattice.node_count() as u32)
        .map(|n| mountain_share(lattice, artifact, n) as f32)
        .collect()
}

/// Each point's `(mountain share, form, years)` at `d` by the placement law: the share the four windows' sum, the form their
/// centred sum or (with [`TryForms::irregular`]) the massifs on irregular centres, and — where `years` gives each node's erosion
/// time — the share-weighted geometric mean of the windows' times; `salt` the world's digest's second word (read once by the
/// caller: the digest is not free).
#[must_use]
pub fn at(
    t: &TryForms,
    lattice: &MacroLattice,
    shares: &[f32],
    salt: u64,
    years: Option<&[f64]>,
    d: &Dir,
) -> (f64, f64, Option<f64>) {
    let one = (1u64 << 40) as f64;
    let v = [
        d[0].raw() as f64 / one,
        d[1].raw() as f64 / one,
        d[2].raw() as f64 / one,
    ];
    let face = vd_seed::bend::face_of(v);
    let (ft, fs) = vd_seed::bend::face_coords(face, v);
    let edge = f64::from(lattice.edge);
    let u = (vd_seed::bend::unbend(ft) + 1.0) / 2.0 * edge - 0.5;
    let w = (vd_seed::bend::unbend(fs) + 1.0) / 2.0 * edge - 0.5;
    let (iu, iw) = (u.floor(), w.floor());
    let (mut share, mut shape, mut ln_years) = (0.0, 0.0, 0.0);
    for (du, dw) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
        let (nu, nw) = (iu + du, iw + dw);
        if nu < 0.0 || nw < 0.0 || nu >= edge || nw >= edge {
            continue;
        }
        let (x, y) = (u - nu, w - nw);
        let weight = (std::f64::consts::FRAC_PI_2 * x).cos().powi(2)
            * (std::f64::consts::FRAC_PI_2 * y).cos().powi(2);
        let node = lattice.index(face, nu as i32, nw as i32);
        let s = f64::from(shares[node as usize]);
        if s <= 0.0 {
            continue;
        }
        share += weight * s;
        if let Some(y) = years {
            ln_years += weight * s * y[node as usize].max(1.0).ln();
        }
        if t.irregular {
            continue;
        }
        let pick = draw(node, salt, t.forms.len());
        let f = &t.forms[pick.form];
        let (c, sn) = (pick.turn.cos(), pick.turn.sin());
        let (mut p, r) = (c * x - sn * y, sn * x + c * y);
        if pick.mirrored {
            p = -p;
        }
        shape += weight * (f.at(p, r) - f.mean);
    }
    if t.irregular {
        shape = massifs(t, lattice, shares, salt, face, (u, w));
    }
    let years = years.and_then(|_| (share > 0.0).then(|| (ln_years / share).exp()));
    (share, shape, years)
}

/// ★ THE MASSIFS OVER A POINT `(u, w)` (node units on `face`), [`TryForms::irregular`]: every mountain node within reach, its
/// massif at its own centre and radius inside a round `cos²` window, combined by their [`MASSIF_NORM`]-norm.
fn massifs(
    t: &TryForms,
    lattice: &MacroLattice,
    shares: &[f32],
    salt: u64,
    face: vd_seed::bend::Face,
    (u, w): (f64, f64),
) -> f64 {
    let edge = lattice.edge as i32;
    let reach = (MASSIF_SCALE_TO + 0.5).ceil() as i32;
    let (cu, cw) = (u.round() as i32, w.round() as i32);
    let mut sum = 0.0;
    for nu in cu - reach..=cu + reach {
        for nw in cw - reach..=cw + reach {
            if nu < 0 || nw < 0 || nu >= edge || nw >= edge {
                continue;
            }
            let node = lattice.index(face, nu, nw);
            if shares[node as usize] <= 0.0 {
                continue;
            }
            let pick = draw(node, salt, t.forms.len());
            let x = (u - f64::from(nu) - pick.offset.0) / pick.scale;
            let y = (w - f64::from(nw) - pick.offset.1) / pick.scale;
            let d = (x * x + y * y).sqrt();
            if d >= 1.0 {
                continue;
            }
            let weight = (std::f64::consts::FRAC_PI_2 * d).cos().powi(2);
            let (c, sn) = (pick.turn.cos(), pick.turn.sin());
            let (mut p, r) = (c * x - sn * y, sn * x + c * y);
            if pick.mirrored {
                p = -p;
            }
            sum += (weight * t.forms[pick.form].at(p, r)).powi(MASSIF_NORM);
        }
    }
    sum.powf(1.0 / f64::from(MASSIF_NORM))
}
