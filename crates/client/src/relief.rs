//! ★ THE GROUND'S RELIEF NEAR THE EYE — ITS LAW (the near-eye relief design
//! `docs/investigation/2026-11-03/near_eye_displacement_design.md` §2.2 and §3 (b2); rulings B178 Q12, B180 item 3). Look only:
//! the shape the player stands on is the server's (SL10); this draws the ground materials' own height, in their true metres
//! (the import's R0, `vd_surface_import::relief`), where an eye can see it.
//!
//! **THE OCTAVE RULE.** Octave `m` of a layer — its height between mip `m` and mip `m + 1` — is a band of spread `σ_m`
//! (normalised; `A·σ_m` metres), a sine's amplitude `a_m = √2·A·σ_m`, its swing `2·a_m`. At distance `d` it stands with the
//! weight `clamp(swing / (θ·d) − 1, 0, 1)`: whole from two render pixels, gone at one (the sea's own form). The relief ends
//! where its coarsest octave's weight reaches nought: [`LayerRelief::reach_m`], by law, no radius set by hand.
//!
//! **THE SPACING.** At `d` the drawn grid's spacing is the coarsest whose chord misses every drawn octave by under half a
//! render pixel: a sine of amplitude `a` and wavelength `λ` sampled every `s` misses by `a·(2πs/λ)²/8`, so
//! `s ≤ (λ/π)·√(θ·d / (w·a))` with the octave's weight `w`; the band's wavelength is three of its mip's texels (the band
//! model of the design §2.1, two to four). [`LayerRelief::spacing_m`].
//!
//! **THE NODES** (the design §3 (b2), CDLOD after Strugar 2009 in our own code): per near piece a quadtree over a 64-cell
//! root at the piece's cell 0; a node of level `k` spans `32 / 2^k` cells with a grid of [`NODE_QUADS`]² quads, its lattice
//! `2^−k` cell — dyadic in cells, so every piece and both faces of an edge place the same points. A node is drawn when its
//! lattice meets the spacing the law asks at its nearest point; otherwise its four children are; a node wholly past the
//! reach is not drawn ([`select`]).
//!
//! **Example.** On the weathered rock face (A 0.101 m, R0) a walker's eye at 1.7 m over the ground sees its relief to about
//! 23 m; at the feet the law asks a spacing of a few centimetres, and past ~10 m one cell.

use std::f64::consts::{PI, SQRT_2};

use vd_core::glam::DVec3;

use crate::chunks::{ChunkGeometry, ray_triangle_m};

/// The texels along a ground material's side (the arrays' 4K, B178 Q8).
pub const LAYER_TEXELS: f64 = 4096.0;

/// The band model's wavelength of an octave, in its mip's texels (between Nyquist's two and the next mip's four).
pub const OCTAVE_WAVELENGTH_TEXELS: f64 = 3.0;

/// The quads along a node's side (a packing constant: one shared grid mesh of 33² vertices).
pub const NODE_QUADS: u32 = 32;

/// The cells a piece's quadtree root spans (the 62-cell piece inside it, cut by its square).
pub const ROOT_CELLS: u32 = 64;

/// The deepest level a node record holds: a lattice of `2^−8` cell (3.9 mm at rung 0's metre) — the quadtree's depth, a
/// packing bound; where the law asks finer, the finest level is drawn and the census counts it ([`Selection::starved`]).
pub const MAX_LEVEL: u32 = 8;

/// One ground material's relief, from the import's R0 measurements.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LayerRelief {
    /// Metres a unit of the normalised height carries.
    pub amplitude_m: f64,
    /// The normalised height's mean (the drawn relief is about it).
    pub height_mean: f64,
    /// Each octave's spread, normalised, mip 0 first.
    pub octave_spread: Vec<f64>,
    /// Refused for the relief (its swing passes F2's half metre): drawn flat.
    #[serde(default)]
    pub refused: bool,
    /// ★ Each mip's steepest slope of the height (metres a metre; the one a 255th of its texels pass), mip 0 first — the
    /// textures' own shadow marches only where the field can pass the star (ruling B188). Empty in a library made before it.
    #[serde(default)]
    pub steep_mips: Vec<f64>,
}

impl LayerRelief {
    /// Octave `m`'s amplitude in metres (a sine's, `√2·A·σ_m`); nought for a refused layer.
    #[must_use]
    pub fn octave_amplitude_m(&self, m: usize) -> f64 {
        let drawn = f64::from(u8::from(!self.refused));
        drawn * SQRT_2 * self.amplitude_m * self.octave_spread.get(m).copied().unwrap_or(0.0)
    }

    /// Octave `m`'s wavelength in metres on a layer of `real_size_m` (the band model).
    #[must_use]
    pub fn octave_wavelength_m(m: usize, real_size_m: f64) -> f64 {
        OCTAVE_WAVELENGTH_TEXELS * real_size_m / LAYER_TEXELS * f64::from(1u32 << m.min(31))
    }

    /// Octave `m`'s weight at `d` metres with a render pixel of `theta` radians: whole from two pixels, nought at one.
    #[must_use]
    pub fn seen(&self, m: usize, theta: f64, d: f64) -> f64 {
        (2.0 * self.octave_amplitude_m(m) / (theta * d) - 1.0).clamp(0.0, 1.0)
    }

    /// THE REACH: the farthest distance any octave stands (its swing one render pixel there).
    #[must_use]
    pub fn reach_m(&self, theta: f64) -> f64 {
        (0..self.octave_spread.len())
            .map(|m| 2.0 * self.octave_amplitude_m(m) / theta)
            .fold(0.0, f64::max)
    }

    /// THE SPACING the drawn octaves ask at `d` on a layer of `real_size_m`: the coarsest whose chord misses each by under
    /// half a render pixel; infinite where none is drawn.
    #[must_use]
    pub fn spacing_m(&self, real_size_m: f64, theta: f64, d: f64) -> f64 {
        (0..self.octave_spread.len())
            .map(|m| {
                let a = self.seen(m, theta, d) * self.octave_amplitude_m(m);
                let lambda = Self::octave_wavelength_m(m, real_size_m);
                if a > 0.0 {
                    lambda / PI * (theta * d / a).sqrt()
                } else {
                    f64::INFINITY
                }
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// The level whose lattice (`cell_m / 2^k`) meets `spacing_m`: nought where a cell does, [`MAX_LEVEL`] at most.
#[must_use]
pub fn level_for(spacing_m: f64, cell_m: f64) -> u32 {
    let ratio = cell_m / spacing_m;
    if ratio <= 1.0 {
        return 0;
    }
    (ratio.log2().ceil() as u32).min(MAX_LEVEL)
}

/// A drawn node: its corner in the piece's cells and its level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub x: f64,
    pub y: f64,
    pub level: u32,
}

impl Node {
    /// The cells along its side.
    #[must_use]
    pub fn cells(&self) -> f64 {
        f64::from(ROOT_CELLS / 2) / f64::from(1u32 << self.level)
    }
}

/// What a piece's selection drew.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    pub nodes: Vec<Node>,
    /// Nodes drawn at [`MAX_LEVEL`] where the law asked finer.
    pub starved: u32,
}

/// THE SELECTION of a piece's nodes for an eye at `eye` (the piece's cells, `[a, b]`) standing `height_m` over its ground,
/// on a rung of `cell_m`, the piece `edge` cells wide: the level each node's nearest point asks (`level_at(d)`, the law's
/// [`level_for`] of its spacing, or `None` past the reach), the coarsest that meets it.
pub fn select(
    eye: [f64; 2],
    height_m: f64,
    cell_m: f64,
    edge: f64,
    level_at: &dyn Fn(f64) -> Option<u32>,
) -> Selection {
    let mut out = Selection::default();
    let half = f64::from(ROOT_CELLS / 2);
    for (x, y) in [(0.0, 0.0), (half, 0.0), (0.0, half), (half, half)] {
        visit(
            Node { x, y, level: 0 },
            eye,
            height_m,
            cell_m,
            edge,
            level_at,
            &mut out,
        );
    }
    out
}

fn visit(
    node: Node,
    eye: [f64; 2],
    height_m: f64,
    cell_m: f64,
    edge: f64,
    level_at: &dyn Fn(f64) -> Option<u32>,
    out: &mut Selection,
) {
    let side = node.cells();
    if node.x >= edge || node.y >= edge {
        return;
    }
    // The node's nearest point to the eye, over the ground at the eye's height.
    let dx = (eye[0] - eye[0].clamp(node.x, node.x + side)) * cell_m;
    let dy = (eye[1] - eye[1].clamp(node.y, node.y + side)) * cell_m;
    let d = (dx * dx + dy * dy + height_m * height_m).sqrt();
    let Some(asked) = level_at(d) else {
        return;
    };
    if asked <= node.level || node.level == MAX_LEVEL {
        out.starved += u32::from(asked > node.level);
        out.nodes.push(node);
        return;
    }
    let h = side / 2.0;
    let level = node.level + 1;
    for (x, y) in [
        (node.x, node.y),
        (node.x + h, node.y),
        (node.x, node.y + h),
        (node.x + h, node.y + h),
    ] {
        visit(
            Node { x, y, level },
            eye,
            height_m,
            cell_m,
            edge,
            level_at,
            out,
        );
    }
}

/// The lattice cells a base mesh buckets along one axis, `−1..=62` (the halo's and the piece's own).
const BASE_CELLS: i32 = 64;

/// ★ THE DRAWN GROUND OF A PIECE as the relief's base reads it (the design §2 and §5): the piece's own drawn triangles —
/// its skirts left out, they hang under an edge and are no ground — bucketed by the lattice cells their vertices stand
/// in (the extractor's quanta, [`ChunkGeometry::detail_uv`]), so a radial's crossings are a lookup. The morph's
/// `ParentMesh` is NOT it: that holds every crossed edge of the box, the neighbours' halo included (its own doc: "never
/// a drawn mesh"), which R1 measured as a second sheet at a box's edge.
#[derive(Debug, PartialEq)]
pub struct BaseMesh {
    /// ★ THE KINDS THE PIECE DRAWS (bit a kind's id, `crate::ground_lattice::KINDS`): every texel's rock and cover kinds of
    /// its material map, both of each class — the layers whose relief it may carry, so its reach is theirs alone.
    pub materials: u32,
    origin: DVec3,
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    bucket_start: Vec<u32>,
    bucket_tris: Vec<u32>,
}

impl BaseMesh {
    /// The base mesh of a drawn piece; `None` for a piece without its places (no detail map).
    #[must_use]
    pub fn of(g: &ChunkGeometry) -> Option<BaseMesh> {
        if g.detail_uv.len() != g.vertices.len() {
            return None;
        }
        let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
        let skirt = g.skirt_start;
        let mut triangles: Vec<[u32; 3]> = g
            .triangles
            .iter()
            .filter(|t| t.iter().all(|v| *v < skirt))
            .copied()
            .collect();
        // ★ THE FLOOR UNDER THE WATER (the beach at a walker's eye, 2026-11-09): each sheet point less its depth along its
        // radial, at its ground vertex's place — so the relief stands on the sea floor where the water is drawn, under it.
        // MEASURED before: the base met no ground past the waterline, and rung 0 sunk under the relief showed there in
        // pale slivers along the water's edge (first walls, read as the piece origin's radius).
        let mut positions = g.vertices.clone();
        let mut places: Vec<u32> = (0..g.vertices.len() as u32).collect();
        let sea = &g.sea;
        let floor_of: Vec<Option<u32>> = (0..sea.vertices.len())
            .map(|i| {
                let ground = *sea.ground_of.get(i)?;
                g.detail_uv.get(ground as usize)?;
                let (v, r, d) = (sea.vertices[i], sea.radials[i], sea.depth_m[i][0]);
                positions.push([v[0] - r[0] * d, v[1] - r[1] * d, v[2] - r[2] * d]);
                places.push(ground);
                Some(positions.len() as u32 - 1)
            })
            .collect();
        triangles.extend(sea.triangles.iter().filter_map(|t| {
            Some([
                floor_of[t[0] as usize]?,
                floor_of[t[1] as usize]?,
                floor_of[t[2] as usize]?,
            ])
        }));
        // `detail_uv` (a floor point reads its ground vertex's) is the quanta past the halo's first column: one cell
        // more than the lattice's own.
        let cell = |v: u32| {
            let uv = g.detail_uv[places[v as usize] as usize];
            (
                (i32::from(uv[0]) - q).div_euclid(q),
                (i32::from(uv[1]) - q).div_euclid(q),
            )
        };
        let bucket = |a: i32, b: i32| {
            ((a + 1).clamp(0, BASE_CELLS - 1) * BASE_CELLS + (b + 1).clamp(0, BASE_CELLS - 1))
                as usize
        };
        let spans: Vec<[i32; 4]> = triangles
            .iter()
            .map(|t| {
                let c = t.map(cell);
                [
                    c[0].0.min(c[1].0).min(c[2].0),
                    c[0].0.max(c[1].0).max(c[2].0),
                    c[0].1.min(c[1].1).min(c[2].1),
                    c[0].1.max(c[1].1).max(c[2].1),
                ]
            })
            .collect();
        let cells = (BASE_CELLS * BASE_CELLS) as usize;
        let mut start = vec![0u32; cells + 1];
        for [a0, a1, b0, b1] in &spans {
            for a in *a0..=*a1 {
                for b in *b0..=*b1 {
                    start[bucket(a, b) + 1] += 1;
                }
            }
        }
        for c in 1..=cells {
            start[c] += start[c - 1];
        }
        let mut fill = start.clone();
        let mut tris = vec![0u32; start[cells] as usize];
        for (i, [a0, a1, b0, b1]) in spans.iter().enumerate() {
            for a in *a0..=*a1 {
                for b in *b0..=*b1 {
                    let c = bucket(a, b);
                    tris[fill[c] as usize] = i as u32;
                    fill[c] += 1;
                }
            }
        }
        let materials = g.detail.as_ref().map_or(0, |d| {
            let first = d
                .material
                .c
                .iter()
                .fold(0u32, |m, w| m | (1 << (w[1] & 31)) | (1 << (w[2] & 31)));
            // ★ Each class's second kind too (ruling B217's pairs; the plants' kinds, B220).
            d.material
                .d
                .iter()
                .fold(first, |m, w| m | (1 << (w[0] & 31)) | (1 << (w[2] & 31)))
        });
        Some(BaseMesh {
            materials,
            origin: DVec3::from_array(g.origin_m),
            positions,
            triangles,
            bucket_start: start,
            bucket_tris: tris,
        })
    }

    /// The piece's origin in the body's frame, metres.
    #[must_use]
    pub fn origin(&self) -> DVec3 {
        self.origin
    }

    fn position(&self, i: u32) -> DVec3 {
        let p = self.positions[i as usize];
        self.origin + DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
    }

    /// [`crossings_m`](Self::crossings_m) with each crossing's FACING: the cosine between its triangle's normal (the
    /// extractor's winding) and the radial — positive where the ground faces the sky, negative under a ceiling.
    #[must_use]
    pub fn crossings_facing(&self, a: i32, b: i32, dir: DVec3) -> Vec<(f64, f64)> {
        if !(-1..BASE_CELLS - 1).contains(&a) || !(-1..BASE_CELLS - 1).contains(&b) {
            return Vec::new();
        }
        let c = ((a + 1) * BASE_CELLS + b + 1) as usize;
        let mut hits: Vec<(f64, f64)> = self.bucket_tris
            [self.bucket_start[c] as usize..self.bucket_start[c + 1] as usize]
            .iter()
            .filter_map(|i| {
                let t = self.triangles[*i as usize];
                let (p0, p1, p2) = (
                    self.position(t[0]),
                    self.position(t[1]),
                    self.position(t[2]),
                );
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                ray_triangle_m(dir, p0, p1, p2).map(|r| (r, n.dot(dir)))
            })
            .collect();
        hits.sort_by(|x, y| x.0.total_cmp(&y.0));
        hits.dedup_by(|x, y| (x.0 - y.0).abs() < 1e-6);
        hits
    }

    /// Every radius at which the radial along the unit `dir` meets the drawn ground within lattice cell `(a, b)`,
    /// ascending; crossings within a micrometre are one (a shared edge answers for both its triangles).
    #[must_use]
    pub fn crossings_m(&self, a: i32, b: i32, dir: DVec3) -> Vec<f64> {
        if !(-1..BASE_CELLS - 1).contains(&a) || !(-1..BASE_CELLS - 1).contains(&b) {
            return Vec::new();
        }
        let c = ((a + 1) * BASE_CELLS + b + 1) as usize;
        let mut hits: Vec<f64> = self.bucket_tris
            [self.bucket_start[c] as usize..self.bucket_start[c + 1] as usize]
            .iter()
            .filter_map(|i| {
                let t = self.triangles[*i as usize];
                ray_triangle_m(
                    dir,
                    self.position(t[0]),
                    self.position(t[1]),
                    self.position(t[2]),
                )
            })
            .collect();
        hits.sort_by(f64::total_cmp);
        hits.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
        hits
    }
}

/// The base map's samples a cell (the design §2.3: a vertex-centred lattice of an eighth of a cell).
pub const BASE_PER_CELL: u32 = 8;

/// How much farther out the second ray's ground must stand to be read instead of the first's, metres.
const RE_READ_M: f64 = 0.01;

/// How far aside the second ray of a sample is read, in cells (a hair: a seam's crack between two pieces' f32 vertices
/// is micrometres; this is 2 mm at rung 0's metre).
const HAIR_CELLS: f64 = 1.0 / 512.0;

/// ★ A SAMPLE NO RAY MET, UNDER THE WATER (the water's place at a shore: the top's own triangles are no ground): it stands
/// this many metres under the nearest sample that met the ground — twice the relief's swing bound (F2's half metre), so the
/// relief there runs under the water's surface and meets it at the waterline; a stated rule, not a law. MEASURED before
/// (2026-11-09, the beach at a walker's eye): read as the reference radius, the piece origin's, tens of metres off the
/// ground at a shore, every such sample stood a wall; cut instead, the waterline showed slivers of the sunk water.
pub const MISSING_DIP_M: f32 = 1.0;

/// ★ EACH SAMPLE NO RAY MET (NaN) of a base map `side` samples a side takes the height of the nearest sample that met the
/// ground (by steps along its rows and columns) less [`MISSING_DIP_M`]; a map with no such sample keeps its NaNs.
pub fn fill_missing(heights: &mut [f32], side: usize) {
    let mut from = heights.to_vec();
    let mut queue: std::collections::VecDeque<usize> = (0..heights.len())
        .filter(|&k| heights[k].is_finite())
        .collect();
    while let Some(k) = queue.pop_front() {
        let (i, j) = (k % side, k / side);
        let near = [
            (i > 0).then(|| k - 1),
            (i + 1 < side).then_some(k + 1),
            (j > 0).then(|| k - side),
            (j + 1 < side).then_some(k + side),
        ];
        for n in near.into_iter().flatten() {
            if from[n].is_nan() {
                from[n] = from[k];
                heights[n] = from[k] - MISSING_DIP_M;
                queue.push_back(n);
            }
        }
    }
}

/// ★ A PIECE'S BASE MAP (the design §2 and §5.2; R1): the drawn ground's height at every point of an eighth-cell lattice
/// over the piece, and its column grid — so the relief's vertex finds the drawn ground at any lattice point by two
/// bilinear reads. MEASURED (R1, the walker): within 0.5–2.5 mm of the drawn ground between samples at the 99.9th
/// percentile; 22–63 ms a piece on one core.
#[derive(Clone, Debug, PartialEq)]
pub struct BaseMap {
    /// Samples along a side: `edge · BASE_PER_CELL + 1`.
    pub side: u32,
    /// Each sample's height over the reference radius, metres, rows of `side` (NaN: no ground on the radial).
    pub heights: Vec<f32>,
    /// The reference radius, metres: the piece origin's own.
    pub reference_m: f64,
    /// The column grid at every whole lattice point (`edge + 1` a side): the point at the reference radius relative to the
    /// piece's origin and the unit radial, `[px, py, pz, rx, ry, rz]`.
    pub columns: Vec<[f32; 6]>,
    /// Samples whose second ray (a hair aside) met the ground farther out than the first: a seam's crack.
    pub reread: u32,
    /// Samples no ray met.
    pub missing: u32,
}

/// ★ BUILD A PIECE'S BASE MAP from the base meshes around it — its own column's and its neighbours', each with the lattice
/// offset of its piece (`(dx·edge, dy·edge, mesh)`: a piece's last cells are covered by the neighbour's triangles) — the
/// unit radial at any lattice point `(a, b)` of the piece (`dir_at`), the piece's origin and its edge in cells. Each
/// sample is the OUTERMOST crossing (R1: the ground is a height field with sealed caves under it, and a cave whose roof
/// lies in the next radial key keeps its floor drawn under the ground), of its own ray and a second a hair aside.
pub fn base_map(
    around: &[(i32, i32, &BaseMesh)],
    dir_at: &dyn Fn(f64, f64) -> DVec3,
    origin: DVec3,
    edge: i32,
) -> BaseMap {
    let outermost = |a: f64, b: f64| -> Option<f64> {
        let d = dir_at(a, b);
        around
            .iter()
            .flat_map(|(ox, oy, m)| {
                m.crossings_m(
                    (a - f64::from(*ox)).floor() as i32,
                    (b - f64::from(*oy)).floor() as i32,
                    d,
                )
            })
            .reduce(f64::max)
    };
    let per = f64::from(BASE_PER_CELL);
    let side = edge as u32 * BASE_PER_CELL + 1;
    let reference_m = origin.length();
    let last = f64::from(edge) - 1e-9;
    let mut heights = Vec::with_capacity((side * side) as usize);
    let (mut reread, mut missing) = (0u32, 0u32);
    for j in 0..side {
        for i in 0..side {
            // A lattice point on the piece's last line reads the cell below it.
            let (a, b) = (
                (f64::from(i) / per).min(last),
                (f64::from(j) / per).min(last),
            );
            let first = outermost(a, b);
            // The second ray steps toward the inside of the sample's own cell.
            let inward = |l: f64| {
                if l - l.floor() > 0.5 {
                    l - HAIR_CELLS
                } else {
                    l + HAIR_CELLS
                }
            };
            let second = outermost(inward(a), inward(b));
            let r = match (first, second) {
                // The second counts only past a centimetre farther out — a crack's signature (the first ray fell
                // through to a hidden floor metres under); otherwise it read a point 2 mm aside on a slope.
                (Some(x), Some(y)) if y > x + RE_READ_M => {
                    reread += 1;
                    Some(y)
                }
                (Some(x), _) => Some(x),
                (None, y) => y,
            };
            missing += u32::from(r.is_none());
            heights.push(r.map_or(f32::NAN, |r| (r - reference_m) as f32));
        }
    }
    fill_missing(&mut heights, side as usize);
    let columns = (0..=edge)
        .flat_map(|j| (0..=edge).map(move |i| (i, j)))
        .map(|(i, j)| {
            let r = dir_at(f64::from(i), f64::from(j));
            let p = r * reference_m - origin;
            [
                p.x as f32, p.y as f32, p.z as f32, r.x as f32, r.y as f32, r.z as f32,
            ]
        })
        .collect();
    BaseMap {
        side,
        heights,
        reference_m,
        columns,
        reread,
        missing,
    }
}

/// ★ THE UNIT RADIAL of a point of a piece's lattice: the piece `(face, x, y)` at a rung of `n_l` cells along a face's edge
/// and `edge` cells a piece, the point `(a, b)` in the piece's cell-centre coordinates (a cell's centre at its index) — the
/// face's bend at the point's own face parameter, `(2g + 1)/n_l − 1` (MEASURED 7 mm sideways at most against the drawn
/// vertices' own directions at the walker).
#[must_use]
pub fn lattice_dir(
    face: vd_seed::bend::Face,
    n_l: u32,
    (x, y): (i32, i32),
    edge: i32,
    (a, b): (f64, f64),
) -> DVec3 {
    let param =
        |piece: i32, l: f64| (2.0 * (f64::from(piece * edge) + l) + 1.0) / f64::from(n_l) - 1.0;
    DVec3::from_array(vd_seed::bend::direction(face, param(x, a), param(y, b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drawn piece of two level triangles at radius `r` over cell (0, 0) along +x, and a skirt triangle hanging under
    /// them.
    fn level_piece(r: f32) -> ChunkGeometry {
        let q = vd_terrain::VERTEX_QUANTUM as u16;
        ChunkGeometry {
            key: vd_terrain::ChunkKey {
                face: vd_seed::bend::Face::PosX,
                rung: 0,
                x: 0,
                y: 0,
                z: 0,
            },
            origin_m: [0.0; 3],
            morph_m: Vec::new(),
            morph_fallbacks: 0,
            morph_seam: 0,
            sink_m: 0.0,
            stand_in_sink_m: 0.0,
            vertices: vec![
                [r, -1.0, -1.0],
                [r, 3.0, -1.0],
                [r, -1.0, 3.0],
                [r - 5.0, -1.0, -1.0],
            ],
            normals: Vec::new(),
            packed_normals: Vec::new(),
            morph_normals: Vec::new(),
            surface: Vec::new(),
            heights: Vec::new(),
            quarters: Vec::new(),
            // Places one cell past the halo's first column: the vertices stand in cell (0, 0), the skirt's too.
            detail_uv: vec![[q, q], [q + 200, q], [q, q + 200], [q, q]],
            detail: None,
            radials: Vec::new(),
            triangles: vec![[0, 1, 2], [0, 1, 3]],
            bounds: ([0.0; 3], [0.0; 3]),
            skirt_start: 3,
            field_level: crate::chunks::NO_FIELD,
            built_on: None,
            rough: false,
            coarse: false,
            coarse_ground: false,
            canopy_wait: Vec::new(),
            own_ground: None,
            previous_m: Vec::new(),
            sea: crate::chunks::SeaSheet::default(),
            dry: false,
            far: false,
            thinned: false,
            floor: None,
        }
    }

    #[test]
    fn the_base_map_reads_the_outermost_ground_and_its_columns() {
        // Two sheets over cell (0, 0) along +x: a hidden floor at 95 m and the ground at 100 m; a one-cell piece whose
        // every lattice point looks along +x.
        let mut g = level_piece(100.0);
        g.vertices
            .extend([[95.0, -1.0, -1.0], [95.0, 3.0, -1.0], [95.0, -1.0, 3.0]]);
        let q = vd_terrain::VERTEX_QUANTUM as u16;
        g.detail_uv.extend([[q, q], [q + 200, q], [q, q + 200]]);
        g.triangles.push([4, 5, 6]);
        // The skirt vertex moves past the new ones so the floor is ground, not skirt.
        g.skirt_start = 7;
        g.triangles.retain(|t| *t != [0, 1, 3]);
        let base = BaseMesh::of(&g).expect("its places");
        let origin = DVec3::new(100.0, 0.0, 0.0);
        let map = base_map(&[(0, 0, &base)], &|_, _| DVec3::X, origin, 1);
        assert_eq!(map.side, BASE_PER_CELL + 1);
        assert_eq!(map.reference_m, 100.0);
        assert!(map.heights.iter().all(|h| *h == 0.0), "{map:?}");
        assert_eq!((map.reread, map.missing), (0, 0));
        assert_eq!(map.columns.len(), 4);
        assert_eq!(map.columns[0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        // Nothing around: every sample missing.
        let none = base_map(&[], &|_, _| DVec3::X, origin, 1);
        assert_eq!(none.missing, none.side * none.side);
        assert!(none.heights[0].is_nan());
    }

    /// ★ THE FLOOR UNDER THE WATER: where a piece draws water, its base reads the floor under it (each sheet point less its
    /// depth along its radial), at its ground vertex's place.
    #[test]
    fn the_base_reads_the_floor_under_the_water() {
        let mut g = level_piece(100.0);
        // The water over cell (0, 0): no ground triangle there, a sheet 3 m deep on the ground vertices' places.
        g.triangles.retain(|t| *t == [0, 1, 3]);
        g.sea = crate::chunks::SeaSheet {
            vertices: g.vertices[..3].to_vec(),
            radials: vec![[1.0, 0.0, 0.0]; 3],
            depth_m: vec![[3.0, 3.0]; 3],
            triangles: vec![[0, 1, 2]],
            ground_of: vec![0, 1, 2],
            ..Default::default()
        };
        let base = BaseMesh::of(&g).expect("its places");
        let origin = DVec3::new(100.0, 0.0, 0.0);
        let map = base_map(&[(0, 0, &base)], &|_, _| DVec3::X, origin, 1);
        assert_eq!(map.missing, 0);
        assert!(
            map.heights.iter().all(|h| (*h + 3.0).abs() < 1e-4),
            "{map:?}"
        );
        // A point with no ground vertex reads no floor: the water alone, nothing under it.
        g.sea.ground_of = vec![0, u32::MAX, 2];
        let none = BaseMesh::of(&g).expect("its places");
        let map = base_map(&[(0, 0, &none)], &|_, _| DVec3::X, origin, 1);
        assert_eq!(map.missing, map.side * map.side);
    }

    /// ★ A SAMPLE NO RAY MET STANDS UNDER THE WATER: the nearest sample that met the ground less the dip, by steps along the
    /// rows and columns; a map with none keeps its NaNs.
    #[test]
    fn a_sample_no_ray_met_stands_a_dip_under_its_nearest_ground() {
        let n = f32::NAN;
        // Three a side: the ground on the first column only (heights 1, 2, 3 down it).
        let mut h = vec![1.0, n, n, 2.0, n, n, 3.0, n, n];
        fill_missing(&mut h, 3);
        let d = MISSING_DIP_M;
        assert_eq!(
            h,
            vec![
                1.0,
                1.0 - d,
                1.0 - d,
                2.0,
                2.0 - d,
                2.0 - d,
                3.0,
                3.0 - d,
                3.0 - d
            ]
        );
        let mut none = vec![n; 4];
        fill_missing(&mut none, 2);
        assert!(none.iter().all(|h| h.is_nan()));
    }

    #[test]
    fn a_seams_crack_is_read_again_a_hair_aside() {
        // The ground over cell (0, 0) only from a hair aside: the first ray misses, the second meets it.
        let base = BaseMesh::of(&level_piece(100.0)).expect("its places");
        let dir = |a: f64, _b: f64| if a > 0.0 { DVec3::X } else { DVec3::Y };
        let map = base_map(&[(0, 0, &base)], &dir, DVec3::new(100.0, 0.0, 0.0), 1);
        assert_eq!(map.missing, 0);
        assert_eq!(map.heights[0], 0.0);
        // A second ray farther out than the first is counted.
        let floor = BaseMesh::of(&level_piece(90.0)).expect("its places");
        let map = base_map(
            &[(0, 0, &floor), (0, 0, &base)],
            &|a, _| {
                if a > 0.0 {
                    DVec3::X
                } else {
                    DVec3::new(1.0, 1e-9, 0.0).normalize()
                }
            },
            DVec3::new(100.0, 0.0, 0.0),
            1,
        );
        assert_eq!(map.missing, 0);
    }

    #[test]
    fn a_lattice_point_reads_its_face_parameter() {
        use vd_seed::bend::Face;
        // The face's centre cell pair of a two-cell face: the points at its two centres lie either side of the axis.
        let d = lattice_dir(Face::PosX, 2, (0, 0), 1, (0.5, 0.5));
        assert!((d - DVec3::X).length() < 1e-12, "{d:?}");
        let off = lattice_dir(Face::PosX, 2, (0, 0), 1, (0.0, 0.5));
        assert!(off.x < 1.0 && (off.length() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_base_mesh_answers_the_drawn_ground_without_its_skirts() {
        let base = BaseMesh::of(&level_piece(100.0)).expect("its places");
        assert_eq!(base.crossings_m(0, 0, DVec3::X), vec![100.0]);
        // Outside the bucketed cells, or a cell holding nothing: no crossing.
        assert!(base.crossings_m(5, 5, DVec3::X).is_empty());
        assert!(base.crossings_m(70, 0, DVec3::X).is_empty());
        // A piece without its places has no base.
        let mut bare = level_piece(100.0);
        bare.detail_uv.clear();
        assert!(BaseMesh::of(&bare).is_none());
    }

    /// The weathered rock face's R0 numbers, rounded (2.7 m scan).
    fn rock_face() -> LayerRelief {
        LayerRelief {
            amplitude_m: 0.101,
            height_mean: 0.575,
            octave_spread: vec![
                0.002, 0.003, 0.004, 0.006, 0.008, 0.011, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06,
            ],
            refused: false,
            steep_mips: Vec::new(),
        }
    }

    const THETA: f64 = 0.859e-3;

    #[test]
    fn an_octave_is_whole_from_two_pixels_and_gone_at_one() {
        let r = rock_face();
        let swing = 2.0 * r.octave_amplitude_m(11);
        assert_eq!(r.seen(11, THETA, swing / (2.0 * THETA)), 1.0);
        assert!((r.seen(11, THETA, swing / (1.5 * THETA)) - 0.5).abs() < 1e-12);
        assert_eq!(r.seen(11, THETA, swing / THETA), 0.0);
        // The reach is the coarsest octave's one-pixel distance.
        assert!((r.reach_m(THETA) - swing / THETA).abs() < 1e-9);
        // A refused layer draws nothing and reaches nowhere.
        let refused = LayerRelief {
            refused: true,
            ..rock_face()
        };
        assert_eq!(refused.reach_m(THETA), 0.0);
        assert_eq!(refused.octave_amplitude_m(30), 0.0);
    }

    #[test]
    fn the_spacing_tightens_toward_the_eye_and_is_open_past_the_reach() {
        let r = rock_face();
        let near = r.spacing_m(2.7, THETA, 2.0);
        let far = r.spacing_m(2.7, THETA, 15.0);
        assert!(near < far, "{near} {far}");
        assert_eq!(
            r.spacing_m(2.7, THETA, r.reach_m(THETA) * 1.01),
            f64::INFINITY
        );
        assert_eq!(level_for(f64::INFINITY, 1.0), 0);
        assert_eq!(level_for(2.0, 1.0), 0);
        assert_eq!(level_for(0.3, 1.0), 2);
        assert_eq!(level_for(1e-6, 1.0), MAX_LEVEL);
        assert_eq!(LayerRelief::octave_wavelength_m(2, 4096.0), 12.0);
    }

    #[test]
    fn the_selection_refines_toward_the_eye_and_drops_past_the_reach() {
        let r = rock_face();
        let reach = r.reach_m(THETA);
        let level_at = |d: f64| (d < reach).then(|| level_for(r.spacing_m(2.7, THETA, d), 1.0));
        let s = select([10.0, 10.0], 1.7, 1.0, 62.0, &level_at);
        let finest = s.nodes.iter().map(|n| n.level).max().unwrap_or(0);
        assert!(finest >= 3, "{s:?}");
        // The node under the eye is the finest; every node starts inside the piece and none lies wholly past the reach.
        let under = s
            .nodes
            .iter()
            .find(|n| {
                (n.x..n.x + n.cells()).contains(&10.0) && (n.y..n.y + n.cells()).contains(&10.0)
            })
            .expect("a node under the eye");
        assert_eq!(under.level, finest);
        assert!(s.nodes.iter().all(|n| n.x < 62.0 && n.y < 62.0));
        assert!(
            !s.nodes.iter().any(|n| n.x >= 40.0 && n.y >= 40.0),
            "past the reach"
        );
        // An eye far away draws nothing; an eye asking past the deepest level is counted.
        assert!(
            select([500.0, 500.0], 1.7, 1.0, 62.0, &level_at)
                .nodes
                .is_empty()
        );
        let starved = select([10.0, 10.0], 1.7, 1.0, 62.0, &|_| Some(MAX_LEVEL + 1));
        assert!(starved.starved > 0);
    }
}
