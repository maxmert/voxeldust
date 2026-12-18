//! ★ THE FAR CANOPY (ruling B398 step 4, "the materials from the fine level"; B227: every rung the same view, only coarser; B233: no
//! straight line between kinds of ground at any rung). A texel's plants inside the client's row square are the canopy law's
//! (Walter's two layers, B293–B297, on the solved 128 m ground with its run-on, B377); past the square a client holds no node's row,
//! so the law cannot run there and the far texels drew the far shares' older cover law — no crowns' kinds, no open green. MEASURED
//! 2026-12-14 at 3 000 km: every texel past the 25 row tiles held drew no canopy word, and the row square's straight edges stood
//! across the land as the far rungs' rectangles (the canopy law off at every rung, they vanish).
//!
//! The planet's shard (today the tool `examples/far_ground.rs`) folds what a texel would draw — the canopy law's parts over the
//! solved ground's samples (each far copy's 512 m cell, its run-on classes, its height and its dry share: [`LawField::class_parts`],
//! the client's own reading at rung 12) and the facts its nodes give the words ([`LawField::node_canopy`]: the stands by the water,
//! the shrubs' code, the open ground's form, the green seasons) — into the far shares' cells ([`FIRST_LEVEL`]: 4 × 4 nodes), one
//! cell a set of bytes ([`PLANES`]). A far texel reads its four cells round its centre at the level its span spans, as the far
//! shares are read, and draws the words a texel there would draw.
//!
//! **Example.** A 32 km cell of a temperate hill country: 4 096 samples answered of 4 096, the trees 0.62, the open green 0.18, the
//! beeches 70 % of the stems and the firs the rest, the grass the open ground's form on every node, green in seasons 2–5.

#![allow(
    clippy::integer_division,
    reason = "the cells are indexed by exact integer quotients on the planet's shard's CPU and the reader's: one answer on every host"
)]

use vd_seed::bend::Face;

use crate::far_shares::{cells_per_edge, last_level};
use crate::fine::coder;
use crate::macro_lattice::MacroLattice;
use crate::plants::field::{ClassParts, NodeCanopy, SHRUB_H_SCALE_M};
use crate::substance::LIFE_FORMS;

/// The finest level: the far shares' own (cells of 4 × 4 nodes).
pub const FIRST_LEVEL: u32 = crate::far_shares::FIRST_LEVEL;

/// The share of the cell's samples the law answered (255ths) — the parts' weight.
pub const HELD: usize = 0;
/// The trees' canopy (the soil the landslides leave).
pub const TREES: usize = 1;
/// The open green.
pub const OPEN: usize = 2;
/// The herbs.
pub const HERBS: usize = 3;
/// The grass.
pub const GRASS: usize = 4;
/// The shrubs.
pub const SHRUBS: usize = 5;
/// The shrubs' mean height, of [`SHRUB_H_SCALE_M`].
pub const SHRUB_H: usize = 6;
/// The share of the samples wet where shrubs grow (the willows' ground).
pub const WET: usize = 7;
/// The share of the cell's nodes whose facts were read — the facts' weight.
pub const NODES: usize = 8;
/// The nodes' mean stems a hectare (their stands by the water, nought where none), two bytes, the low first.
pub const STEMS: usize = 9;
/// The stands' groups' shares of the stems, codes 1–4 (one more than `species_group`).
pub const GROUPS: usize = 11;
/// The tree groups' codes.
pub const GROUP_CODES: usize = 4;
/// The stems' broad-leaved share.
pub const BROAD: usize = GROUPS + GROUP_CODES;
/// The stems' mean trunk space, of [`TRUNK_WHOLE`].
pub const TRUNK: usize = BROAD + 1;
/// The shrubs' code of the cell's first node with a shrub stand (nought: none).
pub const SHRUB_CODE: usize = TRUNK + 1;
/// Each open ground's life form's share of the nodes.
pub const FORMS: usize = SHRUB_CODE + 1;
/// The share of the nodes with green seasons read.
pub const SEASON_W: usize = FORMS + LIFE_FORMS;
/// The green seasons by the nodes' majority, two bytes, the low first.
pub const SEASONS: usize = SEASON_W + 1;
/// A cell's bytes.
pub const PLANES: usize = SEASONS + 2;
/// A trunk space's whole (the client's `TRUNK_SPACE_MAX`).
pub const TRUNK_WHOLE: f64 = 4.0;
/// The record's first byte.
pub const FAR_CANOPY_FORM: u8 = 0xC1;

/// A cell's bytes.
pub type Cell = [u8; PLANES];

/// A share in 255ths.
fn byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// A byte's share.
fn share(b: u8) -> f64 {
    f64::from(b) / 255.0
}

/// ★ A MIX OF CELLS OR SAMPLES: every value weighted by what weighs it — the parts by the samples answered, the shrubs' height by the
/// shrubs, the stands' facts by the nodes' stems, the forms and the seasons by the nodes — so a level's cell, a texel's four cells
/// and a cell's own samples fold by the one rule.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mix {
    /// The samples' weight, then each part's weighted sum.
    held: f64,
    parts: [f64; 5],
    shrub_h: f64,
    wet: f64,
    /// The nodes' weight, their stems' and each group's, the broad-leaved and the trunks' stems-weighted sums.
    nodes: f64,
    stems: f64,
    groups: [f64; GROUP_CODES],
    broad: f64,
    trunk: f64,
    /// The shrubs' code of the heaviest contributor holding one, and its weight.
    shrub: (f64, f64),
    forms: [f64; LIFE_FORMS],
    season_w: f64,
    seasons: [f64; 16],
}

impl Mix {
    /// One sample's parts (weight one); a sample the law did not answer adds nothing.
    pub fn add_sample(&mut self, p: &ClassParts) {
        self.held += 1.0;
        for (s, v) in self
            .parts
            .iter_mut()
            .zip([p.trees, p.open, p.herbs, p.grass, p.shrubs])
        {
            *s += v;
        }
        self.shrub_h += p.shrubs * p.shrub_h;
        self.wet += f64::from(u8::from(p.wet && p.shrubs > 0.0));
    }

    /// One node's facts (weight one).
    pub fn add_node(&mut self, n: &NodeCanopy) {
        self.nodes += 1.0;
        if let Some((code, stems, broad, trunk)) = n.stand
            && (1..=GROUP_CODES as u8).contains(&code)
        {
            self.stems += stems;
            self.groups[usize::from(code) - 1] += stems;
            self.broad += stems * f64::from(u8::from(broad));
            self.trunk += stems * trunk;
        }
        if let Some(code) = n.shrub_code
            && self.shrub.1 <= 0.0
        {
            self.shrub = (code, 1.0);
        }
        if let Some(f) = n.open_form.filter(|f| *f < LIFE_FORMS) {
            self.forms[f] += 1.0;
        }
        if let Some(mask) = n.seasons {
            self.season_w += 1.0;
            for (b, s) in self.seasons.iter_mut().enumerate() {
                if mask & (1 << b) != 0 {
                    *s += 1.0;
                }
            }
        }
    }

    /// A cell's bytes into the mix with weight `w` (a level's four, or a texel's four about its centre).
    pub fn add_cell(&mut self, c: &Cell, w: f64) {
        if w <= 0.0 {
            return;
        }
        let held = w * share(c[HELD]);
        self.held += held;
        for (k, s) in self.parts.iter_mut().enumerate() {
            *s += held * share(c[TREES + k]);
        }
        let shrubs = held * share(c[SHRUBS]);
        self.shrub_h += shrubs * share(c[SHRUB_H]) * SHRUB_H_SCALE_M;
        self.wet += held * share(c[WET]);
        let nodes = w * share(c[NODES]);
        self.nodes += nodes;
        let stems = nodes * f64::from(u16::from_le_bytes([c[STEMS], c[STEMS + 1]]));
        self.stems += stems;
        for (k, g) in self.groups.iter_mut().enumerate() {
            *g += stems * share(c[GROUPS + k]);
        }
        self.broad += stems * share(c[BROAD]);
        self.trunk += stems * share(c[TRUNK]) * TRUNK_WHOLE;
        if c[SHRUB_CODE] > 0 && nodes > self.shrub.1 {
            self.shrub = (f64::from(c[SHRUB_CODE]), nodes);
        }
        for (k, f) in self.forms.iter_mut().enumerate() {
            *f += nodes * share(c[FORMS + k]);
        }
        let sw = nodes * share(c[SEASON_W]);
        self.season_w += sw;
        let mask = u16::from_le_bytes([c[SEASONS], c[SEASONS + 1]]);
        for (b, s) in self.seasons.iter_mut().enumerate() {
            if mask & (1 << b) != 0 {
                *s += sw;
            }
        }
    }

    /// The mix as a cell's bytes, its samples out of `samples` and its nodes out of `nodes` (the cell's whole).
    #[must_use]
    pub fn cell(&self, samples: f64, nodes: f64) -> Cell {
        let mut c = [0u8; PLANES];
        if self.held > 0.0 && samples > 0.0 {
            c[HELD] = byte(self.held / samples).max(1);
            for (k, s) in self.parts.iter().enumerate() {
                c[TREES + k] = byte(s / self.held);
            }
            let shrubs = self.parts[4];
            if shrubs > 0.0 {
                c[SHRUB_H] = byte(self.shrub_h / shrubs / SHRUB_H_SCALE_M);
            }
            c[WET] = byte(self.wet / self.held);
        }
        if self.nodes > 0.0 && nodes > 0.0 {
            c[NODES] = byte(self.nodes / nodes).max(1);
            let stems = (self.stems / self.nodes)
                .round()
                .clamp(0.0, f64::from(u16::MAX)) as u16;
            c[STEMS..STEMS + 2].copy_from_slice(&stems.to_le_bytes());
            if self.stems > 0.0 {
                for (k, g) in self.groups.iter().enumerate() {
                    c[GROUPS + k] = byte(g / self.stems);
                }
                c[BROAD] = byte(self.broad / self.stems);
                c[TRUNK] = byte(self.trunk / self.stems / TRUNK_WHOLE);
            }
            c[SHRUB_CODE] = self.shrub.0.round().clamp(0.0, 255.0) as u8;
            for (k, f) in self.forms.iter().enumerate() {
                c[FORMS + k] = byte(f / self.nodes);
            }
            c[SEASON_W] = byte(self.season_w / self.nodes);
            let mask = self.mask().unwrap_or(0) as u16;
            c[SEASONS..SEASONS + 2].copy_from_slice(&mask.to_le_bytes());
        }
        c
    }

    /// The green seasons by the majority of the nodes read.
    fn mask(&self) -> Option<u32> {
        (self.season_w > 0.0).then(|| {
            self.seasons.iter().enumerate().fold(0u32, |m, (b, v)| {
                if *v >= 0.5 * self.season_w {
                    m | (1 << b)
                } else {
                    m
                }
            })
        })
    }

    /// ★ WHAT A TEXEL DRAWS OF THE MIX ([`Canopy`]); `None` where no sample answered.
    #[must_use]
    pub fn canopy(&self) -> Option<Canopy> {
        if self.held <= 0.0 {
            return None;
        }
        let p = self.parts.map(|s| s / self.held);
        let stand = (self.stems > 0.0).then(|| {
            let mut w = [0.0f64; 8];
            for (k, g) in self.groups.iter().enumerate() {
                w[k + 1] = *g;
            }
            (w, self.broad / self.stems, self.trunk / self.stems)
        });
        let forms = if self.nodes > 0.0 {
            self.forms.map(|f| f / self.nodes)
        } else {
            [0.0; LIFE_FORMS]
        };
        Some(Canopy {
            trees: p[0],
            open: p[1],
            herbs: p[2],
            grass: p[3],
            shrubs: p[4],
            shrub_h: if p[4] > 0.0 {
                self.shrub_h / self.parts[4]
            } else {
                0.0
            },
            wet: self.wet / self.held,
            stand,
            shrub_code: (self.shrub.1 > 0.0).then_some(self.shrub.0),
            forms,
            seasons: self.mask(),
        })
    }
}

/// ★ A FAR TEXEL'S CANOPY: the parts' means (the trees, the open green, the herbs, the grass, the shrubs), the shrubs' mean height,
/// the wet share where shrubs grow; the stands' groups' stems-weighted weights (by code, the client's `two_heaviest` input), their
/// broad-leaved share and trunk space; the shrubs' code; each open form's share of the nodes; the green seasons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canopy {
    pub trees: f64,
    pub open: f64,
    pub herbs: f64,
    pub grass: f64,
    pub shrubs: f64,
    pub shrub_h: f64,
    pub wet: f64,
    pub stand: Option<([f64; 8], f64, f64)>,
    pub shrub_code: Option<f64>,
    pub forms: [f64; LIFE_FORMS],
    pub seasons: Option<u32>,
}

/// ★ THE FAR CANOPY OF A WORLD: the lattice's edge and each level's cells from [`FIRST_LEVEL`], face by face, row by row (the far
/// shares' order) — the finest folded by the shard, each coarser the weighted fold of its four ([`Mix::add_cell`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarCanopy {
    pub edge: u32,
    levels: Vec<Vec<Cell>>,
}

impl FarCanopy {
    /// ★ THE FAR CANOPY FROM ITS FINEST LEVEL: `cells` the level's (`6·n²`, the far shares' order), the coarser levels folded.
    /// `None` where the cells are not the level's count.
    #[must_use]
    pub fn from_first(edge: u32, cells: Vec<Cell>) -> Option<FarCanopy> {
        let n0 = cells_per_edge(edge, FIRST_LEVEL) as usize;
        if cells.len() != 6 * n0 * n0 || edge == 0 {
            return None;
        }
        let last = last_level(edge);
        let mut levels = vec![cells];
        let mut n = n0;
        for k in FIRST_LEVEL + 1..=last {
            let m = cells_per_edge(edge, k) as usize;
            let fine = levels.last().expect("a level");
            let mut coarse = vec![[0u8; PLANES]; 6 * m * m];
            for f in 0..6 {
                for y in 0..m {
                    for x in 0..m {
                        let mut mix = Mix::default();
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let (cx, cy) = (2 * x + dx, 2 * y + dy);
                            if cx < n && cy < n {
                                mix.add_cell(&fine[(f * n + cy) * n + cx], 1.0);
                            }
                        }
                        coarse[(f * m + y) * m + x] = mix.cell(4.0, 4.0);
                    }
                }
            }
            levels.push(coarse);
            n = m;
        }
        Some(FarCanopy { edge, levels })
    }

    /// The finest level's cells.
    #[must_use]
    pub fn first(&self) -> &[Cell] {
        &self.levels[0]
    }

    /// The coarsest level held.
    #[must_use]
    pub fn last(&self) -> u32 {
        FIRST_LEVEL + self.levels.len() as u32 - 1
    }

    /// Cell `(i, j)` of `face` at level `k`; `None` off the face or the levels.
    #[must_use]
    pub fn cell(&self, k: u32, face: Face, i: u32, j: u32) -> Option<&Cell> {
        let n = cells_per_edge(self.edge, k);
        if (i >= n) | (j >= n) {
            return None;
        }
        let level = self.levels.get(k.checked_sub(FIRST_LEVEL)? as usize)?;
        level.get(((usize::from(face.index()) * n as usize) + j as usize) * n as usize + i as usize)
    }

    /// ★ CELL `(ci, cj)` OF `face` AT LEVEL `k` THROUGH THE SEAMS (the far shares' rule, `FarShares::cell_at`).
    #[must_use]
    pub fn cell_at(
        &self,
        lattice: &MacroLattice,
        k: u32,
        face: Face,
        ci: i64,
        cj: i64,
    ) -> Option<&Cell> {
        let n = i64::from(cells_per_edge(self.edge, k));
        if (0..n).contains(&ci) & (0..n).contains(&cj) {
            return self.cell(k, face, ci as u32, cj as u32);
        }
        let (side, e) = (1i64 << k, i64::from(self.edge));
        let at = |c: i64| {
            if c < 0 {
                c * side + (side >> 1)
            } else if c >= n {
                e + (c - n) * side + (side >> 1)
            } else {
                (c * side + (side >> 1)).min(e - 1)
            }
        };
        let (f, i, j) = lattice.split(crate::artifact::node_at(lattice, face, at(ci), at(cj)));
        self.cell(k, f, (i >> k) as u32, (j >> k) as u32)
    }

    /// ★ A FAR TEXEL'S CANOPY (the far shares' reading, `vd_client::far_fold::Far::texel`): the texel whose centre stands `(u, v)`
    /// nodes from `face`'s corner and spans `span` nodes reads the level its span spans, its four cells about its centre bilinear
    /// through the seams; `None` where none of them holds an answered sample.
    #[must_use]
    pub fn texel(
        &self,
        lattice: &MacroLattice,
        face: Face,
        (u, v): (f64, f64),
        span: f64,
    ) -> Option<Canopy> {
        // The level whose cell is the span's nearest power of two (`round(log₂ span)` by comparison alone, the fence's way).
        let mut k = FIRST_LEVEL;
        while k < self.last() && span >= f64::from(1u32 << k) * std::f64::consts::SQRT_2 {
            k += 1;
        }
        let cell = f64::from(1u32 << k);
        let at = |c: f64| {
            let t = c / cell - 0.5;
            (t.floor() as i64, t - t.floor())
        };
        let ((ci, fi), (cj, fj)) = (at(u), at(v));
        let mut mix = Mix::default();
        for (di, dj, w) in [
            (0, 0, (1.0 - fi) * (1.0 - fj)),
            (1, 0, fi * (1.0 - fj)),
            (0, 1, (1.0 - fi) * fj),
            (1, 1, fi * fj),
        ] {
            if let Some(c) = self.cell_at(lattice, k, face, ci + di, cj + dj) {
                mix.add_cell(c, w);
            }
        }
        mix.canopy()
    }

    /// ★ THE RECORD: the form, the edge, then each face's planes of the finest level — the held share whole, every other plane over
    /// the cells held (nodes or samples), each its length and its code. `None` only where a plane cannot be coded.
    #[must_use]
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let n = cells_per_edge(self.edge, FIRST_LEVEL) as usize;
        let mut out = vec![FAR_CANOPY_FORM];
        out.extend_from_slice(&self.edge.to_le_bytes());
        for face in self.levels[0].chunks(n * n) {
            let mask: Vec<bool> = face.iter().map(|c| c[HELD] > 0 || c[NODES] > 0).collect();
            let plane = |p: usize| -> Vec<i32> { face.iter().map(|c| i32::from(c[p])).collect() };
            let seen: Vec<i32> = mask.iter().map(|m| i32::from(*m)).collect();
            put(&mut out, &coder::encode(&seen, n, n)?);
            for p in 0..PLANES {
                let q = plane(p);
                if q.iter().all(|v| *v == 0) {
                    put(&mut out, &[]);
                } else {
                    put(&mut out, &coder::encode_masked(&q, &mask, n, n)?);
                }
            }
        }
        Some(out)
    }

    /// ★ THE RECORD BACK ([`FarCanopy::to_bytes`]); `None` for another form or bytes that end early or run past their planes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<FarCanopy> {
        if bytes.first() != Some(&FAR_CANOPY_FORM) {
            return None;
        }
        let edge = u32::from_le_bytes(bytes.get(1..5)?.try_into().ok()?);
        if edge == 0 {
            return None;
        }
        let n = cells_per_edge(edge, FIRST_LEVEL) as usize;
        let mut at = 5usize;
        let mut cells = vec![[0u8; PLANES]; 6 * n * n];
        for face in cells.chunks_mut(n * n) {
            let seen = coder::decode(take(bytes, &mut at)?, n, n)?;
            let mask: Vec<bool> = seen.iter().map(|v| *v > 0).collect();
            for p in 0..PLANES {
                let code = take(bytes, &mut at)?;
                if code.is_empty() {
                    continue;
                }
                let q = coder::decode_masked(code, &mask, n, n)?;
                for ((c, v), m) in face.iter_mut().zip(&q).zip(&mask) {
                    if *m {
                        c[p] = u8::try_from(*v).ok()?;
                    }
                }
            }
        }
        if at != bytes.len() {
            return None;
        }
        FarCanopy::from_first(edge, cells)
    }
}

/// A tile's level as [`tile_canopy`] reads it: its heights, its wet marks and its run-on counts (none in an older form).
pub type TilePlanes<'a> = (
    &'a [i32],
    &'a [i32],
    Option<&'a [[u32; crate::fine::runon::CLASSES]]>,
);

/// ★ ONE SOLVED 128 m TILE'S SHARE OF THE FAR CANOPY (ruling B398 step 4): at its level `k` (the far copies' first, 512 m cells on
/// the home planet) each cell's canopy law over its run-on classes ([`crate::plants::field::LawField::class_parts`]: its height,
/// its dry share, each class at its representative area in 16 m cells — the client's own reading of a far copy at rung 12, B377),
/// under the four nodes about the cell; and each of the tile's nodes' facts ([`crate::plants::field::LawField::node_canopy`]) —
/// gathered by the far canopy's finest cell each falls in (a tile covers whole cells: four on the home planet). `heights` in
/// quarter metres over the sea, `wet` the wet marks, `classes` the cells' run-on counts — or none (a record of an older form): then
/// each cell is the law at its height alone, one cell of upslope and dry, the client's own reading of such a far copy (B303).
#[must_use]
pub fn tile_canopy(
    field: &mut crate::plants::field::LawField<'_>,
    key: crate::fine::l1::TileKey,
    (heights, wet, classes): TilePlanes<'_>,
    k: u32,
    geom: crate::fine::level::LevelGeom,
) -> Vec<(usize, Mix)> {
    use crate::fine::level::FineLevel;
    use crate::fine::stitch::MISSING;
    let lattice = field.lattice();
    let side = (1usize << geom.ts) >> k;
    let per = (1usize << geom.shift) >> k;
    if per == 0
        || heights.len() < side * side
        || wet.len() < side * side
        || classes.is_some_and(|c| c.len() < side * side)
    {
        return Vec::new();
    }
    // A class's area in 16 m cells: the level's own cells' 4^(rung − the 16 m rung), as the client's reading counts it.
    let to_16 =
        f64::from(1u32 << (2 * u32::from(geom.level.rung().saturating_sub(FineLevel::L2.rung()))));
    let rung = geom.level.rung() + k as u8;
    let base = (
        key.tx << (geom.ts - geom.shift),
        key.ty << (geom.ts - geom.shift),
    );
    let full = f64::from(crate::fine::tile::WET_FULL);
    let mut mixes: std::collections::BTreeMap<usize, Mix> = std::collections::BTreeMap::new();
    for cy in 0..side {
        for cx in 0..side {
            let c = cy * side + cx;
            if heights[c] == MISSING {
                continue;
            }
            let z = f64::from(heights[c]) / 4.0;
            let (dry, shares): (f64, Vec<(f64, f64)>) = match classes {
                Some(classes) => {
                    let counts = classes[c];
                    let total: u32 = counts.iter().sum();
                    if total == 0 {
                        continue;
                    }
                    (
                        1.0 - (f64::from(wet[c]) / full).clamp(0.0, 1.0),
                        counts
                            .iter()
                            .enumerate()
                            .map(|(b, n)| {
                                (
                                    f64::from(*n) / f64::from(total),
                                    crate::fine::runon::class_area(b) * to_16,
                                )
                            })
                            .collect(),
                    )
                }
                None => (1.0, vec![(1.0, 1.0)]),
            };
            let nodes: Vec<(f64, u32)> = crate::forest::nodes_around(
                lattice,
                key.face,
                rung,
                (
                    (key.tx << (geom.ts - k)) + cx as i32,
                    (key.ty << (geom.ts - k)) + cy as i32,
                ),
            )
            .iter()
            .map(|&(n, w)| (w.to_f64(), n))
            .collect();
            let Some(parts) = field.class_parts((z, dry), &shares, &nodes) else {
                continue;
            };
            let (i, j) = (base.0 + (cx / per) as i32, base.1 + (cy / per) as i32);
            mixes
                .entry(cell_index(lattice.edge, key.face, i as u32, j as u32))
                .or_default()
                .add_sample(&parts);
        }
    }
    let nodes = side / per;
    for b in 0..nodes {
        for a in 0..nodes {
            let (i, j) = (base.0 + a as i32, base.1 + b as i32);
            let facts = field.node_canopy(lattice.index(key.face, i, j));
            mixes
                .entry(cell_index(lattice.edge, key.face, i as u32, j as u32))
                .or_default()
                .add_node(&facts);
        }
    }
    mixes.into_iter().collect()
}

/// ★ A FINEST CELL'S WHOLE: its nodes (the face's last cells may hold fewer) and its samples at level `k` of a fine level whose
/// node holds `per` cells a side there.
#[must_use]
pub fn cell_whole(edge: u32, index: usize, per: u32) -> (f64, f64) {
    let n = cells_per_edge(edge, FIRST_LEVEL) as usize;
    let within = index % (n * n);
    let (ci, cj) = ((within % n) as u32, (within / n) as u32);
    let span = |c: u32| (edge - (c << FIRST_LEVEL)).min(1 << FIRST_LEVEL);
    let nodes = f64::from(span(ci) * span(cj));
    (nodes * f64::from(per * per), nodes)
}

/// ★ THE FINEST LEVEL'S CELL OF A NODE (its far share cell): the face's index of the cell holding node `(i, j)`.
#[must_use]
pub fn cell_index(edge: u32, face: Face, i: u32, j: u32) -> usize {
    let n = cells_per_edge(edge, FIRST_LEVEL) as usize;
    (usize::from(face.index()) * n + (j >> FIRST_LEVEL) as usize) * n + (i >> FIRST_LEVEL) as usize
}

/// One coded plane: its length (four bytes, little end first), then its bytes.
fn put(out: &mut Vec<u8>, code: &[u8]) {
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(code);
}

/// The next coded plane from `bytes` at `at`, `at` moved past it.
fn take<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a [u8]> {
    let len = u32::from_le_bytes(bytes.get(*at..*at + 4)?.try_into().ok()?) as usize;
    let code = bytes.get(*at + 4..*at + 4 + len)?;
    *at += 4 + len;
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice() -> MacroLattice {
        crate::home::home_moon().macro_lattice().expect("a lattice")
    }

    fn parts(trees: f64, shrubs: f64, wet: bool) -> ClassParts {
        ClassParts {
            trees,
            open: 0.2,
            herbs: 0.3,
            grass: 0.1,
            shrubs,
            wet,
            shrub_h: 1.5,
        }
    }

    fn node(code: u8, stems: f64, broad: bool, form: usize, mask: u32) -> NodeCanopy {
        NodeCanopy {
            stand: Some((code, stems, broad, 1.8)),
            shrub_code: None,
            open_form: Some(form),
            seasons: Some(mask),
        }
    }

    /// ★ A CELL'S MIX READS BACK ITS MEANS: two samples (trees 0.6 and 0.2), two nodes (a beech stand of 300 stems and a fir stand
    /// of 100, both grass underneath, green in seasons 1 and 2 and in 2 alone) — the parts' means, the stems' groups, the broad
    /// share, the forms and the seasons by majority, through the cell's bytes and back.
    #[test]
    fn a_cells_mix_reads_back_its_means() {
        let mut mix = Mix::default();
        mix.add_sample(&parts(0.6, 0.0, false));
        mix.add_sample(&parts(0.2, 0.4, true));
        mix.add_node(&node(3, 300.0, true, 3, 0b110));
        mix.add_node(&node(1, 100.0, false, 3, 0b100));
        let cell = mix.cell(2.0, 2.0);
        assert_eq!(cell[HELD], 255);
        let mut back = Mix::default();
        back.add_cell(&cell, 1.0);
        let c = back.canopy().expect("held");
        assert!((c.trees - 0.4).abs() < 1.0 / 255.0, "{}", c.trees);
        assert!((c.shrubs - 0.2).abs() < 1.0 / 255.0);
        assert!((c.wet - 0.5).abs() < 1.0 / 255.0);
        assert!((c.shrub_h - 1.5).abs() < 0.2, "{}", c.shrub_h);
        let (w, broad, trunk) = c.stand.expect("stands");
        assert!((w[3] / (w[1] + w[3]) - 0.75).abs() < 0.01, "{w:?}");
        assert!((broad - 0.75).abs() < 0.01);
        assert!((trunk - 1.8).abs() < 0.02);
        assert!((c.forms[3] - 1.0).abs() < 1e-9);
        assert_eq!(c.seasons, Some(0b110));
        assert_eq!(c.shrub_code, None);
        // Nothing answered: no canopy.
        assert_eq!(Mix::default().canopy(), None);
    }

    /// ★ THE RECORD ROUND-TRIPS AND FOLDS ITS LEVELS: one cell of the moon's finest level held, the record back to the same cells,
    /// the coarser levels the held fold of it (a quarter held, the same means), and a texel over it reading its means.
    #[test]
    fn the_far_canopy_round_trips_and_folds() {
        let lattice = lattice();
        let edge = lattice.edge;
        let n = cells_per_edge(edge, FIRST_LEVEL) as usize;
        let mut cells = vec![[0u8; PLANES]; 6 * n * n];
        let mut mix = Mix::default();
        for _ in 0..4 {
            mix.add_sample(&parts(0.5, 0.0, false));
            mix.add_node(&node(3, 200.0, true, 3, 0b11));
        }
        let at = cell_index(edge, Face::PosZ, 0, 0);
        cells[at] = mix.cell(4.0, 4.0);
        let far = FarCanopy::from_first(edge, cells.clone()).expect("the levels");
        let bytes = far.to_bytes().expect("coded");
        let back = FarCanopy::from_bytes(&bytes).expect("decoded");
        assert_eq!(back, far);
        assert_eq!(back.first(), &cells[..]);
        let coarse = back
            .cell(FIRST_LEVEL + 1, Face::PosZ, 0, 0)
            .expect("a cell");
        assert_eq!(coarse[HELD], 64);
        assert_eq!(coarse[TREES], cells[at][TREES]);
        // A texel at the cell's centre spanning its four nodes reads its trees.
        let c = back
            .texel(&lattice, Face::PosZ, (2.0, 2.0), 4.0)
            .expect("held");
        assert!((c.trees - 0.5).abs() < 0.01, "{}", c.trees);
        // Another form or a cut record reads nothing.
        assert_eq!(FarCanopy::from_bytes(&bytes[..bytes.len() - 1]), None);
        assert_eq!(FarCanopy::from_bytes(&[0u8; 8]), None);
        assert_eq!(FarCanopy::from_first(edge, Vec::new()), None);
    }
}
