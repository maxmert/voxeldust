//! ★ THE FAR SHARES (ruling B178 Q5, SL6 yes: *"Yes, send it now"*; built by ruling B247 item 3: *"Build it now"*) — what
//! the ground of every 8 km node IS, folded by area into levels of `2ᵏ × 2ᵏ` nodes, so a far texel draws the MEAN of the
//! nodes under it at every rung (ruling B227: every rung the same view, only coarser; ruling B233: no straight line between
//! kinds of terrain at any rung).
//!
//! **WHY IT CROSSES.** A client holds the node rows only in a square of row tiles around its eye (the tile reach of ruling
//! B28): past that square it cannot evaluate a node's laws, and a far texel spans up to thousands of nodes. So the planet's
//! shard, which holds every row and the climate record, evaluates every node ONCE PER WORLD VERSION by the generator's one
//! function ([`node_shares`]: [`crate::substance::node`] and [`CoverClimate::cover`], the very functions a client runs on
//! the rows it holds) and folds them here; the client reads the fold. Nothing is computed twice and nothing is guessed.
//!
//! **WHAT A CELL HOLDS** (one byte a plane, a 255th; integer sums, so the same bytes on any number of cores, ruling B64):
//! - [`LAND`]: its land nodes' share of its nodes (the sea's and the lakes' nodes are water);
//! - over its land nodes: [`EXPOSURE`], the mean bare-rock share; [`COVER`], the mean share of each non-rock kind (the
//!   weathered face, the soils, the salt, the regolith, the ice …, [`crate::substance::Material`]'s order after the rocks);
//!   [`PLANTS`], each life form's mean share of the ground; [`ROCK`], each rock material's mean share of the land nodes'
//!   rock (S5; the provinces' planes retired with S5c, version 3: the rock planes name every far cell's rock); [`FLOOR`], the
//!   forests' floor by its laws — the broad-leaf litter's, the needle litter's and the moss's mean share of the ground (ruling
//!   B274, version 4; SL6 yes).
//!
//! **THE LEVELS.** Level [`FIRST_LEVEL`] (cells of 4 × 4 nodes, the finest a far texel reads: a material texel spans 3.9
//! nodes at the first rung that reads a fold) up to the level whose face is one cell; each level is the exact sum of the one
//! under it (a cell at the face's far edge holds the nodes the face has there).
//!
//! **THE RECORD** ([`FarShares::to_bytes`]): each level's planes face by face, coded by the tiles' adaptive Rice coder — the
//! land plane whole, every other plane over its land cells alone ([`crate::fine::coder::encode_masked`]), a plane with no
//! land value at all as nothing. Its head names the artifact's digest and the INPUT WORD ([`input_word`]: the version, the
//! artifact, the climate record, the body's words and a sample of the laws' own answers), so a stored record whose inputs or
//! laws moved is folded again.
//!
//! **Example.** The home planet (edge 1 216, 8.9 million nodes): every node evaluated and folded in about 2 s on six of the
//! solve's cores; level 2 holds 6 × 304² cells, 138 820 of them with land, and the whole record of levels 2–11 is 2.17 MB
//! coded (19.2 MB raw); a far texel at rung 13 reads the four level-2 cells round its centre, one at rung 15 level 4.

#![allow(
    clippy::integer_division,
    reason = "the fold runs on the planet's shard's CPU alone and the reader indexes cells: exact integer quotients, one \
              answer on every host, never a kernel's path"
)]

use crate::artifact::{Artifact, node_at};
use crate::fine::coder;
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::sea_wind::SeaWind;
use crate::substance::{
    Context, Cover, CoverClimate, Ground, LIFE_FORMS, MATERIALS, ROCK_MATERIALS, SHARE_ONE,
    SubstanceWords,
};
use vd_seed::bend::Face;
use vd_seed::digest::{FNV_OFFSET, fnv1a, fnv1a_u64};

/// ★ THE RECORD'S VERSION: bumped when its form or a law it reads changes in a way the input word's sample cannot see
/// (3, S5c: the provinces' planes retired; 4, B274: the forest floor's three planes; 5, B376: the landslides' rock over the
/// climate's soil in the node law).
pub const FAR_SHARES_VERSION: u32 = 5;
/// The record's first bytes.
const MAGIC: [u8; 4] = *b"VDFS";
/// ★ THE FINEST LEVEL FOLDED: cells of 4 × 4 nodes. A material texel spans `MATERIAL_STEP · 2^rung / cells_per_node`
/// nodes (3.9 at rung 13, where the fold is first read); a finer texel reads its four nodes from the rows the client holds.
pub const FIRST_LEVEL: u32 = 2;
/// The non-rock kinds a cell carries (the materials after the rocks).
pub const COVER_KINDS: usize = MATERIALS - ROCK_MATERIALS;
/// The forest floor's kinds a cell carries (ruling B274): the broad-leaf litter, the needle litter, the moss.
pub const FLOOR_KINDS: usize = 3;
/// A cell's planes.
pub const PLANES: usize = 2 + COVER_KINDS + LIFE_FORMS + ROCK_MATERIALS + FLOOR_KINDS;
/// The land share's plane.
pub const LAND: usize = 0;
/// The mean bare-rock share's plane.
pub const EXPOSURE: usize = 1;
/// The first non-rock kind's plane.
pub const COVER: usize = 2;
/// The first life form's plane.
pub const PLANTS: usize = COVER + COVER_KINDS;
/// ★ The first rock's plane (S5, version 2): each rock material's mean share of the land nodes' ROCK — what each node's ground
/// shows where rock shows (its bare part, a steep pixel under soil): the record's outcrop over the node's own ground where the
/// world holds it ([`crate::structure::outcrop::node_rock_shares`], the rock the near drawing reads pixel by pixel), else its
/// province's rocks (`substance::bare_rock`, the drawing's rule without the record); a far texel draws them.
pub const ROCK: usize = PLANTS + LIFE_FORMS;
/// ★ The first floor plane (ruling B274, version 4): the forest floor's broad-leaf litter, needle litter and moss, each its
/// mean share of the land nodes' ground (`substance::CoverClimate::floor`), beside the forests' own green share — the drawing
/// takes the one or the other (`VD_FOREST_FLOOR`).
pub const FLOOR: usize = ROCK + ROCK_MATERIALS;
/// How many nodes the input word's sample of the laws reads (one every `node_count / LAW_SAMPLE` nodes).
pub const LAW_SAMPLE: usize = 4_096;

/// One cell: a byte a plane, a 255th.
pub type Cell = [u8; PLANES];

/// ★ ONE NODE AS THE FOLD READS IT: land or water, and over land its bare-rock share, its non-rock kinds' shares (in
/// [`SHARE_ONE`], summing with the rock share to it), its rock's materials, and its plants' share of the ground and life
/// form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeShares {
    pub land: bool,
    pub exposure: u16,
    /// Each rock material's share of the node's rock (S5; sums to [`SHARE_ONE`] on land).
    pub rock: [u16; ROCK_MATERIALS],
    pub cover: [u16; COVER_KINDS],
    pub plant: u16,
    pub form: u8,
    /// ★ The forest floor's shares of the ground (ruling B274; [`SHARE_ONE`]): the broad-leaf litter, the needle litter, the
    /// moss — nought off the forests.
    pub floor: [u16; FLOOR_KINDS],
}

impl NodeShares {
    /// A node's words from the generator's answer and its plants' cover (none on water).
    #[must_use]
    pub fn of(ground: &Ground, plants: Option<Cover>) -> NodeShares {
        let Ground::Land(node) = ground else {
            return NodeShares::default();
        };
        let mut cover = [0u16; COVER_KINDS];
        cover.copy_from_slice(&node.shares[ROCK_MATERIALS..]);
        let mut rock = [0u16; ROCK_MATERIALS];
        rock.copy_from_slice(&crate::substance::bare_rock(node.province)[..ROCK_MATERIALS]);
        NodeShares {
            land: true,
            exposure: node.shares[..ROCK_MATERIALS].iter().sum(),
            rock,
            cover,
            plant: plants.map_or(0, |c| share_units(c.share)),
            form: plants.map_or(0, |c| c.form as u8),
            floor: [0; FLOOR_KINDS],
        }
    }
}

/// A share in `[0, 1]` in [`SHARE_ONE`], rounded half up.
fn share_units(s: Gf) -> u16 {
    let one = i64::from(SHARE_ONE);
    (s * Gf::from_i64(one) + Gf::HALF)
        .to_i64_floor()
        .clamp(0, one) as u16
}

/// ★ A NODE'S UNIT DIRECTION under the fence: the lattice's own direction, normalised — the bits a client's draw reads.
#[must_use]
pub fn node_dir(lattice: &MacroLattice, n: u32) -> [Gf; 3] {
    let v = lattice.direction(n).map(|x| Gf::from_i64(x.raw()));
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / len)
}

/// ★ THE PLANTS' CLIMATE where a body carries life: air and a sea (the life word, B178 Q1, owed — the client's NAMED
/// INTERIM, `vd_client::substance::material_map_at`) and a climate record that carries the seasons the cover law reads.
#[must_use]
pub fn living_climate(
    record: Option<&SeaWind>,
    words: &SubstanceWords,
    sea_m: i16,
) -> Option<CoverClimate> {
    let life = words.has_air & (sea_m != crate::artifact::DRY_M);
    record
        .filter(|_| life)
        .and_then(|r| CoverClimate::new(r, words, sea_m))
}

/// ★ ONE NODE'S WORDS by the generator's one function: its laws on the rows (`None` where a row they read is not held) and
/// its plants' cover where `climate` carries life.
#[must_use]
pub fn node_shares(
    ctx: &Context<'_>,
    climate: Option<&CoverClimate>,
    n: u32,
) -> Option<NodeShares> {
    node_shares_with_rock(ctx, climate, &|_| None, n)
}

/// [`node_shares`] with each land node's rock from `rock` where it answers (the record's outcrop, S5).
#[must_use]
pub fn node_shares_with_rock(
    ctx: &Context<'_>,
    climate: Option<&CoverClimate>,
    rock: &dyn Fn(u32) -> Option<crate::substance::Shares>,
    n: u32,
) -> Option<NodeShares> {
    let ground = crate::substance::node(ctx, n, None)?;
    let plants = match (&ground, climate, ctx.rows.row(n)) {
        (Ground::Land(node), Some(c), Some(row)) => c.cover(node_dir(ctx.lattice, n), row, node),
        _ => None,
    };
    let mut out = NodeShares::of(&ground, plants);
    if out.land
        && let Some(r) = rock(n)
    {
        out.rock.copy_from_slice(&r[..ROCK_MATERIALS]);
    }
    // ★ THE FOREST FLOOR (ruling B274): a forest node's litters and moss by their laws.
    if let (Ground::Land(node), Some(c), Some(row)) = (&ground, climate, ctx.rows.row(n))
        && let Some(f) = c.floor(node_dir(ctx.lattice, n), row, node)
    {
        out.floor = [f.broadleaf_litter, f.needle_litter, f.moss].map(share_units);
    }
    Some(out)
}

/// Level `k`'s cells along a face's edge.
#[must_use]
pub fn cells_per_edge(edge: u32, k: u32) -> u32 {
    edge.div_ceil(1 << k)
}

/// The coarsest level of a lattice of `edge`: the first whose face is one cell (at least [`FIRST_LEVEL`]).
#[must_use]
pub fn last_level(edge: u32) -> u32 {
    let mut k = FIRST_LEVEL;
    while cells_per_edge(edge, k) > 1 {
        k += 1;
    }
    k
}

/// A cell's sums while the fold runs: each plane's sum, then the nodes.
type Sums = [u64; PLANES + 1];

fn add_node(s: &mut Sums, w: Option<&NodeShares>) {
    s[PLANES] += 1;
    let Some(w) = w.filter(|w| w.land) else {
        return;
    };
    s[LAND] += 1;
    s[EXPOSURE] += u64::from(w.exposure);
    for (a, v) in s[COVER..PLANTS].iter_mut().zip(&w.cover) {
        *a += u64::from(*v);
    }
    s[PLANTS + usize::from(w.form).min(LIFE_FORMS - 1)] += u64::from(w.plant);
    for (a, v) in s[ROCK..FLOOR].iter_mut().zip(&w.rock) {
        *a += u64::from(*v);
    }
    for (a, v) in s[FLOOR..PLANES].iter_mut().zip(&w.floor) {
        *a += u64::from(*v);
    }
}

/// `num / den` in 255ths, rounded half up.
fn byte(num: u64, den: u64) -> u8 {
    ((num * 510 + den) / (den * 2)).min(255) as u8
}

/// A cell's bytes from its sums: nothing but its land share where that rounds to nought.
fn cell_of(s: &Sums) -> Cell {
    let mut out = [0u8; PLANES];
    let (nodes, land) = (s[PLANES], s[LAND]);
    if nodes == 0 {
        return out;
    }
    out[LAND] = byte(land, nodes);
    if out[LAND] == 0 {
        return out;
    }
    let unit = land * u64::from(SHARE_ONE);
    for p in EXPOSURE..PLANES {
        out[p] = byte(s[p], unit);
    }
    out
}

/// ★ THE FOLD of a world: the artifact's digest, the input word, the lattice's edge, and each level's cells from
/// [`FIRST_LEVEL`], face by face, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarShares {
    pub digest: [u64; 2],
    pub input: u64,
    pub edge: u32,
    levels: Vec<Vec<Cell>>,
}

impl FarShares {
    /// ★ THE FOLD made from each node's words (`draw(node)`, `None` counted as a node with no land), on `threads`
    /// threads — the same bytes on any number of them (integer sums).
    pub fn make(
        digest: [u64; 2],
        input: u64,
        lattice: &MacroLattice,
        draw: &(dyn Fn(u32) -> Option<NodeShares> + Sync),
        threads: usize,
    ) -> FarShares {
        let edge = lattice.edge;
        let k0 = FIRST_LEVEL;
        let n0 = cells_per_edge(edge, k0) as usize;
        // The first level by bands of cell rows, a face's bands in turn.
        let band = 8usize;
        let bands = n0.div_ceil(band);
        let parts = crate::par::map_in_turn(6 * bands, threads, |t| {
            let f = t / bands;
            let b = t - f * bands;
            let face = Face::ALL[f];
            let rows = (b * band)..((b + 1) * band).min(n0);
            let mut sums = vec![[0u64; PLANES + 1]; rows.len() * n0];
            let j0 = rows.start << k0;
            let j1 = (rows.end << k0).min(edge as usize);
            for j in j0..j1 {
                for i in 0..edge as usize {
                    let w = draw(lattice.index(face, i as i32, j as i32));
                    let c = ((j >> k0) - rows.start) * n0 + (i >> k0);
                    add_node(&mut sums[c], w.as_ref());
                }
            }
            sums
        });
        let mut sums: Vec<Sums> = parts.into_iter().flatten().collect();
        let last = last_level(edge);
        let mut levels = Vec::with_capacity((last - k0 + 1) as usize);
        let mut n = n0;
        for k in k0..=last {
            if k > k0 {
                let m = cells_per_edge(edge, k) as usize;
                let mut coarse = vec![[0u64; PLANES + 1]; 6 * m * m];
                for f in 0..6 {
                    for y in 0..n {
                        for x in 0..n {
                            let (from, to) =
                                (&sums[(f * n + y) * n + x], (f * m + y / 2) * m + x / 2);
                            for (a, v) in coarse[to].iter_mut().zip(from) {
                                *a += v;
                            }
                        }
                    }
                }
                sums = coarse;
                n = m;
            }
            levels.push(sums.iter().map(cell_of).collect());
        }
        FarShares {
            digest,
            input,
            edge,
            levels,
        }
    }

    /// The finest level held.
    #[must_use]
    pub fn first(&self) -> u32 {
        FIRST_LEVEL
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

    /// ★ CELL `(ci, cj)` OF `face` AT LEVEL `k` THROUGH THE SEAMS: a cell off the face is the cell of the node at its
    /// centre across the seam (the lattice's own walk, [`node_at`]; a corner's own face's corner cell), so a reader's
    /// four cells about a point never stop at a face's edge.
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
        let (f, i, j) = lattice.split(node_at(lattice, face, at(ci), at(cj)));
        self.cell(k, f, (i >> k) as u32, (j >> k) as u32)
    }

    /// ★ THE RECORD: the head (the magic, the version, the digest, the input word, the edge, the first level, the level
    /// count, the planes), then each level's faces' planes, each as its byte length and its code. `None` only where a
    /// plane cannot be coded (no byte plane can fail).
    #[must_use]
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FAR_SHARES_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest[0].to_le_bytes());
        out.extend_from_slice(&self.digest[1].to_le_bytes());
        out.extend_from_slice(&self.input.to_le_bytes());
        out.extend_from_slice(&self.edge.to_le_bytes());
        out.extend_from_slice(&[FIRST_LEVEL as u8, self.levels.len() as u8, PLANES as u8]);
        for (l, cells) in self.levels.iter().enumerate() {
            let n = cells_per_edge(self.edge, FIRST_LEVEL + l as u32) as usize;
            for face in cells.chunks(n * n) {
                let land: Vec<i32> = face.iter().map(|c| i32::from(c[LAND])).collect();
                let mask: Vec<bool> = land.iter().map(|v| *v > 0).collect();
                put(&mut out, &coder::encode(&land, n, n)?);
                for p in EXPOSURE..PLANES {
                    let q: Vec<i32> = face.iter().map(|c| i32::from(c[p])).collect();
                    if q.iter().all(|v| *v == 0) {
                        put(&mut out, &[]);
                    } else {
                        put(&mut out, &coder::encode_masked(&q, &mask, n, n)?);
                    }
                }
            }
        }
        Some(out)
    }

    /// The record's head alone: its version, digest and input word — what a store's reader checks before decoding.
    #[must_use]
    pub fn head_of(bytes: &[u8]) -> Option<(u32, [u64; 2], u64)> {
        let b = bytes.get(..32)?;
        (b[..4] == MAGIC).then(|| {
            let w = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or([0; 8]));
            (
                u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                [w(8), w(16)],
                w(24),
            )
        })
    }

    /// ★ THE RECORD BACK; `None` for another version, a shape this build does not fold, or bytes that end early or run
    /// past their planes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<FarShares> {
        let (version, digest, input) = FarShares::head_of(bytes)?;
        let edge = u32::from_le_bytes(bytes.get(32..36)?.try_into().ok()?);
        let [first, count, planes] = *bytes.get(36..39)? else {
            return None;
        };
        if (version != FAR_SHARES_VERSION)
            | (u32::from(first) != FIRST_LEVEL)
            | (usize::from(planes) != PLANES)
            | (edge == 0)
            | (u32::from(count) != last_level(edge) - FIRST_LEVEL + 1)
        {
            return None;
        }
        let mut at = 39usize;
        let mut levels = Vec::with_capacity(usize::from(count));
        for l in 0..u32::from(count) {
            let n = cells_per_edge(edge, FIRST_LEVEL + l) as usize;
            let mut cells = vec![[0u8; PLANES]; 6 * n * n];
            for face in cells.chunks_mut(n * n) {
                let land = coder::decode(take(bytes, &mut at)?, n, n)?;
                let mask: Vec<bool> = land.iter().map(|v| *v > 0).collect();
                for (c, v) in face.iter_mut().zip(&land) {
                    c[LAND] = u8::try_from(*v).ok()?;
                }
                for p in EXPOSURE..PLANES {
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
            levels.push(cells);
        }
        (at == bytes.len()).then_some(FarShares {
            digest,
            input,
            edge,
            levels,
        })
    }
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

/// ★ THE INPUT WORD: what the fold reads — the record's version, the artifact's digest, the climate record's bytes (or
/// none), the body's words, and the laws' own answers at a sample of nodes ([`law_sample`]), so a law that moved folds the
/// world again even where nobody bumped the version.
#[must_use]
pub fn input_word(
    digest: [u64; 2],
    record: Option<&SeaWind>,
    words: &SubstanceWords,
    sample: u64,
) -> u64 {
    let mut h = fnv1a_u64(FNV_OFFSET, u64::from(FAR_SHARES_VERSION));
    h = fnv1a_u64(fnv1a_u64(h, digest[0]), digest[1]);
    h = match record {
        Some(r) => fnv1a(fnv1a_u64(h, 1), &r.to_bytes()),
        None => fnv1a_u64(h, 0),
    };
    h = fnv1a_u64(h, u64::from(words.has_air));
    h = fnv1a_u64(h, words.age_yr);
    h = fnv1a_u64(h, words.year_s);
    h = fnv1a_u64(h, words.p_sea_pa.map_or(u64::MAX, u64::from));
    h = fnv1a_u64(h, words.scale_height_m.map_or(u64::MAX, u64::from));
    fnv1a_u64(h, sample)
}

/// ★ THE LAWS' SAMPLE: the words of one node in every `node_count / LAW_SAMPLE`, folded — a few milliseconds that tell a
/// stored fold from the laws of this build.
#[must_use]
pub fn law_sample(lattice: &MacroLattice, draw: &dyn Fn(u32) -> Option<NodeShares>) -> u64 {
    let count = lattice.node_count();
    let step = (count / LAW_SAMPLE).max(1);
    let mut h = FNV_OFFSET;
    for n in (0..count).step_by(step) {
        h = match draw(n as u32) {
            Some(w) => {
                let mut b = vec![u8::from(w.land), w.form];
                b.extend_from_slice(&w.exposure.to_le_bytes());
                b.extend_from_slice(&w.plant.to_le_bytes());
                for r in w.rock {
                    b.extend_from_slice(&r.to_le_bytes());
                }
                for c in w.cover {
                    b.extend_from_slice(&c.to_le_bytes());
                }
                for f in w.floor {
                    b.extend_from_slice(&f.to_le_bytes());
                }
                fnv1a(h, &b)
            }
            None => fnv1a_u64(h, u64::MAX),
        };
    }
    h
}

/// ★ THE PLANET'S SHARD'S FOLD of its stored world: every node's words on the whole artifact (the climate record's plants
/// where the body carries life, [`living_climate`]), the input word, the fold, on `threads` threads.
#[must_use]
pub fn fold_artifact(
    artifact: &Artifact,
    lattice: &MacroLattice,
    words: SubstanceWords,
    record: Option<&SeaWind>,
    laws: Option<&crate::structure::OutcropLaws>,
    threads: usize,
) -> FarShares {
    let climate = living_climate(record, &words, artifact.sea_m);
    // ★ THE BARE ROCK BY THE RECORD (S5): the world's rock record decoded tile by tile as read, each bare node's rock its own ground's
    // outcrop ([`crate::structure::outcrop::node_rock_shares`]); a world without the record keeps the provinces' rocks.
    let held = laws.and_then(|_| crate::structure::LazyRecord::of(artifact, lattice));
    let rock = |n: u32| rock_of(lattice, laws, held.as_ref(), n);
    let draw = |n: u32| -> Option<NodeShares> {
        let ctx = Context {
            lattice,
            rows: artifact,
            sea_m: artifact.sea_m,
            words,
        };
        node_shares_with_rock(&ctx, climate.as_ref(), &rock, n)
    };
    let input = input_word(
        artifact.digest(),
        record,
        &words,
        law_sample(lattice, &draw),
    );
    FarShares::make(artifact.digest(), input, lattice, &draw, threads)
}

/// A node's bare rock by the decoded record, where the world holds one and the laws are given.
fn rock_of(
    lattice: &MacroLattice,
    laws: Option<&crate::structure::OutcropLaws>,
    record: Option<&crate::structure::LazyRecord<'_>>,
    n: u32,
) -> Option<crate::substance::Shares> {
    crate::structure::outcrop::node_rock_shares(
        lattice,
        record?,
        laws?,
        n,
        crate::structure::outcrop::NODE_ROCK_SIDE,
    )
}

/// ★ THE INPUT WORD OF A STORED WORLD without its fold: what a shard compares a stored record's word against.
#[must_use]
pub fn input_of(
    artifact: &Artifact,
    lattice: &MacroLattice,
    words: SubstanceWords,
    record: Option<&SeaWind>,
    laws: Option<&crate::structure::OutcropLaws>,
) -> u64 {
    let climate = living_climate(record, &words, artifact.sea_m);
    let held = laws.and_then(|_| crate::structure::LazyRecord::of(artifact, lattice));
    let rock = |n: u32| rock_of(lattice, laws, held.as_ref(), n);
    let draw = |n: u32| -> Option<NodeShares> {
        let ctx = Context {
            lattice,
            rows: artifact,
            sea_m: artifact.sea_m,
            words,
        };
        node_shares_with_rock(&ctx, climate.as_ref(), &rock, n)
    };
    input_word(
        artifact.digest(),
        record,
        &words,
        law_sample(lattice, &draw),
    )
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::modulo_arithmetic,
        reason = "a fixture's pattern picks its nodes with a remainder; never a kernel's path"
    )]
    use super::*;
    use crate::strata::Province;
    use crate::substance::{Node, Rise, whole};

    /// A small lattice on the home moon's ladder: `edge` nodes a face edge.
    fn small(edge: u32) -> MacroLattice {
        MacroLattice::with_edge(&crate::home::home_moon(), edge)
            .expect("the edge divides the ladder")
    }

    fn land(p: Province, m: crate::substance::Material) -> Ground {
        Ground::Land(Node {
            rise: Rise::Read,
            u_m_yr: Gf::ZERO,
            alpha: None,
            degree: None,
            soil_m: None,
            province: p,
            shares: whole(m),
        })
    }

    /// ★ A NODE'S WORDS: its rock share as the exposure, its province's bare rock as its rock (no record here), its other
    /// kinds as the cover, its plants; water is none of them.
    #[test]
    fn a_nodes_words_are_its_shares() {
        use crate::substance::{LifeForm, Material};
        let rock = NodeShares::of(&land(Province::FoldedBelt, Material::Granite), None);
        assert_eq!((rock.land, rock.exposure), (true, SHARE_ONE));
        assert_eq!(
            rock.rock[..],
            crate::substance::bare_rock(Province::FoldedBelt)[..ROCK_MATERIALS]
        );
        assert_eq!(rock.cover, [0; COVER_KINDS]);
        let soil = NodeShares::of(
            &land(Province::CrystallineBasement, Material::Soil),
            Some(Cover {
                form: LifeForm::ALL[3],
                share: Gf::HALF,
            }),
        );
        assert_eq!(soil.exposure, 0);
        assert_eq!(
            soil.cover[Material::Soil.index() - ROCK_MATERIALS],
            SHARE_ONE
        );
        assert_eq!((soil.plant, soil.form), (SHARE_ONE / 2, 3));
        assert_eq!(NodeShares::of(&Ground::Water, None), NodeShares::default());
        assert_eq!(share_units(Gf::from_i64(2)), SHARE_ONE);
        assert_eq!(share_units(-Gf::ONE), 0);
    }

    /// ★ A CELL IS THE MEAN OF ITS LAND NODES, A COARSER CELL THE SUM OF ITS FOUR, AND THE RECORD ROUND-TRIPS: a small
    /// lattice whose nodes alternate land and water, the land in two provinces with plants on a quarter of it; level 2's
    /// cells read half land and the land's own means, every coarser level reads the same means, the bytes decode back to
    /// the same fold on one thread or seven, and a cut record or another version refuses.
    #[test]
    fn a_cell_is_the_mean_of_its_land_nodes_and_the_record_round_trips() {
        use crate::substance::{LifeForm, Material};
        let lattice = small(16);
        let draw = |n: u32| -> Option<NodeShares> {
            let (_, i, j) = lattice.split(n);
            if (i + j) % 2 == 0 {
                return Some(NodeShares::default());
            }
            let p = if j < 8 {
                Province::FoldedBelt
            } else {
                Province::FlatShelf
            };
            let plants = (i % 4 == 1).then_some(Cover {
                form: LifeForm::ALL[2],
                share: Gf::ONE,
            });
            Some(NodeShares::of(&land(p, Material::Soil), plants))
        };
        let one = FarShares::make([1, 2], 9, &lattice, &draw, 1);
        let seven = FarShares::make([1, 2], 9, &lattice, &draw, 7);
        assert_eq!(one, seven, "the same bytes on any number of threads");
        assert_eq!((one.first(), one.last()), (2, 4));
        let c = one.cell(2, Face::ALL[0], 0, 0).expect("a cell");
        assert_eq!(c[LAND], 128, "half the nodes are land");
        assert_eq!(c[COVER + Material::Soil.index() - ROCK_MATERIALS], 255);
        assert_eq!(
            c[PLANTS + 2],
            64,
            "a quarter of the cell's land nodes stand at i ≡ 1 (mod 4)"
        );
        let whole_face = one.cell(4, Face::ALL[0], 0, 0).expect("the face's cell");
        assert_eq!(whole_face[LAND], 128);
        // The rock planes: the belt's bare rock in the belt's cell, the two provinces' mean over the face.
        let belt = crate::substance::bare_rock(Province::FoldedBelt);
        let shelf = crate::substance::bare_rock(Province::FlatShelf);
        let one_share = u64::from(SHARE_ONE);
        for k in 0..ROCK_MATERIALS {
            assert_eq!(c[ROCK + k], byte(u64::from(belt[k]), one_share), "{k}");
            assert_eq!(
                whole_face[ROCK + k],
                byte(u64::from(belt[k]) + u64::from(shelf[k]), 2 * one_share),
                "{k}"
            );
        }
        assert_eq!(one.cell(5, Face::ALL[0], 0, 0), None);
        assert_eq!(one.cell(2, Face::ALL[0], 4, 0), None);
        let bytes = one.to_bytes().expect("codes");
        assert_eq!(FarShares::from_bytes(&bytes).as_ref(), Some(&one));
        assert_eq!(
            FarShares::head_of(&bytes),
            Some((FAR_SHARES_VERSION, [1, 2], 9))
        );
        assert_eq!(FarShares::from_bytes(&bytes[..bytes.len() - 1]), None);
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(FarShares::from_bytes(&longer), None);
        let mut other = bytes.clone();
        other[4] = 99;
        assert_eq!(FarShares::from_bytes(&other), None);
        assert_eq!(FarShares::head_of(&bytes[..10]), None);
        assert_eq!(
            FarShares::head_of(b"NOPE_and_more_than_thirty_two_bytes"),
            None
        );
    }

    /// ★ THROUGH THE SEAMS: a cell off a face's edge is the neighbour face's edge cell the lattice's walk lands in; a cell
    /// on the face is its own; a corner reads its own face's corner cell.
    #[test]
    fn a_cell_off_the_face_is_read_across_the_seam() {
        let lattice = small(16);
        let draw = |n: u32| -> Option<NodeShares> {
            let (f, _, _) = lattice.split(n);
            Some(NodeShares {
                land: true,
                exposure: SHARE_ONE * u16::from(f.index()) / 8,
                ..NodeShares::default()
            })
        };
        let fold = FarShares::make([0, 0], 0, &lattice, &draw, 2);
        let f0 = Face::ALL[0];
        assert_eq!(fold.cell_at(&lattice, 2, f0, 1, 2), fold.cell(2, f0, 1, 2));
        for (ci, cj) in [(-1i64, 1i64), (4, 2), (2, -1), (1, 4)] {
            let across = fold
                .cell_at(&lattice, 2, f0, ci, cj)
                .expect("a cell across");
            assert_ne!(across[EXPOSURE], 0, "({ci}, {cj}) reads another face");
        }
        assert_eq!(
            fold.cell_at(&lattice, 2, f0, -1, -1),
            fold.cell(2, f0, 0, 0)
        );
    }

    /// ★ THE INPUT WORD moves with each input; the laws' sample with the laws' answers.
    #[test]
    fn the_input_word_moves_with_each_input() {
        let words = SubstanceWords {
            has_air: true,
            age_yr: 4,
            year_s: 5,
            p_sea_pa: Some(6),
            scale_height_m: Some(7),
        };
        let base = input_word([1, 2], None, &words, 3);
        assert_ne!(base, input_word([1, 3], None, &words, 3));
        assert_ne!(base, input_word([1, 2], None, &words, 4));
        let older = SubstanceWords { age_yr: 5, ..words };
        assert_ne!(base, input_word([1, 2], None, &older, 3));
        let lattice = small(4);
        let a = law_sample(&lattice, &|_| Some(NodeShares::default()));
        let b = law_sample(&lattice, &|n| {
            Some(NodeShares {
                land: n == 0,
                ..NodeShares::default()
            })
        });
        let c = law_sample(&lattice, &|_| None);
        assert_ne!(a, b);
        assert_ne!(a, c);
    }
}
