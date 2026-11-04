//! ★ THE GROUND'S MATERIALS FROM THE NODE LAWS (the owner's choice after ruling B180: *"Node laws on both hosts first"*;
//! the surface design `docs/investigation/2026-11-02/surface_design.md` §4.2's stated fallback and §6.3 item 5). Each 8 km
//! node's shares come from the generator's one function (`vd_terrain::substance::node`) on the rows the client already
//! holds — the same bytes the planet's shard computes, nothing crossing — and each drawn piece carries MATERIAL WORDS on a
//! small grid beside its detail map ([`material_map`]), the nodes' shares interpolated between the nodes so no border
//! follows the 8 km lattice.
//!
//! **THE COMPOSITION** (what the shader draws from a texel's words, `ladder_fade.wesl` `detail_shade`):
//! - the node's bare-rock EXPOSURE `e` (its rock kinds' share) joins the slope's own rock per pixel:
//!   `1 − (1 − slope_rock)·(1 − e)` — the slope's law (`vd_terrain::surface::rock_share`) where the node is
//!   soil-mantled, the node's rock wherever its lowering passes the production; the snow lies where the slope holds it, as
//!   before (`snow = (1 − slope_rock)·word`), on the node's gentle bare rock too, so the rock seen is
//!   `slope_rock + (1 − slope_rock)·e·(1 − word)` — with `e` nought, today's paint exactly;
//! - THE ROCK is the node's PROVINCE's rocks (the bed draw's expectation, until the outcrop rule C14): their mean law
//!   colour, and the strongest of them textured over THE WHOLE ROCK PART at its scan's full contrast (ruling B181 item 2;
//!   its deviations average out, so the mean stays the province's) — `rock_share` is kept in the words, unread by the
//!   shader since;
//! - THE COVER is everything else the laws put there (the weathered face, a soil by its weathering, the playa's salt, the
//!   regolith, the ice): its mean law colour, and the strongest textured over its share of the cover;
//! - every kind not textured draws at its law colour, so the pixel's mean is the share-weighted law colours exactly and the
//!   far view, where the textures' mips end, is that mean.
//!
//! A texel whose nodes the client does not hold (no tile under them yet) or that stands wholly under water carries TODAY'S
//! PAINT ([`TODAY`]): the weathered rock face by the slope and the moderate soil — the look before this step, byte for byte.
//!
//! **Example.** A piece on the home planet's basement at 600 m: its nodes are soil-mantled, two of them under the young
//! soil and one under the strongly weathered; the texels between them carry a cover colour sliding from the young soil's
//! grey-yellow to the weathered soil's red, the stronger of the two textured; its steep gully walls draw the basement's
//! granite texture over a rock colour that is half granite, a quarter slate and a quarter marble.

use std::collections::BTreeMap;
use std::sync::Mutex;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::node_at;
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::{
    Context, Ground, MATERIALS, Material, ROCK_MATERIALS, SHARE_ONE, SubstanceWords, province_rocks,
};

use crate::artifact_book::ArtifactCache;

/// ★ THE LAW COLOURS (ruling B180 item 2, `docs/investigation/2026-11-03/ground_law_colours.md` §3; limestone the 25-sample
/// mean): each material's albedo in linear Rec.709 under an equal-energy light, in [`Material::ALL`]'s order — the import
/// manifest's `target_albedo` (a test holds them equal), and glacier ice's (no layer yet).
pub const LAW_COLOUR: [[f64; 3]; MATERIALS] = [
    [0.160, 0.141, 0.112],
    [0.225, 0.202, 0.178],
    [0.257, 0.210, 0.165],
    [0.401, 0.373, 0.330],
    [0.133, 0.115, 0.104],
    [0.198, 0.171, 0.142],
    [0.218, 0.153, 0.095],
    [0.225, 0.138, 0.075],
    [0.237, 0.147, 0.080],
    [0.167, 0.094, 0.052],
    [0.198, 0.171, 0.142],
    [0.249, 0.185, 0.118],
    [0.235, 0.198, 0.137],
    [0.827, 0.785, 0.709],
    [0.949, 0.979, 0.981],
    [0.154, 0.135, 0.109],
    [0.430, 0.452, 0.441],
];

/// The material grid's texels a side over a piece: sixteen over its own columns' extent `[−½, CHUNK_EDGE − ½]`, and a
/// margin texel each side for the filter's reach.
pub const MATERIAL_TEXELS: usize = 18;
/// The piece's own columns a material texel spans: its edge over sixteen (3.875). Texel `t` stands at the own column
/// `MATERIAL_STEP·(t − ½) − ½`.
pub const MATERIAL_STEP: f64 = CHUNK_EDGE as f64 / (MATERIAL_TEXELS - 2) as f64;

/// ★ ONE NODE AS THE DRAWING READS IT: land with its exposure, its province's rock composition (summing to one) and its
/// cover's shares (the non-rock kinds, summing to `1 − exposure`), or water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeDraw {
    Land {
        exposure: f64,
        rock: [f64; ROCK_MATERIALS],
        cover: [f64; MATERIALS],
    },
    Water,
}

/// The drawing's summary of the generator's answer for a node.
#[must_use]
pub fn node_draw(ground: Ground) -> NodeDraw {
    let Ground::Land(node) = ground else {
        return NodeDraw::Water;
    };
    let one = f64::from(SHARE_ONE);
    let share = node.shares.map(|s| f64::from(s) / one);
    let province = province_rocks(node.province);
    let mut rock = [0.0; ROCK_MATERIALS];
    for (r, p) in rock.iter_mut().zip(province) {
        *r = f64::from(p) / one;
    }
    let mut cover = share;
    cover[..ROCK_MATERIALS].fill(0.0);
    NodeDraw::Land {
        exposure: share[..ROCK_MATERIALS].iter().sum(),
        rock,
        cover,
    }
}

/// ★ THE NODES A REALM'S PIECES HAVE READ, per artifact digest, and the body words each realm's laws read — shared by the
/// builders; a node is computed once per digest (its rows never change), and `None` (a row not held) is never kept.
#[derive(Debug, Default)]
pub struct NodeBook {
    store: Mutex<NodeStore>,
}

#[derive(Debug, Default)]
struct NodeStore {
    words: BTreeMap<RealmId, SubstanceWords>,
    nodes: BTreeMap<RealmId, ([u64; 2], BTreeMap<u32, NodeDraw>)>,
}

impl NodeBook {
    /// State a realm's words (its charter's air, the landscape's time).
    pub fn set_words(&self, realm: RealmId, words: SubstanceWords) {
        self.lock().words.insert(realm, words);
    }

    /// A realm's words, if stated.
    #[must_use]
    pub fn words(&self, realm: RealmId) -> Option<SubstanceWords> {
        self.lock().words.get(&realm).copied()
    }

    /// Forget a realm's nodes and words.
    pub fn forget(&self, realm: RealmId) {
        let mut store = self.lock();
        store.words.remove(&realm);
        store.nodes.remove(&realm);
    }

    /// How many nodes a realm holds (a reading).
    #[must_use]
    pub fn held(&self, realm: RealmId) -> usize {
        self.lock().nodes.get(&realm).map_or(0, |(_, m)| m.len())
    }

    /// The draws of `nodes` on the artifact `digest` of `realm`: those kept, the rest computed by `compute` (outside the
    /// lock) and kept where it answers.
    fn draws(
        &self,
        realm: RealmId,
        digest: [u64; 2],
        nodes: &[u32],
        compute: &dyn Fn(u32) -> Option<NodeDraw>,
    ) -> BTreeMap<u32, NodeDraw> {
        let mut out = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let store = self.lock();
            let held = store.nodes.get(&realm).filter(|(d, _)| *d == digest);
            for &n in nodes {
                match held.and_then(|(_, m)| m.get(&n)) {
                    Some(d) => {
                        out.insert(n, *d);
                    }
                    None => missing.push(n),
                }
            }
        }
        let fresh: Vec<(u32, NodeDraw)> = missing
            .into_iter()
            .filter_map(|n| compute(n).map(|d| (n, d)))
            .collect();
        if !fresh.is_empty() {
            let mut store = self.lock();
            let entry = store
                .nodes
                .entry(realm)
                .or_insert_with(|| (digest, BTreeMap::new()));
            if entry.0 != digest {
                *entry = (digest, BTreeMap::new());
            }
            for (n, d) in fresh {
                entry.1.insert(n, d);
                out.insert(n, d);
            }
        }
        out
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, NodeStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// ★ ONE TEXEL'S WORDS before they are packed: the cover's and the rock's mean law colours (linear), the exposure, the
/// textured kinds and their shares within their group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TexelWords {
    pub cover: [f64; 3],
    pub exposure: f64,
    pub rock: [f64; 3],
    pub rock_share: f64,
    pub cover_share: f64,
    pub rock_kind: Material,
    pub cover_kind: Material,
}

/// ★ TODAY'S PAINT as words: no node exposure, the weathered rock face by the slope and the moderate soil, each whole.
pub const TODAY: TexelWords = TexelWords {
    cover: LAW_COLOUR[Material::Soil as usize],
    exposure: 0.0,
    rock: LAW_COLOUR[Material::WeatheredRockFace as usize],
    rock_share: 1.0,
    cover_share: 1.0,
    rock_kind: Material::WeatheredRockFace,
    cover_kind: Material::Soil,
};

/// The mean law colour of a composition and its strongest kind (ties to the lower) with its share of the composition's
/// whole; `None` for an empty composition.
fn mean_and_strongest(comp: &[f64], first: usize) -> Option<([f64; 3], usize, f64)> {
    let total: f64 = comp.iter().sum();
    if total <= 1e-9 {
        return None;
    }
    let mut colour = [0.0; 3];
    let mut best = 0;
    for (k, &w) in comp.iter().enumerate() {
        for (c, l) in colour.iter_mut().zip(LAW_COLOUR[first + k]) {
            *c += w * l / total;
        }
        if w > comp[best] {
            best = k;
        }
    }
    Some((colour, first + best, comp[best] / total))
}

/// ★ A TEXEL'S WORDS from the nodes around it, each with its bilinear weight: water and unheld nodes take no part (their
/// weight goes to the others); with no land node, [`TODAY`].
#[must_use]
pub fn texel_words(around: &[(f64, Option<NodeDraw>)]) -> TexelWords {
    let mut weight = 0.0;
    let mut exposure = 0.0;
    let mut rock = [0.0; ROCK_MATERIALS];
    let mut cover = [0.0; MATERIALS];
    for (w, d) in around {
        if let Some(NodeDraw::Land {
            exposure: e,
            rock: r,
            cover: c,
        }) = d
        {
            weight += w;
            exposure += w * e;
            for (acc, v) in rock.iter_mut().zip(r) {
                *acc += w * v;
            }
            for (acc, v) in cover.iter_mut().zip(c) {
                *acc += w * v;
            }
        }
    }
    // No land node: no rock composition either (a land node's province rocks sum to its weight).
    let Some((rock_colour, rock_kind, rock_share)) = mean_and_strongest(&rock, 0) else {
        return TODAY;
    };
    let (cover_colour, cover_kind, cover_share) = mean_and_strongest(
        &cover[ROCK_MATERIALS..],
        ROCK_MATERIALS,
    )
    .unwrap_or((TODAY.cover, Material::Soil as usize, 1.0));
    TexelWords {
        cover: cover_colour,
        exposure: exposure / weight,
        rock: rock_colour,
        rock_share,
        cover_share,
        rock_kind: Material::ALL[rock_kind],
        cover_kind: Material::ALL[cover_kind],
    }
}

/// sRGB's transfer of a linear value in `[0, 1]`, as a byte (the colour arrays are `Rgba8UnormSrgb`: the card decodes them
/// to linear before it filters).
#[must_use]
pub fn srgb_byte(linear: f64) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

/// A share in `[0, 1]` as a linear byte.
fn unorm(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// ★ A TEXEL'S THREE PACKED WORDS: `a` the cover's colour (sRGB) and the exposure, `b` the rock's colour (sRGB) and the
/// rock kind's share, `c` the cover kind's share, the rock kind, the cover kind (their [`Material`] indices) and one.
#[must_use]
pub fn pack(w: &TexelWords) -> [[u8; 4]; 3] {
    let [cr, cg, cb] = w.cover.map(srgb_byte);
    let [rr, rg, rb] = w.rock.map(srgb_byte);
    [
        [cr, cg, cb, unorm(w.exposure)],
        [rr, rg, rb, unorm(w.rock_share)],
        [
            unorm(w.cover_share),
            w.rock_kind as u8,
            w.cover_kind as u8,
            255,
        ],
    ]
}

/// ★ A PIECE'S MATERIAL WORDS: three levels of `MATERIAL_TEXELS²` texels in rows, as [`pack`] packs them.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialMap {
    pub a: Vec<[u8; 4]>,
    pub b: Vec<[u8; 4]>,
    pub c: Vec<[u8; 4]>,
}

impl MaterialMap {
    /// Every texel today's paint (a piece with no nodes to read).
    #[must_use]
    pub fn today() -> MaterialMap {
        let [a, b, c] = pack(&TODAY);
        let n = MATERIAL_TEXELS * MATERIAL_TEXELS;
        MaterialMap {
            a: vec![a; n],
            b: vec![b; n],
            c: vec![c; n],
        }
    }
}

/// The four nodes around a texel of the piece `(face, rung, x, y)` — texel `(tx, ty)` stands at the piece's own column
/// `MATERIAL_STEP·(t − ½) − ½` — each with its bilinear weight.
fn texel_nodes(
    lattice: &MacroLattice,
    (face, rung, x, y): (Face, u8, i32, i32),
    (tx, ty): (usize, usize),
) -> [(f64, u32); 4] {
    let edge = CHUNK_EDGE as f64;
    let scale = f64::from(1u32 << rung) / f64::from(lattice.cells_per_node);
    let at = |c: i32, t: usize| -> (i64, f64) {
        // The texel's centre in rung-0 cells, `(column + ½)·2^rung`, in nodes from the first node's centre.
        let column_half = edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5);
        let n = column_half * scale - 0.5;
        (n.floor() as i64, n - n.floor())
    };
    let ((ni, fi), (nj, fj)) = (at(x, tx), at(y, ty));
    [
        ((1.0 - fi) * (1.0 - fj), node_at(lattice, face, ni, nj)),
        (fi * (1.0 - fj), node_at(lattice, face, ni + 1, nj)),
        ((1.0 - fi) * fj, node_at(lattice, face, ni, nj + 1)),
        (fi * fj, node_at(lattice, face, ni + 1, nj + 1)),
    ]
}

/// ★ THE MATERIAL WORDS OF A PIECE'S FOOTPRINT `(face, rung, x, y)`: each texel's nodes' draws (the book's, else the
/// generator's function on the rows the artifact's tiles hold) interpolated by [`texel_words`]; today's paint where the
/// realm has no artifact, no lattice or no words yet.
#[must_use]
pub fn material_map(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    book: &NodeBook,
    footprint: (Face, u8, i32, i32),
) -> MaterialMap {
    let (Some(a), Some(lattice), Some(words)) = (artifact, body.macro_lattice(), book.words(realm))
    else {
        return MaterialMap::today();
    };
    let around: Vec<[(f64, u32); 4]> = (0..MATERIAL_TEXELS)
        .flat_map(|ty| (0..MATERIAL_TEXELS).map(move |tx| (tx, ty)))
        .map(|t| texel_nodes(&lattice, footprint, t))
        .collect();
    let mut nodes: Vec<u32> = around.iter().flatten().map(|&(_, n)| n).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let tiles = a.tiles();
    let ctx = Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: a.head.sea_m,
        words,
    };
    let draws = book.draws(realm, a.head.digest, &nodes, &|n| {
        vd_terrain::substance::node(&ctx, n, None).map(node_draw)
    });
    let mut map = MaterialMap {
        a: Vec::with_capacity(around.len()),
        b: Vec::with_capacity(around.len()),
        c: Vec::with_capacity(around.len()),
    };
    for four in &around {
        let near: Vec<(f64, Option<NodeDraw>)> = four
            .iter()
            .map(|&(w, n)| (w, draws.get(&n).copied()))
            .collect();
        let [pa, pb, pc] = pack(&texel_words(&near));
        map.a.push(pa);
        map.b.push(pb);
        map.c.push(pc);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_terrain::Gf;
    use vd_terrain::strata::Province;
    use vd_terrain::substance::{Node, Rise, whole};

    fn land(province: Province, shares: [u16; MATERIALS]) -> Ground {
        Ground::Land(Node {
            rise: Rise::Read,
            u_m_yr: Gf::ZERO,
            alpha: None,
            degree: None,
            soil_m: None,
            province,
            shares,
        })
    }

    /// The plain data's derives (read by a log or a failed assertion).
    #[test]
    fn the_words_and_the_draws_are_plain_data() {
        let draw = node_draw(Ground::Water);
        assert!(format!("{draw:?}").contains("Water"));
        assert!(format!("{TODAY:?}").contains("WeatheredRockFace"));
        let map = MaterialMap::today();
        assert_eq!(map.clone(), map);
        assert!(format!("{map:?}").contains("MaterialMap"));
        let book = NodeBook::default();
        assert!(format!("{book:?}").contains("NodeBook"));
        assert_ne!(
            TODAY,
            TexelWords {
                exposure: 1.0,
                ..TODAY
            }
        );
    }

    #[test]
    fn the_law_colours_are_the_manifests_targets() {
        let json = include_str!("../../surface-import/ground_materials.json");
        let manifest: serde_json::Value = serde_json::from_str(json).expect("the manifest");
        let materials = manifest["materials"].as_array().expect("its materials");
        assert_eq!(
            materials.len(),
            MATERIALS - 1,
            "every material but the ice has a layer"
        );
        for entry in materials {
            let kind = entry["kind"].as_str().expect("a kind");
            let m = Material::of_kind_word(kind).expect("a material of the module's");
            let target: Vec<f64> = entry["target_albedo"]
                .as_array()
                .expect("a target")
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            assert_eq!(target, LAW_COLOUR[m.index()].to_vec(), "{kind}");
        }
        // Today's paint is the law colours of the weathered rock face and the moderate soil.
        assert_eq!(TODAY.rock, [0.198, 0.171, 0.142]);
        assert_eq!(TODAY.cover, [0.225, 0.138, 0.075]);
    }

    #[test]
    fn a_nodes_draw_splits_its_rock_from_its_cover() {
        assert_eq!(node_draw(Ground::Water), NodeDraw::Water);
        let NodeDraw::Land {
            exposure,
            rock,
            cover,
        } = node_draw(land(Province::CrystallineBasement, whole(Material::Soil)))
        else {
            panic!("land");
        };
        assert_eq!(exposure, 0.0);
        // The basement's rocks: granite half, slate (shale) and marble (limestone) a quarter each.
        assert_eq!(rock, [0.0, 0.5, 0.0, 0.25, 0.25]);
        assert_eq!(cover[Material::Soil.index()], 1.0);
        let NodeDraw::Land {
            exposure, cover, ..
        } = node_draw(land(
            Province::FlatShelf,
            province_rocks(Province::FlatShelf),
        ))
        else {
            panic!("land");
        };
        assert_eq!(exposure, 1.0);
        assert!(cover.iter().all(|&c| c == 0.0));
    }

    #[test]
    fn a_texel_interpolates_its_land_nodes_and_keeps_the_mean() {
        let soil = node_draw(land(
            Province::CrystallineBasement,
            whole(Material::SoilYoung),
        ));
        let red = node_draw(land(
            Province::CrystallineBasement,
            whole(Material::SoilWeathered),
        ));
        let rock = node_draw(land(
            Province::CrystallineBasement,
            province_rocks(Province::CrystallineBasement),
        ));
        // Halfway between a young and a weathered soil: the cover colour their mean, the young one textured (ties low).
        let w = texel_words(&[(0.5, Some(soil)), (0.5, Some(red))]);
        let young = LAW_COLOUR[Material::SoilYoung.index()];
        let weathered = LAW_COLOUR[Material::SoilWeathered.index()];
        for k in 0..3 {
            assert!((w.cover[k] - 0.5 * (young[k] + weathered[k])).abs() < 1e-12);
        }
        assert_eq!((w.cover_kind, w.cover_share), (Material::SoilYoung, 0.5));
        assert_eq!(w.exposure, 0.0);
        // The rock: the basement's mean, granite textured over half.
        assert_eq!((w.rock_kind, w.rock_share), (Material::Granite, 0.5));
        // Water and an unheld node take no part: a quarter of rock beside water reads the rock node whole.
        let w = texel_words(&[
            (0.25, Some(rock)),
            (0.5, Some(NodeDraw::Water)),
            (0.25, None),
        ]);
        assert_eq!(w.exposure, 1.0);
        assert_eq!(
            (w.cover_kind, w.cover_share),
            (Material::Soil, 1.0),
            "no cover: today's soil"
        );
        // Three quarters of the weight on the rock node, a quarter on the soil: the exposure three quarters.
        let w = texel_words(&[(0.75, Some(rock)), (0.25, Some(red))]);
        assert!((w.exposure - 0.75).abs() < 1e-12);
        assert_eq!(w.cover_kind, Material::SoilWeathered);
        // No land at all: today's paint.
        assert_eq!(texel_words(&[(1.0, Some(NodeDraw::Water))]), TODAY);
        assert_eq!(texel_words(&[]), TODAY);
    }

    #[test]
    fn the_words_pack_into_three_texels() {
        assert_eq!(srgb_byte(0.0), 0);
        assert_eq!(srgb_byte(1.0), 255);
        assert_eq!(srgb_byte(0.002), 7);
        assert_eq!(
            srgb_byte(0.198),
            123,
            "the law doc's sRGB byte for the rock face"
        );
        let [a, b, c] = pack(&TODAY);
        assert_eq!(a, [130, 104, 77, 0]);
        assert_eq!(b, [123, 115, 105, 255]);
        assert_eq!(
            c,
            [
                255,
                Material::WeatheredRockFace as u8,
                Material::Soil as u8,
                255
            ]
        );
        let today = MaterialMap::today();
        assert_eq!(today.a.len(), MATERIAL_TEXELS * MATERIAL_TEXELS);
        assert!(today.c.iter().all(|t| *t == c));
    }

    #[test]
    fn a_pieces_texels_name_the_nodes_around_their_centres() {
        let body = vd_terrain::home::home_moon();
        let lattice = body.macro_lattice().expect("a lattice");
        let cpn = f64::from(lattice.cells_per_node);
        // A rung where a piece spans several nodes.
        let rung = (0..20u8)
            .find(|&r| f64::from((CHUNK_EDGE as u32) << r) >= 4.0 * cpn)
            .expect("a rung");
        let footprint = (Face::PosZ, rung, 1, 1);
        for t in [(0, 0), (5, 9), (17, 17)] {
            let four = texel_nodes(&lattice, footprint, t);
            let sum: f64 = four.iter().map(|(w, _)| w).sum();
            assert!((sum - 1.0).abs() < 1e-12);
            assert!(four.iter().all(|(w, _)| *w >= 0.0));
        }
        // The texel's nodes and weights by its centre: own column 3.875·4.5 − ½ of the piece one along.
        let (nx, frac) = {
            let half = CHUNK_EDGE as f64 + MATERIAL_STEP * 4.5;
            let n = half * f64::from(1u32 << rung) / cpn - 0.5;
            (n.floor(), n - n.floor())
        };
        assert_eq!(MATERIAL_STEP, 3.875);
        let four = texel_nodes(&lattice, footprint, (5, 5));
        assert_eq!(four[0].1, lattice.index(Face::PosZ, nx as i32, nx as i32));
        assert!((four[1].0 - frac * (1.0 - frac)).abs() < 1e-12);
    }

    /// The home moon's cache holding the tiles of its first face, every row of an artifact whose rows are `row`.
    fn moon_cache(realm: RealmId, row: vd_terrain::artifact::Row) -> ArtifactCache {
        use vd_terrain::artifact::{ARTIFACT_VERSION, Artifact, DRY_M};
        use vd_wire::channels::BulkMsg;
        let artifact = Artifact {
            edge: 68,
            version: ARTIFACT_VERSION,
            sea_m: DRY_M,
            rows: vec![row; 6 * 68 * 68],
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
        };
        let mut rx = crate::artifact_book::ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 1,
            version: ARTIFACT_VERSION,
            edge: 68,
            digest: [5, 6],
            tiles_per_edge: 2,
            levels: 0,
            sea_m: DRY_M,
            coast_parts: 0,
            low_m: -100,
            high_m: 100,
            wind_parts: 0,
        });
        for (tx, ty) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            rx.accept(BulkMsg::ArtifactTile {
                realm,
                face: Face::PosX.index(),
                tx,
                ty,
                rows: artifact.tile(Face::PosX, tx, ty).to_bytes(),
            });
        }
        rx.book().get(realm).cloned().expect("a cache")
    }

    /// ★ THE WHOLE PATH: the tiles of one face held, the words stated — every texel of a piece inside the face reads its
    /// nodes' laws (a dry body with air: its province's bare rock; an airless one: the regolith), a piece at the face's
    /// edge leans on the held side, and the book keeps the nodes it computed.
    #[test]
    fn a_piece_on_held_tiles_draws_its_nodes_laws() {
        let body = vd_terrain::home::home_moon();
        let realm = RealmId::Planet(6);
        let book = NodeBook::default();
        let dry = vd_terrain::artifact::Row {
            z_m: 100,
            water_m: vd_terrain::artifact::DRY_M,
            receiver_facies: vd_terrain::artifact::RECEIVER_NONE,
            discharge_log: 0,
            temperature: 100,
            rain: 0,
            aridity: 255,
            province: Province::RiftBasalt.code(),
        };
        let cache = moon_cache(realm, dry);
        // Without words: today's paint.
        let footprint = (Face::PosX, 9, 1, 1);
        assert_eq!(
            material_map(&body, Some(&cache), realm, &book, footprint),
            MaterialMap::today()
        );
        book.set_words(
            realm,
            SubstanceWords {
                has_air: true,
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
            },
        );
        let map = material_map(&body, Some(&cache), realm, &book, footprint);
        let rift = texel_words(&[(
            1.0,
            Some(node_draw(land(
                Province::RiftBasalt,
                province_rocks(Province::RiftBasalt),
            ))),
        )]);
        assert_eq!(rift.rock_kind, Material::Basalt);
        assert!(
            (rift.rock_share - 0.75).abs() < 1e-12,
            "andesite a quarter, basalt and gabbro the rest"
        );
        assert!(map.a.iter().all(|t| *t == pack(&rift)[0]));
        assert!(map.c.iter().all(|t| *t == pack(&rift)[2]));
        assert!(book.held(realm) > 0);
        // A piece at the face's corner: the unheld faces take no part, the held side's rock stands.
        let edge = material_map(&body, Some(&cache), realm, &book, (Face::PosX, 9, 0, 0));
        assert_eq!(edge.b[0], pack(&rift)[1]);
        // Airless: the regolith covers it.
        let airless = NodeBook::default();
        airless.set_words(
            realm,
            SubstanceWords {
                has_air: false,
                age_yr: 1,
            },
        );
        let moon = material_map(&body, Some(&cache), realm, &airless, footprint);
        assert_eq!(moon.c[0][2], Material::Regolith as u8);
        assert_eq!(moon.a[0][3], 0, "no bare rock at node scale");
    }

    #[test]
    fn a_piece_without_an_artifact_or_words_draws_todays_paint_and_the_book_keeps_its_nodes() {
        let body = vd_terrain::home::home_moon();
        let realm = RealmId::Planet(5);
        let book = NodeBook::default();
        let footprint = (Face::PosX, 3, 0, 0);
        assert_eq!(
            material_map(&body, None, realm, &book, footprint),
            MaterialMap::today()
        );
        let words = SubstanceWords {
            has_air: false,
            age_yr: 1,
        };
        book.set_words(realm, words);
        assert_eq!(book.words(realm), Some(words));
        // The book computes a node once per digest, keeps what answers and drops the rest.
        let seen = std::cell::Cell::new(0);
        let compute = |n: u32| {
            seen.set(seen.get() + 1);
            (n != 2).then_some(NodeDraw::Water)
        };
        let first = book.draws(realm, [1, 1], &[1, 2, 3], &compute);
        assert_eq!(first.len(), 2);
        assert_eq!(seen.get(), 3);
        let again = book.draws(realm, [1, 1], &[1, 2, 3], &compute);
        assert_eq!(again, first);
        assert_eq!(seen.get(), 4, "only the unanswered node again");
        assert_eq!(book.held(realm), 2);
        // A new digest starts the realm's nodes anew.
        let _ = book.draws(realm, [2, 2], &[7], &compute);
        assert_eq!(book.held(realm), 1);
        let _ = book.draws(realm, [2, 2], &[2], &compute);
        assert_eq!(book.held(realm), 1);
        book.forget(realm);
        assert_eq!((book.words(realm), book.held(realm)), (None, 0));
    }
}
