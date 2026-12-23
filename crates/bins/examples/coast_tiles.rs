//! ★ THE FAR COAST'S TILE EDGES (the descent's straight coasts, 2026-12-19): every stored 128 m tile of the home planet (finished
//! or far copy) read back (cluster down) against its four side neighbours on its face — where the neighbour is NOT stored, the
//! shared edge's nodes read from the rows: how many such edges hold LAND on the stored side (a node whose coast word is land)
//! facing a sea node across the edge, and how many unstored tiles beside stored ones hold land at all. A coast that falls on a
//! stored tile's edge beside an unstored sea tile is drawn as the tile's straight edge (the solved ground on one side, the 8 km
//! rows' sea on the other).
//!
//! `VD_REALM_STORE=<the home planet's store> cargo run --release -p vd-bins --example coast_tiles`

use std::collections::BTreeSet;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineForm, fine_word_range};
use vd_terrain::artifact::{FACIES_SHIFT, TILE_EDGE, coast_word};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::input_word_of;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn stored(store: &vd_io_prod::store::RedbStore, form: FineForm, input: u64, level: u8) -> BTreeSet<TileKey> {
    let (base, _) = fine_word_range(form, input);
    let mut from = base.clone();
    from.push(level);
    let mut to = base;
    to.push(level + 1);
    let at = from.len() - 1;
    let mut out = BTreeSet::new();
    while let Some((key, _)) = store.range(&from, &to, 1).into_iter().next() {
        let face = key[at + 1];
        let tx = u32::from_be_bytes(key[at + 2..at + 6].try_into().expect("tx"));
        let ty = u32::from_be_bytes(key[at + 6..at + 10].try_into().expect("ty"));
        out.insert(TileKey { face: Face::from_index(face).expect("a face"), tx: tx as i32, ty: ty as i32 });
        from.truncate(at + 1);
        from.push(face);
        from.extend_from_slice(&tx.to_be_bytes());
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

fn main() {
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the rows agree")
        .expect("an artifact");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    let level = FineLevel::L1.id();
    let mut held = stored(&store, FineForm::Finished, input, level);
    held.extend(stored(&store, FineForm::Far, input, level));
    let per_face = (artifact.node_count() / 6) as u32;
    let edge = f64::from(per_face).sqrt().round() as u32;
    let side = 1u32 << FineLevel::L1.tile_nodes_shift();
    let tiles_per = edge.div_ceil(side) as i32;
    // The rows' land word of a node (face, i, j), read through the artifact's 64-node row tiles (kept).
    let mut cache = std::collections::BTreeMap::new();
    let mut land = |face: Face, i: u32, j: u32| -> bool {
        let (tx, ty) = (i / TILE_EDGE, j / TILE_EDGE);
        let t = cache.entry((face.index(), tx, ty)).or_insert_with(|| artifact.tile(face, tx, ty));
        let w = (edge - tx * TILE_EDGE).min(TILE_EDGE);
        let row = t.rows[((j - ty * TILE_EDGE) * w + (i - tx * TILE_EDGE)) as usize];
        coast_word(row.receiver_facies >> FACIES_SHIFT) == 0
    };
    let (mut edges_open, mut edges_coast, mut coast_nodes) = (0u64, 0u64, 0u64);
    let mut unheld_with_land: BTreeSet<TileKey> = BTreeSet::new();
    let mut unheld_beside: BTreeSet<TileKey> = BTreeSet::new();
    for k in &held {
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let n = TileKey { face: k.face, tx: k.tx + dx, ty: k.ty + dy };
            if n.tx < 0 || n.ty < 0 || n.tx >= tiles_per || n.ty >= tiles_per || held.contains(&n) {
                continue;
            }
            edges_open += 1;
            unheld_beside.insert(n);
            // The neighbour's own land anywhere.
            let any_land = (0..side).any(|j| {
                (0..side).any(|i| {
                    let (x, y) = (n.tx as u32 * side + i, n.ty as u32 * side + j);
                    x < edge && y < edge && land(n.face, x, y)
                })
            });
            if any_land {
                unheld_with_land.insert(n);
            }
            // The shared edge: the held tile's border nodes and the neighbour's facing nodes.
            let mut hits = 0u64;
            for s in 0..side {
                let (a, b) = match (dx, dy) {
                    (1, 0) => ((k.tx as u32 * side + side - 1, k.ty as u32 * side + s), (n.tx as u32 * side, n.ty as u32 * side + s)),
                    (-1, 0) => ((k.tx as u32 * side, k.ty as u32 * side + s), (n.tx as u32 * side + side - 1, n.ty as u32 * side + s)),
                    (0, 1) => ((k.tx as u32 * side + s, k.ty as u32 * side + side - 1), (n.tx as u32 * side + s, n.ty as u32 * side)),
                    _ => ((k.tx as u32 * side + s, k.ty as u32 * side), (n.tx as u32 * side + s, n.ty as u32 * side + side - 1)),
                };
                if a.0 < edge && a.1 < edge && b.0 < edge && b.1 < edge && land(k.face, a.0, a.1) && !land(n.face, b.0, b.1) {
                    hits += 1;
                }
            }
            if hits > 0 {
                edges_coast += 1;
                coast_nodes += hits;
            }
        }
    }
    println!(
        "stored 128 m tiles {}; their side edges onto unstored tiles {} ({} unstored tiles beside them, {} of those hold land)",
        held.len(),
        edges_open,
        unheld_beside.len(),
        unheld_with_land.len()
    );
    println!(
        "edges where a LAND node of the stored tile faces a SEA node of the unstored one: {edges_coast} ({coast_nodes} node pairs, {:.0} km of coast on a tile edge)",
        coast_nodes as f64 * 8.192
    );
}
