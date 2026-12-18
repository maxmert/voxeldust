//! ★ HOW MUCH OF A PLANET'S FINE GROUND IS SOLVED (2026-12-13, the owner on the orbit film: "Why a lot of far rung tiles are not
//! solved at all?"). Reads a realm store (the cluster down) and counts, under the world's input words of this build:
//!
//! - the advance's own set — every 128 m tile holding a node over the sea or under it by less than 200 m (`AHEAD_SHALLOW_M`);
//! - of those, the tiles stored finished or as far copies (either serves the far rungs), and the stored 16 m tiles;
//! - every other input word the store still holds rows under (older fine versions or worlds), with its tile count.
//!
//! `VD_REALM_STORE=<home planet store> cargo run --release -p vd-bins --example fine_census`

use std::collections::BTreeSet;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineForm, fine_word_range, fine_words};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::input_word_of;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// Every tile stored under `input` in `form` at `level` (one bounded read a tile, jumping to the next row's prefix).
fn stored(
    store: &vd_io_prod::store::RedbStore,
    form: FineForm,
    input: u64,
    level: u8,
) -> BTreeSet<TileKey> {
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
        out.insert(TileKey {
            face: Face::from_index(face).expect("a face"),
            tx: tx as i32,
            ty: ty as i32,
        });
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
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    // The advance's set: every 128 m tile holding a node over the sea or under it by less than 200 m.
    let shift = FineLevel::L1.tile_nodes_shift();
    let floor = i32::from(artifact.sea_m) - vd_bins::fine_source::AHEAD_SHALLOW_M;
    let mut want = BTreeSet::new();
    let mut every = BTreeSet::new();
    for (node, row) in artifact.rows.iter().enumerate() {
        let (face, i, j) = lattice.split(node as u32);
        let t = TileKey {
            face,
            tx: i >> shift,
            ty: j >> shift,
        };
        every.insert(t);
        if i32::from(row.z_m) > floor {
            want.insert(t);
        }
    }
    let l1 = input_word_of(FineLevel::L1, artifact.digest());
    let l2 = input_word_of(FineLevel::L2, artifact.digest());
    let finished = stored(&store, FineForm::Finished, l1, FineLevel::L1.id());
    let far = stored(&store, FineForm::Far, l1, FineLevel::L1.id());
    let either: BTreeSet<TileKey> = finished.union(&far).copied().collect();
    let held = either.intersection(&want).count();
    println!(
        "128 m tiles on the planet {}; the advance's set (land and shallow sea) {}; stored under this build's word {l1:#x}: \
         finished {}, far copies {}, either {} — {held} of the advance's set ({:.1} %)",
        every.len(),
        want.len(),
        finished.len(),
        far.len(),
        either.len(),
        100.0 * held as f64 / want.len().max(1) as f64,
    );
    let fine16 = stored(&store, FineForm::Finished, l2, FineLevel::L2.id());
    println!("16 m tiles stored finished under this build's word {l2:#x}: {}", fine16.len());
    for form in [FineForm::Finished, FineForm::Far, FineForm::Raw] {
        for word in fine_words(&store, form).expect("the words") {
            if word == l1 || word == l2 {
                continue;
            }
            let n1 = stored(&store, form, word, FineLevel::L1.id()).len();
            let n2 = stored(&store, form, word, FineLevel::L2.id()).len();
            println!("another word in {form:?}: {word:#x} — 128 m tiles {n1}, 16 m tiles {n2}");
        }
    }
}
