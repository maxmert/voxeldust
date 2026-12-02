//! ★ THE DRAWN GROUND UNDER A STAND (R2's renders, 2026-12-02): the height every host draws at each given direction — the
//! home planet's stored finished tiles at both fine levels as the shard holds them (their water and, at the 16 m level, their
//! river lists with the channels cut, `FineBook::insert_rivers`), under the same tile words the shard keys them by (the
//! benches' salts read from the same switches, e.g. `VD_BENCH_RIVERS=law`). A pose set from a river list's thalweg stands
//! wherever that solve's own ground stood; a stand set from this stands on the ground the player sees.
//!
//! **Example.** The savanna creek's walker: its eye 9.6 m under the drawn ground when placed 2 m over the list's thalweg — the
//! drawn 16 m ground there stands ~11 m over the law's own solve (B96's form: today's 128 m ground plus the law's finer detail).
//!
//! `VD_REALM_STORE=<a copy of the home planet's store> VD_BENCH_RIVERS=law cargo run --release -p vd-bins --example
//! stand_ground -- X,Y,Z [X,Y,Z …]` (directions or points in the planet's frame) — prints one line a point: its ground over
//! the sea, m.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::ZField;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::{FineBook, FineField};
use vd_terrain::fine::tile::{
    decode_levels, decode_river_list, decode_water_levels, input_word_of,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const HOME: u64 = 4_030_111_653_607_004_909;

fn main() {
    let points: Vec<DVec3> = std::env::args()
        .skip(1)
        .map(|a| {
            let v: Vec<f64> = a
                .split(',')
                .map(|x| x.trim().parse().expect("a number"))
                .collect();
            DVec3::new(v[0], v[1], v[2]).normalize()
        })
        .collect();
    assert!(!points.is_empty(), "X,Y,Z [X,Y,Z …]");
    let realm = RealmId::Planet(HOME);
    let (rows, _) = vd_bins::home_system_world(UNIVERSE);
    let radius_m = rows
        .iter()
        .find(|r| r.realm == realm)
        .and_then(|r| match r.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
            _ => None,
        })
        .expect("the home planet is round");
    let charter = vd_bins::body_charter(
        UNIVERSE,
        &BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let body = BodyDefinition::from_seed(HOME, radius_m, vd_bins::facts_of_charter(&charter))
        .expect("a ladder");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names a file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let sea_r = body.radius_m() + f64::from(artifact.sea_m);
    let body = body.with_sea_m(artifact.sea());
    // The shard's own tile words (`fine_source`: the stamps' salt, then the benches'; the world's fill is the record's, so the
    // fill bench's salt is off).
    let word = |level: FineLevel| {
        vd_bins::lowland_fill::salt(
            vd_bins::asset_forms::salt(input_word_of(level, artifact.digest())),
            false,
            level == FineLevel::L2,
        )
    };
    let book = |level: FineLevel| {
        let mut book =
            FineBook::new(level, &body, &lattice, artifact.sea_m).expect("the level applies");
        book.set_points_seed(body.seed());
        let input = word(level);
        let shift = level.tile_nodes_shift();
        let mut keys: BTreeMap<(u8, i32, i32), vd_seed::bend::Face> = BTreeMap::new();
        for &p in &points {
            let (f, i, j) = lattice.split(vd_bins::drainage_gates::node_under(&lattice, p));
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let (tx, ty) = ((i >> shift) + dx, (j >> shift) + dy);
                    if tx >= 0 && ty >= 0 {
                        keys.insert((f.index(), tx, ty), f);
                    }
                }
            }
        }
        let (mut held, mut lists) = (0, 0);
        for (&(fi, tx, ty), &face) in &keys {
            let at = FineAt {
                form: FineForm::Finished,
                input,
                level: level.id(),
                face: fi,
                tx: tx as u32,
                ty: ty as u32,
            };
            if let Ok(Some(bytes)) = read_fine_record(&store, &at) {
                let key = TileKey { face, tx, ty };
                if let Some((_, w)) = decode_water_levels(&bytes, level) {
                    book.insert_water_from(key, 0, w);
                } else if let Some((_, levels)) = decode_levels(&bytes, level) {
                    book.insert(key, levels);
                }
                held += 1;
                if let Some(links) = decode_river_list(&bytes).filter(|l| !l.is_empty()) {
                    lists += usize::from(book.insert_rivers(key, links));
                }
            }
        }
        eprintln!(
            "{level:?}: {held} of {} stored tiles held under the word {input:#x}, {lists} with a river list",
            keys.len()
        );
        Arc::new(book)
    };
    let (l1, l2) = (book(FineLevel::L1), book(FineLevel::L2));
    let inner: Arc<dyn ZField + Send + Sync> = Arc::new(artifact);
    let field = FineField {
        inner,
        book: l1,
        finer: Some(l2),
    };
    for p in points {
        let g = vd_terrain::height::height_field_m(&body, &field, p.to_array(), 0)
            .expect("the ground is held");
        let w: Vec<String> = (0..3u8)
            .map(|r| {
                format!(
                    "{:?}",
                    vd_terrain::height::fine_water_at(&body, &field, p.to_array(), r)
                )
            })
            .collect();
        println!("GROUND {:.3} WATER rungs 0–2: {}", g - sea_r, w.join(" | "));
    }
}
