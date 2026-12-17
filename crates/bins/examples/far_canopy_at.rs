//! ★ THE STORED FAR CANOPY OVER A FACE'S WINDOW (2026-12-15, the 3 000 km view's straight line on the face 3/5 edge): the far
//! canopy the far ground's record carries (`examples/far_ground.rs`, ruling B398 step 4), read back from the store (cluster down)
//! and printed one character a first-level cell over a window of one face's nodes — `#` a cell holding answered samples, `n` one
//! holding nodes only, `.` none, ` ` off the face — so a hole in the record shows before any drawing.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_canopy_at -- <face> <i0> <j0> <i1> <j1>`

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::far_lakes_key;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::input_word_of;
use vd_terrain::plants::far_canopy::{FIRST_LEVEL, HELD, NODES};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<i64> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let face = Face::from_index(u8::try_from(args[0]).expect("a face")).expect("a face");
    let (i0, j0, i1, j1) = (args[1], args[2], args[3], args[4]);
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    let bytes = store.get(&far_lakes_key(input)).expect("the far ground's record");
    let (_, _, canopy) =
        vd_terrain::fine::far::decode_far_ground_all(&bytes, lattice.edge).expect("the record reads");
    let canopy = canopy.expect("the record carries a far canopy");
    let side = 1i64 << FIRST_LEVEL;
    let (mut held, mut nodes, mut none) = (0, 0, 0);
    for cj in j0.div_euclid(side)..=j1.div_euclid(side) {
        let mut line = String::new();
        for ci in i0.div_euclid(side)..=i1.div_euclid(side) {
            let c = canopy.cell_at(&lattice, FIRST_LEVEL, face, ci, cj);
            line.push(match c {
                Some(c) if c[HELD] > 0 => {
                    held += 1;
                    '#'
                }
                Some(c) if c[NODES] > 0 => {
                    nodes += 1;
                    'n'
                }
                Some(_) => {
                    none += 1;
                    '.'
                }
                None => ' ',
            });
        }
        println!("{cj:4} {line}");
    }
    println!("{face:?} nodes [{i0}, {i1}] × [{j0}, {j1}], cells of {side} nodes: {held} held, {nodes} nodes only, {none} none");
}
