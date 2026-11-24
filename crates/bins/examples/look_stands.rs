//! ★ THE LOOK STANDS (Step 3, ruling B273): where each kind of ground Step 3 draws stands widest on the stored world, read off
//! the planet's own far shares (`vd_terrain::far_shares::fold_artifact`, the shard's fold: each 4 × 4-node cell's mean plant
//! life forms and cover kinds by the node laws) — the conifer forest, the broad-leaved forest, the grass, the scrub, the
//! tundra, the desert's shrubs and the lying snow. Each class's pick is the all-land cell whose share of it is the largest,
//! at least `SEPARATION_M` from every earlier pick (by the chord), its central node's direction and row height printed for
//! the renders' poses. One rule for every class; the mountains' stands are `belt_stands`' crags.
//!
//! `VD_REALM_STORE=<the home planet's store, the cluster down> cargo run --release -p vd-bins --example look_stands -- [PER_CLASS]`
//!
//! **Example.** The moved world prints `LOOK conifer 231 …`: a cell whose land nodes' plants are conifer forest on 231 of 255
//! of their ground, its centre's direction and height — the stand where the needle litter and the feather moss are judged.

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::far_shares::{COVER, LAND, PLANTS, cells_per_edge, fold_artifact};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::{LifeForm, Material, ROCK_MATERIALS, SubstanceWords};

/// The least chord between two picks, metres.
const SEPARATION_M: u32 = 500_000;
/// A cell counts as land when its land share is at least this, in 255ths.
const ALL_LAND: u8 = 250;

fn dir_of(lattice: &MacroLattice, node: u32) -> [f64; 3] {
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let d = lattice.direction(node).map(|g| g.raw() as f64 / unit);
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    d.map(|x| x / l)
}

fn main() {
    let per_class: usize = std::env::args()
        .nth(1)
        .map_or(1, |v| v.parse().expect("PER_CLASS"));
    let universe = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe).expect("the home planet");
    let charter = vd_bins::home_body_charter(universe).expect("its charter");
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let head = vd_sim::stub::built_store::decode_artifact_head(
        &vd_sim::io::Store::get(&store, &vd_sim::stub::built_store::artifact_head_key())
            .expect("the store holds a world"),
    )
    .expect("the head decodes");
    let artifact = vd_bins::artifact_store::read_artifact(&store, head.world_tag, &lattice)
        .expect("the stored world reads")
        .expect("the stored world is whole");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest());
    let words = SubstanceWords::of(&vd_bins::solve_words_of(&charter));
    let laws = Some(vd_terrain::structure::OutcropLaws::of(&body));
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let fold = fold_artifact(
        &artifact,
        &lattice,
        words,
        record.as_ref(),
        laws.as_ref(),
        threads,
    );
    let k = fold.first();
    let n = cells_per_edge(fold.edge, k);
    let side = 1i32 << k;
    let classes: [(&str, usize); 7] = [
        ("conifer", PLANTS + LifeForm::Conifer as usize),
        ("broadleaf", PLANTS + LifeForm::Broadleaf as usize),
        ("grass", PLANTS + LifeForm::Grass as usize),
        ("scrub", PLANTS + LifeForm::Scrub as usize),
        ("tundra", PLANTS + LifeForm::Tundra as usize),
        ("desert", PLANTS + LifeForm::Desert as usize),
        (
            "snow",
            COVER + Material::Snow.index() - ROCK_MATERIALS,
        ),
    ];
    let mut picked: Vec<u32> = Vec::new();
    for (name, plane) in classes {
        // Every all-land cell's share of the class, the largest first.
        let mut cells: Vec<(u8, u32)> = Vec::new();
        for f in Face::ALL {
            for j in 0..n {
                for i in 0..n {
                    let Some(c) = fold.cell(k, f, i, j) else {
                        continue;
                    };
                    if c[LAND] < ALL_LAND || c[plane] == 0 {
                        continue;
                    }
                    let centre = lattice.index(
                        f,
                        (i as i32) * side + side / 2,
                        (j as i32) * side + side / 2,
                    );
                    cells.push((c[plane], centre));
                }
            }
        }
        cells.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut got = 0;
        for (share, node) in cells {
            if picked
                .iter()
                .any(|&p| lattice.chord_m(p, node) < SEPARATION_M)
            {
                continue;
            }
            picked.push(node);
            let (face, i, j) = lattice.split(node);
            let d = dir_of(&lattice, node);
            let z = artifact.rows[node as usize].z_m;
            println!(
                "LOOK {name} {share} {} {i} {j} {node} {z} {:.9} {:.9} {:.9}",
                face.index(),
                d[0],
                d[1],
                d[2]
            );
            got += 1;
            if got == per_class {
                break;
            }
        }
        if got == 0 {
            println!("LOOK {name} none: no all-land cell holds it");
        }
    }
}
