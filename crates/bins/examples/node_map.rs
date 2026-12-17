//! ★ A FACE'S NODES AS PICTURES (2026-12-14, the far rungs' straight lines): for each named face of the home planet, every node's
//! row read back from the stored world (cluster down) and the canopy law at its own row — written as PPM pictures, one pixel a
//! node, the face's first axis across: the rain class, the aridity byte, the height over the sea, and the plants (the trees'
//! canopy green, the shrubs' red, where the shrubs outweigh the trees bright red; none black). A straight line in a field's
//! picture is the field's own, before any drawing.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example node_map -- <out dir> <face index>…`

use std::io::Write as _;
use std::sync::Arc;

use vd_seed::bend::Face;
use vd_terrain::substance::Rows as _;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn write_ppm(path: &std::path::Path, n: usize, px: &[[u8; 3]]) {
    let mut f = std::fs::File::create(path).expect("the picture");
    write!(f, "P6\n{n} {n}\n255\n").expect("the head");
    let bytes: Vec<u8> = px.iter().flatten().copied().collect();
    f.write_all(&bytes).expect("the pixels");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = std::path::PathBuf::from(args.first().expect("an out dir"));
    std::fs::create_dir_all(&out).expect("the out dir");
    let faces: Vec<Face> = args[1..]
        .iter()
        .map(|f| Face::from_index(f.parse().expect("a face index")).expect("a face"))
        .collect();
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("the charter");
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, vd_core::pose::RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the rows agree")
        .expect("an artifact");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record");
    let sub = vd_terrain::substance::SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..vd_terrain::substance::SubstanceWords::of(&solve_words)
    };
    let laws = Arc::new(
        vd_terrain::plants::field::FieldLaws::new(&body, &record, (&solve_words, &sub), artifact.sea_m)
            .expect("the laws"),
    );
    let n = lattice.edge as usize;
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let sea = f64::from(artifact.sea_m);
    for face in faces {
        let t0 = std::time::Instant::now();
        // Each pixel: rain, aridity, height, plants.
        let rows: Vec<Vec<[[u8; 3]; 4]>> = std::thread::scope(|s| {
            let per = n.div_ceil(threads);
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let (laws, lattice, artifact) = (&laws, &lattice, &artifact);
                    s.spawn(move || {
                        let mut field = vd_terrain::plants::field::LawField::new(
                            Arc::clone(laws),
                            (lattice, artifact),
                            sub,
                            artifact.sea_m,
                        );
                        let mut out = Vec::new();
                        for j in (t * per)..((t + 1) * per).min(n) {
                            let mut line = Vec::with_capacity(n);
                            for i in 0..n {
                                let node = lattice.index(face, i as i32, j as i32);
                                let Some(row) = artifact.row(node) else {
                                    line.push([[0u8; 3]; 4]);
                                    continue;
                                };
                                let water = vd_terrain::substance::is_sea(row) || vd_terrain::substance::is_lake(row);
                                let grey = |v: u8| [v, v, v];
                                let z = f64::from(row.z_m) - sea;
                                let zb = ((z / 6000.0).clamp(-1.0, 1.0) * 127.0 + 128.0) as u8;
                                let plants = if water {
                                    [0, 0, 60]
                                } else {
                                    let ground = (z, 1.0, None, 1.0);
                                    let trees = field.parts_on(ground, &[(1.0, node)]).map_or(0.0, |p| p.0);
                                    let shrubs = field.shrub_on(ground, &[(1.0, node)]).map_or(0.0, |s| s.0);
                                    if shrubs > trees {
                                        [255, (80.0 * trees) as u8, 0]
                                    } else {
                                        [(200.0 * shrubs) as u8, (255.0 * trees) as u8, 0]
                                    }
                                };
                                line.push([grey(row.rain), grey(row.aridity), grey(zb), plants]);
                            }
                            out.push(line);
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a band")).collect()
        });
        for (k, name) in ["rain", "aridity", "height", "plants"].iter().enumerate() {
            let px: Vec<[u8; 3]> = rows.iter().flat_map(|l| l.iter().map(|p| p[k])).collect();
            write_ppm(&out.join(format!("face{}_{name}.ppm", face.index())), n, &px);
        }
        println!("face {face:?}: {n}² nodes in {:.1} s", t0.elapsed().as_secs_f64());
    }
}
