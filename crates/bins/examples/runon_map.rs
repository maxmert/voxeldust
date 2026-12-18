//! ★ WHERE THE 128 m TILES LACK THEIR RUN-ON FOLD (2026-12-14, the far rungs' straight lines): every stored 128 m tile of the home
//! planet's world read back (cluster down) and drawn on its face as one pixel — its record carrying the run-on fold (B377) green, a
//! record that owes it red, no tile black — PPM pictures a face, the face's first axis across, and the count.
//!
//! `VD_REALM_STORE=<home planet store> cargo run --release -p vd-bins --example runon_map -- <out dir>`

use std::collections::BTreeSet;
use std::io::Write as _;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{input_word_of, owes_runon_fold};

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
    let out = std::path::PathBuf::from(std::env::args().nth(1).expect("an out dir"));
    std::fs::create_dir_all(&out).expect("the out dir");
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
    let finished = stored(&store, FineForm::Finished, input, level);
    let far = stored(&store, FineForm::Far, input, level);
    let per = (lattice.edge >> FineLevel::L1.tile_nodes_shift()) as usize;
    let mut px = vec![[0u8; 3]; 6 * per * per];
    let (mut folded, mut owing) = (0usize, 0usize);
    // [in the advance's set][holding land]
    let mut owing_kinds = [[0usize; 2]; 2];
    for (key, form) in finished
        .iter()
        .map(|k| (*k, FineForm::Finished))
        .chain(far.iter().filter(|k| !finished.contains(k)).map(|k| (*k, FineForm::Far)))
    {
        let at = FineAt {
            form,
            input,
            level,
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let Some(bytes) = read_fine_record(&store, &at).ok().flatten() else {
            continue;
        };
        let owes = owes_runon_fold(&bytes);
        if owes {
            // The tile's nodes: in the advance's set (a node over the sea or under it by less than 200 m), and over the sea.
            let shift = FineLevel::L1.tile_nodes_shift();
            let (mut shallow, mut land) = (false, false);
            for j in 0..(1i32 << shift) {
                for i in 0..(1i32 << shift) {
                    let node = lattice.index(key.face, (key.tx << shift) + i, (key.ty << shift) + j);
                    if let Some(row) = vd_terrain::substance::Rows::row(&artifact, node) {
                        shallow |= i32::from(row.z_m) > i32::from(artifact.sea_m) - 200;
                        land |= row.z_m > artifact.sea_m;
                    }
                }
            }
            owing_kinds[usize::from(shallow)][usize::from(land)] += 1;
        }
        let i = (usize::from(key.face.index()) * per + key.ty as usize) * per + key.tx as usize;
        px[i] = if owes { [255, 40, 40] } else { [40, 200, 40] };
        if owes {
            owing += 1;
        } else {
            folded += 1;
        }
    }
    for face in Face::ALL {
        let f = usize::from(face.index());
        let mut file = std::fs::File::create(out.join(format!("runon_face{f}.ppm"))).expect("the picture");
        write!(file, "P6\n{per} {per}\n255\n").expect("the head");
        let bytes: Vec<u8> = px[f * per * per..(f + 1) * per * per].iter().flatten().copied().collect();
        file.write_all(&bytes).expect("the pixels");
    }
    println!("{folded} tiles carry the run-on fold, {owing} owe it");
    println!(
        "  owing: {} in the advance's set with land, {} in it without land, {} outside it with land, {} outside it without",
        owing_kinds[1][1], owing_kinds[1][0], owing_kinds[0][1], owing_kinds[0][0]
    );
    // The tiles owing it by their least distance from a direction (`VD_MAP_DIR=x,y,z`): how many lie under a view.
    if let Ok(d) = std::env::var("VD_MAP_DIR") {
        let v: Vec<f64> = d.split(',').map(|x| x.trim().parse().expect("a number")).collect();
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dir = [v[0] / len, v[1] / len, v[2] / len];
        let r = body.radius_m();
        let mut by_band = [[0usize; 2]; 8];
        for (f, face) in Face::ALL.iter().enumerate() {
            for ty in 0..per {
                for tx in 0..per {
                    let c = px[(f * per + ty) * per + tx];
                    if c == [0, 0, 0] {
                        continue;
                    }
                    let least = vd_terrain::artifact::tile_least_m(
                        &lattice,
                        (face.index(), tx as u32, ty as u32),
                        1 << FineLevel::L1.tile_nodes_shift(),
                        dir,
                    ) * r;
                    let band = ((least / 1_000_000.0) as usize).min(7);
                    by_band[band][usize::from(c[0] == 255)] += 1;
                }
            }
        }
        for (b, [ok, owe]) in by_band.iter().enumerate() {
            println!("  {b}–{} Mm from the direction: {ok} folded, {owe} owing", b + 1);
        }
    }
}
