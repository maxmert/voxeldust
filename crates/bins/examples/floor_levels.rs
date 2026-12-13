//! ★ THE FLOOR AT EACH LEVEL (the physics track's window session, 2026-12-13; bench only, it writes nothing): at a point
//! of the home planet's frame, the ground each level the planet's shard can hold answers along the point's direction —
//! so the gap between the floor a body stands on before its fine tile is held and the ground after it can be laid
//! against its cause.
//!
//! The levels, each through `vd_terrain::height::height_field_m` at the rung-0 cell the direction falls in (the cell
//! the shard's floor reads, `vd_bins::ground`):
//!
//! - `rows r0` — the artifact alone at rung 0: the 8 km rows and their octaves (today's last answer of the shard's floor);
//! - `rows r13` — the artifact alone at rung 13: the node's row;
//! - `far rN` — the 128 m tile's far copies (levels 2–5) read at their own rung N;
//! - `l1 r0` — the whole 128 m tile at rung 0;
//! - `l2 r0` — the 16 m tile over the 128 m tile at rung 0 (the ground the shard's floor reads once both are held).
//!
//! **Example.** The hull's berth of the first window session, 100 m over the stand that `window_stand` gave:
//! `VD_REALM_STORE=<the planet's realm store> cargo run --release -p vd-bins --example floor_levels --
//! -3509408.67,-5114549.51,-1337498.38` prints one line a level, each with its radius and its height over the 16 m
//! ground. `--berths` adds every berth the store holds (each built child's place, as its realm authored it).
//!
//! `--walker` adds, at each point, THE WALKER'S FLOOR as the planet's shard reads it (ruling PH23): the highest ground
//! under the human body's footprint (`vd_core::occupant::HUMAN_BODY`, 0.6 m wide) by the shard's own ground read (the
//! curve over the 4 × 4 cells, each cell the finest level held: `vd_bins::ground::ShardGround`), and the eye's radius the
//! walker rule stands over it (the body's reach). The footprint here COPIES the rule of `vd_sim::stub::stand` (five
//! points along, three across, the walker's frame from the radial up), which is private to the sim; a bench reading only.

use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::artifact::ZField;
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::{FineBook, FineField, FineZ};
use vd_terrain::fine::tile::{decode_water_levels, decode_water_range, input_word_of};
use vd_terrain::height::{height_field_m, rung0_cell_of};

fn parse3(s: &str) -> DVec3 {
    let v: Vec<f64> = s
        .split(',')
        .map(|v| v.trim().parse().expect("a number"))
        .collect();
    DVec3::new(v[0], v[1], v[2])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let scan = args.iter().position(|a| a == "--scan").map(|i| {
        args.get(i + 1)
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
    });
    let mut points: Vec<DVec3> = args
        .iter()
        .filter(|a| a.contains(','))
        .map(|a| parse3(a))
        .collect();
    let berths = args.iter().any(|a| a == "--berths");
    let walker = args.iter().any(|a| a == "--walker");
    assert!(
        !points.is_empty() || scan.is_some() || berths,
        "usage: floor_levels X,Y,Z [X,Y,Z ...] | --berths | --scan [tiles]"
    );
    let body = vd_terrain::home::home_planet();
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(0))
        .expect("the store opens")
        .expect("VD_REALM_STORE names a file");
    let head = vd_sim::stub::built_store::decode_artifact_head(
        &store
            .get(&vd_sim::stub::built_store::artifact_head_key())
            .expect("the store holds a world"),
    )
    .expect("the head decodes");
    let artifact = Arc::new(
        vd_bins::artifact_store::read_artifact(&store, head.world_tag, &lattice)
            .expect("the stored world reads")
            .expect("the stored world is whole"),
    );
    let sea = artifact.sea_m;
    let digest = artifact.digest();
    println!("the stored world: digest {digest:x?}, sea {sea} m");
    if berths {
        for (_, bytes) in store.scan(&vd_sim::stub::built_store::berth_prefix()) {
            let berth = vd_sim::stub::built_store::decode_berth(&bytes).expect("a berth decodes");
            let at = berth.offset_m;
            println!(
                "berth of {:?}: {},{},{} (radius {:.2} m)",
                berth.child,
                at.x,
                at.y,
                at.z,
                at.length()
            );
            points.push(at);
        }
    }
    let inner = Arc::clone(&artifact) as Arc<dyn ZField + Send + Sync>;
    let read = |level: FineLevel, form: FineForm, key: vd_terrain::fine::l1::TileKey| {
        read_fine_record(
            &store,
            &FineAt {
                form,
                input: input_word_of(level, digest),
                level: level.id(),
                face: key.face.index(),
                tx: key.tx as u32,
                ty: key.ty as u32,
            },
        )
        .expect("the record reads")
    };
    if let Some(max) = scan {
        scan_tiles(&store, &body, &artifact, &inner, max);
        scan_finer(&store, &body, &artifact, &inner, max);
    }
    if walker {
        for p in &points {
            walker_floor(&body, &lattice, sea, &artifact, &inner, &read, *p);
        }
    }
    for p in points {
        let d = p.normalize();
        let dir = d.to_array();
        let (face, i, j) = rung0_cell_of(&body, dir);
        let edge = CHUNK_EDGE as i32;
        let (x, y) = (i.div_euclid(edge), j.div_euclid(edge));
        // The three books over the chunk the direction falls in, each from the store alone.
        let mut whole = FineBook::new(FineLevel::L1, &body, &lattice, sea).expect("the 128 m book");
        let mut far = FineBook::new(FineLevel::L1, &body, &lattice, sea).expect("the far book");
        let mut finer = FineBook::new(FineLevel::L2, &body, &lattice, sea).expect("the 16 m book");
        let (mut n_whole, mut n_far, mut n_finer) = (0, 0, 0);
        for key in whole.tiles_of_chunk(face, 0, x, y) {
            if let Some(levels) = read(FineLevel::L1, FineForm::Finished, key)
                .and_then(|b| decode_water_levels(&b, FineLevel::L1))
                .map(|(_, l)| l)
            {
                n_whole += usize::from(whole.insert_water_from(key, 0, levels));
            }
            if let Some((_, lo, levels)) = read(FineLevel::L1, FineForm::Far, key)
                .and_then(|b| decode_water_range(&b, FineLevel::L1))
            {
                n_far += usize::from(far.insert_water_from(key, lo, levels));
            }
        }
        for key in finer.tiles_of_chunk(face, 0, x, y) {
            if let Some(levels) = read(FineLevel::L2, FineForm::Finished, key)
                .and_then(|b| decode_water_levels(&b, FineLevel::L2))
                .map(|(_, l)| l)
            {
                n_finer += usize::from(finer.insert_water_from(key, 0, levels));
            }
        }
        let field = |book: &FineBook, finer: Option<&FineBook>| FineField {
            inner: Arc::clone(&inner),
            book: Arc::new(book.clone()),
            finer: finer.map(|f| Arc::new(f.clone())),
        };
        let l2 = height_field_m(&body, &field(&whole, Some(&finer)), dir, 0);
        let over = |r: Option<f64>| match (r, l2) {
            (Some(r), Some(g)) => format!("{r:.2} m, {:+.2} m over the 16 m ground", r - g),
            (Some(r), None) => format!("{r:.2} m"),
            (None, _) => "nothing held".to_owned(),
        };
        println!(
            "point {p:?}: radius {:.2} m; held: 128 m whole {n_whole}, far {n_far}, 16 m {n_finer}",
            p.length()
        );
        println!(
            "  rows r0   {}",
            over(height_field_m(&body, &*artifact, dir, 0))
        );
        println!(
            "  rows r13  {}",
            over(height_field_m(&body, &*artifact, dir, 13))
        );
        let far_field = field(&far, None);
        for k in 2..=FineLevel::L1.mean_levels() {
            let rung = FineLevel::L1.rung() + k as u8;
            println!(
                "  far r{rung:<3} {}",
                over(height_field_m(&body, &far_field, dir, rung))
            );
        }
        println!(
            "  l1 r0     {}",
            over(height_field_m(&body, &field(&whole, None), dir, 0))
        );
        println!("  l2 r0     {}", over(l2));
    }
}

/// ★ THE WALKER'S FLOOR AT `p` (ruling PH23): the highest ground under the human body's footprint by the shard's own read,
/// whether every cell of it is the final ground, and the eye's radius over it.
fn walker_floor(
    body: &vd_terrain::BodyDefinition,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    sea: i16,
    artifact: &Arc<vd_terrain::artifact::Artifact>,
    inner: &Arc<dyn ZField + Send + Sync>,
    read: &dyn Fn(FineLevel, FineForm, vd_terrain::fine::l1::TileKey) -> Option<Vec<u8>>,
    p: DVec3,
) {
    const ALONG: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
    const ACROSS: [f64; 3] = [-1.0, 0.0, 1.0];
    let human = vd_core::occupant::HUMAN_BODY;
    let half = human.half_width_m;
    let up = p.normalize();
    let facing = vd_core::kinematics::frame_from_up(up);
    let (ax, az) = (facing * DVec3::X, facing * DVec3::Z);
    let feet: Vec<DVec3> = ALONG
        .iter()
        .flat_map(|a| {
            ACROSS
                .iter()
                .map(move |b| (p + ax * (b * half) + az * (a * half)).normalize())
        })
        .collect();
    let n0 = body.ladder().cells_per_edge(0);
    // The books over every chunk a cell of the reads falls in, from the store alone.
    let mut whole = FineBook::new(FineLevel::L1, body, lattice, sea).expect("the 128 m book");
    let mut finer = FineBook::new(FineLevel::L2, body, lattice, sea).expect("the 16 m book");
    let edge = CHUNK_EDGE as i32;
    let chunks: std::collections::BTreeSet<(u8, i32, i32)> = feet
        .iter()
        .flat_map(|d| vd_seed::bend::cell_stencil(d.to_array(), n0).dirs)
        .map(|d| {
            let (face, i, j) = rung0_cell_of(body, d);
            (face.index(), i.div_euclid(edge), j.div_euclid(edge))
        })
        .collect();
    for (face, x, y) in chunks {
        let face = vd_seed::bend::Face::from_index(face).expect("a face");
        for key in whole.tiles_of_chunk(face, 0, x, y) {
            if let Some(levels) = read(FineLevel::L1, FineForm::Finished, key)
                .and_then(|b| decode_water_levels(&b, FineLevel::L1))
                .map(|(_, l)| l)
            {
                whole.insert_water_from(key, 0, levels);
            }
        }
        for key in finer.tiles_of_chunk(face, 0, x, y) {
            if let Some(levels) = read(FineLevel::L2, FineForm::Finished, key)
                .and_then(|b| decode_water_levels(&b, FineLevel::L2))
                .map(|(_, l)| l)
            {
                finer.insert_water_from(key, 0, levels);
            }
        }
    }
    let (whole, finer) = (Arc::new(whole), Arc::new(finer));
    // The shard's cell: the 16 m tile where held, else the 128 m tile, else the rows (`ShardGround::cell_m`).
    let mut cell = |d: [f64; 3]| -> Option<f64> {
        for f in [Some(Arc::clone(&finer)), None] {
            let field = FineField {
                inner: Arc::clone(inner),
                book: Arc::clone(&whole),
                finer: f,
            };
            if let Some(r) = height_field_m(body, &field, d, 0) {
                return Some(r);
            }
        }
        height_field_m(body, &**artifact, d, 0)
    };
    let mut highest = f64::NEG_INFINITY;
    let mut at_highest = 0.0;
    let mut stair = f64::NEG_INFINITY;
    let mut centre = None;
    let mut fin = true;
    for d in &feet {
        let r =
            vd_seed::bend::between_cells(d.to_array(), n0, &mut cell).expect("the ground answers");
        if (*d - up).length() < 1e-15 {
            centre = Some((r, cell(d.to_array()).expect("the cell answers")));
        }
        if r > highest {
            highest = r;
            at_highest = (*d * p.length() - p).length();
        }
        // The cell's own height (one height a cell): the read the client's `surface_m` makes.
        stair = stair.max(cell(d.to_array()).expect("the cell answers"));
        fin &= vd_seed::bend::cell_stencil(d.to_array(), n0)
            .dirs
            .iter()
            .all(|c| {
                let (face, i, j) = rung0_cell_of(body, *c);
                matches!(finer.z(face, 0, 0, i, j), FineZ::Held(_))
            });
    }
    let (centre, centre_cell) = centre.expect("the footprint holds its centre");
    println!(
        "walker at {p:?} (radius {:.4} m): the ground under its centre {centre:.4} m; the highest under its footprint \
         {highest:.4} m ({:+.4} m over the centre, {at_highest:.3} m from it); final {fin}; the eye by the walker rule \
         {:.4} m ({:+.4} m from the point's radius); one height a cell: the cell under the centre {centre_cell:.4} m, \
         the highest cell under the footprint {stair:.4} m",
        p.length(),
        highest - centre,
        highest + human.reach_m,
        highest + human.reach_m - p.length()
    );
}

/// ★ THE SCAN: every whole 128 m tile the store holds (up to `max`), each read alone with its far copies, and at an 8 × 8
/// grid of its interior points (a margin wide enough that the coarsest far stencil read here stays inside the tile) the
/// far copies' finest level (rung 9) against the whole tile at rung 0 — the jump a body standing on the far copy takes
/// when the whole tile joins. The rows with their octaves beside it, for scale.
fn scan_tiles(
    store: &dyn vd_sim::io::Store,
    body: &vd_terrain::BodyDefinition,
    artifact: &vd_terrain::artifact::Artifact,
    inner: &Arc<dyn ZField + Send + Sync>,
    max: usize,
) {
    use vd_sim::stub::built_store::fine_word_range;
    let lattice = body.macro_lattice().expect("a lattice");
    let sea = artifact.sea_m;
    let digest = artifact.digest();
    let word = input_word_of(FineLevel::L1, digest);
    let (from, to) = fine_word_range(FineForm::Finished, word);
    let mut keys = std::collections::BTreeSet::new();
    let mut start = from;
    loop {
        let rows = store.range(&start, &to, 200_000);
        for (k, _) in &rows {
            if k.len() >= 19 && k[9] == FineLevel::L1.id() {
                let tx = u32::from_be_bytes([k[11], k[12], k[13], k[14]]) as i32;
                let ty = u32::from_be_bytes([k[15], k[16], k[17], k[18]]) as i32;
                keys.insert((k[10], tx, ty));
            }
        }
        let Some(last) = rows.last() else { break };
        let mut next = last.0.clone();
        next.push(0);
        start = next;
        if rows.len() < 200_000 {
            break;
        }
    }
    println!("scan: {} whole 128 m tiles in the store", keys.len());
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let per7 = i64::from(
        body.ladder().cells_per_edge(0) / body.ladder().cells_per_edge(FineLevel::L1.rung()),
    );
    let far_rung = FineLevel::L1.rung() + 2;
    let (mut far_d, mut rows_d) = (Vec::new(), Vec::new());
    let mut worst = (0.0_f64, (0u8, 0i32, 0i32));
    let mut tiles = 0usize;
    for &(face_ix, tx, ty) in keys.iter().take(max) {
        let face = vd_seed::bend::Face::from_index(face_ix).expect("a face");
        let key = vd_terrain::fine::l1::TileKey { face, tx, ty };
        let at = |form| FineAt {
            form,
            input: word,
            level: FineLevel::L1.id(),
            face: face_ix,
            tx: tx as u32,
            ty: ty as u32,
        };
        let mut whole = FineBook::new(FineLevel::L1, body, &lattice, sea).expect("a book");
        let mut far = FineBook::new(FineLevel::L1, body, &lattice, sea).expect("a book");
        let Some(levels) = read_fine_record(store, &at(FineForm::Finished))
            .ok()
            .flatten()
            .and_then(|b| decode_water_levels(&b, FineLevel::L1))
            .map(|(_, l)| l)
        else {
            continue;
        };
        if !whole.insert_water_from(key, 0, levels) {
            continue;
        }
        let Some((_, lo, flevels)) = read_fine_record(store, &at(FineForm::Far))
            .ok()
            .flatten()
            .and_then(|b| decode_water_range(&b, FineLevel::L1))
        else {
            continue;
        };
        if !far.insert_water_from(key, lo, flevels) {
            continue;
        }
        tiles += 1;
        let side = whole.side() as i64;
        let margin = 3_i64 << 2;
        if side <= 2 * margin + 8 {
            continue;
        }
        let whole_f = FineField {
            inner: Arc::clone(inner),
            book: Arc::new(whole),
            finer: None,
        };
        let far_f = FineField {
            inner: Arc::clone(inner),
            book: Arc::new(far),
            finer: None,
        };
        for a in 0..8_i64 {
            for b in 0..8_i64 {
                let c7 =
                    |t: i32, u: i64| i64::from(t) * side + margin + (side - 2 * margin - 1) * u / 7;
                let (i, j) = (c7(tx, a) * per7 + per7 / 2, c7(ty, b) * per7 + per7 / 2);
                let dir = vd_seed::bend::direction(
                    face,
                    (i as f64 + 0.5) / n0 * 2.0 - 1.0,
                    (j as f64 + 0.5) / n0 * 2.0 - 1.0,
                );
                let (Some(l1), Some(r9)) = (
                    height_field_m(body, &whole_f, dir, 0),
                    height_field_m(body, &far_f, dir, far_rung),
                ) else {
                    continue;
                };
                let d = r9 - l1;
                if d.abs() > worst.0.abs() {
                    worst = (d, (face_ix, tx, ty));
                }
                far_d.push(d);
                if let Some(r0) = height_field_m(body, &**inner, dir, 0) {
                    rows_d.push(r0 - l1);
                }
            }
        }
    }
    let stats = |name: &str, v: &mut Vec<f64>| {
        if v.is_empty() {
            println!("scan: {name}: no samples");
            return;
        }
        let mut a: Vec<f64> = v.iter().map(|x| x.abs()).collect();
        a.sort_by(f64::total_cmp);
        let q = |p: f64| a[((a.len() - 1) as f64 * p).round() as usize];
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        println!(
            "scan: {name}: {} samples, |d| median {:.2} m, p90 {:.2} m, p99 {:.2} m, p99.9 {:.2} m, max {:.2} m; mean signed {:+.2} m",
            v.len(),
            q(0.5),
            q(0.9),
            q(0.99),
            q(0.999),
            a[a.len() - 1],
            mean
        );
    };
    println!("scan: {tiles} tiles read whole with their far copies");
    stats("far r9 - whole 128 m", &mut far_d);
    stats("rows r0 - whole 128 m", &mut rows_d);
    println!(
        "scan: the worst far gap {:+.2} m at tile {:?}",
        worst.0, worst.1
    );
}

/// ★ THE SECOND SCAN: every whole 16 m tile the store holds (up to `max`), each with the whole 128 m tile under it, at
/// an 8 × 8 grid of its interior points: the 16 m ground against the 128 m ground — the step a body standing on the
/// whole 128 m tile takes when the 16 m tile joins.
fn scan_finer(
    store: &dyn vd_sim::io::Store,
    body: &vd_terrain::BodyDefinition,
    artifact: &vd_terrain::artifact::Artifact,
    inner: &Arc<dyn ZField + Send + Sync>,
    max: usize,
) {
    use vd_sim::stub::built_store::fine_word_range;
    let lattice = body.macro_lattice().expect("a lattice");
    let sea = artifact.sea_m;
    let digest = artifact.digest();
    let (w1, w2) = (
        input_word_of(FineLevel::L1, digest),
        input_word_of(FineLevel::L2, digest),
    );
    let (from, to) = fine_word_range(FineForm::Finished, w2);
    let mut keys = std::collections::BTreeSet::new();
    let mut start = from;
    loop {
        let rows = store.range(&start, &to, 200_000);
        for (k, _) in &rows {
            if k.len() >= 19 && k[9] == FineLevel::L2.id() {
                let tx = u32::from_be_bytes([k[11], k[12], k[13], k[14]]) as i32;
                let ty = u32::from_be_bytes([k[15], k[16], k[17], k[18]]) as i32;
                keys.insert((k[10], tx, ty));
            }
        }
        let Some(last) = rows.last() else { break };
        let mut next = last.0.clone();
        next.push(0);
        start = next;
        if rows.len() < 200_000 {
            break;
        }
    }
    println!("scan 16 m: {} whole 16 m tiles in the store", keys.len());
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let side1 = FineBook::new(FineLevel::L1, body, &lattice, sea)
        .expect("a book")
        .side() as i64;
    let side2 = FineBook::new(FineLevel::L2, body, &lattice, sea)
        .expect("a book")
        .side() as i64;
    let (c1, c2) = (side1 << FineLevel::L1.rung(), side2 << FineLevel::L2.rung());
    let read = |level: FineLevel, word: u64, face_ix: u8, tx: i32, ty: i32| {
        read_fine_record(
            store,
            &FineAt {
                form: FineForm::Finished,
                input: word,
                level: level.id(),
                face: face_ix,
                tx: tx as u32,
                ty: ty as u32,
            },
        )
        .ok()
        .flatten()
        .and_then(|b| decode_water_levels(&b, level))
        .map(|(_, l)| l)
    };
    let mut diffs = Vec::new();
    let mut tiles = 0usize;
    for &(face_ix, tx, ty) in keys.iter().take(max) {
        let face = vd_seed::bend::Face::from_index(face_ix).expect("a face");
        let (ux, uy) = (
            (i64::from(tx) * c2).div_euclid(c1) as i32,
            (i64::from(ty) * c2).div_euclid(c1) as i32,
        );
        let (Some(l2), Some(l1)) = (
            read(FineLevel::L2, w2, face_ix, tx, ty),
            read(FineLevel::L1, w1, face_ix, ux, uy),
        ) else {
            continue;
        };
        let mut b1 = FineBook::new(FineLevel::L1, body, &lattice, sea).expect("a book");
        let mut b2 = FineBook::new(FineLevel::L2, body, &lattice, sea).expect("a book");
        if !b1.insert_water_from(
            vd_terrain::fine::l1::TileKey {
                face,
                tx: ux,
                ty: uy,
            },
            0,
            l1,
        ) || !b2.insert_water_from(vd_terrain::fine::l1::TileKey { face, tx, ty }, 0, l2)
        {
            continue;
        }
        tiles += 1;
        let (b1, b2) = (Arc::new(b1), Arc::new(b2));
        let coarse = FineField {
            inner: Arc::clone(inner),
            book: Arc::clone(&b1),
            finer: None,
        };
        let fine = FineField {
            inner: Arc::clone(inner),
            book: b1,
            finer: Some(b2),
        };
        let margin = 3_i64 << FineLevel::L2.rung();
        for a in 0..8_i64 {
            for b in 0..8_i64 {
                let at =
                    |t: i32, u: i64| i64::from(t) * c2 + margin + (c2 - 2 * margin - 1) * u / 7;
                let (i, j) = (at(tx, a), at(ty, b));
                let dir = vd_seed::bend::direction(
                    face,
                    (i as f64 + 0.5) / n0 * 2.0 - 1.0,
                    (j as f64 + 0.5) / n0 * 2.0 - 1.0,
                );
                if let (Some(f), Some(c)) = (
                    height_field_m(body, &fine, dir, 0),
                    height_field_m(body, &coarse, dir, 0),
                ) {
                    diffs.push(f - c);
                }
            }
        }
    }
    println!("scan 16 m: {tiles} tiles read with the 128 m tile under them");
    let mut a: Vec<f64> = diffs.iter().map(|x| x.abs()).collect();
    if a.is_empty() {
        println!("scan 16 m: no samples");
        return;
    }
    a.sort_by(f64::total_cmp);
    let q = |p: f64| a[((a.len() - 1) as f64 * p).round() as usize];
    println!(
        "scan 16 m: 16 m - 128 m: {} samples, |d| median {:.2} m, p90 {:.2} m, p99 {:.2} m, p99.9 {:.2} m, max {:.2} m",
        a.len(),
        q(0.5),
        q(0.9),
        q(0.99),
        q(0.999),
        a[a.len() - 1]
    );
}
