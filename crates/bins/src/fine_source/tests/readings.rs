//! The provider's readings: what a tick costs, what a stored record costs, what a floor costs a body, and one real
//! tile's digest. None of them is a gate; each prints what it read.

use super::*;
use vd_core::glam::DVec3;
use vd_sim::stub::stand::Ground as _;
use vd_wire::session_flow::ArtifactView;

/// `n` directions spread evenly over the globe (the golden angle's spiral).
fn spread(n: usize) -> Vec<[f64; 3]> {
    let turn = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = turn * i as f64;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

/// The middle one of some timings, microseconds.
fn median_us(mut took: Vec<std::time::Duration>) -> f64 {
    took.sort_unstable();
    took[took.len() / 2].as_secs_f64() * 1e6
}

/// The middle one and the longest one of some timings, microseconds.
fn spread_us(took: Vec<std::time::Duration>) -> String {
    let longest = took.iter().max().map_or(0.0, |t| t.as_secs_f64() * 1e6);
    format!("{:.1} us (the longest {longest:.1})", median_us(took))
}

/// ★ G-FINE-TICK, the reading: what the provider costs a tick beside players who stand still, each in a place of their
/// own on the home planet's lattice. QUIET: what they read lacks, but the realm may solve nothing, so each question was
/// answered once and nothing is new. BUSY: eight threads solve and none of them is done, and the ship's window and the
/// walkers' ground lack at every tick. (Before F8-15d, RUN, quiet: 0.92 ms for one player, 20.6 ms for ten and 363 ms
/// for a hundred.) And what a new view costs once: its names, and its places' lists.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_one_tick_of_the_ground_provider() {
    let world = World::new(home_planet(), &[]);
    let start = std::time::Instant::now();
    let armed = provider(&world, true);
    println!(
        "the provider is built, with the plants' laws: {:.2?}",
        start.elapsed()
    );
    let start = std::time::Instant::now();
    let lakes = lake_tiles(&armed.ctx, &[]).len();
    let by_lakes = start.elapsed();
    let ahead = ahead_tiles(&armed.ctx, HERE).0.len();
    let by_ahead = start.elapsed() - by_lakes;
    println!(
        "the walks: {lakes} tiles of lakes {by_lakes:.2?}, {ahead} tiles of the advance {by_ahead:.2?}"
    );
    // The first ticks of a shard's life: the tiles of the far lakes, and the order in which the realm solves its ground
    // ahead: each is one walk over every node of the planet.
    let mut first = provider(&world, false);
    (first.threads, first.advances) = (8, true);
    let (jobs, _given) = crossbeam_channel::unbounded();
    let (_made, answers) = crossbeam_channel::unbounded();
    first.lock().pool = Pool::Threads { jobs, answers };
    let mut store = LateStore::default();
    for tick in 1..=3 {
        let asked = GroundWork {
            ground: &[],
            plants: &[],
            finest: &|_| None,
            viewed: false,
            anchor: Some(name_of((FineLevel::L1, HERE))),
            steps: true,
        };
        let start = std::time::Instant::now();
        first.tick(Some(&mut store), &asked);
        println!("tick {tick} of a shard's life: {:.2?}", start.elapsed());
    }
    for players in [1usize, 10, 100, 1_000] {
        // A provider with no thread solves on the tick: its solves are held, so that this reads the tick alone.
        let mut quiet = provider(&world, false);
        quiet.threads = 8;
        quiet.solves_held = true;
        // And one whose threads are never done.
        let mut busy = provider(&world, false);
        busy.threads = 8;
        let (jobs, _given) = crossbeam_channel::unbounded();
        let (_made, answers) = crossbeam_channel::unbounded();
        busy.lock().pool = Pool::Threads { jobs, answers };
        let ground = |dir: [f64; 3]| {
            let ground = vd_terrain::height::height_field_m(&world.body, &*world.artifact, dir, 0);
            ground.expect("the field reads everywhere") + 2.0
        };
        let views: Vec<ArtifactView> = spread(players)
            .into_iter()
            .map(|dir| ArtifactView {
                dir,
                radial_m: ground(dir),
            })
            .collect();
        let start = std::time::Instant::now();
        let places: Vec<_> = views.iter().map(|view| quiet.places(view)).collect();
        let naming = start.elapsed();
        let ids: BTreeSet<PlaceId> = places
            .iter()
            .flat_map(|p| p.ground.iter().map(|(id, _)| *id))
            .collect();
        let start = std::time::Instant::now();
        let lists: Vec<Place> = ids.iter().map(|id| quiet.place(*id)).collect();
        let listing = start.elapsed();
        let tiles: usize = lists.iter().map(|place| place.tiles.len()).sum();
        let steps: Vec<[f64; 3]> = views
            .iter()
            .map(|v| v.dir.map(|x| x * v.radial_m))
            .collect();
        // One tick of the realm: every walker says where it treads, then the provider works.
        let tick = |work: &FineWork, ground: &[(GroundTile, u8)]| {
            let bodies = work.bodies();
            let start = std::time::Instant::now();
            for at in &steps {
                bodies.tread(*at, 0.0);
            }
            let trod = start.elapsed();
            let asked = GroundWork {
                ground,
                plants: &[],
                finest: &|_| None,
                viewed: true,
                anchor: None,
                steps: true,
            };
            let start = std::time::Instant::now();
            work.tick(None, &asked);
            (trod, start.elapsed())
        };
        // The walkers' ground is looked for some tiles a tick, and what lacks is refused, until nothing is left.
        let mut before = 0;
        while (before < players) | !quiet.bodies.lacking(false, 1).is_empty() {
            tick(&quiet, &[]);
            before += 1;
        }
        let window = lists[0].tiles.iter().take(busy.window());
        let window: Vec<(GroundTile, u8)> = window.map(|tile| (*tile, 0)).collect();
        let quiet: (Vec<_>, Vec<_>) = (0..201).map(|_| tick(&quiet, &[])).unzip();
        let busy: (Vec<_>, Vec<_>) = (0..201).map(|_| tick(&busy, &window)).unzip();
        println!(
            "players {players}: a quiet tick {}, after {before} ticks; a busy one {}; the walkers' word where they tread {}; \
             once: the names {naming:.2?}, the lists of {} places with {tiles} tiles {listing:.2?}",
            spread_us(quiet.1),
            spread_us(busy.1),
            spread_us(quiet.0),
            ids.len(),
        );
    }
}

/// A 16 m tile's record with a river of 4 m along every eighth row of its points: 32 768 links, a net far denser than a
/// real one.
fn riverine(tile: TileKey) -> Vec<u8> {
    use vd_terrain::fine::river_list::{LENGTH_UNIT_M, class_of};
    let point = |i: i32, j: i32| ListPoint {
        face: tile.face.index(),
        i,
        j,
        k: 0,
    };
    let rows = (tile.ty * 512..(tile.ty + 1) * 512).step_by(8);
    let links = rows.flat_map(|j| {
        let along = tile.tx * 512..(tile.tx + 1) * 512;
        along.map(move |i| (point(i, j), point(i + 1, j)))
    });
    let links = links.map(|(from, to)| ListLink {
        from,
        to,
        width: class_of(4.0, LENGTH_UNIT_M),
        depth: class_of(0.5, LENGTH_UNIT_M),
        thalweg_cm: 49_900,
        stage: class_of(0.2, LENGTH_UNIT_M),
        speed: 100,
        d50: 400,
        state: 0,
    });
    let links: Vec<ListLink> = links.collect();
    let plain = template(FineLevel::L2, 0);
    let list = river_list::encode(&links).expect("the links code");
    let mut record = plain.record.clone();
    record.extend_from_slice(&(list.len() as u32).to_le_bytes());
    record.extend_from_slice(&list);
    record
}

/// ★ THE FLOOR UNDER A BODY, the reading: one read of the ground's radius, its patches and its last word, with both
/// fine tiles held: once on plain tiles, and once on tiles full of rivers.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_one_floor_under_a_body() {
    let world = World::new(home_planet(), &[]);
    let at = DVec3::new(0.31, -0.52, 0.79).normalize();
    let floor_m = world.body.radius_m() + 502.0;
    for has_rivers in [false, true] {
        let mut work = provider(&world, false);
        work.solves_held = true;
        let mut store = LateStore::default();
        for name in work.rules.tread(at.to_array(), floor_m, 0.0) {
            for key in place_of(&work.rules, name)
                .tiles
                .into_iter()
                .filter_map(key_of)
            {
                let record = match (key.0, has_rivers) {
                    (FineLevel::L2, true) => riverine(key.1).into(),
                    (level, _) => finished_record(level, 0),
                };
                write_fine_record(&mut store, &work.at(key, true), &record);
            }
        }
        store.commit();
        store.flush();
        let bodies = work.bodies();
        let ground =
            crate::ground::ShardGround::new(world.body, Arc::clone(&world.artifact), Some(bodies));
        while !ground.final_at(at) {
            ground.tread(at * floor_m, 0.0);
            let quiet = GroundWork {
                ground: &[],
                plants: &[],
                finest: &|_| None,
                viewed: true,
                anchor: None,
                steps: true,
            };
            work.tick(Some(&mut store), &quiet);
        }
        // Two thousand places along a line of 1.2 km, and what a read of each one took.
        let time = |what: &str, read: &mut dyn FnMut(DVec3)| {
            let took = (0..2_001).map(|n| {
                let at = (at + DVec3::new(1.0e-7, 0.0, 0.0) * f64::from(n)).normalize();
                let start = std::time::Instant::now();
                read(at);
                start.elapsed()
            });
            let mut took: Vec<_> = took.collect();
            took.sort_unstable();
            let us = |share: usize| took[share * 20].as_secs_f64() * 1e6;
            println!(
                "rivers {has_rivers}, {what}: the middle one {:.2} us, one in ten over {:.2} us, one in a hundred over {:.2} us",
                us(50),
                us(90),
                us(99)
            );
        };
        time("the ground's radius", &mut |at| {
            assert!(ground.radius_m(at).is_some());
        });
        time("its patches", &mut |at| {
            assert!(!ground.patches(at).is_empty())
        });
        time("whether it is final", &mut |at| {
            assert!(ground.final_at(at))
        });
        time("the word that a floor is read there", &mut |at| {
            ground.tread(at * world.body.radius_m(), 0.0);
        });
    }
}

/// ★ G-SOLVE-SAME, the reading: one real 128 m tile and one real 16 m tile over it, solved by the provider's own
/// threads on rolling ground beside a lake, and the digests of their records: the same in the text before F8-15d. And
/// what a body waits for when such a tile is read back (rule W): how long the loader decodes each of them.
#[test]
#[ignore = "a few minutes of real solves: run in a release build"]
#[allow(clippy::disallowed_methods)]
fn reading_the_digest_of_two_real_tiles() {
    let world = World {
        body: home_planet(),
        artifact: rolling(&home_planet()),
    };
    let work = FineWork::new(REALM, world.body, Arc::clone(&world.artifact), 4);
    let mut work = work.expect("the fine levels apply");
    work.climate().land(None);
    work.solves_held = false;
    work.advances = false;
    let (base, fine) = (
        (
            FineLevel::L1,
            TileKey {
                tx: 76,
                ty: 76,
                ..HERE
            },
        ),
        (
            FineLevel::L2,
            TileKey {
                tx: 612,
                ty: 612,
                ..HERE
            },
        ),
    );
    let mut store = LateStore::default();
    let asked = [(name_of(base), 0), (name_of(fine), 0)];
    let ends = |work: &FineWork, store: &LateStore| {
        let stored = |key| work.stored(Some(store), (name_of(key), Kind::Ground));
        (stored(base).finest == 0) & (stored(fine).finest == 0)
    };
    while !ends(&work, &store) {
        work.tick(
            Some(&mut store),
            &GroundWork {
                ground: &asked,
                plants: &[],
                finest: &|tile| asked.iter().find(|(t, _)| *t == tile).map(|(_, n)| *n),
                viewed: true,
                anchor: None,
                steps: true,
            },
        );
        std::thread::park_timeout(std::time::Duration::from_millis(20));
    }
    store.commit();
    store.flush();
    for key in [base, fine] {
        let record = read_fine_record(&store, &work.at(key, true)).expect("it reads");
        let record = record.expect("it stands");
        let digest = vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, &record);
        println!("{key:?}: {} bytes, digest {digest:016x}", record.len());
        let lattice = world.body.macro_lattice().expect("a lattice");
        let levels = [FineLevel::L1, FineLevel::L2].map(|level| {
            let geom = LevelGeom::of(level, &world.body, &lattice).expect("the level nests");
            let mut book = FineBook::new(level, &world.body, &lattice, world.artifact.sea_m);
            let book = book.as_mut().expect("the level nests");
            book.set_points_seed(world.body.seed());
            (geom, book.points_level())
        });
        let took = (0..100).map(|_| {
            let began = std::time::Instant::now();
            let ground = crate::body_ground::load(&levels, key, &record);
            assert!(std::hint::black_box(ground).is_some(), "it decodes");
            began.elapsed()
        });
        println!(
            "{key:?}: the loader decodes it in {}",
            spread_us(took.collect())
        );
    }
}

/// A world of rolling ground with a lake in one hollow of it.
fn rolling(body: &BodyDefinition) -> Arc<Artifact> {
    let lattice = body.macro_lattice().expect("a lattice");
    let flat = world_of(*body, &[]);
    let mut artifact = Artifact::clone(&flat);
    let lake = nodes_round(&lattice, lattice.index(Face::PosX, 614, 611), 1);
    for (node, row) in artifact.rows.iter_mut().enumerate() {
        let (face, i, j) = lattice.split(node as u32);
        let wave = |a: i32, step: i32| (a * step + i32::from(face.index()) * 11).rem_euclid(17) - 8;
        row.z_m = (900 + 60 * wave(i, 5) + 45 * wave(j, 7)) as i16;
        row.receiver_facies = 0;
        if lake.contains(&(node as u32)) {
            row.z_m = 250;
            row.water_m = 420;
        }
    }
    Arc::new(artifact)
}

/// G-STORE-COST, the reading: what the realm's own store costs the tick that reads it. 200 finished records of 420 KB
/// and 2 000 far copies of 40 KB in a real store; each read is the median of its kind, warm (the machine holds the
/// file).
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_what_a_stored_record_costs() {
    use vd_core::store_stamp::{StoreRole, StoreStamp};
    use vd_io_prod::store::{RedbStore, StoreTuning};
    let folder = std::env::temp_dir().join(format!("vd-ground-store-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let stamp = StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0]);
    let (mut store, _durable) =
        RedbStore::open(folder.join("ground.redb"), StoreTuning::default(), stamp)
            .expect("a new store");
    let mut word = 1u32;
    let mut record = |bytes: usize| -> Vec<u8> {
        (0..bytes)
            .map(|_| {
                word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (word >> 24) as u8
            })
            .collect()
    };
    let at = |form: FineForm, n: u32| FineAt {
        form,
        input: 7,
        level: 1,
        face: (n % 6) as u8,
        tx: n / 6 * 37 % 1_009,
        ty: n,
    };
    let kinds = [
        (FineForm::Finished, 200u32, 420_000usize),
        (FineForm::Far, 2_000, 40_000),
    ];
    for (form, count, bytes) in kinds {
        for n in 0..count {
            write_fine_record(&mut store, &at(form, n), &record(bytes));
            if n % 50 == 49 {
                store.commit();
            }
        }
    }
    store.commit();
    store.flush();
    let median = |count: u32, look: &mut dyn FnMut(u32)| -> f64 {
        let mut took: Vec<f64> = (0..count)
            .map(|n| {
                let start = std::time::Instant::now();
                look(n);
                start.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        took.sort_by(f64::total_cmp);
        took[took.len() / 2]
    };
    for round in ["first", "second"] {
        for (form, count, _) in kinds {
            let whole = median(count, &mut |n| {
                let read = read_fine_record(&store, &at(form, n)).expect("a record");
                assert!(read.is_some());
            });
            let key = median(count, &mut |n| {
                let key = vd_sim::stub::built_store::fine_part_key(&at(form, n), 0);
                assert!(store.get(&key).is_some());
            });
            println!(
                "{round} round, {form:?}: a whole record {whole:.1} us, its first row {key:.1} us"
            );
        }
        let absent = median(2_000, &mut |n| {
            let key = vd_sim::stub::built_store::fine_part_key(&at(FineForm::Raw, n), 0);
            assert!(store.get(&key).is_none());
        });
        println!("{round} round: a row that is not there {absent:.1} us");
    }
    let bytes = record(FINE_PART_BYTES);
    let encode = median(2_000, &mut |n| {
        let msg = BulkMsg::FineTilePart {
            realm: REALM,
            level: 1,
            face: 0,
            tx: n,
            ty: 0,
            part: 0,
            parts: 1,
            bytes: bytes.clone(),
        };
        let inner = postcard::to_allocvec(&msg).expect("encodes");
        let outer = postcard::to_allocvec(&vd_wire::session_flow::ShardToGateway::BulkFor {
            realm_fence: vd_core::Fence(1),
            audience: vd_wire::session_flow::BulkAudience::Realm(REALM),
            bytes: inner,
        })
        .expect("encodes");
        assert!(outer.len() > FINE_PART_BYTES);
    });
    println!("a part of 32 KB encoded for the wire (both envelopes): {encode:.1} us");
    drop(store);
    std::fs::remove_dir_all(&folder).expect("its own folder goes");
}
