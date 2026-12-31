//! ★ MANY BODIES AT PLACES OF THEIR OWN (F8-17a, rules (s), (t), (u) and (z); ruling PH83; the step 1 plan's §3.127): two readings of the whole shard of
//! [`super`], with its store on the disk, the threads that read it, and the wall's clock at twenty ticks a second. They are no gates: numbers of this
//! machine.
//!
//! WHY. An independent reader ran the planet's computer with two hundred people on foot, each at a place of their own, and nobody ever took a step; and with six hundred
//! parked ships, and a hundred and thirty-three of them stood.

use super::super::cells::floor;
use super::super::parked::{parked_on, pulls};
use super::*;
use vd_core::ids::EntityId;
use vd_core::pose::RealmId;
use vd_seed::bend::cell_centre;
use vd_sim::stub::authored::MovingChildren;
use vd_sim::stub::stand::{GroundSource, Standing};

/// Twenty ticks a second.
const HZ: u64 = 20;
/// How high over the planet's radius a walker's eye is here, metres, and how far the body reaches from there. (The ground stands at some 500 m.)
const EYE_M: f64 = 530.0;
const OWN_M: f64 = 0.9;

/// The home planet, and a store on the disk with the 16 m ground of `tiles`: each one of a real tile's size, and flat within `flat` points of its edges.
fn home_with(name: &str, tiles: &BTreeSet<GroundTile>, flat: usize) -> Home {
    let world = World::new(home_planet(), &[]);
    let boot = boots(&world, SEED, SolveReason::SeaWind);
    let work = provider(&world, false);
    let folder = std::env::temp_dir().join(format!("vd-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let folder = Folder(folder);
    let grounds: Vec<Arc<[u8]>> = (0..8)
        .map(|n| rough_record_with(FineLevel::L2, n, flat))
        .collect();
    let path = folder.0.join("ground.redb");
    let (mut store, _durable) =
        RedbStore::open(path, StoreTuning::default(), stamp()).expect("a new store");
    for (n, tile) in tiles.iter().enumerate() {
        let key = key_of(*tile).expect("a fine tile");
        write_fine_record(&mut store, &work.at(key, true), &grounds[n % 8]);
        if n % 32 == 31 {
            store.commit();
        }
    }
    store.commit();
    store.flush();
    drop(store);
    println!(
        "[{name}] the store has {} tiles of {} KB",
        tiles.len(),
        grounds[0].len() >> 10
    );
    Home {
        rules: work.rules.clone(),
        world,
        boot,
        asks: work,
        folder,
    }
}

/// How much memory this program has now, MB.
fn memory_mb() -> usize {
    let id = std::process::id().to_string();
    let mut ps = std::process::Command::new("/bin/ps");
    let out = ps.args(["-o", "rss=", "-p", &id]).output();
    let kilobytes = out.map(|out| String::from_utf8_lossy(&out.stdout).trim().parse::<usize>());
    kilobytes.map_or(0, |kilobytes| kilobytes.unwrap_or(0) >> 10)
}

/// The middle one, one in a hundred and the longest of some ticks, milliseconds, by the wall's clock and by their thread's own work; and the middle one of each of the first seconds.
fn of_ticks(ticks: &[(Duration, Duration)]) -> String {
    let of = |ticks: &[f64], share: usize| {
        let mut ticks = ticks.to_vec();
        ticks.sort_by(f64::total_cmp);
        ticks[(ticks.len() - 1) * share / 100]
    };
    let parts = [("the wall", 0), ("the thread", 1)].map(|(name, part)| {
        let took = ticks.iter().map(|(wall, work)| [wall, work][part].as_secs_f64() * 1e3);
        let took: Vec<f64> = took.collect();
        let seconds = took.chunks(HZ as usize).take(24);
        let seconds: Vec<String> = seconds.map(|ticks| format!("{:.2}", of(ticks, 50))).collect();
        format!(
            "\n   the ticks by {name}: {:.2} ms, one in a hundred {:.2}, the longest {:.2}; the middle one of each second: {}",
            of(&took, 50),
            of(&took, 99),
            of(&took, 100),
            seconds.join(" ")
        )
    });
    parts.concat()
}

/// ★ PEOPLE ON FOOT, EACH AT A PLACE OF THEIR OWN: the planet's computer starts with 200, 300 and 1 000 of them. Each one says in each tick where they are and reads five floors,
/// as a walker's step does, and may step where the finest ground is here. When may the last one? And one more who comes thirty seconds later: when may they? `VD_CROWD="1000"` runs
/// one case alone.
///
/// PREDICTED before its run (F8-17a behind the independent reader's cures): the last of 200 after a second, of 300 after one and a half, of 1 000 after some three (the loaders
/// take twenty-seven tiles a tick); the one who comes later after some four ticks; before the cures 100 after 61 ticks, and 200 never.
#[test]
#[ignore = "a timing reading with a store of half a gigabyte: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_people_on_foot_at_places_of_their_own() {
    let one = std::env::var("VD_CROWD")
        .ok()
        .map(|n| vec![n.parse().expect("a number")]);
    for count in one.unwrap_or(vec![200_u32, 300, 1_000]) {
        let body = home_planet();
        let radial_m = body.radius_m() + EYE_M;
        // (Places spread evenly over the planet, one more than there are people.)
        let places = (0..=count).map(|n| {
            let y = 1.0 - 2.0 * (f64::from(n) + 0.5) / f64::from(count + 1);
            let (ring, turn) = ((1.0 - y * y).sqrt(), f64::from(n) * 2.4);
            DVec3::new(ring * turn.cos(), y, ring * turn.sin())
        });
        let mut places: Vec<DVec3> = places.collect();
        let rules = provider(&World::new(body, &[]), false).rules.clone();
        let named = places.iter().flat_map(|dir| {
            let name = rules.tread((*dir * radial_m).to_array(), radial_m, OWN_M);
            let tiles = name.into_iter().flat_map(|name| {
                let of = move |(face, tx, ty)| (name.level, face, tx, ty);
                rules.tiles(name).into_iter().map(of)
            });
            tiles.collect::<Vec<GroundTile>>()
        });
        let home = home_with("CROWD", &named.collect(), 0);
        let late = places.swap_remove(count as usize / 2);
        let mut game = Game::new(&home, "crowd", HZ, 0, true);
        let people: Vec<Vec<DVec3>> = places
            .iter()
            .map(|dir| floor(*dir, 0.25, radial_m))
            .collect();
        let late = floor(late, 0.25, radial_m);
        let (mut all_in, mut late_in, mut ticks) = (None, None, Vec::new());
        let (mut each_second, mut most_mb) = (Vec::new(), 0);
        let begins = Instant::now();
        for n in 1..=60 * HZ {
            let (tick, work) = (Instant::now(), worked());
            let world = game.node.world_mut();
            let ground = world.resource::<GroundSource>().0.as_ref();
            let ground = ground.expect("the ground is here");
            let may_step = |places: &Vec<DVec3>| {
                ground.tread(places[7] * radial_m, OWN_M);
                let reads = [(); 5].map(|()| ground.highest(places, radial_m - OWN_M));
                reads.iter().all(|(floor, comes)| floor.is_some() & !comes)
            };
            let may = people.iter().filter(|places| may_step(places)).count();
            if (n > 30 * HZ) && late_in.is_none() && may_step(&late) {
                late_in = Some(n - 30 * HZ);
            }
            game.tick(0.0);
            ticks.push((tick.elapsed(), worked() - work));
            if (may == people.len()) & all_in.is_none() {
                all_in = Some(n);
            }
            if n % HZ == 0 {
                each_second.push(may);
                most_mb = most_mb.max(memory_mb());
            }
            if late_in.is_some() {
                break;
            }
            game.waits_for(begins, n as usize);
        }
        each_second.dedup();
        println!(
            "[CROWD] {count} people on foot: all of them may step in tick {all_in:?} (how many after each second: {each_second:?}); one who comes after thirty seconds, {late_in:?} \
             ticks later; {}; {most_mb} MB at most",
            of_ticks(&ticks)
        );
        assert!(
            all_in.is_some() & late_in.is_some(),
            "[CROWD] somebody waits for ever"
        );
    }
}

/// ★ PARKED SHIPS, EACH ACROSS THE EDGE OF TWO TILES OF ITS OWN: the planet's computer starts with 1 500 of them. When does each one stand, when do all of them rest, what does a tick
/// cost meanwhile, and how much memory does the computer have at most? `VD_FLEET="500"` runs another number.
///
/// PREDICTED before its run: 200 a second, so the last one stands after some 7.7 s and rests 1.6 s later; 1 to 3 ms a tick; some 2.6 GB at most for a second or two (1 850 tiles of 1.4 MB). Before the cures 133 of 600 stood.
#[test]
#[ignore = "a timing reading with a store of a gigabyte and a half: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_a_planets_start_with_parked_ships() {
    let count = std::env::var("VD_FLEET").ok();
    let count = count.map_or(1_500, |n| n.parse().expect("a number"));
    let body = home_planet();
    let (n0, radius_m) = (body.ladder().cells_per_edge(0), body.radius_m());
    let (mut ships, mut tiles) = (Vec::new(), BTreeSet::new());
    for n in 0..count {
        let (tx, ty) = (100 + 2 * (n % 100), 100 + n / 100);
        let edge = ((tx + 1) * 8_192, ty * 8_192 + 4_096);
        let at = DVec3::from(cell_centre(Face::PosX, edge, n0)) * (radius_m + 502.0);
        ships.push((RealmId::Ship(EntityId(1_000 + n as u128)), at));
        let of = |tx| (FineLevel::L2.id(), Face::PosX.index(), tx as u32, ty as u32);
        tiles.extend([of(tx), of(tx + 1)]);
    }
    let home = home_with("FLEET", &tiles, 8);
    let mut game = Game::new(&home, "fleet", HZ, 0, true);
    let before_mb = memory_mb();
    let world = game.node.world_mut();
    let (field, level) = pulls(radius_m);
    world.insert_resource(field);
    world.insert_resource(level);
    world.insert_resource(parked_on(radius_m, &ships));
    let (mut each_second, mut ticks, mut most_mb) = (Vec::new(), Vec::new(), 0);
    let (mut last_stands, mut all_rest) = (None, None);
    let begins = Instant::now();
    for n in 1..=120 * HZ {
        let took = game.tick(0.0);
        ticks.push((took.tick, took.work));
        let world = game.node.world_mut();
        let (book, standing) = (
            world.resource::<MovingChildren>(),
            world.resource::<Standing>(),
        );
        let stood = ships
            .iter()
            .filter(|(ship, _)| standing.ramps(*ship) | book.in_law(*ship));
        let stood = stood.count();
        if stood == ships.len() {
            last_stands = last_stands.or(Some(n));
            if ships.iter().all(|(ship, _)| book.rests(*ship)) {
                all_rest = all_rest.or(Some(n));
            }
            // (Five seconds more: what they cost at rest.)
            if all_rest.is_some_and(|rest| n > rest + 5 * HZ) {
                break;
            }
        }
        if n % HZ == 0 {
            each_second.push(stood);
            most_mb = most_mb.max(memory_mb());
        }
        game.waits_for(begins, n as usize);
    }
    println!(
        "[FLEET] {count} parked ships: the last one stands in tick {last_stands:?} (how many after each second: {each_second:?}), all of them rest in tick {all_rest:?}; {}; {before_mb} MB \
         before, {most_mb} MB at most",
        of_ticks(&ticks)
    );
    assert!(all_rest.is_some(), "[FLEET] some ship waits for ever");
}
