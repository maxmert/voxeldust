//! ★ A PLANET'S COMPUTER STARTS WITH ITS PARKED SHIPS (F8-17a, rules (s), (t) and (z); rulings PH55 and PH83; the step 1 plan's §3.127; the gate and
//! its prediction were written before its run). The parts together: every system of a realm with its stand and its law, the bodies' book of the
//! ground, and the ground that reads it. A test plays the disk and the loaders.
//!
//! WHY. Each part had passed its own gates, and together they stood still: the stand asked for more ground than the book took, and the book forgot
//! what it had read. An independent reader ran them together.

use super::cells::{Disk, NOBODY_LOOKS, ground_of_world};
use super::gates::*;
use super::*;
use crate::body_ground::{
    BodyGround, Ground as Decoded, Levels, PlayedLoader, Records, Source, word_of,
};
use vd_core::NodeId;
use vd_core::fence::Fence;
use vd_core::geometry::{AoiConfig, Boundary, ContainmentBand, ParentCentre, RealmRegion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::EntityId;
use vd_core::law::{FieldFn, point_mass_pull};
use vd_core::pose::{FrameRef, LatticePos, Tier, frame_for_realm};
use vd_node::app::{NodeConfig, ShardNode, build_app};
use vd_seed::bend::cell_centre;
use vd_sim::capability::NodeKind;
use vd_sim::io::mem::{MemHub, MemTransport};
use vd_sim::io::{LifeDraw, Transport as _};
use vd_sim::runtime::ClockSample;
use vd_sim::stub::authored::MovingChildren;
use vd_sim::stub::drive::{RealmField, RealmLevel};
use vd_sim::stub::stand::{GroundSource, STAND_CLEARANCE_M, Standing};
use vd_sim::stub::{RealmAuthority, RealmRegions, StubConfig, register_stub_shard};

/// The planet's computer and the orchestrator.
const PLANET_NODE: NodeId = NodeId(3);
const ORCH: NodeId = NodeId(1);
/// The planet's gravity, m/s².
const PULL: f64 = 9.8;
/// How many tiles the loaders read and decode in a tick (`reading_what_the_bodies_loader_costs`: some twenty-seven).
const LOADS: usize = 27;
/// Half of a ship, metres.
const HALF: DVec3 = DVec3::new(6.0, 3.0, 20.0);
/// How far the ground of the two levels stands over 500 m, metres.
const FINE_M: u8 = 5;
const BASE_M: u8 = 40;

/// ★ A FLAT GROUND: the record's one byte is how many metres it stands over 500.
fn flat(levels: &Levels, (level, _): LKey, record: &[u8]) -> Option<Decoded> {
    let side = levels[usize::from(level == FineLevel::L2)].0.side();
    let height = 2_000 + 4 * i32::from(record[0]);
    Some(Decoded {
        heights: vec![height; (side * side) as usize],
        word: word_of(record),
        ..Decoded::default()
    })
}

/// The realm's store, which counts how often each record is taken.
#[derive(Default)]
struct Counted {
    disk: Disk,
    taken: BTreeMap<LKey, usize>,
}

impl Records for Counted {
    fn stands(&mut self, key: LKey) -> Said<()> {
        self.disk.stands(key)
    }
    fn source(&mut self, key: LKey) -> Option<Source> {
        *self.taken.entry(key).or_default() += 1;
        self.disk.source(key)
    }
}

/// The regions of a planet with ships parked at these places, metres from its centre.
pub(super) fn parked_on(radius_m: f64, ships: &[(RealmId, DVec3)]) -> RealmRegions {
    let band = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    let band = band.expect("a door's band");
    let one = |realm, at: DVec3, shape, parent| RealmRegion {
        realm,
        center: ParentCentre::authored(LatticePos::from_metres(at, Tier::Fine)),
        frame: frame_for_realm(realm, parent).expect("a frame"),
        shape,
        look: Some(shape),
        band,
        aoi: AoiConfig::inert(),
        parent,
    };
    let sphere = Boundary::Shell { r: 2.0 * radius_m };
    let hull = Boundary::Aabb { half: HALF };
    let ships_in = ships
        .iter()
        .map(|(ship, at)| one(*ship, *at, hull, Some(REALM)));
    let planet = one(REALM, DVec3::ZERO, sphere, None);
    let facings = ships.iter().map(|(ship, _)| (*ship, DQuat::IDENTITY));
    RealmRegions::new([planet].into_iter().chain(ships_in).collect())
        .with_berthed_facings(facings.collect())
        .with_own_realm(REALM)
}

/// The pull of the planet, and its level.
pub(super) fn pulls(radius_m: f64) -> (RealmField, RealmLevel) {
    let gm = PULL * radius_m * radius_m;
    let field = FieldFn(Arc::new(move |at, _| point_mass_pull(gm, at)));
    (RealmField(Some(field)), RealmLevel(Some(radius_m)))
}

/// The planet's computer, with its parked ships.
struct Yard {
    node: ShardNode<MemTransport>,
    hub: MemHub,
    orch: MemTransport,
    bodies: Arc<BodyGround>,
    loader: PlayedLoader,
    store: Counted,
    radius_m: f64,
    /// Each ship with the two tiles of the 16 m level under it.
    ships: Vec<(RealmId, [LKey; 2])>,
}

impl Yard {
    /// The computer starts. Each ship is parked across the common edge of two 16 m tiles that no other ship needs, its belly in the ground.
    fn starts(count: usize) -> Yard {
        let world = small_world(&[]);
        let lattice = world.body.macro_lattice().expect("a lattice");
        let (sea_m, rules) = (world.artifact.sea_m, provider(&world, false).rules.clone());
        let bodies = BodyGround::decoding_by(flat, &world.body, &lattice, sea_m, rules, false);
        let bodies = Arc::new(bodies.expect("the levels nest"));
        let n0 = world.body.ladder().cells_per_edge(0);
        let radius_m = world.body.radius_m();
        let pairs = Face::ALL
            .into_iter()
            .flat_map(|face| (0..512).map(move |n| (face, 2 * (n % 16), n / 16)));
        let (mut ships, mut berths) = (Vec::new(), Vec::new());
        for (n, (face, tx, ty)) in pairs.take(count).enumerate() {
            let ship = RealmId::Ship(EntityId(1_000 + n as u128));
            let edge = ((tx + 1) * 8_192, ty * 8_192 + 4_096);
            let at = DVec3::from(cell_centre(face, edge, n0)) * (radius_m + 502.0);
            berths.push((ship, at));
            ships.push((ship, [tx, tx + 1].map(|tx| fine(face, tx, ty))));
        }
        let hub = MemHub::new();
        let config = NodeConfig {
            node_id: PLANET_NODE,
            kind: NodeKind::StubShard,
        };
        let mut node = build_app(config, hub.register(PLANET_NODE, 1 << 20));
        let (shard, schedule) = node.parts_mut();
        let config = StubConfig {
            realm: REALM,
            own_coord: StubConfig::root_coord(REALM),
            held_realms: StubConfig::single_realm(REALM),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            tick_dt_s: 0.05,
            realm_recheck_interval: 10,
            sea_mm: Some(0),
            ..vd_tests::stub_config()
        };
        register_stub_shard(shard, schedule, config, LifeDraw(1));
        shard.insert_resource(parked_on(radius_m, &berths));
        shard.insert_resource(RealmAuthority(Some(Fence(1))));
        let (field, level) = pulls(radius_m);
        shard.insert_resource(field);
        shard.insert_resource(level);
        let ground = ground_of_world(&world, &bodies);
        shard.insert_resource(GroundSource(Some(Box::new(ground))));
        shard.resource_mut::<ClockSample>().synced = true;
        Yard {
            loader: bodies.plays_the_loader(),
            orch: hub.register(ORCH, 1 << 20),
            node,
            hub,
            bodies,
            store: Counted::default(),
            radius_m,
            ships,
        }
    }

    /// One tick: the realm's systems, and then its provider with the loaders.
    fn tick(&mut self) {
        let world = self.node.world_mut();
        world.resource_mut::<ClockSample>().universe_tick.0 += 1;
        self.node.step_tick();
        self.hub.pump();
        self.orch.drain_inbound();
        assert_eq!(self.bodies.serve(&NOBODY_LOOKS, &mut self.store), []);
        self.bodies.checks();
        self.loader.loads(LOADS, None);
    }

    fn is_stood(&mut self, ship: usize) -> bool {
        let (world, ship) = (self.node.world_mut(), self.ships[ship].0);
        world.resource::<Standing>().ramps(ship) | world.resource::<MovingChildren>().in_law(ship)
    }

    fn rests(&mut self, ship: usize) -> bool {
        let book = self.node.world_mut().resource::<MovingChildren>();
        book.rests(self.ships[ship].0)
    }

    /// How many ticks it takes until `is` holds.
    fn ticks_until(&mut self, is: fn(&mut Yard) -> bool) -> Option<usize> {
        (1..=100).find(|_| {
            self.tick();
            is(self)
        })
    }

    /// How far the ground stands under the belly of a ship, metres over 500: the ship's centre less its reach along the plumb line and its clearance.
    fn floor_m(&mut self, ship: usize) -> f64 {
        let book = self.node.world_mut().resource::<MovingChildren>();
        let at = book.motion_of(self.ships[ship].0).expect("a ship").metres();
        let reach_m = at.normalize().abs().dot(HALF);
        at.length() - reach_m - STAND_CLEARANCE_M - self.radius_m - 500.0
    }
}

/// ★ G-BODY-CROWD 3: A PLANET'S COMPUTER STARTS WITH SIXTY PARKED SHIPS, each across the edge of two 16 m tiles of its own.
/// 1. The disk has the tiles of the first forty. Ten ships ask in each tick, their ground is here two ticks later, and each one stands in that tick: the last ten
///    in tick 6.
/// 2. One tile under each of the next ten can never be made. They ask in tick 5 and hear that in tick 6; their turn comes behind the ten that stand then, in tick 7; they ask for the
///    128 m ground, and stand on it in tick 9.
/// 3. The disk lacks one tile under each of the last ten, and somebody makes these in tick 30: they stand in tick 32, and nobody waited for them.
/// 4. The law brings all of them to rest, each on its own ground. When the last one rests nobody needs any ground, and four seconds later the memory holds none. No tile was taken
///    from the disk twice, but for the neighbours of the ones that can never be made: such a ship's first question names one, its floor does not need it, and the law's step asks
///    for the ground round the ship again.
/// 5. The two tiles under the first ship are made again, a metre higher, while nobody is there. The ship asks for them, its ground carries it up by that metre, and it rests again. No
///    other ship moves, and the memory is empty again.
///
/// **Example.** The home planet's computer starts at night, and all of its ships are parked. After some seconds each one stands on the ground that a player who comes in the
/// morning sees, and the computer's memory is as empty as before.
///
/// PREDICTED before its run: PASSES; on the text before the cures ((s) and (t)): FAILS at 1 (each ship had two rounds of turns: the first one stands in tick 7). (★ Item 2 FAILED AS
/// WRITTEN: it said one tick less, without the ten that stand before them. And the fleet was twice as large, which took half a minute.)
#[test]
fn g_body_crowd_parked_ships_stand_when_their_ground_is_here() {
    const FLEET: usize = 60;
    let (never, lacks) = (40..50_usize, 50..FLEET);
    let mut yard = Yard::starts(FLEET);
    let first_tiles = |yard: &Yard, ships: &std::ops::Range<usize>| -> BTreeSet<LKey> {
        let ships = yard.ships[ships.clone()].iter();
        ships.map(|(_, tiles)| tiles[0]).collect()
    };
    let [never_made, made_late] = [&never, &lacks].map(|ships| first_tiles(&yard, ships));
    let fine_ones = yard.ships.iter().flat_map(|(_, tiles)| *tiles);
    let has = fine_ones.filter(|key| !never_made.contains(key) & !made_late.contains(key));
    let coarse = small_world(&[]).base_tiles().into_iter();
    let coarse = coarse.map(|tile| ((FineLevel::L1, tile), BASE_M));
    yard.store.disk.0 = has.map(|key| (key, FINE_M)).chain(coarse).collect();
    let mut stood_in = [None; FLEET];
    let mut rested_in = None;
    for n in 1..=200 {
        if n == 30 {
            for key in &made_late {
                yard.store.disk.0.insert(*key, FINE_M);
                yard.bodies.found(*key);
            }
        }
        yard.tick();
        // (The work's answer about what the disk lacks.)
        for key in yard.bodies.lacking(true, usize::MAX) {
            let is_never = never_made.contains(&key);
            assert!(is_never | made_late.contains(&key), "{key:?}");
            if is_never {
                yard.bodies.refused(key, true);
            }
        }
        for (ship, stood_in) in stood_in.iter_mut().enumerate() {
            *stood_in = stood_in.or(yard.is_stood(ship).then_some(n));
        }
        if (0..FLEET).all(|ship| yard.rests(ship)) {
            rested_in = Some(n);
            break;
        }
    }
    println!(
        "[PARKED] the ships stand in the ticks {stood_in:?}, and all of them rest in tick {rested_in:?}"
    );
    for (ship, stood_in) in stood_in.iter().enumerate() {
        let expected = match ship {
            0..40 => 3 + ship / 10,
            40..50 => 9,
            _ => 32,
        };
        assert_eq!(*stood_in, Some(expected), "[G-BODY-CROWD] {ship}");
    }
    let rested_in = rested_in.expect("all of them rest");
    assert!(rested_in < 80, "{rested_in}");
    let floors =
        |yard: &mut Yard| -> Vec<f64> { (0..FLEET).map(|ship| yard.floor_m(ship)).collect() };
    let before = floors(&mut yard);
    for (ship, floor_m) in before.iter().enumerate() {
        let ground_m = if never.contains(&ship) {
            BASE_M
        } else {
            FINE_M
        };
        assert!(
            (floor_m - f64::from(ground_m)).abs() < 2.0e-3,
            "{ship}: {floor_m}"
        );
    }
    let (held, _) = yard.bodies.held();
    (0..80).for_each(|_| yard.tick());
    assert_eq!(yard.bodies.held(), (0, 0), "nobody needs any ground");
    let neighbours = yard.ships[never].iter().map(|(_, tiles)| tiles[1]);
    let neighbours: BTreeSet<LKey> = neighbours.collect();
    for (key, times) in &yard.store.taken {
        assert_eq!(
            *times,
            if neighbours.contains(key) { 2 } else { 1 },
            "{key:?}"
        );
    }
    println!(
        "[PARKED] {} tiles were read, {held} were held when the last one came to rest",
        yard.store.taken.len()
    );
    // The ground under the first ship is made again.
    let (_, tiles) = yard.ships[0];
    let record: Arc<[u8]> = vec![FINE_M + 1].into();
    for key in tiles {
        yard.store.disk.0.insert(key, FINE_M + 1);
        yard.bodies.made(key, word_of(&record), &record);
    }
    let leaves_in = yard.ticks_until(|yard| !yard.rests(0));
    let rests_in = yard.ticks_until(|yard| yard.rests(0));
    println!(
        "[PARKED] the first ship is carried after {leaves_in:?} ticks, and rests on its new ground {rests_in:?} later"
    );
    assert!(leaves_in.is_some() & rests_in.is_some());
    (0..80).for_each(|_| yard.tick());
    for (ship, (now_m, before_m)) in floors(&mut yard).iter().zip(&before).enumerate() {
        let up_m = if ship == 0 { 1.0 } else { 0.0 };
        assert!(
            (now_m - before_m - up_m).abs() < 2.0e-3,
            "{ship}: {before_m} -> {now_m}"
        );
        assert!(yard.rests(ship), "{ship}");
    }
    assert_eq!(yard.bodies.held(), (0, 0));
}
