//! ★ A REALM STANDS ITS PARKED CHILDREN WHILE THEIR GROUND COMES FROM THE DISK (F8-17a, rule (t); rulings PH55 and PH83; the step 1 plan's
//! §3.127; each gate and its prediction were written before its run).
//!
//! THE RIG. The stand alone ([`stand_on_ground`]), twenty ticks a second, over a planet of a thousand kilometres. Its ground is many small
//! patches along the equator. A patch that the realm keeps is here [`WAY`] ticks later, and it leaves [`HOLDS`] ticks after the last floor
//! that was read there, once nobody keeps it: so does the game's provider (`body_ground`).
//!
//! WHY. An independent reader found it. Three thousand ships were parked at places of their own, and the planet's computer started. The
//! ships had their turns by their numbers, round and round: in the first round each one asked for its ground, in the second one it stood. So
//! all of them asked before the first one stood, the ground of all of them came into the memory, and everybody stood twice as late as stated.

use super::*;
use crate::stub::stand::Ground;

/// The radius of the planet, metres, and how wide a patch is along its equator.
const FIELD_R_M: f64 = 1.0e6;
const WIDE_M: f64 = 400.0;
/// In how many ticks the disk has a patch, and how long one stays that nobody keeps.
const WAY: u64 = 4;
const HOLDS: u64 = 60;
/// How many parked children the realm stands in a tick.
const A_TICK: usize = 10;

#[derive(Default)]
struct Patches {
    now: u64,
    here: BTreeSet<u64>,
    /// Those on their way, each with the tick in which it is here.
    comes: BTreeMap<u64, u64>,
    /// Those that the disk has not: somebody must make them.
    lacks: BTreeSet<u64>,
    kept: BTreeSet<u64>,
    /// When a floor was read in each patch last.
    trodden: BTreeMap<u64, u64>,
    changed: Vec<u64>,
    /// How many patches the realm began to keep, and how many it let go; and the most that it kept at one time.
    said: [usize; 2],
    most_kept: usize,
}

#[derive(Default)]
struct Field(Mutex<Patches>);

impl Field {
    fn lock(&self) -> std::sync::MutexGuard<'_, Patches> {
        self.0.lock().expect("the ground's lock")
    }

    fn patch(dir: DVec3) -> u64 {
        (dir.z.atan2(dir.x) * FIELD_R_M / WIDE_M).floor() as u64
    }

    /// One tick of the disk: what is due is here, and that is news; what nobody needs any more leaves.
    fn ticks(&self) {
        let field = &mut *self.lock();
        field.now += 1;
        let now = field.now;
        let due = field.comes.iter().filter(|(_, at)| **at <= now);
        let due: Vec<u64> = due.map(|(patch, _)| *patch).collect();
        field.comes.retain(|_, at| *at > now);
        field.here.extend(&due);
        field.changed.extend(due);
        let (kept, trodden) = (&field.kept, &field.trodden);
        let is_near = |patch: &u64| trodden.get(patch).is_some_and(|at| now - at <= HOLDS);
        field
            .here
            .retain(|patch| kept.contains(patch) | is_near(patch));
    }

    /// Somebody made every patch that the disk lacked.
    fn makes_all(&self) {
        let field = &mut *self.lock();
        let made = std::mem::take(&mut field.lacks);
        let made: Vec<u64> = made.intersection(&field.kept).copied().collect();
        field.here.extend(&made);
        field.changed.extend(made);
    }
}

struct Fields(Arc<Field>);

impl Ground for Fields {
    fn radius_m(&self, _: DVec3) -> Option<f64> {
        Some(FIELD_R_M)
    }
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        let id = Field::patch(dir);
        let word = u64::from(self.0.lock().here.contains(&id));
        vec![Patch { id, word }]
    }
    fn final_at(&self, dir: DVec3) -> bool {
        self.0.lock().here.contains(&Field::patch(dir))
    }
    fn changed(&self) -> Vec<Patch> {
        let changed = std::mem::take(&mut self.0.lock().changed).into_iter();
        changed.map(|id| Patch { id, word: 1 }).collect()
    }
    fn tread(&self, at: DVec3, _: f64) {
        let field = &mut *self.0.lock();
        field.trodden.insert(Field::patch(at), field.now);
    }
    fn keep(&self, begins: &[u64], ends: &[u64]) {
        let field = &mut *self.0.lock();
        for id in begins {
            assert!(field.kept.insert(*id), "{id} was kept already");
            if !field.here.contains(id) & !field.lacks.contains(id) {
                field.comes.insert(*id, field.now + WAY);
            }
        }
        for id in ends {
            assert!(field.kept.remove(id), "{id} was not kept");
            field.comes.remove(id);
        }
        field.said[0] += begins.len();
        field.said[1] += ends.len();
        field.most_kept = field.most_kept.max(field.kept.len());
    }
}

/// The planet, with ships parked at these places of its equator (metres along it), each with its belly in the ground.
fn port(field: &Arc<Field>, places_m: &[f64]) -> (World, Vec<RealmId>) {
    let count = places_m.len() as u128;
    let ships: Vec<RealmId> = (0..count)
        .map(|n| RealmId::Ship(EntityId(1_000 + n)))
        .collect();
    let mut forest = vec![region(PLANET, None, DVec3::ZERO, 2.0 * FIELD_R_M)];
    forest.extend(ships.iter().zip(places_m).map(|(ship, along_m)| {
        let (sin, cos) = (along_m / FIELD_R_M).sin_cos();
        let berth = DVec3::new(cos, 0.0, sin) * (FIELD_R_M + 2.0);
        region_box(*ship, Some(PLANET), berth, HULL_HALF)
    }));
    let mut world = world_over(&Arc::default());
    world.insert_resource(GroundSource(Some(Box::new(Fields(Arc::clone(field))))));
    *world.resource_mut::<RealmRegions>() = RealmRegions::new(forest)
        .with_berthed_facings(ships.iter().map(|ship| (*ship, DQuat::IDENTITY)).collect())
        .with_own_realm(PLANET);
    (world, ships)
}

/// Each ship at a place of its own, over the common edge of two patches that no other one needs.
fn apart(count: usize) -> Vec<f64> {
    (0..count).map(|n| (2 * n + 1) as f64 * WIDE_M).collect()
}

/// Tick `n` of the planet's computer, from one on.
fn ticks(world: &mut World, field: &Field, n: u64) {
    field.ticks();
    world.resource_mut::<ClockSample>().local_tick = vd_core::TickId(n);
    tick(world, 100 + n);
}

/// Whether a ship stands: its ground carries it to its floor, or the law has it.
fn is_stood(world: &World, ship: RealmId) -> bool {
    ramps(world, ship) | book(world).in_law(ship)
}

fn how_many_stand(world: &World, ships: &[RealmId]) -> usize {
    ships.iter().filter(|ship| is_stood(world, **ship)).count()
}

/// ★ G-STAND-FLEET: EACH SHIP ASKS FOR ITS GROUND ONCE, AND STANDS WHEN THAT IS HERE. Three thousand ships are parked at places of their own, each over
/// two patches, and the planet's computer starts.
/// 1. The first ten ask in the first tick, and their ground is here in the fifth one. From then on ten more stand in each tick, and the last ones
///    stand in tick 304. The realm keeps the ground of 150 ships at most at one time: the four ticks of the way, and the ten or eleven ticks of
///    the ramp. At the end it keeps nothing, and it asked for each patch once.
/// 2. The disk lacks the ground of every tenth ship, and somebody makes it in tick 200. Nobody else waits for that: nine ships stand in each
///    tick. In tick 200 two hundred ships have their ground at once: they stand by turns, no new ship asks before the line is short, and from
///    then on ten stand in each tick again. The last one stands in tick 324. From tick 225 on the realm keeps the ground of 230 ships at most: the
///    line's (forty ships, and those whose ground was on its way when it was that long), the way's and the ramp's. (ADDED behind a control that had no
///    red gate: with no bound on the line it keeps that of the two hundred for as long as new ones come, 350 ships.)
///
/// **Example.** The home planet's computer starts, and ten thousand ships are parked at ten thousand places. Within fifty seconds each one stands on its
/// ground, and the memory holds the ground of some hundreds of them at one time.
///
/// PREDICTED before the build: FAILS at item 1 (in tick 304 forty ships stand, the last one in tick 600, and the realm keeps all 6 000 patches at one time).
#[test]
fn g_stand_fleet_each_ship_stands_when_its_ground_is_here() {
    const FLEET: usize = 3_000;
    for made_in in [None, Some(200)] {
        let field = Arc::new(Field::default());
        let (mut world, ships) = port(&field, &apart(FLEET));
        if made_in.is_some() {
            let every_tenth = (0..FLEET as u64).step_by(10);
            field.lock().lacks.extend(every_tenth.map(|n| 2 * n + 1));
        }
        let (mut stood, mut kept) = (Vec::new(), Vec::new());
        for n in 1..=1_000 {
            if made_in == Some(n) {
                field.makes_all();
            }
            ticks(&mut world, &field, n);
            stood.push(how_many_stand(&world, &ships));
            kept.push(field.lock().kept.len());
            if stood.last() == Some(&FLEET) {
                break;
            }
        }
        let last = stood.len();
        println!(
            "[STAND-FLEET] {made_in:?}: the last ones stand in tick {last}; {:?} stand in tick 304; at most {} patches kept",
            stood.get(303),
            field.lock().most_kept
        );
        let a_tick = if made_in.is_some() {
            A_TICK - 1
        } else {
            A_TICK
        };
        let until = made_in.unwrap_or(305) as usize - 1;
        let expected = (1..=until).map(|n| a_tick * n.saturating_sub(WAY as usize));
        assert_eq!(stood[..until.min(last)], expected.collect::<Vec<_>>());
        assert_eq!(last, if made_in.is_some() { 324 } else { 304 });
        let most = 2 * A_TICK * (WAY as usize + 11);
        if made_in.is_none() {
            assert!(field.lock().most_kept <= most, "the memory");
        } else {
            let line = 2 * A_TICK * 2 * 4;
            let behind = *kept[225..].iter().max().expect("some ticks");
            assert!(behind <= most + line, "{behind} patches behind the making");
        }
        // The last ramps end.
        for n in last as u64 + 1..=last as u64 + 11 {
            ticks(&mut world, &field, n);
        }
        assert!(ships.iter().all(|ship| book(&world).in_law(*ship)));
        let field = field.lock();
        assert_eq!((field.said, field.kept.len()), ([2 * FLEET; 2], 0));
    }
}

/// ★ G-STAND-PORT: SHIPS THAT SHARE THEIR GROUND SHARE ITS WAY. A thousand ships are parked at one port, over one patch. The realm asks for it once and lets
/// it go once; from its landing on ten ships stand in each tick, the last ones in tick 104.
///
/// PREDICTED before the build: FAILS (the ships that asked first have their turn again behind all the others: the last one stands in tick 104 there too, but
/// the patch is kept from the first tick to the last one, and the first ship that asked stands in tick 101).
#[test]
fn g_stand_port_ships_that_share_their_ground_share_its_way() {
    const PORT: usize = 1_000;
    let field = Arc::new(Field::default());
    let places: Vec<f64> = (0..PORT).map(|n| 30.0 + 0.34 * n as f64).collect();
    let (mut world, ships) = port(&field, &places);
    let (mut stood, mut first_in) = (Vec::new(), None);
    for n in 1..=104 {
        ticks(&mut world, &field, n);
        stood.push(how_many_stand(&world, &ships));
        first_in = first_in.or(is_stood(&world, ships[0]).then_some(n));
    }
    println!("[STAND-PORT] the first ship stands in tick {first_in:?}");
    let expected = (1..=104_usize).map(|n| A_TICK * n.saturating_sub(WAY as usize));
    assert_eq!(stood, expected.collect::<Vec<_>>());
    assert_eq!(first_in, Some(WAY + 1), "who asks first stands first");
    let field = field.lock();
    assert_eq!((field.said, field.kept.len()), ([1; 2], 0));
}

/// ★ G-STAND-CREW: WHO HAS SOMEBODY IN IT WAITS FOR NO OTHERS. Two thousand ships are parked at places of their own, and somebody sits in the last one. In tick 10,
/// the first beat, the realm sees that. Its turn comes at once behind the ones that wait in the line, its ground is here four ticks later, and it stands in
/// tick 16. The other ships stand as before.
///
/// PREDICTED before the build: FAILS (it stands in tick 400).
#[test]
fn g_stand_crew_a_ship_with_somebody_in_it_waits_for_no_others() {
    const FLEET: usize = 2_000;
    let field = Arc::new(Field::default());
    let (mut world, ships) = port(&field, &apart(FLEET));
    let crewed = ships[FLEET - 1];
    let bit = crate::stub::aoi::ChildLiveEntry {
        home: SHARD,
        fence: Fence(1),
        at: UniverseTick(100),
        last_seen: vd_core::TickId(0),
    };
    world.resource_mut::<ChildLiveness>().0.insert(crewed, bit);
    let mut stands_in = None;
    for n in 1..=500 {
        ticks(&mut world, &field, n);
        if stands_in.is_none() & is_stood(&world, crewed) {
            stands_in = Some(n);
            println!(
                "[STAND-CREW] it stands in tick {n}, with {} others",
                how_many_stand(&world, &ships) - 1
            );
            break;
        }
    }
    assert_eq!(stands_in, Some(16));
}

/// ★ G-STAND-LEAVES 2: A SHIP THAT LEAVES TAKES ITS PLACE IN THE LINE ALONG. A hundred ships are parked at places of their own. Behind the first tick one of those that
/// asked leaves the realm, and one that did not ask yet; behind the fifth tick, one whose ground is here and whose turn has not come. The realm lets go of what
/// the first and the third one asked for in the next tick, asks nothing for the second one, stands none of the three, and stands all the others. And it asks nothing for a ship
/// that a pilot took off before its turn: that one says itself where it is.
///
/// PREDICTED before the build: PASSES (the line gets another form, and this stays). (The pilot's part was ADDED behind the build; PREDICTED: PASSES.)
#[test]
fn g_stand_leaves_a_ship_that_leaves_takes_its_place_in_the_line_along() {
    const FLEET: usize = 100;
    let field = Arc::new(Field::default());
    // (Twenty of them share one patch, so in the fifth tick twenty have their ground.)
    let mut places = apart(FLEET);
    (0..20).for_each(|n| places[n] = 30.0 + 17.0 * n as f64);
    let (mut world, ships) = port(&field, &places);
    let leaves = |world: &mut World, ship: usize| {
        let mut regions = world.resource_mut::<RealmRegions>();
        regions.release_child(ships[ship]);
    };
    for n in 1..=40 {
        ticks(&mut world, &field, n);
        if n == 1 {
            leaves(&mut world, 3);
            leaves(&mut world, 50);
            held_at_berth(&mut world, ships[60]);
            push_off(&mut world, ships[60], DVec3::Y);
        }
        if n == 5 {
            assert!(!is_stood(&world, ships[15]) & stands(&world, ships[15]));
            leaves(&mut world, 15);
        }
    }
    let gone = [3, 50, 15].map(|ship| ships[ship]);
    for ship in &ships {
        assert_eq!(is_stood(&world, *ship), !gone.contains(ship), "{ship:?}");
    }
    assert!(!gone.iter().any(|ship| stands(&world, *ship)));
    let field = field.lock();
    // (The shared patch, and two for each of the others that asked.)
    let asked = 1 + 2 * (FLEET - 20 - 2);
    assert_eq!((field.said, field.kept.len()), ([asked; 2], 0));
}
