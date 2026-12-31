//! ★ THE TURNS OF THE LOOKERS (F8-17b, rule (l); ruling PH83; the step 1 plan's §3.128): G-RANGE-TURNS, G-RANGE-NEAR,
//! G-RANGE-NEW, G-RANGE-LEFT, G-RANGE-PASSES and G-RANGE-NOBODY. Under the pace each looker looks at each tick, and the lists are
//! those of the older pass (`range_spec`). These gates give the realm a small pace, so that some tens of ships are a crowd over it.

use super::range_spec::{Skies, Word, a_place};
use super::*;
use crate::stub::authored::MovingChildren;
use crate::stub::ranges::{Lookers, Ranges};
use vd_core::geometry::AoiConfig;
use vd_core::pose::Tier;

/// The ticks of a second in the rig.
const HZ: usize = 20;

/// How far a ship's hull reaches from its middle (a cube of 100 m), metres.
const HULL_M: f64 = 50.0 * 1.732_050_807_568_877_2;

/// Seen from `in_m` on, and let go at twice as far.
fn seen(in_m: f64) -> AoiConfig {
    let band = AoiConfig::for_velocity_safe(in_m, 1.0, 2.0, 0.0, 0.05, 3, 0.0);
    band.expect("a live band")
}

/// A star system in which a tick has `pairs` pairs, with `n` crewed ships at random places in a ball of `wide_m`, seen from `in_m` on.
struct Crowd {
    skies: Skies,
    ships: Vec<RealmId>,
    /// How many ticks of the universe are in each tick of the realm's computer: one, where it is not too slow.
    covers: u64,
}

/// What the lookers of a crowd miss while they look by turns.
#[derive(Default)]
struct Missed {
    /// The pairs of a looker and another ship that came near.
    near: BTreeSet<(RealmId, RealmId)>,
    /// At which tick a ship was near to a looker whose look still serves, and not in its list.
    unseen: Vec<(u64, RealmId, RealmId)>,
    /// At which tick a ship was told that the nearest looker is farther away than it is, and by how much.
    farther: Vec<(u64, RealmId, f64)>,
    looks: usize,
    /// How many looks had to serve for longer than they were made for.
    overdue: usize,
    /// For how many ticks the last look of each looker serves.
    serves: BTreeMap<RealmId, u64>,
}

impl Crowd {
    fn new(kind: NodeKind, pairs: usize) -> Crowd {
        let mut skies = Skies::new(7, kind);
        skies
            .rig
            .world
            .insert_resource(Ranges::with_pace(pairs * HZ));
        Crowd {
            skies,
            ships: Vec::new(),
            covers: 1,
        }
    }

    /// `n` ships more, each with a crew, that stand.
    fn comes(&mut self, n: usize, wide_m: f64, in_m: f64) {
        for _ in 0..n {
            let place = a_place(&mut self.skies.dice, wide_m);
            self.ships.push(self.skies.comes(place, seen(in_m)));
        }
    }

    /// `n` ships that stand together round `middle`, with nobody inside.
    fn group(&mut self, n: usize, middle: DVec3, band: AoiConfig) -> Vec<RealmId> {
        let ships = (0..n).map(|_| {
            let place = middle + a_place(&mut self.skies.dice, 500.0);
            self.skies.comes(place, band)
        });
        ships.collect()
    }

    /// ★ `ticks` ticks. Behind each of them every looker whose last look still serves is asked about each of `others` within `in_m` of its hull, where
    /// it is now or where its speed leads it.
    fn watches(&mut self, others: &[RealmId], in_m: f64, ticks: u64) -> Missed {
        let mut missed = Missed::default();
        let config = self.skies.rig.world.resource::<StubConfig>();
        let lead_s = f64::from(config.boot_ticks_p99) * config.tick_dt_s;
        for t in 0..ticks {
            self.tick();
            let ranges = self.ranges();
            let (now_serves, waits) = ranges.turns();
            for ship in &self.ships {
                if waits.get(&ObserverId::Child(*ship)) == Some(&0) {
                    missed.serves.insert(*ship, now_serves);
                }
            }
            let serves = &missed.serves;
            let is_served = |looker: &&RealmId| {
                let waits = waits.get(&ObserverId::Child(**looker));
                waits.is_some_and(|waits| *waits * self.covers <= serves[*looker])
            };
            let served: Vec<RealmId> = self.ships.iter().filter(is_served).copied().collect();
            missed.looks += self.ships.len();
            missed.overdue += self.ships.len() - served.len();
            let all = self.ships.iter().chain(others);
            let places: BTreeMap<RealmId, LatticePos> =
                all.map(|ship| (*ship, self.place(*ship))).collect();
            let flying = self.skies.rig.world.resource::<MovingChildren>();
            let mut nearest: BTreeMap<RealmId, f64> = BTreeMap::new();
            for looker in served {
                let list = ranges.list_of(ObserverId::Child(looker));
                let vel = flying.motion_of(looker).map(|motion| motion.vel_mps());
                let lead = vel.unwrap_or_default() * lead_s;
                for ship in others.iter().filter(|ship| **ship != looker) {
                    let way = places[ship].delta_m(places[&looker], Tier::Fine);
                    let nearer = way.length().min((way - lead).length());
                    let away_m = (nearer - HULL_M).max(0.0);
                    if away_m <= in_m {
                        missed.near.insert((looker, *ship));
                        if !list.contains(ship) {
                            missed.unseen.push((t, looker, *ship));
                        }
                    }
                    if list.contains(ship) {
                        let nearest_m = nearest.entry(*ship).or_insert(f64::INFINITY);
                        *nearest_m = nearest_m.min(away_m);
                    }
                }
            }
            for (ship, true_m) in nearest {
                let told_m = ranges.nearest_m(ship);
                if told_m > true_m {
                    missed.farther.push((t, ship, told_m - true_m));
                }
            }
        }
        missed
    }

    /// Each ship flies so that it is near the middle of the star system in `secs` seconds, and on from there.
    fn fly_through_the_middle(&mut self, secs: f64) {
        for ship in self.ships.clone() {
            let aim = a_place(&mut self.skies.dice, 10_000.0);
            let place = self.skies.rig.world.resource::<RealmRegions>();
            let place = place.stood_place(ship).0;
            let way = aim - place.delta_m(LatticePos::ORIGIN, Tier::Fine);
            self.skies.flies(ship, way / secs);
        }
    }

    /// One tick, with each crew's word. How many pairs it judged.
    fn tick(&mut self) -> usize {
        self.hears();
        self.ranges().judged as usize
    }

    /// One tick, and what the realm says in it beside the older pass's words.
    fn hears(&mut self) -> (Vec<Word>, Vec<Word>) {
        self.skies.goes_on(self.covers);
        for ship in &self.ships {
            inject_bit(&mut self.skies.rig, *ship);
        }
        let words = self.skies.hears();
        self.skies.is_sound();
        words
    }

    /// A gateway opens a window round `ship`: one of its pilots looks out of it.
    fn opens_a_window(&mut self, ship: RealmId) {
        self.skies.opens(GATEWAY, ship);
    }

    /// `ship` rests at `there` from now on.
    fn rests_at(&mut self, ship: RealmId, there: DVec3) {
        let there = LatticePos::from_metres(there, Tier::Fine);
        let mut regions = self.skies.rig.world.resource_mut::<RealmRegions>();
        regions.rest_at(ship, there, vd_core::glam::DQuat::IDENTITY);
    }

    /// `ship` leaves the realm with its crew.
    fn goes(&mut self, ship: RealmId) {
        self.skies.goes(ship);
        self.ships.retain(|other| *other != ship);
        self.skies
            .rig
            .world
            .resource_mut::<ChildLiveness>()
            .0
            .remove(&ship);
    }

    fn ranges(&self) -> &Ranges {
        self.skies.rig.world.resource()
    }

    /// Where `ship` is in this tick.
    fn place(&self, ship: RealmId) -> LatticePos {
        let world = &self.skies.rig.world;
        let book = world
            .resource::<Placements>()
            .0
            .head(OWN_REALM)
            .expect("a book");
        let regions = world.resource::<RealmRegions>();
        regions.child_rows_for(OWN_REALM, book, [ship])[0].1.pos
    }

    /// For how long each looker waits since its last look.
    fn waits(&self) -> Vec<u64> {
        self.ranges().turns().1.into_values().collect()
    }
}

/// ★ G-RANGE-TURNS 1: a tick judges its pairs and one look more, each looker has one turn in each round, and behind the first round each
/// list is the one of the older pass. PREDICTED: 60 ships at one place cost 60 looks of 92 pairs; a tick of 1 000 pairs has 11
/// of them, so a round takes 6 ticks. ★ The first round is longer than the one before it (one tick), and a look in it serves
/// for as long as the round lasts so far: 0, 1, 2 … 5 ticks beside its own.
///
/// **Example.** 60 ships meet at one place, and the realm's computer has time for eleven looks in a tick.
#[test]
fn g_range_turns_1_a_tick_has_its_pairs_and_each_looker_has_its_turn() {
    for kind in [system_kind(), planet_kind()] {
        let mut crowd = Crowd::new(kind, 1_000);
        crowd.comes(60, 1_000.0, 20_000.0);
        let (mut judged, mut serves) = (Vec::new(), Vec::new());
        for _ in 0..30 {
            judged.push(crowd.tick());
            serves.push(crowd.ranges().turns().0);
        }
        // (The stations of the star system are some pairs more, for the ones that see them.)
        assert!(
            judged.iter().all(|n| (600..=1_092).contains(n)),
            "{judged:?}"
        );
        assert_eq!(
            serves[..6],
            [0, 1, 2, 3, 4, 5],
            "while the first round lasts"
        );
        assert!(serves[6..].iter().all(|n| *n == 5), "{serves:?}: behind it");
        assert_eq!(crowd.waits().len(), 60, "lookers with a list");
        assert!(crowd.waits().iter().all(|waits| *waits < 6));
        for ship in &crowd.ships {
            let looker = ObserverId::Child(*ship);
            let list = crowd.ranges().list_of(looker);
            assert_eq!(list, crowd.skies.spec.list_of(looker), "{ship:?}");
            assert!(list.len() >= 60, "it sees the whole crowd");
        }
    }
}

/// ★ G-RANGE-TURNS 2: who comes new waited for ever, so they look first, and the tick is as long as before. Until a looker had its first
/// look nothing is said to its window, and the others keep their lists.
///
/// **Example.** 60 ships are at a place, and 40 more come in one tick. The 40 have their first look in the next four ticks. A window that
/// opened with one of them hears its list then, whole, and no empty one before.
#[test]
fn g_range_turns_2_who_comes_new_looks_first() {
    let mut crowd = Crowd::new(system_kind(), 1_000);
    crowd.comes(60, 1_000.0, 20_000.0);
    for _ in 0..12 {
        crowd.tick();
    }
    let older = crowd.ships.clone();
    let before: Vec<_> = older
        .iter()
        .map(|ship| crowd.ranges().list_of(ObserverId::Child(*ship)))
        .collect();
    crowd.comes(40, 1_000.0, 20_000.0);
    let mut waiting = Vec::new();
    let mut heard = Vec::new();
    for _ in 0..6 {
        let judged = crowd.tick();
        assert!(judged <= 1_132, "{judged} pairs in one tick");
        let ranges = crowd.ranges();
        let newer = crowd.ships[60..].iter();
        let first = newer.map(|ship| {
            let news = ranges.news_for(Lookers::In(*ship));
            (news.is_none(), news.is_some_and(|news| news.whole))
        });
        let first: Vec<_> = first.collect();
        waiting.push(first.iter().filter(|(waits, _)| *waits).count());
        heard.push(first.iter().filter(|(_, whole)| *whole).count());
        for (ship, before) in std::iter::zip(&older, &before) {
            let now = ranges.list_of(ObserverId::Child(*ship));
            assert!(now.is_superset(before), "{ship:?} keeps its list");
        }
    }
    // A look costs 32 + 100 pairs, and some for the stations: eight in a tick.
    assert_eq!(
        waiting,
        [32, 24, 16, 8, 0, 0],
        "who waits for the first look"
    );
    assert_eq!(heard, [8, 8, 8, 8, 8, 0], "who hears a whole list");
}

/// ★ G-RANGE-TURNS 3: nobody who goes on as they are comes into range unseen while a look serves. A look asks so much farther as the two
/// come nearer in that time, by both speeds. PREDICTED red with a look that asks as far as one of a single tick. ★ And
/// G-RANGE-NEAR: what a ship is told of the nearest one that has it in range is never farther than the truth.
///
/// **Example.** Two ships fly at each other with 10 km/s each, and a round takes seven ticks. They are 6 km nearer at the next turn, so
/// this look asks 6 km farther. (Where the round grows meanwhile, the next turn comes later than the look serves for. These
/// ticks are counted here, and nothing is claimed for them: the pace never yields.)
#[test]
fn g_range_turns_3_nobody_comes_into_range_unseen() {
    nobody_comes_unseen(1);
}

/// ★ G-RANGE-TURNS 5 (FOUND by a reader; written before its run): THE SAME WHERE THE REALM'S COMPUTER IS TOO SLOW, and each of its ticks has two or three ticks of
/// the universe in it. A round has as many runs as before. So a look serves for two or three times as long, and each ship flies so much farther in that time.
///
/// PREDICTED on the text before: FAILS (a look counted its runs; the reader found that a ship was near and unseen 1 177 times with two ticks a run, and 2 169 times
/// with three).
///
/// **Example.** Two thousand pilots fight in System 7, and its computer needs the time of three ticks for each of its own. Two ships fly at each other with 10 km/s
/// each, and a round takes seven runs. They are 21 km nearer at the next turn, and not 7 km.
#[test]
fn g_range_turns_5_the_looks_of_a_slow_computer_serve_until_the_next_ones() {
    for covers in [2, 3] {
        nobody_comes_unseen(covers);
    }
}

/// Sixty ships fly through the middle of a star system whose computer looks by turns, with `covers` ticks of the universe in each of its own.
fn nobody_comes_unseen(covers: u64) {
    let mut crowd = Crowd::new(system_kind(), 400);
    crowd.covers = covers;
    let in_m = 9_000.0;
    crowd.comes(60, 60_000.0, in_m);
    crowd.fly_through_the_middle(5.0);
    let ships = crowd.ships.clone();
    let missed = crowd.watches(&ships, in_m, 190 / covers);
    assert!(
        missed.near.len() > 1_000,
        "{} pairs came near",
        missed.near.len()
    );
    assert!(
        missed.serves.values().all(|n| *n >= 4 * covers),
        "the lookers have turns"
    );
    let (overdue, looks) = (missed.overdue, missed.looks);
    assert!(
        overdue * 4 < looks,
        "{overdue} of {looks} looks were overdue"
    );
    assert_eq!(missed.unseen, [], "{covers} ticks in each run");
    assert_eq!(missed.farther, [], "{covers} ticks in each run");
}

/// ★ G-RANGE-TURNS 4: a group that is far away at a look, and in range before the next one, is not passed over. The index counts the way of the
/// ones that fly, and the look counts its own. PREDICTED: 60 lookers cost 92 pairs each, and a tick of 400 pairs has five of them,
/// so a look serves for 11 ticks beside its own; a group with 10 km/s comes 5.5 km nearer in that time.
///
/// **Example.** Sixty pilots stand at a port, and a convoy of 64 ships comes at them with 10 km/s, seen from 9 km on. Who looks while the convoy
/// is 13 km away has it in the list, because it is 7.5 km away at the next turn. The same where the sixty fly and the convoy
/// stands.
#[test]
fn g_range_turns_4_a_group_far_away_is_not_passed_over() {
    let in_m = 9_000.0;
    let narrow = AoiConfig::for_velocity_safe(in_m, 1.0, 1.05, 0.0, 0.05, 3, 0.0);
    let narrow = narrow.expect("a live band");
    let far = DVec3::X * -60_000.0;
    for (lookers_at, others_at) in [(DVec3::ZERO, far), (far, DVec3::ZERO)] {
        let mut crowd = Crowd::new(system_kind(), 400);
        // (No station is here: some are seen from 60 km, and a node with one of them in it is opened by each look.)
        (0..8).for_each(|n| crowd.skies.goes(RealmId::Station(n)));
        crowd.ships = crowd.group(60, lookers_at, narrow);
        let convoy = crowd.group(64, others_at, narrow);
        let flies = if others_at == far {
            convoy.clone()
        } else {
            crowd.ships.clone()
        };
        for ship in flies {
            crowd.skies.flies(ship, DVec3::X * 10_000.0);
        }
        let missed = crowd.watches(&convoy, in_m, 150);
        assert_eq!(missed.near.len(), 60 * 64, "each pair came near");
        assert!(
            missed.serves.values().all(|n| *n >= 11),
            "the lookers have turns"
        );
        let (overdue, looks) = (missed.overdue, missed.looks);
        assert!(
            overdue * 4 < looks,
            "{overdue} of {looks} looks were overdue"
        );
        assert_eq!(missed.unseen, [], "the lookers stand at {lookers_at}");
        assert_eq!(missed.farther, [], "the lookers stand at {lookers_at}");
    }
}

/// ★ G-RANGE-PASSES: whoever goes out of one looker's range and into another one's in the same tick was wanted before and is wanted now, so
/// nobody asks for a start.
///
/// **Example.** Ann's ship and Ben's are 500 km from each other. A shuttle beside Ann's ship is set down beside Ben's. In that tick Ann's list lets
/// it go and Ben's takes it. The realm asks for the shuttle as in the tick before.
#[test]
fn g_range_passes_who_goes_from_one_looker_to_another_is_not_started_again() {
    let mut crowd = Crowd::new(system_kind(), 1_000);
    crowd.comes(2, 10.0, 20_000.0);
    let (ann, ben) = (crowd.ships[0], crowd.ships[1]);
    let ben_at = DVec3::X * 500_000.0;
    crowd.rests_at(ben, ben_at);
    // (With no grace: whoever is out of the range goes in that tick.)
    let band = AoiConfig::for_velocity_safe(20_000.0, 1.0, 2.0, 0.0, 0.05, 0, 0.0);
    let beside = DVec3::Y * 5_000.0;
    let shuttle = crowd.skies.comes(beside, band.expect("a live band"));
    for _ in 0..5 {
        crowd.tick();
    }
    let has = |crowd: &Crowd, looker: RealmId| {
        let list = crowd.ranges().list_of(ObserverId::Child(looker));
        list.contains(&shuttle)
    };
    // (To Ben and back: once the one who lets it go looks first, and once the one who takes it.)
    for (from, to, there) in [(ann, ben, ben_at + beside), (ben, ann, beside)] {
        assert_eq!([has(&crowd, from), has(&crowd, to)], [true, false]);
        crowd.rests_at(shuttle, there);
        let (said, expected) = crowd.hears();
        assert_eq!([has(&crowd, from), has(&crowd, to)], [false, true]);
        assert_eq!(said, expected);
        assert!(!crowd.ranges().is_first_wanted(shuttle));
    }
}

/// ★ G-RANGE-NOBODY: where nobody looks no list stands, and what the ships do meanwhile is known to the next one who looks.
///
/// **Example.** Ann leaves her ship at a port, and for a while nobody is in the star system. A freighter flies off, and another one lands. Ann's ship
/// has a crew again: its first look has the one that landed, and not the one that flew off.
#[test]
fn g_range_nobody_what_ships_do_while_nobody_looks_is_known_to_the_next_look() {
    let mut crowd = Crowd::new(system_kind(), 1_000);
    crowd.comes(1, 10.0, 20_000.0);
    let ann = crowd.ships[0];
    let flies_off = crowd.skies.comes(DVec3::Y * 5_000.0, seen(20_000.0));
    for _ in 0..3 {
        crowd.tick();
    }
    let list = |crowd: &Crowd| crowd.ranges().list_of(ObserverId::Child(ann));
    assert!(list(&crowd).contains(&flies_off));
    crowd.ships.clear();
    crowd
        .skies
        .rig
        .world
        .resource_mut::<ChildLiveness>()
        .0
        .clear();
    crowd.tick();
    assert_eq!(crowd.ranges().pairs(), 0);
    assert_eq!(crowd.ranges().wanted().len(), 0);
    crowd.rests_at(flies_off, DVec3::Y * 900_000.0);
    let lands = crowd.skies.comes(DVec3::Z * 5_000.0, seen(20_000.0));
    crowd.tick();
    crowd.ships.push(ann);
    crowd.tick();
    let now = list(&crowd);
    assert_eq!(
        [now.contains(&lands), now.contains(&flies_off)],
        [true, false]
    );
    let news = crowd.ranges().news_for(Lookers::In(ann));
    assert!(news.expect("it looked").whole, "its first look");
}

/// ★ G-RANGE-NEW: under turns too, a ship that comes is in each list behind one round, one whose place the realm wrote anew is asked for
/// there, and ★ G-RANGE-LEFT: a ship that leaves is in no list in the very tick.
///
/// **Example.** A ship docks in another realm: in that tick nobody's window names it any more, and nobody asks for it.
#[test]
fn g_range_new_and_left_under_turns() {
    let mut crowd = Crowd::new(system_kind(), 1_000);
    crowd.comes(60, 1_000.0, 20_000.0);
    for _ in 0..12 {
        crowd.tick();
    }
    let sees = |crowd: &Crowd, ship: RealmId| {
        let ranges = crowd.ranges();
        let lookers = crowd.ships.iter().filter(|looker| **looker != ship);
        lookers
            .filter(|looker| ranges.list_of(ObserverId::Child(**looker)).contains(&ship))
            .count()
    };
    // A parked ship with nobody inside comes, 60 km away: nobody sees it.
    let far = crowd.skies.comes(DVec3::X * 60_000.0, seen(20_000.0));
    for _ in 0..7 {
        crowd.tick();
    }
    assert_eq!(sees(&crowd, far), 0);
    // It states a reach of 80 km, and each one sees it behind a round.
    let mut regions = crowd.skies.rig.world.resource_mut::<RealmRegions>();
    regions.set_child_reach(far, (Fence(1), UniverseTick(5)), 80_000, 0);
    let mut seen_by = Vec::new();
    for _ in 0..7 {
        crowd.tick();
        seen_by.push(sees(&crowd, far));
    }
    assert!(seen_by.is_sorted() & (seen_by[0] < 60), "{seen_by:?}");
    assert_eq!(seen_by[6], 60, "{seen_by:?}");
    // It flies off to where nobody can see it, and rests there: each one lets it go behind its grace and a round.
    crowd.rests_at(far, DVec3::X * 900_000.0);
    for _ in 0..18 {
        crowd.tick();
    }
    assert_eq!(sees(&crowd, far), 0);
    // One of the crowd leaves the realm.
    let leaver = crowd.ships[30];
    assert_eq!(sees(&crowd, leaver), 59);
    crowd.goes(leaver);
    crowd.tick();
    assert_eq!(sees(&crowd, leaver), 0, "in the very tick");
    let ranges = crowd.ranges();
    assert!(!ranges.wanted().contains(&leaver));
    assert!(
        ranges
            .lookers()
            .all(|looker| looker != ObserverId::Child(leaver))
    );
}

/// ★ G-RANGE-ONCE (HR4): a ship with a crew inside and a window round it is ONE looker. Before, each ship with a pilot stood in the list of the
/// lookers twice, so its work was double, and who left its range was held for half of the grace alone.
///
/// **Example.** Ann sits at the stick of her ship. Her crew's word says that somebody is inside, and her gateway's window says that
/// somebody looks out. Ann's ship looks once in each tick.
#[test]
fn g_range_once_a_ship_with_a_crew_and_a_window_looks_once_in_a_tick() {
    for kind in [system_kind(), planet_kind()] {
        let mut crowd = Crowd::new(kind, 1_000);
        crowd.comes(2, 10.0, 20_000.0);
        let (ann, ben) = (crowd.ships[0], crowd.ships[1]);
        crowd.tick();
        let before = crowd.tick();
        crowd.opens_a_window(ann);
        assert_eq!(
            crowd.tick(),
            before,
            "a window round a crew is no looker more"
        );
        // Ben's ship is out of the range from now on: it is held for the three ticks of its grace, and goes in the fourth one.
        crowd.rests_at(ben, DVec3::X * 50_000.0);
        let has_ben = |crowd: &Crowd| {
            crowd
                .ranges()
                .list_of(ObserverId::Child(ann))
                .contains(&ben)
        };
        let mut held = Vec::new();
        for _ in 0..5 {
            crowd.tick();
            held.push(has_ben(&crowd));
        }
        assert_eq!(held, [true, true, true, false, false]);
    }
}

/// ★ G-RANGE-ONE-ORDER: a window's word names the ones that went in the order of the realms, whether they left the realm or the range.
///
/// **Example.** In one tick a ship with a high number docks in another realm, and one with a low number is out of range. The word names the
/// low number first.
#[test]
fn g_range_one_order_a_window_hears_who_went_in_the_order_of_the_realms() {
    let mut crowd = Crowd::new(system_kind(), 1_000);
    crowd.comes(3, 10.0, 20_000.0);
    let (looker, low, high) = (crowd.ships[0], crowd.ships[1], crowd.ships[2]);
    assert!(low < high);
    crowd.opens_a_window(looker);
    crowd.tick();
    crowd.rests_at(low, DVec3::X * 50_000.0);
    for _ in 0..3 {
        crowd.tick();
    }
    crowd.goes(high);
    let (said, expected) = crowd.hears();
    assert_eq!(said, expected);
    let both = format!("removed: {:?}", [low, high]);
    let hears = said.iter().filter(|word| word.2.contains(&both));
    assert_eq!(hears.count(), 1, "{said:?}");
}

/// ★ The counts hold in random star systems under turns too (`Ranges::is_wrong` at each tick, a mark or a row that stands): ships come and
/// go, fly, rest, stand on ramps and change their reach, players change their gateways, windows open and close, and the realm's
/// table is planted anew.
#[test]
fn the_counts_hold_under_turns() {
    let mut waited = 0;
    for seed in 0..40 {
        let mut skies = Skies::new(1_000 + seed, planet_kind());
        let pace = Ranges::with_pace(HZ * (100 + 20 * seed as usize));
        skies.rig.world.insert_resource(pace);
        for _ in 0..150 {
            skies.next_tick();
            skies.ships_do();
            skies.lookers_do();
            skies.hears();
            skies.is_sound();
            waited += u64::from(skies.rig.world.resource::<Ranges>().waiting > 0);
        }
        let moving = skies.rig.world.resource::<MovingChildren>().children();
        assert!(moving.count() < 20, "seed {seed}");
    }
    assert!(waited > 2_000, "{waited} ticks in which somebody waits");
}
