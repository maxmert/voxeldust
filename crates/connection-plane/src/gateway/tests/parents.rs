//! THE BOOK OF PARENTS BY ITSELF (the physics track's F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (a)).
//!
//! Owns: the gates of the book's own rules (which word is the stronger one, what a crossing teaches, what is let go and
//! what is asked for), and the gates of the beat that asks.
//!
//! Does NOT own: where a player stands behind the words of a crossing (`chains.rs`).

use super::chains::{asked_heads, asked_keys, hull, note, place};
use super::*;
use vd_core::worldgen::GALAXY;

const SYSTEM: RealmId = RealmId::System(7);
/// A star system that the boot does not name.
const FAR: RealmId = RealmId::System(9_999);
/// The computers of the realms in these gates.
const GALAXY_NODE: NodeId = NodeId(1_001);
const HULL_NODE: NodeId = NodeId(1_002);

/// A book that booted with the universe, the galaxy and System 7.
fn booted() -> Parents {
    let mut parents = Parents::default();
    parents.stand(&[RealmId::Universe, GALAXY, SYSTEM]);
    parents
}

/// ★ THE STRONGER WORD STANDS: the path of a stored home, a crossing, the orchestrator's note, the world itself.
///
/// **Example.** An account's home is a bed in a hull that was parked in System 7. The hull is in System 8 now, and the
/// orchestrator said so. The next login there changes nothing of where the hull stands.
#[test]
fn a_weaker_word_never_moves_a_realm_that_a_stronger_one_placed() {
    let (hull, now) = (hull(1), TickId(10));
    let stands = |parents: &Parents| parents.chain(hull).realms;
    let mut parents = booted();
    parents.stored(&place(&[RealmId::Universe, GALAXY, SYSTEM, hull]), now);
    assert_eq!(stands(&parents), [RealmId::Universe, GALAXY, SYSTEM, hull]);
    // A crossing out of the galaxy says better.
    parents.came(hull, GALAXY, now);
    assert_eq!(stands(&parents), [RealmId::Universe, GALAXY, hull]);
    parents.stored(&place(&[RealmId::Universe, GALAXY, SYSTEM, hull]), now);
    assert_eq!(stands(&parents), [RealmId::Universe, GALAXY, hull]);
    // The note says better still, and an older note does not.
    let other = place(&[RealmId::Universe, GALAXY, RealmId::System(8), hull]);
    let at = |tick| UniverseTick(tick);
    let moved = parents.moved(&other, HULL_NODE, at(50), now);
    assert_eq!(moved, (Some(RealmId::System(8)), Heard::Moves));
    let same = parents.moved(&other, HULL_NODE, at(50), now);
    assert_eq!(same, (Some(RealmId::System(8)), Heard::Same));
    let older = place(&[RealmId::Universe, GALAXY, hull]);
    let late = parents.moved(&older, GALAXY_NODE, at(49), now);
    assert_eq!(late, (Some(GALAXY), Heard::Weaker));
    parents.came(hull, GALAXY, now);
    let stood = [RealmId::Universe, GALAXY, RealmId::System(8), hull];
    assert_eq!(stands(&parents), stood);
    // The note named the computer of the realm round the hull too, and the path the star system, which the world holds.
    assert_eq!(parents.served_by(HULL_NODE), Some(RealmId::System(8)));
    parents.came(RealmId::System(8), SYSTEM, now);
    assert_eq!(stands(&parents), stood, "no crossing moves a star system");
    // The path of a stored home names a star system for good too, also where the boot did not know it.
    let far = [RealmId::Universe, GALAXY, FAR];
    parents.stored(&place(&far), now);
    parents.came(FAR, SYSTEM, now);
    assert_eq!(parents.chain(FAR).realms, far);
}

/// ★ G-NOTE-SINCE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide run of the stories; written before the cure):
/// THE BOOK KNOWS SINCE WHEN THE NOTES SAY THAT A HULL STANDS WHERE IT IS. The orchestrator says a place again behind its restart and as
/// the answer to a question, and each such note names its own tick.
/// - No note: nothing. A player's crossing alone says no tick.
/// - The first note of a stay counts, and not one that says the same place again. PREDICTED on the text before: FAILS (it says tick 60).
/// - Another place: the tick of that note. An older note changes nothing, and neither does one that comes back to an older place late.
/// - ★ ADDED with G-NOTE-THEN: it knows the stays before, for a picture of a tick before. Of a tick before all of them it knows nothing, and it
///   remembers four.
///
/// **Example.** A shuttle flies out of a carrier into the galaxy at tick 50. At tick 60 the orchestrator starts again and says where each
/// ship is. The shuttle is in the galaxy since tick 50.
#[test]
fn g_note_since_the_first_note_of_a_stay_counts() {
    let (hull, now) = (hull(1), TickId(10));
    let mut parents = booted();
    let at = |parents: &Parents, at: u64| {
        let noted = parents.noted(hull, UniverseTick(at));
        noted.map(|went| (went.into, went.since.0))
    };
    assert_eq!(at(&parents, 100), None);
    parents.came(hull, SYSTEM, now);
    assert_eq!(at(&parents, 100), None);
    let says = |parents: &mut Parents, round: &[RealmId], tick: u64| {
        let path = [&[RealmId::Universe, GALAXY], round, &[hull]].concat();
        let _ = parents.moved(&place(&path), HULL_NODE, UniverseTick(tick), now);
        at(parents, 100)
    };
    let inside = &[SYSTEM][..];
    assert_eq!(says(&mut parents, inside, 40), Some((SYSTEM, 40)));
    assert_eq!(says(&mut parents, &[], 50), Some((GALAXY, 50)));
    assert_eq!(says(&mut parents, &[], 60), Some((GALAXY, 50)));
    assert_eq!(says(&mut parents, inside, 55), Some((GALAXY, 50)));
    assert_eq!(says(&mut parents, inside, 70), Some((SYSTEM, 70)));
    let first = Some((SYSTEM, 40));
    let then = [39, 40, 49].map(|tick| at(&parents, tick));
    assert_eq!(
        then,
        [None, first, first],
        "nobody said where it was before"
    );
    let second = Some((GALAXY, 50));
    assert_eq!([50, 69].map(|tick| at(&parents, tick)), [second; 2]);
    let _ = says(&mut parents, &[], 80);
    let _ = says(&mut parents, inside, 90);
    let then = [49, 50].map(|tick| at(&parents, tick));
    assert_eq!(then, [None, second], "four stays are known");
}

/// ★ WHAT A CROSSING TEACHES: the way in names the realm that the player came from. The way out, a way that can be one
/// because nobody said what is round the realm that the player left, and a word about the realm itself teach nothing. A
/// star system never stands in a hull, also where every word about the hull is in.
///
/// **Example.** A hull flew from System 7 to a far star, and the note of the flight was lost. A passenger walks out of the
/// hull at that star. The book holds the hull in System 7 still, and it does not put the far star into the hull.
#[test]
fn a_crossing_names_a_parent_only_on_the_way_in() {
    let now = TickId(10);
    let mut parents = booted();
    let boot = parents.len();
    parents.came(GALAXY, SYSTEM, now); // out of the system
    parents.came(hull(1), hull(1), now); // the realm itself
    parents.came(hull(2), hull(1), now); // nobody said what is round the first hull
    parents.came(FAR, hull(1), now);
    parents.came(FAR, RealmId::Planet(5), now); // nor what is round that planet
    assert_eq!(parents.len(), boot);
    parents.came(hull(1), SYSTEM, now);
    let inside = [RealmId::Universe, GALAXY, SYSTEM, hull(1)];
    assert_eq!(parents.chain(hull(1)).realms, inside);
    parents.came(SYSTEM, hull(1), now); // out of the hull again
    assert_eq!(parents.chain(SYSTEM).realms, inside[..3]);
    parents.came(FAR, hull(1), now); // a star system stands in no hull
    assert_eq!(parents.chain(FAR).realms, [FAR]);
    parents.came(FAR, GALAXY, now);
    parents.came(RealmId::Planet(5), FAR, now);
    let planet = [RealmId::Universe, GALAXY, FAR, RealmId::Planet(5)];
    assert_eq!(parents.chain(RealmId::Planet(5)).realms, planet);
}

/// ★ A CHAIN THAT ENDS OPEN, and what a picture does with it: a chain of one unknown hull is covered by no count of
/// windows, and it waits for the name of the realm round it as soon as its own window shows it. Two words that name each
/// other's realm end the chain too.
#[test]
fn a_chain_ends_open_where_no_word_says_what_stands_round_it() {
    let now = TickId(10);
    let mut parents = booted();
    let open = parents.chain(hull(1));
    assert_eq!((open.realms.clone(), open.is_open), (vec![hull(1)], true));
    let facts = |chain: &Chain, windows| {
        let covered = chain.is_covered_by(windows);
        (covered, chain.waits_for_a_name(windows))
    };
    assert_eq!(
        [0, 1, 2].map(|n| facts(&open, n)),
        [(false, false), (false, true), (false, true)]
    );
    let whole = parents.chain(SYSTEM);
    assert!(!whole.is_open);
    assert_eq!(
        [2, 3].map(|n| facts(&whole, n)),
        [(false, false), (true, false)]
    );
    // Two hulls that each stand in the other one (each word is wrong, or late).
    let _ = parents.moved(&place(&[hull(1), hull(2)]), HULL_NODE, UniverseTick(5), now);
    let _ = parents.moved(&place(&[hull(2), hull(1)]), SHARD, UniverseTick(6), now);
    let ring = parents.chain(hull(1));
    assert_eq!((ring.realms, ring.is_open), (vec![hull(2), hull(1)], true));
}

/// ★ G-WAY-BACK, THE BOOK (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 15; written before its run): the old
/// ways up of a hull. A hull with a small ship in its bay flies from System 7 into the galaxy, on into System 8, and back
/// into the galaxy. Each realm that it left is a way up for it and for the ship, but for the one that it stands in now. A way
/// ends where the gateway says so, and by its age. Two words that contradict each other make no way.
///
/// **Example.** A pilot flies out of System 7 and turns back at once. While the gateway waits for the new word, the pilot's
/// sky goes on by the word that is there.
#[test]
fn g_way_back_the_old_ways_up_go_with_the_ones_who_are_aboard() {
    let (own, small, now) = (hull(1), hull(2), TickId(10));
    let system_8 = RealmId::System(8);
    let mut parents = booted();
    parents.stored(&place(&[RealmId::Universe, GALAXY, system_8]), now);
    let flies = |parents: &mut Parents, round: &[RealmId], at: u64| {
        let path = [&[RealmId::Universe, GALAXY], round, &[own]].concat();
        let (_, heard) = parents.moved(&place(&path), HULL_NODE, UniverseTick(at), TickId(at));
        heard
    };
    let ways = |parents: &Parents, of: RealmId| -> Vec<Vec<RealmId>> {
        let ways = parents.before(&parents.chain(of)).into_iter();
        ways.map(|way| way.realms).collect()
    };
    assert_eq!(flies(&mut parents, &[SYSTEM], 50), Heard::Moves);
    parents.came(small, own, now);
    assert_eq!(
        ways(&parents, own),
        Vec::<Vec<RealmId>>::new(),
        "it left nothing yet"
    );
    let through = |round: &[RealmId], aboard: &[RealmId]| {
        [&[RealmId::Universe, GALAXY], round, aboard].concat()
    };
    // Out into the galaxy, and the same word again.
    assert_eq!(flies(&mut parents, &[], 60), Heard::Moves);
    assert_eq!(flies(&mut parents, &[], 60), Heard::Same);
    assert_eq!(ways(&parents, own), [through(&[SYSTEM], &[own])]);
    assert_eq!(ways(&parents, small), [through(&[SYSTEM], &[own, small])]);
    assert!(
        ways(&parents, SYSTEM).is_empty(),
        "System 7 itself stands where it stood"
    );
    // On into System 8: two ways are left behind.
    flies(&mut parents, &[system_8], 63);
    let both = [through(&[], &[own]), through(&[SYSTEM], &[own])];
    assert_eq!(
        BTreeSet::from_iter(ways(&parents, own)),
        BTreeSet::from(both)
    );
    // Back into the galaxy: that one is no old way any more.
    flies(&mut parents, &[], 66);
    let both = [through(&[system_8], &[own]), through(&[SYSTEM], &[own])];
    assert_eq!(
        BTreeSet::from_iter(ways(&parents, own)),
        BTreeSet::from(both)
    );
    // The gateway says that the way through System 8 is over; then the other one is too old.
    parents.end_the_old_ways(|_, realm, left| (realm, left) == (own, system_8));
    assert_eq!(ways(&parents, own), [through(&[SYSTEM], &[own])]);
    let (asks, all) = (
        asks(),
        BTreeSet::from([RealmId::Universe, GALAXY, own, small]),
    );
    let end = 60 + asks.place_life_ticks;
    let nobody_holds = |_, _| false;
    parents.let_go(&all, nobody_holds, TickId(end), &asks);
    assert_eq!(ways(&parents, own).len(), 1);
    parents.let_go(&all, nobody_holds, TickId(end + 1), &asks);
    assert!(ways(&parents, own).is_empty());
    parents.end_the_old_ways(|_, realm, left| panic!("no way is left: {realm:?} {left:?}"));
    // The bay's door shuts on a wrong word: the hull stands in the small ship, and then the ship in the hull again.
    let wrong = place(&[RealmId::Universe, GALAXY, small, own]);
    let _ = parents.moved(&wrong, HULL_NODE, UniverseTick(70), TickId(end + 2));
    let right = place(&[RealmId::Universe, GALAXY, own, small]);
    let _ = parents.moved(&right, HULL_NODE, UniverseTick(71), TickId(end + 2));
    assert!(
        ways(&parents, own).is_empty(),
        "the ship in the hull is no way up"
    );
    assert_eq!(ways(&parents, small), [through(&[], &[small])]);
}

/// ★ G-PARENT-LETS-GO: WHAT NOBODY NAMES LEAVES, after the life of a hand-over's rows (256 ticks at the default deadlines,
/// ★ 1 280 where the cluster drives its hand-overs again each 40 ticks: a review's finding); the boot's own realms and
/// what a chain names stay, also where a word says them again.
///
/// **Example.** Fifty ships land in an hour, and nobody aboard plays any more. Before, the gateway kept the tick of each
/// ship's newest note for ever.
#[test]
fn g_parent_lets_go_what_no_chain_names_leaves_after_the_life_of_a_hand_overs_rows() {
    let saga = vd_sim::saga::SagaTuning {
        redrive_deadline_ticks: 40,
        abort_deadline_ticks: 200,
    };
    for (asks, life) in [(asks(), 256), (AskTuning::derive(&saga), 1_280)] {
        lets_go(&asks, life);
    }
}

fn lets_go(asks: &AskTuning, life: u64) {
    let mut parents = booted();
    let boot = parents.len();
    for n in 0..50 {
        let at = place(&[RealmId::Universe, GALAXY, SYSTEM, hull(n)]);
        let _ = parents.moved(&at, SHARD, UniverseTick(5), TickId(100));
        parents.is_served(hull(n), NodeId(2_000 + u64::from(n)), TickId(100));
    }
    let named = BTreeSet::from([RealmId::Universe, GALAXY, SYSTEM, hull(7)]);
    let heads = BTreeMap::from([(hull(7), NodeId(2_007)), (hull(8), NodeId(3_000))]);
    let holds = |node, realm| heads.get(&realm) == Some(&node);
    parents.let_go(&named, holds, TickId(100 + life), asks);
    assert_eq!(parents.len(), boot + 50, "a hand-over can still read them");
    parents.let_go(&named, holds, TickId(100 + life + 1), asks);
    assert_eq!(parents.len(), boot + 1);
    let aboard = [RealmId::Universe, GALAXY, SYSTEM, hull(7)];
    assert_eq!(parents.chain(hull(7)).realms, aboard);
    // The computer of the hull that somebody stands in is known still; the one that another computer replaced is not.
    assert_eq!(parents.served_by(NodeId(2_007)), Some(hull(7)));
    assert_eq!(parents.served_by(NodeId(2_008)), None);
    // Nobody is anywhere for some hours: the world that the gateway booted with stands.
    let world = test_world().lowered();
    let mut parents = Parents::of_world(world.regions());
    parents.let_go(&BTreeSet::new(), holds, TickId(1_000_000), asks);
    assert_eq!(parents.len(), world.regions().len());
    assert!(!parents.chain(SYSTEM).is_open);
    // A stored home in a hull that nobody boards says the boot's own realms again: the hull leaves, and they stay.
    parents.stored(
        &place(&[RealmId::Universe, GALAXY, SYSTEM, hull(1)]),
        TickId(1_000_000),
    );
    assert_eq!(parents.len(), world.regions().len() + 1);
    parents.let_go(&BTreeSet::new(), holds, TickId(2_000_000), asks);
    assert_eq!(parents.len(), world.regions().len());
    assert!(!parents.chain(SYSTEM).is_open);
}

/// ★ WHOSE PLACE A BEAT ASKS FOR: the driven realms that no note named, at once and at most 32 of them, and a tenth of
/// all of them in turn, so that in ten beats each one had its turn. What the world itself holds is never asked for. ★ Where
/// nobody answers, the next beat goes on with the others that no note named (a review's finding: before, each beat asked
/// for the same 32).
///
/// **Example.** Forty new ships fly out in one minute, and the notes of all of them are lost. Within two beats the gateway
/// asks for each of the forty.
#[test]
fn a_beat_asks_for_the_places_that_no_note_named_and_for_a_tenth_of_the_others() {
    let mut parents = booted();
    let asks = asks();
    let mut named = BTreeSet::from([RealmId::Universe, GALAXY, SYSTEM]);
    assert_eq!(parents.turn(&named, &asks), []);
    named.extend((0..40).map(hull));
    let keys = |hulls: std::ops::Range<u32>| -> BTreeSet<DirectoryKey> {
        hulls
            .filter_map(|n| DirectoryKey::exterior_of(hull(n)))
            .collect()
    };
    let beat = |parents: &mut Parents| -> BTreeSet<DirectoryKey> {
        parents.turn(&named, &asks).into_iter().collect()
    };
    // The first 32 that no note named, and in turn the first four of all, which are among them.
    let first = beat(&mut parents);
    assert_eq!(first, keys(0..32));
    // A beat in which nobody is in a hull keeps both places in the rounds.
    assert_eq!(parents.turn(&BTreeSet::new(), &asks), []);
    let second = beat(&mut parents);
    assert_eq!(second, &keys(32..40) | &keys(0..24));
    for n in 0..40 {
        let at = place(&[SYSTEM, hull(n)]);
        let _ = parents.moved(&at, SHARD, UniverseTick(5), TickId(100));
    }
    let asked: Vec<DirectoryKey> = (0..10).flat_map(|_| parents.turn(&named, &asks)).collect();
    let all: BTreeSet<DirectoryKey> = (0..40)
        .filter_map(|n| DirectoryKey::exterior_of(hull(n)))
        .collect();
    assert_eq!(
        (asked.len(), asked.into_iter().collect::<BTreeSet<_>>()),
        (40, all)
    );
}

/// ★ WHOSE PLACE A PLAYER ASKS FOR: 40 star systems that nobody placed hold a player each. A beat takes 32 of them, and the
/// next beat goes on with the other eight, so each one has its turn also while nobody answers. A chain that ends closed,
/// and one that ends open at a hull, which has a key of its own, are not among them.
#[test]
fn a_beat_asks_by_a_player_for_the_realms_that_nothing_drives_and_nobody_placed() {
    let mut parents = booted();
    let asks = asks();
    let far = |n: u64| RealmId::System(10_000 + n);
    let others = [parents.chain(SYSTEM), parents.chain(hull(1))];
    assert_eq!(parents.open_turn(&others, &asks), BTreeSet::new());
    let open = (0..40).map(|n| parents.chain(far(n)));
    let chains: Vec<Chain> = open.chain(others).collect();
    let first = parents.open_turn(&chains, &asks);
    assert_eq!(first, (0..32).map(far).collect());
    let second = parents.open_turn(&chains, &asks);
    assert_eq!(second, (32..40).chain(0..24).map(far).collect());
}

/// ★ G-PARENT-WRONG (a review's finding; written before its run): A CROSSING ALONE PLACED A REALM THAT NOTHING DRIVES, and
/// it placed it wrong. A player who is there asks at each beat until a path names the realm, also from a hull that is
/// parked in it; after that nobody asks. PREDICTED on the text before: FAILS at the first ask (the chain is not open, so
/// nobody ever asked).
///
/// **Example.** A pilot flies out of the galaxy into System 9 999 and at once down to its planet, and the word of the star
/// system's computer is lost. The gateway stands the planet in the galaxy, and the pilot sees no star.
#[test]
fn g_parent_wrong_a_realm_that_only_a_crossing_placed_is_asked_for_until_a_path_names_it() {
    let mut parents = booted();
    let (asks, now) = (asks(), TickId(10));
    let planet = RealmId::Planet(5);
    parents.came(planet, GALAXY, now);
    let _ = parents.moved(&place(&[planet, hull(1)]), HULL_NODE, UniverseTick(5), now);
    // (The note about the hull began at the planet, so it said nothing of what is round the planet.)
    let wrong = [RealmId::Universe, GALAXY, planet];
    assert_eq!(parents.chain(planet).realms, wrong);
    let chains = |parents: &Parents| [planet, hull(1), SYSTEM].map(|realm| parents.chain(realm));
    let by_a_player = BTreeSet::from([planet, hull(1)]);
    assert_eq!(parents.open_turn(&chains(&parents), &asks), by_a_player);
    assert_eq!(parents.open_turn(&chains(&parents), &asks), by_a_player);
    let right = [RealmId::Universe, GALAXY, FAR, planet];
    let _ = parents.moved(&place(&right), HULL_NODE, UniverseTick(6), now);
    assert_eq!(parents.chain(planet).realms, right);
    assert_eq!(parents.open_turn(&chains(&parents), &asks), BTreeSet::new());
}

/// ★ G-PARENT-UNHEARD IN A CROWD: three players in each of 40 far star systems, and one login that waits for its attach. A
/// beat asks for one player of each of 32 star systems, and never for the login. ★ The next beat asks by the next player
/// (a review's finding): the directory's record of one player can name a computer that left, and then that player's key
/// gets no answer. PREDICTED on the text before: FAILS at the second beat (the first player of each asked again).
///
/// ★ F8-17b, rule (m): and the same beats of the same moments ask by the same players where one tick of the gateway covers a whole beat. PREDICTED on
/// the text before it: FAILS there at the second beat (the turn counted the gateway's ticks).
#[test]
fn g_parent_unheard_crowd_one_player_of_each_star_system_asks() {
    for slow in [1, window_keepalive_cadence(&config())] {
        one_player_of_each_star_system_asks(slow);
    }
}

/// The gate's three beats at a gateway whose ticks cover `slow` periods each.
fn one_player_of_each_star_system_asks(slow: u64) {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let far = |n: u128| RealmId::System(10_000 + u64::try_from(n).expect("a small number"));
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let _ = sessions.by_session.remove(&session);
    for n in 0..120u128 {
        let mut player = active_session();
        player.realm = Some(far(n / 3));
        player.phase = SessionPhase::Active {
            entity: EntityId(0x9_000 + n),
        };
        let _ = sessions.by_session.insert(SessionId(0x1_0000 + n), player);
    }
    let mut waits = active_session();
    waits.realm = Some(far(0));
    waits.phase = SessionPhase::AwaitingAttach;
    let _ = sessions.by_session.insert(SessionId(1), waits);
    let beat = window_keepalive_cadence(&config());
    let mut asked = |at: u64| {
        let own = at * beat;
        set_tick(&mut rig, own / slow);
        let mut clock = rig.world.resource_mut::<ClockSample>();
        (clock.passed, clock.hung) = (slow, own - own / slow);
        asked_keys(&rig.tick(vec![]))
    };
    let players = |of: std::ops::Range<u128>, nth: u128| {
        of.map(move |n| DirectoryKey::Entity(EntityId(0x9_000 + 3 * n + nth)))
    };
    // The third beat goes on where the first one ended, and each beat asks by another player.
    assert_eq!(asked(3), players(0..32, 0).collect::<Vec<_>>());
    let next = players(0..24, 1).chain(players(32..40, 1));
    assert_eq!(asked(4), next.collect::<Vec<_>>());
    let last = players(0..16, 2).chain(players(24..40, 2));
    assert_eq!(asked(5), last.collect::<Vec<_>>());
}

/// ★ G-PARENT-OPEN and G-PARENT-HEALS at the gateway itself: a player stands in a hull that no word placed. The next beat
/// asks for the hull's place, and the note that answers closes the chain. Later the hull leaves System 7 while the cable
/// to the orchestrator is cut, and the note is lost: within ten beats the gateway asks again, and the hull stands in the
/// galaxy.
///
/// **Example.** A pilot flies out of a star system in the minute in which the cable is cut. The star that the hull left
/// stays in the sky for five seconds after the cut, and not until the hull's next crossing.
#[test]
fn g_parent_heals_a_lost_note_is_asked_for_again() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let held = sessions.by_session.get_mut(&session).expect("a player");
    held.realm = Some(hull(1));
    let beat = window_keepalive_cadence(&config());
    set_tick(&mut rig, beat);
    let sent = rig.tick(vec![]);
    let exterior = DirectoryKey::exterior_of(hull(1)).expect("a hull has one");
    assert_eq!(
        asked_keys(&sent),
        [exterior],
        "nobody said where the hull stands"
    );
    let inside = [RealmId::Universe, GALAXY, SYSTEM, hull(1)];
    let _ = rig.tick(vec![note(&inside, SHARD, 100)]);
    assert_eq!(chain_of(&rig, session), inside);
    // One driven realm is a tenth of itself: each beat asks for it.
    set_tick(&mut rig, 2 * beat);
    let sent = rig.tick(vec![]);
    assert_eq!(asked_keys(&sent), [exterior]);
    let _ = rig.tick(vec![note(
        &[RealmId::Universe, GALAXY, hull(1)],
        GALAXY_NODE,
        300,
    )]);
    assert_eq!(
        chain_of(&rig, session),
        [RealmId::Universe, GALAXY, hull(1)]
    );
}

/// ★ G-PARENT-PAUSE (a review's finding; written before its run): A PAUSE FORGETS NOTHING ROUND A PLAYER. The last word
/// about the pilot's hull is a minute old when all sessions of the gateway pause. The beats of the pause ask for nothing,
/// and when the session goes on, its chain is whole, and the computers round the hull are known. PREDICTED on the text
/// before: FAILS (the first beat of the pause let go of the hull, and the chain was the hull alone). ★ F8-16a: the pilot
/// also sees a planet from afar whose computer nobody named yet. A beat of a player who plays asks who holds the planet, the
/// galaxy, System 7 and the universe, and where the hull stands; a beat of the pause asks for the session's own head alone.
///
/// **Example.** The cable between the gateway and the orchestrator is out for five seconds. When it is back, the pilot
/// still sees System 7 round the hull; before, the star and the planets were gone for some seconds.
#[test]
fn g_parent_pause_a_paused_player_finds_the_realms_round_them_again() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let inside = [RealmId::Universe, GALAXY, SYSTEM, hull(1)];
    let _ = rig.tick(vec![note(&inside, SHARD, 100)]);
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    sessions.realm_heads.is_given(hull(1), HULL_NODE);
    sessions.realm_heads.is_given(hull(2), GALAXY_NODE);
    let held = sessions.by_session.get_mut(&session).expect("a player");
    held.realm = Some(hull(1));
    let planet = RealmId::Planet(10);
    held.shadow = session_drawing(hull(1), &[planet]).shadow;
    know_the_grounds(held, &BTreeMap::from([(planet, [1, 1])]));
    let beat = window_keepalive_cadence(&config());
    let asks = |rig: &mut Rig, beats: u64| {
        set_tick(rig, beats * beat);
        let sent = rig.tick(vec![]);
        let asked = asked_heads(&sent).filter(|key| !matches!(key, DirectoryKey::Session(_)));
        asked.collect::<BTreeSet<DirectoryKey>>()
    };
    let round = [RealmId::Universe, GALAXY, SYSTEM, planet].map(DirectoryKey::Realm);
    let exterior = DirectoryKey::exterior_of(hull(1));
    let round: BTreeSet<DirectoryKey> = round.into_iter().chain(exterior).collect();
    assert_eq!(asks(&mut rig, 2), round);
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let held = sessions.by_session.get_mut(&session).expect("a player");
    let plays = held.phase.clone();
    let entity = EntityId(77);
    held.phase = SessionPhase::SelfFenced { entity };
    let open = |rig: &Rig| -> Vec<WindowId> {
        let sessions = rig.world.resource::<GatewaySessions>();
        sessions.windows.all().map(|(id, _)| id).collect()
    };
    let before = open(&rig);
    assert_ne!(before, []);
    for n in 0..4 {
        let asked = asks(&mut rig, 30 + n);
        assert!(asked.is_empty(), "a paused player asks for {asked:?}");
        assert_eq!(open(&rig), before, "the windows of a paused player stay");
    }
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let held = sessions.by_session.get_mut(&session).expect("a player");
    held.phase = plays;
    let heads = [hull(1), hull(2)].map(|realm| sessions.realm_heads.of(realm).is_some());
    assert_eq!(heads, [true, false], "nobody stands in the second hull");
    assert_eq!(sessions.parents.served_by(SHARD), Some(SYSTEM));
    assert_eq!(chain_of(&rig, session), inside);
}

/// ★ G-PARENT-CROWD: A NOTE ABOUT A HULL WITH A THOUSAND PASSENGERS CHANGES ONE ENTRY, and a pass reads one chain for all
/// of them.
#[test]
fn g_parent_crowd_a_thousand_passengers_of_one_hull_are_one_chain() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![note(
        &[RealmId::Universe, GALAXY, SYSTEM, hull(1)],
        SHARD,
        100,
    )]);
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    for n in 0..1_000u128 {
        let mut passenger = active_session();
        passenger.realm = Some(hull(1));
        let _ = sessions
            .by_session
            .insert(SessionId(0x1_0000 + n), passenger);
    }
    let _ = sessions.by_session.remove(&session);
    let chains = sessions.chains(Session::has_a_picture);
    assert_eq!(chains.len(), 1);
    assert_eq!(
        chains[0].realms,
        [RealmId::Universe, GALAXY, SYSTEM, hull(1)]
    );
    let away = [RealmId::Universe, GALAXY, hull(1)];
    let _ = rig.tick(vec![note(&away, GALAXY_NODE, 110)]);
    let sessions = rig.world.resource::<GatewaySessions>();
    let last = SessionId(0x1_0000 + 999);
    assert_eq!(sessions.lineage_of(last), away);
    assert_eq!(
        (
            rig.stats().exterior_moves_applied,
            rig.stats().exterior_moves_new_parent
        ),
        (2, 2)
    );
}
