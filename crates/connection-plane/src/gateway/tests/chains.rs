//! WHERE A PLAYER STANDS (the physics track's F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (a)): the chain of
//! realms round a player, read at the gateway behind the words that make it.
//!
//! Owns: the gates of the chain that speak to the gateway in the words of its shards and of the orchestrator alone. The
//! same text runs on the gateway before F8-15e, where the red ones say so.
//!
//! Does NOT own: the book of parents by itself (`parents.rs`).

use super::*;
use vd_core::entity_kind::EntityKind;
use vd_core::realm_path::RealmPath;
use vd_core::worldgen::{GALAXY, level_of};

/// The computer of the galaxy, and one more.
const GALAXY_NODE: NodeId = NodeId(1_001);

/// The `n`th hull.
pub(super) fn hull(n: u32) -> RealmId {
    RealmId::Ship(hull_entity(n))
}

fn hull_entity(n: u32) -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, u64::from(n), 0)
}

/// The place that a path of realms names, from the outermost one down.
pub(super) fn place(realms: &[RealmId]) -> RealmCoord {
    let levels = realms.iter().map(|realm| level_of(*realm)).collect();
    RealmCoord::from_path(RealmPath::from_levels(levels)).expect("a path has a leaf")
}

/// The orchestrator's note: the last realm of `realms` stood in the one before at the tick `at`, and `parent_node`
/// serves that one.
pub(super) fn note(realms: &[RealmId], parent_node: NodeId, at: u64) -> Inbound {
    let note = vd_wire::intershard::ExteriorMoved {
        child: place(realms),
        parent_node,
        at: UniverseTick(at),
    };
    wire(ORCH, MsgClass::Saga, &InterShardFlow::ExteriorMoved(note))
}

/// The word of the shard `from` for the login's player: it holds the player in the realm of `frame`.
fn word(from: NodeId, session: SessionId, frame: FrameRef) -> Inbound {
    let word = ShardToGateway::SubscriptionReady {
        session,
        entity: LOGIN_PLAYER,
        frame,
        realm_fence: Fence(5),
    };
    wire(from, MsgClass::Control, &word)
}

/// The frame of the `n`th hull.
fn in_hull(n: u32) -> FrameRef {
    FrameRef::ShipLocal {
        ship: hull_entity(n),
    }
}

/// The windows that the gateway holds open on what stands in whom: each child with the computer that it asks.
fn child_windows(rig: &Rig) -> BTreeSet<(NodeId, RealmId)> {
    let sessions = rig.world.resource::<GatewaySessions>();
    let held = sessions.windows.all();
    let child = |scope| match scope {
        WindowScope::Child(child) => Some(child),
        WindowScope::Occupants => None,
    };
    held.filter_map(|(_, window)| Some((window.shard(), child(window.scope())?)))
        .collect()
}

/// ★ G-PARENT-NOTE-FIRST: A PASSENGER WHO COMES AFTER THE NOTE STANDS WHERE THE HULL IS NOW. The hull flies out of System 7,
/// and the note reaches the gateway before the word of the passenger who walks in.
///
/// PREDICTED on the text before F8-15e: FAILS, the hull stands under System 7.
///
/// **Example.** A pilot flies away from a star with the door open, and a friend jumps in at the last moment. The friend
/// sees the galaxy round the hull. Before, the friend's sky was the one of the star that the hull had left, until the
/// hull crossed again.
#[test]
fn g_parent_note_first_a_passenger_who_comes_after_the_note_stands_where_the_hull_is() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![note(
        &[RealmId::Universe, GALAXY, hull(1)],
        GALAXY_NODE,
        100,
    )]);
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    assert_eq!(
        chain_of(&rig, session),
        [RealmId::Universe, GALAXY, hull(1)]
    );
    assert!(child_windows(&rig).contains(&(GALAXY_NODE, hull(1))));
}

/// ★ G-PARENT-OLD-NOTE: A NOTE THAT COMES A SECOND TIME MOVES NOTHING BACK. A small ship stands in the bay of a hull in
/// System 7, and the note of the small ship says so. The hull flies out into the galaxy, and the note of the hull says
/// that. Then the small ship's note comes once more.
///
/// PREDICTED on the text before F8-15e: FAILS, the player in the small ship stands under System 7 again.
///
/// **Example.** A pilot sits in a fighter in the bay of a carrier that jumped out of the star system. The star that the
/// carrier left does not come back into the pilot's sky.
#[test]
fn g_parent_old_note_a_note_that_comes_again_moves_nothing_of_the_hull_round_it() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let system = RealmId::System(7);
    let bay = [RealmId::Universe, GALAXY, system, hull(1), hull(2)];
    let _ = rig.tick(vec![note(&bay[..4], SHARD, 90), note(&bay, DYN_DEST, 100)]);
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST2, Fence(3));
    let _ = rig.tick(vec![word(DYN_DEST2, session, in_hull(2))]);
    assert_eq!(chain_of(&rig, session), bay);
    let away = [RealmId::Universe, GALAXY, hull(1)];
    let _ = rig.tick(vec![note(&away, GALAXY_NODE, 110)]);
    let _ = rig.tick(vec![note(&bay, DYN_DEST, 100)]);
    assert_eq!(
        chain_of(&rig, session),
        [RealmId::Universe, GALAXY, hull(1), hull(2)]
    );
}

/// ★ G-PARENT-LOST-WORD: A REALM WHOSE WORD WAS LOST STANDS IN NO CHAIN. A player flies from System 7 through the galaxy into
/// System 8, and the gateway never hears the galaxy's shard.
///
/// PREDICTED on the text before F8-15e: FAILS, System 8 stands under System 7.
///
/// **Example.** The cable between the gateway and the galaxy's computer is cut for a minute. The pilot who arrives at the
/// next star sees that star, and the sky round it.
#[test]
fn g_parent_lost_word_a_realm_that_the_gateway_never_heard_of_leaves_no_wrong_parent() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST, Fence(3));
    let system = FrameRef::SystemSpace { system_seed: 8 };
    let _ = rig.tick(vec![word(DYN_DEST, session, system)]);
    let stands = lineage_of(RealmId::System(8)).lineage_realms();
    assert_eq!(chain_of(&rig, session), stands);
}

/// A star system that the gateway's boot does not name, and its frame.
const FAR: RealmId = RealmId::System(9_999);
const IN_FAR: FrameRef = FrameRef::SystemSpace { system_seed: 9_999 };

/// The keys that the gateway read in `sent` to hear where something stands: the realms' exterior keys and the players'.
/// (The heads of the realms and of the sessions are other questions.)
pub(super) fn asked_keys(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<DirectoryKey> {
    let places = |key: &DirectoryKey| {
        key.exterior_realm().is_some() | key.transfer_subject_entity().is_some()
    };
    asked_heads(sent).filter(places).collect()
}

/// Each head of the directory that the gateway asked the orchestrator for.
pub(super) fn asked_heads(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
) -> impl Iterator<Item = DirectoryKey> + '_ {
    let to_orch = sent
        .iter()
        .filter(|(to, class, _)| (*to == ORCH) & (*class == MsgClass::Saga));
    let flows =
        to_orch.filter_map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok());
    flows.filter_map(|flow| match flow {
        InterShardFlow::Directory(DirectoryOp::HeadRead { key }) => Some(key),
        _ => None,
    })
}

/// ★ G-PARENT-UNHEARD: A REALM THAT NOTHING DRIVES AND THAT THE BOOT DOES NOT NAME HEARS ITS PLACE BY ITS PLAYER. A player
/// flies out of System 7 and arrives in System 9 999. The word of the computer between was lost, so this gateway does not
/// know which realm the player came from. Required:
/// 1. the player stands in System 9 999, and nothing stands round it yet;
/// 2. the next beat asks the orchestrator where the player is, once;
/// 3. the note that answers puts the galaxy and the universe round the star system, and no later beat asks again.
///
/// PREDICTED on the text before the cure: FAILS at 2, nobody asks, because no exterior key names a star system.
///
/// **Example.** The cable between the gateway and the galaxy's computer is cut while a pilot flies to a far star. The pilot
/// sees that star, and within a second the sky round it. Before, the sky stayed empty for as long as the pilot was there.
#[test]
fn g_parent_unheard_a_star_system_that_nobody_placed_is_asked_for_by_its_player() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST, Fence(3));
    let _ = rig.tick(vec![word(DYN_DEST, session, IN_FAR)]);
    assert_eq!(chain_of(&rig, session), [FAR]);
    let beat = window_keepalive_cadence(&config());
    set_tick(&mut rig, beat);
    let sent = rig.tick(vec![]);
    assert_eq!(asked_keys(&sent), [DirectoryKey::Entity(LOGIN_PLAYER)]);
    let stands = [RealmId::Universe, GALAXY, FAR];
    let _ = rig.tick(vec![note(&stands, GALAXY_NODE, 100)]);
    assert_eq!(chain_of(&rig, session), stands);
    assert!(child_windows(&rig).contains(&(GALAXY_NODE, FAR)));
    set_tick(&mut rig, 2 * beat);
    let sent = rig.tick(vec![]);
    assert_eq!(
        asked_keys(&sent),
        [],
        "the world itself holds the star system"
    );
}

/// ★ G-PARENT-WAY-OUT: NO STAR SYSTEM STANDS IN A HULL. A player walks into a hull in System 7. The hull flies to System
/// 9 999, and the note of that flight is lost. The player walks out of the hull into System 9 999. Required: the gateway
/// never takes the hull for the realm round the star system; the next beat asks where the player is, and the note that
/// answers puts the galaxy round the star system.
///
/// PREDICTED on the text before the cure: FAILS at the first claim, the chain is universe, galaxy, System 7, hull, System
/// 9 999, and it ends closed, so nobody asks.
///
/// **Example.** A passenger steps out of a hull over a far planet. The sky round the passenger is the far star's. Before,
/// where the note of the flight was lost, the passenger's picture held the star that the hull had left, for as long as
/// the passenger stayed in that star system.
#[test]
fn g_parent_way_out_a_star_system_never_stands_in_the_hull_that_a_player_left() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST, Fence(3));
    let _ = rig.tick(vec![word(DYN_DEST, session, IN_FAR)]);
    assert_eq!(chain_of(&rig, session), [FAR]);
    set_tick(&mut rig, window_keepalive_cadence(&config()));
    let sent = rig.tick(vec![]);
    assert_eq!(asked_keys(&sent), [DirectoryKey::Entity(LOGIN_PLAYER)]);
    let stands = [RealmId::Universe, GALAXY, FAR];
    let _ = rig.tick(vec![note(&stands, GALAXY_NODE, 100)]);
    assert_eq!(chain_of(&rig, session), stands);
}

/// ★ G-PARENT-REFUSED-WORD: A WORD THAT COMES TOO LATE STILL NAMES THE REALM OF ITS COMPUTER. A player flies out of System
/// 7 into the galaxy and aboard a hull at once, so the word of the galaxy's computer comes when the stick is at the
/// hull's already. The gateway refuses it, and it has learnt which realm that computer serves: the hull stands in the
/// galaxy, though no note said so.
///
/// PREDICTED on the text before F8-15e: FAILS, the hull stands under System 7.
///
/// **Example.** A pilot in a suit catches a passing hull just outside the star system. The sky round the hull is the
/// galaxy's from the first moment.
#[test]
fn g_parent_refused_word_a_late_word_still_names_the_realm_of_its_computer() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST, Fence(3));
    let refused = rig.stats().former_holder_words_refused;
    let _ = rig.tick(vec![word(DEST, session, in_the_galaxy())]);
    assert_eq!(rig.stats().former_holder_words_refused, refused + 1);
    let _ = rig.tick(vec![word(DYN_DEST, session, in_hull(1))]);
    assert_eq!(
        chain_of(&rig, session),
        [RealmId::Universe, GALAXY, hull(1)]
    );
}

/// The frame of the galaxy.
fn in_the_galaxy() -> FrameRef {
    FrameRef::GalaxySpace {
        galaxy_seed: vd_core::worldgen::GALAXY_SEED,
    }
}

/// ★ G-PARENT-LONG-STAY: THE REALM OF A COMPUTER STAYS KNOWN WHILE ANYBODY HAS ITS PICTURE. A player stands in a hull for
/// six seconds, and no word of the hull's computer names its realm again; a word alone lives for five. Then the player
/// walks aboard the small ship in the hull's bay: the small ship stands in the hull.
///
/// PREDICTED on the text before F8-15e: PASSES (each session kept its own chain).
#[test]
fn g_parent_long_stay_a_player_who_stood_in_a_hull_for_long_comes_out_of_it() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let beat = window_keepalive_cadence(&config());
    for n in 1..=12 {
        set_tick(&mut rig, n * beat);
        let _ = rig.tick(vec![]);
    }
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST, Fence(3));
    let _ = rig.tick(vec![word(DYN_DEST, session, in_hull(2))]);
    let system = RealmId::System(7);
    let stands = [RealmId::Universe, GALAXY, system, hull(1), hull(2)];
    assert_eq!(chain_of(&rig, session), stands);
}

/// ★ G-PARENT-LOGIN-WORD: A LOGIN NAMES THE REALM OF ITS COMPUTER. A player walks from System 7 into a hull, and the picture
/// of System 7 closes behind. The player comes back to System 7, whose word is lost, and walks into another hull at once.
/// The gateway knows from the login which realm the computer between serves: the other hull stands in System 7.
///
/// PREDICTED on the text before F8-15e: FAILS, the second hull stands in the first one.
#[test]
fn g_parent_login_word_a_login_names_the_realm_of_its_computer() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let _ = rig.tick(vec![]);
    let _ = cross_at(&mut rig, session, XFER2, SHARD, Fence(3));
    let _ = cross_at(&mut rig, session, TransferId(0x5f5), DYN_DEST, Fence(4));
    let _ = rig.tick(vec![word(DYN_DEST, session, in_hull(2))]);
    let stands = [RealmId::Universe, GALAXY, RealmId::System(7), hull(2)];
    assert_eq!(chain_of(&rig, session), stands);
}

/// ★ G-PARENT-HOME-WAITS: WHERE A LOGIN'S HOME STANDS IS KNOWN FOR AS LONG AS THE LOGIN WAITS. An account's home is a bed in
/// a hull, and the hull's computer needs six seconds to start. The path of the stored home is older than a hand-over's
/// rows live by then, no chain names it yet, and it stays in the book.
///
/// PREDICTED on the text before F8-15e: PASSES (each session kept its own chain).
#[test]
fn g_parent_home_waits_the_path_of_a_home_stays_while_the_login_waits() {
    let mut rig = Rig::new();
    let aboard = [RealmId::Universe, GALAXY, RealmId::System(7), hull(1)];
    let home = StoredHome {
        realm: place(&aboard),
        pose: StampedPose::at_rest(in_hull(1), DVec3::ZERO, UniverseTick(0)),
    };
    let injector = SeedInjectorConfig {
        bootstrap_ttl_ticks: 1_000,
        ..armed_injector(HomeRegistry::new(home))
    };
    arm_injector(&mut rig, injector, true);
    let (session, _) = dynamic_login(&mut rig, CLIENT);
    let beat = window_keepalive_cadence(&config());
    for n in 1..=12 {
        set_tick(&mut rig, n * beat);
        let _ = rig.tick(vec![]);
    }
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.home_realm_of(session), Some(hull(1)));
    assert_eq!(sessions.parents.chain(hull(1)).realms, aboard);
}

/// ★ G-PARENT-HOME-MOVED: WHERE A LOGIN'S HOME STANDS IS ASKED FOR WHILE THE LOGIN WAITS (a control found this rule with
/// no gate). The account's bed is in a hull that was parked in System 7 when the home was stored, and the hull flew into
/// the galaxy since. The hull's computer needs some seconds to start. Each beat of the wait asks where the hull stands,
/// also where an answer was lost, and the note says the galaxy, so the player's first picture has the right sky.
///
/// PREDICTED: PASSES; it FAILS where a beat asks for the realms of the players alone.
#[test]
fn g_parent_home_moved_a_login_that_waits_learns_where_its_home_stands() {
    let mut rig = Rig::new();
    let stored = [RealmId::Universe, GALAXY, RealmId::System(7), hull(1)];
    let home = StoredHome {
        realm: place(&stored),
        pose: StampedPose::at_rest(in_hull(1), DVec3::ZERO, UniverseTick(0)),
    };
    let injector = SeedInjectorConfig {
        bootstrap_ttl_ticks: 1_000,
        ..armed_injector(HomeRegistry::new(home))
    };
    arm_injector(&mut rig, injector, true);
    let _ = dynamic_login(&mut rig, CLIENT);
    let beat = window_keepalive_cadence(&config());
    let mut asked = |n: u64| {
        set_tick(&mut rig, n * beat);
        asked_keys(&rig.tick(vec![]))
    };
    let hulls = DirectoryKey::exterior_of(hull(1)).expect("a hull has one");
    let asks: Vec<bool> = (1..=3).map(|n| asked(n).contains(&hulls)).collect();
    assert_eq!(asks, [true; 3], "each beat asks where the hull stands");
    let moved = [RealmId::Universe, GALAXY, hull(1)];
    let _ = rig.tick(vec![note(&moved, GALAXY_NODE, 100)]);
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.parents.chain(hull(1)).realms, moved);
}

/// ★ G-PARENT-HEAD: A HAND-OVER STARTS WHERE THE PLAYER IS. A player walks from System 7 into a hull, whose computer dies,
/// and is back in System 7. The word that says so comes after the next hand-over was prepared, into a second hull. The
/// second hull stands in System 7, and not in the first one.
///
/// PREDICTED with the line taken out that tells the hand-over where it starts (the control f3): FAILS.
///
/// **Example.** The pilot's first ship is gone from the picture, and the star is round the second one.
#[test]
fn g_parent_head_a_hull_stands_where_the_head_says_that_the_player_was() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let system = [RealmId::Universe, GALAXY, RealmId::System(7)];
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![word(DYN_DEST, session, in_hull(1))]);
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let _ = rig.tick(vec![held_by(SHARD, 3)]);
    assert_eq!(chain_of(&rig, session), system);
    let _ = commit_after_prepare(&mut rig, session, XFER2, DYN_DEST2, Fence(4));
    let _ = rig.tick(vec![word(DYN_DEST2, session, in_hull(2))]);
    let aboard = [system[0], system[1], system[2], hull(2)];
    assert_eq!(chain_of(&rig, session), aboard);
}

/// ★ G-PARENT-OUT: A WAY OUT TEACHES NOTHING. The player walks into the hull, out into System 7, and into the hull again.
///
/// PREDICTED on the text before F8-15e: PASSES (a way out cut the chain there).
#[test]
fn g_parent_out_a_player_who_walks_out_and_in_again_stands_in_the_same_chain() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let system = [RealmId::Universe, GALAXY, RealmId::System(7)];
    let aboard = [system[0], system[1], system[2], hull(1)];
    assert_eq!(chain_of(&rig, session), system);
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    assert_eq!(chain_of(&rig, session), aboard);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let _ = rig.tick(vec![]);
    let _ = cross_at(&mut rig, session, XFER2, SHARD, Fence(3));
    let _ = rig.tick(vec![word(SHARD, session, SYS7)]);
    assert_eq!(chain_of(&rig, session), system);
    let _ = rig.tick(vec![release_named(session, XFER2, DEST)]);
    let _ = rig.tick(vec![]);
    let _ = cross_at(&mut rig, session, TransferId(0x5f5), DEST, Fence(4));
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    assert_eq!(chain_of(&rig, session), aboard);
}

/// ★ G-STANDS-AGAIN: A PLAYER WHO TURNS BACK AT ONCE STANDS WHERE THE STICK IS. The player walks into the hull; the picture
/// of System 7 closes behind. Then the player walks out into System 7 and back into the hull, before the hand-over out of
/// it ended: the hull's picture is open still, so the hull's word opens nothing.
///
/// PREDICTED on the text before F8-15e: FAILS at the last chain, the player stands in System 7 for the gateway, and it holds
/// no window on the hull in System 7.
///
/// **Example.** A player steps out of the door and jumps back in. The star, the planets and the galaxy stay round the
/// hull. Before, they went out of the picture until the player crossed again.
#[test]
fn g_stands_again_a_player_who_turns_back_onto_an_open_picture_stands_in_it() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let aboard = [RealmId::Universe, GALAXY, RealmId::System(7), hull(1)];
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let _ = rig.tick(vec![]);
    assert_eq!(chain_of(&rig, session), aboard);
    assert!(child_windows(&rig).contains(&(SHARD, hull(1))));
    let _ = cross_at(&mut rig, session, XFER2, SHARD, Fence(3));
    let _ = rig.tick(vec![word(SHARD, session, SYS7)]);
    assert_eq!(chain_of(&rig, session), aboard[..3]);
    // Back at once: the hand-over out of the hull has no end yet, so the hull's picture is open.
    let back = TransferId(0x5f5);
    let _ = cross_at(&mut rig, session, back, DEST, Fence(4));
    let _ = rig.tick(vec![word(DEST, session, in_hull(1))]);
    let _ = rig.tick(vec![release_named(session, XFER2, DEST)]);
    let _ = rig.tick(vec![release_named(session, back, SHARD)]);
    let _ = rig.tick(vec![]);
    assert_eq!(chain_of(&rig, session), aboard);
    assert!(child_windows(&rig).contains(&(SHARD, hull(1))));
}
