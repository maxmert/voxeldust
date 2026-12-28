//! A PLAYER WHOSE LINE IS TOO SLOW FOR THE WORDS (the physics track's F8-15e part (e), ruling PH83; the step 1 plan's
//! §3.123): a word that is lost ends the session, and the client hears why; and a client that has not taken its words yet
//! is not told the whole picture again. And A PICTURE THAT ONE WORD DOES NOT HOLD (a review's finding): it goes in parts.

use super::*;
use vd_sim::io::Durability;
use vd_sim::runtime::WORDS_AHEAD_BYTES;
use vd_wire::channels::EventMsg;

/// Two players in System 7.
fn two_players() -> (Rig, SessionId, SessionId) {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second = second_login(&mut rig, CLIENT2);
    (rig, first, second)
}

/// The book of the lost words with these peers, each of which lost one as `loss` says.
fn lost(peers: &[NodeId], loss: LostWord) -> LostWords {
    LostWords(peers.iter().map(|peer| (*peer, loss)).collect())
}

/// The reasons that `to` was given for the end of its session.
fn reasons(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> Vec<String> {
    let words = decode_controls(sent, to).into_iter();
    let reasons = words.filter_map(|word| match word {
        ServerControlMsg::Close { reason } => Some(reason),
        _ => None,
    });
    reasons.collect()
}

/// ★ G-WORD-LOST (F8-15e part (e); written before its run): the node's flush dropped a word of the first player's client,
/// and one of the shard's. In the next tick the first player's session ends: the shard and the directory are told, what
/// waited for the client goes, and the client hears why, once. The other player and the shard hear nothing.
///
/// PREDICTED on the text before: FAILS at the first claim (nothing ended).
///
/// **Example.** A pilot's line stood still for minutes, and the word that a hull took the pilot on board is lost. The
/// pilot's client would draw the star system from outside the hull for ever. Now the pilot reads that the connection
/// was too slow, and logs in again.
#[test]
fn g_word_lost_the_session_of_a_client_that_lost_a_word_ends() {
    let (mut rig, first, second) = two_players();
    let waits = (
        CLIENT,
        MsgClass::Control,
        vd_sim::io::bytes(vec![1]),
        vd_sim::io::Durability::Ephemeral,
    );
    rig.world.resource_mut::<OutboundBox>().0.push(waits);
    rig.world
        .insert_resource(lost(&[CLIENT, SHARD], LostWord::LineTooSlow));
    let sent = rig.tick(vec![]);
    assert!(detach_sent(&sent, first), "the shard lets the player go");
    assert!(revoke_sent(&sent, first), "the lease is revoked");
    let why = "the connection could not keep up with the game".to_owned();
    assert_eq!(reasons(&sent, CLIENT), vec![why]);
    let to_client = sent.iter().filter(|(to, ..)| *to == CLIENT);
    assert_eq!(to_client.count(), 1, "what waited for the client went");
    assert!(!detach_sent(&sent, second) & !revoke_sent(&sent, second));
    assert!(reasons(&sent, CLIENT2).is_empty());
    let held: Vec<SessionId> = rig.world.resource::<GatewaySessions>().sessions().collect();
    assert_eq!(held, vec![second]);
    assert_eq!(rig.stats().sessions_closed_slow_line, 1);
    // A client with no session is nobody's business, and so is a tick in which nobody lost a word.
    let sent = rig.tick(vec![]);
    assert!(sent.iter().all(|(to, ..)| *to != CLIENT));
    rig.world.insert_resource(LostWords::default());
    let _ = rig.tick(vec![]);
    assert_eq!(rig.stats().sessions_closed_slow_line, 1);
}

/// ★ G-WORD-LONG (F8-15e part (e), a review's finding; written before its run): a word toward the first player's client was
/// longer than any frame, so it never left the gateway. The session ends as after a slow line, with a reason of its own
/// and its own count. PREDICTED on the text before: FAILS (nobody read the transport's notice, so the client missed a
/// word for good).
#[test]
fn g_word_long_the_session_of_a_client_that_missed_a_long_word_ends() {
    let (mut rig, first, second) = two_players();
    rig.world
        .insert_resource(lost(&[CLIENT], LostWord::TooLong));
    let sent = rig.tick(vec![]);
    assert!(detach_sent(&sent, first) & revoke_sent(&sent, first));
    let why = "a message of the game was too long for the connection".to_owned();
    assert_eq!(reasons(&sent, CLIENT), vec![why]);
    assert!(!detach_sent(&sent, second) & !revoke_sent(&sent, second));
    let stats = rig.stats();
    let closed = (
        stats.sessions_closed_slow_line,
        stats.sessions_closed_long_word,
    );
    assert_eq!(closed, (0, 1));
}

/// ★ G-CROWD-LEAVES (F8-16c, rule B-2; ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (ffffffffffff); written before its code): five
/// thousand people leave the realm of two players in one tick. Required: each word about it is a passing one, so where too
/// much waits it goes and the words that count stay; a client that is behind with its words is told none of them; and the
/// other one is told of each of them once, in the order in which they left.
///
/// PREDICTED on the text before: FAILS (each of the words counts, so the node drops the oldest past four thousand and the
/// player is logged out).
///
/// **Example.** Five thousand people leave a station's hall in one tick. One of the two players who stay has a slow line. Before,
/// that player read that the connection could not keep up with the game.
#[test]
fn g_crowd_leaves_the_words_of_who_left_are_passing_ones() {
    let (mut rig, _, _) = two_players();
    let crowd: Vec<EntityId> = (1_000..6_000).map(EntityId).collect();
    let word = |entity: &EntityId| ShardToGateway::EntityRemoved {
        realm_fence: Fence(1),
        entity: *entity,
        at: UniverseTick(60),
    };
    let leave = crowd.iter().map(word);
    let leave = leave.map(|word| wire(SHARD, MsgClass::Control, &word));
    // (The first player's client was told a whole picture, and its line has not carried the words yet.)
    rig.world
        .resource_mut::<OutboundBox>()
        .push_picture(CLIENT, vd_sim::io::bytes(vec![1]));
    rig.words_wait.insert(CLIENT, WORDS_AHEAD_BYTES);
    let _ = rig.tick(vec![]);
    assert!(rig.world.resource::<OutboundBox>().is_behind(CLIENT));
    rig.world.resource_mut::<InboundBox>().0 = leave.collect();
    rig.schedule.run(&mut rig.world);
    let sent = std::mem::take(&mut rig.world.resource_mut::<OutboundBox>().0);
    let told = |client: NodeId| -> Vec<(EntityId, Durability)> {
        let words = sent.iter().filter(|(to, ..)| *to == client);
        let left = words.filter_map(|(_, _, bytes, durability)| {
            match postcard::from_bytes(bytes).expect("a word") {
                ServerControlMsg::Event(EventMsg::EntityRemoved { entity, .. }) => {
                    Some((entity, *durability))
                }
                _ => None,
            }
        });
        left.collect()
    };
    let each = crowd.iter().map(|entity| (*entity, Durability::Passing));
    assert_eq!(told(CLIENT2), each.collect::<Vec<_>>());
    assert_eq!(told(CLIENT), [], "it is behind with its words");
}

/// What a client holds of its picture after the words that it heard: the realms, and the epoch that they stand in.
#[derive(Default)]
struct Held {
    epoch: u64,
    realms: BTreeSet<RealmId>,
}

impl Held {
    /// Hear what the gateway `sent` to `client` in one tick, as the shipped client does: how many whole levels and how
    /// many changes. Each word fits one frame.
    fn hears(&mut self, sent: &[(NodeId, MsgClass, Vec<u8>)], client: NodeId) -> (usize, usize) {
        let most = vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize;
        let words = sent
            .iter()
            .filter(|(to, class, _)| (*to == client) & (*class == MsgClass::Control));
        let (mut levels, mut changes) = (0, 0);
        for (_, _, bytes) in words {
            assert!(bytes.len() < most, "a word of {} bytes", bytes.len());
            match postcard::from_bytes(bytes).expect("a word of the gateway") {
                ServerControlMsg::RealmRegistry {
                    origin_epoch, rows, ..
                } => {
                    levels += 1;
                    self.epoch = origin_epoch;
                    self.realms = rows.into_iter().map(|row| row.realm).collect();
                }
                ServerControlMsg::RealmSceneDelta {
                    origin_epoch,
                    added,
                    removed,
                    ..
                } => {
                    changes += 1;
                    assert_eq!(
                        origin_epoch, self.epoch,
                        "a change of the picture that stands"
                    );
                    for realm in &removed {
                        assert!(self.realms.remove(realm), "{realm:?} left once");
                    }
                    for row in added {
                        assert!(self.realms.insert(row.realm), "{:?} came once", row.realm);
                    }
                }
                _ => {}
            }
        }
        (levels, changes)
    }
}

/// ★ G-LARGE-PICTURE (F8-15e part (e), a review's finding; ruling PH83; the step 1 plan's §3.123; written before its run):
/// TWELVE THOUSAND SHIPS STAND IN SYSTEM 7, and their rows take more than one frame holds. Where they all come, where a
/// player logs in among them and where they all leave, each word fits a frame, and the client holds the whole picture
/// after the tick. At the beat such a picture is not said again, and that is counted; a picture that one word holds is.
///
/// PREDICTED on the text before: FAILS at the first change (one word of more than 1 MiB, which the transport sheds, so
/// the client never saw a ship).
///
/// **Example.** A fleet of twelve thousand hulls is parked round a star. A pilot logs in there and sees all of them;
/// before, the pilot's screen stayed empty until the next login, and then again.
#[test]
fn g_large_picture_each_word_of_a_large_picture_fits_a_frame() {
    const SHIPS: u64 = 12_000;
    let mut rig = Rig::new();
    let _ = rig.login();
    let beat = window_keepalive_cadence(&config());
    let level = |at: u64, ships: u64| {
        let row = |n: u64| {
            let ship = EntityId(u128::from(n));
            let at_m = 1_000.0 * n as f64;
            snap(
                RealmId::Ship(ship),
                FrameRef::ShipLocal { ship },
                SYS7,
                at_m,
                at,
            )
        };
        let frame = ShardToGateway::WindowFrame {
            realm_fence: Fence(1),
            window: WindowId(1),
            at: UniverseTick(at),
            hop: None,
            rows: (1..=ships).map(row).collect(),
        };
        wire(SHARD, MsgClass::RealmSnapshot, &frame)
    };
    let at = |rig: &mut Rig, tick: u64, inbound: Vec<Inbound>| {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick);
        rig.tick(inbound)
    };
    // The first player has heard the login's own picture, with System 7 alone in it.
    let mut first = Held {
        epoch: 1,
        ..Held::default()
    };
    let _ = at(&mut rig, 1, vec![]);
    // The ships come: a change in twelve words.
    let sent = at(&mut rig, 2, vec![level(1_000, SHIPS)]);
    assert_eq!(first.hears(&sent, CLIENT), (0, 12));
    assert_eq!(first.realms.len() as u64, SHIPS);
    // A second player logs in among them: the level, and eleven words that join it.
    let mut second = Held::default();
    let hello = Inbound::Wire {
        from: CLIENT2,
        class: MsgClass::Control,
        bytes: postcard::to_allocvec(&hello_msg()).expect("encode").into(),
    };
    let _ = at(&mut rig, 3, vec![hello]);
    let sessions = rig.world.resource::<GatewaySessions>();
    let new = sessions.sessions().max().expect("two sessions");
    let _ = at(
        &mut rig,
        4,
        vec![wire(ORCH, MsgClass::Saga, &granted_head(new))],
    );
    let attached = ShardToGateway::SessionAttached {
        session: new,
        entity: EntityId(78),
        frame: SYS7,
        realm_fence: Fence(1),
    };
    let sent = at(&mut rig, 5, vec![wire(SHARD, MsgClass::Control, &attached)]);
    assert_eq!(second.hears(&sent, CLIENT2), (1, 11));
    assert_eq!(second.realms.len() as u64, SHIPS + 1, "the star system too");
    // The beat says such a picture to nobody again.
    let sent = at(&mut rig, beat, vec![]);
    assert_eq!(first.hears(&sent, CLIENT), (0, 0));
    assert_eq!(second.hears(&sent, CLIENT2), (0, 0));
    assert_eq!(rig.stats().scene_levels_withheld, 2);
    // All ships but one leave: their names go in two words, behind the ticks for which a ship that left goes on (F8-16a,
    // rule 17). The next beat says the small picture again.
    let overlap = window_tuning(&config()).overlap_ticks;
    for n in 1..=overlap {
        let sent = at(&mut rig, beat + n, vec![level(1_000 + n, 1)]);
        assert_eq!(first.hears(&sent, CLIENT), (0, 0));
        assert_eq!(second.hears(&sent, CLIENT2), (0, 0));
    }
    let n = overlap + 1;
    let sent = at(&mut rig, beat + n, vec![level(1_000 + n, 1)]);
    assert_eq!(first.hears(&sent, CLIENT), (0, 2));
    assert_eq!(second.hears(&sent, CLIENT2), (0, 2));
    let left: BTreeSet<RealmId> = [RealmId::Ship(EntityId(1))].into();
    assert_eq!(first.realms, left);
    let sent = at(&mut rig, 2 * beat, vec![]);
    assert_eq!(first.hears(&sent, CLIENT), (1, 0));
    assert_eq!(first.realms.len(), 2, "the ship and the star system");
    assert_eq!(rig.stats().scene_levels_withheld, 2);
}

/// ★ G-WORD-LOST-AGAIN (F8-15e part (e); written before its run): the client's connection ends in the same tick, and its
/// next program logs in. The older session ends, and the new login stands: nothing that was said to the older client
/// comes to the new one. PREDICTED on the text before: PASSES (a guard of the cure's place in the tick).
#[test]
fn g_word_lost_a_login_of_the_same_tick_stands() {
    let (mut rig, first, second) = two_players();
    rig.world
        .insert_resource(lost(&[CLIENT], LostWord::LineTooSlow));
    let ended = Inbound::PeerReset {
        node: CLIENT,
        cause: vd_sim::io::PeerResetCause::ConnectionLost,
    };
    let sent = rig.tick(vec![ended, wire(CLIENT, MsgClass::Control, &hello_msg())]);
    assert!(revoke_sent(&sent, first), "the older session is over");
    assert!(reasons(&sent, CLIENT).is_empty());
    rig.world.insert_resource(LostWords::default());
    let _ = rig.tick(vec![]);
    let held = rig.world.resource::<GatewaySessions>().sessions();
    let new: Vec<SessionId> = held
        .filter(|held| ![first, second].contains(held))
        .collect();
    assert_eq!(new.len(), 1, "the new login waits for its grant");
}

/// ★ G-PICTURE-WAITS (F8-15e part (e); written before its run): AT THE BEAT THE WHOLE PICTURE GOES AGAIN ONLY TO A CLIENT
/// THAT HAS TAKEN THE WORDS BEFORE IT. The first player's line holds 64 KiB of words, so that player is left out of the
/// beat, and it is counted. What changes in the picture goes to both, as always. When the line is free, the next beat
/// tells both again. (System 7's computer speaks meanwhile. Where nobody speaks for so long, everybody can have paused, and
/// the next picture is a whole one, F8-16a.)
///
/// PREDICTED on the text before: FAILS at the second beat (both players are told the whole picture).
///
/// **Example.** A hundred ships stand round a player, and the whole picture has 100 000 bytes, twice a second. The line
/// carries half of that. Before, one more picture waited after each second, up to four thousand of them; now one waits.
#[test]
fn g_picture_waits_for_the_words_before_it() {
    let (mut rig, _, _) = two_players();
    let beat = window_keepalive_cadence(&config());
    let whole = |sent: &[(NodeId, MsgClass, Vec<u8>)]| {
        [CLIENT, CLIENT2].map(|to| scene_levels(&controls_to(sent, to)).len())
    };
    let changes = |sent: &[(NodeId, MsgClass, Vec<u8>)]| {
        [CLIENT, CLIENT2].map(|to| scene_deltas(&controls_to(sent, to)).len())
    };
    let level = |at: u64, planets: &[u64]| {
        let row = |n: &u64| {
            let planet = FrameRef::PlanetCentered { planet_seed: *n };
            snap(RealmId::Planet(*n), planet, SYS7, 1_000.0 * *n as f64, at)
        };
        let rows = planets.iter().map(row).collect();
        let frame = ShardToGateway::WindowFrame {
            realm_fence: Fence(1),
            window: WindowId(1),
            at: UniverseTick(at),
            hop: None,
            rows,
        };
        wire(SHARD, MsgClass::RealmSnapshot, &frame)
    };
    let at = |rig: &mut Rig, tick: u64, inbound: Vec<Inbound>| {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick);
        rig.tick(inbound)
    };
    let speaks = |rig: &mut Rig, tick: u64| at(rig, tick, vec![level(1_000 + tick, &[3])]);
    let _ = speaks(&mut rig, 1);
    let first = speaks(&mut rig, beat);
    assert_eq!(whole(&first), [1, 1]);
    // The line of the first player holds the words from here on.
    let _ = rig.words_wait.insert(CLIENT, WORDS_AHEAD_BYTES);
    let _ = speaks(&mut rig, beat + 1);
    let _ = speaks(&mut rig, 2 * beat);
    let _ = speaks(&mut rig, 2 * beat + 1);
    let third = speaks(&mut rig, 3 * beat);
    assert_eq!(whole(&third), [0, 1]);
    let withheld = rig.stats().scene_levels_withheld;
    assert!(
        withheld > 0,
        "each beat that left the player out is counted"
    );
    // A second planet comes into the picture: both hear it.
    let comes = level(1_001 + 3 * beat, &[3, 4]);
    let next = at(&mut rig, 3 * beat + 1, vec![comes]);
    assert_eq!((whole(&next), changes(&next)), ([0, 0], [1, 1]));
    rig.words_wait.clear();
    let _ = at(&mut rig, 3 * beat + 2, vec![]);
    let last = at(&mut rig, 4 * beat, vec![]);
    assert_eq!(whole(&last), [1, 1]);
    assert_eq!(rig.stats().scene_levels_withheld, withheld);
}

/// ★ G-PICTURE-WAITS after a swap (F8-15e part (e)): the picture that a login or a crossing brings is a whole one too, so
/// the first beat after it leaves out a client that has not taken it yet. PREDICTED: PASSES on the cure (the control e13
/// takes the rule away).
///
/// **Example.** A player steps out of a hull into a crowded star system, and the new picture has 100 000 bytes. The beat
/// comes a tenth of a second later. The picture that is on its way is not said a second time behind itself.
#[test]
fn g_picture_waits_the_beat_after_a_swap_leaves_out_a_client_that_has_not_taken_it() {
    let mut rig = Rig::new();
    let _ = rig.words_wait.insert(CLIENT, WORDS_AHEAD_BYTES);
    let _ = rig.login();
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &leaf_frame(WindowId(1), 1_000),
    )]);
    let beat = window_keepalive_cadence(&config());
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(beat);
    let sent = rig.tick(vec![]);
    assert!(scene_levels(&controls_to(&sent, CLIENT)).is_empty());
    assert_eq!(rig.stats().scene_levels_withheld, 1);
}
