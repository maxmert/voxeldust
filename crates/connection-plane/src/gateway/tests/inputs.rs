//! WHAT A PLAYER SAID WHILE A HAND-OVER CUT THE STICK (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124
//! item 3b, rule 18). From the cut on the gateway keeps the inputs of the player, because nobody knows yet which computer
//! acts on them. Each of them goes to the computer that has the stick when the cut leaves, in its order, once.
//!
//! The names: SHARD serves System 7, where the player logs in; D1 and D2 are computers that the cluster started on demand.

use super::*;

/// The player's hand-over `transfer` toward `dest` stands at its cut behind the input 5, and the inputs 6, 7 and 8 wait.
fn three_wait(rig: &mut Rig, session: SessionId, transfer: TransferId, dest: NodeId) {
    let _ = rig.tick(vec![prepare_named(session, transfer, dest)]);
    let _ = rig.tick(vec![client_input(5)]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer,
        session,
    })]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer,
        session,
        marker_seq: 0,
        dest,
    })]);
    let waits = rig.tick(vec![client_input(6), client_input(7), client_input(8)]);
    assert!(shard_input_seqs(&waits, SHARD).is_empty());
    assert!(shard_input_seqs(&waits, dest).is_empty());
}

/// ★ G-WAITED, GIVEN UP: the hand-over is given up, by the thaw and the abort that the orchestrator says, or by the abort
/// alone, or by the next hand-over that takes its place. Required: System 7 hears the inputs 6, 7 and 8 in their order in
/// that tick, before each later one, and none twice.
///
/// PREDICTED on the text before: FAILS in each of the three (the inputs were dropped with the hand-over).
///
/// **Example.** A player runs to the edge of System 7 and turns back at it, 100° in a second. The hand-over begins and is
/// given up four ticks later. The player's look of those four ticks, 20°, turns the body too, so `W` goes where the
/// player looks. Before, the body kept the older heading for good, and the player ran 20° beside the view.
#[test]
fn g_waited_the_inputs_of_a_hand_over_that_is_given_up_go_to_the_computer_that_has_the_player() {
    let (transfer, first) = (XFER, |session| TransferControl::ThawSource {
        transfer: XFER,
        session,
    });
    let heard = |ends: &dyn Fn(SessionId) -> Vec<Inbound>| {
        let mut rig = Rig::new();
        let (session, _) = rig.login();
        three_wait(&mut rig, session, transfer, DYN_DEST);
        let mut words = ends(session);
        words.push(client_input(9));
        let sent = rig.tick(words);
        // Whatever else the orchestrator says about it now: no input goes a second time.
        let abort = TransferControl::AbortTransfer { transfer, session };
        let late = rig.tick(vec![saga_cmd(first(session)), saga_cmd(abort)]);
        assert!(shard_input_seqs(&late, SHARD).is_empty());
        let elsewhere = [&sent, &late].map(|sent| shard_input_seqs(sent, DYN_DEST));
        assert!(elsewhere.concat().is_empty());
        shard_input_seqs(&sent, SHARD)
    };
    let thaws = |session| vec![saga_cmd(first(session))];
    let aborts = |session| {
        vec![saga_cmd(TransferControl::AbortTransfer {
            transfer,
            session,
        })]
    };
    let displaced = |session| vec![prepare_named(session, XFER2, DYN_DEST2)];
    let ends: [&dyn Fn(SessionId) -> Vec<Inbound>; 3] = [&thaws, &aborts, &displaced];
    assert_eq!(ends.map(heard), [[6, 7, 8, 9]; 3]);
}

/// Which inputs `node` hears in `sent`, each with the lane that brings it.
fn on_their_lanes(sent: &[(NodeId, MsgClass, Vec<u8>)], node: NodeId) -> Vec<(u64, MsgClass)> {
    let lanes = sent.iter().filter(|(to, ..)| *to == node);
    let lanes = lanes.filter_map(|(_, class, bytes)| match postcard::from_bytes(bytes) {
        Ok(GatewayToShard::SessionInput { input_bytes, .. }) => {
            Some((peek_input_seq(&input_bytes).expect("an input"), *class))
        }
        _ => None,
    });
    lanes.collect()
}

/// The word that the cut of `transfer` toward `dest` goes back to the input `held`, which the player's record holds.
fn goes_back(session: SessionId, transfer: TransferId, held: u64, dest: NodeId) -> Inbound {
    saga_cmd(TransferControl::FreezeSource {
        transfer,
        session,
        marker_seq: held,
        dest,
    })
}

/// The word that the hand-over [`XFER`] of `session` is committed.
fn commits(session: SessionId) -> Inbound {
    saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })
}

/// How many inputs the newest hand-over of `session` keeps for the player's record.
fn kept(rig: &Rig, session: SessionId) -> Option<usize> {
    let sessions = rig.world.resource::<GatewaySessions>();
    let session = sessions.by_session.get(&session);
    session.and_then(|s| Some(s.transfer.as_ref()?.given.len()))
}

/// ★ G-LOOKS, AT THE GATEWAY: THE CUT GOES BACK TO THE RECORD (written before its run). System 7 got the inputs 5, 6 and 7, the
/// cut stands behind them, and 8 waits. The player's record left System 7 with the input 5 in it, 6 or 7, as the line brought
/// them. Required, where the orchestrator says that number before the commit:
/// (1) D1's slot resumes at it, and D1 hears each input behind it, in order, once;
/// (2) the answer to the freeze is said again, and the cut at System 7 stays what it was: nothing new goes there;
/// (3) the word twice, one at the cut or past it, the first word a second time, the word of another hand-over, and a word behind
/// the commit change nothing. The first word carries the number that this gateway answered to the cut, as the orchestrator
/// gives it back;
/// (4) from the commit on the hand-over keeps no input for the record.
///
/// PREDICTED on the text before: FAILS at (1): the slot resumes at 7, and D1 hears 8 alone.
///
/// **Example.** A player flies out of System 7 into the galaxy and turns the mouse all the while. Two looks were on their way to
/// System 7's computer when the player's record left it. The galaxy's computer gets them behind the record, and the player
/// looks where the mouse pointed.
#[test]
fn g_looks_the_cut_goes_back_to_the_record_and_each_input_behind_it_goes_with_the_player() {
    let stands = || {
        let mut rig = Rig::new();
        let (session, _) = rig.login();
        let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
        let given = rig.tick(vec![client_input(5), client_input(6), client_input(7)]);
        assert_eq!(shard_input_seqs(&given, SHARD), [5, 6, 7]);
        let cut = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
            transfer: XFER,
            session,
        })]);
        let [TransferControlAck::CutConfirmed { marker_seq, .. }] = acks_to_orch(&cut)[..] else {
            panic!("the gateway answers the cut");
        };
        let _ = rig.tick(vec![goes_back(session, XFER, marker_seq, DYN_DEST)]);
        let _ = rig.tick(vec![client_input(8)]);
        assert_eq!(kept(&rig, session), Some(3));
        (rig, session, marker_seq)
    };
    let frozen = TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 7,
    };
    // The word comes in the commit's own tick, as the orchestrator says them, or some ticks before it.
    for (held, before) in [5, 6, 7, 9]
        .into_iter()
        .flat_map(|h| [(h, false), (h, true)])
    {
        let (mut rig, session, answered) = stands();
        let word = || goes_back(session, XFER, held, DYN_DEST);
        let first = goes_back(session, XFER, answered, DYN_DEST);
        let mut words = vec![
            word(),
            first,
            word(),
            goes_back(session, XFER2, 1, DYN_DEST2),
        ];
        if before {
            let early = rig.tick(std::mem::take(&mut words));
            assert_eq!(acks_to_orch(&early), [frozen; 3]);
            let went = [SHARD, DYN_DEST].map(|node| shard_input_seqs(&early, node));
            assert!(went.concat().is_empty(), "{held}: {went:?}");
        }
        words.push(commits(session));
        words.push(client_input(9));
        let sent = rig.tick(words);
        let from = u64::min(held, 7);
        assert_eq!(open_slot_watermarks(&sent, DYN_DEST), [from], "{held}");
        let hears: Vec<u64> = (from + 1..=9).collect();
        assert_eq!(shard_input_seqs(&sent, DYN_DEST), hears, "{held}");
        let late = rig.tick(vec![
            goes_back(session, XFER, 5, DYN_DEST),
            client_input(10),
        ]);
        assert_eq!(shard_input_seqs(&late, DYN_DEST), [10], "{held}");
        assert!(shard_input_seqs(&[sent, late].concat(), SHARD).is_empty());
        assert_eq!(route_cut(&rig, session), None);
        assert_eq!(kept(&rig, session), Some(0), "{held}");
    }
}

/// ★ G-LOOKS, AT THE GATEWAY: WHAT IS KEPT FOR THE RECORD HAS A BOUND, and it ends with the hand-over (written before its run).
/// The tests keep eight inputs. System 7 got the inputs 1 to 12 since the prepare, and the record holds none of them. Required:
/// D1 hears 5 to 12; where two more inputs waited at the cut it hears 7 to 14, the newest eight in all, because they go in one
/// tick; and the next hand-over keeps none of the one that was given up.
///
/// PREDICTED on the text before: FAILS (D1 hears nothing).
///
/// **Example.** The line between the gateway and System 7's computer is slow by a second while a player crosses. The next
/// computer gets the looks of the last twelve seconds at most (256 inputs in the game), and older ones are gone.
#[test]
fn g_looks_the_inputs_that_the_record_may_lack_are_kept_up_to_a_bound() {
    let stands = || {
        let mut rig = Rig::new();
        let (session, _) = rig.login();
        let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
        let _ = rig.tick((1..=12).map(client_input).collect());
        let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
            transfer: XFER,
            session,
        })]);
        let _ = rig.tick(vec![goes_back(session, XFER, u64::MAX, DYN_DEST)]);
        (rig, session)
    };
    for more in [0, 2] {
        let (mut rig, session) = stands();
        let _ = rig.tick((13..13 + more).map(client_input).collect());
        let sent = rig.tick(vec![
            goes_back(session, XFER, 0, DYN_DEST),
            commits(session),
        ]);
        assert_eq!(open_slot_watermarks(&sent, DYN_DEST), [0]);
        let hears: Vec<u64> = (5 + more..=12 + more).collect();
        assert_eq!(shard_input_seqs(&sent, DYN_DEST), hears);
        assert_eq!(rig.stats().dest_inputs_dropped, more);
    }

    let (mut rig, session) = stands();
    let abort = TransferControl::AbortTransfer {
        transfer: XFER,
        session,
    };
    let _ = rig.tick(vec![saga_cmd(abort)]);
    let next = rig.tick(vec![
        prepare_named(session, XFER2, DYN_DEST2),
        client_input(13),
    ]);
    assert_eq!(shard_input_seqs(&next, SHARD), [13]);
    let _ = rig.tick(vec![goes_back(session, XFER2, u64::MAX, DYN_DEST2)]);
    let sent = rig.tick(vec![
        goes_back(session, XFER2, 0, DYN_DEST2),
        saga_cmd(TransferControl::CommitAuthority {
            transfer: XFER2,
            session,
            new_fence: Fence(2),
            subject: XFER_SUBJECT,
        }),
    ]);
    assert_eq!(shard_input_seqs(&sent, DYN_DEST2), [13]);
}

/// ★ G-LOOKS, THE LANE OF THE INPUTS (written before its run): the slot's word goes on a lane that keeps its order, and a datagram
/// can come before it. The shard refuses an input that comes before its slot. Required: from the commit on each input goes on the
/// slot's own lane, until D1 says that it has the player; from then on an input is a datagram, as everywhere. The inputs that
/// wait where a hand-over is given up are datagrams too, because System 7 has its slot.
///
/// PREDICTED on the text before: FAILS: each input is a datagram.
///
/// **Example.** A player steps aboard a ship and turns the mouse. The word of the slot is on its way to the ship's computer, and the
/// look of the next tick overtakes it on the net. The ship's computer knew no such player, so the look was lost.
#[test]
fn g_looks_the_inputs_take_the_lane_of_the_slot_until_the_computer_has_the_player() {
    let [slots, datagram] = [MsgClass::Control, MsgClass::Input];
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let before = rig.tick(vec![client_input(4)]);
    assert_eq!(on_their_lanes(&before, SHARD), [(4, datagram)]);
    three_wait(&mut rig, session, XFER, DYN_DEST);
    let sent = rig.tick(vec![commits(session), client_input(9)]);
    let on_its_way = rig.tick(vec![client_input(10)]);
    let lanes = [
        on_their_lanes(&sent, DYN_DEST),
        on_their_lanes(&on_its_way, DYN_DEST),
    ];
    assert_eq!(lanes.concat(), [6, 7, 8, 9, 10].map(|seq| (seq, slots)));
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let there = rig.tick(vec![client_input(11)]);
    assert_eq!(on_their_lanes(&there, DYN_DEST), [(11, datagram)]);

    let mut rig = Rig::new();
    let (session, _) = rig.login();
    three_wait(&mut rig, session, XFER, DYN_DEST);
    let abort = TransferControl::AbortTransfer {
        transfer: XFER,
        session,
    };
    let sent = rig.tick(vec![saga_cmd(abort), client_input(9)]);
    assert_eq!(
        on_their_lanes(&sent, SHARD),
        [6, 7, 8, 9].map(|seq| (seq, datagram))
    );
}

/// ★ G-WAITED, THE COMMIT THAT NEVER CAME: the hand-over was committed, the word of it never came here, and its release does.
/// The head of the player waited for that commit, so it moves the stick now, and D1 hears the inputs 6, 7 and 8 behind its
/// slot, which resumes at the cut. Required too: the release of an earlier hand-over leaves the inputs that wait at the
/// newest one's cut where they are.
///
/// PREDICTED on the text before: FAILS (the slot resumed at the newest input that the gateway read, and the inputs were
/// dropped).
///
/// **Example.** The line between the gateway and the orchestrator is cut for a second while a player steps aboard a ship and
/// turns. The ship's computer has the player, hears what the player did in that second, and nothing of the look is lost.
#[test]
fn g_waited_the_inputs_go_with_the_stick_when_the_commit_never_came() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    three_wait(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![held_by(DYN_DEST, 2)]);
    let ends = rig.tick(vec![release_named(session, XFER, SHARD), client_input(9)]);
    assert_eq!(open_slot_watermarks(&ends, DYN_DEST), [5]);
    assert_eq!(shard_input_seqs(&ends, DYN_DEST), [6, 7, 8, 9]);
    assert_eq!(route_cut(&rig, session), None);

    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    three_wait(&mut rig, session, XFER2, DYN_DEST2);
    let cut = route_cut(&rig, session);
    let earlier = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let went = [SHARD, DYN_DEST, DYN_DEST2].map(|node| shard_input_seqs(&earlier, node));
    assert!(went.concat().is_empty());
    assert_eq!(route_cut(&rig, session), cut);
    let goes = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER2,
        session,
        new_fence: Fence(3),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(shard_input_seqs(&goes, DYN_DEST2), [6, 7, 8]);
}
