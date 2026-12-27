//! WHERE A PLAYER'S STICK GOES, IN ANY ORDER OF THE WORDS (the physics track's F8-15e part (f), ruling PH83; the step 1
//! plan's §3.123): a hand-over's commit and the directory's head of the player both say which computer holds the player,
//! and the newest fence wins. The inputs that wait for a hand-over's destination go with that hand-over.
//!
//! The names: SHARD serves System 7, where the player logs in; D1 and D2 are computers that the cluster started on
//! demand. D1 dies, and the directory gives the player back to SHARD at fence 3.

use super::*;

/// The player crossed from SHARD into D1 at fence 2 and saw its picture. Then D1 died, the directory gave the player back
/// to SHARD at fence 3, and the head that says so was lost: the orchestrator stopped in that moment.
fn at_a_dead_shard() -> (Rig, SessionId) {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    (rig, session)
}

/// The cut of the hand-over `transfer` toward `dest`, after the input 5: what comes after it waits for `dest`.
fn cuts(rig: &mut Rig, session: SessionId, transfer: TransferId, dest: NodeId) -> Option<SeqCut> {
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
    route_cut(rig, session)
}

/// The commit of the hand-over `transfer` at `fence`.
fn commits(session: SessionId, transfer: TransferId, fence: u64) -> Inbound {
    saga_cmd(TransferControl::CommitAuthority {
        transfer,
        session,
        new_fence: Fence(fence),
        subject: XFER_SUBJECT,
    })
}

/// Where the stick goes, and what waits at a cut.
fn stick(rig: &Rig, session: SessionId) -> (NodeId, Option<SeqCut>) {
    let route = route_state(rig, session);
    (route.authority, route.cut)
}

/// ★ G-OWN-PICTURE-HEAD ((kkkkkkk) of the registry): the player is back in System 7, the head that says so was lost, and
/// the player starts a new hand-over toward D2. The restored orchestrator sends the head again, with the release of the
/// first hand-over. The stick goes to SHARD at once, the player stands in the picture that it has of System 7, and that
/// picture stays open until the new one was seen.
///
/// PREDICTED on the text before: FAILS at the first claim (the head moved nothing, because the new hand-over stood before
/// its commit; the release closed the picture of System 7, and the player saw no frame).
///
/// **Example.** A pilot flies into the galaxy and the galaxy's computer dies; the pilot is back at the edge of System 7
/// and flies out again at once. The pilot sees System 7 the whole time, and steers.
#[test]
fn g_own_picture_head_a_player_sees_and_steers_where_it_is_before_the_next_commit() {
    let (mut rig, session) = at_a_dead_shard();
    let _ = rig.tick(vec![client_input(7)]);
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let release = release_named(session, XFER, SHARD);
    let moved = rig.tick(vec![held_by(SHARD, 3), release]);
    assert_eq!(stick(&rig, session), (SHARD, None));
    assert_eq!(open_slot_watermarks(&moved, SHARD), [7]);
    let mut heard = stands_in(0).to_vec();
    heard.push(ServerControlMsg::SubscriptionClosing { sub: SubId(1) });
    assert_eq!(decode_controls(&moved, CLIENT), heard);
    assert_eq!(open_pictures(&rig, session), [(SHARD, SubId(0))]);
    let steers = rig.tick(vec![client_input(8)]);
    assert_eq!(shard_input_seqs(&steers, SHARD), [8]);
    // The new hand-over goes on from there, and ends as each one does.
    let _ = commit_after_prepare(&mut rig, session, XFER2, DYN_DEST2, Fence(4));
    let _ = rig.tick(vec![subscription_ready(DYN_DEST2, session)]);
    let both = [(SHARD, SubId(0)), (DYN_DEST2, SubId(2))];
    assert_eq!(open_pictures(&rig, session), both);
    let _ = rig.tick(vec![release_named(session, XFER2, SHARD)]);
    assert_eq!(open_pictures(&rig, session), both[1..]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST2, 1)]));
}

/// ★ G-HEAD-ABORT: as before, and the new hand-over is given up. No word about the player comes after that: the stick is
/// where the player is already. PREDICTED on the text before: FAILS (the stick stayed at the dead computer until the
/// player's next crossing).
///
/// **Example.** The pilot turns back before the line. The ship answers the stick.
#[test]
fn g_head_abort_the_stick_stays_where_the_player_is_when_a_hand_over_is_given_up() {
    let (mut rig, session) = at_a_dead_shard();
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let _ = rig.tick(vec![held_by(SHARD, 3)]);
    let transfer = XFER2;
    let abort = TransferControl::AbortTransfer { transfer, session };
    let _ = rig.tick(vec![saga_cmd(abort)]);
    let steers = rig.tick(vec![client_input(8)]);
    assert_eq!(shard_input_seqs(&steers, SHARD), [8]);
    assert_eq!(open_pictures(&rig, session), [(SHARD, SubId(0))]);
}

/// ★ G-HEAD-AT-THE-CUT: the head comes while the inputs of the new hand-over wait at its cut. The stick is at SHARD, whose
/// slot resumes at the cut (the input that waits did not go there), and the cut stays: each input after it goes to D2 at
/// the commit, in its order, and none is lost or said twice. PREDICTED on the text before: FAILS at the head (the stick
/// was at the dead computer).
#[test]
fn g_head_at_the_cut_a_head_moves_the_stick_and_leaves_the_cut() {
    let (mut rig, session) = at_a_dead_shard();
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let cut = cuts(&mut rig, session, XFER2, DYN_DEST2);
    let (marker_seq, dest) = (5, DYN_DEST2);
    assert_eq!(cut, Some(SeqCut { marker_seq, dest }));
    let _ = rig.tick(vec![client_input(6)]);
    let moved = rig.tick(vec![held_by(SHARD, 3)]);
    assert_eq!(stick(&rig, session), (SHARD, cut));
    assert_eq!(open_slot_watermarks(&moved, SHARD), [5]);
    let waits = rig.tick(vec![client_input(7)]);
    assert!(shard_input_seqs(&waits, SHARD).is_empty());
    let went = rig.tick(vec![commits(session, XFER2, 4)]);
    assert_eq!(stick(&rig, session), (DYN_DEST2, None));
    assert_eq!(open_slot_watermarks(&went, DYN_DEST2), [5]);
    assert_eq!(shard_input_seqs(&went, DYN_DEST2), [6, 7]);
}

/// ★ G-HEAD-OF-THE-COMMIT: a head can overtake the commit that it tells of. It names the destination of the hand-over, so
/// it waits for that commit, which keeps the picture of System 7 until the new one was seen and brings the inputs that
/// wait. PREDICTED on the text before: PASSES.
#[test]
fn g_head_of_the_commit_a_head_leaves_the_commits_own_news_to_the_commit() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
    let cut = cuts(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![client_input(6)]);
    let early = rig.tick(vec![held_by(DYN_DEST, 2)]);
    assert_eq!(stick(&rig, session), (SHARD, cut));
    assert!(decode_controls(&early, CLIENT).is_empty());
    let went = rig.tick(vec![commits(session, XFER, 2)]);
    assert_eq!(stick(&rig, session), (DYN_DEST, None));
    assert_eq!(open_slot_watermarks(&went, DYN_DEST), [5]);
    assert_eq!(shard_input_seqs(&went, DYN_DEST), [6]);
    assert_eq!(open_pictures(&rig, session), [(SHARD, SubId(0))]);
    // The head that waited says nothing more: the release moves nobody.
    let idle = heads_and_words(&rig);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    assert_eq!(heads_and_words(&rig), idle);
    assert_eq!(open_pictures(&rig, session), [(DYN_DEST, SubId(1))]);
}

/// ★ G-COMMIT-LOST: the commit never came here, and the hand-over ends. The head that waited for it moves the stick, and
/// the cut leaves with the hand-over. An older copy of a head never takes the place of the newer one that waits.
/// PREDICTED on the text before: FAILS (the stick stayed at SHARD, behind a cut that nobody took away: the player's
/// inputs went nowhere until the next hand-over).
#[test]
fn g_commit_lost_a_hand_over_that_ends_without_its_commit_leaves_the_stick_with_the_player() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
    let _ = cuts(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![held_by(DYN_DEST, 4), held_by(DYN_DEST, 2)]);
    let ends = rig.tick(vec![release_named(session, XFER, SHARD)]);
    assert_eq!(stick(&rig, session), (DYN_DEST, None));
    assert_eq!(open_slot_watermarks(&ends, DYN_DEST), [5]);
    let steers = rig.tick(vec![client_input(6)]);
    assert_eq!(shard_input_seqs(&steers, DYN_DEST), [6]);
    let copy = heads_and_words(&rig);
    let _ = rig.tick(vec![held_by(DYN_DEST, 4)]);
    assert_eq!(heads_and_words(&rig), (copy.0, copy.1 + 1, copy.2));
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 1)]));
}

/// ★ G-COMMIT-LATE: D2 died after the commit, and the directory gave the player to D1 at fence 5. That head comes first and
/// the commit at fence 4 after it. The stick stays with D1, and the inputs that waited go there. PREDICTED on the text
/// before: FAILS (the commit moved the stick to the dead D2). ★ D1's slot resumes at the cut, so D1 takes each of them (a
/// review's finding: the slot had resumed at the newest input that the gateway read, and D1 dropped input 6).
#[test]
fn g_commit_late_a_commit_that_a_newer_head_overtook_moves_nobody() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST2)]);
    let _ = cuts(&mut rig, session, XFER, DYN_DEST2);
    let _ = rig.tick(vec![client_input(6)]);
    let head = rig.tick(vec![held_by(DYN_DEST, 5)]);
    assert_eq!(open_slot_watermarks(&head, DYN_DEST), [5]);
    let _ = rig.tick(vec![client_input(7)]);
    let late = rig.tick(vec![commits(session, XFER, 4)]);
    assert_eq!(stick(&rig, session), (DYN_DEST, None));
    assert!(open_slot_watermarks(&late, DYN_DEST2).is_empty());
    assert_eq!(shard_input_seqs(&late, DYN_DEST), [6, 7]);
    let transfer = XFER;
    let answer = TransferControlAck::Committed { transfer };
    assert_eq!(acks_to_orch(&late), [answer]);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 1)]));
}

/// ★ G-HEAD-DISPLACED: the commit never came here, the head of the player waits for it, and the next hand-over takes the
/// place of that one. The head moves the stick at once: the player is at D1, and the new hand-over starts there. PREDICTED
/// with the line taken out that hands the head on (the control f11): FAILS (the stick stays at SHARD).
///
/// **Example.** A pilot flies into the galaxy while the gateway's line to the orchestrator is bad, and flies on into
/// System 8. The ship answers the stick between the two edges.
#[test]
fn g_head_displaced_a_head_moves_the_stick_when_the_next_hand_over_takes_the_place() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
    let _ = rig.tick(vec![held_by(DYN_DEST, 2)]);
    assert_eq!(stick(&rig, session), (SHARD, None));
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    assert_eq!(stick(&rig, session), (DYN_DEST, None));
    let steers = rig.tick(vec![client_input(6)]);
    assert_eq!(shard_input_seqs(&steers, DYN_DEST), [6]);
    let both = BTreeMap::from([(DYN_DEST, 1), (DYN_DEST2, 1)]);
    assert_eq!(roster(&rig), both);
    let _ = commit_after_prepare(&mut rig, session, XFER2, DYN_DEST2, Fence(4));
    assert_eq!(stick(&rig, session), (DYN_DEST2, None));
}

/// ★ G-CUT-ENDS: a new hand-over takes the place of one that stands at its cut (its abort is late). The cut leaves with the
/// older one, so the stick works until the new one's own cut. PREDICTED on the text before: FAILS (the inputs waited at
/// the older cut).
#[test]
fn g_cut_ends_a_cut_leaves_with_the_hand_over_that_made_it() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DYN_DEST)]);
    let _ = cuts(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    assert_eq!(stick(&rig, session), (SHARD, None));
    let steers = rig.tick(vec![client_input(6)]);
    assert_eq!(shard_input_seqs(&steers, SHARD), [6]);
    // The late abort of the older one says nothing about the newer.
    let transfer = XFER;
    let abort = TransferControl::AbortTransfer { transfer, session };
    let _ = rig.tick(vec![saga_cmd(abort)]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST2, 1)]));
}
