//! ★ G-CRATE-ENDS, THE ORCHESTRATOR'S PART (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1
//! (lllllllllllll)): A LOOSE THING'S HAND-OVER ENDS ONLY WHERE ITS SOURCE HOLDS NO COPY OF IT, OR CAN HOLD NONE. What a silent
//! source gives at the deadlines of each phase, the destination that holds the thing already, and what a request needs to
//! start a new hand-over. Each prediction was written before its run.
//!
//! The deadlines stand on F8-1's rig ([`n9`](super::n9)): the shipped cloud set at 20 ticks a second, so D-3's horizon is
//! 140 ticks; the hand-over is stored at tick 0, its deadlines fall at ticks 8, 16, 24 and so on, and its budget is 24
//! ticks.
//!
//! **Example.** A crate flies from System 7 into the galaxy, and in that moment the cable of System 7's computer breaks. The
//! computer runs on and holds the crate's old copy. Nobody may forget that copy, however long the cable stays broken.

use super::n9::{LAST, NOTICES, rig_directory, rig_liveness, runtime_with};
use super::*;
use BatchHandoffPhase as P;

/// What becomes of System 7's computer, the source.
#[derive(Clone, Copy)]
enum Fate {
    /// Its cable is broken for the whole run: the re-dials' notices come, and nobody knows more.
    CutOff,
    /// Its process ends in tick 10, and the launcher says so.
    Ends,
    /// Its cable is broken, and another computer takes System 7's realm in tick 200.
    RealmMoves,
    /// Its cable is broken, and it speaks again in tick 200.
    SpeaksAgain,
}

/// The tick in which the realm moves or the source speaks again.
const LATER: u64 = 200;

/// A hand-over's run: the last tick in which a word went to the source; its phase at the end (`None`: it ended); and the
/// counts: the deaths of a source that the orchestrator resolved, the crates that it counted as lost with their source, and
/// the deadlines at which it waited for a silent source.
type Run = (Option<u64>, Option<P>, [u64; 3]);

/// The run of a loose hand-over that begins in `phase` while its source meets `fate`.
fn run(phase: P, fate: Fate) -> Run {
    let begins = SagaState::BatchHandoff {
        phase,
        new_fence: Fence(2),
    };
    let mut runtime = runtime_with(begins, rig_liveness());
    let mut dir = rig_directory();
    let realm = DirectoryKey::Realm(FROM_REALM);
    let held = Fence(1);
    let _ = dir.grant(realm, AuthorityRef::Shard(SOURCE), held, UniverseTick(0));
    let mut last_word = None;
    for t in 1..=LAST {
        let is_over = matches!(fate, Fate::Ends) & (t > 10);
        let ended = |node: NodeId| is_over & (node == SOURCE);
        let mut outbox = OutboundBox::default();
        let now = UniverseTick(t);
        scan_deadlines_with(
            &mut runtime,
            &mut dir,
            &mut outbox,
            EpochId(1),
            now,
            &ended,
            &ended,
        );
        let said = !flows_to_node(&outbox, SOURCE).is_empty();
        last_word = said.then_some(t).or(last_word);
        let spoke = matches!(fate, Fate::SpeaksAgain) & (t >= LATER);
        if NOTICES.contains(&t) & !matches!(fate, Fate::Ends) & !spoke {
            runtime.liveness.record_unreachable(SOURCE, now);
        }
        if spoke & (t == LATER) {
            runtime.liveness.record_ack(SOURCE);
        }
        if matches!(fate, Fate::RealmMoves) & (t == LATER) {
            let _ = dir.commit_cas(realm, held, AuthorityRef::Shard(THIRD), now);
        }
    }
    let ends_in = runtime.sagas.get(&XFER).and_then(|live| match live.state {
        SagaState::BatchHandoff { phase, .. } => Some(phase),
        _ => None,
    });
    let counts = [
        runtime.source_unreachable_resolutions(),
        runtime.batch_lost_source_crash(),
        runtime.source_silent_deadlines(),
    ];
    (last_word, ends_in, counts)
}

/// The six phases, in the order of the tables below.
const PHASES: [P; 6] = [
    P::AwaitAdopt,
    P::AwaitRelease,
    P::AwaitPromote,
    P::PromoteAlone,
    P::AwaitComplete,
    P::KeepAtSource,
];

/// ★ A SOURCE THAT IS ONLY CUT OFF ENDS NOTHING, AND NOBODY CALLS TO IT. The latch comes at tick 31, and the first deadline
/// past the horizon is tick 152. Required, exact:
/// - before the adopt the source keeps the crate: the word that says so goes in tick 152, and then none goes;
/// - once the destination has the crate it is promoted alone (one resolved death);
/// - behind the proof, and where the source keeps the crate, the hand-over waits: the last word goes in tick 144, and each
///   later deadline counts (32 of them up to tick 400);
/// - nothing is counted as lost.
///
/// PREDICTED on the text before the rule: does not build; its behaviour: `AwaitAdopt` and `KeepAtSource` end with one lost
/// crate each, and `AwaitComplete` ends.
#[test]
fn g_crate_ends_a_source_that_is_only_cut_off_ends_nothing() {
    assert_eq!(
        PHASES.map(|phase| run(phase, Fate::CutOff)),
        [
            (Some(152), Some(P::KeepAtSource), [0, 0, 32]),
            (Some(144), Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [0, 0, 0]),
            (Some(144), Some(P::AwaitComplete), [0, 0, 32]),
            (Some(144), Some(P::KeepAtSource), [0, 0, 32]),
        ],
        "[G-CRATE-ENDS, cut off] (the last word to the source, the phase at the end, [resolved, lost, waited])"
    );
}

/// ★ A SOURCE THAT CAN HOLD NO COPY ANY MORE ENDS THE HAND-OVER. Required, exact:
/// - its process ended in tick 10: the deadline at 16 reads it, and the one at 40 is past the budget. A crate that the
///   source held alone is counted as lost, a hand-over behind its proof ends, and a crate that the destination has is
///   promoted alone;
/// - its cable is broken, and another computer takes the realm that the crate left in tick 200: the waiting hand-overs end at
///   the next deadline, tick 208, behind seven deadlines of waiting.
#[test]
fn g_crate_ends_a_source_that_can_hold_no_copy_ends_the_hand_over() {
    assert_eq!(
        PHASES.map(|phase| run(phase, Fate::Ends)),
        [
            (Some(32), None, [0, 1, 0]),
            (Some(32), Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [0, 0, 0]),
            (Some(32), None, [1, 0, 0]),
            (Some(32), None, [0, 1, 0]),
        ],
        "[G-CRATE-ENDS, its process ended] (the last word to the source, the phase at the end, [resolved, lost, waited])"
    );
    assert_eq!(
        PHASES.map(|phase| run(phase, Fate::RealmMoves)),
        [
            (Some(152), None, [0, 1, 7]),
            (Some(144), Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [0, 0, 0]),
            (Some(144), None, [1, 0, 7]),
            (Some(144), None, [0, 1, 7]),
        ],
        "[G-CRATE-ENDS, its realm moved] (the last word to the source, the phase at the end, [resolved, lost, waited])"
    );
}

/// ★ THE SOURCE'S FIRST WORD BRINGS THE WORDS TO IT BACK. Its cable is whole again in tick 200. Required, exact: a hand-over
/// that waited says its word again from the next deadline on, up to the last one (tick 400), because this run gives no
/// answer; and nothing is counted as lost.
#[test]
fn g_crate_ends_the_words_go_again_when_the_source_speaks() {
    assert_eq!(
        PHASES.map(|phase| run(phase, Fate::SpeaksAgain)),
        [
            (Some(400), Some(P::KeepAtSource), [0, 0, 7]),
            (Some(144), Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [1, 0, 0]),
            (None, Some(P::PromoteAlone), [0, 0, 0]),
            (Some(400), Some(P::AwaitComplete), [0, 0, 7]),
            (Some(400), Some(P::KeepAtSource), [0, 0, 7]),
        ],
        "[G-CRATE-ENDS, it speaks again] (the last word to the source, the phase at the end, [resolved, lost, waited])"
    );
}

/// ★ ONLY THE COMPUTER THAT HOLDS THE CRATE'S REALM STARTS ITS HAND-OVER. System 7's computer asks for a crate at System 7's
/// fence 2. Required, exact, as (a grant came, the open hand-overs, the requests counted as unattested): nothing starts
/// where the directory has no record of System 7, where it names another computer, or where it names this one at a newer
/// fence; the same request starts its hand-over where the directory names this computer at that fence, or at an older one (an
/// orchestrator that read an older record from its disk).
///
/// **Example.** The cable of System 7's old computer is whole again, and another computer runs System 7 now. The old
/// computer still asks for its crates to leave. Nothing starts, and it drops them when it hears who runs System 7.
#[test]
fn g_crate_ends_only_the_holder_of_a_things_realm_starts_its_hand_over() {
    let asks = |holder: Option<(NodeId, Fence)>| {
        let mut rig = Rig::new();
        let to = DirectoryKey::Realm(TO_REALM);
        rig.grant_key(to, AuthorityRef::Shard(DEST), Fence(4));
        if let Some((node, fence)) = holder {
            let from = DirectoryKey::Realm(FROM_REALM);
            rig.grant_key(from, AuthorityRef::Shard(node), fence);
        }
        let _ = rig.drain_source();
        rig.transient_crossing_request_by(false, transient_req(Fence(2)));
        let granted = !rig.drain_source().is_empty();
        let unattested = rig.count(SagaRuntimeRes::transient_request_unattested);
        (granted, rig.live(), unattested)
    };
    let holders = [
        None,
        Some((THIRD, Fence(2))),
        Some((SOURCE, Fence(3))),
        Some((SOURCE, Fence(2))),
        Some((SOURCE, Fence(1))),
    ];
    let (starts, nothing) = ((true, 1, 0), (false, 0, 1));
    assert_eq!(
        holders.map(asks),
        [nothing, nothing, nothing, starts, starts],
        "[G-CRATE-ENDS, who asks] (a grant came, open hand-overs, unattested requests)"
    );
}

/// ★ A HAND-OVER THAT STARTED A SECOND TIME ENDS AT ITS DESTINATION'S WORD. A late request started an ended hand-over
/// again, so it waits for its adopt, and the destination holds the crate by that very hand-over already. Required, exact:
/// "no copy" of the destination changes nothing there; its proof "promoted" moves the hand-over on, and the source hears
/// that its copy is over; the source's word ends it.
///
/// **Example.** A crate came from System 7 into System 8, and an old request of System 7 comes a second later. System 8 says
/// "I hold this crate already", and one second later nobody remembers the request.
#[test]
fn g_crate_ends_a_hand_over_that_started_a_second_time_ends_at_the_destinations_proof() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    let to = DirectoryKey::Realm(TO_REALM);
    rig.grant_key(to, AuthorityRef::Shard(DEST), realm_fence);
    rig.transient_crossing_request(transient_req(Fence(2)));
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let waits = rig.saga_state(batch);
    dest_proves(&mut rig, batch, 0, CopyOutcome::NoCopy);
    let still = rig.saga_state(batch);
    let _ = rig.drain_source();
    dest_proves(&mut rig, batch, 0, CopyOutcome::Promoted);
    let told = rig.drain_source().contains(&retire_of(batch, realm_fence));
    let proven = rig.saga_state(batch);
    rig.drop_applied_of(batch, TRANSIENT_COMPLETE_STEP);
    assert_eq!(
        waits, still,
        "[G-CRATE-ENDS, a second time] \"no copy\" changes nothing"
    );
    assert_eq!(
        (proven, told, rig.live()),
        (await_complete(realm_fence), true, 0),
        "[G-CRATE-ENDS, a second time] (behind the proof, the source heard it, the open hand-overs at the end)"
    );
}
