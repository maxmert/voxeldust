//! ★ G-FOLLOWS, THE ORCHESTRATOR'S PART (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4; D-PHYS-1 (iiiiiiiiiiiii) and
//! (hhhhhhhhhhhhhh)): A HAND-OVER GOES INTO A REALM, AND THE DIRECTORY SAYS WHICH COMPUTER HAS THAT REALM NOW. Each prediction was
//! written before its run.
//!
//! A computer that nobody hears loses its realm, and another computer runs the realm some thirteen seconds behind its last word;
//! where its program crashed, a second later or more. A hand-over into that realm named the old computer to its end, and no word
//! of that computer could end it: the loose things that it took went with its realm, and it takes no player and no ship for a
//! realm that it does not have. So at each deadline the orchestrator reads who has the realm that the thing goes into, or, behind
//! a re-home, the realm of its flushed place. Where that is another computer:
//! - a loose thing's hand-over goes on with that computer. It says whether it has the thing, because the thing can lie in the
//!   realm's own file; where it has not, the source gives the thing once more, to it;
//! - a player or a ship goes with its record to the holder of the realm of that place. Where it goes down into a realm, that is
//!   the realm's new computer. Where it goes up, it is the computer of the realm that it left.
//!
//! And a word about such a hand-over counts only from the computer that has the realm. That holds for the gateway's word too: "the
//! player sees their next picture" counts only where the computer of that picture has the realm of the player's place.
//!
//! **Example.** The galaxy's computer loses its cable in the moment in which a player flies out of System 7. Thirteen seconds
//! later another computer runs the galaxy. The player is at System 7's edge again, and they fly into the galaxy on its new
//! computer. Before, the player waited for good.
//!
//! **Example.** The galaxy's program crashes in the moment in which a crate flies out of System 7. The next one runs less than a
//! second later, and the crate goes into the galaxy there. Before, the crate was lost. (★ Where the next one runs later, the
//! hand-over gives the crate up first: D-PHYS-1 (oooo). These gates move the realm by hand and sooner, so the rule holds on the
//! day on which a crate waits longer too.)

use super::n9::{rig_directory, rig_liveness, runtime_with};
use super::no_copy::{Thing, clock, head_of, hull, player, send, waiting};
use super::*;
use BatchHandoffPhase as P;
use vd_wire::intershard::{
    CrossingAborted, TRANSIENT_BATCH_STEP, TransferStepRejectReason, TransientReSolicit,
};
use vd_wire::seams::directory::OwnerRecord;

/// The phases of a loose hand-over with no proof that the thing lives in its next realm.
const WAITS: [P; 4] = [
    P::AwaitAdopt,
    P::AwaitRelease,
    P::AwaitPromote,
    P::PromoteAlone,
];

/// A loose hand-over in `phase`, at the realm fence 2.
fn loose(phase: P) -> SagaState {
    SagaState::BatchHandoff {
        phase,
        new_fence: Fence(2),
    }
}

/// A durable hand-over that waits in its promote at the fence 2.
fn promoting(promote_acked: bool, rehome_target: Option<NodeId>) -> SagaState {
    SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked,
        dest_delivered: false,
        rehome_target,
    }
}

/// The event of a deadline in tick 30 where the directory says `held`. The computers `dead` are latched dead since tick 0, past
/// their budget (the rig's horizon is 0). With the event, whether a death is still counted behind it.
fn deadline(state: SagaState, held: HeldBy, dead: &[NodeId]) -> (SagaEvent, bool) {
    let mut liveness = LivenessTracker::new(LivenessTuning::default());
    for node in dead {
        liveness.record_unreachable(*node, UniverseTick(0));
    }
    let mut counted = Some((DEST, UniverseTick(0)));
    let event = rehome_event_for(
        &state,
        &ctx(DurabilityClass::Durable, Fence(1)),
        &wire_only(&liveness),
        &mut counted,
        &SagaTuning::default(),
        UniverseTick(30),
        &BTreeMap::new(),
        &CapRequest::default(),
        &held,
    );
    (event, counted.is_some())
}

/// ★ G-FOLLOWS 1 (a), THE ADDRESS OF A LOOSE THING'S HAND-OVER. Required, exact, as (the go-decision that is written, the
/// destination, the fence of its realm, the state, the number of the destination's copy):
/// - in each phase with no proof that the thing lives in its next realm: another computer has that realm: the hand-over takes that
///   computer and the realm's new fence, with a go-decision that names them; its phase stays, and it forgets the number of the old
///   computer's copy. The same computer or nobody has the realm: nothing changes;
/// - behind the proof, where the source keeps the thing, and for a player's or a ship's hand-over: nothing changes.
///
/// PREDICTED with the rule off: FAILS at the first phase (nothing changes).
#[test]
fn g_follows_1_a_loose_things_hand_over_takes_the_computer_of_its_realm() {
    let with = |node: NodeId| {
        Some(OwnerRecord {
            fence: Fence(3),
            ..rec(node, 100)
        })
    };
    let goes = |state: SagaState, now_with: Option<OwnerRecord>| {
        let mut live = live_in(state, DurabilityClass::Transient);
        live.adopt = Some(DEST_ADOPT);
        let went = goes_on_with_its_realm(&mut live, now_with);
        let (dest, fence) = (live.ctx.dest, live.ctx.expected_fence);
        (went, dest, fence, live.state, live.adopt)
    };
    let go = BatchGo {
        batch: BatchId(XFER),
        fence: Fence(3),
        source: SOURCE,
        dest: THIRD,
    };
    let stays = |state: SagaState| (None, DEST, Fence(1), state, Some(DEST_ADOPT));
    for phase in WAITS {
        let goes_on = SagaState::BatchHandoff {
            phase,
            new_fence: Fence(3),
        };
        let state = loose(phase);
        assert_eq!(
            [with(THIRD), with(DEST), None].map(|realm| goes(state, realm)),
            [
                (Some(go), THIRD, Fence(3), goes_on, None),
                stays(state),
                stays(state)
            ],
            "[G-FOLLOWS 1 (a), {phase:?}] its realm is with another computer, with the same one, with nobody"
        );
    }
    let others = [
        loose(P::AwaitComplete),
        loose(P::KeepAtSource),
        promoting(false, None),
        promoting(true, Some(SOURCE)),
    ];
    assert_eq!(
        others.map(|state| goes(state, with(THIRD))),
        others.map(stays),
        "[G-FOLLOWS 1 (a)] behind the proof, in the keep, and for a player or a ship"
    );
}

/// ★ G-FOLLOWS 1 (b), A PLAYER'S AND A SHIP'S DEADLINE in the promote, acknowledged or not. Required, exact:
/// - another computer holds the realm that the thing goes into: the thing goes to the living holder of the realm of its flushed
///   place, wherever that is; it waits where that realm has no holder, or a dead one;
/// - behind a re-home the realm of the flushed place alone is read;
/// - the old computer, nobody, or no record of the thing: it waits.
///
/// PREDICTED with the reading off: each `ReHomeTo` is a plain timeout.
#[test]
fn g_follows_1_a_durable_things_deadline_reads_who_holds_its_realm() {
    let by = |thing: NodeId, place: Option<NodeId>, entered: Option<NodeId>| HeldBy {
        thing: Some(thing),
        place,
        left: None,
        entered,
    };
    let (new, went_back) = (Some(THIRD), Some(SOURCE));
    let to = |target: NodeId| (SagaEvent::ReHomeTo { target }, false);
    let waits = (SagaEvent::Timeout, false);
    for acked in [false, true] {
        let first = promoting(acked, None);
        let behind = promoting(acked, went_back);
        assert_eq!(
            [
                deadline(first, by(DEST, new, new), &[]),
                deadline(first, by(DEST, went_back, new), &[]),
                deadline(first, by(DEST, None, new), &[]),
                deadline(first, by(DEST, new, new), &[THIRD]),
                deadline(first, by(DEST, went_back, Some(DEST)), &[]),
                deadline(first, by(DEST, went_back, None), &[]),
                deadline(behind, by(SOURCE, went_back, new), &[]),
                deadline(behind, by(SOURCE, new, new), &[]),
                deadline(
                    first,
                    HeldBy {
                        thing: None,
                        ..by(DEST, new, new)
                    },
                    &[]
                ),
            ],
            [
                to(THIRD),
                to(SOURCE),
                waits,
                waits,
                waits,
                waits,
                waits,
                to(THIRD),
                waits,
            ],
            "[G-FOLLOWS 1 (b), acknowledged {acked}] (the event, a death still counted)"
        );
    }
}

/// What becomes of the computer of the realm that a thing goes into. Its cable breaks in tick 0.
#[derive(Clone, Copy)]
enum Cable {
    /// It stays broken, and nobody else gets the realm.
    StaysBroken,
    /// It stays broken, and another computer holds the realm from tick 148 on.
    AndTheRealmMoves,
    /// Another computer holds the realm from tick 148 on, and the cable is whole again in tick 200.
    HealsBehindTheMove,
}

/// The first tick behind the silent computer's lease (40 ticks) and the longest time for which it can go on (100 ticks), with
/// some ticks for the start of the realm's new computer.
const MOVES: u64 = 148;

/// The ticks in which the link says that nothing reaches the silent computer ([`G-SILENT`](super::silent)).
const LINK_SAYS: [u64; 6] = [107, 115, 131, 163, 227, 327];

/// The last tick of a run.
const LAST: u64 = 400;

/// The messages of a run, each with its tick and its receiver, up to [`LAST`]: the deadlines of `runtime`'s hand-over into
/// `TO_REALM`, whose computer (`DEST`) meets `cable`. The realm goes to `THIRD`, and from tick 300 on to `FOURTH` where `twice`
/// says so.
fn said(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    cable: Cable,
    twice: bool,
) -> Vec<(u64, NodeId, InterShardFlow)> {
    let realm = DirectoryKey::Realm(TO_REALM);
    let holder = |node: NodeId| AuthorityRef::Shard(node);
    let start = UniverseTick(0);
    let _ = dir.grant(realm, holder(DEST), Fence(1), start);
    let from = DirectoryKey::Realm(FROM_REALM);
    let _ = dir.grant(from, holder(SOURCE), Fence(1), start);
    let moves = !matches!(cable, Cable::StaysBroken);
    let heals = matches!(cable, Cable::HealsBehindTheMove);
    let mut words = Vec::new();
    for t in 1..=LAST {
        let now = UniverseTick(t);
        let mut outbox = OutboundBox::default();
        scan_deadlines(runtime, dir, &mut outbox, EpochId(1), now);
        for to in [SOURCE, DEST, THIRD, FOURTH] {
            let sent = flows_to_node(&outbox, to);
            words.extend(sent.into_iter().map(|word| (t, to, word)));
        }
        if LINK_SAYS.contains(&t) & !(heals & (t > 200)) {
            runtime.liveness.record_unreachable(DEST, now);
        }
        if heals & (t == 200) {
            runtime.liveness.record_ack(DEST);
        }
        if moves & (t == MOVES) {
            let _ = dir.commit_cas(realm, Fence(1), holder(THIRD), now);
        }
        if moves & twice & (t == 300) {
            let _ = dir.commit_cas(realm, Fence(2), holder(FOURTH), now);
        }
    }
    words
}

/// A third computer that can hold a realm.
const FOURTH: NodeId = NodeId(6);

/// A crate's run: the first word in tick [`MOVES`] or later (its tick, its receiver, the computer that it names); the tick in
/// which the source is told that the crate is lost; and the hand-over's state and destination at the end (`None`: it ended).
type CrateRun = (
    Option<(u64, NodeId, Option<NodeId>)>,
    Option<u64>,
    Option<(SagaState, NodeId)>,
);

/// The run of a loose hand-over that begins in `phase`.
fn crate_run(phase: P, cable: Cable) -> CrateRun {
    let mut runtime = runtime_with(loose(phase), rig_liveness());
    let words = said(&mut runtime, &mut rig_directory(), cable, false);
    let names = |word: &InterShardFlow| match word {
        InterShardFlow::TransientReSolicit(ask) => Some(ask.dest),
        _ => None,
    };
    let behind = words.iter().find(|(t, _, _)| *t >= MOVES);
    let is_lost = |word: &InterShardFlow| matches!(word, InterShardFlow::TransientAbandon(_));
    let given_up = words.iter().find(|(_, _, word)| is_lost(word));
    let ends_in = runtime.sagas.get(&XFER);
    (
        behind.map(|(t, to, word)| (*t, *to, names(word))),
        given_up.map(|(t, _, _)| *t),
        ends_in.map(|live| (live.state, live.ctx.dest)),
    )
}

/// ★ G-FOLLOWS 2 (a), A CRATE AT THE DEADLINES. Its next realm's computer falls silent in tick 0; the deadlines fall each 8 ticks.
/// Required, exact, for each phase that waits for that realm:
/// - another computer has the realm from tick 148 on: in tick 152 the hand-over goes on with that computer, whatever becomes of the
///   old one. The source is asked to give the crate to it (before the adopt), is told once more to let the crate go (the release),
///   or that computer is asked for the crate (the promote). The crate is never given up;
/// - nobody else gets the realm: the crate is given up in tick 248, the first deadline behind the death's first notice (107) and
///   the horizon (140), as before (D-7d's choice 1 stands).
///
/// PREDICTED with the rule off: in tick 152 each word goes to the old computer or names it; given up in tick 248 where the cable
/// stays broken; where it is whole again, the hand-over waits for good (the old computer has nothing for that realm).
#[test]
fn g_follows_2_a_crates_hand_over_goes_on_with_its_realms_new_computer() {
    let first = |to: NodeId, names: Option<NodeId>| Some((152, to, names));
    let words = |to: NodeId| {
        [
            first(SOURCE, Some(to)),
            first(SOURCE, None),
            first(to, None),
            first(to, None),
        ]
    };
    let [adopt, release, promote, alone] = words(THIRD);
    let goes_on = |word, phase: P| (word, None, Some((loose(phase), THIRD)));
    let moved = [
        goes_on(adopt, P::AwaitAdopt),
        goes_on(release, P::AwaitRelease),
        goes_on(promote, P::AwaitPromote),
        goes_on(alone, P::PromoteAlone),
    ];
    assert_eq!(
        [
            WAITS.map(|phase| crate_run(phase, Cable::AndTheRealmMoves)),
            WAITS.map(|phase| crate_run(phase, Cable::HealsBehindTheMove)),
            WAITS.map(|phase| crate_run(phase, Cable::StaysBroken)),
        ],
        [
            moved,
            moved,
            words(DEST).map(|word| (word, Some(248), None))
        ],
        "[G-FOLLOWS 2 (a)] (the first word behind the move, given up in tick, the hand-over at the end), by phase"
    );
}

/// What a computer says about a loose hand-over.
#[derive(Clone, Copy)]
enum Word {
    /// "I took the batch": a copy with a new number.
    Adopted,
    /// Its answer to the promote, by the number that the hand-over has.
    Proof(CopyOutcome),
    /// "I cannot place the batch, and I hold nothing of it."
    Refused,
    /// The thing asks to leave that computer's realm, in the stay that this hand-over began.
    AsksToLeave,
}

/// Who has the realm that the crate goes into, when the word comes.
#[derive(Clone, Copy)]
enum With {
    /// The computer that the hand-over began with (`DEST`).
    TheOldOne,
    /// Nobody: its new computer still starts.
    Nobody,
    /// Another computer (`THIRD`), since a moment: the next deadline did not come.
    TheNewOne,
    /// Another computer (`THIRD`), and a deadline came.
    TheNewOneSinceADeadline,
}

/// Behind a word: the phase, the number of the destination's copy, what went to the source, and what went to the speaker.
type Behind = (P, Option<u64>, Vec<InterShardFlow>, Vec<InterShardFlow>);

/// The number of the crate's hand-over from System 7 into System 8.
fn batch() -> TransferId {
    transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY)
}

/// The orchestrator with the crate's hand-over in `phase` toward `DEST`, whose realm stands at the fence 4.
fn waits_in(phase: P) -> Rig {
    if phase == P::PromoteAlone {
        return promoted_alone().0;
    }
    let mut rig = Rig::new();
    let realm = DirectoryKey::Realm(TO_REALM);
    rig.grant_key(realm, AuthorityRef::Shard(DEST), Fence(4));
    rig.transient_crossing_request(transient_req(Fence(2)));
    if phase != P::AwaitAdopt {
        rig.batch_adopted(batch());
    }
    if phase == P::AwaitPromote {
        rig.drop_applied_of(batch(), TRANSIENT_RELEASE_STEP);
    }
    rig
}

/// The crate's hand-over waits in `phase`, its realm is `with` a computer, and `from` says `word`.
fn behind_a_word(phase: P, with: With, from: NodeId, word: Word) -> Behind {
    behind_words(phase, with, from, &[word])
}

/// [`behind_a_word`] for several words, each in a tick of its own: what the last one did.
fn behind_words(phase: P, with: With, from: NodeId, words: &[Word]) -> Behind {
    let mut rig = waits_in(phase);
    let mut third = rig.hub.register(THIRD, 64);
    let realm = DirectoryKey::Realm(TO_REALM);
    if !matches!(with, With::TheOldOne) {
        rig.revoke_key(realm, Fence(4));
    }
    if matches!(with, With::TheNewOne | With::TheNewOneSinceADeadline) {
        rig.grant_key(realm, AuthorityRef::Shard(THIRD), Fence(5));
    }
    if matches!(with, With::TheNewOneSinceADeadline) {
        for _ in 0..SagaTuning::default().redrive_deadline_ticks {
            rig.settle();
        }
    }
    for word in words {
        let _ = (rig.drain_source(), rig.drain_dest(), third.drain_inbound());
        let flow = said_as(*word, rig.adopt_of(batch()));
        let speaker = if from == THIRD {
            &mut third
        } else {
            &mut rig.dest
        };
        let bytes = vd_sim::io::bytes(postcard::to_allocvec(&flow).expect("encode"));
        speaker.send(ORCH, MsgClass::Saga, bytes).expect("sent");
        rig.settle();
    }
    let (heard, at_dest) = (third.drain_inbound(), rig.drain_dest());
    let to_speaker = if from == THIRD { heard } else { at_dest };
    let state = rig.saga_state(batch());
    let is = WAITS.into_iter().chain([P::AwaitComplete, P::KeepAtSource]);
    let phases: Vec<P> = is.filter(|phase| is_in(state, *phase)).collect();
    (
        phases[0],
        rig.adopt_of(batch()),
        decoded(&rig.drain_source()),
        decoded(&to_speaker),
    )
}

/// `word` on the wire, where the hand-over has the number `adopt`.
fn said_as(word: Word, adopt: Option<u64>) -> InterShardFlow {
    let ack = InterShardFlow::TransferAck;
    match word {
        Word::Adopted => ack(TransferAck::CopyAdopted {
            transfer_id: batch(),
            step_id: TRANSIENT_BATCH_STEP,
            adopt: DEST_ADOPT_AGAIN,
        }),
        Word::Proof(outcome) => ack(TransferAck::PromoteProof {
            transfer_id: batch(),
            step_id: TRANSIENT_DROP_STEP,
            adopt: adopt.unwrap_or(0),
            outcome,
        }),
        Word::Refused => ack(TransferAck::Rejected {
            transfer_id: batch(),
            step_id: TRANSIENT_BATCH_STEP,
            reason: TransferStepRejectReason::SpatialPrecondition,
        }),
        Word::AsksToLeave => InterShardFlow::TransientCrossingRequest(TransientCrossingRequest {
            from_realm: TO_REALM,
            to_realm: FROM_REALM,
            ..transient_req_in_stay(Fence(5), batch())
        }),
    }
}

/// Whether a loose hand-over in `state` stands in `phase`.
fn is_in(state: SagaState, phase: P) -> bool {
    matches!(state, SagaState::BatchHandoff { phase: at, .. } if at == phase)
}

/// The word to the source that its copy is over, at the realm's fence.
fn is_over(fence: u64) -> InterShardFlow {
    InterShardFlow::ReleaseComplete(TransientHandoff {
        transfer: batch(),
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(fence),
    })
}

/// The word to the source that it keeps the crate.
fn keeps() -> InterShardFlow {
    InterShardFlow::CrossingAborted(CrossingAborted {
        subject: subject(),
        transfer: batch(),
    })
}

/// The word to the source that it gives the crate to `dest` once more, whose realm stands at the fence `fence`.
fn gives_it_to(dest: NodeId, fence: u64) -> InterShardFlow {
    InterShardFlow::TransientReSolicit(TransientReSolicit {
        transfer: batch(),
        step_id: RE_SOLICIT_STEP,
        subject: subject(),
        dest,
        to_realm: TO_REALM,
        dst_realm_fence: Fence(fence),
    })
}

/// The word to the source that it lets the crate go, at the realm's fence.
fn lets_it_go(fence: u64) -> InterShardFlow {
    InterShardFlow::TransientRelease(TransientHandoff {
        transfer: batch(),
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(fence),
    })
}

/// The answers of a promote that say that the crate lives in its next realm, or that its batch ended there.
const LIVES: [Word; 2] = [
    Word::Proof(CopyOutcome::Promoted),
    Word::Proof(CopyOutcome::Ended),
];

/// ★ G-FOLLOWS 2 (b), THE WORDS OF A COMPUTER THAT HAS NOT THE REALM. Another computer has it, or nobody has it yet; the next
/// deadline did not come, or it came. Required, exact, for each phase and each word of the old computer:
/// - "I took the batch" gets the discard of that copy, and nothing else happens;
/// - "it lives here", "it ended here", "I hold nothing", and a request of the crate from there: nothing happens;
/// - "I cannot place it": before the adopt, where the next deadline did not come, the source keeps the crate, because no promote
///   ever left. In each other case nothing happens.
///
/// **Example.** The galaxy's old computer took a crate and says so into a broken cable. Another computer runs the galaxy, and the
/// cable is whole again. The old computer drops the crate when it hears that, so its word ends nothing: System 7 still has the
/// crate, and gives it to the galaxy's new computer. (Today the crate is given up before that, D-PHYS-1 (oooo).)
///
/// PREDICTED with the rule off: FAILS at the first claim: the old computer's word moves the hand-over on, and the crate is lost.
#[test]
fn g_follows_2_b_no_word_of_a_computer_without_the_realm_counts() {
    let discard = vec![discard_copy(batch(), DEST_ADOPT_AGAIN)];
    for phase in WAITS {
        for with in [With::TheNewOne, With::Nobody, With::TheNewOneSinceADeadline] {
            let came = matches!(with, With::TheNewOneSinceADeadline);
            let has_a_number = (phase != P::AwaitAdopt) & !came;
            let number = has_a_number.then_some(DEST_ADOPT);
            let nothing = (phase, number, vec![], vec![]);
            let says = |word| behind_a_word(phase, with, DEST, word);
            let [lives, ended] = LIVES;
            let no_copy = Word::Proof(CopyOutcome::NoCopy);
            let words = [lives, ended, no_copy, Word::AsksToLeave];
            assert_eq!(
                words.map(says).to_vec(),
                vec![nothing.clone(); 4],
                "[G-FOLLOWS 2 (b), {phase:?}, a deadline came: {came}] it lives, it ended, no copy, it asks to leave"
            );
            assert_eq!(
                says(Word::Adopted),
                (phase, number, vec![], discard.clone()),
                "[G-FOLLOWS 2 (b), {phase:?}, a deadline came: {came}] I took the batch"
            );
            let kept = (P::KeepAtSource, None, vec![keeps()], vec![]);
            let keeps_it = (phase == P::AwaitAdopt) & !came;
            assert_eq!(
                says(Word::Refused),
                if keeps_it { kept } else { nothing },
                "[G-FOLLOWS 2 (b), {phase:?}, a deadline came: {came}] I cannot place it"
            );
        }
    }
}

/// ★ G-FOLLOWS 2 (c), THE WORDS OF THE COMPUTER THAT HAS THE REALM. The realm is with the hand-over's first computer, or with
/// another one behind a deadline. Required, exact, by phase (before the adopt, the release, the promote, the promote alone):
/// - "it lives here" or "it ended here": the source hears that its copy is over; in the release the word is not awaited;
/// - "I hold nothing": where the promote waits, the source gives the crate once more, to that computer; where the source is
///   silent, it keeps the crate. The number of the copy is forgotten;
/// - "I cannot place it": before the adopt the source keeps the crate. Where the promote waits it does so too, but only where that
///   computer has no copy that the hand-over knows. A refusal beside a known copy is a word from before that copy, and it counts
///   for nothing;
/// - "I took the batch": the source lets the crate go; in the later phases the hand-over takes the number of that copy;
/// - the crate asks to leave that computer's realm: it lives there, also where the next deadline did not come.
///
/// **Example.** A crate came to rest on the planet before the planet's cable broke. The planet's new computer reads the crate from
/// the planet's file, and says so when it is asked. The ship's copy goes, and the crate is there once.
///
/// PREDICTED with the rule off: FAILS for the first computer at "I hold nothing" (the number stays), and for the new one at each
/// word.
#[test]
fn g_follows_2_c_each_word_of_the_computer_with_the_realm_counts() {
    use P::{AwaitAdopt, AwaitComplete, AwaitPromote, AwaitRelease, KeepAtSource, PromoteAlone};
    let new = With::TheNewOneSinceADeadline;
    for (with, from, fence) in [(With::TheOldOne, DEST, 4), (new, THIRD, 5)] {
        let says = |word: Word| WAITS.map(|phase| behind_a_word(phase, with, from, word));
        let first = (from == DEST).then_some(DEST_ADOPT);
        let again = Some(DEST_ADOPT_AGAIN);
        let to_source =
            |phase: P, number, word: InterShardFlow| (phase, number, vec![word], vec![]);
        let nothing = |phase: P, number| (phase, number, vec![], vec![]);
        let over = |number| to_source(AwaitComplete, number, is_over(fence));
        let kept = |number| to_source(KeepAtSource, number, keeps());
        let lives = [
            over(None),
            nothing(AwaitRelease, first),
            over(first),
            over(first),
        ];
        for word in LIVES {
            assert_eq!(
                says(word),
                lives,
                "[G-FOLLOWS 2 (c), {from:?}] it lives, or it ended"
            );
        }
        assert_eq!(
            says(Word::Proof(CopyOutcome::NoCopy)),
            [
                nothing(AwaitAdopt, None),
                nothing(AwaitRelease, first),
                to_source(AwaitPromote, None, gives_it_to(from, fence)),
                kept(None),
            ],
            "[G-FOLLOWS 2 (c), {from:?}] I hold nothing"
        );
        let where_the_promote_waits = if first.is_some() {
            nothing(AwaitPromote, first)
        } else {
            kept(None)
        };
        assert_eq!(
            says(Word::Refused),
            [
                kept(None),
                nothing(AwaitRelease, first),
                where_the_promote_waits,
                nothing(PromoteAlone, first),
            ],
            "[G-FOLLOWS 2 (c), {from:?}] I cannot place it"
        );
        let lost_and_refused = [Word::Proof(CopyOutcome::NoCopy), Word::Refused];
        assert_eq!(
            behind_words(AwaitPromote, with, from, &lost_and_refused),
            kept(None),
            "[G-FOLLOWS 2 (c), {from:?}] I hold nothing, and then: I cannot place it"
        );
        assert_eq!(
            says(Word::Adopted),
            [
                to_source(AwaitRelease, again, lets_it_go(fence)),
                nothing(AwaitRelease, again),
                nothing(AwaitPromote, again),
                nothing(PromoteAlone, again),
            ],
            "[G-FOLLOWS 2 (c), {from:?}] I took the batch"
        );
        assert_eq!(
            says(Word::AsksToLeave),
            lives,
            "[G-FOLLOWS 2 (c), {from:?}] it asks to leave"
        );
    }
    let number = Some(DEST_ADOPT);
    let over = |number| (AwaitComplete, number, vec![is_over(4)], vec![]);
    assert_eq!(
        WAITS.map(|phase| behind_a_word(phase, With::TheNewOne, THIRD, Word::AsksToLeave)),
        [
            over(None),
            (AwaitRelease, number, vec![], vec![]),
            over(number),
            over(number)
        ],
        "[G-FOLLOWS 2 (c)] it asks to leave the new computer before a deadline came"
    );
}

/// ★ G-FOLLOWS 2 (d), THE COMMIT'S RECORD GOES WITH THE HAND-OVER. A loose thing's hand-over commits in one record, its go-token.
/// It names the computer of the next realm and the fence at which that realm takes the thing (D-7). Required, exact, for each
/// phase that waits for that realm, as (the tokens, the writes counted in this life, the store's records of hand-overs and of
/// tokens), and the hand-over's destination:
/// - before the realm moves: one token at the realm's fence 4, one write, one record of each;
/// - another computer has the realm, and a deadline came: one token at the fence 5, two writes, still one record of each;
/// - the orchestrator dies then and starts again: the same token and the same destination, from the store. A life counts the
///   tokens that it read as its first writes.
///
/// **Example.** A crate is between System 7 and the galaxy when the galaxy goes to another computer. From then on the record of the
/// crate's commit names that computer, also where the orchestrator itself starts again a second later.
///
/// PREDICTED with the token left behind: FAILS at the second reading, with the token at the fence 4. (The harness's law of the
/// go-tokens refused that on the real path first; NOT PREDICTED.)
#[test]
fn g_follows_2_d_the_commits_record_goes_with_the_hand_over() {
    let holds = |fence: u64, writes: u64| (vec![(BatchId(batch()), Fence(fence))], writes, (1, 1));
    let realm = DirectoryKey::Realm(TO_REALM);
    for phase in WAITS {
        let mut rig = waits_in(phase);
        let _third = rig.hub.register(THIRD, 64);
        let read = |rig: &mut Rig| (token_books(rig), rig.saga_ctx(batch()).dest);
        let at_first = read(&mut rig);
        rig.revoke_key(realm, Fence(4));
        rig.grant_key(realm, AuthorityRef::Shard(THIRD), Fence(5));
        for _ in 0..SagaTuning::default().redrive_deadline_ticks {
            rig.settle();
        }
        let behind_the_move = read(&mut rig);
        rig.rebuild();
        assert_eq!(
            [at_first, behind_the_move, read(&mut rig)],
            [
                (holds(4, 1), DEST),
                (holds(5, 2), THIRD),
                (holds(5, 1), THIRD)
            ],
            "[G-FOLLOWS 2 (d), {phase:?}] at first, behind the realm's move, behind a restart there"
        );
    }
}

/// The run of a player's or a ship's hand-over: each re-home that goes out, once, with the first tick, the computer that takes
/// the thing and the fence; and at the end who holds the thing, at which fence.
type ThingRun = (Vec<(u64, NodeId, Fence)>, Option<(AuthorityRef, Fence)>);

/// The flushed place of a thing, in the realm `place` (`FROM_REALM` or `TO_REALM`).
fn flushed_in(place: RealmId) -> StampedPose {
    let seed = u64::from(place == TO_REALM) + 7;
    StampedPose {
        frame: FrameRef::SystemSpace { system_seed: seed },
        ..flushed_pose()
    }
}

/// The run of `thing`'s hand-over, which waits in its promote, acknowledged where `acked` says so. Its flushed place stands in
/// the realm `place`.
fn thing_run(thing: &Thing, acked: bool, place: RealmId, cable: Cable, twice: bool) -> ThingRun {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.set_liveness_tuning(rig_liveness());
    let waits = promoting(acked, None);
    inject_saga_ctx(&mut runtime, thing.ctx, waits, UniverseTick(0));
    stash_flush(&mut runtime, XFER, flushed_in(place), thing.bytes.clone());
    let mut dir = rig_directory();
    session_head(&mut dir);
    let (start, dest) = (UniverseTick(0), AuthorityRef::Shard(DEST));
    let _ = dir.grant(thing.key, dest, Fence(2), start);
    let words = said(&mut runtime, &mut dir, cable, twice);
    let mut taken: Vec<(u64, NodeId, Fence)> = Vec::new();
    for (t, to, word) in words {
        if let InterShardFlow::ReHome(cmd) = word {
            let known = taken
                .iter()
                .any(|(_, node, fence)| (*node, *fence) == (to, cmd.new_fence));
            taken.extend((!known).then_some((t, to, cmd.new_fence)));
        }
    }
    let head = dir.head(thing.key);
    (taken, head.map(|record| (record.authority, record.fence)))
}

/// ★ G-FOLLOWS 3, A PLAYER AND A SHIP AT THE DEADLINES of the promote. Required, exact, for a player (its promote acknowledged or
/// not) and a ship:
/// - another computer holds the galaxy from tick 148 on, and the thing goes up into the galaxy: System 7 takes it back in tick
///   152, whatever becomes of the old computer;
/// - the thing goes down, so its place stands in the realm that moved: the realm's new computer takes it in tick 152;
/// - one re-home at fence 3 and no other: nothing goes round;
/// - the realm of its place moves on once more in tick 300: that realm's next computer takes the thing in tick 304;
/// - nobody else gets the realm: as before, back in tick 248 where it goes up, and it waits where it goes down.
///
/// PREDICTED with the reading off: back in tick 248 where the cable stays broken and the thing goes up; where the thing goes down
/// the realm's new computer takes it in tick 248; and nothing where the cable is whole again (it waits for good).
#[test]
fn g_follows_3_a_player_and_a_ship_go_to_the_holder_of_their_place() {
    let holds = |node: NodeId, fence: u64| Some((AuthorityRef::Shard(node), Fence(fence)));
    let once = |tick: u64, node: NodeId| (vec![(tick, node, Fence(3))], holds(node, 3));
    for (name, thing, acked) in [
        ("a player", player(), false),
        ("a player, acknowledged", player(), true),
        ("a ship", hull(), false),
    ] {
        let run = |place, cable, twice| thing_run(&thing, acked, place, cable, twice);
        assert_eq!(
            [
                run(FROM_REALM, Cable::AndTheRealmMoves, false),
                run(FROM_REALM, Cable::HealsBehindTheMove, false),
                run(TO_REALM, Cable::AndTheRealmMoves, false),
                run(TO_REALM, Cable::HealsBehindTheMove, false),
                run(TO_REALM, Cable::HealsBehindTheMove, true),
                run(FROM_REALM, Cable::StaysBroken, false),
                run(TO_REALM, Cable::StaysBroken, false),
            ],
            [
                once(152, SOURCE),
                once(152, SOURCE),
                once(152, THIRD),
                once(152, THIRD),
                (
                    vec![(152, THIRD, Fence(3)), (304, FOURTH, Fence(4))],
                    holds(FOURTH, 4),
                ),
                once(248, SOURCE),
                (vec![], holds(DEST, 2)),
            ],
            "[G-FOLLOWS 3, {name}] (each re-home: its tick, who takes the thing, the fence), who holds it at the end"
        );
    }
}

/// ★ G-FOLLOWS 3 (b), "THE THING IS ACTIVE HERE" COUNTS ONLY FROM THE COMPUTER THAT HAS THE REALM OF ITS PLACE (ADDED behind a
/// control that no gate refused). Required, exact, as (the word moves the hand-over, a run of the answers "no copy" goes on, the
/// words counted as another computer's), where that realm is with the speaker, with another computer, and with nobody:
/// - at the first promote the realm is the one that the thing goes into, and the hand-over's destination speaks;
/// - behind a re-home it is the realm of the flushed place, and the computer that took the thing back speaks.
///
/// **Example.** A ship flies into the galaxy. The galaxy's computer takes it, says so into its broken cable, and loses the galaxy to
/// another computer. The cable is whole again, and the word comes. It ends nothing: the old computer lets the ship go when it hears
/// of the other one. At the next deadline the ship goes to the computer that has the realm of its place.
///
/// PREDICTED with the question off: FAILS where another computer has the realm: the hand-over ends, and no computer has the ship.
#[test]
fn g_follows_3_b_an_acknowledgement_counts_only_from_the_holder_of_the_things_realm() {
    let active = TransferControlAck::PromoteAck { transfer: XFER };
    let hears = |target: Option<NodeId>, realm: RealmId, holder: Option<NodeId>| {
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        inject_saga(&mut runtime, promoting(false, target), UniverseTick(0));
        stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
        let live = runtime.sagas.get_mut(&XFER).expect("live");
        live.no_copy.since = Some(UniverseTick(3));
        let held: Vec<(RealmId, NodeId)> = holder.map(|node| (realm, node)).into_iter().collect();
        let speaker = target.unwrap_or(DEST);
        let moves = ack_moves_its_saga(&mut runtime, &realms_held_by(&held), speaker, &active);
        let run = runtime.sagas.get(&XFER).expect("live").no_copy.since;
        (moves, run.is_some(), runtime.promote_acks_foreign())
    };
    for (what, target, realm, speaker) in [
        ("at the first promote", None, TO_REALM, DEST),
        ("behind a re-home", Some(SOURCE), FROM_REALM, SOURCE),
    ] {
        assert_eq!(
            [Some(speaker), Some(THIRD), None].map(|holder| hears(target, realm, holder)),
            [(true, false, 0), (false, true, 1), (false, true, 1)],
            "[G-FOLLOWS 3 (b), {what}] its realm is with the speaker, with another computer, with nobody"
        );
    }
}

/// ★ G-FOLLOWS 3 (c), "THE PLAYER SEES THEIR NEXT PICTURE" COUNTS ONLY WHERE ITS COMPUTER HAS THE REALM OF THEIR PLACE (ADDED
/// behind a red cell of the real path). The gateway says this word in each tick, from the first picture on that the hand-over's
/// computer gave. Required, exact, as (the word moves the hand-over, the words that did not count), where the realm of the
/// player's place is with that computer, with another computer, and with nobody:
/// - at the promote and behind a re-home the word counts only where that computer has the realm;
/// - before the promote it counts as before, and so does a word about a hand-over that ended.
///
/// **Example.** A player flies out of System 7 into the galaxy. The galaxy's computer takes them and loses its cable before one
/// picture came. Thirteen seconds later another computer runs the galaxy, the cable is whole again, and a picture comes that waited
/// on it. It ends nothing, and at the next deadline the player is at System 7's edge again. Before, the hand-over was over, and
/// the player stood nowhere: their record named a computer that had no galaxy.
///
/// PREDICTED with the question off: FAILS at the promote where another computer has the realm: the word counts.
#[test]
fn g_follows_3_c_a_picture_counts_only_from_the_holder_of_the_things_realm() {
    let sees = |transfer| TransferControlAck::DeliveredToObservers { transfer };
    let hears = |state: SagaState, realm: RealmId, holder: Option<NodeId>| {
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        inject_saga(&mut runtime, state, UniverseTick(0));
        stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
        let held: Vec<(RealmId, NodeId)> = holder.map(|node| (realm, node)).into_iter().collect();
        let dir = realms_held_by(&held);
        let moves = ack_moves_its_saga(&mut runtime, &dir, GATEWAY, &sees(XFER));
        let ended = ack_moves_its_saga(&mut runtime, &dir, GATEWAY, &sees(TransferId(5)));
        assert!(ended, "[G-FOLLOWS 3 (c)] a hand-over that ended");
        (moves, runtime.deliveries_foreign())
    };
    let before = SagaState::Demoting {
        new_fence: Fence(2),
        dest_delivered: false,
    };
    let (counts, does_not) = ((true, 0), (false, 1));
    let back = Some(SOURCE);
    for (what, state, realm, shows, other) in [
        ("promote", promoting(true, None), TO_REALM, DEST, does_not),
        (
            "re-home",
            promoting(true, back),
            FROM_REALM,
            SOURCE,
            does_not,
        ),
        ("before the promote", before, TO_REALM, DEST, counts),
    ] {
        assert_eq!(
            [Some(shows), Some(THIRD), None].map(|holder| hears(state, realm, holder)),
            [counts, other, other],
            "[G-FOLLOWS 3 (c), {what}] the realm is with the picture's computer, with another one, with nobody"
        );
    }
}

/// Behind a late picture: when a computer takes the player back, and which one; when the source's picture is let go; and who
/// holds the player at the end, at which fence.
type BehindAPicture = (
    Option<(u64, NodeId)>,
    Option<u64>,
    Option<(AuthorityRef, Fence)>,
);

/// The run behind a late picture. A player's promote is acknowledged in tick 0, and their flushed place stands in the realm
/// `place`. In tick 1 the computer of the realm that they enter loses that realm, and in tick 4 `next` gets it. The gateway says
/// in each tick from the second on that the player sees their next picture. A computer that takes the player says in the next
/// tick that they are active there.
fn behind_a_late_picture(place: RealmId, next: Option<NodeId>) -> BehindAPicture {
    let (mut rig, _) = waiting(&player());
    let mut third = rig.hub.register(THIRD, 64);
    let (left, enters) = (
        DirectoryKey::Realm(FROM_REALM),
        DirectoryKey::Realm(TO_REALM),
    );
    rig.grant_key(left, AuthorityRef::Shard(SOURCE), Fence(1));
    let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
    stash_flush(&mut runtime, XFER, flushed_in(place), Vec::new());
    rig.promote_ack(XFER);
    let t0 = clock(&mut rig);
    rig.revoke_key(enters, Fence(1));
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    let says = |ack: TransferControlAck| {
        let flow = InterShardFlow::SagaAck(ack);
        vd_sim::io::bytes(postcard::to_allocvec(&flow).expect("encode"))
    };
    let takes = |heard: Vec<Inbound>| {
        let is_it = |flow: &InterShardFlow| matches!(flow, InterShardFlow::ReHome(_));
        decoded(&heard).iter().any(is_it)
    };
    let lets_go = |flow: &InterShardFlow| {
        matches!(
            flow,
            InterShardFlow::Saga(TransferControl::ReleaseSubscribe { .. })
        )
    };
    let (mut taken, mut released, mut answers) = (None, None, None);
    for tick in 2..=20 {
        if let Some(node) = next.filter(|_| tick == 4) {
            let grant = DirectoryOp::LeaseGrant {
                key: enters,
                owner: AuthorityRef::Shard(node),
                fence: Fence(2),
            };
            send(&mut rig, false, &InterShardFlow::Directory(grant));
        }
        if let Some(node) = answers.take() {
            let peer = if node == THIRD {
                &mut third
            } else {
                &mut rig.source
            };
            let active = says(TransferControlAck::PromoteAck { transfer: XFER });
            peer.send(ORCH, MsgClass::Saga, active).expect("sent");
        }
        let seen = says(TransferControlAck::DeliveredToObservers { transfer: XFER });
        rig.gateway.send(ORCH, MsgClass::Saga, seen).expect("sent");
        rig.settle();
        assert_eq!(clock(&mut rig) - t0, tick, "the fixture: a tick a step");
        let told = decoded(&rig.drain_gateway());
        released = released.or(told.iter().any(lets_go).then_some(tick));
        let (at_source, at_third) = (takes(rig.drain_source()), takes(third.drain_inbound()));
        let taker = at_source
            .then_some(SOURCE)
            .or(at_third.then_some(THIRD))
            .filter(|_| taken.is_none());
        answers = taker;
        taken = taken.or(taker.map(|node| (tick, node)));
    }
    (taken, released, head_of(&mut rig, subject()))
}

/// ★ G-FOLLOWS 3 (d), THE LATE PICTURE IN A STORY ([`behind_a_late_picture`]). Required, exact:
/// - nobody gets the realm: nothing is let go, and the hand-over waits;
/// - the same computer gets its realm again in tick 4: the source's picture is let go in that tick, and no word was lost;
/// - another computer gets it: at the next deadline (tick 8) the player is back in System 7 where they go up, and with the
///   realm's new computer where they go down. The source's picture is let go in tick 9, when that computer has the player.
///
/// PREDICTED with the question off: FAILS in each row: the source's picture is let go in tick 2, no computer takes the player, and
/// their record names the old computer for good.
#[test]
fn g_follows_3_d_a_late_picture_ends_no_hand_over() {
    let holds = |node: NodeId, fence: u64| Some((AuthorityRef::Shard(node), Fence(fence)));
    assert_eq!(
        [
            behind_a_late_picture(FROM_REALM, None),
            behind_a_late_picture(FROM_REALM, Some(DEST)),
            behind_a_late_picture(FROM_REALM, Some(THIRD)),
            behind_a_late_picture(TO_REALM, Some(THIRD)),
        ],
        [
            (None, None, holds(DEST, 2)),
            (None, Some(4), holds(DEST, 2)),
            (Some((8, SOURCE)), Some(9), holds(SOURCE, 3)),
            (Some((8, THIRD)), Some(9), holds(THIRD, 3)),
        ],
        "[G-FOLLOWS 3 (d)] (who takes the player back, the source's picture is let go, who holds the player at the end)"
    );
}
