//! ★ G-FOLLOWS 5, THE SHARD'S PART (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): A COMPUTER THAT DID NOT READ ITS
//! REALM'S FILE YET DOES NOT KNOW WHAT LIES IN THE REALM. Each prediction was written before its run; each gate runs on two shard
//! kinds (HR4).
//!
//! A loose thing that comes to rest has a row in its realm's file, with the hand-over that brought it (PH52). The realm's next
//! computer reads the file in the first tick in which it has the realm and the clock's word. So:
//! - a promote that comes before that, for a thing of which this computer finds nothing, gets no answer. The orchestrator asks
//!   again;
//! - where the batch of that very hand-over comes once more before that, the file is right: the thing lies where it came to rest.
//!
//! **Example.** A crate fell from a ship onto the planet and came to rest, and the planet's cable broke before the planet's
//! computer could say so. Another computer starts on the planet's file, and in its first tick the orchestrator asks it for the
//! crate. "I have none" would give the crate back to the ship, and the crate would be there twice.

use super::adopt::{batch_into_the_rig, hand_over_b, promote_of, proof, the_crate};
use super::dormant::TestFile;
use super::*;
use crate::stub::built_store::{StoredRest, encode_rest, rest_key};
use crate::stub::exterior::RealmStore;

/// What a computer that starts finds on its disk.
#[derive(Clone, Copy, Debug)]
enum Disk {
    /// No file of its realm.
    NoFile,
    /// The realm's file, with nothing at rest.
    Empty,
    /// The realm's file with the crate at rest, in the stay of the hand-over B.
    TheCrate,
}

/// Where the crate came to rest.
fn place_of_rest() -> StampedPose {
    StampedPose::at_rest(config().frame, DVec3::new(5.0, 0.0, 0.0), UniverseTick(90))
}

/// A computer of the kind `kind` that starts on `disk`. It has no realm yet.
fn starts_on(kind: NodeKind, disk: Disk) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    let file = TestFile::instant();
    let row = StoredRest {
        thing: the_crate(),
        pose: place_of_rest(),
        stay: hand_over_b(),
        patches: vec![],
    };
    if matches!(disk, Disk::TheCrate) {
        file.write_durable(rest_key(the_crate()), encode_rest(&row));
    }
    let store: Option<Box<dyn crate::io::Store + Send + Sync>> = match disk {
        Disk::NoFile => None,
        Disk::Empty | Disk::TheCrate => Some(Box::new(file)),
    };
    rig.world.insert_resource(RealmStore(store));
    rig
}

/// The head that gives the rig its realm.
fn the_realm() -> Inbound {
    head(DirectoryKey::Realm(config().realm), SHARD, Fence(1))
}

/// What the rig says about loose hand-overs in the tick that reads `words`.
fn says(rig: &mut Rig, words: Vec<Inbound>) -> Vec<InterShardFlow> {
    let sent = rig.tick(words);
    let mut flows = flows_to(&sent, ORCH);
    flows.retain(|flow| matches!(flow, InterShardFlow::TransferAck(_)));
    flows
}

/// Five ticks of a computer that starts on `disk`. The promote of the copy `adopt` of the hand-over B comes in each one; the
/// realm's lease comes in the second one, before the promote of that tick; and the clock's first word is there from the tick
/// `clock_from` on. The answers by tick, and how many promotes got none.
fn answers(
    kind: NodeKind,
    disk: Disk,
    adopt: u64,
    clock_from: u64,
) -> (Vec<Vec<InterShardFlow>>, u64) {
    let mut rig = starts_on(kind, disk);
    let said = (1..=5)
        .map(|tick| {
            rig.world.resource_mut::<ClockSample>().synced = tick >= clock_from;
            let lease = (tick == 2).then(the_realm);
            let promote = promote_of(hand_over_b(), adopt);
            says(&mut rig, lease.into_iter().chain([promote]).collect())
        })
        .collect();
    let stats = rig.world.resource::<StubStats>();
    (said, stats.promotes_before_the_file)
}

/// ★ G-FOLLOWS 5 (a), THE PROMOTE THAT COMES BEFORE THE FILE IS READ. Required, exact, for the query (the number 0) and for a
/// promote that names a copy of the computer's last life:
/// - a computer on its realm's file says nothing before it read the file: before its lease, in the tick of its lease (the file is
///   read behind that tick's words), and while its clock heard no word. From then on it says "it lives here" where the crate lies
///   in the file, and "I hold nothing" where it does not;
/// - a computer with no file says "I hold nothing" at once, as before.
///
/// PREDICTED before the rule: FAILS at the first computer: it says "I hold nothing" until the file is read.
#[test]
fn g_follows_5_a_computer_says_nothing_of_a_crate_before_it_read_its_realms_file() {
    let b = hand_over_b();
    for kind in [system_kind(), planet_kind()] {
        for adopt in [0, 7] {
            let silent_for = |ticks: usize, then: CopyOutcome| {
                let answer = vec![proof(b, adopt, then)];
                let said = [vec![vec![]; ticks], vec![answer; 5 - ticks]].concat();
                (said, ticks as u64)
            };
            let case = |disk, clock_from| answers(kind, disk, adopt, clock_from);
            assert_eq!(
                [
                    case(Disk::TheCrate, 1),
                    case(Disk::TheCrate, 4),
                    case(Disk::Empty, 1),
                    case(Disk::Empty, 4),
                    case(Disk::NoFile, 1),
                ],
                [
                    silent_for(2, CopyOutcome::Promoted),
                    silent_for(4, CopyOutcome::Promoted),
                    silent_for(2, CopyOutcome::NoCopy),
                    silent_for(4, CopyOutcome::NoCopy),
                    silent_for(0, CopyOutcome::NoCopy),
                ],
                "[G-FOLLOWS 5 (a), {kind:?}, the number {adopt}] the crate in the file (the clock from tick 1, from tick 4), an \
                 empty file (the same), no file: the answers by tick, and the promotes with no answer"
            );
        }
    }
}

/// ★ G-FOLLOWS 5 (b), THE BATCH THAT COMES ONCE MORE BEFORE THE FILE IS READ. The crate came to rest here by the hand-over B, and a
/// second batch of B stood in the source's broken line while this computer started again. It comes in the first tick of the new
/// life. Required, exact, and also where the promote of that late copy comes before the file is read: behind the read the crate
/// lies at its place of rest in the stay of B, once, no copy of it moves, and the promote's answer is "it lives here". The promote
/// that comes before the read is answered at once, "it lives here": the computer finds the late copy, so it knows.
///
/// **Example.** A crate rests on the planet. The planet's computer starts again, and the first word that it reads is the ship's
/// second batch of that crate. The crate lies where it lay.
///
/// PREDICTED before the rule: FAILS: the late copy stays, and the row stays in the file. The discard then takes the only copy of
/// the crate away until the realm's next start, or the crate goes on to another realm and is there twice behind that start.
#[test]
fn g_follows_5_the_file_is_right_about_a_crate_that_the_same_hand_over_brings_once_more() {
    let b = hand_over_b();
    for kind in [system_kind(), planet_kind()] {
        for promoted_first in [false, true] {
            let mut rig = starts_on(kind, Disk::TheCrate);
            let _ = rig.tick(vec![batch_into_the_rig(b)]);
            let late = waiting_id(rig.world.resource::<OwnedTransients>(), b);
            let promote = promoted_first.then(|| promote_of(b, late));
            let said = says(&mut rig, promote.into_iter().collect());
            assert_eq!(
                said.contains(&proof(b, late, CopyOutcome::Promoted)),
                promoted_first,
                "[G-FOLLOWS 5 (b), {kind:?}, its promote came first: {promoted_first}] the promote before the read: {said:?}"
            );
            let _ = rig.tick(vec![the_realm()]);
            let owned = rig.world.resource::<OwnedTransients>();
            let moves = owned.0.get(&the_crate()).map(|copy| copy.status);
            let rests = owned.still().get(&the_crate()).map(|t| (t.pose, t.stay));
            let stats = rig.world.resource::<StubStats>();
            assert_eq!(
                (
                    moves,
                    rests,
                    stats.rest_rows_restored,
                    stats.rest_rows_restore_skipped,
                    stats.rest_rows_over_a_late_copy
                ),
                (None, Some((place_of_rest(), b)), 1, 0, 1),
                "[G-FOLLOWS 5 (b), {kind:?}, its promote came first: {promoted_first}] its moving copy, its place of rest, the rows \
                 planted, skipped, and planted over a late copy"
            );
            assert_eq!(
                says(&mut rig, vec![promote_of(b, late)]),
                vec![proof(b, late, CopyOutcome::Promoted)],
                "[G-FOLLOWS 5 (b), {kind:?}, its promote came first: {promoted_first}] the promote behind the read"
            );
        }
    }
}
