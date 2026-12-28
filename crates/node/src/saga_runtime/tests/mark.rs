//! ★ G-MARK (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-11): THE MARK OF A LOST PLAYER LOCKS NOTHING, AND IT GOES WHERE
//! THE PLAYER IS NOT LOST. The reaper marks each player of a computer that it takes for dead (D-37's standing re-home), until a
//! saved record can bring the player back (P7). A computer whose cable was out lived all the time. Each gate was written before
//! the code. The real path: G-NOT-LOST 1 to 6 (`crossing_matrix_e2e`).

use super::*;

/// System 7's computer, which the directory takes for dead.
const CUT_OFF: NodeId = NodeId(5);

/// The sweep that takes its player for lost.
const SWEEP: u64 = 100;

/// An orchestrator that hears nothing from System 7's computer. That computer holds one player at fence 3, and the player's
/// lease is over since the tick 10.
struct Orchestrator {
    runtime: SagaRuntimeRes,
    dir: DirectoryCore,
    outbox: OutboundBox,
}

impl Orchestrator {
    fn new() -> Orchestrator {
        let mut dir = DirectoryCore::new(DirectoryTuning {
            lease_ttl_ticks: 10,
            reaper_interval_ticks: 8,
            ..DirectoryTuning::default()
        });
        let holder = AuthorityRef::Shard(CUT_OFF);
        let _ = dir.grant(subject(), holder, Fence(3), UniverseTick(0));
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        runtime
            .liveness
            .record_unreachable(CUT_OFF, UniverseTick(50));
        Orchestrator {
            runtime,
            dir,
            outbox: OutboundBox::default(),
        }
    }

    /// The reaper's sweep at `now`, and the marks that it makes.
    fn sweeps(&mut self, now: u64) {
        let (now, nobody) = (UniverseTick(now), |_node: NodeId| false);
        let (runtime, dir, outbox) = (&mut self.runtime, &mut self.dir, &mut self.outbox);
        reap_lapsed_leases(runtime, dir, now, &nobody, outbox);
        process_rehome_starts(runtime, dir, outbox, EpochId(1), now);
    }

    /// The scan of the deadlines at `now`: the marks that stand, and the marks that went so far.
    fn scans(&mut self, now: u64) -> (usize, u64) {
        let (runtime, dir, outbox) = (&mut self.runtime, &mut self.dir, &mut self.outbox);
        scan_deadlines(runtime, dir, outbox, EpochId(1), UniverseTick(now));
        (runtime.live(), runtime.standing_rehomes_ended())
    }

    /// System 7's computer renews the player's lease at `now`.
    fn renews(&mut self, now: u64) {
        let renewed = self.dir.renew(subject(), Fence(3), UniverseTick(now));
        assert!(
            renewed,
            "the fixture: the record stands at the fence of its holder"
        );
    }
}

/// ★ G-MARK 1: THE MARK LOCKS NOTHING, AND A PLAYER IS MARKED ONCE. Required: behind two sweeps one mark stands, the record names
/// its holder at its fence with no lock, and no word went out. The player's next hand-over takes the lock, and a log-out takes
/// the record away.
///
/// **Example.** The cable of System 7's computer was out for eight seconds. When it is whole again, one pilot of System 7 flies
/// into the galaxy at once, and another one logs out.
///
/// PREDICTED on the text before the rule: FAILS (the mark locks the record).
#[test]
fn g_mark_1_the_mark_of_a_lost_player_locks_nothing() {
    let mut orch = Orchestrator::new();
    orch.sweeps(SWEEP);
    orch.sweeps(SWEEP + 8);
    let record = orch.dir.head(subject()).map(|record| {
        let holder = record.authority.node();
        (holder, record.fence, record.in_transfer)
    });
    assert_eq!(
        (orch.runtime.live(), record, orch.outbox.0.len()),
        (1, Some((CUT_OFF, Fence(3), None)), 0),
        "one mark, no lock and no word"
    );
    assert!(
        orch.dir.lock_transfer(subject(), XFER),
        "the player's next hand-over takes the lock"
    );
    let _ = orch.dir.abort_clear(subject(), XFER);
    assert_eq!(
        orch.dir.revoke(subject(), Fence(3)),
        vd_sim::directory::RevokeOutcome::Revoked,
        "a log-out takes the record away"
    );
}

/// What happens to the marked player's record before the mark's next deadline.
type Change = fn(&mut Orchestrator);

/// ★ G-MARK 2: AT ITS DEADLINE THE MARK STAYS ONLY WHERE NOBODY SAID A WORD FOR THE PLAYER. It goes where the holder renewed the
/// lease and it still runs, where the record went, and where the record stands at another fence. No word goes out, and the stored
/// row of a mark that went is deleted once.
///
/// **Example.** System 7's computer is cut off, then its cable is whole again, and it renews its players' leases: their marks go.
/// A computer that burned says nothing, and its players' marks stay for P7.
///
/// PREDICTED on the text before the rule: FAILS in each story in which the mark goes (it stays for good).
#[test]
fn g_mark_2_the_mark_goes_where_the_player_is_not_lost() {
    let renews: Change = |orch| orch.renews(SWEEP + 1);
    let logs_out: Change = |orch| {
        let _ = orch.dir.revoke(subject(), Fence(3));
    };
    let crosses: Change = |orch| {
        let (next, at) = (AuthorityRef::Shard(DEST), UniverseTick(SWEEP + 1));
        let _ = orch.dir.commit_cas(subject(), Fence(3), next, at);
    };
    let comes_back: Change = |orch| {
        let at = UniverseTick(SWEEP + 1);
        for (expected, node) in [(3, DEST), (4, CUT_OFF)] {
            let next = AuthorityRef::Shard(node);
            let _ = orch.dir.commit_cas(subject(), Fence(expected), next, at);
        }
    };
    // The story, the ticks behind the sweep at which its mark is looked at, and what stands then: (marks, marks that went).
    let stories: [(&str, Change, u64, (usize, u64)); 6] = [
        ("nobody says a word", |_| {}, 40, (1, 0)),
        ("its computer renewed its lease", renews, 11, (0, 1)),
        ("the renewed lease is over again", renews, 12, (1, 0)),
        ("a log-out took the record away", logs_out, 40, (0, 1)),
        ("a hand-over took it to the galaxy", crosses, 40, (0, 1)),
        ("it crossed and came back", comes_back, 40, (0, 1)),
    ];
    let row = StoreKey::Saga(rehome_transfer_id(subject(), Fence(3)));
    let reads = stories.map(|(story, change, later, _)| {
        let mut orch = Orchestrator::new();
        orch.sweeps(SWEEP);
        change(&mut orch);
        let stands = orch.scans(SWEEP + later);
        let deletes = staged_deletes(&orch.runtime, &row) as u64;
        (story, stands, deletes, orch.outbox.0.len())
    });
    let required = stories.map(|(story, _, _, stands)| (story, stands, stands.1, 0));
    assert_eq!(reads, required);
}

/// ★ G-MARK 3: A SECOND SILENCE MARKS THE PLAYER AGAIN, and its end is the same. The mark's number is made of the player's key and
/// fence, and neither changed, so the second mark has the number of the first one.
///
/// **Example.** The cable of System 7's computer breaks twice in one minute. Each time its players are marked, and each time the
/// marks go when the computer speaks again.
///
/// PREDICTED on the text before the rule: FAILS (the first mark never goes).
#[test]
fn g_mark_3_a_second_silence_marks_the_player_again() {
    let mut orch = Orchestrator::new();
    let mut reads = Vec::new();
    for silence in [SWEEP, SWEEP + 100] {
        orch.sweeps(silence);
        reads.push((orch.runtime.live(), orch.runtime.standing_rehomes_ended()));
        orch.renews(silence + 1);
        reads.push(orch.scans(silence + 8));
    }
    assert_eq!(reads, [(1, 0), (0, 1), (1, 1), (0, 2)]);
}
