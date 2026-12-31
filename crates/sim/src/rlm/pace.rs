//! ★ THE KERNEL DECIDES ONLY WHAT CHANGED (F8-9b; ruling PH83; D-PHYS-1 (tttttt)'s second part; the step 1 plan's
//! §3.113). [`reconcile`] reads every row of the ledger at each sweep, and in the steady state no decision changes.
//! This module keeps beside each row what its last decision found, with the next tick at which a test of time can
//! change it, and it keeps the marked paths. Each event that can change a decision marks the paths that it concerns.
//! One sweep ([`DemandLedger::reconcile_paced`]) decides the marked paths, the rows whose tick came and the next few
//! paths of the audit, by the same predicates as [`reconcile`], and it gives the same actions and the same change of
//! the ledger. A build with debug assertions compares the two at each sweep.
//!
//! It names no kind of thing and no kind of realm.
//!
//! **Example.** 10 000 realms run, and each one's parent sends its keep-alive twice a second. A demanded realm stays
//! demanded for four seconds after each keep-alive, so a sweep decides about one realm in eighty, and not all of them.

use std::ops::Bound;

use super::*;

/// What one sweep reads outside the ledger: the arguments of [`reconcile`].
pub struct SweepFacts<'a> {
    pub dir: &'a DirectoryCore,
    /// Whether a node is dead (its latch, or the launcher's word).
    pub dead: &'a dyn Fn(NodeId) -> bool,
    /// The launches in flight, by path.
    pub launches: &'a BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>>,
    pub tuning: &'a RlmTuning,
    pub now: UniverseTick,
    /// A teardown waits until this tick after a restart.
    pub quiesced_until: UniverseTick,
    /// The realms that a hand-over in flight goes to.
    pub arriving: &'a BTreeSet<RealmId>,
}

/// One row of the ledger: its cell, and what its last decision found.
#[derive(Debug)]
pub(super) struct Row {
    pub(super) cell: LedgerCell,
    last: Last,
}

/// What a row's last decision found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Last {
    /// The realm was desired, so the row counts at its own path and at each path above it.
    desired: bool,
    /// The realm ran (a head whose holder is not dead).
    runs: bool,
    /// The realm was demanded (arm A; also where the demand is held). Until `due` a new demand or an `Empty` report changes
    /// no decision of the row.
    demanded: bool,
    /// The next tick at which a test of time can change a decision of the row (nought where there is none).
    due: u64,
}

impl Row {
    /// A row that no sweep has decided yet.
    pub(super) fn new(cell: LedgerCell) -> Row {
        Row {
            cell,
            last: Last::default(),
        }
    }

    /// Whether the last decision found the realm demanded. Until that demand's end a new demand or an `Empty` report
    /// changes no decision of the row, so it does not mark the row.
    pub(super) fn found_demanded(&self) -> bool {
        self.last.demanded
    }
}

/// For each path: a count of rows at it and under it. A path with no such row has no entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Chains(BTreeMap<RealmPath, u64>);

impl Chains {
    /// The count at `path`.
    fn at(&self, path: &RealmPath) -> u64 {
        self.0.get(path).copied().unwrap_or(0)
    }

    /// The row at `path` counts from now on, at its path and at each path above it. Returns the paths that it is the
    /// first one for.
    fn raise(&mut self, path: &RealmPath) -> Vec<RealmPath> {
        let mut first = Vec::new();
        for prefix in chain_of(path) {
            let count = self.0.entry(prefix.clone()).or_insert(0);
            *count += 1;
            if *count == 1 {
                first.push(prefix);
            }
        }
        first
    }

    /// The row at `path` counts no more. Returns the paths that it was the last one for.
    fn lower(&mut self, path: &RealmPath) -> Vec<RealmPath> {
        let mut last = Vec::new();
        for prefix in chain_of(path) {
            let count = self
                .0
                .get_mut(&prefix)
                .expect("a row counts at each path of its chain");
            *count -= 1;
            if *count == 0 {
                let _ = self.0.remove(&prefix);
                last.push(prefix);
            }
        }
        last
    }
}

/// The ledger's memory between two sweeps.
#[derive(Debug, Default)]
pub(super) struct Pace {
    /// The desired rows. The keys of this count are the ancestor closure.
    wanted: Chains,
    /// ★ F8-14a: every row, so the count of a path is the rows at it and under it.
    stood: Chains,
    /// One pair, a realm and a path of it, for each path that a row stands at or under (the keys of `stood`).
    paths: BTreeSet<(RealmId, RealmPath)>,
    /// The paths that the next sweep decides.
    marked: BTreeSet<RealmPath>,
    /// The rows by the tick of their next test of time. An entry counts only where its row still names that tick.
    due: BTreeMap<u64, Vec<RealmPath>>,
    /// The pair that the audit read last.
    audited: Option<(RealmId, RealmPath)>,
    /// The quiesce's end and the tuning of the last sweep (`None` before the first one).
    judged_by: Option<(UniverseTick, RlmTuning)>,
    /// The arrival set of the last sweep.
    arriving: BTreeSet<RealmId>,
    /// The rows that an arrival alone keeps desired.
    shielded: BTreeSet<RealmPath>,
    /// The count of the desired rows, and of the rows whose realm runs.
    desired: u64,
    running: u64,
    counts: PaceCounts,
}

/// The counts of the ledger's pace, monotone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaceCounts {
    /// The paths that the sweeps decided.
    pub decided: u64,
    /// The decisions that only the audit changed: each one shows an event that did not come. Nought in a healthy run.
    pub corrections: u64,
}

impl Pace {
    /// The next sweep decides `path`.
    pub(super) fn mark(&mut self, path: &RealmPath) {
        let _ = self.marked.insert(path.clone());
    }

    /// The paths of `realm`, in their order: each path that ends at it and that a row stands at or under.
    pub(super) fn paths_of(&self, realm: RealmId) -> impl Iterator<Item = &RealmPath> {
        // The path with no level is the least path, so the range starts at the realm's first pair.
        self.paths
            .range((realm, RealmPath::from_levels(Vec::new()))..)
            .take_while(move |(at, _)| *at == realm)
            .map(|(_, path)| path)
    }

    /// A row stands at `path` from now on: its realm and each realm above it name their part of the path.
    pub(super) fn index(&mut self, path: &RealmPath) {
        let first = self.stood.raise(path);
        self.paths
            .extend(first.into_iter().map(|prefix| (realm_of(&prefix), prefix)));
    }

    /// The row at `path` is desired from now on. Each path that enters the closure is marked.
    fn raise(&mut self, path: &RealmPath) {
        let first = self.wanted.raise(path);
        self.marked.extend(first);
    }

    /// The row at `path` is desired no more. Each path that leaves the closure is marked.
    fn lower(&mut self, path: &RealmPath) {
        let last = self.wanted.lower(path);
        self.marked.extend(last);
    }

    /// The row at `path` left the ledger: its counts leave with it, and the next sweep decides the path (it can still
    /// be in the closure). Its entry in the queue of the due rows counts no more, because no row names it.
    pub(super) fn forget(&mut self, path: &RealmPath, row: &Row) {
        self.running -= u64::from(row.last.runs);
        self.desired -= u64::from(row.last.desired);
        let _ = self.shielded.remove(path);
        if row.last.desired {
            self.lower(path);
        }
        for prefix in self.stood.lower(path) {
            let _ = self.paths.remove(&(realm_of(&prefix), prefix));
        }
        self.mark(path);
    }
}

/// The realm of a path of the ledger.
fn realm_of(path: &RealmPath) -> RealmId {
    path.realm_id().expect("a path of the ledger has a leaf")
}

/// `path` and each path above it, from the root down.
fn chain_of(path: &RealmPath) -> impl Iterator<Item = RealmPath> + '_ {
    let levels = path.levels();
    (1..=levels.len()).map(|depth| RealmPath::from_levels(levels[..depth].to_vec()))
}

/// What the first step of a sweep finds of one row.
struct Wish {
    desired: bool,
    /// An arrival alone keeps the realm desired.
    shielded: bool,
    demanded: bool,
    runs: bool,
    /// The change of the demand's hold (rule B-6).
    hold: Option<Hold>,
}

impl Wish {
    /// The first step of [`reconcile`] on one row.
    fn of(cell: &LedgerCell, facts: &SweepFacts<'_>) -> Wish {
        let realm = cell.coord.lowered();
        let runs = running_live(facts.dir.head(DirectoryKey::Realm(realm)), facts.dead);
        let arrival = facts.arriving.contains(&realm);
        let hold = hold_of(cell, facts.dir, facts.now, facts.tuning);
        let held = is_held(cell, hold);
        let alone = desired_alive(cell, facts.now, facts.tuning, held, runs, false);
        Wish {
            desired: desired_alive(cell, facts.now, facts.tuning, held, runs, arrival),
            shielded: arrival & !alone,
            demanded: held | demanded_recently(cell, facts.now, facts.tuning.demand_ttl_ticks),
            runs,
            hold,
        }
    }
}

/// What the later steps of a sweep give at one path: at most one action of each kind, and its change of the ledger.
#[derive(Default)]
struct Life {
    reap: Option<LifecycleAction>,
    spin: Option<LifecycleAction>,
    kill: Option<LifecycleAction>,
    /// The new start of the drain, where it changes.
    draining: Option<Option<UniverseTick>>,
    retire: bool,
}

impl Life {
    /// Whether the path gave an action or a change of the ledger.
    fn acts(&self) -> bool {
        self.reap.is_some()
            | self.spin.is_some()
            | self.kill.is_some()
            | self.draining.is_some()
            | self.retire
    }
}

/// The next tick after `now` at which a test of time can change a decision of `cell` (nought where there is none).
/// While the realm is demanded (arm A) it is desired, so only the end of that demand, the next look at a silent parent (rule
/// B-6) and the end of its spin-up cooldown can.
///
/// **Example.** A planet was demanded at tick 100, and a demand lives for 80 ticks. Its row waits until tick 181, and
/// an `Empty` report of the planet before that tick changes nothing.
fn next_due(cell: &LedgerCell, facts: &SweepFacts<'_>, demanded: bool) -> u64 {
    let tuning = facts.tuning;
    let after = |from: UniverseTick, span: u64| from.0.saturating_add(span);
    // A test `now - t <= span` ends one tick past its span; a test `now - t >= span` begins at its span.
    let while_demanded = [
        after(
            cell.last_demand_tick,
            tuning.demand_ttl_ticks.saturating_add(1),
        ),
        cell.held_until.map_or(0, |look| look.0),
        after(cell.spawn_watermark, tuning.spinup_cooldown_ticks),
    ];
    let undemanded = [
        cell.last_empty_tick.map_or(0, |at| {
            after(at, tuning.empty_grace_ticks.saturating_add(1))
        }),
        after(cell.spawn_watermark, tuning.min_dwell_ticks()),
        after(cell.teardown_watermark, tuning.teardown_cooldown_ticks),
        cell.draining_since
            .map_or(0, |at| after(at, tuning.teardown_drain_ticks)),
        facts.quiesced_until.0,
    ];
    while_demanded
        .into_iter()
        .chain(undemanded.into_iter().filter(|_| !demanded))
        .filter(|at| *at > facts.now.0)
        .min()
        .unwrap_or(0)
}

impl DemandLedger {
    /// `path` is decided by the next sweep: a launch of it began or ended.
    pub fn mark(&mut self, path: &RealmPath) {
        self.pace.mark(path);
    }

    /// Each path of `realm` is decided by the next sweep: its head changed its holder, or its holder's death began or
    /// ended, or a hand-over to it began or ended.
    pub fn mark_realm(&mut self, realm: RealmId) {
        let paths: Vec<RealmPath> = self.pace.paths_of(realm).cloned().collect();
        self.pace.marked.extend(paths);
    }

    /// Each realm whose head changed its holder since the last call is decided by the next sweep.
    pub fn note_heads(&mut self, dir: &mut DirectoryCore) {
        for realm in dir.take_moved_realms() {
            self.mark_realm(realm);
        }
    }

    /// Each realm that `node` holds is decided by the next sweep: the death of `node` began or ended.
    pub fn note_death(&mut self, dir: &DirectoryCore, node: NodeId) {
        for key in dir.reapable_keys_of(node) {
            if let DirectoryKey::Realm(realm) = key {
                self.mark_realm(realm);
            }
        }
    }

    /// The paths that this sweep decides, each with whether the audit alone names it: the marked paths, the rows whose
    /// tick came, the paths of each realm that entered or left the arrival set, and the audit's paths. Where the
    /// quiesce's end or the tuning is not the last sweep's (so at the first sweep), every path.
    fn work_of(&mut self, facts: &SweepFacts<'_>) -> BTreeMap<RealmPath, bool> {
        let changed: Vec<RealmId> = self
            .pace
            .arriving
            .symmetric_difference(facts.arriving)
            .copied()
            .collect();
        for realm in &changed {
            self.mark_realm(*realm);
        }
        if !changed.is_empty() {
            self.pace.arriving.clone_from(facts.arriving);
        }
        let mut work: BTreeMap<RealmPath, bool> = std::mem::take(&mut self.pace.marked)
            .into_iter()
            .map(|path| (path, false))
            .collect();
        let later = self.pace.due.split_off(&facts.now.0.saturating_add(1));
        for (tick, paths) in std::mem::replace(&mut self.pace.due, later) {
            work.extend(
                paths
                    .into_iter()
                    .filter(|path| self.rows.get(path).is_some_and(|row| row.last.due == tick))
                    .map(|path| (path, false)),
            );
        }
        let judged_by = Some((facts.quiesced_until, *facts.tuning));
        if self.pace.judged_by != judged_by {
            self.pace.judged_by = judged_by;
            work.extend(
                self.pace
                    .paths
                    .iter()
                    .map(|(_, path)| (path.clone(), false)),
            );
        }
        for path in self.audit(facts.tuning.audit_paths_per_sweep) {
            let _ = work.entry(path).or_insert(true);
        }
        work
    }

    /// The next `paths` pairs of the audit, in the order of the index, from its start again after the last one.
    fn audit(&mut self, paths: u64) -> Vec<RealmPath> {
        let most = usize::try_from(paths).unwrap_or(usize::MAX);
        let from = self
            .pace
            .audited
            .take()
            .map_or(Bound::Unbounded, Bound::Excluded);
        let next: Vec<(RealmId, RealmPath)> = self
            .pace
            .paths
            .range((from, Bound::Unbounded))
            .chain(self.pace.paths.iter())
            .take(most.min(self.pace.paths.len()))
            .cloned()
            .collect();
        self.pace.audited = next.last().cloned();
        next.into_iter().map(|(_, path)| path).collect()
    }

    /// Decide the desire of the row at `path` again and keep it: the counts, the shield, and the row's next tick. A change of
    /// the demand's hold goes into `delta`. Returns whether the row's desire, its shield, its run or its hold changed
    /// (false where there is no row).
    fn decide_wish(
        &mut self,
        path: &RealmPath,
        facts: &SweepFacts<'_>,
        delta: &mut LedgerDelta,
    ) -> bool {
        let Some(row) = self.rows.get_mut(path) else {
            return false;
        };
        let wish = Wish::of(&row.cell, facts);
        delta
            .holds
            .extend(wish.hold.map(|hold| (path.clone(), hold)));
        let before = row.last;
        row.last = Last {
            desired: wish.desired,
            runs: wish.runs,
            demanded: wish.demanded,
            due: next_due(&row.cell, facts, wish.demanded),
        };
        let due = row.last.due;
        if (due != 0) & (due != before.due) {
            self.pace.due.entry(due).or_default().push(path.clone());
        }
        let shield_changed = if wish.shielded {
            self.pace.shielded.insert(path.clone())
        } else {
            self.pace.shielded.remove(path)
        };
        self.pace.running = self.pace.running + u64::from(wish.runs) - u64::from(before.runs);
        self.pace.desired = self.pace.desired + u64::from(wish.desired) - u64::from(before.desired);
        match (before.desired, wish.desired) {
            (false, true) => self.pace.raise(path),
            (true, false) => self.pace.lower(path),
            _ => {}
        }
        shield_changed
            | (wish.desired != before.desired)
            | (wish.runs != before.runs)
            | wish.hold.is_some()
    }

    /// Decide the life of the realm at `path`: the force-reap, the spin-up, the teardown and the retirement of
    /// [`reconcile`] at one path.
    fn decide_life(&self, path: &RealmPath, facts: &SweepFacts<'_>) -> Life {
        let head = facts.dir.head(DirectoryKey::Realm(realm_of(path)));
        let launched = facts
            .launches
            .get(path)
            .is_some_and(|nodes| !nodes.is_empty());
        let count = self.pace.wanted.at(path);
        let row = self.rows.get(path);
        let mut life = Life::default();
        let absent = head.is_none() & !launched;
        let eligible = spinup_eligible(row.map(|row| &row.cell), facts.now, facts.tuning);
        if (count > 0) & absent & eligible {
            life.spin =
                RealmCoord::from_path(path.clone()).map(|coord| LifecycleAction::SpinUp { coord });
        }
        let Some(row) = row else {
            return life; // a path of the closure with no row: only a spin-up can act on it
        };
        let holder = head.map(|record| (record.authority.node(), record.fence));
        let dead = holder.is_some_and(|(node, _)| (facts.dead)(node));
        life.reap = holder
            .filter(|_| dead)
            .map(|(node, fence)| LifecycleAction::ForceReap {
                path: path.clone(),
                node,
                fence,
            });
        let teardown = TeardownFacts {
            running_live: holder.is_some() & !dead,
            desired_in_closure: count > 0,
            has_desired_descendant: count > u64::from(row.last.desired),
            quiesced: facts.now >= facts.quiesced_until,
        };
        let ready = teardown_ready(&row.cell, facts.now, facts.tuning, &teardown);
        let (kill, draining) = drive_drain(&row.cell, facts.now, facts.tuning, ready);
        life.kill = holder
            .filter(|_| kill)
            .map(|(node, fence)| LifecycleAction::Kill {
                path: path.clone(),
                node,
                fence,
            });
        life.draining = (draining != row.cell.draining_since).then_some(draining);
        life.retire = absent & (count == 0);
        life
    }

    /// ★ ONE SWEEP (F8-9b; ruling PH83; the step 1 plan's §3.113 item 3 (c)): the decision of [`reconcile`] on the same
    /// facts, action for action and change for change, by deciding only the paths that an event, a test of time or the
    /// audit names. The first step decides the desire of each such row: where a desire changes, the counts of its chain
    /// change, and each path that enters or leaves the closure joins the sweep. The second step decides the life of the
    /// realm at each path. A path that gives an action or a change of the ledger is decided again at the next sweep, so
    /// a refused revoke is tried again. The caller applies the change of the ledger ([`DemandLedger::apply_delta`]) and
    /// runs the actions, as for [`reconcile`].
    ///
    /// **Example.** The last player leaves a planet, and the planet reports itself empty. The sweep decides the
    /// planet's row and, where nothing else holds it, System 7's; the other realms are not read.
    #[must_use]
    pub fn reconcile_paced(
        &mut self,
        facts: &SweepFacts<'_>,
    ) -> (Vec<LifecycleAction>, LedgerDelta) {
        let mut work = self.work_of(facts);
        let mut delta = LedgerDelta::default();
        let mut corrected = 0u64;
        for (path, audit_alone) in &work {
            corrected += u64::from(self.decide_wish(path, facts, &mut delta) & audit_alone);
        }
        work.extend(
            std::mem::take(&mut self.pace.marked)
                .into_iter()
                .map(|path| (path, false)),
        );
        self.pace.counts.decided += work.len() as u64;
        delta.arrival_shielded.clone_from(&self.pace.shielded);
        let (mut reaps, mut spins, mut kills) = (Vec::new(), Vec::new(), Vec::new());
        for (path, audit_alone) in &work {
            let life = self.decide_life(path, facts);
            let acts = life.acts();
            corrected += u64::from(acts & audit_alone);
            if acts {
                self.pace.mark(path);
            }
            reaps.extend(life.reap);
            spins.extend(life.spin);
            kills.extend(life.kill);
            if let Some(draining) = life.draining {
                let _ = delta.set_draining.insert(path.clone(), draining);
            }
            if life.retire {
                let _ = delta.retire.insert(path.clone());
            }
        }
        self.pace.counts.corrections += corrected;
        // The order of `reconcile`: the force-reaps and the spin-ups from the root down, the kills from the leaves up.
        kills.reverse();
        reaps.append(&mut spins);
        reaps.append(&mut kills);
        (reaps, delta)
    }

    /// The count of the desired rows and of the rows whose realm runs, on `facts` now: the counts of the last
    /// decisions, corrected over the marked rows.
    #[must_use]
    pub fn gauges(&self, facts: &SweepFacts<'_>) -> (u64, u64) {
        let marked = self
            .pace
            .marked
            .iter()
            .filter_map(|path| self.rows.get(path));
        marked.fold(
            (self.pace.desired, self.pace.running),
            |(desired, running), row| {
                let wish = Wish::of(&row.cell, facts);
                (
                    desired + u64::from(wish.desired) - u64::from(row.last.desired),
                    running + u64::from(wish.runs) - u64::from(row.last.runs),
                )
            },
        )
    }

    /// The counts of the ledger's pace.
    #[must_use]
    pub fn pace_counts(&self) -> PaceCounts {
        self.pace.counts
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use vd_core::entity_kind::EntityKind;
    use vd_core::realm_path::{RealmKindTag, RealmLevel};
    use vd_core::{EntityId, TransferId};
    use vd_wire::seams::directory::AuthorityRef;

    use std::ops::Range;

    use crate::directory::{DirectoryTuning, RevokeOutcome};
    use crate::drawn::{draw, once_in};

    type Launches = BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>>;
    pub(crate) type Answer = (Vec<LifecycleAction>, LedgerDelta);

    /// What a sweep reads outside the ledger.
    pub(crate) struct Outside {
        pub(crate) dir: DirectoryCore,
        dead: BTreeSet<NodeId>,
        launches: Launches,
        arriving: BTreeSet<RealmId>,
        quiesced_until: UniverseTick,
        tuning: RlmTuning,
        pub(crate) now: UniverseTick,
    }

    impl Outside {
        pub(crate) fn new(tuning: RlmTuning, now: u64) -> Outside {
            Outside {
                dir: DirectoryCore::new(DirectoryTuning::default()),
                dead: BTreeSet::new(),
                launches: BTreeMap::new(),
                arriving: BTreeSet::new(),
                quiesced_until: UniverseTick(0),
                tuning,
                now: UniverseTick(now),
            }
        }

        fn facts<'a>(&'a self, dead: &'a dyn Fn(NodeId) -> bool) -> SweepFacts<'a> {
            SweepFacts {
                dir: &self.dir,
                dead,
                launches: &self.launches,
                tuning: &self.tuning,
                now: self.now,
                quiesced_until: self.quiesced_until,
                arriving: &self.arriving,
            }
        }

        /// `node` holds `realm` from now on, at the fence after the head's.
        pub(crate) fn grant(&mut self, realm: RealmId, node: u64) {
            let key = DirectoryKey::Realm(realm);
            let fence = self
                .dir
                .head(key)
                .map_or(Fence(1), |record| record.fence.next());
            let _ = self
                .dir
                .grant(key, AuthorityRef::Shard(NodeId(node)), fence, self.now);
        }

        /// The realm manager's part of a sweep on this world: the heads that moved are told, the paced sweep decides,
        /// and its change of the ledger is applied. Returns its answer and the specification's.
        pub(crate) fn sweep(&mut self, ledger: &mut DemandLedger) -> (Answer, Answer) {
            ledger.note_heads(&mut self.dir);
            let dead = |node: NodeId| self.dead.contains(&node);
            let facts = self.facts(&dead);
            let specified = reconcile(
                ledger,
                facts.dir,
                facts.dead,
                facts.launches,
                facts.tuning,
                facts.now,
                facts.quiesced_until,
                facts.arriving,
            );
            let paced = ledger.reconcile_paced(&facts);
            ledger.apply_delta(&paced.1);
            (paced, specified)
        }

        /// The ledger's gauges and those of a pass over every row, on this world now.
        fn gauges(&mut self, ledger: &mut DemandLedger) -> ((u64, u64), (u64, u64)) {
            ledger.note_heads(&mut self.dir);
            let dead = |node: NodeId| self.dead.contains(&node);
            let facts = self.facts(&dead);
            (ledger.gauges(&facts), gauge_pass(ledger, &facts))
        }
    }

    fn lineage(levels: &[RealmLevel]) -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(levels.to_vec()))
            .expect("a lineage with one level or more has a leaf")
    }

    fn system(n: u64) -> RealmLevel {
        RealmLevel::new(RealmKindTag::System, n)
    }

    fn planet(n: u64) -> RealmLevel {
        RealmLevel::new(RealmKindTag::Planet, n)
    }

    fn hull(n: u64) -> RealmLevel {
        RealmLevel::for_ship(EntityId::pack(EntityKind::Ship, 1, n, 0))
    }

    /// The lineages at the end of a drawn world that a hull stands on: four hulls and two small ships.
    const AFLOAT: usize = 6;

    /// The lineages of a drawn world that no hull stands on: the places that a hull can fly to.
    fn ashore(lineages: &[RealmCoord]) -> &[RealmCoord] {
        &lineages[..lineages.len() - AFLOAT]
    }

    /// The lineages of a drawn world: two to four star systems, each with one to three planets, each planet with none
    /// to two areas (36 at most of these), then four hulls, each one under a drawn one of the others, and (F8-14a) a
    /// small ship in the bay of each of the first two hulls. So 10 to 42 paths in three to five levels.
    fn drawn_lineages(state: &mut u64) -> Vec<RealmCoord> {
        let mut fixed = Vec::new();
        for s in 1..=2 + draw(state) % 3 {
            fixed.push(lineage(&[system(s)]));
            for p in 1..=1 + draw(state) % 3 {
                let at = s * 10 + p;
                fixed.push(lineage(&[system(s), planet(at)]));
                for a in 1..=draw(state) % 3 {
                    let area = RealmLevel::new(RealmKindTag::Area, at * 10 + a);
                    fixed.push(lineage(&[system(s), planet(at), area]));
                }
            }
        }
        fixed.truncate(36);
        let hulls: Vec<RealmCoord> = (0..4)
            .map(|h| one_of(state, &fixed).child(hull(h)))
            .collect();
        let small: Vec<RealmCoord> = (0..2).map(|h| hulls[h].child(hull(4 + h as u64))).collect();
        fixed.into_iter().chain(hulls).chain(small).collect()
    }

    fn one_of<'a, T>(state: &mut u64, items: &'a [T]) -> &'a T {
        &items[draw(state) as usize % items.len()]
    }

    /// The windows of the random runs, short beside the time between two events of one realm.
    fn short() -> RlmTuning {
        let tuning = RlmTuning {
            demand_ttl_ticks: 12,
            empty_grace_ticks: 6,
            teardown_cooldown_ticks: 3,
            teardown_drain_ticks: 2,
            spinup_cooldown_ticks: 4,
            launch_ttl_ticks: 5,
            ..RlmTuning::cloud(20)
        };
        assert_eq!(tuning.validate(), Ok(()), "(a lawful tuning)");
        tuning
    }

    /// The index by realm, the counts of the closure and of the rows at and under each path, by one pass over the rows
    /// and their last decisions, with the counts of the desired rows and of the rows whose realm runs.
    type ByPass = (BTreeSet<(RealmId, RealmPath)>, Chains, Chains, u64, u64);

    /// The count of `rows` at and under each path.
    fn chains_by_pass<'a>(rows: impl Iterator<Item = &'a RealmPath>) -> Chains {
        let mut counts = BTreeMap::new();
        for prefix in rows.flat_map(chain_of) {
            *counts.entry(prefix).or_insert(0) += 1;
        }
        Chains(counts)
    }

    fn index_by_pass(ledger: &DemandLedger) -> ByPass {
        let desired = || ledger.rows.iter().filter(|(_, row)| row.last.desired);
        let stood = chains_by_pass(ledger.rows.keys());
        let index = stood
            .0
            .keys()
            .map(|path| (realm_of(path), path.clone()))
            .collect();
        let runs = ledger.rows.values().filter(|row| row.last.runs).count();
        (
            index,
            chains_by_pass(desired().map(|(path, _)| path)),
            stood,
            desired().count() as u64,
            runs as u64,
        )
    }

    fn index_kept(ledger: &DemandLedger) -> ByPass {
        let pace = &ledger.pace;
        (
            pace.paths.clone(),
            pace.wanted.clone(),
            pace.stood.clone(),
            pace.desired,
            pace.running,
        )
    }

    /// The cells after `coord`'s realm moved to it, by a pass over every row (F8-14a): each row whose path runs through
    /// the realm stands under the realm's new place, and two rows that meet are one.
    fn moved_by_pass(ledger: &DemandLedger, coord: &RealmCoord) -> BTreeMap<RealmPath, LedgerCell> {
        let landed = landed(coord);
        let mut cells: BTreeMap<RealmPath, LedgerCell> = BTreeMap::new();
        for (path, cell) in ledger.iter() {
            let place = path.moved(&landed).unwrap_or_else(|| path.clone());
            let coord = RealmCoord::from_path(place.clone()).expect("a row's path has a leaf");
            let cell = cells
                .remove(&place)
                .into_iter()
                .chain([cell.clone()])
                .reduce(one_row)
                .expect("the row itself");
            let _ = cells.insert(place, LedgerCell { coord, ..cell });
        }
        cells
    }

    /// The one realm of `coord` at its new place.
    fn landed(coord: &RealmCoord) -> BTreeMap<RealmId, RealmPath> {
        BTreeMap::from([(coord.lowered(), coord.path().clone())])
    }

    /// `coord`'s realm stands at it from now on, with every row under it.
    fn fly(ledger: &mut DemandLedger, coord: &RealmCoord) {
        ledger.move_realms(&landed(coord));
    }

    /// ★ G-LEDGER-BY-REALM (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 1; written before its run): 400
    /// random calls of the ledger in each of 50 runs, on 10 to 42 lineages in three to five levels. After each call:
    /// - the index by realm holds exactly one pair for each path that a row stands at or under (F8-14a: before it, for
    ///   each row and for each path of the closure), and the counts of the closure, of the rows at and under each path,
    ///   of the desired rows and of the running rows are those of a pass over the rows;
    /// - for each realm of the run, `lineage_of` names the first path of a pass over the rows that runs to it;
    /// - a move of a hull (F8-14a: with each row under it) leaves the cells that a pass over every row leaves.
    ///
    /// The last two claims show that the runs are not empty: a hull had two paths at a move more than a hundred times,
    /// and a small ship's row moved with its carrier more than a hundred times.
    /// PREDICTED on the scaffold (the index stays empty): FAILS at the first call that makes a row.
    ///
    /// **Example.** A hull has a row under the galaxy and a row under System 7. It flies into System 8, and its rows
    /// become one row under System 8, by a read of the hull's own rows alone.
    #[test]
    fn g_ledger_by_realm_the_index_follows_each_call_and_answers_as_a_pass() {
        let (mut merged, mut carried) = (0u64, 0u64);
        for seed in 1..=50u64 {
            let mut state = seed;
            let lineages = drawn_lineages(&mut state);
            let realms: BTreeSet<RealmId> = lineages.iter().map(RealmCoord::lowered).collect();
            let mut ledger = DemandLedger::default();
            let mut world = Outside::new(short(), 100);
            for call in 0..400u64 {
                world.now = UniverseTick(world.now.0 + draw(&mut state) % 3);
                let now = world.now;
                let coord = one_of(&mut state, &lineages).clone();
                let verb = [
                    DemandVerb::KeepAlive,
                    DemandVerb::Empty,
                    DemandVerb::TearDown,
                ][draw(&mut state) as usize % 3];
                let mut wanted_cells = None;
                match draw(&mut state) % 10 {
                    0..=2 => ledger.record_demand(&coord, verb, now, Fence(1)),
                    3 => ledger.mark_spawned(&coord, now),
                    4 => {
                        let parent = one_of(&mut state, ashore(&lineages));
                        let moved = parent.child(hull(draw(&mut state) % 4));
                        let realm = moved.lowered();
                        merged += u64::from(ledger.paths_of(realm).count() > 1);
                        carried += ledger
                            .iter()
                            .filter(|(path, _)| path.moved(&landed(&moved)).is_some())
                            .filter(|(path, _)| realm_of(path) != realm)
                            .count() as u64;
                        wanted_cells = Some(moved_by_pass(&ledger, &moved));
                        fly(&mut ledger, &moved);
                    }
                    5 => {
                        let _ = ledger.ensure_chain(coord.path());
                    }
                    6 => ledger.mark_reaped(coord.path(), now),
                    7 => {
                        let mut delta = LedgerDelta::default();
                        let _ = delta.set_draining.insert(coord.path().clone(), Some(now));
                        let other = one_of(&mut state, &lineages);
                        let _ = delta.retire.insert(other.path().clone());
                        ledger.apply_delta(&delta);
                    }
                    8 => world.grant(coord.lowered(), 1 + draw(&mut state) % 6),
                    _ => {
                        let _ = world.sweep(&mut ledger);
                    }
                }
                let cells: BTreeMap<RealmPath, LedgerCell> = ledger
                    .iter()
                    .map(|(path, cell)| (path.clone(), cell.clone()))
                    .collect();
                let by_pass = index_by_pass(&ledger);
                let first_by_pass: Vec<Option<&RealmPath>> = realms
                    .iter()
                    .map(|realm| by_pass.2.0.keys().find(|path| realm_of(path) == *realm))
                    .collect();
                let first: Vec<Option<&RealmPath>> = realms
                    .iter()
                    .map(|realm| ledger.lineage_of(*realm))
                    .collect();
                assert_eq!(
                    first, first_by_pass,
                    "[G-LEDGER-BY-REALM] (seed {seed}, call {call}: the first path)"
                );
                assert_eq!(
                    (index_kept(&ledger), &cells),
                    (by_pass, wanted_cells.as_ref().unwrap_or(&cells)),
                    "[G-LEDGER-BY-REALM] (seed {seed}, call {call}: the index, the counts of the closure, of the rows \
                     at and under each path, of the desired rows and of the running rows; the cells after a move)"
                );
            }
        }
        println!(
            "  reading [G-LEDGER-BY-REALM]: {merged} moves of a hull with two paths or more, {carried} rows that moved \
             with a hull"
        );
        assert!(
            merged > 100,
            "a hull had two paths at a move {merged} times"
        );
        assert!(carried > 100, "a row moved with a hull {carried} times");
    }

    /// The leases of the random runs, short beside the time between two renewals of one computer (F8-16c, rule B-6).
    fn short_leases() -> DirectoryTuning {
        DirectoryTuning {
            lease_ttl_ticks: 8,
            lease_renew_interval_ticks: 2,
            ..DirectoryTuning::default()
        }
    }

    /// The kinds of event of [`drawn_event`], and three kinds of action with the refusals, by the count of each.
    type Counts = BTreeMap<&'static str, u64>;

    /// One event between two sweeps of G-PACE-EQUAL, told as the realm manager tells it. Returns its kind.
    fn drawn_event(
        state: &mut u64,
        ledger: &mut DemandLedger,
        world: &mut Outside,
        lineages: &[RealmCoord],
    ) -> &'static str {
        let coord = one_of(state, lineages).clone();
        let key = DirectoryKey::Realm(coord.lowered());
        let node = 1 + draw(state) % 6;
        let head = world.dir.head(key);
        // A demand can come late, and out of the order of its ticks.
        let sent = UniverseTick(world.now.0 - draw(state) % 4);
        match draw(state) % 15 {
            0 => {
                ledger.record_demand(&coord, DemandVerb::KeepAlive, sent, Fence(1));
                "a keep-alive"
            }
            1 => {
                ledger.record_demand(&coord, DemandVerb::SpinUp, sent, Fence(1));
                "a spin-up demand"
            }
            2 | 3 => {
                ledger.record_demand(&coord, DemandVerb::Empty, sent, Fence(1));
                "an empty report"
            }
            4 => {
                ledger.record_demand(&coord, DemandVerb::TearDown, sent, Fence(1));
                "a tear-down demand"
            }
            5 => {
                // The head of a launch appears: the realm manager ends the launch, in every second case here.
                world.grant(coord.lowered(), node);
                if once_in(state, 2) {
                    let _ = world.launches.remove(coord.path());
                    ledger.mark(coord.path());
                }
                "a grant"
            }
            6 => {
                let fence = head.map_or(Fence(1), |record| record.fence);
                let to = AuthorityRef::Shard(NodeId(node));
                let _ = world.dir.commit_cas(key, fence, to, world.now);
                "a commit"
            }
            7 => {
                let fence = head.map_or(Fence(1), |record| record.fence);
                let _ = world.dir.revoke(key, fence);
                "a revoke"
            }
            8 => {
                if head.is_some_and(|record| record.in_transfer.is_some()) {
                    let _ = world.dir.abort_clear(key, TransferId(1));
                } else {
                    let _ = world.dir.lock_transfer(key, TransferId(1));
                }
                "a lock or its end"
            }
            9 => {
                if !world.dead.remove(&NodeId(node)) {
                    let _ = world.dead.insert(NodeId(node));
                }
                ledger.note_death(&world.dir, NodeId(node));
                "a latch or its end"
            }
            10 => {
                if world.launches.remove(coord.path()).is_none() {
                    let launch = BTreeMap::from([(NodeId(node), world.now)]);
                    let _ = world.launches.insert(coord.path().clone(), launch);
                }
                ledger.mark(coord.path());
                "a launch or its end"
            }
            11 => {
                if !world.arriving.remove(&coord.lowered()) {
                    let _ = world.arriving.insert(coord.lowered());
                }
                "an arrival or its end"
            }
            12 => {
                let parent = one_of(state, ashore(lineages));
                fly(ledger, &parent.child(hull(draw(state) % 4)));
                "a hull's move"
            }
            13 => {
                let held: Vec<RealmId> = world.dir.realms_of(NodeId(node)).collect();
                for key in held.into_iter().map(DirectoryKey::Realm) {
                    let fence = world.dir.head(key).map_or(Fence(0), |head| head.fence);
                    let _ = world.dir.renew(key, fence, world.now);
                }
                "a computer renews its leases"
            }
            _ => {
                let _ = ledger.ensure_chain(coord.path());
                "a chain made"
            }
        }
    }

    /// Carry `action` out on the world as the realm manager does. Returns its kind.
    pub(crate) fn carry_out(
        ledger: &mut DemandLedger,
        world: &mut Outside,
        action: &LifecycleAction,
        node: u64,
    ) -> &'static str {
        match action {
            LifecycleAction::SpinUp { coord } => {
                ledger.mark_spawned(coord, world.now);
                let launch = BTreeMap::from([(NodeId(node), world.now)]);
                let _ = world.launches.insert(coord.path().clone(), launch);
                ledger.mark(coord.path());
                "a spin-up"
            }
            LifecycleAction::Kill { path, fence, .. } => {
                let key = DirectoryKey::Realm(realm_of(path));
                if world.dir.revoke(key, *fence) == RevokeOutcome::Revoked {
                    ledger.mark_reaped(path, world.now);
                    let _ = world.launches.remove(path);
                    ledger.mark(path);
                }
                "a kill"
            }
            LifecycleAction::ForceReap { path, fence, .. } => {
                let key = DirectoryKey::Realm(realm_of(path));
                let _ = world.dir.revoke(key, *fence);
                let _ = world.launches.remove(path);
                ledger.mark(path);
                "a force-reap"
            }
        }
    }

    /// ★ G-PACE-EQUAL (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 2; written before its run): THE PACED
    /// SWEEP GIVES THE SPECIFICATION'S ANSWER, with no audit, so the events alone must be complete. 400 sweeps in each
    /// of 200 runs, on 10 to 42 lineages in three to five levels whose realms run at six nodes. Between two sweeps come
    /// none to four drawn events in every second run, and one event in four sweeps in the others (long quiet times),
    /// with a step of one tick, or of 1 to 40 ticks once in ten; once in a hundred sweeps the quiesce gets a new end.
    /// ★ F8-16c (rule B-6): in one run of three the holders renew short leases, so demands are held, looked at and let go.
    /// Each action is carried out on the world, and one in four is refused. At each sweep the actions with their order,
    /// the change of the ledger and the gauges after the actions are equal, bit for bit, and no decision is a
    /// correction.
    ///
    /// The last claim shows that the runs are not empty: each kind of event and each kind of action came more than a
    /// hundred times. PREDICTED on the scaffold (the sweep decides nothing): FAILS at the first sweep with an action.
    #[test]
    fn g_pace_equal_the_paced_sweep_gives_the_answer_of_the_specification() {
        let mut counts = Counts::new();
        for seed in 1..=200u64 {
            let mut state = seed;
            let lineages = drawn_lineages(&mut state);
            let mut ledger = DemandLedger::default();
            let long = RlmTuning::cloud(20);
            let base = if seed % 4 == 0 { long } else { short() };
            let mut world = Outside::new(base, 100);
            world.tuning.audit_paths_per_sweep = 0;
            if seed % 3 == 0 {
                world.dir = DirectoryCore::new(short_leases());
            }
            for sweep in 0..400u64 {
                let events = if seed % 2 == 0 {
                    draw(&mut state) % 5
                } else {
                    u64::from(once_in(&mut state, 4))
                };
                for _ in 0..events {
                    let kind = drawn_event(&mut state, &mut ledger, &mut world, &lineages);
                    *counts.entry(kind).or_insert(0) += 1;
                }
                if once_in(&mut state, 100) {
                    world.quiesced_until = UniverseTick(world.now.0 + draw(&mut state) % 30);
                    *counts.entry("a new quiesce").or_insert(0) += 1;
                }
                let (paced, specified) = world.sweep(&mut ledger);
                assert_eq!(
                    paced, specified,
                    "[G-PACE-EQUAL] (seed {seed}, sweep {sweep}, tick {:?}: the actions in their order, and the change \
                     of the ledger)",
                    world.now
                );
                for hold in paced.1.holds.values() {
                    let kind = match hold {
                        Hold::Begins(_) => "a hold begins",
                        Hold::GoesOn(_) => "a hold goes on",
                        Hold::Ends(_) => "a hold ends",
                    };
                    *counts.entry(kind).or_insert(0) += 1;
                }
                for action in &paced.0 {
                    if once_in(&mut state, 4) {
                        *counts.entry("an action refused").or_insert(0) += 1;
                        continue;
                    }
                    let node = 1 + draw(&mut state) % 6;
                    let kind = carry_out(&mut ledger, &mut world, action, node);
                    *counts.entry(kind).or_insert(0) += 1;
                }
                let (kept, by_pass) = world.gauges(&mut ledger);
                assert_eq!(
                    (kept, ledger.pace_counts().corrections),
                    (by_pass, 0),
                    "[G-PACE-EQUAL] (seed {seed}, sweep {sweep}: the gauges after the actions; the corrections)"
                );
                let step = if once_in(&mut state, 10) {
                    1 + draw(&mut state) % 40
                } else {
                    1
                };
                world.now = UniverseTick(world.now.0 + step);
            }
        }
        println!("  reading [G-PACE-EQUAL]: {counts:?}");
        let least = counts.values().min().copied();
        assert_eq!(
            (counts.len(), least > Some(100)),
            (22, true),
            "[G-PACE-EQUAL] each of the 15 kinds of event, of the 3 changes of a hold and of the 3 kinds of action, and \
             the refusals, came more than a hundred times: {counts:?}"
        );
    }

    /// A sweep at each tick from `from` to `to` with no event between two of them; the actions are not carried out. At
    /// each one the paced answer is the specification's. Returns the ticks at which the answer held an action or a
    /// change of the ledger, and the ticks at which the sweep decided a path.
    fn quiet_run(
        ledger: &mut DemandLedger,
        world: &mut Outside,
        from: u64,
        to: u64,
    ) -> (Vec<u64>, Vec<u64>) {
        let (mut acts, mut decides) = (Vec::new(), Vec::new());
        for tick in from..=to {
            world.now = UniverseTick(tick);
            let before = ledger.pace_counts().decided;
            let (paced, specified) = world.sweep(ledger);
            assert_eq!(
                paced, specified,
                "(tick {tick}: the specification's answer)"
            );
            acts.extend((paced != Answer::default()).then_some(tick));
            decides.extend((ledger.pace_counts().decided > before).then_some(tick));
        }
        (acts, decides)
    }

    /// ★ G-PACE-DUE (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 3; written before its run): EACH TEST OF
    /// TIME ALONE. After the events of its case no event comes, and there is a sweep at each tick, with no audit. The
    /// answer changes at the tick that the tuning states (the cloud's at 20 Hz: a demand lives 80 ticks, a grace, a
    /// drain 10, a cooldown 20, the dwell 80; a window longer than its case where the case names one), and at each
    /// sweep it is the specification's. Between two such ticks no sweep decides a path. Required, exact (the ticks with
    /// an answer; the ticks with a decision):
    /// - (a) THE DEMAND'S END: System 7 runs, its keep-alive comes at 100, its empty report at 110 (it marks nothing):
    ///   the drain opens at 181, the first tick past the demand;
    /// - (b) THE GRACE'S END: a planet of System 7 runs and reports empty at 200, and the quiesce holds each teardown:
    ///   at 222 the report is not fresh (★ RESTATED by F8-17b, rule (m): two beats and a tick; it was 211, one beat), so the planet is
    ///   desired and System 7, which has no head, spins up;
    /// - (c) THE DWELL: System 7 was spun up at 300 and reports empty at 300: the drain opens at 380 (its spin-up
    ///   cooldown ends at 320, a decision with no answer);
    /// - (d) THE SPIN-UP COOLDOWN: System 7 is demanded and was spun up at 400, and its launch is gone: it spins up at
    ///   420;
    /// - (e) THE TEARDOWN COOLDOWN: System 7 was torn down at 500, runs again and reports empty at 500: the drain opens
    ///   at 520;
    /// - (f) THE DRAIN: System 7 reports empty at 600: the drain opens at 600 and the kill comes at 610;
    /// - (g) THE QUIESCE: System 7 reports empty at 700 and the quiesce ends at 750: the drain opens at 750;
    /// - (h) ★ THE LOOK (F8-16c, rule B-6): a planet is demanded at 800, when System 7 gets its lease until 840, and nobody
    ///   hears System 7 any more: the demand is held at 881, the first tick past its age, and looked at in each beat from
    ///   there on.
    ///
    /// PREDICTED on the scaffold (the sweep decides nothing): FAILS.
    #[test]
    fn g_pace_due_each_test_of_time_alone_changes_the_answer_at_its_tick() {
        let s7 = lineage(&[system(7)]);
        let p71 = lineage(&[system(7), planet(71)]);
        let tuning = RlmTuning {
            audit_paths_per_sweep: 0,
            ..RlmTuning::cloud(20)
        };
        let long_grace = RlmTuning {
            empty_grace_ticks: 10_000,
            ..tuning
        };
        let long_demand = RlmTuning {
            demand_ttl_ticks: 10_000,
            ..tuning
        };
        let at = UniverseTick;
        let world = |tuning: RlmTuning, running: Option<&RealmCoord>| {
            let mut outside = Outside::new(tuning, 1);
            if let Some(coord) = running {
                outside.grant(coord.lowered(), 5);
            }
            (DemandLedger::default(), outside)
        };
        let mut got = Vec::new();

        let (mut l, mut w) = world(long_grace, Some(&s7));
        l.record_demand(&s7, DemandVerb::KeepAlive, at(100), Fence(1));
        let early = quiet_run(&mut l, &mut w, 100, 109);
        l.record_demand(&s7, DemandVerb::Empty, at(110), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 110, 185);
        got.push(("a, before its report", early.0, early.1));
        got.push(("a", acts, decides));

        let (mut l, mut w) = world(tuning, Some(&p71));
        w.quiesced_until = at(10_000);
        l.record_demand(&p71, DemandVerb::Empty, at(200), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 200, 222);
        got.push(("b", acts, decides));

        let (mut l, mut w) = world(long_grace, Some(&s7));
        l.mark_spawned(&s7, at(300));
        l.record_demand(&s7, DemandVerb::Empty, at(300), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 300, 385);
        got.push(("c", acts, decides));

        let (mut l, mut w) = world(long_demand, None);
        l.record_demand(&s7, DemandVerb::KeepAlive, at(400), Fence(1));
        l.mark_spawned(&s7, at(400));
        let (acts, decides) = quiet_run(&mut l, &mut w, 400, 420);
        got.push(("d", acts, decides));

        let (mut l, mut w) = world(long_grace, Some(&s7));
        l.record_demand(&s7, DemandVerb::Empty, at(500), Fence(1));
        l.mark_reaped(s7.path(), at(500));
        let (acts, decides) = quiet_run(&mut l, &mut w, 500, 525);
        got.push(("e", acts, decides));

        let (mut l, mut w) = world(long_grace, Some(&s7));
        l.record_demand(&s7, DemandVerb::Empty, at(600), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 600, 610);
        got.push(("f", acts, decides));

        let (mut l, mut w) = world(long_grace, Some(&s7));
        w.quiesced_until = at(750);
        l.record_demand(&s7, DemandVerb::Empty, at(700), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 700, 755);
        got.push(("g", acts, decides));

        let (mut l, mut w) = world(tuning, None);
        w.dir = DirectoryCore::new(DirectoryTuning::cloud(20));
        w.now = at(800);
        w.grant(s7.lowered(), 5);
        w.grant(p71.lowered(), 6);
        l.record_demand(&p71, DemandVerb::KeepAlive, at(800), Fence(1));
        let (acts, decides) = quiet_run(&mut l, &mut w, 800, 905);
        got.push(("h", acts, decides));

        let required = vec![
            ("a, before its report", vec![], vec![100]),
            ("a", vec![181], vec![181, 182]),
            ("b", vec![222], vec![200, 222]),
            ("c", vec![380], vec![300, 320, 380, 381]),
            ("d", vec![420], vec![400, 420]),
            ("e", vec![520], vec![500, 520, 521]),
            ("f", vec![600, 610], vec![600, 601, 610]),
            ("g", vec![750], vec![700, 750, 751]),
            (
                "h",
                vec![881, 891, 901],
                vec![800, 881, 882, 891, 892, 901, 902],
            ),
        ];
        for ((name, acts, decides), (_, r_acts, r_decides)) in got.iter().zip(&required) {
            println!(
                "  reading [G-PACE-DUE] ({name}): the answer at {acts:?} (required {r_acts:?}), a decision at \
                 {decides:?} (required {r_decides:?})"
            );
        }
        assert_eq!(
            got, required,
            "[G-PACE-DUE] each case: the ticks with an answer, the ticks with a decision"
        );
    }

    /// ★ F8-16c (rule B-6): a star system and its one planet, each at its own computer at 20 Hz. A player flies beside the
    /// planet and nobody is on it, so the planet says that it is empty. In each beat of ten ticks both
    /// computers renew their realm's lease, System 7 says that it wants the planet, and the planet says that it is empty (★ CORRECTED by
    /// F8-17b, rule (m): before, at each tick).
    struct InRange {
        ledger: DemandLedger,
        world: Outside,
        s7: RealmCoord,
        p71: RealmCoord,
        /// The ticks in which System 7 wants the planet.
        wants: Range<u64>,
        /// The ticks in which nobody hears System 7's computer.
        silent: Range<u64>,
        /// ★ F8-17b (rule (m)): the ticks in which somebody is on the planet, and whether it says so when they come.
        people: Range<u64>,
        says_so: bool,
        /// How many ticks a word is on its way. It names the tick in which it was said.
        way: u64,
    }

    /// The first tick of a cut in the gates of rule B-6: the words of tick 200 came, and the lease lasts until 240.
    const CUT: u64 = 201;

    impl InRange {
        fn new(leases: DirectoryTuning, wants: Range<u64>, silent: Range<u64>) -> InRange {
            let mut world = Outside::new(
                RlmTuning {
                    audit_paths_per_sweep: 0,
                    ..RlmTuning::cloud(20)
                },
                100,
            );
            world.dir = DirectoryCore::new(leases);
            let s7 = lineage(&[system(7)]);
            let p71 = lineage(&[system(7), planet(71)]);
            world.grant(s7.lowered(), 5);
            world.grant(p71.lowered(), 6);
            InRange {
                ledger: DemandLedger::default(),
                world,
                s7,
                p71,
                wants,
                silent,
                people: 0..0,
                says_so: true,
                way: 0,
            }
        }

        /// The computer of `realm` renews the lease of its realm.
        fn renews(&mut self, realm: RealmId) {
            let key = DirectoryKey::Realm(realm);
            let fence = self.world.dir.head(key).map_or(Fence(0), |head| head.fence);
            let _ = self.world.dir.renew(key, fence, self.world.now);
        }

        /// The words of the tick `now`, and its sweep, which both kernels answer alike. Returns whether it stops the planet.
        fn stops_at(&mut self, now: u64) -> bool {
            self.world.now = UniverseTick(now);
            if now.is_multiple_of(10) {
                self.renews(self.p71.lowered());
                if !self.silent.contains(&now) {
                    self.renews(self.s7.lowered());
                }
            }
            let said = now - self.way;
            let is_beat = said.is_multiple_of(10);
            let is_wish = is_beat & !self.silent.contains(&said) & self.wants.contains(&said);
            let somebody_came = self.says_so & (said == self.people.start);
            let is_empty = !self.people.contains(&said) & (is_beat | (said == self.people.end));
            let words = [
                (is_wish | somebody_came, DemandVerb::KeepAlive),
                (is_empty, DemandVerb::Empty),
            ];
            for (_, verb) in words.into_iter().filter(|(is_said, _)| *is_said) {
                let said = UniverseTick(said);
                self.ledger.record_demand(&self.p71, verb, said, Fence(1));
            }
            let (paced, specified) = self.world.sweep(&mut self.ledger);
            assert_eq!(paced, specified, "(tick {now}: the specification's answer)");
            let stop = LifecycleAction::Kill {
                path: self.p71.path().clone(),
                node: NodeId(6),
                fence: Fence(1),
            };
            paced.0.contains(&stop)
        }

        /// The first tick from `from` to `to` at which the planet is stopped.
        fn stopped(&mut self, from: u64, to: u64) -> Option<u64> {
            (from..=to).find(|now| self.stops_at(*now))
        }
    }

    /// ★ G-DEMAND-CUT 1 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-6; written before its run): nobody hears
    /// System 7's computer for 3, 5, 8 and 12 seconds, and then it is heard again. Required, exact:
    /// - (a) System 7 says its wish again in its first beat: the planet is never stopped;
    /// - (b) System 7 wants the planet no more: a silence of 3 s ends before the demand does, so the planet stops 91 ticks
    ///   behind the last word (81 of the demand, 10 of the drain), as always. Behind a longer one the demand begins anew at
    ///   the first look, one tick behind the return here, and the planet stops 92 ticks behind the return.
    ///
    /// PREDICTED on the text before the rule: FAILS, because the planet stops at tick 291 in each story of 5 s and more.
    ///
    /// **Example.** The cable of System 7's computer is out for eight seconds. The empty planet beside a player's ship runs
    /// on. Before, its computer was stopped after four and a half seconds and had to start again behind the heal.
    #[test]
    fn g_demand_cut_1_an_empty_planet_in_range_outlives_the_silence_of_its_star_system() {
        let stops = [60, 100, 160, 240].map(|silent: u64| {
            let back = 200 + silent;
            [u64::MAX, 201].map(|end| {
                let mut story = InRange::new(DirectoryTuning::cloud(20), 0..end, CUT..back);
                story.stopped(101, back + 300)
            })
        });
        println!(
            "  reading [G-DEMAND-CUT 1]: the tick at which the planet stops, for each silence (it ends at 260, 300, 360 and \
             440), with the wish said again and without: {stops:?}"
        );
        assert_eq!(
            stops,
            [
                [None, Some(291)],
                [None, Some(392)],
                [None, Some(452)],
                [None, Some(532)],
            ],
            "[G-DEMAND-CUT 1] (silences of 3, 5, 8 and 12 s)"
        );
    }

    /// ★ The order of the shipped times that rule B-6 needs, at each shipped rate: a demand that a parent said last one beat
    /// before its last renewal still stands when the lease of that renewal ended. Else a silence would be seen too late, and
    /// no demand would ever be held.
    #[test]
    fn the_lease_of_a_silent_parent_ends_before_its_demands_do() {
        for hz in [10, 20, 50] {
            let (rlm, leases) = (RlmTuning::cloud(hz), DirectoryTuning::cloud(hz));
            let silence_is_seen = leases.lease_ttl_ticks + leases.lease_renew_interval_ticks;
            assert!(
                silence_is_seen + rlm.look_again_ticks() < rlm.demand_ttl_ticks,
                "at {hz} Hz: {rlm:?} {leases:?}"
            );
        }
    }

    /// ★ G-DEMAND-CUT 2 (rule B-6): the silence holds only a demand that still stood when the lease ended, at tick 240.
    /// Required, exact: with a last wish at tick 160 (80 ticks before the end of the lease, the longest life of a demand)
    /// the planet is held, and it stops 92 ticks behind the return at 400. With a last wish at 150 the demand ends at 231 by
    /// its age, and the planet stops at 241. A planet that nobody ever wanted stops as soon as its drain ends, at 120 (★ RESTATED by F8-17b,
    /// rule (m), before its run: its first word "empty" comes at 110; it was 111).
    ///
    /// PREDICTED on the text before the rule: FAILS at the first story alone (it stops at 251).
    ///
    /// **Example.** A player flew away from the planet, and some seconds later the cable of System 7's computer breaks. The
    /// planet stops as always.
    #[test]
    fn g_demand_cut_2_a_demand_that_ended_before_the_silence_is_not_held() {
        let stops = [161, 151, 0].map(|end| {
            let mut story = InRange::new(DirectoryTuning::cloud(20), 0..end, CUT..400);
            story.stopped(101, 700)
        });
        assert_eq!(
            stops,
            [Some(492), Some(241), Some(120)],
            "[G-DEMAND-CUT 2] (the last wish at 160, at 150, never)"
        );
    }

    /// ★ G-DEMAND-CUT 3 (rule B-6): nobody hears System 7's computer any more, and at tick 340 its realm is taken back. The
    /// first look behind that is at 341, and there the demand begins anew. Required, exact: with no other computer the
    /// planet stops at 432, so a dead parent holds nobody for good. Where another computer takes System 7 at 345 and wants
    /// the planet from 410 on, the planet is never stopped.
    ///
    /// PREDICTED on the text before the rule: FAILS (the planet stops at 291 in both).
    ///
    /// **Example.** System 7's computer burns out. Its next one starts within seconds and finds the empty planet running
    /// beside the ship of the player who comes back.
    #[test]
    fn g_demand_cut_3_a_demand_ages_again_where_nobody_holds_the_parents_realm() {
        let stops = [false, true].map(|starts_again| {
            let mut story = InRange::new(DirectoryTuning::cloud(20), 0..u64::MAX, CUT..346);
            let early = story.stopped(101, 339);
            let key = DirectoryKey::Realm(story.s7.lowered());
            let taken = story.world.dir.revoke(key, Fence(1));
            assert_eq!(taken, RevokeOutcome::Revoked, "(the fixture)");
            story.wants = 0..0;
            let on_its_way = story.stopped(340, 344);
            if starts_again {
                story.world.grant(story.s7.lowered(), 9);
                story.wants = 410..u64::MAX;
            }
            (early, on_its_way, story.stopped(345, 900))
        });
        assert_eq!(
            stops,
            [(None, None, Some(432)), (None, None, None)],
            "[G-DEMAND-CUT 3] (no other computer; another one from tick 345 on)"
        );
    }

    /// ★ G-DEMAND-CUT 4 (rule B-6): where the holders renew no lease, no lease says who is silent, so nothing is held.
    /// Required, exact: each answer is the one of the text before the rule: the planet stops at 291 behind each silence.
    #[test]
    fn g_demand_cut_4_without_renewals_a_demand_ends_by_its_age() {
        let stops = [100, 160, 240].map(|silent| {
            let leases = DirectoryTuning::default();
            let mut story = InRange::new(leases, 0..201, CUT..200 + silent);
            story.stopped(101, 700)
        });
        assert_eq!(stops, [Some(291); 3], "[G-DEMAND-CUT 4] (5, 8 and 12 s)");
    }

    /// ★ G-DEMAND-CUT 7 (rule B-6; 5 and 6 are on the real path): a hold that the audit alone found is a correction, as each other
    /// change of a row is. Nobody hears System 7's computer from tick 201 on, so the demand of tick 200 ends at 281. The names
    /// of the rows that are due are dropped before that tick, so no test of time comes, and the audit reads each row at each
    /// sweep. Required, exact: no correction up to tick 280, and one at 281, where the hold begins.
    ///
    /// **Example.** A new code path forgets the look at a held demand. The planet runs on all the same, and the count says that
    /// an event did not come.
    #[test]
    fn g_demand_cut_7_a_hold_that_the_audit_alone_found_is_a_correction() {
        let mut story = InRange::new(DirectoryTuning::cloud(20), 0..u64::MAX, CUT..u64::MAX);
        story.world.tuning.audit_paths_per_sweep = 64;
        let early = story.stopped(101, 280);
        let before = story.ledger.pace_counts().corrections;
        story.ledger.pace.due.clear(); // no test of time comes: the names are dropped
        let stops = story.stops_at(281);
        let corrections = story.ledger.pace_counts().corrections;
        assert_eq!(
            (early, before, stops, corrections),
            (None, 0, false, 1),
            "[G-DEMAND-CUT 7] (the stop up to tick 280, the corrections until then, the stop at 281, the corrections)"
        );
    }

    /// ★ G-WISH 3 (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): the reconciler hears each word once in a beat, two ticks behind the tick in
    /// which it was said. Required, exact:
    /// - (a) an empty planet that a player has in range is never stopped;
    /// - (b) one that nobody wants any more is stopped 91 ticks behind the last wish (81 of the demand, 10 of the drain), as with a word at each
    ///   tick;
    /// - (c) where somebody comes onto it in the last twenty ticks of that time, and it says so at once, it is never stopped. Where it does not say so, its
    ///   last word "empty" still counts, and it is stopped with them on it;
    /// - (d) when they are gone it says that it is empty, and it is stopped as soon as that word came and the drain ended.
    ///
    /// PREDICTED on the text before the rule, where a word "empty" counts for one beat: FAILS at (b): each beat has a tick in which no word counts, so
    /// the drain begins anew in each beat, and the planet is never stopped.
    ///
    /// **Example.** A pilot flies away from a moon that nobody is on. Four and a half seconds later its computer is free for another realm. Where the pilot
    /// turns round and lands in the last second, the moon stays.
    #[test]
    fn g_wish_3_the_reconciler_does_the_same_with_one_word_in_a_beat() {
        let stopped = |last_wish: u64, people: Range<u64>, says_so: bool| {
            let wants = 0..last_wish.saturating_add(1);
            let mut story = InRange::new(DirectoryTuning::cloud(20), wants, 0..0);
            (story.people, story.says_so, story.way) = (people, says_so, 2);
            story.stopped(102, 1_100)
        };
        let (never, for_good) = (0..0, u64::MAX);
        assert_eq!(stopped(for_good, never.clone(), true), None, "(a)");
        assert_eq!(stopped(200, never, true), Some(291), "(b)");
        for comes in 271..=288 {
            let there = comes..for_good;
            assert_eq!(stopped(200, there.clone(), true), None, "(c) at {comes}");
            assert_eq!(stopped(200, there, false), Some(291), "(c) at {comes}");
        }
        assert_eq!(stopped(200, 285..503, true), Some(515), "(d)");
    }

    /// A settled world: `parents` star systems with ten planets each. Each realm runs, and each planet has a row that
    /// its system's shard demands at its own beat, once in ten ticks (System s at each tick t with t mod 10 = s
    /// mod 10). The systems have no row: each one is in the closure of its planets.
    struct Settled {
        parents: u64,
        ledger: DemandLedger,
        world: Outside,
    }

    /// A planet of a settled world: the `p`-th one of System `s`.
    fn settled_planet(s: u64, p: u64) -> RealmCoord {
        lineage(&[system(s), planet(s * 10 + p)])
    }

    /// The star systems of the settled world of the gates.
    const SETTLED_PARENTS: u64 = 100;
    const SETTLED_CHILDREN: u64 = 10;
    /// The beat of a parent's keep-alives, in ticks.
    const BEAT: u64 = 10;

    impl Settled {
        /// The world at `now`, with one keep-alive of each planet at `now`, before its first sweep.
        fn new(parents: u64, audit_paths_per_sweep: u64, now: u64) -> Settled {
            let tuning = RlmTuning {
                audit_paths_per_sweep,
                ..RlmTuning::cloud(20)
            };
            let mut settled = Settled {
                parents,
                ledger: DemandLedger::default(),
                world: Outside::new(tuning, now),
            };
            for s in 0..parents {
                settled.world.grant(RealmId::System(s), 1_000 + s);
                for p in 0..SETTLED_CHILDREN {
                    let realm = settled_planet(s, p).lowered();
                    settled.world.grant(realm, 100_000 + s * 10 + p);
                }
                settled.keep_alive(s);
            }
            settled
        }

        fn keep_alive(&mut self, s: u64) {
            for p in 0..SETTLED_CHILDREN {
                let now = self.world.now;
                self.ledger.record_demand(
                    &settled_planet(s, p),
                    DemandVerb::KeepAlive,
                    now,
                    Fence(1),
                );
            }
        }

        /// The next tick, with the keep-alives of each parent whose beat it is. Returns the tick.
        fn next_tick(&mut self) -> u64 {
            self.world.now = UniverseTick(self.world.now.0 + 1);
            let now = self.world.now.0;
            (0..self.parents)
                .filter(|s| s % BEAT == now % BEAT)
                .for_each(|s| self.keep_alive(s));
            now
        }

        /// The next tick, then one sweep. Returns the count of the rows whose tick came, the count of the paths that
        /// the sweep decided, its answer and the specification's.
        fn step(&mut self) -> (u64, u64, Answer, Answer) {
            let now = self.next_tick();
            let due = self.ledger.rows.values().filter(|r| r.last.due == now);
            let due = due.count() as u64;
            let before = self.ledger.pace_counts().decided;
            let (paced, specified) = self.world.sweep(&mut self.ledger);
            let decided = self.ledger.pace_counts().decided - before;
            (due, decided, paced, specified)
        }
    }

    /// ★ G-PACE-QUIET (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 4; written before its run): A SWEEP
    /// WITH NO CHANGE COSTS ITS AUDIT AND THE ROWS WHOSE TICK CAME. 1 000 planets run and are demanded under 100 star
    /// systems, and each system's keep-alives come at its own beat. After a warm-up of 100 sweeps, over 200 sweeps with
    /// no answer:
    /// - with the cloud's audit (64 paths) each sweep decides at most 64 paths and the rows whose tick came, the mean
    ///   is at most 80, and no decision is a correction;
    /// - with no audit each sweep decides exactly the ten rows of each system whose rows come due at its tick, by the
    ///   model of the test (a demand's end is 81 ticks after the last keep-alive before the decision), and more than a
    ///   hundred of the 200 sweeps decide none.
    ///
    /// PREDICTED on the scaffold (the sweep decides nothing): FAILS (the systems whose rows come due).
    ///
    /// **Example.** 1 000 planets run with a player near each one. One tick decides about 75 of them, and not all.
    #[test]
    fn g_pace_quiet_a_sweep_with_no_change_decides_the_audit_and_the_rows_that_come_due() {
        let start = 10_000u64;
        let audit = RlmTuning::cloud(20).audit_paths_per_sweep;
        let mut settled = Settled::new(SETTLED_PARENTS, audit, start);
        let warm: Vec<_> = (0..100).map(|_| settled.step()).collect();
        let steps: Vec<_> = (0..200).map(|_| settled.step()).collect();
        let past_bound = steps
            .iter()
            .filter(|(due, decided, _, _)| *decided > audit + due)
            .count();
        let mean = steps.iter().map(|(_, decided, _, _)| decided).sum::<u64>() as f64 / 200.0;
        let most = steps.iter().map(|(_, decided, _, _)| *decided).max();
        let answers = warm
            .iter()
            .chain(&steps)
            .filter(|(_, _, paced, specified)| {
                (*paced != Answer::default()) | (*specified != Answer::default())
            })
            .count();
        println!(
            "  reading [G-PACE-QUIET] with the audit: a mean of {mean:.2} paths a sweep, the most {most:?}, of {} \
             paths",
            settled.ledger.pace.paths.len()
        );
        assert_eq!(
            (
                past_bound,
                mean <= 80.0,
                answers,
                settled.ledger.pace_counts().corrections
            ),
            (0, true, 0, 0),
            "[G-PACE-QUIET] with the audit (the sweeps past the bound; the mean, {mean}, at most 80; the sweeps with \
             an answer; the corrections)"
        );

        let ttl = settled.world.tuning.demand_ttl_ticks;
        let mut settled = Settled::new(SETTLED_PARENTS, 0, start);
        // The model: the last keep-alive of each system, and the tick at which its rows come due.
        let mut beat = [start; SETTLED_PARENTS as usize];
        let mut due = [start + 1; SETTLED_PARENTS as usize];
        let mut quiet = 0;
        for sweep in 0..300u64 {
            let (_, decided, paced, specified) = settled.step();
            let now = start + 1 + sweep;
            let mut wanted = 0;
            for (s, (beat, due)) in beat.iter_mut().zip(&mut due).enumerate() {
                if s as u64 % BEAT == now % BEAT {
                    *beat = now;
                }
                if *due == now {
                    *due = *beat + ttl + 1;
                    wanted += SETTLED_CHILDREN;
                }
            }
            // The first sweep decides every path: the rows, and the systems that enter the closure.
            let first = u64::from(sweep == 0) * SETTLED_PARENTS;
            quiet += u64::from((sweep >= 100) & (decided == 0));
            assert_eq!(
                (decided, paced, specified),
                (wanted + first, Answer::default(), Answer::default()),
                "[G-PACE-QUIET] with no audit (sweep {sweep}: the paths decided, the answer, the specification's)"
            );
        }
        println!(
            "  reading [G-PACE-QUIET] with no audit: {quiet} of the last 200 sweeps decided no path"
        );
        assert!(quiet > 100, "{quiet} of 200 sweeps decide no path");
    }

    /// ★ G-PACE-AUDIT (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 5; written before its run): AN EVENT
    /// THAT DOES NOT COME DELAYS A DECISION AND NEVER LOSES IT. In the settled world the head of one planet goes, and
    /// the directory's names are dropped, so no event marks it. The specification spins the planet up again at the next
    /// sweep. The audit finds it within ceil(paths / 64) sweeps: the answer is the specification's from there on, and
    /// the two decisions that the audit alone changed (the planet runs no more; it spins up) are counted as
    /// corrections.
    /// PREDICTED on the scaffold (the sweep decides nothing): FAILS (no answer).
    ///
    /// **Example.** A new code path revokes the home planet's key and forgets to name it. The home planet starts again
    /// less than one second later than it should, and the log holds one warning.
    #[test]
    fn g_pace_audit_a_change_with_no_event_is_found_within_one_round_of_the_audit() {
        let audit = RlmTuning::cloud(20).audit_paths_per_sweep;
        let mut settled = Settled::new(SETTLED_PARENTS, audit, 10_000);
        (0..100).for_each(|_| drop(settled.step()));
        let lost = settled_planet(53, 7);
        let key = DirectoryKey::Realm(lost.lowered());
        let gone = settled.world.dir.revoke(key, Fence(1));
        let _ = settled.world.dir.take_moved_realms(); // no event: the names are dropped
        let round = (settled.ledger.pace.paths.len() as u64).div_ceil(audit);
        let before = settled.ledger.pace_counts().corrections;
        let spin_up = vec![LifecycleAction::SpinUp {
            coord: lost.clone(),
        }];
        let mut found_at = None;
        for sweep in 1..=2 * round {
            let (_, _, paced, specified) = settled.step();
            assert_eq!(specified.0, spin_up, "(sweep {sweep}: the specification)");
            if paced == specified {
                found_at = found_at.or(Some(sweep));
            }
            assert_eq!(
                paced.0.is_empty(),
                found_at.is_none(),
                "(sweep {sweep}: the paced sweep gives the action from the audit's find on)"
            );
        }
        let corrections = settled.ledger.pace_counts().corrections - before;
        println!(
            "  reading [G-PACE-AUDIT]: found at sweep {found_at:?} of a round of {round}; {corrections} corrections"
        );
        assert_eq!(
            (
                gone,
                found_at.is_some_and(|sweep| sweep <= round),
                (before, corrections)
            ),
            (RevokeOutcome::Revoked, true, (0, 2)),
            "[G-PACE-AUDIT] (the head went; the audit found it within one round, at {found_at:?} of {round}; the \
             corrections before and after)"
        );
    }

    /// The wall-clock time of one call of `run`, in milliseconds. The sweep's code never reads a clock.
    #[allow(clippy::disallowed_methods)] // a timing reading (an ignored test)
    fn wall_ms(run: impl FnOnce()) -> f64 {
        let start = std::time::Instant::now();
        run();
        start.elapsed().as_secs_f64() * 1.0e3
    }

    /// The least, the mean and the most of `readings`.
    fn spread(readings: &[f64]) -> (f64, f64, f64) {
        let least = readings.iter().copied().fold(f64::MAX, f64::min);
        let most = readings.iter().copied().fold(0.0, f64::max);
        (
            least,
            readings.iter().sum::<f64>() / readings.len() as f64,
            most,
        )
    }

    /// ★ G-PACE-COST (F8-9b; ruling PH83; the step 1 plan's §3.113 item 5; its predictions written before its run): a
    /// timing reading, with no claim of its own past the equal answers. The settled world with 1 000 and with 10 000
    /// demanded realms, after a warm-up of 100 ticks, over 200 ticks with the parents' keep-alives: (P) the paced sweep
    /// with its audit, its change of the ledger and its gauges; (S) the specification with its gauges, which was the
    /// sweep before F8-9b; (D) one paced sweep in which every row comes due at one tick (one parent of all of them);
    /// (K) the keep-alives of one tick.
    /// PREDICTED (release): (P) 0.05 to 0.4 ms at 1 000 realms and 0.1 to 0.6 ms at 10 000 in the mean, (S) about 8 ms
    /// at 10 000, (D) 5 to 30 ms at 10 000.
    /// `cargo test --release -p vd-sim --lib g_pace_cost -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a timing reading: run in a release build on the owner's word"]
    fn g_pace_cost_a_sweep_at_scale() {
        let audit = RlmTuning::cloud(20).audit_paths_per_sweep;
        for parents in [100u64, 1_000] {
            let mut settled = Settled::new(parents, audit, 10_000);
            (0..100).for_each(|_| drop(settled.step()));
            let (mut paced, mut specified, mut demands) = (Vec::new(), Vec::new(), Vec::new());
            let mut decided = settled.ledger.pace_counts().decided;
            for _ in 0..200 {
                demands.push(wall_ms(|| {
                    let _ = settled.next_tick();
                }));
                let Settled { ledger, world, .. } = &mut settled;
                specified.push(wall_ms(|| {
                    let alive = |_node: NodeId| false;
                    let facts = world.facts(&alive);
                    let answer = reconcile(
                        ledger,
                        facts.dir,
                        facts.dead,
                        facts.launches,
                        facts.tuning,
                        facts.now,
                        facts.quiesced_until,
                        facts.arriving,
                    );
                    let gauges = gauge_pass(ledger, &facts);
                    assert_eq!(
                        (answer, gauges),
                        (Answer::default(), (parents * 10, parents * 10))
                    );
                }));
                paced.push(wall_ms(|| {
                    ledger.note_heads(&mut world.dir);
                    let alive = |_node: NodeId| false;
                    let facts = world.facts(&alive);
                    let answer = ledger.reconcile_paced(&facts);
                    ledger.apply_delta(&answer.1);
                    let gauges = ledger.gauges(&facts);
                    assert_eq!(
                        (answer, gauges),
                        (Answer::default(), (parents * 10, parents * 10))
                    );
                }));
            }
            decided = settled.ledger.pace_counts().decided - decided;
            // (D) No keep-alive comes but one of every planet at one tick, with no audit: the rows come due together.
            let mut at_once = Settled::new(parents, 0, 10_000);
            let _ = at_once.world.sweep(&mut at_once.ledger);
            let ttl = at_once.world.tuning.demand_ttl_ticks;
            at_once.world.now = UniverseTick(10_000 + ttl);
            (0..parents).for_each(|s| at_once.keep_alive(s));
            at_once.world.now = UniverseTick(10_000 + ttl + 1);
            let before = at_once.ledger.pace_counts().decided;
            let Settled { ledger, world, .. } = &mut at_once;
            let burst = wall_ms(|| {
                let alive = |_node: NodeId| false;
                let facts = world.facts(&alive);
                let answer = ledger.reconcile_paced(&facts);
                ledger.apply_delta(&answer.1);
                assert_eq!(answer, Answer::default());
            });
            let burst_decided = ledger.pace_counts().decided - before;
            let (p, s, k) = (spread(&paced), spread(&specified), spread(&demands));
            println!(
                "  reading [G-PACE-COST] {} realms (ms; least, mean, most of 200 ticks): (P) the paced sweep {:.4}, \
                 {:.4}, {:.4} ({:.1} paths a sweep); (S) the specification {:.4}, {:.4}, {:.4}; (D) one sweep with \
                 {burst_decided} rows due {burst:.4}; (K) the keep-alives of a tick {:.4}, {:.4}, {:.4}",
                parents * 10,
                p.0,
                p.1,
                p.2,
                decided as f64 / 200.0,
                s.0,
                s.1,
                s.2,
                k.0,
                k.1,
                k.2,
            );
            assert_eq!(
                burst_decided,
                parents * 10,
                "(each row came due at that sweep)"
            );
        }
    }
}
