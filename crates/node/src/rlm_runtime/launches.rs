//! ★ THE LAUNCHES IN FLIGHT (F8-14b; ruling PH83; the step 1 plan's §3.116 item 3 (d) to (g)): the shards that the realm
//! manager waits for.
//!
//! A launched shard is IN FLIGHT from its start's order until its realm's head names it, and again from its stop's order
//! until the word that its process ended. While one shard of a realm is in flight the kernel starts no second one, so one
//! realm never has two processes. A launch leaves the book by its registration or by its word and by nothing else; its
//! wait has a bound, and past it the realm manager tells it once.
//!
//! **Example.** The orchestrator stops the planet's computer, which needs 11 seconds to close its store, and a player
//! flies to the planet meanwhile. The planet's launch is in flight until the word comes, so the new computer starts 11
//! seconds later, on a store that nobody holds.
//!
//! The book holds the launches by their node and, for the kernel, by their path. Only the methods here change it, so the
//! two cannot differ. It does not mark a path for the next sweep: its caller does.

use std::collections::BTreeMap;

use vd_core::pose::RealmId;
use vd_core::realm_path::RealmPath;
use vd_core::{NodeId, UniverseTick};

/// The launch-set shape (RLM Step 5e): `path → { node → tick }` — the kernel's view of the launches in flight
/// ([`LaunchLedger::live`]) and the crash-recovery seed a rebuilt orchestrator feeds
/// [`RlmReconcilerRes::with_launch_seed`](super::RlmReconcilerRes::with_launch_seed) (the spawner's
/// `launch_ledger_seed()` projection). ONE name for the shape (DRY), keyed by the lineage [`RealmPath`] so it is
/// galaxy-unique + deterministic.
pub type LaunchSeed = BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>>;

/// What a launch in flight waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    /// Its start is ordered: it waits for its realm's head to name it.
    Starting,
    /// Its stop is ordered: it waits for the word that its process ended.
    Stopping,
}

/// One launch in flight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Launch {
    /// The lineage of the realm that the shard was started for.
    pub(super) path: RealmPath,
    pub(super) stage: Stage,
    /// The tick from which it waits: its order's, or the start of this life for a launch of an earlier one.
    pub(super) since: UniverseTick,
    /// An earlier life of this orchestrator started it: its registration is no boot that this life measured, and its end
    /// is no failed launch of this life.
    pub(super) seeded: bool,
    /// Its wait passed its bound, and the realm manager told it.
    pub(super) told: bool,
}

/// The EXECUTE-side launch bookkeeping (BUG-B): the launches in flight, and the streaks of the failed launches.
#[derive(Default, Debug)]
pub(super) struct LaunchLedger {
    /// Each launch in flight, by its node.
    pub(super) nodes: BTreeMap<NodeId, Launch>,
    /// The same launches by their path: the kernel's "launching" fact. Never an empty entry.
    pub(super) minted: LaunchSeed,
    /// `path → consecutive launch failures`: the exponential backoff's streak. An entry goes when the realm registers and
    /// when its row leaves the demand ledger.
    pub(super) fail_streak: BTreeMap<RealmPath, u32>,
}

impl LaunchLedger {
    /// The launches of an earlier life, as the launcher's records name them. Each one waits for its realm again, because
    /// nothing here knows yet which of them registered.
    pub(super) fn of_seed(seed: LaunchSeed) -> LaunchLedger {
        let mut launches = LaunchLedger::default();
        for (path, nodes) in seed {
            for (node, since) in nodes {
                let launch = Launch {
                    path: path.clone(),
                    stage: Stage::Starting,
                    since,
                    seeded: true,
                    told: false,
                };
                launches.enter(node, launch);
            }
        }
        launches
    }

    /// The launches in flight as the kernel's [`vd_sim::rlm::reconcile`] reads them (BUG-B).
    pub(super) fn live(&self) -> &LaunchSeed {
        &self.minted
    }

    /// `node` is in flight from now on, as `launch` states it; an older statement about it goes.
    pub(super) fn enter(&mut self, node: NodeId, launch: Launch) {
        let _ = self.leave(node);
        let there = self.minted.entry(launch.path.clone()).or_default();
        let _ = there.insert(node, launch.since);
        let _ = self.nodes.insert(node, launch);
    }

    /// `node` is in flight no more: its realm registered, or its process ended.
    pub(super) fn leave(&mut self, node: NodeId) -> Option<Launch> {
        let launch = self.nodes.remove(&node)?;
        let there = self
            .minted
            .get_mut(&launch.path)
            .expect("a launch in flight stands at its path");
        let _ = there.remove(&node);
        if there.is_empty() {
            let _ = self.minted.remove(&launch.path);
        }
        Some(launch)
    }

    /// Whether the stop of `node` is ordered and its process has not ended by a word.
    pub(super) fn stops(&self, node: NodeId) -> bool {
        self.nodes
            .get(&node)
            .is_some_and(|launch| launch.stage == Stage::Stopping)
    }

    /// The launches and the streaks at an old path of a realm of `landed`, or under it, stand at the new place from now
    /// on (F8-14a; [`RealmPath::moved`]). Two streaks that meet become the longer one. Returns each path that lost or
    /// took one. The cost is one pass over the launches in flight and the streaks, in a tick in which a realm moved.
    pub(super) fn move_realms(&mut self, landed: &BTreeMap<RealmId, RealmPath>) -> Vec<RealmPath> {
        let launches: Vec<(NodeId, RealmPath)> = self
            .nodes
            .iter()
            .filter_map(|(node, launch)| Some((*node, launch.path.moved(landed)?)))
            .collect();
        let streaks: Vec<(RealmPath, RealmPath)> = self
            .fail_streak
            .keys()
            .filter_map(|from| Some((from.clone(), from.moved(landed)?)))
            .collect();
        let mut changed = Vec::new();
        for (node, to) in launches {
            let launch = self.leave(node).expect("a launch in flight");
            changed.extend([launch.path.clone(), to.clone()]);
            self.enter(node, Launch { path: to, ..launch });
        }
        for (from, to) in streaks {
            let streak = self.fail_streak.remove(&from).expect("a streak of a path");
            let there = self.fail_streak.entry(to.clone()).or_default();
            *there = streak.max(*there);
            changed.extend([from, to]);
        }
        changed
    }

    /// One more launch of `path` failed: the length of its streak now.
    pub(super) fn fail(&mut self, path: &RealmPath) -> u32 {
        let streak = self.fail_streak.entry(path.clone()).or_default();
        *streak = streak.saturating_add(1);
        *streak
    }
}
