//! ★ F8-13, THE LEASES THAT A REALM WAITS FOR (ruling PH83; the step 1 plan's §3.114 part (a); D-PHYS-1 (ccccccc) and
//! (dddddddd); the track's decisions under PH30, NOT A RULING). A realm asks the directory for its own key, for the
//! keys of the realms that it hosts beside its own, and for the exterior key of each built child. While it does not
//! hold one of them, the key asks at once and then once in each retry interval (`StubConfig::realm_recheck_interval`,
//! F7-9's cadence; 0 asks at each tick, as before F8-13).
//!
//! Owns: the tick of each key's next ask ([`LeaseAsks`]), the asks that are due ([`LeaseAsks::due_asks`]), which child
//! wants a lease ([`wants_lease`]) and the check that each such child is known here ([`children_are_asked_for`]). Does
//! NOT own: the leases themselves (`realm_head`), the pause (`pause`), nor the forest (`regions`), which names each
//! built child that it takes in. Nothing here reads what a child is or what kind of realm holds it (HR2, PH55).
//!
//! **Example.** The planet's shard holds the leases of 10 000 parked ships. Before F8-13 it read each ship at each tick
//! to learn that no lease was missing. Now it reads none. When a late head drops one ship's lease, that ship alone asks
//! at the next tick, and again each 0.5 s until the answer comes.
//!
//! Cost: one entry for each child that waits for its lease, none in the steady state; the pass at each tick reads the
//! due entries alone (SL9). Crash: all of it is in RAM, and a new life's forest names each child that its boot planted.

use crate::stub::realm_head::{ExteriorAuthority, exterior_keys_wanted};
use crate::stub::waiting::{Waiting, next_ask};
use crate::stub::{RealmRegions, StubConfig};
use std::collections::BTreeMap;
use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp};

/// ★ THE NEXT ASK OF EACH KEY THAT THIS REALM ASKS FOR AND DOES NOT HOLD, in the shard's local ticks. Default: every
/// key is due at once, and no child waits.
#[derive(Debug, Default)]
pub struct LeaseAsks {
    /// The realm's own key.
    own: u64,
    /// The keys of the realms that this shard hosts beside its own, asked for together.
    cohosted: u64,
    /// Each built child whose lease this realm does not hold.
    children: Waiting<RealmId>,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): what the last head of each realm of this shard left to do
    /// ([`NextAsk`]), and the earliest tick at which it asks. Empty in the steady state.
    next: BTreeMap<DirectoryKey, LeftToAsk>,
}

/// The question that a head left about one key (`None`: it is said, and the answer is on its way), and the earliest local tick of the next
/// one.
#[derive(Clone, Copy, Debug, Default)]
struct LeftToAsk {
    ask: Option<NextAsk>,
    at: u64,
}

/// ★ WHAT THE LAST HEAD OF A REALM'S KEY LEFT TO DO (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5). The next tick says it,
/// once for all heads of a tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NextAsk {
    /// The head named this shard at this fence, and it was too old to hold the realm on: the lease is renewed and read again.
    ///
    /// At the record's own fence, because the ask for a first lease refreshes a record at the first fence alone. **Example.** The
    /// planet's computer starts again under its old number. The planet's record names it at the fence 9, and nobody has renewed it
    /// for a minute. The computer renews it at the fence 9, and the next answer says that the planet is its own.
    RenewAndRead(Fence),
    /// Nobody has the realm, and it is paused here with its things: this shard asks for the lease.
    Grant,
}

impl NextAsk {
    /// The words of this question about `key`, in their order, for the shard `node`.
    pub(crate) fn words(self, key: DirectoryKey, node: NodeId) -> Vec<DirectoryOp> {
        match self {
            NextAsk::RenewAndRead(fence) => vec![
                DirectoryOp::LeaseRenew { key, fence },
                DirectoryOp::HeadRead { key },
            ],
            NextAsk::Grant => vec![first_lease(key, node)],
        }
    }
}

/// The ask of the shard `node` for a lease of `key` that nobody holds. Where the shard itself holds it at the first fence, the
/// directory takes the ask as a renewal.
pub(crate) fn first_lease(key: DirectoryKey, node: NodeId) -> DirectoryOp {
    DirectoryOp::LeaseGrant {
        key,
        owner: AuthorityRef::Shard(node),
        fence: Fence::GENESIS.next(),
    }
}

/// Whether the key whose next ask is `at` asks at the local tick `now`: only while the realm wants it, at once at first
/// and then once in each retry interval. While the realm does not want it (it holds the key, or it is paused) the next
/// ask is due at once, so a lost lease asks at the next pass.
fn asks(at: &mut u64, wanted: bool, now: u64, retry: u64) -> bool {
    let due = wanted & (*at <= now);
    *at = match (wanted, due) {
        (false, _) => 0,
        (true, true) => next_ask(now, retry),
        (true, false) => *at,
    };
    due
}

impl LeaseAsks {
    /// Whether the realm's own key asks at the local tick `now` (`wanted`: the realm does not hold it).
    pub(crate) fn own_asks(&mut self, wanted: bool, now: u64, retry: u64) -> bool {
        asks(&mut self.own, wanted, now, retry)
    }

    /// Whether the co-hosted realms' keys ask at the local tick `now` (`wanted`: this shard does not hold one of them,
    /// and its realm is not paused).
    pub(crate) fn cohosted_ask(&mut self, wanted: bool, now: u64, retry: u64) -> bool {
        asks(&mut self.cohosted, wanted, now, retry)
    }

    /// ★ The last head of `key` leaves `next` to do; `None`: nothing (F8-16c; the step 1 plan's §3.126, rule C-5). The first question goes
    /// at once, and while each answer leaves one more, they go once in each retry interval ([`LeaseAsks::take_next`]).
    pub(crate) fn asks_next(&mut self, key: DirectoryKey, next: Option<NextAsk>) {
        match next {
            Some(_) => self.next.entry(key).or_default().ask = next,
            None => {
                self.next.remove(&key);
            }
        }
    }

    /// What the local tick `now` says about each key ([`LeaseAsks::asks_next`]): each question that is due, and the next one about its
    /// key goes `retry` ticks later at the soonest.
    ///
    /// **Example.** A computer has other lease times than the directory, by a mistake in its settings, so each answer looks too old to it.
    /// It asks once in each half second. Before, each answer brought one more question three ticks later.
    pub(crate) fn take_next(&mut self, now: u64, retry: u64) -> BTreeMap<DirectoryKey, NextAsk> {
        let due = self.next.iter_mut().filter(|(_, left)| left.at <= now);
        due.filter_map(|(key, left)| {
            let ask = left.ask.take()?;
            left.at = next_ask(now, retry);
            Some((*key, ask))
        })
        .collect()
    }

    /// The child `child` waits for its lease from the local tick `now`.
    pub(crate) fn child_waits(&mut self, child: RealmId, now: u64) {
        self.children.join(child, now);
    }

    /// Whether `child` has an entry.
    pub(crate) fn is_indexed(&self, child: RealmId) -> bool {
        self.children.is_indexed(child)
    }

    /// How many children have an entry (a gate's reading).
    #[cfg(test)]
    pub(crate) fn waiting_children(&self) -> usize {
        self.children.len()
    }

    /// ★ THE CHILDREN'S ASKS THAT ARE DUE at the local tick `now`: first each child that the forest took in since the
    /// last pass gets an entry where it wants a lease; then each due entry asks and waits one retry interval more, and
    /// an entry whose child wants no lease any more leaves.
    pub(crate) fn due_asks(
        &mut self,
        config: &StubConfig,
        regions: &mut RealmRegions,
        leases: &BTreeMap<RealmId, Fence>,
        now: u64,
    ) -> Vec<DirectoryKey> {
        for child in regions.take_new_built() {
            if wants_lease(child, config, regions, leases).is_some() {
                self.child_waits(child, now);
            }
        }
        let mut asks = Vec::new();
        for child in self.children.take_due(now) {
            if let Some(key) = wants_lease(child, config, regions, leases) {
                asks.push(key);
                self.child_waits(child, next_ask(now, config.realm_recheck_interval));
            }
        }
        asks
    }
}

/// The exterior key of `child` where this realm wants its lease: `child` is a direct child of this realm with an
/// exterior key, and this realm does not hold that key. Two lookups, never a walk (SL9).
pub(crate) fn wants_lease(
    child: RealmId,
    config: &StubConfig,
    regions: &RealmRegions,
    leases: &BTreeMap<RealmId, Fence>,
) -> Option<DirectoryKey> {
    let wants = (regions.parent_of(child) == Some(config.realm)) & !leases.contains_key(&child);
    DirectoryKey::exterior_of(child).filter(|_| wants)
}

/// ★ THE CHECK OF THE HARNESS (part (a)): whether each built child that wants a lease has an entry, or is named by the
/// forest and not taken yet. It walks the built children (the form before F8-13), so the game never calls it.
#[must_use]
pub fn children_are_asked_for(
    config: &StubConfig,
    regions: &RealmRegions,
    exterior: &ExteriorAuthority,
) -> bool {
    exterior_keys_wanted(config, regions, exterior)
        .iter()
        .all(|(child, _)| exterior.1.is_indexed(*child) | regions.names_new_built(*child))
}
