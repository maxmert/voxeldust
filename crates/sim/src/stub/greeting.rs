//! THE REACTIVE GREETING: how a shard nobody booked is heard.
//!
//! Owns: the greet-on-silence policy of a DEMAND-SPAWNED shard. Such a shard's `NodeId` was minted
//! at spawn, so no peer's book names it; it speaks first, and a gateway admits its words from then on. A
//! peer that has something to say to it asks the orchestrator for its address (`PeerLocate`). It greets a
//! peer only while silent, so an active realm hearing its gateway stays quiet, and a gateway that starts
//! again hears it within one interval. It greets no computer that ended.
//!
//! Does NOT own: addressing, dialling, or any transport fact. It emits one presence message through
//! the same outbox every other lane uses; that the message holds no address is the cloud-portable property
//! this lane exists to preserve. ABSENT on a static shard ⇒ the whole lane is inert.

use crate::io::{Inbound, MsgClass};
use crate::runtime::{ClockSample, EndedPeers, InboundBox, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::{NodeId, TickId};
use vd_wire::intershard::{InterShardFlow, ShardPresence};

/// RLM 5f RG-1 — the reactive-greeting policy for a DEMAND-SPAWNED shard. A shard minted at spawn has a
/// `NodeId` its peers never booked, so it says that it is there by GREETING every one of them with a
/// reliable [`ShardPresence`] (which holds no address — the cloud-portable property).
/// `peers` = the shard's full booked set (gateway + ancestor chain + orchestrator,
/// from `VD_PEERS`); it greets each ONLY while SILENT (no contact for `interval_ticks`), so an active realm
/// hearing its gateway stays quiet and a gateway that starts again hears it within one interval.
/// Present ONLY on a demand shard (the `--demand` boot inserts it, RG-2); ABSENT ⇒ [`announce_presence`]
/// no-ops ⇒ every static rig is byte-identical.
#[derive(Resource, Clone, Debug)]
pub struct PresenceAnnounce {
    /// The booked peers to greet (all of `VD_PEERS` except self), without those that ended since the boot.
    pub peers: BTreeSet<NodeId>,
    /// Greet a peer once it has had no contact (inbound OR a prior greeting) for this many local ticks.
    /// `>= 1` (0 would greet every tick — rejected by [`PresenceAnnounce::new`]).
    pub interval_ticks: u64,
    /// The local tick of the last contact with each of [`peers`](PresenceAnnounce::peers): a frame that came from it,
    /// or a greeting that went to it. It lives in memory alone, so a shard that starts again greets each peer once.
    last_contact: BTreeMap<NodeId, TickId>,
}

impl PresenceAnnounce {
    /// Build the greeting policy, failing LOUD on a zero interval (which would greet every tick — a
    /// misconfiguration, never the intent). The peer set may be empty (an inert no-op, not an error).
    ///
    /// # Errors
    /// `interval_ticks == 0`.
    pub fn new(peers: BTreeSet<NodeId>, interval_ticks: u64) -> Result<PresenceAnnounce, String> {
        if interval_ticks == 0 {
            return Err(
                "PresenceAnnounce interval_ticks must be >= 1 (0 would greet every tick)".into(),
            );
        }
        Ok(PresenceAnnounce {
            peers,
            interval_ticks,
            last_contact: BTreeMap::new(),
        })
    }

    /// How many computers this shard remembers a contact with.
    #[must_use]
    pub fn contacts(&self) -> usize {
        self.last_contact.len()
    }
}

/// RLM 5f RG-1 — is `peer` DUE a greeting this tick? `true` when the shard has had NO contact with it
/// (never, or not for `interval` ticks). A monomorphic helper so [`announce_presence`] stays a shim (HR5):
/// the two arms (never-contacted ⇒ greet; contacted ⇒ silence check) live here, covered by both a
/// first-tick greet and a within-interval skip.
fn presence_due(
    last_contact: &BTreeMap<NodeId, TickId>,
    peer: NodeId,
    now: TickId,
    interval: u64,
) -> bool {
    match last_contact.get(&peer) {
        None => true,
        Some(seen) => now.0.saturating_sub(seen.0) >= interval,
    }
}

/// RLM 5f RG-1 — the REACTIVE GREETING. A demand-spawned shard greets every booked peer it has not heard
/// from recently, so a gateway admits the words of this shard, whose spawn-minted `NodeId` no peer booked. GREET-
/// ON-SILENCE: an inbound frame from a peer OR a greeting we send it both count as contact, so an active
/// realm hearing its gateway stays quiet while an idle/warm realm greets at most once per `interval_ticks`,
/// and a gateway restart / dropped connection self-heals within one interval. UNGATED on `has_synced` /
/// `RealmAuthority` (the greeting must fire pre-sync, pre-lease — reachability precedes authority). No-ops
/// (the `else` return) when [`PresenceAnnounce`] is absent ⇒ every static rig is byte-identical.
///
/// ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (c)): a computer that ended is greeted no more, and a contact
/// is kept for the greeted ones alone. Before, the memory held each computer that ever spoke to this shard.
///
/// **Example.** The galaxy's computer ended, and the galaxy starts again on another one. A star system's shard stops to
/// greet the old one. The new one speaks to the star system first.
pub(crate) fn announce_presence(
    mut presence: Option<ResMut<PresenceAnnounce>>,
    clock: Res<ClockSample>,
    inbox: Res<InboundBox>,
    ended: Res<EndedPeers>,
    mut outbox: ResMut<OutboundBox>,
) {
    let Some(presence) = presence.as_deref_mut() else {
        return;
    };
    let now = clock.local_tick;
    let PresenceAnnounce {
        peers,
        interval_ticks,
        last_contact,
    } = presence;
    for node in &ended.0 {
        let _ = peers.remove(node);
        let _ = last_contact.remove(node);
    }
    // Any inbound frame from a peer is contact — it proves the two-way lane is live, so we need not greet.
    for msg in &inbox.0 {
        if let Inbound::Wire { from, .. } = msg
            && peers.contains(from)
        {
            last_contact.insert(*from, now);
        }
    }
    // Greet each booked peer that is silent; the greeting itself counts as contact so the cadence is
    // bounded to one per `interval_ticks` even for a peer that never replies (an idle warm realm).
    for &peer in &*peers {
        if presence_due(last_contact, peer, now, *interval_ticks) {
            outbox.push_flow(
                peer,
                MsgClass::Saga,
                &InterShardFlow::ShardPresence(ShardPresence { local_tick: now }),
            );
            last_contact.insert(peer, now);
        }
    }
}
