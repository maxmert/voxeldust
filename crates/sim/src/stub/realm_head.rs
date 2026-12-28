//! THE DIRECTORY ROUND-TRIP: which fences this shard holds, which nodes hold the realms around it,
//! and when to stop believing either.
//!
//! Owns: the realm-authority stores (primary and co-hosted), the cached parent/child head nodes,
//! the grant/renew/read requests that keep them fresh, the reply arms that write them, and the
//! PROACTIVE self-fence — a holder that has lost contact with the directory hard-stops its own
//! authority before anyone else may be given it.
//!
//! Does NOT own: the directory itself (that is `crate::directory`, and at scale another node's).
//! Nothing here decides what a lane DOES with authority — it only decides whether authority is
//! held, and every emitting lane asks before it speaks.

use super::{
    AppliedSteps, CrossingProgress, Dot, Dots, GhostColliderRegistration, GrantFlip, HandoffHolds,
    InterestHeld, OwnedTransients, PendingCrossings, PendingFlushes, PendingInputSlots,
    RealmRegions, RelayHeld, RequestInFlight, StubConfig, StubStats, aoi_recheck_cadence,
    drain_pending_crossing, drain_pending_input_slots, flip_grant, on_crossing_aborted, on_re_home,
    on_realm_interest, on_release_complete, on_saga_demote, on_saga_promote, on_transfer_envelope,
    on_transient_abandon, on_transient_crossing_grant, on_transient_discard,
    on_transient_discard_copy, on_transient_promote, on_transient_re_solicit, on_transient_release,
    on_window_relay, push_entity_removed, push_session_reply, self_fence_drop_transients,
};
use crate::io::MsgClass;
use crate::runtime::{ClockSample, LeaseClock, NodeIdentity, OutboundBox};
use crate::stub::lease_asks::{NextAsk, first_lease};
use crate::stub::pause::RealmState;
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::BTreeMap;
use vd_core::placement::PlacementLedger;
use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId, SessionId, TickId};
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, DirectoryReply};
use vd_wire::session_flow::ShardToGateway;

/// The PRIMARY realm authority this shard holds (`config.realm`'s fence; None until the directory
/// grants it — no frames are emitted unowned). The self-fence / emit-frame / promote-guard machinery
/// all key on THIS, unchanged from the single-realm model. CO-HOSTED child realms (co-hosting) carry
/// their own fences in [`CoHostedAuthority`]; the local re-home short-circuit reads the union via
/// `CrossingCtx::held_here`.
#[derive(Resource, Debug, Default)]
pub struct RealmAuthority(pub Option<Fence>);

/// The fences for the CO-HOSTED CHILD realms this shard hosts beyond its own `config.realm` (the
/// un-hosted-child cure). Populated by the same directory grant/affirm path as `RealmAuthority` but
/// for `config.cohosted_realms()` — a per-realm map so each child's head is affirmed independently.
/// Default EMPTY: a single-realm shard (`held_realms == {realm}`) never populates it, so every
/// single-realm rig is byte-identical (the map is only touched when `cohosted_realms()` is non-empty).
#[derive(Resource, Debug, Default)]
pub struct CoHostedAuthority(pub BTreeMap<RealmId, Fence>);

/// ★ THE EXTERIOR LEASES THIS REALM HOLDS FOR ITS CHILDREN (the ruler switch, slice 0; owner-approved
/// 2026-09-02). For every direct child that has an exterior key (`DirectoryKey::exterior_of`), the
/// parent leases that key: it is the directory's record that THIS realm authors that child's placement.
/// Requested until affirmed, renewed with the realm's own heartbeat, dropped the moment the directory
/// names another node — which is what a later saga does when the child moves house.
///
/// Default EMPTY: a realm with no built children never touches it, so every seeded-only rig is
/// byte-identical (the loops over it never body).
///
/// Example: System 7 boots with the hull's berth in its store. Its forest holds the hull as a direct
/// child, so it requests `Ship(hull)` at genesis, and from the reply on it renews it beside
/// `Realm(System 7)`. The hull, meanwhile, reads `Ship(hull)` to learn who its parent is.
///
/// ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): the second field holds the next ask of each key that this
/// realm asks for and does not hold ([`crate::stub::lease_asks`]); each place that takes a child's lease from the map
/// names the child there. The third field holds the berth rows as this life last wrote them
/// ([`crate::stub::exterior::BerthsWritten`]), because a child's row follows its lease (part (d)).
#[derive(Resource, Debug, Default)]
pub struct ExteriorAuthority(
    pub BTreeMap<RealmId, Fence>,
    pub(crate) crate::stub::lease_asks::LeaseAsks,
    pub(crate) crate::stub::exterior::BerthsWritten,
);

impl ExteriorAuthority {
    /// ★ Whether this realm holds `child`'s exterior lease at `fence` or a newer one (slice 2's D1, the state guards;
    /// the step 1 plan's §3.59 item 3 and §3.61). A hand-over's step at `fence` for that hull then comes late: the
    /// hull's envelope, its re-home and its demote acknowledge only. A lookup, never a walk of the children (SL9).
    ///
    /// Example: the galaxy holds the hull at fence 9 after the hull came back from System 7. A late copy of the
    /// envelope at fence 7, which first brought the hull here, is late, and the hull is not moved back.
    ///
    /// ★ F8-13 (the step 1 plan's §3.114 item 9 (h)): or this life knows that the child stands here since that fence
    /// ([`crate::stub::exterior::BerthsWritten`]), although a head with no record took the lease. Example: the directory's
    /// record of the ship is lost, System 7 asks for the ship again, and a late order to let the ship go comes in that
    /// time: System 7 keeps the ship.
    #[must_use]
    pub fn holds_at_or_past(&self, child: RealmId, fence: Fence) -> bool {
        self.0.get(&child).is_some_and(|held| *held >= fence) | self.2.held_at_or_past(child, fence)
    }

    /// ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 8): [`holds_at_or_past`](Self::holds_at_or_past), or this realm
    /// paused with `child`'s lease at `fence` or a newer one. A paused realm keeps each hull's lease in the paused set of
    /// its children (`MovingChildren::paused_fence`), out of this store, so a late step at a paused hull is late as at a
    /// held one: it releases nothing and places the hull nowhere again. One lookup in each store, never a walk (SL9).
    ///
    /// Example: System 7 paused with a ship's lease at fence 9; a late copy of a Demote at fence 8 comes when the link
    /// comes back; System 7 keeps the ship, and the ship's own head decides it after the resume.
    #[must_use]
    pub fn holds_or_paused_at_or_past(
        &self,
        driven: &crate::stub::authored::MovingChildren,
        child: RealmId,
        fence: Fence,
    ) -> bool {
        self.holds_at_or_past(child, fence)
            | driven
                .paused_fence(child)
                .is_some_and(|paused| paused >= fence)
    }
}

/// D-3 Slice 5 — the moment of the last realm-head ROUND-TRIP confirmation (the reply at which
/// the directory affirmed this shard still owns its realm), in this computer's own time (★ F8-16b, rule 8:
/// [`ClockSample::own_time`]; behind a hang, the hang's beginning, [`ClockSample::heard_since`]). The partition detector for
/// the proactive self-fence: it advances only when a `realm_recheck` reply lands, so under a partition (the
/// orchestrator unreachable, no reply) it FREEZES while the computer's time goes on — the gap is the
/// evidence the holder has lost contact. Meaningful only while `RealmAuthority` is `Some` (the
/// self-fence timer guards on that); set anew on every (re)confirmation, so a
/// re-granted realm never inherits a stale deadline.
#[derive(Resource, Debug, Default)]
pub struct RealmConfirmedAt(pub TickId);

/// The resolved live `NodeId` owning this shard's PARENT realm (`own_coord.parent()`), learned via a
/// directory HeadRead round-trip and CACHED (resolve-once, re-read on the realm-recheck cadence so a
/// parent RE-HOME is observed). `None` = root shard / pre-resolve / mid-CAS gap / walk-static (never
/// armed) ⇒ every up-lane is inert: the SL7 `ChildLive` bit and the `RealmObservation`/
/// `RealmShapeObservation` mirrors all gate on it. Overwritten on every parent-realm Head reply (the
/// mirror of [`RealmAuthority`]'s fence overwrite). NOT a map — a shard has exactly one parent.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParentRealmNode(pub Option<NodeId>);

/// The resolved live `NodeId` owning each of this shard's DIRECT CHILD realms — [`ParentRealmNode`]'s
/// downward twin, learned via the SAME directory HeadRead round-trip on the SAME cadence (HR3) and
/// written by the SAME realm-Head reply arm. This is the up-lanes' ADMISSION authority: a `ChildLive`
/// bit / `RealmObservation` / `RealmShapeObservation` is believed ONLY when its sender matches the
/// directory's record for that child — the same head the fence CAS already trusts, resolved locally.
/// The frame's sender stays the ROUTE (`ChildLiveEntry::home` — the node that spoke last is the node that
/// listens now, while the directory's record can name one that starts later); the two are DELIBERATELY
/// different jobs. Absent entry = fail closed (refuse and count; a refusal arms a lazy re-read).
/// Keys on the LOSSY `lowered()` `RealmId`, exactly like the directory and [`ParentRealmNode`] — all
/// three migrate to `path()`-keying together (DEFERRED, D-RLM-10). EMPTY at walk/static (no read is
/// ever emitted) ⇒ byte-identical.
#[derive(Resource, Default, Debug, Clone, PartialEq, Eq)]
pub struct ChildRealmNodes(pub BTreeMap<RealmId, NodeId>);

/// Until the directory has granted this shard its realm — and every provisional
/// dot its entity — keep requesting (grants are idempotent by fence; a lost
/// reply costs one tick).
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources
pub(crate) fn request_pending_grants(
    config: Res<StubConfig>,
    identity: Res<NodeIdentity>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    cohosted: Res<CoHostedAuthority>,
    // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): mutable for the next asks and the forest's new names.
    mut exterior: ResMut<ExteriorAuthority>,
    mut regions: ResMut<RealmRegions>,
    // ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a)): mutable for each silent copy's schedule of asks.
    mut dots: ResMut<Dots>,
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (b)): while the realm is paused it asks for its own lease alone.
    pause: Res<crate::stub::pause::RealmPause>,
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5 (g)): a realm asks for a lease once it can read how old one is.
    lease_clock: Res<LeaseClock>,
    // ★ F7-6: a copy whose crossing is in flight here does not ask (its hand-over decides where its thing is).
    in_flight: Res<RequestInFlight>,
    // ★ F8-7 (ruling PH77; the step 1 plan's §3.107 item 3 (a)): a copy that its hold still draws asks nothing.
    holds: Res<HandoffHolds>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let paused = pause.is_paused();
    let retry = config.realm_recheck_interval;
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): WHAT THE LAST HEADS LEFT TO DO ([`NextAsk`]). A record that was too
    // old to hold a realm on is renewed at its own fence and read again; a paused realm that nobody has asks for its lease. And
    // nothing is asked about a lease while no answer could count ([`LeaseTerms::can_count`](crate::directory::LeaseTerms::can_count)).
    let own = DirectoryKey::Realm(config.realm);
    let can_count = config.lease_terms().can_count(&clock, &lease_clock);
    let next = if can_count {
        exterior.1.take_next(clock.local_tick.0, retry)
    } else {
        std::collections::BTreeMap::new()
    };
    let own_is_said = next.contains_key(&own);
    for (key, ask) in next {
        for op in ask.words(key, identity.node_id) {
            outbox.push_flow(
                config.orchestrator,
                MsgClass::Saga,
                &InterShardFlow::Directory(op),
            );
        }
    }
    // ★ THE EXTERIOR KEYS OF MY BUILT CHILDREN (the ruler switch, slice 0): request each until it is affirmed, exactly
    // like a co-hosted child's realm key. INERT for a realm with no built children, so every seeded-only rig is
    // byte-identical. ★ F8-3: not while the realm is paused; after the resume each paused hull asks here for its lease,
    // as at a boot, until its head answers. ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): THE CHILDREN THAT
    // WAIT ASK FROM THEIR INDEX, at the retry interval; the pass reads the due entries alone, where it walked every
    // built child at each tick (D-PHYS-1 (dddddddd)). Example: 10 000 ships stand parked on the home planet with their
    // leases held; this pass reads none of them.
    if !paused {
        let ExteriorAuthority(leases, asks, _) = &mut *exterior;
        for key in asks.due_asks(&config, &mut regions, leases, clock.local_tick.0) {
            outbox.push_flow(
                config.orchestrator,
                MsgClass::Saga,
                &InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                    key,
                    owner: AuthorityRef::Shard(identity.node_id),
                    fence: Fence::GENESIS.next(),
                }),
            );
        }
    }
    // Co-hosting (the un-hosted-child cure): keep requesting the head of every co-hosted CHILD realm not
    // yet affirmed (the un-affirmed child self-grants at `GENESIS.next`, exactly like the primary realm's
    // `None` arm; a re-request of an already-held child is idempotent by fence). INERT for a single-realm
    // shard — `cohosted_realms()` is empty, so this loop never bodies (byte-identical). A BRANCHLESS shim:
    // the sole branch is the `contains_key` membership, covered by both a held and an un-held child. ★ F8-13: at the
    // retry interval, so a co-hosted realm with no answer asks once in each interval and not at each tick.
    let missing = config
        .cohosted_realms()
        .any(|realm| !cohosted.0.contains_key(&realm));
    let cohosted_ask =
        exterior
            .1
            .cohosted_ask(missing & !paused & can_count, clock.local_tick.0, retry);
    for realm in config.cohosted_realms().filter(|_| cohosted_ask) {
        if !cohosted.0.contains_key(&realm) {
            outbox.push_flow(
                config.orchestrator,
                MsgClass::Saga,
                &InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Realm(realm),
                    owner: AuthorityRef::Shard(identity.node_id),
                    fence: Fence::GENESIS.next(),
                }),
            );
        }
    }
    // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a); D-PHYS-1 (ccccccc)): the realm's own key asks at once
    // and then once in each retry interval, at a boot, in a pause and after a release; before it asked at each tick.
    // Example: the launcher gave System 7 to the spare while the old computer was cut off; after the heal the old
    // computer asks for System 7's lease twice in a second, not at each step of its clock.
    let own_asks =
        exterior
            .1
            .own_asks(authority.0.is_none() & can_count, clock.local_tick.0, retry);
    match authority.0 {
        None => {
            if own_asks & !own_is_said {
                // ★ F8-16c (rule C-5): A PAUSED REALM RENEWS NOTHING, AND IT ASKS BY A READ. It hears nobody, so nothing of it may
                // keep its lease alive, and no answer that waits on a broken way speaks of a renewal in the pause. The ask for a
                // first lease renews a record at the first fence. A realm that never held its lease, and one that another computer
                // took, ask for the lease as before.
                //
                // **Example.** The cable of the planet's computer is out, and the planet pauses. Behind the heal its questions come
                // one by one, and each answer speaks of the last renewal before the cut. Before, each question renewed the planet
                // that had never moved, also where another computer was to get it.
                let is_kept = pause.state() == RealmState::Paused;
                let op = if is_kept {
                    DirectoryOp::HeadRead { key: own }
                } else {
                    first_lease(own, identity.node_id)
                };
                outbox.push_flow(
                    config.orchestrator,
                    MsgClass::Saga,
                    &InterShardFlow::Directory(op),
                );
            }
            // ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at each recheck, each paused thing of a
            // released realm whose answer has not come asks again (the list is empty in the steady state).
            if crate::directory::due_this_tick(config.realm_recheck_interval, clock.local_tick.0) {
                let reads = crate::stub::pause::release_reads(&pause);
                stats.release_heads_asked += reads.len() as u64;
                for op in reads {
                    outbox.push_flow(
                        config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
            }
        }
        Some(realm_fence) => {
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): THE BEAT SAYS ITS RENEWALS FIRST, and then it reads the
            // realm's head, so the answer speaks of the renewal of this beat. Before, it spoke of the last beat's, half a second
            // older.
            // D-3 lease-renewal heartbeat: keep the Realm + every granted, non-departing Entity lease
            // alive on the holder's own LOCAL cadence (the orchestrator's reaper revokes a lapsed lease).
            // INERT when `lease_renew_interval_ticks == 0` (pre-D-3 default). A departing dot is excluded
            // (its lease is about to be revoked by the logout `LeaseRevoke`, not renewed).
            if crate::directory::due_this_tick(
                config.lease_renew_interval_ticks,
                clock.local_tick.0,
            ) {
                // The primary realm + every CO-HOSTED child realm this shard actually holds + every
                // granted non-departing Entity. The co-host chain is EMPTY for a single-realm shard
                // (`cohosted.0` is never populated), so the renewal set is byte-identical there.
                // ★ F8-13, ONE PASS AT THE BEAT (ruling PH83; the step 1 plan's §3.114 part (c); D-PHYS-1 (uuuuuuu)):
                // the read of each copy for its renewal also answers F7-6's question (A SILENT COPY ASKS FOR ITS
                // SESSION'S HEAD) and F8-7's (A PICTURE COPY ASKS FOR ITS THING'S HEAD), so the beat passes over the
                // book once and not three times. The asks leave after the renewals, in the order of before. A paused
                // realm holds no lease here, so it asks nothing. Examples: the gateway of a player on the planet dies;
                // the player's copy asks here, and the head with no record ends it as a log-out ends it. A player
                // stands still in System 7, 3 m from the planet's seam; the planet's copy of the player asks once in
                // each 5 s.
                let Dots(book, indexes) = &mut *dots;
                let view = crate::stub::beat::BeatView {
                    in_flight: &in_flight,
                    holds: &holds,
                    tombs: &indexes.tombs,
                    config: &config,
                    now: clock.local_tick,
                };
                let mut asks = crate::stub::beat::BeatAsks::default();
                let renewals = std::iter::once((DirectoryKey::Realm(config.realm), realm_fence))
                    .chain(
                        cohosted
                            .0
                            .iter()
                            .map(|(realm, fence)| (DirectoryKey::Realm(*realm), *fence)),
                    )
                    // ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 3 (d)): not a ghost of a holder at a newer
                    // fence, whose lease the directory gave to another holder.
                    .chain(book.iter_mut().filter_map(|(session, dot)| {
                        crate::stub::beat::read_copy(*session, dot, &view, &mut asks)
                    }))
                    // The exterior leases of my built children ride the same heartbeat: a lapsed
                    // exterior would let the reaper forget who authors the hull's placement.
                    .chain(exterior.0.iter().filter_map(|(child, fence)| {
                        DirectoryKey::exterior_of(*child).map(|key| (key, *fence))
                    }));
                outbox.push_renewals(renewals, config.orchestrator);
                for op in asks.into_ops(&mut stats) {
                    outbox.push_flow(
                        config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
            }
            // Periodically re-read the realm head: the reply reveals a lost lease so
            // the shard self-fences (the loss-reaction is otherwise unreachable). It is ALSO the
            // round-trip that re-arms `RealmConfirmedAt` for the proactive self-fence (D-3 Slice 5).
            if crate::directory::due_this_tick(config.realm_recheck_interval, clock.local_tick.0) {
                let op = DirectoryOp::HeadRead {
                    key: DirectoryKey::Realm(config.realm),
                };
                // ★ F8-3 (§3.92 item 3 (d)): and each copy that a pause stopped asks again for its own key's head (the
                // list is empty in the steady state).
                for op in std::iter::once(op).chain(crate::stub::pause::paused_copy_reads(&pause)) {
                    outbox.push_flow(
                        config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
            }
        }
    }
    // Per-dot grant/revoke requests (login LeaseGrant, adopt HeadRead, logout LeaseRevoke). The
    // 1c.8 SOURCE granted-key poll is GONE (1d.5b.2): the saga-pushed `Demote` (on_saga_demote) is
    // now the SOLE source-demote driver — the source no longer polls the directory to DISCOVER a
    // foreign takeover. ★ F8-3: not while the realm is paused (a login, an adopt and a log-out wait for the resume).
    // ★ F7-9, PART (a) (ruling PH75; the step 1 plan's §3.105 item 3 (a)): THE COPIES THAT WAIT ASK FROM THEIR INDEX, at
    // the retry interval (`StubConfig::realm_recheck_interval`; 0 asks at each tick, as before); the pass visits the due
    // entries alone, where it passed over the whole book at each tick (D-PHYS-1 (vvvvv)). A copy that waits no more, or that
    // left the book, leaves the index here. PART (b): each tombstone whose life is over leaves the book. Neither runs while
    // the realm is paused (the entries stay due; item 8a (ix)). Example: 500 players log in during a 2 s cut of the link to
    // the orchestrator, at a retry interval of 10 ticks; the shard sends 5 000 asks in place of 50 000.
    // ★ WHO LEAVES GIVES THEIR RECORD BACK, ALSO IN A REALM THAT ANOTHER COMPUTER TOOK (F8-16c, rule B-16; ruling PH83; the
    // step 1 plan's §3.125; D-PHYS-1 (eeeeeeeeeeeeee)): such a realm stays paused here for good, and the record is the player's
    // own; the revoke names its fence. Who stays asks nothing there: this shard has no realm to put them into. A pause that can
    // still end holds every ask, as before. Example: the spare computer took System 7 over while the old one was cut off, and a
    // player whose picture stands still closes the window; the old computer gives the player's record back.
    let now = clock.local_tick.0;
    if !paused | pause.is_released() {
        let Dots(book, indexes) = &mut *dots;
        for session in indexes.waiting.take_due(now) {
            let Some((op, leaves)) = book.get(&session).and_then(|dot| {
                pending_grant_op(dot, identity.node_id).map(|op| (op, dot.departing))
            }) else {
                continue;
            };
            if !paused | leaves {
                outbox.push_flow(
                    config.orchestrator,
                    MsgClass::Saga,
                    &InterShardFlow::Directory(op),
                );
            }
            indexes.waiting.join(
                session,
                crate::stub::waiting::next_ask(now, config.realm_recheck_interval),
            );
        }
    }
    if !paused {
        crate::stub::waiting::end_tombstones(
            &mut dots,
            now,
            config.rows_life_ticks,
            &in_flight,
            &mut stats,
        );
    }
}

/// The per-dot directory op `request_pending_grants` should (re)issue, as a monomorphic 3-way so
/// the system loop stays a branchless shim (HR5):
/// - adopting + !granted → `HeadRead{Entity}` (1c.8): ADOPT the record the transfer CAS moved
///   here; a `LeaseGrant` at `GENESIS.next` would be Refused (the record is past genesis).
/// - !adopting + !granted → `LeaseGrant{Entity}` at `GENESIS.next` (the login fresh-mint path).
/// - departing → `LeaseRevoke{Entity}` at the RECORDED fence (FENCE-1/5/8; a literal would be
///   Refused once a transfer advanced the fence, stranding the logout). ★ A login that ended before its grant asks for its grant
///   again until it has heard that fence (F8-16c, rule B-16).
/// - otherwise (granted, non-departing) → `None`. The 1c.8 source granted-key poll branch is GONE
///   (1d.5b.2): the source self-fence is driven by the saga-pushed `Demote`, not a directory poll.
#[must_use]
fn pending_grant_op(dot: &Dot, node: NodeId) -> Option<DirectoryOp> {
    let key = DirectoryKey::Entity(dot.entity);
    if dot.gives_its_record_back() {
        Some(DirectoryOp::LeaseRevoke {
            key,
            fence: dot.entity_fence,
        })
    } else if dot.granted {
        None
    } else if dot.adopting {
        Some(DirectoryOp::HeadRead { key })
    } else {
        Some(DirectoryOp::LeaseGrant {
            key,
            owner: AuthorityRef::Shard(node),
            fence: Fence::GENESIS.next(),
        })
    }
}

/// D-3 Slice 5 — the PROACTIVE self-fence (fence rule 4, the partition cure). When this shard HOLDS its
/// realm but has had no round-trip confirmation (`RealmConfirmedAt`) within `self_fence_grace_ticks` of
/// its own time — i.e. it is partitioned from the orchestrator, so the reactive `realm_recheck`
/// reply never arrives, ★ or it hung for so long (F8-16b, rule 8) — it HARD-STOPS its own authority BEFORE the
/// orchestrator's reassign horizon
/// opens (`should_reap` reaps only past `lease_expires + max_self_fence_grace`; the split-brain-safe
/// ordering `lease_ttl < grace` with `THETA_MAX*grace < lease_ttl + max` is enforced orchestrator-side by
/// `DirectoryTuning::validate`). The schedule runs
/// this before the egress systems, so a holder that self-fences this tick drops its held transients and
/// emits NO frames — two owners can never both reach clients. The reactive `realm_recheck` reply path
/// (a reply showing a takeover) remains the prompt cure while the link is ALIVE; this is the only path
/// that fires when it is NOT. [`ClockSample::own_time`] is the partition-surviving clock (it goes on by each period
/// of this computer regardless of `ClockSync`), so the measurement holds even with the universe clock frozen.
///
/// ★ F8-3, THE LAPSE PAUSES (ruling PH62; the step 1 plan's §3.92 item 3 (a)): the holder drops its authority as before,
/// and it KEEPS its things — each owned copy paused, each leased child in the paused set, each loose thing in its book
/// (`stub::pause`). Before F8-3 it dropped its loose things here (a counted loss, N8). Example: the orchestrator stops for
/// 3 s; System 7 pauses, and the crate that floats in System 7 is still there when the orchestrator comes back.
///
/// ★ BEHIND A HANG THE NEXT TICK RENEWS THE LEASE AND READS IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (f); a reader's
/// finding): the line was not cut, the computer stood, so its own words get through, and the first answer speaks of a renewal of now.
/// A realm whose line is cut asks by a read alone. **Example.** The planet's computer writes a big file for four seconds, and three
/// ticks behind its first one the planet lives again. Before, the first answer spoke of the renewal before the file, and it took six.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources
pub(crate) fn self_fence_lapsed_realm(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    confirmed: Res<RealmConfirmedAt>,
    mut authority: ResMut<RealmAuthority>,
    mut pause: ResMut<crate::stub::pause::RealmPause>,
    mut dots: ResMut<Dots>,
    mut driven: ResMut<crate::stub::authored::MovingChildren>,
    mut exterior: ResMut<ExteriorAuthority>,
    mut cohosted: ResMut<CoHostedAuthority>,
    mut stats: ResMut<StubStats>,
) {
    // The split-brain-critical predicate is the ONE shared `lease_self_fence_due` (DRY across every
    // authority holder — the shard's Realm here, the gateway's Session in connection-plane — so the
    // fence-rule-4 timing can never drift between them). `held` = this shard holds its realm.
    if crate::directory::lease_self_fence_due(
        authority.0.is_some(),
        config.self_fence_grace_ticks,
        config.realm_recheck_interval,
        clock.own_time(),
        confirmed.0,
    ) {
        stats.realm_self_fenced_lapsed += 1;
        if let Some(fence) = authority.0.filter(|_| clock.passed > 1) {
            let left = Some(NextAsk::RenewAndRead(fence));
            exterior
                .1
                .asks_next(DirectoryKey::Realm(config.realm), left);
        }
        crate::stub::pause::pause_realm(
            clock.local_tick,
            &mut authority,
            &mut pause,
            crate::stub::pause::PauseSide {
                dots: &mut dots.0,
                driven: &mut driven,
                exterior: &mut exterior,
                cohosted: &mut cohosted,
            },
            &mut stats,
        );
    }
}

/// Apply a realm-head affirm to the right authority store — the PRIMARY realm (`config.realm` ↦
/// `RealmAuthority`, the single-realm machinery) OR a CO-HOSTED CHILD realm (`CoHostedAuthority`, the
/// additive co-host store). Monomorphic so every branch is covered ONCE (HR5). `record` is the head at
/// the moment of the read (`None` = the record was revoked):
/// - PRIMARY realm, OURS  → hold `RealmAuthority` at the recorded fence + re-arm the self-fence clock;
///   ★ F8-3: a paused realm RESUMES (the mark goes; its loose things count their gap from now).
/// - PRIMARY realm, FOREIGN/None → ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (c)): a realm that holds
///   its lease PAUSES first and keeps its things; then a head that names another holder RELEASES its loose
///   things (D-7's declared loss, now only where another holder took the realm), and no record leaves it
///   paused (its grant at the next tick makes the record again). A realm that never held its lease (a boot)
///   keeps the answer of before F8-3: no authority, its transients dropped.
/// - CO-HOSTED realm, OURS → hold this child's `CoHostedAuthority` fence (independent of the primary).
/// - CO-HOSTED realm, FOREIGN/None → drop this child's entry (the shard no longer co-hosts it). The
///   transient loss path is PRIMARY-only (transients are anchored to `RealmAuthority`, never a child).
///
/// Example: System 7's computer is cut off for 10 s, and the launcher gives System 7 to the spare. When the link comes
/// back, System 7's head names the spare: the cut-off computer pauses (it held the lease), drops its crates, and keeps
/// its players paused until their own heads name the spare's copies.
///
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): OURS, AND TOO OLD to hold the realm on
/// ([`LeaseTerms::confirmed_at`](crate::directory::LeaseTerms::confirmed_at)) → the head changes nothing, and the next tick renews
/// the realm at the record's fence and reads it again. An own head never takes the confirmation back behind one that is newer.
/// NOBODY'S, and this shard's realm is paused with its things → the next tick asks for the lease (each other ask of a paused realm
/// is a read).
#[allow(clippy::too_many_arguments)]
fn affirm_realm_head(
    realm: RealmId,
    record: Option<&vd_wire::seams::directory::OwnerRecord>,
    identity: &NodeIdentity,
    config: &StubConfig,
    clock: &ClockSample,
    leases: &LeaseClock,
    authority: &mut RealmAuthority,
    confirmed: &mut RealmConfirmedAt,
    pause: &mut crate::stub::pause::RealmPause,
    side: crate::stub::pause::PauseSide<'_>,
    owned_transients: &mut OwnedTransients,
    stats: &mut StubStats,
) {
    let own = record.filter(|r| r.authority == AuthorityRef::Shard(identity.node_id));
    let at = own.and_then(|r| config.lease_terms().confirmed_at(r, clock, leases));
    let too_old = own.filter(|_| at.is_none());
    let is_kept = authority.0.is_some() | (pause.state() == RealmState::Paused);
    let is_free = record.is_none() & (realm == config.realm) & is_kept;
    let next = too_old
        .map(|r| NextAsk::RenewAndRead(r.fence))
        .or(is_free.then_some(NextAsk::Grant));
    side.exterior.1.asks_next(DirectoryKey::Realm(realm), next);
    if too_old.is_some() {
        stats.realm_heads_too_old += 1;
        return;
    }
    if realm == config.realm {
        // The PRIMARY realm — the single-realm authority path.
        if let Some(at) = at {
            if authority.0.is_none() {
                tracing::debug!(realm = %config.realm, fence = ?record.map(|r| r.fence), "REALM LEASE AFFIRMED");
            }
            authority.0 = record.map(|r| r.fence);
            // D-3 Slice 5: a round-trip that AFFIRMS ownership re-arms the self-fence deadline — the
            // holder has just heard from the directory, so it is provably not partitioned now. ★ F8-16b, rule 8: behind a
            // hang the answer is as old as the hang. ★ F8-16c, rule C-5: and as old as the renewal of which it speaks.
            confirmed.0 = confirmed.0.max(at);
            // ★ F8-3 (§3.92 item 8): the picture waits for the paused copies' own answers, at most one cadence.
            crate::stub::pause::resume_realm(
                clock.universe_tick,
                clock.local_tick,
                aoi_recheck_cadence(config),
                pause,
                stats,
            );
        } else {
            // Taken over (P2 transfer / reassignment) or revoked (record None): the authority goes at once (fence
            // rule 4), so a stale old owner cannot affect clients. ★ F8-3: a holder pauses and keeps its things.
            crate::stub::pause::pause_realm(clock.local_tick, authority, pause, side, stats);
            match (pause.is_paused(), record.is_some()) {
                (true, true) => crate::stub::pause::release_realm(pause, owned_transients, stats),
                (true, false) => {}
                (false, _) => {
                    tracing::warn!("realm lease not held by this shard — no authority (a boot)");
                    // D-7: a boot's transients rode no lease of this shard — a counted LOSS (the declared-loss
                    // path, as before F8-3).
                    self_fence_drop_transients(owned_transients, stats);
                }
            }
        }
    } else if at.is_some() {
        // A CO-HOSTED CHILD realm we still hold: refresh its own fence (independent of the primary).
        side.cohosted
            .0
            .insert(realm, record.map_or(Fence::GENESIS, |r| r.fence));
    } else {
        // A CO-HOSTED CHILD realm taken over or revoked: drop the co-host entry (no transient loss — a
        // child realm never anchors this shard's transients; those ride `RealmAuthority`).
        side.cohosted.0.remove(&realm);
    }
}

/// VU AoI S2a-2b — cache the node owning this shard's PARENT realm from a realm Head reply, IFF the replied
/// realm is THIS shard's parent (`own_coord.parent().lowered()`). Monomorphic (all branching HERE, HR5): the
/// parent-match yes/no + the Shard / non-Shard / None record resolve. OVERWRITE (not merge) so a re-home's new
/// owner replaces the old and a revoked/absent record clears to `None` (skip, never emit to a dead node). A
/// no-op for any non-parent realm ⇒ purely additive to `affirm_realm_head` (byte-identical). NOTE: keys on the
/// LOSSY `lowered()` `RealmId`, exactly like the directory itself does today — both must migrate to
/// `path()`-keying together (DEFERRED); a boot `debug_assert` in `register_stub_shard` arms the alias case.
/// ★ A PARENT THAT CHANGED TAKES ITS STAGED FRAMES WITH IT (2026-09-06). After a restart the
/// directory names a parent shard that died with its pod; this realm stages its upward frames toward
/// that node, and the node's book asks the orchestrator where it is, on a growing backoff, with no
/// answer to give. When the parent's head names a NEW node, the frames toward the old one are for
/// nobody: they are forgotten here, the same way the gateway forgets a vanished client's. Example:
/// the star system re-spawned after a pod restart holds the dead galaxy as its parent until the new
/// galaxy takes its lease; at that moment its stale placements toward the corpse are dropped. No new
/// data crosses anywhere (SL6): the head reply the realm already polls is the whole signal.
pub(crate) fn forget_old_parent(
    before: Option<NodeId>,
    now: Option<NodeId>,
    outbox: &mut OutboundBox,
) {
    if let Some(old) = before
        && before != now
    {
        outbox.forget_peer(old);
    }
}

pub(crate) fn update_parent_node(
    realm: RealmId,
    record: Option<&vd_wire::seams::directory::OwnerRecord>,
    config: &StubConfig,
    parent_node: &mut ParentRealmNode,
) {
    // A realm with an EXTERIOR key learns its parent from that key alone (`resolve_exterior_head`);
    // a realm-head reply for its lineage parent must not fight it. Bitwise `&`: both sides pure.
    let from_lineage = DirectoryKey::exterior_of(config.realm).is_none();
    if from_lineage & (Some(realm) == config.own_coord.parent().map(|p| p.lowered())) {
        parent_node.0 = match record.map(|r| r.authority) {
            Some(AuthorityRef::Shard(n)) => Some(n),
            _ => None,
        };
        tracing::debug!(
            parent = %realm,
            node = ?parent_node.0,
            realm = %config.realm,
            "PARENT RESOLVED: the up-observation relay target",
        );
    }
}

/// The exterior keys this realm should be leasing but is not yet: every direct child that has one and
/// is absent from [`ExteriorAuthority`]. Monomorphic; a realm with no built children yields nothing.
///
/// ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): THE SPECIFICATION of the children that ask. It walks the
/// built children, so no pass at a tick calls it: the harness's check and the tests do.
pub(crate) fn exterior_keys_wanted(
    config: &StubConfig,
    regions: &RealmRegions,
    exterior: &ExteriorAuthority,
) -> Vec<(RealmId, DirectoryKey)> {
    // Only the BUILT children can want a lease, and the roster keeps them as a short list (SL9: the
    // galaxy has 233 220 children and one hull; asking each child whether it is a hull, every tick,
    // was measured at a fifth of its tick).
    regions
        .built_children()
        .iter()
        .filter_map(|child| {
            crate::stub::lease_asks::wants_lease(*child, config, regions, &exterior.0)
                .map(|key| (*child, key))
        })
        .collect()
}

/// The directory key this realm reads to learn its PARENT's node: its own exterior key when it has
/// one (whoever authors my placement is my parent), else its lineage parent's realm key. `None` at
/// the root.
pub(crate) fn parent_head_key(config: &StubConfig) -> Option<DirectoryKey> {
    DirectoryKey::exterior_of(config.realm).or_else(|| {
        config
            .own_coord
            .parent()
            .map(|p| DirectoryKey::Realm(p.lowered()))
    })
}

/// ★ A `Ship` HEAD REPLY — the exterior key's two readers, one arm (the ruler switch, slice 0):
/// - **the child:** if the key is MY exterior, its authority is my parent's node — overwrite
///   `ParentRealmNode` (a re-home's new author replaces the old; an absent or non-shard record clears
///   it, so nothing is ever sent to a node the directory no longer names);
/// - **the parent:** if the key names one of my DIRECT CHILDREN, affirm the lease when the directory
///   names ME, else drop it (the child is somebody else's now, or nobody's yet).
///
/// ★ F8-13 (the step 1 plan's §3.114 item 9 (h); D-PHYS-1 (wwwwwwww)): A LATE HEAD OF ANOTHER NODE TAKES NOTHING. A key's
/// fences only grow (F7-3), so a head whose fence is not newer than the lease that this realm holds is older than that
/// lease. Before, it took the lease for a moment, and a hull that came in in the same tick got no berth row.
///
/// **Example.** A ship flies from the galaxy into System 7 and takes fence 9. An old answer that names the galaxy at
/// fence 8 comes a moment later: System 7 still holds the ship at fence 9.
///
/// Monomorphic: all branching here (HR5). A `Ship` head for a realm that is neither is ignored.
pub(crate) fn resolve_exterior_head(
    entity: vd_core::EntityId,
    record: Option<&vd_wire::seams::directory::OwnerRecord>,
    self_node: NodeId,
    config: &StubConfig,
    regions: &RealmRegions,
    parent_node: &mut ParentRealmNode,
    exterior: &mut ExteriorAuthority,
) {
    let key = DirectoryKey::Ship(entity);
    let child = RealmId::Ship(entity);
    if DirectoryKey::exterior_of(config.realm) == Some(key) {
        parent_node.0 = match record.map(|r| r.authority) {
            Some(AuthorityRef::Shard(n)) => Some(n),
            _ => None,
        };
        tracing::debug!(
            node = ?parent_node.0,
            realm = %config.realm,
            "PARENT RESOLVED from my exterior key: whoever authors my placement",
        );
        return;
    }
    if regions.parent_of(child) == Some(config.realm) {
        let held = exterior.0.get(&child).copied();
        match record {
            Some(r) if r.authority == AuthorityRef::Shard(self_node) => {
                // ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 8): a head that names this shard never lowers a
                // held lease (a key's fences only grow, F7-3). Else a late head of this shard at an older fence, then a
                // late head of another node, would let the stale holder's rule release a hull that the directory names
                // here.
                exterior
                    .0
                    .insert(child, held.unwrap_or(r.fence).max(r.fence));
            }
            // ★ F8-13: a head of another node that is not newer than the held lease is late.
            Some(r) if held.is_some_and(|held| r.fence <= held) => {}
            _ => {
                exterior.0.remove(&child);
            }
        }
        tracing::debug!(
            child = %child,
            held = exterior.0.contains_key(&child),
            realm = %config.realm,
            "EXTERIOR LEASE: do I author this child's placement",
        );
    }
}

/// Lane cure (findings 0/43, up half) — [`update_parent_node`]'s DOWNWARD twin: cache the node owning one
/// of this shard's DIRECT CHILD realms from a realm Head reply, IFF the replied realm is on this shard's
/// own roster. Monomorphic (all branching HERE, HR5): the roster-membership yes/no + the Shard /
/// non-Shard / None record resolve. `Some(Shard)` inserts (OVERWRITE — a re-home's new owner replaces the
/// old); anything else REMOVES (a revoked/absent record fails the up-lanes closed — refuse, never believe
/// a node the directory no longer names). This is the ADMISSION side only; the frame's sender stays
/// the ROUTE (`ChildLiveEntry::home` — see [`ChildRealmNodes`]). A no-op for any non-child realm ⇒ purely
/// additive to `affirm_realm_head`/`update_parent_node` (byte-identical). Keys on the LOSSY `lowered()`
/// `RealmId`, exactly like the directory itself (D-RLM-10).
pub(crate) fn update_child_node(
    realm: RealmId,
    record: Option<&vd_wire::seams::directory::OwnerRecord>,
    config: &StubConfig,
    regions: &RealmRegions,
    child_nodes: &mut ChildRealmNodes,
) {
    // A LOOKUP, never a scan of the children (SL9, measured 2026-09-04 on the galaxy).
    if regions.parent_of(realm) == Some(config.realm) {
        match record.map(|r| r.authority) {
            Some(AuthorityRef::Shard(n)) => {
                child_nodes.0.insert(realm, n);
            }
            _ => {
                child_nodes.0.remove(&realm);
            }
        }
        tracing::debug!(
            child = %realm,
            node = ?child_nodes.0.get(&realm),
            realm = %config.realm,
            "CHILD RESOLVED: the up-lanes' admission authority",
        );
    }
}

/// Handle a directory reply: realm-lease and entity-grant confirmations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_directory_reply(
    bytes: &[u8],
    // The frame's sender — the attestation input for every peer-to-peer arm on this carrier (the
    // Q2 relay), passed through exactly like the Control arm's (stub dispatch, findings 0/43).
    from: NodeId,
    identity: &NodeIdentity,
    config: &mut StubConfig,
    clock: &ClockSample,
    // ★ F8-16c (the step 1 plan's §3.126, rule C-5): the age of the realm's lease is read on it.
    leases: &LeaseClock,
    regions: &mut RealmRegions,
    placements: &PlacementLedger,
    authority: &mut RealmAuthority,
    confirmed: &mut RealmConfirmedAt,
    cohosted: &mut CoHostedAuthority,
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92): the realm's pause and the copies that it stopped.
    pause: &mut crate::stub::pause::RealmPause,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    pending: &mut PendingCrossings,
    pending_slots: &mut PendingInputSlots,
    registration: &mut GhostColliderRegistration,
    owned_transients: &mut OwnedTransients,
    in_flight: &mut RequestInFlight,
    progress: &mut CrossingProgress,
    pending_flushes: &mut PendingFlushes,
    // ★ Slice 2's part 2d — the steps that place a thing and wait for their head (`stub::placing`).
    placing: &mut crate::stub::placing::PlacingSteps,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
    parent_node: &mut ParentRealmNode,
    // Lane cure (findings 0/43, up half) — the directory-derived ADMISSION map for this shard's direct
    // children, written by the same realm-Head arm that writes `parent_node`.
    child_nodes: &mut ChildRealmNodes,
    // The ruler switch, slice 0 — the exterior leases this realm holds for its built children.
    exterior: &mut ExteriorAuthority,
    // The ruler switch, slice 2 — the driven set, the liveness table and the store the exterior arms
    // write (a flush freezes a child; an adoption seeds one and writes its berth; a release drops it).
    driven: &mut crate::stub::authored::MovingChildren,
    child_liveness: &mut crate::stub::aoi::ChildLiveness,
    store: &mut crate::stub::exterior::RealmStore,
    // ★ F1b (the step 1 plan's §3.43 (c)): set when a `Ship` head staged a berth row's re-stamp, ★ or (F8-13, §3.114
    // item 9 (i)) a release staged a row's delete; the drain's caller commits the staged rows once after its loop
    // (`exterior::commit_staged_berths`).
    berths_staged: &mut bool,
    // The ruler switch, slice 3 — the lineage stores on both sides of a statement.
    mut lineage: crate::stub::lineage::LineageSide<'_>,
    // The per-child tables a release must clear (the hull's rows in each).
    tables: crate::stub::exterior::ChildTables<'_>,
    // Slice C1 — the Q2 relay holder the `WindowRelay` receive writes (held sealed, unopened).
    relay_held: &mut RelayHeld,
    // Look horizon slice 4 — the interest byte's holder the `RealmInterest` receive writes.
    interest_held: &mut InterestHeld,
    holds: &mut HandoffHolds,
    // B140 — what this realm tells its bodied children, and what its own parent told it.
    told: crate::stub::told::ToldSide<'_>,
) {
    // Decode the Saga-class envelope once and dispatch by arm. The orchestrator wraps a directory
    // answer in DirectoryReply; the 1d.1 transfer machinery adds the SOURCE's FlushSource request
    // and the DEST's Transfer (StubCrossing) envelope. D-7 adds the DEST's `TransientBatch` adopt
    // (inside `on_transfer_envelope`) + the orchestrator's `TransientDrop`. Other arms
    // (Ghost/Directory/Saga/SagaAck/TransferAck) never target a stub inbound and are ignored.
    let reply = match postcard::from_bytes::<InterShardFlow>(bytes) {
        Ok(InterShardFlow::DirectoryReply(reply)) => reply,
        // ★TOMBSTONE (window lane Slice C2, minor 19): `ChildSceneSet` — the parent's down-reflect
        // of scenery — has NO arm here any more. It was the one message that could tell a realm
        // about itself, and it needed the SL1 self-placement filter to keep from doing so; both
        // retire together by the owner's Q3 amendment (2026-08-16, window_lane.md §5 RULINGS).
        // A received frame falls to the closed fall-through below and counts `undecodable` on
        // this, its real carrier.
        //
        // THE Q2 RELAY RECEIVE (window lane Slice C1, mesh minor 17; owner-approved 2026-08-16 —
        // owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a live direct
        // child's sealed self-authored statements, held UNOPENED for the per-tick forwarder.
        // Rides the reliable peer-to-peer carrier the down-reflect used to share, with the same
        // mis-route + attestation admission.
        Ok(InterShardFlow::WindowRelay(wr)) => {
            on_window_relay(wr, from, config, clock, child_nodes, relay_held, stats);
            return;
        }
        // THE INTEREST BYTE (look horizon slice 4, mesh minor 21; Q1 APPROVED, owner-approved
        // 2026-08-17 — look_horizon.md §2 ASK B): the parent's one-byte "somebody may look
        // inside you", on the same reliable peer carrier the relay rides, admitted fail-closed
        // against the resolved PARENT head.
        // ★ B140 — my parent tells me what I am and how I move (my charter), attested against the directory.
        Ok(InterShardFlow::PlacementTold(pt)) => {
            crate::stub::told::on_placement_told(
                pt,
                from,
                config,
                parent_node,
                told.world,
                told.held,
                told.row,
                stats,
            );
            return;
        }
        // The ruler switch, slice 3 — my parent tells me where I now stand in the tree.
        Ok(InterShardFlow::LineageStated(ls)) => {
            let coord_before = config.own_coord.clone();
            crate::stub::lineage::on_lineage_stated(
                ls,
                from,
                clock.local_tick,
                config,
                regions,
                parent_node,
                &mut lineage,
                stats,
                outbox,
            );
            // ★ F8-14a (the step 1 plan's §3.115 item 3 (f)): a new ancestry goes on to the children.
            crate::stub::lineage::tell_leased_children(
                &coord_before,
                &exterior.0,
                &child_nodes.0,
                config,
                authority.0,
                (clock.universe_tick, clock.local_tick),
                lineage.owed,
                stats,
                outbox,
            );
            return;
        }
        Ok(InterShardFlow::RealmInterest(ri)) => {
            on_realm_interest(
                ri,
                from,
                config,
                clock,
                parent_node,
                interest_held,
                stats,
                outbox,
            );
            return;
        }
        // SOURCE: ship the held subject's pose (1d.1). ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (b)): a paused
        // realm answers no flush; the hand-over waits, re-drives or ends by its own rules.
        Ok(InterShardFlow::FlushSource(_)) if pause.is_paused() => {
            stats.flushes_paused += 1;
            return;
        }
        Ok(InterShardFlow::FlushSource(flush)) => {
            // ★ It ships right after this tick's steps (S1.9 part 1; `saga_arms::ship_due_flushes`).
            pending_flushes.due(flush);
            return;
        }
        // DEST: adopt the crossed entity state — a durable `StubCrossing` (1d.1) OR a `TransientBatch`
        // adopt-as-Arriving (D-7); both ride the `Transfer` arm, split by payload inside.
        Ok(InterShardFlow::Transfer(env)) => {
            on_transfer_envelope(
                env,
                clock.epoch,
                config,
                regions,
                placements,
                dots,
                applied,
                pending,
                owned_transients,
                crate::stub::exterior::AdoptSide {
                    driven,
                    exterior,
                    owed: lineage.owed,
                    paused: pause.is_paused(),
                },
                crate::stub::placing::WaitSide {
                    book: placing,
                    now: clock.local_tick.0,
                    decided: false,
                },
                clock.universe_tick,
                stats,
                outbox,
            );
            return;
        }
        // D-7b structural drop-before-promote: SOURCE release (`Held→Departing` + ack), DEST promote
        // (`Arriving→Held` + ack), SOURCE complete (retire the `Departing` copy). The holder set
        // transits `{source}→{}→{dest}`, never `{source,dest}`.
        Ok(InterShardFlow::TransientRelease(rel)) => {
            on_transient_release(rel, owned_transients, applied, stats, config, outbox);
            return;
        }
        // ★ A PAUSED REALM TAKES NOTHING OVER (F8-16b, rule 5; FOUND by a reader), a loose thing no more than a player: the word
        // gets no answer, and the orchestrator says it again. (A released realm answers from what it holds, as before.)
        Ok(InterShardFlow::TransientPromote(_))
            if pause.state() == crate::stub::pause::RealmState::Paused =>
        {
            stats.promote_without_realm += 1;
            return;
        }
        // ★ A COMPUTER THAT DID NOT READ ITS REALM'S FILE YET (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4) says nothing
        // about a thing of which it finds nothing: the thing can lie in the file. The orchestrator asks again.
        Ok(InterShardFlow::TransientPromote(promote))
            if store.0.is_some() & owned_transients.cannot_know_yet(promote.transfer) =>
        {
            stats.promotes_before_the_file += 1;
            return;
        }
        // ★ D10 (ruling PH48; wire minor 54): the promote of one copy names its adopt id and gets its proof.
        Ok(InterShardFlow::TransientPromote(promote)) => {
            on_transient_promote(
                promote,
                owned_transients,
                applied,
                stats,
                config,
                (regions, placements),
                outbox,
            );
            return;
        }
        // ★ D10: the old promote names no copy, and this build never sends it: counted, never acted on.
        Ok(InterShardFlow::TransientDrop(_)) => {
            stats.transient_old_promotes += 1;
            return;
        }
        Ok(InterShardFlow::ReleaseComplete(rc)) => {
            on_release_complete(rc, owned_transients, stats, config, outbox);
            return;
        }
        // SOURCE: the D-7d dead-DEST resolution — abandon this batch's retained copy as an accounted
        // loss (no ack: the resolving saga is already terminal; the fabric delivers reliably to the
        // live source, and a lost abandon falls back to the realm self-fence loss path).
        Ok(InterShardFlow::TransientAbandon(abandon)) => {
            on_transient_abandon(abandon, owned_transients, applied, stats);
            return;
        }
        // DEST: the R-6d3c NEVER-restart resolution — the source died in AwaitAdopt (pre-adopt), so
        // remove any late-replayed Arriving copy of this batch AND poison the adopt as an accounted loss
        // (no ack: the resolving saga is already terminal, exactly like TransientAbandon).
        Ok(InterShardFlow::TransientDiscard(discard)) => {
            on_transient_discard(discard, owned_transients, applied, stats);
            return;
        }
        // ★ D10 (ruling PH48; wire minor 54): the discard of one late copy, named by its adopt id (no ack).
        Ok(InterShardFlow::TransientDiscardCopy(copy)) => {
            on_transient_discard_copy(copy, owned_transients, applied, stats);
            return;
        }
        // ★ D5 (ruling PH47; wire minor 53): SOURCE — ship a hand-over's batch again to its destination.
        Ok(InterShardFlow::TransientReSolicit(re_solicit)) => {
            on_transient_re_solicit(
                re_solicit,
                authority.0,
                config,
                clock,
                owned_transients,
                stats,
                outbox,
            );
            return;
        }
        // SOURCE: the saga-pushed ordered Demote (1d.5b.1) — Owned→Frozen→Ghost + DemoteAck. Slice 3e:
        // the durable COMMIT terminal at the source, so it also POSITIVELY clears the subject's
        // `RequestInFlight` crossing latch (a triggered durable crossing has committed — the entity is
        // free to trigger again from its new home).
        Ok(InterShardFlow::Demote(cmd)) => {
            on_saga_demote(
                cmd,
                config,
                clock,
                dots,
                applied,
                in_flight,
                holds,
                crate::stub::exterior::ReleaseSide {
                    regions,
                    driven,
                    exterior,
                    child_nodes,
                    child_liveness,
                    relay_held,
                    store,
                    staged: berths_staged,
                    tables,
                    owed: lineage.owed,
                },
                stats,
                outbox,
            );
            return;
        }
        // SOURCE (Slice 3e): the orchestrator GRANTED a resolved dest for a `TransientCrossingRequest`
        // — flip the source Transient to `Crossing` so `emit_transient_batch` ships it this/next tick.
        // The grant's four fields EXACTLY match `TransientStatus::Crossing`. A grant for a
        // non-Entity subject or an unknown/settled transient is a counted no-op (degrade, never panic).
        Ok(InterShardFlow::TransientCrossingGrant(g)) => {
            on_transient_crossing_grant(g, config.realm, authority.0, owned_transients, stats);
            return;
        }
        // SOURCE (Slice 3e): the crossing resolve/start saga ABORTED pre-CAS — CLEAR the subject's
        // `RequestInFlight` latch IF it still holds THIS transfer id (the positive re-cross signal; the
        // full abort EGRESS is Slice 3f, but the consumer arm lands now so the wire arm is used). A
        // mismatch (a stale abort for a superseded/re-latched transfer) is a counted no-op.
        // ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (c)): the same arm keeps a loose thing whose batch its
        // destination refused.
        Ok(InterShardFlow::CrossingAborted(a)) => {
            on_crossing_aborted(
                a,
                in_flight,
                progress,
                holds,
                driven,
                owned_transients,
                (config.realm, pause.lease_or(authority.0)),
                stats,
                outbox,
                config.orchestrator,
            );
            return;
        }
        // DEST: the saga-pushed ordered Promote (1d.5b.3b) — the REAL Ghost→Owned promoter + the
        // dest read-sub announce + the source-ghost feed registration/Spawn + PromoteAck where its step is done here,
        // else the answer "no copy" (★ F7-1, ruling PH60; the realm's record of its children decides a hull). The dest
        // normally holds its realm before the orchestrator routes a Promote to it (the realm-owner
        // invariant); if it does NOT (a realm self-fence raced the Promote — unreachable in P2, no
        // realm-revoke producer; reachable only at P8/P10 multi-realm mobility), DROP the Promote as
        // a counted no-op so the saga's `Promoting`-timeout re-drives it — DEGRADE, never panic
        // (mirroring every sibling handler; the realm-mobility re-drive is owed with D-3/Slice-2).
        Ok(InterShardFlow::Promote(cmd)) => {
            let Some(realm_fence) = authority.0 else {
                stats.promote_without_realm += 1;
                return;
            };
            on_saga_promote(
                cmd,
                config,
                identity.node_id,
                dots,
                applied,
                registration,
                exterior,
                realm_fence,
                (&*regions, placements),
                stats,
                outbox,
            );
            return;
        }
        // D-37 forward re-home ADOPT (the target creates the entity Owned from the carried pose). The
        // realm guard mirrors Promote (the re-home target is committed by the orchestrator CAS so it
        // normally holds its realm; the guard is a counted degrade-never-panic no-op, never an unwrap).
        Ok(InterShardFlow::ReHome(cmd)) => {
            let Some(realm_fence) = authority.0 else {
                stats.re_home_without_realm += 1;
                return;
            };
            on_re_home(
                cmd,
                config,
                regions,
                placements,
                identity.node_id,
                realm_fence,
                clock,
                dots,
                // ★ The stores a re-homed child lands in (F1; the step 1 plan's §3.37 item 3), as at the envelope.
                crate::stub::exterior::AdoptSide {
                    driven,
                    exterior,
                    owed: lineage.owed,
                    paused: pause.is_paused(),
                },
                applied,
                registration,
                crate::stub::placing::WaitSide {
                    book: placing,
                    now: clock.local_tick.0,
                    decided: false,
                },
                stats,
                outbox,
            );
            return;
        }
        // ★TOMBSTONE (slice 2's part 2f; the step 1 plan's §3.73 item 6): CA-1 S3's AwaitAdopt liveness PROBE. Nothing
        // sends it: `TransientReSolicit` took its place (the arm above), and a live source answers that one. A
        // received probe (an orchestrator of an older build) is a COUNTED NO-OP; never a state change.
        Ok(InterShardFlow::ReSolicitBatch(_)) => {
            stats.re_solicits_received += 1;
            return;
        }
        // ★TOMBSTONES on THIS carrier — the deleted per-occupant scene reflect (`ProxySceneSet`,
        // minor 12) and the deleted per-live-child scene reflect that replaced it
        // (`ChildSceneSet`, minor 19). Both DECODE fine (their discriminants are reserved
        // forever), so the `Err` arm below can never see them and the silent `Ok(_)`
        // fall-through would swallow them uncounted. Counted HERE, on their own carrier — the
        // same "meaning is gone" accounting their SignalDelta twins get from that dispatch's
        // closed fall-through.
        Ok(InterShardFlow::ProxySceneSet(_) | InterShardFlow::ChildSceneSet(_)) => {
            stats.undecodable += 1;
            tracing::error!("tombstoned scene-reflect frame received");
            return;
        }
        Ok(_) => return,
        Err(_) => {
            stats.undecodable += 1;
            tracing::error!("undecodable saga-class message");
            return;
        }
    };
    // ★ A HEAD DECIDES THE STEP THAT WAITS FOR IT (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2.3),
    // before the head does what it does below: a step that the head applies lands first, so the head then affirms the
    // lease that the step gave, in the order of before part 2d. Example: a hull's envelope into the galaxy at fence 7
    // waits, and the hull's head right after it names the galaxy's shard at fence 7: the galaxy adopts the hull here.
    if let DirectoryReply::Head { key, record } = reply {
        crate::stub::placing::decide_at_head(
            key,
            record.as_ref(),
            placing,
            crate::stub::placing::ApplySide {
                config: &*config,
                clock,
                self_node: identity.node_id,
                realm_held: authority.0,
                regions: &mut *regions,
                placements,
                dots: &mut *dots,
                applied: &mut *applied,
                pending: &mut *pending,
                registration: &mut *registration,
                adopt: crate::stub::exterior::AdoptSide {
                    driven: &mut *driven,
                    exterior: &mut *exterior,
                    owed: &mut *lineage.owed,
                    paused: pause.is_paused(),
                },
                stats: &mut *stats,
                outbox: &mut *outbox,
            },
        );
    }
    match reply {
        DirectoryReply::Head {
            key: DirectoryKey::Realm(realm),
            record,
        } => {
            // A realm-head affirm for the PRIMARY realm drives the single-realm authority machinery
            // (unchanged); one for a CO-HOSTED CHILD realm drives only its own map entry — so the
            // co-hosting affirm reuses THIS one arm (no new dispatch arm), byte-identical for a
            // single-realm shard (the `else` branch is never reached when `held_realms == {realm}`).
            // Branching is hoisted into the monomorphic `affirm_realm_head` (HR5): the arm body is a
            // branchless shim.
            let had_lease = authority.0.is_some();
            let was_released = pause.is_released();
            affirm_realm_head(
                realm,
                record.as_ref(),
                identity,
                config,
                clock,
                leases,
                authority,
                confirmed,
                pause,
                crate::stub::pause::PauseSide {
                    dots: &mut dots.0,
                    driven: &mut *driven,
                    exterior: &mut *exterior,
                    cohosted: &mut *cohosted,
                },
                owned_transients,
                stats,
            );
            // ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): a realm that this head released: each thing
            // that the pause stopped reads its own key's head at once, and asks again at each recheck until its answer
            // comes.
            if !was_released & pause.is_released() {
                let reads = crate::stub::pause::ask_at_release(pause, driven);
                stats.release_heads_asked += reads.len() as u64;
                for op in reads {
                    outbox.push_flow(
                        config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
            }
            // Stage B2: the lease just landed — drain every input slot buffered while it was absent,
            // through the identical adopt path. The adopt HeadRead pump then flips each grant and
            // `PendingCrossings` drains at the flip, completing a crossing the dropped-slot posture
            // stranded permanently (rehome_one_mechanism §4v fact 3).
            if let (false, Some(realm_fence)) = (had_lease, authority.0) {
                drain_pending_input_slots(
                    pending_slots,
                    realm_fence,
                    config,
                    clock,
                    dots,
                    registration,
                    stats,
                    outbox,
                );
                // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (d)): at the resume each copy that the pause stopped
                // asks for its own key's head at once (and again at each recheck until its head answers).
                for op in crate::stub::pause::paused_copy_reads(pause) {
                    outbox.push_flow(
                        config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
                // ★ F8-5, PART (a2) (ruling PH69; the step 1 plan's §3.99 item 4): the realm's own lease states the
                // lineage to each owed child whose node it knows (a reply that came before this lease could not).
                crate::stub::lineage::state_owed_at_affirm(
                    &child_nodes.0,
                    config,
                    realm_fence,
                    (clock.universe_tick, clock.local_tick),
                    lineage.owed,
                    stats,
                    outbox,
                );
            }
            // VU AoI S2a-2b — ALSO cache the node IFF this head is THIS shard's PARENT realm (the up-flow
            // target). Purely additive: `update_parent_node` no-ops for a non-parent realm, so the primary /
            // co-hosted authority machinery above is byte-identical.
            let parent_before = parent_node.0;
            update_parent_node(realm, record.as_ref(), config, parent_node);
            forget_old_parent(parent_before, parent_node.0, outbox);
            // Lane cure (findings 0/43, up half) — and IFF it is one of this shard's DIRECT CHILDREN,
            // cache its node as the up-lanes' admission authority (same reply arm, same cadence, HR3).
            let computer_before = child_nodes.0.get(&realm).copied();
            update_child_node(realm, record.as_ref(), config, regions, child_nodes);
            // ★ F8-16c, RULE B-4 (i) (the step 1 plan's §3.125): a child on a computer that this realm did not know is owed
            // its lineage, so it says again what it is.
            crate::stub::lineage::owed_to_a_new_computer(
                realm,
                (computer_before, child_nodes.0.get(&realm).copied()),
                identity.node_id,
                lineage.owed,
                stats,
            );
            // The ruler switch, slice 3 — an adopted child's node is known: state its lineage to it
            // (again at a cadence that grows, until this realm takes its reach; F8-13, F8-16c).
            crate::stub::lineage::state_lineage_if_owed(
                realm,
                child_nodes.0.get(&realm).copied(),
                config,
                authority.0,
                (clock.universe_tick, clock.local_tick),
                lineage.owed,
                outbox,
                stats,
            );
            // ★ B140 — and a bodied child is told its charter, again on every read.
            crate::stub::told::tell_charter(
                realm,
                child_nodes.0.get(&realm).copied(),
                config,
                authority.0,
                told.world,
                clock.universe_tick,
                told.charters,
                outbox,
                stats,
            );
        }
        DirectoryReply::Head {
            key: DirectoryKey::Ship(entity),
            record,
        } => {
            // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (d)): a paused hull's own head, after the realm's resume.
            // A head that names this shard takes it out of the paused set, and the lease's own rule below gives it the
            // lease; a head that names another holder at a newer fence releases it; any other head leaves it paused, and
            // the hulls' grant loop asks again.
            // ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at a released realm a head that names another
            // holder at a newer fence releases the hull, and any other head keeps it paused; each head of the hull ends
            // its asking.
            pause.asking.remove(&DirectoryKey::Ship(entity));
            match crate::stub::pause::paused_hull_at_head(
                RealmId::Ship(entity),
                record.as_ref(),
                identity.node_id,
                pause.state(),
                driven,
                stats,
            ) {
                crate::stub::pause::PausedHull::Released => {
                    crate::stub::exterior::release_exterior(
                        entity,
                        config,
                        crate::stub::exterior::ReleaseSide {
                            regions: &mut *regions,
                            driven: &mut *driven,
                            exterior: &mut *exterior,
                            child_nodes: &mut *child_nodes,
                            child_liveness: &mut *child_liveness,
                            relay_held: &mut *relay_held,
                            store: &mut *store,
                            staged: &mut *berths_staged,
                            tables,
                            owed: &mut *lineage.owed,
                        },
                        stats,
                    );
                    return;
                }
                crate::stub::pause::PausedHull::Stays => return,
                crate::stub::pause::PausedHull::Resumed
                | crate::stub::pause::PausedHull::NotPaused => {}
            }
            // ★ F7-4, THE STALE HOLDER (ruling PH66; the step 1 plan's §3.96 item 3 (c)): a hull that this realm holds
            // by a lease at a fence older than its head, where the head names another node, and that no crossing in
            // flight here holds, is released here: its new holder has it.
            let lease = exterior.0.get(&RealmId::Ship(entity)).copied();
            if crate::stub::stale::stale_hull_at_head(
                record.as_ref(),
                identity.node_id,
                lease.or(progress.left_at(entity, in_flight)),
                progress.awaits_its_order(entity, in_flight, config.crossing_redrive_budget),
                stats,
            ) {
                crate::stub::exterior::release_exterior(
                    entity,
                    config,
                    crate::stub::exterior::ReleaseSide {
                        regions: &mut *regions,
                        driven: &mut *driven,
                        exterior: &mut *exterior,
                        child_nodes: &mut *child_nodes,
                        child_liveness: &mut *child_liveness,
                        relay_held: &mut *relay_held,
                        store: &mut *store,
                        staged: &mut *berths_staged,
                        tables,
                        owed: &mut *lineage.owed,
                    },
                    stats,
                );
                return;
            }
            let parent_before = parent_node.0;
            // ★ F1b: the child's lease that this realm held BEFORE this head, if any. The lease's own rule below drops
            // a lease that the head does not name, so after it every child looks unheld.
            let lease_before = exterior.0.get(&RealmId::Ship(entity)).copied();
            let held_before = lease_before.is_some();
            resolve_exterior_head(
                entity,
                record.as_ref(),
                identity.node_id,
                config,
                regions,
                parent_node,
                exterior,
            );
            // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): a head that dropped a held lease: the child
            // asks for it at the next pass. A child that waited already keeps its next ask.
            if held_before & !exterior.0.contains_key(&RealmId::Ship(entity)) {
                exterior
                    .1
                    .child_waits(RealmId::Ship(entity), clock.local_tick.0);
            }
            // ★ F1b (the step 1 plan's §3.40) — this realm's own berth row of the child: re-stamped at an affirm, or the
            // stale copy that a restart re-planted released whole.
            crate::stub::exterior::settle_berth_at_head(
                entity,
                record.as_ref(),
                lease_before,
                authority.0.is_some(),
                identity.node_id,
                config,
                crate::stub::exterior::ReleaseSide {
                    regions: &mut *regions,
                    driven: &mut *driven,
                    exterior: &mut *exterior,
                    child_nodes: &mut *child_nodes,
                    child_liveness: &mut *child_liveness,
                    relay_held: &mut *relay_held,
                    store: &mut *store,
                    staged: &mut *berths_staged,
                    tables,
                    owed: &mut *lineage.owed,
                },
                stats,
            );
            // ★ F8-5, PART (a) (ruling PH69; the step 1 plan's §3.99 item 4): a lease that this head gave newly owes the
            // child its lineage, and the child's realm head is read; the reply states it. Example: a new life's first
            // head of a ship that it planted again from its file.
            crate::stub::lineage::owed_at_lease(
                RealmId::Ship(entity),
                (held_before, exterior.0.contains_key(&RealmId::Ship(entity))),
                config,
                lineage.owed,
                stats,
                outbox,
            );
            forget_old_parent(parent_before, parent_node.0, outbox);
            // The ruler switch, slice 3 — my exterior's holder is known: a held lineage statement from
            // that node is applied. ★ F8-13 (§3.114 item 9 (e)): only the head of my OWN key says who holds me.
            let coord_before = config.own_coord.clone();
            crate::stub::lineage::apply_pending_lineage(
                DirectoryKey::Ship(entity),
                clock.local_tick,
                config,
                regions,
                parent_node,
                &mut lineage,
                stats,
            );
            // ★ F8-14a (the step 1 plan's §3.115 item 3 (f)): a new ancestry goes on to the children.
            crate::stub::lineage::tell_leased_children(
                &coord_before,
                &exterior.0,
                &child_nodes.0,
                config,
                authority.0,
                (clock.universe_tick, clock.local_tick),
                lineage.owed,
                stats,
                outbox,
            );
        }
        DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record: Some(record),
        } => {
            // ★ F8-16c, rule B-16: a login that ended before this answer hears its record, and gives it back.
            if crate::stub::session::ended_login_hears(
                entity,
                &record,
                identity.node_id,
                clock.local_tick.0,
                dots,
                stats,
                outbox,
            ) {
                return;
            }
            // ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at a released realm a paused copy's own head
            // decides its end: another holder at a newer fence makes it a ghost of that holder, and any other head
            // keeps it paused, the only copy. Each head of the copy ends its asking. A realm that is not released goes
            // on below.
            if pause.is_released() {
                pause.asking.remove(&DirectoryKey::Entity(entity));
                if crate::stub::pause::paused_copy_at_head(
                    entity,
                    &record,
                    identity.node_id,
                    clock.local_tick,
                    false,
                    in_flight,
                    (&mut *holds, crate::stub::source_hold_ticks(config)),
                    pause,
                    &mut dots.0,
                    &mut dots.1.tombs,
                    stats,
                ) {
                    return;
                }
            }
            // The avatar's authority is now RECORDED: it becomes held, visible,
            // and attachable (fence rule 2 — authority derives from the directory).
            let Some(realm_fence) = authority.0 else {
                return; // grant raced ahead of the realm lease: retry resolves it
            };
            // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (d)): a paused copy's own head resumes it, fences it
            // (another holder at a newer fence: a ghost of it now), or leaves it paused.
            if crate::stub::pause::paused_copy_at_head(
                entity,
                &record,
                identity.node_id,
                clock.local_tick,
                true,
                in_flight,
                (&mut *holds, crate::stub::source_hold_ticks(config)),
                pause,
                &mut dots.0,
                &mut dots.1.tombs,
                stats,
            ) {
                return;
            }
            if record.authority == AuthorityRef::Shard(identity.node_id) {
                // OURS: flip granted + stamp the recorded fence. A login attach pushes
                // SessionAttached and Promotes Ghost→Owned (now simulates); a transfer-dest ADOPT
                // (1c.8) suppresses the attach (R2 — source owns the client) and STAYS a Ghost (no
                // pose carried; the saga `Promote` flips it in `on_saga_promote`, 1d.5b.3b —
                // `apply_crossing` only STORES the crossed pose). The
                // branching is hoisted into `flip_grant` → `GrantFlip`: LoggedIn pushes
                // SessionAttached; Adopted drains the buffered crossing (if any) NOW; NoOp is a
                // duplicate-grant idempotent no-op.
                match flip_grant(&mut dots.0, entity, record.fence, config, realm_fence) {
                    GrantFlip::LoggedIn(egress) => {
                        push_session_reply(outbox, egress.gateway, &egress.reply);
                    }
                    GrantFlip::Adopted { session } => {
                        // 1d.5b.3b: NO SubscriptionReady here (it moved to on_saga_promote). Just
                        // drain any buffered crossing onto the now-adopted Ghost dot (it stays Ghost
                        // and emits nothing until the saga Promote flips it Owned).
                        drain_pending_crossing(
                            &mut dots.0,
                            session,
                            entity,
                            applied,
                            pending,
                            config,
                            stats,
                            outbox,
                        );
                    }
                    GrantFlip::NoOp => {}
                }
            } else {
                // FOREIGN owner of an entity this shard holds. The source self-fence of a hand-over is driven by the
                // saga-pushed ordered `Demote` (`on_saga_demote`, 1d.5b.2). ★ F7-4, THE STALE HOLDER (ruling PH66; the
                // step 1 plan's §3.96 item 3 (c)): an owned copy that the head names no more, at a fence older than the
                // head's, and that no crossing in flight here holds, becomes a ghost of its new holder; the order that
                // would have done it never came (window 2). A copy with a crossing in flight here waits for its own
                // order, and a pre-grant race (`foreign_entity_grants_and_pregrant_races_are_survived`) meets no owned
                // copy and changes nothing.
                crate::stub::stale::stale_copy_at_head(
                    entity,
                    &record,
                    clock.local_tick,
                    progress.awaits_its_order(entity, in_flight, config.crossing_redrive_budget),
                    in_flight,
                    (&mut *holds, crate::stub::source_hold_ticks(config)),
                    dots,
                    stats,
                );
                // ★ F7-9, FACT (c2) (ruling PH75; the step 1 plan's §3.105 items 2 (c) and 8a (v)): an input slot of the
                // thing that this head names elsewhere holds nothing of it, and its life as a tombstone starts. Example: a
                // player's inputs that waited behind a cut link make a slot after a re-home took the player away; the
                // slot's head names the planet, and the slot leaves after the rows' life.
                crate::stub::waiting::slot_at_foreign_head(
                    entity,
                    record.in_transfer.is_some(),
                    in_flight,
                    dots,
                    clock.local_tick.0,
                );
                // ★ F8-7 (ruling PH77; the step 1 plan's §3.107 item 3 (b)): a picture copy of the thing whose registrar
                // this head shows can end it no more (a newer holder, or its own fence past its reassign deadline) starts
                // its life as a tombstone. Example: a re-home took a player to the planet's spare shard at fence 8; this
                // shard's copy at fence 7 leaves after the rows' life.
                crate::stub::stale_picture::picture_at_head(
                    entity, &record, config, clock, holds, dots, stats,
                );
            }
        }
        DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record: None,
        } => {
            // The revoke is RECORDED (no record remains): finish the release — despawn and confirm to the gateway.
            // ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): A HEAD WITH NO RECORD SAYS THAT THE THING HAS NO
            // HOLDER ANYWHERE, so each copy here that the record made goes: a granted copy (its own departing one, a
            // copy that the thing's hand-over left after its session ended, a retained source copy, a body that a
            // re-home landed with no client) and an adopting input slot (it exists only after a commit, so its record
            // went after it; else it asks for the head at each tick for ever and keeps its realm awake). A copy that the
            // record did not make yet (a login before its grant: its own grant makes its record) stays; ★ one that ended
            // before its grant goes once it gave its record back (F8-16c, rule B-16). A copy with a
            // client confirms the detach to its gateway; a body with no client has none to tell. A second head finds
            // nothing. Example: a player logs out while the galaxy's shard is down; the orchestrator ends the
            // hand-over and sends this head, and System 7 removes the body that a re-home brought back there.
            // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 8): a paused copy with no record leaves the paused
            // list and the picture's wait, so no recheck reads its head again.
            pause.copies.remove(&entity);
            pause.picture.answered(entity);
            // ★ F7-2 (the step 1 plan's §3.94 item 3 (a)): and a released realm asks no more for its head.
            pause.asking.remove(&DirectoryKey::Entity(entity));
            // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, in the order of
            // their sessions.
            let gone: Vec<SessionId> = dots
                .0
                .copies_of(entity)
                .filter(|(_, d)| {
                    (d.entity == entity) & (d.granted | d.adopting | d.gives_its_record_back())
                })
                .map(|(s, _)| s)
                .collect();
            let mut any_granted = false;
            for session in gone {
                let dot = dots.0.remove(&session).expect("just found");
                any_granted |= dot.granted;
                if dot.has_client(config.orchestrator) {
                    push_session_reply(
                        outbox,
                        dot.gateway,
                        &ShardToGateway::SessionDetached { session },
                    );
                }
            }
            // THE REMOVE MESSAGE (D-4(a)): a completed detach is a permanent stop — the departed
            // player's figure must leave every bystander's screen, not freeze on it. Emitted once
            // per entity (not per departed session), after the removals, so the fan reaches
            // exactly the remaining bystanders. Lease-gated like every emit. ★ F6-2: only where a removed copy was
            // granted; an input slot that was never granted never emitted, so no bystander holds a track of it.
            match (any_granted, authority.0) {
                (true, Some(fence)) => {
                    push_entity_removed(dots, fence, entity, clock.universe_tick, outbox);
                }
                // Same loud suppression as the despawn site: a detach completing on a shard
                // whose lease lapsed withholds the removal, counted, never silent.
                (true, None) => {
                    stats.entity_removals_suppressed_no_lease += 1;
                    tracing::warn!(%entity, "entity removal suppressed: no realm lease");
                }
                (false, _) => {}
            }
        }
        // ★ F7-6, THE ANSWER TO A SILENT COPY'S ASK (ruling PH71; the step 1 plan's §3.101 item 3 (a)): a head with no
        // record ends a silent copy as a log-out ends it; a head with a record holds its next ask to the row's
        // deadline. Example: the reaper revoked the session of a player whose gateway died; the copy leaves.
        DirectoryReply::Head {
            key: DirectoryKey::Session(session),
            record,
        } => crate::stub::silent_copy::on_session_head(
            session,
            record.as_ref(),
            config,
            clock,
            in_flight,
            &mut dots.0,
            &mut dots.1.waiting,
            stats,
        ),
        // Headless realm reads, CAS results, clock answers: no obligation in P1.
        _ => {}
    }
}

/// VU AoI S2a-2b — is a parent-realm directory read DUE this tick? Returns the PARENT [`RealmCoord`] to
/// resolve (its authoritative node is cached in [`ParentRealmNode`] from the reply), or `None` at the
/// containment ROOT (no parent), when the interest bands are inert (walk/static), or off the recheck
/// cadence. The parent node is the send target of this shard's UP-lanes — the one-bit `ChildLive`
/// heartbeat and the up-observation rows/outlines. (The per-occupant interest up-relay this resolve was
/// built for is DELETED — Step 5 slice D; no occupant data crosses, SL2.)
pub(crate) fn parent_headread_due(
    config: &StubConfig,
    regions: &RealmRegions,
    clock: &ClockSample,
) -> Option<DirectoryKey> {
    let key = parent_head_key(config)?;
    head_reads_due(config, regions, clock).then_some(key)
}

/// THE ONE FOLD for "are directory head-reads due this tick" (lane cure, findings 0/43 — HR3: the parent
/// resolve and the child admission reads share one cadence and one gate, so the two can never drift).
/// BITWISE `&` (not `&&`): both operands are cheap + pure, and a short-circuit would leave the RHS a
/// region HR5 can never cover from the false-LHS side (the discipline `AoiConfig::in_range` uses). The
/// inert walk/static bands make `aoi_live()` false ⇒ no read is ever emitted ⇒ byte-identical.
pub(crate) fn head_reads_due(
    config: &StubConfig,
    regions: &RealmRegions,
    clock: &ClockSample,
) -> bool {
    regions.aoi_live()
        & crate::directory::due_this_tick(aoi_recheck_cadence(config), clock.local_tick.0)
}
