//! THE ARRIVAL RACE — a player is mid-crossing INTO a realm and the reconciler reaps that realm out
//! from under them.
//!
//! WHAT THIS FILE PROVES TODAY (slice 8a, the reproduction): a durable crossing that has passed the
//! commit CAS but whose `Promote` never lands leaves the destination realm completely unprotected. The
//! source shard's keep-alive for the destination is tied to its in-flight crossing latch
//! (`vd_sim` `redrive_stranded_crossings` scans only HELD latches), and that latch is cleared when the
//! source applies the ordered `Demote` (`vd_sim` `on_saga_demote`) — one step AFTER the commit and one
//! step BEFORE the arrival. So the destination's protection ends before the player gets there. From
//! that point the destination honestly reports itself empty (an arriving player is a Ghost until the
//! promote, and only SIMULATED dots count as occupants), the demand TTL expires, the drain elapses, and
//! the orchestrator kills a realm the directory says is the committed owner of a live player.
//!
//! THE BELIEF THIS FILE RETIRES: that the directory's `in_transfer` field shields a landing realm. It
//! does not. `in_transfer` is set on the SUBJECT's key (the player), never on the realm's, and the
//! commit CAS clears even that. `the_dest_realm_head_is_never_in_transfer_during_a_crossing` asserts the
//! realm head's `in_transfer` is `None` on EVERY tick of a real crossing — so the teardown clause that
//! reads it can never be false, and shields nothing.
//!
//! WHAT IS REAL HERE: the orchestrator's whole per-tick chain (clock → demand ingest → directory service
//! → saga drive → reconcile → commit barrier), the transfer FSM, the directory CAS, and the lifecycle
//! reconciler. What is MODELLED is only the peer shards' outgoing wire frames — the same contract
//! `realm_lifecycle_e2e.rs` documents. Nothing the test asserts about is stubbed.

use bevy_ecs::prelude::{Schedule, World};

use vd_node::orchestrator::{DirectoryRes, OrchestratorConfig, register_orchestrator_with_store};
use vd_node::rlm_runtime::RlmReconcilerRes;
use vd_node::saga_runtime::SagaRuntimeRes;
use vd_sim::directory::DirectoryTuning;
use vd_sim::io::mem::{MemHub, MemSpawner, MemStore};
use vd_sim::io::{Inbound, MsgClass};
use vd_sim::rlm::RlmTuning;
use vd_sim::runtime::{ClockSample, InboundBox, OutboundBox};
use vd_sim::saga::{LivenessTuning, SagaCtx, SagaTuning};
use vd_wire::intershard::{
    DemandVerb, FLUSH_SOURCE_STEP, InterShardFlow, RealmDemand, TransferAck,
};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, OwnerRecord};
use vd_wire::seams::transfer_control::{PrepareResult, TransferControlAck};

use vd_core::entity_kind::{DurabilityClass, EntityKind};
use vd_core::glam::DVec3;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
use vd_core::{EntityId, EpochId, Fence, MsgId, NodeId, SessionId, TransferId, UniverseTick};

// ---- the cast -----------------------------------------------------------------------------------

/// The shard the player is leaving (also the shard that authors the star system itself).
const SOURCE: NodeId = NodeId(30);
/// The shard hosting the planet the player is arriving at.
const DEST: NodeId = NodeId(40);
/// The gateway the transfer control acks ride back from.
const GATEWAY: NodeId = NodeId(20);
const XFER: TransferId = TransferId(7701);
const SESSION: SessionId = SessionId(55);

/// The lineage: a star system with one planet inside it. The player crosses INWARD, system → planet,
/// which is the exact shape of the in-game round trip that produced the two prior lifecycle bugs.
const SYSTEM_SEED: u64 = 1;
const PLANET_SEED: u64 = 2;
const FROM_REALM: RealmId = RealmId::System(SYSTEM_SEED);
const TO_REALM: RealmId = RealmId::Planet(PLANET_SEED);

fn planet_coord() -> RealmCoord {
    RealmCoord::from_path(RealmPath::from_levels(vec![
        RealmLevel::new(RealmKindTag::System, SYSTEM_SEED),
        RealmLevel::new(RealmKindTag::Planet, PLANET_SEED),
    ]))
    .expect("a two-level path has a leaf")
}

fn subject_eid() -> EntityId {
    EntityId::pack(EntityKind::Player, 1, 7, 3)
}

fn subject() -> DirectoryKey {
    DirectoryKey::Entity(subject_eid())
}

/// The crossing context a source shard's boundary detector produces for this lineage.
fn crossing_ctx() -> SagaCtx {
    SagaCtx {
        exterior: false,
        transfer: XFER,
        session: SESSION,
        subject: subject(),
        expected_fence: Fence(1),
        source: SOURCE,
        dest: DEST,
        class: DurabilityClass::Durable,
        needs_provision: false,
        from_realm: FROM_REALM,
        to_realm: TO_REALM,
        to_parent: Some(FROM_REALM),
    }
}

// ---- the rig ------------------------------------------------------------------------------------

/// A real orchestrator World + schedule, with the lifecycle reconciler ARMED — the production
/// configuration of a demand cluster.
struct Rig {
    world: World,
    schedule: Schedule,
    /// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 4, gates 5 and 6): the orchestrator's store, kept so that a
    /// restart builds a new orchestrator on it (the D-6 rebuild).
    store: MemStore,
    /// ★ F8-12: the budgets that the orchestrator is built with (a restart uses the same).
    deployment: Deployment,
    /// ★ F8-12: a handle on the running orchestrator's spawner (each node that it minted, with its profile).
    spawner: MemSpawner,
}

/// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 4, gate 5): the budgets of an orchestrator's deployment.
#[derive(Clone, Copy)]
struct Deployment {
    saga: SagaTuning,
    directory: DirectoryTuning,
    liveness: LivenessTuning,
    /// The number of the first shard that its launcher starts.
    first_node: NodeId,
}

impl Deployment {
    /// The renewals off (a reassign horizon of 0) and one notice a death; the shards of the cast are anchors.
    fn plain(saga: SagaTuning) -> Deployment {
        Deployment {
            saga,
            directory: DirectoryTuning::default(),
            liveness: LivenessTuning::default(),
            first_node: NodeId(1_000_000),
        }
    }

    /// ★ F8-14c: D-3's shipped cloud set at 20 ticks a second (a horizon of 140 ticks); the launcher starts the planet's
    /// shard, [`DEST`], itself.
    fn cloud() -> Deployment {
        Deployment {
            saga: SagaTuning::default(),
            directory: DirectoryTuning::cloud(20),
            liveness: LivenessTuning {
                n_consecutive_unreachable: 3,
            },
            first_node: DEST,
        }
    }
}

fn orch_cfg(deployment: Deployment) -> OrchestratorConfig {
    OrchestratorConfig {
        epoch: EpochId(1),
        clock: vd_tests::clock_bounds(),
        clock_peers: vec![],
        directory: deployment.directory,
        saga: deployment.saga,
        liveness: deployment.liveness,
        roster: std::collections::BTreeMap::new(),
        // ARMED: the cloud budget at 20 Hz — the same tuning a `--demand` orchestrator boots with.
        rlm: RlmTuning::cloud(20),
    }
}

impl Rig {
    /// `saga` is the deployment's transfer budget. It matters here because the arrival shield's leak
    /// bound is DERIVED from it at boot — so shrinking it is a production-legal way to give the shield
    /// a budget too small to cover the reclaim window, which is exactly the mutation control.
    fn with_saga(saga: SagaTuning) -> Rig {
        Rig::deployed(Deployment::plain(saga))
    }

    /// ★ F8-14c: a new orchestrator with the budgets of `deployment`.
    fn deployed(deployment: Deployment) -> Rig {
        let store = MemStore::new();
        let (world, schedule, spawner) = Rig::orchestrator_on(deployment, &store);
        Rig {
            world,
            schedule,
            store,
            deployment,
            spawner,
        }
    }

    /// A new orchestrator on `store`, with a new in-process spawner: a genesis on an empty store, a recovery (D-6) on a
    /// store that holds a committed write.
    fn orchestrator_on(deployment: Deployment, store: &MemStore) -> (World, Schedule, MemSpawner) {
        let mut world = World::new();
        world.insert_resource(InboundBox::default());
        world.insert_resource(OutboundBox::default());
        world.insert_resource(ClockSample::default());
        let mut schedule = vd_sim::schedule::tick_schedule();
        let spawner = MemSpawner::new(MemHub::new(), deployment.first_node, 8);
        register_orchestrator_with_store(
            &mut world,
            &mut schedule,
            &orch_cfg(deployment),
            Box::new(store.clone()),
            Box::new(spawner.clone()),
            vd_node::rlm_runtime::LaunchSeed::new(),
        );
        (world, schedule, spawner)
    }

    /// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 4, gates 5 and 6): THE ORCHESTRATOR RESTARTS. The RAM of its
    /// process goes with its World (the reconciler's ledger, the latches of the deaths, the in-process launcher's
    /// book), and a new orchestrator recovers from the store (D-6): the directory, each hand-over with its flushed
    /// place, and the clock at its ceiling. The end-of-tick barrier committed each earlier tick, so nothing staged is
    /// lost.
    fn restart(&mut self) {
        let (world, schedule, spawner) = Rig::orchestrator_on(self.deployment, &self.store);
        self.world = world;
        self.schedule = schedule;
        self.spawner = spawner;
    }

    fn now(&self) -> UniverseTick {
        self.world.resource::<ClockSample>().universe_tick
    }

    fn rlm(&self) -> &RlmReconcilerRes {
        self.world.resource::<RlmReconcilerRes>()
    }

    /// The directory record for a realm — `None` once its head is revoked (i.e. once it is reaped).
    fn realm_head(&self, realm: RealmId) -> Option<OwnerRecord> {
        self.world
            .resource::<DirectoryRes>()
            .0
            .head(DirectoryKey::Realm(realm))
    }

    /// The live sagas' states, as the admin snapshot reports them.
    fn saga_states(&self) -> Vec<String> {
        self.world
            .resource::<SagaRuntimeRes>()
            .views()
            .into_iter()
            .map(|v| v.state)
            .collect()
    }

    /// Model a shard REGISTERING a key it owns (self-granting a realm head / an avatar record) — the
    /// exact directory state a booted shard reaches. The launch itself is elsewhere-proven.
    fn grant(&mut self, key: DirectoryKey, owner: NodeId, fence: Fence) {
        let now = self.now();
        self.world.resource_mut::<DirectoryRes>().0.grant(
            key,
            AuthorityRef::Shard(owner),
            fence,
            now,
        );
    }

    /// Arm the crossing through the real entry point a resolved `CrossingRequest` uses.
    fn start_crossing(&mut self) {
        self.world
            .resource_mut::<SagaRuntimeRes>()
            .start_transfer(crossing_ctx(), GATEWAY);
    }

    /// Run ONE real orchestrator tick with `frames` delivered first.
    fn tick(&mut self, frames: Vec<Inbound>) {
        self.world.resource_mut::<InboundBox>().0 = frames;
        self.schedule.run(&mut self.world);
        // The realm head must never be `in_transfer` — the belief this file retires. Checked on EVERY
        // tick rather than once at the end, so no phase of the crossing can hide a transient lock.
        assert_eq!(
            self.realm_head(TO_REALM).and_then(|r| r.in_transfer),
            None,
            "the DESTINATION REALM's head is never locked by a crossing — the transfer lock lives on \
             the player's key, so a teardown clause reading the realm's lock can never be false"
        );
    }
}

// ---- the modelled peer frames -------------------------------------------------------------------

fn wire(from: NodeId, flow: &InterShardFlow) -> Inbound {
    Inbound::Wire {
        from,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(flow).expect("encode").into(),
    }
}

/// A realm demand exactly as a shard's AoI/crossing machinery emits it.
fn demand(coord: &RealmCoord, verb: DemandVerb, tick: UniverseTick) -> Inbound {
    demand_from(SOURCE, coord, verb, tick)
}

/// [`demand`] from the shard `from`. ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 4, gate 6): a sibling planet's
/// own shard reports its own realm.
fn demand_from(from: NodeId, coord: &RealmCoord, verb: DemandVerb, tick: UniverseTick) -> Inbound {
    wire(
        from,
        &InterShardFlow::RealmDemand(RealmDemand {
            child: coord.clone(),
            parent_fence: Fence(1),
            verb,
            universe_tick: tick,
        }),
    )
}

/// One transfer-control ack, as the gateway ships it back.
fn ack(a: TransferControlAck) -> Inbound {
    wire(GATEWAY, &InterShardFlow::SagaAck(a))
}

/// ★ CORRECTED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4; found by reading before the run): the promote's
/// acknowledgement, as the destination's shard ships it back. In production only the promoter sends it
/// (`on_saga_promote`), and the orchestrator now reads its sender; before, this test sent it from the gateway, as [`ack`].
fn promote_ack() -> Inbound {
    wire(
        DEST,
        &InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer: XFER }),
    )
}

/// The source shard shipping its authoritative pose (the second half of the pose-before-promote gate).
fn source_flush() -> Inbound {
    source_flush_in(FrameRef::SystemSpace {
        system_seed: SYSTEM_SEED,
    })
}

/// [`source_flush`] with its place in `frame`. ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 4, gate 3): a
/// downward crossing ships its place in the child's own frame (`stub::conversion::flush_pose_for_dest`), so a crossing
/// from the system into the planet ships it in the planet's frame.
fn source_flush_in(frame: FrameRef) -> Inbound {
    wire(
        SOURCE,
        &InterShardFlow::TransferAck(TransferAck::SourceFlushed {
            transfer_id: XFER,
            step_id: FLUSH_SOURCE_STEP,
            pose: StampedPose::at_rest(frame, DVec3::new(1.0, 2.0, 3.0), UniverseTick(5)),
            drained_seq: 42,
            state: vec![],
        }),
    )
}

// ---- the scenario -------------------------------------------------------------------------------

/// Drive a REAL durable crossing from `start_transfer` through the commit CAS and the demote, then
/// STOP — the `Promote` is withheld, so the saga parks post-commit exactly as a lost or refused promote
/// leaves it. Returns the rig with the player committed to `DEST` and the saga live in `Promoting`.
///
/// The keep-alive discipline mirrors the source shard exactly: it demands the destination every tick
/// while its crossing latch is held, and the latch is cleared when the source applies the ordered
/// `Demote` — so the last keep-alive is the one emitted on the demote tick, and it never resumes. The
/// fixture is deliberately GENEROUS about where that boundary sits (it keeps demanding through the
/// demote-ack tick), because over-stating the protection can only make the race harder to reproduce.
/// The realistic durable crossing: the source shard IS demanding the destination while its latch is
/// held, so the destination also carries the tail of that demand's own freshness window.
fn crossing_parked_after_commit() -> Rig {
    crossing_parked_after_commit_with(SagaTuning::default(), true)
}

/// THE DOOR THE SHIELD EXISTS FOR: a destination that gets NO keep-alive from the departing side at
/// all. Three real configurations reach this — the departing shard losing its lease mid-crossing (it
/// stops demanding immediately), a batch of non-persistent things crossing over (which never had a
/// per-entity latch to demand from), and a cluster running the reclaimer with the shards' area-of-
/// interest switched off. In every one of them the destination is naked, and the shield is the only
/// thing between an arriving subject and a reaped destination.
fn crossing_parked_with_no_cover() -> Rig {
    crossing_parked_after_commit_with(SagaTuning::default(), false)
}

fn crossing_parked_after_commit_with(saga: SagaTuning, source_keeps_dest_alive: bool) -> Rig {
    let cover = if source_keeps_dest_alive {
        Cover::EveryTick
    } else {
        Cover::Never
    };
    crossing_parked(saga, cover, source_flush())
}

/// What wants the destination before and during the crossing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cover {
    /// The source's keep-alive at each tick, through the settle and the crossing's steps.
    EveryTick,
    /// No demand at all.
    Never,
    /// ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 4, gate 3): one demand at the settle's first tick, then none:
    /// a planet that a player visited a while ago. Its cell stays in the ledger, and the demand's life ends before the
    /// crossing starts.
    Once,
}

/// The fixture: the settle with `cover`, then a real crossing through the commit and the demote, with `flush` as the
/// source's flushed place.
fn crossing_parked(saga: SagaTuning, cover: Cover, flush: Inbound) -> Rig {
    let mut rig = Rig::with_saga(saga);
    rig.tick(vec![]); // tick 1 — the clock starts
    crossing_on(rig, cover, flush)
}

/// [`crossing_parked`] on an orchestrator that runs already.
fn crossing_on(mut rig: Rig, cover: Cover, flush: Inbound) -> Rig {
    // The shards register what they own: the source holds the player, and both realms have live heads.
    rig.grant(subject(), SOURCE, Fence(1));
    rig.grant(DirectoryKey::Realm(FROM_REALM), SOURCE, Fence(1));
    rig.grant(DirectoryKey::Realm(TO_REALM), DEST, Fence(1));
    // ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): the player's session stands (its client is connected). The
    // gateway's login grants it, and a resolved `CrossingRequest` (the entry point modelled here) needs it; without it
    // the hand-over's first deadline ends the hand-over, as a log-out does (G-SESSION-ENDED).
    let now = rig.now();
    let _ = rig.world.resource_mut::<DirectoryRes>().0.grant(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
        now,
    );

    // SETTLE THE DESTINATION FIRST. A realm cannot be reclaimed inside its own boot-and-settle window,
    // so a brand-new planet is protected by that floor and the race cannot even be posed against it.
    // The realm a player actually crosses into has normally been alive for a while — somebody was there
    // a minute ago — so the fixture runs the planet as a demanded, occupied realm past that floor
    // before the crossing starts. Without this the test would pass for the wrong reason.
    // The realm is held through the settle by the rule that a LIVE realm only leaves the wanted set by
    // saying it is empty — so no demand is needed, and in the uncovered case none is sent. That matters:
    // a demand here would leave its own freshness window covering the destination for long after, and
    // the test would then be measuring that window rather than the shield.
    let settle = RlmTuning::cloud(20).min_dwell_ticks() + 5;
    for i in 0..settle {
        let frames = if (cover == Cover::EveryTick) | ((cover == Cover::Once) & (i == 0)) {
            vec![demand(&planet_coord(), DemandVerb::KeepAlive, rig.now())]
        } else {
            vec![]
        };
        rig.tick(frames);
    }

    // The boundary detector fires: the crossing arms, and from this tick the source keeps the
    // destination demand-alive every tick (its in-flight latch is held).
    rig.start_crossing();
    let ka = |rig: &Rig| {
        if cover == Cover::EveryTick {
            vec![demand(&planet_coord(), DemandVerb::KeepAlive, rig.now())]
        } else {
            vec![]
        }
    };

    // One tick per step of the real hand-off, each carrying the source's keep-alive alongside the ack
    // it would really have been emitted with.
    let step = |rig: &mut Rig, frame: Option<Inbound>| {
        let mut frames = ka(rig);
        frames.extend(frame);
        rig.tick(frames);
    };

    step(&mut rig, None); // the start is processed → PrepareSubscribe
    step(
        &mut rig,
        Some(ack(TransferControlAck::Prepared {
            transfer: XFER,
            result: PrepareResult::Ready,
        })),
    );
    step(
        &mut rig,
        Some(ack(TransferControlAck::CutConfirmed {
            transfer: XFER,
            marker_seq: 42,
        })),
    );
    step(
        &mut rig,
        Some(ack(TransferControlAck::SourceFrozen {
            transfer: XFER,
            drained_seq: 42,
        })),
    );
    // THE COMMIT: both gate halves land, the CAS wins in-process, authority flips to DEST.
    step(&mut rig, Some(flush));
    assert_eq!(
        rig.world
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .expect("the player has a directory record")
            .authority,
        AuthorityRef::Shard(DEST),
        "the CAS committed — the directory now says the player belongs to the planet's shard"
    );

    // The route swap acks and the saga pushes the ordered Demote to the source — the tick the source's
    // crossing latch dies, taking the destination's keep-alive with it. The fixture keeps demanding
    // through here and one tick past (the generous reading); after that, nothing keeps the planet alive.
    step(
        &mut rig,
        Some(ack(TransferControlAck::Committed { transfer: XFER })),
    );
    step(
        &mut rig,
        Some(ack(TransferControlAck::DemoteAck { transfer: XFER })),
    );
    assert_eq!(
        rig.saga_states().len(),
        1,
        "the crossing is still live — it is waiting for the promote"
    );
    assert!(
        rig.saga_states()[0].starts_with("Promoting"),
        "parked post-commit awaiting the promote, got {:?}",
        rig.saga_states()
    );
    rig
}

#[test]
fn the_arrival_shield_is_armed_exactly_when_the_reconciler_is() {
    // The shield and the thing it protects against are armed by the same switch, so there is no
    // configuration in which realms are being reclaimed while arrivals go unprotected. Note what this
    // replaces: the destination used to be covered only by a keep-alive the SOURCE SHARD sent, which
    // meant a cluster with the reclaimer on and the shards' area-of-interest off ran the reclaimer with
    // no cover at all. The shield is derived by the orchestrator from its own hand-offs, so that
    // configuration cannot exist any more.
    let armed = Rig::with_saga(SagaTuning::default());
    assert!(
        armed.rlm().tuning().arrival_shield_ticks > 0,
        "an armed reconciler always boots with a derived shield budget"
    );

    let mut world = World::new();
    world.insert_resource(InboundBox::default());
    world.insert_resource(OutboundBox::default());
    world.insert_resource(ClockSample::default());
    let mut schedule = vd_sim::schedule::tick_schedule();
    register_orchestrator_with_store(
        &mut world,
        &mut schedule,
        &OrchestratorConfig {
            rlm: RlmTuning::default(), // the reconciler never sweeps
            ..orch_cfg(Deployment::plain(SagaTuning::default()))
        },
        Box::new(MemStore::new()),
        Box::new(MemSpawner::new(MemHub::new(), NodeId(2_000_000), 8)),
        vd_node::rlm_runtime::LaunchSeed::new(),
    );
    assert_eq!(
        world
            .resource::<RlmReconcilerRes>()
            .tuning()
            .arrival_shield_ticks,
        0,
        "and a reconciler that never reclaims anything carries no shield budget — zero, not a guess"
    );
}

/// Run the parked crossing forward, with the destination's shard truthfully reporting itself empty
/// every tick (the arriving player is held frozen and uncounted until the promote, which never comes)
/// and nobody else demanding it. Returns whether the destination was reaped.
fn run_until_reap_or(rig: &mut Rig, ticks: u32) -> bool {
    for _ in 0..ticks {
        let e = demand(&planet_coord(), DemandVerb::Empty, rig.now());
        rig.tick(vec![e]);
        if rig.rlm().teardowns_reaped == 1 {
            return true;
        }
    }
    false
}

/// The window in which an unshielded destination is reclaimed: the drain plus the teardown cooldown,
/// with room for the empty report to come. Derived from the same tuning the orchestrator runs. ★ CORRECTED by F8-17b
/// (rule (m); the step 1 plan's §3.128): the room is one beat, because a realm says once in a beat that it is empty. Before,
/// it was the grace of such a word. That is how long a word counts, and no wait: the first word counts in its own tick.
fn reclaim_window_ticks() -> u32 {
    let t = RlmTuning::cloud(20);
    (t.teardown_drain_ticks + t.teardown_cooldown_ticks + t.look_again_ticks() + 5) as u32
}

#[test]
fn a_stalled_promote_shields_the_dest_realm_from_the_reap() {
    // SLICE 9a — the inversion of the 8a reproduction. The identical fixture that reaped the planet out
    // from under an arriving player now holds it, because the orchestrator's own list of in-progress
    // hand-offs says somebody is on their way there.
    let mut rig = crossing_parked_with_no_cover();
    // STATE THE MARGIN, DON'T ASSUME IT. The previous protection for a landing realm was a timing
    // margin nobody had written down, which is how it went unnoticed that it had stopped covering the
    // last step. So the relationship this test depends on — the shield's budget outlasting the window
    // that would otherwise reclaim the realm — is asserted here rather than left implicit.
    assert!(
        u64::from(reclaim_window_ticks()) < rig.rlm().tuning().arrival_shield_ticks,
        "the fixture only means anything if the shield outlasts the reclaim window: window {}, shield {}",
        reclaim_window_ticks(),
        rig.rlm().tuning().arrival_shield_ticks
    );
    assert!(
        !run_until_reap_or(&mut rig, reclaim_window_ticks()),
        "the planet a committed player is arriving at survives the whole window that used to reclaim it"
    );
    assert!(
        rig.realm_head(TO_REALM).is_some(),
        "its head is intact — there is somewhere to land"
    );
    assert!(
        rig.realm_head(FROM_REALM).is_some(),
        "and so is its PARENT's: the arrival is a reason to WANT the realm, and a want flows up the \
         whole chain — otherwise the player lands on a planet whose star system just shut down"
    );
    assert_eq!(
        rig.saga_states().len(),
        1,
        "the crossing is still live and still waiting — the shield holds while it does"
    );
    assert!(
        rig.rlm().arrival_shield_vetoes > 0,
        "and the shield is COUNTED BY NAME while it is the only thing holding the realm up"
    );
    assert_eq!(
        rig.rlm().arrivals_shield_expired,
        0,
        "nothing has been abandoned — the hand-off is still inside its budget"
    );
}

#[test]
fn the_mutation_control_the_reap_reappears_when_the_shield_cannot_cover_the_window() {
    // THE CONTROL, and the slice is invalid without it. Same fixture, same order of events, ONE input
    // changed: a transfer budget so small that the shield's derived leak bound cannot span the reclaim
    // window. If the reap does NOT come back, the test above is passing for some reason other than the
    // shield and proves nothing. This arc has already produced one vacuous test and inherited another.
    let mut rig = crossing_parked_after_commit_with(
        SagaTuning {
            // The DESTRUCTIVE deadline is left healthy — shrinking that aborts the crossing before it
            // ever commits, which would change the scenario instead of controlling it. Only the cheap
            // re-drive budget is shrunk, and the shield's bound is derived from it.
            redrive_deadline_ticks: 1,
            abort_deadline_ticks: 24,
        },
        false,
    );
    assert!(
        run_until_reap_or(&mut rig, reclaim_window_ticks() * 4),
        "with a shield too short to cover the window the destination is reaped again — so the shield \
         is what saved it in the test above"
    );
    assert_eq!(
        rig.realm_head(TO_REALM),
        None,
        "the head is revoked, exactly as it was before the fix"
    );
    assert_eq!(
        rig.rlm().arrivals_shield_expired,
        1,
        "and the abandonment is LOUD and counted — exactly once for the one wedged hand-off, not once \
         per sweep forever"
    );
}

#[test]
fn the_shield_is_a_leak_bound_not_a_licence_to_pin_a_realm_forever() {
    // The deliberate failure mode: a hand-off that is wedged rather than slow eventually loses its
    // protection, the realm is reclaimed, and the subject falls back to the orphan recovery that
    // already exists. The alternative — pin the realm forever — leaks one live realm per wedged
    // hand-off, which does not survive contact with a hundred thousand players.
    let mut rig = crossing_parked_with_no_cover();
    assert!(
        run_until_reap_or(&mut rig, 2_000),
        "the shield is bounded: a permanently stuck hand-off cannot hold a realm indefinitely"
    );
    assert_eq!(rig.rlm().arrivals_shield_expired, 1);
}

#[test]
fn the_dest_realm_head_is_never_in_transfer_during_a_crossing() {
    // The executable retirement of "the mid-transfer clause already shields a landing realm". `Rig::tick`
    // asserts it on every tick of the crossing; this test names the belief and drives the phases that
    // would have to set it. The lock is taken on the PLAYER's key and cleared by the commit CAS.
    let rig = crossing_parked_after_commit();
    assert_eq!(
        rig.realm_head(TO_REALM)
            .expect("the planet is still alive at this point")
            .in_transfer,
        None,
        "no phase of a real crossing ever locks the destination realm's directory key"
    );
    assert_eq!(
        rig.world
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .expect("the player has a record")
            .in_transfer,
        None,
        "even the PLAYER's lock is cleared at the commit CAS — so nothing is locked post-commit, which \
         is exactly the window the arrival race lives in"
    );
}

#[test]
fn a_healthy_crossing_keeps_the_planet_alive_all_the_way_to_done() {
    // The control: the SAME fixture with the promote delivered settles cleanly and never reaps. This is
    // what makes the failing test above a race rather than a broken fixture.
    let mut rig = crossing_parked_after_commit();
    rig.tick(vec![promote_ack()]);
    rig.tick(vec![ack(TransferControlAck::DeliveredToObservers {
        transfer: XFER,
    })]);
    rig.tick(vec![ack(TransferControlAck::Released { transfer: XFER })]);
    assert_eq!(
        rig.saga_states(),
        Vec::<String>::new(),
        "the crossing completed and tombstoned"
    );
    // The player now lives on the planet, so its shard reports the planet OCCUPIED (a KeepAlive, which
    // is what an occupied realm's own AoI emits) — and it is never reaped.
    for _ in 0..200 {
        let d = demand(&planet_coord(), DemandVerb::KeepAlive, rig.now());
        rig.tick(vec![d]);
    }
    assert_eq!(
        rig.rlm().teardowns_reaped,
        0,
        "an arrived-and-settled player keeps their planet alive"
    );
    assert!(
        rig.realm_head(TO_REALM).is_some(),
        "the planet is still running under the arrived player"
    );
}

// ---- ★ F7-7: a hand-over that waits for the owner of its thing's realm wants that realm alive -----------------------

/// ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 4, gates 3 and 4): a crossing from the system into the planet,
/// parked after its commit, with its flushed place in the planet's own frame, and the planet wanted once at the
/// settle's first tick (no other demand and no empty report follows).
fn crossing_into_a_planet_visited_once() -> Rig {
    crossing_parked(
        SagaTuning::default(),
        Cover::Once,
        source_flush_in(FrameRef::PlanetCentered {
            planet_seed: PLANET_SEED,
        }),
    )
}

/// One notice of the orchestrator's transport: a send toward the planet's shard could not be delivered (the rig's
/// liveness latches a death at the first notice).
fn dest_unreachable() -> Inbound {
    Inbound::NodeUnreachable {
        to: DEST,
        class: MsgClass::Saga,
        undelivered: MsgId(0),
    }
}

/// The longest wait, in ticks after the latch, for the reconciler to ask the spawner for the planet again.
const SPIN_MOST_TICKS: u64 = 3;

/// The longest wait, in ticks after the latch, for the hand-over to re-home the player to the planet's new shard.
const REHOME_MOST_TICKS: u64 = 48;

/// What the planet's death leads to: the tick of the spin-up and the tick of the re-home, each counted from the latch, or
/// from the last tick before the word that its process ended (F8-14c).
#[derive(Debug, PartialEq, Eq)]
struct AfterTheDeath {
    spin: Option<u64>,
    rehome: Option<u64>,
}

/// The planet's shard dies: one notice latches it at tick L (no frame comes from it after L, as before). Then the rig
/// runs [`REHOME_MOST_TICKS`] ticks with no frame. When the reconciler mints a node for the planet, the node registers
/// the planet's head at once (modelled as a booted shard's grant, at fence 2, past the reaped head's fence 1). Returns
/// the ticks after L of the spin-up and of the re-home to the minted node (the player's record names it, and the
/// hand-over waits in `Promoting` with it as its re-home's target).
fn the_planet_dies(rig: &mut Rig) -> AfterTheDeath {
    let spins = rig.rlm().spins_requested;
    rig.tick(vec![dest_unreachable()]);
    after_the_death(rig, spins, REHOME_MOST_TICKS)
}

/// The `ticks` ticks after the planet's death, with no frame: `spins` spin-ups were asked for before it.
fn after_the_death(rig: &mut Rig, spins: u64, ticks: u64) -> AfterTheDeath {
    let since = rig.now().0;
    let mut after = AfterTheDeath {
        spin: None,
        rehome: None,
    };
    let mut minted = None;
    for _ in 0..ticks {
        rig.tick(vec![]);
        let at = rig.now().0 - since;
        if (after.spin.is_none()) & (rig.rlm().spins_requested > spins) {
            after.spin = Some(at);
            let node = *rig
                .rlm()
                .live_nodes_seen()
                .first()
                .expect("the spawner minted a node for the planet");
            rig.grant(DirectoryKey::Realm(TO_REALM), node, Fence(2));
            minted = Some(node);
        }
        let record = rig
            .world
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .map(|r| r.authority);
        let waits = minted.is_some_and(|node| {
            rig.saga_states().iter().any(|s| {
                s.starts_with("Promoting") & s.contains(&format!("rehome_target: Some({node:?})"))
            })
        });
        if (after.rehome.is_none())
            & minted.is_some_and(|node| record == Some(AuthorityRef::Shard(node)))
            & waits
        {
            after.rehome = Some(at);
        }
    }
    after
}

/// ★ G-DEST-DIES-LATE (F7-7; ruling PH72; the step 1 plan's §3.102 item 4, gate 3; written before its run): the planet's
/// shard dies when the hand-over's arrival shield has expired. Required: (i) within [`SPIN_MOST_TICKS`] of the latch
/// the reconciler asks the spawner for the planet again (`spins_requested` grows by 1); (ii) within
/// [`REHOME_MOST_TICKS`] of the latch the hand-over re-homes the player to the minted node. PREDICTED on `5db556c5`:
/// FAILS at (i) (no spin-up: the planet is not wanted at the latch, so its dead head is force-reaped and its cell
/// retired) and so at (ii) (no owner of the planet: the hand-over gives `Timeout` at each deadline).
///
/// **Example.** A player walks from the star system into its planet, the promote is late, and the planet's computer
/// dies 3 s after the hand-over began. The orchestrator starts the planet again on a new computer, and the player lands
/// there from the bytes and the place that the star system flushed.
#[test]
fn g_dest_dies_late_a_waiting_hand_over_starts_its_dead_realm_again() {
    let mut rig = crossing_into_a_planet_visited_once();
    for _ in 0..200 {
        if rig.rlm().arrivals_shield_expired == 1 {
            break;
        }
        rig.tick(vec![]);
    }
    assert_eq!(
        (rig.rlm().arrivals_shield_expired, rig.rlm().spins_requested),
        (1, 0),
        "the fixture: the shield expired, and nothing has started the planet yet"
    );
    let after = the_planet_dies(&mut rig);
    println!(
        "  reading [G-DEST-DIES-LATE]: {after:?}; the wait gauge {}, the force-reaps {}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().force_reaps
    );
    let spin_ok = after.spin.is_some_and(|t| t <= SPIN_MOST_TICKS);
    let rehome_ok = after.rehome.is_some_and(|t| t <= REHOME_MOST_TICKS);
    assert_eq!(
        (spin_ok, rehome_ok),
        (true, true),
        "[G-DEST-DIES-LATE] (i) the spin-up and (ii) the re-home, each in its bound: {after:?}; the wait gauge {}, \
         the force-reaps {}, the hand-overs {:?}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().force_reaps,
        rig.saga_states()
    );
}

/// ★ G-DEST-DIES-EARLY (F7-7; ruling PH72; the step 1 plan's §3.102 item 4, gate 4; written before its run): gate 3 with
/// the death 2 ticks after the hand-over parks (inside the shield's age). Required: as gate 3. PREDICTED on `5db556c5`:
/// PASSES (arm C, the shield, wants the planet at the latch).
///
/// **Example.** A player walks from the star system into its planet, and the planet's computer dies right after the
/// commit. The orchestrator starts the planet again on a new computer, and the player lands there.
#[test]
fn g_dest_dies_early_the_shield_starts_the_dead_realm_again() {
    let mut rig = crossing_into_a_planet_visited_once();
    rig.tick(vec![]);
    rig.tick(vec![]);
    assert_eq!(
        (rig.rlm().arrivals_shield_expired, rig.rlm().spins_requested),
        (0, 0),
        "the fixture: the shield holds, and nothing has started the planet yet"
    );
    let after = the_planet_dies(&mut rig);
    println!(
        "  reading [G-DEST-DIES-EARLY]: {after:?}; the wait gauge {}, the force-reaps {}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().force_reaps
    );
    let spin_ok = after.spin.is_some_and(|t| t <= SPIN_MOST_TICKS);
    let rehome_ok = after.rehome.is_some_and(|t| t <= REHOME_MOST_TICKS);
    assert_eq!(
        (spin_ok, rehome_ok),
        (true, true),
        "[G-DEST-DIES-EARLY] (i) the spin-up and (ii) the re-home, each in its bound: {after:?}; the wait gauge {}, \
         the force-reaps {}, the hand-overs {:?}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().force_reaps,
        rig.saga_states()
    );
}

/// The longest wait, in ticks after the end of the planet's process, for the re-home to its next shard: the hand-over's
/// deadline falls each 8 ticks, its abort budget is 24 ticks from the first deadline that reads the end, and the first tick
/// after the end hears the word.
const REHOME_AFTER_AN_END_MOST_TICKS: u64 = 8 + 24 + 1;

/// ★ F8-14c, GATE 5, G-ENDED-DEST (ruling PH83; the step 1 plan's §3.117 item 4; written before its run): the orchestrator
/// runs D-3's shipped cloud set, its launcher started the planet's shard itself, and that shard's process ends right after
/// the hand-over parks past its commit. No message to it fails first. Required: (i) within [`SPIN_MOST_TICKS`] of the end
/// the planet starts again; (ii) within [`REHOME_AFTER_AN_END_MOST_TICKS`] of the end the hand-over re-homes the player to
/// the planet's next shard. PREDICTED before its run: the start in the first tick and the re-home in tick 32 (the deadlines
/// fall 8, 16, 24 and 32 ticks after the end). PREDICTED on the code before F8-14c: (i) PASSES; (ii) FAILS, in tick 152
/// (the word of the end latched the shard in tick 8, and the re-home waited for D-3's horizon of 140 ticks).
///
/// **Example.** A player walks from the star system into its planet, and the planet's computer crashes in that second. The
/// planet starts again at once, and the player stands on it after a second and a half. Before, it was after 7.6 seconds.
#[test]
fn g_ended_dest_a_crash_of_a_started_shard_is_no_wait_for_a_cut_link() {
    let mut rig = Rig::deployed(Deployment::cloud());
    rig.tick(vec![]);
    rig.grant(DirectoryKey::Realm(FROM_REALM), SOURCE, Fence(1));
    let wanted = demand(&planet_coord(), DemandVerb::KeepAlive, rig.now());
    rig.tick(vec![wanted]);
    let place = FrameRef::PlanetCentered {
        planet_seed: PLANET_SEED,
    };
    let mut rig = crossing_on(rig, Cover::Once, source_flush_in(place));
    let started: Vec<NodeId> = rig.rlm().live_nodes_seen().iter().copied().collect();
    assert_eq!(
        (started, rig.rlm().spins_requested),
        (vec![DEST], 1),
        "the fixture: the launcher started the planet's shard, and the hand-over waits for it"
    );
    rig.spawner.crash(DEST);
    let after = after_the_death(&mut rig, 1, 200);
    println!("  reading [G-ENDED-DEST]: {after:?}");
    let spin_ok = after.spin.is_some_and(|t| t <= SPIN_MOST_TICKS);
    let rehome_ok = after
        .rehome
        .is_some_and(|t| t <= REHOME_AFTER_AN_END_MOST_TICKS);
    assert_eq!(
        (spin_ok, rehome_ok),
        (true, true),
        "[G-ENDED-DEST] (i) the planet's next start and (ii) the re-home to it, each in its bound: {after:?}; the \
         hand-overs {:?}",
        rig.saga_states()
    );
}

// ---- ★ F7-8: the force-reap of a dead holder's realm takes each other key of that holder with it -------------------

/// The key of a hull that is parked on the planet.
fn parked_hull() -> DirectoryKey {
    DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, 9, 0))
}

/// The fence of the parked hull's lease at the planet's shard (the hull's berth row holds it after its re-stamp).
const HULL_FENCE: u64 = 5;

/// A key's head: its holder and its fence, or `None` with no record.
type Head = Option<(AuthorityRef, Fence)>;

/// Where `key`'s head is: its holder and its fence, or `None` with no record.
fn head_of(rig: &Rig, key: DirectoryKey) -> Head {
    rig.world
        .resource::<DirectoryRes>()
        .0
        .head(key)
        .map(|r| (r.authority, r.fence))
}

/// The system's shard demands the planet (its area of interest), as at each tick of the fixture.
fn keep_the_planet(rig: &Rig) -> Vec<Inbound> {
    vec![demand(&planet_coord(), DemandVerb::KeepAlive, rig.now())]
}

/// ★ F7-8 (ruling PH73; the step 1 plan's §3.103 item 4, gate 4): the planet's shard (DEST, a node under the spawner's
/// band: an anchor) holds the planet's head and the parked hull's key, and the system's shard demands the planet at each
/// tick, through a settle past the planet's dwell.
fn a_planet_with_a_parked_hull() -> Rig {
    let mut rig = Rig::with_saga(SagaTuning::default());
    rig.tick(vec![]);
    rig.grant(DirectoryKey::Realm(FROM_REALM), SOURCE, Fence(1));
    rig.grant(DirectoryKey::Realm(TO_REALM), DEST, Fence(1));
    rig.grant(parked_hull(), DEST, Fence(HULL_FENCE));
    let settle = RlmTuning::cloud(20).min_dwell_ticks() + 5;
    for _ in 0..settle {
        let frames = keep_the_planet(&rig);
        rig.tick(frames);
    }
    rig
}

/// ★ G-KK-REMINT (F7-8; ruling PH73; the step 1 plan's §3.103 item 4, gate 4; written before its run): the planet's
/// shard dies, and one notice latches it. Required: (i) within [`SPIN_MOST_TICKS`] of the latch the reconciler asks the
/// spawner for the planet again; (ii) at that tick the parked hull's key has no record; (iii) the minted node registers
/// the planet's head (F7-7's model of a booted shard) and asks for the hull's key at `GENESIS.next()` through the
/// directory's own service; after that tick the hull's head names the minted node at a fence past [`HULL_FENCE`].
/// PREDICTED on `4fca3082`: (i) PASSES; (ii) and (iii) FAIL (the key names DEST at fence 5, and the request is refused).
///
/// **Example.** The planet's computer, which the launcher did not start, dies with a hull parked on the planet. The
/// orchestrator starts the planet on a new computer, which re-plants the hull from the planet's file and takes its key.
#[test]
fn g_kk_remint_the_dead_anchors_hull_goes_with_its_realm() {
    let mut rig = a_planet_with_a_parked_hull();
    let spins = rig.rlm().spins_requested;
    let mut frames = keep_the_planet(&rig);
    frames.push(dest_unreachable());
    rig.tick(frames);
    let latch = rig.now().0;
    let mut spin: Option<(u64, NodeId, Head)> = None;
    for _ in 0..REHOME_MOST_TICKS {
        if spin.is_some() {
            break;
        }
        let frames = keep_the_planet(&rig);
        rig.tick(frames);
        if rig.rlm().spins_requested > spins {
            let node = *rig
                .rlm()
                .live_nodes_seen()
                .first()
                .expect("the spawner minted a node for the planet");
            spin = Some((rig.now().0 - latch, node, head_of(&rig, parked_hull())));
        }
    }
    let (at, node, hull_at_spin) =
        spin.expect("[G-KK-REMINT] (i) the reconciler asked the spawner for the planet again");
    rig.grant(DirectoryKey::Realm(TO_REALM), node, Fence(2));
    let ask = wire(
        node,
        &InterShardFlow::Directory(DirectoryOp::LeaseGrant {
            key: parked_hull(),
            owner: AuthorityRef::Shard(node),
            fence: Fence::GENESIS.next(),
        }),
    );
    let mut frames = keep_the_planet(&rig);
    frames.push(ask);
    rig.tick(frames);
    let hull_after = head_of(&rig, parked_hull());
    println!(
        "  reading [G-KK-REMINT]: the spin {at} ticks after the latch; the hull's head at the spin {hull_at_spin:?}; \
         after the minted node's request {hull_after:?}; the force-reaps {}, the keys revoked with them {}",
        rig.rlm().force_reaps,
        rig.rlm().force_reap_keys_revoked
    );
    let past = hull_after.is_some_and(|(owner, fence)| {
        (owner == AuthorityRef::Shard(node)) & (fence > Fence(HULL_FENCE))
    });
    assert_eq!(
        (at <= SPIN_MOST_TICKS, hull_at_spin, past),
        (true, None, true),
        "[G-KK-REMINT] (i) the spin-up in its bound, (ii) the hull's key at the spin, (iii) the minted node holds the \
         hull's key past fence {HULL_FENCE}: the spin {at}, the head at the spin {hull_at_spin:?}, after {hull_after:?}"
    );
}

// ---- ★ F8-12: the cell of a waited realm after an orchestrator's restart --------------------------------------------

/// The shard of the planet's sibling (another planet of the same system), alive through gate 6.
const SIBLING: NodeId = NodeId(50);

/// The seed of the planet's sibling.
const SIBLING_SEED: u64 = 3;

/// The system's own lineage, [S1].
fn system_coord() -> RealmCoord {
    RealmCoord::from_path(RealmPath::from_levels(vec![RealmLevel::new(
        RealmKindTag::System,
        SYSTEM_SEED,
    )]))
    .expect("a one-level path has a leaf")
}

/// The sibling planet's lineage, [S1, P3].
fn sibling_coord() -> RealmCoord {
    system_coord().child(RealmLevel::new(RealmKindTag::Planet, SIBLING_SEED))
}

/// One notice of the orchestrator's transport: a send toward the system's shard could not be delivered.
fn source_unreachable() -> Inbound {
    Inbound::NodeUnreachable {
        to: SOURCE,
        class: MsgClass::Saga,
        undelivered: MsgId(1),
    }
}

/// The paths of the reconciler's cells, in the ledger's order.
fn cells(rig: &Rig) -> Vec<RealmPath> {
    rig.rlm()
        .ledger()
        .iter()
        .map(|(path, _)| path.clone())
        .collect()
}

/// F7-7's gate 3 up to the end of the shield: the crossing from the system into the planet waits in `Promoting`, with
/// its flushed place in the planet's frame, and nothing has started the planet yet.
fn waiting_past_the_shield() -> Rig {
    let mut rig = crossing_into_a_planet_visited_once();
    for _ in 0..200 {
        if rig.rlm().arrivals_shield_expired == 1 {
            break;
        }
        rig.tick(vec![]);
    }
    assert_eq!(
        (rig.rlm().arrivals_shield_expired, rig.rlm().spins_requested),
        (1, 0),
        "the fixture: the shield expired, and nothing has started the planet yet"
    );
    rig
}

/// ★ G-RESTART-WAIT (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 5; written before its run): F7-7's
/// gate 3 up to the end of the shield, then THE ORCHESTRATOR RESTARTS on its store. Its first tick resumes the clock at
/// the ceiling; at the next tick the live system reports `Empty` once ([S1]). Then the planet's shard dies (one notice
/// latches it, as [`the_planet_dies`]). Required: (i) within [`SPIN_MOST_TICKS`] of the latch the reconciler asks the
/// spawner for the planet; (ii) within [`REHOME_MOST_TICKS`] of the latch the hand-over re-homes the player to the
/// minted node. PREDICTED on `f34b7f44` with the scaffold: FAILS at (i) (the planet has no cell after the restart, so
/// nothing starts it) and so at (ii).
///
/// **Example.** A player walks from the star system into its planet and waits for the promote, and the orchestrator
/// restarts. Then the planet's computer dies. The orchestrator starts the planet again on a new computer, and the
/// player lands there.
#[test]
fn g_restart_wait_a_waited_realm_starts_again_after_the_orchestrators_restart() {
    let mut rig = waiting_past_the_shield();
    rig.restart();
    rig.tick(vec![]);
    let report = demand(&system_coord(), DemandVerb::Empty, rig.now());
    rig.tick(vec![report]);
    assert_eq!(
        (cells(&rig), rig.saga_states().len()),
        (vec![system_coord().path().clone()], 1),
        "the fixture: after the restart the ledger names the system alone, and the hand-over is open"
    );
    let after = the_planet_dies(&mut rig);
    println!(
        "  reading [G-RESTART-WAIT]: {after:?}; the wait gauge {}, the cells made {}, unnamed {}, the force-reaps {}, \
         the cells {:?}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().want_cells_made,
        rig.rlm().want_cells_unnamed,
        rig.rlm().force_reaps,
        cells(&rig)
    );
    let spin_ok = after.spin.is_some_and(|t| t <= SPIN_MOST_TICKS);
    let rehome_ok = after.rehome.is_some_and(|t| t <= REHOME_MOST_TICKS);
    assert_eq!(
        (spin_ok, rehome_ok),
        (true, true),
        "[G-RESTART-WAIT] (i) the spin-up and (ii) the re-home, each in its bound: {after:?}; the hand-overs {:?}",
        rig.saga_states()
    );
}

/// ★ F8-12 (§3.111 item 4, gate 6): the system's shard and the planet's shard die: one notice latches each in one tick,
/// L. Each node that the reconciler mints registers its realm's head at once (fence 2), the system's on a node of the
/// profile `System` and the planet's on one of the profile `Planet` (the spawner's own record). Returns the ticks after
/// L at which both spins were seen and at which the hand-over re-homed the player to the planet's minted node.
fn the_system_and_the_planet_die(rig: &mut Rig) -> AfterTheDeath {
    let spins = rig.rlm().spins_requested;
    rig.tick(vec![dest_unreachable(), source_unreachable()]);
    let latch = rig.now().0;
    let mut after = AfterTheDeath {
        spin: None,
        rehome: None,
    };
    let mut planet_node = None;
    let mut registered: Vec<NodeId> = Vec::new();
    for _ in 0..REHOME_MOST_TICKS {
        rig.tick(vec![]);
        let at = rig.now().0 - latch;
        let minted = rig.spawner.live();
        for (node, (profile, _)) in &minted {
            if registered.contains(node) {
                continue;
            }
            registered.push(*node);
            let realm = if *profile == vd_core::taxonomy::ProfileKind::System {
                FROM_REALM
            } else {
                planet_node = Some(*node);
                TO_REALM
            };
            rig.grant(DirectoryKey::Realm(realm), *node, Fence(2));
        }
        let profiles: Vec<vd_core::taxonomy::ProfileKind> =
            minted.values().map(|(profile, _)| *profile).collect();
        let both = (rig.rlm().spins_requested >= spins + 2)
            & (profiles
                == vec![
                    vd_core::taxonomy::ProfileKind::System,
                    vd_core::taxonomy::ProfileKind::Planet,
                ]);
        if after.spin.is_none() & both {
            after.spin = Some(at);
        }
        let record = rig
            .world
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .map(|r| r.authority);
        let waits = planet_node.is_some_and(|node| {
            rig.saga_states().iter().any(|s| {
                s.starts_with("Promoting") & s.contains(&format!("rehome_target: Some({node:?})"))
            })
        });
        if (after.rehome.is_none())
            & planet_node.is_some_and(|node| record == Some(AuthorityRef::Shard(node)))
            & waits
        {
            after.rehome = Some(at);
        }
    }
    after
}

/// ★ G-RESTART-WAIT-BOTH (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 6; written before its run): gate 5,
/// but the system's shard dies too. A sibling planet P3 holds its head on its own live shard from before the restart;
/// after the restart it reports `Empty` once ([S1, P3]), and the system reports nothing. Then one notice latches the
/// source and one the planet's shard, in one tick. Required: (i) within [`SPIN_MOST_TICKS`] of the latches the
/// reconciler asks the spawner for the system and for the planet (two spins: a node of the profile `System` and one of
/// the profile `Planet`); (ii) once each minted node registers its realm's head, within [`REHOME_MOST_TICKS`] of the
/// latches the hand-over re-homes the player to the planet's minted node. PREDICTED on `f34b7f44` with the scaffold:
/// FAILS at (i) and so at (ii).
///
/// **Example.** A player walks from the star system into its planet, the orchestrator restarts, and then the shards of
/// the star system and of the planet die together. The orchestrator starts both again on new computers, the system
/// first, and the player lands on the planet.
#[test]
fn g_restart_wait_both_a_dead_parent_starts_again_with_its_child() {
    let mut rig = waiting_past_the_shield();
    rig.grant(
        DirectoryKey::Realm(RealmId::Planet(SIBLING_SEED)),
        SIBLING,
        Fence(1),
    );
    rig.tick(vec![]);
    rig.restart();
    rig.tick(vec![]);
    let report = demand_from(SIBLING, &sibling_coord(), DemandVerb::Empty, rig.now());
    rig.tick(vec![report]);
    assert_eq!(
        (cells(&rig), rig.saga_states().len()),
        (vec![sibling_coord().path().clone()], 1),
        "the fixture: after the restart the ledger names the sibling planet alone, and the hand-over is open"
    );
    let after = the_system_and_the_planet_die(&mut rig);
    println!(
        "  reading [G-RESTART-WAIT-BOTH]: {after:?}; the wait gauge {}, the cells made {}, unnamed {}, the force-reaps \
         {}, the spins {}, the minted {:?}, the cells {:?}",
        rig.rlm().arrival_waits_gauge,
        rig.rlm().want_cells_made,
        rig.rlm().want_cells_unnamed,
        rig.rlm().force_reaps,
        rig.rlm().spins_requested,
        rig.spawner.live(),
        cells(&rig)
    );
    let spin_ok = after.spin.is_some_and(|t| t <= SPIN_MOST_TICKS);
    let rehome_ok = after.rehome.is_some_and(|t| t <= REHOME_MOST_TICKS);
    assert_eq!(
        (spin_ok, rehome_ok),
        (true, true),
        "[G-RESTART-WAIT-BOTH] (i) the two spin-ups and (ii) the re-home, each in its bound: {after:?}; the hand-overs \
         {:?}",
        rig.saga_states()
    );
}
