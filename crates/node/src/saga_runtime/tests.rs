//! THE SAGA RUNTIME'S UNIT TIER — the assertions that were the tail of `saga_runtime.rs` until
//! the file was split, moved VERBATIM and named identically (the module path did not change: this
//! is still `saga_runtime::tests`).
//!
//! Owns: the fixtures and the assertions for every lane in the `saga_runtime` tree. It reads
//! `super::*`, so it sees the module's whole re-exported surface exactly as a caller outside the
//! crate does, plus the crate-private items the lanes share.
//!
//! Does NOT own: any production behaviour. None of this is compiled into a shipped orchestrator.

use super::*;
use crate::app::{NodeConfig, build_app};
use crate::orchestrator::DirectoryRes;
use crate::orchestrator::{OrchestratorConfig, register_orchestrator_with_store};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::MsgId;
use vd_core::entity_kind::{DurabilityClass, EntityKind};
use vd_core::glam::DVec3;
use vd_core::pose::StampedPose;
use vd_core::pose::{FrameRef, RealmId};
use vd_core::{BatchId, NodeId, TransferId};
use vd_core::{EntityId, EpochId, Fence, SessionId, UniverseTick};
use vd_sim::capability::NodeKind;
use vd_sim::capability::{CapRequest, ShardProfile};
use vd_sim::directory::DirectoryCore;
use vd_sim::directory::DirectoryTuning;
use vd_sim::io::mem::{MemHub, MemStore};
use vd_sim::io::{Inbound, MsgClass, Store};
use vd_sim::io::{ShedReason, Transport};
use vd_sim::runtime::{ClockSample, InboundBox, OutboundBox};
use vd_sim::saga::BatchHandoffPhase;
use vd_sim::saga::{self, AbortReason, LivenessTuning, SagaCtx, SagaEvent, SagaState, SagaTuning};
use vd_wire::intershard::CopyOutcome;
use vd_wire::intershard::TRANSIENT_COMPLETE_STEP;
use vd_wire::intershard::{
    CrossingRequest, DEMOTE_STEP, DemoteCmd, FLUSH_SOURCE_STEP, InterShardFlow, PROMOTE_STEP,
    PromoteCmd, RE_HOME_STEP, RE_SOLICIT_STEP, ReHomeCmd, ReHomeState, STUB_CROSSING_STEP,
    TRANSFER_SCHEMA_VERSION, TRANSIENT_ABANDON_STEP, TRANSIENT_DISCARD_STEP, TRANSIENT_DROP_STEP,
    TRANSIENT_RELEASE_STEP, TransferAck, TransferEnvelope, TransientCopy, TransientCrossingGrant,
    TransientCrossingRequest, TransientHandoff, TransitionPayload, crossing_transfer_id,
    namespaced_transfer_id,
};
use vd_wire::intershard::{GENESIS_STAY, transient_batch_id};
use vd_wire::seams::directory::AuthorityRef;
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};
use vd_wire::seams::transfer_control::TransferControlAck;
use vd_wire::seams::transfer_control::{
    PrepareReject, PrepareResult, SpatialReject, TransferControl,
};

/// ★ SLICE 2's PART 2g (the step 1 plan's §3.75): G-STORE-COUNT, and the timing reading of the deadline scan.
mod burst;

/// ★ F8-11, part A (ruling PH80; the step 1 plan's §3.110): the target of a re-home by a run of "no copy" answers
/// adopts only when the first destination is fenced.
mod fenced;

/// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 item 4 (4)): G-KEEP-RUNTIME, the destination's refusal of a loose
/// thing's batch and the keep at its source, through the orchestrator's inbox.
mod keep;

/// ★ F8-1, N9's cure (ruling PH59; the step 1 plan's §3.89): the dead-shard rules of a hand-over read the latch, past
/// D-3's reassign horizon.
mod n9;

/// ★ F7-1 (ruling PH60; the step 1 plan's §3.90): a run of "no copy" answers from a hand-over's destination lands the
/// thing from its bytes at the live owner of the realm of its flushed place.
mod no_copy;

/// ★ F8-2, N6's cure (ruling PH61; the step 1 plan's §3.91): a reaper leaves a key that a live hand-over owns, and the
/// launcher's word is a death that the hand-over reads.
mod reap_owned;

/// ★ F8-14c (ruling PH83; the step 1 plan's §3.117): a hand-over never waits for a process that ended, and the liveness
/// tracker knows nothing about one.
mod ended;

/// ★ F7-6, (rrrrr)'s cure (ruling PH71; the step 1 plan's §3.101): the directory asks a holder about a `Session` row
/// that it stopped renewing.
mod probe;

/// ★ F7-7, (dd) and (uuuuu) (ruling PH72; the step 1 plan's §3.102): a hand-over that waits for the owner of its thing's
/// realm wants that realm alive, and a missing record reads as no owner.
mod wait;

/// ★ F8-16b (ruling PH83; the step 1 plan's §3.124 part A2): the orchestrator reads its line before it judges, and a
/// deadline counts the ticks that it lived.
mod line_first;

/// ★ F8-16b (ruling PH83; the step 1 plan's §3.124 part A2): a computer that fell silent is noticed, however far apart its
/// notices come.
mod silent;

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): a loose thing's hand-over ends only where its source holds no
/// copy of it, or can hold none.
mod crate_ends;

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-10): a request whose hand-over was aborted starts nothing until its
/// source heard the abort.
mod asked;

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): the mark of a lost player locks nothing, and it goes where the
/// player is not lost.
mod mark;

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): a hand-over follows the realm that its thing goes into, not that
/// realm's old computer.
mod follows;

const FROM_REALM: RealmId = RealmId::System(7);
const TO_REALM: RealmId = RealmId::System(8);

/// A non-origin pose the source "flushes" — distinct components so a test can confirm the
/// EmitCrossing carried THIS pose (not a default).
///
/// It is ALSO what the crossing/re-home now SHIPS, bit for bit: the saga is a courier and moves no
/// numbers. There used to be a second `dest_flushed_pose()` helper here that re-expressed this pose
/// into the dest's frame with the same relabel the builders applied — a helper whose only job was to
/// agree with the bug, so it could never catch it. Assert against THIS pose directly.
fn flushed_pose() -> StampedPose {
    StampedPose::at_rest(
        FrameRef::SystemSpace { system_seed: 7 },
        DVec3::new(1.0, 2.0, 3.0),
        UniverseTick(5),
    )
}

const ORCH: NodeId = NodeId(1);
const SOURCE: NodeId = NodeId(2);
const DEST: NodeId = NodeId(3);
const GATEWAY: NodeId = NodeId(4);
const XFER: TransferId = TransferId(77);
const SESSION: SessionId = SessionId(5);

fn subject_eid() -> EntityId {
    EntityId::pack(EntityKind::Player, 1, 7, 3)
}

fn subject() -> DirectoryKey {
    DirectoryKey::Entity(subject_eid())
}

/// The wire form of one `TransferControl` command as the gateway receives it from the
/// orchestrator (full-value equality target).
fn saga_wire(cmd: TransferControl) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(&InterShardFlow::Saga(cmd))
            .expect("encode")
            .into(),
    }
}

/// ★ F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (c)): the directory's head of the subject on the wire, as the
/// gateway receives it before each release.
fn head_wire(record: Option<vd_wire::seams::directory::OwnerRecord>) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(&InterShardFlow::DirectoryReply(
            vd_wire::seams::directory::DirectoryReply::Head {
                key: subject(),
                record,
            },
        ))
        .expect("encode")
        .into(),
    }
}

/// The wire form of the ordered `Demote` as the SOURCE receives it (1d.5b.1).
fn demote_wire(new_owner_fence: Fence) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(&InterShardFlow::Demote(vd_wire::intershard::DemoteCmd {
            transfer: XFER,
            subject: subject(),
            new_owner_fence,
            step_id: vd_wire::intershard::DEMOTE_STEP,
        }))
        .expect("encode")
        .into(),
    }
}

/// The wire form of the ordered `Promote` as the DEST receives it (1d.5b.1).
fn promote_wire(new_fence: Fence) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(&InterShardFlow::Promote(vd_wire::intershard::PromoteCmd {
            transfer: XFER,
            subject: subject(),
            new_fence,
            step_id: vd_wire::intershard::PROMOTE_STEP,
            source: SOURCE,
        }))
        .expect("encode")
        .into(),
    }
}

fn ctx(class: vd_core::entity_kind::DurabilityClass, expected_fence: Fence) -> SagaCtx {
    SagaCtx {
        transfer: XFER,
        session: SESSION,
        subject: subject(),
        expected_fence,
        source: SOURCE,
        dest: DEST,
        class,
        needs_provision: false,
        from_realm: FROM_REALM,
        to_realm: TO_REALM,
        // `TO_REALM` is `System(8)` — a one-field frame, no parent needed.
        to_parent: None,
        exterior: false,
    }
}

/// A TRANSIENT batch saga ctx (D-7): the subject is THE LOOSE THING'S OWN KEY, as production's
/// `loose_ctx` builds it from the source's request (ruling PH48; the step 1 plan's §3.62 item 1.4). It
/// never enters the directory (`locks_directory_key(Transient)=false`), but the index of the live
/// hand-overs reads it (F8-2, §3.91): a realm's key here would tell a reaper that a hand-over owns
/// that realm. `expected_fence` is the dest realm-lease fence the batched go-token commits at;
/// `session` is the session-less sentinel (`SessionId::NONE`), which the transient short-path never
/// reads (D-43 #9).
fn transient_ctx(expected_fence: Fence) -> SagaCtx {
    SagaCtx {
        exterior: false,
        subject: loose_subject(),
        session: SessionId::NONE,
        ..ctx(DurabilityClass::Transient, expected_fence)
    }
}

/// The loose thing of [`transient_ctx`]: a crate of debris, never the rig's player.
fn loose_subject() -> DirectoryKey {
    DirectoryKey::Entity(EntityId::pack(EntityKind::Debris, 1, 7, 4))
}

/// The wire form of an orchestrator→shard `InterShardFlow` as the source/dest receive it (D-7b:
/// the structural drop-before-promote `TransientRelease`/`TransientDrop`/`ReleaseComplete`).
fn flow_inbound(flow: &InterShardFlow) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(flow).expect("encode").into(),
    }
}

/// ★ D10 (ruling PH48; wire minor 54): the adopt id that the rig's destination names in its acknowledgements (the
/// first id of a shard's life whose draw is the test rig's).
const DEST_ADOPT: u64 = 0x5eed_0000_0000_0001;

/// ★ D10: the promote of one copy that the orchestrator sends to a loose hand-over's destination. Example: the promote
/// of the galaxy's copy of a crate, by the id that the galaxy acknowledged.
fn promote_copy(transfer: TransferId, fence: Fence, adopt: u64) -> InterShardFlow {
    InterShardFlow::TransientPromote(TransientCopy {
        transfer,
        step_id: TRANSIENT_DROP_STEP,
        fence,
        adopt,
    })
}

/// ★ D10: the discard of one copy that the orchestrator sends to the node that acknowledged it. It carries the genesis
/// fence: no live saga names a token fence, and the destination reads no fence from a discard.
fn discard_copy(transfer: TransferId, adopt: u64) -> InterShardFlow {
    InterShardFlow::TransientDiscardCopy(TransientCopy {
        transfer,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence::GENESIS,
        adopt,
    })
}

/// A `TransientHandoff` egress the orchestrator emits (the target asserts it against `flow_inbound`).
fn handoff(
    arm: fn(TransientHandoff) -> InterShardFlow,
    step_id: u32,
    fence: Fence,
) -> InterShardFlow {
    arm(TransientHandoff {
        transfer: XFER,
        step_id,
        fence,
    })
}

/// A stepped orchestrator + a hub the test drives the saga through. The `source`/`dest`
/// endpoints receive the 1d.1 `FlushSource`/`StubCrossing` egress and let the source inject
/// its `SourceFlushed` pose reply.
struct Rig {
    hub: MemHub,
    orch: crate::app::ShardNode<vd_sim::io::mem::MemTransport>,
    gateway: vd_sim::io::mem::MemTransport,
    source: vd_sim::io::mem::MemTransport,
    dest: vd_sim::io::mem::MemTransport,
    /// D-6: the RETAINED durable store — survives a `rebuild` (the kill-9 analog), so the rebuilt
    /// orchestrator re-hydrates its in-flight sagas/directory/clock from it.
    store: MemStore,
}

/// The shared orchestrator config (so `new` + `rebuild` build the IDENTICAL orchestrator).
fn orch_config() -> OrchestratorConfig {
    OrchestratorConfig {
        epoch: EpochId(1),
        clock: crate::universe_clock::GAME,
        clock_peers: vec![],
        directory: DirectoryTuning {
            lease_ttl_ticks: 10_000,
            ..DirectoryTuning::default()
        },
        saga: SagaTuning::default(),
        liveness: LivenessTuning::default(),
        roster: BTreeMap::new(),
        rlm: vd_sim::rlm::RlmTuning::default(),
    }
}

/// A throwaway RLM spawner for the D-6 crash/recover rigs (RLM is INERT in `orch_config` ⇒ never
/// invoked; it only satisfies the `register_orchestrator_with_store` signature).
fn test_spawner() -> Box<dyn vd_sim::io::RealmSpawner + Send + Sync> {
    Box::new(vd_sim::io::mem::MemSpawner::new(
        MemHub::new(),
        NodeId(1_000_000),
        8,
    ))
}

/// HR5 — a TRACE sink so every tracing macro's lazy field closure evaluates on the paths the
/// tests drive (the Stage-A log points); without a subscriber those closures are dead regions.
fn init_test_tracing() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::level_filters::LevelFilter::TRACE)
            .with_writer(std::io::sink)
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
    });
}

impl Rig {
    fn new() -> Rig {
        let store = MemStore::new();
        Rig::on_store(store.clone(), Box::new(store))
    }

    /// As [`new`](Self::new), with the orchestrator's store stated: `written` writes into the log of `store`. Example:
    /// G-STORE-COUNT's store, which counts each operation.
    fn on_store(store: MemStore, written: Box<dyn Store + Send + Sync>) -> Rig {
        init_test_tracing();
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        // D-6: build against a RETAINED store (empty ⇒ genesis); the Rig keeps the handle so
        // `rebuild` can re-attach the SAME committed WAL to a fresh orchestrator.
        register_orchestrator_with_store(
            world,
            schedule,
            &orch_config(),
            written,
            test_spawner(),
            // RLM inert in these D-6 crash/recover rigs — no recovered launches.
            crate::rlm_runtime::LaunchSeed::new(),
        );
        let gateway = hub.register(GATEWAY, 64);
        let source = hub.register(SOURCE, 64);
        let dest = hub.register(DEST, 64);
        Rig {
            hub,
            orch,
            gateway,
            source,
            dest,
            store,
        }
    }

    /// KILL-9 + REBUILD the orchestrator (D-6): drop the World (its in-memory saga/directory/clock
    /// state is GONE), re-attach ORCH's transport on the same hub (peers reachable, in-flight queues
    /// lost), and build a FRESH orchestrator that RECOVERS from the retained durable store. The
    /// SOURCE/DEST/GATEWAY peers are untouched (only the orchestrator died).
    fn rebuild(&mut self) {
        let transport = self.hub.reregister(ORCH, 64);
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            transport,
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator_with_store(
            world,
            schedule,
            &orch_config(),
            Box::new(self.store.clone()),
            test_spawner(),
            // RLM inert in these D-6 crash/recover rigs — no recovered launches.
            crate::rlm_runtime::LaunchSeed::new(),
        );
        self.orch = orch; // the old orchestrator World is dropped here — its RAM is lost
    }

    /// Like [`rebuild`](Self::rebuild) but with a specific D-3 liveness tuning in the recover config —
    /// proves a kill-9-rebuilt orchestrator KEEPS its configured dead-vs-slow margin (not the default).
    fn rebuild_with_liveness(&mut self, liveness: LivenessTuning) {
        let transport = self.hub.reregister(ORCH, 64);
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            transport,
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator_with_store(
            world,
            schedule,
            &OrchestratorConfig {
                liveness,
                ..orch_config()
            },
            Box::new(self.store.clone()),
            test_spawner(),
            // RLM inert in these D-6 crash/recover rigs — no recovered launches.
            crate::rlm_runtime::LaunchSeed::new(),
        );
        self.orch = orch;
    }

    /// Deliver pending sends to the orchestrator, run one tick, then deliver its outbound
    /// replies/commands to the peer endpoints (pump → step → pump).
    fn settle(&mut self) {
        self.hub.pump();
        let _ = self.orch.step_tick();
        self.hub.pump();
    }

    /// Grant a directory record for the subject at `fence` (so `lock_transfer` + the CAS
    /// have something to act on), owned by the source shard.
    fn grant_subject(&mut self, fence: Fence) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                        key: subject(),
                        owner: AuthorityRef::Shard(SOURCE),
                        fence,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// Grant an ARBITRARY directory key/owner/fence through the seam (the D-alpha oracle drives
    /// multiple keys + a higher-fence owner replace; `grant_subject` is the `subject()`+SOURCE special
    /// case). Routes through `serve_directory` → `DirectoryCore::grant` like any shard request.
    fn grant_key(&mut self, key: DirectoryKey, owner: AuthorityRef, fence: Fence) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                        key,
                        owner,
                        fence,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// ★ The destination has the realm that the thing goes into (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): its words
    /// about the hand-over count only so. Each test whose destination speaks states it (RESTATED where the test is older).
    fn dest_has_its_realm(&mut self) {
        self.grant_key(
            DirectoryKey::Realm(TO_REALM),
            AuthorityRef::Shard(DEST),
            Fence(1),
        );
    }

    /// Revoke an arbitrary directory key at its exact fence (the logout / departed path; the D-alpha
    /// oracle uses it to drive the DELETE arm of the incremental reconcile).
    fn revoke_key(&mut self, key: DirectoryKey, fence: Fence) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
                        key,
                        fence,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// The SOURCE ships its pose (the reply to `FlushSource`) — the second half of the
    /// pose-before-promote gate.
    fn flush(&mut self) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::TransferAck(
                        TransferAck::SourceFlushed {
                            transfer_id: XFER,
                            step_id: FLUSH_SOURCE_STEP,
                            pose: flushed_pose(),
                            // ★ RESTATED (F8-16a, rule 18): the record holds each input that the gateway gave. (It said 0,
                            // and nobody read it.)
                            drained_seq: 42,
                            state: vec![],
                        },
                    ))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// Everything the orchestrator has sent the DEST since the last drain (the `StubCrossing`
    /// crossing egress + the ordered `Promote`).
    fn drain_dest(&mut self) -> Vec<Inbound> {
        self.dest.drain_inbound()
    }

    /// Everything the orchestrator has sent the SOURCE since the last drain (the `FlushSource`
    /// request + the ordered `Demote`).
    fn drain_source(&mut self) -> Vec<Inbound> {
        self.source.drain_inbound()
    }

    fn trigger(&mut self, ctx: SagaCtx) {
        self.orch
            .world_mut()
            .resource_mut::<SagaRuntimeRes>()
            .start_transfer(ctx, GATEWAY);
    }

    /// Deliver one gateway ack to the orchestrator and step it.
    fn ack(&mut self, ack: TransferControlAck) {
        self.gateway
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::SagaAck(ack)).expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// ★ CORRECTED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4; found by reading before the run): the DEST acks
    /// its promote of `transfer`. A `PromoteAck` comes from the destination's shard, the node that sends it in production
    /// (`on_saga_promote`), and the orchestrator now reads its sender ([`ack_moves_its_saga`]). Before, the rig sent it
    /// from the gateway's endpoint, as every other acknowledgement ([`Rig::ack`]).
    fn promote_ack(&mut self, transfer: TransferId) {
        self.dest
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::SagaAck(
                        TransferControlAck::PromoteAck { transfer },
                    ))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// The DEST acks `CopyAdopted` (D-7; ★ D10: the new arm names the copy's adopt id, [`DEST_ADOPT`]) — it now holds
    /// the batch as `Arriving`. Drives the orchestrator's D-7b adopt-before-drop `TransientRelease` egress to the
    /// source.
    fn batch_adopted(&mut self, transfer: TransferId) {
        self.dest
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                        transfer_id: transfer,
                        step_id: vd_wire::intershard::TRANSIENT_BATCH_STEP,
                        adopt: DEST_ADOPT,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// ★ D10: the acknowledgement of the copy `adopt` of `transfer`, from the DEST (`from_dest`) or from the SOURCE.
    /// Example: System 8 acknowledges the copy that its restart adopted again, or System 7's node sends an
    /// acknowledgement that no saga expects from it.
    fn copy_adopted_by(&mut self, from_dest: bool, transfer: TransferId, adopt: u64) {
        let peer = if from_dest {
            &mut self.dest
        } else {
            &mut self.source
        };
        peer.send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                    transfer_id: transfer,
                    step_id: vd_wire::intershard::TRANSIENT_BATCH_STEP,
                    adopt,
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
        self.settle();
    }

    /// ★ D10: the SOURCE's `DropApplied` of `step_id` for the hand-over `transfer` (the release's proof, or the retire's).
    fn drop_applied_of(&mut self, transfer: TransferId, step_id: u32) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::DropApplied {
                        transfer_id: transfer,
                        step_id,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// ★ D10: a loose thing's request from the DEST (`from_dest`) or from the SOURCE. Example: System 8's crate asks to
    /// cross back to System 7.
    fn transient_crossing_request_by(&mut self, from_dest: bool, req: TransientCrossingRequest) {
        let peer = if from_dest {
            &mut self.dest
        } else {
            &mut self.source
        };
        peer.send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransientCrossingRequest(req))
                    .expect("encode"),
            ),
        )
        .expect("sent");
        self.settle();
    }

    /// ★ D10: the adopt id that the live saga of `transfer` holds (`None` before an acknowledgement, and after a restart
    /// of the orchestrator).
    fn adopt_of(&mut self, transfer: TransferId) -> Option<u64> {
        self.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .sagas
            .get(&transfer)
            .expect("saga live")
            .adopt
    }

    /// A shard's `DropApplied` proof-of-apply (D-7b): `TRANSIENT_RELEASE_STEP` = the source
    /// released (gates the dest promote); `TRANSIENT_DROP_STEP` = the dest promote-confirmed
    /// (drives the source `ReleaseComplete`). The orchestrator ignores the sender, so it rides
    /// `self.source` regardless of which shard it models.
    fn drop_applied(&mut self, step_id: u32) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::DropApplied {
                        transfer_id: XFER,
                        step_id,
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// Everything the orchestrator has sent the gateway since the last drain, as raw
    /// `Inbound` (full-value equality, no destructuring — so there are no never-taken
    /// arms to leave uncovered; the codebase convention).
    fn drain_gateway(&mut self) -> Vec<Inbound> {
        self.gateway.drain_inbound()
    }

    fn subject_head(&mut self) -> vd_wire::seams::directory::OwnerRecord {
        self.orch
            .world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .expect("subject recorded")
    }

    fn live(&mut self) -> usize {
        self.orch.world_mut().resource::<SagaRuntimeRes>().live()
    }

    /// Slice 3f-B: a source shard ships a durable `CrossingRequest` (the boundary-detector egress). The
    /// orchestrator sees it as `Inbound::Wire { from: SOURCE, .. }` (the source is the transport origin).
    fn crossing_request(&mut self, req: CrossingRequest) {
        self.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::CrossingRequest(req)).expect("encode"),
                ),
            )
            .expect("sent");
        self.settle();
    }

    /// Slice 3f-C: a source shard ships a transient `TransientCrossingRequest`. The reply GRANT routes
    /// back to the transport origin (`SOURCE`), so a test drains it via [`drain_source`](Self::drain_source).
    /// The ruler switch, slice 1: a parent's request to move its hull's exterior, from `peer`.
    fn exterior_request(
        &mut self,
        req: vd_wire::intershard::ExteriorCrossingRequest,
        from_dest: bool,
    ) {
        let peer = if from_dest {
            &mut self.dest
        } else {
            &mut self.source
        };
        peer.send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::ExteriorCrossingRequest(req))
                    .expect("encode"),
            ),
        )
        .expect("sent");
        self.settle();
    }

    ///
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): the source holds the realm that the thing leaves, at the
    /// request's fence. A request of any other computer starts nothing.
    fn transient_crossing_request(&mut self, req: TransientCrossingRequest) {
        self.source_holds_the_realm_left(&req);
        self.transient_crossing_request_by(false, req);
    }

    /// ★ F8-16c: the directory names the source as the holder of the realm that `req` says its thing leaves, at the
    /// request's fence. No message goes to the source, and a record that stands already is left alone.
    fn source_holds_the_realm_left(&mut self, req: &TransientCrossingRequest) {
        let world = self.orch.world_mut();
        let now = world.resource::<ClockSample>().universe_tick;
        let dir = &mut world.resource_mut::<DirectoryRes>().0;
        let (realm, fence) = (DirectoryKey::Realm(req.from_realm), req.src_realm_fence);
        if dir.head(realm).is_none_or(|record| record.fence != fence) {
            let _ = dir.grant(realm, AuthorityRef::Shard(SOURCE), fence, now);
        }
    }

    /// The immutable ctx of the ONE live saga keyed on `transfer` — the crossing tests assert its
    /// source/dest/session/transfer are the ones the resolver latched. Panics if absent (the test's
    /// contract is that the saga started).
    fn saga_ctx(&mut self, transfer: TransferId) -> SagaCtx {
        self.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .sagas
            .get(&transfer)
            .expect("saga live")
            .ctx
    }

    /// The `SagaState` of the ONE live saga keyed on `transfer` (the D-43 #9 transient-start test
    /// asserts it is parked in `BatchHandoff{AwaitAdopt}`). Panics if absent.
    fn saga_state(&mut self, transfer: TransferId) -> SagaState {
        self.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .sagas
            .get(&transfer)
            .expect("saga live")
            .state
    }

    /// Read a `SagaRuntimeRes` counter accessor (the crossing outcome counts).
    fn count(&mut self, read: impl Fn(&SagaRuntimeRes) -> u64) -> u64 {
        read(self.orch.world_mut().resource::<SagaRuntimeRes>())
    }
}

const CROSSING_SESSION: SessionId = SessionId(9);

/// A durable `CrossingRequest` for `subject()` crossing FROM_REALM → TO_REALM at `subject_fence`,
/// carrying `CROSSING_SESSION` (the source-supplied session — 3f-A).
fn crossing_req(subject_fence: Fence) -> CrossingRequest {
    CrossingRequest {
        subject: subject(),
        from_realm: FROM_REALM,
        to_realm: TO_REALM,
        subject_fence,
        session: CROSSING_SESSION,
        attempt: 0,
        // A concrete parent so the threading through `handle_crossing_request` → `ctx.to_parent` is
        // ASSERTED (crossing_request_resolves_and_starts_the_saga). The value is arbitrary here
        // (TO_REALM=System(8) is nameable regardless); the assertion proves the field is not dropped.
        to_parent: Some(FROM_REALM),
    }
}

#[test]
fn durable_happy_path_drives_the_gateway_through_the_direct_commit() {
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle(); // process the start → PrepareSubscribe
    assert_eq!(
        rig.drain_gateway(),
        vec![saga_wire(TransferControl::PrepareSubscribe {
            transfer: XFER,
            session: SESSION,
            dest: DEST,
        })]
    );

    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    assert_eq!(
        rig.drain_gateway(),
        vec![saga_wire(TransferControl::RequestCut {
            transfer: XFER,
            session: SESSION,
        })]
    );

    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 42,
    });
    assert_eq!(
        rig.drain_gateway(),
        vec![saga_wire(TransferControl::FreezeSource {
            transfer: XFER,
            session: SESSION,
            marker_seq: 42,
            dest: DEST,
        })]
    );

    // The pose-before-promote gate: SourceFrozen alone leaves the saga in Freezing (no CAS).
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 42,
    });
    assert!(
        rig.drain_gateway().is_empty(),
        "SourceFrozen alone does not commit — the gate awaits the source flush"
    );
    // The SOURCE flushes its pose → BOTH gate conditions met → the DIRECT commit_cas wins
    // in-process → CommitAuthority is sent with the NEW fence, all in ONE tick.
    rig.flush();
    let new_fence = Fence(1).next();
    assert_eq!(
        rig.drain_gateway(),
        vec![saga_wire(TransferControl::CommitAuthority {
            transfer: XFER,
            session: SESSION,
            new_fence,
            subject: subject(),
        })]
    );
    // The entity-STATE crossing rode the SAME commit batch to the DEST, carrying the flushed
    // pose at the new authority fence (the 1d.1 deliverable, asserted end-to-end).
    assert_eq!(
        rig.drain_dest(),
        vec![Inbound::Wire {
            from: ORCH,
            class: MsgClass::Saga,
            bytes: postcard::to_allocvec(&InterShardFlow::Transfer(TransferEnvelope {
                transfer_id: XFER,
                universe_epoch: EpochId(1),
                schema_version: TRANSFER_SCHEMA_VERSION,
                fence: new_fence,
                step_id: STUB_CROSSING_STEP,
                class: DurabilityClass::Durable,
                payload: TransitionPayload::StubCrossing {
                    entity: subject_eid(),
                    from_realm: FROM_REALM,
                    to_realm: TO_REALM,
                    pose: flushed_pose(),
                    state: vec![],
                },
            }))
            .expect("encode")
            .into(),
        }],
        "the crossing reached the dest with the flushed pose at the new fence"
    );
    // The directory CAS committed: the dest now owns the subject at the new fence.
    let head = rig.subject_head();
    assert_eq!(head.authority, AuthorityRef::Shard(DEST));
    assert_eq!(head.fence, new_fence);

    // Clear the source buffer of the earlier egress (the grant DirectoryReply + the Freezing
    // FlushSource) so the next drain isolates the ordered Demote.
    let _ = rig.drain_source();

    // Committed (the route swapped) advances to Demoting and PUSHES the ordered Demote to the
    // SOURCE (the fence-enforced Owned→Frozen→Ghost, at the new owner fence) — NOT yet a release.
    rig.ack(TransferControlAck::Committed { transfer: XFER });
    assert_eq!(
        rig.drain_source(),
        vec![demote_wire(new_fence)],
        "Demoting pushes the ordered Demote to the source at the new owner fence"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "no ReleaseSubscribe before the dest is promoted + delivered (demote-before-promote)"
    );
    assert_eq!(
        rig.live(),
        1,
        "still live in Demoting, awaiting the demote-ack"
    );

    // The source acks DemoteAck (proof-of-freeze) → Promoting + the ordered Promote pushed to
    // the DEST. The demote-ack ALONE advances (breaking R1) — release is NOT yet due.
    rig.ack(TransferControlAck::DemoteAck { transfer: XFER });
    assert_eq!(
        rig.drain_dest(),
        vec![promote_wire(new_fence)],
        "the demote-ack advances to Promoting and pushes the Promote to the dest"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "promote pushed; the source sub is still held (seamless overlap)"
    );
    assert_eq!(rig.live(), 1);

    // PromoteAck alone holds; DeliveredToObservers completes the seamless gate → ReleaseSubscribe. ★ CORRECTED by F6-5
    // (ruling PH68; the step 1 plan's §3.98 item 4 (c)): the player's head goes first, on the same lane.
    rig.promote_ack(XFER);
    assert!(
        rig.drain_gateway().is_empty(),
        "promote-ack alone does not release — the delivery half is still pending"
    );
    let head = rig.subject_head();
    rig.ack(TransferControlAck::DeliveredToObservers { transfer: XFER });
    assert_eq!(
        rig.drain_gateway(),
        vec![
            head_wire(Some(head)),
            saga_wire(TransferControl::ReleaseSubscribe {
                transfer: XFER,
                session: SESSION,
                src: SOURCE,
            })
        ],
        "promote-ack AND delivery release the source sub (the seamless gate)"
    );
    assert_eq!(rig.live(), 1);

    // Released → Done → Tombstone: the tail closes, live()→0 with the subject settled at DEST.
    rig.ack(TransferControlAck::Released { transfer: XFER });
    assert_eq!(
        rig.live(),
        0,
        "the ordered demote/promote/release tail reaches Done"
    );
}

#[test]
fn early_delivery_in_demoting_is_carried_into_promoting_and_never_lost() {
    // 1d.5b.1 race fix: the gateway's standing watermark (`DeliveredToObservers`) can arrive
    // while the saga is STILL Demoting — the dest is already delivering from its autonomous
    // adopt-promote, before the source's Demote round-trip completes. The FSM LATCHES it in
    // `Demoting.dest_delivered` and carries it into `Promoting`, so the release gate can never
    // lose it (no park). This drives the full Demoting→Promoting→Releasing→Done tail end-to-end.
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.grant_subject(Fence(1));
    let new_fence = Fence(1).next();
    // Inject a live saga already in Demoting (the post-RouteSwapped entry state).
    {
        let c = ctx(DurabilityClass::Durable, Fence(1));
        let mut runtime = rig.orch.world_mut().resource_mut::<super::SagaRuntimeRes>();
        runtime.sagas.insert(
            XFER,
            LiveSaga {
                ctx: c,
                state: SagaState::Demoting {
                    new_fence,
                    dest_delivered: false,
                },
                gateway: GATEWAY,
                since: UniverseTick(0),
                flushed_pose: None,
                flushed_state: Vec::new(),
                dead_observed_since: None,
                adopt: None,
                opened: UniverseTick(0),
                no_copy: NoCopyRun::default(),
            },
        );
    }
    // Delivery arrives FIRST, while still Demoting: latched, NO Promote yet (awaiting the
    // demote-ack — demote-before-promote), NO release.
    rig.ack(TransferControlAck::DeliveredToObservers { transfer: XFER });
    assert!(
        rig.drain_dest().is_empty(),
        "no Promote while still Demoting — the demote-ack has not landed"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "no release while still Demoting"
    );
    assert_eq!(rig.live(), 1);

    // DemoteAck → Promoting (carrying the latched delivery) + the ordered Promote to the dest.
    rig.ack(TransferControlAck::DemoteAck { transfer: XFER });
    assert_eq!(
        rig.drain_dest(),
        vec![promote_wire(new_fence)],
        "the demote-ack advances to Promoting and pushes the Promote"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "delivery already counted, but the promote-ack is still pending"
    );

    // PromoteAck ALONE now completes the gate (the early delivery was carried forward) →
    // ReleaseSubscribe — proving the watermark was never lost across the Demoting→Promoting edge.
    // ★ CORRECTED by F6-5 (§3.98 item 4 (c)): the player's head goes first.
    let head = rig.subject_head();
    rig.promote_ack(XFER);
    assert_eq!(
        rig.drain_gateway(),
        vec![
            head_wire(Some(head)),
            saga_wire(TransferControl::ReleaseSubscribe {
                transfer: XFER,
                session: SESSION,
                src: SOURCE,
            })
        ],
        "the carried delivery + the promote-ack release the source sub"
    );
    rig.ack(TransferControlAck::Released { transfer: XFER });
    assert_eq!(rig.live(), 0, "the ordered tail reached Done");
}

/// ★ G-HEAD-BEFORE-RELEASE (F6-5; ruling PH68; the step 1 plan's §3.98 item 6; its prediction written before its run): THE
/// HEAD GOES WITH EACH RELEASE. Before each release of a player's hand-over, the orchestrator sends the gateway the
/// directory's head of the player, on the same saga lane, so the gateway reads the head first: (a) at the move to
/// `Releasing` (the promote's acknowledgement completes the gate), and (b) at a deadline in `Releasing` (the release
/// again). PREDICTED on `c19c2eac`: FAILS (the release alone); PASSES after the build.
///
/// **Example.** The galaxy's shard dies, the player is back in System 7 at fence 3, and the orchestrator dies before the
/// re-home's head reaches the gateway. The restored hand-over sends the head again with its release, so the gateway moves
/// the stick to System 7 before it closes any picture.
#[test]
fn g_head_before_release_the_head_goes_first_at_each_release() {
    let release = InterShardFlow::Saga(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: SESSION,
        src: SOURCE,
    });
    let on_the_saga_lane = |flow: &InterShardFlow| Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(flow).expect("encode").into(),
    };
    // (a) The move to `Releasing`.
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.grant_subject(Fence(1));
    {
        let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
        inject_saga(
            &mut runtime,
            SagaState::Promoting {
                new_fence: Fence(2),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            },
            UniverseTick(0),
        );
    }
    let head = rig.subject_head();
    let _ = rig.drain_gateway();
    rig.promote_ack(XFER);
    assert_eq!(
        rig.drain_gateway(),
        vec![
            on_the_saga_lane(&head_flow(subject(), Some(head))),
            on_the_saga_lane(&release),
        ],
        "(a) the move to `Releasing`: the head, then the release"
    );
    // (b) A deadline in `Releasing`.
    let (mut runtime, mut dir) = one_hand_over(
        SagaState::Releasing {
            new_fence: Fence(2),
        },
        Some((DEST, Fence(2), false)),
        true,
    );
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    let to_gateway: Vec<(MsgClass, InterShardFlow)> = outbox
        .0
        .iter()
        .filter(|(to, _, _, _)| *to == GATEWAY)
        .map(|(_, class, bytes, _)| (*class, postcard::from_bytes(bytes).expect("a flow")))
        .collect();
    assert_eq!(
        to_gateway,
        vec![
            (MsgClass::Saga, head_flow(subject(), dir.head(subject()))),
            (MsgClass::Saga, release),
        ],
        "(b) a deadline in `Releasing`: the head, then the release"
    );
}

#[test]
fn prepare_rejection_aborts_and_tombstones_with_typed_feedback() {
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    let _ = rig.drain_gateway();

    let reject = PrepareReject::Spatial(SpatialReject::Obstructed);
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Rejected(reject),
    });
    // The dest is torn down; the typed rejection is recorded for the client (Slice 1c).
    assert_eq!(
        rig.drain_gateway(),
        vec![saga_wire(TransferControl::AbortTransfer {
            transfer: XFER,
            session: SESSION,
        })]
    );
    assert_eq!(
        rig.orch.world_mut().resource::<SagaRuntimeRes>().rejected,
        vec![(XFER, AbortReason::PrepareRejected(reject))]
    );

    // DestAborted → terminal Aborted → tombstoned (GC'd). The player stayed on the source.
    rig.ack(TransferControlAck::Aborted { transfer: XFER });
    assert_eq!(rig.live(), 0, "terminal saga is tombstoned");
    // The subject's authority never moved (the CAS never ran): source still owns it.
    let head = rig.subject_head();
    assert_eq!(head.authority, AuthorityRef::Shard(SOURCE));
    // ✅ FLIPPED (Slice 2a, D-1): the terminal Aborted edge emits ClearTransferLock →
    // abort_clear, so the lock CLEARS — the subject can immediately re-transfer (no wedge).
    assert_eq!(
        head.in_transfer, None,
        "Slice 2a: terminal abort clears the directory lock (D-1 closed)"
    );
}

#[test]
fn cas_loss_unwinds_with_a_thaw() {
    // The saga expects Fence(1) but the directory moved to Fence(5) (someone else won) →
    // the DIRECT commit_cas LOSES → abort-with-thaw fires (the frozen source must thaw).
    let mut rig = Rig::new();
    rig.grant_subject(Fence(5));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1))); // stale expectation
    rig.settle();
    let _ = rig.drain_gateway();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 9,
    });
    let _ = rig.drain_gateway();

    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 9,
    });
    rig.flush(); // gate: both freeze + flush, so the CAS actually runs (and loses)
    // A lost CAS unwinds with the compensator chain: ThawSource then AbortTransfer.
    assert_eq!(
        rig.drain_gateway(),
        vec![
            saga_wire(TransferControl::ThawSource {
                transfer: XFER,
                session: SESSION,
            }),
            saga_wire(TransferControl::AbortTransfer {
                transfer: XFER,
                session: SESSION,
            }),
        ]
    );
    // The authority never moved (CAS lost); the dest is being torn down + source thawed.
    assert_eq!(rig.subject_head().fence, Fence(5));
    rig.ack(TransferControlAck::SourceThawed { transfer: XFER });
    rig.ack(TransferControlAck::Aborted { transfer: XFER });
    assert_eq!(rig.live(), 0);
    // ✅ FLIPPED (Slice 2a, D-1, audit CPO-2): even the CAS-LOSER's terminal abort clears the
    // lock — `abort_clear` RE-READS the head (this saga's expected fence is stale by definition,
    // so a naive `abort_cas(expected)` would lose too) and clears the lock. FENCE-NEUTRAL: the CAS
    // LOST so authority never moved off the source and no crossing was ever emitted (CasLost never
    // reaches Swapping), so the fence stays put — `directory.fence == source.entity_fence` (FENCE-9).
    let head = rig.subject_head();
    assert_eq!(
        head.in_transfer, None,
        "Slice 2a: the CAS-loser's terminal abort clears the lock via the head re-read (D-1)"
    );
    assert_eq!(
        head.fence,
        Fence(5),
        "abort_clear is fence-neutral: the source still owns at Fence(5), no spurious bump (FENCE-9)"
    );
}

#[test]
fn transient_subject_commits_via_the_go_token_not_a_cas() {
    // HR2 SHORT PATH (D-7): a Transient subject is NOT in the directory (no `grant_subject` —
    // burst isolation), takes NO lock, SKIPS Prepare/Cut/Freeze, and commits the batched go-token at
    // START. It records EXACTLY ONE go-token (G-TIER: one write per batch, never per item), NEVER a
    // per-entity CAS, NEVER a `CommitAuthority`. D-7d: the go-token commit enters the POST-COMMIT
    // `BatchHandoff` TAIL (the saga stays LIVE owning the adopt-before-drop choreography — so a
    // stranded handoff is visible to `scan_deadlines`), tombstoning only at `SourceRetired`.
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.trigger(transient_ctx(Fence(9)));
    rig.settle(); // process_starts: no lock (Transient) → start → BatchCommitting → go-token → CasWon → BatchHandoff{AwaitAdopt}

    assert_eq!(
        rig.live(),
        1,
        "the short-path transient saga enters the BatchHandoff tail (alive until the choreography completes), NOT tombstoned at commit"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "a transient drives NO gateway route-swap (no PrepareSubscribe, no CommitAuthority)"
    );
    // Exactly ONE go-token, at the dest realm-lease fence (G-TIER: one orchestrator write per batch).
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .batch_goes(),
        vec![(BatchId(XFER), Fence(9))],
        "one batched go-token recorded at the commit fence"
    );
    // D-7c G-TIER observable: ONE write (the write COUNT, not just the deduped map size).
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .batch_go_writes(),
        1,
        "one go-token WRITE per batch (the per-item-regression probe)"
    );

    // The D-7b structural drop-before-promote, driven through the orchestrator (two ordered
    // round-trips). PHASE 1 — the DEST's BatchAdopted → the orchestrator tells the SOURCE ONLY to
    // RELEASE (not a broadcast); the dest gets NOTHING yet (gated on the source's DropApplied).
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.batch_adopted(XFER);
    assert_eq!(
        rig.drain_source(),
        vec![flow_inbound(&handoff(
            InterShardFlow::TransientRelease,
            TRANSIENT_RELEASE_STEP,
            Fence(9)
        ))],
        "the source is told to RELEASE (Held→Departing) — adopt-before-drop phase 1"
    );
    assert!(
        rig.drain_dest().is_empty(),
        "the dest is NOT promoted until the source releases (no both-held window)"
    );

    // PHASE 2 — the source's DropApplied(RELEASE) → the orchestrator PROMOTES the DEST only. ★ D10: the promote
    // names the id that the destination acknowledged.
    rig.drop_applied(TRANSIENT_RELEASE_STEP);
    assert_eq!(
        rig.drain_dest(),
        vec![flow_inbound(&promote_copy(XFER, Fence(9), DEST_ADOPT))],
        "the dest is told to PROMOTE (Arriving→Held) only after the source released"
    );
    assert!(
        rig.drain_source().is_empty(),
        "no source egress on the promote step"
    );

    // PHASE 3 — the dest's PromoteProof (promote-confirm; ★ D10) → the orchestrator tells the SOURCE
    // to retire the retained Departing copy (ReleaseComplete).
    dest_promote_applied(&mut rig, XFER);
    assert_eq!(
        rig.drain_source(),
        vec![flow_inbound(&handoff(
            InterShardFlow::ReleaseComplete,
            TRANSIENT_RELEASE_STEP,
            Fence(9)
        ))],
        "the dest's promote-confirm retires the source's Departing copy"
    );
    // The saga is STILL live through the handoff (the D-7d tail) — NOT tombstoned at commit.
    assert_eq!(
        rig.live(),
        1,
        "the saga owns the handoff to its terminal (awaiting the source's retire-complete)"
    );

    // PHASE 4 (D-7d) — the source's COMPLETE ack (`on_release_complete`'s `DropApplied`(COMPLETE))
    // drives `SourceRetired` → the tail tombstones. NO further egress (the choreography is done).
    rig.drop_applied(TRANSIENT_COMPLETE_STEP);
    assert_eq!(
        rig.live(),
        0,
        "the source's retire-complete drives the BatchHandoff tail to Done (tombstoned)"
    );
    // Split (NOT `&&`) so neither short-circuit edge is an uncoverable branch (HR5).
    assert!(
        rig.drain_source().is_empty(),
        "no source egress after the handoff completes"
    );
    assert!(
        rig.drain_dest().is_empty(),
        "no dest egress after the handoff completes"
    );
}

#[test]
fn a_transient_handoff_ack_with_no_go_token_is_a_loud_noop() {
    // D-7d defensive: a `CopyAdopted` OR a `DropApplied` for a batch with NO LIVE saga (a
    // stray/duplicate, or a batch that never started / already tombstoned) emits NOTHING — a no-op,
    // never a silent drop and never a panic. Covers `deliver`'s early-return on an absent saga
    // (`runtime.sagas.get_mut` → `None`), the same idempotency that absorbs a redelivered ack after
    // the BatchHandoff tail tombstoned.
    //
    // ★ CORRECTED by D10's rules (ruling PH48; the step 1 plan's §3.62 item 6.2): an acknowledgement with no live
    // saga now gets the discard of that one copy, sent to the node that acknowledged it (D2: the hand-over ended),
    // and no promote. Example: the galaxy acknowledges a late copy of a crate's batch after the crate's saga ended;
    // the orchestrator answers with the discard of that copy.
    let mut rig = Rig::new();
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.batch_adopted(XFER); // no prior trigger → no live saga for XFER
    assert!(rig.drain_source().is_empty(), "no saga ⇒ no release");
    assert_eq!(
        rig.drain_dest(),
        vec![flow_inbound(&discard_copy(XFER, DEST_ADOPT))],
        "no saga ⇒ no promote, and the discard of the acknowledged copy"
    );
    rig.drop_applied(TRANSIENT_RELEASE_STEP); // also no saga → deliver early-returns (None arm)
    assert!(
        rig.drain_source().is_empty(),
        "a DropApplied with no go-token is a loud no-op (no source egress)"
    );
    assert!(
        rig.drain_dest().is_empty(),
        "a DropApplied with no go-token is a loud no-op (no dest egress)"
    );
}

#[test]
fn durable_saga_parked_in_committing_is_curl_visible() {
    // AAA-1: a parked saga is CURL-VISIBLE through the real admin snapshot — its transfer id, its
    // actual stuck phase, and a staleness anchor, never silently wedged. (Drives both
    // `SagaRuntimeRes::views` and `admin_snapshot`'s saga-population end to end.) D-7 moved this
    // OFF the old transient-park vehicle: a DURABLE saga whose direct CAS is starved (the granted
    // fence races ahead so the CAS would lose) is the wrong vehicle; instead we hold a durable
    // saga in `Demoting` awaiting its `DemoteAck` — a genuine post-commit park.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 3,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 3,
    });
    rig.flush(); // both gate conditions → the DIRECT CAS wins → Swapping
    rig.ack(TransferControlAck::Committed { transfer: XFER }); // → Demoting (parked, awaiting DemoteAck)
    let _ = (rig.drain_gateway(), rig.drain_source());
    assert_eq!(rig.live(), 1);

    let snap = crate::orchestrator::admin_snapshot(rig.orch.world_mut(), 0);
    assert_eq!(snap.sagas.len(), 1);
    assert_eq!(snap.sagas[0].transfer, XFER.to_string());
    // The operator sees the REAL parked phase with its fields (the post-CAS authority fence),
    // not a placeholder. Exact equality (no `assert!`-message format arm — HR5 discipline).
    assert_eq!(
        snap.sagas[0].state,
        "Demoting { new_fence: Fence(2), dest_delivered: false }"
    );
    // `since` was set when the saga last advanced and is bounded by the clock.
    assert!(snap.sagas[0].since.0 <= snap.universe_tick);
}

#[test]
fn orchestrator_rehydrates_an_in_flight_durable_saga_across_a_kill_9() {
    // D-6 HEADLINE: a durable saga in flight (Demoting, POST-commit) SURVIVES an orchestrator kill-9.
    // The rebuilt orchestrator re-hydrates it from the durable WAL (NOT vaporized) and the existing
    // Slice-2a Timeout producer re-drives it FORWARD (re-emits the ordered Demote) — never-vanish
    // holds across a restart. Anti-theater: the `rebuild` drops the in-memory World, so the saga can
    // only survive via the durable Store (a no-persist orchestrator would lose it = `live() == 0`).
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    // ★ F6-2 (ruling PH56): the player's session stands (its client is connected), as the gateway's login grants it in
    // the cluster; else the first deadline after the rebuild ends the hand-over (G-SESSION-ENDED).
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 3,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 3,
    });
    rig.flush(); // both gate conditions → the DIRECT CAS wins → Swapping (durable at the barrier)
    rig.ack(TransferControlAck::Committed { transfer: XFER }); // → Demoting (durable at the barrier)
    let _ = (rig.drain_gateway(), rig.drain_source());
    assert_eq!(rig.live(), 1, "the saga is live in Demoting pre-crash");
    let before = crate::orchestrator::admin_snapshot(rig.orch.world_mut(), 0);
    // Static message (no `{}` format arg — a lazily-evaluated arg is an uncoverable region when the
    // assert passes, HR5); the `starts_with` IS the always-evaluated condition.
    assert!(
        before.sagas[0].state.starts_with("Demoting"),
        "pre-crash state is Demoting"
    );

    // KILL-9 + REBUILD: the in-memory saga set dies with the World; the rebuilt orchestrator RECOVERS
    // its in-flight saga + the committed directory + the clock from the retained WAL.
    rig.rebuild();
    assert_eq!(
        rig.live(),
        1,
        "the in-flight saga SURVIVED the orchestrator kill-9 (re-hydrated from the WAL, not vanished)"
    );
    let after = crate::orchestrator::admin_snapshot(rig.orch.world_mut(), 0);
    assert!(
        after.sagas[0].state.starts_with("Demoting"),
        "re-hydrated at the SAME quiescent phase (Demoting)"
    );
    // The directory survived too: the subject's authority committed to the DEST at the CAS fence.
    let head = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(subject())
        .expect("the subject's directory record re-hydrated");
    assert_eq!(head.authority, AuthorityRef::Shard(DEST));
    assert_eq!(
        head.fence,
        Fence(2),
        "the committed CAS fence survived the crash"
    );

    // RE-DRIVE: the recovered saga's `since` is armed, so the first post-restart tick fires
    // `scan_deadlines` → Demoting+Timeout re-emits the ordered Demote to the SOURCE (forward-only,
    // the SAME proven producer — no new recovery path). Proves the transfer makes progress post-crash.
    let _ = rig.drain_source();
    rig.settle();
    assert!(
        rig.drain_source().contains(&demote_wire(Fence(2))),
        "the rebuilt orchestrator re-drove the in-flight transfer forward (re-emitted the Demote)"
    );
}

#[test]
fn orchestrator_rehydrates_a_transient_go_token_across_a_kill_9() {
    // D-6 (transient arm): an in-flight transient batch's go-token + its `BatchHandoff` saga survive
    // an orchestrator kill-9. The WAL carries the go-token as ONE record per batch, so rehydrate
    // restores `batch_go_writes` from the map LEN — the G-TIER decouple is preserved on restart, NOT
    // re-driven through the `+= 1` (a regression that re-incremented would read N here, not 1).
    let mut rig = Rig::new();
    rig.trigger(transient_ctx(Fence(9)));
    rig.settle(); // BatchCommitting → the go-token commits (persisted) → BatchHandoff{AwaitAdopt}
    {
        let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
        assert_eq!(
            runtime.live(),
            1,
            "the transient saga is live in the BatchHandoff tail pre-crash"
        );
        assert_eq!(runtime.batch_goes(), vec![(BatchId(XFER), Fence(9))]);
        assert_eq!(runtime.batch_go_writes(), 1);
    }

    rig.rebuild();
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    assert_eq!(
        runtime.live(),
        1,
        "the in-flight transient saga SURVIVED the kill-9 (re-hydrated from the WAL)"
    );
    assert_eq!(
        runtime.batch_goes(),
        vec![(BatchId(XFER), Fence(9))],
        "the committed go-token re-hydrated (the dest's Held authority stays backed)"
    );
    assert_eq!(
        runtime.batch_go_writes(),
        1,
        "batch_go_writes restored from the map len, NOT re-incremented through the +=1 (G-TIER decouple)"
    );
}

#[test]
fn orchestrator_rehydrates_a_transient_saga_mid_await_release() {
    // D-43 #9 crash-safety (FIRST-TIME-REACHABLE persisted state): before the fix, a Transient saga
    // was NEVER persisted (the only `start_transfer` caller was the durable crossing handler), so a
    // `BatchHandoff{AwaitRelease}` `SagaSnapshot` becomes reachable only now. Persist a transient saga
    // mid-`AwaitRelease` (post-`BatchAdopted`), kill-9 + rehydrate, and assert it re-inserts under
    // `batch` with `SessionId::NONE` INTACT, re-drives its pending `TransientRelease` on the next tick,
    // and its go-token is restored — locking the newly-reachable transient persistence path.
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.trigger(transient_ctx(Fence(9)));
    rig.settle(); // → BatchHandoff{AwaitAdopt}, go-token committed
    rig.batch_adopted(XFER); // dest adopts → AwaitRelease, source told to TransientRelease
    {
        let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
        assert_eq!(runtime.live(), 1, "the transient saga is live pre-crash");
        assert_eq!(
            runtime.sagas.get(&XFER).expect("saga live").state,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitRelease,
                new_fence: Fence(9),
            },
            "parked mid-AwaitRelease (the newly-reachable persisted transient state)"
        );
        assert_eq!(
            runtime.sagas.get(&XFER).expect("saga live").ctx.session,
            SessionId::NONE,
            "the session-less sentinel is what gets persisted"
        );
    }
    let _ = (rig.drain_source(), rig.drain_dest()); // clear the pre-crash egress

    rig.rebuild();
    {
        let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
        assert_eq!(
            runtime.live(),
            1,
            "the in-flight transient saga SURVIVED the kill-9 mid-AwaitRelease"
        );
        let live = runtime.sagas.get(&XFER).expect("re-inserted under batch");
        assert_eq!(
            live.state,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitRelease,
                new_fence: Fence(9),
            },
            "the AwaitRelease phase + go-token fence rehydrated verbatim"
        );
        assert_eq!(
            live.ctx.session,
            SessionId::NONE,
            "the session-less sentinel survived the WAL round-trip intact"
        );
        assert_eq!(
            runtime.batch_goes(),
            vec![(BatchId(XFER), Fence(9))],
            "the committed go-token re-hydrated (the dest's authority stays backed)"
        );
    }

    // The rehydrated saga re-drives on the next tick: `since` is armed to 0, so the first
    // `scan_deadlines` fires a `Timeout` → re-emits the idempotent `TransientRelease` to the source.
    rig.settle();
    assert!(
        rig.drain_source().contains(&flow_inbound(&handoff(
            InterShardFlow::TransientRelease,
            TRANSIENT_RELEASE_STEP,
            Fence(9),
        ))),
        "the rebuilt orchestrator re-drove the in-flight transient handoff (re-emitted TransientRelease)"
    );
}

/// D-6 (D-alpha) DIFFERENTIAL ORACLE: assert the durable Directory family produced by the INCREMENTAL
/// `dirty`-delta reconcile is byte-for-byte identical to a FULL delete-all-then-put-current reconcile.
/// The full reconcile is, by construction, exactly the encoded snapshot of every CURRENT entry — so the
/// expected map is computed directly from `entries()`. Any arm that changed a row without staging its
/// delta (a stale durable snapshot, or a phantom row never deleted) shows up here as a mismatch.
fn assert_incremental_matches_full_reconcile(rig: &mut Rig) {
    let actual: BTreeMap<Vec<u8>, Vec<u8>> = rig
        .store
        .scan(&[StoreKey::DIRECTORY])
        .into_iter()
        .map(|(k, v)| (k, v.to_vec()))
        .collect();
    let expected: BTreeMap<Vec<u8>, Vec<u8>> = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .entries()
        .map(|(k, r)| {
            (
                StoreKey::Directory(*k).bytes(),
                encode(&DirSnapshot {
                    key: *k,
                    record: *r,
                })
                .to_vec(),
            )
        })
        .collect();
    assert_eq!(
        actual, expected,
        "incremental reconcile diverged from the full reconcile"
    );
}

#[test]
fn incremental_directory_reconcile_equals_a_full_reconcile_byte_for_byte() {
    // Drive PUT-new / PUT-refresh / PUT-replace / DELETE through the REAL group-commit barrier and pin
    // the differential oracle after each settle; the kill-9 rebuild proves rehydrate round-trips the
    // incremental durable set with no divergence (the load-bearing COMP-2 correctness for D-gamma).
    let other = DirectoryKey::Realm(RealmId::System(7));
    let mut rig = Rig::new();

    // PUT-new, two distinct keys → a multi-row durable family.
    rig.grant_subject(Fence(1));
    rig.grant_key(other, AuthorityRef::Shard(DEST), Fence(1));
    assert_incremental_matches_full_reconcile(&mut rig);

    // PUT-refresh (idempotent re-grant moves the lease) then PUT-replace (higher fence, new owner) —
    // both must OVERWRITE the prior durable snapshot, never leave a stale one behind.
    rig.grant_subject(Fence(1));
    rig.grant_key(subject(), AuthorityRef::Shard(DEST), Fence(7));
    assert_incremental_matches_full_reconcile(&mut rig);

    // DELETE: revoke the second key (the COMP-2 anti-zombie path through the barrier).
    rig.revoke_key(other, Fence(1));
    assert_incremental_matches_full_reconcile(&mut rig);

    // KILL-9 + REBUILD: rehydrate restores from the incremental durable set; entries() still equals it.
    rig.rebuild();
    assert_incremental_matches_full_reconcile(&mut rig);
}

/// ★ The key of a launch record names its node also where the record itself cannot be read (the step 1 plan's §3.116
/// item 8); no other key names one.
#[test]
fn a_launch_records_key_names_its_node_and_no_other_key_does() {
    let node = NodeId(1_007);
    assert_eq!(
        [
            rlm_launch_store_key(node),
            rlm_stop_store_key(node),
            rlm_launch_prefix(),
            vec![],
        ]
        .map(|key| rlm_launch_node(&key)),
        [Some(node), None, None, None]
    );
}

#[test]
fn directory_store_key_is_the_directory_family_tag_plus_postcard() {
    // D-delta: the crash test computes the sentinel pause prefix via this shim; it MUST equal the bytes
    // the barrier stages for a directory row ([DIRECTORY] ++ postcard(key)) or the writer pause misses.
    let key = DirectoryKey::Realm(RealmId::System(42));
    let bytes = directory_store_key(&key);
    assert_eq!(
        bytes[0],
        StoreKey::DIRECTORY,
        "leads with the DIRECTORY family tag"
    );
    assert_eq!(
        &bytes[1..],
        &postcard::to_allocvec(&key).expect("encode")[..],
        "tail is postcard(key)"
    );
}

#[test]
fn rehydrate_does_not_resurrect_a_revoked_directory_record() {
    // D-6 (audit COMP-2): a directory record REVOKED before a kill-9 (a logged-out / departed owner —
    // the gateway-Bye / stub-departing `LeaseRevoke` path) must NOT be resurrected by rehydrate. The
    // reconcile barrier deletes the durable row; a put-only snapshot would re-install a stale-authority
    // zombie on recover. This exercises the barrier's durable-delete loop + the no-resurrect guarantee.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1)); // SOURCE owns the subject at Fence(1) — durably persisted
    // REVOKE it at its exact fence (the logout / departed path), then settle so the barrier reconciles.
    rig.source
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
                    key: subject(),
                    fence: Fence(1),
                }))
                .expect("encode"),
            ),
        )
        .expect("revoke sent");
    rig.settle();
    assert!(
        rig.orch
            .world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .is_none(),
        "the record is gone from RAM after the revoke"
    );

    // KILL-9 + REBUILD: the revoked record must STAY gone (not resurrected by rehydrate's restore).
    rig.rebuild();
    assert!(
        rig.orch
            .world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(subject())
            .is_none(),
        "the revoked record is NOT resurrected by rehydrate (COMP-2: the barrier durably deleted it)"
    );
}

#[test]
fn a_handoff_past_its_whole_budget_is_reported_expired_instead_of_shielded() {
    // THE LEAK BOUND, exercised. Every other test reads the shield with an unbounded budget, which
    // only ever takes the "still shielded" side — so the arm that LIFTS the shield had never run.
    // That arm is the one an operator depends on: it is what distinguishes a hand-off that is slow
    // from one that is wedged, and it is what stops a single wedged crossing pinning a realm alive
    // for the lifetime of the process.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(
        vd_core::entity_kind::DurabilityClass::Durable,
        Fence(1),
    ));
    rig.settle();

    // Same live crossing, same instant — the ONLY difference is the budget it is measured against.
    let (shielded, expired) = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .arriving_dest_realms(UniverseTick(1), u64::MAX);
    assert_eq!(shielded, BTreeSet::from([TO_REALM]), "inside budget: held");
    assert!(expired.is_empty(), "inside budget: nothing to report");

    // A budget of ZERO would prove nothing: that is the DISARMED early return, which reports no
    // arrivals at all. The smallest ARMED budget is what puts a real hand-off past a real deadline.
    let (disarmed, none_reported) = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .arriving_dest_realms(UniverseTick(500), 0);
    // SPLIT, not `a && b`: a short-circuit leaves the right-hand side unevaluated whenever the left is
    // false, so one arm can never be reached and the crate cannot hit 100% (the project's own rule).
    assert!(disarmed.is_empty(), "a zero budget shields nothing");
    assert!(
        none_reported.is_empty(),
        "and reports nothing — disarmed is not expired"
    );

    let (shielded, expired) = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .arriving_dest_realms(UniverseTick(500), 1);
    assert!(
        shielded.is_empty(),
        "past budget the destination is NO LONGER held — the shield lifts, it does not linger"
    );
    assert_eq!(expired.len(), 1, "and the lift is REPORTED, never silent");
    // What a 2am operator needs to find it: which realm was being held, and for how long.
    assert_eq!(expired[0].realm, TO_REALM);
    // The phase is carried so the report names WHERE it wedged. Asserted as non-empty rather than as a
    // specific phase: which one a settled fixture parks in is an implementation detail of the rig, and
    // pinning it would make this test fail for reasons that have nothing to do with the shield.
    assert!(
        !expired[0].state.is_empty(),
        "the phase it is stuck in is carried"
    );

    // THE AGE IS A CLOCK READING, pinned by DIFFERENCE rather than by a magic number or a `>`. A
    // hardcoded age depends on how many ticks the fixture takes to settle; a comparison leaves a false
    // arm nothing can ever reach (the project's own HR5 rule — prefer an equality). Reading the same
    // wedged hand-off a hundred ticks later must report exactly a hundred ticks more, which is the real
    // property: the age tracks the universe clock tick for tick, and cannot be a constant.
    let (_, later) = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .arriving_dest_realms(UniverseTick(600), 1);
    assert_eq!(
        later[0].age_ticks.saturating_sub(expired[0].age_ticks),
        100,
        "the reported age advances with the clock"
    );
}

#[test]
fn rehydrate_restores_the_arrival_shield_set() {
    // RESTART-SAFE WITHOUT EXTRA WORK: the shield needs no durable family of its own, because the
    // saga snapshot already persists the whole context including where the subject is going. A
    // rebuilt orchestrator re-derives the identical arrival set on its first sweep — so a crash
    // mid-crossing cannot leave a landing realm unprotected.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(
        vd_core::entity_kind::DurabilityClass::Durable,
        Fence(1),
    ));
    rig.settle();
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .arriving_dest_realms(UniverseTick(1), u64::MAX)
            .0,
        BTreeSet::from([TO_REALM]),
        "the live crossing shields its destination before the crash"
    );

    rig.rebuild(); // KILL-9: the World's RAM is gone; only the committed WAL survives
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .arriving_dest_realms(UniverseTick(1), u64::MAX)
            .0,
        BTreeSet::from([TO_REALM]),
        "and it shields the SAME destination after the rebuild, re-derived from the snapshot"
    );
}

#[test]
fn rehydrate_keeps_the_configured_liveness_margin() {
    // D-3 (re-audit wf_4d2ca7ae): a kill-9-rebuilt orchestrator must KEEP its prod dead-vs-slow margin
    // (n = 3), NOT drop to the kill-equivalent n = 1 default — `rehydrate` threads `cfg.liveness` into
    // the rebuilt runtime. (The tracker is still rebuilt EMPTY — the CAP freeze — but its TUNING survives.)
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1)); // persist a directory record + the clock ceiling to the store
    rig.settle();
    rig.rebuild_with_liveness(LivenessTuning {
        n_consecutive_unreachable: 3,
    });
    // The recovered runtime confirms a peer dead only after 3 notices (the n = 1 default would confirm
    // on the first) — proving the configured margin survived the kill-9 recover.
    let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
    runtime.liveness.record_unreachable(SOURCE, UniverseTick(1));
    // ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89): the latch is the one death that a rule reads.
    assert!(
        !runtime.liveness.is_latched_dead(SOURCE),
        "the recovered orchestrator kept its configured n = 3 margin, not the n = 1 default"
    );
}

#[test]
fn a_peer_reset_is_counted_and_never_confirms_a_peer_dead() {
    // A peer reset (a dialed-in peer's connection died, or a peer restarted) is a SESSION fact. The
    // saga runtime binds durable flows to a NODE, and a restarted shard is the same node: its
    // at-least-once flows replay to it by design. So the notice is counted and NEVER routed to
    // `record_unreachable` — otherwise every shard restart would confirm that shard dead.
    let mut rig = Rig::new();
    {
        let mut inbox = rig.orch.world_mut().resource_mut::<InboundBox>();
        inbox.0 = vec![
            Inbound::PeerReset {
                node: DEST,
                cause: vd_sim::io::PeerResetCause::Reincarnated,
            },
            Inbound::PeerReset {
                node: DEST,
                cause: vd_sim::io::PeerResetCause::ConnectionLost,
            },
        ];
    }
    let (world, schedule) = rig.orch.parts_mut();
    schedule.run(world);
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    assert_eq!(runtime.peer_resets(), 2, "every reset is counted");
    assert_eq!(
        runtime.liveness_notices(),
        0,
        "no reset ever reached record_unreachable"
    );
}

/// ★ A NOTICE THAT IS TAKEN BACK COUNTS NO MORE (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (o)): one notice
/// each latches two nodes. Then the link to one of them stands again, and that node has nothing to say. The
/// orchestrator knows nothing against it any more, and the other one stays latched.
///
/// **Example.** Nobody plays, and the gateway's cable is out for some seconds. When the cable is back, the gateway is
/// silent until the next login, and the orchestrator does not count it among the dead for all that time.
#[test]
fn a_notice_that_is_taken_back_counts_no_more() {
    let mut rig = Rig::new();
    let latched_after = |rig: &mut Rig, heard: Vec<Inbound>| {
        rig.orch.world_mut().resource_mut::<InboundBox>().0 = heard;
        let (world, schedule) = rig.orch.parts_mut();
        schedule.run(world);
        let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
        let latched = [SOURCE, DEST].map(|node| runtime.liveness.is_latched_dead(node));
        (latched, runtime.liveness_notices())
    };
    let notice = |to| Inbound::NodeUnreachable {
        to,
        class: MsgClass::Saga,
        undelivered: MsgId(0),
    };
    let named = latched_after(&mut rig, vec![notice(SOURCE), notice(DEST)]);
    assert_eq!(named, ([true, true], 2));
    let again = latched_after(&mut rig, vec![Inbound::NodeReachable { node: DEST }]);
    assert_eq!(again, ([true, false], 2));
}

#[test]
fn a_send_shed_is_counted_and_never_confirms_a_live_peer_dead() {
    // R-4d M3 regression (the false-confirm cure): a LOCAL send-shed toward a LIVE peer is a
    // transport's oversize refusal — it says NOTHING about that peer's liveness. It
    // must be counted (`sends_shed`) and NEVER routed to `record_unreachable`; otherwise a
    // live-but-ack-stalled peer accrues false death evidence and gets destructively re-homed.
    let mut rig = Rig::new();
    // Default margin is n = 1 (one notice confirms). Drive THREE sheds toward DEST — far past the
    // margin. If ANY leaked to `record_unreachable`, DEST would be confirmed dead.
    {
        let mut inbox = rig.orch.world_mut().resource_mut::<InboundBox>();
        inbox.0 = (0..3u64)
            .map(|i| Inbound::SendShed {
                to: DEST,
                class: MsgClass::Saga,
                undelivered: MsgId(i),
                reason: ShedReason::Unframable,
            })
            .collect();
    }
    // Run the schedule directly (NOT step_tick — its drain would clobber the seeded inbox, and the
    // MemHub cannot produce a shed): drive_sagas reads the seeded InboundBox in place.
    let (world, schedule) = rig.orch.parts_mut();
    schedule.run(world);

    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    assert_eq!(
        runtime.sends_shed(),
        3,
        "every shed is counted on sends_shed"
    );
    assert_eq!(
        runtime.liveness_notices(),
        0,
        "no shed ever incremented liveness_notices — proof none reached record_unreachable"
    );
    // ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89): the latch is the one death that a rule reads.
    assert!(
        !runtime.liveness.is_latched_dead(DEST),
        "a burst of sheds must NEVER confirm a live peer dead (the false-confirm cure)"
    );
}

// ---- D-3 Slice 4: the expiry reaper + CAP gate -------------------------------------------------

fn rec(node: NodeId, lease_expires: u64) -> vd_wire::seams::directory::OwnerRecord {
    vd_wire::seams::directory::OwnerRecord {
        authority: AuthorityRef::Shard(node),
        fence: Fence(1),
        lease_expires: UniverseTick(lease_expires),
        in_transfer: None,
    }
}

#[test]
fn should_reap_takes_the_launchers_word_when_the_latch_never_fired() {
    // A shard that died with its pod: nobody sends to it, the latch stays silent, its lease lapses.
    let liveness = LivenessTracker::new(LivenessTuning::default());
    let dead = NodeId(1002);
    let now = UniverseTick(200);
    let quiesced = UniverseTick(50);
    let max = 10u64;
    let retired = |n: NodeId| n == dead;
    // Past the deadline, retired by its launcher ⇒ reaped, though never latched.
    assert!(should_reap_with(
        &rec(dead, 90),
        now,
        &liveness,
        quiesced,
        max,
        &retired
    ));
    // The timing legs still stand: inside the deadline, nothing.
    assert!(!should_reap_with(
        &rec(dead, 195),
        now,
        &liveness,
        quiesced,
        max,
        &retired
    ));
    // A holder the launcher does not know: the latch alone judges it, and it is silent.
    assert!(!should_reap_with(
        &rec(NodeId(3), 90),
        now,
        &liveness,
        quiesced,
        max,
        &retired
    ));
}

#[test]
fn should_reap_requires_quiesced_past_deadline_and_latched_dead() {
    // The Strong-AND CAP gate: reap iff quiesce-elapsed AND now PAST `lease_expires + max` AND
    // PERSISTENTLY (latched) confirmed dead. Covers all corners incl the `<=` deadline boundary.
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1 ⇒ latch on first notice
    let dead = NodeId(5);
    liveness.record_unreachable(dead, UniverseTick(100)); // latched (consecutive 1 >= n 1)
    let now = UniverseTick(200);
    let quiesced = UniverseTick(50); // window elapsed (now >= quiesced)
    let max = 10u64; // reassign horizon = lease_expires + 10
    // All three hold → reap (now 200 > lease_expires 90 + max 10 = 100; latched dead; quiesce elapsed).
    assert!(should_reap_with(
        &rec(dead, 90),
        now,
        &liveness,
        quiesced,
        max,
        &|_n| false
    ));
    // (1) NOT past the quiesce freeze → no reap.
    assert!(!should_reap_with(
        &rec(dead, 90),
        now,
        &liveness,
        UniverseTick(250),
        max,
        &|_n| false
    ));
    // (2a) NOT past the reassign deadline (now <= lease_expires + max) → no reap.
    assert!(!should_reap_with(
        &rec(dead, 200),
        now,
        &liveness,
        quiesced,
        max,
        &|_n| false
    ));
    // (2b) EXACTLY at the deadline (now == lease_expires + max = 200) → the `<=` still blocks (boundary).
    assert!(!should_reap_with(
        &rec(dead, 190),
        now,
        &liveness,
        quiesced,
        max,
        &|_n| false
    ));
    // (3) NOT latched dead (a node with no unreachable evidence) → no reap.
    assert!(!should_reap_with(
        &rec(NodeId(99), 90),
        now,
        &liveness,
        quiesced,
        max,
        &|_n| false
    ));
}

#[test]
fn confirmed_dead_latch_sets_at_n_and_stands_until_ack() {
    // The MONOTONE latch: set the tick consecutive reaches `n`, cleared only
    // by a live inbound. This is what lets `should_reap` gate on it at the ttl+max horizon. ★ CORRECTED by F8-1
    // (ruling PH59; the step 1 plan's §3.89): the freshness-gated pulse is gone, so its asserts are gone. ★ RESTATED by
    // F8-16b (§3.124 part A2, rule 1): a run has no window of time.
    let tuning = LivenessTuning {
        n_consecutive_unreachable: 3,
    };
    let mut lv = LivenessTracker::new(tuning);
    let node = NodeId(5);
    // Below n → not latched (and the pulse is not yet confirmed either).
    lv.record_unreachable(node, UniverseTick(0));
    lv.record_unreachable(node, UniverseTick(1));
    assert!(!lv.is_latched_dead(node), "2 < n=3: not yet latched");
    // The 3rd consecutive → LATCHED.
    lv.record_unreachable(node, UniverseTick(2));
    assert!(
        lv.is_latched_dead(node),
        "consecutive reached n=3 → latched"
    );
    // A notice far behind leaves the latch and its anchor as they are.
    lv.record_unreachable(node, UniverseTick(100));
    assert_eq!(lv.latched_since(node), Some(UniverseTick(0)));
    // A live inbound CLEARS the whole entry → un-latched.
    lv.record_ack(node);
    assert!(!lv.is_latched_dead(node), "record_ack un-latches");
}

/// ★ G-LATCH-ANCHOR (F8-1; ruling PH59; the step 1 plan's §3.89 item 4): the latch keeps the anchor of its death — the
/// first notice of the run that set it — through each later notice;
/// an inbound removes both; a new death takes its own anchor; the reassign horizon is strict. PREDICTED before the run:
/// no anchor before the latch; the anchor 7 at the latch (tick 31) and after the notices at the ticks 63 to 151; not past
/// a horizon of 140 at tick 147, past it at tick 148; after the inbound
/// no latch and no horizon; the next death anchored at its own first notice, tick 207.
///
/// **Example.** The galaxy's shard dies: its first notice comes at tick 7 and its latch at tick 31. The later notices
/// leave the death anchored at tick 7, so a hand-over's rules may act from tick 148.
#[test]
fn g_latch_anchor_is_the_first_notice_of_the_latching_run() {
    let mut lv = LivenessTracker::new(LivenessTuning {
        n_consecutive_unreachable: 3,
    });
    let node = NodeId(5);
    for t in [7, 15] {
        lv.record_unreachable(node, UniverseTick(t));
    }
    let before = lv.latched_since(node);
    lv.record_unreachable(node, UniverseTick(31));
    let at_latch = lv.latched_since(node);
    for t in [63, 127, 135, 151] {
        lv.record_unreachable(node, UniverseTick(t));
    }
    let after_runs = lv.latched_since(node);
    let horizon = (
        lv.past_reassign_horizon(node, UniverseTick(147), 140),
        lv.past_reassign_horizon(node, UniverseTick(148), 140),
    );
    lv.record_ack(node);
    let after_ack = (
        lv.is_latched_dead(node),
        lv.past_reassign_horizon(node, UniverseTick(1_000), 140),
    );
    for t in [207, 215, 231] {
        lv.record_unreachable(node, UniverseTick(t));
    }
    assert_eq!(
        (
            before,
            at_latch,
            after_runs,
            horizon,
            after_ack,
            lv.latched_since(node)
        ),
        (
            None,
            Some(UniverseTick(7)),
            Some(UniverseTick(7)),
            (false, true),
            (false, false),
            Some(UniverseTick(207))
        ),
        "(before the latch, at it, after the later runs, the horizon at 147 and 148, after the inbound, a new death)"
    );
}

/// ★ G-LATCH-NAMED (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 7; written before its run): THE TRACKER
/// NAMES EACH NODE WHOSE LATCH WAS SET OR CLEARED since the last call, once, and no other node. Required, call by call:
/// a notice under the count names none; the notice that latches names the node; a second call, a later notice, a later
/// run that reaches the count again and the launcher's word on a latched node name none; the inbound that clears the
/// latch names the node; an inbound of a live node, of an unknown node and of one with a notice under the count name
/// none; the launcher's word names a node with no latch, and its denial names none; a node whose latch is set and
/// cleared between two calls is named (its realms are decided again once more, for nothing). PREDICTED on the scaffold
/// (the tracker names nothing): FAILS.
///
/// **Example.** The home planet's computer answers no more, and the third notice latches it dead. The next sweep
/// decides the home planet again. A minute later the computer answers, and the next sweep decides the home planet once
/// more.
#[test]
fn g_latch_named_the_tracker_names_each_node_whose_latch_changed_once() {
    let (dead, live, unknown) = (NodeId(5), NodeId(6), NodeId(7));
    let mut lv = LivenessTracker::new(LivenessTuning {
        n_consecutive_unreachable: 2,
    });
    let mut seen: Vec<(&str, Vec<u64>)> = Vec::new();
    // ★ F8-14c: a horizon that never ends here (its end has its own gate, G-HORIZON-NAMED).
    let mut read = |call: &'static str, lv: &mut LivenessTracker| {
        let named = lv.take_changed(UniverseTick(1_000), u64::MAX);
        let names = named.into_iter().map(|node| node.0).collect();
        seen.push((call, names));
    };
    lv.record_unreachable(dead, UniverseTick(1));
    lv.record_unreachable(live, UniverseTick(1));
    read("a notice under the count", &mut lv);
    lv.record_unreachable(dead, UniverseTick(2));
    read("the notice that latches", &mut lv);
    read("no call", &mut lv);
    for t in [3, 100, 101] {
        lv.record_unreachable(dead, UniverseTick(t));
    }
    lv.latch_retired(dead, UniverseTick(102), true);
    read("later notices, a later run, the launcher's word", &mut lv);
    lv.record_ack(live);
    lv.record_ack(unknown);
    read("an inbound of a node with no latch", &mut lv);
    lv.record_ack(dead);
    read("the inbound that clears the latch", &mut lv);
    lv.latch_retired(unknown, UniverseTick(110), false);
    read("the launcher's denial", &mut lv);
    lv.latch_retired(unknown, UniverseTick(111), true);
    read("the launcher's word on a node with no latch", &mut lv);
    lv.record_unreachable(live, UniverseTick(120));
    lv.record_unreachable(live, UniverseTick(121));
    lv.record_ack(live);
    read("a latch set and cleared between two calls", &mut lv);
    assert_eq!(
        seen,
        [
            ("a notice under the count", vec![]),
            ("the notice that latches", vec![5]),
            ("no call", vec![]),
            ("later notices, a later run, the launcher's word", vec![]),
            ("an inbound of a node with no latch", vec![]),
            ("the inbound that clears the latch", vec![5]),
            ("the launcher's denial", vec![]),
            ("the launcher's word on a node with no latch", vec![7]),
            ("a latch set and cleared between two calls", vec![6]),
        ],
        "[G-LATCH-NAMED] (the call, the nodes named)"
    );
}

#[test]
fn should_reap_reaps_at_ttl_plus_max_after_the_pulse_expires_never_before() {
    // The Strong-AND split-brain guarantee + attack-1 orphan cure, together: (a) the reassign deadline is
    // `lease_expires + max` (NOT the old lapse@ttl that raced the holder's `grace` self-fence), so a
    // lapsed+latched owner is NOT reaped anywhere in (lease_expires, lease_expires+max]; (b) at the horizon
    // the MONOTONE latch stands, so failover COMPLETES (the key IS reaped)
    // — no permanent orphan. ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89): the pulse is gone.
    let tuning = LivenessTuning {
        n_consecutive_unreachable: 1,
    };
    let mut lv = LivenessTracker::new(tuning);
    let dead = NodeId(5);
    lv.record_unreachable(dead, UniverseTick(5)); // latched (n = 1)
    let max = 250u64; // cloud @50Hz: reassign horizon = lease_expires + 250
    let rec = rec(dead, 100); // lease_expires = 100 ⇒ horizon = 350
    let quiesced = UniverseTick(0);
    // NOT reaped at the OLD ttl-ish point (100) nor anywhere up to and including the horizon (350).
    assert!(
        !should_reap_with(&rec, UniverseTick(100), &lv, quiesced, max, &|_n| false),
        "old lapse@ttl must NOT reap"
    );
    assert!(!should_reap_with(
        &rec,
        UniverseTick(200),
        &lv,
        quiesced,
        max,
        &|_n| false
    ));
    assert!(
        !should_reap_with(&rec, UniverseTick(350), &lv, quiesced, max, &|_n| false),
        "not reaped AT the horizon (<=)"
    );
    // At horizon+1 the latch stands ⇒ should_reap reaps (failover completes, no orphan).
    assert!(should_reap_with(
        &rec,
        UniverseTick(351),
        &lv,
        quiesced,
        max,
        &|_n| false
    ));
}

#[test]
fn reaper_revokes_a_lapsed_confirmed_dead_session_only() {
    // The reaper FULLY revokes a dead Session key but LEAVES a dead Realm key (D-37 re-homes it, not
    // the reaper — revoking a realm into HeldNowhere would freeze it). A lapsed-but-NOT-confirmed
    // session is left (CAP). reaper_interval active; renew INERT (the reaper does not need the heartbeat).
    let dir_tuning = DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    };
    let mut dir = DirectoryCore::new(dir_tuning);
    let dead = NodeId(5);
    let live = NodeId(6);
    // Grant at tick 0 ⇒ lease_expires = 10 (lapsed by now = 100).
    let _ = dir.grant(
        DirectoryKey::Session(SessionId(1)),
        AuthorityRef::Gateway(dead),
        Fence(1),
        UniverseTick(0),
    );
    let _ = dir.grant(
        DirectoryKey::Session(SessionId(2)),
        AuthorityRef::Gateway(live),
        Fence(1),
        UniverseTick(0),
    );
    let _ = dir.grant(
        DirectoryKey::Realm(RealmId::System(7)),
        AuthorityRef::Shard(dead),
        Fence(1),
        UniverseTick(0),
    );
    // A lapsed, confirmed-dead session that is MID-TRANSFER (in_transfer-locked): the reaper TRIES
    // to revoke it (should_reap is true) but `revoke` REFUSES a transfer-locked key — the saga owns
    // it, and the saga's own recovery (scan_deadlines) handles the dead participant, not the reaper.
    let _ = dir.grant(
        DirectoryKey::Session(SessionId(3)),
        AuthorityRef::Gateway(dead),
        Fence(1),
        UniverseTick(0),
    );
    assert!(dir.lock_transfer(DirectoryKey::Session(SessionId(3)), TransferId(7)));
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // n = 1
    runtime.liveness.record_unreachable(dead, UniverseTick(50)); // only `dead` is confirmed
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert!(
        dir.head(DirectoryKey::Session(SessionId(1))).is_none(),
        "the lapsed, confirmed-dead session is reaped"
    );
    assert!(
        dir.head(DirectoryKey::Session(SessionId(2))).is_some(),
        "a lapsed but NOT-confirmed-dead session is left (CAP — only confirmed deaths reap)"
    );
    assert!(
        dir.head(DirectoryKey::Realm(RealmId::System(7))).is_some(),
        "a dead Realm is LEFT for D-37 forward re-home, never reaped into HeldNowhere"
    );
    assert!(
        dir.head(DirectoryKey::Session(SessionId(3))).is_some(),
        "an in_transfer-locked dead session is NOT reaped — revoke refuses it (the saga owns the key)"
    );
}

#[test]
fn reaper_is_inert_at_zero_interval_and_respects_its_cadence() {
    let dead = NodeId(5);
    // INERT: reaper_interval == 0 never reaps, even a lapsed + confirmed-dead session.
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        ..DirectoryTuning::default() // reaper_interval_ticks = 0
    });
    let _ = dir.grant(
        DirectoryKey::Session(SessionId(1)),
        AuthorityRef::Gateway(dead),
        Fence(1),
        UniverseTick(0),
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(10_000),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert!(
        dir.head(DirectoryKey::Session(SessionId(1))).is_some(),
        "an inert reaper (interval 0) never reaps"
    );

    // NOT DUE: interval > 0 but the elapsed since the last sweep is below it → no reap this tick.
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(
        DirectoryKey::Session(SessionId(1)),
        AuthorityRef::Gateway(dead),
        Fence(1),
        UniverseTick(0),
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    runtime.last_reap_tick = UniverseTick(100); // just swept at 100
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(103),
        &|_n| false,
        &mut OutboundBox::default(),
    ); // 103 - 100 = 3 < 8 → not due
    assert!(
        dir.head(DirectoryKey::Session(SessionId(1))).is_some(),
        "a sweep below the reaper interval since the last is skipped"
    );
}

#[test]
fn reap_in_freezing_orphan_enqueues_a_pending_rehome_and_arms_a_parked_saga() {
    // D-37 Slice 3 (CELL 3): a confirmed-dead + lapsed + UNLOCKED Entity orphan (the post-abort residual
    // of a SOURCE killed in Freezing) is DETECTED by the reaper (ENQUEUED, not revoked) and ARMED by
    // process_rehome_starts — a fresh re-home saga PARKS in ReHoming{target} (the lowest live capable
    // shard), authority STAYS at the dead owner
    // (conservative — no CAS), and NOTHING is emitted (HR1: no fabricated pose/adopt — owed Slice 4).
    // ★ RESTATED (F8-16c; the step 1 plan's §3.125, rule B-11): the key is NOT locked (G-MARK).
    // Proves detection + capability-matched target selection + the durable parked saga + no fabrication.
    // Reverting the reaper Entity arm / process_rehome_starts / start_rehome turns this RED.
    let dead = NodeId(5);
    let target = NodeId(9);
    let entity = DirectoryKey::Entity(subject_eid());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(entity, AuthorityRef::Shard(dead), Fence(3), UniverseTick(0)); // lease_expires = 10
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // n = 1
    runtime.set_roster(
        [(
            target,
            ShardProfile::build(CapRequest::default()).expect("empty profile"),
        )]
        .into_iter()
        .collect(),
    );
    runtime.liveness.record_unreachable(dead, UniverseTick(50)); // dead CONFIRMED (n = 1)

    // REAP: the orphan is ENQUEUED (not revoked); the directory record is untouched.
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert_eq!(
        runtime.pending_rehome,
        vec![PendingReHome {
            subject: entity,
            dead_owner: dead,
            prev_fence: Fence(3),
        }],
        "the reaper enqueues the orphan for a standing re-home (does NOT revoke it)"
    );

    // ARM: a fresh re-home saga parks in ReHoming; authority STAYS at the
    // corpse — and so does the parked TARGET (Stage-C fix): a pre-flush death has no pose, so
    // no live node can be named placeable; Slice 4 selects pose-aware at adopt time.
    let mut outbox = OutboundBox::default();
    process_rehome_starts(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(100),
    );
    assert!(
        runtime.pending_rehome.is_empty(),
        "the queue is drained the same tick (within-barrier hand-off)"
    );
    let transfer = rehome_transfer_id(entity, Fence(3));
    let live = runtime
        .sagas
        .get(&transfer)
        .expect("a fresh re-home saga was armed");
    assert_eq!(
        live.state,
        SagaState::ReHoming {
            target: dead,
            prev_fence: Fence(3),
        },
        "the saga parks in ReHoming at the DEAD owner (no pose ⇒ no placeable target yet)"
    );
    let head = dir
        .head(entity)
        .expect("the orphan record is still present");
    assert_eq!(
        head.authority,
        AuthorityRef::Shard(dead),
        "authority STAYS at the dead owner (conservative — no CAS, no HeldNowhere strand)"
    );
    assert_eq!(
        head.fence,
        Fence(3),
        "no fence bump (no ReHomeCommit until Slice 4)"
    );
    assert_eq!(
        (head.in_transfer, runtime.sagas.owns(entity)),
        (None, true),
        "the armed re-home saga locks nothing, and the next reaper sweep finds it by its key"
    );
    assert!(
        outbox.0.is_empty(),
        "NO fabrication: a parked standing re-home emits no ReHome envelope (the adopt is owed Slice 4)"
    );
}

#[test]
fn reaper_leaves_a_locked_dead_entity_for_its_owning_saga() {
    // D-37 Slice 3: an Entity that is dead + lapsed but IN-TRANSFER-LOCKED (a live saga — e.g. an
    // in-flight CELL-1/2 re-home — owns the key) is NOT standing-re-homed; the owning saga's own recovery
    // handles it. Covers the reaper Entity-arm GUARD false branch (in_transfer.is_some()).
    let dead = NodeId(5);
    let entity = DirectoryKey::Entity(subject_eid());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(entity, AuthorityRef::Shard(dead), Fence(3), UniverseTick(0));
    assert!(
        dir.lock_transfer(entity, TransferId(1)),
        "a live saga locks the key"
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert!(
        runtime.pending_rehome.is_empty(),
        "a LOCKED dead Entity is left to its owning saga, never standing-re-homed"
    );
}

#[test]
fn reaper_leaves_a_dead_entity_a_live_post_commit_saga_still_owns() {
    // AUDIT wf_3b9eb7f0 (HIGH): commit_cas CLEARS in_transfer at the commit point, so a POST-commit
    // Promoting saga's key is UNLOCKED yet still owned by that live in-flight saga (which re-homes the
    // dead committed owner ITSELF via scan_deadlines). The reaper must NOT arm a SECOND standing
    // re-home on it — it cross-checks runtime.sagas (`subject_has_live_saga`), not just in_transfer, so
    // "one re-home arm per key" is an ENFORCED invariant. Reverting the `& !subject_has_live_saga`
    // guard turns this RED (the reaper would double-arm + leak a parked saga). Covers the
    // subject_has_live_saga TRUE arm + the guard's has-live-saga false branch.
    let dead = NodeId(5);
    let entity = DirectoryKey::Entity(subject_eid());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    // The committed key is UNLOCKED (a post-commit saga — commit_cas cleared in_transfer)...
    let _ = dir.grant(entity, AuthorityRef::Shard(dead), Fence(3), UniverseTick(0));
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    // ...but a LIVE Promoting saga still owns the subject (ctx.subject == entity).
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(3),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert!(
        runtime.pending_rehome.is_empty(),
        "an unlocked dead-owner Entity a LIVE saga still owns is NOT double-armed (cross-checks sagas)"
    );
}

#[test]
fn process_rehome_parks_when_no_live_target() {
    // D-37 Slice 3 → Stage-C fix: the standing re-home parks UNCONDITIONALLY (even at whole-pool
    // death) — the park names the dead owner (★ it locks nothing: F8-16c, rule B-11), and the future
    // Slice-4 adopt selects its target pose-aware. Nothing waits for a roster node any more,
    // because no roster node can be named placeable without a pose.
    let dead = NodeId(5);
    let entity = DirectoryKey::Entity(subject_eid());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(entity, AuthorityRef::Shard(dead), Fence(3), UniverseTick(0));
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // EMPTY roster (default)
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut OutboundBox::default(),
    );
    assert_eq!(
        runtime.pending_rehome.len(),
        1,
        "the orphan was detected + enqueued"
    );
    let mut outbox = OutboundBox::default();
    process_rehome_starts(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(100),
    );
    assert_eq!(
        runtime.live(),
        1,
        "the standing re-home parks unconditionally — even with an empty roster"
    );
    assert!(
        runtime.sagas.owns(entity),
        "the reaper finds the park by its key (no re-detection churn)"
    );
}

#[test]
fn the_reaper_never_marks_a_player_whose_key_a_hand_over_locked() {
    // D-37 Slice 3: one key, one owner of its recovery. ★ RESTATED (F8-16c; the step 1 plan's §3.125, rule B-11): the drain
    // asked the key's lock, and a queued orphan with a locked key was skipped there. The mark takes no lock now, so the
    // question is the reaper's alone, and the drain runs right behind it.
    let dead = NodeId(5);
    let target = NodeId(9);
    let entity = DirectoryKey::Entity(subject_eid());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(entity, AuthorityRef::Shard(dead), Fence(3), UniverseTick(0));
    assert!(
        dir.lock_transfer(entity, TransferId(1)),
        "pre-lock by another saga"
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.set_roster(
        [(
            target,
            ShardProfile::build(CapRequest::default()).expect("empty profile"),
        )]
        .into_iter()
        .collect(),
    );
    runtime.liveness.record_unreachable(dead, UniverseTick(50));
    let mut outbox = OutboundBox::default();
    reap_lapsed_leases(
        &mut runtime,
        &mut dir,
        UniverseTick(100),
        &|_n| false,
        &mut outbox,
    );
    process_rehome_starts(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(100),
    );
    assert_eq!(
        runtime.live(),
        0,
        "the already-locked key is left to its hand-over — no re-home saga"
    );
}

#[test]
fn a_re_trigger_of_a_live_transient_saga_does_not_clobber_it() {
    // Audit D6-1: a DUPLICATE trigger for an in-flight transient `BatchId` is a no-op — the live
    // `BatchHandoff` saga + its committed go-token are untouched (one key → one saga, never reset).
    // The durable path is already guarded by `lock_transfer`; this covers the transient path (no lock).
    let mut rig = Rig::new();
    rig.trigger(transient_ctx(Fence(9)));
    rig.settle(); // → BatchHandoff{AwaitAdopt}, go-token committed (batch_go_writes == 1)
    rig.trigger(transient_ctx(Fence(9))); // a spurious/duplicate producer re-trigger
    rig.settle();
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    assert_eq!(
        runtime.live(),
        1,
        "the re-trigger did NOT start a second saga (guarded)"
    );
    assert_eq!(
        runtime.batch_go_writes(),
        1,
        "the live saga was NOT clobbered + its go-token NOT re-committed"
    );
}

#[test]
fn a_stray_ack_to_a_parked_saga_preserves_its_staleness_anchor() {
    // AAA-1-SINCE regression guard: a PARKED saga that receives a duplicate / stray ack the FSM
    // absorbs as same-state must KEEP its `since` — an unconditional bump would reset stuck-saga
    // staleness on every at-least-once redelivery. (Exercises the same-state arm of the
    // `final_state != prior` gate in `commit_result`.) D-7 moved this OFF the old transient
    // CommittingCas park (transients no longer park) onto a DURABLE saga held in `Demoting`
    // awaiting its `DemoteAck`: a stray duplicate `Committed` (route-swap) ack is absorbed there
    // as same-state (`RouteSwapped` is not handled in `Demoting`), the genuine post-commit park.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 3,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 3,
    });
    rig.flush(); // both gate conditions → the DIRECT CAS wins → Swapping
    rig.ack(TransferControlAck::Committed { transfer: XFER }); // → Demoting (parked, awaiting DemoteAck)
    let _ = (rig.drain_gateway(), rig.drain_source());
    let since_parked = crate::orchestrator::admin_snapshot(rig.orch.world_mut(), 0).sagas[0].since;

    // Two duplicate Committed acks (at-least-once redelivery of the route-swap ack). The FSM
    // absorbs each as same-state in Demoting (RouteSwapped is not handled there); the clock
    // advances on every step. (Well within the redrive deadline, so the producer does not fire.)
    rig.ack(TransferControlAck::Committed { transfer: XFER });
    rig.ack(TransferControlAck::Committed { transfer: XFER });

    let snap = crate::orchestrator::admin_snapshot(rig.orch.world_mut(), 0);
    assert_eq!(
        snap.sagas.len(),
        1,
        "still parked in Demoting, not advanced by stray acks"
    );
    assert_eq!(
        snap.sagas[0].state, "Demoting { new_fence: Fence(2), dest_delivered: false }",
        "state unchanged by the stray acks"
    );
    assert_eq!(
        snap.sagas[0].since.0, since_parked.0,
        "the staleness anchor is NOT reset by a stray same-state ack"
    );
    assert!(
        snap.universe_tick > since_parked.0,
        "the clock DID advance — proving `since` was held, not re-stamped to `now`"
    );
}

#[test]
fn active_transfers_reports_the_live_triple_and_is_empty_when_idle() {
    // 1d.5b.3d: the typed mid-flight ground truth the AUTHORITY-UNIQUE oracle excuses against —
    // each live saga's (subject, source, dest); empty once tombstoned (post-quiesce ⇒ strict).
    let mut rt = SagaRuntimeRes::default();
    assert!(rt.active_transfers().is_empty());
    rt.sagas.insert(
        XFER,
        LiveSaga {
            ctx: ctx(vd_core::entity_kind::DurabilityClass::Durable, Fence(1)),
            state: SagaState::Demoting {
                new_fence: Fence(2),
                dest_delivered: false,
            },
            gateway: GATEWAY,
            since: UniverseTick(0),
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
    assert_eq!(
        rt.active_transfers(),
        vec![ActiveTransfer {
            subject: subject(),
            source: SOURCE,
            dest: DEST,
        }],
    );
}

/// Build a live saga in `state` for the arrival-classifier tests.
fn live_in(state: SagaState, class: vd_core::entity_kind::DurabilityClass) -> LiveSaga {
    LiveSaga {
        ctx: ctx(class, Fence(1)),
        state,
        gateway: GATEWAY,
        since: UniverseTick(0),
        flushed_pose: None,
        flushed_state: Vec::new(),
        dead_observed_since: None,
        adopt: None,
        opened: UniverseTick(0),
        no_copy: NoCopyRun::default(),
    }
}

#[test]
fn arrival_dest_classifies_every_saga_shape() {
    use vd_core::entity_kind::DurabilityClass::Durable;
    // THE classification table. Every variant of the phase enum appears exactly once, so adding a
    // phase without deciding whether someone is arriving during it breaks this test AND the
    // wildcard-free match. `Done`/`Aborted` are unreachable through the live system (they tombstone
    // in the same barrier they are reached in) — they are covered here or nowhere.
    let arriving = [
        SagaState::AwaitProvision,
        SagaState::Preparing,
        SagaState::Cutting,
        SagaState::Freezing {
            marker_seq: 1,
            frozen_drained: None,
            flushed: false,
        },
        SagaState::CommittingCas {
            marker_seq: 1,
            drained_seq: 1,
        },
        SagaState::BatchCommitting {
            step_id: vd_wire::intershard::TRANSIENT_BATCH_STEP,
        },
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        SagaState::Swapping {
            new_fence: Fence(2),
        },
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        SagaState::Releasing {
            new_fence: Fence(2),
        },
    ];
    for state in arriving {
        assert_eq!(
            arrival_dest(&live_in(state, Durable)),
            Some(TO_REALM),
            "somebody is on their way into the destination during {state:?}"
        );
    }

    let not_arriving = [
        // Compensating / terminal: the subject is going back to the source, or is already settled.
        SagaState::Aborting {
            reason: AbortReason::CasLost,
            awaiting_thaw: false,
            awaiting_abort_ack: false,
        },
        SagaState::Aborted {
            reason: AbortReason::CasLost,
        },
        SagaState::Done {
            new_fence: Fence(2),
        },
        // Re-home: a hand-off between MACHINES, not between PLACES.
        SagaState::ReHoming {
            target: DEST,
            prev_fence: Fence(1),
        },
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: Some(DEST),
        },
    ];
    for state in not_arriving {
        assert_eq!(
            arrival_dest(&live_in(state, Durable)),
            None,
            "no arrival is pending during {state:?}"
        );
    }
}

#[test]
fn arriving_dest_realms_excludes_a_parked_rehome_saga() {
    // THE LEAK THAT WOULD HAVE SHIPPED. A standing re-home fabricates its realm fields and parks
    // indefinitely BY DESIGN, so a naive "every live saga's destination" projection would pin one
    // made-up realm alive forever per orphaned entity, starting at the first machine failure.
    let mut rt = SagaRuntimeRes::default();
    rt.sagas.insert(
        XFER,
        LiveSaga {
            ctx: rehome_ctx(subject(), Fence(1), SOURCE, DEST),
            state: SagaState::ReHoming {
                target: DEST,
                prev_fence: Fence(1),
            },
            gateway: SOURCE,
            since: UniverseTick(0),
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
    assert_eq!(
        rt.arriving_dest_realms(UniverseTick(1), u64::MAX).0,
        BTreeSet::new()
    );
}

#[test]
fn arriving_dest_realms_includes_a_transient_batch_dest() {
    // The gap the source-side keep-alive never covered at all: a batch of non-persistent things
    // (dropped items, debris) crossing over has no per-entity latch, so nothing was demanding its
    // destination. The shield is class-blind — ONE machinery, both durability classes (HR2).
    let mut rt = SagaRuntimeRes::default();
    rt.sagas.insert(
        XFER,
        live_in(
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence: Fence(2),
            },
            vd_core::entity_kind::DurabilityClass::Transient,
        ),
    );
    assert_eq!(
        rt.arriving_dest_realms(UniverseTick(1), u64::MAX).0,
        BTreeSet::from([TO_REALM]),
        "a transient batch's destination is shielded exactly like a player's"
    );
}

#[test]
fn arriving_dest_realms_is_empty_after_the_saga_tombstones() {
    // The shield has no clearing path to forget because it is derived, not stored: the same
    // `remove` that tombstones the saga retires the shield, in the same barrier, for free.
    let mut rt = SagaRuntimeRes::default();
    rt.sagas.insert(
        XFER,
        live_in(
            SagaState::Promoting {
                new_fence: Fence(2),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: None,
            },
            vd_core::entity_kind::DurabilityClass::Durable,
        ),
    );
    assert_eq!(
        rt.arriving_dest_realms(UniverseTick(1), u64::MAX).0,
        BTreeSet::from([TO_REALM])
    );
    rt.sagas.remove(&XFER);
    assert_eq!(
        rt.arriving_dest_realms(UniverseTick(1), u64::MAX).0,
        BTreeSet::new()
    );
}

#[test]
fn deadline_for_maps_every_phase_to_its_risk_class() {
    // Slice 2a: pre-freeze/freeze/aborting → the LARGE destructive abort deadline; committing/
    // post-commit → the cheap redrive deadline; terminal → u64::MAX (never fires).
    let t = SagaTuning {
        redrive_deadline_ticks: 8,
        abort_deadline_ticks: 24,
    };
    for s in [
        SagaState::AwaitProvision,
        SagaState::Preparing,
        SagaState::Cutting,
        SagaState::Freezing {
            marker_seq: 0,
            frozen_drained: None,
            flushed: false,
        },
        SagaState::Aborting {
            reason: AbortReason::CutTimeout,
            awaiting_thaw: true,
            awaiting_abort_ack: true,
        },
    ] {
        assert_eq!(deadline_for(&s, &t), 24, "{s:?} uses the abort deadline");
    }
    for s in [
        SagaState::CommittingCas {
            marker_seq: 0,
            drained_seq: 0,
        },
        SagaState::BatchCommitting { step_id: 11 },
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitPromote,
            new_fence: Fence(2),
        },
        SagaState::Swapping {
            new_fence: Fence(2),
        },
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        SagaState::ReHoming {
            target: NodeId(4),
            prev_fence: Fence(2),
        },
        SagaState::Releasing {
            new_fence: Fence(2),
        },
    ] {
        assert_eq!(deadline_for(&s, &t), 8, "{s:?} uses the redrive deadline");
    }
    assert_eq!(
        deadline_for(
            &SagaState::Done {
                new_fence: Fence(2)
            },
            &t
        ),
        u64::MAX
    );
    assert_eq!(
        deadline_for(
            &SagaState::Aborted {
                reason: AbortReason::CutTimeout
            },
            &t
        ),
        u64::MAX
    );
}

/// Inject a live saga directly (controlled state + `since`) for the producer tests.
fn inject_saga(runtime: &mut SagaRuntimeRes, state: SagaState, since: UniverseTick) {
    inject_saga_ctx(
        runtime,
        ctx(DurabilityClass::Durable, Fence(1)),
        state,
        since,
    );
}

/// Inject a live saga with its whole context: its id (`ctx.transfer`), its thing and its parties. ★ F8-2 (ruling
/// PH61; the step 1 plan's §3.91 item 3 (a)): a test sets the context at the insert and never changes it after the
/// insert, as the orchestrator does (the index of the live hand-overs by their thing reads it at the insert).
fn inject_saga_ctx(
    runtime: &mut SagaRuntimeRes,
    ctx: SagaCtx,
    state: SagaState,
    since: UniverseTick,
) {
    runtime.sagas.insert(
        ctx.transfer,
        LiveSaga {
            ctx,
            state,
            gateway: GATEWAY,
            since,
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
}

/// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): THE HEAD OF THE HAND-OVER'S SESSION, which the gateway's login
/// grants before any hand-over in the cluster (a crossing request starts no hand-over without it). A directory built by
/// hand states it wherever a deadline must re-drive a player's hand-over: without it the session has ended, and the
/// deadline ends the hand-over (G-SESSION-ENDED).
fn session_head(dir: &mut DirectoryCore) {
    let _ = dir.grant(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
        UniverseTick(0),
    );
}

/// Who holds what a test's hand-over names ([`HeldBy`]): its thing, the realm of its flushed place and the realm that it left.
/// The realm that it goes into is with its destination.
fn held_by(thing: Option<NodeId>, place: Option<NodeId>, left: Option<NodeId>) -> HeldBy {
    HeldBy {
        thing,
        place,
        left,
        entered: Some(DEST),
    }
}

/// ★ F8-14c: what a hand-over's rules read where no launcher says a word and the renewals are off (a horizon of 0).
fn wire_only(liveness: &LivenessTracker) -> Deaths<'_> {
    Deaths {
        liveness,
        ended: &|_node| false,
        horizon: 0,
    }
}

/// A directory that names the holder of each of these realms, at the fence 1.
fn realms_held_by(holders: &[(RealmId, NodeId)]) -> DirectoryCore {
    let mut dir = DirectoryCore::new(DirectoryTuning::default());
    for (realm, node) in holders {
        let (key, holder) = (DirectoryKey::Realm(*realm), AuthorityRef::Shard(*node));
        let _ = dir.grant(key, holder, Fence(1), UniverseTick(0));
    }
    dir
}

fn flows_to_node(outbox: &OutboundBox, node: NodeId) -> Vec<InterShardFlow> {
    outbox
        .0
        .iter()
        .filter(|(to, _, _, _)| *to == node)
        .filter_map(|(_, _, b, _)| postcard::from_bytes(b).ok())
        .collect()
}

#[test]
fn scan_deadlines_re_drives_a_due_saga_re_arms_it_and_skips_a_fresh_one() {
    // THE R1 cure: a post-commit (Demoting) saga whose ack was lost re-drives at the redrive
    // deadline (8); the re-arm (since←now) means it fires at most ONCE per window, never every tick.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive=8, abort=24
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    inject_saga(
        &mut runtime,
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        UniverseTick(0),
    );

    // BELOW the deadline (now=7 < 8): nothing re-driven.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(7),
    );
    assert!(outbox.0.is_empty(), "below the deadline: no re-drive");

    // AT the deadline (now=8): Timeout → Demoting re-emits the Demote to the SOURCE.
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    let expected = InterShardFlow::Demote(DemoteCmd {
        transfer: XFER,
        subject: subject(),
        new_owner_fence: Fence(2),
        step_id: DEMOTE_STEP,
    });
    assert!(
        flows_to_node(&outbox, SOURCE).contains(&expected),
        "the deadline producer re-drove the Demote: {:?}",
        outbox.0
    );

    // RE-ARM: `since` refreshed to 8, so the next scan within the window (now=9, 9-8=1 < 8) is silent.
    let mut outbox2 = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox2,
        EpochId(1),
        UniverseTick(9),
    );
    assert!(
        outbox2.0.is_empty(),
        "within the re-armed window: no second re-drive (no per-tick storm)"
    );
}

#[test]
fn scan_deadlines_re_drives_a_parked_aborting_saga() {
    // finding #6: a saga PARKED in Aborting (a dropped compensator ack) is re-driven by the
    // producer — at the LARGE abort deadline (24) — re-emitting BOTH outstanding compensators.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    inject_saga(
        &mut runtime,
        SagaState::Aborting {
            reason: AbortReason::FreezeTimeout,
            awaiting_thaw: true,
            awaiting_abort_ack: true,
        },
        UniverseTick(0),
    );

    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(23),
    );
    assert!(outbox.0.is_empty(), "below the abort deadline: no re-drive");

    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(24),
    );
    let to_gateway = flows_to_node(&outbox, GATEWAY);
    assert!(
        to_gateway.contains(&InterShardFlow::Saga(TransferControl::ThawSource {
            transfer: XFER,
            session: SESSION,
        })),
        "the producer re-drove ThawSource: {to_gateway:?}"
    );
    assert!(
        to_gateway.contains(&InterShardFlow::Saga(TransferControl::AbortTransfer {
            transfer: XFER,
            session: SESSION,
        })),
        "the producer re-drove AbortTransfer: {to_gateway:?}"
    );
}

#[test]
fn scan_deadlines_self_promotes_a_demoting_saga_with_a_confirmed_dead_source() {
    // D-37 CELL 1: a DUE post-commit `Demoting` saga whose SOURCE is confirmed-dead self-promotes the
    // already-committed live dest — re-driving the ordered Demote toward the corpse would PARK forever.
    // The producer injects SourceUnreachable (non-destructive, the cheap redrive deadline; n==1 confirms
    // on the first NodeUnreachable), the FSM transitions Demoting→Promoting and emits the Promote to the
    // DEST (NOT a Demote toward the dead source). The saga stays LIVE — Promoting awaits PromoteAck +
    // DestDelivered (the Releasing gate, never Done-on-promote: the D-36 starved-watermark caveat holds).
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive=8
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    inject_saga(
        &mut runtime,
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        UniverseTick(0),
    );
    // ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89 item 8): the notice comes in the inbox of tick 7, and
    // the scan of tick 8 reads it, as `drive_sagas` runs them (the scan of a tick before its inbox). The test recorded
    // the notice at tick 8 and scanned at tick 8, an order that the runtime never runs; the reassign horizon is strict
    // (`now > F`, as the reaper's), so that scan read a death not past its horizon and re-drove the demote.
    runtime.liveness.record_unreachable(SOURCE, UniverseTick(7)); // confirmed dead (n == 1)
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert!(
        flows_to_node(&outbox, DEST).contains(&InterShardFlow::Promote(PromoteCmd {
            transfer: XFER,
            subject: subject(),
            new_fence: Fence(2),
            step_id: PROMOTE_STEP,
            source: SOURCE,
        })),
        "the dead-source Demoting saga self-promotes the committed dest: {:?}",
        outbox.0
    );
    assert!(
        flows_to_node(&outbox, SOURCE).is_empty(),
        "no Demote is re-driven toward the dead source"
    );
    assert_eq!(
        runtime.live(),
        1,
        "still LIVE — Promoting awaits PromoteAck + DestDelivered (never Done-on-promote, D-36)"
    );
    assert_eq!(runtime.source_unreachable_resolutions(), 1);
}

#[test]
fn select_rehome_target_takes_only_the_pose_realms_live_capable_owner() {
    use std::collections::BTreeMap;
    use vd_sim::capability::{CapRequest, ShardProfile, VoxelGeometry};
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let cartesian = ShardProfile::build(CapRequest {
        voxel: Some(VoxelGeometry::Cartesian),
        ..CapRequest::default()
    })
    .expect("cartesian profile");
    let roster: BTreeMap<NodeId, ShardProfile> = [
        (NodeId(2), cartesian),
        (NodeId(3), empty),
        (NodeId(4), cartesian),
    ]
    .into_iter()
    .collect();
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1
    let req = CapRequest {
        voxel: Some(VoxelGeometry::Cartesian),
        ..CapRequest::default()
    };
    // The pose realm's live, capable owner IS the target — other live capable nodes are NEVER
    // considered (the realm-blind pick was the audit's critical: a receiver refuses a pose it
    // cannot place, so only the placeable owner may be named).
    assert_eq!(
        select_rehome_target(&req, Some(NodeId(4)), &roster, &wire_only(&liveness)),
        Some(NodeId(4)),
        "the pose realm's live capable owner is the target"
    );
    // A DEAD owner ⇒ None (park; the next scan fire re-resolves the head) — even with other
    // live capable nodes in the roster.
    liveness.record_unreachable(NodeId(4), UniverseTick(5));
    assert_eq!(
        select_rehome_target(&req, Some(NodeId(4)), &roster, &wire_only(&liveness)),
        None,
        "a dead owner parks the saga; no realm-blind fallback exists"
    );
    // An INCAPABLE owner (profile cannot satisfy the caps) ⇒ None — never a forced re-home.
    assert_eq!(
        select_rehome_target(&req, Some(NodeId(3)), &roster, &wire_only(&liveness)),
        None,
        "an incapable owner parks the saga"
    );
    // An owner ABSENT from the static roster (a demand-spawned shard) is accepted: hosting the
    // pose's realm is the strongest capability statement available.
    assert_eq!(
        select_rehome_target(&req, Some(NodeId(77)), &roster, &wire_only(&liveness)),
        Some(NodeId(77)),
        "a demand-spawned owner outside the roster is accepted"
    );
}

#[test]
fn select_rehome_target_parks_without_a_pose_realm_owner_and_serves_an_empty_req() {
    use std::collections::BTreeMap;
    use vd_sim::capability::{CapRequest, ShardProfile};
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let liveness = LivenessTracker::new(LivenessTuning::default());
    let only_stub: BTreeMap<NodeId, ShardProfile> = [(NodeId(3), empty)].into_iter().collect();
    // NO resolvable pose-realm owner (no stashed pose / a frame with no single realm owner /
    // no directory record) ⇒ None — the saga PARKS honestly; the roster is never scanned.
    assert_eq!(
        select_rehome_target(
            &CapRequest::default(),
            None,
            &only_stub,
            &wire_only(&liveness)
        ),
        None,
        "no placeable owner ⇒ park; there is no realm-blind fallback"
    );
    // For the P3 EMPTY (bare-point) req, a live stub owner IS the target.
    assert_eq!(
        select_rehome_target(
            &CapRequest::default(),
            Some(NodeId(3)),
            &only_stub,
            &wire_only(&liveness)
        ),
        Some(NodeId(3)),
        "an empty bare-point req is satisfied by the live stub owner"
    );
}

#[test]
fn rehome_event_for_promoting_dead_dest_rehomes_past_budget_else_redrives() {
    // D-37 CELL 2 producer — the 4 corners of the Promoting-dead-dest branch (HR5: all covered here in
    // the monomorphic helper). ctx: source=SOURCE(2), dest=DEST(3). abort_deadline=24 (SagaTuning::default).
    let tuning = SagaTuning::default();
    let c = ctx(DurabilityClass::Durable, Fence(1));
    let promoting = SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: None,
    };
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let roster: BTreeMap<NodeId, ShardProfile> = [(NodeId(9), empty)].into_iter().collect();
    let req = CapRequest::default();
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1

    // (i) dest HEALTHY (not confirmed dead) → Timeout, and a stale budget is cleared.
    let mut dos = Some((DEST, UniverseTick(5)));
    let ev = rehome_event_for(
        &promoting,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(30),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(ev, SagaEvent::Timeout);
    assert_eq!(dos, None, "a healthy dest clears the stale abort budget");

    // Confirm DEST dead (n == 1 → one notice confirms).
    liveness.record_unreachable(DEST, UniverseTick(0));
    // (ii) dest DEAD but WITHIN the abort budget → cheap Timeout re-drive (budget anchored at first fire).
    let mut dos = None;
    let ev = rehome_event_for(
        &promoting,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(0),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(ev, SagaEvent::Timeout);
    assert_eq!(
        dos,
        Some((DEST, UniverseTick(0))),
        "the abort budget anchors on the first dead observation (keyed by the dead node)"
    );
    let ev = rehome_event_for(
        &promoting,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(10),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::Timeout,
        "still within the 24-tick budget at tick 10"
    );

    // (iii) dest DEAD, PAST budget, a capable LIVE target exists → ReHomeTo{target}.
    let ev = rehome_event_for(
        &promoting,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(24),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::ReHomeTo { target: NodeId(9) },
        "past budget → forward re-home to the live target"
    );

    // (iv) dest DEAD, PAST budget, NO placeable owner (no resolvable pose-realm head) → Timeout
    // (stay PARKED, honest) — the roster is never a fallback.
    let mut dos = Some((DEST, UniverseTick(0)));
    let ev = rehome_event_for(
        &promoting,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(24),
        &roster,
        &req,
        &held_by(Some(DEST), None, None),
    );
    assert_eq!(
        ev,
        SagaEvent::Timeout,
        "no placeable live owner → the saga stays parked (honest)"
    );
}

#[test]
fn deliver_rehome_to_commits_to_the_target_and_emits_the_dedicated_adopt() {
    // D-37 CELL 2 executor: a Promoting saga whose committed dest is now dead, delivered ReHomeTo
    // {target}, re-homes onto the live target. ReHomeCommit re-points commit_cas to the target (the
    // fence-monotone bump 1→2 strictly stales the dead dest AND names the target BEFORE the adopt);
    // CasWon → Promoting + ReHomeAdopt emits the DEDICATED ReHome envelope from the stashed pose.
    // Covers the ReHomeCommit + ReHomeAdopt executor arms + emit_rehome's Some arm end-to-end.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    // The subject is committed to the (now-dead) DEST at Fence(1) — the re-home CAS expectation.
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new()); // the adopt payload
    let target = NodeId(9);
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(5),
        XFER,
        SagaEvent::ReHomeTo { target },
    );
    // The directory now names the live TARGET at the bumped fence (fence-monotone 1 → 2).
    let head = dir.head(subject()).expect("subject still recorded");
    assert_eq!(
        head.authority,
        AuthorityRef::Shard(target),
        "re-home committed authority to the live target"
    );
    assert_eq!(
        head.fence,
        Fence(2),
        "fence-monotone bump (1→2) strictly stales the dead dest"
    );
    // The DEDICATED ReHome adopt (NOT a Promote) was emitted to the target from the stashed pose.
    let expected = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    assert!(
        flows_to_node(&outbox, target).contains(&expected),
        "the dedicated ReHome adopt was emitted to the target: {:?}",
        outbox.0
    );
}

#[test]
fn a_rehomed_promoting_redrives_the_adopt_to_the_live_target_via_scan_deadlines() {
    // D-37 Slice 2d END-TO-END — the SELF-SUFFICIENT re-drive proven through the FULL producer chain
    // (scan_deadlines → rehome_event_for → deliver → FSM Some-arm → emit_rehome), NOT just the FSM unit.
    // A Promoting saga that ALREADY re-homed (`rehome_target: Some(target)`, the directory naming the
    // LIVE target at the bumped fence) is driven past the redrive deadline → rehome_event_for returns
    // Timeout (the owner is alive, keyed on `dir.head` not `ctx.dest`) → the FSM Some-arm emits
    // A::ReHomeAdopt → emit_rehome RE-SENDS the dedicated ReHome to the target from the stashed pose.
    // This proves the ORCHESTRATOR OWNS the adopt re-drive (no transport at-least-once needed) and is
    // the regression guard the CELL-2 crash matrix LACKS: the matrix's FIRST adopt lands over the perfect
    // FaultFabric link so it never runs this arm — reverting the Some-arm to always-Promote leaves the
    // matrix green but REDs this test (it would aim a Promote at the dead `ctx.dest`, not a ReHome at the
    // live target). Fence-monotone holds: re-driving the ADOPT re-bumps nothing (only ReHomeCommit bumps).
    let target = NodeId(9);
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive deadline = 8
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    // POST-re-home directory state: the subject is committed to the LIVE target at the bumped Fence(2).
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(target),
        Fence(2),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: Some(target),
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new()); // the adopt payload, re-read on every re-drive
    // The producer drives the DUE saga (now=8 >= redrive 8); a LIVE owner ⇒ Timeout (not ReHomeTo).
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    // The dedicated ReHome adopt was RE-EMITTED to the live target from the stashed pose.
    let expected = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    assert!(
        flows_to_node(&outbox, target).contains(&expected),
        "the re-drive re-sent the dedicated ReHome adopt to the live target: {:?}",
        outbox.0
    );
    // NOT a Promote at the (dead) original dest — the explicit regression guard for the Some-arm. ★ CORRECTED by F6-1
    // (ruling PH55; the step 1 plan's §3.86 item 4; predicted before the run): the one message there is the order to
    // demote at the re-home's fence, so a copy that the dead dest kept stops if its shard comes back.
    assert_eq!(
        flows_to_node(&outbox, DEST),
        vec![demote_flow(Fence(2))],
        "the re-drive does NOT aim a Promote at the dead original dest, only the order to demote: {:?}",
        outbox.0
    );
    // Re-driving the ADOPT re-bumps nothing; the saga stays live (forward-only re-drive).
    assert_eq!(
        dir.head(subject()).expect("subject recorded").fence,
        Fence(2),
        "re-driving the adopt does not re-bump the fence (only ReHomeCommit bumps)"
    );
    assert_eq!(runtime.live(), 1, "the re-drive keeps the saga live");
}

/// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): the ordered `Demote` of the test's subject at `fence`, as the
/// orchestrator sends it.
fn demote_flow(fence: Fence) -> InterShardFlow {
    InterShardFlow::Demote(vd_wire::intershard::DemoteCmd {
        transfer: XFER,
        subject: subject(),
        new_owner_fence: fence,
        step_id: vd_wire::intershard::DEMOTE_STEP,
    })
}

/// ★ F6-1: the re-home's adopt of the test's subject at `fence`, from the stashed pose.
fn re_home_flow(fence: Fence) -> InterShardFlow {
    InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: fence,
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    })
}

/// ★ G-DEMOTE-FORMER (F6-1; ruling PH55; the step 1 plan's §3.86 item 4; written before its run): a re-home moves the
/// player away from the shards that its hand-over named, and the orchestrator orders each of them to demote at the
/// re-home's fence, once at each commit:
/// 1. A first re-home: the commit named the first destination (DEST) at fence 1. The re-home to NodeId(9) orders DEST to
///    demote at fence 2, and nothing else goes to DEST. The target gets the adopt and no order to demote.
/// 2. A second re-home: the first re-home's target (NodeId(9)) died too. The re-home to NodeId(11) orders NodeId(9) and
///    DEST to demote at fence 3, one order each. The new target gets the adopt and no order to demote.
///
/// Example: a player's commit named the galaxy; the galaxy's links were cut; a re-home took the player back to System 7.
#[test]
fn g_demote_former_a_re_home_orders_each_former_holder_to_demote() {
    let (first, second) = (NodeId(9), NodeId(11));
    let re_home = |named: NodeId, fence: Fence, rehome_target: Option<NodeId>, target: NodeId| {
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        let mut dir = DirectoryCore::new(DirectoryTuning {
            lease_ttl_ticks: 10_000,
            ..DirectoryTuning::default()
        });
        let _ = dir.grant(
            subject(),
            AuthorityRef::Shard(named),
            fence,
            UniverseTick(0),
        );
        inject_saga(
            &mut runtime,
            SagaState::Promoting {
                new_fence: fence,
                promote_acked: false,
                dest_delivered: false,
                rehome_target,
            },
            UniverseTick(0),
        );
        stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
        let mut outbox = OutboundBox::default();
        deliver(
            &mut runtime,
            &mut dir,
            &mut outbox,
            EpochId(1),
            UniverseTick(5),
            XFER,
            SagaEvent::ReHomeTo { target },
        );
        outbox
    };
    let once = re_home(DEST, Fence(1), None, first);
    assert_eq!(
        flows_to_node(&once, DEST),
        vec![demote_flow(Fence(2))],
        "1. the first destination is ordered to demote at the re-home's fence, once: {:?}",
        once.0
    );
    assert_eq!(
        (
            flows_to_node(&once, first).contains(&re_home_flow(Fence(2))),
            flows_to_node(&once, first).contains(&demote_flow(Fence(2))),
        ),
        (true, false),
        "1. (the adopt, an order to demote) at the target: {:?}",
        once.0
    );
    let twice = re_home(first, Fence(2), Some(first), second);
    assert_eq!(
        (flows_to_node(&twice, first), flows_to_node(&twice, DEST)),
        (vec![demote_flow(Fence(3))], vec![demote_flow(Fence(3))]),
        "2. the first re-home's target and the first destination are each ordered to demote once: {:?}",
        twice.0
    );
    assert_eq!(
        (
            flows_to_node(&twice, second).contains(&re_home_flow(Fence(3))),
            flows_to_node(&twice, second).contains(&demote_flow(Fence(3))),
        ),
        (true, false),
        "2. (the adopt, an order to demote) at the new target: {:?}",
        twice.0
    );
}

/// ★ G-OWN-PROMOTE-ACK (F6-1; ruling PH55; the step 1 plan's §3.86 item 4; written before its run): in `Promoting`, only
/// the promoter's `PromoteAck` moves the saga: the re-home's target where the hand-over re-homed, else its first
/// destination. Another node's `PromoteAck` there moves nothing and is counted. Every other acknowledgement, and a
/// `PromoteAck` in another state or with no saga, goes on as before. Example: a player's commit named the galaxy (DEST);
/// a re-home took the player back to System 7 (NodeId(9)); the galaxy's late acknowledgement of its promote moves
/// nothing, and System 7's acknowledgement of its adopt moves the saga.
#[test]
fn g_own_promote_ack_only_the_promoter_moves_its_saga() {
    let promote_ack = TransferControlAck::PromoteAck { transfer: XFER };
    let promoting = |rehome_target| SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: false,
        dest_delivered: false,
        rehome_target,
    };
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    inject_saga(&mut runtime, promoting(Some(NodeId(9))), UniverseTick(0));
    // ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): each of the two computers has the realm that it speaks
    // for: the hand-over's realm is with the first destination, and System 7, where the flushed place stands, with the target.
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let dir = realms_held_by(&[(TO_REALM, DEST), (FROM_REALM, NodeId(9))]);
    assert_eq!(
        (
            ack_moves_its_saga(&mut runtime, &dir, DEST, &promote_ack),
            ack_moves_its_saga(&mut runtime, &dir, NodeId(9), &promote_ack),
            ack_moves_its_saga(
                &mut runtime,
                &dir,
                DEST,
                &TransferControlAck::DemoteAck { transfer: XFER }
            ),
        ),
        (false, true, true),
        "(the first destination's PromoteAck, the target's, a DemoteAck): a re-homed saga moves on its target's only"
    );
    inject_saga(&mut runtime, promoting(None), UniverseTick(0));
    assert_eq!(
        (
            ack_moves_its_saga(&mut runtime, &dir, DEST, &promote_ack),
            ack_moves_its_saga(&mut runtime, &dir, NodeId(9), &promote_ack),
        ),
        (true, false),
        "(the first destination's PromoteAck, another node's): a saga that did not re-home moves on its first \
         destination's only"
    );
    inject_saga(
        &mut runtime,
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        UniverseTick(0),
    );
    assert_eq!(
        (
            ack_moves_its_saga(&mut runtime, &dir, NodeId(9), &promote_ack),
            ack_moves_its_saga(
                &mut runtime,
                &dir,
                DEST,
                &TransferControlAck::PromoteAck {
                    transfer: TransferId(5)
                }
            ),
        ),
        (true, true),
        "(a PromoteAck in Demoting, a PromoteAck with no saga): they go on as before"
    );
    assert_eq!(
        runtime.promote_acks_foreign(),
        2,
        "the two foreign PromoteAcks are counted"
    );
}

// ===== ★ G-FLUSH-REJECT at the orchestrator (F6-3; rulings PH55 and PH57; the step 1 plan's §3.86 item 6) =====

/// ★ F6-3: the refusal of a flush as a shard sends it — `Rejected` for `transfer` at the step `step_id`.
fn flush_refusal(transfer: TransferId, step_id: u32) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::Rejected {
        transfer_id: transfer,
        step_id,
        reason: vd_wire::intershard::TransferStepRejectReason::SpatialPrecondition,
    })
}

/// ★ F6-3: the source's shard (or, with `from_dest`, the destination's) sends `flow` to the orchestrator, which steps.
fn shard_sends(rig: &mut Rig, from_dest: bool, flow: &InterShardFlow) {
    let peer = if from_dest {
        &mut rig.dest
    } else {
        &mut rig.source
    };
    peer.send(
        ORCH,
        MsgClass::Saga,
        vd_sim::io::bytes(postcard::to_allocvec(flow).expect("encode")),
    )
    .expect("sent");
    rig.settle();
}

/// ★ F6-3: the state of a player's hand-over that waits for its flush, after the gateway's cut at seq 42.
const WAITS_FOR_ITS_FLUSH: SagaState = SagaState::Freezing {
    marker_seq: 42,
    frozen_drained: None,
    flushed: false,
};

/// ★ F6-3: a rig whose player's hand-over — its crossing request out of System 7 at fence 1 — waits for its flush: the
/// gateway prepared and cut, and the orchestrator sent the freeze to the gateway and the flush to the source. Every drain
/// is empty.
fn a_player_waits_for_its_flush() -> (Rig, TransferId) {
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();
    let transfer = crossing_xfer();
    rig.ack(TransferControlAck::Prepared {
        transfer,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer,
        marker_seq: 42,
    });
    assert_eq!(rig.saga_state(transfer), WAITS_FOR_ITS_FLUSH);
    assert!(
        decoded(&rig.drain_source()).contains(&InterShardFlow::FlushSource(
            vd_wire::intershard::FlushSource {
                transfer,
                subject: subject(),
                step_id: FLUSH_SOURCE_STEP,
                to_realm: TO_REALM,
                to_parent: Some(FROM_REALM),
            }
        )),
        "the flush went to the source"
    );
    let _ = (rig.drain_dest(), rig.drain_gateway());
    (rig, transfer)
}

/// ★ F6-3: the two counters of the source's refusals: (those that cancelled their hand-over, those that moved nothing).
fn flush_refusal_counts(rig: &mut Rig) -> (u64, u64) {
    (
        rig.count(SagaRuntimeRes::flush_refusals),
        rig.count(SagaRuntimeRes::flush_refusals_foreign),
    )
}

/// ★ G-FLUSH-REJECT (a) (F6-3; rulings PH55 and PH57; the step 1 plan's §3.86 item 6; written before its run): the
/// source's `Rejected` at the flush's step, while a player's hand-over waits for its flush, cancels the hand-over: the
/// freeze aborts with its thaw, and when the gateway has answered both compensators, the source gets the abort. Example:
/// a player flies out of System 7 and turns back; at the flush it is inside again, System 7 refuses, and the hand-over
/// aborts at once, not at the freeze's deadline 24 ticks later.
///
/// Predicted on today's code: FAILED (the refusal is dropped, and the hand-over waits in `Freezing`).
#[test]
fn g_flush_reject_a_the_sources_refusal_cancels_a_players_hand_over() {
    let (mut rig, transfer) = a_player_waits_for_its_flush();
    shard_sends(&mut rig, false, &flush_refusal(transfer, FLUSH_SOURCE_STEP));
    assert_eq!(
        rig.saga_state(transfer),
        SagaState::Aborting {
            reason: AbortReason::Cancelled,
            awaiting_thaw: true,
            awaiting_abort_ack: true,
        },
        "the freeze aborts with its thaw"
    );
    let to_gateway = rig.drain_gateway();
    for command in [
        TransferControl::ThawSource {
            transfer,
            session: CROSSING_SESSION,
        },
        TransferControl::AbortTransfer {
            transfer,
            session: CROSSING_SESSION,
        },
    ] {
        assert!(
            to_gateway.contains(&saga_wire(command)),
            "the gateway gets {command:?}"
        );
    }
    assert_eq!(flush_refusal_counts(&mut rig), (1, 0));
    rig.ack(TransferControlAck::SourceThawed { transfer });
    rig.ack(TransferControlAck::Aborted { transfer });
    assert_eq!(rig.live(), 0, "the hand-over ended");
    rig.settle();
    assert!(
        decoded(&rig.drain_source()).contains(&InterShardFlow::CrossingAborted(
            vd_wire::intershard::CrossingAborted {
                subject: subject(),
                transfer,
            }
        )),
        "the source gets the abort"
    );
}

/// ★ G-FLUSH-REJECT (a2) (F6-3; written before its run): the source's `Rejected` at the flush's step cancels a hull's
/// walk, which opens at its flush: it aborts at once, as at its deadline, and the source gets the abort. Example: a
/// pilot's hull asked to leave System 7, and its led point is back inside at the flush; System 7 refuses, and the hull
/// never goes to the galaxy.
///
/// Predicted on today's code: FAILED (the refusal is dropped, and the walk waits in `Freezing`).
#[test]
fn g_flush_reject_a2_the_sources_refusal_cancels_a_hulls_walk() {
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    let transfer = crossing_transfer_id(hull_key(), Fence(1), 0);
    assert_eq!(rig.live(), 1, "the walk waits for its flush");
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    shard_sends(&mut rig, false, &flush_refusal(transfer, FLUSH_SOURCE_STEP));
    assert_eq!(rig.live(), 0, "the walk aborts at once");
    assert_eq!(flush_refusal_counts(&mut rig), (1, 0));
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .pending_abort_replies_len(),
        1,
        "the abort's reply to the source is recorded"
    );
    // ★ CORRECTED AFTER THE RUN (FAILED AS WRITTEN: "after one settle"): the reply's first send waits for the re-send's
    // cadence (`redrive_deadline_ticks`, 8) from the orchestrator's tick 0, and this rig ends the walk before its tick 8.
    // A real orchestrator's clock is past 8 at any crossing. So the reply comes within 8 settles.
    let aborted = InterShardFlow::CrossingAborted(vd_wire::intershard::CrossingAborted {
        subject: hull_key(),
        transfer,
    });
    let mut settles = 0;
    let mut got = false;
    while !got & (settles < 8) {
        rig.settle();
        settles += 1;
        got = decoded(&rig.drain_source()).contains(&aborted);
    }
    assert!(got, "the source gets the abort within 8 settles");
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(hull_key())
            .map(|head| (head.authority, head.fence)),
        Some((AuthorityRef::Shard(SOURCE), Fence(1))),
        "the hull stays with its source at its fence"
    );
}

/// ★ G-FLUSH-REJECT (b) to (e) (F6-3; written before its run): a refusal that is not the source's answer to the flush that
/// its hand-over waits for changes nothing — (b) the same refusal from another shard (the destination), (c) the source's
/// refusal at another step, (d) the source's refusal after its flush landed (the hand-over holds the pose and waits for
/// the gateway's freeze; a refusal now is a late or doubled answer), and (e) a refusal for a hand-over that is not live (a
/// late copy). Example (d): a copy of System 7's flush came twice; the first copy shipped the player's place; a refusal
/// of the second copy does not abort a hand-over whose place is in hand.
///
/// Predicted on today's code: each hand-over unchanged, PASS; the counter of the refusals that moved nothing stays 0
/// there, FAILED for (b), (d) and (e) (the counters are added with no logic before the run).
#[test]
fn g_flush_reject_b_to_e_another_refusal_changes_nothing() {
    // (b) from the destination's shard.
    let (mut rig, transfer) = a_player_waits_for_its_flush();
    shard_sends(&mut rig, true, &flush_refusal(transfer, FLUSH_SOURCE_STEP));
    let b = (rig.saga_state(transfer), rig.drain_gateway().is_empty());
    let b_counts = flush_refusal_counts(&mut rig);
    // (c) from the source, at another step.
    let (mut rig, transfer) = a_player_waits_for_its_flush();
    shard_sends(
        &mut rig,
        false,
        &flush_refusal(transfer, STUB_CROSSING_STEP),
    );
    let c = (rig.saga_state(transfer), rig.drain_gateway().is_empty());
    let c_counts = flush_refusal_counts(&mut rig);
    // (d) from the source, after its flush landed.
    let (mut rig, transfer) = a_player_waits_for_its_flush();
    shard_sends(
        &mut rig,
        false,
        &InterShardFlow::TransferAck(TransferAck::SourceFlushed {
            transfer_id: transfer,
            step_id: FLUSH_SOURCE_STEP,
            pose: flushed_pose(),
            drained_seq: 41,
            state: vec![],
        }),
    );
    shard_sends(&mut rig, false, &flush_refusal(transfer, FLUSH_SOURCE_STEP));
    let d = (rig.saga_state(transfer), rig.drain_gateway().is_empty());
    let d_counts = flush_refusal_counts(&mut rig);
    // (e) for a hand-over that is not live.
    let (mut rig, transfer) = a_player_waits_for_its_flush();
    shard_sends(
        &mut rig,
        false,
        &flush_refusal(TransferId(5), FLUSH_SOURCE_STEP),
    );
    let e = (rig.saga_state(transfer), rig.drain_gateway().is_empty());
    let e_counts = flush_refusal_counts(&mut rig);
    // ★ RESTATED (F8-16a, rule 18): the hand-over holds the number of the record that landed.
    let flushed = SagaState::Freezing {
        marker_seq: 41,
        frozen_drained: None,
        flushed: true,
    };
    assert_eq!(
        [b, c, d, e],
        [
            (WAITS_FOR_ITS_FLUSH, true),
            (WAITS_FOR_ITS_FLUSH, true),
            (flushed, true),
            (WAITS_FOR_ITS_FLUSH, true),
        ],
        "(b), (c), (d), (e): each hand-over unchanged, and nothing to the gateway"
    );
    assert_eq!(
        [b_counts, c_counts, d_counts, e_counts],
        [(0, 1), (0, 0), (0, 1), (0, 1)],
        "(b), (c), (d), (e): the refusals that moved nothing are counted, apart from another step's"
    );
}

#[test]
fn rehome_adopt_is_a_loud_no_op_for_a_non_entity_subject_or_missing_pose() {
    // build_rehome / emit_rehome gate on an Entity subject AND a stashed pose (mirrors build/emit_
    // crossing) so the executor ReHomeAdopt arm stays branchless (HR5). A Realm subject (no
    // transfer_subject_entity) ⇒ None; an Entity subject with NO pose ⇒ None; both ⇒ Some.
    let realm_ctx = SagaCtx {
        exterior: false,
        subject: DirectoryKey::Realm(RealmId::System(9)),
        ..ctx(DurabilityClass::Durable, Fence(1))
    };
    assert!(
        build_rehome(&realm_ctx, Fence(2), Some(flushed_pose()), &[], EpochId(1)).is_none(),
        "non-Entity subject ⇒ None"
    );
    let entity_ctx = ctx(DurabilityClass::Durable, Fence(1)); // subject() is an Entity
    assert!(
        build_rehome(&entity_ctx, Fence(2), None, &[], EpochId(1)).is_none(),
        "missing flushed pose ⇒ None"
    );
    assert!(
        build_rehome(&entity_ctx, Fence(2), Some(flushed_pose()), &[], EpochId(1)).is_some(),
        "Entity subject + a stashed pose ⇒ Some"
    );
    // emit_rehome's None arm: a non-Entity re-home adopt emits NOTHING (the LOUD no-op).
    let mut outbox = OutboundBox::default();
    emit_rehome(
        &realm_ctx,
        Fence(2),
        NodeId(9),
        Some(flushed_pose()),
        &[],
        EpochId(1),
        &DirectoryCore::new(DirectoryTuning::default()),
        &mut outbox,
    );
    assert!(
        outbox.0.is_empty(),
        "a non-Entity re-home adopt emits no envelope"
    );
}

/// ★ G-REHOME-RESTORE e (ruling PH33; the step 1 plan's §3.33 gate 3e, written before the run): the re-home carries the
/// thing's own bytes. A saga that holds the source's flushed bytes ships `PoseAndState` with the pose and the bytes
/// verbatim, whatever they hold (the orchestrator never reads them); a saga that holds none ships `PoseOnly`.
#[test]
fn g_rehome_restore_e_the_re_home_carries_the_flushed_bytes_verbatim_or_the_pose_alone() {
    let entity_ctx = ctx(DurabilityClass::Durable, Fence(1));
    let bytes = vec![0x01, 0x00, 0x68, 0xff, 0x2a];
    let whole = build_rehome(
        &entity_ctx,
        Fence(2),
        Some(flushed_pose()),
        &bytes,
        EpochId(1),
    )
    .expect("an Entity subject with a pose");
    let InterShardFlow::ReHome(cmd) = whole else {
        panic!("the dedicated ReHome arm");
    };
    assert_eq!(
        cmd.state,
        ReHomeState::PoseAndState {
            pose: flushed_pose(),
            state: bytes.clone(),
        },
        "the pose and the flushed bytes, verbatim"
    );
    assert_eq!(
        crate::saga_runtime::rehome::rehome_state(flushed_pose(), &[]),
        ReHomeState::PoseOnly(flushed_pose()),
        "no flushed bytes: the pose alone"
    );
    // End to end through the executor: the saga's stashed bytes ride the emitted re-home.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), bytes.clone());
    let target = NodeId(9);
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(5),
        XFER,
        SagaEvent::ReHomeTo { target },
    );
    let expected = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseAndState {
            pose: flushed_pose(),
            state: bytes,
        },
        source: SOURCE,
    });
    assert!(
        flows_to_node(&outbox, target).contains(&expected),
        "the re-home carries the saga's flushed bytes: {:?}",
        outbox.0
    );
}

#[test]
fn deliver_rehome_to_aborts_cleanly_when_the_cas_is_lost() {
    // D-37 rule 3: if another writer moved the fence past prev_fence, the re-home CAS LOSES — the saga
    // is the loser and tombstones as a clean no-op (the entity is alive at the CAS winner; no
    // compensation, no ReHome envelope). Covers the ReHomeCommit executor's Lost arm end-to-end.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    // Drive the head AHEAD (Fence 2 @ SOURCE) of the saga's expectation (Fence 1) — someone else won.
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    let _ = dir.commit_cas(
        subject(),
        Fence(1),
        AuthorityRef::Shard(SOURCE),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(5),
        XFER,
        SagaEvent::ReHomeTo { target: NodeId(9) },
    );
    assert_eq!(
        runtime.live(),
        0,
        "the re-home loser tombstoned (clean no-op)"
    );
    let head = dir.head(subject()).expect("subject still recorded");
    assert_eq!(
        head.authority,
        AuthorityRef::Shard(SOURCE),
        "the CAS winner still owns the entity"
    );
    assert_eq!(
        head.fence,
        Fence(2),
        "the re-home CAS did not bump (it lost)"
    );
    assert!(
        flows_to_node(&outbox, NodeId(9)).is_empty(),
        "no ReHome adopt is emitted to the target when the CAS is lost"
    );
}

#[test]
fn scan_deadlines_resolves_a_batch_handoff_with_a_dead_participant() {
    // D-7d: a DUE `BatchHandoff` saga whose SOURCE is known-dead self-promotes the dest
    // (SourceUnreachable → EmitTransientPromote + Done, counted); whose DEST is dead abandons the
    // source copy (DestUnreachable → EmitTransientAbandon + Done, counted); with NEITHER dead it just
    // RE-DRIVES (Timeout, still live, uncounted). The redrive deadline is 8 (`SagaTuning::default`).
    let mk = || {
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        inject_saga(
            &mut runtime,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence: Fence(2),
            },
            UniverseTick(0),
        );
        runtime
    };
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });

    // SOURCE dead in a POST-ADOPT phase (AwaitPromote) → self-promote the dest (TransientDrop to
    // DEST), tombstone, count once. R-6d3c budget-gated the source-dead path too (so a source that
    // RESTARTS within budget delivers via its outbox replay FIRST): the first confirmed scan RE-DRIVES,
    // the resolution fires only past `abort_deadline_ticks` from the first observation.
    let mut runtime = mk();
    runtime.liveness.record_unreachable(SOURCE, UniverseTick(8));
    let mut outbox = OutboundBox::default();
    // First due scan: source CONFIRMED dead, but the restart-race budget has not elapsed → re-drive.
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        runtime.live(),
        1,
        "the source self-promote waits the restart-race budget — not fired on the first observation"
    );
    assert_eq!(runtime.source_unreachable_resolutions(), 0);
    // After `abort_deadline_ticks` from the first observation: the self-promote fires.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8 + saga::DEFAULT_ABORT_DEADLINE_TICKS),
    );
    // ★ CORRECTED by D2b (slice 2; ruling PH48; the step 1 plan's §3.61): the resolution promotes the dest alone and
    // keeps the saga live in `PromoteAlone` until the dest's proof (before D2b it tombstoned the saga at once).
    assert_eq!(
        runtime.live(),
        1,
        "the dead-source resolution keeps the saga live until the promote's proof"
    );
    // ★ D10: the injected saga holds no adopt id, so its promote is the query (id 0; §3.62 item 4).
    let self_promote = promote_copy(XFER, Fence(2), 0);
    assert!(
        flows_to_node(&outbox, DEST).contains(&self_promote),
        "self-promote to the dest: {:?}",
        outbox.0
    );
    assert_eq!(runtime.source_unreachable_resolutions(), 1);
    assert_eq!(runtime.dest_unreachable_resolutions(), 0);
    assert_eq!(
        runtime.batch_lost_source_crash(),
        0,
        "a POST-adopt source death is a zero-loss self-promote, NOT a counted loss"
    );
    // ★ ADDED by D2b: the next deadline (the redrive deadline, 8 ticks) sends the promote again and counts no
    // second resolution. ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): the dest's proof tells the
    // source that its copy is over (it ended the saga with no word to the source), and the source's word ends the saga.
    let after = UniverseTick(8 + saga::DEFAULT_ABORT_DEADLINE_TICKS + 8);
    let mut outbox = OutboundBox::default();
    scan_deadlines(&mut runtime, &mut dir, &mut outbox, EpochId(1), after);
    assert_eq!(
        (
            flows_to_node(&outbox, DEST).contains(&self_promote),
            runtime.source_unreachable_resolutions(),
            runtime.live(),
        ),
        (true, 1, 1),
        "(the promote again, the dead-source resolutions, the live sagas) at the next deadline"
    );
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        after,
        XFER,
        SagaEvent::DestDropApplied,
    );
    let is_over = InterShardFlow::ReleaseComplete(TransientHandoff {
        transfer: XFER,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(2),
    });
    assert_eq!(
        (flows_to_node(&outbox, SOURCE), runtime.live()),
        (vec![is_over], 1),
        "behind the dest's proof the source is told that its copy is over, and the saga waits for its word"
    );
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        after,
        XFER,
        SagaEvent::SourceRetired,
    );
    assert_eq!(runtime.live(), 0, "the source's word ends the saga");

    // DEST dead → abandon the source copy — but the DESTRUCTIVE abandon (irreversible accounted loss)
    // is gated behind the LARGE abort budget from the FIRST confirmed-dead observation (the CSCALE-1
    // cure): a dest that recovers before the budget elapses must NOT be abandoned.
    let mut runtime = mk();
    runtime.liveness.record_unreachable(DEST, UniverseTick(8));
    let mut outbox = OutboundBox::default();
    // First due scan: dest CONFIRMED dead, but the abort budget has not elapsed → re-drive, not abandon.
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        runtime.live(),
        1,
        "the abandon waits the abort budget — not fired on the first confirmed observation"
    );
    assert_eq!(runtime.dest_unreachable_resolutions(), 0);
    // After `abort_deadline_ticks` from the first observation: the abandon fires.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8 + saga::DEFAULT_ABORT_DEADLINE_TICKS),
    );
    assert_eq!(runtime.live(), 0);
    assert!(
        flows_to_node(&outbox, SOURCE).contains(&InterShardFlow::TransientAbandon(
            TransientHandoff {
                transfer: XFER,
                step_id: TRANSIENT_ABANDON_STEP,
                fence: Fence(2),
            }
        )),
        "abandon to the source: {:?}",
        outbox.0
    );
    assert_eq!(runtime.dest_unreachable_resolutions(), 1);
    assert_eq!(runtime.source_unreachable_resolutions(), 0);

    // NEITHER dead → a plain Timeout re-drive: still live, no resolution counted.
    let mut runtime = mk();
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(runtime.live(), 1, "neither dead → re-drive, not resolve");
    assert_eq!(runtime.source_unreachable_resolutions(), 0);
    assert_eq!(runtime.dest_unreachable_resolutions(), 0);
}

#[test]
fn rehome_event_for_await_adopt_source_dead_emits_pre_adopt_past_budget_else_redrives() {
    // R-6d3c producer discrimination (HR5: all corners in the monomorphic helper). A dead SOURCE in
    // BatchHandoff is now BUDGET-gated (so a restart-within-budget wins its outbox-replay race), and
    // the resolution event is PHASE-discriminated: AwaitAdopt → SourceUnreachablePreAdopt (accounted
    // loss); a post-adopt phase → SourceUnreachable (zero-loss self-promote). abort_deadline=24.
    let tuning = SagaTuning::default();
    let c = ctx(DurabilityClass::Transient, Fence(1));
    let await_adopt = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitAdopt,
        new_fence: Fence(2),
    };
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let roster: BTreeMap<NodeId, ShardProfile> = [(NodeId(9), empty)].into_iter().collect();
    let req = CapRequest::default();
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1

    // (i) source HEALTHY → Timeout, and a stale budget is cleared.
    let mut dos = Some((SOURCE, UniverseTick(5)));
    let ev = rehome_event_for(
        &await_adopt,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(30),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(ev, SagaEvent::Timeout);
    assert_eq!(dos, None, "a healthy source clears the stale budget");

    // Confirm SOURCE dead (n == 1 → one notice confirms).
    liveness.record_unreachable(SOURCE, UniverseTick(0));
    // (ii) source DEAD but WITHIN the restart-race budget → cheap Timeout re-drive (budget anchored).
    let mut dos = None;
    let ev = rehome_event_for(
        &await_adopt,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(0),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(ev, SagaEvent::Timeout);
    assert_eq!(
        dos,
        Some((SOURCE, UniverseTick(0))),
        "the restart-race budget anchors on the first dead observation (keyed by the dead node)"
    );
    let ev = rehome_event_for(
        &await_adopt,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(10),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::Timeout,
        "still within the 24-tick budget at tick 10"
    );

    // (iii) source DEAD, PAST budget, PRE-adopt (AwaitAdopt) → SourceUnreachablePreAdopt (accounted
    // loss, discard-to-dest — NEVER self-promote an empty dest). ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's
    // §3.125, rule B-9): the loss comes only where the source can hold no copy any more (here another node holds the realm
    // that the batch left). While nobody knows that, the source is silent, and the budget stays anchored.
    let mut ev_where = |left_realm_owner: Option<NodeId>| {
        rehome_event_for(
            &await_adopt,
            &c,
            &wire_only(&liveness),
            &mut dos,
            &tuning,
            UniverseTick(24),
            &roster,
            &req,
            &held_by(Some(DEST), Some(NodeId(9)), left_realm_owner),
        )
    };
    assert_eq!(
        [None, Some(SOURCE), Some(NodeId(9))].map(&mut ev_where),
        [
            SagaEvent::SourceSilent,
            SagaEvent::SourceSilent,
            SagaEvent::SourceUnreachablePreAdopt
        ],
        "no record of the realm that the batch left, its record names the source, and another node"
    );
    assert_eq!(dos, None, "the resolution clears the budget");

    // (iv) source DEAD, PAST budget, POST-adopt (AwaitPromote) → SourceUnreachable (NOT PreAdopt) —
    // closes the mis-pairing gap (a post-adopt phase self-promotes; it must never discard an adopted
    // batch).
    let post_adopt = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitPromote,
        new_fence: Fence(2),
    };
    let mut dos = Some((SOURCE, UniverseTick(0)));
    let ev = rehome_event_for(
        &post_adopt,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(24),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::SourceUnreachable,
        "a post-adopt phase resolves as a zero-loss self-promote, NOT a PreAdopt discard"
    );
}

/// ★ D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61): in `PromoteAlone` the dest holds the batch,
/// so a dead source past its budget gives a timeout (the promote again), never a second resolution; a dead dest past
/// its budget gives the abandon. `dest_holds_the_batch` classifies every phase. Example: System 7 died after the
/// galaxy adopted its crate and the saga promotes the galaxy alone; each later deadline only sends the promote again.
#[test]
fn rehome_event_for_promote_alone_never_resolves_the_dead_source_again() {
    let tuning = SagaTuning::default();
    let c = ctx(DurabilityClass::Transient, Fence(1));
    let promote_alone = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::PromoteAlone,
        new_fence: Fence(2),
    };
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let roster: BTreeMap<NodeId, ShardProfile> = [(NodeId(9), empty)].into_iter().collect();
    let req = CapRequest::default();
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1
    liveness.record_unreachable(SOURCE, UniverseTick(0));
    let mut dos = Some((SOURCE, UniverseTick(0)));
    let ev = rehome_event_for(
        &promote_alone,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(24),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        (ev, dos),
        (SagaEvent::Timeout, None),
        "a dead source past its budget in PromoteAlone: a timeout, and the moot source anchor cleared"
    );
    liveness.record_unreachable(DEST, UniverseTick(30));
    let mut dos = None;
    let first = rehome_event_for(
        &promote_alone,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(30),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    let past = rehome_event_for(
        &promote_alone,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(54),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        (first, past),
        (SagaEvent::Timeout, SagaEvent::DestUnreachable),
        "a dead dest in PromoteAlone: a timeout within its budget, the abandon past it"
    );
    let held: Vec<bool> = [
        BatchHandoffPhase::AwaitAdopt,
        BatchHandoffPhase::AwaitRelease,
        BatchHandoffPhase::AwaitPromote,
        BatchHandoffPhase::AwaitComplete,
        BatchHandoffPhase::PromoteAlone,
    ]
    .into_iter()
    .map(dest_holds_the_batch)
    .collect();
    assert_eq!(
        held,
        vec![false, false, false, false, true],
        "the dest decides alone in PromoteAlone, and in no other phase"
    );
}

#[test]
fn rehome_event_for_reanchors_the_budget_on_a_source_dest_cause_switch() {
    // R-6d3c budget-gate regression guard (the post-impl review's blocker): `dead_observed_since` is
    // keyed by the confirmed-dead NODE, so a CAUSE-SWITCH (the DEST is confirmed dead → the dest
    // RECOVERS → the SOURCE is confirmed dead) RE-ANCHORS the destructive-resolution budget to `now`
    // instead of measuring the source's restart-race grace from the DEST's stale first-dead tick. A
    // POST-adopt phase (AwaitPromote) is used because its orch->source egress makes the source's death
    // reachable-NOW — the pre-fix shared anchor would fire early.
    let tuning = SagaTuning::default(); // abort_deadline = 24
    let c = ctx(DurabilityClass::Transient, Fence(1));
    let state = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitPromote,
        new_fence: Fence(2),
    };
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile");
    let roster: BTreeMap<NodeId, ShardProfile> = [(NodeId(9), empty)].into_iter().collect();
    let req = CapRequest::default();
    let mut liveness = LivenessTracker::new(LivenessTuning::default()); // n = 1
    let mut dos = None;

    // DEST confirmed dead at tick 0 → the budget anchors on DEST, within budget → Timeout.
    liveness.record_unreachable(DEST, UniverseTick(0));
    let ev = rehome_event_for(
        &state,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(0),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(ev, SagaEvent::Timeout);
    assert_eq!(
        dos,
        Some((DEST, UniverseTick(0))),
        "anchored on the dead DEST"
    );

    // CAUSE-SWITCH at tick 30 (already PAST 24 from the DEST's tick-0 anchor): the DEST RECOVERS and
    // the SOURCE is confirmed dead. The shared-anchor BUG would fire SourceUnreachable now (30-0 >= 24);
    // the keyed anchor RE-ANCHORS to (SOURCE, 30) and returns Timeout — the source gets its OWN budget.
    liveness.record_ack(DEST);
    liveness.record_unreachable(SOURCE, UniverseTick(30));
    let ev = rehome_event_for(
        &state,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(30),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::Timeout,
        "the cause-switch re-anchors — the source is NOT resolved off the dest's stale budget"
    );
    assert_eq!(
        dos,
        Some((SOURCE, UniverseTick(30))),
        "re-anchored on the newly-dead SOURCE"
    );

    // The source's OWN budget elapses at tick 54 (30 + 24) → the post-adopt self-promote fires.
    let ev = rehome_event_for(
        &state,
        &c,
        &wire_only(&liveness),
        &mut dos,
        &tuning,
        UniverseTick(54),
        &roster,
        &req,
        &held_by(Some(DEST), Some(NodeId(9)), None),
    );
    assert_eq!(
        ev,
        SagaEvent::SourceUnreachable,
        "past the source's OWN re-anchored budget → the post-adopt self-promote fires"
    );
    assert_eq!(dos, None, "the resolution clears the budget");
}

/// ★ G-ADOPT-RESOLICIT, THE ORCHESTRATOR'S PART (limit 11.1; ruling PH49; the step 1 plan's §3.65 items 3 and 7;
/// written before its run): a loose hand-over that waits in `AwaitAdopt`, with a live source, reaches its first timeout.
/// Required, exact: the orchestrator sends its source D5's re-solicit — the thing's key, the destination node, its realm
/// and the realm's fence (the go-token's) — and nothing else; the saga stays live.
///
/// Predicted on today's code: FAILS (it sends the old probe `ReSolicitBatch`, which a live source answers with nothing).
#[test]
fn g_adopt_resolicit_the_await_adopt_timeout_asks_the_source_to_ship_again() {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive=8, abort=24
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    inject_saga(
        &mut runtime,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        UniverseTick(0),
    );
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        (runtime.live(), flows_to_node(&outbox, SOURCE)),
        (
            1,
            vec![InterShardFlow::TransientReSolicit(
                vd_wire::intershard::TransientReSolicit {
                    transfer: XFER,
                    step_id: RE_SOLICIT_STEP,
                    subject: subject(),
                    dest: DEST,
                    to_realm: TO_REALM,
                    dst_realm_fence: Fence(2),
                }
            )]
        ),
        "the AwaitAdopt timeout asks the source to ship the batch again"
    );
}

#[test]
fn scan_deadlines_resolves_an_await_adopt_batch_as_accounted_loss_and_counts_it() {
    // R-6d3c end-to-end producer (M2 — the scan_deadlines counter arm the `_ => {}` wildcard would
    // silently drop): an AwaitAdopt BatchHandoff whose SOURCE is confirmed dead, PAST the restart-race
    // budget, resolves as an ACCOUNTED loss — it emits `TransientDiscard` to the DEST, tombstones, and
    // increments `batch_lost_source_crash` (NOT the zero-loss `source_unreachable_resolutions`). A late
    // `BatchAdopted` for the tombstoned saga is then absorbed as a no-op (M1 — no second resolution).
    // ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): the realm that the batch left lives on another
    // node now, so its first node can hold no copy any more. The last part is the twin where nobody knows that.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive=8, abort=24
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    let _ = dir.grant(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(3),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        UniverseTick(0),
    );
    runtime.liveness.record_unreachable(SOURCE, UniverseTick(8));

    // First due scan (tick 8): source confirmed dead but the restart-race budget has not elapsed → the
    // (AwaitAdopt, Timeout) re-drive, which CA-1 S3 makes emit the `ReSolicitBatch` liveness PROBE to the
    // SOURCE (the egress that makes the source's death reachable — proves the FSM arm + executor).
    // ★ CORRECTED by slice 2's part 2d (ruling PH49; the step 1 plan's §3.65 item 3): the re-drive sends D5's
    // re-solicit in place of the probe; its send outcome still tells a dead source.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        runtime.live(),
        1,
        "the accounted-loss discard waits the restart-race budget"
    );
    assert_eq!(runtime.batch_lost_source_crash(), 0);
    assert!(
        flows_to_node(&outbox, SOURCE).contains(&InterShardFlow::TransientReSolicit(
            vd_wire::intershard::TransientReSolicit {
                transfer: XFER,
                step_id: RE_SOLICIT_STEP,
                subject: subject(),
                dest: DEST,
                to_realm: TO_REALM,
                dst_realm_fence: Fence(2),
            }
        )),
        "AwaitAdopt Timeout emits D5's re-solicit to the source (★ CORRECTED by part 2d): {:?}",
        outbox.0
    );

    // Past `abort_deadline_ticks` from the first observation: the discard-to-dest + count fires.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8 + saga::DEFAULT_ABORT_DEADLINE_TICKS),
    );
    assert_eq!(
        runtime.live(),
        0,
        "the accounted-loss resolution tombstoned the saga"
    );
    assert!(
        flows_to_node(&outbox, DEST).contains(&InterShardFlow::TransientDiscard(
            TransientHandoff {
                transfer: XFER,
                step_id: TRANSIENT_DISCARD_STEP,
                fence: Fence(2),
            }
        )),
        "discard-to-dest (poison the late replay): {:?}",
        outbox.0
    );
    assert_eq!(
        runtime.batch_lost_source_crash(),
        1,
        "the never-restart PRE-adopt loss is counted (M2 — the scan_deadlines counter arm)"
    );
    assert_eq!(
        runtime.source_unreachable_resolutions(),
        0,
        "a PRE-adopt loss is NOT a zero-loss self-promote"
    );

    // M1: a LATE BatchAdopted for the now-tombstoned saga is a no-op — no second resolution, no egress.
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8 + saga::DEFAULT_ABORT_DEADLINE_TICKS + 1),
        XFER,
        SagaEvent::BatchAdopted,
    );
    assert_eq!(runtime.live(), 0, "the tombstoned saga stays gone");
    assert_eq!(
        runtime.batch_lost_source_crash(),
        1,
        "no double-count on the late ack"
    );
    assert!(
        outbox.0.is_empty(),
        "no second egress on the late BatchAdopted"
    );

    // ★ F8-16c: the twin. Nobody knows that the source can hold no copy (it can be a living computer behind a broken
    // cable), so it keeps the batch: the keep goes to it, the saga waits, and nothing is counted as lost.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    inject_saga(
        &mut runtime,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        UniverseTick(0),
    );
    runtime.liveness.record_unreachable(SOURCE, UniverseTick(8));
    let [_, said] = [8, 8 + saga::DEFAULT_ABORT_DEADLINE_TICKS].map(|due| {
        let mut outbox = OutboundBox::default();
        scan_deadlines(
            &mut runtime,
            &mut dir,
            &mut outbox,
            EpochId(1),
            UniverseTick(due),
        );
        flows_to_node(&outbox, SOURCE)
    });
    assert_eq!(
        (
            said,
            runtime.live(),
            runtime.batch_lost_source_crash(),
            runtime.source_silent_deadlines()
        ),
        (vec![n9::keep()], 1, 0, 1),
        "(the word to the silent source, live sagas, the counted losses, the deadlines that waited)"
    );
}

#[test]
fn only_its_own_destination_gives_a_hand_over_its_adopt_id() {
    // ★ D10's sender's rule (§3.62 item 6.2), RESTATED by F8-16b (ruling PH83; the step 1 plan's §3.124 part A2): the
    // orchestrator reads its line before it judges a deadline, so the one arm of the line keeps the id (`adopt_for`). Before,
    // a pass of its own read each word of the line once more, ahead of the scan.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    inject_saga(
        &mut runtime,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        UniverseTick(0),
    );
    let mut outbox = OutboundBox::default();
    // ★ RESTATED (F8-16c; the step 1 plan's §3.126, rule C-4): the destination has the realm that it speaks for.
    let dir = realms_held_by(&[(TO_REALM, DEST)]);
    let moves = [
        (DEST, TransferId(999), DEST_ADOPT), // no such hand-over
        (SOURCE, XFER, DEST_ADOPT_AGAIN),    // not from its destination
        (DEST, XFER, DEST_ADOPT),
    ]
    .map(|(from, transfer, adopt)| {
        adopt_for(&mut runtime, &dir, &mut outbox, from, transfer, adopt)
    });
    assert_eq!(
        (moves, runtime.sagas[&XFER].adopt),
        ([false, false, true], Some(DEST_ADOPT)),
        "(which word moves the hand-over, the id that it keeps)"
    );
    assert_eq!(
        (flows_to_node(&outbox, DEST), flows_to_node(&outbox, SOURCE)),
        (
            vec![discard_copy(TransferId(999), DEST_ADOPT)],
            vec![discard_copy(XFER, DEST_ADOPT_AGAIN)]
        ),
        "each other word gets the discard of the copy that it names"
    );
}

#[test]
fn liveness_tracker_confirms_only_after_n_consecutive_notices() {
    // D-3 CSCALE-1: a peer is CONFIRMED dead only after `n_consecutive_unreachable` notices
    // — a single blip never confirms. Covers: not-in-seen, not-enough, enough→latched, the horizon, and
    // clear-on-ack. ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89): the latch, never
    // the freshness-gated pulse, is the one death that a rule reads. (How far apart the notices may come: G-SILENT.)
    let mut t = LivenessTracker::new(LivenessTuning {
        n_consecutive_unreachable: 3,
    });
    let n = NodeId(5);
    // Not in the tracker → not latched (the None arm).
    assert!(!t.is_latched_dead(n));
    // One notice → consecutive 1 < 3 → not enough.
    t.record_unreachable(n, UniverseTick(1));
    assert!(!t.is_latched_dead(n));
    // Two more → consecutive 3 >= 3 → latched (the existing-entry increment), anchored at
    // the run's first notice.
    t.record_unreachable(n, UniverseTick(2));
    t.record_unreachable(n, UniverseTick(3));
    assert_eq!(t.latched_since(n), Some(UniverseTick(1)));
    // The latch has no freshness term, it stands; and the horizon is strict.
    assert!(!t.past_reassign_horizon(n, UniverseTick(1 + 11), 11));
    assert!(t.past_reassign_horizon(n, UniverseTick(1 + 12), 11));
    // CLEAR-ON-ACK: a successful inbound un-marks the recovered peer.
    t.record_ack(n);
    assert!(!t.is_latched_dead(n));
    // record_ack is idempotent (clearing an absent node is a no-op).
    t.record_ack(n);
}

#[test]
fn set_liveness_tuning_raises_the_confirmation_threshold() {
    // The test-config setter (used by the CSCALE-1 flap cell to run the prod margin n = 3 in-process):
    // re-tuning to n = 3 means a SINGLE NodeUnreachable no longer confirms a peer dead, where the
    // kill-equivalent default (n = 1) would. A fresh runtime has observed zero notices.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // n = 1
    assert_eq!(runtime.liveness_notices(), 0);
    runtime.set_liveness_tuning(LivenessTuning {
        n_consecutive_unreachable: 3,
    });
    runtime
        .liveness
        .record_unreachable(NodeId(9), UniverseTick(1));
    // ★ CORRECTED by F8-1 (ruling PH59; the step 1 plan's §3.89): the latch is the one death that a rule reads.
    assert!(
        !runtime.liveness.is_latched_dead(NodeId(9)),
        "after re-tuning to n = 3, one notice is below the confirmation threshold"
    );
}

#[test]
fn trigger_on_an_unrecorded_subject_refuses_to_start() {
    // Per-key serialization: no directory record → lock_transfer FALSE → no saga created.
    let mut rig = Rig::new();
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    assert_eq!(rig.live(), 0, "an unrecorded subject cannot start a saga");
    assert!(rig.drain_gateway().is_empty());
}

#[test]
fn an_ack_for_an_unknown_saga_is_an_idempotent_noop() {
    // A duplicate/stale ack after GC (or for a never-started transfer) is a no-op.
    let mut rig = Rig::new();
    rig.ack(TransferControlAck::Committed {
        transfer: TransferId(999),
    });
    assert_eq!(rig.live(), 0);
    assert!(rig.drain_gateway().is_empty());
}

#[test]
fn ack_to_event_maps_every_ack_phase() {
    let cases: [(TransferControlAck, SagaEvent); 10] = [
        (
            TransferControlAck::Prepared {
                transfer: XFER,
                result: PrepareResult::Ready,
            },
            SagaEvent::Prepared(PrepareResult::Ready),
        ),
        (
            TransferControlAck::CutConfirmed {
                transfer: XFER,
                marker_seq: 1,
            },
            SagaEvent::CutConfirmed { marker_seq: 1 },
        ),
        (
            TransferControlAck::SourceFrozen {
                transfer: XFER,
                drained_seq: 2,
            },
            SagaEvent::SourceFrozen { drained_seq: 2 },
        ),
        (
            TransferControlAck::Committed { transfer: XFER },
            SagaEvent::RouteSwapped,
        ),
        (
            TransferControlAck::SourceThawed { transfer: XFER },
            SagaEvent::SourceThawed,
        ),
        (
            TransferControlAck::Aborted { transfer: XFER },
            SagaEvent::DestAborted,
        ),
        (
            TransferControlAck::Released { transfer: XFER },
            SagaEvent::Released,
        ),
        (
            TransferControlAck::DemoteAck { transfer: XFER },
            SagaEvent::DemoteAcked,
        ),
        (
            TransferControlAck::PromoteAck { transfer: XFER },
            SagaEvent::PromoteAcked,
        ),
        (
            TransferControlAck::DeliveredToObservers { transfer: XFER },
            SagaEvent::DestDelivered,
        ),
    ];
    for (ack, event) in cases {
        assert_eq!(ack_to_event(ack), event);
    }
}

#[test]
fn the_rejection_ledger_is_bounded_with_a_counted_drop() {
    // ROB-1: the un-drained ledger can NEVER grow without limit — beyond the cap the
    // oldest rejections are shed, counted (the loud overflow ALERT), oldest-first.
    let mut runtime = SagaRuntimeRes::default();
    for i in 0..(REJECTION_LEDGER_CAP as u128 + 5) {
        runtime
            .rejected
            .push((TransferId(i), AbortReason::Cancelled));
    }
    bound_rejection_ledger(&mut runtime);
    assert_eq!(runtime.rejected.len(), REJECTION_LEDGER_CAP);
    assert_eq!(runtime.rejections_dropped, 5);
    assert_eq!(
        runtime.rejected.first().expect("non-empty").0,
        TransferId(5),
        "the 5 OLDEST were shed; the newest survive"
    );
}

#[test]
fn emit_crossing_builds_for_an_entity_subject_and_skips_otherwise() {
    let c = ctx(DurabilityClass::Durable, Fence(1));
    // ★ Slice 2's part 2d: the emitters read the directory for the head; an occupant's crossing pushes none.
    let dir = DirectoryCore::new(DirectoryTuning::default());

    // Entity subject + a flushed pose → the crossing is pushed to the DEST, stamped with the
    // given fence, STUB_CROSSING_STEP, and an empty (1d.1) state blob.
    let mut outbox = OutboundBox::default();
    emit_crossing(
        &c,
        Fence(2),
        Some(flushed_pose()),
        &[],
        EpochId(1),
        &dir,
        &mut outbox,
    );
    assert_eq!(
        outbox.0.len(),
        1,
        "an Entity subject with a pose emits a crossing"
    );
    let (to, class, bytes, _) = &outbox.0[0];
    assert_eq!(*to, DEST);
    assert_eq!(*class, MsgClass::Saga);
    assert_eq!(
        postcard::from_bytes::<InterShardFlow>(bytes).expect("decode"),
        InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: XFER,
            universe_epoch: EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(2),
            step_id: STUB_CROSSING_STEP,
            class: DurabilityClass::Durable,
            payload: TransitionPayload::StubCrossing {
                entity: subject_eid(),
                from_realm: FROM_REALM,
                to_realm: TO_REALM,
                pose: flushed_pose(),
                state: vec![],
            },
        })
    );

    // No stashed pose → no-op (the gate makes this unreachable for an Entity subject, but the
    // helper is total — this covers the missing-pose None arm).
    let mut no_pose = OutboundBox::default();
    emit_crossing(&c, Fence(2), None, &[], EpochId(1), &dir, &mut no_pose);
    assert!(no_pose.0.is_empty(), "no pose → no crossing");

    // Non-Entity subject (the Realm-subject FSM proptests) → no-op.
    let realm_ctx = SagaCtx {
        exterior: false,
        subject: DirectoryKey::Realm(RealmId::System(9)),
        ..c
    };
    let mut realm_out = OutboundBox::default();
    emit_crossing(
        &realm_ctx,
        Fence(2),
        Some(flushed_pose()),
        &[],
        EpochId(1),
        &dir,
        &mut realm_out,
    );
    assert!(
        realm_out.0.is_empty(),
        "a non-Entity subject emits no crossing"
    );
}

#[test]
fn a_flush_for_an_unknown_saga_is_a_noop() {
    // stash_flush's None arm: a SourceFlushed for an unknown / GC'd transfer mutates nothing.
    let mut runtime = SagaRuntimeRes::default();
    stash_flush(&mut runtime, TransferId(999), flushed_pose(), Vec::new());
    assert_eq!(runtime.live(), 0, "a stray flush creates/mutates no saga");
}

#[test]
fn a_dest_crossing_ack_and_a_non_saga_arm_are_dropped() {
    // drive_sagas decodes but DROPS the DEST's crossing ack (Accepted) and any non-saga-driving
    // arm (here a Saga command, which the orchestrator only ever SENDS): no saga starts,
    // nothing is emitted.
    let mut rig = Rig::new();
    for flow in [
        InterShardFlow::TransferAck(TransferAck::Accepted {
            transfer_id: XFER,
            step_id: STUB_CROSSING_STEP,
        }),
        InterShardFlow::Saga(TransferControl::RequestCut {
            transfer: XFER,
            session: SESSION,
        }),
    ] {
        rig.gateway
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(postcard::to_allocvec(&flow).expect("encode")),
            )
            .expect("sent");
    }
    rig.settle();
    assert_eq!(
        rig.live(),
        0,
        "neither a crossing ack nor a stray arm starts a saga"
    );
    assert!(
        rig.drain_gateway().is_empty(),
        "nothing is emitted in response"
    );
}

// ── Slice 3f-B — the durable `CrossingRequest` consumer ────────────────────────────────────────

#[test]
fn crossing_request_starts_a_tagged_saga() {
    // All THREE heads resolve (subject@F/SOURCE, Realm(to)@DEST, Session@GATEWAY) → a durable crossing
    // saga starts, keyed on the id the SOURCE latched (`crossing_transfer_id(subject, F)` over the WIRE
    // fence), with source/dest/session/gateway resolved from the directory.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1)); // Entity(subject())@F(1) owned by Shard(SOURCE)
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.crossing_request(crossing_req(Fence(1))); // tick N: enqueue the start
    rig.settle(); // tick N+1: process_starts inserts the saga

    let latched = crossing_transfer_id(subject(), Fence(1), 0);
    let ctx = rig.saga_ctx(latched);
    assert_eq!(ctx.transfer, latched);
    assert_eq!(ctx.transfer, crossing_transfer_id(subject(), Fence(1), 0));
    assert_eq!(ctx.source, SOURCE);
    assert_eq!(ctx.dest, DEST);
    assert_eq!(ctx.session, CROSSING_SESSION);
    assert_eq!(ctx.expected_fence, Fence(1));
    assert_eq!(ctx.class, DurabilityClass::Durable);
    assert_eq!(ctx.from_realm, FROM_REALM);
    assert_eq!(ctx.to_realm, TO_REALM);
    // The parent-provenance the SOURCE detector supplied was threaded VERBATIM onto the saga ctx —
    // a wire-SHAPE pin: the field is ★DEAD (its consumer is deleted, D-PLACE-1/D-WIRE-1), but the
    // resolver must still carry it unchanged until the flag-day removal.
    assert_eq!(ctx.to_parent, Some(FROM_REALM));
    assert_eq!(rig.live(), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_unresolved), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_subject_gone), 0);
}

#[test]
fn crossing_request_unresolved_dest_counted() {
    // Subject + session resolve, but Realm(to) is ABSENT → no saga; counted `crossing_unresolved`.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();

    assert_eq!(rig.live(), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_unresolved), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_subject_gone), 0);
}

#[test]
fn crossing_request_unresolved_session_counted() {
    // Subject + dest realm resolve, but Session is ABSENT → no saga; counted `crossing_unresolved`.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();

    assert_eq!(rig.live(), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_unresolved), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_subject_gone), 0);
}

#[test]
fn crossing_request_vanished_subject_counted() {
    // The subject has NO directory owner (authority already moved/revoked) → `crossing_subject_gone`,
    // even though the dest realm + session are present (the subject arm is checked first).
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();

    assert_eq!(rig.live(), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_subject_gone), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_unresolved), 0);
}

#[test]
fn crossing_request_redelivery_is_one_saga() {
    // A redelivered request for the SAME fenced crossing resolves to ONE saga. Because the first request
    // has already SETTLED (its saga inserted by `process_starts`), the redelivery hits the handler's
    // `contains_key(&transfer)` guard arm → no second `start_transfer`, no second count: `crossings_started`
    // stays 1 and reflects DISTINCT started sagas, not requests seen.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle(); // the saga starts + locks the subject
    rig.crossing_request(crossing_req(Fence(1))); // redelivery
    rig.settle();

    assert_eq!(rig.live(), 1, "the redelivery never spawns a second saga");
    let latched = crossing_transfer_id(subject(), Fence(1), 0);
    assert_eq!(rig.saga_ctx(latched).transfer, latched);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 1);
}

// ── Slice 3f-C — the transient `TransientCrossingRequest` consumer ─────────────────────────────

/// A transient crossing request for `subject()` into TO_REALM at `src_realm_fence`. Carries a concrete
/// `to_parent` so the orchestrator's VERBATIM copy into the `TransientCrossingGrant` is asserted below.
/// ★ The thing's first stay (the genesis value, PH46); [`transient_req_in_stay`] names another.
fn transient_req(src_realm_fence: Fence) -> TransientCrossingRequest {
    transient_req_in_stay(src_realm_fence, GENESIS_STAY)
}

/// ★ A transient crossing request of the stay that `stay` began (D-PHYS-1 (jjj)'s cure, ruling PH46).
fn transient_req_in_stay(src_realm_fence: Fence, stay: TransferId) -> TransientCrossingRequest {
    TransientCrossingRequest {
        subject: subject(),
        from_realm: FROM_REALM,
        to_realm: TO_REALM,
        src_realm_fence,
        to_parent: Some(FROM_REALM),
        stay,
    }
}

/// The wire form of the `TransientCrossingGrant` the source expects back from the orchestrator.
fn grant_wire(grant: TransientCrossingGrant) -> Inbound {
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: postcard::to_allocvec(&InterShardFlow::TransientCrossingGrant(grant))
            .expect("encode")
            .into(),
    }
}

#[test]
fn transient_request_grants_resolved_dest() {
    // Realm(to) resolves to DEST@RF → ONE grant back to the transport-origin (SOURCE), carrying the
    // resolved dest, the current realm-lease fence, and the batch id (★ CORRECTED below: minted from the stay).
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    // Discard the `LeaseGrant`'s directory-reply (seeding artifact) so the drain below is the grant only.
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));

    // ★ CORRECTED (PH46; D-PHYS-1 (jjj)'s cure): the batch's id is minted from the thing, the source realm, its
    // fence and the request's stay (`transient_batch_id`); it was `crossing_transfer_id(subject, fence, 0)`, one id
    // for every hand-over of one thing at one fence.
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    assert_eq!(
        rig.drain_source(),
        vec![grant_wire(TransientCrossingGrant {
            subject: subject(),
            dest: DEST,
            to_realm: TO_REALM,
            dst_realm_fence: realm_fence,
            batch,
            // The orchestrator copied the request's parent VERBATIM into the grant (asserted by this
            // full-value equality) — so the source can stamp it onto `TransientStatus::Crossing`.
            to_parent: Some(FROM_REALM),
        })]
    );
    assert_eq!(rig.count(SagaRuntimeRes::transient_crossings_granted), 1);
    assert_eq!(rig.count(SagaRuntimeRes::transient_dest_unresolved), 0);
}

#[test]
fn transient_request_grant_starts_a_batchhandoff_awaitadopt_saga() {
    // D-43 #9 (THE fix): the resolved grant ALSO starts the transient `BatchHandoff` saga keyed on
    // `batch`, parked in `AwaitAdopt` awaiting the dest's `BatchAdopted` — so the downstream adopt
    // lands on a LIVE saga (not the silent None early-return). The go-token committed at the dest
    // realm-lease fence, and the grant emit is UNCHANGED (still counted once).
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source(); // discard the LeaseGrant reply (seeding artifact)
    rig.transient_crossing_request(transient_req(Fence(2))); // tick N: grant + enqueue the start
    rig.settle(); // tick N+1: process_starts inserts the BatchHandoff saga → drives to AwaitAdopt

    // ★ CORRECTED (PH46): minted from the request's stay, as in `transient_request_grants_resolved_dest`.
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    // EXACTLY ONE live saga, under `batch`.
    assert_eq!(rig.live(), 1, "the grant started exactly one saga");
    let ctx = rig.saga_ctx(batch);
    assert_eq!(
        rig.saga_state(batch),
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: realm_fence,
        },
        "parked in AwaitAdopt at the dest realm-lease fence"
    );
    assert_eq!(ctx.class, DurabilityClass::Transient);
    assert_eq!(ctx.source, SOURCE, "source == the transport-origin (from)");
    assert_eq!(ctx.dest, DEST, "dest == the resolved realm owner");
    assert_eq!(
        ctx.session,
        SessionId::NONE,
        "a session-less transient carries the typed sentinel, not a real id"
    );
    // The batched go-token committed at the realm-lease fence (G-TIER: one write per batch).
    assert_eq!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .batch_goes(),
        vec![(BatchId(batch), realm_fence)],
        "the go-token was written (was [] before the fix)"
    );
    // The grant leg is UNCHANGED: still exactly one grant counted.
    assert_eq!(rig.count(SagaRuntimeRes::transient_crossings_granted), 1);
}

#[test]
fn transient_request_unknown_realm_drops() {
    // No Realm(to) record → no grant emitted; counted `transient_dest_unresolved`.
    let mut rig = Rig::new();
    rig.transient_crossing_request(transient_req(Fence(2)));

    assert!(
        rig.drain_source().is_empty(),
        "an unresolved dest realm emits no grant"
    );
    assert_eq!(rig.count(SagaRuntimeRes::transient_dest_unresolved), 1);
    assert_eq!(rig.count(SagaRuntimeRes::transient_crossings_granted), 0);
}

#[test]
fn transient_request_redelivery_regrants_same_batch() {
    // A redelivered request re-grants the SAME deterministic batch id (idempotent at the source).
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(4),
    );
    // Discard the `LeaseGrant`'s directory-reply (seeding artifact) so both drains are the grant only.
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    let first = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    let second = rig.drain_source();

    assert_eq!(
        first, second,
        "the redelivery re-grants the identical batch"
    );
    assert_eq!(rig.count(SagaRuntimeRes::transient_crossings_granted), 2);
    // D-43 #9 idempotency (the `if !contains_key` FALSE arm): the re-request did NOT start a second
    // saga — one batch, one `BatchHandoff` saga, absorbed by the guard.
    assert_eq!(rig.live(), 1, "one batch, one saga (idempotent re-grant)");
}

/// ★ G-STAY-MINT (the step 1 plan's §3.56; ruling PH46; D-PHYS-1 (jjj)'s cure): the orchestrator mints the
/// batch's id from the request's stay. Two requests of one stay start ONE saga under one id; a request of the
/// next stay (the stay that the first hand-over began, at the same realm and fence) starts a SECOND saga under
/// its own id. Example: a crate leaves System 7 at `Fence(2)`, comes back, and leaves again at the same fence;
/// the second departure is its own hand-over, never a redelivery of the first.
#[test]
fn g_stay_mint_one_saga_for_each_stay_of_one_thing() {
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(4),
    );
    let _ = rig.drain_source(); // discard the LeaseGrant reply (seeding artifact)
    let first = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle();
    rig.transient_crossing_request(transient_req(Fence(2))); // the dwell's re-request: the same stay
    rig.settle();
    assert_eq!(rig.live(), 1, "one stay, one saga");
    assert_eq!(rig.saga_ctx(first).transfer, first);
    // The next stay: the one that the first hand-over began (its batch's id), at the same realm and fence.
    let second = transient_batch_id(subject(), FROM_REALM, Fence(2), first);
    assert_ne!(first, second, "the next stay takes its own id");
    rig.transient_crossing_request(transient_req_in_stay(Fence(2), first));
    rig.settle();
    assert_eq!(rig.live(), 2, "two stays, two sagas");
    assert_eq!(rig.saga_ctx(second).transfer, second);
    // The grants carried each stay's own id, in order.
    let batches: Vec<TransferId> = rig
        .drain_source()
        .into_iter()
        .map(|inbound| match inbound {
            Inbound::Wire { bytes, .. } => {
                match postcard::from_bytes::<InterShardFlow>(&bytes).expect("decode") {
                    InterShardFlow::TransientCrossingGrant(g) => g.batch,
                    other => panic!("only grants go to the source here: {other:?}"),
                }
            }
            other => panic!("only wire frames go to the source here: {other:?}"),
        })
        .collect();
    assert_eq!(batches, vec![first, first, second]);
    assert_eq!(rig.count(SagaRuntimeRes::transient_crossings_granted), 3);
}

// ── ★ ONE ID, ONE DESTINATION, AND NO LOOSE HAND-OVER TOWARD A DEAD SHARD (slice 2's part 2f; the step 1 plan's §3.73) ──

/// A shard that is neither the source nor the destination of the crate's first hand-over.
const THIRD: NodeId = NodeId(5);
/// The realm that [`THIRD`] runs: the galaxy.
const THIRD_REALM: RealmId = RealmId::Galaxy(0);

/// The grant of the crate's hand-over `batch` toward `to_realm` on the node `dest` at the realm's fence, with the parent
/// that the hand-over's first request named.
fn grant_toward(
    batch: TransferId,
    dest: NodeId,
    to_realm: RealmId,
    dst_realm_fence: Fence,
    to_parent: Option<RealmId>,
) -> InterShardFlow {
    InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
        subject: subject(),
        dest,
        to_realm,
        dst_realm_fence,
        batch,
        to_parent,
    })
}

/// The crate's request of the stay `stay` toward the realm `to_realm` at the fence of the source realm's lease.
fn request_toward(to_realm: RealmId, stay: TransferId) -> TransientCrossingRequest {
    TransientCrossingRequest {
        to_realm,
        to_parent: None,
        ..transient_req_in_stay(Fence(2), stay)
    }
}

/// The messages that the source got since its last drain.
fn source_gets(rig: &mut Rig) -> Vec<InterShardFlow> {
    decoded(&rig.drain_source())
}

/// ★ G-ECHO (D6; D-PHYS-1 (kkk); rulings PH46 to PH48; the step 1 plan's §3.73 items 4 and 9; written before its run): a
/// live hand-over answers each request of its id with its own destination. A crate asks to leave System 7 toward System 8
/// in one stay (the hand-over B). Required, all exact:
/// - (c) two requests of B in one tick, the second toward the galaxy: both grants name System 8's shard, System 8 and its
///   realm's fence, and the parent that the first request named;
/// - (a) a request of B toward the galaxy while B lives: the same grant;
/// - (b) System 8 now runs on another shard at a newer fence: the same grant (B waits for the first shard, and its stored
///   go-token holds the first fence);
/// - (d) a request of B toward a realm with no head: the same grant;
/// - one hand-over lives, and its go-token's fence is the grants' fence.
/// - (e) the control: a request of the crate's next stay toward the galaxy names the galaxy's own shard and fence, and
///   starts a second hand-over.
///
/// Example: a crate flies out of System 7 toward a planet's realm and asks. It drifts on and asks again, now toward the
/// galaxy, in the same stay. Both grants name the planet's shard, for which the hand-over waits.
///
/// Predicted on today's code: (a) to (d) FAIL (each second grant names the newest request's realm and its shard of now;
/// at (d) no grant goes out); (e) PASSES.
#[test]
fn g_echo_a_live_hand_over_answers_each_request_of_its_id_with_its_own_destination() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    rig.grant_key(
        DirectoryKey::Realm(THIRD_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(6),
    );
    let _ = rig.drain_source(); // the leases' own answers
    let b = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let next = transient_batch_id(subject(), FROM_REALM, Fence(2), b);
    let own = grant_toward(b, DEST, TO_REALM, realm_fence, Some(FROM_REALM));

    // (c) Two requests of one stay in one tick of the orchestrator.
    rig.source_holds_the_realm_left(&transient_req(Fence(2)));
    for req in [
        transient_req(Fence(2)),
        request_toward(THIRD_REALM, GENESIS_STAY),
    ] {
        rig.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::TransientCrossingRequest(req))
                        .expect("encode"),
                ),
            )
            .expect("sent");
    }
    rig.settle();
    let in_one_tick = source_gets(&mut rig);
    // (a) Toward the galaxy while B lives.
    rig.transient_crossing_request(request_toward(THIRD_REALM, GENESIS_STAY));
    let toward_the_galaxy = source_gets(&mut rig);
    // (b) System 8 runs on another shard now.
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(9),
    );
    let _ = rig.drain_source(); // the lease's own answer
    rig.transient_crossing_request(transient_req(Fence(2)));
    let after_the_realm_moved = source_gets(&mut rig);
    // (d) Toward a realm with no head.
    rig.transient_crossing_request(request_toward(RealmId::System(99), GENESIS_STAY));
    let toward_no_head = source_gets(&mut rig);
    assert_eq!(
        (
            in_one_tick,
            toward_the_galaxy,
            after_the_realm_moved,
            toward_no_head
        ),
        (
            vec![own.clone(), own.clone()],
            vec![own.clone()],
            vec![own.clone()],
            vec![own]
        ),
        "(c, a, b, d): each grant of B names B's own destination"
    );
    let tokens = |rig: &mut Rig| {
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .batch_goes()
    };
    assert_eq!(
        (rig.live(), tokens(&mut rig)),
        (1, vec![(BatchId(b), realm_fence)]),
        "one hand-over, and its go-token holds the grants' fence"
    );

    // (e) The next stay is another hand-over, and it reads the directory of now.
    rig.transient_crossing_request(request_toward(THIRD_REALM, b));
    assert_eq!(
        (source_gets(&mut rig), rig.live()),
        (
            vec![grant_toward(next, THIRD, THIRD_REALM, Fence(6), None)],
            2
        ),
        "the control: the next stay's hand-over gets its own destination"
    );
}

/// What a loose request leaves behind it: the messages to the source, the live hand-overs, and the counts (requests toward
/// a dead shard, grants, requests toward a realm with no head).
type LooseRequestReading = (Vec<InterShardFlow>, usize, (u64, u64, u64));

/// The reading after a request, since the source's last drain.
fn loose_request_reading(rig: &mut Rig) -> LooseRequestReading {
    (
        source_gets(rig),
        rig.live(),
        (
            rig.count(SagaRuntimeRes::crossing_dest_dead),
            rig.count(SagaRuntimeRes::transient_crossings_granted),
            rig.count(SagaRuntimeRes::transient_dest_unresolved),
        ),
    )
}

/// ★ G-LOOSE-DEAD-DEST a (the twin of G-HULL-REHOME c for a loose thing; rulings PH35, PH47 and PH48; the step 1 plan's
/// §3.73 items 5 and 9; written before its run): no loose hand-over starts toward a latched-dead shard. Required, all
/// exact: the request gets no grant, starts no hand-over, writes no go-token, and one request toward a dead shard is
/// counted; after the shard speaks again, the same request gets its grant and starts the hand-over.
///
/// Example: a crate flies out of System 7 toward System 8 while System 8's shard is dead. The crate flies on in System 7.
/// When System 8's shard renews its lease, the crate's next request crosses.
///
/// Predicted on today's code: FAILS (a grant and a hand-over toward the dead shard).
#[test]
fn g_loose_dead_dest_a_no_loose_hand_over_starts_toward_a_dead_shard_until_it_speaks() {
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    let _ = rig.drain_source(); // the lease's own answer
    latch_dead(&mut rig, DEST);
    rig.transient_crossing_request(transient_req(Fence(2)));
    let dead = loose_request_reading(&mut rig);
    let writes = rig.count(SagaRuntimeRes::batch_go_writes);
    assert_eq!(
        (dead, writes),
        ((vec![], 0, (1, 0, 0)), 0),
        "a dead destination: no grant, no hand-over, no go-token"
    );
    dest_speaks(&mut rig);
    rig.transient_crossing_request(transient_req(Fence(2)));
    let b = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    assert_eq!(
        loose_request_reading(&mut rig),
        (
            vec![grant_toward(b, DEST, TO_REALM, Fence(5), Some(FROM_REALM))],
            1,
            (1, 1, 0)
        ),
        "the shard speaks again: the same request crosses"
    );
}

/// ★ G-LOOSE-DEAD-DEST b and c (the step 1 plan's §3.73 items 5 and 9; written before its run): a live loose hand-over
/// whose own destination is latched dead gets no second grant, also where its realm already runs on another shard. A
/// second grant could only bring the thing into a hand-over that ends by the abandon. Required, all exact: no message to
/// the source, the one hand-over still lives, and one more request toward a dead shard is counted; after the first shard
/// speaks again, the same request gets the hand-over's own grant.
///
/// Example: System 7 lost the grant of a crate's hand-over toward System 8, and System 8's shard dies. The crate asks
/// again and gets nothing, so it stays free in System 7.
///
/// Predicted on today's code: FAILS (b: the same grant again; c: a grant that names the new shard).
#[test]
fn g_loose_dead_dest_b_a_live_hand_over_toward_a_dead_shard_gets_no_second_grant() {
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    let _ = rig.drain_source(); // the lease's own answer
    let b = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let own = grant_toward(b, DEST, TO_REALM, Fence(5), Some(FROM_REALM));
    rig.transient_crossing_request(transient_req(Fence(2)));
    let first = loose_request_reading(&mut rig);
    latch_dead(&mut rig, DEST);
    rig.transient_crossing_request(transient_req(Fence(2)));
    let after_the_death = loose_request_reading(&mut rig);
    // c: the realm runs on another shard now; the hand-over still waits for the dead one.
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(9),
    );
    let _ = rig.drain_source(); // the lease's own answer
    rig.transient_crossing_request(transient_req(Fence(2)));
    let after_the_realm_moved = loose_request_reading(&mut rig);
    assert_eq!(
        (first, after_the_death, after_the_realm_moved),
        (
            (vec![own.clone()], 1, (0, 1, 0)),
            (vec![], 1, (1, 1, 0)),
            (vec![], 1, (2, 1, 0)),
        ),
        "(the first grant; b, the shard is dead; c, its realm runs elsewhere)"
    );
    dest_speaks(&mut rig);
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    assert_eq!(
        loose_request_reading(&mut rig),
        (vec![own], 1, (2, 2, 0)),
        "the first shard speaks again: the hand-over's own grant"
    );
}

// ───────────────────────── Slice 3f-D: durable crossing-abort core (Mechanism Y) ─────────────────────

/// A crossing-origin `TransferId` (id-namespaced `0x39`) the source's latch keys on — the SAME value
/// `handle_crossing_request` mints from `(subject, subject_fence, attempt)`.
fn crossing_xfer() -> TransferId {
    crossing_transfer_id(subject(), Fence(1), 0)
}

/// Inject a live saga under a SPECIFIC transfer id (its `ctx.transfer` set to `transfer`, source
/// SOURCE / dest DEST / subject `subject()`) with the given class + state — for the `commit_result`
/// crossing-abort tests (the id's high byte is the `is_crossing_origin` discriminator).
fn inject_saga_id(
    runtime: &mut SagaRuntimeRes,
    transfer: TransferId,
    class: DurabilityClass,
    state: SagaState,
) {
    let mut ctx = ctx(class, Fence(1));
    ctx.transfer = transfer;
    inject_saga_ctx(runtime, ctx, state, UniverseTick(0));
}

/// The terminal `Aborted` state (a pre-CAS failure) a tombstoning saga carries.
fn aborted_state() -> SagaState {
    SagaState::Aborted {
        reason: AbortReason::CutTimeout,
    }
}

/// Count the `pending_writes` entries staging THIS abort-reply key with the given put/delete shape
/// (`Some` = PUT, `None` = DELETE). Value-equality on the key bytes — no key-parse.
fn abort_reply_writes(runtime: &SagaRuntimeRes, transfer: TransferId, put: bool) -> usize {
    let key = StoreKey::AbortReply(transfer).bytes();
    runtime
        .pending_writes
        .iter()
        .filter(|(k, v)| *k == key && v.is_some() == put)
        .count()
}

#[test]
fn store_key_abort_reply_tag_is_five_and_distinct() {
    // D0: the AbortReply family tag is 5 and disjoint from every prior family (1..=4).
    let bytes = StoreKey::AbortReply(crossing_xfer()).bytes();
    assert_eq!(bytes[0], 5, "AbortReply tag is 5");
    let tags = [
        StoreKey::Saga(XFER).bytes()[0],
        StoreKey::BatchGo(BatchId(XFER)).bytes()[0],
        StoreKey::Directory(subject()).bytes()[0],
        StoreKey::Clock.bytes()[0],
        StoreKey::AbortReply(XFER).bytes()[0],
    ];
    let mut distinct = tags.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        tags.len(),
        "all five family tags are distinct"
    );
}

#[test]
fn pending_abort_reply_roundtrips() {
    // D0: the self-describing record encodes + decodes byte-identically (all three fields).
    let reply = PendingAbortReply {
        transfer: crossing_xfer(),
        source: SOURCE,
        subject: subject(),
    };
    let bytes = encode(&reply);
    let back: PendingAbortReply = postcard::from_bytes(&bytes).expect("decode PendingAbortReply");
    assert_eq!(back, reply);
}

#[test]
fn is_crossing_origin_is_true_only_for_the_crossing_namespace() {
    // D1: the stateless tag-check — `0x39` crossing is EXCLUSIVE of re-home (`0x37`) and the
    // connection-plane's small high-byte-`0x00` ids.
    let mut c = ctx(DurabilityClass::Durable, Fence(1));
    c.transfer = crossing_xfer();
    assert!(is_crossing_origin(&c), "a 0x39 id IS crossing-origin");
    c.transfer = namespaced_transfer_id(0x37, b"rehome"); // re-home namespace
    assert!(
        !is_crossing_origin(&c),
        "a 0x37 re-home id is NOT crossing-origin"
    );
    c.transfer = TransferId(1); // a small connection-plane id (high byte 0x00)
    assert!(
        !is_crossing_origin(&c),
        "a high-byte-0x00 id is NOT crossing-origin"
    );
}

#[test]
fn commit_result_aborted_crossing_inserts_pending_reply_and_stages_both_writes() {
    // D1: a crossing-origin (0x39) DURABLE saga that tombstones ABORTED inserts a PendingAbortReply,
    // stages its PUT, AND stages the UNCONDITIONAL saga-snapshot DELETE — both in the SAME tick's
    // `pending_writes` (co-tick atomicity), keyed on DISTINCT families.
    let mut runtime = SagaRuntimeRes::default();
    let transfer = crossing_xfer();
    inject_saga_id(
        &mut runtime,
        transfer,
        DurabilityClass::Durable,
        aborted_state(),
    );

    commit_result(
        &mut runtime,
        transfer,
        aborted_state(),
        true,
        vec![],
        vec![],
        UniverseTick(0),
    );

    let entry = runtime
        .pending_abort_replies
        .get(&transfer)
        .expect("a pending abort reply was inserted");
    assert_eq!(entry.source, SOURCE);
    assert_eq!(entry.subject, subject());
    assert_eq!(entry.transfer, transfer);
    assert_eq!(
        abort_reply_writes(&runtime, transfer, true),
        1,
        "the AbortReply PUT was staged"
    );
    // The co-tick UNCONDITIONAL saga-snapshot DELETE (a distinct key family) is also staged.
    let saga_delete = StoreKey::Saga(transfer).bytes();
    assert_eq!(
        runtime
            .pending_writes
            .iter()
            .filter(|(k, v)| *k == saga_delete && v.is_none())
            .count(),
        1,
        "the saga-snapshot DELETE rides the same tick"
    );
    assert!(
        !runtime.sagas.contains_key(&transfer),
        "the saga was tombstoned"
    );
}

#[test]
fn commit_result_done_crossing_does_not_insert() {
    // D1: a crossing-origin saga that tombstones DONE (not Aborted) inserts NOTHING — the `aborted`
    // operand is false (the &&-split's second-false case).
    let mut runtime = SagaRuntimeRes::default();
    let transfer = crossing_xfer();
    inject_saga_id(
        &mut runtime,
        transfer,
        DurabilityClass::Durable,
        SagaState::Done {
            new_fence: Fence(2),
        },
    );
    commit_result(
        &mut runtime,
        transfer,
        SagaState::Done {
            new_fence: Fence(2),
        },
        true,
        vec![],
        vec![],
        UniverseTick(0),
    );
    assert!(
        runtime.pending_abort_replies.is_empty(),
        "Done does not owe a reply"
    );
    assert_eq!(abort_reply_writes(&runtime, transfer, true), 0);
}

#[test]
fn commit_result_aborted_rehome_does_not_insert() {
    // D1: a NON-crossing (re-home 0x37) saga that tombstones Aborted inserts NOTHING — the
    // `is_crossing_origin` operand is false (the discriminator-exclusivity / first-false case).
    let mut runtime = SagaRuntimeRes::default();
    let transfer = namespaced_transfer_id(0x37, b"rehome");
    inject_saga_id(
        &mut runtime,
        transfer,
        DurabilityClass::Durable,
        aborted_state(),
    );
    commit_result(
        &mut runtime,
        transfer,
        aborted_state(),
        true,
        vec![],
        vec![],
        UniverseTick(0),
    );
    assert!(
        runtime.pending_abort_replies.is_empty(),
        "a re-home abort owes no crossing reply"
    );
}

#[test]
fn commit_result_aborted_transient_crossing_does_not_insert() {
    // D1: a crossing-namespaced but TRANSIENT saga aborting inserts NOTHING — the `durable` operand is
    // false (the class-gate false arm; a transient carries no per-entity durable latch).
    let mut runtime = SagaRuntimeRes::default();
    let transfer = crossing_xfer();
    inject_saga_id(
        &mut runtime,
        transfer,
        DurabilityClass::Transient,
        aborted_state(),
    );
    commit_result(
        &mut runtime,
        transfer,
        aborted_state(),
        true,
        vec![],
        vec![],
        UniverseTick(0),
    );
    assert!(
        runtime.pending_abort_replies.is_empty(),
        "a transient abort owes no durable reply"
    );
}

/// Scan the abort-reply pending set + re-emits with a fresh outbox, at `now`, using the runtime's
/// tuning (redrive default = 8). Returns the emitted `CrossingAborted` flows to `source`.
/// Run the abort-reply pass with the subject's directory head owned by `owner` (`None` = no record →
/// the subject "left the source", which the head-check reaps). 3f-D: the reap keys on ownership, so the
/// re-emit tests seed `Some(SOURCE)` (still owned → re-emit) and the reap tests seed `None`/`Some(other)`.
fn scan_abort(
    runtime: &mut SagaRuntimeRes,
    now: UniverseTick,
    owner: Option<NodeId>,
) -> Vec<InterShardFlow> {
    let mut dir = DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 10_000,
        ..DirectoryTuning::default()
    });
    if let Some(node) = owner {
        dir.grant(subject(), AuthorityRef::Shard(node), Fence(1), now);
    }
    let mut outbox = OutboundBox::default();
    scan_deadlines(runtime, &mut dir, &mut outbox, EpochId(1), now);
    flows_to_node(&outbox, SOURCE)
}

/// Seed one live pending abort reply (no live saga — the saga already tombstoned; this is the
/// standalone obligation) with `last_abort_reply_emit` armed to 0 (never emitted).
fn seed_pending_reply(runtime: &mut SagaRuntimeRes, transfer: TransferId) {
    runtime.pending_abort_replies.insert(
        transfer,
        PendingAbortReply {
            transfer,
            source: SOURCE,
            subject: subject(),
        },
    );
}

#[test]
fn scan_deadlines_reemits_a_pending_abort_reply_once_per_cadence() {
    // D2: a live-source pending reply re-emits exactly ONE CrossingAborted to the source per
    // redrive-cadence window (8), and the entry stays (awaiting the ack).
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive = 8
    let transfer = crossing_xfer();
    seed_pending_reply(&mut runtime, transfer);

    // First scan at now=8: last_emit=0, 8-0 >= 8 → emit once (source still owns the subject).
    let emitted = scan_abort(&mut runtime, UniverseTick(8), Some(SOURCE));
    assert_eq!(
        emitted,
        vec![InterShardFlow::CrossingAborted(
            vd_wire::intershard::CrossingAborted {
                subject: subject(),
                transfer,
            }
        )],
        "exactly one CrossingAborted re-emitted to the source"
    );
    assert!(
        runtime.pending_abort_replies.contains_key(&transfer),
        "the entry persists until acked"
    );
    assert_eq!(
        runtime.last_abort_reply_emit,
        UniverseTick(8),
        "the cadence gate advanced"
    );
}

#[test]
fn scan_deadlines_throttles_the_abort_reemit_within_the_cadence_window() {
    // D2: within the same redrive window the re-emit is THROTTLED (the not-yet-due arm) — no second
    // egress against an alive-but-ack-stalled source.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive = 8
    let transfer = crossing_xfer();
    seed_pending_reply(&mut runtime, transfer);
    runtime.last_abort_reply_emit = UniverseTick(6); // last emitted at tick 6

    // now=10: 10-6 = 4 < 8 → NOT due, no emit (source still owns → throttled, not reaped).
    let emitted = scan_abort(&mut runtime, UniverseTick(10), Some(SOURCE));
    assert!(
        emitted.is_empty(),
        "within the window: no re-emit (throttled)"
    );
    assert_eq!(
        runtime.last_abort_reply_emit,
        UniverseTick(6),
        "the gate did not advance"
    );
}

#[test]
fn scan_deadlines_reaps_a_pending_reply_whose_subject_left_the_source() {
    // D2: when the subject NO LONGER belongs to the source (head absent — D-37 re-homed it, or it
    // transferred away), the abort is MOOT → REAPED: the entry is removed, a DELETE staged, ZERO
    // CrossingAborted emitted (the reap arm). `None` owner = no directory record for the subject.
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let transfer = crossing_xfer();
    seed_pending_reply(&mut runtime, transfer);

    let emitted = scan_abort(&mut runtime, UniverseTick(8), None);
    assert!(
        emitted.is_empty(),
        "a subject that left the source draws no re-emit"
    );
    assert!(
        !runtime.pending_abort_replies.contains_key(&transfer),
        "the moot reply was reaped"
    );
    assert_eq!(
        abort_reply_writes(&runtime, transfer, false),
        1,
        "the reap staged a persist-DELETE"
    );
}

#[test]
fn scan_deadlines_reemits_while_owned_then_reaps_when_the_subject_leaves() {
    // D2: two cadence-spaced scans re-emit twice while the source still owns the subject; then the
    // subject leaves the source (re-homed away → head no longer resolves to SOURCE) and the third scan
    // reaps. Proves the re-emit obligation persists on a LIVE-or-recovering owner and only drains once
    // the entity has genuinely moved (the adversary-review-HIGH fix: not a liveness pulse).
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default()); // redrive = 8
    let transfer = crossing_xfer();
    seed_pending_reply(&mut runtime, transfer);

    assert_eq!(
        scan_abort(&mut runtime, UniverseTick(8), Some(SOURCE)).len(),
        1,
        "first re-emit"
    );
    assert_eq!(
        scan_abort(&mut runtime, UniverseTick(16), Some(SOURCE)).len(),
        1,
        "second re-emit"
    );
    // The subject re-homed away from SOURCE (owned by DEST now) → the abort is moot → reaped.
    assert!(
        scan_abort(&mut runtime, UniverseTick(24), Some(DEST)).is_empty(),
        "no re-emit once the subject left the source"
    );
    assert!(
        !runtime.pending_abort_replies.contains_key(&transfer),
        "the third scan reaped the moot reply"
    );
}

#[test]
fn crossing_aborted_ack_drops_the_pending_entry() {
    // D3: the source's `CrossingAbortedAck` drops the pending entry — driven through the full
    // `drive_sagas` inbound path (the new ack arm). Grant the subject's head to SOURCE first, so the
    // ownership-reap does NOT preempt the ack (it would otherwise drain the moot entry before the ack
    // arrives). Then seed the entry, have SOURCE send the ack, and settle.
    let mut rig = Rig::new();
    let transfer = crossing_xfer();
    rig.grant_key(subject(), AuthorityRef::Shard(SOURCE), Fence(1)); // source still owns → no reap
    {
        let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
        runtime.pending_abort_replies.insert(
            transfer,
            PendingAbortReply {
                transfer,
                source: SOURCE,
                subject: subject(),
            },
        );
    }
    let ack = |rig: &mut Rig| {
        rig.source
            .send(
                ORCH,
                MsgClass::Saga,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::CrossingAbortedAck(
                        vd_wire::intershard::CrossingAborted {
                            subject: subject(),
                            transfer,
                        },
                    ))
                    .expect("encode"),
                ),
            )
            .expect("ack sent");
        rig.settle();
    };
    ack(&mut rig); // present → `is_some()`-true arm: drops + stages the DELETE
    assert!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .pending_abort_replies
            .is_empty(),
        "the ack dropped the pending entry"
    );
    ack(&mut rig); // redelivery → `is_some()`-false arm: idempotent no-op (no panic, no double-DELETE)
    assert!(
        rig.orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .pending_abort_replies
            .is_empty(),
        "a redelivered ack stays a no-op",
    );
}

#[test]
fn crossing_aborted_ack_is_idempotent_on_redelivery() {
    // D3: a REDELIVERED ack (whose entry is already gone) is a `is_some()`-false no-op — no panic, no
    // double-DELETE stage. Unit-drive the arm twice directly on a runtime.
    let mut runtime = SagaRuntimeRes::default();
    let transfer = crossing_xfer();
    seed_pending_reply(&mut runtime, transfer);

    // First remove: present.
    assert!(runtime.pending_abort_replies.remove(&transfer).is_some());
    runtime
        .pending_writes
        .push((StoreKey::AbortReply(transfer).bytes(), None));
    // Second (redelivery): absent → the guard's false arm is a no-op.
    assert!(
        runtime.pending_abort_replies.remove(&transfer).is_none(),
        "a redelivered ack finds nothing"
    );
    assert_eq!(
        abort_reply_writes(&runtime, transfer, false),
        1,
        "only ONE DELETE staged (the redelivery did not double-stage)"
    );
}

#[test]
fn rehydrate_restores_a_persisted_abort_reply_and_reemits_on_first_scan() {
    // D0 + crash-leg: an AbortReply record persisted before a kill-9 is restored by rehydrate, and the
    // FIRST post-restart scan re-emits CrossingAborted (a RAM-only map would have stranded the source).
    let transfer = crossing_xfer();
    let mut store = MemStore::new();
    // The Clock record is the genesis-vs-recover discriminator — seed it so rehydrate recovers.
    store.put(
        &StoreKey::Clock.bytes(),
        &encode(&(EpochId(1), UniverseTick(0))),
    );
    // The persisted abort-reply obligation (what commit_result staged pre-crash).
    let reply = PendingAbortReply {
        transfer,
        source: SOURCE,
        subject: subject(),
    };
    store.put(&StoreKey::AbortReply(transfer).bytes(), &encode(&reply));
    // COMMIT the staged writes (the group-commit barrier the orchestrator would have run pre-crash) —
    // `scan` reads only the committed set.
    store.commit();

    let recovered = rehydrate(
        &store,
        crate::universe_clock::GAME,
        SagaTuning::default(),
        LivenessTuning::default(),
        DirectoryTuning {
            lease_ttl_ticks: 10_000,
            ..DirectoryTuning::default()
        },
        vd_sim::rlm::RlmTuning::default(),
    )
    .expect("the store is non-empty (a Clock record present) → recover");
    let mut runtime = recovered.runtime;
    assert_eq!(
        runtime.pending_abort_replies.get(&transfer),
        Some(&reply),
        "rehydrate restored the persisted abort reply"
    );
    // The first post-restart scan (last_abort_reply_emit == 0) re-emits immediately (source still owns).
    let emitted = scan_abort(&mut runtime, UniverseTick(8), Some(SOURCE));
    assert_eq!(
        emitted,
        vec![InterShardFlow::CrossingAborted(
            vd_wire::intershard::CrossingAborted {
                subject: subject(),
                transfer,
            }
        )],
        "the restored obligation re-emits on the first post-restart scan (crash-leg proof)"
    );
}

// ===================== the ruler switch, slice 1: the exterior crossing saga =====================

fn hull_key() -> DirectoryKey {
    DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0))
}

fn exterior_req(fence: Fence) -> vd_wire::intershard::ExteriorCrossingRequest {
    vd_wire::intershard::ExteriorCrossingRequest {
        subject: hull_key(),
        from_realm: FROM_REALM,
        to_realm: TO_REALM,
        subject_fence: fence,
        attempt: 0,
    }
}

fn decoded(inbound: &[Inbound]) -> Vec<InterShardFlow> {
    inbound
        .iter()
        .filter_map(|i| match i {
            Inbound::Wire { bytes, .. } => postcard::from_bytes(bytes).ok(),
            _ => None,
        })
        .collect()
}

#[test]
fn an_exterior_request_starts_a_session_less_saga_that_walks_to_done_without_a_gateway() {
    let mut rig = Rig::new();
    // The hull's exterior is held by the SOURCE parent; the destination realm runs on DEST.
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    let latched = crossing_transfer_id(hull_key(), Fence(1), 0);
    let ctx = rig.saga_ctx(latched);
    assert!(ctx.exterior);
    assert_eq!(ctx.session, SessionId::NONE);
    assert_eq!(ctx.source, SOURCE);
    assert_eq!(ctx.dest, DEST);
    assert_eq!(ctx.expected_fence, Fence(1));
    assert_eq!(ctx.from_realm, FROM_REALM);
    assert_eq!(ctx.to_realm, TO_REALM);
    assert_eq!(rig.live(), 1);
    assert_eq!(rig.count(SagaRuntimeRes::exterior_crossings_started), 1);
    assert_eq!(rig.count(SagaRuntimeRes::crossings_started), 0);
    // The walk opens at the flush: the source is asked for the exterior, the gateway for nothing.
    assert!(
        decoded(&rig.drain_source()).contains(&InterShardFlow::FlushSource(
            vd_wire::intershard::FlushSource {
                transfer: latched,
                subject: hull_key(),
                step_id: FLUSH_SOURCE_STEP,
                to_realm: TO_REALM,
                to_parent: None,
            }
        )),
        "the source is asked to flush the exterior"
    );
    assert!(rig.drain_gateway().is_empty(), "no gateway takes part");
    // The source ships the pose: the CAS moves the exterior to DEST at the next fence.
    rig.source
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                    transfer_id: latched,
                    step_id: FLUSH_SOURCE_STEP,
                    pose: flushed_pose(),
                    drained_seq: 0,
                    state: vec![],
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
    let head = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(hull_key())
        .expect("the exterior is recorded");
    assert_eq!(head.authority, AuthorityRef::Shard(DEST));
    let new_fence = head.fence;
    assert!(new_fence > Fence(1));
    // The envelope reaches the destination, naming the hull by its entity; the demote reaches the source.
    let to_dest = decoded(&rig.drain_dest());
    let envelope = to_dest.iter().find_map(|f| match f {
        InterShardFlow::Transfer(env) => Some(env.clone()),
        _ => None,
    });
    let envelope = envelope.expect("the destination receives the exterior's envelope");
    assert_eq!(envelope.fence, new_fence);
    match envelope.payload {
        vd_wire::intershard::TransitionPayload::StubCrossing {
            entity,
            from_realm,
            to_realm,
            ..
        } => {
            assert_eq!(DirectoryKey::Ship(entity), hull_key());
            assert_eq!(from_realm, FROM_REALM);
            assert_eq!(to_realm, TO_REALM);
        }
        other => panic!("not a crossing payload: {other:?}"),
    }
    assert!(
        decoded(&rig.drain_source()).contains(&InterShardFlow::Demote(
            vd_wire::intershard::DemoteCmd {
                transfer: latched,
                subject: hull_key(),
                new_owner_fence: new_fence,
                step_id: vd_wire::intershard::DEMOTE_STEP,
            }
        )),
        "the source is demoted at the new fence"
    );
    assert!(rig.drain_gateway().is_empty(), "still no gateway");
    // The demote ack brings the promote; the promote ack ends the walk with no release.
    rig.ack(TransferControlAck::DemoteAck { transfer: latched });
    assert!(
        decoded(&rig.drain_dest()).contains(&InterShardFlow::Promote(
            vd_wire::intershard::PromoteCmd {
                transfer: latched,
                subject: hull_key(),
                new_fence,
                step_id: vd_wire::intershard::PROMOTE_STEP,
                source: SOURCE,
            }
        )),
        "the destination is promoted"
    );
    rig.promote_ack(latched);
    assert_eq!(rig.live(), 0, "done at the promote ack");
    assert!(rig.drain_gateway().is_empty(), "no release at a gateway");
    // ★ THE MOVE IS READ FROM THE COMMIT ITSELF — the shipped path. MEASURED on the
    // fifth flight (2026-09-03): the note used to read only the caller's own event, the hull's
    // hand-down committed inside the quiescence run, no note was taken, the reconciler never
    // re-keyed the hull and the gateway was never told. ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (c)):
    // the directory names each exterior key that took another holder, whoever committed it. Nothing in this rig names
    // the path of the new parent yet, so the move waits, counted once; the first demand of that parent lands it.
    assert_eq!(moves_of(&mut rig), (0, 1), "the move waits for its place");
    rig.dest
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::RealmDemand(keep_alive(TO_REALM)))
                    .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
    assert_eq!(
        moves_of(&mut rig),
        (1, 1),
        "the hull moved house to {TO_REALM:?}"
    );
}

/// The keep-alive of the star system `realm`, as its own shard sends it: it names the system's path.
fn keep_alive(realm: RealmId) -> vd_wire::intershard::RealmDemand {
    let level = vd_core::worldgen::level_of(realm);
    let path = vd_core::realm_path::RealmPath::from_levels(vec![level]);
    vd_wire::intershard::RealmDemand {
        child: vd_core::realm_coord::RealmCoord::from_path(path).expect("one level is a leaf"),
        parent_fence: Fence(1),
        verb: vd_wire::intershard::DemandVerb::KeepAlive,
        universe_tick: UniverseTick(1),
    }
}

/// The realm manager's account of the moves (F8-14a): how many landed and were told, and how many waited.
fn moves_of(rig: &mut Rig) -> (u64, u64) {
    let world = rig.orch.world_mut();
    let rlm = world.resource::<crate::rlm_runtime::RlmReconcilerRes>();
    (rlm.reparents_applied, rlm.reparents_unresolved)
}

#[test]
fn an_exterior_request_from_a_node_that_does_not_hold_the_exterior_is_dropped() {
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    // Sent by DEST, which does not hold the exterior.
    rig.exterior_request(exterior_req(Fence(1)), true);
    rig.settle();
    assert_eq!(rig.live(), 0);
    assert_eq!(rig.count(SagaRuntimeRes::exterior_request_unattested), 1);
    assert_eq!(rig.count(SagaRuntimeRes::exterior_crossings_started), 0);
}

#[test]
fn an_exterior_request_with_no_destination_head_or_no_subject_is_counted() {
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    assert_eq!(rig.live(), 0);
    assert_eq!(rig.count(SagaRuntimeRes::crossing_unresolved), 1);
    // A subject nobody recorded.
    let mut rig = Rig::new();
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    assert_eq!(rig.count(SagaRuntimeRes::crossing_subject_gone), 1);
    // A redelivered request for a live saga is one saga.
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    assert_eq!(rig.live(), 1);
    assert_eq!(rig.count(SagaRuntimeRes::exterior_crossings_started), 1);
}

/// Drive an already-started durable saga from its `PrepareSubscribe` to the in-process commit: the
/// gateway prepares, cuts and freezes, then the source flushes its pose and the CAS wins.
fn walk_to_commit(rig: &mut Rig) {
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 42,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 42,
    });
    rig.flush();
}

#[test]
fn a_hulls_exterior_key_on_an_ordinary_crossing_ships_the_destination_no_envelope() {
    // A hull's exterior key names WHO AUTHORS THE HULL'S PLACEMENT — its parent. It never names an
    // occupant a destination shard could adopt. Only an exterior saga may name the hull by that key,
    // and the envelope builder says so: it takes the entity out of a `Ship` key for an EXTERIOR saga
    // and for nothing else.
    //
    // Example: System 7 hands the hull's exterior over on an ORDINARY occupant crossing. The
    // authority still moves to System 8's shard, because that is what the CAS does. But no crossing
    // envelope goes down the lane, because there is no occupant on the other end to receive it.
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.trigger(SagaCtx {
        subject: hull_key(),
        ..ctx(DurabilityClass::Durable, Fence(1))
    });
    let _ = rig.drain_dest();
    walk_to_commit(&mut rig);
    let head = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(hull_key())
        .expect("the exterior is recorded");
    assert_eq!(head.authority, AuthorityRef::Shard(DEST));
    assert_eq!(head.fence, Fence(1).next());
    assert_eq!(
        rig.drain_dest(),
        vec![],
        "no envelope: the exterior key names no occupant the destination could adopt"
    );
}

#[test]
fn a_committed_exterior_saga_over_an_occupant_key_leaves_the_reconciler_no_note() {
    // The directory names a move for the ONE key that can name a hull's parent, and for no other. An
    // exterior saga whose subject is an OCCUPANT commits like any other hand-over, but no realm moved
    // house, so the reconciler hears nothing and moves no cell.
    //
    // Example: a player's key rides the exterior lane from System 7 to System 8. The player arrives.
    // No hull changed parent, so the reconciler's account of moves stays at zero.
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.trigger(SagaCtx {
        exterior: true,
        ..ctx(DurabilityClass::Durable, Fence(1))
    });
    walk_to_commit(&mut rig);
    assert_eq!(rig.subject_head().authority, AuthorityRef::Shard(DEST));
    assert_eq!(
        moves_of(&mut rig),
        (0, 0),
        "an occupant is not a realm: no move is named"
    );
}

// ── F1, the hull's re-home (the step 1 plan's §3.37 gate 3, written before the run) ─────────────────────────────────────

/// A hull's exterior walk, as the orchestrator holds it: the hull's `Ship` key, no session.
fn exterior_ctx() -> SagaCtx {
    SagaCtx {
        exterior: true,
        subject: hull_key(),
        session: SessionId::NONE,
        ..ctx(DurabilityClass::Durable, Fence(1))
    }
}

/// Set the orchestrator's latch on `node`, as one failed delivery toward it does (the default tuning: one notice latches).
fn latch_dead(rig: &mut Rig, node: NodeId) {
    rig.orch
        .world_mut()
        .resource_mut::<SagaRuntimeRes>()
        .liveness
        .record_unreachable(node, UniverseTick(0));
}

/// The destination speaks again: its realm's lease renewal reaches the orchestrator, which clears the latch.
fn dest_speaks(rig: &mut Rig) {
    rig.dest
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseRenew {
                    key: DirectoryKey::Realm(TO_REALM),
                    fence: Fence(5),
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
}

/// ★ G-HULL-REHOME b (F1; the step 1 plan's §3.37 gate 3, written before the run): the re-home of a hull's exterior walk
/// names the hull and carries its flushed pose and bytes verbatim; the same `Ship` key outside an exterior walk names
/// nothing, so the occupant's path can never adopt a hull.
///
/// Example: the galaxy's shard dies after the hull's commit. The orchestrator re-homes the hull to System 7 with the pose
/// and the exterior bytes System 7 flushed.
#[test]
fn g_hull_rehome_b_a_hulls_re_home_names_the_hull_with_its_pose_and_bytes_verbatim() {
    let hull = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    assert_eq!(
        crate::saga_runtime::crossing::subject_entity(&exterior_ctx()),
        Some(hull),
        "an exterior walk's Ship key names its hull"
    );
    let occupant_walk = SagaCtx {
        exterior: false,
        ..exterior_ctx()
    };
    assert_eq!(
        crate::saga_runtime::crossing::subject_entity(&occupant_walk),
        None,
        "a Ship key outside an exterior walk names nothing"
    );
    assert_eq!(
        crate::saga_runtime::crossing::subject_entity(&ctx(DurabilityClass::Durable, Fence(1))),
        Some(subject_eid()),
        "an occupant's Entity key names the occupant"
    );
    let bytes = vec![0x02, 0x00, 0x11, 0x7f];
    let Some(InterShardFlow::ReHome(cmd)) = build_rehome(
        &exterior_ctx(),
        Fence(2),
        Some(flushed_pose()),
        &bytes,
        EpochId(1),
    ) else {
        panic!("a hull's re-home is built");
    };
    assert_eq!(
        (cmd.subject, cmd.new_fence, cmd.state),
        (
            hull_key(),
            Fence(2),
            ReHomeState::PoseAndState {
                pose: flushed_pose(),
                state: bytes.clone(),
            }
        ),
        "the hull's key, the new fence, the pose and the bytes verbatim"
    );
    assert_eq!(
        build_rehome(
            &occupant_walk,
            Fence(2),
            Some(flushed_pose()),
            &bytes,
            EpochId(1)
        ),
        None,
        "no re-home for a Ship key outside an exterior walk"
    );
}

/// ★ G-HULL-REHOME c (F1; the step 1 plan's §3.37 gate 3, written before the run): no occupant's crossing starts toward a
/// latched-dead destination. The request is counted and dropped; the source re-drives it, and after the destination speaks
/// again the same request starts the saga.
///
/// Example: a player walks to the edge of System 8 while System 8's shard is dead. The player stays whole in System 7.
/// When System 8's shard renews its lease, the player's next request starts the crossing.
#[test]
fn g_hull_rehome_c_no_occupant_crossing_starts_toward_a_dead_destination_until_it_speaks() {
    let mut rig = Rig::new();
    rig.grant_subject(Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    latch_dead(&mut rig, DEST);
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();
    assert_eq!(rig.live(), 0, "no saga toward a dead destination");
    assert_eq!(
        (
            rig.count(SagaRuntimeRes::crossing_dest_dead),
            rig.count(SagaRuntimeRes::crossings_started),
            rig.count(SagaRuntimeRes::crossing_unresolved),
            rig.count(SagaRuntimeRes::crossing_subject_gone),
        ),
        (1, 0, 0, 0)
    );
    assert_eq!(rig.drain_source(), vec![], "nothing is asked of the source");
    assert_eq!(
        rig.drain_gateway(),
        vec![],
        "nothing is asked of the gateway"
    );
    dest_speaks(&mut rig);
    rig.crossing_request(crossing_req(Fence(1)));
    rig.settle();
    assert_eq!(rig.live(), 1, "the re-driven request starts the saga");
    assert_eq!(
        (
            rig.count(SagaRuntimeRes::crossing_dest_dead),
            rig.count(SagaRuntimeRes::crossings_started),
        ),
        (1, 1)
    );
}

/// ★ G-HULL-REHOME d (F1; the step 1 plan's §3.37 gate 3, written before the run): no hull's exterior crossing starts
/// toward a latched-dead destination. The hull keeps flying in its old parent, which re-drives the request; after the
/// destination speaks again the same request starts the walk.
///
/// Example: a hull climbs out of System 7 toward the galaxy while the galaxy's shard is dead. System 7 keeps the hull.
/// When the galaxy's shard renews its lease, System 7's next request starts the walk.
#[test]
fn g_hull_rehome_d_no_exterior_crossing_starts_toward_a_dead_destination_until_it_speaks() {
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    latch_dead(&mut rig, DEST);
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    assert_eq!(rig.live(), 0, "no walk toward a dead destination");
    assert_eq!(
        (
            rig.count(SagaRuntimeRes::crossing_dest_dead),
            rig.count(SagaRuntimeRes::exterior_crossings_started),
            rig.count(SagaRuntimeRes::exterior_request_unattested),
            rig.count(SagaRuntimeRes::crossing_unresolved),
        ),
        (1, 0, 0, 0)
    );
    assert_eq!(
        rig.drain_source(),
        vec![],
        "no flush is asked of the hull's parent"
    );
    dest_speaks(&mut rig);
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    assert_eq!(rig.live(), 1, "the re-driven request starts the walk");
    assert_eq!(
        (
            rig.count(SagaRuntimeRes::crossing_dest_dead),
            rig.count(SagaRuntimeRes::exterior_crossings_started),
        ),
        (1, 1)
    );
}

// ── ★ THE HEAD RIGHT AFTER THE STEP (slice 2's part 2d; the step 1 plan's §3.65 item 2 rule 1, G-HEAD-PUSH) ───────────
//
// A step that places a thing (a hull's envelope, a re-home) can reach a receiver that holds no row of it. There the head
// of the thing's key decides the step. So the orchestrator sends that head right after the step, on the same lane, and
// the head comes in the step's own delivery. Example: System 7 hands a hull to the galaxy. The galaxy's shard gets the
// envelope and, right after it, the hull's head, which names the galaxy's shard at the new fence.

/// The head of `key` on the wire, as the orchestrator's directory answers it.
fn head_flow(
    key: DirectoryKey,
    record: Option<vd_wire::seams::directory::OwnerRecord>,
) -> InterShardFlow {
    InterShardFlow::DirectoryReply(vd_wire::seams::directory::DirectoryReply::Head { key, record })
}

/// The envelope of `entity` that the orchestrator builds from the flushed pose and bytes (the epoch is the rigs' own).
fn envelope_of(
    entity: EntityId,
    transfer: TransferId,
    fence: Fence,
    state: Vec<u8>,
) -> InterShardFlow {
    InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: transfer,
        universe_epoch: EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence,
        step_id: STUB_CROSSING_STEP,
        class: DurabilityClass::Durable,
        payload: TransitionPayload::StubCrossing {
            entity,
            from_realm: FROM_REALM,
            to_realm: TO_REALM,
            pose: flushed_pose(),
            state,
        },
    })
}

/// A new orchestrator's saga book and directory, with the default tuning (the re-drive at 8 ticks, the abort at 24).
fn saga_book() -> (SagaRuntimeRes, DirectoryCore) {
    (
        SagaRuntimeRes::with_tuning(SagaTuning::default()),
        DirectoryCore::new(DirectoryTuning {
            lease_ttl_ticks: 10_000,
            ..DirectoryTuning::default()
        }),
    )
}

/// ★ G-HEAD-PUSH a and b (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2 rule 1; written before its
/// run): a hull's envelope brings the hull's head. Required, exact: (a) at the commit, through the whole path, the
/// destination gets the envelope and then the head, which names the destination at the new fence; (b) when the promote's
/// timeout sends the envelope again, the destination gets the envelope, the head and the promote, in that order.
///
/// Example: System 7 hands a hull to the galaxy. The galaxy's shard gets the hull's envelope and, in the same delivery,
/// the hull's head, so it can place the hull although it holds no row of the hand-over.
///
/// Predicted on today's code: FAILS at (a) (the destination gets the envelope alone).
#[test]
fn g_head_push_a_hull_s_envelope_brings_the_hull_s_head() {
    let bytes = vec![0x02, 0x00, 0x11, 0x7f];
    let hull = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    // (a) The commit, through the whole path.
    let mut rig = Rig::new();
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    rig.exterior_request(exterior_req(Fence(1)), false);
    rig.settle();
    let latched = crossing_transfer_id(hull_key(), Fence(1), 0);
    rig.source
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                    transfer_id: latched,
                    step_id: FLUSH_SOURCE_STEP,
                    pose: flushed_pose(),
                    drained_seq: 0,
                    state: bytes.clone(),
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
    let head = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(hull_key());
    let new_fence = head.expect("the hull's exterior is recorded").fence;
    assert_eq!(
        decoded(&rig.drain_dest()),
        vec![
            envelope_of(hull, latched, new_fence, bytes.clone()),
            head_flow(hull_key(), head)
        ],
        "(a) the envelope, then the hull's head"
    );
    // (b) The promote's timeout sends the envelope again.
    let (mut runtime, mut dir) = saga_book();
    let _ = dir.grant(
        hull_key(),
        AuthorityRef::Shard(DEST),
        Fence(2),
        UniverseTick(0),
    );
    runtime.sagas.insert(
        XFER,
        LiveSaga {
            ctx: exterior_ctx(),
            state: SagaState::Promoting {
                new_fence: Fence(2),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            },
            gateway: GATEWAY,
            since: UniverseTick(0),
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), bytes.clone());
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        flows_to_node(&outbox, DEST),
        vec![
            envelope_of(hull, XFER, Fence(2), bytes),
            head_flow(hull_key(), dir.head(hull_key())),
            InterShardFlow::Promote(PromoteCmd {
                transfer: XFER,
                subject: hull_key(),
                new_fence: Fence(2),
                step_id: PROMOTE_STEP,
                source: SOURCE,
            }),
        ],
        "(b) the envelope, the hull's head, then the promote"
    );
}

/// ★ G-HEAD-PUSH c and d (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2 rule 1; written before its
/// run): a re-home brings the head of its thing, whatever the thing is. Required, exact: (c) at the re-home's commit the
/// target gets the re-home and then the head, which names the target at the new fence; (d) at the timeout that sends
/// the re-home again, the target gets the re-home and the head again.
///
/// Example: the galaxy's shard dies after a player's crossing commits there. The orchestrator re-homes the player to
/// System 7. System 7's shard gets the re-home and, in the same delivery, the player's head, which names System 7's
/// shard.
///
/// Predicted on today's code: FAILS at (c) (the target gets the re-home alone).
#[test]
fn g_head_push_a_re_home_brings_the_head_of_its_thing() {
    let target = NodeId(9);
    let (mut runtime, mut dir) = saga_book();
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let re_home = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    // (c) The re-home's commit.
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(5),
        XFER,
        SagaEvent::ReHomeTo { target },
    );
    let head = dir.head(subject());
    assert_eq!(
        head.map(|record| (record.authority, record.fence)),
        Some((AuthorityRef::Shard(target), Fence(2)))
    );
    assert_eq!(
        flows_to_node(&outbox, target),
        vec![re_home.clone(), head_flow(subject(), head)],
        "(c) the re-home, then the thing's head"
    );
    // (d) The timeout sends the re-home again.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(13),
    );
    assert_eq!(
        flows_to_node(&outbox, target),
        vec![re_home, head_flow(subject(), head)],
        "(d) the re-home again, then the thing's head again"
    );
}

/// ★ G-HEAD-PUSH e (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2 rule 1; written before its run): a
/// player's crossing brings no head. Its grant at the destination is already the head's decision, so the rule adds
/// nothing there. Required, exact: when the promote's timeout sends a player's envelope again, the destination gets the
/// envelope and the promote, and no head.
///
/// Example: a player walks from System 7 into System 8 and the promote is lost. System 8's shard gets the player's
/// envelope and the promote again, as before slice 2's part 2d.
///
/// Predicted on today's code: PASSES (no head is sent), and after the build too.
#[test]
fn g_head_push_e_a_player_s_crossing_brings_no_head() {
    let (mut runtime, mut dir) = saga_book();
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(2),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        flows_to_node(&outbox, DEST),
        vec![
            envelope_of(subject_eid(), XFER, Fence(2), Vec::new()),
            InterShardFlow::Promote(PromoteCmd {
                transfer: XFER,
                subject: subject(),
                new_fence: Fence(2),
                step_id: PROMOTE_STEP,
                source: SOURCE,
            }),
        ],
        "the envelope and the promote, and no head"
    );
}

// ── ★ WHO IS TOLD WHERE A RE-HOME TOOK A THING (F4; ruling PH50; the step 1 plan's §3.77) ──────────────────────────
//
// At a commit the gateway of a player learns the player's new holder, and a hull's commit leaves a note "this child moved
// to this parent" for the realm lifecycle and for the gateways of those aboard. A re-home moves the thing once more, so the
// same receivers are told again. Example: the galaxy's shard dies after a player's commit there. System 7 gets the player
// back, and the player's gateway gets the directory's head of the player, which names System 7's shard.

/// ★ G-REHOME-STICK, THE ORCHESTRATOR'S HALF (F4; ruling PH50; the step 1 plan's §3.77 items 4 and 10; written before its
/// run). Required, exact: (a) at the re-home's commit the player's gateway gets the player's head and nothing else, and the
/// head names the target at the new fence; (b) at the timeout that sends the re-home again, the gateway gets the head again;
/// (c) the head is the one that the directory holds at that moment, never the one of the commit.
///
/// Example: the orchestrator gives a player back to System 7 at fence 2, and the gateway sends the player's stick to System
/// 7's shard. In (c) the player went on into System 8 at fence 3 before the re-home's end: the next copy of the head names
/// System 8's shard.
///
/// Predicted on today's code: FAILS at (a) (the gateway gets nothing).
#[test]
fn g_rehome_stick_the_gateway_gets_the_players_head_at_the_re_home_and_at_each_re_drive() {
    let target = NodeId(9);
    let (mut runtime, mut dir) = saga_book();
    session_head(&mut dir); // ★ F6-2: the player's session stands (its client is connected)
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    // (a) The re-home's commit.
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(5),
        XFER,
        SagaEvent::ReHomeTo { target },
    );
    let head = dir.head(subject());
    assert_eq!(
        head.map(|record| (record.authority, record.fence)),
        Some((AuthorityRef::Shard(target), Fence(2)))
    );
    assert_eq!(
        flows_to_node(&outbox, GATEWAY),
        vec![head_flow(subject(), head)],
        "(a) the gateway gets the player's head at the re-home's commit"
    );
    // (b) The timeout sends the re-home again.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(13),
    );
    assert_eq!(
        flows_to_node(&outbox, GATEWAY),
        vec![head_flow(subject(), head)],
        "(b) the head again at the re-drive"
    );
    // (c) The player went on before the re-home's end.
    let onward = AuthorityRef::Shard(NodeId(11));
    let _ = dir.commit_cas(subject(), Fence(2), onward, UniverseTick(14));
    let newer = dir.head(subject());
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(21),
    );
    assert_eq!(
        (
            newer.map(|record| (record.authority, record.fence)),
            flows_to_node(&outbox, GATEWAY)
        ),
        (Some((onward, Fence(3))), vec![head_flow(subject(), newer)]),
        "(c) the head that the directory holds now"
    );
}

/// ★ G-REHOME-PARENT, THE ORCHESTRATOR'S HALF (F4; ruling PH50; the step 1 plan's §3.77 items 1, 4 and 10; written before
/// its run): each commit of a hull's walk leaves one note, and the note names the parent and the node that hold the hull
/// AFTER that commit. Required, exact: (a) the walk's own commit names the walk's destination; (b) the commit of its
/// re-home names the realm of the flushed pose and the target; (c) the timeout that sends the re-home again leaves no note;
/// (d) nothing goes to the slot where a player's walk holds its gateway (a hull's walk has no gateway; its old parent's
/// node stands there).
///
/// Example: a hull flies out of System 7 toward System 8, and System 8's shard dies after the commit. The first note says
/// "the hull is System 8's child"; the note of the re-home says "the hull is System 7's child, on System 7's shard", so
/// the pilot's chain of realms names System 7 again.
///
/// Predicted on today's code: FAILS at (b) (the note names System 8 and its dead shard).
#[test]
fn g_rehome_parent_the_note_of_a_hulls_re_home_names_the_parent_that_holds_it() {
    let hull = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
    let bytes = vec![0x02, 0x00, 0x11, 0x7f];
    let target = NodeId(9);
    let (mut runtime, mut dir) = saga_book();
    // ★ CHANGED WITH F8-14a (ruling PH83; the step 1 plan's §3.115 item 4 gate 11): the realm manager makes the note, from
    // the directory. System 8's shard holds the galaxy's side of the walk, and System 7 runs on the re-home's target.
    let spawner = vd_sim::io::mem::MemSpawner::new(MemHub::new(), NodeId(1000), 8);
    let mut rlm = crate::rlm_runtime::RlmReconcilerRes::new(
        vd_sim::rlm::RlmTuning::default(),
        Box::new(spawner),
    );
    for (key, node) in [
        (hull_key(), SOURCE),
        (DirectoryKey::Realm(TO_REALM), DEST),
        (DirectoryKey::Realm(FROM_REALM), target),
    ] {
        let _ = dir.grant(key, AuthorityRef::Shard(node), Fence(1), UniverseTick(0));
    }
    for realm in [TO_REALM, FROM_REALM] {
        rlm.record_demand(&keep_alive(realm), &dir, UniverseTick(0));
    }
    let boarded = rlm.settle_moves(&mut dir, UniverseTick(0));
    let (opened, _) = saga::start(&exterior_ctx());
    runtime.sagas.insert(
        XFER,
        LiveSaga {
            ctx: exterior_ctx(),
            state: opened,
            // The slot of a player's gateway; a hull's walk keeps its old parent's node there.
            gateway: SOURCE,
            since: UniverseTick(0),
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
    // (a) The old parent flushes the hull, and the walk commits.
    stash_flush(&mut runtime, XFER, flushed_pose(), bytes.clone());
    let mut outbox = OutboundBox::default();
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(1),
        XFER,
        SagaEvent::SourceFlushed { drained_seq: 0 },
    );
    let first = rlm.settle_moves(&mut dir, UniverseTick(1));
    // (b) The old parent lets the hull go, the new parent's shard is dead, and the re-home commits.
    let mut outbox = OutboundBox::default();
    for event in [SagaEvent::DemoteAcked, SagaEvent::ReHomeTo { target }] {
        outbox = OutboundBox::default();
        deliver(
            &mut runtime,
            &mut dir,
            &mut outbox,
            EpochId(1),
            UniverseTick(5),
            XFER,
            event,
        );
    }
    let second = rlm.settle_moves(&mut dir, UniverseTick(5));
    let re_homed = (
        flows_to_node(&outbox, target),
        flows_to_node(&outbox, SOURCE),
    );
    // (c) The timeout sends the re-home again.
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(13),
    );
    let re_driven = (
        flows_to_node(&outbox, target),
        flows_to_node(&outbox, SOURCE),
    );
    let steps = vec![
        InterShardFlow::ReHome(ReHomeCmd {
            transfer: XFER,
            universe_epoch: EpochId(1),
            subject: hull_key(),
            new_fence: Fence(3),
            step_id: RE_HOME_STEP,
            state: ReHomeState::PoseAndState {
                pose: flushed_pose(),
                state: bytes,
            },
            source: SOURCE,
        }),
        head_flow(hull_key(), dir.head(hull_key())),
    ];
    let note = |parent: RealmId, node: NodeId, at: u64| vd_wire::intershard::ExteriorMoved {
        child: keep_alive(parent)
            .child
            .child(vd_core::worldgen::level_of(hull)),
        parent_node: node,
        at: UniverseTick(at),
    };
    assert_eq!(
        (boarded, first),
        (vec![], vec![note(TO_REALM, DEST, 1)]),
        "(a) the walk's own commit: the hull is the destination's child (and no note before it)"
    );
    assert_eq!(
        second,
        vec![note(FROM_REALM, target, 5)],
        "(b) the re-home's commit: the hull is the child of the realm that holds it"
    );
    assert_eq!(
        rlm.settle_moves(&mut dir, UniverseTick(13)),
        vec![],
        "(c) no note at a re-drive"
    );
    assert_eq!(
        (re_homed, re_driven),
        ((steps.clone(), vec![]), (steps, vec![])),
        "(d) the re-home and its head go to the target, and nothing goes to the gateway's slot"
    );
}

// ── ★ A LATE COPY OF A STEP (slice 2; the step 1 plan's §3.59, G-LATE-5 and G-LATE-6) ──────────────────────────────
//
// A copy of a step can come at any later time (the fabric delivers at least once, and a shard's outbox sends a
// `Retained` frame again at its next boot). These tests assert the cure's result, so each one fails on the code
// before slice 2. Example: a crate left the galaxy for System 8 an hour ago, and a late batch from System 7 makes an
// `Arriving` crate in the galaxy.

/// ★ G-LATE-5 (D2): the orchestrator answers an acknowledgement of a hand-over that has no live saga (it ended, or
/// this orchestrator never started it) with the existing discard to the node that sent it, so the destination
/// removes a copy that a late batch made and ends its kept id. The discard carries the genesis fence: no live saga
/// names a token fence, and the destination reads no fence from a discard. ★ CORRECTED by D10 (ruling PH48; the step
/// 1 plan's §3.60 item 2.3 and §3.62 item 6.2): the answer is the discard of the acknowledged copy (its adopt id),
/// never the old discard of the whole batch.
#[test]
fn g_late_5_an_acknowledgement_of_an_ended_hand_over_is_answered_with_its_discard() {
    let mut rig = Rig::new();
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.batch_adopted(XFER); // no live saga for XFER
    assert_eq!(
        rig.drain_dest(),
        vec![flow_inbound(&discard_copy(XFER, DEST_ADOPT))],
        "the destination that acknowledged an ended hand-over gets the discard of that copy"
    );
    assert!(
        rig.drain_source().is_empty(),
        "nothing goes to a source that no saga names"
    );
    assert_eq!(rig.live(), 0, "the answer starts no saga");
}

/// ★ G-LATE-6 (D2a, D2's condition): the orchestrator stores a loose thing's saga and its go-token in the tick that
/// sends its grant (persist-before-effect), so "no live saga" always means "the hand-over ended". Example: the
/// orchestrator crashes in the tick that grants a crate's crossing out of System 7; at its next boot it reads the
/// crate's saga from its store, so the crate's first acknowledgement drives that saga and never brings a discard.
#[test]
fn g_late_6_a_loose_things_saga_is_stored_in_the_tick_that_sends_its_grant() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source(); // discard the LeaseGrant reply (seeding artifact)
    rig.transient_crossing_request(transient_req(Fence(2))); // ONE tick: the grant leaves at its end
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let grants = rig.drain_source().len();
    let saga_stored = rig.store.get(&StoreKey::Saga(batch).bytes()).is_some();
    let token_stored = rig
        .store
        .get(&StoreKey::BatchGo(BatchId(batch)).bytes())
        .is_some();
    let live = rig.live();
    assert_eq!(
        (grants, saga_stored, token_stored, live),
        (1, true, true, 1),
        "the grant, the saga's store record, its token's store record and the live saga come in one tick"
    );
    // The census reader counts the same two records by their families.
    assert_eq!(hand_over_records(&rig.store), (1, 1));
}

/// The DEST's proof that it applied a loose thing's promote for `batch`. ★ D10: the new arm (`PromoteProof`) names the
/// promoted copy's adopt id ([`DEST_ADOPT`]) and its outcome.
fn dest_promote_applied(rig: &mut Rig, batch: TransferId) {
    dest_proves(rig, batch, DEST_ADOPT, CopyOutcome::Promoted);
}

/// ★ D10: the DEST's proof of a promote of (`batch`, `adopt`) with `outcome`.
fn dest_proves(rig: &mut Rig, batch: TransferId, adopt: u64, outcome: CopyOutcome) {
    rig.dest
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::PromoteProof {
                    transfer_id: batch,
                    step_id: TRANSIENT_DROP_STEP,
                    adopt,
                    outcome,
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
}

/// ★ G-LATE-6b (D2a across a kill; the advisor's gate after the 2a runs): the orchestrator dies in the tick that sent
/// a crate's grant and comes back from its store. The crate's first acknowledgement then drives the stored saga (the
/// release to the source) and never brings a discard. Example: the orchestrator crashes as it grants a crate's
/// crossing out of System 7; the galaxy adopts the crate's batch; the rebuilt orchestrator releases System 7's copy.
#[test]
fn g_late_6b_a_grant_whose_orchestrator_died_in_its_tick_still_has_its_saga() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source(); // discard the LeaseGrant reply (seeding artifact)
    rig.transient_crossing_request(transient_req(Fence(2))); // ONE tick: the grant leaves at its end
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.rebuild(); // the orchestrator dies after that tick and comes back from its store
    rig.batch_adopted(batch);
    let release = flow_inbound(&InterShardFlow::TransientRelease(TransientHandoff {
        transfer: batch,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: realm_fence,
    }));
    // ★ CORRECTED by D10: the discard that D2 would send is the discard of the acknowledged copy.
    let discard = flow_inbound(&discard_copy(batch, DEST_ADOPT));
    let to_source = rig.drain_source();
    let to_dest = rig.drain_dest();
    assert_eq!(
        (to_source.contains(&release), to_dest.contains(&discard)),
        (true, false),
        "the rebuilt orchestrator releases the source's copy and sends the destination no discard: to the source \
         {to_source:?}, to the destination {to_dest:?}"
    );
}

/// ★ G-LATE-9 (D2's condition at a dead source; the advisor's hole 1 after the 2a runs): a dead source's
/// self-promote keeps the saga live until the destination confirms the promote. So an acknowledgement that the
/// destination sent before the promote reached it never brings a discard, and a discard can never overtake the
/// promote. Example: System 7 dies after the galaxy adopted its crate; the orchestrator promotes the galaxy's copy;
/// the galaxy's acknowledgement of the batch, sent one tick before the promote came, reaches the orchestrator after
/// it; the crate must stay in the galaxy.
///
/// ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): behind the proof the source is told that its copy
/// is over, and the saga ends at the source's own word (it ended at the proof, with no word to the source).
#[test]
fn g_late_9_a_dead_sources_self_promote_ends_its_saga_only_at_the_promotes_proof() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle(); // the saga starts (AwaitAdopt)
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    rig.batch_adopted(batch); // AwaitRelease: the release goes to the source, which never answers
    // The pin (green today): the release's bytes that G-LATE-6b expects, so 6b turns green for the right reason.
    let release = flow_inbound(&InterShardFlow::TransientRelease(TransientHandoff {
        transfer: batch,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: realm_fence,
    }));
    assert!(
        rig.drain_source().contains(&release),
        "the destination's first acknowledgement releases the source's copy"
    );
    let _ = rig.drain_dest();
    // ★ D10: the self-promote names the id that the destination acknowledged.
    let promote = flow_inbound(&promote_copy(batch, realm_fence, DEST_ADOPT));
    let mut promoted = false;
    for _ in 0..64 {
        let now = rig.orch.world_mut().resource::<ClockSample>().universe_tick;
        rig.orch
            .world_mut()
            .resource_mut::<SagaRuntimeRes>()
            .liveness
            .record_unreachable(SOURCE, now);
        rig.settle();
        if rig.drain_dest().contains(&promote) {
            promoted = true;
            break;
        }
    }
    let live_after_promote = rig.live();
    rig.batch_adopted(batch); // the destination's acknowledgement, sent before the promote reached it
    // ★ CORRECTED by D10: the discard that D2 would send is the discard of the acknowledged copy.
    let discard = flow_inbound(&discard_copy(batch, DEST_ADOPT));
    let discarded = rig.drain_dest().contains(&discard);
    assert_eq!(
        (promoted, live_after_promote, discarded),
        (true, 1, false),
        "(the self-promote went to the destination, live sagas after it, a discard after the late acknowledgement)"
    );
    let _ = rig.drain_source();
    dest_promote_applied(&mut rig, batch);
    let behind_the_proof = (
        rig.saga_state(batch),
        rig.drain_source().contains(&retire_of(batch, realm_fence)),
    );
    rig.drop_applied_of(batch, TRANSIENT_COMPLETE_STEP);
    assert_eq!(
        (behind_the_proof, rig.live()),
        ((await_complete(realm_fence), true), 0),
        "((the state behind the promote's proof, the retire went), live sagas behind the source's word)"
    );
}

/// ★ D10: the id of the copy that System 8 adopts after its restart (the first id of another life).
const DEST_ADOPT_AGAIN: u64 = 0x7777_0000_0000_0001;

/// ★ D10: a crate's loose hand-over from System 7 (SOURCE) to System 8 (DEST, its realm fence 4) that waits for its
/// promote's proof: System 8 acknowledged its copy ([`DEST_ADOPT`]), System 7 released its own, and the promote went
/// to System 8. Returns the hand-over's id and the realm fence, with the peers' queues drained.
fn loose_saga_awaiting_its_promote(rig: &mut Rig) -> (TransferId, Fence) {
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle(); // the saga starts (AwaitAdopt)
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    rig.batch_adopted(batch);
    rig.drop_applied_of(batch, TRANSIENT_RELEASE_STEP);
    assert_eq!(
        (rig.saga_state(batch), rig.drain_dest()),
        (
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence: realm_fence,
            },
            vec![flow_inbound(&promote_copy(batch, realm_fence, DEST_ADOPT))]
        ),
        "the saga waits for its promote's proof"
    );
    let _ = rig.drain_source();
    (batch, realm_fence)
}

/// ★ D10: settles of the orchestrator until `flow` reaches the DEST (at most 64); whether it came. The re-drive of a
/// saga's step waits for its deadline.
fn settle_until_dest_gets(rig: &mut Rig, flow: &InterShardFlow) -> bool {
    let wanted = flow_inbound(flow);
    for _ in 0..64 {
        rig.settle();
        if rig.drain_dest().contains(&wanted) {
            return true;
        }
    }
    false
}

/// ★ D10: the retire of the source's copy that a loose saga sends when its promote is proven.
fn retire_of(batch: TransferId, realm_fence: Fence) -> Inbound {
    flow_inbound(&InterShardFlow::ReleaseComplete(TransientHandoff {
        transfer: batch,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: realm_fence,
    }))
}

/// The state that a loose saga takes when its promote is proven.
fn await_complete(realm_fence: Fence) -> SagaState {
    SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitComplete,
        new_fence: realm_fence,
    }
}

/// ★ G-EXIT-1, THE ORCHESTRATOR'S PART (D10's promote exit, case 1; ruling PH48; the step 1 plan's §3.62 items 4, 6.4
/// and 12; written before the run). The orchestrator dies after it sent the promote of a crate's copy to System 8, and
/// it comes back from its store: the saga reads `AwaitPromote` with no adopt id (the id lived in RAM). Required, all
/// exact:
/// 1. The rebuilt saga holds no id, and its promote (the re-drive) is the query: it names the id 0.
/// 2. System 8's proof of the query, "promoted" (its copy is held, so the hand-over ended there), moves the saga to
///    `AwaitComplete`, and the retire goes to System 7.
///
/// Predicted with the arms and today's rules: PASS (today each proof of the destination moves the saga on). A gate that
/// the rules must keep.
#[test]
fn g_exit_1_a_rebuilt_saga_queries_its_destination_and_takes_its_proof() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    rig.rebuild();
    let queried = settle_until_dest_gets(&mut rig, &promote_copy(batch, realm_fence, 0));
    let adopt = rig.adopt_of(batch);
    dest_proves(&mut rig, batch, 0, CopyOutcome::Promoted);
    assert_eq!(
        (
            queried,
            adopt,
            rig.saga_state(batch),
            rig.drain_source().contains(&retire_of(batch, realm_fence))
        ),
        (true, None, await_complete(realm_fence), true),
        "(the query went, the rebuilt saga's id, its state after the proof, the retire went)"
    );
}

/// ★ G-EXIT-3, THE ORCHESTRATOR'S PART (D10's promote exit, case 3, and D5's re-solicit; rulings PH48 and PH47; the step
/// 1 plan's §3.62 items 6.4, 7 and 12; written before the run). System 8 restarted after its adopt, so its proof of the
/// crate's promote says "no copy". Required, all exact:
/// 1. The saga stays in `AwaitPromote`, and the re-solicit goes to System 7 with the hand-over's id, its step 18, the
///    thing's key, the destination node, its realm and the realm's fence, as the grant named them.
/// 2. System 8 adopts the batch that System 7 ships again (a new id a2): its acknowledgement sets the saga's id, and
///    the next promote names a2.
/// 3. The proof (a2, "promoted") moves the saga to `AwaitComplete`, and the retire goes to System 7.
///
/// Item 4 (the same proof in `PromoteAlone`) is the next test. Predicted with the arms and today's rules: FAILS at item
/// 1 (the proof of "no copy" moves the saga to `AwaitComplete`, and no re-solicit goes).
#[test]
fn g_exit_3_a_proof_of_no_copy_brings_the_re_solicit_and_the_new_copy_is_promoted() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    dest_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::NoCopy);
    let re_solicit = flow_inbound(&InterShardFlow::TransientReSolicit(
        vd_wire::intershard::TransientReSolicit {
            transfer: batch,
            step_id: RE_SOLICIT_STEP,
            subject: subject(),
            dest: DEST,
            to_realm: TO_REALM,
            dst_realm_fence: realm_fence,
        },
    ));
    assert_eq!(
        (rig.saga_state(batch), rig.drain_source()),
        (
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence: realm_fence,
            },
            vec![re_solicit]
        ),
        "the saga waits, and the re-solicit goes to the source"
    );
    rig.copy_adopted_by(true, batch, DEST_ADOPT_AGAIN);
    let adopt = rig.adopt_of(batch);
    let promoted_again = settle_until_dest_gets(
        &mut rig,
        &promote_copy(batch, realm_fence, DEST_ADOPT_AGAIN),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT_AGAIN, CopyOutcome::Promoted);
    assert_eq!(
        (
            adopt,
            promoted_again,
            rig.saga_state(batch),
            rig.drain_source().contains(&retire_of(batch, realm_fence))
        ),
        (
            Some(DEST_ADOPT_AGAIN),
            true,
            await_complete(realm_fence),
            true
        ),
        "(the saga's id, the promote of the new copy went, the state after its proof, the retire went)"
    );
}

/// ★ G-EXIT-3, ITEM 4 (D10's promote exit in `PromoteAlone`; ruling PH48; the step 1 plan's §3.62 items 6.4 and 12;
/// written before the run). System 7 dies after it released the crate, so the saga promotes System 8's copy by itself
/// (`PromoteAlone`); System 8 restarted after its adopt, so its proof says "no copy".
///
/// ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1 (lllllllllllll)): the orchestrator does
/// not hear System 7, and a computer behind a broken cable reads the same as a dead one, so System 7 can hold the only
/// crate. (Before, the saga ended here with one counted loss, `transient_promote_alone_lost`, and behind the heal System
/// 7's crate stood still for good.) Required, all exact:
/// 1. System 7 is told to keep the crate, the saga waits for its word, and nothing is counted as lost.
/// 2. System 7's word ends the saga, and still nothing is counted as lost.
/// 3. The twin: another node holds System 7's realm now, so the first computer can hold no crate any more. The saga ends,
///    and one loss is counted.
///
/// Predicted on the text before the rule: FAILS at 1 (the saga is gone, with one counted loss).
#[test]
fn g_exit_3_in_promote_alone_a_proof_of_no_copy_leaves_the_crate_at_its_source() {
    let kept = |batch| vd_wire::intershard::CrossingAborted {
        subject: subject(),
        transfer: batch,
    };
    let (mut rig, batch, realm_fence) = promoted_alone();
    let _ = rig.drain_source();
    dest_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::NoCopy);
    let keep = flow_inbound(&InterShardFlow::CrossingAborted(kept(batch)));
    let waits = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::KeepAtSource,
        new_fence: realm_fence,
    };
    assert_eq!(
        (
            rig.saga_state(batch),
            rig.drain_source().contains(&keep),
            rig.count(SagaRuntimeRes::batch_lost_source_crash)
        ),
        (waits, true, 0),
        "(the state behind the proof, the keep went to the source, the losses counted)"
    );
    no_copy::send(
        &mut rig,
        false,
        &InterShardFlow::CrossingAbortedAck(kept(batch)),
    );
    rig.settle();
    assert_eq!(
        (
            rig.live(),
            rig.count(SagaRuntimeRes::batch_lost_source_crash)
        ),
        (0, 0),
        "(live sagas behind the source's word, the losses counted)"
    );

    let (mut twin, batch, _) = promoted_alone();
    dest_proves(&mut twin, batch, DEST_ADOPT, CopyOutcome::NoCopy);
    twin.grant_key(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(9),
    );
    for _ in 0..64 {
        twin.settle();
    }
    assert_eq!(
        (
            twin.live(),
            twin.count(SagaRuntimeRes::batch_lost_source_crash)
        ),
        (0, 1),
        "(live sagas where another node holds the realm that the crate left, the losses counted)"
    );
}

/// A crate's hand-over whose source fell silent behind the adopt, driven to the promote of the destination alone: the rig,
/// the hand-over's id and the fence of the destination's realm.
fn promoted_alone() -> (Rig, TransferId, Fence) {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    let alone = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::PromoteAlone,
        new_fence: realm_fence,
    };
    let mut reached = false;
    for _ in 0..64 {
        let now = rig.orch.world_mut().resource::<ClockSample>().universe_tick;
        rig.orch
            .world_mut()
            .resource_mut::<SagaRuntimeRes>()
            .liveness
            .record_unreachable(SOURCE, now);
        rig.settle();
        if rig.saga_state(batch) == alone {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "the fixture: the saga promotes the destination alone"
    );
    (rig, batch, realm_fence)
}

/// ★ G-END-AGAIN, THE ORCHESTRATOR'S PART (limit (d) of 2c's rules and its cure, E-3 again; the track's decision under
/// PH30; the step 1 plan's §3.63; ★ ADDED, written before its run). A crate's hand-over moves no thing (the crate came
/// to rest between its request and its grant), so System 8 keeps the batch with no item. Its promote ends the keep,
/// and the orchestrator dies before the proof "ended" comes; it comes back from its store with no id. Required, all
/// exact:
/// 1. The rebuilt saga's promote is the query (the id 0). System 8's proof of the query says "no copy": the saga stays
///    in `AwaitPromote`, and the re-solicit goes to System 7.
/// 2. System 8 keeps the batch that System 7 ships again (E-3 again: a new id a2). Its acknowledgement sets the saga's
///    id, and the next promote names a2.
/// 3. The proof (a2, "ended") moves the saga to `AwaitComplete`, and the retire goes to System 7.
///
/// Predicted: PASS (the orchestrator's rules of 2c; the cure acts at System 8, in vd-sim's G-END-AGAIN).
#[test]
fn g_end_again_a_rebuilt_saga_whose_keep_ended_unseen_re_solicits_and_ends_by_the_new_id() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    rig.rebuild();
    let queried = settle_until_dest_gets(&mut rig, &promote_copy(batch, realm_fence, 0));
    let _ = rig.drain_source();
    dest_proves(&mut rig, batch, 0, CopyOutcome::NoCopy);
    let re_solicit = flow_inbound(&InterShardFlow::TransientReSolicit(
        vd_wire::intershard::TransientReSolicit {
            transfer: batch,
            step_id: RE_SOLICIT_STEP,
            subject: subject(),
            dest: DEST,
            to_realm: TO_REALM,
            dst_realm_fence: realm_fence,
        },
    ));
    let after_query = (queried, rig.saga_state(batch), rig.drain_source());
    rig.copy_adopted_by(true, batch, DEST_ADOPT_AGAIN);
    let adopt = rig.adopt_of(batch);
    let promoted_again = settle_until_dest_gets(
        &mut rig,
        &promote_copy(batch, realm_fence, DEST_ADOPT_AGAIN),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT_AGAIN, CopyOutcome::Ended);
    assert_eq!(
        (
            after_query,
            adopt,
            promoted_again,
            rig.saga_state(batch),
            rig.drain_source().contains(&retire_of(batch, realm_fence))
        ),
        (
            (
                true,
                SagaState::BatchHandoff {
                    phase: BatchHandoffPhase::AwaitPromote,
                    new_fence: realm_fence,
                },
                vec![re_solicit]
            ),
            Some(DEST_ADOPT_AGAIN),
            true,
            await_complete(realm_fence),
            true
        ),
        "(after the query's proof, the saga's id, the promote of a2 went, the state after its proof, the retire went)"
    );
}

/// ★ G-EXIT-4 (the request proves the promote; ruling PH48; the step 1 plan's §3.62 items 5 and 12; written before the
/// run). System 8 promoted the crate, and its proof was lost; the crate flies on and asks to cross back to System 7.
/// Its request comes from System 8's node, for the saga's thing, from the saga's destination realm, with the saga's
/// id as its stay. Required, all exact:
/// 1. Four other requests change no saga: one from System 7's node, one for another thing, one with another stay and
///    one from another realm (each toward a realm with no head, so none starts a hand-over).
/// 2. The true request moves the saga to `AwaitComplete`, and the retire goes to System 7. ★ RESTATED (F8-16c; ruling PH83;
///    the step 1 plan's §3.125, rule B-9): the new hand-over gets no grant yet, because System 7 can still hold the crate's
///    old copy (it got the grant in the same tick, so the crate could meet its old copy there).
/// 3. ★ Behind System 7's word the old hand-over is over, and the crate's next request gets its grant.
///
/// Predicted with the arms and today's rules: FAILS at item 2 (the saga stays in `AwaitPromote`).
#[test]
fn g_exit_4_the_destinations_request_for_the_thing_proves_the_promote() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    let back = TransientCrossingRequest {
        subject: subject(),
        from_realm: TO_REALM,
        to_realm: FROM_REALM,
        src_realm_fence: realm_fence,
        to_parent: None,
        stay: batch,
    };
    let another_thing = DirectoryKey::Entity(EntityId::pack(EntityKind::Debris, 1, 7, 4));
    let nowhere = TransientCrossingRequest {
        to_realm: RealmId::System(98),
        ..back
    };
    let controls = [
        (false, nowhere),
        (
            true,
            TransientCrossingRequest {
                subject: another_thing,
                ..nowhere
            },
        ),
        (
            true,
            TransientCrossingRequest {
                stay: TransferId(0x5151),
                ..nowhere
            },
        ),
        (
            true,
            TransientCrossingRequest {
                from_realm: RealmId::System(9),
                ..nowhere
            },
        ),
    ];
    let mut states = Vec::new();
    for (from_dest, req) in controls {
        rig.transient_crossing_request_by(from_dest, req);
        states.push(rig.saga_state(batch));
    }
    let waits = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitPromote,
        new_fence: realm_fence,
    };
    assert_eq!(
        (states, rig.drain_source(), rig.drain_dest()),
        (vec![waits; 4], vec![], vec![]),
        "the other requests change no saga and send nothing"
    );
    let back_fence = Fence(6);
    rig.grant_key(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(SOURCE),
        back_fence,
    );
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.transient_crossing_request_by(true, back);
    let grant = grant_wire(TransientCrossingGrant {
        subject: subject(),
        dest: SOURCE,
        to_realm: FROM_REALM,
        dst_realm_fence: back_fence,
        batch: transient_batch_id(subject(), TO_REALM, realm_fence, batch),
        to_parent: None,
    });
    assert_eq!(
        (
            rig.saga_state(batch),
            rig.drain_source().contains(&retire_of(batch, realm_fence)),
            rig.drain_dest().contains(&grant),
            rig.count(SagaRuntimeRes::transient_request_waits)
        ),
        (await_complete(realm_fence), true, false, 1),
        "(the saga's state, the retire went, the new hand-over's grant went, the requests that wait)"
    );
    rig.drop_applied_of(batch, TRANSIENT_COMPLETE_STEP);
    rig.transient_crossing_request_by(true, back);
    assert_eq!(
        (rig.drain_dest().contains(&grant), rig.live()),
        (true, 1),
        "(behind the source's word: the new hand-over's grant went, the live hand-overs)"
    );
}

/// ★ G-LATE-11 (the saga follows the newest id; ruling PH48; the step 1 plan's §3.60 item 4 and §3.62 item 6; written
/// before the run). The saga holds a1 ([`DEST_ADOPT`]) and sent its promote. System 8 then acknowledges a2 (its restart
/// adopted the batch again) and proves a1 with "no copy". Required, all exact:
/// 1. The saga stays in `AwaitPromote` with the id a2, no re-solicit goes (the proof is not of the saga's own id), and
///    its next promote (the re-drive) names a2.
/// 2. The proof (a2, "promoted") moves it to `AwaitComplete`, and the retire goes to System 7.
///
/// Predicted with the arms and today's rules: FAILS at item 1 (the proof of a1 moves the saga on).
#[test]
fn g_late_11_the_saga_follows_the_newest_id_of_its_destination() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    rig.copy_adopted_by(true, batch, DEST_ADOPT_AGAIN);
    dest_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::NoCopy);
    assert_eq!(
        (
            rig.saga_state(batch),
            rig.adopt_of(batch),
            rig.drain_source()
        ),
        (
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence: realm_fence,
            },
            Some(DEST_ADOPT_AGAIN),
            vec![]
        ),
        "the saga waits with the newest id, and no re-solicit goes"
    );
    let promoted_again = settle_until_dest_gets(
        &mut rig,
        &promote_copy(batch, realm_fence, DEST_ADOPT_AGAIN),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT_AGAIN, CopyOutcome::Promoted);
    assert_eq!(
        (
            promoted_again,
            rig.saga_state(batch),
            rig.drain_source().contains(&retire_of(batch, realm_fence))
        ),
        (true, await_complete(realm_fence), true),
        "(the promote of a2 went, the state after its proof, the retire went)"
    );
}

/// ★ G-WRONG-NODE (the sender's check; ruling PH48; the step 1 plan's §3.60 items 2a.5 and 4 and §3.62 item 6.2;
/// written before the run). A crate's saga waits in `AwaitAdopt` for System 8 (DEST). An acknowledgement of a copy of
/// its batch comes from System 7's node (SOURCE), which is not the saga's destination. Required, all exact: the saga
/// stays in `AwaitAdopt` with no id, System 7's node gets only the discard of that copy (no release), and System 8
/// gets nothing.
///
/// Predicted with the arms and today's rules: FAILS (the saga takes the acknowledgement and sends the release).
#[test]
fn g_wrong_node_an_acknowledgement_from_another_node_gets_its_discard_and_moves_no_saga() {
    let mut rig = Rig::new();
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle(); // the saga starts (AwaitAdopt)
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    let _ = (rig.drain_source(), rig.drain_dest());
    rig.copy_adopted_by(false, batch, DEST_ADOPT_AGAIN);
    assert_eq!(
        (
            rig.saga_state(batch),
            rig.adopt_of(batch),
            rig.drain_source(),
            rig.drain_dest()
        ),
        (
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitAdopt,
                new_fence: realm_fence,
            },
            None,
            vec![flow_inbound(&discard_copy(batch, DEST_ADOPT_AGAIN))],
            vec![]
        ),
        "(the saga's state, its id, to System 7's node, to System 8's node)"
    );
}

/// ★ D10: the SOURCE's proof of a promote of (`batch`, `adopt`) with `outcome` — a proof from a node that is not the
/// saga's destination. Example: System 7's node sends a proof that only System 8 may send.
fn source_proves(rig: &mut Rig, batch: TransferId, adopt: u64, outcome: CopyOutcome) {
    rig.source
        .send(
            ORCH,
            MsgClass::Saga,
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::PromoteProof {
                    transfer_id: batch,
                    step_id: TRANSIENT_DROP_STEP,
                    adopt,
                    outcome,
                }))
                .expect("encode"),
            ),
        )
        .expect("sent");
    rig.settle();
}

/// ★ THE OTHER PROOFS (D10's proof rules; ruling PH48; the step 1 plan's §3.62 item 6.4; ★ ADDED with 2c's rules,
/// written before its run). A crate's saga waits for System 8's proof of its promote (its id [`DEST_ADOPT`]).
/// Required, all exact, in order:
/// 1. "promoted" from System 7's node (not the destination): the saga stays in `AwaitPromote`; one other proof.
/// 2. "no copy" from System 8 for an older id: the saga stays; two other proofs; no re-solicit goes to System 7.
/// 3. "promoted" from System 8 for its own id: the saga moves to `AwaitComplete`, and the retire goes to System 7;
///    still two other proofs.
/// 4. The same proof again (a promote sent again before the first proof came): the saga stays in `AwaitComplete`;
///    three other proofs.
///
/// Predicted: PASS.
#[test]
fn the_other_proofs_move_no_saga_and_are_counted() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    let waiting = SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitPromote,
        new_fence: realm_fence,
    };
    source_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::Promoted);
    let after_1 = (
        rig.saga_state(batch),
        rig.count(|r| r.transient_other_proofs),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT ^ 0xFF, CopyOutcome::NoCopy);
    let after_2 = (
        rig.saga_state(batch),
        rig.count(|r| r.transient_other_proofs),
        rig.drain_source(),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::Promoted);
    let after_3 = (
        rig.saga_state(batch),
        rig.count(|r| r.transient_other_proofs),
        rig.drain_source().contains(&retire_of(batch, realm_fence)),
    );
    dest_proves(&mut rig, batch, DEST_ADOPT, CopyOutcome::Promoted);
    let after_4 = (
        rig.saga_state(batch),
        rig.count(|r| r.transient_other_proofs),
    );
    assert_eq!(
        (after_1, after_2, after_3, after_4),
        (
            (waiting, 1),
            (waiting, 2, vec![]),
            (await_complete(realm_fence), 2, true),
            (await_complete(realm_fence), 3),
        ),
        "(after the source's proof, after an older id's no copy, after the destination's proof, after it again)"
    );
}

// ── ★ THE LATE DURABLE REQUEST (slice 2's part 2d; the step 1 plan's §3.68 item 5, G-LATE-REQUEST) ─────────────────────
//
// A crossing request carries the fence at which its source holds the thing. Each commit raises that fence at the
// directory. So a request at a fence older than the thing's head is a copy of a request of a crossing that ended.

/// What G-LATE-REQUEST reads after one request: (live sagas, the occupant's and the exterior crossings started, the late
/// requests counted, the messages sent to the source, the destination and the gateway).
type RequestReading = (usize, u64, u64, usize);

/// The [`RequestReading`] of `rig` now.
fn request_reading(rig: &mut Rig) -> RequestReading {
    let sent = rig.drain_source().len() + rig.drain_dest().len() + rig.drain_gateway().len();
    (
        rig.live(),
        rig.count(SagaRuntimeRes::crossings_started)
            + rig.count(SagaRuntimeRes::exterior_crossings_started),
        rig.count(SagaRuntimeRes::crossing_request_late),
        sent,
    )
}

/// G-LATE-REQUEST's rig: the destination realm's head, the player's session head, and the subject `key` first at fence 1 on
/// the source and then at `fence` on `holder` (its crossing ended). Its earlier messages are read off.
fn rig_after_a_crossing(key: DirectoryKey, holder: NodeId, fence: Fence) -> Rig {
    let mut rig = Rig::new();
    rig.grant_key(key, AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    rig.grant_key(key, AuthorityRef::Shard(holder), fence);
    let _ = request_reading(&mut rig);
    rig
}

/// ★ G-LATE-REQUEST (ruling PH49; the step 1 plan's §3.68 items 5 and 10; written before its run). A late copy of a
/// crossing's request, at fence 1, comes to the orchestrator after that crossing ended:
/// - (a) a player's, and the player is in the destination realm now (its head at fence 2 on the destination);
/// - (b) a player's, and the player came back (its head at fence 3 on the source);
/// - (c) a hull's, from the shard that holds the hull again (its head at fence 3 on the source).
///
/// Required, all exact: no saga starts, the request is counted once as late, and nothing is sent. Then in (b) and (c)
/// the holder's own request, at the head's fence 3, starts one saga.
///
/// ★ CORRECTED after a review of 2d (the step 1 plan's §3.70 item 8; written before its run): in (c) exactly one message
/// goes out, the hull's head (the source at fence 3) to the source that sent the request. A parent that holds its hull at
/// an older fence gets the true one with it; without it each of its requests is late, and the hull cannot leave. In (a)
/// and (b), a player's, still nothing is sent: a head never changes the fence of a player that its shard holds.
///
/// Example: a player goes from System 7 into the galaxy and comes back. A late copy of the first request comes. The
/// orchestrator must not send the player into the galaxy again: the galaxy still holds the first crossing's rows, so it
/// would acknowledge the crossing and place nothing, and no shard would hold the player.
///
/// Predicted on today's code: FAILS in each case (a saga starts with the old id).
#[test]
fn g_late_request_a_request_older_than_its_subject_s_head_starts_nothing() {
    let late = (0, 0, 1, 0);
    let mut in_the_destination = rig_after_a_crossing(subject(), DEST, Fence(2));
    in_the_destination.crossing_request(crossing_req(Fence(1)));
    in_the_destination.settle();
    let mut came_back = rig_after_a_crossing(subject(), SOURCE, Fence(3));
    came_back.crossing_request(crossing_req(Fence(1)));
    came_back.settle();
    let mut hull_came_back = rig_after_a_crossing(hull_key(), SOURCE, Fence(3));
    hull_came_back.exterior_request(exterior_req(Fence(1)), false);
    hull_came_back.settle();
    let answered = decoded(&hull_came_back.drain_source());
    assert_eq!(
        [
            ("a", request_reading(&mut in_the_destination)),
            ("b", request_reading(&mut came_back)),
            ("c", request_reading(&mut hull_came_back)),
        ],
        [("a", late), ("b", late), ("c", late)],
        "a late request starts no saga and is counted; nothing is sent but the hull's head, read before this"
    );
    let the_head = hull_came_back
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(hull_key());
    assert_eq!(
        the_head.map(|record| (record.authority, record.fence)),
        Some((AuthorityRef::Shard(SOURCE), Fence(3))),
        "the fixture: the directory names the source at fence 3"
    );
    assert_eq!(
        answered,
        vec![head_flow(hull_key(), the_head)],
        "the holder of a hull gets the hull's head with the refusal"
    );
    came_back.crossing_request(crossing_req(Fence(3)));
    came_back.settle();
    hull_came_back.exterior_request(exterior_req(Fence(3)), false);
    hull_came_back.settle();
    assert_eq!(
        [&mut came_back, &mut hull_came_back].map(|rig| (
            rig.live(),
            rig.count(SagaRuntimeRes::crossings_started)
                + rig.count(SagaRuntimeRes::exterior_crossings_started),
            rig.count(SagaRuntimeRes::crossing_request_late),
        )),
        [(1, 1, 1); 2],
        "the holder's own request starts its crossing"
    );
}

// ── ★ THE GO-TOKENS' BOUND (slice 2's part 2e, D4; rulings PH46 and PH48; the step 1 plan's §3.71) ────────────────────
//
// A go-token is the orchestrator's stored word that a loose hand-over may go. It stands while its hand-over is live, and
// it leaves with it. Each prediction below was written before its run.

/// Every event of the saga, in the order of [`SagaEvent`]. A new event joins this list, so the table of
/// `g_token_end_a_go_token_leaves_with_its_hand_over_at_each_end` reads it.
fn every_saga_event() -> Vec<SagaEvent> {
    vec![
        SagaEvent::ProvisionReady,
        SagaEvent::ProvisionFailed,
        SagaEvent::Prepared(PrepareResult::Ready),
        SagaEvent::CutConfirmed { marker_seq: 1 },
        SagaEvent::SourceFrozen { drained_seq: 1 },
        SagaEvent::SourceFlushed { drained_seq: 1 },
        SagaEvent::CasWon {
            new_fence: Fence(9),
        },
        SagaEvent::CasLost { current: Fence(9) },
        SagaEvent::RouteSwapped,
        SagaEvent::DemoteAcked,
        SagaEvent::PromoteAcked,
        SagaEvent::DestDelivered,
        SagaEvent::Released,
        SagaEvent::SourceThawed,
        SagaEvent::DestAborted,
        SagaEvent::BatchAdopted,
        SagaEvent::SourceDropApplied,
        SagaEvent::DestDropApplied,
        SagaEvent::SourceRetired,
        SagaEvent::SourceUnreachable,
        SagaEvent::SourceUnreachablePreAdopt,
        SagaEvent::DestUnreachable,
        SagaEvent::Timeout,
        SagaEvent::Cancel,
        SagaEvent::ReHomeTo { target: DEST },
        SagaEvent::DestHoldsNoCopy,
        // ★ F8-10 (ruling PH79; the step 1 plan's §3.109): the destination's refusal and the source's keep.
        SagaEvent::DestRefused,
        SagaEvent::SourceKept,
        // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): a silent source.
        SagaEvent::SourceSilent,
        // ★ F8-16c (§3.125, rule B-11): a thing that is not lost.
        SagaEvent::NotLost,
    ]
}

/// How many deletes of `key` the runtime staged for the tick's one write.
fn staged_deletes(runtime: &SagaRuntimeRes, key: &StoreKey) -> usize {
    let key = key.bytes();
    runtime
        .pending_writes
        .iter()
        .filter(|(k, v)| (*k == key) & v.is_none())
        .count()
}

/// What an orchestrator holds of its sagas after a step: the live sagas, the go-tokens that stand, the tokens that its
/// live loose hand-overs must have, and the staged deletes of XFER's saga record and of its token record.
type TokenReading = (
    usize,
    Vec<(BatchId, Fence)>,
    Vec<(BatchId, Fence)>,
    usize,
    usize,
);

fn token_reading(runtime: &SagaRuntimeRes) -> TokenReading {
    (
        runtime.live(),
        runtime.batch_goes(),
        runtime.decided_batches(),
        staged_deletes(runtime, &StoreKey::Saga(XFER)),
        staged_deletes(runtime, &StoreKey::BatchGo(BatchId(XFER))),
    )
}

/// ★ G-TOKEN-END (D4): a go-token leaves with its hand-over, at each end of it. The table gives each of the six phases
/// of a loose hand-over every event of the saga. Required at each pair, exact: an end removes the saga and its token and
/// stages one delete of each record; no other pair removes or deletes either. The ends are the ten below and no
/// other (★ EXTENDED by F8-10, ruling PH79, the step 1 plan's §3.109, written before its run: the phase `KeepAtSource`
/// and the events `DestRefused` and `SourceKept` join the table, with the keep's two ends; PREDICTED: PASSES. ★ RESTATED
/// by F8-16c, ruling PH83, §3.125, rule B-9: the promote alone has no end of its own any more but its destination's death,
/// because its source can hold a copy; they were twelve). And the end of a player's hand-over, which has no token, stages
/// the saga's delete and no token's.
///
/// Example: the galaxy proves that it promoted a crate out of System 7, and System 7 retired its copy. The orchestrator
/// then holds no saga and no token of that crossing.
///
/// Predicted on today's code: FAILS at the first end (`AwaitAdopt`, the source dead before the adopt): the token stays.
#[test]
fn g_token_end_a_go_token_leaves_with_its_hand_over_at_each_end() {
    use BatchHandoffPhase as P;
    use SagaEvent as E;
    let new_fence = Fence(9);
    let token = (BatchId(XFER), new_fence);
    let ends = [
        (P::AwaitAdopt, E::SourceUnreachablePreAdopt),
        (P::AwaitAdopt, E::DestUnreachable),
        (P::AwaitRelease, E::DestUnreachable),
        (P::AwaitPromote, E::DestUnreachable),
        (P::AwaitComplete, E::SourceRetired),
        (P::AwaitComplete, E::SourceUnreachable),
        (P::AwaitComplete, E::DestUnreachable),
        (P::PromoteAlone, E::DestUnreachable),
        // ★ F8-10: the keep ends at the source's acknowledgement, or with the counted loss of a dead source.
        (P::KeepAtSource, E::SourceKept),
        (P::KeepAtSource, E::SourceUnreachablePreAdopt),
    ];
    let mut seen = 0;
    for phase in [
        P::AwaitAdopt,
        P::AwaitRelease,
        P::AwaitPromote,
        P::AwaitComplete,
        P::PromoteAlone,
        P::KeepAtSource,
    ] {
        for event in every_saga_event() {
            // The go-decision by the shipped start, then the phase under test.
            let (mut runtime, mut dir) = saga_book();
            let mut outbox = OutboundBox::default();
            runtime.loose_starts.insert(
                XFER,
                PendingStart {
                    ctx: transient_ctx(new_fence),
                    gateway: GATEWAY,
                },
            );
            process_loose_starts(
                &mut runtime,
                &mut dir,
                &mut outbox,
                EpochId(1),
                UniverseTick(100),
            );
            runtime
                .sagas
                .get_mut(&XFER)
                .expect("the saga started")
                .state = SagaState::BatchHandoff { phase, new_fence };
            runtime.pending_writes.clear();
            deliver(
                &mut runtime,
                &mut dir,
                &mut outbox,
                EpochId(1),
                UniverseTick(101),
                XFER,
                event,
            );
            let expected = if ends.contains(&(phase, event)) {
                seen += 1;
                (0, vec![], vec![], 1, 1)
            } else {
                (1, vec![token], vec![token], 0, 0)
            };
            assert_eq!(
                (phase, event, token_reading(&runtime)),
                (phase, event, expected),
                "(the phase, the event, (live sagas, tokens, tokens due, the saga's delete, the token's delete))"
            );
        }
    }
    assert_eq!(seen, ends.len(), "the table met each of the ten ends once");

    // A player's hand-over has no token, live or ended.
    let (mut runtime, mut dir) = saga_book();
    let mut outbox = OutboundBox::default();
    inject_saga(
        &mut runtime,
        SagaState::Releasing {
            new_fence: Fence(2),
        },
        UniverseTick(100),
    );
    let live = token_reading(&runtime);
    deliver(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(101),
        XFER,
        SagaEvent::Released,
    );
    assert_eq!(
        (live, token_reading(&runtime)),
        ((1, vec![], vec![], 0, 0), (0, vec![], vec![], 1, 0)),
        "(a player's live hand-over, its end)"
    );
}

/// What an orchestrator and its store hold of the loose hand-overs: the go-tokens that stand, the write counter, and the
/// store's saga and token records.
fn token_books(rig: &mut Rig) -> (Vec<(BatchId, Fence)>, u64, (usize, usize)) {
    let records = hand_over_records(&rig.store);
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    (runtime.batch_goes(), runtime.batch_go_writes(), records)
}

/// ★ G-TOKEN-RESTART (D4): a go-token stands in the store while its hand-over is live, through a kill of the
/// orchestrator, and its record leaves the store with the hand-over. Required, exact:
/// 1. In the middle of a crate's hand-over: one token, one write counted, one saga record and one token record.
/// 2. After a kill and a boot: the same.
/// 3. After the hand-over's last step: no token, one write counted in this life, no record.
/// 4. After a second kill, at rest: no token, no write counted in this life, no record.
///
/// Example: the orchestrator dies while a crate is between System 7 and System 8. It comes back with the crate's
/// hand-over and its token, ends it, and keeps nothing of it.
///
/// Predicted on today's code: FAILS at 3 (one token and one token record stay).
#[test]
fn g_token_restart_a_token_stands_in_the_store_until_its_hand_over_ends() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    let in_the_middle = token_books(&mut rig);
    rig.rebuild();
    let after_the_kill = token_books(&mut rig);
    rig.batch_adopted(batch); // System 8 acknowledges its copy again: the saga knows its id again
    dest_promote_applied(&mut rig, batch);
    rig.drop_applied_of(batch, TRANSIENT_COMPLETE_STEP);
    let ended = (rig.live(), token_books(&mut rig));
    rig.rebuild();
    let after_a_kill_at_rest = token_books(&mut rig);
    let middle = (vec![(BatchId(batch), realm_fence)], 1, (1, 1));
    assert_eq!(
        (in_the_middle, after_the_kill, ended, after_a_kill_at_rest),
        (
            middle.clone(),
            middle,
            (0, (vec![], 1, (0, 0))),
            (vec![], 0, (0, 0))
        ),
        "(in the middle, after a kill there, (live sagas, the books) at the end, after a kill at rest)"
    );
}

/// ★ G-TOKEN-OLD-STORE (D4): a store that an older program left holds the token of an ended hand-over. The boot loads
/// the live hand-over's token only, and the first tick's write removes the old record. Required, exact: at the boot one
/// token, one write counted, and the store's records as they were (one saga, two tokens); after one tick one record of
/// each.
///
/// Example: the orchestrator ran for a week on the older program, and its store holds a token for each crate that ever
/// crossed. After one boot of this program it holds the tokens of the crates in flight only.
///
/// Predicted on today's code: FAILS at the boot (two tokens, two writes counted).
#[test]
fn g_token_old_store_a_token_with_no_live_hand_over_leaves_at_the_boot() {
    let mut rig = Rig::new();
    let (batch, realm_fence) = loose_saga_awaiting_its_promote(&mut rig);
    let old = GoTokenSnapshot {
        batch: BatchId(TransferId(0x01D)),
        fence: Fence(3),
        source: SOURCE,
        dest: DEST,
    };
    rig.store
        .put(&StoreKey::BatchGo(old.batch).bytes(), &encode(&old));
    rig.store.commit();
    rig.rebuild();
    let at_the_boot = token_books(&mut rig);
    rig.settle();
    let after_a_tick = token_books(&mut rig);
    let live = vec![(BatchId(batch), realm_fence)];
    assert_eq!(
        (at_the_boot, after_a_tick),
        ((live.clone(), 1, (1, 2)), (live, 1, (1, 1))),
        "(at the boot, after one tick), each (the tokens, the writes counted, (saga records, token records))"
    );
}

// ── ★ G-SESSION-ENDED (F6-2; ruling PH56; the step 1 plan's §3.86 item 5) ───────────────────────────────────────────

/// One player's hand-over in `state`, last moved at tick 0, beside a directory that holds the player's record at `fence`
/// (owned by `owner`, locked by the hand-over where `locked`) and, where `session`, the head of the player's session.
fn one_hand_over(
    state: SagaState,
    record: Option<(NodeId, Fence, bool)>,
    session: bool,
) -> (SagaRuntimeRes, DirectoryCore) {
    let (mut runtime, mut dir) = saga_book();
    if let Some((owner, fence, locked)) = record {
        let _ = dir.grant(
            subject(),
            AuthorityRef::Shard(owner),
            fence,
            UniverseTick(0),
        );
        if locked {
            assert!(dir.lock_transfer(subject(), XFER), "the fixture: the lock");
        }
    }
    if session {
        session_head(&mut dir);
    }
    inject_saga(&mut runtime, state, UniverseTick(0));
    (runtime, dir)
}

/// The scan at `now`, then what it left: whether the hand-over is still open, the record's fence, the flows to the
/// source, the destination, the gateway and node 9, and the count of sessions ended.
type AfterScan = (bool, Option<Fence>, [Vec<InterShardFlow>; 4], u64);

fn scan_at(runtime: &mut SagaRuntimeRes, dir: &mut DirectoryCore, now: u64) -> AfterScan {
    let mut outbox = OutboundBox::default();
    scan_deadlines(runtime, dir, &mut outbox, EpochId(1), UniverseTick(now));
    (
        runtime.sagas.contains_key(&XFER),
        dir.head(subject()).map(|record| record.fence),
        [
            flows_to_node(&outbox, SOURCE),
            flows_to_node(&outbox, DEST),
            flows_to_node(&outbox, GATEWAY),
            flows_to_node(&outbox, NodeId(9)),
        ],
        runtime.sessions_ended(),
    )
}

/// ★ G-SESSION-ENDED (vd-node) a: A HAND-OVER WHOSE SESSION HAS A HEAD DOES NOT CHANGE: its deadline re-drives as before,
/// and the record stays. Example: a player waits in the promote toward the galaxy and stays connected; the promote goes
/// again to the galaxy's shard at the deadline.
#[test]
fn g_session_ended_a_a_session_with_a_head_re_drives_as_before() {
    let promoting = SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: None,
    };
    let (mut runtime, mut dir) = one_hand_over(promoting, Some((DEST, Fence(2), false)), true);
    let (open, record, [to_source, to_dest, to_gateway, to_nine], ended) =
        scan_at(&mut runtime, &mut dir, 8);
    assert_eq!(
        (
            open,
            record,
            to_source.len(),
            to_gateway.len(),
            to_nine.len(),
            ended
        ),
        (true, Some(Fence(2)), 0, 0, 0, 0),
        "the hand-over stays open, the record stays, nothing ends"
    );
    assert!(
        to_dest.contains(&InterShardFlow::Promote(PromoteCmd {
            transfer: XFER,
            subject: subject(),
            new_fence: Fence(2),
            step_id: PROMOTE_STEP,
            source: SOURCE,
        })),
        "the promote goes again: {to_dest:?}"
    );
}

/// ★ G-SESSION-ENDED (vd-node) b: AFTER THE COMMIT, A HAND-OVER WHOSE SESSION HAS NO HEAD IS DONE AT ITS DEADLINE: the
/// record goes at the commit's fence, and one head with no record goes to the source and one to the destination; nothing
/// goes to the gateway. Example: a player logs out while its hand-over waits in the promote toward the galaxy; the
/// record goes, System 7 removes its retained copy, and the galaxy removes its copy.
#[test]
fn g_session_ended_b_after_the_commit_the_hand_over_is_done_and_its_record_goes() {
    for state in [
        SagaState::Swapping {
            new_fence: Fence(2),
        },
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: true,
            dest_delivered: false,
            rehome_target: None,
        },
        SagaState::Releasing {
            new_fence: Fence(2),
        },
    ] {
        let (mut runtime, mut dir) = one_hand_over(state, Some((DEST, Fence(2), false)), false);
        assert_eq!(
            scan_at(&mut runtime, &mut dir, 8),
            (
                false,
                None,
                [
                    vec![head_flow(subject(), None)],
                    vec![head_flow(subject(), None)],
                    vec![],
                    vec![],
                ],
                1,
            ),
            "{state:?}"
        );
    }
}

/// ★ G-SESSION-ENDED (vd-node) c: A RE-HOMED HAND-OVER NAMES ITS RE-HOME'S TARGET TOO, and each shard gets one head: a
/// target that is the source gets one, a third shard gets its own. Example: the galaxy's shard died, a re-home brought
/// the player back to System 7, and then the player logged out; System 7 gets one head, the galaxy one.
#[test]
fn g_session_ended_c_a_re_homed_hand_over_names_its_target_once() {
    let none = head_flow(subject(), None);
    for (target, to_nine) in [(SOURCE, vec![]), (NodeId(9), vec![none.clone()])] {
        let state = SagaState::Promoting {
            new_fence: Fence(3),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: Some(target),
        };
        let (mut runtime, mut dir) = one_hand_over(state, Some((target, Fence(3), false)), false);
        assert_eq!(
            scan_at(&mut runtime, &mut dir, 8),
            (
                false,
                None,
                [vec![none.clone()], vec![none.clone()], vec![], to_nine],
                1,
            ),
            "the target {target:?}"
        );
    }
}

/// ★ G-SESSION-ENDED (vd-node) d: BEFORE THE COMMIT, A HAND-OVER WHOSE SESSION HAS NO HEAD ABORTS AT ITS DEADLINE: its
/// lock clears, the record goes at the source's fence, the heads go to the source and the destination, and no
/// compensator goes to the gateway. Example: a player logs out while its hand-over waits for the gateway's
/// preparation; the hand-over ends, and System 7 removes the departing body that the lock kept.
#[test]
fn g_session_ended_d_before_the_commit_the_hand_over_aborts_and_its_record_goes() {
    for state in [
        SagaState::AwaitProvision,
        SagaState::Preparing,
        SagaState::Cutting,
        SagaState::Freezing {
            marker_seq: 3,
            frozen_drained: None,
            flushed: true,
        },
        SagaState::Aborting {
            reason: AbortReason::PrepareTimeout,
            awaiting_thaw: false,
            awaiting_abort_ack: true,
        },
    ] {
        let (mut runtime, mut dir) = one_hand_over(state, Some((SOURCE, Fence(1), true)), false);
        assert!(
            scan_at(&mut runtime, &mut dir, 23).0,
            "{state:?}: before the deadline the hand-over waits"
        );
        assert_eq!(
            scan_at(&mut runtime, &mut dir, 24),
            (
                false,
                None,
                [
                    vec![head_flow(subject(), None)],
                    vec![head_flow(subject(), None)],
                    vec![],
                    vec![],
                ],
                1,
            ),
            "{state:?}"
        );
    }
}

/// ★ G-SESSION-ENDED (vd-node) e: WHERE THE RECORD MOVED ON, NOTHING GOES: a newer fence, or a lock by another hand-over,
/// makes the directory refuse the revoke; the hand-over still ends. Where no record is left (the body's own revoke took
/// it), the heads still go. Example: the player's record was taken by a newer hand-over toward System 8; the old
/// hand-over ends and leaves the record and every copy alone.
///
/// ★ CORRECTED by F7-1's part (d) (ruling PH60; the step 1 plan's §3.90 item 8; NOT PREDICTED before its run): the cell
/// of a newer fence is an overtaken hand-over (its promote acknowledged at fence 2, the head at fence 3), so it ends by
/// the overtaken end, the scan's last rule. The end is the same (nothing goes, the record stays), but it is counted as
/// an overtaken end, not as a session's end. ★ CORRECTED AGAIN by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4
/// (b)): where the session ended, the session's end stands, because the overtaken end is a release now and a release
/// needs the gateway's session. So the cell is a session's end again, as F6-2 wrote it.
#[test]
fn g_session_ended_e_a_record_that_moved_on_stays_and_a_gone_record_still_sends_the_heads() {
    let promoting = SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: true,
        dest_delivered: false,
        rehome_target: None,
    };
    let (mut runtime, mut dir) = one_hand_over(promoting, Some((DEST, Fence(3), false)), false);
    assert_eq!(
        (
            scan_at(&mut runtime, &mut dir, 8),
            runtime.hand_overs_overtaken()
        ),
        (
            (false, Some(Fence(3)), [vec![], vec![], vec![], vec![]], 1),
            0
        ),
        "a newer fence: the session's end"
    );
    let (mut runtime, mut dir) = one_hand_over(promoting, Some((DEST, Fence(2), false)), false);
    assert!(
        dir.lock_transfer(subject(), TransferId(0xBEE)),
        "the fixture: a newer lock"
    );
    assert_eq!(
        scan_at(&mut runtime, &mut dir, 8),
        (false, Some(Fence(2)), [vec![], vec![], vec![], vec![]], 1),
        "a lock by another hand-over"
    );
    let (mut runtime, mut dir) = one_hand_over(promoting, None, false);
    assert_eq!(
        scan_at(&mut runtime, &mut dir, 8),
        (
            false,
            None,
            [
                vec![head_flow(subject(), None)],
                vec![head_flow(subject(), None)],
                vec![],
                vec![],
            ],
            1,
        ),
        "no record is left"
    );
}

/// ★ G-SESSION-ENDED (vd-node) f: A HAND-OVER THAT NAMES NO SESSION, AND A STATE THAT IS NOT ASKED, NEVER END BY THIS RULE:
/// a hull's exterior walk re-drives its promote, a commit in flight re-drives its commit, and the standing re-home's
/// saga stays parked, although no head of any session stands. Example: a hull flies into the galaxy while no player is
/// aboard; its hand-over goes on at its deadline.
#[test]
fn g_session_ended_f_no_session_and_an_unasked_state_go_on() {
    let (mut runtime, mut dir) = saga_book();
    let _ = dir.grant(
        hull_key(),
        AuthorityRef::Shard(DEST),
        Fence(2),
        UniverseTick(0),
    );
    runtime.sagas.insert(
        XFER,
        LiveSaga {
            ctx: exterior_ctx(),
            state: SagaState::Promoting {
                new_fence: Fence(2),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            },
            gateway: GATEWAY,
            since: UniverseTick(0),
            flushed_pose: None,
            flushed_state: Vec::new(),
            dead_observed_since: None,
            adopt: None,
            opened: UniverseTick(0),
            no_copy: NoCopyRun::default(),
        },
    );
    let mut outbox = OutboundBox::default();
    scan_deadlines(
        &mut runtime,
        &mut dir,
        &mut outbox,
        EpochId(1),
        UniverseTick(8),
    );
    assert_eq!(
        (
            runtime.live(),
            dir.head(hull_key()).map(|r| r.fence),
            runtime.sessions_ended()
        ),
        (1, Some(Fence(2)), 0),
        "a hull's walk goes on"
    );
    for state in [
        SagaState::CommittingCas {
            marker_seq: 3,
            drained_seq: 4,
        },
        SagaState::ReHoming {
            target: SOURCE,
            prev_fence: Fence(1),
        },
    ] {
        let (mut runtime, mut dir) = one_hand_over(state, Some((SOURCE, Fence(1), true)), false);
        let (open, record, _, ended) = scan_at(&mut runtime, &mut dir, 24);
        // A commit in flight re-issues its commit, which may win; the standing re-home stays parked.
        assert_eq!(
            (open, record.is_some(), ended),
            (true, true, 0),
            "{state:?} goes on, and its record stays"
        );
    }
}

// ── ★ THE DIRECTORY'S WATER (F7-3; ruling PH65; the step 1 plan's §3.95) ─────────────────────────────────────────────
//
// A revoke removes the record of a key. Before F7-3 the next grant of that key took the asked fence, so a key that came
// back started again at fence 1, below the fences that rows and late messages of its earlier life still carry. The
// water is the largest fence that a revoke took: a first grant starts past it, so each fence of a key is used once.

/// The fence of the head of `key` at the orchestrator.
fn head_fence(rig: &mut Rig, key: DirectoryKey) -> Option<Fence> {
    rig.orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(key)
        .map(|record| record.fence)
}

/// ★ G-WATER-SEAM (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (a); written before its run). Through the
/// orchestrator's seam: System 7's key is granted to the source at fence 9 and revoked at 9. Then the destination asks
/// for it at fence 1, the source asks at fence 1 for a hull's key that has no record, System 7's key is revoked at its
/// fence, the orchestrator restarts from its store (kill-9), and the source asks for System 7's key at fence 1.
///
/// Required, all exact: the three heads read fence 10, 10 and 11, and the answer to each grant is its head.
///
/// Example: System 7's shard stops, and the realm manager revokes System 7's key at fence 9. System 7 starts again on
/// another machine and asks for its key at fence 1. It gets fence 10, so a late message of its earlier life at fence 9
/// reads as older.
///
/// Predicted on `48995629`: FAILS: the three heads read fence 1, 1 and 1.
#[test]
fn g_water_seam_a_key_that_comes_back_starts_past_every_fence_that_a_revoke_took() {
    let realm = DirectoryKey::Realm(FROM_REALM);
    let mut rig = Rig::new();
    rig.grant_key(realm, AuthorityRef::Shard(SOURCE), Fence(9));
    rig.revoke_key(realm, Fence(9));
    let _ = rig.drain_source();
    rig.grant_key(realm, AuthorityRef::Shard(DEST), Fence(1));
    let came_back = head_fence(&mut rig, realm);
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    let a_new_key = head_fence(&mut rig, hull_key());
    let answers = decoded(&rig.drain_source());
    let heads =
        [realm, hull_key()].map(|key| rig.orch.world_mut().resource::<DirectoryRes>().0.head(key));
    rig.revoke_key(realm, came_back.expect("the realm's key is granted"));
    rig.rebuild();
    rig.grant_key(realm, AuthorityRef::Shard(SOURCE), Fence(1));
    let after_a_restart = head_fence(&mut rig, realm);
    assert_eq!(
        (came_back, a_new_key, after_a_restart),
        (Some(Fence(10)), Some(Fence(10)), Some(Fence(11))),
        "[G-WATER-SEAM] a first grant starts past the water, also after a restart"
    );
    assert_eq!(
        answers,
        vec![head_flow(realm, heads[0]), head_flow(hull_key(), heads[1])],
        "[G-WATER-SEAM] the answer to each grant is its head, so the asking node reads its fence"
    );
}

/// ★ G-LATE-AFTER-REVOKE, (hhhh) (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (b); written before its run). The
/// source holds a hull's key at fence 9, the key is revoked at 9, and the source asks for it again at fence 1. Then a
/// late request of the key's earlier life comes, at fence 9, and then the source's own request at the head's fence.
///
/// Required, all exact: the late request starts no saga, is counted once as late, and the source gets the hull's head
/// (fence 10) and nothing else goes out; then the source's own request at fence 10 starts one saga.
///
/// Example: System 7 holds a hull at fence 9. Its shard stops, and the launcher's reaper revokes the hull's key.
/// System 7 comes back and takes the key again. A request that System 7's old process sent at fence 9 comes late. It
/// must not start a crossing of the hull with the id of a crossing of its earlier life.
///
/// Predicted on `48995629`: FAILS: the key is at fence 1 again, so the request at fence 9 is not late, and one saga
/// starts with an id of the earlier life (live 1, started 1, late 0).
#[test]
fn g_late_after_revoke_a_request_of_a_key_s_earlier_life_starts_nothing() {
    let mut rig = rig_after_a_crossing(hull_key(), SOURCE, Fence(9));
    rig.revoke_key(hull_key(), Fence(9));
    rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
    let _ = request_reading(&mut rig);
    rig.exterior_request(exterior_req(Fence(9)), false);
    rig.settle();
    let answered = decoded(&rig.drain_source());
    let (live, started, late, sent) = request_reading(&mut rig);
    assert_eq!(
        (live, started, late),
        (0, 0, 1),
        "[G-LATE-AFTER-REVOKE] a request of the key's earlier life starts nothing and is counted as late"
    );
    let the_head = rig
        .orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(hull_key());
    assert_eq!(
        (
            the_head.map(|record| (record.authority, record.fence)),
            answered,
            sent
        ),
        (
            Some((AuthorityRef::Shard(SOURCE), Fence(10))),
            vec![head_flow(hull_key(), the_head)],
            0
        ),
        "[G-LATE-AFTER-REVOKE] the source gets the hull's head past the water, and nothing else goes out"
    );
    rig.exterior_request(exterior_req(Fence(10)), false);
    rig.settle();
    assert_eq!(
        (
            rig.live(),
            rig.count(SagaRuntimeRes::exterior_crossings_started),
            rig.count(SagaRuntimeRes::crossing_request_late)
        ),
        (1, 1, 1),
        "[G-LATE-AFTER-REVOKE] the source's own request at the head's fence starts its crossing"
    );
}
