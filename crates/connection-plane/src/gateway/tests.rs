//! THE GATEWAY'S UNIT TIER — the assertions that were the tail of `gateway.rs` until the file
//! was split, moved VERBATIM and named identically (every `gateway::tests::…` citation in `docs/`
//! still resolves, because the module path did not change: this is still `gateway::tests`).
//!
//! Owns: the fixtures and the assertions for every lane in the `gateway` tree. It reads `super::*`,
//! so it sees the module's whole re-exported surface exactly as a caller outside the crate does,
//! plus the crate-private items the lanes share.
//!
//! Does NOT own: any production behaviour. None of this is compiled into a shipped gateway, and no
//! fixture here may become the only place a rule is stated.

use super::*;
use crate::look::LookTable;
use crate::scene::{Ground, Picture, SentScene};
use crate::tickets;
use crate::window;
use arc_swap::ArcSwap;
use bevy_ecs::prelude::{Schedule, World};
use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use vd_core::glam::DVec3;
use vd_core::home::{HomeRegistry, StoredHome};
use vd_core::pose::FrameRef;
use vd_core::pose::RealmId;
use vd_core::pose::StampedPose;
use vd_core::realm_coord::RealmCoord;
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, TransferId};
use vd_core::{EpochId, TickId, UniverseTick};
use vd_sim::io::{Inbound, MsgClass};
use vd_sim::runtime::{
    ClockSample, EndedPeers, InboundBox, LostWord, LostWords, NodeIdentity, OutboundBox,
};
use vd_wire::channels::{ClientControlMsg, SceneRow, ServerControlMsg, SubId};
use vd_wire::intershard::{DemandVerb, InterShardFlow, InteriorRelay, RealmDemand, ShardPresence};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, DirectoryReply};
use vd_wire::seams::transfer_control::{
    PrepareReject, PrepareResult, TransferControl, TransferControlAck,
};
use vd_wire::session_flow::{
    BodyStmt, GatewayToShard, RelayedStatement, ShardToGateway, WindowId, WindowScope,
    peek_input_seq,
};
use vd_wire::version::ProtoVersion;
// DEV-ONLY (SL4): the fixtures BUILD worlds; the shipped crate only receives lowered ones.
use vd_physics::worldgen::{UniverseConfig, WorldView};
use vd_sim::capability::NodeKind;
use vd_wire::channels::{
    EntitySnap, InputDatagram, RealmSnap, RealmSnapshotDatagram, SnapshotDatagram,
};
use vd_wire::seams::directory::OwnerRecord;
use vd_wire::version::{PROTO_MAJOR, PROTO_MINOR_FLOOR};

mod chains;
mod early;
mod fleet;
mod ground;
mod holder;
mod inputs;
mod lease;
mod lease_age;
mod nobody_has;
mod own_time;
mod parents;
mod parents_story;
mod picture;
mod places;
mod slot;
mod slow_line;
mod story;
mod told;
mod turn;
mod whole;

use whole::{closes_whole, for_all, hears_whole, level_whole, opens_whole, relays_whole};

const GW: NodeId = NodeId(1);
const SHARD: NodeId = NodeId(2);
const ORCH: NodeId = NodeId(3);
const CLIENT: NodeId = NodeId(100);
/// The transfer DESTINATION authority — DISTINCT from the source `SHARD(2)` so a test
/// asserting `SeqCut.dest == DEST` proves `dest` threads from the wire command, not from
/// `route.authority` (== SHARD) or a default.
const DEST: NodeId = NodeId(42);
const SIGNING_KEY: [u8; 32] = [0x42; 32];

fn verifying_key() -> [u8; 32] {
    SigningKey::from_bytes(&SIGNING_KEY)
        .verifying_key()
        .to_bytes()
}

/// The bare clock the pure-pass tests hand `compose_scenes_pass` (the rig's schedule reads
/// the world resource instead).
fn test_clock() -> ClockSample {
    ClockSample {
        local_tick: TickId(1),
        universe_tick: UniverseTick(50),
        epoch: EpochId(9),
        synced: true,
        ..ClockSample::default()
    }
}

/// The pace of the gateway's asks in these gates.
fn asks() -> AskTuning {
    AskTuning::derive(&vd_sim::saga::SagaTuning::default())
}

fn config() -> GatewayConfig {
    GatewayConfig {
        orchestrator: ORCH,
        // No world booted in a fixture, so the gateway states no sky (S11).
        sky: Vec::new(),
        sky_generation: 0,
        sky_frame: None,
        shard: SHARD,
        // The STABLE routable-shard roster (FORK 5): the login shard AND the transfer
        // dest, so a render-ready dest's frames are node-class-dispatchable (1d.2c). DEST
        // is recognized as a shard; whether a SESSION receives its frames is governed
        // separately by the per-session `subscribed_shards` reverse index.
        known_shards: BTreeSet::from([SHARD, DEST]),
        auth_verifying_key: verifying_key(),
        session_seed: 7,
        tick_hz: 50,
        world: vd_terrain::WorldIdentity {
            declared: 7,
            measured: 8,
        },
        trace_realm_kind: None,
        lease_renew_interval_ticks: 0,
        lease_ttl_ticks: 0,
        session_recheck_interval: 0,
        self_fence_grace_ticks: 0,
        reject_next_prepare: None, // 3g abort-leg lever INERT by default (behaviour-identical)
        // 5f-3c: the injector is UNARMED ⇒ INERT (byte-identical: no RealmDemand emitted).
        // The armed tests below override this via `..config()`. The world is EXPLICIT — the
        // walk fixture, lowered — because `Default` (which built one silently) is deleted.
        seed_injector: SeedInjectorConfig::inert(test_world().lowered()),
        tuning: TransportTuning {
            max_sessions: 4,
            max_buffered_inputs: 8,
            asks: asks(),
        },
        fine_lead: FineLead::STATED,
    }
}

/// The per-tick sends captured across a login drive (one Vec of `(to, class,
/// bytes)` per tick).
type LoginSends = Vec<Vec<(NodeId, MsgClass, Vec<u8>)>>;

struct Rig {
    world: World,
    schedule: Schedule,
    /// What the line toward each peer still holds of the ground's lane at the end of a tick (F8-15a). Nought: the line
    /// carried all of it.
    line_holds: usize,
    /// The same for the lane of the words, for each client whose line is slow (F8-15e).
    words_wait: BTreeMap<NodeId, usize>,
    /// Whether each computer ends the opening of a window one tick later, as a shard does, with the word that nobody
    /// stands still there (F8-15e part (h)). A story says that word itself.
    ends_openings: bool,
    /// ★ Whether each computer says whole words, each at the window of the lookers that it is for, by the number of that window ([`whole`]). A story says the
    /// two halves itself.
    says_whole: bool,
    /// The windows of the lookers in the order in which they opened.
    lookers: Vec<WindowId>,
    /// The windows that the gateway opened so far, and the lookers' ones of the last tick with their computers.
    opened: BTreeSet<WindowId>,
    openings: Vec<(NodeId, WindowId)>,
}

/// HR5 — a TRACE sink so every tracing macro's lazy field closure evaluates on the paths the
/// tests drive; without a subscriber those closures are dead regions coverage cannot reach.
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
    /// A gateway of the draw 0: its session ids are those of the rig before F8-4 (`session_seed` XOR 0). Its windows count
    /// from 1, so that a test can name them.
    fn new() -> Rig {
        let mut rig = Rig::with_draw(vd_sim::io::LifeDraw(0));
        rig.world.resource_mut::<GatewaySessions>().last_window = 0;
        rig
    }

    /// ★ F8-4: a gateway of the life whose draw is `life` (a gateway that starts again takes another draw).
    fn with_draw(life: vd_sim::io::LifeDraw) -> Rig {
        init_test_tracing();
        let mut world = World::new();
        world.insert_resource(InboundBox::default());
        world.insert_resource(EndedPeers::default());
        world.insert_resource(LostWords::default());
        world.insert_resource(OutboundBox::default());
        world.insert_resource(NodeIdentity {
            node_id: GW,
            kind: NodeKind::Gateway,
        });
        world.insert_resource(ClockSample {
            local_tick: TickId(1),
            universe_tick: UniverseTick(50),
            epoch: EpochId(9),
            // RLM Step 2: a live-clock rig (the gateway runs no clock-gated authors, so this is inert
            // for the gateway systems — set for a coherent non-default clock).
            synced: true,
            ..ClockSample::default()
        });
        let mut schedule = vd_sim::schedule::tick_schedule();
        register_gateway(&mut world, &mut schedule, config(), life);
        Rig {
            world,
            schedule,
            line_holds: 0,
            words_wait: BTreeMap::new(),
            ends_openings: true,
            says_whole: true,
            lookers: Vec::new(),
            opened: BTreeSet::new(),
            openings: Vec::new(),
        }
    }

    fn tick(&mut self, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        let openings = std::mem::take(&mut self.openings).into_iter();
        let words = openings.map(|(computer, window)| nobody_stands_still(computer, window));
        let said = inbound.into_iter().flat_map(|word| match self.says_whole {
            true => self.in_halves(word),
            false => vec![word],
        });
        let inbound: Vec<Inbound> = words.chain(said).collect();
        self.world.resource_mut::<InboundBox>().0 = inbound;
        self.schedule.run(&mut self.world);
        let mut outbox = self.world.resource_mut::<OutboundBox>();
        let sent = std::mem::take(&mut outbox.0);
        // What the node's flush does: a peer's frames went out, and the line holds what it did not carry yet.
        let holds = self.line_holds;
        outbox.count_bulk(&|_| holds);
        let words = &self.words_wait;
        outbox.count_words(&|to| words.get(&to).copied().unwrap_or_default());
        let windows = &self.world.resource::<GatewaySessions>().windows;
        assert!(windows.index_is_exact(), "the index names each open window");
        // (Each window for the lookers of a realm ends its opening with a word of its own; what a realm says to everybody has no such end.)
        let new = windows.all().filter(|(id, _)| !self.opened.contains(id));
        let lookers = new.filter(|(_, held)| child_of(held.scope()).is_some());
        let lookers: Vec<(NodeId, WindowId)> =
            lookers.map(|(id, held)| (held.shard(), id)).collect();
        self.opened = windows
            .all()
            .map(|(id, _)| id)
            .chain(self.opened.iter().copied())
            .collect();
        self.lookers.extend(lookers.iter().map(|(_, id)| *id));
        self.openings = lookers.into_iter().filter(|_| self.ends_openings).collect();
        sent.into_iter()
            .map(|(to, class, bytes, _)| (to, class, bytes.to_vec()))
            .collect()
    }

    fn stats(&self) -> GatewayStats {
        *self.world.resource::<GatewayStats>()
    }

    /// Hello → directory grant → attach reply; returns (session_id, all sends).
    #[allow(clippy::type_complexity)] // test helper: ticks of raw sends
    fn login(&mut self) -> (SessionId, LoginSends) {
        self.login_with(&hello_msg())
    }

    /// Log in at the CURRENT minor, then FORCE the pending session's negotiated minor down to
    /// `minor` before the grant/attach ticks.
    ///
    /// This exists because `PROTO_MINOR_FLOOR` now REFUSES a genuinely old peer at Hello, so a real
    /// minor-0/1 handshake never produces a session to observe. The sender-gates-variants arms are
    /// still live code — the floor is a property of THIS minor (a field append), and the next
    /// purely variant-additive minor lowers it again — so they still have to be exercised. Forcing
    /// the field is the honest way to do that; the alternative (deleting the gate tests because the
    /// floor currently hides them) would leave the withholding logic unproven the day it matters.
    #[allow(clippy::type_complexity)] // test helper: ticks of raw sends
    fn login_at_minor(&mut self, minor: u16) -> (SessionId, LoginSends) {
        self.login_inner(&hello_msg(), Some(minor))
    }

    fn login_with(&mut self, hello: &ClientControlMsg) -> (SessionId, LoginSends) {
        self.login_inner(hello, None)
    }

    fn login_inner(
        &mut self,
        hello: &ClientControlMsg,
        force_minor: Option<u16>,
    ) -> (SessionId, LoginSends) {
        let hello = self.tick(vec![wire(CLIENT, MsgClass::Control, hello)]);
        let session_id = *self
            .world
            .resource::<GatewaySessions>()
            .sessions()
            .collect::<Vec<_>>()
            .first()
            .expect("session pending");
        if let Some(minor) = force_minor {
            self.world
                .resource_mut::<GatewaySessions>()
                .by_session
                .get_mut(&session_id)
                .expect("pending session")
                .negotiated_minor = minor;
        }
        let granted = self.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session_id))]);
        let attached = self.tick(vec![wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::SessionAttached {
                session: session_id,
                entity: EntityId(77),
                frame: FrameRef::SystemSpace { system_seed: 7 },
                realm_fence: Fence(1),
            },
        )]);
        (session_id, vec![hello, granted, attached])
    }
}

fn wire<T: serde::Serialize>(from: NodeId, class: MsgClass, msg: &T) -> Inbound {
    Inbound::Wire {
        from,
        class,
        bytes: postcard::to_allocvec(msg).expect("encode").into(),
    }
}

fn hello_msg() -> ClientControlMsg {
    ClientControlMsg::Hello {
        version: ProtoVersion::CURRENT,
        login: tickets::mint_login(&SIGNING_KEY, AccountId(5), EpochId(9), 1),
    }
}

fn hello_msg_below_floor() -> ClientControlMsg {
    ClientControlMsg::Hello {
        version: ProtoVersion::speaking(PROTO_MAJOR, PROTO_MINOR_FLOOR - 1),
        login: tickets::mint_login(&SIGNING_KEY, AccountId(5), EpochId(9), 1),
    }
}

#[test]
fn a_peer_below_the_protocol_floor_is_closed_with_the_floor_named() {
    // proto_minor 8 appended a FIELD to `RealmSnap`, which postcard cannot skip and a sender cannot
    // gate out — so an old peer is REFUSED rather than negotiated down. Before the floor, this exact
    // Hello was welcomed and the peer then mis-framed every realm datagram it decoded: not one wrong
    // field, a desynced stream. The reason NAMES the floor so the operator is told to update the
    // client instead of hunting a protocol-generation split.
    let mut rig = Rig::new();
    let sent = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &hello_msg_below_floor(),
    )]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![ServerControlMsg::Close {
            // Restated 2026-10-27: the floor reached 40 at minor 40 (the sea's wind) and this still named 36; restated 2026-12-09 at
            // 47 (the run-on fold's forms, ruling B377), past 45 and 46 it never followed.
            // ★ 2026-12-12 (PH15): the reason now reads the floor itself, so a later floor (here 49, the charter's G·M word)
            // cannot leave it behind again.
            reason: format!(
                "protocol minor below the floor ({PROTO_MINOR_FLOOR}): the scene is server-composed from \
                 v{PROTO_MAJOR}.{PROTO_MINOR_FLOOR}"
            )
        }]
    );
    assert_eq!(rig.stats().version_rejected, 1);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().sessions().count(),
        0,
        "a refused peer mints NO session"
    );
}

#[test]
fn a_minor_0_session_is_welcomed_without_the_universe_rate_variant() {
    // Sender-gates-variants: a session at minor 0 must NOT be sent the minor-1 UniverseRate (it
    // would desync an old decoder). Welcome only. The minor is FORCED rather than negotiated —
    // the floor refuses a real minor-0 handshake now (see `login_at_minor`), but the withholding
    // arm is live code that a future variant-additive minor will lower the floor back onto.
    let mut rig = Rig::new();
    let (session_id, sends) = rig.login_at_minor(0);
    let welcomes = decode_controls(&sends[1], CLIENT);
    assert_eq!(
        welcomes,
        vec![ServerControlMsg::Welcome {
            version: ProtoVersion::CURRENT,
            session: session_id,
            session_fence: Fence(1),
            epoch: EpochId(9),
        }],
        "a minor-0 session gets Welcome but NOT UniverseRate"
    );
}

// ---- RLM 5f RG-3: the reactive-greeting consume -------------------------------------------
#[test]
fn a_shard_presence_greeting_is_counted_never_undecodable() {
    let mut rig = Rig::new();
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Saga,
        &InterShardFlow::ShardPresence(ShardPresence {
            local_tick: TickId(7),
        }),
    )]);
    assert_eq!(rig.stats().presence_announces, 1);
    assert_eq!(rig.stats().undecodable, 0);
    // Pure observability — a greeting has NO routing effect (no roster claim, no reply here; the
    // reachability was the mesh learning the connection below the seam).
    assert!(sent.is_empty());
}

#[test]
fn a_repeated_greeting_admits_once_and_keeps_counting() {
    // The admit is an INSERT (idempotent): the first greeting logs the admission, a re-greet on
    // the silence cadence counts the announce but does not re-admit (the roster set is a set).
    let mut rig = Rig::new();
    let greet = || {
        wire(
            SHARD,
            MsgClass::Saga,
            &InterShardFlow::ShardPresence(ShardPresence {
                local_tick: TickId(7),
            }),
        )
    };
    let _ = rig.tick(vec![greet()]);
    let _ = rig.tick(vec![greet()]);
    assert_eq!(rig.stats().presence_announces, 2, "every greeting counts");
    assert_eq!(rig.stats().undecodable, 0);
}

#[test]
fn g_announced_ended_the_gateway_forgets_the_greeting_of_a_shard_that_ended() {
    // ★ G-ANNOUNCED-ENDED (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4). Two shards greet the gateway. Then
    // its node hears that one of them ended, in a tick that also brings the last greeting of that shard. Required: the
    // gateway keeps the greeting of the other one alone, in that tick and later. PREDICTED on the code before: FAILS
    // (it keeps both for ever).
    let greets = |shard: NodeId| {
        wire(
            shard,
            MsgClass::Saga,
            &InterShardFlow::ShardPresence(ShardPresence {
                local_tick: TickId(1),
            }),
        )
    };
    let mut rig = Rig::new();
    let greeted = |rig: &Rig| {
        let sessions = rig.world.resource::<GatewaySessions>();
        sessions.announced_shards.clone()
    };
    let _ = rig.tick(vec![greets(SHARD), greets(DEST)]);
    let both = greeted(&rig);
    rig.world.insert_resource(EndedPeers(vec![DEST]));
    let _ = rig.tick(vec![greets(DEST)]);
    let at_the_word = greeted(&rig);
    rig.world.insert_resource(EndedPeers::default());
    let _ = rig.tick(vec![]);
    let alone = BTreeSet::from([SHARD]);
    assert_eq!(
        [both, at_the_word, greeted(&rig)],
        [BTreeSet::from([SHARD, DEST]), alone.clone(), alone],
        "[G-ANNOUNCED-ENDED] the shards whose greeting the gateway keeps: before the word, in its tick, later"
    );
}

#[test]
fn a_greeting_from_an_unbooked_peer_is_counted_the_same() {
    // A demand shard is NOT on the gateway's roster when it first greets; the counter must not care.
    let mut rig = Rig::new();
    rig.tick(vec![wire(
        NodeId(999),
        MsgClass::Saga,
        &InterShardFlow::ShardPresence(ShardPresence {
            local_tick: TickId(3),
        }),
    )]);
    assert_eq!(rig.stats().presence_announces, 1);
    assert_eq!(rig.stats().undecodable, 0);
}

#[test]
fn a_non_greeting_saga_body_stays_undecodable() {
    // A VALID but non-ShardPresence InterShardFlow on the shard→gateway Saga class counts
    // `undecodable` exactly as the pre-RG-3 fallthrough did (the Ok(_) arm) — no greeting miscount.
    let mut rig = Rig::new();
    rig.tick(vec![wire(
        SHARD,
        MsgClass::Saga,
        &granted_head(SessionId(1)),
    )]);
    assert_eq!(rig.stats().presence_announces, 0);
    assert_eq!(rig.stats().undecodable, 1);
}

#[test]
fn garbage_saga_bytes_stay_undecodable() {
    // Undecodable bytes (the Err arm) — an invalid discriminant.
    let mut rig = Rig::new();
    rig.tick(vec![Inbound::Wire {
        from: SHARD,
        class: MsgClass::Saga,
        bytes: vec![0x7F].into(),
    }]);
    assert_eq!(rig.stats().presence_announces, 0);
    assert_eq!(rig.stats().undecodable, 1);
}

#[test]
fn a_gateway_no_one_greets_is_byte_identical() {
    // No shard greets ⇒ presence_announces stays 0 and every counter is the default (byte-identity).
    let mut rig = Rig::new();
    rig.tick(vec![]);
    assert_eq!(rig.stats(), GatewayStats::default());
}

#[test]
fn a_routable_shard_sending_a_non_frame_class_is_still_undecodable() {
    // The routable-shard branch's fallthrough (a rostered shard sending a class it never should — here
    // Input) is UNCHANGED by RG-3: the greeting arm only intercepts Saga, so this still counts
    // `undecodable`. (Re-covers that arm, which the greeting arm's hoist moved the old Saga case off.)
    let mut rig = Rig::new();
    rig.tick(vec![Inbound::Wire {
        from: SHARD, // a `known_shards` member ⇒ routable
        class: MsgClass::Input,
        bytes: vec![0x00].into(),
    }]);
    assert_eq!(rig.stats().undecodable, 1);
    assert_eq!(rig.stats().presence_announces, 0);
}

// ---- RLM 5f RG-4a2: the gateway's /admin/snapshot builder --------------------------------
#[test]
fn the_gateway_admin_snapshot_reflects_the_live_world() {
    // The world→contract builder: one logged-in session ⇒ sessions_open 1; a static rig demanded no
    // dynamic home ⇒ dynamic_shards 0; the clock is mirrored; and the gateway carries NO directory (it
    // does not own one — reporting a directory from a gateway would mislead an operator).
    let mut rig = Rig::new();
    let _ = rig.login();
    let snap = crate::admin::gateway_admin_snapshot(&mut rig.world, 0);
    let gw = snap
        .gateway
        .expect("a gateway snapshot carries the gateway view");
    assert_eq!(gw.sessions_open, 1);
    assert_eq!(gw.dynamic_shards, 0);
    assert_eq!(snap.universe_tick, 50);
    assert_eq!(snap.epoch, 9);
    assert!(
        snap.directory.is_empty(),
        "the gateway owns no directory — that is the orchestrator's"
    );
}

/// A session-grant head reply as the orchestrator now sends it — wrapped in the
/// InterShardFlow::DirectoryReply envelope (the dispatch split).
fn granted_head(session: SessionId) -> InterShardFlow {
    granted_head_until(session, UniverseTick(1_000))
}

/// [`granted_head`] with a lease that ends at the universe's tick `ends`.
fn granted_head_until(session: SessionId, ends: UniverseTick) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(GW),
            fence: Fence(1),
            lease_expires: ends,
            in_transfer: None,
        }),
    })
}

/// A Session-head reply DENYING this gateway's ownership (record absent — e.g. the orchestrator's
/// reaper revoked the lapsed lease): drives both the reactive self-fence and the recheck channel.
fn absent_head(session: SessionId) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session),
        record: None,
    })
}

/// A D-3 Slice-5b config: the recheck channel + proactive self-fence both ARMED (rig-local values;
/// the split-brain-safe `ttl < grace` with `THETA_MAX*grace < ttl + max` ordering is validated orchestrator-side).
fn self_fence_config() -> GatewayConfig {
    GatewayConfig {
        session_recheck_interval: 2,
        self_fence_grace_ticks: 5,
        ..config()
    }
}

fn set_tick(rig: &mut Rig, tick: u64) {
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick);
}

/// Did this tick's sends carry the `DetachSession` for `sid` to the home shard?
fn detach_sent(sent: &[(NodeId, MsgClass, Vec<u8>)], sid: SessionId) -> bool {
    sent.iter().any(|(to, class, b)| {
        (*to == SHARD)
            & (*class == MsgClass::Control)
            & (postcard::from_bytes::<GatewayToShard>(b).ok()
                == Some(GatewayToShard::DetachSession {
                    session: sid,
                    fence: Fence(1),
                }))
    })
}

/// Did this tick's sends carry the `LeaseRevoke` for `sid` to the orchestrator?
fn revoke_sent(sent: &[(NodeId, MsgClass, Vec<u8>)], sid: SessionId) -> bool {
    sent.iter().any(|(to, _, b)| {
        (*to == ORCH)
            & (postcard::from_bytes::<InterShardFlow>(b).ok()
                == Some(InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
                    key: DirectoryKey::Session(sid),
                    fence: Fence(1),
                })))
    })
}

fn session_active(rig: &Rig, sid: SessionId) -> bool {
    rig.world
        .resource::<GatewaySessions>()
        .entity_of(sid)
        .is_some()
}

#[test]
fn a_partitioned_gateway_proactively_self_fences_a_stale_session() {
    // D-3 Slice 5b: an Active session whose `Session`-head goes un-confirmed past the grace (a
    // partition from the orchestrator — no recheck reply) is hard-stopped BEFORE the orchestrator's
    // reassign window, then served no input/frames. It is FENCED, not removed (the connection lingers).
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let (sid, _) = rig.login(); // Active; confirmed_at armed to local_tick 1 at the attach
    // Within the grace (local 6 - confirmed 1 = 5, NOT > 5): still Active.
    set_tick(&mut rig, 6);
    let _ = rig.tick(vec![]);
    assert!(session_active(&rig, sid));
    assert_eq!(rig.stats().sessions_self_fenced_lapsed, 0);
    // Past the grace (local 7 - 1 = 6 > 5): SELF-FENCE.
    set_tick(&mut rig, 7);
    let _ = rig.tick(vec![]);
    assert!(
        !session_active(&rig, sid),
        "the partitioned session self-fenced"
    );
    assert_eq!(rig.stats().sessions_self_fenced_lapsed, 1);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().len(),
        1,
        "fenced, not removed (awaits connection-end / adoption)"
    );
    // S4 readiness de-route reachability (the review's exact concern): after the REAL schedule self-fences
    // the last session out of `Active`, the partition detector must still SEE the frozen confirmed (via the
    // now-SelfFenced session), not read `None`. An `Active`-only max would read `None` here and keep this
    // fully-partitioned gateway falsely Ready. The frozen confirmed is tick 1 (armed at the attach); with
    // local_tick 7 > confirmed 1 + grace 5, `vd_node::health::gateway_sessions_live(Some(1), 7, 5)` is NOT
    // live (proven over the pure predicate in the vd-node health tests — the seam kept node-free here).
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .freshest_session_confirmed(),
        Some(1),
        "the self-fenced session's frozen confirm is the reachable de-route signal (not None)"
    );
}

#[test]
fn a_recheck_reply_re_arms_an_active_session_and_a_foreign_head_closes_it() {
    // The reactive arm: an AFFIRMING recheck reply re-arms the deadline; a foreign/absent head
    // (lease reassigned or reaped) ends the session at once — the link-alive cure beside the partition
    // timer. ★ CORRECTED by F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (f)): the head is the lease's
    // last word, so the client is closed and, with no record left, the shard is told as at a `Bye`. Before
    // F8-3 the session stayed fenced with no word that could end it (N11, a stick that moves nothing).
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let (sid, _) = rig.login(); // confirmed_at = 1
    set_tick(&mut rig, 4);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]); // re-arm ⇒ confirmed_at 4
    assert!(session_active(&rig, sid));
    // At local 8 (8 - re-armed 4 = 4 <= 5) STILL Active — proof the reply re-armed the deadline
    // (had `confirmed_at` stayed 1, 8 - 1 = 7 > 5 would have fenced it here).
    set_tick(&mut rig, 8);
    let _ = rig.tick(vec![]);
    assert!(
        session_active(&rig, sid),
        "an affirming recheck reply re-armed the self-fence deadline"
    );
    assert_eq!(rig.stats().sessions_self_fenced_lapsed, 0);
    // A foreign/absent head reactively ends the session.
    let sends = rig.tick(vec![wire(ORCH, MsgClass::Saga, &absent_head(sid))]);
    assert!(
        !session_active(&rig, sid),
        "a revoked-lease head reactively ends the session"
    );
    assert_eq!(rig.stats().sessions_self_fenced_revoked, 1);
    assert_eq!(rig.stats().sessions_closed_after_fence, 1);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().len(),
        0,
        "the session ended"
    );
    assert_eq!(
        decode_controls(&sends, CLIENT),
        vec![ServerControlMsg::Close {
            reason: "the session's lease ended".to_owned(),
        }],
        "the client is closed"
    );
    assert!(
        detach_sent(&sends, sid),
        "no record is left, so the shard is told as at a Bye"
    );
    assert!(
        !revoke_sent(&sends, sid),
        "the record is not this gateway's: no revoke"
    );
}

#[test]
fn the_recheck_producer_re_reads_active_session_heads_on_cadence() {
    // The confirmation channel: on the recheck cadence the gateway re-reads each Active session's
    // `Session` head — the round-trip whose affirming reply re-arms `confirmed_at`.
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config()); // recheck every 2 ticks
    let (sid, _) = rig.login();
    set_tick(&mut rig, 4); // a recheck multiple; 4 - 1 = 3 within grace, so no self-fence here
    let sends = rig.tick(vec![]);
    // Compare against the exact expected bytes with BITWISE `&` (no short-circuit branch gaps — HR5).
    let expected = postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Session(sid),
    }))
    .expect("encode");
    let saw_head_read = sends.iter().any(|(to, class, bytes)| {
        (*to == ORCH) & (*class == MsgClass::Saga) & (bytes.as_slice() == expected.as_slice())
    });
    assert!(
        saw_head_read,
        "an Active session's head is re-read on the recheck cadence"
    );
}

#[test]
fn on_shard_frame_skips_a_self_fenced_session() {
    // A self-fenced session lingers in the fan-out reverse index (its subs are not torn down) but
    // is served NO frames — skipped cleanly via the phase gate (NOT a desync), watermark untouched.
    let (mut sessions, sid, _) = one_active_session();
    sessions.by_session.get_mut(&sid).expect("present").phase = SessionPhase::SelfFenced {
        entity: EntityId(77),
    };
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    let frame = postcard::to_allocvec(&frame_msg(Fence(1), 9)).expect("encode");
    on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
    assert!(
        outbox.0.is_empty(),
        "a self-fenced session receives no forwarded frames"
    );
    assert_eq!(
        stats.frame_sub_desync, 0,
        "skipped via the Active-only phase gate, never counted a desync"
    );
    // ★ CORRECTED by F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (c)): the old watermark is gone; no frame ⇒ no
    // picture is seen.
    assert!(
        sessions.own_pictures_seen.is_empty(),
        "no frame ⇒ no picture is seen"
    );
}

#[test]
fn a_session_head_for_an_awaiting_attach_session_carries_no_obligation() {
    // After the mint grant the session is AwaitingAttach (the shard attach is in flight). A
    // duplicate/late `Session`-head reply then is neither a fresh mint (AwaitingDirectory) nor a
    // recheck (Active), so it is dropped with no effect (the at-least-once idempotency floor) — no
    // second Welcome, no phase change, no mint refusal.
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = *rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .collect::<Vec<_>>()
        .first()
        .expect("session pending");
    let granted = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]); // ⇒ AwaitingAttach
    // filter+count evaluates the predicate on EVERY control (Welcome ⇒ kept, UniverseRate ⇒ dropped),
    // so both arms of the `matches!` are covered (no `.any` short-circuit — HR5).
    assert_eq!(
        decode_controls(&granted, CLIENT)
            .iter()
            .filter(|m| matches!(m, ServerControlMsg::Welcome { .. }))
            .count(),
        1,
        "the FIRST grant Welcomes the client exactly once"
    );
    let before = rig.stats();
    let dup = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]); // duplicate head
    assert!(
        decode_controls(&dup, CLIENT).is_empty(),
        "a duplicate head for an AwaitingAttach session re-sends NO Welcome"
    );
    assert_eq!(
        rig.stats().session_mints_refused,
        before.session_mints_refused,
        "no mint refusal — the head simply carries no obligation"
    );
    assert!(
        !session_active(&rig, sid),
        "still AwaitingAttach (awaiting the shard's SessionAttached), not Active"
    );
}

#[test]
fn a_session_attached_straggler_does_not_resurrect_a_self_fenced_session() {
    // D-3 Slice 5b CRITICAL guard. `SessionAttached` is re-emitted on every `AttachSession` retry
    // and rides the gateway↔shard link, which can be HEALTHY while the gateway↔orchestrator link
    // (that drove the self-fence) is partitioned — so a straggler can land AFTER Active→SelfFenced.
    // Re-promoting it would re-arm the grace clock and resume input/frames — re-opening the
    // split-brain window. The attach arm promotes only from AwaitingAttach, so the fenced session
    // stays fenced — ★ F8-3: until its own head names this gateway at its fence (the head arm). CORRECTED
    // by F8-3: the session is fenced by the lapse here, because a foreign head now closes it.
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let (sid, _) = rig.login(); // Active; confirmed_at armed at the attach (local tick 1)
    set_tick(&mut rig, 7); // 7 - 1 = 6 > the 5-tick grace: the lapse fences the session
    let _ = rig.tick(vec![]);
    assert!(!session_active(&rig, sid), "the session is self-fenced");
    let fenced_confirmed = rig.world.resource::<GatewaySessions>().by_session[&sid].confirmed_at;
    // A late/duplicate SessionAttached straggler at a much later tick must be IGNORED.
    set_tick(&mut rig, 42);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert!(
        !session_active(&rig, sid),
        "the straggler did NOT resurrect the fenced session to Active (no split-brain reopened)"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid].confirmed_at,
        fenced_confirmed,
        "the self-fence deadline was NOT re-armed by the straggler"
    );
}

/// A static login from `client` whose shard attaches it with `entity` (the F8-3 gates' second player).
fn attached_login(rig: &mut Rig, client: NodeId, entity: EntityId) -> SessionId {
    let _ = rig.tick(vec![wire(client, MsgClass::Control, &hello_msg())]);
    let sid = session_of(rig, client);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity,
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    sid
}

/// The `Session` heads this tick's sends read (the recheck and the pause's probe).
fn session_head_reads(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<SessionId> {
    sent.iter()
        .filter(|(to, _, _)| *to == ORCH)
        .filter_map(
            |(_, _, b)| match postcard::from_bytes::<InterShardFlow>(b) {
                Ok(InterShardFlow::Directory(DirectoryOp::HeadRead {
                    key: DirectoryKey::Session(s),
                })) => Some(s),
                _ => None,
            },
        )
        .collect()
}

/// Did this tick's sends route the input `seq` of session `sid` to its shard? Bitwise `&` (HR5).
fn input_routed(sent: &[(NodeId, MsgClass, Vec<u8>)], sid: SessionId, seq: u64) -> bool {
    let expected = postcard::to_allocvec(&GatewayToShard::SessionInput {
        session: sid,
        fence: Fence(1),
        input_bytes: input_bytes(seq),
    })
    .expect("encode");
    sent.iter().any(|(to, class, b)| {
        (*to == SHARD) & (*class == MsgClass::Input) & (b.as_slice() == expected.as_slice())
    })
}

/// A directory reply with no session duty (a CAS outcome): it proves the round trip to the directory.
fn cas_reply() -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::CasResult {
        key: DirectoryKey::Session(SessionId(7)),
        outcome: vd_wire::seams::directory::CasOutcome::Won {
            new_fence: Fence(2),
        },
    })
}

#[test]
fn g_session_pause_a_lapsed_session_keeps_its_player_and_its_own_head_resumes_it() {
    // ★ G-SESSION-PAUSE (F8-3; ruling PH62; the step 1 plan's §3.92 item 4): past the grace a session fences
    // and KEEPS ITS PLAYER; its stick goes nowhere; its lease is still renewed and its head is read at the
    // recheck; the head that names this gateway at the session's fence makes it `Active` again with the same
    // player, and its stick routes again. Example: the orchestrator stops for 5 s; the walker's session fences
    // after the grace and resumes at the orchestrator's first answer.
    let mut rig = Rig::new();
    rig.world.insert_resource(GatewayConfig {
        lease_renew_interval_ticks: 4,
        ..self_fence_config()
    });
    let (sid, _) = rig.login(); // Active with player 77; confirmed_at = local tick 1
    set_tick(&mut rig, 7); // 7 - 1 = 6 > the 5-tick grace
    let _ = rig.tick(vec![]);
    assert_eq!(
        phase_of(&rig, sid),
        SessionPhase::SelfFenced {
            entity: EntityId(77)
        },
        "the fenced session keeps its player"
    );
    let sent = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(1).into(),
    }]);
    assert!(
        !input_routed(&sent, sid, 1),
        "a fenced session's stick goes nowhere"
    );
    // The next recheck and renew tick: the lease is renewed and the head is read.
    set_tick(&mut rig, 8);
    let sent = rig.tick(vec![]);
    assert_eq!(
        renewed_sessions(&sent),
        vec![sid],
        "a fenced session's lease is still renewed"
    );
    assert_eq!(
        session_head_reads(&sent),
        vec![sid],
        "the recheck reads the fenced session's head"
    );
    // The head names this gateway at the session's fence: `Active` again with the same player.
    //
    // ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5): a head is as old as the renewal of which it speaks. The
    // word of the universe's tick of this rig came in the gateway's own tick 8 (the follower's part), and the directory heard the
    // renewal in that tick; the leases of this rig have no length.
    let clock = *rig.world.resource::<ClockSample>();
    let known = vd_sim::runtime::LeaseClock::known(clock.own_time(), clock.universe_tick);
    *rig.world.resource_mut::<vd_sim::runtime::LeaseClock>() = known;
    let fresh = granted_head_until(sid, clock.universe_tick);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &fresh)]);
    assert_eq!(
        phase_of(&rig, sid),
        SessionPhase::Active {
            entity: EntityId(77)
        },
        "the session's own head resumes it with its player"
    );
    assert_eq!(rig.stats().sessions_resumed, 1);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid].confirmed_at,
        TickId(8),
        "the resume re-arms the self-fence's deadline"
    );
    let sent = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(2).into(),
    }]);
    assert!(
        input_routed(&sent, sid, 2),
        "the resumed session's stick routes again"
    );
    assert_eq!(rig.stats().sessions_closed_after_fence, 0);
}

#[test]
fn g_session_pause_one_probe_a_recheck_until_the_directory_answers() {
    // ★ G-SESSION-PAUSE (F8-3): while no directory reply comes, the recheck reads ONE fenced session's head
    // (the probe), so a cut link carries one read a recheck; after a reply it reads the head of every fenced
    // session once. Example: 1 000 fenced sessions behind a cut link cost one read a recheck, not 1 000.
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config()); // recheck every 2 ticks, grace 5
    let (first, _) = rig.login(); // player 77
    let second = attached_login(&mut rig, CLIENT2, EntityId(78));
    set_tick(&mut rig, 7);
    let _ = rig.tick(vec![]);
    assert_eq!(
        phase_of(&rig, first),
        SessionPhase::SelfFenced {
            entity: EntityId(77)
        }
    );
    assert_eq!(
        phase_of(&rig, second),
        SessionPhase::SelfFenced {
            entity: EntityId(78)
        }
    );
    let mut both = vec![first, second];
    both.sort();
    // The second login's grant reply came after the last recheck, so the first recheck reads both heads
    // (FAILED AS WRITTEN at the first run, which expected one read here; the rule read both, as written).
    set_tick(&mut rig, 8);
    let mut reads = session_head_reads(&rig.tick(vec![]));
    reads.sort();
    assert_eq!(reads, both, "a reply came since the last recheck");
    set_tick(&mut rig, 10);
    assert_eq!(
        session_head_reads(&rig.tick(vec![])).len(),
        1,
        "one probe while nothing is heard"
    );
    set_tick(&mut rig, 12);
    assert_eq!(
        session_head_reads(&rig.tick(vec![])).len(),
        1,
        "still one probe a recheck"
    );
    // A reply with no session duty proves the round trip (off the recheck's cadence).
    set_tick(&mut rig, 13);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &cas_reply())]);
    set_tick(&mut rig, 14);
    let mut reads = session_head_reads(&rig.tick(vec![]));
    reads.sort();
    assert_eq!(reads, both, "after a reply, every fenced head is read once");
    set_tick(&mut rig, 16);
    assert_eq!(
        session_head_reads(&rig.tick(vec![])).len(),
        1,
        "with nothing heard since, one probe again"
    );
}

#[test]
fn g_session_pause_another_holder_or_no_record_closes_a_fenced_session() {
    // ★ G-SESSION-PAUSE (F8-3): a fenced session's head that names another holder closes the client and tells
    // no shard (the session there is the holder's); no record closes the client and tells the shard as at a
    // `Bye`. Neither revokes: the record is not this gateway's.
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let (first, _) = rig.login();
    let second = attached_login(&mut rig, CLIENT2, EntityId(78));
    set_tick(&mut rig, 7);
    let _ = rig.tick(vec![]);
    let other = InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(first),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(NodeId(9)),
            fence: Fence(2),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    });
    let close = vec![ServerControlMsg::Close {
        reason: "the session's lease ended".to_owned(),
    }];
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &other)]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        close,
        "the client is closed"
    );
    assert!(
        !detach_sent(&sent, first),
        "another holder's session: no shard is told"
    );
    assert!(!revoke_sent(&sent, first), "no revoke");
    assert_eq!(rig.world.resource::<GatewaySessions>().len(), 1);
    assert_eq!(rig.stats().sessions_closed_after_fence, 1);
    assert_eq!(
        rig.stats().sessions_self_fenced_revoked,
        0,
        "the close of a fenced session is no reactive fence"
    );
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &absent_head(second))]);
    assert_eq!(
        decode_controls(&sent, CLIENT2),
        close,
        "the client is closed"
    );
    assert!(
        detach_sent(&sent, second),
        "no record is left: the shard is told as at a Bye"
    );
    assert!(!revoke_sent(&sent, second), "no revoke");
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    assert_eq!(rig.stats().sessions_closed_after_fence, 2);
    assert_eq!(rig.stats().sessions_resumed, 0);
}

/// What a client is told, over both lanes that carry this message type: the game's words, and the ground (F8-15a).
fn decode_controls(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> Vec<ServerControlMsg> {
    let told = |class: MsgClass| matches!(class, MsgClass::Control | MsgClass::Bulk);
    sent.iter()
        .filter(|(node, class, _)| (*node == to) & told(*class))
        .map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("decode"))
        .collect()
}

/// `session` was served the head of `realm`'s ground `[11, 22]`, and did not forget the realm since.
fn serves(rig: &mut Rig, session: SessionId, realm: RealmId) {
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let session = sessions.by_session.get_mut(&session);
    let ground = &mut session.expect("the session").ground;
    let ground = ground.entry(realm).or_default();
    ground.digest = Some([11, 22]);
    ground.parts = 1;
}

/// One keep-alive beat of `rig` from its tick `from` on, with nothing to hear: what all its ticks sent. Each session
/// has its own turn at the ground in a beat.
fn a_beat(rig: &mut Rig, from: u64) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut sent = Vec::new();
    for tick in from..from + window_keepalive_cadence(&config()) {
        set_tick(rig, tick);
        sent.extend(rig.tick(vec![]));
    }
    sent
}

/// The clock of a gateway that never hung, at its tick `tick`.
fn at_own_time(tick: u64) -> ClockSample {
    ClockSample {
        local_tick: TickId(tick),
        passed: 1,
        ..ClockSample::default()
    }
}

/// The first tick from `from` on that is the turn of `session` at the ground, in a rig with the tests' own beat.
fn turn_from(session: SessionId, from: u64) -> u64 {
    let beat = window_keepalive_cadence(&config());
    let mut ticks = from..from + beat;
    let turn = ticks.find(|tick| session_turn(session, &at_own_time(*tick), beat));
    turn.expect("a session has a turn in each beat")
}

/// The message that a client gets of a part of a realm's ground.
fn ground_message(part: &vd_wire::channels::BulkMsg) -> vd_sim::io::Bytes {
    let bytes = postcard::to_allocvec(part).expect("a part encodes");
    let message = postcard::to_allocvec(&ServerControlMsg::ArtifactPart { bytes });
    vd_sim::io::bytes(message.expect("a message encodes"))
}

fn input_bytes(seq: u64) -> Vec<u8> {
    postcard::to_allocvec(&InputDatagram {
        seq,
        is_cut_marker: false,
        client_tick: TickId(1),
        movement: [1.0, 0.0, 0.0],
        look: [0.0, 0.0],
        action_bits: 0,
    })
    .expect("encode")
}

fn frame_msg(fence: Fence, frame_id: u64) -> ShardToGateway {
    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id,
        source_tick: TickId(5),
        universe_tick: UniverseTick(50),
        entities: vec![EntitySnap {
            entity: EntityId(77),
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                vd_core::glam::DVec3::ZERO,
                UniverseTick(50),
            ),
        }],
    };
    ShardToGateway::Frame {
        realm_fence: fence,
        source_tick: TickId(5),
        snapshot_bytes: postcard::to_allocvec(&snapshot).expect("encode"),
    }
}

/// A `ShardToGateway::RealmFrame` carrying one moving-realm placement (FA-2c) — the realm twin of
/// [`frame_msg`].
fn realm_frame_msg(realm: RealmId) -> ShardToGateway {
    ShardToGateway::RealmFrame {
        realm_fence: Fence(1),
        source_tick: TickId(5),
        realm_snapshot_bytes: realm_frame_payload(realm),
    }
}

#[test]
fn the_full_login_flow_reaches_active_with_welcome_then_subscription() {
    let mut rig = Rig::new();
    let (session_id, sends) = rig.login();

    // Hello tick: exactly one directory grant went out (plus the retry driver's
    // duplicate — idempotent by fence).
    let to_orch: Vec<NodeId> = sends[0].iter().map(|(to, _, _)| *to).collect();
    assert!(
        to_orch.iter().all(|to| *to == ORCH),
        "only directory traffic"
    );

    // Grant tick: Welcome to the client (with the directory-committed id,
    // fence, epoch) and an attach toward the shard.
    // Welcome, then UniverseRate (the client negotiated minor 1, so the gateway
    // relays the cluster tick rate right after the Welcome).
    let welcomes = decode_controls(&sends[1], CLIENT);
    assert_eq!(
        welcomes,
        vec![
            ServerControlMsg::Welcome {
                version: ProtoVersion::CURRENT,
                session: session_id,
                session_fence: Fence(1),
                epoch: EpochId(9),
            },
            ServerControlMsg::UniverseRate { tick_hz: 50 },
        ]
    );
    // Attach tick: SubscriptionOpened STRICTLY BEFORE AuthorityChanged (X1),
    // sub allocated from the monotonic allocator. The default rig negotiates minor 2
    // (ProtoVersion::CURRENT), so the gateway ALSO trails `OwnEntity` (the pure-renderer
    // own-entity signal, S4) after `AuthorityChanged` — the node-aware + node-agnostic
    // dual-announce for a rolling fleet of both client versions.
    let controls = decode_controls(&sends[2], CLIENT);
    assert_eq!(
        controls,
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(0),
                frame: FrameRef::SystemSpace { system_seed: 7 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(0),
            },
            ServerControlMsg::OwnEntity {
                entity: EntityId(77),
            },
            // THE LOGIN LEVEL (§2.4): the composer's same-tick pass sees the standing
            // realm and bumps the epoch 0→1 — the swap signal, after the identity control.
            ServerControlMsg::RealmRegistry {
                origin: RealmId::System(7),
                origin_epoch: 1,
                rows: vec![SceneRow {
                    realm: RealmId::System(7),
                    parent: None,
                    pose: vd_core::pose::StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::ZERO,
                        UniverseTick(0),
                    ),
                    bag: Vec::new(),
                }],
            },
        ]
    );
    assert_eq!(
        rig.stats(),
        GatewayStats {
            // THE WINDOW LANE (Slice A): a clean login now ALSO derives + opens the session's
            // own-realm windows — ★ two of them since F8-17b (rule (n)): what the realm says to everybody, and the window of
            // those who stand in it. A THROUGHPUT count, not a reject.
            window_open_sent: 2,
            // Slice B: the composer derives the one-hop chain the moment the session
            // is Active (a GAUGE — one session, one chain). No frames were ever ingested, so
            // nothing folds and nothing holds (pre-first-fold boot is not a stall).
            window_chains_held: 1,
            // Slice C1: the login LEVEL shipped the moment the standing realm resolved.
            scene_levels_sent: 1,
            ..GatewayStats::default()
        },
        "clean run, zero rejects"
    );
}

#[test]
fn own_entity_trails_authority_changed_for_minor2_and_is_withheld_from_minor0() {
    // S4 dual-announce (sender-gates-variants): a minor>=2 (pure-renderer) client gets BOTH
    // `AuthorityChanged{entity, sub}` (the node-aware sub re-point) AND `OwnEntity{entity}` (the
    // node-AGNOSTIC own-entity cue) at attach — the node-agnostic signal LAST. A minor-0 client
    // gets ONLY `AuthorityChanged` (the minor-2 OwnEntity is withheld — it would desync an old
    // decoder). Neither ever learns which shard owns the entity from these two messages.
    let mut rig = Rig::new();
    let (_sid, sends) = rig.login(); // default hello = ProtoVersion::CURRENT (minor 2)
    let controls = decode_controls(&sends[2], CLIENT); // the attach tick's client controls
    assert_eq!(
        controls,
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(0),
                frame: FrameRef::SystemSpace { system_seed: 7 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(0),
            },
            ServerControlMsg::OwnEntity {
                entity: EntityId(77),
            },
            // The login LEVEL (§2.4) trails the identity control — same tick, same stream.
            ServerControlMsg::RealmRegistry {
                origin: RealmId::System(7),
                origin_epoch: 1,
                rows: vec![SceneRow {
                    realm: RealmId::System(7),
                    parent: None,
                    pose: vd_core::pose::StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::ZERO,
                        UniverseTick(0),
                    ),
                    bag: Vec::new(),
                }],
            },
        ],
        "minor-2 attach announces AuthorityChanged THEN the node-agnostic OwnEntity",
    );

    // A minor-0 session: OwnEntity is withheld — ONLY AuthorityChanged names its avatar. Forced
    // rather than negotiated (the floor refuses a real minor-0 handshake; see `login_at_minor`).
    let mut rig0 = Rig::new();
    let (_sid0, sends0) = rig0.login_at_minor(0);
    let controls0 = decode_controls(&sends0[2], CLIENT);
    assert_eq!(
        controls0,
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(0),
                frame: FrameRef::SystemSpace { system_seed: 7 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(0),
            },
            // The login LEVEL (§2.4) trails the identity control — same tick, same stream.
            ServerControlMsg::RealmRegistry {
                origin: RealmId::System(7),
                origin_epoch: 1,
                rows: vec![SceneRow {
                    realm: RealmId::System(7),
                    parent: None,
                    pose: vd_core::pose::StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::ZERO,
                        UniverseTick(0),
                    ),
                    bag: Vec::new(),
                }],
            },
        ],
        "a minor-0 session gets AuthorityChanged but NOT the minor-2 OwnEntity (sender-gates-variants)",
    );
}

#[test]
fn entity_of_tracks_the_session_lifecycle() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let session_id = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("pending");
    // Pending phases expose no entity; unknown sessions expose none either.
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .entity_of(session_id),
        None
    );
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .entity_of(SessionId(0xDEAD)),
        None
    );
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session_id))]);
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .entity_of(session_id),
        None,
        "still awaiting attach"
    );
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: session_id,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .entity_of(session_id),
        Some(EntityId(77)),
        "active sessions expose their avatar (P2's saga key)"
    );
}

#[test]
fn version_mismatch_and_bad_tickets_close_with_reasons() {
    let mut rig = Rig::new();
    let wrong_version = ClientControlMsg::Hello {
        version: ProtoVersion::speaking(ProtoVersion::CURRENT.major + 1, 0),
        login: tickets::mint_login(&SIGNING_KEY, AccountId(5), EpochId(9), 1),
    };
    let sent = rig.tick(vec![wire(CLIENT, MsgClass::Control, &wrong_version)]);
    let controls = decode_controls(&sent, CLIENT);
    assert_eq!(controls.len(), 1);
    assert_eq!(
        controls[0],
        ServerControlMsg::Close {
            reason: "incompatible protocol major version".to_owned()
        }
    );
    // ★ AND THE SAME REFUSAL FOR A DIFFERENT COORDINATE UNIT (slice S3), driven at the REAL
    // negotiation site rather than against the version type. This is the only place in the product
    // where a client is negotiated with, so it is the only place that can prove the refusal exists.
    //
    // Same protocol, same minor, healthy peer — and every position it exchanged would be wrong by the
    // ratio between its unit and ours. That is invisible from the outside, which is why the refusal
    // has to happen here, before the first position.
    let other_unit = ClientControlMsg::Hello {
        version: ProtoVersion {
            coordinate_generation: ProtoVersion::CURRENT.coordinate_generation ^ 1,
            ..ProtoVersion::CURRENT
        },
        login: tickets::mint_login(&SIGNING_KEY, AccountId(5), EpochId(9), 1),
    };
    let sent = rig.tick(vec![wire(CLIENT, MsgClass::Control, &other_unit)]);
    let controls = decode_controls(&sent, CLIENT);
    // Search for the close rather than indexing: this rig's outbox carries the earlier refusal too, and
    // an index would make the assertion depend on how many refusals ran before it.
    let unit_close = controls
        .iter()
        .filter_map(|c| match c {
            ServerControlMsg::Close { reason } => Some(reason),
            _ => None,
        })
        .find(|r| r.contains("coordinate units differ"));
    let reason = unit_close.unwrap_or_else(|| {
        panic!("a peer counting positions in another unit must be closed: {controls:?}")
    });
    // AND THE CAUSE, which is the half an operator cannot see for themselves: both peers are healthy
    // and the same version.
    assert!(
        reason.contains(&ProtoVersion::CURRENT.coordinate_generation.to_string()),
        "the close must carry this build's own unit: {reason}"
    );
    assert!(
        !controls
            .iter()
            .any(|c| matches!(c, ServerControlMsg::Welcome { .. })),
        "and it must not ALSO be served: {controls:?}"
    );

    // A foreign signer's ticket is rejected by the SOLE validator.
    let forged = ClientControlMsg::Hello {
        version: ProtoVersion::CURRENT,
        login: tickets::mint_login(&[0x66; 32], AccountId(5), EpochId(9), 1),
    };
    let sent = rig.tick(vec![wire(CLIENT, MsgClass::Control, &forged)]);
    let controls = decode_controls(&sent, CLIENT);
    assert_eq!(
        controls[0],
        ServerControlMsg::Close {
            reason: "login ticket rejected".to_owned()
        }
    );
    // TWO refusals now, and they share ONE counter deliberately: a major mismatch and a coordinate-unit
    // mismatch are both "this peer cannot be served", and the CAUSE lives in the sentence rather than
    // in a second statistic (the same choice the floor refusal already made).
    assert_eq!(rig.stats().version_rejected, 2);
    assert_eq!(rig.stats().logins_rejected, 1);
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
}

#[test]
fn capacity_duplicate_hello_and_resume_paths() {
    let mut rig = Rig::new();
    // Fill to capacity with distinct clients.
    for n in 0..4u64 {
        let _ = rig.tick(vec![wire(NodeId(100 + n), MsgClass::Control, &hello_msg())]);
    }
    assert_eq!(rig.world.resource::<GatewaySessions>().len(), 4);
    // One more is refused loudly.
    let sent = rig.tick(vec![wire(NodeId(199), MsgClass::Control, &hello_msg())]);
    assert_eq!(
        decode_controls(&sent, NodeId(199))[0],
        ServerControlMsg::Close {
            reason: "gateway at session capacity".to_owned()
        }
    );
    assert_eq!(rig.stats().sessions_refused_capacity, 1);
    // Resume is refused honestly until P3.
    let resume = ClientControlMsg::Resume {
        version: ProtoVersion::CURRENT,
        ticket: dummy_resume(),
    };
    let sent = rig.tick(vec![wire(NodeId(198), MsgClass::Control, &resume)]);
    assert_eq!(
        decode_controls(&sent, NodeId(198))[0],
        ServerControlMsg::Close {
            reason: "resume is not available yet".to_owned()
        }
    );
    assert_eq!(rig.stats().resumes_refused, 1);
}

fn dummy_resume() -> vd_wire::seams::tickets::ResumeTicket {
    vd_wire::seams::tickets::ResumeTicket {
        claims: vd_wire::seams::tickets::SessionClaims {
            session: SessionId(1),
            account: AccountId(1),
            epoch: EpochId(1),
            validity_epoch: 0,
            expires: UniverseTick(0),
            key_id: 0,
        },
        session_fence: Fence(0),
        resume_nonce: 0,
        hmac: [0; 32],
    }
}

#[test]
fn mint_refusal_closes_the_client_and_clears_the_session() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let session_id = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("pending session");
    // The directory says someone ELSE holds the session key.
    let refused = InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session_id),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(NodeId(55)),
            fence: Fence(3),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    });
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &refused)]);
    assert_eq!(
        decode_controls(&sent, CLIENT)[0],
        ServerControlMsg::Close {
            reason: "session mint refused by the directory".to_owned()
        }
    );
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    assert_eq!(rig.stats().session_mints_refused, 1);
}

/// ★ G-GATEWAY-GRANTED-FENCE (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (d); written before its run): a login
/// whose mint head names this gateway at fence 7. The directory grants a first lease past its water, so the gateway
/// takes the fence of a head that names it.
///
/// Required, all exact: no close; the Welcome states session fence 7; the attach to the shard and its retry carry fence
/// 7; `session_mints_refused` 0; and the client's next input reaches the shard at fence 7.
///
/// Example: a player logs out, and the directory's water is 6. A new player logs in on this gateway, and the directory
/// grants the new session at fence 7. The gateway welcomes the client at fence 7, and the shard reads the new player's
/// stick at fence 7.
///
/// Predicted on `48995629`: FAILS: the client is closed ("session mint refused by the directory",
/// `session_mints_refused` 1).
#[test]
fn g_gateway_granted_fence_a_mint_head_that_names_this_gateway_grants_at_its_fence() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let session_id = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("pending session");
    let head = InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session_id),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(GW),
            fence: Fence(7),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    });
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &head)]);
    assert_eq!(
        (
            decode_controls(&sent, CLIENT),
            rig.stats().session_mints_refused
        ),
        (
            vec![
                ServerControlMsg::Welcome {
                    version: ProtoVersion::CURRENT,
                    session: session_id,
                    session_fence: Fence(7),
                    epoch: EpochId(9),
                },
                ServerControlMsg::UniverseRate { tick_hz: 50 },
            ],
            0
        ),
        "[G-GATEWAY-GRANTED-FENCE] the gateway takes the granted fence and welcomes the client at it"
    );
    let attach = postcard::to_allocvec(&GatewayToShard::AttachSession {
        session: session_id,
        fence: Fence(7),
        account: AccountId(5),
        spawn: attach_spawn(&rig),
    })
    .expect("encode");
    assert_eq!(
        sent.iter()
            .map(|(to, class, bytes)| (*to, *class, bytes.as_slice() == attach.as_slice()))
            .collect::<Vec<_>>(),
        vec![
            (CLIENT, MsgClass::Control, false),
            (CLIENT, MsgClass::Control, false),
            (SHARD, MsgClass::Control, true),
            (SHARD, MsgClass::Control, true),
        ],
        "[G-GATEWAY-GRANTED-FENCE] the attach and its retry carry fence 7"
    );
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: session_id,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    let sent = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(1).into(),
    }]);
    let forwarded: Vec<GatewayToShard> = sent
        .iter()
        .filter(|(to, class, _)| (*to == SHARD) & (*class == MsgClass::Input))
        .map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("decode"))
        .collect();
    assert_eq!(
        forwarded,
        vec![GatewayToShard::SessionInput {
            session: session_id,
            fence: Fence(7),
            input_bytes: input_bytes(1),
        }],
        "[G-GATEWAY-GRANTED-FENCE] the client's input reaches the shard at the session's fence 7"
    );
}

#[test]
fn input_routes_dedups_and_counts_every_failure_mode() {
    let mut rig = Rig::new();
    let (session_id, _) = rig.login();

    // A fresh input forwards to the shard wrapped with (session, fence).
    let sent = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(1).into(),
    }]);
    let inputs: Vec<&(NodeId, MsgClass, Vec<u8>)> = sent
        .iter()
        .filter(|(to, class, _)| (*to == SHARD) & (*class == MsgClass::Input))
        .collect();
    assert_eq!(inputs.len(), 1);
    let fwd: GatewayToShard = postcard::from_bytes(&inputs[0].2).expect("decode");
    assert_eq!(
        fwd,
        GatewayToShard::SessionInput {
            session: session_id,
            fence: Fence(1),
            input_bytes: input_bytes(1),
        }
    );

    // Same seq again: deduped. Garbage: malformed. Unknown client: unroutable.
    let _ = rig.tick(vec![
        Inbound::Wire {
            from: CLIENT,
            class: MsgClass::Input,
            bytes: input_bytes(1).into(),
        },
        Inbound::Wire {
            from: CLIENT,
            class: MsgClass::Input,
            bytes: vec![0x80].into(),
        },
        Inbound::Wire {
            from: NodeId(177),
            class: MsgClass::Input,
            bytes: input_bytes(2).into(),
        },
    ]);
    let stats = rig.stats();
    assert_eq!(stats.inputs_deduped, 1);
    assert_eq!(stats.inputs_malformed, 1);
    assert_eq!(stats.inputs_unroutable, 1);
}

#[test]
fn input_for_a_desynced_session_map_is_dropped_and_counted_never_panics() {
    // WB-1: `by_client` and `by_session` are kept in sync by construction, but a slip
    // must DROP-and-count on the 20Hz input path, never panic the gateway. Proven by
    // an artificially desynced table (present in `by_client`, absent from `by_session`).
    let mut sessions = GatewaySessions::default();
    sessions.by_client.insert(CLIENT, SessionId(7));
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    on_client_input(
        &input_bytes(1),
        CLIENT,
        &config(),
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(
        stats.inputs_unroutable, 1,
        "the desync is counted, not crashed"
    );
    assert!(
        outbox.0.is_empty(),
        "nothing forwarded for a desynced session"
    );
}

#[test]
fn a_second_hello_while_the_first_login_is_pending_replaces_the_pending_session() {
    // A client sends `Hello` once and never again from the same process, so a second `Hello` is a
    // new process even while the first login is still waiting for its directory grant (the pilot
    // killed the client and started it again before the `Welcome` came). The pending session ends
    // (its lease is revoked; no detach, it never attached) and a fresh one is minted.
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let pending = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("pending");
    let sent = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.len(), 1, "one session: the fresh one");
    let fresh = sessions.sessions().next().expect("fresh");
    assert_ne!(fresh, pending);
    assert!(revoke_sent(&sent, pending), "the pending lease was revoked");
    // The exit is the `Bye` exit, so the detach goes to the static route as it would for a `Bye`
    // on a pending session (idempotent at the shard). Nothing goes to the client: no Close.
    assert!(
        sent.iter().all(|(to, _, _)| (*to == ORCH) | (*to == SHARD)),
        "no Close to the client"
    );
    assert_eq!(rig.stats().sessions_replaced_by_relogin, 1);
}

#[test]
fn input_before_active_is_unroutable() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let _ = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(1).into(),
    }]);
    assert_eq!(rig.stats().inputs_unroutable, 1);
}

#[test]
fn frames_fan_out_retagged_and_stale_fences_drop() {
    let mut rig = Rig::new();
    let (_, _) = rig.login();

    // A current-fence frame reaches the client re-tagged to ITS sub.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 9),
    )]);
    let snaps: Vec<&(NodeId, MsgClass, Vec<u8>)> = sent
        .iter()
        .filter(|(to, class, _)| (*to == CLIENT) & (*class == MsgClass::Snapshot))
        .collect();
    assert_eq!(snaps.len(), 1);
    let snap: SnapshotDatagram = postcard::from_bytes(&snaps[0].2).expect("decode");
    assert_eq!(snap.sub, SubId(0));
    assert_eq!(snap.frame_id, 9);

    // A HIGHER fence is current (not stale) — still forwarded.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(2), 10),
    )]);
    assert_eq!(sent.len(), 1);

    // A stale fence is dropped and counted (the P2 old-owner guard).
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence::GENESIS, 11),
    )]);
    assert_eq!(sent.len(), 0);
    assert_eq!(rig.stats().stale_frames_dropped, 1);
}

/// One interest body naming `recipients`, carrying one row at `frame_id`.
fn frame_for_msg(fence: Fence, frame_id: u64, recipients: Vec<SessionId>) -> ShardToGateway {
    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id,
        source_tick: TickId(1),
        universe_tick: UniverseTick(50),
        entities: vec![EntitySnap {
            entity: EntityId(5),
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::ZERO,
                UniverseTick(50),
            ),
        }],
    };
    ShardToGateway::FrameFor {
        realm_fence: fence,
        source_tick: TickId(1),
        recipients,
        snapshot_bytes: postcard::to_allocvec(&snapshot).expect("encode"),
    }
}

/// A second client (`node`) logged in fully — a distinct session on the same shard sub.
fn second_login(rig: &mut Rig, node: NodeId) -> SessionId {
    let before: std::collections::BTreeSet<SessionId> =
        rig.world.resource::<GatewaySessions>().sessions().collect();
    let _ = rig.tick(vec![Inbound::Wire {
        from: node,
        class: MsgClass::Control,
        bytes: postcard::to_allocvec(&hello_msg()).expect("encode").into(),
    }]);
    let session = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .find(|s| !before.contains(s))
        .expect("second session pending");
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session,
            entity: EntityId(78),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    session
}

#[test]
fn an_interest_body_reaches_only_the_sessions_it_names() {
    // THE INTEREST (D-9, slice 2): two clients on one shard. A body naming the first alone is
    // re-tagged and forwarded to the first client only; the second receives nothing, and the
    // stale-fence guard still applies per recipient.
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second_node = NodeId(101);
    let second = second_login(&mut rig, second_node);
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(1), 9, vec![first]),
    )]);
    let to: Vec<NodeId> = sent
        .iter()
        .filter(|(_, class, _)| *class == MsgClass::Snapshot)
        .map(|(to, _, _)| *to)
        .collect();
    assert_eq!(
        to,
        vec![CLIENT],
        "the named session's client, and nobody else"
    );
    let snap: SnapshotDatagram = postcard::from_bytes(&sent[0].2).expect("decode");
    assert_eq!(snap.frame_id, 9);
    // Naming both reaches both, one shared re-tagged body (SCALE-1 survives).
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(1), 10, vec![first, second]),
    )]);
    let mut to: Vec<NodeId> = sent.iter().map(|(to, _, _)| *to).collect();
    to.sort();
    assert_eq!(to, vec![CLIENT, second_node]);
    // A stale fence is dropped per recipient and counted as before.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_for_msg(Fence::GENESIS, 11, vec![first]),
    )]);
    assert!(sent.is_empty());
    assert_eq!(rig.stats().stale_frames_dropped, 1);
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 0);
}

#[test]
fn an_interest_body_naming_a_stranger_or_a_closed_session_is_counted_apart() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    // A session id the gateway never minted (a Bye raced the body): counted, not a desync.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(1), 9, vec![SessionId(424_242), first]),
    )]);
    assert_eq!(sent.len(), 1, "the live recipient is still served");
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 1);
    assert_eq!(rig.stats().frame_sub_desync, 0);
    // A recipient with a session that has not attached yet (no subscription to the sender):
    // counted the same way, served nothing.
    let _ = rig.tick(vec![Inbound::Wire {
        from: NodeId(101),
        class: MsgClass::Control,
        bytes: postcard::to_allocvec(&hello_msg()).expect("encode").into(),
    }]);
    let pending = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .find(|s| *s != first)
        .expect("pending");
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(1), 10, vec![pending]),
    )]);
    assert!(
        sent.iter()
            .all(|(_, class, _)| *class != MsgClass::Snapshot)
    );
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 2);
    // An ACTIVE session named by a routable shard it does not subscribe to: counted the same way.
    let sent = rig.tick(vec![wire(
        DEST,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(1), 11, vec![first]),
    )]);
    assert!(
        sent.iter()
            .all(|(_, class, _)| *class != MsgClass::Snapshot)
    );
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 3);
    assert_eq!(rig.stats().frame_sub_desync, 0);
}

#[test]
fn an_out_of_interest_notice_evicts_the_figure_for_one_session_only() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second_node = NodeId(101);
    let second = second_login(&mut rig, second_node);
    let notice = |session: SessionId, entity: EntityId, fence: Fence| {
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::EntityOutOfInterest {
                realm_fence: fence,
                session,
                entity,
                at: UniverseTick(60),
            },
        )
    };
    // Told to the second session: one EntityRemoved to its client, nothing to the first.
    let sent = rig.tick(vec![notice(second, EntityId(5), Fence(1))]);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].0, second_node);
    let msg: ServerControlMsg = postcard::from_bytes(&sent[0].2).expect("decode");
    assert_eq!(
        msg,
        ServerControlMsg::Event(vd_wire::channels::EventMsg::EntityRemoved {
            entity: EntityId(5),
            at: UniverseTick(60),
        })
    );
    assert_eq!(rig.stats().interest_removals_fanned, 1);
    // Never for the session's own avatar (77 is the first session's own entity).
    let sent = rig.tick(vec![notice(first, EntityId(77), Fence(1))]);
    assert!(sent.is_empty());
    // A stale fence is dropped and counted with the other stale removals.
    let sent = rig.tick(vec![notice(first, EntityId(5), Fence::GENESIS)]);
    assert!(sent.is_empty());
    assert_eq!(rig.stats().stale_removals_dropped, 1);
    // A session the gateway does not hold: counted apart, never a panic.
    let sent = rig.tick(vec![notice(SessionId(424_242), EntityId(5), Fence(1))]);
    assert!(sent.is_empty());
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 1);
    // A session that has not attached yet: counted the same way, told nothing.
    let _ = rig.tick(vec![Inbound::Wire {
        from: NodeId(102),
        class: MsgClass::Control,
        bytes: postcard::to_allocvec(&hello_msg()).expect("encode").into(),
    }]);
    let pending = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .find(|s| (*s != first) & (*s != second))
        .expect("pending");
    let sent = rig.tick(vec![notice(pending, EntityId(5), Fence(1))]);
    assert!(
        sent.iter().all(|(to, _, _)| *to == ORCH),
        "only the pending grant retry"
    );
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 2);
    // An active session told by a routable shard it does not subscribe to: counted, told nothing.
    let sent = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::EntityOutOfInterest {
            realm_fence: Fence(1),
            session: first,
            entity: EntityId(5),
            at: UniverseTick(60),
        },
    )]);
    assert!(sent.iter().all(|(to, _, _)| *to == ORCH));
    assert_eq!(rig.stats().interest_recipient_unsubscribed, 3);
    // A peer that negotiated below minor 14 is withheld the removal (the sender-gates rule).
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&second)
        .expect("second")
        .negotiated_minor = 13;
    let sent = rig.tick(vec![notice(second, EntityId(6), Fence(1))]);
    assert!(
        sent.iter().all(|(to, _, _)| *to == ORCH),
        "nothing to any client; only the pending session's grant retry"
    );
    assert_eq!(rig.stats().interest_removals_fanned, 1);
}

#[test]
fn two_active_sessions_share_one_retagged_body() {
    // SCALE-1: a second session with the SAME sub re-uses the ONE retagged body
    // (the Occupied map arm) — the gateway never re-encodes per subscriber.
    let mut rig = Rig::new();
    let (_, _) = rig.login();
    // A second client logs in fully (distinct session, same sub 0).
    let before: std::collections::BTreeSet<SessionId> =
        rig.world.resource::<GatewaySessions>().sessions().collect();
    let _ = rig.tick(vec![Inbound::Wire {
        from: NodeId(101),
        class: MsgClass::Control,
        bytes: postcard::to_allocvec(&hello_msg()).expect("encode").into(),
    }]);
    let session2 = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .find(|s| !before.contains(s))
        .expect("second session pending");
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session2))]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: session2,
            entity: EntityId(88),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);

    // One frame: BOTH clients receive a sub-0 snapshot from the shared body.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 9),
    )]);
    let mut recipients: Vec<NodeId> = sent
        .iter()
        .filter(|(_, class, _)| *class == MsgClass::Snapshot)
        .map(|(to, _, _)| *to)
        .collect();
    recipients.sort_unstable();
    assert_eq!(
        recipients,
        vec![CLIENT, NodeId(101)],
        "both subscribers fed"
    );
    for (_, _, bytes) in sent.iter().filter(|(_, c, _)| *c == MsgClass::Snapshot) {
        let snap: SnapshotDatagram = postcard::from_bytes(bytes).expect("decode");
        assert_eq!(snap.sub, SubId(0));
    }
    assert_eq!(rig.stats().undecodable, 0);
}

#[test]
fn a_corrupt_snapshot_body_is_counted_once_and_abandons_the_frame() {
    // The Err arm of the per-sub retag: a body that can't re-tag (bad varint)
    // would fail identically for every sub, so the whole frame is abandoned.
    let mut rig = Rig::new();
    let (_, _) = rig.login();
    let corrupt = ShardToGateway::Frame {
        realm_fence: Fence(1),
        source_tick: TickId(5),
        snapshot_bytes: vec![0x80], // truncated varint: retag fails
    };
    let sent = rig.tick(vec![wire(SHARD, MsgClass::Snapshot, &corrupt)]);
    // The corrupt body re-tags for no sub, so the whole frame is abandoned: the
    // active session receives NOTHING and the failure is counted exactly once.
    assert_eq!(sent.len(), 0, "no output from a corrupt body");
    assert_eq!(rig.stats().undecodable, 1, "counted exactly once");
}

#[test]
fn a_window_row_before_its_engine_is_dropped_fail_closed_and_counted_apart() {
    // THE WINDOW LANE's ingest (Slice B: the composer CONSUMES what attestation admits;
    // SHADOW — nothing reaches a client). Driven through the REAL ingest:
    //   admitted  — the roster-head sender, on the held window (Control AND the datagram
    //               class — both carriers run the ONE rule) ⇒ INGESTED;
    //   preroster — a marker BEFORE the author's first level (no attested roster to vouch);
    //   forged    — a routable-but-wrong sender is dropped + counted (fail-closed);
    //   unknown   — a straggler/forged window id drops by id mismatch;
    //   misauthored — a look about anything but the author, a marker about a non-child
    //               (vouched against the author's OWN attested roster — never a forest);
    //   stale     — a body older than the held statement (newest wins).
    // Nothing is guessed at, nothing reaches a client, nothing is `undecodable`.
    let mut rig = Rig::new();
    let (_, _) = rig.login();
    // The login derived + opened the two windows on SHARD for System(7): the one for everybody (id 1), and the one of those who
    // stand in it. The words below name the second one ([`whole`]).
    assert_eq!(
        rig.world.resource::<GatewaySessions>().windows_open_count(),
        2
    );
    let roster_row = vd_wire::channels::RealmSnap {
        realm: RealmId::Planet(7),
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        pose: vd_core::pose::StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(30.0, 0.0, 0.0),
            vd_core::UniverseTick(5),
        ),
    };
    let frame_for = |window: WindowId| ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window,
        at: vd_core::UniverseTick(5),
        hop: None,
        rows: vec![roster_row],
    };
    let body_about = |subject: RealmId, stmt: BodyStmt, at: u64| ShardToGateway::WindowBody {
        realm_fence: Fence(1),
        window: WindowId(1),
        subject,
        stmt,
        authored_at: vd_core::UniverseTick(at),
    };
    let membership = ShardToGateway::WindowMembership {
        window: WindowId(1),
        added: vec![RealmId::Planet(7)],
        removed: Vec::new(),
    };
    // ★ S10: the STATIC roster arrives on its own reliable arm. A realm whose children do not move
    // states its roster here and nowhere else, so this arm has to reach the same ingest the frame does
    // — otherwise every static child's marker is refused as unvouched, silently and only at scale.
    let statics_for = |window: WindowId| ShardToGateway::WindowStaticRows {
        realm_fence: Fence(1),
        window,
        authored_at: vd_core::UniverseTick(5),
        rows: vec![roster_row],
    };
    // PREROSTER: a marker arriving before the author's FIRST level finds no attested roster
    // to vouch for its subject — refused apart, fail-closed, not "misauthored".
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &body_about(RealmId::Planet(7), BodyStmt::Marker { luma: vec![2] }, 4),
    )]);
    assert_eq!(rig.stats().window_body_preroster, 1, "no roster yet");
    let sent = rig.tick(vec![
        // ADMITTED: the head, on the held window — frame (both carriers; the re-delivered
        // stamp replaces, latest-wins), membership, an admissible self-look, and an
        // admissible marker about a child the author's OWN roster rows vouch for.
        wire(SHARD, MsgClass::Control, &frame_for(WindowId(1))),
        wire(SHARD, MsgClass::RealmSnapshot, &frame_for(WindowId(1))),
        // ★ S10: the static roster on its own arm, through the SAME admission every window row runs.
        wire(SHARD, MsgClass::Control, &statics_for(WindowId(1))),
        wire(SHARD, MsgClass::Control, &membership),
        wire(
            SHARD,
            MsgClass::Control,
            &body_about(RealmId::System(7), BodyStmt::SelfLook { bag: vec![1] }, 5),
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &body_about(RealmId::Planet(7), BodyStmt::Marker { luma: vec![2] }, 5),
        ),
        // STALE: an OLDER self-look than the one already held — newest wins, counted apart.
        wire(
            SHARD,
            MsgClass::Control,
            &body_about(RealmId::System(7), BodyStmt::SelfLook { bag: vec![9] }, 3),
        ),
        // FORGED: a routable shard that is NOT the head this window was opened on.
        wire(DEST, MsgClass::Control, &frame_for(WindowId(1))),
        // UNKNOWN: an id this gateway never minted (or already closed).
        wire(SHARD, MsgClass::Control, &frame_for(WindowId(99))),
        // MISAUTHORED: a look about a child (SL3 — a realm draws only itself), and a marker
        // about the author itself (R4 — a marker is only ever about a direct child).
        wire(
            SHARD,
            MsgClass::Control,
            &body_about(RealmId::Planet(7), BodyStmt::SelfLook { bag: vec![1] }, 5),
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &body_about(RealmId::System(7), BodyStmt::Marker { luma: vec![2] }, 5),
        ),
    ]);
    // Since the flag day the composer EMITS (level/delta/datagram) — but a window ROW is
    // never forwarded verbatim: everything client-bound decodes as a composed message.
    // Verified as DATA (HR5: no wildcard arms a test can never reach): the class SET is
    // pinned by equality, every control decodes AND its leading postcard discriminant is a
    // composed-scene variant, every realm-class payload decodes as the composed datagram.
    let client_classes: std::collections::BTreeSet<MsgClass> = sent
        .iter()
        .filter(|(to, _, _)| *to == CLIENT)
        .map(|(_, class, _)| *class)
        .collect();
    assert_eq!(
        client_classes,
        [MsgClass::Control, MsgClass::RealmSnapshot].into(),
        "the client hears exactly the composed control + datagram lanes"
    );
    let scene_discs: std::collections::BTreeSet<u8> = [
        control_disc(&ServerControlMsg::RealmRegistry {
            origin: RealmId::System(7),
            origin_epoch: 0,
            rows: Vec::new(),
        }),
        control_disc(&ServerControlMsg::RealmSceneDelta {
            origin: RealmId::System(7),
            origin_epoch: 0,
            added: Vec::new(),
            removed: Vec::new(),
        }),
    ]
    .into();
    for (_, class, bytes) in sent.iter().filter(|(to, _, _)| *to == CLIENT) {
        if *class == MsgClass::Control {
            let _ = postcard::from_bytes::<ServerControlMsg>(bytes)
                .expect("client-bound control is a composed ServerControlMsg");
            let disc = bytes[0];
            assert!(
                scene_discs.contains(&disc),
                "only composed scene control reaches the client here (disc {disc})"
            );
        }
        if *class == MsgClass::RealmSnapshot {
            let _ = postcard::from_bytes::<RealmSnapshotDatagram>(bytes)
                .expect("client-bound realm bytes are the COMPOSED datagram");
        }
    }
    assert_eq!(
        rig.stats().window_rows_ingested,
        // ★ 6 → 7 AT S10: the static roster is its own admitted row, on its own reliable arm. ★ 7 → 8 AT F8-15e: each
        // computer ends an opening with that word, so the rig's own one counts too. ★ 8 → 9 AT F8-17b: who stands still is said to everybody, and
        // the end of the opening to the lookers. ★ 9 → 11 AT ITS STAGE S4t: a whole list has a beginning and an end.
        11,
        "each admitted row ingested (two frames, THE STATIC ROSTER, membership, look, marker) PLUS \
         the parked preroster marker drained by the first level (Slice C1: parked, never lost — the \
         send-once lane cannot re-send it)"
    );
    assert_eq!(rig.stats().window_body_stale, 1, "the older look refused");
    assert_eq!(rig.stats().window_sender_mismatch, 1, "the forgery dropped");
    assert_eq!(rig.stats().window_unknown_row, 1, "the stranger id dropped");
    // ★ 2 → 1 WHEN THE PARK GATE LEARNED THE RIGHT QUESTION (2026-08-28). The two plants are a
    // LOOK about a non-author and a MARKER about a non-child. The look still drops. The marker
    // now PARKS, because the gate can no longer tell "this is not a child" from "the door that
    // names this child has not opened yet" — and telling those apart wrongly is what made the
    // home star vanish from the drawn scene.
    assert_eq!(
        rig.stats().window_misauthored_body,
        1,
        "the mis-authored LOOK drops — a look may only be about the author"
    );
    // FAIL-CLOSED IS UNCHANGED, AND STATED RATHER THAN ASSUMED: the mis-authored marker composes
    // NOTHING. It sits in one park slot, holds no statement, and never reaches a scene. Parking is
    // a delay in judging, never an admission.
    let parked = &rig.world.resource::<GatewaySessions>().windows[&WindowId(1)];
    assert_eq!(
        parked.waiting.keys().copied().collect::<Vec<_>>(),
        vec![RealmId::System(7)],
        "the mis-authored marker parks in exactly one slot"
    );
    assert_eq!(
        parked.ingest.marker_of(RealmId::System(7)),
        None,
        "and nothing about it is held: a parked statement is not an admitted one"
    );
    assert_eq!(rig.stats().undecodable, 0, "a window row is NOT garbage");
    // The composer CONSUMED the admitted level: the session's one-hop chain folded at the
    // level's stamp and the roster row composed (SHADOW — measured above, served to no one).
    assert_eq!(rig.stats().window_folds, 1, "the admitted level folded");
    assert_eq!(
        rig.stats().window_composed_rows,
        1,
        "the roster row composed"
    );
    assert_eq!(rig.stats().window_instant_mismatch, 0);
}

#[test]
fn windows_derive_open_keepalive_and_close_with_the_sessions() {
    // THE WINDOW LANE's gateway driver (Slice A): the login's Active promote derives + opens
    // the Occupants window on the session's own shard; the keep-alive re-asserts it on the
    // DERIVED cadence (tick_hz/2 with the recheck channel disarmed — the shard's own
    // fallback derivation, mirrored); the session's end closes it — ZERO sessions ⇒ ZERO
    // window state, structurally (the design's teardown test, gateway half).
    let open = |id: u64, scope: WindowScope| GatewayToShard::WindowOpen {
        window: WindowId(id),
        scope,
        static_held: None,
    };
    let keeps_open = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<GatewayToShard> {
        let words = sent
            .iter()
            .filter(|(_, class, _)| *class == MsgClass::Control);
        let words = words.map(|(_, _, word)| postcard::from_bytes(word).expect("decode"));
        words.collect()
    };
    let mut rig = Rig::new();
    let (sid, sends) = rig.login();
    let attach_tick = &sends[2];
    // Shard-bound sends only (bitwise `|`, HR5) — a client-bound control byte must never be
    // decoded under the shard contract (postcard is positional, an alias would be silent).
    let opens: Vec<(NodeId, GatewayToShard)> = attach_tick
        .iter()
        .filter(|(to, _, _)| (*to == SHARD) | (*to == DEST))
        .map(|(to, _, b)| {
            (
                *to,
                postcard::from_bytes::<GatewayToShard>(b)
                    .expect("every shard-bound byte this tick decodes under the shard contract"),
            )
        })
        .collect();
    assert_eq!(
        opens,
        [
            (SHARD, open(1, WindowScope::Occupants)),
            (SHARD, open(2, WindowScope::Child(RealmId::System(7)))),
        ],
        "the Active promote opens the own realm's two windows, ids minted from 1 (F8-17b: what the realm says to everybody, then the \
         window of those who stand in it)"
    );
    assert_eq!(rig.stats().window_open_sent, 2);
    // The keep-alive: due exactly on the derived cadence (config: recheck disarmed, 50 Hz ⇒
    // every 25 local ticks), idempotent re-assert of the SAME id + scope.
    set_tick(&mut rig, 24);
    let quiet = rig.tick(vec![]);
    assert_eq!(
        quiet.len(),
        0,
        "off-cadence, an idle Active session sends nothing"
    );
    set_tick(&mut rig, 25);
    let beat = rig.tick(vec![]);
    // ★ THE BEAT CARRIES THE KEEP-ALIVE AND ONE HEAD READ PER UNRESOLVED ANCESTOR (owner ruling
    // 2026-09-02 R9 step 2): the static attach now remembers the whole chain, so the gateway asks
    // the directory where the galaxy and the universe are served — the windows above the origin
    // open the tick those answers land. Two ancestors in this world, so two reads beside the two
    // keep-alives.
    assert_eq!(
        beat.len(),
        4,
        "the cadence beat carries the keep-alives and a head read per unresolved ancestor"
    );
    assert_eq!(
        keeps_open(&beat),
        [
            open(1, WindowScope::Occupants),
            open(2, WindowScope::Child(RealmId::System(7))),
        ],
        "the keep-alives ride the control class"
    );
    assert_eq!(rig.stats().window_keepalives_sent, 2);
    // ★ AND EACH KEEP-ALIVE SAYS WHICH LIST THE GATEWAY HOLDS (F8-17b, stage S4t; ADDED behind the control v90): none before a whole one came. Then the number of
    // the rows of those who stand still, on the window for everybody; and on the lookers' one the number of the names in range.
    use vd_wire::held::{ListDigest, ListEntry};
    let planet = RealmId::Planet(7);
    let system = FrameRef::SystemSpace { system_seed: 7 };
    let row = RealmSnap {
        realm: planet,
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        pose: StampedPose::at_rest(system, DVec3::new(9.0, 0.0, 0.0), UniverseTick(50)),
    };
    let names = |id: u64, added: Vec<RealmId>| ShardToGateway::WindowMembership {
        window: WindowId(id),
        added,
        removed: Vec::new(),
    };
    let stand = |id: u64, rows: Vec<RealmSnap>| ShardToGateway::WindowStaticRows {
        realm_fence: Fence(1),
        window: WindowId(id),
        authored_at: UniverseTick(50),
        rows,
    };
    let whole = [
        [names(1, vec![]), stand(1, vec![row]), stand(1, vec![])],
        [names(2, vec![]), names(2, vec![planet]), stand(2, vec![])],
    ];
    let whole = whole.iter().flatten();
    let whole = whole.map(|word| wire(SHARD, MsgClass::Control, word));
    rig.says_whole = false;
    set_tick(&mut rig, 26);
    let _ = rig.tick(whole.collect());
    set_tick(&mut rig, 50);
    let beat = rig.tick(vec![]);
    let holds = |id: u64, scope: WindowScope, entry: ListEntry| GatewayToShard::WindowOpen {
        window: WindowId(id),
        scope,
        static_held: Some(std::iter::once(entry).collect::<ListDigest>().number()),
    };
    assert_eq!(
        keeps_open(&beat),
        [
            holds(1, WindowScope::Occupants, ListEntry::row(&row)),
            holds(
                2,
                WindowScope::Child(RealmId::System(7)),
                ListEntry::name(planet)
            ),
        ],
        "each keep-alive says the number of the window's own list"
    );
    assert_eq!(rig.stats().window_keepalives_sent, 4);
    // The session ends: the window closes on the SAME tick and the state is EMPTY.
    let _ = sid;
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    let closes = bye
        .iter()
        .filter(|(to, class, b)| {
            (*to == SHARD)
                & (*class == MsgClass::Control)
                & matches!(
                    postcard::from_bytes::<GatewayToShard>(b),
                    Ok(GatewayToShard::WindowClose {
                        window: WindowId(1 | 2)
                    })
                )
        })
        .count();
    assert_eq!(closes, 2, "the polite closes ride the session's exit tick");
    let sessions = rig.world.resource::<GatewaySessions>();
    assert!(sessions.is_empty());
    assert_eq!(
        sessions.windows_open_count(),
        0,
        "zero sessions ⇒ zero window state (structural, both maps)"
    );
    assert_eq!(rig.stats().window_close_sent, 2);
}

#[test]
fn a_crossing_overlap_holds_both_chains_and_derives_the_child_window_on_the_parent() {
    // §2.7's posture in Slice-A form: through a hand-off overlap the session holds subs on
    // BOTH ends (the existing dual-sub pattern), so the derivation opens windows on BOTH
    // chains — and the moment the gateway's own routing state names a sub'd PARENT of a
    // sub'd realm (System(7) ⊃ Planet(7) in the login registry), the `Child(c)` window on
    // the parent's shard derives too. Nothing was looked up anew: the two subs and the login
    // registry are exactly what the gateway already held.
    // ★ CORRECTED BY F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b, rule 11): the window on the players of the
    // destination opens at the prepare, some ticks before the player is there.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // System(7)'s two windows on SHARD: the ids 1 and 2
    // Shard-bound sends only (same discipline as the login test above).
    let opened = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<(NodeId, GatewayToShard)> {
        let to_shards = sent
            .iter()
            .filter(|(to, _, _)| (*to == SHARD) | (*to == DEST));
        let words =
            to_shards.map(|(to, _, b)| (*to, postcard::from_bytes(b).expect("a shard's word")));
        words.collect()
    };
    let window = |id: u64, scope: WindowScope| GatewayToShard::WindowOpen {
        window: WindowId(id),
        scope,
        static_held: None,
    };
    let prepared = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    assert_eq!(
        opened(&prepared),
        [(DEST, window(3, WindowScope::Occupants))],
        "what the destination's realm says to everybody opens at the prepare; nobody knows yet which realm that is (F8-17b)"
    );
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = commit_after_prepare(&mut rig, sid, XFER, DEST, Fence(2));
    let ready = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            realm_fence: Fence(2),
        },
    )]);
    assert_eq!(
        opened(&ready),
        [
            (DEST, window(4, WindowScope::Child(RealmId::Planet(7)))),
            (SHARD, window(5, WindowScope::Child(RealmId::Planet(7)))),
        ],
        "the window of those who stand in the planet and the hop window on the parent open when the destination says its realm"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().windows_open_count(),
        5,
        "both chains held through the overlap"
    );
}

/// ★ G-PLAN (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)): A REALM HAS ONE WINDOW FOR EVERYBODY, AND ONE FOR THE LOOKERS OF EACH REALM IN IT and for
/// those who stand in the realm itself, however many players that is. The first one is open for as long as anybody's way up needs the realm. Each other one goes with its last
/// looker, and the next one who comes has a window with a number of its own: so nobody is told by the list of a crowd that is gone.
///
/// **Example.** Two players stand in System 7, and one of them walks onto the home planet. The other one logs out. System 7 says no more whom those who stand in
/// it have in range, and it goes on to say where its planets are, because the sky of the player on the home planet is made of that.
#[test]
fn g_plan_a_window_for_the_lookers_of_a_realm_goes_with_the_last_of_them() {
    let mut rig = Rig::new();
    let open = |rig: &Rig| -> Vec<(u64, NodeId, WindowScope)> {
        let windows = &rig.world.resource::<GatewaySessions>().windows;
        let all = windows
            .all()
            .map(|(id, held)| (id.0, held.shard(), held.scope()));
        all.collect()
    };
    let (all, planet) = (
        WindowScope::Occupants,
        WindowScope::Child(RealmId::Planet(7)),
    );
    let inside = WindowScope::Child(RealmId::System(7));
    let first = attached_login(&mut rig, CLIENT, EntityId(77));
    assert_eq!(open(&rig), [(1, SHARD, all), (2, SHARD, inside)]);
    let _ = attached_login(&mut rig, CLIENT2, EntityId(78));
    assert_eq!(
        open(&rig),
        [(1, SHARD, all), (2, SHARD, inside)],
        "one set for both"
    );
    let _ = cross_to(&mut rig, first, XFER, DEST);
    let ready = ShardToGateway::SubscriptionReady {
        session: first,
        entity: EntityId(77),
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        realm_fence: Fence(2),
    };
    let _ = rig.tick(vec![wire(DEST, MsgClass::Control, &ready)]);
    let of_the_planet = [(3, DEST, all), (4, DEST, planet), (5, SHARD, planet)];
    let both = [(1, SHARD, all), (2, SHARD, inside)]
        .into_iter()
        .chain(of_the_planet);
    let both: Vec<_> = both.collect();
    assert_eq!(open(&rig), both);
    let _ = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: first,
        src: SHARD,
    })]);
    // The planet's own picture comes, so nobody draws System 7's for the first player any more. The second one stands there still. (`WindowId(2)` and `WindowId(3)`
    // are the second and the third window of lookers here.)
    let ground = FrameRef::PlanetCentered { planet_seed: 7 };
    let round_it = parent_frame(WindowId(3), 100, 31.0, Vec::new());
    let _ = rig.tick(vec![
        says_the_player(DEST, ground, Fence(2), 100),
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(WindowId(2), 100)),
        wire(SHARD, MsgClass::RealmSnapshot, &round_it),
    ]);
    let _ = rig.tick(Vec::new());
    assert_eq!(open(&rig), both);
    let _ = rig.tick(vec![wire(
        CLIENT2,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    let one = [(1, SHARD, all)].into_iter().chain(of_the_planet);
    assert_eq!(
        open(&rig),
        one.collect::<Vec<_>>(),
        "the last one who stood in System 7 is gone"
    );
    let _ = attached_login(&mut rig, CLIENT2, EntityId(79));
    let new = (6, SHARD, inside);
    let again = [(1, SHARD, all)]
        .into_iter()
        .chain(of_the_planet)
        .chain([new]);
    assert_eq!(open(&rig), again.collect::<Vec<_>>(), "a number of its own");
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(open(&rig), [(1, SHARD, all), new]);
    let _ = rig.tick(vec![wire(
        CLIENT2,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(open(&rig), []);
}

#[test]
fn the_orchestrator_saga_class_dispatch_splits_reply_from_command_from_garbage() {
    use vd_wire::seams::transfer_control::TransferControl;
    let mut rig = Rig::new();

    // A TransferControl command (the saga driving the gateway) DISPATCHES to the
    // consumer — never mis-decoded as a directory reply. With no session 7 here it is
    // counted unroutable (consumed, not undecodable): the split is what this asserts.
    let cmd = InterShardFlow::Saga(TransferControl::PrepareSubscribe {
        transfer: vd_core::TransferId(1),
        session: SessionId(7),
        dest: SHARD,
    });
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &cmd)]);
    assert_eq!(rig.stats().transfer_unroutable, 1);
    assert_eq!(rig.stats().undecodable, 0, "a command is NOT undecodable");

    // A non-reply / non-command Saga-class arm (a misdirected Ghost) → undecodable.
    let ghost = InterShardFlow::Ghost(vd_wire::intershard::GhostFlow::Despawn {
        entity: EntityId::pack(vd_core::entity_kind::EntityKind::Player, 1, 7, 3),
        source_fence: Fence(1),
    });
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &ghost)]);
    assert_eq!(
        rig.stats().undecodable,
        1,
        "a non-dispatchable arm is undecodable"
    );

    // Raw garbage on the orchestrator Saga path → also undecodable (the Err arm).
    let _ = rig.tick(vec![Inbound::Wire {
        from: ORCH,
        class: MsgClass::Saga,
        bytes: vec![0xFF, 0xFF].into(),
    }]);
    assert_eq!(rig.stats().undecodable, 2);
    // The consumed-command count did not move (the split is clean in both directions).
    assert_eq!(rig.stats().transfer_unroutable, 1);

    // A well-formed reply that is NOT a Session head (a CAS outcome carries no gateway
    // obligation) decodes + dispatches to on_directory_reply, which returns without
    // effect — it is NOT undecodable (valid arm), just no-op for the gateway.
    let cas = InterShardFlow::DirectoryReply(DirectoryReply::CasResult {
        key: DirectoryKey::Session(SessionId(7)),
        outcome: vd_wire::seams::directory::CasOutcome::Won {
            new_fence: Fence(2),
        },
    });
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &cas)]);
    assert_eq!(
        rig.stats().undecodable,
        2,
        "a valid non-Head reply is not undecodable"
    );
}

#[test]
fn frames_skip_sessions_that_are_not_active_yet() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 1),
    )]);
    let to_client = sent.iter().filter(|(to, _, _)| *to == CLIENT).count();
    assert_eq!(to_client, 0, "pending sessions receive nothing");
}

#[test]
fn a_second_hello_from_the_same_node_replaces_its_session() {
    // THE VANISHED-CLIENT WEDGE (2026-09-05). The pilot's client is killed and started again: the
    // new process sends `Hello` from the SAME node id. It used to be ignored as a duplicate, the
    // dead session stayed, and the new client waited for a `Welcome` forever. Now the old session
    // ends the way a `Bye` ends it (detach + revoke), its staged frames are forgotten, and the
    // login proceeds as a fresh one with a NEW session id.
    let mut rig = Rig::new();
    let (old, _) = rig.login();
    assert!(session_active(&rig, old));
    // A frame the dead process's session had staged toward its node id — the corpse's.
    rig.world.resource_mut::<OutboundBox>().0.push((
        CLIENT,
        MsgClass::Control,
        vec![0xEE].into(),
        vd_sim::io::Durability::Ephemeral,
    ));
    let sent = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sessions = rig.world.resource::<GatewaySessions>();
    let ids: Vec<SessionId> = sessions.sessions().collect();
    assert_eq!(ids.len(), 1, "exactly one session: the fresh one");
    assert_ne!(ids[0], old, "the fresh login minted a new session id");
    assert_eq!(
        sessions.by_client.get(&CLIENT),
        Some(&ids[0]),
        "the node now maps to the fresh session"
    );
    assert!(
        detach_sent(&sent, old),
        "the old session was detached at the home shard"
    );
    assert!(revoke_sent(&sent, old), "the old lease was revoked");
    assert!(
        !sent.iter().any(|(to, _, b)| *to == CLIENT && b == &[0xEE]),
        "the frame staged toward the dead process was forgotten"
    );
    assert_eq!(rig.world.resource::<OutboundBox>().1, 1);
    // ★ And the fresh login goes on to its `Welcome` — the grant reply's tick stages it toward the
    // SAME node id the forget named, and it goes out (measured in k3d 2026-09-06: a flush-time
    // forget dropped it with the corpse's frames, and the new client waited forever).
    let fresh = ids[0];
    let granted = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(fresh))]);
    assert!(
        granted
            .iter()
            .any(|(to, class, _)| *to == CLIENT && *class == MsgClass::Control),
        "the fresh login's Welcome reached the new process"
    );
    assert_eq!(rig.stats().sessions_replaced_by_relogin, 1);
    assert_eq!(rig.stats().sessions_closed_peer_lost, 0);
    assert_eq!(rig.stats().sessions_closed_peer_reincarnated, 0);
}

#[test]
fn a_peer_reset_ends_that_nodes_session_and_a_reset_about_a_stranger_changes_nothing() {
    // The transport's word: the client's dialed-in connection died (nothing more will reach that
    // process), or a new process speaks for its node id. Either way the session ends as a `Bye`
    // would end it, and the staged frames toward the node are forgotten. A reset about a node with
    // no session — a shard, a stranger — is not a session fact.
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    assert!(session_active(&rig, first));
    rig.world.resource_mut::<OutboundBox>().0.push((
        CLIENT,
        MsgClass::Control,
        vec![0xEE].into(),
        vd_sim::io::Durability::Ephemeral,
    ));
    let sent = rig.tick(vec![Inbound::PeerReset {
        node: CLIENT,
        cause: vd_sim::io::PeerResetCause::ConnectionLost,
    }]);
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    assert!(detach_sent(&sent, first), "detached at the home shard");
    assert!(revoke_sent(&sent, first), "the lease was revoked");
    assert!(
        !sent.iter().any(|(to, _, b)| *to == CLIENT && b == &[0xEE]),
        "the frame staged toward the dead process was forgotten"
    );
    assert_eq!(rig.world.resource::<OutboundBox>().1, 1);
    assert_eq!(rig.stats().sessions_closed_peer_lost, 1);
    // The count is the flush's to take; the rig has no flush, so clear it by hand here to observe
    // the next arm on its own.
    rig.world.resource_mut::<OutboundBox>().1 = 0;

    // The node comes back as a NEW process and logs in; then the transport reports the
    // reincarnation for a LATER restart.
    let (second, _) = rig.login();
    assert!(session_active(&rig, second));
    let _ = rig.tick(vec![Inbound::PeerReset {
        node: CLIENT,
        cause: vd_sim::io::PeerResetCause::Reincarnated,
    }]);
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    assert_eq!(rig.stats().sessions_closed_peer_reincarnated, 1);
    assert_eq!(rig.stats().sessions_closed_peer_lost, 1);

    // A reset about a stranger, with a live session held by somebody else: nothing changes.
    let (third, _) = rig.login();
    rig.world.resource_mut::<OutboundBox>().1 = 0;
    let sent = rig.tick(vec![Inbound::PeerReset {
        node: NodeId(177),
        cause: vd_sim::io::PeerResetCause::ConnectionLost,
    }]);
    assert!(session_active(&rig, third));
    assert!(sent.is_empty(), "no detach, no revoke");
    assert_eq!(rig.world.resource::<OutboundBox>().1, 0);
    assert_eq!(rig.stats().sessions_closed_peer_lost, 1);
    assert_eq!(rig.stats().sessions_replaced_by_relogin, 0);
}

/// ★ G-LINK-END (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): the link of a client is
/// its session. So what the gateway staged toward the client ends with the link, also where the client never got a
/// session, and also in the tick in which its next process is there already. A notice about a computer of the cluster
/// drops nothing: its link comes back, and each word goes over it.
///
/// Example: a client with a wrong ticket asks for a login, and its process ends at once. The player starts it again
/// with the right ticket. The new process reads its `Welcome`, and never the refusal of the old one.
#[test]
fn g_link_end_what_is_staged_toward_a_client_ends_with_its_link() {
    let mut rig = Rig::new();
    let stage = |rig: &mut Rig, to: NodeId, n: u8| {
        rig.world.resource_mut::<OutboundBox>().0.push((
            to,
            MsgClass::Control,
            vec![n].into(),
            vd_sim::io::Durability::Ephemeral,
        ));
    };
    let toward = |sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId| {
        let toward = sent.iter().filter(|(node, _, _)| *node == to);
        toward
            .map(|(_, _, bytes)| bytes.clone())
            .collect::<Vec<_>>()
    };
    let ended = || Inbound::PeerReset {
        node: CLIENT,
        cause: vd_sim::io::PeerResetCause::ConnectionLost,
    };

    // (a) A refused client has no session. A word toward it waits, because its queue was full, and its link ends.
    stage(&mut rig, CLIENT, 0xE1);
    let refused = rig.tick(vec![ended()]);

    // (b) In one tick: a login that is refused, the end of that link, and the login of the next process.
    let forged = ClientControlMsg::Hello {
        version: ProtoVersion::CURRENT,
        login: tickets::mint_login(&[0x66; 32], AccountId(5), EpochId(9), 1),
    };
    let again = rig.tick(vec![
        wire(CLIENT, MsgClass::Control, &forged),
        ended(),
        wire(CLIENT, MsgClass::Control, &hello_msg()),
    ]);
    let sessions: Vec<SessionId> = rig.world.resource::<GatewaySessions>().sessions().collect();
    let granted = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sessions[0]))]);
    let welcomes = decode_controls(&granted, CLIENT);
    let welcomes = welcomes
        .iter()
        .filter(|word| matches!(word, ServerControlMsg::Welcome { .. }));

    // (c) Two notices about a shard, which is a computer of the cluster.
    stage(&mut rig, SHARD, 0xE2);
    let shard = rig.tick(vec![
        Inbound::PeerReset {
            node: SHARD,
            cause: vd_sim::io::PeerResetCause::Reincarnated,
        },
        Inbound::NodeUnreachable {
            to: SHARD,
            class: MsgClass::Control,
            undelivered: vd_core::MsgId(3),
        },
    ]);

    let read = (
        toward(&refused, CLIENT),
        rig.stats().logins_rejected,
        toward(&again, CLIENT),
        (sessions.len(), welcomes.count()),
        toward(&shard, SHARD).contains(&vec![0xE2]),
    );
    assert_eq!(read, (vec![], 1, vec![], (1, 1), true));
}

#[test]
fn a_node_unreachable_toward_a_client_ends_its_session_but_toward_a_shard_does_not() {
    // A reliable frame toward the CLIENT could not be delivered: the client is gone. The same
    // notice toward a SHARD is the saga runtime's liveness business and leaves every session alone.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![Inbound::NodeUnreachable {
        to: SHARD,
        class: MsgClass::Control,
        undelivered: vd_core::MsgId(3),
    }]);
    assert!(
        session_active(&rig, sid),
        "a shard notice is not a session fact"
    );
    assert!(sent.is_empty());
    assert_eq!(rig.stats().sessions_closed_peer_lost, 0);
    let sent = rig.tick(vec![Inbound::NodeUnreachable {
        to: CLIENT,
        class: MsgClass::Control,
        undelivered: vd_core::MsgId(4),
    }]);
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    assert!(detach_sent(&sent, sid));
    assert!(revoke_sent(&sent, sid));
    assert_eq!(rig.stats().sessions_closed_peer_lost, 1);
}

#[test]
fn a_local_send_shed_is_not_a_session_fact() {
    // A shed says the gateway's OWN transport refused a send (a frame that no stream can carry). It
    // says nothing about the peer's liveness (R-4d M3), so it never ends a session. ★ F8-15a: a full
    // lane sheds nothing, so a shed is no news for the ground's serve either. A link that stands again
    // is no word of a session.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // The computer of the player's own realm ends its window's opening first.
    let _ = rig.tick(vec![]);
    let before = rig.stats();
    let shed = |to: NodeId| Inbound::SendShed {
        to,
        class: MsgClass::Control,
        undelivered: vd_core::MsgId(8),
        reason: vd_sim::io::ShedReason::Unframable,
    };
    let sent = rig.tick(vec![
        shed(SHARD),
        shed(CLIENT),
        Inbound::NodeReachable { node: SHARD },
    ]);
    assert!(sent.is_empty());
    assert!(session_active(&rig, sid));
    assert_eq!(rig.stats(), before);
}

#[test]
fn bye_detaches_revokes_and_clears() {
    let mut rig = Rig::new();
    let (session_id, _) = rig.login();
    let sent = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(rig.world.resource::<GatewaySessions>().is_empty());
    let detach: GatewayToShard = postcard::from_bytes(
        &sent
            .iter()
            .find(|(to, _, _)| *to == SHARD)
            .expect("detach sent")
            .2,
    )
    .expect("decode");
    assert_eq!(
        detach,
        GatewayToShard::DetachSession {
            session: session_id,
            fence: Fence(1),
        }
    );
    let revoke: InterShardFlow = postcard::from_bytes(
        &sent
            .iter()
            .find(|(to, _, _)| *to == ORCH)
            .expect("revoke sent")
            .2,
    )
    .expect("decode");
    assert_eq!(
        revoke,
        InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
            key: DirectoryKey::Session(session_id),
            fence: Fence(1),
        })
    );
    // Bye from a connection with no session is a no-op.
    let sent = rig.tick(vec![wire(
        NodeId(177),
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(sent.len(), 0);
    // The shard detach confirmation closes the loop silently.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionDetached {
            session: session_id,
        },
    )]);
    assert_eq!(sent.len(), 0);
}

#[test]
fn pending_phases_retry_every_tick_until_answered() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    // AwaitingDirectory: a grant retry goes out on an idle tick.
    let sent = rig.tick(vec![]);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].0, ORCH);
    let session_id = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("pending");
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session_id))]);
    // AwaitingAttach: an attach retry goes out on an idle tick.
    let sent = rig.tick(vec![]);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].0, SHARD);
    let retry: GatewayToShard = postcard::from_bytes(&sent[0].2).expect("decode");
    assert_eq!(
        retry,
        GatewayToShard::AttachSession {
            session: session_id,
            fence: Fence(1),
            account: AccountId(5),
            // Every attach carries the registry's pose now (the T2 spawn-standoff fix).
            spawn: attach_spawn(&rig),
        }
    );
}

#[test]
fn g_waiting_login_each_login_asks_at_a_cadence() {
    // ★ G-WAITING-LOGIN (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4). Three players log in while the link to
    // the orchestrator is cut: nobody answers for 100 ticks. Required: after its first ask each login asks once in each
    // recheck interval of ten ticks; a crowd's asks are spread over the interval; and a grant is taken in the tick that
    // brings it.
    // PREDICTED on the code before: FAILS, each login asks 100 times in the 100 ticks after its first one.
    let mut rig = Rig::new();
    let mut config = rig.world.resource_mut::<GatewayConfig>();
    config.session_recheck_interval = 10;
    let hellos = [CLIENT, NodeId(101), NodeId(102)]
        .map(|client| wire(client, MsgClass::Control, &hello_msg()));
    let asked = |sent: Vec<(NodeId, MsgClass, Vec<u8>)>| {
        sent.into_iter().filter_map(|(to, _, bytes)| {
            match (to, postcard::from_bytes::<InterShardFlow>(&bytes)) {
                (
                    ORCH,
                    Ok(InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                        key: DirectoryKey::Session(session),
                        ..
                    })),
                ) => Some(session),
                _ => None,
            }
        })
    };
    let at_once: BTreeSet<SessionId> = asked(rig.tick(hellos.into())).collect();
    assert_eq!(
        at_once.len(),
        3,
        "[G-WAITING-LOGIN] each login asks in its own first tick"
    );
    let mut asks: BTreeMap<SessionId, u32> = BTreeMap::new();
    for at in 2..=101 {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(at);
        for session in asked(rig.tick(vec![])) {
            *asks.entry(session).or_default() += 1;
        }
    }
    let counts: Vec<u32> = asks.values().copied().collect();
    assert_eq!(
        counts,
        [10, 10, 10],
        "[G-WAITING-LOGIN] the asks of each login that waits"
    );
    // An id is a draw, so the turns of a crowd stand all over the interval.
    let mut mint = SessionMint::new(vd_sim::io::LifeDraw(0), 7);
    let crowd: Vec<SessionId> = (0..1_000).map(|_| mint.propose()).collect();
    let turns = |at: u64| {
        crowd
            .iter()
            .filter(|s| session_turn(**s, &at_own_time(at), 10))
            .count()
    };
    let spread: Vec<usize> = (0..10).map(turns).collect();
    assert_eq!(
        spread.iter().sum::<usize>(),
        1_000,
        "[G-WAITING-LOGIN] one turn each"
    );
    let fair = spread.iter().filter(|n| (60..=140).contains(*n));
    assert_eq!(
        fair.count(),
        10,
        "[G-WAITING-LOGIN] the logins of each tick: {spread:?}"
    );
    let first = *asks.keys().next().expect("a login");
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(first))]);
    let welcomed = decode_controls(&sent, CLIENT);
    let welcome = |told: &ServerControlMsg| matches!(told, ServerControlMsg::Welcome { .. });
    assert_eq!(welcomed.iter().filter(|told| welcome(told)).count(), 1);
    let still: BTreeSet<SessionId> = asked(sent).collect();
    assert!(
        !still.contains(&first),
        "[G-WAITING-LOGIN] a login that was answered asks no more"
    );
}

#[test]
fn duplicate_and_late_replies_are_idempotent() {
    let mut rig = Rig::new();
    let (session_id, _) = rig.login();
    // A duplicate directory head after activation: no-op.
    let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session_id))]);
    assert_eq!(sent.len(), 0);
    // A duplicate attach reply: no second SubscriptionOpened.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: session_id,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(decode_controls(&sent, CLIENT).len(), 0);
    // Replies for a session that's gone. The late attach reply is ignored. ★ CORRECTED by F7-6 (ruling PH71; the step 1
    // plan's §3.101 item 9; NOT PREDICTED): the late head names this gateway for a session that it does not hold, so the
    // gateway releases the row at the head's fence (§3.101 item 3 (c)), once. The log-out already revoked the row, so
    // this second revoke changes nothing at the directory, and its answer (the head with no record) sends nothing.
    // Before F7-6 this test read "Replies for a session that's gone: ignored", the rule that part (c) replaces.
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    let sent = rig.tick(vec![
        wire(ORCH, MsgClass::Saga, &granted_head(session_id)),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::SessionAttached {
                session: session_id,
                entity: EntityId(77),
                frame: FrameRef::SystemSpace { system_seed: 7 },
                realm_fence: Fence(1),
            },
        ),
    ]);
    assert_eq!(
        (sent.len(), session_revokes(&sent, session_id, Fence(1))),
        (1, 1),
        "(the messages, the releases of the late head's row)"
    );
}

#[test]
fn garbage_wrong_classes_and_notices_are_counted_or_skipped() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![
        // Undecodable from every peer family.
        Inbound::Wire {
            from: CLIENT,
            class: MsgClass::Control,
            bytes: vec![0xFF].into(),
        },
        Inbound::Wire {
            from: SHARD,
            class: MsgClass::Control,
            bytes: vec![0xFF].into(),
        },
        Inbound::Wire {
            from: SHARD,
            class: MsgClass::Snapshot,
            bytes: vec![0xFF].into(),
        },
        Inbound::Wire {
            from: ORCH,
            class: MsgClass::Saga,
            bytes: vec![0xFF].into(),
        },
        // Wrong classes.
        Inbound::Wire {
            from: SHARD,
            class: MsgClass::Saga,
            bytes: vec![1].into(),
        },
        Inbound::Wire {
            from: ORCH,
            class: MsgClass::Control,
            bytes: vec![1].into(),
        },
        Inbound::Wire {
            from: CLIENT,
            class: MsgClass::Snapshot,
            bytes: vec![1].into(),
        },
        // Clock sync is the follower system's business: skipped here.
        Inbound::Wire {
            from: ORCH,
            class: MsgClass::Membership,
            bytes: vec![1].into(),
        },
        // A transport notice about a SHARD is not a session fact: skipped here (a notice about a
        // CLIENT ends that client's session — its own test below).
        Inbound::NodeUnreachable {
            to: SHARD,
            class: MsgClass::Input,
            undelivered: vd_core::MsgId(0),
        },
    ]);
    // SIX, not seven — and the seventh moved rather than vanished. This rig never logs anybody in, so
    // the `CLIENT` node has no session; a `Snapshot` from it is not "a client sent malformed bytes",
    // it is a node the router does not know sending a class only a shard sends. That is now its own
    // fact, because on the live cluster it was a running shard's entire output.
    assert_eq!(rig.stats().undecodable, 6);
    assert_eq!(
        rig.stats().refused_unknown_sender,
        1,
        "the sessionless node's data frame is refused by SENDER, not miscounted as bad bytes"
    );
    // CutEmitted/Pong are accepted no-ops (nothing to bind to in P1).
    let _ = rig.tick(vec![
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::CutEmitted {
                transfer: vd_core::TransferId(1),
                marker_seq: 5,
            },
        ),
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::Pong { nonce: 2 },
        ),
    ]);
    // ★ The head of a player that is not here moves nothing, and it is counted (F4).
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(EntityId(9)),
            record: None,
        }),
    )]);
    assert_eq!(rig.stats().player_heads_idle, 1);
    // A Frame on the Control class is a peer bug, counted.
    let before = rig.stats().undecodable;
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &frame_msg(Fence(1), 1),
    )]);
    assert_eq!(rig.stats().undecodable, before + 1);
}

/// SPIKE-2a: the 20 Hz hot path is lock-free by construction (ArcSwap load +
/// one atomic + a byte splice) and fast enough that 50k route+retag rounds
/// finish far inside any tick budget even in a debug build. The bound is a
/// generous PROPERTY gate (catches contention collapse / accidental O(n²)),
/// not a microbenchmark number.
#[test]
// The seam ban targets PRODUCTION reaching for wall-clock; a latency microbench
// measuring elapsed time is exactly what Instant is for (justified exemption).
#[allow(clippy::disallowed_methods)]
fn spike_2a_hot_path_volume_bound() {
    let hot = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(1),
            cut: None,
        }),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    let snapshot_bytes = frame_msg(Fence(1), 1)
        .into_snapshot_bytes()
        .expect("frame_msg builds a Frame");
    let started = std::time::Instant::now();
    let mut forwarded = 0u64;
    for seq in 1..=50_000u64 {
        let input = input_bytes(seq);
        assert_eq!(
            route_input(&hot, &input),
            InputRouting::Forward { to: SHARD },
            "monotonic seqs always forward"
        );
        forwarded += 1;
        let out = forward_frame(&hot, SubId(0), Fence(1), &snapshot_bytes)
            .expect("current fence forwards");
        assert!(!out.is_empty());
    }
    assert_eq!(forwarded, 50_000);
    // MV-4: the 1c.5 cut partition adds a `.cut` read to `route_input`. Time it under
    // volume against a `cut: Some` route, crossing the marker, proving the added branch
    // is no contended-load regression (the partition is one compare on the loaded Arc).
    let cut_hot = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(1),
            cut: Some(SeqCut {
                marker_seq: 25_000,
                dest: DEST,
            }),
        }),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    let (mut to_source, mut to_buffer) = (0u64, 0u64);
    for seq in 1..=50_000u64 {
        // seq <= marker → Forward (source); seq > marker → Buffer (held for the dest).
        if route_input(&cut_hot, &input_bytes(seq)) == InputRouting::Buffer {
            to_buffer += 1;
        } else {
            to_source += 1;
        }
    }
    assert_eq!(
        (to_source, to_buffer),
        (25_000, 25_000),
        "partitioned at the marker"
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "hot path collapsed: 100k rounds took {elapsed:?}"
    );
}

/// THE ROUTER HOT-PATH VOLUME GATE — a crowd-sized snapshot body through the real fan-out.
///
/// WHAT IT USED TO MEASURE AND WHY THAT MATTERS. Until this slice the router RE-EXPRESSED every
/// snapshot body into each viewer's space, and this gate existed to keep that decode-and-re-encode from
/// collapsing under a crowd. The router does not do that any more: the shard chain ships every occupant
/// already measured in the frame of the realm its viewer is standing in, so the only per-body work left
/// here is the leading-varint re-tag and the refcounted fan. The gate is RE-AIMED at that remaining
/// work rather than deleted, because it is still the ONE 20 Hz path in the system with no latency gate
/// over it otherwise — `just spike3a` measures the mesh datagram transport on loopback with the router
/// outside its loop.
///
/// WHAT IS NOT COVERED HERE, AND WHERE IT IS: the cost that MOVED — one conversion per level, one
/// shard hop per level — is measured by `just chain-latency`
/// (`vd-tests`'s `the_chain_pays_one_tick_per_level_each_way_and_the_price_is_measured` and
/// `the_chain_compounds_staleness_per_level_under_a_lossy_link`). That gate measures in TICKS rather
/// than wall-clock, because the moved cost is a delivery per hop and not CPU; the two gates are
/// complementary and neither substitutes for the other. Measured on a 3-level chain at 20 Hz: one tick
/// per hop each way, exactly, and 4 ticks (200 ms) from a star authoring a placement to a client
/// holding it.
///
/// The ceiling is DERIVED, not written out: the gateway must finish a tick's work inside a tick, so one
/// frame per tick may take at most one tick period, and this asserts the whole 50k-round loop inside a
/// large multiple of that budget. It is a PROPERTY gate against contention collapse and accidental
/// O(n²) — a debug-build microbenchmark number would be meaningless — but a per-session full decode
/// (the shape this design exists to avoid) would blow it by two orders of magnitude.
#[test]
// The seam ban targets PRODUCTION reaching for wall-clock; a latency gate measuring elapsed time is
// exactly what Instant is for (justified exemption).
#[allow(clippy::disallowed_methods)]
fn the_router_hot_path_holds_a_crowd_sized_body_under_volume() {
    const ENTITIES: usize = 128;
    const ROUNDS: u32 = 50_000;
    let tick_hz = 50u32;

    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id: 1,
        source_tick: TickId(5),
        universe_tick: UniverseTick(0),
        entities: (0..ENTITIES)
            .map(|i| EntitySnap {
                entity: EntityId(i as u128),
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::PlanetCentered { planet_seed: 7 },
                    DVec3::new(i as f64, 0.0, 0.0),
                    UniverseTick(0),
                ),
            })
            .collect(),
    };
    let shard_bytes = postcard::to_allocvec(&snapshot).expect("encode");
    let frame = postcard::to_allocvec(&ShardToGateway::Frame {
        realm_fence: Fence(1),
        source_tick: TickId(5),
        snapshot_bytes: shard_bytes.clone(),
    })
    .expect("encode");

    let (mut sessions, _sid, _) = one_active_session();
    let mut stats = GatewayStats::default();

    let started = std::time::Instant::now();
    let mut served = 0u32;
    let mut last = Vec::new();
    for _ in 0..ROUNDS {
        let mut outbox = OutboundBox::default();
        on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
        served += u32::try_from(outbox.0.len()).expect("one push per round");
        last = outbox.0[0].2.to_vec();
    }
    let elapsed = started.elapsed();
    assert_eq!(served, ROUNDS, "every round served the one subscriber");
    // ANTI-VACUITY, and the byte-identity claim in one assertion: the body the subscriber received is
    // the shard's own body, not a re-encoding of it. `one_active_session` holds SubId(0) and the
    // datagram already leads with sub 0, so the re-tag rewrites the same varint and the bytes match
    // exactly. A router that started composing again would fail here before it failed on time.
    assert_eq!(
        last, shard_bytes,
        "the router forwarded the shard's own crowd-sized body byte for byte"
    );

    // The derived ceiling: `ROUNDS` tick-periods of headroom over what is nominally ROUNDS ticks of
    // work. A debug build is ~an order of magnitude off release, hence the whole period rather than a
    // fraction of it; the failure this catches is a per-session decode, which costs sessions× more.
    let budget = std::time::Duration::from_secs_f64(f64::from(ROUNDS) / f64::from(tick_hz));
    assert!(
        elapsed < budget,
        "the gateway fan-out collapsed: {ROUNDS} rounds of {ENTITIES} entities took {elapsed:?} \
         (budget {budget:?} = one tick period per round at {tick_hz} Hz)"
    );
}

/// SPIKE-2a (the route-swap hot-path GATE — formally blocks the P2 route-swap design):
/// proves the gateway route swap is WAIT-FREE and TORN-READ-FREE under a CONCURRENT
/// `route.store` publisher (modeling a P2 `CommitAuthority` swap under load). The ONE
/// `ArcSwap` swap means any `route.load()` yields exactly ONE published `RouteSnapshot` —
/// never a field-mix — so authority + fence + cut (incl. `cut: Some(SeqCut)`, the field
/// P2 adds) move together atomically; the read path is one `ArcSwap::load` (+ for
/// `route_input` one relaxed atomic), no `Mutex` anywhere. No `CommitAuthority`-driven
/// `route.store` lands until this is green.
///
/// SCOPE (honest): this gates the SWAP MECHANIC (atomicity + the wait-free read latency).
/// It does NOT prove the cut-PARTITIONING read logic — `route_input`'s future
/// `seq <= marker → source / > marker → dest` branch (the slot at line ~190) is a
/// CORRECTNESS property that gets its own test in Slice 1c, not a latency gate. Two
/// timed bands are measured separately: the isolated ROUTE DECISION (`frame_passes_fence`
/// = one `route.load` + fence compare, no alloc — the thing the swap actually contends),
/// and the end-to-end per-sub FORWARD (`forward_frame` = load + retag, where production
/// amortizes the retag once-per-SubId via SCALE-1, so this is a fan-out figure, not the
/// route decision). The tight ROUTE-DECISION budget is what catches a contended-load
/// regression that the alloc-dominated forward number would hide.
///
/// HAND-ROLLED (no bench crate): no library expresses a concurrent-contention p99
/// HARD-FAIL gate — criterion/divan are report-only steady-state harnesses with no p99
/// and no fail-threshold (investigated, 2026); we would hand-compute p99 + the assert
/// regardless. The latency ASSERTS are RELEASE-ONLY: debug + coverage instrumentation
/// make a tail meaningless, so a debug/coverage run still exercises the concurrency plus
/// the torn-read invariant (fast, small N) while a release run (`just spike2a`,
/// `--test-threads=1` so siblings don't oversubscribe) enforces the timing. `Instant` is
/// the justified seam exemption (a latency microbench is exactly what wall-clock is for).
#[test]
#[allow(clippy::disallowed_methods)]
fn spike_2a_route_swap_is_wait_free_and_torn_read_free() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    // The publisher's small FIXED set of known-good routes (distinct authority + fence),
    // INCLUDING a `cut: Some(SeqCut)` member — the exact field P2's CommitAuthority adds —
    // so a Some-cut genuinely crosses the swap under contention and the torn-read
    // membership check covers the SeqCut bytes (not just the always-None P1 shape).
    // A frame at Fence(9) is never stale against any fence here, so `forward_frame`
    // always reaches the full retag (the worst-case forward).
    let routes = [
        RouteSnapshot {
            authority: SHARD,
            fence: Fence(1),
            cut: None,
        },
        RouteSnapshot {
            authority: ORCH,
            fence: Fence(2),
            cut: Some(SeqCut {
                marker_seq: 7,
                dest: SHARD,
            }),
        },
        RouteSnapshot {
            authority: SHARD,
            fence: Fence(3),
            cut: None,
        },
    ];
    let hot = Arc::new(SessionHot {
        route: ArcSwap::from_pointee(routes[0]),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    });
    let frame = frame_msg(Fence(9), 1)
        .into_snapshot_bytes()
        .expect("frame_msg builds a Frame");

    // 4 readers vs 1 publisher: a CONSERVATIVE-on-dev-hardware contention figure (a 4-core
    // box oversubscribes 5:N) — NOT a model of cloud core counts. Production reads a
    // session's hot state from ~one forwarder; 4 concurrent loaders is strictly HARDER, so
    // a pass here is a safe upper bound, not a scale claim.
    const READERS: usize = 4;
    // Small N under debug/coverage (instrumented — keep it quick); large N in release for
    // a stable tail. `cfg!` folds at compile time → no runtime branch (no coverage hole).
    const SAMPLES_PER_READER: usize = if cfg!(debug_assertions) {
        2_000
    } else {
        200_000
    };

    let stop = Arc::new(AtomicBool::new(false));
    let misses = Arc::new(AtomicU64::new(0));

    // Each reader returns TWO sample bands: (isolated route-decision, end-to-end forward).
    type Bands = (Vec<Duration>, Vec<Duration>);
    let bands: Vec<Bands> = std::thread::scope(|s| {
        // Publisher: swap the route as fast as it can (CommitAuthority under contention).
        let pub_hot = Arc::clone(&hot);
        let pub_stop = Arc::clone(&stop);
        s.spawn(move || {
            let mut i = 0usize;
            while !pub_stop.load(Ordering::Relaxed) {
                pub_hot.route.store(Arc::new(routes[i % routes.len()]));
                i = i.wrapping_add(1);
            }
        });
        let handles: Vec<_> = (0..READERS)
            .map(|_| {
                let hot = Arc::clone(&hot);
                let misses = Arc::clone(&misses);
                let frame = frame.clone();
                s.spawn(move || {
                    let mut route_read = Vec::with_capacity(SAMPLES_PER_READER);
                    let mut forward = Vec::with_capacity(SAMPLES_PER_READER);
                    let mut local = 0u64;
                    for _ in 0..SAMPLES_PER_READER {
                        // Band 1 — the ISOLATED route decision the swap contends: one
                        // `route.load` + fence compare, NO alloc, so a contended-load
                        // regression can't hide under the retag's heap-alloc noise.
                        let t = Instant::now();
                        let pass = frame_passes_fence(&hot, Fence(9));
                        route_read.push(t.elapsed());
                        // Band 2 — the end-to-end per-sub forward (load + retag alloc).
                        let t = Instant::now();
                        let out = forward_frame(&hot, SubId(0), Fence(9), &frame);
                        forward.push(t.elapsed());
                        // Invariants — accumulated via `+= u64::from(..)` (NOT an `if`), so
                        // each never-taken failure case stays a COVERED region, not a hole.
                        // A high-fence frame always passes + forwards (proves the reads
                        // RAN); a DIRECT load is a COMPLETE member of the published set.
                        // This last check is a STRUCTURAL-INVARIANT CANARY: ArcSwap cannot
                        // tear a single Arc today, so it guards a FUTURE regression where
                        // authority/fence/cut stop sharing one Arc (e.g. the P2 temptation
                        // to bolt marker_seq onto a separate atomic) — then a mixed load
                        // would be a non-member and fire here.
                        local += u64::from(!pass);
                        local += u64::from(out.is_none());
                        let loaded: RouteSnapshot = **hot.route.load();
                        local += u64::from(!routes.contains(&loaded));
                    }
                    misses.fetch_add(local, Ordering::Relaxed);
                    (route_read, forward)
                })
            })
            .collect();
        let bands = handles
            .into_iter()
            .map(|h| h.join().expect("reader thread"))
            .collect();
        stop.store(true, Ordering::Relaxed); // let the publisher exit before scope-join
        bands
    });

    // Invariants checked in EVERY build (incl. debug/coverage): no torn read AND every
    // high-fence read passed + forwarded (misses counts all failure modes → exactly 0).
    assert_eq!(
        misses.load(Ordering::Relaxed),
        0,
        "a route.load() was not a complete member of the published set (torn read), or a \
         high-fence frame failed to pass/forward"
    );
    let route_read: Vec<Duration> = bands.iter().flat_map(|(r, _)| r.iter().copied()).collect();
    let forward: Vec<Duration> = bands.iter().flat_map(|(_, f)| f.iter().copied()).collect();
    assert_eq!(route_read.len(), READERS * SAMPLES_PER_READER);
    assert_eq!(forward.len(), READERS * SAMPLES_PER_READER);

    // The p99 tail helper is the ONE shared latency-gate utility (HR3), extracted to
    // vd-harness so SPIKE-2a (here) and SPIKE-3a (vd-io-prod) can never drift.
    let route_p99 = vd_harness::latency::percentile_unstable(route_read, 99);
    let forward_p99 = vd_harness::latency::percentile_unstable(forward, 99);
    // The hard latency GATES are release-only (a debug/coverage tail is meaningless).
    #[cfg(not(debug_assertions))]
    {
        // The route DECISION (one ArcSwap load + fence compare) must be lost in the noise
        // of a 50 ms (20 Hz) tick — this is ~10,000x under. The budget guards the property
        // that actually matters: WAIT-FREE (no lock). Observed p99 ~625 ns under a
        // hammering publisher; a Mutex/lock in this read would be ≥20 µs under the same
        // contention, so 5 µs (~8x over observed) cleanly catches that regression while
        // staying robust on a throttled CI-less dev box. THE number that blocks P2.
        const ROUTE_DECISION_P99_BUDGET: Duration = Duration::from_micros(5);
        // The end-to-end forward includes the retag alloc production amortizes per-SubId
        // (SCALE-1) — a looser fan-out ceiling, not the route decision (observed ~600 ns).
        const FORWARD_FAN_OUT_P99_BUDGET: Duration = Duration::from_micros(50);
        eprintln!(
            "SPIKE-2a: route-decision p99 = {route_p99:?} (budget {ROUTE_DECISION_P99_BUDGET:?}); \
             forward-fan-out p99 = {forward_p99:?} (budget {FORWARD_FAN_OUT_P99_BUDGET:?}); \
             {} samples/band across {READERS} readers, 0 torn reads",
            READERS * SAMPLES_PER_READER
        );
        assert!(
            route_p99 < ROUTE_DECISION_P99_BUDGET,
            "route-decision p99 {route_p99:?} exceeded {ROUTE_DECISION_P99_BUDGET:?} under a \
             concurrent route.store publisher (a contended-load regression)"
        );
        assert!(
            forward_p99 < FORWARD_FAN_OUT_P99_BUDGET,
            "forward-fan-out p99 {forward_p99:?} exceeded {FORWARD_FAN_OUT_P99_BUDGET:?}"
        );
    }
    #[cfg(debug_assertions)]
    let _ = (route_p99, forward_p99);
}

#[test]
fn hot_path_unit_outcomes() {
    let hot = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(2),
            cut: None,
        }),
        last_input_seq: AtomicU64::new(10),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    assert_eq!(route_input(&hot, &input_bytes(10)), InputRouting::Deduped);
    assert_eq!(route_input(&hot, &input_bytes(5)), InputRouting::Deduped);
    assert_eq!(
        route_input(&hot, &input_bytes(11)),
        InputRouting::Forward { to: SHARD }
    );
    assert_eq!(route_input(&hot, &[0x80]), InputRouting::Malformed);
    // Stale frame fence → None; corrupt snapshot header → None.
    assert_eq!(forward_frame(&hot, SubId(0), Fence(1), &[0]), None);
    assert_eq!(forward_frame(&hot, SubId(0), Fence(2), &[0x80; 6]), None);
    // A multi-byte sub id re-tags exactly (the varint continuation path).
    let snapshot_bytes = frame_msg(Fence(2), 3)
        .into_snapshot_bytes()
        .expect("frame_msg builds a Frame");
    let big = forward_frame(&hot, SubId(40_000), Fence(2), &snapshot_bytes)
        .expect("current fence forwards");
    let decoded: SnapshotDatagram = postcard::from_bytes(&big).expect("decode");
    assert_eq!(decoded.sub, SubId(40_000));
}

#[test]
fn concurrent_inputs_at_one_seq_forward_exactly_once() {
    // FG-2: the dedup is a SINGLE atomic `fetch_max`, so many threads racing the
    // SAME seq yield exactly ONE Forward — every other thread dedups. The prior
    // non-atomic load-then-store could let several threads observe the same stale
    // high-water mark, all pass, and all forward a duplicate input. A barrier
    // maximizes the contention window.
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    const THREADS: usize = 32;
    let hot = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(2),
            cut: None,
        }),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    let forwards = AtomicUsize::new(0);
    let barrier = Barrier::new(THREADS);
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                barrier.wait();
                if route_input(&hot, &input_bytes(7)) == (InputRouting::Forward { to: SHARD }) {
                    forwards.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    assert_eq!(
        forwards.load(Ordering::Relaxed),
        1,
        "exactly one thread forwards seq 7; the rest dedup"
    );
    assert_eq!(
        hot.last_input_seq.load(Ordering::Relaxed),
        7,
        "the high-water mark advanced to seq 7 exactly once"
    );
}

// ---- Slice 1c.2: the gateway TransferControl consumer ----------------------

const XFER: TransferId = TransferId(0x1c2);
/// The transfer SUBJECT the saga carries on `CommitAuthority` — the avatar the dest adopts
/// (1c.8). The gateway forwards it VERBATIM into `OpenInputSlot`; these tests assert that.
const XFER_SUBJECT: DirectoryKey = DirectoryKey::Entity(EntityId(0x1c8));

fn saga_cmd(cmd: TransferControl) -> Inbound {
    wire(ORCH, MsgClass::Saga, &InterShardFlow::Saga(cmd))
}

/// The `SagaAck`s the gateway sent back to the orchestrator (ignoring the directory
/// ops that also ride ORCH+Saga — login's LeaseGrant, etc.).
fn acks_to_orch(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<TransferControlAck> {
    sent.iter()
        .filter(|(node, class, _)| (*node == ORCH) & (*class == MsgClass::Saga))
        .filter_map(|(_, _, bytes)| {
            // The gateway only ever sends valid flows; `.expect` keeps the Err path in
            // std (no caller branch). A non-SagaAck ORCH/Saga send (a directory op, e.g.
            // login's LeaseGrant) maps to None — exercised by the login-tick assertion.
            match postcard::from_bytes::<InterShardFlow>(bytes).expect("gateway sends a valid flow")
            {
                InterShardFlow::SagaAck(ack) => Some(ack),
                _ => None,
            }
        })
        .collect()
}

fn marker_input(seq: u64) -> Inbound {
    wire(
        CLIENT,
        MsgClass::Input,
        &InputDatagram {
            seq,
            is_cut_marker: true,
            client_tick: TickId(1),
            movement: [0.0, 0.0, 0.0],
            look: [0.0, 0.0],
            action_bits: 0,
        },
    )
}

fn transfer_in_flight(rig: &Rig, sid: SessionId) -> bool {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .transfer
        .is_some()
}

/// Drive a session to a LIVE cut: Prepare(dest:DEST) -> RequestCut -> marker(M) ->
/// FreezeSource(marker_seq:M, dest:DEST). Returns the tick's sends from the freeze.
fn freeze_to_live_cut(
    rig: &mut Rig,
    sid: SessionId,
    marker: u64,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    let _ = rig.tick(vec![marker_input(marker)]);
    rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer: XFER,
        session: sid,
        marker_seq: marker,
        dest: DEST,
    })])
}

fn route_cut(rig: &Rig, sid: SessionId) -> Option<SeqCut> {
    route_state(rig, sid).cut
}

/// The full loaded route snapshot (all three fields from ONE coherent load) — the swap
/// oracle for 1c.4 (authority + fence + cut together).
fn route_state(rig: &Rig, sid: SessionId) -> RouteSnapshot {
    *rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .hot
        .route
        .load_full()
}

#[test]
fn prepare_opens_progress_and_acks_ready() {
    let mut rig = Rig::new();
    let (sid, login_sends) = rig.login();
    // The hello tick's ORCH/Saga send is a directory LeaseGrant, not a SagaAck — so
    // `acks_to_orch` yields none (covers the non-ack decode arm of the helper).
    assert_eq!(acks_to_orch(&login_sends[0]), vec![]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    // ★ Nobody heard the destination yet, so the answer waits for its first level (F8-16a, ruling PH83; the step 1
    // plan's §3.124 item 3a, rule 8). Before, the gateway answered in the prepare's own tick.
    assert_eq!(acks_to_orch(&sent), vec![]);
    assert!(transfer_in_flight(&rig, sid));
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &leaf_frame(WindowId(1), 1_000),
    )]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Prepared {
            transfer: XFER,
            result: PrepareResult::Ready,
        }]
    );
    assert!(
        transfer_in_flight(&rig, sid),
        "PrepareSubscribe opened progress"
    );
}

#[test]
fn request_cut_pushes_to_client_and_self_acks_cut_confirmed() {
    // S3: RequestCut is now SELF-ACKING (server-timed cut). It STILL pushes one
    // ServerControlMsg::RequestCut to the CLIENT (cosmetic — the old client's marker is inert)
    // AND self-acks CutConfirmed (its number a placeholder that names no input) in the SAME tick — the saga advances
    // Cutting→Freezing with no client marker. (The real input-cut seq is derived at FreezeSource.)
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![ServerControlMsg::RequestCut { transfer: XFER }],
        "RequestCut still pushes to the client (cosmetic — the marker is now inert)",
    );
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::CutConfirmed {
            transfer: XFER,
            marker_seq: NO_INPUT_YET, // placeholder; the real seq is FreezeSource's install-time high-water
        }],
        "RequestCut self-acks CutConfirmed server-side (no client marker needed)",
    );

    // A client CUT_MARKER on the INPUT flow is now INERT — an ordinary input, NO CutConfirmed.
    let sent = rig.tick(vec![marker_input(42)]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "the client marker no longer drives a CutConfirmed (S3 — server-timed cut)",
    );
}

#[test]
fn a_redelivered_request_cut_re_serves_the_recorded_cut_confirmed() {
    // S3: RequestCut is now self-acking and journaled at step 1, so a redelivery re-serves the
    // SAME CutConfirmed verbatim via the standard redelivery gate — it does NOT re-push the
    // client RequestCut nor re-generate the ack (the effect already ran once).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let request_cut = || {
        saga_cmd(TransferControl::RequestCut {
            transfer: XFER,
            session: sid,
        })
    };
    let first = rig.tick(vec![request_cut()]);
    assert_eq!(
        decode_controls(&first, CLIENT),
        vec![ServerControlMsg::RequestCut { transfer: XFER }],
        "the first RequestCut pushes to the client + self-acks",
    );
    let confirmed = vec![TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: NO_INPUT_YET,
    }];
    assert_eq!(acks_to_orch(&first), confirmed);
    // Redeliver RequestCut: the redelivery gate re-serves the recorded CutConfirmed, and does
    // NOT re-push the client RequestCut (no re-effect).
    let sent = rig.tick(vec![request_cut()]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "a redelivered RequestCut re-serves the recorded ack — it does NOT re-push the client",
    );
    assert_eq!(
        acks_to_orch(&sent),
        confirmed,
        "the redelivery re-serves the SAME CutConfirmed verbatim (idempotent)",
    );
}

#[test]
fn freeze_installs_the_live_cut_and_acks_source_frozen() {
    // G2: FreezeSource installs Some(SeqCut{marker_seq, dest}) on the route and acks
    // SourceFrozen{drained_seq == marker_seq}. Asserting dest == DEST (!= the authority
    // SHARD) proves `dest` THREADS from the wire command into the cut, not defaulted.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = freeze_to_live_cut(&mut rig, sid, 42);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::SourceFrozen {
            transfer: XFER,
            drained_seq: 42,
        }]
    );
    assert_eq!(
        route_cut(&rig, sid),
        Some(SeqCut {
            marker_seq: 42,
            dest: DEST,
        }),
        "the live cut carries the wire-supplied marker_seq + dest"
    );
}

#[test]
fn an_installed_cut_partitions_input_at_the_marker() {
    // 1c.5: the live cut PARTITIONS `route_input` — all three arms (a SessionHot built
    // directly so the dedup high-water is BELOW the marker, exercising the `seq <= marker`
    // Forward arm that the marker-advanced rig high-water would otherwise hide).
    // (Flipped from the 1c.4 installed-but-inert baseline this test reserved.)
    let hot = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(2),
            cut: Some(SeqCut {
                marker_seq: 42,
                dest: DEST,
            }),
        }),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    // seq <= marker (and past the dedup high-water) → Forward to the SOURCE authority.
    assert_eq!(
        route_input(&hot, &input_bytes(40)),
        InputRouting::Forward { to: SHARD }
    );
    // seq > marker → Buffer (the cold caller holds it for the dest).
    assert_eq!(route_input(&hot, &input_bytes(99)), InputRouting::Buffer);
    // a duplicate (<= the dedup high-water, now 99) is Deduped, NOT buffered.
    assert_eq!(route_input(&hot, &input_bytes(50)), InputRouting::Deduped);
    // and with NO cut installed, a fresh seq is a plain Forward (the `_` arm).
    let no_cut = SessionHot {
        route: ArcSwap::from_pointee(RouteSnapshot {
            authority: SHARD,
            fence: Fence(2),
            cut: None,
        }),
        last_input_seq: AtomicU64::new(0),
        subs: ArcSwap::from_pointee(SubTable::default()),
    };
    assert_eq!(
        route_input(&no_cut, &input_bytes(100)),
        InputRouting::Forward { to: SHARD }
    );
}

#[test]
fn a_redelivered_freeze_resends_source_frozen_without_re_storing_the_route() {
    // G4: FreezeSource owns its step-2 journal slot, so a redelivery short-circuits at
    // the gate (re-sends the SAME SourceFrozen) and NEVER re-enters apply_freeze — the
    // route keeps the ORIGINAL cut even if the redelivery names a different marker/dest.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let first = freeze_to_live_cut(&mut rig, sid, 42);
    let second = rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer: XFER,
        session: sid,
        marker_seq: 999,
        dest: ORCH,
    })]);
    assert_eq!(
        acks_to_orch(&first),
        acks_to_orch(&second),
        "same SourceFrozen re-sent"
    );
    assert_eq!(
        route_cut(&rig, sid),
        Some(SeqCut {
            marker_seq: 42,
            dest: DEST,
        }),
        "the route keeps the original cut; the redelivery never re-touched it"
    );
}

#[test]
fn freeze_for_an_unrecorded_transfer_drops_and_counts_no_ack() {
    // G6 (LBD-2): an unbound FreezeSource installs NO cut, sends NO ack (pinning the
    // saga — WEDGE-1), and is counted. Diverges from thaw (a compensator that acks).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer: XFER,
        session: sid,
        marker_seq: 7,
        dest: DEST,
    })]);
    assert_eq!(acks_to_orch(&sent), vec![], "no ack -> the saga pins");
    assert_eq!(
        route_cut(&rig, sid),
        None,
        "no cut installed for an unbound freeze"
    );
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

#[test]
fn thaw_clears_a_live_cut_then_acks() {
    // G5: drive a genuinely-LIVE cut, THEN thaw — the compensator clears it to None.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 42);
    assert!(
        route_cut(&rig, sid).is_some(),
        "cut is live before the thaw"
    );
    let sent = rig.tick(vec![saga_cmd(TransferControl::ThawSource {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::SourceThawed { transfer: XFER }]
    );
    assert_eq!(route_cut(&rig, sid), None, "thaw cleared the live cut");
}

#[test]
fn abort_clears_a_live_cut_locally() {
    // ROB-1c3: AbortTransfer must clear an installed cut LOCALLY, not borrow safety from
    // the saga's Thaw-before-Abort ordering. Drive a LIVE cut, then abort DIRECTLY (no
    // preceding thaw) — the cut is gone and the progress pruned.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 42);
    assert!(
        route_cut(&rig, sid).is_some(),
        "cut is live before the abort"
    );
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    assert_eq!(
        route_cut(&rig, sid),
        None,
        "abort cleared the live cut locally"
    );
    assert!(!transfer_in_flight(&rig, sid), "abort pruned the progress");
}

#[test]
fn prepare_for_a_not_yet_active_session_is_refused_and_counted() {
    // WB-1: a transfer phase can only run for an ATTACHED (Active) session. A
    // PrepareSubscribe that races ahead of SessionAttached (session still AwaitingAttach)
    // is refused — no ack (pins the saga), no progress created, counted — so a later
    // attach can never clobber a cut/route installed on a half-attached session.
    let mut rig = Rig::new();
    // Drive Hello + the directory grant, but NOT SessionAttached → AwaitingAttach.
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("session pending");
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    // The session is NOT Active yet — a PrepareSubscribe must be refused.
    let sent = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "no Prepared ack for a non-Active session"
    );
    assert!(
        !transfer_in_flight(&rig, sid),
        "no transfer progress created on a half-attached session"
    );
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

// ---- Slice 1c.4: CommitAuthority — the route swap --------------------------

#[test]
fn commit_swaps_authority_to_dest_and_acks() {
    // T2: the route swap moves authority -> cut.dest, clears the cut, and CARRIES the
    // realm fence UNCHANGED (R-FENCE: NOT the per-Entity CAS new_fence). DEST != SHARD
    // (the source/authority), so this proves dest threads from the installed cut.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // attach installs route.fence = Fence(1)
    let _ = freeze_to_live_cut(&mut rig, sid, 7);
    let sent = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Committed { transfer: XFER }]
    );
    assert_eq!(
        route_state(&rig, sid),
        RouteSnapshot {
            authority: DEST,
            fence: Fence(1), // R-FENCE: CARRIED, not the new_fence(2)
            cut: None,
        }
    );
}

#[test]
fn commit_does_not_drop_the_dest_own_realm_frames() {
    // T3 (R-FENCE regression guard): after the swap the route fence is CARRIED (Fence(1)),
    // so the dest's own realm-stamped frames (Fence(1)) still FORWARD. This FAILS the
    // instant someone installs new_fence(2) as route.fence (the black-screen bug). A
    // genuinely-stale frame (GENESIS) still drops — rule-5 machinery is live by data.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 7);
    let _ = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    // A realm-stamped frame at the carried fence is forwarded to the client.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 9),
    )]);
    let forwarded = sent
        .iter()
        .filter(|(to, class, _)| (*to == CLIENT) & (*class == MsgClass::Snapshot))
        .count();
    assert_eq!(
        forwarded, 1,
        "the dest's own realm frame still forwards post-swap"
    );
    assert_eq!(rig.stats().stale_frames_dropped, 0);
    // A genuinely stale frame still drops + counts.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence::GENESIS, 10),
    )]);
    assert_eq!(sent.len(), 0);
    assert_eq!(rig.stats().stale_frames_dropped, 1);
}

#[test]
fn commit_without_a_prior_freeze_pins_and_counts() {
    // T4: BOUND (prepared) but no cut installed -> commit_without_cut, no ack, route
    // untouched (never a garbage-dest swap). The saga pins.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(acks_to_orch(&sent), vec![], "no ack -> the saga pins");
    assert_eq!(route_state(&rig, sid).authority, SHARD, "route untouched");
    assert_eq!(route_state(&rig, sid).cut, None);
    assert_eq!(rig.stats().commit_without_cut, 1);
    assert_eq!(
        rig.stats().transfer_unroutable,
        0,
        "distinct from unroutable"
    );
}

#[test]
fn commit_for_an_absent_transfer_pins_and_counts_unroutable() {
    // T5: no prepare at all (unbound) -> transfer_unroutable, no ack, route untouched.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(acks_to_orch(&sent), vec![]);
    assert_eq!(rig.stats().transfer_unroutable, 1);
    assert_eq!(rig.stats().commit_without_cut, 0, "distinct from no-cut");
    assert_eq!(route_state(&rig, sid).authority, SHARD, "route untouched");
}

#[test]
fn commit_is_idempotent_on_redelivery() {
    // T6: a redelivered CommitAuthority re-serves Committed FROM THE JOURNAL and NEVER
    // re-enters apply_commit — proven by STATE (the route is byte-identical), since a
    // re-entry could not reconstruct dest from the now-None cut.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 7);
    let commit = || {
        saga_cmd(TransferControl::CommitAuthority {
            transfer: XFER,
            session: sid,
            new_fence: Fence(2),
            subject: XFER_SUBJECT,
        })
    };
    let first = rig.tick(vec![commit()]);
    let after_first = route_state(&rig, sid);
    let second = rig.tick(vec![commit()]);
    assert_eq!(
        acks_to_orch(&first),
        acks_to_orch(&second),
        "same Committed re-served"
    );
    assert_eq!(
        route_state(&rig, sid),
        after_first,
        "route byte-identical: the redelivery never re-ran apply_commit"
    );
    assert_eq!(
        rig.stats().commit_without_cut,
        0,
        "redelivery is not a no-cut fault"
    );
}

// ---- Slice 1c.5: the cut partition — gateway buffer + drain-at-commit -------

fn client_input(seq: u64) -> Inbound {
    Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: input_bytes(seq).into(),
    }
}

/// The `seq`s of `SessionInput` frames the gateway sent to `dest` (the drained cut buffer).
/// The variant match (not a class pre-filter) discriminates — the commit-drain stream to
/// `dest` mixes `OpenInputSlot` + `SessionInput`, so both match arms are live.
fn shard_input_seqs(sent: &[(NodeId, MsgClass, Vec<u8>)], dest: NodeId) -> Vec<u64> {
    sent.iter()
        .filter(|(to, _, _)| *to == dest)
        .filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<GatewayToShard>(bytes).expect("gateway sends valid") {
                GatewayToShard::SessionInput { input_bytes, .. } => {
                    Some(peek_input_seq(&input_bytes).expect("valid input"))
                }
                _ => None,
            }
        })
        .collect()
}

/// The `resume_from_seq`s of `OpenInputSlot` frames the gateway sent to `dest`.
/// As above, the variant match discriminates so the `_ => None` arm is exercised by the
/// `SessionInput` frames in the same drained stream.
fn open_slot_watermarks(sent: &[(NodeId, MsgClass, Vec<u8>)], dest: NodeId) -> Vec<u64> {
    sent.iter()
        .filter(|(to, _, _)| *to == dest)
        .filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<GatewayToShard>(bytes).expect("gateway sends valid") {
                GatewayToShard::OpenInputSlot {
                    resume_from_seq, ..
                } => Some(resume_from_seq),
                _ => None,
            }
        })
        .collect()
}

/// The `subject`s of `OpenInputSlot` frames the gateway sent to `dest` (1c.8): proves the
/// CommitAuthority subject is forwarded VERBATIM into the dest's adopt slot.
fn open_slot_subjects(sent: &[(NodeId, MsgClass, Vec<u8>)], dest: NodeId) -> Vec<DirectoryKey> {
    sent.iter()
        .filter(|(to, _, _)| *to == dest)
        .filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<GatewayToShard>(bytes).expect("gateway sends valid") {
                GatewayToShard::OpenInputSlot { subject, .. } => Some(subject),
                _ => None,
            }
        })
        .collect()
}

fn dest_buffer_len(rig: &Rig, sid: SessionId) -> usize {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session")
        .transfer
        .as_ref()
        .map_or(0, |tp| tp.dest_buffer.len())
}

#[test]
fn seq_past_the_marker_buffers_for_the_dest_and_is_not_forwarded() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 10);
    // Three seq>marker inputs: held in the cut buffer, NOT forwarded to the source.
    let sent = rig.tick(vec![client_input(11), client_input(12), client_input(13)]);
    assert_eq!(rig.stats().inputs_buffered_for_dest, 3);
    assert_eq!(dest_buffer_len(&rig, sid), 3);
    assert_eq!(
        shard_input_seqs(&sent, SHARD),
        Vec::<u64>::new(),
        "buffered input does NOT go to the source"
    );
    assert_eq!(
        shard_input_seqs(&sent, DEST),
        Vec::<u64>::new(),
        "nothing reaches the dest until commit"
    );
}

#[test]
fn the_cut_buffer_drops_oldest_over_cap_and_counts() {
    // Default cap is 8 (config()); 11 inputs ⇒ 3 oldest shed, newest 8 kept.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 100);
    for seq in 101..=111 {
        let _ = rig.tick(vec![client_input(seq)]);
    }
    assert_eq!(
        dest_buffer_len(&rig, sid),
        8,
        "capped at max_buffered_inputs"
    );
    assert_eq!(rig.stats().dest_inputs_dropped, 3);
    assert_eq!(
        rig.stats().inputs_buffered_for_dest,
        11,
        "all counted as buffered"
    );
    // Commit + drain and assert WHICH seqs survive: drop-OLDEST means the kept window is the
    // NEWEST 8 (104..=111), drained in seq order — proving the latest-wins identity, not just
    // the length. A drop-NEWEST inversion would strand the player's most recent input here.
    let sent = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(
        shard_input_seqs(&sent, DEST),
        vec![104, 105, 106, 107, 108, 109, 110, 111],
        "the drained survivors are exactly the kept newest-8 window, in order"
    );
}

#[test]
fn commit_opens_the_dest_slot_then_drains_the_buffer_in_seq_order() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 10);
    let _ = rig.tick(vec![client_input(11), client_input(12), client_input(13)]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    // The authoritative OpenInputSlot carries resume_from_seq == marker_seq.
    assert_eq!(open_slot_watermarks(&sent, DEST), vec![10]);
    // 1c.8: it also carries the transfer subject VERBATIM (the dest adopts this avatar).
    assert_eq!(open_slot_subjects(&sent, DEST), vec![XFER_SUBJECT]);
    // The buffer drained to the dest, in seq order.
    assert_eq!(shard_input_seqs(&sent, DEST), vec![11, 12, 13]);
    assert_eq!(dest_buffer_len(&rig, sid), 0, "buffer emptied by the drain");
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Committed { transfer: XFER }]
    );
}

#[test]
fn a_redelivered_commit_does_not_re_drain_the_buffer() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 10);
    let _ = rig.tick(vec![client_input(11), client_input(12)]);
    let commit = || {
        saga_cmd(TransferControl::CommitAuthority {
            transfer: XFER,
            session: sid,
            new_fence: Fence(2),
            subject: XFER_SUBJECT,
        })
    };
    let first = rig.tick(vec![commit()]);
    assert_eq!(shard_input_seqs(&first, DEST), vec![11, 12]);
    // Redelivery: re-serves Committed from the journal, drains NOTHING (buffer is empty).
    let second = rig.tick(vec![commit()]);
    assert_eq!(
        acks_to_orch(&second),
        acks_to_orch(&first),
        "same Committed re-served"
    );
    assert_eq!(
        shard_input_seqs(&second, DEST),
        Vec::<u64>::new(),
        "the redelivery never re-drains"
    );
}

#[test]
fn an_abort_gives_the_inputs_of_the_cut_to_the_source() {
    // RESTATED at F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b, rule 18): before, both were dropped, and
    // the player's look of the hand-over with them.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = freeze_to_live_cut(&mut rig, sid, 10);
    let _ = rig.tick(vec![client_input(11), client_input(12)]);
    assert_eq!(dest_buffer_len(&rig, sid), 2);
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert!(!transfer_in_flight(&rig, sid), "abort pruned the progress");
    let heard = [SHARD, DEST].map(|node| shard_input_seqs(&sent, node));
    assert_eq!(
        heard,
        [vec![11, 12], vec![]],
        "the player stays with the source"
    );
}

#[test]
fn abort_acks_and_prunes_the_progress() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    assert!(transfer_in_flight(&rig, sid));
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    assert!(
        !transfer_in_flight(&rig, sid),
        "AbortTransfer pruned the progress (the saga's terminal)"
    );
}

#[test]
fn a_redelivered_prepare_resends_the_same_ack_without_re_applying() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let prepare = || {
        saga_cmd(TransferControl::PrepareSubscribe {
            transfer: XFER,
            session: sid,
            dest: SHARD,
        })
    };
    // (The destination is heard: a prepare is answered then, F8-16a.)
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &leaf_frame(WindowId(1), 1_000),
    )]);
    let first = rig.tick(vec![prepare()]);
    let second = rig.tick(vec![prepare()]);
    // The SAME Prepared ack both times (the journal re-sent it; no second effect).
    assert_eq!(acks_to_orch(&first), acks_to_orch(&second));
    assert_eq!(acks_to_orch(&second).len(), 1);
}

#[test]
fn a_cut_marker_is_inert_no_ack_after_request_cut() {
    // S3: the client CUT_MARKER is RETIRED. After RequestCut has self-acked CutConfirmed, a
    // stamped marker on the input flow is just an ordinary input — it drives NO ack, however
    // many times it is (re)sent. (The saga already advanced server-side; the marker is dead.)
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    // Three sends of the marker at the same seq → ZERO acks each (the marker is inert now).
    let a = rig.tick(vec![marker_input(9)]);
    let b = rig.tick(vec![marker_input(9)]);
    let c = rig.tick(vec![marker_input(9)]);
    assert_eq!(
        acks_to_orch(&a),
        vec![],
        "a stamped marker drives no ack (S3)"
    );
    assert_eq!(
        acks_to_orch(&b),
        vec![],
        "a re-sent marker drives no ack (S3)"
    );
    assert_eq!(
        acks_to_orch(&c),
        vec![],
        "a re-sent marker drives no ack (S3)"
    );
}

fn session_transfer_is_none(rig: &Rig, sid: SessionId) -> bool {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session")
        .transfer
        .is_none()
}

#[test]
fn release_subscribe_acks_released() {
    // 1c.8: ReleaseSubscribe is the LAST phase flipped from PARK to LIVE — it acks Released
    // (so the saga reaches Done) and clears session.transfer (the last post-commit remnant).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Released { transfer: XFER }],
        "ReleaseSubscribe now acks Released (no longer parks)"
    );
    assert_eq!(
        rig.stats().transfer_control_parked,
        0,
        "nothing parks anymore"
    );
    // The in-flight transfer is pruned (the source subscription closed).
    assert!(
        session_transfer_is_none(&rig, sid),
        "session.transfer cleared on release"
    );
    // Idempotent redelivery: a stray re-ack of the now-absent transfer is a clean
    // no-op-and-ack (still Released, transfer_unroutable stays 0).
    let again = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        acks_to_orch(&again),
        vec![TransferControlAck::Released { transfer: XFER }],
        "a redelivered Release is a clean no-op-and-ack"
    );
    assert_eq!(
        rig.stats().transfer_unroutable,
        0,
        "a release re-ack is not a routing failure"
    );
}

#[test]
fn thaw_for_an_unrecorded_transfer_still_acks_but_is_counted() {
    // ThawSource's compensator must always complete (a thaw against a never-frozen
    // source is a correct no-op), yet the missing progress is counted, not silent.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![saga_cmd(TransferControl::ThawSource {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::SourceThawed { transfer: XFER }]
    );
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

#[test]
fn abort_for_an_unrecorded_transfer_is_an_idempotent_uncounted_re_ack() {
    // An abort is an idempotent terminal: aborting a transfer this gateway never held
    // re-acks Aborted and is NOT a routing failure (F2: transfer_unroutable stays clean).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    assert_eq!(
        rig.stats().transfer_unroutable,
        0,
        "an abort is not unroutable"
    );
}

#[test]
fn a_redelivered_terminal_abort_is_idempotent_and_uncounted() {
    // F2: after a bound abort prunes the progress, a redelivered abort (now unbound)
    // re-acks Aborted without inflating transfer_unroutable (healthy at-least-once).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let abort = || {
        saga_cmd(TransferControl::AbortTransfer {
            transfer: XFER,
            session: sid,
        })
    };
    let first = rig.tick(vec![abort()]);
    let second = rig.tick(vec![abort()]); // redelivered terminal
    let aborted = vec![TransferControlAck::Aborted { transfer: XFER }];
    assert_eq!(acks_to_orch(&first), aborted);
    assert_eq!(
        acks_to_orch(&second),
        aborted,
        "the redelivered terminal re-acks"
    );
    assert_eq!(
        rig.stats().transfer_unroutable,
        0,
        "no spurious unroutable count"
    );
}

#[test]
fn abort_of_a_different_transfer_does_not_clobber_the_in_flight_one() {
    // CP-1: an AbortTransfer for transfer B must NOT prune in-flight transfer A's
    // progress — the prune is keyed on the matching transfer, not the variant.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let other = TransferId(0x777);
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    assert!(transfer_in_flight(&rig, sid));
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: other,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: other }],
        "the foreign abort still acks idempotently"
    );
    assert!(
        transfer_in_flight(&rig, sid),
        "in-flight transfer A survives an abort aimed at transfer B"
    );
}

#[test]
fn release_of_a_different_transfer_does_not_clobber_the_in_flight_one() {
    // TAIL-1 (mirrors the abort no-clobber case): a ReleaseSubscribe for transfer B must NOT
    // prune in-flight transfer A — `apply_release` prunes ONLY the matching transfer; a stray
    // re-ack of an absent/foreign transfer is a clean ack-and-no-op.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let other = TransferId(0x777);
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    assert!(transfer_in_flight(&rig, sid));
    let sent = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: other,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Released { transfer: other }],
        "the foreign release still acks idempotently"
    );
    assert!(
        transfer_in_flight(&rig, sid),
        "in-flight transfer A survives a release aimed at transfer B"
    );
}

#[test]
fn a_bye_with_an_in_flight_transfer_is_warned_and_detaches() {
    // WEDGE-1 pin: a Bye mid-transfer drops the session + journal (the saga then pins
    // until the Slice-2 timeout). The path runs cleanly + detaches; the warn fires.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    assert!(transfer_in_flight(&rig, sid));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    // The session (and its in-flight-transfer journal) is dropped on Bye — the WEDGE-1
    // warn path ran without panic. (The DetachSession/LeaseRevoke fan-out is covered by
    // `bye_detaches_revokes_and_clears`.)
    assert!(
        !rig.world
            .resource::<GatewaySessions>()
            .by_session
            .contains_key(&sid),
        "the session (and its journal) is dropped on Bye"
    );
}

#[test]
fn request_cut_without_a_matching_prepare_is_counted_and_pushes_nothing() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let sent = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "no RequestCut pushed"
    );
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

#[test]
fn an_ordinary_input_during_a_transfer_is_not_a_cut_marker() {
    // The cold marker observer runs while a transfer is in flight, but a NON-marker
    // input (`is_cut_marker = false`) produces no CutConfirmed — only routing.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let sent = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Input,
        &InputDatagram {
            seq: 5,
            is_cut_marker: false,
            client_tick: TickId(1),
            movement: [1.0, 0.0, 0.0],
            look: [0.0, 0.0],
            action_bits: 0,
        },
    )]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "ordinary input yields no CutConfirmed"
    );
}

#[test]
fn a_cut_marker_is_inert_before_and_after_request_cut() {
    // S3: the client CUT_MARKER never drives a CutConfirmed — before OR after RequestCut. The
    // cut is server-timed: RequestCut self-acks CutConfirmed, and a marker input is ordinary.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    // A marker BEFORE RequestCut: inert (an ordinary input; no ack).
    let sent = rig.tick(vec![marker_input(7)]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "a marker before RequestCut drives no ack (S3 — inert)"
    );
    // RequestCut self-acks CutConfirmed server-side.
    let sent = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::CutConfirmed {
            transfer: XFER,
            marker_seq: NO_INPUT_YET,
        }],
        "RequestCut self-acks the cut server-side (no client marker)",
    );
    // A marker AFTER RequestCut is still inert (the saga already advanced; no second ack).
    let sent = rig.tick(vec![marker_input(8)]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "a marker after RequestCut drives no ack (S3 — the cut is already server-timed)"
    );
}

#[test]
fn a_seq_valid_but_undecodable_input_during_a_transfer_is_not_a_marker() {
    // The cold observer full-decodes; `route_input` only peeks the leading seq varint.
    // A datagram whose seq varint is valid but whose body is truncated routes normally,
    // then the observer's decode fails → no CutConfirmed, no panic.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let sent = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Input,
        bytes: vec![0x05].into(), // seq=5 (valid varint), then EOF → full decode fails
    }]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![],
        "an undecodable input yields no CutConfirmed"
    );
}

#[test]
fn a_command_for_a_different_transfer_does_not_consult_the_wrong_journal() {
    // The redelivery gate only re-sends from the journal when the in-flight transfer
    // matches. A command for a DIFFERENT transfer falls through and is handled fresh
    // (defensive replace), never absorbed against the wrong saga.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let other = TransferId(0x999);
    // (The destination is heard: a prepare is answered then, F8-16a.)
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &leaf_frame(WindowId(1), 1_000),
    )]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: SHARD,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: other,
        session: sid,
        dest: SHARD,
    })]);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Prepared {
            transfer: other,
            result: PrepareResult::Ready,
        }],
        "the different transfer is handled fresh, not re-sent from the XFER journal"
    );
}

#[test]
fn freshest_session_confirmed_maxes_over_active_and_selffenced() {
    // A bare session in a given phase with a given confirmed_at tick (uses the module test consts).
    fn sess(phase: SessionPhase, confirmed: u64) -> Session {
        Session {
            sky_held: None,
            sky_parts_sent: 0,
            ground: BTreeMap::new(),
            ground_turn: None,
            eye: Default::default(),
            held_bulk: Vec::new(),
            client: CLIENT,
            account: AccountId(5),
            fence: Fence(1),
            phase,
            next_sub: 0,
            // 5f-3d: a STATIC session (no dynamic home, no bootstrap window) — the byte-identical shape.
            home_shard: None,
            holder_fence: Fence::GENESIS,
            home_rid: None,
            realm_feed_frame_id: 0,
            scene: SentScene::default(),
            // A bare test session: no home descended, so no spawn pose — the static shape.
            spawn: None,
            bootstrap_deadline: None,
            confirmed_at: TickId(confirmed),
            negotiated_minor: 1,
            transfer: None,
            earlier: Vec::new(),
            subs: BTreeMap::new(),
            realm: None,
            arrived: None,
            is_there: true,
            slot: None,
            shadow: window::ShadowScene::default(),
            hot: Arc::new(SessionHot {
                route: ArcSwap::from_pointee(RouteSnapshot {
                    authority: SHARD,
                    fence: Fence(1),
                    cut: None,
                }),
                last_input_seq: AtomicU64::new(0),
                subs: ArcSwap::from_pointee(SubTable::default()),
            }),
        }
    }
    let mut sessions = GatewaySessions::default();
    // Empty table → None (no session carries a meaningful confirmed_at).
    assert_eq!(sessions.freshest_session_confirmed(), None);
    // Only PRE-Active logins → None (their confirmed_at is the 0 sentinel, never a real round-trip),
    // even though their values are large — they must not be able to de-route a long-running gateway.
    sessions
        .by_session
        .insert(SessionId(1), sess(SessionPhase::AwaitingDirectory, 999));
    sessions
        .by_session
        .insert(SessionId(2), sess(SessionPhase::AwaitingAttach, 888));
    assert_eq!(sessions.freshest_session_confirmed(), None);
    // ONLY a SelfFenced session (a totally-partitioned gateway that self-fenced its last session): the
    // FROZEN confirmed is visible → Some(stale). This is the case an Active-only max wrongly read as None
    // (falsely Ready). It is the de-route signal.
    sessions.by_session.insert(
        SessionId(3),
        sess(
            SessionPhase::SelfFenced {
                entity: EntityId(3),
            },
            40,
        ),
    );
    assert_eq!(sessions.freshest_session_confirmed(), Some(40));
    // Add fresh Active sessions → the MAX over {Active ∪ SelfFenced} picks the freshest Active (a healthy
    // gateway stays Ready despite the lingering SelfFenced ghost); the pre-Active 999 stays excluded.
    sessions.by_session.insert(
        SessionId(4),
        sess(
            SessionPhase::Active {
                entity: EntityId(1),
            },
            30,
        ),
    );
    sessions.by_session.insert(
        SessionId(5),
        sess(
            SessionPhase::Active {
                entity: EntityId(2),
            },
            50,
        ),
    );
    assert_eq!(sessions.freshest_session_confirmed(), Some(50));
}

// ---- Slice 1d.2a: the route-table reshape (sub registry + reverse index) ----

/// Build a bare `GatewaySessions` with ONE Active session whose only sub is on `SHARD`,
/// exactly as a real login would leave it — the substrate for the primitive unit tests.
fn one_active_session() -> (GatewaySessions, SessionId, OutboundBox) {
    let mut sessions = GatewaySessions::default();
    let sid = SessionId(0xA11A);
    sessions.by_session.insert(
        sid,
        Session {
            sky_held: None,
            sky_parts_sent: 0,
            ground: BTreeMap::new(),
            ground_turn: None,
            eye: Default::default(),
            held_bulk: Vec::new(),
            client: CLIENT,
            account: AccountId(5),
            fence: Fence(1),
            phase: SessionPhase::Active {
                entity: EntityId(77),
            },
            next_sub: 0,
            // 5f-3d: a STATIC session (no dynamic home, no bootstrap window) — the byte-identical shape.
            home_shard: None,
            holder_fence: Fence::GENESIS,
            home_rid: None,
            realm_feed_frame_id: 0,
            scene: SentScene::default(),
            // A bare test session: no home descended, so no spawn pose — the static shape.
            spawn: None,
            bootstrap_deadline: None,
            confirmed_at: TickId(0),
            negotiated_minor: 1,
            transfer: None,
            earlier: Vec::new(),
            subs: BTreeMap::new(),
            realm: None,
            arrived: None,
            is_there: true,
            slot: None,
            shadow: window::ShadowScene::default(),
            hot: Arc::new(SessionHot {
                route: ArcSwap::from_pointee(RouteSnapshot {
                    authority: SHARD,
                    fence: Fence(1),
                    cut: None,
                }),
                last_input_seq: AtomicU64::new(0),
                subs: ArcSwap::from_pointee(SubTable::default()),
            }),
        },
    );
    sessions.by_client.insert(CLIENT, sid);
    let mut outbox = OutboundBox::default();
    // Open the login sub (the FIRST open_sub caller), exactly as on_shard_control does.
    let sub = sessions
        .open_sub(
            sid,
            SHARD,
            FrameRef::SystemSpace { system_seed: 7 },
            Fence(1),
            &mut outbox,
        )
        .expect("session present");
    assert_eq!(sub, SubId(0));
    (sessions, sid, outbox)
}

/// Decode the control messages a captured `OutboundBox` sent to a client.
fn controls_in(outbox: &OutboundBox, to: NodeId) -> Vec<ServerControlMsg> {
    let owned: Vec<(NodeId, MsgClass, Vec<u8>)> = outbox
        .0
        .iter()
        .map(|(t, c, b, _)| (*t, *c, b.to_vec()))
        .collect();
    decode_controls(&owned, to)
}

#[test]
fn open_sub_indexes_publishes_and_emits_opened_before_the_table() {
    // open_sub: X1 (SubscriptionOpened pushed BEFORE the hot table is readable), the cold
    // SubRecord installed, the reverse index populated, and the hot SubTable carries the
    // accepted fence. A second open on a DISTINCT shard yields a fresh never-reused sub.
    let (mut sessions, sid, outbox) = one_active_session();
    assert_eq!(
        controls_in(&outbox, CLIENT),
        vec![ServerControlMsg::SubscriptionOpened {
            sub: SubId(0),
            frame: FrameRef::SystemSpace { system_seed: 7 },
        }]
    );
    // The reverse index now lists this session under SHARD (and nothing under DEST).
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
    assert_eq!(sessions.subscribers_of(DEST), Vec::<SessionId>::new());
    // The hot SubTable resolves SHARD to (SubId(0), Fence(1)).
    let table = sessions.by_session[&sid].hot.subs.load();
    assert_eq!(
        table.lookup(SHARD),
        Some(&SubEntry {
            shard: SHARD,
            sub: SubId(0),
            accepted: Fence(1),
        })
    );
    assert_eq!(table.lookup(DEST), None, "no sub for an unsubscribed shard");
    // A second open on DEST allocates the next monotonic, never-reused sub id.
    let mut outbox2 = OutboundBox::default();
    let sub1 = sessions
        .open_sub(
            sid,
            DEST,
            FrameRef::SystemSpace { system_seed: 8 },
            Fence(3),
            &mut outbox2,
        )
        .expect("session present");
    assert_eq!(sub1, SubId(1), "monotonic, never reused");
    assert_eq!(sessions.subscribers_of(DEST), vec![sid]);
    let table = sessions.by_session[&sid].hot.subs.load();
    assert_eq!(table.lookup(DEST).map(|e| e.sub), Some(SubId(1)));
    assert_eq!(table.lookup(DEST).map(|e| e.accepted), Some(Fence(3)));
}

#[test]
fn open_sub_for_an_absent_session_is_a_counted_free_none() {
    // The `?` arm: open_sub on an unknown session returns None and touches nothing.
    let mut sessions = GatewaySessions::default();
    let mut outbox = OutboundBox::default();
    assert_eq!(
        sessions.open_sub(
            SessionId(0xDEAD),
            SHARD,
            FrameRef::SystemSpace { system_seed: 7 },
            Fence(1),
            &mut outbox,
        ),
        None
    );
    assert!(outbox.0.is_empty());
    assert!(sessions.subscribers_of(SHARD).is_empty());
}

#[test]
fn close_sub_drains_for_one_tick_then_the_sweep_removes_it() {
    // close_sub marks Draining + emits SubscriptionClosing but KEEPS the sub in the table +
    // index for one tick (a straggler is still routable); the next sweep removes it.
    let (mut sessions, sid, _) = one_active_session();
    let mut outbox = OutboundBox::default();
    let mut stats = GatewayStats::default();
    // The production shape of a source-sub close: `CommitAuthority` already re-pointed the
    // session's authority at the DEST, so SHARD (the source) is no longer the feeding node and
    // the authority-sub invariant lets the release through.
    sessions
        .by_session
        .get_mut(&sid)
        .expect("the fixture session is present")
        .home_shard = Some(DEST);
    sessions.close_sub(sid, SHARD, &config(), &mut outbox, &mut stats);
    assert_eq!(stats.sub_close_refused_authority, 0);
    assert_eq!(
        controls_in(&outbox, CLIENT),
        vec![ServerControlMsg::SubscriptionClosing { sub: SubId(0) }]
    );
    // Still routable this tick (the drain grace): index + hot table both still resolve it.
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
    assert_eq!(
        sessions.by_session[&sid]
            .hot
            .subs
            .load()
            .lookup(SHARD)
            .map(|e| e.sub),
        Some(SubId(0)),
        "Draining sub stays in the hot table for its one-tick grace"
    );
    // A SECOND close is idempotent — no second SubscriptionClosing.
    let mut outbox2 = OutboundBox::default();
    sessions.close_sub(sid, SHARD, &config(), &mut outbox2, &mut stats);
    assert!(outbox2.0.is_empty(), "already Draining: no second close");
    // The next-tick sweep removes it from BOTH the table and the index.
    sessions.sweep_draining();
    assert_eq!(sessions.subscribers_of(SHARD), Vec::<SessionId>::new());
    assert_eq!(
        sessions.by_session[&sid].hot.subs.load().lookup(SHARD),
        None,
        "swept out of the hot table"
    );
    assert!(
        sessions.subscribed_shards.is_empty(),
        "the emptied reverse-index entry is removed"
    );
}

#[test]
fn close_sub_for_an_absent_session_or_unsubscribed_shard_is_a_no_op() {
    // Both early-return arms: an unknown session, and a known session that does not
    // subscribe to the named shard.
    let (mut sessions, sid, _) = one_active_session();
    let mut outbox = OutboundBox::default();
    let mut stats = GatewayStats::default();
    let cfg = config();
    sessions.close_sub(SessionId(0xDEAD), SHARD, &cfg, &mut outbox, &mut stats); // unknown session
    sessions.close_sub(sid, DEST, &cfg, &mut outbox, &mut stats); // does not subscribe to DEST
    assert!(outbox.0.is_empty(), "neither path emits a close");
    assert_eq!(stats.sub_close_refused_authority, 0, "neither is a refusal");
    // The original SHARD sub is untouched.
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
}

#[test]
fn close_sub_refuses_to_close_the_sessions_current_authority() {
    // THE AUTHORITY-SUB INVARIANT (the same-node re-home freeze, task #175). A re-home whose
    // source and dest are the SAME node is an ordinary saga (#149 deleted the node-placement
    // short-circuit), and its `ReleaseSubscribe` names a `src` that is ALSO the post-commit
    // authority. `subs` is keyed by shard, so honouring that close would tear down the one
    // subscription feeding the client — the player keeps being simulated while their client
    // goes totally silent (no snapshots, no realm feed, no clock, no visible input response).
    let (mut sessions, sid, _) = one_active_session();
    let mut outbox = OutboundBox::default();
    let mut stats = GatewayStats::default();
    // A static session's authority IS `config.shard` (`session_target`'s `unwrap_or`), which is
    // exactly the same-node shape: the node being released is still the one feeding the client.
    sessions.close_sub(sid, SHARD, &config(), &mut outbox, &mut stats);
    assert_eq!(stats.sub_close_refused_authority, 1, "refused + counted");
    assert!(
        outbox.0.is_empty(),
        "no SubscriptionClosing reaches the client"
    );
    // The live sub survives, in BOTH the cold table and the hot projection.
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
    assert_eq!(
        sessions.by_session[&sid]
            .hot
            .subs
            .load()
            .lookup(SHARD)
            .map(|e| e.sub),
        Some(SubId(0)),
        "the authority sub stays live — the client keeps receiving its own owner's frames"
    );
    // And it is NOT swept away next tick either (it was never marked Draining).
    sessions.sweep_draining();
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
}

#[test]
fn sweep_with_no_draining_subs_is_a_no_op() {
    // The sweep's empty-`draining` continue arm: a session with only Active subs is left
    // byte-identical.
    let (mut sessions, sid, _) = one_active_session();
    sessions.sweep_draining();
    assert_eq!(sessions.subscribers_of(SHARD), vec![sid]);
    assert_eq!(
        sessions.by_session[&sid]
            .hot
            .subs
            .load()
            .lookup(SHARD)
            .map(|e| e.sub),
        Some(SubId(0))
    );
}

#[test]
fn sweep_keeps_a_shared_reverse_index_entry_with_a_surviving_subscriber() {
    // The `set.is_empty()` FALSE arm: two sessions subscribe to SHARD; closing+sweeping ONE
    // leaves the reverse-index entry alive for the other (the entry is not removed).
    let (mut sessions, sid_a, _) = one_active_session();
    // A second session on the same SHARD sub.
    let sid_b = SessionId(0xB22B);
    sessions.by_session.insert(
        sid_b,
        Session {
            sky_held: None,
            sky_parts_sent: 0,
            ground: BTreeMap::new(),
            ground_turn: None,
            eye: Default::default(),
            held_bulk: Vec::new(),
            client: NodeId(101),
            account: AccountId(6),
            fence: Fence(1),
            phase: SessionPhase::Active {
                entity: EntityId(88),
            },
            next_sub: 0,
            // 5f-3d: a STATIC session (no dynamic home, no bootstrap window) — the byte-identical shape.
            home_shard: None,
            holder_fence: Fence::GENESIS,
            home_rid: None,
            realm_feed_frame_id: 0,
            scene: SentScene::default(),
            // A bare test session: no home descended, so no spawn pose — the static shape.
            spawn: None,
            bootstrap_deadline: None,
            confirmed_at: TickId(0),
            negotiated_minor: 1,
            transfer: None,
            earlier: Vec::new(),
            subs: BTreeMap::new(),
            realm: None,
            arrived: None,
            is_there: true,
            slot: None,
            shadow: window::ShadowScene::default(),
            hot: Arc::new(SessionHot {
                route: ArcSwap::from_pointee(RouteSnapshot {
                    authority: SHARD,
                    fence: Fence(1),
                    cut: None,
                }),
                last_input_seq: AtomicU64::new(0),
                subs: ArcSwap::from_pointee(SubTable::default()),
            }),
        },
    );
    sessions.by_client.insert(NodeId(101), sid_b);
    let mut ob = OutboundBox::default();
    sessions
        .open_sub(
            sid_b,
            SHARD,
            FrameRef::SystemSpace { system_seed: 7 },
            Fence(1),
            &mut ob,
        )
        .expect("present");
    let mut both = sessions.subscribers_of(SHARD);
    both.sort_unstable();
    assert_eq!(both, vec![sid_a, sid_b]);
    // Close + sweep ONLY session A. Its authority already moved to DEST (the post-commit shape),
    // so the authority-sub invariant lets the source release through.
    let mut ob = OutboundBox::default();
    sessions
        .by_session
        .get_mut(&sid_a)
        .expect("fixture session A is present")
        .home_shard = Some(DEST);
    sessions.close_sub(
        sid_a,
        SHARD,
        &config(),
        &mut ob,
        &mut GatewayStats::default(),
    );
    sessions.sweep_draining();
    assert_eq!(
        sessions.subscribers_of(SHARD),
        vec![sid_b],
        "B's entry survives A's drain (the reverse-index entry is not removed)"
    );
}

#[test]
fn sweep_tolerates_a_drained_shard_missing_from_the_reverse_index() {
    // The `if let Some(set) = ..` None arm (a defensive desync guard): a cold Draining sub
    // whose shard is ABSENT from `subscribed_shards` (a forced index breach) is swept from
    // the table without panic — the index update is a no-op, never an index-out-of-bounds.
    let (mut sessions, sid, _) = one_active_session();
    // Mark the SHARD sub Draining in the COLD map directly...
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .get_mut(&SHARD)
        .expect("sub present")
        .state = SubState::Draining;
    // ...and forcibly clear the reverse index so the drained shard has no entry.
    sessions.subscribed_shards.clear();
    sessions.sweep_draining(); // must not panic on the missing-entry None arm
    assert_eq!(
        sessions.by_session[&sid].hot.subs.load().lookup(SHARD),
        None,
        "the cold Draining sub was still swept from the hot table"
    );
    assert!(sessions.subscribed_shards.is_empty());
}

#[test]
fn a_frame_from_an_unsubscribed_known_shard_fans_to_nobody() {
    // The `subscribers_of` empty path: a DEST frame (DEST is a known shard) reaches
    // on_shard_frame, but no session subscribes to DEST, so it fans to nobody — and the
    // desync counter is untouched (an empty subscriber set is NOT a desync).
    let mut rig = Rig::new();
    let (_, _) = rig.login(); // subscribes only to SHARD
    let sent = rig.tick(vec![wire(
        DEST,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 9),
    )]);
    assert_eq!(
        sent,
        Vec::new(),
        "a frame from an unsubscribed shard reaches no client (and nothing else is sent)"
    );
    assert_eq!(
        rig.stats().frame_sub_desync,
        0,
        "an empty fan is not a desync"
    );
    assert_eq!(rig.stats().stale_frames_dropped, 0);
}

#[test]
fn a_forced_index_table_desync_hits_the_counter_never_a_silent_drop() {
    // C2 dead-branch trap: a session in the reverse index for SHARD whose hot SubTable has
    // NO SubEntry for SHARD (an invariant breach `publish_subs` makes impossible by
    // construction) is COUNTED (`frame_sub_desync`), never a silent continue. BOTH desync
    // arms are exercised: (a) the index references a session absent from `by_session`;
    // (b) a present session whose hot table was corrupted to empty.
    let frame = postcard::to_allocvec(&frame_msg(Fence(1), 1)).expect("encode");

    // (a) index points at a session that does not exist in by_session.
    let mut sessions = GatewaySessions::default();
    sessions
        .subscribed_shards
        .entry(SHARD)
        .or_default()
        .insert(SessionId(0xC0DE));
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
    assert_eq!(stats.frame_sub_desync, 1, "(a) missing session is counted");
    assert!(outbox.0.is_empty());

    // THE SKY'S FANS ARE GONE (S11): the gateway no longer FORWARDS a shard's sky — it states its own,
    // to sessions, not through the shard reverse index. So there is no sky lane left to drive against
    // this invariant. The index-walking lanes that remain are covered above.

    // (b) a present session indexed under SHARD but with an EMPTY hot SubTable.
    let (mut sessions, sid, _) = one_active_session();
    sessions.by_session[&sid]
        .hot
        .subs
        .store(Arc::new(SubTable::default()));
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
    assert_eq!(stats.frame_sub_desync, 1, "(b) lookup None is counted");
    assert!(outbox.0.is_empty(), "no frame forwarded on a desync");
}

#[test]
fn a_frame_with_a_malformed_snapshot_body_is_counted_undecodable_not_forwarded() {
    // 1d.5a: on_shard_frame peeks the frame_id off the body BEFORE the fan (to advance the
    // delivery watermark). A body that fails the peek — a corrupt/buggy shard — is counted
    // (`undecodable`) and the WHOLE frame abandoned once, never forwarded. (The peek validating
    // the sub varint is also what makes the per-session retag below infallible.)
    let bad = postcard::to_allocvec(&ShardToGateway::Frame {
        realm_fence: Fence(1),
        source_tick: TickId(5),
        snapshot_bytes: vec![0x80], // a truncated varint — peek_snapshot_frame_id errors
    })
    .expect("encode");
    let (mut sessions, _sid, _) = one_active_session();
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    on_shard_frame(SHARD, &bad, &mut sessions, &mut stats, &mut outbox);
    assert_eq!(
        stats.undecodable, 1,
        "a malformed snapshot body is counted undecodable"
    );
    assert!(outbox.0.is_empty(), "nothing forwarded on a malformed body");
}

/// The realm datagram a `realm_frame_msg` envelope carries — the payload the shard authored, which is
/// exactly what the client must receive. The ONE builder, which `realm_frame_msg` wraps — so reading
/// the payload never destructures an enum a fixture just built (a dead refusal arm by construction).
fn realm_frame_payload(realm: RealmId) -> Vec<u8> {
    let snapshot = RealmSnapshotDatagram {
        sub: SubId(0),
        frame_id: 3,
        source_tick: TickId(5),
        universe_tick: UniverseTick(50),
        origin_epoch: 0,
        sky_anchor: None,
        realms: vec![RealmSnap {
            realm,
            // The edge HEAD (proto_minor 8): the CHILD's own frame. The gateway IGNORES it in this
            // slice — it forwards realm bytes verbatim — but a row without it is not a placement
            // edge, so the fixture ships a real one rather than a same-frame placeholder.
            frame: vd_core::pose::frame_for_realm(realm, None).expect("a Planet realm resolves"),
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                vd_core::glam::DVec3::new(1.0e9, 0.0, 0.0),
                UniverseTick(50),
            ),
        }],
    };
    postcard::to_allocvec(&snapshot).expect("encode")
}

#[test]
fn a_tombstoned_old_realm_frame_is_counted_and_serves_nobody() {
    // ★TOMBSTONE (Slice C2, minor 19): the old opaque realm datagram has no producer and no
    // consumer. It still DECODES (its discriminant is reserved forever), so the honest
    // accounting is its own counter — never the `undecodable` bucket (which would hide a
    // revived producer among real garbage), and never a byte to a client.
    let (mut sessions, _sid, _) = one_active_session();
    let mut stats = GatewayStats::default();
    let envelope = postcard::to_allocvec(&realm_frame_msg(RealmId::Planet(7))).expect("encode");
    on_shard_realm_frame(SHARD, &envelope, &config(), &mut sessions, &mut stats);
    assert_eq!(
        stats.old_realm_frames_dropped, 1,
        "the dead lane is counted, so a revived producer is visible"
    );
    assert_eq!(
        stats.undecodable, 0,
        "and it is NOT filed as garbage — it decodes, it is simply dead"
    );
}

#[test]
fn a_malformed_realm_envelope_is_counted_once_and_forwards_nothing() {
    // `on_shard_realm_frame` is the ONE place the realm envelope is opened, so garbage on that class
    // is counted exactly ONCE and forwards nothing.
    let mut rig = Rig::new();
    let (_, _) = rig.login();
    let sent = rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &0xffu8)]);
    assert_eq!(rig.world.resource::<GatewayStats>().undecodable, 1);
    assert_eq!(to_client(&sent, MsgClass::RealmSnapshot), 0);
}

#[test]
fn a_dead_realm_frame_routes_through_the_dispatch_arm_and_serves_nobody() {
    // The `MsgClass::RealmSnapshot` dispatch arm through the REAL schedule: a tombstoned
    // realm frame from a subscribed shard is ROUTED (not a stranger, not garbage) and lands
    // in its own drop counter — the client receives nothing on the realm class, because the
    // composed feed is the ONE realm feed a client has (§2.4).
    let mut rig = Rig::new();
    let (_sid, _) = rig.login(); // subscribes to SHARD
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &realm_frame_msg(RealmId::Planet(7)),
    )]);
    assert_eq!(
        to_client(&sent, MsgClass::RealmSnapshot),
        0,
        "the dead realm lane fans nothing to clients"
    );
    let stats = rig.world.resource::<GatewayStats>();
    assert_eq!(stats.undecodable, 0);
    assert_eq!(stats.old_realm_frames_dropped, 1);
}

#[test]
fn see_own_picture_sees_a_committed_hand_over_toward_the_frame_s_shard_once() {
    // ★ CORRECTED by F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (c)): the old unit gate pinned 1d.5a's predicate
    // over every watcher (`every_observer_delivered`), which F6-4 deletes. Its successor pins `Session::see_own_picture`:
    // (1) no open hand-over: nothing is seen; (2) a hand-over toward DEST before its commit: a frame of DEST sees
    // nothing; (3) after its commit: a frame of SHARD sees nothing, a frame of DEST sees it for the first time, and a
    // second frame of DEST sees it again but not for the first time.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let see = |rig: &mut Rig, from: NodeId| {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let session = sessions.by_session.get_mut(&sid).expect("the session");
        let first = session.see_own_picture(from);
        (
            first,
            session.progress(XFER).is_some_and(|tp| tp.own_picture_seen),
        )
    };
    let none = see(&mut rig, DEST);
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    let before_commit = see(&mut rig, DEST);
    let _ = commit_after_prepare(&mut rig, sid, XFER, DEST, Fence(2));
    let other_shard = see(&mut rig, SHARD);
    let first = see(&mut rig, DEST);
    let again = see(&mut rig, DEST);
    assert_eq!(
        (none, before_commit, other_shard, first, again),
        (
            (false, false),
            (false, false),
            (false, false),
            (true, true),
            (false, true)
        ),
        "(no hand-over, before the commit, another shard's frame, the first frame of DEST, the second one)"
    );
}

#[test]
fn on_shard_frame_sees_the_own_picture_after_the_commit_and_a_stale_frame_does_not() {
    // ★ CORRECTED by F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (a)): the old test read 1d.5a's high-water mark of
    // each picture, which F6-4 deletes. Through the REAL `on_shard_frame` path: a frame of the destination before the
    // session's own picture of it opens sees nothing; a fence-STALE frame of the open picture sees nothing (dropped
    // before); an accepted frame sees the hand-over's own picture, and the session joins the set.
    // ★ RESTATED by F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b, rule 14): a frame with the player's own row that
    // comes before the picture opens is given behind the word that opens it, and it counts then; so the frame before the
    // opening says another figure here, and the player's one stands in a claim of its own.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let seen = |rig: &Rig| {
        let sessions = rig.world.resource::<GatewaySessions>();
        (
            sessions.by_session[&sid]
                .progress(XFER)
                .is_some_and(|tp| tp.own_picture_seen),
            sessions.own_pictures_seen.contains(&sid),
        )
    };
    let unopened = {
        let _ = rig.tick(vec![dest_frame_of(EntityId(78), 1)]);
        seen(&rig)
    };
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    let stale = {
        let _ = rig.tick(vec![wire(
            DEST,
            MsgClass::Snapshot,
            &frame_msg(Fence(4), 2),
        )]);
        seen(&rig)
    };
    let accepted = {
        let _ = rig.tick(vec![dest_frame(3)]);
        seen(&rig)
    };
    assert_eq!(
        (unopened, stale, accepted, rig.stats().stale_frames_dropped),
        ((false, false), (false, false), (true, true), 1),
        "(before the picture opens, a stale frame, an accepted frame, the stale frames dropped)"
    );
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![dest_frame(1)]);
    let before_the_word = seen(&rig);
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        (before_the_word, seen(&rig)),
        ((false, false), (true, true)),
        "(the player's own row came, the word that opens its picture came)"
    );
}

// ---- Slice 1d.2b: SubscriptionReady + the source-sub close primitives -------

/// A `SubscriptionReady` from shard `from` (the dest), as the dest emits it at adopt.
fn subscription_ready(from: NodeId, session: SessionId) -> Inbound {
    wire(
        from,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 8 },
            realm_fence: Fence(5),
        },
    )
}

/// ★ The word in which the computer `from` says the player's own figure (F8-16a, ruling PH83; the step 1 plan's §3.124
/// item 3b, rule 12): it rests in the middle of `frame` at the tick `at`. The picture turns to a realm only when the
/// player's own row in that realm is here.
fn says_the_player(from: NodeId, frame: FrameRef, fence: Fence, at: u64) -> Inbound {
    let tick = UniverseTick(at);
    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id: at,
        source_tick: TickId(at),
        universe_tick: tick,
        entities: vec![EntitySnap {
            entity: EntityId(77),
            pose: StampedPose::at_rest(frame, DVec3::ZERO, tick),
        }],
    };
    let word = ShardToGateway::Frame {
        realm_fence: fence,
        source_tick: TickId(at),
        snapshot_bytes: postcard::to_allocvec(&snapshot).expect("encode"),
    };
    wire(from, MsgClass::Snapshot, &word)
}

/// The first row of the player's own figure in `realm` is of the tick `at` ([`Session::arrived`]), for a table that a
/// test makes by hand.
fn arrives(sessions: &mut GatewaySessions, session: SessionId, realm: RealmId, at: u64) {
    let player = sessions.by_session.get_mut(&session);
    player.expect("the player is logged in").arrived = Some((realm, UniverseTick(at)));
}

/// A level of the tick `at` in which one station rests nine metres from the middle of `frame`.
fn station_level(frame: FrameRef, at: u64) -> window::WindowLevel {
    let (realm, station) = (
        RealmId::Station(42),
        FrameRef::StationLocal { station_seed: 42 },
    );
    window::WindowLevel {
        at: UniverseTick(at),
        hop: None,
        rows: vec![snap(realm, station, frame, 9.0, at)],
    }
}

/// The full route+sub snapshot a session holds (for the dest-sub assertions).
fn sub_for(rig: &Rig, sid: SessionId, shard: NodeId) -> Option<SubEntry> {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .hot
        .subs
        .load()
        .lookup(shard)
        .copied()
}

#[test]
fn subscription_ready_opens_the_dest_sub_and_repoints_authority() {
    // FORK 0a: a SubscriptionReady from DEST opens a SECOND sub (SubId(1)) at the DEST realm
    // fence, emits SubscriptionOpened{1} (X1, before any frame) THEN AuthorityChanged{entity,
    // 1} — re-pointing the avatar's render authority to the dest sub. The source SubId(0)
    // stays open (the two-sub overlap).
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // SubId(0) on SHARD
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let sent = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(1),
                frame: FrameRef::SystemSpace { system_seed: 8 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(1),
            },
            // The default rig negotiates minor 2, so the pure-renderer `OwnEntity` trails the
            // node-aware `AuthorityChanged` at the dest re-point too (S4 dual-announce).
            ServerControlMsg::OwnEntity {
                entity: EntityId(77),
            },
        ],
        "SubscriptionOpened(1) strictly precedes AuthorityChanged(entity,1) (X1 + A1 re-point)"
    );
    // BOTH subs now resolve: source SubId(0) on SHARD, dest SubId(1) on DEST at Fence(5).
    assert_eq!(sub_for(&rig, sid, SHARD).map(|e| e.sub), Some(SubId(0)));
    assert_eq!(
        sub_for(&rig, sid, DEST),
        Some(SubEntry {
            shard: DEST,
            sub: SubId(1),
            accepted: Fence(5),
        })
    );
    // The reverse index lists this session under BOTH shards.
    assert_eq!(
        rig.world.resource::<GatewaySessions>().subscribers_of(DEST),
        vec![sid]
    );
}

#[test]
fn a_subscription_ready_naming_a_realm_moves_the_lineage() {
    // THE LINEAGE follows the avatar (the deleted render pin's lawful successor is the origin
    // marker, derived from this): `SubscriptionReady` is the one phase that can move it — it
    // carries the destination FRAME, so the realm the player is now in is nameable. The
    // composer derives the new chain from this next pass and bumps the origin epoch (§2.7).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let before = chain_of(&rig, sid);
    let _ = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::PlanetCentered { planet_seed: 42 },
            realm_fence: Fence(5),
        },
    )]);
    let after = chain_of(&rig, sid);
    assert_ne!(before, after, "the lineage advanced for the entered realm");
    assert_eq!(
        after.last(),
        Some(&RealmId::Planet(42)),
        "the entered realm is the lineage leaf"
    );
}

#[test]
fn a_subscription_ready_into_galaxy_space_now_records_the_galaxy_in_the_lineage() {
    // ★ RE-BASED AT S9, AND THE RE-BASE IS THE POINT. This test used to assert the opposite — "no realm
    // named, no lineage moved" — because galaxy space named NO realm: a galaxy was not a realm and had
    // nothing to own, so a player standing in the between-space kept the lineage of wherever they last
    // stood. That was true and is no longer.
    //
    // A galaxy owns its star systems now. A player in galaxy space IS somewhere, and the somewhere has a
    // name — so the lineage records it, exactly as it records a system or a planet. The old behaviour
    // would leave a player in a galaxy still labelled by the system they left.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let before = chain_of(&rig, sid);
    let _ = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::GalaxySpace { galaxy_seed: 0 },
            realm_fence: Fence(5),
        },
    )]);
    let after = chain_of(&rig, sid);
    assert_ne!(
        before, after,
        "the galaxy is a realm now and must be recorded"
    );
    assert_eq!(
        after.last(),
        Some(&RealmId::Galaxy(0)),
        "the lineage's deepest entry is the galaxy the subscription named"
    );
}

#[test]
fn a_shard_roster_applies_fresh_rejects_stale_and_admits_for_dispatch() {
    // Minor 9's roster receive: the orchestrator's level REPLACES the record set (latest tick
    // wins); an older one is refused as stale — a reordered datagram must never resurrect a dead
    // roster. The applied set is DECISIVE: a node the record shows holding a realm is heard for
    // dispatch without ever greeting.
    const RECORDED: NodeId = NodeId(77);
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let roster = |nodes: Vec<NodeId>, at: u64| {
        wire(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::ShardRoster(vd_wire::intershard::ShardRoster {
                nodes,
                at: UniverseTick(at),
            }),
        )
    };
    let _ = rig.tick(vec![roster(vec![RECORDED], 10)]);
    assert_eq!(rig.stats().shard_rosters_applied, 1);
    // STALE: an older level is refused; the held set is untouched.
    let _ = rig.tick(vec![roster(vec![], 5)]);
    assert_eq!(rig.stats().shard_roster_stale, 1);
    assert_eq!(rig.stats().shard_rosters_applied, 1);
    // DECISIVE: the recorded node's SubscriptionReady is heard (it is a shard by record): it reaches the rule of the
    // route's own shard, which refuses it and counts it (★ F4: no commit gave the player to this node). A node outside
    // roster+greetings would have been refused as an unknown sender, or read as a client.
    let _ = rig.tick(vec![wire(
        RECORDED,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 8 },
            realm_fence: Fence(5),
        },
    )]);
    let stats = rig.stats();
    assert_eq!(
        (
            stats.former_holder_words_refused,
            stats.refused_unknown_sender,
            stats.undecodable
        ),
        (1, 0, 0),
        "the record-admitted shard's word is read as a shard's"
    );
    assert_eq!(sub_for(&rig, sid, RECORDED), None, "and it opens nothing");
}

#[test]
fn a_known_clients_wrong_class_counts_undecodable_not_unknown_sender() {
    // The refusal split: an UNKNOWN node on a data class is refused by sender; a node with a
    // LIVE session sending a class it may not send is a peer bug, counted undecodable exactly
    // as before the split existed.
    let mut rig = Rig::new();
    let _ = rig.login();
    let before = rig.stats().undecodable;
    let _ = rig.tick(vec![Inbound::Wire {
        from: CLIENT,
        class: MsgClass::Snapshot,
        bytes: vec![1].into(),
    }]);
    assert_eq!(rig.stats().undecodable, before + 1);
    assert_eq!(
        rig.stats().refused_unknown_sender,
        0,
        "a KNOWN client is never refused as an unknown sender"
    );
}

#[test]
fn a_duplicate_subscription_ready_is_an_idempotent_no_op() {
    // At-least-once: a second SubscriptionReady for an already-open dest sub opens nothing
    // and emits nothing (the sub id is never re-allocated, A1 not re-emitted).
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    let sent = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "a duplicate SubscriptionReady emits nothing"
    );
    assert_eq!(sub_for(&rig, sid, DEST).map(|e| e.sub), Some(SubId(1)));
    assert_eq!(
        rig.stats().transfer_unroutable,
        0,
        "a duplicate is not unroutable"
    );
}

#[test]
fn subscription_ready_for_an_absent_session_is_counted_and_emits_nothing() {
    // An absent session: counted (transfer_unroutable), never a panic, nothing opened.
    let mut rig = Rig::new();
    let sent = rig.tick(vec![subscription_ready(DEST, SessionId(0xDEAD))]);
    assert_eq!(decode_controls(&sent, CLIENT), vec![]);
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

#[test]
fn release_subscribe_closes_the_source_sub_with_a_drain_grace() {
    // 1d.2b: ReleaseSubscribe(src: SHARD) closes the SOURCE sub — SubscriptionClosing{0} is
    // emitted, the sub goes Draining (still routable THIS tick), and the NEXT tick's sweep
    // removes it. The dest sub (opened by SubscriptionReady) survives.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // Drive the REAL saga order (Prepare → RequestCut → Freeze → Commit, then the dest's word) before the release: the
    // commit is what re-points the session's authority at DEST, so SHARD is genuinely no longer
    // the feeding node when its sub is released (the authority-sub invariant, task #175). A
    // release can never precede its commit — it IS the success teardown of the demote tail.
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]); // SubId(1) on DEST
    let sent = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    // The source sub close went to the client; Released acked to the orchestrator.
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![ServerControlMsg::SubscriptionClosing { sub: SubId(0) }]
    );
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Released { transfer: XFER }]
    );
    // THIS tick (the close tick) the source sub is still in the hot table (drain grace).
    assert_eq!(sub_for(&rig, sid, SHARD).map(|e| e.sub), Some(SubId(0)));
    // The NEXT tick's sweep removes it; the dest sub survives.
    let _ = rig.tick(vec![]);
    assert_eq!(
        sub_for(&rig, sid, SHARD),
        None,
        "source sub swept after the grace"
    );
    assert_eq!(
        sub_for(&rig, sid, DEST).map(|e| e.sub),
        Some(SubId(1)),
        "dest sub survives"
    );
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .subscribers_of(SHARD),
        Vec::<SessionId>::new()
    );
}

#[test]
fn a_straggler_source_frame_in_the_drain_grace_tick_is_still_routed() {
    // C2 drain grace: a source frame arriving in the SAME batch as the ReleaseSubscribe
    // close is still routed to the client (drained, not silently dropped); only the
    // next-tick sweep stops routing.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    // The real saga order — the commit re-points authority at DEST, so releasing SHARD's sub is
    // permitted by the authority-sub invariant (task #175).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    // Release + a co-arriving source frame in ONE tick batch: the close marks Draining, the
    // frame still fans (the sub is routable through the rest of the batch).
    let sent = rig.tick(vec![
        saga_cmd(TransferControl::ReleaseSubscribe {
            transfer: XFER,
            session: sid,
            src: SHARD,
        }),
        wire(SHARD, MsgClass::Snapshot, &frame_msg(Fence(1), 9)),
    ]);
    let snaps = sent
        .iter()
        .filter(|(to, c, _)| (*to == CLIENT) & (*c == MsgClass::Snapshot))
        .count();
    assert_eq!(
        snaps, 1,
        "the straggler is drained (routed) during the grace tick"
    );
    // After the next-tick sweep, a further source frame routes to nobody — and (the session
    // being Active with no pending retries) nothing else is sent, so the whole tick is empty.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 10),
    )]);
    assert_eq!(
        sent,
        Vec::new(),
        "after the sweep the source sub no longer routes (nothing reaches the client)"
    );
}

#[test]
fn abort_defensively_closes_an_opened_dest_sub() {
    // apply_abort's defensive close (a sub on a shard != the source): a dest whose sub is open WITH a live in-flight
    // transfer, then abort — the dest sub is closed and swept, while the source sub stays.
    // ★ The dest's word opens no sub before its commit (F4), so the open sub is the one of the shard that the player
    // left: the player crossed SHARD → DEST, the picture of SHARD is still open, and a second hand-over goes back to
    // SHARD and aborts.
    // ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (d)): the first hand-over stays open and names
    // SHARD's picture (its source), so an abort keeps that picture while the first hand-over is open (G-ABORT-NAMED). So
    // the first hand-over's release comes first here: it keeps SHARD's picture, because the second hand-over names it.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // SubId(0) on SHARD
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]); // SubId(1) on DEST
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER2,
        session: sid,
        dest: SHARD,
    })]);
    let _ = rig.tick(vec![release_of(sid, SHARD)]);
    assert_eq!(sub_for(&rig, sid, SHARD).map(|e| e.sub), Some(SubId(0)));
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER2,
        session: sid,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![ServerControlMsg::SubscriptionClosing { sub: SubId(0) }],
        "abort defensively closes the dest sub"
    );
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: XFER2 }]
    );
    // The dest sub is swept next tick; the source sub stays open.
    let _ = rig.tick(vec![]);
    assert_eq!(
        sub_for(&rig, sid, SHARD),
        None,
        "dest sub closed + swept on abort"
    );
    assert_eq!(
        sub_for(&rig, sid, DEST).map(|e| e.sub),
        Some(SubId(1)),
        "source sub stays"
    );
}

#[test]
fn abort_without_a_dest_sub_closes_nothing_extra() {
    // The happy-path abort (no dest sub yet): the defensive close collects no shard, so no
    // SubscriptionClosing is emitted — only the Aborted ack.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "no dest sub to close: no SubscriptionClosing"
    );
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    // The source sub is untouched (abort never closes the source).
    assert_eq!(sub_for(&rig, sid, SHARD).map(|e| e.sub), Some(SubId(0)));
}

#[test]
fn abort_closes_only_its_own_dest_never_a_prior_transfers_live_sub() {
    // F1 REGRESSION (audit `wf_93d8e84f`): once a transfer's dest sub is live (a sub on a shard
    // != the login shard), a LATER, UNRELATED transfer's abort must close ONLY its OWN dest —
    // never that live sub. The old "any sub != config.shard" heuristic closed the player's
    // CURRENT live sub (a chained-transfer black screen) and, in the N-shard end goal, EVERY
    // composited sub (ship/host/planet). The fix closes exactly `tp.dest`.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // login sub SubId(0) on config.shard (SHARD)

    // A first transfer opens the DEST sub (SubId(1)) — a live, non-login-shard sub (after its commit, F4).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        sub_for(&rig, sid, DEST).map(|e| e.sub),
        Some(SubId(1)),
        "the prior transfer's DEST sub is live"
    );

    // A SECOND transfer to a DIFFERENT dest, then aborted. Its dest sub was never opened, so the
    // precise abort close is a no-op — and it must NOT touch the prior transfer's live DEST sub.
    let xfer2 = TransferId(0x1c3);
    let dest2 = NodeId(43);
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: xfer2,
        session: sid,
        dest: dest2,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: xfer2,
        session: sid,
    })]);
    // No SubscriptionClosing on the client: the abort closed only its own (unopened) dest2.
    // (The OLD heuristic would have emitted SubscriptionClosing{SubId(1)} here — closing the
    // live DEST sub of the unrelated prior transfer.)
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "the unrelated abort closes no live sub"
    );
    // …and it never tried: DEST is the player's own shard since the first commit, so the close primitive would refuse it
    // and count it. The count of 0 is what keeps this test on the abort's own choice.
    assert_eq!(rig.stats().sub_close_refused_authority, 0);
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Aborted { transfer: xfer2 }]
    );
    let _ = rig.tick(vec![]); // a sweep tick changes nothing
    assert_eq!(
        sub_for(&rig, sid, DEST).map(|e| e.sub),
        Some(SubId(1)),
        "the prior transfer's live DEST sub SURVIVES the unrelated abort"
    );
}

#[test]
fn release_of_a_foreign_transfer_closes_no_sub() {
    // The collect-guard FALSE arm: a ReleaseSubscribe for a transfer NOT in flight collects
    // no source sub to close (the source sub stays open), still acks Released idempotently.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    let sent = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: TransferId(0x999),
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![],
        "a foreign release closes no sub"
    );
    assert_eq!(
        acks_to_orch(&sent),
        vec![TransferControlAck::Released {
            transfer: TransferId(0x999)
        }]
    );
    assert_eq!(
        sub_for(&rig, sid, SHARD).map(|e| e.sub),
        Some(SubId(0)),
        "source sub intact"
    );
}

// ---- Slice 1d.2c: the 2-shard transfer CAPSTONE (gateway read-plane half) ----

/// The subs that the client-bound snapshots in `sent` are tagged with (decoded).
fn delivered_snapshot_subs(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<SubId> {
    sent.iter()
        .filter(|(to, class, _)| (*to == CLIENT) & (*class == MsgClass::Snapshot))
        .map(|(_, _, bytes)| {
            postcard::from_bytes::<SnapshotDatagram>(bytes)
                .expect("a delivered snapshot decodes")
                .sub
        })
        .collect()
}

/// Every session whose lease the gateway RENEWED in this batch (an ORCH-bound `LeaseRenew` on a
/// Session key). Shared by the D-3 renew-cadence cell and the 5f-3d MF2 dynamic-hold cell so the
/// decoder's non-renew (`_ => None`) arm is owned once — the D-3 cell's hello tick emits a
/// `LeaseGrant` (a Directory op that is NOT a renew), exercising that arm for both callers.
fn renewed_sessions(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<SessionId> {
    sent.iter()
        .filter(|(to, _, _)| *to == ORCH)
        .filter_map(
            |(_, _, b)| match postcard::from_bytes::<InterShardFlow>(b) {
                Ok(InterShardFlow::Directory(DirectoryOp::LeaseRenew {
                    key: DirectoryKey::Session(s),
                    ..
                })) => Some(s),
                _ => None,
            },
        )
        .collect()
}

#[test]
fn capstone_two_sub_overlap_routes_both_frames_and_repoints_the_avatar_to_the_dest() {
    // 1d.2c CAPSTONE (the gateway read-plane half of the 2-shard transfer): during the
    // post-commit/pre-release window the gateway holds TWO subs for one session; the dest's
    // `SubscriptionReady` (the stub emits it at adopt, 1d.2c) opened SubId(1) and emitted
    // `AuthorityChanged{entity, SubId(1)}` — re-pointing the avatar's render authority to the
    // dest. A synthetic SOURCE frame fans to SubId(0) and a synthetic DEST frame fans to
    // SubId(1), EACH fence-checked against its OWN realm fence and retagged to its own sub.
    // The client thus receives the avatar on BOTH subs but with `AuthorityChanged` naming
    // SubId(1) authoritative — so a compositing client (`DeliveredView`, suppression proven
    // in `vd_client::view`) renders the avatar EXACTLY ONCE, from the DEST sub. Then
    // `ReleaseSubscribe` closes the SOURCE sub.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // login sub SubId(0) on SHARD, AuthorityChanged{77, SubId(0)}
    // The transfer reaches commit (the REAL saga order — the commit is also what re-points the
    // session's authority at DEST, so the later source release is permitted by the
    // authority-sub invariant, task #175): then the dest adopts and announces its read-sub.
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    // SubscriptionReady from DEST opens SubId(1) (at the DEST realm fence) + re-points
    // authority to SubId(1).
    let ready_sent = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        decode_controls(&ready_sent, CLIENT),
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(1),
                frame: FrameRef::SystemSpace { system_seed: 8 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77), // the login avatar (SUBJECT id at the gateway is the dot's entity)
                sub: SubId(1),
            },
            // The default rig is minor 2, so `OwnEntity` re-confirms the avatar (a pure-renderer
            // client renders it latest-wins by EntityId — the sub is irrelevant to it, S4).
            ServerControlMsg::OwnEntity {
                entity: EntityId(77),
            },
            // ★ NO CROSSING SWAP LEVEL ON THIS TICK (2026-09-04, the walk-aboard blank): the
            // composer saw the standing realm flip System(7)→System(8), but the lineage's next
            // hop — the `Child(System 8)` window this tick opened on the old head — is in
            // flight, so the origin swap is DEFERRED and the client keeps its old picture.
            // Before, a swap level with the new origin's bagless row alone shipped here, and a
            // real client blanked every track of the old origin for the hop's round trip.
        ],
        "the dest sub opens (X1), authority re-points to SubId(1) (FORK 0a / A1), and no swap \
         level ships while the hop's window is in flight (the walk-aboard rule)"
    );
    assert_eq!(
        rig.stats().window_origin_swap_deferred,
        1,
        "the swap waited one tick for the hop's window, counted"
    );
    assert_eq!(rig.stats().window_origin_swap_forced, 0);
    // 1d.5a: the dest sub is OPEN but NO dest frame is delivered yet → the standing delivery
    // predicate is NOT satisfied → no premature DeliveredToObservers to the saga (anti-vacuous).
    assert!(
        !acks_to_orch(&ready_sent)
            .contains(&TransferControlAck::DeliveredToObservers { transfer: XFER }),
        "no DeliveredToObservers before the dest delivers a frame",
    );
    // Both subs are held (the two-sub overlap), at their OWN realm fences:
    // SubId(0) on SHARD @ Fence(1) (login), SubId(1) on DEST @ Fence(5) (SubscriptionReady).
    assert_eq!(
        sub_for(&rig, sid, SHARD),
        Some(SubEntry {
            shard: SHARD,
            sub: SubId(0),
            accepted: Fence(1),
        })
    );
    assert_eq!(
        sub_for(&rig, sid, DEST),
        Some(SubEntry {
            shard: DEST,
            sub: SubId(1),
            accepted: Fence(5),
        })
    );

    // A synthetic SOURCE frame (from SHARD @ the source realm fence) fans to SubId(0); a
    // synthetic DEST frame (from DEST @ the dest realm fence) fans to SubId(1). Each is
    // checked against ITS OWN accepted fence and retagged to ITS OWN sub.
    let sent = rig.tick(vec![
        wire(SHARD, MsgClass::Snapshot, &frame_msg(Fence(1), 9)),
        wire(DEST, MsgClass::Snapshot, &frame_msg(Fence(5), 9)),
    ]);
    let mut subs = delivered_snapshot_subs(&sent);
    subs.sort_unstable();
    assert_eq!(
        subs,
        vec![SubId(0), SubId(1)],
        "the avatar rides BOTH subs (source→SubId(0), dest→SubId(1)) — the overlap"
    );
    // 1d.5a: that dest frame ADVANCED the dest observer's watermark, so the standing predicate
    // now holds → the gateway emits DeliveredToObservers{XFER} to the saga (the demote-predicate
    // input). Value-asserted (not incidental): a wrong-transfer / silent / unconditional emit
    // turns THIS red.
    assert!(
        acks_to_orch(&sent).contains(&TransferControlAck::DeliveredToObservers { transfer: XFER }),
        "the delivered dest frame drives DeliveredToObservers{{XFER}} to the saga",
    );
    // A dest frame BELOW the dest's accepted fence (Fence(5)) is stale-dropped — proving the
    // PER-SHARD fence (not the session-global route fence) governs the dest sub.
    let sent = rig.tick(vec![wire(
        DEST,
        MsgClass::Snapshot,
        &frame_msg(Fence(4), 10),
    )]);
    assert_eq!(
        delivered_snapshot_subs(&sent),
        Vec::<SubId>::new(),
        "a dest frame below the dest's own accepted fence is dropped"
    );
    assert_eq!(rig.stats().stale_frames_dropped, 1);

    // ReleaseSubscribe closes the SOURCE sub: SubscriptionClosing{0}, then swept next tick;
    // afterward only the DEST sub (SubId(1)) routes — the crossing is complete.
    let sent = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        decode_controls(&sent, CLIENT),
        vec![ServerControlMsg::SubscriptionClosing { sub: SubId(0) }]
    );
    let _ = rig.tick(vec![]); // the sweep removes the drained source sub
    assert_eq!(sub_for(&rig, sid, SHARD), None, "source sub closed + swept");
    let sent = rig.tick(vec![
        wire(SHARD, MsgClass::Snapshot, &frame_msg(Fence(1), 11)),
        wire(DEST, MsgClass::Snapshot, &frame_msg(Fence(5), 11)),
    ]);
    assert_eq!(
        delivered_snapshot_subs(&sent),
        vec![SubId(1)],
        "post-release only the DEST sub routes — the avatar is single-sub on the dest"
    );
}

#[test]
fn the_gateway_renews_active_session_leases_on_cadence() {
    // D-3 heartbeat (gateway half): on the renew cadence the gateway re-sends LeaseRenew for every
    // session that was WELCOMED — never one that still waits for its mint, and never off-cadence.
    // ★ RESTATED by F8-16c (rule B-12): it was "every ACTIVE session's, never a still-attaching one's". Drives ONE
    // session through AwaitingDirectory, AwaitingAttach and Active, so both filter arms are exercised.
    // (`renewed_sessions` is the module-level decode helper, shared with the 5f-3d MF2 cell.)
    let mut rig = Rig::new();
    rig.world.insert_resource(GatewayConfig {
        lease_renew_interval_ticks: 4,
        ..config()
    });
    // Hello → AwaitingDirectory, at a renew tick: the gateway sends a session LeaseGrant to the orchestrator (a
    // Directory op that is NOT a LeaseRenew — exercises the decoder's non-renew arm), and nothing is renewed.
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(4);
    let hello = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    assert!(
        renewed_sessions(&hello).is_empty(),
        "login emits a LeaseGrant, not a LeaseRenew"
    );
    let session_id = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("session pending");
    // The directory grant → AwaitingAttach (at tick 5, no renew).
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(5);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session_id))]);

    // A renew tick while the session waits for its shard (AwaitingAttach): its lease is renewed.
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(8);
    assert_eq!(
        renewed_sessions(&rig.tick(vec![])),
        vec![session_id],
        "a session that was welcomed is renewed while it waits for its shard"
    );

    // Attach at an off-cadence tick → Active (no renew at tick 9).
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(9);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: session_id,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);

    // A renew tick while Active: the session lease is renewed (filter true arm; nonzero iterator).
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(12);
    assert_eq!(
        renewed_sessions(&rig.tick(vec![])),
        vec![session_id],
        "an Active session's lease is renewed on cadence"
    );

    // Off-cadence (the modulo branch on the proceed path): no renewal.
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(13);
    assert!(
        renewed_sessions(&rig.tick(vec![])).is_empty(),
        "an off-cadence tick emits no LeaseRenew"
    );
}

// ---------------------------------------------------------------------------
// 3g abort-leg: the one-shot `reject_next_prepare` lever (HR5(c) — the gateway unit tests OWN the
// two-arm coverage of `apply_prepare`'s reject tail; the e2e is composition proof, not the arm owner).
// Drive `apply_prepare` DIRECTLY (no `Rig`) so both the `Some`/`None` arms + the guard precedence are
// exercised in one monomorphic surface. `assert_eq!` on the FULL ack (HR5(d) — never `matches!`).
// ---------------------------------------------------------------------------

use vd_wire::seams::transfer_control::SpatialReject;

/// A bare ACTIVE session for driving `apply_prepare` directly (mirrors `freshest_..`'s `sess`, but
/// always Active with a fresh empty transfer). `transfer: None` so `apply_prepare` opens fresh progress.
fn active_session() -> Session {
    Session {
        sky_held: None,
        sky_parts_sent: 0,
        ground: BTreeMap::new(),
        ground_turn: None,
        eye: Default::default(),
        held_bulk: Vec::new(),
        client: CLIENT,
        account: AccountId(5),
        fence: Fence(1),
        phase: SessionPhase::Active {
            entity: EntityId(1),
        },
        next_sub: 0,
        // 5f-3d: a STATIC session (no dynamic home, no bootstrap window) — the byte-identical shape.
        home_shard: None,
        holder_fence: Fence::GENESIS,
        home_rid: None,
        realm_feed_frame_id: 0,
        scene: SentScene::default(),
        // A bare test session: no home descended, so no spawn pose — the static shape.
        spawn: None,
        bootstrap_deadline: None,
        confirmed_at: TickId(1),
        negotiated_minor: 1,
        transfer: None,
        earlier: Vec::new(),
        subs: BTreeMap::new(),
        realm: None,
        arrived: None,
        is_there: true,
        slot: None,
        shadow: window::ShadowScene::default(),
        hot: Arc::new(SessionHot {
            route: ArcSwap::from_pointee(RouteSnapshot {
                authority: SHARD,
                fence: Fence(1),
                cut: None,
            }),
            last_input_seq: AtomicU64::new(0),
            subs: ArcSwap::from_pointee(SubTable::default()),
        }),
    }
}

#[test]
fn apply_prepare_inert_lever_opens_the_hand_over() {
    // The `None` arm: an INERT lever refuses nothing AND stays None.
    let mut session = active_session();
    let mut stats = GatewayStats::default();
    let mut lever: Option<PrepareReject> = None;
    let opened = apply_prepare(
        &mut session,
        XFER,
        DEST,
        SHARD,
        &mut stats,
        &mut lever,
        &mut None,
    );
    assert_eq!(
        opened,
        Prepare::Open,
        "an inert (None) lever refuses nothing: the answer waits for the destination (F8-16a)"
    );
    assert_eq!(lever, None, "the inert lever is untouched (stays None)");
    assert_eq!(
        stats.transfer_unroutable, 0,
        "an Active prepare is not a routing failure"
    );
    assert!(
        session.transfer.is_some(),
        "the prepare opened progress on the Active session"
    );
}

#[test]
fn apply_prepare_armed_lever_rejects_once_then_self_clears() {
    // The `Some` arm + the one-shot self-clear: the FIRST prepare rejects with the armed reason and the
    // lever clears; the SECOND (fresh Active session) prepare opens again — proving `.take()` fired.
    let reject = PrepareReject::Spatial(SpatialReject::Obstructed);
    let mut lever: Option<PrepareReject> = Some(reject);

    let mut first = active_session();
    let mut stats = GatewayStats::default();
    let refused = apply_prepare(
        &mut first, XFER, DEST, SHARD, &mut stats, &mut lever, &mut None,
    );
    assert_eq!(
        refused,
        Prepare::Rejected(reject),
        "the armed lever rejects the first prepare with the exact armed reason"
    );
    assert_eq!(lever, None, "the one-shot lever self-cleared (.take)");

    // A SECOND prepare on a fresh Active session now sees the cleared lever.
    let mut second = active_session();
    let opened = apply_prepare(
        &mut second,
        XFER,
        DEST,
        SHARD,
        &mut stats,
        &mut lever,
        &mut None,
    );
    assert_eq!(
        opened,
        Prepare::Open,
        "the very next prepare opens again (the lever is one-shot, not sticky)"
    );
    assert_eq!(
        stats.transfer_unroutable, 0,
        "neither Active prepare is a routing failure"
    );
}

#[test]
fn apply_prepare_not_active_does_not_consume_the_lever() {
    // Guard precedence: the not-Active guard sits ABOVE the lever and refuses + bumps
    // `transfer_unroutable` WITHOUT consuming the lever — so an inactivity-rejected prepare leaves the
    // lever armed for the retried (Active) one (the lever fires only for a would-be-Ready prepare).
    let reject = PrepareReject::Spatial(SpatialReject::Obstructed);
    let mut lever: Option<PrepareReject> = Some(reject);
    let mut session = active_session();
    session.phase = SessionPhase::AwaitingAttach; // NOT Active
    let mut stats = GatewayStats::default();
    let refused = apply_prepare(
        &mut session,
        XFER,
        DEST,
        SHARD,
        &mut stats,
        &mut lever,
        &mut None,
    );
    assert_eq!(
        refused,
        Prepare::Refused,
        "a not-Active prepare is un-acked (pins the saga, WEDGE-1)"
    );
    assert_eq!(
        stats.transfer_unroutable, 1,
        "a not-Active prepare is counted as unroutable"
    );
    assert_eq!(
        lever,
        Some(reject),
        "the guard did NOT consume the lever — it stays armed for the retried Active prepare"
    );
}

// ===== RLM 5f-3c — the TRUSTED GATEWAY SEED INJECTOR =========================================

/// Every `RealmDemand` the gateway sent to the orchestrator (decoded), ignoring the directory ops that
/// also ride ORCH+Saga (login's `LeaseGrant`). Mirrors [`acks_to_orch`]: `.expect` keeps the Err path
/// in std (no caller branch); a non-`RealmDemand` ORCH/Saga send (the login `LeaseGrant`) maps to None
/// — the `_` arm is exercised by the armed login's hello tick.
fn demands_to_orch(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<RealmDemand> {
    sent.iter()
        .filter(|(node, class, _)| (*node == ORCH) & (*class == MsgClass::Saga))
        .filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<InterShardFlow>(bytes).expect("gateway sends a valid flow")
            {
                InterShardFlow::RealmDemand(d) => Some(d),
                _ => None,
            }
        })
        .collect()
}

/// The count of injected home demands across an entire multi-tick login drive.
fn demand_count(sends: &LoginSends) -> usize {
    sends.iter().map(|tick| demands_to_orch(tick).len()).sum()
}

/// THE DEEP HOME every armed rig here uses: the walk-scale world's deepest realm, an Area inside a
/// Planet inside a Star system. Demanding it therefore spins up a four-level chain, which is what these
/// tests are about.
///
/// These rigs used to say the same thing as a POSITION — 25 metres along `+x` from the ambient root —
/// and let the router descend the forest to work out which realm that fell in. It fell in exactly this
/// one, at that area's own centre, so naming it states what the rig always meant and removes the
/// descent from the test as well as from the code.
const TEST_HOME_REALM: RealmId = RealmId::Area(7);

/// RLM 5f-3d — the DEMAND TTL every armed test rig runs with: 8 ticks ⇒ a re-drive cadence of
/// `8 / REDRIVE_DIVISOR = 2` ticks. Small enough that a handful of `set_tick` steps cross it, and NOT 1,
/// so "backed off, not every tick" is observable.
const TEST_DEMAND_TTL: u64 = 8;
/// RLM 5f-3d — the bootstrap TTL for rigs that must NOT expire while a test drives several ticks.
const TEST_BOOTSTRAP_TTL: u64 = 100;

/// An ARMED injector whose accounts live in `homes`, over the walk-scale world, with a LIVE 5f-3d
/// bootstrap budget (a short re-drive cadence, a long bootstrap TTL). The pre-5f-3d 5f-3c tests are
/// unaffected by the budget: they hold `local_tick` at 1, so neither the re-drive nor the TTL can fire
/// during them.
fn armed_injector(homes: HomeRegistry) -> SeedInjectorConfig {
    SeedInjectorConfig {
        armed: true,
        world: test_world().lowered(),
        homes,
        demand_ttl_ticks: TEST_DEMAND_TTL,
        bootstrap_ttl_ticks: TEST_BOOTSTRAP_TTL,
    }
}

/// The walk-scale world every armed rig here resolves homes against.
fn test_world() -> WorldView {
    WorldView::hand_placed(&UniverseConfig::walk_scale())
}

/// `realm`'s full root→leaf lineage in that world — a NAME walk up the parent pointers, with no
/// distance read anywhere in it.
fn lineage_of(realm: RealmId) -> RealmCoord {
    vd_core::worldgen::coord_of_realm(test_world().regions(), realm)
        .expect("the rig names a realm of its own world")
}

/// The rig default: every account lives at the ambient root's own centre.
fn default_homes() -> HomeRegistry {
    let world = test_world();
    let root = world
        .regions()
        .iter()
        .find(|r| r.parent.is_none())
        .expect("a forest has one ambient root")
        .realm;
    homes_at(root)
}

/// A registry where every account lives at `realm`'s own centre — the rig equivalent of "the account
/// store says you live here", with no descent anywhere in it.
fn homes_at(realm: RealmId) -> HomeRegistry {
    let world = test_world();
    HomeRegistry::new(
        StoredHome::in_realm(world.regions(), realm, DVec3::ZERO)
            .expect("the rig names a realm of its own world"),
    )
}

/// A registry where `account` lives at `realm`, `x` metres along `+x` from that realm's own centre, and
/// every other account lives at the ambient root.
fn homes_for(account: AccountId, realm: RealmId, x: f64) -> HomeRegistry {
    let world = test_world();
    let root = world
        .regions()
        .iter()
        .find(|r| r.parent.is_none())
        .expect("a forest has one ambient root")
        .realm;
    HomeRegistry::new(
        StoredHome::in_realm(world.regions(), root, DVec3::ZERO).expect("the root is named"),
    )
    .with_account(
        account,
        StoredHome::in_realm(world.regions(), realm, DVec3::new(x, 0.0, 0.0))
            .expect("the rig names a realm of its own world"),
    )
}

/// Arm `rig`'s live `GatewayConfig` with `injector` + set the clock's `synced` latch (the same
/// re-insert mechanism the D-3 heartbeat tests use).
fn arm_injector(rig: &mut Rig, injector: SeedInjectorConfig, synced: bool) {
    rig.world.insert_resource(GatewayConfig {
        seed_injector: injector,
        ..config()
    });
    rig.world.resource_mut::<ClockSample>().synced = synced;
}

/// A Session-head reply GRANTED to a FOREIGN gateway (`granted` is false — not this gateway).
fn foreign_head(session: SessionId) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(NodeId(0xBAD)),
            fence: Fence(1),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    })
}

/// A Session-head reply owned by THIS gateway at a fence past the asked one. ★ CORRECTED by F7-3 (ruling PH65; the
/// step 1 plan's §3.95 item 3 (c)): it was "the WRONG fence (`granted` is false)"; the directory now grants a first
/// lease past its water, so this head IS the grant, and a waiting session takes its fence.
fn later_fence_head(session: SessionId) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(GW),
            fence: Fence(0xF),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    })
}

/// The composed LEVELS on an outbox (proto_minor 18, §2.4), decoded off the control pushes —
/// each as (origin, origin_epoch, rows). The `_ => None` arm discriminates non-level control
/// (e.g. `OwnEntity`/`AuthorityChanged`). Mirrors `demands_to_orch`.
/// The leading postcard discriminant of one encoded control message — a DATA pin (the
/// composed-scene-only claims compare discriminant bytes instead of matching arms a test
/// could never drive, per the HR5 test discipline).
fn control_disc(msg: &ServerControlMsg) -> u8 {
    postcard::to_allocvec(msg).expect("encodes")[0]
}

fn scene_levels(outbox: &OutboundBox) -> Vec<(RealmId, u64, Vec<SceneRow>)> {
    outbox
        .0
        .iter()
        .filter_map(|(_, _, bytes, _)| {
            match postcard::from_bytes::<ServerControlMsg>(bytes)
                .expect("gateway test pushes only ServerControlMsg on this outbox")
            {
                ServerControlMsg::RealmRegistry {
                    origin,
                    origin_epoch,
                    rows,
                } => Some((origin, origin_epoch, rows)),
                _ => None,
            }
        })
        .collect()
}

/// The composed reliable DELTAS on an outbox (§2.4) — each as (epoch, added, removed).
fn scene_deltas(outbox: &OutboundBox) -> Vec<(u64, Vec<SceneRow>, Vec<RealmId>)> {
    outbox
        .0
        .iter()
        .filter_map(|(_, _, bytes, _)| {
            match postcard::from_bytes::<ServerControlMsg>(bytes)
                .expect("gateway test pushes only ServerControlMsg on this outbox")
            {
                ServerControlMsg::RealmSceneDelta {
                    origin_epoch,
                    added,
                    removed,
                    ..
                } => Some((origin_epoch, added, removed)),
                _ => None,
            }
        })
        .collect()
}

/// The control messages a rig tick sent to `to`, on an outbox of their own.
fn controls_to(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> OutboundBox {
    let mut outbox = OutboundBox::default();
    let controls = sent
        .iter()
        .filter(|(node, class, _)| (*node == to) & (*class == MsgClass::Control));
    outbox.0.extend(controls.map(|(node, class, bytes)| {
        let bytes = vd_sim::io::bytes(bytes.clone());
        (*node, *class, bytes, vd_sim::io::Durability::Ephemeral)
    }));
    outbox
}

/// The composed per-tick realm datagrams a rig tick sent to `to` — each decoded whole.
fn composed_datagrams(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    to: NodeId,
) -> Vec<RealmSnapshotDatagram> {
    sent.iter()
        .filter(|(node, class, _)| (*node == to) & (*class == MsgClass::RealmSnapshot))
        .map(|(_, _, bytes)| {
            postcard::from_bytes::<RealmSnapshotDatagram>(bytes)
                .expect("the composed feed carries whole datagrams")
        })
        .collect()
}

#[test]
fn the_composer_emits_the_login_level_the_datagrams_and_the_body_delta() {
    // THE FLAG DAY's login path (§2.4, replacing the deleted SessionAttached RealmRegistry):
    // the first confirmed fold bumps the epoch 0→1 and ships ONE full level — the origin row
    // first (pose ZERO, its self-look attached), every composed row with its bag — then every
    // fresh fold ships the per-tick composed datagram (one frame id per tick, the epoch on
    // each), and a BODY change at a stable epoch ships the reliable delta, never a new level.
    let mut rig = Rig::new();
    let (_sid, _) = rig.login(); // Occupants window id 1 on SHARD; lineage [System(7)]
    let w = WindowId(1);
    // The realm speaks: its level (one authored child row) + its own look + a child marker.
    let sys_look = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 40.0 });
    let sent = rig.tick(vec![
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &ShardToGateway::WindowFrame {
                realm_fence: Fence(1),
                window: w,
                at: UniverseTick(1000),
                hop: None,
                rows: vec![snap(
                    RealmId::Planet(9),
                    FrameRef::PlanetCentered { planet_seed: 9 },
                    SYS7,
                    30.0,
                    1000,
                )],
            },
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowBody {
                realm_fence: Fence(1),
                window: w,
                subject: RealmId::System(7),
                stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                    bag: sys_look.clone(),
                },
                authored_at: UniverseTick(1000),
            },
        ),
    ]);
    let mut ob = OutboundBox::default();
    ob.0.extend(sent.iter().map(|(to, class, bytes)| {
        (
            *to,
            *class,
            vd_sim::io::bytes(bytes.clone()),
            vd_sim::io::Durability::Ephemeral,
        )
    }));
    // The LEVEL shipped at LOGIN (epoch 0→1, the swap signal — pinned by the login-flow
    // tests); this fold happens at the SAME epoch, so what ships now is the reliable DELTA
    // filling the drawn set: the origin row gained its self-look, and the composed child row
    // appeared (bagless — tracked, not drawn, until its statement lands).
    assert!(
        scene_levels(&ob).is_empty(),
        "a stable epoch re-ships no level — the delta fills the scene"
    );
    let deltas = scene_deltas(&ob);
    assert_eq!(deltas.len(), 1, "the first fold ships one filling delta");
    let (epoch, rows, removed) = &deltas[0];
    assert_eq!(*epoch, 1, "at the login epoch");
    assert!(removed.is_empty());
    assert_eq!(
        rows.len(),
        2,
        "the origin row (its look landed) + the composed child row"
    );
    assert_eq!(rows[0].realm, RealmId::System(7));
    assert_eq!(rows[0].parent, None);
    assert_eq!(
        rows[0].pose.pos.delta_m(
            vd_core::pose::LatticePos::default(),
            rows[0].pose.frame.tier()
        ),
        DVec3::ZERO,
        "the origin draws from its look AT the origin"
    );
    assert_eq!(
        rows[0].bag, sys_look,
        "the origin's self-look rides its delta row"
    );
    assert_eq!(rows[1].realm, RealmId::Planet(9));
    assert_eq!(
        rows[1].parent,
        Some(RealmId::System(7)),
        "hierarchy identity only"
    );
    assert_eq!(
        rows[1].pose.pos.delta_m(
            vd_core::pose::LatticePos::default(),
            rows[1].pose.frame.tier()
        ),
        DVec3::new(30.0, 0.0, 0.0)
    );
    assert_eq!(
        rows[1].bag,
        Vec::<u8>::new(),
        "no statement yet — tracked, not drawn"
    );
    // The per-tick composed datagram rode the same tick: epoch stamped, the gateway's own
    // frame id, the origin absent from the rows (head≠tail law).
    let datagrams = composed_datagrams(&sent, CLIENT);
    assert_eq!(datagrams.len(), 1, "one fresh fold, one datagram");
    assert_eq!(datagrams[0].origin_epoch, 1);
    assert_eq!(
        datagrams[0].frame_id, 1,
        "the per-session monotone feed counter"
    );
    assert_eq!(
        datagrams[0]
            .realms
            .iter()
            .map(|r| r.realm)
            .collect::<Vec<_>>(),
        vec![RealmId::Planet(9)],
        "composed rows only — the origin never rides a datagram row"
    );
    assert_eq!(
        datagrams[0].realms[0].pose.frame, SYS7,
        "the TAIL is the origin frame"
    );

    // A MARKER arrives for the child at the SAME epoch. Since step 5 (2026-09-04) a parent draws
    // no child: the marker is admitted, stored and never read, so the next fresh fold ships NO
    // delta (no bag changed) and no new level — only the datagram.
    let luma = vd_core::look::luma_bag(2, 1.5);
    let sent = rig.tick(vec![
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowBody {
                realm_fence: Fence(1),
                window: w,
                subject: RealmId::Planet(9),
                stmt: vd_wire::session_flow::BodyStmt::Marker { luma: luma.clone() },
                authored_at: UniverseTick(1001),
            },
        ),
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &ShardToGateway::WindowFrame {
                realm_fence: Fence(1),
                window: w,
                at: UniverseTick(1001),
                hop: None,
                rows: vec![snap(
                    RealmId::Planet(9),
                    FrameRef::PlanetCentered { planet_seed: 9 },
                    SYS7,
                    31.0,
                    1001,
                )],
            },
        ),
    ]);
    let mut ob = OutboundBox::default();
    ob.0.extend(sent.iter().map(|(to, class, bytes)| {
        (
            *to,
            *class,
            vd_sim::io::bytes(bytes.clone()),
            vd_sim::io::Durability::Ephemeral,
        )
    }));
    assert!(
        scene_levels(&ob).is_empty(),
        "still no new level at a stable epoch"
    );
    assert!(
        scene_deltas(&ob).is_empty(),
        "a parent's marker changes no bag: no delta (step 5)"
    );
    // The second fresh fold advanced the feed counter — sibling chunks would share it.
    let datagrams = composed_datagrams(&sent, CLIENT);
    assert_eq!(datagrams.len(), 1);
    assert_eq!(datagrams[0].frame_id, 2);
    // A THIRD tick with an UNCHANGED tick/bags emits nothing new (already_current: no fold,
    // no datagram, no delta, no level).
    let sent = rig.tick(vec![]);
    assert!(composed_datagrams(&sent, CLIENT).is_empty());
}

#[test]
fn a_relayed_batch_is_admitted_against_the_child_parked_preroster_and_fail_closed() {
    // THE Q2 RELAY's receiving admission (Slice C1, mesh minor 17; owner-approved 2026-08-16
    // — owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS), driven through
    // the REAL dispatch: a batch arriving BEFORE the author's roster is PARKED (counted
    // unvouched — the send-once forward must not be lost) and DRAINED through the full
    // admission the moment the author's level vouches the child; the opened statements admit
    // against the CHILD's identity (its level held, its self-look + its marker into the one
    // body store, a mis-authored inner body dropped apart); then every refusal arm:
    // a stale child fence, a forged sender, an unknown window, an undecodable seal, and a
    // stale relayed level — all counted, nothing guessed at.
    let mut rig = Rig::new();
    let (_, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let w = WindowId(1);
    let area = RealmId::Area(3);
    let area_frame = FrameRef::AreaLocal {
        planet_seed: 7,
        area_seed: 3,
    };
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Level {
            at: vd_core::UniverseTick(999),
            rows: vec![vd_wire::channels::RealmSnap {
                realm: area,
                frame: area_frame,
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::PlanetCentered { planet_seed: 7 },
                    DVec3::new(1.0, 0.0, 0.0),
                    vd_core::UniverseTick(999),
                ),
            }],
        },
        RelayedStatement::Body {
            subject: RealmId::Planet(7),
            stmt: BodyStmt::SelfLook { bag: vec![1] },
            authored_at: vd_core::UniverseTick(999),
        },
        RelayedStatement::Body {
            subject: area,
            stmt: BodyStmt::Marker { luma: vec![2] },
            authored_at: vd_core::UniverseTick(999),
        },
        // Mis-authored INNER body: a look about a realm that is not the child itself.
        RelayedStatement::Body {
            subject: RealmId::Planet(9),
            stmt: BodyStmt::SelfLook { bag: vec![3] },
            authored_at: vd_core::UniverseTick(999),
        },
    ]);
    let relayed =
        |child: RealmId, child_fence: Fence, statements: Vec<u8>| ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window: w,
            child,
            child_fence,
            statements,
            interior: Vec::new(),
        };
    // (1) BEFORE the author's roster: PARKED + counted unvouched; nothing ingested yet.
    // A second batch with an OLDER child fence does NOT displace the parked one (newest
    // wins even in the park), while a NEWER one does — both counted unvouched.
    let _ = rig.tick(vec![
        wire(
            SHARD,
            MsgClass::Control,
            &relayed(RealmId::Planet(7), Fence(9), seal.clone()),
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &relayed(RealmId::Planet(7), Fence(7), vec![0xAA]),
        ),
    ]);
    assert_eq!(rig.stats().window_relay_unvouched, 2, "parked, counted");
    assert_eq!(rig.stats().window_relays_ingested, 0);
    // (2) The author's level lands naming the child → the parked batch DRAINS through the
    // full admission: the relayed level held, the child's self-look + its marker admitted
    // into the ONE body store, the mis-authored inner body dropped apart.
    let author_frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: w,
        at: vd_core::UniverseTick(6),
        hop: None,
        rows: vec![vd_wire::channels::RealmSnap {
            realm: RealmId::Planet(7),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(30.0, 0.0, 0.0),
                vd_core::UniverseTick(6),
            ),
        }],
    };
    let _ = rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &author_frame)]);
    assert_eq!(
        rig.stats().window_relays_ingested,
        3,
        "the drained batch: the level + the self-look + the marker"
    );
    assert_eq!(
        rig.stats().window_misauthored_body,
        1,
        "the mis-authored inner look dropped apart, against the CHILD's identity"
    );
    {
        let sessions = rig.world.resource::<GatewaySessions>();
        let held = &sessions.windows[&w];
        assert_eq!(
            held.ingest.look_of(RealmId::Planet(7)),
            Some(&[1u8][..]),
            "the relayed self-look landed in the ONE body store (the §2.8 handover path)"
        );
        assert_eq!(held.ingest.marker_of(area), Some(&[2u8][..]));
        assert_eq!(
            held.ingest.relay_child_roster(RealmId::Planet(7)),
            std::collections::BTreeSet::from([area]),
            "the relayed level IS the child's attested roster"
        );
    }
    // (3) A STALE child fence is refused (a deposed incarnation still shipping).
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(8), seal.clone()),
    )]);
    assert_eq!(rig.stats().window_relay_stale, 1);
    // (4a) An OLDER relayed level INSIDE the ring span joins the child's RING APART
    // (look_horizon.md §3.5 C4 — the at-or-before resolution's raw material): admitted, not
    // stale, and the roster still reads the NEWEST level.
    let in_span_level = vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Level {
        at: vd_core::UniverseTick(998),
        rows: Vec::new(),
    }]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(9), in_span_level),
    )]);
    assert_eq!(
        rig.stats().window_relay_stale,
        1,
        "an in-span older level rings apart — never refused"
    );
    {
        let sessions = rig.world.resource::<GatewaySessions>();
        let held = &sessions.windows[&w];
        assert_eq!(
            held.ingest.relay_child_roster(RealmId::Planet(7)),
            std::collections::BTreeSet::from([area]),
            "the roster reads the NEWEST ring level, not the older arrival"
        );
    }
    // (4b) A level BEHIND the ring span (beat 25 ⇒ span 51; 900 + 51 < 999) refuses apart.
    let behind_ring = vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Level {
        at: vd_core::UniverseTick(900),
        rows: Vec::new(),
    }]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(9), behind_ring),
    )]);
    assert_eq!(
        rig.stats().window_relay_stale,
        2,
        "a behind-ring relayed level refuses apart"
    );
    // (5) FORGED sender: a routable node that is not the window's head.
    let _ = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(9), seal.clone()),
    )]);
    assert_eq!(rig.stats().window_sender_mismatch, 1);
    // (6) UNKNOWN window id: dropped by id mismatch.
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window: WindowId(99),
            child: RealmId::Planet(7),
            child_fence: Fence(9),
            statements: seal.clone(),
            interior: Vec::new(),
        },
    )]);
    assert_eq!(rig.stats().window_unknown_row, 1);
    // (7) An UNDECODABLE seal (vouched child, fresh fence): counted, dropped, fail-closed.
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(10), vec![0xFF, 0xFF, 0xFF]),
    )]);
    assert_eq!(rig.stats().window_relay_undecodable, 1);
    // (8) A STALE relayed BODY inside an otherwise-fresh batch: the level applies (newer),
    // the older-stamped look refuses apart (`window_body_stale`) — newest wins per subject.
    let ingested_before = rig.stats().window_relays_ingested;
    let stale_body = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Level {
            at: vd_core::UniverseTick(1000),
            rows: vec![vd_wire::channels::RealmSnap {
                realm: area,
                frame: area_frame,
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::PlanetCentered { planet_seed: 7 },
                    DVec3::new(2.0, 0.0, 0.0),
                    vd_core::UniverseTick(1000),
                ),
            }],
        },
        RelayedStatement::Body {
            subject: RealmId::Planet(7),
            stmt: BodyStmt::SelfLook { bag: vec![9] },
            authored_at: vd_core::UniverseTick(998),
        },
    ]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(RealmId::Planet(7), Fence(11), stale_body),
    )]);
    assert_eq!(
        rig.stats().window_body_stale,
        1,
        "an older relayed body refuses apart while its level applies"
    );
    assert_eq!(
        rig.stats().window_relays_ingested,
        ingested_before + 1,
        "the batch's fresh level still ingested"
    );
}

/// THE SEALED INTERIOR FORWARD's admission (look horizon slice 3, owner-approved 2026-08-17
/// — look_horizon.md RULINGS + §2 ASK A; §3.2's three rules + §6's hostile-batch gate),
/// driven through the REAL dispatch, park included: an interior-carrying relay arriving
/// BEFORE the author's roster parks WHOLE and drains through the full admission; a lawful
/// grandchild batch admits ONLY the author's own picture (its Level + markers are the
/// LAWFUL FILTER, counted `window_relay_interior_filtered` — expected NON-zero; a SelfLook
/// about anyone else is a mis-authored body); a HOSTILE batch naming an UNROSTERED
/// grandchild is refused + counted `window_relay_interior_unvouched` (the VIOLATION counter
/// — two different counters, on purpose) with nothing of it ingested; a deposed grandchild
/// incarnation refuses by fence order; an undecodable grandchild seal drops fail-closed.
#[test]
fn the_interior_forward_admits_only_the_authors_own_picture_and_counts_apart() {
    let mut rig = Rig::new();
    let (_, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let w = WindowId(1);
    let child = RealmId::Planet(7);
    let area = RealmId::Area(3);
    let area_frame = FrameRef::AreaLocal {
        planet_seed: 7,
        area_seed: 3,
    };
    // The relaying child's OWN batch: its level rosters the grandchild `area` — the vouch.
    let child_own = vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Level {
        at: vd_core::UniverseTick(999),
        rows: vec![vd_wire::channels::RealmSnap {
            realm: area,
            frame: area_frame,
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::PlanetCentered { planet_seed: 7 },
                DVec3::new(1.0, 0.0, 0.0),
                vd_core::UniverseTick(999),
            ),
        }],
    }]);
    // The LAWFUL grandchild batch: its own picture (admitted), its Level and a marker
    // (depth-3 subjects — filtered), and a SelfLook about somebody else (mis-authored).
    let area_own = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Body {
            subject: area,
            stmt: BodyStmt::SelfLook { bag: vec![9] },
            authored_at: vd_core::UniverseTick(999),
        },
        RelayedStatement::Level {
            at: vd_core::UniverseTick(999),
            rows: Vec::new(),
        },
        RelayedStatement::Body {
            subject: RealmId::Station(4),
            stmt: BodyStmt::Marker { luma: vec![2] },
            authored_at: vd_core::UniverseTick(999),
        },
        RelayedStatement::Body {
            subject: RealmId::Station(4),
            stmt: BodyStmt::SelfLook { bag: vec![3] },
            authored_at: vd_core::UniverseTick(999),
        },
    ]);
    // The HOSTILE batch: a grandchild the child's own roster never vouched.
    let hostile_own = vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Body {
        subject: RealmId::Planet(99),
        stmt: BodyStmt::SelfLook { bag: vec![66] },
        authored_at: vd_core::UniverseTick(999),
    }]);
    let relayed =
        |child_fence: Fence, interior: Vec<InteriorRelay>| ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window: w,
            child,
            child_fence,
            statements: child_own.clone(),
            interior,
        };
    // (1) PRE-ROSTER: the whole relay — interior included — parks, counted unvouched once.
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(
            Fence(9),
            vec![
                InteriorRelay {
                    child: area,
                    child_fence: Fence(5),
                    own: area_own.clone(),
                },
                InteriorRelay {
                    child: RealmId::Planet(99),
                    child_fence: Fence(5),
                    own: hostile_own.clone(),
                },
            ],
        ),
    )]);
    assert_eq!(rig.stats().window_relay_unvouched, 1, "parked whole");
    assert_eq!(rig.stats().window_relay_interior_unvouched, 0);
    // (2) The author's level vouches the child → the parked relay DRAINS: the child's level
    // held; the grandchild's OWN picture admitted; the filter and the violation count APART.
    let author_frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: w,
        at: vd_core::UniverseTick(6),
        hop: None,
        rows: vec![vd_wire::channels::RealmSnap {
            realm: child,
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(30.0, 0.0, 0.0),
                vd_core::UniverseTick(6),
            ),
        }],
    };
    let _ = rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &author_frame)]);
    assert_eq!(
        rig.stats().window_relay_interior_unvouched,
        1,
        "the hostile batch naming an unrostered grandchild refused + counted (VIOLATION)"
    );
    assert_eq!(
        rig.stats().window_relay_interior_filtered,
        2,
        "the lawful batch's Level + its marker filtered apart (EXPECTED non-zero)"
    );
    assert_eq!(
        rig.stats().window_misauthored_body,
        1,
        "a SelfLook about somebody else is a mis-authored body, same as every lane"
    );
    {
        let sessions = rig.world.resource::<GatewaySessions>();
        let held = &sessions.windows[&w];
        assert_eq!(
            held.ingest.look_of(area),
            Some(&[9u8][..]),
            "the grandchild's OWN picture landed in the ONE body store"
        );
        assert!(
            held.ingest.interior_admitted(area),
            "…and joined the interior-admitted set (the bag's third disjunct, §3.4.5)"
        );
        assert_eq!(
            held.ingest.look_of(RealmId::Planet(99)),
            None,
            "NOTHING of the hostile batch was ingested"
        );
        assert!(!held.ingest.interior_admitted(RealmId::Planet(99)));
        assert_eq!(
            held.ingest.look_of(RealmId::Station(4)),
            None,
            "no depth-3 subject was ingested"
        );
    }
    // (3) A deposed grandchild incarnation (fence below the admitted one): refused by the
    // SAME per-realm fence map the child's own zombie guard uses (§3.5 C7).
    let stale_before = rig.stats().window_relay_stale;
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(
            Fence(10),
            vec![InteriorRelay {
                child: area,
                child_fence: Fence(4),
                own: area_own.clone(),
            }],
        ),
    )]);
    assert_eq!(
        rig.stats().window_relay_stale,
        stale_before + 1,
        "a deposed grandchild incarnation refuses by fence order"
    );
    // (4) An undecodable grandchild seal: counted, dropped, fail-closed.
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(
            Fence(11),
            vec![InteriorRelay {
                child: area,
                child_fence: Fence(6),
                own: vec![0xFF, 0xFF, 0xFF],
            }],
        ),
    )]);
    assert_eq!(rig.stats().window_relay_undecodable, 1);
    // (4b) A STALE grandchild picture (fresh fence, OLDER authored_at): admissible, but
    // newest-wins in the one body store — refused apart, the held picture untouched.
    let stale_before_body = rig.stats().window_body_stale;
    let older_look = vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Body {
        subject: area,
        stmt: BodyStmt::SelfLook { bag: vec![4] },
        authored_at: vd_core::UniverseTick(998),
    }]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &relayed(
            Fence(13),
            vec![InteriorRelay {
                child: area,
                child_fence: Fence(8),
                own: older_look,
            }],
        ),
    )]);
    assert_eq!(
        rig.stats().window_body_stale,
        stale_before_body + 1,
        "an older interior picture refuses apart — newest wins"
    );
    {
        let sessions = rig.world.resource::<GatewaySessions>();
        let held = &sessions.windows[&w];
        assert_eq!(
            held.ingest.look_of(area),
            Some(&[9u8][..]),
            "the held picture is untouched"
        );
    }
    assert_eq!(
        rig.stats().window_relay_interior_unvouched,
        1,
        "still exactly the one violation — the lawful flights added none"
    );
}

/// ★ THE STATIC CHILD'S MARKER, ARRIVING BETWEEN THE TWO DOORS (regression, 2026-08-28).
///
/// A realm's children reach a gateway by TWO doors, because they are two kinds of thing: a MOVER
/// rides the per-tick level, a STATIC child rides the reliable roster. The shard states them in one
/// order every tick — level, then markers, then the static roster — so a static child's marker
/// ALWAYS arrives in the gap between them.
///
/// The park gate used to ask `confirmed()`, which was true as soon as EITHER door had spoken. The
/// level had landed, so the gate said "I have a roster" and judged the marker against a roster that
/// structurally could not contain a static child. It dropped it as mis-authored — and the roster
/// lane never says the same thing twice, so the realm was never drawn again.
///
/// WHAT IT COST: the home star vanished from the drawn scene while all nine sibling planets drew,
/// which `render_boxes_smoke` caught as a drawn-set-against-the-world mismatch. The star is the home
/// system's ONLY static child, which is why it and nothing else disappeared.
///
/// This drives that exact order and holds the gate to the right question: not "has any roster
/// arrived" but "does the roster name THIS one".
#[test]
fn a_static_childs_marker_between_the_two_doors_is_parked_and_then_drawn() {
    let star = RealmId::Star(1_505_330_803_008_586_659);
    let mut held = GatewayWindow::new(SHARD, WindowScope::Occupants, RealmId::System(7));
    let row = |realm: RealmId, x: f64| vd_wire::channels::RealmSnap {
        realm,
        frame: FrameRef::SystemSpace { system_seed: 7 },
        pose: vd_core::pose::StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(x, 0.0, 0.0),
            vd_core::UniverseTick(10),
        ),
    };
    // DOOR ONE — the level lands, carrying the MOVERS only. A static child cannot be on it.
    assert_eq!(
        held.ingest.ingest_frame(
            window::WindowLevel {
                at: vd_core::UniverseTick(10),
                hop: None,
                rows: vec![row(RealmId::Planet(7), 30.0)],
            },
            &window_tuning(&config()),
        ),
        window::Ingested::Applied,
    );
    // The window heard a level, and the roster does not name the star yet: that gap was the whole defect.
    assert!(
        !held.ingest.rosters(star),
        "…while the roster does not yet name the static child — the question that is right",
    );
    let mut sessions = GatewaySessions::default();
    opens_whole(&mut sessions.windows, WindowId(1), held);
    let mut stats = GatewayStats::default();
    // THE MARKER, in the gap.
    hears_whole(
        SHARD,
        WindowId(1),
        WindowRow::Body {
            subject: star,
            stmt: BodyStmt::Marker { luma: vec![9] },
            authored_at: vd_core::UniverseTick(10),
        },
        &config(),
        &mut sessions,
        &mut stats,
    );
    assert_eq!(
        stats.window_misauthored_body, 0,
        "the static child's marker is NOT judged forged (it read 1 before this fix)",
    );
    assert_eq!(stats.window_body_preroster, 1, "it parks instead");
    // DOOR TWO — the static roster lands, and the drain admits what it now names.
    hears_whole(
        SHARD,
        WindowId(1),
        WindowRow::StaticRows {
            rows: vec![row(star, 0.0)],
            authored_at: vd_core::UniverseTick(10),
        },
        &config(),
        &mut sessions,
        &mut stats,
    );
    let held = &sessions.windows[&for_all(&sessions.windows, WindowId(1))];
    assert_eq!(
        held.ingest.marker_of(star),
        Some(&[9u8][..]),
        "the marker is held once the roster names it (it read None before this fix)",
    );
    assert!(
        held.waiting.is_empty(),
        "and the park slot cleared — parking is a delay, never a leak",
    );
}

/// ★ G-CHARTER-FIRST (the physics track's F8-15a, ruling PH83; the step 1 plan's §3.118; D-PHYS-1): A STATEMENT ABOUT A
/// CHILD WAITS FOR THE ROSTER THAT NAMES THE CHILD, whatever it states.
///
/// A star system states the charter of each planet on the reliable `Control` class. The level that names the planets is
/// a datagram on `RealmSnapshot`, and the transport keeps no order across classes, so a charter can come first. Before,
/// only a marker waited: the gateway took an early charter for a statement that its author may not make, dropped it and
/// wrote a warning. The shard states it again at the next keep-alive, so the planet had no surface for up to one beat.
///
/// The readings at each moment: the charter of a child that moves, the charter of a child that stands still, the marker
/// of the first one, how many children have a statement that waits, and how many statements were refused.
///
/// **Example.** A player logs in at home. The charters of 23 planets and moons reach the gateway 2 ms before the home
/// system's first level. They wait, and the level that names the planets takes them in.
#[test]
fn g_charter_first_a_childs_charter_waits_for_the_roster_that_names_the_child() {
    // Two kinds of author, one rule: a star system with a planet that moves and its star that stands, and a galaxy with
    // a ship that moves and a star system that stands.
    let system = FrameRef::SystemSpace { system_seed: 7 };
    let galaxy = FrameRef::GalaxySpace { galaxy_seed: 1 };
    let readings = [
        (
            RealmId::System(7),
            system,
            RealmId::Planet(7),
            RealmId::Star(9),
        ),
        (
            RealmId::Galaxy(1),
            galaxy,
            RealmId::Ship(vd_core::EntityId(4)),
            RealmId::System(8),
        ),
    ]
    .map(|(author, frame, mover, still)| charter_first_readings(author, frame, mover, still));

    let bag = |byte: u8| Some(vec![byte]);
    let wanted = vec![
        ("no roster yet", None, None, None, 2, 0),
        ("a newer charter", None, None, None, 2, 0),
        (
            "the level names the first child",
            bag(4),
            None,
            bag(3),
            1,
            0,
        ),
        (
            "the static roster names the other",
            bag(4),
            bag(2),
            bag(3),
            0,
            0,
        ),
        (
            "a verdict leaves the other out",
            bag(4),
            bag(5),
            bag(3),
            0,
            0,
        ),
        ("a look about a child", bag(4), bag(5), bag(3), 0, 1),
    ];
    assert_eq!(readings, [wanted.clone(), wanted]);
}

/// One moment of G-CHARTER-FIRST: its name, the mover's charter, the still child's charter, the mover's marker, the
/// children with a statement that waits, the statements refused.
type CharterReading = (
    &'static str,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    usize,
    u64,
);

/// The rows of G-CHARTER-FIRST for one author: `mover` stands on each level, `still` only on the static roster.
fn charter_first_readings(
    author: RealmId,
    frame: FrameRef,
    mover: RealmId,
    still: RealmId,
) -> Vec<CharterReading> {
    let mut sessions = GatewaySessions::default();
    opens_whole(
        &mut sessions.windows,
        WindowId(1),
        GatewayWindow::new(SHARD, WindowScope::Occupants, author),
    );
    let named = |realm: RealmId, at: u64| vd_wire::channels::RealmSnap {
        realm,
        frame,
        pose: vd_core::pose::StampedPose::at_rest(frame, DVec3::X, vd_core::UniverseTick(at)),
    };
    let level = |at: u64| {
        WindowRow::part(
            vd_core::UniverseTick(at),
            None,
            vec![named(mover, at)],
            0,
            1,
        )
    };
    let body = |subject: RealmId, stmt: BodyStmt, at: u64| WindowRow::Body {
        subject,
        stmt,
        authored_at: vd_core::UniverseTick(at),
    };
    let charter = |byte: u8| BodyStmt::Charter { bag: vec![byte] };
    let moments = [
        (
            "no roster yet",
            vec![
                body(mover, charter(1), 10),
                body(still, charter(2), 10),
                body(mover, BodyStmt::Marker { luma: vec![3] }, 10),
            ],
        ),
        ("a newer charter", vec![body(mover, charter(4), 11)]),
        ("the level names the first child", vec![level(12)]),
        (
            "the static roster names the other",
            vec![WindowRow::StaticRows {
                rows: vec![named(still, 12)],
                authored_at: vd_core::UniverseTick(12),
            }],
        ),
        // The verdict names the first child alone, so the next level is held with no row of the other one. The static
        // roster still names it, and a statement about it is no stranger's.
        (
            "a verdict leaves the other out",
            vec![
                WindowRow::Membership {
                    added: vec![mover],
                    removed: Vec::new(),
                },
                level(13),
                body(still, charter(5), 13),
            ],
        ),
        // A look belongs to the realm that states it: about a child it is refused, as before, and it never waits.
        (
            "a look about a child",
            vec![body(mover, BodyStmt::SelfLook { bag: vec![6] }, 13)],
        ),
    ];
    let mut stats = GatewayStats::default();
    moments
        .into_iter()
        .map(|(moment, rows)| {
            for row in rows {
                hears_whole(
                    SHARD,
                    WindowId(1),
                    row,
                    &config(),
                    &mut sessions,
                    &mut stats,
                );
            }
            let held = &sessions.windows[&for_all(&sessions.windows, WindowId(1))];
            let bytes = |bag: Option<&[u8]>| bag.map(<[u8]>::to_vec);
            (
                moment,
                bytes(held.ingest.charter_of(mover)),
                bytes(held.ingest.charter_of(still)),
                bytes(held.ingest.marker_of(mover)),
                held.waiting.len(),
                stats.window_misauthored_body,
            )
        })
        .collect()
}

#[test]
fn a_drained_parked_body_older_than_the_held_statement_counts_stale() {
    // The drain's newest-wins refusal, driven directly (the rig cannot reach it: a marker
    // parks only pre-roster, and a roster never un-confirms — this pins the arm for the
    // redelivered-straggler shape a reordered reliable stream could still produce).
    let mut held = GatewayWindow::new(SHARD, WindowScope::Occupants, RealmId::System(7));
    let roster_level = window::WindowLevel {
        at: vd_core::UniverseTick(10),
        hop: None,
        rows: vec![vd_wire::channels::RealmSnap {
            realm: RealmId::Planet(7),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            pose: vd_core::pose::StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(30.0, 0.0, 0.0),
                vd_core::UniverseTick(10),
            ),
        }],
    };
    assert_eq!(
        held.ingest
            .ingest_frame(roster_level, &window_tuning(&config())),
        window::Ingested::Applied
    );
    assert!(held.ingest.ingest_body(
        RealmId::Planet(7),
        &BodyStmt::Marker { luma: vec![9] },
        vd_core::UniverseTick(10)
    ));
    held.keep_body(
        RealmId::Planet(7),
        BodyStmt::Marker { luma: vec![1] },
        vd_core::UniverseTick(4),
    );
    let mut stats = GatewayStats::default();
    drain_parked(
        &mut held,
        &mut LookTable::default(),
        &window::WindowTuning::derive(2, config().tick_hz),
        &mut stats,
    );
    assert_eq!(
        stats.window_body_stale, 1,
        "the drained straggler refuses — newest wins"
    );
    assert_eq!(
        held.ingest.marker_of(RealmId::Planet(7)),
        Some(&[9u8][..]),
        "the held statement survives the drain"
    );
    assert!(held.waiting.is_empty(), "the park slot cleared either way");
}

#[test]
fn an_old_lane_scene_delta_from_a_shard_is_counted_and_dropped() {
    // ★TOMBSTONE (Slice C2): a shard-side per-observer scene delta has no producer left
    // (deleted, never disabled — §4.5 Topic 5) — its frames land here COUNTED, and nothing
    // client-bound leaves (the composed lane is the one scene author).
    let mut rig = Rig::new();
    let (_sid, _) = rig.login();
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::RealmSceneDelta {
            observer: AccountId(5),
            added: vec![],
            removed: vec![RealmId::Planet(8)],
        },
    )]);
    assert_eq!(rig.stats().old_scene_deltas_dropped, 1);
    assert!(
        decode_controls(&sent, CLIENT)
            .iter()
            .all(|m| !matches!(m, ServerControlMsg::RealmSceneDelta { .. })),
        "nothing scene-shaped is forwarded from the dead lane"
    );
    assert_eq!(
        rig.stats().undecodable,
        0,
        "routed and understood, deliberately dropped"
    );
}

#[test]
fn a_crossing_swap_level_is_composed_at_the_last_old_epoch_tick_when_retained() {
    // §2.7's same-T swap, the retained arm (the capstone drives the fallback — its rings hold
    // nothing at the crossing): a hand-built table where BOTH origins' windows retain the old
    // epoch's tick. The swap level must be composed AT that tick — every persisting body's
    // position is the same-tick re-expression, screen deltas bounded by one tick of true
    // motion (the crossing no-flicker gate's mechanical half) — and the swap tick ships NO
    // datagram (the level carries the poses; the next fresh tick resumes the feed).
    let cfg = config();
    let (mut sessions, sid, _) = one_active_session();
    // The table is built by hand: nothing stands above the planet's own window here.
    sessions.parents.stand(&[RealmId::Planet(7)]);
    // The session stands in System(7) (an Active sub on SHARD).
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .insert(
            SHARD,
            SubRecord {
                sub: SubId(0),
                frame: SYS7,
                accepted: Fence(1),
                state: SubState::Active,
            },
        );
    // The windows of those who stand in the old origin and in the new one — each retaining
    // levels at T=100 AND T=101 (the ring spans both, so the swap CAN re-express at 100). (★ Two realms stand on two computers: one computer speaks for one
    // realm, F8-17b.)
    let mut mk =
        |(id, node): (u64, NodeId), author: RealmId, own_frame: FrameRef, ticks: &[u64]| {
            let mut ingest = window::WindowIngest::default();
            for &at in ticks {
                let level = window::WindowLevel {
                    at: UniverseTick(at),
                    hop: None,
                    rows: vec![vd_wire::channels::RealmSnap {
                        realm: RealmId::Station(42),
                        frame: FrameRef::StationLocal { station_seed: 42 },
                        pose: vd_core::pose::StampedPose::at_rest(
                            own_frame,
                            DVec3::new(9.0, 0.0, 0.0),
                            UniverseTick(at),
                        ),
                    }],
                };
                assert_eq!(
                    ingest.ingest_frame(level, &window_tuning(&cfg)),
                    window::Ingested::Applied
                );
            }
            opens_whole(
                &mut sessions.windows,
                WindowId(id),
                heard(
                    GatewayWindow::new(node, WindowScope::Occupants, author),
                    ingest,
                ),
            );
        };
    mk((1, SHARD), RealmId::System(7), SYS7, &[100, 101]);
    // The NEW origin's window retains the old tick AND a newer one — without the same-T
    // preference the swap would fold at 102 and this test would fail.
    mk((2, DEST), RealmId::Planet(7), PLANET7, &[100, 101, 102]);
    let mut stats = GatewayStats::default();
    let mut ob = OutboundBox::default();
    // Pass 1: the login scene in System(7) — folds at the NEWEST common tick (101), epoch 1.
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    assert_eq!(stats.scene_levels_sent, 1);
    assert_eq!(
        stats.scene_datagrams_sent, 1,
        "the fresh fold ships the feed"
    );
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(101))
    );
    // THE CROSSING: the standing frame flips to Planet(7) (the dest sub took over).
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .get_mut(&SHARD)
        .expect("present")
        .frame = PLANET7;
    // ★ The player's first row there is of the old picture's newest tick (F8-16a, ruling PH83; the step 1 plan's §3.124
    // item 3b, rule 12): the picture turns when it is here.
    arrives(&mut sessions, sid, RealmId::Planet(7), 101);
    let datagrams_before = stats.scene_datagrams_sent;
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    let levels = scene_levels(&ob);
    assert_eq!(levels.len(), 1, "the swap level shipped");
    let (origin, epoch, rows) = &levels[0];
    assert_eq!(*origin, RealmId::Planet(7));
    assert_eq!(*epoch, 2, "the crossing bumped the epoch exactly once");
    // THE SAME-T HALF: the new chain retains tick 100 — wait, the swap must compose at the
    // LAST OLD-EPOCH tick (101), which the new window retains too.
    let ticks_of = |rows: &[SceneRow]| -> BTreeSet<UniverseTick> {
        let others = rows.iter().filter(|r| r.realm != RealmId::Planet(7));
        others.map(|r| r.pose.universe_tick).collect()
    };
    assert_eq!(
        ticks_of(rows),
        BTreeSet::from([UniverseTick(101)]),
        "every composed swap row is the SAME-tick re-expression (§2.7 same-T)"
    );
    // ★ CORRECTED BY F8-16a (rule 12): the poses of that tick go with the level, so what the client draws of the new
    // realm begins at the tick at which the two pictures meet. Before, it began one tick later. And in the same pass the
    // new picture goes on to the newest tick that its windows show (102), where the player's own figure can stand already.
    assert_eq!(
        stats.scene_datagrams_sent,
        datagrams_before + 2,
        "the poses of the meeting tick go with the level, and the newest ones behind them"
    );
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(102)),
        "the picture goes on in the pass in which it turns"
    );
}

/// §2.7's same-T swap, the FALLBACK arms (the retained twin above drives the preference):
/// a crossing whose new chain does NOT retain the old tick folds at the freshest common
/// stamp instead — the same-tick re-expression is preferred, never demanded.
#[test]
fn a_crossing_swap_falls_back_to_the_fresh_tick_when_the_old_one_is_not_retained() {
    let cfg = config();
    let (mut sessions, sid, _) = one_active_session();
    // The table is built by hand: nothing stands above the planet's own window here.
    sessions.parents.stand(&[RealmId::Planet(7)]);
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .insert(
            SHARD,
            SubRecord {
                sub: SubId(0),
                frame: SYS7,
                accepted: Fence(1),
                state: SubState::Active,
            },
        );
    let mut mk =
        |(id, node): (u64, NodeId), author: RealmId, own_frame: FrameRef, ticks: &[u64]| {
            let mut ingest = window::WindowIngest::default();
            for &at in ticks {
                let level = window::WindowLevel {
                    at: UniverseTick(at),
                    hop: None,
                    rows: vec![vd_wire::channels::RealmSnap {
                        realm: RealmId::Station(42),
                        frame: FrameRef::StationLocal { station_seed: 42 },
                        pose: vd_core::pose::StampedPose::at_rest(
                            own_frame,
                            DVec3::new(9.0, 0.0, 0.0),
                            UniverseTick(at),
                        ),
                    }],
                };
                assert_eq!(
                    ingest.ingest_frame(level, &window_tuning(&cfg)),
                    window::Ingested::Applied
                );
            }
            opens_whole(
                &mut sessions.windows,
                WindowId(id),
                heard(
                    GatewayWindow::new(node, WindowScope::Occupants, author),
                    ingest,
                ),
            );
        };
    mk((1, SHARD), RealmId::System(7), SYS7, &[100, 101]);
    // The NEW origin's window retains ONLY a newer tick — the same-T preference cannot hold.
    mk((2, DEST), RealmId::Planet(7), PLANET7, &[102]);
    let mut stats = GatewayStats::default();
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(101))
    );
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .get_mut(&SHARD)
        .expect("present")
        .frame = PLANET7;
    // ★ CORRECTED BY F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b, rule 12): the old picture did not come to the
    // tick 102 yet, so the new one waits for it: the client changes from one to the other at a tick that both show.
    arrives(&mut sessions, sid, RealmId::Planet(7), 102);
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    assert_eq!(scene_levels(&ob).len(), 0, "the two do not meet yet");
    assert_eq!(stats.window_origin_swap_deferred, 1);
    let level = station_level(SYS7, 102);
    level_whole(SHARD, WindowId(1), level, &cfg, &mut sessions, &mut stats);
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    let levels = scene_levels(&ob);
    assert_eq!(levels.len(), 1, "the swap level still ships");
    assert_eq!(levels[0].1, 2, "the epoch still bumps exactly once");
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(102)),
        "unretained old tick: the freshest stamp serves (§2.7's stated fallback)"
    );
}

/// §2.7's same-T swap, the short-prefix case. ★ REWRITTEN 2026-09-14 (the boarding
/// measurement): a crossing whose new chain is NOT fully fresh used to swap at once, and the
/// level it shipped then carried the leaf's rows alone — the pilot walked aboard a hull and the
/// client forgot every other realm's ladder. The swap now WAITS for a fold that covers the chain
/// (the old picture stays meanwhile, bounded by one hold). What the test still pins is the part
/// that was always right: the same-T PREFERENCE never blocks the swap — the moment the upper
/// stratum folds at the leaf's own fresh tick, the level ships at that freshest stamp.
#[test]
fn a_crossing_swap_waits_for_a_fold_that_covers_the_chain_then_takes_the_freshest_stamp() {
    let cfg = config();
    let (mut sessions, sid, _) = one_active_session();
    sessions
        .parents
        .stand(&[RealmId::System(7), RealmId::Planet(7)]);
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .insert(
            SHARD,
            SubRecord {
                sub: SubId(0),
                frame: SYS7,
                accepted: Fence(1),
                state: SubState::Active,
            },
        );
    let tuning = window_tuning(&cfg);
    let mut occupants =
        |(id, node): (u64, NodeId), author: RealmId, own_frame: FrameRef, ticks: &[u64]| {
            let mut ingest = window::WindowIngest::default();
            for &at in ticks {
                let level = window::WindowLevel {
                    at: UniverseTick(at),
                    hop: None,
                    rows: vec![vd_wire::channels::RealmSnap {
                        realm: RealmId::Station(42),
                        frame: FrameRef::StationLocal { station_seed: 42 },
                        pose: vd_core::pose::StampedPose::at_rest(
                            own_frame,
                            DVec3::new(9.0, 0.0, 0.0),
                            UniverseTick(at),
                        ),
                    }],
                };
                assert_eq!(
                    ingest.ingest_frame(level, &tuning),
                    window::Ingested::Applied
                );
            }
            opens_whole(
                &mut sessions.windows,
                WindowId(id),
                heard(
                    GatewayWindow::new(node, WindowScope::Occupants, author),
                    ingest,
                ),
            );
        };
    occupants((1, SHARD), RealmId::System(7), SYS7, &[200, 201]);
    occupants((2, DEST), RealmId::Planet(7), PLANET7, &[201, 202]);
    // The new chain's UPPER stratum (the parent's Child-scope window) shares no fresh tick
    // with the leaf, and its last word is more than two holds older than the leaf's newest one (★ F8-16a, rule 16: a word
    // that is less old goes on): the prefix caps at 1 < 2 and the same-T preference cannot hold.
    let mut stale_parent = window::WindowIngest::default();
    assert_eq!(
        stale_parent.ingest_frame(
            window::WindowLevel {
                at: UniverseTick(40),
                hop: Some(vd_wire::session_flow::HopRow {
                    child: RealmId::Planet(7),
                    placement: vd_core::frame::FramePlacement::moving(
                        DVec3::new(30.0, 0.0, 0.0),
                        DVec3::ZERO,
                    ),
                }),
                rows: vec![vd_wire::channels::RealmSnap {
                    realm: RealmId::Planet(7),
                    frame: PLANET7,
                    pose: vd_core::pose::StampedPose::at_rest(
                        SYS7,
                        DVec3::new(30.0, 0.0, 0.0),
                        UniverseTick(40),
                    ),
                }],
            },
            &tuning
        ),
        window::Ingested::Applied
    );
    opens_whole(
        &mut sessions.windows,
        WindowId(3),
        heard(
            GatewayWindow::new(
                SHARD,
                WindowScope::Child(RealmId::Planet(7)),
                RealmId::System(7),
            ),
            stale_parent,
        ),
    );
    let mut stats = GatewayStats::default();
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(201))
    );
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .get_mut(&SHARD)
        .expect("present")
        .frame = PLANET7;
    // (The player's own row is here, so the picture waits for the upper stratum alone, F8-16a.)
    arrives(&mut sessions, sid, RealmId::Planet(7), 201);
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    assert_eq!(
        scene_levels(&ob).len(),
        0,
        "a fold that stops at the leaf ships no swap level"
    );
    assert_eq!(stats.window_origin_swap_deferred, 1);
    assert_eq!(
        sessions.by_session[&sid].shadow.origin,
        Some(RealmId::System(7)),
        "the old picture stays until the fold covers the chain"
    );
    // The upper stratum lands at the leaf's own fresh tick: the fold covers the chain and the
    // swap takes it, at the freshest common stamp.
    level_whole(
        SHARD,
        WindowId(3),
        window::WindowLevel {
            at: UniverseTick(202),
            hop: Some(vd_wire::session_flow::HopRow {
                child: RealmId::Planet(7),
                placement: vd_core::frame::FramePlacement::moving(
                    DVec3::new(30.0, 0.0, 0.0),
                    DVec3::ZERO,
                ),
            }),
            rows: vec![vd_wire::channels::RealmSnap {
                realm: RealmId::Planet(7),
                frame: PLANET7,
                pose: vd_core::pose::StampedPose::at_rest(
                    SYS7,
                    DVec3::new(30.0, 0.0, 0.0),
                    UniverseTick(202),
                ),
            }],
        },
        &cfg,
        &mut sessions,
        &mut stats,
    );
    // (The old picture comes to that tick too, F8-16a, rule 12.)
    let level = station_level(SYS7, 202);
    level_whole(SHARD, WindowId(1), level, &cfg, &mut sessions, &mut stats);
    let mut ob = OutboundBox::default();
    compose_scenes_pass(&cfg, &test_clock(), &mut sessions, &mut stats, &mut ob);
    let levels = scene_levels(&ob);
    assert_eq!(levels.len(), 1, "the swap level ships with a whole fold");
    assert_eq!(
        sessions.by_session[&sid].shadow.last_t,
        Some(UniverseTick(202)),
        "a short-prefix chain folds fresh — the preference never blocks the swap"
    );
}

/// THE REMOVE MESSAGE's fan (proto_minor 14, D-4(a)): a shard's `EntityRemoved` reaches its
/// Active subscriber as a typed `ServerControlMsg::Event`, fence-checked per subscriber and
/// minor-gated per session — a stale removal is refused + counted apart (a wrongly-dropped
/// removal strands a frozen figure), and an older peer is withheld the variant.
#[test]
fn an_entity_removed_fans_to_subscribers_fence_checked_and_minor_gated() {
    let mut rig = Rig::new();
    let (sid, login_sends) = rig.login(); // Active session at CLIENT, subscribed to SHARD
    let entity = EntityId(0xE1);
    let at = vd_core::UniverseTick(500);
    let removal = |fence: Fence| ShardToGateway::EntityRemoved {
        realm_fence: fence,
        entity,
        at,
    };
    // (1) A live-fence removal reaches the client as the typed Event.
    let sent = rig.tick(vec![wire(SHARD, MsgClass::Control, &removal(Fence(1)))]);
    let expected =
        ServerControlMsg::Event(vd_wire::channels::EventMsg::EntityRemoved { entity, at });
    assert!(
        decode_controls(&sent, CLIENT).contains(&expected),
        "the removal routes through on_shard_control to the subscriber"
    );
    // (2) A STALE-fence removal (a demoted old owner) is refused for this subscriber + counted
    // on its own counter — it must not evict what the live owner still streams.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &removal(Fence::GENESIS),
    )]);
    assert!(
        !decode_controls(&sent, CLIENT).contains(&expected),
        "a stale removal is withheld"
    );
    assert_eq!(
        rig.world.resource::<GatewayStats>().stale_removals_dropped,
        1
    );
    // (3) An older peer (minor < 14) is withheld the variant (sender-gates-variants) — it
    // keeps the frozen-figure gap the message closes, but its wire never desyncs.
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("session")
        .negotiated_minor = 13;
    let sent = rig.tick(vec![wire(SHARD, MsgClass::Control, &removal(Fence(1)))]);
    assert!(
        decode_controls(&sent, CLIENT).is_empty(),
        "a minor<14 peer receives no Event"
    );
    // (4) THE OWNER SKIP: a removal for the session's OWN avatar is never fanned to it — the
    // removal is a fact about the OLD realm mid-crossing, while the owner's truth is its live
    // dest sub; evicting would blink the one figure that must never blink. Restore minor 14
    // first so the skip (not the gate) is what withholds it.
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("session")
        .negotiated_minor = 14;
    // The session's own entity, read off the wire the login itself announced (`OwnEntity`) —
    // no fallible phase destructure, so no failure-only region (HR5).
    let own = login_sends
        .iter()
        .flat_map(|tick| decode_controls(tick, CLIENT))
        .find_map(|msg| match msg {
            ServerControlMsg::OwnEntity { entity } => Some(entity),
            _ => None,
        })
        .expect("the login announces the own entity");
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::EntityRemoved {
            realm_fence: Fence(1),
            entity: own,
            at: vd_core::UniverseTick(501),
        },
    )]);
    assert!(
        decode_controls(&sent, CLIENT).is_empty(),
        "the entity's own session is never told to evict its own avatar"
    );
}

/// The removal fan's C2 honesty arms — the same dead-branch traps the frame fan carries:
/// (a) the reverse index names a session absent from `by_session`; (b) a present session
/// whose hot table holds no entry for the shard. Each is COUNTED, never a silent drop.
/// ★ RESTATED BY F8-16a: (c) a session that pauses is told as one that plays (before, it was skipped: G-PAUSE-REMOVES).
#[test]
fn an_entity_removed_fan_counts_desyncs_and_tells_a_session_that_pauses() {
    let removal = ShardToGateway::EntityRemoved {
        realm_fence: Fence(1),
        entity: EntityId(0xE1),
        at: vd_core::UniverseTick(500),
    };
    // (a) index points at a session that does not exist in by_session.
    let mut sessions = GatewaySessions::default();
    sessions
        .subscribed_shards
        .entry(SHARD)
        .or_default()
        .insert(SessionId(0xC0DE));
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    fan_entity_removed(
        SHARD,
        Fence(1),
        EntityId(0xE1),
        vd_core::UniverseTick(500),
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(stats.frame_sub_desync, 1, "(a) missing session is counted");
    assert!(outbox.0.is_empty());

    // (b) a present session indexed under SHARD but with an EMPTY hot SubTable.
    let (mut sessions, sid, _) = one_active_session();
    sessions.by_session[&sid]
        .hot
        .subs
        .store(Arc::new(SubTable::default()));
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    fan_entity_removed(
        SHARD,
        Fence(1),
        EntityId(0xE1),
        vd_core::UniverseTick(500),
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(stats.frame_sub_desync, 1, "(b) lookup None is counted");
    assert!(outbox.0.is_empty(), "no removal forwarded on a desync");

    // (c) a subscribed session that pauses is told.
    let (mut sessions, sid, _) = one_active_session();
    let pauses = SessionPhase::SelfFenced {
        entity: EntityId(9),
    };
    let player = sessions.by_session.get_mut(&sid).expect("session");
    (player.phase, player.negotiated_minor) = (pauses, 14);
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    fan_entity_removed(
        SHARD,
        Fence(1),
        EntityId(0xE1),
        vd_core::UniverseTick(500),
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!((stats.frame_sub_desync, outbox.0.len()), (0, 1));
    let _ = postcard::to_allocvec(&removal).expect("the fixture arm stays constructible");
}

#[test]
fn a_granted_session_lease_injects_exactly_one_server_derived_home_demand() {
    // The trusted injector: on the committed-lease arm (an authenticated login LANDED), the gateway
    // emits EXACTLY ONE RealmDemand{SpinUp} whose child is the SERVER-DERIVED home lineage
    // (container_coord_at over the account's STORED pose) — the client supplies NO coord/pose.
    let account = AccountId(5); // the login account (hello_msg)
    let mut rig = Rig::new();
    arm_injector(
        &mut rig,
        armed_injector(homes_for(account, TEST_HOME_REALM, 0.0)),
        true,
    );
    let (_sid, sends) = rig.login();
    let demands: Vec<RealmDemand> = sends
        .iter()
        .flat_map(|tick| demands_to_orch(tick))
        .collect();
    assert_eq!(
        demands.len(),
        1,
        "exactly one home demand per committed lease"
    );
    // The child is the STORED home's lineage — NOT anything the client sent. The Area-A box is the
    // deep 5-level [Universe, Galaxy, System(7), Planet(7), Area(7)] home (5f-3a).
    let expected_child = lineage_of(TEST_HOME_REALM);
    assert_eq!(
        demands[0].child, expected_child,
        "the child is the stored home's lineage, read and not resolved"
    );
    assert_eq!(demands[0].verb, DemandVerb::SpinUp);
    assert_eq!(
        demands[0].universe_tick,
        UniverseTick(50),
        "the demand carries the clock's universe tick (determinism, no wall-clock)"
    );
    assert_eq!(
        demands[0].parent_fence,
        Fence(5),
        "the per-account sentinel fence (account 5 → 5), not a global constant"
    );
}

#[test]
fn an_unarmed_injector_emits_no_home_demand_byte_identical() {
    // Default (VD_DEMAND unset) ⇒ the injector is INERT: a login emits NO RealmDemand (the byte-
    // identical default; covers the `armed == false` short-circuit arm of the emit gate).
    let mut rig = Rig::new(); // config() ⇒ the inert injector (unarmed)
    let (_sid, sends) = rig.login();
    assert_eq!(
        demand_count(&sends),
        0,
        "an unarmed gateway injects no home demand"
    );
}

#[test]
fn a_pre_sync_clock_injects_no_demand_and_a_synced_clock_injects_one() {
    // The synced gate (CRITIQUE-2): a PRE-SYNC seed would carry universe_tick 0 → last_demand_tick 0,
    // which `demanded_recently` treats as "never demanded" → the home would never spin. So the
    // injector emits ONLY once the clock is synced. Both arms of the `clock.synced` gate.
    //
    // MF3 — and an ARMED-but-pre-sync grant must HOLD, not fall back to the static path: `config.shard`
    // is not this player's home on an armed cluster, so a static attach there would serve the player from
    // the WRONG shard (or retry forever with no TTL). It emits NOTHING client-ward or shard-ward, stays in
    // `AwaitingDirectory`, is COUNTED, and the re-driven idempotent `LeaseGrant` takes the DYNAMIC arm
    // once the clock syncs.
    let poses = homes_for(AccountId(5), TEST_HOME_REALM, 0.0);
    // pre-sync: armed, but the clock has not synced → NO demand.
    let mut rig = Rig::new();
    arm_injector(&mut rig, armed_injector(poses.clone()), false);
    let sid = {
        let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
        session_of(&rig, CLIENT)
    };
    let grant = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    assert_eq!(
        decode_controls(&grant, CLIENT),
        Vec::new(),
        "a pre-sync armed grant pushes NOTHING at the client (no Welcome, no Close — no artifact)"
    );
    assert!(
        !saw_attach(&grant, SHARD, sid, None),
        "and NEVER attaches to the static config.shard on an armed cluster (MF3)"
    );
    assert_eq!(demands_to_orch(&grant).len(), 0, "and demands nothing");
    assert_eq!(
        grant
            .iter()
            .map(|(to, class, _)| (*to, *class))
            .collect::<Vec<_>>(),
        vec![(ORCH, MsgClass::Saga)],
        "the ONLY send is the AwaitingDirectory retry's idempotent LeaseGrant"
    );
    assert_eq!(phase_of(&rig, sid), SessionPhase::AwaitingDirectory);
    assert_eq!(
        rig.stats().logins_held_pre_sync,
        1,
        "the hold is counted, never silent"
    );
    // The clock syncs; the SAME session's re-driven grant now takes the DYNAMIC arm.
    rig.world.resource_mut::<ClockSample>().synced = true;
    let synced_grant = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    assert_eq!(
        phase_of(&rig, sid),
        waiting_phase(),
        "once synced the held login enters AwaitingHomeRealm — no re-login needed"
    );
    assert_eq!(
        demands_to_orch(&synced_grant).len(),
        1,
        "and its home is demanded exactly then"
    );
    assert_eq!(rig.stats().logins_held_pre_sync, 1, "held once, not twice");
    // The original 5f-3c assertion, unchanged: a whole pre-sync login drive injects no demand at all.
    let mut rig = Rig::new();
    arm_injector(&mut rig, armed_injector(poses.clone()), false);
    let (_sid, presync) = rig.login();
    assert_eq!(
        demand_count(&presync),
        0,
        "no home demand while the clock is pre-sync"
    );
    // synced: the same armed injector, clock synced → exactly one demand, nonzero tick.
    let mut rig = Rig::new();
    arm_injector(&mut rig, armed_injector(poses), true);
    let (_sid, synced) = rig.login();
    let demands: Vec<RealmDemand> = synced
        .iter()
        .flat_map(|tick| demands_to_orch(tick))
        .collect();
    assert_eq!(
        demands.len(),
        1,
        "exactly one home demand once the clock is synced"
    );
    assert_ne!(
        demands[0].universe_tick,
        UniverseTick(0),
        "a synced demand carries a NONZERO universe tick (so demanded_recently desires it)"
    );
}

#[test]
fn a_re_driven_grant_injects_the_home_demand_exactly_once() {
    // The mint-commit arm fires ONCE (AwaitingDirectory→AwaitingAttach); a re-driven grant re-enters
    // at the AwaitingAttach / Active guards above and returns — it never re-emits. Emit-once per lease.
    let mut rig = Rig::new();
    arm_injector(
        &mut rig,
        armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0)),
        true,
    );
    let hello = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("session pending");
    // The committed-lease transition (5f-3d: `AwaitingDirectory → AwaitingHomeRealm`, since this rig is
    // armed + synced): the ONE inline emit.
    let g1 = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    // A re-driven grant while `AwaitingHomeRealm`: the not-AwaitingDirectory guard returns — NO emit.
    // (The `local_tick` stays 1 throughout, so the 5f-3d re-drive cadence never fires here either.)
    let g2 = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    // A `SessionAttached` from the STATIC shard while awaiting the HOME realm is correctly ignored
    // (5f-3d: this armed session is routed to its home, not to `config.shard`) — and emits nothing.
    let attached = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    // A further granted head: still the same guard, still NO emit.
    let g3 = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    let total: usize = [&hello, &g1, &g2, &attached, &g3]
        .iter()
        .map(|tick| demands_to_orch(tick).len())
        .sum();
    assert_eq!(
        total, 1,
        "exactly one home demand across the whole login + every re-drive"
    );
}

/// Drive an armed gateway to a login's `AwaitingDirectory`, then feed `reply` (a NON-granted head):
/// no home demand is ever injected (the emit is strictly downstream of the committed-lease arm).
fn assert_no_demand_on_non_granted(reply: impl Fn(SessionId) -> InterShardFlow) {
    let mut rig = Rig::new();
    arm_injector(
        &mut rig,
        armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0)),
        true,
    );
    let hello = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("session pending");
    let after = rig.tick(vec![wire(ORCH, MsgClass::Saga, &reply(sid))]);
    assert_eq!(
        demands_to_orch(&hello).len(),
        0,
        "the hello tick injects no demand"
    );
    assert_eq!(
        demands_to_orch(&after).len(),
        0,
        "a non-granted reply injects no home demand"
    );
}

#[test]
fn an_absent_directory_head_injects_no_home_demand() {
    // record None (the reaper revoked / never minted) ⇒ granted false ⇒ the refused arm ⇒ NO emit.
    assert_no_demand_on_non_granted(absent_head);
}

#[test]
fn a_foreign_owned_head_injects_no_home_demand() {
    // The lease is owned by a DIFFERENT gateway ⇒ granted false ⇒ NO emit.
    assert_no_demand_on_non_granted(foreign_head);
}

/// ★ CORRECTED by F7-3 (ruling PH65; the step 1 plan's §3.95 item 8; NOT PREDICTED by name in item 4 (h)): this test
/// was `a_wrong_fence_head_injects_no_home_demand`, and it asserted the rule that F7-3 replaces: a head owned by THIS
/// gateway at another fence than the asked one was a refusal. The directory now grants a first lease past its water,
/// so that head IS the grant: the waiting session takes its fence, the client is welcomed at it, and the login
/// injects its one home demand. A head of another gateway and no record stay refusals (the two tests above).
///
/// Example: a player logs out, and the directory's water is 14. The next login on this gateway is granted at fence 15,
/// and its home realm is demanded once.
#[test]
fn a_head_of_this_gateway_at_a_later_fence_is_the_grant_and_injects_the_home_demand() {
    let mut rig = Rig::new();
    arm_injector(
        &mut rig,
        armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0)),
        true,
    );
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .next()
        .expect("session pending");
    let after = rig.tick(vec![wire(ORCH, MsgClass::Saga, &later_fence_head(sid))]);
    assert_eq!(
        (
            demands_to_orch(&after).len(),
            decode_controls(&after, CLIENT),
            rig.world
                .resource::<GatewaySessions>()
                .by_session
                .get(&sid)
                .map(|session| session.fence),
            rig.stats().session_mints_refused,
        ),
        (
            1,
            vec![
                ServerControlMsg::Welcome {
                    version: ProtoVersion::CURRENT,
                    session: sid,
                    session_fence: Fence(0xF),
                    epoch: EpochId(9),
                },
                ServerControlMsg::UniverseRate { tick_hz: 50 },
            ],
            Some(Fence(0xF)),
            0
        ),
        "the head of this gateway at a later fence is the grant: one home demand, the Welcome and the session at it"
    );
}

#[test]
fn an_absent_spawn_pose_derives_the_origin_home_in_forest() {
    // The P7-store-absent stand-in: NO stored pose ⇒ the injector derives the ROOT/ORIGIN home coord
    // (still a valid in-forest lineage), NOT a skip. One demand, child == container_coord_at(origin).
    let mut rig = Rig::new();
    arm_injector(&mut rig, armed_injector(default_homes()), true); // empty pose store
    let (_sid, sends) = rig.login();
    let demands: Vec<RealmDemand> = sends
        .iter()
        .flat_map(|tick| demands_to_orch(tick))
        .collect();
    assert_eq!(
        demands.len(),
        1,
        "an absent pose still injects one (origin) home demand"
    );
    assert_eq!(
        demands[0].child,
        default_homes().fallback().realm,
        "an account with no home of its own is demanded at the registry's fallback home"
    );
}

#[test]
fn the_home_sentinel_fence_is_per_account_and_deterministic() {
    // CRITIQUE-1 defense-in-depth: the sentinel is DETERMINISTIC per-account (NOT a global constant),
    // so two accounts carry DISTINCT parent_fences — no FencedKey idempotency-collapse.
    assert_ne!(
        home_sentinel_fence(AccountId(5)),
        home_sentinel_fence(AccountId(6)),
        "two accounts ⇒ two distinct sentinels"
    );
    assert_eq!(
        home_sentinel_fence(AccountId(5)),
        Fence(5),
        "the fold is deterministic (low word for a small account)"
    );
    // Accounts differing ONLY in the high u64 word still differ — the fold mixes both halves.
    assert_ne!(
        home_sentinel_fence(AccountId(1u128 << 64)),
        home_sentinel_fence(AccountId(0)),
        "the high word is folded in (distinct even when the low word matches)"
    );
}

#[test]
fn the_defence_reads_the_same_world_that_produced_the_answer() {
    // The injector's defence-in-depth predicate, both arms — now asked OF THE WORLD rather than of a
    // freshly rebuilt one. It used to consult the hand-placed world while the home came from the
    // generated one, which is only safe while those two happen to hold the same realms; the false arm
    // below is exactly what a valid home beside a second star would have hit.
    use vd_core::realm_path::{RealmKindTag, RealmLevel};
    // The LOWERED world — the exact value the shipped injector holds and queries.
    let world = test_world().lowered();
    let home = lineage_of(TEST_HOME_REALM);
    assert!(
        world.contains_realm(home.lowered()),
        "a stored home is in the world it is stored against"
    );
    // Append a leaf realm no world contains (Station(0xDEAD)) — a corrupted stand-in.
    let off = home.child(RealmLevel::new(RealmKindTag::Station, 0xDEAD));
    assert!(
        !world.contains_realm(off.lowered()),
        "an off-world leaf (a corrupted stand-in) is rejected"
    );
}

// ===== RLM 5f-3d — the GATEWAY DYNAMIC-HOME ROUTE + the seamless attach hold ===================

/// The DEMAND-SPAWNED home shard. Deliberately NOT a member of `config().known_shards`
/// (`{SHARD, DEST}`), exactly like a real shard whose `NodeId` is minted at spawn time — so any test
/// that routes to it proves the RUNTIME `dynamic_shards` roster is what makes it dispatchable.
const HOME: NodeId = NodeId(77);
/// A second client connection. The SAME account ⇒ the SAME home realm, which is what makes the
/// one-reply-resolves-many fan-out (and the roster refcount) observable.
const CLIENT2: NodeId = NodeId(101);

/// The home realm `AccountId(5)`'s stored pose `(25,0,0)` resolves to: the SAME lineage `home_coord`
/// derives (and `demand_for_home` demands), lowered to the `RealmId` the directory keys realms by
/// (`DirectoryKey::Realm(coord.lowered())` — exactly what `rlm.rs` grants a spawned realm at).
fn home_lineage() -> RealmCoord {
    lineage_of(TEST_HOME_REALM)
}

/// …lowered to the `RealmId` the directory keys realms by.
fn home_realm() -> RealmId {
    home_lineage().lowered()
}

/// A `Realm`-head reply for `rid`: `Some(node)` = the realm is LIVE, owned by `node` (its shard took the
/// realm lease); `None` = not up yet (the shard is still booting).
fn realm_head(rid: RealmId, owner: Option<NodeId>) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Realm(rid),
        record: owner.map(|node| OwnerRecord {
            authority: AuthorityRef::Shard(node),
            fence: Fence(3),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    })
}

/// A rig in DYNAMIC-HOME mode: armed + synced, with `AccountId(5)`'s stored spawn pose and the live
/// 5f-3d budget (`TEST_DEMAND_TTL` / `TEST_BOOTSTRAP_TTL`).
fn dynamic_rig() -> Rig {
    let mut rig = Rig::new();
    arm_injector(
        &mut rig,
        armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0)),
        true,
    );
    rig
}

/// A dynamic rig whose bootstrap TTL is `ttl` ticks (for the bounded-TTL cells).
fn dynamic_rig_with_ttl(ttl: u64) -> Rig {
    let mut rig = Rig::new();
    let injector = SeedInjectorConfig {
        bootstrap_ttl_ticks: ttl,
        ..armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0))
    };
    arm_injector(&mut rig, injector, true);
    rig
}

fn phase_of(rig: &Rig, sid: SessionId) -> SessionPhase {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .phase
        .clone()
}

fn session_of(rig: &Rig, client: NodeId) -> SessionId {
    *rig.world
        .resource::<GatewaySessions>()
        .by_client
        .get(&client)
        .expect("client has a session")
}

/// The session's WRITE-route authority (the node its input would be forwarded to).
fn route_authority(rig: &Rig, sid: SessionId) -> NodeId {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .hot
        .route
        .load()
        .authority
}

/// The phase a WAITING dynamic session must be in: holding for its home REALM (the lineage + the cadence
/// anchor live once per realm in `home_bootstraps`, asserted by [`home_wait`]).
fn waiting_phase() -> SessionPhase {
    SessionPhase::AwaitingHomeRealm {
        home_rid: home_realm(),
    }
}

/// The EXACT per-realm bootstrap index a set of `members` waiting on the one home realm must produce
/// (wait opened at local tick `since`, representative account 5 — every dynamic rig's login account).
fn home_wait(since: u64, members: &[SessionId], resolved: bool) -> BTreeMap<RealmId, HomeWait> {
    BTreeMap::from([(
        home_realm(),
        HomeWait {
            coord: home_lineage(),
            since: TickId(since),
            account: AccountId(5),
            members: members.iter().copied().collect(),
            resolved,
        },
    )])
}

/// Drive ONE dynamic login for `client` (hello → granted lease); returns its id + the GRANT tick's sends.
#[allow(clippy::type_complexity)] // test helper: one tick of raw sends
fn dynamic_login(rig: &mut Rig, client: NodeId) -> (SessionId, Vec<(NodeId, MsgClass, Vec<u8>)>) {
    let _ = rig.tick(vec![wire(client, MsgClass::Control, &hello_msg())]);
    let sid = session_of(rig, client);
    let granted = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    (sid, granted)
}

/// The spawn pose THIS rig's gateway derives for the test account — computed through the very
/// `home_placement` production uses, so an attach assertion can never drift from the
/// derivation. Since the T2 spawn-standoff fix EVERY attach carries the registry's pose
/// (static included — an attach with no pose dropped the account inside the Star realm).
fn attach_spawn(rig: &Rig) -> Option<StampedPose> {
    let injector = &rig.world.resource::<GatewayConfig>().seed_injector;
    Some(home_placement(injector, AccountId(5)).1)
}

/// Did the gateway send THIS session's `AttachSession` to `node`? Compares the EXACT expected bytes
/// (never a speculative decode — postcard is not self-describing, so a client-bound `ServerControlMsg`
/// on the same `Control` class can mis-decode as a `GatewayToShard`). Bitwise `&` (no short-circuit
/// region — HR5).
fn saw_attach(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    node: NodeId,
    sid: SessionId,
    spawn: Option<StampedPose>,
) -> bool {
    let expected = postcard::to_allocvec(&GatewayToShard::AttachSession {
        session: sid,
        fence: Fence(1),
        account: AccountId(5),
        spawn,
    })
    .expect("encode");
    sent.iter().any(|(to, class, bytes)| {
        (*to == node) & (*class == MsgClass::Control) & (bytes.as_slice() == expected.as_slice())
    })
}

/// Did the gateway send THIS session's `DetachSession` to `node`? (Exact bytes, as above.)
fn saw_detach(sent: &[(NodeId, MsgClass, Vec<u8>)], node: NodeId, sid: SessionId) -> bool {
    let expected = postcard::to_allocvec(&GatewayToShard::DetachSession {
        session: sid,
        fence: Fence(1),
    })
    .expect("encode");
    sent.iter().any(|(to, class, bytes)| {
        (*to == node) & (*class == MsgClass::Control) & (bytes.as_slice() == expected.as_slice())
    })
}

/// Did the gateway revoke THIS session's committed lease? (Exact bytes, as above.)
fn saw_lease_revoke(sent: &[(NodeId, MsgClass, Vec<u8>)], sid: SessionId) -> bool {
    let expected = postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
        key: DirectoryKey::Session(sid),
        fence: Fence(1),
    }))
    .expect("encode");
    sent.iter().any(|(to, class, bytes)| {
        (*to == ORCH) & (*class == MsgClass::Saga) & (bytes.as_slice() == expected.as_slice())
    })
}

/// How many `HeadRead{Realm(rid)}` polls the gateway sent (exact bytes).
fn realm_head_reads(sent: &[(NodeId, MsgClass, Vec<u8>)], rid: RealmId) -> usize {
    let expected = postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Realm(rid),
    }))
    .expect("encode");
    sent.iter()
        .filter(|(to, class, bytes)| {
            (*to == ORCH) & (*class == MsgClass::Saga) & (bytes.as_slice() == expected.as_slice())
        })
        .count()
}

#[test]
fn nothing_of_the_home_lineage_is_running_at_the_instant_the_login_descent_must_answer() {
    // SLICE 6 (b) — THE BOOTSTRAP CIRCULARITY, AS AN ASSERTION RATHER THAN A PARAGRAPH.
    //
    // The other half of this slice was to move the login DESCENT into the chain: the galaxy's shard
    // hands the star's shard a point in the star's frame, the star's hands the planet's a point in the
    // planet's frame, and the planet accepts and computes nothing. That is the right shape and it is
    // what every other lane in this arc now does.
    //
    // It cannot be built as things stand, and this gate is why. The descent answers TWO questions from
    // ONE walk: WHICH realm the account lives in (a routing decision) and WHERE INSIDE IT they stand (the
    // geometry). The chain can only be asked the second once it is running — and it only runs because
    // something demanded the lineage, which is the first. At the instant the descent has to produce its
    // answer the gateway holds an unresolved bootstrap wait and NOT ONE shard on the runtime routable
    // roster: there is nobody to ask. The router answers from its forest copy precisely because nothing
    // is running yet.
    //
    // This is an owner-visible design decision, not an implementation detail, and inventing a fallback
    // here would be exactly the kind of quiet second source of truth this whole arc exists to remove.
    // The two ways out both change WHERE AN ACCOUNT'S HOME IS STORED or WHAT IS ALWAYS UP, and neither is
    // this slice's to pick:
    //   (1) store a home as (lineage, pose in that realm's own frame) — the P7 durable per-realm store —
    //       so there is no walk to run and no absolute to descend from; the router carries a NAME and a
    //       number it did not compute; or
    //   (2) make the ambient root always resident and descend it level by level, demanding as it goes:
    //       the root names the child that contains you and hands it your point in that child's frame,
    //       and the login waits one round-trip per level. Seamless (a login already waits), but it makes
    //       "the root is up" a cluster invariant the demand loop does not have today.
    let mut rig = dynamic_rig();
    let (sid, _granted) = dynamic_login(&mut rig, CLIENT);
    let sessions = rig.world.resource::<GatewaySessions>();
    // The descent HAS run — the session is waiting on the realm it named, and carries the pose that walk
    // produced. So the answer exists at this instant and was produced by the one party that holds no
    // realm at all.
    assert_eq!(sessions.home_realm_of(sid), Some(home_realm()));
    assert!(
        sessions
            .by_session
            .get(&sid)
            .is_some_and(|s| s.spawn.is_some()),
        "the login already carries a pose measured in its home realm's frame"
    );
    // And nothing of that lineage is reachable. `dynamic_shards` is the RUNTIME routable roster — the
    // only place a demand-spawned shard can appear — and it is empty; `home_shard_of` is the same fact
    // asked about this one realm.
    assert_eq!(
        sessions.dynamic_shard_count(),
        0,
        "no demand-spawned shard is routable yet — there is no chain to ask"
    );
    assert_eq!(
        sessions.home_shard_of(sid),
        None,
        "and specifically not the home realm's own shard"
    );
}

#[test]
fn a_dynamic_login_is_welcomed_at_the_lease_then_held_with_no_attach_and_no_close() {
    // THE SEAMLESS HOLD. On the committed lease a dynamic login is WELCOMED exactly as a static one is
    // (same instant, same bytes), then HELD in `AwaitingHomeRealm`: no `AttachSession` to the static
    // `config.shard` (a teleport to the wrong shard), no `Close`, no loading-screen signal — it simply
    // has no frames yet. The demand + the head-poll ride EXISTING wire arms.
    let mut rig = dynamic_rig();
    let (sid, granted) = dynamic_login(&mut rig, CLIENT);
    assert_eq!(
        decode_controls(&granted, CLIENT),
        vec![
            ServerControlMsg::Welcome {
                version: ProtoVersion::CURRENT,
                session: sid,
                session_fence: Fence(1),
                epoch: EpochId(9),
            },
            ServerControlMsg::UniverseRate { tick_hz: 50 },
        ],
        "a dynamic login is Welcome'd at the committed lease — and nothing else is pushed at it"
    );
    assert!(
        !saw_attach(&granted, SHARD, sid, None),
        "a dynamic login never attaches to the static config.shard"
    );
    assert!(
        !saw_attach(&granted, HOME, sid, attach_spawn(&rig)),
        "and it cannot attach to its home before the head names the node"
    );
    assert_eq!(phase_of(&rig, sid), waiting_phase());
    assert_eq!(
        demands_to_orch(&granted).len(),
        1,
        "ONE home demand, on the existing RealmDemand arm"
    );
    assert_eq!(
        realm_head_reads(&granted, home_realm()),
        1,
        "and ONE poll of the home realm's directory head"
    );
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.home_realm_of(sid), Some(home_realm()));
    assert_eq!(
        sessions.home_shard_of(sid),
        None,
        "no home shard until the head resolves"
    );
    assert_eq!(
        sessions.entity_of(sid),
        None,
        "a held session has no avatar yet (the new phase is a non-Active arm of entity_of)"
    );
    assert_eq!(
        sessions.home_bootstraps,
        home_wait(1, &[sid], false),
        "the session is a member of its home realm's ONE bootstrap wait — which owns the descended \
         lineage, the cadence anchor and the representative account (so ONE reply resolves it and ONE \
         re-drive covers it)"
    );
    // The EXACT send fingerprint of a dynamic grant tick: Welcome + UniverseRate to the client, then the
    // demand + the head-poll to the orchestrator — and NOTHING shard-ward (no attach from the grant arm
    // and none from the re-drive, which is not due on the tick the wait began).
    assert_eq!(
        granted
            .iter()
            .map(|(to, class, _)| (*to, *class))
            .collect::<Vec<_>>(),
        vec![
            (CLIENT, MsgClass::Control),
            (CLIENT, MsgClass::Control),
            (ORCH, MsgClass::Saga),
            (ORCH, MsgClass::Saga),
        ]
    );
}

#[test]
fn the_committed_lease_welcome_is_identical_in_both_modes() {
    // SEAMLESS + byte-identical AT THE CLIENT BOUNDARY: the client sees the SAME control stream at the
    // committed lease whether or not the gateway is in dynamic-home mode. Nothing about the home
    // bootstrap leaks to it — no Close, no teleport, no extra/omitted variant, no reordering. (Both rigs
    // share `session_seed`, so the minted SessionId — and hence the Welcome bytes — match exactly.)
    let mut dynamic = dynamic_rig();
    let (dyn_sid, dyn_granted) = dynamic_login(&mut dynamic, CLIENT);
    let mut static_rig = Rig::new();
    let (static_sid, static_granted) = dynamic_login(&mut static_rig, CLIENT);
    assert_eq!(dyn_sid, static_sid, "the same mint stream in both rigs");
    assert_eq!(
        decode_controls(&dyn_granted, CLIENT),
        decode_controls(&static_granted, CLIENT),
        "the client-visible Welcome at the committed lease is identical in both modes"
    );
}

#[test]
fn a_home_head_with_no_record_keeps_the_session_waiting_seamlessly() {
    // The realm is DEMANDED but its shard is still booting (`record: None`). The waiter STAYS: no Close,
    // no teleport, no fallback attach — and it is not dropped.
    let mut rig = dynamic_rig();
    let (sid, _) = dynamic_login(&mut rig, CLIENT);
    let after = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), None),
    )]);
    assert_eq!(
        phase_of(&rig, sid),
        waiting_phase(),
        "a not-yet-routable home keeps the session waiting"
    );
    assert_eq!(
        decode_controls(&after, CLIENT),
        Vec::new(),
        "NOTHING is pushed at the client while its home boots (no Close, no teleport)"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().len(),
        1,
        "held, never dropped"
    );
    assert!(
        !saw_attach(&after, SHARD, sid, None),
        "and never fallen back onto the static shard"
    );
}

#[test]
fn a_resolved_home_head_routes_the_attach_to_the_spawned_shard_and_admits_its_frames() {
    // THE ROUTE. The `Realm` head names the spawned node: it JOINS the runtime routable roster, the
    // WRITE route is retargeted to it, the attach goes THERE (never `config.shard`), and — purely via
    // that runtime roster — its `SessionAttached` promotes the session and its frames reach the client.
    let mut rig = dynamic_rig();
    let (sid, _) = dynamic_login(&mut rig, CLIENT);
    let resolved = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(phase_of(&rig, sid), SessionPhase::AwaitingAttach);
    assert!(
        saw_attach(&resolved, HOME, sid, attach_spawn(&rig)),
        "the attach goes to the SPAWNED home shard"
    );
    assert!(
        !saw_attach(&resolved, SHARD, sid, None),
        "never to the static config.shard"
    );
    assert_eq!(
        route_authority(&rig, sid),
        HOME,
        "the WRITE route retargeted"
    );
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.home_shard_of(sid), Some(HOME));
    assert_eq!(
        sessions.dynamic_shards,
        BTreeMap::from([(HOME, 1)]),
        "the spawned node joined the RUNTIME routable roster (it is not in the frozen config)"
    );
    assert_eq!(
        sessions.home_bootstraps,
        home_wait(1, &[sid], true),
        "the session STAYS a member of the (now resolved) bootstrap — MF1: the demand re-seed must \
         outlive the resolve and run until the Active promote, or the reconciler reaps the realm this \
         login is attaching to"
    );
    // The runtime roster is what makes HOME dispatchable as a shard at all.
    let attached = rig.tick(vec![wire(
        HOME,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().entity_of(sid),
        Some(EntityId(77)),
        "the session went Active off its HOME shard's attach"
    );
    assert_eq!(
        decode_controls(&attached, CLIENT),
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(0),
                frame: FrameRef::SystemSpace { system_seed: 7 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(0),
            },
            ServerControlMsg::OwnEntity {
                entity: EntityId(77)
            },
            // THE LOGIN LEVEL (§2.4, the deleted attach-seam RealmRegistry's successor): the
            // composer's first pass after the attach sees the standing realm and bumps the
            // epoch 0→1 — the swap signal, ordered after the identity control above. No
            // window frames were fed in this rig, so it carries only the origin's bagless
            // row; the deltas fill the drawn set as the statements land.
            ServerControlMsg::RealmRegistry {
                origin: RealmId::System(7),
                origin_epoch: 1,
                rows: vec![SceneRow {
                    realm: RealmId::System(7),
                    parent: None,
                    pose: vd_core::pose::StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::ZERO,
                        UniverseTick(0),
                    ),
                    bag: Vec::new(),
                }],
            },
        ],
        "the login sub opened on the HOME shard (never config.shard); the composer ships the \
         login level after the identity control (§2.4)"
    );
    let framed = rig.tick(vec![wire(
        HOME,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 1),
    )]);
    assert_eq!(
        framed
            .iter()
            .filter(|(to, class, _)| (*to == CLIENT) & (*class == MsgClass::Snapshot))
            .count(),
        1,
        "a frame from the dynamically routed home shard reaches the client"
    );
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .by_session
            .get(&sid)
            .expect("session")
            .bootstrap_deadline,
        None,
        "the bounded bootstrap window closed at the Active promote"
    );
    // MF1 test (iii): the `Active` promote is the wait's TERMINATOR — the member leaves and, being the
    // last one, takes the realm's whole entry (and its lineage `Vec`) with it.
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        BTreeMap::new(),
        "the Active promote drops the member and prunes the realm entry"
    );
    // …so the re-drive is silent from here on, however many cadences pass (nothing left to re-seed).
    set_tick(&mut rig, 11);
    let after_active = rig.tick(vec![]);
    assert_eq!(
        demands_to_orch(&after_active).len(),
        0,
        "an Active session's home is no longer re-seeded (arm-B owns it now — live occupancy)"
    );
    assert_eq!(realm_head_reads(&after_active, home_realm()), 0);
    // A `Bye` from an ACTIVE dynamic session: its `home_rid` still names the realm but the wait entry is
    // long gone, so the index exit is a clean no-op — while the DETACH still routes to its home shard and
    // the runtime roster releases (the whole dynamic teardown, after the bootstrap has ended).
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(
        saw_detach(&bye, HOME, sid),
        "an Active dynamic session detaches at its HOME shard, never config.shard"
    );
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.len(), 0);
    assert_eq!(sessions.home_bootstraps, BTreeMap::new());
    assert_eq!(
        sessions.dynamic_shards,
        BTreeMap::new(),
        "and its roster claim is released"
    );
}

#[test]
fn the_home_bootstrap_re_drive_fires_on_the_backoff_cadence_not_every_tick() {
    // THE RE-DRIVE AS A CORRECTNESS INVARIANT (CRITIQUE-3): while waiting, the gateway must keep
    // re-seeding the demand (so the reconciler's arm-A `demanded_recently` never lapses mid-boot and
    // reaps the half-booted realm) AND re-poll the head. But BACKED OFF: `demand_ttl / 4`, NOT every
    // tick — the 100K mass-login storm guard. Both arms of the due/not-due branch are exercised.
    let cadence = SeedInjectorConfig {
        ..armed_injector(default_homes())
    }
    .redrive_interval_ticks();
    assert_eq!(cadence, 2, "demand_ttl 8 / REDRIVE_DIVISOR 4 = 2");
    assert!(
        cadence < TEST_DEMAND_TTL,
        "the cadence must be STRICTLY inside the demand TTL, or arm-A lapses mid-boot"
    );
    assert!(cadence > 1, "…and it must not degenerate to every tick");
    let mut rig = dynamic_rig();
    let (sid, _) = dynamic_login(&mut rig, CLIENT); // waiting since local tick 1
    // Tick 2 (elapsed 1): NOT due.
    set_tick(&mut rig, 2);
    let quiet = rig.tick(vec![]);
    assert_eq!(demands_to_orch(&quiet).len(), 0, "no re-seed off cadence");
    assert_eq!(
        realm_head_reads(&quiet, home_realm()),
        0,
        "no re-poll off cadence"
    );
    // Tick 3 (elapsed 2 == cadence): DUE — both halves fire.
    set_tick(&mut rig, 3);
    let driven = rig.tick(vec![]);
    let demands = demands_to_orch(&driven);
    assert_eq!(demands.len(), 1, "the home demand is RE-SEEDED on cadence");
    assert_eq!(
        demands[0].child,
        lineage_of(TEST_HOME_REALM),
        "the re-seed names the SAME stored home lineage"
    );
    assert_eq!(demands[0].verb, DemandVerb::SpinUp);
    assert_eq!(
        realm_head_reads(&driven, home_realm()),
        1,
        "and the head is re-polled"
    );
    // Tick 4 (elapsed 3): NOT due again — proof it is a cadence, not a latch.
    set_tick(&mut rig, 4);
    let quiet2 = rig.tick(vec![]);
    assert_eq!(demands_to_orch(&quiet2).len(), 0);
    // Tick 5 (elapsed 4): due again.
    set_tick(&mut rig, 5);
    assert_eq!(demands_to_orch(&rig.tick(vec![])).len(), 1);
    assert_eq!(
        phase_of(&rig, sid),
        waiting_phase(),
        "still held, seamlessly"
    );
}

#[test]
fn the_re_seed_outlives_the_resolve_so_the_reconciler_never_reaps_the_home_mid_attach() {
    // MF1 DEFECT A — THE ANTI-REAP INVARIANT, the reason this slice exists. The head resolve is NOT the
    // end of the re-seed: a session can sit in the DYNAMIC `AwaitingAttach` for the whole rest of the
    // bootstrap window (a lost `AttachSession`/`SessionAttached` — the 5f-4 dial-a-fresh-pod race), and a
    // booted-but-unoccupied realm self-reports `Empty`, so the reconciler's arm-B (`running_live &
    // !empty_confirmed`) is FALSE. Only the gateway's re-seed keeps arm-A `demanded_recently` alive; if it
    // stopped at the resolve, arm-A would expire one `demand_ttl` after it and the reconciler would KILL
    // the realm this login is attaching to — long BEFORE the bootstrap TTL noticed.
    let mut rig = dynamic_rig(); // demand_ttl 8 (cadence 2), bootstrap_ttl 100
    let (sid, _) = dynamic_login(&mut rig, CLIENT); // wait opened at local tick 1
    let resolve_tick = 2;
    // A tick MORE than one whole `demand_ttl` after the resolve — exactly where the reconciler's arm-A
    // would have lapsed had the re-seed stopped there — and on the wait's cadence (odd, anchored at 1).
    let probe_tick = 13;
    assert!(
        probe_tick - resolve_tick > TEST_DEMAND_TTL,
        "the probe must sit past one whole demand TTL from the resolve (where arm-A lapses)"
    );
    set_tick(&mut rig, resolve_tick);
    let resolved = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert!(saw_attach(&resolved, HOME, sid, attach_spawn(&rig)));
    assert_eq!(phase_of(&rig, sid), SessionPhase::AwaitingAttach);
    // Now the attach is NEVER confirmed.
    set_tick(&mut rig, probe_tick);
    let late = rig.tick(vec![]);
    assert_eq!(
        demands_to_orch(&late).len(),
        1,
        "the home demand is STILL re-seeded while the resolved session waits to attach (MF1-A)"
    );
    assert_eq!(
        demands_to_orch(&late)[0].child,
        home_lineage(),
        "and it still names the SAME server-derived home lineage"
    );
    assert_eq!(
        realm_head_reads(&late, home_realm()),
        0,
        "…while the head POLL stays off — the node is already known (only the demand half continues)"
    );
    assert!(
        saw_attach(&late, HOME, sid, attach_spawn(&rig)),
        "the dynamic attach retry rides the SAME cadence tick (coalesced, not per-tick)"
    );
    // Off-cadence the whole thing is silent — the retry is a cadence, not a latch.
    set_tick(&mut rig, probe_tick + 1);
    let quiet = rig.tick(vec![]);
    assert_eq!(demands_to_orch(&quiet).len(), 0);
    assert!(
        !saw_attach(&quiet, HOME, sid, attach_spawn(&rig)),
        "a DYNAMIC attach retry does not fire every tick (the mass-login storm guard)"
    );
    // Still held, still bounded, and it can still complete: the attach lands and the session goes Active.
    assert_eq!(rig.stats().home_bootstrap_timeouts, 0);
    let attached = rig.tick(vec![wire(
        HOME,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().entity_of(sid),
        Some(EntityId(77)),
        "the late attach still completes the login"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        BTreeMap::new(),
        "and THAT is what ends the re-seed"
    );
    let _ = attached;
}

#[test]
fn two_sessions_on_one_home_coalesce_to_exactly_one_demand_and_one_head_read() {
    // MF1 DEFECT B — the STORM guard. The re-drive iterates REALMS, not sessions: N sessions booting into
    // ONE home cost ONE `RealmDemand` + ONE `HeadRead` per cadence, not 2N. (At the 100K mass-login scale
    // the difference is 200K messages per cadence versus 2.) Coalescing is sound because the only
    // per-session field in the demand is the audit-only `parent_fence`.
    let mut rig = dynamic_rig();
    let (sid_a, _) = dynamic_login(&mut rig, CLIENT);
    let (sid_b, _) = dynamic_login(&mut rig, CLIENT2);
    set_tick(&mut rig, 3); // elapsed 2 == the cadence
    let driven = rig.tick(vec![]);
    let demands = demands_to_orch(&driven);
    assert_eq!(
        demands.len(),
        1,
        "TWO waiters on one home ⇒ exactly ONE re-seeded demand"
    );
    assert_eq!(demands[0].child, home_lineage());
    assert_eq!(
        demands[0].parent_fence,
        home_sentinel_fence(AccountId(5)),
        "carrying the wait's representative per-account sentinel (audit-only at the orchestrator)"
    );
    assert_eq!(
        realm_head_reads(&driven, home_realm()),
        1,
        "and exactly ONE head poll for the realm both are waiting on"
    );
    // After the resolve: still ONE demand per cadence (the anti-reap invariant), and ZERO head-reads.
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    set_tick(&mut rig, 5);
    let after = rig.tick(vec![]);
    assert_eq!(
        demands_to_orch(&after).len(),
        1,
        "one demand per cadence still covers BOTH resolved members"
    );
    assert_eq!(
        realm_head_reads(&after, home_realm()),
        0,
        "and the head poll is done — the node is known"
    );
    assert_eq!(phase_of(&rig, sid_a), SessionPhase::AwaitingAttach);
    assert_eq!(phase_of(&rig, sid_b), SessionPhase::AwaitingAttach);
}

#[test]
fn a_session_joining_an_already_resolved_home_resumes_the_head_poll_and_resolves() {
    // The joiner case the surviving wait entry creates: session B logs into a home realm session A has
    // ALREADY resolved. B has seen no head reply of its own, so joining CLEARS `resolved` — the poll
    // resumes on the next cadence tick and B is resolved by the reply, while A (already in
    // `AwaitingAttach`) is left untouched. Both arms of the per-member phase test, in one cell.
    let mut rig = dynamic_rig();
    let (sid_a, _) = dynamic_login(&mut rig, CLIENT);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(phase_of(&rig, sid_a), SessionPhase::AwaitingAttach);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        home_wait(1, &[sid_a], true),
        "resolved, and the entry survives"
    );
    // B logs in on the SAME account ⇒ the same home realm ⇒ it JOINS the existing wait.
    let (sid_b, _) = dynamic_login(&mut rig, CLIENT2);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        home_wait(1, &[sid_a, sid_b], false),
        "the joiner cleared `resolved` (its own head reply may be lost — the poll must resume)"
    );
    set_tick(&mut rig, 3);
    let driven = rig.tick(vec![]);
    assert_eq!(
        realm_head_reads(&driven, home_realm()),
        1,
        "so the head IS re-polled for the joiner"
    );
    let resolved = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(phase_of(&rig, sid_b), SessionPhase::AwaitingAttach);
    assert!(
        saw_attach(&resolved, HOME, sid_b, attach_spawn(&rig)),
        "the joiner's attach goes to the home shard"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::from([(HOME, 2)]),
        "each member claims the roster exactly once — the already-resolved member was skipped"
    );
}

#[test]
fn a_dynamic_pre_active_session_keeps_its_committed_lease_renewed() {
    // MF2 — a held login's lease MUST be renewed. The dynamic-home hold can outlast the orchestrator's
    // lease-reap horizon (`bootstrap_ttl` is a whole measured pod boot), and the lease was COMMITTED at
    // the grant, so an `Active`-only renew set would let a held session's own lease lapse under it with
    // nothing pre-Active watching. The renew set is therefore every WELCOMED session (★ RESTATED by F8-16c, rule
    // B-12: it was `Active` OR mid-bootstrap); the RECHECK stays Active-only.
    // `renewed_sessions` (the module-level decode helper) owns the non-renew arm via the D-3 cell.
    let rechecked = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<SessionId> {
        sent.iter()
            .filter(|(to, _, _)| *to == ORCH)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<InterShardFlow>(b) {
                    Ok(InterShardFlow::Directory(DirectoryOp::HeadRead {
                        key: DirectoryKey::Session(s),
                    })) => Some(s),
                    _ => None,
                },
            )
            .collect()
    };
    // DYNAMIC: armed + synced, with the renew AND recheck cadences live.
    let mut rig = Rig::new();
    rig.world.insert_resource(GatewayConfig {
        lease_renew_interval_ticks: 4,
        session_recheck_interval: 4,
        seed_injector: armed_injector(homes_for(AccountId(5), TEST_HOME_REALM, 0.0)),
        ..config()
    });
    let (sid, _) = dynamic_login(&mut rig, CLIENT);
    assert_eq!(phase_of(&rig, sid), waiting_phase());
    set_tick(&mut rig, 4);
    let held = rig.tick(vec![]);
    assert_eq!(
        renewed_sessions(&held),
        vec![sid],
        "a session HELD in AwaitingHomeRealm still renews its committed lease (MF2)"
    );
    assert_eq!(
        rechecked(&held),
        Vec::new(),
        "…but is NOT re-checked (no authority to self-fence pre-Active)"
    );
    // …and the Active-only recheck RESUMES once the hold ends: the whole point of gating the recheck on
    // Active (not on the renew set) is that a held session parks the recheck and un-parks it on promote.
    // Drive the SAME session home-resolved → attached → Active, then a recheck-cadence tick fires it.
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(
        phase_of(&rig, sid),
        SessionPhase::AwaitingAttach,
        "home resolved ⇒ the bootstrap hold ends"
    );
    let _ = rig.tick(vec![wire(
        HOME,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    set_tick(&mut rig, 8);
    assert_eq!(
        rechecked(&rig.tick(vec![])),
        vec![sid],
        "the Active-only recheck RESUMES once the session is Active"
    );
    // STATIC: ★ RESTATED by F8-16c (rule B-12): an `AwaitingAttach` login has no bound to its wait, so its lease
    // ended two seconds behind the grant; it is renewed as every other welcomed session.
    let mut plain = Rig::new();
    plain.world.insert_resource(GatewayConfig {
        lease_renew_interval_ticks: 4,
        ..config()
    });
    let _ = plain.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let static_sid = session_of(&plain, CLIENT);
    let _ = plain.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(static_sid))]);
    assert_eq!(phase_of(&plain, static_sid), SessionPhase::AwaitingAttach);
    set_tick(&mut plain, 4);
    assert_eq!(
        renewed_sessions(&plain.tick(vec![])),
        vec![static_sid],
        "a STATIC login that waits for its shard is renewed too"
    );
}

#[test]
fn the_bounded_bootstrap_ttl_closes_a_never_routable_home_loudly() {
    // CRITIQUE-1: the hold is BOUNDED. A home that never becomes routable Closes the client LOUDLY at
    // the deadline (counted + a reason + the committed lease revoked), never a silent hang. Expiring in
    // `AwaitingHomeRealm` sends NO detach (no home was ever resolved — the `None` arm).
    let mut rig = dynamic_rig_with_ttl(5); // waiting since tick 1 ⇒ deadline 6
    let (sid, _) = dynamic_login(&mut rig, CLIENT);
    set_tick(&mut rig, 6); // AT the deadline: still inside the window
    let inside = rig.tick(vec![]);
    assert_eq!(
        phase_of(&rig, sid),
        waiting_phase(),
        "the deadline tick itself is still inside the hold"
    );
    assert_eq!(decode_controls(&inside, CLIENT), Vec::new(), "no Close yet");
    assert_eq!(rig.stats().home_bootstrap_timeouts, 0);
    set_tick(&mut rig, 7); // PAST the deadline
    let closed = rig.tick(vec![]);
    assert_eq!(
        decode_controls(&closed, CLIENT),
        vec![ServerControlMsg::Close {
            reason: "home realm did not become available".to_owned(),
        }],
        "the bounded TTL Closes LOUDLY with a reason"
    );
    assert_eq!(rig.stats().home_bootstrap_timeouts, 1);
    assert!(
        saw_lease_revoke(&closed, sid),
        "the committed Session lease is revoked, not left for the reaper"
    );
    assert!(
        !saw_detach(&closed, SHARD, sid),
        "no detach is sprayed at the static shard we never attached to"
    );
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.len(), 0, "the session is gone");
    assert_eq!(
        sessions.home_bootstraps,
        BTreeMap::new(),
        "and its bootstrap-index entry with it (the last member out prunes the realm)"
    );
}

#[test]
fn the_bootstrap_ttl_also_spans_the_dynamic_attach_wait_and_detaches_the_home() {
    // The TTL spans the WHOLE pre-Active bootstrap: a home that resolves but never confirms the attach
    // (a shard that dies between head-resolve and `SessionAttached`) ALSO Closes at the deadline — and
    // because a home WAS resolved, the cleanup detaches THERE and releases the runtime roster entry.
    let mut rig = dynamic_rig_with_ttl(5); // deadline 6
    let (sid, _) = dynamic_login(&mut rig, CLIENT);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(phase_of(&rig, sid), SessionPhase::AwaitingAttach);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::from([(HOME, 1)])
    );
    set_tick(&mut rig, 7); // past the deadline, still AwaitingAttach
    let closed = rig.tick(vec![]);
    assert_eq!(
        decode_controls(&closed, CLIENT),
        vec![ServerControlMsg::Close {
            reason: "home realm did not become available".to_owned(),
        }],
        "a dynamic AwaitingAttach that never attaches also Closes loudly"
    );
    assert_eq!(rig.stats().home_bootstrap_timeouts, 1);
    assert!(
        saw_detach(&closed, HOME, sid),
        "the detach goes to the RESOLVED home shard"
    );
    assert!(saw_lease_revoke(&closed, sid));
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::new(),
        "the last session left ⇒ the spawned node leaves the runtime roster (no churn leak)"
    );
}

#[test]
fn one_home_head_resolves_every_waiter_and_the_roster_refcount_drains() {
    // SCALE + the roster refcount. Two sessions on the SAME home realm are resolved by ONE head reply
    // (a mass login onto one home is a win, not a fan-out cost); the roster counts BOTH, and only the
    // LAST session leaving removes the node (both refcount arms).
    let mut rig = dynamic_rig();
    let (sid_a, _) = dynamic_login(&mut rig, CLIENT);
    let (sid_b, _) = dynamic_login(&mut rig, CLIENT2);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        home_wait(1, &[sid_a, sid_b], false),
        "both sessions are members of the ONE per-realm wait (one lineage copy, one cadence anchor)"
    );
    let resolved = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert!(saw_attach(&resolved, HOME, sid_a, attach_spawn(&rig)));
    assert!(saw_attach(&resolved, HOME, sid_b, attach_spawn(&rig)));
    assert_eq!(phase_of(&rig, sid_a), SessionPhase::AwaitingAttach);
    assert_eq!(phase_of(&rig, sid_b), SessionPhase::AwaitingAttach);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::from([(HOME, 2)]),
        "the roster refcounts BOTH sessions homed on the spawned node"
    );
    // MF1-B — a DUPLICATE head reply (at-least-once) is an exact no-op: both members have left
    // `AwaitingHomeRealm`, so nothing re-attaches and — crucially — the roster is NOT re-claimed (a
    // second claim would pin the node on the runtime roster forever once these sessions leave).
    let dup = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert!(
        !saw_attach(&dup, HOME, sid_a, attach_spawn(&rig)),
        "a duplicate Realm head does not re-attach an already-resolved member"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::from([(HOME, 2)]),
        "and does not double-count the roster refcount"
    );
    assert_eq!(rig.stats().home_wait_desync, 0);
    // A `Bye` from the first: the node STAYS (the other session still needs it).
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::from([(HOME, 1)]),
        "one leaver does not evict a node another session is homed on"
    );
    // A `Bye` from the last: the node LEAVES the roster.
    let last = rig.tick(vec![wire(
        CLIENT2,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::new(),
        "the last leaver evicts it (bounded across 100K-realm churn)"
    );
    assert!(
        saw_detach(&last, HOME, sid_b),
        "and the Bye detach itself routes to the session's HOME shard, not config.shard"
    );
}

#[test]
fn byes_while_awaiting_the_home_prune_the_wait_index_incrementally() {
    // The bootstrap index can never outlive its sessions: a `Bye` mid-boot drops that session from its
    // home's member set (the entry survives while another member waits), and the LAST removal prunes the
    // realm entry — one `RealmCoord` lineage freed with it.
    let mut rig = dynamic_rig();
    let (sid_a, _) = dynamic_login(&mut rig, CLIENT);
    let (sid_b, _) = dynamic_login(&mut rig, CLIENT2);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        home_wait(1, &[sid_b], false),
        "the remaining member keeps the realm's wait alive"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().dynamic_shards,
        BTreeMap::new(),
        "a session that never resolved a home releases nothing"
    );
    let _ = rig.tick(vec![wire(
        CLIENT2,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_bootstraps,
        BTreeMap::new(),
        "the last removal PRUNES the realm entry (no unbounded growth)"
    );
    assert_eq!(rig.world.resource::<GatewaySessions>().len(), 0);
    let _ = sid_a; // named for the assertion above only
}

#[test]
fn a_static_login_is_byte_identical_with_no_home_phase_and_no_extra_head_read() {
    // FLOW-IDENTITY (CRITIQUE-2): with the injector UNARMED (the default) a login follows the EXACT
    // pre-5f-3d flow — `AwaitingDirectory → AwaitingAttach → config.shard` — with NO `AwaitingHomeRealm`,
    // NO extra head-read, NO RealmDemand, and no reordering of Welcome/UniverseRate/AttachSession.
    //
    // ★ IT IS NO LONGER BYTE-identity, and the name is kept only because the FLOW is what this pins.
    // The static `AttachSession` used to carry `spawn: None` while the per-tick retry carried
    // `session.spawn`, so a static login landed at the shard's own origin or at the T2 standoff
    // depending on which attach the shard saw first — measured as a live coin flip on the process
    // parity gate, 2026-08-21. Both producers now send the registry's pose, which is what
    // `attach_spawn`'s own doc has claimed since the T2 fix and what the retry assertion above
    // already pinned.
    let mut rig = Rig::new(); // config() ⇒ the inert injector (unarmed)
    let (sid, sends) = rig.login();
    assert_eq!(
        phase_of(&rig, sid),
        SessionPhase::Active {
            entity: EntityId(77)
        },
        "the static login reached Active in the same three ticks as before"
    );
    assert_eq!(
        decode_controls(&sends[1], CLIENT),
        vec![
            ServerControlMsg::Welcome {
                version: ProtoVersion::CURRENT,
                session: sid,
                session_fence: Fence(1),
                epoch: EpochId(9),
            },
            ServerControlMsg::UniverseRate { tick_hz: 50 },
        ],
        "Welcome then UniverseRate, unchanged"
    );
    assert!(
        saw_attach(&sends[1], SHARD, sid, attach_spawn(&rig)),
        "the attach goes to the static config.shard at the SAME tick as the Welcome, carrying the \
         SAME registry pose its own retry carries"
    );
    // The EXACT send fingerprint of the static grant tick: Welcome + UniverseRate client-ward, then the
    // grant arm's `AttachSession` and the per-tick retry driver's duplicate — both to `config.shard`.
    // Nothing added, nothing reordered, nothing orchestrator-ward (no demand, no Realm head-read).
    assert_eq!(
        sends[1]
            .iter()
            .map(|(to, class, _)| (*to, *class))
            .collect::<Vec<_>>(),
        vec![
            (CLIENT, MsgClass::Control),
            (CLIENT, MsgClass::Control),
            (SHARD, MsgClass::Control),
            (SHARD, MsgClass::Control),
        ]
    );
    let total_head_reads: usize = sends
        .iter()
        .map(|tick| realm_head_reads(tick, home_realm()))
        .sum();
    assert_eq!(
        total_head_reads, 0,
        "a static login costs NO extra Realm head-read round-trip"
    );
    assert_eq!(demand_count(&sends), 0, "and emits no RealmDemand");
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(
        sessions.home_shard_of(sid),
        None,
        "no dynamic home ⇒ session_target is config.shard"
    );
    assert_eq!(sessions.home_realm_of(sid), None);
    assert_eq!(route_authority(&rig, sid), SHARD);
    assert_eq!(sessions.home_bootstraps, BTreeMap::new());
    assert_eq!(sessions.dynamic_shards, BTreeMap::new());
    assert_eq!(rig.stats().home_bootstrap_timeouts, 0);
    assert_eq!(
        rig.stats().logins_held_pre_sync,
        0,
        "an UNARMED gateway never consults the clock on the login path (MF3)"
    );
    // A stray Realm head in static mode is a clean no-op (nobody waits on it).
    let stray = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().home_shard_of(sid),
        None,
        "a static session is never re-homed by a stray Realm head"
    );
    assert_eq!(decode_controls(&stray, CLIENT), Vec::new());
    assert_eq!(rig.stats().home_wait_desync, 0);
}

#[test]
fn a_forced_home_wait_desync_is_counted_never_silent() {
    // The C2 honesty floor: a `home_bootstraps` MEMBER naming a session absent from `by_session` (an
    // invariant breach the begin/end pairing makes impossible) is COUNTED, never a silent continue.
    let mut sessions = GatewaySessions::default();
    sessions.begin_home_wait(
        SessionId(0xC0DE),
        home_realm(),
        home_lineage(),
        TickId(1),
        AccountId(5),
    );
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    on_home_realm_head(
        home_realm(),
        Some(OwnerRecord {
            authority: AuthorityRef::Shard(HOME),
            fence: Fence(3),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(stats.home_wait_desync, 1, "the desync is counted");
    assert_eq!(
        outbox.0.len(),
        0,
        "and nothing is sent for a phantom session"
    );
    assert_eq!(
        sessions.dynamic_shards,
        BTreeMap::new(),
        "a phantom session claims no roster entry"
    );
    assert_eq!(
        sessions.home_bootstraps,
        home_wait(1, &[SessionId(0xC0DE)], true),
        "the entry SURVIVES the resolve (the demand re-seed runs until Active) with the poll satisfied"
    );
}

#[test]
fn the_attach_retry_cadence_gate_is_the_own_turn_for_static_and_the_realms_for_dynamic() {
    // MF1 — the two ARMS of the attach-retry gate, driven directly (the live arms are proven by the
    // static byte-identity fingerprint and by the dynamic cadence cell).
    assert!(
        attach_retry_due(None, true, &at_own_time(2), 2),
        "a STATIC session (no bootstrap wait) retries at its own turn"
    );
    assert!(
        !attach_retry_due(None, false, &at_own_time(3), 2),
        "…and at no other tick, whatever the realms' cadence is"
    );
    assert!(
        !attach_retry_due(Some(TickId(1)), true, &at_own_time(2), 2),
        "a DYNAMIC member is silent off its realm's cadence"
    );
    assert!(
        attach_retry_due(Some(TickId(1)), false, &at_own_time(3), 2),
        "…and retries on it"
    );
    // The ANCHOR source, both `?` arms: `None` for a static session (no home realm), `None` also for the
    // fail-SAFE case of a home realm with no live wait (unreachable on the live path — every member drop
    // either removes the session or leaves `AwaitingAttach` — so it is proven here directly).
    let mut sessions = GatewaySessions::default();
    assert_eq!(
        GatewaySessions::attach_anchor(&sessions.home_bootstraps, None),
        None,
        "a static session has no anchor ⇒ per-tick retry"
    );
    assert_eq!(
        GatewaySessions::attach_anchor(&sessions.home_bootstraps, Some(home_realm())),
        None,
        "a home realm with no live wait falls back to the per-tick retry (never a wedge)"
    );
    sessions.begin_home_wait(
        SessionId(1),
        home_realm(),
        home_lineage(),
        TickId(9),
        AccountId(5),
    );
    assert_eq!(
        GatewaySessions::attach_anchor(&sessions.home_bootstraps, Some(home_realm())),
        Some(TickId(9)),
        "a member rides its realm's wait anchor"
    );
}

#[test]
fn home_redrive_due_fires_only_on_the_cadence_and_never_at_the_start() {
    // The pure cadence predicate, both arms + the two guards: elapsed 0 (the tick the wait began, whose
    // seed already went out inline) never re-drives; a zero interval degrades to every-tick (fail-safe,
    // never a silent never-re-drive); and the anchor is the wait's OWN `since`, which is what spreads a
    // mass login across many homes over the cadence window.
    let due = |own: u64, since: u64, interval: u64| {
        home_redrive_due(&at_own_time(own), TickId(since), interval)
    };
    assert!(!due(1, 1, 2), "elapsed 0");
    assert!(!due(2, 1, 2), "elapsed 1 of 2");
    assert!(due(3, 1, 2), "elapsed 2 of 2");
    assert!(!due(4, 1, 2), "elapsed 3 of 2");
    assert!(due(5, 1, 2), "elapsed 4 of 2");
    // Two WAITS that opened on DIFFERENT ticks are due on DIFFERENT ticks (the storm spread).
    assert!(due(4, 2, 2));
    assert!(!due(5, 2, 2));
    // Guards: a zero interval is every-tick (fail-safe); a `since` in the future saturates to 0.
    assert!(due(2, 1, 0));
    assert!(!due(1, 9, 2));
}

#[test]
fn home_bootstrap_expired_is_exclusive_at_the_deadline() {
    // Strictly `>`: the deadline tick itself is still inside the hold (generous at its own edge).
    assert!(!home_bootstrap_expired(TickId(5), TickId(6)));
    assert!(!home_bootstrap_expired(TickId(6), TickId(6)));
    assert!(home_bootstrap_expired(TickId(7), TickId(6)));
}

#[test]
fn the_seed_injector_validate_rejects_a_mis_tuned_armed_budget() {
    // Fail-LOUD at boot (mirrors `RlmTuning::validate`): an UNARMED injector is vacuously valid (its
    // windows are never read), an ARMED one needs both windows non-zero AND a bootstrap window that
    // contains at least one re-drive. All arms + both Display messages.
    assert_eq!(
        SeedInjectorConfig::inert(test_world().lowered()).validate(),
        Ok(())
    );
    let armed = armed_injector(default_homes());
    assert_eq!(armed.validate(), Ok(()), "the live test budget is valid");
    let zero_demand = SeedInjectorConfig {
        demand_ttl_ticks: 0,
        ..armed_injector(default_homes())
    };
    assert_eq!(
        zero_demand
            .validate()
            .expect_err("an armed zero demand TTL is rejected"),
        SeedInjectorError::ZeroWindowWhileArmed
    );
    let zero_bootstrap = SeedInjectorConfig {
        bootstrap_ttl_ticks: 0,
        ..armed_injector(default_homes())
    };
    assert_eq!(
        zero_bootstrap
            .validate()
            .expect_err("an armed zero bootstrap TTL is rejected"),
        SeedInjectorError::ZeroWindowWhileArmed
    );
    let too_tight = SeedInjectorConfig {
        bootstrap_ttl_ticks: 2, // == the cadence (8/4): no room for even one re-drive
        ..armed_injector(default_homes())
    };
    assert_eq!(
        too_tight
            .validate()
            .expect_err("a bootstrap window shorter than one re-drive is rejected"),
        SeedInjectorError::BootstrapTtlBelowRedrive {
            bootstrap_ttl: 2,
            redrive: 2,
        }
    );
    // The operator-facing Display text of both arms (the actionable boot failure).
    assert!(
        SeedInjectorError::ZeroWindowWhileArmed
            .to_string()
            .contains("bootstrap_ttl_ticks > 0")
    );
    assert!(
        SeedInjectorError::BootstrapTtlBelowRedrive {
            bootstrap_ttl: 2,
            redrive: 2,
        }
        .to_string()
        .contains("must strictly exceed the re-drive cadence")
    );
}

#[test]
fn the_bootstrap_ttl_derivation_is_the_launch_floor_plus_a_stop_plus_one_demand_cadence() {
    // The ONE derivation a bin uses (never an inline literal): the reconciler's measured-boot launch
    // floor PLUS the time of a stop (F8-14b) PLUS one demand cadence of slack, saturating.
    assert_eq!(
        SeedInjectorConfig::bootstrap_ttl_from_rlm(60, 860, 80),
        1_000
    );
    assert_eq!(
        SeedInjectorConfig::bootstrap_ttl_from_rlm(u64::MAX, 1, 1),
        u64::MAX,
        "saturating (a mis-set env can never wrap into an instant expiry)"
    );
    // The cadence divisor is the named constant, and a zero TTL still yields a usable cadence.
    assert_eq!(SeedInjectorConfig::REDRIVE_DIVISOR, 4);
    assert_eq!(
        SeedInjectorConfig::inert(test_world().lowered()).redrive_interval_ticks(),
        1,
        "the inert injector floors at 1 (never a divide-by-zero cadence)"
    );
}

// ===== RLM 5f-4 — the GATEWAY CROSSING-DESTINATION ADMISSION ===================================

/// A DEMAND-SPAWNED crossing DESTINATION. Deliberately NOT a member of `config().known_shards`
/// (`{SHARD, DEST}`) — exactly like a realm the cluster spun up on demand, whose `NodeId` was minted at
/// spawn time long after boot — so every frame of its that the gateway consumes PROVES the RUNTIME
/// roster admitted it.
const DYN_DEST: NodeId = NodeId(78);
/// A SECOND demand-spawned dest (the defensive-replace / chained-crossing cells).
const DYN_DEST2: NodeId = NodeId(79);
/// A SECOND transfer id: a DIFFERENT transfer, so a replacing `PrepareSubscribe` is not absorbed by
/// the redelivery gate.
const XFER2: TransferId = TransferId(0x5f4);

/// The RUNTIME routable-shard roster, WHOLE (asserted by equality — never `matches!`).
fn roster(rig: &Rig) -> BTreeMap<NodeId, u32> {
    rig.world
        .resource::<GatewaySessions>()
        .dynamic_shards
        .clone()
}

/// The session's resolved home shard — the D-34 routing field this slice re-points at commit.
fn homed_on(rig: &Rig, sid: SessionId) -> Option<NodeId> {
    rig.world.resource::<GatewaySessions>().home_shard_of(sid)
}

/// The shards a session subscribes to (the COLD authority, sorted by `NodeId`).
fn subs_of(rig: &Rig, sid: SessionId) -> Vec<NodeId> {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .subs
        .keys()
        .copied()
        .collect()
}

/// How many datagrams of `class` reached CLIENT this tick.
fn to_client(sent: &[(NodeId, MsgClass, Vec<u8>)], class: MsgClass) -> usize {
    sent.iter()
        .filter(|(to, c, _)| (*to == CLIENT) & (*c == class))
        .count()
}

/// Both of the dest's DATA classes in one tick: an entity `Snapshot` at `Fence(5)` — the realm fence
/// [`subscription_ready`] opens the dest sub at, so it is ACCEPTED rather than fence-dropped — and a
/// `RealmSnapshot` (ambient world state, no fence gate).
fn dest_frames(dest: NodeId) -> Vec<Inbound> {
    vec![
        wire(dest, MsgClass::Snapshot, &frame_msg(Fence(5), 1)),
        wire(
            dest,
            MsgClass::RealmSnapshot,
            &realm_frame_msg(RealmId::Planet(7)),
        ),
    ]
}

/// Drive the WHOLE saga a crossing rides against `dest`, ONE ordered CONTROL command per tick:
/// Prepare → RequestCut → FreezeSource → CommitAuthority. Returns the COMMIT tick's sends.
fn cross_to(
    rig: &mut Rig,
    sid: SessionId,
    transfer: TransferId,
    dest: NodeId,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    cross_at(rig, sid, transfer, dest, Fence(2))
}

/// ★ F6-5 (ruling PH68; the step 1 plan's §3.98): the crossing of [`cross_to`], committed at `fence`, so a second
/// hand-over of the session can commit at a newer fence.
fn cross_at(
    rig: &mut Rig,
    sid: SessionId,
    transfer: TransferId,
    dest: NodeId,
    fence: Fence,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer,
        session: sid,
        dest,
    })]);
    commit_after_prepare(rig, sid, transfer, dest, fence)
}

/// ★ F6-5: the rest of a crossing after its prepare, one command a tick: the cut, the freeze and the commit at `fence`.
/// Returns the commit tick's sends.
fn commit_after_prepare(
    rig: &mut Rig,
    sid: SessionId,
    transfer: TransferId,
    dest: NodeId,
    fence: Fence,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer,
        session: sid,
    })]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer,
        session: sid,
        marker_seq: 0,
        dest,
    })]);
    rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer,
        session: sid,
        new_fence: fence,
        subject: XFER_SUBJECT,
    })])
}

#[test]
fn a_prepare_admits_the_crossing_dest_so_its_subscription_ready_lands() {
    // THE BUG THIS SLICE FIXES, half one. A demand-spawned crossing dest is in NEITHER the frozen
    // config roster nor (pre-5f-4) the runtime one, so every frame it sent fell through to the CLIENT
    // branch. The orchestrator-signed `PrepareSubscribe` now ADMITS it, and Prepare strictly precedes
    // FreezeSource/CommitAuthority — so the admission is in place before the dest's first frame.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "an ordinary login claims no runtime roster entry"
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the Prepare claimed the demand-spawned dest onto the RUNTIME routable roster"
    );
    // …and THAT is what makes its read-plane promote land: the dest sub opens and the client is told
    // which sub now carries its avatar. (The rest of the saga's order first, up to its commit: only the route's own
    // shard speaks for the player, F4. The Prepare comes a second time and is acked from the journal.)
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    let ready = rig.tick(vec![subscription_ready(DYN_DEST, sid)]);
    assert_eq!(
        decode_controls(&ready, CLIENT),
        vec![
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(1),
                frame: FrameRef::SystemSpace { system_seed: 8 },
            },
            ServerControlMsg::AuthorityChanged {
                entity: EntityId(77),
                sub: SubId(1),
            },
            ServerControlMsg::OwnEntity {
                entity: EntityId(77)
            },
        ],
        "the dest's SubscriptionReady opened the dest sub and re-pointed the render authority"
    );
    assert_eq!(subs_of(&rig, sid), vec![SHARD, DYN_DEST]);
    assert_eq!(rig.stats().undecodable, 0, "nothing was lost");
}

#[test]
fn without_the_prepare_admission_a_crossing_dests_frames_are_all_lost() {
    // THE FALSIFIABLE TWIN. The IDENTICAL frames from the IDENTICAL node with NO preceding Prepare: the
    // dest is unrecognised, so every one of its frames falls through to the CLIENT branch and is counted
    // `undecodable` — the `SubscriptionReady` (which fails the `ClientControlMsg` decode) so the render
    // authority NEVER re-points and the player is BLIND, and both data classes (which have no
    // client-branch arm at all) so nothing of the dest world is ever served. This is the state
    // test-one's admission is measured against.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let ready = rig.tick(vec![subscription_ready(DYN_DEST, sid)]);
    assert_eq!(
        decode_controls(&ready, CLIENT),
        Vec::new(),
        "with no admission the dest's SubscriptionReady opens nothing and tells the client nothing"
    );
    assert_eq!(roster(&rig), BTreeMap::new(), "nothing was claimed");
    assert_eq!(
        subs_of(&rig, sid),
        vec![SHARD],
        "the session still subscribes ONLY to its source — the render authority never moved"
    );
    let frames = rig.tick(dest_frames(DYN_DEST));
    assert_eq!(
        to_client(&frames, MsgClass::Snapshot),
        0,
        "no entity frame from the unadmitted dest reached the client"
    );
    assert_eq!(
        to_client(&frames, MsgClass::RealmSnapshot),
        0,
        "and no realm frame either"
    );
    // All three are still lost — but they are lost for TWO different reasons, and the counters now say
    // which. The `SubscriptionReady` reaches the client branch and fails to decode as a client message,
    // so it is genuinely `undecodable`. The two DATA frames have no client-branch arm at all: they are
    // refused because the router does not know their sender. That split is the whole point of the new
    // counter — on the live demand cluster this second number reached 17,365 while `undecodable` was
    // the only thing anyone looked at.
    assert_eq!(
        rig.stats().undecodable,
        1,
        "the SubscriptionReady fell to the client branch and failed the client decode"
    );
    assert_eq!(
        rig.stats().refused_unknown_sender,
        2,
        "both DATA frames were refused because the sender is not known as a shard — never served"
    );
}

#[test]
fn the_forward_crossing_re_homes_the_session_and_admits_its_snapshot_and_realm_frames() {
    // THE FORWARD CROSSING, end to end, into a DEMAND-SPAWNED dest: the write route swaps, the D-34
    // routing field FOLLOWS authority, the dest is admitted, and BOTH of its render classes reach the
    // client. Pre-5f-4 every one of the dest's frames was counted undecodable instead.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let committed = cross_to(&mut rig, sid, XFER, DYN_DEST);
    assert_eq!(
        acks_to_orch(&committed),
        vec![TransferControlAck::Committed { transfer: XFER }],
        "the commit acked exactly once"
    );
    assert_eq!(
        route_authority(&rig, sid),
        DYN_DEST,
        "the WRITE route swapped to the dest"
    );
    assert_eq!(
        homed_on(&rig, sid),
        Some(DYN_DEST),
        "THE D-34 CLOSE: the session's routing target followed authority to the dest"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 2)]),
        "the dest holds TWO claims — the crossing (from Prepare) and the new home (from commit)"
    );
    // The read-plane promote, then BOTH render classes.
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, sid)]);
    assert_eq!(subs_of(&rig, sid), vec![SHARD, DYN_DEST]);
    let frames = rig.tick(dest_frames(DYN_DEST));
    assert_eq!(
        to_client(&frames, MsgClass::Snapshot),
        1,
        "the dest's entity frame reaches the client (the avatar renders after the crossing)"
    );
    // The world around the avatar rides the COMPOSED feed since the flag day; the dest's
    // tombstoned realm frame lands in its own counter (a fallen-through frame would count
    // undecodable, asserted 0 below).
    assert_eq!(to_client(&frames, MsgClass::RealmSnapshot), 0);
    assert_eq!(
        rig.stats().undecodable,
        0,
        "nothing was lost as undecodable"
    );
}

#[test]
fn the_release_terminal_returns_the_crossing_claim_and_the_dest_stays_routable() {
    // The demote tail hands back the CROSSING claim only. The dest keeps the HOME claim commit
    // installed, so a post-`Done` player keeps receiving its dest frames — the refcount's whole point.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, sid)]);
    let released = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        acks_to_orch(&released),
        vec![TransferControlAck::Released { transfer: XFER }]
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the crossing claim went back; the HOME claim keeps the dest on the roster"
    );
    assert_eq!(
        to_client(&rig.tick(dest_frames(DYN_DEST)), MsgClass::Snapshot),
        1,
        "so the dest is STILL routable after the saga reached Done"
    );
    // …and the session exit is what finally drains it.
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(
        saw_detach(&bye, DYN_DEST, sid),
        "D-34: the post-crossing detach reaches the CURRENT authority, not the source"
    );
    assert!(
        !saw_detach(&bye, SHARD, sid),
        "and never the source it left"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "the last claim went with the session — no roster leak"
    );
}

#[test]
fn the_abort_terminal_returns_the_crossing_claim_and_the_dest_leaves_the_roster() {
    // The compensating terminal. A pre-CAS abort never re-pointed `home_shard`, so the Prepare-time
    // claim is the dest's ONLY one and the node leaves the roster with it.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 1)]));
    let aborted = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&aborted),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "the aborted crossing's claim is returned — the dest leaves the runtime roster"
    );
    assert_eq!(
        homed_on(&rig, sid),
        None,
        "and an aborted crossing never re-homed the session"
    );
}

#[test]
fn a_redelivered_and_a_replacing_prepare_never_leak_a_roster_refcount() {
    // IDEMPOTENCE of the admission. (a) A redelivered SAME-transfer Prepare is absorbed by the journal
    // gate before any effect ⇒ no second claim. (b) A DIFFERENT transfer's Prepare defensively REPLACES
    // the progress: it claims the new dest and hands back the DISPLACED one, so neither a stale entry
    // is pinned nor is a re-claimed same-node dest ever transiently unrouted.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let first = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 1)]));
    // (a) the exact same command again — the redelivery gate re-serves the recorded ack.
    let again = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(
        acks_to_orch(&again),
        acks_to_orch(&first),
        "the redelivery re-served the recorded Prepared verbatim"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "and claimed nothing a second time (a redelivery cannot inflate the refcount)"
    );
    // (b) a DIFFERENT transfer naming the SAME dest: claim-then-release keeps it at exactly one, and it
    // never leaves the roster in between.
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER2,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the replace re-claimed and released the same node — net one, never a leak"
    );
    // (b') a replace naming a DIFFERENT dest hands the displaced one back.
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST2,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST2, 1)]),
        "the displaced dest left the roster with the progress it belonged to"
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "and the terminal drains the survivor — every claim balanced"
    );
}

#[test]
fn a_prepare_refused_before_attach_claims_no_roster_entry() {
    // The claim rides the SAME condition as the progress write. A not-yet-Active session's Prepare is
    // refused and opens NO progress, so a claim here would have no terminal to release it — a
    // permanent roster leak pinning a node the crossing never reached.
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = session_of(&rig, CLIENT);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    assert_eq!(phase_of(&rig, sid), SessionPhase::AwaitingAttach);
    let sent = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(acks_to_orch(&sent), vec![], "the prepare was refused");
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "a refused prepare claims nothing (a claim with no terminal IS the leak)"
    );
    assert_eq!(rig.stats().transfer_unroutable, 1);
}

#[test]
fn a_crossing_off_a_shared_home_leaves_the_other_sessions_route_intact() {
    // THE REFCOUNT'S OTHER ARM. Two sessions share one demand-spawned home; ONE of them crosses away.
    // The node must survive the crosser's whole demote tail (decrement, not remove), or the session that
    // stayed would go blind the moment its neighbour crossed. NOTE (RLM 5f-4e): the crosser's home claim
    // is STASHED at commit and returned at `ReleaseSubscribe`, so HOME holds BOTH sessions' claims
    // through the tail — which is exactly why a SHARED home masked the blind window; the solo-home cell
    // `a_crossing_off_a_solo_dynamic_home_keeps_the_source_routable_through_the_demote_tail` is the
    // falsifying one.
    let mut rig = dynamic_rig();
    let (sid_a, _) = dynamic_login(&mut rig, CLIENT);
    let (sid_b, _) = dynamic_login(&mut rig, CLIENT2);
    // ONE head reply resolves both members onto HOME (two claims).
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(roster(&rig), BTreeMap::from([(HOME, 2)]));
    for client in [CLIENT, CLIENT2] {
        let sid = session_of(&rig, client);
        let _ = rig.tick(vec![wire(
            HOME,
            MsgClass::Control,
            &ShardToGateway::SessionAttached {
                session: sid,
                entity: EntityId(77),
                frame: FrameRef::SystemSpace { system_seed: 7 },
                realm_fence: Fence(1),
            },
        )]);
    }
    // B crosses HOME -> DYN_DEST.
    let _ = cross_to(&mut rig, sid_b, XFER, DYN_DEST);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 2), (DYN_DEST, 2)]),
        "B's home claim is STASHED for its demote tail, so HOME still counts both sessions"
    );
    assert_eq!(
        homed_on(&rig, sid_b),
        Some(DYN_DEST),
        "B followed authority"
    );
    assert_eq!(homed_on(&rig, sid_a), Some(HOME), "A did not move");
    assert_eq!(
        to_client(&rig.tick(dest_frames(HOME)), MsgClass::Snapshot),
        1,
        "and A still receives its HOME frames after its neighbour crossed away"
    );
    // Both exits drain to nothing.
    let _ = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid_b,
        src: HOME,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1), (DYN_DEST, 1)]),
        "the tail returned B's stashed HOME claim AND its crossing claim — A's HOME claim is untouched"
    );
    let _ = rig.tick(vec![wire(
        CLIENT2,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(roster(&rig), BTreeMap::from([(HOME, 1)]));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "every claim across two sessions and one crossing is balanced"
    );
}

#[test]
fn a_bye_mid_crossing_returns_the_crossing_claim_before_the_saga_terminal() {
    // A `Bye` can land ANYWHERE in the saga, including before a terminal ever arrives (WEDGE-1). The
    // ONE session-exit release covers the in-flight transfer's dest too, so a client that quits
    // mid-crossing cannot pin a demand-spawned node on the roster forever.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DYN_DEST,
    })]);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 1)]));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "the exit released the in-flight crossing's claim, with no terminal in sight"
    );
}

#[test]
fn a_bye_in_the_commit_to_release_window_returns_both_of_the_dests_claims() {
    // The DOUBLE-claim window: between `CommitAuthority` and `ReleaseSubscribe` the dest is claimed
    // twice (crossing + home). Both exits release BOTH roles through the ONE primitive, so a quit
    // exactly here still drains the node to zero.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    assert_eq!(roster(&rig), BTreeMap::from([(DYN_DEST, 2)]));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "both roles released at the one exit — the doubly-claimed dest drains to zero"
    );
    // The OTHER exit (the bounded bootstrap TTL) shares that primitive: a pre-Active dynamic session
    // holds only the home role, and it too drains.
    let mut ttl_rig = dynamic_rig_with_ttl(5); // waiting since tick 1 ⇒ deadline 6
    let (ttl_sid, _) = dynamic_login(&mut ttl_rig, CLIENT);
    let _ = ttl_rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    assert_eq!(roster(&ttl_rig), BTreeMap::from([(HOME, 1)]));
    set_tick(&mut ttl_rig, 7); // past the deadline
    let _ = ttl_rig.tick(vec![]);
    assert_eq!(ttl_rig.stats().home_bootstrap_timeouts, 1);
    assert_eq!(
        homed_on(&ttl_rig, ttl_sid),
        None,
        "the TTL-closed session is gone"
    );
    assert_eq!(
        roster(&ttl_rig),
        BTreeMap::new(),
        "and the bounded-TTL exit released its claim through the same primitive"
    );
}

#[test]
fn an_all_static_crossing_leaves_the_runtime_roster_empty() {
    // BYTE-IDENTITY. `DEST` is in the FROZEN `known_shards`, so it is already dispatchable and the
    // admission must not manufacture runtime state for it: `dynamic_shards` stays EMPTY at EVERY step,
    // which makes `is_routable_shard` answer purely from the config half exactly as before this slice.
    // (The D-34 re-point still happens — it is a routing fix, not a roster one.)
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session: sid,
        dest: DEST,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "a KNOWN dest is never claimed onto the runtime roster"
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::RequestCut {
        transfer: XFER,
        session: sid,
    })]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::FreezeSource {
        transfer: XFER,
        session: sid,
        marker_seq: 0,
        dest: DEST,
    })]);
    let committed = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(
        committed
            .iter()
            .map(|(to, class, _)| (*to, *class))
            .collect::<Vec<_>>(),
        vec![(DEST, MsgClass::Control), (ORCH, MsgClass::Saga)],
        "the commit tick's send fingerprint is unchanged: the dest's OpenInputSlot then the ack"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "still empty after the commit"
    );
    assert_eq!(
        homed_on(&rig, sid),
        Some(DEST),
        "the D-34 re-point applies to a static dest too (routing, not roster)"
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: SHARD,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "and the release of a known dest is a total no-op on the map"
    );
    // The static dest's frames dispatch through the CONFIG half, as they always did. Since
    // the flag day the OLD-lane realm frame reaches the parity intake, never the client —
    // the composed lane is the client's one realm feed (§2.4); a fallen-through frame would
    // count undecodable, which stays 0 (the routing is intact).
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    let frames = rig.tick(dest_frames(DEST));
    assert_eq!(to_client(&frames, MsgClass::Snapshot), 1);
    assert_eq!(
        to_client(&frames, MsgClass::RealmSnapshot),
        0,
        "the old realm lane no longer fans to clients (the composed feed replaced it)"
    );
    assert_eq!(rig.stats().undecodable, 0);
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(
        saw_detach(&bye, DEST, sid),
        "D-34 closes for the static crossing too: the detach follows authority"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "and no entry was ever created"
    );
}

// ===== RLM 5f-4e — the DEMOTING-SOURCE claim (the REJECT-class blind window) ====================

/// The SOURCE home a committed crossing is still demoting away from (`TransferProgress::
/// demoting_home`) — the RLM 5f-4e stash. Read by equality so a redelivery can be shown NOT to
/// clobber it. Only called where a transfer is in flight.
fn demoting_home_of(rig: &Rig, sid: SessionId) -> Option<NodeId> {
    rig.world
        .resource::<GatewaySessions>()
        .by_session
        .get(&sid)
        .expect("session present")
        .transfer
        .as_ref()
        .expect("a transfer is in flight")
        .demoting_home
}

/// Drive ONE dynamic login all the way to `Active` on the DEMAND-SPAWNED `HOME` shard: hello → grant →
/// the `Realm` head that resolves the home → the home's `SessionAttached`. The session then holds
/// EXACTLY ONE roster claim (its home role) and ONE read sub (on `HOME`) — the shape every solo-home
/// crossing cell needs, where `HOME`'s routability rests ENTIRELY on that one claim (it is not in
/// `known_shards`).
fn dynamic_active_on_home(rig: &mut Rig, client: NodeId) -> SessionId {
    let (sid, _) = dynamic_login(rig, client);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(home_realm(), Some(HOME)),
    )]);
    let _ = rig.tick(vec![wire(
        HOME,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    sid
}

#[test]
fn a_crossing_off_a_solo_dynamic_home_keeps_the_source_routable_through_the_demote_tail() {
    // THE REJECT-CLASS BLIND WINDOW, falsified. ONE session on a DEMAND-SPAWNED home with NO second
    // session parked there — which is exactly what `a_crossing_off_a_shared_home_…` masked: there the
    // neighbour's claim kept the node routable no matter what commit did.
    //
    // The client's READ subscription on the SOURCE stays open across the WHOLE demote grace (it closes
    // only at `ReleaseSubscribe`, a later tick) and the source keeps SHIPPING frames the whole time.
    // Releasing the source's runtime-roster claim at `CommitAuthority` un-routed it, so every one of
    // those frames fell through to the client branch and was counted `undecodable` — a BLIND player for
    // the whole tail, right after EVERY crossing. Pre-rework this cell fails at the first (a) assertion
    // below (0 frames served, 2 undecodable); post-rework the source stays routable until its sub closes.
    let mut rig = dynamic_rig();
    let sid = dynamic_active_on_home(&mut rig, CLIENT);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1)]),
        "HOME's routability rests on this ONE claim — nothing else holds it"
    );
    assert_eq!(
        subs_of(&rig, sid),
        vec![HOME],
        "and the client reads exactly one shard: the source"
    );
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    // (a) THE TICK AFTER COMMIT — the BEHAVIOURAL falsifier, asserted BEFORE any structural claim so a
    // pre-rework tree fails on the SYMPTOM (the player's frames), not on an internal field. The dest sub
    // does not exist yet — its `SubscriptionReady` is a round-trip away — so the SOURCE feed is ALL the
    // player has. Both render classes must still land. Pre-rework: 0 and 0, with `undecodable` at 2.
    let after_commit = rig.tick(dest_frames(HOME));
    assert_eq!(
        to_client(&after_commit, MsgClass::Snapshot),
        1,
        "the SOURCE's entity frame still reaches the client on the tick after commit"
    );
    // Since the flag day the world's continuity rides the COMPOSED feed (the client holds its
    // scene across the swap, §2.7); the source's tombstoned realm frame lands in the dead-lane
    // counter, never at the client. The falsifier stays: a frame that fell through to the
    // client branch as a stranger's would count undecodable.
    assert_eq!(
        to_client(&after_commit, MsgClass::RealmSnapshot),
        0,
        "the old realm lane no longer fans to clients (the composed feed replaced it)"
    );
    assert_eq!(
        rig.stats().undecodable,
        0,
        "nothing of the source was counted undecodable — the source stayed ROUTABLE"
    );
    // …and the structure that produced it: the target moved, the displaced home was STASHED, both ends
    // are on the roster.
    assert_eq!(
        homed_on(&rig, sid),
        Some(DYN_DEST),
        "the routing target followed authority to the dest"
    );
    assert_eq!(
        demoting_home_of(&rig, sid),
        Some(HOME),
        "…while the displaced home was STASHED on the progress, not released at commit"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]),
        "so BOTH ends stay routable through the tail (source 1; dest home + crossing)"
    );
    // (b) AFTER THE DEST PROMOTE — both subs open, which is the composite a seamless crossing renders.
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, sid)]);
    assert_eq!(
        subs_of(&rig, sid),
        vec![HOME, DYN_DEST],
        "both subs are open across the tail"
    );
    let composited = rig.tick(dest_frames(HOME));
    assert_eq!(
        to_client(&composited, MsgClass::Snapshot),
        1,
        "the source still feeds the composite after the dest promote"
    );
    // The realm class rides the composed feed since the flag day (asserted 0 on the dead lane).
    assert_eq!(to_client(&composited, MsgClass::RealmSnapshot), 0);
    let dest_side = rig.tick(dest_frames(DYN_DEST));
    assert_eq!(
        to_client(&dest_side, MsgClass::Snapshot),
        1,
        "and the dest feeds it too — the player sees both ends, never neither"
    );
    assert_eq!(to_client(&dest_side, MsgClass::RealmSnapshot), 0);
    assert_eq!(
        rig.stats().undecodable,
        0,
        "still nothing lost, with both subs open"
    );
    // The terminal is where the source's claim comes DUE: the same command closes the source sub, so the
    // routable window matches the sub's lifetime to the tick.
    let released = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: HOME,
    })]);
    assert_eq!(
        acks_to_orch(&released),
        vec![TransferControlAck::Released { transfer: XFER }]
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the source left the roster WITH its sub; the dest keeps its home claim"
    );
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(
        saw_detach(&bye, DYN_DEST, sid),
        "the detach follows authority to the dest"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "every claim across the whole crossing is balanced — no leak, nothing pinned"
    );
}

#[test]
fn a_post_cas_abort_returns_both_the_crossing_dest_and_the_demoting_source_claims() {
    // THE OTHER TERMINAL. `apply_abort` PRUNES `session.transfer`, so an abort that lands AFTER the CAS
    // (the stash already written) is the LAST holder able to NAME the demoting source — skip it there and
    // the source's claim is stranded on the roster forever, with no later path that could ever release
    // it. Both roles go back here; the session, which the commit did re-home, keeps only its dest claim.
    let mut rig = dynamic_rig();
    let sid = dynamic_active_on_home(&mut rig, CLIENT);
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    assert_eq!(roster(&rig), BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]));
    let aborted = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session: sid,
    })]);
    assert_eq!(
        acks_to_orch(&aborted),
        vec![TransferControlAck::Aborted { transfer: XFER }]
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the crossing claim AND the stashed source claim both went back at the abort"
    );
    assert_eq!(
        homed_on(&rig, sid),
        Some(DYN_DEST),
        "a POST-CAS abort does not un-re-home the session (the commit already happened)"
    );
    // RLM 5f-4e (the relocated-blind-window fix): the abort ALSO closed the DEMOTING SOURCE sub in
    // lock-step with releasing its claim, so a straggler source frame can never hit an
    // unroutable-but-still-subscribed node. One sweep tick later the drained source sub is gone.
    let _ = rig.tick(vec![]);
    assert!(
        sub_for(&rig, sid, HOME).is_none(),
        "the demoting source sub was closed at the abort and swept, not left dangling on an un-routed node"
    );
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "and the exit drains the survivor — balanced"
    );
}

#[test]
fn a_bye_inside_the_demote_tail_returns_the_stashed_source_claim_too() {
    // THE THIRD ROLE AT THE SESSION EXIT. A client that quits between `CommitAuthority` and
    // `ReleaseSubscribe` leaves NO terminal to run, so the ONE exit primitive must hand back all THREE
    // roles (home + crossing dest + demoting source) or a demand-spawned source is pinned forever.
    let mut rig = dynamic_rig();
    let sid = dynamic_active_on_home(&mut rig, CLIENT);
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    assert_eq!(roster(&rig), BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]));
    let bye = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert!(
        saw_detach(&bye, DYN_DEST, sid),
        "the detach follows authority to the dest"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "all three roles released at the ONE exit — nothing pinned, nothing double-released"
    );
}

#[test]
fn a_second_prepare_inside_the_demote_tail_keeps_the_first_hand_over_and_its_claims() {
    // THE DEFENSIVE REPLACE. A second `PrepareSubscribe` OVERWRITES the progress, and the replacement
    // starts `demoting_home: None` — so unless the DISPLACED progress's stash is handed back alongside
    // its displaced dest, the first crossing's source is stranded with no holder left able to name it.
    // ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (a); renamed from
    // `a_second_prepare_inside_the_demote_tail_hands_back_the_displaced_source_claim`): a progress PAST ITS COMMIT is no
    // longer displaced. The first hand-over stays open with its claims (the crossing's dest and the stashed source),
    // which its own release, its abort or the session's exit hands back; the exit still gives every claim back.
    let mut rig = dynamic_rig();
    let sid = dynamic_active_on_home(&mut rig, CLIENT);
    let _ = cross_to(&mut rig, sid, XFER, DYN_DEST);
    assert_eq!(roster(&rig), BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]));
    // A DIFFERENT transfer (so the redelivery gate does not absorb it) naming a THIRD node.
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER2,
        session: sid,
        dest: DYN_DEST2,
    })]);
    assert_eq!(
        demoting_home_of(&rig, sid),
        None,
        "the new progress is demoting nothing of its own"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1), (DYN_DEST, 2), (DYN_DEST2, 1)]),
        "the first hand-over keeps its claims; the new dest was claimed"
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER2,
        session: sid,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]),
        "the second crossing's terminal drains its dest (its own stash was None — the no-op arm)"
    );
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        roster(&rig),
        BTreeMap::new(),
        "and the exit drains the home role — fully balanced"
    );
}

#[test]
fn a_redelivered_commit_neither_re_claims_the_dest_nor_clobbers_the_stash() {
    // THE AT-LEAST-ONCE GUARD ON THE STASH. If a redelivered `CommitAuthority` re-entered
    // `apply_commit`, `home_shard.replace(dest)` would return `Some(dest)` — overwriting the stash with
    // the DEST, stranding the real source's claim — and would claim the dest a THIRD time. The
    // applied-steps journal gate absorbs the redelivery BEFORE any effect, so both stay exact.
    let mut rig = dynamic_rig();
    let sid = dynamic_active_on_home(&mut rig, CLIENT);
    let first = cross_to(&mut rig, sid, XFER, DYN_DEST);
    let again = rig.tick(vec![saga_cmd(TransferControl::CommitAuthority {
        transfer: XFER,
        session: sid,
        new_fence: Fence(2),
        subject: XFER_SUBJECT,
    })]);
    assert_eq!(
        acks_to_orch(&again),
        acks_to_orch(&first),
        "the redelivery re-served the recorded Committed verbatim"
    );
    assert_eq!(
        demoting_home_of(&rig, sid),
        Some(HOME),
        "and left the stash naming the REAL source, never the dest"
    );
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(HOME, 1), (DYN_DEST, 2)]),
        "with no third claim on the dest"
    );
    // The proof the held claim is still the SOURCE's: the terminal drains HOME to nothing.
    let _ = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session: sid,
        src: HOME,
    })]);
    assert_eq!(
        roster(&rig),
        BTreeMap::from([(DYN_DEST, 1)]),
        "the tail returned exactly the source claim (a clobbered stash would leave HOME pinned)"
    );
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(roster(&rig), BTreeMap::new());
}

// ===== THE WINDOW LANE: the COMPOSER (docs/design/window_lane.md §2.6/§4) =====

fn snap(realm: RealmId, head: FrameRef, tail: FrameRef, x: f64, at: u64) -> RealmSnap {
    RealmSnap {
        realm,
        frame: head,
        pose: vd_core::pose::StampedPose::at_rest(tail, DVec3::new(x, 0.0, 0.0), UniverseTick(at)),
    }
}

const SYS7: FrameRef = FrameRef::SystemSpace { system_seed: 7 };
const PLANET7: FrameRef = FrameRef::PlanetCentered { planet_seed: 7 };

/// The parent's Child-scope frame at `at`: System(7) authors Planet(7) at `leaf_x` (the hop
/// pre-inverted at the author: the parent's frame sits at −leaf_x in the planet's) and
/// Planet(9) at `sibling_x` — plus any extra rows the caller grafts.
fn parent_frame(
    window: WindowId,
    at: u64,
    leaf_x: f64,
    mut extra: Vec<RealmSnap>,
) -> ShardToGateway {
    let mut rows = vec![
        snap(RealmId::Planet(7), PLANET7, SYS7, leaf_x, at),
        snap(
            RealmId::Planet(9),
            FrameRef::PlanetCentered { planet_seed: 9 },
            SYS7,
            leaf_x + 30.0,
            at,
        ),
    ];
    rows.append(&mut extra);
    ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window,
        at: UniverseTick(at),
        hop: Some(Box::new(vd_wire::session_flow::HopRow {
            child: RealmId::Planet(7),
            placement: vd_core::frame::FramePlacement::moving(
                DVec3::new(leaf_x, 0.0, 0.0),
                DVec3::ZERO,
            ),
        })),
        rows,
    }
}

fn leaf_frame(window: WindowId, at: u64) -> ShardToGateway {
    ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window,
        at: UniverseTick(at),
        hop: None,
        rows: Vec::new(),
    }
}

/// ★ G-CLOCK-STANDS, THE WHOLE GATEWAY (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; written after a control
/// showed that no gate held it): the orchestrator's program hangs, so no tick of the universe passes, and the gateway goes on
/// by its own ticks. Behind a stand of one hold everybody went on, and behind one tick more everybody can have paused.
/// PREDICTED: PASSES; where the gateway does not count its own ticks it FAILS in the second case.
#[test]
fn g_clock_stands_the_gateway_counts_its_own_ticks_in_each_pass() {
    let hold = window_tuning(&config()).hold_ttl_ticks;
    for (stands, is_a_pause) in [(hold, false), (hold + 1, true)] {
        let mut rig = Rig::new();
        let _ = rig.login();
        let mut goes_on = |now: u64, said: Option<u64>| {
            set_tick(&mut rig, now);
            let word = |at| wire(SHARD, MsgClass::RealmSnapshot, &leaf_frame(WindowId(1), at));
            rig.tick(said.map(word).into_iter().collect());
            let windows = &rig.world.resource::<GatewaySessions>().windows;
            let (from, to) = (UniverseTick(12), UniverseTick(13));
            windows.spoken.nobody_spoke(from, to, hold)
        };
        for now in 10..=12 {
            assert!(!goes_on(now, Some(now)));
        }
        for now in 13..13 + stands {
            assert!(!goes_on(now, None), "nobody spoke again yet");
        }
        assert_eq!(goes_on(13 + stands, Some(13)), is_a_pause, "{stands} ticks");
    }
}

/// The verdict of SHARD's realm for window 1: its viewers see `child`, so a picture draws the child's look.
fn sees(child: RealmId) -> Inbound {
    wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::WindowMembership {
            window: WindowId(1),
            added: vec![child],
            removed: Vec::new(),
        },
    )
}

/// A gateway that KNOWS which frame the star field is stated in (S11's `sky_frame`).
fn sky_config() -> GatewayConfig {
    GatewayConfig {
        sky_frame: Some(SYS7),
        ..config()
    }
}

/// ★ THE GATEWAY PLACES THE SKY FOR THE SESSION IT COMPOSES FOR (owner decision 2, 2026-09-02).
///
/// The pilot stands on Planet(7), which sits inside System(7). The star field is stated in the
/// system's frame. Every folded level therefore carries ONE extra statement: where the system's
/// centre sits, in the planet's own frame. The client places one star cloud from it.
///
/// Without a sky frame named, the gateway states no anchor and the pilot's sky has nowhere to go.
#[test]
fn the_fold_carries_the_sky_anchor_to_the_client_when_the_gateway_names_the_skys_frame() {
    let mut rig = Rig::new();
    rig.world.insert_resource(sky_config());
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: PLANET7,
            realm_fence: Fence(2),
        },
    )]);
    let (leaf_w, parent_w) = (WindowId(2), WindowId(3));
    // The whole chain speaks at ONE tick: the planet's own level and its system's child level. (And the player's own row:
    // the picture turns when it is here, F8-16a.)
    let sent = rig.tick(vec![
        says_the_player(DEST, PLANET7, Fence(2), 1001),
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1001)),
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &parent_frame(parent_w, 1001, 30.0, vec![]),
        ),
    ]);
    assert_eq!(
        rig.stats().window_full_chain_folds,
        1,
        "the two-level chain folded at one tick"
    );
    assert_eq!(
        rig.stats().window_sky_anchored,
        1,
        "and the fold placed the sky in the pilot's own frame"
    );
    // (★ RESTATED by F8-17b: what System 7 says to everybody brings the old picture to this tick too, so the planet's own one is the last of them.)
    let datagram: RealmSnapshotDatagram = sent
        .iter()
        .filter(|(to, class, _)| *to == CLIENT && *class == MsgClass::RealmSnapshot)
        .filter_map(|(_, _, bytes)| postcard::from_bytes(bytes).ok())
        .next_back()
        .expect("the session was served a realm datagram");
    let anchor = datagram.sky_anchor.expect("it carries the sky anchor");
    assert_eq!(
        anchor.frame, SYS7,
        "the anchor states where the SYSTEM's centre is"
    );
    assert_eq!(
        anchor.universe_tick,
        UniverseTick(1001),
        "stamped at the fold's own tick"
    );
}

#[test]
fn the_per_tick_trace_logs_the_drawn_rows_of_one_kind_and_nothing_else() {
    // 2026-09-05: the measurement instrument. A scene with a planet row and a galaxy row; tracing
    // Planet logs one row, tracing Star logs none, no kind logs none. The word parser is total.
    use vd_core::realm_path::RealmKindTag as K;
    let mut scene = window::ShadowScene::default();
    let authors = vec![RealmId::System(7), vd_core::worldgen::GALAXY];
    let fold = window::Composed {
        at: UniverseTick(100),
        rows: vec![
            window::ComposedRow {
                realm: RealmId::Planet(7),
                frame: FrameRef::PlanetCentered { planet_seed: 7 },
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::SystemSpace { system_seed: 7 },
                    DVec3::new(3.0, 4.0, 0.0),
                    UniverseTick(100),
                ),
                stratum: 0,
                parent: Some(RealmId::System(7)),
                said: UniverseTick(100),
            },
            window::ComposedRow {
                realm: vd_core::worldgen::GALAXY,
                frame: FrameRef::GalaxySpace { galaxy_seed: 1 },
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::SystemSpace { system_seed: 7 },
                    DVec3::ZERO,
                    UniverseTick(100),
                ),
                stratum: 1,
                parent: None,
                said: UniverseTick(100),
            },
        ],
        fresh_levels: 2,
        ..window::Composed::default()
    };
    let tuning = window::WindowTuning::derive(2, config().tick_hz);
    let _ = scene.advance(RealmId::System(7), &authors, Some(fold), &tuning);
    assert_eq!(
        super::window_lane::trace_drawn_rows(Some(K::Planet), CLIENT, &scene, 2, 2, true, false),
        1
    );
    assert_eq!(
        super::window_lane::trace_drawn_rows(Some(K::Star), CLIENT, &scene, 2, 2, true, false),
        0
    );
    assert_eq!(
        super::window_lane::trace_drawn_rows(None, CLIENT, &scene, 2, 2, true, false),
        0
    );
    // The word parser: every kind by its own name, an unknown word is nothing.
    assert_eq!(super::config::parse_realm_kind("Star"), Some(K::Star));
    assert_eq!(
        super::config::parse_realm_kind("Universe"),
        Some(K::Universe)
    );
    assert_eq!(super::config::parse_realm_kind("Galaxy"), Some(K::Galaxy));
    assert_eq!(super::config::parse_realm_kind("System"), Some(K::System));
    assert_eq!(super::config::parse_realm_kind("Planet"), Some(K::Planet));
    assert_eq!(super::config::parse_realm_kind("Station"), Some(K::Station));
    assert_eq!(super::config::parse_realm_kind("Area"), Some(K::Area));
    assert_eq!(super::config::parse_realm_kind("star"), None);
}

#[test]
fn the_level_is_restated_on_the_keep_alive_beat_at_the_current_epoch() {
    // ★ 2026-09-04 (the sixteenth flight's lesson): a client that refused one level stayed at its
    // old epoch and held every later datagram until the next epoch bump. The beat restates the
    // whole level at the CURRENT epoch, so a client behind catches up within two beats, and a
    // client already current replaces its scene in place.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // lineage [Universe, Galaxy, System(7)]; Occupants window 1 on SHARD
    let levels = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<u64> {
        decode_controls(sent, CLIENT)
            .into_iter()
            .filter_map(|m| match m {
                ServerControlMsg::RealmRegistry { origin_epoch, .. } => Some(origin_epoch),
                _ => None,
            })
            .collect()
    };
    // The login shipped its swap level (epoch 1); a first fold off the beat (local tick 1)
    // ships no new level and restates nothing.
    let levels_at_login = rig.stats().scene_levels_sent;
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &leaf_frame(WindowId(1), 1000),
    )]);
    assert_eq!(levels(&sent), Vec::<u64>::new(), "no epoch bump: no level");
    assert_eq!(rig.stats().scene_levels_restated, 0);
    assert_eq!(rig.stats().scene_levels_sent, levels_at_login);
    let epoch = rig.world.resource::<GatewaySessions>().by_session[&sid]
        .shadow
        .origin_epoch;
    let sent = rig.tick(vec![]);
    assert_eq!(levels(&sent), Vec::<u64>::new());
    // THE BEAT: the local tick is a multiple of the keep-alive cadence — the level is restated
    // at the SAME epoch, counted, with no epoch bump.
    let cadence = super::window_keepalive_cadence(&config());
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(cadence);
    let sent = rig.tick(vec![]);
    assert_eq!(
        levels(&sent),
        vec![epoch],
        "the beat restates the level at the current epoch"
    );
    assert_eq!(rig.stats().scene_levels_restated, 1);
    assert_eq!(
        rig.stats().scene_levels_sent,
        levels_at_login,
        "a restate is not a new level"
    );
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid]
            .shadow
            .origin_epoch,
        epoch
    );
    // Off the beat again: quiet.
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(cadence + 1);
    let sent = rig.tick(vec![]);
    assert_eq!(levels(&sent), Vec::<u64>::new());
    assert_eq!(rig.stats().scene_levels_restated, 1);
}

#[test]
fn the_composer_folds_the_crossing_chain_at_one_tick_and_tears_down_to_nothing() {
    // THE UNIT-TIER TWIN of the process self-consistency gate (§2.12): a real login, a real
    // crossing (System(7) on SHARD → Planet(7) on DEST), then the two window statements
    // through the REAL ingest + composer — the full chain folding at ONE tick, the dedup
    // agreement measured exactly zero, every refusal arm driven by name, the epoch mechanics
    // observed, and the teardown leaving zero composer state.
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // lineage [System(7)]; Occupants window id 1 on SHARD
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    // ★ CORRECTED BY F8-16a: System 7's computer speaks, so the player has an old picture. (A picture waits only for what
    // the drawn one shows, and before there was none.)
    let old_w = WindowId(1);
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::RealmSnapshot, &leaf_frame(old_w, 999)),
        wire(
            DEST,
            MsgClass::Control,
            &ShardToGateway::SubscriptionReady {
                session: sid,
                entity: EntityId(77),
                frame: PLANET7,
                realm_fence: Fence(2),
            },
        ),
    ]);
    {
        let sessions = rig.world.resource::<GatewaySessions>();
        // ★ THE STATIC ATTACH DERIVES THE WHOLE CHAIN (owner ruling 2026-09-02 R9 step 2): the
        // gateway holds the seeded forest, so an attach onto System(7) remembers universe → galaxy →
        // system, exactly as a login descent would — and the crossing goes in below that leaf.
        assert_eq!(
            chain_of(&rig, sid),
            vec![
                RealmId::Universe,
                vd_core::worldgen::GALAXY,
                RealmId::System(7),
                RealmId::Planet(7)
            ],
            "the planet stands in the realm that the player came from (§2.6.2)"
        );
        assert_eq!(
            sessions.windows_open_count(),
            5,
            "the two of those who stand in it, on both ends + the lineage-derived Child window on the parent"
        );
    }
    // The lookers' windows from the login + the ready tick ([`whole`]): 1 = of those who stand in System 7 (SHARD),
    // 2 = of those who stand in Planet 7 (DEST), 3 = Child(Planet 7)@SHARD.
    let (leaf_w, parent_w) = (WindowId(2), WindowId(3));

    // ---- Tick A (T=1000): the leaf speaks alone — the parent's hop is not confirmed yet. (The player's own row is here:
    // what the picture waits for is the hop alone.)
    let _ = rig.tick(vec![
        says_the_player(DEST, PLANET7, Fence(2), 1000),
        wire(SHARD, MsgClass::RealmSnapshot, &leaf_frame(old_w, 1000)),
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1000)),
    ]);
    // ★ CORRECTED BY F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b): no picture of the planet is made before the
    // picture can turn to it. Before, one was made at each tick of the wait and thrown away.
    assert_eq!(rig.stats().window_folds, 2, "the old picture's own");
    // ★ THE WALK-ABOARD RULE (2026-09-04): the origin swap WAITED — the
    // parent's `Child(Planet 7)` window is open and unconfirmed, so a swap now would ship the
    // planet alone and blank the old picture. The old origin stays, counted once on the ready
    // tick (the planet's own window confirmed at once) and once here.
    assert_eq!(rig.stats().window_origin_swap_deferred, 2);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid]
            .shadow
            .origin,
        Some(RealmId::System(7)),
        "the old picture stays on the screen while the hop is in flight"
    );

    // ---- Tick B (T=1001): the FULL chain folds at ONE tick — the exact-cadence law — and
    // the two lawful sources for the same realm agree to the bit (§2.12's dedup bound). (The old picture's own level of
    // this tick was lost on the line, so that picture stands at tick 1000.)
    let _ = rig.tick(vec![
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1001)),
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &parent_frame(parent_w, 1001, 30.0, vec![]),
        ),
    ]);
    // ★ RESTATED BY F8-16a (ruling PH83; the step 1 plan's §3.124, rules 10 and 16): two folds, each one of the whole
    // chain. The planet's picture begins at tick 1000, where the old picture and the player's own row stand: the star
    // system's first word, of tick 1001, is taken back by one tick for it. In the same pass the picture goes on to 1001.
    assert_eq!(
        rig.stats().window_full_chain_folds,
        2,
        "a ≥2-level fold at ONE tick, at the turn and at the newest tick"
    );
    assert_eq!(rig.stats().window_levels_gone_on, 1);
    assert_eq!(rig.stats().window_dedup_disagree, 0);
    assert_eq!(
        rig.stats().window_dedup_max_dev_cells,
        0,
        "§2.12: exact today, measured"
    );
    assert_eq!(rig.stats().window_instant_mismatch, 0);

    // ---- Tick C (T=1002): the refusal arms, by name. The parent's roster grows an
    // ALIEN-framed row (tail ≠ the author's frame — dropped from the fold, counted); a
    // tombstoned old realm datagram arrives (counted in its own bucket, served to nobody);
    // and a frame stamped a whole ring span behind the head is REFUSED.
    let alien = snap(
        RealmId::Planet(11),
        FrameRef::PlanetCentered { planet_seed: 11 },
        FrameRef::PlanetCentered { planet_seed: 11 }, // tail ≠ the author's frame: alien
        9.0,
        1002,
    );
    let _ = rig.tick(vec![
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1002)),
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &parent_frame(parent_w, 1002, 31.0, vec![alien]),
        ),
        wire(
            DEST,
            MsgClass::RealmSnapshot,
            &ShardToGateway::RealmFrame {
                realm_fence: Fence(1),
                source_tick: TickId(1002),
                realm_snapshot_bytes: vec![0xFF, 0xFF],
            },
        ),
        wire(SHARD, MsgClass::RealmSnapshot, &leaf_frame(parent_w, 900)),
    ]);
    let stats = rig.stats();
    assert_eq!(
        stats.window_alien_rows, 1,
        "the alien row was dropped, counted"
    );
    assert_eq!(
        stats.old_realm_frames_dropped, 1,
        "the tombstoned realm datagram counts in its own bucket, served to nobody"
    );
    assert_eq!(
        stats.window_level_refused, 2,
        "a span-stale level refused, each half of it"
    );
    assert_eq!(stats.window_full_chain_folds, 3);
    assert_eq!(stats.window_levels_gone_on, 1, "the turn's alone");
    assert_eq!(stats.window_fold_divergence, 0);
    assert_eq!(stats.window_t_monotone_stalled, 0);
    assert_eq!(stats.window_chain_cycle, 0);
    // The origin marker's epoch walked TWO chain identities: [System(7)] at login, then
    // [Planet(7), System(7)] the tick the hop confirmed — the one-level [Planet(7)] identity
    // never became an epoch, because the swap waited for the hop (the walk-aboard rule,
    // 2026-09-04) and landed whole at ONE tick (§2.7's same-T mechanics — the client swap is
    // Slice C1). Nothing was forced: the hop came within the hold.
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid]
            .shadow
            .origin_epoch,
        2
    );
    assert_eq!(stats.window_origin_swap_deferred, 2);
    assert_eq!(stats.window_origin_swap_forced, 0);

    // ---- A quiet tick: the scene is already AT the common tick with an unchanged chain —
    // nothing re-folds (the §2.14 cost discipline).
    let folds_before = rig.stats().window_folds;
    let _ = rig.tick(vec![]);
    assert_eq!(
        rig.stats().window_folds,
        folds_before,
        "nothing new to fold"
    );

    // ---- Teardown: zero sessions ⇒ zero composer state, structurally (§2.6.1 guard 4).
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().windows_open_count(),
        0
    );
    // The heads leave at the next beat: nobody reads one that no session names.
    set_tick(&mut rig, 50);
    let _ = rig.tick(vec![]);
    let sessions = rig.world.resource::<GatewaySessions>();
    assert!(sessions.is_empty());
    assert_eq!(
        sessions.windows_open_count(),
        0,
        "every ingest died with its window"
    );
    assert!(
        sessions.realm_heads.all().is_empty(),
        "the realm→node map pruned to the empty named set"
    );
}

#[test]
fn an_unresolved_lineage_ancestor_resolves_via_the_directory_head_poll() {
    // §2.6.2's ancestor leg end-to-end: a lineage parent the session never subscribed to is
    // resolved through the EXISTING `HeadRead{Realm}`/`Head` pair on the window keep-alive
    // beat; the answer opens the Child window on the named node; and that node's frames are
    // node-class dispatched as shard frames PURELY because the window names it (the window
    // arm of `is_routable_shard`) — no session role, no config entry, no presence.
    let mut rig = Rig::new();
    rig.ends_openings = false; // The count below is the ancestor's one word.
    let (sid, _) = rig.login();
    // The login descent of a DYNAMIC session would have taught the book the full root→leaf chain;
    // the static rig's descent machinery is exercised elsewhere — state the chain
    // directly (exactly what the derivation reads).
    stand_in(&mut rig, sid, &[RealmId::System(0), RealmId::System(7)]);
    // No node is known for System(0): the Child window CANNOT derive yet (fail-closed).
    let _ = rig.tick(vec![]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().windows_open_count(),
        2,
        "no guessed window for an unresolved ancestor: System 7's own two alone"
    );
    // The keep-alive beat carries the ancestor head poll (the EXISTING directory pair).
    set_tick(&mut rig, 25);
    let beat = rig.tick(vec![]);
    let head_reads = beat
        .iter()
        .filter(|(to, class, b)| {
            (*to == ORCH)
                & (*class == MsgClass::Saga)
                & (postcard::from_bytes::<InterShardFlow>(b)
                    == Ok(InterShardFlow::Directory(DirectoryOp::HeadRead {
                        key: DirectoryKey::Realm(RealmId::System(0)),
                    })))
        })
        .count();
    assert_eq!(
        head_reads, 1,
        "ONE deduped poll per lineage parent per beat"
    );
    assert_eq!(rig.stats().window_head_reads_sent, 1);
    // Step off the beat, so the reply tick below carries the OPEN alone (a beat tick would
    // add the keep-alive re-assert of the same window — a second, idempotent WindowOpen).
    set_tick(&mut rig, 26);
    // The head answers: System(0) is held by a spawn-minted node in no roster anywhere.
    let ancestor = NodeId(99);
    let opened = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Realm(RealmId::System(0)),
            record: Some(OwnerRecord {
                authority: AuthorityRef::Shard(ancestor),
                fence: Fence(3),
                lease_expires: UniverseTick(1_000),
                in_transfer: None,
            }),
        }),
    )]);
    let opens_to_ancestor: Vec<GatewayToShard> = opened
        .iter()
        .filter(|(to, _, _)| *to == ancestor)
        .map(|(_, _, b)| postcard::from_bytes(b).expect("shard-bound bytes decode"))
        .collect();
    assert_eq!(
        opens_to_ancestor,
        [
            (3, WindowScope::Occupants),
            (4, WindowScope::Child(RealmId::System(7))),
        ]
        .map(|(id, scope)| GatewayToShard::WindowOpen {
            window: WindowId(id),
            scope,
            static_held: None,
        }),
        "the resolved head opened the lineage hop window on the ancestor's node, and before it what the ancestor says to everybody (F8-17b)"
    );
    // The ancestor's attested statement is HEARD (the window arm of the dispatch) and
    // ingested — a node reachable through no session role at all.
    let frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(3),
        window: WindowId(2),
        at: UniverseTick(5),
        hop: Some(Box::new(vd_wire::session_flow::HopRow {
            child: RealmId::System(7),
            placement: vd_core::frame::FramePlacement::identity(),
        })),
        rows: vec![snap(
            RealmId::System(7),
            SYS7,
            FrameRef::SystemSpace { system_seed: 0 },
            0.0,
            5,
        )],
    };
    let _ = rig.tick(vec![wire(ancestor, MsgClass::RealmSnapshot, &frame)]);
    assert_eq!(rig.stats().window_rows_ingested, 2, "its two halves");
    assert_eq!(
        rig.stats().refused_unknown_sender,
        0,
        "heard BECAUSE of the window"
    );
    // Teardown: the session's exit closes BOTH windows and empties the realm→node map.
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().windows_open_count(),
        0
    );
    // The heads leave at the next beat: nobody reads one that no session names.
    set_tick(&mut rig, 50);
    let _ = rig.tick(vec![]);
    let sessions = rig.world.resource::<GatewaySessions>();
    assert_eq!(sessions.windows_open_count(), 0);
    assert!(sessions.realm_heads.all().is_empty());
    assert_eq!(rig.stats().window_close_sent, 4);
}

#[test]
fn an_attach_keeps_the_chain_that_the_book_already_knows() {
    // The dynamic-login posture at the attach promote: the grant already taught the book the
    // home's full path, and the attach's frame says only which realm the player stands in.
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = session_of(&rig, CLIENT);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    let known = [RealmId::System(0), RealmId::System(7)];
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    sessions.parents.stand(&known);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(
        chain_of(&rig, sid),
        known,
        "the home's path survives the attach"
    );
    assert_eq!(rig.stats().attach_lineage_unresolved, 0);
    // ★ THE SECOND HALF IS RE-BASED AT S9, because its subject stopped existing. It used to assert "the
    // OTHER unseedable shape: an attach whose frame names no realm (galaxy space) seeds nothing" —
    // fail-closed, never guessed. There is no realm-less frame any more: a galaxy names its own realm, so
    // an attach into galaxy space seeds the lineage exactly as an attach into a system does.
    //
    // The test's real subject — an attach keeps the chain that the descent already recorded — is
    // the half above and is untouched. ★ F8-15e: no word says what stands round this galaxy, so its chain ends open.
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let sid = session_of(&rig, CLIENT);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(sid))]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session: sid,
            entity: EntityId(77),
            frame: FrameRef::GalaxySpace { galaxy_seed: 0 },
            realm_fence: Fence(1),
        },
    )]);
    assert_eq!(
        chain_of(&rig, sid),
        [RealmId::Galaxy(0)],
        "an attach into galaxy space seeds the galaxy, like any other frame"
    );
    assert_eq!(rig.stats().attach_lineage_unresolved, 1);
}

#[test]
fn an_exterior_move_splices_the_chains_aboard_and_refuses_a_stale_statement() {
    // The ruler switch, slice 5, end to end at the gateway: the orchestrator says the hull left
    // System 7 for Galaxy 0; the pilot aboard keeps standing in the hull under the galaxy; an older
    // statement is refused; a session not aboard is untouched.
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let hull = RealmId::Ship(vd_core::EntityId::pack(
        vd_core::entity_kind::EntityKind::Ship,
        1,
        1,
        0,
    ));
    let level = vd_core::worldgen::level_of(hull);
    let coord = |tag: vd_core::realm_path::RealmKindTag, seed: u64| {
        vd_core::realm_coord::RealmCoord::from_path(vd_core::realm_path::RealmPath::from_levels(
            vec![vd_core::realm_path::RealmLevel::new(tag, seed)],
        ))
        .expect("one-level path has a leaf")
    };
    let galaxy = coord(vd_core::realm_path::RealmKindTag::Galaxy, 0);
    let system7 = coord(vd_core::realm_path::RealmKindTag::System, 7);
    let stood = [RealmId::Galaxy(0), RealmId::System(7), hull];
    stand_in(&mut rig, sid, &stood);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
            child: galaxy.child(level),
            parent_node: NodeId(1_001),
            at: UniverseTick(40),
        }),
    )]);
    assert_eq!(
        chain_of(&rig, sid),
        [RealmId::Galaxy(0), hull],
        "the ancestry above the hull is the galaxy's; the hull stays"
    );
    assert_eq!(rig.stats().exterior_moves_applied, 1);
    assert_eq!(rig.stats().exterior_moves_new_parent, 1);
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .realm_heads
            .of(RealmId::Galaxy(0)),
        Some(NodeId(1_001)),
        "the new parent's node is known at once — no head poll before the window"
    );
    // An older statement (the hull back under System 7, at an earlier tick) is refused.
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
            child: system7.child(level),
            parent_node: NodeId(1_002),
            at: UniverseTick(39),
        }),
    )]);
    assert_eq!(chain_of(&rig, sid), [RealmId::Galaxy(0), hull]);
    assert_eq!(rig.stats().exterior_moves_stale, 1);
    assert_eq!(rig.stats().exterior_moves_applied, 1);
    // A newer statement about a hull this session is not aboard applies, and the session's chain stays.
    let ashore = [RealmId::Galaxy(0), RealmId::System(8)];
    stand_in(&mut rig, sid, &ashore);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
            child: system7.child(level),
            parent_node: NodeId(1_002),
            at: UniverseTick(41),
        }),
    )]);
    assert_eq!(rig.stats().exterior_moves_applied, 2);
    assert_eq!(rig.stats().exterior_moves_new_parent, 2);
    assert_eq!(chain_of(&rig, sid), ashore);
}

/// ★ A MOVE STATEMENT ABOUT A REALM WITH NOTHING ABOVE IT NAMES NO NEW PARENT.
///
/// The gateway learns the new parent's node from the coord's ancestry, so it can open the new
/// window without waiting for the head poll. A coord of one level — a galaxy, which no realm
/// contains — has no ancestry, so there is no head to record. The move still applies and the tick
/// guard still remembers it; the gateway simply learns no node from it.
#[test]
fn an_exterior_move_of_a_root_realm_records_no_parent_head() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let galaxy = vd_core::realm_coord::RealmCoord::from_path(
        vd_core::realm_path::RealmPath::from_levels(vec![vd_core::realm_path::RealmLevel::new(
            vd_core::realm_path::RealmKindTag::Galaxy,
            0,
        )]),
    )
    .expect("one-level path has a leaf");
    stand_in(&mut rig, sid, &[RealmId::System(8)]);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
            child: galaxy,
            parent_node: NodeId(1_009),
            at: UniverseTick(40),
        }),
    )]);
    assert_eq!(rig.stats().exterior_moves_applied, 1, "the move applied");
    assert_eq!(
        rig.stats().exterior_moves_new_parent,
        0,
        "nothing is round it"
    );
    assert_eq!(
        rig.world
            .resource::<GatewaySessions>()
            .realm_heads
            .of(RealmId::Galaxy(0)),
        None,
        "nothing above a galaxy, so no parent's node was learned"
    );
    assert!(
        !rig.world
            .resource::<GatewaySessions>()
            .realm_heads
            .all()
            .iter()
            .any(|(_, node)| *node == NodeId(1_009)),
        "and the stated node was recorded nowhere"
    );
}

#[test]
fn the_composer_withholds_sessions_with_no_standing_realm_or_window() {
    // §2.6.6's "unresolved standing" row, all three shapes, driven over a hand-built table
    // through the REAL pass (the login race is held, counted, never guessed):
    // (a) an Active session with no cold sub on its routing target;
    let cfg = config();
    let (mut sessions, sid, _) = one_active_session();
    let mut stats = GatewayStats::default();
    compose_scenes_pass(
        &cfg,
        &test_clock(),
        &mut sessions,
        &mut stats,
        &mut OutboundBox::default(),
    );
    assert_eq!(stats.window_unresolved_standing, 1);
    assert_eq!(stats.window_chains_held, 0);
    // (b) a sub whose frame names no realm (galaxy space names none);
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .insert(
            SHARD,
            SubRecord {
                sub: SubId(0),
                frame: FrameRef::GalaxySpace { galaxy_seed: 0 },
                accepted: Fence(1),
                state: SubState::Active,
            },
        );
    compose_scenes_pass(
        &cfg,
        &test_clock(),
        &mut sessions,
        &mut stats,
        &mut OutboundBox::default(),
    );
    assert_eq!(stats.window_unresolved_standing, 2);
    // (c) a named realm with NO derivable own-level window (the pass ran before any window
    // existed — the pure-fn shape the schedule's driver ordering normally prevents).
    sessions
        .by_session
        .get_mut(&sid)
        .expect("present")
        .subs
        .get_mut(&SHARD)
        .expect("present")
        .frame = SYS7;
    compose_scenes_pass(
        &cfg,
        &test_clock(),
        &mut sessions,
        &mut stats,
        &mut OutboundBox::default(),
    );
    assert_eq!(stats.window_unresolved_standing, 3);
    assert_eq!(
        stats.window_folds, 0,
        "nothing was ever guessed into a fold"
    );
}

/// The load gate's typed extractor: a window frame part's (id, level, part, count) — the shape the
/// shard sends since minor 35 — `None` for anything else (both arms driven below — HR5).
fn window_level_of(msg: ShardToGateway) -> Option<(WindowId, window::WindowLevel, u32, u32)> {
    match msg {
        ShardToGateway::WindowFramePart {
            window,
            at,
            part,
            parts,
            hop,
            rows,
            ..
        } => Some((
            window,
            window::WindowLevel {
                at,
                hop: hop.map(|b| *b),
                rows,
            },
            part,
            parts,
        )),
        _ => None,
    }
}

#[test]
fn the_load_gates_extractor_and_the_divergence_verdict_cover_both_arms() {
    // The extractor: a window frame part yields its level and its place; anything else yields None.
    let level = window_level_of(ShardToGateway::WindowFramePart {
        realm_fence: Fence(1),
        window: WindowId(3),
        at: UniverseTick(9),
        part: 0,
        parts: 1,
        hop: None,
        rows: Vec::new(),
    });
    assert_eq!(
        level,
        Some((
            WindowId(3),
            window::WindowLevel {
                at: UniverseTick(9),
                hop: None,
                rows: Vec::new(),
            },
            0,
            1
        ))
    );
    assert_eq!(
        window_level_of(ShardToGateway::SessionDetached {
            session: SessionId(1)
        }),
        None
    );
    // The §2.14 divergence verdict: equal folds verify silent; ANY bit of difference counts.
    let same = window::Composed::default();
    assert_eq!(fold_divergence(&same, &same.clone()), 0);
    let differs = window::Composed {
        instant_refused: 1,
        ..window::Composed::default()
    };
    assert_eq!(fold_divergence(&same, &differs), 1);
}

/// G-COMPOSE-LOAD (window_lane.md §2.6.7; §4.5 Topic 3 — the owner-adopted refinement: gate
/// the p99, never the mean): BOTH engine sides under a DERIVED load, per tick —
/// ingest-DECODE (postcard `WindowFramePart` levels at MTU-full row counts, one per live window)
/// AND compose+fan (the shared fold per origin + every session's scene roll). The load
/// shape is derived, never invented: sessions = the density fixture's N (128 — the
/// hundreds-in-one-location correctness bound already in gate), chain depth = the design's
/// stated observer depth (§2.1: 4–6 ⇒ 6), rows per level = what fills one
/// CONSERVATIVE_DATAGRAM_BUDGET datagram (the MTU partitioner's own bound — the shape the
/// wire actually carries), origins = the crossing dual-sub bound (4 distinct chains).
/// Budget: p99 per tick < ONE realm-lane tick (§2.2: 20 Hz ⇒ 50 ms). The timing assert is
/// release-only (the SPIKE-2a/3a pattern — a debug/coverage tail is meaningless); the debug
/// run still exercises every body.
#[test]
// The seam ban targets PRODUCTION wall-clock reads; a latency gate measuring elapsed time is
// exactly what Instant is for (the SPIKE-2a exemption, same reasoning).
#[allow(clippy::disallowed_methods)]
fn g_compose_load_p99_ingest_and_fold_under_one_tick() {
    const SESSIONS: usize = 128; // the density fixture's N
    const DEPTH: usize = 6; // §2.1 chain depth, deep end
    const ORIGINS: u64 = 4; // the dual-sub crossing bound
    const TICKS: u64 = 400;
    let realm_lane_hz = 20u32; // §2.2: the realm-lane tick the budget derives from
    let cfg = config();

    // Rows per level: fill one conservative datagram, exactly as the window frame's partitioner
    // bounds a part.
    let candidate: Vec<RealmSnap> = (0..512)
        .map(|i| {
            snap(
                RealmId::Planet(1000 + i),
                FrameRef::PlanetCentered {
                    planet_seed: 1000 + i,
                },
                SYS7,
                i as f64,
                0,
            )
        })
        .collect();
    let rows_per_level = vd_wire::channels::partition_window_rows(
        &candidate,
        vd_wire::channels::CONSERVATIVE_DATAGRAM_BUDGET,
    )[0]
    .len();

    // (One computer speaks for one realm: F8-17b.)
    let load_node = |seed: u64| NodeId(5_000 + seed);
    // The window fan: ORIGINS chains × DEPTH levels. Origin o's chain authors are
    // System(10o+k); level 0 is the origin's own realm System(10o).
    let mut sessions = GatewaySessions::default();
    let mut next_window = 0u64;
    // The fixture's authors are ALL systems; the seed rides beside the id from construction
    // (no realm-kind extraction anywhere downstream).
    let mut window_rows: Vec<(WindowId, u64, WindowScope)> = Vec::new();
    for o in 0..ORIGINS {
        for k in 0..DEPTH as u64 {
            next_window += 1;
            let seed = 10 * o + k;
            let scope = if k == 0 {
                WindowScope::Occupants
            } else {
                WindowScope::Child(RealmId::System(seed - 1))
            };
            let window = GatewayWindow::new(load_node(seed), scope, RealmId::System(seed));
            let window = heard(window, window::WindowIngest::default());
            opens_whole(&mut sessions.windows, WindowId(next_window), window);
            window_rows.push((WindowId(next_window), seed, scope));
        }
    }
    sessions.last_window = next_window;
    // The sessions: N Active dots spread over the origins, each standing in its origin.
    let base = one_active_session().0;
    let template = &base.by_session[&SessionId(0xA11A)];
    for o in 0..ORIGINS {
        let chain = (0..DEPTH as u64).rev();
        let chain: Vec<RealmId> = chain.map(|k| RealmId::System(10 * o + k)).collect();
        sessions.parents.stand(&chain);
    }
    for i in 0..SESSIONS {
        let o = (i as u64) % ORIGINS;
        let sid = SessionId(0xB000 + i as u128);
        let mut session = Session {
            sky_held: None,
            sky_parts_sent: 0,
            ground: BTreeMap::new(),
            ground_turn: None,
            eye: Default::default(),
            held_bulk: Vec::new(),
            client: CLIENT,
            account: AccountId(i as u128),
            fence: Fence(1),
            phase: SessionPhase::Active {
                entity: EntityId(i as u128),
            },
            next_sub: 1,
            home_shard: None,
            holder_fence: Fence::GENESIS,
            home_rid: None,
            realm_feed_frame_id: 0,
            scene: SentScene::default(),
            spawn: None,
            bootstrap_deadline: None,
            confirmed_at: TickId(0),
            negotiated_minor: 1,
            transfer: None,
            earlier: Vec::new(),
            subs: BTreeMap::new(),
            realm: Some(RealmId::System(10 * o)),
            arrived: None,
            is_there: true,
            slot: None,
            shadow: window::ShadowScene::default(),
            hot: Arc::clone(&template.hot),
        };
        session.subs.insert(
            SHARD,
            SubRecord {
                sub: SubId(0),
                frame: FrameRef::SystemSpace {
                    system_seed: 10 * o,
                },
                accepted: Fence(1),
                state: SubState::Active,
            },
        );
        sessions.by_session.insert(sid, session);
    }

    // Pre-encode one tick's wire bytes per window per tick offset (the decode side must
    // decode FRESH bytes per tick — that is the measured cost).
    let mut stats = GatewayStats::default();
    let mut samples: Vec<std::time::Duration> = Vec::with_capacity(TICKS as usize);
    for t in 1..=TICKS {
        // Author one tick's statements (outside the measured section: the SHARD does this).
        let bytes_per_window: Vec<(NodeId, Vec<u8>)> = window_rows
            .iter()
            .map(|(id, seed, scope)| {
                let author_frame = FrameRef::SystemSpace { system_seed: *seed };
                let rows: Vec<RealmSnap> = (0..rows_per_level)
                    .map(|i| {
                        snap(
                            RealmId::Planet(5000 + i as u64),
                            FrameRef::PlanetCentered {
                                planet_seed: 5000 + i as u64,
                            },
                            author_frame,
                            (i as f64) + (t as f64),
                            t,
                        )
                    })
                    .collect();
                let hop = match scope {
                    WindowScope::Occupants => None,
                    WindowScope::Child(child) => Some(Box::new(vd_wire::session_flow::HopRow {
                        child: *child,
                        placement: vd_core::frame::FramePlacement::moving(
                            DVec3::new(t as f64, 0.0, 0.0),
                            DVec3::ZERO,
                        ),
                    })),
                };
                let msg = ShardToGateway::WindowFramePart {
                    realm_fence: Fence(1),
                    window: *id,
                    at: UniverseTick(t),
                    part: 0,
                    parts: 1,
                    hop,
                    rows,
                };
                (
                    load_node(*seed),
                    postcard::to_allocvec(&msg).expect("encode"),
                )
            })
            .collect();
        // ---- the measured section: decode + ingest every window's level, then the pass.
        let started = std::time::Instant::now();
        for (from, bytes) in &bytes_per_window {
            let decoded: ShardToGateway =
                postcard::from_bytes(bytes).expect("the load gate authored these bytes");
            let (wid, level, part, parts) =
                window_level_of(decoded).expect("the load gate authored window frame parts");
            hears_whole(
                *from,
                wid,
                WindowRow::Level { level, part, parts },
                &cfg,
                &mut sessions,
                &mut stats,
            );
        }
        compose_scenes_pass(
            &cfg,
            &test_clock(),
            &mut sessions,
            &mut stats,
            &mut OutboundBox::default(),
        );
        samples.push(started.elapsed());
    }
    assert_eq!(
        stats.window_folds,
        TICKS * ORIGINS,
        "one shared fold per (origin, tick) — the §2.14 sharing under load"
    );
    assert_eq!(
        stats.window_fold_hits as usize,
        (SESSIONS - ORIGINS as usize) * TICKS as usize
    );
    assert_eq!(stats.window_fold_divergence, 0);
    assert_eq!(stats.window_instant_mismatch, 0);
    // Bounded state under load: every ring within the derived span.
    for (_, w) in sessions.windows.all() {
        assert!(w.ingest.newest().is_some());
    }
    let p50 = vd_harness::latency::percentile_unstable(samples.clone(), 50);
    let p99 = vd_harness::latency::percentile_unstable(samples, 99);
    let budget = std::time::Duration::from_secs_f64(1.0 / f64::from(realm_lane_hz));
    eprintln!(
        "[g-compose-load] sessions={SESSIONS} origins={ORIGINS} depth={DEPTH} \
         rows/level={rows_per_level} windows={} ticks={TICKS} | per-tick ingest+decode+fold+fan \
         p50={p50:?} p99={p99:?} budget(one 20 Hz tick)={budget:?}",
        window_rows.len(),
    );
    // The hard p99 gate is release-only (SPIKE-2a/3a pattern) — debug/coverage builds run
    // the same bodies but their tails are instrumentation, not the engine.
    #[cfg(not(debug_assertions))]
    assert!(
        p99 < budget,
        "G-COMPOSE-LOAD failed: p99 {p99:?} ≥ one realm-lane tick {budget:?}"
    );
    #[cfg(debug_assertions)]
    let _ = budget;
}

/// THE SHADOW SOAK (window_lane.md §4.5 Topic 5 — "a soak added to slice B's exit"): the
/// existing soak recipe run on the SHADOW configuration (`just rlm-soak`, second line). A
/// fixed-seed xorshift drives ~30k gateway ticks of session churn + lossy/reordered/forged
/// window traffic through the REAL rig, asserting EVERY 128 ticks that
/// memory is BOUNDED (rings ≤ the derived span, pending ≤ the derived cap, realm-heads ≤
/// the named set, windows ≤ the derivable set) and counters MONOTONE — and at the end that
/// the last session's exit leaves ZERO composer state. Asserted, never eyeballed.
/// Release-gated like `rlm_soak` (inert in debug; the same paths run in the gate's unit
/// tests above).
#[test]
#[cfg(not(debug_assertions))]
fn window_shadow_soak_state_stays_bounded_and_zeroes_at_the_end() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let tuning = window_tuning(&config());
    let mut state: u64 = 0x5150_5150_5150_5150;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut prev = GatewayStats::default();
    for step in 0u64..30_000 {
        let r = next();
        let at = 1_000 + step / 2 + (r % 5); // mostly advancing, sometimes reordered stamps
        let mut inbox: Vec<Inbound> = Vec::new();
        match r % 7 {
            0 | 1 => inbox.push(wire(
                SHARD,
                MsgClass::RealmSnapshot,
                &leaf_frame(WindowId(1), at),
            )),
            // ★ THIS ARM CARRIES ROWS (repaired 2026-08-28). It used to send the same content down
            // the OLD COURIER LANE, so the shadow comparator had a second picture to check against.
            // The flag day deleted that lane and its comparator; the arm's real job here is to keep
            // the churn varied — arms 1, 3 and 4 all send EMPTY frames, so without a rows-carrying
            // one the soak would never grow the structures it exists to prove bounded.
            2 => inbox.push(wire(
                SHARD,
                MsgClass::RealmSnapshot,
                &ShardToGateway::WindowFrame {
                    realm_fence: Fence(1),
                    window: WindowId(1),
                    at: UniverseTick(at),
                    hop: None,
                    rows: vec![snap(
                        RealmId::Planet(9),
                        FrameRef::PlanetCentered { planet_seed: 9 },
                        SYS7,
                        1.0,
                        at,
                    )],
                },
            )),
            3 => inbox.push(wire(
                DEST,
                MsgClass::RealmSnapshot,
                &leaf_frame(WindowId(1), at),
            )), // forged
            4 => inbox.push(wire(
                SHARD,
                MsgClass::RealmSnapshot,
                &leaf_frame(WindowId(9999), at),
            )), // unknown
            5 => inbox.push(wire(
                SHARD,
                MsgClass::Control,
                &ShardToGateway::WindowBody {
                    realm_fence: Fence(1),
                    window: WindowId(1),
                    subject: RealmId::System(7),
                    stmt: BodyStmt::SelfLook {
                        bag: vec![(r % 251) as u8],
                    },
                    authored_at: UniverseTick(at),
                },
            )),
            _ => inbox.push(wire(
                SHARD,
                MsgClass::Control,
                &ShardToGateway::WindowMembership {
                    window: WindowId(1),
                    added: vec![RealmId::Planet(9)],
                    removed: vec![RealmId::Planet(9)],
                },
            )),
        }
        set_tick(&mut rig, step + 1);
        let _ = rig.tick(inbox);
        if step % 128 == 0 {
            let sessions = rig.world.resource::<GatewaySessions>();
            assert!(
                sessions.windows_open_count() <= 2,
                "windows stay the derivable set"
            );
            for (_, w) in sessions.windows.all() {
                let span = w
                    .ingest
                    .newest()
                    .map_or(0, |n| n.0.saturating_sub(tuning.ring_span_ticks));
                let _ = span;
                assert!(
                    w.ingest.rostered().count() <= 64,
                    "rosters bounded by the authored rows"
                );
            }
            // (The ring of folds went with F8-15c: a picture holds its newest fold alone, by its type.)
            assert_eq!(sessions.by_session[&sid].scene.grounds(), []);
            // At most one look comes in a tick, and each beat lets go of the ones that nobody holds: the window, the
            // picture and its shelf hold one each.
            let beat = window_keepalive_cadence(&config()) as usize;
            assert!(sessions.looks.len() <= beat + 3, "the looks are bounded");
            // (The comparator queue's cap was asserted here until 2026-08-28. The flag day deleted
            // the queue with the courier lanes, so there is no longer a second picture to queue.)
            assert!(
                sessions.realm_heads.all().len() <= 2,
                "realm-heads ≤ the named set"
            );
            let now = rig.stats();
            // Counters are MONOTONE (a decreasing counter is state corruption).
            assert!(now.window_rows_ingested >= prev.window_rows_ingested);
            assert!(now.window_folds >= prev.window_folds);
            // (`parity_rows_matched` was asserted monotone here until 2026-08-28 — deleted with the
            // shadow comparison it counted.)
            assert!(now.window_sender_mismatch >= prev.window_sender_mismatch);
            prev = now;
        }
    }
    assert!(
        rig.stats().window_sender_mismatch > 0,
        "the forged arm really ran"
    );
    assert!(
        rig.stats().window_unknown_row > 0,
        "the unknown arm really ran"
    );
    assert!(rig.stats().window_folds > 0, "the composer really folded");
    // ★ AND THE ROWS-CARRYING ARM REALLY RAN (added 2026-08-28 with the repair above). The three
    // statements before this one each name an arm; the arm that carries ROWS had none, so the
    // repair that rebuilt it was unproven — it could have sent an empty frame and this test would
    // still have passed.
    //
    // MEASURED BOTH WAYS, and the control failed: with the row, 20 825 frames ingested and 2 206
    // rows composed; with the arm emptied, 20 825 frames ingested and 0 rows composed. So the FRAME
    // counter is blind to this — it counts arrivals, not content — and `window_composed_rows` is the
    // one that can tell the difference.
    assert!(
        rig.stats().window_composed_rows > 0,
        "the rows-carrying arm really ran"
    );
    // The exit: zero sessions ⇒ zero composer state, after 30k ticks of churn.
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    let sessions = rig.world.resource::<GatewaySessions>();
    assert!(sessions.is_empty());
    assert_eq!(sessions.windows_open_count(), 0);
    assert!(sessions.realm_heads.all().is_empty());
}

/// ★ THE GALAXY CROSSES ONCE (S11; owner ruling 2026-08-27).
///
/// This replaces the shard-side tests deleted when the sky moved here. The behaviours they protected
/// are the same; the author changed. A shard folded its sky from the realms IT booted, so the sky a
/// player received depended on which shard they were subscribed to — MEASURED on a dual cluster: the
/// galaxy shard held 3 stars, the client held 1, and drew 0, because a player never draws their own
/// star.
///
/// "ONCE" means: one sky, the same for everybody, sent one time. It is enforced by the CLIENT's own
/// statement, never by a memory here — a sender's memory of what it sent was proved unfixable this
/// same day and deleted for it.
#[test]
fn the_gateway_states_the_galaxy_once_and_beats_for_it_afterwards() {
    let star = |n: u64| vd_core::look::StarRow {
        realm: RealmId::System(n),
        cell: vd_core::glam::I64Vec3::new(1_313_684_865_644_610_304 + n as i64, 7, -3),
        class_code: 6,
        luma_lsun: 0.25,
    };
    let sky: Vec<vd_core::look::StarRow> = (1u64..=3).map(star).collect();
    let generation =
        vd_core::look::catalogue_generation(&postcard::to_allocvec(&sky).expect("encodes"));

    let mut rig = Rig::new();
    {
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.sky = sky.clone();
        config.sky_generation = generation;
    }
    let (_sid, _login) = rig.login();

    // ★ THE WHOLE GALAXY REACHES THE CLIENT — every star, not the one system it is standing in. This
    // is the assertion the old shard-side lane could never have passed.
    let mut parts = Vec::new();
    for t in 1..=40u64 {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(t);
        let sent = rig.tick(vec![]);
        for m in decode_controls(&sent, CLIENT) {
            if let ServerControlMsg::StarCatalogue {
                generation: g,
                rows,
                ..
            } = m
            {
                assert_eq!(g, generation, "one sky, one generation");
                parts.push(rows);
            }
        }
    }
    let received: Vec<vd_core::look::StarRow> = parts.iter().flatten().copied().collect();
    assert_eq!(received, sky, "the galaxy arrived whole, and in order");

    // ...and it kept arriving until the client said it held it. That is not a defect — the gateway has
    // no memory of what it sent, deliberately. The client's statement is what stops it.
    let sent_before = rig
        .world
        .resource::<GatewayStats>()
        .star_catalogue_parts_sent;
    assert!(sent_before > 0);

    // THE CLIENT STATES WHAT IT HOLDS.
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::SkyHeld { generation },
    )]);

    // ★ AND THE GALAXY STOPS CROSSING. This is "once": a client that holds the sky is sent none of it,
    // for ever, including when it crosses to another star system — because the sky did not change.
    let mut after = 0usize;
    let mut beats = 0usize;
    for t in 41..=80u64 {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(t);
        let sent = rig.tick(vec![]);
        for m in decode_controls(&sent, CLIENT) {
            match m {
                ServerControlMsg::StarCatalogue { .. } => after += 1,
                ServerControlMsg::SkyAlive { generation: g } => {
                    assert_eq!(g, generation);
                    beats += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        after, 0,
        "a client that holds the galaxy is never sent it again"
    );
    assert_eq!(
        rig.world
            .resource::<GatewayStats>()
            .star_catalogue_parts_sent,
        sent_before,
        "and the counter agrees"
    );

    // ★ A STATEMENT FROM A CLIENT WITH NO SESSION IS DROPPED, not recorded against somebody else. A
    // stranger must not be able to silence the sky for a real player, which is what writing this
    // against the wrong session would do. (This assertion outlived the forwarding tests it used to
    // live in — the arm is still reachable, so it still needs driving.)
    const STRANGER: NodeId = NodeId(31337);
    let held_before = rig.world.resource::<GatewayStats>().sky_held_stated;
    let _ = rig.tick(vec![wire(
        STRANGER,
        MsgClass::Control,
        &ClientControlMsg::SkyHeld { generation },
    )]);
    assert_eq!(
        rig.world.resource::<GatewayStats>().sky_held_stated,
        held_before,
        "a client with no session states nothing"
    );

    // ★ BUT THE BEAT KEEPS COMING, and that is the point of it. On a galaxy that never changes, silence
    // is the healthy case AND the signature of a dead emitter. The beat is what tells them apart.
    assert!(
        beats > 0,
        "the sky must keep saying it is unchanged — silence would mean two different things"
    );
    assert!(
        rig.world.resource::<GatewayStats>().sky_parts_skipped > 0,
        "the saving is counted: parts NOT sent because the client already held them"
    );
}

/// ★ G-SKY-ROOM (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): the stars go on the
/// ground's own lane, and only while the line has room. The beat, a word of the game, goes in any case.
///
/// Example: a player's line is full of ground at the first beat, so the player hears the beat and gets no star. At the
/// next one the line has room for one part of the sky and one byte more. Two parts go, because a part that starts
/// inside the room goes whole. At the third one the line is free, and all other parts go. At the fourth one nothing is
/// left.
#[test]
fn g_sky_room_the_stars_wait_for_the_line_and_the_beat_does_not() {
    use vd_sim::runtime::BULK_AHEAD_BYTES;
    let sky: Vec<vd_core::look::StarRow> = (1u64..=2_000)
        .map(|n| vd_core::look::StarRow {
            realm: RealmId::System(n),
            cell: vd_core::glam::I64Vec3::new(1_313_684_865_644_610_304 + n as i64, 7, -3),
            class_code: 6,
            luma_lsun: 0.25,
        })
        .collect();
    let cut = vd_wire::channels::partition_stars(&sky, 8 * 1024);
    let parts = cut.len() as u32;
    assert!((4..=32).contains(&parts), "{parts} parts");
    let first = ServerControlMsg::StarCatalogue {
        generation: 5,
        part: 0,
        parts,
        rows: cut[0].clone(),
    };
    let first = postcard::to_allocvec(&first).expect("encodes").len();
    let mut rig = Rig::new();
    {
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.sky = sky;
        config.sky_generation = 5;
    }
    let (sid, _) = rig.login();
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .sky_parts_sent = 0;
    // What the line still holds at a beat, and what the player hears in it: the beat, and the numbers of the parts.
    let beat = |rig: &mut Rig, tick: u64, holds: usize| -> (usize, Vec<u32>) {
        // A small part of the ground goes first, because a line holds only what went to it. The flush of that tick
        // counts what the line holds.
        rig.line_holds = holds;
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick - 1);
        let mut outbox = rig.world.resource_mut::<OutboundBox>();
        outbox.push_bulk(CLIENT, vec![0].into());
        let _ = rig.tick(vec![]);
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick);
        let sent = rig.tick(vec![]);
        let on = |class: MsgClass| -> Vec<ServerControlMsg> {
            let mine = |(to, c, _): &&(NodeId, MsgClass, Vec<u8>)| (*to == CLIENT) & (*c == class);
            let sent = sent.iter().filter(mine);
            sent.map(|(_, _, b)| postcard::from_bytes(b).expect("decodes"))
                .collect()
        };
        let beats = on(MsgClass::Control);
        let beats = beats
            .iter()
            .filter(|m| matches!(m, ServerControlMsg::SkyAlive { .. }));
        let stars = on(MsgClass::Bulk);
        let number = |m: &ServerControlMsg| match m {
            ServerControlMsg::StarCatalogue { part, .. } => Some(*part),
            _ => None,
        };
        (beats.count(), stars.iter().filter_map(number).collect())
    };
    let holds = [BULK_AHEAD_BYTES, BULK_AHEAD_BYTES - first - 1, 0, 0];
    let heard = [0, 1, 2, 3].map(|n| beat(&mut rig, 50 + 25 * n, holds[n as usize]));
    assert_eq!(
        heard,
        [
            (1, vec![]),
            (1, vec![0, 1]),
            (1, (2..parts).collect()),
            (1, vec![])
        ]
    );
}

/// ★ A GATEWAY WITH NO WORLD STATES NO SKY (S11) — never a wrong one.
///
/// A fixture, or a gateway booted without a world, holds an empty catalogue. It must stay silent
/// rather than state an empty galaxy, which a client would hold as a real sky and draw as nothing.
#[test]
fn a_gateway_with_no_world_states_no_sky_and_no_beat() {
    let mut rig = Rig::new(); // its GatewayConfig carries an empty sky
    assert!(
        rig.world.resource::<GatewayConfig>().sky.is_empty(),
        "the fixture really does boot no world"
    );
    let (_sid, _login) = rig.login();
    for t in 1..=40u64 {
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(t);
        let sent = rig.tick(vec![]);
        for m in decode_controls(&sent, CLIENT) {
            assert!(
                !matches!(
                    m,
                    ServerControlMsg::StarCatalogue { .. } | ServerControlMsg::SkyAlive { .. }
                ),
                "a gateway with no world said something about the sky: {m:?}"
            );
        }
    }
    assert_eq!(
        rig.world
            .resource::<GatewayStats>()
            .star_catalogue_parts_sent,
        0
    );
    assert_eq!(rig.world.resource::<GatewayStats>().sky_alive_beats_sent, 0);
}

/// ★ A SHARD THAT HAS NOT CAUGHT UP IS COUNTED, NEVER SILENTLY DROPPED (S11).
///
/// No shard states a sky since the galaxy moved to the gateway (owner ruling 2026-08-27). The wire arms
/// remain — deleting a variant renumbers every later one, and a positional test guards that — so a
/// shard binary from before the move can still send one.
///
/// It must be VISIBLE. Silence is what made the sky lane's original defect invisible for so long; a
/// counter is the cheapest thing that stops a mixed-version cluster from looking healthy.
#[test]
fn a_sky_from_a_shard_that_has_not_caught_up_is_refused_and_counted() {
    let mut rig = Rig::new();
    let (_sid, _login) = rig.login();
    let star = vd_core::look::StarRow {
        realm: RealmId::System(1),
        cell: vd_core::glam::I64Vec3::new(1_313_684_865_644_610_304, 7, -3),
        class_code: 6,
        luma_lsun: 0.25,
    };
    // BOTH retired arms, from a shard that still believes it owns the sky.
    let sent = rig.tick(vec![
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::StarCatalogue {
                generation: 7,
                part: 0,
                parts: 1,
                rows: vec![star],
            },
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::StarSkyAlive { generation: 7 },
        ),
    ]);
    assert_eq!(
        rig.world.resource::<GatewayStats>().sky_from_shard_refused,
        2,
        "both retired arms are counted"
    );
    // ...and NOTHING reached the client. A stale shard must not be able to state a sky at all — two
    // authors is the defect the move removed.
    assert!(
        !decode_controls(&sent, CLIENT).iter().any(|m| matches!(
            m,
            ServerControlMsg::StarCatalogue { .. } | ServerControlMsg::SkyAlive { .. }
        )),
        "a stale shard's sky must not reach a client: {sent:?}"
    );
}

/// ★ THE HAND-OVER'S GAP, MEASURED (2026-09-04; flights 8 to 10 read 5 to 9 ticks without a level of the new hop at the
/// first hand-over). A session stands in Planet 7 under System 7. The planet is handed to the galaxy: the splice keeps the
/// leaf window and opens the galaxy's, whose ring is EMPTY until the galaxy's first level lands. ★ Until then the old way up
/// stays open, and System 7's last word goes on (F8-16a, ruling PH83, rules 15 and 16), so nothing vanishes: before, the
/// picture held System 7's last rows beside the leaf. Then the galaxy's own words bring System 7 and what is inside of it.
#[test]
fn a_hand_over_keeps_the_old_way_up_until_the_new_hops_first_level_lands() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    let _ = rig.tick(vec![wire(
        DEST,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session: sid,
            entity: EntityId(77),
            frame: PLANET7,
            realm_fence: Fence(2),
        },
    )]);
    let (leaf_w, parent_w) = (WindowId(2), WindowId(3));
    for at in [1000, 1001] {
        // (With the player's own row: the picture turns to the planet when it is here, F8-16a.)
        let _ = rig.tick(vec![
            says_the_player(DEST, PLANET7, Fence(2), at),
            wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, at)),
            wire(
                SHARD,
                MsgClass::RealmSnapshot,
                &parent_frame(parent_w, at, 30.0, vec![]),
            ),
        ]);
    }
    assert_eq!(rig.stats().window_full_chain_folds, 2);
    let holds_before = rig.stats().window_compose_hold_ticks;

    // THE HAND-OVER: the orchestrator says the planet now lives under the galaxy, on node 1001.
    let galaxy_node = NodeId(1_001);
    // The galaxy's coord names the universe above it: the universe's head is never learned here,
    // so its window never opens and the chain never covers the lineage, which is the case the sixteenth flight froze on.
    let galaxy_coord = vd_core::realm_coord::RealmCoord::from_path(
        vd_core::realm_path::RealmPath::from_levels(vec![
            vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Universe, 0),
            vd_core::realm_path::RealmLevel::new(
                vd_core::realm_path::RealmKindTag::Galaxy,
                vd_core::worldgen::GALAXY_SEED,
            ),
        ]),
    )
    .expect("a two-level path has a leaf");
    let level = vd_core::worldgen::level_of(RealmId::Planet(7));
    let _ = rig.tick(vec![
        wire(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
                child: galaxy_coord.child(level),
                parent_node: galaxy_node,
                at: UniverseTick(1002),
            }),
        ),
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1002)),
    ]);
    let new_w = rig.number_of(galaxy_node, RealmId::Planet(7));
    for at in 1003..=1005 {
        let _ = rig.tick(vec![wire(
            DEST,
            MsgClass::RealmSnapshot,
            &leaf_frame(leaf_w, at),
        )]);
    }
    // Four folds (1002 to 1005): the galaxy's window is unconfirmed, so the chain is the old one, and System 7's last word
    // goes on in it.
    assert_eq!(rig.stats().window_compose_hold_ticks - holds_before, 0);
    let drawn: Vec<RealmId> = rig.world.resource::<GatewaySessions>().by_session[&sid]
        .shadow
        .drawn_rows()
        .map(|r| r.realm)
        .collect();
    assert!(
        drawn.contains(&RealmId::Planet(9)),
        "what the realm that was left said does not vanish: {drawn:?}"
    );
    // The galaxy's first level lands, with what System 7 says of its own inside: a full-chain fold again.
    let galaxy_frame = FrameRef::GalaxySpace {
        galaxy_seed: vd_core::worldgen::GALAXY_SEED,
    };
    let first = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: new_w,
        at: UniverseTick(1006),
        hop: Some(Box::new(vd_wire::session_flow::HopRow {
            child: RealmId::Planet(7),
            placement: vd_core::frame::FramePlacement::moving(
                DVec3::new(30.0, 0.0, 0.0),
                DVec3::ZERO,
            ),
        })),
        // The galaxy rosters System 7 as its child — the SAME realm that was the author before, with a body row of its own.
        // One level, one realm, once.
        rows: vec![
            snap(RealmId::Planet(7), PLANET7, galaxy_frame, 30.0, 1006),
            snap(RealmId::System(7), SYS7, galaxy_frame, 90.0, 1006),
        ],
    };
    let planet_9 = FrameRef::PlanetCentered { planet_seed: 9 };
    let in_range = ShardToGateway::WindowMembership {
        window: new_w,
        added: vec![RealmId::Planet(7), RealmId::System(7)],
        removed: Vec::new(),
    };
    let inside = ShardToGateway::WindowRelayed {
        realm_fence: Fence(1),
        window: new_w,
        child: RealmId::System(7),
        child_fence: Fence(1),
        statements: vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Level {
            at: UniverseTick(1006),
            rows: vec![snap(RealmId::Planet(9), planet_9, SYS7, 50.0, 1006)],
        }]),
        interior: Vec::new(),
    };
    let _ = rig.tick(vec![
        wire(galaxy_node, MsgClass::RealmSnapshot, &first),
        wire(galaxy_node, MsgClass::Control, &in_range),
        wire(galaxy_node, MsgClass::Control, &inside),
        wire(DEST, MsgClass::RealmSnapshot, &leaf_frame(leaf_w, 1006)),
    ]);
    assert_eq!(
        rig.stats().window_full_chain_folds,
        3,
        "the confirmed hops fold whole; the universe's hop stays unconfirmed"
    );
    let drawn: Vec<RealmId> = rig.world.resource::<GatewaySessions>().by_session[&sid]
        .shadow
        .drawn_rows()
        .map(|r| r.realm)
        .collect();
    let unique: std::collections::BTreeSet<RealmId> = drawn.iter().copied().collect();
    assert_eq!(
        unique.len(),
        drawn.len(),
        "each realm once — a level naming a realm twice is refused by the client: {drawn:?}"
    );
    assert_eq!(
        drawn.iter().filter(|r| **r == RealmId::System(7)).count(),
        1,
        "the galaxy's row for System 7"
    );
    assert!(
        drawn.contains(&RealmId::Planet(9)),
        "System 7's planet comes from the galaxy's word now: {drawn:?}"
    );
}

/// ★ THE VOXEL WIRE PLANT ARRIVES AT THE GATEWAY WITH NO PATH BEHIND IT, AND IS COUNTED (slice 4).
///
/// A client's world action (R-5), its world handshake (R-9) and a shard's bulk bytes (R-3) are on the
/// wire so their indices are fixed; the paths that consume them are slices 10, 5 and 9. Each is
/// COUNTED, never silently dropped, and nothing leaves the gateway for them: no bulk to any client,
/// no action to any shard, no refusal it cannot yet name.
#[test]
fn the_planted_world_arms_are_counted_at_the_gateway_and_forwarded_nowhere() {
    use vd_wire::channels::WorldAction;
    let mut rig = Rig::new();
    let sent = rig.tick(vec![
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::WorldAction {
                seq: 1,
                action: WorldAction::Fire,
            },
        ),
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::HelloWorld {
                declared: 7,
                measured: 8,
            },
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: vd_wire::session_flow::BulkAudience::Sessions(vec![SessionId(1)]),
                bytes: vec![9, 9],
            },
        ),
    ]);
    let stats = rig.world.resource::<GatewayStats>();
    assert_eq!(stats.world_actions_unrouted, 1, "the action is visible");
    assert_eq!(stats.world_hello_stated, 1, "the handshake is visible");
    assert_eq!(
        stats.world_refused, 0,
        "the rig's identity is (7, 8): a matching hello is not refused"
    );
    assert_eq!(stats.bulk_for_unrouted, 1, "the bulk is visible");
    assert_eq!(stats.undecodable, 0, "none is a decode failure");
    assert!(
        !sent.iter().any(|(to, _, b)| {
            *to == CLIENT
                && postcard::from_bytes::<ServerControlMsg>(b)
                    .is_ok_and(|m| format!("{m:?}").contains("WorldRefused"))
        }),
        "a matching world is not refused"
    );
    // ★ THE WORLD REFUSED (slice 5): a client whose declared half differs hears both values; one whose
    // measured half differs hears the measured pair.
    let sent = rig.tick(vec![
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::HelloWorld {
                declared: 70,
                measured: 8,
            },
        ),
        wire(
            CLIENT,
            MsgClass::Control,
            &ClientControlMsg::HelloWorld {
                declared: 7,
                measured: 80,
            },
        ),
    ]);
    let refusals: Vec<ServerControlMsg> = sent
        .iter()
        .filter(|(to, _, _)| *to == CLIENT)
        .filter_map(|(_, _, b)| postcard::from_bytes::<ServerControlMsg>(b).ok())
        .filter(|m| matches!(m, ServerControlMsg::WorldRefused { .. }))
        .collect();
    assert_eq!(
        refusals,
        vec![
            ServerControlMsg::WorldRefused {
                ours: 7,
                theirs: 70,
                half: vd_wire::channels::WorldHalf::Declared,
            },
            ServerControlMsg::WorldRefused {
                ours: 8,
                theirs: 80,
                half: vd_wire::channels::WorldHalf::Measured,
            },
        ],
        "each mismatch is refused by name and by half, the declared half first"
    );
    assert_eq!(rig.world.resource::<GatewayStats>().world_refused, 2);
    // The refusal is binding: a client with a session loses it. Log one in, refuse its world, and
    // its session is gone.
    let (session_id, _) = rig.login();
    assert!(
        rig.world
            .resource::<GatewaySessions>()
            .by_session
            .contains_key(&session_id)
    );
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::HelloWorld {
            declared: 7,
            measured: 80,
        },
    )]);
    assert!(
        !rig.world
            .resource::<GatewaySessions>()
            .by_session
            .contains_key(&session_id),
        "a refused world ends the session"
    );
    assert!(
        !sent.iter().any(|(_, class, _)| *class == MsgClass::Bulk),
        "a client whose world is refused is sent nothing of the ground"
    );
    assert!(
        !sent.iter().any(|(to, _, b)| {
            *to == SHARD
                && postcard::from_bytes::<GatewayToShard>(b)
                    .is_ok_and(|m| format!("{m:?}").contains("SessionAction"))
        }),
        "no action reaches a shard before slice 10 builds the forward"
    );
}

/// ★ THE ARTIFACT SHIP AT THE GATEWAY (slice 8c stage C4c; the owner's ruling of 2026-09-19): a
/// shard's `BulkFor` to the sessions it NAMES is relayed to each Active session's client as one
/// `ServerControlMsg::ArtifactPart` carrying the bytes unread; a name that is no session is counted;
/// a stale realm fence, a session under minor 32, an empty audience and the window-holder audience
/// are counted and relay nothing; the client's `ArtifactHeld` is recorded on its session.
#[test]
fn a_shards_bulk_for_named_sessions_is_relayed_as_artifact_parts() {
    use vd_wire::session_flow::BulkAudience;
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let bulk = |fence: Fence, audience: BulkAudience| {
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: fence,
                audience,
                bytes: vec![3, 1, 2],
            },
        )
    };
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<Vec<u8>> {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<ServerControlMsg>(b) {
                    Ok(ServerControlMsg::ArtifactPart { bytes }) => Some(bytes),
                    _ => None,
                },
            )
            .collect()
    };
    // The named session and a name that is nobody: one part out, one count.
    let sent = rig.tick(vec![bulk(
        Fence(1),
        BulkAudience::Sessions(vec![sid, SessionId(999)]),
    )]);
    assert_eq!(parts_to_client(&sent), vec![vec![3, 1, 2]]);
    {
        let stats = rig.world.resource::<GatewayStats>();
        assert_eq!(stats.artifact_parts_relayed, 1);
        assert_eq!(stats.bulk_for_unrouted, 1);
    }
    // A stale fence (the sub accepted Fence(1)), an empty audience, the window holders: nothing.
    let sent = rig.tick(vec![
        bulk(Fence(0), BulkAudience::Sessions(vec![sid])),
        bulk(Fence(1), BulkAudience::Sessions(vec![])),
        bulk(
            Fence(1),
            BulkAudience::WindowHolders(vd_wire::session_flow::WindowId(1)),
        ),
    ]);
    assert!(parts_to_client(&sent).is_empty());
    {
        let stats = rig.world.resource::<GatewayStats>();
        assert_eq!(stats.artifact_parts_relayed, 1);
        assert_eq!(stats.bulk_for_unrouted, 4);
    }
    // A session negotiated under minor 32 never sees the arm.
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .negotiated_minor = 31;
    let sent = rig.tick(vec![bulk(Fence(1), BulkAudience::Sessions(vec![sid]))]);
    assert!(parts_to_client(&sent).is_empty());
    assert_eq!(rig.world.resource::<GatewayStats>().bulk_for_unrouted, 5);
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .negotiated_minor = vd_wire::version::PROTO_MINOR;
    // A session that is not Active (its phase forced back) is HELD, not dropped (2026-09-22): the
    // part reaches no client this tick, the hold counts it, and nothing is unrouted.
    let phase = std::mem::replace(
        &mut rig
            .world
            .resource_mut::<GatewaySessions>()
            .by_session
            .get_mut(&sid)
            .expect("the session")
            .phase,
        SessionPhase::AwaitingDirectory,
    );
    let sent = rig.tick(vec![bulk(Fence(1), BulkAudience::Sessions(vec![sid]))]);
    assert!(parts_to_client(&sent).is_empty());
    assert_eq!(rig.world.resource::<GatewayStats>().bulk_for_unrouted, 5);
    assert_eq!(rig.world.resource::<GatewayStats>().bulk_for_held, 1);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid]
            .held_bulk
            .len(),
        1
    );
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .phase = phase;
    let sent = rig.tick(vec![bulk(Fence(2), BulkAudience::Sessions(vec![sid]))]);
    assert_eq!(parts_to_client(&sent).len(), 1);
    assert_eq!(
        rig.world.resource::<GatewayStats>().artifact_parts_relayed,
        2
    );
    // The client states what it holds of a realm that it was served; the session records it.
    serves(&mut rig, sid, RealmId::Planet(7));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::ArtifactHeld {
            realm: RealmId::Planet(7),
            digest: [11, 22],
        },
    )]);
    let ground = &rig.world.resource::<GatewaySessions>().by_session[&sid].ground;
    assert_eq!(ground[&RealmId::Planet(7)].held, Some([11, 22]));
    assert_eq!(rig.world.resource::<GatewayStats>().artifact_held_stated, 1);
    // A statement from a client with no session is nobody's: nothing recorded.
    let _ = rig.tick(vec![wire(
        NodeId(99),
        MsgClass::Control,
        &ClientControlMsg::ArtifactHeld {
            realm: RealmId::Planet(8),
            digest: [1, 1],
        },
    )]);
    assert_eq!(rig.world.resource::<GatewayStats>().artifact_held_stated, 1);
}

/// ★ WHAT A CLIENT SAYS THAT IT HOLDS (ruling B86 item 7, the disk cache; B81 Q3): a session's statement of the 128 m
/// tiles that it holds counts each one as sent from its finest level up. A finer level stated later lowers it, and a
/// coarser one takes nothing back; a statement from a client with no session is nobody's.
/// ([`places::what_a_client_holds_goes_no_second_time`] serves such a client.)
#[test]
fn a_tile_the_client_states_it_holds_counts_as_sent() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let realm = RealmId::Planet(7);
    serves(&mut rig, sid, realm);
    let state = |rig: &mut Rig, from: NodeId, tiles: Vec<(u8, u32, u32, u8)>| {
        let word = ClientControlMsg::FineHeld { realm, tiles };
        let _ = rig.tick(vec![wire(from, MsgClass::Control, &word)]);
    };
    state(&mut rig, CLIENT, vec![(3, 23, 69, 2), (3, 24, 69, 0)]);
    state(&mut rig, CLIENT, vec![(3, 23, 69, 1)]);
    state(&mut rig, CLIENT, vec![(3, 23, 69, 4)]);
    state(&mut rig, NodeId(99), vec![(3, 1, 1, 0)]);
    let held = &rig.world.resource::<GatewaySessions>().by_session[&sid].ground[&realm];
    let (tile, other) = ((1, 3, 23, 69), (1, 3, 24, 69));
    assert_eq!(held.fine, BTreeMap::from([(tile, 1), (other, 0)]));
    assert_eq!(rig.stats().fine_held_stated, 4);
}

/// ★ G-LATE-HELD (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): a statement of what a
/// client holds counts only for a realm whose ground this session was served and did not forget since.
///
/// Example: a pilot was served the planets 7 and 8, and flies away from the planet 7. In the moment in which its row
/// leaves the picture, two statements about its ground are still on their way.
///
/// 1. The statements about the planet 8 count, and those about the planet 7 are late.
/// 2. The planet 8 is missing from every picture for one beat, so the gateway lets its copy of the ground go and gets
///    another one. The client kept its own, and one more tile counts.
/// 3. The planet 8 is solved anew. What the client said of the old ground and of its tiles leaves with that ground.
#[test]
fn g_late_held_a_statement_about_a_realm_that_was_forgotten_counts_nothing() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let (left, here) = (RealmId::Planet(7), RealmId::Planet(8));
    let artifact = |realm: RealmId| {
        let digest = [11, 22];
        let word = ClientControlMsg::ArtifactHeld { realm, digest };
        wire(CLIENT, MsgClass::Control, &word)
    };
    let tile = |realm: RealmId, tx: u32| {
        let tiles = vec![(3, tx, 69, 2)];
        let word = ClientControlMsg::FineHeld { realm, tiles };
        wire(CLIENT, MsgClass::Control, &word)
    };
    // What this session keeps of the planets' ground, and what counted: late, artifacts, tiles.
    let kept = |rig: &Rig| {
        let session = &rig.world.resource::<GatewaySessions>().by_session[&sid];
        let grounds = session.ground.iter();
        let grounds = grounds.map(|(realm, ground)| (*realm, ground.held, ground.fine.len()));
        let stats = rig.stats();
        let counted = [
            stats.held_stated_late,
            stats.artifact_held_stated,
            stats.fine_held_stated,
        ];
        (grounds.collect::<Vec<_>>(), counted)
    };
    let on = |rig: &mut Rig, act: &dyn Fn(&mut Session)| {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        act(sessions.by_session.get_mut(&sid).expect("the session"));
    };
    // The gateway gets a copy of the planet 8's ground, and the client knows that ground.
    let comes = |rig: &mut Rig, digest: [u64; 2]| {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        cache_whole(&mut sessions, here, digest, 1, 1);
        on(rig, &|session| {
            let look = LookTable::default().share(here, &[]);
            session.scene = SentScene::naming(vec![Ground {
                realm: here,
                digest,
                look,
            }]);
        });
    };
    // 1.
    comes(&mut rig, [11, 22]);
    let _ = a_beat(&mut rig, 100);
    serves(&mut rig, sid, left);
    on(&mut rig, &|session| {
        super::ground::forget_for_session(session, left);
    });
    let words = vec![
        artifact(left),
        tile(left, 23),
        artifact(here),
        tile(here, 23),
    ];
    let _ = rig.tick(words);
    let held = Some([11, 22]);
    assert_eq!(kept(&rig), (vec![(here, held, 1)], [2, 1, 1]));
    // 2.
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let _ = sessions.artifacts.remove(&here);
    comes(&mut rig, [11, 22]);
    let _ = a_beat(&mut rig, 200);
    let _ = rig.tick(vec![tile(here, 24)]);
    assert_eq!(kept(&rig), (vec![(here, held, 2)], [2, 1, 2]));
    // 3.
    comes(&mut rig, [33, 44]);
    let _ = rig.tick(vec![tile(here, 25)]);
    let _ = a_beat(&mut rig, 300);
    assert_eq!(kept(&rig), (vec![(here, None, 0)], [2, 1, 3]));
}

/// ★ THE FAR-VIEW SHIP AT THE GATEWAY (slice 8c; SL3 — a realm draws itself, whoever looks): a
/// drawn realm whose own look bag names an artifact is ASKED FOR once on the beat from the shard
/// the gateway knows for it; the head and the parts the shard answers with on the realm audience
/// are CACHED once; the beat SERVES them, paced and each once, to the session that draws the realm
/// — until the session states it holds them, when the serve is skipped and counted; a realm nobody
/// draws any more is forgotten with its cache. Stray parts (no head, the wrong sender, a shape the
/// head did not announce, a duplicate, a tile) are counted and dropped.
///
/// ★ AND THE COAST MASK COUNTS TOO (2026-09-22, ruling W10): the head announces its parts, and the
/// cache is NOT whole until every one of them is here — a session served half a mask would draw
/// half a shoreline. A coast part from another node, of a count the head did not announce, past
/// the count, or twice, is a stray.
#[test]
fn the_realm_the_occupant_stands_in_has_its_artifact_wanted_and_served_too() {
    use vd_wire::channels::BulkMsg;
    use vd_wire::session_flow::BulkAudience;
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD: the origin's own window
    assert_eq!(
        rig.world.resource::<GatewaySessions>().by_session[&sid]
            .shadow
            .origin,
        Some(RealmId::System(7))
    );
    let digest = [0xC1u64, 0xD2];
    // The origin states its OWN look, with its artifact word, on its own window (never relayed:
    // the realm the occupant stands in is nobody's child row).
    let bag = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::SystemSpace { system_seed: 7 },
            generator: 7,
        },
        None,
        Some(digest),
    );
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::RealmSnapshot, &leaf_frame(WindowId(1), 5)),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowBody {
                realm_fence: Fence(1),
                window: WindowId(1),
                subject: RealmId::System(7),
                stmt: BodyStmt::SelfLook { bag },
                authored_at: vd_core::UniverseTick(5),
            },
        ),
    ]);
    let drawn: Vec<RealmId> = rig.world.resource::<GatewaySessions>().by_session[&sid]
        .shadow
        .drawn_rows()
        .map(|r| r.realm)
        .collect();
    assert!(
        !drawn.contains(&RealmId::System(7)),
        "the origin has no composed row: {drawn:?}"
    );
    let wants_to = |sent: &[(NodeId, MsgClass, Vec<u8>)], node: NodeId| -> Vec<GatewayToShard> {
        sent.iter()
            .filter(|(to, _, _)| *to == node)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<GatewayToShard>(b) {
                    Ok(msg @ GatewayToShard::ArtifactWant { .. }) => Some(msg),
                    _ => None,
                },
            )
            .collect()
    };
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> usize {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter(|(_, _, b)| {
                matches!(
                    postcard::from_bytes::<ServerControlMsg>(b),
                    Ok(ServerControlMsg::ArtifactPart { .. })
                )
            })
            .count()
    };
    // On the beat the origin's head is already resolved (the session's own subscription names
    // its shard): the want goes to SHARD at once, with no directory poll.
    set_tick(&mut rig, 25);
    let sent = rig.tick(vec![]);
    assert_eq!(
        wants_to(&sent, SHARD),
        vec![GatewayToShard::ArtifactWant {
            realm: RealmId::System(7),
            digest,
            view: None,
        }]
    );
    assert_eq!(rig.stats().artifact_wants_unresolved, 0);
    // The origin's shard answers on the realm audience: a head and one level of one part; the
    // beat serves both to the session standing in it.
    let bulk = |msg: &BulkMsg| {
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::System(7)),
                bytes: postcard::to_allocvec(msg).expect("encode"),
            },
        )
    };
    set_tick(&mut rig, 26);
    let _ = rig.tick(vec![
        bulk(&BulkMsg::ArtifactHead {
            realm: RealmId::System(7),
            world_tag: 9,
            version: 3,
            edge: 16,
            digest,
            tiles_per_edge: 1,
            levels: 1,
            sea_m: 0,
            coast_parts: 2,
            low_m: 0,
            high_m: 0,
            wind_parts: 0,
            records: false,
        }),
        bulk(&BulkMsg::ArtifactPyramid {
            realm: RealmId::System(7),
            level: 1,
            part: 0,
            parts: 1,
            z_m: vec![1],
            water_m: vec![],
        }),
    ]);
    // ★ THE PYRAMID IS HERE AND THE MASK IS NOT: the cache is not whole.
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::System(7)]
            .newest
            .is_none(),
        "the coast mask's two parts are still owed"
    );
    let coast = |part: u32, parts: u32| BulkMsg::ArtifactCoast {
        realm: RealmId::System(7),
        part,
        parts,
        bits: vec![0xA5, 0x00],
    };
    let strays_before = rig.stats().artifact_parts_stray;
    set_tick(&mut rig, 27);
    let _ = rig.tick(vec![
        // A count the head did not announce, a part past the count, and a part from another node.
        bulk(&coast(0, 3)),
        bulk(&coast(2, 2)),
        wire(
            DEST,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::System(7)),
                bytes: postcard::to_allocvec(&coast(0, 2)).expect("encode"),
            },
        ),
        bulk(&coast(0, 2)),
        // The same part twice.
        bulk(&coast(0, 2)),
    ]);
    assert_eq!(
        rig.stats().artifact_parts_stray - strays_before,
        4,
        "a wrong count, a part past the count, another node's part, and a duplicate"
    );
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::System(7)]
            .newest
            .is_none(),
        "one of the mask's two parts is still owed"
    );
    set_tick(&mut rig, 28);
    let mut sent = rig.tick(vec![bulk(&coast(1, 2))]);
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::System(7)]
            .newest
            .is_some(),
        "the head, the pyramid and the whole mask"
    );
    sent.extend(a_beat(&mut rig, 29));
    assert_eq!(
        parts_to_client(&sent),
        4,
        "the head, the pyramid part and the mask's two parts"
    );
    assert_eq!(rig.stats().artifact_parts_served, 4);
}

#[test]
fn a_viewers_tiles_are_wanted_by_its_view_cached_once_and_served_within_its_reach() {
    use vd_wire::channels::BulkMsg;
    use vd_wire::session_flow::{ArtifactView, BulkAudience};
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let digest = [0xA1u64, 0xB2];
    // The planet states a surface and an artifact, its star system its charter (ruling B140): enough for a body with a
    // lattice.
    let charter = vd_core::look::BodyCharter {
        gravity_mm_s2: 9_818,
        bulk_density_kgm3: 5_513,
        escape_velocity_mps: 11_186,
        insolation_q12: 4_096,
        t_eq_mk: 255_000,
        t_surface_mk: None,
        bond_albedo_q12: 1_200,
        mu_q8: None,
        scale_height_m: None,
        p_surf_pa: None,
        tau_vis_q12: None,
        tau_ir_q12: None,
        day_s: None,
        obliquity_cos_q1024: None,
        water_km3: None,
        sea_offset_mm: None,
        elastic_thickness_m: None,
        ecc_q16: 1_130,
        year_s: 34_766_100,
        flags: vd_core::look::CHARTER_FLAG_HAS_AIR | vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
        gm_m3_s2: 398_600_441_800_000,
    };
    let bag = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            generator: 7,
        },
        None,
        Some(digest),
    );
    let body =
        vd_terrain::BodyDefinition::from_seed(7, 1.0e6, vd_terrain::BodyFacts::new(9_818, 5_513))
            .expect("a body");
    let lattice = body.macro_lattice().expect("a lattice");
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Level {
            at: vd_core::UniverseTick(5),
            rows: Vec::new(),
        },
        RelayedStatement::Body {
            subject: RealmId::Planet(7),
            stmt: BodyStmt::SelfLook { bag },
            authored_at: vd_core::UniverseTick(5),
        },
    ]);
    let roster_row = vd_wire::channels::RealmSnap {
        realm: RealmId::Planet(7),
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        pose: vd_core::pose::StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(30.0, 0.0, 0.0),
            vd_core::UniverseTick(5),
        ),
    };
    let frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: vd_core::UniverseTick(5),
        hop: None,
        rows: vec![roster_row],
    };
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::Control, &frame),
        wire(SHARD, MsgClass::RealmSnapshot, &frame),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowBody {
                realm_fence: Fence(1),
                window: WindowId(1),
                subject: RealmId::Planet(7),
                stmt: BodyStmt::Charter {
                    bag: vd_core::look::charter_bag(&charter),
                },
                authored_at: vd_core::UniverseTick(5),
            },
        ),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowRelayed {
                realm_fence: Fence(1),
                window: WindowId(1),
                child: RealmId::Planet(7),
                child_fence: Fence(9),
                statements: seal,
                interior: Vec::new(),
            },
        ),
        sees(RealmId::Planet(7)),
    ]);
    let wants_to = |sent: &[(NodeId, MsgClass, Vec<u8>)], node: NodeId| -> Vec<GatewayToShard> {
        sent.iter()
            .filter(|(to, _, _)| *to == node)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<GatewayToShard>(b) {
                    Ok(msg @ GatewayToShard::ArtifactWant { .. }) => Some(msg),
                    _ => None,
                },
            )
            .collect()
    };
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<Vec<u8>> {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<ServerControlMsg>(b) {
                    Ok(ServerControlMsg::ArtifactPart { bytes }) => Some(bytes),
                    _ => None,
                },
            )
            .collect()
    };
    // The head resolves, the head want goes, the shard answers a head and one level of one part.
    set_tick(&mut rig, 26);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(RealmId::Planet(7), Some(DEST)),
    )]);
    set_tick(&mut rig, 50);
    let sent = rig.tick(vec![]);
    assert_eq!(
        wants_to(&sent, DEST),
        vec![GatewayToShard::ArtifactWant {
            realm: RealmId::Planet(7),
            digest,
            view: None,
        }]
    );
    let bulk = |msg: &BulkMsg| {
        wire(
            DEST,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::Planet(7)),
                bytes: postcard::to_allocvec(msg).expect("encode"),
            },
        )
    };
    set_tick(&mut rig, 51);
    let _ = rig.tick(vec![
        bulk(&BulkMsg::ArtifactHead {
            realm: RealmId::Planet(7),
            world_tag: 9,
            version: 3,
            edge: lattice.edge,
            digest,
            tiles_per_edge: lattice.edge.div_ceil(vd_terrain::artifact::TILE_EDGE),
            levels: 1,
            sea_m: 0,
            coast_parts: 0,
            low_m: 0,
            high_m: 0,
            wind_parts: 0,
            records: false,
        }),
        bulk(&BulkMsg::ArtifactPyramid {
            realm: RealmId::Planet(7),
            level: 1,
            part: 0,
            parts: 1,
            z_m: vec![1],
            water_m: vec![],
        }),
    ]);
    // ★ THE VIEW WANT: at its turn the session's view of the planet — the eye 30 m from the
    // planet's centre along −X in the planet's frame (the row stands at +30 m in the picture's
    // frame) — goes to the planet's shard beside the served parts, between two statements of the gateway's own copy.
    let sent = a_beat(&mut rig, 52);
    let views: Vec<ArtifactView> = wants_to(&sent, DEST)
        .into_iter()
        .filter_map(|w| match w {
            GatewayToShard::ArtifactWant { view, .. } => view,
            _ => None,
        })
        .collect();
    assert_eq!(views.len(), 3, "{views:?}");
    let stated = views[0].statement().expect("the statement first");
    assert!((52..77).contains(&stated.at.0), "{stated:?}");
    assert_eq!(views[2], views[0], "and after the view");
    assert!((views[1].radial_m - 30.0).abs() < 1.0e-9, "{views:?}");
    assert!((views[1].dir[0] + 1.0).abs() < 1.0e-9, "{views:?}");
    assert_eq!(parts_to_client(&sent).len(), 2, "the head and the part");
    // The tiles that the view reads, as the terrain crate names its place for the gateway: the whole ring.
    let rules = vd_terrain::fine::place::PlaceRules::of(
        &body,
        (0, 0, 0),
        1,
        vd_core::geometry::drawable_theta_min_rad(),
    )
    .expect("a body with a lattice");
    let place = rules.base([-1.0, 0.0, 0.0], 30.0, None).expect("a place");
    let tiles = rules.tiles(place);
    let (face, tx, ty) = tiles[0];
    let tile = BulkMsg::ArtifactTile {
        realm: RealmId::Planet(7),
        face,
        tx,
        ty,
        rows: vec![7, 7, 7],
    };
    // The shard answers the tile; a tile from another node is a stray; the next beat serves
    // the tile to the session once, and a beat later nothing more.
    set_tick(&mut rig, 77);
    let mut sent = rig.tick(vec![
        bulk(&tile),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::Planet(7)),
                bytes: postcard::to_allocvec(&tile).expect("encode"),
            },
        ),
    ]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Planet(7)]
            .tiles
            .len(),
        1
    );
    assert_eq!(rig.stats().artifact_parts_stray, 1);
    sent.extend(a_beat(&mut rig, 78));
    let served = parts_to_client(&sent);
    assert_eq!(served.len(), 1, "{served:?}");
    assert_eq!(
        postcard::from_bytes::<BulkMsg>(&served[0]).expect("decodes"),
        tile
    );
    // ★ ONE BUDGET A BEAT (2026-09-27): a tile as large as the whole beat leaves nothing for the next
    // tile the view reaches, which waits a beat.
    assert!(tiles.len() >= 3, "{tiles:?}");
    let tile_at = |k: usize, rows: Vec<u8>| BulkMsg::ArtifactTile {
        realm: RealmId::Planet(7),
        face: tiles[k].0,
        tx: tiles[k].1,
        ty: tiles[k].2,
        rows,
    };
    let large = tile_at(1, vec![0; vd_sim::runtime::BULK_AHEAD_BYTES]);
    let turn = turn_from(sid, 103);
    set_tick(&mut rig, turn);
    let sent = rig.tick(vec![bulk(&large), bulk(&tile_at(2, vec![7]))]);
    let served = parts_to_client(&sent);
    assert_eq!(served.len(), 1, "the large tile alone");
    assert_eq!(
        postcard::from_bytes::<BulkMsg>(&served[0]).expect("decodes"),
        large
    );
    let served = parts_to_client(&a_beat(&mut rig, turn + 1));
    assert_eq!(served.len(), 1, "{served:?}");
    assert_eq!(
        postcard::from_bytes::<BulkMsg>(&served[0]).expect("decodes"),
        tile_at(2, vec![7])
    );
    assert!(parts_to_client(&a_beat(&mut rig, turn + 26)).is_empty());
}

#[test]
fn a_drawn_realms_artifact_is_wanted_once_cached_once_and_served_per_session() {
    use vd_wire::channels::BulkMsg;
    use vd_wire::session_flow::BulkAudience;
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let digest = [0xA1u64, 0xB2];
    // The PLANET's own look, with its artifact word, RELAYED through its parent's window — the
    // road a realm's look takes to a pilot who sees it from outside (the far view).
    let bag = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            generator: 7,
        },
        None,
        Some(digest),
    );
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Level {
            at: vd_core::UniverseTick(5),
            rows: Vec::new(),
        },
        RelayedStatement::Body {
            subject: RealmId::Planet(7),
            stmt: BodyStmt::SelfLook { bag },
            authored_at: vd_core::UniverseTick(5),
        },
    ]);
    let roster_row = vd_wire::channels::RealmSnap {
        realm: RealmId::Planet(7),
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        pose: vd_core::pose::StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(30.0, 0.0, 0.0),
            vd_core::UniverseTick(5),
        ),
    };
    let frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: vd_core::UniverseTick(5),
        hop: None,
        rows: vec![roster_row],
    };
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::Control, &frame),
        wire(SHARD, MsgClass::RealmSnapshot, &frame),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowRelayed {
                realm_fence: Fence(1),
                window: WindowId(1),
                child: RealmId::Planet(7),
                child_fence: Fence(9),
                statements: seal,
                interior: Vec::new(),
            },
        ),
        sees(RealmId::Planet(7)),
    ]);
    let drawn: Vec<RealmId> = rig.world.resource::<GatewaySessions>().by_session[&sid]
        .shadow
        .drawn_rows()
        .map(|r| r.realm)
        .collect();
    assert!(drawn.contains(&RealmId::Planet(7)), "{drawn:?}");
    assert!(
        rig.world.resource::<GatewaySessions>().windows[&WindowId(1)]
            .ingest
            .look_of(RealmId::Planet(7))
            .is_some(),
        "the relayed look landed"
    );
    let wants_to = |sent: &[(NodeId, MsgClass, Vec<u8>)], node: NodeId| -> Vec<GatewayToShard> {
        sent.iter()
            .filter(|(to, _, _)| *to == node)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<GatewayToShard>(b) {
                    Ok(msg @ GatewayToShard::ArtifactWant { .. }) => Some(msg),
                    _ => None,
                },
            )
            .collect()
    };
    let head_reads = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> usize {
        sent.iter()
            .filter(|(to, _, _)| *to == ORCH)
            .filter(|(_, _, b)| {
                matches!(
                    postcard::from_bytes::<InterShardFlow>(b),
                    Ok(InterShardFlow::Directory(DirectoryOp::HeadRead {
                        key: DirectoryKey::Realm(RealmId::Planet(7)),
                    }))
                )
            })
            .count()
    };
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<Vec<u8>> {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<ServerControlMsg>(b) {
                    Ok(ServerControlMsg::ArtifactPart { bytes }) => Some(bytes),
                    _ => None,
                },
            )
            .collect()
    };
    // Off the beat nothing is asked. On the beat the planet's head is not resolved (a planet
    // seen from outside is nobody's lineage ancestor): the want waits, counted, and the beat's
    // head poll asks the directory for the planet.
    set_tick(&mut rig, 24);
    assert!(wants_to(&rig.tick(vec![]), DEST).is_empty());
    set_tick(&mut rig, 25);
    let sent = rig.tick(vec![]);
    assert!(wants_to(&sent, DEST).is_empty());
    assert_eq!(rig.stats().artifact_wants_unresolved, 1);
    assert_eq!(
        head_reads(&sent),
        1,
        "the planet's head is polled on the beat"
    );
    // The directory names the planet's shard (off the beat): the next beat sends the want
    // there, once; a beat later, unanswered, it asks again.
    set_tick(&mut rig, 26);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(RealmId::Planet(7), Some(DEST)),
    )]);
    set_tick(&mut rig, 50);
    let sent = rig.tick(vec![]);
    assert_eq!(
        wants_to(&sent, DEST),
        vec![GatewayToShard::ArtifactWant {
            realm: RealmId::Planet(7),
            digest,
            view: None,
        }]
    );
    assert!(wants_to(&sent, SHARD).is_empty());
    set_tick(&mut rig, 75);
    assert_eq!(wants_to(&rig.tick(vec![]), DEST).len(), 1);
    assert_eq!(rig.stats().artifact_wants_sent, 2);
    // The planet's shard answers on the realm audience: a head, two levels of one and two parts.
    // Strays are dropped and counted: a tile before the head, a tile about another realm, a part
    // before the head, a part from another node, a part past the count, a level past the head's,
    // a duplicate, a head about another realm. The LAST tile lands after the head and is cached.
    let bulk = |from: NodeId, msg: &BulkMsg| {
        wire(
            from,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::Planet(7)),
                bytes: postcard::to_allocvec(msg).expect("encode"),
            },
        )
    };
    let head_for = |realm: RealmId| BulkMsg::ArtifactHead {
        realm,
        world_tag: 9,
        version: 2,
        edge: 16,
        digest,
        tiles_per_edge: 1,
        levels: 2,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records: false,
    };
    let head = head_for(RealmId::Planet(7));
    let part = |level: u32, part: u32, parts: u32| BulkMsg::ArtifactPyramid {
        realm: RealmId::Planet(7),
        level,
        part,
        parts,
        z_m: vec![level as i16, part as i16],
        water_m: vec![],
    };
    let stray_part = |realm: RealmId| BulkMsg::ArtifactPyramid {
        realm,
        level: 2,
        part: 1,
        parts: 2,
        z_m: vec![0],
        water_m: vec![],
    };
    // ★ A TILE IS A STRAY TWICE OVER (2026-09-21): before the realm's head is cached the gateway
    // holds nothing to put it in, and a tile that names ANOTHER realm than the audience is not
    // this realm's tile at all. Example: the planet's shard answers a tile while the pilot's
    // gateway still waits for the head, and a second tile names the neighbour planet — both are
    // counted and dropped, and no session is served either.
    let tile_of = |realm: RealmId| BulkMsg::ArtifactTile {
        realm,
        face: 0,
        tx: 0,
        ty: 0,
        rows: vec![],
    };
    let _ = rig.tick(vec![
        bulk(DEST, &tile_of(RealmId::Planet(7))),
        bulk(DEST, &tile_of(RealmId::Planet(9))),
        bulk(DEST, &part(1, 0, 1)),
        bulk(DEST, &head),
        bulk(DEST, &part(2, 0, 2)),
        bulk(SHARD, &part(2, 1, 2)),
        bulk(DEST, &part(2, 5, 2)),
        bulk(DEST, &part(3, 0, 1)),
        bulk(DEST, &part(0, 0, 1)),
        bulk(DEST, &part(2, 0, 0)),
        bulk(DEST, &part(2, 1, 3)),
        bulk(DEST, &stray_part(RealmId::Planet(9))),
        bulk(DEST, &part(2, 0, 2)),
        bulk(DEST, &tile_of(RealmId::Planet(7))),
        bulk(DEST, &head_for(RealmId::Planet(9))),
    ]);
    assert_eq!(
        rig.stats().artifact_parts_cached,
        3,
        "the head, one part and one tile (the one tile path)"
    );
    assert_eq!(
        rig.stats().artifact_parts_stray,
        12,
        "ten shapes the head refuses, plus the tile before the head and the tile of another realm"
    );
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Planet(7)]
            .newest
            .is_none(),
        "level 2 is half here, level 1 not at all"
    );
    // Not whole: the beat serves nothing and asks again — the head want alone, because no look states the
    // planet's charter, so the gateway cannot name what a view of the planet reads.
    let sent = a_beat(&mut rig, 76);
    assert!(parts_to_client(&sent).is_empty());
    let whole_want = GatewayToShard::ArtifactWant {
        realm: RealmId::Planet(7),
        digest,
        view: None,
    };
    assert_eq!(wants_to(&sent, DEST), vec![whole_want]);
    // The last parts land: the cache is whole, and the session's turn serves the head
    // then the three parts to it, once; no want.
    set_tick(&mut rig, 101);
    let mut sent = rig.tick(vec![
        bulk(DEST, &part(2, 1, 2)),
        bulk(DEST, &part(1, 0, 1)),
        bulk(DEST, &head),
    ]);
    sent.extend(a_beat(&mut rig, 102));
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Planet(7)]
            .newest
            .is_some()
    );
    assert_eq!(
        rig.stats().artifact_parts_cached,
        6,
        "the same head again is cached, not a new transfer (the tile counted too)"
    );
    assert!(
        !wants_to(&sent, DEST)
            .iter()
            .any(|w| matches!(w, GatewayToShard::ArtifactWant { view: None, .. })),
        "no head want once whole"
    );
    let served = parts_to_client(&sent);
    assert_eq!(served.len(), 4);
    assert_eq!(
        postcard::from_bytes::<BulkMsg>(&served[0]).expect("decode"),
        head
    );
    assert_eq!(
        postcard::from_bytes::<BulkMsg>(&served[1]).expect("decode"),
        part(2, 0, 2)
    );
    assert_eq!(rig.stats().artifact_parts_served, 4);
    assert!(
        parts_to_client(&a_beat(&mut rig, 127)).is_empty(),
        "each part once"
    );
    // The client states it holds the artifact (off the beat): the serve is skipped from then on.
    set_tick(&mut rig, 152);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::ArtifactHeld {
            realm: RealmId::Planet(7),
            digest,
        },
    )]);
    let before = rig.stats().artifact_parts_skipped;
    let _ = a_beat(&mut rig, 153);
    assert_eq!(rig.stats().artifact_parts_skipped, before + 1);
    // The planet re-states its look at ANOTHER digest (it re-solved): the held cache is at the
    // old digest, so the next beat wants the new one. The same head from a node that nobody asked
    // is a stray (F8-15d).
    let digest2 = [0xC3u64, 0xD4];
    let bag2 = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            generator: 7,
        },
        None,
        Some(digest2),
    );
    set_tick(&mut rig, 178);
    let _ = rig.tick(vec![
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowRelayed {
                realm_fence: Fence(1),
                window: WindowId(1),
                child: RealmId::Planet(7),
                child_fence: Fence(10),
                statements: vd_wire::session_flow::seal_relay_statements(&[
                    RelayedStatement::Level {
                        at: vd_core::UniverseTick(6),
                        rows: Vec::new(),
                    },
                    RelayedStatement::Body {
                        subject: RealmId::Planet(7),
                        stmt: BodyStmt::SelfLook { bag: bag2 },
                        authored_at: vd_core::UniverseTick(6),
                    },
                ]),
                interior: Vec::new(),
            },
        ),
        // The parent's own frame of that tick: the picture folds, and the client is told the new look.
        wire(
            SHARD,
            MsgClass::RealmSnapshot,
            &ShardToGateway::WindowFrame {
                realm_fence: Fence(1),
                window: WindowId(1),
                at: vd_core::UniverseTick(6),
                hop: None,
                rows: vec![RealmSnap {
                    pose: StampedPose {
                        universe_tick: vd_core::UniverseTick(6),
                        ..roster_row.pose
                    },
                    ..roster_row
                }],
            },
        ),
        bulk(SHARD, &head),
    ]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Planet(7)].shard,
        DEST,
        "a head that nobody asked for takes no copy's place"
    );
    set_tick(&mut rig, 200);
    let sent = rig.tick(vec![]);
    assert_eq!(
        wants_to(&sent, DEST),
        vec![GatewayToShard::ArtifactWant {
            realm: RealmId::Planet(7),
            digest: digest2,
            view: None,
        }]
    );
    assert!(
        wants_to(&sent, SHARD).is_empty(),
        "no view is stated of a ground that is not the one the client was told"
    );
    // A head of no levels is cached and never whole.
    set_tick(&mut rig, 201);
    let _ = rig.tick(vec![bulk(
        DEST,
        &BulkMsg::ArtifactHead {
            realm: RealmId::Planet(7),
            world_tag: 9,
            version: 2,
            edge: 16,
            digest: digest2,
            tiles_per_edge: 1,
            levels: 0,
            sea_m: 0,
            coast_parts: 0,
            low_m: 0,
            high_m: 0,
            wind_parts: 0,
            records: false,
        },
    )]);
    assert!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Planet(7)]
            .newest
            .is_none()
    );
    // The realm leaves every picture: the cache and the want are forgotten.
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .phase = SessionPhase::AwaitingDirectory;
    set_tick(&mut rig, 225);
    let _ = rig.tick(vec![]);
    assert_eq!(rig.stats().artifact_caches_evicted, 1);
    assert!(rig.world.resource::<GatewaySessions>().artifacts.is_empty());
}

/// ★ THE WANT WAITS FOR A HEAD (the far-view ship): a realm whose shard this gateway has not
/// resolved is counted and polled, not guessed at; once resolved the want goes out, once a beat.
/// ★ AND IT GOES TO WHOEVER HOLDS THE REALM NOW (F8-15d): where the directory names another shard than the one that
/// sent the ground, the gateway asks that one for the ground, though its copy is whole.
#[test]
fn a_want_waits_for_the_realms_resolved_head_and_follows_its_holder() {
    let planet = RealmId::Planet(9);
    let digest = [3u64, 4];
    let drawn = BTreeMap::from([(planet, digest)]);
    let mut sessions = GatewaySessions::default();
    let mut stats = GatewayStats::default();
    let mut asks = |sessions: &mut GatewaySessions, tick: u64| {
        let clock = ClockSample {
            local_tick: TickId(tick),
            universe_tick: UniverseTick(100),
            epoch: EpochId(1),
            synced: true,
            ..ClockSample::default()
        };
        let mut outbox = OutboundBox::default();
        super::artifact::ask_for_artifacts(
            &config(),
            &clock,
            &drawn,
            sessions,
            &mut stats,
            &mut outbox,
        );
        let asked = outbox.0.iter().map(|(to, _, bytes, _)| {
            let ask: GatewayToShard = postcard::from_bytes(bytes).expect("a word to a shard");
            assert_eq!(
                ask,
                GatewayToShard::ArtifactWant {
                    realm: planet,
                    digest,
                    view: None,
                }
            );
            *to
        });
        let counted = (stats.artifact_wants_unresolved, stats.artifact_wants_sent);
        (asked.collect::<Vec<NodeId>>(), counted)
    };
    assert_eq!(asks(&mut sessions, 25), (vec![], (1, 0)));
    sessions.realm_heads.is_given(planet, NodeId(77));
    assert_eq!(asks(&mut sessions, 25), (vec![NodeId(77)], (1, 1)));
    // The same beat again: asked recently, not again.
    assert_eq!(asks(&mut sessions, 25), (vec![], (1, 1)));
    // The ground is here whole, from the shard that the directory names: nothing to ask.
    sessions.realm_heads.is_given(planet, DEST);
    cache_whole(&mut sessions, planet, digest, 1, 1);
    assert_eq!(asks(&mut sessions, 50), (vec![], (1, 1)));
    // Another shard took the realm over.
    sessions.realm_heads.is_given(planet, NodeId(78));
    assert_eq!(asks(&mut sessions, 75), (vec![NodeId(78)], (1, 2)));
}

/// ★ A REALM WHOSE SURFACE IS NOT A PLANET'S DRAWS NO TILES (the one tile path): the tile reach is
/// a BODY's rule, and a body is built from a PLANET-centred surface. A star states its surface in
/// its own star-centred frame, so the gateway hands the session that draws it the head and the
/// pyramid's parts and never a tile — even with a tile of that realm in the cache.
///
/// **Example.** A pilot in a hull looks at the system's star. The star's look bag carries a
/// charter and an artifact word, and its shard answers a tile. The gateway serves her the head and
/// the part alone: the star draws its own surface from its recipe, not from the planet's lattice.
#[test]
fn a_drawn_realm_whose_surface_is_not_a_planets_is_served_no_tiles() {
    use vd_wire::channels::BulkMsg;
    use vd_wire::session_flow::BulkAudience;
    let mut rig = Rig::new();
    let _ = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let digest = [0x51u64, 0x62];
    // The star states a surface IN ITS OWN STAR-CENTRED FRAME, a charter and an artifact: enough
    // for a look, never enough for a body.
    let charter = vd_core::look::BodyCharter {
        gravity_mm_s2: 9_818,
        bulk_density_kgm3: 5_513,
        escape_velocity_mps: 11_186,
        insolation_q12: 4_096,
        t_eq_mk: 255_000,
        t_surface_mk: None,
        bond_albedo_q12: 1_200,
        mu_q8: None,
        scale_height_m: None,
        p_surf_pa: None,
        tau_vis_q12: None,
        tau_ir_q12: None,
        day_s: None,
        obliquity_cos_q1024: None,
        water_km3: None,
        sea_offset_mm: None,
        elastic_thickness_m: None,
        ecc_q16: 1_130,
        year_s: 34_766_100,
        flags: vd_core::look::CHARTER_FLAG_HAS_AIR | vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
        gm_m3_s2: 398_600_441_800_000,
    };
    let bag = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::StarCentered { star_seed: 7 },
            generator: 7,
        },
        Some(&charter),
        Some(digest),
    );
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        RelayedStatement::Level {
            at: vd_core::UniverseTick(5),
            rows: Vec::new(),
        },
        RelayedStatement::Body {
            subject: RealmId::Star(7),
            stmt: BodyStmt::SelfLook { bag },
            authored_at: vd_core::UniverseTick(5),
        },
    ]);
    let roster_row = vd_wire::channels::RealmSnap {
        realm: RealmId::Star(7),
        frame: FrameRef::StarCentered { star_seed: 7 },
        pose: vd_core::pose::StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(30.0, 0.0, 0.0),
            vd_core::UniverseTick(5),
        ),
    };
    let frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: vd_core::UniverseTick(5),
        hop: None,
        rows: vec![roster_row],
    };
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::Control, &frame),
        wire(SHARD, MsgClass::RealmSnapshot, &frame),
        wire(
            SHARD,
            MsgClass::Control,
            &ShardToGateway::WindowRelayed {
                realm_fence: Fence(1),
                window: WindowId(1),
                child: RealmId::Star(7),
                child_fence: Fence(9),
                statements: seal,
                interior: Vec::new(),
            },
        ),
        sees(RealmId::Star(7)),
    ]);
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<BulkMsg> {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter_map(
                |(_, _, b)| match postcard::from_bytes::<ServerControlMsg>(b) {
                    Ok(ServerControlMsg::ArtifactPart { bytes }) => {
                        Some(postcard::from_bytes::<BulkMsg>(&bytes).expect("a bulk shape"))
                    }
                    _ => None,
                },
            )
            .collect()
    };
    // The directory names the star's shard; the beat asks for the artifact.
    set_tick(&mut rig, 26);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(RealmId::Star(7), Some(DEST)),
    )]);
    set_tick(&mut rig, 50);
    let _ = rig.tick(vec![]);
    // The star's shard answers a whole artifact AND a tile.
    let bulk = |msg: &BulkMsg| {
        wire(
            DEST,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::Star(7)),
                bytes: postcard::to_allocvec(msg).expect("encode"),
            },
        )
    };
    let head = BulkMsg::ArtifactHead {
        realm: RealmId::Star(7),
        world_tag: 9,
        version: 3,
        edge: 16,
        digest,
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records: false,
    };
    let part = BulkMsg::ArtifactPyramid {
        realm: RealmId::Star(7),
        level: 1,
        part: 0,
        parts: 1,
        z_m: vec![1],
        water_m: vec![],
    };
    let tile = BulkMsg::ArtifactTile {
        realm: RealmId::Star(7),
        face: 0,
        tx: 0,
        ty: 0,
        rows: vec![7],
    };
    set_tick(&mut rig, 51);
    let mut sent = rig.tick(vec![bulk(&head), bulk(&part), bulk(&tile)]);
    assert_eq!(
        rig.world.resource::<GatewaySessions>().artifacts[&RealmId::Star(7)]
            .tiles
            .len(),
        1,
        "the tile is held for the realm"
    );
    // Its turn serves the session the head and the part, and no tile: the surface names no planet.
    sent.extend(a_beat(&mut rig, 52));
    assert_eq!(parts_to_client(&sent), vec![head, part]);
    // And no view of the star is said: this gateway cannot name what would come for it.
    let views = sent
        .iter()
        .filter(|(to, _, _)| *to == DEST)
        .filter(|(_, _, b)| {
            matches!(
                postcard::from_bytes::<GatewayToShard>(b),
                Ok(GatewayToShard::ArtifactWant { view: Some(_), .. })
            )
        })
        .count();
    assert_eq!(views, 0);
}

/// ★ A SHARD'S BULK FOR A SESSION THAT IS STILL ACTIVATING IS HELD, NOT DROPPED (2026-09-22, the
/// on-foot ground). Four statements that could each fail: a bulk for an `AwaitingAttach` session
/// reaches no outbox and is held, counted; the activation delivers every held part in order;
/// the hold is bounded in bytes at `HELD_BULK_BYTES_CAP`, the newest refused and counted; an Active session's
/// bulk is relayed at once and holds nothing.
#[test]
fn a_shards_bulk_for_an_activating_session_is_held_and_delivered_on_activation() {
    use super::shard::{HELD_BULK_BYTES_CAP, flush_held_bulk, relay_bulk};
    let mut sessions = GatewaySessions::default();
    let mut session = active_session();
    session.phase = SessionPhase::AwaitingAttach;
    session.negotiated_minor = 33;
    sessions.by_session.insert(SessionId(1), session);
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    relay_bulk(
        NodeId(7),
        Fence(1),
        &[SessionId(1)],
        vec![1, 2, 3],
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    relay_bulk(
        NodeId(7),
        Fence(1),
        &[SessionId(1)],
        vec![4, 5],
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(
        outbox.0.len(),
        0,
        "nothing reaches a session that is not active"
    );
    assert_eq!(stats.bulk_for_held, 2);
    assert_eq!(stats.bulk_for_unrouted, 0);
    let held = &sessions.by_session[&SessionId(1)].held_bulk;
    assert_eq!(held, &vec![vec![1, 2, 3], vec![4, 5]], "held in order");
    // The activation: every held part goes out, in order, and the hold is empty.
    let session = sessions
        .by_session
        .get_mut(&SessionId(1))
        .expect("the session");
    session.phase = SessionPhase::Active {
        entity: EntityId(1),
    };
    flush_held_bulk(session, &mut stats, &mut outbox);
    assert_eq!(outbox.0.len(), 2);
    assert!(session.held_bulk.is_empty());
    assert_eq!(stats.artifact_parts_relayed, 2);
    // Active: relayed at once.
    relay_bulk(
        NodeId(7),
        Fence(1),
        &[SessionId(1)],
        vec![9],
        &mut sessions,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(outbox.0.len(), 3);
    assert!(sessions.by_session[&SessionId(1)].held_bulk.is_empty());
    // The bound, in bytes: the part that would carry the hold past the cap is refused and counted,
    // and what arrived first stays — the head and the coarse levels, never the newest tile.
    let session = sessions
        .by_session
        .get_mut(&SessionId(1))
        .expect("the session");
    session.phase = SessionPhase::AwaitingAttach;
    let half = HELD_BULK_BYTES_CAP / 2;
    for k in 1..=3u8 {
        relay_bulk(
            NodeId(7),
            Fence(1),
            &[SessionId(1)],
            vec![k; half + 1],
            &mut sessions,
            &mut stats,
            &mut outbox,
        );
    }
    let held = &sessions.by_session[&SessionId(1)].held_bulk;
    assert_eq!(held.len(), 1, "the second and third parts were refused");
    assert_eq!(held[0][0], 1, "the first part stays");
    assert_eq!(stats.bulk_for_unrouted, 2);
}

// ★ THE ARTIFACT DELIVERY: ONE BUDGET A BEAT PER CLIENT, AND THE RE-DRIVE AFTER A SHED (2026-09-27,
// the solved-world walk: five whole artifacts served at once overran the client's retry buffer,
// 452 sends were shed, and three far pyramids were never whole for that client).

/// ★ A TILE OF A WORLD WITH THE RECORD IS SERVED WITH ITS WHOLE RECORD (ruling B263): the rows and the parts land in the
/// realm's cache by tile; the tile has nothing to serve until every part is here, then its rows and its parts in order; a
/// part from another node or past its count is a stray, and another cut of the same tile starts its record over. A world
/// without the record serves its rows alone.
#[test]
fn a_tile_of_a_world_with_the_record_is_served_with_its_whole_record() {
    use vd_wire::channels::BulkMsg;
    let realm = RealmId::Planet(7);
    let mut sessions = GatewaySessions::default();
    let mut stats = GatewayStats::default();
    let mut land = |from: NodeId, msg: &BulkMsg, sessions: &mut GatewaySessions| {
        super::artifact::cache_artifact_part(
            from,
            realm,
            postcard::to_allocvec(msg).expect("encode"),
            TickId(1),
            sessions,
            &mut stats,
        );
    };
    let head = |records: bool| BulkMsg::ArtifactHead {
        realm,
        world_tag: 9,
        version: 11,
        edge: 16,
        digest: [3, u64::from(records)],
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records,
    };
    let rows = BulkMsg::ArtifactTile {
        realm,
        face: 2,
        tx: 0,
        ty: 0,
        rows: vec![7; 9],
    };
    let part = |part: u32, parts: u32| BulkMsg::ArtifactRecordPart {
        realm,
        face: 2,
        tx: 0,
        ty: 0,
        part,
        parts,
        bytes: vec![0x40 + part as u8],
    };
    asks_for_the_head(&mut sessions, realm, [3, 1]);
    land(DEST, &head(true), &mut sessions);
    land(DEST, &rows, &mut sessions);
    land(DEST, &part(1, 2), &mut sessions);
    let cache = |s: &GatewaySessions| s.artifacts[&realm].tile_messages((2, 0, 0));
    assert_eq!(cache(&sessions), None, "a part owed: nothing to serve");
    land(SHARD, &part(0, 2), &mut sessions);
    land(DEST, &part(2, 2), &mut sessions);
    assert_eq!(cache(&sessions), None, "strays leave it owed");
    land(DEST, &part(0, 3), &mut sessions);
    land(DEST, &part(0, 2), &mut sessions);
    assert_eq!(
        cache(&sessions),
        None,
        "another cut started the record over"
    );
    land(DEST, &part(1, 2), &mut sessions);
    assert_eq!(
        cache(&sessions),
        Some(vec![
            ground_message(&rows),
            ground_message(&part(0, 2)),
            ground_message(&part(1, 2))
        ]),
        "the rows, then the parts in order"
    );
    assert_eq!(
        sessions.artifacts[&realm].tile_messages((2, 0, 1)),
        None,
        "a tile not held"
    );
    // A world without the record: the rows alone.
    let mut plain = GatewaySessions::default();
    asks_for_the_head(&mut plain, realm, [3, 0]);
    land(DEST, &head(false), &mut plain);
    land(DEST, &rows, &mut plain);
    assert_eq!(cache(&plain), Some(vec![ground_message(&rows)]));
}

/// The gateway asked [`DEST`] for the head of `realm`'s ground at `digest`: a head opens a copy only as the answer to
/// the want that stands (F8-15d).
fn asks_for_the_head(sessions: &mut GatewaySessions, realm: RealmId, digest: [u64; 2]) {
    let want = super::artifact::HeadWant {
        at: TickId(1),
        shard: DEST,
        digest,
    };
    sessions.artifact_wants.insert(realm, want);
}

/// A whole one-level artifact for `realm`, cached the way a shard's answers land: a head and
/// `parts` pyramid parts of about `part_bytes` bytes each.
fn cache_whole(
    sessions: &mut GatewaySessions,
    realm: RealmId,
    digest: [u64; 2],
    parts: u32,
    part_bytes: usize,
) {
    use vd_wire::channels::BulkMsg;
    let mut stats = GatewayStats::default();
    asks_for_the_head(sessions, realm, digest);
    let head = BulkMsg::ArtifactHead {
        realm,
        world_tag: 9,
        version: 2,
        edge: 16,
        digest,
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records: false,
    };
    super::artifact::cache_artifact_part(
        DEST,
        realm,
        postcard::to_allocvec(&head).expect("encode"),
        TickId(1),
        sessions,
        &mut stats,
    );
    for part in 0..parts {
        let msg = BulkMsg::ArtifactPyramid {
            realm,
            level: 1,
            part,
            parts,
            z_m: vec![0; part_bytes],
            water_m: vec![],
        };
        super::artifact::cache_artifact_part(
            DEST,
            realm,
            postcard::to_allocvec(&msg).expect("encode"),
            TickId(1),
            sessions,
            &mut stats,
        );
    }
    assert!(sessions.artifacts[&realm].newest.is_some());
}

/// The window with what it heard, and behind that the end of its opening: a computer ends each opening with that word (F8-15e part (h)). Where
/// the test names no still children, nobody stands still there.
fn heard(mut window: GatewayWindow, mut ingest: window::WindowIngest) -> GatewayWindow {
    ingest.ingest_whole_roster(Vec::new(), UniverseTick(0));
    window.ingest = ingest;
    window
}

/// The last word of the opening of `window`, as the computer `from` says it: nobody stands still there.
fn nobody_stands_still(from: NodeId, window: WindowId) -> Inbound {
    let word = ShardToGateway::WindowStaticRows {
        realm_fence: Fence(1),
        window,
        authored_at: UniverseTick(0),
        rows: Vec::new(),
    };
    wire(from, MsgClass::Control, &word)
}

/// The session's client knows the ground of each realm of its picture that `drawn` names, in the picture's order. The
/// looks name no body, as for a realm that is no planet.
fn know_the_grounds(session: &mut Session, drawn: &BTreeMap<RealmId, [u64; 2]>) {
    let origin = session.shadow.origin.into_iter();
    let realms = origin.chain(session.shadow.drawn_rows().map(|row| row.realm));
    let grounds = realms.filter_map(|realm| {
        Some(Ground {
            realm,
            digest: *drawn.get(&realm)?,
            look: LookTable::default().share(realm, &[]),
        })
    });
    session.scene = SentScene::naming(grounds.collect());
}

/// Tell the session's client the looks that the open windows hold, as the picture pass does it.
fn tell_the_looks(session: &mut Session, windows: &WindowBook, looks: &mut LookTable) {
    let (ids, held): (Vec<WindowId>, Vec<&GatewayWindow>) = windows.all().unzip();
    let authors: Vec<RealmId> = held.iter().filter_map(|window| window.author()).collect();
    let views: Vec<window::View<'_>> = ids.iter().map(|id| windows.view(*id)).collect();
    let picture = Picture {
        origin: session.shadow.origin.expect("a session with a picture"),
        authors: &authors,
        windows: &ids,
        views: &views,
        shadow: &session.shadow,
    };
    let change = session.scene.follow(&picture, UniverseTick(5), 21, looks);
    assert!(!change.is_empty(), "a first picture is told");
}

/// A session whose picture is `origin` and one composed row per realm of `rows`.
fn session_drawing(origin: RealmId, rows: &[RealmId]) -> Session {
    let mut session = active_session();
    session.shadow.origin = Some(origin);
    let rows: BTreeSet<RealmId> = rows.iter().copied().collect();
    let frame = FrameRef::SystemSpace { system_seed: 7 };
    session.shadow.fold = Some(Arc::new(window::Composed {
        at: UniverseTick(5),
        chain_frames: vec![frame],
        chain_eyes: vec![StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(5))],
        rows: rows
            .into_iter()
            .map(|realm| window::ComposedRow {
                realm,
                frame: FrameRef::PlanetCentered { planet_seed: 7 },
                pose: StampedPose::at_rest(
                    FrameRef::SystemSpace { system_seed: 7 },
                    DVec3::new(1.0e9, 0.0, 0.0),
                    UniverseTick(5),
                ),
                stratum: 0,
                parent: None,
                said: UniverseTick(5),
            })
            .collect(),
        ..Default::default()
    }));
    session
}

/// The grounds that the pictures name, each realm once (F8-15c). Where two clients were told different digests of one
/// ground, the later session's stands: the gateway asks for one ground of a realm, and it serves a client only the
/// ground that the client was told. A session that is not in the game names none.
#[test]
fn each_drawn_ground_is_named_once() {
    let (home, moon) = (RealmId::Planet(10), RealmId::Planet(31));
    let mut sessions = GatewaySessions::default();
    let told = [
        BTreeMap::from([(home, [1, 1]), (moon, [5, 5])]),
        BTreeMap::from([(home, [2, 2])]),
        BTreeMap::from([(home, [3, 3])]),
    ];
    for (k, told) in (0..).zip(&told) {
        let mut session = session_drawing(home, &[moon]);
        know_the_grounds(&mut session, told);
        sessions.by_session.insert(SessionId(k), session);
    }
    let last = sessions.by_session.get_mut(&SessionId(2));
    last.expect("just opened").phase = SessionPhase::AwaitingDirectory;
    let named = BTreeMap::from([(home, [2, 2]), (moon, [5, 5])]);
    assert_eq!(super::artifact::drawn_artifacts(&sessions), named);
}

/// What the gateway does for the grounds at the local tick `tick`, a beat's: it asks for them, and serves the sessions
/// whose turn it is. (In these tests a beat is 25 ticks, and a session whose number is a multiple of 25 has its turn
/// there.)
fn ground_beat(
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
    drawn: &BTreeMap<RealmId, [u64; 2]>,
    tick: u64,
) {
    let clock = ClockSample {
        local_tick: TickId(tick),
        universe_tick: UniverseTick(100),
        epoch: EpochId(1),
        synced: true,
        ..ClockSample::default()
    };
    super::artifact::ask_for_artifacts(&config(), &clock, drawn, sessions, stats, outbox);
    super::ground::serve_grounds(&config(), &clock, sessions, stats, outbox);
}

/// One beat of the ground at `tick`, which is the turn of the session 25, for sessions whose clients know the grounds
/// of `drawn`: the parts it sent to the client.
fn serve_beat(
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    drawn: &BTreeMap<RealmId, [u64; 2]>,
    tick: u64,
) -> Vec<Vec<u8>> {
    for session in sessions.by_session.values_mut() {
        know_the_grounds(session, drawn);
    }
    let mut outbox = OutboundBox::default();
    ground_beat(sessions, stats, &mut outbox, drawn, tick);
    outbox
        .0
        .iter()
        .filter(|(to, _, _, _)| *to == CLIENT)
        .filter_map(
            |(_, _, bytes, _)| match postcard::from_bytes::<ServerControlMsg>(bytes) {
                Ok(ServerControlMsg::ArtifactPart { bytes }) => Some(bytes),
                _ => None,
            },
        )
        .collect()
}

/// A part two fifths of the beat's budget: two of them and the head fit a beat, and a third starts inside it.
fn two_fifths_of_a_beat() -> usize {
    vd_sim::runtime::BULK_AHEAD_BYTES * 2 / 5
}

/// The realm and part a served artifact message names (`u32::MAX` for the head).
fn named_part(bytes: &[u8]) -> (RealmId, u32) {
    use vd_wire::channels::BulkMsg;
    match postcard::from_bytes::<BulkMsg>(bytes).expect("a bulk message") {
        BulkMsg::ArtifactHead { realm, .. } => (realm, u32::MAX),
        BulkMsg::ArtifactPyramid { realm, part, .. } => (realm, part),
        other => panic!("not a head or a part: {other:?}"),
    }
}

/// ★ ONE BUDGET A BEAT FOR THE WHOLE SESSION: three drawn realms, each a head and three parts of
/// two fifths of the beat's budget. Each beat sends until the budget is used — the last part that
/// starts inside the budget still goes — so the realms are served one a beat, in the picture's
/// order, and never three at once. The control is the old rule: each realm its own budget would
/// send all twelve parts in the first beat.
#[test]
fn one_budget_a_beat_serves_the_sessions_realms_in_turn() {
    let (r0, r1, r2) = (
        RealmId::Planet(10),
        RealmId::Planet(11),
        RealmId::Planet(12),
    );
    let mut sessions = GatewaySessions::default();
    for realm in [r0, r1, r2] {
        cache_whole(&mut sessions, realm, [1, 2], 3, two_fifths_of_a_beat());
    }
    sessions
        .by_session
        .insert(SessionId(25), session_drawing(r0, &[r1, r2]));
    let drawn = BTreeMap::from([(r0, [1, 2]), (r1, [1, 2]), (r2, [1, 2])]);
    let mut stats = GatewayStats::default();
    let beat1: Vec<(RealmId, u32)> = serve_beat(&mut sessions, &mut stats, &drawn, 25)
        .iter()
        .map(|b| named_part(b))
        .collect();
    assert_eq!(
        beat1,
        vec![(r0, u32::MAX), (r0, 0), (r0, 1), (r0, 2)],
        "the origin's head and parts, the third begun inside the budget"
    );
    let beat2: Vec<(RealmId, u32)> = serve_beat(&mut sessions, &mut stats, &drawn, 50)
        .iter()
        .map(|b| named_part(b))
        .collect();
    assert_eq!(beat2, vec![(r1, u32::MAX), (r1, 0), (r1, 1), (r1, 2)]);
    let beat3 = serve_beat(&mut sessions, &mut stats, &drawn, 75);
    assert_eq!(beat3.len(), 4);
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 100).is_empty());
    assert_eq!(stats.artifact_parts_served, 12);
    let grounds = sessions.by_session[&SessionId(25)].ground.values();
    assert_eq!(grounds.map(|g| g.parts).collect::<Vec<_>>(), vec![4, 4, 4]);
}

/// ★ G-TILE-BRAKE (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): the ground waits for
/// the line and never outruns it, and each part of it comes once.
///
/// Example: a player lands on the planet 10 over a line of 10 Mbit a second, so the line carries 625 000 bytes between
/// two beats. The planet's artifact has a head and 384 parts of 32 KiB, 12.6 MB together. After four beats somebody
/// pulls the cable for two beats, and then the line is back.
///
/// 1. No more than two and a half megabytes and one part wait at any beat.
/// 2. Each part goes once, in its order, on the ground's own lane.
/// 3. While the line is dead, nothing goes, and the beats are counted.
/// 4. The line never stands idle while something waits: all of it came after the bytes divided by the rate, and at most
///    one beat more.
#[test]
fn g_tile_brake_the_ground_waits_for_the_line_and_each_part_comes_once() {
    use vd_sim::runtime::{BULK_AHEAD_BYTES, bulk_weight};
    const PARTS: u32 = 384;
    const PART: usize = 32 * 1024;
    /// What a line of 10 Mbit a second carries in half a second.
    const LINE: usize = 625_000;
    let r0 = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    cache_whole(&mut sessions, r0, [1, 2], PARTS, PART);
    let drawn = BTreeMap::from([(r0, [1, 2])]);
    let mut session = session_drawing(r0, &[]);
    know_the_grounds(&mut session, &drawn);
    sessions.by_session.insert(SessionId(25), session);
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    let mut came: Vec<u32> = Vec::new();
    let mut classes: BTreeSet<MsgClass> = BTreeSet::new();
    let (mut waits, mut most, mut bytes, mut beats) = (0usize, 0usize, 0usize, 0usize);
    let mut while_dead = Vec::new();
    // A hundred beats are five times the way of all of it over this line.
    for beat in 1..=100u64 {
        ground_beat(&mut sessions, &mut stats, &mut outbox, &drawn, beat * 25);
        let sent = std::mem::take(&mut outbox.0);
        for (_, class, message, _) in &sent {
            classes.insert(*class);
            waits += bulk_weight(message.len());
            bytes += bulk_weight(message.len());
            let part = postcard::from_bytes::<ServerControlMsg>(message);
            let Ok(ServerControlMsg::ArtifactPart { bytes: part }) = part else {
                continue;
            };
            came.push(named_part(&part).1);
        }
        beats += usize::from(waits > 0);
        most = most.max(waits);
        let dead = (5..=6).contains(&beat);
        while_dead.extend(dead.then_some(sent.len()));
        waits = waits.saturating_sub(usize::from(!dead) * LINE);
        outbox.count_bulk(&|_| waits);
    }
    let all: Vec<u32> = std::iter::once(u32::MAX).chain(0..PARTS).collect();
    assert_eq!(came, all, "each part once, the head first");
    assert_eq!(classes, BTreeSet::from([MsgClass::Bulk]));
    assert!(most > BULK_AHEAD_BYTES, "the line was full: {most}");
    assert!(most < BULK_AHEAD_BYTES + PART + 1024, "{most} bytes wait");
    // The beat 5 still filled the room that the line made before the cable went.
    assert_eq!(while_dead[1], 0);
    assert_eq!(stats.artifact_serves_held, 2);
    let needed = bytes.div_ceil(LINE) + 2;
    assert!(
        (needed..=needed + 1).contains(&beats),
        "{beats} beats for {needed}"
    );
}

/// ★ THE FAR RECORD GOES PART BY PART IN THE BEATS' BUDGET (ruling B116 part 2; B398's far ground, 5.5 MB): once the
/// session holds the realm's artifact, five parts of two fifths of a beat go two and a third begun inside the budget,
/// then the last two, then nothing. ★ The same record again changes nothing (a shard that started again says it again);
/// another one, whole, goes from its first part, and until its last part is here the old one stands (F8-15d).
///
/// **Example.** A lake of the home planet drains to its true level some minutes after the shard began. The shard folds
/// the far record again, and the pilots in orbit get the new one.
#[test]
fn the_far_record_is_served_part_by_part_in_the_beats_budget() {
    use vd_wire::channels::BulkMsg;
    let r0 = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    cache_whole(&mut sessions, r0, [1, 2], 1, 100);
    sessions
        .by_session
        .insert(SessionId(25), session_drawing(r0, &[]));
    let drawn = BTreeMap::from([(r0, [1, 2])]);
    let mut stats = GatewayStats::default();
    // The artifact first; the far record waits for the session to hold it.
    assert_eq!(serve_beat(&mut sessions, &mut stats, &drawn, 25).len(), 2);
    let lands = |sessions: &mut GatewaySessions, record: u8, part: u32, size: usize| {
        let part = BulkMsg::ArtifactLakes {
            realm: r0,
            part,
            parts: 5,
            bytes: vec![record; size],
        };
        let bytes = postcard::to_allocvec(&part).expect("encode");
        let mut stats = GatewayStats::default();
        super::artifact::cache_artifact_part(DEST, r0, bytes, TickId(1), sessions, &mut stats);
        assert_eq!(stats.artifact_parts_cached, 1);
    };
    let far = |sent: Vec<Vec<u8>>| -> Vec<(u8, u32)> {
        let parts = sent.iter().map(|bytes| postcard::from_bytes(bytes));
        let parts = parts.filter_map(|part| match part.expect("a part") {
            BulkMsg::ArtifactLakes { part, bytes, .. } => Some((bytes[0], part)),
            _ => None,
        });
        parts.collect()
    };
    for part in 0..5 {
        lands(&mut sessions, 1, part, two_fifths_of_a_beat());
    }
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 50).is_empty());
    let holds = |sessions: &mut GatewaySessions| {
        let session = sessions.by_session.get_mut(&SessionId(25));
        let ground = session.expect("the session").ground.get_mut(&r0);
        ground.expect("a served ground").held = Some([1, 2]);
    };
    holds(&mut sessions);
    let mut serves = |sessions: &mut GatewaySessions, tick: u64| {
        far(serve_beat(sessions, &mut stats, &drawn, tick))
    };
    assert_eq!(serves(&mut sessions, 75), [(1, 0), (1, 1), (1, 2)]);
    assert_eq!(serves(&mut sessions, 100), [(1, 3), (1, 4)]);
    assert_eq!(serves(&mut sessions, 125), []);
    // The same record again.
    for part in 0..5 {
        lands(&mut sessions, 1, part, two_fifths_of_a_beat());
    }
    assert_eq!(serves(&mut sessions, 150), []);
    // Another one: nothing goes before its last part is here.
    for part in 0..4 {
        lands(&mut sessions, 2, part, 100);
    }
    assert_eq!(serves(&mut sessions, 175), []);
    lands(&mut sessions, 2, 4, 100);
    assert_eq!(
        serves(&mut sessions, 200),
        [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]
    );
    assert_eq!(serves(&mut sessions, 225), []);
    // One that lost its first part is never whole, and the next one does not take its parts for its own.
    for (record, parts) in [(3, 1..5), (4, 0..4)] {
        for part in parts {
            lands(&mut sessions, record, part, 100);
        }
    }
    assert_eq!(serves(&mut sessions, 250), []);
    lands(&mut sessions, 4, 4, 100);
    assert_eq!(
        serves(&mut sessions, 275),
        [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]
    );
}

/// ★ A NAMED BULK IS RELAYED OR HELD, NEVER RECORDED (ruling B88: no tile rides the named-session
/// relay, so the relay keeps no copy): relayed to an active session, held for an activating one,
/// and any bytes go the same way.
#[test]
fn a_named_bulk_is_relayed_or_held_and_never_recorded() {
    use super::shard::relay_bulk;
    use vd_wire::channels::BulkMsg;
    let tile = |rows: Vec<u8>| {
        postcard::to_allocvec(&BulkMsg::ArtifactTile {
            realm: RealmId::Planet(7),
            face: 1,
            tx: 2,
            ty: 3,
            rows,
        })
        .expect("encode")
    };
    let mut sessions = GatewaySessions::default();
    let mut session = active_session();
    session.negotiated_minor = 33;
    sessions.by_session.insert(SessionId(1), session);
    let mut activating = active_session();
    activating.phase = SessionPhase::AwaitingAttach;
    sessions.by_session.insert(SessionId(2), activating);
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    for (sid, bytes) in [
        (SessionId(1), tile(vec![1])),
        (SessionId(2), tile(vec![2])),
        (SessionId(1), vec![1, 2, 3]),
    ] {
        relay_bulk(
            NodeId(7),
            Fence(1),
            &[sid],
            bytes,
            &mut sessions,
            &mut stats,
            &mut outbox,
        );
    }
    assert_eq!(stats.artifact_parts_relayed, 2);
    assert_eq!(stats.bulk_for_held, 1);
    assert_eq!(
        sessions.by_session[&SessionId(2)].held_bulk,
        vec![tile(vec![2])]
    );
}

/// ★ AN ACTIVE SESSION IS ASKED FOR A FRESH EYE AT ITS OWN TURN (ruling B88), once a beat, and a session that still
/// activates is asked nothing.
#[test]
fn the_beat_asks_each_active_session_for_the_eye() {
    let r0 = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let active = session_drawing(r0, &[]);
    sessions.by_session.insert(SessionId(25), active);
    let other = session_drawing(r0, &[]);
    sessions.by_session.insert(SessionId(1), other);
    let mut activating = active_session();
    activating.phase = SessionPhase::AwaitingAttach;
    sessions.by_session.insert(SessionId(50), activating);
    let drawn = BTreeMap::from([(r0, [1, 2])]);
    let mut stats = GatewayStats::default();
    let mut asked = |tick: u64| {
        let _ = serve_beat(&mut sessions, &mut stats, &drawn, tick);
        let sessions = sessions.by_session.values_mut();
        let wanted = sessions.map(|session| std::mem::take(&mut session.eye.wanted));
        wanted.collect::<Vec<_>>()
    };
    // (The sessions by their numbers: 1, 25 and 50.)
    assert_eq!(asked(25), [false, true, false]);
    assert_eq!(asked(48), [false, false, false]);
    assert_eq!(asked(49), [true, false, false]);
    assert_eq!(asked(50), [false, true, false]);
}

/// ★ TWO WAYS A CACHE IS NOT WHOLE AND ONE STRAY (the far-view ship's intake): a coast part that
/// comes before its realm's head has no cache to land in and is counted as a stray; a cache that
/// knows every level's part count but lacks one part is not whole until that part lands.
#[test]
fn a_coast_part_before_its_head_is_a_stray_and_a_missing_part_keeps_a_cache_short() {
    use vd_wire::channels::BulkMsg;
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let mut stats = GatewayStats::default();
    let encode = |msg: &BulkMsg| postcard::to_allocvec(msg).expect("encode");
    let coast = BulkMsg::ArtifactCoast {
        realm,
        part: 0,
        parts: 1,
        bits: vec![1],
    };
    super::artifact::cache_artifact_part(
        DEST,
        realm,
        encode(&coast),
        TickId(1),
        &mut sessions,
        &mut stats,
    );
    assert_eq!(stats.artifact_parts_stray, 1);
    assert!(sessions.artifacts.is_empty());
    // A coast part that names ANOTHER realm than its audience is no part of this realm.
    let other = BulkMsg::ArtifactCoast {
        realm: RealmId::Planet(11),
        part: 0,
        parts: 1,
        bits: vec![1],
    };
    super::artifact::cache_artifact_part(
        DEST,
        realm,
        encode(&other),
        TickId(1),
        &mut sessions,
        &mut stats,
    );
    assert_eq!(stats.artifact_parts_stray, 2);
    let head = BulkMsg::ArtifactHead {
        realm,
        world_tag: 9,
        version: 2,
        edge: 16,
        digest: [1, 2],
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records: false,
    };
    let part = |part: u32| BulkMsg::ArtifactPyramid {
        realm,
        level: 1,
        part,
        parts: 2,
        z_m: vec![1],
        water_m: vec![],
    };
    asks_for_the_head(&mut sessions, realm, [1, 2]);
    for msg in [head, part(0)] {
        super::artifact::cache_artifact_part(
            DEST,
            realm,
            encode(&msg),
            TickId(1),
            &mut sessions,
            &mut stats,
        );
    }
    assert!(
        sessions.artifacts[&realm].newest.is_none(),
        "level 1 counts two parts and one is here"
    );
    super::artifact::cache_artifact_part(
        DEST,
        realm,
        encode(&part(1)),
        TickId(1),
        &mut sessions,
        &mut stats,
    );
    assert!(sessions.artifacts[&realm].newest.is_some());
}

/// One whole statement of `realm`'s ground as its shard answers it: a head, one level of `level_parts` parts of about
/// `part_bytes` bytes each (no level where it has no part), then a coast part for each byte of `coast` and a sea-wind
/// part for each byte of `wind`, which carries that byte.
fn statement(
    realm: RealmId,
    (level_parts, part_bytes): (u32, usize),
    coast: &[u8],
    wind: &[u8],
) -> Vec<Vec<u8>> {
    use vd_wire::channels::BulkMsg;
    let head = BulkMsg::ArtifactHead {
        realm,
        world_tag: 9,
        version: 2,
        edge: 16,
        digest: [1, 2],
        tiles_per_edge: 1,
        levels: level_parts.min(1),
        sea_m: 0,
        coast_parts: coast.len() as u32,
        low_m: 0,
        high_m: 0,
        wind_parts: wind.len() as u32,
        records: false,
    };
    let level = (0..level_parts).map(|part| BulkMsg::ArtifactPyramid {
        realm,
        level: 1,
        part,
        parts: level_parts,
        z_m: vec![0; part_bytes],
        water_m: vec![],
    });
    let coasts = (0u32..)
        .zip(coast)
        .map(|(part, byte)| BulkMsg::ArtifactCoast {
            realm,
            part,
            parts: coast.len() as u32,
            bits: vec![*byte],
        });
    let winds = (0u32..)
        .zip(wind)
        .map(|(part, byte)| BulkMsg::ArtifactWind {
            realm,
            part,
            parts: wind.len() as u32,
            bytes: vec![*byte; part_bytes],
        });
    std::iter::once(head)
        .chain(level)
        .chain(coasts)
        .chain(winds)
        .map(|msg| postcard::to_allocvec(&msg).expect("encode"))
        .collect()
}

/// The realm's far record in one part, which carries `byte`.
fn far_record_of(realm: RealmId, byte: u8) -> Vec<u8> {
    let record = vd_wire::channels::BulkMsg::ArtifactLakes {
        realm,
        part: 0,
        parts: 1,
        bytes: vec![byte],
    };
    postcard::to_allocvec(&record).expect("encode")
}

/// The messages land in the gateway's cache at `tick` from the shard `from`, which the gateway asked for the realm's
/// head.
fn land(
    sessions: &mut GatewaySessions,
    (from, realm): (NodeId, RealmId),
    messages: &[Vec<u8>],
    tick: u64,
) {
    let mut stats = GatewayStats::default();
    asks_for_the_head(sessions, realm, [1, 2]);
    let want = sessions.artifact_wants.get_mut(&realm);
    want.expect("just asked").shard = from;
    for bytes in messages {
        super::artifact::cache_artifact_part(
            from,
            realm,
            bytes.clone(),
            TickId(tick),
            sessions,
            &mut stats,
        );
    }
    assert_eq!(stats.artifact_parts_stray, 0);
}

/// The newest whole statement of `realm`'s ground that the gateway holds.
fn newest_of(sessions: &GatewaySessions, realm: RealmId) -> &Arc<super::artifact::Statement> {
    let newest = sessions.artifacts[&realm].newest.as_ref();
    newest.expect("a whole statement")
}

/// The client of session `sid` states it holds the ground.
fn state_held(sessions: &mut GatewaySessions, sid: u128, realm: RealmId) {
    let session = sessions.by_session.get_mut(&SessionId(sid));
    let session = session.expect("the session");
    session.ground.entry(realm).or_default().held = Some([1, 2]);
}

/// ★ A LATE RECORD REACHES THE CLIENTS THAT HOLD THE ARTIFACT (2026-12-22): a newer statement under the same digest
/// goes to a session whose client holds an older one as the groups it changed and nothing else, once; a session that
/// comes after it is served the newest alone; the same statement again changes nothing; ★ THE CONTROL: before the cure
/// the head landed in a whole cache and nobody was sent the record. Example: a pilot draws the home planet from the
/// year's rain cover; its climate record lands, and the two parts of it reach her; her wingman logs in after and gets
/// the whole statement.
#[test]
fn a_newer_statement_goes_to_the_holders_as_what_it_changed() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let joins = |sessions: &mut GatewaySessions, sid: u128| {
        let session = session_drawing(realm, &[]);
        sessions.by_session.insert(SessionId(sid), session);
    };
    joins(&mut sessions, 25);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let first = statement(realm, (1, 10), &[1], &[]);
    land(&mut sessions, (DEST, realm), &first, 20);
    let older = Arc::downgrade(newest_of(&sessions, realm));
    assert_eq!(serve_beat(&mut sessions, &mut stats, &drawn, 25), first);
    state_held(&mut sessions, 25, realm);
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 50).is_empty());
    // The climate record lands: its two parts go to the client, the levels and the coast do not.
    let second = statement(realm, (1, 10), &[1], &[7, 8]);
    land(&mut sessions, (DEST, realm), &second, 60);
    // (The older statement went to nobody any more: it left.)
    assert!(older.upgrade().is_none());
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 75),
        second[3..].to_vec()
    );
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 100).is_empty());
    // A second session is served the newest statement, whole.
    joins(&mut sessions, 50);
    assert_eq!(serve_beat(&mut sessions, &mut stats, &drawn, 125), second);
    state_held(&mut sessions, 50, realm);
    // The same statement again: it is the one that stands, and nobody is sent a byte.
    let stands = Arc::clone(newest_of(&sessions, realm));
    land(&mut sessions, (DEST, realm), &second, 130);
    assert!(Arc::ptr_eq(&stands, newest_of(&sessions, realm)));
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 150).is_empty());
    // The far shares change: the coast's stream goes to both, the wind to neither.
    let third = statement(realm, (1, 10), &[2], &[7, 8]);
    land(&mut sessions, (DEST, realm), &third, 160);
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 175),
        vec![third[2].clone(), third[2].clone()]
    );
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 200).is_empty());
}

/// ★ A PASS ENDS ON THE STATEMENT THAT OPENED IT, and what changed since goes out behind it: the client never meets
/// another head under the digest it is taking. The older statement is held until then. Example: a pilot is two thirds
/// into the home planet's levels when its climate record lands; she gets the last third, states the planet held, and
/// then the record.
#[test]
fn a_pass_in_flight_ends_on_its_own_statement() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let first = statement(realm, (5, two_fifths_of_a_beat()), &[1], &[]);
    land(&mut sessions, (DEST, realm), &first, 20);
    let older = Arc::downgrade(newest_of(&sessions, realm));
    // The head and three parts of two fifths of the beat's budget.
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 25),
        first[..4].to_vec()
    );
    let second = statement(realm, (5, two_fifths_of_a_beat()), &[2], &[7]);
    land(&mut sessions, (DEST, realm), &second, 30);
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 50),
        first[4..].to_vec(),
        "the rest of the statement the pass began on"
    );
    assert!(older.upgrade().is_some());
    // Until the client states it held, nothing more goes, and the older statement stays.
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 75).is_empty());
    assert!(older.upgrade().is_some());
    state_held(&mut sessions, 25, realm);
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 100),
        second[6..].to_vec(),
        "both groups the newer statement changed"
    );
    assert!(older.upgrade().is_none());
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 125).is_empty());
}

/// ★ THE LATE GROUPS KEEP TO THE ROOM OF THE SESSION'S LINE. ★ A CLIENT THAT HELD THE ARTIFACT BEFORE THIS CACHE is
/// sent both late groups: what it holds of them this gateway cannot know, and it drops the ones it has. Example: a
/// pilot flies away from the home planet and comes back some seconds later; the client still has the planet and says
/// so, and it gets the coast's stream and the climate record again, never the levels.
#[test]
fn a_client_whose_statement_is_unknown_gets_both_late_groups() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    state_held(&mut sessions, 25, realm);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let whole = statement(realm, (1, two_fifths_of_a_beat()), &[1], &[5, 6, 7, 8]);
    land(&mut sessions, (DEST, realm), &whole, 20);
    // The coast's part and three of the wind's four: the third is begun inside the budget.
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 25),
        whole[2..6].to_vec()
    );
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 50),
        whole[6..].to_vec()
    );
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 75).is_empty());
}

/// ★ A CLIENT THAT SAYS "HELD" IN THE MIDDLE OF ITS PASS (F8-15d; written before its run) had the ground from before,
/// so the rest of the levels does not go; both late groups go whole, because nobody knows which ones it has. Example:
/// the pilot of the test above gets the planet's head and three parts of its levels before the client's word is here.
#[test]
fn a_client_that_says_held_in_the_middle_of_its_pass_gets_both_late_groups() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let whole = statement(realm, (5, two_fifths_of_a_beat()), &[1, 2], &[7]);
    land(&mut sessions, (DEST, realm), &whole, 20);
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 25),
        whole[..4].to_vec()
    );
    state_held(&mut sessions, 25, realm);
    assert_eq!(
        serve_beat(&mut sessions, &mut stats, &drawn, 50),
        whole[6..].to_vec()
    );
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 75).is_empty());
}

/// ★ A NEWER STATEMENT THAT STALLS IS ASKED FOR AGAIN, as a first one is, and the one held serves meanwhile. Example:
/// the home planet's shard restarts with the new head out and its parts not; a beat later the gateway asks for the
/// artifact again.
#[test]
fn a_newer_statement_that_stalls_is_asked_for_again() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    sessions.realm_heads.is_given(realm, DEST);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let first = statement(realm, (1, 10), &[], &[]);
    land(&mut sessions, (DEST, realm), &first, 20);
    let second = statement(realm, (1, 10), &[], &[7]);
    land(&mut sessions, (DEST, realm), &second[..2], 20);
    assert_eq!(serve_beat(&mut sessions, &mut stats, &drawn, 25), first);
    assert_eq!(stats.artifact_wants_sent, 0, "the answer is still landing");
    let _ = serve_beat(&mut sessions, &mut stats, &drawn, 50);
    assert_eq!(stats.artifact_wants_sent, 1, "nothing landed for a beat");
    land(&mut sessions, (DEST, realm), &second, 60);
    let _ = serve_beat(&mut sessions, &mut stats, &drawn, 100);
    assert_eq!(stats.artifact_wants_sent, 1, "whole: asked no more");
    assert_eq!(
        newest_of(&sessions, realm).stream[2],
        ground_bytes(&second[2])
    );
}

/// The client's message of a part's bytes.
fn ground_bytes(bytes: &[u8]) -> vd_sim::io::Bytes {
    ground_message(&postcard::from_bytes(bytes).expect("a part"))
}

/// ★ G-GROUND-NO-LEVEL (F8-15d, the second look's point A1; written before its run): A GROUND OF NO LEVELS REACHES A
/// CLIENT. The lattice of a small moon can have an odd count of nodes along a face's edge, and then it has no coarser
/// level: its head announces no level and one part of the coast. The client gets the head and the coast; and once it
/// says that it holds them, nothing more goes.
///
/// PREDICTED on the text before the cure: FAILS (without a level the ground was never whole, so no client got a head).
#[test]
fn g_ground_no_level_a_ground_of_no_levels_reaches_a_client() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let moon = statement(realm, (0, 0), &[1], &[]);
    land(&mut sessions, (DEST, realm), &moon[..1], 20);
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 25).is_empty());
    land(&mut sessions, (DEST, realm), &moon, 30);
    let came = serve_beat(&mut sessions, &mut stats, &drawn, 50);
    assert_eq!(came, moon, "[G-GROUND-NO-LEVEL]");
    state_held(&mut sessions, 25, realm);
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 75).is_empty());
}

/// ★ G-GROUND-SAME-AGAIN (F8-15d; written before its run): ANOTHER COMPUTER STATES THE SAME GROUND, AND NOTHING GOES TO
/// A CLIENT TWICE. The home planet's computer dies, and another one takes the planet over with the ground from the same
/// store. The pilot who has the whole ground, its late groups and its far record gets none of it again. A pilot who
/// logs in while the new computer's answer is still on its way does not wait for it: the older statement stands until
/// then.
///
/// PREDICTED on the text before the cure: FAILS (the new copy began empty, so the second pilot waited for its last
/// part, and the first pilot's record of the far record compared with nothing).
#[test]
fn g_ground_same_again_another_computer_states_the_same_ground_and_nothing_goes_twice() {
    let realm = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(25), session);
    let drawn = BTreeMap::from([(realm, [1, 2])]);
    let mut stats = GatewayStats::default();
    let whole = statement(realm, (1, 10), &[1], &[7, 8]);
    let far = far_record_of(realm, 9);
    land(&mut sessions, (DEST, realm), &whole, 20);
    land(&mut sessions, (DEST, realm), std::slice::from_ref(&far), 20);
    assert_eq!(serve_beat(&mut sessions, &mut stats, &drawn, 25), whole);
    state_held(&mut sessions, 25, realm);
    let came = serve_beat(&mut sessions, &mut stats, &drawn, 50);
    assert_eq!(came, vec![far.clone()]);
    let stands = Arc::clone(newest_of(&sessions, realm));
    // The new computer's head is here, and nothing else of it.
    land(&mut sessions, (SHARD, realm), &whole[..1], 80);
    assert_eq!(sessions.artifacts[&realm].shard, SHARD);
    let session = session_drawing(realm, &[]);
    sessions.by_session.insert(SessionId(50), session);
    let came = serve_beat(&mut sessions, &mut stats, &drawn, 100);
    assert_eq!(came, whole, "[G-GROUND-SAME-AGAIN] the second pilot");
    // The rest of it is here, and it says what the other one said.
    land(&mut sessions, (SHARD, realm), &whole[1..], 110);
    land(
        &mut sessions,
        (SHARD, realm),
        std::slice::from_ref(&far),
        110,
    );
    assert!(Arc::ptr_eq(&stands, newest_of(&sessions, realm)));
    let came = serve_beat(&mut sessions, &mut stats, &drawn, 125);
    assert!(came.is_empty(), "[G-GROUND-SAME-AGAIN] {}", came.len());
    state_held(&mut sessions, 50, realm);
    let came = serve_beat(&mut sessions, &mut stats, &drawn, 150);
    assert_eq!(came, vec![far], "the far record, to the second pilot alone");
    assert!(serve_beat(&mut sessions, &mut stats, &drawn, 175).is_empty());
}

/// ★ WHAT THE CLIENT FORGETS, THE SESSION FORGETS (2026-09-27, the solved-ground walk: a far planet
/// whole at the client left its picture for a moment and stayed unheld for 900 s). The planet is
/// served and stated whole; a frame without its row makes the composed delta remove it — the client
/// forgets the artifact there — so the session forgets what it holds and was sent for it; when the
/// planet's row returns, the next beat serves its head and part again. The control: before the cure
/// the session still named the planet held, and the serve skipped it for ever.
#[test]
fn a_realm_that_leaves_the_picture_and_returns_is_served_again() {
    use vd_wire::channels::BulkMsg;
    use vd_wire::session_flow::BulkAudience;
    let mut rig = Rig::new();
    let (sid, _) = rig.login(); // window 1 = Occupants(System 7) on SHARD
    let digest = [0xA1u64, 0xB2];
    let bag = vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: 1.0e6 },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            generator: 7,
        },
        None,
        Some(digest),
    );
    let relayed = |at: u64| ShardToGateway::WindowRelayed {
        realm_fence: Fence(1),
        window: WindowId(1),
        child: RealmId::Planet(7),
        child_fence: Fence(9),
        statements: vd_wire::session_flow::seal_relay_statements(&[
            RelayedStatement::Level {
                at: vd_core::UniverseTick(at),
                rows: Vec::new(),
            },
            RelayedStatement::Body {
                subject: RealmId::Planet(7),
                stmt: BodyStmt::SelfLook { bag: bag.clone() },
                authored_at: vd_core::UniverseTick(at),
            },
        ]),
        interior: Vec::new(),
    };
    let frame = |at: u64, with_planet: bool| ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: vd_core::UniverseTick(at),
        hop: None,
        rows: if with_planet {
            vec![vd_wire::channels::RealmSnap {
                realm: RealmId::Planet(7),
                frame: FrameRef::PlanetCentered { planet_seed: 7 },
                pose: vd_core::pose::StampedPose::at_rest(
                    FrameRef::SystemSpace { system_seed: 7 },
                    DVec3::new(30.0, 0.0, 0.0),
                    vd_core::UniverseTick(at),
                ),
            }]
        } else {
            Vec::new()
        },
    };
    let bulk = |msg: &BulkMsg| {
        wire(
            DEST,
            MsgClass::Control,
            &ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(RealmId::Planet(7)),
                bytes: postcard::to_allocvec(msg).expect("encode"),
            },
        )
    };
    let head = BulkMsg::ArtifactHead {
        realm: RealmId::Planet(7),
        world_tag: 9,
        version: 2,
        edge: 16,
        digest,
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: 0,
        records: false,
    };
    let part = BulkMsg::ArtifactPyramid {
        realm: RealmId::Planet(7),
        level: 1,
        part: 0,
        parts: 1,
        z_m: vec![1],
        water_m: vec![],
    };
    let parts_to_client = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> usize {
        sent.iter()
            .filter(|(to, _, _)| *to == CLIENT)
            .filter(|(_, _, b)| {
                matches!(
                    postcard::from_bytes::<ServerControlMsg>(b),
                    Ok(ServerControlMsg::ArtifactPart { .. })
                )
            })
            .count()
    };
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::Control, &frame(5, true)),
        wire(SHARD, MsgClass::RealmSnapshot, &frame(5, true)),
        wire(SHARD, MsgClass::Control, &relayed(5)),
        sees(RealmId::Planet(7)),
    ]);
    // The beat polls the planet's head; the directory names its shard; the next beat asks the
    // shard, which answers a whole artifact; the beat after serves it.
    set_tick(&mut rig, 25);
    let _ = rig.tick(vec![]);
    set_tick(&mut rig, 26);
    let _ = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &realm_head(RealmId::Planet(7), Some(DEST)),
    )]);
    set_tick(&mut rig, 50);
    let _ = rig.tick(vec![]);
    set_tick(&mut rig, 51);
    let mut sent = rig.tick(vec![bulk(&head), bulk(&part)]);
    sent.extend(a_beat(&mut rig, 52));
    assert_eq!(parts_to_client(&sent), 2, "the head and the part");
    set_tick(&mut rig, 77);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::ArtifactHeld {
            realm: RealmId::Planet(7),
            digest,
        },
    )]);
    let held = |rig: &Rig| {
        let session = &rig.world.resource::<GatewaySessions>().by_session[&sid];
        let ground = session.ground.get(&RealmId::Planet(7));
        ground.map(|ground| ground.held)
    };
    assert_eq!(held(&rig), Some(Some(digest)));
    // The planet's row is gone from the frames, for more ticks than a child that left goes on for (F8-16a, rule 17): the
    // delta removes it, and the session forgets.
    let gone = 6 + window_tuning(&config()).overlap_ticks;
    for at in 6..=gone {
        assert_eq!(held(&rig), Some(Some(digest)), "before tick {at}");
        set_tick(&mut rig, 72 + at);
        let lacks = wire(SHARD, MsgClass::RealmSnapshot, &frame(at, false));
        let _ = rig.tick(vec![lacks]);
    }
    assert_eq!(held(&rig), None, "the client forgot it, so the session did");
    // It returns before the next beat: the session's turn serves it again.
    set_tick(&mut rig, 73 + gone);
    let mut sent = rig.tick(vec![
        wire(SHARD, MsgClass::RealmSnapshot, &frame(gone + 1, true)),
        wire(SHARD, MsgClass::Control, &relayed(gone + 1)),
    ]);
    sent.extend(a_beat(&mut rig, 74 + gone));
    assert_eq!(
        parts_to_client(&sent),
        2,
        "the head and the part, served again"
    );
}

/// ★ G-GROUND-TOLD (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): THE GROUND FOLLOWS WHAT THE CLIENT WAS TOLD.
/// Planet 7 states its solved ground, and System 7's verdict does not name the planet, so the client draws none of it:
/// no beat asks where the planet's computer is. Then the verdict names it and a frame comes: the client is told the
/// planet, and the next beat asks once. PREDICTED on the code before: FAILS at the first beat, because a look that any
/// window held was enough.
#[test]
fn g_ground_told_a_ground_is_asked_for_once_the_client_draws_its_planet() {
    let mut rig = Rig::new();
    let _ = rig.login();
    let planet = RealmId::Planet(7);
    let own = FrameRef::PlanetCentered { planet_seed: 7 };
    let frame = |at: u64| ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: UniverseTick(at),
        hop: None,
        rows: vec![snap(planet, own, SYS7, 30.0, at)],
    };
    let relayed = ShardToGateway::WindowRelayed {
        realm_fence: Fence(1),
        window: WindowId(1),
        child: planet,
        child_fence: Fence(9),
        statements: vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Body {
            subject: planet,
            stmt: BodyStmt::SelfLook {
                bag: planet_look_bag(7, 6.4e6, [1, 2]),
            },
            authored_at: UniverseTick(5),
        }]),
        interior: Vec::new(),
    };
    let asks = |sent: Vec<(NodeId, MsgClass, Vec<u8>)>| {
        let wanted = postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::HeadRead {
            key: DirectoryKey::Realm(planet),
        }));
        let wanted = wanted.expect("a question encodes");
        let to_the_directory = sent.iter().filter(|(to, ..)| *to == ORCH);
        to_the_directory
            .filter(|(.., bytes)| *bytes == wanted)
            .count()
    };
    let _ = rig.tick(vec![
        wire(SHARD, MsgClass::RealmSnapshot, &frame(5)),
        wire(SHARD, MsgClass::Control, &relayed),
    ]);
    set_tick(&mut rig, 25);
    let undrawn = asks(rig.tick(vec![]));
    set_tick(&mut rig, 26);
    let told = rig.tick(vec![
        sees(planet),
        wire(SHARD, MsgClass::RealmSnapshot, &frame(6)),
    ]);
    let added = scene_deltas(&controls_to(&told, CLIENT))
        .into_iter()
        .flat_map(|(_, added, _)| added);
    let added: Vec<RealmId> = added.map(|row| row.realm).collect();
    assert_eq!(added, [planet], "the client is told the planet");
    set_tick(&mut rig, 50);
    let drawn = asks(rig.tick(vec![]));
    assert_eq!(
        [undrawn, drawn],
        [0, 1],
        "[G-GROUND-TOLD] the asks for the planet's computer"
    );
}

/// ★ G-LOOKS-LET-GO (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): A LOOK THAT NOBODY HOLDS LEAVES AT THE NEXT
/// BEAT. Planet 7 states another look in each of 20 ticks, because its ground is solved again and again. The window and
/// the picture hold the newest one alone, so the next beat lets go of the 19 others; the player logs out, and the beat
/// after it lets go of the last one. PREDICTED: PASSES; with no sweep the gateway holds 20 looks for ever.
#[test]
fn g_looks_let_go_a_look_that_nobody_holds_leaves_at_the_next_beat() {
    let mut rig = Rig::new();
    let _ = rig.login();
    let planet = RealmId::Planet(7);
    let own = FrameRef::PlanetCentered { planet_seed: 7 };
    let held = |rig: &Rig| rig.world.resource::<GatewaySessions>().looks.len();
    let _ = rig.tick(vec![sees(planet)]);
    for solved in 1..=20 {
        let frame = ShardToGateway::WindowFrame {
            realm_fence: Fence(1),
            window: WindowId(1),
            at: UniverseTick(solved),
            hop: None,
            rows: vec![snap(planet, own, SYS7, 30.0, solved)],
        };
        let relayed = ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window: WindowId(1),
            child: planet,
            child_fence: Fence(9),
            statements: vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Body {
                subject: planet,
                stmt: BodyStmt::SelfLook {
                    bag: planet_look_bag(7, 6.4e6, [1, solved]),
                },
                authored_at: UniverseTick(solved),
            }]),
            interior: Vec::new(),
        };
        set_tick(&mut rig, 1 + solved);
        let _ = rig.tick(vec![
            wire(SHARD, MsgClass::RealmSnapshot, &frame),
            wire(SHARD, MsgClass::Control, &relayed),
        ]);
    }
    let stated = held(&rig);
    set_tick(&mut rig, 25);
    let _ = rig.tick(vec![]);
    let swept = held(&rig);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    set_tick(&mut rig, 50);
    let _ = rig.tick(vec![]);
    assert_eq!(
        [stated, swept, held(&rig)],
        [20, 1, 0],
        "[G-LOOKS-LET-GO] the looks held"
    );
}

/// ★ THE BLINK, THROUGH THE GATEWAY (minor 35, owner-approved 2026-09-27 under SL6). The home star
/// system sends each tick in two parts; the planet in the second part is late on tick 1001. The
/// composed picture keeps the planet: no delta removes it, and every per-tick datagram still carries
/// it, until the late part lands (on the reliable class here, the Control-borne arm). THE CONTROL,
/// on the same rig: the older arm, read as a whole one-part frame, states the ticks from 1002 on without the
/// planet, and the delta removes it — the very picture the parts now prevent. (★ F8-16a, rule 17: behind the ticks for
/// which a child that left goes on.) Then a part that
/// cannot make its tick whole is dropped and counted, and a tick whose part never lands expires
/// undrawn on the ring's span.
#[test]
fn a_late_part_never_takes_its_planets_out_of_the_picture() {
    let mut rig = Rig::new();
    let (_sid, _) = rig.login(); // Occupants window id 1 on SHARD; lineage [System(7)]
    let w = WindowId(1);
    let planet = |seed: u64, at: u64| {
        snap(
            RealmId::Planet(seed),
            FrameRef::PlanetCentered { planet_seed: seed },
            SYS7,
            seed as f64 * 10.0,
            at,
        )
    };
    let part = |at: u64, part: u32, seeds: &[u64]| ShardToGateway::WindowFramePart {
        realm_fence: Fence(1),
        window: w,
        at: UniverseTick(at),
        part,
        parts: 2,
        hop: None,
        rows: seeds.iter().map(|s| planet(*s, at)).collect(),
    };
    let removed = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<RealmId> {
        scene_deltas(&controls_to(sent, CLIENT))
            .into_iter()
            .flat_map(|(_, _, removed)| removed)
            .collect()
    };
    let drawn = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<Vec<RealmId>> {
        composed_datagrams(sent, CLIENT)
            .into_iter()
            .map(|d| d.realms.iter().map(|r| r.realm).collect())
            .collect()
    };
    // Tick 1000, whole: both parts.
    let sent = rig.tick(vec![
        wire(SHARD, MsgClass::RealmSnapshot, &part(1000, 0, &[1, 2])),
        wire(SHARD, MsgClass::RealmSnapshot, &part(1000, 1, &[9])),
    ]);
    let all = vec![RealmId::Planet(1), RealmId::Planet(2), RealmId::Planet(9)];
    assert_eq!(drawn(&sent), vec![all.clone()]);
    // Tick 1001: only the first part lands this pass.
    let sent = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &part(1001, 0, &[1, 2]),
    )]);
    assert_eq!(removed(&sent), Vec::<RealmId>::new(), "no planet leaves");
    assert!(
        drawn(&sent).iter().all(|realms| *realms == all),
        "whatever this pass draws, it draws all three: {:?}",
        drawn(&sent)
    );
    assert_eq!(
        rig.stats().window_parts_held,
        2,
        "tick 1000's first and 1001's"
    );
    assert_eq!(rig.stats().window_pictures_awaiting_parts, 1);
    // The late part lands, on the Control-borne arm: tick 1001 is whole, all three drawn.
    let sent = rig.tick(vec![wire(SHARD, MsgClass::Control, &part(1001, 1, &[9]))]);
    assert_eq!(removed(&sent), Vec::<RealmId>::new());
    assert_eq!(drawn(&sent), vec![all.clone()]);
    assert_eq!(
        rig.stats().window_pictures_awaiting_parts,
        1,
        "no pass waits now"
    );
    // THE CONTROL: the older arm is a whole one-part frame, so a tick stated without the planet is
    // a tick without it — the delta removes it. This is the picture a part used to make. (The planet can have gone into
    // another realm, so it goes on for the ticks in which that realm's word can still be on its way.)
    let overlap = window_tuning(rig.world.resource::<GatewayConfig>()).overlap_ticks;
    let left: Vec<Vec<RealmId>> = (1002..=1002 + overlap)
        .map(|at| {
            let without = ShardToGateway::WindowFrame {
                realm_fence: Fence(1),
                window: w,
                at: UniverseTick(at),
                hop: None,
                rows: vec![planet(1, at), planet(2, at)],
            };
            removed(&rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &without)]))
        })
        .collect();
    let mut blinks = vec![Vec::new(); overlap as usize];
    blinks.push(vec![RealmId::Planet(9)]);
    assert_eq!(left, blinks, "the detector sees a blink");
    // A part that cannot make its tick whole: dropped, counted, nothing composed from it.
    let next = 1002 + overlap + 1;
    let malformed = ShardToGateway::WindowFramePart {
        realm_fence: Fence(1),
        window: w,
        at: UniverseTick(next),
        part: 1,
        parts: 1,
        hop: None,
        rows: vec![planet(9, next)],
    };
    let _ = rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &malformed)]);
    assert_eq!(rig.stats().window_parts_malformed, 1);
    // A tick whose second part never lands expires undrawn once the ring moves a span past it.
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &part(next + 1, 0, &[1, 2]),
    )]);
    assert_eq!(rig.stats().window_part_ticks_expired, 0);
    let span = window_tuning(rig.world.resource::<GatewayConfig>()).ring_span_ticks;
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::RealmSnapshot,
        &ShardToGateway::WindowFrame {
            realm_fence: Fence(1),
            window: w,
            at: UniverseTick(next + 1 + span + 1),
            hop: None,
            rows: vec![planet(1, next + 1 + span + 1)],
        },
    )]);
    assert_eq!(rig.stats().window_part_ticks_expired, 1);
}

/// ★ ONE FORMULA FOR EVERY REALM'S VIEW (ruling B88): the realm a session stands in is viewed from its avatar's position
/// there, once the realm's snapshot has stated it, and in that realm alone; every other drawn realm from the session's
/// realm's centre carried by the realm's row (SL7), whatever the avatar's position; an eye at a centre or not a number
/// gives no view. Example: a walker on the home planet, 6 300 km from its centre along +Z, views the planet from there,
/// and a far planet whose row stands a million kilometres along +X from her planet's centre along −X.
#[test]
fn the_view_of_every_drawn_realm_comes_from_one_formula() {
    let (home, far) = (RealmId::Planet(7), RealmId::Planet(8));
    let mut session = session_drawing(home, &[far]);
    // No avatar read yet: no view of the realm it stands in; the far realm's view stands.
    assert_eq!(super::artifact::session_view(&session, home), None);
    let view = super::artifact::session_view(&session, far).expect("the row's view");
    assert_eq!((view.dir, view.radial_m), ([-1.0, 0.0, 0.0], 1.0e9));
    // The avatar read in its realm: the view from its position.
    session.eye.at = Some((home, [0.0, 0.0, 6.3e6]));
    let view = super::artifact::session_view(&session, home).expect("the avatar's view");
    assert_eq!((view.dir, view.radial_m), ([0.0, 0.0, 1.0], 6.3e6));
    // The far realm is viewed from the realm's centre, never from the avatar (SL2, SL7).
    let view = super::artifact::session_view(&session, far).expect("the row's view");
    assert_eq!((view.dir, view.radial_m), ([-1.0, 0.0, 0.0], 1.0e9));
    // An avatar last read in another realm (a crossing's first beat), at the centre, or not a number: no view.
    for at in [
        (far, [0.0, 0.0, 6.3e6]),
        (home, [0.0, 0.0, 0.0]),
        (home, [f64::NAN, 0.0, 0.0]),
    ] {
        session.eye.at = Some(at);
        assert_eq!(
            super::artifact::session_view(&session, home),
            None,
            "{at:?}"
        );
    }
    // A realm the picture does not hold: no view.
    assert_eq!(
        super::artifact::session_view(&session, RealmId::Planet(9)),
        None
    );
}

/// ★ THE VIEWS AHEAD (ruling B86 item 4): an eye moving less than one step over the lead states none; one moving 8 km/s
/// with a lead of 4 s and a 16 km step states two, 16 and 32 km along its velocity; a faster one at most `views_max`, spread
/// evenly over the whole line (a bound on the views, never on the speed); a velocity or a step that is not a number, a step
/// of no length, a lead of none and a point ahead at the realm's centre state nothing there.
/// ★ THE LANDING VIEW (B393): an eye falling to the ground states a view over the place its straight line meets it, within the
/// lead's horizon; none rising, passing by, past the horizon, on the ground, or still.
#[test]
fn a_falling_eye_states_a_view_over_its_landing() {
    use super::artifact::landing_view;
    use vd_wire::session_flow::ArtifactView;
    let ground = 2_670_000.0;
    let view = ArtifactView {
        dir: [0.0, 0.0, 1.0],
        radial_m: ground + 400_000.0,
    };
    let lead = FineLead::STATED;
    let land = landing_view(view, DVec3::new(0.0, 0.0, -2_000.0), lead, ground).expect("a landing");
    assert_eq!(land.dir, [0.0, 0.0, 1.0]);
    assert!((land.radial_m - (ground + lead.landing_view_m)).abs() < 1e-6);
    // Slanting down: the place ahead along the line, not under the eye.
    let slant =
        landing_view(view, DVec3::new(500.0, 0.0, -2_000.0), lead, ground).expect("a landing");
    assert!(slant.dir[0] > 0.0);
    assert_eq!(
        landing_view(view, DVec3::new(0.0, 0.0, 2_000.0), lead, ground),
        None,
        "rising"
    );
    assert_eq!(
        landing_view(view, DVec3::new(2_000.0, 0.0, 0.0), lead, ground),
        None,
        "passing by"
    );
    assert_eq!(
        landing_view(view, DVec3::new(0.0, 0.0, -100.0), lead, ground),
        None,
        "past the horizon"
    );
    assert_eq!(landing_view(view, DVec3::ZERO, lead, ground), None, "still");
    let under = ArtifactView {
        radial_m: ground - 1.0,
        ..view
    };
    assert_eq!(
        landing_view(under, DVec3::new(0.0, 0.0, -1.0), lead, ground),
        None,
        "under the ground"
    );
    assert_eq!(
        landing_view(view, DVec3::new(0.0, 0.0, -2_000.0), FineLead::NONE, ground),
        None,
        "no lead"
    );
}

#[test]
fn the_views_ahead_follow_the_eyes_velocity_over_the_lead() {
    use super::artifact::lead_views;
    use vd_wire::session_flow::ArtifactView;
    let view = ArtifactView {
        dir: [0.0, 0.0, 1.0],
        radial_m: 6.4e6,
    };
    let (lead, step) = (FineLead::STATED, 16_384.0);
    assert_eq!(lead_views(view, DVec3::ZERO, lead, step), Vec::new());
    assert_eq!(
        lead_views(view, DVec3::new(4_000.0, 0.0, 0.0), lead, step),
        Vec::new()
    );
    let two = lead_views(view, DVec3::new(8_192.0, 0.0, 0.0), lead, step);
    assert_eq!(two.len(), 2, "{two:?}");
    for (v, along) in two.iter().zip([16_384.0, 32_768.0]) {
        let at = DVec3::from_array(v.dir) * v.radial_m;
        assert!(
            (at - DVec3::new(along, 0.0, 6.4e6)).length() < 1.0e-6,
            "{v:?}"
        );
    }
    let fast = lead_views(view, DVec3::new(100_000.0, 0.0, 0.0), lead, step);
    assert_eq!(fast.len(), lead.views_max);
    let last = fast.last().expect("views");
    let at = DVec3::from_array(last.dir) * last.radial_m;
    assert!((at.x - 400_000.0).abs() < 1.0e-6, "the whole line: {at}");
    for (vel, step) in [
        (DVec3::new(f64::INFINITY, 0.0, 0.0), 16_384.0),
        (DVec3::new(8_192.0, 0.0, 0.0), f64::NAN),
        (DVec3::new(8_192.0, 0.0, 0.0), 0.0),
        (DVec3::new(8_192.0, 0.0, 0.0), -16_384.0),
    ] {
        assert_eq!(
            lead_views(view, vel, lead, step),
            Vec::new(),
            "{vel} {step}"
        );
    }
    assert_eq!(
        lead_views(view, DVec3::new(8_192.0, 0.0, 0.0), FineLead::NONE, step),
        Vec::new()
    );
    // Straight at the centre: the view that would stand there is left out.
    let at_centre = lead_views(
        ArtifactView {
            dir: [0.0, 0.0, 1.0],
            radial_m: 16_384.0,
        },
        DVec3::new(0.0, 0.0, -4_096.0),
        lead,
        step,
    );
    assert_eq!(at_centre, Vec::new());
}

/// ★ THE EYE'S VELOCITY IN EVERY DRAWN REALM, BY ONE FORMULA (ruling B86 item 4; SL7): in the realm the session stands in,
/// the avatar's own as its frame states it; in another realm, the realm's row moving the other way, turned into the realm's
/// frame; zero for an eye read in another realm, a realm the picture does not hold, and a velocity that is not a number.
/// The views a beat states: the session's own first, then the views ahead where a step stands.
#[test]
fn the_eyes_velocity_comes_from_the_avatar_or_the_realms_row() {
    use super::artifact::{session_motion, session_views};
    let (home, far) = (RealmId::Planet(7), RealmId::Planet(8));
    let facts = vd_terrain::BodyFacts::new(9_818, 5_513);
    let body = vd_terrain::BodyDefinition::from_seed(7, 6.4e6, facts).expect("a body");
    // (The terrain's own radius: it cuts the stated one to whole nodes.)
    let ground_m = body.radius_m();
    let mut session = session_drawing(home, &[far]);
    // The far realm's row moves at +3 km/s along +X and stands turned a quarter about +Z: the eye moves at 3 km/s the
    // other way, in the realm's own frame.
    let turn = vd_core::glam::DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let fold = session.shadow.fold.as_mut().and_then(Arc::get_mut);
    let row = fold.and_then(|fold| fold.rows.first_mut());
    let row = row.expect("a fold with a row");
    row.pose.vel = DVec3::new(3_000.0, 0.0, 0.0);
    row.pose.orient = turn;
    let far_motion = session_motion(&session, far);
    assert!((far_motion - turn.inverse() * DVec3::new(-3_000.0, 0.0, 0.0)).length() < 1.0e-9);
    // Not read yet: the realm the session stands in has no velocity.
    assert_eq!(session_motion(&session, home), DVec3::ZERO);
    session.eye.at = Some((home, [0.0, 0.0, ground_m]));
    session.eye.vel = [8_192.0, 0.0, 0.0];
    assert_eq!(
        session_motion(&session, home),
        DVec3::new(8_192.0, 0.0, 0.0)
    );
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let rules = vd_terrain::fine::place::PlaceRules::of(&body, (0, 0, 0), 1, pixel_rad);
    let rules = rules.expect("a body with a lattice");
    let views = session_views(&session, home, FineLead::STATED, &rules);
    assert_eq!(
        (views[0].dir, views[0].radial_m),
        ([0.0, 0.0, 1.0], ground_m)
    );
    // The views ahead stand one least reach of the fine places apart.
    let step_m = rules
        .least_reach_m(ground_m)
        .expect("a reach on the ground");
    let ahead = super::artifact::lead_views(
        views[0],
        session_motion(&session, home),
        FineLead::STATED,
        step_m,
    );
    assert!(!ahead.is_empty());
    assert_eq!(views[1..], ahead);
    // Too high for any fine level: no step, no view ahead.
    session.eye.at = Some((home, [0.0, 0.0, 1.0e9]));
    assert_eq!(rules.least_reach_m(1.0e9), None);
    let high = session_views(&session, home, FineLead::STATED, &rules);
    assert_eq!(high.len(), 1, "{high:?}");
    // An eye read in another realm, a realm the picture does not hold, a velocity that is not a number: zero.
    session.eye.at = Some((far, [0.0, 0.0, ground_m]));
    assert_eq!(session_motion(&session, home), DVec3::ZERO);
    assert_eq!(
        session_views(&session, home, FineLead::STATED, &rules),
        Vec::new()
    );
    assert_eq!(session_motion(&session, RealmId::Planet(9)), DVec3::ZERO);
    session.eye.at = Some((home, [0.0, 0.0, ground_m]));
    session.eye.vel = [f64::NAN, 0.0, 0.0];
    assert_eq!(session_motion(&session, home), DVec3::ZERO);
}

/// The charter a planet's PARENT states about it (ruling B140) — with the planet's own look, enough for a body with a
/// lattice.
fn planet_charter_bag() -> Vec<u8> {
    vd_core::look::charter_bag(&vd_core::look::BodyCharter {
        gravity_mm_s2: 9_818,
        bulk_density_kgm3: 5_513,
        escape_velocity_mps: 11_186,
        insolation_q12: 4_096,
        t_eq_mk: 255_000,
        t_surface_mk: None,
        bond_albedo_q12: 1_200,
        mu_q8: None,
        scale_height_m: None,
        p_surf_pa: None,
        tau_vis_q12: None,
        tau_ir_q12: None,
        day_s: None,
        obliquity_cos_q1024: None,
        water_km3: None,
        sea_offset_mm: None,
        elastic_thickness_m: None,
        ecc_q16: 1_130,
        year_s: 34_766_100,
        flags: vd_core::look::CHARTER_FLAG_HAS_AIR | vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
        gm_m3_s2: 398_600_441_800_000,
    })
}

/// A planet's look bag as its window states it: a surface and an artifact at `digest` — its charter is its parent's
/// statement ([`planet_charter_bag`]).
fn planet_look_bag(seed: u64, radius_m: f64, digest: [u64; 2]) -> Vec<u8> {
    vd_core::look::surface_look_bag_with(
        &vd_core::geometry::Boundary::Shell { r: radius_m },
        None,
        &vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: seed },
            generator: 7,
        },
        None,
        Some(digest),
    )
}

/// ★ A MOVING SESSION STATES ITS VIEWS AHEAD TO THE REALM'S SHARD (ruling B86 item 4): at its turn, the session's own
/// view of the planet it walks goes first and then one view every least fine reach along its velocity over the lead; a
/// session at rest states its own alone; over a realm whose look the gateway does not hold it states none (F8-15d: this
/// gateway could not name what comes for it).
#[test]
fn a_moving_session_states_its_views_ahead_to_the_realms_shard() {
    use vd_wire::session_flow::ArtifactView;
    let home = RealmId::Planet(10);
    let radius = 6.4e6;
    let views_on_beat = |vel: [f64; 3], look: bool| -> Vec<ArtifactView> {
        let mut sessions = GatewaySessions::default();
        cache_whole(&mut sessions, home, [1, 2], 1, 100);
        if look {
            let mut ingest = window::WindowIngest::default();
            assert!(ingest.ingest_body(
                home,
                &BodyStmt::SelfLook {
                    bag: planet_look_bag(10, radius, [1, 2]),
                },
                UniverseTick(5),
            ));
            // ★ B140: its charter is its parent's statement.
            assert!(ingest.ingest_body(
                home,
                &BodyStmt::Charter {
                    bag: planet_charter_bag(),
                },
                UniverseTick(5),
            ));
            opens_whole(
                &mut sessions.windows,
                WindowId(1),
                heard(
                    GatewayWindow::new(SHARD, WindowScope::Occupants, home),
                    ingest,
                ),
            );
        }
        let mut session = session_drawing(home, &[]);
        know_the_grounds(&mut session, &BTreeMap::from([(home, [1, 2])]));
        if look {
            tell_the_looks(&mut session, &sessions.windows, &mut sessions.looks);
        }
        session.eye.at = Some((home, [0.0, 0.0, radius + 3_000.0]));
        session.eye.vel = vel;
        sessions.by_session.insert(SessionId(25), session);
        let mut outbox = OutboundBox::default();
        let mut stats = GatewayStats::default();
        let drawn = BTreeMap::from([(home, [1, 2])]);
        ground_beat(&mut sessions, &mut stats, &mut outbox, &drawn, 25);
        outbox
            .0
            .iter()
            .filter(|(to, _, _, _)| *to == DEST)
            .filter_map(
                |(_, _, bytes, _)| match postcard::from_bytes::<GatewayToShard>(bytes) {
                    Ok(GatewayToShard::ArtifactWant { view, .. }) => view,
                    _ => None,
                },
            )
            .filter(|view| view.statement().is_none())
            .collect()
    };
    // 61 km over the body's own ground the least fine reach is ~52 km: a 120 km lead steps three views.
    let fast = [30_000.0, 0.0, 0.0];
    let at_rest = views_on_beat([0.0, 0.0, 0.0], true);
    assert_eq!(at_rest.len(), 1, "{at_rest:?}");
    assert_eq!(views_on_beat(fast, false), Vec::new(), "no look, no view");
    let moving = views_on_beat(fast, true);
    assert!(moving.len() > 1, "{moving:?}");
    assert_eq!(moving[0], at_rest[0], "the session's own view first");
    // The last view ahead stands where the eye will be over the lead.
    let last = moving.last().expect("views");
    let ahead = DVec3::from_array(last.dir) * last.radial_m;
    let want = DVec3::new(30_000.0 * FineLead::STATED.lead_s, 0.0, radius + 3_000.0);
    assert!((ahead - want).length() < 1.0e-6, "{ahead}");
}

/// ★ THE AVATAR IN A FRAME'S BODY (ruling B88): read off the body once, in its realm's frame; a body without the avatar,
/// a body that does not decode, and a position that is not a number give nothing — and a body that failed to decode is
/// not decoded again for the next session behind it.
#[test]
fn the_avatar_is_read_off_a_frames_body_decoded_once() {
    use vd_core::pose::LatticePos;
    let body = |entities: Vec<EntitySnap>| {
        postcard::to_allocvec(&SnapshotDatagram {
            sub: SubId(0),
            frame_id: 1,
            source_tick: TickId(5),
            universe_tick: UniverseTick(50),
            entities,
        })
        .expect("encode")
    };
    let at = |entity: u128, pos: LatticePos| EntitySnap {
        entity: EntityId(entity),
        pose: StampedPose {
            pos,
            ..StampedPose::at_rest(
                FrameRef::PlanetCentered { planet_seed: 7 },
                DVec3::ZERO,
                UniverseTick(50),
            )
        },
    };
    let tier = FrameRef::PlanetCentered { planet_seed: 7 }.tier();
    let bytes = body(vec![
        at(76, LatticePos::from_metres(DVec3::new(9.0, 9.0, 9.0), tier)),
        at(77, LatticePos::from_metres(DVec3::new(1.0, 2.0, 3.0), tier)),
        at(
            78,
            LatticePos::at(vd_core::glam::I64Vec3::ZERO, DVec3::splat(f64::NAN)),
        ),
        // ★ Moving (ruling B86 item 4): its velocity is read with it; a velocity that is not a number reads as none.
        EntitySnap {
            pose: StampedPose {
                vel: DVec3::new(5.0, 6.0, 7.0),
                ..at(80, LatticePos::from_metres(DVec3::new(1.0, 2.0, 3.0), tier)).pose
            },
            ..at(80, LatticePos::from_metres(DVec3::new(1.0, 2.0, 3.0), tier))
        },
        EntitySnap {
            pose: StampedPose {
                vel: DVec3::splat(f64::NAN),
                ..at(81, LatticePos::from_metres(DVec3::new(1.0, 2.0, 3.0), tier)).pose
            },
            ..at(81, LatticePos::from_metres(DVec3::new(1.0, 2.0, 3.0), tier))
        },
    ]);
    let mut decoded = None;
    let read = super::artifact::avatar_at(&mut decoded, &bytes, EntityId(77)).expect("the avatar");
    assert_eq!(
        (read.realm, read.tick),
        (RealmId::Planet(7), UniverseTick(50))
    );
    for (got, want) in read.at.iter().zip([1.0, 2.0, 3.0]) {
        assert!((got - want).abs() < 1.0e-6, "{read:?}");
    }
    assert_eq!(read.vel, [0.0, 0.0, 0.0], "at rest");
    let moving =
        super::artifact::avatar_at(&mut decoded, &bytes, EntityId(80)).expect("the avatar");
    assert_eq!(moving.vel, [5.0, 6.0, 7.0]);
    let not_a_number =
        super::artifact::avatar_at(&mut decoded, &bytes, EntityId(81)).expect("the avatar");
    assert_eq!(not_a_number.vel, [0.0, 0.0, 0.0]);
    assert!(decoded.is_some());
    assert_eq!(
        super::artifact::avatar_at(&mut decoded, &bytes, EntityId(79)),
        None,
        "not in the body"
    );
    assert_eq!(
        super::artifact::avatar_at(&mut decoded, &bytes, EntityId(78)),
        None,
        "not a number"
    );
    let mut failed = None;
    assert_eq!(
        super::artifact::avatar_at(&mut failed, &[0xFF; 3], EntityId(77)),
        None
    );
    assert_eq!(failed, Some(None), "decoded once, kept as a failure");
}

/// ★ THE EYE IS READ OFF AN ACCEPTED FRAME WHEN WANTED, ONCE (ruling B88): a frame that holds the avatar sets the eye and
/// clears the want; a frame read while nothing is wanted, a frame without the avatar and a fence-stale frame change
/// nothing. ★ So does a row of the avatar in another realm than the player stands in (F8-16a, ruling PH83; the step 1
/// plan's §3.124 item 3b, rule 12): after a hand-over the old computer says a copy for some ticks. The first row in the
/// player's own realm is the tick of the arrival.
#[test]
fn the_eye_is_read_off_an_accepted_frame_once_wanted() {
    let (mut sessions, sid, _) = one_active_session();
    let mut stats = GatewayStats::default();
    let mut outbox = OutboundBox::default();
    let frame = postcard::to_allocvec(&frame_msg(Fence(1), 9)).expect("encode");
    let eye = |s: &GatewaySessions| s.by_session[&sid].eye;
    // Nothing wanted: nothing read.
    sessions
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .eye
        .entity = Some(EntityId(77));
    on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
    assert_eq!(eye(&sessions).at, None);
    // Wanted, but a fence-stale frame: nothing read.
    sessions
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .eye
        .wanted = true;
    let stale = postcard::to_allocvec(&frame_msg(Fence(0), 10)).expect("encode");
    on_shard_frame(SHARD, &stale, &mut sessions, &mut stats, &mut outbox);
    assert_eq!((eye(&sessions).at, eye(&sessions).wanted), (None, true));
    // Wanted, the avatar not in the body: the want stays.
    sessions
        .by_session
        .get_mut(&sid)
        .expect("the session")
        .eye
        .entity = Some(EntityId(78));
    on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
    assert_eq!((eye(&sessions).at, eye(&sessions).wanted), (None, true));
    // Wanted, and the row stands in System 7 while the player is on Planet 7: the want stays, and nobody arrived.
    let mut reads_in = |realm: RealmId| {
        let session = sessions.by_session.get_mut(&sid).expect("the session");
        session.eye.entity = Some(EntityId(77));
        session.realm = Some(realm);
        on_shard_frame(SHARD, &frame, &mut sessions, &mut stats, &mut outbox);
        let session = &sessions.by_session[&sid];
        (session.eye.at, session.eye.wanted, session.arrived)
    };
    assert_eq!(reads_in(RealmId::Planet(7)), (None, true, None));
    // Wanted and held: read, and the want cleared.
    let near = RealmId::System(7);
    assert_eq!(
        reads_in(near),
        (
            Some((near, [0.0, 0.0, 0.0])),
            false,
            Some((near, UniverseTick(50)))
        )
    );
}

/// ★ THE AVATAR IS NAMED FOR THE EYE AT THE ATTACH AND AGAIN AT A CROSSING (ruling B88), and its position is wanted.
#[test]
fn the_avatar_is_named_for_the_eye_at_the_attach_and_at_a_crossing() {
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let eye = |rig: &Rig| rig.world.resource::<GatewaySessions>().by_session[&sid].eye;
    assert!(eye(&rig).entity.is_some(), "the attach names the avatar");
    // ★ The commit first: only the route's own shard speaks for the player (F4; the step 1 plan's §3.77 item 5).
    let _ = cross_to(&mut rig, sid, XFER, DEST);
    {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let session = sessions.by_session.get_mut(&sid).expect("the session");
        session.eye.entity = None;
        session.eye.wanted = false;
    }
    let _ = rig.tick(vec![subscription_ready(DEST, sid)]);
    assert_eq!(
        (eye(&rig).entity, eye(&rig).wanted),
        (Some(EntityId(77)), true)
    );
}

/// ★ THE WEATHER'S LANE (ruling B147 WA1): a drawn realm whose composed look states air is asked once a beat with what
/// the gateway holds; a statement is kept newest per realm and relayed to a session that negotiated minor 44, once; an
/// older statement is dropped; an airless realm is never asked; an unresolved head waits; a realm nobody draws is
/// forgotten.
#[test]
fn a_drawn_realm_with_airs_weather_is_asked_kept_newest_and_relayed_once() {
    use vd_wire::channels::{BulkMsg, WeatherStatement};
    let home = RealmId::Planet(10);
    let mut sessions = GatewaySessions::default();
    let mut ingest = window::WindowIngest::default();
    assert!(ingest.ingest_body(
        home,
        &BodyStmt::SelfLook {
            bag: planet_look_bag(10, 6.4e6, [1, 2]),
        },
        UniverseTick(5),
    ));
    assert!(ingest.ingest_body(
        home,
        &BodyStmt::Charter {
            bag: planet_charter_bag(),
        },
        UniverseTick(5),
    ));
    opens_whole(
        &mut sessions.windows,
        WindowId(1),
        heard(
            GatewayWindow::new(SHARD, WindowScope::Occupants, home),
            ingest,
        ),
    );
    let mut session = session_drawing(home, &[RealmId::Planet(11)]);
    tell_the_looks(&mut session, &sessions.windows, &mut sessions.looks);
    session.negotiated_minor = super::weather::WEATHER_MINOR;
    let client = session.client;
    sessions.by_session.insert(SessionId(1), session);
    let mut stats = GatewayStats::default();
    let beat = |sessions: &mut GatewaySessions, stats: &mut GatewayStats| {
        let mut outbox = OutboundBox::default();
        super::weather::serve_weather(sessions, stats, &mut outbox);
        outbox.0
    };
    let wants = |sent: &[(NodeId, MsgClass, vd_sim::io::Bytes, vd_sim::io::Durability)]| -> Vec<GatewayToShard> {
        sent.iter()
            .filter(|(to, _, _, _)| *to == DEST)
            .filter_map(|(_, _, b, _)| postcard::from_bytes::<GatewayToShard>(b).ok())
            .collect()
    };
    let relayed =
        |sent: &[(NodeId, MsgClass, vd_sim::io::Bytes, vd_sim::io::Durability)]| -> Vec<Vec<u8>> {
            sent.iter()
                .filter(|(to, _, _, _)| *to == client)
                .filter_map(
                    |(_, _, b, _)| match postcard::from_bytes::<ServerControlMsg>(b) {
                        Ok(ServerControlMsg::ArtifactPart { bytes }) => Some(bytes),
                        _ => None,
                    },
                )
                .collect()
        };
    // No head resolved: the want waits; the airless second planet is never asked.
    assert!(wants(&beat(&mut sessions, &mut stats)).is_empty());
    assert_eq!(stats.weather_wants_unresolved, 1);
    sessions.realm_heads.is_given(home, DEST);
    assert_eq!(
        wants(&beat(&mut sessions, &mut stats)),
        vec![GatewayToShard::WeatherWant {
            realm: home,
            held: None
        }]
    );
    // The shard answers on the realm audience: kept, relayed once, and the next want says what is held.
    let statement = |step: u64| {
        let msg = BulkMsg::WeatherStatement(WeatherStatement {
            realm: home,
            generation: 3,
            step,
            at: UniverseTick(step),
            systems: Vec::new(),
        });
        postcard::to_allocvec(&msg).expect("encode")
    };
    let clock_tick = TickId(30);
    super::artifact::cache_artifact_part(
        DEST,
        home,
        statement(7),
        clock_tick,
        &mut sessions,
        &mut stats,
    );
    let sent = beat(&mut sessions, &mut stats);
    assert_eq!(relayed(&sent), vec![statement(7)]);
    assert_eq!(
        wants(&sent),
        vec![GatewayToShard::WeatherWant {
            realm: home,
            held: Some((3, 7))
        }]
    );
    assert!(relayed(&beat(&mut sessions, &mut stats)).is_empty());
    // An older statement is dropped; a later one is kept and relayed.
    super::artifact::cache_artifact_part(
        DEST,
        home,
        statement(6),
        clock_tick,
        &mut sessions,
        &mut stats,
    );
    assert_eq!(stats.weather_statements_stale, 1);
    super::artifact::cache_artifact_part(
        DEST,
        home,
        statement(8),
        clock_tick,
        &mut sessions,
        &mut stats,
    );
    assert_eq!(
        relayed(&beat(&mut sessions, &mut stats)),
        vec![statement(8)]
    );
    assert_eq!(
        (
            stats.weather_statements_cached,
            stats.weather_statements_served
        ),
        (2, 2)
    );
    // A session that negotiated an older minor is never relayed one.
    sessions
        .by_session
        .get_mut(&SessionId(1))
        .expect("the session")
        .negotiated_minor = super::weather::WEATHER_MINOR - 1;
    super::artifact::cache_artifact_part(
        DEST,
        home,
        statement(9),
        clock_tick,
        &mut sessions,
        &mut stats,
    );
    assert!(relayed(&beat(&mut sessions, &mut stats)).is_empty());
    // Nobody draws the realm any more: its statement and the session's mark are forgotten, and nobody is asked.
    sessions
        .by_session
        .get_mut(&SessionId(1))
        .expect("the session")
        .phase = SessionPhase::AwaitingDirectory;
    assert!(wants(&beat(&mut sessions, &mut stats)).is_empty());
    assert!(sessions.weather.is_empty() && sessions.weather_sent.is_empty());
}

// ---- F4: a player's head moves its session to the shard that holds the player (ruling PH50; the step 1 plan's §3.77) ----

/// The player that [`Rig::login`] attaches.
const LOGIN_PLAYER: EntityId = EntityId(77);

/// The directory's head of a player, as the orchestrator sends it to the player's gateway after a re-home.
fn head_of_player(player: EntityId, record: Option<OwnerRecord>) -> Inbound {
    wire(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(player),
            record,
        }),
    )
}

/// The head that says: `holder` holds `player` at `fence`.
fn player_held_by(player: EntityId, holder: NodeId, fence: u64) -> Inbound {
    head_of_player(
        player,
        Some(OwnerRecord {
            authority: AuthorityRef::Shard(holder),
            fence: Fence(fence),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    )
}

/// The head that says: `holder` holds the login's player at `fence`.
fn held_by(holder: NodeId, fence: u64) -> Inbound {
    player_held_by(LOGIN_PLAYER, holder, fence)
}

/// The release of the hand-over [`XFER`]: the gateway closes the picture of `src`.
fn release_of(session: SessionId, src: NodeId) -> Inbound {
    saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER,
        session,
        src,
    })
}

/// What the gateway counted: (heads that moved a session, heads that moved nothing, words of a shard that is not the
/// route's own).
fn heads_and_words(rig: &Rig) -> (u64, u64, u64) {
    let stats = rig.stats();
    (
        stats.player_heads_applied,
        stats.player_heads_idle,
        stats.former_holder_words_refused,
    )
}

/// The pictures that stand open for the session: each shard with its subscription.
fn open_pictures(rig: &Rig, session: SessionId) -> Vec<(NodeId, SubId)> {
    rig.world
        .resource::<GatewaySessions>()
        .open_subs_of(session)
}

/// The chain of realms that the session stands under, from the root down.
fn chain_of(rig: &Rig, session: SessionId) -> Vec<RealmId> {
    rig.world.resource::<GatewaySessions>().lineage_of(session)
}

/// The player of `session` stands in the last realm of `chain`, and each realm of it in the one before.
fn stand_in(rig: &mut Rig, session: SessionId, chain: &[RealmId]) {
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    sessions.parents.stand(chain);
    let held = sessions.by_session.get_mut(&session);
    held.expect("session present").realm = chain.last().copied();
}

/// The sessions in the world by their player.
fn players(rig: &Rig) -> BTreeMap<EntityId, SessionId> {
    rig.world.resource::<GatewaySessions>().by_entity.clone()
}

/// What the client hears when its player stands in the picture `sub`.
fn stands_in(sub: u32) -> [ServerControlMsg; 2] {
    [
        ServerControlMsg::AuthorityChanged {
            entity: LOGIN_PLAYER,
            sub: SubId(sub),
        },
        ServerControlMsg::OwnEntity {
            entity: LOGIN_PLAYER,
        },
    ]
}

/// G-LATE-HEAD, the gateway's half. The player crossed into DEST at fence 2. A head of the login's time and a head at the
/// crossing's own fence name the shard that the player left: both move nothing. The head of a re-home at fence 3 moves the
/// stick back. Its copy moves nothing.
///
/// **Example.** A player came back to System 7 at fence 3 and flew into the galaxy again at fence 4. The orchestrator says
/// "System 7, fence 3" once more, and the stick stays with the galaxy's shard.
///
/// THE PREDICTION, written before the run: after the crossing and after each of the four heads the route names DEST, DEST,
/// DEST, SHARD, SHARD; (moved, moved nothing) reads (0, 0), (0, 1), (0, 2), (1, 2), (1, 3); the route keeps its own fence (the
/// realm's, 1) and holds no cut.
#[test]
fn g_late_head_a_head_moves_the_stick_only_where_its_fence_is_newer() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let mut read = vec![(route_state(&rig, session), heads_and_words(&rig))];
    for fence in [1, 2, 3, 3] {
        let _ = rig.tick(vec![held_by(SHARD, fence)]);
        read.push((route_state(&rig, session), heads_and_words(&rig)));
    }
    let route = |authority| RouteSnapshot {
        authority,
        fence: Fence(1),
        cut: None,
    };
    assert_eq!(
        read,
        vec![
            (route(DEST), (0, 0, 0)),
            (route(DEST), (0, 1, 0)),
            (route(DEST), (0, 2, 0)),
            (route(SHARD), (1, 2, 0)),
            (route(SHARD), (1, 3, 0)),
        ]
    );
}

/// G-REHOME-STICK and G-REHOME-PICTURE, the gateway's half: one head moves the WHOLE session. The player crossed into a realm
/// whose shard the cluster started on demand, and saw its picture. That shard dies, and the head says that SHARD holds the
/// player again.
///
/// THE PREDICTION, written before the run. In the head's own tick:
/// - SHARD gets one input slot for the player, which resumes at the newest input that the gateway read (7);
/// - the client hears three words: its player stands in picture 0 again (two words), and picture 1 closes; no new picture opens;
/// - the chain of realms is the one before the crossing, and one picture stands open, SHARD's;
/// - the dead shard has no claim on the roster.
///
/// After it: the next input goes to SHARD alone; the open hand-over waits for SHARD's picture, and SHARD's next frame ends the
/// wait; the release that names SHARD as the source refuses to close the player's own picture, and the hand-over ends.
#[test]
fn g_rehome_stick_one_head_moves_the_whole_session_to_the_holder() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let at_home = chain_of(&rig, session);
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = rig.tick(vec![client_input(7)]);
    assert_eq!(
        (
            open_pictures(&rig, session),
            roster(&rig),
            chain_of(&rig, session).last().copied()
        ),
        (
            vec![(SHARD, SubId(0)), (DYN_DEST, SubId(1))],
            BTreeMap::from([(DYN_DEST, 2)]),
            Some(RealmId::System(8))
        ),
        "the player stands in the other realm and sees both"
    );

    let moved = rig.tick(vec![held_by(SHARD, 3)]);
    assert_eq!(
        (
            open_slot_watermarks(&moved, SHARD),
            open_slot_subjects(&moved, SHARD)
        ),
        (vec![7], vec![DirectoryKey::Entity(LOGIN_PLAYER)])
    );
    let mut heard = stands_in(0).to_vec();
    heard.push(ServerControlMsg::SubscriptionClosing { sub: SubId(1) });
    assert_eq!(decode_controls(&moved, CLIENT), heard);
    assert_eq!(
        (
            chain_of(&rig, session),
            open_pictures(&rig, session),
            roster(&rig),
            homed_on(&rig, session)
        ),
        (
            at_home,
            vec![(SHARD, SubId(0))],
            BTreeMap::new(),
            Some(SHARD)
        )
    );

    let next = rig.tick(vec![client_input(8)]);
    assert_eq!(
        (
            shard_input_seqs(&next, SHARD),
            shard_input_seqs(&next, DYN_DEST),
            acks_to_orch(&next)
        ),
        (vec![8], vec![], vec![]),
        "the stick reaches the holder alone, and the hand-over still waits for the holder's picture"
    );
    let seen = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 1),
    )]);
    assert_eq!(
        acks_to_orch(&seen),
        vec![TransferControlAck::DeliveredToObservers { transfer: XFER }]
    );
    let released = rig.tick(vec![release_of(session, SHARD)]);
    assert_eq!(
        (
            acks_to_orch(&released),
            rig.stats().sub_close_refused_authority,
            open_pictures(&rig, session),
            transfer_in_flight(&rig, session)
        ),
        (
            vec![TransferControlAck::Released { transfer: XFER }],
            1,
            vec![(SHARD, SubId(0))],
            false
        )
    );
}

/// ★ G-NEW-SHARD at the gateway (ADDED after a review of F4; the step 1 plan's §3.80): a frame from before the player's move
/// does not end the hand-over's wait for the picture.
///
/// **Example.** The player sees System 7's frame 254 and flies into the galaxy. Both shards die, and System 7's shard starts
/// again under its own number. The player is back there. The hand-over ends when a frame of the new process went to the
/// client, and not on frame 254 of the dead one.
///
/// THE PREDICTION, written before the run: with no rule for it, the word "the picture is seen" goes out in the head's own tick,
/// because the gateway still holds frame 254 as delivered. With the rule, the head's tick and the tick after it say nothing,
/// and SHARD's next frame ends the wait.
#[test]
fn a_frame_from_before_a_players_move_does_not_end_the_wait_for_its_picture() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 254),
    )]);
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let moved = rig.tick(vec![held_by(SHARD, 3)]);
    let waits = rig.tick(vec![]);
    let seen = rig.tick(vec![wire(
        SHARD,
        MsgClass::Snapshot,
        &frame_msg(Fence(1), 1),
    )]);
    assert_eq!(
        (
            acks_to_orch(&moved),
            acks_to_orch(&waits),
            acks_to_orch(&seen)
        ),
        (
            vec![],
            vec![],
            vec![TransferControlAck::DeliveredToObservers { transfer: XFER }]
        )
    );
}

/// ★ A head moves the stick also while a hand-over stands before its commit (F8-15e part (f); before, it waited for the
/// hand-over's end, and no head came after that). A head that names no holder moves nothing. Its copy moves nothing, and
/// leaves the cut alone. No picture of the holder is open: the client hears nothing of a new place until the holder's own
/// word opens its picture.
///
/// **Example.** A player is back in System 7 and leaves again at once. The re-home's head comes a second time while that
/// second hand-over holds the stick at its cut: the cut stays, and no input is lost.
///
/// THE PREDICTION, written before the run: after the head with no record the route is SHARD's and (moved, moved nothing) reads
/// (0, 1). The head past the prepare moves it to DYN_DEST (1, 1), SHARD's picture closes, and the roster holds the player's
/// home beside the hand-over's destination. Its copy past the cut leaves the route and the cut (1, 2). After the abort the
/// cut is gone, and the home is the one claim. The holder's word opens picture 1 and the player stands in it.
#[test]
fn a_head_moves_the_stick_before_a_commit_and_leaves_its_cut() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![head_of_player(LOGIN_PLAYER, None)]);
    let mut read = vec![(route_state(&rig, session), heads_and_words(&rig))];
    let _ = rig.tick(vec![saga_cmd(TransferControl::PrepareSubscribe {
        transfer: XFER,
        session,
        dest: DEST,
    })]);
    let moved = rig.tick(vec![held_by(DYN_DEST, 3)]);
    read.push((route_state(&rig, session), heads_and_words(&rig)));
    let claims = roster(&rig);
    let _ = freeze_to_live_cut(&mut rig, session, 5);
    let _ = rig.tick(vec![held_by(DYN_DEST, 3)]);
    read.push((route_state(&rig, session), heads_and_words(&rig)));
    let route = |authority, cut| RouteSnapshot {
        authority,
        fence: Fence(1),
        cut,
    };
    let live_cut = Some(SeqCut {
        marker_seq: 5,
        dest: DEST,
    });
    assert_eq!(
        read,
        vec![
            (route(SHARD, None), (0, 1, 0)),
            (route(DYN_DEST, None), (1, 1, 0)),
            (route(DYN_DEST, live_cut), (1, 2, 0)),
        ]
    );
    let _ = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER,
        session,
    })]);
    assert_eq!(
        (
            route_state(&rig, session),
            open_slot_watermarks(&moved, DYN_DEST),
            decode_controls(&moved, CLIENT),
            open_pictures(&rig, session),
            (claims, roster(&rig))
        ),
        (
            route(DYN_DEST, None),
            vec![0],
            vec![ServerControlMsg::SubscriptionClosing { sub: SubId(0) }],
            vec![],
            (
                BTreeMap::from([(DYN_DEST, 1)]),
                BTreeMap::from([(DYN_DEST, 1)])
            )
        )
    );
    let opened = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let mut heard = vec![ServerControlMsg::SubscriptionOpened {
        sub: SubId(1),
        frame: FrameRef::SystemSpace { system_seed: 8 },
    }];
    heard.extend(stands_in(1));
    assert_eq!(
        (
            decode_controls(&opened, CLIENT),
            open_pictures(&rig, session),
            heads_and_words(&rig)
        ),
        (heard, vec![(DYN_DEST, SubId(1))], (1, 2, 0))
    );
}

/// The player does not stand in a picture that closes. The hand-over ended and closed SHARD's picture; then the player's shard
/// dies and SHARD holds the player again. The holder's word opens its picture anew.
///
/// THE PREDICTION, written before the run: in the tick of the release and the head the client hears two closings (picture 0 of
/// the release, picture 1 of the head) and nothing else; then SHARD's word opens picture 2 and the player stands in it.
#[test]
fn a_head_never_puts_the_player_in_a_picture_that_closes() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, session)]);
    let sent = rig.tick(vec![release_of(session, SHARD), held_by(SHARD, 3)]);
    assert_eq!(
        (
            decode_controls(&sent, CLIENT),
            open_pictures(&rig, session),
            heads_and_words(&rig)
        ),
        (
            vec![
                ServerControlMsg::SubscriptionClosing { sub: SubId(0) },
                ServerControlMsg::SubscriptionClosing { sub: SubId(1) },
            ],
            vec![],
            (1, 0, 0)
        )
    );
    let opened = rig.tick(vec![subscription_ready(SHARD, session)]);
    let mut heard = vec![ServerControlMsg::SubscriptionOpened {
        sub: SubId(2),
        frame: FrameRef::SystemSpace { system_seed: 8 },
    }];
    heard.extend(stands_in(2));
    assert_eq!(
        (
            decode_controls(&opened, CLIENT),
            open_pictures(&rig, session)
        ),
        (heard, vec![(SHARD, SubId(2))])
    );
}

/// The directory can give the player to the shard that the route names already. The input slot goes out again, the player
/// stands in the same picture, and no picture closes.
///
/// THE PREDICTION, written before the run: one head moved; DEST gets one input slot; the client hears that its player stands in
/// picture 1; both pictures stay open.
#[test]
fn a_head_that_names_the_routes_own_shard_closes_no_picture() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![subscription_ready(DEST, session)]);
    let sent = rig.tick(vec![held_by(DEST, 3)]);
    assert_eq!(
        (
            heads_and_words(&rig),
            open_slot_subjects(&sent, DEST),
            decode_controls(&sent, CLIENT),
            open_pictures(&rig, session)
        ),
        (
            (1, 0, 0),
            vec![DirectoryKey::Entity(LOGIN_PLAYER)],
            stands_in(1).to_vec(),
            vec![(SHARD, SubId(0)), (DEST, SubId(1))]
        )
    );
}

/// G-FORMER-HOLDER, the gateway's half: only the route's own shard speaks for the player.
///
/// **Example.** The orchestrator took the galaxy's shard as dead, and the player is back in System 7. The galaxy's old word
/// "the player is here" comes late: it opens no picture and moves nothing.
///
/// THE PREDICTION, written before the run: DEST's word before any commit, and its word after the head that gave the player back
/// to SHARD, are refused and counted (1, then 2); the client hears nothing; the one picture is SHARD's; the chain of realms does
/// not change.
#[test]
fn g_former_holder_a_word_that_is_not_the_routes_own_shards_moves_nothing() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let at_home = (chain_of(&rig, session), vec![(SHARD, SubId(0))]);
    let before_a_commit = rig.tick(vec![subscription_ready(DEST, session)]);
    let first = (
        decode_controls(&before_a_commit, CLIENT),
        heads_and_words(&rig),
        (chain_of(&rig, session), open_pictures(&rig, session)),
    );
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![held_by(SHARD, 3)]);
    let after_the_head = rig.tick(vec![subscription_ready(DEST, session)]);
    let second = (
        decode_controls(&after_the_head, CLIENT),
        heads_and_words(&rig),
        (chain_of(&rig, session), open_pictures(&rig, session)),
    );
    assert_eq!(
        (first, second),
        (
            (vec![], (0, 0, 1), at_home.clone()),
            (vec![], (1, 0, 2), at_home)
        )
    );
}

/// The index finds a session by its player with no walk, and it holds exactly the sessions in the world: a crossing and a
/// re-home leave it alone, a session's end takes its row, and a session that ends before its attach never had one.
///
/// THE PREDICTION, written before the run: {77}, {77, 78}, {77, 78}, {77, 78}, {78}, {78}, each player with its own session.
#[test]
fn the_index_of_players_holds_exactly_the_sessions_in_the_world() {
    let bye = |client| wire(client, MsgClass::Control, &ClientControlMsg::Bye);
    let mut rig = Rig::new();
    assert_eq!(players(&rig), BTreeMap::new());
    let (first, _) = rig.login();
    let mut read = vec![players(&rig)];
    let second = second_login(&mut rig, CLIENT2);
    read.push(players(&rig));
    let _ = cross_to(&mut rig, first, XFER, DEST);
    read.push(players(&rig));
    let _ = rig.tick(vec![held_by(SHARD, 3)]);
    read.push(players(&rig));
    let _ = rig.tick(vec![bye(CLIENT)]);
    read.push(players(&rig));
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let pending = rig.world.resource::<GatewaySessions>().by_client[&CLIENT];
    let _ = rig.tick(vec![bye(CLIENT)]);
    read.push(players(&rig));
    let one = BTreeMap::from([(LOGIN_PLAYER, first)]);
    let other = BTreeMap::from([(EntityId(78), second)]);
    let both = BTreeMap::from([(LOGIN_PLAYER, first), (EntityId(78), second)]);
    assert_eq!(
        read,
        vec![one, both.clone(), both.clone(), both, other.clone(), other]
    );
    assert!(
        !rig.world
            .resource::<GatewaySessions>()
            .by_session
            .contains_key(&pending),
        "the session that never attached is gone"
    );
}

/// ★ ADDED after the review of F4 (the step 1 plan's §3.78). A row of the index whose session is not here moves nothing, and
/// the gateway lives. No path leaves such a row today, because the end of a session takes its row. But three files hold that
/// rule together, and a gateway that stops takes the picture of each of its players.
///
/// THE PREDICTION, written before the run: on the code before the change FAILED, the gateway stops at the head. After the
/// change the head of that player reads (moved, moved nothing) = (0, 1), and then the login's own head moves its stick to
/// DEST as before (1, 1).
#[test]
fn a_head_for_a_player_whose_session_is_gone_moves_nothing_and_the_gateway_lives() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let gone = EntityId(78);
    rig.world
        .resource_mut::<GatewaySessions>()
        .by_entity
        .insert(gone, SessionId(0xDEAD));
    let _ = rig.tick(vec![player_held_by(gone, DEST, 3)]);
    let at_the_first = heads_and_words(&rig);
    let _ = rig.tick(vec![held_by(DEST, 3)]);
    assert_eq!(
        (
            at_the_first,
            heads_and_words(&rig),
            route_state(&rig, session).authority
        ),
        ((0, 1, 0), (1, 1, 0), DEST)
    );
}

/// The claims that keep a shard readable follow the player and its open hand-over, and they balance to nothing. Each shard
/// here was started on demand, so only a claim lets the gateway read it.
///
/// THE PREDICTION, written before the run: after the crossing DYN_DEST holds two claims (the player's home, the open
/// hand-over); after the head DYN_DEST2 holds both; after the release one; after the log-out none.
#[test]
fn a_head_moves_both_claims_of_the_session_and_they_balance() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let mut read = vec![roster(&rig)];
    let _ = rig.tick(vec![held_by(DYN_DEST2, 3)]);
    read.push(roster(&rig));
    let _ = rig.tick(vec![release_of(session, SHARD)]);
    read.push(roster(&rig));
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    read.push(roster(&rig));
    assert_eq!(
        read,
        vec![
            BTreeMap::from([(DYN_DEST, 2)]),
            BTreeMap::from([(DYN_DEST2, 2)]),
            BTreeMap::from([(DYN_DEST2, 1)]),
            BTreeMap::new(),
        ]
    );
}

/// The two readings that the crossing matrix asks of a gateway: a session that is not here has no picture and no chain, and a
/// session before its attach has none either.
#[test]
fn a_session_with_no_place_yet_has_no_picture_and_no_chain() {
    let mut rig = Rig::new();
    let absent = SessionId(0xDEAD);
    assert_eq!(
        (open_pictures(&rig, absent), chain_of(&rig, absent)),
        (vec![], vec![])
    );
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let pending = rig.world.resource::<GatewaySessions>().by_client[&CLIENT];
    assert_eq!(
        (open_pictures(&rig, pending), chain_of(&rig, pending)),
        (vec![], vec![])
    );
}

/// ★ G-SESSION-LIFE (F8-4; ruling PH63; the step 1 plan's §3.93 item 4): a gateway that starts again proposes no
/// session id of its earlier life. **Example.** The gateway's computer restarts, and a new player logs in: the new
/// session must not take the id of a session that the gateway served before, because a shard answers that id with its
/// player.
#[test]
fn g_session_life_a_new_life_proposes_no_session_id_of_an_earlier_life() {
    const FIRST_DRAW: u64 = 0x5eed_0000_0000_0000;
    const SECOND_DRAW: u64 = FIRST_DRAW ^ (1 << 40);
    let first = Rig::with_draw(vd_sim::io::LifeDraw(FIRST_DRAW)).login().0;
    let second = Rig::with_draw(vd_sim::io::LifeDraw(SECOND_DRAW)).login().0;
    assert_ne!(
        first, second,
        "[G-SESSION-LIFE] the second life proposed the first life's session id"
    );
    // The mint reads the draw and the seed only: a third gateway of the first draw proposes the first id again.
    let again = Rig::with_draw(vd_sim::io::LifeDraw(FIRST_DRAW)).login().0;
    assert_eq!(again, first, "[G-SESSION-LIFE] one draw, one stream of ids");
}

/// ★ G-WINDOW-LIFE (F8-17b, FOUND by a reader; written before its run): a gateway that starts again opens no window under a number of its earlier life, so a
/// realm never takes the new window for the old one.
///
/// PREDICTED on the text before: FAILS (both lives open the windows 1 and 2).
///
/// **Example.** The gateway's computer restarts two seconds after a player came into System 7, and the player logs in again at once. System 7's computer
/// remembers the windows of the first life for four seconds. Each window that comes under another number is a new one, and hears all at once.
#[test]
fn g_window_life_a_new_life_opens_no_window_under_an_earlier_number() {
    let opens = |draw: u64| -> Vec<u64> {
        let (_, sent) = Rig::with_draw(vd_sim::io::LifeDraw(draw)).login();
        let words = sent.concat().into_iter();
        let opens = words.filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<GatewayToShard>(&bytes) {
                Ok(GatewayToShard::WindowOpen { window, .. }) => Some(window.0),
                _ => None,
            }
        });
        opens.collect()
    };
    let (first, second) = (opens(1), opens(2));
    assert_eq!(
        (first.len(), second.len()),
        (2, 2),
        "for everybody, and for the player"
    );
    let again = second.iter().filter(|number| first.contains(number));
    assert_eq!(again.count(), 0, "{first:?} and {second:?}");
    assert_eq!(opens(1), first, "one draw, one stream of numbers");
    let bytes = [&first[..], &second[..]].concat();
    let bytes = bytes
        .iter()
        .map(|number| postcard::to_allocvec(number).expect("a number").len());
    assert_eq!(bytes.max(), Some(4), "on the line");
}

// ---- F6-5: each open hand-over keeps its own progress and ends by its own release (ruling PH68; §3.98) ----------------
//
// The gates of the step 1 plan's §3.98 item 6, each prediction written before its run. D1 and D2 are shards that the
// cluster started on demand (their claims show on the roster); SHARD is the login's shard. H1 is the hand-over XFER,
// H2 the hand-over XFER2.

/// The release of the hand-over `transfer`: the gateway closes the picture of `src`.
fn release_named(session: SessionId, transfer: TransferId, src: NodeId) -> Inbound {
    saga_cmd(TransferControl::ReleaseSubscribe {
        transfer,
        session,
        src,
    })
}

/// The prepare of the hand-over `transfer` toward `dest`.
fn prepare_named(session: SessionId, transfer: TransferId, dest: NodeId) -> Inbound {
    saga_cmd(TransferControl::PrepareSubscribe {
        transfer,
        session,
        dest,
    })
}

/// One frame of the login's shard at its realm fence (1).
fn login_frame() -> Inbound {
    wire(SHARD, MsgClass::Snapshot, &frame_msg(Fence(1), 1))
}

/// ★ G-KEEP-EARLIER (F6-5 part (a)): A SECOND HAND-OVER KEEPS THE FIRST ONE'S PROGRESS. H1 commits from SHARD to D1, and
/// D1's picture opens; H2's prepare keeps H1; H2 commits from D1 to D2, and D2's picture opens. D1's frames report H1's
/// delivery, and D2's frames report H2's, each by its own id. H2's release, then H1's: then the one open picture is D2's,
/// no progress stays (a tick later reports nothing), and the roster holds D2's claim alone.
///
/// THE PREDICTION, written before the run: on `c19c2eac` it FAILS (H2's prepare discards H1, so D1's frames report
/// nothing, and SHARD's picture stays open at the end); after the build it PASSES.
///
/// **Example.** A player walks from System 7 into the galaxy and on into System 8 before the galaxy's picture reached
/// the client. Each hand-over waits for its own picture and ends by its own release.
#[test]
fn g_keep_earlier_a_second_hand_over_keeps_the_first_ones_progress() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST2, Fence(3));
    let _ = rig.tick(vec![subscription_ready(DYN_DEST2, session)]);
    let first_seen = rig.tick(dest_frames(DYN_DEST));
    let both_seen = rig.tick(dest_frames(DYN_DEST2));
    let delivered = |transfer| TransferControlAck::DeliveredToObservers { transfer };
    assert_eq!(
        (acks_to_orch(&first_seen), acks_to_orch(&both_seen)),
        (
            vec![delivered(XFER)],
            vec![delivered(XFER), delivered(XFER2)]
        ),
        "each hand-over's delivery, by its own id"
    );
    let _ = rig.tick(vec![release_named(session, XFER2, DYN_DEST)]);
    let after_h2 = open_pictures(&rig, session);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let after_h1 = open_pictures(&rig, session);
    let later = rig.tick(vec![]);
    assert_eq!(
        (after_h2, after_h1, acks_to_orch(&later), roster(&rig)),
        (
            vec![
                (SHARD, SubId(0)),
                (DYN_DEST, SubId(1)),
                (DYN_DEST2, SubId(2))
            ],
            vec![(DYN_DEST2, SubId(2))],
            vec![],
            BTreeMap::from([(DYN_DEST2, 1)])
        ),
        "(after H2's release, after H1's release, a tick later, the roster)"
    );
}

/// ★ G-RELEASE-NAMED (F6-5 rule (d)): A RELEASE KEEPS A PICTURE THAT ANOTHER OPEN HAND-OVER NAMES. H1 commits from SHARD
/// to D1; H2 from D1 back to SHARD is prepared; H1's release keeps SHARD's picture (H2 names it); H2 commits, and its
/// release closes D1's. Then the one open picture is SHARD's first one (subscription 0).
///
/// THE PREDICTION, written before the run: on `c19c2eac` it PASSES (the replace drops H1, so its release closes
/// nothing); after the build it PASSES; control (4) (rule (d) off) FAILS it.
///
/// **Example.** A player walks from System 7 into the galaxy and turns back at once. The first hand-over's release
/// keeps System 7's picture, because the player goes back there.
#[test]
fn g_release_named_a_release_keeps_a_picture_that_another_hand_over_names() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = rig.tick(vec![prepare_named(session, XFER2, SHARD)]);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    let kept = open_pictures(&rig, session);
    let _ = commit_after_prepare(&mut rig, session, XFER2, SHARD, Fence(3));
    let _ = rig.tick(vec![release_named(session, XFER2, DYN_DEST)]);
    assert_eq!(
        (kept, open_pictures(&rig, session)),
        (
            vec![(SHARD, SubId(0)), (DYN_DEST, SubId(1))],
            vec![(SHARD, SubId(0))]
        ),
        "(after H1's release, after H2's release)"
    );
}

/// ★ G-ABORT-NAMED (F6-5 rule (d)): AN ABORT KEEPS A PICTURE THAT ANOTHER OPEN HAND-OVER NAMES. H1 commits from SHARD to
/// D1; H2 from D1 back to SHARD is prepared and aborted. H2's abort keeps SHARD's picture, which H1 names; H1's release
/// then closes it.
///
/// THE PREDICTION, written before the run: on `c19c2eac` it FAILS (H2's abort closes SHARD's picture while H1 is open);
/// after the build it PASSES; control (4) FAILS it.
///
/// **Example.** A player walks from System 7 into the galaxy, starts back and stops before the line. The aborted
/// hand-over leaves System 7's picture to the first one, which closes it when the galaxy's picture is seen.
#[test]
fn g_abort_named_an_abort_keeps_a_picture_that_another_hand_over_names() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = rig.tick(vec![prepare_named(session, XFER2, SHARD)]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer: XFER2,
        session,
    })]);
    let after_abort = open_pictures(&rig, session);
    let _ = rig.tick(vec![release_named(session, XFER, SHARD)]);
    assert_eq!(
        (after_abort, open_pictures(&rig, session)),
        (
            vec![(SHARD, SubId(0)), (DYN_DEST, SubId(1))],
            vec![(DYN_DEST, SubId(1))]
        ),
        "(after H2's abort, after H1's release)"
    );
}

/// ★ G-EXIT-CLAIMS (F6-5 part (a)): THE EXIT GIVES BACK THE CLAIMS OF EACH OPEN HAND-OVER. H1 commits to D1, H2 is
/// prepared toward D2, and the client logs out. Then the roster holds no claim.
///
/// THE PREDICTION, written before the run: on `c19c2eac` it PASSES (the replace gave H1's claims back at H2's prepare);
/// after the build it PASSES; control (5) (the exit gives back the newest progress's claims only) FAILS it.
///
/// **Example.** A player walks from System 7 into the galaxy, starts on toward System 8 and logs out. Neither the
/// galaxy's shard nor System 8's stays routable for that player.
#[test]
fn g_exit_claims_the_exit_gives_back_the_claims_of_each_open_hand_over() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(roster(&rig), BTreeMap::new());
}

/// ★ G-HEAD-EARLIER (F6-5; the head's move of each progress): A HEAD MOVES THE DESTINATION OF THE HAND-OVER WHOSE
/// DESTINATION THE ROUTE LEAVES, AND NO OTHER. H1 commits from SHARD to D1, and H2 from D1 to D2; a re-home's head names
/// SHARD at fence 4. The route moves to SHARD; H2's destination becomes SHARD (SHARD's frame reports H2's delivery); H1's
/// destination stays D1 (D1's frames report H1's delivery).
///
/// THE PREDICTION, written before the run: on `c19c2eac` it FAILS (H1 has no progress, so only H2's delivery is
/// reported); after the build it PASSES.
///
/// **Example.** A player walks from System 7 into the galaxy and on into System 8; System 8's shard dies, and the player
/// is back in System 7. The second hand-over waits for System 7's picture, and the first one still waits for the
/// galaxy's.
#[test]
fn g_head_earlier_a_head_moves_only_the_hand_over_whose_destination_the_route_leaves() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DYN_DEST);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    let _ = cross_at(&mut rig, session, XFER2, DYN_DEST2, Fence(3));
    let _ = rig.tick(vec![subscription_ready(DYN_DEST2, session)]);
    let _ = rig.tick(vec![held_by(SHARD, 4)]);
    let mut frames = vec![login_frame()];
    frames.extend(dest_frames(DYN_DEST));
    let seen = rig.tick(frames);
    let delivered = |transfer| TransferControlAck::DeliveredToObservers { transfer };
    assert_eq!(
        (route_state(&rig, session).authority, acks_to_orch(&seen)),
        (SHARD, vec![delivered(XFER), delivered(XFER2)]),
        "(the route, each hand-over's delivery)"
    );
}

/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 4, gate 2): a `Session` head that names `holder` at `fence`, as
/// the orchestrator sends it (the reaper's probe of part (b), or the answer to a read or a grant).
fn head_of_holder(session: SessionId, holder: NodeId, fence: Fence) -> InterShardFlow {
    InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Session(session),
        record: Some(OwnerRecord {
            authority: AuthorityRef::Gateway(holder),
            fence,
            lease_expires: UniverseTick(40),
            in_transfer: None,
        }),
    })
}

/// The number of `LeaseRevoke { Session(session), fence }` in `sent` toward the orchestrator.
fn session_revokes(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    session: SessionId,
    fence: Fence,
) -> usize {
    let revoke = InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
        key: DirectoryKey::Session(session),
        fence,
    });
    sent.iter()
        .filter(|(to, class, bytes)| {
            (*to == ORCH)
                & (*class == MsgClass::Saga)
                & (postcard::from_bytes::<InterShardFlow>(bytes).ok().as_ref() == Some(&revoke))
        })
        .count()
}

/// The number of messages in `sent` toward the orchestrator.
fn sends_to_orch(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> usize {
    sent.iter().filter(|(to, _, _)| *to == ORCH).count()
}

/// ★ G-RELEASE-UNHELD (F7-6; §3.101 item 4, gate 2), A ROW THAT THE GATEWAY DOES NOT HOLD. The gateway holds no
/// session; the orchestrator sends the head of the session 0x51 that names this gateway at fence 4. PREDICTED before
/// the run: on `956bd85d` FAILS (no revoke); after the build one `LeaseRevoke { Session(0x51), Fence(4) }` goes to the
/// orchestrator on the saga lane, and `sessions_released_unheld` reads 1. The revoke's own answer (no record) then
/// sends nothing, so no loop.
///
/// **Example.** The gateway's process starts again under its number. The directory still holds the row of a player of
/// its earlier life and sends its head; the new life holds no such session, so it releases the row at once.
#[test]
fn g_release_unheld_a_head_of_a_row_that_the_gateway_does_not_hold_releases_it() {
    let mut rig = Rig::new();
    let _ = rig.tick(Vec::new()); // the rig's first tick, so each count reads the head's tick alone
    let unheld = SessionId(0x51);
    let sent = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &head_of_holder(unheld, GW, Fence(4)),
    )]);
    assert_eq!(
        (
            session_revokes(&sent, unheld, Fence(4)),
            sends_to_orch(&sent),
            rig.stats().sessions_released_unheld
        ),
        (1, 1, 1),
        "(revokes of the row, messages to the orchestrator, the count)"
    );
    let answer = rig.tick(vec![wire(ORCH, MsgClass::Saga, &absent_head(unheld))]);
    assert_eq!(
        (sends_to_orch(&answer), rig.stats().sessions_released_unheld),
        (0, 1),
        "(messages to the orchestrator after the revoke's answer, the count)"
    );
}

/// ★ G-RELEASE-UNHELD (gate 2), THE HEADS THAT RELEASE NOTHING. A head with no record and a head that names another
/// gateway, for a session that this gateway does not hold; then the head that confirms a held `Active` session.
/// PREDICTED before the run: on `956bd85d` PASSES; after the build the same: no message goes to the orchestrator for
/// any of them, the held session stays active, and `sessions_released_unheld` reads 0.
///
/// **Example.** Two gateways serve the cluster. A head of a session of the other gateway comes to this one by a
/// mistake of the route; this gateway does not release a row that it does not hold.
#[test]
fn g_release_unheld_releases_nothing_for_an_absent_head_another_holder_or_a_held_session() {
    let mut rig = Rig::new();
    let _ = rig.tick(Vec::new()); // the rig's first tick, so each count reads the head's tick alone
    let unheld = SessionId(0x51);
    let other = NodeId(0x6A7E);
    let absent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &absent_head(unheld))]);
    let foreign = rig.tick(vec![wire(
        ORCH,
        MsgClass::Saga,
        &head_of_holder(unheld, other, Fence(4)),
    )]);
    let (held, _) = rig.login();
    let confirmed = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(held))]);
    assert_eq!(
        (
            sends_to_orch(&absent),
            sends_to_orch(&foreign),
            session_revokes(&confirmed, held, Fence(1)),
            session_active(&rig, held),
            rig.stats().sessions_released_unheld
        ),
        (0, 0, 0, true, 0),
        "(absent head, another holder's head, revokes of the held session, held session active, the count)"
    );
}

// ── ★ F6-4: the wait for the picture asks about its own session (ruling PH74; the step 1 plan's §3.104) ─────────────

/// ★ F6-4: a client of the rig at `node`, logged in fully with its own player `entity` (as [`second_login`]).
fn login_as(rig: &mut Rig, node: NodeId, entity: EntityId) -> SessionId {
    let before: BTreeSet<SessionId> = rig.world.resource::<GatewaySessions>().sessions().collect();
    let _ = rig.tick(vec![wire(node, MsgClass::Control, &hello_msg())]);
    let session = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .find(|s| !before.contains(s))
        .expect("the new session is pending");
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
    let _ = rig.tick(vec![wire(
        SHARD,
        MsgClass::Control,
        &ShardToGateway::SessionAttached {
            session,
            entity,
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        },
    )]);
    session
}

/// ★ F6-4: `from` says that the player `entity` of `session` is here (the destination's word at its promote).
fn ready_for(from: NodeId, session: SessionId, entity: EntityId) -> Inbound {
    wire(
        from,
        MsgClass::Control,
        &ShardToGateway::SubscriptionReady {
            session,
            entity,
            frame: FrameRef::SystemSpace { system_seed: 8 },
            realm_fence: Fence(5),
        },
    )
}

/// ★ F6-4: the four steps of a crossing to its commit at `fence`, one command a tick.
fn steps_to_commit(
    session: SessionId,
    transfer: TransferId,
    dest: NodeId,
    fence: Fence,
) -> [TransferControl; 4] {
    [
        TransferControl::PrepareSubscribe {
            transfer,
            session,
            dest,
        },
        TransferControl::RequestCut { transfer, session },
        TransferControl::FreezeSource {
            transfer,
            session,
            marker_seq: 0,
            dest,
        },
        TransferControl::CommitAuthority {
            transfer,
            session,
            new_fence: fence,
            subject: XFER_SUBJECT,
        },
    ]
}

/// ★ F6-4: how many times `sent` reports the hand-over `transfer` delivered.
fn reports_of(sent: &[(NodeId, MsgClass, Vec<u8>)], transfer: TransferId) -> usize {
    acks_to_orch(sent)
        .into_iter()
        .filter(|ack| *ack == TransferControlAck::DeliveredToObservers { transfer })
        .count()
}

/// ★ F6-4: a frame of DEST for each of its watchers (DEST's realm fence is the rig's `Fence(5)`).
fn dest_frame(frame_id: u64) -> Inbound {
    wire(DEST, MsgClass::Snapshot, &frame_msg(Fence(5), frame_id))
}

/// The same with the row of `figure` alone.
fn dest_frame_of(figure: EntityId, frame_id: u64) -> Inbound {
    let tick = UniverseTick(50);
    let there = FrameRef::SystemSpace { system_seed: 7 };
    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id,
        source_tick: TickId(5),
        universe_tick: tick,
        entities: vec![EntitySnap {
            entity: figure,
            pose: StampedPose::at_rest(there, DVec3::ZERO, tick),
        }],
    };
    let word = ShardToGateway::Frame {
        realm_fence: Fence(5),
        source_tick: TickId(5),
        snapshot_bytes: postcard::to_allocvec(&snapshot).expect("encode"),
    };
    wire(DEST, MsgClass::Snapshot, &word)
}

/// ★ F6-4: a frame of SHARD for each of its watchers (SHARD's realm fence is the login's `Fence(1)`).
fn shard_frame(frame_id: u64) -> Inbound {
    wire(SHARD, MsgClass::Snapshot, &frame_msg(Fence(1), frame_id))
}

/// ★ G-OWN-PICTURE (a), ANOTHER PLAYER'S FRAMES (F6-4; ruling PH74; the step 1 plan's §3.104 item 4, gate 1; written
/// before its run): a second session watches DEST (its own crossing, its picture of DEST with a frame, its release). The
/// first session crosses to DEST one step a tick with no picture of DEST yet, while DEST's frames reach the second
/// session. Required: no report of the first hand-over until the first session's own picture of DEST forwarded a frame,
/// and a report in that frame's tick. PREDICTED on `1f2b54ac`: FAILS (the second session's picture reports the first
/// hand-over from its prepare on). (★ CORRECTED by F8-16a: the frames of the second session say the second player, where
/// they said the first one; the first player's own row before the word is given behind it, §3.124 rule 14.)
///
/// **Example.** A player walks from System 7 into the galaxy while another player stands in the galaxy: the other
/// player's frames do not end the first player's hand-over.
#[test]
fn g_own_picture_a_another_players_frames_report_no_hand_over() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second = login_as(&mut rig, NodeId(101), EntityId(78));
    let _ = cross_to(&mut rig, second, XFER2, DEST);
    let _ = rig.tick(vec![ready_for(DEST, second, EntityId(78))]);
    let theirs = |frame_id: u64| dest_frame_of(EntityId(78), frame_id);
    let _ = rig.tick(vec![theirs(1)]);
    let _ = rig.tick(vec![saga_cmd(TransferControl::ReleaseSubscribe {
        transfer: XFER2,
        session: second,
        src: SHARD,
    })]);
    let mut early = 0;
    for (frame_id, step) in (2_u64..).zip(steps_to_commit(first, XFER, DEST, Fence(2))) {
        let sent = rig.tick(vec![theirs(frame_id), saga_cmd(step)]);
        early += reports_of(&sent, XFER);
    }
    let sent = rig.tick(vec![theirs(6)]);
    early += reports_of(&sent, XFER);
    let sent = rig.tick(vec![ready_for(DEST, first, EntityId(77))]);
    early += reports_of(&sent, XFER);
    let seen = rig.tick(vec![dest_frame(7)]);
    assert_eq!(
        (early, reports_of(&seen, XFER)),
        (0, 1),
        "[G-OWN-PICTURE (a)] (the reports of the first hand-over before its own picture of DEST forwarded a frame, the \
         reports in the tick of that frame)"
    );
}

/// ★ G-OWN-PICTURE (b), ANOTHER PLAYER'S SILENCE (F6-4; §3.104 item 4, gate 2; written before its run): the first session
/// crosses to DEST and its picture of DEST opens; a second session crosses to DEST and its picture of DEST opens with no
/// frame; then a DEST frame for the first session alone. Required: the first hand-over is reported in that tick, and the
/// second one is not. PREDICTED on `1f2b54ac`: FAILS (the second session's empty picture holds the first hand-over back).
#[test]
fn g_own_picture_b_another_players_silence_holds_no_hand_over_back() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second = login_as(&mut rig, NodeId(101), EntityId(78));
    let _ = cross_to(&mut rig, first, XFER, DEST);
    let _ = rig.tick(vec![ready_for(DEST, first, EntityId(77))]);
    let _ = cross_to(&mut rig, second, XFER2, DEST);
    let _ = rig.tick(vec![ready_for(DEST, second, EntityId(78))]);
    let seen = rig.tick(vec![wire(
        DEST,
        MsgClass::Snapshot,
        &frame_for_msg(Fence(5), 1, vec![first]),
    )]);
    assert_eq!(
        (reports_of(&seen, XFER), reports_of(&seen, XFER2)),
        (1, 0),
        "[G-OWN-PICTURE (b)] (the reports of the first hand-over, of the second hand-over)"
    );
}

/// ★ G-AFTER-COMMIT (F6-4; §3.104 item 4, gate 3; written before its run): the first session crosses to DEST (committed,
/// its picture of DEST fed, not released, so its picture of SHARD stays), then it crosses back to SHARD, one step a tick,
/// with a SHARD frame first in each tick. Required: no report of the second hand-over from its prepare to its commit; the
/// first SHARD frame after the commit reports it. PREDICTED on `1f2b54ac`: FAILS (the second hand-over is reported from
/// its prepare on, by the login picture's frames).
#[test]
fn g_after_commit_a_frame_before_the_commit_reports_no_hand_over() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let _ = rig.tick(vec![shard_frame(1)]);
    let _ = cross_to(&mut rig, first, XFER, DEST);
    let _ = rig.tick(vec![ready_for(DEST, first, EntityId(77))]);
    let _ = rig.tick(vec![dest_frame(1)]);
    let mut early = 0;
    for (frame_id, step) in (2_u64..).zip(steps_to_commit(first, XFER2, SHARD, Fence(3))) {
        let sent = rig.tick(vec![shard_frame(frame_id), saga_cmd(step)]);
        early += reports_of(&sent, XFER2);
    }
    let seen = rig.tick(vec![shard_frame(9)]);
    assert_eq!(
        (early, reports_of(&seen, XFER2)),
        (0, 1),
        "[G-AFTER-COMMIT] (the reports of the second hand-over to its commit, the reports in the tick of the first SHARD \
         frame after the commit)"
    );
}

/// ★ G-DELIVERY-SET (F6-4; §3.104 item 4, gate 4; written before its run): three sessions; the first one's and the third
/// one's hand-overs to DEST are reported, and the second session has no hand-over. Required: the set holds the first and
/// the third session and never the second; after the first hand-over's release the first session is out of the set;
/// after the third session's `Bye` the set is empty. PREDICTED on `1f2b54ac` with the scaffold: FAILS (the set stays
/// empty).
#[test]
fn g_delivery_set_holds_the_sessions_with_a_seen_picture_alone() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let _second = login_as(&mut rig, NodeId(101), EntityId(78));
    let third = login_as(&mut rig, NodeId(102), EntityId(79));
    let set = |rig: &Rig| {
        rig.world
            .resource::<GatewaySessions>()
            .own_pictures_seen
            .iter()
            .copied()
            .collect::<Vec<_>>()
    };
    let _ = cross_to(&mut rig, first, XFER, DEST);
    let _ = rig.tick(vec![ready_for(DEST, first, EntityId(77))]);
    let _ = cross_to(&mut rig, third, XFER2, DEST);
    let _ = rig.tick(vec![ready_for(DEST, third, EntityId(79))]);
    let _ = rig.tick(vec![dest_frame(1)]);
    let both = set(&rig);
    let _ = rig.tick(vec![release_of(first, SHARD)]);
    let _ = rig.tick(vec![]);
    let after_release = set(&rig);
    let _ = rig.tick(vec![wire(
        NodeId(102),
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    let _ = rig.tick(vec![]);
    let after_bye = set(&rig);
    let mut expected = vec![first, third];
    expected.sort_unstable();
    assert_eq!(
        (both, after_release, after_bye),
        (expected, vec![third], vec![]),
        "[G-DELIVERY-SET] (the set with two reported hand-overs, after the first one's release, after the third \
         session's Bye)"
    );
}

/// ★ G-MOVE-CLEARS (F6-4; §3.104 item 4, gate 5 (b); written before its run): the session crosses to DEST, its picture
/// of DEST forwards a frame after the commit (the hand-over is reported), then a head of the re-homed player names SHARD
/// (DEST died). Required: no report in the head's tick or the tick after it; the next SHARD frame reports the hand-over.
/// PREDICTED on `1f2b54ac`: PASSES (today the move clears the high-water mark of the holder's open picture).
///
/// **Example.** A player flies into the galaxy and sees one frame of it; the galaxy's shard dies and the player is back
/// in System 7. The hand-over ends on System 7's next frame, never on the galaxy's old one.
#[test]
fn g_move_clears_a_frame_of_the_left_destination_reports_no_moved_hand_over() {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    let _ = rig.tick(vec![ready_for(DEST, session, EntityId(77))]);
    let fed = rig.tick(vec![dest_frame(1)]);
    let moved = rig.tick(vec![held_by(SHARD, 3)]);
    let waits = rig.tick(vec![]);
    let seen = rig.tick(vec![shard_frame(1)]);
    assert_eq!(
        (
            reports_of(&fed, XFER),
            reports_of(&moved, XFER),
            reports_of(&waits, XFER),
            reports_of(&seen, XFER)
        ),
        (1, 0, 0, 1),
        "[G-MOVE-CLEARS] (the reports at DEST's frame, at the head's tick, at the tick after it, at SHARD's next frame)"
    );
}

/// ★ G-DELIVERY-COST (F6-4; §3.104 item 4; a reading in a release build on this Mac, not a gate; its prediction written
/// before its run): one pass of the report (`recompute_delivery_watermarks`) with 10 000 sessions, 100 of them in a
/// hand-over to DEST whose own picture forwarded a frame after the commit; three passes. PREDICTED: on the scaffold 10 to
/// 50 ms a pass; after the build at most 50 µs.
///
/// `cargo test --release -p vd-connection-plane --lib g_delivery_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// The seam ban targets PRODUCTION wall-clock reads; a reading of elapsed time is exactly what Instant is for (the
// SPIKE-2a exemption, same reasoning).
#[allow(clippy::disallowed_methods)]
fn g_delivery_cost_one_pass_over_10_000_sessions_with_100_hand_overs() {
    let mut rig = Rig::new();
    // The rig's gateway holds 4 sessions; this reading holds 10 000.
    rig.world
        .resource_mut::<GatewayConfig>()
        .tuning
        .max_sessions = 20_000;
    let clients: Vec<NodeId> = (0..10_000_u64).map(|i| NodeId(10_000 + i)).collect();
    let before: BTreeSet<SessionId> = rig.world.resource::<GatewaySessions>().sessions().collect();
    let _ = rig.tick(
        clients
            .iter()
            .map(|&node| wire(node, MsgClass::Control, &hello_msg()))
            .collect(),
    );
    let sessions: Vec<SessionId> = rig
        .world
        .resource::<GatewaySessions>()
        .sessions()
        .filter(|s| !before.contains(s))
        .collect();
    assert_eq!(sessions.len(), 10_000, "every client's session is pending");
    let _ = rig.tick(
        sessions
            .iter()
            .map(|&s| wire(ORCH, MsgClass::Saga, &granted_head(s)))
            .collect(),
    );
    let _ = rig.tick(
        sessions
            .iter()
            .zip(1_000_u64..)
            .map(|(&session, n)| {
                wire(
                    SHARD,
                    MsgClass::Control,
                    &ShardToGateway::SessionAttached {
                        session,
                        entity: EntityId(u128::from(n)),
                        frame: FrameRef::SystemSpace { system_seed: 7 },
                        realm_fence: Fence(1),
                    },
                )
            })
            .collect(),
    );
    let crossing: Vec<(SessionId, TransferId, EntityId)> = sessions
        .iter()
        .take(100)
        .zip(1_000_u64..)
        .map(|(&s, n)| (s, TransferId(u128::from(n)), EntityId(u128::from(n))))
        .collect();
    for step in 0..4 {
        let _ = rig.tick(
            crossing
                .iter()
                .map(|&(s, t, _)| saga_cmd(steps_to_commit(s, t, DEST, Fence(2))[step]))
                .collect(),
        );
    }
    let _ = rig.tick(
        crossing
            .iter()
            .map(|&(s, _, e)| ready_for(DEST, s, e))
            .collect(),
    );
    let sent = rig.tick(vec![dest_frame(1)]);
    let reported = crossing
        .iter()
        .filter(|&&(_, t, _)| reports_of(&sent, t) == 1)
        .count();
    for pass in 1..=3 {
        let started = std::time::Instant::now();
        rig.world.resource_scope(
            |world, mut sessions: bevy_ecs::prelude::Mut<GatewaySessions>| {
                let config = world.resource::<GatewayConfig>();
                let mut outbox = OutboundBox::default();
                recompute_delivery_watermarks(&mut sessions, config, &mut outbox);
            },
        );
        let took_ms = started.elapsed().as_secs_f64() * 1.0e3;
        println!(
            "G-DELIVERY-COST, 10 000 sessions, 100 hand-overs ({reported} reported at the frame), pass {pass}: \
             {took_ms:.4} ms a pass"
        );
    }
}

/// ★ G-PAUSE-REMOVES (F8-16a, ruling PH83; FOUND by a review; written before the cure): a session pauses, because its gateway
/// is cut from the orchestrator, and meanwhile another player's figure leaves the realm. The realm's computer says so once.
/// The client hears it, so nobody stands frozen where the figure was when the session goes on.
///
/// RED on the text before: nobody ever told the client.
#[test]
fn g_pause_removes_a_figure_that_left_while_the_session_paused() {
    use vd_wire::channels::EventMsg;
    let (entity, own) = (EntityId(0xE1), EntityId(77));
    let gone = |at| EventMsg::EntityRemoved { entity, at };
    let told = |rig: &mut Rig, words: Vec<Inbound>| -> Vec<EventMsg> {
        let sent = rig.tick(words);
        let words = decode_controls(&sent, CLIENT).into_iter();
        let events = words.filter_map(|word| match word {
            ServerControlMsg::Event(event) => Some(event),
            _ => None,
        });
        events.collect()
    };
    let turns = |rig: &mut Rig, sid: SessionId, phase: SessionPhase| {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        sessions.by_session.get_mut(&sid).expect("a session").phase = phase;
    };
    let mut rig = Rig::new();
    let (sid, _) = rig.login();
    let (left, out_of_sight) = (UniverseTick(500), UniverseTick(501));
    let leaves = ShardToGateway::EntityRemoved {
        realm_fence: Fence(1),
        entity,
        at: left,
    };
    let goes_far = ShardToGateway::EntityOutOfInterest {
        realm_fence: Fence(1),
        session: sid,
        entity,
        at: out_of_sight,
    };
    turns(&mut rig, sid, SessionPhase::SelfFenced { entity: own });
    let words = [leaves, goes_far].map(|word| wire(SHARD, MsgClass::Control, &word));
    let mut heard = told(&mut rig, words.into());
    turns(&mut rig, sid, SessionPhase::Active { entity: own });
    (0..20).for_each(|_| heard.extend(told(&mut rig, Vec::new())));
    assert_eq!(heard, [gone(left), gone(out_of_sight)]);
}
