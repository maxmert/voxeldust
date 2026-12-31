//! The connection-plane channel families (HR1 taxonomy 2 of 2;
//! `docs/design/connection_plane.md` §1.1/§6.1).
//!
//! Every byte between client and gateway is exactly one of these closed types — no
//! `Raw`, no `Other`. The old single ~50-variant `ServerMsg` god-enum is replaced by
//! per-channel enums whose reliability/ordering matches their QUIC carrier:
//!
//! | family            | carrier            | reliability        |
//! |-------------------|--------------------|--------------------|
//! | [`ControlMsg`]    | 1 bidi stream      | reliable, ordered  |
//! | [`InputDatagram`] | datagrams C→G      | unreliable, seq    |
//! | [`BulkMsg`]       | uni per sub G→C    | reliable, paced    |
//! | [`EventMsg`]      | uni per sub G→C    | reliable           |
//! | [`SnapshotDatagram`] | datagrams G→C   | unreliable         |
//!
//! Transfer internals (`ShardRedirect`/`ShardHandoff`/observer messages of the old
//! system) DO NOT EXIST on the client wire: the client sees at most a cosmetic
//! notice. v1 payloads are deliberately minimal; growth is additive under
//! `proto_minor` negotiation.

use serde::{Deserialize, Serialize};
use vd_core::geometry::Boundary;
use vd_core::grid::{CellAddr, ChunkCoord};
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_core::{EntityId, EpochId, Fence, SessionId, TickId, TransferId, UniverseTick};

use crate::seams::tickets::{LoginTicket, ResumeTicket};
use crate::version::ProtoVersion;

/// A client-facing render-layer subscription id: monotonically increasing per
/// session, NEVER reused (stale in-flight datagrams are dropped by id mismatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SubId(pub u32);

/// Why a transfer was rejected, surfaced to the client as feedback
/// ("hatch obstructed"), never as a stall.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferRejectReason {
    SpatiallyObstructed,
    DestinationUnavailable,
    VersionFloor,
}

/// Client → gateway control messages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClientControlMsg {
    Hello {
        version: ProtoVersion,
        login: LoginTicket,
    },
    Resume {
        version: ProtoVersion,
        ticket: ResumeTicket,
    },
    /// Confirms the in-band CUT_MARKER was emitted at `marker_seq`.
    CutEmitted {
        transfer: TransferId,
        marker_seq: u64,
    },
    Pong {
        nonce: u64,
    },
    /// THE RECEIVER STATES WHAT IT HOLDS (S11) — the client naming the sky it already has, whether it
    /// read it from its own disk cache or assembled it from the wire.
    ///
    /// ★ WHY THE RECEIVER AND NOT THE SENDER. The sender used to remember which sky it had stated to
    /// each gateway. That memory was wrong in BOTH directions and the sender could not tell the cases
    /// apart:
    ///
    /// ```text
    ///   forget too early   -> a client returning from a crossing is re-sent a sky it holds (7.0 MB)
    ///   remember too long  -> a NEW client behind that gateway is sent NO SKY AT ALL
    /// ```
    ///
    /// No length of memory cures that, because **the sender is not the party that knows.** A gateway
    /// serves many clients and holds one memory; the thing actually holding a sky is a client. So the
    /// client says what it has, and the server answers from that.
    ///
    /// Appended trailing variant (postcard additive rule).
    SkyHeld {
        /// The generation of the catalogue this client holds, whole and drawable.
        generation: u64,
    },
    Bye,
    /// ★ A RELIABLE WORLD ACTION (the voxel foundation, slice 4; SL6 row R-5, owner YES, ruling V6): a
    /// block edit today, a shot later ([`WorldAction::Fire`], reserved). `seq` is the session's own
    /// counter, so a refusal can name it and a resend is idempotent. Rides the reliable control lane —
    /// never the latest-wins input datagram, whose `action_bits` would drop a placement on loss.
    /// Slice 10's gateway WILL hand it to the session's authority shard as
    /// `GatewayToShard::SessionAction`; TODAY the gateway counts it (`world_actions_unrouted`) and
    /// drops it, and no client sends one. APPENDED (discriminant 6, minor 31).
    WorldAction {
        seq: u64,
        action: WorldAction,
    },
    /// ★ THE WORLD HANDSHAKE (R-9, owner YES; SL10 V1.3): the client's DECLARED world generation (the
    /// generator crate's tag, Format D) and its boot-MEASURED arithmetic profile, sent right after
    /// `Hello`. Since slice 5 the gateway compares both halves with its own world identity and refuses
    /// a mismatch by name ([`ServerControlMsg::WorldRefused`], naming the half) and ends the session;
    /// the first client sender is slice 7, when the client links the generator. The measured half
    /// gates lanes, never files. Not a realm boundary: a build stating its identity. APPENDED
    /// (discriminant 7, minor 31).
    HelloWorld {
        declared: u64,
        measured: u64,
    },
    /// ★ THE ARTIFACT HELD (the landform arc, slice 8c stage C4c; the owner's ruling of 2026-09-19:
    /// the solve runs once on the server and its artifact is shipped to every client): the client
    /// holds this realm's artifact HEAD and PYRAMID at this digest, so the gateway stops pacing
    /// their parts to it — the sky's `SkyHeld` for a planet's far shape. APPENDED (discriminant 8,
    /// minor 32).
    ArtifactHeld {
        realm: RealmId,
        digest: [u64; 2],
    },
    /// ★ THE FINE TILES HELD (the fine ground's way in; owner-approved 2026-10-11 under SL6, ruling B81 Q3: "the client
    /// acknowledges held tiles"; ruling B87): the finest level of each fine tile the client holds of this realm now,
    /// stated as tiles land (`(face, tx, ty, level)`), so a gateway that re-sends after a shed send re-sends only what the
    /// client lacks, never everything. APPENDED (discriminant 9, minor 39).
    FineHeld {
        realm: RealmId,
        tiles: Vec<(u8, u32, u32, u8)>,
    },
}

/// The reliable actions a client may take on the world (R-5). One carrier, two consumers (D-39.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldAction {
    /// Place a block or break a cell in the session's OWN realm (cross-realm edits are postponed by
    /// the owner, ruling V4; a target outside the session's realm is refused as `NotYourRealm`).
    BlockEdit(BlockEdit),
    /// RESERVED for P11 combat: a shot is the other reliable action. No payload until then; a
    /// receiver refuses it by name.
    Fire,
}

/// One block edit: PLACE one kind at one site. There is ONE verb, because placing the Empty kind
/// (registry kind 0) IS the removal path (ruling V4 item 13): a miner "breaks" a cell by placing
/// Empty in it, and a second spelling of the same act would be two paths to test and refuse. The
/// registry (`vd_core::registry`) decides whether the kind, the variant, the scale and the
/// orientation are legal; the realm decides reach and occupancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockEdit {
    /// The cell, in the realm's own seed-shaped address.
    pub at: CellAddr,
    /// The registry kind; 0 is Empty, the removal.
    pub kind: u16,
    /// The style, below the kind's variant count.
    pub variant: u8,
    /// The small-block scale: 0 = the whole cell, 1 = half, 2 = quarter, 3 = eighth.
    pub scale: u8,
    /// The orientation code, `0..=23`, legal for the kind's form.
    pub orientation: u8,
    /// The site inside the cell at that scale (`[0, 0, 0]` for a whole cell).
    pub site: [u8; 3],
}

/// Which half of the world identity a `WorldRefused` names (slice 5): the DECLARED half is the
/// recipe's version and the seed — "update your build"; the MEASURED half is the arithmetic profile
/// — "your build or your chip computes a different hill". The receiver acts differently on each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldHalf {
    Declared,
    Measured,
}

/// Why a world action was refused (owner S4-2, 2026-09-07). Success needs no message: the block
/// arrives on the diff lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionRefusal {
    /// The registry refused the kind, the variant, the scale or the orientation.
    Registry,
    /// The cell is beyond the session's reach.
    OutOfReach,
    /// The cell is not in the session's own realm (cross-realm edits are postponed).
    NotYourRealm,
    /// Something already holds the site.
    Occupied,
    /// The action is reserved and has no receiver in this build (`WorldAction::Fire`).
    Reserved,
}

/// Gateway → client control messages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ServerControlMsg {
    Welcome {
        version: ProtoVersion,
        session: SessionId,
        session_fence: Fence,
        epoch: EpochId,
    },
    SubscriptionOpened {
        sub: SubId,
        frame: FrameRef,
    },
    SubscriptionClosing {
        sub: SubId,
    },
    /// Exactly one sub renders authoritatively for an entity (invariant A1).
    AuthorityChanged {
        entity: EntityId,
        sub: SubId,
    },
    /// Ask the client to emit the in-band CUT_MARKER on its input flow.
    RequestCut {
        transfer: TransferId,
    },
    CutConfirmed {
        transfer: TransferId,
        marker_seq: u64,
    },
    /// Cosmetic transfer feedback (warp progress stretches the masking visual).
    TransferCosmetic {
        transfer: TransferId,
        progress_pct: u8,
    },
    TransferRejected {
        transfer: TransferId,
        reason: TransferRejectReason,
    },
    Ping {
        nonce: u64,
    },
    Close {
        reason: String,
    },
    /// The cluster's universe-tick rate (Hz), so the client drives its render cursor
    /// at the server's rate instead of a hard-coded guess. Appended trailing variant
    /// (proto_minor 1), emitted only to a peer that negotiated minor >= 1. (An
    /// APPENDED VARIANT is the only postcard-safe additive shape — a new struct field
    /// is NOT, even with `#[serde(default)]`; postcard is non-self-describing.)
    UniverseRate {
        tick_hz: u32,
    },
    /// "This entity is YOUR avatar" — the PURE-RENDERER own-entity signal (proto_minor 2),
    /// emitted only to a peer that negotiated minor >= 2. It replaces `AuthorityChanged` as
    /// the "this is your avatar" signal for a node-AGNOSTIC client: it names ONLY the entity,
    /// never a `sub` / owning node, so a pure-renderer client learns which entity to center on
    /// WITHOUT ever learning which shard simulates it (the server re-homes authority invisibly;
    /// the client just renders whatever authoritative coordinate streams in for that entity).
    /// Appended trailing variant — every prior variant decodes unchanged (postcard additive rule).
    OwnEntity {
        entity: EntityId,
    },
    /// THE COMPOSED SCENE LEVEL (the window lane's flag day, proto_minor 18 —
    /// `docs/design/window_lane.md` §2.4; owner-approved 2026-08-15/16, items 1/9/10): the COMPLETE
    /// drawable scene for this session, stacked from attested per-realm window statements at ONE
    /// universe tick and expressed in the ORIGIN realm's frame. The client draws it and computes
    /// nothing — every row arrives ready (pose + bag), so a row is drawable the instant it lands
    /// (no "shape before first pose row" gap exists, at login or crossing). Sent on (re)login and
    /// on every origin change (a crossing); the per-tick POSITIONS stream on the unreliable
    /// [`RealmSnapshotDatagram`]; incremental membership/body changes ride [`RealmSceneDelta`].
    /// Reshaped IN PLACE at the flag day (owner item 9: zero deployed clients ⇒ no shims, no
    /// dual-decode; [`crate::version::PROTO_MINOR_FLOOR`] moved so no pre-flag-day peer is served).
    RealmRegistry {
        /// THE ORIGIN MARKER (§2.7, owner item 9's explicit successor of the deleted `pin`): the
        /// realm this scene is composed in — the observer's standing realm. Stamped at the
        /// composition point, ON the level itself (no separate origin message exists that could
        /// desync from it). The origin realm never appears as a row: it draws from its own look
        /// AT the origin.
        origin: RealmId,
        /// The origin's epoch: bumps on every origin/chain change. The client swaps scenes
        /// ATOMICALLY on the bump — the old scene renders until the new level lands; early
        /// new-epoch datagrams are held one beat (§2.7). This REPLACES the client's old
        /// `forget_space` inference.
        origin_epoch: u64,
        /// The composed rows — the full drawn set at one tick.
        rows: Vec<SceneRow>,
    },
    /// The INCREMENTAL composed-scene update (reliable): rows that ENTERED the drawn set (`added`
    /// — complete [`SceneRow`]s, drawable on arrival) and realms that LEFT it (`removed`). Rides
    /// the same origin marker + epoch as [`RealmRegistry`]; a delta whose epoch is not the
    /// client's current one is refused (it belongs to a scene the client no longer — or does not
    /// yet — hold). Emitted only on a real membership/body change. Reshaped IN PLACE at the
    /// proto_minor-18 flag day (same owner citation as [`RealmRegistry`]).
    RealmSceneDelta {
        /// The same origin marker as [`RealmRegistry`] (§2.7) — re-carried on every delta so the
        /// reliable scene lane is self-describing.
        origin: RealmId,
        /// The same epoch as [`RealmRegistry`]; the client applies a delta only at its current
        /// epoch.
        origin_epoch: u64,
        added: Vec<SceneRow>,
        removed: Vec<RealmId>,
    },
    /// A reliable discrete event for this client (proto_minor 14) — TODAY only
    /// [`EventMsg::EntityRemoved`], the per-entity eviction a pure-renderer client cannot derive
    /// (its tracks are keyed by `EntityId` and a sub close deliberately evicts nothing); P9's
    /// gameplay signal deliveries ride this SAME arm as appended `EventMsg` variants (D-4: one
    /// carrier, two consumers, built once). Emitted only to a peer that negotiated minor >= 14.
    /// Appended trailing variant (postcard additive rule).
    Event(EventMsg),
    /// ONE PART OF THE STAR CATALOGUE, client-bound (S11; owner-approved 2026-08-24 Q4).
    ///
    /// The gateway forwards what the galaxy shard stated. **The client is the only recipient** — a ship
    /// is a shard and holds the same generator, so it asks that and zero bytes cross. The client cannot
    /// derive (it renders; the server does the arithmetic), and putting the generator in the client
    /// hands every player the galaxy offline — a door that does not close again.
    ///
    /// **A DRAWING AID AND NOTHING ELSE.** The client caches it on disk; the server validates every
    /// destination itself. A player can edit their own cache and recompute any digest we choose, so the
    /// protection was never the digest — a forged cache draws a star nobody else can see and flies its
    /// owner to empty space.
    ///
    /// **CHUNKED**: 7.0 MB at the target census, which no carrier takes whole. `generation` is folded
    /// from the content and is identical across every part of one sky, so parts of two different skies
    /// cannot be spliced. A catalogue is drawn only once complete — never half a sky.
    ///
    /// ★ On the Bulk class since F8-15a (ruling PH83): the stars wait for the line, and no word of the game waits for
    /// them.
    ///
    /// Appended trailing variant (postcard additive rule).
    StarCatalogue {
        generation: u64,
        part: u32,
        parts: u32,
        rows: Vec<vd_core::look::StarRow>,
    },
    /// THE SKY'S LIVENESS BEAT (S11; approved under SL6 on 2026-08-27) — which sky the server believes
    /// is current, restated on a cadence whether or not it changed.
    ///
    /// ★ WHY A HEALTHY LANE MUST SAY SOMETHING. The catalogue above is send-on-change, and a galaxy does
    /// not change, so a correct server is SILENT on that lane essentially forever. Silence therefore
    /// carries no information — it is the signature of the healthy case AND of a dead emitter, and the
    /// client cannot tell which it is looking at:
    ///
    /// ```text
    ///   the sky did not change   ──┐
    ///                              ├──► ...both look EXACTLY like this: nothing arrives.
    ///   the emitter is broken    ──┘
    /// ```
    ///
    /// The client's own frames do not settle it either: frames prove the SERVER is running, not which
    /// sky it holds. This beat makes the healthy case audible, and the three outcomes separate:
    ///
    /// ```text
    ///   beat arrives, generation == mine   ──►  "nothing changed"      (healthy, and PROVEN so)
    ///   beat arrives, generation != mine   ──►  "I hold the wrong sky"
    ///   no beat at all                     ──►  "nobody is working"
    /// ```
    ///
    /// Eight bytes on a cadence against a 7.0 MB catalogue — the cheapest possible statement that the
    /// expensive one is still true. Appended trailing variant (postcard additive rule).
    SkyAlive {
        /// The generation the server's catalogue currently folds to.
        generation: u64,
    },
    /// ★ A WORLD ACTION REFUSED (the voxel foundation, slice 4; owner S4-2, 2026-09-07): names the
    /// client's `seq` and why, so a refused placement is never silent. Success needs no message — the
    /// block arrives on the diff lane. APPENDED (discriminant 17, minor 31).
    ActionRefused {
        seq: u64,
        reason: ActionRefusal,
    },
    /// ★ THE WORLD REFUSED (owner S4-3: a new arm, never a repurposed version refusal): one half of
    /// the client's world identity is not the cluster's. Both values and WHICH half are named, exactly
    /// as the coordinate-unit refusal names its two, and the session ends (slice 5: the refusal is
    /// binding). APPENDED (discriminant 18, minor 31).
    WorldRefused {
        ours: u64,
        theirs: u64,
        half: WorldHalf,
    },
    /// ★ ONE PART OF A REALM'S ARTIFACT (slice 8c stage C4c): the gateway's relay of a shard's
    /// `ShardToGateway::BulkFor` bytes to one named session — a [`BulkMsg`] the client decodes (the head, a pyramid
    /// level's part, or a tile); the gateway never decodes it. ★ On the Bulk class since F8-15a (ruling PH83; before,
    /// on the Control class): the ground waits for the line, and no word of the game waits for it. So a part and a word
    /// keep no order between them: a part can come before the row of its realm, and after the row left. APPENDED
    /// (discriminant 19, minor 32).
    ArtifactPart {
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
}

/// ★ THE INPUT LANE'S RATE (F8-6, ruling PH70; the step 1 plan's §3.100 item 4 (b)): a client states its stick in one
/// [`InputDatagram`] at each of its steps, this many a second, while the player holds it. A shard reads a stick that is
/// not stated again within two of the lane's periods and one tick as released (the ruling of 2026-08-15 item 3 (a); SL1
/// clause 6). A rate of the lane, not a part of the frame's format. Example: a player holds `W` and the link to the
/// planet's shard stops; the planet's shard reads no new stick after 0.15 s and stops the player.
pub const INPUT_LANE_HZ: u32 = 20;

/// The client input frame, [`INPUT_LANE_HZ`] a second (latest-wins; loss = skip a tick, never a wedge).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputDatagram {
    /// Strictly increasing per session; the gateway dedups and routes by seq
    /// relative to the transfer cut marker.
    pub seq: u64,
    /// The ONE input that must not be lost: triple-sent + CONTROL-confirmed.
    pub is_cut_marker: bool,
    pub client_tick: TickId,
    /// Movement axes in [-1, 1] (forward, strafe, vertical).
    pub movement: [f32; 3],
    /// Look delta (yaw, pitch) in radians.
    pub look: [f32; 2],
    /// Momentary action bits (jump, interact, ...); discrete WORLD-MUTATING actions
    /// ride reliable channels instead (v1.1). That owed reliable client→shard discrete-action arm
    /// has TWO consumers — P6 block-edit-forward AND P11 PvP fire-registration (DEFERRED D-39.1);
    /// it is build-once shared infra, never a per-feature fork (HR3).
    pub action_bits: u32,
}

impl InputDatagram {
    /// Every float component is finite — the AUTHORITATIVE-ingress gate (the server
    /// twin of the client's delivered-pose `sanitized()` chokepoint): a forged/corrupt
    /// NaN or Inf in `movement`/`look` would otherwise integrate into the shard's
    /// authoritative pose and STICK (NaN propagates through every subsequent tick),
    /// fanning out to every observer. Never trust network input — a shard MUST discard
    /// (and count) a non-finite datagram instead of integrating it.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.movement.iter().all(|c| c.is_finite()) && self.look.iter().all(|c| c.is_finite())
    }
}

/// Reliable per-subscription bulk data (chunk payloads land at P4/P6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BulkMsg {
    /// Opaque, content-addressed bulk blob; concrete chunk schemas arrive with
    /// terrain (P4) as additive variants.
    Blob {
        kind: BulkKind,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ THE DIFF LANE's rows (the voxel foundation, slice 4; SL6 row R-3, owner YES, ruling V6): one
    /// or more chunk rows of ONE realm, for the sessions the shard named in
    /// `ShardToGateway::BulkFor`. Rides `MsgClass::Bulk` (reliable, paced). APPENDED (discriminant 1,
    /// minor 31). The first producer is slice 10.
    ChunkRows { realm: RealmId, rows: Vec<ChunkRow> },
    /// ★ THE MANIFEST (R-3): under one coarse chunk, every chunk that holds a diff and the digest of
    /// its current row, so a session entering interest asks only for what it lacks. APPENDED
    /// (discriminant 2, minor 31). Slice 9 defines the digest's fold.
    ChunkManifest {
        realm: RealmId,
        coarse: ChunkCoord,
        digests: Vec<ChunkDigest>,
    },
    /// ★ THE ARTIFACT'S HEAD (slice 8c stage C4c; the SL6 row the owner approved 2026-09-19): what a
    /// realm's solve produced — the world tag it was solved under, the artifact's version, the macro
    /// lattice's edge, the digest, the tiles along a face's edge, and how many pyramid levels follow.
    /// A client refuses a part whose head it does not hold. APPENDED (discriminant 3, minor 32).
    ArtifactHead {
        realm: RealmId,
        world_tag: u64,
        version: u32,
        edge: u32,
        digest: [u64; 2],
        tiles_per_edge: u32,
        levels: u32,
        /// ★ The sea's level (slice 8c stage C5), whole metres over the ladder radius, or
        /// `i16::MIN` for a dry body: the client gives its body this sea with the head. Added
        /// inside minor 32 before any peer shipped it.
        sea_m: i16,
        /// ★ HOW MANY COAST PARTS FOLLOW (2026-09-22, ruling W10): the parts of
        /// [`BulkMsg::ArtifactCoast`] that carry the realm's coast mask. A client's cache is
        /// whole only when every one of them is here. A field APPEND to an arm minor 33 shipped,
        /// which moved [`crate::version::PROTO_MINOR_FLOOR`] to 34.
        coast_parts: u32,
        /// ★ THE DRAWN GROUND'S RANGE (2026-10-05, ruling B55, SL6 owner-approved): the lowest and
        /// the highest height the realm's macro field can draw, whole metres over the ladder
        /// radius, the spline's own overshoot included. Every host's chunk band reads these two
        /// words — none can compute them but the shard, which holds every row — so every host
        /// builds the same chunks, and the band never changes while a ship flies. A field APPEND
        /// to an arm minor 35 shipped, which moved [`crate::version::PROTO_MINOR_FLOOR`] to 36.
        low_m: i32,
        high_m: i32,
        /// ★ HOW MANY SEA-WIND PARTS FOLLOW (2026-10-18, ruling B109; SL6 owner-approved by B107 Q1): the parts of
        /// [`BulkMsg::ArtifactWind`] that carry the year's surface wind of each climate cell, after the coast's; zero for a
        /// body whose seasons do not run or that holds no sea. A client's cache is whole only when every one of them is
        /// here. A field APPEND to an arm minor 39 shipped, which moved [`crate::version::PROTO_MINOR_FLOOR`] to 40.
        wind_parts: u32,
        /// ★ WHETHER EACH TILE'S ROCK RECORD FOLLOWS IT (2026-11-19, ruling B263; the record's data owner-approved by
        /// B232): every [`BulkMsg::ArtifactTile`] of this realm's world is followed by its record in
        /// [`BulkMsg::ArtifactRecordPart`]s, and a tile is whole only with them; `false` for a world stored without the
        /// record. A field APPEND to an arm minor 44 shipped, which moved [`crate::version::PROTO_MINOR_FLOOR`] to 45.
        records: bool,
    },
    /// ★ ONE PART OF A PYRAMID LEVEL: level `level` (from 1), part `part` of `parts`, the heights in
    /// whole metres in the coarser lattice's node order — the globe from orbit. APPENDED
    /// (discriminant 4, minor 32).
    ArtifactPyramid {
        realm: RealmId,
        level: u32,
        part: u32,
        parts: u32,
        z_m: Vec<i16>,
        /// ★ The part's WATER WORDS (2026-09-21), one per height in the same order, or EMPTY for a
        /// level that carries none (the far view then reads the body's sea alone). Added inside
        /// minor 33 with the version's flag day.
        water_m: Vec<i16>,
    },
    /// ★ ONE TILE of node rows (the generator's own `ROW_BYTES`, row-major from the tile's origin;
    /// ten since the rock map landed, and the wire names no count of its own), shipped by the
    /// owning realm to an occupant under its interest. APPENDED (discriminant 5, minor 32).
    ArtifactTile {
        realm: RealmId,
        face: u8,
        tx: u32,
        ty: u32,
        #[serde(with = "vd_core::as_bytes")]
        rows: Vec<u8>,
    },
    /// ★ ONE PART OF THE COAST MASK (2026-09-22, ruling W10; the owner, from 1 400 km: "during
    /// flight the shores changes again all the time"): `bits` holds part `part` of `parts` of the
    /// realm's mask — ONE BIT PER FINE MACRO NODE in node order, bit `node % 8` of byte
    /// `node / 8`, set where the node stands at or under the sea. A part carries at most 32 KiB of
    /// bits, a tile's weight. The client holds the mask beside the pyramid and every level reads
    /// the water's SIDE off it, so the shoreline stands in one place at every rung. APPENDED
    /// (discriminant 6, minor 34).
    ///
    /// **Example.** The home planet's mask is 8.9 million bits — 1.1 MB, 34 parts — and it rides
    /// after the pyramid's parts on the realm audience, once per gateway.
    ArtifactCoast {
        realm: RealmId,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bits: Vec<u8>,
    },
    /// ★ ONE PART OF ONE FINISHED FINE TILE (the fine ground's way in, B2; SL6 owner-approved 2026-10-11, ruling B81
    /// Q3: ONE bulk part variant WITH A LEVEL, never one per level — HR3): `bytes` holds part `part` of `parts` of the
    /// tile's record (the generator's own form: its side, its square after its cuts and its mean levels, each coded),
    /// level `level` (1: the 128 m level) of the realm's tile `(face, tx, ty)`. A client assembles the parts and holds
    /// the tile once every part is here. Parts of at most 32 KiB, so the coder's worst case never passes a frame.
    /// APPENDED (discriminant 7, minor 37).
    ///
    /// **Example.** The belt tile (3, 23, 69) of the home planet leaves its shard as 13 parts of about 420 KB in all,
    /// shipped to the pilot who stands over it, nearest tiles first.
    FineTilePart {
        realm: RealmId,
        level: u8,
        face: u8,
        tx: u32,
        ty: u32,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ ONE PART OF THE SEA'S WIND (2026-10-18, ruling B109; SL6 owner-approved by B107 Q1: "the climate's wind ships"):
    /// `bytes` holds part `part` of `parts` of the realm's year surface wind per climate cell (the generator's own form,
    /// `vd_terrain::sea_wind::SeaWind::to_bytes`), computed once by the realm's shard on its stored ground. It rides after
    /// the coast's parts on the realm audience, once per gateway; parts of at most 32 KiB. APPENDED (discriminant 8,
    /// minor 40).
    ///
    /// **Example.** The home planet's wind is 16 200 cells of six bytes, 97 KB in three parts; the sun's glint on the sea
    /// off the coast stand reads its 1.9 m/s. (Since the record's version 4, ruling B156: with the seasons' covers and
    /// winds, 1.39 MB in 43 parts.)
    ArtifactWind {
        realm: RealmId,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ ONE PART OF THE FAR LAKES (2026-10-19, ruling B116 part 2; SL6 owner-approved: "Please build both parts right
    /// away"): `bytes` holds part `part` of `parts` of the realm's far lake list (the generator's own form,
    /// `vd_terrain::fine::far::encode_far_nodes`) — each 8 km node under or beside a lake, its wet share, its water level
    /// and its wet floor, folded from the realm's finished 128 m tiles once per world version. It comes LATE (the lake
    /// tiles are solved as the realm's idle work), so no head announces it: it rides the realm audience once per gateway
    /// when it exists, and a gateway serves it to a session that holds the realm's artifact. Parts of at most 32 KiB.
    /// APPENDED (discriminant 9, minor 41).
    ///
    /// **Example.** The home planet's list is 43 751 nodes, about 300 KB in ten parts; from 20 000 km the basin lake
    /// stands at its 128 m level −2 721 m with the outline its tiles give.
    ArtifactLakes {
        realm: RealmId,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ THE WEATHER'S STATEMENT (2026-10-27, ruling B147 WA1; SL6 owner-approved: "Yes, approve WA1"): the storm systems
    /// alive on the realm's body at one weather step, in the body's own units ([`WeatherUnits`]). A shard answers
    /// `GatewayToShard::WeatherWant` with it on the realm audience; the gateway keeps the newest per realm and relays each
    /// to every session that draws the realm (inside `ServerControlMsg::ArtifactPart`, unread). Live state (T3 class 2):
    /// the client never computes it. APPENDED (discriminant 10, minor 44).
    ///
    /// **Example.** The home planet at step 179 278 000: one southern low 3 000 km across, 16 hPa under its
    /// surroundings, drifting east at 1.3 m/s — about 30 bytes.
    WeatherStatement(WeatherStatement),
    /// ★ ONE PART OF ONE TILE'S ROCK RECORD (2026-11-19, ruling B263: "Record in parts"; the record's data owner-approved
    /// under SL6 by B232): `bytes` holds part `part` of `parts` of the tile `(face, tx, ty)`'s record (the generator's own
    /// coded block, `vd_terrain::structure::encode_tile`), at most 512 KiB a part. Every tile of a world whose head states
    /// `records` sends its rows in [`BulkMsg::ArtifactTile`] and its record in these parts after it, on the same realm
    /// audience; the gateway serves a tile only with its record whole, and the client joins the parts before it holds the
    /// tile. One path for every tile, bounded by construction: the transport carries at most 1 MiB a message, and a deep
    /// basin's record passes it (the home planet's largest 1.84 MB, 3.19 MB on the plates' boundaries by law). APPENDED
    /// (discriminant 11, minor 45).
    ///
    /// **Example.** The home planet's 2 166 tiles carry 87–90 MB of record: 2 163 tiles in one part each, the dry
    /// basin's tile (3, 12, 2) in four.
    ArtifactRecordPart {
        realm: RealmId,
        face: u8,
        tx: u32,
        ty: u32,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ ONE PART OF ONE PIECE OF A 16 m TILE'S PLANTS RECORD (rulings B386–B391; the data owner-approved under SL6 in principle by
    /// B386, its size measured — the plants' design §7a): `bytes` holds part `part` of `parts` of the piece `piece` of the tile
    /// `(face, tx, ty)`'s record (`vd_terrain::plants::record`'s pieces: a plane level `k` below `0xF0` — the canopy law's parts
    /// of each square, sent where the tile's own level `k` is — or `0xF0`, the standing trees and shrubs named by their
    /// candidates, sent where the tile is read whole), at most 32 KiB a part (the fine tiles' own). The planet's shard computes the record once from the
    /// stored world; the client draws what it is sent and computes each standing plant's facts by the generator's one code
    /// (B390). APPENDED (discriminant 12, minor 48).
    ///
    /// **Example.** A forested home-planet tile: its plane's level 0 ~1.2 MB in three parts, its level 3 ~25 KB, its plants
    /// ~4.4 MB in nine parts.
    PlantsPart {
        realm: RealmId,
        face: u8,
        tx: u32,
        ty: u32,
        piece: u8,
        part: u32,
        parts: u32,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
}

impl BulkMsg {
    /// Whose ground, blocks or weather this message is; `None` for a blob, which names no realm (F8-15a, ruling PH83).
    ///
    /// **Example.** A part of a tile of the home planet names the home planet.
    #[must_use]
    pub fn realm(&self) -> Option<RealmId> {
        match self {
            BulkMsg::Blob { .. } => None,
            BulkMsg::WeatherStatement(statement) => Some(statement.realm),
            BulkMsg::ChunkRows { realm, .. }
            | BulkMsg::ChunkManifest { realm, .. }
            | BulkMsg::ArtifactHead { realm, .. }
            | BulkMsg::ArtifactPyramid { realm, .. }
            | BulkMsg::ArtifactTile { realm, .. }
            | BulkMsg::ArtifactCoast { realm, .. }
            | BulkMsg::FineTilePart { realm, .. }
            | BulkMsg::ArtifactWind { realm, .. }
            | BulkMsg::ArtifactLakes { realm, .. }
            | BulkMsg::ArtifactRecordPart { realm, .. }
            | BulkMsg::PlantsPart { realm, .. } => Some(*realm),
        }
    }
}

/// ★ ONE WEATHER STEP OF A REALM'S BODY (ruling B147 WA1; the weather design §4.1–§4.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeatherStatement {
    /// The realm whose body the systems stand on.
    pub realm: RealmId,
    /// The GENERATION: changes when the body's weather epoch changes (a lost store), so a client drops its book and an
    /// old id never names a new storm.
    pub generation: u32,
    /// The weather step's index (the step's start over the weather step's length) and its universe tick.
    pub step: u64,
    pub at: UniverseTick,
    /// The systems alive then, by id.
    pub systems: Vec<WeatherSystem>,
}

/// ★ ONE STORM SYSTEM on its body's own grids (the weather design §4.1): no field can reach its bound but by a defect,
/// and a value outside its field is REFUSED by the writer ([`WeatherSystem::written`]), never clipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeatherSystem {
    /// Its identity within its generation.
    pub id: u32,
    /// Its centre, a unit direction in the body's own axes (its pole `+Z`, its prime meridian `+X`), in 1/32 767.
    pub centre: [i16; 3],
    /// Its radius, a share of half the body's circumference, in 1/65 535.
    pub radius: u16,
    /// Its central pressure against its surroundings, a share of the body's surface pressure, in 1/32 767.
    pub dp: i16,
    /// Its drift east and north, a share of the body's gravity-wave speed `√(g·H)`, in 1/32 767.
    pub drift: [i16; 2],
    /// Its strength on its life's curve (nought at its birth and its death, one at its peak), in 1/255 — the amplitude its
    /// drawing reads (the design's §4.1 named the life's share; the drawing needs the curve's value, which only the shard's
    /// laws give).
    pub strength: u8,
    /// 0 a low, 1 a high.
    pub kind: u8,
}

/// ★ THE BODY'S OWN UNITS a weather statement is written in — each read off the body's charter by both hosts alike, so
/// writer and reader agree to the bit: its radius `v_e²/(2g)` (the charter's escape velocity and gravity), its surface
/// pressure and its gravity-wave speed `√(g·H)` (`H` the charter's scale height).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherUnits {
    pub radius_m: f64,
    pub surface_pa: f64,
    pub wave_speed_ms: f64,
}

/// A unit of 1/32 767.
const WEATHER_I16: f64 = 32_767.0;
/// A unit of 1/65 535.
const WEATHER_U16: f64 = 65_535.0;
/// A unit of 1/255.
const WEATHER_U8: f64 = 255.0;

impl WeatherUnits {
    /// The units of a body under its charter; `None` for a charter with no air (no surface pressure or no scale height):
    /// no weather to state.
    #[must_use]
    pub fn of(charter: &vd_core::look::BodyCharter) -> Option<WeatherUnits> {
        let g = f64::from(charter.gravity_mm_s2) / 1_000.0;
        let escape = f64::from(charter.escape_velocity_mps);
        Some(WeatherUnits {
            radius_m: escape * escape / (2.0 * g),
            surface_pa: f64::from(charter.p_surf_pa?),
            wave_speed_ms: (g * f64::from(charter.scale_height_m?)).sqrt(),
        })
    }
}

/// `value` over `unit` in `steps`, rounded to the nearest; `None` outside `[-steps, steps]` (or `[0, steps]` when `signed`
/// is false) or not finite.
fn on_grid(value: f64, unit: f64, steps: f64, signed: bool) -> Option<i32> {
    let q = (value / unit * steps).round();
    let low = if signed { -steps } else { 0.0 };
    (q.is_finite() && (low..=steps).contains(&q)).then_some(q as i32)
}

impl WeatherSystem {
    /// ★ A SYSTEM WRITTEN on its body's grids — its `id` (the low 32 bits name it within its generation), a low or a high,
    /// its centre's unit direction `dir`, its radius, its central pressure, its drift east and north and its strength; `None` when any value lies outside its field (the caller counts it: a defect, never clipped).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn written(
        units: &WeatherUnits,
        id: u64,
        low: bool,
        dir: [f64; 3],
        radius_m: f64,
        dp_pa: f64,
        drift_ms: [f64; 2],
        strength: f64,
    ) -> Option<WeatherSystem> {
        let half_turn = std::f64::consts::PI * units.radius_m;
        let c = |v: f64| on_grid(v, 1.0, WEATHER_I16, true).map(|q| q as i16);
        let d = |v: f64| on_grid(v, units.wave_speed_ms, WEATHER_I16, true).map(|q| q as i16);
        Some(WeatherSystem {
            id: id as u32,
            centre: [c(dir[0])?, c(dir[1])?, c(dir[2])?],
            radius: on_grid(radius_m, half_turn, WEATHER_U16, false)? as u16,
            dp: on_grid(dp_pa, units.surface_pa, WEATHER_I16, true)? as i16,
            drift: [d(drift_ms[0])?, d(drift_ms[1])?],
            strength: on_grid(strength, 1.0, WEATHER_U8, false)? as u8,
            kind: u8::from(!low),
        })
    }

    /// Its centre's unit direction in the body's own axes.
    #[must_use]
    pub fn dir(&self) -> [f64; 3] {
        let v = self.centre.map(|q| f64::from(q) / WEATHER_I16);
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n > 0.0 { v.map(|x| x / n) } else { v }
    }

    /// Its radius, metres.
    #[must_use]
    pub fn radius_m(&self, units: &WeatherUnits) -> f64 {
        f64::from(self.radius) / WEATHER_U16 * std::f64::consts::PI * units.radius_m
    }

    /// Its central pressure against its surroundings, Pa.
    #[must_use]
    pub fn dp_pa(&self, units: &WeatherUnits) -> f64 {
        f64::from(self.dp) / WEATHER_I16 * units.surface_pa
    }

    /// Its drift east and north, m/s.
    #[must_use]
    pub fn drift_ms(&self, units: &WeatherUnits) -> [f64; 2] {
        self.drift
            .map(|q| f64::from(q) / WEATHER_I16 * units.wave_speed_ms)
    }

    /// Its strength on its life's curve, nought to one.
    #[must_use]
    pub fn strength(&self) -> f64 {
        f64::from(self.strength) / WEATHER_U8
    }

    /// Whether it is a low.
    #[must_use]
    pub fn is_low(&self) -> bool {
        self.kind == 0
    }
}

/// ★ ONE CHUNK ROW on the diff lane (R-3, R-13; the storage report's shape, §4.2): which chunk at
/// which rung, the tick the owner stated it (send-on-change, newest wins), and the skip-unknown bag
/// `vd_core::chunk_row` defines. The key and the instant ride here, never inside the bag; the rung is
/// inside the key. The row carries no pose: the address IS the position in the stating realm's frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRow {
    pub key: ChunkCoord,
    pub at: UniverseTick,
    #[serde(with = "vd_core::as_bytes")]
    pub bag: Vec<u8>,
}

/// One entry of a chunk manifest: a chunk and the digest of its current row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkDigest {
    pub chunk: ChunkCoord,
    pub digest: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BulkKind {
    /// ★TOMBSTONED (the voxel foundation, slice 4, minor 31): the P1.5 placeholder for a chunk's
    /// bytes. Never produced. Its living replacement is `BulkMsg::ChunkRows` and
    /// `BulkMsg::ChunkManifest`, typed rows under `MsgClass::Bulk`. Kept because deleting a nested
    /// variant renumbers `Catalog`; a producer may never fill it again.
    ChunkSnapshot,
    /// ★TOMBSTONED (slice 4, minor 31) — see `ChunkSnapshot`.
    ChunkDelta,
    Catalog,
}

/// Reliable per-subscription discrete gameplay events (proto_minor 14 — the first minor that ever
/// EMITS one; the enum was declared unroutable since P1.5, so reshaping `EntityRemoved` below was
/// lawful: no producer existed, no peer ever negotiated a wire that carried it). Rides the reliable
/// Control lane inside [`ServerControlMsg::Event`]; P9's gameplay signals append variants HERE.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EventMsg {
    Notice {
        text: String,
    },
    /// THE REMOVE MESSAGE (D-4(a), owner-picked 2026-08-13): the server-authoritative "this entity
    /// left your view". The client evicts the entity's track on THIS and on nothing else — absence
    /// from a datagram is never an eviction (the deliberate reliable-signal-only drop rule).
    ///
    /// `at` is the emitting shard's universe tick at the removal — the client's RESURRECT GUARD: the
    /// removal races the unreliable snapshot lane, so a straggler row for this entity with a stamp
    /// `<= at` is refused (it predates the removal), while a NEWER row is a genuine return (the
    /// player flew back) and clears the guard. Without it a reordered datagram would silently
    /// re-create the track this message just evicted — frozen forever, the exact defect again.
    EntityRemoved {
        entity: EntityId,
        at: UniverseTick,
    },
}

/// ★ THE INTERPOLATION BUFFER, in milliseconds — a CONTRACT between the two ends of the snapshot lane
/// (foundation slice 2, 2026-09-05). The client draws this far behind the freshest delivered snapshot
/// (`ClientInterpTuning::DEFAULT` reads it), so a shard must ship an occupant this far AHEAD of the
/// moment it comes within reach: the interest lead is the closing speed times this buffer plus one
/// tick. One number, two readers, so the lead and the delay cannot drift apart. 100–150 ms absorbs
/// 20 Hz jitter and datagram reorder (connection_plane.md latency budget); never extrapolation.
pub const INTERP_BUFFER_MS: f64 = 120.0;

/// ★ HOW LONG BOTH REALMS SHOW A THING PAST THE TAKE-OVER'S WORD, in milliseconds — a CONTRACT between the shard, the gateway and the
/// client (F8-16a; the step 1 plan's §3.124 item 3): at 20 ticks a second one tick for the picture that opens, one for two computers
/// whose clocks differ by a tick, and one for a row that the line loses. The source's copy goes on for this long, the gateway lets a
/// player's old and new picture overlap by no more, and the client tells a copy's last rows from a new stay by it.
///
/// ★ IT IS A TIME (F8-17b, ruling PH83; the step 1 plan's §3.128; D-PHYS-1 (bbbbbbbbbbbbb)): what makes a word late, a line and a hang, does
/// not wait for a tick. Before, it was three ticks at each rate, so 60 ms at 50 ticks a second. There a picture waits for a late computer
/// for up to five ticks, and the old picture had ended before the new one began.
///
/// **Example.** A player floats out of the third planet. System 7 says the player's first row one tick after it took the
/// player over, and the line loses that row. At the tick of the next row the planet's copy still stands in the old
/// picture, so the picture changes where both rows say one place.
pub const COPY_MS: u64 = 150;

/// [`COPY_MS`] in the ticks of a universe that makes `tick_hz` of them in a second, rounded up: 3 at 20, and 8 at 50.
#[must_use]
pub const fn copy_ticks(tick_hz: u32) -> u64 {
    (COPY_MS * tick_hz as u64).div_ceil(1_000)
}

/// ★ FOR HOW LONG THE PICTURES OF ITS REALM LEAVE A FIGURE OUT BEFORE IT IS NOT THERE, in milliseconds — a CONTRACT between the gateway and the client (ruling PH86): the time after
/// which the game's network takes a silent computer for gone. Each end counts by what comes of the realm, and never by a silence, so a computer that says nothing loses nobody. The
/// client counts so for each figure that it draws, and the gateway for its own player's one (F8-17b, the step 1 plan's §3.128).
///
/// **Example.** A walker stands in System 7, and System 7's computer starts again without the walker. It says at each tick where the ships are, and it names no walker. Five seconds later
/// the gateway asks who has the walker.
pub const LEFT_OUT_MS: u64 = 5_000;

/// [`LEFT_OUT_MS`] in the ticks of a universe that makes `tick_hz` of them in a second: 100 at 20, and 250 at 50.
#[must_use]
pub const fn left_out_ticks(tick_hz: u32) -> u64 {
    (LEFT_OUT_MS * tick_hz as u64).div_ceil(1_000)
}

/// One entity's state inside a snapshot frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntitySnap {
    pub entity: EntityId,
    pub pose: StampedPose,
}

/// One realm's PURE SELF-DESCRIPTION — its id, its own frame, its boundary and its parent link.
/// A shape says WHAT a realm looks like and NEVER where it is (the proto_minor-18 flag day,
/// `docs/design/window_lane.md` §2.4; owner-approved 2026-08-15 item 9): the one-meaning law.
/// WHERE a realm sits is exactly one party's statement — its parent's placement row — and rides
/// the placement lanes ([`RealmSnap`]) or arrives already composed ([`SceneRow`]). This type used
/// to carry a `center` whose meaning was "measured from whoever this message is addressed to",
/// which made one field mean a different number on every hop and required a chain of restating
/// parties to keep it true; the field is DELETED, not zeroed — a field that must be re-derived on
/// every hop is an invitation to re-derive it wrongly. THE CURE for the old known violator (a
/// multi-level shard emitting two frames with no hop between them) is structural: with no
/// position field, a shape cannot state a position in anyone's frame, so the violation is
/// unrepresentable.
///
/// Post-flag-day consumers are the still-running mesh scene lanes only
/// (`ShardToGateway::RealmSceneDelta`, [`crate::intershard::ChildSceneSet`]) — the client never
/// receives this type any more ([`SceneRow`] is the client's row). Those lanes are deleted whole
/// in Slice C2 and this type retires with them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealmShape {
    pub realm: RealmId,
    /// THIS realm's OWN frame — the frame its occupants and its own children are measured in.
    pub frame: FrameRef,
    pub shape: Boundary,
    pub parent: Option<RealmId>,
}

/// ONE ROW OF THE COMPOSED SCENE (proto_minor 18, `docs/design/window_lane.md` §2.4 — the VU
/// streaming contract realized: *a pose + a bag of signals*). The row arrives ready to draw: the
/// pose is already expressed in the level's ORIGIN frame at one stamp, and the bag carries the
/// row's whole appearance as tagged TLV (`vd_core::look` codec). The client applies zero
/// transforms and branches on NO realm kind — only on data presence:
///
/// - `TAG_LOOK` present  ⇒ a BODY: the realm's OWN self-authored outline (a running realm draws
///   itself — THE DRAW LAW, owner decision 10).
/// - `TAG_LOOK` absent + `TAG_LUMA` present ⇒ a MARKER: the parent-authored point-of-light datum
///   for a sleeping realm (photometric scalars, never an outline).
/// - Unknown tags are SKIPPED — signals extend forever with zero client change.
///
/// A third pixel source is unrepresentable: the two tags come from wire types
/// ([`crate::session_flow::BodyStmt`]) that structurally cannot carry each other's payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneRow {
    pub realm: RealmId,
    /// Hierarchy identity only — which realm authored this row's placement. Never a position.
    pub parent: Option<RealmId>,
    /// The row's ready-to-draw pose in the ORIGIN frame, stamp explicit PER ROW: held strata
    /// lawfully carry an older stamp than their level-mates (`window_lane.md` §2.6.4), declared
    /// here rather than hidden. `pose.frame` names the origin frame, which also states the tier
    /// (the drawn unit) explicitly — no receiver-side tier inference exists.
    pub pose: StampedPose,
    /// The tagged skip-unknown TLV bag (`vd_core::look`): the row's appearance. Empty ⇒ the
    /// realm is tracked but NOT drawn (a missing statement means the thing is not drawn — every
    /// pixel has exactly one lawful author, by construction).
    #[serde(with = "vd_core::as_bytes")]
    pub bag: Vec<u8>,
}

/// One REALM's authored placement inside a realm-snapshot frame (the frame-authority
/// observer feed, D-45(a) realm-unification FA-2a). A realm is NOT an entity — it is
/// keyed by [`RealmId`] (the render layer's `RealmScene` is `RealmId`-keyed), and
/// [`FrameRef::realm`] is a LOSSY inverse, so a moving realm's box cannot be recovered
/// from an [`EntitySnap`]'s `pose.frame`. Its parent shard AUTHORS this pose each tick
/// ({input signals} + {ambient physics} → pose; a passive orbiting body is the
/// zero-signal degenerate case) and SHIPS it to observers as a latest-wins,
/// FireAndForget row — never acked, always re-derivable (kept STRICTLY separate from the
/// child-shard authority feed). EVERY direct child ships a row, static and moving alike
/// (owner Q3, the placement arc): "movers only" was a motion test deciding what the feed
/// ships, which SL4 forbids — so a walk/static forest with children now puts rows on the
/// wire too (the old zero-bytes floor was that filter's artifact, re-baselined with it).
///
/// SELF-DESCRIBING PLACEMENT EDGE (proto_minor 8). A row is the graph edge `(head, tail, value)`:
/// `frame` is the HEAD — the CHILD's own frame, the frame that realm's occupants are measured in;
/// `pose.frame` is the TAIL — the frame the value is measured in; `pose.pos`/`pose.vel` are the value,
/// that realm's centre expressed in the tail's frame. Head and tail therefore DIFFER on every real row;
/// a row where they are equal is a realm claiming to be its own parent.
///
/// THE TAIL IS WHOEVER IS SHIPPING THE ROW, which for a row a shard authors and emits directly is that
/// shard's own frame — the child's parent — and stays so all the way to the client. On the observation
/// cascade ([`crate::intershard::RealmCascade`]) it is instead the frame of the realm the row is being
/// shipped DOWN to, because each level restates the value from that child's centre before sending it,
/// and it does so precisely so the party at the bottom holds one space rather than two. The head never
/// moves: it is a property of the row's own realm, not of the hop.
///
/// The head is carried rather than derived because [`FrameRef::realm`] is a LOSSY inverse: an
/// `AreaLocal { planet_seed, area_seed }` collapses to `RealmId::Area(area_seed)`, and no receiver can
/// invert that without already knowing which planet holds the area — i.e. without the very hierarchy it
/// is trying to build. Carrying the head means a receiver needs no join against the reliable shape lane,
/// no per-session scene mirror, and no ordering guarantee between the two lanes: the unreliable pose row
/// is complete on its own. The cost is one discriminant byte plus one or two u64 varints, on rows bounded
/// by MOVING DIRECT CHILDREN — tens — never by entities. MEASURED, encoding the real type: **2 B/row** for
/// a `PlanetCentered` head and **3 B/row** for the two-seed `AreaLocal` head at the small seeds the shipped
/// forest generates, and **21 B/row** at full-width `u64` seeds, which is the true worst case (an earlier
/// estimate of "≤19 B" here was two bytes short — two 10-byte varints plus the discriminant).
///
/// THE HEAD RIDES THE CLIENT-FACING DATAGRAM TOO, deliberately, and the reason is that there is no other
/// datagram to keep it off. The parent-to-parent hop and the client feed are ONE byte stream: a level
/// receives a [`crate::intershard::RealmCascade`], and a level with nobody standing on it forwards those
/// exact bytes to its own gateway as `ShardToGateway::RealmFrame` without decoding them. Giving the client
/// a leaner row would mean the bottom level decoding every row, stripping a field and re-encoding — the
/// one thing a leaf is defined by not doing, and the property `cascade_rows_converted == 0` is the
/// measurement of. The client itself reads `realm` and `pose` and ignores the head; it pays two bytes a row
/// on rows counted in tens, in exchange for the leaf staying a pass-through. Judged against re-splitting the
/// type, that is the cheaper side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealmSnap {
    pub realm: RealmId,
    /// The edge HEAD: the CHILD realm's OWN frame (see the type docs). Not derivable from `realm`.
    pub frame: FrameRef,
    /// The edge TAIL + VALUE: `pose.frame` is the frame of whoever is shipping this row, `pose.pos` this
    /// realm's centre measured in it (see the type docs for why that is the authoring parent on one lane
    /// and the receiving child on the other).
    pub pose: StampedPose,
}

/// The 20 Hz per-subscription world-state datagram.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotDatagram {
    pub sub: SubId,
    /// The sending shard's count of its frames. It grows in one life of the shard's process and starts again at 0 in
    /// the next one; [`FrameOrder`] orders the frames of a subscription (stale frames dropped).
    pub frame_id: u64,
    /// The SENDER's local sim tick (there is NO global sim tick).
    pub source_tick: TickId,
    /// The analytic clock value this frame's poses are stamped against.
    pub universe_tick: UniverseTick,
    pub entities: Vec<EntitySnap>,
}

/// ★ THE PLACE OF A FRAME IN ITS SUBSCRIPTION: the universe tick first, then the shard's count (F4; ruling PH50; the step 1
/// plan's §3.80). A shard counts its frames from 0 at each start of its process, and a subscription can outlive a process.
/// The universe tick never goes back, in no life of a shard. In one life the tick never falls while the count grows, so the
/// order there is the order of the count.
///
/// **Example.** System 7's shard dies after its frame 254, at tick 1 300, and starts again under its own number. Its first
/// frame is frame 0 at tick 1 365. That frame is the newer one, so the client draws the player that came back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FrameOrder {
    pub universe_tick: UniverseTick,
    pub frame_id: u64,
}

impl SnapshotDatagram {
    /// This frame's place in its subscription.
    #[must_use]
    pub fn order(&self) -> FrameOrder {
        FrameOrder {
            universe_tick: self.universe_tick,
            frame_id: self.frame_id,
        }
    }
}

/// The per-subscription REALM-placement datagram (D-45(a) realm-unification FA-2a): the
/// twin of [`SnapshotDatagram`] carrying a shard's authored placements for the RENDERABLE
/// REALMS it parents (a moving planet/station/ship box), keyed by [`RealmId`] not
/// [`EntityId`]. Shares [`SnapshotDatagram`]'s staleness discipline (latest-wins, unreliable; ★ its own order is the
/// count alone, because one gateway counts it for a whole session, where the frames of a shard take
/// [`FrameOrder`]) and is partitioned by the SAME MTU budget. A shard
/// emits this ONLY when it parents ≥1 moving/renderable child, so at walk/static scale
/// (every placement identity ⇒ no moving child) NOTHING is sent — zero bytes, byte-identical
/// to the pre-plant wire. FA-2c wires the emit; this is the frozen SHAPE plant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealmSnapshotDatagram {
    pub sub: SubId,
    /// Monotonic per-sub frame counter (stale frames dropped) — the realm feed's own
    /// counter, independent of the entity snapshot's `frame_id`. On the composed client feed
    /// (proto_minor 18) this is the per-session monotone counter the connection plane stamps —
    /// lawful because a composed row is a NEW row it authors from attested inputs — so the
    /// client's staleness gate collapses to ONE feed counter (single author) plus the epoch.
    pub frame_id: u64,
    /// The SENDER's local sim tick (there is NO global sim tick).
    pub source_tick: TickId,
    /// The analytic clock value this frame's placements are authored against.
    pub universe_tick: UniverseTick,
    /// The scene epoch these rows belong to (proto_minor 18, `docs/design/window_lane.md`
    /// §2.4/§2.7) — the same counter [`ServerControlMsg::RealmRegistry`] carries. The client
    /// applies rows only at its CURRENT epoch: an older epoch is a straggler from the previous
    /// scene (dropped + counted `stale_epoch_rows`), a NEWER epoch raced its own level on the
    /// reliable lane and is held one beat (§2.7). On the still-running shard-authored mesh
    /// lanes (dead in Slice C2 with their lanes) this field is stamped 0 — those bytes reach
    /// no client any more; only the composed feed carries a live epoch.
    pub origin_epoch: u64,
    /// ★ THE SKY ANCHOR (owner ruling 2026-09-02 R1): the observer's ORIGIN realm — the realm the
    /// picture is composed in — placed in the frame the star catalogue is stated in (the galaxy's),
    /// at this tick, in that frame's own step. The gateway lifts the origin's own zero up the
    /// observer chain to state it; the client places its ONE star cloud by it and never rebuilds
    /// the cloud. `None` while the chain does not reach the sky's frame (nothing is drawn rather
    /// than a wrong sky). Latest-wins with the rest of the datagram, and repeated on every chunk of
    /// one tick so no chunk order can lose it.
    pub sky_anchor: Option<StampedPose>,
    pub realms: Vec<RealmSnap>,
}

/// The fixed per-datagram overhead (sub + frame_id + source_tick + universe_tick + origin_epoch +
/// the sky anchor + the rows-vec length prefix) — a postcard upper bound, pinned by
/// `the_realm_datagram_header_fits_its_budget_at_every_maximum`. Subtracted from the budget so a
/// packed chunk's ENCODED size stays under the datagram MTU. The sky anchor (2026-09-02) is the
/// largest item in it: a full stamped pose whose cells may sit anywhere in the galaxy.
const SNAPSHOT_HEADER_BUDGET: usize = 184;

/// The fixed overhead of one [`crate::session_flow::ShardToGateway::WindowFramePart`] (the tag + the
/// fence + the window + the stamp + the part + the count + the hop row + the rows-vec length prefix)
/// — a postcard upper bound, pinned by `the_window_frame_part_header_fits_its_budget_at_every_maximum`.
/// Until minor 35 the window frame was cut under the realm datagram's [`SNAPSHOT_HEADER_BUDGET`], and
/// nothing measured it against that: MEASURED 2026-09-27, the older frame's widest header is 187
/// bytes, three over, because a hop to a ship names a 128-bit entity. The part's two numbers make it
/// 197, so the frame has its own budget.
const WINDOW_FRAME_HEADER_BUDGET: usize = 197;

/// The conservative datagram budget every shard's snapshot partitioning must stay at
/// or below: derived from the IPv6 minimum-MTU QUIC datagram floor minus headroom for
/// the gateway's `sub_id` re-tag and QUIC/UDP overhead. A configured budget above this
/// risks the path MTU; the bin asserts it at boot (never-silent, audit GW-1 §6.3).
pub const CONSERVATIVE_DATAGRAM_BUDGET: usize = 1200;

/// Split a world's entities into chunks each of which encodes to <= `budget_bytes` as a
/// `SnapshotDatagram` (`connection_plane.md` §6.3: oversize snapshots are partitioned BY
/// CONTENT into independent self-contained datagrams). THE shared, shard-agnostic
/// partitioner — every shard calls this so a full-world snapshot never silently exceeds
/// the QUIC datagram MTU (audit GW-1). Each returned chunk is non-empty (a single entity
/// larger than the budget still ships alone, where the transport's counted-drop guard
/// catches the impossible case). Greedy, deterministic, O(n) encodes.
#[must_use]
pub fn partition_entities(entities: &[EntitySnap], budget_bytes: usize) -> Vec<Vec<EntitySnap>> {
    partition_rows(entities, budget_bytes, SNAPSHOT_HEADER_BUDGET)
}

/// Split REALM placements into datagram-sized chunks — the [`RealmSnapshotDatagram`] twin of
/// [`partition_entities`] (D-45(a) FA-2c), sharing the SAME greedy MTU budget so a realm feed
/// never exceeds the datagram MTU (audit GW-1). EMPTY in ⇒ EMPTY out.
///
/// ★ THE SPECIFICATION of [`realm_datagram_tails`] since the physics track's F8-15c: the gateway cuts the encoded rows,
/// and a test compares each datagram with the one that this cut makes.
#[cfg(test)]
fn partition_realms(realms: &[RealmSnap], budget_bytes: usize) -> Vec<Vec<RealmSnap>> {
    partition_rows(realms, budget_bytes, SNAPSHOT_HEADER_BUDGET)
}

/// The first fields of a [`RealmSnapshotDatagram`]: what each session's frame says for itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RealmDatagramHead {
    pub sub: SubId,
    pub frame_id: u64,
    pub source_tick: TickId,
    pub universe_tick: UniverseTick,
    pub origin_epoch: u64,
}

impl RealmDatagramHead {
    /// One [`RealmSnapshotDatagram`] as it goes to the client: this head, then one of [`realm_datagram_tails`].
    #[must_use]
    pub fn with_tail(&self, tail: &[u8]) -> Vec<u8> {
        let bytes = Vec::with_capacity(SNAPSHOT_HEADER_BUDGET + tail.len());
        let mut bytes = encoded_onto(self, bytes);
        bytes.extend_from_slice(tail);
        bytes
    }
}

/// ★ ONE PICTURE'S REALM ROWS, EACH ONE ENCODED ONCE (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120
/// item 3 (f)): the last two fields of each [`RealmSnapshotDatagram`] of one tick, the sky anchor and a chunk of the
/// rows, each datagram within `budget_bytes`. A tail names no session, so the sessions that see the same picture share
/// it.
///
/// Before, the gateway encoded each row of each session two times: once to measure it, once to send it.
///
/// **Example.** 1 000 players stand on the home planet: the rows of its star system are encoded once a tick, and each
/// player's datagram is a head of some bytes and a copy.
///
/// ★ A picture with no row makes one datagram all the same (F8-16b): its tick says up to which moment the client can draw it,
/// and its anchor where the galaxy is. **Example.** A pilot is alone in a hull, far from everything. The pilot's own figure
/// comes at each tick, and this datagram says at each tick that nothing else is there.
#[must_use]
pub fn realm_datagram_tails(
    sky_anchor: Option<&StampedPose>,
    realms: &mut dyn Iterator<Item = RealmSnap>,
    budget_bytes: usize,
) -> Vec<Vec<u8>> {
    let mut rows = Vec::new();
    let mut ends = vec![0usize];
    for realm in realms {
        rows = encoded_onto(&realm, rows);
        ends.push(rows.len());
    }
    let sizes: Vec<usize> = ends.windows(2).map(|w| w[1] - w[0]).collect();
    let mut chunks = chunk_boundaries(&sizes, budget_bytes, SNAPSHOT_HEADER_BUDGET);
    if chunks.is_empty() {
        chunks.push((0, 0));
    }
    let head = encoded_onto(&sky_anchor, Vec::new());
    chunks
        .into_iter()
        .map(|(start, end)| {
            let tail = encoded_onto(&((end - start) as u64), head.clone());
            [&tail, &rows[ends[start]..ends[end]]].concat()
        })
        .collect()
}

/// `value` encoded behind the bytes that `onto` holds already. A closed type of this crate encodes infallibly.
fn encoded_onto<T: Serialize>(value: &T, onto: Vec<u8>) -> Vec<u8> {
    postcard::to_extend(value, onto).expect("a closed wire type encodes into a growing buffer")
}

/// Split a window frame's authored rows into the parts of one tick — the cut of [`realm_datagram_tails`] under the
/// window frame part's own header ([`WINDOW_FRAME_HEADER_BUDGET`]), so each part, with its hop and
/// its place in the tick, encodes within the datagram budget. EMPTY in ⇒ EMPTY out; the shard still
/// sends one part with no rows, because the stamp itself is what the composer aligns chains on.
///
/// Example: the home star system's nine planets at the development budget of 1 100 bytes come out
/// as two parts, six planets and three.
#[must_use]
pub fn partition_window_rows(realms: &[RealmSnap], budget_bytes: usize) -> Vec<Vec<RealmSnap>> {
    partition_rows(realms, budget_bytes, WINDOW_FRAME_HEADER_BUDGET)
}

/// THE STAR CATALOGUE, chunked under the carrier's budget (S11) — the THIRD user of the one
/// partitioner, and it adds no bin-packing code at all.
///
/// ★ WHY THE CATALOGUE MUST BE CHUNKED AT ALL. It is the only message in the tree whose size grows
/// with the world: 150,000 systems at ~47 bytes is 7.0 MB in one piece, and no carrier takes that.
/// Unchunked it does not arrive slowly — it does not arrive, and an empty sky with nothing in any log
/// is the failure mode S11 exists to prevent.
///
/// **THE BUDGET IS AN ARGUMENT, NOT A CONSTANT**, and that is what makes this testable today. THE world
/// holds three stars, so the real budget can never split it — but a test may pass a budget of one row and
/// exercise the split, the reassembly and a missing part at the world we actually have. That is a
/// function's input, never a second world (SL5). What genuinely waits for the census is whether 7.0 MB
/// specifically behaves, which is a different claim from whether chunking works.
#[must_use]
pub fn partition_stars(
    rows: &[vd_core::look::StarRow],
    budget_bytes: usize,
) -> Vec<Vec<vd_core::look::StarRow>> {
    partition_rows(rows, budget_bytes, SNAPSHOT_HEADER_BUDGET)
}

/// The shared greedy MTU partitioner for a snapshot row type (`EntitySnap` / `RealmSnap`, DRY). A
/// BRANCHLESS generic shim (HR5): it maps each row to its encoded size and slices by the chunk ranges
/// [`chunk_boundaries`] computes — ALL the bin-packing branching lives in that MONOMORPHIC helper, so a
/// new row-type monomorphization adds ZERO uncovered per-mono branch.
fn partition_rows<T: Serialize + Copy>(
    rows: &[T],
    budget_bytes: usize,
    header: usize,
) -> Vec<Vec<T>> {
    let sizes: Vec<usize> = rows
        .iter()
        .map(|r| {
            postcard::to_allocvec(r)
                .map(|v| v.len())
                .unwrap_or(SNAPSHOT_HEADER_BUDGET)
        })
        .collect();
    chunk_boundaries(&sizes, budget_bytes, header)
        .into_iter()
        .map(|(s, e)| rows[s..e].to_vec())
        .collect()
}

/// Greedy MTU bin-packing over the ENCODED SIZES of a row list: the `[start, end)` chunk index ranges
/// that keep each chunk's body at or under the budget (one oversize row still ships alone). MONOMORPHIC
/// (takes only `&[usize]`), so ALL the partition branching is covered ONCE here (HR5) and every typed
/// `partition_*` shim stays branchless. `header` is the fixed per-datagram overhead subtracted first.
fn chunk_boundaries(sizes: &[usize], budget_bytes: usize, header: usize) -> Vec<(usize, usize)> {
    let body_budget = budget_bytes.saturating_sub(header).max(1);
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut current_bytes = 0usize;
    for (i, &sz) in sizes.iter().enumerate() {
        // Start a new chunk if this row would overflow the body budget — unless the current chunk is
        // empty (`i > start`; one oversize row still ships alone).
        if i > start && current_bytes + sz > body_budget {
            bounds.push((start, i));
            start = i;
            current_bytes = 0;
        }
        current_bytes += sz;
    }
    if start < sizes.len() {
        bounds.push((start, sizes.len()));
    }
    bounds
}

/// What a client does with one arriving [`SnapshotDatagram`], given the
/// subscription it currently holds and the newest frame it has applied for
/// that sub ([`FrameOrder`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotVerdict {
    /// Apply the frame's entities and advance the per-sub high-water to this frame.
    Apply,
    /// Drop: the datagram targets a subscription the client does not hold (a stale
    /// in-flight frame after a re-subscribe).
    DropForeignSub,
    /// Drop: a STRICTLY-older frame — a late straggler from a past tick.
    DropStale,
}

/// The strictly-older staleness predicate shared by every latest-wins frame gate (D-45(a) FA-2c): a
/// frame STRICTLY below the per-feed `high_water` is a late straggler (stale); an EQUAL one is a
/// sibling chunk of the CURRENT frame (a partitioned multi-datagram snapshot) and is NOT stale — each
/// chunk self-contained, latest-wins. Extracted so the entity [`classify_snapshot`] and the realm-feed
/// gate (`vd_client::RealmView`) share the ONE `<` comparison and can never drift (DRY; §6.3).
/// `T` is the feed's own order: a [`FrameOrder`] for the frames of a shard, whose count starts again with its process; the
/// plain count for the realm feed, which one gateway counts for the whole session.
#[must_use]
pub fn is_stale<T: Ord>(high_water: Option<T>, frame: T) -> bool {
    high_water.is_some_and(|hw| frame < hw)
}

/// THE §6.3 snapshot staleness gate, shared by every snapshot consumer (the
/// in-process `ScriptedClient` and the real client) so they cannot drift: a
/// strictly-older frame is stale ([`is_stale`] over [`FrameOrder`]), but an EQUAL one is a sibling chunk
/// of the current tick (a partitioned multi-datagram snapshot) and is APPLIED —
/// each chunk self-contained, latest-wins. A sub the client does not hold drops.
///
/// `held_subs` is the SET of subscriptions the client currently holds (Track R / 1d.2d):
/// during a cross-shard transfer the client holds BOTH the source and dest subs for the
/// overlap window, so a frame on EITHER is admitted (the render layer composites the avatar
/// to ONE sub via `AuthorityChanged`/`DeliveredView`). A frame on a sub NOT in the set is a
/// stale in-flight datagram for a closed/never-opened sub and drops.
#[must_use]
pub fn classify_snapshot(
    held_subs: &std::collections::BTreeSet<SubId>,
    high_water: Option<FrameOrder>,
    snap_sub: SubId,
    snap_order: FrameOrder,
) -> SnapshotVerdict {
    if !held_subs.contains(&snap_sub) {
        return SnapshotVerdict::DropForeignSub;
    }
    if is_stale(high_water, snap_order) {
        return SnapshotVerdict::DropStale;
    }
    SnapshotVerdict::Apply
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::entity_kind::EntityKind;
    use vd_core::glam::DVec3;

    fn eid() -> EntityId {
        EntityId::pack(EntityKind::Player, 1, 1, 1)
    }

    /// ★ G-COPY-TIME, the contract (F8-17b, ruling PH83; the step 1 plan's §3.128): 150 ms at each rate, and never less than one tick.
    #[test]
    fn the_overlap_of_two_computers_is_a_time() {
        let ticks = [1, 5, 10, 20, 50, 60].map(copy_ticks);
        assert_eq!(ticks, [1, 1, 2, 3, 8, 9]);
    }

    #[test]
    fn is_stale_is_the_strictly_older_predicate() {
        // The shared latest-wins scalar (FA-2c): no high-water ⇒ never stale; strictly-older ⇒ stale;
        // EQUAL (a sibling chunk of the current frame) and NEWER ⇒ fresh.
        assert!(!is_stale(None, 0));
        assert!(is_stale(Some(5), 4));
        assert!(!is_stale(Some(5), 5));
        assert!(!is_stale(Some(5), 6));
    }

    /// A frame at `tick` with the count `frame_id`.
    fn order(tick: u64, frame_id: u64) -> FrameOrder {
        FrameOrder {
            universe_tick: UniverseTick(tick),
            frame_id,
        }
    }

    /// Frame `n` of one life of a shard's process: its tick and its count grow together.
    fn frame(n: u64) -> FrameOrder {
        order(1_000 + n, n)
    }

    #[test]
    fn classify_snapshot_applies_siblings_and_drops_stale_or_foreign() {
        use std::collections::BTreeSet;
        let held = SubId(0);
        let none: BTreeSet<SubId> = BTreeSet::new();
        let one: BTreeSet<SubId> = BTreeSet::from([held]);
        let other: BTreeSet<SubId> = BTreeSet::from([SubId(9)]);
        // No sub held yet, or a set without this sub: foreign.
        assert_eq!(
            classify_snapshot(&none, None, held, frame(5)),
            SnapshotVerdict::DropForeignSub
        );
        assert_eq!(
            classify_snapshot(&other, Some(frame(5)), held, frame(5)),
            SnapshotVerdict::DropForeignSub
        );
        // Held sub, no high-water yet: apply.
        assert_eq!(
            classify_snapshot(&one, None, held, frame(5)),
            SnapshotVerdict::Apply
        );
        // Newer frame: apply (advances the tick).
        assert_eq!(
            classify_snapshot(&one, Some(frame(5)), held, frame(6)),
            SnapshotVerdict::Apply
        );
        // EQUAL frame: a sibling chunk of the current tick — apply (latest-wins).
        assert_eq!(
            classify_snapshot(&one, Some(frame(5)), held, frame(5)),
            SnapshotVerdict::Apply
        );
        // Strictly older: stale.
        assert_eq!(
            classify_snapshot(&one, Some(frame(5)), held, frame(4)),
            SnapshotVerdict::DropStale
        );
        // TWO held subs (the transfer overlap): a frame on EITHER is admitted.
        let two: BTreeSet<SubId> = BTreeSet::from([SubId(0), SubId(1)]);
        assert_eq!(
            classify_snapshot(&two, None, SubId(0), frame(1)),
            SnapshotVerdict::Apply
        );
        assert_eq!(
            classify_snapshot(&two, None, SubId(1), frame(1)),
            SnapshotVerdict::Apply
        );
        // A third sub not in the held set still drops.
        assert_eq!(
            classify_snapshot(&two, None, SubId(2), frame(1)),
            SnapshotVerdict::DropForeignSub
        );
    }

    /// ★ G-NEW-SHARD at the wire (F4; ruling PH50; the step 1 plan's §3.80): a shard that starts again under its own number
    /// counts its frames from 0, and its frames are still the newer ones.
    ///
    /// Example: System 7's shard dies after frame 254 at tick 1 300. Its new process sends frame 0 at tick 1 365.
    #[test]
    fn a_frames_order_is_its_tick_first_and_then_its_count() {
        let (last, first) = (order(1_300, 254), order(1_365, 0));
        // (the newest frame applied, the frame that comes): whether it is stale.
        let read = [
            (last, first),
            (first, last),
            (first, order(1_301, 255)),
            (order(1_365, 3), order(1_365, 2)),
            (order(1_365, 3), order(1_365, 3)),
            (order(1_365, 3), order(1_366, 4)),
        ]
        .map(|(newest, comes)| is_stale(Some(newest), comes));
        assert_eq!(
            read,
            [false, true, true, true, false, false],
            "the new life's first frame; a late frame of the old life, twice; at one tick the count decides, and an equal \
             frame is a sibling chunk; the next frame"
        );
        let snap = SnapshotDatagram {
            sub: SubId(1),
            frame_id: 254,
            source_tick: TickId(7),
            universe_tick: UniverseTick(1_300),
            entities: vec![],
        };
        assert_eq!(snap.order(), last);
    }

    proptest::proptest! {
        /// In one life of a shard the order of two frames is the order of their counts, as it was before the tick joined it: the
        /// tick never falls while the count grows, and the chunks of one frame share both.
        #[test]
        fn in_one_life_the_order_of_two_frames_is_the_order_of_their_counts(
            tick in 0_u64..1 << 40,
            count in 0_u64..1 << 40,
            ticks_on in 0_u64..100,
            frames_on in 0_u64..100,
        ) {
            let first = order(tick, count);
            let later = order(tick + ticks_on * frames_on.min(1), count + frames_on);
            proptest::prop_assert_eq!(
                [is_stale(Some(first), later), is_stale(Some(later), first)],
                [
                    is_stale(Some(first.frame_id), later.frame_id),
                    is_stale(Some(later.frame_id), first.frame_id)
                ]
            );
        }
    }

    #[test]
    fn control_messages_roundtrip() {
        let msgs = vec![
            ServerControlMsg::Welcome {
                version: ProtoVersion::CURRENT,
                session: SessionId(5),
                session_fence: Fence(1),
                epoch: EpochId(2),
            },
            ServerControlMsg::SubscriptionOpened {
                sub: SubId(3),
                frame: FrameRef::SystemSpace { system_seed: 9 },
            },
            ServerControlMsg::SubscriptionClosing { sub: SubId(3) },
            ServerControlMsg::AuthorityChanged {
                entity: eid(),
                sub: SubId(4),
            },
            ServerControlMsg::RequestCut {
                transfer: TransferId(7),
            },
            ServerControlMsg::CutConfirmed {
                transfer: TransferId(7),
                marker_seq: 99,
            },
            ServerControlMsg::TransferCosmetic {
                transfer: TransferId(7),
                progress_pct: 50,
            },
            ServerControlMsg::TransferRejected {
                transfer: TransferId(7),
                reason: TransferRejectReason::SpatiallyObstructed,
            },
            ServerControlMsg::Ping { nonce: 1 },
            ServerControlMsg::Close {
                reason: "test".into(),
            },
            ServerControlMsg::UniverseRate { tick_hz: 50 },
            ServerControlMsg::OwnEntity { entity: eid() },
        ];
        for msg in msgs {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            let back: ServerControlMsg = postcard::from_bytes(&bytes).expect("decode");
            assert_eq!(back, msg);
        }
    }

    #[test]
    fn appended_variant_is_additive_a_prior_variant_decodes_unchanged() {
        // The minor-1 additive shape: bytes a minor-0 sender produced (any variant
        // BEFORE UniverseRate) still decode unchanged on a minor-1 decoder — appending
        // a trailing variant never shifts a prior variant's discriminant or framing.
        let prior = ServerControlMsg::Close {
            reason: "bye".into(),
        };
        let bytes = postcard::to_allocvec(&prior).expect("encode");
        let back: ServerControlMsg = postcard::from_bytes(&bytes).expect("decode");
        assert_eq!(back, prior);
        // And the new variant itself is a clean self-contained message.
        let rate = ServerControlMsg::UniverseRate { tick_hz: 20 };
        let rate_bytes = postcard::to_allocvec(&rate).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&rate_bytes).expect("decode"),
            rate
        );
    }

    #[test]
    fn own_entity_is_additive_minor_2_and_prior_variants_decode_unchanged() {
        // The minor-2 additive shape: OwnEntity is appended AFTER UniverseRate, so bytes a
        // minor<2 sender produced (any variant BEFORE OwnEntity, including the minor-1
        // UniverseRate itself) still decode unchanged on a minor-2 decoder — appending a
        // trailing variant never shifts a prior variant's discriminant or framing.
        let prior = ServerControlMsg::UniverseRate { tick_hz: 50 };
        let bytes = postcard::to_allocvec(&prior).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&bytes).expect("decode"),
            prior
        );
        // The new variant itself is a clean self-contained message.
        let own = ServerControlMsg::OwnEntity { entity: eid() };
        let own_bytes = postcard::to_allocvec(&own).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&own_bytes).expect("decode"),
            own
        );
    }

    #[test]
    fn event_is_additive_minor_14_and_prior_variants_decode_unchanged() {
        // Appended AFTER RealmSceneDelta ⇒ a minor<14 sender's bytes (any prior variant, here
        // OwnEntity) still decode unchanged on a minor-14 decoder — a trailing variant never
        // shifts a prior discriminant/framing.
        let prior = ServerControlMsg::OwnEntity { entity: eid() };
        let prior_bytes = postcard::to_allocvec(&prior).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&prior_bytes).expect("decode"),
            prior
        );
        // The new variant itself is a clean self-contained message, payload intact.
        let ev = ServerControlMsg::Event(EventMsg::EntityRemoved {
            entity: eid(),
            at: UniverseTick(9),
        });
        let ev_bytes = postcard::to_allocvec(&ev).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&ev_bytes).expect("decode"),
            ev
        );
    }

    /// One full-width composed row for the scene-message fixtures: every field non-default
    /// (a dropped field cannot pass as a lucky zero), the bag a real `vd_core::look` blob.
    fn scene_row() -> SceneRow {
        use vd_core::glam::DVec3;
        SceneRow {
            realm: RealmId::Planet(7),
            parent: Some(RealmId::System(7)),
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(20.0, -3.0, 5.0),
                UniverseTick(100),
            ),
            bag: vd_core::look::look_bag(&Boundary::Shell { r: 10.0 }),
        }
    }

    #[test]
    fn the_realm_datagram_header_fits_its_budget_at_every_maximum() {
        // THE HEADER BUDGET IS A MEASUREMENT: every header field at its widest postcard encoding —
        // maximal varints, a sky anchor whose cells sit at the far corner of the lattice — with no
        // rows, must encode within the constant the partitioner subtracts. Pinned both ways: the
        // budget holds, and the pre-anchor budget (40) no longer does, so the number is load-bearing
        // rather than generous.
        let widest = RealmSnapshotDatagram {
            sub: SubId(u32::MAX),
            frame_id: u64::MAX,
            source_tick: TickId(u64::MAX),
            universe_tick: UniverseTick(u64::MAX),
            origin_epoch: u64::MAX,
            sky_anchor: Some(StampedPose {
                frame: FrameRef::GalaxySpace {
                    galaxy_seed: u64::MAX,
                },
                pos: vd_core::pose::LatticePos::at(
                    vd_core::glam::I64Vec3::splat(i64::MIN + 1),
                    DVec3::splat(-1.999_999),
                ),
                vel: DVec3::splat(-1.0e300),
                orient: vd_core::glam::DQuat::from_xyzw(-0.5, -0.5, -0.5, -0.5),
                universe_tick: UniverseTick(u64::MAX),
            }),
            realms: Vec::new(),
        };
        let bytes = postcard::to_allocvec(&widest).expect("encode");
        let width = bytes.len();
        assert!(
            width <= SNAPSHOT_HEADER_BUDGET,
            "the widest header is {width} bytes against a budget of {SNAPSHOT_HEADER_BUDGET}"
        );
        assert!(
            width > 40,
            "the pre-anchor budget of 40 would not hold it ({width} bytes) — the constant moved for a reason"
        );
    }

    #[test]
    fn the_composed_level_roundtrips_with_its_origin_marker_and_empty_is_render_neutral() {
        // The proto_minor-18 flag day (window_lane.md §2.4, owner item 9: reshape IN PLACE — no
        // shims, no dual-decode; the floor moved so no pre-flag-day peer is ever served): the
        // level carries the origin marker + epoch ON itself and complete drawable rows.
        let reg = ServerControlMsg::RealmRegistry {
            origin: RealmId::System(7),
            origin_epoch: 3,
            rows: vec![scene_row()],
        };
        let bytes = postcard::to_allocvec(&reg).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&bytes).expect("decode"),
            reg
        );
        // An EMPTY level round-trips (the byte-cheap-when-empty precedent — a session whose
        // windows have not confirmed yet gets a well-formed empty scene, never a decode fault).
        let empty = ServerControlMsg::RealmRegistry {
            origin: RealmId::System(7),
            origin_epoch: 1,
            rows: Vec::new(),
        };
        let empty_bytes = postcard::to_allocvec(&empty).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&empty_bytes).expect("decode"),
            empty
        );
        // The row's bag is the REAL look codec: TAG_LOOK decodes back to the outline (presence
        // IS the body/marker gate — the client never branches on a realm kind). Read off the
        // fixture directly (HR5: destructuring the value constructed above would carry an
        // unreachable refusal arm).
        assert_eq!(
            vd_core::look::look_of(&scene_row().bag),
            Ok(Boundary::Shell { r: 10.0 })
        );
    }

    #[test]
    fn the_composed_delta_roundtrips_at_its_epoch_and_empty_is_neutral() {
        // The reliable incremental half of the composed lane (same flag day, same citation): a
        // delta names its origin + epoch so the client can refuse one from a scene it no longer
        // (or does not yet) hold.
        let delta = ServerControlMsg::RealmSceneDelta {
            origin: RealmId::System(7),
            origin_epoch: 3,
            added: vec![scene_row()],
            removed: vec![RealmId::Planet(8)],
        };
        let bytes = postcard::to_allocvec(&delta).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&bytes).expect("decode"),
            delta
        );
        // The EMPTY delta round-trips (the codec is total — though the server never SENDS one).
        let empty = ServerControlMsg::RealmSceneDelta {
            origin: RealmId::System(7),
            origin_epoch: 3,
            added: Vec::new(),
            removed: Vec::new(),
        };
        let empty_bytes = postcard::to_allocvec(&empty).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ServerControlMsg>(&empty_bytes).expect("decode"),
            empty
        );
    }

    #[test]
    fn a_realm_shape_is_pure_self_description_with_no_position_field() {
        // The flag-day cure is STRUCTURAL: the type has no field that could state a position in
        // anyone's frame (window_lane.md §2.4; owner item 9). A shape round-trips as identity +
        // geometry + parent link and nothing else.
        let shape = RealmShape {
            realm: RealmId::Planet(7),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            shape: Boundary::Shell { r: 10.0 },
            parent: Some(RealmId::System(7)),
        };
        let bytes = postcard::to_allocvec(&shape).expect("encode");
        assert_eq!(
            postcard::from_bytes::<RealmShape>(&bytes).expect("decode"),
            shape
        );
    }

    #[test]
    fn client_control_roundtrip() {
        let msgs = vec![
            ClientControlMsg::CutEmitted {
                transfer: TransferId(1),
                marker_seq: 12,
            },
            ClientControlMsg::Pong { nonce: 4 },
            ClientControlMsg::Bye,
        ];
        for msg in msgs {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            let back: ClientControlMsg = postcard::from_bytes(&bytes).expect("decode");
            assert_eq!(back, msg);
        }
    }

    fn a_cell() -> vd_core::grid::CellAddr {
        vd_core::grid::CellAddr {
            body: RealmId::Planet(7),
            face: vd_core::grid::Face::PosY,
            rung: vd_core::grid::Rung::new(0).expect("rung 0"),
            i: 12,
            j: -3,
            k: 4_000,
        }
    }

    fn a_chunk() -> vd_core::grid::ChunkCoord {
        vd_core::grid::ChunkCoord {
            body: RealmId::Planet(7),
            face: vd_core::grid::Face::PosY,
            rung: vd_core::grid::Rung::new(3).expect("rung 3"),
            x: 1,
            y: -1,
            z: 64,
        }
    }

    /// THE VOXEL WIRE PLANT (slice 4, minor 31): every planted client-facing variant roundtrips, sits
    /// at its declared index (postcard writes the DECLARED index, so a reorder re-labels every later
    /// arm), and every variant before it decodes unchanged.
    #[test]
    fn the_voxel_plant_is_additive_minor_31_and_pins_its_indices() {
        // The self-look budget core states must be the datagram budget wire states (core cannot
        // name wire, wire can check core).
        assert_eq!(
            vd_core::look::SELF_LOOK_BUDGET_BYTES,
            CONSERVATIVE_DATAGRAM_BUDGET
        );
        let place = WorldAction::BlockEdit(BlockEdit {
            at: a_cell(),
            kind: 41,
            variant: 0,
            scale: 1,
            orientation: 17,
            site: [1, 0, 1],
        });
        // The removal IS placing Empty (kind 0): one verb, one path.
        let brk = WorldAction::BlockEdit(BlockEdit {
            at: a_cell(),
            kind: 0,
            variant: 0,
            scale: 0,
            orientation: 0,
            site: [0, 0, 0],
        });
        let client: Vec<(ClientControlMsg, u8)> = vec![
            (ClientControlMsg::Bye, 5),
            (
                ClientControlMsg::WorldAction {
                    seq: 9,
                    action: place,
                },
                6,
            ),
            (
                ClientControlMsg::WorldAction {
                    seq: 10,
                    action: brk,
                },
                6,
            ),
            (
                ClientControlMsg::WorldAction {
                    seq: 11,
                    action: WorldAction::Fire,
                },
                6,
            ),
            (
                ClientControlMsg::HelloWorld {
                    declared: 0xcbf2_9ce4_8422_2325,
                    measured: 0x84_22_23_25,
                },
                7,
            ),
            (
                ClientControlMsg::ArtifactHeld {
                    realm: RealmId::Planet(7),
                    digest: [1, 2],
                },
                8,
            ),
            (
                ClientControlMsg::FineHeld {
                    realm: RealmId::Planet(7),
                    tiles: vec![(3, 23, 69, 0)],
                },
                9,
            ),
        ];
        for (msg, index) in client {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(bytes[0], index, "{msg:?} sits at its declared index");
            assert_eq!(
                postcard::from_bytes::<ClientControlMsg>(&bytes).expect("decode"),
                msg
            );
        }
        let server: Vec<(ServerControlMsg, u8)> = vec![
            (
                ServerControlMsg::Event(EventMsg::EntityRemoved {
                    entity: eid(),
                    at: UniverseTick(1),
                }),
                14,
            ),
            (
                ServerControlMsg::ActionRefused {
                    seq: 9,
                    reason: ActionRefusal::OutOfReach,
                },
                17,
            ),
            (
                ServerControlMsg::WorldRefused {
                    ours: 1,
                    theirs: 2,
                    half: WorldHalf::Measured,
                },
                18,
            ),
            (
                ServerControlMsg::ArtifactPart {
                    bytes: vec![3, 0, 0],
                },
                19,
            ),
        ];
        for (msg, index) in server {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(bytes[0], index, "{msg:?} sits at its declared index");
            assert_eq!(
                postcard::from_bytes::<ServerControlMsg>(&bytes).expect("decode"),
                msg
            );
        }
        for reason in [
            ActionRefusal::Registry,
            ActionRefusal::OutOfReach,
            ActionRefusal::NotYourRealm,
            ActionRefusal::Occupied,
            ActionRefusal::Reserved,
        ] {
            let bytes = postcard::to_allocvec(&reason).expect("encode");
            assert_eq!(
                postcard::from_bytes::<ActionRefusal>(&bytes).expect("decode"),
                reason
            );
        }
        let bulk: Vec<(BulkMsg, u8)> = vec![
            (
                BulkMsg::Blob {
                    kind: BulkKind::Catalog,
                    bytes: vec![1],
                },
                0,
            ),
            (
                BulkMsg::ChunkRows {
                    realm: RealmId::Planet(7),
                    rows: vec![ChunkRow {
                        key: a_chunk(),
                        at: UniverseTick(5),
                        bag: vd_core::chunk_row::chunk_row_bag(&[1, 2, 3]),
                    }],
                },
                1,
            ),
            (
                BulkMsg::ChunkManifest {
                    realm: RealmId::Planet(7),
                    coarse: a_chunk(),
                    digests: vec![ChunkDigest {
                        chunk: a_chunk(),
                        digest: 77,
                    }],
                },
                2,
            ),
            (
                BulkMsg::ArtifactHead {
                    realm: RealmId::Planet(7),
                    world_tag: 9,
                    version: 1,
                    edge: 1_216,
                    digest: [1, 2],
                    tiles_per_edge: 19,
                    levels: 6,
                    sea_m: -1_250,
                    coast_parts: 34,
                    low_m: -9_870,
                    high_m: 12_420,
                    wind_parts: 3,
                    records: true,
                },
                3,
            ),
            (
                BulkMsg::ArtifactPyramid {
                    realm: RealmId::Planet(7),
                    level: 1,
                    part: 0,
                    parts: 3,
                    z_m: vec![-5, 7],
                    water_m: vec![i16::MIN, 3],
                },
                4,
            ),
            (
                BulkMsg::ArtifactTile {
                    realm: RealmId::Planet(7),
                    face: 2,
                    tx: 1,
                    ty: 18,
                    rows: vec![9; 9],
                },
                5,
            ),
            (
                BulkMsg::ArtifactCoast {
                    realm: RealmId::Planet(7),
                    part: 1,
                    parts: 34,
                    bits: vec![0b1010_1010, 0x0F],
                },
                6,
            ),
            (
                BulkMsg::FineTilePart {
                    realm: RealmId::Planet(7),
                    level: 1,
                    face: 3,
                    tx: 23,
                    ty: 69,
                    part: 2,
                    parts: 13,
                    bytes: vec![1, 2, 3],
                },
                7,
            ),
            (
                BulkMsg::ArtifactWind {
                    realm: RealmId::Planet(7),
                    part: 1,
                    parts: 3,
                    bytes: vec![4, 5],
                },
                8,
            ),
            (
                BulkMsg::ArtifactLakes {
                    realm: RealmId::Planet(7),
                    part: 0,
                    parts: 10,
                    bytes: vec![6],
                },
                9,
            ),
            (
                BulkMsg::WeatherStatement(WeatherStatement {
                    realm: RealmId::Planet(7),
                    generation: 3,
                    step: 179_278_000,
                    at: UniverseTick(5),
                    systems: vec![WeatherSystem {
                        id: 1,
                        centre: [0, 0, 32_767],
                        radius: 300,
                        dp: -500,
                        drift: [40, -2],
                        strength: 128,
                        kind: 0,
                    }],
                }),
                10,
            ),
            (
                BulkMsg::ArtifactRecordPart {
                    realm: RealmId::Planet(7),
                    face: 3,
                    tx: 12,
                    ty: 2,
                    part: 1,
                    parts: 4,
                    bytes: vec![7, 8],
                },
                11,
            ),
            (
                BulkMsg::PlantsPart {
                    realm: RealmId::Planet(7),
                    face: 3,
                    tx: 12,
                    ty: 2,
                    piece: 0xF0,
                    part: 0,
                    parts: 9,
                    bytes: vec![0x50, 2],
                },
                12,
            ),
        ];
        for (msg, index) in bulk {
            // Each of them names its realm; the blob, the first one, names none.
            let realm = (index > 0).then_some(RealmId::Planet(7));
            assert_eq!(msg.realm(), realm, "{msg:?}");
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(bytes[0], index, "{msg:?} sits at its declared index");
            assert_eq!(
                postcard::from_bytes::<BulkMsg>(&bytes).expect("decode"),
                msg
            );
        }
    }

    #[test]
    fn a_weather_system_is_written_on_its_bodys_grids_and_a_value_outside_them_is_refused() {
        let charter = vd_core::look::BodyCharter {
            gravity_mm_s2: 9_810,
            bulk_density_kgm3: 5_514,
            escape_velocity_mps: 11_190,
            insolation_q12: 3_065,
            t_eq_mk: 236_795,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_228,
            mu_q8: Some(7_168),
            scale_height_m: Some(8_500),
            p_surf_pa: Some(101_325),
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: None,
            obliquity_cos_q1024: None,
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 0,
            year_s: 31_557_600,
            flags: vd_core::look::CHARTER_FLAG_HAS_AIR,
            gm_m3_s2: 398_600_441_800_000,
        };
        let units = WeatherUnits::of(&charter).expect("air");
        assert!((units.wave_speed_ms - (9.81f64 * 8_500.0).sqrt()).abs() < 1.0e-9);
        // The radius off the escape velocity and the gravity: Earth's within a part in a thousand.
        assert!(
            (units.radius_m / 6.371e6 - 1.0).abs() < 2.0e-3,
            "{}",
            units.radius_m
        );
        let dir = [0.6, 0.0, 0.8];
        let low = WeatherSystem::written(
            &units,
            0x1_0000_0007,
            true,
            dir,
            9.0e5,
            -1_800.0,
            [12.0, -1.5],
            0.5,
        )
        .expect("in its fields");
        assert_eq!((low.id, low.kind, low.is_low()), (7, 0, true));
        for (a, b) in low.dir().iter().zip(dir) {
            assert!((a - b).abs() < 1.0e-4);
        }
        // Each field read back within half its step.
        assert!(
            (low.radius_m(&units) - 9.0e5).abs() < 0.5 * std::f64::consts::PI * 6.371e6 / 65_535.0
        );
        assert!((low.dp_pa(&units) + 1_800.0).abs() < 0.5 * 101_325.0 / 32_767.0);
        let drift = low.drift_ms(&units);
        assert!((drift[0] - 12.0).abs() < 0.01 && (drift[1] + 1.5).abs() < 0.01);
        assert!((low.strength() - 0.5).abs() < 0.5 / 255.0);
        let high = WeatherSystem::written(&units, 8, false, dir, 9.0e5, 900.0, [0.0, 0.0], 1.0)
            .expect("a high");
        assert!(!high.is_low());
        // Outside its field: refused, never clipped.
        let refused = |r: f64, dp: f64, drift: f64, strength: f64| {
            WeatherSystem::written(&units, 1, true, dir, r, dp, [drift, 0.0], strength)
        };
        assert_eq!(refused(-1.0e6, 0.0, 0.0, 0.0), None);
        assert_eq!(refused(1.0e9, 0.0, 0.0, 0.0), None);
        assert_eq!(refused(1.0, -2.0e5, 0.0, 0.0), None);
        assert_eq!(refused(1.0, 0.0, 1.0e3, 0.0), None);
        assert_eq!(refused(1.0, 0.0, 0.0, 1.5), None);
        assert_eq!(refused(1.0, f64::NAN, 0.0, 0.0), None);
        assert_eq!(
            WeatherSystem::written(&units, 1, true, [2.0, 0.0, 0.0], 1.0, 0.0, [0.0, 0.0], 0.0),
            None
        );
        // A zero centre reads back as zero (no direction to scale).
        let zero = WeatherSystem {
            centre: [0, 0, 0],
            ..low
        };
        assert_eq!(zero.dir(), [0.0, 0.0, 0.0]);
        // An airless charter has no weather units.
        let airless = vd_core::look::BodyCharter {
            p_surf_pa: None,
            ..charter
        };
        assert_eq!(WeatherUnits::of(&airless), None);
        let no_column = vd_core::look::BodyCharter {
            scale_height_m: None,
            ..charter
        };
        assert_eq!(WeatherUnits::of(&no_column), None);
    }

    #[test]
    fn input_finite_gate_catches_nan_and_inf_in_either_field() {
        let finite = InputDatagram {
            seq: 1,
            is_cut_marker: false,
            client_tick: TickId(1),
            movement: [1.0, -1.0, 0.0],
            look: [0.1, -0.2],
            action_bits: 0,
        };
        assert!(finite.is_finite());
        // NaN in movement trips the gate (the look arm short-circuits — both arms below).
        let mut bad = finite;
        bad.movement[1] = f32::NAN;
        assert!(!bad.is_finite());
        // Inf in look trips the gate with movement finite (covers the second arm).
        let mut bad = finite;
        bad.look[0] = f32::INFINITY;
        assert!(!bad.is_finite());
        // -Inf likewise.
        let mut bad = finite;
        bad.look[1] = f32::NEG_INFINITY;
        assert!(!bad.is_finite());
    }

    #[test]
    fn input_and_snapshot_datagrams_roundtrip() {
        let input = InputDatagram {
            seq: 42,
            is_cut_marker: true,
            client_tick: TickId(7),
            movement: [1.0, 0.0, -1.0],
            look: [0.1, -0.2],
            action_bits: 0b101,
        };
        let bytes = postcard::to_allocvec(&input).expect("encode");
        assert_eq!(
            postcard::from_bytes::<InputDatagram>(&bytes).expect("decode"),
            input
        );

        let snap = SnapshotDatagram {
            sub: SubId(1),
            frame_id: 100,
            source_tick: TickId(50),
            universe_tick: UniverseTick(2000),
            entities: vec![EntitySnap {
                entity: eid(),
                pose: StampedPose::at_rest(
                    FrameRef::PlanetCentered { planet_seed: 3 },
                    DVec3::new(1.0, 2.0, 3.0),
                    UniverseTick(2000),
                ),
            }],
        };
        let bytes = postcard::to_allocvec(&snap).expect("encode");
        assert_eq!(
            postcard::from_bytes::<SnapshotDatagram>(&bytes).expect("decode"),
            snap
        );
    }

    #[test]
    fn realm_snapshot_datagram_roundtrips_and_is_empty_at_static_scale() {
        // FA-2a: the RealmId-keyed observer carrier round-trips a moving-realm placement
        // (two DISTINCT RealmId arms + poses in their own frames), and the STATIC-scale case
        // (no moving/renderable child) carries an EMPTY realm list — the byte-identity plant.
        let populated = RealmSnapshotDatagram {
            sub: SubId(4),
            frame_id: 77,
            source_tick: TickId(9),
            universe_tick: UniverseTick(3000),
            origin_epoch: 2,
            sky_anchor: None,
            realms: vec![
                RealmSnap {
                    realm: RealmId::Planet(7),
                    frame: FrameRef::PlanetCentered { planet_seed: 7 },
                    pose: StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::new(1.496e11, 0.0, 0.0),
                        UniverseTick(3000),
                    ),
                },
                RealmSnap {
                    realm: RealmId::Station(3),
                    frame: FrameRef::StationLocal { station_seed: 3 },
                    pose: StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        DVec3::new(0.0, 2.0e8, 0.0),
                        UniverseTick(3000),
                    ),
                },
            ],
        };
        let bytes = postcard::to_allocvec(&populated).expect("encode");
        let back = postcard::from_bytes::<RealmSnapshotDatagram>(&bytes).expect("decode");
        assert_eq!(back, populated);

        // proto_minor 8: the row is a self-describing edge, so the HEAD survives the wire on its own
        // and — on a real parent/child pair — DIFFERS from the tail. This is the assertion that catches
        // somebody "helpfully" restoring a same-frame label: a row whose head equals its tail is a realm
        // claiming to be its own parent, and a receiver reading it would compose the placement twice.
        assert_eq!(
            back.realms[0].frame,
            FrameRef::PlanetCentered { planet_seed: 7 },
            "the HEAD is the CHILD's own frame — not derivable from `realm` (FrameRef::realm is lossy)"
        );
        assert_eq!(
            back.realms[0].pose.frame,
            FrameRef::SystemSpace { system_seed: 7 },
            "the TAIL is the authoring PARENT's own frame"
        );
        assert_ne!(
            back.realms[0].frame, back.realms[0].pose.frame,
            "head and tail differ on every real row: a planet is not its own star system"
        );
        assert_ne!(back.realms[1].frame, back.realms[1].pose.frame);

        // The zero-signal / static-scale case: an empty realm list still round-trips (and is
        // what a walk-scale shard would build — FA-2c never SENDS it, so zero bytes on the wire).
        let empty = RealmSnapshotDatagram {
            sub: SubId(4),
            frame_id: 78,
            source_tick: TickId(10),
            universe_tick: UniverseTick(3001),
            origin_epoch: 2,
            sky_anchor: None,
            realms: Vec::new(),
        };
        let bytes = postcard::to_allocvec(&empty).expect("encode");
        assert_eq!(
            postcard::from_bytes::<RealmSnapshotDatagram>(&bytes).expect("decode"),
            empty
        );
    }

    #[test]
    fn bulk_and_event_roundtrip() {
        let bulk = BulkMsg::Blob {
            kind: BulkKind::ChunkSnapshot,
            bytes: vec![1, 2, 3],
        };
        let bytes = postcard::to_allocvec(&bulk).expect("encode");
        assert_eq!(
            postcard::from_bytes::<BulkMsg>(&bytes).expect("decode"),
            bulk
        );

        let ev = EventMsg::EntityRemoved {
            entity: eid(),
            at: UniverseTick(77),
        };
        let bytes = postcard::to_allocvec(&ev).expect("encode");
        assert_eq!(
            postcard::from_bytes::<EventMsg>(&bytes).expect("decode"),
            ev
        );
    }

    #[test]
    fn sub_ids_are_ordered_and_never_conflated_with_entities() {
        assert!(SubId(1) < SubId(2));
        // Type-level separation: this is a compile-time property; the test documents it.
        let _sub: SubId = SubId(1);
        let _entity: EntityId = eid();
    }

    fn snap(n: u32) -> EntitySnap {
        EntitySnap {
            entity: EntityId::pack(EntityKind::Player, 1, u64::from(n), n),
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 1 },
                DVec3::new(f64::from(n), 0.0, 0.0),
                UniverseTick(10),
            ),
        }
    }

    #[test]
    fn partition_keeps_every_chunk_under_budget_and_loses_nothing() {
        let entities: Vec<EntitySnap> = (0..50).map(snap).collect();
        // A budget that fits only a handful of entities forces several chunks.
        let budget = 300;
        let chunks = partition_entities(&entities, budget);
        assert!(chunks.len() > 1, "a 50-entity world must partition");
        // Every chunk encodes (as a real SnapshotDatagram) within the budget...
        let mut seen = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            assert!(!chunk.is_empty(), "no empty chunk");
            let datagram = SnapshotDatagram {
                sub: SubId(0),
                frame_id: i as u64,
                source_tick: TickId(1),
                universe_tick: UniverseTick(10),
                entities: chunk.clone(),
            };
            let encoded = postcard::to_allocvec(&datagram).expect("encode").len();
            assert!(
                encoded <= budget,
                "chunk {i} encodes to {encoded} > budget {budget}"
            );
            seen.extend(chunk.iter().map(|s| s.entity));
        }
        // ...and the union of chunks is exactly the input (no loss, no duplication).
        let original: Vec<EntityId> = entities.iter().map(|s| s.entity).collect();
        assert_eq!(seen, original);
    }

    #[test]
    fn the_conservative_budget_leaves_room_for_a_header() {
        // A single entity always fits the conservative budget (the partitioner never
        // produces a chunk the transport must drop in normal operation).
        let one = partition_entities(&[snap(0)], CONSERVATIVE_DATAGRAM_BUDGET);
        assert_eq!(one.len(), 1);
        let encoded = postcard::to_allocvec(&SnapshotDatagram {
            sub: SubId(0),
            frame_id: 0,
            source_tick: TickId(0),
            universe_tick: UniverseTick(0),
            entities: one[0].clone(),
        })
        .expect("encode")
        .len();
        assert!(encoded < CONSERVATIVE_DATAGRAM_BUDGET);
    }

    #[test]
    fn partition_edge_cases() {
        // Empty input -> no chunks.
        assert_eq!(partition_entities(&[], 1000), Vec::<Vec<EntitySnap>>::new());
        // A roomy budget keeps everything in one chunk.
        let entities: Vec<EntitySnap> = (0..5).map(snap).collect();
        assert_eq!(partition_entities(&entities, 100_000).len(), 1);
        // A degenerate budget still ships one entity per chunk (the transport's
        // counted-drop guard catches a truly-impossible single oversize entity).
        let chunks = partition_entities(&entities, 1);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.len() == 1));
    }

    fn realm_snap(n: u32) -> RealmSnap {
        RealmSnap {
            realm: RealmId::Planet(u64::from(n)),
            frame: FrameRef::PlanetCentered {
                planet_seed: u64::from(n),
            },
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(f64::from(n) * 1.0e9, 0.0, 0.0),
                UniverseTick(10),
            ),
        }
    }

    /// ★ THE CATALOGUE CHUNKS, AND IT IS DRIVEN AT THE WORLD WE HAVE (S11).
    ///
    /// The catalogue is the only message whose size grows with the world — 7.0 MB at the target census,
    /// which no carrier takes in one piece. Unchunked it does not arrive slowly; it does not arrive, and
    /// an empty sky with nothing in any log is the exact failure S11 exists to prevent.
    ///
    /// **THE BUDGET IS AN ARGUMENT**, so the split is exercised on THE world's three stars rather than
    /// waiting for the census. That is a function's input, never a second world (SL5). What genuinely
    /// waits is whether 7.0 MB specifically behaves — a different claim from whether chunking works.
    #[test]
    fn the_star_catalogue_chunks_under_budget_and_loses_no_star() {
        let star = |n: u64| vd_core::look::StarRow {
            realm: RealmId::System(n),
            cell: vd_core::glam::I64Vec3::new(1_313_684_865_644_610_304 + n as i64, 7, -3),
            class_code: 6,
            luma_lsun: 0.25,
        };
        // EMPTY IN, EMPTY OUT: a galaxy with no stars sends no parts at all, never one empty part.
        assert_eq!(
            partition_stars(&[], 1000),
            Vec::<Vec<vd_core::look::StarRow>>::new()
        );

        let stars: Vec<vd_core::look::StarRow> = (0u64..40).map(star).collect();
        let budget = 300;
        let chunks = partition_stars(&stars, budget);
        assert!(
            chunks.len() > 1,
            "a 40-star galaxy must split at this budget"
        );

        // EVERY PART FITS, and NO STAR IS LOST OR DUPLICATED — the two ways a chunker fails silently.
        let mut seen: Vec<vd_core::look::StarRow> = Vec::new();
        for chunk in &chunks {
            assert!(!chunk.is_empty(), "no empty part");
            let encoded = postcard::to_allocvec(chunk).expect("encode").len();
            assert!(
                encoded <= budget,
                "part of {encoded} B over a {budget} B budget"
            );
            seen.extend(chunk.iter().copied());
        }
        assert_eq!(seen, stars, "the parts reassemble to exactly the galaxy");

        // A ROOMY BUDGET KEEPS ONE PART — so the split above is the budget's doing, not the chunker
        // always splitting.
        assert_eq!(partition_stars(&stars, 100_000).len(), 1);

        // ★ ONE STAR STILL SHIPS EVEN IF IT ALONE EXCEEDS THE BUDGET. The alternative is a star that can
        // never be sent — a hole in the sky that no retry ever fills.
        let one = partition_stars(&stars[..1], 1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].len(), 1);
    }

    #[test]
    fn partition_realms_chunks_under_budget_and_is_empty_for_no_realms() {
        // FA-2c: the realm partitioner shares the entity partitioner's MTU discipline (DRY —
        // `partition_rows`/`chunk_boundaries`). Empty in ⇒ empty out (a walk-scale shard authors no moving
        // realm ⇒ no datagram); a tight budget forces >1 chunk, each a real RealmSnapshotDatagram within
        // budget, losing no realm; a roomy budget keeps one chunk.
        assert_eq!(partition_realms(&[], 1000), Vec::<Vec<RealmSnap>>::new());
        let realms: Vec<RealmSnap> = (0u32..40).map(realm_snap).collect();
        let budget = 300;
        let chunks = partition_realms(&realms, budget);
        assert!(chunks.len() > 1, "a 40-realm system must partition");
        let mut seen = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            assert!(!chunk.is_empty(), "no empty chunk");
            let datagram = RealmSnapshotDatagram {
                sub: SubId(0),
                frame_id: i as u64,
                source_tick: TickId(1),
                universe_tick: UniverseTick(10),
                origin_epoch: 0,
                sky_anchor: None,
                realms: chunk.clone(),
            };
            let encoded = postcard::to_allocvec(&datagram).expect("encode").len();
            assert!(
                encoded <= budget,
                "chunk {i} encodes to {encoded} > budget {budget}"
            );
            seen.extend(chunk.iter().map(|s| s.realm));
        }
        assert_eq!(seen, realms.iter().map(|s| s.realm).collect::<Vec<_>>());
        assert_eq!(partition_realms(&realms, 100_000).len(), 1);
    }

    /// ★ THE CUT OF THE ENCODED ROWS IS THE CUT OF THE ROWS (the physics track's F8-15c): each datagram, made of a
    /// session's head and a shared tail, is byte for byte the encoded [`RealmSnapshotDatagram`] of the same chunk.
    #[test]
    fn a_head_and_a_shared_tail_are_the_encoded_datagram() {
        let at = UniverseTick(1_234_567);
        let anchor = vd_core::pose::StampedPose::at_rest(
            vd_core::pose::FrameRef::GalaxySpace { galaxy_seed: 9 },
            DVec3::new(1.0e9, -2.0, 0.5),
            at,
        );
        let realms: Vec<RealmSnap> = (0u32..200).map(realm_snap).collect();
        for (count, budget, sky_anchor) in [
            (0, 1_200, None),
            (0, 1_200, Some(anchor)),
            (1, 1_200, None),
            (1, 1, Some(anchor)),
            (40, 300, None),
            (200, CONSERVATIVE_DATAGRAM_BUDGET, Some(anchor)),
        ] {
            let rows = &realms[..count];
            let head = RealmDatagramHead {
                sub: SubId(0),
                frame_id: 300,
                source_tick: TickId(70_000),
                universe_tick: at,
                origin_epoch: 3,
            };
            let mut chunks = partition_realms(rows, budget);
            if rows.is_empty() {
                chunks.push(Vec::new());
            }
            let whole: Vec<Vec<u8>> = chunks
                .into_iter()
                .map(|realms| {
                    let datagram = RealmSnapshotDatagram {
                        sub: head.sub,
                        frame_id: head.frame_id,
                        source_tick: head.source_tick,
                        universe_tick: head.universe_tick,
                        origin_epoch: head.origin_epoch,
                        sky_anchor,
                        realms,
                    };
                    postcard::to_allocvec(&datagram).expect("encodes")
                })
                .collect();
            let tails =
                realm_datagram_tails(sky_anchor.as_ref(), &mut rows.iter().copied(), budget);
            let made: Vec<Vec<u8>> = tails.iter().map(|tail| head.with_tail(tail)).collect();
            assert_eq!(made, whole, "{count} rows under {budget} bytes");
        }
    }

    /// One window frame part with EVERY header field at its widest postcard encoding: maximal
    /// varints, a hop row whose cell sits at the far corner of the lattice.
    fn widest_window_part(rows: Vec<RealmSnap>) -> crate::session_flow::ShardToGateway {
        use vd_core::glam::{DQuat, I64Vec3};
        crate::session_flow::ShardToGateway::WindowFramePart {
            realm_fence: Fence(u64::MAX),
            window: crate::session_flow::WindowId(u64::MAX),
            at: UniverseTick(u64::MAX),
            part: u32::MAX,
            parts: u32::MAX,
            hop: Some(Box::new(crate::session_flow::HopRow {
                child: RealmId::Ship(EntityId(u128::MAX)),
                placement: vd_core::frame::FramePlacement {
                    origin_cell: I64Vec3::splat(i64::MIN),
                    origin: DVec3::splat(-1.999_999),
                    velocity: DVec3::splat(-1.0e300),
                    orientation: DQuat::from_xyzw(-0.5, -0.5, -0.5, -0.5),
                    angular_velocity: DVec3::splat(-1.0e300),
                },
            })),
            rows,
        }
    }

    #[test]
    fn the_window_frame_part_header_fits_its_budget_at_every_maximum() {
        // THE WINDOW FRAME'S HEADER BUDGET IS A MEASUREMENT (minor 35), as the realm datagram's is:
        // every header field at its widest, no rows, within the constant the partitioner subtracts.
        // Pinned both ways: the budget holds, and the realm datagram's budget does not, so the
        // frame's own constant is load-bearing rather than generous.
        let width = postcard::to_allocvec(&widest_window_part(Vec::new()))
            .expect("encode")
            .len();
        assert!(
            width <= WINDOW_FRAME_HEADER_BUDGET,
            "the widest part header is {width} bytes against a budget of {WINDOW_FRAME_HEADER_BUDGET}"
        );
        assert!(
            width > SNAPSHOT_HEADER_BUDGET,
            "the realm datagram's {SNAPSHOT_HEADER_BUDGET} would hold it ({width} bytes) — the frame's own constant has no reason"
        );
    }

    #[test]
    fn partition_window_rows_keeps_every_part_under_budget_at_the_widest_header() {
        // Empty in ⇒ empty out (the shard itself sends one part with no rows); a tight budget forces
        // several parts, each a real window frame part within budget at the widest header, losing no
        // realm and keeping the rows' order; a roomy budget keeps one part.
        assert_eq!(
            partition_window_rows(&[], 1000),
            Vec::<Vec<RealmSnap>>::new()
        );
        let realms: Vec<RealmSnap> = (0u32..40).map(realm_snap).collect();
        let budget = 400;
        let parts = partition_window_rows(&realms, budget);
        assert!(parts.len() > 1, "a 40-realm frame must come out in parts");
        let mut seen = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            assert!(!part.is_empty(), "no empty part");
            let encoded = postcard::to_allocvec(&widest_window_part(part.clone()))
                .expect("encode")
                .len();
            assert!(
                encoded <= budget,
                "part {i} encodes to {encoded} > budget {budget}"
            );
            seen.extend(part.iter().map(|s| s.realm));
        }
        assert_eq!(seen, realms.iter().map(|s| s.realm).collect::<Vec<_>>());
        assert_eq!(partition_window_rows(&realms, 100_000).len(), 1);
    }
}
