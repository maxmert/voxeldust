//! Gateway ↔ shard session-scoped traffic (the THIRD closed taxonomy, landing with
//! its first consumer per the incremental-freeze rule; `docs/design/
//! connection_plane.md` §M0, `identity_persistence.md` §input-carries-fence).
//!
//! Distinct from both client families (the gateway terminates those) and
//! `InterShardFlow` (the gateway is not a shard). Binding rules encoded here:
//!
//! - Routing is ALWAYS by in-frame `SessionId` + `Fence` — never by source address
//!   (R2). The shard drops input whose fence is below its highest-seen for that
//!   session (the stale-gateway drop branch exists from day one).
//! - The gateway NEVER decodes world state: snapshot payloads cross as opaque
//!   postcard bytes of [`crate::channels::SnapshotDatagram`]; the gateway's only
//!   touches are the fence compare (drop stale) and the byte-level `sub_id` re-tag
//!   ([`retag_snapshot_sub`]) — the 20 Hz hot path is a header rewrite, not a decode.
//! - Client input crosses verbatim: the gateway reads ONLY the leading `seq` varint
//!   ([`peek_input_seq`]) for dedup and forwards the original bytes unmodified.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use vd_core::frame::FramePlacement;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, TickId, UniverseTick};

use crate::channels::RealmShape;

use crate::channels::{RealmSnap, SubId};
use crate::seams::directory::DirectoryKey;

/// Gateway → shard session control and input.
///
/// `PartialEq` but NOT `Eq`: `AttachSession` now carries a spawn pose, and a position is made of floats.
/// Nothing compares these for total equality — the tests that compare them want "are these the same
/// bytes on the wire", which is what `PartialEq` (and, where it matters, a postcard round-trip) answers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GatewayToShard {
    /// Attach a logged-in session: the shard spawns (or re-binds) the avatar and
    /// replies [`ShardToGateway::SessionAttached`]. Idempotent per (session, fence):
    /// a duplicate attach at the same fence re-sends the existing attachment.
    AttachSession {
        session: SessionId,
        /// The Session-key fence the gateway holds authority under.
        fence: Fence,
        account: AccountId,
        /// WHERE TO PUT THE AVATAR, already measured from the receiving realm's own centre and stamped
        /// with that realm's frame. `None` ⇒ the shard births it at its own origin, at rest.
        ///
        /// The DESCENT — stepping down the lineage subtracting each realm's placement in turn — is right,
        /// and each subtraction being one realm's own placement is right. WHO RUNS IT is a KNOWN OPEN
        /// BREACH, recorded here rather than defended: today the gateway runs the whole walk over its own
        /// copy of the forest, which is one party holding every parent's placement of every child. Only a
        /// parent may hold where its child sits, so each step belongs in the shard that authored it — the
        /// galaxy shard handing the system shard a point in the system's frame, the system shard handing
        /// the planet shard a point in the planet's frame, and the planet accepting it and computing
        /// nothing. What blocks the move is BOOTSTRAP ORDERING, not disagreement: at the instant the
        /// descent must answer, not one shard of the home lineage is running, because the demand that
        /// spins them up is what the same walk decides. `vd-connection-plane`'s
        /// `nothing_of_the_home_lineage_is_running_at_the_instant_the_login_descent_must_answer` asserts
        /// exactly that, so the blocker is a measurement and not an excuse. It closes when a home is
        /// stored as (lineage, pose in that realm's own frame) — the P7 durable per-realm store — or when
        /// the ambient root becomes permanently resident and the descent demands as it steps. That is an
        /// owner-visible call and is deliberately not made here.
        ///
        /// This is NOT the earlier defect, which was worse and is fixed: the shard held a copy of the same
        /// account→position map, in UNIVERSE-ROOT coordinates, and "converted" it by handing it to the
        /// frame machinery with an identity context — which changed the label and moved no number. A
        /// player stored three metres above a planet was planted three metres from the STAR. The receiving
        /// shard now checks the frame and REFUSES a pose that is not measured in its own, rather than
        /// wearing it, and that terminal behaviour is right and stays whoever ends up running the descent.
        spawn: Option<StampedPose>,
    },
    /// One client input datagram, forwarded VERBATIM (`input_bytes` is the postcard
    /// [`crate::channels::InputDatagram`] exactly as the client sent it).
    SessionInput {
        session: SessionId,
        fence: Fence,
        #[serde(with = "vd_core::as_bytes")]
        input_bytes: Vec<u8>,
    },
    /// Detach (logout/disconnect): the shard despawns the avatar.
    DetachSession { session: SessionId, fence: Fence },
    /// Open a STATE-FREE provisional input-landing slot on a TRANSFER DESTINATION shard so
    /// it can ACCEPT (not drop as `UnknownSession`) the `seq > marker_seq` input the gateway
    /// buffered during the cut and drains here at commit (integration.json #1: "dest applies
    /// gateway-buffered post-marker frames after commit"). The dest mints a provisional dot
    /// (NOT granted, NOT rendered, NO `SessionAttached` reply — the source still owns the
    /// client, R2) and seeds its input dedup watermark to `resume_from_seq` (= `marker_seq`)
    /// so the resume batch is non-vacuously deduped (a `seq <= marker` replay is rejected;
    /// `marker+1..` apply in order). Sent at `CommitAuthority` (`resume_from_seq = marker_seq`)
    /// — the gateway buffers locally during the cut, so the dest needs nothing until the
    /// commit drain. The slot's grant→owned-entity promotion (render, ghost, directory record)
    /// is 1d (D-27); in 1c.5 the slot is `input_active` but never granted.
    ///
    /// 1c.8: `subject` carries the transfer SUBJECT (forwarded VERBATIM from
    /// [`crate::seams::transfer_control::TransferControl::CommitAuthority`]). The dest ADOPTS
    /// the transferred avatar by extracting the `Entity` from it (its provisional dot's entity
    /// becomes the SUBJECT id, not a fresh mint, so the dest's directory adopt-grant lands on
    /// the record the CAS moved). A non-`Entity` subject is a counted no-op (no adopt) — the
    /// extraction NEVER panics. The dest learns `new_fence` from its own directory HeadRead
    /// (pull-through, the single source of truth), so it is NOT carried here.
    ///
    /// ★ F4 (ruling PH50): the gateway sends it also to the shard that a re-home named, when the directory's head of the
    /// player moves the route there. A player who lives on that shard already keeps its one body.
    OpenInputSlot {
        session: SessionId,
        fence: Fence,
        account: AccountId,
        /// The dest treats `seq <= resume_from_seq` as already-applied (at the source).
        resume_from_seq: u64,
        /// The transfer subject the dest adopts (the `Entity` becomes the dot's id).
        subject: DirectoryKey,
    },
    /// THE WINDOW LANE's subscription open (gateway → shard, mesh minor 16; SL6 ask APPROVED —
    /// owner 2026-08-15/16, `docs/design/window_lane.md` §1.1/§2.3/§4.5): "serve the picture for
    /// `scope`" on the window id the gateway minted. Carries NO account and NO pose — an
    /// [`WindowScope::Occupants`]/[`WindowScope::Child`] scope is information-equivalent to the
    /// SL7 occupancy bit that already crosses (SL2 intact). RELIABLE control with DERIVED
    /// keep-alive semantics: the subscriber re-asserts it on a derived cadence, and the shard
    /// drops a window not refreshed within the derived TTL of **one window of time, 2 beats and 1** (owner law 3(a),
    /// `docs/design/owner_decisions_2026-08-15.md` item 3: retention is FOREVER DERIVED — at
    /// least two cadences plus one, never a free literal; the window of time since F8-16b, for a subscriber that hung),
    /// so a dead subscriber can never leak a
    /// fan. Idempotent per `window` (a re-open refreshes the TTL). APPENDED variant (postcard-safe
    /// additive shape — a prior arm's discriminant/framing is unchanged). LIVE since Slice A: the
    /// gateway derives + opens the MINIMAL per-session chain windows (own-realm `Occupants`, and
    /// `Child(c)` on the parent where its own routing state already names it — the FULL chain
    /// derivation is Slice B), and the shard-side registry consumes it (`vd-sim` `OpenWindows`).
    ///
    /// ★ ONE WINDOW FOR EVERYBODY, AND ONE FOR EACH REALM WITH LOOKERS IN IT (the physics track's F8-17b, rule (n); ruling PH83; the step 1
    /// plan's §3.128): a gateway opens one [`WindowScope::Occupants`] on each realm on the way up of one of its players, and beside it one
    /// [`WindowScope::Child`] for each realm there in which its players are. [`WindowScope`] says what each of them carries. No byte of
    /// this message changed.
    WindowOpen {
        window: WindowId,
        scope: WindowScope,
        /// ★ THE RECEIVER STATES WHAT IT HOLDS (S11; SL6 ask APPROVED by the owner 2026-08-27) — the
        /// digest of the STATIC ROSTER this subscriber already has, or `None` for "I hold nothing".
        ///
        /// WHY THIS FIELD EXISTS. The keep-alive is also the re-assert, and it used to CLEAR the
        /// shard's send-on-change memory. It beats twice a second. So the whole static roster
        /// re-shipped twice a second, for ever — and the owner's own ruling of 2026-08-24 said it must
        /// not: *"The keep-alive compares a counter instead of clearing the send-on-change memory —
        /// otherwise the whole catalogue re-ships twice a second, forever, and the optimisation
        /// cancels itself."*
        ///
        /// Today's roster is 189 bytes, so nothing shows. At the S12 census it is 14.2 MB, which is
        /// **28.4 MB/s per window** on the RELIABLE lane. This field is what lets the census rise.
        ///
        /// ★ EACH WINDOW STATES THE LIST THAT IT HOLDS (the physics track's F8-17b, stage S4t): the one for everybody who stands still, and one of lookers
        /// whom they have in range. The number is [`crate::held::ListDigest`]'s, so both ends move it by what changes. `None` until a whole list came. The
        /// realm says a list whole at the open, and again where this number is of no list that it told in the last seconds.
        ///
        /// ★ WHY THE SHARD CANNOT WORK IT OUT ITSELF. It cannot know what a gateway holds. That is the
        /// same lesson the sky lane learned when `SkyStatedTo` was deleted: **the sender is not the
        /// party that knows.** Clearing the memory guesses "nothing"; keeping it guesses "everything".
        /// Both are wrong, and only the holder can say.
        ///
        /// It also closes a hole a bare deletion would open: a gateway that restarts and re-opens the
        /// same window inside the shard's timeout looks exactly like a keep-alive, and would never be
        /// served the roster. A fresh ingest states `None` and is served everything.
        ///
        /// ★ It speaks for a window for everybody ([`WindowScope::Occupants`]). A window of lookers carries no list of still children, and
        /// the shard does not read this field there: a keep-alive of it asks for the lookers' whole list (F8-17b).
        static_held: Option<u64>,
    },
    /// THE WINDOW LANE's subscription close (gateway → shard, mesh minor 16; same SL6 approval as
    /// [`GatewayToShard::WindowOpen`]). RELIABLE control, idempotent (closing an unknown window is
    /// a counted no-op); the derived keep-alive TTL above is the crash backstop — this message is
    /// only the polite fast path. APPENDED variant (postcard-safe additive shape). LIVE since
    /// Slice A (the gateway closes windows that stop being derivable — structurally, zero
    /// sessions ⇒ zero windows; the shard registry consumes it).
    WindowClose { window: WindowId },
    /// ASK FOR THE SKY (S11) — the gateway saying that some client behind it does not hold the
    /// catalogue the shard just named in its liveness beat.
    ///
    /// ★ THIS ARM IS WHAT DELETES THE SENDER'S MEMORY. The shard used to record which sky it had
    /// stated to each gateway, and decide from that record. The record was wrong in both directions
    /// and no retention policy could fix it, because a gateway is not the thing that holds a sky — the
    /// clients behind it are, and there may be any number of them, arriving and leaving independently.
    ///
    /// So the shard now remembers NOTHING about who has what. It answers this request and no more. The
    /// gateway decides who needs the sky, because the gateway is the party that knows.
    ///
    /// CARRIES NO GENERATION, deliberately. A gateway aggregates many clients, which may hold many
    /// different skies or none; "what do you have" has no single answer at this hop. The question this
    /// arm asks is the only one with an answer: *somebody here needs it — send it.*
    ///
    /// RATE-LIMITED BY THE BEAT. The gateway asks at most once per beat, because the beat is what tells
    /// it the current generation in the first place. A lost catalogue is simply re-asked at the next
    /// beat, so the exchange repairs itself and needs no acknowledgement of its own.
    ///
    /// APPENDED variant (postcard-safe additive shape).
    SkyRequest,
    /// ★ A SESSION's RELIABLE WORLD ACTION (the voxel foundation, slice 4; SL6 row R-5, owner YES,
    /// ruling V6): slice 10's gateway WILL forward a client's `ClientControlMsg::WorldAction` to the
    /// session's authority shard with the session's fence, so a stale session is refused, and slice
    /// 10's shard WILL answer a refusal through the gateway (`ServerControlMsg::ActionRefused`) and
    /// success through the diff lane. TODAY nothing sends one, and a shard that receives one counts
    /// it (`session_actions_unrouted`) and drops it. APPENDED (discriminant 7, minor 31).
    SessionAction {
        session: SessionId,
        fence: Fence,
        seq: u64,
        action: crate::channels::WorldAction,
    },
    /// ★ THE ARTIFACT WANT (slice 8c, the far-view ship; SL3): the gateway asks the realm's shard
    /// for the head and the pyramid of the artifact the realm stated under `TAG_ARTIFACT` at this
    /// digest, because a session behind it draws the realm and holds no such artifact. The shard
    /// answers with `ShardToGateway::BulkFor { audience: Realm(realm) }` parts, paced; a want at a
    /// digest the shard does not hold is dropped and counted. APPENDED (discriminant 8, minor 32).
    ///
    /// ★ `view` (the one tile path, owner's word 2026-09-20): `Some` asks for the TILES a viewer
    /// standing at that view needs — the shard applies its own reach rule and answers them on the
    /// same realm audience; `None` asks for the head and the pyramid. The view is a direction and a
    /// distance from the realm's centre, in the realm's own frame: what the gateway composes for the
    /// session already, never a pose entering the realm's simulation. ★ After the views of a tick the
    /// gateway states its own copy of the ground in the same field: [`ArtifactView::nobody`].
    ArtifactWant {
        realm: RealmId,
        digest: [u64; 2],
        view: Option<ArtifactView>,
    },
    /// ★ THE WEATHER WANT (2026-10-27, ruling B147 WA1; SL6 owner-approved): the gateway asks, once a beat, the shard of a
    /// drawn realm whose look states air for its weather statement newer than `held` (the generation and the step the
    /// gateway holds; `None` for none). The shard answers only with what is newer — `BulkMsg::WeatherStatement` on the
    /// realm audience — and keeps no list of subscribers; a want for another realm is dropped and counted. APPENDED
    /// (discriminant 9, minor 44).
    WeatherWant {
        realm: RealmId,
        held: Option<(u32, u64)>,
    },
}

/// ★ A VIEWER'S VIEW OF A REALM, for the tiles it needs: the unit direction from the realm's
/// centre to the eye and the eye's distance from the centre, metres, in the realm's own frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArtifactView {
    pub dir: [f64; 3],
    pub radial_m: f64,
}

/// ★ WHAT A GATEWAY SAYS OF ITS OWN COPY OF A GROUND (F8-15d, ruling PH83; the step 1 plan's §3.122). It rides in
/// [`ArtifactView::nobody`], after the views that the gateway said in a tick.
///
/// WHY. The realm's shard sends each tile to a gateway once, so it must know whether what it sent is still there. The
/// gateway lets a tile go some beats after its last reader, and its copy is a new one where the old one went. Nothing
/// on the shard's side says so: its own clock does not (the words of a cable cut come all at once, and a busy
/// computer's ticks are long), and its own settings do not (the gateway has its own beat). So the gateway says it: when
/// it is, for how long it keeps a ground, and which copy it speaks for. A view that stands between two statements was
/// said between their two ticks, so a word that is lost only makes that time longer, and a tile goes once more. It
/// never lacks.
///
/// **Example.** A pilot flies from the spaceport to the mountains and back while the cable between two computers is cut
/// for a minute. The words of that minute come all at once. Between the two that name the spaceport the gateway's tick
/// moved by a minute, and it keeps a ground for six seconds: the spaceport's tiles go again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyStatement {
    /// The gateway's tick.
    pub at: TickId,
    /// For how many of its ticks the gateway keeps a ground after the last view that reads it; two at least.
    pub kept: u64,
    /// Which copy of the ground the gateway speaks for, under [`CopyStatement::NUMBERS`]. The number of a copy never
    /// comes again, not in a later life of the gateway either.
    pub copy: u64,
}

impl CopyStatement {
    /// How many copies' numbers there are: a number under it stands in an `f64` whole.
    pub const NUMBERS: u64 = 1 << 52;
}

impl ArtifactView {
    /// ★ NOBODY'S VIEW: the word with which a gateway states its own copy of the ground ([`CopyStatement`]). Its first
    /// number is for how long the gateway keeps a ground, two at least; a viewer's direction has the length one, so no
    /// number of it comes near two.
    #[must_use]
    pub fn nobody(stated: CopyStatement) -> ArtifactView {
        ArtifactView {
            dir: [stated.kept as f64, stated.copy as f64, 0.0],
            radial_m: stated.at.0 as f64,
        }
    }

    /// What nobody's view states; `None` for a viewer's own.
    #[must_use]
    pub fn statement(&self) -> Option<CopyStatement> {
        let [kept, copy, _] = self.dir;
        (kept >= 2.0).then_some(CopyStatement {
            at: TickId(self.radial_m as u64),
            kept: kept as u64,
            copy: copy as u64,
        })
    }
}

/// Shard → gateway session replies and world frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ShardToGateway {
    /// The avatar exists; `entity` was minted by THIS shard (`EntityId::pack` —
    /// never time-derived) and `realm_fence` is the realm-authority fence the
    /// shard stamps on every frame (the gateway's accepted fence).
    SessionAttached {
        session: SessionId,
        entity: EntityId,
        frame: FrameRef,
        realm_fence: Fence,
    },
    /// One world frame: `snapshot_bytes` is an opaque postcard
    /// [`crate::channels::SnapshotDatagram`]. The gateway compares `realm_fence`
    /// against its accepted fence (drops stale — fence rule 5), re-tags the sub id
    /// at byte level, and forwards. It never decodes the payload.
    Frame {
        realm_fence: Fence,
        source_tick: TickId,
        #[serde(with = "vd_core::as_bytes")]
        snapshot_bytes: Vec<u8>,
    },
    /// The avatar is gone (detach completed).
    SessionDetached { session: SessionId },
    /// A transfer-DESTINATION shard has ADOPTED the crossing entity and is ready to be
    /// READ by this session (Track R / 1d.2b). The gateway opens a SECOND per-session sub on
    /// the dest at `realm_fence` and re-points the avatar's render authority to it
    /// (`AuthorityChanged{entity, dest_sub}`) — the read-plane analog of the write-plane
    /// `CommitAuthority`. APPENDED variant (the only postcard-safe additive shape — postcard
    /// is non-self-describing): a prior arm's discriminant/framing is unchanged. Emitted by the
    /// dest at its grant-flip→`Adopted` (where `realm_fence`/`frame` are first legitimately
    /// owned), NOT a new `InterShardFlow` arm (HR1 — it rides this already-reviewed seam).
    /// `realm_fence` is the DEST realm fence (NOT the per-entity CAS `new_fence`).
    ///
    /// ★ Said at the saga's promote (1d.5b.3b, later than the flip named above), and since F4 (ruling PH50) also at the
    /// landing of a re-home whose body has a client and at an input slot that meets a player who lives there already. The
    /// gateway believes it only from the shard that its route names.
    SubscriptionReady {
        session: SessionId,
        entity: EntityId,
        frame: FrameRef,
        realm_fence: Fence,
    },
    /// ★TOMBSTONE (window lane Slice C2, minor 19; owner-approved 2026-08-16 —
    /// docs/design/window_lane.md §5 RULINGS) — THE OLD REALM DATAGRAM is DELETED. It carried an
    /// opaque [`crate::channels::RealmSnapshotDatagram`] of a shard's authored child placements,
    /// which the gateway fanned to that shard's subscribers untouched. Since the minor-18 flag day
    /// the client's ONE scene author has been the gateway's composed feed, so this lane's last
    /// consumer was the Slice-B parity comparator; with the comparator's subject (the inter-realm
    /// cascade) deleted, the measurement is discharged and the lane is deleted with it — never
    /// disabled (§4.5 Topic 5). Its successor is [`ShardToGateway::WindowFrame`] on an
    /// [`WindowScope::Occupants`] window, which `window_lane.md` §2.9 step 3 names as subsuming
    /// this emit: TYPED rows, one universe stamp, attested per sender. The variant REMAINS because
    /// postcard discriminants are positional and may never be renumbered; discriminant 4 is
    /// reserved forever; nothing produces it, and a received frame is counted, never served.
    /// Do not revive.
    RealmFrame {
        realm_fence: Fence,
        source_tick: TickId,
        #[serde(with = "vd_core::as_bytes")]
        realm_snapshot_bytes: Vec<u8>,
    },
    /// ★TOMBSTONE (window lane Slice C2, minor 19; owner-approved 2026-08-16 —
    /// docs/design/window_lane.md §5 RULINGS) — THE PER-OBSERVER SHAPE PUSH is DELETED. It shipped
    /// the OUTLINES entering and leaving one observer's band, which made a parent the author of its
    /// children's LOOK (SL3's violation, D-LANE-4). `window_lane.md` §2.9 shrinks this emit to the
    /// ids-only membership verdict: [`ShardToGateway::WindowMembership`] states WHICH children the
    /// parent's SL7 fold admits, and each realm states its OWN look on
    /// [`ShardToGateway::WindowBody`]. The variant REMAINS because postcard discriminants are
    /// positional and may never be renumbered; its discriminant is reserved forever; nothing
    /// produces it, and a received frame is counted, never served. Do not revive.
    RealmSceneDelta {
        observer: AccountId,
        added: Vec<RealmShape>,
        removed: Vec<RealmId>,
    },
    /// THE REMOVE MESSAGE's mesh leg (proto_minor 14, D-4(a)): this shard PERMANENTLY stopped
    /// emitting `entity` (a leaver's retained ghost tore down at band-exit; a detach completed at
    /// the directory), so every client still subscribed here must evict its track — the reliable
    /// signal a pure-renderer client needs because absence from a datagram is deliberately never an
    /// eviction. The gateway fans it to the shard's subscribers as
    /// [`crate::channels::ServerControlMsg::Event`] (typed, decoded, per-session minor-gated), each
    /// checked against ITS per-shard accepted fence (rule 5 — a demoted old owner's stale removal
    /// is dropped and counted, like a stale frame). `at` is the shard's universe tick at removal —
    /// carried through to the client's resurrect guard. APPENDED variant (postcard-safe additive
    /// shape — a prior arm's discriminant/framing is unchanged).
    EntityRemoved {
        realm_fence: Fence,
        entity: EntityId,
        at: vd_core::UniverseTick,
    },
    /// THE WINDOW LANE's per-tick unit of one window level (shard → gateway, mesh minor 16;
    /// SL6 ask APPROVED — owner 2026-08-15/16, `docs/design/window_lane.md` §1.1/§2.2/§4.5): the
    /// stating realm's FULL direct-child placement roster (dormant children included — markers are
    /// never membership-filtered) plus, for a [`WindowScope::Child`] window, ONE pre-inverted hop
    /// row. ONE message per tick per open window, everything inside stamped at the one `at` —
    /// intra-level same-tickness is by construction, never by matching. Cadence: the realm-lane
    /// tick (20 Hz), stamped off the follower clock. Classification: **FireAndForget /
    /// Unreliable**, full-state latest-wins per tick (owner law 3(b),
    /// `docs/design/owner_decisions_2026-08-15.md` item 3: only FULL STATE rides a drop lane — a
    /// delta here would be a defect, not a tuning choice); a lost frame self-heals next tick.
    /// Attestation (fail-closed, measured now / refused at cloud mTLS — owner item 11 pattern):
    /// the receiver drops + counts any frame whose sender node is not the `ShardRoster` head for
    /// the stating realm ([`window_sender_is_head`]), and any stale `realm_fence` (zombie guard).
    /// APPENDED variant (postcard-safe additive shape). Since window lane Slice C2 this is the
    /// ONLY per-tick placement statement that leaves a realm at all: the shard emits one frame
    /// per tick per open window (its authored rows, built once), and the gateway ATTESTS
    /// fail-closed (unknown window / forged sender dropped + counted) before INGESTING it into
    /// the composer (`window_rows_ingested`) that serves the client's one scene feed.
    ///
    /// Since minor 35 the shard sends [`ShardToGateway::WindowFramePart`] instead, which names
    /// its part and the tick's part count, and says which window carries the rows and which one the hop.
    /// The gateway still reads this arm, as a whole one-part frame.
    WindowFrame {
        realm_fence: Fence,
        /// The subscription id the receiving side minted at [`GatewayToShard::WindowOpen`].
        window: WindowId,
        /// The ONE universe-tick stamp for everything inside this frame.
        at: UniverseTick,
        /// `Some` on a [`WindowScope::Child`] window (the author's own body expressed in that
        /// child's frame at `at`); `None` on the observer's-own-level [`WindowScope::Occupants`]
        /// window (an occupant already stands in the author's own frame — there is no hop).
        /// Boxed for enum-size hygiene ONLY (a full rigid placement is ~150 B and would balloon
        /// every holder of this enum): a `Box` is serde-transparent, so the WIRE SHAPE is exactly
        /// the design's `Option<HopRow>` — byte-identical either way.
        hop: Option<Box<HopRow>>,
        /// The TYPED authored child rows, in the sender's own frame (no nested
        /// serialize-inside-serialize — the judge fix; same row type as the realm-lane feed).
        rows: Vec<RealmSnap>,
    },
    /// THE WINDOW LANE's look/marker lane (shard → gateway, mesh minor 16; same SL6 approval as
    /// [`ShardToGateway::WindowFrame`]): one body statement about `subject` — the two nested
    /// [`BodyStmt`] kinds are structurally exclusive (a look CANNOT carry a position, a marker
    /// CANNOT carry a look; the third pixel source is unrepresentable in the types). Cadence:
    /// send-on-change + on-open, NEVER per-tick. Classification: **ReDriven, reliable** (rides
    /// the session-reply lane) — mirroring `InterShardFlow::ShardRoster`'s reasoning: a lost look
    /// is an invisible realm at exactly the no-flicker moment, so it is never Unreliable; and its
    /// sender re-drives it from live state, so it needs no durable outbox (not producer-less).
    /// Attestation (fail-closed): sender must be the roster head for its own realm, AND the
    /// subject rule of [`window_body_admissible`] holds — `SelfLook` only about the sender's own
    /// realm (SL3: a realm draws itself), `Marker` only about the sender's DIRECT children (the
    /// owner-ruled photometric datum for a sleeping child, R4; superseded by data presence the
    /// moment the child states its own look). A mis-authored body is dropped + counted, never
    /// patched. APPENDED variant (postcard-safe additive shape). The emitter is LIVE since
    /// Slice A (send-on-change + on-open; the look from the realm's OWN boot extent, the marker
    /// bags from the boot roster's photometrics); the receiving engine is Slice B.
    ///
    /// ★ It goes to a gateway's window for everybody alone (F8-17b): the realm's own look, and the charter of each child that a window of
    /// that gateway names.
    WindowBody {
        realm_fence: Fence,
        window: WindowId,
        /// The realm this statement is ABOUT (the sender itself, or one of its direct children).
        subject: RealmId,
        stmt: BodyStmt,
        /// When the author stated it (send-on-change: NOT a per-tick stamp; the newest wins).
        authored_at: UniverseTick,
    },
    /// THE WINDOW LANE's membership verdict (shard → gateway, mesh minor 16; same SL6 approval):
    /// the parent's OWN SL7 band/hysteresis decision — which of its direct children are inside
    /// the interest band of an occupant it holds (or of an occupied child standing proxy) —
    /// shipped as ids only, so the receiver NEVER re-derives AoI. Scope: membership gates BODIES
    /// and live-child INTERIOR windows only; marker/placement rows always ship (the full roster —
    /// stars stay in the sky by construction). Cadence: the AoI cadence (the same
    /// `aoi_recheck_cadence` the SL7 bit beats on). Classification: **ReDriven, reliable** — a
    /// lost delta would desynchronize the drawn set until the next edge, so it rides the
    /// session-reply lane like [`ShardToGateway::WindowBody`]. Attestation (fail-closed): sender
    /// must be the roster head for the stating realm ([`window_sender_is_head`]). APPENDED
    /// variant (postcard-safe additive shape). The emitter is LIVE since Slice A (the verdict
    /// diffed per window out of the ONE existing `aoi_decide` fold); the receiving engine is Slice B.
    ///
    /// ★ A LIST BELONGS TO THE LOOKERS OF ONE REALM (F8-17b, rule (n)), so it goes to their [`WindowScope::Child`]. The players of a gateway who
    /// stand in the stating realm itself are `Child(that realm)`. A window for everybody has no lookers and gets no list.
    ///
    /// ★ THE WHOLE LIST ONCE, AND THEN WHAT CHANGES (F8-17b, stage S4t; before, each keep-alive brought the whole list): a statement
    /// says who came into the range and who left it. ★ ONE THAT NAMES NOBODY SAYS THAT THE WHOLE LIST COMES NOW: the statements behind
    /// it name everybody, in parts of [`crate::framing::NAMES_A_WORD`], and a [`ShardToGateway::WindowStaticRows`] with no rows says that
    /// this was all. Whoever was not named between the two has left.
    ///
    /// ★ ON A WINDOW FOR EVERYBODY the same two words are about the children that stand still, and `removed` names those who stand still
    /// no more, or whom no window of that gateway names any more: each of them up to the tick of the rows that come next.
    WindowMembership {
        window: WindowId,
        added: Vec<RealmId>,
        removed: Vec<RealmId>,
    },
    /// THE Q2 PARENT-RELAY's forward leg (mesh minor 17; owner-approved 2026-08-16 —
    /// `docs/design/owner_decisions_2026-08-15.md` addendum + `docs/design/window_lane.md` §5
    /// RULINGS): a live CHILD's VERBATIM self-authored window statements, relayed one hop through
    /// its parent to a subscriber holding a window ON THE PARENT. The parent's only lawful acts
    /// are FORWARD or DROP: `statements` is the SEALED byte blob it received on
    /// [`crate::intershard::InterShardFlow::WindowRelay`], copied here unopened (no store-merge,
    /// no re-state, no read — the parent-side holder keeps bytes, never values), exactly the
    /// sealed-payload discipline the realm cascade established. The receiver alone decodes it
    /// ([`open_relay_statements`]) and admits every inner statement against the CHILD's identity
    /// with the SAME predicates the direct lanes use: [`window_body_admissible`] with the child
    /// as the stating realm, the child vouched by the window author's own attested roster, and
    /// `child_fence` (the child's own fence at authoring, INTACT end-to-end) as the zombie guard.
    /// This is how a waking realm's self-look reaches an OUTSIDE observer before the observer
    /// enters it (the §2.8 marker⇒look handover) while "am I observed from outside" stays
    /// unrepresentable in every realm (Q2's rationale). Classification mirrors
    /// [`ShardToGateway::WindowBody`]: **ReDriven, reliable** (the child re-drives from live
    /// state; a lost relay is an invisible realm at exactly the no-flicker moment G-HANDOVER
    /// measures). APPENDED variant (postcard-safe additive shape).
    ///
    /// ★ ONCE TO EACH GATEWAY (F8-17b, rule (n)): it goes to the window for everybody, each time the child says it, where a window of that gateway
    /// names the child; and once more where one names it from now on. A keep-alive does not bring it again.
    WindowRelayed {
        /// The FORWARDING parent's realm fence (the window's author — the hop the relay rode);
        /// the receiver's usual stale-fence zombie guard for the forwarder itself.
        realm_fence: Fence,
        window: WindowId,
        /// The stating CHILD realm, copied from the relay envelope as-received.
        child: RealmId,
        /// The CHILD's own realm fence at authoring — forwarded INTACT (never the parent's).
        child_fence: Fence,
        /// The child's OWN sealed statements, byte-for-byte as received (postcard
        /// `Vec<RelayedStatement>`).
        #[serde(with = "vd_core::as_bytes")]
        statements: Vec<u8>,
        /// THE SEALED INTERIOR FORWARD (mesh minor 20, APPENDED; owner-approved 2026-08-17 —
        /// docs/design/look_horizon.md RULINGS + §2 ASK A): the child's own held GRANDCHILD
        /// batches, forwarded sealed and unopened exactly as the child shipped them
        /// ([`crate::intershard::InteriorRelay`] — each carries the grandchild's own fence
        /// outside its seal). The gateway is the first and only opener: it vouches each named
        /// grandchild against the child's own attested roster, orders its fence, and admits
        /// ONLY the author's own picture (a `SelfLook` about itself) — the batch's `Level` and
        /// markers describe depth-3 subjects no row can exist for, dropped + counted as the
        /// lawful filter (`window_relay_interior_filtered`, expected NON-zero), while an
        /// unrostered grandchild is a violation (`window_relay_interior_unvouched`, asserted 0
        /// on a lawful flight).
        interior: Vec<crate::intershard::InteriorRelay>,
    },
    /// THE WINDOW LANE's STATIC ROSTER (shard → gateway; owner-approved 2026-08-27 —
    /// `owner_decisions_2026-08-27_seed_and_secrecy.md`, *"we're passing the Galaxy just once over
    /// reliable lane"*): the author's direct children **that do not move**, stated ONCE instead of
    /// twenty times a second.
    ///
    /// ★ WHY THIS ARM EXISTS — MEASURED, not argued. [`ShardToGateway::WindowFrame`] carries the
    /// author's FULL direct-child roster on every tick, on the latest-wins UNRELIABLE lane, where
    /// level-triggered repetition IS the loss story. At tens of rows that is a good trade. At the
    /// target census of 150,000 star systems it is not a trade:
    ///
    /// | | |
    /// |---|---|
    /// | one `RealmSnap`, postcard-encoded | 95 bytes |
    /// | the full roster | **14.2 MB** |
    /// | at 20 Hz | **285 MB/s**, per subscriber |
    ///
    /// **and not one byte of it changed** — a galaxy's star systems do not move, and the world's own
    /// `placement_rows.golden` pins a static child's row as byte-identical at ticks 0, 1,000 and
    /// 50,000. 14.2 MB does not fit a datagram: that lane does not get slow at the census, it STOPS.
    ///
    /// **THE SPLIT IS BY WHETHER THE THING MOVES, not by what kind of thing it is.** A mover's row is
    /// worth repeating cheaply and never worth retrying — next tick's value beats a resend of last
    /// tick's. A static row is worth sending once and never worth repeating. So movers stay on the
    /// frame and these ride here.
    ///
    /// Cadence: send-on-change + on-open, NEVER per-tick — which for a realm whose children do not
    /// move means exactly ONCE, plus the keep-alive re-assert as the repair.
    /// Classification: **ReDriven, reliable** (the session-reply lane), for the reason send-on-change
    /// was refused on the frame: over an unreliable lane a dropped row would lose a star forever, and
    /// a late joiner would never be served. Reliability is what makes send-on-change lawful here.
    /// Attestation (fail-closed): the sender must be the roster head for the stating realm, the same
    /// predicate every other window arm runs.
    /// APPENDED variant (postcard-safe additive shape).
    ///
    /// ★ EACH ROW ONCE (F8-17b, rule (n), and stage S4t). On a window for everybody it names the children that stand still since now, or elsewhere, of those that a
    /// window of that gateway names; at most [`crate::framing::ROWS_A_WORD`] in one word. The whole list comes at the open, and where the gateway holds another
    /// one ([`GatewayToShard::WindowOpen`], `static_held`); it begins with a [`ShardToGateway::WindowMembership`] that names nobody.
    ///
    /// ★ WITH NO ROWS IT IS THE END OF A WHOLE LIST, on either window: whoever was not named since the beginning is not in it. (Behind a statement of who
    /// stands still no more it is their tick, and nothing else.) On a window of lookers it comes behind each word to everybody that their list asks for. So a
    /// gateway that heard it has all that these lookers need for their first picture.
    WindowStaticRows {
        realm_fence: Fence,
        window: WindowId,
        /// When the author stated it (send-on-change: NOT a per-tick stamp; the newest wins).
        authored_at: UniverseTick,
        /// The author's direct children that DO NOT MOVE, in the author's own frame. A moving child
        /// is deliberately absent — it rides the per-tick frame, where repetition is its loss story.
        rows: Vec<RealmSnap>,
    },
    /// ONE PART OF THE STAR CATALOGUE (S11; owner-approved 2026-08-24 Q4, the compact-message
    /// reversal): the galaxy's stars, as the client draws them.
    ///
    /// ★ THE CLIENT IS ITS ONLY RECIPIENT — the owner's FIRST condition. **Nothing is sent to realms.**
    /// Every shard already folds the world from the seed itself, and a ship IS a shard: a star-map block
    /// on a bridge asks the generator and zero bytes cross. The client genuinely needs it, because the
    /// client may not derive — the server does the arithmetic and the client renders — and putting the
    /// generator in the client hands every player the ability to enumerate the galaxy offline, a door
    /// that does not close again.
    ///
    /// **IT IS A DRAWING AID AND NOTHING ELSE** (the owner's FOURTH condition). The client caches it on
    /// disk, and the server validates every destination itself. A player can edit their own cache and
    /// recompute any digest we choose — so the protection was never the digest. A forged cache draws a
    /// star nobody else can see and flies its owner to empty space.
    ///
    /// **CHUNKED**, because this is the only message whose size grows with the world: 7.0 MB at the
    /// target census, which no carrier takes in one piece. `part`/`parts` let the receiver know when it
    /// holds the whole sky; a catalogue is drawn only when complete, never half-drawn.
    ///
    /// `generation` is DERIVED FROM THE CONTENT ([`vd_core::look::catalogue_generation`]), never
    /// hand-incremented — the owner's THIRD condition. It is the same on every part of one catalogue, so
    /// a receiver can tell parts of two different skies apart rather than splicing them.
    StarCatalogue {
        /// Which sky this is, folded from its own bytes. Identical across every part.
        generation: u64,
        /// This part's index, and how many parts the whole sky is. `part < parts` always.
        part: u32,
        parts: u32,
        /// The stars in THIS part. Never empty — an empty catalogue sends no parts at all.
        rows: Vec<vd_core::look::StarRow>,
    },
    /// THE SKY'S LIVENESS BEAT (S11; a new arm, owner-approved under SL6 on 2026-08-27): one number,
    /// on the shared cadence — which sky this shard believes is current.
    ///
    /// ★ WHY THE PER-TICK FRAME IS NOT ENOUGH. The frame already proves the SHARD is alive. It does not
    /// prove WHICH SKY the shard thinks is current. A shard whose catalogue emitter silently broke would
    /// go on sending frames forever and never state a new sky — and that is INDISTINGUISHABLE from a sky
    /// that simply did not change, which is the state this whole lane is designed to produce.
    ///
    /// With the beat, the two separate: a beating generation alongside silence on the catalogue lane
    /// means *"nothing changed"*; no beat at all means *"nobody is working"*. That is the entire job.
    ///
    /// EIGHT BYTES on a cadence, against a 7.0 MB catalogue — the cheapest possible statement that the
    /// expensive one is still true. Appended arm.
    StarSkyAlive {
        /// The generation this shard's catalogue currently folds to.
        generation: u64,
    },
    /// ★ THE INTEREST BODY (D-9, owner-approved 2026-09-05, foundation slice 2). One snapshot body —
    /// an opaque postcard [`crate::channels::SnapshotDatagram`], exactly as [`ShardToGateway::Frame`]
    /// carries — for the sessions NAMED in `recipients` and nobody else. The shard sorts its occupants
    /// into cells of one reach plus one lead and ships one body per cell to the observers that hold
    /// that cell, so a client's bytes grow with its neighbours, never with the realm's population.
    /// The gateway re-tags per recipient's subscription and forwards, never decoding the body; a
    /// recipient that does not subscribe to the sender is skipped and counted. A body whose
    /// recipients are every observer rides the older whole-realm `Frame`. Snapshot class,
    /// unreliable, latest-wins; sibling bodies of one tick share one `frame_id`. Appended arm.
    ///
    /// Example: three hundred people at a station; the pilot at the far dock receives the twelve
    /// near the dock, in one body shared with the eleven others who stand there.
    FrameFor {
        realm_fence: Fence,
        source_tick: TickId,
        recipients: Vec<SessionId>,
        #[serde(with = "vd_core::as_bytes")]
        snapshot_bytes: Vec<u8>,
    },
    /// ★ OUT OF INTEREST (D-9, foundation slice 2): `entity` left `session`'s interest — it is still
    /// alive on this shard, it is simply no longer shipped to that one observer. The gateway delivers
    /// it to that session alone as the existing `EventMsg::EntityRemoved`, so the client wire is
    /// unchanged. Control class. Appended arm.
    ///
    /// ★ NO SHARD SAYS IT ANY MORE (F8-16c, ruling PH83; the step 1 plan's §3.125, rule B-2): a client takes a figure that five
    /// seconds of pictures leave out for gone. A gateway still takes the word of an older shard.
    EntityOutOfInterest {
        realm_fence: Fence,
        session: SessionId,
        entity: EntityId,
        at: UniverseTick,
    },
    /// ★ BULK BYTES FOR AN AUDIENCE (the voxel foundation, slice 4; SL6 row R-3, owner YES, ruling
    /// V6): a realm's `BulkMsg` (chunk rows, a manifest), already encoded, for ONE audience — the
    /// sessions it names (the ones that hold the chunk) OR every holder of a window, never both and
    /// never nobody, by the shape of [`BulkAudience`]. ★ On the Bulk class since F8-15a (ruling PH83; before, on the
    /// Control class): a shard answers a gateway's wants of a realm's ground with it, and sends only what the lane has
    /// room for. The gateway keeps the parts in the realm's cache and sends each client the same bytes in
    /// [`ServerControlMsg::ArtifactPart`](crate::channels::ServerControlMsg::ArtifactPart). It reads of them only what
    /// tells one part from another. Not a realm boundary: the connection
    /// plane is not a realm (SL2, 2026-08-24). APPENDED (discriminant 16, minor 31).
    BulkFor {
        realm_fence: Fence,
        audience: BulkAudience,
        #[serde(with = "vd_core::as_bytes")]
        bytes: Vec<u8>,
    },
    /// ★ ONE PART OF ONE TICK'S WINDOW FRAME (owner-approved 2026-09-27 under SL6, after the far
    /// planets that blink): the frame of [`ShardToGateway::WindowFrame`], plus this part's number
    /// and the tick's part count. A frame over the datagram budget goes out in parts, and each part
    /// names its place in the tick, so the gateway builds a tick's picture only from a stamp whose
    /// parts are all here. Before, the gateway could not tell a whole stamp from a part of one: it
    /// built the picture from the first part that landed, and the realms in a late or lost part
    /// left the picture for that tick and came back on the next one.
    ///
    /// Example: the home star system ships its nine planets in two parts, and the three planets
    /// with the largest seeds ride the second one (part 1, count 2). When that part of a tick is
    /// late, the gateway keeps the last whole tick's picture, and no planet leaves it.
    ///
    /// Carriage, cadence and attestation are the frame's own: one message per part per tick per
    /// open window, **FireAndForget / Unreliable** (full state, latest-wins), the sender the
    /// roster head. `part < parts` always, and every part of one tick states the same count; the
    /// gateway drops and counts a part that breaks either rule.
    /// APPENDED (discriminant 17, minor 35).
    ///
    /// ★ THE ROWS AND THE HOP GO APART (F8-17b, rule (n)). The window for everybody gets the children that move, in as many parts as they need,
    /// and no hop. A window of lookers in a direct child gets one part with that child's hop and no row. Example: a thousand ships with a
    /// pilot each fly in System 7, and all pilots play through one gateway. It hears the thousand places once in a tick, and for each pilot one short word
    /// that says where the pilot's own ship is. Before, it heard the thousand places a thousand times.
    WindowFramePart {
        realm_fence: Fence,
        /// The subscription id the receiving side minted at [`GatewayToShard::WindowOpen`].
        window: WindowId,
        /// The ONE universe-tick stamp for every part of this tick.
        at: UniverseTick,
        /// This part's index in the tick: `part < parts`.
        part: u32,
        /// How many parts the tick's frame is. The same on every part of one tick.
        parts: u32,
        /// The hop row on a [`WindowScope::Child`] window around a direct child, which has this one part; `None` on
        /// [`WindowScope::Occupants`].
        hop: Option<Box<HopRow>>,
        /// This part's share of the author's rows, in the author's own frame.
        rows: Vec<RealmSnap>,
    },
}

/// Who a `BulkFor` is for: exactly one of the two, by construction of the type (a row for nobody, or
/// for two audiences at once, is unrepresentable).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BulkAudience {
    /// The named sessions — the ones that hold the chunk. An empty list is refused by the receiver.
    Sessions(Vec<SessionId>),
    /// Every session behind the gateway that holds this window.
    WindowHolders(WindowId),
    /// ★ EVERY SESSION BEHIND THE GATEWAY THAT DRAWS THIS REALM (slice 8c, the far-view ship): the
    /// artifact's head and pyramid parts a shard sends in answer to `GatewayToShard::ArtifactWant`.
    /// The gateway CACHES them per realm (opaque, like the sky it holds) and paces them to each
    /// session that draws the realm and has not stated it holds them — a pilot in orbit, a pilot on
    /// the ground, a pilot passing by, all alike (SL3: a realm draws itself, whoever looks).
    /// APPENDED (discriminant 2, minor 32).
    Realm(RealmId),
}

impl ShardToGateway {
    /// The opaque snapshot payload, when this is a `Frame` (test/tooling sugar —
    /// the gateway's hot path never owns the enum, only the bytes).
    #[must_use]
    pub fn into_snapshot_bytes(self) -> Option<Vec<u8>> {
        match self {
            ShardToGateway::Frame { snapshot_bytes, .. }
            | ShardToGateway::FrameFor { snapshot_bytes, .. } => Some(snapshot_bytes),
            ShardToGateway::SessionAttached { .. }
            | ShardToGateway::SessionDetached { .. }
            | ShardToGateway::SubscriptionReady { .. }
            | ShardToGateway::RealmFrame { .. }
            | ShardToGateway::RealmSceneDelta { .. }
            | ShardToGateway::EntityRemoved { .. }
            | ShardToGateway::WindowFrame { .. }
            | ShardToGateway::WindowBody { .. }
            | ShardToGateway::WindowMembership { .. }
            | ShardToGateway::WindowRelayed { .. }
            | ShardToGateway::WindowStaticRows { .. }
            | ShardToGateway::StarCatalogue { .. }
            | ShardToGateway::StarSkyAlive { .. }
            | ShardToGateway::EntityOutOfInterest { .. }
            | ShardToGateway::BulkFor { .. }
            | ShardToGateway::WindowFramePart { .. } => None,
        }
    }

    /// The opaque realm-placement payload, when this is a [`ShardToGateway::RealmFrame`] (the render-plane
    /// twin of [`into_snapshot_bytes`](Self::into_snapshot_bytes)) — test/tooling sugar for a
    /// ★TOMBSTONED arm (window lane Slice C2, minor 19): nothing produces a `RealmFrame` any more,
    /// and this exists so the reserved discriminant keeps a readable shape.
    #[must_use]
    pub fn into_realm_snapshot_bytes(self) -> Option<Vec<u8>> {
        match self {
            ShardToGateway::RealmFrame {
                realm_snapshot_bytes,
                ..
            } => Some(realm_snapshot_bytes),
            ShardToGateway::Frame { .. }
            | ShardToGateway::SessionAttached { .. }
            | ShardToGateway::SessionDetached { .. }
            | ShardToGateway::SubscriptionReady { .. }
            | ShardToGateway::RealmSceneDelta { .. }
            | ShardToGateway::EntityRemoved { .. }
            | ShardToGateway::WindowFrame { .. }
            | ShardToGateway::WindowBody { .. }
            | ShardToGateway::WindowMembership { .. }
            | ShardToGateway::WindowRelayed { .. }
            | ShardToGateway::WindowStaticRows { .. }
            | ShardToGateway::StarCatalogue { .. }
            | ShardToGateway::StarSkyAlive { .. }
            | ShardToGateway::FrameFor { .. }
            | ShardToGateway::EntityOutOfInterest { .. }
            | ShardToGateway::BulkFor { .. }
            | ShardToGateway::WindowFramePart { .. } => None,
        }
    }
}

// ===== THE WINDOW LANE's types (mesh minor 16; SL6 ask APPROVED — owner 2026-08-15/16,
// `docs/design/window_lane.md` §1.1/§2.2/§2.3/§4.5; rulings record:
// `docs/design/owner_decisions_2026-08-15.md`, 2026-08-16 addendum) ==========================

/// A window subscription id, minted by the SUBSCRIBING side at [`GatewayToShard::WindowOpen`]
/// (monotone per subscriber, never reused, also not by a later life of it — the
/// [`crate::channels::SubId`] discipline): every window-lane row names the subscription it answers,
/// so a straggler from a closed window is dropped by id mismatch, never guessed at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WindowId(pub u64);

/// What a [`GatewayToShard::WindowOpen`] asks the shard to serve (`docs/design/window_lane.md`
/// §2.3 — the typed scope that dissolved the `child: None` overload, judge hole H7).
///
/// **There is deliberately NO `Observed` variant** (owner Q2 ruling, 2026-08-16 — see
/// `docs/design/window_lane.md` §5 RULINGS and DEFERRED.md D-WINDOW-2): watching a live realm
/// from OUTSIDE rides the PARENT RELAY — the parent forwards its live children's self-authored
/// statements verbatim (fence + attestation intact; no store, no merge, no read) — so "am I
/// observed from outside" stays UNREPRESENTABLE in every realm. The direct window is the
/// ledgered per-realm upgrade taken ONLY on a measured G-HANDOVER failure, via a fresh SL6 ask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowScope {
    /// ★ ALL THAT THE REALM SAYS TO EVERYBODY OF THE GATEWAY (the physics track's F8-17b, rule (n); ruling PH83; the step 1 plan's §3.128): where its children
    /// are, who of them stands still, how the realm looks, what its children are and what they say of themselves. One of them serves
    /// all players of the gateway. It has no looker, so it has no list of who is in range and no hop. Information-equivalent to the
    /// occupancy bit that already crosses (SL2).
    Occupants,
    /// ★ WHAT THE LOOKERS IN ONE REALM NEED BESIDE IT: whom they have in range, where that realm is at each tick (the hop), and that their
    /// opening ended. The named realm is a DIRECT child, for whoever is in it or deeper; or it is THE STATING REALM ITSELF, for this
    /// gateway's players who stand there, and then there is no hop. Same occupancy-bit equivalence as `Occupants`: the named realm is
    /// told nothing.
    ///
    /// **Example.** Ann walks in System 7, and Bob flies there in his ship. Their gateway has three windows on System 7: `Occupants`, on which it hears
    /// where the planets and the ships are; `Child(System 7)` with whom Ann has in range; `Child(Bob's ship)` with whom Bob has in range, and
    /// where his ship is.
    Child(RealmId),
}

/// ONE hop of the observer chain (`docs/design/window_lane.md` §2.2, R1): the placement the AUTHOR
/// authored for `child`, in the AUTHOR's own frame and the author's own step, at the enclosing
/// [`ShardToGateway::WindowFrame::at`] — exactly the datum SL1 clause 1 makes the parent the only
/// writer of, and exactly the row the author already rosters for that child. The gateway folds
/// the chain from it (its arithmetic runs at the author's step, `vd_core::frame::transfer_frame`),
/// and lifts the observer's own zero UP through it to place the sky.
///
/// ★ IT USED TO BE PRE-INVERTED — "the author's frame expressed in the child's frame" — and that
/// inversion is what kept the galaxy out of every chain (owner ruling 2026-09-02, R1). A galaxy's
/// frame expressed in a star system's millimetre step is a number no lattice can hold, so the
/// galaxy shard refused its own hop on every tick and no picture ever reached the galaxy level:
/// no galaxy row, no sky anchor, and a re-anchor on the observer's own star system standing in for
/// both. Stated the other way round — the child in the parent — every hop in the world is
/// representable, because a parent contains its child by construction. The one inversion still
/// happens once, at the gateway, in the same routine that already maps every roster row.
///
/// This type exists ONLY on the shard→gateway leg — no `InterShardFlow` arm carries it, and it
/// carries nothing a realm does not already hold about its own child.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HopRow {
    /// The direct child this hop climbs from.
    pub child: RealmId,
    /// The child's placement in the author's frame at `at`: position (cell + residual, in the
    /// AUTHOR's step), velocity, facing and spin — as the author's own placement book states it.
    pub placement: FramePlacement,
}

/// A body statement's two STRUCTURALLY EXCLUSIVE kinds (`docs/design/window_lane.md` §2.2 — the
/// type graft that makes a third pixel source unrepresentable): a look cannot carry a position
/// (no such field EXISTS), a marker cannot carry a look. Body selection downstream is a presence
/// gate — self-look if one was received (only a running realm can ship one), else the parent's
/// marker — THE DRAW LAW by absence of data, never an if-running flag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BodyStmt {
    /// The subject's OWN look: outline + display tags as a canonical [`vd_core::tlv`] blob
    /// (TAG_LOOK; tags grow additively forever, unknown tags are skipped). Legal ONLY when the
    /// subject IS the sender's own realm — a realm states a look about ITSELF alone
    /// (SL3/R7/D-LANE-4; enforced by [`window_body_admissible`], fail-closed).
    SelfLook {
        #[serde(with = "vd_core::as_bytes")]
        bag: Vec<u8>,
    },
    /// The parent-authored point-of-light datum for a SLEEPING direct child: photometric scalars
    /// as a canonical [`vd_core::tlv`] blob (TAG_LUMA), drawn from the same seed stream that
    /// generated the child (`vd-physics` worldgen's per-system draw, pinned f(seed) values).
    /// Legal ONLY when the subject is one of the sender's DIRECT children (the owner-ruled R4
    /// bend of SL3, named in the ask; superseded by data presence the instant the child states
    /// its own look). NO look field exists here — a marker can never carry an outline.
    Marker {
        #[serde(with = "vd_core::as_bytes")]
        luma: Vec<u8>,
    },
    /// ★ THE CHARTER A PARENT STATES ABOUT ITS CHILD (the star system's physics, ruling B140, mesh minor 42): what the
    /// child IS and how it MOVES, as the child's whole [`vd_core::look::BodyCharter`] in a canonical
    /// [`vd_core::tlv`] blob (TAG_CHARTER alone, `vd_core::look::charter_bag`) — computed by the parent with the one
    /// generator's laws. Legal ONLY when the subject is one of the sender's DIRECT children (as a marker); a realm states
    /// no charter about itself any more. The gateway splices it into the child's own look bag when it composes
    /// (`vd_core::look::with_parents_charter`), so a client reads the composed bag as before. NO outline, NO placement.
    Charter {
        #[serde(with = "vd_core::as_bytes")]
        bag: Vec<u8>,
    },
}

/// THE WINDOW-LANE ADMISSION RULE for placement frames and membership verdicts
/// (`docs/design/window_lane.md` §2.2, fail-closed): the sender node must BE the `ShardRoster`
/// head for the stating realm. Pure — the resolved head comes in as an argument (no I/O, no
/// directory read here); `None` (no head resolved) refuses, because fail-closed means an
/// unattestable row is dropped + counted, never served on faith (owner item 11 pattern:
/// measured now, refused at cloud mTLS).
#[must_use]
pub fn window_sender_is_head(sender: NodeId, roster_head: Option<NodeId>) -> bool {
    roster_head == Some(sender)
}

/// THE WINDOW-LANE ADMISSION RULE for body statements (`docs/design/window_lane.md` §2.2,
/// fail-closed; applied ON TOP of [`window_sender_is_head`] for the sender's own realm): the two
/// authorships are structurally exclusive — [`BodyStmt::SelfLook`] is legal iff the subject IS
/// the sender's own realm (a realm draws itself, SL3), [`BodyStmt::Marker`] is legal iff the
/// subject is one of the sender's DIRECT children (the roster check). Pure — the sender's realm
/// and its direct-child set come in as arguments (no I/O). A `false` is a mis-authored body:
/// dropped + counted (`window_misauthored_body`), never patched.
#[must_use]
pub fn window_body_admissible(
    stmt: &BodyStmt,
    subject: RealmId,
    sender_realm: RealmId,
    sender_children: &BTreeSet<RealmId>,
) -> bool {
    match stmt {
        BodyStmt::SelfLook { .. } => subject == sender_realm,
        BodyStmt::Marker { .. } | BodyStmt::Charter { .. } => sender_children.contains(&subject),
    }
}

/// ONE statement inside a sealed Q2-relay batch (mesh minor 17; owner-approved 2026-08-16 —
/// `docs/design/owner_decisions_2026-08-15.md` addendum + `docs/design/window_lane.md` §5
/// RULINGS): exactly the payloads the child's own direct window lanes carry, minus the
/// subscription id (subscriber-side state the AUTHOR never holds). Only the AUTHORING child
/// builds these ([`seal_relay_statements`]) and only the final receiver decodes them
/// ([`open_relay_statements`]); the relaying parent holds the sealed bytes and structurally
/// cannot re-state a value it never sees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RelayedStatement {
    /// The child's own body statement — the [`ShardToGateway::WindowBody`] payload verbatim.
    /// Admitted against the CHILD's identity by [`window_body_admissible`]: a `SelfLook` only
    /// about the child itself, a `Marker` only about the child's own direct children.
    Body {
        subject: RealmId,
        stmt: BodyStmt,
        authored_at: UniverseTick,
    },
    /// The child's own authored interior level — the [`ShardToGateway::WindowFrame`] payload
    /// with `hop: None` (an own-level statement: the child states its interior in its OWN frame;
    /// the outside observer's hop TO the child is the parent's placement row, which the receiver
    /// already holds from the parent's own window). Doubles as the child's attested roster the
    /// batch's markers are vouched against.
    Level {
        at: UniverseTick,
        rows: Vec<RealmSnap>,
    },
}

/// THE LOOK CARRIER's ARITY (look_horizon.md §3.2/§3.3.2, owner Q3 ruling 2026-08-17): how many
/// LEVELS below a window's author the landed carrier can serve a subject's presence — the
/// author's own statements name its direct children (1), and ONE relayed child batch (the Q2
/// relay: held sealed, forwarded once) names that child's own children (2). There is no deeper
/// field on the wire — a third level is UNREPRESENTABLE, which is what makes this a bound and
/// not a promise; deepening it is an edit to this reviewed file. The boot fence
/// (`vd_physics::worldgen::guard_visibility_climb_bounded`) refuses any world whose MEASURED
/// visibility climb exceeds this number, and the build-admission fence refuses any candidate
/// placement that would need more. Per the Q3 ruling: the arity STAYS 2; the near-real-scale
/// world re-solve is the scheduled cure (its first gate run must include
/// `measure_visibility_climb`); 3 only if that measurement demands it.
pub const LOOK_CARRIER_ARITY: usize = 2;

/// Seal a batch of self-authored statements for the Q2 relay (author-side ONLY — the one lawful
/// builder). The bytes ride [`crate::intershard::InterShardFlow::WindowRelay`] up and
/// [`ShardToGateway::WindowRelayed`] out, unopened in between.
#[must_use]
pub fn seal_relay_statements(statements: &[RelayedStatement]) -> Vec<u8> {
    postcard::to_allocvec(statements).expect("closed wire enums serialize infallibly")
}

/// Open a sealed relay batch (final-receiver-side ONLY). The relaying parent never calls this —
/// its holder keeps bytes, never values (forward-or-drop, Q2's "no read").
///
/// # Errors
/// The postcard decode error when the blob is not a well-formed statement batch (counted by the
/// caller as an undecodable relay, dropped — fail-closed).
pub fn open_relay_statements(bytes: &[u8]) -> Result<Vec<RelayedStatement>, postcard::Error> {
    postcard::from_bytes(bytes)
}

/// Errors from the byte-level header operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HeaderError {
    #[error("buffer truncated inside the leading varint")]
    TruncatedVarint,
    #[error("varint exceeds the maximum width for its field")]
    VarintTooWide,
    #[error("buffer ended before the is_cut_marker byte")]
    Truncated,
    #[error("is_cut_marker byte is not a canonical bool (0x00/0x01)")]
    BadBool,
}

/// Read one unsigned LEB128 varint (postcard's integer encoding) from the front of
/// `bytes`. Returns (value, encoded_len). `max_bytes` bounds the field width
/// (10 for u64, 5 for u32).
fn read_varint(bytes: &[u8], max_bytes: usize) -> Result<(u64, usize), HeaderError> {
    let mut value: u64 = 0;
    let mut shift = 0u32;
    for (i, &b) in bytes.iter().enumerate() {
        if i >= max_bytes {
            return Err(HeaderError::VarintTooWide);
        }
        value |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return Ok((value, i + 1));
        }
        shift += 7;
    }
    Err(HeaderError::TruncatedVarint)
}

/// Write one unsigned LEB128 varint.
fn write_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Read the `seq` of a postcard-encoded [`crate::channels::InputDatagram`] WITHOUT
/// decoding the rest — `seq: u64` is its first field. This is the gateway's input
/// hot path (dedup by seq); conformance with the real codec is property-tested.
///
/// # Errors
/// [`HeaderError`] if the buffer doesn't start with a valid u64 varint.
pub fn peek_input_seq(bytes: &[u8]) -> Result<u64, HeaderError> {
    read_varint(bytes, 10).map(|(v, _)| v)
}

/// Read `(seq, is_cut_marker)` of a postcard-encoded [`crate::channels::InputDatagram`]
/// WITHOUT decoding the rest: `seq: u64` (varint) then `is_cut_marker: bool` (one
/// `0x00`/`0x01` byte). The gateway's cut-marker observer peeks these two head fields
/// instead of full-decoding every input mid-transfer (D-24 SCALE-CUTDECODE-1).
///
/// CONTRACT: agreement with the real codec is on the `(seq, is_cut_marker)` PREFIX only;
/// the tail (`client_tick`/`movement`/`look`/`action_bits`) is deliberately NOT validated
/// — `on_cut_marker` never reads it. The bool byte IS validated (postcard rejects non-0/1),
/// so the peek is no more permissive than the decode it replaces on the fields it reads.
///
/// # Errors
/// [`HeaderError`] if the seq varint is malformed, the bool byte is missing
/// ([`HeaderError::Truncated`]), or the bool byte is not canonical ([`HeaderError::BadBool`]).
pub fn peek_is_cut_marker(bytes: &[u8]) -> Result<(u64, bool), HeaderError> {
    let (seq, used) = read_varint(bytes, 10)?;
    let &flag = bytes.get(used).ok_or(HeaderError::Truncated)?;
    let is_cut_marker = decode_cut_bool(flag)?;
    Ok((seq, is_cut_marker))
}

/// Decode the postcard bool byte that follows the seq varint (canonical `0x00`/`0x01`).
/// Monomorphic so [`peek_is_cut_marker`] stays a straight-line shim and these arms are
/// covered once over `u8` (the branchless-generic-shim discipline, HR5).
fn decode_cut_bool(byte: u8) -> Result<bool, HeaderError> {
    match byte {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(HeaderError::BadBool),
    }
}

/// Rewrite the leading `sub: SubId(u32)` of a postcard-encoded
/// [`crate::channels::SnapshotDatagram`] WITHOUT decoding the rest — `sub` is its
/// first field; everything after it is copied verbatim. This is the gateway's
/// snapshot hot path (re-tag + forward); conformance is property-tested.
///
/// # Errors
/// [`HeaderError`] if the buffer doesn't start with a valid u32 varint.
pub fn retag_snapshot_sub(bytes: &[u8], sub: SubId) -> Result<Vec<u8>, HeaderError> {
    let (_, old_len) = read_varint(bytes, 5)?;
    let tail = &bytes[old_len..];
    let mut out = Vec::with_capacity(5 + tail.len());
    write_varint(u64::from(sub.0), &mut out);
    out.extend_from_slice(tail);
    Ok(out)
}

/// Peek the `frame_id: u64` of a postcard-encoded [`crate::channels::SnapshotDatagram`] WITHOUT
/// decoding the rest — it is the SECOND field, right after `sub: SubId(u32)`. The gateway's
/// per-observer delivery watermark (1d.5a) reads this off each forwarded dest frame to advance the
/// `delivered` high-water (the body `sub` is irrelevant — the watermark keys on the gateway's own
/// per-session `entry.sub`). Conformance is property-tested against the real codec.
///
/// # Errors
/// [`HeaderError`] if the buffer is not a valid `sub` u32 varint followed by a `frame_id` u64 varint.
pub fn peek_snapshot_frame_id(bytes: &[u8]) -> Result<u64, HeaderError> {
    let (_, sub_len) = read_varint(bytes, 5)?; // skip the leading `sub: SubId(u32)`
    let (frame_id, _) = read_varint(&bytes[sub_len..], 10)?;
    Ok(frame_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::{EntitySnap, InputDatagram, SnapshotDatagram};
    use proptest::prelude::*;
    use vd_core::pose::StampedPose;
    use vd_core::{UniverseTick, glam::DVec3};

    fn input(seq: u64) -> InputDatagram {
        input_with(seq, false)
    }

    fn input_with(seq: u64, is_cut_marker: bool) -> InputDatagram {
        InputDatagram {
            seq,
            is_cut_marker,
            client_tick: TickId(3),
            movement: [0.5, 0.0, -1.0],
            look: [0.1, 0.2],
            action_bits: 7,
        }
    }

    fn snapshot(sub: SubId) -> SnapshotDatagram {
        SnapshotDatagram {
            sub,
            frame_id: 41,
            source_tick: TickId(9),
            universe_tick: UniverseTick(100),
            entities: vec![EntitySnap {
                entity: EntityId(7),
                pose: StampedPose::at_rest(
                    FrameRef::SystemSpace { system_seed: 1 },
                    DVec3::new(1.0, 2.0, 3.0),
                    UniverseTick(100),
                ),
            }],
        }
    }

    #[test]
    fn session_flow_roundtrips() {
        let g2s = vec![
            GatewayToShard::AttachSession {
                session: SessionId(1),
                fence: Fence(2),
                account: AccountId(3),
                // The spawn pose is measured in the RECEIVING realm's frame, never the root's — a pose
                // wearing `SystemSpace{0}` here would be the universe-absolute the shard used to be
                // handed and silently relabel. Round-tripping a `Some` proves the field survives.
                spawn: Some(StampedPose::at_rest(
                    FrameRef::PlanetCentered { planet_seed: 7 },
                    DVec3::new(3.0, 0.0, 0.0),
                    UniverseTick(0),
                )),
            },
            // The `None` arm — a login with nothing stored — must round-trip too (it is the byte-identical
            // default every rig takes).
            GatewayToShard::AttachSession {
                session: SessionId(1),
                fence: Fence(2),
                account: AccountId(3),
                spawn: None,
            },
            GatewayToShard::SessionInput {
                session: SessionId(1),
                fence: Fence(2),
                input_bytes: postcard::to_allocvec(&input(5)).expect("encode input"),
            },
            GatewayToShard::DetachSession {
                session: SessionId(1),
                fence: Fence(2),
            },
            GatewayToShard::OpenInputSlot {
                session: SessionId(1),
                fence: Fence(2),
                account: AccountId(3),
                resume_from_seq: 42,
                subject: DirectoryKey::Entity(EntityId(9)),
            },
        ];
        for msg in g2s {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(
                postcard::from_bytes::<GatewayToShard>(&bytes).expect("decode"),
                msg
            );
        }
        let s2g = vec![
            ShardToGateway::SessionAttached {
                session: SessionId(1),
                entity: EntityId(9),
                frame: FrameRef::SystemSpace { system_seed: 4 },
                realm_fence: Fence(1),
            },
            ShardToGateway::Frame {
                realm_fence: Fence(1),
                source_tick: TickId(8),
                snapshot_bytes: postcard::to_allocvec(&snapshot(SubId(0))).expect("encode snap"),
            },
            ShardToGateway::SessionDetached {
                session: SessionId(1),
            },
            ShardToGateway::SubscriptionReady {
                session: SessionId(1),
                entity: EntityId(9),
                frame: FrameRef::SystemSpace { system_seed: 8 },
                realm_fence: Fence(2),
            },
            ShardToGateway::RealmFrame {
                realm_fence: Fence(1),
                source_tick: TickId(8),
                realm_snapshot_bytes: vec![7, 8, 9],
            },
        ];
        for msg in s2g {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(
                postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
                msg
            );
        }
    }

    #[test]
    fn into_snapshot_bytes_extracts_frames_only() {
        let frame = ShardToGateway::Frame {
            realm_fence: Fence(1),
            source_tick: TickId(2),
            snapshot_bytes: vec![1, 2, 3],
        };
        assert_eq!(frame.into_snapshot_bytes(), Some(vec![1, 2, 3]));
        let attached = ShardToGateway::SessionAttached {
            session: SessionId(1),
            entity: EntityId(2),
            frame: FrameRef::SystemSpace { system_seed: 3 },
            realm_fence: Fence(1),
        };
        assert_eq!(attached.into_snapshot_bytes(), None);
        let detached = ShardToGateway::SessionDetached {
            session: SessionId(1),
        };
        assert_eq!(detached.into_snapshot_bytes(), None);
        let ready = ShardToGateway::SubscriptionReady {
            session: SessionId(1),
            entity: EntityId(2),
            frame: FrameRef::SystemSpace { system_seed: 3 },
            realm_fence: Fence(2),
        };
        assert_eq!(ready.into_snapshot_bytes(), None);
        // A RealmFrame is NOT an entity Frame — `into_snapshot_bytes` must not extract it.
        let realm_frame = ShardToGateway::RealmFrame {
            realm_fence: Fence(1),
            source_tick: TickId(2),
            realm_snapshot_bytes: vec![7, 8, 9],
        };
        assert_eq!(realm_frame.into_snapshot_bytes(), None);
        // A RealmSceneDelta is a typed per-observer message, never an opaque frame.
        let scene_delta = ShardToGateway::RealmSceneDelta {
            observer: AccountId(5),
            added: Vec::new(),
            removed: Vec::new(),
        };
        assert_eq!(scene_delta.into_snapshot_bytes(), None);
    }

    #[test]
    fn into_realm_snapshot_bytes_extracts_realm_frames_only() {
        // FA-2c: the render-plane twin of `into_snapshot_bytes` — only a RealmFrame yields its payload.
        let realm_frame = ShardToGateway::RealmFrame {
            realm_fence: Fence(1),
            source_tick: TickId(2),
            realm_snapshot_bytes: vec![4, 5, 6],
        };
        assert_eq!(realm_frame.into_realm_snapshot_bytes(), Some(vec![4, 5, 6]));
        // Every other arm (including the entity Frame) yields None.
        let entity_frame = ShardToGateway::Frame {
            realm_fence: Fence(1),
            source_tick: TickId(2),
            snapshot_bytes: vec![1, 2, 3],
        };
        assert_eq!(entity_frame.into_realm_snapshot_bytes(), None);
        let attached = ShardToGateway::SessionAttached {
            session: SessionId(1),
            entity: EntityId(2),
            frame: FrameRef::SystemSpace { system_seed: 3 },
            realm_fence: Fence(1),
        };
        assert_eq!(attached.into_realm_snapshot_bytes(), None);
        let detached = ShardToGateway::SessionDetached {
            session: SessionId(1),
        };
        assert_eq!(detached.into_realm_snapshot_bytes(), None);
        let ready = ShardToGateway::SubscriptionReady {
            session: SessionId(1),
            entity: EntityId(2),
            frame: FrameRef::SystemSpace { system_seed: 3 },
            realm_fence: Fence(2),
        };
        assert_eq!(ready.into_realm_snapshot_bytes(), None);
        let scene_delta = ShardToGateway::RealmSceneDelta {
            observer: AccountId(5),
            added: Vec::new(),
            removed: Vec::new(),
        };
        assert_eq!(scene_delta.into_realm_snapshot_bytes(), None);
    }

    #[test]
    fn realm_scene_delta_shard_to_gateway_round_trips() {
        use vd_core::geometry::Boundary;
        // VU AoI (proto_minor 6): a per-observer delta — one realm ENTERED the observer's AoI (its shape),
        // one LEFT (its id) — round-trips, and is NOT an opaque forwarded frame (both extractors decline it).
        // The shape is the flag-day PURE SELF-DESCRIPTION (no position field exists, minor 18).
        let delta = ShardToGateway::RealmSceneDelta {
            observer: AccountId(5),
            added: vec![RealmShape {
                realm: RealmId::Planet(7),
                frame: FrameRef::SystemSpace { system_seed: 7 },
                shape: Boundary::Shell { r: 10.0 },
                parent: Some(RealmId::System(7)),
            }],
            removed: vec![RealmId::Planet(8)],
        };
        let bytes = postcard::to_allocvec(&delta).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
            delta
        );
        assert_eq!(delta.clone().into_snapshot_bytes(), None);
        assert_eq!(delta.into_realm_snapshot_bytes(), None);
    }

    #[test]
    fn peek_matches_the_real_codec_on_boundary_values() {
        for seq in [0u64, 1, 127, 128, 16_383, 16_384, u64::MAX] {
            let bytes = postcard::to_allocvec(&input(seq)).expect("encode");
            assert_eq!(peek_input_seq(&bytes), Ok(seq));
        }
    }

    #[test]
    fn retag_matches_the_real_codec_on_boundary_values() {
        for (old, new) in [(0u32, 1u32), (127, 128), (16_384, 0), (u32::MAX, 5)] {
            let bytes = postcard::to_allocvec(&snapshot(SubId(old))).expect("encode");
            let retagged = retag_snapshot_sub(&bytes, SubId(new)).expect("retag");
            let decoded: SnapshotDatagram = postcard::from_bytes(&retagged).expect("decode");
            let mut expected = snapshot(SubId(old));
            expected.sub = SubId(new);
            assert_eq!(decoded, expected, "only the sub changed");
        }
    }

    #[test]
    fn header_errors_are_typed() {
        // Truncated: a continuation bit with nothing after it.
        assert_eq!(
            peek_input_seq(&[0x80]),
            Err(HeaderError::TruncatedVarint),
            "{}",
            HeaderError::TruncatedVarint
        );
        assert_eq!(peek_input_seq(&[]), Err(HeaderError::TruncatedVarint));
        // Too wide: 11 continuation bytes exceed a u64's 10-byte maximum.
        assert_eq!(
            peek_input_seq(&[0x80; 11]),
            Err(HeaderError::VarintTooWide),
            "{}",
            HeaderError::VarintTooWide
        );
        // A u32 sub field is at most 5 bytes wide.
        assert_eq!(
            retag_snapshot_sub(&[0x80; 6], SubId(0)),
            Err(HeaderError::VarintTooWide)
        );
        assert_eq!(
            retag_snapshot_sub(&[], SubId(0)),
            Err(HeaderError::TruncatedVarint)
        );
        // peek_snapshot_frame_id: empty, a sub then a truncated frame_id varint, and a too-wide sub.
        assert_eq!(
            peek_snapshot_frame_id(&[]),
            Err(HeaderError::TruncatedVarint)
        );
        assert_eq!(
            peek_snapshot_frame_id(&[0x01, 0x80]),
            Err(HeaderError::TruncatedVarint)
        );
        assert_eq!(
            peek_snapshot_frame_id(&[0x80; 6]),
            Err(HeaderError::VarintTooWide)
        );
    }

    #[test]
    fn peek_is_cut_marker_reads_seq_and_canonical_bool() {
        // W2: seq varint then a canonical bool byte (0x05 = seq 5).
        assert_eq!(peek_is_cut_marker(&[0x05, 0x00]), Ok((5, false)));
        assert_eq!(peek_is_cut_marker(&[0x05, 0x01]), Ok((5, true)));
    }

    #[test]
    fn peek_is_cut_marker_typed_errors() {
        // W3: malformed at the seq stage (reuses read_varint's errors).
        assert_eq!(peek_is_cut_marker(&[]), Err(HeaderError::TruncatedVarint));
        assert_eq!(
            peek_is_cut_marker(&[0x80]),
            Err(HeaderError::TruncatedVarint)
        );
        assert_eq!(
            peek_is_cut_marker(&[0x80; 11]),
            Err(HeaderError::VarintTooWide)
        );
        // W4: the seq is a valid varint but the bool byte is MISSING. `.get(used)` (not
        // indexing) is what keeps this from panicking — including when a multi-byte varint
        // consumes the whole buffer (used == len).
        assert_eq!(peek_is_cut_marker(&[0x05]), Err(HeaderError::Truncated));
        assert_eq!(
            peek_is_cut_marker(&[0x80, 0x01]),
            Err(HeaderError::Truncated)
        );
        // W5: the bool byte is present but non-canonical. This is the ONLY thing covering
        // the BadBool arm — the via-codec proptest can never emit a 0x02. Document that the
        // real codec rejects it too, so the peek is no more permissive than the decode.
        assert_eq!(peek_is_cut_marker(&[0x05, 0x02]), Err(HeaderError::BadBool));
        assert_eq!(peek_is_cut_marker(&[0x00, 0xFF]), Err(HeaderError::BadBool));
        assert!(postcard::from_bytes::<InputDatagram>(&[0x00, 0xFF, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }

    // ===== THE WINDOW LANE (mesh minor 16) — pins, roundtrips, admission rules ============

    /// One typed authored child row for the window fixtures — head ≠ tail (the child's own frame
    /// vs the authoring parent's frame), every field non-default so a dropped field cannot pass
    /// as a lucky zero.
    fn window_row() -> RealmSnap {
        RealmSnap {
            realm: RealmId::Planet(7),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 1 },
                DVec3::new(20.0, -3.0, 5.0),
                UniverseTick(100),
            ),
        }
    }

    /// One full-width pre-inverted hop row (no zero field, a real rotation) — the author's own
    /// frame expressed in the child's frame.
    fn hop_row() -> HopRow {
        HopRow {
            child: RealmId::Planet(7),
            placement: FramePlacement {
                origin_cell: vd_core::glam::I64Vec3::new(1, -2, 3),
                origin: DVec3::new(-20.0, 3.0, -5.0),
                velocity: DVec3::new(0.25, -0.5, 1.0),
                orientation: vd_core::glam::DQuat::from_xyzw(0.5, 0.5, 0.5, 0.5),
                angular_velocity: DVec3::new(0.0, 0.125, 0.0),
            },
        }
    }

    /// EVERY `ShardToGateway` arm, one fixture each, in declaration order — the session lane's
    /// per-release surface set (the `intershard_closed::every_arm` discipline brought in-crate).
    fn every_shard_to_gateway_arm() -> Vec<ShardToGateway> {
        vec![
            ShardToGateway::SessionAttached {
                session: SessionId(1),
                entity: EntityId(9),
                frame: FrameRef::SystemSpace { system_seed: 4 },
                realm_fence: Fence(1),
            },
            ShardToGateway::Frame {
                realm_fence: Fence(1),
                source_tick: TickId(8),
                snapshot_bytes: vec![1, 2, 3],
            },
            ShardToGateway::SessionDetached {
                session: SessionId(1),
            },
            ShardToGateway::SubscriptionReady {
                session: SessionId(1),
                entity: EntityId(9),
                frame: FrameRef::SystemSpace { system_seed: 8 },
                realm_fence: Fence(2),
            },
            ShardToGateway::RealmFrame {
                realm_fence: Fence(1),
                source_tick: TickId(8),
                realm_snapshot_bytes: vec![7, 8, 9],
            },
            ShardToGateway::RealmSceneDelta {
                observer: AccountId(5),
                added: Vec::new(),
                removed: vec![RealmId::Planet(8)],
            },
            ShardToGateway::EntityRemoved {
                realm_fence: Fence(1),
                entity: EntityId(9),
                at: UniverseTick(11),
            },
            // The window lane (mesh minor 16) — the `Some(hop)` arm of a Child-scope frame.
            ShardToGateway::WindowFrame {
                realm_fence: Fence(3),
                window: WindowId(2),
                at: UniverseTick(100),
                hop: Some(Box::new(hop_row())),
                rows: vec![window_row()],
            },
            ShardToGateway::WindowBody {
                realm_fence: Fence(3),
                window: WindowId(2),
                subject: RealmId::System(4),
                stmt: BodyStmt::SelfLook { bag: vec![9, 9] },
                authored_at: UniverseTick(100),
            },
            ShardToGateway::WindowMembership {
                window: WindowId(2),
                added: vec![RealmId::Planet(7)],
                removed: vec![RealmId::Planet(8)],
            },
            // The Q2 relay forward leg (mesh minor 17) — sealed statements ride as-received;
            // mesh minor 20 appends the sealed interior forward (a grandchild's own batch,
            // fenced outside its seal, forwarded verbatim).
            ShardToGateway::WindowRelayed {
                realm_fence: Fence(3),
                window: WindowId(2),
                child: RealmId::Planet(7),
                child_fence: Fence(9),
                statements: seal_relay_statements(&[RelayedStatement::Body {
                    subject: RealmId::Planet(7),
                    stmt: BodyStmt::SelfLook { bag: vec![8, 8] },
                    authored_at: UniverseTick(101),
                }]),
                interior: vec![crate::intershard::InteriorRelay {
                    child: RealmId::Area(3),
                    child_fence: Fence(11),
                    own: seal_relay_statements(&[RelayedStatement::Body {
                        subject: RealmId::Area(3),
                        stmt: BodyStmt::SelfLook { bag: vec![7, 7] },
                        authored_at: UniverseTick(102),
                    }]),
                }],
            },
            ShardToGateway::WindowStaticRows {
                realm_fence: Fence(3),
                window: WindowId(2),
                authored_at: UniverseTick(103),
                rows: vec![RealmSnap {
                    realm: RealmId::System(8),
                    frame: FrameRef::SystemSpace { system_seed: 8 },
                    pose: StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 7 },
                        vd_core::glam::DVec3::new(130.0, 0.0, 0.0),
                        UniverseTick(103),
                    ),
                }],
            },
            ShardToGateway::StarCatalogue {
                generation: 0xcbf2_9ce4_8422_2325,
                part: 0,
                parts: 1,
                rows: vec![vd_core::look::StarRow {
                    realm: RealmId::System(8),
                    cell: vd_core::glam::I64Vec3::new(1_313_684_865_644_610_304, 0, 0),
                    class_code: 6,
                    luma_lsun: 0.25,
                }],
            },
            ShardToGateway::StarSkyAlive {
                generation: 0xcbf2_9ce4_8422_2325,
            },
            ShardToGateway::FrameFor {
                realm_fence: Fence(2),
                source_tick: TickId(3),
                recipients: vec![SessionId(1), SessionId(4)],
                snapshot_bytes: vec![9, 8],
            },
            ShardToGateway::EntityOutOfInterest {
                realm_fence: Fence(2),
                session: SessionId(1),
                entity: EntityId(7),
                at: UniverseTick(11),
            },
            // The voxel wire plant (minor 31): bulk bytes for named sessions.
            ShardToGateway::BulkFor {
                realm_fence: Fence(2),
                audience: BulkAudience::Sessions(vec![SessionId(1), SessionId(4)]),
                bytes: vec![7, 7],
            },
            // The window frame's parts (minor 35): the second part of a two-part tick, with the hop.
            ShardToGateway::WindowFramePart {
                realm_fence: Fence(3),
                window: WindowId(2),
                at: UniverseTick(100),
                part: 1,
                parts: 2,
                hop: Some(Box::new(hop_row())),
                rows: vec![window_row()],
            },
        ]
    }

    /// The bulk audiences' positional pin: the sessions, the window holders, the realm.
    #[test]
    fn the_bulk_audiences_keep_their_indices() {
        for (audience, index) in [
            (BulkAudience::Sessions(vec![SessionId(1)]), 0u8),
            (BulkAudience::WindowHolders(WindowId(3)), 1),
            (BulkAudience::Realm(RealmId::Planet(7)), 2),
        ] {
            let bytes = postcard::to_allocvec(&audience).expect("encode");
            assert_eq!(bytes[0], index, "{audience:?}");
            assert_eq!(
                postcard::from_bytes::<BulkAudience>(&bytes).expect("decode"),
                audience
            );
        }
    }

    /// EVERY `GatewayToShard` arm, one fixture each, in declaration order.
    fn every_gateway_to_shard_arm() -> Vec<GatewayToShard> {
        vec![
            GatewayToShard::AttachSession {
                session: SessionId(1),
                fence: Fence(2),
                account: AccountId(3),
                spawn: None,
            },
            GatewayToShard::SessionInput {
                session: SessionId(1),
                fence: Fence(2),
                input_bytes: vec![5],
            },
            GatewayToShard::DetachSession {
                session: SessionId(1),
                fence: Fence(2),
            },
            GatewayToShard::OpenInputSlot {
                session: SessionId(1),
                fence: Fence(2),
                account: AccountId(3),
                resume_from_seq: 42,
                subject: DirectoryKey::Entity(EntityId(9)),
            },
            // The window lane (mesh minor 16) — the Child scope carries a realm id.
            GatewayToShard::WindowOpen {
                window: WindowId(2),
                scope: WindowScope::Child(RealmId::Planet(7)),
                static_held: None,
            },
            GatewayToShard::WindowClose {
                window: WindowId(2),
            },
            GatewayToShard::SkyRequest,
            // The voxel wire plant (minor 31): a session's reliable world action.
            GatewayToShard::SessionAction {
                session: SessionId(1),
                fence: Fence(2),
                seq: 9,
                action: crate::channels::WorldAction::Fire,
            },
            GatewayToShard::ArtifactWant {
                realm: RealmId::Planet(7),
                digest: [1, 2],
                view: Some(ArtifactView {
                    dir: [0.0, 0.0, 1.0],
                    radial_m: 1.5e6,
                }),
            },
            GatewayToShard::WeatherWant {
                realm: RealmId::Planet(7),
                held: Some((3, 179_278_000)),
            },
        ]
    }

    /// THE POSITIONAL PIN for BOTH session-lane enums (the `intershard_closed` tombstone
    /// discipline): postcard writes a variant's DECLARED index as the leading varint, so
    /// reordering — or deleting — an arm re-labels every later arm ON THE WIRE while every
    /// same-build roundtrip stays green. Declaration order stated ONCE as data (wildcard-free,
    /// so a new arm must take a pinned index to compile), asserted against the real first byte,
    /// and the fixture set must span the whole contiguous index space (no vacuous pass).
    #[test]
    fn every_session_flow_arm_encodes_its_declared_discriminant_index() {
        fn s2g_index(msg: &ShardToGateway) -> u8 {
            match msg {
                ShardToGateway::SessionAttached { .. } => 0,
                ShardToGateway::Frame { .. } => 1,
                ShardToGateway::SessionDetached { .. } => 2,
                ShardToGateway::SubscriptionReady { .. } => 3,
                ShardToGateway::RealmFrame { .. } => 4,
                ShardToGateway::RealmSceneDelta { .. } => 5,
                ShardToGateway::EntityRemoved { .. } => 6,
                // The window lane holds 7/8/9 (mesh minor 16) forever.
                ShardToGateway::WindowFrame { .. } => 7,
                ShardToGateway::WindowBody { .. } => 8,
                ShardToGateway::WindowMembership { .. } => 9,
                // The Q2 relay forward leg holds 10 (mesh minor 17) forever.
                ShardToGateway::WindowRelayed { .. } => 10,
                // The static-roster split holds 11 (owner ruling 2026-08-27) forever.
                ShardToGateway::WindowStaticRows { .. } => 11,
                // The star catalogue holds 12 (S11) forever.
                ShardToGateway::StarCatalogue { .. } => 12,
                // The sky's liveness beat holds 13 (S11) forever.
                ShardToGateway::StarSkyAlive { .. } => 13,
                // The interest body and the out-of-interest notice hold 14/15 (mesh minor 30) forever.
                ShardToGateway::FrameFor { .. } => 14,
                ShardToGateway::EntityOutOfInterest { .. } => 15,
                // The voxel wire plant holds 16 (minor 31) forever.
                ShardToGateway::BulkFor { .. } => 16,
                // The window frame's parts hold 17 (minor 35) forever.
                ShardToGateway::WindowFramePart { .. } => 17,
            }
        }
        fn g2s_index(msg: &GatewayToShard) -> u8 {
            match msg {
                GatewayToShard::AttachSession { .. } => 0,
                GatewayToShard::SessionInput { .. } => 1,
                GatewayToShard::DetachSession { .. } => 2,
                GatewayToShard::OpenInputSlot { .. } => 3,
                // The window control lane holds 4/5 (mesh minor 16) forever.
                GatewayToShard::WindowOpen { .. } => 4,
                GatewayToShard::WindowClose { .. } => 5,
                // Asking for the sky holds 6 (S11) forever.
                GatewayToShard::SkyRequest => 6,
                // The voxel wire plant holds 7 (minor 31) forever.
                GatewayToShard::SessionAction { .. } => 7,
                // The far-view ship holds 8 (minor 32) forever.
                GatewayToShard::ArtifactWant { .. } => 8,
                // The weather's want holds 9 (minor 44) forever.
                GatewayToShard::WeatherWant { .. } => 9,
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for msg in every_shard_to_gateway_arm() {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(bytes[0], s2g_index(&msg));
            seen.insert(bytes[0]);
        }
        assert_eq!(seen.len(), 18);
        assert_eq!(seen.first().copied(), Some(0));
        assert_eq!(seen.last().copied(), Some(17));
        let mut seen = std::collections::BTreeSet::new();
        for msg in every_gateway_to_shard_arm() {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(bytes[0], g2s_index(&msg));
            seen.insert(bytes[0]);
        }
        assert_eq!(seen.len(), 10);
        assert_eq!(seen.first().copied(), Some(0));
        assert_eq!(seen.last().copied(), Some(9));
    }

    /// ★ NOBODY'S VIEW states the gateway's clock, tick for tick over the wire, for as long as a gateway can run
    /// (F8-15d); a viewer's view states none, also one from the realm's very centre.
    #[test]
    fn nobodys_view_states_a_copy_and_a_viewers_view_none() {
        let last = CopyStatement::NUMBERS - 1;
        for (tick, kept, copy) in [
            (0, 2, 0),
            (1, 18, 1),
            (126, 126, last),
            (72_000, 6 * 21, 1 << 51),
            ((1 << 53) - 1, 1 << 40, 7),
        ] {
            let stated = CopyStatement {
                at: TickId(tick),
                kept,
                copy,
            };
            let want = GatewayToShard::ArtifactWant {
                realm: RealmId::Planet(7),
                digest: [1, 2],
                view: Some(ArtifactView::nobody(stated)),
            };
            let bytes = postcard::to_allocvec(&want).expect("encode");
            let back = postcard::from_bytes::<GatewayToShard>(&bytes).expect("decode");
            assert_eq!(back, want);
            assert_eq!(ArtifactView::nobody(stated).statement(), Some(stated));
        }
        let views = [
            ([0.0, -1.0, 0.0], 0.0),
            ([1.0, 0.0, 0.0], 126.0),
            ([0.0; 3], 6.4e6),
            ([f64::NAN; 3], 6.4e6),
        ];
        for (dir, radial_m) in views {
            assert_eq!(ArtifactView { dir, radial_m }.statement(), None);
        }
    }

    /// THE PART'S PLACE IN ITS TICK rides right after the stamp (minor 35): the tag, the fence, the
    /// window, the stamp, the part and the count, in that order. Small values encode to one byte
    /// each, so the leading bytes ARE the fields; a reorder of the arm's fields turns this red while
    /// every same-build round trip stays green.
    #[test]
    fn a_window_frame_part_states_its_place_right_after_its_stamp() {
        let part = ShardToGateway::WindowFramePart {
            realm_fence: Fence(3),
            window: WindowId(2),
            at: UniverseTick(100),
            part: 1,
            parts: 2,
            hop: None,
            rows: Vec::new(),
        };
        let bytes = postcard::to_allocvec(&part).expect("encode");
        assert_eq!(bytes, [17, 3, 2, 100, 1, 2, 0, 0]);
        assert_eq!(
            postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
            part
        );
    }

    /// The NESTED positional pins for the window lane's two payload enums — the same
    /// reorder/deletion hole the outer table closes, at the nested level ([`BodyStmt`] and
    /// [`WindowScope`] each lead with their own declared index).
    #[test]
    fn window_nested_enums_encode_their_declared_discriminant_indices() {
        // Standalone: the nested enum's own leading byte IS its declared index.
        let look = BodyStmt::SelfLook { bag: vec![1] };
        let marker = BodyStmt::Marker { luma: vec![2] };
        let charter = BodyStmt::Charter { bag: vec![3] };
        assert_eq!(postcard::to_allocvec(&look).expect("encode")[0], 0);
        assert_eq!(postcard::to_allocvec(&marker).expect("encode")[0], 1);
        assert_eq!(postcard::to_allocvec(&charter).expect("encode")[0], 2);
        let occupants = WindowScope::Occupants;
        let child = WindowScope::Child(RealmId::Planet(7));
        assert_eq!(postcard::to_allocvec(&occupants).expect("encode")[0], 0);
        assert_eq!(postcard::to_allocvec(&child).expect("encode")[0], 1);
        // In context: `WindowOpen{window: WindowId(1), scope}` puts the scope tag at byte 2
        // (outer tag 4, then the one-byte WindowId varint) — the nested index rides the real
        // message exactly where the declaration says.
        let open_occ = GatewayToShard::WindowOpen {
            window: WindowId(1),
            scope: WindowScope::Occupants,
            static_held: None,
        };
        let open_child = GatewayToShard::WindowOpen {
            window: WindowId(1),
            scope: WindowScope::Child(RealmId::Planet(7)),
            static_held: None,
        };
        assert_eq!(
            postcard::to_allocvec(&open_occ).expect("encode")[..3],
            [4, 1, 0]
        );
        assert_eq!(
            postcard::to_allocvec(&open_child).expect("encode")[..3],
            [4, 1, 1]
        );
    }

    /// Same-build roundtrips for EVERY arm of both enums (the new window arms ride the same
    /// fixture set as the frozen ones), plus the shapes the surface set does not carry: the
    /// `hop: None` own-level frame, the `Marker` body, the `Occupants` scope, and an EMPTY
    /// membership delta (byte-cheap-when-empty, never a decode fault).
    #[test]
    fn window_lane_arms_roundtrip_postcard() {
        for msg in every_shard_to_gateway_arm() {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(
                postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
                msg
            );
        }
        for msg in every_gateway_to_shard_arm() {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(
                postcard::from_bytes::<GatewayToShard>(&bytes).expect("decode"),
                msg
            );
        }
        let own_level = ShardToGateway::WindowFrame {
            realm_fence: Fence(3),
            window: WindowId(2),
            at: UniverseTick(100),
            hop: None, // the Occupants-scope frame: no hop — the observer stands in this frame
            rows: vec![window_row()],
        };
        let marker = ShardToGateway::WindowBody {
            realm_fence: Fence(3),
            window: WindowId(2),
            subject: RealmId::Planet(7),
            stmt: BodyStmt::Marker { luma: vec![4, 2] },
            authored_at: UniverseTick(100),
        };
        let empty_membership = ShardToGateway::WindowMembership {
            window: WindowId(2),
            added: Vec::new(),
            removed: Vec::new(),
        };
        let open_occupants = GatewayToShard::WindowOpen {
            window: WindowId(2),
            scope: WindowScope::Occupants,
            static_held: None,
        };
        for msg in [own_level, marker, empty_membership] {
            let bytes = postcard::to_allocvec(&msg).expect("encode");
            assert_eq!(
                postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
                msg
            );
        }
        let bytes = postcard::to_allocvec(&open_occupants).expect("encode");
        assert_eq!(
            postcard::from_bytes::<GatewayToShard>(&bytes).expect("decode"),
            open_occupants
        );
        // The Box on `hop` is a MEASURED no-op on the wire (never-assume): a boxed hop row
        // encodes byte-identically to the bare row, so the wire shape is the design's
        // `Option<HopRow>` exactly.
        assert_eq!(
            postcard::to_allocvec(&Box::new(hop_row())).expect("encode boxed"),
            postcard::to_allocvec(&hop_row()).expect("encode bare"),
        );
    }

    /// The additive-decode discipline (mesh minor 16): the window arms are APPENDED, so bytes a
    /// minor-15 sender produced (any prior variant — here the newest prior arm on each enum)
    /// still decode unchanged, and each new variant is a clean self-contained message. A trailing
    /// variant never shifts a prior variant's discriminant or framing.
    #[test]
    fn window_lane_is_additive_minor_16_and_prior_variants_decode_unchanged() {
        let prior_s2g = ShardToGateway::EntityRemoved {
            realm_fence: Fence(1),
            entity: EntityId(9),
            at: UniverseTick(11),
        };
        let bytes = postcard::to_allocvec(&prior_s2g).expect("encode");
        assert_eq!(
            postcard::from_bytes::<ShardToGateway>(&bytes).expect("decode"),
            prior_s2g
        );
        let prior_g2s = GatewayToShard::OpenInputSlot {
            session: SessionId(1),
            fence: Fence(2),
            account: AccountId(3),
            resume_from_seq: 42,
            subject: DirectoryKey::Entity(EntityId(9)),
        };
        let bytes = postcard::to_allocvec(&prior_g2s).expect("encode");
        assert_eq!(
            postcard::from_bytes::<GatewayToShard>(&bytes).expect("decode"),
            prior_g2s
        );
        // The extractor sugar declines every window arm (they are typed rows, never opaque
        // frames) — the exhaustive matches stay honest. The interest body (disc 14) IS an opaque
        // snapshot frame, so it yields its bytes like `Frame`; the out-of-interest notice does not.
        for msg in every_shard_to_gateway_arm().into_iter().skip(7) {
            let is_interest_body = matches!(msg, ShardToGateway::FrameFor { .. });
            assert_eq!(
                msg.clone().into_snapshot_bytes(),
                is_interest_body.then(|| vec![9, 8])
            );
            assert_eq!(msg.into_realm_snapshot_bytes(), None);
        }
    }

    /// The frame/membership admission rule (`window_lane.md` §2.2): the sender must BE the
    /// resolved roster head — a mismatched head refuses, and an UNRESOLVED head refuses too
    /// (fail-closed: unattestable is dropped, never served on faith).
    #[test]
    fn window_sender_is_head_admits_only_the_resolved_head() {
        use vd_core::NodeId;
        assert!(window_sender_is_head(NodeId(1002), Some(NodeId(1002))));
        assert!(!window_sender_is_head(NodeId(1002), Some(NodeId(1004))));
        assert!(!window_sender_is_head(NodeId(1002), None));
    }

    /// The body admission rule (`window_lane.md` §2.2): `SelfLook` only about the sender's own
    /// realm; `Marker` only about a DIRECT child. Both answers of BOTH arms driven — including
    /// the cross cases (a look about a child, a marker about the sender itself) that a lazier
    /// fixture would leave unrun.
    #[test]
    fn window_body_admissible_enforces_the_two_exclusive_authorships() {
        let sender = RealmId::System(4);
        let child = RealmId::Planet(7);
        let stranger = RealmId::Planet(8);
        let children: BTreeSet<RealmId> = [child].into_iter().collect();
        let look = BodyStmt::SelfLook { bag: vec![1] };
        let marker = BodyStmt::Marker { luma: vec![2] };
        // A realm states a look ONLY about itself.
        assert!(window_body_admissible(&look, sender, sender, &children));
        assert!(!window_body_admissible(&look, child, sender, &children));
        // A marker ONLY about a direct child — never about itself, never about a stranger.
        assert!(window_body_admissible(&marker, child, sender, &children));
        assert!(!window_body_admissible(&marker, sender, sender, &children));
        assert!(!window_body_admissible(
            &marker, stranger, sender, &children
        ));
        // ★ B140: a charter, like a marker, ONLY about a direct child — a realm states none about itself.
        let charter = BodyStmt::Charter { bag: vec![3] };
        assert!(window_body_admissible(&charter, child, sender, &children));
        assert!(!window_body_admissible(&charter, sender, sender, &children));
        assert!(!window_body_admissible(
            &charter, stranger, sender, &children
        ));
    }

    /// The Q2 relay's sealed batch (mesh minor 17): seal → open is the identity for every
    /// statement kind; the nested discriminants are pinned (Body 0 / Level 1 forever); and a
    /// malformed blob opens to a typed error, never a guess (the fail-closed drop the receiver
    /// counts). The admission of an opened Body statement is the SAME predicate the direct lane
    /// uses, applied with the CHILD as the stating realm — asserted here so the "existing
    /// attestation predicates against the child's identity" wording stays a measurement.
    #[test]
    fn relay_statements_seal_open_verbatim_and_pin_their_nested_discriminants() {
        let child = RealmId::Planet(7);
        let grandchild = RealmId::Area(3);
        let body = RelayedStatement::Body {
            subject: child,
            stmt: BodyStmt::SelfLook { bag: vec![1, 2] },
            authored_at: UniverseTick(100),
        };
        let marker = RelayedStatement::Body {
            subject: grandchild,
            stmt: BodyStmt::Marker { luma: vec![3] },
            authored_at: UniverseTick(100),
        };
        let level = RelayedStatement::Level {
            at: UniverseTick(100),
            rows: vec![window_row()],
        };
        // Nested positional pins: a reorder would relabel sealed bytes already in flight.
        assert_eq!(postcard::to_allocvec(&body).expect("encode")[0], 0);
        assert_eq!(postcard::to_allocvec(&level).expect("encode")[0], 1);
        // Seal → open is the identity (the parent forwards these bytes UNOPENED in between).
        let batch = vec![body.clone(), marker.clone(), level.clone()];
        let sealed = seal_relay_statements(&batch);
        assert_eq!(open_relay_statements(&sealed).expect("open"), batch);
        // A malformed blob refuses loud (the receiver's undecodable-relay drop).
        assert!(open_relay_statements(&[0xFF, 0xFF, 0xFF]).is_err());
        // The opened statements admit under the DIRECT lane's predicate with the CHILD as the
        // stating realm: its self-look about itself, its marker about ITS OWN direct child.
        let childs_children: BTreeSet<RealmId> = [grandchild].into_iter().collect();
        // The SAME (stmt, subject) values the batch above carries, restated as data (HR5: a
        // destructure of a value constructed three lines up has an unreachable refusal arm).
        assert!(window_body_admissible(
            &BodyStmt::SelfLook { bag: vec![1, 2] },
            child,
            child,
            &childs_children
        ));
        assert!(window_body_admissible(
            &BodyStmt::Marker { luma: vec![3] },
            grandchild,
            child,
            &childs_children
        ));
        // A relayed look about anything but the child itself is refused by the same predicate.
        assert!(!window_body_admissible(
            &BodyStmt::SelfLook { bag: vec![1] },
            grandchild,
            child,
            &childs_children
        ));
    }

    proptest! {
        /// The byte-level peek agrees with the real codec for EVERY seq.
        #[test]
        fn peek_agrees_with_postcard(seq in any::<u64>()) {
            let bytes = postcard::to_allocvec(&input(seq)).expect("encode");
            prop_assert_eq!(peek_input_seq(&bytes), Ok(seq));
        }

        /// The cut-marker peek agrees with the real codec on the (seq, is_cut_marker)
        /// PREFIX for EVERY seq and BOTH flag values (two-sided conformance, both bool arms).
        #[test]
        fn peek_is_cut_marker_agrees_with_postcard(seq in any::<u64>(), flag in any::<bool>()) {
            let bytes = postcard::to_allocvec(&input_with(seq, flag)).expect("encode");
            prop_assert_eq!(peek_is_cut_marker(&bytes), Ok((seq, flag)));
        }

        /// The byte-level re-tag agrees with decode-modify-encode for EVERY pair of
        /// sub ids and arbitrary frame ids (the tail is preserved bit-exactly).
        #[test]
        fn retag_agrees_with_postcard(old in any::<u32>(), new in any::<u32>(), frame_id in any::<u64>()) {
            let mut snap = snapshot(SubId(old));
            snap.frame_id = frame_id;
            let bytes = postcard::to_allocvec(&snap).expect("encode");
            let retagged = retag_snapshot_sub(&bytes, SubId(new)).expect("retag");
            snap.sub = SubId(new);
            let reference = postcard::to_allocvec(&snap).expect("encode reference");
            prop_assert_eq!(retagged, reference, "byte-identical to a full re-encode");
        }

        /// The frame-id peek reads the SAME `frame_id` a full decode would, for arbitrary `sub` +
        /// `frame_id` (the 1d.5a watermark trusts the wire layout, never the body decode).
        #[test]
        fn peek_frame_id_agrees_with_postcard(sub in any::<u32>(), frame_id in any::<u64>()) {
            let mut snap = snapshot(SubId(sub));
            snap.frame_id = frame_id;
            let bytes = postcard::to_allocvec(&snap).expect("encode");
            prop_assert_eq!(peek_snapshot_frame_id(&bytes).expect("peek"), frame_id);
        }
    }
}
