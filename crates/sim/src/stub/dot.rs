//! THE OCCUPANT: one avatar as this shard holds it, and the input that moves it.
//!
//! Owns: the [`Dot`] record and the shard's dot table, the entity mint (ids are minted HERE, from
//! seed-derived entropy, never from a clock), the [`InputLog`] that is the INPUT-CONSERVATION
//! oracle's ground truth, and the input arithmetic that turns one delivered input datagram into
//! the look and the held stick. Since the physics track's S1.6 the realm's law moves the body
//! (`stub::walker`).
//!
//! Does NOT own: where the dot goes next (`containment`), who is told about it (`frames`,
//! `window`), or how it crosses a realm boundary (`conversion`, `saga_arms`). The integrator knows
//! the realm it is inside and nothing above it — a dot's pose is measured from its own realm's
//! centre, full stop (SL1).

use crate::authority::Authority;
use crate::stub::WentOn;
use crate::stub::walker::Walker;
use bevy_ecs::prelude::Resource;
use std::collections::VecDeque;
use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::kinematics::{self};
use vd_core::placement::PlacementLedger;
use vd_core::pose::{LatticePos, StampedPose};
use vd_core::rng::SplitMix64;
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, TickId, TransferId, UniverseTick};
use vd_wire::channels::InputDatagram;

/// One connected avatar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dot {
    /// ★ THE STICK THIS PILOT LAST HELD (D-MOVE-2, the temporary control seam) — kept on the PILOT
    /// rather than on the realm, because that is whose it is.
    ///
    /// A player's keys already travel to whichever shard holds that player, and the route swaps on
    /// every crossing. So a pilot who steps aboard a ship has their keys arrive at the ship's own
    /// shard with NO routing change: the seam is only that the ship reads them.
    ///
    /// Later a SEAT decides which pilot is at the controls; today a self-driven realm reads the one it
    /// holds. `None` until a first input arrives, which is why a realm holding a silent pilot pushes
    /// nothing rather than pushing zero.
    pub last_stick: Option<(glam::DVec3, [f32; 3])>,
    /// ★ THE STICK THIS WALKER HOLDS (2026-10-01, ruling B27's first item): the movement axes of the
    /// newest input applied, held until a newer input replaces it — every tick the realm steps the walker
    /// once on it (`stub::walker::step_walkers`, the physics track's S1.6), the rule a pilot's stick already
    /// follows (the drive reads [`Dot::last_stick`] every tick). `None` until a first input arrives, and
    /// again at an arrival ([`Dot::adopt_pose`]: a new realm hears the next input before it steps anybody).
    pub walk_stick: Option<[f32; 3]>,
    /// ★ THE STICK'S INSTANT (F8-6, ruling PH70; the step 1 plan's §3.100 item 4 (a); D-PHYS-1 (jjjjjj), N12): this
    /// shard's own local tick at which the newest applied input set [`Dot::last_stick`] and [`Dot::walk_stick`]. A stick
    /// that is not stated again for longer than its life ([`crate::stub::stick_life_ticks`]) reads as released at both of
    /// its readers ([`Dot::walk_stick_at`], [`Dot::pilot_stick_at`]); the sticks themselves stay as stated, so the next
    /// input acts at once. `TickId(0)` at a birth (no stick yet). Example: a player holds `W` and the gateway's link to
    /// the planet's shard stops; the player's stick reads as released 7 ticks (at 50 Hz) after its last input.
    pub stick_at: TickId,
    /// ★ THE STICK'S TICK IN THE UNIVERSE (F8-16b, rule 6): the tick in whose step the newest input acted here. A computer
    /// that hung takes many ticks of the universe in one tick of its own, and a stick lives as long on both clocks. Example:
    /// a player holds `W`, and the planet's computer hangs for 47 ticks with no newer input in its line: the player goes on
    /// for 3 of them, and stands.
    pub stick_said: UniverseTick,
    /// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a); D-PHYS-1 (rrrrr)): this shard's own local tick from
    /// which this copy, while its input is stopped, may ask for its session's head again. An ask sets it one tick on, so
    /// a lost answer is asked again at the next renewal beat; an answer with a record sets it to one tick past the
    /// session row's own reassign deadline; an applied input sets it to 0. Example: a player's gateway dies; the copy asks at once, the answer names the gateway
    /// with a lease that runs to tick 1 040, so the copy asks again just past tick 1 140, where the row may be gone.
    pub session_ask_at: TickId,
    /// ★ WHAT THIS WALKER IS AND WHAT ITS SUIT DOES (the physics track's S1.6, rulings B143–B145, PH26–PH30): its body,
    /// its suit with its switch, whether the suit pushed, the stick's boost and switch bit. The realm reads it; S1.9
    /// carries its records across. ★ `None` UNTIL THE THING'S OWN BYTES LAND (PH33; the step 1 plan's §3.33 item 2): a
    /// destination's input slot holds no state, a crossing or a re-home lands it from the bytes
    /// (`stub::kinds::Restored`), and only the login makes one (B145's interim).
    pub walker: Option<crate::stub::walker::Walker>,
    pub entity: EntityId,
    pub account: AccountId,
    /// The Session-key fence the owning gateway holds; stale input is dropped.
    pub session_fence: Fence,
    /// The gateway this session arrived through (reply route — NEVER an address).
    pub gateway: NodeId,
    /// The directory-record PREDICATE truth (NOT the authority truth — `authority` is that):
    /// `granted` answers "is this entity's grant recorded here / which directory op is owed",
    /// keyed on by `pending_grant_op`/`foreign_takeover_target`/`crossing_target`/`flush_target`.
    /// Strictly weaker poll-bookkeeping that 1d.5b's saga-pushed Promote/Demote DELETES; it never
    /// re-decides emit/input/oracle (those are `authority.simulates()`). An adopted-but-not-crossed
    /// dot and a retained source Ghost are both `granted==true && simulates()==false` (FG-2 interim).
    pub granted: bool,
    /// A TRANSFER-DESTINATION input slot may APPLY input before its full directory grant
    /// (1c.5): the gateway sends `OpenInputSlot` only AFTER the directory committed authority
    /// to this shard (the saga's `commit_cas`), so this is the gateway's commit-time
    /// attestation that the shard owns the session's INPUT. It is NARROWER than `granted`:
    /// an `input_active` dot applies input (so the post-marker cut buffer drains here, input-
    /// conservation) but is NOT rendered and holds NO directory record — the real per-entity
    /// `Authority` attach + render + ghost is 1d (D-27), which sets `granted`. A regular
    /// attach sets `granted` (and `input_active` stays false; `granted` alone permits input).
    ///
    /// ★ ITS SLOT IS OPEN (F8-16a amends it; ruling PH83; the step 1 plan's §3.124 item 3b, rule 18): from the gateway's word that
    /// the directory gave the player to this shard ([`Dot::opens_its_slot`]) until the promote makes the copy the owner, or an
    /// order of a newer holder ends it ([`Dot::closes_its_slot`]). Before the player's record lands the inputs wait
    /// ([`Dot::before_bytes`]), and from the landing on they act.
    pub input_active: bool,
    /// This dot is a TRANSFER-DESTINATION ADOPT (set by `OpenInputSlot` carrying the transfer
    /// subject): its `entity` is the SUBJECT id (not a fresh mint), and it ADOPTS the existing
    /// directory record (a `HeadRead`, never a `LeaseGrant` the CAS fence would Refuse). Cleared
    /// on the grant flip. The adopt dot is born `Ghost` (the frozen ghost mirror) and STAYS Ghost
    /// (renders NOTHING) until the saga `Promote` flips it `Ghost→Owned` in `on_saga_promote`
    /// (1d.5b.3b — strict demote-before-promote; `apply_crossing` only STORES the crossed pose, it no
    /// longer promotes); the grant flip carries NO `SessionAttached` (the source still owns the client
    /// connection — R2).
    pub adopting: bool,
    /// The per-entity authority TRUTH (`authority.rs` FSM, attached 1d.4b/D-27): `Owned`
    /// simulates+holds, `Ghost` is a retained read-only mirror, `Frozen` is mid-transfer.
    /// `authority.simulates()` is the SINGLE answer to "does this shard ACCEPT-BY-AUTHORITY / HOLD
    /// this entity" — half the `apply_input` gate and the oracle held-set. EMIT-eligibility (slice F)
    /// is the strictly-DERIVED `simulates() | (is_retained_ghost & Source-hold-open)` (`emits`): a
    /// retained Ghost emits its kinematic mirror ONLY while the hand-off hold is open — the leaver
    /// vanishes at hold closure — and the fed-ghost lane is DELETED (slice F). It integrates/accepts
    /// NOTHING (FG-2 — emit-eligibility is derived from authority + the hold,
    /// never a competing authority store). ★ F8-16a AMENDS IT for the source's copy of a hand-over: while its hold is
    /// open the copy goes on as before the demote (it holds its speed for one window, then it stands at the seam;
    /// `stub::walker::step_walkers`), a picture and no holder. Login AND the transfer-dest both mint
    /// `Ghost{GENESIS}` (simulate nothing
    /// pre-grant) and Promote `Ghost→Owned` via the IDENTICAL machinery (login at the grant fence,
    /// dest at the crossing fence) — kind-generic: a ship/block/signal entity uses the SAME states
    /// (no per-kind fork). The source self-fence demotes `Owned→Frozen→Ghost` and RETAINS the dot.
    pub authority: Authority,
    /// The mirror on release: a detached dot stays HELD (authoritative) until
    /// the directory confirms its revoke — authority is released AT the
    /// directory, never by local despawn. ★ A login that ends before its grant departs too, until its record is given back
    /// (F8-16c, rule B-16: [`Dot::ended_before_its_grant`]).
    pub departing: bool,
    /// The directory-RECORDED PREDICATE fence for this entity (FENCE-1/5/8, the LeaseRevoke key + the
    /// crossing/grant fence): every grant/revoke uses THIS, never a hardcoded literal, so a transfer
    /// that advanced the fence past genesis cannot wedge a logout forever. NOT kept in sync with
    /// `authority.fence()`: on a retained source Ghost they intentionally diverge (`entity_fence` =
    /// the dot's OWN old grant fence; `authority.fence()` = the new owner's). `authority.fence()` is
    /// the FSM truth; `entity_fence` is the recorded-predicate fence (RETAINED — only the 1c.8 poll
    /// that read it for the granted-key HeadRead was torn out in 1d.5b.2).
    pub entity_fence: Fence,
    pub pose: StampedPose,
    pub yaw: f64,
    pub pitch: f64,
    /// ★ THE UP THIS BODY STANDS ON (ruling V11: up is the server's). The look's yaw turns about it
    /// and the pitch tilts against its horizon (`kinematics::orient_in_frame`). Today it is the up
    /// the stand was BORN with — the frame's `+Y` in open space, the radial a planet spawn states —
    /// until the realm's gravity function states it per tick (`D-TERRAIN-4`). MEASURED 2026-09-09:
    /// the look rebuilt the orientation about the frame's `+Y` on every datagram, so a stand on a
    /// planet rolled 26° the moment the first (zero) look arrived, and every picture's horizon
    /// tilted with it.
    pub up: DVec3,
    pub last_applied_seq: Option<u64>,
    /// ★ THE FIGURE THIS OCCUPANT DRAWS AS (foundation slice 2): its extent in metres, a fact about
    /// what it IS, per entity — as a hull states its rating. A shard's interest reach reads it
    /// through the same rule a realm's reach uses (`visibility_reach_m` at the dot angle). Today every
    /// dot is born with the one figure the renderer draws ([`vd_core::look::OCCUPANT_FIGURE_EXTENT_M`]);
    /// a character with a body states its own.
    pub look_extent_m: f64,
    /// ★ WHERE THE SCAN READ THIS THING LAST, in the frame of its pose, and at which tick (F8-16b, rule 7): the start of the
    /// line that the containment asks about ([`vd_core::geometry::Asked`]). A thing that lands, and one that was carried over a
    /// time that it did not live, begins a new line where it is. Example: a player flies beside a ship. The line of the next
    /// tick begins at the place of this one, seen from where the ship is in this one.
    pub prev_offset: LatticePos,
    pub prev_at: UniverseTick,
    /// ★ AN INPUT BEFORE THE THING'S BYTES (S1.9 part 3, rider (x); the step 1 plan's §3.52): while the destination's slot
    /// waits for the thing's record, the inputs it takes keep their action bits (the latest) and their look (summed)
    /// here; the landing applies them once ([`Dot::adopt_pose`]). `None` on every other dot. ★ Also where a copy of an earlier
    /// stay is here: the record takes its state's place (F8-16a, rule 18).
    pub before_bytes: Option<BeforeBytes>,
    /// ★ THE HAND-OVER THAT PLACED THIS COPY HERE (F7-4, window 1; ruling PH66; the step 1 plan's §3.96 item 3 (a)):
    /// the promote that flipped it or the re-home that landed it sets it; a login and an arrival that waits for its
    /// promote hold `None`. An order of the same hand-over then meets a former destination, never the source, also
    /// after the hand-over's rows left this shard (the journal's life, W ticks). Example: the galaxy's shard took a
    /// player's promote at fence 2 and lost only its acknowledgement; a re-home took the player back to System 7 at
    /// fence 3, and the order comes to the galaxy 300 ticks later. The galaxy's copy knows that this hand-over placed
    /// it, so the galaxy opens no hold and draws no frozen copy of the player at the seam.
    pub placed_by: Option<TransferId>,
}

/// ★ WHAT THE INPUTS BEFORE THE BYTES STATED (S1.9 part 3, rider (x)): the latest action bits and the summed look, rad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeforeBytes {
    /// The action bits of the latest input (`vd_core::controls`).
    pub bits: u32,
    /// The summed look: yaw and pitch, rad.
    pub look: [f64; 2],
}

/// All avatars on this shard, in deterministic session order. The key set IS the
/// shard's held-set for the AUTHORITY-UNIQUE oracle.
/// ★ F7-9 (ruling PH75; the step 1 plan's §3.105): the second field holds the indexes of the book that F7-9 keeps
/// (`stub::waiting`): the copies that wait for the directory and the tombstones.
/// ★ F7-9b (ruling PH76; the step 1 plan's §3.106): the first field is the book's own type, which keeps its index by the
/// thing at each change of its keys (`stub::copy_book`).
#[derive(Resource, Debug, Default)]
pub struct Dots(
    pub crate::stub::CopyBook,
    pub(crate) crate::stub::waiting::CopyIndexes,
);

/// ★ THE MINT OF A LIFE (F8-4; ruling PH63; the step 1 plan's §3.93): the players' ids of one life of a shard. The
/// count starts at the life's draw ([`LifeDraw`](crate::io::LifeDraw)) and adds 1 at each mint, with a wrap at 2^64, so
/// one life mints no id again before 2^64 ids, and two lives of one shard number meet only where their two ranges of
/// counts meet (about (n1 + n2) / 2^64 for two lives that mint n1 and n2 ids). The 24-bit tail comes from the
/// configured seed. The fields are private: only [`EntityMint::new`] builds a mint, so no mint starts without a draw.
///
/// **Example.** System 7's shard restarts with a new draw. The first player that logs in there gets an id that no
/// player of the first life had, so the pilot that flew out to the galaxy keeps the only copy of its own id.
#[derive(Resource, Debug)]
pub struct EntityMint {
    seq: u64,
    rng: SplitMix64,
}

impl EntityMint {
    /// The mint of the life whose draw is `life`; the tails come from the stream of `seed`.
    #[must_use]
    pub fn new(life: crate::io::LifeDraw, seed: u64) -> Self {
        Self {
            seq: life.0,
            rng: SplitMix64::new(seed),
        }
    }
}

/// Why an input was not applied (typed — never a stringly warn-and-drop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscardReason {
    /// Carried a fence below the session's highest-seen (stale gateway — R2 guard).
    StaleFence,
    /// seq at or below the last applied (duplicate or reordered; latest-wins).
    DuplicateSeq,
    /// No avatar for that session on this shard.
    UnknownSession,
    /// The avatar exists but its directory grant is not yet confirmed — it has
    /// no authority to consume input (fence rule 2).
    PendingAuthority,
    /// The avatar is being released (detach received, revoke in flight) — it no
    /// longer consumes input.
    Departing,
    /// The player's record left before it (F8-16a, rule 18): it turned the copy here, and it counts at the next computer.
    HandedOver,
    /// The payload failed to decode.
    MalformedInput,
    /// The payload decoded but carried a non-finite (NaN/Inf) movement/look component —
    /// a forged or corrupt client. Integrating it would PERMANENTLY poison the
    /// authoritative pose (NaN sticks through every later tick), so it is discarded
    /// and counted at the ingress gate (`InputDatagram::is_finite`), mirroring the
    /// client's delivered-pose `sanitized()` chokepoint.
    NonFiniteInput,
}

/// The INPUT-CONSERVATION ground truth: every delivered input lands here, applied or
/// discarded-with-reason. BOUNDED (SCALE-3): a day-long shard run cannot grow this
/// without limit — the windows hold the most recent `capacity` entries and the
/// `*_total` counters are EXACT for metrics. The harness sets a large window so the
/// oracle still sees a whole short run; production sets a small one.
#[derive(Resource, Debug)]
pub struct InputLog {
    applied: VecDeque<(SessionId, u64)>,
    discarded: VecDeque<(SessionId, Option<u64>, DiscardReason)>,
    capacity: usize,
    /// Exact lifetime totals (never lossy — the honest metric).
    pub applied_total: u64,
    pub discarded_total: u64,
    /// Entries evicted from the windows because the consumer fell behind the
    /// `capacity` window (in production nobody drains; counted, never an OOM).
    pub window_evictions: u64,
}

impl InputLog {
    #[must_use]
    pub fn new(capacity: usize) -> InputLog {
        InputLog {
            applied: VecDeque::new(),
            discarded: VecDeque::new(),
            capacity: capacity.max(1),
            applied_total: 0,
            discarded_total: 0,
            window_evictions: 0,
        }
    }

    pub(crate) fn record_applied(&mut self, session: SessionId, seq: u64) {
        self.applied_total += 1;
        if self.applied.len() >= self.capacity {
            self.applied.pop_front();
            self.window_evictions += 1;
        }
        self.applied.push_back((session, seq));
    }

    pub(crate) fn record_discarded(
        &mut self,
        session: SessionId,
        seq: Option<u64>,
        reason: DiscardReason,
    ) {
        self.discarded_total += 1;
        if self.discarded.len() >= self.capacity {
            self.discarded.pop_front();
            self.window_evictions += 1;
        }
        self.discarded.push_back((session, seq, reason));
    }

    /// The applied window, oldest→newest (the oracle's ground truth).
    #[must_use]
    pub fn applied(&self) -> Vec<(SessionId, u64)> {
        self.applied.iter().copied().collect()
    }

    /// The discarded window, oldest→newest.
    #[must_use]
    pub fn discarded(&self) -> Vec<(SessionId, Option<u64>, DiscardReason)> {
        self.discarded.iter().copied().collect()
    }
}

/// Per-shard monotonic snapshot frame counter.
#[derive(Resource, Debug, Default)]
pub struct FrameCounter(pub u64);

/// Mint a fresh avatar id: `{kind, mint_shard, seq, rand24}` — the life's count (it starts at the life's draw and wraps
/// at 2^64, [`EntityMint`]) plus seed-derived entropy; NEVER time-derived (R7).
pub(crate) fn mint_entity(mint: &mut EntityMint, node: NodeId) -> EntityId {
    let seq = mint.seq;
    mint.seq = seq.wrapping_add(1);
    let rand24 = (mint.rng.next_u64() & 0x00FF_FFFF) as u32;
    // NodeIds fit u32 in every real topology; the mask documents the packing.
    let mint_shard = (node.0 & u64::from(u32::MAX)) as u32;
    EntityId::pack(EntityKind::Player, mint_shard, seq, rand24)
}

/// The input path: fence gate → decode → seq gate → integrate. Every outcome lands
/// in the [`InputLog`].
///
/// ★ AN INPUT ACTS IN THE STEP OF ITS OWN TICK (F8-16b, rule 6; [`crate::stub::late_inputs`]): on a computer that is on time
/// that is the step behind this call, so the input acts here. Where this pass takes the universe over more than one tick,
/// or the walker's ground is on its way, the input waits for its step. (Where the thing's own state has not landed, it goes from
/// there into the slot, which keeps it for the landing: [`Dot::hears`].)
///
/// ★ EACH INPUT COUNTS ONCE AT A HAND-OVER (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; FOUND on the real path by
/// M36): a look is a step of the mouse, so one that is lost leaves the player's body beside the player's view.
/// - The player's record holds the inputs up to its own number, and the next computer's slot names it. An input behind the
///   record that comes here turns the copy, which others see and which an abort keeps, and the log says that it counts at the
///   next computer ([`DiscardReason::HandedOver`]).
/// - A record that landed here waits for its promote, and its slot has not come: the older body takes no input any more.
///
/// **Example.** A player flies out of a ship's door, thinks again and flies back in, and turns the mouse all the while. The ship's
/// computer still has the player's older copy. The slot opens on it, the looks wait, and they turn the body that the
/// record brings.
pub(crate) fn apply_input(
    dots: &mut Dots,
    log: &mut InputLog,
    ctx: &crate::stub::GatewayMsgCtx<'_>,
    session: SessionId,
    fence: Fence,
    input_bytes: &[u8],
) {
    let waits_behind_others = dots.0.an_input_waits(&session);
    let Some(dot) = dots.0.get_mut(&session) else {
        log.record_discarded(session, None, DiscardReason::UnknownSession);
        return;
    };
    // A dot may apply input once it is the AUTHORITY for the session's input: either it SIMULATES
    // (`Authority::Owned`) OR a committed transfer-destination input slot (`input_active`, 1c.5 —
    // the gateway opened it only post-directory-commit, so the post-marker cut buffer drains+
    // integrates here even though the dest is still a Ghost; subtlety 4). A purely provisional dot
    // (neither) drops input as PendingAuthority — incl. a RETAINED source Ghost (`simulates()==false`,
    // `input_active==false`), which correctly drops late input (was UnknownSession under the old
    // `dots.remove`; both record `seq=None` so they are INPUT-CONSERVATION-equivalent).
    let lives_here = dot.authority.simulates() & !dot.its_promote_comes();
    if !(lives_here | dot.input_active) {
        log.record_discarded(session, None, DiscardReason::PendingAuthority);
        return;
    }
    if dot.departing {
        log.record_discarded(session, None, DiscardReason::Departing);
        return;
    }
    if fence.is_stale_against(dot.session_fence) {
        log.record_discarded(session, None, DiscardReason::StaleFence);
        return;
    }
    // A higher fence means the gateway re-granted (P3 adoption); track it.
    if fence > dot.session_fence {
        dot.session_fence = fence;
    }
    let Ok(input) = postcard::from_bytes::<InputDatagram>(input_bytes) else {
        log.record_discarded(session, None, DiscardReason::MalformedInput);
        return;
    };
    // The authoritative-ingress finite gate (never trust network input): a NaN/Inf
    // component would integrate into the pose and STICK. Discarded + counted; the seq
    // does NOT advance (the input was never applied — INPUT-CONSERVATION holds).
    if !input.is_finite() {
        log.record_discarded(session, Some(input.seq), DiscardReason::NonFiniteInput);
        return;
    }
    if dot.last_applied_seq.is_some_and(|last| input.seq <= last) {
        log.record_discarded(session, Some(input.seq), DiscardReason::DuplicateSeq);
        return;
    }
    dot.last_applied_seq = Some(input.seq);
    // ★ THE STICK'S INSTANT (F8-6; §3.100 item 4 (a)): this input states both sticks at this shard's own tick.
    dot.stick_at = ctx.clock.local_tick;
    // ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a)): the input came, so the next silence asks at its first
    // renewal beat.
    dot.session_ask_at = TickId(0);
    let is_behind_its_record = crate::stub::kinds::is_handed_over(dot) & !dot.input_active;
    if is_behind_its_record {
        log.record_discarded(session, Some(input.seq), DiscardReason::HandedOver);
    } else {
        log.record_applied(session, input.seq);
    }
    let heard = ctx.clock.universe_tick;
    let steps_later = (ctx.clock.elapsed > 1) | dot.waits_for_ground() | waits_behind_others;
    if steps_later {
        let late = crate::stub::late_inputs::LateInput { input, heard };
        let most = crate::stub::inputs_that_wait(ctx.config);
        dots.0.keep_input(session, late, most);
    } else {
        dot.hears(&input, heard);
    }
}

/// ★ THE STICK'S ACTION BITS ON THE WALKER: the boost (S1.6, decision 4: the legs' run, the suit's boost; latest wins), and
/// the suit's switch (PH27, PH28; the step 1 plan's §3.27 item 3: the parity of the switch key's presses; a changed bit
/// turns the suit's switch over once, latest wins, and the input's seq gate refuses an older datagram).
fn read_bits(walker: &mut crate::stub::walker::Walker, bits: u32) {
    walker.boost = bits & vd_core::controls::mask_of(vd_core::controls::BOOST_INDEX) != 0;
    walker
        .read_switch(bits & vd_core::controls::mask_of(vd_core::controls::SUIT_SWITCH_INDEX) != 0);
}

/// ★ DOES THIS REALM FLY ON AN OCCUPANT'S STICK? (owner ruling 2026-09-01) A hull with engines and a
/// stored body does: an occupant of such a realm is AT THE CONTROLS — its stick becomes the realm's
/// push — and its own body does not also walk. Stated as a CAPABILITY plus a stored body, never as a
/// test of what kind of realm this is (HR3/SL4).
///
/// MEASURED, and it is why the rule exists: with both live, one key walked the body 568 m in 3 s while
/// the same key burned the hull 96 km the other way — the player walked out of their own ship. A SEAT
/// replaces this: sitting names ONE pilot and parks ONE body, and a passenger keeps their legs. A seat
/// needs blocks; until then every occupant of a flying hull is at the controls, the same interim rule
/// the drive producer already uses to pick the stick.
pub(crate) fn flies_on_a_stick(
    identity: &crate::runtime::NodeIdentity,
    own_body: &crate::stub::drive::OwnBody,
) -> bool {
    match identity.kind {
        crate::capability::NodeKind::Shard(profile) => {
            profile.self_driven() && own_body.0.is_some()
        }
        _ => false,
    }
}

/// ★ ONE LOOK (`look`: yaw and pitch, rad): it turns the facing at once ([`face`]), and while the walker's next step takes
/// the realm's up it is also summed for that step, with the facing before it (S1.9 part 3, rider (t); the step 1 plan's
/// §3.52). The one path of an input's look and of a look kept from before the bytes (rider (x)).
///
/// **Example.** A player steps off a hull's tilted deck into the home planet's realm and moves the mouse 10° right before
/// the planet's shard steps it: the facing turns 10° about the deck's up now, and the first step turns it 10° about the
/// planet's up.
pub(crate) fn apply_look(dot: &mut Dot, look: [f64; 2]) {
    if let Some(walker) = dot.walker.as_mut() {
        walker.note_look(dot.pose.orient, look);
    }
    face(dot, look);
}

/// The look turns the body: the facing half of the old integrator, split out so a pilot — who does
/// not walk — still turns (owner, 2026-09-02: *"when we turn the camera around, we turn the observer"*).
fn face(dot: &mut Dot, look: [f64; 2]) {
    dot.yaw += look[0];
    // Pitch is CLAMPED to the valid look range (WB-1): unbounded accumulation would wrap
    // past the ±π/2 gimbal pole and silently corrupt authoritative orientation. Yaw wraps
    // freely (no pole). ONE shared bound (`vd_core::kinematics::PITCH_LIMIT`).
    dot.pitch = kinematics::clamp_pitch(dot.pitch + look[1]);
    dot.orient_from_angles();
}

impl Dot {
    /// ★ F7-9 (ruling PH75; the step 1 plan's §3.105 fact (b)): whether this copy waits for the directory, before its
    /// grant (a login's copy, an input slot) or before its revoke (a departing copy). The predicate of the asks of
    /// `realm_head::pending_grant_op`.
    pub(crate) fn waits_for_directory(&self) -> bool {
        !self.granted | self.departing
    }

    /// ★ Whether this is the copy of a login that ended before the directory's answer (F8-16c, rule B-16; ruling PH83; the
    /// step 1 plan's §3.125): it asked for its player's record, so it stays until that record is given back, and it never
    /// becomes the player.
    ///
    /// **Example.** A player clicks Play and closes the window in the same second.
    pub(crate) fn ended_before_its_grant(&self) -> bool {
        self.departing & !self.granted
    }

    /// ★ Whether this copy departs and knows the record that it gives back (rule B-16): a copy that held its grant, or a login
    /// that ended before it and has heard its record's fence since ([`super::session::ended_login_hears`]).
    pub(crate) fn gives_its_record_back(&self) -> bool {
        self.departing & (self.granted | (self.entity_fence != Fence::GENESIS))
    }

    /// ★ THE WORD OF THE SLOT (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18): the gateway says that the
    /// directory gave the player to this shard, and that the player's record holds the inputs up to `resume`. Whether the
    /// slot opens: the thing comes, and the word is newer than the slot that is open here. An open slot counts from
    /// `resume` on, whatever number an earlier stay left here: the number belongs to the state that comes.
    ///
    /// The thing comes where
    /// - no copy here holds it: a fresh slot, or a copy of an earlier stay;
    /// - its record landed here already ([`Dot::its_promote_comes`]);
    /// - this one computer has both realms, and the thing's own record left it: the word names that record's number, or a
    ///   higher one. A word of an older hand-over, which a line brought again, names a lower one.
    ///
    /// On a body that lives here the word opens nothing (a re-home's slot, [`super::session`]); one that has counted no
    /// input yet counts from `resume` on, for example behind a promote that came before its slot.
    pub(crate) fn opens_its_slot(&mut self, resume: u64) -> bool {
        let left = self.walker.and_then(|walker| walker.hands_over);
        let comes_back = left.is_some_and(|hands| hands.heard() <= Some(resume));
        let comes = !self.authority.holds() | self.its_promote_comes() | comes_back;
        let is_newer = !self.input_active | (self.last_applied_seq <= Some(resume));
        let opens = comes & is_newer;
        if opens {
            self.input_active = true;
            self.before_bytes = None;
            self.last_applied_seq = Some(resume);
        } else {
            let _ = self.last_applied_seq.get_or_insert(resume);
        }
        opens
    }

    /// ★ ITS SLOT CLOSES (F8-16a, rule 18): the promote or a re-home made the copy the owner, or an order of a newer holder said
    /// that the thing went elsewhere, and then nothing that waited here may turn the next record that lands.
    pub(crate) fn closes_its_slot(&mut self) {
        self.input_active = false;
        self.before_bytes = None;
    }

    /// ★ WHETHER THE DIRECTORY GAVE THE THING TO THIS SHARD at a newer fence than this copy holds it, so the promote comes
    /// (F8-16a, rule 18): a granted slot, or a copy on which the thing's record landed.
    pub(crate) fn its_promote_comes(&self) -> bool {
        self.authority.fence() < self.entity_fence
    }

    /// ★ WHETHER ITS SLOT IS OPEN AND THE THING'S RECORD HAS NOT LANDED (F8-16a, rule 18): the slot holds no state, or the state
    /// of an earlier stay, or the state that left this very computer with its record. The record takes that state's place,
    /// so an input that turned it now would be lost.
    pub(crate) fn waits_for_its_record(&self) -> bool {
        let is_of_an_earlier_stay = self.entity_fence < self.authority.fence();
        let left = crate::stub::kinds::is_handed_over(self);
        self.input_active & (!self.landed() | is_of_an_earlier_stay | left)
    }

    /// ★ WHAT AN INPUT DOES TO THIS COPY, in the step that ends at the tick `said` (F8-16b, rule 6): its look, its stick and
    /// its keys.
    pub(crate) fn hears(&mut self, input: &InputDatagram, said: UniverseTick) {
        let look = [f64::from(input.look[0]), f64::from(input.look[1])];
        // ★ AN INPUT BEFORE THE THING'S BYTES (PH33; the step 1 plan's §3.33 item 2, as S1.9 part 3's rider (x) amends it,
        // §3.52; F8-16a, rule 18): the state it would set is the thing's own, and it has not landed yet. So the slot keeps the
        // input's action bits (the latest) and its look (summed), and the landing applies them once.
        if self.waits_for_its_record() {
            let kept = self.before_bytes.get_or_insert(BeforeBytes {
                bits: 0,
                look: [0.0, 0.0],
            });
            kept.bits = input.action_bits;
            kept.look = [kept.look[0] + look[0], kept.look[1] + look[1]];
            return;
        }
        // ★ THE LOOK TURNS THE BODY, WHOEVER HOLDS THE STICK (owner, 2026-09-02). A pilot's facing is
        // the direction the hull pushes (see `stick_from_input`), so the look must reach it; on foot it
        // is the heading the feet follow, exactly as before (`face` then `walk` is the old integrator's
        // own order, so a walker is byte-identical).
        apply_look(self, look);
        // The pilot's own frame stick, kept for the realm's drive producer. Built here, once, AFTER the
        // facing moved, so the push follows where the pilot looks this very tick.
        self.last_stick = Some(stick_from_input(input, self.pose.orient));
        // ★ THE BODY FOLLOWS THE HELD STICK, ONE STEP A TICK (2026-10-01; since S1.6 by the law,
        // `stub::walker::step_walkers`): the input states what the player holds; the shard's own tick moves the body.
        self.walk_stick = Some(input.movement);
        self.stick_said = said;
        if let Some(walker) = self.walker.as_mut() {
            // ★ THE ARRIVAL'S HOLD ENDS AT ITS FIRST STICK (S1.9 part 1, the hold rule; the step 1 plan's §3.29 item 2).
            walker.arrives = None;
            read_bits(walker, input.action_bits);
        }
    }

    /// Each input of `said` acts, in the order in which the client said them: this copy takes no step that they wait for.
    pub(crate) fn hears_all(&mut self, said: crate::stub::late_inputs::InTheirTicks) {
        for (at, late) in said {
            self.hears(&late.input, at);
        }
    }

    /// ★ WHETHER THIS DOT'S STICKS ARE HELD (F8-6, ruling PH70; the step 1 plan's §3.100 item 4 (c)): the newest input set
    /// them at most `life` ticks before now, on this shard's own clock ([`Dot::stick_is_heard`]), ★ and on the universe's
    /// (F8-16b, rule 6). `now` is the local tick, and the tick of the universe at which the reader's step ends.
    pub(crate) fn stick_is_held(&self, now: (TickId, UniverseTick), life: u64) -> bool {
        self.stick_is_heard(now.0, life) & (now.1.0.saturating_sub(self.stick_said.0) <= life)
    }

    /// Whether an input came at most `life` ticks before the local tick `now`, on this shard's own clock
    /// ([`crate::stub::ttl_alive`]).
    pub(crate) fn stick_is_heard(&self, now: TickId, life: u64) -> bool {
        crate::stub::ttl_alive(self.stick_at, now, life)
    }

    /// ★ WHETHER IT WAITS FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122): its walker took no step at the
    /// last pass here, because the finer ground under it is on its way from the realm's own store. Its place speaks at
    /// its own stamp's tick, so nothing dates it anew and no scan reads it until it steps. Example: a player steps off
    /// a parked hull at tick 100 beside a tile that was let go; the tile is back at tick 102, and the frames of 100
    /// and 101 carry the player's place of tick 99 as the place of tick 99.
    pub(crate) fn waits_for_ground(&self) -> bool {
        self.walker.is_some_and(|walker| walker.waited.is_some())
    }

    /// ★ ITS REALM PAUSES, SO ITS WAIT FOR ITS GROUND ENDS (F8-15d, rule W; F8-3: nothing catches up a pause): its next
    /// step here is the one step of its tick, from where it stands. Example: a player waits two ticks for the ground
    /// under them, and the home planet's computer loses the orchestrator; when the player's own head comes back, the
    /// player goes on from where they stood.
    pub(crate) fn ends_its_wait(&mut self) {
        self.walker = self.walker.map(|walker| Walker {
            waited: None,
            ..walker
        });
    }

    /// ★ PAST ITS WINDOW A THING THAT HANDS OVER STANDS AT THE SEAM (F8-16a; the step 1 plan's §3.124 item 4): at the tick
    /// `now` it is where its window ended, at rest in the frame of the realm at the seam
    /// ([`crate::stub::HandsOver::stand`]). A thing that hands nothing over stays as it is.
    ///
    /// **Example.** A player floats toward a planet that flies at 30 km/s, and the line to the planet's computer is cut.
    /// After one window the player stands beside the planet's edge, and System 7 carries the player with the planet.
    ///
    /// ★ What the player looks at meanwhile is kept for the moment in which the thing goes on here (rule 18; FOUND by a gate).
    pub(crate) fn stands_at_the_seam(&mut self, placements: &PlacementLedger, now: UniverseTick) {
        let motion = (self.pose, DVec3::ZERO);
        let stands = self.walker.as_mut().and_then(|walker| {
            let (pose, _) = walker.hands_over.as_mut()?.stand(motion, placements, now);
            walker.takes_up = true;
            Some(pose)
        });
        if let Some(pose) = stands {
            self.stays_in(pose);
        }
    }

    /// ★ A THING THAT STANDS AT A SEAM TAKES UP ITS OWN MOTION AGAIN (F8-16a; §3.124 item 4), at the place where it stands:
    /// its record leaves once more, or its hand-over ended here. Its next step here reads the realm's up again. A thing
    /// that does not stand keeps its motion bit for bit. ★ What the player looked at while it stood turns it now. (Before, a
    /// look in the tick of an abort was lost, and the body faced beside the view.)
    pub(crate) fn takes_up_its_motion(&mut self, placements: &PlacementLedger) {
        let own = self
            .walker
            .and_then(|walker| walker.hands_over)
            .and_then(|hands| hands.own_motion(&self.pose, placements));
        if let Some((pose, _)) = own {
            self.stays_in(pose);
            let looked = self.walker.as_mut().and_then(|walker| walker.looked.take());
            if let Some(looked) = looked {
                apply_look(self, [looked.yaw, looked.pitch]);
            }
        }
    }

    /// ★ ITS HAND-OVER ENDED HERE (S1.9 part 1; F8-16a): an abort gave the thing back, or its crossing is gone. It goes on
    /// by its own push, with its own motion.
    ///
    /// **Example.** A player cruises at 15 m/s out of the planet's realm, and the hand-over is aborted after four seconds.
    /// The player stood beside the planet for the last second of them; now the suit cruises on at 15 m/s from there.
    pub(crate) fn ends_its_hand_over(&mut self, placements: &PlacementLedger) {
        self.takes_up_its_motion(placements);
        self.walker = self.walker.map(|walker| Walker {
            hands_over: None,
            ..walker
        });
    }

    /// ★ THE WALKER'S STICK AT `now` (F8-6; §3.100 item 4 (c)): as the newest input stated it while it is
    /// held, RELEASED (no push on any axis) past its life, and `None` before any input. The realm's law steps a released
    /// walker as it steps a still stick: its legs stand, its suit holds it, or it falls with the switch off. Example: a
    /// player holds `W` and the link to the planet's shard stops; past the stick's life the player stands.
    pub(crate) fn walk_stick_at(&self, now: (TickId, UniverseTick), life: u64) -> Option<[f32; 3]> {
        let held = self.stick_is_held(now, life);
        self.walk_stick
            .map(|movement| if held { movement } else { [0.0; 3] })
    }

    /// ★ WHETHER THIS BODY STANDS AT THE CONTROLS of a realm that flies on a stick (F8-16a, rule 4; the seat's interim; FOUND
    /// by M35): it is this shard's own, and its way in is over. Whoever is on the way in pushes nothing.
    ///
    /// **Example.** A pilot dives into their ship with `W` pressed, and the ship starts when the pilot stands in it. Before, it
    /// started while the pilot's record was on its way: the old picture showed the ship leave from under them.
    pub(crate) fn stands_at_the_controls(&self) -> bool {
        let comes_in = |walker: Walker| walker.catches_up | walker.flies_until.is_some();
        self.authority.simulates() && self.walker.is_some_and(|walker| !comes_in(walker))
    }

    /// ★ THE PILOT'S PUSH AND TURN AT `now` (F8-6; §3.100 item 4 (c)): as stated while held, RELEASED (a
    /// push and a turn of nought) past its life, and `None` before any input. The realm states the push of nought to its
    /// parent at once, and the hull coasts. Example: a pilot holds full thrust and the gateway's link to the ship's shard
    /// stops; past the stick's life the ship pushes no more.
    pub(crate) fn pilot_stick_at(
        &self,
        now: (TickId, UniverseTick),
        life: u64,
    ) -> Option<(DVec3, [f32; 3])> {
        let held = self.stick_is_held(now, life);
        self.last_stick
            .map(|stick| if held { stick } else { (DVec3::ZERO, [0.0; 3]) })
    }

    /// ★ WHETHER THIS BODY HAS A CLIENT (F4, ruling PH50; the step 1 plan's §3.77 item 6). A re-home can land a player at a
    /// shard that held nothing of it, before any gateway names the player's session there. Such a body stands with the
    /// orchestrator in the gateway's place until the player's input slot joins it (`session::adopt_input_slot`). Until
    /// then the shard says no word for it, and it asks for no crossing.
    ///
    /// **Example.** The galaxy's shard dies, and a player comes back to System 7, which runs on a new shard. For one tick
    /// the body stands there with no client. Then the slot comes, and the player's stick reaches it.
    pub(crate) fn has_client(&self, orchestrator: NodeId) -> bool {
        self.gateway != orchestrator
    }

    /// ★ WHETHER THIS COPY RENEWS ITS LEASE (F7-4; ruling PH66; the step 1 plan's §3.96 item 3 (d)): a granted copy
    /// renews its recorded fence (`entity_fence`), except a ghost of a holder at a newer fence: the directory gave that
    /// lease to another holder, so the renewal would only be refused. Monomorphic (HR5). Example: the galaxy's copy of
    /// a player became a ghost at fence 3 when System 7 took the player; it renews no lease at fence 2 any more.
    pub(crate) fn renews_its_lease(&self) -> bool {
        self.authority.simulates() | (self.authority.fence() <= self.entity_fence)
    }

    fn orient_from_angles(&mut self) {
        self.pose.orient = kinematics::orient_in_frame(self.up, self.yaw, self.pitch);
    }

    /// The body stands in `pose`, whole: the up and the look's angles are the ones that its facing gives, so the next look
    /// turns it from there (the two stores of one truth, [`Dot::adopt_pose`]).
    fn stand_in(&mut self, pose: StampedPose) {
        self.stand_upright(pose, pose.orient * DVec3::Y);
    }

    /// The body stands in `pose` with its head toward `up`.
    fn stand_upright(&mut self, pose: StampedPose, up: DVec3) {
        (self.pose, self.up) = (pose, up);
        (self.yaw, self.pitch) = kinematics::yaw_pitch_in_frame(up, pose.orient);
    }

    /// ★ A BODY THAT STAYS IN ITS REALM STANDS IN ANOTHER POSE, AND ITS UP GOES WITH IT (F8-16a, the step 1 plan's §3.124 item
    /// 3b, rule 18; FOUND by reading): the up lies to the body as it did before. A facing alone does not say the up, because
    /// the look's pitch is in it. Example: a player looks 40° down while their hand-over out of a ship waits at the door, and
    /// it ends there. The deck is level under them, as it was; before, it stood 40° askew.
    fn stays_in(&mut self, pose: StampedPose) {
        let up = pose.orient * (self.pose.orient.inverse() * self.up);
        self.stand_upright(pose, up.normalize());
    }

    /// ★ AN ARRIVING POSE IS ADOPTED WHOLE (2026-09-14, the boarding measurement). The pose's
    /// orientation and the look's angle pair are TWO STORES OF ONE TRUTH: [`face`] rebuilds the
    /// orientation from `up`, `yaw` and `pitch` on every input datagram, so a site that writes the
    /// pose alone has the facing thrown away by the next tick's look — the body snaps to the
    /// destination frame's default heading while the pilot's camera keeps the heading it had.
    ///
    /// MEASURED at a boarding: the pilot walks aboard a berthed hull facing yaw 3.0105 and the
    /// camera takes yaw −0.0 / pitch 0.0 at the scene swap, because the crossing stored the
    /// converted pose on a Ghost minted with a zero pair. The re-home arm already derived the pair
    /// (2026-08-21, the owner flying: *"the direction I look and the direction W moves me are not
    /// aligned"*); this is that same rule, in ONE place both arms call.
    ///
    /// `up` starts as the pose's own up and the pair is derived from the converted orientation; the
    /// walker's first step here then takes THIS realm's up at the arrival point and keeps the look on
    /// it (S1.9 part 2, the step 1 plan's §3.31 item 2: an up from the realm left behind is not this
    /// realm's level; ★ where nothing pulls it is the deck's up, F8-16a, §3.124 item 3b, rule 18). The swept prior is re-seeded at the arrival point (an arrival is a
    /// discontinuity, not a movement). The occupant's own state comes with its bytes, not here: it
    /// lands first (`stub::kinds::Restored::land_on`), and this write makes it an arrival.
    ///
    /// **Example.** A player steps off a hull's tilted deck into the home planet's realm, looking 0.4
    /// rad down. The first step on the planet's shard turns the player's up to the planet's level and
    /// keeps the look 0.4 rad down from that level.
    pub(crate) fn adopt_pose(&mut self, pose: StampedPose) {
        self.stand_in(pose);
        (self.prev_offset, self.prev_at) = (pose.pos, pose.universe_tick);
        // A stick held before the arrival is a statement about the realm left behind.
        self.walk_stick = None;
        // The suit keeps its switch and the parity crosses with the records (§3.31 item 4); the boost held in the realm left
        // behind is dropped. ★ The walker holds its speed until its first stick here, its first step here steps the gap
        // (S1.9 part 1, §3.29), and it takes this realm's up (S1.9 part 2, §3.31 item 2). An occupant whose own state has
        // not landed has nothing to arrive (PH33).
        // ★ THE INPUT BEFORE THE BYTES, ONCE (S1.9 part 3, rider (x); the step 1 plan's §3.52): the kept look turns the
        // arriving facing about its own up, as a look after the landing does, and it is summed for the step that takes this
        // realm's up; the kept bits set the boost and read the switch's parity once. The stick is not kept: the arrival
        // holds its speed until its first stick here.
        let Some(walker) = self.walker.as_mut() else {
            return;
        };
        walker.arrive(pose.universe_tick);
        let Some(kept) = self.before_bytes.take() else {
            return;
        };
        read_bits(walker, kept.bits);
        // A look of nought turns nothing, so the arriving facing keeps its bits.
        if kept.look != [0.0, 0.0] {
            apply_look(self, kept.look);
        }
    }

    /// ★ AN ARRIVING POSE WITH THE BODY'S MOTION (F8-16a; the step 1 plan's §3.124 item 4): [`Dot::adopt_pose`], and
    /// `went_on` is how the body went on since its record ([`crate::stub::handed::Handed::went_on_in`]).
    pub(crate) fn adopt_motion(&mut self, pose: StampedPose, went_on: WentOn) {
        self.adopt_pose(pose);
        self.went_on(went_on);
    }

    /// The body went on so since its record.
    fn went_on(&mut self, went_on: WentOn) {
        if let Some(walker) = self.walker.as_mut() {
            walker.went_on = went_on;
        }
    }

    /// ★ AN ARRIVAL IS PLACED ONCE MORE (F8-16a; the step 1 plan's §3.124 item 4; [`crate::stub::placed_again`]): the word
    /// that gives the thing to this realm came later than the realm's window, so `pose` takes the place of the pose that
    /// it landed with, and `went_on` of its motion. What the player looked at since the landing turns the new facing as it
    /// turned the older one.
    ///
    /// **Example.** A player's record out of the planet waits in System 7 for five seconds, and the player looks 10° to
    /// the right in that time. The player stands beside the planet of one window ago, and looks 10° to the right there.
    pub(crate) fn arrives_again(&mut self, pose: StampedPose, went_on: WentOn) {
        self.stand_in(pose);
        self.went_on(went_on);
        let looked = self.walker.as_mut().and_then(|walker| {
            walker.arrives = walker.arrives.map(|_| pose.universe_tick);
            walker.looked.take()
        });
        if let Some(looked) = looked {
            apply_look(self, [looked.yaw, looked.pitch]);
        }
    }

    /// ★ WHETHER THE THING'S OWN STATE HAS LANDED HERE (PH33; the step 1 plan's §3.33 item 2): from its login, a
    /// crossing's bytes or a re-home's bytes. A destination's input slot holds none until the bytes land.
    #[must_use]
    pub(crate) fn landed(&self) -> bool {
        self.walker.is_some()
    }
}

/// The tests' two reads of a thing's own state (PH33: `None` until its bytes land). A test that reads them knows its
/// thing landed; one whose thing has not landed fails loudly here.
#[cfg(test)]
impl Dot {
    /// The thing's own state, a copy.
    pub(crate) fn walker(&self) -> crate::stub::walker::Walker {
        self.walker.expect("the thing's own state has landed")
    }

    /// The thing's own state, to change.
    pub(crate) fn walker_mut(&mut self) -> &mut crate::stub::walker::Walker {
        self.walker
            .as_mut()
            .expect("the thing's own state has landed")
    }
}

/// ★ THE KEYS BECOME THE STICK, AND THE PUSH FOLLOWS THE PILOT'S FACING (owner, 2026-09-02).
///
/// `W`/`S` push along where the pilot LOOKS, `Space`/`Ctrl` along the facing's up; `A`/`D` TURN the
/// hull's nose, `E`/`Q` raise and lower it. The pilot's facing lives in the hull's own frame, so
/// when the keys swing the nose the pilot and the view swing with it, and looking and moving never
/// come apart — the same rule the feet obey on foot. Before this the push rode the NOSE whatever the
/// pilot looked at: a pilot who walked in looking along x left at ninety degrees to their view
/// (owner: *"the direction of the movement suddenly changes after rehome, and obviously the
/// controls are pointing in wrong directions all the time"*). The nose no longer states the flight
/// direction; a hull with real thrusters and a seat replaces all of this.
///
/// The turn is MOVEMENT-SHAPED, because [`drive_from_stick`](super::drive::drive_from_stick) reads
/// it through the same map as a push: `[a, b, c]` becomes the own-frame vector `(b, c, -a)`. So
/// `[0, pitch, yaw]` is a turn about the hull's right axis (pitch, nose up positive) and about its up
/// axis (yaw, nose left positive), and roll — the first slot — has no key yet. `D` is a turn to the
/// RIGHT, which is a NEGATIVE rotation about up, hence the minus on the strafe axis. The strafe axis
/// arrives at full magnitude (the window scales only the push axes by the throttle), so a turn runs
/// at the rated rate for exactly as long as the key is held.
///
/// Example: the pilot looks along the hull's x and holds `W`. The push is `facing × (0, 0, -1)`,
/// which is x: the hull flies where they look. They hold `D` too: turn `[0, 0, -1]`, the nose and
/// the pilot swing right together, and the push swings with the facing.
pub(crate) fn stick_from_input(
    input: &InputDatagram,
    facing: glam::DQuat,
) -> (glam::DVec3, [f32; 3]) {
    use vd_core::controls::{PILOT_PITCH_DOWN_INDEX, PILOT_PITCH_UP_INDEX, mask_of};
    let held = |index: u32| f32::from(input.action_bits & mask_of(index) != 0);
    let pitch = held(PILOT_PITCH_UP_INDEX) - held(PILOT_PITCH_DOWN_INDEX);
    let yaw = -input.movement[1];
    let push =
        facing * kinematics::local_axes_from_movement([input.movement[0], 0.0, input.movement[2]]);
    (push, [0.0, pitch, yaw])
}

#[cfg(test)]
mod stick_tests {
    use super::stick_from_input;
    use super::{Dot, face};
    use crate::authority::Authority;
    use vd_core::controls::{PILOT_PITCH_DOWN_INDEX, PILOT_PITCH_UP_INDEX, mask_of};
    use vd_core::glam::{DQuat, DVec3};
    use vd_core::kinematics;
    use vd_core::pose::{FrameRef, LatticePos, StampedPose};
    use vd_core::{AccountId, EntityId, Fence, NodeId};
    use vd_wire::channels::InputDatagram;

    fn input(movement: [f32; 3], look: [f32; 2], action_bits: u32) -> InputDatagram {
        InputDatagram {
            seq: 1,
            is_cut_marker: false,
            client_tick: vd_core::ids::TickId(1),
            movement,
            look,
            action_bits,
        }
    }

    fn close(a: DVec3, b: DVec3) -> bool {
        (a - b).length() < 1.0e-9
    }

    #[test]
    fn the_push_axes_follow_the_facing_and_the_strafe_axis_becomes_a_turn() {
        // Facing straight ahead: forward is -z, up is +y; right (D) is a negative yaw.
        let (push, turn) =
            stick_from_input(&input([0.5, 1.0, 0.25], [0.0, 0.0], 0), DQuat::IDENTITY);
        assert!(close(push, DVec3::new(0.0, 0.25, -0.5)), "{push:?}");
        assert_eq!(turn, [0.0, 0.0, -1.0]);
        // A (left) is a positive yaw.
        let (_, turn) = stick_from_input(&input([0.0, -1.0, 0.0], [0.0, 0.0], 0), DQuat::IDENTITY);
        assert_eq!(turn, [0.0, 0.0, 1.0]);
        // Facing a quarter turn left about up: forward is now -x, and the push goes there.
        let left = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        let (push, _) = stick_from_input(&input([1.0, 0.0, 0.0], [0.0, 0.0], 0), left);
        assert!(close(push, DVec3::new(-1.0, 0.0, 0.0)), "{push:?}");
    }

    #[test]
    fn a_stand_born_on_a_planet_keeps_its_up_through_a_look() {
        // A dot born with a tilted up (a planet's radial), its nose 8° below that horizon.
        let up = DVec3::new(-0.507, 0.860, 0.005).normalize();
        let pitch = -0.14;
        let born = kinematics::orient_in_frame(up, 0.7, pitch);
        let mut pose = StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 7 },
            DVec3::new(1.0, 2.0, 3.0),
            vd_core::UniverseTick(1),
        );
        pose.orient = born;
        let (yaw, pitch_born) = kinematics::yaw_pitch_in_frame(up, born);
        let mut dot = Dot {
            last_stick: None,
            walk_stick: None,
            stick_at: vd_core::TickId(0),
            stick_said: vd_core::UniverseTick(0),
            session_ask_at: vd_core::TickId(0),
            walker: Some(crate::stub::walker::Walker {
                body: vd_core::occupant::HUMAN_BODY,
                suit: Some(vd_core::occupant::Suit::worn(vd_core::occupant::EVA_SUIT)),
                fires: false,
                boost: false,
                switch_seen: None,
                waits: false,
                hands_over: None,
                arrives: None,
                catches_up: false,
                went_on: crate::stub::WentOn::NOWHERE,
                flies_until: None,
                waited: None,
                takes_up: false,
                window_travel_m: None,
                looked: None,
                pressed_early: false,
            }),
            entity: EntityId::pack(vd_core::entity_kind::EntityKind::Player, 1, 1, 1),
            account: AccountId(1),
            session_fence: Fence(1),
            gateway: NodeId(2),
            granted: true,
            input_active: false,
            adopting: false,
            authority: Authority::Ghost {
                source_fence: Fence::GENESIS,
                since_tick: vd_core::ids::TickId(0),
            },
            departing: false,
            entity_fence: Fence(1),
            pose,
            yaw,
            pitch: pitch_born,
            up,
            last_applied_seq: None,
            look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
            prev_offset: LatticePos::ORIGIN,
            prev_at: vd_core::UniverseTick(0),
            before_bytes: None,
            placed_by: None,
        };
        // A zero look leaves the stand where it was born: no roll appears, the nose stays 8° down.
        face(&mut dot, [0.0, 0.0]);
        let nose = dot.pose.orient * DVec3::NEG_Z;
        let nose_up = nose.dot(up);
        assert!((nose_up - pitch.sin()).abs() < 1e-9, "{nose_up}");
        assert!(
            (dot.pose.orient * DVec3::X).dot(up).abs() < 1e-9,
            "no roll: the right axis lies in the stand's horizon"
        );
        // A yaw turns about the stand's up: the pitch against its horizon is unchanged.
        face(&mut dot, [0.5, 0.0]);
        let nose = dot.pose.orient * DVec3::NEG_Z;
        assert!((nose.dot(up) - pitch.sin()).abs() < 1e-9);
        assert!((dot.pose.orient * DVec3::X).dot(up).abs() < 1e-9);
        // In open space the up is the frame's +Y and the orientation is the canonical one, exactly.
        dot.up = DVec3::Y;
        dot.yaw = 1.2;
        dot.pitch = 0.3;
        face(&mut dot, [0.0, 0.0]);
        assert_eq!(dot.pose.orient, kinematics::orient_from_yaw_pitch(1.2, 0.3));
    }

    #[test]
    fn the_pitch_keys_raise_and_lower_the_nose_and_cancel_together() {
        let up = mask_of(PILOT_PITCH_UP_INDEX);
        let down = mask_of(PILOT_PITCH_DOWN_INDEX);
        let id = DQuat::IDENTITY;
        assert_eq!(
            stick_from_input(&input([0.0; 3], [0.0; 2], up), id).1,
            [0.0, 1.0, 0.0]
        );
        assert_eq!(
            stick_from_input(&input([0.0; 3], [0.0; 2], down), id).1,
            [0.0, -1.0, 0.0]
        );
        assert_eq!(
            stick_from_input(&input([0.0; 3], [0.0; 2], up | down), id).1,
            [0.0; 3]
        );
        // A bit the pilot does not use is nobody's turn.
        assert_eq!(
            stick_from_input(&input([0.0; 3], [0.0; 2], 1 << 7), id).1,
            [0.0; 3]
        );
    }

    #[test]
    fn the_mouse_turns_no_hull_by_itself() {
        // The look reaches the stick only through the facing, which `face` moves; the stick reads none of it.
        let (push, turn) = stick_from_input(&input([0.0; 3], [0.7, -0.3], 0), DQuat::IDENTITY);
        assert_eq!(push, DVec3::ZERO);
        assert_eq!(turn, [0.0; 3]);
    }
}
