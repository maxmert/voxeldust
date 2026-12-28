//! Game-time-indexed interpolation — the no-prediction render primitive.
//!
//! `lerp_at_game_time` is ported verbatim (with its tests) from the legacy client
//! (`client/src/shard/temporal_interp.rs`): given two snapshots and a target
//! game-time it returns the blended value WITHIN the window and clamps to an
//! endpoint outside it — it NEVER extrapolates. [`EntityTrack`] is the legacy
//! `ShipPoseTrack` re-keyed onto the analytic `universe_tick` timeline and feeding
//! [`StampedPose`] snapshots; one track per `(SubId, EntityId)` lives in the view.
//!
//! No-prediction is structural here: the render sample is a [`RenderPose`] with NO
//! velocity field, and nothing on this path reads `StampedPose::vel` or calls
//! `advanced_ballistic`. A stalled entity FREEZES at its last delivered pose
//! (the clamp), it does not coast.

use glam::{DQuat, DVec3, I64Vec3};
use vd_core::UniverseTick;
use vd_core::pose::{FrameRef, StampedPose, Tier};

use crate::tick_to_f64;

/// THE ONE PLACE IN THE CLIENT WHERE A LABEL BECOMES A UNIT — and it reads a label the SHIPPER
/// attached to the very value it describes, which is the whole difference between being told and
/// guessing.
///
/// A `LatticePos` counts its integer cell in a unit that depends on the tier of the space the value is
/// measured in: millimetre-ish quanta inside a star system, light-years out at galaxy scale. Get that
/// wrong by one tier and every cell is off by a factor of 10^19 — which is why the client must never
/// pick it. `StampedPose::frame` is the sender's statement of the space its `pos` is measured in: the
/// emitting shard labels its own rows with its own frame, and every relay hop that restates a value
/// re-labels it in the same operation (`vd_core::frame::transfer_frame` writes `frame: to` and routes
/// the cell through `LatticePos::convert_tier`).
///
/// ★ BE PRECISE ABOUT WHAT IS SHIPPED, because this doc used to overstate it and the next reader would
/// have concluded the unit was already safe. **The FRAME NAME ships. The UNIT does not.** It is a
/// compile-time table on the RECEIVER (`FrameRef::tier`, one line below). Two builds whose tables
/// disagree would read one another's rows under different units and be wrong by the ratio between
/// them, with nothing to notice it — which is exactly why slice S3 put the unit into the HANDSHAKE and
/// refuses a peer whose table differs (`vd_wire::version::ProtoVersion::coordinate_generation`). The
/// safety here comes from that refusal, not from this lookup.
///
/// It is called at exactly three ingress points — [`EntityTrack::observe`] (are two delivered poses
/// even commensurable?), [`EntityTrack::sample`] and [`EntityTrack::current_render_pose`] (stamp the
/// unit onto the [`RenderPose`] that carries the value onward). Everything downstream — `world_pos`,
/// `RealmBox::draw_center`, the capture camera, the containment verdicts, the HR6 diagnosis rows —
/// multiplies by the unit it was HANDED and never looks a frame up again.
#[must_use]
pub fn stated_tier(frame: FrameRef) -> Tier {
    frame.tier()
}

/// Linear interpolation between two value snapshots indexed on the
/// server-authoritative analytic clock. Returns `current` at/after the window or
/// when the window is degenerate, `prev` at/before it, and the blend between.
/// NEVER extrapolates. `lerp_fn` is called at most once and only on the blend
/// branch (so `slerp` pays its cost only when actually interpolating).
#[inline]
pub fn lerp_at_game_time<T, F>(
    prev: T,
    prev_time: f64,
    current: T,
    current_time: f64,
    target: f64,
    lerp_fn: F,
) -> T
where
    T: Copy,
    F: FnOnce(T, T, f64) -> T,
{
    let span = current_time - prev_time;
    if span <= 0.0 || target >= current_time {
        return current;
    }
    if target <= prev_time {
        return prev;
    }
    let alpha = ((target - prev_time) / span).clamp(0.0, 1.0);
    lerp_fn(prev, current, alpha)
}

/// What the renderer draws for one entity at the render cursor: a pose with NO
/// velocity — the no-prediction firewall, structural. There is no field a caller
/// could read to extrapolate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPose {
    /// The space the shipper said this value is measured in — carried for identity/diagnosis
    /// (the player-location readout reads it), NEVER re-consulted for arithmetic. The UNIT that
    /// arithmetic needs is `tier`, stamped beside it at the same instant from the same statement.
    pub frame: FrameRef,
    /// Integer CELL anchor of the rendered position, counted in `tier` units — the exact-integer coarse
    /// part carried alongside the `pos` offset (the tiered-i64 base, D-41). Through P3 it is `ZERO` and
    /// `pos` carries the full frame-local metres (byte-identical to the pre-S1 bare-`DVec3` pose); the
    /// flattening in `world_pos` scales it by `tier`. The interpolation blend rebases into this cell
    /// (see `sample`).
    pub cell: I64Vec3,
    /// Frame-local offset within `cell`. What the renderer draws / `world_pos` consumes.
    pub pos: DVec3,
    pub orient: DQuat,
    /// THE UNIT `cell` IS COUNTED IN, as stated by whoever shipped this value — captured ONCE by
    /// [`stated_tier`] at the moment the delivered pose became a render pose, and multiplied by
    /// downstream without any further lookup.
    ///
    /// It is a field rather than a `frame.tier()` call at each use site because the two are only the
    /// same thing while every label happens to name the space its value is in. Reading the tier at the
    /// point of DRAWING re-opens that question at every call site; reading it once, next to the value
    /// it belongs to, closes it. A drawn point is then `cell * tier.cell_edge_m() + pos` — a
    /// multiplication by a number the client was handed.
    pub tier: Tier,
}

/// How many delivered poses one track retains (SLICE 6).
///
/// WHY A RING AND NOT TWO POSES. The render cursor deliberately sits `buffer_ticks` BEHIND the
/// freshest delivered tick — that delay is what guarantees "there is ALWAYS a newer snapshot to
/// interpolate toward" (see [`crate::tuning::ClientInterpTuning::interp_buffer_ms`]). Two poses span
/// ONE tick, so the cursor was always OLDER than the oldest pose retained, [`lerp_at_game_time`] took
/// its `target <= prev_time` branch every frame, and NOTHING was ever interpolated. The machinery was
/// correct and completely inert.
///
/// THE DERIVATION (asserted by `depth_spans_every_supported_buffer`, never guessed). To bracket the
/// cursor the retained span must EXCEED the buffer. With one pose per tick, `N` poses span `N-1`
/// ticks, so the requirement is `N - 1 > interp_buffer_ms/1000 * tick_hz` for every configuration the
/// server can impose. The client learns `tick_hz` from the wire (`ServerControlMsg::UniverseRate`), so
/// the bound is taken over the SUPPORTED range, not the default: 150 ms at 50 Hz = 7.5 ticks is the
/// worst case, and 12 poses span 11 ticks — comfortably clear with room for a dropped snapshot
/// widening the gaps. 12 × 144 B = 1.7 KB per track; at a thousand entities that is 1.7 MB.
pub const TRACK_POSES: usize = 12;

/// Which branch [`EntityTrack::sample`] takes at a cursor — the SLICE 6 S5 diagnosis signal.
///
/// This exists because the shake was invisible for so long: the interpolation machinery was correct
/// and completely inert, and nothing reported that. A feed sitting permanently on `ClampedOld` means
/// the cursor is falling behind the retained history — exactly the condition that WAS the shake.
/// `ClampedNew` means the feed has stalled and the entity is frozen (required, never coasting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleWindow {
    /// The cursor sits BETWEEN two retained poses — interpolation is genuinely running.
    Blended,
    /// The cursor precedes the whole ring; the sample clamps to the oldest retained pose.
    ClampedOld,
    /// The cursor is at or past the newest retained pose; the entity is FROZEN there.
    ClampedNew,
}

/// Tally an iterator of [`SampleWindow`]s into `(blended, clamped_old, clamped_new)` — the ONE place
/// the three-way count lives, shared by both feeds so their numbers are directly comparable.
#[must_use]
pub fn census(windows: impl Iterator<Item = SampleWindow>) -> (u32, u32, u32) {
    let mut blended = 0;
    let mut old = 0;
    let mut new = 0;
    for w in windows {
        match w {
            SampleWindow::Blended => blended += 1,
            SampleWindow::ClampedOld => old += 1,
            SampleWindow::ClampedNew => new += 1,
        }
    }
    (blended, old, new)
}

/// A per-entity interpolation buffer keyed on the shared `universe_tick` timeline: a fixed ring of the
/// last [`TRACK_POSES`] delivered poses, newest last. Sampling BETWEEN the two that bracket the render
/// cursor gives smooth motion without prediction — past the newest the entity FREEZES (never coasts),
/// before the oldest it clamps (the history ran out; the client does not invent).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntityTrack {
    /// The ring. Only the first `len` slots starting at `head` are meaningful.
    poses: [StampedPose; TRACK_POSES],
    /// Index of the OLDEST retained pose.
    head: usize,
    /// How many slots are live (`1..=TRACK_POSES`; never 0 — a track is born with one pose).
    len: usize,
    last_universe_tick: UniverseTick,
}

impl EntityTrack {
    /// First sighting: a degenerate window (prev == current) — sampling returns the
    /// pose unchanged until a second snapshot arrives.
    #[must_use]
    pub fn new(first: StampedPose) -> EntityTrack {
        EntityTrack {
            poses: [first; TRACK_POSES],
            head: 0,
            len: 1,
            last_universe_tick: first.universe_tick,
        }
    }

    /// Ring slot of the `i`-th retained pose, oldest-first (`i < self.len`). Monomorphic, branchless.
    #[must_use]
    fn slot(&self, i: usize) -> StampedPose {
        self.poses[(self.head + i) % TRACK_POSES]
    }

    /// The newest retained pose (the leading edge).
    #[must_use]
    fn newest(&self) -> StampedPose {
        self.slot(self.len - 1)
    }

    /// The pose stamped at exactly `tick`, if the window holds one (the parent row's pose at a
    /// sibling's bracket tick — the frames deliver every row at the same ticks).
    #[must_use]
    fn pose_at_tick(&self, tick: UniverseTick) -> Option<StampedPose> {
        let mut i = 0;
        while i < self.len {
            let p = self.slot(i);
            if p.universe_tick == tick {
                return Some(p);
            }
            i += 1;
        }
        None
    }

    /// Whether the thing rests: its newest two poses state one place. (Only places are read here. Nothing is carried on.)
    #[must_use]
    pub fn rests(&self) -> bool {
        let before = self.slot(self.len.saturating_sub(2));
        (self.len > 1) & (before.pos == self.newest().pos)
    }

    /// The first kept tick that is not before `tick`; `None` where every kept pose is older.
    #[must_use]
    pub fn first_from(&self, tick: UniverseTick) -> Option<UniverseTick> {
        (0..self.len)
            .map(|i| self.slot(i).universe_tick)
            .find(|kept| *kept >= tick)
    }

    /// THE SIBLING'S BLEND (item 21, the refutation's owed form): this row blended as ITS
    /// PLACEMENT IN ITS PARENT'S FRAME — `X = q_p⁻¹ (c − c_p)`, `R = q_p⁻¹ q` at each bracket
    /// tick, lerped and slerped — and recomposed through the parent row's arc at the cursor:
    /// `c = c_p(t) + q_p(t) X`, `q = q_p(t) R`. The origin's turn moves the parent on its arc and
    /// the sibling with it; the sibling's own spin changes `R` alone, so its centre stays. The
    /// plain blend where nothing turns, where the window holds one pose, or where the parent's
    /// window lacks a pose at either bracket tick (a parent that arrived later than its child).
    #[must_use]
    pub fn sample_via_parent(&self, parent: &EntityTrack, cursor: f64) -> RenderPose {
        let (prev, current) = self.round(cursor);
        let parents = (
            parent.pose_at_tick(prev.universe_tick),
            parent.pose_at_tick(current.universe_tick),
        );
        let (Some(pp), Some(pc)) = parents else {
            return self.sample(cursor);
        };
        let unturned = (pp.orient == DQuat::IDENTITY) & (pc.orient == DQuat::IDENTITY);
        if unturned | (prev == current) {
            return self.sample(cursor);
        }
        let prev_time = tick_to_f64(prev.universe_tick);
        let current_time = tick_to_f64(current.universe_tick);
        let tier = stated_tier(current.frame);
        let centre = |p: &StampedPose| {
            let edge = stated_tier(p.frame).cell_edge_m();
            p.pos.cell().as_dvec3() * edge + p.pos.offset()
        };
        let unit = |q: DQuat| {
            if q.length_squared() > 0.0 {
                q.normalize()
            } else {
                DQuat::IDENTITY
            }
        };
        let (qp0, qp1) = (unit(pp.orient), unit(pc.orient));
        let (qs0, qs1) = (unit(prev.orient), unit(current.orient));
        // The sibling in the parent's frame at each tick.
        let x0 = qp0.inverse() * (centre(&prev) - centre(&pp));
        let x1 = qp1.inverse() * (centre(&current) - centre(&pc));
        let r0 = qp0.inverse() * qs0;
        let r1 = qp1.inverse() * qs1;
        let x = lerp_at_game_time(x0, prev_time, x1, current_time, cursor, DVec3::lerp);
        let r = lerp_at_game_time(r0, prev_time, r1, current_time, cursor, DQuat::slerp);
        // The parent at the cursor, on its own arc.
        let parent_now = parent.sample_arc(cursor);
        let cp = vd_core::pose::LatticePos::at(parent_now.cell, parent_now.pos)
            .delta_m(vd_core::pose::LatticePos::ORIGIN, parent_now.tier);
        let qp = parent_now.orient;
        let c = cp + qp * x;
        let q = (qp * r).normalize();
        let lattice = vd_core::pose::LatticePos::from_metres(c, tier);
        RenderPose {
            frame: current.frame,
            cell: lattice.cell(),
            pos: lattice.offset(),
            orient: q,
            tier,
        }
    }

    /// [`EntityTrack::observe_at`] while nothing is drawn.
    #[cfg(test)]
    pub(crate) fn observe(&mut self, pose: StampedPose) {
        self.observe_at(pose, None);
    }

    /// Append a strictly-newer pose. A full ring lets its oldest pose go. ★ But the picture can stand at the oldest one: the
    /// other feed is silent, and this one goes on (F8-16b, [`crate::pictures`]). Then the pose behind it goes.
    ///
    /// **Example.** A realm goes on behind a pause, and its player's own lease comes half a second later. The planet's poses
    /// come at each tick meanwhile. The picture stands at the last tick of the player, so the planet's pose of that tick
    /// stays.
    fn push(&mut self, pose: StampedPose, moment: Option<f64>) {
        if self.len < TRACK_POSES {
            self.poses[(self.head + self.len) % TRACK_POSES] = pose;
            self.len += 1;
            return;
        }
        let second = tick_to_f64(self.slot(1).universe_tick);
        if moment.is_some_and(|moment| second > moment) {
            self.poses[(self.head + 1) % TRACK_POSES] = self.slot(0);
        }
        // Full: overwrite the oldest slot and advance the head — it becomes the newest.
        self.poses[self.head] = pose;
        self.head = (self.head + 1) % TRACK_POSES;
    }

    /// Replace the newest pose in place (a sibling chunk of the SAME tick — audit finding-25: this must
    /// NOT collapse the window, so it never touches `head`/`len`).
    fn replace_newest(&mut self, pose: StampedPose) {
        let slot = (self.head + self.len - 1) % TRACK_POSES;
        self.poses[slot] = pose;
    }

    /// Index of the newest retained pose at or before `cursor`, or `None` when the cursor precedes the
    /// whole ring. Monomorphic linear scan from the newest end — the answer is at or near the tail
    /// under normal play (the cursor sits a couple of ticks back), and `TRACK_POSES` is 12.
    #[must_use]
    fn bracket_start(&self, cursor: f64) -> Option<usize> {
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            if tick_to_f64(self.slot(i).universe_tick) <= cursor {
                return Some(i);
            }
        }
        None
    }

    /// The two kept poses round `cursor`: the newest one at or before it, and the one after it. Both are the oldest pose where
    /// the cursor stands before the whole ring, and the newest pose where it stands past it.
    #[must_use]
    fn round(&self, cursor: f64) -> (StampedPose, StampedPose) {
        let first = self.bracket_start(cursor);
        let next = first.map_or(0, |first| (first + 1).min(self.len - 1));
        (self.slot(first.unwrap_or(0)), self.slot(next))
    }

    /// The kept pose before the two round `cursor`, and the two ([`EntityTrack::round`]). The oldest pose stands for one that the
    /// track does not hold.
    #[must_use]
    pub(crate) fn three_round(&self, cursor: f64) -> [StampedPose; 3] {
        let before = self.bracket_start(cursor).unwrap_or(0).saturating_sub(1);
        let (first, next) = self.round(cursor);
        [self.slot(before), first, next]
    }

    /// The ticks of the two poses between which this track is drawn at `cursor`: a diagnosis read, as [`EntityTrack::window_at`].
    #[must_use]
    pub fn words_round(&self, cursor: f64) -> (UniverseTick, UniverseTick) {
        let (first, next) = self.round(cursor);
        (first.universe_tick, next.universe_tick)
    }

    /// Fold in a delivered pose. A STRICTLY newer `universe_tick` shifts
    /// `current → prev` and advances the window; an equal tick (a sibling chunk of
    /// the same tick) updates `current` in place WITHOUT collapsing the window, so
    /// the interpolation span is preserved (audit finding-25).
    ///
    /// THE FRAME-STABILITY GUARD (crossing-render review, CRITICAL finding): a non-strictly-newer
    /// row whose FRAME differs from the newest is IGNORED, never folded. The in-place update exists
    /// for sibling chunks of one tick, which are by definition one shard's one emission — one frame.
    /// A same-or-older-tick row in a DIFFERENT frame is no motion of this track. (★ F8-16a: a thing has a track for each
    /// realm that states it ([`crate::view`]), so the copy that the last computer still states at a crossing goes into its
    /// own track, and no two computers write one. The guard was found where one track took both, and the drawn figure
    /// jumped between two frames at each datagram.)
    ///
    /// `moment` is the one that is drawn when the pose comes, and `None` where nothing is drawn yet.
    pub fn observe_at(&mut self, pose: StampedPose, moment: Option<f64>) {
        if stated_tier(pose.frame) != stated_tier(self.newest().frame) {
            // A UNIT CHANGE (Fine <-> Coarse, i.e. in-system <-> galaxy at P10). The test is on the
            // UNIT and not on the frame NAME, because what makes two delivered poses blendable is
            // whether their integer cells are counted in the same quantum: the rebase below scales by
            // ONE tier's `cell_edge_m`, so it cannot express a window whose two ends count in different
            // ones. Collapse to the new pose; the next sample FREEZES there rather than producing a
            // number that is a light-year out per cell.
            //
            // SLICE 6 S3 — this used to fire on any FRAME change, which is both unnecessary and
            // actively harmful. Every in-system frame — `PlanetCentered`, `SystemSpace`, `ShipLocal`,
            // `StationLocal`, `AreaLocal` — is `Tier::Fine`, so a re-home that merely restates a pose
            // in a neighbouring realm's frame changes the name and the numbers but not the lattice they
            // are quantized on, and the window is still perfectly blendable. Collapsing there cost one
            // tick with the two-pose track; with the ring it would throw away the WHOLE buffer and
            // stall for its full depth — a fresh hitch at exactly the moment that matters most (a
            // crossing, boarding, warp).
            *self = EntityTrack::new(pose);
        } else if pose.universe_tick > self.last_universe_tick {
            if pose.frame != self.newest().frame {
                // A SPACE CHANGE (the crossing-render slice's one-space model): under the one-space
                // ingress every folded row is stated in the space the client stands in, so the only
                // legitimate frame change left on a track is the OWN avatar's committed crossing —
                // and a crossing is a CUT between two spaces, not a motion inside one. Blending
                // across it lerps numbers measured from two different origins (MEASURED: the drawn
                // own pose read 19.65 m in the old space beside a new-space box at the origin for
                // the whole interpolation-buffer depth after the flip — the ride gate caught it).
                // Collapse to the new pose; the next samples start clean in the new space. The
                // slice-6 no-collapse rule was right when same-tier relabels of OTHER entities
                // reached this fold; the one-space filter now keeps those out upstream.
                *self = EntityTrack::new(pose);
            } else {
                self.push(pose, moment);
                self.last_universe_tick = pose.universe_tick;
            }
        } else if (pose.universe_tick == self.last_universe_tick)
            & (pose.frame == self.newest().frame)
        {
            self.replace_newest(pose);
        }
        // else: a non-newer row in another frame — the old feed's grace-window straggler; ignored
        // (see the frame-stability guard above). The newest pose, its frame, and the window survive. ★ And a row of an OLDER
        // tick (F8-16a): a word that comes late states a realm where it stood some ticks ago, and two computers of one
        // realm speak on two lanes. Before, such a row took the newest one's place.
    }

    /// The pose to render at `cursor` (a continuous f64 in universe-tick units).
    /// Pos lerps, orientation slerps, and the cursor is clamped to the window —
    /// past the freshest tick the entity FREEZES at `current` (never vel-projected).
    #[must_use]
    pub fn sample(&self, cursor: f64) -> RenderPose {
        // SLICE 6: pick the two retained poses that BRACKET the cursor. Before the whole ring (history
        // ran out, or a just-collapsed window) both ends are the oldest — clamp, never invent. At or
        // past the newest both ends are the newest — FREEZE, never coast. In between, `prev` is the
        // newest pose at-or-before the cursor and `current` the one after it, and the blend below runs
        // for real. `lerp_at_game_time` is UNCHANGED; it simply now receives a window that contains the
        // cursor instead of one that is always ahead of it.
        let (prev, current) = self.round(cursor);
        let prev_time = tick_to_f64(prev.universe_tick);
        let current_time = tick_to_f64(current.universe_tick);
        // Rebase-before-lerp (S1): re-express `prev`'s offset in `current`'s CELL before blending, so the
        // offset lerp is continuous ACROSS a cell boundary — `prev_in_cell = prev.offset + (prev.cell −
        // cell)·edge` (raw, NOT re-normalized, so the blend stays continuous). Through P3 both cells are
        // ZERO ⇒ this is exactly `prev.offset()` and the result rides `cell == ZERO` — byte-identical to
        // the pre-S1 offset-only lerp. The result cell is `current`'s, counted in `current`'s stated unit,
        // and `world_pos` later flattens both together; it SUBTRACTS NOTHING (there is no pinned origin
        // any more — the server ships every value already measured from the realm the client stands in).
        // Using ONE end's unit for both ends is sound only because `observe` collapses the window
        // whenever the unit changes, which is why that guard is on the unit rather than on the name.
        let cell = current.pos.cell();
        let tier = stated_tier(current.frame);
        let edge = tier.cell_edge_m();
        let prev_offset = prev.pos.offset() + (prev.pos.cell() - cell).as_dvec3() * edge;
        let pos = lerp_at_game_time(
            prev_offset,
            prev_time,
            current.pos.offset(),
            current_time,
            cursor,
            DVec3::lerp,
        );
        let orient = lerp_at_game_time(
            prev.orient,
            prev_time,
            current.orient,
            current_time,
            cursor,
            DQuat::slerp,
        );
        RenderPose {
            frame: current.frame,
            cell,
            pos,
            orient,
            tier,
        }
    }

    /// Which branch [`EntityTrack::sample`] takes at `cursor` — read-only diagnosis (S5), derived from
    /// the SAME bracket the sample uses so the two can never disagree.
    /// ★ THE ARC, NOT THE CHORD (slice 8 step 6 hardening, D-TERRAIN-5 item 21). A realm row is
    /// stated in the ORIGIN's frame: its centre is where the realm's origin stands as seen from
    /// the pilot's own realm, its facing how the realm's axes lie there. When the origin TURNS
    /// (a hull that yaws), every row's centre swings on an arc around the pilot, and a straight
    /// blend of two centres cuts the chord of that arc — MEASURED on a hull spinning fifty
    /// degrees a second: the planet's centre 8 km inside the arc between two ticks, the eye
    /// 8 km under the ground for a frame, the wanted set on the wrong place.
    ///
    /// So a row is blended as THE ORIGIN'S OWN PLACEMENT IN THE ROW'S FRAME: the pilot's position
    /// there, `P = −q⁻¹·c`, moves on a line as the hull flies (a lerp), and the pilot's rotation
    /// there, `Q = q⁻¹`, turns as the hull turns (a slerp); the row's centre and facing are
    /// recomposed from the two at the cursor, `c = −Q⁻¹·P`, `q = Q⁻¹`, exactly on the arc. The
    /// residue moves to the ROW's own spin over one tick (a planet turns once a day: half a
    /// millimetre on its radius), never the origin's. With identity facings both poses are the
    /// plain blend (`P = −c`), so a window nothing turns in is byte-identical to [`sample`] — the
    /// path is taken only when a facing differs from the identity, and measured by the picture
    /// gate.
    ///
    /// Example: the pilot's hull yaws 90° over two ticks with the home planet 6 371 km below.
    /// The planet's centre in the window swings from "below and ahead" to "below and to the
    /// left"; halfway, the chord would put it 1 866 km nearer than the ground is, the arc keeps
    /// it 6 371 km away, where the ground stays.
    #[must_use]
    pub fn sample_arc(&self, cursor: f64) -> RenderPose {
        let (prev, current) = self.round(cursor);
        // The plain blend where it is exact: nothing turned, or one pose alone (a degenerate
        // window recomposed through a rotation would round its own centre).
        let unturned = (prev.orient == DQuat::IDENTITY) & (current.orient == DQuat::IDENTITY);
        if unturned | (prev == current) {
            return self.sample(cursor);
        }
        let prev_time = tick_to_f64(prev.universe_tick);
        let current_time = tick_to_f64(current.universe_tick);
        let tier = stated_tier(current.frame);
        let edge = tier.cell_edge_m();
        // The whole centre in metres (the lever the rotation acts on), for both poses.
        let centre = |p: &StampedPose| p.pos.cell().as_dvec3() * edge + p.pos.offset();
        let (c0, c1) = (centre(&prev), centre(&current));
        // A finite facing that is not a unit (a zero quaternion off a diverged shard passes the
        // finiteness sanitizer) reads as identity — never a NaN into the centre.
        let unit = |q: DQuat| {
            if q.length_squared() > 0.0 {
                q.normalize()
            } else {
                DQuat::IDENTITY
            }
        };
        let (q0, q1) = (unit(prev.orient), unit(current.orient));
        // The origin's placement in the row's frame at each pose.
        let (p0, p1) = (-(q0.inverse() * c0), -(q1.inverse() * c1));
        let (r0, r1) = (q0.inverse(), q1.inverse());
        let p = lerp_at_game_time(p0, prev_time, p1, current_time, cursor, DVec3::lerp);
        let r = lerp_at_game_time(r0, prev_time, r1, current_time, cursor, DQuat::slerp);
        let q = r.inverse().normalize();
        let c = -(q * p);
        let lattice = vd_core::pose::LatticePos::from_metres(c, tier);
        RenderPose {
            frame: current.frame,
            cell: lattice.cell(),
            pos: lattice.offset(),
            orient: q,
            tier,
        }
    }

    #[must_use]
    pub fn window_at(&self, cursor: f64) -> SampleWindow {
        match self.bracket_start(cursor) {
            None => SampleWindow::ClampedOld,
            Some(i) if i + 1 < self.len => SampleWindow::Blended,
            Some(_) => SampleWindow::ClampedNew,
        }
    }

    /// The freshest delivered tick (the window's leading edge).
    #[must_use]
    pub fn newest_tick(&self) -> UniverseTick {
        self.newest().universe_tick
    }

    /// The frame the entity is currently expressed in (the leading edge) — the basis for
    /// the player-location stat. Frame does not interpolate, so no cursor is needed.
    #[must_use]
    pub fn current_frame(&self) -> FrameRef {
        self.newest().frame
    }

    /// The freshest delivered pose as a [`RenderPose`] — the LATEST server-shipped position with NO
    /// interpolation (the leading edge). For consumers that want the latest pose without a render cursor
    /// (the realm-box overlay, FA-2c): a slow moving realm box shows its latest streamed placement per
    /// step; render-side cursor interpolation is an FA-5+ smoothness refinement (D-45).
    #[must_use]
    pub fn current_render_pose(&self) -> RenderPose {
        let n = self.newest();
        RenderPose {
            frame: n.frame,
            cell: n.pos.cell(),
            pos: n.pos.offset(),
            orient: n.orient,
            tier: stated_tier(n.frame),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flatten a [`RenderPose`] to world metres — the same reduction `world_pos` performs. The
    /// tests read THIS, never `.pos` raw: since the cell activation every streamed pose is
    /// NORMALIZED, so `.pos` alone is a sub-cell residual, not a position.
    fn wp(p: &RenderPose) -> DVec3 {
        vd_core::pose::LatticePos::at(p.cell, p.pos)
            .delta_m(vd_core::pose::LatticePos::default(), p.tier)
    }

    fn lerp_vec(a: DVec3, b: DVec3, t: f64) -> DVec3 {
        a.lerp(b, t)
    }

    fn pose_at(tick: u64, x: f64) -> StampedPose {
        StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 1 },
            DVec3::new(x, 0.0, 0.0),
            UniverseTick(tick),
        )
    }

    /// ★ A ROW OF AN OLDER TICK NEVER TAKES THE NEWEST ONE'S PLACE (F8-16a; the red run first). Two computers of one realm speak
    /// on two lanes, and a level's own row comes on a third one.
    ///
    /// Example: a friend stands at 13 m in tick 13. The row of tick 11 comes on another lane, at 11 m. At tick 13 he is still at
    /// 13 m, and between the ticks 12 and 13 he goes on as before.
    #[test]
    fn a_row_of_an_older_tick_never_takes_the_newest_ones_place() {
        let mut track = EntityTrack::new(pose_at(12, 12.0));
        track.observe(pose_at(13, 13.0));
        track.observe(pose_at(11, 11.0));
        assert_eq!(track.newest_tick(), UniverseTick(13));
        for moment in [12.0, 12.5, 13.0, 14.0] {
            let at = wp(&track.sample(moment)).x;
            assert_eq!(at, f64::min(moment, 13.0), "at {moment}");
        }
    }

    /// THE FRAME-STABILITY GUARD (crossing-render review, the CRITICAL finding's root fix): a
    /// non-strictly-newer row in a DIFFERENT frame is IGNORED — the newest pose, its frame, and the
    /// window all survive. Before this guard a crossing's old computer, which still states its copy,
    /// overwrote the newest slot's FRAME and flipped the delivered location backward per datagram
    /// (★ since F8-16a its rows go into a track of their own). A same-frame equal-tick sibling chunk
    /// still updates in place.
    #[test]
    fn a_non_newer_row_in_another_frame_is_ignored_never_folded() {
        let planet = FrameRef::PlanetCentered { planet_seed: 7 };
        let mut track = EntityTrack::new(pose_at(10, 1.0));
        // The crossing: a strictly-newer row in the NEW frame advances the window (same tier —
        // the slice-6 no-collapse rule).
        track.observe(StampedPose::at_rest(
            planet,
            DVec3::new(2.0, 0.0, 0.0),
            UniverseTick(11),
        ));
        assert_eq!(track.current_frame(), planet, "the crossing row lands");
        // The old feed's straggler: EQUAL tick, OLD frame — ignored (frame + pose survive).
        track.observe(pose_at(11, 9.0));
        assert_eq!(
            track.current_frame(),
            planet,
            "an equal-tick old-frame row never flips the frame back"
        );
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(2.0, 0.0, 0.0));
        // OLDER tick, old frame — ignored too.
        track.observe(pose_at(10, 9.0));
        assert_eq!(track.current_frame(), planet);
        // A same-frame equal-tick sibling chunk still updates in place (the replace_newest arm).
        track.observe(StampedPose::at_rest(
            planet,
            DVec3::new(3.0, 0.0, 0.0),
            UniverseTick(11),
        ));
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(3.0, 0.0, 0.0));
    }

    // ---- SLICE 6 (THE SHAKE): the buffer and the history contradict each other ----

    /// GREEN (slice 6 S2 — this was the RED characterization test; the assertion is now INVERTED).
    /// Same live timing: consecutive delivery, cursor `buffer_ticks` behind the freshest tick. With a
    /// ring deep enough to span the buffer the cursor now falls BETWEEN two retained poses and the
    /// blend runs for real. Before S2 this returned the oldest pose unblended, every frame, forever.
    #[test]
    fn slice6_the_cursor_now_lands_inside_the_window_and_the_blend_actually_runs() {
        let buffer = crate::tuning::ClientInterpTuning::DEFAULT.buffer_ticks();
        // Ten consecutive ticks at 1 m/tick, freshest = 100.
        let mut track = EntityTrack::new(pose_at(91, 91.0));
        for t in 92..=100 {
            track.observe(pose_at(t, t as f64));
        }
        let cursor = 100.0 - buffer; // 97.6
        let drawn = wp(&track.sample(cursor));
        assert_eq!(cursor, 97.6);
        // STRICTLY between the poses at 97 and 98 — a real blend, not a clamp to either endpoint.
        assert!(drawn.x > 97.0, "blended past the older endpoint: {drawn}");
        assert!(
            drawn.x < 98.0,
            "blended short of the newer endpoint: {drawn}"
        );
        // Uniform motion => the blend is exactly the cursor.
        assert!((drawn.x - 97.6).abs() < 1e-9, "expected 97.6, got {drawn}");
    }

    /// SLICE 6 S2 — the DERIVATION behind [`TRACK_POSES`], asserted rather than assumed. `N` poses span
    /// `N-1` ticks at one pose per tick; that span must EXCEED the buffer for the cursor to be
    /// bracketed. Checked against the default AND the worst configuration the server can impose over
    /// the wire (150 ms at 50 Hz). If someone raises the buffer or the tick rate past this, THIS fails
    /// — which is the point.
    #[test]
    fn slice6_depth_spans_every_supported_buffer() {
        let span = (TRACK_POSES - 1) as f64;
        let default = crate::tuning::ClientInterpTuning::DEFAULT.buffer_ticks();
        assert!(
            span > default,
            "{span} ticks must exceed the {default}-tick default buffer"
        );
        let worst = crate::tuning::ClientInterpTuning {
            interp_buffer_ms: 150.0,
            tick_hz: 50.0,
        };
        assert_eq!(worst.buffer_ticks(), 7.5);
        assert!(
            span > 7.5,
            "{span} ticks must exceed the 7.5-tick worst case"
        );
    }

    /// SLICE 6 S2 — past the newest retained pose the entity FREEZES (the no-prediction mandate: it
    /// must never coast on velocity).
    #[test]
    fn slice6_a_cursor_past_the_newest_pose_freezes_and_never_coasts() {
        let mut track = EntityTrack::new(pose_at(10, 10.0));
        track.observe(pose_at(11, 11.0));
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(11.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(50.0)), DVec3::new(11.0, 0.0, 0.0));
    }

    /// SLICE 6 S2 — before the whole ring the sample CLAMPS to the oldest retained pose. The history
    /// ran out; the client holds rather than inventing a position it was never told.
    #[test]
    fn slice6_a_cursor_before_the_whole_ring_clamps_to_the_oldest() {
        let mut track = EntityTrack::new(pose_at(10, 10.0));
        track.observe(pose_at(11, 11.0));
        assert_eq!(wp(&track.sample(1.0)), DVec3::new(10.0, 0.0, 0.0));
    }

    /// SLICE 6 S2 — the ring WRAPS: after more than `TRACK_POSES` observations the oldest are evicted
    /// and the newest survive, with the bracket still correct across the wrap point.
    #[test]
    fn slice6_the_ring_wraps_and_keeps_the_newest_poses() {
        let mut track = EntityTrack::new(pose_at(0, 0.0));
        for t in 1..=(TRACK_POSES as u64 + 5) {
            track.observe(pose_at(t, t as f64));
        }
        let newest = TRACK_POSES as u64 + 5;
        assert_eq!(track.newest_tick(), UniverseTick(newest));
        // The oldest surviving pose is `TRACK_POSES - 1` ticks back; anything older clamps to it.
        let oldest = newest - (TRACK_POSES as u64 - 1);
        assert_eq!(wp(&track.sample(0.0)), DVec3::new(oldest as f64, 0.0, 0.0));
        // A blend ACROSS the wrap point still interpolates correctly.
        let mid = oldest as f64 + 0.5;
        assert!((wp(&track.sample(mid)).x - mid).abs() < 1e-9);
    }

    /// ★ THE POSE AT WHICH THE PICTURE STANDS STAYS (F8-16b, rule 4's second half): the player's own figure is silent from tick 3
    /// on, and the planet's poses come for two seconds more. The planet stands where it was at tick 3. Its newest poses are
    /// there too, for the moment when the picture goes on. With the next pose behind that the old one goes.
    #[test]
    fn a_full_track_keeps_the_pose_at_which_the_picture_stands() {
        let mut track = EntityTrack::new(pose_at(0, 0.0));
        for t in 1..=5 {
            track.observe_at(pose_at(t, t as f64), None);
        }
        for t in 6..=45 {
            track.observe_at(pose_at(t, t as f64), Some(3.0));
        }
        let x = |track: &EntityTrack, at: f64| wp(&track.sample(at)).x;
        assert_eq!([3.0, 42.5, 45.0].map(|at| x(&track, at)), [3.0, 42.5, 45.0]);
        track.observe_at(pose_at(46, 46.0), Some(43.6));
        assert_eq!([3.0, 43.5].map(|at| x(&track, at)), [35.0, 43.5]);
    }

    /// Whether a thing rests is read off the places of its newest two poses, and of nothing else.
    #[test]
    fn a_thing_rests_where_its_last_two_poses_say_one_place() {
        let mut track = EntityTrack::new(pose_at(0, 7.0));
        let mut then = |tick: u64, x: f64| {
            track.observe(pose_at(tick, x));
            track.rests()
        };
        assert_eq!([then(0, 7.0), then(1, 7.0)], [false, true]);
        assert_eq!(
            [then(2, 7.1), then(3, 7.1), then(3, 7.2)],
            [false, true, false]
        );
    }

    /// SLICE 6 S2 — a sibling chunk of the SAME tick replaces the newest pose IN PLACE and does NOT
    /// collapse the window (audit finding-25). The older history must survive so the blend keeps its
    /// span.
    #[test]
    fn slice6_an_equal_tick_sibling_chunk_replaces_in_place_without_losing_history() {
        let mut track = EntityTrack::new(pose_at(10, 10.0));
        track.observe(pose_at(11, 11.0));
        track.observe(pose_at(11, 99.0)); // same tick, corrected value
        assert_eq!(track.newest_tick(), UniverseTick(11));
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(99.0, 0.0, 0.0));
        // The tick-10 pose is still there — the window did not collapse.
        assert_eq!(wp(&track.sample(10.0)), DVec3::new(10.0, 0.0, 0.0));
    }

    /// SLICE 6 S2 — a single-sample track is degenerate: every cursor returns that one pose.
    #[test]
    fn slice6_a_single_sample_track_returns_that_pose_at_any_cursor() {
        let track = EntityTrack::new(pose_at(10, 10.0));
        assert_eq!(wp(&track.sample(0.0)), DVec3::new(10.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(10.0)), DVec3::new(10.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(99.0)), DVec3::new(10.0, 0.0, 0.0));
    }

    /// SLICE 6 S2 — WHY DEPTH IS THE FIX, not the ring mechanism. This is the original RED
    /// characterization test, kept: with only TWO poses retained the window still spans one tick and
    /// the cursor still falls behind it, so the sample still clamps to the oldest. The ring changes
    /// nothing on its own — it is the DEPTH that lets the cursor be bracketed. If someone shrinks
    /// `TRACK_POSES` back toward 2, `slice6_depth_spans_every_supported_buffer` fails and this test
    /// explains why that matters.
    #[test]
    fn slice6_a_two_pose_history_still_clamps_which_is_why_depth_is_the_fix() {
        let buffer = crate::tuning::ClientInterpTuning::DEFAULT.buffer_ticks();
        let mut track = EntityTrack::new(pose_at(99, 0.0));
        track.observe(pose_at(100, 10.0));
        let cursor = 100.0 - buffer;
        assert_eq!(cursor, 97.6);
        assert_eq!(
            wp(&track.sample(cursor)),
            DVec3::new(0.0, 0.0, 0.0),
            "two poses span ONE tick, so a {buffer}-tick cursor is still behind them both",
        );
    }

    /// SLICE 6 S5 — the window classification MATCHES what `sample` actually did. A diagnosis signal
    /// that can disagree with the thing it reports on is worse than none, so both are derived from the
    /// same bracket and this pins that they agree on all three branches.
    #[test]
    fn slice6_the_reported_window_matches_what_sample_actually_did() {
        let mut track = EntityTrack::new(pose_at(10, 10.0));
        for t in 11..=14 {
            track.observe(pose_at(t, t as f64));
        }
        // Blended: strictly inside, and the drawn value is strictly between two poses.
        // (Two asserts, not one `&&` — a short-circuit inside an assert is an uncoverable
        // branch arm, HR5.)
        assert_eq!(track.window_at(12.5), SampleWindow::Blended);
        let drawn = wp(&track.sample(12.5)).x;
        assert!(drawn > 12.0);
        assert!(drawn < 13.0);
        // Clamped old: before the ring, drawn == the oldest.
        assert_eq!(track.window_at(1.0), SampleWindow::ClampedOld);
        assert_eq!(wp(&track.sample(1.0)).x, 10.0);
        // Clamped new: at/past the newest, drawn == the newest (frozen).
        assert_eq!(track.window_at(14.0), SampleWindow::ClampedNew);
        assert_eq!(track.window_at(99.0), SampleWindow::ClampedNew);
        assert_eq!(wp(&track.sample(99.0)).x, 14.0);
    }

    /// SLICE 6 S5 — the census tallies the three classes.
    #[test]
    fn slice6_census_tallies_each_class() {
        let windows = [
            SampleWindow::Blended,
            SampleWindow::ClampedOld,
            SampleWindow::Blended,
            SampleWindow::ClampedNew,
            SampleWindow::Blended,
        ];
        assert_eq!(census(windows.into_iter()), (3, 1, 1));
        assert_eq!(census([].into_iter()), (0, 0, 0));
    }

    // ---- ported lerp_at_game_time contract (legacy temporal_interp tests) -------

    #[test]
    fn returns_current_when_target_at_or_after_current_time() {
        let prev = DVec3::ZERO;
        let current = DVec3::new(10.0, 20.0, 30.0);
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current, 1.0, 1.0, lerp_vec),
            current
        );
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current, 1.0, 1.5, lerp_vec),
            current
        );
    }

    #[test]
    fn returns_prev_when_target_at_or_before_prev_time() {
        let prev = DVec3::ZERO;
        let current = DVec3::new(10.0, 20.0, 30.0);
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current, 1.0, 0.0, lerp_vec),
            prev
        );
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current, 1.0, -0.5, lerp_vec),
            prev
        );
    }

    #[test]
    fn returns_current_when_window_is_degenerate() {
        let v = DVec3::new(5.0, 6.0, 7.0);
        assert_eq!(lerp_at_game_time(v, 100.0, v, 100.0, 50.0, lerp_vec), v);
        assert_eq!(lerp_at_game_time(v, 200.0, v, 100.0, 150.0, lerp_vec), v);
    }

    #[test]
    fn midpoint_and_quarter_targets_blend() {
        let prev = DVec3::ZERO;
        let current = DVec3::new(10.0, 20.0, 30.0);
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current, 1.0, 0.5, lerp_vec),
            DVec3::new(5.0, 10.0, 15.0)
        );
        let current4 = DVec3::new(100.0, 200.0, 400.0);
        assert_eq!(
            lerp_at_game_time(prev, 0.0, current4, 4.0, 1.0, lerp_vec),
            DVec3::new(25.0, 50.0, 100.0)
        );
    }

    #[test]
    fn closure_only_called_on_the_blend_branch() {
        use std::cell::Cell;
        let called = Cell::new(0u32);
        let counting = |a: DVec3, b: DVec3, t: f64| -> DVec3 {
            called.set(called.get() + 1);
            a.lerp(b, t)
        };
        let v = DVec3::ONE;
        let _ = lerp_at_game_time(v, 0.0, v, 0.0, 0.0, counting); // degenerate
        let _ = lerp_at_game_time(v, 0.0, v, 1.0, 1.0, counting); // at/after current
        let _ = lerp_at_game_time(v, 0.0, v, 1.0, 0.0, counting); // at/before prev
        assert_eq!(called.get(), 0);
        let _ = lerp_at_game_time(v, 0.0, v, 1.0, 0.5, counting); // blend
        assert_eq!(called.get(), 1);
    }

    // ---- EntityTrack ------------------------------------------------------------

    #[test]
    fn a_fresh_track_freezes_at_its_only_pose() {
        let track = EntityTrack::new(pose_at(10, 5.0));
        // Degenerate window: any cursor returns the pose unchanged.
        assert_eq!(wp(&track.sample(10.0)), DVec3::new(5.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(7.0)), DVec3::new(5.0, 0.0, 0.0));
        assert_eq!(track.newest_tick(), UniverseTick(10));
    }

    #[test]
    fn a_strictly_newer_tick_advances_the_window_and_lerps() {
        let mut track = EntityTrack::new(pose_at(10, 0.0));
        track.observe(pose_at(12, 10.0)); // shift: prev=tick10/x0, current=tick12/x10
        assert_eq!(track.newest_tick(), UniverseTick(12));
        // Cursor at the window midpoint (tick 11) → halfway.
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(5.0, 0.0, 0.0));
        // Before the window → prev; at/after → current.
        assert_eq!(wp(&track.sample(10.0)), DVec3::new(0.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(12.0)), DVec3::new(10.0, 0.0, 0.0));
    }

    #[test]
    fn a_same_tick_sibling_updates_in_place_without_collapsing_the_window() {
        let mut track = EntityTrack::new(pose_at(10, 0.0));
        track.observe(pose_at(12, 10.0)); // window [10,12]
        // A sibling at the SAME tick 12 (e.g. a re-observed pose) must NOT collapse
        // the window to [12,12] (which would kill interpolation, audit finding-25).
        track.observe(pose_at(12, 9.0));
        assert_eq!(track.newest_tick(), UniverseTick(12));
        // The window is still [10,12]; tick-11 cursor still lerps (toward the
        // updated current x=9).
        assert_eq!(wp(&track.sample(11.0)), DVec3::new(4.5, 0.0, 0.0));
    }

    #[test]
    fn a_tier_change_collapses_the_window_instead_of_blending_across_lattices() {
        let mut track = EntityTrack::new(pose_at(10, 0.0)); // SystemSpace — Fine
        track.observe(pose_at(12, 10.0)); // same frame → window [10, 12]
        // A pose on the COARSE lattice arrives (galaxy scale, P10 warp) — built IN the coarse
        // frame so its lattice is normalized in the frame's own unit (relabelling a FINE-normalized
        // pose would wear the wrong unit on a live integer cell).
        let other = StampedPose::at_rest(
            FrameRef::GalaxySpace { galaxy_seed: 0 },
            DVec3::new(99.0, 0.0, 0.0),
            UniverseTick(14),
        );
        track.observe(other);
        // Collapsed: sampling freezes at the new pose (x=99), never a blend between two lattices
        // whose integer cells count in different units.
        assert_eq!(wp(&track.sample(13.0)), DVec3::new(99.0, 0.0, 0.0));
        assert_eq!(
            track.sample(14.0).frame,
            FrameRef::GalaxySpace { galaxy_seed: 0 }
        );
        // …and the sample carries the NEW unit, so whatever draws it scales the cell in the galaxy's two-metre step
        // and not in millimetres. Before the unit rode the pose, this was re-derived at the drawing site.
        assert_eq!(track.sample(14.0).tier, Tier::Galaxy);
        assert_eq!(track.newest_tick(), UniverseTick(14));
    }

    /// THE UNIT IS STAMPED FROM THE LABEL THE SHIPPER PUT ON THIS VALUE, at the one ingress point, and
    /// then travels with it. Both sampling paths do it, so the interpolated pose and the leading-edge
    /// pose (the realm-box overlay reads that one) can never disagree about how big a cell is.
    #[test]
    fn the_stated_unit_rides_every_render_pose_from_both_sampling_paths() {
        let mut track = EntityTrack::new(pose_at(10, 0.0)); // SystemSpace — Fine
        track.observe(pose_at(11, 10.0));
        assert_eq!(track.sample(10.5).tier, Tier::Fine);
        assert_eq!(track.current_render_pose().tier, Tier::Fine);
        // A COARSE-lattice feed stamps Coarse on both.
        let mut coarse = pose_at(12, 5.0);
        coarse.frame = FrameRef::GalaxySpace { galaxy_seed: 0 };
        let coarse_track = EntityTrack::new(coarse);
        assert_eq!(coarse_track.sample(12.0).tier, Tier::Galaxy);
        assert_eq!(coarse_track.current_render_pose().tier, Tier::Galaxy);
    }

    /// A frame change on a track is a SPACE CHANGE and COLLAPSES the window (the crossing-render
    /// slice's one-space model — this REWRITES the slice-6 "same-tier relabel keeps the window"
    /// contract). Positions are no longer root-absolute: every value is measured from the realm the
    /// session stands in, so two frames on one track means two ORIGINS, and blending across them
    /// lerps numbers from different spaces (MEASURED: the drawn own pose read the old space's 19.65 m
    /// beside a new-space box at the origin for the whole buffer depth after a crossing flip — the
    /// round-trip ride gate caught it). Under the one-space ingress, other entities' relabels never
    /// reach this fold; the own avatar's crossing is the one legitimate frame change, and it is a cut.
    #[test]
    fn a_frame_change_collapses_the_window_to_the_new_space() {
        let mut track = EntityTrack::new(pose_at(10, 10.0)); // SystemSpace — Fine
        track.observe(pose_at(11, 11.0));
        // The crossing: same tier, NEW space, strictly newer — the window collapses to the new pose.
        let mut crossed = pose_at(12, 0.4);
        crossed.frame = FrameRef::PlanetCentered { planet_seed: 5 };
        assert_eq!(
            crossed.frame.tier(),
            FrameRef::SystemSpace { system_seed: 1 }.tier(),
        );
        track.observe(crossed);
        // NO blend across the cut: a cursor BEHIND the crossing row clamps to the new space's pose —
        // never to the old space's numbers, and never to a lerp of the two.
        assert!(
            (wp(&track.sample(10.5)).x - 0.4).abs() < 1e-9,
            "the old space's history is gone; the sample clamps to the new space"
        );
        assert!((wp(&track.sample(12.0)).x - 0.4).abs() < 1e-9);
        // The label tracks the leading edge, so the player's location readout flips with the cut.
        assert_eq!(
            track.current_frame(),
            FrameRef::PlanetCentered { planet_seed: 5 }
        );
        // And the window REFILLS in the new space: the next same-frame row blends normally again.
        let mut next = pose_at(13, 1.4);
        next.frame = FrameRef::PlanetCentered { planet_seed: 5 };
        track.observe(next);
        assert!(
            (wp(&track.sample(12.5)).x - 0.9).abs() < 1e-9,
            "blending resumes inside the new space"
        );
    }

    #[test]
    fn current_frame_tracks_the_leading_edge_pose_frame() {
        let mut track = EntityTrack::new(pose_at(10, 0.0)); // SystemSpace { 1 }
        assert_eq!(
            track.current_frame(),
            FrameRef::SystemSpace { system_seed: 1 }
        );
        let mut other = pose_at(12, 9.0);
        other.frame = FrameRef::PlanetCentered { planet_seed: 5 };
        track.observe(other); // frame change → leading edge is the new frame
        assert_eq!(
            track.current_frame(),
            FrameRef::PlanetCentered { planet_seed: 5 }
        );
    }

    #[test]
    fn no_extrapolation_past_the_newest_tick_under_loss() {
        let mut track = EntityTrack::new(pose_at(10, 0.0));
        track.observe(pose_at(12, 10.0));
        // The stream stalls; the cursor runs WELL past the newest tick. The entity
        // must FREEZE at current (x=10), never project past it on velocity.
        assert_eq!(wp(&track.sample(50.0)), DVec3::new(10.0, 0.0, 0.0));
        assert_eq!(wp(&track.sample(1000.0)), DVec3::new(10.0, 0.0, 0.0));
    }

    #[test]
    fn orientation_slerps_within_the_window() {
        let mut a = StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 1 },
            DVec3::ZERO,
            UniverseTick(10),
        );
        a.orient = DQuat::IDENTITY;
        let mut b = a;
        b.universe_tick = UniverseTick(12);
        b.orient = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        let mut track = EntityTrack::new(a);
        track.observe(b);
        // Midpoint orientation is between identity and 90°-about-Y, and unit-length.
        let mid = track.sample(11.0).orient;
        assert!(
            (mid.length() - 1.0).abs() < 1e-9,
            "slerp preserves unit length"
        );
        assert!(
            mid.to_axis_angle().1 > 0.0,
            "rotated partway toward current"
        );
    }

    #[test]
    fn two_entities_at_the_same_universe_tick_sample_at_the_same_alpha() {
        // Oscillation guard (audit finding-20): every track keys on the SHARED
        // universe_tick timeline, so two entities advanced over the same tick window
        // sample consistently at one cursor — never a per-source-tick mismatch.
        let mut a = EntityTrack::new(pose_at(10, 0.0));
        let mut b = EntityTrack::new(pose_at(10, 100.0));
        a.observe(pose_at(14, 40.0)); // window [10,14], span 4
        b.observe(pose_at(14, 200.0));
        // Cursor at tick 11 → alpha 0.25 for BOTH.
        assert_eq!(wp(&a.sample(11.0)), DVec3::new(10.0, 0.0, 0.0)); // 0 + 0.25*40
        assert_eq!(wp(&b.sample(11.0)), DVec3::new(125.0, 0.0, 0.0)); // 100 + 0.25*100
    }

    // ---- S1 floating-origin: the cell rides the render pose (project_floating_origin_plan.md) ----

    #[test]
    fn sample_carries_the_normalized_cell_and_blends_to_the_midpoint_value() {
        // Since the cell activation every shipped pose is NORMALIZED, so the blend rebases the
        // previous pose into the CURRENT pose's cell and the sampled value is the metre midpoint —
        // the cell carries the newest pose's integer half (10 m = 10_240 fine cells).
        let mut track = EntityTrack::new(pose_at(10, 0.0));
        track.observe(pose_at(11, 10.0));
        let mid = track.sample(10.5);
        assert_eq!(mid.cell, I64Vec3::new(10_240, 0, 0));
        assert!((wp(&mid).x - 5.0).abs() < 1e-9);
    }

    #[test]
    fn sample_rebases_prev_into_currents_cell_so_the_blend_is_continuous_across_a_boundary() {
        use vd_core::pose::{FINE_CELL_EDGE_M, LatticePos};
        // `prev` sits one cell BELOW `current`, near the top of its cell: true position = −1·edge +
        // 0.9·edge = −0.1·edge. `current` is at cell 0, offset 0.1·edge. Rebasing prev into cell 0 gives
        // offset −0.1·edge, so the blend stays continuous across the boundary (no jump). Edge-relative, so
        // it holds at the real FINE edge (2⁻¹⁰ m) — use the constant, never a hard-coded literal.
        let edge = FINE_CELL_EDGE_M;
        let sys = FrameRef::SystemSpace { system_seed: 1 };
        let prev = StampedPose {
            frame: sys,
            pos: LatticePos::at(I64Vec3::new(-1, 0, 0), DVec3::new(0.9 * edge, 0.0, 0.0)),
            vel: DVec3::ZERO,
            orient: DQuat::IDENTITY,
            universe_tick: UniverseTick(10),
        };
        let current = StampedPose {
            frame: sys,
            pos: LatticePos::at(I64Vec3::ZERO, DVec3::new(0.1 * edge, 0.0, 0.0)),
            vel: DVec3::ZERO,
            orient: DQuat::IDENTITY,
            universe_tick: UniverseTick(11),
        };
        let mut track = EntityTrack::new(prev);
        track.observe(current);
        // At the prev edge → prev rebased into current's cell: offset −0.1·edge, cell 0.
        let at_prev = track.sample(10.0);
        assert_eq!(at_prev.cell, I64Vec3::ZERO);
        assert!((at_prev.pos.x - (-0.1 * edge)).abs() < 1e-12);
        // At the current edge → current's own offset, cell 0.
        let at_current = track.sample(11.0);
        assert_eq!(at_current.cell, I64Vec3::ZERO);
        assert!((at_current.pos.x - 0.1 * edge).abs() < 1e-12);
        // Midpoint → the true geometric midpoint (0.0), no cell-boundary jump.
        let mid = track.sample(10.5);
        assert!((mid.cell.x as f64 * edge + mid.pos.x).abs() < 1e-12);
    }

    #[test]
    fn current_render_pose_carries_the_leading_edge_cell_and_offset() {
        use vd_core::pose::LatticePos;
        let p = StampedPose {
            frame: FrameRef::SystemSpace { system_seed: 1 },
            pos: LatticePos::at(I64Vec3::new(3, -4, 5), DVec3::new(0.25, 0.0, 0.0)),
            vel: DVec3::ZERO,
            orient: DQuat::IDENTITY,
            universe_tick: UniverseTick(7),
        };
        let rp = EntityTrack::new(p).current_render_pose();
        assert_eq!(rp.cell, I64Vec3::new(3, -4, 5));
        assert_eq!(rp.pos, DVec3::new(0.25, 0.0, 0.0));
    }

    /// THE SIBLING'S BLEND: a sibling at rest in its parent's frame rides the parent's arc when the
    /// origin turns (the plain blend cuts the chord); a sibling spinning in place under a still
    /// parent keeps its centre and slerps its facing; the plain blend where the parent's window
    /// lacks the tick, where nothing turns, or where one pose stands alone.
    #[test]
    fn a_sibling_rides_its_parents_arc_and_keeps_its_centre_under_its_own_spin() {
        let flat = |p: &RenderPose| {
            vd_core::pose::LatticePos::at(p.cell, p.pos)
                .delta_m(vd_core::pose::LatticePos::default(), p.tier)
        };
        let frame = FrameRef::SystemSpace { system_seed: 1 };
        let r = 6_371_000.0;
        let turned = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2);
        // The parent (a planet 6 371 km ahead) as the origin yaws +90° between the ticks.
        let p0 = StampedPose::at_rest(frame, DVec3::new(0.0, 0.0, -r), UniverseTick(10));
        let mut p1 = StampedPose::at_rest(frame, DVec3::new(r, 0.0, 0.0), UniverseTick(20));
        p1.orient = turned;
        let mut parent = EntityTrack::new(p0);
        parent.observe(p1);
        // A sibling 1 000 m from the parent along the parent's own +X, at rest in the parent's
        // frame: in the window it stands at the parent's centre plus the parent's facing times X.
        let x = DVec3::new(1_000.0, 0.0, 0.0);
        let s0 = StampedPose::at_rest(frame, DVec3::new(0.0, 0.0, -r) + x, UniverseTick(10));
        let mut s1 = StampedPose::at_rest(
            frame,
            DVec3::new(r, 0.0, 0.0) + turned * x,
            UniverseTick(20),
        );
        s1.orient = turned;
        let mut sibling = EntityTrack::new(s0);
        sibling.observe(s1);
        let via = sibling.sample_via_parent(&parent, 15.0);
        let parent_mid = parent.sample_arc(15.0);
        let expected = flat(&parent_mid) + parent_mid.orient * x;
        let arc_error = (flat(&via) - expected).length();
        assert!(
            arc_error < 1e-3,
            "the sibling rides the parent's arc: {arc_error}"
        );
        // The chord falls short of the arc's radius; the sibling's blend does not.
        let chord = sibling.sample(15.0);
        assert!((flat(&chord) - expected).length() > 1_000_000.0);
        // A sibling spinning in place under a still parent: the centre stays, the facing turns.
        let still = EntityTrack::new(StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(10)));
        let mut still_parent = still;
        still_parent.observe(StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(20)));
        let spot = DVec3::new(500.0, 0.0, 0.0);
        let mut w0 = StampedPose::at_rest(frame, spot, UniverseTick(10));
        w0.orient = DQuat::IDENTITY;
        let mut w1 = StampedPose::at_rest(frame, spot, UniverseTick(20));
        w1.orient = turned;
        let mut spinning = EntityTrack::new(w0);
        spinning.observe(w1);
        let mid = spinning.sample_via_parent(&still_parent, 15.0);
        let centre = flat(&mid);
        assert!(
            (centre - spot).length() < 1e-9,
            "the centre stays: {centre:?}"
        );
        assert!(mid.orient.angle_between(DQuat::IDENTITY) > 0.1);
        // The parent's window lacks the tick: the plain blend.
        let late_parent =
            EntityTrack::new(StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(20)));
        assert_eq!(
            spinning.sample_via_parent(&late_parent, 15.0),
            spinning.sample(15.0)
        );
        // Nothing turns, or one pose alone: the plain blend.
        let mut straight = EntityTrack::new(pose_at(10, 100.0));
        straight.observe(pose_at(20, 200.0));
        assert_eq!(
            straight.sample_via_parent(&still_parent, 15.0),
            straight.sample(15.0)
        );
        let one = EntityTrack::new(pose_at(10, 100.0));
        assert_eq!(one.sample_via_parent(&still_parent, 10.0), one.sample(10.0));
    }

    /// Before the sibling's window (the cursor older than its oldest pose) both bracket ends are
    /// the oldest pose, and the blend through the parent is the plain sample — the parent's arc
    /// has nothing to add between two equal ticks.
    #[test]
    fn a_siblings_blend_before_its_window_is_the_plain_sample() {
        let frame = FrameRef::SystemSpace { system_seed: 1 };
        let p0 = StampedPose::at_rest(frame, DVec3::new(0.0, 0.0, -10.0), UniverseTick(10));
        let mut p1 = StampedPose::at_rest(frame, DVec3::new(10.0, 0.0, 0.0), UniverseTick(20));
        p1.orient = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2);
        let mut parent = EntityTrack::new(p0);
        parent.observe(p1);
        let s0 = StampedPose::at_rest(frame, DVec3::new(1.0, 0.0, -10.0), UniverseTick(10));
        let s1 = StampedPose::at_rest(frame, DVec3::new(10.0, 0.0, 1.0), UniverseTick(20));
        let mut sibling = EntityTrack::new(s0);
        sibling.observe(s1);
        assert_eq!(sibling.sample_via_parent(&parent, 5.0), sibling.sample(5.0));
    }

    /// A parent whose stated facing is the zero quaternion (unnormalisable) reads as unturned in
    /// the blend: the sibling's pose stays finite and its facing stays a unit quaternion.
    #[test]
    fn a_parent_with_a_zero_facing_blends_finite() {
        let frame = FrameRef::SystemSpace { system_seed: 1 };
        let zero = DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let mut p0 = StampedPose::at_rest(frame, DVec3::new(0.0, 0.0, -10.0), UniverseTick(10));
        p0.orient = zero;
        let mut p1 = StampedPose::at_rest(frame, DVec3::new(10.0, 0.0, 0.0), UniverseTick(20));
        p1.orient = zero;
        let mut parent = EntityTrack::new(p0);
        parent.observe(p1);
        let s0 = StampedPose::at_rest(frame, DVec3::new(1.0, 0.0, -10.0), UniverseTick(10));
        let s1 = StampedPose::at_rest(frame, DVec3::new(11.0, 0.0, 0.0), UniverseTick(20));
        let mut sibling = EntityTrack::new(s0);
        sibling.observe(s1);
        let via = sibling.sample_via_parent(&parent, 15.0);
        assert!(via.pos.is_finite(), "{via:?}");
        let facing_len = via.orient.length();
        assert!((facing_len - 1.0).abs() < 1e-9, "{facing_len}");
    }

    /// A finite facing that is not a unit (a zero quaternion) reads as identity on the arc: the
    /// centre stays finite and on the plain blend.
    #[test]
    fn a_zero_facing_reads_as_identity_on_the_arc() {
        let mut zeroed = pose_at(10, 100.0);
        zeroed.orient = DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let mut track = EntityTrack::new(zeroed);
        track.observe(pose_at(20, 200.0));
        let arc = track.sample_arc(15.0);
        assert!(arc.pos.is_finite());
        assert_eq!(arc.orient, DQuat::IDENTITY);
        // The same point in metres (the arc's lattice normalizes the cell and offset its own way).
        let flat = |p: &RenderPose| {
            vd_core::pose::LatticePos::at(p.cell, p.pos)
                .delta_m(vd_core::pose::LatticePos::default(), p.tier)
        };
        assert!((flat(&arc) - flat(&track.sample(15.0))).length() < 1e-9);
    }

    /// THE ARC (item 21): with identity facings the arc sample IS the plain blend, bit for bit,
    /// and so is a one-pose window; with a turning origin the blended centre stays on the arc at
    /// the row's radius where the chord's midpoint falls short, and the facing is halfway.
    #[test]
    fn the_arc_sample_is_the_plain_blend_without_a_turn_and_the_arc_with_one() {
        let flat = |p: &RenderPose| {
            vd_core::pose::LatticePos::at(p.cell, p.pos)
                .delta_m(vd_core::pose::LatticePos::default(), p.tier)
        };
        let mut straight = EntityTrack::new(pose_at(10, 100.0));
        straight.observe(pose_at(20, 200.0));
        for cursor in [5.0, 10.0, 12.5, 15.0, 20.0, 25.0] {
            assert_eq!(straight.sample_arc(cursor), straight.sample(cursor));
        }
        let r = 6_371_000.0;
        let frame = FrameRef::SystemSpace { system_seed: 1 };
        let turned = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2);
        // One pose, turned: the plain blend as well.
        let mut lone = StampedPose::at_rest(frame, DVec3::new(r, 0.0, 0.0), UniverseTick(10));
        lone.orient = turned;
        let one = EntityTrack::new(lone);
        assert_eq!(one.sample_arc(10.0), one.sample(10.0));
        // The origin yaws +90° about Y between the ticks: the planet 6 371 km ahead (−Z) is
        // then 6 371 km to the right (+X), and its frame reads turned by −90° in the window.
        let before = StampedPose::at_rest(frame, DVec3::new(0.0, 0.0, -r), UniverseTick(10));
        let mut after = StampedPose::at_rest(frame, DVec3::new(r, 0.0, 0.0), UniverseTick(20));
        after.orient = turned;
        let mut track = EntityTrack::new(before);
        track.observe(after);
        let arc = track.sample_arc(15.0);
        let chord = track.sample(15.0);
        let arc_c = flat(&arc);
        let chord_c = flat(&chord);
        assert!(
            (arc_c.length() - r).abs() < 1e-3,
            "the arc keeps the radius: {arc_c:?}"
        );
        assert!(
            (chord_c.length() - r * std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3,
            "the chord falls short: {chord_c:?}"
        );
        let halfway = DVec3::new(
            r * std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            -r * std::f64::consts::FRAC_1_SQRT_2,
        );
        assert!((arc_c - halfway).length() < 1e-3, "{arc_c:?}");
        let half_turn = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_4);
        assert!(arc.orient.dot(half_turn).abs() > 1.0 - 1e-12);
        assert_eq!((arc.frame, arc.tier), (frame, stated_tier(frame)));
        // Past the window the arc clamps like the blend: the newest pose itself.
        let end = track.sample_arc(30.0);
        assert!((flat(&end) - DVec3::new(r, 0.0, 0.0)).length() < 1e-3);
    }
}
