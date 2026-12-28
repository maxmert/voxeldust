//! The client's DELIVERED world view — decoded snapshots only, wire truth (the
//! same honesty rule as the `WireMonitor`: the client renders what it was actually
//! sent, never internal hope).
//!
//! ## Pure renderer — ONE track per `EntityId` in each realm, latest-wins (S6; F8-16a)
//! The client is a PURE RENDERER that never learns which node owns an entity: a row names the
//! entity and the realm in whose frame its pose is stated, and nothing else. ★ F8-16a (ruling PH83): the tracks are
//! kept by that realm. At a crossing the player's own figure comes from two computers for some ticks, in two frames: the
//! copy in the last realm and the figure in the new one. Each of them is a whole track of its own, and the picture that is
//! drawn decides which one the player sees ([`crate::pictures::Pictures`]). So no row of one realm is ever drawn in
//! another one's frame. A figure that the player left behind goes with its realm.
//! A re-home inside one realm changes the computer and not the frame, so the figure keeps arriving into the SAME track.
//! `held_subs` stays a SET on the client: at a crossing it holds the subscriptions of both realms.
//!
//! ## Track eviction — a sound signal, or FIVE SECONDS OF PICTURES (★ amended by F8-16c, ruling PH83)
//! Absence from ONE datagram says nothing: snapshots ride UNRELIABLE datagrams, so an entity merely
//! ABSENT from one frame is indistinguishable from packet loss — evicting on it would delete live
//! entities. ★ But a computer names each figure in the player's reach at each tick. So a figure that the pictures of its
//! realm leave out for five seconds is not there ([`LEFT_OUT_S`]): it left the player's reach, or the word that it left was
//! lost with the line between two computers.
//! The other signals that bound the view to its live set:
//!   * per-ENTITY teardown — [`DeliveredView::remove_entity`], driven by the reliable
//!     `EventMsg::EntityRemoved` (S6): the server-authoritative "this entity left your view"
//!     signal. With per-ENTITY tracks this is THE eviction primitive (a de-owned copy the
//!     send-once server no longer streams). ★ F8-16a: a figure that left is drawn up to its last row, and goes some ticks later.
//!   * per-SUB drop — [`DeliveredView::drop_sub`], driven by the reliable
//!     `SubscriptionClosing`: forgets that sub's staleness high-water so a re-opened sub id
//!     is not rejected as stale. It evicts no track.
//!   * per-REALM end — `DeliveredView::keep`: a realm that no picture shows any more, and of which nothing came for some
//!     ticks, goes with all its figures.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose};
use vd_core::{EntityId, UniverseTick};
use vd_wire::channels::{FrameOrder, SnapshotDatagram, SnapshotVerdict, SubId, classify_snapshot};

use crate::interp::{EntityTrack, RenderPose, census};
use crate::tick_to_f64;

/// The inert per-row "authoritative sub" a pure-renderer client reports for its diagnosis
/// surface (`DevEntityRow.authoritative_sub`): a node-agnostic client no longer has a
/// per-entity authoritative sub, so [`DeliveredView::rendered`] reports this constant. Kept
/// as a stable diagnostic field (not deleted) so `vdctl`/process-parity decode unchanged.
pub const RENDERED_SUB: SubId = SubId(0);

/// How long (in SECONDS) a removed entity's resurrect guard outlives its removal, measured against
/// the newest APPLIED snapshot tick at the wire-taught tick rate. DERIVED, not fitted: the guard
/// exists for the unreliable lane's reorder window, whose client-side model is the interpolation
/// buffer (`ClientInterpTuning`, 100–150 ms — anything later is unusable to the interpolator), with
/// one order of magnitude of headroom for a genuinely pathological link: 0.15 s × 10. Converting at
/// the ACTUAL rate (not the compiled default) keeps the wall-clock meaning when the cluster runs
/// faster or slower than 20 Hz.
const RESURRECT_GUARD_S: f64 = 1.5;

/// ★ FOR HOW LONG THE PICTURES OF ITS REALM LEAVE A FIGURE OUT BEFORE IT IS NOT THERE (F8-16c, ruling PH83; the step 1 plan's
/// §3.125, rule B-1), in SECONDS of pictures at the wire-taught tick rate: the time after which the game's network takes a
/// silent computer for gone. It counts pictures and not time, so a computer that says nothing loses nobody.
///
/// It is the only way in which a figure that left the player's REACH goes: it is about one pixel large there, and no word
/// says it. And it is the net under the word that a figure left the REALM ([`DeliveredView::remove_entity`]).
///
/// **Example.** A friend logs out while the cable between System 7's computer and the gateway is cut for ten minutes, so the word
/// of it is lost. The cable comes back, and five seconds later the friend's figure is gone. Before, it stood there for as long
/// as the player stayed in System 7.
const LEFT_OUT_S: f64 = 5.0;

/// One figure in one realm.
#[derive(Clone, Copy, Debug)]
struct Figure {
    track: EntityTrack,
    /// ★ How many pictures of its realm had come when its newest row came ([`Space::pictures`]).
    seen: u64,
    /// ★ A computer said that the figure left, and no newer row of it came here since ([`DeliveredView::remove_entity`]).
    left: bool,
}

impl Figure {
    /// Whether it is drawn at `cursor`: a figure that left is there up to its last row.
    fn is_there(&self, cursor: f64) -> bool {
        !self.left | (cursor <= tick_to_f64(self.track.newest_tick()))
    }
}

/// The figures of one realm: each entity once.
#[derive(Clone, Debug, Default)]
struct Space {
    figures: BTreeMap<EntityId, Figure>,
    /// The newest tick that came of any of them.
    newest: UniverseTick,
    /// ★ HOW MANY PICTURES OF THIS REALM CAME (F8-16c): the ticks of which at least one datagram names somebody here. (A datagram
    /// behind a newer tick counts for none.)
    pictures: u64,
}

impl Space {
    /// A row of `entity` came. `is_before` says that a newer word ended this figure ([`DeliveredView::removed_at`]).
    ///
    /// ★ The first row of a new tick closes the picture before it. So each figure that `life` whole pictures left out goes
    /// now, but never `own`, the player's own one. One pass over the figures for each tick, as its rows are.
    fn hears(
        &mut self,
        entity: EntityId,
        pose: StampedPose,
        is_before: bool,
        moment: Option<f64>,
        (own, life): (Option<EntityId>, u64),
    ) {
        if pose.universe_tick > self.newest {
            self.newest = pose.universe_tick;
            self.pictures += 1;
            let pictures = self.pictures;
            let is_named = |figure: &Figure| figure.seen + life >= pictures;
            self.figures
                .retain(|entity, figure| is_named(figure) | (own == Some(*entity)));
        }
        let seen = self.pictures;
        let figure = self.figures.entry(entity).or_insert(Figure {
            track: EntityTrack::new(pose),
            seen,
            left: false,
        });
        figure.track.observe_at(pose, moment);
        figure.seen = seen;
        figure.left &= is_before;
    }
}

/// The way that the player's own figure faces at a moment; and in the three rows round it, with the tick of the last one.
pub(crate) type OwnFacing = (DQuat, ([DQuat; 3], UniverseTick));

/// The decoded, delivered world view.
#[derive(Clone, Debug, Default)]
pub struct DeliveredView {
    /// ★ THE FIGURES BY THE REALM IN WHOSE FRAME THEY ARE STATED (F8-16a), each entity once in each of them (latest-wins).
    spaces: BTreeMap<RealmId, Space>,
    /// Per-sub staleness high-water for the §6.3 gate — `held_subs` stays a SET (multi-realm
    /// AoI), so a strictly-older frame on a given sub is still dropped per sub ([`FrameOrder`]).
    high_water: BTreeMap<SubId, FrameOrder>,
    own_entity: Option<EntityId>,
    stale_frames_dropped: u64,
    /// FAULT count: delivered poses that carried a non-finite (NaN/Inf) component and had
    /// to be sanitized at ingress. A corrupt/diverged sender is a real fault, so it is
    /// COUNTED (not silently fixed) — the codebase's "never silent" discipline.
    nonfinite_poses: u64,
    /// THE RESURRECT GUARD (the remove message, proto_minor 14): per removed entity, the universe
    /// tick its removal was stamped at. The reliable removal races the unreliable snapshot lane, so
    /// a straggler row for a removed entity whose stamp is `<= at` is refused here — without this,
    /// one reordered datagram silently re-creates the track the removal just evicted, and it
    /// freezes forever (the exact defect the remove message exists to close). A STRICTLY NEWER row
    /// is a genuine return (the player flew back): it folds normally. ★ F8-16a: the guard stays for the copy in the other
    /// realm, and a straggler of a track that is still held goes into that track, which ends all the same. Bounded:
    /// entries older than the newest applied tick by more than [`RESURRECT_GUARD_TICKS`] are pruned
    /// (any row that stale is unusable to the interpolator regardless).
    removed_at: BTreeMap<EntityId, UniverseTick>,
    /// Rows refused by the resurrect guard — a straggler for a removed entity. Non-zero right
    /// after a removal is normal (the unreliable lane drains); growth at steady state means a
    /// shard keeps emitting an entity it told us was removed.
    resurrect_rows_dropped: u64,
    /// The universe-tick rate the wire taught this client (`ServerControlMsg::UniverseRate`) —
    /// what converts [`RESURRECT_GUARD_S`] into ticks. `None` until taught; the guard prune then
    /// converts at the tuning DEFAULT rate, which is only ever wrong by the same factor the
    /// render cursor is until the same message arrives.
    tick_hz: Option<f64>,
    /// The moment that is drawn ([`crate::pictures::Pictures::stands_at`]).
    moment: Option<f64>,
}

impl DeliveredView {
    /// The moment that is drawn when the next rows come.
    pub(crate) fn stands_at(&mut self, moment: Option<f64>) {
        self.moment = moment;
    }

    /// Fold one delivered snapshot in, through the shared §6.3 gate
    /// ([`classify_snapshot`]): apply the entities into the tracks of the realm that each row is stated in (latest-wins)
    /// or count the drop. `held_subs` is the SET of subscriptions the client currently holds: a frame on ANY held sub is
    /// admitted; a frame on a sub the client does not hold drops. A new owner in the same realm keeps folding into the
    /// SAME track, no matter which sub now carries it.
    /// Returns the verdict so the caller anchors the render clock only on `Apply`.
    pub fn on_snapshot(
        &mut self,
        held_subs: &std::collections::BTreeSet<SubId>,
        snap: SnapshotDatagram,
    ) -> SnapshotVerdict {
        let high_water = self.high_water.get(&snap.sub).copied();
        let order = snap.order();
        let verdict = classify_snapshot(held_subs, high_water, snap.sub, order);
        match verdict {
            SnapshotVerdict::Apply => {
                self.high_water.insert(snap.sub, order);
                let ends = (self.own_entity, self.left_out_pictures());
                for entity in snap.entities {
                    // THE RESURRECT GUARD (see `removed_at`): a row at or before the entity's
                    // removal is the straggler the reliable removal already superseded — refused,
                    // counted, where the figure is gone already. A strictly newer row is a genuine return: it folds.
                    let realm = entity.pose.frame.realm();
                    let guard = self.removed_at.get(&entity.entity);
                    let is_before = guard.is_some_and(|at| entity.pose.universe_tick <= *at);
                    let space = self.spaces.get(&realm);
                    let is_held = space.is_some_and(|s| s.figures.contains_key(&entity.entity));
                    if is_before & !is_held {
                        self.resurrect_rows_dropped += 1;
                        continue;
                    }
                    // Sanitize at the decode-ingress chokepoint: a corrupt/diverged
                    // sender could ship a non-finite pose, which must never reach the
                    // render transforms (it would poison the scene). Guarding here keeps
                    // EVERY downstream consumer (interp, render snapshot, DevState) finite.
                    // A sanitized pose is a real FAULT — count it (never silently fix).
                    let raw = entity.pose;
                    let pose = raw.sanitized();
                    if pose != raw {
                        self.nonfinite_poses += 1;
                    }
                    let space = self.spaces.entry(realm).or_default();
                    space.hears(entity.entity, pose, is_before, self.moment, ends);
                }
                // BOUND the resurrect guard, honestly: the prune trades an unbounded map for a
                // bounded re-open window. An entry older than the window CAN in principle still
                // matter (there is no second removal to re-evict a post-prune straggler), so the
                // window is sized in wall-clock terms — the transport-reorder bound, ten times
                // the interpolation buffer — at the tick rate the wire actually TAUGHT this
                // client (`set_tick_hz`), not a compiled-in default. A datagram held longer than
                // that by any real transport is a fault; the frozen figure it would draw is that
                // fault surfacing, counted at the shard as it keeps NOT emitting the entity.
                // ★ An entry whose figure is still held stays until [`DeliveredView::keep`] forgets the figure: the picture can
                // stand for longer than the window while the rows go on (F8-16a; FOUND by a reader).
                let horizon = snap
                    .universe_tick
                    .0
                    .saturating_sub(self.resurrect_guard_ticks());
                let spaces = &self.spaces;
                let left = |figure: &Figure| figure.left;
                self.removed_at.retain(|entity, at| {
                    let mut figures = spaces.values().filter_map(|s| s.figures.get(entity));
                    (at.0 >= horizon) | figures.any(left)
                });
            }
            SnapshotVerdict::DropForeignSub | SnapshotVerdict::DropStale => {
                self.stale_frames_dropped += 1;
            }
        }
        verdict
    }

    /// Record which entity is THIS client's own avatar (from the node-agnostic
    /// `ServerControlMsg::OwnEntity`). It names ONLY the entity — never a sub / owning node —
    /// so the pure-renderer client learns which entity to center on WITHOUT learning which
    /// shard simulates it.
    pub fn set_own_entity(&mut self, entity: EntityId) {
        self.own_entity = Some(entity);
    }

    /// Adopt the wire-taught universe-tick rate — the resurrect guard's seconds→ticks factor.
    pub fn set_tick_hz(&mut self, tick_hz: f64) {
        self.tick_hz = Some(tick_hz);
    }

    /// The wire-taught universe-tick rate (the tuning default until taught).
    pub(crate) fn tick_hz(&self) -> f64 {
        self.tick_hz
            .unwrap_or(crate::tuning::ClientInterpTuning::DEFAULT.tick_hz)
    }

    /// [`LEFT_OUT_S`] in pictures, at the wire-taught rate.
    fn left_out_pictures(&self) -> u64 {
        (LEFT_OUT_S * self.tick_hz()).ceil() as u64
    }

    /// [`RESURRECT_GUARD_S`] in ticks, at the wire-taught rate.
    fn resurrect_guard_ticks(&self) -> u64 {
        (RESURRECT_GUARD_S * self.tick_hz()).ceil() as u64
    }

    /// End one entity's tracks (from the reliable `EventMsg::EntityRemoved`) — the SOUND
    /// per-entity eviction signal (reliable + explicit, unlike datagram-absence). A remove for
    /// an entity we hold no track for still ARMS the resurrect guard (the removal may simply
    /// have outrun every row) — otherwise a harmless no-op. `at` is the removing shard's
    /// universe tick — see `removed_at` for the race it closes.
    ///
    /// ★ EACH TRACK ENDS AT ITS LAST ROW (F8-16a, ruling PH83; found by a review). The word does not say which realm the entity
    /// left, and some ticks behind a crossing the client holds the entity in two of them. So a track with no newer row than
    /// `at` is drawn up to its last row, and the next row of that realm lets it go on. The copy gets none, so it is gone
    /// from there on, and [`DeliveredView::keep`] forgets it.
    ///
    /// **Example.** Two players step out of a planet's realm together. Three ticks later the planet's computer says that the
    /// friend left it. The star system states the friend at each tick, so the friend goes on beside the player. Before,
    /// this word took the friend out of the star system too: he was gone for 50 ms, and then he stood 3.6 km ahead.
    ///
    /// `own_entity` is DELIBERATELY NOT cleared: the marker names IDENTITY, not presence, and nothing would ever say
    /// `OwnEntity` again. (The gateway tells no player the removal of the player's own figure: the realm that the player
    /// left removes the copy there, while the new one states the player at each tick.)
    pub fn remove_entity(&mut self, entity: EntityId, at: UniverseTick) {
        for space in self.spaces.values_mut() {
            if let Some(figure) = space.figures.get_mut(&entity) {
                figure.left |= figure.track.newest_tick() <= at;
            }
        }
        // Last-wins on the stamp: a second removal (the entity returned and left again) must
        // never REGRESS the guard to an older tick and re-open the straggler window.
        let guard = self.removed_at.entry(entity).or_insert(at);
        *guard = (*guard).max(at);
    }

    /// Forget a subscription's staleness high-water when the gateway RELIABLY closes it
    /// (`SubscriptionClosing`), so a later re-opened sub id is not rejected as stale. It does
    /// NOT evict entity tracks: another sub can bring figures of the same realm, and per-entity
    /// eviction is [`DeliveredView::remove_entity`]'s job (`EventMsg::EntityRemoved`). ★ F8-16a (D-4's residual, VU-6): the
    /// figures of a realm that the PLAYER left go with that realm (`DeliveredView::keep`). A close for a sub never
    /// delivered is a harmless no-op.
    pub fn drop_sub(&mut self, sub: SubId) {
        self.high_water.remove(&sub);
    }

    /// ★ THE REALMS THAT ARE STILL OF USE (F8-16a): the ones that a picture shows, and each other one of which something came
    /// since `oldest`: the player goes there, or the last realm still speaks. Every other one goes with its figures.
    ///
    /// **Example.** The player steps out of the hull. The pilot's figure in the hull's frame is drawn in the hull's picture up
    /// to its last tick, and some ticks later it goes with the hull's other figures.
    ///
    /// A figure that left before `oldest` goes too: nothing is drawn of it any more.
    pub(crate) fn keep(&mut self, shown: &[RealmId], oldest: UniverseTick) {
        self.spaces
            .retain(|realm, space| shown.contains(realm) || space.newest >= oldest);
        for (entity, _) in self.removed_at.iter().filter(|(_, at)| **at < oldest) {
            for space in self.spaces.values_mut() {
                let gone = space.figures.get(entity).is_some_and(|figure| figure.left);
                gone.then(|| space.figures.remove(entity));
            }
        }
    }

    /// ★ THE PLAYER CAME BACK TO `realm` AT `since` (F8-16a): each figure that did not come in this stay left while the player
    /// was out. A computer names every figure at every tick, and nobody told this client that the figure left.
    ///
    /// **Example.** The player steps out of the hull for half a second, and the friend in the hull logs out meanwhile. Before,
    /// the friend stood in the hull for as long as the player stayed there.
    pub(crate) fn forget_before(&mut self, realm: RealmId, since: UniverseTick) {
        let space = self.spaces.get_mut(&realm).into_iter();
        space.for_each(|space| {
            let figures = &mut space.figures;
            figures.retain(|_, figure| figure.track.newest_tick() >= since);
        });
    }

    /// The figures that stand in `realm` at `cursor`. With no realm: each figure once, by its newest row in any of them.
    fn tracks_in(&self, realm: Option<RealmId>, cursor: f64) -> Vec<(EntityId, &EntityTrack)> {
        let here = |at: &RealmId| realm.is_none_or(|realm| realm == *at);
        let spaces = self.spaces.iter().filter(|(at, _)| here(at));
        let figures = spaces.flat_map(|(_, space)| &space.figures);
        let mut newest: BTreeMap<EntityId, &EntityTrack> = BTreeMap::new();
        for (entity, figure) in figures.filter(|(_, figure)| figure.is_there(cursor)) {
            let kept = newest.entry(*entity).or_insert(&figure.track);
            if figure.track.newest_tick() > kept.newest_tick() {
                *kept = &figure.track;
            }
        }
        newest.into_iter().collect()
    }

    /// The player's own track in `realm` ([`DeliveredView::tracks_in`]'s rule for no realm).
    fn own_track(&self, realm: Option<RealmId>) -> Option<&EntityTrack> {
        let own = self.own_entity?;
        let here = |at: &RealmId| realm.is_none_or(|realm| realm == *at);
        let spaces = self.spaces.iter().filter(|(at, _)| here(at));
        let figures = spaces.filter_map(|(_, space)| space.figures.get(&own));
        let tracks = figures.filter(|figure| !figure.left).map(|f| &f.track);
        tracks.max_by_key(|track| track.newest_tick())
    }

    /// The render poses at `cursor`, each entity EXACTLY ONCE, where its newest row states it. A picture draws one realm's
    /// figures ([`crate::pictures::Drawn::figures`]).
    #[must_use]
    pub fn render(&self, cursor: f64) -> BTreeMap<EntityId, RenderPose> {
        let tracks = self.tracks_in(None, cursor).into_iter();
        tracks
            .map(|(entity, track)| (entity, track.sample(cursor)))
            .collect()
    }

    /// The poses at `cursor` of the figures that stand in `realm`, shaped for the dev-control diagnosis surface, which
    /// carries a per-row `authoritative_sub`. A node-agnostic client has no per-entity
    /// authoritative sub, so every row reports the inert [`RENDERED_SUB`] constant (kept so
    /// `vdctl`/process-parity decode the row unchanged). With no realm: [`DeliveredView::render`]'s figures.
    #[must_use]
    pub fn rendered_in(
        &self,
        realm: Option<RealmId>,
        cursor: f64,
    ) -> Vec<(EntityId, SubId, RenderPose)> {
        let tracks = self.tracks_in(realm, cursor).into_iter();
        tracks
            .map(|(entity, track)| (entity, RENDERED_SUB, track.sample(cursor)))
            .collect()
    }

    /// The newest tick of the player's own figure in `realm`, and whether the figure rests there ([`EntityTrack::rests`]).
    pub(crate) fn own_newest(&self, realm: Option<RealmId>) -> Option<(UniverseTick, bool)> {
        let track = self.own_track(realm)?;
        Some((track.newest_tick(), track.rests()))
    }

    /// The ticks of the two rows between which the player's own figure is drawn in `realm` at `cursor`.
    pub(crate) fn own_words(
        &self,
        realm: RealmId,
        cursor: f64,
    ) -> Option<(UniverseTick, UniverseTick)> {
        let track = self.own_track(Some(realm))?;
        Some(track.words_round(cursor))
    }

    /// The way that the player's own figure faces in `realm` at `cursor`; and in the three rows round it, the oldest first, with
    /// the tick of the last one ([`EntityTrack::three_round`]).
    pub(crate) fn own_facing(&self, realm: RealmId, cursor: f64) -> Option<OwnFacing> {
        let track = self.own_track(Some(realm))?;
        let rows = track.three_round(cursor);
        let next = rows[2].universe_tick;
        Some((
            track.sample(cursor).orient,
            (rows.map(|row| row.orient), next),
        ))
    }

    /// The first tick, not before `tick`, in which the player's own figure stands in `realm`.
    pub(crate) fn own_from(&self, realm: RealmId, tick: UniverseTick) -> Option<UniverseTick> {
        self.own_track(Some(realm))?.first_from(tick)
    }

    /// The frame that the player's own figure stands in, in `realm`; with no realm, by its newest row.
    pub(crate) fn own_frame(&self, realm: Option<RealmId>) -> Option<FrameRef> {
        self.own_track(realm).map(EntityTrack::current_frame)
    }

    #[must_use]
    pub fn own_entity(&self) -> Option<EntityId> {
        self.own_entity
    }

    /// The newest universe tick across every delivered entity track — the ENTITY feed's freshness as
    /// one number. SHAKE DIAGNOSIS: compared against the realm feed's equivalent, this is what shows
    /// whether the ground under a player and the player themselves are being drawn from the same
    /// moment. `None` before the first snapshot.
    #[must_use]
    pub fn newest_tick(&self) -> Option<vd_core::UniverseTick> {
        let figures = self.spaces.values().flat_map(|space| &space.figures);
        figures.map(|(_, figure)| figure.track.newest_tick()).max()
    }

    /// The subs that currently hold a delivered track for `entity` — a pure-renderer client
    /// keeps no track per sub, so this reports the inert [`RENDERED_SUB`]
    /// when a track exists and nothing otherwise. Retained as a read-only diagnosis surface
    /// (the transfer-gate anti-vacuity probe) whose semantics collapse with the send-once
    /// pure-renderer model: an entity either has a delivered track or it does not.
    #[must_use]
    pub fn subs_holding(&self, entity: EntityId) -> Vec<SubId> {
        let figures = self.spaces.values().filter_map(|s| s.figures.get(&entity));
        if figures.filter(|figure| !figure.left).count() > 0 {
            vec![RENDERED_SUB]
        } else {
            Vec::new()
        }
    }

    #[must_use]
    pub fn stale_frames_dropped(&self) -> u64 {
        self.stale_frames_dropped
    }

    /// SLICE 6 S5 — how the tracks classify at `cursor`: `(blended, clamped_old, clamped_new)`.
    /// A feed stuck on `clamped_old` is the condition that WAS the shake (the cursor falling behind
    /// the retained history, so nothing ever blends); `clamped_new` counts stalled/frozen tracks.
    #[must_use]
    pub fn window_census(&self, realm: Option<RealmId>, cursor: f64) -> (u32, u32, u32) {
        let tracks = self.tracks_in(realm, cursor).into_iter();
        census(tracks.map(|(_, track)| track.window_at(cursor)))
    }

    /// FAULT count of delivered poses that were non-finite and had to be sanitized.
    #[must_use]
    pub fn nonfinite_poses(&self) -> u64 {
        self.nonfinite_poses
    }

    /// Rows refused by the resurrect guard — see `removed_at`.
    #[must_use]
    pub fn resurrect_rows_dropped(&self) -> u64 {
        self.resurrect_rows_dropped
    }

    /// THE DRAWN POINT — and it is now a PASSTHROUGH, which is the whole of the client's job.
    ///
    /// Every chain of shards between the world and this session has already restated the value from the
    /// centre of the realm the session is standing in — each level subtracting the ONE placement it
    /// authored — so the number that arrives is already the number to draw. There is nothing to compose,
    /// nothing to fold, nothing to subtract, and no per-viewer derivation of any kind. What is left is a
    /// FLATTENING: a delivered position is an exact integer cell plus a metre offset, and the drawn point
    /// is the two added up, which is what `delta_m` from the identity is.
    ///
    /// It used to subtract a server-told RENDER ORIGIN: a pin realm's own absolute position, sent on the
    /// scene lane, because the server shipped every position measured from the universe root. That whole
    /// arrangement is gone — no realm has an absolute any more, because no realm is entitled to know where
    /// it sits — and with it goes the client's last piece of position arithmetic. If a subtraction ever
    /// reappears here, something upstream has started shipping numbers measured from somewhere other than
    /// the realm this session is in, and THAT is the bug to fix.
    ///
    /// THE UNIT IS TOLD, NOT CHOSEN. Adding the cell in needs metres-per-cell, and that is `pose.tier` —
    /// stamped onto the render pose from the label the shipper attached to this very value (see
    /// [`crate::interp::stated_tier`]). This function looks up nothing: it multiplies by what it was
    /// handed. Picking the unit here instead, from whatever frame name happened to ride along, is wrong by
    /// a light-year per cell the first time a galaxy-tier value reaches a client standing in a system.
    #[must_use]
    pub fn world_pos(&self, pose: &RenderPose) -> DVec3 {
        LatticePos::at(pose.cell, pose.pos).delta_m(LatticePos::default(), pose.tier)
    }
}

#[cfg(test)]
mod tests {
    /// Flatten a RenderPose to world metres (normalized lattice since the cell activation).
    fn rpw(p: &crate::interp::RenderPose) -> DVec3 {
        vd_core::pose::LatticePos::at(p.cell, p.pos)
            .delta_m(vd_core::pose::LatticePos::default(), p.tier)
    }

    use super::*;
    use std::collections::BTreeSet;
    use vd_core::entity_kind::EntityKind;
    use vd_core::pose::{FrameRef, StampedPose};
    use vd_core::{TickId, UniverseTick};
    use vd_wire::channels::EntitySnap;

    mod left_out;

    /// A single-element held-sub set (the common single-subscription case).
    fn s(sub: SubId) -> BTreeSet<SubId> {
        BTreeSet::from([sub])
    }

    fn ent(seq: u64) -> EntityId {
        EntityId::pack(EntityKind::Player, 1, seq, seq as u32)
    }

    fn snap(
        sub: SubId,
        frame_id: u64,
        tick: u64,
        entities: Vec<(EntityId, f64)>,
    ) -> SnapshotDatagram {
        SnapshotDatagram {
            sub,
            frame_id,
            source_tick: TickId(1),
            universe_tick: UniverseTick(tick),
            entities: entities
                .into_iter()
                .map(|(entity, x)| EntitySnap {
                    entity,
                    pose: StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 1 },
                        DVec3::new(x, 0.0, 0.0),
                        UniverseTick(tick),
                    ),
                })
                .collect(),
        }
    }

    #[test]
    fn applied_snapshots_build_tracks_and_render_once_per_entity() {
        let mut view = DeliveredView::default();
        let held = s(SubId(0));
        view.on_snapshot(
            &held,
            snap(SubId(0), 1, 10, vec![(ent(1), 0.0), (ent(2), 100.0)]),
        );
        view.on_snapshot(
            &held,
            snap(SubId(0), 2, 12, vec![(ent(1), 10.0), (ent(2), 110.0)]),
        );
        let rendered = view.render(11.0); // tick-11 cursor → window midpoint
        assert_eq!(rendered.len(), 2);
        assert_eq!(rpw(&rendered[&ent(1)]), DVec3::new(5.0, 0.0, 0.0));
        assert_eq!(rpw(&rendered[&ent(2)]), DVec3::new(105.0, 0.0, 0.0));
        assert_eq!(view.stale_frames_dropped(), 0);
        // world_pos is a passthrough: the pose ships already measured from the realm this session is in.
        assert_eq!(
            view.world_pos(&rendered[&ent(1)]),
            DVec3::new(5.0, 0.0, 0.0)
        );
    }

    /// ★ G-NEW-SHARD at the client (F4; ruling PH50; the step 1 plan's §3.80): a shard that starts again under its own
    /// number counts its frames from 0, on the subscription that its old process had.
    ///
    /// Example: System 7's shard dies at its frame 254 and starts again. The player is back in System 7, and the client draws
    /// it from the new process's first frame. A late frame of the old process changes nothing.
    #[test]
    fn the_picture_of_a_shard_that_starts_again_goes_on() {
        let mut view = DeliveredView::default();
        let held = s(SubId(0));
        let drawn = |view: &DeliveredView, tick: f64| rpw(&view.render(tick)[&ent(1)]).x;
        view.on_snapshot(&held, snap(SubId(0), 254, 1_300, vec![(ent(1), 1.0)]));
        assert_eq!(
            view.on_snapshot(&held, snap(SubId(0), 0, 1_365, vec![(ent(1), 5.0)])),
            SnapshotVerdict::Apply,
            "the first frame of the new process is the newer one",
        );
        assert_eq!(drawn(&view, 1_365.0), 5.0);
        assert_eq!(
            view.on_snapshot(&held, snap(SubId(0), 255, 1_301, vec![(ent(1), 9.0)])),
            SnapshotVerdict::DropStale,
            "a late frame of the old process is the older one",
        );
        assert_eq!(
            view.on_snapshot(&held, snap(SubId(0), 1, 1_366, vec![(ent(1), 6.0)])),
            SnapshotVerdict::Apply,
        );
        assert_eq!(
            (drawn(&view, 1_366.0), view.stale_frames_dropped()),
            (6.0, 1)
        );
    }

    #[test]
    fn drop_sub_forgets_only_the_high_water_and_keeps_entity_tracks() {
        // The pure-renderer drop_sub forgets a sub's STALENESS high-water (so a re-opened sub id
        // is not rejected as stale) but does NOT evict entity tracks — those are EntityId-keyed and
        // per-entity eviction is remove_entity's job (EventMsg::EntityRemoved).
        let mut view = DeliveredView::default();
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 5, 10, vec![(ent(1), 1.0)]));
        assert_eq!(view.render(10.0).len(), 1);

        // Drop sub 0: the entity track SURVIVES (tracks are not sub-keyed), only the high-water is
        // forgotten — so a re-opened sub 0 with a LOW frame_id is admitted, not rejected as stale.
        view.drop_sub(SubId(0));
        assert_eq!(
            view.render(10.0).len(),
            1,
            "entity track survives a drop_sub"
        );
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 1, 12, vec![(ent(2), 3.0)]));
        assert!(
            view.render(12.0).contains_key(&ent(2)),
            "the low frame_id is admitted after the high-water was forgotten"
        );
        // Dropping a sub that was never delivered is a harmless no-op.
        view.drop_sub(SubId(7));
    }

    #[test]
    fn world_pos_draws_what_it_is_handed_and_never_composes() {
        use glam::DQuat;
        use vd_core::pose::Tier;
        // The server ships every position already measured from the realm this session stands in; world_pos
        // DRAWS it, IDENTICALLY for every frame kind — no compose, no per-frame branch, no
        // fallback-to-origin, no dependence on which realms are streamed, and no origin to subtract. A
        // cell-zero pose comes back BIT-EXACT. If this test ever needs an origin argument again, the server
        // has stopped converting.
        let view = DeliveredView::default();
        let pose = |frame: FrameRef, pos: DVec3| RenderPose {
            frame,
            cell: glam::I64Vec3::ZERO,
            pos,
            orient: DQuat::IDENTITY,
            tier: crate::interp::stated_tier(frame),
        };
        // Identity origin ⇒ pose.pos verbatim, for EVERY frame kind (a ShipLocal whose hull is undelivered no
        // longer gets special-cased — the client never composes).
        for (frame, pos) in [
            (
                FrameRef::SystemSpace { system_seed: 7 },
                DVec3::new(7.0, 0.0, 0.0),
            ),
            (
                FrameRef::GalaxySpace { galaxy_seed: 0 },
                DVec3::new(1.0, 2.0, 3.0),
            ),
            (
                FrameRef::PlanetCentered { planet_seed: 1 },
                DVec3::new(4.0, 0.0, 0.0),
            ),
            (
                FrameRef::AreaLocal {
                    planet_seed: 1,
                    area_seed: 2,
                },
                DVec3::new(5.0, 6.0, 7.0),
            ),
            (
                FrameRef::StationLocal { station_seed: 9 },
                DVec3::new(8.0, 0.0, 0.0),
            ),
            (
                FrameRef::ShipLocal { ship: ent(99) },
                DVec3::new(3.0, 0.0, 0.0),
            ),
        ] {
            assert_eq!(view.world_pos(&pose(frame, pos)), pos);
        }
        // The INTEGER CELL still reaches the drawn point: a pose three cells out draws three cell-edges
        // away, not at its bare metre remainder. That half of the arithmetic survives the removal of the
        // origin subtraction — it is a flattening, not a conversion.
        let edge = Tier::Fine.cell_edge_m();
        assert_eq!(
            view.world_pos(&RenderPose {
                frame: FrameRef::PlanetCentered { planet_seed: 1 },
                cell: glam::I64Vec3::new(3, 0, 0),
                pos: DVec3::new(4.0, 0.0, 0.0),
                orient: DQuat::IDENTITY,
                tier: Tier::Fine,
            }),
            DVec3::new(3.0 * edge + 4.0, 0.0, 0.0)
        );
    }

    /// THE SHIPPER DECIDES THE UNIT — and this is the assertion that can tell "told" from "guessed"
    /// apart, which a same-tier test never can.
    ///
    /// Two poses with the IDENTICAL frame label and the IDENTICAL integer cell, differing only in the
    /// unit that was stated for that cell, must draw a whole tier apart. A `world_pos` that picked the
    /// unit off the frame name (`FrameRef::tier`, which answers `Fine` for every in-system frame) would
    /// return the same point for both, and this fails by a factor of ~10^19. That is exactly the failure
    /// waiting for the first galaxy-tier value delivered under an in-system label.
    #[test]
    fn world_pos_multiplies_by_the_unit_it_was_told_not_by_one_it_picks() {
        use glam::DQuat;
        use vd_core::pose::{FINE_CELL_EDGE_M, Tier};
        let view = DeliveredView::default();
        let at = |tier| RenderPose {
            // The SAME label on both — so nothing about the label can explain the difference below.
            frame: FrameRef::SystemSpace { system_seed: 1 },
            cell: glam::I64Vec3::new(1, 0, 0),
            pos: DVec3::ZERO,
            orient: DQuat::IDENTITY,
            tier,
        };
        assert_eq!(
            view.world_pos(&at(Tier::Fine)),
            DVec3::new(FINE_CELL_EDGE_M, 0.0, 0.0)
        );
        assert_eq!(
            view.world_pos(&at(Tier::Galaxy)),
            DVec3::new(Tier::Galaxy.cell_edge_m(), 0.0, 0.0)
        );
    }

    #[test]
    fn foreign_sub_and_stale_frames_are_dropped_and_counted() {
        let mut view = DeliveredView::default();
        let held = s(SubId(0));
        view.on_snapshot(&held, snap(SubId(0), 5, 10, vec![(ent(1), 1.0)]));
        // Foreign sub: dropped.
        view.on_snapshot(&held, snap(SubId(3), 6, 11, vec![(ent(1), 9.0)]));
        // Strictly-older frame on the held sub: dropped.
        view.on_snapshot(&held, snap(SubId(0), 4, 9, vec![(ent(1), 9.0)]));
        assert_eq!(view.stale_frames_dropped(), 2);
        // Only the first frame applied: one track, frozen at its sole pose.
        assert_eq!(rpw(&view.render(10.0)[&ent(1)]), DVec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn a_non_finite_delivered_pose_is_sanitized_at_ingress() {
        // A corrupt sender ships NaN/Inf coordinates; the view must sanitize them at
        // ingress so the renderer never gets a poisoned transform.
        let mut view = DeliveredView::default();
        // Built RAW (LatticePos::at), never through the normalizing constructors: a hostile wire
        // pose carries whatever halves the sender wrote — normalizing an Inf here would saturate
        // the carry into a huge-but-finite cell and test the wrong thing.
        let pose = StampedPose {
            frame: FrameRef::SystemSpace { system_seed: 1 },
            pos: vd_core::pose::LatticePos::at(
                vd_core::glam::I64Vec3::new(0, 1024, 0),
                DVec3::new(f64::NAN, 0.0, f64::INFINITY),
            ),
            vel: DVec3::ZERO,
            orient: vd_core::glam::DQuat::IDENTITY,
            universe_tick: UniverseTick(10),
        };
        view.on_snapshot(
            &s(SubId(0)),
            SnapshotDatagram {
                sub: SubId(0),
                frame_id: 1,
                source_tick: TickId(1),
                universe_tick: UniverseTick(10),
                entities: vec![EntitySnap {
                    entity: ent(1),
                    pose,
                }],
            },
        );
        let rendered = view.render(10.0);
        let pos = rpw(&rendered[&ent(1)]);
        assert!(pos.is_finite(), "ingress sanitized the pose, got {pos:?}");
        assert_eq!(pos, DVec3::new(0.0, 1.0, 0.0));
        // The corruption is COUNTED, not silently fixed (the "never silent" rule).
        assert_eq!(view.nonfinite_poses(), 1);
        // A subsequent FINITE pose does NOT bump the fault counter.
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 2, 11, vec![(ent(1), 3.0)]));
        assert_eq!(view.nonfinite_poses(), 1, "a clean pose is not a fault");
    }

    #[test]
    fn own_entity_records_the_avatar_and_is_node_agnostic() {
        // OwnEntity names ONLY the entity — the pure-renderer own-avatar cue, with no sub/owner.
        let mut view = DeliveredView::default();
        assert_eq!(view.own_entity(), None);
        view.set_own_entity(ent(7));
        assert_eq!(view.own_entity(), Some(ent(7)));
        // Re-announcing (idempotent — the dest re-point re-confirms the same avatar) is a no-op.
        view.set_own_entity(ent(7));
        assert_eq!(view.own_entity(), Some(ent(7)));
    }

    const SYSTEM: FrameRef = FrameRef::SystemSpace { system_seed: 1 };
    const PLANET: FrameRef = FrameRef::PlanetCentered { planet_seed: 7 };

    /// The rows of one tick, each in the frame that it names.
    fn snap_in(
        sub: SubId,
        frame_id: u64,
        tick: u64,
        rows: Vec<(EntityId, FrameRef, f64)>,
    ) -> SnapshotDatagram {
        let at = UniverseTick(tick);
        let rows = rows.into_iter().map(|(entity, frame, x)| EntitySnap {
            entity,
            pose: StampedPose::at_rest(frame, DVec3::new(x, 0.0, 0.0), at),
        });
        SnapshotDatagram {
            sub,
            frame_id,
            source_tick: TickId(1),
            universe_tick: at,
            entities: rows.collect(),
        }
    }

    /// Where the figures of `realm` stand at their newest rows; with no realm, every figure once.
    fn stand_in(view: &DeliveredView, realm: Option<FrameRef>) -> Vec<(EntityId, f64)> {
        let rows = view.rendered_in(realm.map(|frame| frame.realm()), f64::INFINITY);
        let places = rows
            .into_iter()
            .map(|(entity, _, pose)| (entity, rpw(&pose).x));
        places.collect()
    }

    /// ★ EACH REALM HAS ITS OWN TRACK OF A FIGURE (F8-16a; ruling PH83; the step 1 plan's §3.124). It replaces the one-space
    /// rule of this lane and the pin of the old home's echo: they refused the last realm's rows, and so nobody could draw the
    /// last picture to its end.
    ///
    /// Example: the player steps out of System 1 onto Planet 7 at tick 11. System 1's shard goes on with its copy for some
    /// ticks. The copy's row of tick 12 goes into the track in System 1. The figure on the planet does not see it, and
    /// neither does a crate that stays in System 1.
    #[test]
    fn each_realm_has_its_own_track_of_a_figure() {
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        let (player, crate_, guard) = (ent(1), ent(2), ent(3));
        view.set_own_entity(player);
        let first = snap(
            SubId(0),
            1,
            10,
            vec![(player, 17.0), (crate_, 5.0), (guard, 1.0)],
        );
        view.on_snapshot(&both, first);
        let on_the_planet = vec![(player, PLANET, 0.4), (guard, PLANET, 0.7)];
        view.on_snapshot(&both, snap_in(SubId(1), 1, 11, on_the_planet));
        assert_eq!(
            view.own_frame(None),
            Some(PLANET),
            "the newest row says where"
        );
        view.on_snapshot(&both, snap(SubId(0), 2, 12, vec![(player, 17.4)]));

        let in_the_system = [(player, 17.4), (crate_, 5.0), (guard, 1.0)];
        assert_eq!(stand_in(&view, Some(SYSTEM)), in_the_system);
        assert_eq!(stand_in(&view, Some(PLANET)), [(player, 0.4), (guard, 0.7)]);
        let nowhere = FrameRef::StationLocal { station_seed: 9 };
        assert_eq!(stand_in(&view, Some(nowhere)), []);
        // With no realm named each figure comes once, by its newest row: the copy's tick 12, and the guard's tick 11.
        assert_eq!(
            stand_in(&view, None),
            [(player, 17.4), (crate_, 5.0), (guard, 0.7)]
        );

        // What a picture asks about the player's own figure in its realm.
        let (system, planet) = (SYSTEM.realm(), PLANET.realm());
        let newest = [system, planet, nowhere.realm()].map(|realm| view.own_newest(Some(realm)));
        // (One row alone does not say that the player rests.)
        let in_both = [
            Some((UniverseTick(12), false)),
            Some((UniverseTick(11), false)),
            None,
        ];
        assert_eq!(newest, in_both);
        assert_eq!(view.own_frame(Some(planet)), Some(PLANET));
        let from = |tick: u64| view.own_from(system, UniverseTick(tick));
        assert_eq!(
            [from(9), from(10), from(11), from(13)],
            [
                Some(UniverseTick(10)),
                Some(UniverseTick(10)),
                Some(UniverseTick(12)),
                None
            ],
        );
        assert_eq!(view.own_from(nowhere.realm(), UniverseTick(0)), None);
        // At tick 11 the copy in System 1 lies between its two poses. The two others there have one pose each, and it is over.
        assert_eq!(view.window_census(Some(system), 11.0), (1, 0, 2));
        assert_eq!(view.window_census(Some(planet), 10.0), (0, 2, 0));
    }

    /// ★ G-REMOVAL-ENDS (F8-16a; found by a review; the red run first): A REMOVAL ENDS EACH TRACK AT ITS LAST ROW, AND THE NEXT ROW
    /// LETS IT GO ON. The word does not say which realm the figure left.
    ///
    /// Example: a friend crosses from System 1 to Planet 7. Both state him in the ticks 10 to 12. At tick 12 System 1 says that
    /// he left it. He is drawn up to tick 12 in both. The planet's row of tick 13 comes, so he goes on there, and he is gone
    /// from System 1. A late row of tick 11 changes nothing. Some ticks later System 1 forgets him, and a row that comes later
    /// still is refused.
    #[test]
    fn g_removal_ends_each_track_at_its_last_row_and_the_next_row_lets_it_go_on() {
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        for tick in 10..=12 {
            let x = tick as f64;
            view.on_snapshot(&both, snap(SubId(0), tick, tick, vec![(ent(2), x)]));
            let there = snap_in(SubId(1), tick, tick, vec![(ent(2), PLANET, x + 100.0)]);
            view.on_snapshot(&both, there);
        }
        view.remove_entity(ent(2), UniverseTick(12));
        let at = |view: &DeliveredView, frame: FrameRef, moment: f64| {
            let rows = view.rendered_in(Some(frame.realm()), moment);
            rows.first().map(|(_, _, pose)| rpw(pose).x)
        };
        for (moment, here, there) in [
            (11.5, Some(11.5), Some(111.5)),
            (12.0, Some(12.0), Some(112.0)),
            (12.1, None, None),
        ] {
            assert_eq!(at(&view, SYSTEM, moment), here, "System 1 at {moment}");
            assert_eq!(at(&view, PLANET, moment), there, "the planet at {moment}");
        }
        assert_eq!(view.subs_holding(ent(2)), []);
        // The planet's next row, and a late one of System 1.
        view.on_snapshot(
            &both,
            snap_in(SubId(1), 13, 13, vec![(ent(2), PLANET, 113.0)]),
        );
        view.on_snapshot(&both, snap(SubId(0), 13, 11, vec![(ent(2), 11.0)]));
        assert_eq!(at(&view, PLANET, 12.5), Some(112.5));
        assert_eq!(at(&view, SYSTEM, 12.0), Some(12.0));
        assert_eq!(at(&view, SYSTEM, 12.1), None);
        assert_eq!(view.resurrect_rows_dropped(), 0);
        assert_eq!(view.subs_holding(ent(2)), [RENDERED_SUB]);
        // Twelve ticks later nothing draws tick 12 any more.
        let shown = [SYSTEM.realm(), PLANET.realm()];
        view.keep(&shown, UniverseTick(12));
        assert_eq!(at(&view, SYSTEM, 12.0), Some(12.0));
        view.keep(&shown, UniverseTick(13));
        assert_eq!(at(&view, SYSTEM, 12.0), None);
        assert_eq!(at(&view, PLANET, 13.0), Some(113.0));
        view.on_snapshot(&both, snap(SubId(0), 14, 12, vec![(ent(2), 12.0)]));
        assert_eq!(at(&view, SYSTEM, 12.0), None);
        assert_eq!(view.resurrect_rows_dropped(), 1);
    }

    /// A removal ends the tracks that are not newer than it. Example: System 1 says at tick 12 that the player left. The copy
    /// there goes, and the player's figure on Planet 7, which is at tick 13, stays.
    #[test]
    fn a_removal_ends_the_copy_and_not_the_figure_in_the_next_realm() {
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        view.set_own_entity(ent(1));
        view.on_snapshot(&both, snap(SubId(0), 1, 12, vec![(ent(1), 17.0)]));
        view.on_snapshot(&both, snap_in(SubId(1), 1, 13, vec![(ent(1), PLANET, 0.4)]));
        view.remove_entity(ent(1), UniverseTick(12));
        assert_eq!(stand_in(&view, Some(SYSTEM)), []);
        assert_eq!(stand_in(&view, Some(PLANET)), [(ent(1), 0.4)]);
        // The player comes back to System 1: its row is newer than the removal, so it is taken.
        view.on_snapshot(&both, snap(SubId(0), 2, 14, vec![(ent(1), 18.0)]));
        assert_eq!(stand_in(&view, Some(SYSTEM)), [(ent(1), 18.0)]);
        assert_eq!(view.resurrect_rows_dropped(), 0);
    }

    /// ★ THE FIGURES OF A REALM THAT THE PLAYER LEFT GO WITH IT (D-4's residual, VU-6). Before F8-16a they stayed for ever, at
    /// their old numbers, and were drawn in the next realm's frame.
    ///
    /// Example: the pilot steps out of the hull. The hull's picture is still drawn for some ticks, so the crew stays. Then no
    /// picture shows the hull. When nothing came of it for some ticks, the crew goes.
    #[test]
    fn a_realm_that_no_picture_shows_goes_with_its_figures() {
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        let station = FrameRef::StationLocal { station_seed: 9 };
        view.on_snapshot(&both, snap(SubId(0), 1, 10, vec![(ent(2), 5.0)]));
        view.on_snapshot(
            &both,
            snap_in(SubId(0), 2, 12, vec![(ent(3), station, 6.0)]),
        );
        view.on_snapshot(&both, snap_in(SubId(1), 1, 20, vec![(ent(4), PLANET, 7.0)]));
        let (system, planet) = (SYSTEM.realm(), PLANET.realm());
        // Both pictures of a crossing keep their realm, and the station's row of tick 12 is not old.
        view.keep(&[system, planet], UniverseTick(12));
        assert_eq!(stand_in(&view, None).len(), 3);
        view.keep(&[planet], UniverseTick(12));
        assert_eq!(stand_in(&view, None), [(ent(3), 6.0), (ent(4), 7.0)]);
        view.keep(&[planet], UniverseTick(13));
        assert_eq!(stand_in(&view, None), [(ent(4), 7.0)]);
    }

    /// ★ G-LEFT-FIGURE (F8-16a; FOUND by a reader; written before its run): a friend left at tick 10, and the rows of the others go
    /// on for two and a half seconds while the picture stands. Required: when the picture is past tick 10 the friend's figure
    /// is forgotten, and then the guard's entry too.
    ///
    /// PREDICTED on the text before: FAILS: the guard forgot the removal first, so the figure stays.
    ///
    /// **Example.** The gateway's line to a hull's computer is cut for three seconds, and a friend logs out in the first of them.
    /// Before, the friend's figure stayed in the client's memory for as long as the player was in the hull. It was not drawn.
    #[test]
    fn g_left_figure_goes_also_behind_a_long_stand_of_the_picture() {
        let mut view = DeliveredView::default();
        let (subs, shown) = (s(SubId(0)), [SYSTEM.realm()]);
        let both = vec![(ent(1), 1.0), (ent(2), 2.0)];
        view.on_snapshot(&subs, snap(SubId(0), 1, 10, both));
        view.remove_entity(ent(1), UniverseTick(10));
        for tick in 11..=60 {
            view.on_snapshot(&subs, snap(SubId(0), tick, tick, vec![(ent(2), 2.0)]));
            view.keep(&shown, UniverseTick(9));
        }
        let held = |view: &DeliveredView| {
            let figures = view.spaces.values().map(|space| space.figures.len());
            (figures.sum::<usize>(), view.removed_at.len())
        };
        assert_eq!(held(&view), (2, 1));
        view.keep(&shown, UniverseTick(48));
        view.on_snapshot(&subs, snap(SubId(0), 61, 61, vec![(ent(2), 2.0)]));
        assert_eq!(held(&view), (1, 0));
    }

    #[test]
    fn a_re_homed_entity_renders_once_latest_wins_across_subs() {
        // THE pure-renderer node-agnostic property: an entity arrives on the source sub, then the
        // SAME entity arrives on the DEST sub after the server re-homes it inside its realm (another
        // computer holds the realm now). The rows have one frame, so they fold into ONE track: the entity
        // renders EXACTLY ONCE at the newest coordinate, and the client never learned which node owns it.
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]); // multi-realm AoI: both subs held
        view.on_snapshot(&both, snap(SubId(0), 1, 10, vec![(ent(1), 0.0)]));
        // Same tick, same system frame, DEST sub, farther along: latest-wins updates the pose.
        view.on_snapshot(&both, snap(SubId(1), 1, 10, vec![(ent(1), 50.0)]));
        assert_eq!(
            view.stale_frames_dropped(),
            0,
            "both held subs admitted (no foreign-sub drop across the AoI)"
        );
        let r = view.render(10.0);
        assert_eq!(r.len(), 1, "rendered exactly once (one track per entity)");
        assert_eq!(
            rpw(&r[&ent(1)]),
            DVec3::new(50.0, 0.0, 0.0),
            "latest-wins: the dest-sub pose replaced the source copy"
        );
        // The diagnosis probe reports the inert RENDERED_SUB when a track exists, else nothing.
        assert_eq!(view.subs_holding(ent(1)), vec![RENDERED_SUB]);
        assert!(view.subs_holding(ent(2)).is_empty());
    }

    #[test]
    fn a_cross_realm_re_home_flips_the_frame_cleanly() {
        // The re-home from realm A (system 1) to realm B (system 8): the dest frame DIFFERS, so the
        // figure has a second track, in realm B. The newest row says where the player stands —
        // node-agnostically (the client only ever saw two poses for one EntityId).
        let mut view = DeliveredView::default();
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        view.set_own_entity(ent(1));
        view.on_snapshot(&both, snap(SubId(0), 1, 10, vec![(ent(1), 0.0)]));
        assert_eq!(view.own_frame(None), Some(SYSTEM), "starts in realm A");
        // A dest frame (system 8) on the OTHER sub — the re-home. The frame flips cleanly.
        view.on_snapshot(
            &both,
            SnapshotDatagram {
                sub: SubId(1),
                frame_id: 1,
                source_tick: TickId(1),
                universe_tick: UniverseTick(11),
                entities: vec![EntitySnap {
                    entity: ent(1),
                    pose: StampedPose::at_rest(
                        FrameRef::SystemSpace { system_seed: 8 },
                        DVec3::new(9.0, 0.0, 0.0),
                        UniverseTick(11),
                    ),
                }],
            },
        );
        assert_eq!(
            view.own_frame(None),
            Some(FrameRef::SystemSpace { system_seed: 8 }),
            "the re-home flipped the location to realm B — no node info needed"
        );
        assert_eq!(
            rpw(&view.render(11.0)[&ent(1)]),
            DVec3::new(9.0, 0.0, 0.0),
            "renders the dest pose"
        );
    }

    #[test]
    fn remove_entity_evicts_the_track_but_never_the_own_identity_marker() {
        // EventMsg::EntityRemoved: the reliable per-entity eviction. Removing a non-own entity
        // drops just its track; removing the OWN avatar drops its track but KEEPS `own_entity` —
        // the marker names identity, not presence (the leaver's own client legitimately receives
        // its avatar's removal from the realm it just left, and nothing would re-say OwnEntity).
        let mut view = DeliveredView::default();
        view.set_own_entity(ent(1));
        view.on_snapshot(
            &s(SubId(0)),
            snap(SubId(0), 1, 10, vec![(ent(1), 1.0), (ent(2), 2.0)]),
        );
        assert_eq!(view.render(10.0).len(), 2);

        // Remove a NON-own entity: its track goes, own_entity is untouched. (★ RESTATED by F8-16a: it stands there up to its
        // last row.)
        view.remove_entity(ent(2), UniverseTick(10));
        assert_eq!(view.render(10.0).len(), 2, "its last row");
        let r = view.render(10.1);
        assert_eq!(r.len(), 1, "only ent(2) evicted");
        assert!(r.contains_key(&ent(1)));
        assert_eq!(view.own_entity(), Some(ent(1)), "own unchanged");

        // Remove the OWN avatar: its track goes, the identity marker STAYS — the new home's
        // strictly-newer rows re-fold through the resurrect guard and the client keeps knowing
        // which entity is itself.
        view.remove_entity(ent(1), UniverseTick(10));
        assert!(view.render(10.1).is_empty(), "the avatar track was evicted");
        assert_eq!(
            view.own_entity(),
            Some(ent(1)),
            "the identity marker survives its own removal"
        );
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 2, 11, vec![(ent(1), 3.0)]));
        assert_eq!(
            view.own_frame(None),
            Some(SYSTEM),
            "the newer own row re-folds"
        );
        // Removing an entity we hold no track for still ARMS the resurrect guard (the removal may
        // have outrun every row of a just-entered entity) — otherwise a harmless no-op.
        view.remove_entity(ent(9), UniverseTick(10));
    }

    #[test]
    fn the_resurrect_guard_refuses_stragglers_admits_returns_and_stays_bounded() {
        let mut view = DeliveredView::default();
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 1, 10, vec![(ent(1), 1.0)]));
        assert_eq!(view.render(10.0).len(), 1);
        // The reliable removal at tick 12 evicts the track and arms the guard.
        view.remove_entity(ent(1), UniverseTick(12));
        assert!(view.render(12.0).is_empty());
        // A STRAGGLER: a reordered datagram whose rows predate the removal (tick 11 <= 12). It
        // must NOT re-create the track — that is the frozen-phantom defect the message closes. (★ RESTATED by F8-16a: a figure
        // that left is kept for some ticks, up to its last row; then it is forgotten.)
        view.keep(&[SYSTEM.realm()], UniverseTick(13));
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 2, 11, vec![(ent(1), 5.0)]));
        assert!(
            view.render(12.0).is_empty(),
            "a straggler row never resurrects a removed track"
        );
        assert_eq!(view.resurrect_rows_dropped(), 1);
        // A GENUINE RETURN: a strictly newer row (tick 13 > 12) clears the guard and folds.
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 3, 13, vec![(ent(1), 7.0)]));
        assert_eq!(view.render(13.0).len(), 1, "the player flew back");
        // And once cleared, the old stamp is forgotten — a fresh row folds unguarded.
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 4, 14, vec![(ent(1), 8.0)]));
        assert_eq!(view.resurrect_rows_dropped(), 1, "no further refusals");

        // A SECOND REMOVAL never regresses the guard (last-wins on the stamp)…
        view.remove_entity(ent(1), UniverseTick(20));
        view.remove_entity(ent(1), UniverseTick(15));
        view.keep(&[SYSTEM.realm()], UniverseTick(21));
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 5, 18, vec![(ent(1), 9.0)]));
        assert!(
            view.render(18.0).is_empty(),
            "tick 18 <= the newest removal (20): still refused"
        );
        // …and the guard PRUNES once the applied clock moves past the derived window: a removal
        // this stale protects against nothing (the row would be unusable to the interpolator),
        // so an ancient stamp no longer blocks a fold. The old row comes from a second shard, on its own
        // subscription (★ CORRECTED, the step 1 plan's §3.80: it came as the first shard's frame 7 at tick 19, after that
        // shard's frame 6 at tick 60, and no shard's tick goes back).
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 6, 60, vec![(ent(2), 1.0)]));
        let both = BTreeSet::from([SubId(0), SubId(1)]);
        view.on_snapshot(&both, snap(SubId(1), 1, 19, vec![(ent(1), 9.5)]));
        assert_eq!(
            view.render(60.0).len(),
            2,
            "the pruned guard no longer refuses; the map stays sized to recent departures"
        );
    }

    #[test]
    fn own_frame_is_the_own_entitys_current_frame() {
        let mut view = DeliveredView::default();
        // (a) No own entity yet → None.
        assert_eq!(view.own_frame(None), None);
        // (b) Own entity known but NO delivered track yet (OwnEntity arrived before any snapshot)
        // → None: there is no track to read a frame from.
        view.set_own_entity(ent(1));
        assert_eq!(view.own_frame(None), None);
        // (c) A snapshot delivers the own entity → its frame IS the player's location.
        view.on_snapshot(&s(SubId(0)), snap(SubId(0), 1, 10, vec![(ent(1), 0.0)]));
        assert_eq!(view.own_frame(None), Some(SYSTEM));
        // (d) The own entity is removed → None again (no track to read).
        view.remove_entity(ent(1), UniverseTick(10));
        assert_eq!(view.own_frame(None), None);
    }
}
