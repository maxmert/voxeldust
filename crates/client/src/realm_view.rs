//! The client's delivered REALM view (D-45(a) realm-unification FA-2c) — the streamed authoritative
//! placements for the MOVING realm boxes a shard parents (an orbiting planet / station / ship). The
//! `RealmId`-keyed twin of [`crate::view::DeliveredView`]: a realm is just another positioned thing the
//! pure-renderer client draws at its last SERVER-SHIPPED pose (NO prediction).
//!
//! Reuses [`EntityTrack`] VERBATIM (no-prediction interpolation, frame-change window-collapse,
//! freeze-on-loss) — so a moving realm box interpolates at the 20 Hz feed rate and FREEZES (never coasts)
//! on loss, exactly like an entity. Latest-wins by a PER-`RealmId` monotone high-water (each realm is
//! authored by exactly ONE shard, so its `frame_id` stream is monotone; keying the gate per single-owner
//! realm decouples the independent per-shard `RealmFrameCounter`s so two co-subscribed mover shards never
//! freeze each other — see [`RealmView::high_water`]). The realm gate has no per-sub/foreign-sub arm (the
//! feed is sub-agnostic — the gateway fans it to every subscriber), hence [`RealmVerdict`] (not
//! `SnapshotVerdict`), while sharing the strictly-older [`is_stale`] scalar with the entity gate.
//!
//! ★ ONE VIEW BELONGS TO ONE PICTURE (F8-16a, ruling PH83): a crossing begins another one, and the older one is drawn to its
//! end. Which poses belong to which picture [`crate::pictures::Pictures`] decides, by the epoch that they carry.
//!
//! EMPTY until a `RealmSnapshot` datagram arrives; at walk/static scale the server ships none.

use std::collections::BTreeMap;

use vd_core::UniverseTick;
use vd_core::pose::{RealmId, StampedPose};
use vd_wire::channels::{RealmSnapshotDatagram, SceneRow, is_stale};

use crate::interp::{EntityTrack, RenderPose};

/// What the realm-feed gate decides for one [`RealmSnapshotDatagram`] — the twin of
/// `SnapshotVerdict` MINUS `DropForeignSub` (the realm feed is sub-agnostic, so there is no
/// held-sub arm to gate). The caller anchors the render clock only on [`RealmVerdict::Apply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealmVerdict {
    /// Fresh (or a sibling chunk of the current frame): folded into the per-realm tracks.
    Apply,
    /// A strictly-older `frame_id` — a late straggler, dropped + counted.
    DropStale,
    /// A datagram of a picture that is over (§2.7): dropped, its rows counted (`stale_epoch_rows`).
    DropStaleEpoch,
    /// A datagram of the NEXT picture that raced its own level on the reliable lane: it waits for it (§2.7).
    HeldNextEpoch,
}

/// What the realm feed brought and what was refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealmFeedCounts {
    /// Realm frames ACCEPTED by the gate (the realm liveness signal a `wait-until` predicate polls —
    /// the realm twin of `snapshots_applied`; STAYS 0 at walk scale where no realm frame ships).
    pub frames_applied: u64,
    /// FAULT count: strictly-older realm frames dropped by the gate.
    pub stale_frames_dropped: u64,
    /// FAULT count: delivered realm poses that carried a non-finite (NaN/Inf) component and had to be
    /// sanitized at ingress (a corrupt/diverged shard is a real fault — COUNTED, never silently fixed).
    pub nonfinite_poses: u64,
    /// FAULT count: realm rows stated in another frame than the picture's own and the sky's (the ONE-SPACE rule,
    /// crossing-render slice §4x). The gateway states each row in the picture's frame, so there is none.
    pub foreign_space_rows: u64,
    /// Rows of a picture that is over (§2.6.6's `stale_epoch_rows` row). Expected briefly at a crossing.
    pub stale_epoch_rows: u64,
}

impl RealmFeedCounts {
    /// Both counts together.
    #[must_use]
    pub fn plus(self, other: RealmFeedCounts) -> RealmFeedCounts {
        RealmFeedCounts {
            frames_applied: self.frames_applied + other.frames_applied,
            stale_frames_dropped: self.stale_frames_dropped + other.stale_frames_dropped,
            nonfinite_poses: self.nonfinite_poses + other.nonfinite_poses,
            foreign_space_rows: self.foreign_space_rows + other.foreign_space_rows,
            stale_epoch_rows: self.stale_epoch_rows + other.stale_epoch_rows,
        }
    }
}

/// The decoded, delivered realm-placement view of one picture.
#[derive(Clone, Debug, Default)]
pub struct RealmView {
    /// ONE track per realm (latest-wins) — the moving box's interpolated pose.
    placements: BTreeMap<RealmId, EntityTrack>,
    /// Where a level or a change put each realm that no datagram named yet ([`RealmView::state`]).
    stated: BTreeMap<RealmId, StampedPose>,
    /// THE ONE FEED COUNTER (proto_minor 18, §2.4): the composed feed has a SINGLE author — the
    /// session's own connection plane, stamping one monotone `frame_id` — so the old per-realm
    /// high-water map (which decoupled many independent shard counters) collapses to one scalar.
    /// `None` before the picture's first datagram.
    high_water: Option<u64>,
    counts: RealmFeedCounts,
    /// The moment that is drawn ([`crate::pictures::Pictures::stands_at`]).
    moment: Option<f64>,
}

impl RealmView {
    /// The moment that is drawn when the next rows come.
    pub(crate) fn stands_at(&mut self, moment: Option<f64>) {
        self.moment = moment;
    }

    /// Whether a frame came late: the feed is past it.
    #[must_use]
    pub fn is_late(&self, frame_id: u64) -> bool {
        is_stale(self.high_water, frame_id)
    }

    /// Fold one delivered realm frame of this view's own picture in, through the shared strictly-older gate ([`is_stale`]):
    /// an older `frame_id` is a straggler (dropped + counted). Each pose of a fresh-or-equal one goes into its realm's track
    /// (sanitize-at-ingress, latest-wins; an EQUAL `frame_id` — a sibling chunk of a partitioned frame —
    /// applies without collapsing the interp window). The datagram verdict is [`RealmVerdict::Apply`] iff
    /// ≥1 realm landed (so the caller anchors the render clock on real progress), else `DropStale`.
    ///
    /// THE ONE-SPACE RULE (crossing-render slice): `origin` is the realm in whose frame the picture is composed. The
    /// gateway restates every row into that frame, so a row in another one is a fault: it is skipped + counted
    /// (`foreign_space_rows`), because folding it would draw two spaces into one picture. `None` (no level came yet)
    /// applies no filter.
    pub fn on_realm_snapshot(
        &mut self,
        origin: Option<RealmId>,
        snap: RealmSnapshotDatagram,
    ) -> RealmVerdict {
        // THE ONE FEED COUNTER (§2.4): a single author stamps one monotone `frame_id`, so one
        // strictly-older scalar gates the whole feed (an equal id is a sibling chunk — applied).
        if self.is_late(snap.frame_id) {
            self.counts.stale_frames_dropped += 1;
            return RealmVerdict::DropStale;
        }
        self.high_water = Some(snap.frame_id);
        let mut any_applied = false;
        // ★ A FAR ROW RIDES IN THE SKY'S FRAME (owner 2026-09-04, "proceed with all": the far-row
        // placement): a realm too far to be turned exactly into the origin's frame is stated in
        // the frame the star field is stated in — the sky anchor's — and is placed from the anchor
        // the way the star cloud is. It is the one foreign frame that is not a stale feed.
        let sky_frame = snap.sky_anchor.map(|a| a.frame);
        for row in snap.realms {
            let foreign = origin.is_some_and(|own| row.pose.frame.realm() != own);
            if foreign && (Some(row.pose.frame) != sky_frame) {
                self.counts.foreign_space_rows += 1;
                continue;
            }
            // Sanitize at the decode-ingress chokepoint (the DeliveredView discipline, view.rs): a
            // non-finite realm pose must never reach the render transforms; count the fault.
            let raw = row.pose;
            let pose = raw.sanitized();
            if pose != raw {
                self.counts.nonfinite_poses += 1;
            }
            let stated = &mut self.stated;
            let track = self.placements.entry(row.realm).or_insert_with(|| {
                let first = stated.remove(&row.realm);
                EntityTrack::new(first.unwrap_or(pose))
            });
            track.observe_at(pose, self.moment);
            any_applied = true;
        }
        if any_applied {
            // Count the ACCEPTED frame — strictly AFTER the gate, so an all-stale drop never inflates it.
            self.counts.frames_applied += 1;
            RealmVerdict::Apply
        } else {
            RealmVerdict::DropStale
        }
    }

    /// ★ THE POSES THAT A LEVEL OR A CHANGE STATES ARE THE FIRST ONES OF THE TRACKS (F8-16a, ruling PH83). Both are words, and
    /// a word is never lost; the datagram with the same poses can be. A realm that has a track already goes on with it: the
    /// word's pose is one more row of its tick.
    ///
    /// **Example.** The player steps out beside a planet that moves at 30 km/s, and the first datagram of the new picture is
    /// lost. The level said where the planet stands in that tick, so the planet goes on from there. Without this it would
    /// stand 1 500 m ahead for a tick. And where a star system was out of the pilot's picture for a second, the level that
    /// names it again says where it stands now, and not where it stood.
    pub fn state(&mut self, rows: &[SceneRow]) {
        for row in rows {
            let pose = row.pose.sanitized();
            if let Some(track) = self.placements.get_mut(&row.realm) {
                track.observe_at(pose, self.moment);
            } else {
                self.stated.insert(row.realm, pose);
            }
        }
    }

    /// Forget the tracks of realms a scene DELTA removed from the drawn set: a realm that left would otherwise keep a
    /// track nobody reads, and after many hand-overs of a hull its pilot's view would hold every realm that the pilot ever
    /// passed. Never called for a
    /// level — that level can be composed from a partial chain and a realm missing from it
    /// is coming back next tick.
    pub fn forget(&mut self, removed: &[RealmId]) {
        for realm in removed {
            self.placements.remove(realm);
            self.stated.remove(realm);
        }
    }

    /// What this view's feed brought and what it refused.
    #[must_use]
    pub fn counts(&self) -> RealmFeedCounts {
        self.counts
    }

    /// The streamed pose for `realm` AT `cursor` (universe-tick f64 units) — interpolated on the same
    /// render clock, and by the same primitive, that every entity uses. `None` for a realm the feed
    /// never streamed (its box stays boot-static).
    ///
    /// SLICE 6 S4 — this existed and was CORRECT, but nothing called it: the scene overlay read
    /// `realm_latest` instead, taking whatever had most recently arrived with no cursor at all. That
    /// put the ground on a different time axis from the player standing on it, so their RELATIVE
    /// geometry moved every time either feed delivered. Reading BOTH at one cursor makes the drawn
    /// difference between them the same difference the server computed — which is the shake fix.
    #[must_use]
    pub fn realm_pose(&self, realm: RealmId, cursor: f64) -> Option<RenderPose> {
        // On the arc (item 21): a row blended as the origin's placement in the row's frame.
        self.placements
            .get(&realm)
            .map(|track| track.sample_arc(cursor))
    }

    /// A row's placement at `cursor`: on the arc for the origin's ancestors; THROUGH ITS PARENT'S
    /// ARC for every other row whose parent the window holds (the sibling's blend, item 21); the
    /// plain blend for a row with no parent in the window.
    #[must_use]
    pub fn realm_pose_blended(
        &self,
        realm: RealmId,
        cursor: f64,
        arc: bool,
        parent: Option<RealmId>,
    ) -> Option<RenderPose> {
        let track = self.placements.get(&realm)?;
        if arc {
            return Some(track.sample_arc(cursor));
        }
        Some(match parent.and_then(|p| self.placements.get(&p)) {
            Some(parent_track) => track.sample_via_parent(parent_track, cursor),
            None => track.sample(cursor),
        })
    }

    /// The ticks of the two rows between which `realm` is drawn at `cursor`; `None` for a realm that the feed never streamed.
    pub(crate) fn realm_words(
        &self,
        realm: RealmId,
        cursor: f64,
    ) -> Option<(UniverseTick, UniverseTick)> {
        let track = self.placements.get(&realm)?;
        Some(track.words_round(cursor))
    }

    /// SLICE 6 S5 — how the streamed realm placements classify at `cursor`; see
    /// [`crate::view::DeliveredView::window_census`].
    #[must_use]
    pub fn window_census(&self, cursor: f64) -> (u32, u32, u32) {
        crate::interp::census(self.placements.values().map(|t| t.window_at(cursor)))
    }

    /// Whether the feed has streamed ANY realm placement yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.placements.is_empty()
    }

    /// The newest universe tick this realm's track has been fed — `None` for a realm the feed never
    /// streamed. SHAKE DIAGNOSIS: the realm feed's rows are authored by the realm's PARENT shard while
    /// an occupant's pose is composed on the shard it lives on, and each shard advances its own sense
    /// of universe time only when a clock sync ARRIVES. So the two numbers on one screen can drift
    /// apart, and their difference is the quantity that has to be measured before anything is built.
    #[must_use]
    pub fn realm_newest_tick(&self, realm: RealmId) -> Option<UniverseTick> {
        self.placements.get(&realm).map(|t| t.newest_tick())
    }

    /// The newest universe tick across EVERY streamed realm — the realm feed's freshness as one
    /// number, to be compared against the entity feed's. `None` before the first realm frame.
    #[must_use]
    pub fn newest_tick(&self) -> Option<UniverseTick> {
        self.placements.values().map(|t| t.newest_tick()).max()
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
    use vd_core::glam::DVec3;
    use vd_core::pose::{FrameRef, StampedPose};
    use vd_core::{TickId, UniverseTick};
    use vd_wire::channels::{RealmSnap, SubId};

    const SYS: FrameRef = FrameRef::SystemSpace { system_seed: 7 };

    fn pose(offset: DVec3, tick: u64) -> StampedPose {
        StampedPose::at_rest(SYS, offset, UniverseTick(tick))
    }

    /// The poses of one tick. Their epoch names the picture that they belong to: [`crate::pictures::Pictures`] reads it, and
    /// this view does not.
    fn frame(frame_id: u64, tick: u64, rows: Vec<(RealmId, StampedPose)>) -> RealmSnapshotDatagram {
        RealmSnapshotDatagram {
            sub: SubId(0),
            frame_id,
            source_tick: TickId(1),
            universe_tick: UniverseTick(tick),
            origin_epoch: 0,
            sky_anchor: None,
            realms: rows
                .into_iter()
                .map(|(realm, pose)| RealmSnap {
                    realm,
                    // The edge HEAD (proto_minor 8): the CHILD's own frame. `RealmView` folds a track
                    // per realm and does not read it, but a row without it is not a placement edge.
                    frame: vd_core::pose::frame_for_realm(realm, None)
                        .expect("a seeded realm resolves"),
                    pose,
                })
                .collect(),
        }
    }

    /// THE ONE-SPACE RULE (crossing-render slice): a row stated in a frame other than the picture's own is skipped + counted,
    /// never folded. The gateway restates each row into the picture's frame, so such a row is a fault. A picture with no
    /// origin yet (boot) applies no filter.
    #[test]
    fn a_row_in_another_space_is_skipped_and_counted() {
        let mut v = RealmView::default();
        let planet_space = FrameRef::PlanetCentered { planet_seed: 9 };
        // The picture stands in Planet 9: a row in System 7's frame is skipped...
        let verdict = v.on_realm_snapshot(
            Some(RealmId::Planet(9)),
            frame(1, 10, vec![(RealmId::Planet(1), pose(DVec3::X, 10))]),
        );
        assert_eq!(verdict, RealmVerdict::DropStale, "nothing folded");
        assert_eq!(
            v.counts().foreign_space_rows,
            1,
            "the foreign-space row is counted"
        );
        assert_eq!(v.realm_pose(RealmId::Planet(1), 10.0), None);
        // ...while a row STATED in the planet's own frame folds as always.
        let in_space = StampedPose::at_rest(planet_space, DVec3::Y, UniverseTick(11));
        let verdict = v.on_realm_snapshot(
            Some(RealmId::Planet(9)),
            frame(2, 11, vec![(RealmId::Planet(2), in_space)]),
        );
        assert_eq!(verdict, RealmVerdict::Apply);
        assert!(v.realm_pose(RealmId::Planet(2), 11.0).is_some());
        assert_eq!(
            v.counts().foreign_space_rows,
            1,
            "an in-space row is never counted foreign"
        );
    }

    /// A change of the scene says that a realm left: its track goes, and every other one stays.
    #[test]
    fn a_realm_that_left_loses_its_track() {
        let mut v = RealmView::default();
        let rows = vec![
            (RealmId::Planet(1), pose(DVec3::X, 10)),
            (RealmId::Planet(2), pose(DVec3::Y, 10)),
        ];
        v.on_realm_snapshot(None, frame(9, 10, rows));
        v.forget(&[RealmId::Planet(2)]);
        assert!(v.realm_pose(RealmId::Planet(1), 10.0).is_some());
        assert_eq!(v.realm_pose(RealmId::Planet(2), 10.0), None);
    }

    /// ★ A FAR ROW in the sky anchor's frame is not a foreign-space row (2026-09-04): it folds
    /// into its track; a row in any other frame the client does not stand in is still skipped.
    #[test]
    fn a_row_in_the_sky_anchors_frame_folds_while_another_foreign_frame_is_skipped() {
        let mut v = RealmView::default();
        let sky = FrameRef::GalaxySpace { galaxy_seed: 1 };
        let mut snap = frame(
            1,
            10,
            vec![
                (RealmId::System(9), pose(DVec3::X, 10)),
                (RealmId::Planet(3), pose(DVec3::Y, 10)),
            ],
        );
        snap.realms[0].pose.frame = sky;
        snap.realms[1].pose.frame = FrameRef::SystemSpace { system_seed: 8 };
        snap.sky_anchor = Some(StampedPose::at_rest(sky, DVec3::ZERO, UniverseTick(10)));
        assert_eq!(
            v.on_realm_snapshot(Some(RealmId::System(7)), snap),
            RealmVerdict::Apply
        );
        assert!(
            v.realm_pose(RealmId::System(9), 10.0).is_some(),
            "the far row folds"
        );
        assert_eq!(v.realm_pose(RealmId::Planet(3), 10.0), None);
        assert_eq!(
            v.counts().foreign_space_rows,
            1,
            "the other frame is still foreign"
        );
    }

    #[test]
    fn apply_folds_a_track_per_realm_and_advances_the_high_water() {
        let mut v = RealmView::default();
        let verdict = v.on_realm_snapshot(
            None,
            frame(
                3,
                10,
                vec![
                    (RealmId::Planet(1), pose(DVec3::new(1.0e9, 0.0, 0.0), 10)),
                    (RealmId::Station(2), pose(DVec3::new(0.0, 2.0e8, 0.0), 10)),
                ],
            ),
        );
        assert_eq!(verdict, RealmVerdict::Apply);
        // ONE feed counter (§2.4 — the composed feed has a single author): the datagram's
        // frame_id is the whole feed's high-water.
        assert_eq!(v.high_water, Some(3));
        assert!(v.realm_pose(RealmId::Planet(1), 10.0).is_some());
        assert!(v.realm_pose(RealmId::Station(2), 10.0).is_some());
        // A realm the feed never streamed has no pose (its box stays boot-static).
        assert_eq!(v.realm_pose(RealmId::Planet(99), 10.0), None);
        // realm_latest (the cursor-free overlay reader) mirrors: Some for a streamed realm, None else.
        assert_eq!(
            v.realm_pose(RealmId::Planet(1), f64::INFINITY)
                .map(|p| rpw(&p)),
            Some(DVec3::new(1.0e9, 0.0, 0.0)),
        );
        assert_eq!(v.realm_pose(RealmId::Planet(99), f64::INFINITY), None);
        assert!(!v.is_empty());
    }

    #[test]
    fn one_author_one_counter_the_composed_feed_never_regresses() {
        // THE COLLAPSE (§2.4): the old per-realm high-water existed because many shards each ran
        // their OWN RealmFrameCounter and a feed-global scalar let one ratchet past another (the
        // FA-5 two-mover freeze). The composed feed has exactly ONE author — the session's own
        // connection plane, stamping one monotone frame_id across every realm it composes — so
        // one scalar is now CORRECT: a lower id after a higher one is a genuine straggler even
        // when it names a different realm, because the same author stamped both.
        let mut v = RealmView::default();
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(500, 10, vec![(RealmId::Planet(7), pose(DVec3::X, 10))])
            ),
            RealmVerdict::Apply,
        );
        // A lower-id datagram — even for a DIFFERENT realm — is a straggler from the one author.
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(30, 9, vec![(RealmId::Planet(8), pose(DVec3::Y, 9))])
            ),
            RealmVerdict::DropStale,
        );
        assert_eq!(v.counts().stale_frames_dropped, 1);
        assert_eq!(v.realm_pose(RealmId::Planet(8), 10.0), None);
        // The author's next fresh id carries BOTH realms forward — nothing freezes.
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(
                    501,
                    20,
                    vec![
                        (RealmId::Planet(7), pose(DVec3::new(2.0, 0.0, 0.0), 20)),
                        (RealmId::Planet(8), pose(DVec3::new(0.0, 3.0, 0.0), 20)),
                    ]
                )
            ),
            RealmVerdict::Apply,
        );
        assert_eq!(
            v.realm_pose(RealmId::Planet(8), f64::INFINITY)
                .map(|p| rpw(&p)),
            Some(DVec3::new(0.0, 3.0, 0.0)),
            "the fresh composed tick carries every realm — not frozen",
        );
    }

    #[test]
    fn a_strictly_older_frame_is_dropped_and_counted_but_an_equal_sibling_applies() {
        let mut v = RealmView::default();
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(5, 10, vec![(RealmId::Planet(1), pose(DVec3::X, 10))])
            ),
            RealmVerdict::Apply,
        );
        // A STRICTLY-older frame is a late straggler — dropped + counted, the placement unchanged.
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(4, 10, vec![(RealmId::Planet(1), pose(DVec3::ZERO, 10))])
            ),
            RealmVerdict::DropStale,
        );
        assert_eq!(v.counts().stale_frames_dropped, 1);
        assert_eq!(v.high_water, Some(5));
        // frames_applied counts ONLY the accepted frame, not the stale drop.
        assert_eq!(v.counts().frames_applied, 1);
        // An EQUAL frame_id (a sibling chunk of the partitioned frame 5) is NOT stale and applies —
        // a second realm lands from the same frame.
        assert_eq!(
            v.on_realm_snapshot(
                None,
                frame(5, 10, vec![(RealmId::Station(2), pose(DVec3::Y, 10))])
            ),
            RealmVerdict::Apply,
        );
        assert!(v.realm_pose(RealmId::Station(2), 10.0).is_some());
        // The equal-sibling Apply advanced frames_applied to 2 (the DropStale between did not).
        assert_eq!(v.counts().frames_applied, 2);
    }

    #[test]
    fn a_realm_absent_from_a_fresh_frame_persists_its_track_no_vanish() {
        let mut v = RealmView::default();
        v.on_realm_snapshot(
            None,
            frame(1, 10, vec![(RealmId::Planet(1), pose(DVec3::X, 10))]),
        );
        // Frame 2 names ONLY Station 2 — Planet 1 is absent (packet loss is indistinguishable from
        // "not in this chunk"), so its track PERSISTS (never evicted on datagram-absence).
        v.on_realm_snapshot(
            None,
            frame(2, 20, vec![(RealmId::Station(2), pose(DVec3::Y, 20))]),
        );
        assert!(
            v.realm_pose(RealmId::Planet(1), 20.0).is_some(),
            "no-vanish"
        );
        assert!(v.realm_pose(RealmId::Station(2), 20.0).is_some());
    }

    #[test]
    fn a_nonfinite_pose_is_sanitized_and_counted_then_a_clean_pose_is_not() {
        let mut v = RealmView::default();
        v.on_realm_snapshot(
            None,
            frame(
                1,
                10,
                vec![(RealmId::Planet(1), pose(DVec3::new(f64::NAN, 0.0, 0.0), 10))],
            ),
        );
        assert_eq!(
            v.counts().nonfinite_poses,
            1,
            "a non-finite realm pose is a counted fault"
        );
        // The rendered pose is finite (sanitized), never NaN.
        let rp = v.realm_pose(RealmId::Planet(1), 10.0).expect("a track");
        assert!(rp.pos.is_finite(), "the sanitized pose is finite");
        // A subsequent CLEAN pose does NOT bump the fault count (the `pose != raw` false arm).
        v.on_realm_snapshot(
            None,
            frame(2, 20, vec![(RealmId::Planet(1), pose(DVec3::X, 20))]),
        );
        assert_eq!(v.counts().nonfinite_poses, 1);
    }

    #[test]
    fn fault_counts_are_exposed_and_the_view_is_clone_debug_and_empty_by_default() {
        // A fresh view is empty; the counts + the Clone/Debug derives are exercised.
        let fresh = RealmView::default();
        assert!(fresh.is_empty());
        assert_eq!(fresh.counts(), RealmFeedCounts::default());
        let mut v = RealmView::default();
        v.on_realm_snapshot(
            None,
            frame(
                2,
                10,
                vec![(
                    RealmId::Planet(1),
                    pose(DVec3::new(f64::INFINITY, 0.0, 0.0), 10),
                )],
            ),
        );
        v.on_realm_snapshot(
            None,
            frame(1, 10, vec![(RealmId::Planet(1), pose(DVec3::X, 10))]),
        ); // stale
        let counted = RealmFeedCounts {
            frames_applied: 1,
            stale_frames_dropped: 1,
            nonfinite_poses: 1,
            ..RealmFeedCounts::default()
        };
        assert_eq!(v.counts(), counted);
        assert_eq!(v.clone().counts(), counted);
        assert!(!format!("{v:?}").is_empty());
        // Two pictures' counts together: each kind is summed on its own.
        let other = RealmFeedCounts {
            frames_applied: 10,
            stale_frames_dropped: 20,
            nonfinite_poses: 30,
            foreign_space_rows: 40,
            stale_epoch_rows: 50,
        };
        let both = RealmFeedCounts {
            frames_applied: 11,
            stale_frames_dropped: 21,
            nonfinite_poses: 31,
            foreign_space_rows: 40,
            stale_epoch_rows: 50,
        };
        assert_eq!(counted.plus(other), both);
    }

    #[test]
    fn per_realm_freshness_is_readable_and_distinct_from_the_feeds_overall_freshness() {
        // THE SHAKE DIAGNOSIS PAIR, and the reason both exist. A realm's rows are authored by its PARENT
        // shard, while an occupant's pose is composed on the shard it lives on — and each shard advances
        // its own sense of universe time only when a clock sync arrives. So two numbers on one screen can
        // legitimately disagree, and telling ONE realm's freshness apart from the feed's newest is what
        // makes that difference measurable instead of a guess.
        let mut v = RealmView::default();
        assert_eq!(
            v.newest_tick(),
            None,
            "before the first frame the feed has no freshness at all"
        );
        assert_eq!(
            v.realm_newest_tick(RealmId::Planet(1)),
            None,
            "and neither does a realm it has never streamed"
        );

        v.on_realm_snapshot(
            None,
            frame(1, 10, vec![(RealmId::Planet(1), pose(DVec3::X, 10))]),
        );
        v.on_realm_snapshot(
            None,
            frame(2, 40, vec![(RealmId::Planet(2), pose(DVec3::Y, 40))]),
        );

        // Each realm reports ITS OWN newest tick — the older one is not dragged forward by the newer.
        assert_eq!(
            v.realm_newest_tick(RealmId::Planet(1)),
            Some(UniverseTick(10))
        );
        assert_eq!(
            v.realm_newest_tick(RealmId::Planet(2)),
            Some(UniverseTick(40))
        );
        // …while the feed's overall freshness is the newest across all of them.
        assert_eq!(v.newest_tick(), Some(UniverseTick(40)));
        // A realm the feed never streamed stays None even once the feed is live — absence of a track is
        // not the same as a stale one, and conflating them would hide a realm that never arrived.
        assert_eq!(v.realm_newest_tick(RealmId::Planet(9)), None);
    }

    /// The blended pose: the arc for an ancestor; through the parent's arc for a row whose parent
    /// the window holds; the plain blend for one whose parent it does not; `None` for a realm
    /// never streamed.
    #[test]
    fn a_blended_pose_takes_the_arc_the_parent_or_the_plain_blend() {
        let mut v = RealmView::default();
        v.on_realm_snapshot(
            None,
            frame(
                1,
                10,
                vec![
                    (RealmId::Planet(1), pose(DVec3::new(1.0, 0.0, 0.0), 10)),
                    (RealmId::Station(2), pose(DVec3::new(5.0, 0.0, 0.0), 10)),
                ],
            ),
        );
        v.on_realm_snapshot(
            None,
            frame(
                2,
                20,
                vec![
                    (RealmId::Planet(1), pose(DVec3::new(2.0, 0.0, 0.0), 20)),
                    (RealmId::Station(2), pose(DVec3::new(6.0, 0.0, 0.0), 20)),
                ],
            ),
        );
        let arc = v.realm_pose_blended(RealmId::Planet(1), 15.0, true, None);
        assert_eq!(arc, v.realm_pose(RealmId::Planet(1), 15.0));
        let via = v.realm_pose_blended(RealmId::Station(2), 15.0, false, Some(RealmId::Planet(1)));
        let station_plain = v.placements[&RealmId::Station(2)].sample(15.0);
        assert_eq!(
            via,
            Some(station_plain),
            "nothing turns: through the parent is the plain blend"
        );
        let plain =
            v.realm_pose_blended(RealmId::Station(2), 15.0, false, Some(RealmId::Planet(9)));
        assert_eq!(plain, Some(station_plain));
        assert_eq!(
            v.realm_pose_blended(RealmId::Planet(9), 15.0, false, None),
            None
        );
    }

    #[test]
    fn realm_pose_reflects_the_latest_streamed_pose_frozen_past_the_window() {
        let mut v = RealmView::default();
        v.on_realm_snapshot(
            None,
            frame(
                1,
                10,
                vec![(RealmId::Planet(1), pose(DVec3::new(1.0, 0.0, 0.0), 10))],
            ),
        );
        v.on_realm_snapshot(
            None,
            frame(
                2,
                20,
                vec![(RealmId::Planet(1), pose(DVec3::new(2.0, 0.0, 0.0), 20))],
            ),
        );
        // Past the freshest tick the box FREEZES at the latest delivered pose (no extrapolation).
        let rp = v.realm_pose(RealmId::Planet(1), 1_000.0).expect("a track");
        assert_eq!(rpw(&rp), DVec3::new(2.0, 0.0, 0.0));
        assert_eq!(rp.frame, SYS);
    }
}
