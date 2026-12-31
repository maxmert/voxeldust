//! ★ THE PICTURES OF A CROSSING (F8-16a, ruling PH83; the step 1 plan's §3.124): THE OLD PICTURE IS PLAYED TO ITS END, AND
//! THE NEW ONE BEGINS IN THE SAME TICK.
//!
//! The client draws the world as it was some ticks ago ([`crate::tuning::ClientInterpTuning::interp_buffer_ms`]): so it
//! always has a newer pose to go to. A player who steps into another realm gets a whole new picture, in that realm's
//! frame. Before this module the client took the new picture at once. It jumped those ticks forward, and then it stood
//! until its moment came to the new picture's first poses. The whole sky did so at every crossing.
//!
//! So the client keeps both pictures for some ticks. The older one is drawn up to the tick in which the player's own figure
//! stands in the new realm for the first time. The gateway lets both pictures show that tick, and there they meet.
//!
//! ★ THE EYE AND WHAT IT SEES STAND IN ONE INSTANT, over a crossing and in the picture that the player stays in, also on a
//! bad line. The player's own figure comes on one feed, and the poses of the realms round the player on another. What is
//! missing on one of them makes the picture stand. It never puts a planet beside the place where the player saw it.
//! (★ CORRECTED by F8-16b, FOUND on the real path: in the picture that the player stays in, one feed went on alone. Behind a
//! hang of the gateway of five ticks a player who floated beside a planet at 30 km/s saw it 2 600 m off for two ticks.)
//!
//! ★ A FIGURE THAT RESTS HOLDS NOTHING UP: its last two rows say one place, so it is there at the next ticks too. A pilot
//! sits at the controls, and the hull's computer hangs for a second: the pilot sits still in the hull, and the sky goes on.
//!
//! **Example.** A player steps out of a hull beside a planet that moves at 30 km/s. The last picture in the hull's frame and
//! the first one in the star system's frame both show tick 500. The client draws 2.4 ticks behind. It goes through the
//! hull's picture to tick 500, and from there through the star system's picture. The planet makes no step.
//!
//! The shipped client and the harness's client both fold what they get through this one module, so a test reads the picture
//! that a player sees.

use std::cmp::Ordering;
use std::collections::{BTreeSet, VecDeque};
use std::iter::once;
use std::sync::Arc;

use glam::DQuat;
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose};
use vd_core::{EntityId, UniverseTick};
use vd_wire::channels::{
    RealmSnapshotDatagram, SceneRow, SnapshotDatagram, SnapshotVerdict, SubId, copy_ticks,
};

use crate::interp::{EntityTrack, RenderPose, TRACK_POSES};
use crate::realm_scene::{RealmScene, SceneError};
use crate::realm_view::{RealmFeedCounts, RealmVerdict, RealmView};
use crate::tick_to_f64;
use crate::view::DeliveredView;

/// For how many ticks the client keeps what it can still need: the depth of a track. The moment that is drawn is never
/// farther behind the newest tick ([`TRACK_POSES`]).
const KEPT_TICKS: u64 = TRACK_POSES as u64;

/// ★ For how many ticks behind the tick in which the player stepped into a realm the last realm can still state its copy of the
/// player: [`copy_ticks`] behind the take-over's word, one tick for the word's way, and one for two computers whose clocks
/// differ by a tick. A later row there is one of a new stay.
///
/// ★ At twenty ticks a second a hand-over back takes longer than that. At fifty it can take five ticks of these ten: then the copy's last rows hide where the new stay begins, and
/// the look goes over in the first tick of the new picture, one tick beside the body. The camera asks for the rest when the mouse is still.
fn copy_ends(tick_hz: f64) -> u64 {
    copy_ticks(tick_hz.round() as u32) + 2
}

/// ★ THE WAY OF THE PLAYER'S BODY THROUGH THE REALMS (F8-16a, rule 14; FOUND by a second review): how the axes of the realm that it
/// stood in first lie in the one where it stands now, each step with the turn that the two realms had in the tick of that step.
/// A camera takes the difference between two frames, so it is right behind any number of steps, however late its next frame is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Went {
    /// How many steps nothing told the turn of. The ways before and behind such a step have nothing in common.
    unknown: u64,
    /// A direction `d` in the first realm is `turn * d` in the last one, since the last step that nothing told the turn of.
    turn: DQuat,
}

impl Default for Went {
    fn default() -> Went {
        Went {
            unknown: 0,
            turn: DQuat::IDENTITY,
        }
    }
}

impl Went {
    /// The way behind one more step: a direction `d` in the realm before is `step * d` in the next one.
    #[must_use]
    pub fn over(self, step: Option<DQuat>) -> Went {
        let unknown = self.unknown + u64::from(step.is_none());
        let turn = step.map_or(DQuat::IDENTITY, |step| (step * self.turn).normalize());
        Went { unknown, turn }
    }

    /// The way behind the stay in `picture`. A body that never stood there made no step.
    fn into_stay(self, picture: &Picture) -> Went {
        picture.since.map_or(self, |_| self.over(picture.step))
    }

    /// A direction `d` that stood in the axes of the body's realm at the end of the way `before` is `turn * d` at the end of this
    /// one. `None` where nothing told the turn of a step between them.
    #[must_use]
    pub fn since(self, before: Went) -> Option<DQuat> {
        (self.unknown == before.unknown).then(|| self.turn * before.turn.inverse())
    }
}

/// One picture: a scene in the frame of one realm, and the motion of everything in it.
#[derive(Clone, Debug, Default)]
struct Picture {
    /// The realm that the player stands in, in whose frame each pose is stated. `None` before the first level.
    origin: Option<RealmId>,
    /// The number that the gateway gave to this picture. Its poses and its changes carry it.
    epoch: u64,
    /// The tick of its first level.
    begins: UniverseTick,
    /// The realm that the player stood in before, and the tick before which no row of this stay is ([`copy_ends`]).
    came_from: Option<RealmId>,
    after: UniverseTick,
    /// ★ THE TICK IN WHICH THE PLAYER'S BODY STEPPED INTO ITS REALM: that of the first figure of the player's own there. The
    /// computer there took the player over in it. `from` comes some ticks later, and `None` while no such row came.
    since: Option<UniverseTick>,
    /// ★ How the body stepped in there ([`stepped`]): a direction `d` in the realm before was `step * d` here in the tick `since`. And
    /// whether it is kept: words round that tick say it, and they are forgotten some ticks later.
    step: Option<DQuat>,
    is_kept: bool,
    /// ★ THE TICK FROM WHICH IT IS DRAWN: the first one, not before its level's, in which the player's own figure stands in
    /// its realm. `None` while no such row came. A client with no figure of its own has the level's tick.
    from: Option<UniverseTick>,
    /// The newest subscription that brought the player's own figure in this realm.
    sub: Option<SubId>,
    /// The newest tick of its poses, also those of its levels. `None` while no tick is known.
    newest: Option<UniverseTick>,
    /// ★ THE LAST TICK THAT IT HOLDS WHOLE ([`Picture::brought`]): it is read up to there. It never goes back.
    whole: Option<UniverseTick>,
    scene: Arc<RealmScene>,
    realms: RealmView,
    /// Where the origin stands in the galaxy's frame: as stated last, and its track.
    sky: Option<(StampedPose, EntityTrack)>,
}

impl Picture {
    /// The stay of the player's body in its realm, at the end of the way `went`.
    fn stay(&self, went: Went) -> Stay {
        Stay {
            realm: self.origin,
            since: self.since,
            epoch: self.epoch,
            faces: None,
            went,
        }
    }

    /// Where the origin stands in the galaxy at the moment `at`.
    fn sky_at(&self, at: f64) -> Option<StampedPose> {
        let (stated, track) = self.sky.as_ref()?;
        let sampled = track.sample(at);
        Some(StampedPose {
            pos: LatticePos::at(sampled.cell, sampled.pos),
            orient: sampled.orient,
            ..*stated
        })
    }

    /// ★ HOW THE AXES OF ANOTHER REALM LIE HERE at the moment `at`: a direction `d` in that realm's frame is `turn * d` in this
    /// picture's. And the moment that the words say it of: `at`, or the tick of the nearest word where none lies on the other side.
    /// `None` where the picture does not hold that realm.
    fn lies(&self, realm: RealmId, at: f64) -> Option<(DQuat, f64)> {
        let sky = self.sky_at(at);
        // A realm that is too far to be turned exactly is stated in the galaxy's frame.
        let turn = |frame: FrameRef, facing: DQuat| match sky {
            Some(sky) if sky.frame == frame => sky.orient.inverse() * facing,
            _ => facing,
        };
        let row = self.realms.realm_pose(realm, at);
        let row = row.map(|row| turn(row.frame, row.orient));
        let row = row.zip(self.realms.realm_words(realm, at));
        // The realm that the stars stand in has no look, so no row of it is drawn.
        let stars = self.sky.as_ref();
        let stars = stars.filter(|(stated, _)| stated.frame.realm() == realm);
        let stars = stars.map(|(stated, track)| {
            let stands = turn(stated.frame, DQuat::IDENTITY);
            (stands, track.words_round(at))
        });
        // A realm that no word of the picture moves lies as its level says.
        let still = self.scene.get(realm);
        let still = still.map(|still| DQuat::from_array(still.facing));
        let still = still.zip(self.newest.map(|newest| (self.begins, newest)));
        let said = row.or(stars).or(still);
        said.map(|(turn, (first, last))| {
            let of = at.max(tick_to_f64(first)).min(tick_to_f64(last));
            (turn, of)
        })
    }

    /// The last tick up to which both feeds brought it: its poses, and the player's own figure in its realm. A figure that
    /// rests is there at the next ticks too, for as long as the player `stays`. A client with no figure of its own has the
    /// poses alone. `None` while the player's own figure did not come.
    fn brought(&self, figures: &DeliveredView, stays: bool) -> Option<UniverseTick> {
        if figures.own_entity().is_none() {
            return self.newest;
        }
        let (own, rests) = figures.own_newest(self.origin)?;
        let goes_on = stays & rests;
        let both = |poses: UniverseTick| if goes_on { poses } else { poses.min(own) };
        Some(self.newest.map_or(own, both))
    }

    /// Take the poses of one tick in, while `moment` is drawn.
    fn fold(&mut self, snap: RealmSnapshotDatagram, moment: Option<f64>) -> RealmVerdict {
        self.realms.stands_at(moment);
        // A late one says nothing. The view below refuses it and counts it.
        if !self.realms.is_late(snap.frame_id) {
            self.newest = self.newest.max(Some(snap.universe_tick));
            // The sky comes with each of them, also where no row does: a pilot alone in a hull.
            if let Some(anchor) = snap.sky_anchor {
                match &mut self.sky {
                    Some((stated, track)) => {
                        *stated = anchor;
                        track.observe_at(anchor, moment);
                    }
                    none => *none = Some((anchor, EntityTrack::new(anchor))),
                }
            }
        }
        self.realms.on_realm_snapshot(self.origin, snap)
    }
}

/// ★ THE PLAYER LEFT the newest picture's realm: the next computer states the player already, and its picture's level is still on
/// its way.
#[derive(Clone, Copy, Debug)]
struct Left {
    /// The later subscription that brought the player's own figure.
    sub: SubId,
    /// The realm that the figure stands in, the first tick of it there, and the way that it faces in that tick.
    realm: RealmId,
    since: UniverseTick,
    facing: DQuat,
}

/// One stay of the player's body: its realm and its first tick there, and the way up to it. The pictures below `epoch` are from
/// before it. Where the rows wait for the word that opens their subscription, `faces` is the facing of the first one.
#[derive(Clone, Copy, Debug)]
struct Stay {
    realm: Option<RealmId>,
    since: Option<UniverseTick>,
    epoch: u64,
    faces: Option<DQuat>,
    went: Went,
}

/// ★ HOW THE AXES OF `last`'S REALM LAY IN `realm` IN THE TICK `since`, in which the player's body went over; and whether words round
/// that tick say it. `last` says it up to its last word. Where that one is older, the picture that comes `next` says it from its
/// first tick on, and between the two words the realms turned evenly.
///
/// **Example.** The line from System 7's computer is cut sixteen ticks before a friend flies into a ship that turns by 50° a
/// second. The last word of System 7 says how the ship lay then, and the ship's first picture says how System 7 lies one tick behind
/// the take-over. Between the two lies the tick of the take-over.
fn stepped(
    last: &Picture,
    (realm, since): (RealmId, UniverseTick),
    next: Option<&Picture>,
) -> (Option<DQuat>, bool) {
    let at = tick_to_f64(since);
    let then = last.lies(realm, at);
    let then = then.map(|(lies, of)| (lies.inverse(), of));
    let now = next.zip(last.origin).and_then(|(next, before)| {
        let first = at.max(tick_to_f64(next.begins));
        next.lies(before, first)
    });
    let mut both = then.into_iter().chain(now);
    let told = both.find(|(_, of)| *of == at).map(|(turn, _)| turn);
    let round = then
        .zip(now)
        .filter(|((_, of), (_, first))| (*of < at) & (at < *first));
    let round = round.map(|((old, of), (new, first))| old.slerp(new, (at - of) / (first - of)));
    let told = told.or(round);
    let one = then.or(now).map(|(turn, _)| turn);
    (told.or(one), told.is_some())
}

/// What the client holds of the world: the figures, the newest picture, and at a crossing the ones before it.
#[derive(Clone, Debug, Default)]
pub struct Pictures {
    figures: DeliveredView,
    /// The newest picture.
    now: Picture,
    /// ★ THE ONES BEFORE IT, the oldest first, until each one is played out. There can be two: at 50 ticks a second the
    /// client draws six ticks behind, and a player can step out of the hull and in again in less.
    before: VecDeque<Picture>,
    /// The way of the player's body up to its stay in the oldest one of all these.
    went: Went,
    /// ★ POSES THAT CAME BEFORE THEIR LEVEL: the level is a word, and the poses are datagrams on a lane of their own. Those
    /// of a track's depth of ticks wait for it.
    early: VecDeque<RealmSnapshotDatagram>,
    /// ★ FIGURES THAT CAME BEFORE THE WORD THAT OPENS THEIR SUBSCRIPTION: they wait for it in the same way.
    early_figures: VecDeque<SnapshotDatagram>,
    /// ★ The player left `now`'s realm. ★ It ends with that subscription: the gateway closes one where the player does not stand
    /// any more ([`Pictures::drop_sub`]).
    left: Option<Left>,
    /// The latest subscription that ever opened. A figure on a later one is early, and one on an older one that closed is
    /// late.
    opened: Option<SubId>,
    /// The newest tick that came, also of what waits for its word.
    newest: Option<UniverseTick>,
    /// The moment that is drawn, by the client's clock ([`Pictures::stands_at`]).
    moment: Option<f64>,
    /// What the pictures that are over counted.
    past: RealmFeedCounts,
}

impl Pictures {
    /// ★ A WHOLE LEVEL: the picture that the gateway composed, in `origin`'s frame.
    ///
    /// Only a level with another origin begins another picture. The gateway also counts the epoch up where the chain above
    /// the player changes: the pilot's hull goes from its star system to the galaxy. There each pose is still one in the
    /// hull's frame, so the picture goes on with its motion. A realm that this level lacks can come back in the next tick,
    /// so its track stays until a change says that it left.
    ///
    /// Answers whether it was taken. ★ A LEVEL OLDER THAN THE NEWEST PICTURE IS NOT: a link that says a word a second time
    /// says it late, and the player does not go back to the realm that it left.
    ///
    /// # Errors
    /// [`SceneError`]: the level is malformed. The picture stays as it was.
    pub fn on_level(
        &mut self,
        origin: RealmId,
        epoch: u64,
        rows: &[SceneRow],
    ) -> Result<bool, SceneError> {
        if self.now.origin.is_some() && epoch < self.now.epoch {
            return Ok(false);
        }
        let scene = Arc::new(RealmScene::from_scene_rows(rows)?);
        // The gateway states the origin's own row at the level's tick.
        let own = rows.iter().find(|row| row.realm == origin);
        let tick = own.map(|row| row.pose.universe_tick);
        if self.now.origin == Some(origin) {
            self.now.epoch = epoch;
            self.now.scene = scene;
            self.now.newest = self.now.newest.max(tick);
        } else {
            self.turn_to(Picture {
                origin: Some(origin),
                epoch,
                begins: tick.unwrap_or_default(),
                newest: tick,
                scene,
                ..Picture::default()
            });
        }
        self.now.realms.state(rows);
        self.take_early(epoch);
        self.settle();
        Ok(true)
    }

    /// Another picture comes after the newest one. The one that is drawn goes on until the new one takes over.
    fn turn_to(&mut self, picture: Picture) {
        self.left = None;
        let last = std::mem::replace(&mut self.now, picture);
        let ends = copy_ends(self.figures.tick_hz());
        let ends = last.since.map(|since| UniverseTick(since.0 + ends));
        self.now.after = ends.unwrap_or(last.after);
        self.now.came_from = last.origin;
        // (One that was never drawn says how the body went on from its realm, where the body stood there.)
        if last.from.is_some() | last.since.is_some() {
            self.before.push_back(last);
        } else {
            // The player never stood in it, so it was never drawn. The one before it goes on.
            self.past = self.past.plus(last.realms.counts());
        }
    }

    /// The poses that waited for the picture `epoch`. Those of a later one wait on, and those of an earlier one are over.
    fn take_early(&mut self, epoch: u64) {
        for snap in std::mem::take(&mut self.early) {
            match snap.origin_epoch.cmp(&epoch) {
                Ordering::Greater => self.early.push_back(snap),
                Ordering::Equal => {
                    self.now.fold(snap, self.moment);
                }
                Ordering::Less => self.past.stale_epoch_rows += snap.realms.len() as u64,
            }
        }
    }

    /// ★ A CHANGE of the newest picture: `added` came into it or got another look, and `removed` left it. Answers whether it
    /// was taken: a change of another epoch is not, the next level says all of it again.
    ///
    /// # Errors
    /// [`SceneError`]: the change is malformed. The picture stays as it was.
    pub fn on_change(
        &mut self,
        epoch: u64,
        added: &[SceneRow],
        removed: &[RealmId],
    ) -> Result<bool, SceneError> {
        if epoch != self.now.epoch {
            return Ok(false);
        }
        self.now.scene = Arc::new(self.now.scene.with_delta(added, removed)?);
        self.now.realms.forget(removed);
        self.now.realms.state(added);
        Ok(true)
    }

    /// ★ THE POSES OF ONE TICK, for the picture whose epoch they carry. Late ones of the picture before go into that one:
    /// it is still drawn.
    pub fn on_poses(&mut self, snap: RealmSnapshotDatagram) -> RealmVerdict {
        let (epoch, tick) = (snap.origin_epoch, snap.universe_tick);
        if epoch > self.now.epoch {
            self.newest = self.newest.max(Some(tick));
            self.early.push_back(snap);
            // A bound: the moment that is drawn never needs an older one.
            self.early
                .retain(|waits| waits.universe_tick.0 + KEPT_TICKS >= tick.0);
            return RealmVerdict::HeldNextEpoch;
        }
        let mut all = self.before.iter_mut().chain(once(&mut self.now));
        let Some(picture) = all.find(|picture| picture.epoch == epoch) else {
            self.past.stale_epoch_rows += snap.realms.len() as u64;
            return RealmVerdict::DropStaleEpoch;
        };
        let verdict = picture.fold(snap, self.moment);
        self.newest = self.newest.max(picture.newest);
        self.settle();
        verdict
    }

    /// The figures of one tick, on one subscription. `held` are the subscriptions that the client has.
    ///
    /// ★ A subscription later than each of them opens with a word that is still on its way ([`Pictures::on_held`]). Its
    /// figures wait, and they say already where the player stands.
    ///
    /// **Example.** The player steps out of the hull, and the lane of the words waits a quarter of a second for a lost packet.
    /// The star system's figures of the player come on time. So the client knows that the player left the hull, and it draws
    /// the hull's picture no farther than to its last tick.
    pub fn on_figures(
        &mut self,
        held: &BTreeSet<SubId>,
        snap: SnapshotDatagram,
    ) -> SnapshotVerdict {
        let own = self.figures.own_entity();
        let own = snap.entities.iter().find(|row| Some(row.entity) == own);
        let stands = own.map(|row| row.pose.sanitized());
        let (sub, tick) = (snap.sub, snap.universe_tick);
        self.opened = self.opened.max(held.last().copied());
        let is_early = self.opened.is_none_or(|newest| sub > newest);
        let verdict = if is_early {
            self.early_figures.push_back(snap);
            self.early_figures
                .retain(|waits| waits.universe_tick.0 + KEPT_TICKS >= tick.0);
            SnapshotVerdict::DropForeignSub
        } else {
            self.figures.stands_at(self.moment);
            self.figures.on_snapshot(held, snap)
        };
        if is_early | (verdict == SnapshotVerdict::Apply) {
            self.newest = self.newest.max(Some(tick));
            if let Some(pose) = stands {
                self.the_player_stands(sub, pose);
            }
            self.settle();
        }
        verdict
    }

    /// Another subscription opened, and `held` are the ones that the client has now: the figures that waited for it are taken.
    pub fn on_held(&mut self, held: &BTreeSet<SubId>) {
        self.opened = self.opened.max(held.last().copied());
        for snap in std::mem::take(&mut self.early_figures) {
            self.on_figures(held, snap);
        }
    }

    /// A row of the player's own figure came on `sub`. The gateway counts the subscriptions up. So a later one than
    /// the picture's own, in another realm, says that the player went on; an earlier one is the copy that the last realm still
    /// states for some ticks.
    ///
    /// ★ A quick way back can come on the older subscription, because it is still open. Then the copy of the realm between
    /// stands on the later one. It ends some ticks behind the way back ([`copy_ends`]), so its rows say nothing.
    fn the_player_stands(&mut self, sub: SubId, pose: StampedPose) {
        let (realm, tick) = (pose.frame.realm(), pose.universe_tick);
        if self.now.origin.is_none_or(|origin| origin == realm) {
            self.now.sub = self.now.sub.max(Some(sub));
            // The player is back here: a re-home brought it to this realm again.
            self.left = self.left.filter(|later| later.sub > sub);
            return;
        }
        let ends = copy_ends(self.figures.tick_hz());
        let ends = self.now.since.map(|since| since.0 + ends);
        let is_last = self.now.came_from == Some(realm);
        let is_copy = is_last & ends.is_none_or(|ends| tick.0 < ends);
        let is_later = self.now.sub.is_some_and(|here| sub > here);
        let is_newest = self.left.is_none_or(|left| sub >= left.sub);
        if is_later & is_newest & !is_copy {
            let same = self
                .left
                .filter(|left| (left.sub, left.realm) == (sub, realm));
            let earlier = same.filter(|left| left.since <= tick);
            self.left = Some(earlier.unwrap_or(Left {
                sub,
                realm,
                since: tick,
                facing: pose.orient,
            }));
        }
    }

    /// What follows from what came: up to which tick each picture is whole, the tick from which the newest one is drawn, and
    /// what is played out.
    fn settle(&mut self) {
        for picture in &mut self.before {
            picture.whole = picture.whole.max(picture.brought(&self.figures, false));
        }
        let here = self.now.brought(&self.figures, self.left.is_none());
        self.now.whole = self.now.whole.max(here);
        let Some(origin) = self.now.origin else {
            return;
        };
        // (The first one that came stays: the track forgets it after some ticks. ★ And no picture begins before the player stands in
        // its realm: where the first rows were lost, or where the last stay's copy hides them, the body went over in its first tick at
        // the latest. ★ So the picture never waits for the end of that copy: it is drawn before that end, and a picture whose step
        // nobody knows takes the look over without the turn of the two realms.)
        let first = self.now.after.min(self.now.begins);
        let found = self.figures.own_from(origin, first);
        let found = found.map(|tick| tick.min(self.now.begins));
        self.now.since = self.now.since.or(found);
        self.read_the_steps();
        if self.now.from.is_none() {
            self.now.from = match self.figures.own_entity() {
                Some(_) => self.figures.own_from(origin, self.now.begins),
                None => Some(self.now.begins),
            };
        }
        // A picture is over when the one after it is drawn for longer than anything is kept.
        let newest = self.whole_tick().map_or(0, |tick| tick.0);
        let is_played_out = |from: UniverseTick| from.0 + KEPT_TICKS <= newest;
        let after = self.before.iter().chain(once(&self.now)).skip(1);
        let over = after.filter(|picture| picture.from.is_some_and(is_played_out));
        let over = over.count();
        let steps = self.before.iter().chain(once(&self.now)).skip(1);
        self.went = steps.take(over).fold(self.went, Went::into_stay);
        for picture in self.before.drain(..over) {
            self.past = self.past.plus(picture.realms.counts());
        }
        // ★ Nothing older is drawn from here on: a figure that did not come in this stay is not there.
        let is_alone = (over > 0) & self.before.is_empty();
        if let Some(since) = self.now.since.filter(|_| is_alone) {
            self.figures.forget_before(origin, since);
        }
        let shown = self.before.iter().filter_map(|picture| picture.origin);
        let shown: Vec<RealmId> = shown.chain(once(origin)).collect();
        let oldest = UniverseTick(newest.saturating_sub(KEPT_TICKS));
        self.figures.keep(&shown, oldest);
    }

    /// ★ HOW THE BODY STEPPED OVER is read while the pictures hold the tick of the step, and it is kept ([`stepped`]): the next frame
    /// can come much later (F8-16a, rule 14; FOUND by a second review).
    ///
    /// **Example.** A friend flies into a ship that turns by 50° a second, and the first look into it makes the window compile a
    /// pipeline for half a second. Before, the friend's look went over with the turn of the next frame, 26° beside the body, and
    /// it stayed so: `W` pushed the ship that way.
    fn read_the_steps(&mut self) {
        for nth in 0..self.before.len() {
            let last = (0..=nth).rfind(|old| self.before[*old].since.is_some());
            let next = self.before.get(nth + 1).unwrap_or(&self.now);
            let over = next.origin.zip(next.since).filter(|_| !next.is_kept);
            let Some((last, over)) = last.zip(over) else {
                continue;
            };
            let step = stepped(&self.before[last], over, Some(next));
            let next = self.before.get_mut(nth + 1).unwrap_or(&mut self.now);
            (next.step, next.is_kept) = step;
        }
    }

    /// The client's own figure.
    pub fn set_own_entity(&mut self, entity: EntityId) {
        self.figures.set_own_entity(entity);
    }

    /// The universe's rate, as the gateway stated it.
    pub fn set_tick_hz(&mut self, tick_hz: f64) {
        self.figures.set_tick_hz(tick_hz);
    }

    /// A figure left ([`DeliveredView::remove_entity`]).
    pub fn remove_entity(&mut self, entity: EntityId, at: UniverseTick) {
        self.figures.remove_entity(entity, at);
    }

    /// A subscription closed ([`DeliveredView::drop_sub`]): the player does not stand there any more.
    pub fn drop_sub(&mut self, sub: SubId) {
        self.figures.drop_sub(sub);
        self.left = self.left.filter(|later| later.sub != sub);
    }

    /// The pictures, the oldest first.
    fn all(&self) -> impl DoubleEndedIterator<Item = &Picture> {
        self.before.iter().chain(once(&self.now))
    }

    /// The stays of the player's body, the oldest first: one for each picture, and the one whose picture is still on its way.
    fn stays(&self) -> Vec<Stay> {
        let mut went = self.went;
        let mut stays = Vec::new();
        for (nth, picture) in self.all().enumerate() {
            went = if nth > 0 {
                went.into_stay(picture)
            } else {
                went
            };
            stays.push(picture.stay(went));
        }
        let last = self.all().rfind(|picture| picture.since.is_some());
        stays.extend(self.left.map(|left| {
            let over = (left.realm, left.since);
            let step = last.and_then(|last| stepped(last, over, None).0);
            Stay {
                realm: Some(left.realm),
                since: Some(left.since),
                epoch: self.now.epoch + 1,
                faces: Some(left.facing),
                went: went.over(step),
            }
        }));
        stays
    }

    /// ★ THE NEWEST TICK THAT CAME, also of what waits for its word: the clock reads the server's time off it. A datagram's tick
    /// was the newest one when the datagram arrived. Where the level after it lands some ticks later, the clock must not go
    /// back to it. `None` before anything came.
    #[must_use]
    pub fn newest_tick(&self) -> Option<UniverseTick> {
        self.newest
    }

    /// ★ THE NEWEST TICK OF WHICH EVERYTHING CAME (F8-16b): the clock draws nothing past it. `None` before a picture is whole.
    #[must_use]
    pub fn whole_tick(&self) -> Option<UniverseTick> {
        self.all().filter_map(|picture| picture.whole).max()
    }

    /// The moment `moment` is drawn now: what came before it is not needed any more.
    pub fn stands_at(&mut self, moment: Option<f64>) {
        self.moment = moment;
    }

    /// Every figure that the client holds, in every realm.
    #[must_use]
    pub fn figures(&self) -> &DeliveredView {
        &self.figures
    }

    /// What the feed of the poses brought and what was refused, over the session.
    #[must_use]
    pub fn counts(&self) -> RealmFeedCounts {
        let counts = self.all().map(|picture| picture.realms.counts());
        counts.fold(self.past, RealmFeedCounts::plus)
    }

    /// ★ WHAT IS DRAWN AT THE MOMENT `cursor`, in universe ticks: the newest picture whose first tick is there. Before the
    /// first tick of each of them it is the oldest one.
    ///
    /// ★ A PICTURE IS READ UP TO THE LAST TICK THAT IT HOLDS WHOLE: its poses, and the player's own figure in it. So the eye and
    /// what it sees stand in one instant, also where the next level comes late.
    ///
    /// **Example.** The player steps out of the hull at tick 500, and the star system's level comes a third of a second later
    /// than its poses. The hull's picture is drawn up to tick 500 and stands there. The hull's own copy of the player goes on
    /// to tick 502, but the planets of that picture end at tick 500: an eye at tick 502 would see them 3 km off.
    #[must_use]
    pub fn drawn_at(&self, cursor: f64) -> Drawn<'_> {
        let is_there = |from: UniverseTick| tick_to_f64(from) <= cursor;
        let newest = self
            .all()
            .rfind(|picture| picture.from.is_some_and(is_there));
        let oldest = self.all().find(|picture| picture.from.is_some());
        let picture = newest.or(oldest).unwrap_or(&self.now);
        let ends = picture.whole.map_or(f64::INFINITY, tick_to_f64);
        Drawn {
            all: self,
            picture,
            at: cursor.min(ends),
            ends,
        }
    }

    /// The newest picture at its newest poses: what the gateway said last. A player sees [`Pictures::drawn_at`].
    #[must_use]
    pub fn newest(&self) -> Drawn<'_> {
        Drawn {
            all: self,
            picture: &self.now,
            at: f64::INFINITY,
            ends: f64::INFINITY,
        }
    }
}

/// ★ WHERE THE PLAYER'S BODY STANDS at the moment of a frame ([`Drawn::body`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// The realm that it stands in.
    pub realm: RealmId,
    /// How the axes of that realm lie in the picture that is drawn: a direction `d` in that realm is `lies * d` in the picture.
    /// `None` where the picture stands in that realm's own frame.
    pub lies: Option<DQuat>,
    /// The way that the body faces, in that realm's axes.
    pub facing: DQuat,
    /// The way that it faces in the three rows round the moment, the oldest first: they say about which up it turns.
    pub rows: [DQuat; 3],
    /// The tick of the last one of them: up to it the body is on one line, from the second row to the third.
    pub next: f64,
    /// The body's way through the realms up to this one: the look goes over with it.
    pub went: Went,
}

/// ★ ONE PICTURE AT ONE MOMENT: every reading of a frame comes from here, so they all are of the same instant and in the
/// same realm's frame.
#[derive(Clone, Copy, Debug)]
pub struct Drawn<'a> {
    all: &'a Pictures,
    picture: &'a Picture,
    /// The moment, in universe ticks.
    at: f64,
    /// The last moment that this picture can be read at.
    ends: f64,
}

impl<'a> Drawn<'a> {
    /// The same picture at another moment. The ground is asked for at the newest one: that eye must stand in the picture
    /// that is on the screen.
    #[must_use]
    pub fn at_moment(&self, cursor: f64) -> Drawn<'a> {
        Drawn {
            at: cursor.min(self.ends),
            ..*self
        }
    }

    /// The moment, in universe ticks.
    #[must_use]
    pub fn at(&self) -> f64 {
        self.at
    }

    /// How many ticks a second has.
    #[must_use]
    pub fn tick_hz(&self) -> f64 {
        self.all.figures.tick_hz()
    }

    /// The realm that the player stands in, in whose frame each pose is stated. `None` before the first level.
    #[must_use]
    pub fn origin(&self) -> Option<RealmId> {
        self.picture.origin
    }

    /// The number that the gateway gave to this picture.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.picture.epoch
    }

    /// The scene as the gateway stated it, with each realm where its level put it.
    #[must_use]
    pub fn level(&self) -> &'a RealmScene {
        &self.picture.scene
    }

    /// ★ THE SCENE TO DRAW: each realm where it stands at this moment.
    #[must_use]
    pub fn scene(&self) -> RealmScene {
        let picture = self.picture;
        picture
            .scene
            .overlaid_at(&picture.realms, self.at, picture.origin)
    }

    /// The motion of the realms.
    #[must_use]
    pub fn realms(&self) -> &'a RealmView {
        &self.picture.realms
    }

    /// The figures that stand in this picture's realm, each one once.
    #[must_use]
    pub fn figures(&self) -> Vec<(EntityId, SubId, RenderPose)> {
        let figures = &self.all.figures;
        figures.rendered_in(self.picture.origin, self.at)
    }

    /// How the figures' tracks lie around this moment ([`DeliveredView::window_census`]).
    #[must_use]
    pub fn figure_windows(&self) -> (u32, u32, u32) {
        let figures = &self.all.figures;
        figures.window_census(self.picture.origin, self.at)
    }

    /// How the realms' tracks lie around this moment ([`RealmView::window_census`]).
    #[must_use]
    pub fn realm_windows(&self) -> (u32, u32, u32) {
        self.picture.realms.window_census(self.at)
    }

    /// The ticks of the two words between which a thing is drawn at this moment: a realm, or the player's own figure for `None`.
    /// Both are its newest word where the picture stands past that word, because no thing is carried on.
    ///
    /// **Example.** The words of ticks 101 and 102 were lost on the way. At the moment 101.6 System 7 is drawn on the line
    /// between its places at the ticks 100 and 103.
    #[must_use]
    pub fn words_of(&self, who: Option<RealmId>) -> Option<(UniverseTick, UniverseTick)> {
        match who {
            Some(realm) => self.picture.realms.realm_words(realm, self.at),
            None => {
                let figures = &self.all.figures;
                figures.own_words(self.picture.origin?, self.at)
            }
        }
    }

    /// The frame that the player's own figure stands in. `None` while none of it came.
    #[must_use]
    pub fn own_frame(&self) -> Option<FrameRef> {
        self.all.figures.own_frame(self.picture.origin)
    }

    /// The stay of the player's body at this moment, and how its realm lies in this picture (`None` for this picture's own).
    fn stay(&self) -> Option<(Stay, Option<DQuat>)> {
        let is_there = |since: UniverseTick| tick_to_f64(since) <= self.at;
        let mut stays = self.all.stays().into_iter().rev().peekable();
        let later = std::iter::from_fn(|| stays.next_if(|stay| stay.epoch > self.picture.epoch));
        // (Each later stay is taken off, also behind the one that is found: the picture's own one comes next.)
        let later: Vec<Stay> = later.collect();
        let mut there = later.into_iter();
        let there = there.find(|stay| stay.since.is_some_and(is_there));
        let lies = there.and_then(|stay| self.turn_from(stay.realm?));
        let ahead = there.zip(lies).map(|(stay, lies)| (stay, Some(lies)));
        ahead.or_else(|| stays.next().map(|stay| (stay, None)))
    }

    /// ★ WHERE THE PLAYER'S BODY STANDS at this moment. The next realm's computer takes the player over some ticks before the
    /// picture changes. From that tick on the body turns with that realm, so the camera's look does too: the look stands in
    /// the axes of the body's realm, whichever picture is drawn. `None` while the player's own figure did not come.
    ///
    /// **Example.** A ship turns by 50° a second, and a friend flies into it. The ship takes the friend over at tick 500, and
    /// the picture becomes the ship's at tick 501. Between the two the friend already turns with the ship, by 2.5°. The view
    /// does so too. So nothing jumps at tick 501, and `W` pushes the way that the friend looks.
    #[must_use]
    pub fn body(&self) -> Option<Body> {
        let (stay, lies) = self.stay()?;
        let realm = stay.realm?;
        let first = stay.faces.zip(stay.since);
        let first = first.map(|(faces, since)| (faces, ([faces; 3], since)));
        let facing = self.all.figures.own_facing(realm, self.at);
        let (facing, (rows, next)) = facing.or(first)?;
        Some(Body {
            realm,
            lies,
            facing,
            rows,
            next: tick_to_f64(next),
            went: stay.went,
        })
    }

    /// ★ WHERE THE PICTURE'S REALM STANDS IN THE GALAXY at this moment: the stars are placed by it, in the same instant as
    /// every body. `None` until the chain of the player's realms reaches the galaxy.
    #[must_use]
    pub fn sky_anchor(&self) -> Option<StampedPose> {
        self.picture.sky_at(self.at)
    }

    /// ★ HOW THE AXES OF ANOTHER REALM LIE HERE at this moment: a direction `d` in that realm's frame is `turn * d` in this
    /// picture's. `None` where the picture does not hold that realm.
    ///
    /// **Example.** The player stands in a hull that is turned by 90° and steps out into the star system. The hull's row in
    /// the star system's picture says how the hull lies there.
    #[must_use]
    pub fn turn_from(&self, realm: RealmId) -> Option<DQuat> {
        self.picture.lies(realm, self.at).map(|(turn, _)| turn)
    }
}

#[cfg(test)]
mod tests;
