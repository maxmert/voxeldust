//! ★ G-TOLD (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): what a client is told is its picture.
//!
//! The gateway makes a picture's looks again only where something changed, shares each look and each encoded row
//! between the sessions, and says only what the client does not know. So a gate holds the client's side: a model client
//! applies each message of a story ([`super::story`]), and after each tick that tells it something it must hold two
//! things: the looks that the plain making gives, from nothing but what the gateway's windows hold at that moment
//! ([`made`]), and the places that the story's own world had at the picture's tick, which no code of the gateway takes
//! part in: each realm that the world asks for is there ([`due`]), and each realm that is there stands where the world
//! had it, and is turned as the world had it turned, round a player whose hull turns too ([`Eye`], F8-16a).

use super::story::{
    BEAT, Cast, GALAXY, HOLD, Line, NEAR, OUTAGE, Place, STAR_SYSTEMS, Said, Stood, Story, THIRD,
    TOLD_BY, World, flies, frame_in, said_to, ship,
};
use super::*;
use std::borrow::Cow;
use vd_core::glam::DQuat;
use vd_core::pose::LatticePos;
use vd_sim::stub::COPY_TICKS;

/// ★ The hull that crosses between the two star systems in a story, with its pilot aboard. No player beside it loses it.
fn crosses() -> RealmId {
    ship(2)
}

/// A realm as a client is told it: the realm that it stands in, and its look.
type Told = (Option<RealmId>, Vec<u8>);

/// A ship that went out of a picture: the number of the first picture without it and its tick, and the windows of that picture.
type WentOut = ([u64; 2], Vec<(WindowId, RealmId)>);

/// One client's picture, as its messages make it.
#[derive(Debug, Default)]
struct Client {
    /// The realm that the client stands in, in whose frame each row of its picture stands.
    origin: Option<RealmId>,
    epoch: u64,
    told: BTreeMap<RealmId, Told>,
    /// ★ Each realm that the client keeps something of, its track and its ground: from its first word on, until a delta
    /// says that it left. With the picture since when the picture lacks it (F8-15e part (b)).
    kept: BTreeMap<RealmId, Option<u64>>,
    /// Whether the last tick that spoke told a whole level.
    levelled: bool,
    /// For how many ticks the client heard nothing.
    silent: u64,
    /// For how many pictures in a row whole levels came and named no realm that is to leave. (★ CORRECTED by F8-16c: for how many ticks. FOUND by
    /// the second cast: where the computer of the player's own realm hangs, each beat says the same picture again.)
    owes: u64,
    /// Whether the picture held each star system once.
    is_whole: bool,
    /// Whether the last picture showed the hull that crosses ([`crosses`]) with a look.
    the_hull_is_lit: bool,
    /// The realms that the client keeps, each with the number of the last picture that showed it with a look; and those that the picture of
    /// the tick before had, and showed with a look.
    lit: BTreeMap<RealmId, u64>,
    was_told: BTreeSet<RealmId>,
    was_lit: BTreeSet<RealmId>,
    /// ★ The windows that the last judged picture was made of ([`made_of`]), and the tick of the first one that was made of these; the ships that
    /// the last one had ([`Stood`]), with the one in which the player was; each ship that went out of one while a window told of it
    /// ([`WentOut`]); and the tick of the last picture in which a ship stood in another one and nobody told who was in that.
    way: Vec<(WindowId, RealmId)>,
    made_since: u64,
    stood: BTreeMap<RealmId, Stood>,
    out: BTreeMap<RealmId, WentOut>,
    untold: BTreeMap<RealmId, u64>,
    /// The poses of the newest picture, in the order that they came in, and their tick.
    poses: Vec<RealmSnap>,
    tick: u64,
    /// Whether poses came in the last tick that was heard.
    is_posed: bool,
    anchor: Option<StampedPose>,
    frame_id: u64,
    /// ★ The tick of the newest poses in the frame of the realm that the client stands in; and after a whole level in another
    /// realm's frame, until its first poses, the tick of the old picture's last ones (F8-16a).
    shown: Option<u64>,
    old: Option<u64>,
    /// How often the picture changed to another realm's frame, and how often the new one began behind the old one's last
    /// tick, so there was no tick that both of them show.
    turns: u64,
    apart: u64,
    /// ★ The pictures that the client was shown (F8-16a): a tick in which the picture turns shows two.
    pictures: window::PictureClock,
    /// Where the last tick that was heard turned the picture, and said the old one in that same tick: the realm that the
    /// client stood in before, each realm of that picture, and the number of its last one. (★ CORRECTED by F8-16a: an old
    /// picture that was not said again keeps the looks and the charters that it had.)
    turned: Option<(RealmId, Vec<RealmId>, u64)>,
}

impl Client {
    /// Apply what one tick sent, word by word in the order that it was said, and give whether it says a picture. Each
    /// message must be one that the client can use: a delta or a row of the picture's own epoch, and a delta that tells
    /// something new.
    ///
    /// ★ A PICTURE IN ANOTHER REALM'S FRAME SAYS ITS TICK AT ONCE, also where nobody is in it (F8-16b, rule 4): the client's
    /// clock goes no farther than the last tick that both feeds brought.
    fn hear(&mut self, words: Vec<Said>) -> bool {
        (self.levelled, self.is_posed, self.turned) = (false, false, None);
        self.was_told = self.told.keys().copied().collect();
        self.was_lit = self.told_with_a_look();
        let (turns, mut spoken) = (self.turns, false);
        for word in words {
            spoken |= !matches!(word, Said::Figures(_));
            match word {
                Said::Control(control) => self.is_told(control),
                Said::Poses(part) => self.is_shown(part),
                Said::Figures(_) => {}
            }
            // (Word by word: a tick in which the picture turns can tell two whole levels.)
            let there = self.told.keys().map(|realm| (*realm, None));
            self.kept.extend(there);
        }
        let (lit, now) = (self.told_with_a_look(), self.pictures.passed());
        self.lit.extend(lit.into_iter().map(|realm| (realm, now)));
        self.lit.retain(|realm, _| self.kept.contains_key(realm));
        assert!(
            (self.turns == turns) | self.is_posed,
            "a picture in another realm's frame came without its tick"
        );
        spoken
    }

    /// The realms of the picture that have a look.
    fn told_with_a_look(&self) -> BTreeSet<RealmId> {
        let looks = self.told.iter().filter(|(_, (_, bag))| !bag.is_empty());
        looks.map(|(realm, _)| *realm).collect()
    }

    /// A word on the reliable lane.
    fn is_told(&mut self, control: ServerControlMsg) {
        match control {
            ServerControlMsg::RealmRegistry {
                origin,
                origin_epoch,
                rows,
            } => {
                assert!(origin_epoch >= self.epoch, "an epoch never goes back");
                let before = self.origin.filter(|before| *before != origin);
                self.turns += u64::from(before.is_some());
                self.old = before.and_then(|_| self.shown.take());
                let (shown, now) = (self.told.keys().copied(), self.pictures.passed());
                let went_on = before.filter(|_| self.is_posed);
                self.turned = went_on.map(|before| (before, shown.collect(), now));
                // (★ CORRECTED by F8-16a: a new picture shows nobody until its own poses come. FOUND by a wide run: a player
                // who crosses in the first ticks behind a login.)
                if before.is_some() {
                    self.poses.clear();
                    self.is_posed = false;
                }
                (self.origin, self.epoch) = (Some(origin), origin_epoch);
                let told = rows.into_iter();
                self.told = told.map(|row| (row.realm, (row.parent, row.bag))).collect();
                self.levelled = true;
            }
            ServerControlMsg::RealmSceneDelta {
                origin_epoch,
                added,
                removed,
                ..
            } => {
                assert_eq!(
                    origin_epoch, self.epoch,
                    "a delta of the picture's own epoch"
                );
                for realm in removed {
                    let kept = self.kept.remove(&realm);
                    assert!(kept.is_some(), "{realm:?} leaves a client that keeps it");
                    self.told.remove(&realm);
                }
                for row in added {
                    let told = (row.parent, row.bag);
                    let before = self.told.insert(row.realm, told.clone());
                    assert_ne!(before, Some(told), "a delta tells something new");
                }
            }
            _ => {}
        }
    }

    /// One part of a picture's tick.
    fn is_shown(&mut self, part: RealmSnapshotDatagram) {
        assert_eq!(
            part.origin_epoch, self.epoch,
            "poses of the picture's epoch"
        );
        if part.frame_id != self.frame_id {
            assert_eq!(part.frame_id, self.frame_id + 1, "no frame is skipped");
            (self.frame_id, self.anchor) = (part.frame_id, part.sky_anchor);
            self.poses.clear();
        }
        assert_eq!(
            part.sky_anchor, self.anchor,
            "each part states the one anchor"
        );
        self.poses.extend(part.realms);
        self.pictures.passes(part.universe_tick);
        (self.tick, self.is_posed) = (part.universe_tick.0, true);
        self.shown = Some(self.tick);
        self.apart += u64::from(self.old.take().is_some_and(|old| self.tick > old));
    }

    /// The realms that the client still keeps and that its picture, now the `now`-th one, lacks for longer than `hold`
    /// pictures.
    fn kept_too_long(&mut self, now: u64, hold: u64) -> Vec<RealmId> {
        let told = &self.told;
        let out = self
            .kept
            .iter_mut()
            .filter(|(realm, _)| !told.contains_key(realm));
        out.filter_map(|(realm, since)| {
            let since = *since.get_or_insert(now);
            (since + hold < now).then_some(*realm)
        })
        .collect()
    }
}

/// The realm that a told one stands in, and the size of its look.
type Shape = (Option<RealmId>, usize);

/// The realms that one picture tells another way than the other one, each with its two shapes.
fn unlike(
    a: &BTreeMap<RealmId, Told>,
    b: &BTreeMap<RealmId, Told>,
) -> Vec<(RealmId, [Option<Shape>; 2])> {
    let all: BTreeSet<RealmId> = a.keys().chain(b.keys()).copied().collect();
    let other = all.into_iter().filter(|realm| a.get(realm) != b.get(realm));
    let shape = |told: Option<&Told>| told.map(|(parent, bag)| (*parent, bag.len()));
    let both = other.map(|realm| (realm, [a.get(&realm), b.get(&realm)].map(shape)));
    both.collect()
}

/// The way up from a player's realm, as the world had it at one tick: that realm and each one above it, up to the first
/// one whose level of that tick the gateway does not hold, or whose still children it did not hear yet. Each with the
/// window that holds the level.
type Way = BTreeMap<RealmId, WindowId>;

/// The way up from `origin` at tick `t`.
fn way_up(story: &Story, rig: &Rig, origin: RealmId, t: u64) -> Way {
    let (world, sessions) = (story.stood(t), rig.world.resource::<GatewaySessions>());
    let up = std::iter::successors(Some(origin), |realm| world[realm].parent);
    let (mut way, mut scope) = (Way::new(), WindowScope::Occupants);
    for author in up {
        let level = sessions
            .windows
            .all()
            .filter(|(id, _)| story.is_served(*id))
            .filter(|(_, held)| (held.author() == Some(author)) & (held.scope() == scope))
            .find(|(_, held)| held.ingest.level_at(UniverseTick(t)).is_some());
        let Some((window, _)) = level else { break };
        way.insert(author, window);
        scope = WindowScope::Child(author);
    }
    way
}

/// The windows that the picture of `client` is made of, leaf first, each with its author.
fn made_of(rig: &Rig, client: NodeId) -> Vec<(WindowId, RealmId)> {
    let sessions = rig.world.resource::<GatewaySessions>();
    let scene = &sessions.by_session[&sessions.by_client[&client]].shadow;
    let authors = || scene.chain_authors.iter().copied();
    let scopes = std::iter::once(WindowScope::Occupants).chain(authors().map(WindowScope::Child));
    let parts = scene.fold.as_ref().map_or(0, |fold| fold.fresh_levels);
    let hops = authors().zip(scopes).take(parts);
    let made_of = hops.filter_map(|(author, scope)| {
        let mut windows = sessions.windows.all();
        let held = windows.find(|(_, held)| (held.author(), held.scope()) == (Some(author), scope));
        held.map(|(id, _)| (id, author))
    });
    made_of.collect()
}

/// The windows on the computers round `origin` at the tick `t`, whatever each of them heard: the one on the player's own
/// realm, and the one round each realm of the way up. (★ CORRECTED by F8-16a: a window that did not say all of its opening
/// yet is a part of no picture, so nobody can ask it how a hull turns. A hull that crossed two ticks behind a login has such
/// a window on the computer that it left. ★ AND CORRECTED AGAIN, FOUND by a wide run: nor is any window above such a one, because a way up
/// has no gap. In the first ticks behind a login the universe relays what is in the galaxy before the galaxy's own window is whole.)
fn round_it(story: &Story, rig: &Rig, origin: RealmId, t: u64) -> Vec<WindowId> {
    let tuning = window_tuning(rig.world.resource::<GatewayConfig>());
    let (world, sessions) = (story.stood(t), rig.world.resource::<GatewaySessions>());
    let up = std::iter::successors(Some(origin), |realm| world[realm].parent);
    let scopes = std::iter::once(WindowScope::Occupants).chain(up.clone().map(WindowScope::Child));
    let speaks = up.map(Some).zip(scopes).map_while(|round| {
        let mut windows = sessions.windows.all();
        let window = windows.find(|(_, held)| (held.author(), held.scope()) == round);
        let speaks = window.filter(|(_, held)| held.ingest.confirmed(&tuning));
        speaks.map(|(id, _)| id)
    });
    speaks.collect()
}

/// ★ WHAT THE WORLD ITSELF ASKS FOR in a picture of tick `t`: each realm that was at that tick a child of a realm of
/// `way`. A child that stands still is asked for where the gateway heard so, and that it is in range
/// ([`Story::stands_there`]).
fn due(story: &Story, way: &Way, origin: RealmId, t: u64) -> BTreeSet<RealmId> {
    let there = story.stood(t).iter();
    let there = there.filter(|(realm, _)| **realm != origin);
    let asked = there.filter(|(realm, place)| {
        let window = place.parent.and_then(|parent| way.get(&parent));
        window.is_some_and(|window| place.moves | story.stands_there(*window, **realm, t))
    });
    asked.map(|(realm, _)| *realm).collect()
}

/// ★ THE EYE OF A PLAYER IN THE WORLD OF A PICTURE'S TICK (F8-16a): where each realm stood round the player's realm, and
/// how it was turned, whoever told the gateway of it. (No realm of a story that holds others turns, but a ship does.)
///
/// ★ WHAT STANDS IN A SHIP IS JUDGED BY THE SHIP (F8-16c, rule C-6): by its row in the same picture, which is judged by the world.
///
/// ★ EACH COMPUTER'S PART OF A PICTURE IS ITS WORLD AT ONE INSTANT. That is the picture's own tick, but for some ticks round
/// an outage of the orchestrator: the computers stop one after the other and go on one after the other, and nothing
/// catches that time up (F8-3). The last word of a computer that paused goes on for as long as the others speak. So its
/// part can stand ahead of its world there, or behind it, all of the part by the same number of ticks
/// ([`Story::instants_about`]). A hull that crossed a moment ago is a part of the one computer or of the other, whichever's
/// word the picture has it by.
///
/// ★ A SHIP WITH A PUSH STANDS WHERE THE NEAREST WORD OF IT GOES ON TO ([`Story::words_for`], F8-16a, rule 16): a word states
/// no push. So a word that speaks in place of a nearer one shows in the place.
struct Eye<'a> {
    world: Cow<'a, World>,
    origin: RealmId,
    tick: u64,
    /// The words by which the picture has each ship with a push, and each one that docks and takes off.
    words: BTreeMap<RealmId, Vec<(RealmId, u64)>>,
    /// By how many ticks the part of the computer of each realm stands ahead of its world; and each number of ticks that
    /// would be right for all that stays with that computer, the nearest first.
    ahead: BTreeMap<RealmId, i64>,
    may: BTreeMap<RealmId, Vec<i64>>,
    /// The realms whose turn the gateway cannot know now, each with the oldest and the newest tick of its words: a window
    /// heard one alone of them.
    unknown: BTreeMap<RealmId, [u64; 2]>,
    /// The ships with something in them ([`Story::hangars`]), and their rows.
    holders: BTreeSet<RealmId>,
    ships: BTreeMap<RealmId, StampedPose>,
}

/// What is wrong in a picture: each realm that it lacks, and each one that it draws at another place than the world had it
/// or turned another way, with how far off that is.
type Wrong = Vec<(RealmId, Option<[f64; 2]>)>;

impl<'a> Eye<'a> {
    /// ★ The eye of a player in `origin` who sees the picture `rows` of tick `tick`, and what is wrong in it: by the way that
    /// the world of the tick has the player's realm, and where that hull crossed a moment ago, by its way from before. (So it is with the
    /// ship in whose hangar the player's own one stands.)
    fn sees_right(
        story: &'a Story,
        (origin, tick): (RealmId, u64),
        way: &[(WindowId, RealmId)],
        asked: &BTreeSet<RealmId>,
        rows: &[RealmSnap],
    ) -> (Eye<'a>, Wrong) {
        let world = story.stood(tick);
        let judge = |world: Cow<'a, World>| {
            let eye = Eye::of(story, world, (origin, tick), way, rows);
            let wrong = eye.misplaced(story, asked, rows);
            (eye, wrong)
        };
        let (eye, wrong) = judge(Cow::Borrowed(world));
        if wrong.is_empty() {
            return (eye, wrong);
        }
        let up = std::iter::successors(Some(origin), |realm| world[realm].parent);
        let hulls: Vec<RealmId> = up
            .take_while(|realm| flies(*realm) | (*realm == origin))
            .collect();
        let others = hulls.into_iter().flat_map(|hull| {
            let ways = story.ways_of(hull, tick, &eye.said_of(hull));
            ways.into_iter().skip(1).map(move |way| (hull, way))
        });
        let others: Vec<(RealmId, Place)> = others.collect();
        let others = others.into_iter().map(|(hull, way)| {
            let mut world = world.clone();
            world.insert(hull, way);
            judge(Cow::Owned(world))
        });
        let all = std::iter::once((eye, wrong)).chain(others);
        let best = all.min_by_key(|(_, wrong)| wrong.len());
        best.expect("the world of the tick is one")
    }

    /// The eye of a player in `origin` at tick `tick` who sees the picture `rows` in `world`.
    fn of(
        story: &Story,
        world: Cow<'a, World>,
        (origin, tick): (RealmId, u64),
        way: &[(WindowId, RealmId)],
        rows: &[RealmSnap],
    ) -> Eye<'a> {
        // The player's realm and those round it first, then each other one behind the realm that it stands in.
        let up = |from: RealmId| std::iter::successors(Some(from), |realm| world[realm].parent);
        let round: Vec<RealmId> = up(origin).collect();
        let others = world.keys().filter(|realm| !round.contains(realm));
        let mut others: Vec<RealmId> = others.copied().collect();
        others.sort_by_key(|realm| up(*realm).count());
        let docks = |realm: &RealmId| story.hangars.iter().any(|(_, inside)| inside == realm);
        let drawn: BTreeSet<RealmId> = rows.iter().map(|row| row.realm).collect();
        // (And of each ship that ended, where the picture has it still.)
        let is_over =
            |realm: &RealmId, place: &Place| place.parent.is_none() & drawn.contains(realm);
        let pushed = world.iter();
        let pushed = pushed
            .filter(|(realm, place)| (place.swing_m > 0.0) | docks(realm) | is_over(realm, place));
        let words = pushed.map(|(realm, _)| (*realm, story.words_for(way, *realm, tick)));
        let words = words.collect();
        let holders: BTreeSet<RealmId> = story.hangars.iter().map(|(holder, _)| *holder).collect();
        let ships = rows.iter().filter(|row| holders.contains(&row.realm));
        let mut eye = Eye {
            world,
            origin,
            tick,
            words,
            ahead: BTreeMap::new(),
            may: BTreeMap::new(),
            unknown: story.heard_once(tick),
            ships: ships.map(|row| (row.realm, row.pose)).collect(),
            holders,
        };
        for computer in round.into_iter().chain(others) {
            let mut tries: Vec<i64> = story.instants_about(computer, tick).collect();
            if tries.len() == 1 {
                continue;
            }
            tries.sort_by_key(|ahead| ahead.abs());
            // (One that crossed a moment ago can be there by the word of the other computer.)
            let stays = |row: &&RealmSnap| {
                let ways = story.ways_of(row.realm, tick, &[]);
                ways.iter().all(|way| way.parent == Some(computer))
            };
            let own: Vec<&RealmSnap> = rows.iter().filter(stays).collect();
            tries.retain(|ahead| {
                eye.ahead.insert(computer, *ahead);
                let mut parts = own
                    .iter()
                    .map(|row| eye.off(row, &eye.world[&row.realm], *ahead));
                parts.all(|(_, is_right)| is_right)
            });
            eye.ahead
                .insert(computer, tries.first().copied().unwrap_or(0));
            eye.may.insert(computer, tries);
        }
        eye
    }

    /// The ticks of the words by which the picture can have `realm`, whoever says them: none for a thing that nobody pushes and
    /// that flies on in its realm.
    fn said_of(&self, realm: RealmId) -> Vec<u64> {
        let words = self.words.get(&realm).into_iter().flatten();
        words.map(|(_, said)| *said).collect()
    }

    /// By how many ticks what the parent of `place` says of it stands ahead of the world.
    fn ahead_of(&self, place: &Place) -> i64 {
        let ahead = place.parent.and_then(|parent| self.ahead.get(&parent));
        ahead.copied().unwrap_or(0)
    }

    /// How `realm` is turned in the axes of the world: what stands in a ship turns with it.
    fn facing_of(&self, realm: RealmId) -> DQuat {
        let up = std::iter::successors(Some(realm), |realm| self.world[realm].parent);
        let facings = up.map(|realm| {
            let place = &self.world[&realm];
            place.facing(self.tick, self.ahead_of(place))
        });
        facings.fold(DQuat::IDENTITY, |below, round| round * below)
    }

    /// How the player's realm is turned.
    fn facing(&self) -> DQuat {
        self.facing_of(self.origin)
    }

    /// Where the player's realm stands in the sky's frame, the galaxy's.
    fn in_the_sky_m(&self) -> DVec3 {
        let up = std::iter::successors(Some(self.origin), |realm| self.world[realm].parent);
        let below = up
            .take_while(|realm| *realm != GALAXY)
            .map(|realm| &self.world[&realm]);
        below.fold(DVec3::ZERO, |at_m, place| {
            let ahead = self.ahead_of(place);
            place.here_ahead(self.tick, ahead) + place.facing(self.tick, ahead) * at_m
        })
    }

    /// The ticks of the words by which the picture can have `realm` where it moves as `way` says: for a thing that nobody
    /// pushes each word says the same, so the picture's own tick stands for all.
    fn words_of(&self, realm: RealmId, way: &Place) -> Vec<u64> {
        let words = self.words.get(&realm).into_iter().flatten();
        let words = words.filter(|(by, _)| Some(*by) == way.parent);
        let words: Vec<u64> = words.map(|(_, said)| *said).collect();
        if words.is_empty() {
            vec![self.tick]
        } else {
            words
        }
    }

    /// Where `realm` stands round the player's realm in metres and in the axes of the world, if it moves as `way` says and stands
    /// `ahead` ticks ahead of its world, and how exact that is: both are counted up to the first realm that holds the two. The player's
    /// realm stands there by the word of the tick `by[0]`, and `realm` by the one of `by[1]`.
    fn round(&self, realm: RealmId, way: &Place, ahead: i64, by: [u64; 2]) -> (DVec3, f64) {
        let goes = |below: RealmId| {
            if below == realm {
                way
            } else {
                &self.world[&below]
            }
        };
        let up = |from: RealmId| {
            let mut at_m = DVec3::ZERO;
            let up = std::iter::successors(Some(from), move |below| goes(*below).parent);
            up.map(move |below| {
                let (here, place) = ((below, at_m), goes(below));
                let ahead = if below == realm {
                    ahead
                } else {
                    self.ahead_of(place)
                };
                let said = [(self.origin, by[0]), (realm, by[1])];
                let said = said.iter().find(|(pushed, _)| *pushed == below);
                let said = said.filter(|_| place.swing_m > 0.0);
                let stands = said.map_or_else(
                    || place.here_ahead(self.tick, ahead),
                    |(_, said)| place.goes_on(*said, self.tick),
                );
                at_m = stands + place.facing(self.tick, ahead) * at_m;
                here
            })
        };
        let own: BTreeMap<RealmId, DVec3> = up(self.origin).collect();
        let meets = up(realm).find_map(|(round, at_m)| Some((round, at_m, *own.get(&round)?)));
        let (round, at_m, own_m) = meets.expect("the universe holds the two");
        let there = self.facing_of(round) * (at_m - own_m);
        (there, exact_m(at_m).max(exact_m(own_m)))
    }

    /// Where a told row stands round the player's realm, and how it is turned, in the axes of the world. A row is stated in
    /// the player's own frame; one that is too far for its hull's turn is stated in the sky's.
    fn sees(&self, row: &RealmSnap) -> (DVec3, DQuat) {
        let (pos, tier) = (row.pose.pos, row.pose.frame.tier());
        let here = pos.delta_m(LatticePos::ORIGIN, tier);
        let in_the_sky_m = self.in_the_sky_m();
        if (row.pose.frame == frame_in(GALAXY)) & (in_the_sky_m != DVec3::ZERO) {
            return (here - in_the_sky_m, row.pose.orient);
        }
        (self.facing() * here, self.facing() * row.pose.orient)
    }

    /// ★ Where a told row stands in the ship that holds it, and how it is turned there (F8-16c, rule C-6): by the row of that ship
    /// in the same picture, and in the player's own ship as the row says. Nowhere, where the picture lacks the ship. None for
    /// what stands in no ship. (A far row in the frame of a player's hull that turns is turned as a number of 64 bits: ten
    /// centimetres off at a tenth of a light-year, where nobody sees a ship.)
    fn in_its_ship(&self, row: &RealmSnap, way: &Place) -> Option<(DVec3, DQuat)> {
        let holder = way.parent.filter(|parent| self.holders.contains(parent))?;
        let (pose, tier) = (row.pose, row.pose.frame.tier());
        if holder == self.origin {
            return Some((pose.pos.delta_m(LatticePos::ORIGIN, tier), pose.orient));
        }
        let round = self.ships.get(&holder);
        let round = round.filter(|round| round.frame == pose.frame);
        let there = round.map(|round| {
            let back = round.orient.inverse();
            (back * pose.pos.delta_m(round.pos, tier), back * pose.orient)
        });
        Some(there.unwrap_or((DVec3::INFINITY, DQuat::IDENTITY)))
    }

    /// How far a told row stands off from where its realm is if it moves as `way` says and stands `ahead` ticks ahead of its
    /// world, in metres, and how far it is turned off, in radians; and whether that is right. Where the gateway cannot know
    /// the turn, what the realm turns between the tick of its word and the picture's is no fault. (A ship that ended stands nowhere.)
    fn off(&self, row: &RealmSnap, way: &Place, ahead: i64) -> ([f64; 2], bool) {
        if way.parent.is_none() & flies(row.realm) {
            return ([f64::INFINITY; 2], false);
        }
        if let Some((here, facing)) = self.in_its_ship(row, way) {
            let stands = here.distance(way.here_ahead(self.tick, ahead));
            let off = [stands, askew(facing, way.facing(self.tick, ahead))];
            let is_own = row.pose.frame == frame_in(self.origin);
            let away = row
                .pose
                .pos
                .delta_m(LatticePos::ORIGIN, row.pose.frame.tier());
            let within_m = 1.0e-3 + f64::from(u8::from(is_own)) * exact_m(away);
            return (off, (off[0] <= within_m) & (off[1] <= ASKEW));
        }
        let (here, facing) = self.sees(row);
        let (owns, theirs) = (
            self.words_of(self.origin, &self.world[&self.origin]),
            self.words_of(row.realm, way),
        );
        let all = owns
            .iter()
            .flat_map(|own| theirs.iter().map(|their| [*own, *their]));
        let stands = all.map(|by| self.round(row.realm, way, ahead, by));
        let off_m = |(at_m, _): &(DVec3, f64)| (here - *at_m).length();
        let stands = stands.min_by(|one, other| off_m(one).total_cmp(&off_m(other)));
        let (at_m, exact_m) = stands.expect("each realm stands somewhere");
        let once = self.unknown.get(&row.realm);
        let off_ticks = once.map(|said| said.map(|said| self.tick.abs_diff(said)));
        let within = off_ticks.map_or(0, |[one, other]| one.max(other) + ahead.unsigned_abs());
        let askew = askew(facing, way.facing(self.tick, ahead)) - way.turns_in(within);
        let off = [(here - at_m).length(), askew.max(0.0)];
        // A number of 64 bits keeps a place to some parts in 10^16 of its distance.
        let within_m = 1.0e-3 + 1.0e-12 * at_m.length() + exact_m;
        (off, (off[0] <= within_m) & (off[1] <= ASKEW))
    }

    /// ★ The hulls of the picture `rows` that stand where they are and are turned another way (F8-16a, rule 16). One that is
    /// stated in the sky's own frame is past 29 AU: nobody sees how it is turned.
    fn askew_hulls(&self, rows: &[RealmSnap]) -> Vec<RealmId> {
        let near = rows
            .iter()
            .filter(|row| row.pose.frame == frame_in(self.origin));
        let askew = near.filter(|row| {
            let here = &self.world[&row.realm];
            let ahead = self.ahead_of(here);
            let is_there = self.off(row, here, ahead).1;
            let in_a_ship = self.in_its_ship(row, here);
            let (_, facing) = in_a_ship.unwrap_or_else(|| self.sees(row));
            is_there & (askew(facing, here.facing(self.tick, ahead)) > ASKEW)
        });
        askew.map(|row| row.realm).collect()
    }

    /// The realms of `asked` that the picture `rows` lacks, and each one that it draws at another place than the world had it
    /// or turned another way, with how far off that is.
    ///
    /// A hull that parked or flew off near this tick, and that no level of the tick names to the player, can stand where a word
    /// from before or from behind that says ([`Story::ways_of`]); and one that crossed near it, where the last word of the
    /// computer on the other side has it. That word can be older than what the same computer says now, so near an outage it
    /// stands at an instant of its own ([`Story::instants_about`]). (★ CORRECTED; FOUND by a wide run: so it is with the last
    /// word of a hull that went out and came back in, on the side where it is now.)
    fn misplaced(&self, story: &Story, asked: &BTreeSet<RealmId>, rows: &[RealmSnap]) -> Wrong {
        let drawn: BTreeSet<RealmId> = rows.iter().map(|row| row.realm).collect();
        let lacks = asked.difference(&drawn).map(|realm| (*realm, None));
        let wrong = rows.iter().filter_map(|row| {
            let here = &self.world[&row.realm];
            let (off, is_right) = self.off(row, here, self.ahead_of(here));
            if is_right {
                return None;
            }
            let ways = story.ways_of(row.realm, self.tick, &self.said_of(row.realm));
            let crossed = ways.iter().any(|way| way.parent != here.parent);
            let mut ways = ways
                .iter()
                .filter(|_| crossed | !asked.contains(&row.realm));
            let is_right = ways.any(|way| {
                // (The universe stands in no other realm. Where the eye itself is wrong, it is off too.)
                let Some(parent) = way.parent else {
                    return false;
                };
                if crossed {
                    let mut all = story.instants_about(parent, self.tick);
                    return all.any(|ahead| self.off(row, way, ahead).1);
                }
                let may = self.may.get(&parent).map_or(&[0][..], Vec::as_slice);
                may.iter().any(|ahead| self.off(row, way, *ahead).1)
            });
            (!is_right).then_some((row.realm, Some(off)))
        });
        lacks.chain(wrong).collect()
    }
}

/// How exact a place is as numbers of 64 bits, in metres: a few parts in 10^16 of how far away it is.
fn exact_m(place: DVec3) -> f64 {
    8.0 * f64::EPSILON * place.length()
}

/// How far a told facing may be turned from the world's, in radians: a metre at the far edge of a star system.
const ASKEW: f64 = 1.0e-9;

/// How far one facing is turned from another one, in radians, for a small turn. (The arc cosine of the two reads
/// nothing under 3e-8.)
fn askew(one: DQuat, other: DQuat) -> f64 {
    let turn = one.inverse() * other;
    2.0 * DVec3::new(turn.x, turn.y, turn.z).length()
}

/// The naive shelf of one client: each realm's last look with the picture that it was seen in, and how many pictures the
/// client was shown. (★ CORRECTED by F8-15e part (i): it counted the ticks before.) And the charter that
/// was stated last of each realm that the client keeps: a window that opens anew says the looks before the charters. With the
/// picture in which the client kept the realm last: the charter stays known for one hold behind that (F8-16a).
///
/// ★ A look that no window states ages only in a picture that has a new word of its realm (F8-16a, rule 17): the tick of the
/// word that each realm stood by in the last picture that showed it, and the tick of the last picture. One that a window
/// stated when the picture was said last is one picture old in the next one. (★ CORRECTED: at the beat the same picture is
/// said again, and a window that stated the look can be gone by then. FOUND by a wide run.)
#[derive(Clone, Debug, Default)]
struct Shelf {
    looks: BTreeMap<RealmId, (Vec<u8>, u64)>,
    live: BTreeSet<RealmId>,
    charters: BTreeMap<RealmId, (Vec<u8>, u64)>,
    now: u64,
    said: BTreeMap<RealmId, UniverseTick>,
    at: Option<UniverseTick>,
}

/// The authors of a chain, leaf first, with what each one's window heard.
type Chained<'a> = (Vec<RealmId>, Vec<&'a window::WindowIngest>);

impl Shelf {
    /// The look of `realm` as the windows of `chain` state it now ([`window::scene_bag`]), with the charter that was stated
    /// of it last.
    fn states(&mut self, realm: RealmId, (authors, ingests): &Chained<'_>) -> Option<Vec<u8>> {
        if let Some(stated) = ingests.iter().find_map(|held| held.charter_of(realm)) {
            self.charters.insert(realm, (stated.to_vec(), self.now));
        }
        let bag = window::scene_bag(realm, authors, ingests);
        let charter = self.charters.get(&realm);
        let charter = charter.map(|(bag, _)| bag.as_slice());
        (!bag.is_empty()).then(|| crate::look::composed_bag(&bag, charter))
    }

    /// The client was told a picture that stands by these words. The looks of the last picture are one picture old in it, and
    /// an older one is as old as it was where no new word of its realm came.
    fn passes(&mut self, told: &crate::tally::Words) {
        let is_another = self.at != Some(told.at);
        self.now += u64::from(is_another);
        self.at = Some(told.at);
        for (realm, said) in &told.said {
            let last = self.said.insert(*realm, *said);
            let is_quiet = last.is_some_and(|last| *said <= last);
            let is_older = !self.live.contains(realm);
            let look = self.looks.get_mut(realm).filter(|_| is_older).into_iter();
            look.for_each(|(_, seen)| *seen += u64::from(is_quiet & is_another));
        }
    }

    /// The picture of these `realms` is said, with the looks that the windows of `chain` state now: they are looks of the
    /// picture `now`.
    fn says(&mut self, realms: &[RealmId], chain: &Chained<'_>, now: u64) {
        self.live.clear();
        for realm in realms {
            if let Some(look) = self.states(*realm, chain) {
                self.looks.insert(*realm, (look, now));
                self.live.insert(*realm);
            }
        }
    }
}

/// A picture as [`made`] makes it.
struct Made {
    /// The realm in whose frame it stands.
    origin: RealmId,
    /// Each realm as it is told.
    told: BTreeMap<RealmId, Told>,
    /// Its drawn rows, and the anchor of its sky.
    rows: Vec<RealmSnap>,
    anchor: Option<StampedPose>,
}

impl Made {
    /// What a client was told that is not this picture.
    fn unlike(&self, told: &BTreeMap<RealmId, Told>) -> Vec<(RealmId, [Option<Shape>; 2])> {
        unlike(told, &self.told)
    }
}

/// The picture of `client` made from nothing but what the windows hold now ([`window::scene_bag`]), with the looks that
/// no window states kept for one hold. `model` is what the client was shown: where this tick turned the picture, the old
/// one was made first, and its looks went onto the shelf. The windows are those of the way up `by`. `told` holds the words that each
/// picture of this tick stands by, in the order that they were told.
fn made(
    rig: &Rig,
    (client, model): (NodeId, &Client),
    shelf: &mut Shelf,
    by: &[RealmId],
    told: &[crate::tally::Words],
) -> Made {
    let tuning = window_tuning(rig.world.resource::<GatewayConfig>());
    let hold = tuning.hold_ttl_ticks;
    let sessions = rig.world.resource::<GatewaySessions>();
    let session = &sessions.by_session[&sessions.by_client[&client]];
    let scene = &session.shadow;
    let origin = scene.origin.expect("a client that hears a picture has one");
    let rows: Vec<window::CatalogRow> = sessions
        .windows
        .all()
        .filter(|(_, held)| held.author().is_some())
        .map(|(id, held)| window::CatalogRow {
            window: id,
            scope: held.scope(),
            author: held.author().expect("a window with a name"),
            confirmed: held.ingest.confirmed(&tuning),
        })
        .collect();
    let catalog = window::Catalog::of(&rows);
    // (Where a hull that crossed has two ways up, F8-16a, rule 15, the one that is asked for.)
    let taken = |child: RealmId, way: &[window::ChainHop]| {
        let authors = scene.chain_authors.iter().copied();
        let above = authors.skip_while(|author| *author != child).skip(1);
        let is_drawn = way.iter().map(|hop| hop.author).eq(above);
        let is_asked = by.windows(2).any(|both| both == [child, way[0].author]);
        (is_asked, is_drawn, std::cmp::Reverse(way[0].window))
    };
    let chain_of = |origin: RealmId| -> Chained<'_> {
        let hops = window::derive_chain(origin, &catalog, &taken).hops;
        let heard = hops.iter().map(|hop| &sessions.windows[&hop.window].ingest);
        (hops.iter().map(|hop| hop.author).collect(), heard.collect())
    };
    let from = model.turned.as_ref().map(|(before, ..)| *before);
    let (old, new): (Vec<_>, Vec<_>) = told
        .iter()
        .partition(|told| from.is_some() & (told.origin == from));
    old.into_iter().for_each(|told| shelf.passes(told));
    if let Some((before, shown, now)) = &model.turned {
        assert_eq!(
            shelf.now, *now,
            "the old picture is the one that was told last"
        );
        shelf.says(shown, &chain_of(*before), *now);
    }
    let chain = chain_of(origin);
    // (★ CORRECTED: a picture that turns is told at the tick in which it meets the old one, and behind it at its newest tick.
    // What no window states in the first of the two is not a look of that picture. FOUND by a wide run: a ship's look ended
    // in the tick in which the player landed.)
    for told in new {
        shelf.passes(told);
        let shown: Vec<RealmId> = told.said.keys().copied().collect();
        shelf.says(&shown, &chain, shelf.now);
    }
    assert_eq!(
        shelf.now,
        model.pictures.passed(),
        "each picture is told once"
    );
    let drawn: Vec<RealmSnap> = scene
        .drawn_rows()
        .map(|row| RealmSnap {
            realm: row.realm,
            frame: row.frame,
            pose: row.pose,
        })
        .collect();
    // (The realm round the player's own one comes from the scene, as its rows do: an old picture can wait for a new one.)
    let here = (origin, scene.chain_authors.get(1).copied());
    let rows = scene.drawn_rows().map(|row| (row.realm, row.parent));
    let shown: Vec<(RealmId, Option<RealmId>)> = std::iter::once(here).chain(rows).collect();
    let realms: Vec<RealmId> = shown.iter().map(|(realm, _)| *realm).collect();
    shelf.says(&realms, &chain, shelf.now);
    let mut told = BTreeMap::new();
    for (realm, parent) in shown {
        let kept = shelf.looks.get(&realm);
        let kept = kept.filter(|(_, seen)| seen + hold >= shelf.now);
        let bag = kept.map_or_else(Vec::new, |(bag, _)| bag.clone());
        told.insert(realm, (parent, bag));
    }
    Made {
        origin,
        told,
        rows: drawn,
        anchor: scene.sky_anchor(),
    }
}

/// The ways up from the player's realm whose windows can have given the looks of `client`'s picture: the one that the picture
/// shows; and where a picture that `stands` is said again, each other one that the windows make. (A hull that crossed can have two ways up,
/// F8-16a, rule 15, and the gateway says the looks of the way that shows more now. ★ CORRECTED, FOUND by the second cast: the hull can be the
/// carrier round the player's shuttle too, and not the player's own realm alone.)
fn ways_round(rig: &Rig, client: NodeId, stands: bool) -> Vec<Vec<RealmId>> {
    let sessions = rig.world.resource::<GatewaySessions>();
    let scene = &sessions.by_session[&sessions.by_client[&client]].shadow;
    let mut ways = vec![scene.chain_authors.to_vec()];
    let own = scene.origin.filter(|_| stands).map(|origin| vec![origin]);
    let mut open: Vec<Vec<RealmId>> = own.into_iter().collect();
    while let Some(way) = open.pop() {
        let round = WindowScope::Child(way[way.len() - 1]);
        let windows = sessions.windows.all();
        let authors = windows.filter(|(_, held)| held.scope() == round);
        let authors = authors.filter_map(|(_, held)| held.author());
        let above = authors.filter(|author| !way.contains(author));
        open.extend(above.map(|author| [&way[..], &[author]].concat()));
        ways.push(way);
    }
    ways
}

/// The clients of a story as their messages make them, and how much a gate held against the world with them.
#[derive(Default)]
struct Audience {
    models: BTreeMap<NodeId, (Client, Shelf)>,
    /// The places that the world asked for.
    places: usize,
    /// How many of them were places at a tick that the newest words of the story had left behind.
    older: usize,
    /// The places that the gateway drew without a level that names the realm: a relay told it, or its last word goes on.
    relayed: usize,
    /// How often a hull stood where it is and was turned another way ([`Eye::askew_hulls`]), and how often one whose turn a
    /// computer round the player had told ([`Story::knew_its_turn`]).
    askew: usize,
    askew_known: usize,
    /// The most ticks for which a client heard nothing.
    silence: u64,
    /// The most ticks in a row in which whole levels came and named no realm that was to leave.
    owed: u64,
    /// ★ How often a picture had what stands in a ship, and how often of these the ship had gone over an edge at most a look's
    /// life before (F8-16c, rule C-6).
    aboard: usize,
    carried: usize,
    /// The realms that a picture showed with a look that no window stated then: the shelf of looks held it.
    shelved: BTreeSet<RealmId>,
}

impl Audience {
    /// Hold each client of `story` against its picture after tick `at`, in which the gateway sent `sent`.
    fn hear(&mut self, story: &Story, rig: &Rig, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        let hold = window_tuning(rig.world.resource::<GatewayConfig>()).hold_ttl_ticks;
        let mut told_by = crate::tally::take_told();
        // ★ Whom the pictures before this tick had, by the realm whose next picture goes on from them: the players of one realm share it.
        let mut had: BTreeMap<RealmId, BTreeSet<RealmId>> = BTreeMap::new();
        for (client, realm) in &story.players {
            let model = self.models.get(client).map(|(model, _)| model);
            for (model, origin) in model
                .map(|model| [(model, model.origin), (model, Some(*realm))])
                .into_iter()
                .flatten()
            {
                let ships = model.stood.keys();
                let had = origin.map(|origin| had.entry(origin).or_default());
                had.into_iter().for_each(|had| had.extend(ships.clone()));
            }
        }
        for (client, realm) in &story.players {
            let by_words = told_by.remove(client).unwrap_or_default();
            let (model, shelf) = self.models.entry(*client).or_default();
            let spoken = model.hear(said_to(sent, *client));
            let t = model.is_posed.then_some(model.tick);
            assert!(
                !(spoken & story.pauses(*client, at)),
                "[G-TOLD] tick {at}, {client:?}: a player whose session pauses is told nothing"
            );
            // ★ NO STAR SYSTEM GOES OUT (F8-15e part (h), a review's finding), whoever crosses and however late a word is,
            // and however long everybody paused (part (i)). Where a computer round the player hangs, its part of the picture
            // goes after a hold. (★ CORRECTED by F8-16a: the star systems are owed again at the first picture of a tick in
            // which that computer spoke for some ticks, and not at the tick in which it speaks.)
            let pauses = story.line() == Line::Pauses;
            let lacks = STAR_SYSTEMS.map(|system| !model.told.contains_key(&system));
            let lacks = lacks.into_iter().filter(|lacks| *lacks).count();
            let may_lack = !model.is_whole | (!pauses & story.hangs_round(*realm, model.tick));
            assert!(
                may_lack | (lacks == 0),
                "[G-TOLD] tick {at}, {client:?}: the picture lacks {lacks} star systems"
            );
            // ★ NOR DOES ANY REALM GO DARK over a pause (part (i)): on that line everything is in range, and shows itself.
            // (A ship that nobody saw before can be told some ticks before its look. ★ CORRECTED, FOUND by a wide run: so can a realm that comes
            // back later than one hold behind the picture that said that it left, as below. Over an outage a client is told late to let it go.
            // ★ AND CORRECTED AGAIN, FOUND by a wide run: a look stays for one hold of pictures behind the last one that a window stated, and not
            // for one picture more.)
            let dark = model.told.iter().filter(|(_, (_, bag))| bag.is_empty());
            let dark = dark.map(|(realm, _)| *realm);
            let now = model.pictures.passed();
            let was_lit = |last: &u64| *last + hold >= now;
            let dark: Vec<RealmId> = dark
                .filter(|realm| model.lit.get(realm).is_some_and(was_lit))
                .collect();
            assert!(
                !(model.is_whole & pauses) | dark.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the picture shows no look of {dark:?}"
            );
            model.is_whole |= lacks == 0;
            let way = made_of(rig, *client);
            // ★ A HULL THAT CROSSES IS SEEN FOR AS LONG AS NOBODY SAYS MORE OF IT (FOUND by a second review): one that goes on by its last
            // word has the look of that word too. Before, it went dark one hold behind the word. (A hull whose own computer says no
            // look goes dark, by the new words of the computer that names it.)
            let hull = model.told.get(&crosses());
            let is_dark = hull.is_some_and(|(_, bag)| bag.is_empty());
            let last = shelf.said.get(&crosses());
            let said = by_words.iter().filter_map(|told| told.said.get(&crosses()));
            let has_a_word = said.max() > last;
            assert!(
                has_a_word | !(is_dark & model.the_hull_is_lit),
                "[G-TOLD] tick {at}, {client:?}: the hull that crosses goes dark by no word"
            );
            model.the_hull_is_lit = hull.is_some() & !is_dark;
            model.silent = u64::from(!spoken) * (model.silent + 1);
            self.silence = self.silence.max(model.silent);
            if !spoken {
                continue;
            }
            // (★ CORRECTED by F8-16a: a realm that comes back later than one hold behind the picture that said that it left is a
            // new one. FOUND by a wide run: a star system's computer hung, its planets left the picture, and the player landed
            // on one of them 14 pictures later. ★ AND CORRECTED AGAIN: the picture before this one forgets it, and in a tick in
            // which the picture turns that is the old picture of the same tick. FOUND by a wider run: the player landed in the
            // very picture in which the planet was forgotten.)
            let now = model.pictures.passed();
            let before = model.turned.as_ref();
            let before = before.map_or(shelf.now, |(.., last)| *last);
            shelf.charters.retain(|realm, (_, kept)| {
                let is_known = *kept + 1 + hold >= before;
                let is_kept = model.kept.contains_key(realm);
                *kept = if is_kept { now } else { *kept };
                is_known
            });
            let ways = ways_round(rig, *client, model.levelled & !model.is_posed).into_iter();
            let mut ways: Vec<(Made, Shelf)> = ways
                .map(|by| {
                    let mut shelf = shelf.clone();
                    (
                        made(rig, (*client, model), &mut shelf, &by, &by_words),
                        shelf,
                    )
                })
                .collect();
            let is_told = |(made, _): &(Made, Shelf)| made.unlike(&model.told).is_empty();
            let told_by = ways.iter().position(is_told).unwrap_or(0);
            let (picture, now) = ways.swap_remove(told_by);
            *shelf = now;
            let unlike = picture.unlike(&model.told);
            let shelved = model.told.iter().filter(|(_, (_, bag))| !bag.is_empty());
            let shelved = shelved.map(|(realm, _)| *realm);
            self.shelved
                .extend(shelved.filter(|realm| !shelf.live.contains(realm)));
            let Made {
                origin,
                rows,
                anchor,
                ..
            } = picture;
            assert_eq!(
                model.origin,
                Some(origin),
                "[G-TOLD] tick {at}, {client:?}: the realm that the client stands in"
            );
            assert_eq!(
                unlike,
                [],
                "[G-TOLD] tick {at}, {client:?}: what the client was told and the made picture"
            );
            // ★ WHAT LEFT THE PICTURE IS LET GO ONE HOLD LATER (F8-15e part (b)). A tick that tells a whole level names no
            // realm that left, so the next one does.
            let late = model.kept_too_long(shelf.now, hold);
            assert!(
                model.levelled | late.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the client still keeps {late:?}"
            );
            model.owes = u64::from(!late.is_empty()) * (model.owes + u64::from(model.is_posed));
            self.owed = self.owed.max(model.owes);
            let Some(t) = t else {
                continue;
            };
            let mut asked = due(story, &way_up(story, rig, origin, t), origin, t);
            // (A ship that the picture before had is asked for where a window of this one tells of it: the first of the three limits below, F32.)
            asked.retain(|realm| {
                let had = model.stood.get(realm);
                let is_heard = had.is_none_or(|had| story.is_heard_of(&way, *realm, t, *had));
                is_heard & story.is_known(&way, *realm, t, model.was_told.contains(realm))
            });
            let (eye, wrong) = Eye::sees_right(story, (origin, t), &way, &asked, &model.poses);
            assert_eq!(
                wrong,
                [],
                "[G-TOLD] tick {at}, {client:?}: the world of tick {t} and the picture"
            );
            // ★ NOBODY IS THERE BY AN OLD WORD (F8-16c, rules C-6 and 17; [`Story::may_have`]): a ship that landed, docked or ended while a
            // carrier was away does not come back with the carrier. (The players of one realm share its picture. So it can have whom any of
            // their last ones had.)
            let drawn: BTreeSet<RealmId> = model.poses.iter().map(|row| row.realm).collect();
            let ships = drawn.iter().copied().filter(|realm| flies(*realm));
            let ships: BTreeSet<RealmId> = ships.collect();
            let ghosts = ships.iter().filter(|realm| {
                let was_there = had.get(&origin).is_some_and(|had| had.contains(realm));
                !story.may_have(&way, **realm, t, was_there)
            });
            let ghosts: Vec<RealmId> = ghosts.copied().collect();
            assert!(
                ghosts.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the picture of tick {t} has {ghosts:?} by an old word"
            );
            // ★ WHO IS IN THE PICTURE STAYS IN IT (F8-16a and F8-16c, rule 17; [`Story::stays`]): one computer names a ship no more, and the next
            // one's word comes over another line. (One whose last word is of the inside of a ship goes out with that ship.)
            let is_placed =
                |by: RealmId| drawn.contains(&by) | way.iter().any(|(_, author)| *author == by);
            let lacks = model.stood.iter().filter(|(realm, had)| {
                let is_out = !ships.contains(realm) & (**realm != origin);
                let stays = story.stays(&way, **realm, t, **had);
                is_out & stays.is_some_and(is_placed)
            });
            let lacks: Vec<(RealmId, Stood)> = lacks.map(|(realm, had)| (*realm, *had)).collect();
            assert!(
                lacks.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the picture of tick {t} lacks {lacks:?}, which the one before had"
            );
            // ★ NO SHIP BLINKS (F8-16c, rule C-6; ADDED when that claim had found a carrier whose hangar was empty for two ticks): one that
            // goes out of the picture while a window of it tells of the ship is not back within a hold. (Where a computer stops, a part of the
            // picture goes and comes back.)
            //
            // ★ FOUR LIMITS. The cure of the first three is one store of who is in each realm (F8-17), for the third one with the owner's word on it:
            // - THE NEW PICTURE KNOWS LESS (F32). Who changes the realm reads other windows from then on, and what stands in the old ones is not
            //   read. So a ship that flies over an edge in the same moment goes out until the next computer tells of it. **Example.** Two
            //   freighters fly out of System 7 one tick behind each other. Whoever is aboard the first one does not see the second one for one
            //   tick;
            // - AND IT KNOWS SOMETHING OLDER (F42). **Example.** A shuttle ends in the hangar of a carrier that dips into System 7. The carrier
            //   is back beside the galaxy, and in that tick a player steps out of a ship onto a planet. Until the hangar's next word comes, the
            //   shuttle is in it again for the player, by the galaxy's word from before the carrier dipped;
            // - NOBODY TELLS WHO IS IN A SHIP IN ANOTHER REALM, or out of range. What took off there, or came in from there, is out until the
            //   next computer tells of it, at most [`TOLD_BY`] ticks later;
            // - THE WAY UP IS NOT WHOLE IN THE FIRST TICKS BEHIND A LOGIN: its windows speak one after the other. (FOUND by a wide run.) **Example.** A
            //   freighter flies out of System 7 in the very moment of a login, and System 7's window speaks alone yet. The freighter is out
            //   until the galaxy's window says where it is.
            if model.way != way {
                model.made_since = t;
            }
            model.way.clone_from(&way);
            let places = story.stood(t).iter().filter(|(realm, _)| flies(**realm));
            let untold = places.filter(|(_, place)| {
                let holder = place.parent;
                let holder = holder.filter(|holder| matches!(holder, RealmId::Ship(_)));
                holder.is_some_and(|holder| !story.tells_who_is_in(&way, holder, t))
            });
            model.untold.extend(untold.map(|(realm, _)| (*realm, t)));
            let stands = ships.iter().map(|realm| {
                let told = model.told.get(realm).and_then(|(parent, _)| *parent);
                let words = story.words_for(&way, *realm, t).into_iter();
                let said = words
                    .filter(|(by, _)| Some(*by) == told)
                    .map(|(_, said)| said);
                (*realm, (told, said.max().unwrap_or(t)))
            });
            let stands: BTreeMap<RealmId, Stood> = stands.collect();
            let is_whole = !matches!(story.line(), Line::Bad | Line::Pauses);
            let now = model.pictures.passed();
            let goes = model.stood.iter();
            let goes = goes.filter(|(realm, _)| !ships.contains(realm) & (**realm != origin));
            let goes = goes.filter(|(realm, had)| story.is_heard_of(&way, **realm, t, **had));
            model
                .out
                .extend(goes.map(|(realm, _)| (*realm, ([now, t], way.clone()))));
            let back = ships
                .iter()
                .filter(|realm| !model.stood.contains_key(realm));
            let back = back.filter_map(|realm| Some((*realm, model.out.remove(realm)?)));
            let blinks = back.filter(|(realm, ([since, from], old))| {
                let untold = model.untold.get(realm);
                let is_told = untold.is_none_or(|untold| untold + TOLD_BY < *from);
                let is_older = (stands[realm].1 < *from) & (model.made_since >= *from);
                let grew = (way.len() > old.len()) & way.starts_with(old);
                let is_new = grew && !story.is_named(old, *realm, t);
                (now - since <= HOLD) & is_told & !is_older & !is_new
            });
            let blinks: Vec<(RealmId, [u64; 2])> =
                blinks.map(|(realm, (since, _))| (realm, since)).collect();
            assert!(
                !is_whole | blinks.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: in the picture of tick {t} these ships are back, and since when they were out: {blinks:?}"
            );
            // (The ship in which the player was is round the player. It is in no row of that picture.)
            let own = [(origin, (None, 0))]
                .into_iter()
                .filter(|(own, _)| flies(*own));
            model.stood = stands.into_iter().chain(own).collect();
            // ★ WHAT STANDS IN A SHIP GOES WITH THE SHIP (F8-16c, rule C-6; [`Story::is_named_in`]). Where it stands was judged above
            // ([`Eye::off`]). (Whoever is aboard has it as a child of the own realm. One that took off is judged as each other ship too:
            // [`due`].)
            let is_drawn = |realm: RealmId| drawn.contains(&realm);
            let hangars = story.hangars.iter().copied();
            for (holder, inside) in hangars.filter(|(_, inside)| *inside != origin) {
                // The nearest word says in which realm it is.
                let told = model.told.get(&inside).and_then(|(parent, _)| *parent);
                let words = story.words_for(&way, inside, t);
                let is_right = words.iter().any(|(by, _)| Some(*by) == told);
                assert!(
                    !is_drawn(inside) | words.is_empty() | is_right,
                    "[G-TOLD] tick {at}, {client:?}: the picture of tick {t} tells {inside:?} in {told:?}, and the nearest words are {words:?}"
                );
                // A picture that has the ship has it too, where the word of the ship's inside that speaks for the tick names it. (And one that
                // went into the ship a moment ago flies on until that word names it: that is judged above.)
                let is_in = story.stood(t)[&inside].parent == Some(holder);
                let is_named = story.is_named_in(&way, (holder, inside), t);
                assert!(
                    !(is_drawn(holder) & is_named) | is_drawn(inside),
                    "[G-TOLD] tick {at}, {client:?}: the picture of tick {t} has {holder:?} and lacks {inside:?}, which is named in it"
                );
                if !is_in {
                    continue;
                }
                // (Where no computer stops, each one's look comes with the word of the ship's inside that names it. The next computer can name
                // one that took off some ticks before its look; and so does the ship's own computer, where the player is aboard. ★ CORRECTED,
                // FOUND by a wide run: so one that the picture had with a look does not go dark, and one that comes can come without.)
                let is_dark = model
                    .told
                    .get(&inside)
                    .is_some_and(|(_, bag)| bag.is_empty());
                let is_whole = !matches!(story.line(), Line::Bad | Line::Pauses);
                let is_aboard = way.iter().any(|(_, author)| *author == holder);
                let is_relayed = (told == Some(holder)) & !is_aboard;
                let has_a_look = is_relayed | model.was_lit.contains(&inside);
                assert!(
                    !(is_whole & is_drawn(inside) & is_dark & has_a_look),
                    "[G-TOLD] tick {at}, {client:?}: the picture of tick {t} shows no look of {inside:?} in {holder:?}"
                );
                let has = usize::from(is_drawn(holder) & is_drawn(inside));
                let came = story.came_at(holder, t);
                self.aboard += has;
                self.carried += has * usize::from(came.is_some_and(|came| t <= came + 3 * BEAT));
            }
            // ★ THE SKY TURNS WITH THE HULL (F8-16a): the star field hangs on its anchor.
            let sky = anchor.map_or([0.0; 2], |sky| {
                let here = sky.pos.delta_m(LatticePos::ORIGIN, sky.frame.tier());
                let off_m = here.distance(eye.in_the_sky_m()) - 1.0e-12 * here.length();
                [off_m, askew(sky.orient, eye.facing())]
            });
            assert!(
                (sky[0] <= 1.0e-3) & (sky[1] <= ASKEW),
                "[G-TOLD] tick {at}, {client:?}: the sky's anchor stands {sky:?} off the world of tick {t}"
            );
            let (askew, round) = (
                eye.askew_hulls(&model.poses),
                round_it(story, rig, origin, t),
            );
            // ★ A LIMIT (F41, of the kind of F32 above): in the few ticks round a crossing of the player's own ship, or of the one round it, the words
            // that tell a turn can stand in a window that the picture does not read. **Example.** The player sits in a shuttle in the carrier, and
            // the carrier flies out of System 7. The galaxy's first word round it is of tick 12 and stands alone, and the picture is of tick 10. A
            // ship that turns by 50 degrees a second stands two degrees off, for one picture.
            let own: Vec<WindowId> = way.iter().map(|(window, _)| *window).collect();
            let up: Vec<RealmId> = way.iter().map(|(_, author)| *author).collect();
            let turns_over = story.crosses_about(&up, t, COPY_TICKS);
            let known = askew.iter();
            let known = known.filter(|hull| {
                let by = model.told.get(hull).and_then(|(parent, _)| *parent);
                let knew = |windows: &[WindowId]| story.knew_its_turn(windows, (**hull, by), t);
                knew(&own) || (!turns_over && knew(&round))
            });
            self.askew_known += known.count();
            self.askew += askew.len();
            self.places += asked.len();
            self.older += asked.len() * usize::from(t < at);
            let told_by_a_relay = model.poses.iter().filter(|row| !asked.contains(&row.realm));
            self.relayed += told_by_a_relay.count();
            assert_eq!(
                model.poses, rows,
                "[G-TOLD] tick {at}, {client:?}: the poses"
            );
            assert_eq!(
                model.anchor, anchor,
                "[G-TOLD] tick {at}, {client:?}: the sky"
            );
        }
    }
}

/// What a run of [`hold_each_client`] read.
struct Held {
    stats: GatewayStats,
    /// How often a computer said its still rows.
    rosters: u64,
    /// How often the orchestrator was out, how often a hull turned back at once, and how often a picture turned to another
    /// realm.
    outages: u64,
    quick_turns: u64,
    turns: u64,
    /// ★ How often a shuttle took off out of the carrier or docked, how many ships ended, and what stood in a ship at some time.
    docked: u64,
    ended: u64,
    insides: Vec<RealmId>,
    audience: Audience,
}

/// The most ticks for which a client of a story on `line` hears nothing: the way of the first words of a window to the
/// gateway and back, how late a computer is heard, and how long one stops. On a bad line a frame can be lost too.
const fn quiet_ticks(line: Line) -> u64 {
    match line {
        Line::Calm | Line::Script => 2,
        Line::Late => 2 + 2,
        Line::Apart => 2 + 2 + 3,
        Line::Bad => 2 + 60 + 10,
        // The pause itself, and the next beat.
        Line::Pauses => OUTAGE + 3 * BEAT,
    }
}

/// Run a story of the draw `seed` with the cast `cast` on `line` and hold each client against its picture at each tick.
fn hold_each_client(cast: Cast, seed: u64, line: Line) -> Held {
    let (mut story, mut rig) = Story::of(cast, seed, line);
    let mut audience = Audience::default();
    for at in 1..=400 {
        let sent = story.tick(&mut rig, at);
        audience.hear(&story, &rig, at, &sent);
    }
    // ★ No client is left without a word (a review's finding: the gate passed one that heard nothing).
    println!(
        "[G-TOLD] reading: on the {line:?} line a client heard nothing for {} ticks at most, and whole levels owed a word \
         of who left for {} ticks; {} times a hull was turned another way, and {} times its turn was known",
        audience.silence, audience.owed, audience.askew, audience.askew_known
    );
    assert!(audience.silence <= quiet_ticks(line));
    assert!(audience.owed <= 3);
    // ★ THE OLD PICTURE AND THE NEW ONE MEET (F8-16a; the step 1 plan's §3.124 item 10): where a player's realm changes,
    // both show one tick. (On a bad line and over a pause the player's copy in the old realm can end before the new
    // realm's computer is heard. The old picture stands then, and the gateway counts each such change.)
    let of = |count: fn(&Client) -> u64| -> u64 {
        let models = audience.models.values();
        models.map(|(model, _)| count(model)).sum()
    };
    let (turns, apart) = (of(|client| client.turns), of(|client| client.apart));
    let stats = rig.stats();
    println!(
        "[G-TOLD] reading: {turns} turns, {apart} of them with no tick that both pictures show (the gateway counts {}); {} \
         waited, {} were forced",
        stats.window_origin_swap_apart,
        stats.window_origin_swap_deferred,
        stats.window_origin_swap_forced
    );
    println!(
        "[G-TOLD] reading: the carrier flew over the edge {} times, and a shuttle took off or docked {} times; {} times a picture \
         had what stands in a ship, {} of them behind an edge",
        story.carried, story.docked, audience.aboard, audience.carried
    );
    let is_whole = !matches!(line, Line::Bad | Line::Pauses);
    // ★ A HULL TURNS ON OVER THE EDGE (F8-16a, rule 16; FOUND by M30): where no word is lost and nobody pauses, the words of
    // the computer that it left tell its turn. (★ CORRECTED: right behind a login the gateway has one word alone of a hull,
    // and no other computer ever told of it.)
    assert!(
        !is_whole | (audience.askew_known == 0),
        "[G-TOLD] {} times a hull was turned another way on the {line:?} line",
        audience.askew_known
    );
    assert_eq!(
        apart, stats.window_origin_swap_apart,
        "[G-TOLD] the turns with no tick that both pictures show: as the clients count them, and as the gateway does"
    );
    assert!(
        !is_whole | (apart <= stats.window_origin_swap_forced),
        "[G-TOLD] {apart} of {turns} turns have no tick that both pictures show"
    );
    Held {
        stats,
        rosters: story.rosters,
        outages: story.outages,
        quick_turns: story.quick_turns,
        turns,
        docked: story.docked,
        ended: story.ended,
        insides: story.hangars.iter().map(|(_, inside)| *inside).collect(),
        audience,
    }
}

/// ★ G-TOLD, WIDE (F8-16a): a hundred stories on `line`, fifty of each cast, and each draw that fails with what it says.
/// `cargo test --release -p vd-connection-plane --lib g_told_wide -- --ignored`
fn a_hundred_stories(line: Line) {
    let draws = (1..=50_u64).map(|n| n.wrapping_mul(DRAWS[0]));
    let draws = draws.flat_map(|draw| [Cast::First, Cast::Second].map(|cast| (cast, draw)));
    let fails = draws.filter_map(|(cast, draw)| {
        let told = std::panic::catch_unwind(|| hold_each_client(cast, draw, line));
        let why = told.err()?;
        let said = why.downcast_ref::<&str>().map(|said| (*said).to_owned());
        let why = why.downcast_ref::<String>().cloned().or(said);
        let why = why.unwrap_or_default();
        let why: String = why.chars().take(400).collect();
        Some(format!("{cast:?} {draw:#x}: {why}"))
    });
    let fails: Vec<String> = fails.collect();
    let count = fails.len();
    assert!(
        fails.is_empty(),
        "[G-TOLD] {line:?}: {count} of 100 stories fail\n{}",
        fails.join("\n")
    );
}

#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_told_wide_on_a_calm_line() {
    a_hundred_stories(Line::Calm);
}

#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_told_wide_on_a_late_line() {
    a_hundred_stories(Line::Late);
}

#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_told_wide_where_the_two_lanes_come_apart() {
    a_hundred_stories(Line::Apart);
}

#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_told_wide_on_a_bad_line() {
    a_hundred_stories(Line::Bad);
}

#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_told_wide_over_the_pauses() {
    a_hundred_stories(Line::Pauses);
}

/// ★ What [`Audience::carried`] and [`Held::docked`] count (F8-16c, rule C-6).
const ABOARD: &str = "times what stands in a ship, a short time behind an edge";
const DOCKED: &str = "times a shuttle that takes off or docks";

/// The draws of the stories.
const DRAWS: [u64; 3] = [
    0x9e37_79b9_7f4a_7c15,
    0x3c6e_f372_fe94_f82a,
    0xdaa6_6d2c_7ddf_743f,
];

/// ★ G-TOLD ON A LATE LINE (F8-15c's review): each computer is heard at its own delay, so a picture stands at a tick
/// that the newest words of some windows have left behind, and hulls park and fly off meanwhile. PREDICTED: PASSES; it
/// FAILS where a level of the past loses a child that its author took off the still rows since, or holds a still child
/// in its newest level alone.
#[test]
fn g_told_a_client_holds_its_picture_on_a_late_line() {
    let held = DRAWS.map(|draw| hold_each_client(Cast::First, draw, Line::Late));
    let all = |count: fn(&Audience) -> usize| -> usize {
        held.iter().map(|held| count(&held.audience)).sum()
    };
    let floors = [
        (
            "turns",
            held.iter().map(|held| held.turns as usize).sum(),
            9,
        ),
        ("places", all(|heard| heard.places), 100_000),
        ("places of an older tick", all(|heard| heard.older), 20_000),
        ("relayed places", all(|heard| heard.relayed), 20_000),
        (ABOARD, all(|heard| heard.carried), 2_000),
        (
            DOCKED,
            held.iter().map(|held| held.docked as usize).sum(),
            15,
        ),
    ];
    for (what, count, floor) in floors {
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let divergence: u64 = held.iter().map(|h| h.stats.window_fold_divergence).sum();
    assert_eq!(divergence, 0);
}

/// ★ G-TOLD WHERE THE TWO LANES COME APART (a review's finding): each computer's words come up to three ticks behind its
/// levels. So a new window says a level before it says who is in range and who stands still. PREDICTED: PASSES; it FAILS
/// where a picture is made from a window that did not say its last word.
#[test]
fn g_told_a_client_holds_its_picture_where_the_two_lanes_come_apart() {
    let held = DRAWS.map(|draw| hold_each_client(Cast::First, draw, Line::Apart));
    let all = |count: fn(&Held) -> usize| -> usize { held.iter().map(count).sum() };
    let floors = [
        ("turns", all(|held| held.turns as usize), 9),
        ("places", all(|held| held.audience.places), 60_000),
        (
            "places of an older tick",
            all(|held| held.audience.older),
            20_000,
        ),
        ("relayed places", all(|held| held.audience.relayed), 20_000),
        (ABOARD, all(|held| held.audience.carried), 2_000),
        (DOCKED, all(|held| held.docked as usize), 15),
        (
            "swaps that waited",
            all(|held| held.stats.window_origin_swap_deferred as usize),
            30,
        ),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the story holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let divergence: u64 = held.iter().map(|h| h.stats.window_fold_divergence).sum();
    assert_eq!(divergence, 0);
}

/// ★ G-TOLD OVER THE PAUSES (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123; written
/// before its run): the orchestrator is out for five ticks to a minute of them, again and again. Each session pauses, each
/// computer stops, and they go on one after the other, within two beats. No star system goes out and no realm goes dark,
/// no picture is taken before it is whole, and a hull that turns back at once changes nothing of that. PREDICTED on the
/// text before part (i): FAILS at the first outage of more than a hold.
///
/// **Example.** The orchestrator's computer starts again while two pilots fly through System 7. Both pictures stand still
/// for some seconds. Then the planets, the star and the ships go on in them, all in one tick.
#[test]
fn g_told_a_client_holds_its_picture_over_the_pauses() {
    let held = DRAWS.map(|draw| hold_each_client(Cast::First, draw, Line::Pauses));
    let all = |count: fn(&Held) -> u64| -> u64 { held.iter().map(count).sum() };
    let floors = [
        ("outages", all(|held| held.outages), 9),
        ("quick turns", all(|held| held.quick_turns), 3),
        ("turns", all(|held| held.turns), 5),
        ("places", all(|held| held.audience.places as u64), 40_000),
        (ABOARD, all(|held| held.audience.carried as u64), 1_000),
        (DOCKED, all(|held| held.docked), 5),
        (
            "pictures that waited",
            all(|held| held.stats.window_origin_swap_deferred),
            60,
        ),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the story holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let forced = all(|held| held.stats.window_origin_swap_forced);
    assert_eq!(
        forced, 0,
        "[G-TOLD] a picture was taken before it was whole"
    );
    let divergence = all(|held| held.stats.window_fold_divergence);
    assert_eq!(divergence, 0);
}

/// ★ G-TOLD ON A CALM LINE: looks, charters and verdicts change, hulls park, fly off and cross, a walker boards a hull.
/// The two players of one hull share each fold. PREDICTED: PASSES; it FAILS with a picture that is not made again at a
/// changed look or charter.
#[test]
fn g_told_a_client_holds_its_picture_on_a_calm_line() {
    let held = hold_each_client(Cast::First, DRAWS[0], Line::Calm);
    let (stats, rosters) = (held.stats, held.rosters);
    assert_eq!(stats.window_fold_divergence, 0);
    assert_eq!(
        held.audience.older, 0,
        "[G-TOLD] on a calm line a picture stands at the newest tick"
    );
    // The story is no empty one: each count is of a thing that the gate reads. (★ RESTATED by F8-16a, rule 15: on a calm
    // line no look has to be carried over a hull's crossing any more, because the old way up stays open until the new one
    // shows the hull. The bad line's floor keeps the shelf of looks in the gate. ★ AND AGAIN by F8-16c, rule C-6: what stands in
    // a ship that flew into another realm goes along by the last words of the ship's inside, for as long as a look lives, and
    // the look was said some ticks before the last of these words.)
    let shelved = held.audience.shelved.iter().copied();
    let others: Vec<RealmId> = shelved
        .filter(|realm| !held.insides.contains(realm))
        .collect();
    assert_eq!(others, [], "[G-TOLD] these looks had to be carried");
    let floors = [
        ("levels", stats.scene_levels_sent, 20),
        ("deltas", stats.scene_deltas_sent, 200),
        ("shared folds", stats.window_fold_hits, 300),
        ("relayed rows", stats.window_relay_rows_composed, 5_000),
        ("hulls that crossed", stats.exterior_moves_new_parent, 3),
        (ABOARD, held.audience.carried as u64, 800),
        (DOCKED, held.docked, 5),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the story holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    // A keep-alive states the still rows that the gateway holds, so a computer says them again only where they changed.
    let bound = stats.window_open_sent + 400;
    assert!(
        rosters <= bound,
        "[G-TOLD] the still rows were said {rosters} times, {bound} at most"
    );
}

/// ★ G-TOLD WITH THE SECOND CAST (F8-16c, rule C-6; ruling PH83; the step 1 plan's §3.126; written before its run; FOUND by an outside
/// reader: the first cast never showed what this one does), on each line: players aboard a carrier, in its hangar and in the galaxy; the
/// carrier flies into either star system; shuttles dock right before that and right behind it; ships end, and others are built. PREDICTED:
/// PASSES; on the text before the reader's four faults were cured it FAILS.
///
/// **Example.** A carrier flies from the galaxy into System 8 with a player in the shuttle that is parked in its hangar. That player sees the
/// other shuttle float by, and System 8's planets come up. In System 7 a ship that had landed in the carrier before is gone: it ended there.
#[test]
fn g_told_a_client_of_the_second_cast_holds_its_picture_on_each_line() {
    let lines = [Line::Calm, Line::Late, Line::Apart, Line::Bad, Line::Pauses];
    let held: Vec<Held> = std::thread::scope(|scope| {
        let runs =
            lines.map(|line| scope.spawn(move || hold_each_client(Cast::Second, DRAWS[0], line)));
        let ended = runs.into_iter().map(std::thread::ScopedJoinHandle::join);
        ended.map(|held| held.expect("each story holds")).collect()
    });
    let all = |count: fn(&Held) -> u64| -> u64 { held.iter().map(count).sum() };
    let floors = [
        ("places", all(|held| held.audience.places as u64), 100_000),
        ("ships that ended", all(|held| held.ended), 20),
        (ABOARD, all(|held| held.audience.carried as u64), 3_000),
        (DOCKED, all(|held| held.docked), 15),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the second cast holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the second cast holds {count} {what}, {floor} at least"
        );
    }
    assert_eq!(all(|held| held.stats.window_fold_divergence), 0);
}

/// ★ G-TOLD, A NEWCOMER WHERE THE STAR SYSTEM WENT OUT (F8-15c's review): the star system's computer dies. The walker on the
/// third planet sees the star system go on by its last word for two holds, and then the planet alone. Another computer takes
/// the star system over and says nothing for ten ticks. In that time a second player logs in on that planet. Both read one
/// fold, and each one is told its own picture. When the next computer speaks, both see the whole of it. PREDICTED: PASSES.
/// (★ RESTATED by F8-16a, rules 15 to 17: the walker's client had the star system's last picture beside the fold, and a
/// picture holds nothing beside its fold any more. Before that, by rule 16, the star system's computer was late alone.)
#[test]
fn g_told_a_newcomer_beside_a_held_part_is_told_its_own_picture() {
    let (mut story, mut rig) = Story::new(DRAWS[0], Line::Script);
    let mut audience = Audience::default();
    let (walker, newcomer) = (NodeId(100_003), NodeId(100_050));
    // How many computers' parts each one's picture holds in these ticks: the fewest, and the most.
    let mut run = |story: &mut Story, rig: &mut Rig, ticks: std::ops::RangeInclusive<u64>| {
        let mut parts: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for at in ticks {
            let sent = story.tick(rig, at);
            audience.hear(story, rig, at, &sent);
            let sessions = rig.world.resource::<GatewaySessions>();
            for (parts, client) in parts.iter_mut().zip([walker, newcomer]) {
                let session = sessions.by_client.get(&client);
                let session = session.map(|sid| &sessions.by_session[sid]);
                let fold = session.and_then(|session| session.shadow.fold.as_ref());
                parts.extend(fold.map(|fold| fold.fresh_levels));
            }
        }
        parts.map(|parts| parts.iter().copied().min().zip(parts.into_iter().max()))
    };
    // (A player in the star system itself would name its computer to the gateway.)
    story.keeps(&mut rig, &[walker]);
    run(&mut story, &mut rig, 1..=9);
    assert_eq!(run(&mut story, &mut rig, 10..=29), [Some((4, 4)), None]);
    story.stops(NEAR, 70);
    assert_eq!(run(&mut story, &mut rig, 30..=51), [Some((4, 4)), None]);
    // The star system's part leaves, and with it the ones above it.
    assert_eq!(run(&mut story, &mut rig, 53..=59), [Some((1, 1)), None]);
    story.is_taken_over(&mut rig, NEAR, NodeId(1_902));
    assert_eq!(run(&mut story, &mut rig, 60..=62), [Some((1, 1)), None]);
    story.logs_in(&mut rig, 63, newcomer, THIRD);
    assert_eq!(run(&mut story, &mut rig, 63..=69), [Some((1, 1)); 2]);
    // The next computer speaks, and both see the whole of it.
    run(&mut story, &mut rig, 70..=74);
    assert_eq!(run(&mut story, &mut rig, 75..=120), [Some((4, 4)); 2]);
}

/// ★ G-TOLD ON A BAD LINE: frames are lost, late and cut in two, computers stop, so a part of a picture goes on by its last
/// word while the rest moves on, and then it leaves. PREDICTED: PASSES.
#[test]
fn g_told_a_client_holds_its_picture_on_a_bad_line() {
    let held = DRAWS.map(|draw| hold_each_client(Cast::First, draw, Line::Bad));
    let carried: usize = held.iter().map(|held| held.audience.carried).sum();
    assert!(
        carried >= 1_000,
        "[G-TOLD] the story holds {carried} {ABOARD}"
    );
    let docked: u64 = held.iter().map(|held| held.docked).sum();
    assert!(docked >= 10, "[G-TOLD] the story holds {docked} {DOCKED}");
    let held = held.map(|held| held.stats);
    let all = |count: fn(&GatewayStats) -> u64| -> u64 { held.iter().map(count).sum() };
    assert_eq!(all(|stats| stats.window_fold_divergence), 0);
    let floors = [
        (
            "missing parts",
            all(|stats| stats.window_compose_hold_ticks),
            5,
        ),
        ("dead hops", all(|stats| stats.window_hop_dead), 3),
        (
            "carried looks",
            all(|stats| stats.window_looks_carried),
            600,
        ),
        ("pruned looks", all(|stats| stats.window_looks_pruned), 60),
        ("frames in parts", all(|stats| stats.window_parts_held), 300),
    ];
    for (what, count, floor) in floors {
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
}
