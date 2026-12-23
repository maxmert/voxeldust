//! ★ WHAT A CLIENT WAS TOLD OF ITS PICTURE (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3
//! (c)).
//!
//! A picture has two parts. The POSES change at each tick and ride the per-tick datagram ([`crate::window::Composed`]).
//! The LOOKS change seldom and ride the reliable lane. This module keeps the looks that a client was told, with what
//! they were made from, so a picture whose looks did not change is not made a second time.
//!
//! Before, each tick made the looks of each session's whole picture and compared them with the last ones. MEASURED
//! (release): 1 000 players and 20 planets, 18 to 47 ms of each tick of 50 ms.
//!
//! **Example.** A pilot flies between the planets of System 7. At each tick each planet moves in the pilot's picture,
//! and no look changes: the gateway compares some numbers and says no look. Then the home planet states the digest of
//! its solved ground: the number of that window's looks moves, and the picture tells the client that one planet again.
//!
//! What the client was told is also what the gateway serves the ground and the weather by ([`SentScene::grounds`],
//! [`SentScene::aired`]): a planet's tiles go to a client that knows the planet's ground.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vd_core::ids::UniverseTick;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::SceneRow;
use vd_wire::session_flow::WindowId;

use crate::look::{Look, LookTable};
use crate::window::{LookSources, ShadowScene, WindowIngest, look_sources, scene_bag};

/// One session's picture at one pass: the realm that it stands in, its chain and what the chain's windows hold, and the
/// composed poses.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub origin: RealmId,
    /// The authors of the chain, leaf first.
    pub authors: &'a [RealmId],
    /// The windows of the chain, one for each author.
    pub windows: &'a [WindowId],
    pub ingests: &'a [&'a WindowIngest],
    pub shadow: &'a ShadowScene,
}

impl Picture<'_> {
    /// Each window of the chain with the number of its last change of looks.
    fn revisions(&self) -> impl Iterator<Item = (WindowId, u64)> + '_ {
        let revs = self.ingests.iter().map(|i| i.looks_rev());
        self.windows.iter().copied().zip(revs)
    }

    /// Each realm of the picture once: the one that the session stands in, then each drawn one.
    fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        let drawn = self.shadow.drawn_rows().map(|r| r.realm);
        std::iter::once(self.origin).chain(drawn)
    }
}

/// What the looks of a picture were made from. The same sources make the same looks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sources {
    windows: Vec<(WindowId, u64)>,
    realms: Vec<RealmId>,
}

/// One realm as the client was told it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Told {
    /// The bags that `look` was made from; none where no window states the realm's look now.
    from: Option<LookSources>,
    /// What the client draws; none for a realm that is tracked and not drawn.
    look: Option<Arc<Look>>,
}

/// One realm of the picture whose solved ground the client knows: what the gateway serves the ground by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ground {
    pub realm: RealmId,
    /// The digest of the solved ground, as the look names it.
    pub digest: [u64; 2],
    /// The look that names it, with the terrain's body ([`Look::body`]).
    pub look: Arc<Look>,
}

/// What a pass has to tell the client about the looks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneChange {
    /// The realms that joined the picture or look another way.
    pub told: BTreeSet<RealmId>,
    /// The realms that left it.
    pub gone: Vec<RealmId>,
    /// How many realms kept their last look from the shelf ([`LookShelf`]).
    pub carried: u64,
}

impl SceneChange {
    /// Whether the client knows it all already.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.told.is_empty() & self.gone.is_empty()
    }
}

/// One session's looks, as its client was told them last.
#[derive(Clone, Debug, Default)]
pub struct SentScene {
    sources: Option<Sources>,
    told: BTreeMap<RealmId, Told>,
    shelf: LookShelf,
    /// Whether the last making took a look from the shelf: such a look goes dark by time alone, so the next pass makes
    /// the picture again.
    carries: bool,
    /// The realms whose solved ground the client knows, in the picture's order.
    grounds: Vec<Ground>,
    /// The realms whose air the client knows.
    aired: Vec<RealmId>,
}

impl SentScene {
    /// Bring the looks to the tick `t` and say what the client has to be told. A picture made from the same sources
    /// says nothing, and nothing is made. `ttl` is how long a look that no window states is kept ([`LookShelf`]).
    pub fn follow(
        &mut self,
        picture: &Picture<'_>,
        t: UniverseTick,
        ttl: u64,
        looks: &mut LookTable,
    ) -> SceneChange {
        if !self.carries & self.stands(picture) {
            self.shelf.stands(t);
            debug_assert!(self.is_as_made(picture), "a kept picture is the made one");
            return SceneChange::default();
        }
        crate::tally::made("the looks of a picture");
        let sources = Sources {
            windows: picture.revisions().collect(),
            realms: picture.realms().collect(),
        };
        let from: Vec<Option<LookSources>> = sources
            .realms
            .iter()
            .map(|realm| look_sources(*realm, picture.authors, picture.ingests))
            .collect();
        let mut rows: Vec<(RealmId, Option<Arc<Look>>)> = sources
            .realms
            .iter()
            .zip(&from)
            .map(|(realm, from)| (*realm, self.look_from(*realm, from.as_ref(), looks)))
            .collect();
        let carried = self.shelf.carry(&mut rows, t, ttl);
        let before = std::mem::take(&mut self.told);
        self.told = rows
            .into_iter()
            .zip(from)
            .map(|((realm, look), from)| (realm, Told { from, look }))
            .collect();
        let known = |realm: &RealmId, now: &Told| {
            let then = before.get(realm);
            then.is_some_and(|then| then.look == now.look)
        };
        let change = SceneChange {
            told: self
                .told
                .iter()
                .filter(|(realm, now)| !known(realm, now))
                .map(|(realm, _)| *realm)
                .collect(),
            gone: before
                .keys()
                .filter(|realm| !self.told.contains_key(realm))
                .copied()
                .collect(),
            carried,
        };
        self.carries = carried > 0;
        self.read_the_looks(&sources.realms);
        self.sources = Some(sources);
        change
    }

    /// Whether the looks that the client knows were made from what the windows hold now, for the same realms.
    fn stands(&self, picture: &Picture<'_>) -> bool {
        self.sources.as_ref().is_some_and(|made| {
            made.windows.iter().copied().eq(picture.revisions())
                && made.realms.iter().copied().eq(picture.realms())
        })
    }

    /// The look that `from` makes: the one that the client was told last where it was made from the same two bags.
    fn look_from(
        &self,
        realm: RealmId,
        from: Option<&LookSources>,
        looks: &mut LookTable,
    ) -> Option<Arc<Look>> {
        let from = from?;
        let kept = self
            .told
            .get(&realm)
            .filter(|t| t.from.as_ref() == Some(from));
        kept.map_or_else(
            || Some(looks.compose(realm, &from.own, from.charter.as_deref())),
            |told| told.look.clone(),
        )
    }

    /// Read off the looks what the gateway serves by them.
    fn read_the_looks(&mut self, realms: &[RealmId]) {
        let shown = realms.iter().filter_map(|realm| {
            let look = self.told.get(realm)?.look.as_ref()?;
            Some((*realm, look))
        });
        let (mut grounds, mut aired) = (Vec::new(), Vec::new());
        for (realm, look) in shown {
            if let Some(digest) = look.ground() {
                let look = Arc::clone(look);
                grounds.push(Ground {
                    realm,
                    digest,
                    look,
                });
            }
            if look.has_air() {
                aired.push(realm);
            }
        }
        (self.grounds, self.aired) = (grounds, aired);
    }

    /// ★ THE SPECIFICATION, for the debug builds: the looks made again from the windows are the ones that stand here.
    /// Read only where no look came from the shelf.
    fn is_as_made(&self, picture: &Picture<'_>) -> bool {
        let made: BTreeMap<RealmId, Vec<u8>> = picture
            .realms()
            .map(|realm| (realm, scene_bag(realm, picture.authors, picture.ingests)))
            .collect();
        let held = self.told.keys().map(|realm| (*realm, self.bag_of(*realm)));
        made == held.collect()
    }

    /// The bytes that the client draws `realm` from; empty for a realm that no look describes.
    fn bag_of(&self, realm: RealmId) -> Vec<u8> {
        let look = self.told.get(&realm).and_then(|told| told.look.as_ref());
        look.map_or_else(Vec::new, |look| look.bag().to_vec())
    }

    /// THE COMPOSED LEVEL'S ROWS (§2.4/§2.6.5 step 8, LIVE since Slice C1): the ORIGIN's own row
    /// first — pose ZERO in its own frame at `t`, its self-look attached (the observer stands inside
    /// it and sees its shell around them; "it draws from its look at the origin marker") — then every
    /// fresh and held composed row, each with its hierarchy parent and its bag. The origin never
    /// rides the per-tick DATAGRAM (a `RealmSnap` whose head equals its tail is banned); it rides the
    /// LEVEL alone, where a [`SceneRow`] states exactly one frame.
    ///
    /// With `only`, the rows of those realms alone: what a delta tells.
    #[must_use]
    pub fn rows(
        &self,
        picture: &Picture<'_>,
        origin_frame: FrameRef,
        t: UniverseTick,
        only: Option<&BTreeSet<RealmId>>,
    ) -> Vec<SceneRow> {
        let here = StampedPose::at_rest(origin_frame, vd_core::glam::DVec3::ZERO, t);
        let origin = (picture.origin, picture.authors.get(1).copied(), here);
        // C1 (G-PARENT-TRUE): the parent rides the composed row explicitly, filled by the fold
        // that knows it — the chain-index derivation (`scene_parent`) is DELETED; it shipped
        // the GRANDparent on every relayed interior row.
        let drawn = picture.shadow.drawn_rows();
        std::iter::once(origin)
            .chain(drawn.map(|row| (row.realm, row.parent, row.pose)))
            .filter(|(realm, ..)| only.is_none_or(|told| told.contains(realm)))
            .map(|(realm, parent, pose)| SceneRow {
                realm,
                parent,
                pose,
                bag: self.bag_of(realm),
            })
            .collect()
    }

    /// The realms whose solved ground the client knows, in the picture's order: the realm that the session stands in
    /// first.
    #[must_use]
    pub fn grounds(&self) -> &[Ground] {
        &self.grounds
    }

    /// A scene that knows these grounds and nothing else, for a test that serves the ground with no window.
    #[cfg(test)]
    pub(crate) fn naming(grounds: Vec<Ground>) -> SentScene {
        SentScene {
            grounds,
            ..SentScene::default()
        }
    }

    /// The realms whose air the client knows.
    #[must_use]
    pub fn aired(&self) -> &[RealmId] {
        &self.aired
    }
}

/// THE LOOK SHELF (2026-09-04, the seventeenth flight — the star blinked at every hand-over).
///
/// A look is a statement about a realm with an instant; it is NOT a property of the window that
/// carried it. Yet the ingests are per window, and a hand-over closes the departed hop's window
/// and opens the new hop's — so at the splice every look the old window held is gone and the
/// new windows hold none until the shards re-serve their bodies. The picture then finds NO look
/// for a row that is still drawn (the held strata keep it), the delta ships the empty bag, and
/// the client stops drawing the star for the ticks the churn lasts: a blink, measured as one
/// sample at 21:17:38 (boxes 12 → 1 → 12).
///
/// The shelf keeps, per session, the last look emitted for each realm together with the level
/// tick it was live at. A drawn row whose chain windows state no look reads its shelved look
/// while the shelf entry is younger than the hold TTL — the SAME 2-beats-+-1 window the held
/// strata live on, because it is the same phenomenon: the picture survives the churn exactly as
/// long as the poses do. A row that left the drawn set is not filled (it is not in `rows`), and
/// a shelved look older than the TTL is pruned, so a realm that truly stopped stating its look
/// goes dark on the shard's own clock, one hold later, never sooner.
///
/// ★ A LOOK THAT STANDS IS LIVE (F8-15c): a pass that finds the picture unchanged reads no look, and only moves the
/// shelf's clock, up to which the looks of the last making were live ([`LookShelf::stands`]).
///
/// ★ THE SHELF'S CLOCK NEVER GOES BACK (F8-15c's review). A picture can: a player steps into a realm whose computer
/// stopped some ticks ago, and the new picture stands at that realm's newest tick. A look that aged out before stays
/// out. **Example.** The home planet left a picture at tick 101, and the picture went on to tick 200. The player then
/// boards a hull whose newest tick is 105: the look of tick 100 is 100 ticks old there, not 5.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookShelf {
    held: BTreeMap<RealmId, Shelved>,
    /// The newest tick of any pass.
    passed: UniverseTick,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Shelved {
    look: Arc<Look>,
    /// The tick that a window stated the look at, or that it was known to stand at.
    seen: UniverseTick,
    /// Whether the last `carry` read it from a window.
    live: bool,
}

impl LookShelf {
    /// The looks of the last [`LookShelf::carry`] are live at `t` too.
    pub fn stands(&mut self, t: UniverseTick) {
        self.passed = self.passed.max(t);
    }

    /// Refresh the shelf from every row that carries a live look at `t`, fill each other row from a shelved look no
    /// older than `ttl` ticks, and prune the rest. Returns how many rows were filled from the shelf.
    pub fn carry(
        &mut self,
        rows: &mut [(RealmId, Option<Arc<Look>>)],
        t: UniverseTick,
        ttl: u64,
    ) -> u64 {
        for shelved in self.held.values_mut().filter(|s| s.live) {
            (shelved.seen, shelved.live) = (self.passed, false);
        }
        self.passed = self.passed.max(t);
        let cutoff = self.passed.0.saturating_sub(ttl);
        self.held.retain(|_, shelved| shelved.seen.0 >= cutoff);
        let mut carried = 0u64;
        for (realm, look) in rows.iter_mut() {
            match look {
                Some(look) => {
                    let shelved = Shelved {
                        look: Arc::clone(look),
                        seen: self.passed,
                        live: true,
                    };
                    self.held.insert(*realm, shelved);
                }
                None => {
                    *look = self.held.get(realm).map(|s| Arc::clone(&s.look));
                    carried += u64::from(look.is_some());
                }
            }
        }
        carried
    }

    /// How many looks the shelf holds (the admin's gauge material).
    #[must_use]
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether the shelf is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: UniverseTick = UniverseTick(100);

    #[test]
    fn the_look_shelf_carries_a_look_through_a_window_churn_for_one_hold() {
        let star = RealmId::Star(7);
        let planet = RealmId::Planet(7);
        let mut table = LookTable::default();
        let mut look = |realm: RealmId, bag: u8| Some(table.share(realm, &[bag]));
        let (star_1, planet_2, planet_3) = (look(star, 1), look(planet, 2), look(planet, 3));
        let mut shelf = LookShelf::default();
        assert!(shelf.is_empty());
        // Live looks at T: nothing to carry, both shelved.
        let mut rows = vec![(star, star_1.clone()), (planet, planet_2)];
        assert_eq!(shelf.carry(&mut rows, T, 21), 0);
        assert_eq!(shelf.len(), 2);
        // The churn at T+5: the star's windows state no look — the shelf fills it; the planet
        // still speaks (a NEW look), which refreshes its shelf entry.
        let t5 = UniverseTick(T.0 + 5);
        let mut rows = vec![(star, None), (planet, planet_3.clone())];
        assert_eq!(shelf.carry(&mut rows, t5, 21), 1);
        assert_eq!(
            rows[0].1, star_1,
            "the star keeps its last look through the churn"
        );
        assert_eq!(rows[1].1, planet_3);
        // A row that left the drawn set is not in `rows`: never filled, only aged.
        let mut rows = vec![(planet, None)];
        assert_eq!(shelf.carry(&mut rows, t5, 21), 1);
        assert_eq!(rows[0].1, planet_3);
        // At T+21 the star's look (seen at T) is exactly at the cutoff: still carried…
        let t21 = UniverseTick(T.0 + 21);
        let mut rows = vec![(star, None)];
        assert_eq!(shelf.carry(&mut rows, t21, 21), 1);
        // …at T+22 it is pruned: the star goes dark on the shard's own clock, one hold later.
        let t22 = UniverseTick(T.0 + 22);
        let mut rows = vec![(star, None)];
        assert_eq!(shelf.carry(&mut rows, t22, 21), 0);
        assert_eq!(rows[0].1, None);
        assert_eq!(
            shelf.len(),
            1,
            "the planet's look (seen at T+5) survives, the star's is gone"
        );
        // A shelf near tick zero never underflows the cutoff.
        let mut shelf0 = LookShelf::default();
        let mut rows = vec![(star, star_1)];
        assert_eq!(shelf0.carry(&mut rows, UniverseTick(1), 21), 0);
        assert_eq!(shelf0.len(), 1);
    }

    /// ★ A LOOK THAT STANDS IS LIVE (F8-15c): after 100 passes that found the picture unchanged, a look whose window
    /// goes is carried for exactly one hold from the last of them, and a look that was carried already is no younger
    /// for them.
    #[test]
    fn a_look_that_stood_is_carried_for_one_hold_from_its_last_pass() {
        let (star, planet) = (RealmId::Star(7), RealmId::Planet(7));
        let mut table = LookTable::default();
        let look = Some(table.share(star, &[1]));
        let old = Some(table.share(planet, &[2]));
        let mut shelf = LookShelf::default();
        shelf.carry(&mut [(star, look.clone()), (planet, old.clone())], T, 21);
        let mut carried = [(star, look.clone()), (planet, None)];
        let t1 = UniverseTick(T.0 + 1);
        assert_eq!(shelf.carry(&mut carried, t1, 21), 1);
        assert_eq!(carried[1].1, old);
        for quiet in 2..=100 {
            shelf.stands(UniverseTick(T.0 + quiet));
        }
        let at = |ticks: u64| UniverseTick(T.0 + 100 + ticks);
        let mut rows = [(star, None), (planet, None)];
        assert_eq!(shelf.carry(&mut rows, at(21), 21), 1);
        assert_eq!(rows, [(star, look), (planet, None)]);
        let mut rows = [(star, None)];
        assert_eq!(shelf.carry(&mut rows, at(22), 21), 0);
        assert_eq!(rows, [(star, None)]);
    }

    /// ★ THE SHELF'S CLOCK NEVER GOES BACK (F8-15c's review, point 4). PREDICTED: PASSES; it FAILS where a look's age
    /// is counted from the tick of the picture that asks for it.
    #[test]
    fn a_look_that_aged_out_stays_out_of_a_picture_of_an_older_tick() {
        let (star, planet) = (RealmId::Star(7), RealmId::Planet(7));
        let mut table = LookTable::default();
        let (look, old) = (
            Some(table.share(star, &[1])),
            Some(table.share(planet, &[2])),
        );
        let shelf_at = |stands_to: u64| {
            let mut shelf = LookShelf::default();
            shelf.carry(&mut [(star, look.clone()), (planet, old.clone())], T, 21);
            // The planet leaves the picture, which then stands.
            shelf.carry(&mut [(star, look.clone())], UniverseTick(T.0 + 1), 21);
            shelf.stands(UniverseTick(stands_to));
            shelf
        };
        for (stands_to, carried) in [(110, 1), (121, 1), (122, 0), (200, 0)] {
            for asks_at in [0, 105, stands_to] {
                let mut rows = [(planet, None)];
                let mut shelf = shelf_at(stands_to);
                assert_eq!(shelf.carry(&mut rows, UniverseTick(asks_at), 21), carried);
                // The star was live up to the last pass, whatever tick the next one asks at.
                let mut rows = [(star, None)];
                assert_eq!(shelf.carry(&mut rows, UniverseTick(stands_to + 21), 21), 1);
                assert_eq!(shelf.carry(&mut rows, UniverseTick(stands_to + 22), 21), 0);
            }
        }
    }
}
