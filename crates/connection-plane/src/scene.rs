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
//!
//! ★ WHAT LEAVES IS SAID (the physics track's F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (b)). A picture that
//! goes on says each realm that leaves it in the tick that it leaves. A whole level names the realms that are there and
//! no other, and it can stand on a part of the chain, while the next realm up is still asked for: a word that a star
//! left would make it blink. So a realm that a level left out is owed, and it is said to leave when it stayed out for
//! one hold of pictures. **Example.** A pilot flies out of System 7 into the galaxy. The level that turns the picture
//! lacks the fourth planet, which is too far to be seen from there. One second later the client hears that the planet
//! left, and lets go of its ground; before, that ground stayed in the client's memory for the rest of the session.
//!
//! ★ THE REALM THAT ONE STANDS IN IS A PART OF WHAT IS TOLD (F8-15e part (c)): a hull that a carrier lets out of its
//! bay looks as before and stands in another realm, and the client places it by that realm.
//!
//! ★ A CHARTER STANDS UNTIL THE NEXT ONE (F8-15e part (g)). A look is what a realm shows now, so it goes dark one hold
//! after its last word. A charter is what a body IS, and its parent alone says it: silence takes nothing of it away.
//! **Example.** A pilot lands on the third planet. The picture's windows are new ones, and for some ticks none of them
//! says what the star system says of the planet. The planet keeps its weight and its air, and its sky stays blue.
//!
//! ★ AND IT STAYS KNOWN FOR ONE HOLD BEHIND THE REALM'S LEAVING (F8-16a, ruling PH83; the step 1 plan's §3.124; FOUND by a
//! wide run of the stories). A realm can leave the old picture and begin the new one in one tick. **Example.** A pilot flies
//! into the planet's realm, and since half a second the star system's computer hangs. The old picture lets go of the star
//! system with all that is in it, and the new one begins with the planet. Its new window never heard the charter. Before, the
//! pilot stood over a planet with no ground and no air until the star system's computer was back.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vd_core::ids::UniverseTick;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::SceneRow;
use vd_wire::framing::{LIST_WORD_BYTES, NAMES_A_WORD, REALM_ROW_BYTES};
use vd_wire::session_flow::WindowId;

use crate::look::{Look, LookTable, composed_bag};
use crate::window::{
    PictureClock, ShadowScene, Statement, View, newest_word, scene_bag, stated_charter, stated_look,
};

/// `rows` in their order, in parts that one word holds each.
#[must_use]
pub fn in_parts(rows: Vec<SceneRow>) -> Vec<Vec<SceneRow>> {
    let mut parts: Vec<Vec<SceneRow>> = Vec::new();
    let mut room = 0;
    for row in rows {
        let bytes = REALM_ROW_BYTES + row.bag.len();
        if bytes > room {
            parts.push(Vec::new());
            room = LIST_WORD_BYTES;
        }
        room = room.saturating_sub(bytes);
        parts.last_mut().expect("a part has room").push(row);
    }
    parts
}

/// What changed in a picture, in the words that say it: with each one the rows that came or look another way, and the
/// realms that left.
#[must_use]
pub fn change_in_parts(
    added: Vec<SceneRow>,
    removed: &[RealmId],
) -> Vec<(Vec<SceneRow>, Vec<RealmId>)> {
    let mut parts = in_parts(added).into_iter();
    let mut names = removed.chunks(NAMES_A_WORD);
    let words = std::iter::from_fn(|| {
        let (rows, gone) = (parts.next(), names.next());
        let says = rows.is_some() | gone.is_some();
        says.then(|| (rows.unwrap_or_default(), gone.unwrap_or_default().to_vec()))
    });
    words.collect()
}

/// One session's picture at one pass: the realm that it stands in, its chain and what the chain's windows hold, and the
/// composed poses.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub origin: RealmId,
    /// The authors of the chain, leaf first.
    pub authors: &'a [RealmId],
    /// The windows of the chain, one for each author, and the author's realm as the looker of each one reads it.
    pub windows: &'a [WindowId],
    pub views: &'a [View<'a>],
    pub shadow: &'a ShadowScene,
}

impl Picture<'_> {
    /// Each window of the chain with the numbers of its last change of looks ([`View::looks_rev`]).
    fn revisions(&self) -> impl Iterator<Item = (WindowId, (u64, u64))> + '_ {
        let revs = self.views.iter().map(|view| view.looks_rev());
        self.windows.iter().copied().zip(revs)
    }

    /// Each realm of the picture once, with the realm that it stands in: the one that the session stands in, then each
    /// drawn one.
    fn realms(&self) -> impl Iterator<Item = (RealmId, Option<RealmId>)> + '_ {
        let drawn = self.shadow.drawn_rows().map(|r| (r.realm, r.parent));
        std::iter::once((self.origin, self.round())).chain(drawn)
    }

    /// ★ The tick of the word that each realm of [`Picture::realms`] stands by, in the same order: for the one that the
    /// session stands in, its own computer's.
    fn said(&self, t: UniverseTick) -> impl Iterator<Item = UniverseTick> + '_ {
        let own = self
            .shadow
            .fold
            .iter()
            .flat_map(|fold| fold.chain_said.first());
        let own = own.copied().next().unwrap_or(t);
        std::iter::once(own).chain(self.shadow.drawn_rows().map(|row| row.said))
    }

    /// The realm round the one that the session stands in, as the poses beside it have it: while an old picture waits for
    /// a new one (F8-15e part (i)), the chain of the windows can be another one already.
    fn round(&self) -> Option<RealmId> {
        self.shadow.chain_authors.get(1).copied()
    }
}

/// What the looks of a picture were made from. The same sources make the same looks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sources {
    windows: Vec<(WindowId, (u64, u64))>,
    /// Each realm of the picture with the one that it stands in.
    realms: Vec<(RealmId, Option<RealmId>)>,
}

/// ★ THE NEWEST THAT ANY WINDOW SAID OF A REALM WHILE IT STOOD IN THE PICTURE: what it says of itself, and what its parent says of it. An older word
/// changes nothing (F8-17b, ruling PH83; the step 1 plan's §3.128, F49): when the player changes the realm, other windows speak, and their words can be
/// some ticks behind those of the windows that closed.
///
/// **Example.** The home planet's first solve ends, so the planet states its ground. In that moment a pilot steps out of a ship, and the words about the
/// planet come on another line now, three ticks behind. Before, the ground went away for these three ticks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Known {
    own: Option<Statement>,
    charter: Option<Statement>,
}

impl Known {
    /// What is known of `realm` in `picture`, where the client was `told` this of it before.
    fn of(realm: RealmId, picture: &Picture<'_>, told: Option<&Known>) -> Known {
        let own = stated_look(realm, picture.authors, picture.views);
        let charter = stated_charter(realm, picture.views);
        let own = own
            .into_iter()
            .chain(told.and_then(|told| told.own.as_ref()));
        let charter = charter.into_iter();
        let charter = charter.chain(told.and_then(|told| told.charter.as_ref()));
        Known {
            own: newest_word(own).cloned(),
            charter: newest_word(charter).cloned(),
        }
    }

    /// The two bags that the look is made from.
    fn bags(&self) -> Option<Bags> {
        let charter = self.charter.as_ref();
        self.own.as_ref().map(|(_, own)| Bags {
            own: Arc::clone(own),
            charter: charter.map(|(_, charter)| Arc::clone(charter)),
        })
    }
}

/// The two bags that a realm's look is made from: its own look, and the charter that its parent stated about it. (Not when they were said: the same
/// words come again at each beat, and the same bags make the same look.)
#[derive(Clone, Debug, PartialEq, Eq)]
struct Bags {
    own: Arc<Look>,
    charter: Option<Arc<Look>>,
}

/// One realm as the client was told it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Told {
    /// The realm that it stands in.
    parent: Option<RealmId>,
    /// The bags that `look` was made from; none where no window states the realm's look now.
    from: Option<Bags>,
    known: Known,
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
    /// The realms that joined the picture, look another way or stand in another realm.
    pub told: BTreeSet<RealmId>,
    /// The realms that left it, and the ones that a level left out one hold ago.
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
    /// ★ The realms that left the picture and did not come back, for one hold behind the word that they left.
    away: BTreeMap<RealmId, Away>,
}

/// A realm that left the picture.
#[derive(Clone, Debug)]
struct Away {
    /// How many pictures had passed then ([`LookShelf`]): when it left, and from the word on when the client was told.
    since: u64,
    /// Whether the client was told that it left. Where a whole level left the realm out, it is still to be told.
    is_told: bool,
    /// What the client was told of it, for the realm's way back.
    known: Known,
}

impl SentScene {
    /// Bring the looks to the tick `t` and say what the client has to be told. A picture made from the same sources
    /// says nothing, and nothing is made. `ttl` is the hold, in pictures: how long a look that no window states is kept
    /// ([`LookShelf`]), and how long a realm that a level left out may stay away before it is said to leave.
    pub fn follow(
        &mut self,
        picture: &Picture<'_>,
        t: UniverseTick,
        ttl: u64,
        looks: &mut LookTable,
    ) -> SceneChange {
        let (mut change, left) = self.renew(picture, t, ttl, looks);
        self.go_away(left, true);
        let now = self.shelf.clock.passed();
        // Whom a level left out one hold ago: the client is told now. And whom it was told of one hold ago is forgotten.
        self.away.retain(|_, away| {
            let is_late = away.since + ttl < now;
            !(is_late & away.is_told)
        });
        let late = self.away.iter_mut();
        let late = late.filter(|(_, away)| !away.is_told & (away.since + ttl < now));
        change.gone.extend(late.map(|(realm, away)| {
            (away.since, away.is_told) = (now, true);
            *realm
        }));
        change
    }

    /// These realms left the picture that passed last.
    fn go_away(&mut self, left: BTreeMap<RealmId, Told>, is_told: bool) {
        let since = self.shelf.clock.passed();
        self.away.extend(left.into_iter().map(|(realm, told)| {
            let known = told.known;
            let away = Away {
                since,
                is_told,
                known,
            };
            (realm, away)
        }));
    }

    /// Bring the looks to the tick `t` for a whole level, which tells the client each realm of the picture again: a
    /// realm that left it is owed. Gives how many realms kept their last look from the shelf.
    pub fn level(
        &mut self,
        picture: &Picture<'_>,
        t: UniverseTick,
        ttl: u64,
        looks: &mut LookTable,
    ) -> u64 {
        let (change, left) = self.renew(picture, t, ttl, looks);
        self.go_away(left, false);
        change.carried
    }

    /// Make the looks of `picture` where something changed, and say what changed, with what the client was told of each
    /// realm that left.
    fn renew(
        &mut self,
        picture: &Picture<'_>,
        t: UniverseTick,
        ttl: u64,
        looks: &mut LookTable,
    ) -> (SceneChange, BTreeMap<RealmId, Told>) {
        if !self.carries & self.stands(picture) {
            self.shelf.stands(t);
            debug_assert!(self.is_as_made(picture), "a kept picture is the made one");
            return (SceneChange::default(), BTreeMap::new());
        }
        crate::tally::made("the looks of a picture");
        let sources = Sources {
            windows: picture.revisions().collect(),
            realms: picture.realms().collect(),
        };
        let before = std::mem::take(&mut self.told);
        let (mut from, mut all_known) = (Vec::new(), Vec::new());
        for (realm, _) in &sources.realms {
            // ★ What the client was told of the realm: in the last picture, or before the realm left (a review's finding).
            // Example: the windows change under a pilot who lands, and one level comes without the planet. The planet is back
            // half a second later, with its sky.
            let told = before.get(realm).map(|told| &told.known);
            let told = told.or_else(|| self.away.get(realm).map(|away| &away.known));
            // ★ What its parent says counts, also while the realm says nothing of itself (F8-16a).
            let known = Known::of(*realm, picture, told);
            let stated = stated_look(*realm, picture.authors, picture.views);
            from.push(stated.and_then(|_| known.bags()));
            all_known.push(known);
        }
        let mut rows: Vec<(RealmId, Option<Arc<Look>>)> = sources
            .realms
            .iter()
            .zip(&from)
            .map(|((realm, _), from)| {
                let told = before.get(realm);
                (*realm, look_from(*realm, from.as_ref(), told, looks))
            })
            .collect();
        let said: Vec<UniverseTick> = picture.said(t).collect();
        let carried = self.shelf.carry(&mut rows, &said, t, ttl);
        let parents = sources.realms.iter().map(|(_, parent)| *parent);
        let made = rows.into_iter().zip(from).zip(all_known).zip(parents);
        self.told = made
            .map(|((((realm, look), from), known), parent)| {
                let told = Told {
                    parent,
                    from,
                    known,
                    look,
                };
                (realm, told)
            })
            .collect();
        self.away.retain(|realm, _| !self.told.contains_key(realm));
        let known = |realm: &RealmId, now: &Told| {
            let then = before.get(realm);
            then.is_some_and(|then| (then.parent == now.parent) & (then.look == now.look))
        };
        let told = self.told.iter().filter(|(realm, now)| !known(realm, now));
        let told = told.map(|(realm, _)| *realm).collect();
        let left = before.into_iter();
        let left = left.filter(|(realm, _)| !self.told.contains_key(realm));
        let left: BTreeMap<RealmId, Told> = left.collect();
        let change = SceneChange {
            told,
            gone: left.keys().copied().collect(),
            carried,
        };
        self.carries = carried > 0;
        self.read_the_looks(&sources.realms);
        self.sources = Some(sources);
        (change, left)
    }

    /// Whether the looks that the client knows were made from what the windows hold now, for the same realms.
    fn stands(&self, picture: &Picture<'_>) -> bool {
        self.sources.as_ref().is_some_and(|made| {
            made.windows.iter().copied().eq(picture.revisions())
                && made.realms.iter().copied().eq(picture.realms())
        })
    }

    /// Read off the looks what the gateway serves by them.
    fn read_the_looks(&mut self, realms: &[(RealmId, Option<RealmId>)]) {
        let shown = realms.iter().filter_map(|(realm, _)| {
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

    /// ★ THE SPECIFICATION, for the debug builds: the looks made again from the windows, with what the client knows of a later tick and with
    /// the charters that stand, are the ones that the client was told. Read only where no look came from the shelf.
    fn is_as_made(&self, picture: &Picture<'_>) -> bool {
        let made: BTreeMap<RealmId, (Option<RealmId>, Vec<u8>)> = picture
            .realms()
            .map(|(realm, parent)| {
                let bag = scene_bag(realm, picture.authors, picture.views);
                let known = self.told.get(&realm).map(|told| &told.known);
                let stated = stated_look(realm, picture.authors, picture.views);
                let own = known.and_then(|known| known.own.as_ref());
                let own = own.filter(|own| stated.is_some_and(|stated| stated.0 < own.0));
                let bag = own.map_or(bag, |(_, own)| own.bag().to_vec());
                let charter = known.and_then(|known| known.charter.as_ref());
                let charter = charter.filter(|_| !bag.is_empty());
                let bag = composed_bag(&bag, charter.map(|(_, charter)| charter.bag()));
                (realm, (parent, bag))
            })
            .collect();
        let held = self.told.iter();
        let held = held.map(|(realm, told)| (*realm, (told.parent, self.bag_of(*realm))));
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
        let origin = (picture.origin, picture.round(), here);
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

    /// Whether one word holds the whole picture that the client was told ([`LIST_WORD_BYTES`]).
    #[must_use]
    pub fn fits_one_word(&self) -> bool {
        let looks = self.told.values().filter_map(|told| told.look.as_ref());
        let looks: usize = looks.map(|look| look.bag().len()).sum();
        self.told.len() * REALM_ROW_BYTES + looks <= LIST_WORD_BYTES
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

/// The look of `realm` that `from` makes: the one that the client was `told` last where it was made from the same two
/// bags.
fn look_from(
    realm: RealmId,
    from: Option<&Bags>,
    told: Option<&Told>,
    looks: &mut LookTable,
) -> Option<Arc<Look>> {
    let from = from?;
    let kept = told.filter(|told| told.from.as_ref() == Some(from));
    kept.map_or_else(
        || Some(looks.compose(realm, &from.own, from.charter.as_deref())),
        |told| told.look.clone(),
    )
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
/// The shelf keeps, per session, the last look emitted for each realm together with the picture
/// it was live in. A drawn row whose chain windows state no look reads its shelved look
/// while the shelf entry is younger than the hold TTL — the SAME 2-beats-+-1 window the held
/// strata live on, because it is the same phenomenon: the picture survives the churn exactly as
/// long as the poses do. A row that left the drawn set is not filled (it is not in `rows`), and
/// a shelved look older than the TTL is pruned, so a realm that truly stopped stating its look
/// goes dark on the shard's own clock, one hold later, never sooner.
///
/// ★ A LOOK THAT STANDS IS LIVE (F8-15c): a pass that finds the picture unchanged reads no look, and only moves the
/// shelf's clock, up to which the looks of the last making were live ([`LookShelf::stands`]).
///
/// ★ THE SHELF'S CLOCK COUNTS THE PICTURES (F8-15e part (i), a second review's finding): one more with each picture of
/// another tick. So no look grows old while no picture is
/// made, and the clock never goes back where a picture does (F8-15c's review): a player steps into a realm whose computer
/// stopped some ticks ago, and the new picture stands at that realm's newest tick. **Example.** The home planet left a
/// picture at tick 101, and the picture went on to tick 200. The player then boards a hull whose newest tick is 105: the
/// look of tick 100 is 101 pictures old there, not 5.
///
/// ★ AND A LOOK IS NO OLDER IN A PICTURE THAT HAS NO NEW WORD OF ITS REALM (F8-16a, ruling PH83; the step 1 plan's §3.124
/// item 3b, rule 17; FOUND by a second review and by the stories): the computer that says where the realm is says its look
/// too, so where that one is silent, or where nobody names the realm, the look goes on with the row. The other computers
/// make the pictures of that time. **Example.** A ship flies from System 7 into the galaxy, and the galaxy's computer hangs
/// for a second. A player in System 7 sees the ship fly on by its last word for that second. Before, the client was told
/// after half of it that the ship has no look, and the ship went dark.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookShelf {
    held: BTreeMap<RealmId, Shelved>,
    clock: PictureClock,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Shelved {
    look: Arc<Look>,
    /// The picture that a window stated the look in, or in which it was known to stand; later by one for each picture since
    /// then that had no new word of the realm.
    seen: u64,
    /// The tick of the word that the realm stood by when the picture was made last.
    said: UniverseTick,
    /// Whether the last `carry` read it from a window.
    live: bool,
}

impl LookShelf {
    /// The looks of the last [`LookShelf::carry`] are live in the picture of the tick `t` too.
    pub fn stands(&mut self, t: UniverseTick) {
        self.clock.passes(t);
    }

    /// Refresh the shelf from every row that carries a live look in the picture of the tick `t`, fill each other row from a
    /// shelved look no older than `ttl` pictures, and prune the rest. `said` names for each row the tick of the word that it
    /// stands by. Returns how many rows were filled from the shelf.
    pub fn carry(
        &mut self,
        rows: &mut [(RealmId, Option<Arc<Look>>)],
        said: &[UniverseTick],
        t: UniverseTick,
        ttl: u64,
    ) -> u64 {
        let before = self.clock.passed();
        self.clock.passes(t);
        let now = self.clock.passed();
        for ((realm, _), said) in rows.iter().zip(said) {
            if let Some(shelved) = self.held.get_mut(realm) {
                // (The look that stood in the last picture is one picture old in this one, whatever word came.)
                let is_quiet = !shelved.live & (*said <= shelved.said);
                shelved.seen += u64::from(is_quiet) * (now - before);
                shelved.said = *said;
            }
        }
        for shelved in self.held.values_mut().filter(|s| s.live) {
            (shelved.seen, shelved.live) = (before, false);
        }
        self.held.retain(|_, shelved| shelved.seen + ttl >= now);
        let mut carried = 0u64;
        for ((realm, look), said) in rows.iter_mut().zip(said) {
            match look {
                Some(look) => {
                    let shelved = Shelved {
                        look: Arc::clone(look),
                        seen: now,
                        said: *said,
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
    use crate::window::WindowIngest;
    use crate::window::{Composed, ComposedRow};
    use vd_wire::framing::{REALM_NAME_BYTES, ROWS_A_WORD};
    use vd_wire::session_flow::BodyStmt;

    const T: UniverseTick = UniverseTick(100);

    const NEAR: RealmId = RealmId::System(7);
    const GALAXY: RealmId = RealmId::Galaxy(1);
    const HOLD: u64 = 21;

    /// The picture of the tick `t` passes with these rows, each by a new word of its realm.
    fn carries(
        shelf: &mut LookShelf,
        rows: &mut [(RealmId, Option<Arc<Look>>)],
        t: UniverseTick,
        ttl: u64,
    ) -> u64 {
        let said = vec![t; rows.len()];
        shelf.carry(rows, &said, t, ttl)
    }

    /// ★ G-PICTURE-PARTS (F8-15e part (e), a review's finding; ruling PH83; the step 1 plan's §3.123; written before its
    /// run): a row takes no more than its bound beside its look, and a name no more than its own, with each number in them
    /// at its longest. The parts hold each row once and in the rows' order, and no part is too long for one word; a row
    /// whose look alone is longer than a part stands alone. A change says its rows and its names side by side.
    #[test]
    fn g_picture_parts_hold_each_row_once_and_each_part_fits_one_word() {
        let hull = |n: u128| RealmId::Ship(vd_core::EntityId(n));
        let bytes = |row: &SceneRow| postcard::to_allocvec(row).expect("encodes").len();
        let last = vd_core::EntityId(u128::MAX);
        let mut pose = StampedPose::at_rest(
            FrameRef::ShipLocal { ship: last },
            vd_core::glam::DVec3::ZERO,
            UniverseTick(u64::MAX),
        );
        let far = vd_core::glam::I64Vec3::MIN;
        pose.pos = vd_core::pose::LatticePos::at(far, vd_core::glam::DVec3::MAX);
        let longest = SceneRow {
            realm: hull(u128::MAX),
            parent: Some(hull(u128::MAX)),
            pose,
            bag: vec![7; LIST_WORD_BYTES],
        };
        assert!(bytes(&longest) <= REALM_ROW_BYTES + LIST_WORD_BYTES);
        let name = postcard::to_allocvec(&hull(u128::MAX)).expect("encodes");
        assert!(name.len() <= REALM_NAME_BYTES);
        let row = |n: u128, look: usize| SceneRow {
            realm: hull(n),
            parent: None,
            pose,
            bag: vec![7; look],
        };
        let most = ROWS_A_WORD;
        let rows: Vec<SceneRow> = (0..2 * most as u128 + 5).map(|n| row(n, 0)).collect();
        let parts = in_parts(rows.clone());
        let long: Vec<usize> = parts.iter().map(Vec::len).collect();
        assert_eq!(long, [most, most, 5]);
        assert_eq!(parts.concat(), rows);
        let large = [row(1, 0), row(2, LIST_WORD_BYTES), row(3, 0), row(4, 0)];
        let long: Vec<usize> = in_parts(large.to_vec()).iter().map(Vec::len).collect();
        assert_eq!(long, [1, 1, 2]);
        assert!(in_parts(Vec::new()).is_empty());
        // The words of a change: two parts of rows, and three parts of names.
        let names: Vec<RealmId> = (0..20_000).map(hull).collect();
        let words = change_in_parts(rows[..most + 1].to_vec(), &names);
        let long: Vec<(usize, usize)> = words.iter().map(|(r, n)| (r.len(), n.len())).collect();
        let at_once = NAMES_A_WORD;
        let rest = names.len() - 2 * at_once;
        assert_eq!(long, [(most, at_once), (1, at_once), (0, rest)]);
        let said: Vec<RealmId> = words.into_iter().flat_map(|(_, names)| names).collect();
        assert_eq!(said, names);
        assert!(change_in_parts(Vec::new(), &[]).is_empty());
    }

    /// ★ G-PICTURE-PARTS, what is said again at a beat (F8-15e part (e); written before its run): the picture that a client
    /// was told fits one word up to the bytes of a part, with the looks in it.
    #[test]
    fn g_picture_parts_a_picture_fits_one_word_up_to_the_bytes_of_a_part() {
        let most = (ROWS_A_WORD) as u64;
        let fits = |planets: u64| {
            let mut pilot = Pilot::new();
            let rows: Vec<(u64, RealmId)> = (1..=planets).map(|n| (n, NEAR)).collect();
            let _ = pilot.sees(100, true, &rows);
            pilot.sent.fits_one_word()
        };
        // The star system stands in the picture too, and three planets have a look of one byte.
        let looks = u64::from(LIST_WORD_BYTES % REALM_ROW_BYTES < 3);
        assert_eq!([most - 1 - looks, most - looks].map(fits), [true, false]);
        assert!(SentScene::default().fits_one_word());
    }

    /// A pilot in System 7 and what their gateway holds: the looks of the planets 1 to 3. With the realms that no new word
    /// names, each with the tick of its last one.
    struct Pilot {
        sent: SentScene,
        window: WindowIngest,
        /// The number of that window: one that opens in its place has another one.
        number: u64,
        looks: LookTable,
        silent: BTreeMap<RealmId, UniverseTick>,
    }

    impl Pilot {
        fn new() -> Pilot {
            let (mut window, mut looks) = (WindowIngest::default(), LookTable::default());
            let planets = [1u8, 2, 3];
            for planet in planets {
                let stmt = BodyStmt::SelfLook { bag: vec![planet] };
                let realm = RealmId::Planet(u64::from(planet));
                assert!(window.ingest_look(&mut looks, realm, &stmt, T));
            }
            window.ingest_membership(&planets.map(|p| RealmId::Planet(u64::from(p))), &[]);
            Pilot {
                sent: SentScene::default(),
                window,
                number: 1,
                looks,
                silent: BTreeMap::new(),
            }
        }

        /// The picture of tick `at` with these planets, each with the realm that it stands in, told as a whole level or
        /// as what changed: the planets that the client is told, and the ones that left.
        fn sees(
            &mut self,
            at: u64,
            is_level: bool,
            planets: &[(u64, RealmId)],
        ) -> (Vec<RealmId>, Vec<RealmId>) {
            let at = UniverseTick(at);
            let space = FrameRef::SystemSpace { system_seed: 7 };
            let said = |realm: RealmId| self.silent.get(&realm).copied().unwrap_or(at);
            let rows = planets.iter().map(|(planet, parent)| ComposedRow {
                realm: RealmId::Planet(*planet),
                frame: FrameRef::PlanetCentered {
                    planet_seed: *planet,
                },
                pose: StampedPose::at_rest(space, vd_core::glam::DVec3::ZERO, at),
                stratum: 0,
                parent: Some(*parent),
                said: said(RealmId::Planet(*planet)),
            });
            let shadow = ShadowScene {
                fold: Some(Arc::new(Composed {
                    at,
                    rows: rows.collect(),
                    chain_said: vec![said(NEAR)],
                    ..Composed::default()
                })),
                ..ShadowScene::default()
            };
            let picture = Picture {
                origin: NEAR,
                authors: &[NEAR, GALAXY],
                windows: &[WindowId(self.number)],
                views: &[self.window.view()],
                shadow: &shadow,
            };
            if is_level {
                self.sent.level(&picture, at, HOLD, &mut self.looks);
                return (Vec::new(), Vec::new());
            }
            let change = self.sent.follow(&picture, at, HOLD, &mut self.looks);
            (change.told.into_iter().collect(), change.gone)
        }
    }

    const ALL: [(u64, RealmId); 3] = [(1, NEAR), (2, NEAR), (3, NEAR)];

    /// ★ G-LEVEL-LEAVES (F8-15e part (b), ruling PH83; the step 1 plan's §3.123): a whole level leaves the second planet
    /// out. The client is told that it left once it stayed out for one hold, and once. PREDICTED on the text before:
    /// FAILS (it was never told, so the planet's ground stayed at the client and at the gateway for good).
    #[test]
    fn g_level_leaves_a_realm_that_a_level_left_out_is_let_go_one_hold_later() {
        let mut pilot = Pilot::new();
        let without = [ALL[0], ALL[2]];
        pilot.sees(100, true, &ALL);
        pilot.sees(105, true, &without);
        for at in 106..=105 + HOLD {
            assert_eq!(pilot.sees(at, false, &without), (vec![], vec![]), "{at}");
        }
        let left = (vec![], vec![RealmId::Planet(2)]);
        assert_eq!(pilot.sees(106 + HOLD, false, &without), left);
        for at in 107 + HOLD..=200 {
            assert_eq!(pilot.sees(at, false, &without), (vec![], vec![]), "{at}");
        }
        // Another level that leaves it out says nothing more of it: the client keeps nothing.
        pilot.sees(201, true, &without);
        assert_eq!(pilot.sees(300, false, &without), (vec![], vec![]));
    }

    /// ★ G-LEVEL-BACK (F8-15e part (b)): a level stands on a part of the chain, so it leaves the second planet out; the
    /// planet is back within the hold, and nobody says that it left. PREDICTED: PASSES before and after; it FAILS where
    /// a realm that came back stays owed.
    #[test]
    fn g_level_back_a_realm_that_is_back_within_the_hold_was_never_gone() {
        let mut pilot = Pilot::new();
        pilot.sees(100, true, &ALL);
        pilot.sees(105, true, &[ALL[0], ALL[2]]);
        let back = (vec![RealmId::Planet(2)], vec![]);
        assert_eq!(pilot.sees(105 + HOLD, false, &ALL), back);
        for at in 106 + HOLD..=200 {
            assert_eq!(pilot.sees(at, false, &ALL), (vec![], vec![]), "{at}");
        }
        // A level that names it again brings it back too.
        pilot.sees(201, true, &[ALL[0]]);
        pilot.sees(210, true, &ALL);
        assert_eq!(pilot.sees(300, false, &ALL), (vec![], vec![]));
        // It leaves again by itself: that is said at once, and once.
        let left = (vec![], vec![RealmId::Planet(3)]);
        assert_eq!(pilot.sees(301, false, &ALL[..2]), left);
        assert_eq!(pilot.sees(400, false, &ALL[..2]), (vec![], vec![]));
    }

    /// ★ G-AGE, A REALM THAT A LEVEL LEFT OUT (F8-15e part (i), the second reader's finding; written before its run): it
    /// is let go when it stayed out for one hold OF PICTURES. PREDICTED on the text before: FAILS at the first picture
    /// after the silence (the planet was said to leave).
    ///
    /// **Example.** A pilot flies out of System 7. The level that turns the picture lacks the second planet, and then the
    /// galaxy's computer hangs for ten seconds. Its next words name the planet, and its ground stayed at the client.
    #[test]
    fn g_age_a_realm_that_a_level_left_out_is_let_go_after_one_hold_of_pictures() {
        let mut pilot = Pilot::new();
        let without = [ALL[0], ALL[2]];
        pilot.sees(100, true, &ALL);
        pilot.sees(101, true, &without);
        let back = 101 + 10 * HOLD;
        for at in back..back + HOLD {
            assert_eq!(pilot.sees(at, false, &without), (vec![], vec![]), "{at}");
        }
        let left = (vec![], vec![RealmId::Planet(2)]);
        assert_eq!(pilot.sees(back + HOLD, false, &without), left);
    }

    /// ★ A LEVEL OF AN OLDER TICK MAKES NO REALM OLDER (the shelf's clock never goes back): the picture went on to tick
    /// 200; then the pilot steps into a realm whose computer stopped at tick 105, and its level leaves a planet out. The
    /// planet is let go one hold of pictures after that level, as after each other one. ★ CORRECTED by F8-15e part (i): it
    /// was one hold after the newest tick of any picture, so the pilot's client kept the planet's ground for 95 ticks more.
    #[test]
    fn a_realm_that_an_older_level_left_out_has_its_whole_hold() {
        let mut pilot = Pilot::new();
        pilot.sees(100, true, &ALL);
        assert_eq!(pilot.sees(200, false, &ALL), (vec![], vec![]));
        pilot.sees(105, true, &ALL[..2]);
        for at in 106..=105 + HOLD {
            assert_eq!(pilot.sees(at, false, &ALL[..2]), (vec![], vec![]), "{at}");
        }
        let left = (vec![], vec![RealmId::Planet(3)]);
        assert_eq!(pilot.sees(106 + HOLD, false, &ALL[..2]), left);
    }

    /// ★ G-PARENT-TOLD (F8-15e part (c)): a hull in the bay of another one looks as before when the carrier lets it out,
    /// and stands in another realm. The client is told it in the tick of the change, and once. PREDICTED on the text
    /// before: FAILS (the gateway compared the looks alone, so the client kept the older parent for good).
    #[test]
    fn g_parent_told_a_realm_that_stands_in_another_one_is_told() {
        let mut pilot = Pilot::new();
        let docked = [ALL[0], (2, RealmId::Planet(1))];
        pilot.sees(100, true, &docked);
        assert_eq!(pilot.sees(101, false, &docked), (vec![], vec![]));
        let moved = (vec![RealmId::Planet(2)], vec![]);
        assert_eq!(pilot.sees(102, false, &ALL[..2]), moved);
        assert_eq!(pilot.sees(103, false, &ALL[..2]), (vec![], vec![]));
        assert_eq!(pilot.sees(104, false, &docked), moved);
    }

    /// ★ G-LOOK-GOES-ON (F8-16a, rule 17, ruling PH83; the step 1 plan's §3.124; a second review's finding): the third planet
    /// and the realm that the pilot stands in lose their looks in one tick, because the computer that says them is silent, and
    /// the other computers make the pictures of more than two holds. Both keep their looks for all that time. Then the words
    /// come again, and none of them says a look: each goes dark after one hold of them, and once. A realm that never had a
    /// look has none. PREDICTED on the text before: FAILS one hold behind the last look (the client was told both with none).
    /// ★ The same where the computer says three more words with no look before it falls silent (WRITTEN after a control that
    /// had no red gate): these three count, and the silence behind them does not.
    #[test]
    fn g_look_goes_on_for_as_long_as_no_new_word_of_the_realm_comes() {
        for words in [0, 3] {
            a_look_goes_on_behind(words);
        }
    }

    /// The case of the gate above in which the silent computer says `words` words with no look first.
    fn a_look_goes_on_behind(words: u64) {
        let mut pilot = Pilot::new();
        let third = RealmId::Planet(3);
        let stmt = BodyStmt::SelfLook { bag: vec![7] };
        assert!(pilot.window.ingest_look(&mut pilot.looks, NEAR, &stmt, T));
        let bags = |pilot: &Pilot| [NEAR, third].map(|realm| pilot.sent.bag_of(realm));
        let with_a_stranger = [ALL[0], ALL[1], ALL[2], (9, NEAR)];
        pilot.sees(100, true, &with_a_stranger);
        assert_eq!(bags(&pilot), [vec![7], vec![3]]);
        let mut quiet = WindowIngest::default();
        for planet in [1u8, 2] {
            let stmt = BodyStmt::SelfLook { bag: vec![planet] };
            let realm = RealmId::Planet(u64::from(planet));
            assert!(quiet.ingest_look(&mut pilot.looks, realm, &stmt, T));
        }
        quiet.ingest_membership(&[RealmId::Planet(1), RealmId::Planet(2)], &[]);
        pilot.window = quiet;
        let quiet_from = 100 + words;
        for at in 101..=quiet_from {
            let told = pilot.sees(at, false, &with_a_stranger);
            assert_eq!(told, (vec![], vec![]), "{words}: {at}");
        }
        pilot.silent = [NEAR, third, RealmId::Planet(9)]
            .map(|realm| (realm, UniverseTick(quiet_from)))
            .into();
        let last = quiet_from + 2 * HOLD + 5;
        for at in quiet_from + 1..=last {
            let told = pilot.sees(at, false, &with_a_stranger);
            assert_eq!(told, (vec![], vec![]), "{words}: {at}");
        }
        pilot.silent.clear();
        // (The first picture behind the last look counts, whatever word it has.)
        let dark = last + HOLD + 1 - words.max(1);
        for at in last + 1..dark {
            let told = pilot.sees(at, false, &with_a_stranger);
            assert_eq!(told, (vec![], vec![]), "{words}: {at}");
        }
        assert_eq!(bags(&pilot), [vec![7], vec![3]]);
        let (told, gone) = pilot.sees(dark, false, &with_a_stranger);
        assert_eq!(BTreeSet::from_iter(told), BTreeSet::from([NEAR, third]));
        assert_eq!((gone, bags(&pilot)), (vec![], [vec![], vec![]]));
        for at in dark + 1..=dark + 2 * HOLD {
            let told = pilot.sees(at, false, &with_a_stranger);
            assert_eq!(told, (vec![], vec![]), "{words}: {at}");
        }
    }

    /// A window that states at the tick `at` the second planet as a body with ground, and what its star system says of it.
    fn window_of_a_body(
        looks: &mut LookTable,
        charter: Option<u32>,
        own: bool,
        at: UniverseTick,
    ) -> WindowIngest {
        use crate::look::tests as bags;
        let (mut window, planet) = (WindowIngest::default(), RealmId::Planet(2));
        let bag = bags::planet_look(Some([5, 6]));
        let own = own.then_some(BodyStmt::SelfLook { bag });
        let charter = charter.map(bags::charter);
        let charter = charter.map(|bag| BodyStmt::Charter { bag });
        for stmt in own.into_iter().chain(charter) {
            assert!(window.ingest_look(looks, planet, &stmt, at));
        }
        window.ingest_membership(&[planet], &[]);
        window
    }

    /// ★ G-CHARTER-STAYS (F8-15e part (g), ruling PH83; the step 1 plan's §3.123): a pilot lands on the second planet, so
    /// the windows of the picture are new ones, and none of them says yet what the star system says of the planet: how
    /// much it weighs, and that it has air. The planet keeps the charter that the client was told, for as long as it
    /// stands in the picture and in each kind of telling; the star system's next word takes its place. PREDICTED on the
    /// text before: FAILS (the client was told the planet with no charter, so its sky went dark for some ticks).
    #[test]
    fn g_charter_stays_a_planet_keeps_the_charter_that_the_client_was_told() {
        use vd_core::look::CHARTER_FLAG_HAS_AIR as AIR;
        let mut pilot = Pilot::new();
        let planet = RealmId::Planet(2);
        let body = [(2, NEAR)];
        let quiet = (vec![], vec![]);
        let hears = |pilot: &mut Pilot, charter: Option<u32>, own: bool| {
            pilot.window = window_of_a_body(&mut pilot.looks, charter, own, T);
        };
        hears(&mut pilot, Some(AIR), true);
        pilot.sees(100, true, &body);
        assert_eq!(pilot.sent.aired(), [planet]);
        // The new windows: the planet's own word is not here either, then it comes alone.
        for (at, own) in [(101, false), (102, false), (103, true)] {
            hears(&mut pilot, None, own);
            assert_eq!(pilot.sees(at, false, &body), quiet, "tick {at}");
            assert_eq!(pilot.sent.aired(), [planet], "tick {at}");
        }
        for at in 104..=300 {
            assert_eq!(pilot.sees(at, false, &body), quiet, "tick {at}");
        }
        assert!(
            !pilot.sent.carries,
            "a picture that stands is not made again"
        );
        pilot.sees(301, true, &body);
        assert_eq!(pilot.sent.aired(), [planet]);
        // The star system says the same again, and then another thing.
        hears(&mut pilot, Some(AIR), true);
        assert_eq!(pilot.sees(302, false, &body), quiet);
        let bare = crate::look::tests::charter(0);
        let bare = BodyStmt::Charter { bag: bare };
        let later = UniverseTick(303);
        let Pilot { window, looks, .. } = &mut pilot;
        assert!(window.ingest_look(looks, planet, &bare, later));
        assert_eq!(pilot.sees(303, false, &body), (vec![planet], vec![]));
        assert!(pilot.sent.aired().is_empty());
        // ★ A whole level leaves the planet out, and it is back within the hold (a review's finding; FAILS on the text
        // before: the charter went with the planet). (★ CORRECTED by F8-17b: the star system says at a later tick that the planet has air again; an
        // older word changes nothing, G-NEWEST-LOOK 2.)
        let later = UniverseTick(304);
        pilot.window = window_of_a_body(&mut pilot.looks, Some(AIR), true, later);
        pilot.sees(303, true, &body);
        assert_eq!(pilot.sent.aired(), [planet]);
        pilot.sees(303, true, &[]);
        hears(&mut pilot, None, true);
        for at in 303..303 + HOLD {
            assert_eq!(pilot.sees(at, false, &[]), quiet, "tick {at}");
        }
        assert_eq!(pilot.sees(303 + HOLD, false, &body), (vec![planet], vec![]));
        assert_eq!(pilot.sent.aired(), [planet]);
        // ★ A planet that left the picture and is back within the hold has its charter still (FOUND by a wide run of the
        // stories; PREDICTED on the text before: FAILS, it came back bare). Example: a pilot flies into the planet's realm,
        // and in that moment the star system's computer hangs. The old picture lets go of the star system with all that is in
        // it, and in the same tick the new one begins with the planet. The planet's new window never heard of its charter.
        let later = 304 + HOLD;
        assert_eq!(pilot.sees(later, false, &body), quiet);
        assert_eq!(pilot.sees(later + 1, false, &[]), (vec![], vec![planet]));
        assert_eq!(pilot.sees(later + 2, false, &body), (vec![planet], vec![]));
        assert_eq!(pilot.sent.aired(), [planet]);
        // One that a level left out keeps it for as long behind the word that it left.
        pilot.sees(later + 2, true, &[]);
        for at in later + 3..=later + 2 + HOLD {
            assert_eq!(pilot.sees(at, false, &[]), quiet, "tick {at}");
        }
        let gone = later + 3 + HOLD;
        assert_eq!(pilot.sees(gone, false, &[]), (vec![], vec![planet]));
        for at in gone + 1..gone + HOLD {
            assert_eq!(pilot.sees(at, false, &[]), quiet, "tick {at}");
        }
        assert_eq!(
            pilot.sees(gone + HOLD, false, &body),
            (vec![planet], vec![])
        );
        assert_eq!(pilot.sent.aired(), [planet]);
        // One that was away for longer comes back as its windows state it.
        let last = gone + HOLD + 1;
        assert_eq!(pilot.sees(last, false, &[]), (vec![], vec![planet]));
        for at in last + 1..=last + 1 + HOLD {
            assert_eq!(pilot.sees(at, false, &[]), quiet, "tick {at}");
        }
        let back = pilot.sees(last + 2 + HOLD, false, &body);
        assert_eq!(back, (vec![planet], vec![]));
        let bare = crate::look::tests::planet_look(Some([5, 6]));
        assert_eq!(pilot.sent.bag_of(planet), bare);
    }

    /// ★ G-NEWEST-LOOK 2 (F8-17b, ruling PH83; the step 1 plan's §3.128, F49; written before the cure; FOUND by the stories' claim that no look goes
    /// back): A CLIENT THAT KEEPS A REALM IS TOLD NO OLDER LOOK OF IT THAN BEFORE. When a player changes the realm, other windows speak, and their
    /// words can be some ticks behind those of the windows that closed. PREDICTED on the text before: FAILS (the planet had its older ground again).
    /// - The new windows hold an older word of the planet, and of what its star system says of it: nothing is told, by a change or by a whole
    ///   level. The same word as the client has, then: nothing. A newer one: it is told.
    /// - A planet that left the picture and is back within the hold has the newest look that the client was told.
    /// - One that was away for longer comes back as its windows state it: the client kept nothing of it.
    ///
    /// **Example.** The home planet's first solve ends, so the planet states its ground from tick 100 on. In that moment a pilot steps out of a
    /// ship, and the words about the planet come on another line now, three ticks behind. Before, the ground went away for these three ticks.
    #[test]
    fn g_newest_look_a_new_way_that_is_behind_tells_no_older_look() {
        use crate::look::tests as bags;
        use vd_core::look::CHARTER_FLAG_HAS_AIR as AIR;
        let planet = RealmId::Planet(2);
        let (body, quiet, told) = ([(2, NEAR)], (vec![], vec![]), (vec![planet], vec![]));
        // A new window, in which both spoke at the tick `at`: the planet of its ground, and the star system of the planet's air.
        let opens = |pilot: &mut Pilot, at: u64, ground: u64, air: u32| {
            let mut window = WindowIngest::default();
            let look = bags::planet_look(Some([5, ground]));
            let charter = bags::charter(air);
            let words = [
                BodyStmt::SelfLook { bag: look },
                BodyStmt::Charter { bag: charter },
            ];
            for word in words {
                assert!(window.ingest_look(&mut pilot.looks, planet, &word, UniverseTick(at)));
            }
            window.ingest_membership(&[planet], &[]);
            (pilot.window, pilot.number) = (window, pilot.number + 1);
        };
        let has = |pilot: &Pilot| {
            let grounds = pilot.sent.grounds().iter();
            let grounds: Vec<u64> = grounds.map(|ground| ground.digest[1]).collect();
            (grounds, pilot.sent.aired().len())
        };
        let mut pilot = Pilot::new();
        opens(&mut pilot, 100, 7, AIR);
        pilot.sees(100, true, &body);
        assert_eq!(has(&pilot), (vec![7], 1));
        opens(&mut pilot, 97, 6, 0);
        assert_eq!(
            (pilot.sees(101, false, &body), has(&pilot)),
            (quiet.clone(), (vec![7], 1))
        );
        pilot.sees(102, true, &body);
        assert_eq!(has(&pilot), (vec![7], 1), "a whole level");
        opens(&mut pilot, 100, 7, AIR);
        assert_eq!(pilot.sees(103, false, &body), quiet);
        opens(&mut pilot, 101, 8, 0);
        assert_eq!(
            (pilot.sees(104, false, &body), has(&pilot)),
            (told.clone(), (vec![8], 0))
        );

        let left = (vec![], vec![planet]);
        assert_eq!(pilot.sees(105, false, &[]), left);
        opens(&mut pilot, 99, 6, AIR);
        assert_eq!(
            (pilot.sees(106, false, &body), has(&pilot)),
            (told.clone(), (vec![8], 0))
        );
        assert_eq!(pilot.sees(107, false, &[]), left);
        for at in 108..=108 + HOLD {
            assert_eq!(pilot.sees(at, false, &[]), quiet, "tick {at}");
        }
        let back = pilot.sees(109 + HOLD, false, &body);
        assert_eq!((back, has(&pilot)), (told, (vec![6], 1)));
    }

    /// ★ G-CHARTER-STAYS, A SILENT PLANET (F8-16a; FOUND by a wide run of the stories): the star system says what a planet
    /// is while the planet itself says nothing. Then the planet leaves the picture, and it is back within the hold with its
    /// own word alone. Required: it has the charter that the star system said last. PREDICTED on the text before: FAILS (the
    /// gateway noted a charter only where the planet showed itself in that moment).
    ///
    /// **Example.** A planet's computer starts, and its star system says that the planet has air. Then the star system's
    /// computer hangs, and a pilot lands: the pilot stood under a sky with no air until the star system spoke again.
    #[test]
    fn g_charter_stays_one_that_came_while_the_planet_was_silent() {
        use vd_core::look::CHARTER_FLAG_HAS_AIR as AIR;
        let mut pilot = Pilot::new();
        let planet = RealmId::Planet(2);
        let body = [(2, NEAR)];
        pilot.window = window_of_a_body(&mut pilot.looks, Some(AIR), false, T);
        pilot.sees(100, true, &body);
        assert!(pilot.sent.aired().is_empty(), "nothing is drawn yet");
        assert_eq!(pilot.sees(101, false, &[]), (vec![], vec![planet]));
        pilot.window = window_of_a_body(&mut pilot.looks, None, true, T);
        assert_eq!(pilot.sees(102, false, &body), (vec![planet], vec![]));
        assert_eq!(pilot.sent.aired(), [planet]);
    }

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
        assert_eq!(carries(&mut shelf, &mut rows, T, 21), 0);
        assert_eq!(shelf.len(), 2);
        // The churn at T+1: the star's windows state no look — the shelf fills it; the planet
        // still speaks (a NEW look), which refreshes its shelf entry.
        let t1 = UniverseTick(T.0 + 1);
        let mut rows = vec![(star, None), (planet, planet_3.clone())];
        assert_eq!(carries(&mut shelf, &mut rows, t1, 21), 1);
        assert_eq!(
            rows[0].1, star_1,
            "the star keeps its last look through the churn"
        );
        assert_eq!(rows[1].1, planet_3);
        // A row that left the drawn set is not in `rows`: never filled, only aged.
        let mut rows = vec![(planet, None)];
        assert_eq!(carries(&mut shelf, &mut rows, t1, 21), 1);
        assert_eq!(rows[0].1, planet_3);
        // ★ CORRECTED by F8-15e part (i): an age is the number of the pictures since, so each tick makes one here (the test
        // jumped before). At T+21 the star's look (seen at T) is exactly at the cutoff: still carried…
        for tick in 2..=21 {
            let mut rows = vec![(star, None)];
            assert_eq!(
                carries(&mut shelf, &mut rows, UniverseTick(T.0 + tick), 21),
                1
            );
        }
        // …at T+22 it is pruned: the star goes dark on the shard's own clock, one hold later.
        let t22 = UniverseTick(T.0 + 22);
        let mut rows = vec![(star, None)];
        assert_eq!(carries(&mut shelf, &mut rows, t22, 21), 0);
        assert_eq!(rows[0].1, None);
        assert_eq!(
            shelf.len(),
            1,
            "the planet's look (seen at T+1) survives, the star's is gone"
        );
        // A shelf near tick zero never underflows the cutoff.
        let mut shelf0 = LookShelf::default();
        let mut rows = vec![(star, star_1)];
        assert_eq!(carries(&mut shelf0, &mut rows, UniverseTick(1), 21), 0);
        assert_eq!(shelf0.len(), 1);
    }

    /// ★ G-AGE, THE SHELF (F8-15e part (i), the second reader's finding; written before its run): a look that no window
    /// states is kept for one hold OF PICTURES. PREDICTED on the text before: FAILS at the first picture after the silence.
    ///
    /// **Example.** A hull is handed from System 7 to the galaxy, and its computer hangs for ten seconds in that moment.
    /// The star keeps its light until the galaxy's window says the star's look.
    #[test]
    fn g_age_the_shelf_keeps_a_look_for_one_hold_of_pictures() {
        let star = RealmId::Star(7);
        let look = Some(LookTable::default().share(star, &[1]));
        let mut shelf = LookShelf::default();
        assert_eq!(carries(&mut shelf, &mut [(star, look.clone())], T, HOLD), 0);
        let mut shows = |at: u64| {
            let mut rows = [(star, None)];
            let _ = carries(&mut shelf, &mut rows, UniverseTick(at), HOLD);
            rows[0].1.clone()
        };
        let back = T.0 + 10 * HOLD;
        for at in back..back + HOLD {
            assert_eq!(shows(at), look, "tick {at}");
        }
        assert_eq!(shows(back + HOLD), None);
    }

    /// ★ A LOOK THAT STANDS IS LIVE (F8-15c): after 100 passes that found the picture unchanged, a look whose window
    /// goes is carried for exactly one hold from the last of them, and a look that was carried already is no younger
    /// for them. (★ CORRECTED by F8-15e part (i): each tick of that hold makes a picture; the test jumped before.)
    #[test]
    fn a_look_that_stood_is_carried_for_one_hold_from_its_last_pass() {
        let (star, planet) = (RealmId::Star(7), RealmId::Planet(7));
        let mut table = LookTable::default();
        let look = Some(table.share(star, &[1]));
        let old = Some(table.share(planet, &[2]));
        let mut shelf = LookShelf::default();
        carries(
            &mut shelf,
            &mut [(star, look.clone()), (planet, old.clone())],
            T,
            21,
        );
        let mut carried = [(star, look.clone()), (planet, None)];
        let t1 = UniverseTick(T.0 + 1);
        assert_eq!(carries(&mut shelf, &mut carried, t1, 21), 1);
        assert_eq!(carried[1].1, old);
        for quiet in 2..=100 {
            shelf.stands(UniverseTick(T.0 + quiet));
        }
        let at = |ticks: u64| UniverseTick(T.0 + 100 + ticks);
        for tick in 1..=21 {
            let mut rows = [(star, None), (planet, None)];
            assert_eq!(carries(&mut shelf, &mut rows, at(tick), 21), 1);
            assert_eq!(rows, [(star, look.clone()), (planet, None)]);
        }
        let mut rows = [(star, None)];
        assert_eq!(carries(&mut shelf, &mut rows, at(22), 21), 0);
        assert_eq!(rows, [(star, None)]);
    }

    /// ★ THE SHELF'S CLOCK NEVER GOES BACK (F8-15c's review, point 4). PREDICTED: PASSES; it FAILS where a look's age
    /// is counted from the tick of the picture that asks for it. ★ CORRECTED by F8-15e part (i): the picture stands at each
    /// tick, and one that asks at another tick than the last one is one picture more. ★ AND CORRECTED by F8-16a (rule 17):
    /// a picture that stands by an older word of the planet than the shelf knows (tick 0; the shelf knows the word of tick
    /// 100) makes the planet's look no older. One that stands by a newer word (tick 105) does.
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
            carries(
                &mut shelf,
                &mut [(star, look.clone()), (planet, old.clone())],
                T,
                21,
            );
            // The planet leaves the picture, which then stands.
            carries(
                &mut shelf,
                &mut [(star, look.clone())],
                UniverseTick(T.0 + 1),
                21,
            );
            for tick in T.0 + 2..=stands_to {
                shelf.stands(UniverseTick(tick));
            }
            shelf
        };
        let asked = [
            (110, [1, 1, 1]),
            (120, [1, 1, 1]),
            (121, [1, 0, 1]),
            (122, [0, 0, 0]),
            (200, [0, 0, 0]),
        ];
        for (stands_to, carried) in asked {
            for (asks_at, carried) in [0, 105, stands_to].into_iter().zip(carried) {
                let mut rows = [(planet, None)];
                let mut shelf = shelf_at(stands_to);
                assert_eq!(
                    carries(&mut shelf, &mut rows, UniverseTick(asks_at), 21),
                    carried
                );
                // The star was live up to the last pass, whatever tick the next one asked at.
                let mut shows = |tick: u64| {
                    let mut rows = [(star, None)];
                    carries(&mut shelf, &mut rows, UniverseTick(stands_to + tick), 21)
                };
                let passed = u64::from(asks_at != stands_to);
                for tick in passed + 1..=21 {
                    assert_eq!(shows(tick), 1);
                }
                assert_eq!(shows(22), 0);
            }
        }
    }
}
